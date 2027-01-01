/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Qualcomm KGSL (/dev/kgsl-3d0) kernel interface for Adreno A7xx / A8xx.
 */

#include "advk_private.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/dma-heap.h>
#include <poll.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define __user
#include "ion/ion.h"
#include "ion/ion_4.19.h"
#include "msm_kgsl.h"

#include "util/libsync.h"
#include "util/os_file.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/timespec.h"
#include "util/u_vector.h"

/* ION_HEAP(ION_SYSTEM_HEAP_ID) */
#define ADVK_KGSL_ION_SYSTEM_HEAP_MASK (1u << 25)

enum advk_kgsl_dma_type {
   ADVK_KGSL_DMA_TYPE_NONE = 0,
   ADVK_KGSL_DMA_TYPE_DMAHEAP,
   ADVK_KGSL_DMA_TYPE_ION,
   ADVK_KGSL_DMA_TYPE_ION_LEGACY,
};

static int
safe_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret;
}

static VkResult
get_kgsl_prop(int fd, unsigned int type, void *value, size_t size)
{
   struct kgsl_device_getproperty getprop = {
      .type = type,
      .value = value,
      .sizebytes = size,
   };
   return safe_ioctl(fd, IOCTL_KGSL_DEVICE_GETPROPERTY, &getprop)
             ? VK_ERROR_UNKNOWN
             : VK_SUCCESS;
}

static bool
kgsl_is_memory_type_supported(int fd, uint32_t flags)
{
   struct kgsl_gpumem_alloc_id req_alloc = {
      .flags = flags,
      .size = 0x1000,
   };
   if (safe_ioctl(fd, IOCTL_KGSL_GPUMEM_ALLOC_ID, &req_alloc))
      return false;

   bool supported = (req_alloc.flags & flags) == flags;
   struct kgsl_gpumem_free_id req_free = { .id = req_alloc.id };
   safe_ioctl(fd, IOCTL_KGSL_GPUMEM_FREE_ID, &req_free);
   return supported;
}

static uint64_t
kgsl_align_flag(uint64_t align)
{
   uint64_t page_sz = 4096;
   os_get_page_size(&page_sz);
   if (align > page_sz) {
      if (align <= (1ULL << 16))
         return 16ULL << KGSL_MEMALIGN_SHIFT;
      else
         return 20ULL << KGSL_MEMALIGN_SHIFT;
   }
   return 0;
}

static int
kgsl_read_calibrated_ts(int fd, uint64_t *ts)
{
   uint32_t source = KGSL_CALIBRATED_TIME_DOMAIN_DEVICE;
   struct kgsl_read_calibrated_timestamps req = {
      .sources = (uint64_t)(uintptr_t)&source,
      .ts = (uint64_t)(uintptr_t)ts,
      .count = 1,
   };
   if (safe_ioctl(fd, IOCTL_KGSL_READ_CALIBRATED_TIMESTAMPS, &req))
      return -errno;
   return 0;
}

/* =========================================================================
 * KGSL Sync Object (vk_sync implementation adapted from Turnip KGSL)
 * ========================================================================= */

enum advk_kgsl_syncobj_state {
   ADVK_KGSL_SYNCOBJ_UNSIGNALED,
   ADVK_KGSL_SYNCOBJ_SIGNALED,
   ADVK_KGSL_SYNCOBJ_TS,
   ADVK_KGSL_SYNCOBJ_FD,
};

struct advk_kgsl_syncobj {
   enum advk_kgsl_syncobj_state state;
   struct advk_queue *queue;
   uint32_t timestamp;
   int fd;
};

struct vk_advk_kgsl_sync {
   struct vk_sync vk;
   struct advk_kgsl_syncobj syncobj;
};

static inline bool
timestamp_cmp(uint32_t a, uint32_t b)
{
   return static_cast<int32_t>(a - b) >= 0;
}

static inline uint32_t
max_ts(uint32_t a, uint32_t b)
{
   return timestamp_cmp(a, b) ? a : b;
}

static int
get_relative_ms(uint64_t abs_timeout_ns)
{
   if (abs_timeout_ns >= (uint64_t)INT64_MAX)
      return -1;
   uint64_t cur_time_ns = (uint64_t)os_time_get_nano();
   if (abs_timeout_ns <= cur_time_ns)
      return 0;
   uint64_t relative_ns = abs_timeout_ns - cur_time_ns;
   uint64_t relative_ms = relative_ns / 1000000ULL + (relative_ns % 1000000ULL != 0);
   return relative_ms > (uint64_t)INT_MAX ? -1 : (int)relative_ms;
}

static void
kgsl_syncobj_init(struct advk_kgsl_syncobj *s, bool signaled)
{
   s->state = signaled ? ADVK_KGSL_SYNCOBJ_SIGNALED : ADVK_KGSL_SYNCOBJ_UNSIGNALED;
   s->queue = NULL;
   s->timestamp = UINT32_MAX;
   s->fd = -1;
}

static void
kgsl_syncobj_reset(struct advk_kgsl_syncobj *s)
{
   if (s->state == ADVK_KGSL_SYNCOBJ_FD && s->fd >= 0)
      close(s->fd);
   s->state = ADVK_KGSL_SYNCOBJ_UNSIGNALED;
   s->queue = NULL;
   s->timestamp = UINT32_MAX;
   s->fd = -1;
}

static VkResult
kgsl_sync_error(struct advk_device *dev, const char *op, int error)
{
   VkResult res = VK_ERROR_UNKNOWN;
   if (error == ENOMEM)
      res = VK_ERROR_OUT_OF_HOST_MEMORY;
   else if (error == EMFILE || error == ENFILE)
      res = VK_ERROR_TOO_MANY_OBJECTS;
   return vk_errorf(dev, res, "ADVK KGSL %s failed: %s", op, strerror(error));
}

static VkResult
kgsl_syncobj_dup(struct advk_device *dev,
                 const struct advk_kgsl_syncobj *s,
                 struct advk_kgsl_syncobj *out)
{
   struct advk_kgsl_syncobj copy = *s;
   if (s->state == ADVK_KGSL_SYNCOBJ_FD) {
      copy.fd = os_dupfd_cloexec(s->fd);
      if (copy.fd < 0)
         return kgsl_sync_error(dev, "sync FD dup", errno);
   }
   *out = copy;
   return VK_SUCCESS;
}

static int
timestamp_to_fd(struct advk_queue *queue, uint32_t timestamp)
{
   int fd = -1;
   struct kgsl_timestamp_event event = {
      .type = KGSL_TIMESTAMP_EVENT_FENCE,
      .timestamp = timestamp,
      .context_id = queue->msm_queue_id,
      .priv = &fd,
      .len = sizeof(fd),
   };
   if (safe_ioctl(queue->device->fd, IOCTL_KGSL_TIMESTAMP_EVENT, &event))
      return -1;
   return fd;
}

static VkResult
kgsl_poll_timestamp(struct advk_device *dev, unsigned int context_id, unsigned int timestamp)
{
   struct kgsl_cmdstream_readtimestamp_ctxtid read = {
      .context_id = context_id,
      .type = KGSL_TIMESTAMP_RETIRED,
   };
   if (safe_ioctl(dev->fd, IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID, &read))
      return vk_errorf(dev, VK_ERROR_UNKNOWN, "ADVK KGSL readtimestamp failed: %s", strerror(errno));
   return timestamp_cmp(read.timestamp, timestamp) ? VK_SUCCESS : VK_TIMEOUT;
}

static VkResult
wait_timestamp_safe(struct advk_device *dev,
                    unsigned int context_id,
                    unsigned int timestamp,
                    uint64_t abs_timeout_ns)
{
   struct kgsl_device_waittimestamp_ctxtid wait = {
      .context_id = context_id,
      .timestamp = timestamp,
   };

   while (true) {
      int timeout_ms = get_relative_ms(abs_timeout_ns);
      if (timeout_ms == 0)
         return kgsl_poll_timestamp(dev, context_id, timestamp);

      wait.timeout = (unsigned int)timeout_ms;
      int ret = ioctl(dev->fd, IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, &wait);
      if (ret == 0)
         return VK_SUCCESS;

      int err = errno;
      if (err == EINTR || err == EAGAIN)
         continue;
      if (err == ETIMEDOUT)
         return VK_TIMEOUT;
      if (err == EDEADLK || err == EPROTO || err == ENOENT) {
         dev->fault_count++;
         return vk_device_set_lost(&dev->vk,
                                   "ADVK KGSL wait timestamp failed: ctx=%u ts=%u errno=%d (%s)",
                                   context_id, timestamp, err, strerror(err));
      }
      return vk_errorf(dev, VK_ERROR_UNKNOWN,
                       "ADVK KGSL wait timestamp failed: ctx=%u ts=%u errno=%d (%s)",
                       context_id, timestamp, err, strerror(err));
   }
}

static VkResult
kgsl_syncobj_wait(struct advk_device *dev,
                  struct advk_kgsl_syncobj *s,
                  uint64_t abs_timeout_ns)
{
   if (s->state == ADVK_KGSL_SYNCOBJ_UNSIGNALED) {
      if (abs_timeout_ns == 0)
         return VK_TIMEOUT;

      mtx_lock(&dev->submit_mutex);
      struct timespec abstime;
      timespec_from_nsec(&abstime, abs_timeout_ns);
      while (s->state == ADVK_KGSL_SYNCOBJ_UNSIGNALED) {
         int ret;
         if (abs_timeout_ns == UINT64_MAX) {
            ret = u_cnd_monotonic_wait(&dev->timeline_cond, &dev->submit_mutex);
         } else {
            ret = u_cnd_monotonic_timedwait(&dev->timeline_cond, &dev->submit_mutex, &abstime);
         }
         if (ret != thrd_success) {
            mtx_unlock(&dev->submit_mutex);
            if (ret == thrd_timedout)
               return VK_TIMEOUT;
            return vk_errorf(dev, VK_ERROR_UNKNOWN, "ADVK KGSL pending sync wait failed: %d", ret);
         }
      }
      mtx_unlock(&dev->submit_mutex);
   }

   switch (s->state) {
   case ADVK_KGSL_SYNCOBJ_SIGNALED:
      return VK_SUCCESS;
   case ADVK_KGSL_SYNCOBJ_UNSIGNALED:
      return VK_TIMEOUT;
   case ADVK_KGSL_SYNCOBJ_TS:
      return wait_timestamp_safe(dev, s->queue->msm_queue_id, s->timestamp, abs_timeout_ns);
   case ADVK_KGSL_SYNCOBJ_FD: {
      int ret = sync_wait(s->fd, get_relative_ms(abs_timeout_ns));
      if (ret) {
         int err = errno;
         if (err == ETIME)
            return VK_TIMEOUT;
         return vk_errorf(dev, VK_ERROR_UNKNOWN, "ADVK KGSL sync_wait failed: fd=%d (%s)",
                          s->fd, strerror(err));
      }
      return VK_SUCCESS;
   }
   default:
      UNREACHABLE("invalid advk kgsl syncobj state");
   }
}

static VkResult
kgsl_syncobj_wait_any(struct advk_device *dev,
                      struct advk_kgsl_syncobj **syncobjs,
                      uint32_t count,
                      uint64_t abs_timeout_ns)
{
   if (count == 0)
      return VK_TIMEOUT;
   if (count == 1)
      return kgsl_syncobj_wait(dev, syncobjs[0], abs_timeout_ns);

   uint32_t num_fds = 0;
   struct advk_queue *queue = NULL;
   bool convert_ts_to_fd = false;

   for (uint32_t i = 0; i < count; i++) {
      if (syncobjs[i]->state == ADVK_KGSL_SYNCOBJ_SIGNALED)
         return VK_SUCCESS;
      if (syncobjs[i]->state == ADVK_KGSL_SYNCOBJ_FD)
         num_fds++;
      if (syncobjs[i]->state == ADVK_KGSL_SYNCOBJ_TS) {
         if (queue != NULL && syncobjs[i]->queue != queue)
            convert_ts_to_fd = true;
         queue = syncobjs[i]->queue;
      }
   }

   if (num_fds == 0 && queue == NULL)
      return VK_TIMEOUT;

   VkResult result = VK_TIMEOUT;
   struct u_vector poll_fds = {};
   uint32_t lowest_ts = 0;
   const bool use_poll = convert_ts_to_fd || num_fds > 0;
   if (use_poll)
      u_vector_init(&poll_fds, 4, sizeof(struct pollfd));
   uint32_t owned_fds = 0;

   if (convert_ts_to_fd) {
      for (uint32_t i = 0; i < count; i++) {
         if (syncobjs[i]->state != ADVK_KGSL_SYNCOBJ_TS)
            continue;
         auto *pfd = static_cast<struct pollfd *>(u_vector_add(&poll_fds));
         pfd->fd = timestamp_to_fd(syncobjs[i]->queue, syncobjs[i]->timestamp);
         if (pfd->fd < 0) {
            result = kgsl_sync_error(dev, "timestamp fence creation", errno);
            goto finish;
         }
         owned_fds++;
         pfd->events = POLLIN;
      }
   } else {
      bool first_ts = true;
      for (uint32_t i = 0; i < count; i++) {
         if (syncobjs[i]->state != ADVK_KGSL_SYNCOBJ_TS)
            continue;
         if (first_ts || timestamp_cmp(lowest_ts, syncobjs[i]->timestamp)) {
            first_ts = false;
            lowest_ts = syncobjs[i]->timestamp;
         }
      }
      if (num_fds && queue) {
         auto *pfd = static_cast<struct pollfd *>(u_vector_add(&poll_fds));
         pfd->fd = timestamp_to_fd(queue, lowest_ts);
         if (pfd->fd < 0) {
            result = kgsl_sync_error(dev, "timestamp fence creation", errno);
            goto finish;
         }
         owned_fds++;
         pfd->events = POLLIN;
      }
   }

   if (num_fds) {
      for (uint32_t i = 0; i < count; i++) {
         if (syncobjs[i]->state != ADVK_KGSL_SYNCOBJ_FD)
            continue;
         auto *pfd = static_cast<struct pollfd *>(u_vector_add(&poll_fds));
         pfd->fd = syncobjs[i]->fd;
         pfd->events = POLLIN;
      }
   }

   if (!use_poll) {
      result = wait_timestamp_safe(dev, queue->msm_queue_id, lowest_ts,
                                   MIN2(abs_timeout_ns, (uint64_t)INT64_MAX));
   } else {
      struct pollfd *fds = static_cast<struct pollfd *>(poll_fds.data);
      uint32_t fds_count = u_vector_length(&poll_fds);
      int ret;
      do {
         ret = poll(fds, fds_count, get_relative_ms(abs_timeout_ns));
         if (ret > 0) {
            for (uint32_t i = 0; i < fds_count; i++) {
               if (fds[i].revents & (POLLERR | POLLNVAL)) {
                  errno = EINVAL;
                  ret = -1;
                  break;
               }
            }
            break;
         } else if (ret == 0) {
            errno = ETIME;
            break;
         }
      } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

      if (ret > 0)
         result = VK_SUCCESS;
      else if (ret == 0)
         result = VK_TIMEOUT;
      else
         result = vk_errorf(dev, VK_ERROR_UNKNOWN, "ADVK KGSL sync poll failed: %s", strerror(errno));
   }

finish:
   for (uint32_t i = 0; i < owned_fds; i++)
      close(static_cast<struct pollfd *>(poll_fds.data)[i].fd);
   if (use_poll)
      u_vector_finish(&poll_fds);
   return result;
}

static VkResult
kgsl_syncobj_merge(struct advk_device *dev,
                   const struct advk_kgsl_syncobj **syncobjs,
                   uint32_t count,
                   struct advk_kgsl_syncobj *out)
{
   struct advk_kgsl_syncobj ret;
   kgsl_syncobj_init(&ret, true);
   VkResult res = VK_SUCCESS;

   for (uint32_t i = 0; i < count; i++) {
      const struct advk_kgsl_syncobj *sync = syncobjs[i];
      if (sync->state == ADVK_KGSL_SYNCOBJ_SIGNALED)
         continue;
      if (sync->state == ADVK_KGSL_SYNCOBJ_UNSIGNALED) {
         kgsl_syncobj_reset(&ret);
         *out = ret;
         return VK_SUCCESS;
      }

      if (ret.state == ADVK_KGSL_SYNCOBJ_SIGNALED) {
         res = kgsl_syncobj_dup(dev, sync, &ret);
         if (res != VK_SUCCESS)
            goto fail;
         continue;
      }

      if (ret.state == ADVK_KGSL_SYNCOBJ_TS &&
          sync->state == ADVK_KGSL_SYNCOBJ_TS &&
          ret.queue == sync->queue) {
         ret.timestamp = max_ts(ret.timestamp, sync->timestamp);
         continue;
      }

      if (ret.state == ADVK_KGSL_SYNCOBJ_TS) {
         int fd = timestamp_to_fd(ret.queue, ret.timestamp);
         if (fd < 0) {
            res = kgsl_sync_error(dev, "timestamp fence creation", errno);
            goto fail;
         }
         ret.fd = fd;
         ret.state = ADVK_KGSL_SYNCOBJ_FD;
      }

      int sync_fd = sync->fd;
      if (sync->state == ADVK_KGSL_SYNCOBJ_TS) {
         sync_fd = timestamp_to_fd(sync->queue, sync->timestamp);
         if (sync_fd < 0) {
            res = kgsl_sync_error(dev, "timestamp fence creation", errno);
            goto fail;
         }
      }

      int fd = sync_merge("advk_sync", ret.fd, sync_fd);
      int err = errno;
      if (sync->state == ADVK_KGSL_SYNCOBJ_TS)
         close(sync_fd);
      if (fd < 0) {
         res = kgsl_sync_error(dev, "sync FD merge", err);
         goto fail;
      }
      close(ret.fd);
      ret.fd = fd;
   }

   *out = ret;
   return VK_SUCCESS;

fail:
   kgsl_syncobj_reset(&ret);
   return res;
}

static VkResult
vk_advk_kgsl_sync_init(struct vk_device *device, struct vk_sync *sync, uint64_t initial_value)
{
   (void)device;
   auto *s = container_of(sync, struct vk_advk_kgsl_sync, vk);
   kgsl_syncobj_init(&s->syncobj, initial_value != 0);
   return VK_SUCCESS;
}

static void
vk_advk_kgsl_sync_finish(struct vk_device *device, struct vk_sync *sync)
{
   (void)device;
   auto *s = container_of(sync, struct vk_advk_kgsl_sync, vk);
   kgsl_syncobj_reset(&s->syncobj);
}

static VkResult
vk_advk_kgsl_sync_reset(struct vk_device *device, struct vk_sync *sync)
{
   (void)device;
   auto *s = container_of(sync, struct vk_advk_kgsl_sync, vk);
   kgsl_syncobj_reset(&s->syncobj);
   return VK_SUCCESS;
}

static VkResult
vk_advk_kgsl_sync_move(struct vk_device *device, struct vk_sync *dst, struct vk_sync *src)
{
   (void)device;
   auto *d = container_of(dst, struct vk_advk_kgsl_sync, vk);
   auto *s = container_of(src, struct vk_advk_kgsl_sync, vk);
   kgsl_syncobj_reset(&d->syncobj);
   d->syncobj = s->syncobj;
   kgsl_syncobj_init(&s->syncobj, false);
   return VK_SUCCESS;
}

static VkResult
vk_advk_kgsl_sync_wait(struct vk_device *_dev,
                       struct vk_sync *sync,
                       uint64_t wait_value,
                       enum vk_sync_wait_flags wait_flags,
                       uint64_t abs_timeout_ns)
{
   (void)wait_value;
   auto *dev = container_of(_dev, struct advk_device, vk);
   auto *s = container_of(sync, struct vk_advk_kgsl_sync, vk);
   if (wait_flags & VK_SYNC_WAIT_PENDING)
      return VK_SUCCESS;
   return kgsl_syncobj_wait(dev, &s->syncobj, abs_timeout_ns);
}

static VkResult
vk_advk_kgsl_sync_wait_many(struct vk_device *_dev,
                            uint32_t wait_count,
                            const struct vk_sync_wait *waits,
                            enum vk_sync_wait_flags wait_flags,
                            uint64_t abs_timeout_ns)
{
   auto *dev = container_of(_dev, struct advk_device, vk);
   if (wait_flags & VK_SYNC_WAIT_PENDING)
      return VK_SUCCESS;

   if (wait_flags & VK_SYNC_WAIT_ANY) {
      struct advk_kgsl_syncobj *syncobjs[wait_count];
      for (uint32_t i = 0; i < wait_count; i++)
         syncobjs[i] = &container_of(waits[i].sync, struct vk_advk_kgsl_sync, vk)->syncobj;
      return kgsl_syncobj_wait_any(dev, syncobjs, wait_count, abs_timeout_ns);
   }

   for (uint32_t i = 0; i < wait_count; i++) {
      auto *s = container_of(waits[i].sync, struct vk_advk_kgsl_sync, vk);
      VkResult res = kgsl_syncobj_wait(dev, &s->syncobj, abs_timeout_ns);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

static VkResult
vk_advk_kgsl_sync_import_sync_file(struct vk_device *device, struct vk_sync *sync, int fd)
{
   auto *s = container_of(sync, struct vk_advk_kgsl_sync, vk);
   if (fd >= 0) {
      fd = os_dupfd_cloexec(fd);
      if (fd < 0)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   kgsl_syncobj_reset(&s->syncobj);
   if (fd >= 0) {
      s->syncobj.state = ADVK_KGSL_SYNCOBJ_FD;
      s->syncobj.fd = fd;
   } else {
      s->syncobj.state = ADVK_KGSL_SYNCOBJ_SIGNALED;
   }
   return VK_SUCCESS;
}

static VkResult
vk_advk_kgsl_sync_export_sync_file(struct vk_device *_dev, struct vk_sync *sync, int *pFd)
{
   auto *dev = container_of(_dev, struct advk_device, vk);
   auto *s = container_of(sync, struct vk_advk_kgsl_sync, vk);
   if (!pFd)
      return VK_SUCCESS;

   switch (s->syncobj.state) {
   case ADVK_KGSL_SYNCOBJ_SIGNALED:
   case ADVK_KGSL_SYNCOBJ_UNSIGNALED:
      *pFd = -1;
      return VK_SUCCESS;
   case ADVK_KGSL_SYNCOBJ_FD: {
      int fd = os_dupfd_cloexec(s->syncobj.fd);
      if (fd < 0)
         return kgsl_sync_error(dev, "sync FD export", errno);
      *pFd = fd;
      return VK_SUCCESS;
   }
   case ADVK_KGSL_SYNCOBJ_TS: {
      int fd = timestamp_to_fd(s->syncobj.queue, s->syncobj.timestamp);
      if (fd < 0)
         return kgsl_sync_error(dev, "timestamp fence export", errno);
      *pFd = fd;
      return VK_SUCCESS;
   }
   default:
      UNREACHABLE("invalid advk kgsl syncobj state");
   }
}

static const struct vk_sync_type advk_kgsl_sync_type = {
   .size = sizeof(struct vk_advk_kgsl_sync),
   .features = static_cast<enum vk_sync_features>(
      VK_SYNC_FEATURE_BINARY |
      VK_SYNC_FEATURE_GPU_WAIT |
      VK_SYNC_FEATURE_GPU_MULTI_WAIT |
      VK_SYNC_FEATURE_CPU_WAIT |
      VK_SYNC_FEATURE_CPU_RESET |
      VK_SYNC_FEATURE_WAIT_ANY |
      VK_SYNC_FEATURE_WAIT_PENDING),
   .init = vk_advk_kgsl_sync_init,
   .finish = vk_advk_kgsl_sync_finish,
   .reset = vk_advk_kgsl_sync_reset,
   .move = vk_advk_kgsl_sync_move,
   .wait = vk_advk_kgsl_sync_wait,
   .wait_many = vk_advk_kgsl_sync_wait_many,
   .import_sync_file = vk_advk_kgsl_sync_import_sync_file,
   .export_sync_file = vk_advk_kgsl_sync_export_sync_file,
};

/* =========================================================================
 * Physical Device Enumeration on /dev/kgsl-3d0
 * ========================================================================= */

VkResult
advk_kgsl_enumerate_devices(struct vk_instance *vk_instance)
{
   struct advk_instance *instance =
      container_of(vk_instance, struct advk_instance, vk);

   static const char kgsl_path[] = "/dev/kgsl-3d0";
   int fd = open(kgsl_path, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      if (errno == ENOENT)
         return VK_ERROR_INCOMPATIBLE_DRIVER;
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                       "ADVK failed to open %s: %s", kgsl_path, strerror(errno));
   }

   struct kgsl_devinfo info = {};
   if (get_kgsl_prop(fd, KGSL_PROP_DEVICE_INFO, &info, sizeof(info)) != VK_SUCCESS) {
      close(fd);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   struct fd_dev_id dev_id = {};
   dev_id.gpu_id =
      ((info.chip_id >> 24) & 0xff) * 100 +
      ((info.chip_id >> 16) & 0xff) * 10 +
      ((info.chip_id >> 8) & 0xff);
   dev_id.chip_id = info.chip_id;

   const struct fd_dev_info *raw_info = fd_dev_info_raw(&dev_id);
   if (!raw_info || raw_info->chip < 7 || raw_info->chip > 8) {
      close(fd);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   uint64_t gmem_iova = 0;
   if (get_kgsl_prop(fd, KGSL_PROP_UCHE_GMEM_VADDR, &gmem_iova, sizeof(gmem_iova)) != VK_SUCCESS) {
      close(fd);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   uint32_t highest_bank_bit = 0;
   if (get_kgsl_prop(fd, KGSL_PROP_HIGHEST_BANK_BIT, &highest_bank_bit, sizeof(highest_bank_bit)) != VK_SUCCESS) {
      close(fd);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   uint32_t ubwc_version = 0;
   if (get_kgsl_prop(fd, KGSL_PROP_UBWC_MODE, &ubwc_version, sizeof(ubwc_version)) != VK_SUCCESS) {
      close(fd);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   uint64_t uche_trap_base = UINT64_C(0x1fffffffff000);
   get_kgsl_prop(fd, KGSL_PROP_UCHE_TRAP_BASE, &uche_trap_base, sizeof(uche_trap_base));

   struct advk_physical_device *pdev = static_cast<struct advk_physical_device *>(
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE));
   if (!pdev) {
      close(fd);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   /* Optional dma-heap / ion fd for shareable external memory & WSI buffers. */
   int dma_fd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
   if (dma_fd >= 0) {
      pdev->kgsl_dma_type = ADVK_KGSL_DMA_TYPE_DMAHEAP;
   } else {
      dma_fd = open("/dev/ion", O_RDONLY | O_CLOEXEC);
      if (dma_fd >= 0) {
         struct ion_handle_data free_req = { .handle = 0 };
         if (safe_ioctl(dma_fd, ION_IOC_FREE, &free_req) >= 0 || errno != ENOTTY)
            pdev->kgsl_dma_type = ADVK_KGSL_DMA_TYPE_ION_LEGACY;
         else
            pdev->kgsl_dma_type = ADVK_KGSL_DMA_TYPE_ION;
      } else {
         pdev->kgsl_dma_type = ADVK_KGSL_DMA_TYPE_NONE;
      }
   }

   pdev->instance = instance;
   pdev->render_path = vk_strdup(&instance->vk.alloc, kgsl_path,
                                 VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   pdev->local_fd = fd;
   pdev->kgsl_dma_fd = dma_fd;
   pdev->dev_id = dev_id;
   pdev->dev_info = *raw_info;
   pdev->info = &pdev->dev_info;
   pdev->chip = (raw_info->chip >= 8) ? A8XX : A7XX;

   fd_dev_check_gmem_size(&pdev->dev_id, info.gmem_sizebytes);
   pdev->gmem_size = info.gmem_sizebytes ? info.gmem_sizebytes : raw_info->gmem_size;
   pdev->gmem_base = gmem_iova;
   pdev->uche_trap_base = uche_trap_base;
   pdev->submitqueue_priority_count = 1;

   pdev->ubwc_config.highest_bank_bit = highest_bank_bit;
   switch (ubwc_version) {
   case KGSL_UBWC_1_0:
      pdev->ubwc_config.bank_swizzle_levels = 0x7;
      pdev->ubwc_config.macrotile_mode = FDL_MACROTILE_4_CHANNEL;
      break;
   case KGSL_UBWC_2_0:
   case KGSL_UBWC_3_0:
      pdev->ubwc_config.bank_swizzle_levels = 0x6;
      pdev->ubwc_config.macrotile_mode = FDL_MACROTILE_4_CHANNEL;
      break;
   case KGSL_UBWC_4_0:
   case KGSL_UBWC_5_0:
   case KGSL_UBWC_6_0:
      pdev->ubwc_config.bank_swizzle_levels = 0x6;
      pdev->ubwc_config.macrotile_mode = FDL_MACROTILE_8_CHANNEL;
      break;
   default:
      pdev->ubwc_config.bank_swizzle_levels = 0x6;
      pdev->ubwc_config.macrotile_mode = FDL_MACROTILE_8_CHANNEL;
      break;
   }

   pdev->has_vm_bind = false;
   pdev->has_set_iova = kgsl_is_memory_type_supported(fd, KGSL_MEMFLAGS_USE_CPU_MAP);
   pdev->has_preemption = true;
   pdev->has_cached_coherent = kgsl_is_memory_type_supported(
      fd, KGSL_MEMFLAGS_IOCOHERENT | (KGSL_CACHEMODE_WRITEBACK << KGSL_CACHEMODE_SHIFT));

   if (get_kgsl_prop(fd, KGSL_PROP_GPU_VA64_SIZE, &pdev->va_size, sizeof(pdev->va_size)) != VK_SUCCESS)
      pdev->va_size = UINT64_C(0x4000000000);
   pdev->va_start = UINT64_C(0x100000000);

   pdev->usable_gmem_size =
      fd6_calc_gmem_cache_offsets(pdev->info, (unsigned)pdev->gmem_size,
                                  &pdev->config_gmem, &pdev->config_sysmem);

   pdev->timeline_type = vk_sync_timeline_get_type(&advk_kgsl_sync_type);
   pdev->sync_types[0] = &advk_kgsl_sync_type;
   pdev->sync_types[1] = &pdev->timeline_type.sync;
   pdev->sync_types[2] = NULL;

   VkResult res = advk_physical_device_finish_init(instance, pdev);
   if (res != VK_SUCCESS) {
      if (dma_fd >= 0)
         close(dma_fd);
      close(fd);
      vk_free(&instance->vk.alloc, pdev->render_path);
      vk_free(&instance->vk.alloc, pdev);
      return res;
   }

   if (instance->debug_flags & ADVK_DEBUG_STARTUP) {
      mesa_logi("[ADVK-KGSL] enumerated /dev/kgsl-3d0: %s chip_id=0x%" PRIx64
                " gmem=%uKiB gmem_base=0x%" PRIx64 " uche_trap=0x%" PRIx64
                " ubwc=0x%x hbb=%u cached_coh=%d svm=%d dma_type=%d",
                pdev->name, pdev->dev_id.chip_id,
                (unsigned)(pdev->gmem_size / 1024), pdev->gmem_base,
                pdev->uche_trap_base, ubwc_version, highest_bank_bit,
                pdev->has_cached_coherent, pdev->has_set_iova, pdev->kgsl_dma_type);
   }

   list_addtail(&pdev->vk.link, &instance->vk.physical_devices.list);
   return VK_SUCCESS;
}

/* =========================================================================
 * Device, Queue, BO Allocation & Submission on KGSL
 * ========================================================================= */

VkResult
advk_msm_device_init(struct advk_device *dev)
{
   struct advk_physical_device *pdev = dev->pdev;
   int fd = open(pdev->render_path, O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return vk_errorf(dev->instance, VK_ERROR_INITIALIZATION_FAILED,
                       "ADVK KGSL failed to open %s: %s",
                       pdev->render_path, strerror(errno));

   dev->fd = fd;
   mtx_init(&dev->submit_mutex, mtx_plain);
   if (u_cnd_monotonic_init(&dev->timeline_cond) != thrd_success) {
      mtx_destroy(&dev->submit_mutex);
      close(fd);
      dev->fd = -1;
      return vk_error(dev->instance, VK_ERROR_INITIALIZATION_FAILED);
   }
   return VK_SUCCESS;
}

void
advk_msm_device_finish(struct advk_device *dev)
{
   u_cnd_monotonic_destroy(&dev->timeline_cond);
   mtx_destroy(&dev->submit_mutex);
   if (dev->fd >= 0) {
      close(dev->fd);
      dev->fd = -1;
   }
}

VkResult
advk_msm_queue_init(struct advk_device *dev, struct advk_queue *queue,
                    VkQueueGlobalPriority global_priority)
{
   (void)global_priority;
   struct kgsl_drawctxt_create req = {
      .flags = KGSL_CONTEXT_SAVE_GMEM |
               KGSL_CONTEXT_NO_GMEM_ALLOC |
               KGSL_CONTEXT_PREAMBLE,
   };
   if (safe_ioctl(dev->fd, IOCTL_KGSL_DRAWCTXT_CREATE, &req))
      return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                       "ADVK IOCTL_KGSL_DRAWCTXT_CREATE failed: %s", strerror(errno));

   queue->msm_queue_id = req.drawctxt_id;
   queue->fence = -1;
   queue->last_fence = 0;
   return VK_SUCCESS;
}

void
advk_msm_queue_finish(struct advk_device *dev, struct advk_queue *queue)
{
   if (queue->msm_queue_id) {
      struct kgsl_drawctxt_destroy req = {
         .drawctxt_id = queue->msm_queue_id,
      };
      safe_ioctl(dev->fd, IOCTL_KGSL_DRAWCTXT_DESTROY, &req);
      queue->msm_queue_id = 0;
      queue->fence = -1;
      queue->last_fence = 0;
   }
}

static VkResult
advk_bo_alloc_shareable_dmabuf(struct advk_device *dev,
                               uint64_t size,
                               struct advk_bo **out_bo)
{
   int dma_fd = dev->pdev->kgsl_dma_fd;
   int buf_fd = -1;

   switch (dev->pdev->kgsl_dma_type) {
   case ADVK_KGSL_DMA_TYPE_DMAHEAP: {
      struct dma_heap_allocation_data alloc = {
         .len = size,
         .fd_flags = O_RDWR | O_CLOEXEC,
      };
      if (safe_ioctl(dma_fd, DMA_HEAP_IOCTL_ALLOC, &alloc))
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "ADVK DMA_HEAP_IOCTL_ALLOC failed: %s", strerror(errno));
      buf_fd = (int)alloc.fd;
      break;
   }
   case ADVK_KGSL_DMA_TYPE_ION: {
      struct ion_new_allocation_data alloc = {
         .len = size,
         .heap_id_mask = ADVK_KGSL_ION_SYSTEM_HEAP_MASK,
         .flags = 0,
         .fd = -1,
      };
      if (safe_ioctl(dma_fd, ION_IOC_NEW_ALLOC, &alloc))
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "ADVK ION_IOC_NEW_ALLOC failed: %s", strerror(errno));
      buf_fd = alloc.fd;
      break;
   }
   case ADVK_KGSL_DMA_TYPE_ION_LEGACY: {
      struct ion_allocation_data alloc = {
         .len = size,
         .align = 4096,
         .heap_id_mask = ADVK_KGSL_ION_SYSTEM_HEAP_MASK,
         .flags = 0,
         .handle = -1,
      };
      if (safe_ioctl(dma_fd, ION_IOC_ALLOC, &alloc))
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "ADVK ION_IOC_ALLOC failed: %s", strerror(errno));
      struct ion_fd_data share = { .handle = alloc.handle, .fd = -1 };
      int ret = safe_ioctl(dma_fd, ION_IOC_SHARE, &share);
      struct ion_handle_data free_req = { .handle = alloc.handle };
      safe_ioctl(dma_fd, ION_IOC_FREE, &free_req);
      if (ret)
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "ADVK ION_IOC_SHARE failed: %s", strerror(errno));
      buf_fd = share.fd;
      break;
   }
   default:
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   VkResult res = advk_bo_import_dmabuf(dev, buf_fd, size, out_bo);
   close(buf_fd);
   return res;
}

VkResult
advk_bo_alloc(struct advk_device *dev,
              uint64_t size,
              uint32_t msm_flags,
              const char *name,
              struct advk_bo **out_bo,
              bool implicit_sync,
              uint64_t align,
              uint64_t fixed_iova)
{
   (void)name;
   size = align64(MAX2(size, UINT64_C(4096)), 4096);

   if (implicit_sync && fixed_iova == 0 && dev->pdev->kgsl_dma_fd >= 0) {
      VkResult res = advk_bo_alloc_shareable_dmabuf(dev, size, out_bo);
      if (res == VK_SUCCESS)
         return VK_SUCCESS;
      /* Fall back to native KGSL allocation if dma-heap fails. */
   }

   uint64_t kgsl_flags = 0;
   if (msm_flags & MSM_BO_CACHED_COHERENT) {
      kgsl_flags |= KGSL_MEMFLAGS_IOCOHERENT;
      kgsl_flags |= (uint64_t)KGSL_CACHEMODE_WRITEBACK << KGSL_CACHEMODE_SHIFT;
   } else {
      kgsl_flags |= (uint64_t)KGSL_CACHEMODE_WRITECOMBINE << KGSL_CACHEMODE_SHIFT;
   }

   kgsl_flags |= kgsl_align_flag(align);
   if (fixed_iova != 0)
      kgsl_flags |= KGSL_MEMFLAGS_USE_CPU_MAP;

   uint32_t id = 0;
   uint64_t mmapsize = 0;
   uint64_t gpuaddr = 0;

   if (kgsl_flags >> 32) {
      struct kgsl_gpuobj_alloc req = {
         .size = size,
         .flags = kgsl_flags,
      };
      if (safe_ioctl(dev->fd, IOCTL_KGSL_GPUOBJ_ALLOC, &req))
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "ADVK IOCTL_KGSL_GPUOBJ_ALLOC failed: %s", strerror(errno));

      struct kgsl_gpuobj_info info_req = { .id = req.id };
      if (safe_ioctl(dev->fd, IOCTL_KGSL_GPUOBJ_INFO, &info_req)) {
         int err = errno;
         struct kgsl_gpumem_free_id free_req = { .id = req.id };
         safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "ADVK IOCTL_KGSL_GPUOBJ_INFO failed: %s", strerror(err));
      }
      id = req.id;
      mmapsize = req.mmapsize;
      gpuaddr = info_req.gpuaddr;
   } else {
      struct kgsl_gpumem_alloc_id req = {
         .flags = (unsigned int)kgsl_flags,
         .size = size,
      };
      if (safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_ALLOC_ID, &req))
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "ADVK IOCTL_KGSL_GPUMEM_ALLOC_ID failed: %s", strerror(errno));
      id = req.id;
      mmapsize = req.mmapsize;
      gpuaddr = req.gpuaddr;
   }

   struct advk_bo *bo = static_cast<struct advk_bo *>(
      vk_zalloc(&dev->vk.alloc, sizeof(*bo), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE));
   if (!bo) {
      struct kgsl_gpumem_free_id free_req = { .id = id };
      safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   bo->gem_handle = id;
   bo->size = mmapsize;
   bo->iova = gpuaddr;
   bo->msm_flags = msm_flags;
   bo->implicit_sync = implicit_sync;
   bo->shared_fd = -1;
   bo->refcnt = 1;

   if (fixed_iova != 0) {
      uint64_t offset = (uint64_t)bo->gem_handle << 12;
      void *map = mmap(reinterpret_cast<void *>(fixed_iova), bo->size,
                       PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_FIXED_NOREPLACE, dev->fd, offset);
      if (map == MAP_FAILED || reinterpret_cast<uint64_t>(map) != fixed_iova) {
         if (map != MAP_FAILED)
            munmap(map, bo->size);
         struct kgsl_gpumem_free_id free_req = { .id = bo->gem_handle };
         safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
         vk_free(&dev->vk.alloc, bo);
         return VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
      }
      bo->map = map;
      bo->iova = reinterpret_cast<uint64_t>(map);
      bo->never_unmap = true;
   }

   *out_bo = bo;
   return VK_SUCCESS;
}

VkResult
advk_bo_import_dmabuf(struct advk_device *dev,
                      int prime_fd,
                      uint64_t size,
                      struct advk_bo **out_bo)
{
   (void)size;
   struct kgsl_gpuobj_import_dma_buf import_dmabuf = {
      .fd = (unsigned int)prime_fd,
   };
   struct kgsl_gpuobj_import req = {
      .priv = reinterpret_cast<uintptr_t>(&import_dmabuf),
      .priv_len = sizeof(import_dmabuf),
      .flags = 0,
      .type = KGSL_USER_MEM_TYPE_DMABUF,
   };
   if (safe_ioctl(dev->fd, IOCTL_KGSL_GPUOBJ_IMPORT, &req))
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "ADVK IOCTL_KGSL_GPUOBJ_IMPORT failed: %s", strerror(errno));

   struct kgsl_gpuobj_info info_req = { .id = req.id };
   if (safe_ioctl(dev->fd, IOCTL_KGSL_GPUOBJ_INFO, &info_req)) {
      struct kgsl_gpumem_free_id free_req = { .id = req.id };
      safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "ADVK IOCTL_KGSL_GPUOBJ_INFO(dmabuf) failed: %s", strerror(errno));
   }

   struct advk_bo *bo = static_cast<struct advk_bo *>(
      vk_zalloc(&dev->vk.alloc, sizeof(*bo), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE));
   if (!bo) {
      struct kgsl_gpumem_free_id free_req = { .id = req.id };
      safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   bo->gem_handle = req.id;
   bo->size = info_req.size;
   bo->iova = info_req.gpuaddr;
   bo->msm_flags = MSM_BO_WC;
   bo->implicit_sync = true;
   bo->shared_fd = os_dupfd_cloexec(prime_fd);
   bo->refcnt = 1;

   *out_bo = bo;
   return VK_SUCCESS;
}

int
advk_bo_export_dmabuf(struct advk_device *dev, struct advk_bo *bo)
{
   (void)dev;
   if (!bo || bo->shared_fd < 0)
      return -1;
   return os_dupfd_cloexec(bo->shared_fd);
}

void *
advk_bo_map(struct advk_device *dev, struct advk_bo *bo)
{
   if (bo->map)
      return bo->map;

   void *ptr = MAP_FAILED;
   if (bo->shared_fd < 0) {
      uint64_t offset = (uint64_t)bo->gem_handle << 12;
      ptr = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, offset);
   } else {
      ptr = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, bo->shared_fd, 0);
   }
   if (ptr == MAP_FAILED)
      return NULL;

   bo->map = ptr;
   return ptr;
}

void *
advk_bo_map_placed(struct advk_device *dev, struct advk_bo *bo, void *addr)
{
   void *ptr = MAP_FAILED;
   if (bo->shared_fd < 0) {
      uint64_t offset = (uint64_t)bo->gem_handle << 12;
      ptr = mmap(addr, bo->size, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_FIXED, dev->fd, offset);
   } else {
      ptr = mmap(addr, bo->size, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_FIXED, bo->shared_fd, 0);
   }
   if (ptr == MAP_FAILED)
      return NULL;
   return ptr;
}

void
advk_bo_unref(struct advk_device *dev, struct advk_bo *bo)
{
   if (!bo)
      return;
   if (p_atomic_dec_return(&bo->refcnt) > 0)
      return;

   if (bo->map) {
      munmap(bo->map, bo->size);
      bo->map = NULL;
   }
   if (bo->shared_fd >= 0) {
      close(bo->shared_fd);
      bo->shared_fd = -1;
   }
   struct kgsl_gpumem_free_id req = { .id = bo->gem_handle };
   safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &req);
   vk_free(&dev->vk.alloc, bo);
}

VkResult
advk_msm_device_check_status(struct advk_device *dev)
{
   if (dev->queue.msm_queue_id == 0)
      return VK_SUCCESS;

   uint32_t value = dev->queue.msm_queue_id;
   if (get_kgsl_prop(dev->fd, KGSL_PROP_GPU_RESET_STAT, &value, sizeof(value)) != VK_SUCCESS)
      return vk_device_set_lost(&dev->vk, "ADVK KGSL failed reading GPU reset status");

   if (value != KGSL_CTX_STAT_NO_ERROR &&
       value != KGSL_CTX_STAT_INNOCENT_CONTEXT_RESET_EXT) {
      dev->fault_count++;
      return vk_device_set_lost(&dev->vk, "ADVK KGSL GPU faulted or hung (stat=%u)", value);
   }
   return VK_SUCCESS;
}

VkResult
advk_msm_get_timestamp(struct advk_device *dev, uint64_t *ts)
{
   if (kgsl_read_calibrated_ts(dev->fd, ts) != 0)
      return VK_ERROR_DEVICE_LOST;
   return VK_SUCCESS;
}

VkResult
advk_msm_get_fault_count(struct advk_device *dev, uint64_t *faults)
{
   *faults = dev->fault_count;
   return VK_SUCCESS;
}

VkResult
advk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct advk_queue *queue = container_of(vk_queue, struct advk_queue, vk);
   struct advk_device *dev = queue->device;

   uint32_t total_entries = 0;
   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct advk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct advk_cmd_buffer, vk);
      for (uint32_t e = 0; e < cmd->cs.entry_count; e++) {
         if (cmd->cs.entries[e].size > 0)
            total_entries++;
      }
   }

   mtx_lock(&dev->submit_mutex);

   if (total_entries == 0) {
      /* Empty submit: merge waits + last queue submit without issuing an empty KGSL cmdbatch. */
      const struct advk_kgsl_syncobj *wait_sems[submit->wait_count + 1];
      for (uint32_t i = 0; i < submit->wait_count; i++) {
         wait_sems[i] = &container_of(submit->waits[i].sync, struct vk_advk_kgsl_sync, vk)->syncobj;
      }

      struct advk_kgsl_syncobj last_sync = {};
      if (queue->fence >= 0) {
         last_sync.state = ADVK_KGSL_SYNCOBJ_TS;
         last_sync.queue = queue;
         last_sync.timestamp = (uint32_t)queue->fence;
         last_sync.fd = -1;
      } else {
         kgsl_syncobj_init(&last_sync, true);
      }
      wait_sems[submit->wait_count] = &last_sync;

      struct advk_kgsl_syncobj merged = {};
      VkResult res = kgsl_syncobj_merge(dev, wait_sems, submit->wait_count + 1, &merged);
      if (res != VK_SUCCESS) {
         mtx_unlock(&dev->submit_mutex);
         return res;
      }

      if (submit->signal_count == 1) {
         struct advk_kgsl_syncobj *dst =
            &container_of(submit->signals[0].sync, struct vk_advk_kgsl_sync, vk)->syncobj;
         kgsl_syncobj_reset(dst);
         *dst = merged;
      } else if (submit->signal_count > 1) {
         struct advk_kgsl_syncobj copies[submit->signal_count];
         for (uint32_t i = 0; i < submit->signal_count; i++) {
            res = kgsl_syncobj_dup(dev, &merged, &copies[i]);
            if (res != VK_SUCCESS) {
               for (uint32_t j = 0; j < i; j++)
                  kgsl_syncobj_reset(&copies[j]);
               kgsl_syncobj_reset(&merged);
               mtx_unlock(&dev->submit_mutex);
               return res;
            }
         }
         for (uint32_t i = 0; i < submit->signal_count; i++) {
            struct advk_kgsl_syncobj *dst =
               &container_of(submit->signals[i].sync, struct vk_advk_kgsl_sync, vk)->syncobj;
            kgsl_syncobj_reset(dst);
            *dst = copies[i];
         }
         kgsl_syncobj_reset(&merged);
      } else {
         kgsl_syncobj_reset(&merged);
      }

      mtx_unlock(&dev->submit_mutex);
      u_cnd_monotonic_broadcast(&dev->timeline_cond);
      return VK_SUCCESS;
   }

   struct kgsl_command_object stack_cmds[16];
   struct kgsl_command_object *cmds = stack_cmds;
   if (total_entries > ARRAY_SIZE(stack_cmds)) {
      cmds = static_cast<struct kgsl_command_object *>(
         vk_alloc(&dev->vk.alloc, total_entries * sizeof(*cmds), 8,
                  VK_SYSTEM_ALLOCATION_SCOPE_COMMAND));
      if (!cmds) {
         mtx_unlock(&dev->submit_mutex);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
   }

   uint32_t cidx = 0;
   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct advk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct advk_cmd_buffer, vk);
      for (uint32_t e = 0; e < cmd->cs.entry_count; e++) {
         const struct advk_cs_entry *ent = &cmd->cs.entries[e];
         if (ent->size == 0)
            continue;
         cmds[cidx++] = (struct kgsl_command_object){
            .offset = 0,
            .gpuaddr = ent->bo->iova + ent->offset,
            .size = ent->size,
            .flags = KGSL_CMDLIST_IB,
            .id = ent->bo->gem_handle,
         };
      }
   }

   const struct advk_kgsl_syncobj *wait_sems[MAX2(submit->wait_count, 1u)];
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      wait_sems[i] = &container_of(submit->waits[i].sync, struct vk_advk_kgsl_sync, vk)->syncobj;
   }

   struct advk_kgsl_syncobj wait_sync = {};
   VkResult res = kgsl_syncobj_merge(dev, wait_sems, submit->wait_count, &wait_sync);
   if (res != VK_SUCCESS) {
      if (cmds != stack_cmds)
         vk_free(&dev->vk.alloc, cmds);
      mtx_unlock(&dev->submit_mutex);
      return res;
   }

   struct kgsl_cmd_syncpoint_timestamp ts_sp = {};
   struct kgsl_cmd_syncpoint_fence fn_sp = {};
   struct kgsl_command_syncpoint sp = {};
   bool has_sync = false;

   switch (wait_sync.state) {
   case ADVK_KGSL_SYNCOBJ_SIGNALED:
   case ADVK_KGSL_SYNCOBJ_UNSIGNALED:
      break;
   case ADVK_KGSL_SYNCOBJ_TS:
      ts_sp.context_id = wait_sync.queue->msm_queue_id;
      ts_sp.timestamp = wait_sync.timestamp;
      sp.type = KGSL_CMD_SYNCPOINT_TYPE_TIMESTAMP;
      sp.priv = reinterpret_cast<uintptr_t>(&ts_sp);
      sp.size = sizeof(ts_sp);
      has_sync = true;
      break;
   case ADVK_KGSL_SYNCOBJ_FD:
      fn_sp.fd = wait_sync.fd;
      sp.type = KGSL_CMD_SYNCPOINT_TYPE_FENCE;
      sp.priv = reinterpret_cast<uintptr_t>(&fn_sp);
      sp.size = sizeof(fn_sp);
      has_sync = true;
      break;
   }

   struct kgsl_gpu_command req = {
      .flags = KGSL_CMDBATCH_SUBMIT_IB_LIST,
      .cmdlist = reinterpret_cast<uintptr_t>(cmds),
      .cmdsize = sizeof(struct kgsl_command_object),
      .numcmds = cidx,
      .synclist = reinterpret_cast<uintptr_t>(&sp),
      .syncsize = sizeof(sp),
      .numsyncs = has_sync ? 1u : 0u,
      .context_id = queue->msm_queue_id,
   };

   int ret = safe_ioctl(dev->fd, IOCTL_KGSL_GPU_COMMAND, &req);
   int err = errno;

   kgsl_syncobj_reset(&wait_sync);
   if (cmds != stack_cmds)
      vk_free(&dev->vk.alloc, cmds);

   if (ret) {
      dev->fault_count++;
      mtx_unlock(&dev->submit_mutex);
      return vk_device_set_lost(&dev->vk, "ADVK IOCTL_KGSL_GPU_COMMAND failed: %s", strerror(err));
   }

   uint32_t timestamp = req.timestamp;
   p_atomic_set(&queue->fence, (int32_t)timestamp);
   queue->last_fence = timestamp;

   for (uint32_t i = 0; i < submit->signal_count; i++) {
      struct advk_kgsl_syncobj *dst =
         &container_of(submit->signals[i].sync, struct vk_advk_kgsl_sync, vk)->syncobj;
      kgsl_syncobj_reset(dst);
      dst->state = ADVK_KGSL_SYNCOBJ_TS;
      dst->queue = queue;
      dst->timestamp = timestamp;
      dst->fd = -1;
   }

   mtx_unlock(&dev->submit_mutex);
   u_cnd_monotonic_broadcast(&dev->timeline_cond);
   return VK_SUCCESS;
}
