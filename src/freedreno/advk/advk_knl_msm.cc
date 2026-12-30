/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Linux DRM/MSM kernel interface (VM_BIND + legacy IOVA/BO-list fallback).
 */

#include "advk_private.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm/msm/msm_common.h"
#include "util/os_misc.h"

static uint64_t
msm_get_param_or(int fd, uint32_t param, uint64_t fallback)
{
   uint64_t v = 0;
   if (msm_common_get_param(fd, MSM_PIPE_3D0, param, &v) != 0)
      return fallback;
   return v;
}

static VkResult
advk_vm_bind_op(struct advk_device *dev,
                uint32_t op,
                uint32_t gem_handle,
                uint64_t iova,
                uint64_t size)
{
   struct drm_msm_vm_bind req = {
      .flags = MSM_VM_BIND_FENCE_FD_OUT,
      .nr_ops = 1,
      .queue_id = dev->vm_bind_queue_id,
      .op_stride = sizeof(struct drm_msm_vm_bind_op),
      .op = {
         .op = op,
         .handle = gem_handle,
         .obj_offset = 0,
         .iova = iova,
         .range = size,
         .flags = 0,
      },
   };

   int ret = drmCommandWriteRead(dev->fd, DRM_MSM_VM_BIND, &req, sizeof(req));
   if (ret)
      return vk_device_set_lost(&dev->vk, "ADVK DRM_MSM_VM_BIND failed: %m");

   simple_mtx_lock(&dev->vm_bind_mtx);
   int old_fd = dev->vm_bind_fence_fd;
   dev->vm_bind_fence_fd = req.fence_fd;
   simple_mtx_unlock(&dev->vm_bind_mtx);

   if (old_fd >= 0)
      close(old_fd);

   return VK_SUCCESS;
}

static VkResult
advk_bo_add_to_legacy_list(struct advk_device *dev, struct advk_bo *bo)
{
   simple_mtx_lock(&dev->bo_list_mtx);
   if (dev->submit_bo_count == dev->submit_bo_capacity) {
      uint32_t new_cap = MAX2(dev->submit_bo_capacity * 2, 64u);
      auto *new_list = static_cast<struct drm_msm_gem_submit_bo *>(
         vk_realloc(&dev->vk.alloc, dev->submit_bo_list,
                    new_cap * sizeof(*dev->submit_bo_list), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE));
      auto **new_ptrs = static_cast<struct advk_bo **>(
         vk_realloc(&dev->vk.alloc, dev->submit_bo_ptrs,
                    new_cap * sizeof(*dev->submit_bo_ptrs), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE));
      if (!new_list || !new_ptrs) {
         if (new_list) dev->submit_bo_list = new_list;
         if (new_ptrs) dev->submit_bo_ptrs = new_ptrs;
         simple_mtx_unlock(&dev->bo_list_mtx);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      dev->submit_bo_list = new_list;
      dev->submit_bo_ptrs = new_ptrs;
      dev->submit_bo_capacity = new_cap;
   }

   uint32_t idx = dev->submit_bo_count++;
   dev->submit_bo_list[idx] = (struct drm_msm_gem_submit_bo){
      .flags = MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE |
               (bo->implicit_sync ? 0u : MSM_SUBMIT_BO_NO_IMPLICIT),
      .handle = bo->gem_handle,
      .presumed = bo->iova,
   };
   dev->submit_bo_ptrs[idx] = bo;
   if (bo->implicit_sync)
      dev->implicit_sync_bo_count++;
   bo->bo_list_idx = idx;
   simple_mtx_unlock(&dev->bo_list_mtx);
   return VK_SUCCESS;
}

static void
advk_bo_remove_from_legacy_list(struct advk_device *dev, struct advk_bo *bo)
{
   simple_mtx_lock(&dev->bo_list_mtx);
   uint32_t idx = bo->bo_list_idx;
   uint32_t last = dev->submit_bo_count - 1;
   if (bo->implicit_sync && dev->implicit_sync_bo_count > 0)
      dev->implicit_sync_bo_count--;
   if (idx < last) {
      dev->submit_bo_list[idx] = dev->submit_bo_list[last];
      dev->submit_bo_ptrs[idx] = dev->submit_bo_ptrs[last];
      dev->submit_bo_ptrs[idx]->bo_list_idx = idx;
   }
   dev->submit_bo_count--;
   simple_mtx_unlock(&dev->bo_list_mtx);
}

VkResult
advk_msm_probe_device(struct advk_instance *instance,
                      int fd,
                      const char *render_path,
                      dev_t render_dev,
                      dev_t primary_dev,
                      bool has_primary,
                      struct advk_physical_device **out_pdev)
{
   drmVersionPtr ver = drmGetVersion(fd);
   if (!ver)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   bool is_msm = ver->name && strcmp(ver->name, "msm") == 0;
   int major = ver->version_major;
   int minor = ver->version_minor;
   drmFreeVersion(ver);

   if (!is_msm || major != 1 || minor < 6)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   struct fd_dev_id dev_id = {0};
   uint64_t val = 0;
   if (msm_common_get_param(fd, MSM_PIPE_3D0, MSM_PARAM_GPU_ID, &val) != 0)
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   dev_id.gpu_id = val;

   if (msm_common_get_param(fd, MSM_PIPE_3D0, MSM_PARAM_CHIP_ID, &dev_id.chip_id) != 0)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   const struct fd_dev_info *raw_info = fd_dev_info_raw(&dev_id);
   if (!raw_info || raw_info->chip < 7 || raw_info->chip > 8) {
      /* ADVK strictly targets modern Adreno A7xx / A8xx GPUs. */
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   struct advk_physical_device *pdev = static_cast<struct advk_physical_device *>(
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE));
   if (!pdev)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   pdev->instance = instance;
   pdev->render_path = vk_strdup(&instance->vk.alloc, render_path,
                                 VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   pdev->render_dev = render_dev;
   pdev->primary_dev = primary_dev;
   pdev->has_primary = has_primary;
   pdev->msm_major = major;
   pdev->msm_minor = minor;
   pdev->dev_id = dev_id;
   pdev->dev_info = *raw_info;
   pdev->info = &pdev->dev_info;
   pdev->chip = (raw_info->chip >= 8) ? A8XX : A7XX;

   pdev->gmem_size = msm_get_param_or(fd, MSM_PARAM_GMEM_SIZE, raw_info->gmem_size);
   pdev->gmem_base = msm_get_param_or(fd, MSM_PARAM_GMEM_BASE, 0);
   pdev->uche_trap_base = msm_get_param_or(fd, MSM_PARAM_UCHE_TRAP_BASE, UINT64_C(0x1fffffffff000));
   pdev->submitqueue_priority_count = (uint32_t)MAX2(msm_get_param_or(fd, MSM_PARAM_PRIORITIES, 1), 1ULL);

   pdev->ubwc_config.highest_bank_bit = (unsigned)msm_get_param_or(fd, MSM_PARAM_HIGHEST_BANK_BIT, 0);
   pdev->ubwc_config.bank_swizzle_levels = (unsigned)msm_get_param_or(fd, MSM_PARAM_UBWC_SWIZZLE, ~0u);
   pdev->ubwc_config.macrotile_mode = static_cast<enum fdl_macrotile_mode>(
      msm_get_param_or(fd, MSM_PARAM_MACROTILE_MODE, FDL_MACROTILE_INVALID));

   pdev->has_vm_bind = (msm_common_set_param(fd, MSM_PIPE_3D0, MSM_PARAM_EN_VM_BIND, 1, 0) == 0);
   pdev->has_set_iova =
      (msm_common_get_va_prop(fd, MSM_PIPE_3D0, &pdev->va_start, &pdev->va_size) == 0);
   pdev->has_preemption =
      msm_common_has_preemption(fd, pdev->submitqueue_priority_count / 2);

   uint64_t page_sz = 4096;
   os_get_page_size(&page_sz);
   pdev->has_cached_coherent =
      (minor >= 8) && msm_common_is_memory_type_supported(fd, page_sz, MSM_BO_CACHED_COHERENT);

   pdev->usable_gmem_size =
      fd6_calc_gmem_cache_offsets(pdev->info, (unsigned)pdev->gmem_size,
                                  &pdev->config_gmem, &pdev->config_sysmem);

   pdev->syncobj_type = vk_drm_syncobj_get_type(fd);
   if (!(pdev->syncobj_type.features & VK_SYNC_FEATURE_TIMELINE)) {
      pdev->timeline_type = vk_sync_timeline_get_type(&pdev->syncobj_type);
      pdev->sync_types[0] = &pdev->syncobj_type;
      pdev->sync_types[1] = &pdev->timeline_type.sync;
      pdev->sync_types[2] = NULL;
   } else {
      pdev->sync_types[0] = &pdev->syncobj_type;
      pdev->sync_types[1] = NULL;
   }

   *out_pdev = pdev;
   return VK_SUCCESS;
}

VkResult
advk_msm_device_init(struct advk_device *dev)
{
   struct advk_physical_device *pdev = dev->pdev;
   int fd = open(pdev->render_path, O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return vk_errorf(dev->instance, VK_ERROR_INITIALIZATION_FAILED,
                       "ADVK failed to open %s: %m", pdev->render_path);

   dev->fd = fd;
   dev->vm_bind_fence_fd = -1;
   simple_mtx_init(&dev->vm_bind_mtx, mtx_plain);
   simple_mtx_init(&dev->vma_mtx, mtx_plain);
   simple_mtx_init(&dev->bo_list_mtx, mtx_plain);

   if (pdev->has_vm_bind) {
      if (msm_common_set_param(fd, MSM_PIPE_3D0, MSM_PARAM_EN_VM_BIND, 1, 0) != 0) {
         close(fd);
         return vk_errorf(dev->instance, VK_ERROR_INITIALIZATION_FAILED,
                          "ADVK failed to enable MSM VM_BIND");
      }
      struct drm_msm_submitqueue sq = {
         .flags = MSM_SUBMITQUEUE_VM_BIND,
         .prio = 0,
      };
      if (drmCommandWriteRead(fd, DRM_MSM_SUBMITQUEUE_NEW, &sq, sizeof(sq)) != 0) {
         close(fd);
         return vk_errorf(dev->instance, VK_ERROR_INITIALIZATION_FAILED,
                          "ADVK failed to create VM_BIND queue");
      }
      dev->vm_bind_queue_id = sq.id;
   }

   if (pdev->has_set_iova || pdev->has_vm_bind) {
      uint64_t va_start = MAX2(pdev->va_start, UINT64_C(0x100000));
      uint64_t va_end = pdev->va_start + pdev->va_size;
      /* Keep 64 MiB below the top for UCHE trap / guard space. */
      uint64_t va_len = (va_end > va_start + (64ULL << 20))
                           ? (va_end - va_start - (64ULL << 20))
                           : pdev->va_size;
      util_vma_heap_init(&dev->vma, va_start, va_len);
   }

   msm_common_get_param(fd, MSM_PIPE_3D0, MSM_PARAM_FAULTS, &dev->fault_count);
   dev->vk.copy_sync_payloads = vk_drm_syncobj_copy_payloads;
   return VK_SUCCESS;
}

void
advk_msm_device_finish(struct advk_device *dev)
{
   if (dev->vm_bind_fence_fd >= 0) {
      close(dev->vm_bind_fence_fd);
      dev->vm_bind_fence_fd = -1;
   }
   if (dev->pdev->has_vm_bind && dev->vm_bind_queue_id) {
      drmCommandWrite(dev->fd, DRM_MSM_SUBMITQUEUE_CLOSE,
                      &dev->vm_bind_queue_id, sizeof(uint32_t));
   }
   if (dev->pdev->has_set_iova || dev->pdev->has_vm_bind)
      util_vma_heap_finish(&dev->vma);
   vk_free(&dev->vk.alloc, dev->submit_bo_list);
   vk_free(&dev->vk.alloc, dev->submit_bo_ptrs);
   simple_mtx_destroy(&dev->bo_list_mtx);
   simple_mtx_destroy(&dev->vma_mtx);
   simple_mtx_destroy(&dev->vm_bind_mtx);
   if (dev->fd >= 0)
      close(dev->fd);
}

VkResult
advk_msm_queue_init(struct advk_device *dev, struct advk_queue *queue,
                    VkQueueGlobalPriority global_priority)
{
   uint32_t max_prio = MAX2(dev->pdev->submitqueue_priority_count, 1u);
   uint32_t prio = max_prio / 2;
   switch (global_priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_REALTIME:
      prio = 0;
      break;
   case VK_QUEUE_GLOBAL_PRIORITY_HIGH:
      prio = (max_prio > 2) ? 1 : 0;
      break;
   case VK_QUEUE_GLOBAL_PRIORITY_LOW:
      prio = max_prio - 1;
      break;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM:
   default:
      prio = max_prio / 2;
      break;
   }
   struct drm_msm_submitqueue req = {
      .flags = dev->pdev->has_preemption ? MSM_SUBMITQUEUE_ALLOW_PREEMPT : 0u,
      .prio = prio,
   };
   if (drmCommandWriteRead(dev->fd, DRM_MSM_SUBMITQUEUE_NEW, &req, sizeof(req)) != 0) {
      /* Retry with default medium priority if CAP_SYS_NICE was required. */
      req.prio = max_prio / 2;
      if (drmCommandWriteRead(dev->fd, DRM_MSM_SUBMITQUEUE_NEW, &req, sizeof(req)) != 0)
         return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                          "ADVK DRM_MSM_SUBMITQUEUE_NEW failed: %m");
   }
   queue->msm_queue_id = req.id;
   return VK_SUCCESS;
}

void
advk_msm_queue_finish(struct advk_device *dev, struct advk_queue *queue)
{
   if (queue->msm_queue_id) {
      drmCommandWrite(dev->fd, DRM_MSM_SUBMITQUEUE_CLOSE,
                      &queue->msm_queue_id, sizeof(uint32_t));
      queue->msm_queue_id = 0;
      queue->last_fence = 0;
   }
}

static VkResult
advk_bo_bind_iova(struct advk_device *dev, struct advk_bo *bo,
                  uint64_t align = 4096, uint64_t fixed_iova = 0)
{
   if (dev->pdev->has_vm_bind || dev->pdev->has_set_iova) {
      align = MAX2(align, UINT64_C(4096));
      simple_mtx_lock(&dev->vma_mtx);
      if (fixed_iova != 0) {
         bool ok = util_vma_heap_alloc_addr(&dev->vma, fixed_iova, bo->size);
         bo->iova = ok ? fixed_iova : 0;
      } else {
         bo->iova = util_vma_heap_alloc(&dev->vma, bo->size, align);
      }
      simple_mtx_unlock(&dev->vma_mtx);
      if (!bo->iova)
         return fixed_iova ? VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS
                           : VK_ERROR_OUT_OF_DEVICE_MEMORY;

      if (dev->pdev->has_vm_bind) {
         VkResult res = advk_vm_bind_op(dev, MSM_VM_BIND_OP_MAP, bo->gem_handle,
                                        bo->iova, bo->size);
         if (res != VK_SUCCESS) {
            simple_mtx_lock(&dev->vma_mtx);
            util_vma_heap_free(&dev->vma, bo->iova, bo->size);
            simple_mtx_unlock(&dev->vma_mtx);
            return res;
         }
      } else {
         struct drm_msm_gem_info info = {
            .handle = bo->gem_handle,
            .info = MSM_INFO_SET_IOVA,
            .value = bo->iova,
         };
         if (drmCommandWriteRead(dev->fd, DRM_MSM_GEM_INFO, &info, sizeof(info)) != 0) {
            simple_mtx_lock(&dev->vma_mtx);
            util_vma_heap_free(&dev->vma, bo->iova, bo->size);
            simple_mtx_unlock(&dev->vma_mtx);
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
         }
      }
   } else {
      if (msm_common_gem_info_get(dev->fd, bo->gem_handle, MSM_INFO_GET_IOVA, &bo->iova) != 0 ||
          !bo->iova)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   if (!dev->pdev->has_vm_bind) {
      VkResult res = advk_bo_add_to_legacy_list(dev, bo);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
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
   align = MAX2(align, UINT64_C(4096));
   size = align64(MAX2(size, UINT64_C(4096)), 4096);
   uint32_t handle = 0;
   if (msm_common_gem_new(dev->fd, size, msm_flags, &handle) != 0)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (name)
      msm_common_bo_set_name(dev->fd, handle, name, strlen(name));

   struct advk_bo *bo = static_cast<struct advk_bo *>(
      vk_zalloc(&dev->vk.alloc, sizeof(*bo), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE));
   if (!bo) {
      msm_common_gem_close(dev->fd, handle);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   bo->gem_handle = handle;
   bo->size = size;
   bo->msm_flags = msm_flags;
   bo->implicit_sync = implicit_sync;
   bo->refcnt = 1;

   VkResult res = advk_bo_bind_iova(dev, bo, align, fixed_iova);
   if (res != VK_SUCCESS) {
      msm_common_gem_close(dev->fd, handle);
      vk_free(&dev->vk.alloc, bo);
      return res;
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
   uint32_t handle = 0;
   if (drmPrimeFDToHandle(dev->fd, prime_fd, &handle) != 0)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   off_t fd_size = lseek(prime_fd, 0, SEEK_END);
   if (fd_size > 0 && (uint64_t)fd_size > size)
      size = (uint64_t)fd_size;
   size = align64(MAX2(size, UINT64_C(4096)), 4096);

   struct advk_bo *bo = static_cast<struct advk_bo *>(
      vk_zalloc(&dev->vk.alloc, sizeof(*bo), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE));
   if (!bo) {
      msm_common_gem_close(dev->fd, handle);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   bo->gem_handle = handle;
   bo->size = size;
   bo->msm_flags = MSM_BO_WC;
   bo->implicit_sync = true;
   bo->refcnt = 1;

   VkResult res = advk_bo_bind_iova(dev, bo);
   if (res != VK_SUCCESS) {
      msm_common_gem_close(dev->fd, handle);
      vk_free(&dev->vk.alloc, bo);
      return res;
   }

   *out_bo = bo;
   return VK_SUCCESS;
}

int
advk_bo_export_dmabuf(struct advk_device *dev, struct advk_bo *bo)
{
   int prime_fd = -1;
   if (drmPrimeHandleToFD(dev->fd, bo->gem_handle, DRM_CLOEXEC | DRM_RDWR, &prime_fd) != 0)
      return -1;
   return prime_fd;
}

void *
advk_bo_map(struct advk_device *dev, struct advk_bo *bo)
{
   if (bo->map)
      return bo->map;

   uint64_t offset = 0;
   if (msm_common_gem_info_get(dev->fd, bo->gem_handle, MSM_INFO_GET_OFFSET, &offset) != 0)
      return NULL;

   void *ptr = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, offset);
   if (ptr == MAP_FAILED)
      return NULL;

   bo->map = ptr;
   return ptr;
}

void *
advk_bo_map_placed(struct advk_device *dev, struct advk_bo *bo, void *addr)
{
   uint64_t offset = 0;
   if (msm_common_gem_info_get(dev->fd, bo->gem_handle, MSM_INFO_GET_OFFSET, &offset) != 0)
      return NULL;

   void *ptr = mmap(addr, bo->size, PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_FIXED, dev->fd, offset);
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

   if (dev->pdev->has_vm_bind) {
      if (bo->iova) {
         advk_vm_bind_op(dev, MSM_VM_BIND_OP_UNMAP, 0, bo->iova, bo->size);
         simple_mtx_lock(&dev->vma_mtx);
         util_vma_heap_free(&dev->vma, bo->iova, bo->size);
         simple_mtx_unlock(&dev->vma_mtx);
      }
   } else {
      advk_bo_remove_from_legacy_list(dev, bo);
      if (dev->pdev->has_set_iova && bo->iova) {
         /* Ensure GPU is idle before releasing VMA on legacy path. */
         if (dev->queue.msm_queue_id && dev->queue.last_fence)
            msm_common_wait_fence(dev->fd, dev->queue.msm_queue_id,
                                  dev->queue.last_fence, 3000000000ULL);
         struct drm_msm_gem_info req = {
            .handle = bo->gem_handle,
            .info = MSM_INFO_SET_IOVA,
            .value = 0,
         };
         drmCommandWriteRead(dev->fd, DRM_MSM_GEM_INFO, &req, sizeof(req));
         simple_mtx_lock(&dev->vma_mtx);
         util_vma_heap_free(&dev->vma, bo->iova, bo->size);
         simple_mtx_unlock(&dev->vma_mtx);
      }
   }

   msm_common_gem_close(dev->fd, bo->gem_handle);
   vk_free(&dev->vk.alloc, bo);
}

VkResult
advk_msm_device_check_status(struct advk_device *dev)
{
   uint64_t prev = dev->fault_count;
   if (msm_common_get_param(dev->fd, MSM_PIPE_3D0, MSM_PARAM_FAULTS, &dev->fault_count) != 0)
      return vk_device_set_lost(&dev->vk, "ADVK failed reading GPU fault count");
   if (dev->fault_count != prev)
      return vk_device_set_lost(&dev->vk, "ADVK GPU fault detected");
   return VK_SUCCESS;
}

VkResult
advk_msm_get_timestamp(struct advk_device *dev, uint64_t *ts)
{
   if (msm_common_get_param(dev->fd, MSM_PIPE_3D0, MSM_PARAM_TIMESTAMP, ts) != 0)
      return VK_ERROR_DEVICE_LOST;
   return VK_SUCCESS;
}

VkResult
advk_msm_get_fault_count(struct advk_device *dev, uint64_t *faults)
{
   if (msm_common_get_param(dev->fd, MSM_PIPE_3D0, MSM_PARAM_FAULTS, faults) != 0)
      return VK_ERROR_DEVICE_LOST;
   return VK_SUCCESS;
}

VkResult
advk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct advk_queue *queue = container_of(vk_queue, struct advk_queue, vk);
   struct advk_device *dev = queue->device;
   const bool has_vm_bind = dev->pdev->has_vm_bind;

   uint32_t total_entries = 0;
   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct advk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct advk_cmd_buffer, vk);
      total_entries += cmd->cs.entry_count;
   }

   struct drm_msm_gem_submit_cmd stack_cmds[16];
   struct drm_msm_syncobj stack_in[8];
   struct drm_msm_syncobj stack_out[8];
   struct drm_msm_gem_submit_cmd *cmds = NULL;
   if (total_entries > 0) {
      if (total_entries <= ARRAY_SIZE(stack_cmds)) {
         cmds = stack_cmds;
      } else {
         cmds = static_cast<struct drm_msm_gem_submit_cmd *>(
            vk_alloc(&dev->vk.alloc, total_entries * sizeof(*cmds), 8,
                     VK_SYSTEM_ALLOCATION_SCOPE_COMMAND));
         if (!cmds)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
   }

   struct drm_msm_syncobj *in_syncs = NULL;
   struct drm_msm_syncobj *out_syncs = NULL;

   if (submit->wait_count > 0) {
      if (submit->wait_count <= ARRAY_SIZE(stack_in)) {
         in_syncs = stack_in;
      } else {
         in_syncs = static_cast<struct drm_msm_syncobj *>(
            vk_alloc(&dev->vk.alloc, submit->wait_count * sizeof(*in_syncs), 8,
                     VK_SYSTEM_ALLOCATION_SCOPE_COMMAND));
         if (!in_syncs) {
            if (cmds != stack_cmds)
               vk_free(&dev->vk.alloc, cmds);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      for (uint32_t i = 0; i < submit->wait_count; i++) {
         struct vk_drm_syncobj *so = vk_sync_as_drm_syncobj(submit->waits[i].sync);
         in_syncs[i] = (struct drm_msm_syncobj){
            .handle = so->syncobj,
            .flags = 0,
            .point = submit->waits[i].wait_value,
         };
      }
   }

   if (submit->signal_count > 0) {
      if (submit->signal_count <= ARRAY_SIZE(stack_out)) {
         out_syncs = stack_out;
      } else {
         out_syncs = static_cast<struct drm_msm_syncobj *>(
            vk_alloc(&dev->vk.alloc, submit->signal_count * sizeof(*out_syncs), 8,
                     VK_SYSTEM_ALLOCATION_SCOPE_COMMAND));
         if (!out_syncs) {
            if (in_syncs != stack_in)
               vk_free(&dev->vk.alloc, in_syncs);
            if (cmds != stack_cmds)
               vk_free(&dev->vk.alloc, cmds);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      for (uint32_t i = 0; i < submit->signal_count; i++) {
         struct vk_drm_syncobj *so = vk_sync_as_drm_syncobj(submit->signals[i].sync);
         out_syncs[i] = (struct drm_msm_syncobj){
            .handle = so->syncobj,
            .flags = 0,
            .point = submit->signals[i].signal_value,
         };
      }
   }

   uint32_t flags = MSM_PIPE_3D0;
   if (submit->wait_count > 0)
      flags |= MSM_SUBMIT_SYNCOBJ_IN;
   if (submit->signal_count > 0)
      flags |= MSM_SUBMIT_SYNCOBJ_OUT;

   if (has_vm_bind) {
      uint32_t cidx = 0;
      for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
         struct advk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct advk_cmd_buffer, vk);
         for (uint32_t e = 0; e < cmd->cs.entry_count; e++) {
            const struct advk_cs_entry *ent = &cmd->cs.entries[e];
            cmds[cidx++] = (struct drm_msm_gem_submit_cmd){
               .type = MSM_SUBMIT_CMD_BUF,
               .submit_idx = 0,
               .submit_offset = 0,
               .size = ent->size,
               .pad = 0,
               .nr_relocs = 0,
               .iova = ent->bo->iova + ent->offset,
            };
         }
      }

      simple_mtx_lock(&dev->vm_bind_mtx);
      int fence_fd = dev->vm_bind_fence_fd;
      if (fence_fd >= 0)
         flags |= MSM_SUBMIT_FENCE_FD_IN;

      struct drm_msm_gem_submit req = {
         .flags = flags,
         .fence = 0,
         .nr_bos = 0,
         .nr_cmds = total_entries,
         .bos = 0,
         .cmds = (uint64_t)(uintptr_t)cmds,
         .fence_fd = fence_fd,
         .queueid = queue->msm_queue_id,
         .in_syncobjs = (uint64_t)(uintptr_t)in_syncs,
         .out_syncobjs = (uint64_t)(uintptr_t)out_syncs,
         .nr_in_syncobjs = submit->wait_count,
         .nr_out_syncobjs = submit->signal_count,
         .syncobj_stride = sizeof(struct drm_msm_syncobj),
      };

      int ret = drmCommandWriteRead(dev->fd, DRM_MSM_GEM_SUBMIT, &req, sizeof(req));
      simple_mtx_unlock(&dev->vm_bind_mtx);

      if (out_syncs != stack_out)
         vk_free(&dev->vk.alloc, out_syncs);
      if (in_syncs != stack_in)
         vk_free(&dev->vk.alloc, in_syncs);
      if (cmds != stack_cmds)
         vk_free(&dev->vk.alloc, cmds);

      if (ret)
         return vk_device_set_lost(&dev->vk, "ADVK DRM_MSM_GEM_SUBMIT (VM_BIND) failed: %m");
      queue->last_fence = req.fence;
      return VK_SUCCESS;
   } else {
      simple_mtx_lock(&dev->bo_list_mtx);
      if (dev->implicit_sync_bo_count == 0)
         flags |= MSM_SUBMIT_NO_IMPLICIT;

      uint32_t cidx = 0;
      for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
         struct advk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct advk_cmd_buffer, vk);
         for (uint32_t e = 0; e < cmd->cs.entry_count; e++) {
            const struct advk_cs_entry *ent = &cmd->cs.entries[e];
            cmds[cidx++] = (struct drm_msm_gem_submit_cmd){
               .type = MSM_SUBMIT_CMD_BUF,
               .submit_idx = ent->bo->bo_list_idx,
               .submit_offset = ent->offset,
               .size = ent->size,
               .pad = 0,
               .nr_relocs = 0,
               .relocs = 0,
            };
         }
      }

      struct drm_msm_gem_submit req = {
         .flags = flags,
         .fence = 0,
         .nr_bos = total_entries ? dev->submit_bo_count : 0,
         .nr_cmds = total_entries,
         .bos = (uint64_t)(uintptr_t)dev->submit_bo_list,
         .cmds = (uint64_t)(uintptr_t)cmds,
         .fence_fd = -1,
         .queueid = queue->msm_queue_id,
         .in_syncobjs = (uint64_t)(uintptr_t)in_syncs,
         .out_syncobjs = (uint64_t)(uintptr_t)out_syncs,
         .nr_in_syncobjs = submit->wait_count,
         .nr_out_syncobjs = submit->signal_count,
         .syncobj_stride = sizeof(struct drm_msm_syncobj),
      };

      int ret = drmCommandWriteRead(dev->fd, DRM_MSM_GEM_SUBMIT, &req, sizeof(req));
      simple_mtx_unlock(&dev->bo_list_mtx);

      if (dev->instance->debug_flags & ADVK_DEBUG_SYNC) {
         mesa_logi("[ADVK:SYNC] submit legacy cmds=%u bos=%u impl_sync=%u in_sync=%u out_sync=%u ret=%d fence=%u",
                   total_entries, req.nr_bos, dev->implicit_sync_bo_count,
                   submit->wait_count, submit->signal_count, ret, req.fence);
      }

      if (out_syncs != stack_out)
         vk_free(&dev->vk.alloc, out_syncs);
      if (in_syncs != stack_in)
         vk_free(&dev->vk.alloc, in_syncs);
      if (cmds != stack_cmds)
         vk_free(&dev->vk.alloc, cmds);

      if (ret)
         return vk_device_set_lost(&dev->vk, "ADVK DRM_MSM_GEM_SUBMIT failed: %m");
      queue->last_fence = req.fence;
      return VK_SUCCESS;
   }
}
