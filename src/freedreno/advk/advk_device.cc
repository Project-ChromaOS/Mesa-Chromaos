/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Device, Queue, DeviceMemory, Buffer & BufferView.
 */

#include "advk_private.h"

#include "vk_query_pool.h"
#include <unistd.h>

static VkResult
advk_init_device_bos(struct advk_device *dev)
{
   VkResult res = advk_bo_alloc(dev, sizeof(struct advk_global_bo_layout),
                                MSM_BO_WC, "advk_global", &dev->global_bo);
   if (res != VK_SUCCESS)
      return res;

   dev->global_map = static_cast<struct advk_global_bo_layout *>(
      advk_bo_map(dev, dev->global_bo));
   if (!dev->global_map)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   memset(dev->global_map, 0, sizeof(*dev->global_map));
   dev->global_map->dummy_vtx_data[3] = 0x3f800000u; /* (0, 0, 0, 1.0f) */
   dev->global_map->dummy_vtx_data[7] = 1u;          /* (0, 0, 0, 1u) */

   /* Populate the 6 built-in Vulkan border color entries in global BO. */
   for (uint32_t i = 0; i < ADVK_BUILTIN_BCOLOR_COUNT; i++) {
      VkBorderColor bc = static_cast<VkBorderColor>(i);
      VkClearColorValue val = vk_border_color_value(bc);
      advk_pack_border_color(&dev->global_map->bcolor_builtin[i],
                             &val, vk_border_color_is_int(bc));
   }

   /* Pre-allocate per-SP private memory (for IR-Next ldp/stp spilling). */
   dev->pvtmem_per_fiber_size = 512;
   uint32_t per_sp = align(dev->pvtmem_per_fiber_size * dev->pdev->info->fibers_per_sp,
                           1u << 12);
   dev->pvtmem_per_sp_size = per_sp;
   uint64_t total_pvt = (uint64_t)per_sp * dev->pdev->info->num_sp_cores;
   res = advk_bo_alloc(dev, MAX2(total_pvt, UINT64_C(65536)), MSM_BO_WC,
                       "advk_pvtmem", &dev->pvtmem_bo);
   return res;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateDevice(VkPhysicalDevice physicalDevice,
                  const VkDeviceCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkDevice *pDevice)
{
   VK_FROM_HANDLE(advk_physical_device, pdev, physicalDevice);

   struct advk_device *dev = static_cast<struct advk_device *>(
      vk_zalloc2(&pdev->instance->vk.alloc, pAllocator, sizeof(*dev), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE));
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   dev->pdev = pdev;
   dev->instance = pdev->instance;
   dev->fd = -1;
   simple_mtx_init(&dev->bcolor_mtx, mtx_plain);
   simple_mtx_init(&dev->vsc_mtx, mtx_plain);

   struct vk_device_dispatch_table dispatch_table;
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &advk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &wsi_device_entrypoints, false);

   VkResult res = vk_device_init(&dev->vk, &pdev->vk, &dispatch_table,
                                 pCreateInfo, pAllocator);
   if (res != VK_SUCCESS) {
      vk_free2(&pdev->instance->vk.alloc, pAllocator, dev);
      return res;
   }

   dev->vk.command_buffer_ops = &advk_cmd_buffer_ops;
   dev->vk.check_status = [](struct vk_device *vk_dev) {
      return advk_msm_device_check_status(container_of(vk_dev, struct advk_device, vk));
   };

   res = advk_msm_device_init(dev);
   if (res != VK_SUCCESS)
      goto fail_device;

   vk_device_set_drm_fd(&dev->vk, dev->fd);

   res = advk_init_device_bos(dev);
   if (res != VK_SUCCESS)
      goto fail_msm;

   advk_build_init_ib(dev);

   /* Initialize single universal graphics+compute+transfer queue. */
   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *qci = &pCreateInfo->pQueueCreateInfos[i];
      if (qci->queueFamilyIndex == 0 && qci->queueCount > 0) {
         res = vk_queue_init(&dev->queue.vk, &dev->vk, qci, 0);
         if (res != VK_SUCCESS)
            goto fail_bos;
         dev->queue.device = dev;
         dev->queue.vk.driver_submit = advk_queue_submit;
         const VkDeviceQueueGlobalPriorityCreateInfo *gp =
            vk_find_struct_const(qci->pNext, DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
         VkQueueGlobalPriority prio =
            gp ? gp->globalPriority : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
         res = advk_msm_queue_init(dev, &dev->queue, prio);
         if (res != VK_SUCCESS) {
            vk_queue_finish(&dev->queue.vk);
            goto fail_bos;
         }
         break;
      }
   }

   *pDevice = advk_device_to_handle(dev);
   return VK_SUCCESS;

fail_bos:
   advk_bo_unref(dev, dev->pvtmem_bo);
   advk_bo_unref(dev, dev->global_bo);
fail_msm:
   advk_msm_device_finish(dev);
fail_device:
   simple_mtx_destroy(&dev->vsc_mtx);
   simple_mtx_destroy(&dev->bcolor_mtx);
   vk_device_finish(&dev->vk);
   vk_free(&dev->vk.alloc, dev);
   return res;
}

VkResult
advk_device_get_vsc_bos(struct advk_device *dev,
                        struct advk_cmd_buffer *cmd,
                        uint32_t draw_bytes,
                        uint32_t prim_bytes,
                        uint64_t *out_draw_iova,
                        uint64_t *out_prim_iova,
                        uint32_t *out_slot)
{
   draw_bytes = align(MAX2(draw_bytes, 256u * 1024u), 65536u);
   prim_bytes = align(MAX2(prim_bytes, 1024u * 1024u), 65536u);

   simple_mtx_lock(&dev->vsc_mtx);

   uint32_t slot = dev->vsc_slot_next++ % ADVK_VSC_SLOTS;

   if (!dev->vsc_draw_bo[slot] || dev->vsc_draw_bo_size[slot] < draw_bytes) {
      struct advk_bo *new_bo = NULL;
      VkResult res = advk_bo_alloc(dev, draw_bytes, MSM_BO_WC, "advk_vsc_draw", &new_bo);
      if (res != VK_SUCCESS) {
         simple_mtx_unlock(&dev->vsc_mtx);
         return res;
      }
      if (dev->vsc_draw_bo[slot])
         advk_bo_unref(dev, dev->vsc_draw_bo[slot]);
      dev->vsc_draw_bo[slot] = new_bo;
      dev->vsc_draw_bo_size[slot] = draw_bytes;
   }

   if (!dev->vsc_prim_bo[slot] || dev->vsc_prim_bo_size[slot] < prim_bytes) {
      struct advk_bo *new_bo = NULL;
      VkResult res = advk_bo_alloc(dev, prim_bytes, MSM_BO_WC, "advk_vsc_prim", &new_bo);
      if (res != VK_SUCCESS) {
         simple_mtx_unlock(&dev->vsc_mtx);
         return res;
      }
      if (dev->vsc_prim_bo[slot])
         advk_bo_unref(dev, dev->vsc_prim_bo[slot]);
      dev->vsc_prim_bo[slot] = new_bo;
      dev->vsc_prim_bo_size[slot] = prim_bytes;
   }

   advk_cmd_ref_bo(cmd, dev->vsc_draw_bo[slot]);
   advk_cmd_ref_bo(cmd, dev->vsc_prim_bo[slot]);
   *out_draw_iova = dev->vsc_draw_bo[slot]->iova;
   *out_prim_iova = dev->vsc_prim_bo[slot]->iova;
   if (out_slot)
      *out_slot = slot;

   simple_mtx_unlock(&dev->vsc_mtx);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   if (!dev)
      return;

   for (uint32_t s = 0; s < ADVK_VSC_SLOTS; s++) {
      if (dev->vsc_draw_bo[s])
         advk_bo_unref(dev, dev->vsc_draw_bo[s]);
      if (dev->vsc_prim_bo[s])
         advk_bo_unref(dev, dev->vsc_prim_bo[s]);
   }
   advk_bo_unref(dev, dev->pvtmem_bo);
   advk_bo_unref(dev, dev->global_bo);
   if (dev->queue.device) {
      advk_msm_queue_finish(dev, &dev->queue);
      vk_queue_finish(&dev->queue.vk);
   }
   advk_msm_device_finish(dev);
   simple_mtx_destroy(&dev->vsc_mtx);
   simple_mtx_destroy(&dev->bcolor_mtx);
   vk_device_finish(&dev->vk);
   vk_free(&dev->vk.alloc, dev);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_AllocateMemory(VkDevice _device,
                    const VkMemoryAllocateInfo *pAllocateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkDeviceMemory *pMemory)
{
   VK_FROM_HANDLE(advk_device, dev, _device);

   struct advk_device_memory *mem = static_cast<struct advk_device_memory *>(
      vk_device_memory_create(&dev->vk, pAllocateInfo, pAllocator, sizeof(*mem)));
   if (!mem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult res;
   if (mem->vk.import_handle_type) {
      const VkImportMemoryFdInfoKHR *fd_info =
         vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
      if (!fd_info) {
         vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
         return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }
      res = advk_bo_import_dmabuf(dev, fd_info->fd, pAllocateInfo->allocationSize, &mem->bo);
      if (res == VK_SUCCESS)
         close(fd_info->fd);
   } else {
      const struct wsi_memory_allocate_info *wsi_mem =
         vk_find_struct_const(pAllocateInfo->pNext, WSI_MEMORY_ALLOCATE_INFO_MESA);
      bool implicit_sync = wsi_mem ? wsi_mem->implicit_sync
                                   : (mem->vk.export_handle_types != 0);
      uint32_t msm_flags =
         (pAllocateInfo->memoryTypeIndex == 1 && dev->pdev->has_cached_coherent)
            ? MSM_BO_CACHED_COHERENT
            : MSM_BO_WC;
      res = advk_bo_alloc(dev, pAllocateInfo->allocationSize, msm_flags, "advk_mem",
                          &mem->bo, implicit_sync);
   }

   if (res != VK_SUCCESS) {
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return vk_error(dev, res);
   }

   p_atomic_add(&advk_total_mem_usage, mem->bo->size);
   *pMemory = advk_device_memory_to_handle(mem);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_FreeMemory(VkDevice _device,
                VkDeviceMemory _mem,
                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_device_memory, mem, _mem);
   if (!mem)
      return;

   if (mem->bo)
      __atomic_sub_fetch(&advk_total_mem_usage, mem->bo->size, __ATOMIC_RELAXED);
   advk_bo_unref(dev, mem->bo);
   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_MapMemory2(VkDevice _device,
                const VkMemoryMapInfo *pMemoryMapInfo,
                void **ppData)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_device_memory, mem, pMemoryMapInfo->memory);

   void *base = advk_bo_map(dev, mem->bo);
   if (!base)
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   *ppData = static_cast<uint8_t *>(base) + pMemoryMapInfo->offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_UnmapMemory2(VkDevice _device,
                  const VkMemoryUnmapInfo *pMemoryUnmapInfo)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_FlushMappedMemoryRanges(VkDevice _device,
                             uint32_t memoryRangeCount,
                             const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_InvalidateMappedMemoryRanges(VkDevice _device,
                                  uint32_t memoryRangeCount,
                                  const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_GetDeviceMemoryCommitment(VkDevice device,
                               VkDeviceMemory memory,
                               VkDeviceSize *pCommittedMemoryInBytes)
{
   *pCommittedMemoryInBytes = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetMemoryFdKHR(VkDevice _device,
                    const VkMemoryGetFdInfoKHR *pGetFdInfo,
                    int *pFd)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_device_memory, mem, pGetFdInfo->memory);
   int fd = advk_bo_export_dmabuf(dev, mem->bo);
   if (fd < 0)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   *pFd = fd;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetMemoryFdPropertiesKHR(VkDevice _device,
                              VkExternalMemoryHandleTypeFlagBits handleType,
                              int fd,
                              VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   pMemoryFdProperties->memoryTypeBits = dev->pdev->has_cached_coherent ? 0x3u : 0x1u;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateBuffer(VkDevice _device,
                  const VkBufferCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   struct advk_buffer *buf = static_cast<struct advk_buffer *>(
      vk_buffer_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*buf)));
   if (!buf)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   *pBuffer = advk_buffer_to_handle(buf);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyBuffer(VkDevice _device,
                   VkBuffer _buffer,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_buffer, buf, _buffer);
   if (!buf)
      return;
   vk_buffer_destroy(&dev->vk, pAllocator, &buf->vk);
}

VKAPI_ATTR void VKAPI_CALL
advk_GetDeviceBufferMemoryRequirements(
   VkDevice _device,
   const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = align64(MAX2(pInfo->pCreateInfo->size, UINT64_C(64)), 64),
      .alignment = 64,
      .memoryTypeBits = dev->pdev->has_cached_coherent ? 0x3u : 0x1u,
   };
   vk_foreach_struct(stype, ext, pMemoryRequirements->pNext) {
      if (stype == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         auto *ded = static_cast<VkMemoryDedicatedRequirements *>(ext);
         ded->prefersDedicatedAllocation = VK_FALSE;
         ded->requiresDedicatedAllocation = VK_FALSE;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_GetBufferMemoryRequirements2(
   VkDevice _device,
   const VkBufferMemoryRequirementsInfo2 *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_buffer, buf, pInfo->buffer);
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = align64(MAX2(buf->vk.size, UINT64_C(64)), 64),
      .alignment = 64,
      .memoryTypeBits = dev->pdev->has_cached_coherent ? 0x3u : 0x1u,
   };
   vk_foreach_struct(stype, ext, pMemoryRequirements->pNext) {
      if (stype == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         auto *ded = static_cast<VkMemoryDedicatedRequirements *>(ext);
         ded->prefersDedicatedAllocation = VK_FALSE;
         ded->requiresDedicatedAllocation = VK_FALSE;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_BindBufferMemory2(VkDevice _device,
                       uint32_t bindInfoCount,
                       const VkBindBufferMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(advk_buffer, buf, pBindInfos[i].buffer);
      VK_FROM_HANDLE(advk_device_memory, mem, pBindInfos[i].memory);
      buf->bo = mem->bo;
      buf->iova = mem->bo->iova + pBindInfos[i].memoryOffset;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
advk_GetBufferDeviceAddress(VkDevice _device,
                            const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(advk_buffer, buf, pInfo->buffer);
   return buf->iova;
}

VKAPI_ATTR uint64_t VKAPI_CALL
advk_GetBufferOpaqueCaptureAddress(VkDevice _device,
                                   const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(advk_buffer, buf, pInfo->buffer);
   return buf->iova;
}

VKAPI_ATTR uint64_t VKAPI_CALL
advk_GetDeviceMemoryOpaqueCaptureAddress(
   VkDevice _device,
   const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   VK_FROM_HANDLE(advk_device_memory, mem, pInfo->memory);
   return mem->bo ? mem->bo->iova : 0;
}

template <chip CHIP>
static void
advk_init_buffer_view_hw(struct advk_buffer_view *view,
                         enum pipe_format pfmt,
                         uint64_t iova,
                         uint32_t range)
{
   static const uint8_t swiz[4] = {
      PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W
   };
   fdl6_buffer_view_init<CHIP>(view->descriptor, pfmt, swiz, iova, range, 1,
                               FDL_SSBO_EMULATION_DISABLED);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateBufferView(VkDevice _device,
                      const VkBufferViewCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkBufferView *pView)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_buffer, buf, pCreateInfo->buffer);

   struct advk_buffer_view *view = static_cast<struct advk_buffer_view *>(
      vk_buffer_view_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*view)));
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   enum pipe_format pfmt = vk_format_to_pipe_format(pCreateInfo->format);
   ADVK_CALLX(dev, advk_init_buffer_view_hw)(
      view, pfmt, buf->iova + view->vk.offset, (uint32_t)view->vk.range);

   *pView = advk_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyBufferView(VkDevice _device,
                       VkBufferView _view,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_buffer_view, view, _view);
   if (!view)
      return;
   vk_buffer_view_destroy(&dev->vk, pAllocator, &view->vk);
}

struct advk_query_pool {
   struct vk_query_pool vk;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL);

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateQueryPool(VkDevice _device,
                     const VkQueryPoolCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   struct advk_query_pool *pool = static_cast<struct advk_query_pool *>(
      vk_query_pool_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*pool)));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   *pQueryPool = advk_query_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyQueryPool(VkDevice _device,
                      VkQueryPool _queryPool,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pool)
      return;
   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
advk_ResetQueryPool(VkDevice _device,
                    VkQueryPool queryPool,
                    uint32_t firstQuery,
                    uint32_t queryCount)
{
   (void)_device;
   (void)queryPool;
   (void)firstQuery;
   (void)queryCount;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetQueryPoolResults(VkDevice _device,
                         VkQueryPool queryPool,
                         uint32_t firstQuery,
                         uint32_t queryCount,
                         size_t dataSize,
                         void *pData,
                         VkDeviceSize stride,
                         VkQueryResultFlags flags)
{
   (void)_device;
   (void)queryPool;
   (void)firstQuery;
   (void)queryCount;
   (void)stride;
   (void)flags;
   if (pData && dataSize > 0)
      memset(pData, 0, dataSize);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateEvent(VkDevice _device,
                 const VkEventCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator,
                 VkEvent *pEvent)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   (void)pCreateInfo;
   struct advk_event *ev = static_cast<struct advk_event *>(
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*ev), VK_OBJECT_TYPE_EVENT));
   if (!ev)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult res = advk_bo_alloc(dev, 4096, MSM_BO_WC, "advk_event", &ev->bo);
   if (res != VK_SUCCESS) {
      vk_object_free(&dev->vk, pAllocator, ev);
      return res;
   }
   ev->map = static_cast<volatile uint32_t *>(advk_bo_map(dev, ev->bo));
   if (!ev->map) {
      advk_bo_unref(dev, ev->bo);
      vk_object_free(&dev->vk, pAllocator, ev);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   *ev->map = 0;
   ev->iova = ev->bo->iova;
   *pEvent = advk_event_to_handle(ev);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyEvent(VkDevice _device,
                  VkEvent _event,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_event, ev, _event);
   if (!ev)
      return;
   if (ev->bo)
      advk_bo_unref(dev, ev->bo);
   vk_object_free(&dev->vk, pAllocator, ev);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetEventStatus(VkDevice _device, VkEvent _event)
{
   (void)_device;
   VK_FROM_HANDLE(advk_event, ev, _event);
   return (*ev->map != 0) ? VK_EVENT_SET : VK_EVENT_RESET;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_SetEvent(VkDevice _device, VkEvent _event)
{
   (void)_device;
   VK_FROM_HANDLE(advk_event, ev, _event);
   *ev->map = 1;
   __sync_synchronize();
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_ResetEvent(VkDevice _device, VkEvent _event)
{
   (void)_device;
   VK_FROM_HANDLE(advk_event, ev, _event);
   *ev->map = 0;
   __sync_synchronize();
   return VK_SUCCESS;
}
