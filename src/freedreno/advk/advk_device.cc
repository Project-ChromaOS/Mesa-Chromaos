/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Device, Queue, DeviceMemory, Buffer & BufferView.
 */

#include "advk_private.h"

#include "vk_debug_utils.h"
#include "util/os_time.h"
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
#include <vndk/hardware_buffer.h>
#endif
#include <sched.h>
#include <stdio.h>
#include <sys/mman.h>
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
   uint64_t total_pvt = MAX2((uint64_t)per_sp * dev->pdev->info->num_sp_cores, UINT64_C(65536));
   dev->pvtmem_bo_size = total_pvt;
   res = advk_bo_alloc(dev, total_pvt, MSM_BO_WC, "advk_pvtmem", &dev->pvtmem_bo);
   if (res != VK_SUCCESS)
      return res;

   /* VK_KHR_shader_abort message buffer (uint32_t offset + 64 KiB+ messages). */
   dev->abort_bo_size = 65536u + 4096u;
   res = advk_bo_alloc(dev, dev->abort_bo_size, MSM_BO_WC, "advk_abort", &dev->abort_bo);
   if (res == VK_SUCCESS) {
      dev->abort_map = static_cast<volatile uint32_t *>(advk_bo_map(dev, dev->abort_bo));
      if (dev->abort_map) {
         memset(const_cast<uint32_t *>(dev->abort_map), 0, dev->abort_bo_size);
         dev->abort_map[0] = sizeof(uint32_t);
      }
   }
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
   /* Match Turnip initial per-pipe VSC pitches (512 KiB prim, doubled lazily on HW overflow). */
   dev->vsc_draw_strm_pitch = 65536u;
   dev->vsc_prim_strm_pitch = 524288u;
   simple_mtx_init(&dev->bcolor_mtx, mtx_plain);
   simple_mtx_init(&dev->vsc_mtx, mtx_plain);
   simple_mtx_init(&dev->meta_mtx, mtx_plain);
   advk_shader_cache_init(dev);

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
      struct advk_device *d = container_of(vk_dev, struct advk_device, vk);
      if (d->abort_map && __atomic_load_n(d->abort_map, __ATOMIC_ACQUIRE) > sizeof(uint32_t))
         return vk_device_set_lost(&d->vk, "ADVK shader abort triggered");
      return advk_msm_device_check_status(d);
   };
   dev->vk.get_timestamp = [](struct vk_device *vk_dev, uint64_t *ts) {
      return advk_msm_get_timestamp(container_of(vk_dev, struct advk_device, vk), ts);
   };
   dev->vk.calibrate_time_domain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
   dev->vk.device_time_domain_period = 53; /* ceil(1e9 / 19.2e6 ns) */

   res = advk_msm_device_init(dev);
   if (res != VK_SUCCESS)
      goto fail_device;

#ifndef ADVK_USE_KGSL
   vk_device_set_drm_fd(&dev->vk, dev->fd);
#endif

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
   advk_bo_unref(dev, dev->abort_bo);
   advk_bo_unref(dev, dev->pvtmem_bo);
   advk_bo_unref(dev, dev->global_bo);
fail_msm:
   advk_msm_device_finish(dev);
fail_device:
   advk_shader_cache_finish(dev);
   simple_mtx_destroy(&dev->meta_mtx);
   simple_mtx_destroy(&dev->vsc_mtx);
   simple_mtx_destroy(&dev->bcolor_mtx);
   vk_device_finish(&dev->vk);
   vk_free(&dev->vk.alloc, dev);
   return res;
}

void
advk_device_get_vsc_pitches(struct advk_device *dev,
                            uint32_t *out_draw_pitch,
                            uint32_t *out_prim_pitch)
{
   /* Cap per-pipe pitches so 16-32 pipes stay <= ~40-80 MiB total instead of
    * exploding into 256-512 MiB x 4 slots (1-2 GB OOM on KGSL). */
   const uint32_t max_draw_pitch = 1024u * 1024u;
   const uint32_t max_prim_pitch = 4096u * 1024u;

   simple_mtx_lock(&dev->vsc_mtx);
   if (dev->global_map) {
      uint32_t draw_ov = dev->global_map->vsc_draw_overflow;
      uint32_t prim_ov = dev->global_map->vsc_prim_overflow;
      if (draw_ov >= dev->vsc_draw_strm_pitch &&
          dev->vsc_draw_strm_pitch < max_draw_pitch) {
         dev->vsc_draw_strm_pitch = MIN2(dev->vsc_draw_strm_pitch * 2u, max_draw_pitch);
         if (dev->instance->debug_flags & ADVK_DEBUG_STARTUP)
            mesa_logi("[ADVK] VSC draw overflow (%u) -> pitch=%u", draw_ov, dev->vsc_draw_strm_pitch);
      }
      if (prim_ov >= dev->vsc_prim_strm_pitch &&
          dev->vsc_prim_strm_pitch < max_prim_pitch) {
         dev->vsc_prim_strm_pitch = MIN2(dev->vsc_prim_strm_pitch * 2u, max_prim_pitch);
         if (dev->instance->debug_flags & ADVK_DEBUG_STARTUP)
            mesa_logi("[ADVK] VSC prim overflow (%u) -> pitch=%u", prim_ov, dev->vsc_prim_strm_pitch);
      }
   }
   *out_draw_pitch = dev->vsc_draw_strm_pitch;
   *out_prim_pitch = dev->vsc_prim_strm_pitch;
   simple_mtx_unlock(&dev->vsc_mtx);
}

VkResult
advk_device_get_vsc_bos(struct advk_device *dev,
                        struct advk_cmd_buffer *cmd,
                        uint32_t draw_bytes,
                        uint32_t prim_bytes,
                        bool use_conc_bin,
                        uint64_t *out_draw_iova,
                        uint64_t *out_prim_iova,
                        uint32_t *out_slot)
{
   draw_bytes = align(MAX2(draw_bytes, 256u * 1024u), 65536u);
   prim_bytes = align(MAX2(prim_bytes, 1024u * 1024u), 65536u);

   simple_mtx_lock(&dev->vsc_mtx);

   /* In serial binning (default), all render passes execute strictly one at a
    * time on our single queue with WFI between passes, so reusing slot 0
    * eliminates both 4x VSC RAM waste and >4-pass wraparound races. When
    * concurrent binning is active, alternate across 2 slots matching
    * PIPE_SET_BR_OFFSET(2). */
   uint32_t slot = use_conc_bin ? (dev->vsc_slot_next++ % 2u) : 0u;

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

void
advk_device_get_pvtmem(struct advk_device *dev,
                       struct advk_cmd_buffer *cmd,
                       uint32_t needed_per_fiber,
                       bool per_wave,
                       uint64_t *out_iova,
                       uint32_t *out_per_fiber,
                       uint32_t *out_per_sp)
{
   uint32_t per_fiber = needed_per_fiber ? MAX2(align(needed_per_fiber, 512u), 512u) : 512u;
   uint32_t per_sp = align(per_fiber * dev->pdev->info->fibers_per_sp, 1u << 12);
   if (per_wave && FD_QUIRK(dev->pdev->info, QCTDD10982019_double_pvtmem_size))
      per_sp *= 2u;
   uint64_t total_bytes = MAX2((uint64_t)per_sp * dev->pdev->info->num_sp_cores, UINT64_C(65536));

   simple_mtx_lock(&dev->vsc_mtx);
   if (!dev->pvtmem_bo || dev->pvtmem_bo_size < total_bytes) {
      struct advk_bo *new_bo = NULL;
      if (advk_bo_alloc(dev, total_bytes, MSM_BO_WC, "advk_pvtmem", &new_bo) == VK_SUCCESS) {
         if (dev->pvtmem_bo)
            advk_bo_unref(dev, dev->pvtmem_bo);
         dev->pvtmem_bo = new_bo;
         dev->pvtmem_bo_size = total_bytes;
         dev->pvtmem_per_fiber_size = MAX2(dev->pvtmem_per_fiber_size, per_fiber);
         dev->pvtmem_per_sp_size = MAX2(dev->pvtmem_per_sp_size, per_sp);
      }
   }
   struct advk_bo *bo = dev->pvtmem_bo;
   if (bo && cmd)
      advk_cmd_ref_bo(cmd, bo);
   *out_iova = bo ? bo->iova : 0;
   *out_per_fiber = per_fiber;
   *out_per_sp = per_sp;
   simple_mtx_unlock(&dev->vsc_mtx);
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   if (!dev)
      return;

   if (dev->copy_mem_indirect_pipe) {
      advk_DestroyPipeline(_device, advk_pipeline_to_handle(dev->copy_mem_indirect_pipe), NULL);
      dev->copy_mem_indirect_pipe = NULL;
   }
   if (dev->copy_mem_to_img_indirect_pipe) {
      advk_DestroyPipeline(_device, advk_pipeline_to_handle(dev->copy_mem_to_img_indirect_pipe), NULL);
      dev->copy_mem_to_img_indirect_pipe = NULL;
   }
   for (uint32_t s = 0; s < ADVK_VSC_SLOTS; s++) {
      if (dev->vsc_draw_bo[s])
         advk_bo_unref(dev, dev->vsc_draw_bo[s]);
      if (dev->vsc_prim_bo[s])
         advk_bo_unref(dev, dev->vsc_prim_bo[s]);
   }
   advk_bo_unref(dev, dev->abort_bo);
   advk_bo_unref(dev, dev->pvtmem_bo);
   advk_bo_unref(dev, dev->global_bo);
   if (dev->queue.device) {
      advk_msm_queue_finish(dev, &dev->queue);
      vk_queue_finish(&dev->queue.vk);
   }
   advk_msm_device_finish(dev);
   advk_shader_cache_finish(dev);
   simple_mtx_destroy(&dev->meta_mtx);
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

   const VkMemoryPriorityAllocateInfoEXT *prio_info =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_PRIORITY_ALLOCATE_INFO_EXT);
   mem->priority = prio_info ? prio_info->priority : 0.5f;

   const VkBufferDeviceAddressAlignmentAllocateInfoVALVE *bda_align =
      vk_find_struct_const(pAllocateInfo->pNext,
                           BUFFER_DEVICE_ADDRESS_ALIGNMENT_ALLOCATE_INFO_VALVE);
   uint64_t bo_align = (bda_align && bda_align->alignment > 4096u)
                          ? (uint64_t)bda_align->alignment : UINT64_C(4096);

   uint64_t fixed_iova = 0;
   const VkMemoryOpaqueCaptureAddressAllocateInfo *oca_info =
      vk_find_struct_const(pAllocateInfo->pNext,
                           MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO);
   if (oca_info && oca_info->opaqueCaptureAddress != 0) {
      fixed_iova = oca_info->opaqueCaptureAddress;
   } else {
      const VkMemoryDedicatedAllocateInfo *ded_info =
         vk_find_struct_const(pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
      if (ded_info && ded_info->buffer) {
         VK_FROM_HANDLE(advk_buffer, dbuf, ded_info->buffer);
         if (dbuf && dbuf->opaque_capture_address != 0)
            fixed_iova = dbuf->opaque_capture_address;
      }
   }

   bool is_import = mem->vk.import_handle_type != 0;
   VkResult res;
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
   if (mem->vk.ahardware_buffer) {
      const native_handle_t *hnd =
         AHardwareBuffer_getNativeHandle(mem->vk.ahardware_buffer);
      if (!hnd || hnd->numFds <= 0 || hnd->data[0] < 0) {
         res = VK_ERROR_INVALID_EXTERNAL_HANDLE;
      } else {
         res = VK_SUCCESS;
         const VkMemoryDedicatedAllocateInfo *ded_info =
            vk_find_struct_const(pAllocateInfo->pNext,
                                 MEMORY_DEDICATED_ALLOCATE_INFO);
         if (ded_info && ded_info->image != VK_NULL_HANDLE) {
            VK_FROM_HANDLE(advk_image, dimg, ded_info->image);
            if (dimg && dimg->vk.android_deferred_create_info &&
                dimg->total_size == 0) {
               res = advk_image_init_ahb_layout(dev, dimg,
                                                mem->vk.ahardware_buffer);
            }
         }
         if (res == VK_SUCCESS) {
            res = advk_bo_import_dmabuf(dev, hnd->data[0],
                                        pAllocateInfo->allocationSize, &mem->bo);
         }
      }
   } else
#endif
   if (is_import) {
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
                          &mem->bo, implicit_sync, bo_align, fixed_iova);
   }

   if (res != VK_SUCCESS) {
      vk_device_memory_report_emit(&dev->vk, res, true, is_import, 0,
                                   pAllocateInfo->allocationSize,
                                   VK_OBJECT_TYPE_DEVICE_MEMORY, 0, 0);
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return vk_error(dev, res);
   }

   p_atomic_add(&advk_total_mem_usage, mem->bo->size);
   VkDeviceMemory handle = advk_device_memory_to_handle(mem);
   vk_device_memory_report_emit(&dev->vk, VK_SUCCESS, true, is_import,
                                mem->bo->gem_handle, mem->bo->size,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uint64_t)(uintptr_t)handle, 0);
   vk_address_binding_report(&dev->instance->vk, &mem->vk.base,
                             mem->bo->iova, mem->bo->size,
                             VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
   *pMemory = handle;
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_SetDeviceMemoryPriorityEXT(VkDevice _device,
                                VkDeviceMemory _memory,
                                float priority)
{
   VK_FROM_HANDLE(advk_device_memory, mem, _memory);
   if (mem)
      mem->priority = priority;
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

   if (mem->placed_map) {
      munmap(mem->placed_map, mem->placed_size);
      mem->placed_map = NULL;
      mem->placed_size = 0;
   }
   if (mem->bo) {
      vk_address_binding_report(&dev->instance->vk, &mem->vk.base,
                                mem->bo->iova, mem->bo->size,
                                VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
      vk_device_memory_report_emit(&dev->vk, VK_SUCCESS, false,
                                   mem->vk.import_handle_type != 0,
                                   mem->bo->gem_handle, mem->bo->size,
                                   VK_OBJECT_TYPE_DEVICE_MEMORY,
                                   (uint64_t)(uintptr_t)_mem, 0);
      __atomic_sub_fetch(&advk_total_mem_usage, mem->bo->size, __ATOMIC_RELAXED);
   }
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

   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *placed =
         vk_find_struct_const(pMemoryMapInfo->pNext, MEMORY_MAP_PLACED_INFO_EXT);
      if (!placed || !placed->pPlacedAddress)
         return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);
      void *ptr = advk_bo_map_placed(dev, mem->bo, placed->pPlacedAddress);
      if (!ptr)
         return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);
      mem->placed_map = ptr;
      mem->placed_size = mem->bo->size;
      *ppData = static_cast<uint8_t *>(ptr) + pMemoryMapInfo->offset;
      return VK_SUCCESS;
   }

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
   VK_FROM_HANDLE(advk_device_memory, mem, pMemoryUnmapInfo->memory);
   if (!mem)
      return VK_SUCCESS;

   if (mem->placed_map) {
      if (pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT) {
         void *res = mmap(mem->placed_map, mem->placed_size, PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
         if (res == MAP_FAILED)
            return VK_ERROR_MEMORY_MAP_FAILED;
      } else {
         munmap(mem->placed_map, mem->placed_size);
      }
      mem->placed_map = NULL;
      mem->placed_size = 0;
   }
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

   const VkBufferOpaqueCaptureAddressCreateInfo *boca =
      vk_find_struct_const(pCreateInfo->pNext, BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO);
   if (boca)
      buf->opaque_capture_address = boca->opaqueCaptureAddress;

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
      buf->vk.device_address = buf->iova;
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

   uint32_t stride = 64;
   if (pCreateInfo->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      uint32_t mask = pCreateInfo->pipelineStatistics & 0x7ffu;
      uint32_t cnt = 0;
      u_foreach_bit(bit, mask) {
         if (cnt < ARRAY_SIZE(pool->stat_bits))
            pool->stat_bits[cnt++] = (uint32_t)bit;
      }
      pool->stat_count = cnt;
      stride = align(16u + cnt * 32u, 64u);
   } else {
      pool->stat_count = 1;
   }
   pool->stride = stride;

   uint64_t bo_size = align64(MAX2((uint64_t)pCreateInfo->queryCount * stride, UINT64_C(4096)), 4096);
   VkResult res = advk_bo_alloc(dev, bo_size, MSM_BO_WC, "advk_query_pool", &pool->bo);
   if (res != VK_SUCCESS) {
      vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
      return vk_error(dev, res);
   }
   pool->map = static_cast<uint8_t *>(advk_bo_map(dev, pool->bo));
   if (!pool->map) {
      advk_bo_unref(dev, pool->bo);
      vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   memset(pool->map, 0, bo_size);
   pool->iova = pool->bo->iova;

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
   if (pool->bo)
      advk_bo_unref(dev, pool->bo);
   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
advk_ResetQueryPool(VkDevice _device,
                    VkQueryPool _queryPool,
                    uint32_t firstQuery,
                    uint32_t queryCount)
{
   (void)_device;
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pool || !pool->map || queryCount == 0)
      return;
   if (firstQuery >= pool->vk.query_count)
      return;
   uint32_t cnt = MIN2(queryCount, pool->vk.query_count - firstQuery);
   memset(pool->map + (size_t)firstQuery * pool->stride, 0, (size_t)cnt * pool->stride);
   __sync_synchronize();
}

static inline void
advk_write_query_val(uint8_t *dst, uint32_t elem_idx, uint64_t val, bool is_64)
{
   if (is_64) {
      uint64_t *p = reinterpret_cast<uint64_t *>(dst);
      p[elem_idx] = val;
   } else {
      uint32_t *p = reinterpret_cast<uint32_t *>(dst);
      p[elem_idx] = (uint32_t)val;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetQueryPoolResults(VkDevice _device,
                         VkQueryPool _queryPool,
                         uint32_t firstQuery,
                         uint32_t queryCount,
                         size_t dataSize,
                         void *pData,
                         VkDeviceSize stride,
                         VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pool || !pool->map || queryCount == 0)
      return VK_SUCCESS;

   const bool wait = (flags & VK_QUERY_RESULT_WAIT_BIT) != 0;
   const bool partial = (flags & VK_QUERY_RESULT_PARTIAL_BIT) != 0;
   const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
   const bool is_64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
   const uint32_t num_vals = (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS)
                                ? pool->stat_count : 1u;
   VkResult res = VK_SUCCESS;

   for (uint32_t i = 0; i < queryCount; i++) {
      uint32_t q = firstQuery + i;
      if (q >= pool->vk.query_count)
         break;
      uint8_t *slot = pool->map + (size_t)q * pool->stride;
      volatile uint64_t *avail_ptr = reinterpret_cast<volatile uint64_t *>(slot);

      uint64_t avail = __atomic_load_n(avail_ptr, __ATOMIC_ACQUIRE);
      if (wait && !avail) {
         int64_t start_ns = os_time_get_nano();
         int64_t last_check_ns = start_ns;
         while (!(avail = __atomic_load_n(avail_ptr, __ATOMIC_ACQUIRE))) {
            if (vk_device_is_lost(&dev->vk))
               return VK_ERROR_DEVICE_LOST;
            int64_t now_ns = os_time_get_nano();
            int64_t elapsed = now_ns - start_ns;
            if (now_ns - last_check_ns >= 100000000LL) {
               last_check_ns = now_ns;
               if (advk_msm_device_check_status(dev) != VK_SUCCESS)
                  return VK_ERROR_DEVICE_LOST;
            }
            if (elapsed > 5000000000LL) {
               if (advk_msm_device_check_status(dev) != VK_SUCCESS)
                  return VK_ERROR_DEVICE_LOST;
               break;
            }
            if (elapsed < 1000000LL)
               sched_yield();
            else
               usleep(100);
         }
      }

      if (!avail)
         res = VK_NOT_READY;

      if (!pData)
         continue;
      uint8_t *dst = static_cast<uint8_t *>(pData) + i * stride;
      if ((size_t)(dst - static_cast<uint8_t *>(pData)) >= dataSize)
         continue;

      if (avail || partial) {
         if (pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP) {
            uint64_t val = *reinterpret_cast<volatile uint64_t *>(slot + 16);
            advk_write_query_val(dst, 0, avail ? val : 0, is_64);
         } else if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
            for (uint32_t s = 0; s < num_vals; s++) {
               uint64_t val = *reinterpret_cast<volatile uint64_t *>(slot + 16 + s * 32 + 8);
               advk_write_query_val(dst, s, avail ? val : 0, is_64);
            }
         } else {
            /* OCCLUSION or PRIMITIVES_GENERATED_EXT: result is at +24. */
            uint64_t val = *reinterpret_cast<volatile uint64_t *>(slot + 24);
            advk_write_query_val(dst, 0, avail ? val : 0, is_64);
         }
      }

      if (with_avail)
         advk_write_query_val(dst, num_vals, avail ? 1u : 0u, is_64);
   }

   return res;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetDeviceFaultInfoEXT(VkDevice _device,
                           VkDeviceFaultCountsEXT *pFaultCounts,
                           VkDeviceFaultInfoEXT *pFaultInfo)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   uint64_t faults = 0;
   advk_msm_get_fault_count(dev, &faults);

   pFaultCounts->addressInfoCount = 0;
   pFaultCounts->vendorInfoCount = 0;
   pFaultCounts->vendorBinarySize = 0;

   if (pFaultInfo) {
      snprintf(pFaultInfo->description, sizeof(pFaultInfo->description),
               "ADVK MSM GPU device fault (kernel faults=%" PRIu64 ")", faults);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetDeviceFaultReportsKHR(VkDevice _device,
                              uint64_t timeout,
                              uint32_t *pFaultCounts,
                              VkDeviceFaultInfoKHR *pFaultInfo)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   uint64_t faults = 0;
   advk_msm_get_fault_count(dev, &faults);

   auto has_abort = [&]() -> bool {
      return dev->abort_map &&
             __atomic_load_n(dev->abort_map, __ATOMIC_ACQUIRE) > sizeof(uint32_t);
   };

   bool has_fault = vk_device_is_lost(&dev->vk) || (faults != dev->fault_count) || has_abort();
   if (!has_fault && timeout > 0 && timeout != UINT64_MAX) {
      int64_t start_ns = os_time_get_nano();
      uint64_t wait_ns = MIN2(timeout, UINT64_C(1000000));
      while ((uint64_t)MAX2(os_time_get_nano() - start_ns, INT64_C(0)) < wait_ns) {
         advk_msm_get_fault_count(dev, &faults);
         has_fault = vk_device_is_lost(&dev->vk) || (faults != dev->fault_count) || has_abort();
         if (has_fault)
            break;
         sched_yield();
      }
   }
   if (!has_fault) {
      if (pFaultCounts)
         *pFaultCounts = 0;
      return VK_TIMEOUT;
   }
   if (has_abort() && !vk_device_is_lost(&dev->vk))
      vk_device_set_lost(&dev->vk, "ADVK shader abort triggered");

   VK_OUTARRAY_MAKE_TYPED(VkDeviceFaultInfoKHR, out, pFaultInfo, pFaultCounts);
   vk_outarray_append_typed(VkDeviceFaultInfoKHR, &out, info) {
      memset(info, 0, sizeof(*info));
      info->sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_KHR;
      info->groupId = 0;
      snprintf(info->description, sizeof(info->description),
               has_abort() ? "ADVK shader abort triggered"
                           : "ADVK MSM GPU fault (kernel faults=%" PRIu64 ")", faults);
      info->vendorInfo.vendorFaultCode = faults;
      snprintf(info->vendorInfo.description, sizeof(info->vendorInfo.description),
               "MSM DRM GPU fault counter");
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetDeviceFaultDebugInfoKHR(VkDevice _device,
                                VkDeviceFaultDebugInfoKHR *pDebugInfo)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   if (pDebugInfo) {
      pDebugInfo->vendorBinarySize = 0;
      VkDeviceFaultShaderAbortMessageInfoKHR *abort_info =
         vk_find_struct(pDebugInfo->pNext, DEVICE_FAULT_SHADER_ABORT_MESSAGE_INFO_KHR);
      if (abort_info) {
         dev->vk.dispatch_table.DeviceWaitIdle(_device);
         uint32_t off = dev->abort_map
                           ? __atomic_load_n(dev->abort_map, __ATOMIC_ACQUIRE)
                           : 0u;
         uint64_t avail = (off > sizeof(uint32_t))
                             ? MIN2((uint64_t)(off - sizeof(uint32_t)),
                                    (uint64_t)(dev->abort_bo_size - sizeof(uint32_t)))
                             : 0u;
         if (abort_info->pMessageData && avail > 0) {
            uint64_t to_copy = MIN2(abort_info->messageDataSize, avail);
            memcpy(abort_info->pMessageData,
                   reinterpret_cast<const uint8_t *>(const_cast<const uint32_t *>(dev->abort_map)) +
                      sizeof(uint32_t),
                   to_copy);
            abort_info->messageDataSize = to_copy;
         } else {
            abort_info->messageDataSize = avail;
         }
      }
   }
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
