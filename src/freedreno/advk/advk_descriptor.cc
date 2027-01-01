/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Bindless Descriptor Set Layout, Pool & Update Engine (A7xx/A8xx).
 * Every hardware bindless slot is 64 bytes (16 dwords = ADVK_DESC_STRIDE_DWORDS).
 *   - UBO:  1 slot  (A6XX_UBO_0/1)
 *   - SSBO: 1 slot  (R16_UINT / R32_UINT), plus +1 slot (R8_UINT) when storage_8bit
 *   - Sampled/Storage Image, Texel Buffer, Sampler: 1 slot
 *   - Combined Image Sampler: 2 slots (+0 image, +1 sampler)
 */

#include "advk_private.h"

#include "vk_descriptor_update_template.h"
#include <stdlib.h>

static bool
advk_desc_is_dynamic(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

uint32_t
advk_desc_stride_dwords(const struct advk_physical_device *pdev,
                        VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return pdev->compiler.options.storage_8bit
                ? (2 * ADVK_DESC_STRIDE_DWORDS)
                : ADVK_DESC_STRIDE_DWORDS;
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      return 2 * ADVK_DESC_STRIDE_DWORDS;
   default:
      return ADVK_DESC_STRIDE_DWORDS;
   }
}

template <chip CHIP>
static void
advk_write_ssbo_hw(const struct advk_physical_device *pdev,
                   uint32_t *dst,
                   uint64_t iova,
                   uint32_t range)
{
   static const uint8_t swiz[4] = {
      PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W
   };
   memset(dst, 0, ADVK_DESC_STRIDE_BYTES);
   enum pipe_format primary_fmt =
      pdev->compiler.options.storage_16bit ? PIPE_FORMAT_R16_UINT : PIPE_FORMAT_R32_UINT;
   if (iova && range > 0) {
      fdl6_buffer_view_init<CHIP>(dst, primary_fmt, swiz, iova, range, 1,
                                  FDL_SSBO_EMULATION_DISABLED);
   }
   if (pdev->compiler.options.storage_8bit) {
      uint32_t *dst8 = dst + ADVK_DESC_STRIDE_DWORDS;
      memset(dst8, 0, ADVK_DESC_STRIDE_BYTES);
      if (iova && range > 0) {
         fdl6_buffer_view_init<CHIP>(dst8, PIPE_FORMAT_R8_UINT, swiz, iova, range, 1,
                                     FDL_SSBO_EMULATION_DISABLED);
      }
   }
}

void
advk_write_ssbo_descriptor(struct advk_device *dev,
                           uint32_t *dst,
                           uint64_t iova,
                           uint32_t range)
{
   ADVK_CALLX(dev, advk_write_ssbo_hw)(dev->pdev, dst, iova, range);
}

void
advk_write_ubo_descriptor(uint32_t *dst, uint64_t iova, uint32_t range)
{
   memset(dst, 0, ADVK_DESC_STRIDE_BYTES);
   if (!iova || range == 0)
      return;
   uint32_t size_vec4 = MIN2(DIV_ROUND_UP(range, 16u), (1u << 15) - 1u);
   dst[0] = A6XX_UBO_0_BASE_LO((uint32_t)iova);
   dst[1] = A6XX_UBO_1_BASE_HI((uint32_t)(iova >> 32)) |
            A6XX_UBO_1_SIZE(size_vec4);
}

static void
advk_descriptor_set_layout_destroy(struct vk_device *vk_dev,
                                   struct vk_descriptor_set_layout *vk_layout)
{
   struct advk_descriptor_set_layout *layout =
      container_of(vk_layout, struct advk_descriptor_set_layout, vk);
   if (layout->bindings) {
      for (uint32_t i = 0; i < layout->binding_count; i++) {
         if (layout->bindings[i].immutable_samplers)
            vk_free(&vk_dev->alloc, layout->bindings[i].immutable_samplers);
      }
      vk_free(&vk_dev->alloc, layout->bindings);
   }
   vk_descriptor_set_layout_destroy(vk_dev, vk_layout);
}

static int
advk_compare_bindings(const void *a, const void *b)
{
   const auto *ba = static_cast<const VkDescriptorSetLayoutBinding *>(a);
   const auto *bb = static_cast<const VkDescriptorSetLayoutBinding *>(b);
   return (ba->binding > bb->binding) - (ba->binding < bb->binding);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateDescriptorSetLayout(VkDevice _device,
                               const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                               const VkAllocationCallbacks *pAllocator,
                               VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(advk_device, dev, _device);

   uint32_t max_binding = 0;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++)
      max_binding = MAX2(max_binding, pCreateInfo->pBindings[i].binding + 1);

   struct advk_descriptor_set_layout *layout = static_cast<struct advk_descriptor_set_layout *>(
      vk_descriptor_set_layout_zalloc(&dev->vk, sizeof(*layout), pCreateInfo));
   if (!layout)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   layout->vk.destroy = advk_descriptor_set_layout_destroy;
   layout->binding_count = max_binding;

   if (max_binding > 0) {
      layout->bindings = static_cast<struct advk_desc_binding *>(
         vk_zalloc(&dev->vk.alloc, max_binding * sizeof(*layout->bindings), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
      if (!layout->bindings) {
         advk_descriptor_set_layout_destroy(&dev->vk, &layout->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      for (uint32_t i = 0; i < max_binding; i++) {
         layout->bindings[i].dynamic_offset_idx = -1;
         layout->bindings[i].dynamic_slot_offset = -1;
      }
   }

   /* Sort bindings in ascending Vulkan binding order for deterministic
    * dynamic offset assignment (required by Vulkan spec!). */
   VkDescriptorSetLayoutBinding *sorted = NULL;
   if (pCreateInfo->bindingCount > 0) {
      sorted = static_cast<VkDescriptorSetLayoutBinding *>(
         malloc(pCreateInfo->bindingCount * sizeof(*sorted)));
      if (!sorted) {
         advk_descriptor_set_layout_destroy(&dev->vk, &layout->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      memcpy(sorted, pCreateInfo->pBindings,
             pCreateInfo->bindingCount * sizeof(*sorted));
      qsort(sorted, pCreateInfo->bindingCount, sizeof(*sorted),
            advk_compare_bindings);
   }

   const VkDescriptorSetLayoutBindingFlagsCreateInfo *flags_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);

   /* First pass: assign fixed binding offsets (keeping variable-count binding
    * for last so variable-size allocations grow cleanly at the tail of the set!). */
   uint32_t offset_dwords = 0;
   uint32_t dyn_idx = 0;
   uint32_t dyn_slot = 0;

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &sorted[i];
      struct advk_desc_binding *dst = &layout->bindings[b->binding];
      dst->type = b->descriptorType;
      dst->array_size = b->descriptorCount;
      dst->stride_dwords = advk_desc_stride_dwords(dev->pdev, b->descriptorType);

      if ((b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
           b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) &&
          b->pImmutableSamplers && b->descriptorCount > 0) {
         dst->has_immutable_samplers = true;
         layout->has_immutable_samplers = true;
         dst->immutable_samplers = static_cast<struct advk_sampler **>(
            vk_zalloc(&dev->vk.alloc,
                      b->descriptorCount * sizeof(struct advk_sampler *), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
         if (!dst->immutable_samplers) {
            free(sorted);
            advk_descriptor_set_layout_destroy(&dev->vk, &layout->vk);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         for (uint32_t s = 0; s < b->descriptorCount; s++) {
            dst->immutable_samplers[s] = advk_sampler_from_handle(b->pImmutableSamplers[s]);
            if (b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
                dst->immutable_samplers[s] &&
                dst->immutable_samplers[s]->vk.ycbcr_conversion != NULL) {
               dst->has_ycbcr_samplers = true;
            }
         }
         if (dst->has_ycbcr_samplers)
            dst->stride_dwords = 4 * ADVK_DESC_STRIDE_DWORDS;
      }

      if (flags_info && flags_info->pBindingFlags) {
         for (uint32_t orig = 0; orig < pCreateInfo->bindingCount && orig < flags_info->bindingCount; orig++) {
            if (pCreateInfo->pBindings[orig].binding == b->binding) {
               if (flags_info->pBindingFlags[orig] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
                  dst->is_variable = true;
                  layout->has_variable_descriptors = true;
                  layout->variable_binding = b->binding;
                  layout->variable_stride_dwords = dst->stride_dwords;
               }
               break;
            }
         }
      }

      if (advk_desc_is_dynamic(b->descriptorType)) {
         dst->dynamic_offset_idx = (int32_t)dyn_idx;
         dst->dynamic_slot_offset = (int32_t)dyn_slot;
         dyn_idx += b->descriptorCount;
         dyn_slot += b->descriptorCount * (dst->stride_dwords / ADVK_DESC_STRIDE_DWORDS);
      } else if (b->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         /* Reserve 1 bindless UBO descriptor slot; inline bytes are appended after slots. */
         layout->has_inline_uniforms = true;
         dst->stride_dwords = ADVK_DESC_STRIDE_DWORDS;
         dst->offset_dwords = offset_dwords;
         offset_dwords += ADVK_DESC_STRIDE_DWORDS;
      } else if (!dst->is_variable) {
         dst->offset_dwords = offset_dwords;
         offset_dwords += b->descriptorCount * dst->stride_dwords;
      }
   }

   /* Second pass: place inline uniform block data storage right after fixed slots. */
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &sorted[i];
      struct advk_desc_binding *dst = &layout->bindings[b->binding];
      if (b->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK && !dst->is_variable) {
         offset_dwords = align(offset_dwords, ADVK_DESC_STRIDE_DWORDS);
         dst->inline_data_offset_dwords = offset_dwords;
         offset_dwords += align(b->descriptorCount, ADVK_DESC_STRIDE_BYTES) / 4u;
      }
   }

   /* Third pass: place optional variable-count binding at the tail of the set. */
   if (layout->has_variable_descriptors) {
      struct advk_desc_binding *vb = &layout->bindings[layout->variable_binding];
      offset_dwords = align(offset_dwords, ADVK_DESC_STRIDE_DWORDS);
      if (vb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         vb->inline_data_offset_dwords = offset_dwords;
         layout->variable_offset_dwords = offset_dwords;
         layout->variable_stride_dwords = 1; /* bytes; rounded in AllocateDescriptorSets */
         offset_dwords += align(vb->array_size, ADVK_DESC_STRIDE_BYTES) / 4u;
      } else {
         vb->offset_dwords = offset_dwords;
         layout->variable_offset_dwords = offset_dwords;
         offset_dwords += vb->array_size * vb->stride_dwords;
      }
   }

   free(sorted);

   layout->size_bytes = align(offset_dwords * 4u, ADVK_DESC_STRIDE_BYTES);
   layout->dynamic_count = dyn_idx;
   layout->dynamic_slot_count = dyn_slot;
   layout->vk.dynamic_descriptor_count = dyn_idx;

   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &layout->binding_count, sizeof(layout->binding_count));
   for (uint32_t i = 0; i < layout->binding_count; i++) {
      _mesa_blake3_update(&ctx, &layout->bindings[i].type, sizeof(VkDescriptorType));
      _mesa_blake3_update(&ctx, &layout->bindings[i].array_size, sizeof(uint32_t));
      _mesa_blake3_update(&ctx, &layout->bindings[i].offset_dwords, sizeof(uint32_t));
      _mesa_blake3_update(&ctx, &layout->bindings[i].stride_dwords, sizeof(uint32_t));
      _mesa_blake3_update(&ctx, &layout->bindings[i].dynamic_slot_offset, sizeof(int32_t));
   }
   _mesa_blake3_final(&ctx, layout->vk.blake3);

   *pSetLayout = advk_descriptor_set_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_GetDescriptorSetLayoutSupport(
   VkDevice _device,
   const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   VkDescriptorSetLayoutSupport *pSupport)
{
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *flags_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   bool has_var = false;
   VkDescriptorType var_type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
   uint32_t max_binding = 0;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      if (pCreateInfo->pBindings[i].binding >= max_binding)
         max_binding = pCreateInfo->pBindings[i].binding;
   }
   if (flags_info && flags_info->pBindingFlags) {
      for (uint32_t i = 0; i < pCreateInfo->bindingCount && i < flags_info->bindingCount; i++) {
         if (flags_info->pBindingFlags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
            has_var = true;
            var_type = pCreateInfo->pBindings[i].descriptorType;
         }
      }
   }

   pSupport->supported = VK_TRUE;
   vk_foreach_struct(stype, ext, pSupport->pNext) {
      if (stype == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT) {
         auto *var = static_cast<VkDescriptorSetVariableDescriptorCountLayoutSupport *>(ext);
         if (!has_var) {
            var->maxVariableDescriptorCount = 0;
         } else if (var_type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
            var->maxVariableDescriptorCount = 4096;
         } else {
            var->maxVariableDescriptorCount = 65536;
         }
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateDescriptorPool(VkDevice _device,
                          const VkDescriptorPoolCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(advk_device, dev, _device);

   struct advk_descriptor_pool *pool = static_cast<struct advk_descriptor_pool *>(
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool),
                       VK_OBJECT_TYPE_DESCRIPTOR_POOL));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&pool->sets);

   uint64_t bo_size = 0;
   for (uint32_t i = 0; i < pCreateInfo->poolSizeCount; i++) {
      if (pCreateInfo->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         bo_size += align64((uint64_t)pCreateInfo->pPoolSizes[i].descriptorCount,
                            ADVK_DESC_STRIDE_BYTES) +
                    (uint64_t)pCreateInfo->maxSets * ADVK_DESC_STRIDE_BYTES;
      } else if (pCreateInfo->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
         /* Reserve up to 4 slots per combined sampler to cover 3-plane YCbCr sets. */
         bo_size += (uint64_t)pCreateInfo->pPoolSizes[i].descriptorCount *
                    (4u * ADVK_DESC_STRIDE_BYTES);
      } else {
         uint32_t stride_bytes =
            advk_desc_stride_dwords(dev->pdev, pCreateInfo->pPoolSizes[i].type) * 4u;
         bo_size += (uint64_t)pCreateInfo->pPoolSizes[i].descriptorCount * stride_bytes;
      }
   }
   bo_size += (uint64_t)pCreateInfo->maxSets * ADVK_DESC_STRIDE_BYTES * 2u;
   bo_size = align64(MAX2(bo_size, UINT64_C(65536)), 4096);

   VkResult res = advk_bo_alloc(dev, bo_size, MSM_BO_WC, "advk_desc_pool", &pool->bo);
   if (res != VK_SUCCESS) {
      vk_object_free(&dev->vk, pAllocator, pool);
      return vk_error(dev, res);
   }

   if (!advk_bo_map(dev, pool->bo)) {
      advk_bo_unref(dev, pool->bo);
      vk_object_free(&dev->vk, pAllocator, pool);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pool->size_bytes = (uint32_t)bo_size;
   pool->current_offset = 0;

   *pDescriptorPool = advk_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

static void
advk_descriptor_set_destroy(struct advk_device *dev,
                            struct advk_descriptor_set *set)
{
   list_del(&set->pool_link);
   if (set->layout)
      vk_descriptor_set_layout_unref(&dev->vk, &set->layout->vk);
   vk_object_free(&dev->vk, NULL, set);
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyDescriptorPool(VkDevice _device,
                           VkDescriptorPool _pool,
                           const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_descriptor_pool, pool, _pool);
   if (!pool)
      return;

   list_for_each_entry_safe(struct advk_descriptor_set, set, &pool->sets, pool_link)
      advk_descriptor_set_destroy(dev, set);

   advk_bo_unref(dev, pool->bo);
   vk_object_free(&dev->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_ResetDescriptorPool(VkDevice _device,
                         VkDescriptorPool _pool,
                         VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_descriptor_pool, pool, _pool);

   list_for_each_entry_safe(struct advk_descriptor_set, set, &pool->sets, pool_link)
      advk_descriptor_set_destroy(dev, set);

   pool->current_offset = 0;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_AllocateDescriptorSets(VkDevice _device,
                            const VkDescriptorSetAllocateInfo *pAllocateInfo,
                            VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_descriptor_pool, pool, pAllocateInfo->descriptorPool);

   const VkDescriptorSetVariableDescriptorCountAllocateInfo *var_info =
      vk_find_struct_const(pAllocateInfo->pNext,
                           DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);

   uint32_t i = 0;
   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(advk_descriptor_set_layout, layout, pAllocateInfo->pSetLayouts[i]);

      uint32_t var_count = 0;
      uint32_t set_bytes = layout->size_bytes;
      if (layout->has_variable_descriptors) {
         const struct advk_desc_binding *vb = &layout->bindings[layout->variable_binding];
         var_count = (var_info && i < var_info->descriptorSetCount)
                        ? var_info->pDescriptorCounts[i]
                        : 0u;
         if (vb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
            set_bytes = layout->variable_offset_dwords * 4u +
                        align(var_count, ADVK_DESC_STRIDE_BYTES);
         } else {
            set_bytes = layout->variable_offset_dwords * 4u +
                        var_count * vb->stride_dwords * 4u;
         }
      }

      uint32_t alloc_size = align(MAX2(set_bytes, (uint32_t)ADVK_DESC_STRIDE_BYTES),
                                  ADVK_DESC_STRIDE_BYTES);
      if (pool->current_offset + alloc_size > pool->size_bytes)
         goto fail;

      uint32_t dyn_cnt = MIN2(layout->dynamic_count, (uint32_t)ADVK_MAX_DYNAMIC_BUFFERS);
      size_t set_struct_sz = sizeof(struct advk_descriptor_set) +
                             dyn_cnt * sizeof(struct advk_dynamic_buf);
      struct advk_descriptor_set *set = static_cast<struct advk_descriptor_set *>(
         vk_object_zalloc(&dev->vk, NULL, set_struct_sz,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET));
      if (!set)
         goto fail;

      set->layout = layout;
      vk_descriptor_set_layout_ref(&layout->vk);
      set->pool = pool;
      set->mapped_ptr = reinterpret_cast<uint32_t *>(
         static_cast<uint8_t *>(pool->bo->map) + pool->current_offset);
      set->iova = pool->bo->iova + pool->current_offset;
      set->var_descriptor_count = var_count;
      set->dynamic_bufs = dyn_cnt
                             ? reinterpret_cast<struct advk_dynamic_buf *>(set + 1)
                             : NULL;
      pool->current_offset += alloc_size;

      /* Pre-populate immutable samplers & inline uniform block UBO descriptors
       * only when the layout actually declares them (skipping uncached WC BO
       * zeroing and empty binding scans on regular sets, matching Turnip). */
      if (layout->has_immutable_samplers || layout->has_inline_uniforms) {
         for (uint32_t b = 0; b < layout->binding_count; b++) {
            const struct advk_desc_binding *bind = &layout->bindings[b];
            if (bind->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
               uint32_t iub_bytes = bind->is_variable ? var_count : bind->array_size;
               if (iub_bytes > 0) {
                  advk_write_ubo_descriptor(
                     set->mapped_ptr + bind->offset_dwords,
                     set->iova + (uint64_t)bind->inline_data_offset_dwords * 4u,
                     iub_bytes);
               }
               continue;
            }
            if (!bind->has_immutable_samplers || !bind->immutable_samplers)
               continue;
            uint32_t eff_cnt = bind->is_variable ? MIN2(var_count, bind->array_size) : bind->array_size;
            uint32_t samp_suboff =
               (bind->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                  ? (bind->has_ycbcr_samplers ? (3u * ADVK_DESC_STRIDE_DWORDS)
                                              : ADVK_DESC_STRIDE_DWORDS)
                  : 0u;
            for (uint32_t e = 0; e < eff_cnt; e++) {
               uint32_t *dst = set->mapped_ptr + bind->offset_dwords +
                               e * bind->stride_dwords + samp_suboff;
               if (bind->immutable_samplers[e])
                  memcpy(dst, bind->immutable_samplers[e]->descriptor, 16);
            }
         }
      }

      list_addtail(&set->pool_link, &pool->sets);
      pDescriptorSets[i] = advk_descriptor_set_to_handle(set);
   }
   return VK_SUCCESS;

fail:
   for (uint32_t j = 0; j < i; j++) {
      VK_FROM_HANDLE(advk_descriptor_set, set, pDescriptorSets[j]);
      advk_descriptor_set_destroy(dev, set);
      pDescriptorSets[j] = VK_NULL_HANDLE;
   }
   return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_FreeDescriptorSets(VkDevice _device,
                        VkDescriptorPool descriptorPool,
                        uint32_t descriptorSetCount,
                        const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(advk_descriptor_set, set, pDescriptorSets[i]);
      if (set)
         advk_descriptor_set_destroy(dev, set);
   }
   return VK_SUCCESS;
}

static void
advk_write_single_descriptor(struct advk_device *dev,
                             struct advk_descriptor_set *set,
                             const struct advk_desc_binding *bind,
                             VkDescriptorType type,
                             uint32_t arr_idx,
                             const void *src)
{
   if (advk_desc_is_dynamic(type)) {
      uint32_t didx = (uint32_t)bind->dynamic_offset_idx + arr_idx;
      if (!set->dynamic_bufs || didx >= ADVK_MAX_DYNAMIC_BUFFERS ||
          (set->layout && didx >= set->layout->dynamic_count))
         return;
      const auto *bi = static_cast<const VkDescriptorBufferInfo *>(src);
      VK_FROM_HANDLE(advk_buffer, buf, bi->buffer);
      uint64_t va = buf ? (buf->iova + bi->offset) : 0;
      uint32_t range = buf ? (uint32_t)vk_buffer_range(&buf->vk, bi->offset, bi->range) : 0;
      set->dynamic_bufs[didx] = (struct advk_dynamic_buf){
         .iova = va,
         .range = range,
         .is_ssbo = (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC),
      };
      return;
   }

   uint32_t *dst = set->mapped_ptr + bind->offset_dwords +
                   arr_idx * bind->stride_dwords;

   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: {
      const auto *bi = static_cast<const VkDescriptorBufferInfo *>(src);
      VK_FROM_HANDLE(advk_buffer, buf, bi->buffer);
      uint64_t va = buf ? (buf->iova + bi->offset) : 0;
      uint32_t range = buf ? (uint32_t)vk_buffer_range(&buf->vk, bi->offset, bi->range) : 0;
      advk_write_ubo_descriptor(dst, va, range);
      break;
   }
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      const auto *bi = static_cast<const VkDescriptorBufferInfo *>(src);
      VK_FROM_HANDLE(advk_buffer, buf, bi->buffer);
      uint64_t va = buf ? (buf->iova + bi->offset) : 0;
      uint32_t range = buf ? (uint32_t)vk_buffer_range(&buf->vk, bi->offset, bi->range) : 0;
      advk_write_ssbo_descriptor(dev, dst, va, range);
      break;
   }
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
      const auto *bv_handle = static_cast<const VkBufferView *>(src);
      VK_FROM_HANDLE(advk_buffer_view, bview, *bv_handle);
      if (bview)
         memcpy(dst, bview->descriptor, ADVK_DESC_STRIDE_BYTES);
      else
         memset(dst, 0, ADVK_DESC_STRIDE_BYTES);
      break;
   }
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
      const auto *ii = static_cast<const VkDescriptorImageInfo *>(src);
      VK_FROM_HANDLE(advk_image_view, iview, ii->imageView);
      if (iview)
         memcpy(dst, iview->view.descriptor, ADVK_DESC_STRIDE_BYTES);
      else
         memset(dst, 0, ADVK_DESC_STRIDE_BYTES);
      break;
   }
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
      const auto *ii = static_cast<const VkDescriptorImageInfo *>(src);
      VK_FROM_HANDLE(advk_image_view, iview, ii->imageView);
      if (iview)
         memcpy(dst, iview->view.storage_descriptor, ADVK_DESC_STRIDE_BYTES);
      else
         memset(dst, 0, ADVK_DESC_STRIDE_BYTES);
      break;
   }
   case VK_DESCRIPTOR_TYPE_SAMPLER: {
      if (!bind->has_immutable_samplers) {
         const auto *ii = static_cast<const VkDescriptorImageInfo *>(src);
         VK_FROM_HANDLE(advk_sampler, samp, ii->sampler);
         memset(dst, 0, ADVK_DESC_STRIDE_BYTES);
         if (samp)
            memcpy(dst, samp->descriptor, 16);
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
      const auto *ii = static_cast<const VkDescriptorImageInfo *>(src);
      VK_FROM_HANDLE(advk_image_view, iview, ii->imageView);
      if (iview)
         memcpy(dst, iview->view.descriptor, ADVK_DESC_STRIDE_BYTES);
      else
         memset(dst, 0, ADVK_DESC_STRIDE_BYTES);
      if (bind->has_ycbcr_samplers) {
         if (iview && iview->plane_count > 1)
            memcpy(dst + ADVK_DESC_STRIDE_DWORDS, iview->extra_views[0].descriptor, ADVK_DESC_STRIDE_BYTES);
         else
            memset(dst + ADVK_DESC_STRIDE_DWORDS, 0, ADVK_DESC_STRIDE_BYTES);
         if (iview && iview->plane_count > 2)
            memcpy(dst + 2 * ADVK_DESC_STRIDE_DWORDS, iview->extra_views[1].descriptor, ADVK_DESC_STRIDE_BYTES);
         else
            memset(dst + 2 * ADVK_DESC_STRIDE_DWORDS, 0, ADVK_DESC_STRIDE_BYTES);
      }
      if (!bind->has_immutable_samplers) {
         VK_FROM_HANDLE(advk_sampler, samp, ii->sampler);
         uint32_t samp_off = bind->has_ycbcr_samplers
                                ? (3u * ADVK_DESC_STRIDE_DWORDS)
                                : ADVK_DESC_STRIDE_DWORDS;
         uint32_t *sdst = dst + samp_off;
         memset(sdst, 0, ADVK_DESC_STRIDE_BYTES);
         if (samp)
            memcpy(sdst, samp->descriptor, 16);
      }
      break;
   }
   default:
      break;
   }
}

static void
advk_apply_descriptor_write(struct advk_device *dev,
                            struct advk_descriptor_set *set,
                            const VkWriteDescriptorSet *w)
{
   if (!set || !set->layout || w->dstBinding >= set->layout->binding_count)
      return;
   const struct advk_desc_binding *bind = &set->layout->bindings[w->dstBinding];
   uint32_t eff_size = bind->is_variable ? set->var_descriptor_count : bind->array_size;

   if (w->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      const VkWriteDescriptorSetInlineUniformBlock *iub =
         vk_find_struct_const(w->pNext, WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
      if (iub && iub->pData && w->dstArrayElement < eff_size) {
         uint32_t copy_bytes = MIN2(iub->dataSize, eff_size - w->dstArrayElement);
         uint8_t *dst_bytes = reinterpret_cast<uint8_t *>(
            set->mapped_ptr + bind->inline_data_offset_dwords);
         memcpy(dst_bytes + w->dstArrayElement, iub->pData, copy_bytes);
      }
      return;
   }

   uint32_t cur_binding = w->dstBinding;
   uint32_t arr_idx = w->dstArrayElement;
   for (uint32_t e = 0; e < w->descriptorCount; e++) {
      /* Vulkan spec: consecutive binding overflow when descriptorCount exceeds
       * the remaining array elements of cur_binding. */
      while (cur_binding < set->layout->binding_count) {
         const struct advk_desc_binding *cb = &set->layout->bindings[cur_binding];
         uint32_t cb_size = cb->is_variable ? set->var_descriptor_count : cb->array_size;
         if (arr_idx < cb_size)
            break;
         cur_binding++;
         arr_idx = 0;
      }
      if (cur_binding >= set->layout->binding_count)
         break;
      const struct advk_desc_binding *cb = &set->layout->bindings[cur_binding];

      const void *src = NULL;
      switch (w->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         src = &w->pBufferInfo[e];
         break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         src = &w->pTexelBufferView[e];
         break;
      default:
         src = &w->pImageInfo[e];
         break;
      }
      advk_write_single_descriptor(dev, set, cb, w->descriptorType, arr_idx, src);
      arr_idx++;
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_UpdateDescriptorSets(VkDevice _device,
                          uint32_t descriptorWriteCount,
                          const VkWriteDescriptorSet *pDescriptorWrites,
                          uint32_t descriptorCopyCount,
                          const VkCopyDescriptorSet *pDescriptorCopies)
{
   VK_FROM_HANDLE(advk_device, dev, _device);

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
      VK_FROM_HANDLE(advk_descriptor_set, set, w->dstSet);
      advk_apply_descriptor_write(dev, set, w);
   }

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *c = &pDescriptorCopies[i];
      VK_FROM_HANDLE(advk_descriptor_set, src_set, c->srcSet);
      VK_FROM_HANDLE(advk_descriptor_set, dst_set, c->dstSet);
      if (!src_set || !dst_set ||
          c->srcBinding >= src_set->layout->binding_count ||
          c->dstBinding >= dst_set->layout->binding_count)
         continue;

      const struct advk_desc_binding *sb = &src_set->layout->bindings[c->srcBinding];
      const struct advk_desc_binding *db = &dst_set->layout->bindings[c->dstBinding];
      uint32_t s_lim = sb->is_variable ? src_set->var_descriptor_count : sb->array_size;
      uint32_t d_lim = db->is_variable ? dst_set->var_descriptor_count : db->array_size;

      if (sb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK &&
          db->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         if (c->srcArrayElement < s_lim && c->dstArrayElement < d_lim) {
            uint32_t max_copy = MIN2(c->descriptorCount,
                                     MIN2(s_lim - c->srcArrayElement, d_lim - c->dstArrayElement));
            const uint8_t *sp = reinterpret_cast<const uint8_t *>(
               src_set->mapped_ptr + sb->inline_data_offset_dwords);
            uint8_t *dp = reinterpret_cast<uint8_t *>(
               dst_set->mapped_ptr + db->inline_data_offset_dwords);
            memcpy(dp + c->dstArrayElement, sp + c->srcArrayElement, max_copy);
         }
         continue;
      }

      for (uint32_t e = 0; e < c->descriptorCount; e++) {
         uint32_t sa = c->srcArrayElement + e;
         uint32_t da = c->dstArrayElement + e;
         if (sa >= s_lim || da >= d_lim)
            break;
         if (advk_desc_is_dynamic(sb->type)) {
            uint32_t si = (uint32_t)sb->dynamic_offset_idx + sa;
            uint32_t di = (uint32_t)db->dynamic_offset_idx + da;
            if (src_set->dynamic_bufs && dst_set->dynamic_bufs &&
                si < src_set->layout->dynamic_count && di < dst_set->layout->dynamic_count &&
                si < ADVK_MAX_DYNAMIC_BUFFERS && di < ADVK_MAX_DYNAMIC_BUFFERS)
               dst_set->dynamic_bufs[di] = src_set->dynamic_bufs[si];
         } else {
            uint32_t *sp = src_set->mapped_ptr + sb->offset_dwords + sa * sb->stride_dwords;
            uint32_t *dp = dst_set->mapped_ptr + db->offset_dwords + da * db->stride_dwords;
            uint32_t copy_bytes = MIN2(sb->stride_dwords, db->stride_dwords) * 4u;
            memcpy(dp, sp, copy_bytes);
         }
      }
   }
}

static void
advk_apply_descriptor_template(struct advk_device *dev,
                               struct advk_descriptor_set *set,
                               const struct vk_descriptor_update_template *templ,
                               const void *pData)
{
   if (!set || !set->layout || !templ || !pData)
      return;

   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &templ->entries[i];
      if (entry->binding >= set->layout->binding_count)
         continue;
      const struct advk_desc_binding *bind = &set->layout->bindings[entry->binding];
      uint32_t eff_size = bind->is_variable ? set->var_descriptor_count : bind->array_size;
      if (entry->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         if (entry->array_element < eff_size) {
            uint32_t copy_bytes = MIN2(entry->array_count, eff_size - entry->array_element);
            uint8_t *dst_bytes = reinterpret_cast<uint8_t *>(
               set->mapped_ptr + bind->inline_data_offset_dwords);
            memcpy(dst_bytes + entry->array_element,
                   static_cast<const uint8_t *>(pData) + entry->offset,
                   copy_bytes);
         }
         continue;
      }
      uint32_t cur_binding = entry->binding;
      uint32_t arr_idx = entry->array_element;
      for (uint32_t e = 0; e < entry->array_count; e++) {
         while (cur_binding < set->layout->binding_count) {
            const struct advk_desc_binding *cb = &set->layout->bindings[cur_binding];
            uint32_t cb_size = cb->is_variable ? set->var_descriptor_count : cb->array_size;
            if (arr_idx < cb_size)
               break;
            cur_binding++;
            arr_idx = 0;
         }
         if (cur_binding >= set->layout->binding_count)
            break;
         const struct advk_desc_binding *cb = &set->layout->bindings[cur_binding];
         const void *src = static_cast<const uint8_t *>(pData) +
                           entry->offset + e * entry->stride;
         advk_write_single_descriptor(dev, set, cb, entry->type, arr_idx, src);
         arr_idx++;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_UpdateDescriptorSetWithTemplate(
   VkDevice _device,
   VkDescriptorSet descriptorSet,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate,
   const void *pData)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_descriptor_set, set, descriptorSet);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, descriptorUpdateTemplate);
   advk_apply_descriptor_template(dev, set, templ, pData);
}

static void
advk_push_desc_prepare_and_upload(struct advk_cmd_buffer *cmd,
                                  struct advk_descriptor_state *ds,
                                  struct advk_descriptor_set_layout *sl,
                                  uint32_t set_idx,
                                  uint32_t write_count,
                                  const VkWriteDescriptorSet *writes,
                                  const struct vk_descriptor_update_template *templ,
                                  const void *templ_data)
{
   if (!sl || set_idx >= ADVK_MAX_SETS)
      return;
   uint32_t bytes = align(MAX2(sl->size_bytes, (uint32_t)ADVK_DESC_STRIDE_BYTES),
                          ADVK_DESC_STRIDE_BYTES);
   if (bytes > sizeof(ds->push_desc_shadow))
      return;

   if (ds->push_set.layout != sl) {
      memset(ds->push_desc_shadow, 0, bytes);
      ds->push_set.layout = sl;
      ds->push_set.mapped_ptr = ds->push_desc_shadow;
      ds->push_set.var_descriptor_count = 0;
      for (uint32_t b = 0; b < sl->binding_count; b++) {
         const struct advk_desc_binding *bind = &sl->bindings[b];
         if (!bind->has_immutable_samplers || !bind->immutable_samplers)
            continue;
         uint32_t samp_suboff =
            (bind->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
               ? (bind->has_ycbcr_samplers ? (3u * ADVK_DESC_STRIDE_DWORDS)
                                           : ADVK_DESC_STRIDE_DWORDS)
               : 0u;
         for (uint32_t e = 0; e < bind->array_size; e++) {
            uint32_t *dst = ds->push_desc_shadow + bind->offset_dwords +
                            e * bind->stride_dwords + samp_suboff;
            if (bind->immutable_samplers[e])
               memcpy(dst, bind->immutable_samplers[e]->descriptor, 16);
         }
      }
   }

   for (uint32_t i = 0; i < write_count; i++)
      advk_apply_descriptor_write(cmd->device, &ds->push_set, &writes[i]);
   if (templ && templ_data)
      advk_apply_descriptor_template(cmd->device, &ds->push_set, templ, templ_data);

   struct advk_cs_alloc alloc = {};
   if (advk_cs_alloc_data(&cmd->sub_cs, bytes / 4u, ADVK_DESC_STRIDE_DWORDS, &alloc) != VK_SUCCESS)
      return;

   memcpy(alloc.map, ds->push_desc_shadow, bytes);
   for (uint32_t b = 0; b < sl->binding_count; b++) {
      const struct advk_desc_binding *bind = &sl->bindings[b];
      if (bind->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK && bind->array_size > 0) {
         advk_write_ubo_descriptor(
            alloc.map + bind->offset_dwords,
            alloc.iova + (uint64_t)bind->inline_data_offset_dwords * 4u,
            bind->array_size);
      }
   }

   ds->push_set.iova = alloc.iova;
   ds->sets[set_idx] = &ds->push_set;
   ds->dynamic_offset_count[set_idx] = 0;
   ds->dirty = true;
}

static struct advk_descriptor_set_layout *
advk_resolve_push_set_layout(VkPipelineLayout layout_handle,
                             const void *pNext,
                             uint32_t set_idx)
{
   if (layout_handle != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_pipeline_layout, pl, layout_handle);
      if (pl && set_idx < pl->set_count && pl->set_layouts[set_idx]) {
         return container_of(pl->set_layouts[set_idx],
                             struct advk_descriptor_set_layout, vk);
      }
      return NULL;
   }
   /* VK_KHR_maintenance6 allows layout == VK_NULL_HANDLE with
    * VkPipelineLayoutCreateInfo chained in pNext! */
   const VkPipelineLayoutCreateInfo *pl_ci =
      vk_find_struct_const(pNext, PIPELINE_LAYOUT_CREATE_INFO);
   if (pl_ci && set_idx < pl_ci->setLayoutCount && pl_ci->pSetLayouts[set_idx]) {
      VK_FROM_HANDLE(advk_descriptor_set_layout, sl, pl_ci->pSetLayouts[set_idx]);
      return sl;
   }
   return NULL;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdPushDescriptorSet2(VkCommandBuffer commandBuffer,
                           const VkPushDescriptorSetInfo *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   struct advk_descriptor_set_layout *sl = advk_resolve_push_set_layout(
      pPushDescriptorSetInfo->layout, pPushDescriptorSetInfo->pNext,
      pPushDescriptorSetInfo->set);
   if (!sl)
      return;

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      advk_push_desc_prepare_and_upload(cmd, &cmd->compute_desc, sl,
                                        pPushDescriptorSetInfo->set,
                                        pPushDescriptorSetInfo->descriptorWriteCount,
                                        pPushDescriptorSetInfo->pDescriptorWrites,
                                        NULL, NULL);
   }
   if (pPushDescriptorSetInfo->stageFlags & ~VK_SHADER_STAGE_COMPUTE_BIT) {
      advk_push_desc_prepare_and_upload(cmd, &cmd->graphics_desc, sl,
                                        pPushDescriptorSetInfo->set,
                                        pPushDescriptorSetInfo->descriptorWriteCount,
                                        pPushDescriptorSetInfo->pDescriptorWrites,
                                        NULL, NULL);
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdPushDescriptorSetWithTemplate2(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfo *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   if (!templ)
      return;
   struct advk_descriptor_set_layout *sl = advk_resolve_push_set_layout(
      pPushDescriptorSetWithTemplateInfo->layout,
      pPushDescriptorSetWithTemplateInfo->pNext,
      pPushDescriptorSetWithTemplateInfo->set);
   if (!sl)
      return;

   if (templ->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
      advk_push_desc_prepare_and_upload(cmd, &cmd->compute_desc, sl,
                                        pPushDescriptorSetWithTemplateInfo->set,
                                        0, NULL, templ,
                                        pPushDescriptorSetWithTemplateInfo->pData);
   } else {
      advk_push_desc_prepare_and_upload(cmd, &cmd->graphics_desc, sl,
                                        pPushDescriptorSetWithTemplateInfo->set,
                                        0, NULL, templ,
                                        pPushDescriptorSetWithTemplateInfo->pData);
   }
}
