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

   uint32_t offset_dwords = 0;
   uint32_t dyn_idx = 0;
   uint32_t dyn_slot = 0;

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &sorted[i];
      struct advk_desc_binding *dst = &layout->bindings[b->binding];
      dst->type = b->descriptorType;
      dst->array_size = b->descriptorCount;
      dst->stride_dwords = advk_desc_stride_dwords(dev->pdev, b->descriptorType);

      if (advk_desc_is_dynamic(b->descriptorType)) {
         dst->dynamic_offset_idx = (int32_t)dyn_idx;
         dst->dynamic_slot_offset = (int32_t)dyn_slot;
         dyn_idx += b->descriptorCount;
         dyn_slot += b->descriptorCount * (dst->stride_dwords / ADVK_DESC_STRIDE_DWORDS);
      } else {
         dst->offset_dwords = offset_dwords;
         offset_dwords += b->descriptorCount * dst->stride_dwords;
      }

      if ((b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
           b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) &&
          b->pImmutableSamplers && b->descriptorCount > 0) {
         dst->has_immutable_samplers = true;
         dst->immutable_samplers = static_cast<struct advk_sampler **>(
            vk_zalloc(&dev->vk.alloc,
                      b->descriptorCount * sizeof(struct advk_sampler *), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
         if (!dst->immutable_samplers) {
            free(sorted);
            advk_descriptor_set_layout_destroy(&dev->vk, &layout->vk);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         for (uint32_t s = 0; s < b->descriptorCount; s++)
            dst->immutable_samplers[s] = advk_sampler_from_handle(b->pImmutableSamplers[s]);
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
   pSupport->supported = VK_TRUE;
   vk_foreach_struct(stype, ext, pSupport->pNext) {
      if (stype == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT) {
         auto *var = static_cast<VkDescriptorSetVariableDescriptorCountLayoutSupport *>(ext);
         var->maxVariableDescriptorCount = 4096;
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
      uint32_t stride_bytes =
         advk_desc_stride_dwords(dev->pdev, pCreateInfo->pPoolSizes[i].type) * 4u;
      bo_size += (uint64_t)pCreateInfo->pPoolSizes[i].descriptorCount * stride_bytes;
   }
   bo_size += (uint64_t)pCreateInfo->maxSets * ADVK_DESC_STRIDE_BYTES;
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

   uint32_t i = 0;
   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(advk_descriptor_set_layout, layout, pAllocateInfo->pSetLayouts[i]);

      uint32_t alloc_size = align(MAX2(layout->size_bytes, (uint32_t)ADVK_DESC_STRIDE_BYTES),
                                  ADVK_DESC_STRIDE_BYTES);
      if (pool->current_offset + alloc_size > pool->size_bytes)
         goto fail;

      struct advk_descriptor_set *set = static_cast<struct advk_descriptor_set *>(
         vk_object_zalloc(&dev->vk, NULL, sizeof(*set),
                          VK_OBJECT_TYPE_DESCRIPTOR_SET));
      if (!set)
         goto fail;

      set->layout = layout;
      vk_descriptor_set_layout_ref(&layout->vk);
      set->pool = pool;
      set->mapped_ptr = reinterpret_cast<uint32_t *>(
         static_cast<uint8_t *>(pool->bo->map) + pool->current_offset);
      set->iova = pool->bo->iova + pool->current_offset;
      pool->current_offset += alloc_size;

      memset(set->mapped_ptr, 0, alloc_size);

      /* Pre-populate immutable samplers. */
      for (uint32_t b = 0; b < layout->binding_count; b++) {
         const struct advk_desc_binding *bind = &layout->bindings[b];
         if (!bind->has_immutable_samplers || !bind->immutable_samplers)
            continue;
         uint32_t samp_suboff =
            (bind->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
               ? ADVK_DESC_STRIDE_DWORDS
               : 0u;
         for (uint32_t e = 0; e < bind->array_size; e++) {
            uint32_t *dst = set->mapped_ptr + bind->offset_dwords +
                            e * bind->stride_dwords + samp_suboff;
            if (bind->immutable_samplers[e])
               memcpy(dst, bind->immutable_samplers[e]->descriptor, 16);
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
      if (didx >= ADVK_MAX_DYNAMIC_BUFFERS)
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
      if (!bind->has_immutable_samplers) {
         VK_FROM_HANDLE(advk_sampler, samp, ii->sampler);
         uint32_t *sdst = dst + ADVK_DESC_STRIDE_DWORDS;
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
      if (!set || w->dstBinding >= set->layout->binding_count)
         continue;
      const struct advk_desc_binding *bind = &set->layout->bindings[w->dstBinding];

      for (uint32_t e = 0; e < w->descriptorCount; e++) {
         uint32_t arr_idx = w->dstArrayElement + e;
         if (arr_idx >= bind->array_size)
            break;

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
         advk_write_single_descriptor(dev, set, bind, w->descriptorType, arr_idx, src);
      }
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

      for (uint32_t e = 0; e < c->descriptorCount; e++) {
         uint32_t sa = c->srcArrayElement + e;
         uint32_t da = c->dstArrayElement + e;
         if (sa >= sb->array_size || da >= db->array_size)
            break;
         if (advk_desc_is_dynamic(sb->type)) {
            uint32_t si = (uint32_t)sb->dynamic_offset_idx + sa;
            uint32_t di = (uint32_t)db->dynamic_offset_idx + da;
            if (si < ADVK_MAX_DYNAMIC_BUFFERS && di < ADVK_MAX_DYNAMIC_BUFFERS)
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
   if (!set || !templ || !pData)
      return;

   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &templ->entries[i];
      if (entry->binding >= set->layout->binding_count)
         continue;
      const struct advk_desc_binding *bind = &set->layout->bindings[entry->binding];
      for (uint32_t e = 0; e < entry->array_count; e++) {
         uint32_t arr_idx = entry->array_element + e;
         if (arr_idx >= bind->array_size)
            break;
         const void *src = static_cast<const uint8_t *>(pData) +
                           entry->offset + e * entry->stride;
         advk_write_single_descriptor(dev, set, bind, entry->type, arr_idx, src);
      }
   }
}
