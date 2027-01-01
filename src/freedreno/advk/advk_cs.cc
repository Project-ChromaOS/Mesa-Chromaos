/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK A7xx/A8xx PM4 Command Stream allocator and entry management.
 */

#include "advk_private.h"

void
advk_cs_init(struct advk_cs *cs, struct advk_device *dev, uint32_t chunk_size)
{
   memset(cs, 0, sizeof(*cs));
   cs->device = dev;
   cs->chunk_size = MAX2(chunk_size, 4096u);
   cs->status = VK_SUCCESS;
}

void
advk_cs_end_entry(struct advk_cs *cs)
{
   if (!cs->cur_bo || cs->cur == cs->start)
      return;

   uint32_t size_bytes = (uint32_t)((uintptr_t)cs->cur - (uintptr_t)cs->start);
   if (cs->entry_count == cs->entry_capacity) {
      uint32_t new_cap = MAX2(cs->entry_capacity * 2, 8u);
      auto *new_entries = static_cast<struct advk_cs_entry *>(
         vk_realloc(&cs->device->vk.alloc, cs->entries,
                    new_cap * sizeof(*cs->entries), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
      if (!new_entries) {
         cs->status = VK_ERROR_OUT_OF_HOST_MEMORY;
         return;
      }
      cs->entries = new_entries;
      cs->entry_capacity = new_cap;
   }

   cs->entries[cs->entry_count++] = (struct advk_cs_entry){
      .bo = cs->cur_bo,
      .offset = cs->cur_bo_offset,
      .size = size_bytes,
   };
   cs->cur_bo_offset += size_bytes;
   cs->start = cs->cur;
}

void
advk_cs_append_entry(struct advk_cs *cs, const struct advk_cs_entry *ent)
{
   if (!ent || !ent->bo || ent->size == 0)
      return;
   if (cs->entry_count == cs->entry_capacity) {
      uint32_t new_cap = MAX2(cs->entry_capacity * 2, 8u);
      auto *new_entries = static_cast<struct advk_cs_entry *>(
         vk_realloc(&cs->device->vk.alloc, cs->entries,
                    new_cap * sizeof(*cs->entries), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
      if (!new_entries) {
         cs->status = VK_ERROR_OUT_OF_HOST_MEMORY;
         return;
      }
      cs->entries = new_entries;
      cs->entry_capacity = new_cap;
   }
   cs->entries[cs->entry_count++] = *ent;
}

static VkResult
advk_cs_add_bo(struct advk_cs *cs, uint32_t min_bytes)
{
   advk_cs_end_entry(cs);
   if (cs->status != VK_SUCCESS)
      return cs->status;

   /* Fast path: reuse retained pre-mapped chunks from previous frame reset. */
   if (cs->cur_bo && cs->cur_bo_idx + 1 < cs->bo_count) {
      for (uint32_t idx = cs->cur_bo_idx + 1; idx < cs->bo_count; idx++) {
         struct advk_bo *reuse = cs->bos[idx];
         if (reuse && reuse->map && reuse->size >= min_bytes) {
            if (idx != cs->cur_bo_idx + 1) {
               struct advk_bo *tmp = cs->bos[cs->cur_bo_idx + 1];
               cs->bos[cs->cur_bo_idx + 1] = reuse;
               cs->bos[idx] = tmp;
            }
            cs->cur_bo_idx++;
            cs->cur_bo = reuse;
            cs->cur_bo_offset = 0;
            cs->start = static_cast<uint32_t *>(reuse->map);
            cs->cur = cs->start;
            cs->end = cs->start + (reuse->size / sizeof(uint32_t));
            return VK_SUCCESS;
         }
      }
   }

   uint32_t alloc_size = align(MAX2(cs->chunk_size, min_bytes), 4096u);
   struct advk_bo *bo = NULL;
   VkResult res = advk_bo_alloc(cs->device, alloc_size, MSM_BO_WC, "advk_cs", &bo);
   if (res != VK_SUCCESS) {
      cs->status = res;
      return res;
   }

   void *map = advk_bo_map(cs->device, bo);
   if (!map) {
      advk_bo_unref(cs->device, bo);
      cs->status = VK_ERROR_OUT_OF_HOST_MEMORY;
      return cs->status;
   }

   if (cs->bo_count == cs->bo_capacity) {
      uint32_t new_cap = MAX2(cs->bo_capacity * 2, 4u);
      auto **new_bos = static_cast<struct advk_bo **>(
         vk_realloc(&cs->device->vk.alloc, cs->bos,
                    new_cap * sizeof(*cs->bos), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
      if (!new_bos) {
         advk_bo_unref(cs->device, bo);
         cs->status = VK_ERROR_OUT_OF_HOST_MEMORY;
         return cs->status;
      }
      cs->bos = new_bos;
      cs->bo_capacity = new_cap;
   }

   cs->cur_bo_idx = cs->bo_count;
   cs->bos[cs->bo_count++] = bo;
   cs->cur_bo = bo;
   cs->cur_bo_offset = 0;
   cs->start = static_cast<uint32_t *>(map);
   cs->cur = cs->start;
   cs->end = cs->start + (alloc_size / sizeof(uint32_t));
   return VK_SUCCESS;
}

VkResult
advk_cs_reserve_space(struct advk_cs *cs, uint32_t dwords)
{
   if (cs->status != VK_SUCCESS)
      return cs->status;

   if (cs->cur && (uint32_t)(cs->end - cs->cur) >= dwords)
      return VK_SUCCESS;

   return advk_cs_add_bo(cs, dwords * sizeof(uint32_t));
}

VkResult
advk_cs_alloc_data(struct advk_cs *cs,
                   uint32_t dwords,
                   uint32_t align_dwords,
                   struct advk_cs_alloc *out)
{
   if (cs->status != VK_SUCCESS)
      return cs->status;

   align_dwords = MAX2(align_dwords, 1u);
   uint32_t pad = 0;
   if (cs->cur && cs->cur_bo) {
      uint32_t cur_dw = (uint32_t)(cs->cur - static_cast<uint32_t *>(cs->cur_bo->map));
      uint32_t aligned_dw = align(cur_dw, align_dwords);
      pad = aligned_dw - cur_dw;
   }

   if (!cs->cur || (uint32_t)(cs->end - cs->cur) < pad + dwords) {
      VkResult res = advk_cs_add_bo(cs, (dwords + align_dwords) * sizeof(uint32_t));
      if (res != VK_SUCCESS)
         return res;
      pad = 0;
   }

   cs->cur += pad;
   uint32_t byte_off = (uint32_t)((uintptr_t)cs->cur - (uintptr_t)cs->cur_bo->map);
   out->map = cs->cur;
   out->iova = cs->cur_bo->iova + byte_off;
   cs->cur += dwords;
   cs->start = cs->cur;
   cs->cur_bo_offset = byte_off + dwords * sizeof(uint32_t);
   return VK_SUCCESS;
}

void
advk_cs_reset(struct advk_cs *cs)
{
   /* Retain up to 8 normal-sized chunks (<= 512 KiB) across command buffer
    * resets to eliminate per-frame KGSL GPUOBJ alloc/mmap/free churn while
    * promptly releasing oversized transient chunks. */
   const uint32_t max_retain_bos = 8u;
   uint32_t kept = 0;
   for (uint32_t i = 0; i < cs->bo_count; i++) {
      struct advk_bo *bo = cs->bos[i];
      if (kept < max_retain_bos && bo && bo->map && bo->size <= cs->chunk_size) {
         cs->bos[kept++] = bo;
      } else if (bo) {
         advk_bo_unref(cs->device, bo);
      }
   }
   cs->bo_count = kept;
   cs->entry_count = 0;
   cs->status = VK_SUCCESS;
   if (kept > 0) {
      cs->cur_bo_idx = 0;
      cs->cur_bo = cs->bos[0];
      cs->cur_bo_offset = 0;
      cs->start = static_cast<uint32_t *>(cs->cur_bo->map);
      cs->cur = cs->start;
      cs->end = cs->start + (cs->cur_bo->size / sizeof(uint32_t));
   } else {
      cs->cur_bo_idx = 0;
      cs->cur_bo = NULL;
      cs->cur_bo_offset = 0;
      cs->start = cs->cur = cs->end = NULL;
   }
}

void
advk_cs_finish(struct advk_cs *cs)
{
   for (uint32_t i = 0; i < cs->bo_count; i++)
      advk_bo_unref(cs->device, cs->bos[i]);
   if (cs->device) {
      vk_free(&cs->device->vk.alloc, cs->bos);
      vk_free(&cs->device->vk.alloc, cs->entries);
   }
   memset(cs, 0, sizeof(*cs));
}
