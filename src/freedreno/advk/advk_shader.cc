/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Shader Compilation & Pipeline Builder.
 * Compiles SPIR-V -> NIR -> ADVK Bindless Lowering -> Rust IR-Next directly.
 * ZERO Turnip code, ZERO libfreedreno_ir3 fallback!
 */

#include "advk_private.h"

#if defined(__GLIBC__) || defined(__BIONIC__)
#include <malloc.h>
#endif
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/blob.h"
#include "util/hash_table.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"

struct advk_desc_lower_ctx {
   struct advk_physical_device *pdev;
   const struct vk_pipeline_layout *layout;
   uint32_t dynamic_slot_base[ADVK_MAX_SETS];
   bool has_consts_ubo;
   int32_t consts_ubo_idx;
   bool is_multiview;
};

static struct advk_descriptor_set_layout *
advk_get_set_layout(const struct vk_pipeline_layout *layout, uint32_t set)
{
   if (!layout || set >= layout->set_count || !layout->set_layouts[set])
      return NULL;
   return container_of(layout->set_layouts[set],
                       struct advk_descriptor_set_layout, vk);
}

static bool
advk_resolve_binding(const struct advk_desc_lower_ctx *ctx,
                     uint32_t set,
                     uint32_t binding,
                     uint32_t *out_hw_set,
                     uint32_t *out_base_slot,
                     uint32_t *out_stride_slots,
                     VkDescriptorType *out_type,
                     bool *out_has_ycbcr = NULL,
                     bool *out_can_speculate = NULL)
{
   struct advk_descriptor_set_layout *sl = advk_get_set_layout(ctx->layout, set);
   if (!sl || binding >= sl->binding_count)
      return false;
   const struct advk_desc_binding *b = &sl->bindings[binding];
   *out_type = b->type;
   *out_stride_slots = MAX2(1u, b->stride_dwords / ADVK_DESC_STRIDE_DWORDS);
   if (out_has_ycbcr)
      *out_has_ycbcr = b->has_ycbcr_samplers;
   if (out_can_speculate)
      *out_can_speculate = (!b->is_variable && b->array_size == 1);
   if (b->dynamic_slot_offset >= 0) {
      *out_hw_set = ADVK_DYNAMIC_SET_IDX;
      *out_base_slot = ctx->dynamic_slot_base[set] + (uint32_t)b->dynamic_slot_offset;
   } else {
      *out_hw_set = set;
      *out_base_slot = b->offset_dwords / ADVK_DESC_STRIDE_DWORDS;
   }
   return true;
}

static const struct vk_ycbcr_conversion_state *
advk_lookup_ycbcr_conversion(const void *data,
                             uint32_t set,
                             uint32_t binding,
                             uint32_t array_index)
{
   const auto *layout = static_cast<const struct vk_pipeline_layout *>(data);
   struct advk_descriptor_set_layout *sl = advk_get_set_layout(layout, set);
   if (!sl || binding >= sl->binding_count)
      return NULL;
   const struct advk_desc_binding *b = &sl->bindings[binding];
   if (!b->has_immutable_samplers || !b->immutable_samplers || array_index >= b->array_size)
      return NULL;
   struct advk_sampler *samp = b->immutable_samplers[array_index];
   if (!samp || !samp->vk.ycbcr_conversion)
      return NULL;
   return &samp->vk.ycbcr_conversion->state;
}

static nir_def *
advk_build_bindless_handle(nir_builder *b,
                           uint32_t hw_set,
                           uint32_t base_slot,
                           uint32_t stride_slots,
                           nir_def *array_idx,
                           uint32_t sub_slot,
                           bool can_speculate = false)
{
   nir_def *idx;
   bool const_idx = false;
   if (!array_idx) {
      idx = nir_imm_int(b, base_slot + sub_slot);
      const_idx = true;
   } else if (nir_src_is_const(nir_src_for_ssa(array_idx))) {
      uint32_t c = nir_src_as_uint(nir_src_for_ssa(array_idx));
      idx = nir_imm_int(b, base_slot + c * stride_slots + sub_slot);
      const_idx = true;
   } else {
      idx = array_idx;
      if (stride_slots != 1)
         idx = nir_imul_imm(b, idx, stride_slots);
      if (base_slot + sub_slot != 0)
         idx = nir_iadd_imm(b, idx, base_slot + sub_slot);
   }
   enum gl_access_qualifier acc =
      (can_speculate && const_idx) ? ACCESS_CAN_SPECULATE
                                   : static_cast<enum gl_access_qualifier>(0);
   return nir_bindless_resource_ir3(b, 32, idx, .desc_set = hw_set, .access = acc);
}

/* Walk an image/texture deref chain to extract (var, array_index). */
static nir_variable *
advk_deref_get_var_and_index(nir_builder *b,
                             nir_deref_instr *deref,
                             nir_def **out_index)
{
   nir_def *idx = NULL;
   uint32_t stride = 1;
   while (deref && deref->deref_type != nir_deref_type_var) {
      if (deref->deref_type == nir_deref_type_array) {
         nir_def *arr = deref->arr.index.ssa;
         if (arr->bit_size != 32)
            arr = nir_u2u32(b, arr);
         if (stride != 1)
            arr = nir_imul_imm(b, arr, stride);
         idx = idx ? nir_iadd(b, idx, arr) : arr;
         stride *= MAX2(1u, glsl_get_aoa_size(deref->type));
      }
      deref = nir_deref_instr_parent(deref);
   }
   *out_index = idx;
   return deref ? deref->var : NULL;
}

static bool
advk_lower_desc_instr(nir_builder *b, nir_instr *instr, void *cb_data)
{
   auto *ctx = static_cast<struct advk_desc_lower_ctx *>(cb_data);

   /* 1. Lower texture/sampler derefs on nir_tex_instr -> bindless handles. */
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      bool progress = false;
      b->cursor = nir_before_instr(instr);

      if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS) {
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         progress = true;
      } else if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
         tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
         progress = true;
      }

      uint32_t plane = 0;
      int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
      if (plane_idx >= 0) {
         plane = nir_src_as_uint(tex->src[plane_idx].src);
         nir_tex_instr_remove_src(tex, plane_idx);
         progress = true;
      }

      int tex_deref_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      if (tex_deref_idx >= 0) {
         nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_deref_idx].src);
         nir_def *arr = NULL;
         nir_variable *var = advk_deref_get_var_and_index(b, deref, &arr);
         uint32_t hw_set = 0, base_slot = 0, stride_slots = 1;
         VkDescriptorType dtype = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
         bool has_ycbcr = false;
         bool can_spec = false;
         if (var && advk_resolve_binding(ctx, var->data.descriptor_set, var->data.binding,
                                         &hw_set, &base_slot, &stride_slots, &dtype,
                                         &has_ycbcr, &can_spec)) {
            uint32_t sub = has_ycbcr ? MIN2(plane, 2u) : 0u;
            nir_def *h = advk_build_bindless_handle(b, hw_set, base_slot, stride_slots,
                                                    arr, sub, can_spec);
            tex->src[tex_deref_idx].src_type = nir_tex_src_texture_handle;
            nir_src_rewrite(&tex->src[tex_deref_idx].src, h);
            progress = true;
         }
      }

      int samp_deref_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
      if (samp_deref_idx >= 0) {
         nir_deref_instr *deref = nir_src_as_deref(tex->src[samp_deref_idx].src);
         nir_def *arr = NULL;
         nir_variable *var = advk_deref_get_var_and_index(b, deref, &arr);
         uint32_t hw_set = 0, base_slot = 0, stride_slots = 1;
         VkDescriptorType dtype = VK_DESCRIPTOR_TYPE_SAMPLER;
         bool has_ycbcr = false;
         bool can_spec = false;
         if (var && advk_resolve_binding(ctx, var->data.descriptor_set, var->data.binding,
                                         &hw_set, &base_slot, &stride_slots, &dtype,
                                         &has_ycbcr, &can_spec)) {
            uint32_t sub = (dtype == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                              ? (has_ycbcr ? 3u : 1u) : 0u;
            nir_def *h = advk_build_bindless_handle(b, hw_set, base_slot, stride_slots,
                                                    arr, sub, can_spec);
            tex->src[samp_deref_idx].src_type = nir_tex_src_sampler_handle;
            nir_src_rewrite(&tex->src[samp_deref_idx].src, h);
            progress = true;
         }
      }
      return progress;
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      uint32_t set = nir_intrinsic_desc_set(intr);
      uint32_t binding = nir_intrinsic_binding(intr);
      uint32_t hw_set = 0, base_slot = 0, stride_slots = 1;
      VkDescriptorType dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bool can_spec = false;
      if (!advk_resolve_binding(ctx, set, binding, &hw_set, &base_slot, &stride_slots,
                                &dtype, NULL, &can_spec)) {
         hw_set = set;
         base_slot = binding;
         stride_slots = 1;
      }
      nir_def *h = advk_build_bindless_handle(b, hw_set, base_slot, stride_slots,
                                              intr->src[0].ssa, 0, can_spec);
      /* nir_address_format_32bit_index_offset uses uvec2(handle, offset=0). */
      nir_def *rep = (intr->def.num_components == 2)
                        ? nir_vec2(b, h, nir_imm_int(b, 0))
                        : h;
      nir_def_replace(&intr->def, rep);
      return true;
   }

   case nir_intrinsic_vulkan_resource_reindex: {
      nir_def *base = intr->src[0].ssa;
      nir_def *delta = intr->src[1].ssa;
      nir_def *base_h = (base->num_components >= 1) ? nir_channel(b, base, 0) : base;
      /* Check if base_h came directly from bindless_resource_ir3 */
      nir_def *new_h = NULL;
      nir_instr *parent = nir_def_instr(base_h);
      if (parent->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *bi = nir_instr_as_intrinsic(parent);
         if (bi->intrinsic == nir_intrinsic_bindless_resource_ir3) {
            uint32_t hw_set = nir_intrinsic_desc_set(bi);
            uint32_t stride_slots =
               advk_desc_stride_dwords(ctx->pdev, (VkDescriptorType)nir_intrinsic_desc_type(intr)) /
               ADVK_DESC_STRIDE_DWORDS;
            nir_def *step = (stride_slots == 1) ? delta : nir_imul_imm(b, delta, stride_slots);
            new_h = nir_bindless_resource_ir3(
               b, 32, nir_iadd(b, bi->src[0].ssa, step), .desc_set = hw_set);
         }
      }
      if (!new_h)
         new_h = nir_iadd(b, base_h, delta);
      nir_def *rep = (intr->def.num_components == 2)
                        ? nir_vec2(b, new_h, nir_channel(b, base, 1))
                        : new_h;
      nir_def_replace(&intr->def, rep);
      return true;
   }

   case nir_intrinsic_load_vulkan_descriptor: {
      nir_def *src = intr->src[0].ssa;
      nir_def *rep = src;
      if (intr->def.num_components != src->num_components) {
         if (intr->def.num_components == 2 && src->num_components == 1)
            rep = nir_vec2(b, src, nir_imm_int(b, 0));
         else if (intr->def.num_components == 1)
            rep = nir_channel(b, src, 0);
      }
      nir_def_replace(&intr->def, rep);
      return true;
   }

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples: {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      nir_def *arr = NULL;
      nir_variable *var = advk_deref_get_var_and_index(b, deref, &arr);
      uint32_t hw_set = 0, base_slot = 0, stride_slots = 1;
      VkDescriptorType dtype = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      bool can_spec = false;
      if (var && advk_resolve_binding(ctx, var->data.descriptor_set, var->data.binding,
                                      &hw_set, &base_slot, &stride_slots, &dtype,
                                      NULL, &can_spec)) {
         nir_def *h = advk_build_bindless_handle(b, hw_set, base_slot, stride_slots,
                                                 arr, 0, can_spec);
         nir_rewrite_image_intrinsic(intr, h, nir_image_intrinsic_type_bindless);
         return true;
      }
      return false;
   }

   case nir_intrinsic_load_input_attachment_coord:
   case nir_intrinsic_load_depth_input_attachment_coord:
   case nir_intrinsic_load_stencil_input_attachment_coord: {
      nir_def *fc = nir_f2i32(b, nir_load_frag_coord(b));
      nir_def *layer = ctx->is_multiview ? nir_load_view_index(b) : nir_imm_int(b, 0);
      nir_def *coord = nir_vec3(b, nir_channel(b, fc, 0),
                                   nir_channel(b, fc, 1),
                                   layer);
      nir_def_replace(&intr->def, coord);
      return true;
   }

   case nir_intrinsic_load_constant: {
      if (!ctx->has_consts_ubo)
         return false;
      nir_def *off = nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr));
      nir_def *val = nir_load_ubo(b, intr->def.num_components, intr->def.bit_size,
                                  nir_imm_int(b, ctx->consts_ubo_idx), off,
                                  .access = ACCESS_CAN_SPECULATE,
                                  .align_mul = nir_intrinsic_align_mul(intr),
                                  .align_offset = nir_intrinsic_align_offset(intr),
                                  .range_base = nir_intrinsic_base(intr),
                                  .range = nir_intrinsic_range(intr));
      nir_def_replace(&intr->def, val);
      return true;
   }

   case nir_intrinsic_shader_clock: {
      nir_def *addr = nir_imm_int64(b, ctx->pdev->uche_trap_base);
      nir_def *clk = nir_load_global(
         b, 2, 32, addr,
         .access = static_cast<enum gl_access_qualifier>(ACCESS_VOLATILE | ACCESS_COHERENT));
      nir_def *lo = nir_read_first_invocation(b, nir_channel(b, clk, 0));
      nir_def *hi = nir_read_first_invocation(b, nir_channel(b, clk, 1));
      nir_def *rep = (intr->def.bit_size == 64)
                        ? nir_pack_64_2x32_split(b, lo, hi)
                        : nir_vec2(b, lo, hi);
      nir_def_replace(&intr->def, rep);
      return true;
   }

   default:
      return false;
   }
}

/* Redirect 8-bit load_ssbo / store_ssbo to the dedicated +1 R8_UINT slot
 * expected by IR-Next on A7xx/A8xx when storage_8bit is enabled. */
static bool
advk_lower_ssbo_8bit_instr(nir_builder *b, nir_instr *instr, void *cb_data)
{
   (void)cb_data;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   int rsrc_src = -1;
   if (intr->intrinsic == nir_intrinsic_load_ssbo && intr->def.bit_size == 8)
      rsrc_src = 0;
   else if (intr->intrinsic == nir_intrinsic_store_ssbo && intr->src[0].ssa->bit_size == 8)
      rsrc_src = 1;
   else
      return false;

   nir_def *rsrc = intr->src[rsrc_src].ssa;
   nir_instr *parent = nir_def_instr(rsrc);
   if (parent->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *bi = nir_instr_as_intrinsic(parent);
   if (bi->intrinsic != nir_intrinsic_bindless_resource_ir3)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *idx8 = nir_iadd_imm(b, bi->src[0].ssa, 1);
   nir_def *h8 = nir_bindless_resource_ir3(b, 32, idx8,
                                           .desc_set = nir_intrinsic_desc_set(bi));
   nir_src_rewrite(&intr->src[rsrc_src], h8);
   return true;
}

static struct spirv_to_nir_options
advk_spirv_options(struct advk_physical_device *pdev,
                   const struct spirv_capabilities *caps)
{
   struct spirv_to_nir_options opts = {};
   opts.environment = NIR_SPIRV_VULKAN;
   opts.create_library = false;
   opts.amd_trinary_minmax = true;
   opts.capabilities = caps;
   opts.ubo_addr_format = nir_address_format_32bit_index_offset;
   opts.ssbo_addr_format = nir_address_format_32bit_index_offset;
   opts.phys_ssbo_addr_format = nir_address_format_64bit_global_32bit_offset;
   opts.push_const_addr_format = nir_address_format_32bit_offset;
   opts.shared_addr_format = nir_address_format_32bit_offset;
   opts.constant_addr_format = nir_address_format_32bit_offset;
   opts.min_ubo_alignment = 64;
   opts.min_ssbo_alignment = 4;
   return opts;
}

void
advk_trim_host_memory(void)
{
#if defined(__GLIBC__)
   malloc_trim(0);
#elif defined(__BIONIC__) && defined(M_PURGE)
   mallopt(M_PURGE, 0);
#endif
}

struct advk_shader_cache_entry {
   uint8_t key[BLAKE3_OUT_LEN];
   struct advk_shader *cs;
   struct advk_shader *vs;
   struct advk_shader *bs;
   struct advk_shader *fs;
};

static uint32_t
advk_blake3_key_hash(const void *key)
{
   uint32_t h;
   memcpy(&h, key, sizeof(h));
   return h;
}

static bool
advk_blake3_key_eq(const void *a, const void *b)
{
   return memcmp(a, b, BLAKE3_OUT_LEN) == 0;
}

void
advk_shader_cache_init(struct advk_device *dev)
{
   simple_mtx_init(&dev->shader_cache_mtx, mtx_plain);
   dev->shader_cache = _mesa_hash_table_create(NULL, advk_blake3_key_hash,
                                               advk_blake3_key_eq);
}

void
advk_shader_cache_finish(struct advk_device *dev)
{
   simple_mtx_lock(&dev->shader_cache_mtx);
   if (dev->shader_cache) {
      hash_table_foreach(dev->shader_cache, entry) {
         auto *e = static_cast<struct advk_shader_cache_entry *>(entry->data);
         if (e) {
            advk_shader_destroy(dev, e->cs);
            advk_shader_destroy(dev, e->vs);
            advk_shader_destroy(dev, e->bs);
            advk_shader_destroy(dev, e->fs);
            free(e);
         }
      }
      _mesa_hash_table_destroy(dev->shader_cache, NULL);
      dev->shader_cache = NULL;
   }
   simple_mtx_unlock(&dev->shader_cache_mtx);
   simple_mtx_destroy(&dev->shader_cache_mtx);
}

bool
advk_shader_cache_lookup(struct advk_device *dev,
                         const uint8_t key[BLAKE3_OUT_LEN],
                         struct advk_shader **out_cs,
                         struct advk_shader **out_vs,
                         struct advk_shader **out_bs,
                         struct advk_shader **out_fs)
{
   bool hit = false;
   simple_mtx_lock(&dev->shader_cache_mtx);
   if (dev->shader_cache) {
      struct hash_entry *he = _mesa_hash_table_search(dev->shader_cache, key);
      if (he && he->data) {
         auto *e = static_cast<struct advk_shader_cache_entry *>(he->data);
         if (out_cs) *out_cs = advk_shader_ref(e->cs);
         if (out_vs) *out_vs = advk_shader_ref(e->vs);
         if (out_bs) *out_bs = advk_shader_ref(e->bs);
         if (out_fs) *out_fs = advk_shader_ref(e->fs);
         hit = true;
      }
   }
   simple_mtx_unlock(&dev->shader_cache_mtx);
   return hit;
}

void
advk_shader_cache_insert(struct advk_device *dev,
                         const uint8_t key[BLAKE3_OUT_LEN],
                         struct advk_shader *cs,
                         struct advk_shader *vs,
                         struct advk_shader *bs,
                         struct advk_shader *fs)
{
   simple_mtx_lock(&dev->shader_cache_mtx);
   if (dev->shader_cache && !_mesa_hash_table_search(dev->shader_cache, key)) {
      auto *e = static_cast<struct advk_shader_cache_entry *>(
         calloc(1, sizeof(struct advk_shader_cache_entry)));
      if (e) {
         memcpy(e->key, key, BLAKE3_OUT_LEN);
         e->cs = advk_shader_ref(cs);
         e->vs = advk_shader_ref(vs);
         e->bs = advk_shader_ref(bs);
         e->fs = advk_shader_ref(fs);
         _mesa_hash_table_insert(dev->shader_cache, e->key, e);
      }
   }
   simple_mtx_unlock(&dev->shader_cache_mtx);
}

bool
advk_serialize_nir_blob(const struct nir_shader *nir,
                        void **out_data,
                        size_t *out_size,
                        uint8_t out_hash[BLAKE3_OUT_LEN])
{
   struct blob b;
   blob_init(&b);
   nir_serialize(&b, nir, false);
   if (b.out_of_memory) {
      blob_finish(&b);
      return false;
   }
   void *data = NULL;
   size_t size = 0;
   blob_finish_get_buffer(&b, &data, &size);
   if (!data || size == 0) {
      free(data);
      return false;
   }
   struct mesa_blake3 hctx;
   _mesa_blake3_init(&hctx);
   _mesa_blake3_update(&hctx, data, size);
   _mesa_blake3_final(&hctx, out_hash);
   *out_data = data;
   *out_size = size;
   return true;
}

struct nir_shader *
advk_deserialize_nir_blob(struct advk_device *dev,
                          void *mem_ctx,
                          const void *data,
                          size_t size)
{
   if (!data || size == 0)
      return NULL;
   struct blob_reader br;
   blob_reader_init(&br, data, size);
   return nir_deserialize(mem_ctx, &dev->pdev->compiler.nir_options, &br);
}

void
advk_shader_destroy(struct advk_device *dev, struct advk_shader *shader)
{
   if (!shader)
      return;
   if (p_atomic_dec_return(&shader->refcnt) > 0)
      return;
   if (shader->bo)
      advk_bo_unref(dev, shader->bo);
   if (shader->variant)
      ralloc_free(shader->variant);
   vk_free(&dev->vk.alloc, shader);
}

static unsigned
advk_type_size_vec4(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return (unsigned)glsl_count_attribute_slots(type, false);
}

static bool
advk_should_vectorize_mem(unsigned align_mul,
                          unsigned align_offset,
                          unsigned bit_size,
                          unsigned num_components,
                          int64_t hole_size,
                          nir_intrinsic_instr *low,
                          nir_intrinsic_instr *high,
                          void *data)
{
   (void)data;
   /* Combine only directly adjacent accesses up to 128-bit (vec4x32). */
   if (hole_size != 0)
      return false;

   /* Never vectorize 8-bit accesses (8-bit SSBOs use a dedicated R8_UINT +1 slot). */
   if (bit_size != 16 && bit_size != 32)
      return false;
   if (low->intrinsic == nir_intrinsic_load_ssbo ||
       low->intrinsic == nir_intrinsic_store_ssbo) {
      unsigned low_bs = (low->intrinsic == nir_intrinsic_store_ssbo)
                           ? low->src[0].ssa->bit_size : low->def.bit_size;
      unsigned high_bs = (high->intrinsic == nir_intrinsic_store_ssbo)
                            ? high->src[0].ssa->bit_size : high->def.bit_size;
      if (low_bs == 8 || high_bs == 8)
         return false;
   }

   if (num_components > 4 || bit_size * num_components > 128)
      return false;

   unsigned align = nir_combined_align(align_mul, align_offset);
   if (align < bit_size / 8)
      return false;

   /* UBO loads (LDC) and push constants require 32-bit 4-byte alignment. */
   if ((low->intrinsic == nir_intrinsic_load_ubo ||
        low->intrinsic == nir_intrinsic_load_push_constant) &&
       (bit_size != 32 || align < 4))
      return false;

   return true;
}

static void
advk_run_nir_opt_loop(nir_shader *nir, bool opt_imul = false)
{
   bool loop_progress;
   unsigned loop_iter = 0;
   static const nir_opt_peephole_select_options peep_opts = {
      .limit = 16,
      .indirect_load_ok = true,
      .expensive_alu_ok = true,
      .discard_ok = false,
   };
   const nir_opt_uub_options uub_opts = {
      .opt_imul = opt_imul,
   };
   static const nir_opt_offsets_options offset_opts = {
      .uniform_max = (1u << 9) - 1u,
      .shared_max = (1u << 12) - 1u,
      .global_max = 255u,
   };
   do {
      loop_progress = false;
      NIR_PASS(loop_progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(loop_progress, nir, nir_opt_copy_prop);
      NIR_PASS(loop_progress, nir, nir_opt_deref);
      NIR_PASS(loop_progress, nir, nir_opt_dce);
      NIR_PASS(loop_progress, nir, nir_opt_cse);
      NIR_PASS(loop_progress, nir, nir_opt_find_array_copies);
      NIR_PASS(loop_progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(loop_progress, nir, nir_opt_dead_write_vars);
      NIR_PASS(loop_progress, nir, nir_split_struct_vars, nir_var_function_temp);
      NIR_PASS(loop_progress, nir, nir_shrink_vec_array_vars, nir_var_function_temp);
      NIR_PASS(loop_progress, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(loop_progress, nir, nir_opt_intrinsics);
      if (nir->info.stage == MESA_SHADER_COMPUTE ||
          nir->info.stage == MESA_SHADER_FRAGMENT) {
         NIR_PASS(loop_progress, nir, nir_opt_phi_precision);
      }
      NIR_PASS(loop_progress, nir, nir_opt_fp_math_ctrl);
      NIR_PASS(loop_progress, nir, nir_opt_algebraic);
      NIR_PASS(loop_progress, nir, nir_opt_constant_folding);
      NIR_PASS(loop_progress, nir, nir_opt_uub, &uub_opts);
      NIR_PASS(loop_progress, nir, nir_opt_offsets, &offset_opts);
      NIR_PASS(loop_progress, nir, nir_opt_dead_cf);
      bool loop_opt = false;
      NIR_PASS(loop_opt, nir, nir_opt_loop);
      if (loop_opt) {
         loop_progress = true;
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
      }
      NIR_PASS(loop_progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(loop_progress, nir, nir_opt_loop_unroll);
      NIR_PASS(loop_progress, nir, nir_opt_phi_to_bool);
      NIR_PASS(loop_progress, nir, nir_opt_remove_phis);
      NIR_PASS(loop_progress, nir, nir_opt_undef);
      loop_iter++;
   } while (loop_progress && loop_iter < 16);
   nir_sweep(nir);
}

VkResult
advk_parse_stage_to_nir(struct advk_device *dev,
                        VkPipelineCreateFlags2KHR pipeline_flags,
                        const VkPipelineShaderStageCreateInfo *stage_info,
                        void *mem_ctx,
                        nir_shader **out_nir)
{
   struct advk_physical_device *pdev = dev->pdev;
   struct spirv_capabilities spirv_caps =
      vk_physical_device_get_spirv_capabilities(&pdev->vk);
   struct spirv_to_nir_options spirv_opts = advk_spirv_options(pdev, &spirv_caps);
   nir_shader *nir = NULL;
   VkResult res = vk_pipeline_shader_stage_to_nir(
      &dev->vk, pipeline_flags, stage_info, &spirv_opts,
      &pdev->compiler.nir_options, mem_ctx, &nir);
   if (res != VK_SUCCESS)
      return res;

   /* Configure subgroup width (A7xx/A8xx wave64 / wave128). */
   uint32_t base_sg = pdev->info->threadsize_base;
   uint32_t max_sg = pdev->info->props.supports_double_threadsize ? (base_sg * 2) : base_sg;
   vk_set_subgroup_size(nir, base_sg, base_sg, max_sg, 0x00010600,
                        stage_info->pNext, true, false);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const nir_input_attachment_options ia_opts = {
         .use_ia_coord_intrin = true,
         .use_view_id_for_layer = false,
      };
      NIR_PASS(_, nir, nir_lower_input_attachments, &ia_opts);
   }

   if (nir->info.stage == MESA_SHADER_VERTEX ||
       nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
               nir_shader_get_entrypoint(nir),
               static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out));
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out |
                                              nir_var_function_temp),
               NULL);
   }
   nir_sweep(nir);

   *out_nir = nir;
   return VK_SUCCESS;
}

/* =========================================================================
 * Cooperative Matrix Lowering (VK_KHR_cooperative_matrix, Adreno Wave64)
 *
 * Canonical Wave64 layout for any matrix (R, C) with R, C multiples of 8:
 *   lane = gl_SubgroupInvocationID (0..63), r0 = lane >> 3, c0 = lane & 7
 *   length = (R * C) / 64  (1 for 8x8, 4 for 16x16)
 *   element idx = bi * (C/8) + bj holds matrix(bi * 8 + r0, bj * 8 + c0).
 * Identical layout across UseA / UseB / UseAccumulator => zero layout
 * shuffles on convert/bitcast/elementwise ops!
 * ========================================================================= */

#define ADVK_CMAT_SG_SIZE 64u

static inline unsigned
advk_cmat_length(struct glsl_cmat_description desc)
{
   return MAX2(1u, (desc.rows * desc.cols) / ADVK_CMAT_SG_SIZE);
}

static inline struct glsl_cmat_description
advk_cmat_src_desc(nir_src src)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   return *glsl_get_cmat_description(deref->type);
}

static inline enum glsl_base_type
advk_cmat_base_type(struct glsl_cmat_description desc)
{
   return static_cast<enum glsl_base_type>(desc.element_type);
}

static inline nir_def *
advk_cmat_load_src(nir_builder *b, nir_src src)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(deref->type);
   return nir_build_load_deref(b, advk_cmat_length(desc),
                               glsl_base_type_bit_size(advk_cmat_base_type(desc)),
                               &deref->def, (enum gl_access_qualifier)0);
}

static inline void
advk_cmat_store_src(nir_builder *b, nir_src dst_src, nir_def *val)
{
   nir_deref_instr *deref = nir_src_as_deref(dst_src);
   nir_store_deref(b, deref, val, nir_component_mask(val->num_components));
}

static inline enum glsl_base_type
advk_cmat_storage_base_type(enum glsl_base_type bt)
{
   switch (bt) {
   case GLSL_TYPE_BFLOAT16:
      return GLSL_TYPE_UINT16;
   case GLSL_TYPE_FLOAT_E4M3FN:
   case GLSL_TYPE_FLOAT_E5M2:
      return GLSL_TYPE_UINT8;
   default:
      return bt;
   }
}

static const struct glsl_type *
advk_cmat_remap_type(struct hash_table *mapping, const struct glsl_type *orig)
{
   struct hash_entry *entry = _mesa_hash_table_search(mapping, orig);
   if (entry)
      return static_cast<const struct glsl_type *>(entry->data);

   const struct glsl_type *new_type = orig;
   if (glsl_type_is_cmat(orig)) {
      struct glsl_cmat_description desc = *glsl_get_cmat_description(orig);
      new_type = glsl_vector_type(
         advk_cmat_storage_base_type(advk_cmat_base_type(desc)),
         advk_cmat_length(desc));
   } else if (glsl_type_is_array(orig)) {
      const struct glsl_type *elem = glsl_get_array_element(orig);
      const struct glsl_type *new_elem = advk_cmat_remap_type(mapping, elem);
      if (elem != new_elem) {
         new_type = glsl_array_type(new_elem, glsl_get_length(orig),
                                    glsl_get_explicit_stride(orig));
      }
   } else if (glsl_type_is_struct(orig)) {
      unsigned i;
      for (i = 0; i < orig->length; i++) {
         const struct glsl_type *ft = glsl_get_struct_field(orig, i);
         if (advk_cmat_remap_type(mapping, ft) != ft)
            break;
      }
      if (i < orig->length) {
         struct glsl_struct_field *fields = static_cast<struct glsl_struct_field *>(
            malloc(sizeof(*fields) * orig->length));
         memcpy(fields, orig->fields.structure, sizeof(*fields) * i);
         for (; i < orig->length; i++) {
            fields[i] = *glsl_get_struct_field_data(orig, i);
            fields[i].type = advk_cmat_remap_type(mapping, fields[i].type);
         }
         new_type = glsl_struct_type(fields, orig->length,
                                     glsl_get_type_name(orig),
                                     glsl_struct_type_is_packed(orig));
         free(fields);
      }
   }
   _mesa_hash_table_insert(mapping, orig, const_cast<struct glsl_type *>(new_type));
   return new_type;
}

static nir_deref_instr *
advk_cmat_elem_deref(nir_builder *b,
                     nir_intrinsic_instr *intr,
                     struct glsl_cmat_description desc,
                     nir_def *row,
                     nir_def *col)
{
   unsigned deref_src = (intr->intrinsic == nir_intrinsic_cmat_store) ? 0u : 1u;
   nir_deref_instr *deref = nir_def_as_deref(intr->src[deref_src].ssa);
   enum glsl_matrix_layout layout = nir_intrinsic_matrix_layout(intr);
   nir_def *stride = intr->src[2].ssa;
   unsigned elem_bytes = glsl_base_type_bit_size(advk_cmat_base_type(desc)) / 8u;

   nir_def *major = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR) ? col : row;
   nir_def *minor = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR) ? row : col;

   nir_def *major_off = nir_imul(b, nir_u2uN(b, major, stride->bit_size), stride);
   major_off = nir_u2uN(b, major_off, deref->def.bit_size);
   minor = nir_u2uN(b, minor, deref->def.bit_size);

   unsigned ptr_stride_B =
      glsl_type_is_vector_or_scalar(deref->type)
         ? (glsl_get_vector_elements(deref->type) * glsl_get_bit_size(deref->type) / 8u)
         : glsl_get_explicit_size(deref->type, false);
   if (ptr_stride_B == 0)
      ptr_stride_B = elem_bytes;

   unsigned align_mul = 0, align_offset = 0;
   nir_get_explicit_deref_align(deref, false, &align_mul, &align_offset);
   unsigned combined = align_mul ? nir_combined_align(align_mul, align_offset) : 0;
   unsigned align_elems = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR) ? desc.rows : desc.cols;
   unsigned implicit_align = MIN2(16u, align_elems * elem_bytes);
   if (implicit_align > combined) {
      align_mul = implicit_align;
      align_offset = 0;
   }

   deref = nir_build_deref_cast_with_alignment(
      b, &deref->def, deref->modes, deref->type, ptr_stride_B, align_mul, align_offset);
   deref = nir_build_deref_ptr_as_array(b, deref, major_off);
   deref = nir_build_deref_cast(
      b, &deref->def, deref->modes,
      glsl_scalar_type(advk_cmat_storage_base_type(advk_cmat_base_type(desc))), elem_bytes);
   return nir_build_deref_ptr_as_array(b, deref, minor);
}

static nir_def *
advk_cmat_conv_val(nir_builder *b,
                   nir_def *val,
                   enum glsl_base_type src_bt,
                   enum glsl_base_type dst_bt,
                   bool saturate)
{
   if (src_bt == dst_bt)
      return val;

   if (src_bt == GLSL_TYPE_BFLOAT16) {
      val = nir_bf2f(b, val);
      src_bt = GLSL_TYPE_FLOAT;
   } else if (src_bt == GLSL_TYPE_FLOAT_E4M3FN) {
      val = nir_e4m3fn2f(b, val);
      src_bt = GLSL_TYPE_FLOAT;
   } else if (src_bt == GLSL_TYPE_FLOAT_E5M2) {
      val = nir_e5m22f(b, val);
      src_bt = GLSL_TYPE_FLOAT;
   }

   if (src_bt == dst_bt)
      return val;

   if (dst_bt == GLSL_TYPE_BFLOAT16) {
      if (src_bt != GLSL_TYPE_FLOAT)
         val = advk_cmat_conv_val(b, val, src_bt, GLSL_TYPE_FLOAT, false);
      return nir_f2bf(b, val);
   } else if (dst_bt == GLSL_TYPE_FLOAT_E4M3FN) {
      if (src_bt != GLSL_TYPE_FLOAT)
         val = advk_cmat_conv_val(b, val, src_bt, GLSL_TYPE_FLOAT, false);
      return saturate ? nir_f2e4m3fn_sat(b, val) : nir_f2e4m3fn(b, val);
   } else if (dst_bt == GLSL_TYPE_FLOAT_E5M2) {
      if (src_bt != GLSL_TYPE_FLOAT)
         val = advk_cmat_conv_val(b, val, src_bt, GLSL_TYPE_FLOAT, false);
      return saturate ? nir_f2e5m2_sat(b, val) : nir_f2e5m2(b, val);
   }

   nir_alu_type st = nir_get_nir_type_for_glsl_base_type(src_bt);
   nir_alu_type dt = nir_get_nir_type_for_glsl_base_type(dst_bt);
   unsigned sb = glsl_base_type_bit_size(src_bt);
   unsigned db = glsl_base_type_bit_size(dst_bt);

   if (saturate && nir_alu_type_get_base_type(dt) != nir_type_float &&
       nir_alu_type_get_base_type(st) != nir_type_float && sb > db) {
      bool dst_signed = (nir_alu_type_get_base_type(dt) == nir_type_int);
      bool src_signed = (nir_alu_type_get_base_type(st) == nir_type_int);
      int64_t lo = dst_signed ? -(INT64_C(1) << (db - 1)) : 0;
      uint64_t hi = dst_signed ? ((UINT64_C(1) << (db - 1)) - 1) : ((UINT64_C(1) << db) - 1);
      if (src_signed) {
         val = nir_imax(b, val, nir_imm_intN_t(b, lo, sb));
         val = nir_imin(b, val, nir_imm_intN_t(b, (int64_t)hi, sb));
      } else {
         val = nir_umin(b, val, nir_imm_intN_t(b, (int64_t)hi, sb));
      }
   }

   nir_op op = nir_type_conversion_op(st, dt, nir_rounding_mode_undef);
   return nir_build_alu1(b, op, val);
}

static nir_def *
advk_cmat_sat_add(nir_builder *b, nir_def *a, nir_def *bval, bool is_signed)
{
   unsigned bits = a->bit_size;
   nir_def *sum = nir_iadd(b, a, bval);
   if (is_signed) {
      nir_def *zero = nir_imm_intN_t(b, 0, bits);
      nir_def *a_neg = nir_ilt(b, a, zero);
      nir_def *b_neg = nir_ilt(b, bval, zero);
      nir_def *s_neg = nir_ilt(b, sum, zero);
      nir_def *pos_ovf = nir_iand(b, nir_iand(b, nir_inot(b, a_neg), nir_inot(b, b_neg)), s_neg);
      nir_def *neg_ovf = nir_iand(b, nir_iand(b, a_neg, b_neg), nir_inot(b, s_neg));
      int64_t imax = (INT64_C(1) << (bits - 1)) - 1;
      int64_t imin = -(INT64_C(1) << (bits - 1));
      nir_def *r = nir_bcsel(b, neg_ovf, nir_imm_intN_t(b, imin, bits), sum);
      return nir_bcsel(b, pos_ovf, nir_imm_intN_t(b, imax, bits), r);
   } else {
      uint64_t umax = (bits == 32) ? UINT32_MAX : ((UINT64_C(1) << bits) - 1);
      return nir_bcsel(b, nir_ult(b, sum, a), nir_imm_intN_t(b, (int64_t)umax, bits), sum);
   }
}

static nir_def *
advk_cmat_shuffle(nir_builder *b, nir_def *val, nir_def *lane)
{
   if (val->bit_size == 8)
      return nir_u2u8(b, nir_shuffle(b, nir_u2u16(b, val), lane));
   return nir_shuffle(b, val, lane);
}

static nir_def *
advk_cmat_shuffle_xor(nir_builder *b, nir_def *val, uint32_t mask)
{
   if (val->bit_size == 8)
      return nir_u2u8(b, nir_shuffle_xor(b, nir_u2u16(b, val), nir_imm_int(b, mask)));
   return nir_shuffle_xor(b, val, nir_imm_int(b, mask));
}

static nir_def *
advk_cmat_call_combine(nir_builder *b, nir_function *fn, nir_deref_instr *tmp_deref,
                       nir_def *a, nir_def *bval)
{
   nir_call_instr *nc = nir_call_instr_create(b->shader, fn);
   nc->params[0] = nir_src_for_ssa(&tmp_deref->def);
   nc->params[1] = nir_src_for_ssa(a);
   nc->params[2] = nir_src_for_ssa(bval);
   nir_builder_instr_insert(b, &nc->instr);
   return nir_build_load_deref(b, 1, a->bit_size, &tmp_deref->def, (enum gl_access_qualifier)0);
}

static bool
advk_cmat_lower_call(nir_builder *b, nir_cmat_call_instr *call, bool *emitted_calls)
{
   b->cursor = nir_before_instr(&call->instr);
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *r0 = nir_ushr_imm(b, lane, 3);
   nir_def *c0 = nir_iand_imm(b, lane, 7);

   switch (call->op) {
   case nir_cmat_call_op_per_element_op: {
      nir_deref_instr *dst_deref = nir_src_as_deref(call->params[0]);
      struct glsl_cmat_description desc = *glsl_get_cmat_description(dst_deref->type);
      unsigned rb = desc.rows / 8u;
      unsigned cb = desc.cols / 8u;
      unsigned len = rb * cb;
      nir_def *src = advk_cmat_load_src(b, call->params[3]);
      nir_function *fn = call->callee;

      nir_variable *elem_tmp = nir_local_variable_create(
         b->impl, glsl_get_bare_type(fn->params[0].type), "cmat_pe_tmp");
      nir_deref_instr *elem_deref = nir_build_deref_var(b, elem_tmp);
      unsigned dst_bits = glsl_base_type_bit_size(advk_cmat_base_type(desc));

      nir_def *extra_cmats[16] = {};
      for (unsigned p = 4; p < call->num_params && p < ARRAY_SIZE(extra_cmats); p++) {
         nir_deref_instr *pd = nir_src_as_deref(call->params[p]);
         if (pd && glsl_type_is_cmat(pd->type))
            extra_cmats[p] = advk_cmat_load_src(b, call->params[p]);
      }

      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned bi = 0; bi < rb; bi++) {
         nir_def *row = nir_iadd(b, call->params[1].ssa,
                                 bi ? nir_iadd_imm(b, r0, bi * 8u) : r0);
         for (unsigned bj = 0; bj < cb; bj++) {
            unsigned idx = bi * cb + bj;
            nir_def *col = nir_iadd(b, call->params[2].ssa,
                                    bj ? nir_iadd_imm(b, c0, bj * 8u) : c0);
            nir_call_instr *nc = nir_call_instr_create(b->shader, fn);
            nc->params[0] = nir_src_for_ssa(&elem_deref->def);
            nc->params[1] = nir_src_for_ssa(row);
            nc->params[2] = nir_src_for_ssa(col);
            nc->params[3] = nir_src_for_ssa(nir_channel(b, src, idx));
            for (unsigned p = 4; p < call->num_params; p++) {
               nir_def *arg = (p < ARRAY_SIZE(extra_cmats) && extra_cmats[p])
                                 ? nir_channel(b, extra_cmats[p], idx)
                                 : call->params[p].ssa;
               nc->params[p] = nir_src_for_ssa(arg);
            }
            nir_builder_instr_insert(b, &nc->instr);
            comps[idx] = nir_build_load_deref(b, 1, dst_bits, &elem_deref->def,
                                              (enum gl_access_qualifier)0);
         }
      }
      nir_def *res = (len == 1) ? comps[0] : nir_vec(b, comps, len);
      advk_cmat_store_src(b, call->params[0], res);
      nir_instr_remove(&call->instr);
      *emitted_calls = true;
      return true;
   }
   case nir_cmat_call_op_reduce: {
      nir_deref_instr *dst_deref = nir_src_as_deref(call->params[0]);
      nir_deref_instr *src_deref = nir_src_as_deref(call->params[1]);
      struct glsl_cmat_description d_desc = *glsl_get_cmat_description(dst_deref->type);
      struct glsl_cmat_description s_desc = *glsl_get_cmat_description(src_deref->type);
      nir_cmat_reduce flags = nir_cmat_call_reduce_flags(call);
      nir_function *fn = call->callee;
      nir_def *src = advk_cmat_load_src(b, call->params[1]);

      nir_variable *tmp_var = nir_local_variable_create(
         b->impl, glsl_get_bare_type(fn->params[0].type), "cmat_red_tmp");
      nir_deref_instr *tmp_deref = nir_build_deref_var(b, tmp_var);

      unsigned s_rb = s_desc.rows / 8u;
      unsigned s_cb = s_desc.cols / 8u;
      unsigned s_len = s_rb * s_cb;

      if (flags & NIR_CMAT_REDUCE_2X2) {
         nir_def *q[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < s_len; i++) {
            nir_def *v = nir_channel(b, src, i);
            nir_def *h = advk_cmat_call_combine(b, fn, tmp_deref, v,
                                                advk_cmat_shuffle_xor(b, v, 1));
            q[i] = advk_cmat_call_combine(b, fn, tmp_deref, h,
                                          advk_cmat_shuffle_xor(b, h, 8));
         }
         unsigned d_rb = d_desc.rows / 8u;
         unsigned d_cb = d_desc.cols / 8u;
         unsigned d_len = d_rb * d_cb;
         nir_def *src_lane = nir_ior(b,
                                     nir_ishl_imm(b, nir_iand_imm(b, r0, 3), 4),
                                     nir_ishl_imm(b, nir_iand_imm(b, c0, 3), 1));
         nir_def *r_hi = nir_uge_imm(b, r0, 4);
         nir_def *c_hi = nir_uge_imm(b, c0, 4);
         nir_def *out[NIR_MAX_VEC_COMPONENTS];
         for (unsigned di = 0; di < d_rb; di++) {
            for (unsigned dj = 0; dj < d_cb; dj++) {
               nir_def *q00 = advk_cmat_shuffle(b, q[(2 * di) * s_cb + (2 * dj)], src_lane);
               nir_def *q01 = advk_cmat_shuffle(b, q[(2 * di) * s_cb + (2 * dj + 1)], src_lane);
               nir_def *q10 = advk_cmat_shuffle(b, q[(2 * di + 1) * s_cb + (2 * dj)], src_lane);
               nir_def *q11 = advk_cmat_shuffle(b, q[(2 * di + 1) * s_cb + (2 * dj + 1)], src_lane);
               nir_def *top = nir_bcsel(b, c_hi, q01, q00);
               nir_def *bot = nir_bcsel(b, c_hi, q11, q10);
               out[di * d_cb + dj] = nir_bcsel(b, r_hi, bot, top);
            }
         }
         nir_def *res = (d_len == 1) ? out[0] : nir_vec(b, out, d_len);
         advk_cmat_store_src(b, call->params[0], res);
         nir_instr_remove(&call->instr);
         *emitted_calls = true;
         return true;
      }

      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < s_len; i++)
         comps[i] = nir_channel(b, src, i);

      if (flags & NIR_CMAT_REDUCE_COLUMN) {
         for (unsigned bj = 0; bj < s_cb; bj++) {
            nir_def *acc = comps[bj];
            for (unsigned bi = 1; bi < s_rb; bi++)
               acc = advk_cmat_call_combine(b, fn, tmp_deref, acc, comps[bi * s_cb + bj]);
            for (uint32_t stride = 8; stride <= 32; stride <<= 1)
               acc = advk_cmat_call_combine(b, fn, tmp_deref, acc,
                                            advk_cmat_shuffle_xor(b, acc, stride));
            for (unsigned bi = 0; bi < s_rb; bi++)
               comps[bi * s_cb + bj] = acc;
         }
      }

      if (flags & NIR_CMAT_REDUCE_ROW) {
         for (unsigned bi = 0; bi < s_rb; bi++) {
            nir_def *acc = comps[bi * s_cb];
            for (unsigned bj = 1; bj < s_cb; bj++)
               acc = advk_cmat_call_combine(b, fn, tmp_deref, acc, comps[bi * s_cb + bj]);
            for (uint32_t stride = 1; stride <= 4; stride <<= 1)
               acc = advk_cmat_call_combine(b, fn, tmp_deref, acc,
                                            advk_cmat_shuffle_xor(b, acc, stride));
            for (unsigned bj = 0; bj < s_cb; bj++)
               comps[bi * s_cb + bj] = acc;
         }
      }

      nir_def *res = (s_len == 1) ? comps[0] : nir_vec(b, comps, s_len);
      advk_cmat_store_src(b, call->params[0], res);
      nir_instr_remove(&call->instr);
      *emitted_calls = true;
      return true;
   }
   default:
      return false;
   }
}

static bool
advk_cmat_lower_instr(nir_builder *b, nir_instr *instr, struct hash_table *type_map,
                      bool *emitted_calls)
{
   if (instr->type == nir_instr_type_cmat_call)
      return advk_cmat_lower_call(b, nir_instr_as_cmat_call(instr), emitted_calls);

   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      const struct glsl_type *nt = advk_cmat_remap_type(type_map, deref->type);
      if (nt != deref->type) {
         deref->type = nt;
         return true;
      }
      return false;
   }
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_length: {
      unsigned len = advk_cmat_length(nir_intrinsic_cmat_desc(intr));
      nir_def_replace(&intr->def, nir_imm_int(b, len));
      return true;
   }
   case nir_intrinsic_cmat_get_coordinate: {
      struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
      unsigned cb = MAX2(1u, desc.cols / 8u);
      nir_def *idx = intr->src[0].ssa;
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *r0 = nir_ushr_imm(b, lane, 3);
      nir_def *c0 = nir_iand_imm(b, lane, 7);
      nir_def *row = nir_iadd(b, nir_imul_imm(b, nir_udiv_imm(b, idx, cb), 8), r0);
      nir_def *col = nir_iadd(b, nir_imul_imm(b, nir_umod_imm(b, idx, cb), 8), c0);
      nir_def_replace(&intr->def, nir_vec2(b, row, col));
      return true;
   }
   case nir_intrinsic_cmat_construct: {
      unsigned len = advk_cmat_length(advk_cmat_src_desc(intr->src[0]));
      nir_def *r = nir_replicate(b, intr->src[1].ssa, len);
      advk_cmat_store_src(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_copy: {
      nir_build_copy_deref(b, intr->src[0].ssa, intr->src[1].ssa);
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_bitcast: {
      nir_def *mat = advk_cmat_load_src(b, intr->src[1]);
      advk_cmat_store_src(b, intr->src[0], mat);
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_extract: {
      nir_def *mat = advk_cmat_load_src(b, intr->src[0]);
      nir_def *elem = (mat->num_components == 1)
                         ? mat
                         : nir_vector_extract(b, mat, intr->src[1].ssa);
      nir_def_replace(&intr->def, elem);
      return true;
   }
   case nir_intrinsic_cmat_insert: {
      nir_def *elem = intr->src[1].ssa;
      nir_def *mat = advk_cmat_load_src(b, intr->src[2]);
      nir_def *r = (mat->num_components == 1)
                      ? elem
                      : nir_vector_insert(b, mat, elem, intr->src[3].ssa);
      advk_cmat_store_src(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_unary_op: {
      nir_def *src = advk_cmat_load_src(b, intr->src[1]);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      nir_def *ret = nir_build_alu1(b, nir_intrinsic_alu_op(intr), src);
      advk_cmat_store_src(b, intr->src[0], ret);
      b->fp_math_ctrl = nir_fp_fast_math;
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_binary_op: {
      nir_def *sa = advk_cmat_load_src(b, intr->src[1]);
      nir_def *sb = advk_cmat_load_src(b, intr->src[2]);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      nir_def *ret = nir_build_alu2(b, nir_intrinsic_alu_op(intr), sa, sb);
      advk_cmat_store_src(b, intr->src[0], ret);
      b->fp_math_ctrl = nir_fp_fast_math;
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_scalar_op: {
      nir_def *sa = advk_cmat_load_src(b, intr->src[1]);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      nir_def *ret = nir_build_alu2(b, nir_intrinsic_alu_op(intr), sa, intr->src[2].ssa);
      advk_cmat_store_src(b, intr->src[0], ret);
      b->fp_math_ctrl = nir_fp_fast_math;
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_convert: {
      struct glsl_cmat_description d_desc = advk_cmat_src_desc(intr->src[0]);
      struct glsl_cmat_description s_desc = advk_cmat_src_desc(intr->src[1]);
      nir_cmat_signed smask = nir_intrinsic_cmat_signed_mask(intr);
      bool sat = nir_intrinsic_saturate(intr);
      enum glsl_base_type sbt = glsl_apply_signedness_to_base_type(
         advk_cmat_base_type(s_desc), smask & NIR_CMAT_A_SIGNED);
      enum glsl_base_type dbt = glsl_apply_signedness_to_base_type(
         advk_cmat_base_type(d_desc), smask & NIR_CMAT_RESULT_SIGNED);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      nir_def *src = advk_cmat_load_src(b, intr->src[1]);
      nir_def *ret = advk_cmat_conv_val(b, src, sbt, dbt, sat);
      advk_cmat_store_src(b, intr->src[0], ret);
      b->fp_math_ctrl = nir_fp_fast_math;
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_load: {
      struct glsl_cmat_description desc = advk_cmat_src_desc(intr->src[0]);
      unsigned rb = desc.rows / 8u;
      unsigned cb = desc.cols / 8u;
      unsigned len = rb * cb;
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *r0 = nir_ushr_imm(b, lane, 3);
      nir_def *c0 = nir_iand_imm(b, lane, 7);
      nir_def *elems[NIR_MAX_VEC_COMPONENTS];
      for (unsigned bi = 0; bi < rb; bi++) {
         nir_def *row = bi ? nir_iadd_imm(b, r0, bi * 8u) : r0;
         for (unsigned bj = 0; bj < cb; bj++) {
            nir_def *col = bj ? nir_iadd_imm(b, c0, bj * 8u) : c0;
            nir_deref_instr *ed = advk_cmat_elem_deref(b, intr, desc, row, col);
            elems[bi * cb + bj] = nir_load_deref_with_access(b, ed, nir_intrinsic_access(intr));
         }
      }
      nir_def *mat = (len == 1) ? elems[0] : nir_vec(b, elems, len);
      advk_cmat_store_src(b, intr->src[0], mat);
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_store: {
      struct glsl_cmat_description desc = advk_cmat_src_desc(intr->src[1]);
      unsigned rb = desc.rows / 8u;
      unsigned cb = desc.cols / 8u;
      nir_def *mat = advk_cmat_load_src(b, intr->src[1]);
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *r0 = nir_ushr_imm(b, lane, 3);
      nir_def *c0 = nir_iand_imm(b, lane, 7);
      for (unsigned bi = 0; bi < rb; bi++) {
         nir_def *row = bi ? nir_iadd_imm(b, r0, bi * 8u) : r0;
         for (unsigned bj = 0; bj < cb; bj++) {
            nir_def *col = bj ? nir_iadd_imm(b, c0, bj * 8u) : c0;
            nir_deref_instr *ed = advk_cmat_elem_deref(b, intr, desc, row, col);
            nir_def *val = nir_channel(b, mat, bi * cb + bj);
            nir_store_deref_with_access(b, ed, val, 1, nir_intrinsic_access(intr));
         }
      }
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_transpose: {
      struct glsl_cmat_description d_desc = advk_cmat_src_desc(intr->src[0]);
      struct glsl_cmat_description s_desc = advk_cmat_src_desc(intr->src[1]);
      unsigned s_rb = s_desc.rows / 8u;
      unsigned s_cb = s_desc.cols / 8u;
      unsigned len = s_rb * s_cb;
      nir_def *src = advk_cmat_load_src(b, intr->src[1]);
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *r0 = nir_ushr_imm(b, lane, 3);
      nir_def *c0 = nir_iand_imm(b, lane, 7);
      nir_def *t_lane = nir_ior(b, nir_ishl_imm(b, c0, 3), r0);
      nir_def *out[NIR_MAX_VEC_COMPONENTS];
      for (unsigned bi = 0; bi < s_rb; bi++) {
         for (unsigned bj = 0; bj < s_cb; bj++) {
            nir_def *e = nir_channel(b, src, bi * s_cb + bj);
            if (e->bit_size == 8) {
               e = nir_u2u16(b, e);
               e = nir_shuffle(b, e, t_lane);
               e = nir_u2u8(b, e);
            } else {
               e = nir_shuffle(b, e, t_lane);
            }
            out[bj * s_rb + bi] = e;
         }
      }
      nir_def *res = (len == 1) ? out[0] : nir_vec(b, out, len);
      if (d_desc.element_type != s_desc.element_type) {
         nir_cmat_signed smask = nir_intrinsic_cmat_signed_mask(intr);
         enum glsl_base_type sbt = glsl_apply_signedness_to_base_type(
            advk_cmat_base_type(s_desc), smask & NIR_CMAT_A_SIGNED);
         enum glsl_base_type dbt = glsl_apply_signedness_to_base_type(
            advk_cmat_base_type(d_desc), smask & NIR_CMAT_RESULT_SIGNED);
         res = advk_cmat_conv_val(b, res, sbt, dbt, nir_intrinsic_saturate(intr));
      }
      advk_cmat_store_src(b, intr->src[0], res);
      nir_instr_remove(instr);
      return true;
   }
   case nir_intrinsic_cmat_muladd: {
      struct glsl_cmat_description d_desc = advk_cmat_src_desc(intr->src[0]);
      struct glsl_cmat_description a_desc = advk_cmat_src_desc(intr->src[1]);
      struct glsl_cmat_description b_desc = advk_cmat_src_desc(intr->src[2]);
      struct glsl_cmat_description c_desc = advk_cmat_src_desc(intr->src[3]);
      nir_cmat_signed smask = nir_intrinsic_cmat_signed_mask(intr);
      bool sat = nir_intrinsic_saturate(intr);

      enum glsl_base_type abt = glsl_apply_signedness_to_base_type(
         advk_cmat_base_type(a_desc), smask & NIR_CMAT_A_SIGNED);
      enum glsl_base_type bbt = glsl_apply_signedness_to_base_type(
         advk_cmat_base_type(b_desc), smask & NIR_CMAT_B_SIGNED);
      enum glsl_base_type cbt = glsl_apply_signedness_to_base_type(
         advk_cmat_base_type(c_desc), smask & NIR_CMAT_C_SIGNED);
      enum glsl_base_type dbt = glsl_apply_signedness_to_base_type(
         advk_cmat_base_type(d_desc), smask & NIR_CMAT_RESULT_SIGNED);
      bool is_special_fp = (dbt == GLSL_TYPE_BFLOAT16 ||
                            dbt == GLSL_TYPE_FLOAT_E4M3FN ||
                            dbt == GLSL_TYPE_FLOAT_E5M2);
      enum glsl_base_type acc_bt = is_special_fp ? GLSL_TYPE_FLOAT : dbt;
      bool is_float = is_special_fp || glsl_base_type_is_float(dbt);
      bool is_signed = (dbt == GLSL_TYPE_INT || dbt == GLSL_TYPE_INT16 || dbt == GLSL_TYPE_INT8);

      nir_def *mat_a = advk_cmat_load_src(b, intr->src[1]);
      nir_def *mat_b = advk_cmat_load_src(b, intr->src[2]);
      nir_def *mat_c = advk_cmat_load_src(b, intr->src[3]);

      /* Pre-convert A, B, C tiles to accumulator type so 8-bit/BF16 values widen
       * before Wave64 nir_shuffle and avoid repeated conversions inside K loop! */
      nir_def *a_conv = advk_cmat_conv_val(b, mat_a, abt, acc_bt, false);
      nir_def *b_conv = advk_cmat_conv_val(b, mat_b, bbt, acc_bt, false);
      nir_def *c_conv = advk_cmat_conv_val(b, mat_c, cbt, acc_bt, false);

      unsigned mb = d_desc.rows / 8u;
      unsigned nb = d_desc.cols / 8u;
      unsigned kb = a_desc.cols / 8u;

      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *row_base = nir_iand_imm(b, lane, ~7u);
      nir_def *col_base = nir_iand_imm(b, lane, 7u);
      nir_def *a_lanes[8], *b_lanes[8];
      for (unsigned k = 0; k < 8; k++) {
         a_lanes[k] = k ? nir_ior_imm(b, row_base, k) : row_base;
         b_lanes[k] = k ? nir_ior_imm(b, col_base, k << 3) : col_base;
      }

      nir_def *d_elems[NIR_MAX_VEC_COMPONENTS];
      for (unsigned mi = 0; mi < mb; mi++) {
         for (unsigned nj = 0; nj < nb; nj++) {
            nir_def *acc = nir_channel(b, c_conv, mi * nb + nj);
            for (unsigned ki = 0; ki < kb; ki++) {
               nir_def *at = nir_channel(b, a_conv, mi * kb + ki);
               nir_def *bt = nir_channel(b, b_conv, ki * nb + nj);
               for (unsigned k = 0; k < 8; k++) {
                  nir_def *ak = nir_shuffle(b, at, a_lanes[k]);
                  nir_def *bk = nir_shuffle(b, bt, b_lanes[k]);
                  if (is_float) {
                     acc = nir_ffma(b, ak, bk, acc);
                  } else {
                     nir_def *prod = nir_imul(b, ak, bk);
                     acc = sat ? advk_cmat_sat_add(b, acc, prod, is_signed)
                               : nir_iadd(b, acc, prod);
                  }
               }
            }
            d_elems[mi * nb + nj] = acc;
         }
      }
      unsigned d_len = mb * nb;
      nir_def *d_val = (d_len == 1) ? d_elems[0] : nir_vec(b, d_elems, d_len);
      if (acc_bt != dbt)
         d_val = advk_cmat_conv_val(b, d_val, acc_bt, dbt, sat);
      advk_cmat_store_src(b, intr->src[0], d_val);
      nir_instr_remove(instr);
      return true;
   }
   default:
      return false;
   }
}

static bool
advk_nir_lower_cmat(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE ||
       !nir->info.cs.has_cooperative_matrix)
      return false;

   bool progress = false;
   struct hash_table *type_map = _mesa_pointer_hash_table_create(NULL);

   nir_foreach_variable_with_modes (var, nir, nir_var_shader_temp) {
      const struct glsl_type *nt = advk_cmat_remap_type(type_map, var->type);
      if (nt != var->type) {
         var->type = nt;
         progress = true;
      }
   }

   bool emitted_calls = false;
   nir_foreach_function_impl (impl, nir) {
      bool impl_progress = false;
      nir_foreach_function_temp_variable (var, impl) {
         const struct glsl_type *nt = advk_cmat_remap_type(type_map, var->type);
         if (nt != var->type) {
            var->type = nt;
            impl_progress = true;
         }
      }
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block_reverse_safe (block, impl) {
         nir_foreach_instr_reverse_safe (instr, block) {
            if (advk_cmat_lower_instr(&b, instr, type_map, &emitted_calls))
               impl_progress = true;
         }
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }

   _mesa_hash_table_destroy(type_map, NULL);
   if (emitted_calls) {
      NIR_PASS(_, nir, nir_inline_functions);
      NIR_PASS(_, nir, nir_opt_deref);
      nir_remove_non_entrypoints(nir);
      progress = true;
   }
   return progress;
}

static bool
advk_nir_lower_discard_rectangles(nir_shader *nir, int32_t ubo_idx)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *hdr = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, ubo_idx), nir_imm_int(&b, 0),
                               .align_mul = 16, .align_offset = 0,
                               .range_base = 0, .range = 16);
   nir_def *en = nir_ine_imm(&b, nir_channel(&b, hdr, 0), 0);
   nir_def *excl = nir_ine_imm(&b, nir_channel(&b, hdr, 1), 0);
   nir_def *cnt = nir_channel(&b, hdr, 2);

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *fx = nir_f2i32(&b, nir_ffloor(&b, nir_channel(&b, fc, 0)));
   nir_def *fy = nir_f2i32(&b, nir_ffloor(&b, nir_channel(&b, fc, 1)));

   nir_def *any_in = nir_imm_false(&b);
   for (uint32_t i = 0; i < 4; i++) {
      uint32_t off = 16u + i * 16u;
      nir_def *r = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, ubo_idx), nir_imm_int(&b, off),
                                .align_mul = 16, .align_offset = 0,
                                .range_base = off, .range = 16);
      nir_def *in_x = nir_iand(&b, nir_ige(&b, fx, nir_channel(&b, r, 0)),
                                   nir_ilt(&b, fx, nir_channel(&b, r, 2)));
      nir_def *in_y = nir_iand(&b, nir_ige(&b, fy, nir_channel(&b, r, 1)),
                                   nir_ilt(&b, fy, nir_channel(&b, r, 3)));
      nir_def *in_r = nir_iand(&b, nir_ult(&b, nir_imm_int(&b, i), cnt),
                                   nir_iand(&b, in_x, in_y));
      any_in = nir_ior(&b, any_in, in_r);
   }

   nir_def *do_disc = nir_iand(&b, en, nir_bcsel(&b, excl, any_in, nir_inot(&b, any_in)));
   nir_discard_if(&b, do_disc);
   nir->info.fs.uses_discard = true;
   return nir_progress(true, impl, nir_metadata_control_flow);
}

VkResult
advk_lower_and_compile_nir(struct advk_device *dev,
                           nir_shader *nir,
                           const struct vk_pipeline_layout *layout,
                           const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                           uint32_t push_constant_size,
                           struct advk_shader **out_shader,
                           bool binning_pass,
                           struct advk_shader *nonbinning_vs,
                           bool is_multiview)
{
   struct advk_physical_device *pdev = dev->pdev;

   if (nir->info.stage == MESA_SHADER_COMPUTE && nir->info.cs.has_cooperative_matrix) {
      NIR_PASS(_, nir, advk_nir_lower_cmat);
   }

   if (dev->abort_bo && dev->vk.enabled_features.shaderAbort) {
      const nir_lower_abort_options abort_opts = {
         .buffer_addr = dev->abort_bo->iova,
         .max_buffer_size = dev->abort_bo_size,
         .ptr_bit_size = 64,
      };
      NIR_PASS(_, nir, nir_lower_abort, &abort_opts);
   }

   uint32_t vs_int_input_mask = 0;

   /* Lower graphics stage I/O variables to load_input / load_interpolated_input /
    * store_output with exact io_semantics.location expected by IR-Next. */
   if (nir->info.stage == MESA_SHADER_VERTEX ||
       nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_clip_cull_distance_to_vec4s);
      nir_foreach_shader_in_variable(var, nir) {
         var->data.driver_location = var->data.location;
         if (nir->info.stage == MESA_SHADER_VERTEX &&
             var->data.location >= VERT_ATTRIB_GENERIC0 &&
             glsl_type_is_integer(glsl_without_array(var->type))) {
            uint32_t base_loc = (uint32_t)(var->data.location - VERT_ATTRIB_GENERIC0);
            uint32_t slots = MAX2(1u, (uint32_t)glsl_count_attribute_slots(var->type, false));
            for (uint32_t s = 0; s < slots && base_loc + s < 32u; s++)
               vs_int_input_mask |= BITFIELD_BIT(base_loc + s);
         }
      }
      nir_foreach_shader_out_variable(var, nir)
         var->data.driver_location = var->data.location;
      NIR_PASS(_, nir, nir_lower_io,
               nir_var_shader_in | nir_var_shader_out,
               advk_type_size_vec4,
               static_cast<nir_lower_io_options>(
                  nir_lower_io_lower_64bit_to_32 |
                  nir_lower_io_use_interpolated_input_intrinsics));
   }

   /* Core NIR lowering prior to ADVK bindless descriptor lowering.
    * Note: keep nir_var_mem_shared un-lowered here so irn_nir_prepare_shader()
    * runs nir_lower_vars_to_explicit_types(nir_var_mem_shared) FIRST and lays
    * out multiple shared variables without overlapping at offset 0! */
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_push_const | nir_var_mem_constant,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_global,
            nir_address_format_64bit_global_32bit_offset);

   advk_run_nir_opt_loop(nir);
   NIR_PASS(_, nir, nir_opt_shrink_vectors, false);
   NIR_PASS(_, nir, nir_opt_dce);

   struct advk_shader *shader = static_cast<struct advk_shader *>(
      vk_zalloc(&dev->vk.alloc, sizeof(*shader), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
   if (!shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   shader->refcnt = 1;
   shader->stage = nir->info.stage;
   shader->vs_int_input_mask = vs_int_input_mask;
   shader->discard_rect_ubo_idx = -1;
   shader->early_fragment_tests =
      (nir->info.stage == MESA_SHADER_FRAGMENT) && nir->info.fs.early_fragment_tests;
   shader->variant = rzalloc(NULL, struct ir3_shader_variant);
   if (!shader->variant) {
      vk_free(&dev->vk.alloc, shader);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   /* Scan NIR for exact push-constant dword footprint actually used by this stage
    * so A7xx/A8xx `stsc.u32` copies ONLY live dwords (and skips preamble completely
    * when a stage such as Binning VS doesn't read push constants!). */
   uint32_t max_pc_bytes = MIN2(push_constant_size, (uint32_t)ADVK_MAX_PUSH_CONSTANTS);
   uint32_t used_push_dwords = 0;
   bool has_dyn_push = false;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_push_constant)
               continue;
            if (!nir_src_is_const(intr->src[0])) {
               has_dyn_push = true;
               uint32_t end_b = nir_intrinsic_base(intr) + nir_intrinsic_range(intr);
               if (nir_intrinsic_range(intr) == 0 || end_b > max_pc_bytes)
                  end_b = max_pc_bytes;
               used_push_dwords = MAX2(used_push_dwords, DIV_ROUND_UP(end_b, 4u));
            } else {
               uint32_t off = nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0]);
               uint32_t bytes = intr->def.num_components * (intr->def.bit_size / 8u);
               used_push_dwords = MAX2(used_push_dwords, DIV_ROUND_UP(off + bytes, 4u));
            }
         }
      }
   }
   if (has_dyn_push && used_push_dwords == 0)
      used_push_dwords = DIV_ROUND_UP(max_pc_bytes, 4u);
   used_push_dwords = MIN2(used_push_dwords, (uint32_t)(ADVK_MAX_PUSH_CONSTANTS / 4u));

   bool use_shared_preamble = (nir->info.stage != MESA_SHADER_COMPUTE);
   enum ir3_push_consts_type pc_type =
      use_shared_preamble ? IR3_PUSH_CONSTS_SHARED_PREAMBLE : IR3_PUSH_CONSTS_PER_STAGE;

   /* Initialize ir3_const_state cleanly for IR-Next. */
   struct ir3_const_state *cstate = &shader->const_state;
   cstate->consts_ubo.idx = -1;
   cstate->driver_params_ubo.idx = -1;
   cstate->primitive_map_ubo.idx = -1;
   cstate->primitive_param_ubo.idx = -1;
   cstate->push_consts_type = pc_type;

   uint32_t push_vec4 = DIV_ROUND_UP(used_push_dwords, 4u);
   shader->push_consts_vec4 = push_vec4;
   shader->push_consts_dwords = used_push_dwords;
   cstate->allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS].offset_vec4 = 0;
   cstate->allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS].size_vec4 = push_vec4;
   cstate->allocs.max_const_offset_vec4 = push_vec4;

   struct advk_desc_lower_ctx dctx = {};
   dctx.pdev = pdev;
   dctx.layout = layout;
   dctx.is_multiview = is_multiview;
   memcpy(dctx.dynamic_slot_base, dynamic_slot_base, sizeof(dctx.dynamic_slot_base));

   if (nir->constant_data_size > 0) {
      cstate->consts_ubo.idx = 0;
      cstate->consts_ubo.size = DIV_ROUND_UP(nir->constant_data_size, 4u);
      cstate->num_ubos = 1;
      dctx.has_consts_ubo = true;
      dctx.consts_ubo_idx = 0;
   }

   /* Lower multi-plane YCbCr texture sampling to per-plane nir_tex_instr +
    * chroma reconstruction & color-space conversion prior to bindless lowering. */
   if (layout) {
      bool ycbcr_progress = false;
      NIR_PASS(ycbcr_progress, nir, nir_vk_lower_ycbcr_tex,
               advk_lookup_ycbcr_conversion, layout);
      if (ycbcr_progress) {
         advk_run_nir_opt_loop(nir);
      }
   }

   /* Use nir_shader_instructions_pass for clean in-place descriptor lowering. */
   nir_shader_instructions_pass(nir, advk_lower_desc_instr,
                                nir_metadata_control_flow, &dctx);

   /* VK_EXT_discard_rectangles: inject compact UBO-backed rect discard check
    * ONLY when the application enabled VK_EXT_discard_rectangles. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       dev->vk.enabled_extensions.EXT_discard_rectangles) {
      int32_t dr_ubo = (int32_t)cstate->num_ubos++;
      shader->discard_rect_ubo_idx = dr_ubo;
      NIR_PASS(_, nir, advk_nir_lower_discard_rectangles, dr_ubo);
   }
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);

   /* Vectorize adjacent aligned UBO / SSBO / push-constant / global accesses
    * now that bindless resource handles are canonicalized and CSE'd, then
    * sink/move cheap defs closer to uses without pulling UBO loads out of the
    * entry block (preserving IR-Next Early Preamble hoisting).
    * When robustBufferAccess2 / pipelineRobustness is enabled, do not merge
    * adjacent SSBO accesses across potential buffer bounds (Adreno ldib/stib
    * bounds-checks the whole vectorized instruction rather than per-lane). */
   bool strict_ssbo_robust =
      dev->vk.enabled_features.robustBufferAccess2 ||
      dev->vk.enabled_features.pipelineRobustness;
   nir_variable_mode vec_modes = static_cast<nir_variable_mode>(
      nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_shared |
      nir_var_mem_push_const | nir_var_mem_global);
   const nir_load_store_vectorize_options vec_opts = {
      .callback = advk_should_vectorize_mem,
      .modes = vec_modes,
      .robust_modes = static_cast<nir_variable_mode>(
         (dev->vk.enabled_features.robustBufferAccess || strict_ssbo_robust)
            ? (nir_var_mem_ubo | nir_var_mem_ssbo) : 0),
   };
   bool vec_progress = false;
   NIR_PASS(vec_progress, nir, nir_opt_load_store_vectorize, &vec_opts);
   advk_run_nir_opt_loop(nir, true);
   if (vec_progress) {
      NIR_PASS(_, nir, nir_opt_shrink_vectors, false);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   const nir_move_options sink_opts = static_cast<nir_move_options>(
      nir_move_const_undef | nir_move_copies | nir_move_load_input | nir_move_comparisons);
   NIR_PASS(_, nir, nir_opt_sink, sink_opts);
   NIR_PASS(_, nir, nir_opt_move, sink_opts);

   if (pdev->compiler.options.storage_8bit) {
      nir_shader_instructions_pass(nir, advk_lower_ssbo_8bit_instr,
                                   nir_metadata_control_flow, NULL);
   }

   /* Wire variant -> compiler & const_state, then compile directly via IR-Next! */
   struct ir3_shader_variant *v = shader->variant;
   v->compiler = &pdev->compiler;
   v->type = nir->info.stage;
   v->const_state = cstate;
   v->mergedregs = true;
   v->binning_pass = binning_pass;
   if (binning_pass && nonbinning_vs) {
      shader->const_state = nonbinning_vs->const_state;
      v->nonbinning = nonbinning_vs->variant;
   }

   struct ir3_shader_options ir3_opts = {};
   uint32_t base_sg = dev->pdev->info->threadsize_base;
   enum ir3_wavesize_option ws_opt = IR3_SINGLE_OR_DOUBLE;
   if (nir->info.stage == MESA_SHADER_COMPUTE && nir->info.cs.has_cooperative_matrix)
      ws_opt = IR3_SINGLE_ONLY;
   else if (nir->info.max_subgroup_size && nir->info.max_subgroup_size <= base_sg)
      ws_opt = IR3_SINGLE_ONLY;
   else if (nir->info.min_subgroup_size && nir->info.min_subgroup_size > base_sg)
      ws_opt = IR3_DOUBLE_ONLY;
   ir3_opts.api_wavesize = ws_opt;
   ir3_opts.real_wavesize = ws_opt;
   ir3_opts.push_consts_type = pc_type;
   ir3_opts.push_consts_base = 0;
   ir3_opts.push_consts_dwords = used_push_dwords;
   ir3_opts.fragdata_dynamic_remap =
      (nir->info.stage == MESA_SHADER_FRAGMENT) &&
      dev->vk.enabled_features.dynamicRenderingLocalRead;
   v->shader_options = ir3_opts;

   int ret = irn_compile_shader(&pdev->compiler, nir, v, &ir3_opts);
   if (ret != 0 || !v->bin || v->info.size == 0) {
      mesa_loge("ADVK: IR-Next failed to compile stage=%d '%s' (ret=%d)",
                (int)nir->info.stage, nir->info.name ? nir->info.name : "unnamed", ret);
      advk_shader_destroy(dev, shader);
      return VK_ERROR_UNKNOWN;
   }

   if (dev->instance->debug_flags & ADVK_DEBUG_SHADER) {
      mesa_logi("ADVK: IR-Next compiled %sstage=%d '%s': %u bytes, constlen=%u, full=%d, half=%d, pvt=%u",
                binning_pass ? "BVS " : "",
                (int)v->type, nir->info.name ? nir->info.name : "unnamed",
                v->info.size, v->constlen, v->info.max_reg + 1,
                v->info.max_half_reg + 1, v->pvtmem_size);
   }

   /* Upload shader binary + optional NIR constant_data into a 128B-aligned BO. */
   uint32_t bin_aligned = align(v->info.size, 128u);
   uint32_t cdata_size = nir->constant_data_size;
   uint32_t bo_size = align(bin_aligned + align(cdata_size, 16u), 4096u);

   VkResult res = advk_bo_alloc(dev, bo_size, MSM_BO_WC, "advk_shader", &shader->bo);
   if (res != VK_SUCCESS) {
      advk_shader_destroy(dev, shader);
      return res;
   }

   uint8_t *dst = static_cast<uint8_t *>(advk_bo_map(dev, shader->bo));
   if (!dst) {
      advk_shader_destroy(dev, shader);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   memcpy(dst, v->bin, v->info.size);
   if (cdata_size > 0 && nir->constant_data) {
      memcpy(dst + bin_aligned, nir->constant_data, cdata_size);
      shader->const_data_offset = bin_aligned;
      shader->const_data_size = cdata_size;
   }
   shader->binary_iova = shader->bo->iova;

   *out_shader = shader;
   return VK_SUCCESS;
}

VkResult
advk_compile_stage(struct advk_device *dev,
                   VkPipelineCreateFlags2KHR pipeline_flags,
                   const VkPipelineShaderStageCreateInfo *stage_info,
                   const struct vk_pipeline_layout *layout,
                   const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                   uint32_t push_constant_size,
                   struct advk_shader **out_shader,
                   bool binning_pass,
                   struct advk_shader *nonbinning_vs)
{
   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   nir_shader *nir = NULL;
   VkResult res = advk_parse_stage_to_nir(dev, pipeline_flags, stage_info, mem_ctx, &nir);
   if (res == VK_SUCCESS) {
      res = advk_lower_and_compile_nir(dev, nir, layout, dynamic_slot_base,
                                       push_constant_size, out_shader,
                                       binning_pass, nonbinning_vs);
   }
   ralloc_free(mem_ctx);
   return res;
}

VkResult
advk_compile_graphics_nirs_take(struct advk_device *dev,
                                void *vs_ctx,
                                nir_shader *vs_nir,
                                void *fs_ctx,
                                nir_shader *fs_nir,
                                const struct vk_pipeline_layout *layout,
                                const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                                uint32_t push_constant_size,
                                struct advk_shader **out_vs,
                                struct advk_shader **out_bs,
                                struct advk_shader **out_fs,
                                bool is_multiview)
{
   *out_vs = NULL;
   *out_bs = NULL;
   *out_fs = NULL;

   if (!vs_nir) {
      ralloc_free(vs_ctx);
      ralloc_free(fs_ctx);
      return VK_ERROR_UNKNOWN;
   }

   if (fs_nir) {
      /* Split VS outputs and FS inputs to scalar components before linking so
       * unused channels of vec4 varyings (e.g. .zw of texcoord, .w of normals
       * and light vectors) are eliminated completely, then compact surviving
       * scalar varyings tightly and re-vectorize for `(rpt3)bary.f`! */
      NIR_PASS(_, vs_nir, nir_lower_io_vars_to_scalar, nir_var_shader_out);
      NIR_PASS(_, fs_nir, nir_lower_io_vars_to_scalar, nir_var_shader_in);
      advk_run_nir_opt_loop(vs_nir);
      advk_run_nir_opt_loop(fs_nir);
      NIR_PASS(_, vs_nir, nir_remove_dead_variables, nir_var_shader_out, NULL);
      NIR_PASS(_, fs_nir, nir_remove_dead_variables, nir_var_shader_in, NULL);
      nir_remove_unused_varyings(vs_nir, fs_nir);
      nir_link_opt_varyings(vs_nir, fs_nir);
      nir_compact_varyings(vs_nir, fs_nir, true);
      NIR_PASS(_, vs_nir, nir_remove_dead_variables, nir_var_shader_out, NULL);
      NIR_PASS(_, fs_nir, nir_remove_dead_variables, nir_var_shader_in, NULL);
      NIR_PASS(_, vs_nir, nir_opt_vectorize_io_vars, nir_var_shader_out);
      NIR_PASS(_, fs_nir, nir_opt_vectorize_io_vars, nir_var_shader_in);
      NIR_PASS(_, vs_nir, nir_opt_dce);
      NIR_PASS(_, fs_nir, nir_opt_dce);
      nir_sweep(vs_nir);
      nir_sweep(fs_nir);
   }

   /* Clone linked VS NIR into its own short-lived context so VS, BS, and FS
    * NIR trees are freed immediately after each stage finishes compiling! */
   void *bs_ctx = NULL;
   nir_shader *bs_nir = NULL;
   if (!(dev->instance->debug_flags & ADVK_DEBUG_NOBIN)) {
      bs_ctx = ralloc_context(NULL);
      if (bs_ctx)
         bs_nir = nir_shader_clone(bs_ctx, vs_nir);
   }

   VkResult res = advk_lower_and_compile_nir(dev, vs_nir, layout, dynamic_slot_base,
                                             push_constant_size, out_vs, false, NULL, is_multiview);
   ralloc_free(vs_ctx);
   vs_ctx = NULL;
   vs_nir = NULL;

   if (res == VK_SUCCESS && bs_nir) {
      struct advk_shader *bs = NULL;
      if (advk_lower_and_compile_nir(dev, bs_nir, layout, dynamic_slot_base,
                                     push_constant_size, &bs, true, *out_vs, is_multiview) == VK_SUCCESS) {
         *out_bs = bs;
      }
   }
   ralloc_free(bs_ctx);
   bs_ctx = NULL;
   bs_nir = NULL;

   if (res == VK_SUCCESS && fs_nir) {
      res = advk_lower_and_compile_nir(dev, fs_nir, layout, dynamic_slot_base,
                                       push_constant_size, out_fs, false, NULL, is_multiview);
   }
   ralloc_free(fs_ctx);
   fs_ctx = NULL;
   fs_nir = NULL;

   if (res != VK_SUCCESS) {
      advk_shader_destroy(dev, *out_bs);
      advk_shader_destroy(dev, *out_vs);
      advk_shader_destroy(dev, *out_fs);
      *out_vs = *out_bs = *out_fs = NULL;
   }

   bool trim = (*out_fs && (*out_fs)->variant && (*out_fs)->variant->info.size >= 8192u) ||
               (*out_vs && (*out_vs)->variant && (*out_vs)->variant->info.size >= 8192u);
   if (trim)
      advk_trim_host_memory();
   return res;
}

VkResult
advk_compile_graphics_stages(struct advk_device *dev,
                             VkPipelineCreateFlags2KHR pipeline_flags,
                             const VkPipelineShaderStageCreateInfo *vs_info,
                             const VkPipelineShaderStageCreateInfo *fs_info,
                             const struct vk_pipeline_layout *layout,
                             const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                             uint32_t push_constant_size,
                             struct advk_shader **out_vs,
                             struct advk_shader **out_bs,
                             struct advk_shader **out_fs,
                             bool is_multiview)
{
   void *vs_ctx = ralloc_context(NULL);
   void *fs_ctx = fs_info ? ralloc_context(NULL) : NULL;
   if (!vs_ctx || (fs_info && !fs_ctx)) {
      ralloc_free(vs_ctx);
      ralloc_free(fs_ctx);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   nir_shader *vs_nir = NULL;
   nir_shader *fs_nir = NULL;
   VkResult res = advk_parse_stage_to_nir(dev, pipeline_flags, vs_info, vs_ctx, &vs_nir);
   if (res == VK_SUCCESS && fs_info)
      res = advk_parse_stage_to_nir(dev, pipeline_flags, fs_info, fs_ctx, &fs_nir);
   if (res == VK_SUCCESS) {
      return advk_compile_graphics_nirs_take(dev, vs_ctx, vs_nir, fs_ctx, fs_nir, layout,
                                             dynamic_slot_base, push_constant_size,
                                             out_vs, out_bs, out_fs, is_multiview);
   }
   ralloc_free(vs_ctx);
   ralloc_free(fs_ctx);
   return res;
}

void
advk_compute_pipeline_uuid(struct advk_pipeline *pipe)
{
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &pipe->bind_point, sizeof(pipe->bind_point));
   _mesa_blake3_update(&ctx, &pipe->is_library, sizeof(pipe->is_library));
   _mesa_blake3_update(&ctx, &pipe->lib_flags, sizeof(pipe->lib_flags));
   _mesa_blake3_update(&ctx, &pipe->push_constant_size, sizeof(pipe->push_constant_size));
   auto hash_shader = [&](struct advk_shader *sh) {
      if (sh && sh->variant && sh->variant->bin && sh->variant->info.size > 0) {
         _mesa_blake3_update(&ctx, &sh->stage, sizeof(sh->stage));
         _mesa_blake3_update(&ctx, sh->variant->bin, sh->variant->info.size);
      }
   };
   hash_shader(pipe->cs);
   hash_shader(pipe->vs);
   hash_shader(pipe->fs);
   if (pipe->is_library) {
      if (pipe->vs_nir_blob && pipe->vs_nir_blob_size > 0)
         _mesa_blake3_update(&ctx, pipe->vs_nir_hash, BLAKE3_OUT_LEN);
      if (pipe->fs_nir_blob && pipe->fs_nir_blob_size > 0)
         _mesa_blake3_update(&ctx, pipe->fs_nir_hash, BLAKE3_OUT_LEN);
   }
   uint8_t digest[BLAKE3_OUT_LEN];
   _mesa_blake3_final(&ctx, digest);
   memcpy(pipe->pipeline_uuid, digest, VK_UUID_SIZE);
}

uint32_t
advk_compute_push_constant_size(const struct vk_pipeline_layout *layout)
{
   if (!layout)
      return 0;
   uint32_t max_end = 0;
   for (uint32_t i = 0; i < layout->push_range_count; i++) {
      uint32_t end = layout->push_ranges[i].offset + layout->push_ranges[i].size;
      max_end = MAX2(max_end, end);
   }
   return MIN2(max_end, (uint32_t)ADVK_MAX_PUSH_CONSTANTS);
}

uint32_t
advk_compute_dynamic_slot_layout(const struct vk_pipeline_layout *layout,
                                 uint32_t dynamic_slot_base[ADVK_MAX_SETS])
{
   memset(dynamic_slot_base, 0, ADVK_MAX_SETS * sizeof(uint32_t));
   if (!layout)
      return 0;
   uint32_t cur = 0;
   uint32_t count = MIN2(layout->set_count, (uint32_t)ADVK_MAX_SETS);
   for (uint32_t s = 0; s < count; s++) {
      dynamic_slot_base[s] = cur;
      struct advk_descriptor_set_layout *sl = advk_get_set_layout(layout, s);
      if (sl)
         cur += sl->dynamic_slot_count;
   }
   return cur;
}

/* =========================================================================
 * VK_KHR_pipeline_binary Serialization & Management
 * ========================================================================= */

#define ADVK_PBIN_MAGIC   0x42564441u /* 'ADVB' */
#define ADVK_PBIN_VERSION 3u

static void
advk_shader_serialize(struct advk_device *dev,
                      const struct advk_shader *sh,
                      struct blob *blob)
{
   const struct ir3_shader_variant *v = sh->variant;
   blob_write_uint32(blob, (uint32_t)sh->stage);
   blob_write_uint32(blob, sh->const_data_offset);
   blob_write_uint32(blob, sh->const_data_size);
   blob_write_uint32(blob, sh->push_consts_vec4);
   blob_write_uint32(blob, sh->push_consts_dwords);
   blob_write_uint32(blob, sh->vs_int_input_mask);
   blob_write_uint32(blob, (uint32_t)sh->discard_rect_ubo_idx);
   blob_write_uint32(blob, sh->early_fragment_tests ? 1u : 0u);
   blob_write_bytes(blob, &sh->const_state, sizeof(sh->const_state));
   blob_write_bytes(blob, &v->shader_options, sizeof(v->shader_options));
   blob_write_uint32(blob, v->binning_pass ? 1u : 0u);
   blob_write_bytes(blob, VARIANT_CACHE_PTR(v), VARIANT_CACHE_SIZE);

   blob_write_uint32(blob, v->info.size);
   if (v->info.size > 0 && v->bin)
      blob_write_bytes(blob, v->bin, v->info.size);

   blob_write_uint32(blob, v->imm_state.count);
   blob_write_uint32(blob, v->imm_state.size);
   if (v->imm_state.count > 0 && v->imm_state.values)
      blob_write_bytes(blob, v->imm_state.values, v->imm_state.count * sizeof(uint32_t));

   if (sh->const_data_size > 0 && sh->bo) {
      const uint8_t *mapped = static_cast<const uint8_t *>(advk_bo_map(dev, sh->bo));
      if (mapped)
         blob_write_bytes(blob, mapped + sh->const_data_offset, sh->const_data_size);
      else
         blob_write_uint32(blob, 0); /* triggers overrun check */
   }
}

static struct advk_shader *
advk_shader_deserialize(struct advk_device *dev,
                        struct blob_reader *br,
                        struct advk_shader *nonbinning_vs)
{
   struct advk_shader *sh = static_cast<struct advk_shader *>(
      vk_zalloc(&dev->vk.alloc, sizeof(*sh), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
   if (!sh)
      return NULL;

   sh->variant = rzalloc(NULL, struct ir3_shader_variant);
   if (!sh->variant) {
      vk_free(&dev->vk.alloc, sh);
      return NULL;
   }

   struct ir3_shader_variant *v = sh->variant;
   sh->refcnt = 1;
   sh->stage = static_cast<mesa_shader_stage>(blob_read_uint32(br));
   sh->const_data_offset = blob_read_uint32(br);
   sh->const_data_size = blob_read_uint32(br);
   sh->push_consts_vec4 = blob_read_uint32(br);
   sh->push_consts_dwords = blob_read_uint32(br);
   sh->vs_int_input_mask = blob_read_uint32(br);
   sh->discard_rect_ubo_idx = (int32_t)blob_read_uint32(br);
   sh->early_fragment_tests = blob_read_uint32(br) != 0;
   blob_copy_bytes(br, &sh->const_state, sizeof(sh->const_state));
   blob_copy_bytes(br, &v->shader_options, sizeof(v->shader_options));
   v->binning_pass = blob_read_uint32(br) != 0;
   blob_copy_bytes(br, VARIANT_CACHE_PTR(v), VARIANT_CACHE_SIZE);

   v->compiler = &dev->pdev->compiler;
   v->type = sh->stage;
   v->const_state = &sh->const_state;
   if (v->binning_pass && nonbinning_vs)
      v->nonbinning = nonbinning_vs->variant;

   uint32_t bin_size = blob_read_uint32(br);
   if (br->overrun || bin_size == 0 || bin_size > (16u << 20)) {
      advk_shader_destroy(dev, sh);
      return NULL;
   }
   v->info.size = bin_size;
   v->info.sizedwords = bin_size / 4u;
   v->bin = ralloc_array(v, uint32_t, DIV_ROUND_UP(bin_size, 4u));
   if (!v->bin) {
      advk_shader_destroy(dev, sh);
      return NULL;
   }
   blob_copy_bytes(br, v->bin, bin_size);

   v->imm_state.count = blob_read_uint32(br);
   v->imm_state.size = blob_read_uint32(br);
   if (v->imm_state.count > 0) {
      if (v->imm_state.count > 4096u || br->overrun) {
         advk_shader_destroy(dev, sh);
         return NULL;
      }
      v->imm_state.values = ralloc_array(v, uint32_t, MAX2(v->imm_state.count, v->imm_state.size));
      if (!v->imm_state.values) {
         advk_shader_destroy(dev, sh);
         return NULL;
      }
      blob_copy_bytes(br, v->imm_state.values, v->imm_state.count * sizeof(uint32_t));
   }

   uint32_t bin_aligned = align(bin_size, 128u);
   uint32_t cdata_size = sh->const_data_size;
   uint32_t bo_size = align(bin_aligned + align(cdata_size, 16u), 4096u);
   if (br->overrun || advk_bo_alloc(dev, bo_size, MSM_BO_WC, "advk_shader_bin", &sh->bo) != VK_SUCCESS) {
      advk_shader_destroy(dev, sh);
      return NULL;
   }
   uint8_t *dst = static_cast<uint8_t *>(advk_bo_map(dev, sh->bo));
   if (!dst) {
      advk_shader_destroy(dev, sh);
      return NULL;
   }
   memcpy(dst, v->bin, bin_size);
   if (cdata_size > 0) {
      sh->const_data_offset = bin_aligned;
      blob_copy_bytes(br, dst + bin_aligned, cdata_size);
   }
   if (br->overrun) {
      advk_shader_destroy(dev, sh);
      return NULL;
   }
   sh->binary_iova = sh->bo->iova;
   return sh;
}

VkResult
advk_pipeline_import_binary(struct advk_device *dev,
                            struct advk_pipeline *pipe,
                            const VkPipelineBinaryInfoKHR *bin_info)
{
   if (!bin_info || bin_info->binaryCount == 0 || !bin_info->pPipelineBinaries)
      return VK_PIPELINE_COMPILE_REQUIRED;

   VK_FROM_HANDLE(advk_pipeline_binary, pbin, bin_info->pPipelineBinaries[0]);
   if (!pbin || !pbin->data || pbin->size < 32)
      return VK_PIPELINE_COMPILE_REQUIRED;

   struct blob_reader br;
   blob_reader_init(&br, pbin->data, pbin->size);
   uint32_t magic = blob_read_uint32(&br);
   uint32_t version = blob_read_uint32(&br);
   uint64_t chip_id = blob_read_uint64(&br);
   uint32_t bind_point = blob_read_uint32(&br);
   if (br.overrun || magic != ADVK_PBIN_MAGIC || version != ADVK_PBIN_VERSION ||
       chip_id != dev->pdev->dev_id.chip_id || bind_point != (uint32_t)pipe->bind_point)
      return VK_PIPELINE_COMPILE_REQUIRED;

   pipe->push_constant_size = blob_read_uint32(&br);
   pipe->total_dynamic_slots = blob_read_uint32(&br);
   blob_copy_bytes(&br, pipe->dynamic_slot_base, sizeof(pipe->dynamic_slot_base));
   uint32_t mask = blob_read_uint32(&br);
   if (br.overrun)
      return VK_PIPELINE_COMPILE_REQUIRED;

   if (mask & 0x1u) {
      pipe->cs = advk_shader_deserialize(dev, &br, NULL);
      if (!pipe->cs)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (mask & 0x2u) {
      pipe->vs = advk_shader_deserialize(dev, &br, NULL);
      if (!pipe->vs)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (mask & 0x4u) {
      pipe->bs = advk_shader_deserialize(dev, &br, pipe->vs);
      if (!pipe->bs)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (mask & 0x8u) {
      pipe->fs = advk_shader_deserialize(dev, &br, NULL);
      if (!pipe->fs)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (mask & 0x10u) {
      pipe->lib_flags |= blob_read_uint32(&br);
      pipe->has_feedback_loop |= (blob_read_uint32(&br) != 0);
      if (br.overrun)
         return VK_PIPELINE_COMPILE_REQUIRED;
      if (mask & 0x20u) {
         uint32_t sz = blob_read_uint32(&br);
         if (br.overrun || sz == 0 || sz > (64u << 20))
            return VK_PIPELINE_COMPILE_REQUIRED;
         void *buf = malloc(sz);
         if (!buf)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         blob_copy_bytes(&br, buf, sz);
         if (br.overrun) {
            free(buf);
            return VK_PIPELINE_COMPILE_REQUIRED;
         }
         struct mesa_blake3 hctx;
         _mesa_blake3_init(&hctx);
         _mesa_blake3_update(&hctx, buf, sz);
         _mesa_blake3_final(&hctx, pipe->vs_nir_hash);
         pipe->vs_nir_blob = buf;
         pipe->vs_nir_blob_size = sz;
      }
      if (mask & 0x40u) {
         uint32_t sz = blob_read_uint32(&br);
         if (br.overrun || sz == 0 || sz > (64u << 20))
            return VK_PIPELINE_COMPILE_REQUIRED;
         void *buf = malloc(sz);
         if (!buf)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         blob_copy_bytes(&br, buf, sz);
         if (br.overrun) {
            free(buf);
            return VK_PIPELINE_COMPILE_REQUIRED;
         }
         struct mesa_blake3 hctx;
         _mesa_blake3_init(&hctx);
         _mesa_blake3_update(&hctx, buf, sz);
         _mesa_blake3_final(&hctx, pipe->fs_nir_hash);
         pipe->fs_nir_blob = buf;
         pipe->fs_nir_blob_size = sz;
      }
   }
   if (br.overrun)
      return VK_PIPELINE_COMPILE_REQUIRED;
   return VK_SUCCESS;
}

#define ADVK_PCACHE_MAGIC 0x43564441u /* 'ADVC' */

bool
advk_vk_pipeline_cache_lookup(struct advk_device *dev,
                              VkPipelineCache pipelineCache,
                              const uint8_t key[BLAKE3_OUT_LEN],
                              struct advk_shader **out_cs,
                              struct advk_shader **out_vs,
                              struct advk_shader **out_bs,
                              struct advk_shader **out_fs)
{
   if (pipelineCache == VK_NULL_HANDLE)
      return false;

   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   struct vk_pipeline_cache_object *obj = vk_pipeline_cache_lookup_object(
      cache, key, BLAKE3_OUT_LEN, &vk_raw_data_cache_object_ops, NULL);
   if (!obj)
      return false;

   struct vk_raw_data_cache_object *raw =
      container_of(obj, struct vk_raw_data_cache_object, base);
   bool ok = false;
   struct advk_shader *cs = NULL, *vs = NULL, *bs = NULL, *fs = NULL;

   if (raw->data && raw->data_size >= 20) {
      struct blob_reader br;
      blob_reader_init(&br, raw->data, raw->data_size);
      uint32_t magic = blob_read_uint32(&br);
      uint32_t version = blob_read_uint32(&br);
      uint64_t chip_id = blob_read_uint64(&br);
      uint32_t mask = blob_read_uint32(&br);
      if (!br.overrun && magic == ADVK_PCACHE_MAGIC &&
          version == ADVK_PBIN_VERSION &&
          chip_id == dev->pdev->dev_id.chip_id) {
         ok = true;
         if (ok && (mask & 0x1u)) {
            cs = advk_shader_deserialize(dev, &br, NULL);
            if (!cs) ok = false;
         }
         if (ok && (mask & 0x2u)) {
            vs = advk_shader_deserialize(dev, &br, NULL);
            if (!vs) ok = false;
         }
         if (ok && (mask & 0x4u)) {
            bs = advk_shader_deserialize(dev, &br, vs);
            if (!bs) ok = false;
         }
         if (ok && (mask & 0x8u)) {
            fs = advk_shader_deserialize(dev, &br, NULL);
            if (!fs) ok = false;
         }
         if (br.overrun)
            ok = false;
         if (out_cs && !cs)
            ok = false;
         if (out_vs && !vs)
            ok = false;
      }
   }

   vk_pipeline_cache_object_unref(&dev->vk, obj);
   if (!ok) {
      advk_shader_destroy(dev, cs);
      advk_shader_destroy(dev, vs);
      advk_shader_destroy(dev, bs);
      advk_shader_destroy(dev, fs);
      return false;
   }

   if (out_cs) *out_cs = cs; else advk_shader_destroy(dev, cs);
   if (out_vs) *out_vs = vs; else advk_shader_destroy(dev, vs);
   if (out_bs) *out_bs = bs; else advk_shader_destroy(dev, bs);
   if (out_fs) *out_fs = fs; else advk_shader_destroy(dev, fs);
   return true;
}

void
advk_vk_pipeline_cache_insert(struct advk_device *dev,
                              VkPipelineCache pipelineCache,
                              const uint8_t key[BLAKE3_OUT_LEN],
                              struct advk_shader *cs,
                              struct advk_shader *vs,
                              struct advk_shader *bs,
                              struct advk_shader *fs)
{
   if (pipelineCache == VK_NULL_HANDLE)
      return;

   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   struct vk_pipeline_cache_object *existing = vk_pipeline_cache_lookup_object(
      cache, key, BLAKE3_OUT_LEN, &vk_raw_data_cache_object_ops, NULL);
   if (existing) {
      vk_pipeline_cache_object_unref(&dev->vk, existing);
      return;
   }

   uint32_t mask = (cs ? 0x1u : 0u) | (vs ? 0x2u : 0u) |
                   (bs ? 0x4u : 0u) | (fs ? 0x8u : 0u);
   if (!mask)
      return;

   struct blob blob;
   blob_init(&blob);
   blob_write_uint32(&blob, ADVK_PCACHE_MAGIC);
   blob_write_uint32(&blob, ADVK_PBIN_VERSION);
   blob_write_uint64(&blob, dev->pdev->dev_id.chip_id);
   blob_write_uint32(&blob, mask);
   if (cs) advk_shader_serialize(dev, cs, &blob);
   if (vs) advk_shader_serialize(dev, vs, &blob);
   if (bs) advk_shader_serialize(dev, bs, &blob);
   if (fs) advk_shader_serialize(dev, fs, &blob);

   if (!blob.out_of_memory && blob.size > 0) {
      struct vk_raw_data_cache_object *raw = vk_raw_data_cache_object_create(
         &dev->vk, key, BLAKE3_OUT_LEN, blob.data, blob.size);
      if (raw) {
         struct vk_pipeline_cache_object *added =
            vk_pipeline_cache_add_object(cache, &raw->base);
         vk_pipeline_cache_object_unref(&dev->vk, added);
      }
   }
   blob_finish(&blob);
}

static void
advk_hash_shader_stage_info(struct mesa_blake3 *ctx,
                            const VkPipelineShaderStageCreateInfo *si)
{
   if (!si)
      return;
   _mesa_blake3_update(ctx, &si->flags, sizeof(si->flags));
   _mesa_blake3_update(ctx, &si->stage, sizeof(si->stage));
   if (si->pName)
      _mesa_blake3_update(ctx, si->pName, strlen(si->pName) + 1);
   if (si->module) {
      VK_FROM_HANDLE(vk_shader_module, mod, si->module);
      if (mod)
         _mesa_blake3_update(ctx, mod->hash, sizeof(mod->hash));
   } else {
      const VkShaderModuleCreateInfo *mci =
         vk_find_struct_const(si->pNext, SHADER_MODULE_CREATE_INFO);
      if (mci && mci->pCode && mci->codeSize > 0)
         _mesa_blake3_update(ctx, mci->pCode, mci->codeSize);
   }
   if (si->pSpecializationInfo) {
      const VkSpecializationInfo *sp = si->pSpecializationInfo;
      _mesa_blake3_update(ctx, &sp->mapEntryCount, sizeof(sp->mapEntryCount));
      if (sp->mapEntryCount > 0 && sp->pMapEntries)
         _mesa_blake3_update(ctx, sp->pMapEntries,
                             sp->mapEntryCount * sizeof(VkSpecializationMapEntry));
      _mesa_blake3_update(ctx, &sp->dataSize, sizeof(sp->dataSize));
      if (sp->dataSize > 0 && sp->pData)
         _mesa_blake3_update(ctx, sp->pData, sp->dataSize);
   }
}

static bool
advk_hash_layout_for_shader_cache(struct mesa_blake3 *ctx,
                                  const struct vk_pipeline_layout *layout)
{
   uint32_t sc = layout ? layout->set_count : 0u;
   _mesa_blake3_update(ctx, &sc, sizeof(sc));
   if (!layout)
      return true;
   for (uint32_t s = 0; s < layout->set_count; s++) {
      struct advk_descriptor_set_layout *sl = advk_get_set_layout(layout, s);
      uint32_t bc = sl ? sl->binding_count : 0u;
      uint32_t ds = sl ? sl->dynamic_slot_count : 0u;
      _mesa_blake3_update(ctx, &bc, sizeof(bc));
      _mesa_blake3_update(ctx, &ds, sizeof(ds));
      if (!sl)
         continue;
      for (uint32_t b = 0; b < sl->binding_count; b++) {
         const struct advk_desc_binding *bind = &sl->bindings[b];
         if (bind->has_ycbcr_samplers)
            return false;
         _mesa_blake3_update(ctx, &bind->type, sizeof(bind->type));
         _mesa_blake3_update(ctx, &bind->stride_dwords, sizeof(bind->stride_dwords));
         _mesa_blake3_update(ctx, &bind->offset_dwords, sizeof(bind->offset_dwords));
         _mesa_blake3_update(ctx, &bind->dynamic_slot_offset, sizeof(bind->dynamic_slot_offset));
         _mesa_blake3_update(ctx, &bind->array_size, sizeof(bind->array_size));
         _mesa_blake3_update(ctx, &bind->is_variable, sizeof(bind->is_variable));
      }
   }
   return true;
}

static void
advk_hash_device_compile_flags(struct mesa_blake3 *ctx, struct advk_device *dev)
{
   uint64_t dbg = dev->instance->debug_flags & (ADVK_DEBUG_NOBIN | ADVK_DEBUG_SHADER);
   uint32_t fbits =
      (dev->vk.enabled_extensions.EXT_discard_rectangles ? 1u : 0u) |
      (dev->vk.enabled_features.dynamicRenderingLocalRead ? 2u : 0u) |
      (dev->vk.enabled_features.robustBufferAccess ? 4u : 0u) |
      (dev->vk.enabled_features.robustBufferAccess2 ? 8u : 0u) |
      (dev->vk.enabled_features.pipelineRobustness ? 16u : 0u) |
      ((dev->abort_bo && dev->vk.enabled_features.shaderAbort) ? 32u : 0u);
   _mesa_blake3_update(ctx, &dbg, sizeof(dbg));
   _mesa_blake3_update(ctx, &fbits, sizeof(fbits));
}

bool
advk_hash_graphics_shaders_key(struct advk_device *dev,
                               VkPipelineCreateFlags2KHR flags,
                               const VkPipelineShaderStageCreateInfo *vs_si,
                               const uint8_t *vs_blob_hash,
                               const VkPipelineShaderStageCreateInfo *fs_si,
                               const uint8_t *fs_blob_hash,
                               const struct vk_pipeline_layout *layout,
                               const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                               uint32_t push_constant_size,
                               bool is_multiview,
                               uint8_t out_key[BLAKE3_OUT_LEN])
{
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   const uint8_t tag = 0x47; /* 'G' */
   _mesa_blake3_update(&ctx, &tag, 1);
   VkPipelineCreateFlags2KHR rel_flags =
      flags & VK_PIPELINE_CREATE_2_VIEW_INDEX_FROM_DEVICE_INDEX_BIT_KHR;
   _mesa_blake3_update(&ctx, &rel_flags, sizeof(rel_flags));

   uint8_t vs_kind = vs_si ? 1u : (vs_blob_hash ? 2u : 0u);
   _mesa_blake3_update(&ctx, &vs_kind, 1);
   if (vs_si)
      advk_hash_shader_stage_info(&ctx, vs_si);
   else if (vs_blob_hash)
      _mesa_blake3_update(&ctx, vs_blob_hash, BLAKE3_OUT_LEN);
   else
      return false;

   uint8_t fs_kind = fs_si ? 1u : (fs_blob_hash ? 2u : 0u);
   _mesa_blake3_update(&ctx, &fs_kind, 1);
   if (fs_si)
      advk_hash_shader_stage_info(&ctx, fs_si);
   else if (fs_blob_hash)
      _mesa_blake3_update(&ctx, fs_blob_hash, BLAKE3_OUT_LEN);

   if (!advk_hash_layout_for_shader_cache(&ctx, layout))
      return false;

   _mesa_blake3_update(&ctx, dynamic_slot_base, ADVK_MAX_SETS * sizeof(uint32_t));
   _mesa_blake3_update(&ctx, &push_constant_size, sizeof(push_constant_size));
   uint8_t mv = is_multiview ? 1u : 0u;
   _mesa_blake3_update(&ctx, &mv, 1);
   advk_hash_device_compile_flags(&ctx, dev);
   _mesa_blake3_final(&ctx, out_key);
   return true;
}

static bool
advk_hash_compute_shader_key(struct advk_device *dev,
                             VkPipelineCreateFlags2KHR flags,
                             const VkPipelineShaderStageCreateInfo *cs_si,
                             const struct vk_pipeline_layout *layout,
                             const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                             uint32_t push_constant_size,
                             uint8_t out_key[BLAKE3_OUT_LEN])
{
   if (!cs_si)
      return false;
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   const uint8_t tag = 0x43; /* 'C' */
   _mesa_blake3_update(&ctx, &tag, 1);
   VkPipelineCreateFlags2KHR rel_flags =
      flags & VK_PIPELINE_CREATE_2_VIEW_INDEX_FROM_DEVICE_INDEX_BIT_KHR;
   _mesa_blake3_update(&ctx, &rel_flags, sizeof(rel_flags));
   advk_hash_shader_stage_info(&ctx, cs_si);
   if (!advk_hash_layout_for_shader_cache(&ctx, layout))
      return false;
   _mesa_blake3_update(&ctx, dynamic_slot_base, ADVK_MAX_SETS * sizeof(uint32_t));
   _mesa_blake3_update(&ctx, &push_constant_size, sizeof(push_constant_size));
   advk_hash_device_compile_flags(&ctx, dev);
   _mesa_blake3_final(&ctx, out_key);
   return true;
}

static void
advk_hash_pipeline_layout(struct mesa_blake3 *ctx, VkPipelineLayout _layout)
{
   VK_FROM_HANDLE(vk_pipeline_layout, layout, _layout);
   if (!layout)
      return;
   _mesa_blake3_update(ctx, &layout->set_count, sizeof(layout->set_count));
   _mesa_blake3_update(ctx, &layout->push_range_count, sizeof(layout->push_range_count));
   if (layout->push_range_count > 0) {
      _mesa_blake3_update(ctx, layout->push_ranges,
                          layout->push_range_count * sizeof(layout->push_ranges[0]));
   }
   for (uint32_t s = 0; s < layout->set_count; s++) {
      struct advk_descriptor_set_layout *sl = advk_get_set_layout(layout, s);
      if (!sl)
         continue;
      _mesa_blake3_update(ctx, &sl->binding_count, sizeof(sl->binding_count));
      _mesa_blake3_update(ctx, &sl->dynamic_slot_count, sizeof(sl->dynamic_slot_count));
      if (sl->binding_count > 0 && sl->bindings)
         _mesa_blake3_update(ctx, sl->bindings, sl->binding_count * sizeof(sl->bindings[0]));
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPipelineKeyKHR(VkDevice _device,
                       const VkPipelineCreateInfoKHR *pPipelineCreateInfo,
                       VkPipelineBinaryKeyKHR *pPipelineKey)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   memset(pPipelineKey->key, 0, sizeof(pPipelineKey->key));

   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "ADVK-PBIN-V1", 12);
   _mesa_blake3_update(&ctx, dev->pdev->cache_uuid, sizeof(dev->pdev->cache_uuid));
   _mesa_blake3_update(&ctx, &dev->pdev->dev_id.chip_id, sizeof(dev->pdev->dev_id.chip_id));

   if (pPipelineCreateInfo && pPipelineCreateInfo->pNext) {
      const VkBaseInStructure *next =
         static_cast<const VkBaseInStructure *>(pPipelineCreateInfo->pNext);
      if (next->sType == VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO) {
         const auto *ci = reinterpret_cast<const VkComputePipelineCreateInfo *>(next);
         VkPipelineCreateFlags2KHR flags = vk_compute_pipeline_create_flags(ci);
         _mesa_blake3_update(&ctx, &flags, sizeof(flags));
         advk_hash_shader_stage_info(&ctx, &ci->stage);
         advk_hash_pipeline_layout(&ctx, ci->layout);
      } else if (next->sType == VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO) {
         const auto *ci = reinterpret_cast<const VkGraphicsPipelineCreateInfo *>(next);
         VkPipelineCreateFlags2KHR flags = vk_graphics_pipeline_create_flags(ci);
         _mesa_blake3_update(&ctx, &flags, sizeof(flags));
         for (uint32_t s = 0; s < ci->stageCount; s++)
            advk_hash_shader_stage_info(&ctx, &ci->pStages[s]);
         advk_hash_pipeline_layout(&ctx, ci->layout);
         if (ci->pMultisampleState)
            _mesa_blake3_update(&ctx, ci->pMultisampleState, sizeof(*ci->pMultisampleState));
         if (ci->pRasterizationState)
            _mesa_blake3_update(&ctx, ci->pRasterizationState, sizeof(*ci->pRasterizationState));
         if (ci->pDepthStencilState)
            _mesa_blake3_update(&ctx, ci->pDepthStencilState, sizeof(*ci->pDepthStencilState));
         if (ci->pColorBlendState) {
            _mesa_blake3_update(&ctx, &ci->pColorBlendState->attachmentCount, sizeof(uint32_t));
            if (ci->pColorBlendState->attachmentCount > 0 && ci->pColorBlendState->pAttachments) {
               _mesa_blake3_update(&ctx, ci->pColorBlendState->pAttachments,
                                   ci->pColorBlendState->attachmentCount *
                                   sizeof(VkPipelineColorBlendAttachmentState));
            }
         }
         const VkPipelineRenderingCreateInfo *rci =
            vk_find_struct_const(ci->pNext, PIPELINE_RENDERING_CREATE_INFO);
         if (rci) {
            _mesa_blake3_update(&ctx, &rci->viewMask, sizeof(rci->viewMask));
            _mesa_blake3_update(&ctx, &rci->colorAttachmentCount, sizeof(rci->colorAttachmentCount));
            if (rci->colorAttachmentCount > 0 && rci->pColorAttachmentFormats) {
               _mesa_blake3_update(&ctx, rci->pColorAttachmentFormats,
                                   rci->colorAttachmentCount * sizeof(VkFormat));
            }
            _mesa_blake3_update(&ctx, &rci->depthAttachmentFormat, sizeof(VkFormat));
            _mesa_blake3_update(&ctx, &rci->stencilAttachmentFormat, sizeof(VkFormat));
         }
         const VkGraphicsPipelineLibraryCreateInfoEXT *gpl_ci =
            vk_find_struct_const(ci->pNext, GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
         if (gpl_ci)
            _mesa_blake3_update(&ctx, &gpl_ci->flags, sizeof(gpl_ci->flags));
         const VkPipelineLibraryCreateInfoKHR *lib_info =
            vk_find_struct_const(ci->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
         if (lib_info && lib_info->libraryCount > 0 && lib_info->pLibraries) {
            _mesa_blake3_update(&ctx, &lib_info->libraryCount, sizeof(lib_info->libraryCount));
            for (uint32_t l = 0; l < lib_info->libraryCount; l++) {
               VK_FROM_HANDLE(advk_pipeline, lib, lib_info->pLibraries[l]);
               if (lib)
                  _mesa_blake3_update(&ctx, lib->pipeline_uuid, sizeof(lib->pipeline_uuid));
            }
         }
      }
   }

   _mesa_blake3_final(&ctx, pPipelineKey->key);
   pPipelineKey->keySize = BLAKE3_OUT_LEN;
   return VK_SUCCESS;
}

static VkResult
advk_create_pbin_obj(struct advk_device *dev,
                     const VkAllocationCallbacks *pAllocator,
                     const uint8_t key[BLAKE3_OUT_LEN],
                     void *data,
                     size_t size,
                     struct advk_pipeline_binary **out)
{
   struct advk_pipeline_binary *pbin = static_cast<struct advk_pipeline_binary *>(
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*pbin), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
   if (!pbin)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &pbin->base, VK_OBJECT_TYPE_PIPELINE_BINARY_KHR);
   memcpy(pbin->key, key, BLAKE3_OUT_LEN);
   pbin->data = data;
   pbin->size = size;
   *out = pbin;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreatePipelineBinariesKHR(VkDevice _device,
                               const VkPipelineBinaryCreateInfoKHR *pCreateInfo,
                               const VkAllocationCallbacks *pAllocator,
                               VkPipelineBinaryHandlesInfoKHR *pBinaries)
{
   VK_FROM_HANDLE(advk_device, dev, _device);

   if (pCreateInfo->pKeysAndDataInfo) {
      const VkPipelineBinaryKeysAndDataKHR *kd = pCreateInfo->pKeysAndDataInfo;
      if (!pBinaries->pPipelineBinaries) {
         pBinaries->pipelineBinaryCount = kd->binaryCount;
         return VK_SUCCESS;
      }
      uint32_t to_write = MIN2(pBinaries->pipelineBinaryCount, kd->binaryCount);
      for (uint32_t i = 0; i < pBinaries->pipelineBinaryCount; i++)
         pBinaries->pPipelineBinaries[i] = VK_NULL_HANDLE;
      for (uint32_t i = 0; i < to_write; i++) {
         const VkPipelineBinaryDataKHR *d = &kd->pPipelineBinaryData[i];
         const VkPipelineBinaryKeyKHR *k = &kd->pPipelineBinaryKeys[i];
         void *copy = d->dataSize > 0 ? malloc(d->dataSize) : NULL;
         if (d->dataSize > 0 && !copy)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         if (copy)
            memcpy(copy, d->pData, d->dataSize);
         uint8_t key32[BLAKE3_OUT_LEN] = {};
         memcpy(key32, k->key, MIN2(k->keySize, (uint32_t)BLAKE3_OUT_LEN));
         struct advk_pipeline_binary *pbin = NULL;
         VkResult r = advk_create_pbin_obj(dev, pAllocator, key32, copy, d->dataSize, &pbin);
         if (r != VK_SUCCESS) {
            free(copy);
            return r;
         }
         pBinaries->pPipelineBinaries[i] = advk_pipeline_binary_to_handle(pbin);
      }
      VkResult res = (pBinaries->pipelineBinaryCount < kd->binaryCount) ? VK_INCOMPLETE : VK_SUCCESS;
      pBinaries->pipelineBinaryCount = to_write;
      return res;
   }

   if (pCreateInfo->pipeline) {
      VK_FROM_HANDLE(advk_pipeline, pipe, pCreateInfo->pipeline);
      uint32_t count = (pipe && (pipe->is_library || pipe->cs || pipe->vs || pipe->fs)) ? 1u : 0u;
      if (!pBinaries->pPipelineBinaries) {
         pBinaries->pipelineBinaryCount = count;
         return VK_SUCCESS;
      }
      for (uint32_t i = 0; i < pBinaries->pipelineBinaryCount; i++)
         pBinaries->pPipelineBinaries[i] = VK_NULL_HANDLE;
      if (count == 0) {
         pBinaries->pipelineBinaryCount = 0;
         return VK_SUCCESS;
      }
      if (pBinaries->pipelineBinaryCount < 1) {
         pBinaries->pipelineBinaryCount = 0;
         return VK_INCOMPLETE;
      }

      struct blob blob;
      blob_init(&blob);
      blob_write_uint32(&blob, ADVK_PBIN_MAGIC);
      blob_write_uint32(&blob, ADVK_PBIN_VERSION);
      blob_write_uint64(&blob, dev->pdev->dev_id.chip_id);
      blob_write_uint32(&blob, (uint32_t)pipe->bind_point);
      blob_write_uint32(&blob, pipe->push_constant_size);
      blob_write_uint32(&blob, pipe->total_dynamic_slots);
      blob_write_bytes(&blob, pipe->dynamic_slot_base, sizeof(pipe->dynamic_slot_base));
      uint32_t mask = (pipe->cs ? 0x1u : 0u) | (pipe->vs ? 0x2u : 0u) |
                      (pipe->bs ? 0x4u : 0u) | (pipe->fs ? 0x8u : 0u) |
                      (pipe->is_library ? 0x10u : 0u) |
                      ((pipe->is_library && pipe->vs_nir_blob) ? 0x20u : 0u) |
                      ((pipe->is_library && pipe->fs_nir_blob) ? 0x40u : 0u);
      blob_write_uint32(&blob, mask);
      if (pipe->cs) advk_shader_serialize(dev, pipe->cs, &blob);
      if (pipe->vs) advk_shader_serialize(dev, pipe->vs, &blob);
      if (pipe->bs) advk_shader_serialize(dev, pipe->bs, &blob);
      if (pipe->fs) advk_shader_serialize(dev, pipe->fs, &blob);
      if (mask & 0x10u) {
         blob_write_uint32(&blob, pipe->lib_flags);
         blob_write_uint32(&blob, pipe->has_feedback_loop ? 1u : 0u);
         if (mask & 0x20u) {
            blob_write_uint32(&blob, (uint32_t)pipe->vs_nir_blob_size);
            blob_write_bytes(&blob, pipe->vs_nir_blob, pipe->vs_nir_blob_size);
         }
         if (mask & 0x40u) {
            blob_write_uint32(&blob, (uint32_t)pipe->fs_nir_blob_size);
            blob_write_bytes(&blob, pipe->fs_nir_blob, pipe->fs_nir_blob_size);
         }
      }

      void *data = NULL;
      size_t data_size = 0;
      blob_finish_get_buffer(&blob, &data, &data_size);

      uint8_t key[BLAKE3_OUT_LEN];
      struct mesa_blake3 bctx;
      _mesa_blake3_init(&bctx);
      _mesa_blake3_update(&bctx, dev->pdev->cache_uuid, sizeof(dev->pdev->cache_uuid));
      _mesa_blake3_update(&bctx, data, data_size);
      _mesa_blake3_final(&bctx, key);

      struct advk_pipeline_binary *pbin = NULL;
      VkResult r = advk_create_pbin_obj(dev, pAllocator, key, data, data_size, &pbin);
      if (r != VK_SUCCESS) {
         free(data);
         return r;
      }
      pBinaries->pPipelineBinaries[0] = advk_pipeline_binary_to_handle(pbin);
      pBinaries->pipelineBinaryCount = 1;
      return VK_SUCCESS;
   }

   /* Internal cache lookup (pPipelineCreateInfo != NULL): internal cache is not
    * advertised (`pipelineBinaryInternalCache = false`), so report missing. */
   pBinaries->pipelineBinaryCount = 0;
   return VK_PIPELINE_BINARY_MISSING_KHR;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyPipelineBinaryKHR(VkDevice _device,
                              VkPipelineBinaryKHR pipelineBinary,
                              const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_pipeline_binary, pbin, pipelineBinary);
   if (!pbin)
      return;
   free(pbin->data);
   vk_object_base_finish(&pbin->base);
   vk_free2(&dev->vk.alloc, pAllocator, pbin);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPipelineBinaryDataKHR(VkDevice _device,
                              const VkPipelineBinaryDataInfoKHR *pInfo,
                              VkPipelineBinaryKeyKHR *pPipelineBinaryKey,
                              size_t *pPipelineBinaryDataSize,
                              void *pPipelineBinaryData)
{
   (void)_device;
   VK_FROM_HANDLE(advk_pipeline_binary, pbin, pInfo->pipelineBinary);
   memcpy(pPipelineBinaryKey->key, pbin->key, BLAKE3_OUT_LEN);
   pPipelineBinaryKey->keySize = BLAKE3_OUT_LEN;

   if (!pPipelineBinaryData) {
      *pPipelineBinaryDataSize = pbin->size;
      return VK_SUCCESS;
   }
   if (*pPipelineBinaryDataSize < pbin->size) {
      *pPipelineBinaryDataSize = pbin->size;
      return VK_ERROR_NOT_ENOUGH_SPACE_KHR;
   }
   if (pbin->size > 0 && pbin->data)
      memcpy(pPipelineBinaryData, pbin->data, pbin->size);
   *pPipelineBinaryDataSize = pbin->size;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_ReleaseCapturedPipelineDataKHR(VkDevice _device,
                                    const VkReleaseCapturedPipelineDataInfoKHR *pInfo,
                                    const VkAllocationCallbacks *pAllocator)
{
   (void)_device;
   (void)pAllocator;
   if (pInfo && pInfo->pipeline) {
      VK_FROM_HANDLE(advk_pipeline, pipe, pInfo->pipeline);
      if (pipe)
         pipe->captured_data = false;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateComputePipelines(VkDevice _device,
                            VkPipelineCache pipelineCache,
                            uint32_t createInfoCount,
                            const VkComputePipelineCreateInfo *pCreateInfos,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VkResult final_res = VK_SUCCESS;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkComputePipelineCreateInfo *ci = &pCreateInfos[i];
      VK_FROM_HANDLE(vk_pipeline_layout, layout, ci->layout);
      VkPipelineCreateFlags2KHR flags = vk_compute_pipeline_create_flags(ci);
      const VkPipelineBinaryInfoKHR *bin_info =
         vk_find_struct_const(ci->pNext, PIPELINE_BINARY_INFO_KHR);
      bool has_binary = bin_info && bin_info->binaryCount > 0;

      const VkPipelineCreationFeedbackCreateInfo *fb =
         vk_find_struct_const(ci->pNext, PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
      int64_t t0 = fb ? os_time_get_nano() : 0;

      struct advk_pipeline *pipe = static_cast<struct advk_pipeline *>(
         vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipe),
                          VK_OBJECT_TYPE_PIPELINE));
      if (!pipe) {
         pPipelines[i] = VK_NULL_HANDLE;
         final_res = VK_ERROR_OUT_OF_HOST_MEMORY;
         continue;
      }

      pipe->bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
      pipe->captured_data = (flags & VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR) != 0;
      pipe->push_constant_size = advk_compute_push_constant_size(layout);
      pipe->total_dynamic_slots =
         advk_compute_dynamic_slot_layout(layout, pipe->dynamic_slot_base);

      VkResult res;
      bool app_cache_hit = false;
      if (has_binary) {
         res = advk_pipeline_import_binary(dev, pipe, bin_info);
      } else {
         uint8_t cache_key[BLAKE3_OUT_LEN];
         bool can_cache = advk_hash_compute_shader_key(
            dev, flags, &ci->stage, layout,
            pipe->dynamic_slot_base, pipe->push_constant_size, cache_key);
         bool cache_hit = false;
         if (can_cache &&
             advk_shader_cache_lookup(dev, cache_key, &pipe->cs, NULL, NULL, NULL)) {
            cache_hit = true;
            if (pipelineCache != VK_NULL_HANDLE) {
               app_cache_hit = true;
               advk_vk_pipeline_cache_insert(dev, pipelineCache, cache_key,
                                             pipe->cs, NULL, NULL, NULL);
            }
         } else if (can_cache &&
                    advk_vk_pipeline_cache_lookup(dev, pipelineCache, cache_key,
                                                  &pipe->cs, NULL, NULL, NULL)) {
            cache_hit = true;
            app_cache_hit = true;
            advk_shader_cache_insert(dev, cache_key, pipe->cs, NULL, NULL, NULL);
         }

         if (cache_hit) {
            res = VK_SUCCESS;
         } else if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
            res = VK_PIPELINE_COMPILE_REQUIRED;
         } else {
            res = advk_compile_stage(
               dev, flags, &ci->stage, layout,
               pipe->dynamic_slot_base, pipe->push_constant_size, &pipe->cs);
            if (res == VK_SUCCESS && pipe->cs) {
               if (can_cache) {
                  advk_shader_cache_insert(dev, cache_key, pipe->cs, NULL, NULL, NULL);
                  advk_vk_pipeline_cache_insert(dev, pipelineCache, cache_key,
                                                pipe->cs, NULL, NULL, NULL);
               }
               if (pipe->cs->variant && pipe->cs->variant->info.size >= 8192u)
                  advk_trim_host_memory();
            }
         }
      }
      if (res != VK_SUCCESS) {
         if (res == VK_PIPELINE_COMPILE_REQUIRED && fb && fb->pPipelineCreationFeedback) {
            fb->pPipelineCreationFeedback->flags = 0;
            fb->pPipelineCreationFeedback->duration = 0;
         }
         advk_DestroyPipeline(_device, advk_pipeline_to_handle(pipe), pAllocator);
         pPipelines[i] = VK_NULL_HANDLE;
         if (final_res == VK_SUCCESS)
            final_res = res;
         if (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) {
            for (uint32_t j = i + 1; j < createInfoCount; j++)
               pPipelines[j] = VK_NULL_HANDLE;
            break;
         }
         continue;
      }

      if (fb) {
         uint64_t dur = (uint64_t)MAX2(os_time_get_nano() - t0, INT64_C(0));
         VkPipelineCreationFeedbackFlags fb_flags =
            VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT |
            (app_cache_hit ? VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT : 0u);
         if (fb->pPipelineCreationFeedback) {
            fb->pPipelineCreationFeedback->flags = fb_flags;
            fb->pPipelineCreationFeedback->duration = dur;
         }
         for (uint32_t s = 0; s < fb->pipelineStageCreationFeedbackCount; s++) {
            fb->pPipelineStageCreationFeedbacks[s].flags = fb_flags;
            fb->pPipelineStageCreationFeedbacks[s].duration = dur;
         }
      }

      advk_compute_pipeline_uuid(pipe);
      pPipelines[i] = advk_pipeline_to_handle(pipe);
   }

   return final_res;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyPipeline(VkDevice _device,
                     VkPipeline _pipeline,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_pipeline, pipe, _pipeline);
   if (!pipe)
      return;

   if (pipe->saved_state_alloc)
      vk_free2(&dev->vk.alloc, pAllocator, pipe->saved_state_alloc);
   free(pipe->vs_nir_blob);
   free(pipe->fs_nir_blob);
   if (pipe->saved_layout)
      vk_pipeline_layout_unref(&dev->vk, pipe->saved_layout);
   advk_shader_destroy(dev, pipe->cs);
   advk_shader_destroy(dev, pipe->bs);
   advk_shader_destroy(dev, pipe->vs);
   advk_shader_destroy(dev, pipe->fs);
   vk_object_free(&dev->vk, pAllocator, pipe);
}
