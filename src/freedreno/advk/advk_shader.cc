/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Shader Compilation & Pipeline Builder.
 * Compiles SPIR-V -> NIR -> ADVK Bindless Lowering -> Rust IR-Next directly.
 * ZERO Turnip code, ZERO libfreedreno_ir3 fallback!
 */

#include "advk_private.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"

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
                     bool *out_has_ycbcr = NULL)
{
   struct advk_descriptor_set_layout *sl = advk_get_set_layout(ctx->layout, set);
   if (!sl || binding >= sl->binding_count)
      return false;
   const struct advk_desc_binding *b = &sl->bindings[binding];
   *out_type = b->type;
   *out_stride_slots = MAX2(1u, b->stride_dwords / ADVK_DESC_STRIDE_DWORDS);
   if (out_has_ycbcr)
      *out_has_ycbcr = b->has_ycbcr_samplers;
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
                           uint32_t sub_slot)
{
   nir_def *idx;
   if (!array_idx) {
      idx = nir_imm_int(b, base_slot + sub_slot);
   } else if (nir_src_is_const(nir_src_for_ssa(array_idx))) {
      uint32_t c = nir_src_as_uint(nir_src_for_ssa(array_idx));
      idx = nir_imm_int(b, base_slot + c * stride_slots + sub_slot);
   } else {
      idx = array_idx;
      if (stride_slots != 1)
         idx = nir_imul_imm(b, idx, stride_slots);
      if (base_slot + sub_slot != 0)
         idx = nir_iadd_imm(b, idx, base_slot + sub_slot);
   }
   return nir_bindless_resource_ir3(b, 32, idx, .desc_set = hw_set);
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
         if (var && advk_resolve_binding(ctx, var->data.descriptor_set, var->data.binding,
                                         &hw_set, &base_slot, &stride_slots, &dtype, &has_ycbcr)) {
            uint32_t sub = has_ycbcr ? MIN2(plane, 2u) : 0u;
            nir_def *h = advk_build_bindless_handle(b, hw_set, base_slot, stride_slots, arr, sub);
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
         if (var && advk_resolve_binding(ctx, var->data.descriptor_set, var->data.binding,
                                         &hw_set, &base_slot, &stride_slots, &dtype, &has_ycbcr)) {
            uint32_t sub = (dtype == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                              ? (has_ycbcr ? 3u : 1u) : 0u;
            nir_def *h = advk_build_bindless_handle(b, hw_set, base_slot, stride_slots, arr, sub);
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
      if (!advk_resolve_binding(ctx, set, binding, &hw_set, &base_slot, &stride_slots, &dtype)) {
         hw_set = set;
         base_slot = binding;
         stride_slots = 1;
      }
      nir_def *h = advk_build_bindless_handle(b, hw_set, base_slot, stride_slots,
                                              intr->src[0].ssa, 0);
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
      if (var && advk_resolve_binding(ctx, var->data.descriptor_set, var->data.binding,
                                      &hw_set, &base_slot, &stride_slots, &dtype)) {
         nir_def *h = advk_build_bindless_handle(b, hw_set, base_slot, stride_slots, arr, 0);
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
   opts.phys_ssbo_addr_format = nir_address_format_64bit_global;
   opts.push_const_addr_format = nir_address_format_32bit_offset;
   opts.shared_addr_format = nir_address_format_32bit_offset;
   opts.constant_addr_format = nir_address_format_32bit_offset;
   opts.min_ubo_alignment = 64;
   opts.min_ssbo_alignment = 4;
   return opts;
}

void
advk_shader_destroy(struct advk_device *dev, struct advk_shader *shader)
{
   if (!shader)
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
advk_run_nir_opt_loop(nir_shader *nir)
{
   bool loop_progress;
   unsigned loop_iter = 0;
   do {
      loop_progress = false;
      NIR_PASS(loop_progress, nir, nir_opt_copy_prop);
      NIR_PASS(loop_progress, nir, nir_opt_constant_folding);
      NIR_PASS(loop_progress, nir, nir_opt_algebraic);
      NIR_PASS(loop_progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(loop_progress, nir, nir_opt_dead_cf);
      NIR_PASS(loop_progress, nir, nir_opt_remove_phis);
      static const nir_opt_peephole_select_options peep_opts = {
         .limit = 8,
         .indirect_load_ok = false,
         .expensive_alu_ok = true,
         .discard_ok = false,
      };
      NIR_PASS(loop_progress, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(loop_progress, nir, nir_opt_cse);
      NIR_PASS(loop_progress, nir, nir_opt_undef);
      NIR_PASS(loop_progress, nir, nir_opt_dce);
      NIR_PASS(loop_progress, nir, nir_opt_loop_unroll);
      loop_iter++;
   } while (loop_progress && loop_iter < 8);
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

   *out_nir = nir;
   return VK_SUCCESS;
}

static VkResult
advk_lower_and_compile_nir(struct advk_device *dev,
                           nir_shader *nir,
                           const struct vk_pipeline_layout *layout,
                           const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                           uint32_t push_constant_size,
                           struct advk_shader **out_shader,
                           bool binning_pass,
                           struct advk_shader *nonbinning_vs,
                           bool is_multiview = false)
{
   struct advk_physical_device *pdev = dev->pdev;

   uint32_t vs_int_input_mask = 0;

   /* Lower graphics stage I/O variables to load_input / load_interpolated_input /
    * store_output with exact io_semantics.location expected by IR-Next. */
   if (nir->info.stage == MESA_SHADER_VERTEX ||
       nir->info.stage == MESA_SHADER_FRAGMENT) {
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
            nir_address_format_64bit_global);

   advk_run_nir_opt_loop(nir);
   NIR_PASS(_, nir, nir_opt_shrink_vectors, false);
   NIR_PASS(_, nir, nir_opt_dce);

   struct advk_shader *shader = static_cast<struct advk_shader *>(
      vk_zalloc(&dev->vk.alloc, sizeof(*shader), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
   if (!shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   shader->stage = nir->info.stage;
   shader->vs_int_input_mask = vs_int_input_mask;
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
      nir_var_mem_ubo | nir_var_mem_push_const | nir_var_mem_global |
      (strict_ssbo_robust ? 0 : nir_var_mem_ssbo));
   const nir_load_store_vectorize_options vec_opts = {
      .callback = advk_should_vectorize_mem,
      .modes = vec_modes,
      .robust_modes = static_cast<nir_variable_mode>(
         (dev->vk.enabled_features.robustBufferAccess || strict_ssbo_robust)
            ? (nir_var_mem_ubo | nir_var_mem_ssbo) : 0),
   };
   bool vec_progress = false;
   NIR_PASS(vec_progress, nir, nir_opt_load_store_vectorize, &vec_opts);
   if (vec_progress) {
      advk_run_nir_opt_loop(nir);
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
   if (nir->info.max_subgroup_size && nir->info.max_subgroup_size <= base_sg)
      ws_opt = IR3_SINGLE_ONLY;
   else if (nir->info.min_subgroup_size && nir->info.min_subgroup_size > base_sg)
      ws_opt = IR3_DOUBLE_ONLY;
   ir3_opts.api_wavesize = ws_opt;
   ir3_opts.real_wavesize = ws_opt;
   ir3_opts.push_consts_type = pc_type;
   ir3_opts.push_consts_base = 0;
   ir3_opts.push_consts_dwords = used_push_dwords;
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
advk_compile_graphics_nirs(struct advk_device *dev,
                           nir_shader *vs_nir_in,
                           nir_shader *fs_nir_in,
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

   if (!vs_nir_in)
      return VK_ERROR_UNKNOWN;

   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   nir_shader *vs_nir = nir_shader_clone(mem_ctx, vs_nir_in);
   nir_shader *fs_nir = fs_nir_in ? nir_shader_clone(mem_ctx, fs_nir_in) : NULL;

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
   }

   /* Clone linked VS NIR before lowering so Binning VS skips duplicate SPIR-V parsing! */
   nir_shader *bs_nir = NULL;
   if (!(dev->instance->debug_flags & ADVK_DEBUG_NOBIN))
      bs_nir = nir_shader_clone(mem_ctx, vs_nir);

   VkResult res = advk_lower_and_compile_nir(dev, vs_nir, layout, dynamic_slot_base,
                                             push_constant_size, out_vs, false, NULL, is_multiview);
   if (res == VK_SUCCESS && bs_nir) {
      struct advk_shader *bs = NULL;
      if (advk_lower_and_compile_nir(dev, bs_nir, layout, dynamic_slot_base,
                                     push_constant_size, &bs, true, *out_vs, is_multiview) == VK_SUCCESS) {
         *out_bs = bs;
      }
   }
   if (res == VK_SUCCESS && fs_nir) {
      res = advk_lower_and_compile_nir(dev, fs_nir, layout, dynamic_slot_base,
                                       push_constant_size, out_fs, false, NULL, is_multiview);
   }

   if (res != VK_SUCCESS) {
      advk_shader_destroy(dev, *out_bs);
      advk_shader_destroy(dev, *out_vs);
      advk_shader_destroy(dev, *out_fs);
      *out_vs = *out_bs = *out_fs = NULL;
   }

   ralloc_free(mem_ctx);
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
   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   nir_shader *vs_nir = NULL;
   nir_shader *fs_nir = NULL;
   VkResult res = advk_parse_stage_to_nir(dev, pipeline_flags, vs_info, mem_ctx, &vs_nir);
   if (res == VK_SUCCESS && fs_info)
      res = advk_parse_stage_to_nir(dev, pipeline_flags, fs_info, mem_ctx, &fs_nir);
   if (res == VK_SUCCESS) {
      res = advk_compile_graphics_nirs(dev, vs_nir, fs_nir, layout,
                                       dynamic_slot_base, push_constant_size,
                                       out_vs, out_bs, out_fs, is_multiview);
   }
   ralloc_free(mem_ctx);
   return res;
}

void
advk_compute_pipeline_uuid(struct advk_pipeline *pipe)
{
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &pipe->bind_point, sizeof(pipe->bind_point));
   auto hash_shader = [&](struct advk_shader *sh) {
      if (sh && sh->variant && sh->variant->bin && sh->variant->info.size > 0) {
         _mesa_blake3_update(&ctx, &sh->stage, sizeof(sh->stage));
         _mesa_blake3_update(&ctx, sh->variant->bin, sh->variant->info.size);
      }
   };
   hash_shader(pipe->cs);
   hash_shader(pipe->vs);
   hash_shader(pipe->fs);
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

      const VkPipelineCreationFeedbackCreateInfo *fb =
         vk_find_struct_const(ci->pNext, PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
      int64_t t0 = fb ? os_time_get_nano() : 0;

      if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
         if (fb && fb->pPipelineCreationFeedback) {
            fb->pPipelineCreationFeedback->flags = 0;
            fb->pPipelineCreationFeedback->duration = 0;
         }
         pPipelines[i] = VK_NULL_HANDLE;
         if (final_res == VK_SUCCESS)
            final_res = VK_PIPELINE_COMPILE_REQUIRED;
         if (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) {
            for (uint32_t j = i + 1; j < createInfoCount; j++)
               pPipelines[j] = VK_NULL_HANDLE;
            break;
         }
         continue;
      }

      struct advk_pipeline *pipe = static_cast<struct advk_pipeline *>(
         vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipe),
                          VK_OBJECT_TYPE_PIPELINE));
      if (!pipe) {
         pPipelines[i] = VK_NULL_HANDLE;
         final_res = VK_ERROR_OUT_OF_HOST_MEMORY;
         continue;
      }

      pipe->bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
      pipe->push_constant_size = advk_compute_push_constant_size(layout);
      pipe->total_dynamic_slots =
         advk_compute_dynamic_slot_layout(layout, pipe->dynamic_slot_base);

      VkResult res = advk_compile_stage(
         dev, flags, &ci->stage, layout,
         pipe->dynamic_slot_base, pipe->push_constant_size, &pipe->cs);
      if (res != VK_SUCCESS) {
         vk_object_free(&dev->vk, pAllocator, pipe);
         pPipelines[i] = VK_NULL_HANDLE;
         final_res = res;
         continue;
      }

      if (fb) {
         uint64_t dur = (uint64_t)MAX2(os_time_get_nano() - t0, INT64_C(0));
         if (fb->pPipelineCreationFeedback) {
            fb->pPipelineCreationFeedback->flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
            fb->pPipelineCreationFeedback->duration = dur;
         }
         for (uint32_t s = 0; s < fb->pipelineStageCreationFeedbackCount; s++) {
            fb->pPipelineStageCreationFeedbacks[s].flags =
               VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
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
   if (pipe->nir_mem_ctx)
      ralloc_free(pipe->nir_mem_ctx);
   if (pipe->saved_layout)
      vk_pipeline_layout_unref(&dev->vk, pipe->saved_layout);
   advk_shader_destroy(dev, pipe->cs);
   advk_shader_destroy(dev, pipe->bs);
   advk_shader_destroy(dev, pipe->vs);
   advk_shader_destroy(dev, pipe->fs);
   vk_object_free(&dev->vk, pAllocator, pipe);
}
