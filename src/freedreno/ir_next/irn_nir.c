/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * IR-Next independent NIR preparation and C runtime bridge for Adreno A7xx/A8xx.
 * Intentionally calls ONLY core Mesa NIR passes (never legacy ir3_nir_*).
 */

#include <errno.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "util/log.h"
#include "util/ralloc.h"

#include "irn_bindings.h"

static bool
irn_atomic_supported(const nir_instr *instr, const void *data)
{
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   /* Adreno A7xx/A8xx hardware only supports 64-bit cmpxchg/xchg atomics;
    * lower 64-bit arithmetic atomics and float atomics into CAS loops in NIR. */
   if (intr->def.bit_size == 64)
      return false;

   switch (nir_intrinsic_atomic_op(intr)) {
   case nir_atomic_op_fadd:
   case nir_atomic_op_fmin:
   case nir_atomic_op_fmax:
      return false;
   default:
      return true;
   }
}

static unsigned
irn_lower_bit_size_cb(const nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned bs = alu->def.bit_size;

   /* Adreno A7xx/A8xx ALU operates natively on 16-bit and 32-bit; promote
    * 8-bit arithmetic/logic ALU ops cleanly to 16-bit, while keeping explicit
    * 8-bit conversions/moves/selects/packs intact for native 8-bit I/O. */
   if (bs == 8) {
      switch (alu->op) {
      case nir_op_mov:
      case nir_op_bcsel:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
      case nir_op_u2u8:
      case nir_op_i2i8:
      case nir_op_f2i8:
      case nir_op_f2u8:
      case nir_op_b2i8:
      case nir_op_unpack_32_4x8:
         return 0;
      default:
         return 16;
      }
   }

   /* Bitfield/shift/integer-compare helpers that need 32-bit on A7xx/A8xx. */
   if (bs == 16) {
      switch (alu->op) {
      case nir_op_bit_count:
      case nir_op_bitfield_reverse:
      case nir_op_ufind_msb:
      case nir_op_ifind_msb:
      case nir_op_find_lsb:
      case nir_op_umul_high:
      case nir_op_imul_high:
         return 32;
      default:
         break;
      }
   }

   return 0;
}

static bool
irn_has_function_temp_vars(nir_shader *nir)
{
   nir_function_impl *entry = nir_shader_get_entrypoint(nir);
   return !exec_list_is_empty(&entry->locals);
}

static nir_mem_access_size_align
irn_mem_access_size_align(nir_intrinsic_op intrin,
                          uint8_t bytes,
                          uint8_t bit_size,
                          uint32_t align,
                          uint32_t align_offset,
                          bool offset_is_const,
                          enum gl_access_qualifier access,
                          const void *cb_data)
{
   align = nir_combined_align(align, align_offset);
   assert(util_is_power_of_two_nonzero(align));

   /* Turnip binds 8-bit SSBOs to a dedicated R8_UINT (+1) descriptor with
    * byte-element stride and scalar-only access; non-8-bit SSBOs bind to the
    * raw untyped descriptor. Never cross between the two descriptor formats! */
   if (intrin == nir_intrinsic_load_ssbo || intrin == nir_intrinsic_store_ssbo) {
      if (bit_size == 8) {
         return (nir_mem_access_size_align){
            .num_components = 1,
            .bit_size = 8,
            .align = 1,
            .shift = nir_mem_access_shift_method_scalar,
         };
      }
      if ((bytes & 2) || (align <= 2) || bit_size == 16)
         bit_size = 16;
      else
         bit_size = 32;
      return (nir_mem_access_size_align){
         .num_components = MAX2(1, MIN2(bytes / (bit_size / 8), 4)),
         .bit_size = bit_size,
         .align = bit_size / 8,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }

   if ((bytes & 1) || (align == 1))
      bit_size = 8;
   else if ((bytes & 2) || (align == 2))
      bit_size = 16;
   else if (bit_size >= 32)
      bit_size = 32;

   if (intrin == nir_intrinsic_load_ubo ||
       intrin == nir_intrinsic_load_push_constant)
      bit_size = 32;

   return (nir_mem_access_size_align){
      .num_components = MAX2(1, MIN2(bytes / (bit_size / 8), 4)),
      .bit_size = bit_size,
      .align = bit_size / 8,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static bool
irn_lower_subgroup_id_filter(const nir_instr *instr, const void *unused)
{
   (void)unused;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_load_subgroup_id ||
          op == nir_intrinsic_load_num_subgroups;
}

static nir_def *
irn_lower_subgroup_id_cb(nir_builder *b, nir_instr *instr, void *data)
{
   struct ir3_shader_variant *v = data;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   if (intr->intrinsic == nir_intrinsic_load_subgroup_id) {
      if (b->shader->info.derivative_group == DERIVATIVE_GROUP_QUADS) {
         nir_def *local_size = nir_load_workgroup_size(b);
         nir_def *local_size_x = nir_channel(b, local_size, 0);
         nir_def *local_size_y = nir_channel(b, local_size, 1);
         nir_def *x_shift = nir_bcsel(
            b, nir_ieq_imm(b, nir_iand_imm(b, local_size_x, 3), 0),
            nir_imm_int(b, 2), nir_imm_int(b, 1));
         nir_def *y_shift = nir_bcsel(
            b, nir_ieq_imm(b, nir_iand_imm(b, local_size_y, 3), 0),
            nir_imm_int(b, 2), nir_imm_int(b, 1));
         nir_def *id = nir_load_local_invocation_id(b);
         nir_def *id_x = nir_channel(b, id, 0);
         nir_def *id_y = nir_channel(b, id, 1);
         nir_def *tile_id = nir_iadd(
            b,
            nir_imul24(b, nir_ushr(b, id_y, y_shift),
                       nir_ushr(b, local_size_x, x_shift)),
            nir_ushr(b, id_x, x_shift));
         return nir_ushr(
            b, tile_id,
            nir_isub(b, nir_load_subgroup_id_shift_ir3(b),
                     nir_iadd(b, x_shift, y_shift)));
      }
      v->cs.force_linear_dispatch = true;
      return nir_ushr(b, nir_load_local_invocation_index(b),
                      nir_load_subgroup_id_shift_ir3(b));
   }

   /* nir_intrinsic_load_num_subgroups */
   nir_def *local_size = nir_load_workgroup_size(b);
   nir_def *size = nir_imul24(
      b, nir_channel(b, local_size, 0),
      nir_imul24(b, nir_channel(b, local_size, 1),
                 nir_channel(b, local_size, 2)));
   nir_def *one = nir_imm_int(b, 1);
   return nir_iadd(
      b, one,
      nir_ushr(b, nir_isub(b, size, one), nir_load_subgroup_id_shift_ir3(b)));
}

/* Pass 2 subgroup filter: keep uniform 1/16/32-bit scalar shfl.{xor,up,down,rdown}
 * as native 1-instruction Adreno `shfl`, and lower divergent/8-bit/64-bit ones
 * to `shuffle` -> waterfall loop using `read_first_invocation` + `movs`. */
static bool
irn_subgroups_pass2_filter(const nir_intrinsic_instr *intrin, const void *data)
{
   (void)data;
   switch (intrin->intrinsic) {
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
      if (intrin->def.num_components == 1 &&
          (intrin->def.bit_size == 1 || intrin->def.bit_size == 16 ||
           intrin->def.bit_size == 32) &&
          !intrin->src[1].ssa->divergent) {
         return false;
      }
      return true;
   default:
      return true;
   }
}

/* Scan shader for subgroup intrinsics that require linear workgroup wave
 * partitioning on Adreno A7xx/A8xx (matching Vulkan spec). */
static bool
irn_scan_cs_needs_linear_dispatch(nir_shader *nir)
{
   if (nir->info.derivative_group == DERIVATIVE_GROUP_LINEAR)
      return true;

   if (nir->info.uses_wide_subgroup_intrinsics &&
       nir->info.derivative_group != DERIVATIVE_GROUP_QUADS)
      return true;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_subgroup_invocation:
            case nir_intrinsic_load_subgroup_id:
            case nir_intrinsic_load_num_subgroups:
               if (nir->info.derivative_group != DERIVATIVE_GROUP_QUADS)
                  return true;
               break;
            default:
               break;
            }
         }
      }
   }
   return false;
}

int
irn_nir_prepare_shader(const struct ir3_compiler *compiler,
                       struct nir_shader *nir,
                       struct ir3_shader_variant *v)
{
   if (compiler->gen < 7)
      return -ENOTSUP;

   mesa_shader_stage stage = nir->info.stage;
   if (stage != MESA_SHADER_COMPUTE &&
       stage != MESA_SHADER_VERTEX &&
       stage != MESA_SHADER_FRAGMENT)
      return -ENOTSUP;

   /* Bail cleanly to legacy ir3 for specialized graphics keys not yet in Phase 2. */
   if (stage == MESA_SHADER_VERTEX) {
      if (v->key.has_gs || v->key.tessellation || v->stream_output.num_outputs > 0 ||
          v->key.ucp_enables != 0 || v->key.sw_multiview)
         return -ENOTSUP;
   } else if (stage == MESA_SHADER_FRAGMENT) {
      if (v->key.rasterflat || v->key.msaa || v->fs.uses_fbfetch_output ||
          v->key.force_dual_color_blend || v->key.ucp_enables != 0 ||
          nir->info.fs.uses_sample_shading || nir->info.fs.color_is_dual_source)
         return -ENOTSUP;
   }

   /* Populate stage metadata directly from NIR (zero ir3_nir dependency). */
   if (stage == MESA_SHADER_COMPUTE) {
      v->cs.force_linear_dispatch = irn_scan_cs_needs_linear_dispatch(nir);
      v->cs.round_robin_mode = nir->info.occupancy_bounded_workgroup_fairness;
      v->local_size[0] = nir->info.workgroup_size[0];
      v->local_size[1] = nir->info.workgroup_size[1];
      v->local_size[2] = nir->info.workgroup_size[2];
      v->local_size_variable = nir->info.workgroup_size_variable;
      v->shared_size = nir->info.shared_size;
      v->cs.local_invocation_id = INVALID_REG;
      v->cs.work_group_id = INVALID_REG;
   } else if (stage == MESA_SHADER_FRAGMENT) {
      v->fs.depth_layout = nir->info.fs.depth_layout;
      v->sample_shading = nir->info.fs.uses_sample_shading;
   }

   /* Clean core NIR lowering sequence (keeps pure SSA + 1-bit bools!). */
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   /* Eliminate local temporary arrays: small dynamic arrays become SSA if/else
    * trees; larger dynamic arrays spill cleanly to private scratch (`ldp`/`stp`). */
   if (irn_has_function_temp_vars(nir)) {
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_function_temp, 16);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   }
   if (irn_has_function_temp_vars(nir)) {
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   }

   NIR_PASS(_, nir, nir_lower_system_values);

   if (stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_shader_lower_instructions,
               irn_lower_subgroup_id_filter, irn_lower_subgroup_id_cb, v);

      const nir_lower_compute_system_values_options csv_opts = {
         .has_base_workgroup_id = true,
         .lower_local_invocation_index = true,
         .lower_global_invocation_id = true,
      };
      NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_opts);

      bool has_shared = false;
      nir_foreach_variable_with_modes (var, nir, nir_var_mem_shared) {
         has_shared = true;
         break;
      }
      if (has_shared) {
         NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
                  nir_var_mem_shared, glsl_get_natural_size_align_bytes);
         NIR_PASS(_, nir, nir_lower_explicit_io,
                  nir_var_mem_shared, nir_address_format_32bit_offset);
         v->shared_size = nir->info.shared_size;
      }
   }

   const nir_lower_mem_access_bit_sizes_options mem_bs_opts = {
      .modes = nir_var_mem_constant | nir_var_mem_ubo | nir_var_mem_global |
               nir_var_mem_shared | nir_var_function_temp | nir_var_mem_ssbo,
      .callback = irn_mem_access_size_align,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &mem_bs_opts);

   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32, false);
   NIR_PASS(_, nir, nir_lower_ubo_vec4);

   const nir_lower_idiv_options idiv_opts = {
      .allow_fp16 = false,
      .fp32_udiv_correction = true,
   };
   NIR_PASS(_, nir, nir_lower_idiv, &idiv_opts);

   /* Match Turnip's exact subgroup width so `nir_extract_bits` never reads
    * past the end of a Wave64 ballot (e.g. after `tu_nir_lower_softfloat64`)! */
   unsigned max_sg = nir->info.max_subgroup_size
      ? nir->info.max_subgroup_size
      : (compiler->info->threadsize_base *
         (compiler->info->props.supports_double_threadsize ? 2 : 1));
   uint8_t ballot_comps = (uint8_t)MAX2(1u, DIV_ROUND_UP(max_sg, 32));
   uint8_t api_sg = nir->info.api_subgroup_size;

   /* Stage 1 subgroups: lower reductions/scans, vote_eq, quad_vote, ballot
    * helpers, subgroup masks, inverse_ballot, clustered rotate, scalarize &
    * split 64-bit shuffles. Note: keep lower_boolean_shuffle=false since
    * ballot_components > 1! */
   const nir_lower_subgroups_options subg_opts_1 = {
      .subgroup_size = api_sg,
      .ballot_bit_size = 32,
      .ballot_components = ballot_comps,
      .lower_to_scalar = true,
      .lower_vote_feq = true,
      .lower_vote_ieq = true,
      .lower_vote_bool_eq = true,
      .lower_subgroup_masks = true,
      .lower_inverse_ballot = true,
      .lower_quad_vote = true,
      .lower_reduce = true,
      .lower_partitioned = true,
      .lower_boolean_reduce = true,
      .lower_shuffle_to_32bit = true,
      .lower_rotate_clustered_to_shuffle = true,
   };
   NIR_PASS(_, nir, nir_lower_subgroups, &subg_opts_1);

   /* Stage 2 subgroups: run divergence analysis so uniform relative shuffles
    * & rotates stay native 1-instr Adreno `shfl`, while divergent relative
    * shuffles/rotates and general `shuffle` lower to waterfall loops. */
   nir_divergence_analysis(nir);
   const nir_lower_subgroups_options subg_opts_2 = {
      .filter = irn_subgroups_pass2_filter,
      .subgroup_size = api_sg,
      .ballot_bit_size = 32,
      .ballot_components = ballot_comps,
      .lower_to_scalar = true,
      .lower_subgroup_masks = true,
      .lower_inverse_ballot = true,
      .lower_shuffle_to_32bit = true,
      .lower_relative_shuffle = true,
      .lower_rotate_to_shuffle = true,
      .lower_shuffle = true,
   };
   NIR_PASS(_, nir, nir_lower_subgroups, &subg_opts_2);

   /* Stage 3 subgroups: lower any `shuffle` / `ballot_bit_count_reduce` emitted
    * during Stage 2, then promote `lower_shuffle`'s temp vars back to SSA! */
   const nir_lower_subgroups_options subg_opts_3 = {
      .subgroup_size = api_sg,
      .ballot_bit_size = 32,
      .ballot_components = ballot_comps,
      .lower_to_scalar = true,
      .lower_subgroup_masks = true,
      .lower_inverse_ballot = true,
      .lower_shuffle_to_32bit = true,
      .lower_shuffle = true,
   };
   NIR_PASS(_, nir, nir_lower_subgroups, &subg_opts_3);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   NIR_PASS(_, nir, nir_lower_atomics, irn_atomic_supported);
   NIR_PASS(_, nir, nir_lower_int64);
   NIR_PASS(_, nir, nir_lower_alu);
   NIR_PASS(_, nir, nir_lower_64bit_phis);
   NIR_PASS(_, nir, nir_lower_bit_size, irn_lower_bit_size_cb, NULL);

   /* Binning VS only needs geometry/clip/cull outputs; strip dead varyings
    * BEFORE NIR DCE so unused vertex attributes and varying math vanish! */
   if (stage == MESA_SHADER_VERTEX && v->binning_pass) {
      nir_foreach_function_impl (impl, nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_output)
                  continue;
               unsigned loc = nir_intrinsic_io_semantics(intr).location;
               bool keep = loc == VARYING_SLOT_POS ||
                           loc == VARYING_SLOT_PSIZ ||
                           loc == VARYING_SLOT_CLIP_DIST0 ||
                           loc == VARYING_SLOT_CLIP_DIST1 ||
                           loc == VARYING_SLOT_CULL_DIST0 ||
                           loc == VARYING_SLOT_CULL_DIST1 ||
                           loc == VARYING_SLOT_LAYER ||
                           loc == VARYING_SLOT_VIEWPORT ||
                           loc == VARYING_SLOT_PRIMITIVE_SHADING_RATE;
               if (!keep)
                  nir_instr_remove(instr);
            }
         }
      }
      NIR_PASS(_, nir, nir_opt_dce);
   }

   /* Scalarize ALU, constants, and phis for clean scalar Adreno SSA IR. */
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);

   bool progress;
   unsigned iter = 0;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      static const nir_opt_peephole_select_options peep_opts = {
         .limit = 8,
         .indirect_load_ok = false,
         .expensive_alu_ok = true,
         .discard_ok = false,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_undef);
      iter++;
   } while (progress && iter < 8);

   NIR_PASS(_, nir, nir_opt_algebraic_late);
   NIR_PASS(_, nir, nir_lower_bit_size, irn_lower_bit_size_cb, NULL);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (stage == MESA_SHADER_COMPUTE) {
      v->cs.force_linear_dispatch |= irn_scan_cs_needs_linear_dispatch(nir);
      v->shared_size = nir->info.shared_size;
   } else {
      v->clip_mask = MASK(nir->info.clip_distance_array_size);
      v->cull_mask = MASK(nir->info.cull_distance_array_size)
                     << nir->info.clip_distance_array_size;
   }

   nir_function_impl *entry = nir_shader_get_entrypoint(nir);
   nir_metadata_require(entry,
                        nir_metadata_block_index | nir_metadata_dominance);

   return 0;
}

const struct ir3_const_state *
irn_variant_const_state(const struct ir3_shader_variant *v)
{
   return v ? ir3_const_state(v) : NULL;
}

int
irn_variant_add_stage_input(struct ir3_shader_variant *v,
                            uint8_t slot,
                            uint8_t regid,
                            uint8_t compmask,
                            uint8_t inloc,
                            bool bary,
                            bool flat,
                            bool half)
{
   if (v->inputs_count >= ARRAY_SIZE(v->inputs))
      return -1;

   unsigned idx = v->inputs_count++;
   memset(&v->inputs[idx], 0, sizeof(v->inputs[idx]));
   v->inputs[idx].slot = slot;
   v->inputs[idx].regid = regid;
   v->inputs[idx].compmask = compmask;
   v->inputs[idx].inloc = inloc;
   v->inputs[idx].sysval = false;
   v->inputs[idx].bary = bary;
   v->inputs[idx].flat = flat;
   v->inputs[idx].half = half;
   return (int)idx;
}

int
irn_variant_add_stage_output(struct ir3_shader_variant *v,
                             uint8_t slot,
                             uint8_t regid,
                             bool half,
                             uint8_t view,
                             uint8_t aliased_components)
{
   if (v->outputs_count >= ARRAY_SIZE(v->outputs))
      return -1;

   unsigned idx = v->outputs_count++;
   memset(&v->outputs[idx], 0, sizeof(v->outputs[idx]));
   v->outputs[idx].slot = slot;
   v->outputs[idx].regid = regid;
   v->outputs[idx].half = half;
   v->outputs[idx].view = view;
   v->outputs[idx].aliased_components = aliased_components;
   return (int)idx;
}

int
irn_variant_add_tex_prefetch(struct ir3_shader_variant *v,
                             uint8_t src_inloc,
                             uint8_t dst_regid,
                             uint8_t wrmask,
                             bool half_precision,
                             bool bindless,
                             uint8_t tex_id,
                             uint8_t samp_id,
                             uint16_t tex_bindless_id,
                             uint16_t samp_bindless_id)
{
   if (v->num_sampler_prefetch >= ARRAY_SIZE(v->sampler_prefetch))
      return -1;

   unsigned idx = v->num_sampler_prefetch++;
   struct ir3_sampler_prefetch *f = &v->sampler_prefetch[idx];
   memset(f, 0, sizeof(*f));
   f->src = src_inloc;
   f->dst = dst_regid;
   f->wrmask = wrmask;
   f->half_precision = half_precision;
   f->bindless = bindless;
   f->tex_id = tex_id;
   f->samp_id = samp_id;
   f->tex_bindless_id = tex_bindless_id;
   f->samp_bindless_id = samp_bindless_id;
   f->tex_opc = OPC_SAM;
   v->prefetch_bary_type = IJ_PERSP_PIXEL;
   v->total_in = MAX2(v->total_in, (unsigned)src_inloc + 2);
   return (int)idx;
}

bool
irn_variant_set_bin(struct ir3_shader_variant *v,
                    const uint32_t *dwords,
                    uint32_t count)
{
   if (!v || !dwords || count == 0)
      return false;

   uint32_t *buf = ralloc_array(v, uint32_t, count);
   if (!buf)
      return false;

   memcpy(buf, dwords, (size_t)count * sizeof(uint32_t));
   v->bin = buf;
   return true;
}

int
irn_variant_add_sysval_input(struct ir3_shader_variant *v,
                             uint8_t slot,
                             uint8_t regid,
                             uint8_t compmask)
{
   if (v->inputs_count >= ARRAY_SIZE(v->inputs))
      return -1;

   unsigned idx = v->inputs_count++;
   memset(&v->inputs[idx], 0, sizeof(v->inputs[idx]));
   v->inputs[idx].slot = slot;
   v->inputs[idx].regid = regid;
   v->inputs[idx].compmask = compmask;
   v->inputs[idx].sysval = true;
   v->sysval_in += util_bitcount(compmask);
   if (v->type == MESA_SHADER_COMPUTE) {
      if (slot == SYSTEM_VALUE_LOCAL_INVOCATION_ID)
         v->cs.local_invocation_id = regid;
      else if (slot == SYSTEM_VALUE_WORKGROUP_ID)
         v->cs.work_group_id = regid;
   }
   return (int)idx;
}

static uint32_t
irn_driver_params_size_bytes(mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      return sizeof(struct ir3_driver_params_vs);
   case MESA_SHADER_FRAGMENT:
      return sizeof(struct ir3_driver_params_fs);
   default:
      return sizeof(struct ir3_driver_params_cs);
   }
}

int32_t
irn_const_state_driver_params_dwords(struct ir3_shader_variant *v)
{
   struct ir3_const_state *cs = ir3_const_state_mut(v);
   if (!cs)
      return -1;
   uint32_t dp_bytes = irn_driver_params_size_bytes(v->type);
   struct ir3_const_allocation *a =
      &cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS];
   if (a->size_vec4 == 0) {
      a->offset_vec4 = cs->allocs.max_const_offset_vec4;
      a->size_vec4 = DIV_ROUND_UP(dp_bytes, 16);
      cs->allocs.max_const_offset_vec4 += a->size_vec4;
   }
   cs->num_driver_params = MAX2(cs->num_driver_params, dp_bytes / 4);
   return (int32_t)(a->offset_vec4 * 4);
}

int32_t
irn_const_state_driver_params_ubo(struct ir3_shader_variant *v)
{
   if (!v || !v->compiler || !v->compiler->info ||
       !v->compiler->info->props.load_shader_consts_via_preamble)
      return -1;

   struct ir3_const_state *cs = ir3_const_state_mut(v);
   if (!cs)
      return -1;

   uint32_t dp_bytes = irn_driver_params_size_bytes(v->type);
   if (cs->driver_params_ubo.idx < 0) {
      cs->driver_params_ubo.idx = MAX2(cs->num_app_ubos, cs->num_ubos);
      cs->num_ubos = cs->driver_params_ubo.idx + 1;
   }
   cs->driver_params_ubo.size = MAX2(cs->driver_params_ubo.size, dp_bytes / 4);
   return cs->driver_params_ubo.idx;
}

uint8_t
irn_format_num_components(uint32_t fmt)
{
   if (fmt == PIPE_FORMAT_NONE)
      return 4;
   unsigned n = util_format_get_nr_components((enum pipe_format)fmt);
   return (uint8_t)(n < 1 ? 1 : (n > 4 ? 4 : n));
}

void
irn_log_info(const char *msg)
{
   if (msg)
      mesa_logi("%s", msg);
}

void
irn_log_err(const char *msg)
{
   if (msg)
      mesa_loge("%s", msg);
}
