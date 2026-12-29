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
    * 8-bit ALU ops cleanly to 16-bit (or 32-bit for shifts/bitops). */
   if (bs == 8)
      return 16;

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

   NIR_PASS(_, nir, nir_lower_system_values);

   if (stage == MESA_SHADER_COMPUTE) {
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

   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32, false);
   NIR_PASS(_, nir, nir_lower_ubo_vec4);

   const nir_lower_idiv_options idiv_opts = {
      .allow_fp16 = false,
   };
   NIR_PASS(_, nir, nir_lower_idiv, &idiv_opts);

   const nir_lower_subgroups_options subg_opts = {
      .subgroup_size = 0,
      .ballot_bit_size = 32,
      .ballot_components = 4,
      .lower_to_scalar = true,
      .lower_vote_feq = true,
      .lower_vote_ieq = true,
      .lower_vote_bool_eq = true,
      .lower_subgroup_masks = true,
      .lower_inverse_ballot = true,
      .lower_boolean_shuffle = true,
   };
   NIR_PASS(_, nir, nir_lower_subgroups, &subg_opts);

   NIR_PASS(_, nir, nir_lower_atomics, irn_atomic_supported);
   NIR_PASS(_, nir, nir_lower_int64);
   NIR_PASS(_, nir, nir_lower_64bit_phis);
   NIR_PASS(_, nir, nir_lower_bit_size, irn_lower_bit_size_cb, NULL);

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
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (stage == MESA_SHADER_COMPUTE) {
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
                             uint8_t view)
{
   if (v->outputs_count >= ARRAY_SIZE(v->outputs))
      return -1;

   unsigned idx = v->outputs_count++;
   memset(&v->outputs[idx], 0, sizeof(v->outputs[idx]));
   v->outputs[idx].slot = slot;
   v->outputs[idx].regid = regid;
   v->outputs[idx].half = half;
   v->outputs[idx].view = view;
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
