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
#include "util/log.h"
#include "util/ralloc.h"

#include "irn_bindings.h"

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
irn_nir_prepare_cs(const struct ir3_compiler *compiler,
                   struct nir_shader *nir,
                   struct ir3_shader_variant *v)
{
   if (compiler->gen < 7)
      return -ENOTSUP;

   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return -ENOTSUP;

   /* Populate compute metadata directly from NIR (zero ir3_nir dependency). */
   v->cs.force_linear_dispatch = irn_scan_cs_needs_linear_dispatch(nir);
   v->cs.round_robin_mode = nir->info.occupancy_bounded_workgroup_fairness;
   v->local_size[0] = nir->info.workgroup_size[0];
   v->local_size[1] = nir->info.workgroup_size[1];
   v->local_size[2] = nir->info.workgroup_size[2];
   v->local_size_variable = nir->info.workgroup_size_variable;
   v->shared_size = nir->info.shared_size;
   v->cs.local_invocation_id = INVALID_REG;
   v->cs.work_group_id = INVALID_REG;

   /* Clean core NIR lowering sequence (keeps pure SSA + 1-bit bools!). */
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   NIR_PASS(_, nir, nir_lower_system_values);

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

   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32, false);
   NIR_PASS(_, nir, nir_lower_ubo_vec4);

   const nir_lower_idiv_options idiv_opts = {
      .allow_fp16 = false,
   };
   NIR_PASS(_, nir, nir_lower_idiv, &idiv_opts);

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
   v->shared_size = nir->info.shared_size;

   nir_function_impl *entry = nir_shader_get_entrypoint(nir);
   nir_metadata_require(entry,
                        nir_metadata_block_index | nir_metadata_dominance);

   return 0;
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

int32_t
irn_const_state_driver_params_dwords(struct ir3_shader_variant *v)
{
   struct ir3_const_state *cs = ir3_const_state_mut(v);
   if (!cs)
      return -1;
   struct ir3_const_allocation *a =
      &cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS];
   if (a->size_vec4 == 0) {
      a->offset_vec4 = cs->allocs.max_const_offset_vec4;
      a->size_vec4 = DIV_ROUND_UP(sizeof(struct ir3_driver_params_cs), 16);
      cs->allocs.max_const_offset_vec4 += a->size_vec4;
   }
   cs->num_driver_params =
      MAX2(cs->num_driver_params, dword_sizeof(struct ir3_driver_params_cs));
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

   if (cs->driver_params_ubo.idx < 0) {
      cs->driver_params_ubo.idx = MAX2(cs->num_app_ubos, cs->num_ubos);
      cs->num_ubos = cs->driver_params_ubo.idx + 1;
   }
   cs->driver_params_ubo.size =
      MAX2(cs->driver_params_ubo.size, dword_sizeof(struct ir3_driver_params_cs));
   return cs->driver_params_ubo.idx;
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
