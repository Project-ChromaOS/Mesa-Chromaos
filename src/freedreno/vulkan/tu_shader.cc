/*
 * Copyright © 2019 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "tu_shader.h"

#include <initializer_list>

extern "C" {
#include "nir/nir_lower_blend.h"
#include "vk_nir_lower_descriptor_heaps.h"
}
#include "nir/nir_xfb_info.h"
#include "spirv/nir_spirv.h"
#include "util/blob.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/u_dynarray.h"
#include "vk_nir.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"
#include "vk_util.h"

#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"
#include "tu_descriptor_set.h"
#include "tu_device.h"
#include "tu_lrz.h"
#include "tu_pipeline.h"
#include "tu_rmv.h"
#include "tu_sampler.h"
#include "tu_subsampled_image.h"

static bool
tu_nir_is_fp8_alu(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_e4m3fn2f:
   case nir_op_e5m22f:
   case nir_op_f2e4m3fn:
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e4m3fn_satfn:
   case nir_op_f2e5m2:
   case nir_op_f2e5m2_sat:
      return true;
   default:
      return false;
   }
}

static nir_def *
tu_nir_lower_fp8_alu(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);

   switch (alu->op) {
   case nir_op_e4m3fn2f: {
      nir_def *val = nir_u2u32(b, src);
      nir_def *sign32 = nir_ishl_imm(b, nir_iand_imm(b, val, 0x80), 24);
      nir_def *e = nir_ubitfield_extract_imm(b, val, 3, 4);
      nir_def *m = nir_iand_imm(b, val, 0x7);

      nir_def *is_nan = nir_iand(b, nir_ieq_imm(b, e, 0xf), nir_ieq_imm(b, m, 0x7));
      nir_def *is_zero = nir_iand(b, nir_ieq_imm(b, e, 0), nir_ieq_imm(b, m, 0));
      nir_def *is_denorm = nir_iand(b, nir_ieq_imm(b, e, 0), nir_ine_imm(b, m, 0));

      nir_def *msb = nir_ufind_msb(b, m);
      nir_def *shift = nir_isub_imm(b, 3, msb);
      nir_def *denorm_exp = nir_ishl_imm(b, nir_isub_imm(b, 127 - 6, shift), 23);
      nir_def *denorm_mant =
         nir_ishl_imm(b, nir_iand_imm(b, nir_ishl(b, m, shift), 0x7), 20);
      nir_def *denorm_res = nir_ior(b, sign32, nir_ior(b, denorm_exp, denorm_mant));

      nir_def *norm_exp = nir_ishl_imm(b, nir_iadd_imm(b, e, 127 - 7), 23);
      nir_def *norm_res =
         nir_ior(b, sign32, nir_ior(b, norm_exp, nir_ishl_imm(b, m, 20)));

      return nir_bcsel(b, is_nan, nir_imm_int(b, 0xffc00000),
                       nir_bcsel(b, is_zero, sign32,
                                 nir_bcsel(b, is_denorm, denorm_res, norm_res)));
   }
   case nir_op_e5m22f: {
      nir_def *val = nir_u2u32(b, src);
      nir_def *sign32 = nir_ishl_imm(b, nir_iand_imm(b, val, 0x80), 24);
      nir_def *e = nir_ubitfield_extract_imm(b, val, 2, 5);
      nir_def *m = nir_iand_imm(b, val, 0x3);

      nir_def *is_nan = nir_iand(b, nir_ieq_imm(b, e, 0x1f), nir_ine_imm(b, m, 0));
      nir_def *is_inf = nir_iand(b, nir_ieq_imm(b, e, 0x1f), nir_ieq_imm(b, m, 0));
      nir_def *is_zero = nir_iand(b, nir_ieq_imm(b, e, 0), nir_ieq_imm(b, m, 0));
      nir_def *is_denorm = nir_iand(b, nir_ieq_imm(b, e, 0), nir_ine_imm(b, m, 0));

      nir_def *msb = nir_ufind_msb(b, m);
      nir_def *shift = nir_isub_imm(b, 2, msb);
      nir_def *denorm_exp = nir_ishl_imm(b, nir_isub_imm(b, 127 - 14, shift), 23);
      nir_def *denorm_mant =
         nir_ishl_imm(b, nir_iand_imm(b, nir_ishl(b, m, shift), 0x3), 21);
      nir_def *denorm_res = nir_ior(b, sign32, nir_ior(b, denorm_exp, denorm_mant));

      nir_def *norm_exp = nir_ishl_imm(b, nir_iadd_imm(b, e, 127 - 15), 23);
      nir_def *norm_res =
         nir_ior(b, sign32, nir_ior(b, norm_exp, nir_ishl_imm(b, m, 21)));

      return nir_bcsel(b, is_nan, nir_imm_int(b, 0xffc00000),
                       nir_bcsel(b, is_inf, nir_ior(b, sign32, nir_imm_int(b, 0x7f800000)),
                                 nir_bcsel(b, is_zero, sign32,
                                           nir_bcsel(b, is_denorm, denorm_res, norm_res))));
   }
   case nir_op_f2e4m3fn:
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e4m3fn_satfn: {
      nir_def *sign8 = nir_iand_imm(b, nir_ushr_imm(b, src, 24), 0x80);
      nir_def *abs_u = nir_iand_imm(b, src, 0x7fffffff);
      nir_def *e = nir_iadd_imm(b, nir_ubitfield_extract_imm(b, src, 23, 8), -127 + 7);
      nir_def *m = nir_iand_imm(b, src, 0x7fffff);

      nir_def *is_denorm = nir_ile_imm(b, e, 0);
      nir_def *offset = nir_umin(b,
         nir_bcsel(b, is_denorm, nir_isub_imm(b, 1, e), nir_imm_int(b, 0)),
         nir_imm_int(b, 5));
      nir_def *denorm_round =
         nir_ine_imm(b, nir_iand(b, m, nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), offset), -1)), 0);
      nir_def *denorm_m = nir_ushr(b, nir_ior_imm(b, m, 0x800000), offset);

      nir_def *m_cur = nir_bcsel(b, is_denorm, denorm_m, m);
      nir_def *round_up = nir_ior(b,
         nir_bcsel(b, is_denorm, denorm_round, nir_imm_false(b)),
         nir_ine_imm(b, nir_iand_imm(b, m_cur, 0x17ffff), 0));
      nir_def *do_inc = nir_iand(b, nir_ine_imm(b, nir_iand_imm(b, m_cur, 0x080000), 0), round_up);
      nir_def *m_inc = nir_iadd_imm(b, m_cur, 0x100000);
      nir_def *overflow_m = nir_ine_imm(b, nir_iand_imm(b, m_inc, 0x800000), 0);

      nir_def *m_final = nir_bcsel(b, do_inc,
                                   nir_bcsel(b, overflow_m, nir_imm_int(b, 0), m_inc),
                                   m_cur);
      nir_def *e_final = nir_bcsel(b, nir_iand(b, do_inc, overflow_m),
                                   nir_iadd_imm(b, e, 1), e);

      nir_def *finite_bits = nir_ior(b, sign8,
         nir_ior(b, nir_bcsel(b, nir_igt_imm(b, e_final, 0),
                              nir_ishl_imm(b, e_final, 3), nir_imm_int(b, 0)),
                 nir_ushr_imm(b, m_final, 20)));
      nir_def *finite_or_zero = nir_bcsel(b, nir_ilt_imm(b, e, -3), sign8, finite_bits);

      nir_def *res32;
      if (alu->op == nir_op_f2e4m3fn) {
         res32 = nir_bcsel(b, nir_ugt_imm(b, abs_u, 0x43e80000),
                           nir_imm_int(b, 0xff), finite_or_zero);
      } else if (alu->op == nir_op_f2e4m3fn_sat) {
         res32 = nir_bcsel(b, nir_ugt_imm(b, abs_u, 0x7f800000),
                           nir_imm_int(b, 0xff),
                           nir_bcsel(b, nir_ugt_imm(b, abs_u, 0x43e00000),
                                     nir_ior_imm(b, sign8, 0x7e), finite_or_zero));
      } else {
         res32 = nir_bcsel(b, nir_ugt_imm(b, abs_u, 0x7f800000),
                           nir_imm_int(b, 0xff),
                           nir_bcsel(b, nir_ieq_imm(b, abs_u, 0x7f800000),
                                     nir_ior_imm(b, sign8, 0x7f),
                                     nir_bcsel(b, nir_ugt_imm(b, abs_u, 0x43e00000),
                                               nir_ior_imm(b, sign8, 0x7e), finite_or_zero)));
      }
      return nir_u2u8(b, res32);
   }
   case nir_op_f2e5m2:
   case nir_op_f2e5m2_sat: {
      nir_def *sign8 = nir_iand_imm(b, nir_ushr_imm(b, src, 24), 0x80);
      nir_def *abs_u = nir_iand_imm(b, src, 0x7fffffff);
      nir_def *e = nir_iadd_imm(b, nir_ubitfield_extract_imm(b, src, 23, 8), -127 + 15);
      nir_def *m = nir_iand_imm(b, src, 0x7fffff);

      nir_def *is_denorm = nir_ile_imm(b, e, 0);
      nir_def *offset = nir_umin(b,
         nir_bcsel(b, is_denorm, nir_isub_imm(b, 1, e), nir_imm_int(b, 0)),
         nir_imm_int(b, 4));
      nir_def *denorm_round =
         nir_ine_imm(b, nir_iand(b, m, nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), offset), -1)), 0);
      nir_def *denorm_m = nir_ushr(b, nir_ior_imm(b, m, 0x800000), offset);

      nir_def *m_cur = nir_bcsel(b, is_denorm, denorm_m, m);
      nir_def *round_up = nir_ior(b,
         nir_bcsel(b, is_denorm, denorm_round, nir_imm_false(b)),
         nir_ine_imm(b, nir_iand_imm(b, m_cur, 0x2fffff), 0));
      nir_def *do_inc = nir_iand(b, nir_ine_imm(b, nir_iand_imm(b, m_cur, 0x100000), 0), round_up);
      nir_def *m_inc = nir_iadd_imm(b, m_cur, 0x200000);
      nir_def *overflow_m = nir_ine_imm(b, nir_iand_imm(b, m_inc, 0x800000), 0);

      nir_def *m_final = nir_bcsel(b, do_inc,
                                   nir_bcsel(b, overflow_m, nir_imm_int(b, 0), m_inc),
                                   m_cur);
      nir_def *e_final = nir_bcsel(b, nir_iand(b, do_inc, overflow_m),
                                   nir_iadd_imm(b, e, 1), e);

      nir_def *finite_bits = nir_ior(b, sign8,
         nir_ior(b, nir_bcsel(b, nir_igt_imm(b, e_final, 0),
                              nir_ishl_imm(b, e_final, 2), nir_imm_int(b, 0)),
                 nir_ushr_imm(b, m_final, 21)));
      nir_def *finite_or_zero = nir_bcsel(b, nir_ilt_imm(b, e, -2), sign8, finite_bits);

      nir_def *res32;
      if (alu->op == nir_op_f2e5m2) {
         res32 = nir_bcsel(b, nir_ugt_imm(b, abs_u, 0x7f800000),
                           nir_imm_int(b, 0xfe),
                           nir_bcsel(b, nir_uge_imm(b, abs_u, 0x47700000),
                                     nir_ior_imm(b, sign8, 0x7c), finite_or_zero));
      } else {
         res32 = nir_bcsel(b, nir_ugt_imm(b, abs_u, 0x7f800000),
                           nir_imm_int(b, 0xfe),
                           nir_bcsel(b, nir_ugt_imm(b, abs_u, 0x47600000),
                                     nir_ior_imm(b, sign8, 0x7b), finite_or_zero));
      }
      return nir_u2u8(b, res32);
   }
   default:
      UNREACHABLE("unhandled fp8 op");
   }
}

static bool
tu_nir_lower_fp8(nir_shader *nir)
{
   return nir_shader_lower_instructions(nir, tu_nir_is_fp8_alu,
                                        tu_nir_lower_fp8_alu, NULL);
}

static void
tu_nir_handle_abort(nir_shader *nir, struct tu_device *dev)
{
   bool has_abort = false;
   if (dev->vk.enabled_features.shaderAbort && dev->global_bo_map) {
      uint64_t abort_iova = dev->global_bo->iova +
         offsetof(struct tu6_global, shader_abort);
      const nir_lower_abort_options abort_opts = {
         .buffer_addr = abort_iova,
         .max_buffer_size = sizeof(dev->global_bo_map->shader_abort),
         .ptr_bit_size = 64,
      };
      NIR_PASS(has_abort, nir, nir_lower_abort, &abort_opts);
   }

   bool lowered_jump = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_jump)
               continue;
            nir_jump_instr *jump = nir_instr_as_jump(instr);
            if (jump->type == nir_jump_abort) {
               if (nir->info.stage == MESA_SHADER_FRAGMENT) {
                  b.cursor = nir_before_instr(instr);
                  nir_terminate(&b);
               }
               jump->type = nir_jump_halt;
               impl_progress = true;
               lowered_jump = true;
            }
         }
      }
      if (impl_progress)
         nir_progress(true, impl, nir_metadata_control_flow);
   }

   if (has_abort || lowered_jump) {
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);
   }
}

static void
init_ir3_nir_options(struct ir3_shader_nir_options *options,
                     const struct tu_shader_key *key)
{
   *options = {
      .robust_modes = static_cast<nir_variable_mode>(
         (key->robust_storage_access2 ? nir_var_mem_ssbo : 0) |
         (key->robust_uniform_access2 ? nir_var_mem_ubo : 0)),
   };
}

static const struct spirv_to_nir_options tu_spirv_options = {
   /* Use 16-bit math for RelaxedPrecision ALU ops */
   .mediump_16bit_alu = true,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,

   /* Accessed via stg/ldg */
   .phys_ssbo_addr_format = nir_address_format_64bit_global,

   /* Accessed via the const register file */
   .push_const_addr_format = nir_address_format_logical,

   /* Accessed via ldl/stl */
   .shared_addr_format = nir_address_format_32bit_offset,

   /* Lowered to global scratch per task-chunk */
   .task_payload_addr_format = nir_address_format_32bit_offset,

   /* Accessed via stg/ldg (not used with Vulkan?) */
   .global_addr_format = nir_address_format_64bit_global,
   .constant_addr_format = nir_address_format_64bit_global,

   .min_ubo_alignment = 64,
   .min_ssbo_alignment = 4,
};

static nir_shader *
tu_spirv_to_nir_library(struct tu_device *dev,
                        const uint32_t *words,
                        size_t word_count)
{
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);
   spirv_to_nir_options spirv_options = tu_spirv_options;
   spirv_options.create_library = true;

   nir_shader *nir = spirv_to_nir(words, word_count, NULL, MESA_SHADER_COMPUTE, "main", &spirv_options, nir_options);

   NIR_PASS(_, nir, nir_lower_system_values);

   /* We have to lower away local constant initializers right before we
    * inline functions.  That way they get properly initialized at the top
    * of the function and not at the top of its caller.
    */
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_exported(nir);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_deref);

   /* We can't deal with constant data, get rid of it */
   nir_lower_constant_to_temp(nir);

   /* We can go ahead and lower the rest of the constant initializers.  We do
    * this here so that nir_remove_dead_variables and split_per_member_structs
    * below see the corresponding stores.
    */
   NIR_PASS(_, nir, nir_lower_variable_initializers, static_cast<nir_variable_mode>(~0));

   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_memcpy);

   NIR_PASS(_, nir, nir_lower_mediump_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   /* Do some optimizations to clean up the shader now.  By optimizing the
    * functions in the library, we avoid having to re-do that work every
    * time we inline a copy of a function.  Reducing basic blocks also helps
    * with compile times.
    */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_gcm, true);

   nir_opt_peephole_select_options peephole_select_options = {};
   peephole_select_options.limit = 1;
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);
   NIR_PASS(_, nir, nir_opt_dce);

   return nir;
}

static const uint32_t float32_spv[] = {
#include "float32_spv.h"
};

#include "float64_spv.h"

static void
tu_init_softfloat32(struct tu_device *dev)
{
   if (dev->float32_shader)
      return;

   mtx_lock(&dev->softfloat_mutex);
   if (!dev->float32_shader) {
      dev->float32_shader = tu_spirv_to_nir_library(dev, float32_spv,
                                                    ARRAY_SIZE(float32_spv));
   }
   mtx_unlock(&dev->softfloat_mutex);
}

static void
tu_init_softfloat64(struct tu_device *dev)
{
   if (dev->float64_shader)
      return;

   mtx_lock(&dev->softfloat_mutex);
   if (!dev->float64_shader) {
      dev->float64_shader = tu_spirv_to_nir_library(dev, float64_spv_source,
                                                    ARRAY_SIZE(float64_spv_source));
   }
   mtx_unlock(&dev->softfloat_mutex);
}

void
tu_destroy_softfloat(struct tu_device *dev)
{
   if (dev->float32_shader)
      ralloc_free(dev->float32_shader);
   if (dev->float64_shader)
      ralloc_free(dev->float64_shader);
}

static bool
tu_nir_lower_ffma_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_ffma || alu->def.bit_size == 64)
      return false;

   unsigned bit_size = alu->def.bit_size;
   if (bit_size != 16 && bit_size != 32)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   unsigned ncomp = alu->def.num_components;

   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *bb = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 2);

   bool ftz = nir_is_denorm_flush_to_zero(
      b->shader->info.float_controls_execution_mode, bit_size);
   auto flush_denorm = [&](nir_def *v) -> nir_def * {
      if (!ftz)
         return v;
      if (bit_size == 32) {
         nir_def *abs_u = nir_iand_imm(b, v, 0x7fffffffu);
         nir_def *is_sub = nir_ult_imm(b, abs_u, 0x00800000u);
         nir_def *zero = nir_iand_imm(b, v, 0x80000000u);
         return nir_bcsel(b, is_sub, zero, v);
      } else {
         nir_def *abs_u = nir_iand_imm(b, v, 0x7fffu);
         nir_def *is_sub = nir_ult_imm(b, abs_u, 0x0400u);
         nir_def *zero = nir_iand_imm(b, v, 0x8000u);
         return nir_bcsel(b, is_sub, zero, v);
      }
   };

   nir_def *out[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < ncomp; i++) {
      nir_def *ai = flush_denorm(ncomp > 1 ? nir_channel(b, a, i) : a);
      nir_def *bi = flush_denorm(ncomp > 1 ? nir_channel(b, bb, i) : bb);
      nir_def *ci = flush_denorm(ncomp > 1 ? nir_channel(b, c, i) : c);

      nir_def *a32 = bit_size == 16 ? nir_f2f32(b, ai) : ai;
      nir_def *b32 = bit_size == 16 ? nir_f2f32(b, bi) : bi;
      nir_def *c32 = bit_size == 16 ? nir_f2f32(b, ci) : ci;

      nir_def *da = nir_f2f64(b, a32);
      nir_def *db = nir_f2f64(b, b32);
      nir_def *dc = nir_f2f64(b, c32);

      uint32_t old_fp_math_ctrl = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_no_fast_math;
      nir_def *p = nir_fmul(b, da, db);
      nir_def *s = nir_fadd(b, p, dc);
      nir_def *pp = nir_fadd(b, s, nir_fneg(b, dc));
      nir_def *zp = nir_fadd(b, s, nir_fneg(b, pp));
      nir_def *dp = nir_fadd(b, p, nir_fneg(b, pp));
      nir_def *dz = nir_fadd(b, dc, nir_fneg(b, zp));
      nir_def *err = nir_fadd(b, dp, dz);
      b->fp_math_ctrl = old_fp_math_ctrl;

      nir_def *su = s;
      nir_def *eu = err;
      nir_def *exp_mask = nir_imm_int64(b, 0x7FF0000000000000ULL);
      nir_def *is_fin = nir_ine(b, nir_iand(b, su, exp_mask), exp_mask);
      nir_def *err_nz = nir_ine(b, nir_ishl_imm(b, eu, 1), nir_imm_int64(b, 0));
      nir_def *su_even = nir_ieq(b, nir_iand_imm(b, su, 1), nir_imm_int64(b, 0));
      nir_def *do_adj = nir_iand(b, is_fin, nir_iand(b, err_nz, su_even));

      nir_def *same_sign =
         nir_ieq(b, nir_iand(b, nir_ixor(b, su, eu), nir_imm_int64(b, 1ULL << 63)),
                 nir_imm_int64(b, 0));
      nir_def *su_adj =
         nir_bcsel(b, same_sign,
                   nir_iadd_imm(b, su, 1),
                   nir_iadd_imm(b, su, -1));
      nir_def *s_rto = nir_bcsel(b, do_adj, su_adj, su);
      nir_def *res32 = nir_f2f32(b, s_rto);
      out[i] = flush_denorm(bit_size == 16 ? nir_f2f16(b, res32) : res32);
   }

   nir_def *res = ncomp > 1 ? nir_vec(b, out, ncomp) : out[0];
   nir_def_replace(&alu->def, res);
   return true;
}

static bool
tu_nir_lower_ffma(nir_shader *nir)
{
   bool progress = nir_shader_alu_pass(nir, tu_nir_lower_ffma_instr,
                                       nir_metadata_control_flow, NULL);
   if (progress)
      nir->info.bit_sizes_float |= 64;
   return progress;
}

static bool
tu_nir_lower_interlock(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_begin_invocation_interlock ||
                intr->intrinsic == nir_intrinsic_end_invocation_interlock) {
               nir_instr_remove(instr);
               progress = true;
            }
         }
      }
      if (progress)
         nir_progress(true, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool
tu_nir_lower_fully_covered(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   bool found = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_fully_covered) {
            found = true;
            break;
         }
      }
      if (found)
         break;
   }
   if (!found)
      return false;

   /* Evaluate linear pixel-center barycentrics and their screen-space
    * derivatives at the top of the entry block so ddx/ddy remain in uniform
    * control flow even when FullyCoveredEXT is read inside a branch.
    * Since min(u, v, w) over the pixel square is symmetric in all 3 vertices,
    * no provoking-vertex permutation or vertex-stage varying injection is
    * required.
    */
   nir_builder top = nir_builder_at(nir_before_impl(impl));
   nir_def *ij = nir_load_barycentric_pixel(
      &top, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
   nir_def *v = nir_channel(&top, ij, 0);
   nir_def *w = nir_channel(&top, ij, 1);
   nir_def *u = nir_fsub(&top, nir_imm_float(&top, 1.0f), nir_fadd(&top, v, w));

   nir_def *ux = nir_ddx_fine(&top, u);
   nir_def *uy = nir_ddy_fine(&top, u);
   nir_def *vx = nir_ddx_fine(&top, v);
   nir_def *vy = nir_ddy_fine(&top, v);
   nir_def *wx = nir_fneg(&top, nir_fadd(&top, ux, vx));
   nir_def *wy = nir_fneg(&top, nir_fadd(&top, uy, vy));

   nir_def *half = nir_imm_float(&top, 0.5f);
   nir_def *zero = nir_imm_float(&top, 0.0f);
   nir_def *u_min =
      nir_fsub(&top, u, nir_fmul(&top, half, nir_fadd(&top, nir_fabs(&top, ux), nir_fabs(&top, uy))));
   nir_def *v_min =
      nir_fsub(&top, v, nir_fmul(&top, half, nir_fadd(&top, nir_fabs(&top, vx), nir_fabs(&top, vy))));
   nir_def *w_min =
      nir_fsub(&top, w, nir_fmul(&top, half, nir_fadd(&top, nir_fabs(&top, wx), nir_fabs(&top, wy))));
   nir_def *area =
      nir_fabs(&top, nir_fsub(&top, nir_fmul(&top, ux, vy), nir_fmul(&top, uy, vx)));

   nir_def *fully_covered =
      nir_iand(&top,
               nir_iand(&top, nir_fge(&top, u_min, zero), nir_fge(&top, v_min, zero)),
               nir_iand(&top, nir_fge(&top, w_min, zero), nir_flt(&top, zero, area)));

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_fully_covered) {
            nir_def *res = intr->def.bit_size == 1
                              ? fully_covered
                              : nir_b2iN(&top, fully_covered, intr->def.bit_size);
            nir_def_replace(&intr->def, res);
         }
      }
   }

   nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

static bool
tu_nir_lower_shared_atomic64(nir_shader *nir)
{
   bool has_atomic64 = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_shared_atomic ||
                 intr->intrinsic == nir_intrinsic_shared_atomic_swap) &&
                intr->def.bit_size == 64) {
               has_atomic64 = true;
               break;
            }
         }
         if (has_atomic64)
            break;
      }
      if (has_atomic64)
         break;
   }
   if (!has_atomic64)
      return false;

   /* Reserve a striped 32-bit lock table at the end of shared memory. */
   const uint32_t max_shared = 32768u;
   uint32_t lock_base = align(nir->info.shared_size, 4u);
   uint32_t num_locks = 16u;
   while (num_locks > 1u && lock_base + num_locks * 4u > max_shared)
      num_locks >>= 1;
   if (lock_base + num_locks * 4u > max_shared)
      return false;

   nir->info.shared_size = lock_base + num_locks * 4u;

   nir_function_impl *entry = nir_shader_get_entrypoint(nir);
   nir_builder init_b = nir_builder_at(nir_before_impl(entry));
   nir_push_if(&init_b,
               nir_ieq_imm(&init_b, nir_load_local_invocation_index(&init_b), 0));
   for (uint32_t i = 0; i < num_locks; i++) {
      nir_store_shared(&init_b, nir_imm_int(&init_b, 0),
                       nir_imm_int(&init_b, lock_base + i * 4u),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&init_b, NULL);
   nir_barrier(&init_b, SCOPE_WORKGROUP, SCOPE_WORKGROUP,
               NIR_MEMORY_ACQ_REL, nir_var_mem_shared);
   nir_progress(true, entry, nir_metadata_none);

   nir_foreach_function_impl(impl, nir) {
      struct util_dynarray targets;
      util_dynarray_init(&targets, NULL);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_shared_atomic ||
                 intr->intrinsic == nir_intrinsic_shared_atomic_swap) &&
                intr->def.bit_size == 64) {
               util_dynarray_append(&targets, intr);
            }
         }
      }
      if (util_dynarray_num_elements(&targets, nir_intrinsic_instr *) == 0) {
         util_dynarray_fini(&targets);
         continue;
      }

      util_dynarray_foreach(&targets, nir_intrinsic_instr *, it) {
         nir_intrinsic_instr *intr = *it;
         nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));
         nir_atomic_op op = nir_intrinsic_atomic_op(intr);
         uint32_t base = nir_intrinsic_base(intr);
         nir_def *off = base ? nir_iadd_imm(&b, intr->src[0].ssa, base)
                             : intr->src[0].ssa;
         nir_def *off_hi = nir_iadd_imm(&b, off, 4u);
         nir_def *val1 = intr->src[1].ssa;
         nir_def *val2 = (intr->intrinsic == nir_intrinsic_shared_atomic_swap)
                            ? intr->src[2].ssa
                            : NULL;

         nir_def *lock_idx =
            nir_iand_imm(&b, nir_ushr_imm(&b, off, 3), num_locks - 1u);
         nir_def *lock_off =
            nir_iadd_imm(&b, nir_ishl_imm(&b, lock_idx, 2), lock_base);

         /* Deadlock-free SIMT spinlock: no execution barrier inside loop,
          * and every payload read/write goes through the 32-bit LDS atomic
          * unit with explicit workgroup memory barriers.
          */
         nir_variable *done_var =
            nir_local_variable_create(impl, glsl_bool_type(), "atom64_done");
         nir_variable *res_var =
            nir_local_variable_create(impl, glsl_uint64_t_type(), "atom64_res");
         nir_store_var(&b, done_var, nir_imm_false(&b), 0x1);
         nir_store_var(&b, res_var, nir_imm_int64(&b, 0), 0x1);

         nir_loop *loop = nir_push_loop(&b);
         {
            nir_push_if(&b, nir_load_var(&b, done_var));
            {
               nir_jump(&b, nir_jump_break);
            }
            nir_pop_if(&b, NULL);

            nir_def *prev_lock = nir_shared_atomic_swap(
               &b, 32, lock_off, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
               .base = 0, .atomic_op = nir_atomic_op_cmpxchg);
            nir_push_if(&b, nir_ieq_imm(&b, prev_lock, 0));
            {
               nir_scoped_memory_barrier(&b, SCOPE_WORKGROUP,
                                         NIR_MEMORY_ACQUIRE,
                                         nir_var_mem_shared);
               nir_def *lo = nir_shared_atomic(
                  &b, 32, off, nir_imm_int(&b, 0),
                  .base = 0, .atomic_op = nir_atomic_op_ior);
               nir_def *hi = nir_shared_atomic(
                  &b, 32, off_hi, nir_imm_int(&b, 0),
                  .base = 0, .atomic_op = nir_atomic_op_ior);
               nir_def *cur = nir_pack_64_2x32_split(&b, lo, hi);
               nir_def *next = cur;

               switch (op) {
               case nir_atomic_op_iadd:
                  next = nir_iadd(&b, cur, val1);
                  break;
               case nir_atomic_op_imin:
                  next = nir_imin(&b, cur, val1);
                  break;
               case nir_atomic_op_umin:
                  next = nir_umin(&b, cur, val1);
                  break;
               case nir_atomic_op_imax:
                  next = nir_imax(&b, cur, val1);
                  break;
               case nir_atomic_op_umax:
                  next = nir_umax(&b, cur, val1);
                  break;
               case nir_atomic_op_iand:
                  next = nir_iand(&b, cur, val1);
                  break;
               case nir_atomic_op_ior:
                  next = nir_ior(&b, cur, val1);
                  break;
               case nir_atomic_op_ixor:
                  next = nir_ixor(&b, cur, val1);
                  break;
               case nir_atomic_op_xchg:
                  next = val1;
                  break;
               case nir_atomic_op_cmpxchg:
                  next = nir_bcsel(&b, nir_ieq(&b, cur, val1), val2, cur);
                  break;
               default:
                  UNREACHABLE("unsupported 64-bit shared atomic op");
               }

               nir_shared_atomic(&b, 32, off,
                                 nir_unpack_64_2x32_split_x(&b, next),
                                 .base = 0, .atomic_op = nir_atomic_op_xchg);
               nir_shared_atomic(&b, 32, off_hi,
                                 nir_unpack_64_2x32_split_y(&b, next),
                                 .base = 0, .atomic_op = nir_atomic_op_xchg);
               nir_scoped_memory_barrier(&b, SCOPE_WORKGROUP,
                                         NIR_MEMORY_RELEASE,
                                         nir_var_mem_shared);
               nir_shared_atomic(&b, 32, lock_off, nir_imm_int(&b, 0),
                                 .base = 0, .atomic_op = nir_atomic_op_xchg);

               nir_store_var(&b, res_var, cur, 0x1);
               nir_store_var(&b, done_var, nir_imm_true(&b), 0x1);
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_loop(&b, loop);

         nir_def_replace(&intr->def, nir_load_var(&b, res_var));
      }

      util_dynarray_fini(&targets);
      nir_progress(true, impl, nir_metadata_none);
   }

   nir_lower_vars_to_ssa(nir);
   return true;
}

static bool
tu_nir_lower_cube_amd_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_cube_amd)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *x = nir_channel(b, v, 0);
   nir_def *y = nir_channel(b, v, 1);
   nir_def *z = nir_channel(b, v, 2);

   nir_def *ax = nir_fabs(b, x);
   nir_def *ay = nir_fabs(b, y);
   nir_def *az = nir_fabs(b, z);

   nir_def *z_major = nir_iand(b, nir_fge(b, az, ax), nir_fge(b, az, ay));
   nir_def *y_major = nir_iand(b, nir_inot(b, z_major), nir_fge(b, ay, ax));

   nir_def *z_pos = nir_fge(b, z, nir_imm_float(b, 0.0f));
   nir_def *y_pos = nir_fge(b, y, nir_imm_float(b, 0.0f));
   nir_def *x_pos = nir_fge(b, x, nir_imm_float(b, 0.0f));

   nir_def *ma_x = nir_fmul_imm(b, ax, 2.0f);
   nir_def *ma_y = nir_fmul_imm(b, ay, 2.0f);
   nir_def *ma_z = nir_fmul_imm(b, az, 2.0f);
   nir_def *ma = nir_bcsel(b, z_major, ma_z, nir_bcsel(b, y_major, ma_y, ma_x));

   nir_def *id_z = nir_bcsel(b, z_pos, nir_imm_float(b, 4.0f), nir_imm_float(b, 5.0f));
   nir_def *id_y = nir_bcsel(b, y_pos, nir_imm_float(b, 2.0f), nir_imm_float(b, 3.0f));
   nir_def *id_x = nir_bcsel(b, x_pos, nir_imm_float(b, 0.0f), nir_imm_float(b, 1.0f));
   nir_def *id = nir_bcsel(b, z_major, id_z, nir_bcsel(b, y_major, id_y, id_x));

   nir_def *neg_x = nir_fneg(b, x);
   nir_def *neg_y = nir_fneg(b, y);
   nir_def *neg_z = nir_fneg(b, z);

   nir_def *sc_z = nir_bcsel(b, z_pos, x, neg_x);
   nir_def *sc_y = x;
   nir_def *sc_x = nir_bcsel(b, x_pos, neg_z, z);
   nir_def *sc = nir_bcsel(b, z_major, sc_z, nir_bcsel(b, y_major, sc_y, sc_x));

   nir_def *tc_z = neg_y;
   nir_def *tc_y = nir_bcsel(b, y_pos, z, neg_z);
   nir_def *tc_x = neg_y;
   nir_def *tc = nir_bcsel(b, z_major, tc_z, nir_bcsel(b, y_major, tc_y, tc_x));

   nir_def *res = nir_vec4(b, tc, sc, ma, id);
   nir_def_replace(&alu->def, res);
   return true;
}

static bool
tu_nir_lower_cube_amd(nir_shader *nir)
{
   return nir_shader_alu_pass(nir, tu_nir_lower_cube_amd_instr,
                              nir_metadata_control_flow, NULL);
}

static bool
tu_nir_lower_f16dot2_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_f16dot2_fadd)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *bb = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 2);

   if (alu->def.bit_size == 32) {
      a = nir_f2f32(b, a);
      bb = nir_f2f32(b, bb);
   }
   nir_def *t = nir_ffma_weak(b, nir_channel(b, a, 0), nir_channel(b, bb, 0), c);
   nir_def *res = nir_ffma_weak(b, nir_channel(b, a, 1), nir_channel(b, bb, 1), t);
   nir_def_replace(&alu->def, res);
   return true;
}

static bool
tu_nir_lower_f16dot2(nir_shader *nir)
{
   return nir_shader_alu_pass(nir, tu_nir_lower_f16dot2_instr,
                              nir_metadata_control_flow, NULL);
}

static bool
tu_nir_lower_amd_ballot_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_mbcnt_amd: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *lt_mask = nir_load_subgroup_lt_mask(b, 1, 64);
      nir_def *masked = nir_iand(b, intr->src[0].ssa, lt_mask);
      nir_def *lo = nir_unpack_64_2x32_split_x(b, masked);
      nir_def *hi = nir_unpack_64_2x32_split_y(b, masked);
      nir_def *cnt = nir_iadd(b, nir_bit_count(b, lo), nir_bit_count(b, hi));
      nir_def *res = nir_iadd(b, cnt, intr->src[1].ssa);
      nir_def_replace(&intr->def, res);
      return true;
   }
   case nir_intrinsic_write_invocation_amd: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *inv = nir_load_subgroup_invocation(b);
      nir_def *eq = nir_ieq(b, inv, intr->src[2].ssa);
      nir_def *res = nir_bcsel(b, eq, intr->src[1].ssa, intr->src[0].ssa);
      nir_def_replace(&intr->def, res);
      return true;
   }
   case nir_intrinsic_quad_swizzle_amd: {
      b->cursor = nir_before_instr(&intr->instr);
      unsigned mask = nir_intrinsic_swizzle_mask(intr);
      nir_def *inv = nir_load_subgroup_invocation(b);
      nir_def *quad_base = nir_iand_imm(b, inv, ~3u);
      nir_def *quad_lane = nir_iand_imm(b, inv, 3u);
      nir_def *shift = nir_imul_imm(b, quad_lane, 2u);
      nir_def *sel = nir_iand_imm(b, nir_ushr(b, nir_imm_int(b, mask), shift), 3u);
      nir_def *target = nir_ior(b, quad_base, sel);
      nir_def *res = nir_shuffle(b, intr->src[0].ssa, target);
      nir_def_replace(&intr->def, res);
      return true;
   }
   case nir_intrinsic_masked_swizzle_amd: {
      b->cursor = nir_before_instr(&intr->instr);
      unsigned mask = nir_intrinsic_swizzle_mask(intr);
      uint32_t and_mask = (mask & 0x1fu) | ~0x1fu;
      uint32_t or_mask = (mask >> 5) & 0x1fu;
      uint32_t xor_mask = (mask >> 10) & 0x1fu;
      nir_def *inv = nir_load_subgroup_invocation(b);
      nir_def *target = nir_ixor(b, nir_ior_imm(b, nir_iand_imm(b, inv, and_mask), or_mask), nir_imm_int(b, xor_mask));
      nir_def *res = nir_shuffle(b, intr->src[0].ssa, target);
      nir_def_replace(&intr->def, res);
      return true;
   }
   default:
      return false;
   }
}

static bool
tu_nir_lower_amd_ballot(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, tu_nir_lower_amd_ballot_instr,
                                     nir_metadata_control_flow, NULL);
}

static void
tu_nir_lower_softfloat32(struct tu_device *dev, nir_shader *nir)
{
   tu_init_softfloat32(dev);

   NIR_PASS(_, nir, nir_lower_floats, dev->float32_shader);

   /* Cleanup the result before linking to minimize shader size. */
   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(dev->compiler, &optimize_options, nir);
}

static bool
tu_nir_lower_fp64_small_int_conv_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   unsigned src_bs = nir_src_bit_size(alu->src[0].src);
   unsigned dst_bs = alu->def.bit_size;

   if ((alu->op == nir_op_f2i8 || alu->op == nir_op_f2u8 ||
        alu->op == nir_op_f2i16 || alu->op == nir_op_f2u16) &&
       src_bs == 64) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *res;
      if (alu->op == nir_op_f2i8)
         res = nir_i2i8(b, nir_f2i32(b, src));
      else if (alu->op == nir_op_f2u8)
         res = nir_u2u8(b, nir_f2u32(b, src));
      else if (alu->op == nir_op_f2i16)
         res = nir_i2i16(b, nir_f2i32(b, src));
      else
         res = nir_u2u16(b, nir_f2u32(b, src));
      nir_def_replace(&alu->def, res);
      return true;
   }

   if ((alu->op == nir_op_i2f64 || alu->op == nir_op_u2f64) &&
       (src_bs == 8 || src_bs == 16) && dst_bs == 64) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *res = (alu->op == nir_op_i2f64) ?
         nir_i2f64(b, nir_i2i32(b, src)) :
         nir_u2f64(b, nir_u2u32(b, src));
      nir_def_replace(&alu->def, res);
      return true;
   }

   if ((alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne ||
        alu->op == nir_op_f2f16_rtz) &&
       src_bs == 64) {
      b->cursor = nir_before_instr(&alu->instr);
      bool rtz = alu->op == nir_op_f2f16_rtz ||
                 (alu->op == nir_op_f2f16 &&
                  nir_is_rounding_mode_rtz(b->shader->info.float_controls_execution_mode, 16));
      nir_def *bits = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *sign16 = nir_iand_imm(b, nir_u2u32(b, nir_ushr_imm(b, bits, 48)), 0x8000u);
      nir_def *exp64 = nir_iand_imm(b, nir_u2u32(b, nir_ushr_imm(b, bits, 52)), 0x7ffu);
      nir_def *frac64 = nir_iand_imm(b, bits, 0x000fffffffffffffull);

      /* NaN / Inf (exp64 == 0x7ff) */
      nir_def *is_nan = nir_ine_imm(b, frac64, 0);
      nir_def *nan_payload = nir_u2u32(b, nir_ushr_imm(b, frac64, 42));
      nir_def *nan_inf_val = nir_bcsel(b, is_nan,
                                       nir_ior_imm(b, nan_payload, 0x7e00u),
                                       nir_imm_int(b, 0x7c00u));

      /* Overflow (exp64 > 1038) */
      nir_def *ovf_val = nir_imm_int(b, rtz ? 0x7bffu : 0x7c00u);

      /* Normal (1009 <= exp64 <= 1038) */
      nir_def *norm_exp = nir_isub(b, exp64, nir_imm_int(b, 1008));
      nir_def *norm_mant = nir_u2u32(b, nir_ushr_imm(b, frac64, 42));
      nir_def *norm_res;
      if (rtz) {
         norm_res = nir_iadd(b, nir_ishl_imm(b, norm_exp, 10), norm_mant);
      } else {
         nir_def *norm_rem = nir_iand_imm(b, frac64, (1ull << 42) - 1);
         nir_def *norm_half = nir_imm_int64(b, 1ull << 41);
         nir_def *norm_odd = nir_ine_imm(b, nir_iand_imm(b, norm_mant, 1u), 0);
         nir_def *norm_up = nir_ior(b, nir_ult(b, norm_half, norm_rem),
                                    nir_iand(b, nir_ieq(b, norm_rem, norm_half), norm_odd));
         norm_res = nir_iadd(b, nir_iadd(b, nir_ishl_imm(b, norm_exp, 10), norm_mant),
                             nir_b2i32(b, norm_up));
      }

      /* Subnormal (998 <= exp64 <= 1008) */
      nir_def *sub_exp = nir_umin(b, nir_umax(b, exp64, nir_imm_int(b, 998)),
                                  nir_imm_int(b, 1008));
      nir_def *sub_shift = nir_isub(b, nir_imm_int(b, 1051), sub_exp);
      nir_def *full_sig = nir_ior_imm(b, frac64, 1ull << 52);
      nir_def *sub_mant = nir_u2u32(b, nir_ushr(b, full_sig, sub_shift));
      nir_def *sub_res;
      if (rtz) {
         sub_res = sub_mant;
      } else {
         nir_def *sub_half = nir_ishl(b, nir_imm_int64(b, 1),
                                      nir_iadd_imm(b, sub_shift, -1));
         nir_def *sub_mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int64(b, 1), sub_shift), -1);
         nir_def *sub_rem = nir_iand(b, full_sig, sub_mask);
         nir_def *sub_odd = nir_ine_imm(b, nir_iand_imm(b, sub_mant, 1u), 0);
         nir_def *sub_up = nir_ior(b, nir_ult(b, sub_half, sub_rem),
                                   nir_iand(b, nir_ieq(b, sub_rem, sub_half), sub_odd));
         sub_res = nir_iadd(b, sub_mant, nir_b2i32(b, sub_up));
      }

      nir_def *mag = nir_bcsel(
         b, nir_ieq_imm(b, exp64, 0x7ffu), nan_inf_val,
         nir_bcsel(b, nir_uge_imm(b, exp64, 1039u), ovf_val,
                   nir_bcsel(b, nir_uge_imm(b, exp64, 1009u), norm_res,
                             nir_bcsel(b, nir_uge_imm(b, exp64, 998u), sub_res,
                                       nir_imm_int(b, 0)))));
      nir_def *res = nir_u2u16(b, nir_ior(b, sign16, mag));
      nir_def_replace(&alu->def, res);
      return true;
   }

   if (alu->op == nir_op_f2f64 && src_bs == 16 && dst_bs == 64) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *res = nir_f2f64(b, nir_f2f32(b, src));
      nir_def_replace(&alu->def, res);
      return true;
   }

   return false;
}

static bool
tu_nir_lower_fp64_small_int_conv(nir_shader *nir)
{
   return nir_shader_alu_pass(nir, tu_nir_lower_fp64_small_int_conv_instr,
                              nir_metadata_control_flow, NULL);
}

static bool
tu_nir_fp64_subgroup_filter(const nir_intrinsic_instr *intr, const void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_vote_feq:
      return nir_src_bit_size(intr->src[0]) == 64;
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_partitioned_reduce:
   case nir_intrinsic_partitioned_inclusive_scan:
   case nir_intrinsic_partitioned_exclusive_scan:
      break;
   default:
      return false;
   }
   if (intr->def.bit_size != 64)
      return false;
   nir_op red_op = static_cast<nir_op>(nir_intrinsic_reduction_op(intr));
   return red_op == nir_op_fadd || red_op == nir_op_fmul ||
          red_op == nir_op_fmin || red_op == nir_op_fmax;
}

static void
tu_nir_lower_softfloat64(struct tu_device *dev, nir_shader *nir)
{
   tu_init_softfloat64(dev);

   /* Lower 64-bit float subgroup reductions/scans/votes before softfloat64 so
    * the generated fadd/fmul/fmin/fmax/feq on doubles are lowered to software fp64.
    */
   unsigned max_sg = nir->info.max_subgroup_size
      ? nir->info.max_subgroup_size
      : dev->physical_device->info->threadsize_base *
           (dev->physical_device->expose_double_threadsize ? 2 : 1);
   unsigned sg_size = nir->info.api_subgroup_size
      ? nir->info.api_subgroup_size
      : max_sg;
   nir_lower_subgroups_options fp64_sg_opts = {};
   fp64_sg_opts.subgroup_size = sg_size;
   fp64_sg_opts.ballot_bit_size = 32;
   fp64_sg_opts.ballot_components = MAX2(1u, DIV_ROUND_UP(max_sg, 32));
   fp64_sg_opts.lower_to_scalar = true;
   fp64_sg_opts.lower_vote_feq = true;
   fp64_sg_opts.lower_reduce = true;
   fp64_sg_opts.lower_partitioned = true;
   fp64_sg_opts.filter = tu_nir_fp64_subgroup_filter;
   NIR_PASS(_, nir, nir_lower_subgroups, &fp64_sg_opts);

   /* nir_lower_doubles does not handle 8-bit/16-bit integer <-> fp64 casts. */
   NIR_PASS(_, nir, tu_nir_lower_fp64_small_int_conv);

   NIR_PASS(_, nir, nir_lower_doubles, dev->float64_shader,
            nir_lower_fp64_full_software);

   /* Cleanup the result before linking to minimize shader size. */
   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(dev->compiler, &optimize_options, nir);
}

nir_shader *
tu_spirv_to_nir(struct tu_device *dev,
                void *mem_ctx,
                VkPipelineCreateFlags2KHR pipeline_flags,
                const VkPipelineShaderStageCreateInfo *stage_info,
                const struct tu_shader_key *key,
                mesa_shader_stage stage,
                struct tu_shader_info *info,
                bool use_lds_rq_stack)
{
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);
   const struct vk_properties *props = &dev->physical_device->vk.properties;

   struct spirv_to_nir_options spirv_options = tu_spirv_options;
   spirv_options.sampler_descriptor_size = props->samplerDescriptorSize;
   spirv_options.sampler_descriptor_alignment = props->samplerDescriptorAlignment;
   spirv_options.image_descriptor_size = props->imageDescriptorSize;
   spirv_options.image_descriptor_alignment = props->imageDescriptorAlignment;
   spirv_options.buffer_descriptor_size = props->bufferDescriptorSize;
   spirv_options.buffer_descriptor_alignment = props->bufferDescriptorAlignment;
   spirv_options.amd_gcn_shader = dev->vk.enabled_extensions.AMD_gcn_shader;
   spirv_options.amd_shader_ballot = dev->vk.enabled_extensions.AMD_shader_ballot;
   spirv_options.amd_trinary_minmax = dev->vk.enabled_extensions.AMD_shader_trinary_minmax;

   nir_shader *nir;
   VkResult result =
      vk_pipeline_shader_stage_to_nir(&dev->vk, pipeline_flags, stage_info,
                                      &spirv_options, nir_options,
                                      mem_ctx, &nir);
   if (result != VK_SUCCESS)
      return NULL;

   tu_nir_handle_abort(nir, dev);

   if (stage == MESA_SHADER_FRAGMENT) {
      bool progress = false;
      NIR_PASS(progress, nir, nir_lower_terminate_to_demote);
      if (progress) {
         NIR_PASS(_, nir, nir_lower_halt_to_return);
         NIR_PASS(_, nir, nir_lower_returns);
      }
   }

   /* ir3 uses num_ubos and num_ssbos to track the number of *bindful*
    * UBOs/SSBOs, but spirv_to_nir sets them to the total number of objects
    * which is useless for us, so reset them here.
    */
   nir->info.num_ubos = 0;
   nir->info.num_ssbos = 0;

   if (pipeline_flags & VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT) {
      info->uses_descriptor_heaps = true;
      const VkShaderDescriptorSetAndBindingMappingInfoEXT *desc_map =
         vk_find_struct_const(stage_info->pNext,
                              SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT);
      const vk_nir_lower_descriptor_heaps_options heap_options = {
         .max_push_data_size = MAX_PUSH_CONSTANTS_SIZE,
      };
      struct vk_sampler_state_array embedded_arr = {};
      bool heaps_progress = false;
      NIR_PASS(heaps_progress, nir, vk_nir_lower_descriptor_heaps,
               desc_map, &heap_options, &embedded_arr);
      if (heaps_progress) {
         NIR_PASS(_, nir, nir_remove_dead_variables,
                  nir_var_uniform | nir_var_image, NULL);
         NIR_PASS(_, nir, nir_opt_dce);
      }
      if (embedded_arr.sampler_count > 0) {
         info->embedded_sampler_count = embedded_arr.sampler_count;
         info->embedded_samplers = ralloc_array(mem_ctx, struct vk_sampler_state,
                                                embedded_arr.sampler_count);
         memcpy(info->embedded_samplers, embedded_arr.samplers,
                embedded_arr.sampler_count * sizeof(struct vk_sampler_state));
      }
      vk_sampler_state_array_finish(&embedded_arr);
   }

   if (dev->physical_device->compiler_options.compute_round_robin) {
      nir->info.occupancy_bounded_workgroup_fairness = true;
   }

   if (TU_DEBUG(NIR)) {
      fprintf(stderr, "translated nir:\n");
      nir_print_shader(nir, stderr);
   }

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   /* Older glslang missing bf6efd0316d8 ("SPV: Fix #2293: keep relaxed
    * precision on arg passed to relaxed param") will pass function args through
    * a highp temporary, so we need the nir_opt_find_array_copies() and a copy
    * prop before we lower mediump vars, or you'll be unable to optimize out
    * array copies after lowering.  We do this before splitting copies, since
    * that works against nir_opt_find_array_copies().
    * */
   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);

   if (stage == MESA_SHADER_FRAGMENT) {
      /* We currently assume gl_PrimitiveID lives in a varying in fragment
       * shaders but spirv_to_nir gives us a sysval.
       */
      const nir_lower_sysvals_to_varyings_options sysval_options = {
         .primitive_id = true,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysval_options);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if (nir->info.ray_queries > 0) {
      NIR_PASS(_, nir, nir_opt_ray_queries);
      NIR_PASS(_, nir, nir_opt_ray_query_ranges);
   }
   NIR_PASS(_, nir, tu_nir_lower_ray_queries,
            dev->vk.enabled_extensions.KHR_opacity_micromap,
            use_lds_rq_stack,
            dev->physical_device->info->cs_shared_mem_size);

   if (mesa_shader_stage_uses_workgroup(nir->info.stage) &&
       nir->info.cs.has_cooperative_matrix) {
      const unsigned subgroup_size =
         dev->physical_device->info->threadsize_base *
         (dev->physical_device->expose_double_threadsize ? 2 : 1);
      NIR_PASS(_, nir, tu_nir_lower_cooperative_matrix, subgroup_size,
               dev->compiler->nir_options.has_bffmad_mixed_ir3);
   }

   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_memcpy);

   NIR_PASS(_, nir, nir_lower_mediump_vars,
            nir_var_function_temp | nir_var_shader_temp | nir_var_mem_shared);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   NIR_PASS(_, nir, nir_lower_system_values);
   {
      const uint32_t core_count = MAX2(dev->physical_device->info->num_ccu, 1u);
      const uint32_t sg_size = dev->physical_device->info->threadsize_base *
         (dev->physical_device->expose_double_threadsize ? 2 : 1);
      const uint32_t warps_per_core = dev->physical_device->info->fibers_per_sp
         ? MAX2(dev->physical_device->info->fibers_per_sp / sg_size, 1u)
         : MAX2(dev->physical_device->info->max_waves, 1u);
      NIR_PASS(_, nir, nir_inline_sysval, nir_intrinsic_load_core_count_arm, core_count);
      NIR_PASS(_, nir, nir_inline_sysval, nir_intrinsic_load_core_max_id_arm, core_count - 1);
      NIR_PASS(_, nir, nir_inline_sysval, nir_intrinsic_load_sm_count_nv, core_count);
      NIR_PASS(_, nir, nir_inline_sysval, nir_intrinsic_load_warps_per_sm_nv, warps_per_core);
      NIR_PASS(_, nir, nir_inline_sysval, nir_intrinsic_load_warp_max_id_arm, warps_per_core - 1);
   }
   NIR_PASS(_, nir, nir_lower_is_helper_invocation);
   NIR_PASS(_, nir, tu_nir_lower_interlock);
   NIR_PASS(_, nir, tu_nir_lower_fully_covered);

   if (key->lower_view_index_to_device_index)
      NIR_PASS(_, nir, nir_lower_view_index_to_device_index);

   NIR_PASS(_, nir, tu_nir_lower_cube_amd);
   NIR_PASS(_, nir, tu_nir_lower_f16dot2);
   NIR_PASS(_, nir, tu_nir_lower_amd_ballot);
   NIR_PASS(_, nir, tu_nir_lower_fp8);

   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(dev->compiler, &optimize_options, nir);

   nir_opt_peephole_select_options peephole_select_options = {
      .limit = 0,
      .discard_ok = true,
   };
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);

   if (nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 32)) {
      tu_nir_lower_softfloat32(dev, nir);
   }

   NIR_PASS(_, nir, tu_nir_lower_ffma);

   if (nir->info.bit_sizes_float & 64) {
      tu_nir_lower_softfloat64(dev, nir);
   }

   return nir;
}

static void
lower_load_push_constant(struct tu_device *dev,
                         nir_builder *b,
                         nir_intrinsic_instr *instr,
                         struct tu_shader *shader,
                         const struct tu_pipeline_layout *layout,
                         uint32_t push_consts_offset_vec4)
{
   uint32_t base = nir_intrinsic_base(instr);
   assert(base % 4 == 0);

   if (tu6_shared_constants_enable(layout, dev->compiler)) {
      /* All stages share the same range.  We could potentially add
       * push_constant_offset to layout and apply it, but this is good for
       * now.
       */
      base += dev->compiler->shared_consts_base_offset * 4;
   } else {
      assert(base >= shader->const_state.push_consts.lo_dwords);
      base -= shader->const_state.push_consts.lo_dwords;
      base += push_consts_offset_vec4 * 4;
   }

   nir_def *load =
      nir_load_const_ir3(b, instr->num_components, instr->def.bit_size,
                         nir_ushr_imm(b, instr->src[0].ssa, 2), .base = base);

   nir_def_replace(&instr->def, load);
}

static void
lower_vulkan_resource_index(struct tu_device *dev, nir_builder *b,
                            nir_intrinsic_instr *instr,
                            struct tu_shader *shader,
                            const struct tu_pipeline_layout *layout)
{
   struct ir3_compiler *compiler = dev->compiler;
   nir_def *vulkan_idx = instr->src[0].ssa;

   unsigned set = nir_intrinsic_desc_set(instr);
   unsigned binding = nir_intrinsic_binding(instr);
   struct tu_descriptor_set_layout *set_layout = layout->set[set].layout;
   struct tu_descriptor_set_binding_layout *binding_layout =
      &set_layout->binding[binding];
   nir_def *base;

   if (binding_layout->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      return;

   shader->active_desc_sets |= 1u << set;

   if (vk_descriptor_type_is_dynamic(binding_layout->type)) {
      int offset = 0;
      for (unsigned i = 0; i < set; i++) {
         if (shader->dynamic_descriptor_sizes[i] >= 0) {
            offset += shader->dynamic_descriptor_sizes[i];
         } else {
            offset = -1;
            break;
         }
      }

      if (offset < 0) {
         /* With independent sets, we don't know
          * layout->set[set].dynamic_offset_start until after link time which
          * with fast linking means after the shader is compiled. We have to
          * get it from the const file instead.
          */
         base = nir_imm_int(b, binding_layout->dynamic_offset_offset / (4 * FDL6_TEX_CONST_DWORDS));
         nir_def *dynamic_offset_start;
         if (compiler->info->props.load_shader_consts_via_preamble) {
            dynamic_offset_start =
               ir3_load_driver_ubo(b, 1, &shader->const_state.dynamic_offsets_ubo, set);
         } else {
            dynamic_offset_start = nir_load_const_ir3(
               b, 1, 32, nir_imm_int(b, 0),
               .base = shader->const_state.dynamic_offset_loc + set);
         }
         base = nir_iadd(b, base, dynamic_offset_start);
      } else {
         base = nir_imm_int(b, (offset +
            binding_layout->dynamic_offset_offset) / (4 * FDL6_TEX_CONST_DWORDS));
      }
      assert(dev->physical_device->reserved_set_idx >= 0);
      set = dev->physical_device->reserved_set_idx;
   } else
      base = nir_imm_int(b, binding_layout->offset / (4 * FDL6_TEX_CONST_DWORDS));

   unsigned stride = binding_layout->size / (4 * FDL6_TEX_CONST_DWORDS);
   assert(util_is_power_of_two_nonzero(stride));
   nir_def *shift = nir_imm_int(b, util_logbase2(stride));

   nir_def *def = nir_vec3(b, nir_imm_int(b, set),
                               nir_iadd(b, base,
                                        nir_ishl(b, vulkan_idx, shift)),
                               shift);

   nir_def_replace(&instr->def, def);
}

static void
lower_vulkan_resource_reindex(nir_builder *b, nir_intrinsic_instr *instr)
{
   nir_def *old_index = instr->src[0].ssa;
   nir_def *delta = instr->src[1].ssa;
   nir_def *shift = nir_channel(b, old_index, 2);

   nir_def *new_index =
      nir_vec3(b, nir_channel(b, old_index, 0),
               nir_iadd(b, nir_channel(b, old_index, 1),
                        nir_ishl(b, delta, shift)),
               shift);

   nir_def_replace(&instr->def, new_index);
}

static void
lower_load_vulkan_descriptor(nir_builder *b, nir_intrinsic_instr *intrin)
{
   nir_def *old_index = intrin->src[0].ssa;
   /* Loading the descriptor happens as part of the load/store instruction so
    * this is a no-op. We just need to turn the shift into an offset of 0.
    */
   nir_def *new_index =
      nir_vec3(b, nir_channel(b, old_index, 0),
               nir_channel(b, old_index, 1),
               nir_imm_int(b, 0));
   nir_def_replace(&intrin->def, new_index);
}

static nir_def *
bindless_resource_ir3(nir_builder *b, unsigned base, nir_def *desc_offset,
                      bool can_speculate_descriptor)
{
   return nir_bindless_resource_ir3(b, 32, desc_offset,
                                    .desc_set = base,
                                    .access = can_speculate_descriptor ?
                                    ACCESS_CAN_SPECULATE :
                                    static_cast<gl_access_qualifier>(0));
}

static bool
lower_ssbo_ubo_intrinsic(struct tu_device *dev,
                         nir_builder *b, nir_intrinsic_instr *intrin)
{
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intrin->intrinsic];

   /* The bindless base is part of the instruction, which means that part of
    * the "pointer" has to be constant. We solve this in the same way the blob
    * does, by generating a bunch of if-statements. In the usual case where
    * the descriptor set is constant we can skip that, though).
    */

   unsigned buffer_src;
   if (intrin->intrinsic == nir_intrinsic_store_ssbo) {
      /* This has the value first */
      buffer_src = 1;
   } else {
      buffer_src = 0;
   }

   /* Don't lower non-bindless UBO loads of driver params */
   if (intrin->src[buffer_src].ssa->num_components == 1)
      return false;

   nir_scalar scalar_idx = nir_scalar_resolved(intrin->src[buffer_src].ssa, 0);
   nir_def *descriptor_idx = nir_channel(b, intrin->src[buffer_src].ssa, 1);

   if (intrin->intrinsic == nir_intrinsic_load_ubo &&
       dev->physical_device->compiler_options.allow_oob_indirect_ubo_loads) {
      nir_scalar offset = nir_scalar_resolved(intrin->src[1].ssa, 0);
      if (!nir_scalar_is_const(offset)) {
         nir_intrinsic_set_range(intrin, ~0);
      }
   }

   nir_def *results[MAX_SETS] = { NULL };

   if (nir_scalar_is_const(scalar_idx)) {
      bool can_speculate_descriptor = intrin->instr.pass_flags;
      nir_def *bindless =
         bindless_resource_ir3(b, nir_scalar_as_uint(scalar_idx),
                               descriptor_idx, can_speculate_descriptor);
      nir_src_rewrite(&intrin->src[buffer_src], bindless);
      return true;
   }

   nir_def *base_idx = nir_mov_scalar(b, scalar_idx);
   for (unsigned i = 0; i < dev->physical_device->info->props.max_sets; i++) {
      /* if (base_idx == i) { ... */
      nir_if *nif = nir_push_if(b, nir_ieq_imm(b, base_idx, i));

      nir_def *bindless = bindless_resource_ir3(b, i, descriptor_idx, false);

      nir_intrinsic_instr *copy =
         nir_intrinsic_instr_create(b->shader, intrin->intrinsic);

      copy->num_components = intrin->num_components;

      for (unsigned src = 0; src < info->num_srcs; src++) {
         if (src == buffer_src)
            copy->src[src] = nir_src_for_ssa(bindless);
         else
            copy->src[src] = nir_src_for_ssa(intrin->src[src].ssa);
      }

      for (unsigned idx = 0; idx < info->num_indices; idx++) {
         copy->const_index[idx] = intrin->const_index[idx];
      }

      if (info->has_dest) {
         nir_def_init(&copy->instr, &copy->def,
                      intrin->def.num_components,
                      intrin->def.bit_size);
         results[i] = &copy->def;
      }

      nir_builder_instr_insert(b, &copy->instr);

      /* } else { ... */
      nir_push_else(b, nif);
   }

   nir_def *result =
      nir_undef(b, intrin->def.num_components, intrin->def.bit_size);
   for (int i = dev->physical_device->info->props.max_sets - 1; i >= 0; i--) {
      nir_pop_if(b, NULL);
      if (info->has_dest)
         result = nir_if_phi(b, results[i], result);
   }

   if (info->has_dest)
      nir_def_rewrite_uses(&intrin->def, result);
   nir_instr_remove(&intrin->instr);
   return true;
}

/* Returns whether the descriptor contents can be speculatively prefetched.
 *
 * This is true whenever the access is definitely within bounds of the
 * descriptor array, because the descriptor array must be backed by valid
 * memory. If it wasn't definitely in bounds, then speculating that load
 * outside of a potential bounds check conditional or executing it when the
 * shader has 0 invocations could cause a fault from accessing outside of the
 * descriptor set.
 *
 * This is necessary but not sufficient for the loaded descriptor to be used
 * speculatively, see can_speculate_resource() for that.
 */
static bool
can_speculate_descriptor_load(nir_src array_index,
                              const struct tu_descriptor_set_layout *set_layout,
                              unsigned binding)
{
   return nir_src_is_const(array_index) &&
       (!set_layout->has_variable_descriptors ||
        binding != set_layout->binding_count - 1) &&
       nir_src_as_uint(array_index) < set_layout->binding[binding].array_size;
}

static nir_def *
build_bindless(struct tu_device *dev, nir_builder *b,
               nir_deref_instr *deref, unsigned combined_descriptor_offset,
               struct tu_shader *shader,
               const struct tu_pipeline_layout *layout,
               uint32_t read_only_input_attachments,
               bool dynamic_renderpass,
               bool *descriptor_valid)
{
   nir_variable *var = nir_deref_instr_get_variable(deref);

   unsigned set = var->data.descriptor_set;
   unsigned binding = var->data.binding;
   const struct tu_descriptor_set_layout *set_layout =
      layout->set[set].layout;
   const struct tu_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   shader->active_desc_sets |= 1u << set;

   nir_def *desc_offset;
   unsigned descriptor_stride;
   unsigned offset = 0;
   /* Samplers come second in combined image/sampler descriptors, see
      * write_combined_image_sampler_descriptor().
      */
   if (bind_layout->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      offset = combined_descriptor_offset;
   }
   desc_offset =
      nir_imm_int(b, (bind_layout->offset / (4 * FDL6_TEX_CONST_DWORDS)) +
                  offset);
   descriptor_stride = bind_layout->size / (4 * FDL6_TEX_CONST_DWORDS);

   bool can_speculate_descriptor = true;

   if (deref->deref_type != nir_deref_type_var) {
      assert(deref->deref_type == nir_deref_type_array);

      nir_def *arr_index = deref->arr.index.ssa;
      desc_offset = nir_iadd(b, desc_offset,
                             nir_imul_imm(b, arr_index, descriptor_stride));
      can_speculate_descriptor =
         can_speculate_descriptor_load(deref->arr.index, set_layout, binding);
   }

   *descriptor_valid = !bind_layout->partially_bound &&
      can_speculate_descriptor;

   return bindless_resource_ir3(b, set, desc_offset, can_speculate_descriptor);
}

/* Loads num_dwords dwords of a bindless descriptor, starting at first_dword,
 * from the descriptor set memory, using the descriptor set base addresses
 * provided in shader consts.
 */
static nir_def *
load_descriptor_dwords(nir_builder *b,
                       nir_def *desc,
                       struct tu_device *dev,
                       struct tu_shader *shader,
                       unsigned first_dword,
                       unsigned num_dwords)
{
   assert(nir_def_is_intrinsic(desc));
   nir_intrinsic_instr *bindless = nir_def_as_intrinsic(desc);
   assert(bindless->intrinsic == nir_intrinsic_bindless_resource_ir3);

   nir_def *set_base;

   if (dev->compiler->info->props.load_shader_consts_via_preamble) {
      set_base =
         ir3_load_driver_ubo(b, 2, &shader->const_state.bindless_base_addrs_ubo, nir_intrinsic_desc_set(bindless) * 2);
   } else {
      const unsigned dword_base =
         shader->const_state.bindless_base_const_offset_vec4 * 4 + nir_intrinsic_desc_set(bindless) * 2;

      set_base = nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0), .base = dword_base);
   }

   nir_def *descriptor_offset =
      nir_iadd_imm(b, nir_imul_imm(b, bindless->src[0].ssa, FDL6_TEX_CONST_DWORDS * 4), first_dword * 4);
   return nir_load_global_offset(
      b, num_dwords, 32, nir_pack_64_2x32(b, set_base), descriptor_offset,
      .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
      .align_mul = 4, .align_offset = 0);
}

static nir_def *
build_encoded_buffer_size(nir_builder *b, nir_def *desc, struct tu_device *dev, struct tu_shader *shader)
{
   if (dev->compiler->info->props.has_resbase)
      return nir_resbase_ir3(b, 32, desc);

   return load_descriptor_dwords(b, desc, dev, shader, FDL6_EMULATED_BUFFER_SIZE_DWORD, 2);
}

static nir_def *
build_texel_buffer_size(
   nir_builder *b, nir_def *desc, struct tu_device *dev, struct tu_shader *shader, nir_def **offset_out)
{
   nir_def *encoded_data = build_encoded_buffer_size(b, desc, dev, shader);
   nir_def *encoded_data_lo = nir_channel(b, encoded_data, 0);
   nir_def *encoded_data_hi = nir_channel(b, encoded_data, 1);

   nir_def *size_lo = nir_ishr_imm(b, encoded_data_lo, 6);
   nir_def *size_hi = nir_ishl_imm(b, encoded_data_hi, 20);
   nir_def *size = nir_iand_imm(b, nir_ior(b, size_lo, size_hi),
                                TU_D3D12_MAX_TEXEL_BUFFER_ELEMENTS);

   if (offset_out)
      *offset_out = nir_ishr_imm(b, encoded_data_hi, 10);

   return size;
}

static nir_def *
build_texel_buffer_as_image_coords(
   nir_builder *b, nir_def *offset, nir_def *desc, struct tu_device *dev, struct tu_shader *shader)
{
   nir_def *base_offset = nullptr;
   nir_def *real_size = build_texel_buffer_size(b, desc, dev, shader, &base_offset);
   nir_def *oob = nir_uge(b, offset, real_size);

   offset = nir_iadd(b, offset, base_offset);

   nir_def *x = nir_umod_imm(b, offset, TU_TEXEL_BUFFER_MAX_WIDTH);
   nir_def *tmp = nir_udiv_imm(b, offset, TU_TEXEL_BUFFER_MAX_WIDTH);
   nir_def *y = nir_umod_imm(b, tmp, TU_TEXEL_BUFFER_MAX_HEIGHT);
   nir_def *z = nir_udiv_imm(b, tmp, TU_TEXEL_BUFFER_MAX_HEIGHT);

   /* If the read is out of bounds of the actual texel buffer's size, set Z to
    * a larger depth than the emulated descriptor could have, so that we get
    * normal out-of-bounds access behavior.
    */
   z = nir_bcsel(b, oob, nir_imm_int(b, 0xff), z);

   nir_def *coord3d = nir_vec3(b, x, y, z);
   return coord3d;
}

static void
lower_texel_buffers_to_image(
   nir_builder *b, nir_intrinsic_instr *instr, nir_def *bindless, struct tu_device *dev, struct tu_shader *shader)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap: {
      b->cursor = nir_before_instr(&instr->instr);

      nir_def *coord = nir_channel(b, instr->src[1].ssa, 0);
      nir_def *coord3d = build_texel_buffer_as_image_coords(b, coord, bindless, dev, shader);
      nir_src_rewrite(&instr->src[1], nir_pad_vector(b, coord3d, 4));
      nir_intrinsic_set_image_dim(instr, GLSL_SAMPLER_DIM_3D);
      break;
   }
   case nir_intrinsic_bindless_image_size: {
      nir_def_replace(&instr->def, build_texel_buffer_size(b, bindless, dev, shader, nullptr));
      break;
   }
   default:
      break;
   }
}

static void
lower_image_deref(struct tu_device *dev, nir_builder *b,
                  nir_intrinsic_instr *instr, struct tu_shader *shader,
                  const struct tu_pipeline_layout *layout)
{
   bool descriptor_valid = true;
   nir_deref_instr *deref = nir_src_as_deref(instr->src[0]);
   nir_def *bindless = build_bindless(dev, b, deref, 0, shader, layout, 0, false,
                                      &descriptor_valid);
   if ((instr->intrinsic == nir_intrinsic_image_deref_load ||
        instr->intrinsic == nir_intrinsic_image_deref_sparse_load ||
        instr->intrinsic == nir_intrinsic_image_deref_size ||
        instr->intrinsic == nir_intrinsic_image_deref_samples) &&
       descriptor_valid) {
      nir_intrinsic_set_access(instr,
                               static_cast<gl_access_qualifier>(nir_intrinsic_access(instr) |
                                                                ACCESS_CAN_SPECULATE));
   }

   nir_rewrite_image_intrinsic(instr, bindless,
                               nir_image_intrinsic_type_bindless);

   if (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
       nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_BUF) {
      lower_texel_buffers_to_image(b, instr, bindless, dev, shader);
   }
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *instr,
                struct tu_device *dev,
                struct tu_shader *shader,
                const struct tu_pipeline_layout *layout,
                struct ir3_const_allocations *const_allocs)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      lower_load_push_constant(
         dev, b, instr, shader, layout,
         const_allocs->consts[IR3_CONST_ALLOC_PUSH_CONSTS].offset_vec4);
      return true;

   case nir_intrinsic_load_uniform: {
      nir_def *val = ir3_load_driver_ubo(
         b, instr->def.num_components, &shader->const_state.rt_params_ubo,
         nir_intrinsic_base(instr) / 4);
      nir_def_replace(&instr->def, val);
      return true;
   }

   case nir_intrinsic_load_vulkan_descriptor:
      lower_load_vulkan_descriptor(b, instr);
      return true;

   case nir_intrinsic_load_heap_descriptor: {
      nir_def *desc_idx = nir_ishr_imm(b, instr->src[0].ssa, 6);
      nir_def *val = instr->def.num_components == 2 ?
         nir_vec2(b, nir_imm_int(b, TU_HEAP_RESOURCE), desc_idx) :
         nir_vec3(b, nir_imm_int(b, TU_HEAP_RESOURCE), desc_idx, nir_imm_int(b, 0));
      nir_def_replace(&instr->def, val);
      return true;
   }

   case nir_intrinsic_load_resource_heap_data: {
      nir_def *set_base;
      if (dev->compiler->info->props.load_shader_consts_via_preamble) {
         set_base = ir3_load_driver_ubo(
            b, 2, &shader->const_state.bindless_base_addrs_ubo, TU_HEAP_RESOURCE * 2);
      } else {
         const unsigned dword_base =
            shader->const_state.bindless_base_const_offset_vec4 * 4 +
            TU_HEAP_RESOURCE * 2;
         set_base = nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0),
                                       .base = dword_base);
      }
      nir_def *val = nir_load_global_offset(
         b, instr->def.num_components, instr->def.bit_size,
         nir_pack_64_2x32(b, set_base), instr->src[0].ssa,
         .access = static_cast<enum gl_access_qualifier>(
            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
         .align_mul = nir_intrinsic_align_mul(instr),
         .align_offset = nir_intrinsic_align_offset(instr));
      nir_def_replace(&instr->def, val);
      return true;
   }

   case nir_intrinsic_vulkan_resource_index:
      lower_vulkan_resource_index(dev, b, instr, shader, layout);
      return true;
   case nir_intrinsic_vulkan_resource_reindex:
      lower_vulkan_resource_reindex(b, instr);
      return true;

   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_uav_ir3:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      return lower_ssbo_ubo_intrinsic(dev, b, instr);

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
      lower_image_deref(dev, b, instr, shader, layout);
      return true;

   case nir_intrinsic_image_heap_load:
   case nir_intrinsic_image_heap_sparse_load:
   case nir_intrinsic_image_heap_store:
   case nir_intrinsic_image_heap_atomic:
   case nir_intrinsic_image_heap_atomic_swap:
   case nir_intrinsic_image_heap_size:
   case nir_intrinsic_image_heap_samples: {
      nir_def *bindless =
         bindless_resource_ir3(b, TU_HEAP_RESOURCE,
                               nir_ishr_imm(b, instr->src[0].ssa, 6), false);
      nir_rewrite_image_intrinsic(instr, bindless,
                                  nir_image_intrinsic_type_bindless);
      if (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
          nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_BUF) {
         lower_texel_buffers_to_image(b, instr, bindless, dev, shader);
      }
      return true;
   }

   case nir_intrinsic_load_frag_size_ir3:
   case nir_intrinsic_load_frag_offset_ir3:
   case nir_intrinsic_load_gmem_frag_scale_ir3:
   case nir_intrinsic_load_gmem_frag_offset_ir3: {
      if (!dev->compiler->info->props.load_shader_consts_via_preamble)
         return false;

      unsigned param;
      switch (instr->intrinsic) {
      case nir_intrinsic_load_frag_size_ir3:
         param = IR3_DP_FS(frag_size);
         break;
      case nir_intrinsic_load_frag_offset_ir3:
         param = IR3_DP_FS(frag_offset);
         break;
      case nir_intrinsic_load_gmem_frag_scale_ir3:
         param = IR3_DP_FS(gmem_frag_scale);
         break;
      case nir_intrinsic_load_gmem_frag_offset_ir3:
         param = IR3_DP_FS(gmem_frag_offset);
         break;
      default:
         UNREACHABLE("bad intrinsic");
      }

      unsigned base = param - IR3_DP_FS_DYNAMIC;

      nir_def *view = instr->src[0].ssa;
      nir_def *offset = nir_imul_imm(b, view, 2);
      nir_def *result =
         ir3_load_driver_ubo_indirect(b, 2, &shader->const_state.fdm_ubo,
                                      base, offset, nir_intrinsic_range(instr) * 2);

      nir_def_replace(&instr->def, result);
      return true;
   }
   case nir_intrinsic_load_frag_invocation_count:
   case nir_intrinsic_load_alpha_to_coverage_enable_ir3:
   case nir_intrinsic_load_advanced_blend_enables_ir3:
   case nir_intrinsic_load_bary_flags_ir3: {
      if (!dev->compiler->info->props.load_shader_consts_via_preamble)
         return false;

      unsigned offset;
      switch (instr->intrinsic) {
      case nir_intrinsic_load_frag_invocation_count:
         offset = IR3_DP_FS(frag_invocation_count);
         break;
      case nir_intrinsic_load_alpha_to_coverage_enable_ir3:
         offset = IR3_DP_FS(alpha_to_coverage_enable);
         break;
      case nir_intrinsic_load_advanced_blend_enables_ir3:
         offset = IR3_DP_FS(advanced_blend_enables);
         break;
      case nir_intrinsic_load_bary_flags_ir3:
         offset = IR3_DP_FS(bary_flags);
         break;
      default:
         UNREACHABLE("bad fs param intrinsic");
      }
      nir_def *result =
         ir3_load_driver_ubo(b, 1, &shader->const_state.fdm_ubo,
                             offset - IR3_DP_FS_DYNAMIC);

      nir_def_replace(&instr->def, result);
      return true;
   }

   default:
      return false;
   }
}

static void
lower_tex_subsampled(const struct tu_sampler *sampler,
                     struct tu_device *dev,
                     struct tu_shader *shader,
                     const struct tu_pipeline_layout *layout,
                     nir_builder *b,
                     nir_tex_instr *tex)
{
   /* Only these ops are allowed with subsampled images */
   if (tex->op != nir_texop_tex &&
       tex->op != nir_texop_txl)
      return;

   b->cursor = nir_before_instr(&tex->instr);

   bool descriptor_valid = true;

   int tex_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   assert(tex_src_idx >= 0);
   nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);
   nir_def *bindless = build_bindless(dev, b, deref, 2, shader, layout,
                                      0, /* read_only_input_attachments (not used) */
                                      false, /* dynamic_renderpass (not used)*/
                                      &descriptor_valid);

   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *coord_xy = nir_channels(b, coord, 0x3);
   nir_def *layer = NULL;
   if (coord->num_components > 2)
      layer = nir_channel(b, coord, 2);

   /* In order to avoid problems in the math for finding the bin with
    * an x or y coordinate of exactly 1.0, where we would overflow into the
    * next bin, we have to clamp to some 1.0 - epsilon. The largest possible
    * framebuffer is 2^14 pixels currently, and we cannot shift the coordinate
    * to before the pixel center, so we use 2^-15.
    */
   const float epsilon = 0x1p-15f;
   nir_def *clamped_coord_xy =
      nir_fmax(b, nir_fmin(b, coord_xy, nir_imm_float(b, 1.0f - epsilon)),
               nir_imm_float(b, 0.0));

   nir_def *clamped_coord = clamped_coord_xy;
   if (layer) {
      clamped_coord = nir_vec3(b, nir_channel(b, clamped_coord_xy, 0),
                               nir_channel(b, clamped_coord_xy, 1),
                               layer);
   }

   nir_def *transformed_coord_xy =
      tu_get_subsampled_coordinates(b, clamped_coord, bindless,
                                    descriptor_valid);

   /* Due to VUID-VkSamplerCreateInfo-flags-02577 we only have to handle
    * CLAMP_TO_EDGE and CLAMP_TO_BORDER. We implicitly do CLAMP_TO_EDGE to
    * prevent OOB accesses to the metadata anyway, so we just fixup the
    * coordinates to pass the original coordinates if OOB.
    */
   if (sampler->vk.address_mode_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
      nir_def *x = nir_channel(b, coord, 0);
      nir_def *oob = nir_fneu(b, nir_fsat(b, x), x);
      transformed_coord_xy =
         nir_vec2(b, nir_bcsel(b, oob, x,
                               nir_channel(b, transformed_coord_xy, 0)),
                  nir_channel(b, transformed_coord_xy, 1));
   }

   if (sampler->vk.address_mode_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
      nir_def *y = nir_channel(b, coord, 1);
      nir_def *oob = nir_fneu(b, nir_fsat(b, y), y);
      transformed_coord_xy =
         nir_vec2(b, nir_channel(b, transformed_coord_xy, 0),
                  nir_bcsel(b, oob, y,
                               nir_channel(b, transformed_coord_xy, 1)));
   }

   nir_def *transformed_coord = transformed_coord_xy;
   if (layer) {
      transformed_coord = nir_vec3(b, nir_channel(b, transformed_coord_xy, 0),
                                   nir_channel(b, transformed_coord_xy, 1),
                                   layer);
   }

   nir_tex_instr_add_src(tex, nir_tex_src_coord, transformed_coord);
}

static void
lower_tex_ycbcr(const struct vk_ycbcr_conversion_state *ycbcr_sampler,
                nir_builder *builder,
                nir_tex_instr *tex)
{
   if (ycbcr_sampler->ycbcr_model == VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY)
      return;

   /* Skip if not actually a YCbCr format.  CtsGraphics, for example, tries to create
    * YcbcrConversions for RGB formats.
    */
   if (!vk_format_get_ycbcr_info(ycbcr_sampler->format))
      return;

   builder->cursor = nir_after_instr(&tex->instr);

   uint8_t bits = vk_format_get_bpc(ycbcr_sampler->format);
   uint32_t bpcs[3] = {bits, bits, bits}; /* We only support uniform formats */
   nir_def *result = nir_convert_ycbcr_to_rgb(builder,
                                              ycbcr_sampler->ycbcr_model,
                                              ycbcr_sampler->ycbcr_range,
                                              &tex->def,
                                              bpcs);
   nir_def_rewrite_uses_after(&tex->def, result);

   builder->cursor = nir_before_instr(&tex->instr);
}

static void
lower_tex_immutable(struct tu_device *dev,
                    struct tu_shader *shader,
                    const struct tu_pipeline_layout *layout,
                    nir_builder *builder,
                    nir_tex_instr *tex)
{
   int deref_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (deref_src_idx < 0)
      return;
   nir_deref_instr *deref = nir_src_as_deref(tex->src[deref_src_idx].src);

   nir_variable *var = nir_deref_instr_get_variable(deref);
   const struct tu_descriptor_set_layout *set_layout =
      layout->set[var->data.descriptor_set].layout;
   const struct tu_descriptor_set_binding_layout *binding =
      &set_layout->binding[var->data.binding];

   /* For the following instructions, we don't apply any change */
   if (tex->op == nir_texop_txs ||
       tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_lod)
      return;

   unsigned array_index = 0;
   if (deref->deref_type != nir_deref_type_var) {
      assert(deref->deref_type == nir_deref_type_array);
      if (!nir_src_is_const(deref->arr.index))
         return;
      array_index = nir_src_as_uint(deref->arr.index);
      array_index = MIN2(array_index, binding->array_size - 1);
   }

   const struct vk_ycbcr_conversion_state *ycbcr_samplers =
      tu_immutable_ycbcr_samplers(set_layout, binding);
   if (ycbcr_samplers) {
      const struct vk_ycbcr_conversion_state *ycbcr_sampler = ycbcr_samplers + array_index;
      lower_tex_ycbcr(ycbcr_sampler, builder, tex);
   }

   const struct tu_sampler *samplers =
      tu_immutable_samplers(set_layout, binding);
   if (samplers) {
      const struct tu_sampler *sampler = samplers + array_index;
      if (sampler->vk.flags & VK_SAMPLER_CREATE_SUBSAMPLED_BIT_EXT)
         lower_tex_subsampled(sampler, dev, shader, layout, builder, tex);
   }
}

static void
lower_tex_texel_buffer_to_image(
   nir_builder *b, nir_tex_instr *tex, uint32_t tex_bindless_idx, struct tu_device *dev, struct tu_shader *shader)
{
   if (tex->op == nir_texop_txf) {
      int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (coord_idx >= 0) {
         nir_def *coord = tex->src[coord_idx].src.ssa;
         if (coord->num_components > 1)
            coord = nir_channel(b, coord, 0);
         nir_def *coord3d =
            build_texel_buffer_as_image_coords(b, coord, tex->src[tex_bindless_idx].src.ssa, dev, shader);
         nir_src_rewrite(&tex->src[coord_idx].src, coord3d);

         tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
         tex->coord_components = 3;
      }
   } else if (tex->op == nir_texop_txs) {
      nir_def_replace(&tex->def, build_texel_buffer_size(b, tex->src[tex_bindless_idx].src.ssa, dev, shader, nullptr));
   }
}

static bool
lower_tex_impl(nir_builder *b, nir_tex_instr *tex, struct tu_device *dev,
          struct tu_shader *shader, const struct tu_pipeline_layout *layout,
          uint32_t read_only_input_attachments, bool dynamic_renderpass,
          bool ref)
{
   bool descriptor_valid = true;
   int sampler_src_idx = nir_tex_instr_src_index(tex, ref ? nir_tex_src_sampler_2_deref : nir_tex_src_sampler_deref);
   if (sampler_src_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[sampler_src_idx].src);
      nir_def *bindless = build_bindless(dev, b, deref, 1, shader, layout,
                                         read_only_input_attachments,
                                         dynamic_renderpass,
                                         &descriptor_valid);
      nir_src_rewrite(&tex->src[sampler_src_idx].src, bindless);
      tex->src[sampler_src_idx].src_type = ref ? nir_tex_src_sampler_2_handle : nir_tex_src_sampler_handle;
   } else {
      int samp_heap_idx = nir_tex_instr_src_index(tex, ref ? nir_tex_src_sampler_2_heap_offset : nir_tex_src_sampler_heap_offset);
      if (samp_heap_idx >= 0) {
         nir_def *bindless = bindless_resource_ir3(
            b, TU_HEAP_SAMPLER, nir_ishr_imm(b, tex->src[samp_heap_idx].src.ssa, 4), false);
         nir_src_rewrite(&tex->src[samp_heap_idx].src, bindless);
         tex->src[samp_heap_idx].src_type = ref ? nir_tex_src_sampler_2_handle : nir_tex_src_sampler_handle;
         descriptor_valid = false;
      } else if ((!ref && tex->embedded_sampler) || (ref && tex->embedded_sampler_2)) {
         unsigned embedded_set =
            (b->shader->info.stage == MESA_SHADER_COMPUTE ||
             mesa_shader_stage_is_mesh(b->shader->info.stage)) ?
            TU_HEAP_EMBEDDED_BASE : (TU_HEAP_EMBEDDED_BASE + b->shader->info.stage);
         uint32_t samp_idx = ref ? tex->sampler_2_index : tex->sampler_index;
         nir_def *bindless = bindless_resource_ir3(
            b, embedded_set, nir_imm_int(b, samp_idx), true);
         nir_tex_instr_add_src(
            tex, ref ? nir_tex_src_sampler_2_handle : nir_tex_src_sampler_handle,
            bindless);
         if (ref)
            tex->embedded_sampler_2 = false;
         else
            tex->embedded_sampler = false;
      }
   }

   int tex_src_idx = nir_tex_instr_src_index(tex, ref ? nir_tex_src_texture_2_deref : nir_tex_src_texture_deref);
   if (tex_src_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);
      nir_def *bindless = build_bindless(dev, b, deref, 0, shader, layout,
                                         read_only_input_attachments,
                                         dynamic_renderpass,
                                         &descriptor_valid);
      nir_src_rewrite(&tex->src[tex_src_idx].src, bindless);
      tex->src[tex_src_idx].src_type = ref ? nir_tex_src_texture_2_handle : nir_tex_src_texture_handle;

      /* for the input attachment case: */
      if (!nir_def_is_intrinsic(bindless))
         tex->src[tex_src_idx].src_type = nir_tex_src_texture_offset;
   } else {
      int tex_heap_idx = nir_tex_instr_src_index(tex, ref ? nir_tex_src_texture_2_heap_offset : nir_tex_src_texture_heap_offset);
      if (tex_heap_idx >= 0) {
         nir_def *bindless = bindless_resource_ir3(
            b, TU_HEAP_RESOURCE, nir_ishr_imm(b, tex->src[tex_heap_idx].src.ssa, 6), false);
         nir_src_rewrite(&tex->src[tex_heap_idx].src, bindless);
         tex->src[tex_heap_idx].src_type = ref ? nir_tex_src_texture_2_handle : nir_tex_src_texture_handle;
         tex_src_idx = tex_heap_idx;
         descriptor_valid = false;
      }
   }

   if (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      lower_tex_texel_buffer_to_image(b, tex, tex_src_idx, dev, shader);
   }

   if (!descriptor_valid)
      tex->can_speculate = false;

   return true;
}

static bool
lower_input_attachment(nir_builder *b, nir_tex_instr *tex,
                       struct tu_shader *shader,
                       const struct tu_pipeline_layout *layout,
                       uint32_t read_only_input_attachments,
                       bool dynamic_renderpass)
{
   if (dynamic_renderpass &&
       ((tex->input_attachment_depth || tex->input_attachment_stencil)
           ? (read_only_input_attachments & 0x1)
           : (read_only_input_attachments & (1u << (tex->texture_index + TU_DYN_INPUT_ATT_OFFSET)))))
      return false;

   if (TU_DEBUG(DYNAMIC))
      return false;

   uint32_t idx;
   /* With dynamic renderpasses, we reserve the first two attachments for
    * input attachments without an InputAttachmentIndex, which must be for
    * depth/stencil if they are not read-only, and shift over the rest of
    * the indices.
    */
   if (tex->input_attachment_depth) {
      assert(dynamic_renderpass);
      idx = 0;
   } else if (tex->input_attachment_stencil) {
      assert(dynamic_renderpass);
      idx = 1;
   } else if (dynamic_renderpass) {
      idx = (tex->texture_index + TU_DYN_INPUT_ATT_OFFSET) * 2;
      /* D24S8 workaround: stencil of D24S8 will be sampled as uint */
      if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
         idx += 1;
   } else {
      idx = tex->texture_index * 2;
      if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
         idx += 1;
   }

   unsigned offset_range = 1;
   int offset_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   int handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   int heap_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_heap_offset);
   nir_def *offset = NULL;
   if (offset_idx >= 0) {
      offset = tex->src[offset_idx].src.ssa;
      offset_range = tex->texture_array_size;
      if (offset_range == 0) {
         if (handle_idx >= 0) {
            /* If the array size is unspecified, it comes from the pipeline
             * layout.
             */
            nir_deref_instr *deref =
               nir_src_as_deref(tex->src[handle_idx].src);
            nir_variable *var = nir_deref_instr_get_variable(deref);

            unsigned set = var->data.descriptor_set;
            unsigned binding = var->data.binding;
            const struct tu_descriptor_set_layout *set_layout =
               layout->set[set].layout;
            const struct tu_descriptor_set_binding_layout *bind_layout =
               &set_layout->binding[binding];
            offset_range = bind_layout->array_size;
         } else {
            offset_range = 1;
         }
      }
   }

   /* Record which input attachments are used for tracking feedback loops */
   if (dynamic_renderpass)
      shader->fs.dynamic_input_attachments_used |= (1u << (idx / 2));
   shader->fs.reads_input_attachments = true;

   BITSET_SET_RANGE_INSIDE_WORD(b->shader->info.textures_used, idx, (idx + offset_range * 2) - 2);

   nir_def *handle = offset ?
      nir_iadd_imm(b, nir_imul_imm(b, offset, 2), idx) : nir_imm_int(b, idx);

   if (offset_idx >= 0)
      nir_src_rewrite(&tex->src[offset_idx].src, handle);
   else
      nir_tex_instr_add_src(tex, nir_tex_src_texture_offset, handle);

   if (handle_idx >= 0)
      nir_tex_instr_remove_src(tex, handle_idx);
   else if (heap_idx >= 0)
      nir_tex_instr_remove_src(tex, heap_idx);
   tex->texture_index = 0;

   return true;
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, struct tu_device *dev,
          struct tu_shader *shader, const struct tu_pipeline_layout *layout,
          uint32_t read_only_input_attachments, bool dynamic_renderpass)
{
   tex->can_speculate = true;

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
      if (lower_input_attachment(b, tex, shader, layout,
                                 read_only_input_attachments,
                                 dynamic_renderpass))
         return true;
   }

   if (tex->op == nir_texop_block_match_sad_qcom ||
       tex->op == nir_texop_block_match_ssd_qcom ||
       tex->op == nir_texop_sample_weighted_qcom) {
      lower_tex_impl(b, tex, dev, shader, layout, read_only_input_attachments, dynamic_renderpass, false);
      lower_tex_impl(b, tex, dev, shader, layout, read_only_input_attachments, dynamic_renderpass, true);
   } else {
      lower_tex_immutable(dev, shader, layout, b, tex);
      lower_tex_impl(b, tex, dev, shader, layout, read_only_input_attachments, dynamic_renderpass, false);
   }

   return true;
}

struct lower_instr_params {
   struct tu_device *dev;
   struct tu_shader *shader;
   const struct tu_pipeline_layout *layout;
   uint32_t read_only_input_attachments;
   bool dynamic_renderpass;
   struct ir3_const_allocations *const_allocs;
};

static bool
lower_instr(nir_builder *b, nir_instr *instr, void *cb_data)
{
   struct lower_instr_params *params = static_cast<struct lower_instr_params *>(cb_data);
   b->cursor = nir_before_instr(instr);
   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), params->dev, params->shader, params->layout,
                       params->read_only_input_attachments,
                       params->dynamic_renderpass);
   case nir_instr_type_intrinsic:
      return lower_intrinsic(b, nir_instr_as_intrinsic(instr), params->dev,
                             params->shader, params->layout,
                             params->const_allocs);
   default:
      return false;
   }
}

/* Since we always push inline uniforms into constant memory, lower loads of
 * them to load_uniform which turns into constant memory loads.
 */
static bool
lower_inline_ubo(nir_builder *b, nir_intrinsic_instr *intrin, void *cb_data)
{
   if (intrin->intrinsic != nir_intrinsic_load_ubo)
      return false;

   struct lower_instr_params *params = static_cast<struct lower_instr_params *>(cb_data);
   struct tu_shader *shader = params->shader;
   const struct tu_pipeline_layout *layout = params->layout;

   nir_binding binding = nir_chase_binding(intrin->src[0]);

   if (!binding.success)
      return false;

   struct tu_descriptor_set_layout *set_layout = layout->set[binding.desc_set].layout;
   struct tu_descriptor_set_binding_layout *binding_layout =
      &set_layout->binding[binding.binding];

   if (binding_layout->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      return false;

   /* lookup the const offset of the inline UBO */
   struct tu_const_state *const_state = &shader->const_state;

   unsigned base = UINT_MAX;
   unsigned range;
   bool use_load = false;
   bool use_ldg_k =
      params->dev->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk;

   for (unsigned i = 0; i < const_state->num_inline_ubos; i++) {
      if (const_state->ubos[i].base == binding.desc_set &&
          const_state->ubos[i].offset == binding_layout->offset) {
         range = const_state->ubos[i].size_vec4 * 16;
         if (use_ldg_k) {
            base = i * 2;
         } else {
            use_load = const_state->ubos[i].push_address;
            base = const_state->ubos[i].const_offset_vec4 * 4;
         }
         break;
      }
   }

   if (base == UINT_MAX) {
      /* Assume we're loading out-of-bounds from a 0-sized inline uniform
       * filtered out below.
       */
      nir_def_rewrite_uses(&intrin->def,
                               nir_undef(b, intrin->num_components,
                                             intrin->def.bit_size));
      return true;
   }

   nir_def *offset = intrin->src[1].ssa;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *val;

   if (use_load || use_ldg_k) {
      nir_def *base_addr;
      if (use_ldg_k) {
         base_addr = ir3_load_driver_ubo(b, 2,
                                         &params->shader->const_state.inline_uniforms_ubo,
                                         base);
      } else {
         base_addr =
            nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0), .base = base);
      }
      val = nir_load_global_offset(
         b, intrin->num_components, intrin->def.bit_size,
         nir_pack_64_2x32(b, base_addr), offset,
         .access = static_cast<enum gl_access_qualifier>(
            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
         .align_mul = 16, .align_offset = 0, .range = range);
   } else {
      val =
         nir_load_const_ir3(b, intrin->num_components, intrin->def.bit_size,
                            nir_ishr_imm(b, offset, 2), .base = base);
   }

   nir_def_replace(&intrin->def, val);
   return true;
}

/* Returns whether we can speculatively access through a Vulkan descriptor.
 * Used for SSBO/UBO accesses, where vtn produces
 * vulkan_resource_index/load_vulkan_descriptor. See build_bindless() for the
 * image case.
 *
 * Instructions using descriptors are all bounds-checked, so they are valid to
 * speculate as long as the descriptor is valid. There are two cases:
 *
 * 1. If the descriptor set is fully bound (i.e. no PARTIALLY_BOUND_BIT), then
 *    all descriptors statically used must be valid. That means the descriptor
 *    and load using the descriptor is free to speculate as long as it
 *    is always in-bounds.
 * 2. If the descriptor set isn't fully bound, the descriptor contents may not
 *    be valid if no shader invocation dynamically executes the access. This
 *    is even true if the access post-dominates the exit, because early
 *    preambles can execute speculative resource access even when there would
 *    be no shader invocations dynamically executed. However it may still be
 *    valid to speculatively prefetch the descriptor, as long as the
 *    descriptor is always in-bounds, since descriptor sets must have memory
 *    backing them if they are statically used.
 */
static bool
can_speculate_resource(nir_def *def,
                       const struct tu_pipeline_layout *layout,
                       bool *can_speculate_descriptor)
{
   *can_speculate_descriptor = false;

   /* We're looking for a pattern like this:
    *
    * %desc_index = vulkan_resource_index %const (desc_set=..., binding=...)
    * %desc_with_offset = load_vulkan_descriptor %desc_index
    * %desc = vec2 %desc_with_offset.x, %desc_with_offset.y
    */
   nir_scalar comp1 = nir_scalar_resolved(def, 0);
   nir_scalar comp2 = nir_scalar_resolved(def, 1);

   if (comp1.def != comp2.def || comp1.comp != 0 || comp2.comp != 1)
      return false;

   nir_instr *instr = nir_def_instr(comp1.def);

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return false;

   nir_instr *resource = nir_def_instr(intr->src[0].ssa);
   if (resource->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *resource_intr = nir_instr_as_intrinsic(resource);
   if (resource_intr->intrinsic != nir_intrinsic_vulkan_resource_index)
      return false;

   unsigned set = nir_intrinsic_desc_set(resource_intr);
   unsigned binding = nir_intrinsic_binding(resource_intr);
   struct tu_descriptor_set_layout *set_layout = layout->set[set].layout;
   struct tu_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   *can_speculate_descriptor =
      can_speculate_descriptor_load(resource_intr->src[0], set_layout,
                                    binding);

   return *can_speculate_descriptor && !bind_layout->partially_bound;
}

static bool
set_speculate_intrinsic(nir_intrinsic_instr *intrin,
                        const struct tu_pipeline_layout *layout)
{
   bool can_speculate = false, can_speculate_descriptor = false;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_uav_ir3:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      can_speculate = can_speculate_resource(intrin->src[0].ssa, layout,
                                             &can_speculate_descriptor);
      break;

   case nir_intrinsic_store_ssbo:
      can_speculate = can_speculate_resource(intrin->src[1].ssa, layout,
                                             &can_speculate_descriptor);
      break;

   default:
      return false;
   }

   if ((intrin->intrinsic == nir_intrinsic_load_ubo ||
        intrin->intrinsic == nir_intrinsic_load_ssbo ||
        intrin->intrinsic == nir_intrinsic_load_uav_ir3 ||
        intrin->intrinsic == nir_intrinsic_get_ssbo_size) &&
       can_speculate) {
      nir_intrinsic_set_access(intrin,
                               static_cast<gl_access_qualifier>(nir_intrinsic_access(intrin) |
                                                                ACCESS_CAN_SPECULATE));
   }

   /* We need to communicate this to descriptor lowering, which happens in a
    * separate pass afterwards and which destroys load_vulkan_descriptor
    * intrinsics. We stuff the information in the pass_flags.
    */
   intrin->instr.pass_flags = can_speculate_descriptor;
   return true;
}

static bool
set_speculate_instr(nir_builder *b, nir_instr *instr, void *cb_data)
{
   struct lower_instr_params *params = static_cast<struct lower_instr_params *>(cb_data);
   if (instr->type == nir_instr_type_intrinsic) {
      return set_speculate_intrinsic(nir_instr_as_intrinsic(instr),
                                     params->layout);
   }

   return false;
}

/* Figure out the range of push constants that we're actually going to push to
 * the shader, and tell the backend to reserve this range when pushing UBO
 * constants.
 */

static void
gather_push_constants(nir_shader *shader, struct tu_shader *tu_shader)
{
   uint32_t min = UINT32_MAX, max = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_push_constant)
               continue;

            uint32_t base = nir_intrinsic_base(intrin);
            uint32_t range = nir_intrinsic_range(intrin);
            min = MIN2(min, base);
            max = MAX2(max, base + range);
         }
      }
   }

   if (min >= max) {
      tu_shader->const_state.push_consts = (struct tu_push_constant_range) {};
      return;
   }

   /* CP_LOAD_STATE OFFSET and NUM_UNIT for SHARED_CONSTS are in units of
    * dwords while loading regular consts is in units of vec4's.
    * So we unify the unit here as dwords for tu_push_constant_range, then
    * we should consider correct unit when emitting.
    *
    * Note there's an alignment requirement of 16 dwords on OFFSET. Expand
    * the range and change units accordingly.
    */
   tu_shader->const_state.push_consts.lo_dwords += (min / 4) / 4 * 4;
   tu_shader->const_state.push_consts.dwords =
      align(max, 16) / 4 - tu_shader->const_state.push_consts.lo_dwords;
}

static bool
shader_uses_push_consts(nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic == nir_intrinsic_load_push_constant)
               return true;
         }
      }
   }
   return false;
}

static bool
tu_lower_io(nir_shader *shader, struct tu_device *dev,
            struct tu_shader *tu_shader,
            const struct ir3_shader_key *ir3_key,
            const struct tu_pipeline_layout *layout,
            uint32_t read_only_input_attachments,
            bool dynamic_renderpass,
            struct ir3_const_allocations *const_allocs)
{
   /* Allocate driver params as early as possible as a workaround for the
    * following case:
    * - CP_DRAW_INDIRECT_MULTI_1_DST_OFF apparently tries to upload consts
    *   even when there are 0 instances.
    * - With zero instances, the draw state for VS constlen is not applied.
    * - constlen therefor uses stale value and if
    *   CP_DRAW_INDIRECT_MULTI_1_DST_OFF is higher than 0x3f - GPU hangs.
    *
    * To not rely on undefined behaviour, we will always allocate enough space
    * to upload driver params.
    */
   /* AQE overwrites c0..c7 for task and mesh shaders. */
   if (mesa_shader_stage_is_mesh(shader->info.stage)) {
      const_allocs->max_const_offset_vec4 =
         MAX2(const_allocs->max_const_offset_vec4, 8);
   }

   if (shader->info.stage == MESA_SHADER_VERTEX) {
      uint32_t num_driver_params =
         ir3_nir_scan_driver_consts(dev->compiler, shader, ir3_key);
      ir3_alloc_driver_params(const_allocs, &num_driver_params, dev->compiler,
                              shader->info.stage);
   }

   struct tu_const_state *const_state = &tu_shader->const_state;
   const_state->push_consts = (struct tu_push_constant_range) {
      .lo_dwords = 0,
      .dwords = layout->push_constant_size / 4,
      .type = tu_push_consts_type(layout, dev->compiler),
   };

   if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE) {
      gather_push_constants(shader, tu_shader);
   } else if (const_state->push_consts.type ==
            IR3_PUSH_CONSTS_SHARED_PREAMBLE) {
      /* Disable pushing constants for this stage if none were loaded in the
       * shader.  If all stages don't load their declared push constants, as
       * is often the case under zink, then we could additionally skip
       * emitting SP_SHARED_CONSTANT_GFX entirely.
       */
      if (!shader_uses_push_consts(shader))
         const_state->push_consts = (struct tu_push_constant_range) {};
   }

   if (const_state->push_consts.type != IR3_PUSH_CONSTS_SHARED) {
      uint32_t offset_align_vec4 = 1;
      if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE)
         offset_align_vec4 = dev->compiler->const_upload_unit;

      unsigned push_consts_vec4 =
         align(DIV_ROUND_UP(const_state->push_consts.dwords, 4),
               dev->compiler->const_upload_unit);

      ir3_const_alloc(const_allocs, IR3_CONST_ALLOC_PUSH_CONSTS,
                      push_consts_vec4, offset_align_vec4);
   }

   bool unknown_dynamic_size = false;
   bool unknown_dynamic_offset = false;
   for (unsigned i = 0; i < layout->num_sets; i++) {
      if (tu_shader->dynamic_descriptor_sizes[i] == -1) {
         unknown_dynamic_size = true;
      } else if (unknown_dynamic_size &&
                 tu_shader->dynamic_descriptor_sizes[i] > 0) {
         /* If there is an unknown size followed by a known size, then we may
          * need to dynamically determine the offset when linking.
          */
         unknown_dynamic_offset = true;
      }
   }

   if (unknown_dynamic_offset) {
      const_state->dynamic_offset_loc =
         const_allocs->max_const_offset_vec4 * 4;
      assert(dev->physical_device->reserved_set_idx >= 0);
      ir3_const_alloc(
         const_allocs, IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET,
         DIV_ROUND_UP(dev->physical_device->reserved_set_idx, 4), 1);
   } else {
      const_state->dynamic_offset_loc = UINT32_MAX;
   }

   /* Reserve space for inline uniforms, so we can always load them from
    * constants and not setup a UBO descriptor for them.
    */
   size_t ldgk_consts = 0;
   bool use_ldg_k =
      dev->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk;
   for (unsigned set = 0; set < layout->num_sets; set++) {
      const struct tu_descriptor_set_layout *desc_layout =
         layout->set[set].layout;

      if (!desc_layout || !desc_layout->has_inline_uniforms)
         continue;

      for (unsigned b = 0; b < desc_layout->binding_count; b++) {
         const struct tu_descriptor_set_binding_layout *binding =
            &desc_layout->binding[b];

         if (binding->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
            continue;
         VkShaderStageFlags stage_mask =
            mesa_to_vk_shader_stage(shader->info.stage);
         if (shader->info.stage == MESA_SHADER_COMPUTE) {
            stage_mask |= VK_SHADER_STAGE_RAYGEN_BIT_KHR |
                          VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
                          VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
                          VK_SHADER_STAGE_MISS_BIT_KHR |
                          VK_SHADER_STAGE_INTERSECTION_BIT_KHR |
                          VK_SHADER_STAGE_CALLABLE_BIT_KHR;
         }
         if (!(binding->shader_stages & stage_mask))
            continue;

         if (binding->size == 0)
            continue;

         /* If we don't know the size at compile time due to a variable
          * descriptor count, then with descriptor buffers we cannot know
          * how much space the real inline uniform has. In this case we fall
          * back to pushing the address and using ldg, which is slower than
          * setting up a descriptor but setting up our own descriptor with
          * descriptor_buffer is also painful and has to be done on the GPU
          * and doesn't avoid the UBO getting pushed anyway and faulting if a
          * out-of-bounds access is hidden behind an if and not dynamically
          * executed. Given the small max size, there shouldn't be much reason
          * to use variable size anyway.
          */
         bool push_address = !use_ldg_k && desc_layout->has_variable_descriptors &&
            b == desc_layout->binding_count - 1;

         if (push_address) {
            perf_debug(dev,
                       "falling back to ldg for variable-sized inline "
                       "uniform block");
         }

         assert(const_state->num_inline_ubos < ARRAY_SIZE(const_state->ubos));
         unsigned size_vec4 = push_address ? 1 : DIV_ROUND_UP(binding->size, 16);
         const_state->ubos[const_state->num_inline_ubos++] =
            (struct tu_inline_ubo) {
               .base = set,
               .offset = binding->offset,
               .push_address = push_address,
               .const_offset_vec4 =
                  const_allocs->max_const_offset_vec4 + ldgk_consts,
               .size_vec4 = size_vec4,
            };

         if (!use_ldg_k) {
            ldgk_consts += align(size_vec4, dev->compiler->const_upload_unit);
         }
      }
   }

   ir3_const_alloc(const_allocs, IR3_CONST_ALLOC_INLINE_UNIFORM_ADDRS, ldgk_consts, 1);

   bool needs_heap_base_addr = false;
   if (const_state->uses_descriptor_heaps) {
      nir_foreach_function_impl(impl, shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_resource_heap_data) {
                  needs_heap_base_addr = true;
                  break;
               }
            }
            if (needs_heap_base_addr)
               break;
         }
         if (needs_heap_base_addr)
            break;
      }
   }

   if (dev->physical_device->compiler_options.enable_ssbo_emulation ||
       (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
        !dev->compiler->info->props.has_resbase) ||
       needs_heap_base_addr) {
      if (const_state->uses_descriptor_heaps) {
         const_state->num_bindless_base_addresses = 1;
      } else {
         const_state->num_bindless_base_addresses = layout->num_sets;

         if (dev->physical_device->reserved_set_idx >= 0) {
            const_state->num_bindless_base_addresses =
               MAX2(layout->num_sets,
                    static_cast<unsigned>(dev->physical_device->reserved_set_idx) + 1);
         }
      }

      if (!dev->compiler->info->props.load_shader_consts_via_preamble) {
         ir3_const_alloc(const_allocs, IR3_CONST_ALLOC_BINDLESS_BASE_ADDRS,
                         DIV_ROUND_UP(const_state->num_bindless_base_addresses * 2, 4), 1);
         const_state->bindless_base_const_offset_vec4 =
            const_allocs->consts[IR3_CONST_ALLOC_BINDLESS_BASE_ADDRS].offset_vec4;
      }
   }

   struct lower_instr_params params = {
      .dev = dev,
      .shader = tu_shader,
      .layout = layout,
      .read_only_input_attachments = read_only_input_attachments,
      .dynamic_renderpass = dynamic_renderpass,
      .const_allocs = const_allocs,
   };

   bool progress = false;
   if (const_state->num_inline_ubos) {
      progress |= nir_shader_intrinsics_pass(shader, lower_inline_ubo,
                                               nir_metadata_none,
                                               &params);
   }

   progress |= nir_shader_instructions_pass(shader,
                                            set_speculate_instr,
                                            nir_metadata_none,
                                            &params);

   progress |= nir_shader_instructions_pass(shader,
                                            lower_instr,
                                            nir_metadata_none,
                                            &params);

   /* Remove now-unused variables so that when we gather the shader info later
    * they won't be counted.
    */

   if (progress)
      nir_opt_dce(shader);

   progress |=
      nir_remove_dead_variables(shader,
                                nir_var_uniform | nir_var_mem_ubo | nir_var_mem_ssbo,
                                NULL);

   return progress;
}

struct lower_fdm_options {
   unsigned num_views;
   bool adjust_fragcoord;
   bool use_layer;
   bool adjust_gmem_fragcoord;
   bool gmem_depth_stencil;
   uint32_t gmem_input_attachment;
};

static bool
lower_fdm_filter(const nir_instr *instr, const void *data)
{
   const struct lower_fdm_options *options =
      static_cast<const struct lower_fdm_options *>(data);

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   return intrin->intrinsic == nir_intrinsic_load_frag_size ||
      intrin->intrinsic == nir_intrinsic_load_input_attachment_coord ||
      intrin->intrinsic == nir_intrinsic_load_depth_input_attachment_coord ||
      intrin->intrinsic == nir_intrinsic_load_stencil_input_attachment_coord ||
      (intrin->intrinsic == nir_intrinsic_load_frag_coord &&
       options->adjust_fragcoord);
}

static nir_def *
lower_fdm_instr(struct nir_builder *b, nir_instr *instr, void *data)
{
   const struct lower_fdm_options *options =
      static_cast<const struct lower_fdm_options *>(data);

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);

   gl_varying_slot slot = options->use_layer ?
      VARYING_SLOT_LAYER : VARYING_SLOT_VIEW_INDEX;
   nir_variable *layer_var =
      nir_find_variable_with_location(b->shader, nir_var_shader_in,
                                      slot);

   if (layer_var == NULL) {
      layer_var = nir_variable_create(b->shader, nir_var_shader_in,
                                      glsl_int_type(), NULL);
      layer_var->data.location = slot;
      layer_var->data.interpolation = INTERP_MODE_FLAT;
      layer_var->data.driver_location = b->shader->num_inputs++;
   }

   nir_def *layer = nir_load_var(b, layer_var);

   nir_def *view = layer;
   if (options->num_views == 1) {
      /* If FDM is not per-layer, force frag_size/frag_offset to use layer 0.
       */
      view = nir_imm_int(b, 0);
   }

   nir_def *frag_size =
      nir_load_frag_size_ir3(b, view, .range = options->num_views);

   if (intrin->intrinsic == nir_intrinsic_load_frag_coord ||
       intrin->intrinsic == nir_intrinsic_load_input_attachment_coord ||
       intrin->intrinsic == nir_intrinsic_load_depth_input_attachment_coord ||
       intrin->intrinsic == nir_intrinsic_load_stencil_input_attachment_coord) {
      nir_def *frag_offset =
         nir_load_frag_offset_ir3(b, view, .range = options->num_views);
      nir_def *unscaled_coord = nir_load_frag_coord_unscaled_ir3(b);
      nir_def *unscaled_xy = nir_trim_vector(b, unscaled_coord, 2);
      nir_def *xy = unscaled_xy;
      if (options->adjust_fragcoord)
         xy = nir_fmul(b, nir_fsub(b, unscaled_xy, frag_offset), nir_i2f32(b, frag_size));

      if (intrin->intrinsic == nir_intrinsic_load_frag_coord) {
         return nir_vec4(b,
                         nir_channel(b, xy, 0),
                         nir_channel(b, xy, 1),
                         nir_channel(b, unscaled_coord, 2),
                         nir_channel(b, unscaled_coord, 3));
      } else {
         if (options->adjust_fragcoord) {
            /* Calculate fragment coordinates in rendering space. This is the
             * space used to access attachments in GMEM.
             */
            nir_def *gmem_xy = unscaled_xy;
            if (options->adjust_gmem_fragcoord) {
               nir_def *gmem_frag_offset =
                  nir_load_gmem_frag_offset_ir3(b, view, .range = options->num_views);
               nir_def *gmem_frag_scale =
                  nir_load_gmem_frag_scale_ir3(b, view, .range = options->num_views);
               gmem_xy = nir_fadd(b, nir_fmul(b, unscaled_xy, gmem_frag_scale),
                                  gmem_frag_offset);
            }

            /* Select between gmem_xy (the xy coordinates in rendering space) and
             * xy (the xy coordinates in framebuffer space) depending on whether
             * the input attachment is in GMEM or not.
             */
            if (intrin->intrinsic == nir_intrinsic_load_depth_input_attachment_coord ||
                intrin->intrinsic == nir_intrinsic_load_stencil_input_attachment_coord) {
               if (options->gmem_depth_stencil)
                  xy = gmem_xy;
            } else {
               unsigned base = nir_intrinsic_base(intrin);
               nir_def *offset = intrin->src[0].ssa;
               nir_def *is_gmem =
                  nir_i2b(b, nir_iand(b, nir_ishr(b, nir_imm_int(b, options->gmem_input_attachment >> base), offset),
                                      nir_imm_int(b, 1)));
               xy = nir_bcsel(b, is_gmem, gmem_xy, xy);
            }
         }

         xy = nir_f2i32(b, xy);
         return nir_vec3(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                         layer);
      }
   }

   assert(intrin->intrinsic == nir_intrinsic_load_frag_size);
   return frag_size;
}

static bool
tu_nir_lower_fdm(nir_shader *shader, const struct lower_fdm_options *options)
{
   return nir_shader_lower_instructions(shader, lower_fdm_filter,
                                        lower_fdm_instr,
                                        const_cast<struct lower_fdm_options *>(options));
}

static bool
lower_ssbo_descriptor_instr(nir_builder *b, nir_intrinsic_instr *intrin,
                            void *cb_data)
{
   struct tu_device *dev = static_cast<struct tu_device *>(cb_data);

   /* Descriptor index has to be adjusted in the following cases:
    *  - isam loads, when the 16-bit descriptor cannot also be used for 32-bit
    *    loads -- next-index descriptor will be able to do that;
    *  - 8-bit SSBO loads and stores -- next-index descriptor is dedicated to
    *    storage accesses of that size.
    */
   if ((dev->physical_device->info->props.storage_16bit &&
        !dev->physical_device->info->props.has_isam_v &&
        intrin->intrinsic == nir_intrinsic_load_ssbo &&
        (nir_intrinsic_access(intrin) & ACCESS_CAN_REORDER) &&
        intrin->def.bit_size > 16) ||
       (dev->physical_device->info->props.storage_8bit &&
        ((intrin->intrinsic == nir_intrinsic_load_ssbo && intrin->def.bit_size == 8) ||
         (intrin->intrinsic == nir_intrinsic_store_ssbo && intrin->src[0].ssa->bit_size == 8)))) {
      unsigned buffer_src;
      if (intrin->intrinsic == nir_intrinsic_store_ssbo) {
         /* This has the value first */
         buffer_src = 1;
      } else {
         buffer_src = 0;
      }

      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *buffer = intrin->src[buffer_src].ssa;
      assert(nir_def_is_intrinsic(buffer));
      nir_intrinsic_instr *bindless =
         nir_def_as_intrinsic(buffer);
      assert(bindless->intrinsic == nir_intrinsic_bindless_resource_ir3);
      nir_def *descriptor_idx = bindless->src[0].ssa;
      descriptor_idx = nir_iadd_imm(b, descriptor_idx, 1);
      nir_def *new_buffer =
         nir_bindless_resource_ir3(b, 32, descriptor_idx,
                                   .desc_set = nir_intrinsic_desc_set(bindless),
                                   .access = nir_intrinsic_access(bindless));
      nir_src_rewrite(&intrin->src[buffer_src], new_buffer);

      return true;
   }

   return false;
}

static bool
tu_nir_lower_ssbo_descriptor(nir_shader *shader,
                             struct tu_device *dev)
{
   return nir_shader_intrinsics_pass(shader, lower_ssbo_descriptor_instr,
                                     nir_metadata_control_flow,
                                     dev);
}

static nir_def *
build_ssbo_size(nir_builder *b, nir_def *desc, struct tu_device *dev, struct tu_shader *shader)
{
   nir_def *encoded_data = build_encoded_buffer_size(b, desc, dev, shader);
   nir_def *encoded_data_lo = nir_channel(b, encoded_data, 0);
   nir_def *encoded_data_hi = nir_channel(b, encoded_data, 1);

   nir_def *size_lo = nir_ishr_imm(b, encoded_data_lo, 6);
   nir_def *size_hi = nir_ishl_imm(b, encoded_data_hi, 20);

   return nir_ior(b, size_lo, size_hi);
}

struct lower_ssbo_address_size_state {
   struct tu_device *dev;
   struct tu_shader *shader;
};

static bool
lower_ssbo_address_size(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo_address:
   case nir_intrinsic_get_ssbo_size:
      break;
   default:
      return false;
   }

   auto state = static_cast<const lower_ssbo_address_size_state *>(data);
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic == nir_intrinsic_load_ssbo_address) {
      nir_def *base = nir_pack_64_2x32(b, load_descriptor_dwords(b, nir_get_io_index_src(intr)->ssa, state->dev,
                                                                 state->shader, FDL6_EMULATED_SSBO_ADDR_DWORD, 2));
      nir_def *offset = intr->src[1].ssa;

      nir_foreach_use_safe (use, &intr->def) {
         nir_instr *use_instr = nir_src_use_instr(use);
         b->cursor = nir_before_instr(use_instr);

         nir_intrinsic_instr *use_intr = nir_instr_as_intrinsic(use_instr);

         switch (use_intr->intrinsic) {
         case nir_intrinsic_global_atomic:
         case nir_intrinsic_global_atomic_swap: {
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, offset));
            nir_src_rewrite(nir_get_io_offset_src(use_intr), addr);
            break;
         }
         case nir_intrinsic_load_global: {
            nir_def *load = nir_load_global_offset(
               b, use_intr->def.num_components, use_intr->def.bit_size, base,
               offset, .access = nir_intrinsic_access(use_intr));
            nir_def_replace(&use_intr->def, load);
            break;
         }
         case nir_intrinsic_store_global: {
            nir_store_global_offset(b, nir_get_io_data_src(use_intr)->ssa, base, offset,
                                    .access = nir_intrinsic_access(use_intr));
            nir_instr_remove(use_instr);
            break;
         }
         default:
            UNREACHABLE("unexpected use of @load_ssbo_address");
         }
      }
   } else {
      nir_def *ssbo_size = build_ssbo_size(b, nir_get_io_index_src(intr)->ssa, state->dev, state->shader);
      nir_def_replace(&intr->def, ssbo_size);
   }

   return true;
}

static bool
tu_nir_lower_ssbo_address_size(
   nir_shader *shader, const struct lower_ssbo_address_size_state *state)
{
   return nir_shader_intrinsics_pass(shader, lower_ssbo_address_size,
                                     nir_metadata_control_flow,
                                     const_cast<struct lower_ssbo_address_size_state *>(state));
}

struct lower_fdm_state {
   nir_variable *layer_var;
   nir_variable *viewport_var;
};

static bool
lower_layered_fdm_instr(nir_builder *b, nir_intrinsic_instr *intrin,
                        void *cb)
{
   struct lower_fdm_state *state = static_cast<struct lower_fdm_state *>(cb);
   if (intrin->intrinsic != nir_intrinsic_store_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
   if (!nir_deref_mode_is(deref, nir_var_shader_out))
       return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (var != state->layer_var)
      return false;

   /* Ok, we've finally got a store to gl_Layer. Mirror a store to
    * gl_ViewportIndex.
    */
   if (!state->viewport_var) {
      state->viewport_var =
         nir_create_variable_with_location(b->shader,
                                           nir_var_shader_out,
                                           VARYING_SLOT_VIEWPORT,
                                           glsl_int_type());
      state->viewport_var->data.interpolation = INTERP_MODE_FLAT;
   }

   b->cursor = nir_after_instr(&intrin->instr);
   nir_store_var(b, state->viewport_var, intrin->src[1].ssa, 0x1);
   return true;
}

static bool
tu_nir_lower_layered_fdm(nir_shader *shader,
                         bool *per_layer_viewport)
{
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(shader);

   /* If viewport is alreay written, there's nothing to do and we will fall
    * back.
    */
   if (shader->info.outputs_written & VARYING_BIT_VIEWPORT) {
      *per_layer_viewport = false;
      return nir_no_progress(entrypoint);
   }

   *per_layer_viewport = true;

   struct lower_fdm_state state = {};

   state.layer_var =
      nir_find_variable_with_location(shader, nir_var_shader_out,
                                      VARYING_SLOT_LAYER);

   /* If layer is never written, it will get the default value of 0 and we can
    * also leave the viewport with the default value of 0.
    */
   if (!state.layer_var)
      return nir_no_progress(entrypoint);

   state.viewport_var =
      nir_find_variable_with_location(shader, nir_var_shader_out,
                                      VARYING_SLOT_VIEWPORT);


   return nir_shader_intrinsics_pass(shader, lower_layered_fdm_instr,
                                     nir_metadata_control_flow, &state);
}

static bool
lower_view_to_zero_filter(const nir_instr *instr, const void *cb)
{
   return instr->type == nir_instr_type_intrinsic;
}

static nir_def *
lower_view_to_zero(nir_builder *b, nir_instr *instr, void *cb)
{
   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   if (intrin->intrinsic != nir_intrinsic_load_view_index)
      return NULL;

   return nir_imm_int(b, 0);
}

static bool
tu_nir_lower_view_to_zero(nir_shader *shader)
{
   return nir_shader_lower_instructions(shader, lower_view_to_zero_filter,
                                        lower_view_to_zero, NULL);
}

static bool
lower_alpha_to_coverage(nir_shader *shader)
{
   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(shader));
   b.cursor = nir_before_cf_list(&nir_shader_get_entrypoint(shader)->body);
   nir_def *a2c_enabled =
      nir_ine_imm(&b, nir_load_alpha_to_coverage_enable_ir3(&b), 0);

   NIR_PASS(_, shader, nir_lower_alpha_to_coverage, false, a2c_enabled);
   NIR_PASS(_, shader, tu_nir_lower_demote_samples);

   return true;
}

static void
shared_type_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   unsigned comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = comp_size;
}

static uint32_t
tu_xs_get_immediates_packet_size_dwords(const struct ir3_shader_variant *xs)
{
   const struct ir3_const_state *const_state = ir3_const_state(xs);
   uint32_t base = const_state->allocs.max_const_offset_vec4;
   const struct ir3_imm_const_state *imm_state = &xs->imm_state;
   int32_t size = xs->compiler->info->props.load_shader_consts_via_preamble ?
      0 : DIV_ROUND_UP(imm_state->count, 4);

   /* truncate size to avoid writing constants that shader
    * does not use:
    */
   size = MIN2(size + base, xs->constlen) - base;

   return MAX2(size, 0) * 4;
}

/* We allocate fixed-length substreams for shader state, however some
 * parts of the state may have unbound length. Their additional space
 * requirements should be calculated here.
 */
static uint32_t
tu_xs_get_additional_cs_size_dwords(const struct ir3_shader_variant *xs)
{
   const struct ir3_const_state *const_state = ir3_const_state(xs);

   uint32_t size = tu_xs_get_immediates_packet_size_dwords(xs);

   /* Variable number of UBO upload ranges. */
   size += 4 * const_state->ubo_state.num_enabled;

   /* Variable number of dwords for the primitive map */
   size += xs->input_size;

   size += xs->constant_data_size / 4;

   return size;
}

template <chip CHIP>
void
tu6_emit_xs(struct tu_crb &crb,
            struct tu_device *device,
            mesa_shader_stage stage, /* xs->type, but xs may be NULL */
            const struct ir3_shader_variant *xs,
            const struct tu_pvtmem_config *pvtmem,
            uint64_t binary_iova)
{
   if (!xs) {
      /* shader stage disabled */
      if (CHIP >= A8XX) {
         switch (stage) {
         case MESA_SHADER_VERTEX:
            crb.add(A6XX_SP_VS_BASE());
            break;
         case MESA_SHADER_TESS_CTRL:
            crb.add(A6XX_SP_HS_BASE());
            break;
         case MESA_SHADER_TESS_EVAL:
            crb.add(A6XX_SP_DS_BASE());
            break;
         case MESA_SHADER_GEOMETRY:
            crb.add(A6XX_SP_GS_BASE());
            break;
         case MESA_SHADER_FRAGMENT:
            crb.add(A6XX_SP_PS_BASE());
            break;
         case MESA_SHADER_TASK:
         case MESA_SHADER_MESH:
         case MESA_SHADER_COMPUTE:
            crb.add(A6XX_SP_CS_BASE());
            break;
         }
      }
      return;
   }

   /* emit program binary & private memory layout
    * binary_iova should be aligned to 1 instrlen unit (128 bytes)
    */

   assert((binary_iova & 0x7f) == 0);
   assert((pvtmem->iova & 0x1f) == 0);

   enum a6xx_threadsize thrsz =
      xs->info.double_threadsize ? THREAD128 : THREAD64;
   switch (stage) {
   case MESA_SHADER_VERTEX:
      crb.add(A6XX_SP_VS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .mergedregs = xs->mergedregs,
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_VS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_VS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_VS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_VS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_VS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_VS_VGS_CNTL(A7XX, 0));
      break;

   case MESA_SHADER_TESS_CTRL:
      crb.add(A6XX_SP_HS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_HS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_HS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_HS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_HS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_HS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_HS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_HS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_HS_VGS_CNTL(A7XX, 0));

      break;

   case MESA_SHADER_TESS_EVAL:
      crb.add(A6XX_SP_DS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_DS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_DS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_DS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_DS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_DS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_DS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_DS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_DS_VGS_CNTL(A7XX, 0));
      break;

   case MESA_SHADER_GEOMETRY:
      crb.add(A6XX_SP_GS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_GS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_GS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_GS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_GS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_GS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_GS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_GS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_GS_VGS_CNTL(A7XX, 0));
      break;

   case MESA_SHADER_FRAGMENT:
      crb.add(A6XX_SP_PS_CNTL_0(
            .halfregfootprint = xs->info.max_half_reg + 1,
            .fullregfootprint = xs->info.max_reg + 1,
            .branchstack = ir3_shader_branchstack_hw(xs), .threadsize = thrsz,
            .varying = xs->total_in != 0, .lodpixmask = xs->need_full_quad,
            /* inoutregoverlap had no effect on perf in anholt's testing:
             * https://gitlab.freedesktop.org/anholt/mesa/-/commits/tu-inout-reg
             */
            .inoutregoverlap = true, .pixlodenable = xs->need_pixlod,
            .earlypreamble = xs->early_preamble,
            .mergedregs = xs->mergedregs, ));
      if (CHIP >= A8XX) {
         crb.add(RB_PS_CNTL(CHIP,
            .pixlodenable = xs->need_pixlod,
            .lodpixmask = xs->need_full_quad,
         ));
      }
      crb.add(A6XX_SP_PS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_PS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_PS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_PS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_PS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_PS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_PS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_PS_VGS_CNTL(A7XX, 0));

      break;

   case MESA_SHADER_TASK:
   case MESA_SHADER_MESH:
   case MESA_SHADER_COMPUTE:
      thrsz = device->physical_device->info->props.supports_double_threadsize
                 ? thrsz
                 : THREAD128;
      crb.add(A6XX_SP_CS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .threadsize = thrsz,
                                .computerrmodeen = xs->cs.round_robin_mode,
                                .earlypreamble = xs->early_preamble,
                                .mergedregs = xs->mergedregs, ));
      crb.add(A6XX_SP_CS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_CS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_CS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_CS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_CS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_CS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_CS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_CS_VGS_CNTL(A7XX, 0));
      break;

   default:
      UNREACHABLE("bad shader stage");
   }
}
TU_GENX(tu6_emit_xs);

void
tu6_emit_xs_constants(
   struct tu_cs *cs,
   mesa_shader_stage stage, /* xs->type, but xs may be NULL */
   const struct ir3_shader_variant *xs,
   uint64_t binary_iova)
{
   if (!xs)
      return;

   if (cs->device->physical_device->info->chip == A6XX) {
      uint32_t shader_preload_size =
         MIN2(xs->instrlen, cs->device->physical_device->info->props.instr_cache_size);

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 3);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(0) |
                     CP_LOAD_STATE6_0_STATE_TYPE(ST6_SHADER) |
                     CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                     CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                     CP_LOAD_STATE6_0_NUM_UNIT(shader_preload_size));
      tu_cs_emit_qw(cs, binary_iova);
   }

   /* emit immediates */

   const struct ir3_const_state *const_state = ir3_const_state(xs);
   uint32_t base = const_state->allocs.max_const_offset_vec4;
   const struct ir3_imm_const_state *imm_state = &xs->imm_state;
   unsigned immediate_size = tu_xs_get_immediates_packet_size_dwords(xs);

   if (immediate_size > 0) {
      assert(!cs->device->physical_device->info->props.load_shader_consts_via_preamble);
      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 3 + immediate_size);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(base) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                 CP_LOAD_STATE6_0_NUM_UNIT(immediate_size / 4));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));

      tu_cs_emit_array(cs, imm_state->values, immediate_size);
   }

   if (const_state->consts_ubo.idx != -1) {
      uint64_t iova = binary_iova + xs->info.constant_data_offset;
      uint32_t offset = const_state->consts_ubo.idx;

      /* Upload UBO state for the constant data. */
      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 5);
      tu_cs_emit(cs,
                 CP_LOAD_STATE6_0_DST_OFF(offset) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO)|
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                 CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      int size_vec4s = DIV_ROUND_UP(xs->constant_data_size, 16);
      tu_cs_emit_qw(cs,
                    iova |
                    static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32);
   }

   /* emit statically-known FS driver param */
   if (stage == MESA_SHADER_FRAGMENT && const_state->driver_params_ubo.size > 0) {
      uint32_t data[4] = {xs->info.subgroup_size, 0, 0, 0};
      uint32_t size = ARRAY_SIZE(data);

      /* A7XX TODO: Emit data via sub_cs instead of NOP */
      uint64_t iova = tu_cs_emit_data_nop(cs, data, size, 4);
      uint32_t base = const_state->driver_params_ubo.idx;

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 5);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(base) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                 CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      int size_vec4s = DIV_ROUND_UP(size, 4);
      tu_cs_emit_qw(cs, iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32));
   } else if (stage == MESA_SHADER_FRAGMENT && const_state->num_driver_params > 0) {
      uint32_t base =
         const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
      int32_t size = DIV_ROUND_UP(MAX2(const_state->num_driver_params, 4), 4);
      size = MAX2(MIN2(size + base, xs->constlen) - base, 0);

      if (size > 0) {
         tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 3 + 4);
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(base) |
                    CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                    CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                    CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                    CP_LOAD_STATE6_0_NUM_UNIT(size));
         tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
         tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));

         tu_cs_emit(cs, xs->info.subgroup_size);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
      }
   }
}

template <chip CHIP>
void
tu6_emit_cs_config(struct tu_cs *cs,
                   const struct ir3_shader_variant *v,
                   const struct tu_pvtmem_config *pvtmem,
                   uint64_t binary_iova)
{
   bool shared_consts_enable =
      ir3_const_state(v)->push_consts_type == IR3_PUSH_CONSTS_SHARED;

   with_crb (cs) {
      /* A6XX: SP_UPDATE_CNTL must happen before HLSQ_SHARED_CONSTS(), see tu6_emit_program_config */
      crb.add(SP_UPDATE_CNTL(CHIP, .cs_state = true, .cs_uav = true,
                             .cs_shared_const = CHIP == A6XX));

      tu6_emit_shared_consts_enable<CHIP>(crb, shared_consts_enable);
      tu6_emit_xs_config<CHIP>(crb, { .cs = v });
      tu6_emit_xs<CHIP>(crb, cs->device, v->type, v, pvtmem, binary_iova);
   }
   tu6_emit_xs_constants(cs, v->type, v, binary_iova);

   tu_crb crb = cs->crb(0);

   uint32_t shared_size = MAX2((static_cast<int>(v->shared_size) - 1) / 1024, 1);
   enum a6xx_const_ram_mode mode =
      v->constlen > 256 ? CONSTLEN_512 :
      (v->constlen > 192 ? CONSTLEN_256 :
      (v->constlen > 128 ? CONSTLEN_192 : CONSTLEN_128));
   crb.add(
      A6XX_SP_CS_CNTL_1(.shared_size = shared_size, .constantrammode = mode));

   if (CHIP == A6XX && cs->device->physical_device->info->props.has_lpac) {
      crb.add(HLSQ_CS_CTRL_REG1(CHIP, .shared_size = shared_size,
                                .constantrammode = mode));
   }

   uint32_t local_invocation_id =
      ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   uint32_t work_group_id =
      ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID);

   /*
    * Devices that do not support double threadsize take the threadsize from
    * A6XX_SP_PS_WAVE_CNTL_THREADSIZE instead of A6XX_SP_CS_WGE_CNTL_THREADSIZE
    * which is always set to THREAD128.
    */
   enum a6xx_threadsize thrsz = v->info.double_threadsize ? THREAD128 : THREAD64;
   enum a6xx_threadsize thrsz_cs = cs->device->physical_device->info->props
      .supports_double_threadsize ? thrsz : THREAD128;
   if (CHIP == A6XX) {
      crb.add(SP_CS_CONST_CONFIG_0(CHIP, .wgidconstid = work_group_id,
                                        .wgsizeconstid = regid(63, 0),
                                        .wgoffsetconstid = regid(63, 0),
                                        .localidregid = local_invocation_id));
      crb.add(SP_CS_WGE_CNTL(CHIP, .linearlocalidregid = regid(63, 0),
                                  .threadsize = thrsz_cs));

      if (!cs->device->physical_device->info->props.supports_double_threadsize) {
         crb.add(SP_PS_WAVE_CNTL(CHIP, .threadsize = thrsz));
      }

      if (cs->device->physical_device->info->props.has_lpac) {
         crb.add(A6XX_SP_CS_WIE_CNTL_0(.wgidconstid = work_group_id,
                                        .wgsizeconstid = regid(63, 0),
                                        .wgoffsetconstid = regid(63, 0),
                                        .localidregid = local_invocation_id));
         crb.add(SP_CS_WIE_CNTL_1(CHIP, .linearlocalidregid = regid(63, 0),
                                  .threadsize = thrsz));
      }
   } else {
      if (v->type == MESA_SHADER_COMPUTE)
         crb.add(SP_PS_WAVE_CNTL(CHIP, .threadsize = THREAD64));

      crb.add(A6XX_SP_CS_WIE_CNTL_0(.wgidconstid = work_group_id,
                                    .wgsizeconstid = regid(63, 0),
                                    .wgoffsetconstid = regid(63, 0),
                                    .localidregid = local_invocation_id));

      crb.add(SP_CS_WIE_CNTL_1(
         CHIP, .linearlocalidregid = regid(63, 0), .threadsize = thrsz_cs,
         .workitemrastorder = v->cs.force_linear_dispatch
                                 ? WORKITEMRASTORDER_LINEAR
                                 : WORKITEMRASTORDER_TILED));

      crb.add(SP_CS_HYSTERESIS(CHIP, 0)); // Sometimes is 0x08000000
   }
}
TU_GENX(tu6_emit_cs_config);

#define TU6_EMIT_VFD_DEST_MAX_DWORDS (MAX_VERTEX_ATTRIBS + 2)

template <chip CHIP>
static void
tu6_emit_vfd_dest(struct tu_cs *cs,
                  const struct ir3_shader_variant *vs)
{
   int32_t input_for_attr[MAX_VERTEX_ATTRIBS];

   for (unsigned i = 0; i < MAX_VERTEX_ATTRIBS; i++)
      input_for_attr[i] = -1;

   for (unsigned i = 0; i < vs->inputs_count; i++) {
      if (vs->inputs[i].sysval || vs->inputs[i].regid == regid(63, 0))
         continue;

      assert(vs->inputs[i].slot >= VERT_ATTRIB_GENERIC0);
      unsigned loc = vs->inputs[i].slot - VERT_ATTRIB_GENERIC0;
      input_for_attr[loc] = i;
   }

   tu_cs_emit_regs(cs,
                   A6XX_VFD_CNTL_0(
                     .fetch_cnt = vs->attr_in, /* decode_cnt for binning pass ? */
                     .decode_cnt = vs->attr_in));

   if (CHIP >= A8XX) {
      const uint32_t vertexid_regid =
            ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
      const uint32_t instanceid_regid =
            ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);
      const uint32_t viewid_regid =
            ir3_find_sysval_regid(vs, SYSTEM_VALUE_VIEW_INDEX);

      unsigned sideband_count =
         (vertexid_regid != INVALID_REG) +
         (instanceid_regid != INVALID_REG) +
         (viewid_regid != INVALID_REG);

      tu_cs_emit_regs(cs, PC_VS_INPUT_CNTL(CHIP,
         .instr_cnt = vs->attr_in,
         .sideband_cnt = sideband_count,
      ));
   }

   if (vs->attr_in)
      tu_cs_emit_pkt4(cs, REG_A6XX_VFD_DEST_CNTL_INSTR(0), vs->attr_in);

   for (unsigned i = 0; i < vs->attr_in; i++) {
      if (input_for_attr[i] >= 0) {
            unsigned input_idx = input_for_attr[i];
            tu_cs_emit(cs, A6XX_VFD_DEST_CNTL_INSTR(0,
                             .writemask = vs->inputs[input_idx].compmask,
                             .regid = vs->inputs[input_idx].regid).value);
      } else {
            tu_cs_emit(cs, A6XX_VFD_DEST_CNTL_INSTR(0,
                             .writemask = 0,
                             .regid = regid(63, 0)).value);
      }
   }
}

static enum a6xx_tex_prefetch_cmd
tu6_tex_opc_to_prefetch_cmd(opc_t tex_opc)
{
   switch (tex_opc) {
   case OPC_SAM:
      return TEX_PREFETCH_SAM;
   default:
      UNREACHABLE("Unknown tex opc for prefeth cmd");
   }
}

template <chip CHIP>
static void
tu6_emit_fs_inputs(struct tu_cs *cs, const struct ir3_shader_variant *fs)
{
   uint32_t face_regid, coord_regid, zwcoord_regid, samp_id_regid;
   uint32_t ij_regid[IJ_COUNT];
   uint32_t smask_in_regid, shading_rate_regid;

   bool sample_shading = fs->sample_shading;
   bool enable_varyings = fs->total_in > 0;

   samp_id_regid   = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_ID);
   smask_in_regid  = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
   face_regid      = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE);
   coord_regid     = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_COORD);
   zwcoord_regid   = VALIDREG(coord_regid) ? coord_regid + 2 : regid(63, 0);
   shading_rate_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_SHADING_RATE);
   for (unsigned i = 0; i < ARRAY_SIZE(ij_regid); i++)
      ij_regid[i] = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + i);

   if (fs->num_sampler_prefetch > 0) {
      /* FS prefetch reads coordinates from r0.x */
      assert(!VALIDREG(ij_regid[fs->prefetch_bary_type]) ||
             ij_regid[fs->prefetch_bary_type] == regid(0, 0));
   }

   tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL, 1 + fs->num_sampler_prefetch);
   tu_cs_emit(cs, A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_COUNT(fs->num_sampler_prefetch) |
                     COND(CHIP >= A7XX, A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_CONSTSLOTID(0x1ff)) |
                     COND(CHIP >= A7XX, A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_CONSTSLOTID4COORD(0x1ff)) |
                     COND(!VALIDREG(ij_regid[IJ_PERSP_PIXEL]),
                          A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_IJ_WRITE_DISABLE) |
                     COND(fs->prefetch_end_of_quad,
                          A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_ENDOFQUAD));
   for (int i = 0; i < fs->num_sampler_prefetch; i++) {
      const struct ir3_sampler_prefetch *prefetch = &fs->sampler_prefetch[i];
      tu_cs_emit(
         cs, SP_PS_INITIAL_TEX_LOAD_CMD(
                CHIP, i, .src = prefetch->src, .samp_id = prefetch->samp_id,
                .tex_id = prefetch->tex_id, .dst = prefetch->dst,
                .wrmask = prefetch->wrmask, .half = prefetch->half_precision,
                .bindless = prefetch->bindless,
                .cmd = tu6_tex_opc_to_prefetch_cmd(prefetch->tex_opc), ).value);
   }

   if (fs->num_sampler_prefetch > 0) {
      tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_INITIAL_TEX_INDEX_CMD(0), fs->num_sampler_prefetch);
      for (int i = 0; i < fs->num_sampler_prefetch; i++) {
         const struct ir3_sampler_prefetch *prefetch = &fs->sampler_prefetch[i];
         tu_cs_emit(cs,
                    A6XX_SP_PS_INITIAL_TEX_INDEX_CMD_SAMP_ID(prefetch->samp_bindless_id) |
                    A6XX_SP_PS_INITIAL_TEX_INDEX_CMD_TEX_ID(prefetch->tex_bindless_id));
      }
   }

   tu_cs_emit_regs(cs,
      SP_LB_PARAM_LIMIT(CHIP,
         .primallocthreshold =
            cs->device->physical_device->info->props.prim_alloc_threshold),
      SP_REG_PROG_ID_0(CHIP, .faceregid = face_regid,
                         .sampleid = samp_id_regid,
                         .samplemask = smask_in_regid,
                         .centerrhw = ij_regid[IJ_PERSP_CENTER_RHW]),
      SP_REG_PROG_ID_1(CHIP, .ij_persp_pixel = ij_regid[IJ_PERSP_PIXEL],
                         .ij_linear_pixel = ij_regid[IJ_LINEAR_PIXEL],
                         .ij_persp_centroid = ij_regid[IJ_PERSP_CENTROID],
                         .ij_linear_centroid = ij_regid[IJ_LINEAR_CENTROID]),
      SP_REG_PROG_ID_2(CHIP, .ij_persp_sample = ij_regid[IJ_PERSP_SAMPLE],
                         .ij_linear_sample = ij_regid[IJ_LINEAR_SAMPLE],
                         .xycoordregid = coord_regid,
                         .zwcoordregid = zwcoord_regid),
      SP_REG_PROG_ID_3(CHIP, .linelengthregid = 0xfc,
                         .foveationqualityregid = shading_rate_regid), );

   if (CHIP >= A8XX) {
      tu_cs_emit_regs(cs, RB_LB_PARAM_LIMIT(CHIP,
         cs->device->physical_device->info->props.prim_alloc_threshold));
   }

   if (CHIP >= A7XX) {
      uint32_t sysval_regs = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(ij_regid); i++) {
         if (VALIDREG(ij_regid[i])) {
            if (i == IJ_PERSP_CENTER_RHW)
               sysval_regs += 1;
            else
               sysval_regs += 2;
         }
      }

      for (uint32_t sysval : { face_regid, samp_id_regid, smask_in_regid,
                               shading_rate_regid }) {
         if (VALIDREG(sysval))
            sysval_regs += 1;
      }

      for (uint32_t sysval : { coord_regid, zwcoord_regid }) {
         if (VALIDREG(sysval))
            sysval_regs += 2;
      }

      tu_cs_emit_regs(cs, SP_PS_CNTL_1(CHIP,
         .sysval_regs_count = sysval_regs,
         .defer_wave_alloc_dis = true,
         .evict_buf_mode = 1,
         .wave_pair_mode = cs->device->physical_device->info->props.has_fs_wave_pair_mode
                              ? A8XX_WAVE_PAIR_ENABLE
                              : A8XX_WAVE_PAIR_DISABLE,
      ));
   }

   enum a6xx_threadsize thrsz = fs->info.double_threadsize ? THREAD128 : THREAD64;
   tu_cs_emit_regs(cs, SP_PS_WAVE_CNTL(CHIP, .threadsize = thrsz, .varyings = enable_varyings));

   bool need_size = !cs->device->physical_device->info->props.has_implicit_fragface_fragcoord_ij_linear &&
                    (fs->frag_face || fs->fragcoord_compmask != 0);
   bool need_size_persamp = false;
   if (VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW])) {
      if (sample_shading)
         need_size_persamp = true;
      else
         need_size = true;
   }

   tu_cs_emit_regs(cs,
      GRAS_CL_INTERP_CNTL(CHIP,
         .ij_persp_pixel        = VALIDREG(ij_regid[IJ_PERSP_PIXEL]),
         .ij_persp_centroid     = VALIDREG(ij_regid[IJ_PERSP_CENTROID]),
         .ij_persp_sample       = VALIDREG(ij_regid[IJ_PERSP_SAMPLE]),
         .ij_linear_pixel       = VALIDREG(ij_regid[IJ_LINEAR_PIXEL]) || need_size,
         .ij_linear_centroid    = VALIDREG(ij_regid[IJ_LINEAR_CENTROID]),
         .ij_linear_sample      = VALIDREG(ij_regid[IJ_LINEAR_SAMPLE]) || need_size_persamp,
         .coord_mask            = fs->fragcoord_compmask,
         .faceness              = fs->frag_face,
         .centerrhw             = VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW]),
      )
   );

   tu_cs_emit_regs(cs,
      A6XX_RB_INTERP_CNTL(
         .ij_persp_pixel        = VALIDREG(ij_regid[IJ_PERSP_PIXEL]),
         .ij_persp_centroid     = VALIDREG(ij_regid[IJ_PERSP_CENTROID]),
         .ij_persp_sample       = VALIDREG(ij_regid[IJ_PERSP_SAMPLE]),
         .ij_linear_pixel       = VALIDREG(ij_regid[IJ_LINEAR_PIXEL]) || need_size,
         .ij_linear_centroid    = VALIDREG(ij_regid[IJ_LINEAR_CENTROID]),
         .ij_linear_sample      = VALIDREG(ij_regid[IJ_LINEAR_SAMPLE]) || need_size_persamp,
         .coord_mask            = fs->fragcoord_compmask,
         .interp_en             = enable_varyings,
      ),
      A6XX_RB_PS_INPUT_CNTL(
         .samplemask            = VALIDREG(smask_in_regid),
         .postdepthcoverage     = fs->post_depth_coverage,
         .faceness              = fs->frag_face,
         .sampleid              = VALIDREG(samp_id_regid),
         .fragcoordsamplemode   = sample_shading ? FRAGCOORD_SAMPLE : FRAGCOORD_CENTER,
         .centerrhw             = VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW]),
         .foveation             = VALIDREG(shading_rate_regid),
      ),
   );

   tu_cs_emit_regs(cs,
      A6XX_RB_PS_SAMPLEFREQ_CNTL(sample_shading)
   );

   tu_cs_emit_regs(cs,
      GRAS_LRZ_PS_INPUT_CNTL(CHIP,
         .sampleid              = VALIDREG(samp_id_regid),
         .fragcoordsamplemode   = sample_shading ? FRAGCOORD_SAMPLE : FRAGCOORD_CENTER,
      )
   );

   tu_cs_emit_regs(cs,
      A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(sample_shading)
   );

   uint32_t varmask[4] = { 0 };

   for (int i = ir3_next_varying(fs, -1); i < fs->inputs_count;
        i = ir3_next_varying(fs, i)) {
      if (fs->inputs[i].inloc >= fs->total_in)
         continue;

      unsigned loc = fs->inputs[i].inloc;
      for (int j = 0; j < util_last_bit(fs->inputs[i].compmask); j++) {
         uint8_t comploc = loc + j;
         varmask[comploc / 32] |= 1 << (comploc % 32);
      }
   }

   tu_cs_emit_regs(
      cs, VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 0, .dword = ~varmask[0]),
      VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 1, .dword = ~varmask[1]),
      VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 2, .dword = ~varmask[2]),
      VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 3, .dword = ~varmask[3]));

   unsigned primid_loc = ir3_find_input_loc(fs, VARYING_SLOT_PRIMITIVE_ID);
   unsigned viewid_loc = ir3_find_input_loc(fs, VARYING_SLOT_VIEW_INDEX);

   unsigned num_nonpos_var = fs->total_in;
   if (FD_QUIRK(cs->device->physical_device->info, QCTDD08049535_numnonposvar_alignment) &&
       (DIV_ROUND_UP(num_nonpos_var, 4) & 1))
      num_nonpos_var += 4;

   tu_cs_emit_regs(
      cs,
      VPC_PS_CNTL(CHIP, .numnonposvar = num_nonpos_var, .primidloc = primid_loc,
                  .varying = fs && fs->total_in, .viewidloc = viewid_loc));
}

template <chip CHIP>
void
tu6_emit_mesh_custom_primid_cntl(struct tu_cs *cs,
                                 const struct ir3_shader_variant *fs)
{
   /* When the mesh shader writes custom gl_PrimitiveID into SPV (fetched by
    * VPC_PA), disable VFD/PC/VPC HW auto-PrimitiveID injection so PA's value
    * at VARYING_SLOT_PRIMITIVE_ID's varying location is preserved.
    */
   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_6, 1);
   tu_cs_emit(cs, 0);

   tu_cs_emit_regs(cs, PC_PS_CNTL(CHIP, .primitiveiden = false));

   if (fs) {
      unsigned viewid_loc = ir3_find_input_loc(fs, VARYING_SLOT_VIEW_INDEX);
      unsigned num_nonpos_var = fs->total_in;
      if (FD_QUIRK(cs->device->physical_device->info, QCTDD08049535_numnonposvar_alignment) &&
          (DIV_ROUND_UP(num_nonpos_var, 4) & 1))
         num_nonpos_var += 4;

      tu_cs_emit_regs(
         cs,
         VPC_PS_CNTL(CHIP, .numnonposvar = num_nonpos_var, .primidloc = 255,
                     .varying = fs && fs->total_in, .viewidloc = viewid_loc));
   }
}
TU_GENX(tu6_emit_mesh_custom_primid_cntl);

template <chip CHIP>
static void
tu6_emit_fs_outputs(struct tu_cs *cs,
                    const struct ir3_shader_variant *fs)
{
   uint32_t smask_regid, posz_regid, stencilref_regid;

   posz_regid      = ir3_find_output_regid(fs, FRAG_RESULT_DEPTH);
   smask_regid     = ir3_find_output_regid(fs, FRAG_RESULT_SAMPLE_MASK);
   stencilref_regid = ir3_find_output_regid(fs, FRAG_RESULT_STENCIL);

   int output_reg_count = 0;
   uint32_t fragdata_regid[8];
   uint32_t fragdata_aliased_components = 0;

   assert(!fs->color0_mrt);
   for (uint32_t i = 0; i < ARRAY_SIZE(fragdata_regid); i++) {
      int output_idx =
         ir3_find_output(fs, static_cast<gl_varying_slot>(FRAG_RESULT_DATA0 + i));

      if (output_idx < 0) {
         fragdata_regid[i] = INVALID_REG;
         continue;
      }

      const struct ir3_shader_output *fragdata = &fs->outputs[output_idx];
      fragdata_regid[i] = ir3_get_output_regid(fragdata);

      if (VALIDREG(fragdata_regid[i]) || fragdata->aliased_components) {
         /* An invalid reg is only allowed if all components are aliased. */
         assert(VALIDREG(fragdata_regid[i] ||
                         fragdata->aliased_components == 0xf));

         output_reg_count = i + 1;
         fragdata_aliased_components |= fragdata->aliased_components
                                        << (i * 4);
      }
   }

   tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_OUTPUT_CNTL, 1);
   tu_cs_emit(cs, A6XX_SP_PS_OUTPUT_CNTL_DEPTH_REGID(posz_regid) |
                  A6XX_SP_PS_OUTPUT_CNTL_SAMPMASK_REGID(smask_regid) |
                  A6XX_SP_PS_OUTPUT_CNTL_STENCILREF_REGID(stencilref_regid) |
                  COND(fs->dual_src_blend, A6XX_SP_PS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE));

   /* There is no point in having component enabled which is not written
    * by the shader. Per VK spec it is an UB, however a few apps depend on
    * attachment not being changed if FS doesn't have corresponding output.
    */
   uint32_t fs_render_components = 0;

   if (output_reg_count > 0)
      tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_OUTPUT_REG(0), output_reg_count);
   for (uint32_t i = 0; i < output_reg_count; i++) {
      tu_cs_emit(cs, A6XX_SP_PS_OUTPUT_REG_REGID(fragdata_regid[i]) |
                     (COND(fragdata_regid[i] & HALF_REG_ID,
                           A6XX_SP_PS_OUTPUT_REG_HALF_PRECISION)));

      if (VALIDREG(fragdata_regid[i]) ||
                   (fragdata_aliased_components & (0xf << (i * 4)))) {
         fs_render_components |= 0xf << (i * 4);
      }
   }

   tu_cs_emit_regs(cs,
                   A6XX_SP_PS_OUTPUT_MASK(.dword = fs_render_components));

   if (CHIP >= A7XX) {
      tu_cs_emit_regs(
         cs,
         SP_PS_OUTPUT_CONST_CNTL(CHIP,
               .enabled = fragdata_aliased_components != 0),
         SP_PS_OUTPUT_CONST_MASK(CHIP, .dword = fragdata_aliased_components));
   } else {
      assert(fragdata_aliased_components == 0);
   }

   tu_cs_emit_pkt4(cs, REG_A6XX_RB_PS_OUTPUT_CNTL, 1);
   tu_cs_emit(cs, COND(fs->writes_pos, A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_Z) |
                  COND(fs->writes_smask, A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_SAMPMASK) |
                  COND(fs->writes_stencilref, A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_STENCILREF) |
                  COND(fs->dual_src_blend, A6XX_RB_PS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE));

   tu_cs_emit_regs(cs,
                   A6XX_RB_PS_OUTPUT_MASK(.dword = fs_render_components));
}

template <chip CHIP>
void
tu6_emit_vs(struct tu_cs *cs,
            const struct ir3_shader_variant *vs,
            uint32_t view_mask)
{
   bool multi_pos_output = vs->multi_pos_output;

   uint32_t multiview_views = util_logbase2(view_mask) + 1;
   struct fd_reg_pair multiview_cntl = PC_STEREO_RENDERING_CNTL(CHIP,
      .enable = view_mask,
      .disablemultipos = !multi_pos_output,
      .views = multiview_views,
   );

   /* Copy what the blob does here. This will emit an extra 0x3f
    * CP_EVENT_WRITE when multiview is disabled. I'm not exactly sure what
    * this is working around yet.
    */
   if (cs->device->physical_device->info->props.has_cp_reg_write) {
      tu_cs_emit_pkt7(cs, CP_REG_WRITE, 3);
      tu_cs_emit(cs, CP_REG_WRITE_0_TRACKER(UNK_EVENT_WRITE));
      tu_cs_emit(cs, multiview_cntl.reg);
   } else {
      tu_cs_emit_pkt4(cs, multiview_cntl.reg, 1);
   }
   tu_cs_emit(cs, multiview_cntl.value);

   tu_cs_emit_regs(cs, A6XX_VFD_STEREO_RENDERING_CNTL(
      .enable = view_mask,
      .disablemultipos = !multi_pos_output,
      .views = multiview_views,
   ));

   if (view_mask &&
       cs->device->physical_device->info->props.supports_multiview_mask) {
      tu_cs_emit_regs(cs, PC_STEREO_RENDERING_VIEWMASK(CHIP, view_mask));
   }

   if (CHIP >= A7XX) {
      tu_cs_emit_regs(cs, VPC_STEREO_RENDERING_CNTL(CHIP,
         .enable = view_mask,
         .disablemultipos = !multi_pos_output,
         .views = multiview_views,
      ));

      tu_cs_emit_regs(cs, VPC_STEREO_RENDERING_VIEWMASK(CHIP, view_mask));
   }

   tu6_emit_vfd_dest<CHIP>(cs, vs);

   const uint32_t vertexid_regid =
         ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
   const uint32_t instanceid_regid =
         ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);

   /* Note: we currently don't support multiview with tess or GS. If we did,
    * and the HW actually works, then we'd have to somehow share this across
    * stages. Note that the blob doesn't support this either.
    */
   const uint32_t viewid_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_VIEW_INDEX);

   const uint32_t vs_primitiveid_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_PRIMITIVE_ID);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_1, 1);
   tu_cs_emit(cs, A6XX_VFD_CNTL_1_REGID4VTX(vertexid_regid) |
                  A6XX_VFD_CNTL_1_REGID4INST(instanceid_regid) |
                  A6XX_VFD_CNTL_1_REGID4PRIMID(vs_primitiveid_regid) |
                  A6XX_VFD_CNTL_1_REGID4VIEWID(viewid_regid));
}
TU_GENX(tu6_emit_vs);

template <chip CHIP>
void
tu6_emit_hs(struct tu_cs *cs,
            const struct ir3_shader_variant *hs)
{
   const uint32_t hs_rel_patch_regid =
         ir3_find_sysval_regid(hs, SYSTEM_VALUE_REL_PATCH_ID_IR3);
   const uint32_t hs_invocation_regid =
         ir3_find_sysval_regid(hs, SYSTEM_VALUE_TCS_HEADER_IR3);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_2, 1);
   tu_cs_emit(cs, A6XX_VFD_CNTL_2_REGID_HSRELPATCHID(hs_rel_patch_regid) |
                  A6XX_VFD_CNTL_2_REGID_INVOCATIONID(hs_invocation_regid));
}
TU_GENX(tu6_emit_hs);

template <chip CHIP>
void
tu6_emit_ds(struct tu_cs *cs,
            const struct ir3_shader_variant *ds)
{
   const uint32_t ds_rel_patch_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_REL_PATCH_ID_IR3);
   const uint32_t tess_coord_x_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_TESS_COORD);
   const uint32_t tess_coord_y_regid = VALIDREG(tess_coord_x_regid) ?
         tess_coord_x_regid + 1 :
         regid(63, 0);
   const uint32_t ds_primitiveid_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_PRIMITIVE_ID);
   const uint32_t viewid_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_VIEW_INDEX);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_3, 2);
   tu_cs_emit(cs, A6XX_VFD_CNTL_3_REGID_DSRELPATCHID(ds_rel_patch_regid) |
                  A6XX_VFD_CNTL_3_REGID_TESSX(tess_coord_x_regid) |
                  A6XX_VFD_CNTL_3_REGID_TESSY(tess_coord_y_regid) |
                  A6XX_VFD_CNTL_3_REGID_DSPRIMID(ds_primitiveid_regid));
   tu_cs_emit(cs, A6XX_VFD_CNTL_4_REGID_DSVIEWID(viewid_regid)); /* VFD_CNTL_4 */
}
TU_GENX(tu6_emit_ds);

static enum a6xx_tess_output
primitive_to_tess(enum mesa_prim primitive) {
   switch (primitive) {
   case MESA_PRIM_POINTS:
      return TESS_POINTS;
   case MESA_PRIM_LINE_STRIP:
      return TESS_LINES;
   case MESA_PRIM_TRIANGLE_STRIP:
      return TESS_CW_TRIS;
   default:
      UNREACHABLE("");
   }
}

template <chip CHIP>
void
tu6_emit_gs(struct tu_cs *cs,
            const struct ir3_shader_variant *gs)
{
   const uint32_t gsheader_regid =
         ir3_find_sysval_regid(gs, SYSTEM_VALUE_GS_HEADER_IR3);
   const uint32_t viewid_regid =
         ir3_find_sysval_regid(gs, SYSTEM_VALUE_VIEW_INDEX);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_5, 1);
   tu_cs_emit(cs, A6XX_VFD_CNTL_5_REGID_GSHEADER(gsheader_regid) |
                  A6XX_VFD_CNTL_5_REGID_GSVIEWID(viewid_regid));

   if (gs) {
      uint32_t vertices_out, invocations;

      vertices_out = gs->gs.vertices_out - 1;
      enum a6xx_tess_output output = primitive_to_tess(static_cast<enum mesa_prim>(gs->gs.output_primitive));
      invocations = gs->gs.invocations - 1;

      uint32_t primitive_cntl =
         PC_GS_PARAM_0(CHIP, .gs_vertices_out = vertices_out,
                                  .gs_invocations = invocations,
                                  .gs_output = output,).value;

      tu_cs_emit_regs(cs, PC_GS_PARAM_0(CHIP, .dword = primitive_cntl));

      if (CHIP >= A7XX) {
         tu_cs_emit_regs(cs, VPC_GS_PARAM_0(CHIP, .dword = primitive_cntl));
      } else {
         tu_cs_emit_regs(cs, VPC_GS_PARAM(CHIP, .dword = 0xff));
      }
   }
}
TU_GENX(tu6_emit_gs);

template <chip CHIP>
void
tu6_emit_fs(struct tu_cs *cs,
            const struct ir3_shader_variant *fs)
{
   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_6, 1);
   tu_cs_emit(cs, COND(fs && fs->reads_primid, A6XX_VFD_CNTL_6_PRIMID4PSEN));

   tu_cs_emit_regs(cs, PC_PS_CNTL(CHIP, .primitiveiden = fs && fs->reads_primid));

   if (CHIP >= A7XX) {
      tu_cs_emit_regs(cs, GRAS_MODE_CNTL(CHIP, 0x2));
   }

   if (fs) {
      tu6_emit_fs_inputs<CHIP>(cs, fs);
      tu6_emit_fs_outputs<CHIP>(cs, fs);
   } else {
      /* TODO: check if these can be skipped if fs is disabled */
      struct ir3_shader_variant dummy_variant = {};
      tu6_emit_fs_inputs<CHIP>(cs, &dummy_variant);
      tu6_emit_fs_outputs<CHIP>(cs, &dummy_variant);
   }
}
TU_GENX(tu6_emit_fs);

template <chip CHIP>
static void
tu6_emit_variant(struct tu_cs *cs,
                 mesa_shader_stage stage,
                 const struct ir3_shader_variant *xs,
                 struct tu_pvtmem_config *pvtmem_config,
                 uint32_t view_mask,
                 uint64_t binary_iova)
{
   if (stage == MESA_SHADER_COMPUTE || mesa_shader_stage_is_mesh(stage)) {
      tu6_emit_cs_config<CHIP>(cs, xs, pvtmem_config, binary_iova);
      return;
   }

   with_crb(cs) {
      tu6_emit_xs<CHIP>(crb, cs->device, stage, xs, pvtmem_config, binary_iova);
   }

   switch (stage) {
   case MESA_SHADER_VERTEX:
      tu6_emit_vs<CHIP>(cs, xs, view_mask);
      break;
   case MESA_SHADER_TESS_CTRL:
      tu6_emit_hs<CHIP>(cs, xs);
      break;
   case MESA_SHADER_TESS_EVAL:
      tu6_emit_ds<CHIP>(cs, xs);
      break;
   case MESA_SHADER_GEOMETRY:
      tu6_emit_gs<CHIP>(cs, xs);
      break;
   case MESA_SHADER_FRAGMENT:
      tu6_emit_fs<CHIP>(cs, xs);
      break;
   default:
      UNREACHABLE("unknown shader stage");
   }

   tu6_emit_xs_constants(cs, stage, xs, binary_iova);
}

static VkResult
tu_setup_pvtmem(struct tu_device *dev,
                struct tu_shader *shader,
                struct tu_pvtmem_config *config,
                uint32_t pvtmem_bytes,
                bool per_wave)
{
   if (!pvtmem_bytes) {
      memset(config, 0, sizeof(*config));
      return VK_SUCCESS;
   }

   /* There is a substantial memory footprint from private memory BOs being
    * allocated on a per-pipeline basis and it isn't required as the same
    * BO can be utilized by multiple pipelines as long as they have the
    * private memory layout (sizes and per-wave/per-fiber) to avoid being
    * overwritten by other active pipelines using the same BO with differing
    * private memory layouts resulting memory corruption.
    *
    * To avoid this, we create private memory BOs on a per-device level with
    * an associated private memory layout then dynamically grow them when
    * needed and reuse them across pipelines. Growth is done in terms of
    * powers of two so that we can avoid frequent reallocation of the
    * private memory BOs.
    */

   struct tu_pvtmem_bo *pvtmem_bo =
      per_wave ? &dev->wave_pvtmem_bo : &dev->fiber_pvtmem_bo;
   mtx_lock(&pvtmem_bo->mtx);

   if (pvtmem_bo->per_fiber_size < pvtmem_bytes) {
      if (pvtmem_bo->bo)
         tu_bo_finish(dev, pvtmem_bo->bo);

      pvtmem_bo->per_fiber_size =
         util_next_power_of_two(align(pvtmem_bytes, 512));
      pvtmem_bo->per_sp_size =
         align(pvtmem_bo->per_fiber_size *
                  dev->physical_device->info->fibers_per_sp,
               1 << 12);
      if (per_wave && FD_QUIRK(dev->physical_device->info, QCTDD10982019_double_pvtmem_size))
         pvtmem_bo->per_sp_size *= 2;
      uint32_t total_size =
         dev->physical_device->info->num_sp_cores * pvtmem_bo->per_sp_size;

      VkResult result = tu_bo_init_new(dev, NULL, &pvtmem_bo->bo, total_size,
                                       TU_BO_ALLOC_INTERNAL_RESOURCE, "pvtmem");
      if (result != VK_SUCCESS) {
         mtx_unlock(&pvtmem_bo->mtx);
         return result;
      }
   }

   config->per_wave = per_wave;
   config->per_fiber_size = pvtmem_bo->per_fiber_size;
   config->per_sp_size = pvtmem_bo->per_sp_size;

   shader->pvtmem_bo = tu_bo_get_ref(pvtmem_bo->bo);
   config->iova = shader->pvtmem_bo->iova;

   mtx_unlock(&pvtmem_bo->mtx);

   return VK_SUCCESS;
}

static uint64_t
tu_upload_variant(struct tu_cs *cs,
                  const struct ir3_shader_variant *variant)
{
   struct tu_cs_memory memory;

   if (!variant)
      return 0;

   /* this expects to get enough alignment because shaders are allocated first
    * and total size is always aligned correctly
    * note: an assert in tu6_emit_xs_config validates the alignment
    */
   if (tu_cs_alloc(cs, variant->info.size / 4, 1, &memory) != VK_SUCCESS)
      return 0;

   memcpy(memory.map, variant->bin, variant->info.size);
   return memory.iova;
}

static VkResult
tu_upload_shader(struct tu_device *dev,
                 struct tu_shader *shader)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_shader_variant *binning = v ? v->binning : NULL;
   const struct ir3_shader_variant *safe_const = shader->safe_const_variant;
   const struct ir3_shader_variant *safe_const_binning =
      safe_const && v->type == MESA_SHADER_VERTEX ? safe_const->binning : NULL;

   if (v->type == MESA_SHADER_VERTEX && v->stream_output.num_outputs != 0) {
      binning = v;
      safe_const_binning = safe_const;
   }

   uint32_t size = 0;
   if (v->type == MESA_SHADER_VERTEX)
      size += TU6_EMIT_VFD_DEST_MAX_DWORDS;

   const unsigned xs_size = 128;
   const unsigned vpc_size = 64 + (v->stream_output.num_outputs != 0 ? 256 : 0);

   if (shader->embedded_sampler_count > 0) {
      size += shader->embedded_sampler_count * A6XX_TEX_SAMP_DWORDS + A6XX_TEX_SAMP_DWORDS;
   }

   for (auto& variant : {v, binning, safe_const, safe_const_binning}) {
      if (variant) {
         size += xs_size + tu_xs_get_additional_cs_size_dwords(variant);
         size += variant->info.size / 4;
      }
   }

   /* We emit an empty VPC including streamout state in the binning draw state */
   if (binning || v->type == MESA_SHADER_GEOMETRY) {
      size += vpc_size;
      if (safe_const)
         size += vpc_size;
   }

   mtx_lock(&dev->pipeline_mutex);
   VkResult result = tu_suballoc_bo_alloc(&shader->bo, &dev->pipeline_suballoc,
                                          size * 4, 128);
   mtx_unlock(&dev->pipeline_mutex);

   if (result != VK_SUCCESS)
      return result;

   uint32_t pvtmem_size = v->pvtmem_size;
   bool per_wave = v->pvtmem_per_wave;

   /* Shader stages that don't expose private memory are not expected to benefit
    * as much from per-wave layout.
    */
   if ((v->type == MESA_SHADER_COMPUTE ||
        mesa_shader_stage_is_mesh(v->type)) && !per_wave)
      perf_debug(dev, "falling back to per-fiber pvtmem layout");

   if (v->binning) {
      pvtmem_size = MAX2(pvtmem_size, shader->variant->binning->pvtmem_size);
      if (!shader->variant->binning->pvtmem_per_wave)
         per_wave = false;
   }

   if (shader->safe_const_variant) {
      pvtmem_size = MAX2(pvtmem_size, shader->safe_const_variant->pvtmem_size);
      if (!shader->safe_const_variant->pvtmem_per_wave)
         per_wave = false;

      if (shader->safe_const_variant->binning) {
         pvtmem_size = MAX2(pvtmem_size, shader->safe_const_variant->binning->pvtmem_size);
         if (!shader->safe_const_variant->binning->pvtmem_per_wave)
            per_wave = false;
      }
   }

   struct tu_pvtmem_config pvtmem_config;

   result = tu_setup_pvtmem(dev, shader, &pvtmem_config, pvtmem_size, per_wave);
   if (result != VK_SUCCESS) {
      mtx_lock(&dev->pipeline_mutex);
      tu_suballoc_bo_free(&dev->pipeline_suballoc, &shader->bo);
      mtx_unlock(&dev->pipeline_mutex);
      return result;
   }

   TU_RMV(cmd_buffer_suballoc_bo_create, dev, &shader->bo);
   tu_cs_init_suballoc(&shader->cs, dev, &shader->bo);

   if (shader->embedded_sampler_count > 0) {
      struct tu_cs_memory embedded_mem;
      if (tu_cs_alloc(&shader->cs, shader->embedded_sampler_count,
                      A6XX_TEX_SAMP_DWORDS, &embedded_mem) == VK_SUCCESS) {
         memcpy(embedded_mem.map, shader->embedded_samplers,
                shader->embedded_sampler_count * sizeof(*shader->embedded_samplers));
         shader->embedded_samplers_iova = embedded_mem.iova;
      }
   }

   uint64_t iova = tu_upload_variant(&shader->cs, v);
   uint64_t binning_iova = tu_upload_variant(&shader->cs, binning);
   uint64_t safe_const_iova = tu_upload_variant(&shader->cs, safe_const);
   shader->binary_iova = iova;
   shader->safe_const_binary_iova = safe_const_iova;
   shader->pvtmem_config = pvtmem_config;
   uint64_t safe_const_binning_iova = tu_upload_variant(&shader->cs, safe_const_binning);

   struct tu_cs sub_cs;
   tu_cs_begin_sub_stream(&shader->cs, xs_size +
                          tu_xs_get_additional_cs_size_dwords(v), &sub_cs);
   /* For SW multiview (no HW multiview), pass view_mask=0 to avoid enabling
    * the HW stereo rendering registers (PC/VFD_STEREO_RENDERING_CNTL).
    */
   uint32_t hw_view_mask =
      dev->physical_device->info->props.has_hw_multiview
         ? shader->view_mask : 0;

   TU_CALLX(dev, tu6_emit_variant)(
      &sub_cs, shader->variant->type, shader->variant, &pvtmem_config,
      hw_view_mask, iova);
   shader->state = tu_cs_end_draw_state(&shader->cs, &sub_cs);

   if (safe_const) {
      tu_cs_begin_sub_stream(&shader->cs, xs_size +
                             tu_xs_get_additional_cs_size_dwords(safe_const), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(
         &sub_cs, v->type, safe_const, &pvtmem_config, hw_view_mask,
         safe_const_iova);
      shader->safe_const_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);
   }

   if (binning) {
      tu_cs_begin_sub_stream(&shader->cs, xs_size + vpc_size +
                             tu_xs_get_additional_cs_size_dwords(binning), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(
         &sub_cs, v->type, binning, &pvtmem_config, hw_view_mask,
         binning_iova);
      /* emit an empty VPC */
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, binning, NULL, NULL, NULL, NULL);
      shader->binning_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);
   }

   if (safe_const_binning) {
      tu_cs_begin_sub_stream(&shader->cs, xs_size + vpc_size +
         tu_xs_get_additional_cs_size_dwords(safe_const_binning), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(
         &sub_cs, v->type, safe_const_binning, &pvtmem_config, hw_view_mask,
         safe_const_binning_iova);
      /* emit an empty VPC */
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, safe_const_binning, NULL, NULL, NULL, NULL);
      shader->safe_const_binning_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);
   }

   /* We don't support binning variants for GS, so the same draw state is used
    * when binning and when drawing, but the VPC draw state is not executed
    * when binning so we still need to generate an appropriate VPC config for
    * binning.
    */
   if (v->type == MESA_SHADER_GEOMETRY) {
      tu_cs_begin_sub_stream(&shader->cs, vpc_size, &sub_cs);
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, NULL, NULL, NULL, v, NULL);
      shader->binning_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);

      if (safe_const) {
         tu_cs_begin_sub_stream(&shader->cs, vpc_size, &sub_cs);
         TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, NULL, NULL, NULL, safe_const, NULL);
         shader->safe_const_binning_state =
            tu_cs_end_draw_state(&shader->cs, &sub_cs);
      }
   }

   tu_cs_trim_suballoc(&shader->cs, &dev->pipeline_suballoc,
                       &dev->pipeline_mutex, &shader->bo);

   return VK_SUCCESS;
}

static bool
tu_shader_serialize(struct vk_pipeline_cache_object *object,
                    struct blob *blob);

static struct vk_pipeline_cache_object *
tu_shader_deserialize(struct vk_pipeline_cache *cache,
                      const void *key_data,
                      size_t key_size,
                      struct blob_reader *blob);

static void
tu_shader_pipeline_cache_object_destroy(struct vk_device *vk_device,
                                        struct vk_pipeline_cache_object *object)
{
   struct tu_device *device = container_of(vk_device, struct tu_device, vk);
   struct tu_shader *shader =
      container_of(object, struct tu_shader, base);

   vk_pipeline_cache_object_finish(&shader->base);
   tu_shader_destroy(device, shader);
}

const struct vk_pipeline_cache_object_ops tu_shader_ops = {
   .serialize = tu_shader_serialize,
   .deserialize = tu_shader_deserialize,
   .destroy = tu_shader_pipeline_cache_object_destroy,
};

static struct tu_shader *
tu_shader_init(struct tu_device *dev, const void *key_data, size_t key_size)
{
   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct tu_shader, shader, 1);
   VK_MULTIALLOC_DECL_SIZE(&ma, char, obj_key_data, key_size);

   if (!vk_multialloc_zalloc(&ma, &dev->vk.alloc,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE))
      return NULL;

   if (key_size > 0)
      memcpy(obj_key_data, key_data, key_size);

   vk_pipeline_cache_object_init(&dev->vk, &shader->base,
                                 &tu_shader_ops, obj_key_data, key_size);

   shader->const_state.fdm_ubo.idx = -1;
   shader->const_state.discard_rects_ubo.idx = -1;
   shader->const_state.dynamic_offsets_ubo.idx = -1;
   shader->const_state.dynamic_offset_loc = UINT32_MAX;
   shader->const_state.inline_uniforms_ubo.idx = -1;
   shader->const_state.bindless_base_addrs_ubo.idx = -1;
   shader->const_state.rt_params_ubo.idx = -1;

   for (unsigned i = 0; i < MAX_SETS; i++)
      shader->dynamic_descriptor_sizes[i] = -1;

   return shader;
}

template <typename IO>
static void
tu_shader_cache_process_blob(IO &io, struct tu_shader *shader)
{
   io.bytes(&shader->const_state, sizeof(shader->const_state));
   io.bytes(shader->dynamic_descriptor_sizes, sizeof(shader->dynamic_descriptor_sizes));
   io.u32(shader->view_mask);
   io.u8(shader->active_desc_sets);
   io.boolean(shader->per_layer_viewport);

   io.u32(shader->embedded_sampler_count);
   if (shader->embedded_sampler_count > 0) {
      if constexpr (!IO::is_write()) {
         shader->embedded_samplers =
            static_cast<uint32_t (*)[A6XX_TEX_SAMP_DWORDS]>(
               calloc(shader->embedded_sampler_count,
                      sizeof(*shader->embedded_samplers)));
      }
      io.bytes(shader->embedded_samplers,
               shader->embedded_sampler_count * sizeof(*shader->embedded_samplers));
   }

   io.variant(shader->variant);

   uint8_t has_safe_const;
   if constexpr (IO::is_write())
      has_safe_const = shader->safe_const_variant ? 1 : 0;
   io.u8(has_safe_const);
   if (has_safe_const)
      io.variant(shader->safe_const_variant);

   switch (shader->variant->type) {
   case MESA_SHADER_TESS_EVAL:
      io.bytes(&shader->tes, sizeof(shader->tes));
      break;
   case MESA_SHADER_FRAGMENT:
      io.bytes(&shader->fs, sizeof(shader->fs));
      break;
   case MESA_SHADER_TASK:
      io.bytes(&shader->task, sizeof(shader->task));
      break;
   case MESA_SHADER_MESH:
      io.bytes(&shader->mesh, sizeof(shader->mesh));
      break;
   default:
      break;
   }
}

static bool
tu_shader_serialize(struct vk_pipeline_cache_object *object, struct blob *blob)
{
   struct tu_shader *shader = container_of(object, struct tu_shader, base);

   ir3_blob_write writer { blob };
   tu_shader_cache_process_blob(writer, shader);

   return true;
}

static struct vk_pipeline_cache_object *
tu_shader_deserialize(struct vk_pipeline_cache *cache,
                      const void *key_data,
                      size_t key_size,
                      struct blob_reader *blob)
{
   struct tu_device *dev =
      container_of(cache->base.device, struct tu_device, vk);
   struct tu_shader *shader =
      tu_shader_init(dev, key_data, key_size);

   if (!shader)
      return NULL;

   ir3_blob_read reader { blob, dev->compiler };
   tu_shader_cache_process_blob(reader, shader);

   VkResult result = tu_upload_shader(dev, shader);
   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, shader);
      return NULL;
   }

   return &shader->base;
}

static bool
lower_embedded_ycbcr_tex(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   const struct tu_shader_info *info =
      static_cast<const struct tu_shader_info *>(cb_data);
   if (!tex->embedded_sampler ||
       tex->op == nir_texop_txs ||
       tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_lod)
      return false;

   assert(tex->sampler_index < info->embedded_sampler_count);
   const struct vk_sampler_state *samp = &info->embedded_samplers[tex->sampler_index];
   if (!samp->has_ycbcr_conversion)
      return false;

   lower_tex_ycbcr(&samp->ycbcr_conversion, b, tex);
   return true;
}

void
tu_lower_nir(struct tu_device *dev,
             nir_shader *nir,
             const struct tu_shader_key *key,
             const struct ir3_shader_key *ir3_key,
             struct tu_shader_info *info)
{
   if (info->embedded_sampler_count > 0) {
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_embedded_ycbcr_tex,
               nir_metadata_control_flow, info);
   }

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   bool has_hw_multiview =
      dev->physical_device->info->props.has_hw_multiview &&
      !key->mesh_multiview;

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const nir_input_attachment_options att_options = {
         .use_ia_coord_intrin = true,
      };
      NIR_PASS(_, nir, nir_lower_input_attachments, &att_options);

      const nir_lower_sysvals_to_varyings_options sysval_options = {
         .point_coord = true,
         .layer_id = true,
         /* The view index varying relies on the fixed-function view-id
          * injection at VPC_PS_CNTL::VIEWIDLOC, which only works on devices
          * with HW multiview.  On devices without it, don't convert
          * load_view_index to a varying here: with a nonzero view mask
          * tu_nir_lower_multiview_sw_fs replaces it with a gl_Layer read,
          * and with a zero view mask tu_nir_lower_view_to_zero folds it to
          * the spec-mandated constant zero (reading the unwritten varying
          * would return garbage, at least on a702).
          */
         .view_index = has_hw_multiview,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysval_options);
   }

   const struct lower_fdm_options fdm_options = {
      .num_views = MAX2(key->multiview_mask ?
                        util_last_bit(key->multiview_mask) :
                        key->max_fdm_layers, 1),
      .adjust_fragcoord = key->fragment_density_map,
      .use_layer = !key->multiview_mask || !has_hw_multiview,
      .adjust_gmem_fragcoord = key->fragment_density_map && key->custom_resolve,
      .gmem_depth_stencil =
         key->dynamic_renderpass && !(key->read_only_input_attachments & 1),
      .gmem_input_attachment =
         key->dynamic_renderpass ?
         ~(key->read_only_input_attachments >> 1) :
         key->unscaled_input_fragcoord,
   };
   NIR_PASS(_, nir, tu_nir_lower_fdm, &fdm_options);

   if (nir->info.stage != MESA_SHADER_FRAGMENT &&
       !mesa_shader_stage_uses_workgroup(nir->info.stage) &&
       !key->multiview_mask &&
       key->fdm_per_layer) {
      NIR_PASS(_, nir, tu_nir_lower_layered_fdm, &info->per_layer_viewport);
   }

   /* Note that nir_opt_barrier_modes here breaks tests such as
    * dEQP-VK.memory_model.message_passing.ext.u32.coherent.fence_atomic.atomicwrite.device.payload_local.image.guard_local.buffer.vert
    */

   NIR_PASS(_, nir, nir_lower_disordered_control_barriers);
   NIR_PASS(_, nir, nir_opt_acquire_release_barriers, SCOPE_QUEUE_FAMILY);

   /* This needs to happen before multiview lowering which rewrites store
    * instructions of the position variable, so that we can just rewrite one
    * store at the end instead of having to rewrite every store specified by
    * the user.
    */
   ir3_nir_lower_io_vars_to_temporaries(nir);

   bool is_last_stage =
    (nir->info.stage == MESA_SHADER_VERTEX && !ir3_key->has_gs && !ir3_key->tessellation);

   if (nir->info.stage == MESA_SHADER_VERTEX && key->multiview_mask) {
      if (has_hw_multiview) {
         tu_nir_lower_multiview(nir, key->multiview_mask, dev, is_last_stage);
      } else if (is_last_stage) {
         /* SW multiview: the view index is passed as a driver param and
          * each draw is duplicated per-view on the CPU side.  Add a
          * gl_Layer output so the rasterizer targets the right layer.
          */
         tu_nir_lower_multiview_sw_vs(nir);
      }
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT && key->multiview_mask &&
       !has_hw_multiview) {
      /* SW multiview FS: read the view index from gl_Layer instead of
       * from the HW-provided view index sysval.
       */
      tu_nir_lower_multiview_sw_fs(nir);
   }

   if (nir->info.stage == MESA_SHADER_GEOMETRY)
      nir->info.view_mask = key->multiview_mask;

   if (!key->multiview_mask)
      tu_nir_lower_view_to_zero(nir);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && key->force_sample_interp) {
      nir->info.fs.uses_sample_shading = true;
      nir_foreach_shader_in_variable(var, nir) {
         if (!var->data.centroid)
            var->data.sample = true;
      }
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_vec2_index_32bit_offset);

   NIR_PASS(_, nir, nir_convert_address_format, nir_var_mem_global,
            nir_address_format_64bit_global,
            nir_address_format_64bit_global_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global_32bit_offset);

   if (mesa_shader_stage_uses_workgroup(nir->info.stage)) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
               nir_var_mem_shared, shared_type_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, tu_nir_lower_shared_atomic64);

      if (mesa_shader_stage_is_mesh(nir->info.stage)) {
         NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
                  nir_var_mem_task_payload, shared_type_info);
         NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_task_payload,
                  nir_address_format_32bit_offset);
      }

      if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
         const unsigned chunk_size = 16; /* max single store size */
         /* Shared memory is allocated in 1024b chunks in HW, but the zero-init
          * extension only requires us to initialize the memory that the shader
          * is allocated at the API level, and it's up to the user to ensure
          * that accesses are limited to those bounds.
          */
         const unsigned shared_size = align(nir->info.shared_size, chunk_size);
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory, shared_size,
                  chunk_size);
      }

      if (nir->info.stage == MESA_SHADER_TASK) {
         const nir_lower_task_shader_options task_opts = {
            .payload_to_shared_for_atomics = false,
            .payload_to_shared_for_small_types = false,
            .payload_offset_in_bytes = 0,
         };
         NIR_PASS(_, nir, nir_lower_task_shader, task_opts);
      }

      const struct nir_lower_compute_system_values_options compute_sysval_options = {
         .has_base_workgroup_id = (nir->info.stage == MESA_SHADER_COMPUTE),
      };
      NIR_PASS(_, nir, nir_lower_compute_system_values,
               &compute_sysval_options);
   }

   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);

  /* Gather information for transform feedback. This should be called after:
    * - nir_split_per_member_structs.
    * - nir_remove_dead_variables with varyings, so that we could align
    *   stream outputs correctly.
    * - nir_assign_io_var_locations - to have valid driver_location
    */
   if (nir->info.stage == MESA_SHADER_VERTEX ||
         nir->info.stage == MESA_SHADER_TESS_EVAL ||
         nir->info.stage == MESA_SHADER_GEOMETRY)
      nir_shader_gather_xfb_info(nir);

   {
      /* Lower push constant and UBO access sizes before lowering IO, because
       * tu_lower_io() turns push constants and inline uniform blocks into
       * const file loads, which can only load whole 32-bit components.
       */
      nir_lower_mem_access_bit_sizes_options options = {
         .callback = ir3_mem_access_size_align,
         .modes = nir_var_mem_push_const | nir_var_mem_ubo,
      };

      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &options);
   }

   if (nir->info.stage != MESA_SHADER_MESH)
      ir3_nir_lower_io(nir);

   NIR_PASS(_, nir, tu_nir_fixup_fs_per_vertex_inputs);

   if (key->emulate_alpha_to_coverage)
      lower_alpha_to_coverage(nir);
}

static bool
tu_nir_lower_discard_rectangles(nir_shader *nir,
                                struct tu_device *dev,
                                struct tu_shader *shader,
                                const struct tu_shader_key *key)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT || !key->has_discard_rectangles)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_before_impl(impl);

   nir_def *hdr =
      ir3_load_driver_ubo(&b, 4, &shader->const_state.discard_rects_ubo, 0);
   nir_def *enable = nir_i2b(&b, nir_channel(&b, hdr, 0));
   nir_def *exclusive = nir_i2b(&b, nir_channel(&b, hdr, 1));
   nir_def *count = nir_channel(&b, hdr, 2);

   nir_def *frag_coord = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *px = nir_f2i32(&b, nir_ffloor(&b, frag_coord));
   nir_def *px_x = nir_channel(&b, px, 0);
   nir_def *px_y = nir_channel(&b, px, 1);

   nir_def *any_match = nir_imm_false(&b);
   for (unsigned i = 0; i < MESA_VK_MAX_DISCARD_RECTANGLES; i++) {
      nir_def *rect =
         ir3_load_driver_ubo(&b, 4, &shader->const_state.discard_rects_ubo,
                             4 + i * 4);
      nir_def *x0 = nir_channel(&b, rect, 0);
      nir_def *y0 = nir_channel(&b, rect, 1);
      nir_def *x1 = nir_channel(&b, rect, 2);
      nir_def *y1 = nir_channel(&b, rect, 3);

      nir_def *in_x = nir_iand(&b, nir_ige(&b, px_x, x0), nir_ilt(&b, px_x, x1));
      nir_def *in_y = nir_iand(&b, nir_ige(&b, px_y, y0), nir_ilt(&b, px_y, y1));
      nir_def *in_rect = nir_iand(&b, in_x, in_y);
      nir_def *valid = nir_ult(&b, nir_imm_int(&b, i), count);
      any_match = nir_ior(&b, any_match, nir_iand(&b, valid, in_rect));
   }

   /* Exclusive: discard if inside any rect. Inclusive: discard if not inside any rect. */
   nir_def *should_discard = nir_iand(&b, enable, nir_ieq(&b, any_match, exclusive));
   nir_demote_if(&b, should_discard);

   nir->info.fs.uses_discard = true;

   return nir_progress(true, impl, nir_metadata_control_flow);
}

struct tu_tile_image_info {
   bool used;
   bool coherent;
   uint32_t color_mask;
   bool dynamic_color;
   bool uses_depth;
   bool uses_stencil;
};

static bool
tu_nir_lower_tile_image(nir_shader *nir,
                        struct tu_device *dev,
                        struct tu_shader *shader,
                        const struct tu_shader_key *key,
                        struct tu_tile_image_info *info)
{
   *info = {};
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool has_tile_image = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_tile_image) {
            has_tile_image = true;
            break;
         }
      }
      if (has_tile_image)
         break;
   }
   if (!has_tile_image)
      return false;

   nir_builder b = nir_builder_create(impl);
   bool has_hw_multiview =
      dev->physical_device->info->props.has_hw_multiview &&
      !key->mesh_multiview;
   unsigned layer_driver_loc = UINT_MAX;

   if (key->multiview_mask) {
      gl_varying_slot slot =
         has_hw_multiview ? VARYING_SLOT_VIEW_INDEX : VARYING_SLOT_LAYER;
      nir_variable *layer_var =
         nir_find_variable_with_location(nir, nir_var_shader_in, slot);
      if (!layer_var) {
         layer_var = nir_variable_create(nir, nir_var_shader_in,
                                         glsl_int_type(), NULL);
         layer_var->data.location = slot;
         layer_var->data.interpolation = INTERP_MODE_FLAT;
         layer_var->data.driver_location = nir->num_inputs++;
      }
      layer_driver_loc = layer_var->data.driver_location;
   }

   bool is_msaa = key->advanced_blend_samples > 1;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_tile_image)
            continue;

         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         b.cursor = nir_before_instr(instr);

         nir_def *frag = nir_load_frag_coord_unscaled_ir3(&b);
         nir_def *xy = nir_f2i32(&b, nir_trim_vector(&b, frag, 2));
         nir_def *layer;
         if (key->multiview_mask) {
            gl_varying_slot slot =
               has_hw_multiview ? VARYING_SLOT_VIEW_INDEX : VARYING_SLOT_LAYER;
            nir_io_semantics layer_sem = {};
            layer_sem.location = slot;
            layer_sem.num_slots = 1;
            layer = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = layer_driver_loc,
                                   .io_semantics = layer_sem);
         } else {
            layer = nir_imm_int(&b, 0);
         }

         nir_def *coord = nir_vec3(&b, nir_channel(&b, xy, 0),
                                   nir_channel(&b, xy, 1), layer);

         nir_alu_type dtype = nir_intrinsic_dest_type(intr);
         nir_alu_type base_type = nir_alu_type_get_base_type(dtype);

         if (nir_intrinsic_access(intr) & ACCESS_COHERENT)
            info->coherent = true;

         nir_def *tex_offset;
         if (sem.location == FRAG_RESULT_DEPTH) {
            tex_offset = nir_imm_int(&b, 0);
            info->uses_depth = true;
         } else if (sem.location == FRAG_RESULT_STENCIL) {
            tex_offset = nir_imm_int(&b, 1);
            info->uses_stencil = true;
         } else {
            assert(sem.location >= FRAG_RESULT_DATA0);
            unsigned rt = sem.location - FRAG_RESULT_DATA0;
            tex_offset = nir_iadd_imm(&b, intr->src[0].ssa, TU_FB_READ_TEX_BASE + rt);
            if (nir_src_is_const(intr->src[0])) {
               unsigned slot = rt + nir_src_as_uint(intr->src[0]);
               if (slot < MAX_RTS)
                  info->color_mask |= 1u << slot;
            } else {
               info->dynamic_color = true;
               unsigned slots = MAX2(sem.num_slots, 1);
               for (unsigned s = 0; s < slots && rt + s < MAX_RTS; s++)
                  info->color_mask |= 1u << (rt + s);
            }
         }

         nir_tex_instr *tex = nir_tex_instr_create(nir, 3);
         tex->op = is_msaa ? nir_texop_txf_ms : nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->is_array = true;
         tex->coord_components = 3;
         if (sem.location == FRAG_RESULT_DEPTH)
            tex->dest_type = nir_type_float32;
         else if (sem.location == FRAG_RESULT_STENCIL)
            tex->dest_type = nir_type_uint32;
         else
            tex->dest_type = static_cast<nir_alu_type>(base_type | 32);
         tex->texture_index = 0;

         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
         if (is_msaa) {
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ms_index,
                                              intr->src[1].ssa);
         } else {
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                              nir_imm_int(&b, 0));
         }
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_offset);

         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);

         unsigned comp = nir_intrinsic_component(intr);
         nir_def *val = &tex->def;
         if (comp != 0 || intr->def.num_components < 4) {
            unsigned mask = BITFIELD_MASK(intr->def.num_components) << comp;
            val = nir_channels(&b, val, mask);
         }
         if (intr->def.bit_size == 16) {
            if (base_type == nir_type_float)
               val = nir_f2f16(&b, val);
            else if (base_type == nir_type_int)
               val = nir_i2i16(&b, val);
            else
               val = nir_u2u16(&b, val);
         }
         nir_def_replace(&intr->def, val);
      }
   }

   info->used = true;
   if (info->uses_depth || info->uses_stencil) {
      shader->fs.reads_input_attachments = true;
      if (key->dynamic_renderpass)
         shader->fs.dynamic_input_attachments_used |= 1u;
   }

   nir_progress(true, impl, nir_metadata_none);
   return true;
}

static bool
tu_nir_lower_advanced_blend(nir_shader *nir,
                            struct tu_device *dev,
                            struct tu_shader *shader,
                            const struct tu_shader_key *key)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT || !key->advanced_blend_mask)
      return false;

   struct adv_blend_orig_store {
      nir_intrinsic_instr *store;
      nir_def *orig_src;
      unsigned rt;
   };
   struct util_dynarray orig_stores;
   util_dynarray_init(&orig_stores, NULL);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   uint8_t dyn_mask = key->advanced_blend_dyn_enable_mask & key->advanced_blend_mask;
   if (dyn_mask) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (sem.location < FRAG_RESULT_DATA0)
               continue;
            unsigned rt = sem.location - FRAG_RESULT_DATA0;
            if (rt >= MAX_RTS || !(dyn_mask & (1u << rt)))
               continue;
            struct adv_blend_orig_store entry = {
               .store = intr,
               .orig_src = intr->src[0].ssa,
               .rt = rt,
            };
            util_dynarray_append(&orig_stores, entry);
         }
      }
   }

   nir_lower_blend_options opts = {};
   for (unsigned i = 0; i < MAX_RTS; i++) {
      if (!(key->advanced_blend_mask & (1u << i)))
         continue;
      opts.rt[i].format = static_cast<enum pipe_format>(key->advanced_blend[i].format);
      opts.rt[i].colormask = 0xf;
      opts.rt[i].advanced_blend = true;
      opts.rt[i].blend_mode =
         static_cast<enum pipe_advanced_blend_mode>(key->advanced_blend[i].mode);
      opts.rt[i].src_premultiplied = key->advanced_blend[i].src_premultiplied;
      opts.rt[i].dst_premultiplied = key->advanced_blend[i].dst_premultiplied;
      opts.rt[i].overlap =
         static_cast<enum pipe_blend_overlap_mode>(key->advanced_blend[i].overlap);
   }

   bool progress = nir_lower_blend(nir, &opts);
   if (!progress) {
      util_dynarray_fini(&orig_stores);
      return false;
   }

   impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);

   if (orig_stores.size > 0) {
      b.cursor = nir_before_impl(impl);
      nir_def *adv_enables;
      if (dev->compiler->info->props.load_shader_consts_via_preamble) {
         adv_enables = ir3_load_driver_ubo(
            &b, 1, &shader->const_state.fdm_ubo,
            IR3_DP_FS(advanced_blend_enables) - IR3_DP_FS_DYNAMIC);
      } else {
         adv_enables = nir_load_advanced_blend_enables_ir3(&b);
      }
      util_dynarray_foreach(&orig_stores, struct adv_blend_orig_store, entry) {
         nir_def *blended = entry->store->src[0].ssa;
         if (blended == entry->orig_src)
            continue;
         b.cursor = nir_before_instr(&entry->store->instr);
         nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, adv_enables, 1u << entry->rt), 0);
         nir_def *sel = nir_bcsel(&b, cond, blended, entry->orig_src);
         nir_src_rewrite(&entry->store->src[0], sel);
      }
   }
   util_dynarray_fini(&orig_stores);
   bool has_hw_multiview =
      dev->physical_device->info->props.has_hw_multiview &&
      !key->mesh_multiview;
   unsigned layer_driver_loc = UINT_MAX;

   if (key->multiview_mask) {
      gl_varying_slot slot =
         has_hw_multiview ? VARYING_SLOT_VIEW_INDEX : VARYING_SLOT_LAYER;
      nir_variable *layer_var =
         nir_find_variable_with_location(nir, nir_var_shader_in, slot);
      if (!layer_var) {
         layer_var = nir_variable_create(nir, nir_var_shader_in,
                                         glsl_int_type(), NULL);
         layer_var->data.location = slot;
         layer_var->data.interpolation = INTERP_MODE_FLAT;
         layer_var->data.driver_location = nir->num_inputs++;
      }
      layer_driver_loc = layer_var->data.driver_location;
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_output)
            continue;
         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         if (!sem.fb_fetch_output || sem.location < FRAG_RESULT_DATA0)
            continue;

         unsigned rt = sem.location - FRAG_RESULT_DATA0;
         if (rt >= MAX_RTS)
            continue;

         b.cursor = nir_before_instr(instr);

         nir_def *frag = nir_load_frag_coord_unscaled_ir3(&b);
         nir_def *xy = nir_f2i32(&b, nir_trim_vector(&b, frag, 2));
         nir_def *layer;
         if (key->multiview_mask) {
            gl_varying_slot slot =
               has_hw_multiview ? VARYING_SLOT_VIEW_INDEX : VARYING_SLOT_LAYER;
            nir_io_semantics layer_sem = {};
            layer_sem.location = slot;
            layer_sem.num_slots = 1;
            layer = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = layer_driver_loc,
                                   .io_semantics = layer_sem);
         } else {
            layer = nir_imm_int(&b, 0);
         }

         nir_def *coord = nir_vec3(&b, nir_channel(&b, xy, 0),
                                   nir_channel(&b, xy, 1), layer);
         bool is_msaa = key->advanced_blend_samples > 1;
         nir_tex_instr *tex = nir_tex_instr_create(nir, 3);
         tex->op = is_msaa ? nir_texop_txf_ms : nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->is_array = true;
         tex->coord_components = 3;
         tex->dest_type = nir_type_float32;
         tex->texture_index = 0;

         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
         if (is_msaa) {
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ms_index,
                                              nir_load_sample_id(&b));
         } else {
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                              nir_imm_int(&b, 0));
         }
         tex->src[2] = nir_tex_src_for_ssa(
            nir_tex_src_texture_offset,
            nir_imm_int(&b, TU_FB_READ_TEX_BASE + rt));

         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);

         nir_def *val = &tex->def;
         if (intr->def.num_components < 4)
            val = nir_trim_vector(&b, val, intr->def.num_components);
         if (intr->def.bit_size == 16)
            val = nir_f2f16(&b, val);
         nir_def_replace(&intr->def, val);
         BITSET_SET(nir->info.textures_used, TU_FB_READ_TEX_BASE + rt);
      }
   }

   nir->info.fs.uses_fbfetch_output = true;
   nir->info.fs.fbfetch_coherent = true;
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

VkResult
tu_shader_create(struct tu_device *dev,
                 struct tu_shader **shader_out,
                 nir_shader *nir,
                 const struct tu_shader_key *key,
                 const struct tu_shader_info *info,
                 const struct ir3_shader_key *ir3_key,
                 const void *key_data,
                 size_t key_size,
                 struct tu_pipeline_layout *layout,
                 bool executable_info)
{
   struct tu_shader *shader = tu_shader_init(dev, key_data, key_size);

   if (!shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   shader->per_layer_viewport = info->per_layer_viewport;
   shader->const_state.uses_descriptor_heaps = info->uses_descriptor_heaps;

   if (info->embedded_sampler_count > 0) {
      shader->embedded_sampler_count = info->embedded_sampler_count;
      shader->embedded_samplers =
         static_cast<uint32_t (*)[A6XX_TEX_SAMP_DWORDS]>(
            calloc(info->embedded_sampler_count,
                   sizeof(*shader->embedded_samplers)));
      if (!shader->embedded_samplers) {
         vk_free(&dev->vk.alloc, shader);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      for (uint32_t i = 0; i < info->embedded_sampler_count; i++) {
         const struct vk_sampler_state *samp = &info->embedded_samplers[i];
         uint32_t border_idx =
            (vk_border_color_is_custom(samp->border_color) &&
             samp->border_color_index != MESA_VK_MAX_CUSTOM_BORDER_COLOR) ?
            samp->border_color_index : 0;
         tu_sampler_descriptor_init(dev, samp, border_idx,
                                    shader->embedded_samplers[i]);
      }
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       key->fdm_per_layer) {
      shader->fs.max_fdm_layers = key->max_fdm_layers;
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       key->read_only_input_attachments)
      shader->fs.read_only_input_attachments = true;

   for (unsigned i = 0; i < layout->num_sets; i++) {
      if (layout->set[i].layout) {
         shader->dynamic_descriptor_sizes[i] =
            layout->set[i].layout->dynamic_offset_size;
      } else {
         shader->dynamic_descriptor_sizes[i] = -1;
      }
   }

   struct ir3_const_allocations const_allocs = {};
   NIR_PASS(_, nir, tu_lower_io, dev, shader, ir3_key, layout,
            key->read_only_input_attachments, key->dynamic_renderpass,
            &const_allocs);

   shader->view_mask = key->multiview_mask;

   if (mesa_shader_stage_is_mesh(nir->info.stage))
      NIR_PASS(_, nir, tu_nir_lower_mesh_shader, dev, shader, key);

   NIR_PASS(_, nir, tu_nir_lower_discard_rectangles, dev, shader, key);
   bool uses_adv_blend = tu_nir_lower_advanced_blend(nir, dev, shader, key);
   struct tu_tile_image_info tile_info = {};
   tu_nir_lower_tile_image(nir, dev, shader, key, &tile_info);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (uses_adv_blend) {
      nir->info.fs.uses_fbfetch_output = true;
      nir->info.fs.fbfetch_coherent = true;
      for (unsigned i = 0; i < MAX_RTS; i++) {
         if (key->advanced_blend_mask & (1u << i))
            BITSET_SET(nir->info.textures_used, TU_FB_READ_TEX_BASE + i);
      }
   }
   if (tile_info.used) {
      if (tile_info.uses_depth)
         BITSET_SET(nir->info.textures_used, 0);
      if (tile_info.uses_stencil)
         BITSET_SET(nir->info.textures_used, 1);
      if (tile_info.coherent)
         nir->info.fs.fbfetch_coherent = true;
      if (tile_info.color_mask || tile_info.dynamic_color) {
         nir->info.fs.uses_fbfetch_output = true;
         for (unsigned i = 0; i < MAX_RTS; i++) {
            if (tile_info.color_mask & (1u << i))
               BITSET_SET(nir->info.textures_used, TU_FB_READ_TEX_BASE + i);
         }
      }
   }

   struct ir3_shader_nir_options nir_options;
   init_ir3_nir_options(&nir_options, key);

   ir3_finalize_nir(dev->compiler, &nir_options, nir);

   /* This has to happen after finalizing, so that we know the final bitsize
    * after vectorizing.
    */
   {
      /* Lower unaligned SSBO access sizes before tu_nir_lower_ssbo_descriptor()
       * so any resulting 8-bit SSBO loads/stores select the dedicated R8_UINT
       * (+1) descriptor index.
       */
      nir_lower_mem_access_bit_sizes_options ssbo_mem_options = {
         .callback = ir3_mem_access_size_align,
         .modes = nir_var_mem_ssbo,
      };
      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &ssbo_mem_options);
   }

   NIR_PASS(_, nir, tu_nir_lower_ssbo_descriptor, dev);

   if (dev->physical_device->compiler_options.enable_ssbo_emulation) {
      nir_lower_ssbo_options options = {
         .native_offset = true,
         .min_ssbo_size = dev->compiler->info->props.max_storage_buffer_range_bytes,
         .bounds_check = true,
      };

      NIR_PASS(_, nir, nir_lower_ssbo, &options);

      struct lower_ssbo_address_size_state lower_ssbo_state = {
         .dev = dev,
         .shader = shader,
      };
      NIR_PASS(_, nir, tu_nir_lower_ssbo_address_size, &lower_ssbo_state);
   }

   const struct ir3_shader_options options = {
      .api_wavesize = key->api_wavesize,
      .real_wavesize = key->real_wavesize,
      .push_consts_type = shader->const_state.push_consts.type,
      .push_consts_base = shader->const_state.push_consts.lo_dwords,
      .push_consts_dwords = shader->const_state.push_consts.dwords,
      .const_allocs = const_allocs,
      .nir_options = nir_options,
   };

   bool fs_uses_interlock =
      nir->info.stage == MESA_SHADER_FRAGMENT &&
      (nir->info.fs.pixel_interlock_ordered ||
       nir->info.fs.pixel_interlock_unordered ||
       nir->info.fs.sample_interlock_ordered ||
       nir->info.fs.sample_interlock_unordered);

   struct ir3_shader *ir3_shader =
      ir3_shader_from_nir(dev->compiler, nir, &options);

   shader->variant =
      ir3_shader_create_variant(ir3_shader, ir3_key, executable_info);

   if (ir3_exceeds_safe_constlen(shader->variant)) {
      struct ir3_shader_key safe_constlen_key = *ir3_key;
      safe_constlen_key.safe_constlen = true;
      shader->safe_const_variant =
         ir3_shader_create_variant(ir3_shader, &safe_constlen_key,
                                   executable_info);
   }

   ir3_shader_destroy(ir3_shader);

   shader->view_mask = key->multiview_mask;

   switch (shader->variant->type) {
   case MESA_SHADER_TESS_EVAL: {
      const struct ir3_shader_variant *tes = shader->variant;
      if (tes->tess.point_mode) {
         shader->tes.tess_output_lower_left =
            shader->tes.tess_output_upper_left = TESS_POINTS;
      } else if (tes->tess.primitive_mode == TESS_PRIMITIVE_ISOLINES) {
         shader->tes.tess_output_lower_left =
            shader->tes.tess_output_upper_left = TESS_LINES;
      } else if (tes->tess.ccw) {
         /* Tessellation orientation in HW is specified with a lower-left
          * origin, we need to swap them if the origin is upper-left.
          */
         shader->tes.tess_output_lower_left = TESS_CCW_TRIS;
         shader->tes.tess_output_upper_left = TESS_CW_TRIS;
      } else {
         shader->tes.tess_output_lower_left = TESS_CW_TRIS;
         shader->tes.tess_output_upper_left = TESS_CCW_TRIS;
      }

      switch (tes->tess.spacing) {
      case TESS_SPACING_EQUAL:
         shader->tes.tess_spacing = TESS_EQUAL;
         break;
      case TESS_SPACING_FRACTIONAL_ODD:
         shader->tes.tess_spacing = TESS_FRACTIONAL_ODD;
         break;
      case TESS_SPACING_FRACTIONAL_EVEN:
         shader->tes.tess_spacing = TESS_FRACTIONAL_EVEN;
         break;
      case TESS_SPACING_UNSPECIFIED:
      default:
         UNREACHABLE("invalid tess spacing");
      }

      break;
   }
   case MESA_SHADER_FRAGMENT: {
      const struct ir3_shader_variant *fs = shader->variant;
      shader->fs.sample_shading = fs->sample_shading;
      shader->fs.has_fdm = key->fragment_density_map;
      shader->fs.uses_fbfetch_output = fs->fs.uses_fbfetch_output;
      shader->fs.fbfetch_coherent = fs->fs.fbfetch_coherent;
      shader->fs.uses_interlock = fs_uses_interlock;
      if (fs->fs.uses_fbfetch_output || fs->fs.fbfetch_coherent)
         shader->fs.reads_input_attachments = true;
      if (fs->has_kill || fs->writes_smask)
         shader->fs.lrz.status |= TU_LRZ_FORCE_DISABLE_WRITE;
      if (fs->no_earlyz || fs_uses_interlock)
         shader->fs.lrz.status = TU_LRZ_FORCE_DISABLE_LRZ;
      /* FDM isn't compatible with LRZ, because the LRZ image uses the original
       * resolution and we would need to use the low resolution.
       *
       * TODO: Use a patchpoint to only disable LRZ for scaled bins. On a7xx
       * we use GRAS_SC_BIN_CNTL::FORCE_LRZ_DIS instead.
       */
      if (key->fragment_density_map && dev->physical_device->info->chip < 7)
         shader->fs.lrz.status = TU_LRZ_FORCE_DISABLE_LRZ;
      if (!fs->fs.early_fragment_tests &&
          !fs->fs.early_and_late_fragment_tests &&
          (fs->no_earlyz || fs->writes_stencilref)) {
         shader->fs.lrz.force_late_z = true;
      }
      break;
   }
   default:
      break;
   }

   VkResult result = tu_upload_shader(dev, shader);
   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, shader);
      return result;
   }

   *shader_out = shader;
   return VK_SUCCESS;
}

static void
link_opts(nir_shader *shader, void *data)
{
   struct ir3_compiler *compiler = static_cast<struct ir3_compiler *>(data);

   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(compiler, &optimize_options, shader);
}

static void
tu_link_shaders(struct tu_device *dev,
                nir_shader **shaders,
                unsigned shaders_count)
{
   nir_shader *link_shaders[MESA_SHADER_MESH_STAGES] = {};
   assert(shaders_count <= ARRAY_SIZE(link_shaders));

   unsigned link_shaders_count = 0;

   for (unsigned i = 0; i < shaders_count && i <= MESA_SHADER_FRAGMENT; i++) {
      if (shaders[i]) {
         link_shaders[link_shaders_count++] = shaders[i];
      }
   }
   if (link_shaders_count == 0)
      return;

   nir_opt_varyings_bulk(link_shaders, link_shaders_count, true, UINT32_MAX,
                         UINT32_MAX, link_opts, dev->compiler, NULL);

   /* We have to make sure nir_recompute_io_bases is called at least once so
    * that num_inputs/num_outputs is correctly set for all shaders.
    * nir_opt_varyings_bulk will do this for us when linking multiple shaders
    * but not when there is only a single shader. Call it manually in that
    * case.
    */
   if (link_shaders_count == 1) {
      NIR_PASS(_, link_shaders[0], nir_recompute_io_bases,
               nir_var_shader_in | nir_var_shader_out);
   }
}

static uint32_t
tu6_get_tessmode(const struct nir_shader *shader)
{
   enum tess_primitive_mode primitive_mode = shader->info.tess._primitive_mode;
   switch (primitive_mode) {
   case TESS_PRIMITIVE_ISOLINES:
      return IR3_TESS_ISOLINES;
   case TESS_PRIMITIVE_TRIANGLES:
      return IR3_TESS_TRIANGLES;
   case TESS_PRIMITIVE_QUADS:
      return IR3_TESS_QUADS;
   case TESS_PRIMITIVE_UNSPECIFIED:
      return IR3_TESS_NONE;
   default:
      UNREACHABLE("bad tessmode");
   }
}

VkResult
tu_compile_shaders(struct tu_device *device,
                   VkPipelineCreateFlags2KHR pipeline_flags,
                   const VkPipelineShaderStageCreateInfo **stage_infos,
                   nir_shader **nir,
                   const struct tu_shader_key *keys,
                   struct tu_pipeline_layout *layout,
                   const unsigned char *pipeline_blake3,
                   struct tu_shader **shaders,
                   char **nir_initial_disasm,
                   void *nir_initial_disasm_mem_ctx,
                   nir_shader **nir_out,
                   VkPipelineCreationFeedback *stage_feedbacks)
{
   struct ir3_shader_key ir3_key = {};
   struct tu_shader_info info[MESA_SHADER_MESH_STAGES] = {};
   VkResult result = VK_SUCCESS;
   void *mem_ctx = ralloc_context(NULL);
   bool fs_uses_bary = false;
   nir_shader *last_geom = NULL;

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_MESH_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      const VkPipelineShaderStageCreateInfo *stage_info = stage_infos[stage];
      if (!stage_info)
         continue;

      int64_t stage_start = os_time_get_nano();

      nir[stage] = tu_spirv_to_nir(device, mem_ctx, pipeline_flags,
                                   stage_info, &keys[stage], stage,
                                   &info[stage]);
      if (!nir[stage]) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail;
      }

      stage_feedbacks[stage].flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
      stage_feedbacks[stage].duration += os_time_get_nano() - stage_start;
   }

   if (nir[MESA_SHADER_GEOMETRY])
      ir3_key.has_gs = true;

   /* On devices without HW multiview support, multiview is emulated by
    * duplicating draws on the CPU and passing the view index as a VS driver
    * param.  Flag the ir3 key so the compiler makes load_view_index read that
    * driver param instead of the HW SYSTEM_VALUE_VIEW_INDEX sysval.
    */
   if (!device->physical_device->info->props.has_hw_multiview) {
      for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
           stage < MESA_SHADER_MESH_STAGES;
           stage = static_cast<mesa_shader_stage>(stage + 1)) {
         if (keys[stage].multiview_mask) {
            ir3_key.sw_multiview = true;
            break;
         }
      }
   }

   if (nir_initial_disasm) {
      for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
           stage < MESA_SHADER_MESH_STAGES;
           stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage])
         continue;

      nir_initial_disasm[stage] =
         nir_shader_as_str(nir[stage], nir_initial_disasm_mem_ctx);
      }
   }

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_MESH_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage])
         continue;

      int64_t stage_start = os_time_get_nano();

      tu_lower_nir(device, nir[stage], &keys[stage], &ir3_key, &info[stage]);

      stage_feedbacks[stage].duration += os_time_get_nano() - stage_start;
   }

   if (nir[MESA_SHADER_FRAGMENT]) {
      if (nir[MESA_SHADER_MESH])
         last_geom = nir[MESA_SHADER_MESH];
      else if (nir[MESA_SHADER_GEOMETRY])
         last_geom = nir[MESA_SHADER_GEOMETRY];
      else if (nir[MESA_SHADER_TESS_EVAL])
         last_geom = nir[MESA_SHADER_TESS_EVAL];
      else if (nir[MESA_SHADER_VERTEX])
         last_geom = nir[MESA_SHADER_VERTEX];
   }

   /* If retaining NIR for a GPL FS library without its pre-rasterization
    * producer, snapshot FS NIR before lowering barycentrics so final link
    * can lower last_geom + FS together with real vertex IDs.
    */
   if (nir_out && nir[MESA_SHADER_FRAGMENT] && !last_geom) {
      nir_out[MESA_SHADER_FRAGMENT] =
         nir_shader_clone(NULL, nir[MESA_SHADER_FRAGMENT]);
   }

   /* Lower barycentric / PerVertexKHR before tu_link_shaders. Note that
    * nir_opt_varyings does not support either unlowered load_input_vertex or
    * constant-coord load_interpolated_input emitted by barycentric lowering,
    * so when FS uses barycentric we link only pre-FS stages and recompute IO
    * bases directly for FS.
    */
   if (nir[MESA_SHADER_FRAGMENT]) {
      fs_uses_bary = tu_nir_lower_barycentric(last_geom, nir[MESA_SHADER_FRAGMENT]);
   }

   if (fs_uses_bary) {
      tu_link_shaders(device, nir, MESA_SHADER_FRAGMENT);
      NIR_PASS(_, nir[MESA_SHADER_FRAGMENT], nir_recompute_io_bases,
               nir_var_shader_in | nir_var_shader_out);
   } else {
      tu_link_shaders(device, nir, MESA_SHADER_MESH_STAGES);
   }

   if (nir_out) {
      for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
           stage < MESA_SHADER_MESH_STAGES; stage = static_cast<mesa_shader_stage>(stage + 1)) {
         if (!nir[stage] || nir_out[stage])
            continue;

         nir_out[stage] = nir_shader_clone(NULL, nir[stage]);
      }
   }

   /* With pipelines, tessellation modes can be set on either shader, for
    * compatibility with HLSL and GLSL, and the driver is supposed to merge
    * them. Shader objects requires modes to be set on at least the TES except
    * for OutputVertices which has to be set at least on the TCS. Make sure
    * all modes are set on the TES when compiling together multiple shaders,
    * and then from this point on we will use the modes in the TES (and output
    * vertices on the TCS).
    */
   if (nir[MESA_SHADER_TESS_EVAL]) {
      nir_shader *tcs = nir[MESA_SHADER_TESS_CTRL];
      nir_shader *tes = nir[MESA_SHADER_TESS_EVAL];

      if (tes->info.tess._primitive_mode == TESS_PRIMITIVE_UNSPECIFIED)
         tes->info.tess._primitive_mode = tcs->info.tess._primitive_mode;

      tes->info.tess.point_mode |= tcs->info.tess.point_mode;
      tes->info.tess.ccw |= tcs->info.tess.ccw;

      if (tes->info.tess.spacing == TESS_SPACING_UNSPECIFIED) {
         tes->info.tess.spacing = tcs->info.tess.spacing;
      }

      if (tcs->info.tess.tcs_vertices_out == 0)
         tcs->info.tess.tcs_vertices_out = tes->info.tess.tcs_vertices_out;

      ir3_key.tessellation = tu6_get_tessmode(tes);
   }

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_MESH_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage])
         continue;

      if (stage > MESA_SHADER_TESS_CTRL) {
         if (stage == MESA_SHADER_FRAGMENT) {
            ir3_key.tcs_store_primid = ir3_key.tcs_store_primid ||
               (nir[stage]->info.inputs_read & VARYING_BIT_PRIMITIVE_ID);
         } else {
            ir3_key.tcs_store_primid = ir3_key.tcs_store_primid ||
               BITSET_TEST(nir[stage]->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
         }
      }
   }

   /* In the the tess-but-not-FS case we don't know whether the FS will read
    * PrimID so we need to unconditionally store it.
    */
   if (nir[MESA_SHADER_TESS_CTRL] && !nir[MESA_SHADER_FRAGMENT])
      ir3_key.tcs_store_primid = true;

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_MESH_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage] || shaders[stage])
         continue;

      int64_t stage_start = os_time_get_nano();

      struct tu_shader_key stage_key = keys[stage];
      if (stage == MESA_SHADER_MESH && shaders[MESA_SHADER_FRAGMENT]) {
         const struct ir3_shader_variant *fs = shaders[MESA_SHADER_FRAGMENT]->variant;
         uint8_t pv_end = fs->total_in;
         for (unsigned i = 0; i < fs->inputs_count; i++) {
            if (fs->inputs[i].bary &&
                (fs->inputs[i].per_primitive ||
                 fs->inputs[i].slot == VARYING_SLOT_PRIMITIVE_ID))
               pv_end = MIN2(pv_end, fs->inputs[i].inloc);
         }
         stage_key.mesh_pp.pp_count = 0;
         for (unsigned i = 0; i < fs->inputs_count; i++) {
            if (!fs->inputs[i].bary ||
                (!fs->inputs[i].per_primitive &&
                 fs->inputs[i].slot != VARYING_SLOT_PRIMITIVE_ID) ||
                fs->inputs[i].slot == VARYING_SLOT_LAYER ||
                fs->inputs[i].slot == VARYING_SLOT_VIEWPORT)
               continue;
            if (stage_key.mesh_pp.pp_count >= ARRAY_SIZE(stage_key.mesh_pp.pp))
               break;
            stage_key.mesh_pp.pp[stage_key.mesh_pp.pp_count++] = {
               .slot = static_cast<uint8_t>(fs->inputs[i].slot),
               .offset = static_cast<uint8_t>(fs->inputs[i].inloc - pv_end),
               .components = static_cast<uint8_t>(MAX2(util_last_bit(fs->inputs[i].compmask), 1)),
            };
         }
      }

      unsigned char shader_blake3[BLAKE3_KEY_LEN + 1];
      memcpy(shader_blake3, pipeline_blake3, BLAKE3_KEY_LEN);
      shader_blake3[BLAKE3_KEY_LEN] = static_cast<unsigned char>(stage);

      result = tu_shader_create(device,
                                &shaders[stage], nir[stage], &stage_key,
                                &info[stage],
                                &ir3_key, shader_blake3, sizeof(shader_blake3),
                                layout, !!nir_initial_disasm);
      if (result != VK_SUCCESS) {
         goto fail;
      }

      if (stage == MESA_SHADER_FRAGMENT && fs_uses_bary)
         shaders[stage]->fs.uses_barycentric = true;

      stage_feedbacks[stage].duration += os_time_get_nano() - stage_start;
   }

   ralloc_free(mem_ctx);

   return VK_SUCCESS;

fail:
   ralloc_free(mem_ctx);

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_MESH_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (shaders[stage]) {
         tu_shader_destroy(device, shaders[stage]);
      }
      if (nir_out && nir_out[stage]) {
         ralloc_free(nir_out[stage]);
      }
   }

   return result;
}

void
tu_shader_key_subgroup_size(struct tu_shader_key *key,
                            bool allow_varying_subgroup_size,
                            bool require_full_subgroups,
                            const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup_info,
                            struct tu_device *dev)
{
   enum ir3_wavesize_option api_wavesize, real_wavesize;
   if (!dev->physical_device->expose_double_threadsize) {
      api_wavesize = IR3_SINGLE_ONLY;
      real_wavesize = IR3_SINGLE_ONLY;
   } else {
      if (allow_varying_subgroup_size) {
         api_wavesize = real_wavesize = IR3_SINGLE_OR_DOUBLE;
      } else {
         if (subgroup_info) {
            if (subgroup_info->requiredSubgroupSize == dev->compiler->info->threadsize_base) {
               api_wavesize = IR3_SINGLE_ONLY;
            } else {
               assert(subgroup_info->requiredSubgroupSize == dev->compiler->info->threadsize_base * 2);
               api_wavesize = IR3_DOUBLE_ONLY;
            }
         } else {
            /* Match the exposed subgroupSize. */
            api_wavesize = IR3_DOUBLE_ONLY;
         }

         if (require_full_subgroups)
            real_wavesize = api_wavesize;
         else if (api_wavesize == IR3_SINGLE_ONLY)
            real_wavesize = IR3_SINGLE_ONLY;
         else
            real_wavesize = IR3_SINGLE_OR_DOUBLE;
      }
   }

   key->api_wavesize = api_wavesize;
   key->real_wavesize = real_wavesize;
}

void
tu_shader_key_robustness(struct tu_shader_key *key,
                         const struct vk_pipeline_robustness_state *rs)
{
   key->robust_storage_access2 =
      (rs->storage_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT);
   key->robust_uniform_access2 =
      (rs->uniform_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT);
}

static VkResult
tu_empty_shader_create(struct tu_device *dev,
                       struct tu_shader **shader_out,
                       mesa_shader_stage stage)
{
   struct tu_shader *shader = tu_shader_init(dev, NULL, 0);

   if (!shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   mtx_lock(&dev->pipeline_mutex);
   VkResult result = tu_suballoc_bo_alloc(&shader->bo, &dev->pipeline_suballoc,
                                          32 * 4, 128);
   mtx_unlock(&dev->pipeline_mutex);

   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, shader);
      return result;
   }

   TU_RMV(cmd_buffer_suballoc_bo_create, dev, &shader->bo);
   tu_cs_init_suballoc(&shader->cs, dev, &shader->bo);

   struct tu_pvtmem_config pvtmem_config = { };

   struct tu_cs sub_cs;
   tu_cs_begin_sub_stream(&shader->cs, 32, &sub_cs);
   TU_CALLX(dev, tu6_emit_variant)(&sub_cs, stage, NULL, &pvtmem_config, 0, 0);
   shader->state = tu_cs_end_draw_state(&shader->cs, &sub_cs);

   *shader_out = shader;
   return VK_SUCCESS;
}

static VkResult
tu_empty_fs_create(struct tu_device *dev, struct tu_shader **shader,
                   bool fragment_density_map)
{
   struct ir3_shader_key key = {};
   const struct ir3_shader_options options = {};
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);
   nir_builder fs_b;

   fs_b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, nir_options,
                                         "noop_fs");

   *shader = tu_shader_init(dev, NULL, 0);
   if (!*shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   (*shader)->fs.has_fdm = fragment_density_map;
   if (fragment_density_map && dev->physical_device->info->chip < 7)
      (*shader)->fs.lrz.status = TU_LRZ_FORCE_DISABLE_LRZ;

   struct ir3_shader *ir3_shader =
      ir3_shader_from_nir(dev->compiler, fs_b.shader, &options);
   (*shader)->variant = ir3_shader_create_variant(ir3_shader, &key, false);
   ir3_shader_destroy(ir3_shader);

   return tu_upload_shader(dev, *shader);
}

static VkResult
tu_empty_mesh_vs_create(struct tu_device *dev, struct tu_shader **shader)
{
   struct ir3_shader_key key = {};
   const struct ir3_shader_options options = {};
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  nir_options,
                                                  "empty_mesh_vs");
   nir_shader *nir = b.shader;
   nir->info.io_lowered = true;

   *shader = tu_shader_init(dev, NULL, 0);
   if (!*shader) {
      ralloc_free(nir);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   struct ir3_shader *ir3_shader =
      ir3_shader_from_nir(dev->compiler, nir, &options);
   struct ir3_shader_variant *variant =
      ir3_shader_create_variant(ir3_shader, &key, false);
   ir3_shader_destroy(ir3_shader);

   (*shader)->variant = variant;
   if (variant)
      variant->info.max_reg = 31;

   return tu_upload_shader(dev, *shader);
}

VkResult
tu_init_empty_shaders(struct tu_device *dev)
{
   VkResult result;

   result = tu_empty_shader_create(dev, &dev->empty_tcs, MESA_SHADER_TESS_CTRL);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_shader_create(dev, &dev->empty_tes, MESA_SHADER_TESS_EVAL);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_shader_create(dev, &dev->empty_gs, MESA_SHADER_GEOMETRY);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_fs_create(dev, &dev->empty_fs, false);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_fs_create(dev, &dev->empty_fs_fdm, true);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_mesh_vs_create(dev, &dev->empty_mesh_vs);
   if (result != VK_SUCCESS)
      goto out;

   return VK_SUCCESS;

out:
   if (dev->empty_tcs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tcs->base);
   if (dev->empty_tes)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tes->base);
   if (dev->empty_gs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_gs->base);
   if (dev->empty_fs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs->base);
   if (dev->empty_fs_fdm)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs_fdm->base);
   if (dev->empty_mesh_vs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_mesh_vs->base);
   return result;
}

void
tu_destroy_empty_shaders(struct tu_device *dev)
{
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tcs->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tes->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_gs->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs_fdm->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_mesh_vs->base);
}

void
tu_shader_destroy(struct tu_device *dev,
                  struct tu_shader *shader)
{
   tu_cs_finish(&shader->cs);
   TU_RMV(resource_destroy, dev, &shader->bo);

   mtx_lock(&dev->pipeline_mutex);
   tu_suballoc_bo_free(&dev->pipeline_suballoc, &shader->bo);
   mtx_unlock(&dev->pipeline_mutex);

   if (shader->pvtmem_bo)
      tu_bo_finish(dev, shader->pvtmem_bo);

   free(shader->embedded_samplers);

   if (shader->variant)
      ralloc_free(const_cast<struct ir3_shader_variant *>(shader->variant));
   if (shader->safe_const_variant)
      ralloc_free(const_cast<struct ir3_shader_variant *>(shader->safe_const_variant));

   vk_free(&dev->vk.alloc, shader);
}
