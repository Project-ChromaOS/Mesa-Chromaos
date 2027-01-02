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
#include "common/freedreno_vrs.h"
#include "util/format/u_format.h"
#include "util/log.h"
#include "util/ralloc.h"

#include "irn_bindings.h"

static bool
irn_lower_frag_shading_rate_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_load_frag_shading_rate)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   /* HW rate is (w_log2 << 2) | h_log2; Vulkan is (h_log2 << 2) | w_log2. */
   nir_def *hw = &intr->def;
   nir_def *w = nir_iand_imm(b, nir_ushr_imm(b, hw, 2), 3);
   nir_def *h = nir_iand_imm(b, hw, 3);
   nir_def *vk = nir_ior(b, nir_ishl_imm(b, h, 2), w);
   nir_def_rewrite_uses_after(&intr->def, vk);
   return true;
}

static bool
irn_lower_prim_shading_rate_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PRIMITIVE_SHADING_RATE)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *vk = intr->src[0].ssa;
   nir_def *w = nir_iand_imm(b, vk, 3);
   nir_def *h = nir_iand_imm(b, nir_ushr_imm(b, vk, 2), 3);
   nir_def *hw = nir_ior(b, nir_ishl_imm(b, w, 2), h);
   nir_src_rewrite(&intr->src[0], hw);
   return true;
}

static nir_def *
irn_build_f2bf_rte(nir_builder *b, nir_def *f)
{
   nir_def *is_nan = nir_fneu(b, f, f);
   nir_def *bias = nir_iadd_imm(b, nir_iand_imm(b, nir_ushr_imm(b, f, 16), 1), 0x7fff);
   nir_def *rounded = nir_ushr_imm(b, nir_iadd(b, f, bias), 16);
   return nir_u2u16(b, nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc0), rounded));
}

static nir_def *
irn_build_bf2f(nir_builder *b, nir_def *bf)
{
   return nir_ishl_imm(b, nir_u2u32(b, bf), 16);
}

static nir_def *
irn_build_e4m3fn2f(nir_builder *b, nir_def *v8)
{
   nir_def *u = nir_u2u32(b, v8);
   nir_def *s = nir_ishl_imm(b, nir_iand_imm(b, u, 0x80), 24);
   nir_def *e = nir_iand_imm(b, nir_ushr_imm(b, u, 3), 0xf);
   nir_def *m = nir_iand_imm(b, u, 0x7);

   nir_def *is_nan = nir_iand(b, nir_ieq_imm(b, e, 0xf), nir_ieq_imm(b, m, 0x7));
   nir_def *is_zero = nir_iand(b, nir_ieq_imm(b, e, 0), nir_ieq_imm(b, m, 0));
   nir_def *is_denorm = nir_ieq_imm(b, e, 0);

   nir_def *msb = nir_ufind_msb(b, nir_imax(b, m, nir_imm_int(b, 1)));
   nir_def *shift = nir_isub_imm(b, 3, msb);
   nir_def *den_exp = nir_ishl_imm(b, nir_isub_imm(b, 121, shift), 23);
   nir_def *den_man = nir_ishl_imm(b, nir_iand_imm(b, nir_ishl(b, m, shift), 0x7), 20);
   nir_def *den = nir_ior(b, s, nir_ior(b, den_exp, den_man));

   nir_def *norm = nir_ior(b, s,
                           nir_ior(b, nir_ishl_imm(b, nir_iadd_imm(b, e, 120), 23),
                                   nir_ishl_imm(b, m, 20)));
   nir_def *res = nir_bcsel(b, is_denorm, den, norm);
   res = nir_bcsel(b, is_zero, s, res);
   return nir_bcsel(b, is_nan, nir_imm_int(b, 0xffc00000), res);
}

static nir_def *
irn_build_e5m22f(nir_builder *b, nir_def *v8)
{
   nir_def *u = nir_u2u32(b, v8);
   nir_def *s = nir_ishl_imm(b, nir_iand_imm(b, u, 0x80), 24);
   nir_def *e = nir_iand_imm(b, nir_ushr_imm(b, u, 2), 0x1f);
   nir_def *m = nir_iand_imm(b, u, 0x3);

   nir_def *is_nan = nir_iand(b, nir_ieq_imm(b, e, 0x1f), nir_ine_imm(b, m, 0));
   nir_def *is_inf = nir_ieq_imm(b, e, 0x1f);
   nir_def *is_zero = nir_iand(b, nir_ieq_imm(b, e, 0), nir_ieq_imm(b, m, 0));
   nir_def *is_denorm = nir_ieq_imm(b, e, 0);

   nir_def *msb = nir_ufind_msb(b, nir_imax(b, m, nir_imm_int(b, 1)));
   nir_def *shift = nir_isub_imm(b, 2, msb);
   nir_def *den_exp = nir_ishl_imm(b, nir_isub_imm(b, 113, shift), 23);
   nir_def *den_man = nir_ishl_imm(b, nir_iand_imm(b, nir_ishl(b, m, shift), 0x3), 21);
   nir_def *den = nir_ior(b, s, nir_ior(b, den_exp, den_man));

   nir_def *norm = nir_ior(b, s,
                           nir_ior(b, nir_ishl_imm(b, nir_iadd_imm(b, e, 112), 23),
                                   nir_ishl_imm(b, m, 21)));
   nir_def *res = nir_bcsel(b, is_denorm, den, norm);
   res = nir_bcsel(b, is_zero, s, res);
   res = nir_bcsel(b, is_inf, nir_ior_imm(b, s, 0x7f800000), res);
   return nir_bcsel(b, is_nan, nir_imm_int(b, 0xffc00000), res);
}

static nir_def *
irn_build_f2e4m3fn(nir_builder *b, nir_def *f, bool sat)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, f, 24), 0x80);
   nir_def *abs_u = nir_iand_imm(b, f, 0x7fffffff);
   nir_def *e = nir_iadd_imm(b, nir_iand_imm(b, nir_ushr_imm(b, f, 23), 0xff), -120);
   nir_def *m = nir_iand_imm(b, f, 0x7fffff);

   nir_def *is_denorm = nir_ile_imm(b, e, 0);
   nir_def *offset = nir_bcsel(b, is_denorm,
                               nir_imin(b, nir_isub_imm(b, 1, e), nir_imm_int(b, 31)),
                               nir_imm_int(b, 0));
   nir_def *sticky_mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), offset), -1);
   nir_def *sticky = nir_iand(b, is_denorm, nir_ine_imm(b, nir_iand(b, m, sticky_mask), 0));
   nir_def *m2 = nir_bcsel(b, is_denorm, nir_ushr(b, nir_ior_imm(b, m, 0x800000), offset), m);

   nir_def *round_tie = nir_ior(b, sticky, nir_ine_imm(b, nir_iand_imm(b, m2, 0x17ffff), 0));
   nir_def *round_up = nir_iand(b, nir_ine_imm(b, nir_iand_imm(b, m2, 0x080000), 0), round_tie);
   nir_def *m3 = nir_bcsel(b, round_up, nir_iadd_imm(b, m2, 0x100000), m2);
   nir_def *carry = nir_ine_imm(b, nir_iand_imm(b, m3, 0x800000), 0);
   nir_def *e_fin = nir_bcsel(b, carry, nir_iadd_imm(b, e, 1), e);
   nir_def *m_fin = nir_bcsel(b, carry, nir_imm_int(b, 0), m3);

   nir_def *e_bits = nir_bcsel(b, nir_igt_imm(b, e_fin, 0),
                               nir_ishl_imm(b, e_fin, 3), nir_imm_int(b, 0));
   nir_def *res = nir_ior(b, sign, nir_ior(b, e_bits, nir_ushr_imm(b, m_fin, 20)));
   res = nir_bcsel(b, nir_ilt_imm(b, e, -3), sign, res);

   nir_def *is_nan = nir_fneu(b, f, f);
   if (sat) {
      nir_def *gt_448 = nir_ugt_imm(b, abs_u, 0x43e00000);
      res = nir_bcsel(b, gt_448, nir_ior_imm(b, sign, 0x7e), res);
      res = nir_bcsel(b, is_nan, nir_imm_int(b, 0xff), res);
   } else {
      nir_def *gt_464 = nir_ugt_imm(b, abs_u, 0x43e80000);
      res = nir_bcsel(b, nir_ior(b, is_nan, gt_464), nir_imm_int(b, 0xff), res);
   }
   return nir_u2u8(b, res);
}

static nir_def *
irn_build_f2e5m2(nir_builder *b, nir_def *f, bool sat)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, f, 24), 0x80);
   nir_def *abs_u = nir_iand_imm(b, f, 0x7fffffff);
   nir_def *e = nir_iadd_imm(b, nir_iand_imm(b, nir_ushr_imm(b, f, 23), 0xff), -112);
   nir_def *m = nir_iand_imm(b, f, 0x7fffff);

   nir_def *is_denorm = nir_ile_imm(b, e, 0);
   nir_def *offset = nir_bcsel(b, is_denorm,
                               nir_imin(b, nir_isub_imm(b, 1, e), nir_imm_int(b, 31)),
                               nir_imm_int(b, 0));
   nir_def *sticky_mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), offset), -1);
   nir_def *sticky = nir_iand(b, is_denorm, nir_ine_imm(b, nir_iand(b, m, sticky_mask), 0));
   nir_def *m2 = nir_bcsel(b, is_denorm, nir_ushr(b, nir_ior_imm(b, m, 0x800000), offset), m);

   nir_def *round_tie = nir_ior(b, sticky, nir_ine_imm(b, nir_iand_imm(b, m2, 0x2fffff), 0));
   nir_def *round_up = nir_iand(b, nir_ine_imm(b, nir_iand_imm(b, m2, 0x100000), 0), round_tie);
   nir_def *m3 = nir_bcsel(b, round_up, nir_iadd_imm(b, m2, 0x200000), m2);
   nir_def *carry = nir_ine_imm(b, nir_iand_imm(b, m3, 0x800000), 0);
   nir_def *e_fin = nir_bcsel(b, carry, nir_iadd_imm(b, e, 1), e);
   nir_def *m_fin = nir_bcsel(b, carry, nir_imm_int(b, 0), m3);

   nir_def *e_bits = nir_bcsel(b, nir_igt_imm(b, e_fin, 0),
                               nir_ishl_imm(b, e_fin, 2), nir_imm_int(b, 0));
   nir_def *res = nir_ior(b, sign, nir_ior(b, e_bits, nir_ushr_imm(b, m_fin, 21)));
   res = nir_bcsel(b, nir_ilt_imm(b, e, -2), sign, res);

   nir_def *is_nan = nir_fneu(b, f, f);
   if (sat) {
      nir_def *gt_max = nir_ugt_imm(b, abs_u, 0x47600000);
      res = nir_bcsel(b, gt_max, nir_ior_imm(b, sign, 0x7b), res);
      res = nir_bcsel(b, is_nan, nir_imm_int(b, 0xfe), res);
   } else {
      nir_def *ge_inf = nir_uge_imm(b, abs_u, 0x47700000);
      res = nir_bcsel(b, ge_inf, nir_ior_imm(b, sign, 0x7c), res);
      res = nir_bcsel(b, is_nan, nir_imm_int(b, 0xfe), res);
   }
   return nir_u2u8(b, res);
}

static bool
irn_lower_bf16_fp8_filter(const nir_instr *instr, const void *unused)
{
   (void)unused;
   if (instr->type != nir_instr_type_alu)
      return false;
   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_f2bf:
   case nir_op_bf2f:
   case nir_op_bfdot2:
   case nir_op_bfdot3:
   case nir_op_bfdot4:
   case nir_op_bfdot5:
   case nir_op_bfdot8:
   case nir_op_bfdot16:
   case nir_op_bfdot2_fadd:
   case nir_op_bfdot2_bfadd:
   case nir_op_f16dot2_fadd:
   case nir_op_e4m3fn2f:
   case nir_op_e5m22f:
   case nir_op_f2e4m3fn:
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e5m2:
   case nir_op_f2e5m2_sat:
   case nir_op_e4m3fn_dot4_fadd:
   case nir_op_e5m2_dot4_fadd:
   case nir_op_e4m3fn_e5m2_dot4_fadd:
      return true;
   default:
      return false;
   }
}

static nir_def *
irn_lower_bf16_fp8_cb(nir_builder *b, nir_instr *instr, void *unused)
{
   (void)unused;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_f2bf:
      return irn_build_f2bf_rte(b, nir_ssa_for_alu_src(b, alu, 0));
   case nir_op_bf2f:
      return irn_build_bf2f(b, nir_ssa_for_alu_src(b, alu, 0));
   case nir_op_e4m3fn2f:
      return irn_build_e4m3fn2f(b, nir_ssa_for_alu_src(b, alu, 0));
   case nir_op_e5m22f:
      return irn_build_e5m22f(b, nir_ssa_for_alu_src(b, alu, 0));
   case nir_op_f2e4m3fn:
      return irn_build_f2e4m3fn(b, nir_ssa_for_alu_src(b, alu, 0), false);
   case nir_op_f2e4m3fn_sat:
      return irn_build_f2e4m3fn(b, nir_ssa_for_alu_src(b, alu, 0), true);
   case nir_op_f2e5m2:
      return irn_build_f2e5m2(b, nir_ssa_for_alu_src(b, alu, 0), false);
   case nir_op_f2e5m2_sat:
      return irn_build_f2e5m2(b, nir_ssa_for_alu_src(b, alu, 0), true);
   case nir_op_bfdot2:
   case nir_op_bfdot3:
   case nir_op_bfdot4:
   case nir_op_bfdot5:
   case nir_op_bfdot8:
   case nir_op_bfdot16: {
      nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *bv = nir_ssa_for_alu_src(b, alu, 1);
      unsigned n = a->num_components;
      nir_def *acc = nir_fmul(b, irn_build_bf2f(b, nir_channel(b, a, 0)),
                                 irn_build_bf2f(b, nir_channel(b, bv, 0)));
      for (unsigned i = 1; i < n; i++) {
         acc = nir_ffma(b, irn_build_bf2f(b, nir_channel(b, a, i)),
                           irn_build_bf2f(b, nir_channel(b, bv, i)), acc);
      }
      return (alu->def.bit_size == 16) ? irn_build_f2bf_rte(b, acc) : acc;
   }
   case nir_op_bfdot2_fadd:
   case nir_op_bfdot2_bfadd: {
      nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *bv = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *c = nir_ssa_for_alu_src(b, alu, 2);
      if (alu->op == nir_op_bfdot2_bfadd)
         c = irn_build_bf2f(b, c);
      nir_def *acc = nir_ffma(b, irn_build_bf2f(b, nir_channel(b, a, 0)),
                                 irn_build_bf2f(b, nir_channel(b, bv, 0)), c);
      acc = nir_ffma(b, irn_build_bf2f(b, nir_channel(b, a, 1)),
                        irn_build_bf2f(b, nir_channel(b, bv, 1)), acc);
      return (alu->op == nir_op_bfdot2_bfadd) ? irn_build_f2bf_rte(b, acc) : acc;
   }
   case nir_op_f16dot2_fadd: {
      nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *bv = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *c = nir_ssa_for_alu_src(b, alu, 2);
      if (c->bit_size == 16)
         c = nir_f2f32(b, c);
      nir_def *acc = nir_ffma(b, nir_f2f32(b, nir_channel(b, a, 0)),
                                 nir_f2f32(b, nir_channel(b, bv, 0)), c);
      acc = nir_ffma(b, nir_f2f32(b, nir_channel(b, a, 1)),
                        nir_f2f32(b, nir_channel(b, bv, 1)), acc);
      return (alu->def.bit_size == 16) ? nir_f2f16(b, acc) : acc;
   }
   case nir_op_e4m3fn_dot4_fadd:
   case nir_op_e5m2_dot4_fadd:
   case nir_op_e4m3fn_e5m2_dot4_fadd: {
      nir_def *a32 = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *b32 = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *acc = nir_ssa_for_alu_src(b, alu, 2);
      bool a_e5 = (alu->op == nir_op_e5m2_dot4_fadd);
      bool b_e5 = (alu->op == nir_op_e5m2_dot4_fadd ||
                   alu->op == nir_op_e4m3fn_e5m2_dot4_fadd);
      for (unsigned i = 0; i < 4; i++) {
         nir_def *ab = nir_u2u8(b, nir_ushr_imm(b, a32, i * 8));
         nir_def *bb = nir_u2u8(b, nir_ushr_imm(b, b32, i * 8));
         nir_def *af = a_e5 ? irn_build_e5m22f(b, ab) : irn_build_e4m3fn2f(b, ab);
         nir_def *bf = b_e5 ? irn_build_e5m22f(b, bb) : irn_build_e4m3fn2f(b, bb);
         acc = nir_ffma(b, af, bf, acc);
      }
      return acc;
   }
   default:
      return NULL;
   }
}

static bool
irn_lower_64bit_image_io_cb(nir_builder *b, nir_intrinsic_instr *intr, void *unused)
{
   (void)unused;
   if (intr->intrinsic == nir_intrinsic_bindless_image_load &&
       intr->def.bit_size == 64) {
      b->cursor = nir_after_instr(&intr->instr);
      unsigned orig_comps = intr->def.num_components;
      intr->num_components = 2;
      intr->def.num_components = 2;
      intr->def.bit_size = 32;
      nir_intrinsic_set_dest_type(intr, nir_type_uint32);
      nir_def *packed = nir_pack_64_2x32(b, &intr->def);
      nir_def *rep = packed;
      if (orig_comps > 1) {
         nir_def *comps[4] = { packed, nir_imm_int64(b, 0), nir_imm_int64(b, 0), nir_imm_int64(b, 1) };
         rep = nir_vec(b, comps, orig_comps);
      }
      nir_def_rewrite_uses_after(&intr->def, rep);
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_bindless_image_store &&
       intr->src[3].ssa->bit_size == 64) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *v64 = nir_channel(b, intr->src[3].ssa, 0);
      nir_def *v2x32 = nir_unpack_64_2x32(b, v64);
      nir_src_rewrite(&intr->src[3], v2x32);
      intr->num_components = 2;
      nir_intrinsic_set_src_type(intr, nir_type_uint32);
      nir_intrinsic_set_format(intr, PIPE_FORMAT_R32G32_UINT);
      return true;
   }
   return false;
}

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

static bool
irn_has_shared_derefs(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_deref &&
                nir_deref_mode_may_be(nir_instr_as_deref(instr), nir_var_mem_shared))
               return true;
         }
      }
   }
   return false;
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

static nir_def *
irn_build_push_const_tree(nir_builder *b,
                          nir_def *dw_idx,
                          uint32_t base_bytes,
                          uint32_t lo,
                          uint32_t hi,
                          unsigned num_components)
{
   if (lo >= hi) {
      return nir_load_push_constant(b, num_components, 32,
                                    nir_imm_int(b, lo * 4u),
                                    .base = base_bytes,
                                    .range = num_components * 4u);
   }
   uint32_t mid = lo + (hi - lo) / 2u;
   nir_def *left = irn_build_push_const_tree(b, dw_idx, base_bytes, lo, mid, num_components);
   nir_def *right = irn_build_push_const_tree(b, dw_idx, base_bytes, mid + 1u, hi, num_components);
   return nir_bcsel(b, nir_ule_imm(b, dw_idx, mid), left, right);
}

static bool
irn_lower_dynamic_push_const_filter(const nir_instr *instr, const void *unused)
{
   (void)unused;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_load_push_constant &&
          !nir_src_is_const(intr->src[0]) &&
          intr->def.bit_size == 32;
}

static nir_def *
irn_lower_dynamic_push_const_cb(nir_builder *b, nir_instr *instr, void *data)
{
   const struct ir3_shader_variant *v = data;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   uint32_t base = nir_intrinsic_base(intr);
   uint32_t range = nir_intrinsic_range(intr);
   uint32_t max_bytes = v->shader_options.push_consts_dwords
                           ? v->shader_options.push_consts_dwords * 4u
                           : 256u;
   if (range == 0 || base + range > max_bytes)
      range = (base < max_bytes) ? (max_bytes - base) : 4u;
   range = MIN2(range, 256u);
   unsigned ncomp = intr->def.num_components;
   uint32_t total_dw = MAX2(ncomp, DIV_ROUND_UP(range, 4u));
   uint32_t max_idx = (total_dw > ncomp) ? (total_dw - ncomp) : 0u;
   nir_def *dw_idx = nir_ushr_imm(b, intr->src[0].ssa, 2);
   return irn_build_push_const_tree(b, dw_idx, base, 0, max_idx, ncomp);
}

static nir_def *
irn_scale_offset_down(nir_builder *b, nir_def *off, unsigned shift, int depth)
{
   if (shift == 0)
      return off;
   if (nir_src_is_const(nir_src_for_ssa(off))) {
      uint32_t c = nir_src_as_uint(nir_src_for_ssa(off));
      return nir_imm_int(b, c >> shift);
   }
   if (depth >= 4)
      return nir_ushr_imm(b, off, shift);

   nir_instr *parent = nir_def_instr(off);
   if (parent->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(parent);
      uint32_t mask = (1u << shift) - 1u;
      switch (alu->op) {
      case nir_op_ishl: {
         if (nir_src_is_const(alu->src[1].src)) {
            uint32_t k = nir_src_as_uint(alu->src[1].src);
            if (k == shift)
               return nir_mov_alu(b, alu->src[0], 1);
            if (k > shift && k < 32)
               return nir_ishl_imm(b, nir_mov_alu(b, alu->src[0], 1), k - shift);
         }
         break;
      }
      case nir_op_iadd: {
         for (unsigned i = 0; i < 2; i++) {
            if (nir_src_is_const(alu->src[i].src)) {
               uint32_t c = nir_src_as_uint(alu->src[i].src);
               if (c < 0x80000000u && (c & mask) == 0) {
                  nir_def *other = nir_mov_alu(b, alu->src[1 - i], 1);
                  nir_def *scaled = irn_scale_offset_down(b, other, shift, depth + 1);
                  return nir_iadd_imm(b, scaled, c >> shift);
               }
            }
         }
         break;
      }
      case nir_op_imul:
      case nir_op_umul24:
      case nir_op_imul24: {
         for (unsigned i = 0; i < 2; i++) {
            if (nir_src_is_const(alu->src[i].src)) {
               uint32_t c = nir_src_as_uint(alu->src[i].src);
               if (c < 0x80000000u && (c & mask) == 0) {
                  nir_def *other = nir_mov_alu(b, alu->src[1 - i], 1);
                  return nir_imul_imm(b, other, c >> shift);
               }
            }
         }
         break;
      }
      default:
         break;
      }
   }
   return nir_ushr_imm(b, off, shift);
}

static bool
irn_lower_ssbo_offsets_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   unsigned off_idx;
   unsigned bits;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
      off_idx = 1;
      bits = intr->def.bit_size;
      break;
   case nir_intrinsic_store_ssbo:
      off_idx = 2;
      bits = intr->src[0].ssa->bit_size;
      break;
   default:
      return false;
   }
   if (nir_intrinsic_offset_shift(intr) != 0)
      return false;
   unsigned target_shift;
   if (bits == 32 || bits == 64)
      target_shift = 2;
   else if (bits == 16)
      target_shift = 1;
   else
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *scaled = irn_scale_offset_down(b, intr->src[off_idx].ssa, target_shift, 0);
   nir_src_rewrite(&intr->src[off_idx], scaled);
   nir_intrinsic_set_offset_shift(intr, target_shift);
   return true;
}

static bool
irn_lower_barycentric_at_offset_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_barycentric_at_offset &&
       intr->intrinsic != nir_intrinsic_load_barycentric_at_sample)
      return false;

   enum glsl_interp_mode imode = nir_intrinsic_interp_mode(intr);
   bool linear = (imode == INTERP_MODE_NOPERSPECTIVE);
   b->cursor = nir_before_instr(&intr->instr);

   nir_def *off;
   if (intr->intrinsic == nir_intrinsic_load_barycentric_at_offset) {
      off = intr->src[0].ssa;
   } else {
      /* Standard Vulkan 4x MSAA sample offsets relative to pixel center:
       *   0: (-0.125, -0.375), 1: (+0.375, -0.125),
       *   2: (-0.375, +0.125), 3: (+0.125, +0.375). */
      nir_def *sid = intr->src[0].ssa;
      nir_def *s0 = nir_imm_vec2(b, -0.125f, -0.375f);
      nir_def *s1 = nir_imm_vec2(b,  0.375f, -0.125f);
      nir_def *s2 = nir_imm_vec2(b, -0.375f,  0.125f);
      nir_def *s3 = nir_imm_vec2(b,  0.125f,  0.375f);
      nir_def *o01 = nir_bcsel(b, nir_ieq_imm(b, sid, 0), s0, s1);
      nir_def *o23 = nir_bcsel(b, nir_ieq_imm(b, sid, 2), s2, s3);
      off = nir_bcsel(b, nir_ult_imm(b, sid, 2), o01, o23);
   }

   nir_def *ox = nir_channel(b, off, 0);
   nir_def *oy = nir_channel(b, off, 1);
   nir_def *res;
   if (linear) {
      nir_def *ij = nir_load_barycentric_pixel(b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
      nir_def *dx = nir_ddx_fine(b, ij);
      nir_def *dy = nir_ddy_fine(b, ij);
      res = nir_ffma(b, oy, dy, nir_ffma(b, ox, dx, ij));
   } else {
      /* Exact projective barycentric offset via linear screen-space (i/w, j/w, 1/w). */
      nir_def *ij = nir_load_barycentric_pixel(b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *rhw = nir_channel(b, nir_load_frag_coord(b), 3);
      nir_def *ij_rhw = nir_fmul(b, ij, rhw);
      nir_def *ij_off = nir_ffma(b, oy, nir_ddy_fine(b, ij_rhw),
                                 nir_ffma(b, ox, nir_ddx_fine(b, ij_rhw), ij_rhw));
      nir_def *rhw_off = nir_ffma(b, oy, nir_ddy_fine(b, rhw),
                                  nir_ffma(b, ox, nir_ddx_fine(b, rhw), rhw));
      res = nir_fmul(b, ij_off, nir_frcp(b, rhw_off));
   }

   nir_def_replace(&intr->def, res);
   return true;
}

static bool
irn_lower_sample_pos_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_sample_pos)
      return false;

   bool *used_sample_pos = (bool *)data;
   *used_sample_pos = true;

   /* With per-sample shading forced (FRAGCOORD_SAMPLE), hardware gl_FragCoord.xy
    * carries pixel_coord + exact sample_position (including custom sample locs). */
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *fc = nir_load_frag_coord(b);
   nir_def *xy = nir_trim_vector(b, fc, 2);
   nir_def *pos = nir_ffract(b, xy);
   nir_def_replace(&intr->def, pos);
   return true;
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
      if (v->key.rasterflat || v->fs.uses_fbfetch_output ||
          v->key.force_dual_color_blend || v->key.ucp_enables != 0)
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
      v->dual_src_blend = nir->info.fs.color_is_dual_source;
      v->post_depth_coverage = nir->info.fs.post_depth_coverage;
   }

   /* Clean core NIR lowering sequence (keeps pure SSA + 1-bit bools!).
    * Split struct/array temp vars and copy-prop BEFORE deferring any residual
    * indirect/scratch lowering until AFTER `nir_opt_loop_unroll` — otherwise
    * structs or loop-indexed temp arrays (e.g. `eevee_shadow_tilemap_finalize`)
    * prematurely spill to private memory `stp`/`ldp`! */
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   if (stage == MESA_SHADER_FRAGMENT) {
      /* Lower helperInvocationEXT() (OpIsHelperInvocationEXT) before
       * nir_lower_system_values so the generated load_helper_invocation
       * lowers to (load_sample_mask_in == 0) and the temp var promotes to SSA. */
      bool helper_lowered = false;
      NIR_PASS(helper_lowered, nir, nir_lower_is_helper_invocation);
      if (helper_lowered)
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   }

   NIR_PASS(_, nir, nir_lower_system_values);

   /* Fragment barycentric folding, interpolateAtOffset/Sample lowering,
    * gl_SamplePosition lowering, and mediump IO lowering. */
   if (stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_opt_barycentric, false);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               irn_lower_barycentric_at_offset_cb, nir_metadata_control_flow, NULL);
      bool used_sample_pos = false;
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               irn_lower_sample_pos_cb, nir_metadata_control_flow, &used_sample_pos);
      if (used_sample_pos)
         v->sample_shading = true;
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      uint64_t mediump_varyings =
         nir->info.linear_varyings | nir->info.perspective_varyings;
      if (mediump_varyings) {
         NIR_PASS(_, nir, nir_lower_mediump_io, nir_var_shader_in,
                  mediump_varyings, false);
      }
      NIR_PASS(_, nir, nir_lower_mediump_io, nir_var_shader_out, 0, false);
   }

   /* Convert between Adreno HW shading rate ((h_log2 << 2) | w_log2 on A7xx/A830)
    * and SPIR-V ShadingRateKHR / PrimitiveShadingRateKHR ((w_log2 << 2) | h_log2).
    * Must run AFTER nir_lower_system_values so load_frag_shading_rate exists! */
   if (!compiler->info->props.shading_rate_matches_vk) {
      if (stage == MESA_SHADER_FRAGMENT) {
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  irn_lower_frag_shading_rate_cb, nir_metadata_control_flow, NULL);
      } else if (stage == MESA_SHADER_VERTEX) {
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  irn_lower_prim_shading_rate_cb, nir_metadata_control_flow, NULL);
      }
   }

   if (stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_shader_lower_instructions,
               irn_lower_subgroup_id_filter, irn_lower_subgroup_id_cb, v);

      /* Turnip's tu_lower_nir() already runs nir_lower_vars_to_explicit_types +
       * nir_lower_explicit_io on nir_var_mem_shared while leaving the variables
       * in nir->variables (and shared_memory_explicit_layout == false). Re-running
       * nir_lower_vars_to_explicit_types appends onto nir->info.shared_size and
       * DOUBLES v->shared_size (overflowing 5-bit SP_CS_CNTL_1.SHARED_SIZE!).
       * Only lower shared memory when unlowered nir_var_mem_shared derefs remain. */
      if (irn_has_shared_derefs(nir)) {
         if (!nir->info.shared_memory_explicit_layout &&
             nir->info.shared_size == 0) {
            NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
                     nir_var_mem_shared, glsl_get_natural_size_align_bytes);
         }
         NIR_PASS(_, nir, nir_lower_explicit_io,
                  nir_var_mem_shared, nir_address_format_32bit_offset);
         v->shared_size = nir->info.shared_size;
      }

      /* VK_KHR_zero_initialize_workgroup_memory: emit cooperative zero-init
       * loop + workgroup barrier at entrypoint BEFORE lowering compute sysvals
       * (since nir_zero_initialize_shared_memory emits load_local_invocation_index
       * and a local iterator variable). */
      if (nir->info.zero_initialize_shared_memory &&
          nir->info.shared_size > 0 &&
          !nir->info.workgroup_size_variable) {
         const unsigned chunk_size = 16;
         const unsigned shared_size = align(nir->info.shared_size, chunk_size);
         nir->info.shared_size = shared_size;
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory, shared_size, chunk_size);
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
         v->shared_size = nir->info.shared_size;
      }

      const nir_lower_compute_system_values_options csv_opts = {
         .has_base_workgroup_id = true,
         .lower_local_invocation_index = true,
         .lower_global_invocation_id = true,
      };
      NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_opts);
   }

   const nir_lower_mem_access_bit_sizes_options mem_bs_opts = {
      .modes = nir_var_mem_constant | nir_var_mem_ubo | nir_var_mem_global |
               nir_var_mem_shared | nir_var_function_temp | nir_var_mem_ssbo |
               nir_var_mem_push_const,
      .callback = irn_mem_access_size_align,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &mem_bs_opts);
   NIR_PASS(_, nir, nir_shader_lower_instructions,
            irn_lower_dynamic_push_const_filter, irn_lower_dynamic_push_const_cb, v);

   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32, false);
   NIR_PASS(_, nir, nir_lower_ubo_vec4);

   /* Lower texture features not natively supported by Adreno A6xx/A7xx/A8xx HW:
    *  - Adreno A4xx+ has no hardware `sam.p` projective divide (lower_txp).
    *  - Hardware gather4 only accepts a single offset, not 4 per-tap offsets.
    *  - Rectangular textures and invalid non-FS implicit LOD. */
   const nir_lower_tex_options tex_opts = {
      .lower_txp = ~0u,
      .lower_txp_array = true,
      .lower_tg4_offsets = true,
      .lower_rect = true,
      .lower_invalid_implicit_lod = true,
   };
   NIR_PASS(_, nir, nir_lower_tex, &tex_opts);

   /* resinfo returns a cube (array)'s layer count, not its cube count; run before
    * nir_lower_idiv so the generated / 6 division is lowered immediately. */
   const nir_lower_image_options lower_image_opts = {
      .lower_cube_size = true,
      .lower_image_samples_to_one = true,
   };
   NIR_PASS(_, nir, nir_lower_image, &lower_image_opts);

   NIR_PASS(_, nir, nir_opt_idiv_const, 8);
   const nir_lower_idiv_options idiv_opts = {
      .allow_fp16 = false,
      .fp32_udiv_correction = true,
   };
   NIR_PASS(_, nir, nir_lower_idiv, &idiv_opts);
   NIR_PASS(_, nir, nir_opt_shrink_vectors, false);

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

   const enum nir_lower_non_uniform_access_type non_uniform_access_types =
      nir_lower_non_uniform_ubo_access | nir_lower_non_uniform_ssbo_access |
      nir_lower_non_uniform_get_ssbo_size |
      nir_lower_non_uniform_texture_access |
      nir_lower_non_uniform_texture_query | nir_lower_non_uniform_image_access |
      nir_lower_non_uniform_image_query;
   if (nir_has_non_uniform_access(nir, non_uniform_access_types))
      NIR_PASS(_, nir, nir_opt_non_uniform_access);

   NIR_PASS(_, nir, nir_lower_atomics, irn_atomic_supported);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            irn_lower_64bit_image_io_cb, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_lower_instructions,
            irn_lower_bf16_fp8_filter, irn_lower_bf16_fp8_cb, NULL);
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
   NIR_PASS(_, nir, nir_lower_64bit_phis);
   NIR_PASS(_, nir, nir_lower_int64);
   NIR_PASS(_, nir, nir_lower_int64_float_conversions);
   NIR_PASS(_, nir, nir_lower_alu);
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

   const nir_opt_uub_options uub_opts = {
      .opt_imul = true,
   };
   const nir_opt_offsets_options offset_opts = {
      .shared_max = (1 << 12) - 1,
   };
   static const nir_opt_peephole_select_options peep_opts = {
      .limit = 16,
      .indirect_load_ok = true,
      .expensive_alu_ok = true,
      .discard_ok = false,
   };

   bool progress;
   unsigned iter = 0;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(progress, nir, nir_lower_all_phis_to_scalar);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_find_array_copies);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(progress, nir, nir_opt_intrinsics);
      if (stage == MESA_SHADER_FRAGMENT || stage == MESA_SHADER_COMPUTE)
         NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_lower_bit_size, irn_lower_bit_size_cb, NULL);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_uub, &uub_opts);
      NIR_PASS(progress, nir, nir_opt_offsets, &offset_opts);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      bool loop_progress = false;
      NIR_PASS(loop_progress, nir, nir_opt_loop);
      if (loop_progress) {
         progress = true;
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
      }
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
      NIR_PASS(progress, nir, nir_opt_phi_to_bool);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_undef);
      iter++;
   } while (progress && iter < 12);
   nir_sweep(nir);

   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   /* Lower any remaining genuinely dynamic local temp arrays AFTER loop
    * unrolling & struct/array promotion have already eliminated static ones. */
   bool post_lowered = false;
   if (irn_has_function_temp_vars(nir)) {
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_function_temp, 16);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
      post_lowered = true;
   }
   if (irn_has_function_temp_vars(nir)) {
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
      const nir_lower_mem_access_bit_sizes_options scratch_bs_opts = {
         .modes = nir_var_function_temp,
         .callback = irn_mem_access_size_align,
      };
      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &scratch_bs_opts);
      post_lowered = true;
   }

   /* Scale SSBO byte offsets to element offsets in NIR so `(x << 2) >> 2` and
    * `(x * 272 + 212) >> 2` fold into `x` and `x * 68 + 53` before CSE/UUB! */
   bool ssbo_lowered = false;
   NIR_PASS(ssbo_lowered, nir, nir_shader_intrinsics_pass,
            irn_lower_ssbo_offsets_cb, nir_metadata_control_flow, NULL);
   if (post_lowered || ssbo_lowered) {
      bool p2;
      unsigned i2 = 0;
      do {
         p2 = false;
         NIR_PASS(p2, nir, nir_lower_alu_to_scalar, NULL, NULL);
         NIR_PASS(p2, nir, nir_lower_all_phis_to_scalar);
         NIR_PASS(p2, nir, nir_opt_copy_prop);
         NIR_PASS(p2, nir, nir_opt_dce);
         NIR_PASS(p2, nir, nir_opt_cse);
         NIR_PASS(p2, nir, nir_opt_peephole_select, &peep_opts);
         NIR_PASS(p2, nir, nir_opt_algebraic);
         NIR_PASS(p2, nir, nir_lower_bit_size, irn_lower_bit_size_cb, NULL);
         NIR_PASS(p2, nir, nir_opt_constant_folding);
         NIR_PASS(p2, nir, nir_opt_uub, &uub_opts);
         NIR_PASS(p2, nir, nir_opt_dead_cf);
         NIR_PASS(p2, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
         NIR_PASS(p2, nir, nir_opt_remove_phis);
         i2++;
      } while (p2 && i2 < 6);
   }

   NIR_PASS(_, nir, nir_opt_reassociate_matrix_mul);

   /* Late algebraic + 16-bit texture/image dest & source narrowing + free
    * source modifier distribution (matches ir3_nir.c). */
   bool more_late = true;
   unsigned late_iter = 0;
   while (more_late && late_iter < 6) {
      more_late = false;
      NIR_PASS(more_late, nir, nir_opt_algebraic_late);
      if (!more_late) {
         struct nir_opt_tex_srcs_options opt_srcs_options = {
            .sampler_dims = ~0u,
            .src_types = (1u << nir_tex_src_coord) |
                         (1u << nir_tex_src_lod) |
                         (1u << nir_tex_src_bias) |
                         (1u << nir_tex_src_offset) |
                         (1u << nir_tex_src_comparator) |
                         (1u << nir_tex_src_min_lod) |
                         (1u << nir_tex_src_ms_index) |
                         (1u << nir_tex_src_ddx) |
                         (1u << nir_tex_src_ddy),
         };
         struct nir_opt_16bit_tex_image_options opt_16bit_options = {
            .rounding_mode = nir_rounding_mode_rtz,
            .opt_tex_dest_types = nir_type_float,
            .opt_image_dest_types = nir_type_float | nir_type_uint | nir_type_int,
            .opt_image_store_data = true,
            .opt_srcs_options_count = 1,
            .opt_srcs_options = &opt_srcs_options,
         };
         NIR_PASS(_, nir, nir_opt_16bit_tex_image, &opt_16bit_options);
      }
      NIR_PASS(_, nir, nir_opt_algebraic_distribute_src_mods);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
      late_iter++;
   }
   nir_sweep(nir);

   NIR_PASS(_, nir, nir_lower_bit_size, irn_lower_bit_size_cb, NULL);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
   NIR_PASS(_, nir, nir_lower_64bit_phis);
   NIR_PASS(_, nir, nir_lower_int64);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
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
      if (stage == MESA_SHADER_FRAGMENT) {
         v->fs.depth_layout = nir->info.fs.depth_layout;
         v->sample_shading |= nir->info.fs.uses_sample_shading;
         v->dual_src_blend = nir->info.fs.color_is_dual_source;
         v->post_depth_coverage = nir->info.fs.post_depth_coverage;
      }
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
      /* Only draw_id, vtxid_base, instid_base, vtxcnt_max, is_indexed_draw,
       * view_index, draw_id_offset (2 vec4s) are used; Vulkan has no UCPs. */
      return 8 * sizeof(uint32_t);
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
      uint32_t off = cs->allocs.max_const_offset_vec4;
      if (v->type == MESA_SHADER_VERTEX) {
         /* Keep binning VS driver_params at the same const offset as nonbinning VS
          * so a single SB6_VS_SHADER upload feeds both passes. */
         if (v->binning_pass && v->nonbinning && v->nonbinning->const_state) {
            const struct ir3_const_allocation *nb_a =
               &v->nonbinning->const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS];
            if (nb_a->size_vec4 > 0 && nb_a->offset_vec4 >= off)
               off = nb_a->offset_vec4;
         }
         /* CP_DRAW_INDIRECT_MULTI treats DST_OFF == 0 as disabled; reserve vec4 0
          * so VS driver params always live at offset_vec4 >= 1. */
         if (off == 0)
            off = 1;
      }
      a->offset_vec4 = off;
      a->size_vec4 = DIV_ROUND_UP(dp_bytes, 16);
      cs->allocs.max_const_offset_vec4 = MAX2(cs->allocs.max_const_offset_vec4,
                                              a->offset_vec4 + a->size_vec4);
   }
   cs->num_driver_params = MAX2(cs->num_driver_params, dp_bytes / 4);
   return (int32_t)(a->offset_vec4 * 4);
}

int32_t
irn_const_state_driver_params_ubo(struct ir3_shader_variant *v)
{
   /* Vertex shader driver params (draw_id, base_vertex, base_instance) MUST live
    * in the direct VS constant file (not a UBO) so CP_DRAW_INDIRECT_MULTI can
    * update c[DST_OFF * 4] per draw for indirect / multi-draw-indirect calls. */
   if (!v || v->type == MESA_SHADER_VERTEX ||
       !v->compiler || !v->compiler->info ||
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

static bool
irn_lower_convert_alu_types(nir_intrinsic_instr *conv)
{
   if (nir_src_is_const(conv->src[0]))
      return true;
   nir_alu_type src_type = nir_intrinsic_src_type(conv);
   nir_alu_type dest_type = nir_intrinsic_dest_type(conv);
   nir_rounding_mode rounding = nir_intrinsic_rounding_mode(conv);
   if (rounding == nir_rounding_mode_undef && !nir_intrinsic_saturate(conv))
      return true;
   nir_alu_type sb = nir_alu_type_get_base_type(src_type);
   nir_alu_type db = nir_alu_type_get_base_type(dest_type);
   unsigned sbits = nir_alu_type_get_type_size(src_type);
   unsigned dbits = nir_alu_type_get_type_size(dest_type);
   if (sb != nir_type_float && db != nir_type_float)
      return true;
   if (sb == nir_type_float && db == nir_type_float && dbits > sbits)
      return true;
   if (dbits > 32 || sbits > 32 || dbits < 16 || sbits < 16)
      return true;
   return false;
}

static const nir_shader_compiler_options irn_base_nir_options = {
   .compact_arrays = true,
   .lower_fpow = true,
   .lower_scmp = true,
   .lower_flrp16 = true,
   .lower_flrp32 = true,
   .lower_flrp64 = true,
   .lower_ffract = true,
   .lower_fmod = true,
   .lower_fdiv = true,
   .lower_isign = true,
   .lower_find_lsb = true,
   .lower_ifind_msb = true,
   .lower_ufind_msb = true,
   .lower_mul_high = true,
   .lower_mul_2x32_64 = true,
   .lower_int64_options = (nir_lower_int64_options)~0u,
   .float_mul_add16 = nir_float_muladd_support_has_fmad | nir_float_muladd_support_fuse,
   .float_mul_add32 = nir_float_muladd_support_has_fmad | nir_float_muladd_support_fuse,
   .float_mul_add64 = nir_float_muladd_support_has_fmad | nir_float_muladd_support_fuse,
   .vertex_id_zero_based = false,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .lower_helper_invocation = true,
   .lower_bitfield_insert = true,
   .lower_bitfield_extract = true,
   .lower_bitfield_extract8 = true,
   .lower_bitfield_extract16 = true,
   .lower_pack_half_2x16 = true,
   .lower_pack_snorm_4x8 = true,
   .lower_pack_snorm_2x16 = true,
   .lower_pack_unorm_4x8 = true,
   .lower_pack_unorm_2x16 = true,
   .lower_unpack_half_2x16 = true,
   .lower_unpack_snorm_4x8 = true,
   .lower_unpack_snorm_2x16 = true,
   .lower_unpack_unorm_4x8 = true,
   .lower_unpack_unorm_2x16 = true,
   .lower_pack_split = true,
   .lower_pack_64_4x16 = true,
   .lower_to_scalar = true,
   .has_find_msb_rev = true,
   .has_imad8 = true,
   .has_imad16 = true,
   .has_imul24 = true,
   .has_umul24 = true,
   .has_umad24 = true,
   .has_umul_16x16 = false,
   .has_umul_32x16 = true,
   .has_icsel_eqz32 = true,
   .has_icsel_eqz16 = true,
   .has_fsub = true,
   .has_isub = true,
   .force_indirect_unrolling = nir_var_all,
   .force_indirect_unrolling_sampler = true,
   .lower_uniforms_to_ubo = true,
   .max_unroll_iterations = 32,
   .max_samples = 4,
   .has_fmulz = true,
   .lower_fmulz_with_abs_min = true,
   .lower_cs_local_index_to_id = true,
   .lower_wpos_pntc = true,
   .lower_hadd = true,
   .lower_hadd64 = true,
   .lower_uadd_sat = true,
   .lower_usub_sat = true,
   .lower_iadd_sat = true,
   .lower_fisnormal = true,
   .lower_bfloat16_conversions = true,
   .lower_device_index_to_zero = true,
   .instance_id_includes_base_index = true,
   .has_bit_test = true,
   .support_16bit_alu = true,
   .divergence_analysis_options = nir_divergence_uniform_load_tears,
   .scalarize_ddx = true,
   .has_global_offset = true,
   .lower_convert_alu_types = irn_lower_convert_alu_types,
};

void
irn_compiler_init(struct ir3_compiler *compiler,
                  const struct fd_dev_id *dev_id,
                  const struct fd_dev_info *dev_info,
                  bool storage_16bit,
                  bool storage_8bit)
{
   memset(compiler, 0, sizeof(*compiler));
   compiler->dev_id = dev_id;
   compiler->info = dev_info;
   compiler->gen = dev_info->chip;
   compiler->is_64bit = true;
   compiler->options.storage_16bit = storage_16bit;
   compiler->options.storage_8bit = storage_8bit;
   compiler->options.push_ubo_with_preamble = true;
   compiler->options.disable_cache = true;

   compiler->branchstack_size = dev_info->props.has_dual_wave_dispatch ? 512 : 256;
   compiler->max_branchstack = 64;
   compiler->num_predicates = 4;
   compiler->bitops_can_write_predicates = true;
   compiler->has_branch_and_or = true;
   compiler->has_predication = true;
   compiler->has_rpt_bary_f = true;
   compiler->has_shfl = true;
   compiler->mergedregs = true;
   compiler->has_alias_tex = (compiler->gen >= 7);
   compiler->has_clip_cull = true;
   compiler->has_preamble = true;
   compiler->samgq_workaround = true;
   compiler->shared_consts_base_offset = -1;

   compiler->max_const_pipeline = 512;
   compiler->max_const_frag = 512;
   compiler->max_const_geom = 512;
   compiler->max_const_safe = 100;
   compiler->max_const_compute = 512;

   if (compiler->gen == 7) {
      compiler->delay_slots.alu_to_alu = 2;
      compiler->delay_slots.non_alu = 5;
      compiler->delay_slots.cat3_src2_read = 1;
   } else {
      compiler->delay_slots.alu_to_alu = 3;
      compiler->delay_slots.non_alu = 6;
      compiler->delay_slots.cat3_src2_read = 2;
   }

   compiler->compute_lb_size = dev_info->compute_lb_size
      ? dev_info->compute_lb_size
      : (compiler->max_const_compute * 16 * dev_info->wave_granularity +
         dev_info->cs_shared_mem_size);

   compiler->pvtmem_per_fiber_align = 512;
   compiler->max_pvtmem_size = 128 * compiler->pvtmem_per_fiber_align;
   compiler->has_isam_ssbo = true;
   compiler->reg_size_vec4 = dev_info->props.reg_size_vec4;
   compiler->flat_bypass = true;
   compiler->levels_add_one = false;
   compiler->unminify_coords = false;
   compiler->txf_ms_with_isam = false;
   compiler->array_index_add_half = true;
   compiler->instr_align = 16;
   compiler->const_upload_unit = 4;
   compiler->bool_type = TYPE_U16;
   compiler->has_shared_regfile = true;
   compiler->has_ldc_ubos = true;
   compiler->has_bitwise_triops = true;

   compiler->nir_options = irn_base_nir_options;
   compiler->nir_options.lower_fquantize2f16 = (compiler->gen >= 8);
   compiler->nir_options.has_iadd3 = dev_info->props.has_sad;
   compiler->nir_options.has_bfm = true;
   /* Lower 4x8 integer dot products in NIR until native dp4acc lowering lands
    * in from_nir.rs, guaranteeing 100% CTS compliance for integer_dot_product. */
   compiler->nir_options.has_udot_4x8 = false;
   compiler->nir_options.has_udot_4x8_sat = false;
   compiler->nir_options.has_sudot_4x8 = false;
   compiler->nir_options.has_sudot_4x8_sat = false;
   compiler->nir_options.has_sdot_4x8 = false;
   compiler->nir_options.has_sdot_4x8_sat = false;
   compiler->nir_options.max_workgroup_count[0] = 65535;
   compiler->nir_options.max_workgroup_count[1] = 65535;
   compiler->nir_options.max_workgroup_count[2] = 65535;
   compiler->nir_options.max_workgroup_invocations =
      dev_info->threadsize_base * dev_info->max_wg_waves *
      (dev_info->props.supports_double_threadsize ? 2 : 1);
   compiler->max_variable_workgroup_size =
      compiler->nir_options.max_workgroup_invocations;
   compiler->nir_options.cb_data = compiler;
}
