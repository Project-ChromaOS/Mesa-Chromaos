/*
 * Copyright © 2015 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include <math.h>

#include "nir/nir_builtin_builder.h"

#include "vtn_private.h"
#include "GLSL.std.450.h"

#ifndef M_PIf
#define M_PIf   ((float) M_PI)
#endif
#ifndef M_PI_2f
#define M_PI_2f ((float) M_PI_2)
#endif
#ifndef M_PI_4f
#define M_PI_4f ((float) M_PI_4)
#endif

static nir_def *build_det(nir_builder *b, nir_def **col, unsigned cols);

/* Computes the determinate of the submatrix given by taking src and
 * removing the specified row and column.
 */
static nir_def *
build_mat_subdet(struct nir_builder *b, struct nir_def **src,
                 unsigned size, unsigned row, unsigned col)
{
   assert(row < size && col < size);
   if (size == 2) {
      return nir_channel(b, src[1 - col], 1 - row);
   } else {
      /* Swizzle to get all but the specified row */
      unsigned swiz[NIR_MAX_VEC_COMPONENTS] = {0};
      for (unsigned j = 0; j < 3; j++)
         swiz[j] = j + (j >= row);

      /* Grab all but the specified column */
      nir_def *subcol[3];
      for (unsigned j = 0; j < size; j++) {
         if (j != col) {
            subcol[j - (j > col)] = nir_swizzle(b, src[j], swiz, size - 1);
         }
      }

      return build_det(b, subcol, size - 1);
   }
}

static nir_def *
build_det(nir_builder *b, nir_def **col, unsigned size)
{
   assert(size <= 4);
   nir_def *subdet[4];
   for (unsigned i = 0; i < size; i++)
      subdet[i] = build_mat_subdet(b, col, size, i, 0);

   nir_def *prod = nir_fmul(b, col[0], nir_vec(b, subdet, size));

   nir_def *result = NULL;
   for (unsigned i = 0; i < size; i += 2) {
      nir_def *term;
      if (i + 1 < size) {
         term = nir_fsub(b, nir_channel(b, prod, i),
                            nir_channel(b, prod, i + 1));
      } else {
         term = nir_channel(b, prod, i);
      }

      result = result ? nir_fadd(b, result, term) : term;
   }

   return result;
}

static nir_def *
build_mat_det(struct vtn_builder *b, struct vtn_ssa_value *src)
{
   unsigned size = glsl_get_vector_elements(src->type);

   nir_def *cols[4];
   for (unsigned i = 0; i < size; i++)
      cols[i] = src->elems[i]->def;

   return build_det(&b->nb, cols, size);
}

static struct vtn_ssa_value *
matrix_inverse(struct vtn_builder *b, struct vtn_ssa_value *src)
{
   nir_def *adj_col[4];
   unsigned size = glsl_get_vector_elements(src->type);

   nir_def *cols[4];
   for (unsigned i = 0; i < size; i++)
      cols[i] = src->elems[i]->def;

   /* Build up an adjugate matrix */
   for (unsigned c = 0; c < size; c++) {
      nir_def *elem[4];
      for (unsigned r = 0; r < size; r++) {
         elem[r] = build_mat_subdet(&b->nb, cols, size, c, r);

         if ((r + c) % 2)
            elem[r] = nir_fneg(&b->nb, elem[r]);
      }

      adj_col[c] = nir_vec(&b->nb, elem, size);
   }

   nir_def *det_inv = nir_frcp(&b->nb, build_det(&b->nb, cols, size));

   struct vtn_ssa_value *val = vtn_create_ssa_value(b, src->type);
   for (unsigned i = 0; i < size; i++)
      val->elems[i]->def = nir_fmul(&b->nb, adj_col[i], det_inv);

   return val;
}

static nir_op
vtn_nir_alu_op_for_spirv_glsl_opcode(struct vtn_builder *b,
                                     enum GLSLstd450 opcode,
                                     unsigned execution_mode,
                                     unsigned *extra_fp_math_ctrl)
{
   *extra_fp_math_ctrl = nir_fp_fast_math;
   switch (opcode) {
   case GLSLstd450NMin:
   case GLSLstd450NMax:
      *extra_fp_math_ctrl |= nir_fp_preserve_nan;
      FALLTHROUGH;
   case GLSLstd450FMax:
   case GLSLstd450FMin: {
      /* We don't have to preserve infinities according to the VK spec,
       * but games break without it. Both Unity and Unreal Engine
       * are affected.
       */
      *extra_fp_math_ctrl |= nir_fp_preserve_inf;
      if (b->options->workarounds.force_nan_preserve_min_max)
         *extra_fp_math_ctrl |= nir_fp_preserve_nan;
      switch (opcode) {
      case GLSLstd450FMin:
      case GLSLstd450NMin: return nir_op_fmin;
      case GLSLstd450FMax:
      case GLSLstd450NMax: return nir_op_fmax;
      default: UNREACHABLE("unhandled");
      }
   }
   case GLSLstd450Fma:
      if (b->options->workarounds.force_exact_glsl_fma)
         *extra_fp_math_ctrl |= nir_fp_exact;
      return nir_op_ffma_weak;
   case GLSLstd450Round:         return nir_op_fround_even;
   case GLSLstd450RoundEven:     return nir_op_fround_even;
   case GLSLstd450Trunc:         return nir_op_ftrunc;
   case GLSLstd450FAbs:          return nir_op_fabs;
   case GLSLstd450SAbs:          return nir_op_iabs;
   case GLSLstd450FSign:         return nir_op_fsign;
   case GLSLstd450SSign:         return nir_op_isign;
   case GLSLstd450Floor:         return nir_op_ffloor;
   case GLSLstd450Ceil:          return nir_op_fceil;
   case GLSLstd450Fract:         return nir_op_ffract;
   case GLSLstd450Sin:           return nir_op_fsin;
   case GLSLstd450Cos:           return nir_op_fcos;
   case GLSLstd450Pow:           return nir_op_fpow;
   case GLSLstd450Exp2:          return nir_op_fexp2;
   case GLSLstd450Log2:          return nir_op_flog2;
   case GLSLstd450Sqrt:          return nir_op_fsqrt;
   case GLSLstd450InverseSqrt:   return nir_op_frsq;
   case GLSLstd450UMin:          return nir_op_umin;
   case GLSLstd450SMin:          return nir_op_imin;
   case GLSLstd450UMax:          return nir_op_umax;
   case GLSLstd450SMax:          return nir_op_imax;
   case GLSLstd450FMix:          return nir_op_flrp;
   case GLSLstd450FindILsb:      return nir_op_find_lsb;
   case GLSLstd450FindSMsb:      return nir_op_ifind_msb;
   case GLSLstd450FindUMsb:      return nir_op_ufind_msb;

   default:
      vtn_fail("No NIR equivalent");
   }
}

#define NIR_IMM_FP(n, v) (nir_imm_floatN_t(n, v, src[0]->bit_size))

static nir_def *
long_dot(struct nir_builder *nb, struct vtn_ssa_value *a, struct vtn_ssa_value *b_val)
{
   unsigned elems = glsl_get_length(a->type);
   nir_def *acc = nir_fmul(nb, a->elems[0]->def, b_val->elems[0]->def);
   for (unsigned i = 1; i < elems; i++)
      acc = nir_fadd(nb, acc, nir_fmul(nb, a->elems[i]->def, b_val->elems[i]->def));
   return acc;
}

static nir_def *
handle_glsl450_alu_def(struct vtn_builder *b, enum GLSLstd450 entrypoint,
                       nir_def **src)
{
   struct nir_builder *nb = &b->nb;

   switch (entrypoint) {
   case GLSLstd450Radians:
      return nir_radians(nb, src[0]);
   case GLSLstd450Degrees:
      return nir_degrees(nb, src[0]);
   case GLSLstd450Tan:
      return nir_ftan(nb, src[0]);

   case GLSLstd450Step: {
      const unsigned save_math_ctrl = nb->fp_math_ctrl;
      nb->fp_math_ctrl |= nir_fp_preserve_nan | nir_fp_preserve_inf;

      nir_def *cmp = nir_slt(nb, src[1], src[0]);

      nb->fp_math_ctrl = save_math_ctrl;
      return nir_fsub_imm(nb, 1.0f, cmp);
   }

   case GLSLstd450Length:
      return nir_fast_length(nb, src[0]);
   case GLSLstd450Distance:
      return nir_fast_distance(nb, src[0], src[1]);
   case GLSLstd450Normalize:
      return nir_fast_normalize(nb, src[0]);

   case GLSLstd450Exp:
      return nir_fexp(nb, src[0]);

   case GLSLstd450Log:
      return nir_flog(nb, src[0]);

   case GLSLstd450FClamp: {
      const unsigned save_math_ctrl = nb->fp_math_ctrl;
      b->nb.fp_math_ctrl = nir_fp_preserve_inf;
      if (b->options->workarounds.force_nan_preserve_min_max)
         b->nb.fp_math_ctrl |= nir_fp_preserve_nan;

      nir_def *res = nir_fclamp(nb, src[0], src[1], src[2]);

      nb->fp_math_ctrl = save_math_ctrl;
      return res;
   }
   case GLSLstd450NClamp: {
      const unsigned save_math_ctrl = nb->fp_math_ctrl;
      nb->fp_math_ctrl |= nir_fp_preserve_nan | nir_fp_preserve_inf;

      nir_def *res = nir_fclamp(nb, src[0], src[1], src[2]);

      nb->fp_math_ctrl = save_math_ctrl;
      return res;
   }
   case GLSLstd450UClamp:
      return nir_uclamp(nb, src[0], src[1], src[2]);
   case GLSLstd450SClamp:
      return nir_iclamp(nb, src[0], src[1], src[2]);

   case GLSLstd450Cross:
      return nir_cross3(nb, src[0], src[1]);

   case GLSLstd450SmoothStep:
      return nir_smoothstep(nb, src[0], src[1], src[2]);

   case GLSLstd450FaceForward:
      return nir_bcsel(nb, nir_flt(nb, nir_fdot(nb, src[2], src[1]),
                                   NIR_IMM_FP(nb, 0.0)),
                       src[0], nir_fneg(nb, src[0]));

   case GLSLstd450Reflect:
      return nir_a_minus_bc(nb, src[0],
                            src[1],
                            nir_fmul(nb, nir_fdot(nb, src[0], src[1]),
                                         NIR_IMM_FP(nb, 2.0)));

   case GLSLstd450Refract: {
      nir_def *I = src[0];
      nir_def *N = src[1];
      nir_def *eta = src[2];
      nir_def *n_dot_i = nir_fdot(nb, N, I);
      nir_def *one = NIR_IMM_FP(nb, 1.0);
      nir_def *zero = NIR_IMM_FP(nb, 0.0);
      if (I->bit_size != eta->bit_size) {
         eta = nir_type_convert(nb, eta, nir_type_float,
                                nir_type_float | I->bit_size,
                                nir_rounding_mode_undef);
      }
      nir_def *k =
         nir_a_minus_bc(nb, one, eta,
                            nir_fmul(nb, eta, nir_a_minus_bc(nb, one, n_dot_i, n_dot_i)));
      nir_def *result =
         nir_a_minus_bc(nb, nir_fmul(nb, eta, I),
                            nir_ffma_weak(nb, eta, n_dot_i, nir_fsqrt(nb, k)),
                            N);
      return nir_bcsel(nb, nir_flt(nb, k, zero), zero, result);
   }

   case GLSLstd450Sinh:
      return nir_fmul_imm(nb, nir_fsub(nb, nir_fexp(nb, src[0]),
                                       nir_fexp(nb, nir_fneg(nb, src[0]))),
                          0.5f);

   case GLSLstd450Cosh:
      return nir_fmul_imm(nb, nir_fadd(nb, nir_fexp(nb, src[0]),
                                       nir_fexp(nb, nir_fneg(nb, src[0]))),
                          0.5f);

   case GLSLstd450Tanh:
      return b->shader->options->has_tanh ?
         nir_ftanh(&b->nb, src[0]) :
         nir_tanh_emulated(nb, src[0]);

   case GLSLstd450Asinh:
      return nir_fmul(nb, nir_fsign(nb, src[0]),
         nir_flog(nb, nir_fadd(nb, nir_fabs(nb, src[0]),
                      nir_fsqrt(nb, nir_ffma_weak_imm2(nb, src[0], src[0], 1.0f)))));
   case GLSLstd450Acosh:
      return nir_flog(nb, nir_fadd(nb, src[0],
         nir_fsqrt(nb, nir_ffma_weak_imm2(nb, src[0], src[0], -1.0f))));
   case GLSLstd450Atanh:
      return nir_fmul_imm(nb, nir_flog(nb, nir_fdiv(nb, nir_fadd_imm(nb, src[0], 1.0),
                                       nir_fsub_imm(nb, 1.0, src[0]))),
                          0.5f);

   case GLSLstd450Asin:
      return nir_asin(nb, src[0]);

   case GLSLstd450Acos:
      return nir_acos(nb, src[0]);

   case GLSLstd450Atan:
      return nir_atan(nb, src[0]);

   case GLSLstd450Atan2:
      return nir_atan2(nb, src[0], src[1]);

   case GLSLstd450Ldexp: {
      nir_def *exp = src[1];

      if (exp->bit_size == 64) {
         exp = nir_iclamp(nb, exp, nir_imm_intN_t(nb, INT32_MIN, 64),
                                   nir_imm_intN_t(nb, INT32_MAX, 64));
      }

      return nir_ldexp(nb, src[0], nir_i2i32(nb, exp));
   }

   default: {
      unsigned execution_mode =
         b->shader->info.float_controls_execution_mode;
      unsigned extra_fp_math_ctrl;
      nir_op op = vtn_nir_alu_op_for_spirv_glsl_opcode(b, entrypoint, execution_mode, &extra_fp_math_ctrl);
      b->nb.fp_math_ctrl |= extra_fp_math_ctrl;
      return nir_build_alu(&b->nb, op, src[0], src[1], src[2], NULL);
   }
   }
}

static void
handle_glsl450_alu(struct vtn_builder *b, enum GLSLstd450 entrypoint,
                   const uint32_t *w, unsigned count)
{
   struct nir_builder *nb = &b->nb;
   const struct glsl_type *dest_type = vtn_get_type(b, w[1])->type;

   const bool mediump_16bit =
      vtn_value_needs_mediump_16bit(b, vtn_untyped_value(b, w[2]));

   unsigned num_inputs = count - 5;
   struct vtn_ssa_value *vtn_src[3] = {0};
   vtn_collect_ssa_sources(b, &w[5], vtn_src, num_inputs);
   if (mediump_16bit)
      vtn_downconvert_ssa_sources(b, vtn_src, num_inputs);

   struct vtn_ssa_value *dest = vtn_create_ssa_value(b, dest_type);
   bool long_vec = glsl_type_is_array(dest_type);
   for (unsigned i = 0; i < num_inputs; i++)
      long_vec |= glsl_type_is_array(vtn_src[i]->type);

   if (long_vec) {
      if (entrypoint == GLSLstd450Length) {
         dest->def = nir_fsqrt(nb, long_dot(nb, vtn_src[0], vtn_src[0]));
      } else if (entrypoint == GLSLstd450Distance) {
         unsigned elems = glsl_get_length(vtn_src[0]->type);
         nir_def *acc = nir_imm_floatN_t(nb, 0.0, vtn_src[0]->elems[0]->def->bit_size);
         for (unsigned i = 0; i < elems; i++) {
            nir_def *d = nir_fsub(nb, vtn_src[0]->elems[i]->def,
                                  vtn_src[1]->elems[i]->def);
            acc = nir_fadd(nb, acc, nir_fmul(nb, d, d));
         }
         dest->def = nir_fsqrt(nb, acc);
      } else if (entrypoint == GLSLstd450Normalize) {
         unsigned elems = glsl_get_length(dest_type);
         nir_def *scale = nir_frsq(nb, long_dot(nb, vtn_src[0], vtn_src[0]));
         for (unsigned i = 0; i < elems; i++)
            dest->elems[i]->def = nir_fmul(nb, vtn_src[0]->elems[i]->def, scale);
      } else if (entrypoint == GLSLstd450FaceForward) {
         unsigned elems = glsl_get_length(dest_type);
         nir_def *dot = long_dot(nb, vtn_src[2], vtn_src[1]);
         nir_def *cond = nir_flt(nb, dot, nir_imm_floatN_t(nb, 0.0, dot->bit_size));
         for (unsigned i = 0; i < elems; i++) {
            nir_def *elem = vtn_src[0]->elems[i]->def;
            dest->elems[i]->def = nir_bcsel(nb, cond, elem, nir_fneg(nb, elem));
         }
      } else if (entrypoint == GLSLstd450Reflect) {
         unsigned elems = glsl_get_length(dest_type);
         nir_def *dot2 = nir_fmul_imm(nb, long_dot(nb, vtn_src[0], vtn_src[1]), 2.0);
         for (unsigned i = 0; i < elems; i++) {
            dest->elems[i]->def = nir_a_minus_bc(nb, vtn_src[0]->elems[i]->def,
                                                 vtn_src[1]->elems[i]->def, dot2);
         }
      } else if (entrypoint == GLSLstd450Refract) {
         unsigned elems = glsl_get_length(dest_type);
         nir_def *eta = vtn_src[2]->def;
         nir_def *n_dot_i = long_dot(nb, vtn_src[1], vtn_src[0]);
         if (n_dot_i->bit_size != eta->bit_size) {
            eta = nir_type_convert(nb, eta, nir_type_float,
                                   nir_type_float | n_dot_i->bit_size,
                                   nir_rounding_mode_undef);
         }
         nir_def *one = nir_imm_floatN_t(nb, 1.0, n_dot_i->bit_size);
         nir_def *zero = nir_imm_floatN_t(nb, 0.0, n_dot_i->bit_size);
         nir_def *k = nir_a_minus_bc(nb, one, eta,
            nir_fmul(nb, eta, nir_a_minus_bc(nb, one, n_dot_i, n_dot_i)));
         nir_def *n_scale = nir_ffma_weak(nb, eta, n_dot_i, nir_fsqrt(nb, k));
         nir_def *neg_k = nir_flt(nb, k, zero);
         for (unsigned i = 0; i < elems; i++) {
            nir_def *r = nir_a_minus_bc(nb, nir_fmul(nb, eta, vtn_src[0]->elems[i]->def),
                                        n_scale, vtn_src[1]->elems[i]->def);
            dest->elems[i]->def = nir_bcsel(nb, neg_k, zero, r);
         }
      } else {
         unsigned elems = glsl_get_length(dest_type);
         for (unsigned i = 0; i < elems; i++) {
            nir_def *elem_src[3] = { NULL, };
            for (unsigned k = 0; k < num_inputs; k++) {
               elem_src[k] = glsl_type_is_array(vtn_src[k]->type)
                  ? vtn_src[k]->elems[i]->def
                  : vtn_src[k]->def;
            }
            dest->elems[i]->def = handle_glsl450_alu_def(b, entrypoint, elem_src);
         }
      }
   } else {
      nir_def *src[3] = { NULL, };
      for (unsigned i = 0; i < num_inputs; i++)
         src[i] = vtn_src[i]->def;
      dest->def = handle_glsl450_alu_def(b, entrypoint, src);
   }

   if (mediump_16bit)
      dest = vtn_mediump_upconvert_value(b, dest);

   vtn_push_ssa_value(b, w[2], dest);
}

static void
handle_glsl450_interpolation(struct vtn_builder *b, enum GLSLstd450 opcode,
                             const uint32_t *w, unsigned count)
{
   nir_intrinsic_op op;
   switch (opcode) {
   case GLSLstd450InterpolateAtCentroid:
      op = nir_intrinsic_interp_deref_at_centroid;
      break;
   case GLSLstd450InterpolateAtSample:
      op = nir_intrinsic_interp_deref_at_sample;
      break;
   case GLSLstd450InterpolateAtOffset:
      op = nir_intrinsic_interp_deref_at_offset;
      break;
   default:
      vtn_fail("Invalid opcode");
   }

   nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->nb.shader, op);

   struct vtn_pointer *ptr =
      vtn_value(b, w[5], vtn_value_type_pointer)->pointer;
   nir_deref_instr *deref = vtn_pointer_to_deref(b, ptr);

   /* If the value we are interpolating has an index into a vector then
    * interpolate the vector and index the result of that instead. This is
    * necessary because the index will get generated as a series of nir_bcsel
    * instructions so it would no longer be an input variable.
    */
   const bool vec_array_deref = deref->deref_type == nir_deref_type_array &&
      glsl_type_is_vector(nir_deref_instr_parent(deref)->type);

   nir_deref_instr *vec_deref = NULL;
   if (vec_array_deref) {
      vec_deref = deref;
      deref = nir_deref_instr_parent(deref);
   }
   intrin->src[0] = nir_src_for_ssa(&deref->def);

   switch (opcode) {
   case GLSLstd450InterpolateAtCentroid:
      break;
   case GLSLstd450InterpolateAtSample:
   case GLSLstd450InterpolateAtOffset:
      intrin->src[1] = nir_src_for_ssa(vtn_get_nir_ssa(b, w[6]));
      break;
   default:
      vtn_fail("Invalid opcode");
   }

   intrin->num_components = glsl_get_vector_elements(deref->type);
   nir_def_init(&intrin->instr, &intrin->def,
                glsl_get_vector_elements(deref->type),
                glsl_get_bit_size(deref->type));

   nir_builder_instr_insert(&b->nb, &intrin->instr);

   nir_def *def = &intrin->def;
   if (vec_array_deref)
      def = nir_vector_extract(&b->nb, def, vec_deref->arr.index.ssa);

   vtn_push_nir_ssa(b, w[2], def);
}

static void
handle_glsl450_modf_frexp(struct vtn_builder *b, enum GLSLstd450 opcode,
                          const uint32_t *w, unsigned count)
{
   struct nir_builder *nb = &b->nb;
   const struct glsl_type *dest_type = vtn_get_type(b, w[1])->type;

   /* TODO: Mediump currently not used, not sure how to detect the ->elems[i]
    * destinations on these in vtn_upconvert_value().
    */

   struct vtn_ssa_value *vtn_src = {0};
   vtn_collect_ssa_sources(b, &w[5], &vtn_src, 1);

   nir_def *src = vtn_src->def;

   struct vtn_ssa_value *dest = vtn_create_ssa_value(b, dest_type);

   switch (opcode) {
   case GLSLstd450Modf: {
      nir_def *inf = nir_imm_floatN_t(&b->nb, INFINITY, src->bit_size);
      nir_def *sign_bit =
         nir_imm_intN_t(&b->nb, (uint64_t)1 << (src->bit_size - 1),
                        src->bit_size);
      nir_def *signed_zero = nir_iand(nb, src, sign_bit);
      nir_def *abs = nir_fabs(nb, src);

      /* NaN input should produce a NaN results, and ±Inf input should provide
       * ±0 result.  The fmul(sign(x), ffract(x)) calculation will already
       * produce the expected NaN.  To get ±0, directly compare for equality
       * with Inf instead of using fisfinite (which is false for NaN).
       */
      dest->def = nir_bcsel(nb,
                            nir_ieq(nb, abs, inf),
                            signed_zero,
                            nir_ior(nb, signed_zero, nir_ffract(nb, abs)));

      struct vtn_pointer *i_ptr = vtn_value(b, w[6], vtn_value_type_pointer)->pointer;
      struct vtn_ssa_value *whole = vtn_create_ssa_value(b, i_ptr->type->pointed->type);
      whole->def = nir_ior(nb, signed_zero, nir_ffloor(nb, abs));
      vtn_variable_store(b, whole, i_ptr, 0);
      break;
   }

   case GLSLstd450ModfStruct: {
      nir_def *inf = nir_imm_floatN_t(&b->nb, INFINITY, src->bit_size);
      nir_def *sign_bit =
         nir_imm_intN_t(&b->nb, (uint64_t)1 << (src->bit_size - 1),
                        src->bit_size);
      nir_def *signed_zero = nir_iand(nb, src, sign_bit);
      nir_def *abs = nir_fabs(nb, src);
      vtn_assert(glsl_type_is_struct_or_ifc(dest_type));

      /* See GLSLstd450Modf for explanation of the Inf and NaN handling. */
      dest->elems[0]->def = nir_bcsel(nb,
                                      nir_ieq(nb, abs, inf),
                                      signed_zero,
                                      nir_ior(nb, signed_zero, nir_ffract(nb, abs)));
      dest->elems[1]->def = nir_ior(nb, signed_zero, nir_ffloor(nb, abs));
      break;
   }

   case GLSLstd450Frexp: {
      dest->def = nir_frexp_sig(nb, src);

      struct vtn_pointer *i_ptr = vtn_value(b, w[6], vtn_value_type_pointer)->pointer;
      struct vtn_ssa_value *exp = vtn_create_ssa_value(b, i_ptr->type->pointed->type);
      exp->def = nir_i2iN(nb, nir_frexp_exp(nb, src),
                          glsl_get_bit_size(exp->type));
      vtn_variable_store(b, exp, i_ptr, 0);
      break;
   }

   case GLSLstd450FrexpStruct: {
      vtn_assert(glsl_type_is_struct_or_ifc(dest_type));
      dest->elems[0]->def = nir_frexp_sig(nb, src);
      dest->elems[1]->def = nir_i2iN(nb, nir_frexp_exp(nb, src),
                                     glsl_get_bit_size(dest->elems[1]->type));
      break;
   }

   default:
      UNREACHABLE("not modf or frexp");
   }

   vtn_push_ssa_value(b, w[2], dest);
}

static void
handle_glsl450_packing_ops(struct vtn_builder *b, enum GLSLstd450 opcode,
                           const uint32_t *w, unsigned count)
{
   const struct glsl_type *dest_type = vtn_get_type(b, w[1])->type;

   /* Asking for relaxed precision snorm 4x8 pack results (for example)
    * doesn't even make sense.  The NIR opcodes have a fixed output size, so
    * no trying to reduce precision.
    */

   struct vtn_ssa_value *vtn_src = {0};
   vtn_collect_ssa_sources(b, &w[5], &vtn_src, 1);

   nir_op op;
   switch (opcode) {
   case GLSLstd450PackSnorm4x8:     op = nir_op_pack_snorm_4x8;    break;
   case GLSLstd450PackUnorm4x8:     op = nir_op_pack_unorm_4x8;    break;
   case GLSLstd450PackSnorm2x16:    op = nir_op_pack_snorm_2x16;   break;
   case GLSLstd450PackUnorm2x16:    op = nir_op_pack_unorm_2x16;   break;
   case GLSLstd450PackHalf2x16:     op = nir_op_pack_half_2x16;    break;
   case GLSLstd450PackDouble2x32:   op = nir_op_pack_64_2x32;      break;
   case GLSLstd450UnpackSnorm4x8:   op = nir_op_unpack_snorm_4x8;  break;
   case GLSLstd450UnpackUnorm4x8:   op = nir_op_unpack_unorm_4x8;  break;
   case GLSLstd450UnpackSnorm2x16:  op = nir_op_unpack_snorm_2x16; break;
   case GLSLstd450UnpackUnorm2x16:  op = nir_op_unpack_unorm_2x16; break;
   case GLSLstd450UnpackHalf2x16:   op = nir_op_unpack_half_2x16;  break;
   case GLSLstd450UnpackDouble2x32: op = nir_op_unpack_64_2x32;    break;
   default:
      UNREACHABLE("invalid opcode for packing op");
   }

   struct vtn_ssa_value *dest = vtn_create_ssa_value(b, dest_type);
   dest->def = nir_build_alu1(&b->nb, op, vtn_src->def);

   vtn_push_ssa_value(b, w[2], dest);
}

bool
vtn_handle_glsl450_instruction(struct vtn_builder *b, SpvOp ext_opcode,
                               const uint32_t *w, unsigned count)
{
   vtn_handle_fp_fast_math(b, vtn_untyped_value(b, w[2]), vtn_untyped_value(b, w[5]));
   switch ((enum GLSLstd450)ext_opcode) {
   case GLSLstd450Determinant: {
      vtn_push_nir_ssa(b, w[2], build_mat_det(b, vtn_ssa_value(b, w[5])));
      break;
   }

   case GLSLstd450MatrixInverse: {
      vtn_push_ssa_value(b, w[2], matrix_inverse(b, vtn_ssa_value(b, w[5])));
      break;
   }

   case GLSLstd450InterpolateAtCentroid:
   case GLSLstd450InterpolateAtSample:
   case GLSLstd450InterpolateAtOffset:
      handle_glsl450_interpolation(b, (enum GLSLstd450)ext_opcode, w, count);
      break;

   case GLSLstd450Modf:
   case GLSLstd450Frexp:
   case GLSLstd450ModfStruct:
   case GLSLstd450FrexpStruct:
      handle_glsl450_modf_frexp(b, (enum GLSLstd450)ext_opcode, w, count);
      break;

   case GLSLstd450PackSnorm4x8:
   case GLSLstd450PackUnorm4x8:
   case GLSLstd450PackSnorm2x16:
   case GLSLstd450PackUnorm2x16:
   case GLSLstd450PackHalf2x16:
   case GLSLstd450PackDouble2x32:
   case GLSLstd450UnpackSnorm4x8:
   case GLSLstd450UnpackUnorm4x8:
   case GLSLstd450UnpackSnorm2x16:
   case GLSLstd450UnpackUnorm2x16:
   case GLSLstd450UnpackHalf2x16:
   case GLSLstd450UnpackDouble2x32:
      handle_glsl450_packing_ops(b, (enum GLSLstd450)ext_opcode, w, count);
      break;

   default:
      handle_glsl450_alu(b, (enum GLSLstd450)ext_opcode, w, count);
      break;
   }

   b->nb.fp_math_ctrl = nir_fp_fast_math;
   return true;
}
