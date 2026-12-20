/*
 * Copyright © 2026 ChromaOS Contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "util/hash_table.h"

#include "tu_shader.h"

/* Adreno a830 executes compute shaders with a fixed 64-lane subgroup
 * (tu_subgroup_size == 64, no double threadsize). Splitting all cooperative
 * matrices into 8x8 tiles gives every lane exactly one scalar element at
 * coordinate (row = lane >> 3, col = lane & 7). All matrix uses (A, B, and
 * Accumulator) share this identical layout.
 */
#define TU_CMAT_TILE_DIM 8

struct tu_lower_cmat_ctx {
   struct hash_table *type_mapping;
   unsigned subgroup_size;
   bool has_bffmad_mixed_ir3;
};

static inline enum glsl_base_type
cmat_elem_type(struct glsl_cmat_description desc)
{
   return (enum glsl_base_type)desc.element_type;
}

static inline bool
elem_is_signed_int(enum glsl_base_type type)
{
   return type == GLSL_TYPE_INT || type == GLSL_TYPE_INT8 ||
          type == GLSL_TYPE_INT16 || type == GLSL_TYPE_INT64;
}

static unsigned
get_cmat_length(struct glsl_cmat_description desc,
                const struct tu_lower_cmat_ctx *ctx)
{
   unsigned length = (desc.rows * desc.cols) / ctx->subgroup_size;
   assert(length >= 1);
   return length;
}

static const struct glsl_type *
remap_matrix_type(struct tu_lower_cmat_ctx *ctx, const struct glsl_type *orig)
{
   struct hash_entry *entry = _mesa_hash_table_search(ctx->type_mapping, orig);
   if (entry)
      return (const struct glsl_type *)entry->data;

   const struct glsl_type *new_type = orig;
   const struct glsl_type *leaf = glsl_without_array(orig);

   if (glsl_type_is_cmat(leaf)) {
      struct glsl_cmat_description desc = *glsl_get_cmat_description(leaf);
      new_type = glsl_type_wrap_in_arrays(
         glsl_vector_type(cmat_elem_type(desc), get_cmat_length(desc, ctx)),
         orig);
   }

   _mesa_hash_table_insert(ctx->type_mapping, orig, (void *)new_type);
   return new_type;
}

static bool
remap_type_in_place(struct tu_lower_cmat_ctx *ctx, const struct glsl_type **type)
{
   const struct glsl_type *new_type = remap_matrix_type(ctx, *type);
   if (new_type == *type)
      return false;

   *type = new_type;
   return true;
}

static struct glsl_cmat_description
cmat_src_desc(nir_src src)
{
   return *glsl_get_cmat_description(nir_src_as_deref(src)->type);
}

static nir_def *
load_cmat_src(nir_builder *b, nir_src src, const struct tu_lower_cmat_ctx *ctx)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(deref->type);

   return nir_build_load_deref(b, get_cmat_length(desc, ctx),
                               glsl_base_type_bit_size(cmat_elem_type(desc)),
                               &deref->def, (enum gl_access_qualifier)0);
}

static void
store_cmat_src(nir_builder *b, nir_src dst, nir_def *val)
{
   nir_store_deref(b, nir_src_as_deref(dst), val,
                   nir_component_mask(val->num_components));
}

/* Permute an 8x8 subgroup-resident tile across 8 lanes along one axis using a
 * 3-step uniform XOR butterfly tree followed by a 3-stage branchless mux.
 * Every shuffle mask is a compile-time constant so ir3 lowers it directly to
 * uniform hardware shfl.xor without divergent fallback loops.
 */
static void
gather_8x8_axis(nir_builder *b, nir_def *v, nir_def *axis_idx, unsigned shift,
                nir_def *out[TU_CMAT_TILE_DIM])
{
   nir_def *x[8];
   x[0] = v;
   x[4] = nir_shuffle_xor(b, x[0], nir_imm_int(b, 4u << shift));
   x[2] = nir_shuffle_xor(b, x[0], nir_imm_int(b, 2u << shift));
   x[6] = nir_shuffle_xor(b, x[4], nir_imm_int(b, 2u << shift));
   x[1] = nir_shuffle_xor(b, x[0], nir_imm_int(b, 1u << shift));
   x[3] = nir_shuffle_xor(b, x[2], nir_imm_int(b, 1u << shift));
   x[5] = nir_shuffle_xor(b, x[4], nir_imm_int(b, 1u << shift));
   x[7] = nir_shuffle_xor(b, x[6], nir_imm_int(b, 1u << shift));

   for (unsigned bit = 0; bit < 3; bit++) {
      nir_def *cond = nir_i2b(b, nir_iand_imm(b, axis_idx, 1u << bit));
      nir_def *next[8];
      for (unsigned m = 0; m < 8; m++)
         next[m] = nir_bcsel(b, cond, x[m ^ (1u << bit)], x[m]);
      memcpy(x, next, sizeof(x));
   }

   for (unsigned k = 0; k < TU_CMAT_TILE_DIM; k++)
      out[k] = x[k];
}

static nir_def *
transpose_8x8(nir_builder *b, nir_def *val, enum glsl_base_type elem_type,
              bool is_signed)
{
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *diff = nir_ixor(b, nir_ushr_imm(b, lane, 3), lane);
   const bool is_8bit = glsl_base_type_bit_size(elem_type) == 8;
   nir_def *v = is_8bit ? (is_signed ? nir_i2i32(b, val) : nir_u2u32(b, val)) : val;
   const unsigned masks[3] = { 0x09, 0x12, 0x24 };

   for (unsigned bit = 0; bit < 3; bit++) {
      nir_def *swapped = nir_shuffle_xor(b, v, nir_imm_int(b, masks[bit]));
      nir_def *cond = nir_i2b(b, nir_iand_imm(b, diff, 1u << bit));
      v = nir_bcsel(b, cond, swapped, v);
   }

   return is_8bit ? nir_u2u8(b, v) : v;
}

static nir_def *
convert_base_type(nir_builder *b, nir_def *src, enum glsl_base_type src_type,
                  enum glsl_base_type dst_type)
{
   if (dst_type == src_type)
      return src;

   if (src_type == GLSL_TYPE_BFLOAT16) {
      src = nir_bf2f(b, src);
      return convert_base_type(b, src, GLSL_TYPE_FLOAT, dst_type);
   }
   if (dst_type == GLSL_TYPE_BFLOAT16) {
      src = convert_base_type(b, src, src_type, GLSL_TYPE_FLOAT);
      return nir_f2bf(b, src);
   }

   nir_op op = nir_type_conversion_op(
      nir_get_nir_type_for_glsl_base_type(src_type),
      nir_get_nir_type_for_glsl_base_type(dst_type),
      nir_rounding_mode_undef);
   return nir_build_alu1(b, op, src);
}

static bool
lower_cmat_load_store(nir_builder *b, nir_intrinsic_instr *intr,
                      const struct tu_lower_cmat_ctx *ctx)
{
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   const struct glsl_cmat_description desc = cmat_src_desc(intr->src[!is_load]);
   const enum glsl_base_type elem_type = cmat_elem_type(desc);
   const bool row_major =
      nir_intrinsic_matrix_layout(intr) == GLSL_MATRIX_LAYOUT_ROW_MAJOR;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   assert(desc.rows == TU_CMAT_TILE_DIM && desc.cols == TU_CMAT_TILE_DIM);

   nir_deref_instr *deref = nir_src_as_deref(intr->src[is_load]);
   const unsigned elem_size_B = glsl_base_type_bit_size(elem_type) / 8;
   const unsigned ptr_stride = glsl_get_bit_size(deref->type) / 8 *
                               glsl_get_vector_elements(deref->type);
   deref = nir_build_deref_cast(b, &deref->def, deref->modes, deref->type,
                                ptr_stride);
   const unsigned idx_bits = deref->def.bit_size;

   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *row = nir_ushr_imm(b, lane, 3);
   nir_def *col = nir_iand_imm(b, lane, 7);

   nir_def *outer = row_major ? row : col;
   nir_def *inner = row_major ? col : row;
   nir_def *stride = nir_u2uN(b, intr->src[2].ssa, idx_bits);
   nir_def *outer_off = nir_imul(b, nir_u2uN(b, outer, idx_bits), stride);
   nir_def *inner_off = nir_u2uN(b, inner, idx_bits);

   nir_deref_instr *e = nir_build_deref_ptr_as_array(b, deref, outer_off);
   e = nir_build_deref_cast(b, &e->def, deref->modes,
                            glsl_scalar_type(elem_type), elem_size_B);
   e = nir_build_deref_ptr_as_array(b, e, inner_off);

   if (is_load) {
      store_cmat_src(b, intr->src[0], nir_load_deref_with_access(b, e, access));
   } else {
      nir_store_deref_with_access(
         b, e, load_cmat_src(b, intr->src[!is_load], ctx), ~0, access);
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_muladd(nir_builder *b, nir_intrinsic_instr *intr,
                  const struct tu_lower_cmat_ctx *ctx)
{
   struct glsl_cmat_description a_desc = cmat_src_desc(intr->src[1]);
   struct glsl_cmat_description acc_desc = cmat_src_desc(intr->src[3]);
   const enum glsl_base_type a_elem = cmat_elem_type(a_desc);
   const enum glsl_base_type acc_elem = cmat_elem_type(acc_desc);
   assert(a_desc.rows == TU_CMAT_TILE_DIM && a_desc.cols == TU_CMAT_TILE_DIM);

   nir_def *a = load_cmat_src(b, intr->src[1], ctx);
   nir_def *b_mat = load_cmat_src(b, intr->src[2], ctx);
   nir_def *acc = load_cmat_src(b, intr->src[3], ctx);

   const unsigned signed_mask = nir_intrinsic_cmat_signed_mask(intr);
   const bool saturate = nir_intrinsic_saturate(intr);
   const bool is_8bit = glsl_base_type_bit_size(a_elem) == 8;

   if (is_8bit) {
      const bool a_signed = signed_mask & NIR_CMAT_A_SIGNED;
      const bool b_signed = signed_mask & NIR_CMAT_B_SIGNED;
      a = a_signed ? nir_i2i32(b, a) : nir_u2u32(b, a);
      b_mat = b_signed ? nir_i2i32(b, b_mat) : nir_u2u32(b, b_mat);
   }

   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *row = nir_ushr_imm(b, lane, 3);
   nir_def *col = nir_iand_imm(b, lane, 7);

   nir_def *a_k[TU_CMAT_TILE_DIM];
   nir_def *b_k[TU_CMAT_TILE_DIM];
   gather_8x8_axis(b, a, col, 0, a_k);
   gather_8x8_axis(b, b_mat, row, 3, b_k);

   if (a_elem == GLSL_TYPE_BFLOAT16) {
      nir_def *acc32 =
         acc_elem == GLSL_TYPE_BFLOAT16 ? nir_bf2f(b, acc) : acc;
      for (unsigned k = 0; k < TU_CMAT_TILE_DIM; k++) {
         if (ctx->has_bffmad_mixed_ir3) {
            acc32 = nir_bffmad_mixed_ir3(b, a_k[k], b_k[k], acc32);
         } else {
            acc32 = nir_fadd(b, acc32, nir_fmul(b, nir_bf2f(b, a_k[k]), nir_bf2f(b, b_k[k])));
         }
      }
      acc = acc_elem == GLSL_TYPE_BFLOAT16 ? nir_f2bf(b, acc32) : acc32;
   } else if (glsl_base_type_is_float(a_elem)) {
      const bool widen_fp32 =
         a_elem == GLSL_TYPE_FLOAT16 && acc_elem == GLSL_TYPE_FLOAT;
      for (unsigned k = 0; k < TU_CMAT_TILE_DIM; k++) {
         nir_def *ak = widen_fp32 ? nir_f2f32(b, a_k[k]) : a_k[k];
         nir_def *bk = widen_fp32 ? nir_f2f32(b, b_k[k]) : b_k[k];
         acc = nir_fadd(b, acc, nir_fmul(b, ak, bk));
      }
   } else {
      const bool c_signed = signed_mask & NIR_CMAT_RESULT_SIGNED;
      for (unsigned k = 0; k < TU_CMAT_TILE_DIM; k++) {
         nir_def *prod = nir_imul(b, a_k[k], b_k[k]);
         if (saturate) {
            acc = c_signed ? nir_iadd_sat(b, acc, prod)
                           : nir_uadd_sat(b, acc, prod);
         } else {
            acc = nir_iadd(b, acc, prod);
         }
      }
   }

   store_cmat_src(b, intr->src[0], acc);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_instr(nir_builder *b, nir_instr *instr, struct tu_lower_cmat_ctx *ctx)
{
   /* Process instructions in reverse so cmat intrinsics read original deref
    * matrix descriptions before the deref instructions themselves are remapped.
    */
   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      return remap_type_in_place(ctx, &deref->type);
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_construct: {
      nir_def *r = nir_replicate(
         b, intr->src[1].ssa,
         get_cmat_length(cmat_src_desc(intr->src[0]), ctx));
      store_cmat_src(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_length: {
      const unsigned length = get_cmat_length(nir_intrinsic_cmat_desc(intr), ctx);
      nir_def_replace(&intr->def, nir_imm_int(b, length));
      return true;
   }

   case nir_intrinsic_cmat_extract: {
      nir_def *mat = load_cmat_src(b, intr->src[0], ctx);
      nir_def *elem =
         mat->num_components == 1 ? mat : nir_vector_extract(b, mat, intr->src[1].ssa);
      nir_def_replace(&intr->def, elem);
      return true;
   }

   case nir_intrinsic_cmat_insert: {
      nir_def *mat = load_cmat_src(b, intr->src[2], ctx);
      nir_def *r = mat->num_components == 1
                      ? intr->src[1].ssa
                      : nir_vector_insert(b, mat, intr->src[1].ssa, intr->src[3].ssa);
      store_cmat_src(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_copy: {
      nir_build_copy_deref(b, intr->src[0].ssa, intr->src[1].ssa);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_load:
   case nir_intrinsic_cmat_store:
      return lower_cmat_load_store(b, intr, ctx);

   case nir_intrinsic_cmat_muladd:
      return lower_cmat_muladd(b, intr, ctx);

   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_binary_op:
   case nir_intrinsic_cmat_scalar_op: {
      struct glsl_cmat_description dst_desc = cmat_src_desc(intr->src[0]);
      nir_def *a = load_cmat_src(b, intr->src[1], ctx);
      nir_op op = nir_intrinsic_alu_op(intr);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);

      nir_def *r;
      if (cmat_elem_type(dst_desc) == GLSL_TYPE_BFLOAT16) {
         if (intr->intrinsic == nir_intrinsic_cmat_unary_op) {
            if (op == nir_op_fneg) {
               r = nir_ixor(b, a, nir_imm_intN_t(b, 0x8000, 16));
            } else {
               r = nir_f2bf(b, nir_build_alu1(b, op, nir_bf2f(b, a)));
            }
         } else {
            nir_def *y = intr->intrinsic == nir_intrinsic_cmat_binary_op
                            ? load_cmat_src(b, intr->src[2], ctx)
                            : intr->src[2].ssa;
            r = nir_f2bf(
               b, nir_build_alu2(b, op, nir_bf2f(b, a), nir_bf2f(b, y)));
         }
      } else if (intr->intrinsic == nir_intrinsic_cmat_unary_op) {
         r = nir_build_alu1(b, op, a);
      } else {
         nir_def *y = intr->intrinsic == nir_intrinsic_cmat_binary_op
                         ? load_cmat_src(b, intr->src[2], ctx)
                         : intr->src[2].ssa;
         r = nir_build_alu2(b, op, a, y);
      }

      b->fp_math_ctrl = nir_fp_fast_math;
      store_cmat_src(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_bitcast: {
      store_cmat_src(b, intr->src[0], load_cmat_src(b, intr->src[1], ctx));
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_convert:
   case nir_intrinsic_cmat_transpose: {
      struct glsl_cmat_description dst = cmat_src_desc(intr->src[0]);
      struct glsl_cmat_description src = cmat_src_desc(intr->src[1]);
      nir_def *ret = load_cmat_src(b, intr->src[1], ctx);
      const unsigned signed_mask = nir_intrinsic_cmat_signed_mask(intr);

      enum glsl_base_type src_elem = cmat_elem_type(src);
      enum glsl_base_type dst_elem = cmat_elem_type(dst);
      if (glsl_base_type_is_integer(src_elem)) {
         src_elem = glsl_apply_signedness_to_base_type(
            src_elem, signed_mask & NIR_CMAT_A_SIGNED);
      }
      if (glsl_base_type_is_integer(dst_elem)) {
         dst_elem = glsl_apply_signedness_to_base_type(
            dst_elem, signed_mask & NIR_CMAT_RESULT_SIGNED);
      }

      if (intr->intrinsic == nir_intrinsic_cmat_transpose)
         ret = transpose_8x8(b, ret, src_elem, elem_is_signed_int(src_elem));

      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      ret = convert_base_type(b, ret, src_elem, dst_elem);
      b->fp_math_ctrl = nir_fp_fast_math;

      store_cmat_src(b, intr->src[0], ret);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_get_coordinate: {
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *row = nir_ushr_imm(b, lane, 3);
      nir_def *col = nir_iand_imm(b, lane, 7);
      nir_def_replace(&intr->def, nir_vec2(b, row, col));
      return true;
   }

   default:
      return false;
   }
}

static bool
lower_cmat_impl(nir_function_impl *impl, struct tu_lower_cmat_ctx *ctx)
{
   bool progress = false;

   nir_foreach_function_temp_variable(var, impl) {
      if (remap_type_in_place(ctx, &var->type))
         progress = true;
   }

   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse_safe(instr, block) {
         progress |= lower_cmat_instr(&b, instr, ctx);
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
tu_nir_lower_cooperative_matrix(nir_shader *nir,
                                unsigned subgroup_size,
                                bool has_bffmad_mixed_ir3)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE ||
       !nir->info.cs.has_cooperative_matrix)
      return false;

   struct nir_lower_coopmat_args args = {
      .m_gran = TU_CMAT_TILE_DIM,
      .n_gran = TU_CMAT_TILE_DIM,
      .k_gran = TU_CMAT_TILE_DIM,
   };
   bool progress = nir_lower_cooperative_matrix_flexible_dimensions(nir, &args);

   if (progress) {
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               (nir_variable_mode)(nir_var_function_temp | nir_var_shader_temp),
               NULL);
   }

   struct tu_lower_cmat_ctx ctx = {
      .type_mapping = _mesa_pointer_hash_table_create(NULL),
      .subgroup_size = subgroup_size,
      .has_bffmad_mixed_ir3 = has_bffmad_mixed_ir3,
   };

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_temp) {
      if (remap_type_in_place(&ctx, &var->type))
         progress = true;
   }

   nir_foreach_function_impl(impl, nir) {
      if (lower_cmat_impl(impl, &ctx))
         progress = true;
   }

   _mesa_hash_table_destroy(ctx.type_mapping, NULL);
   return progress;
}
