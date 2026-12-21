/*
 * Copyright © 2026 code002-2 (https://github.com/Project-ChromaOS/Mesa-Chromaos)
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include "tu_device.h"
#include "tu_shader.h"

namespace {

struct pv_slot_range {
   unsigned orig_base;
   unsigned count;
   unsigned hi_base;
   bool needs_32bit;
   bool has_hi;
   uint8_t max_comps[32];
};

static bool
is_bary_intrinsic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_coord_centroid:
   case nir_intrinsic_load_barycentric_coord_sample:
   case nir_intrinsic_load_barycentric_coord_at_sample:
   case nir_intrinsic_load_barycentric_coord_at_offset:
   case nir_intrinsic_load_input_vertex:
      return true;
   default:
      return false;
   }
}

static bool
fs_uses_barycentric(const nir_shader *fs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(const_cast<nir_shader *>(fs));
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         if (is_bary_intrinsic(nir_instr_as_intrinsic(instr)->intrinsic))
            return true;
      }
   }
   return false;
}

static void
mark_var_slot_mask(uint32_t *used_var_mask, unsigned loc, unsigned num_slots)
{
   unsigned n = MAX2(num_slots, 1u);
   for (unsigned s = 0; s < n; s++) {
      unsigned slot = loc + s;
      if (slot >= VARYING_SLOT_VAR0 && slot <= VARYING_SLOT_VAR31)
         *used_var_mask |= BITFIELD_BIT(slot - VARYING_SLOT_VAR0);
   }
}

static uint32_t
collect_used_var_mask(const nir_shader *s)
{
   uint32_t mask = 0;

   uint64_t rw = s->info.inputs_read | s->info.outputs_written;
   mask |= static_cast<uint32_t>((rw >> VARYING_SLOT_VAR0) & UINT32_MAX);

   nir_foreach_variable_in_shader(var, const_cast<nir_shader *>(s)) {
      if (var->data.mode != nir_var_shader_in && var->data.mode != nir_var_shader_out)
         continue;
      if (var->data.location >= VARYING_SLOT_VAR0 &&
          var->data.location <= VARYING_SLOT_VAR31) {
         const struct glsl_type *elem =
            glsl_type_is_array(var->type) ? glsl_get_array_element(var->type) : var->type;
         unsigned slots = glsl_count_vec4_slots(elem ? elem : var->type, false, false);
         mark_var_slot_mask(&mask, var->data.location, MAX2(slots, 1u));
      }
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(const_cast<nir_shader *>(s));
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (nir_intrinsic_has_io_semantics(intr)) {
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            mark_var_slot_mask(&mask, sem.location, sem.num_slots);
         }
      }
   }
   return mask;
}

static int
alloc_free_var_slots(uint32_t *used_mask, unsigned count)
{
   if (count == 0 || count > 32)
      return -1;
   uint32_t req = (count == 32) ? UINT32_MAX : BITFIELD_MASK(count);
   for (unsigned i = 0; i + count <= 32; i++) {
      if (((*used_mask) & (req << i)) == 0) {
         *used_mask |= (req << i);
         return VARYING_SLOT_VAR0 + i;
      }
   }
   return -1;
}

static void
clear_mediump_var_bit(nir_shader *s, unsigned loc, unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      unsigned slot = loc + i;
      if (slot < 64) {
         uint64_t bit = BITFIELD64_BIT(slot);
         s->info.perspective_varyings &= ~bit;
         s->info.linear_varyings &= ~bit;
      }
   }
}

static const struct glsl_type *
convert_glsl_type_to_float32(const struct glsl_type *type)
{
   if (glsl_type_is_array(type)) {
      const struct glsl_type *elem = convert_glsl_type_to_float32(glsl_get_array_element(type));
      return glsl_array_type(elem, glsl_get_length(type), glsl_get_explicit_stride(type));
   }
   if (glsl_type_is_matrix(type)) {
      return glsl_matrix_type(GLSL_TYPE_FLOAT, glsl_get_vector_elements(type),
                              glsl_get_matrix_columns(type));
   }
   if (glsl_type_is_vector(type))
      return glsl_vector_type(GLSL_TYPE_FLOAT, glsl_get_vector_elements(type));
   if (glsl_type_is_scalar(type))
      return glsl_float_type();
   return type;
}

static const struct glsl_type *
unwrap_non_mesh_array_type(const struct glsl_type *type)
{
   while (glsl_type_is_array(type))
      type = glsl_get_array_element(type);
   return type;
}

static bool
glsl_type_is_16bit_leaf(const struct glsl_type *type)
{
   const struct glsl_type *leaf = unwrap_non_mesh_array_type(type);
   if (glsl_type_is_vector_or_scalar(leaf) || glsl_type_is_matrix(leaf))
      return glsl_get_bit_size(leaf) == 16;
   return false;
}

static nir_deref_instr *
get_root_var_deref(nir_deref_instr *d, nir_deref_instr **outer_arr_out)
{
   nir_deref_instr *prev = NULL;
   nir_deref_instr *cur = d;
   while (cur && cur->deref_type != nir_deref_type_var) {
      prev = cur;
      cur = nir_deref_instr_parent(cur);
   }
   if (outer_arr_out)
      *outer_arr_out = prev;
   return cur;
}

static nir_deref_instr *
clone_deref_for_var(nir_builder *b, nir_deref_instr *d, nir_variable *new_var)
{
   if (d->deref_type == nir_deref_type_var)
      return nir_build_deref_var(b, new_var);

   nir_deref_instr *parent = clone_deref_for_var(b, nir_deref_instr_parent(d), new_var);
   switch (d->deref_type) {
   case nir_deref_type_array:
      return nir_build_deref_array(b, parent, d->arr.index.ssa);
   case nir_deref_type_array_wildcard:
      return nir_build_deref_array_wildcard(b, parent);
   case nir_deref_type_struct:
      return nir_build_deref_struct(b, parent, d->strct.index);
   default:
      UNREACHABLE("unexpected deref type in mesh output");
   }
}

static void
rewrite_deref_types_to_float32(nir_deref_instr *d, nir_variable *var)
{
   if (d->deref_type == nir_deref_type_var) {
      d->type = var->type;
      return;
   }
   nir_deref_instr *parent = nir_deref_instr_parent(d);
   rewrite_deref_types_to_float32(parent, var);
   if (d->deref_type == nir_deref_type_array ||
       d->deref_type == nir_deref_type_array_wildcard) {
      d->type = glsl_get_array_element(parent->type);
   } else if (d->deref_type == nir_deref_type_struct) {
      d->type = glsl_get_struct_field(parent->type, d->strct.index);
   }
}

static unsigned
find_pv_range_idx(const struct pv_slot_range *ranges, unsigned num_ranges, unsigned loc)
{
   for (unsigned i = 0; i < num_ranges; i++) {
      if (loc >= ranges[i].orig_base && loc < ranges[i].orig_base + ranges[i].count)
         return i;
   }
   return UINT_MAX;
}

static nir_def *
u32_to_u16_vec2_f32(nir_builder *b, nir_def *id)
{
   nir_def *lo = nir_u2f32(b, nir_iand_imm(b, id, 0xffff));
   nir_def *hi = nir_u2f32(b, nir_ushr_imm(b, id, 16));
   return nir_vec2(b, lo, hi);
}

static nir_def *
u16_vec2_f32_to_u32(nir_builder *b, nir_def *v)
{
   nir_def *lo = nir_f2u32(b, nir_fround_even(b, nir_channel(b, v, 0)));
   nir_def *hi = nir_f2u32(b, nir_fround_even(b, nir_channel(b, v, 1)));
   return nir_ior(b, lo, nir_ishl_imm(b, hi, 16));
}

static void
emit_store_output_slot(nir_builder *b, nir_def *val, unsigned slot,
                       unsigned wmask, nir_alu_type src_type)
{
   nir_io_semantics sem = {};
   sem.location = slot;
   sem.num_slots = 1;
   nir_store_output(b, val, nir_imm_int(b, 0),
                    .base = 0,
                    .write_mask = wmask,
                    .component = 0,
                    .src_type = src_type,
                    .io_semantics = sem);
}

static bool
lower_mesh_producer(nir_shader *mesh,
                    const struct pv_slot_range *ranges, unsigned num_ranges,
                    unsigned id_smooth_slot, unsigned id_flat_slot)
{
   unsigned max_verts = MAX2(mesh->info.mesh.max_vertices_out, 1u);

   nir_variable *id_smooth_var = nir_variable_create(
      mesh, nir_var_shader_out, glsl_array_type(glsl_vec2_type(), max_verts, 0),
      "bary_vtx_id_smooth");
   id_smooth_var->data.location = id_smooth_slot;
   id_smooth_var->data.interpolation = INTERP_MODE_SMOOTH;

   nir_variable *id_flat_var = nir_variable_create(
      mesh, nir_var_shader_out, glsl_array_type(glsl_uint_type(), max_verts, 0),
      "bary_vtx_id_flat");
   id_flat_var->data.location = id_flat_slot;
   id_flat_var->data.interpolation = INTERP_MODE_FLAT;

   nir_variable *hi_vars[NUM_TOTAL_VARYING_SLOTS] = {};
   bool rewrite_16bit[NUM_TOTAL_VARYING_SLOTS] = {};

   nir_foreach_shader_out_variable(var, mesh) {
      if (var == id_smooth_var || var == id_flat_var || var->data.per_primitive)
         continue;
      unsigned loc = var->data.location;
      if (loc >= NUM_TOTAL_VARYING_SLOTS)
         continue;
      unsigned ridx = find_pv_range_idx(ranges, num_ranges, loc);
      if (ridx == UINT_MAX)
         continue;

      const struct pv_slot_range *r = &ranges[ridx];
      var->data.interpolation = INTERP_MODE_SMOOTH;
      var->data.precision = GLSL_PRECISION_HIGH;

      if (glsl_type_is_16bit_leaf(var->type)) {
         var->type = convert_glsl_type_to_float32(var->type);
         rewrite_16bit[loc] = true;
         clear_mediump_var_bit(mesh, loc, r->count);
      } else if (r->has_hi) {
         nir_variable *hi = nir_variable_clone(var, mesh);
         hi->data.location = r->hi_base + (loc - r->orig_base);
         hi->data.interpolation = INTERP_MODE_SMOOTH;
         hi->data.precision = GLSL_PRECISION_HIGH;
         nir_shader_add_variable(mesh, hi);
         hi_vars[loc] = hi;
         clear_mediump_var_bit(mesh, loc, r->count);
         clear_mediump_var_bit(mesh, hi->data.location, r->count);
      }
   }

   clear_mediump_var_bit(mesh, id_smooth_slot, 1);

   nir_function_impl *impl = nir_shader_get_entrypoint(mesh);
   nir_builder b = nir_builder_create(impl);

   struct util_dynarray stores, loads;
   util_dynarray_init(&stores, NULL);
   util_dynarray_init(&loads, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_deref)
            util_dynarray_append(&stores, intr);
         else if (intr->intrinsic == nir_intrinsic_load_deref)
            util_dynarray_append(&loads, intr);
      }
   }

   util_dynarray_foreach(&loads, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      nir_deref_instr *root = get_root_var_deref(d, NULL);
      if (!root || root->var->data.mode != nir_var_shader_out)
         continue;
      unsigned loc = root->var->data.location;
      if (loc >= NUM_TOTAL_VARYING_SLOTS)
         continue;

      if (rewrite_16bit[loc]) {
         rewrite_deref_types_to_float32(d, root->var);
         b.cursor = nir_after_instr(&intr->instr);
         intr->def.bit_size = 32;
         nir_def *u16 = nir_u2u16(&b, nir_f2u32(&b, nir_fround_even(&b, &intr->def)));
         nir_def_rewrite_uses_after(&intr->def, u16);
      } else if (hi_vars[loc]) {
         b.cursor = nir_after_instr(&intr->instr);
         nir_deref_instr *hi_d = clone_deref_for_var(&b, d, hi_vars[loc]);
         nir_def *hi_f = nir_load_deref(&b, hi_d);
         nir_def *reconstructed = nir_ior(
            &b,
            nir_f2u32(&b, nir_fround_even(&b, &intr->def)),
            nir_ishl_imm(&b, nir_f2u32(&b, nir_fround_even(&b, hi_f)), 16));
         nir_def_rewrite_uses_after(&intr->def, reconstructed);
      }
   }

   util_dynarray_foreach(&stores, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      nir_deref_instr *outer_arr = NULL;
      nir_deref_instr *root = get_root_var_deref(d, &outer_arr);
      if (!root || root->var->data.mode != nir_var_shader_out)
         continue;
      unsigned loc = root->var->data.location;
      if (loc >= NUM_TOTAL_VARYING_SLOTS)
         continue;

      if (loc == VARYING_SLOT_POS && outer_arr &&
          outer_arr->deref_type == nir_deref_type_array) {
         b.cursor = nir_before_instr(&intr->instr);
         nir_def *vtx = nir_u2u32(&b, outer_arr->arr.index.ssa);
         nir_deref_instr *ds =
            nir_build_deref_array(&b, nir_build_deref_var(&b, id_smooth_var), vtx);
         nir_deref_instr *df =
            nir_build_deref_array(&b, nir_build_deref_var(&b, id_flat_var), vtx);
         nir_store_deref(&b, ds, u32_to_u16_vec2_f32(&b, vtx), 0x3);
         nir_store_deref(&b, df, vtx, 0x1);
         continue;
      }

      if (root->var->data.per_primitive)
         continue;

      nir_def *val = intr->src[1].ssa;
      if (rewrite_16bit[loc]) {
         rewrite_deref_types_to_float32(d, root->var);
         b.cursor = nir_before_instr(&intr->instr);
         nir_def *fval = nir_u2f32(&b, nir_u2u32(&b, val));
         nir_src_rewrite(&intr->src[1], fval);
      } else if (hi_vars[loc]) {
         unsigned wmask = nir_intrinsic_write_mask(intr);
         b.cursor = nir_before_instr(&intr->instr);
         nir_def *lo = nir_u2f32(&b, nir_iand_imm(&b, val, 0xffff));
         nir_def *hi = nir_u2f32(&b, nir_ushr_imm(&b, val, 16));
         nir_deref_instr *hi_d = clone_deref_for_var(&b, d, hi_vars[loc]);
         nir_store_deref(&b, hi_d, hi, wmask);
         nir_src_rewrite(&intr->src[1], lo);
      }
   }

   util_dynarray_fini(&stores);
   util_dynarray_fini(&loads);

   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(mesh, impl);
   return true;
}

static bool
lower_geom_io_producer(nir_shader *geom,
                       const struct pv_slot_range *ranges, unsigned num_ranges,
                       unsigned id_smooth_slot, unsigned id_flat_slot)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(geom);
   nir_builder b = nir_builder_create(impl);

   struct util_dynarray stores, loads, gs_events;
   util_dynarray_init(&stores, NULL);
   util_dynarray_init(&loads, NULL);
   util_dynarray_init(&gs_events, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_output ||
             intr->intrinsic == nir_intrinsic_store_per_view_output) {
            util_dynarray_append(&stores, intr);
         } else if (intr->intrinsic == nir_intrinsic_load_output ||
                    intr->intrinsic == nir_intrinsic_load_per_view_output) {
            util_dynarray_append(&loads, intr);
         } else if (intr->intrinsic == nir_intrinsic_emit_vertex ||
                    intr->intrinsic == nir_intrinsic_end_primitive) {
            util_dynarray_append(&gs_events, intr);
         }
      }
   }

   util_dynarray_foreach(&loads, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      unsigned ridx = find_pv_range_idx(ranges, num_ranges, sem.location);
      if (ridx == UINT_MAX)
         continue;
      const struct pv_slot_range *r = &ranges[ridx];
      if (intr->def.bit_size == 16) {
         b.cursor = nir_after_instr(&intr->instr);
         intr->def.bit_size = 32;
         nir_def *u16 = nir_u2u16(&b, nir_f2u32(&b, nir_fround_even(&b, &intr->def)));
         nir_def_rewrite_uses_after(&intr->def, u16);
      } else if (r->has_hi) {
         b.cursor = nir_after_instr(&intr->instr);
         nir_io_semantics hi_sem = sem;
         hi_sem.location = r->hi_base + (sem.location - r->orig_base);
         hi_sem.medium_precision = 0;
         nir_def *hi_f;
         if (intr->intrinsic == nir_intrinsic_load_per_view_output) {
            hi_f = nir_load_per_view_output(
               &b, intr->def.num_components, 32,
               intr->src[0].ssa, intr->src[1].ssa,
               .base = 0,
               .component = nir_intrinsic_component(intr),
               .dest_type = nir_type_float32,
               .io_semantics = hi_sem);
         } else {
            hi_f = nir_load_output(
               &b, intr->def.num_components, 32, intr->src[0].ssa,
               .base = 0,
               .component = nir_intrinsic_component(intr),
               .dest_type = nir_type_float32,
               .io_semantics = hi_sem);
         }
         nir_def *reconstructed = nir_ior(
            &b,
            nir_f2u32(&b, nir_fround_even(&b, &intr->def)),
            nir_ishl_imm(&b, nir_f2u32(&b, nir_fround_even(&b, hi_f)), 16));
         nir_def_rewrite_uses_after(&intr->def, reconstructed);
      }
   }

   util_dynarray_foreach(&stores, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      unsigned ridx = find_pv_range_idx(ranges, num_ranges, sem.location);
      if (ridx == UINT_MAX)
         continue;

      const struct pv_slot_range *r = &ranges[ridx];
      nir_def *val = intr->src[0].ssa;
      b.cursor = nir_before_instr(&intr->instr);

      if (val->bit_size == 16) {
         nir_def *fval = nir_u2f32(&b, nir_u2u32(&b, val));
         nir_src_rewrite(&intr->src[0], fval);
         nir_intrinsic_set_src_type(intr, nir_type_float32);
         sem.medium_precision = 0;
         nir_intrinsic_set_io_semantics(intr, sem);
         clear_mediump_var_bit(geom, sem.location, sem.num_slots);
      } else if (r->has_hi) {
         nir_def *lo = nir_u2f32(&b, nir_iand_imm(&b, val, 0xffff));
         nir_def *hi = nir_u2f32(&b, nir_ushr_imm(&b, val, 16));
         nir_io_semantics hi_sem = sem;
         hi_sem.location = r->hi_base + (sem.location - r->orig_base);
         hi_sem.medium_precision = 0;

         if (intr->intrinsic == nir_intrinsic_store_per_view_output) {
            nir_store_per_view_output(
               &b, hi, intr->src[1].ssa, intr->src[2].ssa,
               .base = 0,
               .write_mask = nir_intrinsic_write_mask(intr),
               .component = nir_intrinsic_component(intr),
               .src_type = nir_type_float32,
               .io_semantics = hi_sem);
         } else {
            nir_store_output(
               &b, hi, intr->src[1].ssa,
               .base = 0,
               .write_mask = nir_intrinsic_write_mask(intr),
               .component = nir_intrinsic_component(intr),
               .src_type = nir_type_float32,
               .io_semantics = hi_sem);
         }

         nir_src_rewrite(&intr->src[0], lo);
         nir_intrinsic_set_src_type(intr, nir_type_float32);
         sem.medium_precision = 0;
         nir_intrinsic_set_io_semantics(intr, sem);
         clear_mediump_var_bit(geom, sem.location, sem.num_slots);
         clear_mediump_var_bit(geom, hi_sem.location, hi_sem.num_slots);
      }
   }

   clear_mediump_var_bit(geom, id_smooth_slot, 1);

   if (geom->info.stage == MESA_SHADER_VERTEX) {
      b.cursor = nir_after_impl(impl);
      nir_def *vid = nir_load_vertex_id(&b);
      emit_store_output_slot(&b, u32_to_u16_vec2_f32(&b, vid),
                             id_smooth_slot, 0x3, nir_type_float32);
      emit_store_output_slot(&b, vid, id_flat_slot, 0x1, nir_type_uint32);
   } else if (geom->info.stage == MESA_SHADER_TESS_EVAL) {
      b.cursor = nir_after_impl(impl);
      nir_def *tc = nir_load_tess_coord_xy(&b);
      tc = nir_bcsel(&b, nir_feq_imm(&b, tc, 0.0f), nir_imm_float(&b, 0.0f), tc);
      nir_def *u = nir_channel(&b, tc, 0);
      nir_def *v = nir_channel(&b, tc, 1);
      nir_def *hu = nir_imul_imm(&b, nir_ixor(&b, u, nir_ushr_imm(&b, u, 16)), 0x45d9f3bu);
      nir_def *hv = nir_imul_imm(&b, nir_ixor(&b, v, nir_ushr_imm(&b, v, 16)), 0x27d4eb2du);
      nir_def *hid = nir_ixor(&b, hu, hv);
      emit_store_output_slot(&b, u32_to_u16_vec2_f32(&b, hid),
                             id_smooth_slot, 0x3, nir_type_float32);
      emit_store_output_slot(&b, hid, id_flat_slot, 0x1, nir_type_uint32);
   } else if (geom->info.stage == MESA_SHADER_GEOMETRY) {
      bool is_tri_strip =
         geom->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP;
      nir_variable *emit_cnt =
         nir_local_variable_create(impl, glsl_uint_type(), "bary_emit_cnt");
      nir_variable *strip_idx =
         is_tri_strip
            ? nir_local_variable_create(impl, glsl_uint_type(), "bary_strip_idx")
            : NULL;

      b.cursor = nir_before_impl(impl);
      nir_store_var(&b, emit_cnt, nir_imm_int(&b, 0), 0x1);
      if (strip_idx)
         nir_store_var(&b, strip_idx, nir_imm_int(&b, 0), 0x1);

      util_dynarray_foreach(&gs_events, nir_intrinsic_instr *, it) {
         nir_intrinsic_instr *intr = *it;
         if (intr->intrinsic == nir_intrinsic_end_primitive) {
            if (strip_idx) {
               b.cursor = nir_before_instr(&intr->instr);
               nir_store_var(&b, strip_idx, nir_imm_int(&b, 0), 0x1);
            }
            continue;
         }

         b.cursor = nir_before_instr(&intr->instr);
         nir_def *cnt = nir_load_var(&b, emit_cnt);
         nir_def *odd =
            strip_idx
               ? nir_iand_imm(&b, nir_load_var(&b, strip_idx), 1)
               : nir_imm_int(&b, 0);
         emit_store_output_slot(&b, u32_to_u16_vec2_f32(&b, cnt),
                                id_smooth_slot, 0x3, nir_type_float32);
         if (is_tri_strip) {
            emit_store_output_slot(&b, nir_vec2(&b, cnt, odd),
                                   id_flat_slot, 0x3, nir_type_uint32);
            nir_store_var(&b, strip_idx,
                          nir_iadd_imm(&b, nir_load_var(&b, strip_idx), 1), 0x1);
         } else {
            emit_store_output_slot(&b, cnt, id_flat_slot, 0x1, nir_type_uint32);
         }
         nir_store_var(&b, emit_cnt, nir_iadd_imm(&b, cnt, 1), 0x1);
      }
   }

   util_dynarray_fini(&stores);
   util_dynarray_fini(&loads);
   util_dynarray_fini(&gs_events);

   nir_progress(true, impl, nir_metadata_none);
   nir_recompute_io_bases(geom, nir_var_shader_out);
   nir_shader_gather_info(geom, impl);
   return true;
}

static nir_def *
fs_load_bary_vertex_value(nir_builder *b, unsigned num_components,
                          nir_def *coord, unsigned slot,
                          unsigned offset, unsigned comp)
{
   nir_io_semantics sem = {};
   sem.location = slot;
   sem.num_slots = 1;
   return nir_load_interpolated_input(
      b, num_components, 32, coord, nir_imm_int(b, offset),
      .base = 0,
      .component = comp,
      .dest_type = nir_type_float32,
      .io_semantics = sem);
}

static void
fs_load_three_hw_vertices(nir_builder *b, unsigned num_components,
                          unsigned slot, const nir_src *off_src,
                          unsigned num_slots, unsigned comp,
                          nir_def **out_h0, nir_def **out_h1, nir_def **out_h2)
{
   nir_def *c0 = nir_imm_vec2(b, 0.0f, 0.0f);
   nir_def *c1 = nir_imm_vec2(b, 1.0f, 0.0f);
   nir_def *c2 = nir_imm_vec2(b, 0.0f, 1.0f);

   if (nir_src_is_const(*off_src)) {
      unsigned off = nir_src_as_uint(*off_src);
      *out_h0 = fs_load_bary_vertex_value(b, num_components, c0, slot + off, 0, comp);
      *out_h1 = fs_load_bary_vertex_value(b, num_components, c1, slot + off, 0, comp);
      *out_h2 = fs_load_bary_vertex_value(b, num_components, c2, slot + off, 0, comp);
      return;
   }

   nir_def *off_ssa = off_src->ssa;
   unsigned n = MAX2(num_slots, 1u);
   nir_def *v0 = NULL, *v1 = NULL, *v2 = NULL;
   for (unsigned s = 0; s < n; s++) {
      nir_def *s0 = fs_load_bary_vertex_value(b, num_components, c0, slot + s, 0, comp);
      nir_def *s1 = fs_load_bary_vertex_value(b, num_components, c1, slot + s, 0, comp);
      nir_def *s2 = fs_load_bary_vertex_value(b, num_components, c2, slot + s, 0, comp);
      if (s == 0) {
         v0 = s0;
         v1 = s1;
         v2 = s2;
      } else {
         nir_def *eq = nir_ieq_imm(b, off_ssa, s);
         v0 = nir_bcsel(b, eq, s0, v0);
         v1 = nir_bcsel(b, eq, s1, v1);
         v2 = nir_bcsel(b, eq, s2, v2);
      }
   }
   *out_h0 = v0;
   *out_h1 = v1;
   *out_h2 = v2;
}

static bool
tu_nir_fixup_fs_per_vertex_input_instr(nir_builder *b,
                                       nir_intrinsic_instr *intr,
                                       void *state)
{
   if (intr->intrinsic != nir_intrinsic_load_per_vertex_input)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *val = nir_load_input_vertex(
      b, intr->def.num_components, intr->def.bit_size,
      intr->src[0].ssa, intr->src[1].ssa,
      .base = nir_intrinsic_base(intr),
      .component = nir_intrinsic_component(intr),
      .dest_type = nir_intrinsic_dest_type(intr),
      .io_semantics = nir_intrinsic_io_semantics(intr));
   nir_def_replace(&intr->def, val);
   return true;
}

} /* namespace */

bool
tu_nir_fixup_fs_per_vertex_inputs(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   return nir_shader_intrinsics_pass(nir, tu_nir_fixup_fs_per_vertex_input_instr,
                                     nir_metadata_control_flow, NULL);
}

bool
tu_nir_lower_barycentric(nir_shader *last_geom, nir_shader *fs)
{
   if (!fs || fs->info.stage != MESA_SHADER_FRAGMENT || !fs_uses_barycentric(fs))
      return false;

   struct pv_slot_range ranges[32] = {};
   unsigned num_ranges = 0;

   nir_function_impl *fs_impl = nir_shader_get_entrypoint(fs);
   nir_foreach_block(block, fs_impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_input_vertex)
            continue;

         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         unsigned loc = sem.location;
         unsigned count = MAX2(sem.num_slots, 1u);
         unsigned comp_end = nir_intrinsic_component(intr) + intr->def.num_components;

         unsigned found = UINT_MAX;
         for (unsigned i = 0; i < num_ranges; i++) {
            unsigned r_end = ranges[i].orig_base + ranges[i].count;
            unsigned n_end = loc + count;
            if (loc <= r_end && n_end >= ranges[i].orig_base) {
               unsigned new_base = MIN2(ranges[i].orig_base, loc);
               unsigned new_end = MAX2(r_end, n_end);
               if (new_base != ranges[i].orig_base) {
                  unsigned shift = ranges[i].orig_base - new_base;
                  memmove(&ranges[i].max_comps[shift], &ranges[i].max_comps[0],
                          sizeof(ranges[i].max_comps) - shift);
                  memset(&ranges[i].max_comps[0], 0, shift);
                  ranges[i].orig_base = new_base;
               }
               ranges[i].count = new_end - new_base;
               found = i;
               break;
            }
         }
         if (found == UINT_MAX && num_ranges < ARRAY_SIZE(ranges)) {
            found = num_ranges++;
            ranges[found].orig_base = loc;
            ranges[found].count = count;
         }
         if (found != UINT_MAX) {
            if (intr->def.bit_size == 32)
               ranges[found].needs_32bit = true;
            if (nir_src_is_const(intr->src[1])) {
               unsigned off = nir_src_as_uint(intr->src[1]);
               unsigned rel = (loc + off) - ranges[found].orig_base;
               if (rel < ARRAY_SIZE(ranges[found].max_comps))
                  ranges[found].max_comps[rel] = MAX2(ranges[found].max_comps[rel], comp_end);
            } else {
               for (unsigned s = 0; s < ranges[found].count && s < ARRAY_SIZE(ranges[found].max_comps); s++)
                  ranges[found].max_comps[s] = MAX2(ranges[found].max_comps[s], comp_end);
            }
         }
      }
   }

   uint32_t used_var_mask = collect_used_var_mask(fs);
   if (last_geom)
      used_var_mask |= collect_used_var_mask(last_geom);

   /* Estimate current FS scalar inputs so we stay safely within 128 scalars / 32 slots. */
   unsigned est_scalars = 0;
   {
      uint8_t slot_comp[NUM_TOTAL_VARYING_SLOTS] = {};
      nir_foreach_block(block, fs_impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_has_io_semantics(intr))
               continue;
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (intr->intrinsic == nir_intrinsic_load_input ||
                intr->intrinsic == nir_intrinsic_load_interpolated_input ||
                intr->intrinsic == nir_intrinsic_load_input_vertex ||
                intr->intrinsic == nir_intrinsic_load_per_primitive_input) {
               unsigned n = MAX2(sem.num_slots, 1u);
               uint8_t m = BITFIELD_MASK(intr->def.num_components) << nir_intrinsic_component(intr);
               for (unsigned s = 0; s < n && sem.location + s < NUM_TOTAL_VARYING_SLOTS; s++)
                  slot_comp[sem.location + s] |= m;
            }
         }
      }
      for (unsigned s = 0; s < NUM_TOTAL_VARYING_SLOTS; s++)
         est_scalars += util_bitcount(slot_comp[s]);
   }

   bool use_pos_fallback = (last_geom == NULL);
   int id_smooth_slot = -1;
   int id_flat_slot = -1;

   if (!use_pos_fallback) {
      bool is_gs_strip =
         last_geom->info.stage == MESA_SHADER_GEOMETRY &&
         last_geom->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP;
      bool needs_primid = last_geom->info.stage == MESA_SHADER_VERTEX;
      unsigned id_scalars = 2 + (is_gs_strip ? 2 : 1) + (needs_primid ? 1 : 0);

      id_smooth_slot = alloc_free_var_slots(&used_var_mask, 1);
      id_flat_slot = alloc_free_var_slots(&used_var_mask, 1);
      if (id_smooth_slot < 0 || id_flat_slot < 0 || est_scalars + id_scalars > 128) {
         use_pos_fallback = true;
      } else {
         est_scalars += id_scalars;
         for (unsigned i = 0; i < num_ranges; i++) {
            if (!ranges[i].needs_32bit)
               continue;
            unsigned mirror_scalars = 0;
            for (unsigned s = 0; s < ranges[i].count && s < ARRAY_SIZE(ranges[i].max_comps); s++)
               mirror_scalars += MAX2(ranges[i].max_comps[s], 1);
            if (est_scalars + mirror_scalars > 128)
               continue;
            int hi = alloc_free_var_slots(&used_var_mask, ranges[i].count);
            if (hi >= 0) {
               ranges[i].hi_base = static_cast<unsigned>(hi);
               ranges[i].has_hi = true;
               est_scalars += mirror_scalars;
            }
         }
      }
   }

   bool producer_is_gs_strip = false;
   bool emit_hw_primid = true;

   if (!use_pos_fallback) {
      if (last_geom->info.stage == MESA_SHADER_MESH) {
         lower_mesh_producer(last_geom, ranges, num_ranges,
                             id_smooth_slot, id_flat_slot);
         emit_hw_primid = false;
      } else {
         lower_geom_io_producer(last_geom, ranges, num_ranges,
                                id_smooth_slot, id_flat_slot);
         producer_is_gs_strip =
            last_geom->info.stage == MESA_SHADER_GEOMETRY &&
            last_geom->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP;
         emit_hw_primid = (last_geom->info.stage == MESA_SHADER_VERTEX);
      }
   } else {
      for (unsigned i = 0; i < num_ranges; i++)
         ranges[i].has_hi = false;
      emit_hw_primid = (est_scalars < 128);
   }

   /* Now lower FS: compute vertex permutation once in entrypoint prologue. */
   nir_builder pb = nir_builder_create(fs_impl);
   pb.cursor = nir_before_impl(fs_impl);

   nir_def *bary_flags = nir_load_bary_flags_ir3(&pb);
   nir_def *mode = nir_iand_imm(&pb, bary_flags, TU_BARY_MODE_MASK);
   nir_def *provoking_last = nir_test_mask(&pb, bary_flags, TU_BARY_FLAG_PROVOKING_LAST);
   nir_def *swap_odd_primid = nir_test_mask(&pb, bary_flags, TU_BARY_FLAG_SWAP_ODD_PRIMID);

   nir_def *is_p0 = NULL, *is_p1 = NULL, *gs_strip_odd = NULL;

   if (!use_pos_fallback) {
      nir_def *c0 = nir_imm_vec2(&pb, 0.0f, 0.0f);
      nir_def *c1 = nir_imm_vec2(&pb, 1.0f, 0.0f);
      nir_def *c2 = nir_imm_vec2(&pb, 0.0f, 1.0f);
      nir_def *sh0 = fs_load_bary_vertex_value(&pb, 2, c0, id_smooth_slot, 0, 0);
      nir_def *sh1 = fs_load_bary_vertex_value(&pb, 2, c1, id_smooth_slot, 0, 0);
      nir_def *sh2 = fs_load_bary_vertex_value(&pb, 2, c2, id_smooth_slot, 0, 0);
      nir_def *id0 = u16_vec2_f32_to_u32(&pb, sh0);
      nir_def *id1 = u16_vec2_f32_to_u32(&pb, sh1);

      nir_io_semantics flat_sem = {};
      flat_sem.location = id_flat_slot;
      flat_sem.num_slots = 1;
      nir_def *flat_val = nir_load_input(
         &pb, producer_is_gs_strip ? 2 : 1, 32, nir_imm_int(&pb, 0),
         .base = 0, .component = 0, .dest_type = nir_type_uint32,
         .io_semantics = flat_sem);
      nir_def *flat_id = producer_is_gs_strip ? nir_channel(&pb, flat_val, 0) : flat_val;
      if (producer_is_gs_strip)
         gs_strip_odd = nir_i2b(&pb, nir_channel(&pb, flat_val, 1));

      is_p0 = nir_ieq(&pb, id0, flat_id);
      is_p1 = nir_ieq(&pb, id1, flat_id);
      clear_mediump_var_bit(fs, id_smooth_slot, 1);
   } else {
      nir_def *c0 = nir_imm_vec2(&pb, 0.0f, 0.0f);
      nir_def *c1 = nir_imm_vec2(&pb, 1.0f, 0.0f);
      nir_def *c2 = nir_imm_vec2(&pb, 0.0f, 1.0f);
      nir_def *sh0 = fs_load_bary_vertex_value(&pb, 4, c0, VARYING_SLOT_CLIP_VERTEX, 0, 0);
      nir_def *sh1 = fs_load_bary_vertex_value(&pb, 4, c1, VARYING_SLOT_CLIP_VERTEX, 0, 0);
      nir_def *sh2 = fs_load_bary_vertex_value(&pb, 4, c2, VARYING_SLOT_CLIP_VERTEX, 0, 0);

      nir_io_semantics edge_sem = {};
      edge_sem.location = VARYING_SLOT_EDGE;
      edge_sem.num_slots = 1;
      nir_def *pf = nir_load_input(
         &pb, 4, 32, nir_imm_int(&pb, 0),
         .base = 0, .component = 0, .dest_type = nir_type_float32,
         .io_semantics = edge_sem);

      auto pos_dist = [&](nir_def *s) -> nir_def * {
         nir_def *dx = nir_fabs(&pb, nir_fsub(&pb, nir_channel(&pb, s, 0), nir_channel(&pb, pf, 0)));
         nir_def *dy = nir_fabs(&pb, nir_fsub(&pb, nir_channel(&pb, s, 1), nir_channel(&pb, pf, 1)));
         nir_def *dw = nir_fabs(&pb, nir_fsub(&pb, nir_channel(&pb, s, 3), nir_channel(&pb, pf, 3)));
         return nir_fadd(&pb, nir_fadd(&pb, dx, dy), dw);
      };
      nir_def *d0 = pos_dist(sh0);
      nir_def *d1 = pos_dist(sh1);
      nir_def *d2 = pos_dist(sh2);
      is_p0 = nir_iand(&pb, nir_fge(&pb, d1, d0), nir_fge(&pb, d2, d0));
      is_p1 = nir_iand(&pb, nir_inot(&pb, is_p0), nir_fge(&pb, d2, d1));
   }

   nir_def *i0 = nir_imm_int(&pb, 0);
   nir_def *i1 = nir_imm_int(&pb, 1);
   nir_def *i2 = nir_imm_int(&pb, 2);

   /* Rotate provoking vertex p to index 0 (FIRST_VERTEX) or index 2 (LAST_VERTEX). */
   nir_def *f0 = nir_bcsel(&pb, is_p0, i0, nir_bcsel(&pb, is_p1, i1, i2));
   nir_def *f1 = nir_bcsel(&pb, is_p0, i1, nir_bcsel(&pb, is_p1, i2, i0));
   nir_def *f2 = nir_bcsel(&pb, is_p0, i2, nir_bcsel(&pb, is_p1, i0, i1));

   nir_def *l0 = nir_bcsel(&pb, is_p0, i1, nir_bcsel(&pb, is_p1, i2, i0));
   nir_def *l1 = nir_bcsel(&pb, is_p0, i2, nir_bcsel(&pb, is_p1, i0, i1));
   nir_def *l2 = nir_bcsel(&pb, is_p0, i0, nir_bcsel(&pb, is_p1, i1, i2));

   nir_def *need_odd_swap = nir_imm_false(&pb);
   if (gs_strip_odd) {
      need_odd_swap = gs_strip_odd;
   } else if (emit_hw_primid) {
      nir_io_semantics primid_sem = {};
      primid_sem.location = VARYING_SLOT_PRIMITIVE_ID;
      primid_sem.num_slots = 1;
      nir_def *pid = nir_load_input(
         &pb, 1, 32, nir_imm_int(&pb, 0),
         .base = 0, .component = 0, .dest_type = nir_type_uint32,
         .io_semantics = primid_sem);
      need_odd_swap = nir_iand(&pb, swap_odd_primid, nir_i2b(&pb, nir_iand_imm(&pb, pid, 1)));
   }

   nir_def *f1_adj = nir_bcsel(&pb, need_odd_swap, f2, f1);
   nir_def *f2_adj = nir_bcsel(&pb, need_odd_swap, f1, f2);

   nir_def *tri_p0 = nir_bcsel(&pb, provoking_last, l0, f0);
   nir_def *tri_p1 = nir_bcsel(&pb, provoking_last, l1, f1_adj);
   nir_def *tri_p2 = nir_bcsel(&pb, provoking_last, l2, f2_adj);

   nir_def *is_point = nir_ieq_imm(&pb, mode, TU_BARY_MODE_POINT);
   nir_def *is_line = nir_ieq_imm(&pb, mode, TU_BARY_MODE_LINE);

   nir_def *perm0 = nir_bcsel(&pb, is_point, i0, nir_bcsel(&pb, is_line, i0, tri_p0));
   nir_def *perm1 = nir_bcsel(&pb, is_point, i0, nir_bcsel(&pb, is_line, i1, tri_p1));
   nir_def *perm2 = nir_bcsel(&pb, is_point, i0, nir_bcsel(&pb, is_line, i1, tri_p2));

   struct util_dynarray bary_coords, vertex_loads;
   util_dynarray_init(&bary_coords, NULL);
   util_dynarray_init(&vertex_loads, NULL);

   nir_foreach_block(block, fs_impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_barycentric_coord_pixel:
         case nir_intrinsic_load_barycentric_coord_centroid:
         case nir_intrinsic_load_barycentric_coord_sample:
         case nir_intrinsic_load_barycentric_coord_at_sample:
         case nir_intrinsic_load_barycentric_coord_at_offset:
            if (!nir_def_is_unused(&intr->def))
               util_dynarray_append(&bary_coords, intr);
            else
               nir_instr_remove(instr);
            break;
         case nir_intrinsic_load_input_vertex:
            util_dynarray_append(&vertex_loads, intr);
            break;
         default:
            break;
         }
      }
   }

   nir_builder b = nir_builder_create(fs_impl);

   util_dynarray_foreach(&vertex_loads, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      b.cursor = nir_before_instr(&intr->instr);

      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned ncomp = intr->def.num_components;
      unsigned ridx = find_pv_range_idx(ranges, num_ranges, sem.location);
      const struct pv_slot_range *r = (ridx != UINT_MAX) ? &ranges[ridx] : NULL;

      nir_def *h_idx;
      if (nir_src_is_const(intr->src[0])) {
         uint32_t v = nir_src_as_uint(intr->src[0]);
         h_idx = (v == 0) ? perm0 : ((v == 1) ? perm1 : perm2);
      } else {
         nir_def *v = intr->src[0].ssa;
         h_idx = nir_bcsel(&b, nir_ieq_imm(&b, v, 0), perm0,
                           nir_bcsel(&b, nir_ieq_imm(&b, v, 1), perm1, perm2));
      }

      nir_def *lo0, *lo1, *lo2;
      fs_load_three_hw_vertices(&b, ncomp, sem.location, &intr->src[1],
                                sem.num_slots, comp, &lo0, &lo1, &lo2);
      nir_def *sel_lo = nir_bcsel(&b, nir_ieq_imm(&b, h_idx, 0), lo0,
                                  nir_bcsel(&b, nir_ieq_imm(&b, h_idx, 1), lo1, lo2));

      nir_def *res;
      if (intr->def.bit_size == 16) {
         res = nir_u2u16(&b, nir_f2u32(&b, nir_fround_even(&b, sel_lo)));
         clear_mediump_var_bit(fs, sem.location, sem.num_slots);
      } else if (r && r->has_hi) {
         unsigned hi_loc = r->hi_base + (sem.location - r->orig_base);
         nir_def *hi0, *hi1, *hi2;
         fs_load_three_hw_vertices(&b, ncomp, hi_loc, &intr->src[1],
                                   sem.num_slots, comp, &hi0, &hi1, &hi2);
         nir_def *sel_hi = nir_bcsel(&b, nir_ieq_imm(&b, h_idx, 0), hi0,
                                     nir_bcsel(&b, nir_ieq_imm(&b, h_idx, 1), hi1, hi2));
         res = nir_ior(
            &b,
            nir_f2u32(&b, nir_fround_even(&b, sel_lo)),
            nir_ishl_imm(&b, nir_f2u32(&b, nir_fround_even(&b, sel_hi)), 16));
         clear_mediump_var_bit(fs, sem.location, sem.num_slots);
         clear_mediump_var_bit(fs, hi_loc, sem.num_slots);
      } else {
         res = sel_lo;
      }

      nir_def_replace(&intr->def, res);
   }

   util_dynarray_foreach(&bary_coords, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      b.cursor = nir_before_instr(&intr->instr);

      enum glsl_interp_mode interp =
         static_cast<enum glsl_interp_mode>(nir_intrinsic_interp_mode(intr));
      nir_def *ij;
      switch (intr->intrinsic) {
      case nir_intrinsic_load_barycentric_coord_pixel:
         ij = nir_load_barycentric_pixel(&b, 32, .interp_mode = interp);
         break;
      case nir_intrinsic_load_barycentric_coord_centroid:
         ij = nir_load_barycentric_centroid(&b, 32, .interp_mode = interp);
         break;
      case nir_intrinsic_load_barycentric_coord_sample:
         ij = nir_load_barycentric_sample(&b, 32, .interp_mode = interp);
         break;
      case nir_intrinsic_load_barycentric_coord_at_sample:
         ij = nir_load_barycentric_at_sample(&b, 32, intr->src[0].ssa, .interp_mode = interp);
         break;
      case nir_intrinsic_load_barycentric_coord_at_offset:
         ij = nir_load_barycentric_at_offset(&b, 32, intr->src[0].ssa, .interp_mode = interp);
         break;
      default:
         UNREACHABLE("bad barycentric coord intrinsic");
      }

      nir_def *w1 = nir_channel(&b, ij, 0);
      nir_def *w2 = nir_channel(&b, ij, 1);
      nir_def *w0 = nir_fsub(&b, nir_imm_float(&b, 1.0f), nir_fadd(&b, w1, w2));

      auto pick_w = [&](nir_def *p) -> nir_def * {
         return nir_bcsel(&b, nir_ieq_imm(&b, p, 0), w0,
                          nir_bcsel(&b, nir_ieq_imm(&b, p, 1), w1, w2));
      };
      nir_def *w_tri = nir_vec3(&b, pick_w(tri_p0), pick_w(tri_p1), pick_w(tri_p2));
      nir_def *w_line = nir_vec3(&b, w0, w1, nir_imm_float(&b, 0.0f));
      nir_def *w_point = nir_imm_vec3(&b, 1.0f, 0.0f, 0.0f);

      nir_def *res = nir_bcsel(&b, is_point, w_point,
                               nir_bcsel(&b, is_line, w_line, w_tri));
      if (intr->def.bit_size == 16)
         res = nir_f2f16(&b, res);

      nir_def_replace(&intr->def, res);
   }

   util_dynarray_fini(&bary_coords);
   util_dynarray_fini(&vertex_loads);

   /* Clean up any unused dummy load_barycentric_coord_* left behind from load_input_vertex. */
   nir_opt_dce(fs);
   nir_recompute_io_bases(fs, nir_var_shader_in);
   nir_shader_gather_info(fs, fs_impl);
   return true;
}
