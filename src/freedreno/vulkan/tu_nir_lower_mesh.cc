/*
 * Copyright © 2026 code002-2 (https://github.com/Project-ChromaOS/Mesa-Chromaos)
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include "ir3/ir3_shader.h"
#include "freedreno_vrs.h"
#include "tu_device.h"
#include "tu_shader.h"

namespace {

nir_def *
load_hw_const(nir_builder *b, unsigned vec4_idx, unsigned comp, unsigned ncomp)
{
   return nir_load_const_ir3(b, ncomp, 32, nir_imm_int(b, 0),
                             .base = vec4_idx * 4 + comp);
}

nir_def *
compute_local_invocation_index(nir_builder *b)
{
   const uint16_t *sz = b->shader->info.workgroup_size;
   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *lx = nir_channel(b, lid, 0);
   nir_def *idx = lx;

   if (sz[1] > 1 || b->shader->info.workgroup_size_variable) {
      nir_def *ly = nir_channel(b, lid, 1);
      idx = nir_iadd(b, idx, nir_imul_imm(b, ly, MAX2(sz[0], 1u)));
   }
   if (sz[2] > 1 || b->shader->info.workgroup_size_variable) {
      nir_def *lz = nir_channel(b, lid, 2);
      idx = nir_iadd(b, idx, nir_imul_imm(b, lz, MAX2(sz[0], 1u) * MAX2(sz[1], 1u)));
   }
   return idx;
}

nir_def *
compute_3d_wg_id(nir_builder *b, nir_def *linear_gid, nir_def *num_wg)
{
   nir_def *nx = nir_umax(b, nir_channel(b, num_wg, 0), nir_imm_int(b, 1));
   nir_def *ny = nir_umax(b, nir_channel(b, num_wg, 1), nir_imm_int(b, 1));

   nir_def *wg_x = nir_umod(b, linear_gid, nx);
   nir_def *tmp = nir_udiv(b, linear_gid, nx);
   nir_def *wg_y = nir_umod(b, tmp, ny);
   nir_def *wg_z = nir_udiv(b, tmp, ny);
   return nir_vec3(b, wg_x, wg_y, wg_z);
}

void
lower_common_task_mesh_sysvals(nir_shader *nir,
                               bool is_task,
                               nir_def *local_wg_in_chunk,
                               nir_instr *skip_wgid_instr)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct util_dynarray wgid_intrs;
   util_dynarray_init(&wgid_intrs, NULL);
   struct util_dynarray num_wg_intrs;
   util_dynarray_init(&num_wg_intrs, NULL);
   struct util_dynarray draw_id_intrs;
   util_dynarray_init(&draw_id_intrs, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_workgroup_id) {
            if (&intr->instr != skip_wgid_instr)
               util_dynarray_append(&wgid_intrs, intr);
         }
         else if (intr->intrinsic == nir_intrinsic_load_num_workgroups)
            util_dynarray_append(&num_wg_intrs, intr);
         else if (intr->intrinsic == nir_intrinsic_load_draw_id)
            util_dynarray_append(&draw_id_intrs, intr);
      }
   }

   nir_builder b = nir_builder_create(impl);

   auto get_num_wg = [&]() -> nir_def * {
      if (is_task) {
         return nir_vec3(&b,
                         load_hw_const(&b, 1, 2, 1),
                         load_hw_const(&b, 1, 3, 1),
                         load_hw_const(&b, 2, 0, 1));
      } else {
         return nir_vec3(&b,
                         load_hw_const(&b, 3, 3, 1),
                         load_hw_const(&b, 4, 0, 1),
                         load_hw_const(&b, 4, 1, 1));
      }
   };

   if (wgid_intrs.size > 0) {
      b.cursor = nir_after_def(local_wg_in_chunk);
      nir_def *chunk_idx = load_hw_const(&b, 0, 0, 1);
      nir_def *per_chunk = load_hw_const(&b, 0, 1, 1);
      nir_def *linear_gid = nir_iadd(&b, nir_imul(&b, chunk_idx, per_chunk),
                                     local_wg_in_chunk);
      nir_def *wg_id_3d = compute_3d_wg_id(&b, linear_gid, get_num_wg());

      util_dynarray_foreach(&wgid_intrs, nir_intrinsic_instr *, p) {
         nir_intrinsic_instr *intr = *p;
         nir_def_rewrite_uses(&intr->def, wg_id_3d);
         nir_instr_remove(&intr->instr);
      }
   }

   util_dynarray_foreach(&num_wg_intrs, nir_intrinsic_instr *, p) {
      nir_intrinsic_instr *intr = *p;
      b.cursor = nir_before_instr(&intr->instr);
      nir_def_rewrite_uses(&intr->def, get_num_wg());
      nir_instr_remove(&intr->instr);
   }

   util_dynarray_foreach(&draw_id_intrs, nir_intrinsic_instr *, p) {
      nir_intrinsic_instr *intr = *p;
      b.cursor = nir_before_instr(&intr->instr);
      /* DrawID for task/mesh indirect multi-draw is uploaded in IR3_DP_CS(work_dim). */
      nir_def_rewrite_uses(&intr->def, nir_load_work_dim(&b));
      nir_instr_remove(&intr->instr);
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_barrier)
            continue;
         nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
         if (modes & (nir_var_mem_task_payload | nir_var_shader_out)) {
            if (modes & (nir_var_mem_task_payload | (is_task ? 0 : nir_var_shader_out)))
               modes |= nir_var_mem_global;
            modes &= ~(nir_var_mem_task_payload | nir_var_shader_out);
            nir_intrinsic_set_memory_modes(intr, modes);
         }
      }
   }

   util_dynarray_fini(&wgid_intrs);
   util_dynarray_fini(&num_wg_intrs);
   util_dynarray_fini(&draw_id_intrs);
}

void
lower_task_payload_intrinsics(nir_shader *nir,
                              bool is_task,
                              uint32_t payload_stride,
                              nir_def *local_wg_in_chunk)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_before_impl(impl);

   nir_def *slot_base = nullptr;
   auto ensure_slot_base = [&]() -> nir_def * {
      if (slot_base)
         return slot_base;
      nir_builder entry = nir_builder_create(impl);
      entry.cursor = nir_after_def(local_wg_in_chunk);
      nir_def *payload_base = is_task
         ? nir_pack_64_2x32(&entry, load_hw_const(&entry, 1, 0, 2))
         : nir_pack_64_2x32(&entry, load_hw_const(&entry, 0, 2, 2));
      nir_def *slot_idx = is_task
         ? local_wg_in_chunk
         : load_hw_const(&entry, 3, 2, 1); /* c3.z = parent_task_in_chunk */
      nir_def *slot_off = nir_imul_imm(&entry, slot_idx, payload_stride);
      slot_base = nir_iadd(&entry, payload_base, nir_u2u64(&entry, slot_off));
      return slot_base;
   };

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_task_payload: {
            b.cursor = nir_before_instr(instr);
            nir_def *base64 = ensure_slot_base();
            nir_def *off32 = nir_iadd_imm(&b, intr->src[0].ssa,
                                          nir_intrinsic_base(intr));
            nir_def *val = nir_load_global_offset(
               &b, intr->def.num_components, intr->def.bit_size, base64, off32,
               .access = nir_intrinsic_access(intr),
               .align_mul = MAX2(intr->def.bit_size / 8, 1u));
            nir_def_rewrite_uses(&intr->def, val);
            nir_instr_remove(instr);
            break;
         }
         case nir_intrinsic_store_task_payload: {
            b.cursor = nir_before_instr(instr);
            nir_def *base64 = ensure_slot_base();
            nir_def *data = intr->src[0].ssa;
            nir_def *off32 = nir_iadd_imm(&b, intr->src[1].ssa,
                                          nir_intrinsic_base(intr));
            unsigned comp_bytes = MAX2(data->bit_size / 8, 1u);
            unsigned wmask = nir_intrinsic_write_mask(intr);
            if (wmask == BITFIELD_MASK(data->num_components)) {
               nir_store_global_offset(&b, data, base64, off32,
                                       .access = nir_intrinsic_access(intr),
                                       .align_mul = comp_bytes);
            } else {
               u_foreach_bit(c, wmask) {
                  nir_store_global_offset(
                     &b, nir_channel(&b, data, c), base64,
                     nir_iadd_imm(&b, off32, c * comp_bytes),
                     .access = nir_intrinsic_access(intr),
                     .align_mul = comp_bytes);
               }
            }
            nir_instr_remove(instr);
            break;
         }
         case nir_intrinsic_task_payload_atomic: {
            b.cursor = nir_before_instr(instr);
            nir_def *base64 = ensure_slot_base();
            nir_def *off32 = nir_iadd_imm(&b, intr->src[0].ssa,
                                          nir_intrinsic_base(intr));
            nir_def *addr = nir_iadd(&b, base64, nir_u2u64(&b, off32));
            nir_def *res = nir_global_atomic(
               &b, intr->def.bit_size, addr, intr->src[1].ssa,
               .access = nir_intrinsic_access(intr),
               .atomic_op = nir_intrinsic_atomic_op(intr));
            nir_def_rewrite_uses(&intr->def, res);
            nir_instr_remove(instr);
            break;
         }
         case nir_intrinsic_task_payload_atomic_swap: {
            b.cursor = nir_before_instr(instr);
            nir_def *base64 = ensure_slot_base();
            nir_def *off32 = nir_iadd_imm(&b, intr->src[0].ssa,
                                          nir_intrinsic_base(intr));
            nir_def *addr = nir_iadd(&b, base64, nir_u2u64(&b, off32));
            nir_def *res = nir_global_atomic_swap(
               &b, intr->def.bit_size, addr,
               intr->src[1].ssa, intr->src[2].ssa,
               .access = nir_intrinsic_access(intr),
               .atomic_op = nir_intrinsic_atomic_op(intr));
            nir_def_rewrite_uses(&intr->def, res);
            nir_instr_remove(instr);
            break;
         }
         default:
            break;
         }
      }
   }
}

void
lower_task_shader(nir_shader *nir, struct tu_shader *shader)
{
   uint32_t payload_stride = align(nir->info.task_payload_size, 16);
   shader->task.payload_size = payload_stride;
   shader->task.local_size[0] = nir->info.workgroup_size[0];
   shader->task.local_size[1] = nir->info.workgroup_size[1];
   shader->task.local_size[2] = nir->info.workgroup_size[2];

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder entry = nir_builder_create(impl);
   entry.cursor = nir_before_impl(impl);
   nir_def *raw_wgid = nir_load_workgroup_id(&entry);
   nir_def *local_tid = nir_channel(&entry, raw_wgid, 0);
   auto get_local_tid = [&]() -> nir_def * { return local_tid; };

   lower_common_task_mesh_sysvals(nir, true, local_tid,
                                  &nir_def_as_intrinsic(raw_wgid)->instr);

   if (payload_stride > 0)
      lower_task_payload_intrinsics(nir, true, payload_stride, local_tid);

   {
      nir_builder zb = nir_builder_create(impl);
      zb.cursor = nir_after_def(local_tid);
      nir_def *lidx0 = nir_ieq_imm(&zb, compute_local_invocation_index(&zb), 0);
      nir_if *znif = nir_push_if(&zb, lidx0);
      {
         nir_def *mc_base0 = nir_pack_64_2x32(&zb, load_hw_const(&zb, 0, 2, 2));
         nir_def *mc_off0 = nir_imul_imm(&zb, get_local_tid(), 24);
         nir_store_global_offset(
            &zb, nir_imm_zero(&zb, 4, 32), mc_base0, mc_off0, .align_mul = 4);
         nir_store_global_offset(
            &zb, nir_imm_zero(&zb, 2, 32), mc_base0,
            nir_iadd_imm(&zb, mc_off0, 16), .align_mul = 4);
      }
      nir_pop_if(&zb, znif);
   }

   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_safe(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_launch_mesh_workgroups)
            continue;

         b.cursor = nir_before_instr(instr);
         nir_barrier(&b,
                     .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_global);

         nir_def *lidx = compute_local_invocation_index(&b);
         nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, lidx, 0));
         {
            nir_def *dims = intr->src[0].ssa;
            nir_def *nx = nir_channel(&b, dims, 0);
            nir_def *ny = nir_channel(&b, dims, 1);
            nir_def *nz = nir_channel(&b, dims, 2);

            nir_def *any_zero = nir_ior(&b, nir_ieq_imm(&b, nx, 0),
                                        nir_ior(&b, nir_ieq_imm(&b, ny, 0),
                                                nir_ieq_imm(&b, nz, 0)));
            nir_def *total = nir_bcsel(
               &b, any_zero, nir_imm_int(&b, 0),
               nir_imul(&b, nx, nir_imul(&b, ny, nz)));
            nir_def *nxm1 = nir_iand_imm(&b, nir_iadd_imm(&b, nx, -1), 0xffff);
            nir_def *nym1 = nir_iand_imm(&b, nir_iadd_imm(&b, ny, -1), 0xffff);
            nir_def *nzm1 = nir_iand_imm(&b, nir_iadd_imm(&b, nz, -1), 0xffff);
            nir_def *dw1 = nir_bcsel(
               &b, any_zero, nir_imm_int(&b, 0),
               nir_ior(&b, nxm1, nir_ishl_imm(&b, nym1, 16)));
            nir_def *dw2 = nir_bcsel(&b, any_zero, nir_imm_int(&b, 0), nzm1);

            nir_def *mc_base = nir_pack_64_2x32(&b, load_hw_const(&b, 0, 2, 2));
            nir_def *mc_off = nir_imul_imm(&b, get_local_tid(), 24);
            nir_store_global_offset(
               &b, nir_vec4(&b, total, dw1, dw2, nir_imm_int(&b, 0)),
               mc_base, mc_off, .align_mul = 4);
            nir_store_global_offset(
               &b, nir_imm_zero(&b, 2, 32),
               mc_base, nir_iadd_imm(&b, mc_off, 16), .align_mul = 4);
         }
         nir_pop_if(&b, nif);

         nir_instr_remove(instr);
      }
   }

   nir_index_ssa_defs(impl);
   nir_progress(true, impl, nir_metadata_none);
   nir->info.io_lowered = true;
}

struct mesh_slot_meta {
   bool used;
   bool per_primitive;
   uint8_t slot;
   uint8_t compmask;
   uint8_t components;
   uint8_t num_slots;
   uint8_t byte_offset;
   bool multi_slot;
   bool has_fs_pp_override;
};

struct mesh_var_range {
   bool used;
   bool per_primitive;
   uint8_t base_slot;
   uint8_t num_slots;
   uint8_t base_attr_idx;
};

nir_def *
convert_to_32bit_for_mesh_out(nir_builder *b, nir_def *val, nir_alu_type src_type)
{
   if (val->bit_size == 32)
      return val;
   if (val->bit_size == 1)
      return nir_b2i32(b, val);

   nir_alu_type base = nir_alu_type_get_base_type(src_type);
   if (val->bit_size == 16 && base == nir_type_float)
      return nir_f2f32(b, val);
   if (base == nir_type_int)
      return nir_i2i32(b, val);
   return nir_u2u32(b, val);
}

nir_def *
convert_from_32bit_for_mesh_load(nir_builder *b, nir_def *val,
                                 unsigned bit_size, nir_alu_type dst_type)
{
   if (bit_size == 32)
      return val;
   if (bit_size == 1)
      return nir_i2b(b, val);

   nir_alu_type base = nir_alu_type_get_base_type(dst_type);
   if (bit_size == 16 && base == nir_type_float)
      return nir_f2f16(b, val);
   if (bit_size == 16 && base == nir_type_int)
      return nir_i2i16(b, val);
   if (bit_size == 16)
      return nir_u2u16(b, val);
   if (bit_size == 8 && base == nir_type_int)
      return nir_i2i8(b, val);
   return nir_u2u8(b, val);
}

void
emit_masked_store_32bit(nir_builder *b, nir_def *val32, nir_def *base64,
                        nir_def *elem_byte_off, unsigned start_comp,
                        unsigned write_mask)
{
   unsigned mask = write_mask;
   while (mask) {
      unsigned first = ffs(mask) - 1;
      unsigned run = 0;
      while ((first + run) < val32->num_components &&
             (mask & BITFIELD_BIT(first + run))) {
         mask &= ~BITFIELD_BIT(first + run);
         run++;
      }
      nir_def *slice = nir_channels(b, val32, BITFIELD_MASK(run) << first);
      nir_def *off = nir_iadd_imm(b, elem_byte_off, (start_comp + first) * 4);
      nir_store_global_offset(b, slice, base64, off, .align_mul = 4);
   }
}

static bool
tu_nir_lower_mesh_multiview(nir_shader *nir)
{
   if (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_LAYER))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_per_primitive_output &&
             intr->intrinsic != nir_intrinsic_store_output)
            continue;

         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         if (sem.location != VARYING_SLOT_PRIMITIVE_INDICES)
            continue;

         if (nir_intrinsic_component(intr) != 0 ||
             !(nir_intrinsic_write_mask(intr) & 0x1))
            continue;

         b.cursor = nir_before_instr(instr);
         nir_def *arr_idx = intr->intrinsic == nir_intrinsic_store_per_primitive_output
                               ? intr->src[1].ssa
                               : nir_imm_int(&b, 0);
         nir_def *view_idx = nir_load_view_index(&b);
         nir_store_per_primitive_output(
            &b, view_idx, arr_idx, nir_imm_int(&b, 0),
            .base = 0,
            .write_mask = 0x1,
            .component = 0,
            .src_type = nir_type_int32,
            .io_semantics = {
               .location = VARYING_SLOT_LAYER,
               .num_slots = 1,
            });
         progress = true;
      }
   }

   if (progress) {
      nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_LAYER);
      nir->info.per_primitive_outputs |= BITFIELD64_BIT(VARYING_SLOT_LAYER);
      nir_progress(true, impl, nir_metadata_control_flow);
   }

   return progress;
}

void
lower_mesh_shader(nir_shader *nir,
                  struct tu_device *dev,
                  struct tu_shader *shader,
                  const struct tu_shader_key *key)
{
   unsigned prim_type = nir->info.mesh.primitive_type;
   if (prim_type != MESA_PRIM_POINTS && prim_type != MESA_PRIM_LINES)
      prim_type = MESA_PRIM_TRIANGLES;

   /* On A8xx, POINTS mesh shaders route SIV outputs (gl_Layer, gl_ViewportIndex,
    * gl_PrimitiveShadingRateEXT) through PV (VBE -> VFD -> VPC_VS_SIV_CNTL)
    * with VPC_MESH_CNTL.meshshaderen disabled, preserving VPC_VS_CNTL.psizeloc.
    */
   bool pt_pv_siv = (prim_type == MESA_PRIM_POINTS);

   unsigned max_verts = nir->info.mesh.max_vertices_out;
   unsigned max_prims = nir->info.mesh.max_primitives_out;

   shader->mesh.prim_type = prim_type;
   shader->mesh.max_vertices_out = max_verts;
   shader->mesh.max_primitives_out = max_prims;
   shader->mesh.local_size[0] = nir->info.workgroup_size[0];
   shader->mesh.local_size[1] = nir->info.workgroup_size[1];
   shader->mesh.local_size[2] = nir->info.workgroup_size[2];
   shader->mesh.pos_attr = -1;
   shader->mesh.psiz_attr = -1;
   shader->mesh.layer_attr = -1;
   shader->mesh.prim_id_attr = -1;
   shader->mesh.viewport_attr = -1;
   shader->mesh.shading_rate_attr = -1;
   shader->mesh.writes_shading_rate = false;
   shader->mesh.clip_dist_mask = BITFIELD_MASK(nir->info.clip_distance_array_size);
   shader->mesh.cull_dist_mask =
      BITFIELD_MASK(nir->info.cull_distance_array_size) << nir->info.clip_distance_array_size;
   shader->mesh.writes_clip_dist =
      (shader->mesh.clip_dist_mask | shader->mesh.cull_dist_mask) != 0;

   uint32_t payload_stride = align(nir->info.task_payload_size, 16);
   shader->mesh.payload_size = payload_stride;

   /* Record shader_out variable shapes before nir_lower_io runs. */
   struct mesh_slot_meta pv_slots[NUM_TOTAL_VARYING_SLOTS] = {};
   struct mesh_slot_meta pp_slots[NUM_TOTAL_VARYING_SLOTS] = {};
   struct mesh_var_range var_ranges_pv[NUM_TOTAL_VARYING_SLOTS] = {};
   struct mesh_var_range var_ranges_pp[NUM_TOTAL_VARYING_SLOTS] = {};

   nir_foreach_shader_out_variable(var, nir) {
      unsigned loc = var->data.location;
      if (loc >= NUM_TOTAL_VARYING_SLOTS)
         continue;
      if (loc == VARYING_SLOT_PRIMITIVE_INDICES ||
          loc == VARYING_SLOT_CULL_PRIMITIVE ||
          loc == VARYING_SLOT_PRIMITIVE_COUNT)
         continue;
      if (!pt_pv_siv &&
          (loc == VARYING_SLOT_LAYER ||
           loc == VARYING_SLOT_VIEWPORT ||
           loc == VARYING_SLOT_PRIMITIVE_SHADING_RATE))
         continue;

      const struct glsl_type *elem = glsl_get_array_element(var->type);
      if (!elem)
         elem = var->type;

      unsigned slots = 1;
      unsigned comps = 4;
      bool compact = var->data.compact;
      if (compact) {
         slots = DIV_ROUND_UP(var->data.location_frac + glsl_get_length(elem), 4);
      } else {
         slots = ir3_glsl_type_size(elem, false);
         if (glsl_type_is_vector_or_scalar(elem))
            comps = glsl_get_vector_elements(elem);
      }
      slots = MAX2(slots, 1u);

      bool is_pp =
         (pt_pv_siv && (loc == VARYING_SLOT_LAYER ||
                        loc == VARYING_SLOT_VIEWPORT ||
                        loc == VARYING_SLOT_PRIMITIVE_SHADING_RATE))
            ? false
            : var->data.per_primitive;
      struct mesh_var_range *vr = is_pp ? &var_ranges_pp[loc] : &var_ranges_pv[loc];
      vr->per_primitive = is_pp;
      vr->base_slot = loc;
      vr->num_slots = MAX2(vr->num_slots, slots);

      struct mesh_slot_meta *tbl = is_pp ? pp_slots : pv_slots;
      for (unsigned s = 0; s < slots && loc + s < NUM_TOTAL_VARYING_SLOTS; s++) {
         tbl[loc + s].slot = loc + s;
         tbl[loc + s].per_primitive = is_pp;
         tbl[loc + s].multi_slot |= (slots > 1);
         if (slots == 1 && glsl_type_is_vector_or_scalar(elem)) {
            uint8_t mask = BITFIELD_MASK(comps) << var->data.location_frac;
            tbl[loc + s].compmask |= mask;
            tbl[loc + s].components = MAX2(tbl[loc + s].components,
                                           util_last_bit(tbl[loc + s].compmask));
         } else {
            tbl[loc + s].compmask = 0xf;
            tbl[loc + s].components = 4;
         }
      }
   }

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_out, ir3_glsl_type_size,
            nir_lower_io_lower_64bit_to_32);

   if (key && key->multiview_mask &&
       !(nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_LAYER))) {
      NIR_PASS(_, nir, tu_nir_lower_mesh_multiview);
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool has_set_counts = false;
   bool uses_cull = false;
   bool uses_payload = false;
   bool writes_layer = false;
   bool writes_viewport = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_task_payload:
            uses_payload = true;
            break;
         case nir_intrinsic_set_vertex_and_primitive_count:
            has_set_counts = true;
            break;
         case nir_intrinsic_store_per_vertex_output:
         case nir_intrinsic_load_per_vertex_output:
         case nir_intrinsic_store_per_primitive_output:
         case nir_intrinsic_load_per_primitive_output:
         case nir_intrinsic_store_output:
         case nir_intrinsic_load_output: {
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (sem.location == VARYING_SLOT_CULL_PRIMITIVE) {
               uses_cull = true;
               break;
            }
            if (sem.location == VARYING_SLOT_LAYER) {
               writes_layer = true;
               if (!pt_pv_siv)
                  break;
            }
            if (sem.location == VARYING_SLOT_VIEWPORT) {
               writes_viewport = true;
               if (!pt_pv_siv)
                  break;
            }
            if (sem.location == VARYING_SLOT_PRIMITIVE_SHADING_RATE) {
               shader->mesh.writes_shading_rate = true;
               if (!pt_pv_siv)
                  break;
            }
            if (sem.location == VARYING_SLOT_PRIMITIVE_INDICES)
               break;
            bool is_pp =
               (pt_pv_siv && (sem.location == VARYING_SLOT_LAYER ||
                              sem.location == VARYING_SLOT_VIEWPORT ||
                              sem.location == VARYING_SLOT_PRIMITIVE_SHADING_RATE))
                  ? false
                  : (intr->intrinsic == nir_intrinsic_store_per_primitive_output ||
                     intr->intrinsic == nir_intrinsic_load_per_primitive_output);
            struct mesh_var_range *vr =
               is_pp ? &var_ranges_pp[sem.location] : &var_ranges_pv[sem.location];
            struct mesh_slot_meta *tbl = is_pp ? pp_slots : pv_slots;
            nir_src *off_src = nir_get_io_offset_src(intr);
            if (nir_src_is_const(*off_src)) {
               unsigned slot = sem.location + nir_src_as_uint(*off_src);
               if (slot < NUM_TOTAL_VARYING_SLOTS) {
                  tbl[slot].used = true;
                  tbl[slot].slot = slot;
                  tbl[slot].per_primitive = is_pp;
                  unsigned comp = nir_intrinsic_component(intr);
                  unsigned mask = nir_intrinsic_has_write_mask(intr)
                     ? nir_intrinsic_write_mask(intr)
                     : BITFIELD_MASK(intr->def.num_components);
                  tbl[slot].compmask |= (mask << comp) & 0xf;
                  tbl[slot].components = MAX2(tbl[slot].components,
                                              util_last_bit(tbl[slot].compmask));
               }
            } else {
               vr->used = true;
               vr->base_slot = sem.location;
               vr->num_slots = MAX2(vr->num_slots, MAX2(sem.num_slots, 1u));
               for (unsigned s = 0; s < vr->num_slots &&
                                    sem.location + s < NUM_TOTAL_VARYING_SLOTS; s++) {
                  tbl[sem.location + s].used = true;
                  tbl[sem.location + s].slot = sem.location + s;
                  tbl[sem.location + s].per_primitive = is_pp;
                  tbl[sem.location + s].multi_slot = true;
                  tbl[sem.location + s].compmask = 0xf;
                  tbl[sem.location + s].components = 4;
               }
            }
            break;
         }
         default:
            break;
         }
      }
   }

   shader->mesh.uses_task_payload = uses_payload;
   shader->mesh.writes_cull_primitive = uses_cull;
   shader->mesh.vis_stride =
      uses_cull ? align(DIV_ROUND_UP(MAX2(max_prims, 1u), 32) * 4, 4) : 0;

   /* Pack PV slots into VBE (VARYING_BASE). Put VARYING_SLOT_POS first at +0. */
   uint32_t vtx_bytes = 0;
   auto add_pv_slot = [&](unsigned slot) {
      if (!pv_slots[slot].used || shader->mesh.pv_count >= ARRAY_SIZE(shader->mesh.pv))
         return;
      struct mesh_slot_meta *m = &pv_slots[slot];
      if (m->components == 0)
         m->components = 4;
      if (m->multi_slot)
         m->components = 4;
      m->byte_offset = vtx_bytes;
      vtx_bytes += m->components * 4;

      uint8_t idx = shader->mesh.pv_count++;
      shader->mesh.pv[idx] = {
         .slot = static_cast<uint8_t>(slot),
         .compmask = m->compmask ? m->compmask : static_cast<uint8_t>(BITFIELD_MASK(m->components)),
         .byte_offset = m->byte_offset,
         .components = m->components,
      };
      if (slot == VARYING_SLOT_POS)
         shader->mesh.pos_attr = idx;
      else if (slot == VARYING_SLOT_PSIZ)
         shader->mesh.psiz_attr = idx;
      else if (slot == VARYING_SLOT_PRIMITIVE_SHADING_RATE)
         shader->mesh.writes_shading_rate = true;
   };

   if (pv_slots[VARYING_SLOT_POS].used)
      add_pv_slot(VARYING_SLOT_POS);
   for (unsigned s = 0; s < NUM_TOTAL_VARYING_SLOTS; s++) {
      if (s != VARYING_SLOT_POS && pv_slots[s].used)
         add_pv_slot(s);
   }
   /* A8xx AQE advances VBE per mesh by max_vertices_out * VFD_VERTEX_BUFFER_STRIDE,
    * so align vertex_stride to 16B and make vbe_mesh_stride exact with no tail gap. */
   shader->mesh.vertex_stride = vtx_bytes > 0 ? align(vtx_bytes, 16) : 0;

   /* Pack PP slots into SPV (PRIMITIVE_VARYING_BASE).
    * When key->mesh_pp.pp_count > 0, custom per-primitive attributes match FS
    * PA inloc offsets directly. gl_Layer / gl_ViewportIndex use the HW SIV
    * slot in the index buffer rather than SPV.
    */
   bool fs_has_primid = false;
   uint32_t primid_comp = 0;
   for (unsigned k = 0; k < key->mesh_pp.pp_count; k++) {
      if (key->mesh_pp.pp[k].slot == VARYING_SLOT_PRIMITIVE_ID) {
         fs_has_primid = true;
         primid_comp = MAX2(key->mesh_pp.pp[k].components, 1u);
         break;
      }
   }
   bool ms_writes_primid = pp_slots[VARYING_SLOT_PRIMITIVE_ID].used;
   uint32_t off_shift = (fs_has_primid && !ms_writes_primid) ? primid_comp : 0;

   uint32_t pp_dwords = 0;
   for (unsigned k = 0; k < key->mesh_pp.pp_count; k++) {
      uint8_t slot = key->mesh_pp.pp[k].slot;
      if (slot >= NUM_TOTAL_VARYING_SLOTS ||
          slot == VARYING_SLOT_LAYER ||
          slot == VARYING_SLOT_VIEWPORT ||
          slot == VARYING_SLOT_PRIMITIVE_SHADING_RATE)
         continue;
      if (slot == VARYING_SLOT_PRIMITIVE_ID && !ms_writes_primid)
         continue;
      if (shader->mesh.pp_count >= ARRAY_SIZE(shader->mesh.pp))
         break;

      uint32_t eff_off =
         key->mesh_pp.pp[k].offset >= off_shift ? key->mesh_pp.pp[k].offset - off_shift : 0;
      struct mesh_slot_meta *m = &pp_slots[slot];
      m->has_fs_pp_override = true;
      m->byte_offset = eff_off * 4;
      m->components = MAX2(key->mesh_pp.pp[k].components, 1u);
      pp_dwords = MAX2(pp_dwords, eff_off + m->components);

      if (m->used) {
         uint8_t idx = shader->mesh.pp_count++;
         shader->mesh.pp[idx] = {
            .slot = slot,
            .compmask = m->compmask ? m->compmask : static_cast<uint8_t>(BITFIELD_MASK(m->components)),
            .byte_offset = m->byte_offset,
            .components = m->components,
         };
         if (slot == VARYING_SLOT_PRIMITIVE_ID)
            shader->mesh.prim_id_attr = idx;
         else if (slot == VARYING_SLOT_PRIMITIVE_SHADING_RATE) {
            shader->mesh.shading_rate_attr = idx;
            shader->mesh.writes_shading_rate = true;
         }
      }
   }

   for (unsigned s = 0; s < NUM_TOTAL_VARYING_SLOTS; s++) {
      if (!pp_slots[s].used || pp_slots[s].has_fs_pp_override)
         continue;
      if (s == VARYING_SLOT_LAYER ||
          s == VARYING_SLOT_VIEWPORT ||
          s == VARYING_SLOT_PRIMITIVE_SHADING_RATE)
         continue;
      if (shader->mesh.pp_count >= ARRAY_SIZE(shader->mesh.pp))
         break;
      struct mesh_slot_meta *m = &pp_slots[s];
      if (m->components == 0)
         m->components = 4;
      if (m->multi_slot)
         m->components = 4;
      m->byte_offset = pp_dwords * 4;
      pp_dwords += m->components;

      uint8_t idx = shader->mesh.pp_count++;
      shader->mesh.pp[idx] = {
         .slot = static_cast<uint8_t>(s),
         .compmask = m->compmask ? m->compmask : static_cast<uint8_t>(BITFIELD_MASK(m->components)),
         .byte_offset = m->byte_offset,
         .components = m->components,
      };
      if (s == VARYING_SLOT_PRIMITIVE_ID)
         shader->mesh.prim_id_attr = idx;
      else if (s == VARYING_SLOT_PRIMITIVE_SHADING_RATE) {
         shader->mesh.shading_rate_attr = idx;
         shader->mesh.writes_shading_rate = true;
      }
   }
   /* A8xx VPC_PA_CNTL drops the trailing partial vec4 unless 16B/4-dword aligned. */
   if (pp_dwords > 0)
      pp_dwords = align(pp_dwords, 4);
   shader->mesh.pp_dwords = pp_dwords;
   if (writes_layer)
      shader->mesh.layer_attr = 0;
   if (writes_viewport)
      shader->mesh.viewport_attr = 0;

   bool has_siv = writes_layer || writes_viewport || shader->mesh.writes_shading_rate;
   bool supports_idx_siv =
      (prim_type == MESA_PRIM_TRIANGLES || prim_type == MESA_PRIM_LINES);
   uint32_t siv_off = (prim_type == MESA_PRIM_TRIANGLES) ? 6 : 4;
   uint32_t idx_prim_bytes =
      prim_type == MESA_PRIM_TRIANGLES ? 8 :
      (prim_type == MESA_PRIM_LINES ? 6 : 2);
   uint32_t index_mesh_stride = align(MAX2(max_prims, 1u) * idx_prim_bytes, 16);
   uint32_t vbe_mesh_stride =
      shader->mesh.vertex_stride > 0 ? MAX2(max_verts, 1u) * shader->mesh.vertex_stride : 0;
   uint32_t spv_mesh_stride =
      pp_dwords > 0 ? align(MAX2(max_prims, 1u) * pp_dwords * 4, 16) : 0;

   /* Entry-block setup for local_mesh_in_chunk (r48.x) and MESH_VIS init. */
   nir_builder eb = nir_builder_create(impl);
   eb.cursor = nir_before_impl(impl);
   nir_def *raw_wgid = nir_load_workgroup_id(&eb);
   nir_def *local_mid = nir_channel(&eb, raw_wgid, 0);
   auto get_local_mid = [&]() -> nir_def * { return local_mid; };

   lower_common_task_mesh_sysvals(nir, false, local_mid,
                                  &nir_def_as_intrinsic(raw_wgid)->instr);

   if (uses_payload && payload_stride > 0)
      lower_task_payload_intrinsics(nir, false, payload_stride, local_mid);

   unsigned wg_size = MAX2(nir->info.workgroup_size[0], 1u) *
                      MAX2(nir->info.workgroup_size[1], 1u) *
                      MAX2(nir->info.workgroup_size[2], 1u);
   bool need_entry_barrier = false;

   if (uses_cull) {
      eb.cursor = nir_after_def(local_mid);
      nir_def *vis_base = nir_pack_64_2x32(&eb, load_hw_const(&eb, 3, 0, 2));
      nir_def *vis_wg_base = nir_iadd(
         &eb, vis_base,
         nir_u2u64(&eb, nir_imul_imm(&eb, get_local_mid(), shader->mesh.vis_stride)));
      unsigned vis_words = shader->mesh.vis_stride / 4;
      nir_def *lidx = compute_local_invocation_index(&eb);
      for (unsigned iter = 0; iter < DIV_ROUND_UP(vis_words, wg_size); iter++) {
         nir_def *word_idx = nir_iadd_imm(&eb, lidx, iter * wg_size);
         nir_if *nif = nir_push_if(&eb, nir_ult_imm(&eb, word_idx, vis_words));
         {
            nir_store_global_offset(&eb, nir_imm_int(&eb, ~0u),
                                    vis_wg_base, nir_imul_imm(&eb, word_idx, 4),
                                    .align_mul = 4);
         }
         nir_pop_if(&eb, nif);
      }
      need_entry_barrier = true;
   }

   if (has_siv && supports_idx_siv && max_prims > 0) {
      eb.cursor = nir_after_def(local_mid);
      nir_def *idx_base = nir_pack_64_2x32(&eb, load_hw_const(&eb, 2, 0, 2));
      nir_def *idx_wg_base = nir_iadd(
         &eb, idx_base,
         nir_u2u64(&eb, nir_imul_imm(&eb, get_local_mid(), index_mesh_stride)));
      nir_def *lidx = compute_local_invocation_index(&eb);
      if (DIV_ROUND_UP(max_prims, wg_size) <= 8) {
         for (unsigned iter = 0; iter < DIV_ROUND_UP(max_prims, wg_size); iter++) {
            nir_def *p = nir_iadd_imm(&eb, lidx, iter * wg_size);
            nir_if *nif = nir_push_if(&eb, nir_ult_imm(&eb, p, max_prims));
            {
               nir_def *siv_byte_off =
                  nir_iadd_imm(&eb, nir_imul_imm(&eb, p, idx_prim_bytes), siv_off);
               nir_store_global_offset(&eb, nir_imm_intN_t(&eb, 0, 16),
                                       idx_wg_base, siv_byte_off, .align_mul = 2);
            }
            nir_pop_if(&eb, nif);
         }
      } else {
         nir_loop *loop = nir_push_loop(&eb);
         nir_block *preheader = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
         nir_phi_instr *phi = nir_phi_instr_create(nir);
         nir_def_init(&phi->instr, &phi->def, 1, 32);
         nir_builder_instr_insert(&eb, &phi->instr);
         nir_def *p = &phi->def;
         nir_break_if(&eb, nir_uge_imm(&eb, p, max_prims));
         nir_def *siv_byte_off =
            nir_iadd_imm(&eb, nir_imul_imm(&eb, p, idx_prim_bytes), siv_off);
         nir_store_global_offset(&eb, nir_imm_intN_t(&eb, 0, 16),
                                 idx_wg_base, siv_byte_off, .align_mul = 2);
         nir_def *next_p = nir_iadd_imm(&eb, p, wg_size);
         nir_block *cont_blk = nir_cursor_current_block(eb.cursor);
         nir_phi_instr_add_src(phi, preheader, lidx);
         nir_phi_instr_add_src(phi, cont_blk, next_p);
         nir_pop_loop(&eb, loop);
      }
      need_entry_barrier = true;
   }

   if (need_entry_barrier) {
      nir_barrier(&eb,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_global);
   }

   if (!has_set_counts) {
      eb.cursor = nir_after_def(local_mid);
      nir_def *lidx = compute_local_invocation_index(&eb);
      nir_if *nif = nir_push_if(&eb, nir_ieq_imm(&eb, lidx, 0));
      {
         nir_def *cnt_base = nir_pack_64_2x32(&eb, load_hw_const(&eb, 2, 2, 2));
         nir_store_global_offset(&eb, nir_imm_int(&eb, 0), cnt_base,
                                 nir_imul_imm(&eb, get_local_mid(), 4),
                                 .align_mul = 4);
      }
      nir_pop_if(&eb, nif);
   }

   nir_builder b = nir_builder_create(impl);
   auto get_elem_offset = [&](const struct mesh_slot_meta *tbl,
                              const struct mesh_var_range *vr,
                              unsigned base_slot, nir_src *off_src,
                              unsigned stride_bytes, nir_def *arr_idx) -> nir_def * {
      nir_def *attr_off;
      if (nir_src_is_const(*off_src)) {
         unsigned s = base_slot + nir_src_as_uint(*off_src);
         unsigned bo = (s < NUM_TOTAL_VARYING_SLOTS) ? tbl[s].byte_offset : 0;
         attr_off = nir_imm_int(&b, bo);
      } else {
         unsigned base_bo = (vr->base_slot < NUM_TOTAL_VARYING_SLOTS)
            ? tbl[vr->base_slot].byte_offset : 0;
         attr_off = nir_iadd_imm(&b, nir_imul_imm(&b, off_src->ssa, 16), base_bo);
      }
      return nir_iadd(&b, nir_imul_imm(&b, arr_idx, stride_bytes), attr_off);
   };

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_set_vertex_and_primitive_count: {
            b.cursor = nir_before_instr(instr);
            nir_def *lidx = compute_local_invocation_index(&b);
            nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, lidx, 0));
            {
               nir_def *prim_cnt = nir_umin(&b, intr->src[1].ssa,
                                            nir_imm_int(&b, max_prims));
               nir_def *cnt_base = nir_pack_64_2x32(&b, load_hw_const(&b, 2, 2, 2));
               nir_store_global_offset(&b, prim_cnt, cnt_base,
                                       nir_imul_imm(&b, get_local_mid(), 4),
                                       .align_mul = 4);
            }
            nir_pop_if(&b, nif);
            nir_instr_remove(instr);
            break;
         }
         case nir_intrinsic_store_per_vertex_output:
         case nir_intrinsic_store_per_primitive_output: {
            b.cursor = nir_before_instr(instr);
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            nir_def *data = intr->src[0].ssa;
            nir_def *arr_idx = intr->src[1].ssa;
            nir_src *off_src = nir_get_io_offset_src(intr);
            unsigned comp = nir_intrinsic_component(intr);
            unsigned wmask = nir_intrinsic_write_mask(intr);

            if (sem.location == VARYING_SLOT_PRIMITIVE_INDICES) {
               nir_def *idx_base = nir_pack_64_2x32(&b, load_hw_const(&b, 2, 0, 2));
               nir_def *wg_base = nir_iadd(
                  &b, idx_base,
                  nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), index_mesh_stride)));
               nir_def *prim_off = nir_imul_imm(&b, arr_idx, idx_prim_bytes);

               if (prim_type == MESA_PRIM_TRIANGLES && wmask == 0x7 && comp == 0 &&
                   data->num_components >= 3) {
                  nir_def *v0 = nir_iand_imm(&b, nir_u2u32(&b, nir_channel(&b, data, 0)), 0xffff);
                  nir_def *v1 = nir_iand_imm(&b, nir_u2u32(&b, nir_channel(&b, data, 1)), 0xffff);
                  nir_def *v2 = nir_iand_imm(&b, nir_u2u32(&b, nir_channel(&b, data, 2)), 0xffff);
                  nir_def *w0 = nir_ior(&b, v0, nir_ishl_imm(&b, v1, 16));
                  if (has_siv) {
                     nir_store_global_offset(&b, w0, wg_base, prim_off, .align_mul = 4);
                     nir_store_global_offset(&b, nir_u2u16(&b, v2), wg_base,
                                             nir_iadd_imm(&b, prim_off, 4),
                                             .align_mul = 2);
                  } else {
                     nir_store_global_offset(&b, nir_vec2(&b, w0, v2), wg_base, prim_off,
                                             .align_mul = 4);
                  }
               } else if (prim_type == MESA_PRIM_LINES && wmask == 0x3 && comp == 0 &&
                          data->num_components >= 2) {
                  nir_def *v0 = nir_iand_imm(&b, nir_u2u32(&b, nir_channel(&b, data, 0)), 0xffff);
                  nir_def *v1 = nir_iand_imm(&b, nir_u2u32(&b, nir_channel(&b, data, 1)), 0xffff);
                  nir_store_global_offset(&b, nir_ior(&b, v0, nir_ishl_imm(&b, v1, 16)),
                                          wg_base, prim_off, .align_mul = 4);
                  if (!has_siv) {
                     nir_store_global_offset(&b, nir_imm_intN_t(&b, 0, 16), wg_base,
                                             nir_iadd_imm(&b, prim_off, 4),
                                             .align_mul = 2);
                  }
               } else {
                  u_foreach_bit(c, wmask) {
                     unsigned ic = comp + c;
                     if (ic >= mesa_vertices_per_prim(static_cast<enum mesa_prim>(prim_type)))
                        continue;
                     nir_def *v16 = nir_u2u16(&b, nir_channel(&b, data, c));
                     nir_store_global_offset(&b, v16, wg_base,
                                             nir_iadd_imm(&b, prim_off, ic * 2),
                                             .align_mul = 2);
                  }
                  if (prim_type == MESA_PRIM_TRIANGLES && !has_siv) {
                     nir_store_global_offset(&b, nir_imm_intN_t(&b, 0, 16), wg_base,
                                             nir_iadd_imm(&b, prim_off, 6),
                                             .align_mul = 2);
                  } else if (prim_type == MESA_PRIM_LINES && !has_siv) {
                     nir_store_global_offset(&b, nir_imm_intN_t(&b, 0, 16), wg_base,
                                             nir_iadd_imm(&b, prim_off, 4),
                                             .align_mul = 2);
                  }
               }
               nir_instr_remove(instr);
               break;
            }

            if (sem.location == VARYING_SLOT_CULL_PRIMITIVE) {
               nir_def *vis_base = nir_pack_64_2x32(&b, load_hw_const(&b, 3, 0, 2));
               nir_def *wg_base = nir_iadd(
                  &b, vis_base,
                  nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), shader->mesh.vis_stride)));
               nir_def *word_off = nir_imul_imm(&b, nir_ushr_imm(&b, arr_idx, 5), 4);
               nir_def *addr = nir_iadd(&b, wg_base, nir_u2u64(&b, word_off));
               nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1),
                                       nir_iand_imm(&b, arr_idx, 31));
               nir_def *cull = data->bit_size == 1 ? data : nir_ine_imm(&b, data, 0);
               nir_if *nif = nir_push_if(&b, cull);
               {
                  nir_global_atomic(&b, 32, addr, nir_inot(&b, bit),
                                    .atomic_op = nir_atomic_op_iand);
               }
               nir_push_else(&b, nif);
               {
                  nir_global_atomic(&b, 32, addr, bit,
                                    .atomic_op = nir_atomic_op_ior);
               }
               nir_pop_if(&b, nif);
               nir_instr_remove(instr);
               break;
            }

            if (!pt_pv_siv &&
                (sem.location == VARYING_SLOT_LAYER ||
                 sem.location == VARYING_SLOT_VIEWPORT)) {
               if (supports_idx_siv) {
                  nir_def *idx_base = nir_pack_64_2x32(&b, load_hw_const(&b, 2, 0, 2));
                  nir_def *wg_base = nir_iadd(
                     &b, idx_base,
                     nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), index_mesh_stride)));
                  nir_def *prim_off = nir_imul_imm(&b, arr_idx, idx_prim_bytes);
                  nir_def *val32 = convert_to_32bit_for_mesh_out(
                     &b, data, nir_intrinsic_src_type(intr));
                  val32 = nir_channel(&b, val32, 0);
                  if (sem.location == VARYING_SLOT_LAYER) {
                     nir_def *v8 = nir_u2u8(&b, nir_iand_imm(&b, val32, 0xff));
                     nir_store_global_offset(&b, v8, wg_base,
                                             nir_iadd_imm(&b, prim_off, siv_off + 1),
                                             .align_mul = 1);
                  } else if (shader->mesh.writes_shading_rate) {
                     /* Both gl_ViewportIndex [3:0] and gl_PrimitiveShadingRateEXT [7:4]
                      * share byte siv_off: update bits [3:0] atomically on the 4B-aligned word. */
                     nir_def *byte_off = nir_iadd_imm(&b, prim_off, siv_off);
                     nir_def *aligned_off = nir_iand_imm(&b, byte_off, ~3u);
                     nir_def *addr = nir_iadd(&b, wg_base, nir_u2u64(&b, aligned_off));
                     nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, byte_off, 2u), 3);
                     nir_def *clear_mask = nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, 0xf), shift));
                     nir_def *vp_bits = nir_ishl(&b, nir_iand_imm(&b, val32, 0xf), shift);
                     nir_global_atomic(&b, 32, addr, clear_mask, .atomic_op = nir_atomic_op_iand);
                     nir_global_atomic(&b, 32, addr, vp_bits, .atomic_op = nir_atomic_op_ior);
                  } else {
                     nir_def *v8 = nir_u2u8(&b, nir_iand_imm(&b, val32, 0xf));
                     nir_store_global_offset(&b, v8, wg_base,
                                             nir_iadd_imm(&b, prim_off, siv_off),
                                             .align_mul = 2);
                  }
               }
               nir_instr_remove(instr);
               break;
            }

            bool is_pp =
               (pt_pv_siv && (sem.location == VARYING_SLOT_LAYER ||
                              sem.location == VARYING_SLOT_VIEWPORT ||
                              sem.location == VARYING_SLOT_PRIMITIVE_SHADING_RATE))
                  ? false
                  : (intr->intrinsic == nir_intrinsic_store_per_primitive_output ||
                     sem.location == VARYING_SLOT_PRIMITIVE_SHADING_RATE);
            nir_def *data32 = convert_to_32bit_for_mesh_out(
               &b, data, nir_intrinsic_src_type(intr));

            if (sem.location == VARYING_SLOT_PRIMITIVE_SHADING_RATE &&
                !dev->physical_device->info->props.shading_rate_matches_vk) {
               uint64_t lut = 0;
               for (unsigned i = 0; i < ARRAY_SIZE(vk_to_hw_shading_rate_lut); i++)
                  lut |= (uint64_t)(vk_to_hw_shading_rate_lut[i] & 0xfu) << (i * 4);
               nir_def *sr_idx = nir_umin_imm(&b, nir_channel(&b, data32, 0), 15);
               nir_def *hw_sr = nir_iand_imm(
                  &b, nir_u2u32(&b, nir_ushr(&b, nir_imm_int64(&b, lut), nir_ishl_imm(&b, sr_idx, 2))),
                  0xf);
               data32 = hw_sr;
            }

            if (is_pp) {
               if (sem.location == VARYING_SLOT_PRIMITIVE_SHADING_RATE && supports_idx_siv) {
                  nir_def *idx_base = nir_pack_64_2x32(&b, load_hw_const(&b, 2, 0, 2));
                  nir_def *wg_base = nir_iadd(
                     &b, idx_base,
                     nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), index_mesh_stride)));
                  nir_def *prim_off = nir_imul_imm(&b, arr_idx, idx_prim_bytes);
                  nir_def *sr_val = nir_iand_imm(&b, nir_channel(&b, data32, 0), 0xf);
                  if (writes_viewport) {
                     nir_def *byte_off = nir_iadd_imm(&b, prim_off, siv_off);
                     nir_def *aligned_off = nir_iand_imm(&b, byte_off, ~3u);
                     nir_def *addr = nir_iadd(&b, wg_base, nir_u2u64(&b, aligned_off));
                     nir_def *shift = nir_iadd_imm(&b, nir_ishl_imm(&b, nir_iand_imm(&b, byte_off, 2u), 3), 4);
                     nir_def *clear_mask = nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, 0xf), shift));
                     nir_def *sr_bits = nir_ishl(&b, sr_val, shift);
                     nir_global_atomic(&b, 32, addr, clear_mask, .atomic_op = nir_atomic_op_iand);
                     nir_global_atomic(&b, 32, addr, sr_bits, .atomic_op = nir_atomic_op_ior);
                  } else {
                     nir_def *v8 = nir_u2u8(&b, nir_ishl_imm(&b, sr_val, 4));
                     nir_store_global_offset(&b, v8, wg_base,
                                             nir_iadd_imm(&b, prim_off, siv_off),
                                             .align_mul = 2);
                  }
               } else if (pp_dwords > 0) {
                  nir_def *spv_base = nir_pack_64_2x32(&b, load_hw_const(&b, 1, 2, 2));
                  nir_def *wg_base = nir_iadd(
                     &b, spv_base,
                     nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), spv_mesh_stride)));
                  nir_def *elem_off = get_elem_offset(
                     pp_slots, &var_ranges_pp[sem.location], sem.location, off_src,
                     pp_dwords * 4, arr_idx);
                  emit_masked_store_32bit(&b, data32, wg_base, elem_off, comp, wmask);
               }
            } else if (shader->mesh.vertex_stride > 0) {
               nir_def *vbe_base = nir_pack_64_2x32(&b, load_hw_const(&b, 1, 0, 2));
               nir_def *wg_base = nir_iadd(
                  &b, vbe_base,
                  nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), vbe_mesh_stride)));
               nir_def *elem_off = get_elem_offset(
                  pv_slots, &var_ranges_pv[sem.location], sem.location, off_src,
                  shader->mesh.vertex_stride, arr_idx);
               emit_masked_store_32bit(&b, data32, wg_base, elem_off, comp, wmask);
            }
            nir_instr_remove(instr);
            break;
         }
         case nir_intrinsic_load_per_vertex_output:
         case nir_intrinsic_load_per_primitive_output: {
            b.cursor = nir_before_instr(instr);
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            nir_def *arr_idx = intr->src[0].ssa;
            nir_src *off_src = nir_get_io_offset_src(intr);
            unsigned comp = nir_intrinsic_component(intr);

            if (sem.location == VARYING_SLOT_PRIMITIVE_INDICES) {
               nir_def *idx_base = nir_pack_64_2x32(&b, load_hw_const(&b, 2, 0, 2));
               nir_def *wg_base = nir_iadd(
                  &b, idx_base,
                  nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), index_mesh_stride)));
               nir_def *prim_off = nir_imul_imm(&b, arr_idx, idx_prim_bytes);
               nir_def *v16 = nir_load_global_offset(
                  &b, intr->def.num_components, 16, wg_base,
                  nir_iadd_imm(&b, prim_off, comp * 2), .align_mul = 2);
               nir_def *res = nir_u2uN(&b, v16, intr->def.bit_size);
               nir_def_rewrite_uses(&intr->def, res);
               nir_instr_remove(instr);
               break;
            }

            if (sem.location == VARYING_SLOT_CULL_PRIMITIVE) {
               nir_def *vis_base = nir_pack_64_2x32(&b, load_hw_const(&b, 3, 0, 2));
               nir_def *wg_base = nir_iadd(
                  &b, vis_base,
                  nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), shader->mesh.vis_stride)));
               nir_def *word_off = nir_imul_imm(&b, nir_ushr_imm(&b, arr_idx, 5), 4);
               nir_def *word = nir_load_global_offset(&b, 1, 32, wg_base, word_off,
                                                      .align_mul = 4);
               nir_def *bit = nir_iand_imm(
                  &b, nir_ushr(&b, word, nir_iand_imm(&b, arr_idx, 31)), 1);
               nir_def *culled = nir_ieq_imm(&b, bit, 0);
               nir_def *res = intr->def.bit_size == 1 ? culled : nir_b2i32(&b, culled);
               nir_def_rewrite_uses(&intr->def, res);
               nir_instr_remove(instr);
               break;
            }

            if (!pt_pv_siv &&
                (sem.location == VARYING_SLOT_LAYER ||
                 sem.location == VARYING_SLOT_VIEWPORT)) {
               nir_def *res32;
               if (supports_idx_siv) {
                  nir_def *idx_base = nir_pack_64_2x32(&b, load_hw_const(&b, 2, 0, 2));
                  nir_def *wg_base = nir_iadd(
                     &b, idx_base,
                     nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), index_mesh_stride)));
                  nir_def *prim_off = nir_imul_imm(&b, arr_idx, idx_prim_bytes);
                  unsigned boff =
                     (sem.location == VARYING_SLOT_LAYER) ? (siv_off + 1) : siv_off;
                  nir_def *v8 = nir_load_global_offset(
                     &b, 1, 8, wg_base, nir_iadd_imm(&b, prim_off, boff),
                     .align_mul = 1);
                  res32 = nir_u2u32(&b, v8);
               } else {
                  res32 = nir_imm_int(&b, 0);
               }
               nir_def *res = convert_from_32bit_for_mesh_load(
                  &b, res32, intr->def.bit_size, nir_intrinsic_dest_type(intr));
               nir_def_rewrite_uses(&intr->def, res);
               nir_instr_remove(instr);
               break;
            }

            bool is_pp =
               (pt_pv_siv && (sem.location == VARYING_SLOT_LAYER ||
                              sem.location == VARYING_SLOT_VIEWPORT ||
                              sem.location == VARYING_SLOT_PRIMITIVE_SHADING_RATE))
                  ? false
                  : (intr->intrinsic == nir_intrinsic_load_per_primitive_output ||
                     sem.location == VARYING_SLOT_PRIMITIVE_SHADING_RATE);
            nir_def *loaded32;
            if (is_pp && pp_dwords > 0) {
               nir_def *spv_base = nir_pack_64_2x32(&b, load_hw_const(&b, 1, 2, 2));
               nir_def *wg_base = nir_iadd(
                  &b, spv_base,
                  nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), spv_mesh_stride)));
               nir_def *elem_off = get_elem_offset(
                  pp_slots, &var_ranges_pp[sem.location], sem.location, off_src,
                  pp_dwords * 4, arr_idx);
               loaded32 = nir_load_global_offset(
                  &b, intr->def.num_components, 32, wg_base,
                  nir_iadd_imm(&b, elem_off, comp * 4), .align_mul = 4);
            } else if (!is_pp && shader->mesh.vertex_stride > 0) {
               nir_def *vbe_base = nir_pack_64_2x32(&b, load_hw_const(&b, 1, 0, 2));
               nir_def *wg_base = nir_iadd(
                  &b, vbe_base,
                  nir_u2u64(&b, nir_imul_imm(&b, get_local_mid(), vbe_mesh_stride)));
               nir_def *elem_off = get_elem_offset(
                  pv_slots, &var_ranges_pv[sem.location], sem.location, off_src,
                  shader->mesh.vertex_stride, arr_idx);
               loaded32 = nir_load_global_offset(
                  &b, intr->def.num_components, 32, wg_base,
                  nir_iadd_imm(&b, elem_off, comp * 4), .align_mul = 4);
            } else {
               loaded32 = nir_undef(&b, intr->def.num_components, 32);
            }

            nir_def *res = convert_from_32bit_for_mesh_load(
               &b, loaded32, intr->def.bit_size, nir_intrinsic_dest_type(intr));
            nir_def_rewrite_uses(&intr->def, res);
            nir_instr_remove(instr);
            break;
         }
         default:
            break;
         }
      }
   }

   nir_foreach_shader_out_variable_safe(var, nir) {
      exec_node_remove(&var->node);
   }

   nir_index_ssa_defs(impl);
   nir_progress(true, impl, nir_metadata_none);
   nir->info.io_lowered = true;
}

} /* namespace */

bool
tu_nir_lower_mesh_shader(nir_shader *nir,
                         struct tu_device *dev,
                         struct tu_shader *shader,
                         const struct tu_shader_key *key)
{
   if (nir->info.stage == MESA_SHADER_TASK) {
      lower_task_shader(nir, shader);
      return true;
   }
   if (nir->info.stage == MESA_SHADER_MESH) {
      lower_mesh_shader(nir, dev, shader, key);
      return true;
   }
   return false;
}
