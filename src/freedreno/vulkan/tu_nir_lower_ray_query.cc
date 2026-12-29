/*
 * Copyright © 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/spirv/spirv.h"
#include "nir/nir_builder.h"
#include "nir/nir_control_flow.h"
#include "nir/nir_deref.h"

#include "bvh/tu_bvh_defines.h"
#include "tu_shader.h"

enum rq_intersection_var_index {
   rq_intersection_primitive_id,
   rq_intersection_geometry_id,
   rq_intersection_origin,
   rq_intersection_direction,
   rq_intersection_instance,
   rq_intersection_type_flags,
   rq_intersection_sbt_offset,
   rq_intersection_barycentrics,
   rq_intersection_t,
   rq_intersection_primitive_addr,
};

static const glsl_type *
get_rq_intersection_type(void)
{
   struct glsl_struct_field fields[] = {
#define FIELD(_type, _name) \
      [rq_intersection_##_name] = glsl_struct_field(_type, #_name),
      FIELD(glsl_uint_type(), primitive_id)
      FIELD(glsl_uint_type(), geometry_id)
      FIELD(glsl_vec_type(3), origin)
      FIELD(glsl_vec_type(3), direction)
      FIELD(glsl_uint_type(), instance)
      FIELD(glsl_uint_type(), type_flags)
      FIELD(glsl_uint_type(), sbt_offset)
      FIELD(glsl_vec2_type(), barycentrics)
      FIELD(glsl_float_type(), t)
      FIELD(glsl_uvec2_type(), primitive_addr)
#undef FIELD
   };

   return glsl_struct_type(fields, ARRAY_SIZE(fields), "ray_query_intersection", false);
}

enum rq_var_index {
   rq_index_accel_struct_base,
   rq_index_root_bvh_base,
   rq_index_bvh_base,
   rq_index_flags,
   rq_index_has_omm,
   rq_index_packed_id,
   rq_index_tmin,
   rq_index_world_origin,
   rq_index_world_direction,
   rq_index_incomplete,
   rq_index_closest,
   rq_index_candidate,
   rq_index_stack_ptr,
   rq_index_top_stack,
   rq_index_stack_low_watermark,
   rq_index_current_node,
   rq_index_previous_node,
   rq_index_instance_top_node,
   rq_index_instance_bottom_node,
   rq_index_stack,
};

/* Driver-internal flag to indicate that we haven't found an intersection */
#define TU_INTERSECTION_TYPE_NO_INTERSECTION (1u << 0)

#define MAX_STACK_DEPTH 8
#define MAX_STACK_DEPTH_LDS 6
#define MAX_STACK_DEPTH_RT 8

static const glsl_type *
get_rq_type(unsigned stack_depth)
{
   const glsl_type *intersection_type = get_rq_intersection_type();

   struct glsl_struct_field fields[] = {
#define FIELD(_type, _name) \
      [rq_index_##_name] = glsl_struct_field(_type, #_name),
      FIELD(glsl_uvec2_type(), accel_struct_base)
      FIELD(glsl_uvec2_type(), root_bvh_base)
      FIELD(glsl_uvec2_type(), bvh_base)
      FIELD(glsl_uint_type(), flags)
      FIELD(glsl_bool_type(), has_omm)
      FIELD(glsl_bool_type(), packed_id)
      FIELD(glsl_float_type(), tmin)
      FIELD(glsl_vec_type(3), world_origin)
      FIELD(glsl_vec_type(3), world_direction)
      FIELD(glsl_bool_type(), incomplete)
      FIELD(intersection_type, closest)
      FIELD(intersection_type, candidate)
      FIELD(glsl_uint_type(), stack_ptr)
      FIELD(glsl_uint_type(), top_stack)
      FIELD(glsl_uint_type(), stack_low_watermark)
      FIELD(glsl_uint_type(), current_node)
      FIELD(glsl_uint_type(), previous_node)
      FIELD(glsl_uint_type(), instance_top_node)
      FIELD(glsl_uint_type(), instance_bottom_node)
      FIELD(glsl_array_type(glsl_uvec2_type(), stack_depth, 0), stack)
#undef FIELD
   };

   return glsl_struct_type(fields, ARRAY_SIZE(fields), "ray_query", false);
}

struct rq_var {
   nir_variable *rq;

   nir_intrinsic_instr *initialization;
   nir_def *uav_index;
};

static void
lower_ray_query(nir_shader *shader, nir_function_impl *impl,
                nir_variable *ray_query, struct hash_table *ht)
{
   struct rq_var *var = rzalloc(ht, struct rq_var);
   const glsl_type *type = ray_query->type;

   const glsl_type *rq_type = glsl_type_wrap_in_arrays(get_rq_type(MAX_STACK_DEPTH), type);

   if (impl)
      var->rq = nir_local_variable_create(impl, rq_type, "ray_query");
   else
      var->rq = nir_variable_create(shader, nir_var_shader_temp, rq_type, "ray_query");

   _mesa_hash_table_insert(ht, ray_query, var);
}

static nir_deref_instr *
get_rq_deref(nir_builder *b, struct hash_table *ht, nir_def *def,
             struct rq_var **rq_var_out)
{
   nir_deref_instr *deref = nir_def_as_deref(def);

   nir_deref_path path;
   nir_deref_path_init(&path, deref, NULL);
   assert(path.path[0]->deref_type == nir_deref_type_var);

   nir_variable *opaque_var = nir_deref_instr_get_variable(path.path[0]);
   struct hash_entry *entry = _mesa_hash_table_search(ht, opaque_var);
   assert(entry);

   struct rq_var *rq = static_cast<struct rq_var *>(entry->data);

   nir_deref_instr *out_deref = nir_build_deref_var(b, rq->rq);

   if (glsl_type_is_array(opaque_var->type)) {
      nir_deref_instr **p = &path.path[1];
      for (; *p; p++) {
         if ((*p)->deref_type == nir_deref_type_array) {
            nir_def *index = (*p)->arr.index.ssa;

            out_deref = nir_build_deref_array(b, out_deref, index);
         } else {
            UNREACHABLE("Unsupported deref type");
         }
      }
   }

   nir_deref_path_finish(&path);

   if (rq_var_out)
      *rq_var_out = rq;

   return out_deref;
}

static nir_def *
get_rq_initialize_uav_index(nir_intrinsic_instr *intr, struct rq_var *var)
{
   if (nir_src_is_intrinsic(intr->src[1]) &&
       (nir_def_as_intrinsic(intr->src[1].ssa)->intrinsic ==
        nir_intrinsic_load_vulkan_descriptor ||
        nir_def_as_intrinsic(intr->src[1].ssa)->intrinsic ==
        nir_intrinsic_load_heap_descriptor)) {
      return intr->src[1].ssa;
   } else {
      return NULL;
   }
}

struct rq_uav_data {
   nir_def *uav_index;
   gl_access_qualifier access;
};

/* Before we modify control flow, walk the shader and determine ray query
 * instructions for which we know the ray query has been initialized via a
 * descriptor instead of a pointer, and record the UAV descriptor.
 */
static void
calc_uav_index(nir_function_impl *impl, struct hash_table *ht)
{
   nir_metadata_require(impl, nir_metadata_dominance);

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

         nir_def *rq_def;
         switch (intr->intrinsic) {
         case nir_intrinsic_rq_initialize:
         case nir_intrinsic_rq_load:
         case nir_intrinsic_rq_proceed:
            rq_def = intr->src[0].ssa;
            break;
         case nir_intrinsic_ho_record_from_query:
            rq_def = intr->src[1].ssa;
            break;
         default:
            continue;
         }

         nir_deref_instr *deref = nir_def_as_deref(rq_def);

         if (deref->deref_type != nir_deref_type_var)
            continue;

         nir_variable *opaque_var = deref->var;
         struct hash_entry *entry = _mesa_hash_table_search(ht, opaque_var);
         assert(entry);

         struct rq_var *rq = static_cast<struct rq_var *>(entry->data);

         if (intr->intrinsic == nir_intrinsic_rq_initialize) {
            rq->initialization = intr;
            rq->uav_index = get_rq_initialize_uav_index(intr, rq);
         } else {
            if (rq->initialization &&
                nir_block_dominates(rq->initialization->instr.block,
                                    block) && rq->uav_index) {
               struct rq_uav_data *data = ralloc(ht, struct rq_uav_data);
               data->uav_index = rq->uav_index;
               data->access = nir_intrinsic_access(rq->initialization);
               _mesa_hash_table_insert(ht, instr, data);
            }
         }
      }
   }
}

/* Return a pointer to the TLAS descriptor, which is actually a UAV
 * descriptor, if we know that the ray query has been initialized via a
 * descriptor and not a pointer. If not known, returns NULL. Also return
 * access flags to use when accessing the descriptor.
 */
static nir_def *
get_uav_index(nir_instr *cur_instr, struct hash_table *ht,
              gl_access_qualifier *access)
{
   struct hash_entry *entry = _mesa_hash_table_search(ht, cur_instr);
   if (entry) {
      const struct rq_uav_data *data = static_cast<const struct rq_uav_data *>(entry->data);
      *access = data->access;
      return data->uav_index;
   }
   *access = (gl_access_qualifier)0;
   return NULL;
}

/* Load some data from the TLAS header or instance descriptors. This uses the
 * UAV descriptor when available, via "uav_index" which should be obtained
 * from get_uav_index().
 */
static nir_def *
load_tlas(nir_builder *b, nir_def *tlas,
          nir_def *uav_index, gl_access_qualifier access, nir_def *index,
          unsigned offset, unsigned components)
{
   if (uav_index) {
      return nir_load_uav_ir3(b, components, 32, uav_index,
                              nir_vec2(b, index, nir_imm_int(b, offset / 4)),
                              .access = static_cast<gl_access_qualifier>(
                                          ACCESS_NON_WRITEABLE |
                                          ACCESS_CAN_REORDER | access),
                              .align_mul = AS_RECORD_SIZE,
                              .align_offset = offset);
   } else {
      return nir_load_global_offset(
         b, components, 32, nir_pack_64_2x32(b, tlas),
         nir_iadd_imm(b, nir_imul_imm(b, index, AS_RECORD_SIZE), offset),
         .access = static_cast<gl_access_qualifier>(
                     ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | access),
         .align_mul = AS_RECORD_SIZE,
         .align_offset = offset);
   }
}

/* The first record is the TLAS header and the rest of the records are
 * instances, so we need to add 1 to the instance ID when reading data in an
 * instance.
 */
#define load_instance_offset(b, tlas, uav_index, access, instance, \
                             field, offset, components) \
   load_tlas(b, tlas, uav_index, access, nir_iadd_imm(b, instance, 1), \
             offsetof(struct tu_instance_descriptor, field) + offset, \
             components)

#define load_instance(b, tlas, uav_index, access, instance, field, components) \
   load_instance_offset(b, tlas, uav_index, access, instance, field, 0, components)

#define rq_deref(b, _rq, name) nir_build_deref_struct(b, _rq, rq_index_##name)
#define rq_load(b, _rq, name) nir_load_deref(b, rq_deref(b, _rq, name))
#define rq_store(b, _rq, name, val, wrmask) \
   nir_store_deref(b, rq_deref(b, _rq, name), val, wrmask)
#define rqi_deref(b, _rq, name) nir_build_deref_struct(b, _rq, rq_intersection_##name)
#define rqi_load(b, _rq, name) nir_load_deref(b, rqi_deref(b, _rq, name))
#define rqi_store(b, _rq, name, val, wrmask) \
   nir_store_deref(b, rqi_deref(b, _rq, name), val, wrmask)

static void
rq_init_vars(nir_builder *b, nir_deref_instr *rq,
             nir_def *tlas_base, nir_def *uav_index, gl_access_qualifier access,
             nir_def *flags, nir_def *cull_mask, nir_def *origin, nir_def *tmin,
             nir_def *direction, nir_def *tmax)
{
   rq_store(b, rq, accel_struct_base, tlas_base, 0x3);

   nir_def *root_bvh_base;
   nir_def *tlas_flags;
   if (uav_index) {
      root_bvh_base = load_tlas(b, tlas_base, uav_index, access, nir_imm_int(b, 0),
                                offsetof(struct tu_accel_struct_header,
                                         bvh_ptr), 2);
      tlas_flags = load_tlas(b, tlas_base, uav_index, access, nir_imm_int(b, 0),
                             offsetof(struct tu_accel_struct_header,
                                      instance_flags), 1);
   } else {
      nir_def *tlas64 = nir_pack_64_2x32(b, tlas_base);
      nir_def *zero2 = nir_imm_ivec2(b, 0, 0);
      nir_def *zero1 = nir_imm_int(b, 0);
      nir_push_if(b, nir_ine_imm(b, tlas64, 0));
      {
         root_bvh_base = load_tlas(b, tlas_base, NULL, access, nir_imm_int(b, 0),
                                   offsetof(struct tu_accel_struct_header,
                                            bvh_ptr), 2);
         tlas_flags = load_tlas(b, tlas_base, NULL, access, nir_imm_int(b, 0),
                                offsetof(struct tu_accel_struct_header,
                                         instance_flags), 1);
      }
      nir_pop_if(b, NULL);
      root_bvh_base = nir_if_phi(b, root_bvh_base, zero2);
      tlas_flags = nir_if_phi(b, tlas_flags, zero1);
   }
   rq_store(b, rq, has_omm, nir_test_mask(b, tlas_flags, TU_INSTANCE_HAS_OMM), 0x1);
   rq_store(b, rq, packed_id, nir_imm_false(b), 0x1);

   nir_deref_instr *closest = rq_deref(b, rq, closest);
   nir_deref_instr *candidate = rq_deref(b, rq, candidate);

   rq_store(b, rq, flags,
            nir_ior_imm(b,
                        nir_ior(b, nir_ishl_imm(b, flags, 4),
                                nir_ishl_imm(b, cull_mask, 16)),
                        0b1111), 0x1);

   rqi_store(b, candidate, origin, origin, 0x7);
   rqi_store(b, candidate, direction, direction, 0x7);

   rq_store(b, rq, tmin, tmin, 0x1);
   rq_store(b, rq, world_origin, origin, 0x7);
   rq_store(b, rq, world_direction, direction, 0x7);

   rqi_store(b, closest, t, tmax, 0x1);
   rqi_store(b, closest, type_flags, nir_imm_int(b, TU_INTERSECTION_TYPE_NO_INTERSECTION), 0x1);

   rqi_store(b, closest, instance, nir_imm_int(b, 0), 0x1);
   rqi_store(b, candidate, instance, nir_imm_int(b, 0), 0x1);
   rqi_store(b, closest, primitive_addr, nir_imm_ivec2(b, 0, 0), 0x3);
   rqi_store(b, candidate, primitive_addr, nir_imm_ivec2(b, 0, 0), 0x3);

   rq_store(b, rq, root_bvh_base, root_bvh_base, 0x3);
   rq_store(b, rq, bvh_base, root_bvh_base, 0x3);

   rq_store(b, rq, stack_ptr, nir_imm_int(b, 0), 0x1);
   rq_store(b, rq, top_stack, nir_imm_int(b, -1), 0x1);
   rq_store(b, rq, stack_low_watermark, nir_imm_int(b, 0), 0x1);
   rq_store(b, rq, current_node, nir_imm_int(b, 0), 0x1);
   rq_store(b, rq, previous_node, nir_imm_int(b, VK_BVH_INVALID_NODE), 0x1);
   rq_store(b, rq, instance_top_node, nir_imm_int(b, VK_BVH_INVALID_NODE), 0x1);
   rq_store(b, rq, instance_bottom_node, nir_imm_int(b, VK_BVH_INVALID_NODE), 0x1);

   rq_store(b, rq, incomplete, nir_imm_true(b), 0x1);
}


static void
lower_rq_initialize(nir_builder *b, struct hash_table *ht,
                    nir_intrinsic_instr *intr)
{
   struct rq_var *var;
   nir_deref_instr *rq = get_rq_deref(b, ht, intr->src[0].ssa, &var);

   if (nir_def_as_deref(intr->src[0].ssa)->deref_type ==
       nir_deref_type_var) {
      var->initialization = intr;
   } else {
      var->initialization = NULL;
   }

   gl_access_qualifier access = nir_intrinsic_access(intr);
   nir_def *uav_index = get_rq_initialize_uav_index(intr, var);

   nir_def *tlas = intr->src[1].ssa;
   nir_def *flags = intr->src[2].ssa;
   nir_def *cull_mask = intr->src[3].ssa;
   nir_def *origin = intr->src[4].ssa;
   nir_def *tmin = intr->src[5].ssa;
   nir_def *direction = intr->src[6].ssa;
   nir_def *tmax = intr->src[7].ssa;

   nir_def *tlas_base;
   if (uav_index) {
      tlas_base = load_tlas(b, NULL, uav_index, access, nir_imm_int(b, 0),
                            offsetof(struct tu_accel_struct_header,
                                     self_ptr), 2);
   } else {
      tlas_base = nir_unpack_64_2x32(b, tlas);
   }

   rq_init_vars(b, rq, tlas_base, uav_index, access,
                flags, cull_mask, origin, tmin, direction, tmax);
}
struct tu_hw_rt_ops {
   const struct tu_rt_traversal_cbs *cbs;
   void *cb_data;
   nir_variable *committed_type;
   nir_variable *hit_kind;
   nir_variable *sbt_offset;
   nir_variable *hit_attribs[8];
};

static void
insert_terminate_on_first_hit(nir_builder *b, nir_deref_instr *rq)
{
   nir_def *terminate_on_first_hit =
      nir_test_mask(b, rq_load(b, rq, flags),
                    SpvRayFlagsTerminateOnFirstHitKHRMask << 4);
   nir_push_if(b, terminate_on_first_hit);
   {
      rq_store(b, rq, incomplete, nir_imm_false(b), 0x1);
   }
   nir_pop_if(b, NULL);
}

static void
lower_rq_confirm_intersection(nir_builder *b, struct hash_table *ht, nir_intrinsic_instr *intr)
{
   nir_deref_instr *rq = get_rq_deref(b, ht, intr->src[0].ssa, NULL);
   nir_copy_deref(b, rq_deref(b, rq, closest), rq_deref(b, rq, candidate));
   insert_terminate_on_first_hit(b, rq);
}

static void
lower_rq_generate_intersection(nir_builder *b, struct hash_table *ht, nir_intrinsic_instr *intr)
{
   nir_deref_instr *rq = get_rq_deref(b, ht, intr->src[0].ssa, NULL);
   nir_deref_instr *closest = rq_deref(b, rq, closest);
   nir_deref_instr *candidate = rq_deref(b, rq, candidate);

   nir_push_if(b, nir_iand(b, nir_fge(b, rqi_load(b, closest, t),
                                      intr->src[1].ssa),
                           nir_fge(b, intr->src[1].ssa,
                                   rq_load(b, rq, tmin))));
   {
      nir_copy_deref(b, closest, candidate);
      insert_terminate_on_first_hit(b, rq);
      rqi_store(b, closest, t, intr->src[1].ssa, 0x1);
   }
   nir_pop_if(b, NULL);
}

static void
lower_rq_terminate(nir_builder *b, struct hash_table *ht, nir_intrinsic_instr *intr)
{
   nir_deref_instr *rq = get_rq_deref(b, ht, intr->src[0].ssa, NULL);
   rq_store(b, rq, incomplete, nir_imm_false(b), 0x1);
}

static nir_def *
lower_rq_load(nir_builder *b, struct hash_table *ht, nir_intrinsic_instr *intr)
{
   struct rq_var *var;
   nir_deref_instr *rq = get_rq_deref(b, ht, intr->src[0].ssa, &var);
   gl_access_qualifier access;
   nir_def *uav_index = get_uav_index(&intr->instr, ht, &access);
   nir_def *tlas = rq_load(b, rq, accel_struct_base);
   nir_deref_instr *closest = rq_deref(b, rq, closest);
   nir_deref_instr *candidate = rq_deref(b, rq, candidate);
   bool committed = nir_intrinsic_committed(intr);
   nir_deref_instr *intersection = committed ? closest : candidate;

   uint32_t column = nir_intrinsic_column(intr);

   nir_ray_query_value value = nir_intrinsic_ray_query_value(intr);
   switch (value) {
   case nir_ray_query_value_flags: {
      nir_def *flags = rq_load(b, rq, flags);
      return nir_ubitfield_extract(b, flags, nir_imm_int(b, 4),
                                   nir_imm_int(b, 12));
   }
   case nir_ray_query_value_intersection_barycentrics:
      return rqi_load(b, intersection, barycentrics);
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      return nir_ieq_imm(b, nir_iand_imm(b, rqi_load(b, candidate, type_flags),
                                         TU_INTERSECTION_TYPE_AABB |
                                         TU_INTERSECTION_TYPE_NONOPAQUE |
                                         TU_INTERSECTION_TYPE_NO_INTERSECTION),
                         TU_INTERSECTION_TYPE_AABB);
   case nir_ray_query_value_intersection_front_face:
      return nir_inot(b, nir_test_mask(b, rqi_load(b, intersection, type_flags),
                                       TU_INTERSECTION_BACK_FACE));
   case nir_ray_query_value_intersection_geometry_index:
      return rqi_load(b, intersection, geometry_id);
   case nir_ray_query_value_intersection_instance_custom_index: {
      nir_def *instance = rqi_load(b, intersection, instance);
      return load_instance(b, tlas, uav_index, access, instance, custom_instance_index, 1);
   }
   case nir_ray_query_value_intersection_instance_id:
      return rqi_load(b, intersection, instance);
   case nir_ray_query_value_intersection_instance_sbt_index:
      return rqi_load(b, intersection, sbt_offset);
   case nir_ray_query_value_intersection_object_ray_direction:
      return rqi_load(b, intersection, direction);
   case nir_ray_query_value_intersection_object_ray_origin:
      return rqi_load(b, intersection, origin);
   case nir_ray_query_value_intersection_object_to_world: {
      nir_def *instance = rqi_load(b, intersection, instance);
      nir_def *rows[3];
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = load_instance_offset(b, tlas, uav_index, access, instance,
                                        otw_matrix.values,
                                        r * 16, 4);

      return nir_vec3(b, nir_channel(b, rows[0], column), nir_channel(b, rows[1], column),
                      nir_channel(b, rows[2], column));
   }
   case nir_ray_query_value_intersection_primitive_index:
      return rqi_load(b, intersection, primitive_id);
   case nir_ray_query_value_intersection_t:
      return rqi_load(b, intersection, t);
   case nir_ray_query_value_intersection_type: {
      nir_def *intersection_type =
         nir_iand_imm(b, nir_ishr_imm(b, rqi_load(b, intersection, type_flags),
                                      util_logbase2(TU_INTERSECTION_TYPE_AABB)), 1);
      if (committed) {
         nir_def *has_intersection =
            nir_inot(b,
                     nir_test_mask(b, rqi_load(b, intersection, type_flags),
                                   TU_INTERSECTION_TYPE_NO_INTERSECTION));
         intersection_type = nir_iadd(b, intersection_type,
                                      nir_b2i32(b, has_intersection));
      }
      return intersection_type;
   }
   case nir_ray_query_value_intersection_world_to_object: {
      nir_def *instance = rqi_load(b, intersection, instance);
      nir_def *rows[3];
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = load_instance_offset(b, tlas, uav_index, access, instance,
                                        wto_matrix.values, r * 16, 4);

      return nir_vec3(b, nir_channel(b, rows[0], column), nir_channel(b, rows[1], column),
                      nir_channel(b, rows[2], column));
   }
   case nir_ray_query_value_tmin:
      return rq_load(b, rq, tmin);
   case nir_ray_query_value_world_ray_direction:
      return rq_load(b, rq, world_direction);
   case nir_ray_query_value_intersection_triangle_vertex_positions: {
      nir_def *primitive_addr =
         nir_pack_64_2x32(b, rqi_load(b, intersection, primitive_addr));
      return nir_load_global(
         b, 3, 32,
         nir_iadd_imm(b, primitive_addr,
                      offsetof(struct tu_leaf_node, coords) +
                      column * 3 * sizeof(float)),
         .access = static_cast<gl_access_qualifier>(
            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
         .align_mul = sizeof(struct tu_leaf_node),
         .align_offset = (offsetof(struct tu_leaf_node, coords) +
                          column * 3 * sizeof(float)) % sizeof(struct tu_leaf_node));
   }
   case nir_ray_query_value_world_ray_origin:
      return rq_load(b, rq, world_origin);
   default:
      UNREACHABLE("Invalid nir_ray_query_value!");
   }

   return NULL;
}

/* For the initialization of instance_bottom_node. Explicitly different than
 * VK_BVH_INVALID_NODE or any real node, to ensure we never exit an instance
 * when we're not in one.
 */
#define TU_BVH_NO_INSTANCE_ROOT 0xfffffffeu

nir_def *
tu_nir_build_vec3_mat_mult(nir_builder *b, nir_def *vec, nir_def *matrix[], bool translation)
{
   nir_def *result_components[3] = {
      nir_channel(b, matrix[0], 3),
      nir_channel(b, matrix[1], 3),
      nir_channel(b, matrix[2], 3),
   };
   for (unsigned i = 0; i < 3; ++i) {
      for (unsigned j = 0; j < 3; ++j) {
         nir_def *v = nir_fmul(b, nir_channels(b, vec, 1 << j), nir_channels(b, matrix[i], 1 << j));
         result_components[i] = (translation || j) ? nir_fadd(b, result_components[i], v) : v;
      }
   }
   return nir_vec(b, result_components, 3);
}

static nir_def *
fetch_parent_node(nir_builder *b, nir_def *bvh, nir_def *node)
{
   nir_def *offset = nir_iadd_imm(b, nir_imul_imm(b, node, 4), 4);

   return nir_load_global(
      b, 1, 32, nir_isub(b, nir_pack_64_2x32(b, bvh), nir_u2u64(b, offset)),
      .access = static_cast<gl_access_qualifier>(
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
      .align_mul = 4);
}

/* Vulkan VK_KHR_opacity_micromap Bird-curve barycentric-to-micro-triangle index mapping */
static nir_def *
omm_barycentrics_to_sfc_index(nir_builder *b, nir_def *u, nir_def *v, nir_def *level)
{
   u = nir_fclamp(b, u, nir_imm_float(b, 0.0f), nir_imm_float(b, 1.0f));
   v = nir_fclamp(b, v, nir_imm_float(b, 0.0f), nir_imm_float(b, 1.0f));

   nir_def *n = nir_ishl(b, nir_imm_int(b, 1), level);
   nir_def *n_mask = nir_iadd_imm(b, n, -1);
   nir_def *fn = nir_u2f32(b, n);
   nir_def *fu = nir_fmul(b, u, fn);
   nir_def *fv = nir_fmul(b, v, fn);

   nir_def *iu = nir_f2u32(b, fu);
   nir_def *iv = nir_f2u32(b, fv);
   nir_def *uf = nir_fsub(b, fu, nir_u2f32(b, iu));
   nir_def *vf = nir_fsub(b, fv, nir_u2f32(b, iv));

   iu = nir_umin(b, iu, n_mask);
   iv = nir_umin(b, iv, n_mask);

   nir_def *iuv = nir_iadd(b, iu, iv);
   iu = nir_bcsel(b, nir_ige(b, iuv, n),
                  nir_isub(b, iu, nir_iadd_imm(b, nir_isub(b, iuv, n), 1)),
                  iu);

   nir_def *iw = nir_inot(b, nir_iadd(b, iu, iv));
   nir_def *flip = nir_iand(b,
                            nir_fge_imm(b, nir_fadd(b, uf, vf), 1.0f),
                            nir_ilt(b, iuv, n_mask));
   iw = nir_bcsel(b, flip, nir_iadd_imm(b, iw, -1), iw);

   nir_def *b0 = nir_iand(b, nir_inot(b, nir_ixor(b, iu, iw)), n_mask);
   nir_def *t = nir_iand(b, nir_ixor(b, iu, iv), b0);
   nir_def *f = t;
   f = nir_ixor(b, f, nir_ushr_imm(b, f, 1));
   f = nir_ixor(b, f, nir_ushr_imm(b, f, 2));
   f = nir_ixor(b, f, nir_ushr_imm(b, f, 4));
   f = nir_ixor(b, f, nir_ushr_imm(b, f, 8));
   nir_def *b1 = nir_ior(b, nir_iand(b, nir_ixor(b, f, iu), nir_inot(b, b0)), t);

   b0 = nir_iand_imm(b, nir_ior(b, b0, nir_ishl_imm(b, b0, 8)), 0x00ff00ffu);
   b0 = nir_iand_imm(b, nir_ior(b, b0, nir_ishl_imm(b, b0, 4)), 0x0f0f0f0fu);
   b0 = nir_iand_imm(b, nir_ior(b, b0, nir_ishl_imm(b, b0, 2)), 0x33333333u);
   b0 = nir_iand_imm(b, nir_ior(b, b0, nir_ishl_imm(b, b0, 1)), 0x55555555u);

   b1 = nir_iand_imm(b, nir_ior(b, b1, nir_ishl_imm(b, b1, 8)), 0x00ff00ffu);
   b1 = nir_iand_imm(b, nir_ior(b, b1, nir_ishl_imm(b, b1, 4)), 0x0f0f0f0fu);
   b1 = nir_iand_imm(b, nir_ior(b, b1, nir_ishl_imm(b, b1, 2)), 0x33333333u);
   b1 = nir_iand_imm(b, nir_ior(b, b1, nir_ishl_imm(b, b1, 1)), 0x55555555u);

   return nir_ior(b, b0, nir_ishl_imm(b, b1, 1));
}

struct tu_rq_lds_ctx {
   bool enabled;
   unsigned depth;
   unsigned wg_size;
   nir_variable *base;
   nir_variable *children;
};

static bool
can_share_lds_stack(nir_shader *shader, struct hash_table *query_ht,
                    uint32_t max_lds_size, unsigned lds_depth,
                    unsigned *wg_out)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable ||
       max_lds_size == 0)
      return false;

   unsigned wg = shader->info.workgroup_size[0] *
                 shader->info.workgroup_size[1] *
                 shader->info.workgroup_size[2];
   if (wg == 0 || wg > 128)
      return false;

   uint32_t stack_bytes = wg * lds_depth * 8u;
   uint32_t total_shared = shader->info.shared_size + stack_bytes;
   if (total_shared > max_lds_size)
      return false;

   /* Require at least 8 concurrent workgroups to fit in LDS so LDS capacity
    * does not cap occupancy below the GPR-bound threshold (<= 6 waves).
    */
   uint32_t hw_chunk = MAX2(((int)total_shared - 1) / 1024 + 1, 2) * 1024u;
   if (max_lds_size / hw_chunk < 8u)
      return false;

   unsigned num_funcs = 0;
   nir_function_impl *entry = NULL;
   nir_foreach_function (fn, shader) {
      if (fn->impl) {
         entry = fn->impl;
         num_funcs++;
      }
   }
   if (num_funcs != 1 || !entry)
      return false;

   unsigned n_rq = _mesa_hash_table_num_entries(query_ht);
   if (n_rq == 0 || n_rq > 32)
      return false;

   struct hash_table *idx_ht = _mesa_pointer_hash_table_create(NULL);
   unsigned idx = 0;
   bool ok = true;
   hash_table_foreach (query_ht, he) {
      const nir_variable *orig_var = static_cast<const nir_variable *>(he->key);
      if (glsl_type_is_array(orig_var->type)) {
         ok = false;
         break;
      }
      _mesa_hash_table_insert(idx_ht, he->data, (void *)(uintptr_t)(idx + 1));
      idx++;
   }
   if (!ok) {
      _mesa_hash_table_destroy(idx_ht, NULL);
      return false;
   }

   nir_metadata_require(entry, nir_metadata_block_index);
   unsigned num_blocks = entry->num_blocks;
   uint32_t *live_in = rzalloc_array(NULL, uint32_t, num_blocks);
   uint32_t *live_out = rzalloc_array(NULL, uint32_t, num_blocks);

   auto get_rq_bit = [&](nir_def *ssa) -> uint32_t {
      if (!ssa)
         return 0;
      nir_deref_instr *d = nir_def_as_deref(ssa);
      if (!d)
         return 0;
      nir_variable *v = nir_deref_instr_get_variable(d);
      struct hash_entry *he = _mesa_hash_table_search(query_ht, v);
      if (!he)
         return 0;
      struct hash_entry *ie = _mesa_hash_table_search(idx_ht, he->data);
      if (!ie)
         return 0;
      return 1u << ((unsigned)(uintptr_t)ie->data - 1u);
   };

   bool changed = true;
   while (changed) {
      changed = false;
      nir_foreach_block_reverse (block, entry) {
         uint32_t out_mask = 0;
         for (unsigned s = 0; s < 2; s++) {
            if (block->successors[s] && block->successors[s] != entry->end_block)
               out_mask |= live_in[block->successors[s]->index];
         }
         live_out[block->index] = out_mask;

         uint32_t cur = out_mask;
         nir_foreach_instr_reverse (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_rq_initialize) {
               cur &= ~get_rq_bit(intr->src[0].ssa);
            } else if (intr->intrinsic == nir_intrinsic_rq_proceed) {
               cur |= get_rq_bit(intr->src[0].ssa);
            }
         }
         if (cur != live_in[block->index]) {
            live_in[block->index] = cur;
            changed = true;
         }
      }
   }

   /* Safe to share one LDS stack slot iff at every rq_proceed(v), no other
    * ray query w != v has its traversal stack live after rq_proceed(v).
    */
   nir_foreach_block (block, entry) {
      uint32_t cur = live_out[block->index];
      nir_foreach_instr_reverse (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rq_initialize) {
            cur &= ~get_rq_bit(intr->src[0].ssa);
         } else if (intr->intrinsic == nir_intrinsic_rq_proceed) {
            uint32_t bit = get_rq_bit(intr->src[0].ssa);
            if ((cur & ~bit) != 0) {
               ok = false;
               break;
            }
            cur |= bit;
         }
      }
      if (!ok)
         break;
   }

   ralloc_free(live_in);
   ralloc_free(live_out);
   _mesa_hash_table_destroy(idx_ht, NULL);
   if (ok)
      *wg_out = wg;
   return ok;
}

static nir_def *
build_ray_traversal(nir_builder *b, nir_deref_instr *rq,
                    nir_def *tlas, nir_def *uav_index,
                    gl_access_qualifier access,
                    const struct tu_hw_rt_ops *rt,
                    bool allow_omm,
                    const struct tu_rq_lds_ctx *lds = NULL)
{
   const bool use_lds = lds && lds->enabled;
   const unsigned stack_depth =
      rt ? MAX_STACK_DEPTH_RT : (use_lds ? lds->depth : MAX_STACK_DEPTH);
   nir_deref_instr *candidate = rq_deref(b, rq, candidate);
   nir_deref_instr *closest = rq_deref(b, rq, closest);

   nir_variable *incomplete = nir_local_variable_create(b->impl, glsl_bool_type(), "incomplete");
   nir_store_var(b, incomplete, nir_imm_true(b), 0x1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_loop_add_continue_construct(loop);

      /* Go up the stack if current_node == VK_BVH_INVALID_NODE */
      nir_push_if(b, nir_ieq_imm(b, rq_load(b, rq, current_node), VK_BVH_INVALID_NODE));
      {
         /* Early exit if we never overflowed the stack, to avoid having to backtrack to
          * the root for no reason. */
         nir_push_if(b, nir_ilt_imm(b, rq_load(b, rq, stack_ptr), 1));
         {
            nir_store_var(b, incomplete, nir_imm_false(b), 0x1);
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);

         nir_def *stack_instance_exit =
            nir_ige(b, rq_load(b, rq, top_stack), rq_load(b, rq, stack_ptr));
         nir_def *root_instance_exit =
            nir_ieq(b, rq_load(b, rq, previous_node), rq_load(b, rq, instance_bottom_node));
         nir_if *instance_exit = nir_push_if(b, nir_ior(b, stack_instance_exit, root_instance_exit));
         instance_exit->control = nir_selection_control_dont_flatten;
         {
            rq_store(b, rq, top_stack, nir_imm_int(b, -1), 1);
            rq_store(b, rq, previous_node, rq_load(b, rq, instance_top_node), 1);
            rq_store(b, rq, instance_bottom_node, nir_imm_int(b, TU_BVH_NO_INSTANCE_ROOT), 1);

            rq_store(b, rq, bvh_base, rq_load(b, rq, root_bvh_base), 3);
            rqi_store(b, candidate, origin, rq_load(b, rq, world_origin), 7);
            rqi_store(b, candidate, direction, rq_load(b, rq, world_direction), 7);
         }
         nir_pop_if(b, NULL);

         nir_push_if(
            b, nir_ige(b, rq_load(b, rq, stack_low_watermark), rq_load(b, rq, stack_ptr)));
         {
            /* Get the parent of the previous node using the parent pointers.
             * We will re-intersect the parent and figure out what index the
             * previous node was below.
             */
            nir_def *prev = rq_load(b, rq, previous_node);
            nir_def *bvh_addr = rq_load(b, rq, bvh_base);

            nir_def *parent = fetch_parent_node(b, bvh_addr, prev);
            nir_push_if(b, nir_ieq_imm(b, parent, VK_BVH_INVALID_NODE));
            {
               nir_store_var(b, incomplete, nir_imm_false(b), 0x1);
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, NULL);
            rq_store(b, rq, current_node, parent, 0x1);
         }
         nir_push_else(b, NULL);
         {
            /* Go up the stack and get the next child of the parent. */
            nir_def *stack_ptr = nir_iadd_imm(b, rq_load(b, rq, stack_ptr), -1);

            nir_def *stack_idx =
               nir_umod_imm(b, stack_ptr, stack_depth);
            nir_deref_instr *stack_deref = NULL;
            nir_deref_instr *lds_children_deref = NULL;
            nir_def *children_base;
            nir_def *children;
            if (use_lds) {
               /* SoA transposed layout: stack_idx * wg + lid avoids bank
                * conflicts across a wave and lets partial child updates write
                * only a single 32-bit dword.
                */
               nir_def *slot = nir_iadd(b, nir_imul_imm(b, stack_idx, lds->wg_size),
                                        nir_load_local_invocation_index(b));
               lds_children_deref =
                  nir_build_deref_array(b, nir_build_deref_var(b, lds->children), slot);
               children = nir_load_deref(b, lds_children_deref);
               children_base =
                  nir_load_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, lds->base), slot));
            } else {
               stack_deref =
                  nir_build_deref_array(b, rq_deref(b, rq, stack), stack_idx);
               nir_def *stack_entry = nir_load_deref(b, stack_deref);
               children_base = nir_channel(b, stack_entry, 0);
               children = nir_channel(b, stack_entry, 1);
            }

            nir_def *next_child_idx =
               nir_iadd_imm(b, nir_iand_imm(b, children, 0x1f), -3);
            
            nir_def *child_offset =
               nir_iand_imm(b, nir_ishr(b, children, next_child_idx), 0x7);
            nir_def *bvh_node = nir_iadd(b, children_base, child_offset);

            nir_push_if(b, nir_ieq_imm(b, next_child_idx, 8));
            {
               rq_store(b, rq, stack_ptr, stack_ptr, 1);
            }
            nir_push_else(b, NULL);
            {
               children = nir_bitfield_insert(b, children, next_child_idx,
                                              nir_imm_int(b, 0),
                                              nir_imm_int(b, 5));
               if (use_lds) {
                  nir_store_deref(b, lds_children_deref, children, 0x1);
               } else {
                  nir_store_deref(b, stack_deref,
                                  nir_vec2(b, nir_undef(b, 1, 32), children),
                                  0x2);
               }
            }
            nir_pop_if(b, NULL);

            rq_store(b, rq, current_node, bvh_node, 0x1);
            /* We don't need previous_node when we have the stack. Indicate to
             * the internal intersection handling below that this isn't the
             * underflow case.
             */
            rq_store(b, rq, previous_node, nir_imm_int(b, VK_BVH_INVALID_NODE), 0x1);
         }
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      {
         rq_store(b, rq, previous_node, nir_imm_int(b, VK_BVH_INVALID_NODE), 0x1);
      }
      nir_pop_if(b, NULL);

      nir_def *bvh_node = rq_load(b, rq, current_node);
      nir_def *bvh_base = rq_load(b, rq, bvh_base);

      nir_def *prev_node = rq_load(b, rq, previous_node);
      rq_store(b, rq, previous_node, bvh_node, 0x1);
      rq_store(b, rq, current_node, nir_imm_int(b, VK_BVH_INVALID_NODE), 0x1);

      nir_def *origin = rqi_load(b, candidate, origin);
      nir_def *tmin = rq_load(b, rq, tmin);
      nir_def *direction = rqi_load(b, candidate, direction);
      nir_def *tmax = rqi_load(b, closest, t);

      nir_def *raw_flags = rq_load(b, rq, flags);
      nir_def *hw_flags = nir_iand_imm(
         b, raw_flags,
         ~((SpvRayFlagsSkipTrianglesKHRMask |
            SpvRayFlagsSkipAABBsKHRMask) << 4));
      if (allow_omm) {
         hw_flags = nir_iand_imm(
            b, hw_flags,
            ~((SpvRayFlagsForceOpacityMicromap2StateKHRMask << 4) |
              ((VK_GEOMETRY_INSTANCE_FORCE_OPACITY_MICROMAP_2_STATE_BIT_KHR |
                VK_GEOMETRY_INSTANCE_DISABLE_OPACITY_MICROMAPS_BIT_KHR) << 24)));
         /* Mask opaque/cull HW flags at BOTH TLAS and BLAS levels whenever any
          * instance in the TLAS has OMM: OMM triangles are marked non-opaque
          * in the BLAS header, so leaving CULL_NO_OPAQUE/CULL_OPAQUE set at
          * the TLAS level causes HW to cull entire OMM instances before
          * software OMM evaluation (e.g. FORCE_2_STATE turning unknown-opaque
          * into opaque).
          */
         nir_def *has_omm_tlas = rq_load(b, rq, has_omm);
         nir_def *omm_masked_flags = nir_iand_imm(
            b, hw_flags,
            ~(((SpvRayFlagsOpaqueKHRMask |
                SpvRayFlagsTerminateOnFirstHitKHRMask |
                SpvRayFlagsCullOpaqueKHRMask |
                SpvRayFlagsCullNoOpaqueKHRMask) << 4) |
              (VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR << 24)));
         hw_flags = nir_bcsel(b, has_omm_tlas, omm_masked_flags, hw_flags);
      }

      nir_def *intrinsic_result =
         nir_ray_intersection_ir3(b, 32, bvh_base, bvh_node,
                                  nir_vec8(b,
                                           nir_channel(b, origin, 0),
                                           nir_channel(b, origin, 1),
                                           nir_channel(b, origin, 2),
                                           tmin,
                                           nir_channel(b, direction, 0),
                                           nir_channel(b, direction, 1),
                                           nir_channel(b, direction, 2),
                                           tmax),
                                  hw_flags);

      nir_def *intersection_flags = nir_channel(b, intrinsic_result, 0);
      nir_def *intersection_count =
         nir_ubitfield_extract_imm(b, intersection_flags, 4, 4);
      nir_def *intersection_id = nir_channel(b, intrinsic_result, 1);

      nir_push_if(b, nir_test_mask(b, intersection_flags,
                                   TU_INTERSECTION_TYPE_LEAF));
      {
         nir_def *processed_mask = nir_iand_imm(b, intersection_flags, 0xf);

         /* Keep processing the current node if the mask isn't yet 0 */
         rq_store(b, rq, current_node,
                  nir_bcsel(b, nir_ieq_imm(b, processed_mask, 0),
                            nir_imm_int(b, VK_BVH_INVALID_NODE),
                            bvh_node), 1);

         /* If the mask is 0, replace with the initial 0xf for the next
          * intersection.
          */
         processed_mask =
            nir_bcsel(b, nir_ieq_imm(b, processed_mask, 0),
                      nir_imm_int(b, 0xf), processed_mask);
         
         /* Replace the mask in the flags. */
         rq_store(b, rq, flags,
                  nir_bitfield_insert(b, rq_load(b, rq, flags),
                                      processed_mask, nir_imm_int(b, 0),
                                      nir_imm_int(b, 4)), 1);

         nir_push_if(b, nir_ieq_imm(b, intersection_count, 0));
         {
            nir_jump(b, nir_jump_continue);
         }
         nir_pop_if(b, NULL);

         nir_push_if(b, nir_test_mask(b, intersection_flags,
                                      TU_INTERSECTION_TYPE_TLAS));
         {
            /* instance */
            rqi_store(b, candidate, instance, intersection_id, 1);

            nir_def *wto_matrix[3];
            for (unsigned i = 0; i < 3; i++)
               wto_matrix[i] = load_instance_offset(b, tlas, uav_index,
                                                    access,
                                                    intersection_id,
                                                    wto_matrix.values,
                                                    i * 16, 4);

            nir_def *inst_hdr =
               load_instance(b, tlas, uav_index, access, intersection_id,
                             bvh_ptr, 4);
            nir_def *blas_bvh_lo = nir_channel(b, inst_hdr, 0);
            nir_def *blas_bvh_hi = nir_channel(b, inst_hdr, 1);
            nir_def *inst_packed_id = nir_iand_imm(b, blas_bvh_lo, 1);
            nir_def *blas_bvh =
               nir_vec2(b, nir_iand_imm(b, blas_bvh_lo, ~1u), blas_bvh_hi);
            nir_def *sbt_offset_and_flags = nir_channel(b, inst_hdr, 3);
            rq_store(b, rq, packed_id, nir_ine_imm(b, inst_packed_id, 0), 0x1);

            nir_def *instance_flags = nir_iand_imm(b, sbt_offset_and_flags,
                                                   0xff000000);
            nir_def *sbt_offset = nir_iand_imm(b, sbt_offset_and_flags,
                                               0x00ffffff);
            nir_def *flags = rq_load(b, rq, flags);
            flags = nir_ior(b, nir_iand_imm(b, flags, 0x00ffffff),
                            instance_flags);
            rq_store(b, rq, flags, flags, 1);

            rqi_store(b, candidate, sbt_offset, sbt_offset, 1);

            rq_store(b, rq, top_stack, rq_load(b, rq, stack_ptr), 1);
            rq_store(b, rq, bvh_base, blas_bvh, 3);

            /* Push the instance root node onto the stack */
            rq_store(b, rq, current_node, nir_imm_int(b, 0), 0x1);
            rq_store(b, rq, instance_bottom_node, nir_imm_int(b, 0), 1);
            rq_store(b, rq, instance_top_node, bvh_node, 1);

            /* Transform the ray into object space */
            rqi_store(b, candidate, origin,
                      tu_nir_build_vec3_mat_mult(b, rq_load(b, rq, world_origin),
                                              wto_matrix, true), 7);
            rqi_store(b, candidate, direction,
                      tu_nir_build_vec3_mat_mult(b, rq_load(b, rq, world_direction),
                                              wto_matrix, false), 7);
         }
         nir_push_else(b, NULL);
         {
            /* AABB & triangle */
            nir_def *leaf_raw_flags = rq_load(b, rq, flags);
            nir_def *is_aabb_leaf = nir_test_mask(b, intersection_flags,
                                                  TU_INTERSECTION_TYPE_AABB);
            nir_def *skip_leaf = nir_bcsel(
               b, is_aabb_leaf,
               nir_test_mask(b, leaf_raw_flags, SpvRayFlagsSkipAABBsKHRMask << 4),
               nir_test_mask(b, leaf_raw_flags, SpvRayFlagsSkipTrianglesKHRMask << 4));
            nir_push_if(b, skip_leaf);
            {
               nir_jump(b, nir_jump_continue);
            }
            nir_pop_if(b, NULL);

            rqi_store(b, candidate, type_flags,
                      nir_iand_imm(b, intersection_flags,
                                   TU_INTERSECTION_TYPE_AABB |
                                   TU_INTERSECTION_TYPE_NONOPAQUE |
                                   TU_INTERSECTION_BACK_FACE), 1);

            nir_def *leaf_addr =
               nir_iadd(b, nir_pack_64_2x32(b, bvh_base),
                        nir_imul_imm(b, nir_u2u64(b, bvh_node),
                                     sizeof(tu_leaf_node)));
            rqi_store(b, candidate, primitive_addr,
                      nir_unpack_64_2x32(b, leaf_addr), 0x3);

            nir_def *packed_prim_id;
            nir_def *packed_geom_id;
            nir_def *unpacked_geom_id;
            nir_push_if(b, rq_load(b, rq, packed_id));
            {
               packed_prim_id = nir_iand_imm(b, intersection_id, 0x00ffffffu);
               packed_geom_id = nir_ushr_imm(b, intersection_id, 24);
            }
            nir_push_else(b, NULL);
            {
               nir_def *geometry_id_ptr =
                  nir_iadd_imm(b, leaf_addr, offsetof(struct tu_leaf_node, geometry_id));
               unpacked_geom_id = nir_load_global(
                  b, 1, 32, geometry_id_ptr,
                  .access = static_cast<gl_access_qualifier>(
                     ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                  .align_mul = sizeof(struct tu_leaf_node),
                  .align_offset = offsetof(struct tu_leaf_node, geometry_id));
            }
            nir_pop_if(b, NULL);
            nir_def *prim_id = nir_if_phi(b, packed_prim_id, intersection_id);
            nir_def *geometry_id = nir_if_phi(b, packed_geom_id, unpacked_geom_id);
            rqi_store(b, candidate, primitive_id, prim_id, 1);
            rqi_store(b, candidate, geometry_id, geometry_id, 1);

            nir_push_if(b, nir_test_mask(b, intersection_flags,
                                         TU_INTERSECTION_TYPE_AABB));
            {
               nir_def *cur_flags = rq_load(b, rq, flags);
               nir_def *aabb_is_opaque =
                  nir_inot(b, nir_test_mask(b, intersection_flags,
                                            TU_INTERSECTION_TYPE_NONOPAQUE));
               nir_push_if(b, allow_omm ? rq_load(b, rq, has_omm) : nir_imm_false(b));
               {
                  nir_def *inst_fo = nir_test_mask(b, cur_flags,
                                                   VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR << 24);
                  nir_def *inst_fno = nir_test_mask(b, cur_flags,
                                                    VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR << 24);
                  nir_def *ray_o = nir_test_mask(b, cur_flags,
                                                 SpvRayFlagsOpaqueKHRMask << 4);
                  nir_def *ray_no = nir_test_mask(b, cur_flags,
                                                  SpvRayFlagsNoOpaqueKHRMask << 4);
                  nir_def *eff_op = nir_iand(b, nir_ior(b, aabb_is_opaque, inst_fo),
                                             nir_inot(b, inst_fno));
                  eff_op = nir_iand(b, nir_ior(b, eff_op, ray_o),
                                    nir_inot(b, ray_no));
                  nir_def *ray_co = nir_test_mask(b, cur_flags,
                                                  SpvRayFlagsCullOpaqueKHRMask << 4);
                  nir_def *ray_cno = nir_test_mask(b, cur_flags,
                                                   SpvRayFlagsCullNoOpaqueKHRMask << 4);
                  nir_def *cull_aabb = nir_ior(b, nir_iand(b, eff_op, ray_co),
                                               nir_iand(b, nir_inot(b, eff_op), ray_cno));
                  nir_push_if(b, cull_aabb);
                  {
                     nir_jump(b, nir_jump_continue);
                  }
                  nir_pop_if(b, NULL);
                  nir_def *tflags = nir_iand_imm(b, rqi_load(b, candidate, type_flags),
                                                 ~TU_INTERSECTION_TYPE_NONOPAQUE);
                  tflags = nir_bcsel(b, eff_op, tflags,
                                     nir_ior_imm(b, tflags, TU_INTERSECTION_TYPE_NONOPAQUE));
                  rqi_store(b, candidate, type_flags, tflags, 1);
               }
               nir_pop_if(b, NULL);
               aabb_is_opaque =
                  nir_inot(b, nir_test_mask(b, rqi_load(b, candidate, type_flags),
                                            TU_INTERSECTION_TYPE_NONOPAQUE));

               if (rt && rt->cbs && rt->cbs->run_intersection) {
                  nir_def *inst_id = rqi_load(b, candidate, instance);
                  nir_def *inst_addr =
                     nir_iadd(b, nir_pack_64_2x32(b, tlas),
                              nir_imul_imm(b, nir_u2u64(b, nir_iadd_imm(b, inst_id, 1)),
                                           AS_RECORD_SIZE));
                  nir_def *inst_custom_idx =
                     load_instance(b, tlas, uav_index, access, inst_id,
                                   custom_instance_index, 1);
                  nir_def *cand_sbt_off = rqi_load(b, candidate, sbt_offset);
                  nir_def *is_opaque = aabb_is_opaque;
                  nir_def *isec_t = NULL, *isec_kind = NULL;
                  nir_def *accepted = NULL, *terminate = NULL;
                  nir_def *attribs[8] = {};
                  rt->cbs->run_intersection(
                     b, geometry_id, prim_id,
                     rqi_load(b, closest, t),
                     inst_id, inst_custom_idx, inst_addr, leaf_addr,
                     cand_sbt_off,
                     rqi_load(b, candidate, origin),
                     rqi_load(b, candidate, direction),
                     is_opaque,
                     &isec_t, &isec_kind, &accepted, &terminate, attribs,
                     rt->cb_data);
                  nir_push_if(b, accepted);
                  {
                     nir_copy_deref(b, closest, candidate);
                     rqi_store(b, closest, t, isec_t, 0x1);
                     nir_store_var(b, rt->hit_kind, isec_kind, 0x1);
                     nir_store_var(b, rt->committed_type, nir_imm_int(b, 2), 0x1);
                     nir_store_var(b, rt->sbt_offset, cand_sbt_off, 0x1);
                     for (unsigned k = 0; k < 8; k++)
                        nir_store_var(b, rt->hit_attribs[k], attribs[k], 0x1);
                     nir_def *term =
                        nir_ior(b, terminate,
                                nir_test_mask(b, rq_load(b, rq, flags),
                                              SpvRayFlagsTerminateOnFirstHitKHRMask << 4));
                     nir_push_if(b, term);
                     {
                        nir_store_var(b, incomplete, nir_imm_false(b), 0x1);
                        nir_jump(b, nir_jump_break);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);
               } else if (!rt) {
                  nir_jump(b, nir_jump_break);
               }
            }
            nir_push_else(b, NULL);
            {
               nir_def *bary = nir_vec2(b, nir_channel(b, intrinsic_result, 3),
                                        nir_channel(b, intrinsic_result, 4));
               nir_def *hit_t = nir_channel(b, intrinsic_result, 2);
               rqi_store(b, candidate, barycentrics, bary, 0x3);
               rqi_store(b, candidate, t, hit_t, 0x1);
               nir_def *tri_hit_kind =
                  rt ? nir_bcsel(b, nir_test_mask(b, intersection_flags,
                                                  TU_INTERSECTION_BACK_FACE),
                                 nir_imm_int(b, 0xff), nir_imm_int(b, 0xfe))
                     : NULL;

               nir_variable *tri_nonopaque_var =
                  nir_local_variable_create(b->impl, glsl_bool_type(), "tri_nonopaque");
               nir_store_var(b, tri_nonopaque_var,
                             nir_test_mask(b, intersection_flags,
                                           TU_INTERSECTION_TYPE_NONOPAQUE),
                             0x1);

               nir_push_if(b, allow_omm ? rq_load(b, rq, has_omm) : nir_imm_false(b));
               {
                  nir_def *cur_flags = rq_load(b, rq, flags);
                  nir_def *inst_fo = nir_test_mask(b, cur_flags,
                                                   VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR << 24);
                  nir_def *inst_fno = nir_test_mask(b, cur_flags,
                                                    VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR << 24);
                  nir_def *ray_o = nir_test_mask(b, cur_flags,
                                                 SpvRayFlagsOpaqueKHRMask << 4);
                  nir_def *ray_no = nir_test_mask(b, cur_flags,
                                                  SpvRayFlagsNoOpaqueKHRMask << 4);
                  nir_def *ray_co = nir_test_mask(b, cur_flags,
                                                  SpvRayFlagsCullOpaqueKHRMask << 4);
                  nir_def *ray_cno = nir_test_mask(b, cur_flags,
                                                   SpvRayFlagsCullNoOpaqueKHRMask << 4);
                  nir_def *force_2_state = nir_ior(
                     b,
                     nir_test_mask(b, cur_flags,
                                   SpvRayFlagsForceOpacityMicromap2StateKHRMask << 4),
                     nir_test_mask(b, cur_flags,
                                   VK_GEOMETRY_INSTANCE_FORCE_OPACITY_MICROMAP_2_STATE_BIT_KHR << 24));
                  nir_def *disable_omm = nir_test_mask(
                     b, cur_flags,
                     VK_GEOMETRY_INSTANCE_DISABLE_OPACITY_MICROMAPS_BIT_KHR << 24);

                  nir_def *omm_ptr =
                     nir_iadd_imm(b, leaf_addr, offsetof(struct tu_leaf_node, padding));
                  nir_def *omm_word = nir_load_global(
                     b, 4, 32, omm_ptr,
                     .access = static_cast<gl_access_qualifier>(
                        ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                     .align_mul = sizeof(struct tu_leaf_node),
                     .align_offset = offsetof(struct tu_leaf_node, padding));
                  nir_def *omm_va = nir_pack_64_2x32(b, nir_trim_vector(b, omm_word, 2));
                  nir_def *omm_idx = nir_channel(b, omm_word, 2);
                  nir_def *omm_flags = nir_channel(b, omm_word, 3);

                  nir_def *has_leaf_omm = nir_test_mask(b, omm_flags, TU_LEAF_HAS_OMM);
                  nir_def *use_omm = nir_iand(b, has_leaf_omm, nir_inot(b, disable_omm));

                  nir_variable *tri_skip_var =
                     nir_local_variable_create(b->impl, glsl_bool_type(), "tri_skip");
                  nir_variable *eff_opaque_var =
                     nir_local_variable_create(b->impl, glsl_bool_type(), "tri_eff_op");
                  nir_store_var(b, tri_skip_var, nir_imm_false(b), 0x1);
                  nir_store_var(b, eff_opaque_var, nir_imm_false(b), 0x1);

                  nir_push_if(b, use_omm);
                  {
                     nir_variable *state_var =
                        nir_local_variable_create(b->impl, glsl_uint_type(), "omm_state");
                     nir_store_var(b, state_var, nir_imm_int(b, 0), 0x1);

                     nir_push_if(b, nir_ilt_imm(b, omm_idx, 0));
                     {
                        /* Special indices: -1 -> 0 (transparent), -2 -> 1 (opaque),
                         * -3 -> 2 (unknown transparent), -4 -> 3 (unknown opaque) */
                        nir_store_var(b, state_var,
                                      nir_umin(b, nir_inot(b, omm_idx), nir_imm_int(b, 3)),
                                      0x1);
                     }
                     nir_push_else(b, NULL);
                     {
                        nir_push_if(b, nir_ine_imm(b, omm_va, 0));
                        {
                           nir_def *desc_addr = nir_iadd(
                              b,
                              nir_iadd_imm(b, omm_va,
                                           sizeof(struct tu_accel_struct_header)),
                              nir_imul_imm(b, nir_u2u64(b, omm_idx),
                                           sizeof(struct tu_omm_desc)));
                           nir_def *desc = nir_load_global(
                              b, 4, 32, desc_addr,
                              .access = static_cast<gl_access_qualifier>(
                                 ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                              .align_mul = 8);
                           nir_def *data_off = nir_pack_64_2x32(
                              b, nir_trim_vector(b, desc, 2));
                           nir_def *meta = nir_channel(b, desc, 2);
                           nir_def *level = nir_iand_imm(b, meta, 0xffffu);
                           nir_def *fmt = nir_ushr_imm(b, meta, 16);

                           nir_def *valid_fmt = nir_ior(
                              b, nir_ieq_imm(b, fmt, TU_OMM_FORMAT_2_STATE),
                              nir_ieq_imm(b, fmt, TU_OMM_FORMAT_4_STATE));
                           nir_push_if(b, valid_fmt);
                           {
                              nir_def *is_4state =
                                 nir_ieq_imm(b, fmt, TU_OMM_FORMAT_4_STATE);
                              nir_def *micro_idx = omm_barycentrics_to_sfc_index(
                                 b, nir_channel(b, bary, 0),
                                 nir_channel(b, bary, 1), level);
                              nir_def *bit_off = nir_bcsel(
                                 b, is_4state, nir_ishl_imm(b, micro_idx, 1), micro_idx);
                              nir_def *word_off = nir_ishl_imm(
                                 b, nir_ushr_imm(b, bit_off, 5), 2);
                              nir_def *word_addr = nir_iadd(
                                 b, nir_iadd(b, omm_va, data_off),
                                 nir_u2u64(b, word_off));
                              nir_def *word_val = nir_load_global(
                                 b, 1, 32, word_addr,
                                 .access = static_cast<gl_access_qualifier>(
                                    ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                 .align_mul = 4);
                              nir_def *shift = nir_iand_imm(b, bit_off, 31u);
                              nir_def *mask = nir_bcsel(
                                 b, is_4state, nir_imm_int(b, 3), nir_imm_int(b, 1));
                              nir_store_var(b, state_var,
                                            nir_iand(b, nir_ushr(b, word_val, shift), mask),
                                            0x1);
                           }
                           nir_pop_if(b, NULL);
                        }
                        nir_pop_if(b, NULL);
                     }
                     nir_pop_if(b, NULL);

                     nir_def *st = nir_load_var(b, state_var);
                     st = nir_bcsel(b, force_2_state, nir_iand_imm(b, st, 1u), st);

                     nir_push_if(b, nir_ieq_imm(b, st, 0));
                     {
                        nir_store_var(b, tri_skip_var, nir_imm_true(b), 0x1);
                     }
                     nir_push_else(b, NULL);
                     {
                        nir_def *is_op = nir_ieq_imm(b, st, 1);
                        is_op = nir_iand(b, nir_ior(b, is_op, inst_fo),
                                         nir_inot(b, inst_fno));
                        is_op = nir_iand(b, nir_ior(b, is_op, ray_o),
                                         nir_inot(b, ray_no));
                        nir_store_var(b, eff_opaque_var, is_op, 0x1);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_push_else(b, NULL);
                  {
                     nir_def *orig_op = nir_bcsel(
                        b, has_leaf_omm,
                        nir_test_mask(b, omm_flags, TU_LEAF_ORIG_OPAQUE),
                        nir_inot(b, nir_test_mask(b, intersection_flags,
                                                  TU_INTERSECTION_TYPE_NONOPAQUE)));
                     nir_def *is_op = nir_iand(b, nir_ior(b, orig_op, inst_fo),
                                               nir_inot(b, inst_fno));
                     is_op = nir_iand(b, nir_ior(b, is_op, ray_o),
                                      nir_inot(b, ray_no));
                     nir_store_var(b, eff_opaque_var, is_op, 0x1);
                  }
                  nir_pop_if(b, NULL);

                  nir_def *eff_op = nir_load_var(b, eff_opaque_var);
                  nir_def *culled = nir_ior(
                     b, nir_load_var(b, tri_skip_var),
                     nir_ior(b, nir_iand(b, eff_op, ray_co),
                             nir_iand(b, nir_inot(b, eff_op), ray_cno)));
                  nir_push_if(b, culled);
                  {
                     nir_jump(b, nir_jump_continue);
                  }
                  nir_pop_if(b, NULL);

                  nir_def *eff_nonopaque = nir_inot(b, eff_op);
                  nir_store_var(b, tri_nonopaque_var, eff_nonopaque, 0x1);
                  nir_def *tflags = nir_iand_imm(b, rqi_load(b, candidate, type_flags),
                                                 ~TU_INTERSECTION_TYPE_NONOPAQUE);
                  tflags = nir_bcsel(b, eff_nonopaque,
                                     nir_ior_imm(b, tflags, TU_INTERSECTION_TYPE_NONOPAQUE),
                                     tflags);
                  rqi_store(b, candidate, type_flags, tflags, 1);
               }
               nir_pop_if(b, NULL);

               nir_push_if(b, nir_load_var(b, tri_nonopaque_var));
               {
                  if (rt) {
                     nir_def *cand_sbt_off = rqi_load(b, candidate, sbt_offset);
                     nir_def *accepted = nir_imm_true(b);
                     nir_def *terminate = nir_imm_false(b);
                     nir_def *bary_attribs[8] = {
                        nir_channel(b, bary, 0),
                        nir_channel(b, bary, 1),
                        nir_imm_int(b, 0), nir_imm_int(b, 0),
                        nir_imm_int(b, 0), nir_imm_int(b, 0),
                        nir_imm_int(b, 0), nir_imm_int(b, 0),
                     };
                     if (rt->cbs && rt->cbs->run_any_hit) {
                        nir_def *inst_id = rqi_load(b, candidate, instance);
                        nir_def *inst_addr =
                           nir_iadd(b, nir_pack_64_2x32(b, tlas),
                                    nir_imul_imm(b, nir_u2u64(b, nir_iadd_imm(b, inst_id, 1)),
                                                 AS_RECORD_SIZE));
                        nir_def *inst_custom_idx =
                           load_instance(b, tlas, uav_index, access, inst_id,
                                         custom_instance_index, 1);
                        rt->cbs->run_any_hit(
                           b, geometry_id, prim_id, hit_t, tri_hit_kind,
                           inst_id, inst_custom_idx, inst_addr, leaf_addr,
                           cand_sbt_off,
                           rqi_load(b, candidate, origin),
                           rqi_load(b, candidate, direction),
                           bary_attribs, &accepted, &terminate, rt->cb_data);
                     }
                     nir_push_if(b, accepted);
                     {
                        nir_copy_deref(b, closest, candidate);
                        nir_store_var(b, rt->hit_kind, tri_hit_kind, 0x1);
                        nir_store_var(b, rt->committed_type, nir_imm_int(b, 1), 0x1);
                        nir_store_var(b, rt->sbt_offset, cand_sbt_off, 0x1);
                        nir_store_var(b, rt->hit_attribs[0], bary_attribs[0], 0x1);
                        nir_store_var(b, rt->hit_attribs[1], bary_attribs[1], 0x1);
                        nir_def *term =
                           nir_ior(b, terminate,
                                   nir_test_mask(b, rq_load(b, rq, flags),
                                                 SpvRayFlagsTerminateOnFirstHitKHRMask << 4));
                        nir_push_if(b, term);
                        {
                           nir_store_var(b, incomplete, nir_imm_false(b), 0x1);
                           nir_jump(b, nir_jump_break);
                        }
                        nir_pop_if(b, NULL);
                     }
                     nir_pop_if(b, NULL);
                  } else {
                     nir_jump(b, nir_jump_break);
                  }
               }
               nir_push_else(b, NULL);
               {
                  nir_copy_deref(b, closest, candidate);
                  if (rt) {
                     nir_store_var(b, rt->hit_kind, tri_hit_kind, 0x1);
                     nir_store_var(b, rt->committed_type, nir_imm_int(b, 1), 0x1);
                     nir_store_var(b, rt->sbt_offset, rqi_load(b, candidate, sbt_offset), 0x1);
                     nir_store_var(b, rt->hit_attribs[0], nir_channel(b, bary, 0), 0x1);
                     nir_store_var(b, rt->hit_attribs[1], nir_channel(b, bary, 1), 0x1);
                  }
                  nir_def *terminate_on_first_hit =
                     nir_test_mask(b, rq_load(b, rq, flags),
                                   SpvRayFlagsTerminateOnFirstHitKHRMask << 4);
                  nir_push_if(b, terminate_on_first_hit);
                  {
                     nir_store_var(b, incomplete, nir_imm_false(b), 0x1);
                     nir_jump(b, nir_jump_break);
                  }
                  nir_pop_if(b, NULL);
               }
               nir_pop_if(b, NULL);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      {
         /* internal */
         nir_push_if(b, nir_ine_imm(b, intersection_count, 0));
         {
            nir_def *children = nir_channel(b, intrinsic_result, 3);

            nir_push_if(b, nir_ieq_imm(b, prev_node, VK_BVH_INVALID_NODE));
            {
               /* The children array returned by the HW is specially set up so
                * that we can do this to get the first child.
                */
               nir_def *first_child_offset =
                  nir_iand_imm(b, nir_ishr(b, children, children), 0x7);

               rq_store(b, rq, current_node,
                        nir_iadd(b, intersection_id, first_child_offset),
                        0x1);

               nir_push_if(b, nir_igt_imm(b, intersection_count, 1));
               {
                  nir_def *stack_ptr = rq_load(b, rq, stack_ptr);
                  nir_def *stack_idx = nir_umod_imm(b, stack_ptr,
                                                    stack_depth);
                  if (use_lds) {
                     nir_def *slot = nir_iadd(b, nir_imul_imm(b, stack_idx, lds->wg_size),
                                              nir_load_local_invocation_index(b));
                     nir_store_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, lds->base), slot),
                                     intersection_id, 0x1);
                     nir_store_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, lds->children), slot),
                                     children, 0x1);
                  } else {
                     nir_def *stack_entry =
                        nir_vec2(b, intersection_id, children);
                     nir_store_deref(b,
                                     nir_build_deref_array(b, rq_deref(b, rq, stack),
                                                           stack_idx),
                                     stack_entry, 0x7);
                  }
                  rq_store(b, rq, stack_ptr,
                           nir_iadd_imm(b, rq_load(b, rq, stack_ptr), 1), 0x1);

                  nir_def *new_watermark =
                     nir_iadd_imm(b, rq_load(b, rq, stack_ptr),
                                  -(int)stack_depth);
                  new_watermark = nir_imax(b, rq_load(b, rq,
                                                      stack_low_watermark),
                                           new_watermark);
                  rq_store(b, rq, stack_low_watermark, new_watermark, 0x1);
               }
               nir_pop_if(b, NULL);
            }
            nir_push_else(b, NULL);
            {
               /* The underflow case. We have the previous_node and an array
                * of intersecting children of its parent, and we need to find
                * its position in the array so that we can return the next
                * child in the array or VK_BVH_INVALID_NODE if it's the last
                * child.
                */
               nir_def *prev_offset =
                  nir_isub(b, prev_node, intersection_id);

               /* A bit-pattern with ones at the LSB of each child's
                * position.
                */
               uint32_t ones = 0b1001001001001001001001 << 8;

               /* Replicate prev_offset into the position of each child. */
               nir_def *prev_offset_repl =
                  nir_imul_imm(b, prev_offset, ones);

               /* a == b <=> a ^ b == 0. Reduce the problem to finding the
                * child whose bits are 0.
                */
               nir_def *diff = nir_ixor(b, prev_offset_repl, children);

               /* This magic formula comes from Hacker's Delight, section 6.1
                * "Find First 0-byte", adapted for 3-bit "bytes". The first
                * zero byte will be the lowest byte with 1 set in the highest
                * position (i.e. bit 2). We need to then subtract 2 to get the
                * current position and 5 to get the next position.
                */
               diff = nir_iand_imm(b, nir_iand(b, nir_iadd_imm(b, diff, -ones),
                                               nir_inot(b, diff)),
                                   ones << 2);
               diff = nir_find_lsb(b, diff);

               nir_def *next_offset =
                  nir_iand_imm(b, nir_ishr(b, children,
                                           nir_iadd_imm(b, diff, -5)),
                               0x7);

               /* diff is bit index in {10, 13, 16, 19, 22, 25, 28, 31} or -1
                * if prev_node was not found (e.g. culled by updated tmax).
                * Signed <= 10 handles both last-child (10) and not-found (-1)
                * while continuing to diff - 5 for all earlier children (13..31).
                */
               nir_def *next =
                  nir_bcsel(b, nir_ile_imm(b, diff, 8 + 2),
                            nir_imm_int(b, VK_BVH_INVALID_NODE),
                            nir_iadd(b, next_offset, intersection_id));
               rq_store(b, rq, current_node, next, 0x1);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, loop);

   return nir_load_var(b, incomplete);
}

static nir_def *
lower_rq_proceed(nir_builder *b, struct hash_table *ht, nir_intrinsic_instr *intr,
                 bool allow_omm, const struct tu_rq_lds_ctx *lds)
{
   struct rq_var *var;
   nir_deref_instr *rq = get_rq_deref(b, ht, intr->src[0].ssa, &var);
   gl_access_qualifier access;
   nir_def *uav_index = get_uav_index(&intr->instr, ht, &access);
   nir_def *tlas = rq_load(b, rq, accel_struct_base);

   nir_push_if(b, nir_load_deref(b, rq_deref(b, rq, incomplete)));
   {
      nir_def *incomplete = build_ray_traversal(b, rq, tlas, uav_index, access, NULL, allow_omm, lds);
      nir_store_deref(b, rq_deref(b, rq, incomplete), incomplete, 0x1);
   }
   nir_pop_if(b, NULL);

   return nir_load_deref(b, rq_deref(b, rq, incomplete));
}

void
tu_nir_build_hw_ray_traversal(nir_builder *b,
                              nir_variable_mode temp_mode,
                              nir_def *accel_struct,
                              nir_def *ray_flags,
                              nir_def *cull_mask,
                              nir_def *world_origin,
                              nir_def *tmin,
                              nir_def *world_direction,
                              nir_def *tmax,
                              const struct tu_rt_traversal_cbs *cbs,
                              void *cb_data,
                              bool allow_omm,
                              struct tu_rt_traversal_result *out,
                              uint32_t max_lds_size)
{
   nir_variable *rq_var =
      temp_mode == nir_var_function_temp
         ? nir_local_variable_create(b->impl, get_rq_type(MAX_STACK_DEPTH_RT), "rt_rq")
         : nir_variable_create(b->shader, temp_mode, get_rq_type(MAX_STACK_DEPTH_RT), "rt_rq");
   nir_deref_instr *rq = nir_build_deref_var(b, rq_var);

   struct tu_rq_lds_ctx lds_ctx = {};
   static int disable_rt_lds = -1;
   if (disable_rt_lds < 0)
      disable_rt_lds = debug_get_bool_option("TU_NO_RQ_LDS", false) ? 1 : 0;
   if (!disable_rt_lds && max_lds_size > 0 &&
       b->shader->info.stage == MESA_SHADER_COMPUTE &&
       !b->shader->info.workgroup_size_variable) {
      unsigned wg = b->shader->info.workgroup_size[0] *
                    b->shader->info.workgroup_size[1] *
                    b->shader->info.workgroup_size[2];
      uint32_t stack_bytes = wg * MAX_STACK_DEPTH_RT * 8u;
      if (wg > 0 && wg <= 128 &&
          b->shader->info.shared_size + stack_bytes <= max_lds_size) {
         uint32_t total = b->shader->info.shared_size + stack_bytes;
         uint32_t hw_chunk = MAX2(((int)total - 1) / 1024 + 1, 2) * 1024u;
         if (max_lds_size / hw_chunk >= 8u) {
            nir_variable *vb = NULL, *vc = NULL;
            nir_foreach_variable_with_modes (v, b->shader, nir_var_mem_shared) {
               if (v->name && strcmp(v->name, "__tu_rt_lds_base") == 0)
                  vb = v;
               else if (v->name && strcmp(v->name, "__tu_rt_lds_children") == 0)
                  vc = v;
            }
            if (!vb) {
               const struct glsl_type *arr_t =
                  glsl_array_type(glsl_uint_type(), wg * MAX_STACK_DEPTH_RT, 0);
               vb = nir_variable_create(b->shader, nir_var_mem_shared, arr_t, "__tu_rt_lds_base");
               vb->data.how_declared = nir_var_hidden;
               vc = nir_variable_create(b->shader, nir_var_mem_shared, arr_t, "__tu_rt_lds_children");
               vc->data.how_declared = nir_var_hidden;
            }
            lds_ctx.enabled = true;
            lds_ctx.depth = MAX_STACK_DEPTH_RT;
            lds_ctx.wg_size = wg;
            lds_ctx.base = vb;
            lds_ctx.children = vc;
         }
      }
   }

   struct tu_hw_rt_ops rt = {};
   rt.cbs = cbs;
   rt.cb_data = cb_data;
   rt.committed_type = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_committed_type");
   rt.hit_kind = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_hit_kind");
   rt.sbt_offset = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_sbt_off");
   nir_store_var(b, rt.committed_type, nir_imm_int(b, 0), 0x1);
   nir_store_var(b, rt.hit_kind, nir_imm_int(b, 0), 0x1);
   nir_store_var(b, rt.sbt_offset, nir_imm_int(b, 0), 0x1);
   for (unsigned k = 0; k < 8; k++) {
      rt.hit_attribs[k] = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_attr");
      nir_store_var(b, rt.hit_attribs[k], nir_imm_int(b, 0), 0x1);
   }

   nir_deref_instr *closest = rq_deref(b, rq, closest);
   nir_def *tlas_base = nir_unpack_64_2x32(b, accel_struct);
   rq_init_vars(b, rq, tlas_base, NULL, (gl_access_qualifier)0,
                ray_flags, cull_mask, world_origin, tmin, world_direction, tmax);

   nir_push_if(b, nir_ine_imm(b, accel_struct, 0));
   {
      build_ray_traversal(b, rq, tlas_base, NULL, (gl_access_qualifier)0, &rt, allow_omm, &lds_ctx);
   }
   nir_pop_if(b, NULL);

   nir_def *ctype = nir_load_var(b, rt.committed_type);
   nir_def *inst_id = rqi_load(b, closest, instance);
   nir_def *has_hit = nir_ine_imm(b, ctype, 0);
   nir_def *inst_addr = nir_bcsel(
      b, has_hit,
      nir_iadd(b, accel_struct,
               nir_imul_imm(b, nir_u2u64(b, nir_iadd_imm(b, inst_id, 1)),
                            AS_RECORD_SIZE)),
      nir_imm_int64(b, 0));
   nir_def *zero_ci = nir_imm_int(b, 0);
   nir_def *inst_custom_idx = zero_ci;
   nir_push_if(b, has_hit);
   {
      inst_custom_idx = load_instance(b, tlas_base, NULL, (gl_access_qualifier)0,
                                      inst_id, custom_instance_index, 1);
   }
   nir_pop_if(b, NULL);
   inst_custom_idx = nir_if_phi(b, inst_custom_idx, zero_ci);

   out->committed_type = ctype;
   out->t = rqi_load(b, closest, t);
   out->barycentrics = rqi_load(b, closest, barycentrics);
   out->prim_id = rqi_load(b, closest, primitive_id);
   out->geom_id = rqi_load(b, closest, geometry_id);
   out->inst_id = inst_id;
   out->inst_custom_idx = inst_custom_idx;
   out->hit_kind = nir_load_var(b, rt.hit_kind);
   out->inst_addr = inst_addr;
   out->prim_addr = nir_pack_64_2x32(b, rqi_load(b, closest, primitive_addr));
   out->sbt_offset = nir_load_var(b, rt.sbt_offset);
   for (unsigned k = 0; k < 8; k++)
      out->hit_attribs[k] = nir_load_var(b, rt.hit_attribs[k]);
}

#define TU_HO_STATE_EMPTY 0u
#define TU_HO_STATE_HIT   1u
#define TU_HO_STATE_MISS  2u

enum ho_var_index {
   ho_index_state,
   ho_index_tlas_addr,
   ho_index_ray_flags,
   ho_index_cull_mask,
   ho_index_sbt_offset,
   ho_index_sbt_stride,
   ho_index_miss_index,
   ho_index_sbt_record_index,
   ho_index_tmin,
   ho_index_tmax,
   ho_index_current_time,
   ho_index_world_origin,
   ho_index_world_direction,
   ho_index_obj_origin,
   ho_index_obj_direction,
   ho_index_prim_id,
   ho_index_geom_id,
   ho_index_inst_id,
   ho_index_inst_custom_idx,
   ho_index_hit_kind,
   ho_index_inst_addr,
   ho_index_prim_addr,
   ho_index_hit_attribs,
};

static const glsl_type *
get_ho_type(void)
{
   struct glsl_struct_field fields[] = {
#define FIELD(_type, _name) \
      [ho_index_##_name] = glsl_struct_field(_type, #_name),
      FIELD(glsl_uint_type(), state)
      FIELD(glsl_uint64_t_type(), tlas_addr)
      FIELD(glsl_uint_type(), ray_flags)
      FIELD(glsl_uint_type(), cull_mask)
      FIELD(glsl_uint_type(), sbt_offset)
      FIELD(glsl_uint_type(), sbt_stride)
      FIELD(glsl_uint_type(), miss_index)
      FIELD(glsl_uint_type(), sbt_record_index)
      FIELD(glsl_float_type(), tmin)
      FIELD(glsl_float_type(), tmax)
      FIELD(glsl_float_type(), current_time)
      FIELD(glsl_vec_type(3), world_origin)
      FIELD(glsl_vec_type(3), world_direction)
      FIELD(glsl_vec_type(3), obj_origin)
      FIELD(glsl_vec_type(3), obj_direction)
      FIELD(glsl_uint_type(), prim_id)
      FIELD(glsl_uint_type(), geom_id)
      FIELD(glsl_uint_type(), inst_id)
      FIELD(glsl_uint_type(), inst_custom_idx)
      FIELD(glsl_uint_type(), hit_kind)
      FIELD(glsl_uint64_t_type(), inst_addr)
      FIELD(glsl_uint64_t_type(), prim_addr)
      FIELD(glsl_array_type(glsl_uint_type(), 8, 0), hit_attribs)
#undef FIELD
   };

   return glsl_struct_type(fields, ARRAY_SIZE(fields), "hit_object", false);
}

#define ho_deref(b, _ho, name) nir_build_deref_struct(b, _ho, ho_index_##name)
#define ho_load_f(b, _ho, name) nir_load_deref(b, ho_deref(b, _ho, name))
#define ho_store_f(b, _ho, name, val, wrmask) \
   nir_store_deref(b, ho_deref(b, _ho, name), val, wrmask)

static void
lower_hit_object_var(nir_shader *shader, nir_function_impl *impl,
                     nir_variable *ho_var, struct hash_table *ht)
{
   const glsl_type *ho_type = glsl_type_wrap_in_arrays(get_ho_type(), ho_var->type);
   nir_variable *v = impl
      ? nir_local_variable_create(impl, ho_type, "hit_object")
      : nir_variable_create(shader, nir_var_shader_temp, ho_type, "hit_object");
   _mesa_hash_table_insert(ht, ho_var, v);
}

static nir_deref_instr *
get_ho_deref(nir_builder *b, struct hash_table *ht, nir_def *def)
{
   nir_deref_instr *deref = nir_def_as_deref(def);
   nir_deref_path path;
   nir_deref_path_init(&path, deref, NULL);
   assert(path.path[0]->deref_type == nir_deref_type_var);

   nir_variable *opaque_var = nir_deref_instr_get_variable(path.path[0]);
   struct hash_entry *entry = _mesa_hash_table_search(ht, opaque_var);
   assert(entry);

   nir_variable *ho_v = static_cast<nir_variable *>(entry->data);
   nir_deref_instr *out = nir_build_deref_var(b, ho_v);
   for (nir_deref_instr **p = &path.path[1]; *p; p++) {
      assert((*p)->deref_type == nir_deref_type_array);
      out = nir_build_deref_array(b, out, (*p)->arr.index.ssa);
   }
   nir_deref_path_finish(&path);
   return out;
}

static void
ho_read_attr_rec(nir_builder *b, nir_deref_instr *d, nir_def *dwords[8],
                 unsigned *byte_off)
{
   const glsl_type *t = d->type;
   if (glsl_type_is_struct_or_ifc(t)) {
      unsigned n = glsl_get_length(t);
      for (unsigned i = 0; i < n; i++)
         ho_read_attr_rec(b, nir_build_deref_struct(b, d, i), dwords, byte_off);
      return;
   }
   if (glsl_type_is_array_or_matrix(t)) {
      unsigned n = glsl_get_length(t);
      for (unsigned i = 0; i < n; i++)
         ho_read_attr_rec(b, nir_build_deref_array_imm(b, d, i), dwords, byte_off);
      return;
   }

   unsigned bits = glsl_get_bit_size(t);
   unsigned comps = glsl_get_vector_elements(t);
   nir_def *val = nir_load_deref(b, d);
   for (unsigned c = 0; c < comps; c++) {
      nir_def *sc = comps > 1 ? nir_channel(b, val, c) : val;
      if (bits == 1) {
         *byte_off = ALIGN_POT(*byte_off, 4);
         unsigned dw = *byte_off / 4;
         if (dw < 8)
            dwords[dw] = nir_b2i32(b, sc);
         *byte_off += 4;
      } else if (bits == 64) {
         *byte_off = ALIGN_POT(*byte_off, 8);
         unsigned dw = *byte_off / 4;
         nir_def *u = nir_unpack_64_2x32(b, sc);
         if (dw < 8)
            dwords[dw] = nir_channel(b, u, 0);
         if (dw + 1 < 8)
            dwords[dw + 1] = nir_channel(b, u, 1);
         *byte_off += 8;
      } else if (bits == 32) {
         *byte_off = ALIGN_POT(*byte_off, 4);
         unsigned dw = *byte_off / 4;
         if (dw < 8)
            dwords[dw] = sc;
         *byte_off += 4;
      } else {
         unsigned sz = MAX2(bits / 8, 1u);
         *byte_off = ALIGN_POT(*byte_off, sz);
         unsigned dw = *byte_off / 4;
         unsigned shift = (*byte_off % 4) * 8;
         if (dw < 8) {
            nir_def *ext = nir_u2u32(b, sc);
            dwords[dw] = nir_bitfield_insert(b, dwords[dw], ext,
                                             nir_imm_int(b, shift),
                                             nir_imm_int(b, bits));
         }
         *byte_off += sz;
      }
   }
}

static void
ho_write_attr_rec(nir_builder *b, nir_deref_instr *d, nir_def *const dwords[8],
                  unsigned *byte_off)
{
   const glsl_type *t = d->type;
   if (glsl_type_is_struct_or_ifc(t)) {
      unsigned n = glsl_get_length(t);
      for (unsigned i = 0; i < n; i++)
         ho_write_attr_rec(b, nir_build_deref_struct(b, d, i), dwords, byte_off);
      return;
   }
   if (glsl_type_is_array_or_matrix(t)) {
      unsigned n = glsl_get_length(t);
      for (unsigned i = 0; i < n; i++)
         ho_write_attr_rec(b, nir_build_deref_array_imm(b, d, i), dwords, byte_off);
      return;
   }

   unsigned bits = glsl_get_bit_size(t);
   unsigned comps = glsl_get_vector_elements(t);
   nir_def *elems[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < comps; c++) {
      if (bits == 1) {
         *byte_off = ALIGN_POT(*byte_off, 4);
         unsigned dw = *byte_off / 4;
         elems[c] = dw < 8 ? nir_ine_imm(b, dwords[dw], 0) : nir_imm_false(b);
         *byte_off += 4;
      } else if (bits == 64) {
         *byte_off = ALIGN_POT(*byte_off, 8);
         unsigned dw = *byte_off / 4;
         nir_def *lo = dw < 8 ? dwords[dw] : nir_imm_int(b, 0);
         nir_def *hi = (dw + 1) < 8 ? dwords[dw + 1] : nir_imm_int(b, 0);
         elems[c] = nir_pack_64_2x32_split(b, lo, hi);
         *byte_off += 8;
      } else if (bits == 32) {
         *byte_off = ALIGN_POT(*byte_off, 4);
         unsigned dw = *byte_off / 4;
         elems[c] = dw < 8 ? dwords[dw] : nir_imm_int(b, 0);
         *byte_off += 4;
      } else {
         unsigned sz = MAX2(bits / 8, 1u);
         *byte_off = ALIGN_POT(*byte_off, sz);
         unsigned dw = *byte_off / 4;
         unsigned shift = (*byte_off % 4) * 8;
         nir_def *ext = dw < 8 ? nir_ubitfield_extract_imm(b, dwords[dw], shift, bits)
                               : nir_imm_int(b, 0);
         elems[c] = bits == 8 ? nir_u2u8(b, ext) : nir_u2u16(b, ext);
         *byte_off += sz;
      }
   }
   nir_def *res = comps > 1 ? nir_vec(b, elems, comps) : elems[0];
   nir_store_deref(b, d, res, BITFIELD_MASK(comps));
}

static nir_def *
ho_unwrap_as_desc(nir_def *def)
{
   while (def) {
      nir_instr *parent = nir_def_instr(def);
      if (parent->type == nir_instr_type_intrinsic) {
         nir_intrinsic_op op = nir_instr_as_intrinsic(parent)->intrinsic;
         if (op == nir_intrinsic_load_vulkan_descriptor ||
             op == nir_intrinsic_load_heap_descriptor)
            return def;
         return NULL;
      }
      if (parent->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(parent);
         if (alu->op == nir_op_mov || alu->op == nir_op_u2u64) {
            def = alu->src[0].src.ssa;
            continue;
         }
      }
      break;
   }
   return NULL;
}

static void
ho_resolve_tlas(nir_builder *b, nir_def *accel,
                nir_def **tlas64_out, nir_def **tlas_base_out, nir_def **uav_out)
{
   nir_def *desc = ho_unwrap_as_desc(accel);
   if (desc) {
      nir_def *self_ptr = nir_load_uav_ir3(
         b, 2, 32, desc,
         nir_vec2(b, nir_imm_int(b, 0),
                  nir_imm_int(b, offsetof(struct tu_accel_struct_header, self_ptr) / 4)),
         .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
         .align_mul = 256);
      *uav_out = desc;
      *tlas_base_out = self_ptr;
      *tlas64_out = nir_pack_64_2x32(b, self_ptr);
   } else if (accel->bit_size == 32 && accel->num_components == 2) {
      *uav_out = NULL;
      *tlas_base_out = accel;
      *tlas64_out = nir_pack_64_2x32(b, accel);
   } else {
      *uav_out = NULL;
      *tlas64_out = accel;
      *tlas_base_out = nir_unpack_64_2x32(b, accel);
   }
}

static void
ho_compute_obj_ray(nir_builder *b, nir_def *inst_addr, nir_def *is_hit,
                   nir_def *worig, nir_def *wdir,
                   nir_def **oorig_out, nir_def **odir_out)
{
   nir_def *zero3 = nir_imm_vec3(b, 0.0f, 0.0f, 0.0f);
   nir_def *oo = zero3, *od = zero3;
   nir_push_if(b, nir_iand(b, is_hit, nir_ine_imm(b, inst_addr, 0)));
   {
      nir_def *wto_rows[3];
      for (unsigned r = 0; r < 3; r++) {
         wto_rows[r] = nir_load_global(
            b, 4, 32,
            nir_iadd_imm(b, inst_addr,
                         offsetof(struct tu_instance_descriptor, wto_matrix.values) + r * 16),
            .access = static_cast<gl_access_qualifier>(
               ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
            .align_mul = 16);
      }
      oo = tu_nir_build_vec3_mat_mult(b, worig, wto_rows, true);
      od = tu_nir_build_vec3_mat_mult(b, wdir, wto_rows, false);
   }
   nir_pop_if(b, NULL);
   *oorig_out = nir_if_phi(b, oo, zero3);
   *odir_out = nir_if_phi(b, od, zero3);
}

static void
ho_init_empty_fields(nir_builder *b, nir_deref_instr *ho)
{
   nir_def *z1 = nir_imm_int(b, 0);
   nir_def *z64 = nir_imm_int64(b, 0);
   nir_def *z3 = nir_imm_vec3(b, 0.0f, 0.0f, 0.0f);
   ho_store_f(b, ho, state, z1, 0x1);
   ho_store_f(b, ho, tlas_addr, z64, 0x1);
   ho_store_f(b, ho, ray_flags, z1, 0x1);
   ho_store_f(b, ho, cull_mask, z1, 0x1);
   ho_store_f(b, ho, sbt_offset, z1, 0x1);
   ho_store_f(b, ho, sbt_stride, z1, 0x1);
   ho_store_f(b, ho, miss_index, z1, 0x1);
   ho_store_f(b, ho, sbt_record_index, z1, 0x1);
   ho_store_f(b, ho, tmin, nir_imm_float(b, 0.0f), 0x1);
   ho_store_f(b, ho, tmax, nir_imm_float(b, 0.0f), 0x1);
   ho_store_f(b, ho, current_time, nir_imm_float(b, 0.0f), 0x1);
   ho_store_f(b, ho, world_origin, z3, 0x7);
   ho_store_f(b, ho, world_direction, z3, 0x7);
   ho_store_f(b, ho, obj_origin, z3, 0x7);
   ho_store_f(b, ho, obj_direction, z3, 0x7);
   ho_store_f(b, ho, prim_id, z1, 0x1);
   ho_store_f(b, ho, geom_id, z1, 0x1);
   ho_store_f(b, ho, inst_id, z1, 0x1);
   ho_store_f(b, ho, inst_custom_idx, z1, 0x1);
   ho_store_f(b, ho, hit_kind, z1, 0x1);
   ho_store_f(b, ho, inst_addr, z64, 0x1);
   ho_store_f(b, ho, prim_addr, z64, 0x1);
   nir_deref_instr *ha = ho_deref(b, ho, hit_attribs);
   for (unsigned k = 0; k < 8; k++)
      nir_store_deref(b, nir_build_deref_array_imm(b, ha, k), z1, 0x1);
}

static nir_def *
lower_ho_load(nir_builder *b, struct hash_table *ho_ht, nir_intrinsic_instr *intr)
{
   nir_deref_instr *ho = get_ho_deref(b, ho_ht, intr->src[0].ssa);
   nir_ho_value val = (nir_ho_value)nir_intrinsic_base(intr);
   uint32_t col = nir_intrinsic_column(intr);

   switch (val) {
   case nir_ho_value_is_empty:
      return nir_ieq_imm(b, ho_load_f(b, ho, state), TU_HO_STATE_EMPTY);
   case nir_ho_value_is_hit:
      return nir_ieq_imm(b, ho_load_f(b, ho, state), TU_HO_STATE_HIT);
   case nir_ho_value_is_miss:
      return nir_ieq_imm(b, ho_load_f(b, ho, state), TU_HO_STATE_MISS);
   case nir_ho_value_current_time:
      return ho_load_f(b, ho, current_time);
   case nir_ho_value_ray_flags:
      return ho_load_f(b, ho, ray_flags);
   case nir_ho_value_tmin:
      return ho_load_f(b, ho, tmin);
   case nir_ho_value_tmax:
      return ho_load_f(b, ho, tmax);
   case nir_ho_value_world_ray_origin:
      return ho_load_f(b, ho, world_origin);
   case nir_ho_value_world_ray_direction:
      return ho_load_f(b, ho, world_direction);
   case nir_ho_value_object_ray_origin:
      return ho_load_f(b, ho, obj_origin);
   case nir_ho_value_object_ray_direction:
      return ho_load_f(b, ho, obj_direction);
   case nir_ho_value_instance_id:
      return ho_load_f(b, ho, inst_id);
   case nir_ho_value_instance_custom_index:
      return ho_load_f(b, ho, inst_custom_idx);
   case nir_ho_value_geometry_index:
      return ho_load_f(b, ho, geom_id);
   case nir_ho_value_primitive_index:
      return ho_load_f(b, ho, prim_id);
   case nir_ho_value_hit_kind:
      return ho_load_f(b, ho, hit_kind);
   case nir_ho_value_sbt_record_index:
      return ho_load_f(b, ho, sbt_record_index);
   case nir_ho_value_shader_record_buffer_handle:
      return nir_ho_shader_record_handle(b, ho_load_f(b, ho, state),
                                         ho_load_f(b, ho, sbt_record_index));
   case nir_ho_value_object_to_world:
   case nir_ho_value_world_to_object: {
      nir_def *inst_addr = ho_load_f(b, ho, inst_addr);
      nir_def *is_hit = nir_ieq_imm(b, ho_load_f(b, ho, state), TU_HO_STATE_HIT);
      nir_def *zero3 = nir_imm_vec3(b, 0.0f, 0.0f, 0.0f);
      nir_def *res = zero3;
      unsigned mat_off = val == nir_ho_value_object_to_world
         ? offsetof(struct tu_instance_descriptor, otw_matrix.values)
         : offsetof(struct tu_instance_descriptor, wto_matrix.values);
      nir_push_if(b, nir_iand(b, is_hit, nir_ine_imm(b, inst_addr, 0)));
      {
         nir_def *rows[3];
         for (unsigned r = 0; r < 3; r++) {
            rows[r] = nir_load_global(
               b, 4, 32, nir_iadd_imm(b, inst_addr, mat_off + r * 16),
               .access = static_cast<gl_access_qualifier>(
                  ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
               .align_mul = 16);
         }
         res = nir_vec3(b, nir_channel(b, rows[0], col),
                        nir_channel(b, rows[1], col),
                        nir_channel(b, rows[2], col));
      }
      nir_pop_if(b, NULL);
      return nir_if_phi(b, res, zero3);
   }
   case nir_ho_value_triangle_vertex_positions: {
      nir_def *prim_addr = ho_load_f(b, ho, prim_addr);
      nir_def *is_hit = nir_ieq_imm(b, ho_load_f(b, ho, state), TU_HO_STATE_HIT);
      nir_def *zero3 = nir_imm_vec3(b, 0.0f, 0.0f, 0.0f);
      nir_def *res = zero3;
      nir_push_if(b, nir_iand(b, is_hit, nir_ine_imm(b, prim_addr, 0)));
      {
         res = nir_load_global(
            b, 3, 32,
            nir_iadd_imm(b, prim_addr,
                         offsetof(struct tu_leaf_node, coords) + col * 3 * sizeof(float)),
            .access = static_cast<gl_access_qualifier>(
               ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
            .align_mul = sizeof(struct tu_leaf_node),
            .align_offset = (offsetof(struct tu_leaf_node, coords) +
                             col * 3 * sizeof(float)) % sizeof(struct tu_leaf_node));
      }
      nir_pop_if(b, NULL);
      return nir_if_phi(b, res, zero3);
   }
   default:
      UNREACHABLE("Invalid nir_ho_value");
   }
}

static void
lower_ho_instr(nir_builder *b, struct hash_table *query_ht,
               struct hash_table *ho_ht, nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_ho_record_empty: {
      nir_deref_instr *ho = get_ho_deref(b, ho_ht, intr->src[0].ssa);
      ho_init_empty_fields(b, ho);
      break;
   }

   case nir_intrinsic_ho_record_miss: {
      nir_deref_instr *ho = get_ho_deref(b, ho_ht, intr->src[0].ssa);
      ho_init_empty_fields(b, ho);
      ho_store_f(b, ho, state, nir_imm_int(b, TU_HO_STATE_MISS), 0x1);
      ho_store_f(b, ho, ray_flags, intr->src[1].ssa, 0x1);
      ho_store_f(b, ho, miss_index, intr->src[2].ssa, 0x1);
      ho_store_f(b, ho, sbt_record_index, intr->src[2].ssa, 0x1);
      ho_store_f(b, ho, world_origin, intr->src[3].ssa, 0x7);
      ho_store_f(b, ho, tmin, intr->src[4].ssa, 0x1);
      ho_store_f(b, ho, world_direction, intr->src[5].ssa, 0x7);
      ho_store_f(b, ho, tmax, intr->src[6].ssa, 0x1);
      ho_store_f(b, ho, current_time, intr->src[7].ssa, 0x1);
      break;
   }

   case nir_intrinsic_ho_record_hit: {
      nir_deref_instr *ho = get_ho_deref(b, ho_ht, intr->src[0].ssa);
      nir_def *accel = intr->src[1].ssa;
      nir_def *inst_id = intr->src[2].ssa;
      nir_def *prim_id = intr->src[3].ssa;
      nir_def *geom_id = intr->src[4].ssa;
      nir_def *hit_kind = intr->src[5].ssa;
      nir_def *sbt_off_idx = intr->src[6].ssa;
      nir_def *sbt_stride = intr->src[7].ssa;
      nir_def *worig = intr->src[8].ssa;
      nir_def *tmin_v = intr->src[9].ssa;
      nir_def *wdir = intr->src[10].ssa;
      nir_def *tmax_v = intr->src[11].ssa;
      nir_def *cur_time = intr->src[12].ssa;
      nir_deref_instr *attr_d = nir_def_as_deref(intr->src[13].ssa);
      bool with_index = (nir_intrinsic_flags(intr) & 1u) != 0;

      ho_init_empty_fields(b, ho);
      nir_def *tlas64 = NULL, *tlas_base = NULL, *uav_idx = NULL;
      ho_resolve_tlas(b, accel, &tlas64, &tlas_base, &uav_idx);

      nir_def *z1 = nir_imm_int(b, 0);
      nir_def *ci = z1, *inst_sbt = z1;
      nir_push_if(b, nir_ine_imm(b, tlas64, 0));
      {
         ci = load_instance(b, tlas_base, uav_idx, (gl_access_qualifier)0,
                            inst_id, custom_instance_index, 1);
         inst_sbt = nir_iand_imm(
            b, load_instance(b, tlas_base, uav_idx, (gl_access_qualifier)0,
                             inst_id, sbt_offset_and_flags, 1),
            0xffffffu);
      }
      nir_pop_if(b, NULL);
      ci = nir_if_phi(b, ci, z1);
      inst_sbt = nir_if_phi(b, inst_sbt, z1);

      nir_def *inst_addr = nir_bcsel(
         b, nir_ine_imm(b, tlas64, 0),
         nir_iadd(b, tlas64,
                  nir_imul_imm(b, nir_u2u64(b, nir_iadd_imm(b, inst_id, 1)), AS_RECORD_SIZE)),
         nir_imm_int64(b, 0));
      nir_def *sbt_idx = with_index
         ? sbt_off_idx
         : nir_iadd(b, nir_iadd(b, sbt_off_idx, nir_imul(b, sbt_stride, geom_id)), inst_sbt);

      nir_def *oorig = NULL, *odir = NULL;
      ho_compute_obj_ray(b, inst_addr, nir_imm_true(b), worig, wdir, &oorig, &odir);

      nir_def *dwords[8];
      for (unsigned k = 0; k < 8; k++)
         dwords[k] = z1;
      unsigned byte_off = 0;
      ho_read_attr_rec(b, attr_d, dwords, &byte_off);

      ho_store_f(b, ho, state, nir_imm_int(b, TU_HO_STATE_HIT), 0x1);
      ho_store_f(b, ho, tlas_addr, tlas64, 0x1);
      ho_store_f(b, ho, sbt_offset, with_index ? z1 : sbt_off_idx, 0x1);
      ho_store_f(b, ho, sbt_stride, sbt_stride, 0x1);
      ho_store_f(b, ho, sbt_record_index, sbt_idx, 0x1);
      ho_store_f(b, ho, world_origin, worig, 0x7);
      ho_store_f(b, ho, tmin, tmin_v, 0x1);
      ho_store_f(b, ho, world_direction, wdir, 0x7);
      ho_store_f(b, ho, tmax, tmax_v, 0x1);
      ho_store_f(b, ho, current_time, cur_time, 0x1);
      ho_store_f(b, ho, obj_origin, oorig, 0x7);
      ho_store_f(b, ho, obj_direction, odir, 0x7);
      ho_store_f(b, ho, prim_id, prim_id, 0x1);
      ho_store_f(b, ho, geom_id, geom_id, 0x1);
      ho_store_f(b, ho, inst_id, inst_id, 0x1);
      ho_store_f(b, ho, inst_custom_idx, ci, 0x1);
      ho_store_f(b, ho, hit_kind, hit_kind, 0x1);
      ho_store_f(b, ho, inst_addr, inst_addr, 0x1);
      nir_deref_instr *ha = ho_deref(b, ho, hit_attribs);
      for (unsigned k = 0; k < 8; k++)
         nir_store_deref(b, nir_build_deref_array_imm(b, ha, k), dwords[k], 0x1);
      break;
   }

   case nir_intrinsic_ho_record_from_query: {
      nir_deref_instr *ho = get_ho_deref(b, ho_ht, intr->src[0].ssa);
      nir_deref_instr *rq = get_rq_deref(b, query_ht, intr->src[1].ssa, NULL);
      nir_def *sbt_idx = intr->src[2].ssa;
      nir_deref_instr *attr_d = nir_def_as_deref(intr->src[3].ssa);
      nir_def *hk_arg = intr->src[4].ssa;
      gl_access_qualifier access;
      nir_def *uav_idx = get_uav_index(&intr->instr, query_ht, &access);
      nir_def *tlas_base = rq_load(b, rq, accel_struct_base);
      nir_deref_instr *closest = rq_deref(b, rq, closest);

      nir_def *tf = rqi_load(b, closest, type_flags);
      nir_def *no_hit = nir_test_mask(b, tf, TU_INTERSECTION_TYPE_NO_INTERSECTION);
      nir_def *has_hit = nir_inot(b, no_hit);
      nir_def *is_aabb = nir_test_mask(b, tf, TU_INTERSECTION_TYPE_AABB);
      nir_def *front_face = nir_inot(b, nir_test_mask(b, tf, TU_INTERSECTION_BACK_FACE));

      ho_init_empty_fields(b, ho);
      nir_def *raw_flags = rq_load(b, rq, flags);
      ho_store_f(b, ho, ray_flags, nir_ubitfield_extract_imm(b, raw_flags, 4, 12), 0x1);
      ho_store_f(b, ho, cull_mask, nir_ubitfield_extract_imm(b, raw_flags, 16, 8), 0x1);
      ho_store_f(b, ho, tmin, rq_load(b, rq, tmin), 0x1);
      ho_store_f(b, ho, world_origin, rq_load(b, rq, world_origin), 0x7);
      ho_store_f(b, ho, world_direction, rq_load(b, rq, world_direction), 0x7);

      nir_push_if(b, has_hit);
      {
         nir_def *tlas64 = uav_idx
            ? nir_pack_64_2x32(b, load_tlas(b, tlas_base, uav_idx, access, nir_imm_int(b, 0),
                                            offsetof(struct tu_accel_struct_header, self_ptr), 2))
            : nir_pack_64_2x32(b, tlas_base);
         nir_def *inst_id = rqi_load(b, closest, instance);
         nir_def *ci = load_instance(b, tlas_base, uav_idx, access, inst_id, custom_instance_index, 1);
         nir_def *inst_addr = nir_bcsel(
            b, nir_ine_imm(b, tlas64, 0),
            nir_iadd(b, tlas64, nir_imul_imm(b, nir_u2u64(b, nir_iadd_imm(b, inst_id, 1)), AS_RECORD_SIZE)),
            nir_imm_int64(b, 0));
         nir_def *hk = nir_bcsel(b, is_aabb, hk_arg,
                                 nir_bcsel(b, front_face, nir_imm_int(b, 0xFE), nir_imm_int(b, 0xFF)));

         ho_store_f(b, ho, state, nir_imm_int(b, TU_HO_STATE_HIT), 0x1);
         ho_store_f(b, ho, tlas_addr, tlas64, 0x1);
         ho_store_f(b, ho, sbt_record_index, sbt_idx, 0x1);
         ho_store_f(b, ho, tmax, rqi_load(b, closest, t), 0x1);
         ho_store_f(b, ho, obj_origin, rqi_load(b, closest, origin), 0x7);
         ho_store_f(b, ho, obj_direction, rqi_load(b, closest, direction), 0x7);
         ho_store_f(b, ho, prim_id, rqi_load(b, closest, primitive_id), 0x1);
         ho_store_f(b, ho, geom_id, rqi_load(b, closest, geometry_id), 0x1);
         ho_store_f(b, ho, inst_id, inst_id, 0x1);
         ho_store_f(b, ho, inst_custom_idx, ci, 0x1);
         ho_store_f(b, ho, hit_kind, hk, 0x1);
         ho_store_f(b, ho, inst_addr, inst_addr, 0x1);
         ho_store_f(b, ho, prim_addr, nir_pack_64_2x32(b, rqi_load(b, closest, primitive_addr)), 0x1);

         nir_def *bary = rqi_load(b, closest, barycentrics);
         nir_def *tri_d0 = nir_channel(b, bary, 0);
         nir_def *tri_d1 = nir_channel(b, bary, 1);
         nir_def *aabb_dw[8];
         for (unsigned k = 0; k < 8; k++)
            aabb_dw[k] = nir_imm_int(b, 0);
         nir_push_if(b, is_aabb);
         {
            unsigned boff = 0;
            ho_read_attr_rec(b, attr_d, aabb_dw, &boff);
         }
         nir_pop_if(b, NULL);
         nir_deref_instr *ha = ho_deref(b, ho, hit_attribs);
         for (unsigned k = 0; k < 8; k++) {
            nir_def *v = nir_bcsel(b, is_aabb, aabb_dw[k],
                                   k == 0 ? tri_d0 : (k == 1 ? tri_d1 : nir_imm_int(b, 0)));
            nir_store_deref(b, nir_build_deref_array_imm(b, ha, k), v, 0x1);
         }
      }
      nir_pop_if(b, NULL);
      break;
   }

   case nir_intrinsic_ho_set_sbt_record_index: {
      nir_deref_instr *ho = get_ho_deref(b, ho_ht, intr->src[0].ssa);
      ho_store_f(b, ho, sbt_record_index, intr->src[1].ssa, 0x1);
      break;
   }

   case nir_intrinsic_ho_get_attributes: {
      nir_deref_instr *ho = get_ho_deref(b, ho_ht, intr->src[0].ssa);
      nir_deref_instr *attr_d = nir_def_as_deref(intr->src[1].ssa);
      nir_deref_instr *ha = ho_deref(b, ho, hit_attribs);
      nir_def *dwords[8];
      for (unsigned k = 0; k < 8; k++)
         dwords[k] = nir_load_deref(b, nir_build_deref_array_imm(b, ha, k));
      unsigned boff = 0;
      ho_write_attr_rec(b, attr_d, dwords, &boff);
      break;
   }

   case nir_intrinsic_ho_trace_ray_op: {
      nir_deref_instr *ho = get_ho_deref(b, ho_ht, intr->src[0].ssa);
      nir_def *accel = intr->src[1].ssa;
      nir_def *rflags = intr->src[2].ssa;
      nir_def *cmask = intr->src[3].ssa;
      nir_def *sbt_off = intr->src[4].ssa;
      nir_def *sbt_stride = intr->src[5].ssa;
      nir_def *miss_idx = intr->src[6].ssa;
      nir_def *worig = intr->src[7].ssa;
      nir_def *tmin_v = intr->src[8].ssa;
      nir_def *wdir = intr->src[9].ssa;
      nir_def *tmax_v = intr->src[10].ssa;
      nir_def *cur_time = intr->src[11].ssa;
      nir_def *payload_def = intr->src[12].ssa;

      nir_ho_trace_ray_call(b, accel, rflags, cmask, sbt_off, sbt_stride,
                            miss_idx, worig, tmin_v, wdir, tmax_v, payload_def);
      nir_def *res = nir_ho_load_trace_result(b);
      nir_def *attribs = nir_ho_load_trace_attribs(b, res);

      nir_def *meta = nir_channel(b, res, 0);
      nir_def *st_val = nir_iand_imm(b, meta, 0xffu);
      nir_def *hk = nir_ubitfield_extract_imm(b, meta, 8, 8);
      nir_def *inst_addr = nir_pack_64_2x32_split(b, nir_channel(b, res, 7), nir_channel(b, res, 8));
      nir_def *prim_addr = nir_pack_64_2x32_split(b, nir_channel(b, res, 9), nir_channel(b, res, 10));
      nir_def *tlas_addr = nir_pack_64_2x32_split(b, nir_channel(b, res, 11), nir_channel(b, res, 12));
      nir_def *is_hit = nir_ieq_imm(b, st_val, TU_HO_STATE_HIT);

      nir_def *oorig = NULL, *odir = NULL;
      ho_compute_obj_ray(b, inst_addr, is_hit, worig, wdir, &oorig, &odir);

      ho_store_f(b, ho, state, st_val, 0x1);
      ho_store_f(b, ho, tlas_addr, tlas_addr, 0x1);
      ho_store_f(b, ho, ray_flags, rflags, 0x1);
      ho_store_f(b, ho, cull_mask, cmask, 0x1);
      ho_store_f(b, ho, sbt_offset, sbt_off, 0x1);
      ho_store_f(b, ho, sbt_stride, sbt_stride, 0x1);
      ho_store_f(b, ho, miss_index, miss_idx, 0x1);
      ho_store_f(b, ho, sbt_record_index, nir_channel(b, res, 1), 0x1);
      ho_store_f(b, ho, tmin, tmin_v, 0x1);
      ho_store_f(b, ho, tmax, nir_channel(b, res, 2), 0x1);
      ho_store_f(b, ho, current_time, cur_time, 0x1);
      ho_store_f(b, ho, world_origin, worig, 0x7);
      ho_store_f(b, ho, world_direction, wdir, 0x7);
      ho_store_f(b, ho, obj_origin, oorig, 0x7);
      ho_store_f(b, ho, obj_direction, odir, 0x7);
      ho_store_f(b, ho, prim_id, nir_channel(b, res, 3), 0x1);
      ho_store_f(b, ho, geom_id, nir_channel(b, res, 4), 0x1);
      ho_store_f(b, ho, inst_id, nir_channel(b, res, 5), 0x1);
      ho_store_f(b, ho, inst_custom_idx, nir_channel(b, res, 6), 0x1);
      ho_store_f(b, ho, hit_kind, hk, 0x1);
      ho_store_f(b, ho, inst_addr, inst_addr, 0x1);
      ho_store_f(b, ho, prim_addr, prim_addr, 0x1);
      nir_deref_instr *ha = ho_deref(b, ho, hit_attribs);
      for (unsigned k = 0; k < 8; k++)
         nir_store_deref(b, nir_build_deref_array_imm(b, ha, k), nir_channel(b, attribs, k), 0x1);
      break;
   }

   case nir_intrinsic_ho_execute_shader_op: {
      nir_deref_instr *ho = get_ho_deref(b, ho_ht, intr->src[0].ssa);
      nir_def *payload_def = intr->src[1].ssa;

      nir_def *st_val = ho_load_f(b, ho, state);
      nir_def *hk = ho_load_f(b, ho, hit_kind);
      nir_def *inst_u = nir_unpack_64_2x32(b, ho_load_f(b, ho, inst_addr));
      nir_def *prim_u = nir_unpack_64_2x32(b, ho_load_f(b, ho, prim_addr));
      nir_def *worig = ho_load_f(b, ho, world_origin);
      nir_def *wdir = ho_load_f(b, ho, world_direction);
      nir_def *oorig = ho_load_f(b, ho, obj_origin);
      nir_def *odir = ho_load_f(b, ho, obj_direction);
      nir_deref_instr *ha_d = ho_deref(b, ho, hit_attribs);
      nir_def *ha[8];
      for (unsigned k = 0; k < 8; k++)
         ha[k] = nir_load_deref(b, nir_build_deref_array_imm(b, ha_d, k));

      nir_def *s0 = nir_vec4(b, nir_ior(b, nir_iand_imm(b, st_val, 0xffu), nir_ishl_imm(b, hk, 8)),
                             ho_load_f(b, ho, sbt_record_index), ho_load_f(b, ho, tmax),
                             ho_load_f(b, ho, prim_id));
      nir_def *s1 = nir_vec4(b, ho_load_f(b, ho, geom_id), ho_load_f(b, ho, inst_id),
                             ho_load_f(b, ho, inst_custom_idx), ho_load_f(b, ho, ray_flags));
      nir_def *s2 = nir_vec4(b, nir_channel(b, inst_u, 0), nir_channel(b, inst_u, 1),
                             nir_channel(b, prim_u, 0), nir_channel(b, prim_u, 1));
      nir_def *s3 = nir_vec4(b, ho_load_f(b, ho, cull_mask), ho_load_f(b, ho, tmin),
                             nir_channel(b, worig, 0), nir_channel(b, worig, 1));
      nir_def *s4 = nir_vec4(b, nir_channel(b, worig, 2), nir_channel(b, wdir, 0),
                             nir_channel(b, wdir, 1), nir_channel(b, wdir, 2));
      nir_def *s5 = nir_vec4(b, nir_channel(b, oorig, 0), nir_channel(b, oorig, 1),
                             nir_channel(b, oorig, 2), nir_channel(b, odir, 0));
      nir_def *s6 = nir_vec4(b, nir_channel(b, odir, 1), nir_channel(b, odir, 2), ha[0], ha[1]);
      nir_def *s7 = nir_vec4(b, ha[2], ha[3], ha[4], ha[5]);
      nir_def *s8 = nir_vec4(b, ha[6], ha[7], nir_imm_int(b, 0), nir_imm_int(b, 0));

      nir_def *token = nir_ho_prepare_exec(b, s0, s1, s2, s3, s4, s5, s6, s7, s8);
      nir_ho_execute_shader(b, token, payload_def);
      break;
   }

   default:
      UNREACHABLE("Unsupported hit object intrinsic!");
   }
}

bool
tu_nir_lower_ray_queries(nir_shader *shader, bool allow_omm,
                         bool use_lds_stack, uint32_t max_lds_size)
{
   bool has_ho = false;
   nir_foreach_variable_in_list (var, &shader->variables) {
      if (var->data.hit_object) {
         has_ho = true;
         break;
      }
   }
   if (!has_ho) {
      nir_foreach_function (function, shader) {
         if (!function->impl)
            continue;
         nir_foreach_variable_in_list (var, &function->impl->locals) {
            if (var->data.hit_object) {
               has_ho = true;
               break;
            }
         }
         if (has_ho)
            break;
      }
   }
   if (shader->info.ray_queries == 0 && !has_ho)
      return false;

   bool progress = false;
   struct hash_table *query_ht = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *ho_ht = _mesa_pointer_hash_table_create(NULL);

   nir_foreach_variable_in_list (var, &shader->variables) {
      if (var->data.ray_query) {
         lower_ray_query(shader, NULL, var, query_ht);
         progress = true;
      } else if (var->data.hit_object) {
         lower_hit_object_var(shader, NULL, var, ho_ht);
         progress = true;
      }
   }

   nir_foreach_function (function, shader) {
      if (!function->impl)
         continue;

      nir_builder builder = nir_builder_create(function->impl);

      nir_foreach_variable_in_list (var, &function->impl->locals) {
         if (var->data.ray_query) {
            lower_ray_query(shader, function->impl, var, query_ht);
            progress = true;
         } else if (var->data.hit_object) {
            lower_hit_object_var(shader, function->impl, var, ho_ht);
            progress = true;
         }
      }

      if (shader->info.ray_queries > 0)
         calc_uav_index(function->impl, query_ht);

      struct tu_rq_lds_ctx lds_ctx = {};
      if (use_lds_stack && shader->info.ray_queries > 0) {
         unsigned wg_size = 0;
         if (can_share_lds_stack(shader, query_ht, max_lds_size,
                                 MAX_STACK_DEPTH_LDS, &wg_size)) {
            const struct glsl_type *arr_t =
               glsl_array_type(glsl_uint_type(), wg_size * MAX_STACK_DEPTH_LDS, 0);
            lds_ctx.enabled = true;
            lds_ctx.depth = MAX_STACK_DEPTH_LDS;
            lds_ctx.wg_size = wg_size;
            lds_ctx.base =
               nir_variable_create(shader, nir_var_mem_shared, arr_t, "__tu_rq_lds_base");
            lds_ctx.base->data.how_declared = nir_var_hidden;
            lds_ctx.children =
               nir_variable_create(shader, nir_var_mem_shared, arr_t, "__tu_rq_lds_children");
            lds_ctx.children->data.how_declared = nir_var_hidden;
         }
      }

      nir_foreach_block (block, function->impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);

            if (nir_intrinsic_is_ray_query(intrinsic->intrinsic)) {
               builder.cursor = nir_before_instr(instr);

               nir_def *new_dest = NULL;

               switch (intrinsic->intrinsic) {
               case nir_intrinsic_rq_confirm_intersection:
                  lower_rq_confirm_intersection(&builder, query_ht, intrinsic);
                  break;
               case nir_intrinsic_rq_generate_intersection:
                  lower_rq_generate_intersection(&builder, query_ht, intrinsic);
                  break;
               case nir_intrinsic_rq_initialize:
                  lower_rq_initialize(&builder, query_ht, intrinsic);
                  break;
               case nir_intrinsic_rq_load:
                  new_dest = lower_rq_load(&builder, query_ht, intrinsic);
                  break;
               case nir_intrinsic_rq_proceed:
                  new_dest = lower_rq_proceed(&builder, query_ht, intrinsic, allow_omm, &lds_ctx);
                  break;
               case nir_intrinsic_rq_terminate:
                  lower_rq_terminate(&builder, query_ht, intrinsic);
                  break;
               default:
                  UNREACHABLE("Unsupported ray query intrinsic!");
               }

               if (new_dest)
                  nir_def_rewrite_uses(&intrinsic->def, new_dest);

               nir_instr_remove(instr);
               nir_instr_free(instr);

               progress = true;
            } else if (nir_intrinsic_is_hit_object(intrinsic->intrinsic)) {
               builder.cursor = nir_before_instr(instr);

               if (intrinsic->intrinsic == nir_intrinsic_ho_load) {
                  nir_def *new_dest = lower_ho_load(&builder, ho_ht, intrinsic);
                  nir_def_rewrite_uses(&intrinsic->def, new_dest);
               } else {
                  lower_ho_instr(&builder, query_ht, ho_ht, intrinsic);
               }

               nir_instr_remove(instr);
               nir_instr_free(instr);

               progress = true;
            }
         }
      }

      nir_progress(true, function->impl, nir_metadata_none);
   }

   ralloc_free(ho_ht);
   ralloc_free(query_ht);

   if (progress)
      nir_lower_continue_constructs(shader);

   return progress;
}

