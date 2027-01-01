/*
 * Copyright © 2026 code002-2 (https://github.com/Project-ChromaOS/Mesa-Chromaos)
 * Copyright © 2026 ChromaOS Contributors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "tu_pipeline.h"

#include "nir.h"
#include "nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/spirv/nir_spirv.h"
#include <malloc.h>
#include "util/blob.h"
#include "util/mesa-blake3.h"
#include "util/simple_mtx.h"
#include "util/u_math.h"
#include "vk_meta.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"
#include "vk_sampler.h"
#include "vk_shader_module.h"

#include "bvh/tu_bvh_defines.h"
#include "tu_cmd_buffer.h"
#include "tu_cs.h"
#include "tu_device.h"
#include "tu_shader.h"
#include "ir3/ir3_nir.h"
#include "common/freedreno_gpu_event.h"

#define TU_RT_FRAME_HEADER_SIZE 16

static const char chromavk_rt_author[] __attribute__((used, retain)) =
   "ChromaVK RT Stack by code002-2 (https://github.com/Project-ChromaOS/Mesa-Chromaos)";
#define TU_RT_GROUP_MAGIC 0x4348524d52543031ULL

struct tu_rt_prep_consts {
   uint64_t dst_cmd2;
   uint64_t dst_dispatch;
   uint64_t src_dims;
   uint64_t raygen_addr;
   uint64_t raygen_size;
   uint64_t miss_addr;
   uint64_t miss_size;
   uint64_t miss_stride;
   uint64_t hit_addr;
   uint64_t hit_size;
   uint64_t hit_stride;
   uint64_t call_addr;
   uint64_t call_size;
   uint64_t call_stride;
   uint32_t is_indirect2;
   uint32_t pad;
};
static_assert(sizeof(struct tu_rt_prep_consts) <= 256);

struct tu_rt_mono_stage_pcs {
   uint32_t entry_pc;
   uint32_t resume_base;
};

struct tu_rt_mono_state {
   nir_shader *cs;
   nir_builder *b;
   struct tu_ray_tracing_pipeline *pipeline;
   VkPipelineCreateFlags2KHR create_flags;

   /* Global shader_temp state shared across all inlined stages */
   nir_variable *cmd2_iova;
   nir_variable *fiber_stack_base;
   nir_variable *pc;
   nir_variable *sp;
   nir_variable *payload_offset;
   nir_variable *did_call;

   /* Inline hit/isec temp frame pointers */
   nir_variable *ahit_sp;
   nir_variable *isec_sp;
   nir_variable *ahit_payload_offset;

   /* Current ray / hit / candidate system values */
   nir_variable *shader_record_ptr;
   nir_variable *world_origin;
   nir_variable *world_direction;
   nir_variable *obj_origin;
   nir_variable *obj_direction;
   nir_variable *tmin;
   nir_variable *tmax;
   nir_variable *ray_flags;
   nir_variable *cull_mask;
   nir_variable *prim_id;
   nir_variable *geom_id;
   nir_variable *inst_id;
   nir_variable *inst_custom_idx;
   nir_variable *hit_kind;
   nir_variable *inst_addr;
   nir_variable *prim_addr;
   nir_variable *hit_attribs[8];

   /* AnyHit / Intersection inline control */
   nir_variable *ahit_result; /* 0 = ignore, 1 = terminate, 2 = accept */
   nir_variable *isec_accepted;
   nir_variable *isec_terminate;
   nir_variable *isec_best_t;
   nir_variable *isec_best_kind;
   nir_variable *isec_best_attribs[8];
   nir_variable *isec_cand_attribs[8];

   /* Shared single-instance hardware BVH traversal state (trav_pc) */
   nir_variable *trav_accel;
   nir_variable *trav_sbt_off;
   nir_variable *trav_sbt_stride;
   nir_variable *trav_miss_idx;
   nir_variable *trav_ret_pc;
   nir_variable *trav_preserve;
   nir_variable *trav_payload_off;
   nir_variable *trav_caller_sp;
   nir_variable *trav_is_ho;
   nir_variable *ho_trace_res[3];
   uint32_t trav_pc;
   uint32_t cur_isec_scratch;
   bool allow_omm;
   uint32_t max_lds_size;

   struct tu_rt_mono_stage_pcs *stage_pcs;
   uint32_t next_pc;
};

/* Temporary shader_temp placeholders inside a single cloned stage part before
 * nir_inline_function_impl maps them to tu_rt_mono_state vars.
 */
struct tu_rt_part_vars {
   nir_variable *fiber_stack_base;
   nir_variable *sp;
   nir_variable *payload_offset;
   nir_variable *cmd2_iova;
   nir_variable *shader_record_ptr;
   nir_variable *world_origin;
   nir_variable *world_direction;
   nir_variable *obj_origin;
   nir_variable *obj_direction;
   nir_variable *tmin;
   nir_variable *tmax;
   nir_variable *ray_flags;
   nir_variable *cull_mask;
   nir_variable *prim_id;
   nir_variable *geom_id;
   nir_variable *inst_id;
   nir_variable *inst_custom_idx;
   nir_variable *hit_kind;
   nir_variable *inst_addr;
   nir_variable *prim_addr;
   nir_variable *hit_attribs[8];
   nir_variable *ahit_result;
   nir_variable *isec_terminate;
};

void
tu_ray_tracing_pipeline_destroy(struct tu_device *dev,
                                struct tu_ray_tracing_pipeline *pipeline)
{
   if (pipeline->stages_mem_ctx)
      ralloc_free(pipeline->stages_mem_ctx);
   free(pipeline->stages);
   free(pipeline->groups);
}

static uint64_t
tu_hash_rt_stage(VkPipelineCreateFlags2KHR pipeline_flags,
                 const VkPipelineShaderStageCreateInfo *stage_info,
                 uint8_t out_blake3[BLAKE3_KEY_LEN])
{
   blake3_hasher ctx;
   _mesa_blake3_init(&ctx);

   if (stage_info->module != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_shader_module, mod, stage_info->module);
      _mesa_blake3_update(&ctx, mod->hash, sizeof(mod->hash));
   } else {
      const VkShaderModuleCreateInfo *in_mod =
         vk_find_struct_const(stage_info->pNext, SHADER_MODULE_CREATE_INFO);
      const VkPipelineShaderStageModuleIdentifierCreateInfoEXT *id_info =
         vk_find_struct_const(stage_info->pNext,
                              PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT);
      if (in_mod) {
         blake3_hash mod_hash = {};
         vk_shader_module_hash(in_mod, mod_hash);
         _mesa_blake3_update(&ctx, mod_hash, sizeof(mod_hash));
      } else if (id_info) {
         if (id_info->identifierSize == sizeof(blake3_hash) && id_info->pIdentifier) {
            _mesa_blake3_update(&ctx, id_info->pIdentifier, id_info->identifierSize);
         } else {
            const uint32_t nonstd_tag = 0x52544944u;
            _mesa_blake3_update(&ctx, &nonstd_tag, sizeof(nonstd_tag));
            _mesa_blake3_update(&ctx, &id_info->identifierSize,
                                sizeof(id_info->identifierSize));
            if (id_info->identifierSize > 0 && id_info->pIdentifier)
               _mesa_blake3_update(&ctx, id_info->pIdentifier, id_info->identifierSize);
         }
      } else {
         blake3_hash zero_hash = {};
         _mesa_blake3_update(&ctx, zero_hash, sizeof(zero_hash));
      }
   }

   uint32_t stage = stage_info->stage;
   _mesa_blake3_update(&ctx, &stage, sizeof(stage));
   uint32_t sflags = stage_info->flags;
   _mesa_blake3_update(&ctx, &sflags, sizeof(sflags));
   /* Omit pipeline_flags here so parent and child pipelines referencing the
    * same stage share bitwise-identical SBT handles per
    * VK_EXT_pipeline_library_group_handles (pipe_blake3 still hashes flags). */

   const char *name = stage_info->pName ? stage_info->pName : "main";
   _mesa_blake3_update(&ctx, name, strlen(name) + 1);

   if (stage_info->pSpecializationInfo) {
      const VkSpecializationInfo *spec = stage_info->pSpecializationInfo;
      _mesa_blake3_update(&ctx, &spec->mapEntryCount, sizeof(spec->mapEntryCount));
      if (spec->mapEntryCount)
         _mesa_blake3_update(&ctx, spec->pMapEntries,
                             spec->mapEntryCount * sizeof(spec->pMapEntries[0]));
      _mesa_blake3_update(&ctx, &spec->dataSize, sizeof(spec->dataSize));
      if (spec->dataSize && spec->pData)
         _mesa_blake3_update(&ctx, spec->pData, spec->dataSize);
   }

   _mesa_blake3_final(&ctx, out_blake3);

   uint64_t id = 0;
   memcpy(&id, out_blake3, sizeof(id));
   if (id == 0)
      id = 1;
   return id;
}

static bool
tu_rt_stage_is_recursive(mesa_shader_stage stage)
{
   return stage == MESA_SHADER_RAYGEN ||
          stage == MESA_SHADER_CLOSEST_HIT ||
          stage == MESA_SHADER_MISS ||
          stage == MESA_SHADER_CALLABLE;
}

static nir_intrinsic_instr *
tu_find_next_intrinsic(nir_function_impl *impl, nir_intrinsic_op op1,
                       nir_intrinsic_op op2)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == op1 || intr->intrinsic == op2)
            return intr;
      }
   }
   return NULL;
}

static nir_intrinsic_instr *
tu_find_next_mono_call_intrinsic(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_rt_trace_ray:
         case nir_intrinsic_rt_ho_trace_ray:
         case nir_intrinsic_rt_execute_callable:
         case nir_intrinsic_ho_trace_ray:
         case nir_intrinsic_ho_load_trace_result:
         case nir_intrinsic_ho_load_trace_attribs:
         case nir_intrinsic_ho_shader_record_handle:
         case nir_intrinsic_ho_prepare_exec:
         case nir_intrinsic_rt_ho_execute_shader:
            return intr;
         default:
            break;
         }
      }
   }
   return NULL;
}

static nir_def *
tu_unwrap_as_descriptor(nir_def *def)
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
tu_lower_trace_ray_accel_struct(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_trace_ray &&
             intr->intrinsic != nir_intrinsic_ho_trace_ray &&
             intr->intrinsic != nir_intrinsic_ho_trace_ray_call)
            continue;

         nir_def *tlas = intr->src[0].ssa;
         nir_def *desc = tu_unwrap_as_descriptor(tlas);
         if (!desc && tlas->bit_size == 64 && tlas->num_components == 1)
            continue;

         nir_def *uav_src = desc ? desc : tlas;
         b.cursor = nir_before_instr(&intr->instr);
         nir_def *self_ptr = nir_load_uav_ir3(
            &b, 2, 32, uav_src,
            nir_vec2(&b, nir_imm_int(&b, 0),
                     nir_imm_int(&b, offsetof(struct tu_accel_struct_header, self_ptr) / 4)),
            .access = static_cast<gl_access_qualifier>(
               ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
            .align_mul = 256,
            .align_offset = 0);
         nir_src_rewrite(&intr->src[0], nir_pack_64_2x32(&b, self_ptr));
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);
}

static void
tu_lower_rt_hit_attrib_vars(nir_shader *nir, mesa_shader_stage stage)
{
   bool has_ha = false;
   nir_foreach_variable_with_modes(var, nir, nir_var_ray_hit_attrib) {
      has_ha = true;
      break;
   }
   if (!has_ha)
      return;

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
            nir_var_ray_hit_attrib, glsl_get_cl_type_size_align);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);

   nir_variable *ha_buf = nir_local_variable_create(
      impl, glsl_array_type(glsl_uint_type(), 8, 4), "rt_hit_attrib_buf");

   b.cursor = nir_before_impl(impl);
   nir_deref_instr *ha_root = nir_build_deref_var(&b, ha_buf);

   if (stage == MESA_SHADER_CLOSEST_HIT || stage == MESA_SHADER_ANY_HIT) {
      for (unsigned i = 0; i < 8; i++) {
         nir_def *v = nir_load_hit_attrib_amd(&b, .base = i);
         nir_store_deref(&b, nir_build_deref_array_imm(&b, ha_root, i), v, 0x1);
      }
   } else {
      for (unsigned i = 0; i < 8; i++) {
         nir_store_deref(&b, nir_build_deref_array_imm(&b, ha_root, i),
                         nir_imm_int(&b, 0), 0x1);
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type == nir_deref_type_var &&
                deref->var->data.mode == nir_var_ray_hit_attrib) {
               b.cursor = nir_before_instr(&deref->instr);
               nir_deref_instr *base_ref = nir_build_deref_var(&b, ha_buf);
               nir_def *offset_cast = &nir_build_deref_cast(
                  &b, &base_ref->def, nir_var_function_temp,
                  deref->var->type, 0)->def;
               nir_def_rewrite_uses(&deref->def, offset_cast);
               nir_instr_remove(&deref->instr);
            }
         } else if (stage == MESA_SHADER_INTERSECTION &&
                    instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_report_ray_intersection) {
               b.cursor = nir_before_instr(&intr->instr);
               nir_deref_instr *base_ref = nir_build_deref_var(&b, ha_buf);
               for (unsigned i = 0; i < 8; i++) {
                  nir_def *v = nir_load_deref(
                     &b, nir_build_deref_array_imm(&b, base_ref, i));
                  nir_store_hit_attrib_amd(&b, v, .base = i);
               }
            }
         }
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(instr);
         if (d->modes == nir_var_ray_hit_attrib)
            d->modes = nir_var_function_temp;
      }
   }

   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_ray_hit_attrib, NULL);
   nir_progress(true, impl, nir_metadata_none);
}

static void
tu_lower_ahit_intrinsics(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_intrinsic_instr *intr;

   while ((intr = tu_find_next_intrinsic(
              impl, nir_intrinsic_ignore_ray_intersection,
              nir_intrinsic_terminate_ray)) != NULL) {
      uint32_t code =
         intr->intrinsic == nir_intrinsic_ignore_ray_intersection ? 0 : 1;
      nir_block *block = intr->instr.block;
      b.cursor = nir_before_instr(&intr->instr);
      nir_store_hit_attrib_amd(&b, nir_imm_int(&b, code), .base = 100);
      nir_instr *cur = &intr->instr;
      while (cur) {
         nir_instr *next = nir_instr_next(cur);
         nir_instr_remove(cur);
         cur = next;
      }
      b.cursor = nir_after_block(block);
      nir_jump(&b, nir_jump_return);
   }
   nir_progress(true, impl, nir_metadata_none);
}

static void
tu_hoist_rt_sysvals_to_top(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_builder top = nir_builder_at(nir_before_impl(impl));

   struct {
      nir_intrinsic_op op;
      uint32_t col;
      nir_variable *var;
   } cache[64];
   unsigned cache_count = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         uint32_t col = 0;
         switch (intr->intrinsic) {
         case nir_intrinsic_load_shader_record_ptr:
         case nir_intrinsic_load_ray_world_origin:
         case nir_intrinsic_load_ray_world_direction:
         case nir_intrinsic_load_ray_object_origin:
         case nir_intrinsic_load_ray_object_direction:
         case nir_intrinsic_load_ray_t_min:
         case nir_intrinsic_load_ray_t_max:
         case nir_intrinsic_load_ray_flags:
         case nir_intrinsic_load_cull_mask:
         case nir_intrinsic_load_primitive_id:
         case nir_intrinsic_load_ray_geometry_index:
         case nir_intrinsic_load_instance_id:
         case nir_intrinsic_load_ray_instance_custom_index:
         case nir_intrinsic_load_ray_hit_kind:
         case nir_intrinsic_load_hit_attrib_amd:
            if (intr->intrinsic == nir_intrinsic_load_hit_attrib_amd)
               col = nir_intrinsic_base(intr);
            break;
         case nir_intrinsic_load_ray_object_to_world:
         case nir_intrinsic_load_ray_world_to_object:
         case nir_intrinsic_load_ray_triangle_vertex_positions:
            col = nir_intrinsic_column(intr);
            break;
         default:
            continue;
         }

         nir_variable *var = NULL;
         for (unsigned i = 0; i < cache_count; i++) {
            if (cache[i].op == intr->intrinsic && cache[i].col == col) {
               var = cache[i].var;
               break;
            }
         }
         if (!var) {
            const struct glsl_type *vtype =
               glsl_vector_type(intr->def.bit_size == 64 ? GLSL_TYPE_UINT64
                                                         : GLSL_TYPE_UINT,
                                intr->def.num_components);
            var = nir_local_variable_create(impl, vtype, "hoisted_rt_sv");
            nir_intrinsic_instr *clone =
               nir_instr_as_intrinsic(nir_instr_clone(nir, &intr->instr));
            nir_def_init(&clone->instr, &clone->def,
                         intr->def.num_components, intr->def.bit_size);
            nir_builder_instr_insert(&top, &clone->instr);
            nir_store_var(&top, var, &clone->def,
                          BITFIELD_MASK(intr->def.num_components));
            if (cache_count < ARRAY_SIZE(cache)) {
               cache[cache_count].op = intr->intrinsic;
               cache[cache_count].col = col;
               cache[cache_count].var = var;
               cache_count++;
            }
         }
         b.cursor = nir_before_instr(&intr->instr);
         nir_def_replace(&intr->def, nir_load_var(&b, var));
      }
   }
   nir_progress(true, impl, nir_metadata_none);
}

static VkResult
tu_preprocess_rt_stage(struct tu_device *dev,
                       void *mem_ctx,
                       VkPipelineCreateFlags2KHR pipeline_flags,
                       const VkPipelineShaderStageCreateInfo *stage_info,
                       struct tu_rt_stage_info *out_stage,
                       bool *out_uses_heaps)
{
   mesa_shader_stage stage = vk_to_mesa_shader_stage(stage_info->stage);
   memset(out_stage, 0, sizeof(*out_stage));
   out_stage->stage = stage;
   out_stage->id = tu_hash_rt_stage(pipeline_flags, stage_info,
                                    out_stage->sha1_blake3);

   struct tu_shader_key key = {};
   key.version = dev->instance->drirc.misc.override_compute_shader_version;
   tu_shader_key_subgroup_size(&key, false, true, NULL, dev);

   struct tu_shader_info tinfo = {};
   nir_shader *nir = tu_spirv_to_nir(dev, mem_ctx, pipeline_flags, stage_info,
                                     &key, stage, &tinfo);
   if (!nir)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   if (tinfo.uses_descriptor_heaps)
      *out_uses_heaps = true;
   out_stage->embedded_samplers = tinfo.embedded_samplers;
   out_stage->embedded_sampler_count = tinfo.embedded_sampler_count;

   nir_lower_constant_to_temp(nir);
   NIR_PASS(_, nir, nir_convert_address_format, nir_var_mem_constant,
            nir_address_format_64bit_global,
            nir_address_format_64bit_global_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_constant,
            nir_address_format_64bit_global_32bit_offset);

   tu_lower_trace_ray_accel_struct(nir);
   tu_lower_rt_hit_attrib_vars(nir, stage);

   if (stage == MESA_SHADER_ANY_HIT)
      tu_lower_ahit_intrinsics(nir);

   NIR_PASS(_, nir, nir_lower_returns);

   if (tu_rt_stage_is_recursive(stage))
      tu_hoist_rt_sysvals_to_top(nir);

   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
            nir_var_function_temp | nir_var_shader_call_data_out |
               nir_var_shader_call_data_in,
            glsl_get_cl_type_size_align);
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_function_temp | nir_var_shader_call_data_out,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, NULL);

   if (tu_rt_stage_is_recursive(stage)) {
      nir_lower_shader_calls_options call_opts = {};
      call_opts.address_format = nir_address_format_32bit_offset;
      call_opts.stack_alignment = 16;
      call_opts.localized_loads = true;
      call_opts.vectorizer_callback = ir3_nir_should_vectorize_mem;
      call_opts.vectorizer_data = dev->compiler;

      nir_shader **resumes = NULL;
      uint32_t num_resumes = 0;
      nir_lower_shader_calls(nir, &call_opts, &resumes, &num_resumes, mem_ctx);

      auto lower_halt = [](nir_shader *part) {
         bool changed = false;
         nir_foreach_function_impl(impl, part) {
            nir_foreach_block(block, impl) {
               nir_instr *last = nir_block_last_instr(block);
               if (last && last->type == nir_instr_type_jump &&
                   nir_instr_as_jump(last)->type == nir_jump_halt) {
                  nir_instr_as_jump(last)->type = nir_jump_return;
                  changed = true;
               }
            }
         }
         if (changed) {
            nir_progress(true, nir_shader_get_entrypoint(part), nir_metadata_none);
            NIR_PASS(_, part, nir_lower_returns);
         }
      };
      lower_halt(nir);
      for (uint32_t r = 0; r < num_resumes; r++)
         lower_halt(resumes[r]);

      out_stage->nir = nir;
      out_stage->resume_nirs = resumes;
      out_stage->num_resumes = num_resumes;

      uint32_t max_scratch = nir->scratch_size;
      for (uint32_t r = 0; r < num_resumes; r++)
         max_scratch = MAX2(max_scratch, resumes[r]->scratch_size);
      out_stage->stack_size = ALIGN_POT(max_scratch, 16);
   } else {
      out_stage->nir = nir;
      out_stage->resume_nirs = NULL;
      out_stage->num_resumes = 0;
      out_stage->stack_size = ALIGN_POT(nir->scratch_size, 16);
   }

   return VK_SUCCESS;
}

static void
tu_clone_part_vars_init(nir_shader *tmp, struct tu_rt_part_vars *pv)
{
   memset(pv, 0, sizeof(*pv));
   const struct glsl_type *v3 = glsl_vector_type(GLSL_TYPE_FLOAT, 3);
   pv->fiber_stack_base = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint64_t_type(), "pv_fbase");
   pv->sp = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_sp");
   pv->payload_offset = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_poff");
   pv->cmd2_iova = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint64_t_type(), "pv_cmd2");
   pv->shader_record_ptr = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint64_t_type(), "pv_rec");
   pv->world_origin = nir_variable_create(tmp, nir_var_shader_temp, v3, "pv_wo");
   pv->world_direction = nir_variable_create(tmp, nir_var_shader_temp, v3, "pv_wd");
   pv->obj_origin = nir_variable_create(tmp, nir_var_shader_temp, v3, "pv_oo");
   pv->obj_direction = nir_variable_create(tmp, nir_var_shader_temp, v3, "pv_od");
   pv->tmin = nir_variable_create(tmp, nir_var_shader_temp, glsl_float_type(), "pv_tmin");
   pv->tmax = nir_variable_create(tmp, nir_var_shader_temp, glsl_float_type(), "pv_tmax");
   pv->ray_flags = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_flags");
   pv->cull_mask = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_cm");
   pv->prim_id = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_pid");
   pv->geom_id = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_gid");
   pv->inst_id = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_iid");
   pv->inst_custom_idx = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_icid");
   pv->hit_kind = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_hk");
   pv->inst_addr = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint64_t_type(), "pv_ia");
   pv->prim_addr = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint64_t_type(), "pv_pa");
   for (unsigned k = 0; k < 8; k++)
      pv->hit_attribs[k] = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_ha");
   pv->ahit_result = nir_variable_create(tmp, nir_var_shader_temp, glsl_uint_type(), "pv_ahres");
   pv->isec_terminate = nir_variable_create(tmp, nir_var_shader_temp, glsl_bool_type(), "pv_iterm");
}

static struct hash_table *
tu_build_part_remap(struct tu_rt_mono_state *st,
                    const struct tu_rt_part_vars *pv,
                    bool is_ahit,
                    bool is_isec)
{
   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   _mesa_hash_table_insert(remap, pv->fiber_stack_base, st->fiber_stack_base);
   _mesa_hash_table_insert(remap, pv->sp, is_isec ? st->isec_sp : (is_ahit ? st->ahit_sp : st->sp));
   _mesa_hash_table_insert(remap, pv->payload_offset,
                           (is_ahit || is_isec) ? st->ahit_payload_offset : st->payload_offset);
   _mesa_hash_table_insert(remap, pv->cmd2_iova, st->cmd2_iova);
   _mesa_hash_table_insert(remap, pv->shader_record_ptr, st->shader_record_ptr);
   _mesa_hash_table_insert(remap, pv->world_origin, st->world_origin);
   _mesa_hash_table_insert(remap, pv->world_direction, st->world_direction);
   _mesa_hash_table_insert(remap, pv->obj_origin, st->obj_origin);
   _mesa_hash_table_insert(remap, pv->obj_direction, st->obj_direction);
   _mesa_hash_table_insert(remap, pv->tmin, st->tmin);
   _mesa_hash_table_insert(remap, pv->tmax, st->tmax);
   _mesa_hash_table_insert(remap, pv->ray_flags, st->ray_flags);
   _mesa_hash_table_insert(remap, pv->cull_mask, st->cull_mask);
   _mesa_hash_table_insert(remap, pv->prim_id, st->prim_id);
   _mesa_hash_table_insert(remap, pv->geom_id, st->geom_id);
   _mesa_hash_table_insert(remap, pv->inst_id, st->inst_id);
   _mesa_hash_table_insert(remap, pv->inst_custom_idx, st->inst_custom_idx);
   _mesa_hash_table_insert(remap, pv->hit_kind, st->hit_kind);
   _mesa_hash_table_insert(remap, pv->inst_addr, st->inst_addr);
   _mesa_hash_table_insert(remap, pv->prim_addr, st->prim_addr);
   for (unsigned k = 0; k < 8; k++)
      _mesa_hash_table_insert(remap, pv->hit_attribs[k], st->hit_attribs[k]);
   _mesa_hash_table_insert(remap, pv->ahit_result, st->ahit_result);
   _mesa_hash_table_insert(remap, pv->isec_terminate, st->isec_terminate);
   return remap;
}

static nir_def *
tu_load_inst_matrix_col(nir_builder *b, nir_def *inst_addr,
                        unsigned matrix_offset, uint32_t col)
{
   nir_def *rows[3];
   for (unsigned r = 0; r < 3; r++) {
      rows[r] = nir_load_global(
         b, 4, 32,
         nir_iadd_imm(b, inst_addr, matrix_offset + r * 16),
         .access = static_cast<gl_access_qualifier>(
            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
         .align_mul = 16);
   }
   return nir_vec3(b, nir_channel(b, rows[0], col),
                   nir_channel(b, rows[1], col),
                   nir_channel(b, rows[2], col));
}

static void
tu_lower_part_scratch_and_sysvals(nir_shader *tmp,
                                  const struct tu_rt_part_vars *pv)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(tmp);
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scratch) {
            b.cursor = nir_before_instr(&intr->instr);
            nir_def *off = nir_iadd(&b, nir_load_var(&b, pv->sp), intr->src[0].ssa);
            nir_def *val = nir_load_global_offset(
               &b, intr->def.num_components, intr->def.bit_size,
               nir_load_var(&b, pv->fiber_stack_base), off,
               .align_mul = nir_intrinsic_align_mul(intr),
               .align_offset = nir_intrinsic_align_offset(intr));
            nir_def_replace(&intr->def, val);
         } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
            b.cursor = nir_before_instr(&intr->instr);
            nir_def *off = nir_iadd(&b, nir_load_var(&b, pv->sp), intr->src[1].ssa);
            nir_store_global_offset(
               &b, intr->src[0].ssa,
               nir_load_var(&b, pv->fiber_stack_base), off,
               .write_mask = nir_intrinsic_write_mask(intr),
               .align_mul = nir_intrinsic_align_mul(intr),
               .align_offset = nir_intrinsic_align_offset(intr));
            nir_instr_remove(&intr->instr);
         }
      }
   }

   bool has_call_in = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->deref_type == nir_deref_type_var &&
             deref->var->data.mode == nir_var_shader_call_data_in) {
            b.cursor = nir_before_instr(&deref->instr);
            nir_deref_instr *cast = nir_build_deref_cast(
               &b, nir_load_var(&b, pv->payload_offset),
               nir_var_shader_call_data_in, deref->var->type, 0);
            nir_def_rewrite_uses(&deref->def, &cast->def);
            nir_instr_remove(&deref->instr);
            has_call_in = true;
         }
      }
   }
   if (has_call_in) {
      NIR_PASS(_, tmp, nir_lower_explicit_io, nir_var_shader_call_data_in,
               nir_address_format_32bit_offset);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scratch) {
               b.cursor = nir_before_instr(&intr->instr);
               nir_def *val = nir_load_global_offset(
                  &b, intr->def.num_components, intr->def.bit_size,
                  nir_load_var(&b, pv->fiber_stack_base), intr->src[0].ssa,
                  .align_mul = nir_intrinsic_align_mul(intr),
                  .align_offset = nir_intrinsic_align_offset(intr));
               nir_def_replace(&intr->def, val);
            } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
               b.cursor = nir_before_instr(&intr->instr);
               nir_store_global_offset(
                  &b, intr->src[0].ssa,
                  nir_load_var(&b, pv->fiber_stack_base), intr->src[1].ssa,
                  .write_mask = nir_intrinsic_write_mask(intr),
                  .align_mul = nir_intrinsic_align_mul(intr),
                  .align_offset = nir_intrinsic_align_offset(intr));
               nir_instr_remove(&intr->instr);
            }
         }
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b.cursor = nir_before_instr(&intr->instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_rt_resume:
            nir_instr_remove(&intr->instr);
            break;
         case nir_intrinsic_load_ray_launch_id:
            nir_def_replace(&intr->def, nir_load_global_invocation_id(&b, 32));
            break;
         case nir_intrinsic_load_ray_launch_size: {
            nir_def *sz = nir_load_global(
               &b, 3, 32,
               nir_iadd_imm(&b, nir_load_var(&b, pv->cmd2_iova),
                            offsetof(VkTraceRaysIndirectCommand2KHR, width)),
               .access = static_cast<gl_access_qualifier>(
                  ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
               .align_mul = 4);
            nir_def_replace(&intr->def, sz);
            break;
         }
         case nir_intrinsic_load_shader_record_ptr:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->shader_record_ptr));
            break;
         case nir_intrinsic_load_ray_world_origin:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->world_origin));
            break;
         case nir_intrinsic_load_ray_world_direction:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->world_direction));
            break;
         case nir_intrinsic_load_ray_object_origin:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->obj_origin));
            break;
         case nir_intrinsic_load_ray_object_direction:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->obj_direction));
            break;
         case nir_intrinsic_load_ray_t_min:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->tmin));
            break;
         case nir_intrinsic_load_ray_t_max:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->tmax));
            break;
         case nir_intrinsic_load_ray_flags:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->ray_flags));
            break;
         case nir_intrinsic_load_cull_mask:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->cull_mask));
            break;
         case nir_intrinsic_load_primitive_id:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->prim_id));
            break;
         case nir_intrinsic_load_ray_geometry_index:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->geom_id));
            break;
         case nir_intrinsic_load_instance_id:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->inst_id));
            break;
         case nir_intrinsic_load_ray_instance_custom_index:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->inst_custom_idx));
            break;
         case nir_intrinsic_load_ray_hit_kind:
            nir_def_replace(&intr->def, nir_load_var(&b, pv->hit_kind));
            break;
         case nir_intrinsic_load_ray_object_to_world:
            nir_def_replace(&intr->def,
                            tu_load_inst_matrix_col(
                               &b, nir_load_var(&b, pv->inst_addr),
                               offsetof(struct tu_instance_descriptor, otw_matrix.values),
                               nir_intrinsic_column(intr)));
            break;
         case nir_intrinsic_load_ray_world_to_object:
            nir_def_replace(&intr->def,
                            tu_load_inst_matrix_col(
                               &b, nir_load_var(&b, pv->inst_addr),
                               offsetof(struct tu_instance_descriptor, wto_matrix.values),
                               nir_intrinsic_column(intr)));
            break;
         case nir_intrinsic_load_ray_triangle_vertex_positions: {
            nir_def *paddr = nir_load_var(&b, pv->prim_addr);
            unsigned off = offsetof(struct tu_leaf_node, coords) +
                           nir_intrinsic_column(intr) * 3 * sizeof(float);
            nir_def *pos = nir_load_global(
               &b, 3, 32,
               nir_iadd_imm(&b, paddr, off),
               .access = static_cast<gl_access_qualifier>(
                  ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
               .align_mul = sizeof(struct tu_leaf_node),
               .align_offset = off % sizeof(struct tu_leaf_node));
            nir_def_replace(&intr->def, pos);
            break;
         }
         case nir_intrinsic_load_hit_attrib_amd: {
            unsigned idx = nir_intrinsic_base(intr);
            assert(idx < 8);
            nir_def_replace(&intr->def, nir_load_var(&b, pv->hit_attribs[idx]));
            break;
         }
         case nir_intrinsic_store_hit_attrib_amd: {
            unsigned idx = nir_intrinsic_base(intr);
            if (idx == 100) {
               nir_store_var(&b, pv->ahit_result, intr->src[0].ssa, 0x1);
            } else {
               assert(idx < 8);
               nir_store_var(&b, pv->hit_attribs[idx], intr->src[0].ssa, 0x1);
            }
            nir_instr_remove(&intr->instr);
            break;
         }
         default:
            break;
         }
      }
   }
   nir_progress(true, impl, nir_metadata_none);
}

static void
tu_load_sbt_table_info(nir_builder *b, nir_def *cmd2_iova,
                       unsigned addr_offset,
                       nir_def **out_base, nir_def **out_size,
                       nir_def **out_stride)
{
   gl_access_qualifier acc = static_cast<gl_access_qualifier>(
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_def *base_size = nir_load_global_offset(
      b, 4, 32, cmd2_iova, nir_imm_int(b, addr_offset),
      .access = acc, .align_mul = 8);
   *out_base = nir_pack_64_2x32(b, nir_channels(b, base_size, 0x3));
   *out_size = nir_pack_64_2x32(b, nir_channels(b, base_size, 0xc));
   *out_stride = nir_load_global_offset(
      b, 1, 64, cmd2_iova, nir_imm_int(b, addr_offset + 16),
      .access = acc, .align_mul = 8);
}

static void
tu_lookup_sbt_entry(nir_builder *b, nir_def *table_addr, nir_def *table_size,
                    nir_def *table_stride, nir_def *index,
                    nir_def **out_id0, nir_def **out_id1, nir_def **out_id2,
                    nir_def **out_rec_ptr)
{
   gl_access_qualifier acc = static_cast<gl_access_qualifier>(
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_def *offset = nir_umul_2x32_64(b, index, nir_u2u32(b, table_stride));
   nir_def *valid = nir_iand(
      b, nir_ine_imm(b, table_addr, 0),
      nir_iand(b, nir_ine_imm(b, table_size, 0), nir_ult(b, offset, table_size)));

   nir_def *zero = nir_imm_int64(b, 0);
   nir_def *id0 = zero;
   nir_def *id1 = zero;
   nir_def *id2 = zero;
   nir_def *rec = zero;
   nir_push_if(b, valid);
   {
      nir_def *entry = nir_iadd(b, table_addr, offset);
      if (out_id0 && out_id1) {
         nir_def *ids01 = nir_load_global(b, 4, 32, entry,
                                          .access = acc, .align_mul = 8);
         id0 = nir_pack_64_2x32(b, nir_channels(b, ids01, 0x3));
         id1 = nir_pack_64_2x32(b, nir_channels(b, ids01, 0xc));
      } else if (out_id0) {
         id0 = nir_load_global(b, 1, 64, entry,
                               .access = acc, .align_mul = 8);
      } else if (out_id1) {
         id1 = nir_load_global(b, 1, 64, nir_iadd_imm(b, entry, 8),
                               .access = acc, .align_mul = 8);
      }
      if (out_id2)
         id2 = nir_load_global(b, 1, 64, nir_iadd_imm(b, entry, 16),
                               .access = acc, .align_mul = 8);
      rec = nir_iadd_imm(b, entry, 32);
   }
   nir_pop_if(b, NULL);

   if (out_id0)
      *out_id0 = nir_if_phi(b, id0, zero);
   if (out_id1)
      *out_id1 = nir_if_phi(b, id1, zero);
   if (out_id2)
      *out_id2 = nir_if_phi(b, id2, zero);
   *out_rec_ptr = nir_if_phi(b, rec, zero);
}

static void
tu_emit_any_hit_dispatch(struct tu_rt_mono_state *st,
                         nir_builder *b,
                         nir_def *ahit_id,
                         nir_def *ahit_rec_ptr,
                         nir_def *geom_id,
                         nir_def *prim_id,
                         nir_def *hit_t,
                         nir_def *hit_kind,
                         nir_def *inst_id,
                         nir_def *inst_custom_idx,
                         nir_def *inst_addr,
                         nir_def *prim_addr,
                         nir_def *obj_origin,
                         nir_def *obj_dir,
                         nir_def *bary_or_attribs[8],
                         nir_def **accepted_out,
                         nir_def **terminate_out)
{
   bool any_ahit = false;
   for (uint32_t i = 0; i < st->pipeline->stage_count; i++) {
      if (st->pipeline->stages[i].stage == MESA_SHADER_ANY_HIT) {
         any_ahit = true;
         break;
      }
   }

   if (!any_ahit) {
      *accepted_out = nir_imm_true(b);
      *terminate_out = nir_imm_false(b);
      return;
   }

   nir_store_var(b, st->ahit_result, nir_imm_int(b, 2), 0x1);
   nir_push_if(b, nir_ine_imm(b, ahit_id, 0));
   {
      nir_store_var(b, st->shader_record_ptr, ahit_rec_ptr, 0x1);
      nir_store_var(b, st->geom_id, geom_id, 0x1);
      nir_store_var(b, st->prim_id, prim_id, 0x1);
      nir_store_var(b, st->tmax, hit_t, 0x1);
      nir_store_var(b, st->hit_kind, hit_kind, 0x1);
      nir_store_var(b, st->inst_id, inst_id, 0x1);
      nir_store_var(b, st->inst_custom_idx, inst_custom_idx, 0x1);
      nir_store_var(b, st->inst_addr, inst_addr, 0x1);
      nir_store_var(b, st->prim_addr, prim_addr, 0x1);
      nir_store_var(b, st->obj_origin, obj_origin, 0x7);
      nir_store_var(b, st->obj_direction, obj_dir, 0x7);
      for (unsigned k = 0; k < 8; k++)
         nir_store_var(b, st->hit_attribs[k], bary_or_attribs[k], 0x1);

      uint32_t depth = 0;
      for (uint32_t i = 0; i < st->pipeline->stage_count; i++) {
         struct tu_rt_stage_info *s = &st->pipeline->stages[i];
         if (s->stage != MESA_SHADER_ANY_HIT)
            continue;
         bool seen = false;
         for (uint32_t j = 0; j < i; j++) {
            if (st->pipeline->stages[j].stage == MESA_SHADER_ANY_HIT &&
                st->pipeline->stages[j].id == s->id) {
               seen = true;
               break;
            }
         }
         if (seen)
            continue;

         nir_push_if(b, nir_ieq_imm(b, ahit_id, s->id));
         {
            nir_shader *tmp = nir_shader_clone(NULL, s->nir);
            struct tu_rt_part_vars pv;
            tu_clone_part_vars_init(tmp, &pv);
            tu_lower_part_scratch_and_sysvals(tmp, &pv);
            struct hash_table *remap = tu_build_part_remap(st, &pv, true, false);
            nir_inline_function_impl(b, nir_shader_get_entrypoint(tmp), NULL, remap);
            _mesa_hash_table_destroy(remap, NULL);
            ralloc_free(tmp);
         }
         nir_push_else(b, NULL);
         depth++;
      }
      while (depth--)
         nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_def *res = nir_load_var(b, st->ahit_result);
   *accepted_out = nir_ine_imm(b, res, 0);
   *terminate_out = nir_ieq_imm(b, res, 1);
}

static void
tu_rt_cb_any_hit(nir_builder *b,
                 nir_def *geom_id, nir_def *prim_id, nir_def *hit_t,
                 nir_def *hit_kind, nir_def *inst_id, nir_def *inst_custom_idx,
                 nir_def *inst_addr, nir_def *prim_addr,
                 nir_def *sbt_idx_offset, nir_def *obj_origin,
                 nir_def *obj_dir, nir_def *bary_or_attribs[8],
                 nir_def **accepted_out, nir_def **terminate_out,
                 void *user_data)
{
   struct tu_rt_mono_state *st = static_cast<struct tu_rt_mono_state *>(user_data);

   nir_def *cmd2 = nir_load_var(b, st->cmd2_iova);
   nir_def *hit_base = NULL, *hit_size = NULL, *hit_stride = NULL;
   tu_load_sbt_table_info(
      b, cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
      &hit_base, &hit_size, &hit_stride);

   nir_def *hit_idx = nir_iadd(
      b, nir_iadd(b, nir_load_var(b, st->trav_sbt_off),
                  nir_imul(b, nir_load_var(b, st->trav_sbt_stride), geom_id)),
      sbt_idx_offset);
   nir_def *ahit_id = NULL, *rec_ptr = NULL;
   tu_lookup_sbt_entry(b, hit_base, hit_size, hit_stride, hit_idx,
                       NULL, &ahit_id, NULL, &rec_ptr);

   nir_store_var(b, st->ahit_sp, nir_load_var(b, st->trav_caller_sp), 0x1);

   tu_emit_any_hit_dispatch(st, b, ahit_id, rec_ptr, geom_id, prim_id, hit_t,
                            hit_kind, inst_id, inst_custom_idx, inst_addr,
                            prim_addr, obj_origin, obj_dir, bary_or_attribs,
                            accepted_out, terminate_out);
}

static void
tu_rt_cb_intersection(nir_builder *b,
                      nir_def *geom_id, nir_def *prim_id, nir_def *closest_t,
                      nir_def *inst_id, nir_def *inst_custom_idx,
                      nir_def *inst_addr, nir_def *prim_addr,
                      nir_def *sbt_idx_offset, nir_def *obj_origin,
                      nir_def *obj_dir, nir_def *is_opaque,
                      nir_def **hit_t_out, nir_def **hit_kind_out,
                      nir_def **accepted_out, nir_def **terminate_out,
                      nir_def *attribs_out[8], void *user_data)
{
   struct tu_rt_mono_state *st = static_cast<struct tu_rt_mono_state *>(user_data);

   bool any_isec = false;
   for (uint32_t i = 0; i < st->pipeline->stage_count; i++) {
      if (st->pipeline->stages[i].stage == MESA_SHADER_INTERSECTION) {
         any_isec = true;
         break;
      }
   }

   if (!any_isec) {
      *hit_t_out = closest_t;
      *hit_kind_out = nir_imm_int(b, 0);
      *accepted_out = nir_imm_false(b);
      *terminate_out = nir_imm_false(b);
      for (unsigned k = 0; k < 8; k++)
         attribs_out[k] = nir_imm_int(b, 0);
      return;
   }

   nir_def *cmd2 = nir_load_var(b, st->cmd2_iova);
   nir_def *hit_base = NULL, *hit_size = NULL, *hit_stride = NULL;
   tu_load_sbt_table_info(
      b, cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
      &hit_base, &hit_size, &hit_stride);

   nir_def *hit_idx = nir_iadd(
      b, nir_iadd(b, nir_load_var(b, st->trav_sbt_off),
                  nir_imul(b, nir_load_var(b, st->trav_sbt_stride), geom_id)),
      sbt_idx_offset);
   nir_def *ahit_id = NULL, *isec_id = NULL, *rec_ptr = NULL;
   tu_lookup_sbt_entry(b, hit_base, hit_size, hit_stride, hit_idx,
                       NULL, &ahit_id, &isec_id, &rec_ptr);

   nir_store_var(b, st->isec_accepted, nir_imm_false(b), 0x1);
   nir_store_var(b, st->isec_terminate, nir_imm_false(b), 0x1);
   nir_store_var(b, st->isec_best_t, closest_t, 0x1);
   nir_store_var(b, st->isec_best_kind, nir_imm_int(b, 0), 0x1);
   for (unsigned k = 0; k < 8; k++) {
      nir_store_var(b, st->isec_best_attribs[k], nir_imm_int(b, 0), 0x1);
      nir_store_var(b, st->isec_cand_attribs[k], nir_imm_int(b, 0), 0x1);
   }

   nir_push_if(b, nir_ine_imm(b, isec_id, 0));
   {
      nir_def *isec_sp_val = nir_load_var(b, st->trav_caller_sp);
      nir_store_var(b, st->isec_sp, isec_sp_val, 0x1);
      nir_store_var(b, st->shader_record_ptr, rec_ptr, 0x1);
      nir_store_var(b, st->geom_id, geom_id, 0x1);
      nir_store_var(b, st->prim_id, prim_id, 0x1);
      nir_store_var(b, st->tmax, closest_t, 0x1);
      nir_store_var(b, st->inst_id, inst_id, 0x1);
      nir_store_var(b, st->inst_custom_idx, inst_custom_idx, 0x1);
      nir_store_var(b, st->inst_addr, inst_addr, 0x1);
      nir_store_var(b, st->prim_addr, prim_addr, 0x1);
      nir_store_var(b, st->obj_origin, obj_origin, 0x7);
      nir_store_var(b, st->obj_direction, obj_dir, 0x7);

      uint32_t depth = 0;
      for (uint32_t i = 0; i < st->pipeline->stage_count; i++) {
         struct tu_rt_stage_info *s = &st->pipeline->stages[i];
         if (s->stage != MESA_SHADER_INTERSECTION)
            continue;
         bool seen = false;
         for (uint32_t j = 0; j < i; j++) {
            if (st->pipeline->stages[j].stage == MESA_SHADER_INTERSECTION &&
                st->pipeline->stages[j].id == s->id) {
               seen = true;
               break;
            }
         }
         if (seen)
            continue;

         nir_push_if(b, nir_ieq_imm(b, isec_id, s->id));
         {
            nir_shader *tmp = nir_shader_clone(NULL, s->nir);
            struct tu_rt_part_vars pv;
            tu_clone_part_vars_init(tmp, &pv);
            tu_lower_part_scratch_and_sysvals(tmp, &pv);

            struct hash_table *remap = tu_build_part_remap(st, &pv, false, true);
            for (unsigned k = 0; k < 8; k++)
               _mesa_hash_table_insert(remap, pv.hit_attribs[k], st->isec_cand_attribs[k]);

            nir_inline_function_impl(b, nir_shader_get_entrypoint(tmp), NULL, remap);
            _mesa_hash_table_destroy(remap, NULL);
            ralloc_free(tmp);
         }
         nir_push_else(b, NULL);
         depth++;
      }
      while (depth--)
         nir_pop_if(b, NULL);

      nir_intrinsic_instr *ri;
      while ((ri = tu_find_next_intrinsic(
                 b->impl, nir_intrinsic_report_ray_intersection,
                 nir_intrinsic_report_ray_intersection)) != NULL) {
         nir_builder rb = nir_builder_at(nir_before_instr(&ri->instr));
         nir_def *rep_t = ri->src[0].ssa;
         nir_def *rep_kind = ri->src[1].ssa;
         nir_def *tmin_v = nir_load_var(&rb, st->tmin);
         nir_def *best_t_v = nir_load_var(&rb, st->isec_best_t);
         nir_def *valid_t = nir_iand(&rb,
                                     nir_fge(&rb, rep_t, tmin_v),
                                     nir_fge(&rb, best_t_v, rep_t));
         nir_def *not_done = nir_inot(&rb, nir_load_var(&rb, st->isec_terminate));
         nir_def *do_rep = nir_iand(&rb, not_done, valid_t);

         nir_variable *reported_var =
            nir_local_variable_create(b->impl, glsl_bool_type(), "rep_res");
         nir_store_var(&rb, reported_var, nir_imm_false(&rb), 0x1);

         nir_push_if(&rb, do_rep);
         {
            nir_def *cand_ha[8];
            for (unsigned k = 0; k < 8; k++)
               cand_ha[k] = nir_load_var(&rb, st->isec_cand_attribs[k]);

            nir_store_var(&rb, st->ahit_sp,
                          nir_iadd_imm(&rb, nir_load_var(&rb, st->isec_sp),
                                       st->cur_isec_scratch),
                          0x1);

            nir_variable *ah_acc_v =
               nir_local_variable_create(b->impl, glsl_bool_type(), "ah_acc");
            nir_variable *ah_term_v =
               nir_local_variable_create(b->impl, glsl_bool_type(), "ah_term");
            nir_push_if(&rb, is_opaque);
            {
               nir_store_var(&rb, ah_acc_v, nir_imm_true(&rb), 0x1);
               nir_store_var(&rb, ah_term_v, nir_imm_false(&rb), 0x1);
            }
            nir_push_else(&rb, NULL);
            {
               nir_def *ah_acc = NULL, *ah_term = NULL;
               tu_emit_any_hit_dispatch(st, &rb, ahit_id, rec_ptr, geom_id, prim_id,
                                        rep_t, rep_kind, inst_id, inst_custom_idx,
                                        inst_addr, prim_addr, obj_origin, obj_dir,
                                        cand_ha, &ah_acc, &ah_term);
               nir_store_var(&rb, ah_acc_v, ah_acc, 0x1);
               nir_store_var(&rb, ah_term_v, ah_term, 0x1);
            }
            nir_pop_if(&rb, NULL);

            nir_def *ah_acc = nir_load_var(&rb, ah_acc_v);
            nir_def *ah_term = nir_load_var(&rb, ah_term_v);

            nir_push_if(&rb, ah_acc);
            {
               nir_store_var(&rb, reported_var, nir_imm_true(&rb), 0x1);
               nir_store_var(&rb, st->isec_accepted, nir_imm_true(&rb), 0x1);
               nir_store_var(&rb, st->isec_best_t, rep_t, 0x1);
               nir_store_var(&rb, st->tmax, rep_t, 0x1);
               nir_store_var(&rb, st->isec_best_kind, rep_kind, 0x1);
               for (unsigned k = 0; k < 8; k++)
                  nir_store_var(&rb, st->isec_best_attribs[k], cand_ha[k], 0x1);

               nir_def *term = nir_ior(
                  &rb, ah_term,
                  nir_test_mask(&rb, nir_load_var(&rb, st->ray_flags),
                                SpvRayFlagsTerminateOnFirstHitKHRMask));
               nir_store_var(&rb, st->isec_terminate, term, 0x1);
            }
            nir_pop_if(&rb, NULL);
         }
         nir_pop_if(&rb, NULL);

         nir_def_replace(&ri->def, nir_load_var(&rb, reported_var));
      }
   }
   nir_pop_if(b, NULL);

   *hit_t_out = nir_load_var(b, st->isec_best_t);
   *hit_kind_out = nir_load_var(b, st->isec_best_kind);
   *accepted_out = nir_load_var(b, st->isec_accepted);
   *terminate_out = nir_load_var(b, st->isec_terminate);
   for (unsigned k = 0; k < 8; k++)
      attribs_out[k] = nir_load_var(b, st->isec_best_attribs[k]);
}

static void
tu_emit_resolve_pc(nir_builder *b, struct tu_rt_mono_state *st,
                   mesa_shader_stage stage, nir_def *shader_id,
                   nir_variable *out_pc)
{
   nir_store_var(b, out_pc, nir_imm_int(b, 0), 0x1);
   nir_push_if(b, nir_ine_imm(b, shader_id, 0));
   {
      uint32_t depth = 0;
      for (uint32_t i = 0; i < st->pipeline->stage_count; i++) {
         const struct tu_rt_stage_info *s = &st->pipeline->stages[i];
         if (s->stage != stage)
            continue;
         bool seen = false;
         for (uint32_t j = 0; j < i; j++) {
            if (st->pipeline->stages[j].stage == stage &&
                st->pipeline->stages[j].id == s->id) {
               seen = true;
               break;
            }
         }
         if (seen)
            continue;

         nir_push_if(b, nir_ieq_imm(b, shader_id, s->id));
         {
            nir_store_var(b, out_pc,
                          nir_imm_int(b, st->stage_pcs[i].entry_pc), 0x1);
         }
         nir_push_else(b, NULL);
         depth++;
      }
      while (depth--)
         nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static void
tu_push_rt_call_frame_pc_dyn(nir_builder *b, struct tu_rt_mono_state *st,
                             nir_def *ret_pc, nir_def *caller_preserve,
                             nir_def *local_payload_off,
                             nir_def *callee_rec_ptr, nir_def *callee_pc)
{
   nir_def *cur_sp = nir_load_var(b, st->sp);
   nir_def *cur_poff = nir_load_var(b, st->payload_offset);
   nir_def *frame_sp = nir_iadd(b, cur_sp, caller_preserve);

   nir_def *hdr = nir_vec4(b, ret_pc, cur_sp, cur_poff, nir_imm_int(b, 0));
   nir_store_global_offset(b, hdr, nir_load_var(b, st->fiber_stack_base),
                           frame_sp, .write_mask = 0xf, .align_mul = 16);

   nir_store_var(b, st->shader_record_ptr, callee_rec_ptr, 0x1);
   nir_store_var(b, st->payload_offset,
                 nir_iadd(b, cur_sp, local_payload_off), 0x1);
   nir_store_var(b, st->sp,
                 nir_iadd_imm(b, frame_sp, TU_RT_FRAME_HEADER_SIZE), 0x1);
   nir_store_var(b, st->pc, callee_pc, 0x1);
   nir_store_var(b, st->did_call, nir_imm_true(b), 0x1);
}

static void
tu_push_rt_call_frame_pc(nir_builder *b, struct tu_rt_mono_state *st,
                         uint32_t ret_pc, uint32_t caller_preserve,
                         nir_def *local_payload_off,
                         nir_def *callee_rec_ptr, nir_def *callee_pc)
{
   tu_push_rt_call_frame_pc_dyn(b, st, nir_imm_int(b, ret_pc),
                                nir_imm_int(b, caller_preserve),
                                local_payload_off, callee_rec_ptr, callee_pc);
}

static void
tu_lower_monolithic_calls(struct tu_rt_mono_state *st, uint32_t stage_idx,
                          uint32_t part_preserve)
{
   nir_shader *cs = st->cs;
   nir_function_impl *impl = nir_shader_get_entrypoint(cs);
   uint32_t resume_base = st->stage_pcs[stage_idx].resume_base;

   nir_intrinsic_instr *intr;
   while ((intr = tu_find_next_mono_call_intrinsic(impl)) != NULL) {
      nir_builder rb = nir_builder_at(nir_before_instr(&intr->instr));

      if (intr->intrinsic == nir_intrinsic_ho_load_trace_attribs) {
         nir_def *ha[8];
         for (unsigned k = 0; k < 8; k++)
            ha[k] = nir_load_var(&rb, st->hit_attribs[k]);
         nir_def_rewrite_uses(&intr->def, nir_vec(&rb, ha, 8));
         nir_instr_remove(&intr->instr);
         continue;
      }

      if (intr->intrinsic == nir_intrinsic_ho_shader_record_handle) {
         nir_def *ho_st = intr->src[0].ssa;
         nir_def *sbt_idx = intr->src[1].ssa;
         nir_def *cmd2 = nir_load_var(&rb, st->cmd2_iova);
         nir_def *z64 = nir_imm_int64(&rb, 0);
         nir_def *rec_hit = z64;
         nir_def *rec_else = z64;
         nir_push_if(&rb, nir_ieq_imm(&rb, ho_st, 1));
         {
            nir_def *hit_base = NULL, *hit_size = NULL, *hit_stride = NULL;
            tu_load_sbt_table_info(
               &rb, cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
               &hit_base, &hit_size, &hit_stride);
            nir_def *dummy_id = NULL, *rec_ptr = NULL;
            tu_lookup_sbt_entry(&rb, hit_base, hit_size, hit_stride, sbt_idx,
                                &dummy_id, NULL, NULL, &rec_ptr);
            rec_hit = rec_ptr;
         }
         nir_push_else(&rb, NULL);
         {
            nir_def *rec_miss = z64;
            nir_push_if(&rb, nir_ieq_imm(&rb, ho_st, 2));
            {
               nir_def *miss_base = NULL, *miss_size = NULL, *miss_stride = NULL;
               tu_load_sbt_table_info(
                  &rb, cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, missShaderBindingTableAddress),
                  &miss_base, &miss_size, &miss_stride);
               nir_def *dummy_id = NULL, *rec_ptr = NULL;
               tu_lookup_sbt_entry(&rb, miss_base, miss_size, miss_stride, sbt_idx,
                                   &dummy_id, NULL, NULL, &rec_ptr);
               rec_miss = rec_ptr;
            }
            nir_pop_if(&rb, NULL);
            rec_else = nir_if_phi(&rb, rec_miss, z64);
         }
         nir_pop_if(&rb, NULL);
         nir_def *rec = nir_if_phi(&rb, rec_hit, rec_else);
         nir_def_rewrite_uses(&intr->def, nir_unpack_64_2x32(&rb, rec));
         nir_instr_remove(&intr->instr);
         continue;
      }

      if (intr->intrinsic == nir_intrinsic_ho_prepare_exec) {
         nir_def *s0 = intr->src[0].ssa;
         nir_def *s1 = intr->src[1].ssa;
         nir_def *s2 = intr->src[2].ssa;
         nir_def *s3 = intr->src[3].ssa;
         nir_def *s4 = intr->src[4].ssa;
         nir_def *s5 = intr->src[5].ssa;
         nir_def *s6 = intr->src[6].ssa;
         nir_def *s7 = intr->src[7].ssa;
         nir_def *s8 = intr->src[8].ssa;

         nir_def *meta = nir_channel(&rb, s0, 0);
         nir_store_var(&rb, st->hit_kind, nir_ubitfield_extract_imm(&rb, meta, 8, 8), 0x1);
         nir_store_var(&rb, st->tmax, nir_channel(&rb, s0, 2), 0x1);
         nir_store_var(&rb, st->prim_id, nir_channel(&rb, s0, 3), 0x1);
         nir_store_var(&rb, st->geom_id, nir_channel(&rb, s1, 0), 0x1);
         nir_store_var(&rb, st->inst_id, nir_channel(&rb, s1, 1), 0x1);
         nir_store_var(&rb, st->inst_custom_idx, nir_channel(&rb, s1, 2), 0x1);
         nir_store_var(&rb, st->ray_flags, nir_channel(&rb, s1, 3), 0x1);
         nir_store_var(&rb, st->inst_addr, nir_pack_64_2x32(&rb, nir_channels(&rb, s2, 0x3)), 0x1);
         nir_store_var(&rb, st->prim_addr, nir_pack_64_2x32(&rb, nir_channels(&rb, s2, 0xc)), 0x1);
         nir_store_var(&rb, st->cull_mask, nir_channel(&rb, s3, 0), 0x1);
         nir_store_var(&rb, st->tmin, nir_channel(&rb, s3, 1), 0x1);
         nir_store_var(&rb, st->world_origin,
                       nir_vec3(&rb, nir_channel(&rb, s3, 2), nir_channel(&rb, s3, 3), nir_channel(&rb, s4, 0)), 0x7);
         nir_store_var(&rb, st->world_direction,
                       nir_vec3(&rb, nir_channel(&rb, s4, 1), nir_channel(&rb, s4, 2), nir_channel(&rb, s4, 3)), 0x7);
         nir_store_var(&rb, st->obj_origin,
                       nir_vec3(&rb, nir_channel(&rb, s5, 0), nir_channel(&rb, s5, 1), nir_channel(&rb, s5, 2)), 0x7);
         nir_store_var(&rb, st->obj_direction,
                       nir_vec3(&rb, nir_channel(&rb, s5, 3), nir_channel(&rb, s6, 0), nir_channel(&rb, s6, 1)), 0x7);
         nir_store_var(&rb, st->hit_attribs[0], nir_channel(&rb, s6, 2), 0x1);
         nir_store_var(&rb, st->hit_attribs[1], nir_channel(&rb, s6, 3), 0x1);
         nir_store_var(&rb, st->hit_attribs[2], nir_channel(&rb, s7, 0), 0x1);
         nir_store_var(&rb, st->hit_attribs[3], nir_channel(&rb, s7, 1), 0x1);
         nir_store_var(&rb, st->hit_attribs[4], nir_channel(&rb, s7, 2), 0x1);
         nir_store_var(&rb, st->hit_attribs[5], nir_channel(&rb, s7, 3), 0x1);
         nir_store_var(&rb, st->hit_attribs[6], nir_channel(&rb, s8, 0), 0x1);
         nir_store_var(&rb, st->hit_attribs[7], nir_channel(&rb, s8, 1), 0x1);

         nir_def_rewrite_uses(&intr->def,
                              nir_vec2(&rb, nir_iand_imm(&rb, meta, 0xffu), nir_channel(&rb, s0, 1)));
         nir_instr_remove(&intr->instr);
         continue;
      }

      if (intr->intrinsic == nir_intrinsic_ho_load_trace_result) {
         nir_def *v0 = nir_load_var(&rb, st->ho_trace_res[0]);
         nir_def *v1 = nir_load_var(&rb, st->ho_trace_res[1]);
         nir_def *v2 = nir_load_var(&rb, st->ho_trace_res[2]);
         nir_def *z = nir_imm_int(&rb, 0);
         nir_def *r[16] = {
            nir_channel(&rb, v0, 0), nir_channel(&rb, v0, 1), nir_channel(&rb, v0, 2), nir_channel(&rb, v0, 3),
            nir_channel(&rb, v1, 0), nir_channel(&rb, v1, 1), nir_channel(&rb, v1, 2), nir_channel(&rb, v1, 3),
            nir_channel(&rb, v2, 0), nir_channel(&rb, v2, 1), nir_channel(&rb, v2, 2), z,
            z, z, z, z,
         };
         nir_def_rewrite_uses(&intr->def, nir_vec(&rb, r, 16));
         nir_instr_remove(&intr->instr);
         continue;
      }

      if (intr->intrinsic == nir_intrinsic_ho_trace_ray) {
         nir_def *accel = intr->src[0].ssa;
         nir_def *rflags = intr->src[1].ssa;
         nir_def *cmask = nir_iand_imm(&rb, intr->src[2].ssa, 0xffu);
         nir_def *sbt_off = nir_iand_imm(&rb, intr->src[3].ssa, 0xfu);
         nir_def *sbt_stride = nir_iand_imm(&rb, intr->src[4].ssa, 0xfu);
         nir_def *miss_idx = nir_iand_imm(&rb, intr->src[5].ssa, 0xffffu);
         nir_def *worig = intr->src[6].ssa;
         nir_def *tmin_v = intr->src[7].ssa;
         nir_def *wdir = intr->src[8].ssa;
         nir_def *tmax_v = intr->src[9].ssa;
         nir_def *payload_off = intr->src[10].ssa;

         nir_def *trav_rflags = rflags;
         if (st->create_flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR)
            trav_rflags = nir_ior_imm(&rb, trav_rflags, SpvRayFlagsSkipTrianglesKHRMask);
         if (st->create_flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR)
            trav_rflags = nir_ior_imm(&rb, trav_rflags, SpvRayFlagsSkipAABBsKHRMask);

         nir_store_var(&rb, st->trav_sbt_off, sbt_off, 0x1);
         nir_store_var(&rb, st->trav_sbt_stride, sbt_stride, 0x1);
         nir_store_var(&rb, st->trav_caller_sp,
                       nir_iadd_imm(&rb, nir_load_var(&rb, st->sp), part_preserve), 0x1);
         nir_store_var(&rb, st->ray_flags, rflags, 0x1);
         nir_store_var(&rb, st->cull_mask, cmask, 0x1);
         nir_store_var(&rb, st->world_origin, worig, 0x7);
         nir_store_var(&rb, st->tmin, tmin_v, 0x1);
         nir_store_var(&rb, st->world_direction, wdir, 0x7);
         nir_store_var(&rb, st->ahit_payload_offset,
                       nir_iadd(&rb, nir_load_var(&rb, st->sp), payload_off), 0x1);

         struct tu_rt_traversal_cbs cbs = {};
         cbs.run_any_hit = tu_rt_cb_any_hit;
         cbs.run_intersection = tu_rt_cb_intersection;
         struct tu_rt_traversal_result trav = {};
         tu_nir_build_hw_ray_traversal(
            &rb, nir_var_function_temp, accel, trav_rflags, cmask, worig, tmin_v,
            wdir, tmax_v, &cbs, st, st->allow_omm, &trav, st->max_lds_size);

         nir_def *has_hit = nir_ine_imm(&rb, trav.committed_type, 0);
         nir_def *z1 = nir_imm_int(&rb, 0);
         nir_def *z64 = nir_imm_int64(&rb, 0);
         for (unsigned k = 0; k < 8; k++)
            nir_store_var(&rb, st->hit_attribs[k], nir_bcsel(&rb, has_hit, trav.hit_attribs[k], z1), 0x1);
         nir_def *state_val = nir_bcsel(&rb, has_hit, nir_imm_int(&rb, 1), nir_imm_int(&rb, 2));
         nir_def *hk = nir_bcsel(&rb, has_hit, trav.hit_kind, z1);
         nir_def *meta = nir_ior(&rb, state_val, nir_ishl_imm(&rb, nir_iand_imm(&rb, hk, 0xffu), 8));
         nir_def *hit_sbt = nir_iadd(&rb, nir_iadd(&rb, sbt_off, nir_imul(&rb, sbt_stride, trav.geom_id)),
                                     trav.sbt_offset);
         nir_def *sbt_idx = nir_bcsel(&rb, has_hit, hit_sbt, miss_idx);
         nir_def *ia = nir_unpack_64_2x32(&rb, nir_bcsel(&rb, has_hit, trav.inst_addr, z64));
         nir_def *pa = nir_unpack_64_2x32(&rb, nir_bcsel(&rb, has_hit, trav.prim_addr, z64));
         nir_def *tlas_u = nir_unpack_64_2x32(&rb, accel);
         nir_def *comps[16] = {
            meta, sbt_idx, nir_bcsel(&rb, has_hit, trav.t, tmax_v),
            nir_bcsel(&rb, has_hit, trav.prim_id, z1),
            nir_bcsel(&rb, has_hit, trav.geom_id, z1),
            nir_bcsel(&rb, has_hit, trav.inst_id, z1),
            nir_bcsel(&rb, has_hit, trav.inst_custom_idx, z1),
            nir_channel(&rb, ia, 0), nir_channel(&rb, ia, 1),
            nir_channel(&rb, pa, 0), nir_channel(&rb, pa, 1),
            nir_channel(&rb, tlas_u, 0), nir_channel(&rb, tlas_u, 1),
            z1, z1, z1,
         };
         nir_def_rewrite_uses(&intr->def, nir_vec(&rb, comps, 16));
         nir_instr_remove(&intr->instr);
         continue;
      }

      uint32_t call_idx = nir_intrinsic_call_idx(intr);
      uint32_t preserve = ALIGN_POT(nir_intrinsic_stack_size(intr), 16);
      uint32_t ret_pc = resume_base + call_idx;

      if (intr->intrinsic == nir_intrinsic_rt_ho_execute_shader) {
         nir_def *token = intr->src[0].ssa;
         nir_def *payload_off = intr->src[1].ssa;
         nir_def *ho_st = nir_channel(&rb, token, 0);
         nir_def *sbt_idx = nir_channel(&rb, token, 1);

         nir_def *cmd2 = nir_load_var(&rb, st->cmd2_iova);
         nir_variable *callee_pc = nir_local_variable_create(impl, glsl_uint_type(), "ser_pc");
         nir_variable *callee_rec = nir_local_variable_create(impl, glsl_uint64_t_type(), "ser_rec");
         nir_store_var(&rb, callee_pc, nir_imm_int(&rb, 0), 0x1);
         nir_store_var(&rb, callee_rec, nir_imm_int64(&rb, 0), 0x1);

         nir_push_if(&rb, nir_ieq_imm(&rb, ho_st, 1));
         {
            nir_def *skip_chit = nir_test_mask(
               &rb, nir_load_var(&rb, st->ray_flags),
               SpvRayFlagsSkipClosestHitShaderKHRMask);
            nir_push_if(&rb, nir_inot(&rb, skip_chit));
            {
               nir_def *hit_base = NULL, *hit_size = NULL, *hit_stride = NULL;
               tu_load_sbt_table_info(
                  &rb, cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
                  &hit_base, &hit_size, &hit_stride);
               nir_def *chit_id = NULL, *rec_ptr = NULL;
               tu_lookup_sbt_entry(&rb, hit_base, hit_size, hit_stride, sbt_idx,
                                   &chit_id, NULL, NULL, &rec_ptr);
               nir_store_var(&rb, callee_rec, rec_ptr, 0x1);
               tu_emit_resolve_pc(&rb, st, MESA_SHADER_CLOSEST_HIT, chit_id, callee_pc);
            }
            nir_pop_if(&rb, NULL);
         }
         nir_push_else(&rb, NULL);
         {
            nir_push_if(&rb, nir_ieq_imm(&rb, ho_st, 2));
            {
               nir_def *miss_base = NULL, *miss_size = NULL, *miss_stride = NULL;
               tu_load_sbt_table_info(
                  &rb, cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, missShaderBindingTableAddress),
                  &miss_base, &miss_size, &miss_stride);
               nir_def *miss_id = NULL, *rec_ptr = NULL;
               tu_lookup_sbt_entry(&rb, miss_base, miss_size, miss_stride, sbt_idx,
                                   &miss_id, NULL, NULL, &rec_ptr);
               nir_store_var(&rb, callee_rec, rec_ptr, 0x1);
               tu_emit_resolve_pc(&rb, st, MESA_SHADER_MISS, miss_id, callee_pc);
            }
            nir_pop_if(&rb, NULL);
         }
         nir_pop_if(&rb, NULL);

         nir_def *cpc = nir_load_var(&rb, callee_pc);
         nir_push_if(&rb, nir_ine_imm(&rb, cpc, 0));
         {
            tu_push_rt_call_frame_pc(&rb, st, ret_pc, preserve, payload_off,
                                     nir_load_var(&rb, callee_rec), cpc);
         }
         nir_push_else(&rb, NULL);
         {
            nir_store_var(&rb, st->pc, nir_imm_int(&rb, ret_pc), 0x1);
            nir_store_var(&rb, st->did_call, nir_imm_true(&rb), 0x1);
         }
         nir_pop_if(&rb, NULL);

         nir_instr_remove(&intr->instr);
         continue;
      }

      if (intr->intrinsic == nir_intrinsic_rt_execute_callable) {
         nir_def *sbt_idx = intr->src[0].ssa;
         nir_def *payload_off = intr->src[1].ssa;

         nir_def *cmd2 = nir_load_var(&rb, st->cmd2_iova);
         nir_def *call_base = NULL, *call_size = NULL, *call_stride = NULL;
         tu_load_sbt_table_info(
            &rb, cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, callableShaderBindingTableAddress),
            &call_base, &call_size, &call_stride);

         nir_def *call_id = NULL, *call_rec = NULL;
         tu_lookup_sbt_entry(&rb, call_base, call_size, call_stride, sbt_idx,
                             &call_id, NULL, NULL, &call_rec);

         nir_variable *target_pc =
            nir_local_variable_create(impl, glsl_uint_type(), "call_pc");
         tu_emit_resolve_pc(&rb, st, MESA_SHADER_CALLABLE, call_id, target_pc);

         nir_def *tpc = nir_load_var(&rb, target_pc);
         nir_push_if(&rb, nir_ine_imm(&rb, tpc, 0));
         {
            tu_push_rt_call_frame_pc(&rb, st, ret_pc, preserve,
                                     payload_off, call_rec, tpc);
         }
         nir_push_else(&rb, NULL);
         {
            nir_store_var(&rb, st->pc, nir_imm_int(&rb, ret_pc), 0x1);
            nir_store_var(&rb, st->did_call, nir_imm_true(&rb), 0x1);
         }
         nir_pop_if(&rb, NULL);

         nir_instr_remove(&intr->instr);
         continue;
      }

      /* rt_trace_ray / rt_ho_trace_ray -> jump to single shared trav_pc */
      bool is_ho_trace = (intr->intrinsic == nir_intrinsic_rt_ho_trace_ray);
      nir_def *accel = intr->src[0].ssa;
      nir_def *rflags = intr->src[1].ssa;
      nir_def *cmask = nir_iand_imm(&rb, intr->src[2].ssa, 0xffu);
      nir_def *sbt_off = nir_iand_imm(&rb, intr->src[3].ssa, 0xfu);
      nir_def *sbt_stride = nir_iand_imm(&rb, intr->src[4].ssa, 0xfu);
      nir_def *miss_idx = nir_iand_imm(&rb, intr->src[5].ssa, 0xffffu);
      nir_def *worig = intr->src[6].ssa;
      nir_def *tmin_v = intr->src[7].ssa;
      nir_def *wdir = intr->src[8].ssa;
      nir_def *tmax_v = intr->src[9].ssa;
      nir_def *payload_off = intr->src[10].ssa;

      nir_store_var(&rb, st->trav_accel, accel, 0x1);
      nir_store_var(&rb, st->ray_flags, rflags, 0x1);
      nir_store_var(&rb, st->cull_mask, cmask, 0x1);
      nir_store_var(&rb, st->world_origin, worig, 0x7);
      nir_store_var(&rb, st->tmin, tmin_v, 0x1);
      nir_store_var(&rb, st->world_direction, wdir, 0x7);
      nir_store_var(&rb, st->tmax, tmax_v, 0x1);
      nir_store_var(&rb, st->trav_sbt_off, sbt_off, 0x1);
      nir_store_var(&rb, st->trav_sbt_stride, sbt_stride, 0x1);
      nir_store_var(&rb, st->trav_miss_idx, miss_idx, 0x1);
      nir_store_var(&rb, st->trav_ret_pc, nir_imm_int(&rb, ret_pc), 0x1);
      nir_store_var(&rb, st->trav_preserve, nir_imm_int(&rb, preserve), 0x1);
      nir_store_var(&rb, st->trav_payload_off, payload_off, 0x1);
      nir_store_var(&rb, st->trav_caller_sp,
                    nir_iadd_imm(&rb, nir_load_var(&rb, st->sp), preserve), 0x1);
      nir_store_var(&rb, st->trav_is_ho, nir_imm_bool(&rb, is_ho_trace), 0x1);
      nir_store_var(&rb, st->ahit_payload_offset,
                    nir_iadd(&rb, nir_load_var(&rb, st->sp), payload_off), 0x1);
      nir_store_var(&rb, st->pc, nir_imm_int(&rb, st->trav_pc), 0x1);
      nir_store_var(&rb, st->did_call, nir_imm_true(&rb), 0x1);

      nir_instr_remove(&intr->instr);
   }
   nir_progress(true, impl, nir_metadata_none);
}

static void
tu_emit_rt_stage_return(nir_builder *b, struct tu_rt_mono_state *st,
                        mesa_shader_stage stage)
{
   nir_push_if(b, nir_inot(b, nir_load_var(b, st->did_call)));
   {
      if (stage == MESA_SHADER_RAYGEN) {
         nir_store_var(b, st->pc, nir_imm_int(b, 0), 0x1);
      } else {
         nir_def *hdr = nir_load_global_offset(
            b, 4, 32, nir_load_var(b, st->fiber_stack_base),
            nir_iadd_imm(b, nir_load_var(b, st->sp), -TU_RT_FRAME_HEADER_SIZE),
            .align_mul = 16);
         nir_store_var(b, st->pc, nir_channel(b, hdr, 0), 0x1);
         nir_store_var(b, st->sp, nir_channel(b, hdr, 1), 0x1);
         nir_store_var(b, st->payload_offset, nir_channel(b, hdr, 2), 0x1);
      }
   }
   nir_pop_if(b, NULL);
}

static simple_mtx_t tu_rt_compile_mtx = SIMPLE_MTX_INITIALIZER;

static VkResult
tu_compile_monolithic_rt_shader(struct tu_device *dev,
                                  struct vk_pipeline_cache *cache,
                                  struct tu_ray_tracing_pipeline *pipeline,
                                  struct tu_pipeline_layout *layout,
                                  VkPipelineCreateFlags2KHR flags,
                                  bool uses_heaps,
                                  const uint8_t pipe_key[BLAKE3_KEY_LEN + 1])
{
   struct tu_rt_mono_state st = {};
   st.pipeline = pipeline;
   st.create_flags = flags;
   st.stage_pcs = static_cast<struct tu_rt_mono_stage_pcs *>(
      calloc(MAX2(pipeline->stage_count, 1u), sizeof(st.stage_pcs[0])));
   if (!st.stage_pcs)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   const nir_shader_compiler_options *nir_opts = ir3_get_compiler_options(dev->compiler);
   nir_shader *cs = nir_shader_create(NULL, MESA_SHADER_COMPUTE, nir_opts);
   cs->info.workgroup_size[0] = 8;
   cs->info.workgroup_size[1] = 8;
   cs->info.workgroup_size[2] = 1;
   cs->info.workgroup_size_variable = false;
   const unsigned rt_sg_size =
      dev->physical_device->expose_double_threadsize
         ? dev->compiler->info->threadsize_base * 2
         : dev->compiler->info->threadsize_base;
   cs->info.api_subgroup_size = rt_sg_size;
   cs->info.min_subgroup_size = rt_sg_size;
   cs->info.max_subgroup_size = rt_sg_size;

   nir_function *main_fn = nir_function_create(cs, "main");
   main_fn->is_entrypoint = true;
   nir_builder b = nir_builder_at(nir_before_impl(nir_function_impl_create(main_fn)));
   st.cs = cs;
   st.b = &b;

   const struct glsl_type *v3 = glsl_vector_type(GLSL_TYPE_FLOAT, 3);
   st.cmd2_iova = nir_variable_create(cs, nir_var_shader_temp, glsl_uint64_t_type(), "st_cmd2");
   st.fiber_stack_base = nir_variable_create(cs, nir_var_shader_temp, glsl_uint64_t_type(), "st_fbase");
   st.pc = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_pc");
   st.sp = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_sp");
   st.payload_offset = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_poff");
   st.did_call = nir_variable_create(cs, nir_var_shader_temp, glsl_bool_type(), "st_dcall");
   st.ahit_sp = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_ahit_sp");
   st.isec_sp = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_isec_sp");
   st.ahit_payload_offset = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_ahit_poff");

   st.shader_record_ptr = nir_variable_create(cs, nir_var_shader_temp, glsl_uint64_t_type(), "st_rec");
   st.world_origin = nir_variable_create(cs, nir_var_shader_temp, v3, "st_wo");
   st.world_direction = nir_variable_create(cs, nir_var_shader_temp, v3, "st_wd");
   st.obj_origin = nir_variable_create(cs, nir_var_shader_temp, v3, "st_oo");
   st.obj_direction = nir_variable_create(cs, nir_var_shader_temp, v3, "st_od");
   st.tmin = nir_variable_create(cs, nir_var_shader_temp, glsl_float_type(), "st_tmin");
   st.tmax = nir_variable_create(cs, nir_var_shader_temp, glsl_float_type(), "st_tmax");
   st.ray_flags = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_flags");
   st.cull_mask = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_cm");
   st.prim_id = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_pid");
   st.geom_id = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_gid");
   st.inst_id = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_iid");
   st.inst_custom_idx = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_icid");
   st.hit_kind = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_hk");
   st.inst_addr = nir_variable_create(cs, nir_var_shader_temp, glsl_uint64_t_type(), "st_ia");
   st.prim_addr = nir_variable_create(cs, nir_var_shader_temp, glsl_uint64_t_type(), "st_pa");
   for (unsigned k = 0; k < 8; k++) {
      st.hit_attribs[k] = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_ha");
      st.isec_best_attribs[k] = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_iba");
      st.isec_cand_attribs[k] = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_ica");
   }
   st.ahit_result = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_ahres");
   st.isec_accepted = nir_variable_create(cs, nir_var_shader_temp, glsl_bool_type(), "st_iacc");
   st.isec_terminate = nir_variable_create(cs, nir_var_shader_temp, glsl_bool_type(), "st_iterm");
   st.isec_best_t = nir_variable_create(cs, nir_var_shader_temp, glsl_float_type(), "st_ibt");
   st.isec_best_kind = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_ibk");
   st.trav_accel = nir_variable_create(cs, nir_var_shader_temp, glsl_uint64_t_type(), "st_tacc");
   st.trav_sbt_off = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_tso");
   st.trav_sbt_stride = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_tss");
   st.trav_miss_idx = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_tmi");
   st.trav_ret_pc = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_trpc");
   st.trav_preserve = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_tpres");
   st.trav_payload_off = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_tpoff");
   st.trav_caller_sp = nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "st_tcsp");
   st.trav_is_ho = nir_variable_create(cs, nir_var_shader_temp, glsl_bool_type(), "st_tho");
   for (unsigned v = 0; v < 3; v++)
      st.ho_trace_res[v] = nir_variable_create(cs, nir_var_shader_temp, glsl_vector_type(GLSL_TYPE_UINT, 4), "st_hores");
   st.allow_omm = dev->vk.enabled_extensions.KHR_opacity_micromap;
   /* Native A8xx OPC_SIN/OPC_COS lowers RT pipeline register pressure enough
    * that keeping the traversal stack in GPRs outperforms the LDS stack on
    * PathTrace (114.5 vs 118.9 ms @ 1100 MHz). Keep auto-LDS in compute RQ. */
   st.max_lds_size = 0;
   st.cur_isec_scratch = 0;
   for (uint32_t k = 0; k < pipeline->stage_count; k++) {
      if (pipeline->stages[k].stage == MESA_SHADER_INTERSECTION)
         st.cur_isec_scratch = MAX2(st.cur_isec_scratch, pipeline->stages[k].stack_size);
   }

   st.next_pc = 1;
   st.trav_pc = st.next_pc++;
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      struct tu_rt_stage_info *s = &pipeline->stages[i];
      if (!tu_rt_stage_is_recursive(s->stage))
         continue;
      bool dup = false;
      for (uint32_t j = 0; j < i; j++) {
         if (pipeline->stages[j].stage == s->stage &&
             pipeline->stages[j].id == s->id) {
            st.stage_pcs[i] = st.stage_pcs[j];
            dup = true;
            break;
         }
      }
      if (!dup) {
         st.stage_pcs[i].entry_pc = st.next_pc++;
         st.stage_pcs[i].resume_base = st.next_pc;
         st.next_pc += s->num_resumes;
      }
   }

   nir_def *u0 = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 0, .range = 16);
   nir_def *u1 = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 16, .range = 16);
   nir_def *cmd2_iova = nir_pack_64_2x32(&b, nir_channels(&b, u0, 0x3));
   nir_def *scratch_iova = nir_pack_64_2x32(&b, nir_channels(&b, u0, 0xc));
   nir_def *stack_stride = nir_channel(&b, u1, 0);

   nir_store_var(&b, st.cmd2_iova, cmd2_iova, 0x1);

   nir_def *launch_id = nir_load_global_invocation_id(&b, 32);
   nir_def *launch_size = nir_load_global(
      &b, 3, 32,
      nir_iadd_imm(&b, cmd2_iova, offsetof(VkTraceRaysIndirectCommand2KHR, width)),
      .access = static_cast<gl_access_qualifier>(
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
      .align_mul = 4);
   nir_def *in_bounds = nir_iand(
      &b, nir_ult(&b, nir_channel(&b, launch_id, 0), nir_channel(&b, launch_size, 0)),
      nir_iand(&b, nir_ult(&b, nir_channel(&b, launch_id, 1), nir_channel(&b, launch_size, 1)),
               nir_ult(&b, nir_channel(&b, launch_id, 2), nir_channel(&b, launch_size, 2))));

   nir_push_if(&b, in_bounds);
   {
      uint32_t warps_per_sp = MAX2(dev->physical_device->info->fibers_per_sp / 64u, 64u);
      nir_def *sm = nir_load_core_id(&b);
      nir_def *warp = nir_load_warp_id_nv(&b);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *slot = nir_iadd(
         &b, nir_imul_imm(&b, nir_iadd(&b, nir_imul_imm(&b, sm, warps_per_sp), warp), 64u),
         lane);
      nir_def *fbase = nir_iadd(&b, scratch_iova,
                                nir_umul_2x32_64(&b, slot, stack_stride));
      nir_store_var(&b, st.fiber_stack_base, fbase, 0x1);
      nir_store_var(&b, st.sp, nir_imm_int(&b, 0), 0x1);
      nir_store_var(&b, st.payload_offset, nir_imm_int(&b, 0), 0x1);

      nir_def *rgen_rec = nir_load_global_offset(
         &b, 4, 32, cmd2_iova,
         nir_imm_int(&b, offsetof(VkTraceRaysIndirectCommand2KHR, raygenShaderRecordAddress)),
         .access = static_cast<gl_access_qualifier>(
            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
         .align_mul = 8);
      nir_def *rgen_addr = nir_pack_64_2x32(&b, nir_channels(&b, rgen_rec, 0x3));
      nir_def *rgen_size = nir_pack_64_2x32(&b, nir_channels(&b, rgen_rec, 0xc));
      nir_def *has_rgen = nir_iand(&b, nir_ine_imm(&b, rgen_addr, 0),
                                   nir_uge_imm(&b, rgen_size, 32));

      nir_def *rgen_zero = nir_imm_int64(&b, 0);
      nir_def *rgen_id = rgen_zero;
      nir_push_if(&b, has_rgen);
      {
         rgen_id = nir_load_global(&b, 1, 64, rgen_addr,
                                   .access = static_cast<gl_access_qualifier>(
                                      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                   .align_mul = 8);
      }
      nir_pop_if(&b, NULL);
      rgen_id = nir_if_phi(&b, rgen_id, rgen_zero);

      nir_store_var(&b, st.shader_record_ptr, nir_iadd_imm(&b, rgen_addr, 32), 0x1);
      tu_emit_resolve_pc(&b, &st, MESA_SHADER_RAYGEN, rgen_id, st.pc);

      nir_loop *main_loop = nir_push_loop(&b);
      {
         nir_def *cur_pc = nir_load_var(&b, st.pc);
         nir_push_if(&b, nir_ieq_imm(&b, cur_pc, 0));
         {
            nir_jump(&b, nir_jump_break);
         }
         nir_pop_if(&b, NULL);

         nir_store_var(&b, st.did_call, nir_imm_false(&b), 0x1);

         uint32_t branch_depth = 0;
         for (uint32_t i = 0; i < pipeline->stage_count; i++) {
            struct tu_rt_stage_info *s = &pipeline->stages[i];
            if (!tu_rt_stage_is_recursive(s->stage))
               continue;
            bool dup = false;
            for (uint32_t j = 0; j < i; j++) {
               if (pipeline->stages[j].stage == s->stage &&
                   pipeline->stages[j].id == s->id) {
                  dup = true;
                  break;
               }
            }
            if (dup)
               continue;

            for (uint32_t p = 0; p < 1 + s->num_resumes; p++) {
               uint32_t this_pc = p == 0 ? st.stage_pcs[i].entry_pc
                                         : st.stage_pcs[i].resume_base + (p - 1);
               nir_shader *part_src = p == 0 ? s->nir : s->resume_nirs[p - 1];

               nir_if *pc_if = nir_push_if(&b, nir_ieq_imm(&b, cur_pc, this_pc));
               {
                  nir_shader *tmp = nir_shader_clone(NULL, part_src);
                  struct tu_rt_part_vars pv;
                  tu_clone_part_vars_init(tmp, &pv);
                  tu_lower_part_scratch_and_sysvals(tmp, &pv);
                  struct hash_table *remap = tu_build_part_remap(&st, &pv, false, false);
                  nir_inline_function_impl(&b, nir_shader_get_entrypoint(tmp),
                                           NULL, remap);
                  _mesa_hash_table_destroy(remap, NULL);
                  ralloc_free(tmp);

                  tu_lower_monolithic_calls(&st, i, s->stack_size);
                  b.cursor = nir_after_cf_list(&pc_if->then_list);
                  tu_emit_rt_stage_return(&b, &st, s->stage);
               }
               nir_push_else(&b, pc_if);
               branch_depth++;
            }
         }
         nir_if *trav_if = nir_push_if(&b, nir_ieq_imm(&b, cur_pc, st.trav_pc));
         {
            nir_def *accel = nir_load_var(&b, st.trav_accel);
            nir_def *rflags = nir_load_var(&b, st.ray_flags);
            nir_def *trav_rflags = rflags;
            if (st.create_flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR)
               trav_rflags = nir_ior_imm(&b, trav_rflags, SpvRayFlagsSkipTrianglesKHRMask);
            if (st.create_flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR)
               trav_rflags = nir_ior_imm(&b, trav_rflags, SpvRayFlagsSkipAABBsKHRMask);
            nir_def *cmask = nir_load_var(&b, st.cull_mask);
            nir_def *worig = nir_load_var(&b, st.world_origin);
            nir_def *tmin_v = nir_load_var(&b, st.tmin);
            nir_def *wdir = nir_load_var(&b, st.world_direction);
            nir_def *tmax_v = nir_load_var(&b, st.tmax);
            nir_def *sbt_off = nir_load_var(&b, st.trav_sbt_off);
            nir_def *sbt_stride = nir_load_var(&b, st.trav_sbt_stride);
            nir_def *miss_idx = nir_load_var(&b, st.trav_miss_idx);
            nir_def *ret_pc_d = nir_load_var(&b, st.trav_ret_pc);
            nir_def *preserve_d = nir_load_var(&b, st.trav_preserve);
            nir_def *payload_off = nir_load_var(&b, st.trav_payload_off);

            struct tu_rt_traversal_cbs cbs = {};
            cbs.run_any_hit = tu_rt_cb_any_hit;
            cbs.run_intersection = tu_rt_cb_intersection;

            struct tu_rt_traversal_result trav = {};
            tu_nir_build_hw_ray_traversal(
               &b, nir_var_function_temp, accel, trav_rflags, cmask, worig, tmin_v,
               wdir, tmax_v, &cbs, &st, st.allow_omm, &trav, st.max_lds_size);

            nir_def *has_hit = nir_ine_imm(&b, trav.committed_type, 0);
            nir_def *z1 = nir_imm_int(&b, 0);
            nir_def *z64 = nir_imm_int64(&b, 0);

            nir_push_if(&b, nir_load_var(&b, st.trav_is_ho));
            {
               for (unsigned k = 0; k < 8; k++)
                  nir_store_var(&b, st.hit_attribs[k], nir_bcsel(&b, has_hit, trav.hit_attribs[k], z1), 0x1);
               nir_def *state_val = nir_bcsel(&b, has_hit, nir_imm_int(&b, 1), nir_imm_int(&b, 2));
               nir_def *hk = nir_bcsel(&b, has_hit, trav.hit_kind, z1);
               nir_def *meta = nir_ior(&b, state_val, nir_ishl_imm(&b, nir_iand_imm(&b, hk, 0xffu), 8));
               nir_def *hit_sbt = nir_iadd(&b, nir_iadd(&b, sbt_off, nir_imul(&b, sbt_stride, trav.geom_id)),
                                           trav.sbt_offset);
               nir_def *sbt_idx = nir_bcsel(&b, has_hit, hit_sbt, miss_idx);
               nir_def *ia = nir_unpack_64_2x32(&b, nir_bcsel(&b, has_hit, trav.inst_addr, z64));
               nir_def *pa = nir_unpack_64_2x32(&b, nir_bcsel(&b, has_hit, trav.prim_addr, z64));
               nir_store_var(&b, st.ho_trace_res[0],
                             nir_vec4(&b, meta, sbt_idx, nir_bcsel(&b, has_hit, trav.t, tmax_v),
                                      nir_bcsel(&b, has_hit, trav.prim_id, z1)), 0xf);
               nir_store_var(&b, st.ho_trace_res[1],
                             nir_vec4(&b, nir_bcsel(&b, has_hit, trav.geom_id, z1),
                                      nir_bcsel(&b, has_hit, trav.inst_id, z1),
                                      nir_bcsel(&b, has_hit, trav.inst_custom_idx, z1),
                                      nir_channel(&b, ia, 0)), 0xf);
               nir_store_var(&b, st.ho_trace_res[2],
                             nir_vec4(&b, nir_channel(&b, ia, 1),
                                      nir_channel(&b, pa, 0),
                                      nir_channel(&b, pa, 1),
                                      z1), 0x7);
               nir_store_var(&b, st.pc, ret_pc_d, 0x1);
               nir_store_var(&b, st.did_call, nir_imm_true(&b), 0x1);
            }
            nir_push_else(&b, NULL);
            {
               nir_def *cmd2 = nir_load_var(&b, st.cmd2_iova);
               nir_def *skip_chit =
                  nir_test_mask(&b, rflags, SpvRayFlagsSkipClosestHitShaderKHRMask);
               nir_variable *callee_pc =
                  nir_local_variable_create(nir_shader_get_entrypoint(cs), glsl_uint_type(), "trace_pc");
               nir_variable *callee_rec =
                  nir_local_variable_create(nir_shader_get_entrypoint(cs), glsl_uint64_t_type(), "trace_rec");
               nir_store_var(&b, callee_pc, z1, 0x1);
               nir_store_var(&b, callee_rec, z64, 0x1);

               nir_push_if(&b, has_hit);
               {
                  nir_push_if(&b, nir_inot(&b, skip_chit));
                  {
                     nir_def *hit_base = NULL, *hit_size = NULL, *hit_stride = NULL;
                     tu_load_sbt_table_info(
                        &b, cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
                        &hit_base, &hit_size, &hit_stride);
                     nir_def *hit_idx = nir_iadd(
                        &b, nir_iadd(&b, sbt_off, nir_imul(&b, sbt_stride, trav.geom_id)),
                        trav.sbt_offset);
                     nir_def *chit_id = NULL, *rec_ptr = NULL;
                     tu_lookup_sbt_entry(&b, hit_base, hit_size, hit_stride, hit_idx,
                                         &chit_id, NULL, NULL, &rec_ptr);
                     nir_store_var(&b, callee_rec, rec_ptr, 0x1);
                     tu_emit_resolve_pc(&b, &st, MESA_SHADER_CLOSEST_HIT, chit_id, callee_pc);

                     nir_store_var(&b, st.tmax, trav.t, 0x1);
                     nir_store_var(&b, st.prim_id, trav.prim_id, 0x1);
                     nir_store_var(&b, st.geom_id, trav.geom_id, 0x1);
                     nir_store_var(&b, st.inst_id, trav.inst_id, 0x1);
                     nir_store_var(&b, st.inst_custom_idx, trav.inst_custom_idx, 0x1);
                     nir_store_var(&b, st.hit_kind, trav.hit_kind, 0x1);
                     nir_store_var(&b, st.inst_addr, trav.inst_addr, 0x1);
                     nir_store_var(&b, st.prim_addr, trav.prim_addr, 0x1);
                     for (unsigned k = 0; k < 8; k++)
                        nir_store_var(&b, st.hit_attribs[k], trav.hit_attribs[k], 0x1);

                     nir_def *wto_rows[3];
                     for (unsigned r = 0; r < 3; r++) {
                        wto_rows[r] = nir_load_global(
                           &b, 4, 32,
                           nir_iadd_imm(&b, trav.inst_addr,
                                        offsetof(struct tu_instance_descriptor, wto_matrix.values) + r * 16),
                           .access = static_cast<gl_access_qualifier>(
                              ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                           .align_mul = 16);
                     }
                     nir_store_var(&b, st.obj_origin,
                                   tu_nir_build_vec3_mat_mult(&b, worig, wto_rows, true), 0x7);
                     nir_store_var(&b, st.obj_direction,
                                   tu_nir_build_vec3_mat_mult(&b, wdir, wto_rows, false), 0x7);
                  }
                  nir_pop_if(&b, NULL);
               }
               nir_push_else(&b, NULL);
               {
                  nir_def *miss_base = NULL, *miss_size = NULL, *miss_stride = NULL;
                  tu_load_sbt_table_info(
                     &b, cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, missShaderBindingTableAddress),
                     &miss_base, &miss_size, &miss_stride);
                  nir_def *miss_id = NULL, *rec_ptr = NULL;
                  tu_lookup_sbt_entry(&b, miss_base, miss_size, miss_stride, miss_idx,
                                      &miss_id, NULL, NULL, &rec_ptr);
                  nir_store_var(&b, callee_rec, rec_ptr, 0x1);
                  tu_emit_resolve_pc(&b, &st, MESA_SHADER_MISS, miss_id, callee_pc);
                  nir_store_var(&b, st.tmax, tmax_v, 0x1);
               }
               nir_pop_if(&b, NULL);

               nir_def *cpc = nir_load_var(&b, callee_pc);
               nir_push_if(&b, nir_ine_imm(&b, cpc, 0));
               {
                  tu_push_rt_call_frame_pc_dyn(&b, &st, ret_pc_d, preserve_d, payload_off,
                                               nir_load_var(&b, callee_rec), cpc);
               }
               nir_push_else(&b, NULL);
               {
                  nir_store_var(&b, st.pc, ret_pc_d, 0x1);
                  nir_store_var(&b, st.did_call, nir_imm_true(&b), 0x1);
               }
               nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);
         }
         nir_push_else(&b, trav_if);
         branch_depth++;
         nir_store_var(&b, st.pc, nir_imm_int(&b, 0), 0x1);
         while (branch_depth--)
            nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, main_loop);
   }
   nir_pop_if(&b, NULL);

   free(st.stage_pcs);
   nir_validate_shader(cs, "after tu_compile_monolithic_rt_shader");

   struct tu_shader_key comp_key = {};
   tu_shader_key_subgroup_size(&comp_key, false, true, NULL, dev);
   comp_key.version = dev->instance->drirc.misc.override_compute_shader_version;
   struct tu_shader_info comp_info = {};
   comp_info.uses_descriptor_heaps = uses_heaps;
   uint32_t total_emb = 0;
   for (uint32_t i = 0; i < pipeline->stage_count; i++)
      total_emb += pipeline->stages[i].embedded_sampler_count;
   if (total_emb > 0) {
      comp_info.embedded_samplers = ralloc_array(cs, struct vk_sampler_state, total_emb);
      comp_info.embedded_sampler_count = total_emb;
      uint32_t off = 0;
      for (uint32_t i = 0; i < pipeline->stage_count; i++) {
         uint32_t cnt = pipeline->stages[i].embedded_sampler_count;
         if (!cnt)
            continue;
         memcpy(&comp_info.embedded_samplers[off],
                pipeline->stages[i].embedded_samplers,
                cnt * sizeof(struct vk_sampler_state));
         off += cnt;
      }
   }
   struct ir3_shader_key ir3_key = {};

   const bool executable_info =
      (flags & VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0;
   char *nir_initial_disasm = executable_info
      ? nir_shader_as_str(cs, pipeline->base.executables_mem_ctx)
      : NULL;

   NIR_PASS(_, cs, nir_lower_continue_constructs);
   NIR_PASS(_, cs, nir_lower_system_values);
   NIR_PASS(_, cs, nir_lower_global_vars_to_local);
   NIR_PASS(_, cs, nir_lower_var_copies);
   NIR_PASS(_, cs, nir_lower_vars_to_ssa);
   tu_lower_nir(dev, cs, &comp_key, &ir3_key, &comp_info);
   NIR_PASS(_, cs, nir_lower_vars_to_ssa);
   NIR_PASS(_, cs, nir_recompute_io_bases, nir_var_shader_in | nir_var_shader_out);

   struct tu_shader *shader = NULL;
   /* Serialize monolithic RT compilation + IR3 lowering so AAA games linking
    * large RT libraries across many worker threads don't multiply peak NIR/IR3
    * compiler RSS and per-thread glibc malloc arenas (e.g. 7 x 100k-instr
    * shaders -> OOM on 14 GiB UMA tablets). */
   simple_mtx_lock(&tu_rt_compile_mtx);
   VkResult res = tu_shader_create(
      dev, &shader, cs, &comp_key, &comp_info, &ir3_key,
      pipe_key, BLAKE3_KEY_LEN + 1, layout, executable_info);
#if defined(__GLIBC__)
   malloc_trim(0);
#elif defined(__BIONIC__) && defined(M_PURGE)
   mallopt(M_PURGE, 0);
#endif
   simple_mtx_unlock(&tu_rt_compile_mtx);
   if (res != VK_SUCCESS)
      return res;

   pipeline->shader = shader;
   pipeline->base.shaders[MESA_SHADER_COMPUTE] = shader;
   pipeline->base.active_desc_sets = shader->active_desc_sets;
   pipeline->base.active_stages = VK_SHADER_STAGE_COMPUTE_BIT;

   res = tu_pipeline_allocate_cs(dev, &pipeline->base, layout, NULL, shader->variant);
   if (res != VK_SUCCESS)
      return res;
   tu6_emit_load_state(dev, &pipeline->base, layout);
   tu_cs_trim_suballoc(&pipeline->base.cs, &dev->pipeline_suballoc,
                       &dev->pipeline_mutex, &pipeline->base.bo);
   tu_append_executable(&pipeline->base, shader->variant, nir_initial_disasm);
   return VK_SUCCESS;
}

#define TU_PIPELINE_BINARY_RT_MAGIC   0x54555254u
#define TU_PIPELINE_BINARY_RT_VERSION 1u

bool
tu_rt_pipeline_serialize_binary(struct tu_ray_tracing_pipeline *pipeline,
                                struct blob *blob)
{
   blob_write_uint32(blob, TU_PIPELINE_BINARY_RT_MAGIC);
   blob_write_uint32(blob, TU_PIPELINE_BINARY_RT_VERSION);
   blob_write_uint32(blob, pipeline->is_library ? 1u : 0u);
   blob_write_uint32(blob, pipeline->uses_heaps ? 1u : 0u);
   blob_write_uint32(blob, pipeline->max_recursion_depth);
   blob_write_uint32(blob, pipeline->default_stack_size);
   blob_write_uint32(blob, pipeline->stage_count);
   blob_write_uint32(blob, pipeline->group_count);

   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      const struct tu_rt_stage_info *s = &pipeline->stages[i];
      blob_write_uint64(blob, s->id);
      blob_write_uint32(blob, static_cast<uint32_t>(s->stage));
      blob_write_uint32(blob, s->stack_size);
      blob_write_bytes(blob, s->sha1_blake3, BLAKE3_KEY_LEN);
      if (pipeline->is_library) {
         blob_write_uint8(blob, s->nir ? 1u : 0u);
         if (s->nir)
            nir_serialize(blob, s->nir, true);
         blob_write_uint32(blob, s->num_resumes);
         for (uint32_t r = 0; r < s->num_resumes; r++)
            nir_serialize(blob, s->resume_nirs[r], true);
         blob_write_uint32(blob, s->embedded_sampler_count);
         if (s->embedded_sampler_count && s->embedded_samplers) {
            blob_write_bytes(blob, s->embedded_samplers,
                             s->embedded_sampler_count * sizeof(struct vk_sampler_state));
         }
      }
   }

   if (pipeline->group_count > 0) {
      blob_write_bytes(blob, pipeline->groups,
                       pipeline->group_count * sizeof(struct tu_rt_group_info));
   }

   if (!pipeline->is_library) {
      if (!pipeline->shader)
         return false;
      uint32_t key_size = MIN2(pipeline->shader->base.key_size, BLAKE3_KEY_LEN + 1u);
      blob_write_uint32(blob, key_size);
      if (key_size > 0 && pipeline->shader->base.key_data)
         blob_write_bytes(blob, pipeline->shader->base.key_data, key_size);
      if (!tu_shader_ops.serialize(&pipeline->shader->base, blob))
         return false;
   }

   return !blob->out_of_memory;
}

static bool
tu_rt_pipeline_deserialize_binary(struct tu_device *dev,
                                  struct vk_pipeline_cache *cache,
                                  const void *data,
                                  size_t size,
                                  bool expect_library,
                                  struct tu_ray_tracing_pipeline *pipeline)
{
   if (!data || size < 32)
      return false;

   struct blob_reader reader;
   blob_reader_init(&reader, data, size);

   uint32_t magic = blob_read_uint32(&reader);
   uint32_t version = blob_read_uint32(&reader);
   uint32_t is_lib = blob_read_uint32(&reader);
   uint32_t uses_heaps = blob_read_uint32(&reader);
   uint32_t max_rec = blob_read_uint32(&reader);
   uint32_t def_stack = blob_read_uint32(&reader);
   uint32_t stage_cnt = blob_read_uint32(&reader);
   uint32_t group_cnt = blob_read_uint32(&reader);

   if (reader.overrun || magic != TU_PIPELINE_BINARY_RT_MAGIC ||
       version != TU_PIPELINE_BINARY_RT_VERSION ||
       (is_lib != 0) != expect_library)
      return false;

   struct tu_rt_stage_info *stages = static_cast<struct tu_rt_stage_info *>(
      calloc(MAX2(stage_cnt, 1u), sizeof(stages[0])));
   struct tu_rt_group_info *groups = static_cast<struct tu_rt_group_info *>(
      calloc(MAX2(group_cnt, 1u), sizeof(groups[0])));
   if (!stages || !groups) {
      free(stages);
      free(groups);
      return false;
   }

   const nir_shader_compiler_options *nir_opts = ir3_get_compiler_options(dev->compiler);
   struct tu_shader *shader = NULL;
   for (uint32_t i = 0; i < stage_cnt; i++) {
      struct tu_rt_stage_info *s = &stages[i];
      s->id = blob_read_uint64(&reader);
      s->stage = static_cast<mesa_shader_stage>(blob_read_uint32(&reader));
      s->stack_size = blob_read_uint32(&reader);
      blob_copy_bytes(&reader, s->sha1_blake3, BLAKE3_KEY_LEN);
      if (is_lib) {
         uint8_t has_nir = blob_read_uint8(&reader);
         if (reader.overrun)
            goto fail;
         if (has_nir) {
            s->nir = nir_deserialize(pipeline->stages_mem_ctx, nir_opts, &reader);
            if (!s->nir || reader.overrun)
               goto fail;
         }
         s->num_resumes = blob_read_uint32(&reader);
         if (reader.overrun)
            goto fail;
         if (s->num_resumes > 0) {
            s->resume_nirs = ralloc_array(pipeline->stages_mem_ctx, nir_shader *, s->num_resumes);
            for (uint32_t r = 0; r < s->num_resumes; r++) {
               s->resume_nirs[r] = nir_deserialize(pipeline->stages_mem_ctx, nir_opts, &reader);
               if (!s->resume_nirs[r] || reader.overrun)
                  goto fail;
            }
         }
         s->embedded_sampler_count = blob_read_uint32(&reader);
         if (reader.overrun)
            goto fail;
         if (s->embedded_sampler_count > 0) {
            s->embedded_samplers = ralloc_array(
               pipeline->stages_mem_ctx, struct vk_sampler_state, s->embedded_sampler_count);
            blob_copy_bytes(&reader, s->embedded_samplers,
                            s->embedded_sampler_count * sizeof(struct vk_sampler_state));
         }
      }
      if (reader.overrun)
         goto fail;
   }

   if (group_cnt > 0) {
      blob_copy_bytes(&reader, groups, group_cnt * sizeof(struct tu_rt_group_info));
      if (reader.overrun)
         goto fail;
   }

   if (!is_lib) {
      uint32_t key_size = blob_read_uint32(&reader);
      if (reader.overrun || key_size > BLAKE3_KEY_LEN + 1u)
         goto fail;
      uint8_t key_data[BLAKE3_KEY_LEN + 1] = {};
      if (key_size > 0)
         blob_copy_bytes(&reader, key_data, key_size);
      if (reader.overrun)
         goto fail;

      struct vk_pipeline_cache *deser_cache = cache ? cache : dev->mem_cache;
      struct vk_pipeline_cache_object *obj =
         tu_shader_ops.deserialize(deser_cache, key_data, key_size, &reader);
      if (!obj || reader.overrun) {
         if (obj)
            vk_pipeline_cache_object_unref(&dev->vk, obj);
         goto fail;
      }
      shader = container_of(obj, struct tu_shader, base);
   }

   free(pipeline->stages);
   free(pipeline->groups);
   pipeline->stages = stages;
   pipeline->groups = groups;
   pipeline->stage_count = stage_cnt;
   pipeline->group_count = group_cnt;
   pipeline->uses_heaps = uses_heaps != 0;
   pipeline->max_recursion_depth = max_rec;
   pipeline->default_stack_size = def_stack;
   if (shader) {
      pipeline->shader = shader;
      pipeline->base.shaders[MESA_SHADER_COMPUTE] = shader;
      pipeline->base.active_desc_sets = shader->active_desc_sets;
      pipeline->base.active_stages = VK_SHADER_STAGE_COMPUTE_BIT;
   }
   return true;

fail:
   free(stages);
   free(groups);
   return false;
}

struct tu_rt_lib_cache_obj {
   struct vk_pipeline_cache_object base;
   void *blob_data;
   size_t blob_size;
};

static bool
tu_rt_lib_cache_serialize(struct vk_pipeline_cache_object *object,
                          struct blob *blob)
{
   struct tu_rt_lib_cache_obj *obj =
      container_of(object, struct tu_rt_lib_cache_obj, base);
   blob_write_uint64(blob, obj->blob_size);
   if (obj->blob_size > 0)
      blob_write_bytes(blob, obj->blob_data, obj->blob_size);
   return !blob->out_of_memory;
}

static void
tu_rt_lib_cache_destroy(struct vk_device *device,
                        struct vk_pipeline_cache_object *object)
{
   struct tu_rt_lib_cache_obj *obj =
      container_of(object, struct tu_rt_lib_cache_obj, base);
   free(obj->blob_data);
   vk_pipeline_cache_object_finish(&obj->base);
   vk_free(&device->alloc, obj);
}

static struct vk_pipeline_cache_object *
tu_rt_lib_cache_deserialize(struct vk_pipeline_cache *cache,
                            const void *key_data,
                            size_t key_size,
                            struct blob_reader *blob);

static const struct vk_pipeline_cache_object_ops tu_rt_lib_cache_ops = {
   .serialize = tu_rt_lib_cache_serialize,
   .deserialize = tu_rt_lib_cache_deserialize,
   .destroy = tu_rt_lib_cache_destroy,
};

static struct tu_rt_lib_cache_obj *
tu_rt_lib_cache_init(struct tu_device *dev, const void *key_data, size_t key_size,
                     void *blob_data, size_t blob_size)
{
   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct tu_rt_lib_cache_obj, obj, 1);
   VK_MULTIALLOC_DECL_SIZE(&ma, char, obj_key, key_size);
   if (!vk_multialloc_zalloc(&ma, &dev->vk.alloc, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE))
      return NULL;
   memcpy(obj_key, key_data, key_size);
   vk_pipeline_cache_object_init(&dev->vk, &obj->base,
                                 &tu_rt_lib_cache_ops, obj_key, key_size);
   obj->blob_data = blob_data;
   obj->blob_size = blob_size;
   return obj;
}

static struct vk_pipeline_cache_object *
tu_rt_lib_cache_deserialize(struct vk_pipeline_cache *cache,
                            const void *key_data,
                            size_t key_size,
                            struct blob_reader *blob)
{
   struct tu_device *dev = container_of(cache->base.device, struct tu_device, vk);
   uint64_t sz = blob_read_uint64(blob);
   if (blob->overrun)
      return NULL;
   void *data = sz > 0 ? malloc(sz) : NULL;
   if (sz > 0) {
      if (!data)
         return NULL;
      blob_copy_bytes(blob, data, sz);
      if (blob->overrun) {
         free(data);
         return NULL;
      }
   }
   struct tu_rt_lib_cache_obj *obj = tu_rt_lib_cache_init(dev, key_data, key_size, data, sz);
   if (!obj) {
      free(data);
      return NULL;
   }
   return &obj->base;
}

static void
tu_compute_rt_pipeline_key(struct tu_device *dev,
                           const VkRayTracingPipelineCreateInfoKHR *pCreateInfo,
                           const struct tu_pipeline_layout *layout,
                           VkPipelineCreateFlags2KHR flags,
                           const struct tu_rt_stage_info *stages,
                           uint32_t stage_count,
                           const struct tu_rt_group_info *groups,
                           uint32_t group_count,
                           bool uses_heaps,
                           uint8_t tag,
                           uint8_t out_key[BLAKE3_KEY_LEN + 1])
{
   blake3_hasher pctx;
   _mesa_blake3_init(&pctx);
   _mesa_blake3_update(&pctx, dev->physical_device->cache_uuid, VK_UUID_SIZE);
   if (layout)
      _mesa_blake3_update(&pctx, layout->blake3, sizeof(layout->blake3));

   VkPipelineCreateFlags2KHR cache_flags =
      flags & ~(VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR |
                VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR |
                VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR |
                VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR |
                VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR);
   _mesa_blake3_update(&pctx, &cache_flags, sizeof(cache_flags));
   uint32_t max_rec = pCreateInfo->maxPipelineRayRecursionDepth;
   _mesa_blake3_update(&pctx, &max_rec, sizeof(max_rec));
   uint8_t heaps_u8 = uses_heaps ? 1u : 0u;
   _mesa_blake3_update(&pctx, &heaps_u8, sizeof(heaps_u8));
   _mesa_blake3_update(&pctx, &stage_count, sizeof(stage_count));
   for (uint32_t i = 0; i < stage_count; i++) {
      uint32_t st = static_cast<uint32_t>(stages[i].stage);
      _mesa_blake3_update(&pctx, &st, sizeof(st));
      _mesa_blake3_update(&pctx, stages[i].sha1_blake3, BLAKE3_KEY_LEN);
   }
   _mesa_blake3_update(&pctx, &group_count, sizeof(group_count));
   for (uint32_t g = 0; g < group_count; g++) {
      _mesa_blake3_update(&pctx, &groups[g].type, sizeof(groups[g].type));
      _mesa_blake3_update(&pctx, &groups[g].handle, sizeof(struct tu_rt_group_handle));
      _mesa_blake3_update(&pctx, &groups[g].general_shader, sizeof(uint32_t));
      _mesa_blake3_update(&pctx, &groups[g].closest_hit_shader, sizeof(uint32_t));
      _mesa_blake3_update(&pctx, &groups[g].any_hit_shader, sizeof(uint32_t));
      _mesa_blake3_update(&pctx, &groups[g].intersection_shader, sizeof(uint32_t));
   }
   enum ir3_shader_debug ir3_debug_key = ir3_shader_debug_hash_key();
   _mesa_blake3_update(&pctx, &ir3_debug_key, sizeof(ir3_debug_key));
   _mesa_blake3_final(&pctx, out_key);
   out_key[BLAKE3_KEY_LEN] = tag;
}

static void
tu_populate_rt_meta_from_create_info(const VkRayTracingPipelineCreateInfoKHR *pCreateInfo,
                                     VkPipelineCreateFlags2KHR flags,
                                     struct tu_rt_stage_info *stages,
                                     struct tu_rt_group_info *groups,
                                     bool *out_uses_heaps)
{
   bool uses_heaps = (flags & VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT) != 0;

   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      stages[i].stage = vk_to_mesa_shader_stage(pCreateInfo->pStages[i].stage);
      stages[i].id = tu_hash_rt_stage(flags, &pCreateInfo->pStages[i],
                                      stages[i].sha1_blake3);
   }

   for (uint32_t i = 0; i < pCreateInfo->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *src = &pCreateInfo->pGroups[i];
      struct tu_rt_group_info *dst = &groups[i];
      memset(dst, 0, sizeof(*dst));
      dst->type = src->type;
      dst->general_shader = src->generalShader;
      dst->closest_hit_shader = src->closestHitShader;
      dst->any_hit_shader = src->anyHitShader;
      dst->intersection_shader = src->intersectionShader;
      if (src->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR) {
         if (dst->general_shader != VK_SHADER_UNUSED_KHR)
            dst->handle.recursive_id = stages[dst->general_shader].id;
      } else {
         if (dst->closest_hit_shader != VK_SHADER_UNUSED_KHR)
            dst->handle.recursive_id = stages[dst->closest_hit_shader].id;
         if (dst->any_hit_shader != VK_SHADER_UNUSED_KHR)
            dst->handle.any_hit_id = stages[dst->any_hit_shader].id;
         if (src->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR &&
             dst->intersection_shader != VK_SHADER_UNUSED_KHR)
            dst->handle.intersection_id = stages[dst->intersection_shader].id;
      }
      dst->handle.magic = TU_RT_GROUP_MAGIC;
   }

   uint32_t s_off = pCreateInfo->stageCount;
   uint32_t g_off = pCreateInfo->groupCount;
   if (pCreateInfo->pLibraryInfo) {
      for (uint32_t l = 0; l < pCreateInfo->pLibraryInfo->libraryCount; l++) {
         VK_FROM_HANDLE(tu_pipeline, lib_base, pCreateInfo->pLibraryInfo->pLibraries[l]);
         struct tu_ray_tracing_pipeline *lib = tu_pipeline_to_ray_tracing(lib_base);
         if (lib->uses_heaps)
            uses_heaps = true;
         for (uint32_t si = 0; si < lib->stage_count; si++) {
            stages[s_off + si].id = lib->stages[si].id;
            stages[s_off + si].stage = lib->stages[si].stage;
            stages[s_off + si].stack_size = lib->stages[si].stack_size;
            memcpy(stages[s_off + si].sha1_blake3, lib->stages[si].sha1_blake3, BLAKE3_KEY_LEN);
         }
         for (uint32_t gi = 0; gi < lib->group_count; gi++) {
            groups[g_off + gi] = lib->groups[gi];
            if (groups[g_off + gi].general_shader != VK_SHADER_UNUSED_KHR)
               groups[g_off + gi].general_shader += s_off;
            if (groups[g_off + gi].closest_hit_shader != VK_SHADER_UNUSED_KHR)
               groups[g_off + gi].closest_hit_shader += s_off;
            if (groups[g_off + gi].any_hit_shader != VK_SHADER_UNUSED_KHR)
               groups[g_off + gi].any_hit_shader += s_off;
            if (groups[g_off + gi].intersection_shader != VK_SHADER_UNUSED_KHR)
               groups[g_off + gi].intersection_shader += s_off;
         }
         s_off += lib->stage_count;
         g_off += lib->group_count;
      }
   }

   *out_uses_heaps = uses_heaps;
}

void
tu_hash_rt_pipeline_key(struct tu_device *dev,
                        const VkRayTracingPipelineCreateInfoKHR *rt_info,
                        uint8_t out_key[BLAKE3_KEY_LEN])
{
   VkPipelineCreateFlags2KHR flags = vk_rt_pipeline_create_flags(rt_info);
   bool is_library = (flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;

   uint32_t total_stages = rt_info->stageCount;
   uint32_t total_groups = rt_info->groupCount;
   if (rt_info->pLibraryInfo) {
      for (uint32_t l = 0; l < rt_info->pLibraryInfo->libraryCount; l++) {
         VK_FROM_HANDLE(tu_pipeline, lib_base, rt_info->pLibraryInfo->pLibraries[l]);
         struct tu_ray_tracing_pipeline *lib = tu_pipeline_to_ray_tracing(lib_base);
         total_stages += lib->stage_count;
         total_groups += lib->group_count;
      }
   }

   struct tu_rt_stage_info *stages = static_cast<struct tu_rt_stage_info *>(
      calloc(MAX2(total_stages, 1u), sizeof(stages[0])));
   struct tu_rt_group_info *groups = static_cast<struct tu_rt_group_info *>(
      calloc(MAX2(total_groups, 1u), sizeof(groups[0])));
   if (!stages || !groups) {
      free(stages);
      free(groups);
      memset(out_key, 0, BLAKE3_KEY_LEN);
      return;
   }

   bool uses_heaps = false;
   tu_populate_rt_meta_from_create_info(rt_info, flags, stages, groups, &uses_heaps);

   const struct tu_pipeline_layout *layout = NULL;
   struct tu_pipeline_layout heap_layout = {};
   if (!uses_heaps && rt_info->layout != VK_NULL_HANDLE) {
      layout = tu_pipeline_layout_from_handle(rt_info->layout);
   } else {
      heap_layout.push_constant_size = MAX_PUSH_CONSTANTS_SIZE;
      tu_pipeline_layout_init(&heap_layout);
      layout = &heap_layout;
   }

   uint8_t full_key[BLAKE3_KEY_LEN + 1];
   tu_compute_rt_pipeline_key(dev, rt_info, layout, flags, stages, total_stages,
                              groups, total_groups, uses_heaps,
                              is_library ? 0xFEu : static_cast<uint8_t>(MESA_SHADER_COMPUTE),
                              full_key);
   memcpy(out_key, full_key, BLAKE3_KEY_LEN);

   free(stages);
   free(groups);
}

static uint32_t
tu_compute_default_rt_stack_size(const struct tu_ray_tracing_pipeline *pipeline,
                                 uint32_t max_rec_depth)
{
   uint32_t rg_max = 0, chit_miss_max = 0, call_max = 0, ahit_max = 0, isec_max = 0;
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      const struct tu_rt_stage_info *s = &pipeline->stages[i];
      uint32_t fsz = tu_rt_stage_is_recursive(s->stage)
                        ? TU_RT_FRAME_HEADER_SIZE + s->stack_size
                        : s->stack_size;
      switch (s->stage) {
      case MESA_SHADER_RAYGEN:
         rg_max = MAX2(rg_max, fsz);
         break;
      case MESA_SHADER_CLOSEST_HIT:
      case MESA_SHADER_MISS:
         chit_miss_max = MAX2(chit_miss_max, fsz);
         break;
      case MESA_SHADER_CALLABLE:
         call_max = MAX2(call_max, fsz);
         break;
      case MESA_SHADER_ANY_HIT:
         ahit_max = MAX2(ahit_max, fsz);
         break;
      case MESA_SHADER_INTERSECTION:
         isec_max = MAX2(isec_max, fsz);
         break;
      default:
         break;
      }
   }

   uint32_t rec_stack = MAX2(max_rec_depth, 1u) * MAX2(chit_miss_max, 64u);
   uint32_t total = MAX2(rg_max, 64u) + rec_stack + ahit_max + isec_max + 2u * call_max + 128u;
   return ALIGN_POT(total, 16u);
}

static VkResult
tu_create_rt_pipeline(struct tu_device *dev,
                      VkPipelineCache _cache,
                      const VkRayTracingPipelineCreateInfoKHR *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkPipeline *pPipeline)
{
   VkPipelineCreateFlags2KHR flags = vk_rt_pipeline_create_flags(pCreateInfo);
   bool is_library = (flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;
   bool executable_info =
      (flags & VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0;
   struct vk_pipeline_cache *cache =
      _cache ? vk_pipeline_cache_from_handle(_cache) : dev->mem_cache;

   struct tu_ray_tracing_pipeline *pipeline =
      static_cast<struct tu_ray_tracing_pipeline *>(vk_object_zalloc(
         &dev->vk, pAllocator, sizeof(*pipeline), VK_OBJECT_TYPE_PIPELINE));
   if (!pipeline)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pipeline->base.type = TU_PIPELINE_RAY_TRACING;
   pipeline->base.executables_mem_ctx = ralloc_context(NULL);
   util_dynarray_init(&pipeline->base.executables, pipeline->base.executables_mem_ctx);
   pipeline->is_library = is_library;
   pipeline->max_recursion_depth = pCreateInfo->maxPipelineRayRecursionDepth;
   pipeline->stages_mem_ctx = ralloc_context(NULL);

   auto fail_cleanup = [&](VkResult err) -> VkResult {
      if (pipeline->base.shaders[MESA_SHADER_COMPUTE])
         vk_pipeline_cache_object_unref(&dev->vk, &pipeline->base.shaders[MESA_SHADER_COMPUTE]->base);
      tu_cs_finish(&pipeline->base.cs);
      mtx_lock(&dev->pipeline_mutex);
      tu_suballoc_bo_free(&dev->pipeline_suballoc, &pipeline->base.bo);
      mtx_unlock(&dev->pipeline_mutex);
      ralloc_free(pipeline->base.executables_mem_ctx);
      tu_ray_tracing_pipeline_destroy(dev, pipeline);
      vk_object_free(&dev->vk, pAllocator, pipeline);
      return err;
   };

   VkResult result = VK_SUCCESS;

   /* 1. Try creating from VkPipelineBinaryInfoKHR (shader modules may already be destroyed). */
   const VkPipelineBinaryInfoKHR *bin_info =
      vk_find_struct_const(pCreateInfo->pNext, PIPELINE_BINARY_INFO_KHR);
   if (!executable_info && bin_info && bin_info->binaryCount > 0) {
      size_t bin_size = 0;
      const void *bin_data =
         tu_pipeline_binary_get_data(bin_info->pPipelineBinaries[0], &bin_size);
      if (tu_rt_pipeline_deserialize_binary(dev, cache, bin_data, bin_size,
                                            is_library, pipeline)) {
         if (!is_library) {
            VK_FROM_HANDLE(tu_pipeline_layout, layout, pCreateInfo->layout);
            struct tu_pipeline_layout heap_layout = {};
            if (pipeline->uses_heaps || !layout) {
               heap_layout.push_constant_size = MAX_PUSH_CONSTANTS_SIZE;
               tu_pipeline_layout_init(&heap_layout);
               layout = &heap_layout;
            }
            result = tu_pipeline_allocate_cs(dev, &pipeline->base, layout, NULL,
                                             pipeline->shader->variant);
            if (result != VK_SUCCESS)
               return fail_cleanup(result);
            tu6_emit_load_state(dev, &pipeline->base, layout);
            tu_cs_trim_suballoc(&pipeline->base.cs, &dev->pipeline_suballoc,
                                &dev->pipeline_mutex, &pipeline->base.bo);
            tu_append_executable(&pipeline->base, pipeline->shader->variant, NULL);
         }
         *pPipeline = tu_pipeline_to_handle(&pipeline->base);
         return VK_SUCCESS;
      }
   }

   uint32_t total_stages = pCreateInfo->stageCount;
   uint32_t total_groups = pCreateInfo->groupCount;
   if (pCreateInfo->pLibraryInfo) {
      for (uint32_t l = 0; l < pCreateInfo->pLibraryInfo->libraryCount; l++) {
         VK_FROM_HANDLE(tu_pipeline, lib_base, pCreateInfo->pLibraryInfo->pLibraries[l]);
         struct tu_ray_tracing_pipeline *lib = tu_pipeline_to_ray_tracing(lib_base);
         total_stages += lib->stage_count;
         total_groups += lib->group_count;
      }
   }

   pipeline->stages = static_cast<struct tu_rt_stage_info *>(
      calloc(MAX2(total_stages, 1u), sizeof(pipeline->stages[0])));
   pipeline->groups = static_cast<struct tu_rt_group_info *>(
      calloc(MAX2(total_groups, 1u), sizeof(pipeline->groups[0])));
   if (!pipeline->stages || !pipeline->groups)
      return fail_cleanup(vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY));

   /* 2. Hash stages & populate group handles first without touching SPIR-V modules. */
   bool uses_heaps = false;
   tu_populate_rt_meta_from_create_info(pCreateInfo, flags,
                                        pipeline->stages, pipeline->groups,
                                        &uses_heaps);
   pipeline->stage_count = total_stages;
   pipeline->group_count = total_groups;
   pipeline->uses_heaps = uses_heaps;

   bool all_have_spirv = true;
   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      if (pCreateInfo->pStages[i].module == VK_NULL_HANDLE &&
          !vk_find_struct_const(pCreateInfo->pStages[i].pNext, SHADER_MODULE_CREATE_INFO)) {
         all_have_spirv = false;
         break;
      }
   }

   VK_FROM_HANDLE(tu_pipeline_layout, layout, pCreateInfo->layout);
   struct tu_pipeline_layout heap_layout = {};
   if (uses_heaps || !layout) {
      heap_layout.push_constant_size = MAX_PUSH_CONSTANTS_SIZE;
      tu_pipeline_layout_init(&heap_layout);
      layout = &heap_layout;
   }

   uint8_t pipe_key[BLAKE3_KEY_LEN + 1];
   tu_compute_rt_pipeline_key(dev, pCreateInfo, layout, flags,
                              pipeline->stages, total_stages,
                              pipeline->groups, total_groups, uses_heaps,
                              is_library ? 0xFEu : 0xFDu,
                              pipe_key);
   memcpy(pipeline->base.pipeline_identifier, pipe_key, VK_UUID_SIZE);

   /* 3. Pipeline cache lookup before compiling SPIR-V -> NIR -> IR3. */
   if (!executable_info && !tu_cache_skip(cache)) {
      struct vk_pipeline_cache_object *cached_obj =
         vk_pipeline_cache_lookup_object(cache, pipe_key, sizeof(pipe_key),
                                         &tu_rt_lib_cache_ops, NULL);
      if (cached_obj) {
         struct tu_rt_lib_cache_obj *lib_obj =
            container_of(cached_obj, struct tu_rt_lib_cache_obj, base);
         bool ok = tu_rt_pipeline_deserialize_binary(
            dev, cache, lib_obj->blob_data, lib_obj->blob_size, is_library, pipeline);
         vk_pipeline_cache_object_unref(&dev->vk, cached_obj);
         if (ok) {
            if (!is_library) {
               if (pipeline->uses_heaps && layout != &heap_layout) {
                  heap_layout.push_constant_size = MAX_PUSH_CONSTANTS_SIZE;
                  tu_pipeline_layout_init(&heap_layout);
                  layout = &heap_layout;
               }
               result = tu_pipeline_allocate_cs(dev, &pipeline->base, layout, NULL,
                                                pipeline->shader->variant);
               if (result != VK_SUCCESS)
                  return fail_cleanup(result);
               tu6_emit_load_state(dev, &pipeline->base, layout);
               tu_cs_trim_suballoc(&pipeline->base.cs, &dev->pipeline_suballoc,
                                   &dev->pipeline_mutex, &pipeline->base.bo);
               tu_append_executable(&pipeline->base, pipeline->shader->variant, NULL);
               ralloc_free(pipeline->stages_mem_ctx);
               pipeline->stages_mem_ctx = NULL;
            }
            *pPipeline = tu_pipeline_to_handle(&pipeline->base);
            return VK_SUCCESS;
         }
      }
   }

   /* 4. Cache miss: honor FAIL_ON_PIPELINE_COMPILE_REQUIRED or missing SPIR-V (module ID). */
   if ((flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) ||
       !all_have_spirv)
      return fail_cleanup(VK_PIPELINE_COMPILE_REQUIRED);

   /* 5. Compile local SPIR-V stages & link any libraries. */
   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      result = tu_preprocess_rt_stage(
         dev, pipeline->stages_mem_ctx, flags, &pCreateInfo->pStages[i],
         &pipeline->stages[i], &uses_heaps);
      if (result != VK_SUCCESS)
         return fail_cleanup(result);
   }

   for (uint32_t i = 0; i < pCreateInfo->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *src = &pCreateInfo->pGroups[i];
      struct tu_rt_group_info *dst = &pipeline->groups[i];
      memset(dst, 0, sizeof(*dst));
      dst->type = src->type;

      dst->general_shader = src->generalShader;
      dst->closest_hit_shader = src->closestHitShader;
      dst->any_hit_shader = src->anyHitShader;
      dst->intersection_shader = src->intersectionShader;

      if (src->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR) {
         if (dst->general_shader != VK_SHADER_UNUSED_KHR) {
            dst->handle.recursive_id = pipeline->stages[dst->general_shader].id;
            dst->recursive_stack_size =
               TU_RT_FRAME_HEADER_SIZE + pipeline->stages[dst->general_shader].stack_size;
         }
      } else {
         if (dst->closest_hit_shader != VK_SHADER_UNUSED_KHR) {
            dst->handle.recursive_id = pipeline->stages[dst->closest_hit_shader].id;
            dst->recursive_stack_size =
               TU_RT_FRAME_HEADER_SIZE + pipeline->stages[dst->closest_hit_shader].stack_size;
         }
         if (dst->any_hit_shader != VK_SHADER_UNUSED_KHR) {
            dst->handle.any_hit_id = pipeline->stages[dst->any_hit_shader].id;
            dst->ahit_stack_size = pipeline->stages[dst->any_hit_shader].stack_size;
         }
         if (src->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR &&
             dst->intersection_shader != VK_SHADER_UNUSED_KHR) {
            dst->handle.intersection_id = pipeline->stages[dst->intersection_shader].id;
            dst->isec_stack_size = pipeline->stages[dst->intersection_shader].stack_size;
         }
      }
      dst->handle.magic = TU_RT_GROUP_MAGIC;
   }

   uint32_t s_off = pCreateInfo->stageCount;
   uint32_t g_off = pCreateInfo->groupCount;
   if (pCreateInfo->pLibraryInfo) {
      for (uint32_t l = 0; l < pCreateInfo->pLibraryInfo->libraryCount; l++) {
         VK_FROM_HANDLE(tu_pipeline, lib_base, pCreateInfo->pLibraryInfo->pLibraries[l]);
         struct tu_ray_tracing_pipeline *lib = tu_pipeline_to_ray_tracing(lib_base);
         if (lib->uses_heaps)
            uses_heaps = true;
         for (uint32_t si = 0; si < lib->stage_count; si++) {
            struct tu_rt_stage_info *dst = &pipeline->stages[s_off + si];
            const struct tu_rt_stage_info *src = &lib->stages[si];
            *dst = *src;
            dst->nir = nir_shader_clone(pipeline->stages_mem_ctx, src->nir);
            if (src->embedded_sampler_count && src->embedded_samplers) {
               dst->embedded_samplers = ralloc_array(
                  pipeline->stages_mem_ctx, struct vk_sampler_state,
                  src->embedded_sampler_count);
               memcpy(dst->embedded_samplers, src->embedded_samplers,
                      src->embedded_sampler_count * sizeof(struct vk_sampler_state));
            }
            if (src->num_resumes) {
               dst->resume_nirs = ralloc_array(pipeline->stages_mem_ctx, nir_shader *, src->num_resumes);
               for (uint32_t r = 0; r < src->num_resumes; r++)
                  dst->resume_nirs[r] = nir_shader_clone(pipeline->stages_mem_ctx, src->resume_nirs[r]);
            }
         }
         for (uint32_t gi = 0; gi < lib->group_count; gi++) {
            struct tu_rt_group_info *dg = &pipeline->groups[g_off + gi];
            *dg = lib->groups[gi];
            if (dg->general_shader != VK_SHADER_UNUSED_KHR)
               dg->general_shader += s_off;
            if (dg->closest_hit_shader != VK_SHADER_UNUSED_KHR)
               dg->closest_hit_shader += s_off;
            if (dg->any_hit_shader != VK_SHADER_UNUSED_KHR)
               dg->any_hit_shader += s_off;
            if (dg->intersection_shader != VK_SHADER_UNUSED_KHR)
               dg->intersection_shader += s_off;
         }
         s_off += lib->stage_count;
         g_off += lib->group_count;
      }
   }

   pipeline->stage_count = total_stages;
   pipeline->group_count = total_groups;
   pipeline->uses_heaps = uses_heaps;
   pipeline->default_stack_size =
      tu_compute_default_rt_stack_size(pipeline, pipeline->max_recursion_depth);

   if (!is_library) {
      if (uses_heaps && layout != &heap_layout) {
         heap_layout.push_constant_size = MAX_PUSH_CONSTANTS_SIZE;
         tu_pipeline_layout_init(&heap_layout);
         layout = &heap_layout;
      }
      result = tu_compile_monolithic_rt_shader(dev, cache, pipeline, layout,
                                               flags, uses_heaps, pipe_key);
      if (result != VK_SUCCESS)
         return fail_cleanup(result);
      /* Non-library pipelines cannot be linked via pLibraryInfo; release stage NIRs now. */
      if (pipeline->stages_mem_ctx) {
         ralloc_free(pipeline->stages_mem_ctx);
         pipeline->stages_mem_ctx = NULL;
         for (uint32_t i = 0; i < pipeline->stage_count; i++) {
            pipeline->stages[i].nir = NULL;
            pipeline->stages[i].resume_nirs = NULL;
            pipeline->stages[i].num_resumes = 0;
         }
      }
   }

   if (!tu_cache_skip(cache)) {
      struct blob blob;
      blob_init(&blob);
      if (tu_rt_pipeline_serialize_binary(pipeline, &blob) && !blob.out_of_memory) {
         void *bdata = NULL;
         size_t bsize = 0;
         blob_finish_get_buffer(&blob, &bdata, &bsize);
         struct tu_rt_lib_cache_obj *lib_obj =
            tu_rt_lib_cache_init(dev, pipe_key, sizeof(pipe_key), bdata, bsize);
         if (lib_obj) {
            struct vk_pipeline_cache_object *inserted =
               vk_pipeline_cache_add_object(cache, &lib_obj->base);
            vk_pipeline_cache_object_unref(&dev->vk, inserted);
         } else {
            free(bdata);
         }
      } else {
         blob_finish(&blob);
      }
   }

   *pPipeline = tu_pipeline_to_handle(&pipeline->base);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_CreateRayTracingPipelinesKHR(VkDevice _device,
                                VkDeferredOperationKHR deferredOperation,
                                VkPipelineCache pipelineCache,
                                uint32_t createInfoCount,
                                const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
                                const VkAllocationCallbacks *pAllocator,
                                VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(tu_device, dev, _device);
   VkResult final_result = VK_SUCCESS;
   uint32_t i = 0;

   for (; i < createInfoCount; i++) {
      VkPipelineCreateFlags2KHR flags = vk_rt_pipeline_create_flags(&pCreateInfos[i]);
      VkResult res = tu_create_rt_pipeline(dev, pipelineCache, &pCreateInfos[i],
                                           pAllocator, &pPipelines[i]);
      if (res != VK_SUCCESS) {
         final_result = res;
         pPipelines[i] = VK_NULL_HANDLE;
         if (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR)
            break;
      }
   }
   for (; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   if (final_result == VK_SUCCESS && deferredOperation != VK_NULL_HANDLE)
      return VK_OPERATION_NOT_DEFERRED_KHR;

   return final_result;
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_GetRayTracingShaderGroupHandlesKHR(VkDevice _device,
                                      VkPipeline _pipeline,
                                      uint32_t firstGroup,
                                      uint32_t groupCount,
                                      size_t dataSize,
                                      void *pData)
{
   VK_FROM_HANDLE(tu_pipeline, base, _pipeline);
   struct tu_ray_tracing_pipeline *pipeline = tu_pipeline_to_ray_tracing(base);

   if (firstGroup + groupCount > pipeline->group_count ||
       dataSize < groupCount * sizeof(struct tu_rt_group_handle))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   uint8_t *dst = static_cast<uint8_t *>(pData);
   for (uint32_t i = 0; i < groupCount; i++) {
      memcpy(dst + i * sizeof(struct tu_rt_group_handle),
             &pipeline->groups[firstGroup + i].handle,
             sizeof(struct tu_rt_group_handle));
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_GetRayTracingCaptureReplayShaderGroupHandlesKHR(VkDevice device,
                                                   VkPipeline pipeline,
                                                   uint32_t firstGroup,
                                                   uint32_t groupCount,
                                                   size_t dataSize,
                                                   void *pData)
{
   return tu_GetRayTracingShaderGroupHandlesKHR(device, pipeline, firstGroup,
                                                groupCount, dataSize, pData);
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
tu_GetRayTracingShaderGroupStackSizeKHR(VkDevice _device,
                                        VkPipeline _pipeline,
                                        uint32_t group,
                                        VkShaderGroupShaderKHR groupShader)
{
   VK_FROM_HANDLE(tu_pipeline, base, _pipeline);
   struct tu_ray_tracing_pipeline *pipeline = tu_pipeline_to_ray_tracing(base);
   if (group >= pipeline->group_count)
      return 0;

   const struct tu_rt_group_info *g = &pipeline->groups[group];
   switch (groupShader) {
   case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
      return g->general_shader != VK_SHADER_UNUSED_KHR ? g->recursive_stack_size : 0;
   case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
      return g->closest_hit_shader != VK_SHADER_UNUSED_KHR ? g->recursive_stack_size : 0;
   case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
      return g->any_hit_shader != VK_SHADER_UNUSED_KHR ? g->ahit_stack_size : 0;
   case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
      return g->intersection_shader != VK_SHADER_UNUSED_KHR ? g->isec_stack_size : 0;
   default:
      return 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer commandBuffer,
                                        uint32_t pipelineStackSize)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   cmd->state.rt_stack_size = pipelineStackSize;
}

static nir_shader *
build_rt_prep_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "tu-rt-prep");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   auto load_pc32 = [&](unsigned off) {
      return nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, off),
                                    .base = 0, .range = sizeof(struct tu_rt_prep_consts));
   };
   auto load_pc64 = [&](unsigned off) {
      return nir_pack_64_2x32_split(&b, load_pc32(off), load_pc32(off + 4));
   };

   nir_def *dst_cmd2 = load_pc64(offsetof(struct tu_rt_prep_consts, dst_cmd2));
   nir_def *dst_dispatch = load_pc64(offsetof(struct tu_rt_prep_consts, dst_dispatch));
   nir_def *src_dims = load_pc64(offsetof(struct tu_rt_prep_consts, src_dims));
   nir_def *is_indirect2 = load_pc32(offsetof(struct tu_rt_prep_consts, is_indirect2));

   nir_def *dims_addr = nir_bcsel(
      &b, nir_ine_imm(&b, is_indirect2, 0),
      nir_iadd_imm(&b, src_dims, offsetof(VkTraceRaysIndirectCommand2KHR, width)),
      src_dims);
   nir_def *dims = nir_load_global(&b, 3, 32, dims_addr, .align_mul = 4);
   nir_def *w = nir_channel(&b, dims, 0);
   nir_def *h = nir_channel(&b, dims, 1);
   nir_def *d = nir_channel(&b, dims, 2);

   nir_def *nz = nir_iand(&b, nir_ine_imm(&b, w, 0),
                          nir_iand(&b, nir_ine_imm(&b, h, 0), nir_ine_imm(&b, d, 0)));
   nir_def *gx = nir_bcsel(&b, nz, nir_ushr_imm(&b, nir_iadd_imm(&b, w, 7), 3), nir_imm_int(&b, 0));
   nir_def *gy = nir_bcsel(&b, nz, nir_ushr_imm(&b, nir_iadd_imm(&b, h, 7), 3), nir_imm_int(&b, 0));
   nir_def *gz = nir_bcsel(&b, nz, d, nir_imm_int(&b, 0));
   nir_store_global(&b, nir_vec4(&b, gx, gy, gz, nir_imm_int(&b, 1)),
                    dst_dispatch, .write_mask = 0xf, .align_mul = 16);

   nir_push_if(&b, nir_ieq_imm(&b, is_indirect2, 0));
   {
      for (unsigned off = offsetof(struct tu_rt_prep_consts, raygen_addr);
           off < offsetof(struct tu_rt_prep_consts, is_indirect2); off += 8) {
         nir_def *v = load_pc64(off);
         uint32_t dst_off = off - offsetof(struct tu_rt_prep_consts, raygen_addr);
         nir_store_global(&b, v, nir_iadd_imm(&b, dst_cmd2, dst_off),
                          .write_mask = 0x1, .align_mul = 8);
      }
      nir_store_global(&b, dims,
                       nir_iadd_imm(&b, dst_cmd2, offsetof(VkTraceRaysIndirectCommand2KHR, width)),
                       .write_mask = 0x7, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   return b.shader;
}

static VkResult
get_rt_prep_pipeline(struct tu_device *device,
                     VkPipeline *pipeline,
                     VkPipelineLayout *layout)
{
   static const char *layout_key = "tu-rt-prep-layout";
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct tu_rt_prep_consts),
   };

   VkResult result = vk_meta_get_pipeline_layout(
      &device->vk, &device->meta, NULL, &pc_range,
      layout_key, strlen(layout_key), layout);
   if (result != VK_SUCCESS)
      return result;

   static const char *pipe_key = "tu-rt-prep-cs";
   VkPipeline cached = vk_meta_lookup_pipeline(&device->meta, pipe_key, strlen(pipe_key));
   if (cached != VK_NULL_HANDLE) {
      *pipeline = cached;
      return VK_SUCCESS;
   }

   nir_shader *cs = build_rt_prep_cs();
   struct vk_shader_module mod = {};
   mod.base.type = VK_OBJECT_TYPE_SHADER_MODULE;
   mod.nir = cs;
   const VkPipelineShaderStageCreateInfo stage_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .module = vk_shader_module_to_handle(&mod),
      .pName = "main",
   };
   const VkComputePipelineCreateInfo pipe_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = stage_info,
      .layout = *layout,
   };

   result = vk_meta_create_compute_pipeline(
      &device->vk, &device->meta, &pipe_info, pipe_key, strlen(pipe_key), pipeline);
   ralloc_free(cs);
   return result;
}

template <chip CHIP>
static void
tu_trace_rays_common(struct tu_cmd_buffer *cmd,
                     const struct tu_dispatch_info *dispatch_info,
                     uint64_t cmd2_iova)
{
   struct tu_ray_tracing_pipeline *rt = cmd->state.rt_pipeline;
   if (!rt || !rt->shader)
      return;

   uint32_t stack_stride = cmd->state.rt_stack_size
                              ? ALIGN_POT(cmd->state.rt_stack_size, 16u)
                              : rt->default_stack_size;
   stack_stride = MAX2(stack_stride, 64u);

   uint32_t warps_per_sp = MAX2(cmd->device->physical_device->info->fibers_per_sp / 64u, 64u);
   uint64_t total_slots =
      (uint64_t)cmd->device->physical_device->info->num_sp_cores * warps_per_sp * 64u;
   VkResult res = tu_device_ensure_rt_scratch(cmd->device, total_slots * stack_stride);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   struct tu_saved_compute_state saved;
   tu_save_compute_state(cmd, &saved);

   cmd->state.shaders[MESA_SHADER_COMPUTE] = rt->shader;
   cmd->state.compute_load_state = rt->base.load_state;
   tu_cs_emit_state_ib(&cmd->cs, rt->shader->state);

   cmd->state.dispatching_rt = true;
   cmd->state.rt_params_iova = cmd2_iova;
   cmd->state.rt_scratch_iova = cmd->device->rt_scratch_bo->iova;
   cmd->state.rt_dispatch_stack_stride = stack_stride;
   cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS | TU_CMD_DIRTY_RT_DESC_SETS;

   tu_dispatch<CHIP>(cmd, dispatch_info);

   /* Drain active wavefronts so subsequent traceRays cannot overlap scratch slots */
   tu_cs_emit_wfi(&cmd->cs);

   cmd->state.dispatching_rt = false;
   tu_restore_compute_state(cmd, &saved);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdTraceRaysKHR(VkCommandBuffer commandBuffer,
                   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
                   uint32_t width,
                   uint32_t height,
                   uint32_t depth)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   if (!width || !height || !depth)
      return;

   struct tu_cs_memory cmd2_mem;
   VkResult res = tu_cs_alloc(&cmd->sub_cs, DIV_ROUND_UP(sizeof(VkTraceRaysIndirectCommand2KHR), 16), 4, &cmd2_mem);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   VkTraceRaysIndirectCommand2KHR cmd2 = {
      .raygenShaderRecordAddress = pRaygenShaderBindingTable->deviceAddress,
      .raygenShaderRecordSize = pRaygenShaderBindingTable->size,
      .missShaderBindingTableAddress = pMissShaderBindingTable->deviceAddress,
      .missShaderBindingTableSize = pMissShaderBindingTable->size,
      .missShaderBindingTableStride = pMissShaderBindingTable->stride,
      .hitShaderBindingTableAddress = pHitShaderBindingTable->deviceAddress,
      .hitShaderBindingTableSize = pHitShaderBindingTable->size,
      .hitShaderBindingTableStride = pHitShaderBindingTable->stride,
      .callableShaderBindingTableAddress = pCallableShaderBindingTable->deviceAddress,
      .callableShaderBindingTableSize = pCallableShaderBindingTable->size,
      .callableShaderBindingTableStride = pCallableShaderBindingTable->stride,
      .width = width,
      .height = height,
      .depth = depth,
   };
   memcpy(cmd2_mem.map, &cmd2, sizeof(cmd2));

   struct tu_dispatch_info info = {};
   info.blocks[0] = DIV_ROUND_UP(width, 8u);
   info.blocks[1] = DIV_ROUND_UP(height, 8u);
   info.blocks[2] = depth;

   tu_trace_rays_common<CHIP>(cmd, &info, cmd2_mem.iova);
}
TU_GENX(tu_CmdTraceRaysKHR);

template <chip CHIP>
static void
tu_trace_rays_indirect_impl(VkCommandBuffer commandBuffer,
                            const VkStridedDeviceAddressRegionKHR *pRaygen,
                            const VkStridedDeviceAddressRegionKHR *pMiss,
                            const VkStridedDeviceAddressRegionKHR *pHit,
                            const VkStridedDeviceAddressRegionKHR *pCallable,
                            VkDeviceAddress indirectDeviceAddress,
                            bool is_indirect2)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   VkPipeline prep_pipe = VK_NULL_HANDLE;
   VkPipelineLayout prep_layout = VK_NULL_HANDLE;
   VkResult res = get_rt_prep_pipeline(cmd->device, &prep_pipe, &prep_layout);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   struct tu_cs_memory dispatch_mem;
   tu_cs_set_writeable(&cmd->sub_cs, true);
   res = tu_cs_alloc(&cmd->sub_cs, 1, 4, &dispatch_mem);
   if (res != VK_SUCCESS) {
      tu_cs_set_writeable(&cmd->sub_cs, false);
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   uint64_t cmd2_iova = indirectDeviceAddress;
   struct tu_cs_memory cmd2_mem = {};
   if (!is_indirect2) {
      res = tu_cs_alloc(&cmd->sub_cs, DIV_ROUND_UP(sizeof(VkTraceRaysIndirectCommand2KHR), 16), 4, &cmd2_mem);
      if (res != VK_SUCCESS) {
         tu_cs_set_writeable(&cmd->sub_cs, false);
         vk_command_buffer_set_error(&cmd->vk, res);
         return;
      }
      cmd2_iova = cmd2_mem.iova;
   }
   tu_cs_set_writeable(&cmd->sub_cs, false);

   struct tu_saved_compute_state saved;
   tu_save_compute_state(cmd, &saved);

   tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, prep_pipe);

   struct tu_rt_prep_consts pc = {
      .dst_cmd2 = cmd2_iova,
      .dst_dispatch = dispatch_mem.iova,
      .src_dims = indirectDeviceAddress,
      .is_indirect2 = is_indirect2 ? 1u : 0u,
   };
   if (!is_indirect2) {
      pc.raygen_addr = pRaygen->deviceAddress;
      pc.raygen_size = pRaygen->size;
      pc.miss_addr = pMiss->deviceAddress;
      pc.miss_size = pMiss->size;
      pc.miss_stride = pMiss->stride;
      pc.hit_addr = pHit->deviceAddress;
      pc.hit_size = pHit->size;
      pc.hit_stride = pHit->stride;
      pc.call_addr = pCallable->deviceAddress;
      pc.call_size = pCallable->size;
      pc.call_stride = pCallable->stride;
   }

   vk_common_CmdPushConstants(commandBuffer, prep_layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
   struct tu_dispatch_info prep_info = {};
   prep_info.blocks[0] = 1;
   prep_info.blocks[1] = 1;
   prep_info.blocks[2] = 1;
   tu_dispatch<CHIP>(cmd, &prep_info);

   const VkMemoryBarrier2 prep_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_UNIFORM_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo prep_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &prep_barrier,
   };
   tu_CmdPipelineBarrier2(commandBuffer, &prep_dep);

   tu_restore_compute_state(cmd, &saved);

   struct tu_dispatch_info info = {};
   info.indirect = dispatch_mem.iova;
   tu_trace_rays_common<CHIP>(cmd, &info, cmd2_iova);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdTraceRaysIndirectKHR(VkCommandBuffer commandBuffer,
                           const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
                           const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
                           const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
                           const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
                           VkDeviceAddress indirectDeviceAddress)
{
   tu_trace_rays_indirect_impl<CHIP>(
      commandBuffer, pRaygenShaderBindingTable, pMissShaderBindingTable,
      pHitShaderBindingTable, pCallableShaderBindingTable,
      indirectDeviceAddress, false);
}
TU_GENX(tu_CmdTraceRaysIndirectKHR);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdTraceRaysIndirect2KHR(VkCommandBuffer commandBuffer,
                            VkDeviceAddress indirectDeviceAddress)
{
   tu_trace_rays_indirect_impl<CHIP>(
      commandBuffer, NULL, NULL, NULL, NULL, indirectDeviceAddress, true);
}
TU_GENX(tu_CmdTraceRaysIndirect2KHR);
