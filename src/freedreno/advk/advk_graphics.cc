/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK A7xx/A8xx Graphics Pipeline, Dynamic Rendering (Sysmem) & Draw Engine.
 * Compiles VS & FS directly via Rust IR-Next (ZERO legacy ir3 / Turnip!).
 */

#include "advk_private.h"

#include "common/freedreno_guardband.h"
#include "compiler/nir/nir.h"
#include "util/format/u_format.h"
#include "util/format/u_format_pack.h"
#include "util/format_r11g11b10f.h"
#include "util/format_rgb9e5.h"
#include "util/format_srgb.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "vk_format.h"
#include "vk_pipeline.h"
#include "vk_common_entrypoints.h"

static inline enum a3xx_msaa_samples
advk_msaa_samples(uint32_t samples)
{
   switch (samples) {
   case 2:  return MSAA_TWO;
   case 4:  return MSAA_FOUR;
   case 8:  return MSAA_EIGHT;
   default: return MSAA_ONE;
   }
}

static inline bool
advk_blend_factor_is_dual(uint32_t f)
{
   return f == VK_BLEND_FACTOR_SRC1_COLOR ||
          f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR ||
          f == VK_BLEND_FACTOR_SRC1_ALPHA ||
          f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
}

static inline bool
advk_blend_state_is_dual_src(const struct vk_dynamic_graphics_state *dyn)
{
   if (dyn->cb.logic_op_enable || dyn->cb.attachment_count == 0)
      return false;
   for (uint32_t i = 0; i < dyn->cb.attachment_count; i++) {
      const auto &att = dyn->cb.attachments[i];
      if (!att.blend_enable)
         continue;
      if (advk_blend_factor_is_dual(att.src_color_blend_factor) ||
          advk_blend_factor_is_dual(att.dst_color_blend_factor) ||
          advk_blend_factor_is_dual(att.src_alpha_blend_factor) ||
          advk_blend_factor_is_dual(att.dst_alpha_blend_factor))
         return true;
   }
   return false;
}

/* =========================================================================
 * Vulkan -> A7xx/A8xx Hardware State Mappers
 * ========================================================================= */

static enum pc_di_primtype
advk_prim_type(VkPrimitiveTopology topo)
{
   switch (topo) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:     return DI_PT_POINTLIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:      return DI_PT_LINELIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:     return DI_PT_LINESTRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:  return DI_PT_TRILIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return DI_PT_TRISTRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:   return DI_PT_TRIFAN;
   default:                                   return DI_PT_TRILIST;
   }
}

static enum a6xx_polygon_mode
advk_polygon_mode(VkPolygonMode mode)
{
   switch (mode) {
   case VK_POLYGON_MODE_POINT: return POLYMODE6_POINTS;
   case VK_POLYGON_MODE_LINE:  return POLYMODE6_LINES;
   default:                    return POLYMODE6_TRIANGLES;
   }
}

static enum adreno_stencil_op
advk_stencil_op(VkStencilOp op)
{
   switch (op) {
   case VK_STENCIL_OP_KEEP:                return STENCIL_KEEP;
   case VK_STENCIL_OP_ZERO:                return STENCIL_ZERO;
   case VK_STENCIL_OP_REPLACE:             return STENCIL_REPLACE;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP: return STENCIL_INCR_CLAMP;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP: return STENCIL_DECR_CLAMP;
   case VK_STENCIL_OP_INVERT:              return STENCIL_INVERT;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP:  return STENCIL_INCR_WRAP;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP:  return STENCIL_DECR_WRAP;
   default:                                return STENCIL_KEEP;
   }
}

static enum adreno_compare_func
advk_compare_op(VkCompareOp op)
{
   switch (op) {
   case VK_COMPARE_OP_NEVER:            return FUNC_NEVER;
   case VK_COMPARE_OP_LESS:             return FUNC_LESS;
   case VK_COMPARE_OP_EQUAL:            return FUNC_EQUAL;
   case VK_COMPARE_OP_LESS_OR_EQUAL:    return FUNC_LEQUAL;
   case VK_COMPARE_OP_GREATER:          return FUNC_GREATER;
   case VK_COMPARE_OP_NOT_EQUAL:        return FUNC_NOTEQUAL;
   case VK_COMPARE_OP_GREATER_OR_EQUAL: return FUNC_GEQUAL;
   case VK_COMPARE_OP_ALWAYS:           return FUNC_ALWAYS;
   default:                             return FUNC_ALWAYS;
   }
}

static enum adreno_rb_blend_factor
advk_blend_factor(uint32_t f)
{
   switch (f) {
   case VK_BLEND_FACTOR_ZERO:                     return FACTOR_ZERO;
   case VK_BLEND_FACTOR_ONE:                      return FACTOR_ONE;
   case VK_BLEND_FACTOR_SRC_COLOR:                return FACTOR_SRC_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR:      return FACTOR_ONE_MINUS_SRC_COLOR;
   case VK_BLEND_FACTOR_DST_COLOR:                return FACTOR_DST_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:      return FACTOR_ONE_MINUS_DST_COLOR;
   case VK_BLEND_FACTOR_SRC_ALPHA:                return FACTOR_SRC_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA:      return FACTOR_ONE_MINUS_SRC_ALPHA;
   case VK_BLEND_FACTOR_DST_ALPHA:                return FACTOR_DST_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:      return FACTOR_ONE_MINUS_DST_ALPHA;
   case VK_BLEND_FACTOR_CONSTANT_COLOR:           return FACTOR_CONSTANT_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return FACTOR_ONE_MINUS_CONSTANT_COLOR;
   case VK_BLEND_FACTOR_CONSTANT_ALPHA:           return FACTOR_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA: return FACTOR_ONE_MINUS_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:       return FACTOR_SRC_ALPHA_SATURATE;
   case VK_BLEND_FACTOR_SRC1_COLOR:               return FACTOR_SRC1_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR:     return FACTOR_ONE_MINUS_SRC1_COLOR;
   case VK_BLEND_FACTOR_SRC1_ALPHA:               return FACTOR_SRC1_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA:     return FACTOR_ONE_MINUS_SRC1_ALPHA;
   default:                                       return FACTOR_ONE;
   }
}

static enum a3xx_rb_blend_opcode
advk_blend_op(VkBlendOp op)
{
   switch (op) {
   case VK_BLEND_OP_ADD:              return BLEND_DST_PLUS_SRC;
   case VK_BLEND_OP_SUBTRACT:         return BLEND_SRC_MINUS_DST;
   case VK_BLEND_OP_REVERSE_SUBTRACT: return BLEND_DST_MINUS_SRC;
   case VK_BLEND_OP_MIN:              return BLEND_MIN_DST_SRC;
   case VK_BLEND_OP_MAX:              return BLEND_MAX_DST_SRC;
   default:                           return BLEND_DST_PLUS_SRC;
   }
}

static enum a3xx_rop_code
advk_rop_code(VkLogicOp op)
{
   switch (op) {
   case VK_LOGIC_OP_CLEAR:         return ROP_CLEAR;
   case VK_LOGIC_OP_AND:           return ROP_AND;
   case VK_LOGIC_OP_AND_REVERSE:   return ROP_AND_REVERSE;
   case VK_LOGIC_OP_COPY:          return ROP_COPY;
   case VK_LOGIC_OP_AND_INVERTED:  return ROP_AND_INVERTED;
   case VK_LOGIC_OP_NO_OP:         return ROP_NOOP;
   case VK_LOGIC_OP_XOR:           return ROP_XOR;
   case VK_LOGIC_OP_OR:            return ROP_OR;
   case VK_LOGIC_OP_NOR:           return ROP_NOR;
   case VK_LOGIC_OP_EQUIVALENT:    return ROP_EQUIV;
   case VK_LOGIC_OP_INVERT:        return ROP_INVERT;
   case VK_LOGIC_OP_OR_REVERSE:    return ROP_OR_REVERSE;
   case VK_LOGIC_OP_COPY_INVERTED: return ROP_COPY_INVERTED;
   case VK_LOGIC_OP_OR_INVERTED:   return ROP_OR_INVERTED;
   case VK_LOGIC_OP_NAND:          return ROP_NAND;
   case VK_LOGIC_OP_SET:           return ROP_SET;
   default:                        return ROP_COPY;
   }
}

static bool
advk_rop_reads_dst(VkLogicOp op)
{
   switch (op) {
   case VK_LOGIC_OP_CLEAR:
   case VK_LOGIC_OP_COPY:
   case VK_LOGIC_OP_COPY_INVERTED:
   case VK_LOGIC_OP_SET:
      return false;
   default:
      return true;
   }
}

static enum a4xx_index_size
advk_index_size(VkIndexType type)
{
   switch (type) {
   case VK_INDEX_TYPE_UINT8:  return INDEX4_SIZE_8_BIT;
   case VK_INDEX_TYPE_UINT16: return INDEX4_SIZE_16_BIT;
   default:                   return INDEX4_SIZE_32_BIT;
   }
}

static uint32_t
advk_index_stride_bytes(VkIndexType type)
{
   switch (type) {
   case VK_INDEX_TYPE_UINT8:  return 1;
   case VK_INDEX_TYPE_UINT16: return 2;
   default:                   return 4;
   }
}

/* =========================================================================
 * Graphics Pipeline Creation (IR-Next VS + FS)
 * ========================================================================= */

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateGraphicsPipelines(VkDevice _device,
                             VkPipelineCache pipelineCache,
                             uint32_t createInfoCount,
                             const VkGraphicsPipelineCreateInfo *pCreateInfos,
                             const VkAllocationCallbacks *pAllocator,
                             VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VkResult final_res = VK_SUCCESS;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkGraphicsPipelineCreateInfo *ci = &pCreateInfos[i];
      VK_FROM_HANDLE(vk_pipeline_layout, layout, ci->layout);
      VkPipelineCreateFlags2KHR flags = vk_graphics_pipeline_create_flags(ci);
      bool is_library = (flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;
      const VkGraphicsPipelineLibraryCreateInfoEXT *gpl_ci =
         vk_find_struct_const(ci->pNext, GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
      const VkPipelineLibraryCreateInfoKHR *lib_info =
         vk_find_struct_const(ci->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
      const VkPipelineBinaryInfoKHR *bin_info =
         vk_find_struct_const(ci->pNext, PIPELINE_BINARY_INFO_KHR);
      bool has_binary = bin_info && bin_info->binaryCount > 0;

      const VkPipelineCreationFeedbackCreateInfo *fb =
         vk_find_struct_const(ci->pNext, PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
      int64_t t0 = fb ? os_time_get_nano() : 0;

      struct advk_pipeline *pipe = static_cast<struct advk_pipeline *>(
         vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipe),
                          VK_OBJECT_TYPE_PIPELINE));
      if (!pipe) {
         pPipelines[i] = VK_NULL_HANDLE;
         final_res = VK_ERROR_OUT_OF_HOST_MEMORY;
         continue;
      }

      pipe->bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
      pipe->captured_data = (flags & VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR) != 0;
      pipe->is_library = is_library;
      pipe->lib_flags = gpl_ci ? gpl_ci->flags : 0u;
      pipe->has_feedback_loop = vk_pipeline_flags_feedback_loops(flags) != 0;
      pipe->has_fsr_attachment =
         (flags & VK_PIPELINE_CREATE_2_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR) != 0;

      struct vk_graphics_pipeline_all_state all = {};
      struct vk_graphics_pipeline_state state = {};
      VkResult res = vk_graphics_pipeline_state_fill(
         &dev->vk, &state, ci, NULL, NULL, 0, &all, NULL,
         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, NULL);
      if (res != VK_SUCCESS) {
         vk_object_free(&dev->vk, pAllocator, pipe);
         pPipelines[i] = VK_NULL_HANDLE;
         final_res = res;
         continue;
      }

      /* Merge state, serialized NIR stage blobs, and layout from linked GPL libraries. */
      struct vk_pipeline_layout merged_layout = {};
      const struct vk_pipeline_layout *eff_layout = layout;
      const void *lib_vs_blob = NULL;
      size_t lib_vs_blob_size = 0;
      const uint8_t *lib_vs_hash = NULL;
      const void *lib_fs_blob = NULL;
      size_t lib_fs_blob_size = 0;
      const uint8_t *lib_fs_hash = NULL;
      uint32_t push_size = advk_compute_push_constant_size(layout);

      if (lib_info && lib_info->libraryCount > 0) {
         uint32_t max_sets = layout ? layout->set_count : 0u;
         if (layout)
            merged_layout = *layout;
         for (uint32_t l = 0; l < lib_info->libraryCount; l++) {
            VK_FROM_HANDLE(advk_pipeline, lib, lib_info->pLibraries[l]);
            if (!lib)
               continue;
            vk_graphics_pipeline_state_merge(&state, &lib->saved_state);
            pipe->lib_flags |= lib->lib_flags;
            pipe->has_feedback_loop |= lib->has_feedback_loop;
            pipe->has_fsr_attachment |= lib->has_fsr_attachment;
            push_size = MAX2(push_size, lib->push_constant_size);
            if (!lib_vs_blob && lib->vs_nir_blob && lib->vs_nir_blob_size > 0) {
               lib_vs_blob = lib->vs_nir_blob;
               lib_vs_blob_size = lib->vs_nir_blob_size;
               lib_vs_hash = lib->vs_nir_hash;
            }
            if (!lib_fs_blob && lib->fs_nir_blob && lib->fs_nir_blob_size > 0) {
               lib_fs_blob = lib->fs_nir_blob;
               lib_fs_blob_size = lib->fs_nir_blob_size;
               lib_fs_hash = lib->fs_nir_hash;
            }
            if (!layout && lib->saved_layout) {
               const struct vk_pipeline_layout *ll = lib->saved_layout;
               max_sets = MAX2(max_sets, ll->set_count);
               for (uint32_t s = 0; s < ll->set_count && s < ARRAY_SIZE(merged_layout.set_layouts); s++) {
                  if (!merged_layout.set_layouts[s] && ll->set_layouts[s])
                     merged_layout.set_layouts[s] = ll->set_layouts[s];
               }
               if (merged_layout.push_range_count == 0 && ll->push_range_count > 0) {
                  merged_layout.push_range_count = ll->push_range_count;
                  memcpy(merged_layout.push_ranges, ll->push_ranges, sizeof(merged_layout.push_ranges));
               }
               merged_layout.set_count = max_sets;
               eff_layout = &merged_layout;
            }
         }
      }

      if (has_binary) {
         res = advk_pipeline_import_binary(dev, pipe, bin_info);
         if (res == VK_SUCCESS && is_library) {
            res = vk_graphics_pipeline_state_copy(
               &dev->vk, &pipe->saved_state, &state, pAllocator,
               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, &pipe->saved_state_alloc);
            if (res == VK_SUCCESS) {
               if (layout)
                  pipe->saved_layout = vk_pipeline_layout_ref(layout);
               else if (lib_info && lib_info->libraryCount > 0) {
                  for (uint32_t l = 0; l < lib_info->libraryCount; l++) {
                     VK_FROM_HANDLE(advk_pipeline, lib, lib_info->pLibraries[l]);
                     if (lib && lib->saved_layout) {
                        pipe->saved_layout = vk_pipeline_layout_ref(lib->saved_layout);
                        break;
                     }
                  }
               }
               if (!pipe->vs_nir_blob && lib_vs_blob) {
                  pipe->vs_nir_blob = malloc(lib_vs_blob_size);
                  if (!pipe->vs_nir_blob) {
                     res = VK_ERROR_OUT_OF_HOST_MEMORY;
                  } else {
                     memcpy(pipe->vs_nir_blob, lib_vs_blob, lib_vs_blob_size);
                     pipe->vs_nir_blob_size = lib_vs_blob_size;
                     memcpy(pipe->vs_nir_hash, lib_vs_hash, BLAKE3_OUT_LEN);
                  }
               }
               if (res == VK_SUCCESS && !pipe->fs_nir_blob && lib_fs_blob) {
                  pipe->fs_nir_blob = malloc(lib_fs_blob_size);
                  if (!pipe->fs_nir_blob) {
                     res = VK_ERROR_OUT_OF_HOST_MEMORY;
                  } else {
                     memcpy(pipe->fs_nir_blob, lib_fs_blob, lib_fs_blob_size);
                     pipe->fs_nir_blob_size = lib_fs_blob_size;
                     memcpy(pipe->fs_nir_hash, lib_fs_hash, BLAKE3_OUT_LEN);
                  }
               }
            }
         } else if (res == VK_SUCCESS) {
            vk_dynamic_graphics_state_init(&pipe->dynamic_state);
            pipe->dynamic_state.vi = &pipe->vi_storage;
            pipe->dynamic_state.ms.sample_locations = &pipe->sl_storage;
            vk_dynamic_graphics_state_fill(&pipe->dynamic_state, &state);
            BITSET_CLEAR(pipe->dynamic_state.set, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP);
            BITSET_CLEAR(pipe->dynamic_state.set, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);
            pipe->sample_shading_enable = state.ms ? state.ms->sample_shading_enable : false;
            pipe->min_sample_shading = state.ms ? state.ms->min_sample_shading : 0.0f;
            pipe->is_multiview = state.mv && (state.mv->view_mask != 0);
            if (!pipe->vs)
               res = VK_PIPELINE_COMPILE_REQUIRED;
         }
         if (res != VK_SUCCESS) {
            advk_DestroyPipeline(_device, advk_pipeline_to_handle(pipe), pAllocator);
            pPipelines[i] = VK_NULL_HANDLE;
            if (final_res == VK_SUCCESS)
               final_res = res;
            if (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) {
               for (uint32_t j = i + 1; j < createInfoCount; j++)
                  pPipelines[j] = VK_NULL_HANDLE;
               break;
            }
            continue;
         }
         advk_compute_pipeline_uuid(pipe);
         if (fb) {
            uint64_t dur = (uint64_t)MAX2(os_time_get_nano() - t0, INT64_C(0));
            if (fb->pPipelineCreationFeedback) {
               fb->pPipelineCreationFeedback->flags =
                  VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
               fb->pPipelineCreationFeedback->duration = dur;
            }
            for (uint32_t s = 0; s < fb->pipelineStageCreationFeedbackCount; s++) {
               fb->pPipelineStageCreationFeedbacks[s].flags =
                  VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
               fb->pPipelineStageCreationFeedbacks[s].duration = dur;
            }
         }
         pPipelines[i] = advk_pipeline_to_handle(pipe);
         continue;
      }

      /* Parse any shader stages directly provided in this CreateInfo. */
      const VkPipelineShaderStageCreateInfo *vs_si = NULL;
      const VkPipelineShaderStageCreateInfo *fs_si = NULL;
      for (uint32_t s = 0; s < ci->stageCount; s++) {
         const VkPipelineShaderStageCreateInfo *si = &ci->pStages[s];
         if (si->stage == VK_SHADER_STAGE_VERTEX_BIT) {
            vs_si = si;
         } else if (si->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            fs_si = si;
         } else {
            mesa_loge("ADVK: unsupported graphics shader stage 0x%x "
                      "(real Geometry/Tessellation shaders not yet implemented; "
                      "ADVK_DEBUG=fake_gs only unblocks device enumeration)",
                      (unsigned)si->stage);
            res = VK_ERROR_FEATURE_NOT_PRESENT;
            break;
         }
      }

      pipe->push_constant_size = push_size;
      pipe->total_dynamic_slots =
         advk_compute_dynamic_slot_layout(eff_layout, pipe->dynamic_slot_base);

      if (res == VK_SUCCESS && is_library) {
         /* For GPL libraries, parse any provided stages into short-lived ralloc
          * contexts, immediately serialize to compact binary blobs, and release
          * the full ralloc NIR trees (shrinking ~200-500 MB per library to <1 MB). */
         bool parsed_big_stage = false;
         if (vs_si) {
            void *pctx = ralloc_context(NULL);
            struct nir_shader *parsed = NULL;
            if (!pctx) {
               res = VK_ERROR_OUT_OF_HOST_MEMORY;
            } else {
               res = advk_parse_stage_to_nir(dev, flags, vs_si, pctx, &parsed);
               if (res == VK_SUCCESS &&
                   !advk_serialize_nir_blob(parsed, &pipe->vs_nir_blob,
                                            &pipe->vs_nir_blob_size, pipe->vs_nir_hash)) {
                  res = VK_ERROR_OUT_OF_HOST_MEMORY;
               }
               ralloc_free(pctx);
               if (pipe->vs_nir_blob_size >= 65536u)
                  parsed_big_stage = true;
            }
         } else if (lib_vs_blob) {
            pipe->vs_nir_blob = malloc(lib_vs_blob_size);
            if (!pipe->vs_nir_blob) {
               res = VK_ERROR_OUT_OF_HOST_MEMORY;
            } else {
               memcpy(pipe->vs_nir_blob, lib_vs_blob, lib_vs_blob_size);
               pipe->vs_nir_blob_size = lib_vs_blob_size;
               memcpy(pipe->vs_nir_hash, lib_vs_hash, BLAKE3_OUT_LEN);
            }
         }

         if (res == VK_SUCCESS && fs_si) {
            void *pctx = ralloc_context(NULL);
            struct nir_shader *parsed = NULL;
            if (!pctx) {
               res = VK_ERROR_OUT_OF_HOST_MEMORY;
            } else {
               res = advk_parse_stage_to_nir(dev, flags, fs_si, pctx, &parsed);
               if (res == VK_SUCCESS &&
                   !advk_serialize_nir_blob(parsed, &pipe->fs_nir_blob,
                                            &pipe->fs_nir_blob_size, pipe->fs_nir_hash)) {
                  res = VK_ERROR_OUT_OF_HOST_MEMORY;
               }
               ralloc_free(pctx);
               if (pipe->fs_nir_blob_size >= 65536u)
                  parsed_big_stage = true;
            }
         } else if (res == VK_SUCCESS && lib_fs_blob) {
            pipe->fs_nir_blob = malloc(lib_fs_blob_size);
            if (!pipe->fs_nir_blob) {
               res = VK_ERROR_OUT_OF_HOST_MEMORY;
            } else {
               memcpy(pipe->fs_nir_blob, lib_fs_blob, lib_fs_blob_size);
               pipe->fs_nir_blob_size = lib_fs_blob_size;
               memcpy(pipe->fs_nir_hash, lib_fs_hash, BLAKE3_OUT_LEN);
            }
         }

         if (parsed_big_stage)
            advk_trim_host_memory();

         if (res == VK_SUCCESS) {
            res = vk_graphics_pipeline_state_copy(
               &dev->vk, &pipe->saved_state, &state, pAllocator,
               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, &pipe->saved_state_alloc);
            if (res == VK_SUCCESS) {
               if (layout)
                  pipe->saved_layout = vk_pipeline_layout_ref(layout);
               else if (lib_info && lib_info->libraryCount > 0) {
                  for (uint32_t l = 0; l < lib_info->libraryCount; l++) {
                     VK_FROM_HANDLE(advk_pipeline, lib, lib_info->pLibraries[l]);
                     if (lib && lib->saved_layout) {
                        pipe->saved_layout = vk_pipeline_layout_ref(lib->saved_layout);
                        break;
                     }
                  }
               }
            }
         }
         if (res != VK_SUCCESS) {
            advk_DestroyPipeline(_device, advk_pipeline_to_handle(pipe), pAllocator);
            pPipelines[i] = VK_NULL_HANDLE;
            final_res = res;
            continue;
         }
         advk_compute_pipeline_uuid(pipe);
         if (fb) {
            uint64_t dur = (uint64_t)MAX2(os_time_get_nano() - t0, INT64_C(0));
            if (fb->pPipelineCreationFeedback) {
               fb->pPipelineCreationFeedback->flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
               fb->pPipelineCreationFeedback->duration = dur;
            }
            for (uint32_t s = 0; s < fb->pipelineStageCreationFeedbackCount; s++) {
               fb->pPipelineStageCreationFeedbacks[s].flags =
                  VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
               fb->pPipelineStageCreationFeedbacks[s].duration = dur;
            }
         }
         pPipelines[i] = advk_pipeline_to_handle(pipe);
         continue;
      }

      vk_dynamic_graphics_state_init(&pipe->dynamic_state);
      pipe->dynamic_state.vi = &pipe->vi_storage;
      pipe->dynamic_state.ms.sample_locations = &pipe->sl_storage;
      vk_dynamic_graphics_state_fill(&pipe->dynamic_state, &state);
      BITSET_CLEAR(pipe->dynamic_state.set, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP);
      BITSET_CLEAR(pipe->dynamic_state.set, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);
      pipe->sample_shading_enable = state.ms ? state.ms->sample_shading_enable : false;
      pipe->min_sample_shading = state.ms ? state.ms->min_sample_shading : 0.0f;
      pipe->is_multiview = state.mv && (state.mv->view_mask != 0);

      bool app_cache_hit = false;
      if (res == VK_SUCCESS && (vs_si || lib_vs_blob)) {
         uint8_t cache_key[BLAKE3_OUT_LEN];
         bool can_cache = advk_hash_graphics_shaders_key(
            dev, flags,
            vs_si, vs_si ? NULL : lib_vs_hash,
            fs_si, fs_si ? NULL : lib_fs_hash,
            eff_layout, pipe->dynamic_slot_base, pipe->push_constant_size,
            pipe->is_multiview, cache_key);
         bool cache_hit = false;
         if (can_cache &&
             advk_shader_cache_lookup(dev, cache_key, NULL,
                                      &pipe->vs, &pipe->bs, &pipe->fs)) {
            cache_hit = true;
            if (pipelineCache != VK_NULL_HANDLE) {
               app_cache_hit = true;
               advk_vk_pipeline_cache_insert(dev, pipelineCache, cache_key, NULL,
                                             pipe->vs, pipe->bs, pipe->fs);
            }
         } else if (can_cache &&
                    advk_vk_pipeline_cache_lookup(dev, pipelineCache, cache_key, NULL,
                                                  &pipe->vs, &pipe->bs, &pipe->fs)) {
            cache_hit = true;
            app_cache_hit = true;
            advk_shader_cache_insert(dev, cache_key, NULL,
                                     pipe->vs, pipe->bs, pipe->fs);
         }

         if (cache_hit) {
            res = VK_SUCCESS;
         } else if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
            res = VK_PIPELINE_COMPILE_REQUIRED;
         } else {
            void *vs_ctx = ralloc_context(NULL);
            void *fs_ctx = (fs_si || lib_fs_blob) ? ralloc_context(NULL) : NULL;
            struct nir_shader *vs_nir = NULL;
            struct nir_shader *fs_nir = NULL;
            if (!vs_ctx || ((fs_si || lib_fs_blob) && !fs_ctx)) {
               res = VK_ERROR_OUT_OF_HOST_MEMORY;
            }
            if (res == VK_SUCCESS) {
               if (vs_si)
                  res = advk_parse_stage_to_nir(dev, flags, vs_si, vs_ctx, &vs_nir);
               else {
                  vs_nir = advk_deserialize_nir_blob(dev, vs_ctx, lib_vs_blob, lib_vs_blob_size);
                  if (!vs_nir)
                     res = VK_ERROR_OUT_OF_HOST_MEMORY;
               }
            }
            if (res == VK_SUCCESS && (fs_si || lib_fs_blob)) {
               if (fs_si)
                  res = advk_parse_stage_to_nir(dev, flags, fs_si, fs_ctx, &fs_nir);
               else {
                  fs_nir = advk_deserialize_nir_blob(dev, fs_ctx, lib_fs_blob, lib_fs_blob_size);
                  if (!fs_nir)
                     res = VK_ERROR_OUT_OF_HOST_MEMORY;
               }
            }
            if (res == VK_SUCCESS && vs_nir) {
               res = advk_compile_graphics_nirs_take(
                  dev, vs_ctx, vs_nir, fs_ctx, fs_nir, eff_layout,
                  pipe->dynamic_slot_base, pipe->push_constant_size,
                  &pipe->vs, &pipe->bs, &pipe->fs, pipe->is_multiview);
               vs_ctx = NULL;
               fs_ctx = NULL;
               if (res == VK_SUCCESS && can_cache && pipe->vs) {
                  advk_shader_cache_insert(dev, cache_key, NULL,
                                           pipe->vs, pipe->bs, pipe->fs);
                  advk_vk_pipeline_cache_insert(dev, pipelineCache, cache_key, NULL,
                                                pipe->vs, pipe->bs, pipe->fs);
               }
            } else {
               ralloc_free(vs_ctx);
               ralloc_free(fs_ctx);
            }
         }
      }

      if (res != VK_SUCCESS || !pipe->vs) {
         if (res == VK_PIPELINE_COMPILE_REQUIRED && fb && fb->pPipelineCreationFeedback) {
            fb->pPipelineCreationFeedback->flags = 0;
            fb->pPipelineCreationFeedback->duration = 0;
         }
         advk_DestroyPipeline(_device, advk_pipeline_to_handle(pipe), pAllocator);
         pPipelines[i] = VK_NULL_HANDLE;
         if (final_res == VK_SUCCESS)
            final_res = res != VK_SUCCESS ? res : VK_ERROR_UNKNOWN;
         if (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) {
            for (uint32_t j = i + 1; j < createInfoCount; j++)
               pPipelines[j] = VK_NULL_HANDLE;
            break;
         }
         continue;
      }

      advk_compute_pipeline_uuid(pipe);

      if (fb) {
         uint64_t dur = (uint64_t)MAX2(os_time_get_nano() - t0, INT64_C(0));
         VkPipelineCreationFeedbackFlags fb_flags =
            VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT |
            (app_cache_hit ? VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT : 0u);
         if (fb->pPipelineCreationFeedback) {
            fb->pPipelineCreationFeedback->flags = fb_flags;
            fb->pPipelineCreationFeedback->duration = dur;
         }
         for (uint32_t s = 0; s < fb->pipelineStageCreationFeedbackCount; s++) {
            fb->pPipelineStageCreationFeedbacks[s].flags = fb_flags;
            fb->pPipelineStageCreationFeedbacks[s].duration = dur;
         }
      }

      pPipelines[i] = advk_pipeline_to_handle(pipe);
   }

   return final_res;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPipelinePropertiesEXT(VkDevice _device,
                              const VkPipelineInfoEXT *pPipelineInfo,
                              VkBaseOutStructure *pPipelineProperties)
{
   (void)_device;
   VK_FROM_HANDLE(advk_pipeline, pipe, pPipelineInfo->pipeline);
   vk_foreach_struct(stype, ext, pPipelineProperties) {
      if (stype == VK_STRUCTURE_TYPE_PIPELINE_PROPERTIES_IDENTIFIER_EXT) {
         auto *id = static_cast<VkPipelinePropertiesIdentifierEXT *>(ext);
         memcpy(id->pipelineIdentifier, pipe->pipeline_uuid, VK_UUID_SIZE);
      }
   }
   return VK_SUCCESS;
}

static uint32_t
advk_pipeline_collect_shaders(struct advk_pipeline *pipe,
                              struct advk_shader *out[3],
                              const char *names[3])
{
   uint32_t n = 0;
   if (pipe->cs) { out[n] = pipe->cs; names[n] = "Compute Shader"; n++; }
   if (pipe->vs) { out[n] = pipe->vs; names[n] = "Vertex Shader"; n++; }
   if (pipe->fs) { out[n] = pipe->fs; names[n] = "Fragment Shader"; n++; }
   return n;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPipelineExecutablePropertiesKHR(
   VkDevice _device,
   const VkPipelineInfoKHR *pPipelineInfo,
   uint32_t *pExecutableCount,
   VkPipelineExecutablePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_pipeline, pipe, pPipelineInfo->pipeline);
   struct advk_shader *shaders[3];
   const char *names[3];
   uint32_t n = advk_pipeline_collect_shaders(pipe, shaders, names);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out,
                          pProperties, pExecutableCount);
   for (uint32_t i = 0; i < n; i++) {
      const struct ir3_shader_variant *v = shaders[i]->variant;
      vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, p) {
         p->stages = mesa_to_vk_shader_stage(shaders[i]->stage);
         snprintf(p->name, sizeof(p->name), "%s", names[i]);
         snprintf(p->description, sizeof(p->description),
                  "ADVK IR-Next compiled %s", names[i]);
         p->subgroupSize = dev->pdev->info->threadsize_base *
                           (v->info.double_threadsize ? 2u : 1u);
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPipelineExecutableStatisticsKHR(
   VkDevice _device,
   const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pStatisticCount,
   VkPipelineExecutableStatisticKHR *pStatistics)
{
   (void)_device;
   VK_FROM_HANDLE(advk_pipeline, pipe, pExecutableInfo->pipeline);
   struct advk_shader *shaders[3];
   const char *names[3];
   uint32_t n = advk_pipeline_collect_shaders(pipe, shaders, names);
   if (pExecutableInfo->executableIndex >= n)
      return VK_SUCCESS;

   const struct ir3_shader_variant *v = shaders[pExecutableInfo->executableIndex]->variant;
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR, out,
                          pStatistics, pStatisticCount);
   auto *out_p = &out;
   auto add_u64 = [out_p](const char *name, const char *desc, uint64_t val) {
      vk_outarray_append_typed(VkPipelineExecutableStatisticKHR, out_p, s) {
         snprintf(s->name, sizeof(s->name), "%s", name);
         snprintf(s->description, sizeof(s->description), "%s", desc);
         s->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
         s->value.u64 = val;
      }
   };
   add_u64("Instruction Count", "Number of 64-bit Adreno ISA instructions emitted by IR-Next",
           v->info.size / 8u);
   add_u64("Full Registers", "32-bit full register footprint",
           (uint64_t)(v->info.max_reg + 1));
   add_u64("Half Registers", "16-bit half register footprint",
           (uint64_t)(v->info.max_half_reg + 1));
   add_u64("Constant RAM (bytes)", "Allocated constant RAM size in bytes",
           (uint64_t)v->constlen * 16u);
   add_u64("Private Memory (bytes)", "Per-fiber scratch/spill memory in bytes",
           (uint64_t)v->pvtmem_size);
   add_u64("Shared Memory (bytes)", "Workgroup shared memory in bytes",
           (uint64_t)v->shared_size);
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPipelineExecutableInternalRepresentationsKHR(
   VkDevice _device,
   const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pInternalRepresentationCount,
   VkPipelineExecutableInternalRepresentationKHR *pInternalRepresentations)
{
   (void)_device;
   (void)pExecutableInfo;
   (void)pInternalRepresentations;
   *pInternalRepresentationCount = 0;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateRenderPass2(VkDevice _device,
                       const VkRenderPassCreateInfo2 *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkRenderPass *pRenderPass)
{
   int64_t t0 = os_time_get_nano();
   VkResult res = vk_common_CreateRenderPass2(_device, pCreateInfo, pAllocator, pRenderPass);
   if (res != VK_SUCCESS)
      return res;

   uint64_t dur = (uint64_t)MAX2(os_time_get_nano() - t0, INT64_C(0));
   const VkRenderPassCreationControlEXT *ctrl =
      vk_find_struct_const(pCreateInfo->pNext, RENDER_PASS_CREATION_CONTROL_EXT);
   const VkRenderPassCreationFeedbackCreateInfoEXT *rp_fb =
      vk_find_struct_const(pCreateInfo->pNext, RENDER_PASS_CREATION_FEEDBACK_CREATE_INFO_EXT);
   if (rp_fb && rp_fb->pRenderPassFeedback)
      rp_fb->pRenderPassFeedback->postMergeSubpassCount = pCreateInfo->subpassCount;

   for (uint32_t i = 0; i < pCreateInfo->subpassCount; i++) {
      const VkSubpassDescription2 *sp = &pCreateInfo->pSubpasses[i];
      const VkRenderPassCreationControlEXT *sp_ctrl =
         vk_find_struct_const(sp->pNext, RENDER_PASS_CREATION_CONTROL_EXT);
      const VkRenderPassSubpassFeedbackCreateInfoEXT *sp_fb =
         vk_find_struct_const(sp->pNext, RENDER_PASS_SUBPASS_FEEDBACK_CREATE_INFO_EXT);
      if (sp_fb && sp_fb->pSubpassFeedback) {
         if ((ctrl && ctrl->disallowMerging) || (sp_ctrl && sp_ctrl->disallowMerging))
            sp_fb->pSubpassFeedback->subpassMergeStatus =
               VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT;
         else if (pCreateInfo->subpassCount == 1)
            sp_fb->pSubpassFeedback->subpassMergeStatus =
               VK_SUBPASS_MERGE_STATUS_NOT_MERGED_SINGLE_SUBPASS_EXT;
         else
            sp_fb->pSubpassFeedback->subpassMergeStatus =
               VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT;
         snprintf(sp_fb->pSubpassFeedback->description,
                  sizeof(sp_fb->pSubpassFeedback->description),
                  "ADVK dynamic-rendering subpass");
         sp_fb->pSubpassFeedback->postMergeIndex = i;
      }
   }
   (void)dur;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetFramebufferTilePropertiesQCOM(VkDevice _device,
                                      VkFramebuffer framebuffer,
                                      uint32_t *pPropertiesCount,
                                      VkTilePropertiesQCOM *pProperties)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   (void)framebuffer;
   VK_OUTARRAY_MAKE_TYPED(VkTilePropertiesQCOM, out, pProperties, pPropertiesCount);
   vk_outarray_append_typed(VkTilePropertiesQCOM, &out, p) {
      p->tileSize = { MAX2(dev->pdev->info->tile_align_w, 32u),
                      MAX2(dev->pdev->info->tile_align_h, 16u), 1 };
      p->apronSize = { 0, 0 };
      p->origin = { 0, 0 };
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetDynamicRenderingTilePropertiesQCOM(VkDevice _device,
                                           const VkRenderingInfo *pRenderingInfo,
                                           VkTilePropertiesQCOM *pProperties)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   (void)pRenderingInfo;
   pProperties->tileSize = { MAX2(dev->pdev->info->tile_align_w, 32u),
                             MAX2(dev->pdev->info->tile_align_h, 16u), 1 };
   pProperties->apronSize = { 0, 0 };
   pProperties->origin = { 0, 0 };
   return VK_SUCCESS;
}

/* =========================================================================
 * A7xx / A8xx LRZ Early-Z Binding, Fast-Clear & Flush Helpers
 * ========================================================================= */

static bool
advk_render_lrz_eligible(struct advk_cmd_buffer *cmd,
                         const VkRenderingInfo *pRenderingInfo)
{
   struct advk_render_state *rs = &cmd->render;
   if (cmd->device->instance->debug_flags & ADVK_DEBUG_NOLRZ)
      return false;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || rs->inherited)
      return false;
   if (pRenderingInfo->flags & (VK_RENDERING_SUSPENDING_BIT |
                                VK_RENDERING_RESUMING_BIT |
                                VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                                VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT))
      return false;
   if (rs->layer_count != 1 || pRenderingInfo->viewMask != 0)
      return false;
   struct advk_image_view *dv = rs->depth.iview;
   if (!dv || !dv->image || !dv->image->lrz_enabled)
      return false;
   if (rs->depth.load_op != VK_ATTACHMENT_LOAD_OP_CLEAR)
      return false;
   if (dv->vk.base_mip_level != 0 || dv->vk.base_array_layer != 0 ||
       dv->vk.layer_count != 1)
      return false;
   if (rs->render_area.offset.x != 0 || rs->render_area.offset.y != 0 ||
       rs->render_area.extent.width != dv->image->vk.extent.width ||
       rs->render_area.extent.height != dv->image->vk.extent.height)
      return false;
   return true;
}

template <chip CHIP>
static void
advk_emit_lrz_bind(struct advk_cmd_buffer *cmd,
                   struct advk_cs *cs,
                   bool enable,
                   bool flush_lrz = true)
{
   struct advk_render_state *rs = &cmd->render;
   struct advk_image_view *dv = rs->depth.iview;
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);

   if (!enable || !rs->lrz_enabled || !dv || !dv->image || !dv->image->lrz_enabled) {
      advk_cs_emit_regs(cs,
         GRAS_LRZ_BUFFER_BASE(CHIP, .qword = 0),
         GRAS_LRZ_BUFFER_PITCH(CHIP),
         A6XX_GRAS_LRZ_VIEW_INFO(),
         A6XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE(.qword = 0),
         GRAS_LRZ_DEPTH_BUFFER_INFO(CHIP),
         GRAS_LRZ_CNTL2(CHIP),
         GRAS_LRZ_CB_CNTL(CHIP),
         GRAS_LRZ_CNTL(CHIP),
         A6XX_RB_LRZ_CNTL(),
         RB_LRZ_CNTL2(CHIP),
      );
      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs, GRAS_LRZ_BUFFER_SLICE_PITCH(CHIP));
      }
      return;
   }

   struct advk_image *img = dv->image;
   const struct fdl_lrz_layout *lrz = &img->lrz_layout;
   enum pipe_format dpfmt = (img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
                               ? PIPE_FORMAT_Z32_FLOAT
                               : vk_format_to_pipe_format(dv->vk.format);
   uint64_t lrz_va = img->iova + lrz->lrz_offset;
   uint64_t lrz_fc_va = lrz->lrz_fc_offset ? (img->iova + lrz->lrz_fc_offset) : 0;

   if (flush_lrz)
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_FLUSH);
   advk_cs_emit_regs(cs,
      GRAS_LRZ_BUFFER_BASE(CHIP, .qword = lrz_va),
      GRAS_LRZ_BUFFER_PITCH(CHIP,
         .pitch = lrz->lrz_pitch * sizeof(uint16_t),
         .array_pitch = lrz->lrz_layer_size,
      ),
      A6XX_GRAS_LRZ_VIEW_INFO(
         .base_layer = dv->vk.base_array_layer,
         .layer_count = dv->vk.layer_count,
         .base_mip_level = dv->vk.base_mip_level,
      ),
      A6XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE(.qword = lrz_fc_va),
      GRAS_LRZ_DEPTH_BUFFER_INFO(CHIP, .depth_format = fd6_pipe2depth(dpfmt)),
      GRAS_LRZ_CNTL2(CHIP,
         .disable_on_wrong_dir = false,
         .fc_enable = (lrz_fc_va != 0),
      ),
      GRAS_LRZ_CB_CNTL(CHIP, .double_buffer_pitch = lrz->lrz_buffer_size),
      RB_LRZ_CNTL2(CHIP),
   );
   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs, GRAS_LRZ_BUFFER_SLICE_PITCH(CHIP, lrz->lrz_slice_pitch));
   }
}

template <chip CHIP>
static void
advk_emit_lrz_clear(struct advk_cmd_buffer *cmd, struct advk_cs *cs)
{
   struct advk_render_state *rs = &cmd->render;
   if (!rs->lrz_enabled)
      return;

   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   advk_cs_emit_marker<CHIP>(cs, RM6_BLIT2DSCALE, false);
   advk_emit_lrz_bind<CHIP>(cmd, cs, true, /*flush_lrz=*/false);
   advk_cs_emit_regs(cs,
      GRAS_LRZ_DEPTH_CLEAR(CHIP, rs->depth.clear_value.depthStencil.depth),
   );
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_CLEAR);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_FLUSH);
}

template <chip CHIP>
static void
advk_emit_lrz_flush_end(struct advk_cmd_buffer *cmd, struct advk_cs *cs)
{
   if (!cmd->render.lrz_enabled)
      return;
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   /* Re-bind LRZ base/FC addresses after RM6_BIN_RENDER_END in case KGSL L1
    * preemption (skipsaverestore) clobbered them (matches Turnip tu_lrz_tiling_end). */
   advk_emit_lrz_bind<CHIP>(cmd, cs, true, /*flush_lrz=*/false);
   advk_cs_emit_regs(cs, GRAS_LRZ_CNTL(CHIP, .enable = true));
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_FLUSH);
   advk_emit_lrz_bind<CHIP>(cmd, cs, false, /*flush_lrz=*/false);
}

/* =========================================================================
 * Dynamic Rendering (A7xx/A8xx Sysmem Direct Rendering)
 * ========================================================================= */

template <chip CHIP>
static void
advk_emit_sysmem_render_targets(struct advk_cmd_buffer *cmd, bool already_flushed = false)
{
   struct advk_cs *cs = &cmd->cs;
   struct advk_render_state *rs = &cmd->render;
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);

   /* Only flush/invalidate CCU when switching CCU partitions (GMEM/Hybrid-Z ->
    * Sysmem); back-to-back disjoint Sysmem passes without an intervening
    * Vulkan barrier stay coherent in Sysmem CCU with zero WFI stalls! */
   enum advk_ccu_mode prev_ccu = cmd->ccu_mode;
   bool switching_ccu = (prev_ccu != ADVK_CCU_UNKNOWN && prev_ccu != ADVK_CCU_SYSMEM);
   uint32_t pf = cmd->pending_flushes;
   if (!already_flushed && switching_ccu) {
      if (pf & ADVK_FLUSH_BLIT_CACHE)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_BLIT_CACHE);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_DEPTH);
      if (pf & ADVK_FLUSH_UCHE)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_CLEAN);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
      if (pf & ADVK_INV_UCHE)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_INVALIDATE);
      if constexpr (CHIP < A8XX) {
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_INVALIDATE);
      }
      advk_cs_emit_wfi(cs);
      cmd->pending_flushes = 0;
      cmd->need_cache_flush = false;
   }
   advk_emit_ccu_config_mode(cmd, ADVK_CCU_SYSMEM);

   /* Configure A7xx/A8xx Direct Sysmem Render Mode on BR thread (primary IB1 only). */
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      bool disable_cb = (cmd->device->instance->debug_flags & ADVK_DEBUG_CONCB) == 0;
      advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, disable_cb);
   }

   if (rs->lrz_enabled)
      advk_emit_lrz_clear<CHIP>(cmd, cs);

   uint32_t win_x0 = (uint32_t)rs->render_area.offset.x;
   uint32_t win_y0 = (uint32_t)rs->render_area.offset.y;
   uint32_t win_x1 = win_x0 + MAX2(rs->render_area.extent.width, 1u) - 1;
   uint32_t win_y1 = win_y0 + MAX2(rs->render_area.extent.height, 1u) - 1;

   bool lrz_on = rs->lrz_enabled;
   bool lrz_fb = lrz_on && cmd->device->pdev->info->props.has_lrz_feedback;
   enum a6xx_lrz_feedback_mask fb_mask =
      lrz_fb ? LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z : LRZ_FEEDBACK_NONE;

   advk_cs_emit_regs(cs,
      GRAS_SC_WINDOW_SCISSOR_TL(CHIP, .x = win_x0, .y = win_y0),
      GRAS_SC_WINDOW_SCISSOR_BR(CHIP, .x = win_x1, .y = win_y1),
      GRAS_A2D_SCISSOR_TL(CHIP, .x = win_x0, .y = win_y0),
      GRAS_A2D_SCISSOR_BR(CHIP, .x = win_x1, .y = win_y1),
      A6XX_RB_WINDOW_OFFSET(.x = 0, .y = 0),
      A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = 0, .y = 0),
      SP_WINDOW_OFFSET(CHIP, .x = 0, .y = 0),
      A6XX_TPL1_WINDOW_OFFSET(.x = 0, .y = 0),
      TPL1_A2D_WINDOW_OFFSET(CHIP, .x = 0, .y = 0),
      GRAS_SC_BIN_CNTL(CHIP,
         .binw = 0,
         .binh = 0,
         .render_mode = RENDERING_PASS,
         .force_lrz_write_dis = !lrz_fb,
         .buffers_location = BUFFERS_IN_SYSMEM,
         .lrz_feedback_zmode_mask = fb_mask,
         .force_lrz_dis = !lrz_on,
         .force_bi_dir_lrz_disable = true,
      ),
      RB_CNTL(CHIP,
         .binw = 0,
         .binh = 0,
         .render_mode = RENDERING_PASS,
         .force_lrz_write_dis = !lrz_fb,
         .buffers_location = BUFFERS_IN_SYSMEM,
         .lrz_feedback_zmode_mask = fb_mask,
      ),
      RB_RESOLVE_CNTL_3(CHIP, .binw = 0, .binh = 0),
   );

   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs,
         TPL1_BIN_SIZE(CHIP, .binw = 0, .binh = 0),
         TPL1_A2D_BIN_SIZE(CHIP, .binw = 0, .binh = 0),
         SP_BIN_SIZE(CHIP, .binw = 0, .binh = 0),
         RB_DEPTH_GMEM_DIMENSION(CHIP, .width = 0, .height = 0),
         RB_STENCIL_GMEM_DIMENSION(CHIP, .width = 0, .height = 0),
         RB_RESOLVE_GMEM_DIMENSION(CHIP, .width = 0, .height = 0),
         RB_RESOLVE_GMEM_BUFFER_CNTL(CHIP, .full_in_gmem = false),
         RB_RESOLVE_GMEM_PARTITION(CHIP, 0),
         RB_RESOLVE_CNTL_4(CHIP, 0),
      );
      for (uint32_t i = 0; i < ADVK_MAX_RTS; i++) {
         advk_cs_emit_regs(cs,
            RB_MRT_GMEM_DIMENSION_REG(CHIP, i, .width = 0, .height = 0));
      }
   }

   advk_cs_emit_regs(cs,
      RB_BUFFER_CNTL(CHIP,
         .z_sysmem = true,
         .s_sysmem = true,
         .rt0_sysmem = true,
         .rt1_sysmem = true,
         .rt2_sysmem = true,
         .rt3_sysmem = true,
         .rt4_sysmem = true,
         .rt5_sysmem = true,
         .rt6_sysmem = true,
         .rt7_sysmem = true,
      ),
      RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_SYSMEM),
   );

   advk_cs_emit_marker<CHIP>(cs, RM6_DIRECT_RENDER, false);

   advk_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   advk_cs_emit(cs, 0);

   advk_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   advk_cs_emit(cs, 1);

   advk_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   advk_cs_emit(cs, 0);

   if (cmd->device->pdev->info->props.has_hw_bin_scaling) {
      advk_cs_emit_regs(cs,
         GRAS_BIN_FOVEAT(CHIP),
         RB_BIN_FOVEAT(CHIP),
      );
   }

   enum a3xx_msaa_samples msaa = advk_msaa_samples(rs->samples);
   uint32_t dither_val = rs->legacy_dithering ? 0x5555u : 0u;
   advk_cs_emit_regs(cs,
      A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS),
      GRAS_SC_CNTL(CHIP,
         .single_prim_mode = NO_FLUSH,
         .ccusinglecachelinesize = 2,
      ),
      A6XX_TPL1_RAS_MSAA_CNTL(.samples = msaa),
      A6XX_TPL1_DEST_MSAA_CNTL(.samples = msaa, .msaa_disable = (msaa == MSAA_ONE)),
      GRAS_SC_RAS_MSAA_CNTL(CHIP, .samples = msaa),
      GRAS_SC_DEST_MSAA_CNTL(CHIP, .samples = msaa, .msaa_disable = (msaa == MSAA_ONE)),
      A6XX_RB_RAS_MSAA_CNTL(.samples = msaa),
      A6XX_RB_DEST_MSAA_CNTL(.samples = msaa, .msaa_disable = (msaa == MSAA_ONE)),
      GRAS_SC_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = false),
      A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = false),
      A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false),
      A6XX_RB_DITHER_CNTL(.dword = dither_val),
      SP_DITHER_CNTL(CHIP, .dword = dither_val),
      A6XX_RB_VRS_CONFIG(),
      SP_VRS_CONFIG(CHIP),
      GRAS_VRS_CONFIG(CHIP),
      GRAS_LRZ_CNTL(CHIP),
      A6XX_RB_LRZ_CNTL(),
   );

   if (!rs->lrz_enabled)
      advk_emit_lrz_bind<CHIP>(cmd, cs, false, false);

   /* Bind attachment Fragment Shading Rate quality buffer once per render pass
    * so both primary and secondary command buffers inherit it cleanly. */
   if (rs->fsr_view && rs->fsr_view->image) {
      struct advk_image_view *fsr_iv = rs->fsr_view;
      struct advk_image *fimg = fsr_iv->image;
      const struct fdl_layout *fl = &fimg->layout[0];
      uint32_t fmip = fsr_iv->vk.base_mip_level;
      uint32_t fw = u_minify(fimg->vk.extent.width, fmip);
      uint32_t fh = u_minify(fimg->vk.extent.height, fmip);
      uint64_t fva = fimg->iova + fdl_surface_offset(fl, fmip, fsr_iv->vk.base_array_layer);
      enum a6xx_tile_mode ftm = (enum a6xx_tile_mode)fdl_tile_mode(fl, fmip);
      uint32_t tx = CLAMP(rs->fsr_texel_size.width, 8u, 32u);
      uint32_t ty = CLAMP(rs->fsr_texel_size.height, 8u, 32u);
      uint32_t shift_x = util_logbase2(tx) - 3u;
      uint32_t shift_y = util_logbase2(ty) - 3u;
      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs,
            GRAS_QUALITY_BUFFER_INFO(CHIP,
               .layered = false,
               .tile_mode = ftm,
               .quality_buffer_shift_x = shift_x,
               .quality_buffer_shift_y = shift_y,
            ),
         );
      } else {
         advk_cs_emit_regs(cs,
            GRAS_QUALITY_BUFFER_INFO(CHIP,
               .layered = false,
               .tile_mode = ftm,
            ),
         );
      }
      advk_cs_emit_regs(cs,
         GRAS_QUALITY_BUFFER_DIMENSION(CHIP, .width = fw, .height = fh),
         GRAS_QUALITY_BUFFER_BASE(CHIP, .qword = fva),
         GRAS_QUALITY_BUFFER_PITCH(CHIP,
            .pitch = fdl_pitch(fl, fmip),
            .array_pitch = fdl_layer_stride(fl, fmip),
         ),
      );
   }

   /* Program Color MRT attachments (0..7). */
   uint32_t srgb_mask = 0;
   enum a6xx_format mrt0_fmt = FMT6_NONE;
   for (uint32_t i = 0; i < ADVK_MAX_RTS; i++) {
      struct advk_image_view *iview = (i < rs->color_count) ? rs->color_views[i] : NULL;
      if (!iview || !iview->image) {
         advk_cs_emit_regs(cs,
            RB_MRT_BUF_INFO(CHIP, i, .color_format = FMT6_NONE),
            A6XX_RB_MRT_PITCH(i, 0),
            A6XX_RB_MRT_ARRAY_PITCH(i, 0),
            A6XX_RB_MRT_BASE(i, .qword = 0),
            A6XX_RB_MRT_BASE_GMEM(i, 0),
            A6XX_SP_PS_MRT_REG(i, .color_format = FMT6_NONE),
            A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, .qword = 0),
            A6XX_RB_COLOR_FLAG_BUFFER_PITCH(i, 0),
         );
         continue;
      }

      struct advk_image *img = iview->image;
      const struct fdl_layout *l = &img->layout[0];
      uint32_t mip = iview->vk.base_mip_level;
      enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);
      enum a6xx_tile_mode tm = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
      enum a6xx_tile_mode base_tm = (enum a6xx_tile_mode)l->tile_mode;
      enum a6xx_format hw_fmt = fd6_color_format(pfmt, base_tm);
      enum a3xx_color_swap swap = fd6_color_swap(pfmt, base_tm, l->is_mutable);
      uint64_t va = img->iova + fdl_surface_offset(l, mip, iview->vk.base_array_layer);
      uint32_t pitch = fdl_pitch(l, mip);
      uint32_t layer_stride = fdl_layer_stride(l, mip);
      bool ubwc = fdl_ubwc_enabled(l, mip);
      uint64_t flag_va = ubwc ? (img->iova + fdl_ubwc_offset(l, mip, iview->vk.base_array_layer)) : 0;
      uint32_t flag_pitch = ubwc ? fdl_ubwc_pitch(l, mip) : 0;
      uint32_t flag_apitch = ubwc ? (uint32_t)(l->ubwc_layer_size >> 2) : 0;

      if (i == 0)
         mrt0_fmt = hw_fmt;
      if (util_format_is_srgb(pfmt))
         srgb_mask |= (1u << i);

      advk_cs_emit_regs(cs,
         RB_MRT_BUF_INFO(CHIP, i,
            .color_format = hw_fmt,
            .color_tile_mode = tm,
            .color_swap = swap,
            .losslesscompen = ubwc,
            .mutableen = l->is_mutable && tm == TILE6_3,
         ),
         A6XX_RB_MRT_PITCH(i, pitch),
         A6XX_RB_MRT_ARRAY_PITCH(i, layer_stride),
         A6XX_RB_MRT_BASE(i, .qword = va),
         A6XX_RB_MRT_BASE_GMEM(i, 0),
         A6XX_SP_PS_MRT_REG(i,
            .color_format = hw_fmt,
            .color_sint = util_format_is_pure_sint(pfmt),
            .color_uint = util_format_is_pure_uint(pfmt),
         ),
         A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, .qword = flag_va),
         A6XX_RB_COLOR_FLAG_BUFFER_PITCH(i, .pitch = flag_pitch, .array_pitch = flag_apitch),
      );
   }

   advk_cs_emit_regs(cs, GRAS_LRZ_MRT_BUFFER_INFO_0(CHIP, .color_format = mrt0_fmt));
   advk_cs_emit_write_reg(cs, REG_A6XX_RB_SRGB_CNTL, srgb_mask);
   advk_cs_emit_write_reg(cs, REG_A6XX_SP_SRGB_CNTL, srgb_mask);

   /* Program Depth / Stencil attachment.
    * Note: For packed D24S8, stencil lives in the depth buffer even when only
    * pStencilAttachment is bound. For separate stencil (S8_UINT without depth),
    * Adreno HW still requires DEPTH6_32 in GRAS_SU/RB_DEPTH_BUFFER_INFO! */
   struct advk_image_view *dv = rs->depth_view;
   bool sep_stencil_only = false;
   if (!dv && rs->stencil_view && rs->stencil_view->image) {
      enum pipe_format spfmt = vk_format_to_pipe_format(rs->stencil_view->vk.format);
      if (spfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT)
         dv = rs->stencil_view;
      else if (spfmt == PIPE_FORMAT_S8_UINT || spfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
         sep_stencil_only = true;
   }
   if (dv && dv->image) {
      struct advk_image *img = dv->image;
      const struct fdl_layout *l = &img->layout[0];
      uint32_t mip = dv->vk.base_mip_level;
      enum pipe_format pfmt = vk_format_to_pipe_format(dv->vk.format);
      enum a6xx_tile_mode tm = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
      enum a6xx_depth_format dfmt = fd6_pipe2depth(pfmt);
      uint64_t va = img->iova + fdl_surface_offset(l, mip, dv->vk.base_array_layer);
      bool d_ubwc = fdl_ubwc_enabled(l, mip);
      uint64_t d_flag_va = d_ubwc ? (img->iova + fdl_ubwc_offset(l, mip, dv->vk.base_array_layer)) : 0;
      uint32_t d_flag_pitch = d_ubwc ? fdl_ubwc_pitch(l, mip) : 0;
      uint32_t d_flag_apitch = d_ubwc ? (uint32_t)(l->ubwc_layer_size >> 2) : 0;

      advk_cs_emit_regs(cs,
         GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = dfmt),
         RB_DEPTH_BUFFER_INFO(CHIP, .depth_format = dfmt, .tilemode = tm, .losslesscompen = d_ubwc),
         A6XX_RB_DEPTH_BUFFER_PITCH(fdl_pitch(l, mip)),
         A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(fdl_layer_stride(l, mip)),
         A6XX_RB_DEPTH_BUFFER_BASE(.qword = va),
         A6XX_RB_DEPTH_GMEM_BASE(0),
         A6XX_RB_DEPTH_FLAG_BUFFER_BASE(.qword = d_flag_va),
         A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(.pitch = d_flag_pitch, .array_pitch = d_flag_apitch),
      );
   } else if (sep_stencil_only) {
      advk_cs_emit_regs(cs,
         GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_32),
         RB_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_32, .tilemode = TILE6_3),
         A6XX_RB_DEPTH_BUFFER_PITCH(0),
         A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(0),
         A6XX_RB_DEPTH_BUFFER_BASE(.qword = 0),
         A6XX_RB_DEPTH_GMEM_BASE(0),
      );
   } else {
      advk_cs_emit_regs(cs,
         GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE),
         RB_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE),
         A6XX_RB_DEPTH_BUFFER_PITCH(0),
         A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(0),
         A6XX_RB_DEPTH_BUFFER_BASE(.qword = 0),
         A6XX_RB_DEPTH_GMEM_BASE(0),
      );
   }

   if (rs->stencil_view && rs->stencil_view->image) {
      struct advk_image_view *sv = rs->stencil_view;
      enum pipe_format spfmt = vk_format_to_pipe_format(sv->vk.format);
      if (spfmt == PIPE_FORMAT_S8_UINT || spfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
         struct advk_image *img = sv->image;
         bool is_d32s8 = (img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT);
         const struct fdl_layout *sl = is_d32s8 ? &img->layout[1] : &img->layout[0];
         uint64_t plane_off = is_d32s8 ? img->plane_offset[1] : 0;
         uint32_t mip = sv->vk.base_mip_level;
         enum a6xx_tile_mode tm = (enum a6xx_tile_mode)fdl_tile_mode(sl, mip);
         uint64_t va = img->iova + plane_off + fdl_surface_offset(sl, mip, sv->vk.base_array_layer);
         advk_cs_emit_regs(cs,
            RB_STENCIL_BUFFER_INFO(CHIP, .separate_stencil = true, .tilemode = tm),
            A6XX_RB_STENCIL_BUFFER_PITCH(fdl_pitch(sl, mip)),
            A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(fdl_layer_stride(sl, mip)),
            A6XX_RB_STENCIL_BUFFER_BASE(.qword = va),
            A6XX_RB_STENCIL_GMEM_BASE(0),
         );
      } else {
         advk_cs_emit_regs(cs, RB_STENCIL_BUFFER_INFO(CHIP, 0));
      }
   } else {
      advk_cs_emit_regs(cs, RB_STENCIL_BUFFER_INFO(CHIP, 0));
   }
}

/* =========================================================================
 * A7xx/A8xx GMEM Tile-Based Rendering Engine
 * ========================================================================= */

static uint32_t
advk_gmem_pack_unorm_depth(float depth, unsigned bits)
{
   float v = CLAMP(depth, 0.0f, 1.0f);
   uint32_t max_val = BITFIELD_MASK(bits);
   if (v >= 1.0f)
      return max_val;
   double scaled = (double)v * (double)max_val + 0.5;
   return MIN2((uint32_t)scaled, max_val);
}

static void
advk_pack_resolve_clear_value(const VkClearValue *val,
                              enum pipe_format format,
                              uint32_t clear_dw[4])
{
   memset(clear_dw, 0, 16);
   switch (format) {
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
      clear_dw[0] = advk_gmem_pack_unorm_depth(val->depthStencil.depth, 24) |
                    ((val->depthStencil.stencil & 0xffu) << 24);
      return;
   case PIPE_FORMAT_Z16_UNORM:
      clear_dw[0] = advk_gmem_pack_unorm_depth(val->depthStencil.depth, 16);
      return;
   case PIPE_FORMAT_Z32_FLOAT:
      clear_dw[0] = fui(val->depthStencil.depth);
      return;
   case PIPE_FORMAT_S8_UINT:
      clear_dw[0] = val->depthStencil.stencil & 0xffu;
      return;
   default:
      break;
   }

   float tmp[4];
   memcpy(tmp, val->color.float32, 16);
   if (util_format_is_srgb(format)) {
      for (int i = 0; i < 3; i++)
         tmp[i] = util_format_linear_to_srgb_float(tmp[i]);
   }

#define ADVK_PACK_F(type) util_format_##type##_pack_rgba_float \
   (reinterpret_cast<uint8_t *>(&clear_dw[0]), 0, tmp, 0, 1, 1)
   unsigned bits = util_format_get_component_bits(format, UTIL_FORMAT_COLORSPACE_RGB, 0);
   switch (bits) {
   case 0:
      ADVK_PACK_F(a8_unorm);
      break;
   case 4:
      ADVK_PACK_F(r4g4b4a4_unorm);
      break;
   case 5:
      if (util_format_get_component_bits(format, UTIL_FORMAT_COLORSPACE_RGB, 1) == 6)
         ADVK_PACK_F(r5g6b5_unorm);
      else
         ADVK_PACK_F(r5g5b5a1_unorm);
      break;
   case 8:
      if (util_format_is_snorm(format)) {
         ADVK_PACK_F(r8g8b8a8_snorm);
      } else if (util_format_is_unorm(format) || util_format_is_srgb(format)) {
         ADVK_PACK_F(r8g8b8a8_unorm);
      } else {
         clear_dw[0] = (val->color.uint32[0] & 0xffu) |
                       ((val->color.uint32[1] & 0xffu) << 8) |
                       ((val->color.uint32[2] & 0xffu) << 16) |
                       ((val->color.uint32[3] & 0xffu) << 24);
      }
      break;
   case 9:
      clear_dw[0] = float3_to_rgb9e5(val->color.float32);
      break;
   case 10:
      if (util_format_is_pure_integer(format)) {
         clear_dw[0] = (val->color.uint32[0] & 0x3ffu) |
                       ((val->color.uint32[1] & 0x3ffu) << 10) |
                       ((val->color.uint32[2] & 0x3ffu) << 20) |
                       ((val->color.uint32[3] & 0x3u) << 30);
      } else {
         ADVK_PACK_F(r10g10b10a2_unorm);
      }
      break;
   case 11:
      clear_dw[0] = float3_to_r11g11b10f(val->color.float32);
      break;
   case 16:
      if (util_format_is_snorm(format)) {
         ADVK_PACK_F(r16g16b16a16_snorm);
      } else if (util_format_is_unorm(format)) {
         ADVK_PACK_F(r16g16b16a16_unorm);
      } else if (util_format_is_float(format)) {
         ADVK_PACK_F(r16g16b16a16_float);
      } else {
         clear_dw[0] = (val->color.uint32[0] & 0xffffu) |
                       ((val->color.uint32[1] & 0xffffu) << 16);
         clear_dw[1] = (val->color.uint32[2] & 0xffffu) |
                       ((val->color.uint32[3] & 0xffffu) << 16);
      }
      break;
   case 32:
      memcpy(clear_dw, val->color.uint32, 16);
      break;
   default:
      memcpy(clear_dw, val->color.uint32, 16);
      break;
   }
#undef ADVK_PACK_F
}

static bool
advk_gmem_render_area_aligned(const struct advk_physical_device *pdev,
                              const VkRect2D *ra,
                              const struct advk_image_view *iview)
{
   if (!iview || !iview->image)
      return true;
   uint32_t gw = MAX2(pdev->info->gmem_align_w, 16u);
   uint32_t gh = MAX2(pdev->info->gmem_align_h, 4u);
   uint32_t mip = iview->vk.base_mip_level;
   uint32_t img_w = u_minify(iview->image->vk.extent.width, mip);
   uint32_t img_h = u_minify(iview->image->vk.extent.height, mip);
   uint32_t x0 = (uint32_t)ra->offset.x;
   uint32_t y0 = (uint32_t)ra->offset.y;
   uint32_t x1 = x0 + ra->extent.width;
   uint32_t y1 = y0 + ra->extent.height;
   if ((x0 % gw) != 0 || (y0 % gh) != 0)
      return false;
   if (x1 != img_w && (x1 % gw) != 0)
      return false;
   if (y1 != img_h && (y1 % gh) != 0)
      return false;
   return true;
}

static bool
advk_setup_gmem_tiling(struct advk_cmd_buffer *cmd,
                       const VkRenderingInfo *pRenderingInfo)
{
   struct advk_device *dev = cmd->device;
   struct advk_physical_device *pdev = dev->pdev;
   struct advk_render_state *rs = &cmd->render;

   if (dev->instance->debug_flags & ADVK_DEBUG_SYSMEM)
      return false;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || cmd->cond_render_active)
      return false;
   if (pRenderingInfo->layerCount > 1 || pRenderingInfo->viewMask != 0)
      return false;
   for (uint32_t i = 0; i < rs->color_count; i++) {
      if (rs->color[i].resolve_mode != VK_RESOLVE_MODE_NONE)
         return false;
   }
   if (rs->depth.resolve_mode != VK_RESOLVE_MODE_NONE ||
       rs->stencil.resolve_mode != VK_RESOLVE_MODE_NONE)
      return false;
   if (pRenderingInfo->flags & (VK_RENDERING_SUSPENDING_BIT |
                                VK_RENDERING_RESUMING_BIT |
                                VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                                VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT))
      return false;
   if (rs->fsr_view)
      return false;
   if (rs->render_area.extent.width == 0 || rs->render_area.extent.height == 0 ||
       rs->render_area.offset.x < 0 || rs->render_area.offset.y < 0)
      return false;
   if (pdev->usable_gmem_size < 65536)
      return false;

   /* Collect active GMEM slots and validate eligibility. */
   bool has_any = false;
   bool has_color = false;
   bool has_depth = false;
   bool has_cpp1_color = false;
   bool has_cpp1_depth = false;
   uint32_t color_slot_cpps[ADVK_MAX_RTS];
   uint32_t *color_slot_off_ptrs[ADVK_MAX_RTS];
   uint32_t color_slot_count = 0;
   uint32_t ds_slot_cpps[2];
   uint32_t *ds_slot_off_ptrs[2];
   uint32_t ds_slot_count = 0;

   for (uint32_t i = 0; i < rs->color_count; i++) {
      struct advk_image_view *iv = rs->color[i].iview;
      if (!iv || !iv->image)
         continue;
      if (iv->image->vk.samples > VK_SAMPLE_COUNT_1_BIT ||
          iv->view.RB_RESOLVE_SYSTEM_BUFFER_INFO == 0 ||
          !advk_gmem_render_area_aligned(pdev, &rs->render_area, iv))
         return false;
      enum pipe_format pfmt = vk_format_to_pipe_format(iv->vk.format);
      uint32_t cpp = util_format_get_blocksize(pfmt);
      if (cpp == 0 || cpp > 16 || util_format_is_compressed(pfmt))
         return false;
      rs->color[i].cpp = cpp;
      color_slot_cpps[color_slot_count] = cpp;
      color_slot_off_ptrs[color_slot_count] = &rs->color[i].gmem_offset;
      color_slot_count++;
      has_any = true;
      has_color = true;
      if (cpp == 1)
         has_cpp1_color = true;
   }

   /* Depth / packed D24S8 slot */
   struct advk_image_view *dv = rs->depth.iview;
   bool packed_d24s8_from_stencil = false;
   if (!dv && rs->stencil.iview && rs->stencil.iview->image) {
      enum pipe_format spfmt = vk_format_to_pipe_format(rs->stencil.iview->vk.format);
      if (spfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
         dv = rs->stencil.iview;
         packed_d24s8_from_stencil = true;
      }
   }
   if (dv && dv->image) {
      enum pipe_format dpfmt = (dv->image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
                                  ? PIPE_FORMAT_Z32_FLOAT
                                  : vk_format_to_pipe_format(dv->vk.format);
      if (dv->image->vk.samples > VK_SAMPLE_COUNT_1_BIT ||
          fd6_color_format(dpfmt, (enum a6xx_tile_mode)dv->image->layout[0].tile_mode) == FMT6_NONE ||
          !advk_gmem_render_area_aligned(pdev, &rs->render_area, dv))
         return false;
      uint32_t dcpp = util_format_get_blocksize(dpfmt);
      rs->depth.cpp = dcpp;
      ds_slot_cpps[ds_slot_count] = dcpp;
      ds_slot_off_ptrs[ds_slot_count] = &rs->depth.gmem_offset;
      ds_slot_count++;
      has_any = true;
      has_depth = true;
   }

   /* Separate stencil slot (S8_UINT or plane 1 of D32_SFLOAT_S8_UINT) */
   if (rs->stencil.iview && rs->stencil.iview->image && !packed_d24s8_from_stencil) {
      enum pipe_format spfmt = vk_format_to_pipe_format(rs->stencil.iview->vk.format);
      if (spfmt == PIPE_FORMAT_S8_UINT || spfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
         if (rs->stencil.iview->image->vk.samples > VK_SAMPLE_COUNT_1_BIT ||
             !advk_gmem_render_area_aligned(pdev, &rs->render_area, rs->stencil.iview))
            return false;
         rs->stencil.cpp = 1;
         ds_slot_cpps[ds_slot_count] = 1;
         ds_slot_off_ptrs[ds_slot_count] = &rs->stencil.gmem_offset;
         ds_slot_count++;
         has_any = true;
         has_depth = true;
         has_cpp1_depth = true;
      }
   }

   if (!has_any)
      return false;

   /* On A8XX, if the entire render area fits inside the on-chip Sysmem Color
    * and Depth CCU caches (e.g., 768 KB Color + 1.5 MiB Depth on Adreno 830),
    * Direct Sysmem avoids GMEM load/clear/store overhead AND unlocks larger
    * VPC attr/pos buffers (128 KB / 64 KB vs 48 KB / 24 KB). */
   if (!(dev->instance->debug_flags & ADVK_DEBUG_GMEM) &&
       pdev->chip >= A8XX &&
       pdev->config_sysmem.color_cache_size > 0) {
      uint64_t pixels = (uint64_t)rs->render_area.extent.width *
                        (uint64_t)rs->render_area.extent.height;
      uint64_t total_color_bytes = 0;
      for (uint32_t i = 0; i < color_slot_count; i++)
         total_color_bytes += pixels * color_slot_cpps[i];
      uint64_t total_ds_bytes = 0;
      for (uint32_t i = 0; i < ds_slot_count; i++)
         total_ds_bytes += pixels * ds_slot_cpps[i];
      uint64_t color_ccu = (uint64_t)pdev->info->num_ccu *
                           pdev->config_sysmem.color_cache_size;
      uint64_t depth_ccu = (uint64_t)pdev->info->num_ccu *
                           pdev->config_sysmem.depth_cache_size;
      if (total_color_bytes <= color_ccu && total_ds_bytes <= depth_ccu)
         return false;
   }

   uint32_t rx0 = (uint32_t)rs->render_area.offset.x;
   uint32_t ry0 = (uint32_t)rs->render_area.offset.y;
   uint32_t rx1 = rx0 + rs->render_area.extent.width;
   uint32_t ry1 = ry0 + rs->render_area.extent.height;

   /* Fit GMEM tile dimensions for a given slot set (all slots vs color-only
    * hybrid mode where depth/stencil stays in Sysmem via RB_BUFFER_CNTL).
    * Note: Adreno 830 (3-slice) has tile_align_w = 96 (NPOT), so ALL tile
    * widths and GMEM block alignments MUST use ALIGN_NPOT! */
   auto fit_tiling = [&](bool include_ds,
                         uint32_t *out_tw, uint32_t *out_th,
                         uint32_t *out_ntiles, uint32_t out_offsets[ADVK_MAX_RTS + 2]) -> bool {
      uint32_t cpps[ADVK_MAX_RTS + 2];
      uint32_t cnt = 0;
      for (uint32_t i = 0; i < color_slot_count; i++)
         cpps[cnt++] = color_slot_cpps[i];
      if (include_ds) {
         for (uint32_t i = 0; i < ds_slot_count; i++)
            cpps[cnt++] = ds_slot_cpps[i];
      }
      if (cnt == 0)
         return false;

      bool has_cpp1 = has_cpp1_color || (include_ds && has_cpp1_depth);
      uint32_t align_w = MAX2(pdev->info->tile_align_w, 32u);
      uint32_t align_h = MAX2(pdev->info->tile_align_h, 16u);
      if (has_cpp1 && (align_w % 64) != 0)
         align_w *= 2;
      uint32_t gmem_align = MAX2(4096u, 8u * pdev->info->tile_align_w * pdev->info->tile_align_h);
      gmem_align = ALIGN_NPOT(gmem_align, 4096u);

      uint32_t max_w = pdev->info->tile_max_w ? pdev->info->tile_max_w : 1024u;
      uint32_t max_h = pdev->info->tile_max_h ? pdev->info->tile_max_h : 1024u;
      max_w = MAX2((max_w / align_w) * align_w, align_w);
      max_h = MAX2((max_h / align_h) * align_h, align_h);
      uint32_t tw = MAX2(MIN2(ALIGN_NPOT(rx1, align_w), max_w), align_w);
      uint32_t th = MAX2(MIN2(ALIGN_NPOT(ry1, align_h), max_h), align_h);

      memset(out_offsets, 0, sizeof(uint32_t) * (ADVK_MAX_RTS + 2));
      for (;;) {
         uint64_t off = 0;
         for (uint32_t s = 0; s < cnt; s++) {
            uint64_t salign = ALIGN_NPOT(
               MAX2((uint64_t)gmem_align,
                    (uint64_t)cpps[s] * align_w * align_h),
               (uint64_t)gmem_align);
            off = ALIGN_NPOT(off, salign);
            out_offsets[s] = (uint32_t)off;
            off += ALIGN_NPOT((uint64_t)tw * th * cpps[s], salign);
         }
         if (off <= pdev->usable_gmem_size)
            break;

         if (tw >= th && tw > align_w) {
            tw = ALIGN_NPOT(MAX2(tw / 2, align_w), align_w);
         } else if (th > align_h) {
            th = ALIGN_NPOT(MAX2(th / 2, align_h), align_h);
         } else if (tw > align_w) {
            tw = ALIGN_NPOT(MAX2(tw / 2, align_w), align_w);
         } else {
            return false;
         }
      }

      uint32_t nx = DIV_ROUND_UP(rx1, tw) - (rx0 / tw);
      uint32_t ny = DIV_ROUND_UP(ry1, th) - (ry0 / th);
      *out_tw = tw;
      *out_th = th;
      *out_ntiles = nx * ny;
      return true;
   };

   uint32_t tile_w = 0, tile_h = 0, ntiles = 0;
   uint32_t offsets[ADVK_MAX_RTS + 2] = {};
   bool full_ok = fit_tiling(true, &tile_w, &tile_h, &ntiles, offsets);

   /* On A8XX (e.g. Adreno 830 with 12 MiB GMEM), when full GMEM splits into
    * >= 2 tiles (or fails to fit with many MRTs), prefer true A8XX Hybrid-Z:
    * keep Depth/Stencil directly in on-chip GMEM (1x1 single tile using the
    * ~9.56 MiB Hybrid-Z layout with QUARTER depth CCU) while Color renders
    * directly into SYSMEM via the FULL 1.5 MiB Color CCU + UBWC!
    * Result for 1080p/1200p passes (e.g. RGBA8+D32F or multi-MRT G-buffers):
    *   - 0 binning pass (1x1 single tile)
    *   - 0 DRAM depth traffic for transient depth (LOAD=CLEAR, STORE=DONT_CARE)
    *   - 0 GMEM->Sysmem color store pass
    *   - Full Sysmem VPC attr/pos buffers (128 KB / 64 KB) */
   bool use_hybrid_z = false;
   bool depth_loaded = (rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_LOAD) ||
                       (rs->stencil.iview && rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_LOAD);
   bool depth_transient = !depth_loaded &&
                          (rs->depth.store_op != VK_ATTACHMENT_STORE_OP_STORE) &&
                          (!rs->stencil.iview || rs->stencil.store_op != VK_ATTACHMENT_STORE_OP_STORE);
   bool hybrid_z_worthwhile =
      (dev->instance->debug_flags & ADVK_DEBUG_GMEM) ||
      (!depth_loaded && (depth_transient || color_slot_count >= 2));
   if ((!full_ok || ntiles >= 2) &&
       !(dev->instance->debug_flags & ADVK_DEBUG_NOHYBRIDZ) &&
       hybrid_z_worthwhile &&
       has_color && has_depth && ds_slot_count == 1 &&
       (!dv || !dv->image || dv->image->vk.format != VK_FORMAT_D32_SFLOAT_S8_UINT) &&
       pdev->chip >= A8XX && pdev->usable_gmem_size_hybrid_z > 0) {
      uint32_t dcpp = ds_slot_cpps[0];
      uint32_t align_w = MAX2(pdev->info->tile_align_w, 32u);
      uint32_t align_h = MAX2(pdev->info->tile_align_h, 16u);
      if (dcpp == 1 && (align_w % 64) != 0)
         align_w *= 2;
      uint32_t max_w = pdev->info->tile_max_w ? pdev->info->tile_max_w : 1024u;
      uint32_t max_h = pdev->info->tile_max_h ? pdev->info->tile_max_h : 1024u;
      uint32_t hyb_tw = MAX2(ALIGN_NPOT(rx1, align_w), align_w);
      uint32_t hyb_th = MAX2(ALIGN_NPOT(ry1, align_h), align_h);
      uint32_t gmem_align = MAX2(4096u, 8u * pdev->info->tile_align_w * pdev->info->tile_align_h);
      gmem_align = ALIGN_NPOT(gmem_align, 4096u);
      uint64_t salign = ALIGN_NPOT(
         MAX2((uint64_t)gmem_align,
              (uint64_t)dcpp * pdev->info->tile_align_w * pdev->info->tile_align_h),
         (uint64_t)gmem_align);
      uint64_t needed = ALIGN_NPOT((uint64_t)hyb_tw * hyb_th * dcpp, salign);
      if (hyb_tw <= max_w && hyb_th <= max_h &&
          needed <= pdev->usable_gmem_size_hybrid_z) {
         tile_w = hyb_tw;
         tile_h = hyb_th;
         ntiles = 1;
         use_hybrid_z = true;
      }
   }

   if (!use_hybrid_z && !full_ok)
      return false;

   if (use_hybrid_z) {
      rs->hybrid_z = true;
      for (uint32_t i = 0; i < rs->color_count; i++) {
         rs->color[i].cpp = 0;
         rs->color[i].gmem_offset = 0;
      }
      *ds_slot_off_ptrs[0] = 0;
      if (rs->stencil.iview && rs->stencil.iview->image &&
          vk_format_to_pipe_format(rs->stencil.iview->vk.format) == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
         rs->stencil.gmem_offset = 0;
      }
   } else {
      rs->hybrid_z = false;
      for (uint32_t s = 0; s < color_slot_count; s++)
         *color_slot_off_ptrs[s] = offsets[s];
      for (uint32_t s = 0; s < ds_slot_count; s++)
         *ds_slot_off_ptrs[s] = offsets[color_slot_count + s];

      /* If stencil shares packed D24S8 with depth, mirror its gmem_offset. */
      if (rs->stencil.iview && rs->stencil.iview->image &&
          vk_format_to_pipe_format(rs->stencil.iview->vk.format) == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
         rs->stencil.gmem_offset = rs->depth.gmem_offset;
      }
   }

   rs->tile_w = tile_w;
   rs->tile_h = tile_h;
   rs->tile_x_start = rx0 / tile_w;
   rs->tile_y_start = ry0 / tile_h;
   rs->tile_x_end = DIV_ROUND_UP(rx1, tile_w);
   rs->tile_y_end = DIV_ROUND_UP(ry1, tile_h);
   return true;
}

template <chip CHIP>
static void
advk_emit_gmem_bin_size(struct advk_cs *cs,
                        const struct advk_cmd_buffer *cmd,
                        const struct advk_render_state *rs,
                        uint32_t bin_w,
                        uint32_t bin_h,
                        bool binning_pass,
                        bool use_hw_bin,
                        bool bv_only = false)
{
   bool lrz_on = rs->lrz_enabled;
   bool has_fb = cmd->device->pdev->info->props.has_lrz_feedback;
   enum a6xx_render_mode rmode = binning_pass ? BINNING_PASS : RENDERING_PASS;
   bool force_lrz_write_dis;
   enum a6xx_lrz_feedback_mask fb_mask;
   if (!lrz_on) {
      force_lrz_write_dis = true;
      fb_mask = LRZ_FEEDBACK_NONE;
   } else if (binning_pass) {
      force_lrz_write_dis = false;
      fb_mask = LRZ_FEEDBACK_NONE;
   } else {
      force_lrz_write_dis = !has_fb;
      fb_mask = has_fb ? LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z : LRZ_FEEDBACK_NONE;
   }

   advk_cs_emit_regs(cs,
      GRAS_SC_BIN_CNTL(CHIP,
         .binw = bin_w,
         .binh = bin_h,
         .render_mode = rmode,
         .force_lrz_write_dis = force_lrz_write_dis,
         .buffers_location = BUFFERS_IN_GMEM,
         .lrz_feedback_zmode_mask = fb_mask,
         .force_lrz_dis = !lrz_on,
         .force_bi_dir_lrz_disable = true,
      ),
      A6XX_VFD_RENDER_MODE(.render_mode = rmode),
   );
   if (!bv_only) {
      advk_cs_emit_regs(cs,
         RB_CNTL(CHIP,
            .binw = bin_w,
            .binh = bin_h,
            .render_mode = rmode,
            .force_lrz_write_dis = force_lrz_write_dis,
            .buffers_location = BUFFERS_IN_GMEM,
            .lrz_feedback_zmode_mask = fb_mask,
         ),
         RB_RESOLVE_CNTL_3(CHIP, .binw = bin_w, .binh = bin_h),
      );
   }

   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs,
         TPL1_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h),
         TPL1_A2D_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h),
         SP_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h),
      );
      if (!bv_only) {
         advk_cs_emit_regs(cs,
            RB_DEPTH_GMEM_DIMENSION(CHIP,
               .width = rs->depth.cpp ? bin_w : 0,
               .height = rs->depth.cpp ? bin_h : 0,
            ),
            RB_STENCIL_GMEM_DIMENSION(CHIP,
               .width = (rs->depth.cpp || rs->stencil.cpp) ? bin_w : 0,
               .height = (rs->depth.cpp || rs->stencil.cpp) ? bin_h : 0,
            ),
            RB_RESOLVE_GMEM_DIMENSION(CHIP, .width = bin_w, .height = bin_h),
            RB_RESOLVE_GMEM_BUFFER_CNTL(CHIP, .full_in_gmem = false),
            RB_RESOLVE_GMEM_PARTITION(CHIP, 0),
            RB_RESOLVE_CNTL_4(CHIP, 0),
            RB_RESOLVE_CR_CNTL(CHIP, 1),
            RB_RESOLVE_CNTL_5(CHIP, 1),
         );
         for (uint32_t i = 0; i < ADVK_MAX_RTS; i++) {
            bool active = (i < rs->color_count) && (rs->color[i].cpp > 0);
            advk_cs_emit_regs(cs,
               RB_MRT_GMEM_DIMENSION_REG(CHIP, i,
                  .width = active ? bin_w : 0,
                  .height = active ? bin_h : 0,
               ));
         }
      }
   }
}

/* Pure register writes for per-tile GMEM rendering setup (safe inside IB2 —
 * zero CP_THREAD_CONTROL / CP_SKIP_IB2 packets). Replayed inside every tile
 * after RM6_BIN_RENDER_START so KGSL L1 preemption (skipsaverestore) never
 * leaves stale MRT/ZS/bin-size/render-cntl/LRZ registers from another context. */
template <chip CHIP>
static void
advk_emit_gmem_tile_regs(struct advk_cmd_buffer *cmd,
                         struct advk_cs *cs,
                         bool use_hw_bin)
{
   struct advk_render_state *rs = &cmd->render;

   advk_emit_gmem_bin_size<CHIP>(cs, cmd, rs, rs->tile_w, rs->tile_h,
                                 /*binning_pass=*/false, use_hw_bin, /*bv_only=*/false);

   if (cmd->device->pdev->info->props.has_hw_bin_scaling) {
      advk_cs_emit_regs(cs,
         GRAS_BIN_FOVEAT(CHIP),
         RB_BIN_FOVEAT(CHIP),
      );
   }

   advk_cs_emit_regs(cs,
      GRAS_SC_CNTL(CHIP,
         .single_prim_mode = NO_FLUSH,
         .ccusinglecachelinesize = 2,
      ),
      A6XX_TPL1_RAS_MSAA_CNTL(.samples = MSAA_ONE),
      A6XX_TPL1_DEST_MSAA_CNTL(.samples = MSAA_ONE, .msaa_disable = true),
      GRAS_SC_RAS_MSAA_CNTL(CHIP, .samples = MSAA_ONE),
      GRAS_SC_DEST_MSAA_CNTL(CHIP, .samples = MSAA_ONE, .msaa_disable = true),
      GRAS_SC_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = false),
      SP_DITHER_CNTL(CHIP, .dword = rs->legacy_dithering ? 0x5555u : 0u),
      SP_VRS_CONFIG(CHIP),
      GRAS_VRS_CONFIG(CHIP),
   );

   /* Restore LRZ bindings per tile (without flushing) so skipsaverestore
    * preemption cannot clobber LRZ buffer base/pitch/fc_base across tiles. */
   advk_emit_lrz_bind<CHIP>(cmd, cs, rs->lrz_enabled, /*flush_lrz=*/false);
   advk_cs_emit_regs(cs,
      GRAS_LRZ_CNTL(CHIP),
      A6XX_RB_LRZ_CNTL(),
      RB_LRZ_CNTL2(CHIP),
   );

   if constexpr (CHIP >= A8XX) {
      if (rs->hybrid_z) {
         advk_cs_emit_regs(cs,
            RB_BUFFER_CNTL(CHIP,
               .rt0_sysmem = true,
               .rt1_sysmem = true,
               .rt2_sysmem = true,
               .rt3_sysmem = true,
               .rt4_sysmem = true,
               .rt5_sysmem = true,
               .rt6_sysmem = true,
               .rt7_sysmem = true,
               .z_full_in_gmem = true,
               .s_full_in_gmem = true,
            ),
         );
      } else {
         advk_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP, 0x0));
      }
   } else {
      advk_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP, 0x0));
   }

   advk_cs_emit_regs(cs,
      RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_GMEM),
      A6XX_RB_RAS_MSAA_CNTL(.samples = MSAA_ONE),
      A6XX_RB_DEST_MSAA_CNTL(.samples = MSAA_ONE, .msaa_disable = true),
      A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = false),
      A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false),
      A6XX_RB_DITHER_CNTL(.dword = rs->legacy_dithering ? 0x5555u : 0u),
      A6XX_RB_VRS_CONFIG(),
      SP_RENDER_CNTL(CHIP, .fs_disable = false),
      GRAS_SU_RENDER_CNTL(CHIP, .fs_disable = false),
      RB_RENDER_CNTL(CHIP, .fs_disable = false, .raster_mode = TYPE_TILED, .raster_direction = LR_TB),
   );

   uint32_t srgb_mask = 0;
   enum a6xx_format mrt0_fmt = FMT6_NONE;
   for (uint32_t i = 0; i < ADVK_MAX_RTS; i++) {
      struct advk_image_view *iview = (i < rs->color_count) ? rs->color_views[i] : NULL;
      if (!iview || !iview->image) {
         advk_cs_emit_regs(cs,
            RB_MRT_BUF_INFO(CHIP, i, .color_format = FMT6_NONE),
            A6XX_RB_MRT_PITCH(i, 0),
            A6XX_RB_MRT_ARRAY_PITCH(i, 0),
            A6XX_RB_MRT_BASE(i, .qword = 0),
            A6XX_RB_MRT_BASE_GMEM(i, 0),
            A6XX_SP_PS_MRT_REG(i, .color_format = FMT6_NONE),
            A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, .qword = 0),
            A6XX_RB_COLOR_FLAG_BUFFER_PITCH(i, 0),
         );
         continue;
      }

      struct advk_image *img = iview->image;
      const struct fdl_layout *l = &img->layout[0];
      uint32_t mip = iview->vk.base_mip_level;
      enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);
      enum a6xx_tile_mode tm = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
      enum a6xx_tile_mode base_tm = (enum a6xx_tile_mode)l->tile_mode;
      enum a6xx_format hw_fmt = fd6_color_format(pfmt, base_tm);
      enum a3xx_color_swap swap = fd6_color_swap(pfmt, base_tm, l->is_mutable);
      uint64_t va = img->iova + fdl_surface_offset(l, mip, iview->vk.base_array_layer);
      bool ubwc = fdl_ubwc_enabled(l, mip);
      uint64_t flag_va = ubwc ? (img->iova + fdl_ubwc_offset(l, mip, iview->vk.base_array_layer)) : 0;
      uint32_t flag_pitch = ubwc ? fdl_ubwc_pitch(l, mip) : 0;
      uint32_t flag_apitch = ubwc ? (uint32_t)(l->ubwc_layer_size >> 2) : 0;

      if (i == 0)
         mrt0_fmt = hw_fmt;
      if (util_format_is_srgb(pfmt))
         srgb_mask |= (1u << i);

      advk_cs_emit_regs(cs,
         RB_MRT_BUF_INFO(CHIP, i,
            .color_format = hw_fmt,
            .color_tile_mode = tm,
            .color_swap = swap,
            .losslesscompen = ubwc,
            .mutableen = l->is_mutable && tm == TILE6_3,
         ),
         A6XX_RB_MRT_PITCH(i, fdl_pitch(l, mip)),
         A6XX_RB_MRT_ARRAY_PITCH(i, fdl_layer_stride(l, mip)),
         A6XX_RB_MRT_BASE(i, .qword = va),
         A6XX_RB_MRT_BASE_GMEM(i, rs->color[i].gmem_offset),
         A6XX_SP_PS_MRT_REG(i,
            .color_format = hw_fmt,
            .color_sint = util_format_is_pure_sint(pfmt),
            .color_uint = util_format_is_pure_uint(pfmt),
         ),
         A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i, .qword = flag_va),
         A6XX_RB_COLOR_FLAG_BUFFER_PITCH(i, .pitch = flag_pitch, .array_pitch = flag_apitch),
      );
   }

   advk_cs_emit_regs(cs, GRAS_LRZ_MRT_BUFFER_INFO_0(CHIP, .color_format = mrt0_fmt));
   advk_cs_emit_write_reg(cs, REG_A6XX_RB_SRGB_CNTL, srgb_mask);
   advk_cs_emit_write_reg(cs, REG_A6XX_SP_SRGB_CNTL, srgb_mask);

   struct advk_image_view *dv = rs->depth_view;
   bool sep_stencil_only = false;
   if (!dv && rs->stencil_view && rs->stencil_view->image) {
      enum pipe_format spfmt = vk_format_to_pipe_format(rs->stencil_view->vk.format);
      if (spfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT)
         dv = rs->stencil_view;
      else if (spfmt == PIPE_FORMAT_S8_UINT || spfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
         sep_stencil_only = true;
   }
   if (dv && dv->image) {
      struct advk_image *img = dv->image;
      const struct fdl_layout *l = &img->layout[0];
      uint32_t mip = dv->vk.base_mip_level;
      enum pipe_format pfmt = vk_format_to_pipe_format(dv->vk.format);
      enum a6xx_tile_mode tm = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
      enum a6xx_depth_format dfmt = fd6_pipe2depth(pfmt);
      uint64_t va = img->iova + fdl_surface_offset(l, mip, dv->vk.base_array_layer);
      bool d_ubwc = fdl_ubwc_enabled(l, mip);
      uint64_t d_flag_va = d_ubwc ? (img->iova + fdl_ubwc_offset(l, mip, dv->vk.base_array_layer)) : 0;
      uint32_t d_flag_pitch = d_ubwc ? fdl_ubwc_pitch(l, mip) : 0;
      uint32_t d_flag_apitch = d_ubwc ? (uint32_t)(l->ubwc_layer_size >> 2) : 0;

      advk_cs_emit_regs(cs,
         GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = dfmt),
         RB_DEPTH_BUFFER_INFO(CHIP, .depth_format = dfmt, .tilemode = tm, .losslesscompen = d_ubwc),
         A6XX_RB_DEPTH_BUFFER_PITCH(fdl_pitch(l, mip)),
         A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(fdl_layer_stride(l, mip)),
         A6XX_RB_DEPTH_BUFFER_BASE(.qword = va),
         A6XX_RB_DEPTH_GMEM_BASE(rs->depth.gmem_offset),
         A6XX_RB_DEPTH_FLAG_BUFFER_BASE(.qword = d_flag_va),
         A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(.pitch = d_flag_pitch, .array_pitch = d_flag_apitch),
      );
   } else if (sep_stencil_only) {
      advk_cs_emit_regs(cs,
         GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_32),
         RB_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_32, .tilemode = TILE6_3),
         A6XX_RB_DEPTH_BUFFER_PITCH(0),
         A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(0),
         A6XX_RB_DEPTH_BUFFER_BASE(.qword = 0),
         A6XX_RB_DEPTH_GMEM_BASE(0),
      );
   } else {
      advk_cs_emit_regs(cs,
         GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE),
         RB_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE),
         A6XX_RB_DEPTH_BUFFER_PITCH(0),
         A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(0),
         A6XX_RB_DEPTH_BUFFER_BASE(.qword = 0),
         A6XX_RB_DEPTH_GMEM_BASE(0),
      );
   }

   if (rs->stencil_view && rs->stencil_view->image) {
      struct advk_image_view *sv = rs->stencil_view;
      enum pipe_format spfmt = vk_format_to_pipe_format(sv->vk.format);
      if (spfmt == PIPE_FORMAT_S8_UINT || spfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
         struct advk_image *img = sv->image;
         bool is_d32s8 = (img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT);
         const struct fdl_layout *sl = is_d32s8 ? &img->layout[1] : &img->layout[0];
         uint64_t plane_off = is_d32s8 ? img->plane_offset[1] : 0;
         uint32_t mip = sv->vk.base_mip_level;
         enum a6xx_tile_mode tm = (enum a6xx_tile_mode)fdl_tile_mode(sl, mip);
         uint64_t va = img->iova + plane_off + fdl_surface_offset(sl, mip, sv->vk.base_array_layer);
         advk_cs_emit_regs(cs,
            RB_STENCIL_BUFFER_INFO(CHIP, .separate_stencil = true, .tilemode = tm),
            A6XX_RB_STENCIL_BUFFER_PITCH(fdl_pitch(sl, mip)),
            A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(fdl_layer_stride(sl, mip)),
            A6XX_RB_STENCIL_BUFFER_BASE(.qword = va),
            A6XX_RB_STENCIL_GMEM_BASE(rs->stencil.gmem_offset),
         );
      } else {
         advk_cs_emit_regs(cs, RB_STENCIL_BUFFER_INFO(CHIP, 0));
      }
   } else {
      advk_cs_emit_regs(cs, RB_STENCIL_BUFFER_INFO(CHIP, 0));
   }
}

template <chip CHIP>
static void
advk_emit_gmem_render_targets(struct advk_cmd_buffer *cmd, bool use_conc_bin)
{
   struct advk_cs *cs = &cmd->cs;
   struct advk_render_state *rs = &cmd->render;
   bool disable_cb = (cmd->device->instance->debug_flags & ADVK_DEBUG_CONCB) == 0;

   /* Emit GRAS/TPL1/SP geometry-shared pass state to BOTH BV and BR when
    * concurrent binning is active; lock to BR with CONCURRENT_BIN_DISABLE=true
    * for serial binning so BR can legally execute RM6_BIN_VISIBILITY! */
   advk_cs_emit_thread_control(cs, use_conc_bin ? CP_SET_THREAD_BOTH : CP_SET_THREAD_BR,
                               !use_conc_bin || disable_cb);

   advk_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   advk_cs_emit(cs, 0);

   if (cmd->device->pdev->info->props.has_hw_bin_scaling) {
      advk_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
   }

   advk_cs_emit_regs(cs,
      GRAS_SC_CNTL(CHIP,
         .single_prim_mode = NO_FLUSH,
         .ccusinglecachelinesize = 2,
      ),
      A6XX_TPL1_RAS_MSAA_CNTL(.samples = MSAA_ONE),
      A6XX_TPL1_DEST_MSAA_CNTL(.samples = MSAA_ONE, .msaa_disable = true),
      GRAS_SC_RAS_MSAA_CNTL(CHIP, .samples = MSAA_ONE),
      GRAS_SC_DEST_MSAA_CNTL(CHIP, .samples = MSAA_ONE, .msaa_disable = true),
      GRAS_SC_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = false),
      SP_DITHER_CNTL(CHIP, .dword = rs->legacy_dithering ? 0x5555u : 0u),
      SP_VRS_CONFIG(CHIP),
      GRAS_VRS_CONFIG(CHIP),
      GRAS_LRZ_CNTL(CHIP),
   );

   if (!rs->lrz_enabled)
      advk_emit_lrz_bind<CHIP>(cmd, cs, false, /*flush_lrz=*/false);

   /* Switch to BR for subsequent binning/rendering commands. */
   if (use_conc_bin)
      advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, false);

   if (cmd->device->pdev->info->props.has_hw_bin_scaling) {
      advk_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP));
   }

   if constexpr (CHIP >= A8XX) {
      if (rs->hybrid_z) {
         advk_cs_emit_regs(cs,
            RB_BUFFER_CNTL(CHIP,
               .rt0_sysmem = true,
               .rt1_sysmem = true,
               .rt2_sysmem = true,
               .rt3_sysmem = true,
               .rt4_sysmem = true,
               .rt5_sysmem = true,
               .rt6_sysmem = true,
               .rt7_sysmem = true,
               .z_full_in_gmem = true,
               .s_full_in_gmem = true,
            ),
         );
      } else {
         advk_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP, 0x0));
      }
   } else {
      advk_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP, 0x0));
   }
   advk_cs_emit_regs(cs, RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_GMEM));

   /* Depth format for GRAS_SU_DEPTH_BUFFER_INFO during binning pass. */
   struct advk_image_view *dv = rs->depth_view;
   enum a6xx_depth_format dfmt = DEPTH6_NONE;
   if (!dv && rs->stencil_view && rs->stencil_view->image) {
      enum pipe_format spfmt = vk_format_to_pipe_format(rs->stencil_view->vk.format);
      if (spfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT)
         dv = rs->stencil_view;
      else if (spfmt == PIPE_FORMAT_S8_UINT || spfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
         dfmt = DEPTH6_32;
   }
   if (dv && dv->image)
      dfmt = fd6_pipe2depth(vk_format_to_pipe_format(dv->vk.format));
   advk_cs_emit_regs(cs, GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = dfmt));
}

template <chip CHIP>
static void
advk_emit_gmem_blit_event(struct advk_cmd_buffer *cmd,
                          struct advk_cs *cs,
                          struct advk_image_view *iview,
                          bool sep_stencil_plane,
                          uint32_t gmem_offset,
                          uint32_t buffer_id,
                          enum a6xx_blit_event_type op_type,
                          uint32_t clear_mask,
                          const VkClearValue *clear_val,
                          uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                          bool sysmem_clear = false)
{
   struct advk_image *img = iview->image;
   bool is_d32s8 = (img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT);
   const struct fdl_layout *l = (is_d32s8 && sep_stencil_plane) ? &img->layout[1] : &img->layout[0];
   uint64_t plane_off = (is_d32s8 && sep_stencil_plane) ? img->plane_offset[1] : 0;
   uint32_t mip = iview->vk.base_mip_level;
   uint32_t layer = iview->vk.base_array_layer;
   enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);
   if (is_d32s8)
      pfmt = sep_stencil_plane ? PIPE_FORMAT_S8_UINT : PIPE_FORMAT_Z32_FLOAT;

   bool is_zs = util_format_is_depth_or_stencil(pfmt);
   bool is_int = util_format_is_pure_integer(pfmt);
   enum a3xx_msaa_samples msaa = advk_msaa_samples(img->vk.samples);
   enum a6xx_tile_mode tm = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
   bool ubwc = fdl_ubwc_enabled(l, mip);
   uint32_t sys_info;
   if (is_zs) {
      /* Vulkan allows depth/stencil attachment image views (e.g. D32S8 or
       * D24S8) to carry aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT, in which
       * case iview->view encodes S8_UINT (1 Bpp) / X24S8_UINT for sampling.
       * Always derive RB_RESOLVE_SYSTEM_BUFFER_INFO from the target plane's
       * layout and format so depth resolves use FMT6_32_FLOAT / Z24S8 + plane0
       * UBWC flags regardless of iview->vk.aspects. */
      enum a6xx_format blit_fmt =
         fd6_color_format(pfmt, (enum a6xx_tile_mode)l->tile_mode);
      sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_TILE_MODE(tm) |
                 A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_SAMPLES(msaa) |
                 A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT(blit_fmt) |
                 A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_SWAP(WZYX) |
                 COND(ubwc, A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_FLAGS) |
                 COND(l->is_mutable, A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_MUTABLEEN);
   } else {
      sys_info = iview->view.RB_RESOLVE_SYSTEM_BUFFER_INFO;
   }

   uint32_t rx0 = x0, ry0 = y0, rx1 = x1, ry1 = y1;
   if (op_type == BLIT_EVENT_LOAD || op_type == BLIT_EVENT_STORE) {
      const struct fd_dev_info *info = cmd->device->pdev->info;
      uint32_t gw = MAX2(info->gmem_align_w, 16u);
      uint32_t gh = MAX2(info->gmem_align_h, 4u);
      rx0 = rx0 & ~(gw - 1u);
      ry0 = ry0 & ~(gh - 1u);
      rx1 = ALIGN_POT(rx1 + 1u, gw) - 1u;
      ry1 = ALIGN_POT(ry1 + 1u, gh) - 1u;
   }

   advk_cs_emit_regs(cs,
      A6XX_RB_RESOLVE_CNTL_0(0),
      A6XX_RB_RESOLVE_CNTL_1(.x = rx0, .y = ry0),
      A6XX_RB_RESOLVE_CNTL_2(.x = rx1, .y = ry1),
      A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(.samples = msaa),
      A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(gmem_offset),
      A6XX_RB_RESOLVE_OPERATION(
         .type = op_type,
         .sample_0 = is_int || is_zs,
         .depth = is_zs,
         .clear_mask = clear_mask,
         .buffer_id = buffer_id,
      ),
   );
   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs,
         RB_RESOLVE_GMEM_BUFFER_CNTL(CHIP,
            .full_in_gmem = cmd->render.hybrid_z && is_zs,
         ),
      );
   }

   if (op_type == BLIT_EVENT_CLEAR && !sysmem_clear) {
      /* GMEM stores channels in canonical WZYX order; clear uses COLOR_FORMAT + SAMPLES. */
      uint32_t fmt_only = (sys_info & A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT__MASK) |
                          A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_SAMPLES(msaa);
      advk_cs_emit_write_reg(cs, REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, fmt_only);
      advk_cs_emit_regs(cs,
         A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE(.qword = 0),
         A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(0),
         A6XX_RB_RESOLVE_SYSTEM_BUFFER_ARRAY_PITCH(0),
         A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE(.qword = 0),
         A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_PITCH(0),
         RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_GMEM),
      );

      uint32_t cdw[4] = {};
      if (clear_val)
         advk_pack_resolve_clear_value(clear_val, pfmt, cdw);
      advk_cs_emit_pkt4(cs, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, 4);
      advk_cs_emit_array(cs, cdw, 4);
   } else {
      uint64_t va = img->iova + plane_off + fdl_surface_offset(l, mip, layer);
      uint64_t flag_va = ubwc ? (img->iova + plane_off + fdl_ubwc_offset(l, mip, layer)) : 0;
      uint32_t flag_pitch = ubwc ? fdl_ubwc_pitch(l, mip) : 0;
      uint32_t flag_apitch = ubwc ? (uint32_t)(l->ubwc_layer_size >> 2) : 0;
      advk_cs_emit_write_reg(cs, REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, sys_info);
      advk_cs_emit_regs(cs,
         A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE(.qword = va),
         A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(fdl_pitch(l, mip)),
         A6XX_RB_RESOLVE_SYSTEM_BUFFER_ARRAY_PITCH(fdl_layer_stride(l, mip)),
         A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE(.qword = flag_va),
         A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_PITCH(.pitch = flag_pitch, .array_pitch = flag_apitch),
      );
      if (op_type == BLIT_EVENT_CLEAR) {
         advk_cs_emit_regs(cs, RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_SYSMEM));
         uint32_t cdw[4] = {};
         if (clear_val)
            advk_pack_resolve_clear_value(clear_val, pfmt, cdw);
         advk_cs_emit_pkt4(cs, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, 4);
         advk_cs_emit_array(cs, cdw, 4);
      }
   }

   advk_cs_emit_event<CHIP>(cs, advk_global_iova(cmd->device, seqno_dummy), FD_CCU_RESOLVE);
   if (op_type == BLIT_EVENT_CLEAR && sysmem_clear)
      advk_cs_emit_regs(cs, RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_GMEM));
}

template <chip CHIP>
static void
advk_emit_gmem_clear_op(struct advk_cmd_buffer *cmd,
                        struct advk_cs *cs,
                        const struct advk_gmem_clear_op *cop,
                        uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
{
   struct advk_render_state *rs = &cmd->render;
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   bool emitted = false;
   bool cleared_sysmem_color = false;

   if ((cop->aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) &&
       cop->color_attachment < rs->color_count &&
       rs->color[cop->color_attachment].iview) {
      if (rs->hybrid_z) {
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
         advk_cs_emit_wfi(cs);
         cleared_sysmem_color = true;
      }
      advk_emit_gmem_blit_event<CHIP>(
         cmd, cs, rs->color[cop->color_attachment].iview, false,
         rs->color[cop->color_attachment].gmem_offset,
         cop->color_attachment, BLIT_EVENT_CLEAR, 0xf,
         &cop->clear_value, x0, y0, x1, y1, rs->hybrid_z);
      emitted = true;
   }

   bool cd = (cop->aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
   bool cs_bit = (cop->aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
   if (cd || cs_bit) {
      struct advk_image_view *dv = rs->depth.iview;
      bool is_d24s8 = dv && dv->image &&
                      (vk_format_to_pipe_format(dv->vk.format) == PIPE_FORMAT_Z24_UNORM_S8_UINT ||
                       vk_format_to_pipe_format(dv->vk.format) == PIPE_FORMAT_Z24X8_UNORM);
      if (!is_d24s8 && !dv && rs->stencil.iview && rs->stencil.iview->image &&
          vk_format_to_pipe_format(rs->stencil.iview->vk.format) == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
         dv = rs->stencil.iview;
         is_d24s8 = true;
      }
      if (is_d24s8 && dv) {
         uint32_t cmask = (cd ? 0x1u : 0u) | (cs_bit ? 0x2u : 0u);
         advk_emit_gmem_blit_event<CHIP>(
            cmd, cs, dv, false, rs->depth.gmem_offset,
            0x8, BLIT_EVENT_CLEAR, cmask, &cop->clear_value, x0, y0, x1, y1);
         emitted = true;
      } else {
         if (cd && rs->depth.iview) {
            advk_emit_gmem_blit_event<CHIP>(
               cmd, cs, rs->depth.iview, false, rs->depth.gmem_offset,
               0x8, BLIT_EVENT_CLEAR, 0xf, &cop->clear_value, x0, y0, x1, y1);
            emitted = true;
         }
         if (cs_bit && rs->stencil.iview) {
            advk_emit_gmem_blit_event<CHIP>(
               cmd, cs, rs->stencil.iview,
               rs->stencil.iview->image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT,
               rs->stencil.gmem_offset, 0x9, BLIT_EVENT_CLEAR, 0xf,
               &cop->clear_value, x0, y0, x1, y1);
            emitted = true;
         }
      }
   }

   if (emitted) {
      advk_cs_emit_raw_event(cs, CCU_END_RESOLVE_GROUP);
      if (cleared_sysmem_color) {
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_BLIT_CACHE);
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
      }
      advk_cs_emit_wfi(cs);
   }
}

struct advk_vsc_pipe_cfg {
   uint32_t x, y, w, h;
};

static inline void
advk_emit_disable_draw_states(struct advk_cs *cs)
{
   advk_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
   advk_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                    CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                    CP_SET_DRAW_STATE__0_GROUP_ID(0));
   advk_cs_emit_qw(cs, 0);
}

static void advk_replay_gmem_as_sysmem(struct advk_cmd_buffer *cmd);

template <chip CHIP>
static void
advk_emit_gmem_end_rendering_hw(struct advk_cmd_buffer *cmd)
{
   struct advk_cs *cs = &cmd->cs;
   struct advk_render_state *rs = &cmd->render;
   struct advk_physical_device *pdev = cmd->device->pdev;
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);

   /* Finalize the draw command stream entries recorded during this render pass. */
   advk_cs_end_entry(&cmd->draw_cs);

   bool disable_cb = (cmd->device->instance->debug_flags & ADVK_DEBUG_CONCB) == 0;

   /* Determine whether A7xx/A8xx Hardware Binning (VSC visibility streams)
    * and Hardware Concurrent Binning (BV || BR) apply to this multi-tile GMEM pass.
    * Do this BEFORE emitting CCU flushes/switches so any fallback to Sysmem
    * incurs zero redundant GMEM CCU traffic. */
   uint32_t nbins_x = rs->tile_x_end - rs->tile_x_start;
   uint32_t nbins_y = rs->tile_y_end - rs->tile_y_start;
   uint32_t max_vsc_pipes = MIN2(pdev->info->num_vsc_pipes, 32u);
   uint32_t tpp_x = 1, tpp_y = 1;
   uint32_t num_vsc_pipes = 0;
   struct advk_vsc_pipe_cfg vsc_pipes[32] = {};
   uint64_t vsc_draw_va = 0, vsc_prim_va = 0, vsc_size_base_va = 0, vsc_state_va = 0;
   uint32_t vsc_draw_pitch = 0, vsc_prim_pitch = 0;
   uint32_t vsc_slot = 0;
   bool use_hw_bin = false;
   const bool want_conc_bin =
      !rs->lrz_enabled && !disable_cb && !cmd->simultaneous_use;

   if (rs->can_hw_bin && rs->vsc_draw_count > 0 && (nbins_x * nbins_y) >= 2 &&
       rs->tile_x_start == 0 && rs->tile_y_start == 0 && max_vsc_pipes > 0) {
      while (DIV_ROUND_UP(nbins_y, tpp_y) > max_vsc_pipes)
         tpp_y += 2;
      while ((DIV_ROUND_UP(nbins_y, tpp_y) * DIV_ROUND_UP(nbins_x, tpp_x)) > max_vsc_pipes)
         tpp_x += 1;

      if ((tpp_x * tpp_y) <= 32u) {
         uint32_t xoff = 0, yoff = 0;
         for (uint32_t p = 0; p < max_vsc_pipes; p++) {
            if (xoff >= nbins_x) {
               xoff = 0;
               yoff += tpp_y;
            }
            if (yoff >= nbins_y)
               break;
            vsc_pipes[p] = {
               .x = xoff,
               .y = yoff,
               .w = MIN2(tpp_x, nbins_x - xoff),
               .h = MIN2(tpp_y, nbins_y - yoff),
            };
            xoff += tpp_x;
            num_vsc_pipes = p + 1;
         }

         if (num_vsc_pipes > 0) {
            /* Overflow-driven bounded VSC sizing (Turnip style): VSC prim
             * stream is ~1-bit/prim RLE split across num_vsc_pipes pipes.
             * Avoid allocating 16 MiB/pipe x 32 pipes (512 MiB) up front! */
            uint32_t dev_draw_pitch = 65536u, dev_prim_pitch = 262144u;
            advk_device_get_vsc_pitches(cmd->device, &dev_draw_pitch, &dev_prim_pitch);
            uint64_t est_draw = (uint64_t)rs->vsc_draw_count * 4u + 8192u;
            uint64_t est_prim = (rs->vsc_prim_count / MAX2(num_vsc_pipes, 1u)) + 65536u;
            vsc_draw_pitch = (uint32_t)align64(
               CLAMP(MAX2(est_draw, (uint64_t)dev_draw_pitch), 65536ull, 1ull << 20), 65536u);
            vsc_prim_pitch = (uint32_t)align64(
               CLAMP(MAX2(est_prim, (uint64_t)dev_prim_pitch), 262144ull, 4ull << 20), 65536u);
            uint32_t size_table_bytes = align(max_vsc_pipes * 4u, 64u);
            uint32_t state_table_bytes = align(32u * 4u, 64u);
            uint32_t draw_bytes = num_vsc_pipes * vsc_draw_pitch + size_table_bytes + state_table_bytes;
            uint32_t prim_bytes = num_vsc_pipes * vsc_prim_pitch;
            if (advk_device_get_vsc_bos(cmd->device, cmd, draw_bytes, prim_bytes,
                                        want_conc_bin,
                                        &vsc_draw_va, &vsc_prim_va, &vsc_slot) == VK_SUCCESS) {
               vsc_size_base_va = vsc_draw_va + (uint64_t)num_vsc_pipes * vsc_draw_pitch;
               vsc_state_va = vsc_size_base_va + size_table_bytes;
               use_hw_bin = true;
            }
         }
      }
   }

   /* Never replay a multi-tile GMEM pass un-binned when VSC setup/alloc failed
    * (unless user explicitly forced ADVK_DEBUG=gmem): fall back cleanly to
    * single-pass Sysmem so heavy geometry cannot trigger a 2s GPU hang. */
   if ((nbins_x * nbins_y) >= 2 && !use_hw_bin &&
       !(cmd->device->instance->debug_flags & ADVK_DEBUG_GMEM)) {
      advk_replay_gmem_as_sysmem(cmd);
      return;
   }

   /* Only flush/invalidate CCU when switching CCU partitions; back-to-back
    * disjoint GMEM passes without an intervening barrier stay in the same CCU
    * partition (each tile already ends with WFI). */
   enum advk_ccu_mode target_ccu = rs->hybrid_z ? ADVK_CCU_HYBRID_Z : ADVK_CCU_GMEM;
   enum advk_ccu_mode prev_ccu = cmd->ccu_mode;
   bool switching_ccu = (prev_ccu != ADVK_CCU_UNKNOWN && prev_ccu != target_ccu);
   uint32_t pf = cmd->pending_flushes;
   if (switching_ccu) {
      if (pf & ADVK_FLUSH_BLIT_CACHE)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_BLIT_CACHE);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_DEPTH);
      if (pf & ADVK_FLUSH_UCHE)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_CLEAN);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
      if (pf & ADVK_INV_UCHE)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_INVALIDATE);
      if constexpr (CHIP < A8XX) {
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_INVALIDATE);
      }
      advk_cs_emit_wfi(cs);
      if (!disable_cb)
         advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, false, true);
      cmd->pending_flushes = 0;
      cmd->need_cache_flush = false;
   }
   advk_emit_ccu_config_mode(cmd, target_ccu);
   if (rs->hybrid_z)
      advk_emit_set_bin_preamble(cs, cmd->device, /*hybrid_z=*/true);

   /* If any draw recorded into draw_cs invalidated LRZ (e.g. direction flip,
    * depth write with ALWAYS/NOT_EQUAL, or FS gl_FragDepth write), disable LRZ
    * for the entire GMEM pass so earlier draws cannot test stale/corrupt LRZ
    * across binning + multi-tile replay. */
   if (rs->lrz_enabled && !rs->lrz_valid)
      rs->lrz_enabled = false;

   /* Enable A7xx/A8xx Hardware Concurrent Binning (BV || BR) when multi-tile
    * HW binning is active without LRZ writes and not a simultaneous-use CB. */
   const bool use_conc_bin = use_hw_bin && want_conc_bin;

   /* Fast-clear LRZ once per render pass before binning/rendering. */
   if (rs->lrz_enabled)
      advk_emit_lrz_clear<CHIP>(cmd, cs);

   advk_emit_gmem_render_targets<CHIP>(cmd, use_conc_bin);

   uint32_t rx0 = (uint32_t)rs->render_area.offset.x;
   uint32_t ry0 = (uint32_t)rs->render_area.offset.y;
   uint32_t rx1 = rx0 + rs->render_area.extent.width;
   uint32_t ry1 = ry0 + rs->render_area.extent.height;

   /* ---- 0. A7xx/A8xx Hardware Binning Pass (VSC Visibility + LRZ Pre-Pass) ---- */
   if (use_hw_bin) {
      if (use_conc_bin) {
         /* Execute binning pass on the dedicated BV thread concurrently with
          * the previous pass's BR tile rendering! */
         advk_cs_emit_thread_control(cs, CP_SET_THREAD_BV, false);
         advk_cs_emit_bv_br_offset(cs, 2u);
         advk_cs_emit_bv_br_op(cs, PIPE_BV_WAIT_FOR_BR);
      }

      /* Emit RM6_BIN_VISIBILITY BEFORE binning-pass context registers so KGSL L1
       * preemption (skipsaverestore after a prior pass's RM6_BIN_RENDER_END) can
       * never leave another context's LRZ/BIN_CNTL/RENDER_CNTL/scissor state live
       * during our binning pass! */
      advk_cs_emit_marker<CHIP>(cs, RM6_BIN_VISIBILITY, false);

      advk_emit_gmem_bin_size<CHIP>(cs, cmd, rs, rs->tile_w, rs->tile_h,
                                    /*binning_pass=*/true, /*use_hw_bin=*/true,
                                    /*bv_only=*/use_conc_bin);
      if (cmd->device->pdev->info->props.has_hw_bin_scaling) {
         advk_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
      }
      struct advk_image_view *bin_dv = rs->depth_view;
      enum a6xx_depth_format bin_dfmt = DEPTH6_NONE;
      if (!bin_dv && rs->stencil_view && rs->stencil_view->image) {
         enum pipe_format spfmt = vk_format_to_pipe_format(rs->stencil_view->vk.format);
         if (spfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT)
            bin_dv = rs->stencil_view;
         else if (spfmt == PIPE_FORMAT_S8_UINT || spfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
            bin_dfmt = DEPTH6_32;
      }
      if (bin_dv && bin_dv->image)
         bin_dfmt = fd6_pipe2depth(vk_format_to_pipe_format(bin_dv->vk.format));
      advk_cs_emit_regs(cs,
         GRAS_SC_CNTL(CHIP,
            .single_prim_mode = NO_FLUSH,
            .ccusinglecachelinesize = 2,
         ),
         A6XX_TPL1_RAS_MSAA_CNTL(.samples = MSAA_ONE),
         A6XX_TPL1_DEST_MSAA_CNTL(.samples = MSAA_ONE, .msaa_disable = true),
         GRAS_SC_RAS_MSAA_CNTL(CHIP, .samples = MSAA_ONE),
         GRAS_SC_DEST_MSAA_CNTL(CHIP, .samples = MSAA_ONE, .msaa_disable = true),
         GRAS_SC_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = false),
         SP_DITHER_CNTL(CHIP, .dword = rs->legacy_dithering ? 0x5555u : 0u),
         SP_VRS_CONFIG(CHIP),
         GRAS_VRS_CONFIG(CHIP),
         GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = bin_dfmt),
      );
      advk_emit_lrz_bind<CHIP>(cmd, cs, rs->lrz_enabled, /*flush_lrz=*/false);
      advk_cs_emit_regs(cs,
         GRAS_LRZ_CNTL(CHIP),
         SP_RENDER_CNTL(CHIP, .fs_disable = true),
         GRAS_SU_RENDER_CNTL(CHIP, .fs_disable = true),
         GRAS_SC_WINDOW_SCISSOR_TL(CHIP, .x = rx0, .y = ry0),
         GRAS_SC_WINDOW_SCISSOR_BR(CHIP, .x = rx1 - 1, .y = ry1 - 1),
         GRAS_A2D_SCISSOR_TL(CHIP, .x = rx0, .y = ry0),
         GRAS_A2D_SCISSOR_BR(CHIP, .x = rx1 - 1, .y = ry1 - 1),
      );
      if (!use_conc_bin) {
         advk_cs_emit_regs(cs,
            A6XX_RB_LRZ_CNTL(),
            RB_LRZ_CNTL2(CHIP),
            RB_RENDER_CNTL(CHIP, .fs_disable = true, .raster_mode = TYPE_TILED, .raster_direction = LR_TB),
         );
      }

      /* Program A7xx/A8xx VSC base addresses via CP_SET_PSEUDO_REG BEFORE
       * CP_SET_MODE(1) / binning (matches Turnip tu_emit_vsc<CHIP> on A7xx/A8xx). */
      advk_cs_emit_pkt7(cs, CP_SET_PSEUDO_REG, 3 * 3);
      advk_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_DRAW_BASE));
      advk_cs_emit_qw(cs, vsc_draw_va);
      advk_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_SIZE_BASE));
      advk_cs_emit_qw(cs, vsc_size_base_va);
      advk_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_PRIM_BASE));
      advk_cs_emit_qw(cs, vsc_prim_va);

      advk_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
      advk_cs_emit(cs, 1);
      advk_cs_emit_pkt7(cs, CP_SET_MODE, 1);
      advk_cs_emit(cs, 1);
      advk_cs_emit_wfi(cs);

      advk_cs_emit_regs(cs,
         A6XX_VFD_RENDER_MODE(.render_mode = BINNING_PASS),
         VSC_BIN_SIZE(CHIP, .binw = rs->tile_w, .binh = rs->tile_h),
         A6XX_VSC_EXPANDED_BIN_CNTL(.nx = nbins_x, .ny = nbins_y),
      );
      for (uint32_t p = 0; p < max_vsc_pipes; p++) {
         advk_cs_emit_regs(cs, A6XX_VSC_PIPE_CONFIG_REG(p,
            .x = vsc_pipes[p].x,
            .y = vsc_pipes[p].y,
            .w = vsc_pipes[p].w,
            .h = vsc_pipes[p].h,
         ));
      }
      advk_cs_emit_regs(cs,
         A6XX_VSC_PIPE_DATA_PRIM_STRIDE(vsc_prim_pitch),
         A6XX_VSC_PIPE_DATA_PRIM_LENGTH(vsc_prim_pitch - 64u),
         A6XX_VSC_PIPE_DATA_DRAW_STRIDE(vsc_draw_pitch),
         A6XX_VSC_PIPE_DATA_DRAW_LENGTH(vsc_draw_pitch - 64u),
         VSC_UNKNOWN_0D08(CHIP, 0),
      );

      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_VSC_BINNING_START);
      advk_cs_emit_regs(cs,
         SP_WINDOW_OFFSET(CHIP, .x = 0, .y = 0),
         A6XX_TPL1_WINDOW_OFFSET(.x = 0, .y = 0),
      );
      if (!use_conc_bin) {
         advk_cs_emit_regs(cs, A6XX_RB_WINDOW_OFFSET(.x = 0, .y = 0));
      }

      /* Replay draw_cs in BINNING mode (CP runs BINNING SDS groups: tiny IR-Next BVS!). */
      for (uint32_t e = rs->draw_cs_start_entry; e < cmd->draw_cs.entry_count; e++) {
         const struct advk_cs_entry *ent = &cmd->draw_cs.entries[e];
         if (!ent->bo || ent->size == 0)
            continue;
         advk_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
         advk_cs_emit_qw(cs, ent->bo->iova + ent->offset);
         advk_cs_emit(cs, ent->size / 4u);
      }

      advk_emit_disable_draw_states(cs);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_VSC_BINNING_END);

      /* Clean UCHE + wait for VSC visibility & size regs before reading them
       * for overflow detection and CP_REG_TO_MEM -> OC_MEM upload (Turnip A7xx/A8xx). */
      if (rs->lrz_enabled && !use_conc_bin)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_FLUSH);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_CLEAN);
      advk_cs_emit_wfi(cs);
      advk_cs_emit_wfm(cs);

      /* Record any VSC draw/prim overflow so future passes double pitch lazily. */
      uint64_t draw_ov_va = advk_global_iova(cmd->device, vsc_draw_overflow);
      uint64_t prim_ov_va = advk_global_iova(cmd->device, vsc_prim_overflow);
      for (uint32_t p = 0; p < num_vsc_pipes; p++) {
         advk_cs_emit_pkt7(cs, CP_COND_WRITE5, 8);
         advk_cs_emit(cs, CP_COND_WRITE5_0_FUNCTION(WRITE_GE) |
                          CP_COND_WRITE5_0_POLL(POLL_REGISTER) |
                          CP_COND_WRITE5_0_WRITE_MEMORY);
         advk_cs_emit_qw(cs, REG_A6XX_VSC_PIPE_DATA_DRAW_SIZE(p));
         advk_cs_emit(cs, vsc_draw_pitch - 64u);
         advk_cs_emit(cs, ~0u);
         advk_cs_emit_qw(cs, draw_ov_va);
         advk_cs_emit(cs, vsc_draw_pitch);

         advk_cs_emit_pkt7(cs, CP_COND_WRITE5, 8);
         advk_cs_emit(cs, CP_COND_WRITE5_0_FUNCTION(WRITE_GE) |
                          CP_COND_WRITE5_0_POLL(POLL_REGISTER) |
                          CP_COND_WRITE5_0_WRITE_MEMORY);
         advk_cs_emit_qw(cs, REG_A6XX_VSC_PIPE_DATA_PRIM_SIZE(p));
         advk_cs_emit(cs, vsc_prim_pitch - 64u);
         advk_cs_emit(cs, ~0u);
         advk_cs_emit_qw(cs, prim_ov_va);
         advk_cs_emit(cs, vsc_prim_pitch);
      }

      /* Dump VSC_CHANNEL_VISIBILITY[0..31] to memory for A7xx/A8xx CP_MEM_TO_OC_MEM. */
      advk_cs_emit_pkt7(cs, CP_REG_TO_MEM, 3);
      advk_cs_emit(cs, CP_REG_TO_MEM_0_REG(REG_A6XX_VSC_CHANNEL_VISIBILITY(0)) |
                       CP_REG_TO_MEM_0_CNT(32));
      advk_cs_emit_qw(cs, vsc_state_va);
      advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
      advk_cs_emit_wfm(cs);

      /* Exit binning mode cleanly (matches Turnip tu6_emit_binning_pass). */
      advk_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
      advk_cs_emit(cs, 0);
      advk_cs_emit_pkt7(cs, CP_SET_MODE, 1);
      advk_cs_emit(cs, 0);

      if (use_conc_bin) {
         /* Signal BV completion so BR can start rendering tiles. RM7_BIN_VISIBILITY_END
          * is strictly a BV-thread marker (never emit on BR!). */
         advk_cs_emit_event_bv_br<CHIP>(cs, seqno_va, FD_CACHE_FLUSH_TS,
                                        /*inc_bv=*/true, /*inc_br=*/false);
         advk_cs_emit_marker<CHIP>(cs, RM7_BIN_VISIBILITY_END, false);

         /* Switch back to BR and wait until BV finishes binning THIS pass. */
         advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, false);
         advk_cs_emit_bv_br_op(cs, PIPE_BR_WAIT_FOR_BV);
      }

      /* Program A7xx/A8xx BR pseudo-registers for CP_SET_BIN_DATA5_OFFSET and
       * load VSC visibility masks into OC memory for CP_REG_TEST(SOURCE_OC_MEM). */
      advk_cs_emit_pkt7(cs, CP_SET_PSEUDO_REG, 3 * 3);
      advk_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_DRAW_BASE));
      advk_cs_emit_qw(cs, vsc_draw_va);
      advk_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_SIZE_BASE));
      advk_cs_emit_qw(cs, vsc_size_base_va);
      advk_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_PRIM_BASE));
      advk_cs_emit_qw(cs, vsc_prim_va);

      advk_cs_emit_pkt7(cs, CP_MEM_TO_OC_MEM, 4);
      advk_cs_emit(cs, max_vsc_pipes);
      advk_cs_emit(cs, 0);
      advk_cs_emit_qw(cs, vsc_state_va);
   }

   /* Pre-build per-tile render-target/bin-size/render-cntl/LRZ IB2 once in
    * sub_cs and invoke it inside every tile after RM6_BIN_RENDER_START so
    * KGSL L1 preemption (skipsaverestore) restores 100% of pass state. */
   uint32_t tile_setup_buf[512];
   struct advk_cs tile_setup_tmp = {};
   tile_setup_tmp.device = cmd->device;
   tile_setup_tmp.start = tile_setup_buf;
   tile_setup_tmp.cur = tile_setup_buf;
   tile_setup_tmp.end = tile_setup_buf + ARRAY_SIZE(tile_setup_buf);
   advk_emit_gmem_tile_regs<CHIP>(cmd, &tile_setup_tmp, use_hw_bin);
   uint32_t tile_setup_dwords = (uint32_t)(tile_setup_tmp.cur - tile_setup_buf);
   assert(tile_setup_dwords <= ARRAY_SIZE(tile_setup_buf));
   struct advk_cs_alloc tile_setup_alloc = {};
   bool have_tile_setup_ib2 =
      tile_setup_dwords > 0 &&
      advk_cs_alloc_data(&cmd->sub_cs, tile_setup_dwords, 1, &tile_setup_alloc) == VK_SUCCESS;
   if (have_tile_setup_ib2) {
      memcpy(tile_setup_alloc.map, tile_setup_buf,
             tile_setup_dwords * sizeof(uint32_t));
   }

   /* Determine packed D24S8 vs separate depth/stencil GMEM slots (always in
    * GMEM for both full GMEM and A8XX Hybrid-Z). */
   struct advk_image_view *dv = rs->depth.iview;
   bool is_d24s8 = false;
   bool d24s8_from_stencil = false;
   if (dv && dv->image) {
      enum pipe_format dpfmt = vk_format_to_pipe_format(dv->vk.format);
      is_d24s8 = (dpfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || dpfmt == PIPE_FORMAT_Z24X8_UNORM);
   } else if (rs->stencil.iview && rs->stencil.iview->image &&
              vk_format_to_pipe_format(rs->stencil.iview->vk.format) == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
      dv = rs->stencil.iview;
      is_d24s8 = true;
      d24s8_from_stencil = true;
   }
   bool sep_stencil =
      rs->stencil.iview && rs->stencil.iview->image && !is_d24s8 &&
      (vk_format_to_pipe_format(rs->stencil.iview->vk.format) == PIPE_FORMAT_S8_UINT ||
       vk_format_to_pipe_format(rs->stencil.iview->vk.format) == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT);

   uint32_t pipes_per_row = DIV_ROUND_UP(nbins_x, tpp_x);

   /* Count non-empty draw_cs entries once for empty-tile CP_COND_REG_EXEC skipping. */
   uint32_t total_draw_ibs = 0;
   if (use_hw_bin && rs->gmem_clear_count == 0) {
      for (uint32_t e = rs->draw_cs_start_entry; e < cmd->draw_cs.entry_count; e++) {
         const struct advk_cs_entry *ent = &cmd->draw_cs.entries[e];
         if (ent->bo && ent->size > 0)
            total_draw_ibs++;
      }
   }

   for (uint32_t ty = rs->tile_y_start; ty < rs->tile_y_end; ty++) {
      bool reverse_x = use_hw_bin && (((ty - rs->tile_y_start) & 1u) != 0);
      for (uint32_t ix = 0; ix < nbins_x; ix++) {
         uint32_t tx = reverse_x ? (rs->tile_x_end - 1u - ix) : (rs->tile_x_start + ix);
         uint32_t x0 = tx * rs->tile_w;
         uint32_t y0 = ty * rs->tile_h;
         uint32_t x1 = x0 + rs->tile_w - 1;
         uint32_t y1 = y0 + rs->tile_h - 1;
         uint32_t cx0 = MAX2(x0, rx0);
         uint32_t cy0 = MAX2(y0, ry0);
         uint32_t cx1 = MIN2(x1, rx1 - 1);
         uint32_t cy1 = MIN2(y1, ry1 - 1);
         if (cx0 > cx1 || cy0 > cy1)
            continue;

         advk_cs_emit_marker<CHIP>(cs, RM6_BIN_RENDER_START, true);
         if (have_tile_setup_ib2) {
            advk_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
            advk_cs_emit_qw(cs, tile_setup_alloc.iova);
            advk_cs_emit(cs, tile_setup_dwords);
         } else {
            advk_emit_gmem_tile_regs<CHIP>(cmd, cs, use_hw_bin);
         }

         advk_cs_emit_regs(cs,
            GRAS_SC_WINDOW_SCISSOR_TL(CHIP, .x = cx0, .y = cy0),
            GRAS_SC_WINDOW_SCISSOR_BR(CHIP, .x = cx1, .y = cy1),
            GRAS_A2D_SCISSOR_TL(CHIP, .x = cx0, .y = cy0),
            GRAS_A2D_SCISSOR_BR(CHIP, .x = cx1, .y = cy1),
            A6XX_RB_WINDOW_OFFSET(.x = x0, .y = y0),
            A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = x0, .y = y0),
            SP_WINDOW_OFFSET(CHIP, .x = x0, .y = y0),
            A6XX_TPL1_WINDOW_OFFSET(.x = x0, .y = y0),
            TPL1_A2D_WINDOW_OFFSET(CHIP, .x = x0, .y = y0),
         );

         uint32_t tile_p = 0, tile_n = 0;
         if (use_hw_bin) {
            tile_p = (ty / tpp_y) * pipes_per_row + (tx / tpp_x);
            const struct advk_vsc_pipe_cfg *vp = &vsc_pipes[tile_p];
            tile_n = (ty - vp->y) * vp->w + (tx - vp->x);
            const bool abs_mask = pdev->info->props.has_abs_bin_mask;

            advk_cs_emit_wfm(cs);
            advk_cs_emit_pkt7(cs, CP_SET_MODE, 1);
            advk_cs_emit(cs, 0);

            /* A7xx/A8xx CP_SET_BIN_DATA5_OFFSET (matches Turnip tu6_emit_tile_select;
             * A6xx 7-dword CP_SET_BIN_DATA5 is invalid on A7xx/A8xx SQE!). */
            advk_cs_emit_pkt7(cs, CP_SET_BIN_DATA5_OFFSET, abs_mask ? 5 : 4);
            advk_cs_emit(cs, CP_SET_BIN_DATA5_0_VSC_SIZE(vp->w * vp->h) |
                             CP_SET_BIN_DATA5_0_VSC_N(tile_n) |
                             CP_SET_BIN_DATA5_0_VSC_MASK(1u) |
                             COND(abs_mask, CP_SET_BIN_DATA5_0_ABS_MASK(ABS_MASK)));
            if (abs_mask)
               advk_cs_emit(cs, 1u << tile_n);
            advk_cs_emit(cs, tile_p * vsc_draw_pitch);
            advk_cs_emit(cs, tile_p * 4u);
            advk_cs_emit(cs, tile_p * vsc_prim_pitch);

            advk_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
            advk_cs_emit(cs, 0);
            advk_cs_emit_pkt7(cs, CP_SET_MODE, 1);
            advk_cs_emit(cs, 0);
         } else {
            advk_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
            advk_cs_emit(cs, 1);
            advk_cs_emit_pkt7(cs, CP_SET_MODE, 1);
            advk_cs_emit(cs, 0);
         }

         /* ---- 1. GMEM Load Phase (NO WFI: HW orders resolve -> draw) ---- */
         bool emitted_load = false;
         if (!rs->hybrid_z) {
            for (uint32_t i = 0; i < rs->color_count; i++) {
               if (rs->color[i].iview && rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
                  advk_emit_gmem_blit_event<CHIP>(
                     cmd, cs, rs->color[i].iview, false, rs->color[i].gmem_offset,
                     i, BLIT_EVENT_LOAD, 0, NULL, cx0, cy0, cx1, cy1);
                  emitted_load = true;
               }
            }
         }
         if (dv) {
            bool has_packed_s =
               is_d24s8 &&
               (vk_format_to_pipe_format(dv->vk.format) == PIPE_FORMAT_Z24_UNORM_S8_UINT);
            bool load_d = d24s8_from_stencil ||
                          rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_LOAD;
            bool load_s = has_packed_s &&
                          (!rs->stencil.iview ||
                           rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_LOAD);
            if (load_d || load_s) {
               advk_emit_gmem_blit_event<CHIP>(
                  cmd, cs, dv, false, rs->depth.gmem_offset,
                  0x8, BLIT_EVENT_LOAD, 0, NULL, cx0, cy0, cx1, cy1);
               emitted_load = true;
            }
         }
         if (sep_stencil && rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
            advk_emit_gmem_blit_event<CHIP>(
               cmd, cs, rs->stencil.iview,
               rs->stencil.iview->image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT,
               rs->stencil.gmem_offset, 0x9, BLIT_EVENT_LOAD, 0, NULL, cx0, cy0, cx1, cy1);
            emitted_load = true;
         }
         if (emitted_load)
            advk_cs_emit_raw_event(cs, CCU_END_RESOLVE_GROUP);

         /* ---- 2. GMEM Clear Phase (NO WFI for GMEM-only; flush BLIT->Color CCU for Hybrid-Z) ---- */
         bool emitted_clear = false;
         bool cleared_sysmem_color = false;
         for (uint32_t i = 0; i < rs->color_count; i++) {
            if (rs->color[i].iview && rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
               advk_emit_gmem_blit_event<CHIP>(
                  cmd, cs, rs->color[i].iview, false, rs->color[i].gmem_offset,
                  i, BLIT_EVENT_CLEAR, 0xf, &rs->color[i].clear_value,
                  cx0, cy0, cx1, cy1, rs->hybrid_z);
               emitted_clear = true;
               if (rs->hybrid_z)
                  cleared_sysmem_color = true;
            }
         }
         if (dv) {
            bool clear_d = !d24s8_from_stencil && rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
            bool clear_s = is_d24s8 && rs->stencil.iview &&
                           rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
            if (clear_d || clear_s) {
               VkClearValue ds_val = {};
               ds_val.depthStencil.depth = clear_d ? rs->depth.clear_value.depthStencil.depth : 0.0f;
               ds_val.depthStencil.stencil = clear_s ? rs->stencil.clear_value.depthStencil.stencil : 0u;
               uint32_t cmask = is_d24s8 ? ((clear_d ? 0x1u : 0u) | (clear_s ? 0x2u : 0u)) : 0xfu;
               advk_emit_gmem_blit_event<CHIP>(
                  cmd, cs, dv, false, rs->depth.gmem_offset,
                  0x8, BLIT_EVENT_CLEAR, cmask, &ds_val, cx0, cy0, cx1, cy1);
               emitted_clear = true;
            }
         }
         if (sep_stencil && rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            advk_emit_gmem_blit_event<CHIP>(
               cmd, cs, rs->stencil.iview,
               rs->stencil.iview->image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT,
               rs->stencil.gmem_offset, 0x9, BLIT_EVENT_CLEAR, 0xf,
               &rs->stencil.clear_value, cx0, cy0, cx1, cy1);
            emitted_clear = true;
         }
         if (emitted_clear) {
            advk_cs_emit_raw_event(cs, CCU_END_RESOLVE_GROUP);
            if (cleared_sysmem_color) {
               /* Generic Sysmem color clears write through the BLIT cache,
                * bypassing Color CCU. Clean BLIT cache + invalidate Color CCU
                * + WFI so Hybrid-Z draws rendering color through Color CCU
                * never race with or read stale cache lines over cleared data. */
               advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_BLIT_CACHE);
               advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
               advk_cs_emit_wfi(cs);
            }
         }

         /* ---- 3. Replay Recorded Draws (skip empty tiles via HW IB2 skip + OC_MEM) ---- */
         if (use_hw_bin) {
            advk_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
            advk_cs_emit(cs, 1);
            advk_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_LOCAL, 1);
            advk_cs_emit(cs, 1);
         }
         if (use_hw_bin && rs->gmem_clear_count == 0 && total_draw_ibs > 0) {
            if (advk_cs_ensure(cs, 5u + 4u * total_draw_ibs)) {
               advk_cs_emit_pkt7(cs, CP_REG_TEST, 1);
               advk_cs_emit(cs, A6XX_CP_REG_TEST_0_OC_MEM_OFFSET(tile_p) |
                                A6XX_CP_REG_TEST_0_SOURCE(SOURCE_OC_MEM) |
                                A6XX_CP_REG_TEST_0_BIT(tile_n) |
                                A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME);
               advk_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 2);
               advk_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST));
               advk_cs_emit(cs, PRED_TEST_CP_COND_REG_EXEC_1_DWORDS(4u * total_draw_ibs));
               for (uint32_t e = rs->draw_cs_start_entry; e < cmd->draw_cs.entry_count; e++) {
                  const struct advk_cs_entry *ent = &cmd->draw_cs.entries[e];
                  if (!ent->bo || ent->size == 0)
                     continue;
                  advk_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
                  advk_cs_emit_qw(cs, ent->bo->iova + ent->offset);
                  advk_cs_emit(cs, ent->size / 4u);
               }
            }
         } else {
            uint32_t cur_entry = rs->draw_cs_start_entry;
            for (uint32_t c = 0; c < rs->gmem_clear_count; c++) {
               const struct advk_gmem_clear_op *cop = &rs->gmem_clears[c];
               for (uint32_t e = cur_entry; e < cop->draw_cs_end_entry; e++) {
                  const struct advk_cs_entry *ent = &cmd->draw_cs.entries[e];
                  if (!ent->bo || ent->size == 0)
                     continue;
                  advk_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
                  advk_cs_emit_qw(cs, ent->bo->iova + ent->offset);
                  advk_cs_emit(cs, ent->size / 4u);
               }
               cur_entry = cop->draw_cs_end_entry;

               int32_t rx_a = MAX2(cop->rect.offset.x, (int32_t)cx0);
               int32_t ry_a = MAX2(cop->rect.offset.y, (int32_t)cy0);
               int32_t rx_b = MIN2(cop->rect.offset.x + (int32_t)cop->rect.extent.width - 1, (int32_t)cx1);
               int32_t ry_b = MIN2(cop->rect.offset.y + (int32_t)cop->rect.extent.height - 1, (int32_t)cy1);
               if (rx_a <= rx_b && ry_a <= ry_b) {
                  advk_cs_emit_wfi(cs);
                  advk_emit_gmem_clear_op<CHIP>(
                     cmd, cs, cop, (uint32_t)rx_a, (uint32_t)ry_a, (uint32_t)rx_b, (uint32_t)ry_b);
               }
            }
            for (uint32_t e = cur_entry; e < cmd->draw_cs.entry_count; e++) {
               const struct advk_cs_entry *ent = &cmd->draw_cs.entries[e];
               if (!ent->bo || ent->size == 0)
                  continue;
               advk_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
               advk_cs_emit_qw(cs, ent->bo->iova + ent->offset);
               advk_cs_emit(cs, ent->size / 4u);
            }
         }

         if (use_hw_bin) {
            advk_cs_emit_marker<CHIP>(cs, RM6_BIN_END_OF_DRAWS, true);
         }
         if (rs->draw_cs_uses_sds) {
            advk_emit_disable_draw_states(cs);
         }
         if (use_hw_bin) {
            advk_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_LOCAL, 1);
            advk_cs_emit(cs, 0);
            advk_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
            advk_cs_emit(cs, 0);
         }

         /* ---- 4. GMEM Store Phase (wait for resolve completion before next tile!) ---- */
         advk_cs_emit_marker<CHIP>(cs, RM6_BIN_RESOLVE, true);
         bool emitted_store = false;
         if (!rs->hybrid_z) {
            for (uint32_t i = 0; i < rs->color_count; i++) {
               if (rs->color[i].iview && rs->color[i].store_op == VK_ATTACHMENT_STORE_OP_STORE) {
                  advk_emit_gmem_blit_event<CHIP>(
                     cmd, cs, rs->color[i].iview, false, rs->color[i].gmem_offset,
                     i, BLIT_EVENT_STORE, 0, NULL, cx0, cy0, cx1, cy1);
                  emitted_store = true;
               }
            }
         }
         if (dv) {
            bool store_d = !d24s8_from_stencil && rs->depth.store_op == VK_ATTACHMENT_STORE_OP_STORE;
            bool store_s = is_d24s8 && rs->stencil.iview &&
                           rs->stencil.store_op == VK_ATTACHMENT_STORE_OP_STORE;
            if (store_d || store_s) {
               advk_emit_gmem_blit_event<CHIP>(
                  cmd, cs, dv, false, rs->depth.gmem_offset,
                  0x8, BLIT_EVENT_STORE, 0, NULL, cx0, cy0, cx1, cy1);
               emitted_store = true;
            }
         }
         if (sep_stencil && rs->stencil.store_op == VK_ATTACHMENT_STORE_OP_STORE) {
            advk_emit_gmem_blit_event<CHIP>(
               cmd, cs, rs->stencil.iview,
               rs->stencil.iview->image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT,
               rs->stencil.gmem_offset, 0x9, BLIT_EVENT_STORE, 0, NULL, cx0, cy0, cx1, cy1);
            emitted_store = true;
         }
         if (emitted_store)
            advk_cs_emit_raw_event(cs, CCU_END_RESOLVE_GROUP);
         /* Wait for tile stores / draws to retire before the next tile's
          * RB_WINDOW_OFFSET + load/clear overwrites the same GMEM SRAM! */
         advk_cs_emit_wfi(cs);
         advk_cs_emit_marker<CHIP>(cs, RM6_BIN_RENDER_END, false);
      }
   }

   if (rs->hybrid_z) {
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
      advk_emit_set_bin_preamble(cs, cmd->device, /*hybrid_z=*/false);
   }

   /* Signal BR completion for concurrent binning so BV can safely recycle
    * this pass's VSC BO slot after all tiles' draws & resolves have retired. */
   if (use_conc_bin) {
      advk_cs_emit_event_bv_br<CHIP>(cs, seqno_va, FD_RB_DONE,
                                     /*inc_bv=*/false, /*inc_br=*/true);
   }

   /* Flush LRZ at pass end and defer CCU/UCHE/blit cache clean+invalidate
    * lazily to the next barrier, CCU switch, A2D transfer, or EndCommandBuffer
    * (eliminates redundant per-pass WFI stalls!). */
   advk_emit_lrz_flush_end<CHIP>(cmd, cs);
   cmd->need_cache_flush = true;
   cmd->pending_flushes |=
      ADVK_FLUSH_BLIT_CACHE | ADVK_FLUSH_UCHE |
      ADVK_INV_UCHE | ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
}

/* Batched hardware-UBWC A2D load-op clears for Sysmem render passes:
 * issues a single flush_before and single flush_after across all color/depth/stencil
 * attachments in the render pass. */
static bool
advk_sysmem_emit_load_clears(struct advk_cmd_buffer *cmd, bool init_dont_care_ubwc)
{
   struct advk_render_state *rs = &cmd->render;
   bool flushed_before = false;
   bool did_color = false;
   bool did_depth = false;

   if (cmd->cond_render_active) {
      advk_cs_emit_pkt7(&cmd->cs, CP_DRAW_PRED_ENABLE_LOCAL, 1);
      advk_cs_emit(&cmd->cs, 0);
   }

   auto ensure_before = [&]() {
      if (!flushed_before) {
         advk_a2d_flush_before_cmd(cmd);
         flushed_before = true;
      }
   };

   for (uint32_t i = 0; i < rs->color_count; i++) {
      struct advk_image_view *iv = rs->color[i].iview;
      if (!iv || !iv->image)
         continue;
      if (rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         ensure_before();
         advk_a2d_clear_color_iview(cmd, iv, &rs->color[i].clear_value.color,
                                    &rs->render_area, false, rs->view_mask);
         did_color = true;
      } else if (init_dont_care_ubwc &&
                 rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
                 iv->image->ubwc_enabled &&
                 iv->image->ubwc_needs_init) {
         advk_init_ubwc_flag_buffer(cmd, iv->image,
                                    iv->vk.base_array_layer,
                                    iv->vk.layer_count);
         iv->image->ubwc_needs_init = false;
      }
   }

   struct advk_image_view *cleared_ds = NULL;
   if (rs->depth.iview && rs->depth.iview->image) {
      struct advk_image_view *dv = rs->depth.iview;
      bool clear_d = (rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
      bool same_s = (rs->stencil.iview == dv);
      bool explicit_clear_s = same_s && (rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
      enum pipe_format dpfmt = vk_format_to_pipe_format(dv->vk.format);
      bool is_d24s8 = (dpfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || dpfmt == PIPE_FORMAT_Z24X8_UNORM);
      bool stencil_preserved = (dpfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT) &&
                               (!same_s || rs->stencil.load_op != VK_ATTACHMENT_LOAD_OP_DONT_CARE);
      bool clear_s = explicit_clear_s || (clear_d && is_d24s8 && !stencil_preserved);
      uint32_t sval = explicit_clear_s ? rs->stencil.clear_value.depthStencil.stencil : 0u;
      if (clear_d || clear_s) {
         ensure_before();
         advk_a2d_clear_depth_iview(cmd, dv,
                                    rs->depth.clear_value.depthStencil.depth, sval,
                                    clear_d, clear_s, &rs->render_area, false, rs->view_mask);
         did_depth = true;
         cleared_ds = dv;
      } else if (init_dont_care_ubwc &&
                 rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
                 dv->image->ubwc_enabled &&
                 dv->image->ubwc_needs_init) {
         advk_init_ubwc_flag_buffer(cmd, dv->image,
                                    dv->vk.base_array_layer,
                                    dv->vk.layer_count);
         dv->image->ubwc_needs_init = false;
      }
   }
   if (rs->stencil.iview && rs->stencil.iview->image && rs->stencil.iview != cleared_ds &&
       rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      ensure_before();
      advk_a2d_clear_depth_iview(cmd, rs->stencil.iview, 0.0f,
                                 rs->stencil.clear_value.depthStencil.stencil,
                                 false, true, &rs->render_area, false, rs->view_mask);
      did_depth = true;
   }

   bool did_a2d = did_color || did_depth;
   if (did_a2d)
      advk_a2d_flush_after_clear_cmd(cmd, did_color, did_depth);
   if (cmd->cond_render_active) {
      advk_cs_emit_pkt7(&cmd->cs, CP_DRAW_PRED_ENABLE_LOCAL, 1);
      advk_cs_emit(&cmd->cs, 1);
   }
   return did_a2d;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                       const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);

   struct advk_render_state *rs = &cmd->render;
   bool prior_work = cmd->need_cache_flush || (cmd->pending_flushes != 0);
   memset(rs, 0, sizeof(*rs));
   rs->active = true;
   rs->had_prior_work = prior_work;
   rs->render_area = pRenderingInfo->renderArea;
   rs->view_mask = pRenderingInfo->viewMask;
   rs->legacy_dithering =
      (pRenderingInfo->flags & VK_RENDERING_ENABLE_LEGACY_DITHERING_BIT_EXT) != 0;
   rs->suspending =
      (pRenderingInfo->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
   rs->custom_resolve_pass =
      (pRenderingInfo->flags & VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT) != 0;
   rs->in_custom_resolve = false;
   rs->layer_count = MAX2(pRenderingInfo->layerCount, 1u);
   if (rs->view_mask)
      rs->layer_count = MAX2(rs->layer_count, (uint32_t)util_last_bit(rs->view_mask));
   rs->samples = 1;
   rs->color_count = MIN2(pRenderingInfo->colorAttachmentCount, (uint32_t)ADVK_MAX_RTS);

   for (uint32_t i = 0; i < rs->color_count; i++) {
      const VkRenderingAttachmentInfo *att = &pRenderingInfo->pColorAttachments[i];
      VK_FROM_HANDLE(advk_image_view, iview, att->imageView);
      VK_FROM_HANDLE(advk_image_view, riview, att->resolveImageView);
      if (iview && iview->image && iview->image->vk.samples > rs->samples)
         rs->samples = iview->image->vk.samples;
      rs->color_views[i] = iview;
      rs->color_formats[i] = iview ? iview->vk.format : VK_FORMAT_UNDEFINED;
      rs->color[i] = (struct advk_render_attachment){
         .iview = iview,
         .resolve_iview = (att->resolveMode != VK_RESOLVE_MODE_NONE) ? riview : NULL,
         .resolve_mode = att->resolveMode,
         .load_op = att->loadOp,
         .store_op = att->storeOp,
         .clear_value = att->clearValue,
      };
   }

   if (pRenderingInfo->pDepthAttachment && pRenderingInfo->pDepthAttachment->imageView) {
      const VkRenderingAttachmentInfo *da = pRenderingInfo->pDepthAttachment;
      VK_FROM_HANDLE(advk_image_view, dv, da->imageView);
      VK_FROM_HANDLE(advk_image_view, rdv, da->resolveImageView);
      if (dv && dv->image && dv->image->vk.samples > rs->samples)
         rs->samples = dv->image->vk.samples;
      rs->depth_view = dv;
      rs->depth_format = dv->vk.format;
      rs->depth = (struct advk_render_attachment){
         .iview = dv,
         .resolve_iview = (da->resolveMode != VK_RESOLVE_MODE_NONE) ? rdv : NULL,
         .resolve_mode = da->resolveMode,
         .load_op = da->loadOp,
         .store_op = da->storeOp,
         .clear_value = da->clearValue,
      };
   }

   if (pRenderingInfo->pStencilAttachment && pRenderingInfo->pStencilAttachment->imageView) {
      const VkRenderingAttachmentInfo *sa = pRenderingInfo->pStencilAttachment;
      VK_FROM_HANDLE(advk_image_view, sv, sa->imageView);
      VK_FROM_HANDLE(advk_image_view, rsv, sa->resolveImageView);
      if (sv && sv->image && sv->image->vk.samples > rs->samples)
         rs->samples = sv->image->vk.samples;
      rs->stencil_view = sv;
      rs->stencil_format = sv->vk.format;
      rs->stencil = (struct advk_render_attachment){
         .iview = sv,
         .resolve_iview = (sa->resolveMode != VK_RESOLVE_MODE_NONE) ? rsv : NULL,
         .resolve_mode = sa->resolveMode,
         .load_op = sa->loadOp,
         .store_op = sa->storeOp,
         .clear_value = sa->clearValue,
      };
   }

   /* Capture optional attachment fragment shading rate view. */
   const VkRenderingFragmentShadingRateAttachmentInfoKHR *fsr_att =
      vk_find_struct_const(pRenderingInfo->pNext,
                           RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR);
   if (fsr_att && fsr_att->imageView) {
      rs->fsr_view = advk_image_view_from_handle(fsr_att->imageView);
      rs->fsr_texel_size = fsr_att->shadingRateAttachmentTexelSize;
   }

   /* Reset dynamic local-read attachment locations to identity on BeginRendering
    * (per Vulkan 1.4 spec, vkCmdBeginRendering resets attachment location/input
    * mappings; vkCmdBindPipeline never modifies them). */
   const VkRenderingAttachmentLocationInfoKHR default_cal = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = ADVK_MAX_RTS,
      .pColorAttachmentLocations = NULL,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &default_cal);

   rs->use_gmem = (cmd->active_external_queries == 0) &&
                  advk_setup_gmem_tiling(cmd, pRenderingInfo);
   rs->lrz_enabled = advk_render_lrz_eligible(cmd, pRenderingInfo);
   rs->lrz_valid = rs->lrz_enabled;
   rs->lrz_dir = ADVK_LRZ_DIR_UNKNOWN;

   uint32_t nbins_x = rs->use_gmem ? (rs->tile_x_end - rs->tile_x_start) : 0u;
   uint32_t nbins_y = rs->use_gmem ? (rs->tile_y_end - rs->tile_y_start) : 0u;
   rs->can_hw_bin =
      rs->use_gmem &&
      !(cmd->device->instance->debug_flags & ADVK_DEBUG_NOBIN) &&
      (nbins_x * nbins_y >= 2u) &&
      (rs->tile_x_start == 0) && (rs->tile_y_start == 0);
   rs->draw_cs_uses_sds = rs->can_hw_bin;

   if (cmd->device->instance->debug_flags & ADVK_DEBUG_CS) {
      struct advk_image_view *c0 = (rs->color_count > 0) ? rs->color_views[0] : NULL;
      mesa_logi("[ADVK:CS] BeginRendering mode=%s%s%s%s tile=%ux%u (%ux%u tiles) area=(%d,%d %ux%u) colors=%u c0(fmt=%d tile=%u ubwc=%u pitch=%u ld=%u st=%u) depth=%d(ubwc=%u ld=%u st=%u) stencil=%d",
                rs->use_gmem ? "GMEM" : "SYSMEM",
                rs->hybrid_z ? "+HYBZ" : "",
                rs->can_hw_bin ? "+BIN" : "",
                rs->lrz_enabled ? "+LRZ" : "",
                rs->tile_w, rs->tile_h,
                nbins_x, nbins_y,
                pRenderingInfo->renderArea.offset.x, pRenderingInfo->renderArea.offset.y,
                pRenderingInfo->renderArea.extent.width, pRenderingInfo->renderArea.extent.height,
                rs->color_count,
                c0 ? (int)c0->vk.format : -1,
                c0 && c0->image ? (unsigned)fdl_tile_mode(&c0->image->layout[0], c0->vk.base_mip_level) : 0u,
                c0 && c0->image ? (unsigned)c0->image->ubwc_enabled : 0u,
                c0 && c0->image ? fdl_pitch(&c0->image->layout[0], c0->vk.base_mip_level) : 0u,
                rs->color_count > 0 ? (unsigned)rs->color[0].load_op : 0u,
                rs->color_count > 0 ? (unsigned)rs->color[0].store_op : 0u,
                rs->depth_view != NULL,
                rs->depth_view && rs->depth_view->image ? (unsigned)rs->depth_view->image->ubwc_enabled : 0u,
                (unsigned)rs->depth.load_op, (unsigned)rs->depth.store_op,
                rs->stencil_view != NULL);
   }

   bool resuming = (pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT) != 0;

   /* Materialize deferred UBWC flag initialization if an attachment is loaded
    * or partially rendered; full-image clear overwrites UBWC flags cleanly. */
   for (uint32_t i = 0; i < rs->color_count; i++) {
      struct advk_image_view *iv = rs->color[i].iview;
      if (iv && iv->image && iv->image->ubwc_needs_init) {
         bool full_clear =
            !resuming &&
            (rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) &&
            (rs->render_area.offset.x == 0 && rs->render_area.offset.y == 0 &&
             rs->render_area.extent.width == iv->image->vk.extent.width &&
             rs->render_area.extent.height == iv->image->vk.extent.height);
         if (!full_clear) {
            advk_init_ubwc_flag_buffer(cmd, iv->image, 0, iv->image->vk.array_layers);
            uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
            if (cmd->device->pdev->chip >= A8XX)
               advk_cs_emit_event<A8XX>(&cmd->cs, seqno_va, FD_CACHE_INVALIDATE);
            else
               advk_cs_emit_event<A7XX>(&cmd->cs, seqno_va, FD_CACHE_INVALIDATE);
            advk_cs_emit_wfi(&cmd->cs);
         }
         iv->image->ubwc_needs_init = false;
      }
   }
   if (rs->depth.iview && rs->depth.iview->image && rs->depth.iview->image->ubwc_needs_init) {
      struct advk_image *dimg = rs->depth.iview->image;
      bool full_clear =
         !resuming &&
         (rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) &&
         (rs->render_area.offset.x == 0 && rs->render_area.offset.y == 0 &&
          rs->render_area.extent.width == dimg->vk.extent.width &&
          rs->render_area.extent.height == dimg->vk.extent.height);
      if (!full_clear) {
         advk_init_ubwc_flag_buffer(cmd, dimg, 0, dimg->vk.array_layers);
         uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
         if (cmd->device->pdev->chip >= A8XX)
            advk_cs_emit_event<A8XX>(&cmd->cs, seqno_va, FD_CACHE_INVALIDATE);
         else
            advk_cs_emit_event<A7XX>(&cmd->cs, seqno_va, FD_CACHE_INVALIDATE);
         advk_cs_emit_wfi(&cmd->cs);
      }
      dimg->ubwc_needs_init = false;
   }

   if (rs->use_gmem) {
      advk_cs_end_entry(&cmd->draw_cs);
      rs->draw_cs_start_entry = cmd->draw_cs.entry_count;
   } else {
      bool did_clear = resuming ? false : advk_sysmem_emit_load_clears(cmd, true);
      ADVK_CALLX(cmd->device, advk_emit_sysmem_render_targets)(cmd, did_clear);
   }

   cmd->graphics_pipeline_dirty = true;
   cmd->graphics_desc.dirty = true;
   cmd->last_gfx_desc_valid = false;
   cmd->vfd_offsets_valid = false;
   cmd->last_vs_dp_valid = false;
   cmd->last_vs_dp_ubo_idx = -1;
   cmd->last_cb_mrt_count = ADVK_MAX_RTS;
   cmd->graphics_push_dirty = true;
   cmd->gfx_push_dirty_dwords = ~0ull;
   cmd->vfd_dirty = true;
   cmd->index_type_dirty = true;
   vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
}

template <chip CHIP>
static void
advk_emit_end_rendering_hw(struct advk_cmd_buffer *cmd, bool lazy = false)
{
   struct advk_cs *cs = &cmd->cs;
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   advk_emit_lrz_flush_end<CHIP>(cmd, cs);
   if (lazy) {
      cmd->need_cache_flush = true;
      cmd->pending_flushes |=
         ADVK_FLUSH_CCU_COLOR | ADVK_FLUSH_CCU_DEPTH | ADVK_FLUSH_UCHE |
         ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH | ADVK_INV_UCHE;
      return;
   }
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_DEPTH);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_CLEAN);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_INVALIDATE);
   advk_cs_emit_wfi(cs);
   cmd->pending_flushes = 0;
   cmd->need_cache_flush = false;
}

static void
advk_replay_gmem_as_sysmem(struct advk_cmd_buffer *cmd)
{
   struct advk_cs *cs = &cmd->cs;
   struct advk_render_state *rs = &cmd->render;

   advk_cs_end_entry(&cmd->draw_cs);
   rs->use_gmem = false;
   rs->hybrid_z = false;

   bool did_clear = advk_sysmem_emit_load_clears(cmd, true);
   ADVK_CALLX(cmd->device, advk_emit_sysmem_render_targets)(cmd, did_clear);

   uint32_t cur_entry = rs->draw_cs_start_entry;
   for (uint32_t c = 0; c < rs->gmem_clear_count; c++) {
      const struct advk_gmem_clear_op *cop = &rs->gmem_clears[c];
      for (uint32_t e = cur_entry; e < cop->draw_cs_end_entry; e++) {
         const struct advk_cs_entry *ent = &cmd->draw_cs.entries[e];
         if (!ent->bo || ent->size == 0)
            continue;
         advk_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
         advk_cs_emit_qw(cs, ent->bo->iova + ent->offset);
         advk_cs_emit(cs, ent->size / 4u);
      }
      cur_entry = cop->draw_cs_end_entry;

      VkClearAttachment att = {
         .aspectMask = cop->aspect_mask,
         .colorAttachment = cop->color_attachment,
         .clearValue = cop->clear_value,
      };
      VkClearRect rect = {
         .rect = cop->rect,
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      advk_CmdClearAttachments(advk_cmd_buffer_to_handle(cmd), 1, &att, 1, &rect);
   }
   for (uint32_t e = cur_entry; e < cmd->draw_cs.entry_count; e++) {
      const struct advk_cs_entry *ent = &cmd->draw_cs.entries[e];
      if (!ent->bo || ent->size == 0)
         continue;
      advk_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
      advk_cs_emit_qw(cs, ent->bo->iova + ent->offset);
      advk_cs_emit(cs, ent->size / 4u);
   }

   if (rs->draw_cs_uses_sds)
      advk_emit_disable_draw_states(cs);

   bool lazy_end =
      (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) && !rs->suspending;
   ADVK_CALLX(cmd->device, advk_emit_end_rendering_hw)(cmd, lazy_end);
}

static void
advk_emit_end_rendering_resolves(struct advk_cmd_buffer *cmd)
{
   struct advk_render_state *rs = &cmd->render;
   bool did_resolve = false;
   bool flushed_before = false;
   auto ensure_before = [&]() {
      if (!flushed_before) {
         advk_a2d_flush_before_cmd(cmd);
         flushed_before = true;
      }
   };

   for (uint32_t i = 0; i < rs->color_count; i++) {
      if (rs->color[i].iview && rs->color[i].resolve_iview &&
          rs->color[i].resolve_mode != VK_RESOLVE_MODE_NONE &&
          rs->color[i].resolve_mode != VK_RESOLVE_MODE_CUSTOM_BIT_EXT) {
         ensure_before();
         advk_a2d_resolve_iview(cmd, rs->color[i].iview, rs->color[i].resolve_iview,
                                rs->color[i].resolve_mode, VK_IMAGE_ASPECT_COLOR_BIT,
                                &rs->render_area, rs->view_mask, false);
         did_resolve = true;
      }
   }

   bool d_res = rs->depth.iview && rs->depth.resolve_iview &&
                rs->depth.resolve_mode != VK_RESOLVE_MODE_NONE &&
                rs->depth.resolve_mode != VK_RESOLVE_MODE_CUSTOM_BIT_EXT;
   bool s_res = rs->stencil.iview && rs->stencil.resolve_iview &&
                rs->stencil.resolve_mode != VK_RESOLVE_MODE_NONE &&
                rs->stencil.resolve_mode != VK_RESOLVE_MODE_CUSTOM_BIT_EXT;
   if (d_res && s_res &&
       rs->depth.iview == rs->stencil.iview &&
       rs->depth.resolve_iview == rs->stencil.resolve_iview) {
      ensure_before();
      advk_a2d_resolve_iview(cmd, rs->depth.iview, rs->depth.resolve_iview,
                             rs->depth.resolve_mode,
                             VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                             &rs->render_area, rs->view_mask, false);
      did_resolve = true;
   } else {
      if (d_res) {
         ensure_before();
         advk_a2d_resolve_iview(cmd, rs->depth.iview, rs->depth.resolve_iview,
                                rs->depth.resolve_mode, VK_IMAGE_ASPECT_DEPTH_BIT,
                                &rs->render_area, rs->view_mask, false);
         did_resolve = true;
      }
      if (s_res) {
         ensure_before();
         advk_a2d_resolve_iview(cmd, rs->stencil.iview, rs->stencil.resolve_iview,
                                rs->stencil.resolve_mode, VK_IMAGE_ASPECT_STENCIL_BIT,
                                &rs->render_area, rs->view_mask, false);
         did_resolve = true;
      }
   }

   if (did_resolve)
      advk_a2d_flush_after_cmd(cmd);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBeginCustomResolveEXT(
   VkCommandBuffer commandBuffer,
   const VkBeginCustomResolveInfoEXT *pBeginCustomResolveInfo)
{
   (void)pBeginCustomResolveInfo;
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   struct advk_render_state *rs = &cmd->render;
   if (!rs->active)
      return;

   /* Flush and invalidate MSAA color/depth CCU & UCHE so custom resolve shaders
    * sampling the MSAA attachments see all prior writes coherently. */
   ADVK_CALLX(cmd->device, advk_emit_end_rendering_hw)(cmd, false);

   for (uint32_t i = 0; i < rs->color_count; i++) {
      struct advk_image_view *rv = rs->color[i].resolve_iview;
      rs->color_views[i] = rv;
      rs->color_formats[i] = rv ? rv->vk.format : VK_FORMAT_UNDEFINED;
      rs->color[i].iview = rv;
   }
   rs->depth_view = rs->depth.resolve_iview;
   rs->depth_format = rs->depth_view ? rs->depth_view->vk.format : VK_FORMAT_UNDEFINED;
   rs->depth.iview = rs->depth_view;

   rs->stencil_view = rs->stencil.resolve_iview;
   rs->stencil_format = rs->stencil_view ? rs->stencil_view->vk.format : VK_FORMAT_UNDEFINED;
   rs->stencil.iview = rs->stencil_view;

   rs->samples = 1;
   rs->in_custom_resolve = true;
   rs->lrz_enabled = false;
   rs->lrz_valid = false;

   ADVK_CALLX(cmd->device, advk_emit_sysmem_render_targets)(cmd, true);

   cmd->graphics_pipeline_dirty = true;
   cmd->vfd_dirty = true;
   vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdEndRendering2EXT(VkCommandBuffer commandBuffer,
                         const VkRenderingEndInfoEXT *pRenderingEndInfo)
{
   (void)pRenderingEndInfo;
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   struct advk_render_state *rs = &cmd->render;
   bool has_draws = (rs->draw_cs_start_entry != cmd->draw_cs.entry_count) ||
                    (cmd->draw_cs.cur != cmd->draw_cs.start);

   /* Auto-Sysmem heuristic tuned for A8xx's large Sysmem CCU (768 KB Color +
    * 1.5 MB Depth + UBWC + 128 KB VPC attr buf):
    * 1) Multi-tile pass cannot use HW binning (avoids un-binned replay hangs);
    * 2) Low-draw fullscreen/filter passes (<= 4 draws, <= 4096 prims, no blend):
    *    avoid CCU switch + GMEM load/store/binning overhead;
    * 3) Non-transient multi-tile passes (every attachment LOAD+STORE) with
    *    moderate draw counts (0 DRAM savings from GMEM);
    * 4) Very high tile count (>= 12 tiles, e.g. 1984x3172 = 20 tiles) with
    *    heavy geometry (>= 50k prims) or low draw count (<= 8): serial binning
    *    + 20x tile replay loses heavily to direct A8xx Sysmem CCU. */
   bool auto_sysmem = false;
   if (rs->use_gmem && !rs->force_sysmem && has_draws &&
       !(cmd->device->instance->debug_flags & ADVK_DEBUG_GMEM)) {
      uint32_t nbins = (rs->tile_x_end - rs->tile_x_start) *
                       (rs->tile_y_end - rs->tile_y_start);
      bool all_load_store = true;
      bool has_transient = false;
      bool has_resolve = false;
      for (uint32_t i = 0; i < rs->color_count; i++) {
         if (rs->color[i].iview) {
            if (rs->color[i].load_op != VK_ATTACHMENT_LOAD_OP_LOAD ||
                rs->color[i].store_op != VK_ATTACHMENT_STORE_OP_STORE)
               all_load_store = false;
            if (rs->color[i].store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
               has_transient = true;
            if (rs->color[i].resolve_iview &&
                rs->color[i].resolve_mode != VK_RESOLVE_MODE_NONE)
               has_resolve = true;
         }
      }
      if (rs->depth.iview) {
         if (rs->depth.load_op != VK_ATTACHMENT_LOAD_OP_LOAD ||
             rs->depth.store_op != VK_ATTACHMENT_STORE_OP_STORE)
            all_load_store = false;
         if (rs->depth.store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
            has_transient = true;
         if (rs->depth.resolve_iview &&
             rs->depth.resolve_mode != VK_RESOLVE_MODE_NONE)
            has_resolve = true;
      }

      if (nbins >= 2 && !rs->can_hw_bin) {
         auto_sysmem = true;
      } else if (!rs->any_blend && rs->gmem_clear_count == 0 &&
                 rs->vsc_draw_count > 0 && rs->vsc_draw_count <= 4 &&
                 rs->vsc_prim_count <= 4096) {
         auto_sysmem = true;
      } else if (nbins >= 2 && all_load_store &&
                 rs->gmem_clear_count == 0 &&
                 rs->vsc_draw_count <= 16 && rs->vsc_prim_count <= 16384) {
         auto_sysmem = true;
      } else if (nbins >= 12 && rs->gmem_clear_count == 0 &&
                 ((!has_transient && !has_resolve) ||
                  rs->vsc_prim_count >= 50000 || rs->vsc_draw_count <= 8)) {
         auto_sysmem = true;
      }
   }

   if (rs->use_gmem && (rs->force_sysmem || auto_sysmem)) {
      advk_replay_gmem_as_sysmem(cmd);
   } else if (rs->use_gmem && !has_draws && rs->gmem_clear_count == 0) {
      /* Zero-draw render pass: bypass GMEM tiling and clear directly into
       * Sysmem/UBWC via hardware A2D solid-color blit. */
      bool did_clear = false;
      bool flushed_before = false;
      auto ensure_before = [&]() {
         if (!flushed_before) {
            advk_a2d_flush_before_cmd(cmd);
            flushed_before = true;
         }
      };
      for (uint32_t i = 0; i < rs->color_count; i++) {
         if (rs->color[i].iview &&
             rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
             rs->color[i].store_op == VK_ATTACHMENT_STORE_OP_STORE) {
            ensure_before();
            advk_a2d_clear_color_iview(cmd, rs->color[i].iview,
                                       &rs->color[i].clear_value.color,
                                       &rs->render_area, false);
            did_clear = true;
         }
      }
      struct advk_image_view *cleared_ds = NULL;
      if (rs->depth.iview) {
         bool cd = (rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                    rs->depth.store_op == VK_ATTACHMENT_STORE_OP_STORE);
         bool same_s = (rs->stencil.iview == rs->depth.iview);
         bool cs_bit = same_s &&
                       (rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                        rs->stencil.store_op == VK_ATTACHMENT_STORE_OP_STORE);
         if (cd || cs_bit) {
            bool is_d24s8 =
               (vk_format_to_pipe_format(rs->depth.iview->vk.format) == PIPE_FORMAT_Z24_UNORM_S8_UINT);
            bool stencil_preserved = is_d24s8 &&
                                     (!same_s || rs->stencil.load_op != VK_ATTACHMENT_LOAD_OP_DONT_CARE);
            bool eff_cs = cs_bit || (cd && is_d24s8 && !stencil_preserved);
            uint32_t sval = cs_bit ? rs->stencil.clear_value.depthStencil.stencil : 0u;
            ensure_before();
            advk_a2d_clear_depth_iview(cmd, rs->depth.iview,
                                       rs->depth.clear_value.depthStencil.depth, sval,
                                       cd, eff_cs, &rs->render_area, false);
            cleared_ds = rs->depth.iview;
            did_clear = true;
         }
      }
      if (rs->stencil.iview && rs->stencil.iview != cleared_ds &&
          rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
          rs->stencil.store_op == VK_ATTACHMENT_STORE_OP_STORE) {
         ensure_before();
         advk_a2d_clear_depth_iview(cmd, rs->stencil.iview, 0.0f,
                                    rs->stencil.clear_value.depthStencil.stencil,
                                    false, true, &rs->render_area, false);
         did_clear = true;
      }
      if (did_clear) {
         advk_a2d_flush_after_cmd(cmd);
         cmd->need_cache_flush = false;
         cmd->pending_flushes = 0;
      }
   } else if (rs->use_gmem) {
      ADVK_CALLX(cmd->device, advk_emit_gmem_end_rendering_hw)(cmd);
      /* GMEM tile passes emit RM6_BIN_RENDER_END, allowing KGSL L1 preemption
       * (skipsaverestore) to discard ALL GPU compute/graphics context state
       * not restored by BIN_PREAMBLE (SP_CS_*, SP_CS_BINDLESS_BASE_DESCRIPTOR,
       * SP_CS_PVT_MEM_BASE, push consts, etc.). Force full re-emission on the
       * next dispatch or render pass in this command buffer! */
      cmd->compute_pipeline_dirty = true;
      cmd->compute_push_dirty = true;
      cmd->compute_desc.dirty = true;
      cmd->last_cs_desc_valid = false;
      cmd->graphics_pipeline_dirty = true;
      cmd->graphics_desc.dirty = true;
      cmd->last_gfx_desc_valid = false;
      cmd->graphics_push_dirty = true;
      cmd->gfx_push_dirty_dwords = ~0ull;
      cmd->vfd_dirty = true;
      cmd->vfd_offsets_valid = false;
      cmd->index_type_dirty = true;
      cmd->last_vs_dp_valid = false;
      cmd->last_vs_dp_ubo_idx = -1;
      cmd->last_cb_mrt_count = ADVK_MAX_RTS;
      vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
   } else {
      bool lazy_end =
         (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) && !rs->suspending;
      ADVK_CALLX(cmd->device, advk_emit_end_rendering_hw)(cmd, lazy_end);
   }
   if (!rs->suspending && !rs->custom_resolve_pass)
      advk_emit_end_rendering_resolves(cmd);
   if (cmd->device->instance->debug_flags & ADVK_DEBUG_CS) {
      mesa_logi("[ADVK:CS] EndRendering draws=%u prims=%" PRIu64 " desc_emits=%u push_emits=%u any_blend=%u lrz_valid=%u",
                rs->vsc_draw_count, rs->vsc_prim_count,
                rs->diag_desc_emits, rs->diag_push_emits,
                (unsigned)rs->any_blend, (unsigned)rs->lrz_valid);
   }
   rs->active = false;
   rs->use_gmem = false;
   rs->hybrid_z = false;
   rs->force_sysmem = false;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdClearAttachments(VkCommandBuffer commandBuffer,
                         uint32_t attachmentCount,
                         const VkClearAttachment *pAttachments,
                         uint32_t rectCount,
                         const VkClearRect *pRects)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!cmd->render.active)
      return;

   /* Mid-pass depth clear invalidates LRZ for subsequent draws in this pass. */
   for (uint32_t a = 0; a < attachmentCount; a++) {
      if (pAttachments[a].aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) {
         cmd->render.lrz_valid = false;
         vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
      }
   }

   if (cmd->render.use_gmem || cmd->render.inherited) {
      struct advk_render_state *rs = &cmd->render;
      struct advk_cs *target_cs = cmd->render.use_gmem ? &cmd->draw_cs : &cmd->cs;
      advk_cs_end_entry(target_cs);
      uint32_t end_entry = target_cs->entry_count;
      for (uint32_t a = 0; a < attachmentCount; a++) {
         const VkClearAttachment *att = &pAttachments[a];
         for (uint32_t r = 0; r < rectCount; r++) {
            const VkRect2D *rect = &pRects[r].rect;
            if (rect->extent.width == 0 || rect->extent.height == 0)
               continue;
            if (rs->gmem_clear_count < ADVK_MAX_GMEM_CLEARS) {
               rs->gmem_clears[rs->gmem_clear_count++] = (struct advk_gmem_clear_op){
                  .draw_cs_end_entry = end_entry,
                  .aspect_mask = att->aspectMask,
                  .color_attachment = att->colorAttachment,
                  .clear_value = att->clearValue,
                  .rect = *rect,
               };
            }
         }
      }
      return;
   }

   for (uint32_t a = 0; a < attachmentCount; a++) {
      const VkClearAttachment *att = &pAttachments[a];
      for (uint32_t r = 0; r < rectCount; r++) {
         const VkRect2D *rect = &pRects[r].rect;
         if ((att->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) &&
             att->colorAttachment < cmd->render.color_count) {
            advk_a2d_clear_color_iview(cmd, cmd->render.color_views[att->colorAttachment],
                                       &att->clearValue.color, rect, true, cmd->render.view_mask);
         }
         bool cd = (att->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
         bool cs_bit = (att->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
         if (cd || cs_bit) {
            struct advk_image_view *cleared_ds = NULL;
            if (cmd->render.depth_view) {
               bool same_s = (cmd->render.stencil_view == cmd->render.depth_view);
               if (cd || (cs_bit && same_s)) {
                  advk_a2d_clear_depth_iview(
                     cmd, cmd->render.depth_view,
                     att->clearValue.depthStencil.depth,
                     att->clearValue.depthStencil.stencil,
                     cd, cs_bit && same_s, rect, true, cmd->render.view_mask);
                  cleared_ds = cmd->render.depth_view;
               }
            }
            if (cs_bit && cmd->render.stencil_view && cmd->render.stencil_view != cleared_ds) {
               advk_a2d_clear_depth_iview(
                  cmd, cmd->render.stencil_view, 0.0f,
                  att->clearValue.depthStencil.stencil,
                  false, true, rect, true, cmd->render.view_mask);
            }
         }
      }
   }

   /* Restore RM6_DIRECT_RENDER state after A2D clear (A2D already flushed). */
   ADVK_CALLX(cmd->device, advk_emit_sysmem_render_targets)(cmd, true);
}

/* =========================================================================
 * Vertex & Index Buffer Binding
 * ========================================================================= */

VKAPI_ATTR void VKAPI_CALL
advk_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer,
                           uint32_t firstBinding,
                           uint32_t bindingCount,
                           const VkBuffer *pBuffers,
                           const VkDeviceSize *pOffsets,
                           const VkDeviceSize *pSizes,
                           const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);

   for (uint32_t i = 0; i < bindingCount; i++) {
      uint32_t b = firstBinding + i;
      if (b >= ADVK_MAX_VBS)
         continue;
      VK_FROM_HANDLE(advk_buffer, buf, pBuffers[i]);
      if (buf) {
         uint64_t off = pOffsets[i];
         uint64_t sz = pSizes ? pSizes[i] : VK_WHOLE_SIZE;
         cmd->vbs[b].iova = buf->iova + off;
         cmd->vbs[b].size = (uint32_t)vk_buffer_range(&buf->vk, off, sz);
      } else {
         cmd->vbs[b].iova = 0;
         cmd->vbs[b].size = 0;
      }
      if (pStrides)
         cmd->vbs[b].stride = (uint32_t)pStrides[i];
   }

   if (pStrides) {
      vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding, bindingCount, pStrides);
   }
   cmd->vfd_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBindVertexBuffers3KHR(VkCommandBuffer commandBuffer,
                              uint32_t firstBinding,
                              uint32_t bindingCount,
                              const VkBindVertexBuffer3InfoKHR *pBindingInfos)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);

   for (uint32_t i = 0; i < bindingCount; i++) {
      uint32_t b = firstBinding + i;
      if (b >= ADVK_MAX_VBS)
         continue;
      const VkBindVertexBuffer3InfoKHR *bi = &pBindingInfos[i];
      cmd->vbs[b].iova = bi->addressRange.address;
      cmd->vbs[b].size = (uint32_t)MIN2(bi->addressRange.size, (uint64_t)UINT32_MAX);
      if (bi->setStride) {
         VkDeviceSize st = bi->addressRange.stride;
         cmd->vbs[b].stride = (uint32_t)st;
         vk_cmd_set_vertex_binding_strides(&cmd->vk, b, 1, &st);
      }
   }
   cmd->vfd_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBindIndexBuffer2(VkCommandBuffer commandBuffer,
                         VkBuffer _buffer,
                         VkDeviceSize offset,
                         VkDeviceSize size,
                         VkIndexType indexType)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, buf, _buffer);
   if (buf) {
      cmd->index_iova = buf->iova + offset;
      cmd->index_size = (uint32_t)vk_buffer_range(&buf->vk, offset, size);
   } else {
      /* VK_KHR_maintenance6 + nullDescriptor: valid IOVA with size=0 causes
       * Adreno HW index bounds check to return index 0 without faulting. */
      cmd->index_iova = advk_global_iova(cmd->device, seqno_dummy);
      cmd->index_size = 0;
   }
   if (cmd->index_type != indexType) {
      cmd->index_type = indexType;
      cmd->index_type_dirty = true;
   }
   vk_cmd_set_index_buffer_type(&cmd->vk, indexType);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBindIndexBuffer3KHR(VkCommandBuffer commandBuffer,
                            const VkBindIndexBuffer3InfoKHR *pInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pInfo)
      return;
   if (pInfo->addressRange.address && pInfo->addressRange.size > 0) {
      cmd->index_iova = pInfo->addressRange.address;
      cmd->index_size = (uint32_t)MIN2(pInfo->addressRange.size, (uint64_t)UINT32_MAX);
   } else {
      cmd->index_iova = advk_global_iova(cmd->device, seqno_dummy);
      cmd->index_size = 0;
   }
   if (cmd->index_type != pInfo->indexType) {
      cmd->index_type = pInfo->indexType;
      cmd->index_type_dirty = true;
   }
   vk_cmd_set_index_buffer_type(&cmd->vk, pInfo->indexType);
}

/* =========================================================================
 * A7xx/A8xx Graphics State Emission Helpers
 * ========================================================================= */

static void
advk_gfx_load_consts_direct(struct advk_cs *cs,
                            uint8_t opcode,
                            enum a6xx_state_block block,
                            uint32_t dst_vec4,
                            const uint32_t *data,
                            uint32_t num_vec4)
{
   if (num_vec4 == 0)
      return;
   uint32_t dwords = num_vec4 * 4u;
   advk_cs_emit_pkt7(cs, opcode, 3 + dwords);
   advk_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(dst_vec4) |
                    CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                    CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                    CP_LOAD_STATE6_0_STATE_BLOCK(block) |
                    CP_LOAD_STATE6_0_NUM_UNIT(num_vec4));
   advk_cs_emit_qw(cs, 0);
   advk_cs_emit_array(cs, data, dwords);
}

static void
advk_gfx_load_ubo(struct advk_cs *cs,
                  uint8_t opcode,
                  enum a6xx_state_block block,
                  uint32_t ubo_idx,
                  uint64_t iova,
                  uint32_t size_bytes)
{
   uint32_t size_vec4 = MIN2(DIV_ROUND_UP(size_bytes, 16u), (1u << 15) - 1u);
   advk_cs_emit_pkt7(cs, opcode, 3 + 2);
   advk_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(ubo_idx) |
                    CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                    CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                    CP_LOAD_STATE6_0_STATE_BLOCK(block) |
                    CP_LOAD_STATE6_0_NUM_UNIT(1));
   advk_cs_emit_qw(cs, 0);
   advk_cs_emit(cs, A6XX_UBO_0_BASE_LO((uint32_t)iova));
   advk_cs_emit(cs, A6XX_UBO_1_BASE_HI((uint32_t)(iova >> 32)) |
                    A6XX_UBO_1_SIZE(size_vec4));
}

struct advk_vpc_entry {
   uint8_t regid;
   uint8_t compmask;
   uint8_t outloc;
};

struct advk_sds_slice {
   struct advk_bo *bo;
   uint32_t *begin;
   uint64_t iova;
   uint32_t dwords;
};

static inline bool
advk_sds_begin(struct advk_cmd_buffer *cmd, uint32_t max_dwords, struct advk_sds_slice *out)
{
   struct advk_cs *sub = &cmd->sub_cs;
   if (!advk_cs_ensure(sub, max_dwords)) {
      memset(out, 0, sizeof(*out));
      return false;
   }
   out->bo = sub->cur_bo;
   out->begin = sub->cur;
   out->iova = sub->cur_bo->iova +
               (uint64_t)((uintptr_t)sub->cur - (uintptr_t)sub->cur_bo->map);
   out->dwords = 0;
   return true;
}

static inline void
advk_sds_end(struct advk_cmd_buffer *cmd, struct advk_sds_slice *out)
{
   struct advk_cs *sub = &cmd->sub_cs;
   assert(sub->cur_bo == out->bo);
   out->dwords = (sub->cur_bo == out->bo) ? (uint32_t)(sub->cur - out->begin) : 0u;
   sub->start = sub->cur;
   sub->cur_bo_offset =
      (uint32_t)((uintptr_t)sub->cur - (uintptr_t)sub->cur_bo->map);
}

static inline void
advk_emit_sds_pair(struct advk_cs *cs,
                   enum advk_draw_state_group bin_group,
                   const struct advk_sds_slice *bin_slice,
                   enum advk_draw_state_group draw_group,
                   const struct advk_sds_slice *draw_slice)
{
   advk_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 6);
   advk_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(bin_slice->dwords) |
                    CP_SET_DRAW_STATE__0_BINNING |
                    CP_SET_DRAW_STATE__0_GROUP_ID(bin_group));
   advk_cs_emit_qw(cs, bin_slice->iova);
   advk_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(draw_slice->dwords) |
                    CP_SET_DRAW_STATE__0_GMEM |
                    CP_SET_DRAW_STATE__0_SYSMEM |
                    CP_SET_DRAW_STATE__0_GROUP_ID(draw_group));
   advk_cs_emit_qw(cs, draw_slice->iova);
}

template <chip CHIP>
static void
advk_emit_prog_config(struct advk_cs *cs,
                      const struct advk_pipeline *pipe)
{
   const struct ir3_shader_variant *vs = pipe->vs->variant;
   const struct ir3_shader_variant *bs = pipe->bs ? pipe->bs->variant : NULL;
   const struct ir3_shader_variant *fs = pipe->fs ? pipe->fs->variant : NULL;

   uint32_t vs_constlen = bs ? MAX2(vs->constlen, bs->constlen) : vs->constlen;
   uint32_t vs_nsamp = bs ? MAX2(vs->num_samp, bs->num_samp) : vs->num_samp;
   bool vs_reads_sc = (pipe->vs && pipe->vs->push_consts_dwords > 0) ||
                      (pipe->bs && pipe->bs->push_consts_dwords > 0);
   bool fs_reads_sc = (pipe->fs && pipe->fs->push_consts_dwords > 0);

   /* Reset pending shader state loads BEFORE const/UBO uploads. */
   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true, .hs_state = true, .ds_state = true,
         .gs_state = true, .fs_state = true));
   } else {
      advk_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true, .hs_state = true, .ds_state = true,
         .gs_state = true, .fs_state = true, .gfx_uav = true));
   }

   advk_cs_emit_regs(cs,
      SP_VS_CONST_CONFIG(CHIP,
         .constlen = vs_constlen,
         .enabled = true,
         .read_imm_shared_consts = vs_reads_sc,
      ),
      A6XX_SP_VS_CONFIG(
         .bindless_tex = vs->bindless_tex || (bs && bs->bindless_tex),
         .bindless_samp = vs->bindless_samp || (bs && bs->bindless_samp),
         .bindless_uav = vs->bindless_ibo || (bs && bs->bindless_ibo),
         .bindless_ubo = vs->bindless_ubo || (bs && bs->bindless_ubo),
         .enabled = true,
         .ntex = vs_nsamp,
         .nsamp = vs_nsamp,
         .nuav = 0,
      ),
      SP_HS_CONST_CONFIG(CHIP, .constlen = 0, .enabled = false),
      A6XX_SP_HS_CONFIG(.enabled = false),
      SP_DS_CONST_CONFIG(CHIP, .constlen = 0, .enabled = false),
      A6XX_SP_DS_CONFIG(.enabled = false),
      SP_GS_CONST_CONFIG(CHIP, .constlen = 0, .enabled = false),
      A6XX_SP_GS_CONFIG(.enabled = false),
      SP_PS_CONST_CONFIG(CHIP,
         .constlen = fs ? fs->constlen : 0,
         .enabled = fs != NULL,
         .read_imm_shared_consts = fs_reads_sc,
      ),
      A6XX_SP_PS_CONFIG(
         .bindless_tex = fs && fs->bindless_tex,
         .bindless_samp = fs && fs->bindless_samp,
         .bindless_uav = fs && fs->bindless_ibo,
         .bindless_ubo = fs && fs->bindless_ubo,
         .enabled = fs != NULL,
         .ntex = fs ? fs->num_samp : 0,
         .nsamp = fs ? fs->num_samp : 0,
         .nuav = 0,
      ),
   );
}

template <chip CHIP>
static void
advk_emit_prog_body(struct advk_cmd_buffer *cmd,
                    struct advk_cs *cs,
                    struct advk_shader *vs_sh,
                    struct advk_shader *fs_sh,
                    bool binning_pass)
{
   struct advk_device *dev = cmd->device;
   struct advk_physical_device *pdev = dev->pdev;
   const struct ir3_shader_variant *vs = vs_sh->variant;
   const struct ir3_shader_variant *fs = (!binning_pass && fs_sh) ? fs_sh->variant : NULL;

   /* Build clean VS -> VPC -> FS varying linkage table (ZERO ir3 linkage calls!). */
   struct advk_vpc_entry entries[32] = {};
   uint32_t entry_cnt = 0;
   uint32_t max_nonpos_loc = 0;
   uint32_t interp_mode[8] = {};
   uint32_t replace_mode[8] = {};
   uint32_t lm_transfer_disable[4] = { ~0u, ~0u, ~0u, ~0u };
   uint32_t layer_loc = 255;
   uint32_t view_loc = 255;
   uint32_t primid_loc = 255;
   uint32_t viewid_loc = 255;

   if (fs) {
      for (unsigned i = 0; i < fs->inputs_count; i++) {
         if (fs->inputs[i].sysval)
            continue;
         uint8_t slot = fs->inputs[i].slot;
         uint8_t inloc = fs->inputs[i].inloc;
         uint8_t cmask = fs->inputs[i].compmask;
         if (cmask == 0)
            continue;

         if (slot == VARYING_SLOT_PRIMITIVE_ID || slot == VARYING_SLOT_VIEW_INDEX) {
            if (slot == VARYING_SLOT_PRIMITIVE_ID)
               primid_loc = inloc;
            else
               viewid_loc = inloc;
            if (inloc < 128) {
               lm_transfer_disable[inloc / 32] &= ~(1u << (inloc % 32));
               interp_mode[inloc / 16] |= (INTERP_FLAT << ((inloc % 16) * 2));
            }
            max_nonpos_loc = MAX2(max_nonpos_loc, (uint32_t)inloc + 1u);
            continue;
         }

         if (slot == VARYING_SLOT_PNTC) {
            unsigned comp_pos = inloc;
            for (unsigned c = 0; c < 4; c++) {
               if (!(cmask & (1u << c)))
                  continue;
               if (comp_pos < 128) {
                  lm_transfer_disable[comp_pos / 32] &= ~(1u << (comp_pos % 32));
                  interp_mode[comp_pos / 16] |= (INTERP_SMOOTH << ((comp_pos % 16) * 2));
                  uint32_t rm = (c == 0) ? PS_REPL_S : ((c == 1) ? PS_REPL_T : PS_REPL_NONE);
                  replace_mode[comp_pos / 16] |= (rm << ((comp_pos % 16) * 2));
               }
               comp_pos++;
            }
            max_nonpos_loc = MAX2(max_nonpos_loc, comp_pos);
            continue;
         }

         uint8_t vs_reg = regid(63, 0);
         for (unsigned o = 0; o < vs->outputs_count; o++) {
            if (vs->outputs[o].slot == slot) {
               vs_reg = vs->outputs[o].regid;
               break;
            }
         }
         if (vs_reg == regid(63, 0))
            continue;

         if (slot == VARYING_SLOT_LAYER)
            layer_loc = inloc;
         else if (slot == VARYING_SLOT_VIEWPORT)
            view_loc = inloc;

         if (entry_cnt < ARRAY_SIZE(entries)) {
            entries[entry_cnt++] = { vs_reg, cmask, inloc };
         }

         unsigned comp_pos = inloc;
         for (unsigned c = 0; c < 4; c++) {
            if (!(cmask & (1u << c)))
               continue;
            if (comp_pos < 128) {
               lm_transfer_disable[comp_pos / 32] &= ~(1u << (comp_pos % 32));
               uint32_t mode = (fs->inputs[i].flat || !fs->inputs[i].bary) ? INTERP_FLAT : INTERP_SMOOTH;
               interp_mode[comp_pos / 16] |= (mode << ((comp_pos % 16) * 2));
            }
            comp_pos++;
         }
         max_nonpos_loc = MAX2(max_nonpos_loc, comp_pos);
      }
   }

   /* Always emit Position (and optional PointSize / Clip-Cull / Layer / Viewport) after non-position varyings. */
   uint32_t pos_loc = max_nonpos_loc;
   uint32_t psize_loc = 255;
   uint32_t clip0_loc = 255;
   uint32_t clip1_loc = 255;
   uint32_t shadingrate_loc = 255;
   uint32_t stride_in_vpc = max_nonpos_loc;
   uint8_t clip_cull_mask = vs->clip_mask | vs->cull_mask;
   bool vs_writes_layer = false;
   bool vs_writes_viewport = false;
   bool vs_writes_shading_rate = false;

   for (unsigned o = 0; o < vs->outputs_count; o++) {
      if (vs->outputs[o].slot == VARYING_SLOT_POS && entry_cnt < ARRAY_SIZE(entries)) {
         entries[entry_cnt++] = { vs->outputs[o].regid, 0xf, (uint8_t)pos_loc };
         stride_in_vpc = MAX2(stride_in_vpc, pos_loc + 4);
      }
   }
   for (unsigned o = 0; o < vs->outputs_count; o++) {
      if (vs->outputs[o].slot == VARYING_SLOT_PSIZ && entry_cnt < ARRAY_SIZE(entries)) {
         psize_loc = stride_in_vpc;
         entries[entry_cnt++] = { vs->outputs[o].regid, 0x1, (uint8_t)psize_loc };
         stride_in_vpc += 1;
      }
   }
   for (unsigned o = 0; o < vs->outputs_count; o++) {
      if (vs->outputs[o].slot == VARYING_SLOT_LAYER) {
         vs_writes_layer = true;
         if (layer_loc == 255 && entry_cnt < ARRAY_SIZE(entries)) {
            layer_loc = stride_in_vpc;
            entries[entry_cnt++] = { vs->outputs[o].regid, 0x1, (uint8_t)layer_loc };
            stride_in_vpc += 1;
         }
         break;
      }
   }
   for (unsigned o = 0; o < vs->outputs_count; o++) {
      if (vs->outputs[o].slot == VARYING_SLOT_VIEWPORT) {
         vs_writes_viewport = true;
         if (view_loc == 255 && entry_cnt < ARRAY_SIZE(entries)) {
            view_loc = stride_in_vpc;
            entries[entry_cnt++] = { vs->outputs[o].regid, 0x1, (uint8_t)view_loc };
            stride_in_vpc += 1;
         }
         break;
      }
   }
   for (unsigned o = 0; o < vs->outputs_count; o++) {
      if (vs->outputs[o].slot == VARYING_SLOT_PRIMITIVE_SHADING_RATE) {
         vs_writes_shading_rate = true;
         if (entry_cnt < ARRAY_SIZE(entries)) {
            shadingrate_loc = stride_in_vpc;
            entries[entry_cnt++] = { vs->outputs[o].regid, 0x1, (uint8_t)shadingrate_loc };
            stride_in_vpc += 1;
         }
         break;
      }
   }
   if (clip_cull_mask & 0xf) {
      for (unsigned o = 0; o < vs->outputs_count; o++) {
         if (vs->outputs[o].slot == VARYING_SLOT_CLIP_DIST0 && entry_cnt < ARRAY_SIZE(entries)) {
            uint8_t m = clip_cull_mask & 0xf;
            clip0_loc = stride_in_vpc;
            entries[entry_cnt++] = { vs->outputs[o].regid, m, (uint8_t)clip0_loc };
            stride_in_vpc += util_bitcount(m);
            break;
         }
      }
   }
   if (clip_cull_mask >> 4) {
      for (unsigned o = 0; o < vs->outputs_count; o++) {
         if (vs->outputs[o].slot == VARYING_SLOT_CLIP_DIST1 && entry_cnt < ARRAY_SIZE(entries)) {
            uint8_t m = clip_cull_mask >> 4;
            clip1_loc = stride_in_vpc;
            entries[entry_cnt++] = { vs->outputs[o].regid, m, (uint8_t)clip1_loc };
            stride_in_vpc += util_bitcount(m);
            break;
         }
      }
   }
   if (entry_cnt == 0) {
      entries[entry_cnt++] = { 0, 0x1, 0 };
      stride_in_vpc = MAX2(stride_in_vpc, 1u);
   }
   stride_in_vpc = MAX2(stride_in_vpc, 4u);

   /* ---- Vertex Shader Program ---- */
   uint64_t vs_pvt_iova = 0;
   uint32_t vs_pvt_fiber = 512, vs_pvt_sp = 0;
   advk_device_get_pvtmem(dev, cmd, vs->pvtmem_size, vs->pvtmem_per_wave,
                          &vs_pvt_iova, &vs_pvt_fiber, &vs_pvt_sp);

   uint32_t vm = cmd->render.view_mask;
   bool mv = (vm != 0);
   uint32_t nviews = mv ? (uint32_t)util_last_bit(vm) : 1u;

   advk_cs_emit_regs(cs,
      A6XX_SP_VS_CNTL_0(
         .halfregfootprint = vs->info.max_half_reg + 1,
         .fullregfootprint = vs->info.max_reg + 1,
         .branchstack = advk_branchstack_hw(vs),
         .mergedregs = true,
         .earlypreamble = vs->early_preamble,
      ),
      A6XX_SP_VS_OUTPUT_CNTL(.out = entry_cnt),
      A6XX_SP_VS_INSTR_SIZE(vs->instrlen),
      A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(0),
      A6XX_SP_VS_BASE(.qword = vs_sh->binary_iova),
      A6XX_SP_VS_PVT_MEM_PARAM(.memsizeperitem = vs_pvt_fiber),
      A6XX_SP_VS_PVT_MEM_BASE(.qword = vs_pvt_iova),
      A6XX_SP_VS_PVT_MEM_SIZE(
         .totalpvtmemsize = vs_pvt_sp,
         .perwavememlayout = vs->pvtmem_per_wave,
      ),
      A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = vs_pvt_sp),
      SP_VS_VGS_CNTL(CHIP, 0),
      PC_STEREO_RENDERING_CNTL(CHIP, .enable = mv, .disablemultipos = true, .views = nviews),
      PC_STEREO_RENDERING_VIEWMASK(CHIP, vm),
      A6XX_VFD_STEREO_RENDERING_CNTL(.enable = mv, .disablemultipos = true, .views = nviews),
      VPC_STEREO_RENDERING_CNTL(CHIP, .enable = mv, .disablemultipos = true, .views = nviews),
      VPC_STEREO_RENDERING_VIEWMASK(CHIP, vm),
   );
   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs,
         A6XX_SP_HS_BASE(),
         A6XX_SP_DS_BASE(),
         A6XX_SP_GS_BASE(),
      );
   }

   /* Emit SP_VS_OUTPUT[0..15] and SP_VS_VPC_DEST[0..7]. */
   for (uint32_t i = 0; i < DIV_ROUND_UP(entry_cnt, 2u); i++) {
      uint32_t a = i * 2;
      uint32_t b = a + 1;
      advk_cs_emit_regs(cs, A6XX_SP_VS_OUTPUT_REG(i,
         .a_regid = entries[a].regid,
         .a_compmask = entries[a].compmask,
         .b_regid = (b < entry_cnt) ? entries[b].regid : 0,
         .b_compmask = (b < entry_cnt) ? entries[b].compmask : 0,
      ));
   }
   for (uint32_t i = 0; i < DIV_ROUND_UP(entry_cnt, 4u); i++) {
      uint32_t b = i * 4;
      advk_cs_emit_regs(cs, A6XX_SP_VS_VPC_DEST_REG(i,
         .outloc0 = (b + 0 < entry_cnt) ? entries[b + 0].outloc : 0,
         .outloc1 = (b + 1 < entry_cnt) ? entries[b + 1].outloc : 0,
         .outloc2 = (b + 2 < entry_cnt) ? entries[b + 2].outloc : 0,
         .outloc3 = (b + 3 < entry_cnt) ? entries[b + 3].outloc : 0,
      ));
   }

   /* Upload VS constant_data & inline immediates. */
   if (vs_sh->const_state.consts_ubo.idx >= 0 && vs_sh->const_data_size > 0) {
      advk_gfx_load_ubo(cs, CP_LOAD_STATE6_GEOM, SB6_VS_SHADER,
                        (uint32_t)vs_sh->const_state.consts_ubo.idx,
                        vs_sh->binary_iova + vs_sh->const_data_offset,
                        vs_sh->const_data_size);
   }
   if (vs->imm_state.count > 0 && vs->imm_state.values) {
      uint32_t padded[256] = {};
      uint32_t cnt = MIN2(vs->imm_state.count, (uint32_t)ARRAY_SIZE(padded));
      memcpy(padded, vs->imm_state.values, cnt * 4u);
      advk_gfx_load_consts_direct(cs, CP_LOAD_STATE6_GEOM, SB6_VS_SHADER,
                                  vs_sh->const_state.allocs.max_const_offset_vec4,
                                  padded, DIV_ROUND_UP(cnt, 4u));
   }

   /* ---- VPC & PC Linkage ---- */
   bool enable_varyings = fs && (fs->total_in > 0);
   uint32_t num_nonpos_var = fs ? fs->total_in : 0;
   if (FD_QUIRK(pdev->info, QCTDD08049535_numnonposvar_alignment) &&
       (DIV_ROUND_UP(num_nonpos_var, 4u) & 1u)) {
      num_nonpos_var += 4;
   }

   if (!binning_pass && (cmd->device->instance->debug_flags & ADVK_DEBUG_CS)) {
      mesa_logi("[ADVK:CS] VS/FS link: entries=%u pos_loc=%u stride_vpc=%u num_nonpos=%u vs_in=%u vs_out=%u fs_in=%u fs_totin=%u fs_out=%u mrt=%u outmask=0x%x",
                entry_cnt, pos_loc, stride_in_vpc, num_nonpos_var,
                vs->inputs_count, vs->outputs_count, fs ? fs->inputs_count : 0,
                fs ? fs->total_in : 0, fs ? fs->outputs_count : 0,
                cmd->render.color_count, 0u);
   }
   advk_cs_emit_regs(cs,
      VPC_VS_CNTL(CHIP,
         .stride_in_vpc = stride_in_vpc,
         .positionloc = pos_loc,
         .psizeloc = psize_loc,
         .extrapos = 0,
      ),
      VPC_VS_CLIP_CULL_CNTL(CHIP,
         .clip_mask = clip_cull_mask,
         .clip_dist_03_loc = clip0_loc,
         .clip_dist_47_loc = clip1_loc,
      ),
      VPC_VS_SIV_CNTL(CHIP,
         .layerloc = layer_loc,
         .viewloc = view_loc,
         .shadingrateloc = shadingrate_loc,
      ),
      VPC_GS_CNTL(CHIP, .stride_in_vpc = 0, .positionloc = 255, .psizeloc = 255),
      VPC_DS_CNTL(CHIP, .stride_in_vpc = 0, .positionloc = 255, .psizeloc = 255),
      VPC_PS_CNTL(CHIP,
         .numnonposvar = num_nonpos_var,
         .primidloc = primid_loc,
         .varying = enable_varyings,
         .viewidloc = viewid_loc,
      ),
      VPC_MESH_CNTL(CHIP),
      VPC_PA_CNTL(CHIP),
      VPC_PA_BUFFER_STRIDE(CHIP, 0),
      PC_PA_CNTL(CHIP),
      VPC_SO_CNTL(CHIP, 0),
      VPC_SO_OVERRIDE(CHIP, .disable = true),
      PC_DGEN_SO_OVERRIDE(CHIP, .disable = true),
      PC_DGEN_SO_CNTL(CHIP, 0),
      PC_VS_CNTL(CHIP,
         .stride_in_vpc = stride_in_vpc,
         .psize = (psize_loc != 255),
         .layer = vs_writes_layer,
         .view = vs_writes_viewport,
         .clip_mask = clip_cull_mask,
         .shadingrate = vs_writes_shading_rate,
      ),
      PC_GS_CNTL(CHIP, 0),
      PC_HS_CNTL(CHIP, 0),
      PC_DS_CNTL(CHIP, 0),
      PC_PS_CNTL(CHIP, .primitiveiden = (primid_loc != 255)),
      GRAS_CL_VS_CLIP_CULL_DISTANCE(CHIP,
         .clip_mask = vs->clip_mask,
         .cull_mask = vs->cull_mask,
      ),
      GRAS_CL_DS_CLIP_CULL_DISTANCE(CHIP, 0),
      GRAS_CL_GS_CLIP_CULL_DISTANCE(CHIP, 0),
      GRAS_CL_ARRAY_SIZE(CHIP, MAX2(cmd->render.layer_count, 1u) - 1),
      GRAS_SU_VS_SIV_CNTL(CHIP,
         .writes_layer = vs_writes_layer,
         .writes_view = vs_writes_viewport,
      ),
      GRAS_SU_GS_SIV_CNTL(CHIP, 0),
      GRAS_SU_DS_SIV_CNTL(CHIP, 0),
   );
   if constexpr (CHIP <= A7XX) {
      advk_cs_emit_regs(cs,
         VPC_VS_CLIP_CULL_CNTL_V2(CHIP,
            .clip_mask = clip_cull_mask,
            .clip_dist_03_loc = clip0_loc,
            .clip_dist_47_loc = clip1_loc,
         ),
         VPC_VS_SIV_CNTL_V2(CHIP,
            .layerloc = layer_loc,
            .viewloc = view_loc,
            .shadingrateloc = shadingrate_loc,
         ),
      );
   }

   for (uint32_t i = 0; i < 8; i++) {
      advk_cs_emit_regs(cs,
         VPC_VARYING_INTERP_MODE_MODE(CHIP, i, interp_mode[i]),
         VPC_VARYING_REPLACE_MODE_MODE(CHIP, i, replace_mode[i]),
      );
   }
   for (uint32_t i = 0; i < 4; i++) {
      advk_cs_emit_regs(cs,
         VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, i, lm_transfer_disable[i]));
   }

   /* ---- Fragment Shader Program ---- */
   if (!fs) {
      advk_cs_emit_regs(cs,
         SP_RENDER_CNTL(CHIP, .fs_disable = true),
         GRAS_SU_RENDER_CNTL(CHIP, .fs_disable = true),
         RB_RENDER_CNTL(CHIP, .fs_disable = true, .raster_mode = TYPE_TILED, .raster_direction = LR_TB),
         A6XX_SP_PS_OUTPUT_MASK(0),
         A6XX_RB_PS_OUTPUT_MASK(0),
         SP_PS_OUTPUT_CONST_CNTL(CHIP, .enabled = false),
         SP_PS_OUTPUT_CONST_MASK(CHIP, 0),
      );
      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs, A6XX_SP_PS_BASE());
      }
      return;
   }

   uint64_t fs_pvt_iova = 0;
   uint32_t fs_pvt_fiber = 512, fs_pvt_sp = 0;
   advk_device_get_pvtmem(dev, cmd, fs->pvtmem_size, fs->pvtmem_per_wave,
                          &fs_pvt_iova, &fs_pvt_fiber, &fs_pvt_sp);
   enum a6xx_threadsize thrsz = fs->info.double_threadsize ? THREAD128 : THREAD64;

   uint32_t face_reg = advk_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE);
   uint32_t samp_id_reg = advk_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_ID);
   uint32_t smask_reg = advk_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
   uint32_t fsr_reg = advk_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_SHADING_RATE);
   uint32_t pos_reg = regid(63, 0);
   uint32_t zw_reg = regid(63, 0);
   uint32_t fragcoord_mask = fs->fragcoord_compmask;
   uint32_t ij[IJ_COUNT];
   for (unsigned k = 0; k < IJ_COUNT; k++)
      ij[k] = regid(63, 0);
   for (unsigned i = 0; i < fs->inputs_count; i++) {
      if (!fs->inputs[i].sysval)
         continue;
      switch (fs->inputs[i].slot) {
      case SYSTEM_VALUE_FRAG_COORD:
         pos_reg = fs->inputs[i].regid;
         fragcoord_mask |= fs->inputs[i].compmask;
         if (pos_reg != regid(63, 0) && (fragcoord_mask & 0xc))
            zw_reg = pos_reg + 2;
         break;
      case SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL:    ij[IJ_PERSP_PIXEL] = fs->inputs[i].regid; break;
      case SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE:   ij[IJ_PERSP_SAMPLE] = fs->inputs[i].regid; break;
      case SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID: ij[IJ_PERSP_CENTROID] = fs->inputs[i].regid; break;
      case SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTER_RHW: ij[IJ_PERSP_CENTER_RHW] = fs->inputs[i].regid; break;
      case SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL:   ij[IJ_LINEAR_PIXEL] = fs->inputs[i].regid; break;
      case SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID: ij[IJ_LINEAR_CENTROID] = fs->inputs[i].regid; break;
      case SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE:  ij[IJ_LINEAR_SAMPLE] = fs->inputs[i].regid; break;
      default: break;
      }
   }

   /* Compute exact A7xx/A8xx SP_PS_CNTL_1::SYSVAL_REGS_COUNT (in 32-bit regs). */
   uint32_t sysval_regs = 0;
   for (unsigned k = 0; k < IJ_COUNT; k++) {
      if (ij[k] != regid(63, 0))
         sysval_regs += (k == IJ_PERSP_CENTER_RHW) ? 1u : 2u;
   }
   if (face_reg != regid(63, 0))    sysval_regs += 1;
   if (samp_id_reg != regid(63, 0)) sysval_regs += 1;
   if (smask_reg != regid(63, 0))   sysval_regs += 1;
   if (fsr_reg != regid(63, 0))     sysval_regs += 1;
   if (pos_reg != regid(63, 0))     sysval_regs += 2;
   if (zw_reg != regid(63, 0))      sysval_regs += 2;

   uint32_t output_mask = 0;
   uint32_t aliased_mask = 0;
   uint32_t depth_out_reg = regid(63, 0);
   uint32_t smask_out_reg = regid(63, 0);
   uint32_t sref_out_reg = regid(63, 0);
   uint32_t mrt_reg[ADVK_MAX_RTS];
   bool mrt_half[ADVK_MAX_RTS] = {};
   for (uint32_t i = 0; i < ADVK_MAX_RTS; i++)
      mrt_reg[i] = regid(63, 0);

   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint32_t mrt_count = cmd->render.color_count;
   uint32_t eff_mrt_count = dyn->ms.alpha_to_coverage_enable
                               ? MAX2(mrt_count, 1u) : mrt_count;
   bool fs_dual_src = fs->dual_src_blend;
   for (unsigned o = 0; o < fs->outputs_count; o++) {
      uint8_t slot = fs->outputs[o].slot;
      if (slot == FRAG_RESULT_DEPTH) {
         depth_out_reg = fs->outputs[o].regid;
      } else if (slot == FRAG_RESULT_SAMPLE_MASK) {
         smask_out_reg = fs->outputs[o].regid;
      } else if (slot == FRAG_RESULT_STENCIL) {
         sref_out_reg = fs->outputs[o].regid;
      }
   }

   for (uint32_t rt = 0; rt < mrt_count; rt++) {
      if (cmd->render.color_formats[rt] == VK_FORMAT_UNDEFINED)
         continue;
      uint8_t loc = dyn->cal.color_map[rt];
      if (loc == MESA_VK_ATTACHMENT_UNUSED || loc >= ADVK_MAX_RTS)
         continue;
      uint8_t target_slot = FRAG_RESULT_DATA0 + loc;
      for (unsigned o = 0; o < fs->outputs_count; o++) {
         if (fs->outputs[o].slot == target_slot) {
            mrt_reg[rt] = fs->outputs[o].regid;
            mrt_half[rt] = fs->outputs[o].half;
            aliased_mask |= (uint32_t)fs->outputs[o].aliased_components << (rt * 4);
            if (mrt_reg[rt] != regid(63, 0) || fs->outputs[o].aliased_components)
               output_mask |= (0xfu << (rt * 4));
            break;
         }
      }
   }
   if (fs_dual_src) {
      for (unsigned o = 0; o < fs->outputs_count; o++) {
         if (fs->outputs[o].slot == FRAG_RESULT_DATA1) {
            mrt_reg[1] = fs->outputs[o].regid;
            mrt_half[1] = fs->outputs[o].half;
            aliased_mask |= (uint32_t)fs->outputs[o].aliased_components << 4;
            if (mrt_reg[1] != regid(63, 0) || fs->outputs[o].aliased_components)
               output_mask |= (0xfu << 4);
            break;
         }
      }
   }

   uint32_t eff_samples = MAX2(cmd->render.samples, (uint32_t)dyn->ms.rasterization_samples);
   struct advk_pipeline *pipe = cmd->graphics_pipeline;
   bool sample_shading = (eff_samples > 1) &&
                         (fs->sample_shading ||
                          (pipe && pipe->sample_shading_enable && pipe->min_sample_shading > 0.0f));
   enum a6xx_fragcoord_sample_mode fc_mode =
      sample_shading ? FRAGCOORD_SAMPLE : FRAGCOORD_CENTER;

   bool need_size =
      (!pdev->info->props.has_implicit_fragface_fragcoord_ij_linear &&
       (fs->frag_face || fragcoord_mask != 0)) ||
      (ij[IJ_PERSP_CENTER_RHW] != regid(63, 0));

   advk_cs_emit_regs(cs,
      SP_RENDER_CNTL(CHIP, .fs_disable = false),
      GRAS_SU_RENDER_CNTL(CHIP, .fs_disable = false),
      RB_RENDER_CNTL(CHIP, .fs_disable = false, .raster_mode = TYPE_TILED, .raster_direction = LR_TB),
      A6XX_SP_PS_CNTL_0(
         .halfregfootprint = fs->info.max_half_reg + 1,
         .fullregfootprint = fs->info.max_reg + 1,
         .branchstack = advk_branchstack_hw(fs),
         .threadsize = thrsz,
         .varying = enable_varyings,
         .lodpixmask = fs->need_full_quad,
         .inoutregoverlap = true,
         .pixlodenable = fs->need_pixlod,
         .earlypreamble = fs->early_preamble,
         .mergedregs = true,
      ),
      A6XX_SP_PS_PROGRAM_COUNTER_OFFSET(0),
      A6XX_SP_PS_BASE(.qword = fs_sh->binary_iova),
      A6XX_SP_PS_PVT_MEM_PARAM(.memsizeperitem = fs_pvt_fiber),
      A6XX_SP_PS_PVT_MEM_BASE(.qword = fs_pvt_iova),
      A6XX_SP_PS_PVT_MEM_SIZE(
         .totalpvtmemsize = fs_pvt_sp,
         .perwavememlayout = fs->pvtmem_per_wave,
      ),
      A6XX_SP_PS_PVT_MEM_STACK_OFFSET(.offset = fs_pvt_sp),
      SP_PS_VGS_CNTL(CHIP, 0),
      A6XX_SP_PS_INSTR_SIZE(fs->instrlen),
      A6XX_SP_PS_OUTPUT_CNTL(
         .dual_color_in_enable = fs_dual_src,
         .depth_regid = depth_out_reg,
         .sampmask_regid = smask_out_reg,
         .stencilref_regid = sref_out_reg,
      ),
      A6XX_SP_PS_MRT_CNTL(.mrt = eff_mrt_count),
      A6XX_RB_PS_MRT_CNTL(.mrt = eff_mrt_count),
      A6XX_RB_PS_OUTPUT_CNTL(
         .dual_color_in_enable = fs_dual_src,
         .frag_writes_z = (depth_out_reg != regid(63, 0)),
         .frag_writes_sampmask = (smask_out_reg != regid(63, 0)),
         .frag_writes_stencilref = (sref_out_reg != regid(63, 0)),
      ),
      SP_PS_OUTPUT_CONST_CNTL(CHIP, .enabled = (aliased_mask != 0)),
      SP_PS_OUTPUT_CONST_MASK(CHIP, .dword = aliased_mask),
      SP_LB_PARAM_LIMIT(CHIP, pdev->info->props.prim_alloc_threshold),
      SP_REG_PROG_ID_0(CHIP,
         .faceregid = face_reg,
         .sampleid = samp_id_reg,
         .samplemask = smask_reg,
         .centerrhw = ij[IJ_PERSP_CENTER_RHW],
      ),
      SP_REG_PROG_ID_1(CHIP,
         .ij_persp_pixel = ij[IJ_PERSP_PIXEL],
         .ij_linear_pixel = ij[IJ_LINEAR_PIXEL],
         .ij_persp_centroid = ij[IJ_PERSP_CENTROID],
         .ij_linear_centroid = ij[IJ_LINEAR_CENTROID],
      ),
      SP_REG_PROG_ID_2(CHIP,
         .ij_persp_sample = ij[IJ_PERSP_SAMPLE],
         .ij_linear_sample = ij[IJ_LINEAR_SAMPLE],
         .xycoordregid = pos_reg,
         .zwcoordregid = zw_reg,
      ),
      SP_REG_PROG_ID_3(CHIP,
         .linelengthregid = 0xfc,
         .foveationqualityregid = fsr_reg,
      ),
      A6XX_RB_PS_INPUT_CNTL(
         .samplemask = (smask_reg != regid(63, 0)),
         .postdepthcoverage = fs->post_depth_coverage,
         .faceness = (face_reg != regid(63, 0)),
         .sampleid = (samp_id_reg != regid(63, 0)),
         .fragcoordsamplemode = fc_mode,
         .centerrhw = (ij[IJ_PERSP_CENTER_RHW] != regid(63, 0)),
         .foveation = (fsr_reg != regid(63, 0)),
      ),
      A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = sample_shading),
      GRAS_LRZ_PS_INPUT_CNTL(CHIP,
         .sampleid = (samp_id_reg != regid(63, 0)),
         .fragcoordsamplemode = fc_mode,
      ),
      A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(sample_shading),
      A6XX_RB_INTERP_CNTL(
         .ij_persp_pixel = (ij[IJ_PERSP_PIXEL] != regid(63, 0)),
         .ij_persp_centroid = (ij[IJ_PERSP_CENTROID] != regid(63, 0)),
         .ij_persp_sample = (ij[IJ_PERSP_SAMPLE] != regid(63, 0)),
         .ij_linear_pixel = (ij[IJ_LINEAR_PIXEL] != regid(63, 0)) || need_size,
         .ij_linear_centroid = (ij[IJ_LINEAR_CENTROID] != regid(63, 0)),
         .ij_linear_sample = (ij[IJ_LINEAR_SAMPLE] != regid(63, 0)),
         .coord_mask = fragcoord_mask,
         .interp_en = enable_varyings,
      ),
      GRAS_CL_INTERP_CNTL(CHIP,
         .ij_persp_pixel = (ij[IJ_PERSP_PIXEL] != regid(63, 0)),
         .ij_persp_centroid = (ij[IJ_PERSP_CENTROID] != regid(63, 0)),
         .ij_persp_sample = (ij[IJ_PERSP_SAMPLE] != regid(63, 0)),
         .ij_linear_pixel = (ij[IJ_LINEAR_PIXEL] != regid(63, 0)) || need_size,
         .ij_linear_centroid = (ij[IJ_LINEAR_CENTROID] != regid(63, 0)),
         .ij_linear_sample = (ij[IJ_LINEAR_SAMPLE] != regid(63, 0)),
         .coord_mask = fragcoord_mask,
         .faceness = (face_reg != regid(63, 0)),
         .centerrhw = (ij[IJ_PERSP_CENTER_RHW] != regid(63, 0)),
      ),
      A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL(.dword =
         A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_COUNT(fs->num_sampler_prefetch) |
         A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_CONSTSLOTID(0x1ff) |
         A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_CONSTSLOTID4COORD(0x1ff) |
         COND(ij[IJ_PERSP_PIXEL] == regid(63, 0),
              A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_IJ_WRITE_DISABLE) |
         COND(fs->prefetch_end_of_quad,
              A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_ENDOFQUAD)
      ),
   );

   /* Emit FS initial texture prefetch slots if IR-Next generated any. */
   for (unsigned p = 0; p < fs->num_sampler_prefetch; p++) {
      const struct ir3_sampler_prefetch *f = &fs->sampler_prefetch[p];
      advk_cs_emit_regs(cs,
         SP_PS_INITIAL_TEX_LOAD_CMD(CHIP, p,
            .src = f->src,
            .samp_id = f->samp_id,
            .tex_id = f->tex_id,
            .dst = f->dst,
            .wrmask = f->wrmask,
            .half = f->half_precision,
            .bindless = f->bindless,
            .cmd = TEX_PREFETCH_SAM,
         ),
         A6XX_SP_PS_INITIAL_TEX_INDEX_CMD(p,
            .samp_id = f->samp_bindless_id,
            .tex_id = f->tex_bindless_id,
         ),
      );
   }

   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs,
         RB_PS_CNTL(CHIP,
            .pixlodenable = fs->need_pixlod,
            .lodpixmask = fs->need_full_quad,
         ),
         RB_LB_PARAM_LIMIT(CHIP, pdev->info->props.prim_alloc_threshold),
         SP_PS_WAVE_CNTL(CHIP, .threadsize = thrsz, .varyings = enable_varyings),
         SP_PS_CNTL_1(CHIP,
            .sysval_regs_count = sysval_regs,
            .defer_wave_alloc_dis = true,
            .evict_buf_mode = 1,
            .wave_pair_mode = pdev->info->props.has_fs_wave_pair_mode
                                 ? A8XX_WAVE_PAIR_ENABLE
                                 : A8XX_WAVE_PAIR_DISABLE,
         ),
         SP_PS_HYSTERESIS(CHIP, 0xc00),
      );
   } else {
      advk_cs_emit_regs(cs,
         SP_PS_WAVE_CNTL(CHIP, .threadsize = thrsz, .varyings = enable_varyings),
         SP_PS_CNTL_1(CHIP,
            .sysval_regs_count = sysval_regs,
            .defer_wave_alloc_dis = true,
            .evict_buf_mode = 1,
         ),
      );
   }

   advk_cs_emit_write_reg(cs, REG_A6XX_SP_PS_OUTPUT_MASK, output_mask);
   advk_cs_emit_write_reg(cs, REG_A6XX_RB_PS_OUTPUT_MASK, output_mask);
   for (uint32_t i = 0; i < ADVK_MAX_RTS; i++) {
      advk_cs_emit_regs(cs, A6XX_SP_PS_OUTPUT_REG(i,
         .regid = mrt_reg[i],
         .half_precision = mrt_half[i],
      ));
   }

   /* Upload FS constant_data & inline immediates. */
   if (fs_sh->const_state.consts_ubo.idx >= 0 && fs_sh->const_data_size > 0) {
      advk_gfx_load_ubo(cs, CP_LOAD_STATE6_FRAG, SB6_FS_SHADER,
                        (uint32_t)fs_sh->const_state.consts_ubo.idx,
                        fs_sh->binary_iova + fs_sh->const_data_offset,
                        fs_sh->const_data_size);
   }
   if (fs->imm_state.count > 0 && fs->imm_state.values) {
      uint32_t padded[256] = {};
      uint32_t cnt = MIN2(fs->imm_state.count, (uint32_t)ARRAY_SIZE(padded));
      memcpy(padded, fs->imm_state.values, cnt * 4u);
      advk_gfx_load_consts_direct(cs, CP_LOAD_STATE6_FRAG, SB6_FS_SHADER,
                                  fs_sh->const_state.allocs.max_const_offset_vec4,
                                  padded, DIV_ROUND_UP(cnt, 4u));
   }
}

template <chip CHIP>
static void
advk_emit_vs_fs_and_linkage(struct advk_cmd_buffer *cmd)
{
   struct advk_pipeline *pipe = cmd->graphics_pipeline;
   struct advk_cs *cs = advk_draw_cs(cmd);

   advk_emit_prog_config<CHIP>(cs, pipe);

   if (cmd->render.draw_cs_uses_sds) {
      struct advk_shader *bin_vs = pipe->bs ? pipe->bs : pipe->vs;
      struct advk_sds_slice bin_sl = {}, draw_sl = {};
      uint32_t bin_imm = bin_vs->variant ? MIN2(bin_vs->variant->imm_state.count, 256u) : 0u;
      uint32_t vs_imm = pipe->vs->variant ? MIN2(pipe->vs->variant->imm_state.count, 256u) : 0u;
      uint32_t fs_imm = (pipe->fs && pipe->fs->variant) ? MIN2(pipe->fs->variant->imm_state.count, 256u) : 0u;
      if (advk_sds_begin(cmd, 512u + bin_imm + 64u, &bin_sl)) {
         advk_emit_prog_body<CHIP>(cmd, &cmd->sub_cs, bin_vs, NULL, true);
         advk_sds_end(cmd, &bin_sl);
      }
      if (advk_sds_begin(cmd, 768u + vs_imm + fs_imm + 128u, &draw_sl)) {
         advk_emit_prog_body<CHIP>(cmd, &cmd->sub_cs, pipe->vs, pipe->fs, false);
         advk_sds_end(cmd, &draw_sl);
      }
      advk_emit_sds_pair(cs, ADVK_SDS_PROG_BINNING, &bin_sl,
                         ADVK_SDS_PROG_RENDER, &draw_sl);
   } else {
      advk_emit_prog_body<CHIP>(cmd, cs, pipe->vs, pipe->fs, false);
   }
}

template <chip CHIP>
static uint32_t
advk_emit_vfd_fetch_dest(struct advk_cmd_buffer *cmd,
                         struct advk_cs *cs,
                         const struct advk_shader *vs_sh,
                         uint32_t dummy_vb,
                         bool *out_used_dummy)
{
   const struct ir3_shader_variant *vs = vs_sh->variant;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyn->vi;

   uint32_t vtx_reg = advk_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
   uint32_t inst_reg = advk_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);
   uint32_t viewid_reg = advk_find_sysval_regid(vs, SYSTEM_VALUE_VIEW_INDEX);
   bool fs_reads_primid = cmd->graphics_pipeline && cmd->graphics_pipeline->fs &&
                          cmd->graphics_pipeline->fs->variant->reads_primid;
   uint32_t decode_cnt = 0;
   uint32_t used_vbs_mask = 0;

   for (unsigned i = 0; i < vs->inputs_count; i++) {
      if (vs->inputs[i].sysval)
         continue;
      uint8_t slot = vs->inputs[i].slot;
      if (slot < VERT_ATTRIB_GENERIC0)
         continue;
      uint32_t loc = slot - VERT_ATTRIB_GENERIC0;
      if (!vi || loc >= 32 || !(vi->attributes_valid & BITFIELD_BIT(loc))) {
         /* VK_EXT_vertex_attribute_robustness: unbound VS inputs read (0,0,0,1). */
         bool is_int = (loc < 32) && ((vs_sh->vs_int_input_mask & BITFIELD_BIT(loc)) != 0);
         uint32_t fetch_instr =
            A6XX_VFD_FETCH_INSTR_INSTR_IDX(dummy_vb) |
            A6XX_VFD_FETCH_INSTR_INSTR_OFFSET(is_int ? 16u : 0u) |
            A6XX_VFD_FETCH_INSTR_INSTR_FORMAT(is_int ? FMT6_32_32_32_32_UINT : FMT6_32_32_32_32_FLOAT) |
            A6XX_VFD_FETCH_INSTR_INSTR_SWAP(WZYX) |
            A6XX_VFD_FETCH_INSTR_INSTR_UNK30 |
            COND(!is_int, A6XX_VFD_FETCH_INSTR_INSTR_FLOAT);
         advk_cs_emit_write_reg(cs, REG_A6XX_VFD_FETCH_INSTR_INSTR(decode_cnt), fetch_instr);
         advk_cs_emit_regs(cs,
            A6XX_VFD_FETCH_INSTR_STEP_RATE(decode_cnt, 0),
            A6XX_VFD_DEST_CNTL_INSTR(decode_cnt,
               .writemask = vs->inputs[i].compmask,
               .regid = vs->inputs[i].regid,
            ),
         );
         *out_used_dummy = true;
         decode_cnt++;
         continue;
      }

      const auto *attr = &vi->attributes[loc];
      uint32_t binding = attr->binding;
      if (binding >= ADVK_MAX_VBS)
         continue;
      const auto *binfo = &vi->bindings[binding];
      enum pipe_format pfmt = vk_format_to_pipe_format(attr->format);
      enum a6xx_format hw_fmt = fd6_vertex_format(pfmt);
      enum a3xx_color_swap swap = fd6_vertex_swap(pfmt);
      bool is_float = !util_format_is_pure_integer(pfmt);

      uint32_t fetch_instr =
         A6XX_VFD_FETCH_INSTR_INSTR_IDX(binding) |
         A6XX_VFD_FETCH_INSTR_INSTR_OFFSET(attr->offset) |
         COND(binfo->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE,
              A6XX_VFD_FETCH_INSTR_INSTR_INSTANCED) |
         A6XX_VFD_FETCH_INSTR_INSTR_FORMAT(hw_fmt) |
         A6XX_VFD_FETCH_INSTR_INSTR_SWAP(swap) |
         A6XX_VFD_FETCH_INSTR_INSTR_UNK30 |
         COND(is_float, A6XX_VFD_FETCH_INSTR_INSTR_FLOAT);
      advk_cs_emit_write_reg(cs, REG_A6XX_VFD_FETCH_INSTR_INSTR(decode_cnt), fetch_instr);
      advk_cs_emit_regs(cs,
         A6XX_VFD_FETCH_INSTR_STEP_RATE(decode_cnt, binfo->divisor),
         A6XX_VFD_DEST_CNTL_INSTR(decode_cnt,
            .writemask = vs->inputs[i].compmask,
            .regid = vs->inputs[i].regid,
         ),
      );
      used_vbs_mask |= BITFIELD_BIT(binding);
      decode_cnt++;
   }

   advk_cs_emit_regs(cs,
      A6XX_VFD_CNTL_0(.fetch_cnt = decode_cnt, .decode_cnt = decode_cnt),
      A6XX_VFD_CNTL_1(
         .regid4vtx = vtx_reg,
         .regid4inst = inst_reg,
         .regid4primid = regid(63, 0),
         .regid4viewid = viewid_reg,
      ),
      A6XX_VFD_CNTL_2(.regid_hsrelpatchid = regid(63, 0), .regid_invocationid = regid(63, 0)),
      A6XX_VFD_CNTL_3(.regid_dsprimid = regid(63, 0), .regid_dsrelpatchid = regid(63, 0),
                      .regid_tessx = regid(63, 0), .regid_tessy = regid(63, 0)),
      A6XX_VFD_CNTL_4(.regid_dsviewid = regid(63, 0)),
      A6XX_VFD_CNTL_5(.regid_gsheader = regid(63, 0), .regid_gsviewid = regid(63, 0)),
      A6XX_VFD_CNTL_6(.primid4psen = fs_reads_primid),
   );

   if constexpr (CHIP >= A8XX) {
      uint32_t sideband_cnt =
         (vtx_reg != regid(63, 0) ? 1u : 0u) +
         (inst_reg != regid(63, 0) ? 1u : 0u) +
         (viewid_reg != regid(63, 0) ? 1u : 0u);
      advk_cs_emit_regs(cs, PC_VS_INPUT_CNTL(CHIP,
         .instr_cnt = decode_cnt,
         .sideband_cnt = sideband_cnt,
      ));
   }

   return used_vbs_mask;
}

template <chip CHIP>
static void
advk_emit_vfd(struct advk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyn->vi;
   struct advk_pipeline *pipe = cmd->graphics_pipeline;
   struct advk_cs *cs = advk_draw_cs(cmd);

   uint32_t dummy_vb = ADVK_MAX_VBS - 1u;
   if (vi) {
      for (int32_t b = ADVK_MAX_VBS - 1; b >= 0; b--) {
         if (!(vi->bindings_valid & BITFIELD_BIT((uint32_t)b))) {
            dummy_vb = (uint32_t)b;
            break;
         }
      }
   }

   bool used_dummy = false;
   uint32_t used_vbs_mask = 0;
   if (cmd->render.draw_cs_uses_sds) {
      struct advk_shader *bs = pipe->bs ? pipe->bs : pipe->vs;
      struct advk_sds_slice bin_sl = {}, draw_sl = {};
      if (advk_sds_begin(cmd, 256, &bin_sl)) {
         used_vbs_mask |= advk_emit_vfd_fetch_dest<CHIP>(cmd, &cmd->sub_cs, bs, dummy_vb, &used_dummy);
         advk_sds_end(cmd, &bin_sl);
      }
      if (advk_sds_begin(cmd, 256, &draw_sl)) {
         used_vbs_mask |= advk_emit_vfd_fetch_dest<CHIP>(cmd, &cmd->sub_cs, pipe->vs, dummy_vb, &used_dummy);
         advk_sds_end(cmd, &draw_sl);
      }
      advk_emit_sds_pair(cs, ADVK_SDS_VFD_BINNING, &bin_sl,
                         ADVK_SDS_VFD_RENDER, &draw_sl);
   } else {
      used_vbs_mask = advk_emit_vfd_fetch_dest<CHIP>(cmd, cs, pipe->vs, dummy_vb, &used_dummy);
   }

   /* Emit vertex buffer descriptors inline (shared by both binning & render). */
   uint32_t max_vb = used_vbs_mask ? (util_last_bit(used_vbs_mask)) : 0;
   for (uint32_t b = 0; b < max_vb; b++) {
      if (used_dummy && b == dummy_vb)
         continue;
      uint32_t stride = dyn->vi_binding_strides[b];
      if (stride == 0 && vi && (vi->bindings_valid & BITFIELD_BIT(b)))
         stride = vi->bindings[b].stride;
      advk_cs_emit_regs(cs,
         A6XX_VFD_VERTEX_BUFFER_BASE(b, .qword = cmd->vbs[b].iova),
         A6XX_VFD_VERTEX_BUFFER_SIZE(b, cmd->vbs[b].size),
         A6XX_VFD_VERTEX_BUFFER_STRIDE(b, stride),
      );
   }
   if (used_dummy) {
      advk_cs_emit_regs(cs,
         A6XX_VFD_VERTEX_BUFFER_BASE(dummy_vb, .qword = advk_global_iova(cmd->device, dummy_vtx_data)),
         A6XX_VFD_VERTEX_BUFFER_SIZE(dummy_vb, 32),
         A6XX_VFD_VERTEX_BUFFER_STRIDE(dummy_vb, 0),
      );
   }
}

template <chip CHIP>
static void
advk_emit_dynamic_gfx_state(struct advk_cmd_buffer *cmd, bool pipe_changed)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct advk_cs *cs = advk_draw_cs(cmd);

   if (!vk_dynamic_graphics_state_any_dirty(dyn) && !pipe_changed && !cmd->index_type_dirty)
      return;

   bool vp_dirty =
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VP_DEPTH_CLAMP_RANGE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE);

   /* Viewport & Hardware Guardband */
   if (vp_dirty) {
      uint32_t vp_cnt = MAX2(dyn->vp.viewport_count, 1u);
      bool zero_one_zclamp = !dyn->rs.depth_clamp_enable;
      bool user_zclamp = dyn->rs.depth_clamp_enable &&
                         (dyn->vp.depth_clamp_mode == VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT);
      uint32_t gb_horz = MAX_GB;
      uint32_t gb_vert = MAX_GB;
      for (uint32_t i = 0; i < vp_cnt; i++) {
         const VkViewport *vp = &dyn->vp.viewports[i];
         float xscale = vp->width * 0.5f;
         float xoff = vp->x + xscale;
         float yscale = vp->height * 0.5f;
         float yoff = vp->y + yscale;
         gb_horz = MIN2(gb_horz, fd_calc_guardband(xoff, xscale, false));
         gb_vert = MIN2(gb_vert, fd_calc_guardband(yoff, yscale, false));
         float zscale = dyn->vp.depth_clip_negative_one_to_one
                           ? 0.5f * (vp->maxDepth - vp->minDepth)
                           : (vp->maxDepth - vp->minDepth);
         float zoff = dyn->vp.depth_clip_negative_one_to_one
                         ? 0.5f * (vp->minDepth + vp->maxDepth)
                         : vp->minDepth;
         float zmin = zero_one_zclamp ? 0.0f
                      : (user_zclamp ? dyn->vp.depth_clamp_range.minDepthClamp
                                     : MIN2(vp->minDepth, vp->maxDepth));
         float zmax = zero_one_zclamp ? 1.0f
                      : (user_zclamp ? dyn->vp.depth_clamp_range.maxDepthClamp
                                     : MAX2(vp->minDepth, vp->maxDepth));

         int32_t vx0 = (int32_t)vp->x;
         int32_t vx1 = (int32_t)ceilf(vp->x + vp->width);
         int32_t vy0 = (vp->height >= 0.0f) ? (int32_t)vp->y : (int32_t)(vp->y + vp->height);
         int32_t vy1 = (vp->height >= 0.0f) ? (int32_t)ceilf(vp->y + vp->height) : (int32_t)ceilf(vp->y);
         if (vx0 == vx1) vx1++;
         if (vy0 == vy1) vy1++;
         vx0 = MAX2(vx0, 0);
         vy0 = MAX2(vy0, 0);
         vx1 = MAX2(vx1, 1);
         vy1 = MAX2(vy1, 1);

         advk_cs_emit_regs(cs,
            GRAS_CL_VIEWPORT_XOFFSET(CHIP, i, xoff),
            GRAS_CL_VIEWPORT_XSCALE(CHIP, i, xscale),
            GRAS_CL_VIEWPORT_YOFFSET(CHIP, i, yoff),
            GRAS_CL_VIEWPORT_YSCALE(CHIP, i, yscale),
            GRAS_CL_VIEWPORT_ZOFFSET(CHIP, i, zoff),
            GRAS_CL_VIEWPORT_ZSCALE(CHIP, i, zscale),
            GRAS_SC_VIEWPORT_SCISSOR_TL(CHIP, i, .x = (uint32_t)vx0, .y = (uint32_t)vy0),
            GRAS_SC_VIEWPORT_SCISSOR_BR(CHIP, i, .x = (uint32_t)(vx1 - 1), .y = (uint32_t)(vy1 - 1)),
            GRAS_CL_VIEWPORT_ZCLAMP_MIN(CHIP, i, zmin),
            GRAS_CL_VIEWPORT_ZCLAMP_MAX(CHIP, i, zmax),
         );
         if constexpr (CHIP >= A8XX) {
            advk_cs_emit_regs(cs,
               RB_VIEWPORT_ZCLAMP_MIN_REG(CHIP, i, zmin),
               RB_VIEWPORT_ZCLAMP_MAX_REG(CHIP, i, zmax),
            );
         } else if (i == 0) {
            advk_cs_emit_regs(cs,
               RB_VIEWPORT_ZCLAMP_MIN(CHIP, zmin),
               RB_VIEWPORT_ZCLAMP_MAX(CHIP, zmax),
            );
         }
      }
      advk_cs_emit_regs(cs,
         GRAS_CL_GUARDBAND_CLIP_ADJ(CHIP, .horz = gb_horz, .vert = gb_vert),
      );
   }

   /* Scissor */
   if (BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSOR_COUNT) ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS)) {
      uint32_t sc_cnt = MAX2(dyn->vp.scissor_count, 1u);
      for (uint32_t i = 0; i < sc_cnt; i++) {
         const VkRect2D *sc = &dyn->vp.scissors[i];
         uint32_t x0 = (uint32_t)MAX2(sc->offset.x, 0);
         uint32_t y0 = (uint32_t)MAX2(sc->offset.y, 0);
         uint32_t x1 = sc->extent.width > 0 ? (x0 + sc->extent.width - 1) : 0;
         uint32_t y1 = sc->extent.height > 0 ? (y0 + sc->extent.height - 1) : 0;
         if (sc->extent.width == 0 || sc->extent.height == 0) {
            x0 = 1; y0 = 1; x1 = 0; y1 = 0;
         }
         advk_cs_emit_regs(cs,
            GRAS_SC_SCREEN_SCISSOR_TL(CHIP, i, .x = x0, .y = y0),
            GRAS_SC_SCREEN_SCISSOR_BR(CHIP, i, .x = x1, .y = y1),
         );
      }
   }

   /* Rasterization, Clip, Polygon Mode, Primitive Assembly */
   struct advk_physical_device *pdev = cmd->device->pdev;
   bool rs_dirty = pipe_changed ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_POLYGON_MODE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_FRONT_FACE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_LINE_WIDTH) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_LINE_MODE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_CONSERVATIVE_MODE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE);

   if (rs_dirty) {
      enum a6xx_polygon_mode pmode = advk_polygon_mode(dyn->rs.polygon_mode);
      enum a6xx_polygon_mode pc_pmode = pmode;
      if constexpr (CHIP == A8XX) {
         if (pc_pmode == POLYMODE6_TRIANGLES &&
             FD_QUIRK(pdev->info, QCTDD11454083_indexed_draw_degenerate_prims))
            pc_pmode = POLYMODE6_LINES;
      }
      bool depth_clip_enable = vk_rasterization_state_depth_clip_enable(&dyn->rs);
      bool prov_last = (dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
      bool mv = (cmd->render.view_mask != 0);
      bool vs_writes_vp = cmd->graphics_pipeline && cmd->graphics_pipeline->vs &&
                          cmd->graphics_pipeline->vs->variant->writes_viewport;
      bool per_view_vp = mv && (dyn->vp.viewport_count > 1) && !vs_writes_vp;

      float poly_offset_const = dyn->rs.depth_bias.constant_factor;
      if (dyn->rs.depth_bias.enable) {
         VkFormat dfmt = cmd->render.depth_format;
         bool is_d16 = (dfmt == VK_FORMAT_D16_UNORM || dfmt == VK_FORMAT_D16_UNORM_S8_UINT);
         bool is_d32f = (dfmt == VK_FORMAT_D32_SFLOAT || dfmt == VK_FORMAT_D32_SFLOAT_S8_UINT);
         if (dyn->rs.depth_bias.representation == VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT) {
            if (is_d16)
               poly_offset_const *= 65535.0f;
            else if (!is_d32f)
               poly_offset_const *= 16777215.0f;
            else
               poly_offset_const *= 16777216.0f;
         } else if (dyn->rs.depth_bias.representation ==
                    VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT) {
            if (is_d32f)
               poly_offset_const *= (1.0f / 1.0f);
         }
      }

      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs,
            GRAS_SU_CNTL(CHIP,
               .cull_front = (dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT) != 0,
               .cull_back = (dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT) != 0,
               .front_cw = (dyn->rs.front_face == VK_FRONT_FACE_CLOCKWISE),
               .linehalfwidth = CLAMP(dyn->rs.line.width * 0.5f, 0.5f, 63.75f),
               .poly_offset = dyn->rs.depth_bias.enable,
               .line_mode = (dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR)
                               ? BRESENHAM : RECTANGULAR,
               .multiview_enable = mv,
            ),
            GRAS_SU_STEREO_CNTL(CHIP,
               .rendertargetindexincr = mv,
               .viewportindexincr = per_view_vp,
            ),
         );
      } else {
         advk_cs_emit_regs(cs,
            GRAS_SU_CNTL(CHIP,
               .cull_front = (dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT) != 0,
               .cull_back = (dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT) != 0,
               .front_cw = (dyn->rs.front_face == VK_FRONT_FACE_CLOCKWISE),
               .linehalfwidth = CLAMP(dyn->rs.line.width * 0.5f, 0.5f, 63.75f),
               .poly_offset = dyn->rs.depth_bias.enable,
               .line_mode = (dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR)
                               ? BRESENHAM : RECTANGULAR,
               .multiview_enable = mv,
               .rendertargetindexincr = mv,
               .viewportindexincr = per_view_vp,
            ),
         );
      }

      bool cons_over = (dyn->rs.conservative_mode ==
                        VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT);
      bool fs_dis = !(cmd->graphics_pipeline && cmd->graphics_pipeline->fs);
      advk_cs_emit_regs(cs,
         GRAS_CL_CNTL(CHIP,
            .znear_clip_disable = !depth_clip_enable,
            .zfar_clip_disable = !depth_clip_enable,
            .z_clamp_enable = true,
            .zero_gb_scale_z = !dyn->vp.depth_clip_negative_one_to_one,
            .vp_clip_code_ignore = true,
         ),
         GRAS_SU_POINT_MINMAX(CHIP, .min = 1.0f / 16.0f, .max = 4092.0f),
         GRAS_SU_POINT_SIZE(CHIP, 1.0f),
         GRAS_SU_POLY_OFFSET_SCALE(CHIP, dyn->rs.depth_bias.slope_factor),
         GRAS_SU_POLY_OFFSET_OFFSET(CHIP, poly_offset_const),
         GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(CHIP, dyn->rs.depth_bias.clamp),
         VPC_RAST_CNTL(CHIP, .mode = pmode),
         VPC_PS_RAST_CNTL(CHIP, .mode = pmode),
         PC_DGEN_RAST_CNTL(CHIP, .mode = pc_pmode),
         VPC_RAST_STREAM_CNTL(CHIP,
            .stream = 0,
            .discard = dyn->rs.rasterizer_discard_enable,
         ),
         PC_DGEN_SU_CONSERVATIVE_RAS_CNTL(CHIP,
            .conservativerasen = cons_over,
         ),
         GRAS_SU_CONSERVATIVE_RAS_CNTL(CHIP,
            .conservativerasen = cons_over,
            .shiftamount = cons_over
                              ? ((dyn->rs.extra_primitive_overestimation_size >= 0.5f)
                                    ? FULL_PIXEL_SHIFT : HALF_PIXEL_SHIFT)
                              : NO_SHIFT,
         ),
         RB_RENDER_CNTL(CHIP,
            .fs_disable = fs_dis,
            .raster_mode = TYPE_TILED,
            .raster_direction = LR_TB,
            .conservativerasen = cons_over,
         ),
         PC_CNTL(CHIP,
            .primitive_restart = dyn->ia.primitive_restart_enable,
            .provoking_vtx_last = prov_last,
         ),
         VPC_PC_CNTL(CHIP,
            .primitive_restart = dyn->ia.primitive_restart_enable,
            .provoking_vtx_last = prov_last,
         ),
      );
      if constexpr (CHIP == A7XX) {
         advk_cs_emit_regs(cs, VPC_RAST_STREAM_CNTL_V2(CHIP,
            .stream = 0,
            .discard = dyn->rs.rasterizer_discard_enable,
         ));
      }
      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs,
            GRAS_RAST_CNTL(CHIP, .mode = pmode),
         );
      }
   }

   if (cmd->index_type_dirty ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_INDEX)) {
      uint32_t restart_idx = BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_INDEX)
                                ? dyn->ia.primitive_restart_index
                                : (cmd->index_type == VK_INDEX_TYPE_UINT8 ? 0xffu :
                                   cmd->index_type == VK_INDEX_TYPE_UINT16 ? 0xffffu : 0xffffffffu);
      advk_cs_emit_regs(cs, PC_RESTART_INDEX(CHIP, restart_idx));
      cmd->index_type_dirty = false;
   }

   if (pipe_changed ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_MS_SAMPLE_LOCATIONS_ENABLE) ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_MS_SAMPLE_LOCATIONS)) {
      uint32_t eff_s = cmd->render.samples > 1
                          ? cmd->render.samples
                          : MAX2((uint32_t)dyn->ms.rasterization_samples, 1u);
      enum a3xx_msaa_samples msaa = advk_msaa_samples(eff_s);
      advk_cs_emit_regs(cs,
         A6XX_TPL1_RAS_MSAA_CNTL(.samples = msaa),
         A6XX_TPL1_DEST_MSAA_CNTL(.samples = msaa, .msaa_disable = (msaa == MSAA_ONE)),
         GRAS_SC_RAS_MSAA_CNTL(CHIP, .samples = msaa),
         GRAS_SC_DEST_MSAA_CNTL(CHIP, .samples = msaa, .msaa_disable = (msaa == MSAA_ONE)),
         A6XX_RB_RAS_MSAA_CNTL(.samples = msaa),
         A6XX_RB_DEST_MSAA_CNTL(.samples = msaa, .msaa_disable = (msaa == MSAA_ONE)),
      );

      bool sl_en = dyn->ms.sample_locations_enable && dyn->ms.sample_locations;
      if (sl_en) {
         uint32_t packed = 0;
         uint32_t nloc = MIN2((uint32_t)dyn->ms.sample_locations->per_pixel, 4u);
         for (uint32_t i = 0; i < nloc; i++) {
            float sx = CLAMP(dyn->ms.sample_locations->locations[i].x, 0.0f, 0.9375f);
            float sy = CLAMP(dyn->ms.sample_locations->locations[i].y, 0.0f, 0.9375f);
            packed |= (A6XX_RB_PROGRAMMABLE_MSAA_POS_0_SAMPLE_0_X(sx) |
                       A6XX_RB_PROGRAMMABLE_MSAA_POS_0_SAMPLE_0_Y(sy)) << (i * 8);
         }
         advk_cs_emit_regs(cs,
            GRAS_SC_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = true),
            GRAS_SC_PROGRAMMABLE_MSAA_POS_0(CHIP, .dword = packed),
            A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = true),
            A6XX_RB_PROGRAMMABLE_MSAA_POS_0(.dword = packed),
         );
         if constexpr (CHIP <= A7XX) {
            advk_cs_emit_regs(cs,
               TPL1_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = true),
               TPL1_PROGRAMMABLE_MSAA_POS_0(CHIP, .dword = packed),
            );
         }
      } else {
         advk_cs_emit_regs(cs,
            GRAS_SC_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = false),
            A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = false),
         );
         if constexpr (CHIP <= A7XX) {
            advk_cs_emit_regs(cs, TPL1_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = false));
         }
      }
   }

   /* Fragment Shading Rate (VK_KHR_fragment_shading_rate: pipeline + primitive + attachment) */
   if (pipe_changed ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_FSR) ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES)) {
      const struct ir3_shader_variant *vs_v =
         (cmd->graphics_pipeline && cmd->graphics_pipeline->vs)
            ? cmd->graphics_pipeline->vs->variant : NULL;
      const struct ir3_shader_variant *fs_v =
         (cmd->graphics_pipeline && cmd->graphics_pipeline->fs)
            ? cmd->graphics_pipeline->fs->variant : NULL;
      bool prim_fsr = vs_v && vs_v->writes_shading_rate;
      struct advk_image_view *fsr_iv = cmd->render.fsr_view;
      bool att_fsr = (fsr_iv && fsr_iv->image) ||
                     (cmd->render.inherited && cmd->graphics_pipeline &&
                      cmd->graphics_pipeline->has_fsr_attachment);
      uint32_t fx = CLAMP(dyn->fsr.fragment_size.width, 1u, 4u);
      uint32_t fy = CLAMP(dyn->fsr.fragment_size.height, 1u, 4u);
      bool pipe_fsr = (fx > 1u || fy > 1u || prim_fsr || att_fsr || (fs_v && fs_v->reads_shading_rate));
      auto fsr_comb = [](VkFragmentShadingRateCombinerOpKHR op) -> enum a6xx_fsr_combiner {
         switch (op) {
         case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR: return FSR_COMBINER_OP_REPLACE;
         case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MIN_KHR:     return FSR_COMBINER_OP_MIN;
         case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_KHR:     return FSR_COMBINER_OP_MAX;
         case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MUL_KHR:     return FSR_COMBINER_OP_MUL;
         default:                                                return FSR_COMBINER_OP_KEEP;
         }
      };
      uint32_t eff_s = cmd->render.samples > 1
                          ? cmd->render.samples
                          : MAX2((uint32_t)dyn->ms.rasterization_samples, 1u);
      enum a6xx_fsr_combiner_clamp_mode clamp_mode =
         (CHIP >= A8XX) ? FSR_COMBINER_CLAMP_16_SAMP
                        : ((eff_s > 1) ? FSR_COMBINER_CLAMP_2x2 : FSR_COMBINER_CLAMP_4x4);
      uint32_t shift_x = 0, shift_y = 0;
      if (fsr_iv && fsr_iv->image) {
         uint32_t tx = CLAMP(cmd->render.fsr_texel_size.width, 8u, 32u);
         uint32_t ty = CLAMP(cmd->render.fsr_texel_size.height, 8u, 32u);
         shift_x = util_logbase2(tx) - 3u;
         shift_y = util_logbase2(ty) - 3u;
      }

      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs,
            GRAS_VRS_CONFIG(CHIP,
               .pipeline_fsr_enable = pipe_fsr,
               .frag_size_x = util_logbase2(fx),
               .frag_size_y = util_logbase2(fy),
               .combiner_op_1 = fsr_comb(dyn->fsr.combiner_ops[0]),
               .combiner_op_2 = fsr_comb(dyn->fsr.combiner_ops[1]),
               .combiner_clamp_mode = clamp_mode,
               .attachment_fsr_enable = att_fsr,
               .primitive_fsr_enable = prim_fsr,
            ),
         );
      } else {
         advk_cs_emit_regs(cs,
            GRAS_VRS_CONFIG(CHIP,
               .pipeline_fsr_enable = pipe_fsr,
               .frag_size_x = util_logbase2(fx),
               .frag_size_y = util_logbase2(fy),
               .combiner_op_1 = fsr_comb(dyn->fsr.combiner_ops[0]),
               .combiner_op_2 = fsr_comb(dyn->fsr.combiner_ops[1]),
               .combiner_clamp_mode = clamp_mode,
               .attachment_fsr_enable = att_fsr,
               .primitive_fsr_enable = prim_fsr,
               .quality_buffer_shift_x = shift_x,
               .quality_buffer_shift_y = shift_y,
            ),
         );
      }

      advk_cs_emit_regs(cs,
         A6XX_RB_VRS_CONFIG(
            .unk2 = (CHIP >= A8XX) && pipe_fsr,
            .pipeline_fsr_enable = pipe_fsr,
            .attachment_fsr_enable = att_fsr,
            .primitive_fsr_enable = prim_fsr,
         ),
         SP_VRS_CONFIG(CHIP,
            .pipeline_fsr_enable = pipe_fsr,
            .attachment_fsr_enable = att_fsr,
            .primitive_fsr_enable = prim_fsr,
         ),
      );
   }

   /* Depth & Stencil + Color Blend + A7xx/A8xx LRZ Early-Z Control */
   bool cb_dirty = pipe_changed ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_LOGIC_OP_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_LOGIC_OP) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ENABLES) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_WRITE_MASKS) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_MS_SAMPLE_MASK) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE);

   bool ds_dirty = pipe_changed ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_BOUNDS) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_OP) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE);

   if (ds_dirty || cb_dirty) {
      bool has_depth = (cmd->render.depth_format != VK_FORMAT_UNDEFINED);
      bool z_test = has_depth && dyn->ds.depth.test_enable;
      bool z_write = z_test && dyn->ds.depth.write_enable;
      bool z_bounds = has_depth && dyn->ds.depth.bounds_test.enable;
      enum adreno_compare_func zfunc = advk_compare_op(dyn->ds.depth.compare_op);
      if (z_bounds && !z_test && pdev->info->props.depth_bounds_require_depth_test_quirk) {
         z_test = true;
         zfunc = FUNC_ALWAYS;
      }
      bool z_read = (has_depth && dyn->ds.depth.test_enable &&
                     zfunc != FUNC_ALWAYS && zfunc != FUNC_NEVER) || z_bounds;
      const struct ir3_shader_variant *fs = cmd->graphics_pipeline->fs
                                               ? cmd->graphics_pipeline->fs->variant
                                               : NULL;
      bool fs_writes_depth = fs && fs->writes_pos;
      bool fs_writes_smask = fs && fs->writes_smask;
      bool fs_writes_sref = fs && fs->writes_stencilref;
      if (fs && (!fs_writes_depth || !fs_writes_smask || !fs_writes_sref)) {
         for (unsigned o = 0; o < fs->outputs_count; o++) {
            uint8_t slot = fs->outputs[o].slot;
            if (slot == FRAG_RESULT_DEPTH)
               fs_writes_depth = true;
            else if (slot == FRAG_RESULT_SAMPLE_MASK)
               fs_writes_smask = true;
            else if (slot == FRAG_RESULT_STENCIL)
               fs_writes_sref = true;
         }
      }
      bool force_early_z = !dyn->dr.enable &&
                           ((cmd->graphics_pipeline->fs &&
                             cmd->graphics_pipeline->fs->early_fragment_tests) ||
                            (fs && fs->post_depth_coverage));
      bool has_stencil = (cmd->render.stencil_format != VK_FORMAT_UNDEFINED);
      bool s_test = has_stencil && dyn->ds.stencil.test_enable;

      /* Track whether any draw uses blending/logic-op/partial-mask (for GMEM-vs-Sysmem). */
      bool any_reads_dst = false;
      {
         bool logic_op_en = dyn->cb.logic_op_enable;
         bool rop_reads = logic_op_en &&
                          advk_rop_reads_dst(static_cast<VkLogicOp>(dyn->cb.logic_op));
         for (uint32_t i = 0; i < cmd->render.color_count; i++) {
            if (cmd->render.color_formats[i] == VK_FORMAT_UNDEFINED)
               continue;
            enum pipe_format cpfmt = vk_format_to_pipe_format(cmd->render.color_formats[i]);
            bool rt_is_float = util_format_is_float(cpfmt);
            bool rt_rop_en = logic_op_en && !rt_is_float;
            bool blend_en = !logic_op_en && (i < dyn->cb.attachment_count) &&
                            dyn->cb.attachments[i].blend_enable;
            uint32_t wmask = (i < dyn->cb.attachment_count)
                                ? ((dyn->cb.color_write_enables & BITFIELD_BIT(i))
                                      ? dyn->cb.attachments[i].write_mask
                                      : 0u)
                                : 0xfu;
            uint32_t full_mask = (1u << util_format_get_nr_components(cpfmt)) - 1u;
            if (blend_en || (rt_rop_en && rop_reads) || ((wmask & full_mask) != full_mask)) {
               any_reads_dst = true;
               break;
            }
         }
         if (any_reads_dst)
            cmd->render.any_blend = true;
      }

      /* Compute A7xx/A8xx LRZ early-Z state for this draw. */
      bool lrz_en = false;
      bool lrz_wr = false;
      bool lrz_greater = false;
      bool lrz_z_test = z_test;
      bool lrz_z_bounds = z_bounds;
      if (cmd->render.lrz_valid && has_depth && z_test) {
         enum advk_lrz_dir draw_dir = ADVK_LRZ_DIR_UNKNOWN;
         bool inval_lrz = false;
         switch (dyn->ds.depth.compare_op) {
         case VK_COMPARE_OP_LESS:
         case VK_COMPARE_OP_LESS_OR_EQUAL:
            lrz_en = true;
            lrz_wr = z_write;
            draw_dir = ADVK_LRZ_DIR_LESS;
            break;
         case VK_COMPARE_OP_GREATER:
         case VK_COMPARE_OP_GREATER_OR_EQUAL:
            lrz_en = true;
            lrz_wr = z_write;
            lrz_greater = true;
            draw_dir = ADVK_LRZ_DIR_GREATER;
            break;
         case VK_COMPARE_OP_NEVER:
            lrz_en = true;
            lrz_wr = false;
            draw_dir = ADVK_LRZ_DIR_LESS;
            break;
         case VK_COMPARE_OP_EQUAL:
            lrz_en = false;
            lrz_wr = false;
            break;
         case VK_COMPARE_OP_ALWAYS:
         case VK_COMPARE_OP_NOT_EQUAL:
         default:
            lrz_en = false;
            lrz_wr = false;
            if (z_write)
               inval_lrz = true;
            break;
         }

         if (s_test) {
            auto check_st = [&](const struct vk_stencil_test_face_state &st) {
               bool writes_s = (st.write_mask != 0) &&
                               (st.op.fail != VK_STENCIL_OP_KEEP ||
                                st.op.pass != VK_STENCIL_OP_KEEP ||
                                st.op.depth_fail != VK_STENCIL_OP_KEEP);
               if (st.op.compare == VK_COMPARE_OP_ALWAYS) {
                  if (writes_s) {
                     lrz_en = false;
                     lrz_z_test = false;
                  }
               } else if (st.op.compare == VK_COMPARE_OP_NEVER) {
                  lrz_wr = false;
               } else {
                  lrz_wr = false;
                  if (writes_s) {
                     lrz_en = false;
                     lrz_z_test = false;
                  }
               }
            };
            check_st(dyn->ds.stencil.front);
            check_st(dyn->ds.stencil.back);
         }

         if (fs) {
            if (fs_writes_depth) {
               inval_lrz = true;
            } else if (fs->has_kill || fs_writes_smask || fs_writes_sref || fs->no_earlyz) {
               lrz_wr = false;
               if (fs->no_earlyz && !force_early_z)
                  lrz_en = false;
            }
         }

         /* Blended / dst-reading draws MUST NOT write LRZ during the binning
          * pass (would reject earlier back-to-front blended geometry!), but
          * keep LRZ testing & in-order RENDERING_PASS LRZ feedback active! */
         if (any_reads_dst)
            lrz_wr = false;

         if (draw_dir != ADVK_LRZ_DIR_UNKNOWN &&
             cmd->render.lrz_dir != ADVK_LRZ_DIR_UNKNOWN &&
             cmd->render.lrz_dir != draw_dir) {
            inval_lrz = true;
         }

         if (inval_lrz) {
            cmd->render.lrz_valid = false;
            lrz_en = false;
            lrz_wr = false;
            lrz_z_test = false;
            lrz_z_bounds = false;
         } else if (z_write && draw_dir != ADVK_LRZ_DIR_UNKNOWN) {
            cmd->render.lrz_dir = draw_dir;
         }
      }

      enum a6xx_ztest_mode zmode;
      bool force_late_z = fs && (fs->no_earlyz || fs_writes_depth ||
                                 fs_writes_smask || fs_writes_sref);
      bool may_kill = (fs && fs->has_kill) || dyn->ms.alpha_to_coverage_enable;
      if (force_early_z) {
         zmode = A6XX_EARLY_Z;
      } else if (force_late_z) {
         zmode = A6XX_LATE_Z;
      } else if (may_kill) {
         if (z_write || s_test)
            zmode = A6XX_EARLY_Z_LATE_Z;
         else
            zmode = A6XX_EARLY_Z;
      } else {
         zmode = A6XX_EARLY_Z;
      }

      enum a6xx_lrz_dir_status hw_dir =
         lrz_en ? (lrz_greater ? LRZ_DIR_GE : LRZ_DIR_LE)
                : static_cast<enum a6xx_lrz_dir_status>(0);
      advk_cs_emit_regs(cs,
         GRAS_LRZ_CNTL(CHIP,
            .enable = lrz_en,
            .lrz_write = lrz_wr,
            .greater = lrz_greater,
            .z_write_enable = lrz_z_test,
            .z_bounds_enable = lrz_z_bounds,
            .dir = hw_dir,
            .z_func = zfunc,
         ),
         A6XX_RB_LRZ_CNTL(.enable = lrz_en),
         GRAS_SU_DEPTH_PLANE_CNTL(CHIP, .z_mode = zmode),
         A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = zmode),
      );

      if (ds_dirty) {
         if (cmd->device->instance->debug_flags & ADVK_DEBUG_CS) {
            mesa_logi("[ADVK:CS] DS: has_d=%d z_test=%d z_wr=%d zfunc=%d zmode=%d fs_z=%d has_s=%d s_test=%d cull=0x%x disc=%d msaa=%u smask=0x%x vp0=(%.1f,%.1f %.1fx%.1f z=%.2f..%.2f) sc0=(%d,%d %ux%u)",
                      has_depth, z_test, z_write, zfunc, zmode, fs_writes_depth,
                      has_stencil, s_test, dyn->rs.cull_mode, dyn->rs.rasterizer_discard_enable,
                      cmd->render.samples, dyn->ms.sample_mask,
                      dyn->vp.viewports[0].x, dyn->vp.viewports[0].y,
                      dyn->vp.viewports[0].width, dyn->vp.viewports[0].height,
                      dyn->vp.viewports[0].minDepth, dyn->vp.viewports[0].maxDepth,
                      dyn->vp.scissors[0].offset.x, dyn->vp.scissors[0].offset.y,
                      dyn->vp.scissors[0].extent.width, dyn->vp.scissors[0].extent.height);
         }
         advk_cs_emit_regs(cs,
            GRAS_SU_DEPTH_CNTL(CHIP, .z_test_enable = z_test),
            A6XX_RB_DEPTH_CNTL(
               .z_test_enable = z_test,
               .z_write_enable = z_write,
               .zfunc = zfunc,
               .z_clamp_enable = has_depth,
               .z_read_enable = z_read,
               .z_bounds_enable = z_bounds,
               .o_depth_01_clamp_en = false,
            ),
            A6XX_RB_DEPTH_BOUND_MIN(dyn->ds.depth.bounds_test.min),
            A6XX_RB_DEPTH_BOUND_MAX(dyn->ds.depth.bounds_test.max),
            GRAS_SU_STENCIL_CNTL(CHIP, .stencil_enable = s_test),
            A6XX_RB_STENCIL_CNTL(
               .stencil_enable = s_test,
               .stencil_enable_bf = s_test,
               .stencil_read = s_test,
               .func = advk_compare_op(static_cast<VkCompareOp>(dyn->ds.stencil.front.op.compare)),
               .fail = advk_stencil_op(static_cast<VkStencilOp>(dyn->ds.stencil.front.op.fail)),
               .zpass = advk_stencil_op(static_cast<VkStencilOp>(dyn->ds.stencil.front.op.pass)),
               .zfail = advk_stencil_op(static_cast<VkStencilOp>(dyn->ds.stencil.front.op.depth_fail)),
               .func_bf = advk_compare_op(static_cast<VkCompareOp>(dyn->ds.stencil.back.op.compare)),
               .fail_bf = advk_stencil_op(static_cast<VkStencilOp>(dyn->ds.stencil.back.op.fail)),
               .zpass_bf = advk_stencil_op(static_cast<VkStencilOp>(dyn->ds.stencil.back.op.pass)),
               .zfail_bf = advk_stencil_op(static_cast<VkStencilOp>(dyn->ds.stencil.back.op.depth_fail)),
            ),
            A6XX_RB_STENCIL_MASK(
               .mask = dyn->ds.stencil.front.compare_mask,
               .bfmask = dyn->ds.stencil.back.compare_mask,
            ),
            A6XX_RB_STENCIL_WRITE_MASK(
               .wrmask = dyn->ds.stencil.front.write_mask,
               .bfwrmask = dyn->ds.stencil.back.write_mask,
            ),
            A6XX_RB_STENCIL_REF_CNTL(
               .ref = dyn->ds.stencil.front.reference,
               .bfref = dyn->ds.stencil.back.reference,
            ),
         );
      }
   }

   /* Color Blend & Logic Op */
   if (cb_dirty) {
      bool logic_op_en = dyn->cb.logic_op_enable;
      VkLogicOp logic_op = static_cast<VkLogicOp>(dyn->cb.logic_op);
      enum a3xx_rop_code rop = logic_op_en ? advk_rop_code(logic_op) : ROP_COPY;
      bool rop_reads_dst = logic_op_en && advk_rop_reads_dst(logic_op);

      uint32_t blend_en_mask = 0;
      uint32_t blend_reads_dest_mask = 0;
      uint32_t lrz_color_comp_mask = 0;
      uint32_t emit_rts = MAX2(cmd->render.color_count, cmd->last_cb_mrt_count);
      emit_rts = MIN2(emit_rts, (uint32_t)ADVK_MAX_RTS);
      for (uint32_t i = 0; i < emit_rts; i++) {
         bool rt_valid = (i < cmd->render.color_count) &&
                         (cmd->render.color_formats[i] != VK_FORMAT_UNDEFINED) &&
                         (dyn->cal.color_map[i] != MESA_VK_ATTACHMENT_UNUSED);
         bool rt_is_float = rt_valid &&
                            util_format_is_float(vk_format_to_pipe_format(cmd->render.color_formats[i]));
         bool rt_rop_en = rt_valid && logic_op_en && !rt_is_float;
         bool enabled = rt_valid && !logic_op_en &&
                        (i < dyn->cb.attachment_count) && dyn->cb.attachments[i].blend_enable;
         uint32_t wmask = 0;
         if (rt_valid) {
            wmask = (i < dyn->cb.attachment_count)
                       ? ((dyn->cb.color_write_enables & BITFIELD_BIT(i))
                             ? dyn->cb.attachments[i].write_mask
                             : 0u)
                       : 0xfu;
         }
         if (enabled) {
            blend_en_mask |= (1u << i);
            blend_reads_dest_mask |= (1u << i);
         }
         if (rt_rop_en && rop_reads_dst)
            blend_reads_dest_mask |= (1u << i);
         if (rt_valid)
            lrz_color_comp_mask |= (wmask & 0xfu) << (i * 4);
         advk_cs_emit_regs(cs,
            A6XX_RB_MRT_CONTROL(i,
               .color_blend_en = enabled,
               .alpha_blend_en = enabled,
               .rop_enable = rt_rop_en,
               .rop_code = rt_rop_en ? rop : ROP_COPY,
               .component_enable = wmask,
            ),
            A6XX_RB_MRT_BLEND_CONTROL(i,
               .rgb_src_factor = advk_blend_factor(dyn->cb.attachments[i].src_color_blend_factor),
               .rgb_blend_opcode = advk_blend_op(dyn->cb.attachments[i].color_blend_op),
               .rgb_dest_factor = advk_blend_factor(dyn->cb.attachments[i].dst_color_blend_factor),
               .alpha_src_factor = advk_blend_factor(dyn->cb.attachments[i].src_alpha_blend_factor),
               .alpha_blend_opcode = advk_blend_op(dyn->cb.attachments[i].alpha_blend_op),
               .alpha_dest_factor = advk_blend_factor(dyn->cb.attachments[i].dst_alpha_blend_factor),
            ),
         );
         if constexpr (CHIP >= A8XX) {
            advk_cs_emit_regs(cs, SP_MRT_BLEND_CNTL_REG(CHIP, i,
               .color_blend_en = enabled,
               .alpha_blend_en = enabled,
               .component_write_mask = wmask,
            ));
         }
      }

      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs, GRAS_LRZ_COLOR_COMP_MASK(CHIP, .dword = lrz_color_comp_mask));
      }
      cmd->last_cb_mrt_count = cmd->render.color_count;

      uint32_t eff_mrt_count = dyn->ms.alpha_to_coverage_enable
                                  ? MAX2(cmd->render.color_count, 1u)
                                  : cmd->render.color_count;
      bool dual_src_blend = advk_blend_state_is_dual_src(dyn);
      uint32_t sample_mask = BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_MS_SAMPLE_MASK)
                                ? dyn->ms.sample_mask : 0xffffu;

      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs,
            A6XX_SP_PS_MRT_CNTL(.mrt = eff_mrt_count),
            A6XX_RB_PS_MRT_CNTL(.mrt = eff_mrt_count),
            A6XX_RB_BLEND_CONSTANT_RED_FP32(dyn->cb.blend_constants[0]),
            A6XX_RB_BLEND_CONSTANT_GREEN_FP32(dyn->cb.blend_constants[1]),
            A6XX_RB_BLEND_CONSTANT_BLUE_FP32(dyn->cb.blend_constants[2]),
            A6XX_RB_BLEND_CONSTANT_ALPHA_FP32(dyn->cb.blend_constants[3]),
            A6XX_RB_BLEND_CNTL(
               .blend_reads_dest = blend_reads_dest_mask,
               .independent_blend = true,
               .dual_color_in_enable = dual_src_blend,
               .alpha_to_coverage = dyn->ms.alpha_to_coverage_enable,
               .alpha_to_one = dyn->ms.alpha_to_one_enable,
               .sample_mask = sample_mask,
            ),
            SP_BLEND_CNTL(CHIP,
               .enable_blend = blend_en_mask,
               .independent_blend_en = true,
               .dual_color_in_enable = dual_src_blend,
               .alpha_to_coverage = dyn->ms.alpha_to_coverage_enable,
               .alpha_to_one = dyn->ms.alpha_to_one_enable,
            ),
         );
      } else {
         advk_cs_emit_regs(cs,
            A6XX_SP_PS_MRT_CNTL(.mrt = eff_mrt_count),
            A6XX_RB_PS_MRT_CNTL(.mrt = eff_mrt_count),
            A6XX_RB_BLEND_CONSTANT_RED_FP32(dyn->cb.blend_constants[0]),
            A6XX_RB_BLEND_CONSTANT_GREEN_FP32(dyn->cb.blend_constants[1]),
            A6XX_RB_BLEND_CONSTANT_BLUE_FP32(dyn->cb.blend_constants[2]),
            A6XX_RB_BLEND_CONSTANT_ALPHA_FP32(dyn->cb.blend_constants[3]),
            A6XX_RB_BLEND_CNTL(
               .blend_reads_dest = blend_reads_dest_mask,
               .independent_blend = true,
               .dual_color_in_enable = dual_src_blend,
               .alpha_to_coverage = dyn->ms.alpha_to_coverage_enable,
               .alpha_to_one = dyn->ms.alpha_to_one_enable,
               .sample_mask = sample_mask,
            ),
            SP_BLEND_CNTL(CHIP,
               .enable_blend = blend_en_mask,
               .independent_blend_en = true,
               .dual_color_in_enable = dual_src_blend,
               .alpha_to_coverage = dyn->ms.alpha_to_coverage_enable,
            ),
         );
      }
   }

   vk_dynamic_graphics_state_clear_dirty(dyn);
}

template <chip CHIP>
static void
advk_emit_draw_common(struct advk_cmd_buffer *cmd,
                      int32_t vertex_offset,
                      uint32_t first_instance,
                      bool indexed,
                      uint32_t draw_id = 0,
                      bool emit_vfd_offsets = true)
{
   struct advk_pipeline *pipe = cmd->graphics_pipeline;
   struct advk_cs *cs = advk_draw_cs(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   cmd->last_op_was_a2d = false;

   if (cmd->render.use_gmem && (pipe->has_feedback_loop || dyn->feedback_loops != 0))
      cmd->render.force_sysmem = true;

   bool pipe_changed = cmd->graphics_pipeline_dirty ||
                       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP);
   if (pipe_changed) {
      advk_emit_vs_fs_and_linkage<CHIP>(cmd);
      cmd->graphics_pipeline_dirty = false;
   }

   if (cmd->vfd_dirty || pipe_changed ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI) ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDINGS_VALID) ||
       BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES)) {
      advk_emit_vfd<CHIP>(cmd);
      cmd->vfd_dirty = false;
   }

   advk_emit_dynamic_gfx_state<CHIP>(cmd, pipe_changed);

   /* A7xx/A8xx Native Immediate Shared Constants (`SP_SHARED_CONSTANT_GFX` +
    * IR-Next Early Preamble `stsc.u32`): single dirty-range PKT4 shared by
    * VS, BVS, and FS, with hardware persistence across all draws! */
   uint32_t need_dw = 0;
   if (pipe->vs) need_dw = MAX2(need_dw, pipe->vs->push_consts_dwords);
   if (pipe->bs) need_dw = MAX2(need_dw, pipe->bs->push_consts_dwords);
   if (pipe->fs) need_dw = MAX2(need_dw, pipe->fs->push_consts_dwords);
   if (need_dw > 0) {
      uint64_t need_mask = (need_dw >= 64u) ? ~0ull : ((1ull << need_dw) - 1ull);
      uint64_t todo = cmd->gfx_push_dirty_dwords & need_mask;
      if (todo) {
         uint32_t lo = (uint32_t)__builtin_ctzll(todo);
         uint32_t hi = 64u - (uint32_t)__builtin_clzll(todo);
         uint32_t cnt = hi - lo;
         uint32_t reg_base = (CHIP >= A8XX) ? REG_A8XX_SP_SHARED_CONSTANT_GFX(0)
                                            : REG_A7XX_SP_SHARED_CONSTANT_GFX(0);
         advk_cs_emit_pkt4(cs, reg_base + lo, cnt);
         advk_cs_emit_array(cs,
                            reinterpret_cast<const uint32_t *>(cmd->push_constants) + lo,
                            cnt);
         uint64_t cleared = (cnt >= 64u) ? ~0ull : (((1ull << cnt) - 1ull) << lo);
         cmd->gfx_push_dirty_dwords &= ~cleared;
         cmd->render.diag_push_emits++;
      }
   }
   cmd->graphics_push_dirty = false;

   /* FS Discard Rectangles UBO (VK_EXT_discard_rectangles). */
   if (pipe->fs && pipe->fs->discard_rect_ubo_idx >= 0) {
      int32_t dr_data[20] = {};
      dr_data[0] = dyn->dr.enable ? 1 : 0;
      dr_data[1] = (dyn->dr.mode == VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT) ? 1 : 0;
      uint32_t rcnt = MIN2(dyn->dr.rectangle_count, 4u);
      dr_data[2] = (int32_t)rcnt;
      dr_data[3] = 0;
      for (uint32_t r = 0; r < rcnt; r++) {
         int64_t x0 = dyn->dr.rectangles[r].offset.x;
         int64_t y0 = dyn->dr.rectangles[r].offset.y;
         int64_t x1 = x0 + (int64_t)dyn->dr.rectangles[r].extent.width;
         int64_t y1 = y0 + (int64_t)dyn->dr.rectangles[r].extent.height;
         dr_data[4 + r * 4 + 0] = (int32_t)CLAMP(x0, (int64_t)INT32_MIN, (int64_t)INT32_MAX);
         dr_data[4 + r * 4 + 1] = (int32_t)CLAMP(y0, (int64_t)INT32_MIN, (int64_t)INT32_MAX);
         dr_data[4 + r * 4 + 2] = (int32_t)CLAMP(x1, (int64_t)INT32_MIN, (int64_t)INT32_MAX);
         dr_data[4 + r * 4 + 3] = (int32_t)CLAMP(y1, (int64_t)INT32_MIN, (int64_t)INT32_MAX);
      }
      struct advk_cs_alloc dr_alloc = {};
      if (advk_cs_alloc_data(&cmd->sub_cs, 20u, 4, &dr_alloc) == VK_SUCCESS) {
         memcpy(dr_alloc.map, dr_data, sizeof(dr_data));
         advk_gfx_load_ubo(cs, CP_LOAD_STATE6_FRAG, SB6_FS_SHADER,
                           (uint32_t)pipe->fs->discard_rect_ubo_idx,
                           dr_alloc.iova, sizeof(dr_data));
      }
   }

   /* VS Driver Params (UBO or direct const file: base_vertex, base_instance, draw_id, is_indexed). */
   int32_t vs_dp_idx = pipe->vs ? pipe->vs->const_state.driver_params_ubo.idx : -1;
   int32_t bs_dp_idx = pipe->bs ? pipe->bs->const_state.driver_params_ubo.idx : -1;
   bool vs_dp_consts = pipe->vs && vs_dp_idx < 0 &&
                       pipe->vs->const_state.num_driver_params > 0 &&
                       pipe->vs->const_state.allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4 > 0;
   if (vs_dp_idx >= 0 || bs_dp_idx >= 0 || vs_dp_consts) {
      struct ir3_driver_params_vs dp = {};
      dp.draw_id = draw_id;
      dp.vtxid_base = (uint32_t)vertex_offset;
      dp.instid_base = first_instance;
      dp.is_indexed_draw = indexed ? ~0u : 0u;
      if (vs_dp_idx >= 0 || bs_dp_idx >= 0) {
         bool same_dp = cmd->last_vs_dp_valid &&
                        cmd->last_vs_dp_draw_id == dp.draw_id &&
                        cmd->last_vs_dp_vtxid_base == dp.vtxid_base &&
                        cmd->last_vs_dp_instid_base == dp.instid_base &&
                        cmd->last_vs_dp_is_indexed == dp.is_indexed_draw;
         uint64_t dp_iova = same_dp ? cmd->last_vs_dp_iova : 0;
         if (!same_dp) {
            struct advk_cs_alloc dp_alloc = {};
            if (advk_cs_alloc_data(&cmd->sub_cs, sizeof(dp) / 4u, 4, &dp_alloc) == VK_SUCCESS) {
               memcpy(dp_alloc.map, &dp, sizeof(dp));
               dp_iova = dp_alloc.iova;
               cmd->last_vs_dp_valid = true;
               cmd->last_vs_dp_draw_id = dp.draw_id;
               cmd->last_vs_dp_vtxid_base = dp.vtxid_base;
               cmd->last_vs_dp_instid_base = dp.instid_base;
               cmd->last_vs_dp_is_indexed = dp.is_indexed_draw;
               cmd->last_vs_dp_iova = dp_iova;
               cmd->last_vs_dp_ubo_idx = -1;
            }
         }
         if (dp_iova) {
            bool need_load_vs = (vs_dp_idx >= 0) &&
                                (!same_dp || pipe_changed || cmd->last_vs_dp_ubo_idx != vs_dp_idx);
            if (need_load_vs) {
               advk_gfx_load_ubo(cs, CP_LOAD_STATE6_GEOM, SB6_VS_SHADER,
                                 (uint32_t)vs_dp_idx, dp_iova, sizeof(dp));
               cmd->last_vs_dp_ubo_idx = vs_dp_idx;
            }
            if (bs_dp_idx >= 0 && bs_dp_idx != vs_dp_idx &&
                (!same_dp || pipe_changed)) {
               advk_gfx_load_ubo(cs, CP_LOAD_STATE6_GEOM, SB6_VS_SHADER,
                                 (uint32_t)bs_dp_idx, dp_iova, sizeof(dp));
            }
         }
      }
      if (vs_dp_consts) {
         uint32_t dp_off = pipe->vs->const_state.allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
         uint32_t dp_vec4 = pipe->vs->const_state.allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4;
         bool same_dp_c = emit_vfd_offsets &&
                          cmd->last_vs_dp_valid &&
                          !pipe_changed &&
                          cmd->last_vs_dp_draw_id == dp.draw_id &&
                          cmd->last_vs_dp_vtxid_base == dp.vtxid_base &&
                          cmd->last_vs_dp_instid_base == dp.instid_base &&
                          cmd->last_vs_dp_is_indexed == dp.is_indexed_draw &&
                          cmd->last_vs_dp_ubo_idx == (int32_t)dp_off;
         if (!same_dp_c) {
            advk_gfx_load_consts_direct(cs, CP_LOAD_STATE6_GEOM, SB6_VS_SHADER,
                                        dp_off, reinterpret_cast<const uint32_t *>(&dp), dp_vec4);
            cmd->last_vs_dp_valid = emit_vfd_offsets;
            cmd->last_vs_dp_draw_id = dp.draw_id;
            cmd->last_vs_dp_vtxid_base = dp.vtxid_base;
            cmd->last_vs_dp_instid_base = dp.instid_base;
            cmd->last_vs_dp_is_indexed = dp.is_indexed_draw;
            cmd->last_vs_dp_ubo_idx = (int32_t)dp_off;
         }
      }
   }

   /* Bindless graphics descriptor sets (sets 0..6 + dynamic set 7), coalesced
    * into a single PKT4 when the bound shaders actually use bindless resources. */
   if (cmd->graphics_desc.dirty) {
      bool uses_bindless =
         (pipe->vs && (pipe->vs->variant->bindless_tex || pipe->vs->variant->bindless_samp ||
                       pipe->vs->variant->bindless_ibo || pipe->vs->variant->bindless_ubo)) ||
         (pipe->fs && (pipe->fs->variant->bindless_tex || pipe->fs->variant->bindless_samp ||
                       pipe->fs->variant->bindless_ibo || pipe->fs->variant->bindless_ubo));
      if (uses_bindless) {
         advk_materialize_dynamic_set(cmd, pipe, &cmd->graphics_desc);
         uint64_t va[8];
         for (uint32_t s = 0; s < ADVK_MAX_SETS; s++)
            va[s] = cmd->graphics_desc.sets[s] ? cmd->graphics_desc.sets[s]->iova : 0;
         va[ADVK_DYNAMIC_SET_IDX] = cmd->graphics_desc.dynamic_iova;
         if (!cmd->last_gfx_desc_valid ||
             memcmp(cmd->last_gfx_desc_va, va, sizeof(va)) != 0) {
            advk_cs_emit_regs(cs,
               SP_GFX_BINDLESS_BASE_DESCRIPTOR(CHIP, 0, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[0]),
               SP_GFX_BINDLESS_BASE_DESCRIPTOR(CHIP, 1, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[1]),
               SP_GFX_BINDLESS_BASE_DESCRIPTOR(CHIP, 2, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[2]),
               SP_GFX_BINDLESS_BASE_DESCRIPTOR(CHIP, 3, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[3]),
               SP_GFX_BINDLESS_BASE_DESCRIPTOR(CHIP, 4, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[4]),
               SP_GFX_BINDLESS_BASE_DESCRIPTOR(CHIP, 5, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[5]),
               SP_GFX_BINDLESS_BASE_DESCRIPTOR(CHIP, 6, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[6]),
               SP_GFX_BINDLESS_BASE_DESCRIPTOR(CHIP, 7, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[7]),
            );
            advk_cs_emit_bindless_invalidate<CHIP>(cs, true, false);
            memcpy(cmd->last_gfx_desc_va, va, sizeof(va));
            cmd->last_gfx_desc_valid = true;
            cmd->render.diag_desc_emits++;
         }
         cmd->graphics_desc.dirty = false;
      }
   }

   if (emit_vfd_offsets) {
      uint32_t voff = (uint32_t)vertex_offset;
      if (!cmd->vfd_offsets_valid ||
          cmd->last_vertex_offset != voff ||
          cmd->last_first_instance != first_instance) {
         advk_cs_emit_regs(cs,
            A6XX_VFD_INDEX_OFFSET(voff),
            A6XX_VFD_INSTANCE_START_OFFSET(first_instance),
         );
         cmd->last_vertex_offset = voff;
         cmd->last_first_instance = first_instance;
         cmd->vfd_offsets_valid = true;
      }
   }
}

static inline uint64_t
advk_est_prim_count(VkPrimitiveTopology topo, uint32_t vtx_count, uint32_t inst_count)
{
   uint64_t prims;
   switch (topo) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      prims = vtx_count;
      break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      prims = vtx_count / 2u;
      break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      prims = vtx_count > 1u ? (vtx_count - 1u) : 1u;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      prims = vtx_count > 2u ? (vtx_count - 2u) : 1u;
      break;
   default:
      prims = vtx_count / 3u;
      break;
   }
   return MAX2(prims, UINT64_C(1)) * inst_count;
}

template <chip CHIP>
static void
advk_draw_hw(struct advk_cmd_buffer *cmd,
             uint32_t vertex_count,
             uint32_t instance_count,
             uint32_t first_vertex,
             uint32_t first_instance,
             uint32_t draw_id = 0)
{
   if (!cmd->graphics_pipeline || !cmd->graphics_pipeline->vs)
      return;
   if (vertex_count == 0 || instance_count == 0)
      return;

   if (cmd->device->instance->debug_flags & ADVK_DEBUG_CS) {
      mesa_logi("[ADVK:CS] Draw vtx=%u inst=%u first=%u firstInst=%u topo=%u",
                vertex_count, instance_count, first_vertex, first_instance,
                cmd->vk.dynamic_graphics_state.ia.primitive_topology);
   }
   advk_emit_draw_common<CHIP>(cmd, (int32_t)first_vertex, first_instance, false, draw_id);

   enum pc_di_primtype ptype = advk_prim_type(
      static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology));
   uint32_t initiator =
      CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(ptype) |
      CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
      CP_DRAW_INDX_OFFSET_0_VIS_CULL(cmd->render.use_gmem ? USE_VISIBILITY : IGNORE_VISIBILITY);

   struct advk_cs *cs = advk_draw_cs(cmd);
   advk_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 3);
   advk_cs_emit(cs, initiator);
   advk_cs_emit(cs, instance_count);
   advk_cs_emit(cs, vertex_count);

   if (cmd->render.use_gmem) {
      cmd->render.vsc_draw_count += instance_count;
      cmd->render.vsc_prim_count += advk_est_prim_count(
         static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology),
         vertex_count, instance_count);
   }
   cmd->need_cache_flush = true;
}

template <chip CHIP>
static void
advk_draw_indexed_hw(struct advk_cmd_buffer *cmd,
                     uint32_t index_count,
                     uint32_t instance_count,
                     uint32_t first_index,
                     int32_t vertex_offset,
                     uint32_t first_instance,
                     uint32_t draw_id = 0)
{
   if (!cmd->graphics_pipeline || !cmd->graphics_pipeline->vs)
      return;
   if (index_count == 0 || instance_count == 0)
      return;
   uint64_t idx_iova = cmd->index_iova ? cmd->index_iova
                                       : advk_global_iova(cmd->device, seqno_dummy);
   uint32_t idx_size = cmd->index_iova ? cmd->index_size : 0;

   if (cmd->device->instance->debug_flags & ADVK_DEBUG_CS) {
      mesa_logi("[ADVK:CS] DrawIndexed idx=%u inst=%u firstIdx=%u vtxOff=%d firstInst=%u topo=%u idxType=%d",
                index_count, instance_count, first_index, vertex_offset, first_instance,
                cmd->vk.dynamic_graphics_state.ia.primitive_topology, (int)cmd->index_type);
   }
   advk_emit_draw_common<CHIP>(cmd, vertex_offset, first_instance, true, draw_id);

   enum pc_di_primtype ptype = advk_prim_type(
      static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology));
   uint32_t stride = advk_index_stride_bytes(cmd->index_type);
   uint32_t max_indices = idx_size / stride;
   uint32_t initiator =
      CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(ptype) |
      CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_DMA) |
      CP_DRAW_INDX_OFFSET_0_VIS_CULL(cmd->render.use_gmem ? USE_VISIBILITY : IGNORE_VISIBILITY) |
      CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(advk_index_size(cmd->index_type));

   struct advk_cs *cs = advk_draw_cs(cmd);
   advk_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 7);
   advk_cs_emit(cs, initiator);
   advk_cs_emit(cs, instance_count);
   advk_cs_emit(cs, index_count);
   advk_cs_emit(cs, first_index);
   advk_cs_emit_qw(cs, idx_iova);
   advk_cs_emit(cs, max_indices);

   if (cmd->render.use_gmem) {
      cmd->render.vsc_draw_count += instance_count;
      cmd->render.vsc_prim_count += advk_est_prim_count(
         static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology),
         index_count, instance_count);
   }
   cmd->need_cache_flush = true;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDraw(VkCommandBuffer commandBuffer,
             uint32_t vertexCount,
             uint32_t instanceCount,
             uint32_t firstVertex,
             uint32_t firstInstance)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   ADVK_CALLX(cmd->device, advk_draw_hw)(
      cmd, vertexCount, instanceCount, firstVertex, firstInstance, 0);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawIndexed(VkCommandBuffer commandBuffer,
                    uint32_t indexCount,
                    uint32_t instanceCount,
                    uint32_t firstIndex,
                    int32_t vertexOffset,
                    uint32_t firstInstance)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   ADVK_CALLX(cmd->device, advk_draw_indexed_hw)(
      cmd, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance, 0);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawMultiEXT(VkCommandBuffer commandBuffer,
                     uint32_t drawCount,
                     const VkMultiDrawInfoEXT *pVertexInfo,
                     uint32_t instanceCount,
                     uint32_t firstInstance,
                     uint32_t stride)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   const uint8_t *ptr = reinterpret_cast<const uint8_t *>(pVertexInfo);
   for (uint32_t i = 0; i < drawCount; i++) {
      const auto *di = reinterpret_cast<const VkMultiDrawInfoEXT *>(ptr + (size_t)i * stride);
      ADVK_CALLX(cmd->device, advk_draw_hw)(
         cmd, di->vertexCount, instanceCount, di->firstVertex, firstInstance, i);
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer,
                            uint32_t drawCount,
                            const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                            uint32_t instanceCount,
                            uint32_t firstInstance,
                            uint32_t stride,
                            const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   const uint8_t *ptr = reinterpret_cast<const uint8_t *>(pIndexInfo);
   for (uint32_t i = 0; i < drawCount; i++) {
      const auto *di = reinterpret_cast<const VkMultiDrawIndexedInfoEXT *>(ptr + (size_t)i * stride);
      int32_t voff = pVertexOffset ? *pVertexOffset : di->vertexOffset;
      ADVK_CALLX(cmd->device, advk_draw_indexed_hw)(
         cmd, di->indexCount, instanceCount, di->firstIndex, voff, firstInstance, i);
   }
}

template <chip CHIP>
static void
advk_draw_indirect_hw(struct advk_cmd_buffer *cmd,
                      uint64_t indirect_va,
                      uint64_t count_va,
                      uint32_t draw_count,
                      uint32_t stride,
                      bool indexed)
{
   if (!cmd->graphics_pipeline || !cmd->graphics_pipeline->vs || draw_count == 0)
      return;
   uint64_t idx_iova = cmd->index_iova ? cmd->index_iova
                                       : advk_global_iova(cmd->device, seqno_dummy);
   uint32_t idx_size = cmd->index_iova ? cmd->index_size : 0;

   /* Indirect draw primitive counts are GPU-generated; disable HW binning
    * for this pass and promote multi-tile passes to Sysmem so heavy indirect
    * geometry never replays un-binned across N tiles. */
   if (cmd->render.use_gmem) {
      cmd->render.can_hw_bin = false;
      uint32_t nbins = (cmd->render.tile_x_end - cmd->render.tile_x_start) *
                       (cmd->render.tile_y_end - cmd->render.tile_y_start);
      if (nbins >= 2 && !(cmd->device->instance->debug_flags & ADVK_DEBUG_GMEM))
         cmd->render.force_sysmem = true;
   }

   advk_emit_draw_common<CHIP>(cmd, 0, 0, indexed, 0, /*emit_vfd_offsets=*/false);

   uint32_t dst_off = 0;
   const struct ir3_const_state *vs_cs = &cmd->graphics_pipeline->vs->const_state;
   if (vs_cs->driver_params_ubo.idx < 0 &&
       vs_cs->num_driver_params > 0 &&
       vs_cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4 > 0) {
      uint32_t off = vs_cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
      if (off > 0 && off <= 0x3fffu)
         dst_off = off;
   }

   enum pc_di_primtype ptype = advk_prim_type(
      static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology));
   uint32_t initiator =
      CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(ptype) |
      CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(indexed ? DI_SRC_SEL_DMA : DI_SRC_SEL_AUTO_INDEX) |
      CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY);
   uint32_t max_indices = 0;
   if (indexed) {
      initiator |= CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(advk_index_size(cmd->index_type));
      max_indices = idx_size / advk_index_stride_bytes(cmd->index_type);
   }

   struct advk_cs *cs = advk_draw_cs(cmd);
   if (count_va) {
      enum a6xx_draw_indirect_opcode op =
         indexed ? INDIRECT_OP_INDIRECT_COUNT_INDEXED : INDIRECT_OP_INDIRECT_COUNT;
      advk_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, indexed ? 11 : 8);
      advk_cs_emit(cs, initiator);
      advk_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(op) |
                       A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      advk_cs_emit(cs, draw_count);
      if (indexed) {
         advk_cs_emit_qw(cs, idx_iova);
         advk_cs_emit(cs, max_indices);
      }
      advk_cs_emit_qw(cs, indirect_va);
      advk_cs_emit_qw(cs, count_va);
      advk_cs_emit(cs, stride);
   } else {
      enum a6xx_draw_indirect_opcode op =
         indexed ? INDIRECT_OP_INDEXED : INDIRECT_OP_NORMAL;
      advk_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, indexed ? 9 : 6);
      advk_cs_emit(cs, initiator);
      advk_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(op) |
                       A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      advk_cs_emit(cs, draw_count);
      if (indexed) {
         advk_cs_emit_qw(cs, idx_iova);
         advk_cs_emit(cs, max_indices);
      }
      advk_cs_emit_qw(cs, indirect_va);
      advk_cs_emit(cs, stride);
   }

   /* CP_DRAW_INDIRECT_MULTI updates VFD_INDEX_OFFSET, VFD_INSTANCE_START_OFFSET,
    * and c[dst_off] from the indirect buffer; force the next direct draw to
    * re-emit both VFD offsets and VS driver params! */
   cmd->vfd_offsets_valid = false;
   cmd->last_vs_dp_valid = false;
   cmd->need_cache_flush = true;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawIndirect(VkCommandBuffer commandBuffer,
                     VkBuffer _buffer,
                     VkDeviceSize offset,
                     uint32_t drawCount,
                     uint32_t stride)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, buf, _buffer);
   if (!buf)
      return;
   ADVK_CALLX(cmd->device, advk_draw_indirect_hw)(
      cmd, buf->iova + offset, 0, drawCount, stride, false);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer,
                            VkBuffer _buffer,
                            VkDeviceSize offset,
                            uint32_t drawCount,
                            uint32_t stride)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, buf, _buffer);
   if (!buf)
      return;
   ADVK_CALLX(cmd->device, advk_draw_indirect_hw)(
      cmd, buf->iova + offset, 0, drawCount, stride, true);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawIndirectCount(VkCommandBuffer commandBuffer,
                          VkBuffer _buffer,
                          VkDeviceSize offset,
                          VkBuffer _countBuffer,
                          VkDeviceSize countBufferOffset,
                          uint32_t maxDrawCount,
                          uint32_t stride)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, buf, _buffer);
   VK_FROM_HANDLE(advk_buffer, cbuf, _countBuffer);
   if (!buf || !cbuf)
      return;
   ADVK_CALLX(cmd->device, advk_draw_indirect_hw)(
      cmd, buf->iova + offset, cbuf->iova + countBufferOffset,
      maxDrawCount, stride, false);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawIndexedIndirectCount(VkCommandBuffer commandBuffer,
                                 VkBuffer _buffer,
                                 VkDeviceSize offset,
                                 VkBuffer _countBuffer,
                                 VkDeviceSize countBufferOffset,
                                 uint32_t maxDrawCount,
                                 uint32_t stride)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, buf, _buffer);
   VK_FROM_HANDLE(advk_buffer, cbuf, _countBuffer);
   if (!buf || !cbuf)
      return;
   ADVK_CALLX(cmd->device, advk_draw_indirect_hw)(
      cmd, buf->iova + offset, cbuf->iova + countBufferOffset,
      maxDrawCount, stride, true);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawIndirect2KHR(VkCommandBuffer commandBuffer,
                         const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pInfo || !pInfo->addressRange.address)
      return;
   ADVK_CALLX(cmd->device, advk_draw_indirect_hw)(
      cmd, pInfo->addressRange.address, 0,
      pInfo->drawCount, (uint32_t)pInfo->addressRange.stride, false);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawIndexedIndirect2KHR(VkCommandBuffer commandBuffer,
                                const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pInfo || !pInfo->addressRange.address)
      return;
   ADVK_CALLX(cmd->device, advk_draw_indirect_hw)(
      cmd, pInfo->addressRange.address, 0,
      pInfo->drawCount, (uint32_t)pInfo->addressRange.stride, true);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawIndirectCount2KHR(VkCommandBuffer commandBuffer,
                              const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pInfo || !pInfo->addressRange.address || !pInfo->countAddressRange.address)
      return;
   ADVK_CALLX(cmd->device, advk_draw_indirect_hw)(
      cmd, pInfo->addressRange.address, pInfo->countAddressRange.address,
      pInfo->maxDrawCount, (uint32_t)pInfo->addressRange.stride, false);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDrawIndexedIndirectCount2KHR(VkCommandBuffer commandBuffer,
                                     const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pInfo || !pInfo->addressRange.address || !pInfo->countAddressRange.address)
      return;
   ADVK_CALLX(cmd->device, advk_draw_indirect_hw)(
      cmd, pInfo->addressRange.address, pInfo->countAddressRange.address,
      pInfo->maxDrawCount, (uint32_t)pInfo->addressRange.stride, true);
}
