/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK A7xx/A8xx Graphics Pipeline, Dynamic Rendering (Sysmem) & Draw Engine.
 * Compiles VS & FS directly via Rust IR-Next (ZERO legacy ir3 / Turnip!).
 */

#include "advk_private.h"

#include "util/format/u_format.h"
#include "util/format/u_format_pack.h"
#include "util/format_r11g11b10f.h"
#include "util/format_rgb9e5.h"
#include "util/format_srgb.h"
#include "vk_format.h"
#include "vk_pipeline.h"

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

      struct advk_pipeline *pipe = static_cast<struct advk_pipeline *>(
         vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipe),
                          VK_OBJECT_TYPE_PIPELINE));
      if (!pipe) {
         pPipelines[i] = VK_NULL_HANDLE;
         final_res = VK_ERROR_OUT_OF_HOST_MEMORY;
         continue;
      }

      pipe->bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
      pipe->push_constant_size = advk_compute_push_constant_size(layout);
      pipe->total_dynamic_slots =
         advk_compute_dynamic_slot_layout(layout, pipe->dynamic_slot_base);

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

      vk_dynamic_graphics_state_init(&pipe->dynamic_state);
      pipe->dynamic_state.vi = &pipe->vi_storage;
      vk_dynamic_graphics_state_fill(&pipe->dynamic_state, &state);

      VkPipelineCreateFlags2KHR flags = vk_graphics_pipeline_create_flags(ci);
      for (uint32_t s = 0; s < ci->stageCount; s++) {
         const VkPipelineShaderStageCreateInfo *si = &ci->pStages[s];
         if (si->stage == VK_SHADER_STAGE_VERTEX_BIT) {
            res = advk_compile_stage(dev, flags, si, layout,
                                     pipe->dynamic_slot_base,
                                     pipe->push_constant_size, &pipe->vs);
         } else if (si->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            res = advk_compile_stage(dev, flags, si, layout,
                                     pipe->dynamic_slot_base,
                                     pipe->push_constant_size, &pipe->fs);
         } else {
            res = VK_ERROR_FEATURE_NOT_PRESENT;
         }
         if (res != VK_SUCCESS)
            break;
      }

      if (res != VK_SUCCESS || !pipe->vs) {
         advk_shader_destroy(dev, pipe->vs);
         advk_shader_destroy(dev, pipe->fs);
         vk_object_free(&dev->vk, pAllocator, pipe);
         pPipelines[i] = VK_NULL_HANDLE;
         final_res = res != VK_SUCCESS ? res : VK_ERROR_UNKNOWN;
         continue;
      }

      pPipelines[i] = advk_pipeline_to_handle(pipe);
   }

   return final_res;
}

/* =========================================================================
 * Dynamic Rendering (A7xx/A8xx Sysmem Direct Rendering)
 * ========================================================================= */

template <chip CHIP>
static void
advk_emit_sysmem_render_targets(struct advk_cmd_buffer *cmd)
{
   struct advk_cs *cs = &cmd->cs;
   struct advk_render_state *rs = &cmd->render;
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);

   /* Ensure CCU is partitioned for Sysmem and prior compute / A2D clears are visible to RB. */
   advk_emit_ccu_config(cmd, false);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_CLEAN);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_INVALIDATE);
   advk_cs_emit_wfi(cs);

   /* Configure A7xx/A8xx Direct Sysmem Render Mode on BR thread (primary IB1 only). */
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, true);

   uint32_t win_x0 = (uint32_t)rs->render_area.offset.x;
   uint32_t win_y0 = (uint32_t)rs->render_area.offset.y;
   uint32_t win_x1 = win_x0 + MAX2(rs->render_area.extent.width, 1u) - 1;
   uint32_t win_y1 = win_y0 + MAX2(rs->render_area.extent.height, 1u) - 1;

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
         .force_lrz_write_dis = true,
         .buffers_location = BUFFERS_IN_SYSMEM,
         .lrz_feedback_zmode_mask = LRZ_FEEDBACK_NONE,
         .force_lrz_dis = true,
      ),
      RB_CNTL(CHIP,
         .binw = 0,
         .binh = 0,
         .render_mode = RENDERING_PASS,
         .force_lrz_write_dis = true,
         .buffers_location = BUFFERS_IN_SYSMEM,
         .lrz_feedback_zmode_mask = LRZ_FEEDBACK_NONE,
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

   advk_cs_emit_regs(cs,
      A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS),
      GRAS_SC_CNTL(CHIP,
         .single_prim_mode = NO_FLUSH,
         .ccusinglecachelinesize = 2,
      ),
      A6XX_TPL1_RAS_MSAA_CNTL(.samples = MSAA_ONE),
      A6XX_TPL1_DEST_MSAA_CNTL(.samples = MSAA_ONE, .msaa_disable = true),
      GRAS_SC_RAS_MSAA_CNTL(CHIP, .samples = MSAA_ONE),
      GRAS_SC_DEST_MSAA_CNTL(CHIP, .samples = MSAA_ONE, .msaa_disable = true),
      A6XX_RB_RAS_MSAA_CNTL(.samples = MSAA_ONE),
      A6XX_RB_DEST_MSAA_CNTL(.samples = MSAA_ONE, .msaa_disable = true),
      GRAS_SC_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = false),
      A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = false),
      A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false),
      A6XX_RB_DITHER_CNTL(),
      SP_DITHER_CNTL(CHIP),
      A6XX_RB_VRS_CONFIG(),
      SP_VRS_CONFIG(CHIP),
      GRAS_VRS_CONFIG(CHIP),
      GRAS_LRZ_CNTL(CHIP),
   );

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
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return false;
   if (pRenderingInfo->layerCount > 1 || pRenderingInfo->viewMask != 0)
      return false;
   if (pRenderingInfo->flags & (VK_RENDERING_SUSPENDING_BIT |
                                VK_RENDERING_RESUMING_BIT |
                                VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT))
      return false;
   if (rs->render_area.extent.width == 0 || rs->render_area.extent.height == 0 ||
       rs->render_area.offset.x < 0 || rs->render_area.offset.y < 0)
      return false;
   if (pdev->usable_gmem_size < 65536)
      return false;

   /* Collect active GMEM slots and validate eligibility. */
   bool has_any = false;
   bool has_cpp1 = false;
   uint32_t slot_cpps[ADVK_MAX_RTS + 2];
   uint32_t *slot_off_ptrs[ADVK_MAX_RTS + 2];
   uint32_t slot_count = 0;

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
      slot_cpps[slot_count] = cpp;
      slot_off_ptrs[slot_count] = &rs->color[i].gmem_offset;
      slot_count++;
      has_any = true;
      if (cpp == 1)
         has_cpp1 = true;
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
      if (dv->image->vk.samples > VK_SAMPLE_COUNT_1_BIT ||
          dv->view.RB_RESOLVE_SYSTEM_BUFFER_INFO == 0 ||
          !advk_gmem_render_area_aligned(pdev, &rs->render_area, dv))
         return false;
      enum pipe_format dpfmt = vk_format_to_pipe_format(dv->vk.format);
      uint32_t dcpp = (dv->image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
                         ? 4u
                         : util_format_get_blocksize(dpfmt);
      rs->depth.cpp = dcpp;
      slot_cpps[slot_count] = dcpp;
      slot_off_ptrs[slot_count] = &rs->depth.gmem_offset;
      slot_count++;
      has_any = true;
   }

   /* Separate stencil slot (S8_UINT or plane 1 of D32_SFLOAT_S8_UINT) */
   if (rs->stencil.iview && rs->stencil.iview->image && !packed_d24s8_from_stencil) {
      enum pipe_format spfmt = vk_format_to_pipe_format(rs->stencil.iview->vk.format);
      if (spfmt == PIPE_FORMAT_S8_UINT || spfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
         if (rs->stencil.iview->image->vk.samples > VK_SAMPLE_COUNT_1_BIT ||
             !advk_gmem_render_area_aligned(pdev, &rs->render_area, rs->stencil.iview))
            return false;
         rs->stencil.cpp = 1;
         slot_cpps[slot_count] = 1;
         slot_off_ptrs[slot_count] = &rs->stencil.gmem_offset;
         slot_count++;
         has_any = true;
         has_cpp1 = true;
      }
   }

   if (!has_any)
      return false;

   /* Compute tile dimensions & GMEM offsets fitting within usable_gmem_size.
    * Note: Adreno 830 (3-slice) has tile_align_w = 96 (non-power-of-two!), so
    * ALL tile width and GMEM block alignments MUST use ALIGN_NPOT! */
   uint32_t align_w = MAX2(pdev->info->tile_align_w, 32u);
   uint32_t align_h = MAX2(pdev->info->tile_align_h, 16u);
   if (has_cpp1 && (align_w % 64) != 0)
      align_w *= 2;
   uint32_t gmem_align = MAX2(4096u, 8u * pdev->info->tile_align_w * pdev->info->tile_align_h);
   gmem_align = ALIGN_NPOT(gmem_align, 4096u);

   uint32_t rx0 = (uint32_t)rs->render_area.offset.x;
   uint32_t ry0 = (uint32_t)rs->render_area.offset.y;
   uint32_t rx1 = rx0 + rs->render_area.extent.width;
   uint32_t ry1 = ry0 + rs->render_area.extent.height;

   uint32_t max_w = pdev->info->tile_max_w ? pdev->info->tile_max_w : 1024u;
   uint32_t max_h = pdev->info->tile_max_h ? pdev->info->tile_max_h : 1024u;
   max_w = (max_w / align_w) * align_w;
   max_h = (max_h / align_h) * align_h;
   uint32_t tile_w = MAX2(MIN2(ALIGN_NPOT(rx1, align_w), max_w), align_w);
   uint32_t tile_h = MAX2(MIN2(ALIGN_NPOT(ry1, align_h), max_h), align_h);

   uint32_t offsets[ADVK_MAX_RTS + 2] = {};
   for (;;) {
      uint64_t off = 0;
      for (uint32_t s = 0; s < slot_count; s++) {
         uint64_t salign = ALIGN_NPOT(
            MAX2((uint64_t)gmem_align,
                 (uint64_t)slot_cpps[s] * pdev->info->tile_align_w * pdev->info->tile_align_h),
            (uint64_t)gmem_align);
         off = ALIGN_NPOT(off, salign);
         offsets[s] = (uint32_t)off;
         off += ALIGN_NPOT((uint64_t)tile_w * tile_h * slot_cpps[s], salign);
      }
      if (off <= pdev->usable_gmem_size)
         break;

      if (tile_w >= tile_h && tile_w > align_w) {
         tile_w = ALIGN_NPOT(MAX2(tile_w / 2, align_w), align_w);
      } else if (tile_h > align_h) {
         tile_h = ALIGN_NPOT(MAX2(tile_h / 2, align_h), align_h);
      } else if (tile_w > align_w) {
         tile_w = ALIGN_NPOT(MAX2(tile_w / 2, align_w), align_w);
      } else {
         return false;
      }
   }

   for (uint32_t s = 0; s < slot_count; s++)
      *slot_off_ptrs[s] = offsets[s];

   /* If stencil shares packed D24S8 with depth, mirror its gmem_offset. */
   if (rs->stencil.iview && rs->stencil.iview->image &&
       vk_format_to_pipe_format(rs->stencil.iview->vk.format) == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
      rs->stencil.gmem_offset = rs->depth.gmem_offset;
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
                        const struct advk_render_state *rs,
                        uint32_t bin_w,
                        uint32_t bin_h)
{
   advk_cs_emit_regs(cs,
      GRAS_SC_BIN_CNTL(CHIP,
         .binw = bin_w,
         .binh = bin_h,
         .render_mode = RENDERING_PASS,
         .force_lrz_write_dis = true,
         .buffers_location = BUFFERS_IN_GMEM,
         .lrz_feedback_zmode_mask = LRZ_FEEDBACK_NONE,
         .force_lrz_dis = true,
      ),
      RB_CNTL(CHIP,
         .binw = bin_w,
         .binh = bin_h,
         .render_mode = RENDERING_PASS,
         .force_lrz_write_dis = true,
         .buffers_location = BUFFERS_IN_GMEM,
         .lrz_feedback_zmode_mask = LRZ_FEEDBACK_NONE,
      ),
      RB_RESOLVE_CNTL_3(CHIP, .binw = bin_w, .binh = bin_h),
   );

   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs,
         TPL1_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h),
         TPL1_A2D_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h),
         SP_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h),
         RB_DEPTH_GMEM_DIMENSION(CHIP,
            .width = rs->depth.cpp ? bin_w : 0,
            .height = rs->depth.cpp ? bin_h : 0,
         ),
         RB_STENCIL_GMEM_DIMENSION(CHIP,
            .width = (rs->depth.cpp || rs->stencil.cpp) ? bin_w : 0,
            .height = (rs->depth.cpp || rs->stencil.cpp) ? bin_h : 0,
         ),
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

template <chip CHIP>
static void
advk_emit_gmem_render_targets(struct advk_cmd_buffer *cmd)
{
   struct advk_cs *cs = &cmd->cs;
   struct advk_render_state *rs = &cmd->render;

   advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, true);

   advk_cs_emit_regs(cs,
      RB_BUFFER_CNTL(CHIP, 0),
      RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_GMEM),
   );

   advk_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   advk_cs_emit(cs, 0);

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
      A6XX_RB_RAS_MSAA_CNTL(.samples = MSAA_ONE),
      A6XX_RB_DEST_MSAA_CNTL(.samples = MSAA_ONE, .msaa_disable = true),
      GRAS_SC_MSAA_SAMPLE_POS_CNTL(CHIP, .location_enable = false),
      A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = false),
      A6XX_RB_PS_SAMPLEFREQ_CNTL(.per_samp_mode = false),
      A6XX_RB_DITHER_CNTL(),
      SP_DITHER_CNTL(CHIP),
      A6XX_RB_VRS_CONFIG(),
      SP_VRS_CONFIG(CHIP),
      GRAS_VRS_CONFIG(CHIP),
      GRAS_LRZ_CNTL(CHIP),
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
advk_emit_gmem_blit_event(struct advk_cmd_buffer *cmd,
                          struct advk_cs *cs,
                          struct advk_image_view *iview,
                          bool sep_stencil_plane,
                          uint32_t gmem_offset,
                          uint32_t buffer_id,
                          enum a6xx_blit_event_type op_type,
                          uint32_t clear_mask,
                          const VkClearValue *clear_val,
                          uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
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
   enum a6xx_tile_mode tm = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
   uint32_t sys_info;
   if (sep_stencil_plane) {
      sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_TILE_MODE(tm) |
                 A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_SAMPLES(MSAA_ONE) |
                 A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT(FMT6_8_UINT) |
                 A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_SWAP(WZYX);
   } else {
      sys_info = iview->view.RB_RESOLVE_SYSTEM_BUFFER_INFO;
   }

   advk_cs_emit_regs(cs,
      A6XX_RB_RESOLVE_CNTL_0(0),
      A6XX_RB_RESOLVE_CNTL_1(.x = x0, .y = y0),
      A6XX_RB_RESOLVE_CNTL_2(.x = x1, .y = y1),
      A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(.samples = MSAA_ONE),
      A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(gmem_offset),
      A6XX_RB_RESOLVE_OPERATION(
         .type = op_type,
         .sample_0 = is_int || is_zs,
         .depth = is_zs,
         .clear_mask = clear_mask,
         .buffer_id = buffer_id,
      ),
   );

   if (op_type == BLIT_EVENT_CLEAR) {
      /* GMEM stores channels in canonical WZYX order; clear uses only COLOR_FORMAT. */
      uint32_t fmt_only = sys_info & A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT__MASK;
      advk_cs_emit_write_reg(cs, REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, fmt_only);
      advk_cs_emit_regs(cs,
         A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE(.qword = 0),
         A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(0),
         A6XX_RB_RESOLVE_SYSTEM_BUFFER_ARRAY_PITCH(0),
         A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE(.qword = 0),
         A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_PITCH(0),
      );

      uint32_t cdw[4] = {};
      if (clear_val)
         advk_pack_resolve_clear_value(clear_val, pfmt, cdw);
      advk_cs_emit_pkt4(cs, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, 4);
      advk_cs_emit_array(cs, cdw, 4);
   } else {
      uint64_t va = img->iova + plane_off + fdl_surface_offset(l, mip, layer);
      bool ubwc = !sep_stencil_plane && fdl_ubwc_enabled(l, mip);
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
   }

   advk_cs_emit_event<CHIP>(cs, advk_global_iova(cmd->device, seqno_dummy), FD_CCU_RESOLVE);
}

template <chip CHIP>
static void
advk_emit_gmem_clear_op(struct advk_cmd_buffer *cmd,
                        struct advk_cs *cs,
                        const struct advk_gmem_clear_op *cop,
                        uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
{
   struct advk_render_state *rs = &cmd->render;
   bool emitted = false;

   if ((cop->aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) &&
       cop->color_attachment < rs->color_count &&
       rs->color[cop->color_attachment].iview) {
      advk_emit_gmem_blit_event<CHIP>(
         cmd, cs, rs->color[cop->color_attachment].iview, false,
         rs->color[cop->color_attachment].gmem_offset,
         cop->color_attachment, BLIT_EVENT_CLEAR, 0xf,
         &cop->clear_value, x0, y0, x1, y1);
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
      advk_cs_emit_wfi(cs);
   }
}

template <chip CHIP>
static void
advk_emit_gmem_end_rendering_hw(struct advk_cmd_buffer *cmd)
{
   struct advk_cs *cs = &cmd->cs;
   struct advk_render_state *rs = &cmd->render;
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);

   /* Finalize the draw command stream entries recorded during this render pass. */
   advk_cs_end_entry(&cmd->draw_cs);

   /* Clean/invalidate sysmem caches only when prior GPU work or a CCU mode switch occurred. */
   if (rs->had_prior_work || cmd->ccu_mode != ADVK_CCU_GMEM) {
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_CLEAN);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_DEPTH);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_INVALIDATE);
      advk_cs_emit_wfi(cs);
      advk_emit_ccu_config(cmd, true);
   }
   advk_emit_gmem_render_targets<CHIP>(cmd);
   advk_emit_gmem_bin_size<CHIP>(cs, rs, rs->tile_w, rs->tile_h);
   advk_cs_emit_regs(cs, A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS));
   advk_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   advk_cs_emit(cs, 1);
   advk_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   advk_cs_emit(cs, 0);

   /* Determine packed D24S8 vs separate depth/stencil slots. */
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

   uint32_t rx0 = (uint32_t)rs->render_area.offset.x;
   uint32_t ry0 = (uint32_t)rs->render_area.offset.y;
   uint32_t rx1 = rx0 + rs->render_area.extent.width;
   uint32_t ry1 = ry0 + rs->render_area.extent.height;

   for (uint32_t ty = rs->tile_y_start; ty < rs->tile_y_end; ty++) {
      for (uint32_t tx = rs->tile_x_start; tx < rs->tile_x_end; tx++) {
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

         /* ---- 1. GMEM Load Phase ---- */
         bool emitted_load = false;
         for (uint32_t i = 0; i < rs->color_count; i++) {
            if (rs->color[i].iview && rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
               advk_emit_gmem_blit_event<CHIP>(
                  cmd, cs, rs->color[i].iview, false, rs->color[i].gmem_offset,
                  i, BLIT_EVENT_LOAD, 0, NULL, cx0, cy0, cx1, cy1);
               emitted_load = true;
            }
         }
         if (dv) {
            bool load_d = !d24s8_from_stencil && rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_LOAD;
            bool load_s = is_d24s8 && rs->stencil.iview &&
                          rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_LOAD;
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
         if (emitted_load) {
            advk_cs_emit_raw_event(cs, CCU_END_RESOLVE_GROUP);
            advk_cs_emit_wfi(cs);
         }

         /* ---- 2. GMEM Clear Phase ---- */
         bool emitted_clear = false;
         for (uint32_t i = 0; i < rs->color_count; i++) {
            if (rs->color[i].iview && rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
               advk_emit_gmem_blit_event<CHIP>(
                  cmd, cs, rs->color[i].iview, false, rs->color[i].gmem_offset,
                  i, BLIT_EVENT_CLEAR, 0xf, &rs->color[i].clear_value, cx0, cy0, cx1, cy1);
               emitted_clear = true;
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
            advk_cs_emit_wfi(cs);
         }

         /* ---- 3. Replay Recorded Draws (and interleaved tile-clipped clears) into GMEM ---- */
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

         /* ---- 4. GMEM Store Phase (Resolve GMEM -> Sysmem) ---- */
         advk_cs_emit_marker<CHIP>(cs, RM6_BIN_RESOLVE, true);
         bool emitted_store = false;
         for (uint32_t i = 0; i < rs->color_count; i++) {
            if (rs->color[i].iview && rs->color[i].store_op == VK_ATTACHMENT_STORE_OP_STORE) {
               advk_emit_gmem_blit_event<CHIP>(
                  cmd, cs, rs->color[i].iview, false, rs->color[i].gmem_offset,
                  i, BLIT_EVENT_STORE, 0, NULL, cx0, cy0, cx1, cy1);
               emitted_store = true;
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
         if (emitted_store) {
            advk_cs_emit_raw_event(cs, CCU_END_RESOLVE_GROUP);
         }
         advk_cs_emit_wfi(cs);
         advk_cs_emit_marker<CHIP>(cs, RM6_BIN_RENDER_END, false);
      }
   }

   /* Invalidate caches after resolve; leave CCU in GMEM partition lazily. */
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_INVALIDATE);
   advk_cs_emit_wfi(cs);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                       const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);

   struct advk_render_state *rs = &cmd->render;
   bool prior_work = cmd->need_cache_flush;
   memset(rs, 0, sizeof(*rs));
   rs->active = true;
   rs->had_prior_work = prior_work;
   rs->render_area = pRenderingInfo->renderArea;
   rs->layer_count = MAX2(pRenderingInfo->layerCount, 1u);
   rs->color_count = MIN2(pRenderingInfo->colorAttachmentCount, (uint32_t)ADVK_MAX_RTS);

   for (uint32_t i = 0; i < rs->color_count; i++) {
      const VkRenderingAttachmentInfo *att = &pRenderingInfo->pColorAttachments[i];
      VK_FROM_HANDLE(advk_image_view, iview, att->imageView);
      rs->color_views[i] = iview;
      rs->color_formats[i] = iview ? iview->vk.format : VK_FORMAT_UNDEFINED;
      rs->color[i] = (struct advk_render_attachment){
         .iview = iview,
         .load_op = att->loadOp,
         .store_op = att->storeOp,
         .clear_value = att->clearValue,
      };
   }

   if (pRenderingInfo->pDepthAttachment && pRenderingInfo->pDepthAttachment->imageView) {
      const VkRenderingAttachmentInfo *da = pRenderingInfo->pDepthAttachment;
      VK_FROM_HANDLE(advk_image_view, dv, da->imageView);
      rs->depth_view = dv;
      rs->depth_format = dv->vk.format;
      rs->depth = (struct advk_render_attachment){
         .iview = dv,
         .load_op = da->loadOp,
         .store_op = da->storeOp,
         .clear_value = da->clearValue,
      };
   }

   if (pRenderingInfo->pStencilAttachment && pRenderingInfo->pStencilAttachment->imageView) {
      const VkRenderingAttachmentInfo *sa = pRenderingInfo->pStencilAttachment;
      VK_FROM_HANDLE(advk_image_view, sv, sa->imageView);
      rs->stencil_view = sv;
      rs->stencil_format = sv->vk.format;
      rs->stencil = (struct advk_render_attachment){
         .iview = sv,
         .load_op = sa->loadOp,
         .store_op = sa->storeOp,
         .clear_value = sa->clearValue,
      };
   }

   rs->use_gmem = advk_setup_gmem_tiling(cmd, pRenderingInfo);

   if (cmd->device->instance->debug_flags & ADVK_DEBUG_CS) {
      struct advk_image_view *c0 = (rs->color_count > 0) ? rs->color_views[0] : NULL;
      mesa_logi("[ADVK:CS] BeginRendering mode=%s tile=%ux%u (%ux%u tiles) area=(%d,%d %ux%u) colors=%u c0(fmt=%d tile=%u pitch=%u va=0x%" PRIx64 ") depth=%d stencil=%d",
                rs->use_gmem ? "GMEM" : "SYSMEM",
                rs->tile_w, rs->tile_h,
                rs->tile_x_end - rs->tile_x_start,
                rs->tile_y_end - rs->tile_y_start,
                pRenderingInfo->renderArea.offset.x, pRenderingInfo->renderArea.offset.y,
                pRenderingInfo->renderArea.extent.width, pRenderingInfo->renderArea.extent.height,
                rs->color_count,
                c0 ? (int)c0->vk.format : -1,
                c0 && c0->image ? (unsigned)fdl_tile_mode(&c0->image->layout[0], c0->vk.base_mip_level) : 0u,
                c0 && c0->image ? fdl_pitch(&c0->image->layout[0], c0->vk.base_mip_level) : 0u,
                c0 && c0->image ? c0->image->iova : UINT64_C(0),
                rs->depth_view != NULL, rs->stencil_view != NULL);
   }

   if (rs->use_gmem) {
      advk_cs_end_entry(&cmd->draw_cs);
      rs->draw_cs_start_entry = cmd->draw_cs.entry_count;
   } else {
      /* Sysmem path: execute LOAD_OP_CLEAR via hardware A2D before RM6_DIRECT_RENDER,
       * unless VK_RENDERING_RESUMING_BIT is set (spec: loadOps are ignored when resuming). */
      bool resuming = (pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT) != 0;
      if (!resuming) {
         for (uint32_t i = 0; i < rs->color_count; i++) {
            if (!rs->color[i].iview)
               continue;
            if (rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
               advk_a2d_clear_color_iview(cmd, rs->color[i].iview,
                                          &rs->color[i].clear_value.color,
                                          &pRenderingInfo->renderArea);
            } else if (rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
                       rs->color[i].iview->image->ubwc_enabled) {
               advk_init_ubwc_flag_buffer(cmd, rs->color[i].iview->image,
                                          rs->color[i].iview->vk.base_array_layer,
                                          rs->color[i].iview->vk.layer_count);
            }
         }
         struct advk_image_view *cleared_ds = NULL;
         if (rs->depth.iview) {
            bool clear_d = (rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
            bool clear_s = (rs->stencil.iview == rs->depth.iview) &&
                           (rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
            uint32_t sval = clear_s ? rs->stencil.clear_value.depthStencil.stencil : 0u;
            if (clear_d || clear_s) {
               advk_a2d_clear_depth_iview(cmd, rs->depth.iview,
                                          rs->depth.clear_value.depthStencil.depth, sval,
                                          clear_d, clear_s, &pRenderingInfo->renderArea);
               cleared_ds = rs->depth.iview;
            } else if (rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
                       rs->depth.iview->image->ubwc_enabled) {
               advk_init_ubwc_flag_buffer(cmd, rs->depth.iview->image,
                                          rs->depth.iview->vk.base_array_layer,
                                          rs->depth.iview->vk.layer_count);
            }
         }
         if (rs->stencil.iview && rs->stencil.iview != cleared_ds &&
             rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            advk_a2d_clear_depth_iview(cmd, rs->stencil.iview, 0.0f,
                                       rs->stencil.clear_value.depthStencil.stencil,
                                       false, true, &pRenderingInfo->renderArea);
         }
      }
      ADVK_CALLX(cmd->device, advk_emit_sysmem_render_targets)(cmd);
   }

   cmd->graphics_pipeline_dirty = true;
   cmd->graphics_desc.dirty = true;
   cmd->graphics_push_dirty = true;
   cmd->vfd_dirty = true;
   cmd->index_type_dirty = true;
   vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
}

template <chip CHIP>
static void
advk_emit_end_rendering_hw(struct advk_cmd_buffer *cmd)
{
   struct advk_cs *cs = &cmd->cs;
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_DEPTH);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_INVALIDATE);
   advk_cs_emit_wfi(cs);
}

static void
advk_sysmem_emit_load_clears(struct advk_cmd_buffer *cmd)
{
   struct advk_render_state *rs = &cmd->render;
   for (uint32_t i = 0; i < rs->color_count; i++) {
      if (rs->color[i].iview && rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         advk_a2d_clear_color_iview(cmd, rs->color[i].iview,
                                    &rs->color[i].clear_value.color,
                                    &rs->render_area);
      }
   }
   struct advk_image_view *cleared_ds = NULL;
   if (rs->depth.iview) {
      bool clear_d = (rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
      bool clear_s = (rs->stencil.iview == rs->depth.iview) &&
                     (rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
      uint32_t sval = clear_s ? rs->stencil.clear_value.depthStencil.stencil : 0u;
      if (clear_d || clear_s) {
         advk_a2d_clear_depth_iview(cmd, rs->depth.iview,
                                    rs->depth.clear_value.depthStencil.depth, sval,
                                    clear_d, clear_s, &rs->render_area);
         cleared_ds = rs->depth.iview;
      }
   }
   if (rs->stencil.iview && rs->stencil.iview != cleared_ds &&
       rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      advk_a2d_clear_depth_iview(cmd, rs->stencil.iview, 0.0f,
                                 rs->stencil.clear_value.depthStencil.stencil,
                                 false, true, &rs->render_area);
   }
}

static void
advk_replay_gmem_as_sysmem(struct advk_cmd_buffer *cmd)
{
   struct advk_cs *cs = &cmd->cs;
   struct advk_render_state *rs = &cmd->render;

   advk_cs_end_entry(&cmd->draw_cs);
   rs->use_gmem = false;

   advk_sysmem_emit_load_clears(cmd);
   ADVK_CALLX(cmd->device, advk_emit_sysmem_render_targets)(cmd);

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

   ADVK_CALLX(cmd->device, advk_emit_end_rendering_hw)(cmd);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   bool has_draws = (cmd->render.draw_cs_start_entry != cmd->draw_cs.entry_count) ||
                    (cmd->draw_cs.cur != cmd->draw_cs.start);
   if (cmd->render.use_gmem && cmd->render.force_sysmem) {
      advk_replay_gmem_as_sysmem(cmd);
      cmd->need_cache_flush = true;
   } else if (cmd->render.use_gmem && !has_draws && cmd->render.gmem_clear_count == 0) {
      /* Zero-draw render pass: bypass GMEM tiling and clear directly into
       * Sysmem/UBWC via hardware A2D solid-color blit. */
      struct advk_render_state *rs = &cmd->render;
      for (uint32_t i = 0; i < rs->color_count; i++) {
         if (rs->color[i].iview &&
             rs->color[i].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
             rs->color[i].store_op == VK_ATTACHMENT_STORE_OP_STORE) {
            advk_a2d_clear_color_iview(cmd, rs->color[i].iview,
                                       &rs->color[i].clear_value.color,
                                       &rs->render_area);
         }
      }
      struct advk_image_view *cleared_ds = NULL;
      if (rs->depth.iview) {
         bool cd = (rs->depth.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                    rs->depth.store_op == VK_ATTACHMENT_STORE_OP_STORE);
         bool cs_bit = (rs->stencil.iview == rs->depth.iview) &&
                       (rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                        rs->stencil.store_op == VK_ATTACHMENT_STORE_OP_STORE);
         if (cd || cs_bit) {
            uint32_t sval = cs_bit ? rs->stencil.clear_value.depthStencil.stencil : 0u;
            advk_a2d_clear_depth_iview(cmd, rs->depth.iview,
                                       rs->depth.clear_value.depthStencil.depth, sval,
                                       cd, cs_bit, &rs->render_area);
            cleared_ds = rs->depth.iview;
         }
      }
      if (rs->stencil.iview && rs->stencil.iview != cleared_ds &&
          rs->stencil.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
          rs->stencil.store_op == VK_ATTACHMENT_STORE_OP_STORE) {
         advk_a2d_clear_depth_iview(cmd, rs->stencil.iview, 0.0f,
                                    rs->stencil.clear_value.depthStencil.stencil,
                                    false, true, &rs->render_area);
      }
      cmd->need_cache_flush = false;
   } else if (cmd->render.use_gmem) {
      ADVK_CALLX(cmd->device, advk_emit_gmem_end_rendering_hw)(cmd);
      cmd->need_cache_flush = true;
   } else {
      ADVK_CALLX(cmd->device, advk_emit_end_rendering_hw)(cmd);
      cmd->need_cache_flush = true;
   }
   cmd->render.active = false;
   cmd->render.use_gmem = false;
   cmd->render.force_sysmem = false;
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
                                       &att->clearValue.color, rect);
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
                     cd, cs_bit && same_s, rect);
                  cleared_ds = cmd->render.depth_view;
               }
            }
            if (cs_bit && cmd->render.stencil_view && cmd->render.stencil_view != cleared_ds) {
               advk_a2d_clear_depth_iview(
                  cmd, cmd->render.stencil_view, 0.0f,
                  att->clearValue.depthStencil.stencil,
                  false, true, rect);
            }
         }
      }
   }

   /* Restore RM6_DIRECT_RENDER state after A2D clear. */
   ADVK_CALLX(cmd->device, advk_emit_sysmem_render_targets)(cmd);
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
      cmd->index_iova = 0;
      cmd->index_size = 0;
   }
   if (cmd->index_type != indexType) {
      cmd->index_type = indexType;
      cmd->index_type_dirty = true;
   }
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

template <chip CHIP>
static void
advk_emit_vs_fs_and_linkage(struct advk_cmd_buffer *cmd)
{
   struct advk_device *dev = cmd->device;
   struct advk_physical_device *pdev = dev->pdev;
   struct advk_pipeline *pipe = cmd->graphics_pipeline;
   struct advk_shader *vs_sh = pipe->vs;
   struct advk_shader *fs_sh = pipe->fs;
   const struct ir3_shader_variant *vs = vs_sh->variant;
   const struct ir3_shader_variant *fs = fs_sh ? fs_sh->variant : NULL;
   struct advk_cs *cs = advk_draw_cs(cmd);

   /* Reset pending shader state loads. */
   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true, .hs_state = true, .ds_state = true,
         .gs_state = true, .fs_state = true));
   } else {
      advk_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true, .hs_state = true, .ds_state = true,
         .gs_state = true, .fs_state = true, .gfx_uav = true));
   }

   /* Build clean VS -> VPC -> FS varying linkage table (ZERO ir3 linkage calls!). */
   struct advk_vpc_entry entries[32] = {};
   uint32_t entry_cnt = 0;
   uint32_t max_nonpos_loc = 0;
   uint32_t interp_mode[8] = {};
   uint32_t lm_transfer_disable[4] = { ~0u, ~0u, ~0u, ~0u };

   if (fs) {
      for (unsigned i = 0; i < fs->inputs_count; i++) {
         if (fs->inputs[i].sysval)
            continue;
         uint8_t slot = fs->inputs[i].slot;
         uint8_t inloc = fs->inputs[i].inloc;
         uint8_t cmask = fs->inputs[i].compmask;
         if (cmask == 0)
            continue;

         /* Find matching VS output. */
         uint8_t vs_reg = regid(63, 0);
         for (unsigned o = 0; o < vs->outputs_count; o++) {
            if (vs->outputs[o].slot == slot) {
               vs_reg = vs->outputs[o].regid;
               break;
            }
         }
         if (vs_reg == regid(63, 0))
            continue;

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

   /* Always emit Position (and optional PointSize) after non-position varyings. */
   uint32_t pos_loc = max_nonpos_loc;
   uint32_t psize_loc = 255;
   uint32_t stride_in_vpc = max_nonpos_loc;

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
   if (entry_cnt == 0) {
      entries[entry_cnt++] = { 0, 0x1, 0 };
      stride_in_vpc = MAX2(stride_in_vpc, 1u);
   }
   stride_in_vpc = MAX2(stride_in_vpc, 4u);

   /* ---- Vertex Shader Program ---- */
   uint32_t vs_pvt_fiber = vs->pvtmem_size ? MAX2(align(vs->pvtmem_size, 512u), 512u) : dev->pvtmem_per_fiber_size;
   uint32_t vs_pvt_sp = MIN2(align(vs_pvt_fiber * pdev->info->fibers_per_sp, 1u << 12), dev->pvtmem_per_sp_size);

   advk_cs_emit_regs(cs,
      SP_VS_CONST_CONFIG(CHIP, .constlen = vs->constlen, .enabled = true),
      A6XX_SP_VS_CONFIG(
         .bindless_tex = vs->bindless_tex,
         .bindless_samp = vs->bindless_samp,
         .bindless_uav = vs->bindless_ibo,
         .bindless_ubo = vs->bindless_ubo,
         .enabled = true,
         .ntex = vs->num_samp,
         .nsamp = vs->num_samp,
         .nuav = 0,
      ),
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
      A6XX_SP_VS_PVT_MEM_BASE(.qword = dev->pvtmem_bo->iova),
      A6XX_SP_VS_PVT_MEM_SIZE(
         .totalpvtmemsize = vs_pvt_sp,
         .perwavememlayout = vs->pvtmem_per_wave,
      ),
      A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = vs_pvt_sp),
      SP_VS_VGS_CNTL(CHIP, 0),
      /* Disable inactive geometry stages (HS / DS / GS). */
      SP_HS_CONST_CONFIG(CHIP, .constlen = 0, .enabled = false),
      A6XX_SP_HS_CONFIG(.enabled = false),
      SP_DS_CONST_CONFIG(CHIP, .constlen = 0, .enabled = false),
      A6XX_SP_DS_CONFIG(.enabled = false),
      SP_GS_CONST_CONFIG(CHIP, .constlen = 0, .enabled = false),
      A6XX_SP_GS_CONFIG(.enabled = false),
      PC_STEREO_RENDERING_CNTL(CHIP, .enable = false, .disablemultipos = true, .views = 1),
      A6XX_VFD_STEREO_RENDERING_CNTL(.enable = false, .disablemultipos = true, .views = 1),
      VPC_STEREO_RENDERING_CNTL(CHIP, .enable = false, .disablemultipos = true, .views = 1),
      VPC_STEREO_RENDERING_VIEWMASK(CHIP, 0),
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
   uint8_t clip_cull_mask = vs->clip_mask | vs->cull_mask;

   if (cmd->device->instance->debug_flags & ADVK_DEBUG_CS) {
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
         .clip_dist_03_loc = 255,
         .clip_dist_47_loc = 255,
      ),
      VPC_VS_SIV_CNTL(CHIP,
         .layerloc = 255,
         .viewloc = 255,
         .shadingrateloc = 255,
      ),
      VPC_GS_CNTL(CHIP, .stride_in_vpc = 0, .positionloc = 255, .psizeloc = 255),
      VPC_DS_CNTL(CHIP, .stride_in_vpc = 0, .positionloc = 255, .psizeloc = 255),
      VPC_PS_CNTL(CHIP,
         .numnonposvar = num_nonpos_var,
         .primidloc = 255,
         .varying = enable_varyings,
         .viewidloc = 255,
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
         .layer = false,
         .view = false,
         .clip_mask = clip_cull_mask,
      ),
      PC_GS_CNTL(CHIP, 0),
      PC_HS_CNTL(CHIP, 0),
      PC_DS_CNTL(CHIP, 0),
      PC_PS_CNTL(CHIP, .primitiveiden = false),
      GRAS_CL_VS_CLIP_CULL_DISTANCE(CHIP,
         .clip_mask = vs->clip_mask,
         .cull_mask = vs->cull_mask,
      ),
      GRAS_CL_DS_CLIP_CULL_DISTANCE(CHIP, 0),
      GRAS_CL_GS_CLIP_CULL_DISTANCE(CHIP, 0),
      GRAS_CL_ARRAY_SIZE(CHIP, MAX2(cmd->render.layer_count, 1u) - 1),
      GRAS_SU_VS_SIV_CNTL(CHIP, 0),
      GRAS_SU_GS_SIV_CNTL(CHIP, 0),
      GRAS_SU_DS_SIV_CNTL(CHIP, 0),
   );
   if constexpr (CHIP <= A7XX) {
      advk_cs_emit_regs(cs,
         VPC_VS_CLIP_CULL_CNTL_V2(CHIP,
            .clip_mask = clip_cull_mask,
            .clip_dist_03_loc = 255,
            .clip_dist_47_loc = 255,
         ),
         VPC_VS_SIV_CNTL_V2(CHIP,
            .layerloc = 255,
            .viewloc = 255,
            .shadingrateloc = 255,
         ),
      );
   }

   for (uint32_t i = 0; i < 8; i++) {
      advk_cs_emit_regs(cs,
         VPC_VARYING_INTERP_MODE_MODE(CHIP, i, interp_mode[i]),
         VPC_VARYING_REPLACE_MODE_MODE(CHIP, i, 0),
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
         SP_PS_CONST_CONFIG(CHIP, .constlen = 0, .enabled = false),
         A6XX_SP_PS_CONFIG(.enabled = false),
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

   uint32_t fs_pvt_fiber = fs->pvtmem_size ? MAX2(align(fs->pvtmem_size, 512u), 512u) : dev->pvtmem_per_fiber_size;
   uint32_t fs_pvt_sp = MIN2(align(fs_pvt_fiber * pdev->info->fibers_per_sp, 1u << 12), dev->pvtmem_per_sp_size);
   enum a6xx_threadsize thrsz = fs->info.double_threadsize ? THREAD128 : THREAD64;

   uint32_t face_reg = advk_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE);
   uint32_t samp_id_reg = advk_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_ID);
   uint32_t smask_reg = advk_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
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
         if (pos_reg != regid(63, 0))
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

   uint32_t mrt_count = cmd->render.color_count;
   for (unsigned o = 0; o < fs->outputs_count; o++) {
      uint8_t slot = fs->outputs[o].slot;
      if (slot >= FRAG_RESULT_DATA0 && slot < FRAG_RESULT_DATA0 + ADVK_MAX_RTS) {
         uint32_t rt = slot - FRAG_RESULT_DATA0;
         if (rt < mrt_count && cmd->render.color_formats[rt] != VK_FORMAT_UNDEFINED) {
            mrt_reg[rt] = fs->outputs[o].regid;
            mrt_half[rt] = fs->outputs[o].half;
            aliased_mask |= (uint32_t)fs->outputs[o].aliased_components << (rt * 4);
            if (mrt_reg[rt] != regid(63, 0) || fs->outputs[o].aliased_components)
               output_mask |= (0xfu << (rt * 4));
         }
      } else if (slot == FRAG_RESULT_DEPTH) {
         depth_out_reg = fs->outputs[o].regid;
      } else if (slot == FRAG_RESULT_SAMPLE_MASK) {
         smask_out_reg = fs->outputs[o].regid;
      } else if (slot == FRAG_RESULT_STENCIL) {
         sref_out_reg = fs->outputs[o].regid;
      }
   }

   bool need_size =
      (!pdev->info->props.has_implicit_fragface_fragcoord_ij_linear &&
       (fs->frag_face || fragcoord_mask != 0)) ||
      (ij[IJ_PERSP_CENTER_RHW] != regid(63, 0));

   advk_cs_emit_regs(cs,
      SP_RENDER_CNTL(CHIP, .fs_disable = false),
      GRAS_SU_RENDER_CNTL(CHIP, .fs_disable = false),
      RB_RENDER_CNTL(CHIP, .fs_disable = false, .raster_mode = TYPE_TILED, .raster_direction = LR_TB),
      SP_PS_CONST_CONFIG(CHIP, .constlen = fs->constlen, .enabled = true),
      A6XX_SP_PS_CONFIG(
         .bindless_tex = fs->bindless_tex,
         .bindless_samp = fs->bindless_samp,
         .bindless_uav = fs->bindless_ibo,
         .bindless_ubo = fs->bindless_ubo,
         .enabled = true,
         .ntex = fs->num_samp,
         .nsamp = fs->num_samp,
         .nuav = 0,
      ),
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
      A6XX_SP_PS_PVT_MEM_BASE(.qword = dev->pvtmem_bo->iova),
      A6XX_SP_PS_PVT_MEM_SIZE(
         .totalpvtmemsize = fs_pvt_sp,
         .perwavememlayout = fs->pvtmem_per_wave,
      ),
      A6XX_SP_PS_PVT_MEM_STACK_OFFSET(.offset = fs_pvt_sp),
      SP_PS_VGS_CNTL(CHIP, 0),
      A6XX_SP_PS_INSTR_SIZE(fs->instrlen),
      A6XX_SP_PS_OUTPUT_CNTL(
         .depth_regid = depth_out_reg,
         .sampmask_regid = smask_out_reg,
         .stencilref_regid = sref_out_reg,
      ),
      A6XX_SP_PS_MRT_CNTL(.mrt = mrt_count),
      A6XX_RB_PS_MRT_CNTL(.mrt = mrt_count),
      A6XX_RB_PS_OUTPUT_CNTL(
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
         .foveationqualityregid = regid(63, 0),
      ),
      A6XX_RB_PS_INPUT_CNTL(
         .samplemask = (smask_reg != regid(63, 0)),
         .faceness = (face_reg != regid(63, 0)),
         .sampleid = (samp_id_reg != regid(63, 0)),
         .fragcoordsamplemode = FRAGCOORD_CENTER,
         .centerrhw = (ij[IJ_PERSP_CENTER_RHW] != regid(63, 0)),
      ),
      GRAS_LRZ_PS_INPUT_CNTL(CHIP,
         .sampleid = (samp_id_reg != regid(63, 0)),
         .fragcoordsamplemode = FRAGCOORD_CENTER,
      ),
      A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(false),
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
advk_emit_vfd(struct advk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyn->vi;
   const struct ir3_shader_variant *vs = cmd->graphics_pipeline->vs->variant;
   struct advk_cs *cs = advk_draw_cs(cmd);

   uint32_t vtx_reg = advk_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
   uint32_t inst_reg = advk_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);
   uint32_t decode_cnt = 0;
   uint32_t used_vbs_mask = 0;

   for (unsigned i = 0; i < vs->inputs_count; i++) {
      if (vs->inputs[i].sysval)
         continue;
      uint8_t slot = vs->inputs[i].slot;
      if (slot < VERT_ATTRIB_GENERIC0)
         continue;
      uint32_t loc = slot - VERT_ATTRIB_GENERIC0;
      if (!vi || loc >= 32 || !(vi->attributes_valid & BITFIELD_BIT(loc)))
         continue;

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

   /* Emit vertex buffer descriptors for bound slots. */
   uint32_t max_vb = used_vbs_mask ? (util_last_bit(used_vbs_mask)) : 0;
   for (uint32_t b = 0; b < max_vb; b++) {
      uint32_t stride = cmd->vbs[b].stride;
      if (vi && (vi->bindings_valid & BITFIELD_BIT(b)) && stride == 0)
         stride = vi->bindings[b].stride;
      advk_cs_emit_regs(cs,
         A6XX_VFD_VERTEX_BUFFER_BASE(b, .qword = cmd->vbs[b].iova),
         A6XX_VFD_VERTEX_BUFFER_SIZE(b, cmd->vbs[b].size),
         A6XX_VFD_VERTEX_BUFFER_STRIDE(b, stride),
      );
   }

   advk_cs_emit_regs(cs,
      A6XX_VFD_CNTL_0(.fetch_cnt = decode_cnt, .decode_cnt = decode_cnt),
      A6XX_VFD_CNTL_1(
         .regid4vtx = vtx_reg,
         .regid4inst = inst_reg,
         .regid4primid = regid(63, 0),
         .regid4viewid = regid(63, 0),
      ),
      A6XX_VFD_CNTL_2(.regid_hsrelpatchid = regid(63, 0), .regid_invocationid = regid(63, 0)),
      A6XX_VFD_CNTL_3(.regid_dsprimid = regid(63, 0), .regid_dsrelpatchid = regid(63, 0),
                      .regid_tessx = regid(63, 0), .regid_tessy = regid(63, 0)),
      A6XX_VFD_CNTL_4(.regid_dsviewid = regid(63, 0)),
      A6XX_VFD_CNTL_5(.regid_gsheader = regid(63, 0), .regid_gsviewid = regid(63, 0)),
      A6XX_VFD_CNTL_6(.primid4psen = false),
   );

   if constexpr (CHIP >= A8XX) {
      uint32_t sideband_cnt =
         (vtx_reg != regid(63, 0) ? 1u : 0u) +
         (inst_reg != regid(63, 0) ? 1u : 0u);
      advk_cs_emit_regs(cs, PC_VS_INPUT_CNTL(CHIP,
         .instr_cnt = decode_cnt,
         .sideband_cnt = sideband_cnt,
      ));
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
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE);

   /* Viewport */
   if (vp_dirty) {
      uint32_t vp_cnt = MAX2(dyn->vp.viewport_count, 1u);
      bool zero_one_zclamp = !dyn->rs.depth_clamp_enable;
      for (uint32_t i = 0; i < vp_cnt; i++) {
         const VkViewport *vp = &dyn->vp.viewports[i];
         float xscale = vp->width * 0.5f;
         float xoff = vp->x + xscale;
         float yscale = vp->height * 0.5f;
         float yoff = vp->y + yscale;
         float zscale = dyn->vp.depth_clip_negative_one_to_one
                           ? 0.5f * (vp->maxDepth - vp->minDepth)
                           : (vp->maxDepth - vp->minDepth);
         float zoff = dyn->vp.depth_clip_negative_one_to_one
                         ? 0.5f * (vp->minDepth + vp->maxDepth)
                         : vp->minDepth;
         float zmin = zero_one_zclamp ? 0.0f : MIN2(vp->minDepth, vp->maxDepth);
         float zmax = zero_one_zclamp ? 1.0f : MAX2(vp->minDepth, vp->maxDepth);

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
   bool rs_dirty =
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE) ||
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
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_LINE_MODE);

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

      advk_cs_emit_regs(cs,
         GRAS_CL_CNTL(CHIP,
            .znear_clip_disable = !depth_clip_enable,
            .zfar_clip_disable = !depth_clip_enable,
            .z_clamp_enable = true,
            .zero_gb_scale_z = !dyn->vp.depth_clip_negative_one_to_one,
            .vp_clip_code_ignore = true,
         ),
         GRAS_CL_GUARDBAND_CLIP_ADJ(CHIP, .horz = 0x1ff, .vert = 0x1ff),
         GRAS_SU_CNTL(CHIP,
            .cull_front = (dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT) != 0,
            .cull_back = (dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT) != 0,
            .front_cw = (dyn->rs.front_face == VK_FRONT_FACE_CLOCKWISE),
            .linehalfwidth = dyn->rs.line.width * 0.5f,
            .poly_offset = dyn->rs.depth_bias.enable,
            .line_mode = (dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR)
                            ? BRESENHAM : RECTANGULAR,
         ),
         GRAS_SU_POINT_MINMAX(CHIP, .min = 1.0f / 16.0f, .max = 4092.0f),
         GRAS_SU_POINT_SIZE(CHIP, 1.0f),
         GRAS_SU_POLY_OFFSET_SCALE(CHIP, dyn->rs.depth_bias.slope_factor),
         GRAS_SU_POLY_OFFSET_OFFSET(CHIP, dyn->rs.depth_bias.constant_factor),
         GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(CHIP, dyn->rs.depth_bias.clamp),
         VPC_RAST_CNTL(CHIP, .mode = pmode),
         VPC_PS_RAST_CNTL(CHIP, .mode = pmode),
         PC_DGEN_RAST_CNTL(CHIP, .mode = pc_pmode),
         VPC_RAST_STREAM_CNTL(CHIP,
            .stream = 0,
            .discard = dyn->rs.rasterizer_discard_enable,
         ),
         PC_DGEN_SU_CONSERVATIVE_RAS_CNTL(CHIP, 0),
         GRAS_SU_CONSERVATIVE_RAS_CNTL(CHIP, 0),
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
            GRAS_SU_STEREO_CNTL(CHIP),
         );
      }
   }

   if (cmd->index_type_dirty) {
      advk_cs_emit_regs(cs,
         PC_RESTART_INDEX(CHIP, cmd->index_type == VK_INDEX_TYPE_UINT8 ? 0xffu :
                                cmd->index_type == VK_INDEX_TYPE_UINT16 ? 0xffffu : 0xffffffffu),
      );
      cmd->index_type_dirty = false;
   }

   /* Depth & Stencil */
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

   if (ds_dirty) {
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
      bool force_late_z = fs && (fs->no_earlyz || fs->has_kill || fs->writes_pos ||
                                 fs->writes_smask || fs->writes_stencilref);
      if (fs && !force_late_z) {
         for (unsigned o = 0; o < fs->outputs_count; o++) {
            uint8_t slot = fs->outputs[o].slot;
            if (slot == FRAG_RESULT_DEPTH || slot == FRAG_RESULT_SAMPLE_MASK ||
                slot == FRAG_RESULT_STENCIL) {
               force_late_z = true;
               break;
            }
         }
      }
      bool force_early_z = cmd->graphics_pipeline->fs &&
                           cmd->graphics_pipeline->fs->early_fragment_tests;
      enum a6xx_ztest_mode zmode = (!force_early_z && force_late_z) ? A6XX_LATE_Z : A6XX_EARLY_Z;

      bool has_stencil = (cmd->render.stencil_format != VK_FORMAT_UNDEFINED);
      bool s_test = has_stencil && dyn->ds.stencil.test_enable;

      advk_cs_emit_regs(cs,
         GRAS_SU_DEPTH_PLANE_CNTL(CHIP, .z_mode = zmode),
         A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = zmode),
         GRAS_SU_DEPTH_CNTL(CHIP, .z_test_enable = z_test),
         A6XX_RB_DEPTH_CNTL(
            .z_test_enable = z_test,
            .z_write_enable = z_write,
            .zfunc = zfunc,
            .z_clamp_enable = has_depth,
            .z_read_enable = z_read,
            .z_bounds_enable = z_bounds,
            .o_depth_01_clamp_en = (CHIP >= A8XX) && has_depth,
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

   /* Color Blend & Logic Op */
   bool cb_dirty =
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_LOGIC_OP_ENABLE) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_LOGIC_OP) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ENABLES) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_WRITE_MASKS) ||
      BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS);

   if (cb_dirty) {
      bool logic_op_en = dyn->cb.logic_op_enable;
      VkLogicOp logic_op = static_cast<VkLogicOp>(dyn->cb.logic_op);
      enum a3xx_rop_code rop = logic_op_en ? advk_rop_code(logic_op) : ROP_COPY;
      bool rop_reads_dst = logic_op_en && advk_rop_reads_dst(logic_op);

      uint32_t blend_en_mask = 0;
      uint32_t blend_reads_dest_mask = 0;
      uint32_t lrz_color_comp_mask = 0;
      for (uint32_t i = 0; i < ADVK_MAX_RTS; i++) {
         bool rt_valid = (i < cmd->render.color_count) &&
                         (cmd->render.color_formats[i] != VK_FORMAT_UNDEFINED);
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

      advk_cs_emit_regs(cs,
         A6XX_RB_BLEND_CONSTANT_RED_FP32(dyn->cb.blend_constants[0]),
         A6XX_RB_BLEND_CONSTANT_GREEN_FP32(dyn->cb.blend_constants[1]),
         A6XX_RB_BLEND_CONSTANT_BLUE_FP32(dyn->cb.blend_constants[2]),
         A6XX_RB_BLEND_CONSTANT_ALPHA_FP32(dyn->cb.blend_constants[3]),
         A6XX_RB_BLEND_CNTL(
            .blend_reads_dest = blend_reads_dest_mask,
            .independent_blend = true,
            .sample_mask = 0xffff,
         ),
         SP_BLEND_CNTL(CHIP,
            .enable_blend = blend_en_mask,
            .independent_blend_en = true,
         ),
      );
   }

   vk_dynamic_graphics_state_clear_dirty(dyn);
}

template <chip CHIP>
static void
advk_emit_draw_common(struct advk_cmd_buffer *cmd,
                      int32_t vertex_offset,
                      uint32_t first_instance,
                      bool indexed)
{
   struct advk_pipeline *pipe = cmd->graphics_pipeline;
   struct advk_cs *cs = advk_draw_cs(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   bool pipe_changed = cmd->graphics_pipeline_dirty;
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

   /* Push constants for VS & FS. */
   if (cmd->graphics_push_dirty) {
      if (pipe->vs && pipe->vs->push_consts_vec4 > 0) {
         uint32_t n = MIN2(pipe->vs->push_consts_vec4, (uint32_t)pipe->vs->variant->constlen);
         advk_gfx_load_consts_direct(cs, CP_LOAD_STATE6_GEOM, SB6_VS_SHADER, 0,
                                     reinterpret_cast<const uint32_t *>(cmd->push_constants), n);
      }
      if (pipe->fs && pipe->fs->push_consts_vec4 > 0) {
         uint32_t n = MIN2(pipe->fs->push_consts_vec4, (uint32_t)pipe->fs->variant->constlen);
         advk_gfx_load_consts_direct(cs, CP_LOAD_STATE6_FRAG, SB6_FS_SHADER, 0,
                                     reinterpret_cast<const uint32_t *>(cmd->push_constants), n);
      }
      cmd->graphics_push_dirty = false;
   }

   /* VS Driver Params UBO if needed (base_vertex, base_instance, draw_id, is_indexed). */
   if (pipe->vs && pipe->vs->const_state.driver_params_ubo.idx >= 0) {
      struct ir3_driver_params_vs dp = {};
      dp.vtxid_base = (uint32_t)vertex_offset;
      dp.instid_base = first_instance;
      dp.is_indexed_draw = indexed ? ~0u : 0u;
      struct advk_cs_alloc dp_alloc = {};
      if (advk_cs_alloc_data(&cmd->sub_cs, sizeof(dp) / 4u, 4, &dp_alloc) == VK_SUCCESS) {
         memcpy(dp_alloc.map, &dp, sizeof(dp));
         advk_gfx_load_ubo(cs, CP_LOAD_STATE6_GEOM, SB6_VS_SHADER,
                           (uint32_t)pipe->vs->const_state.driver_params_ubo.idx,
                           dp_alloc.iova, sizeof(dp));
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
         cmd->graphics_desc.dirty = false;
      }
   }

   advk_cs_emit_regs(cs,
      A6XX_VFD_INDEX_OFFSET((uint32_t)vertex_offset),
      A6XX_VFD_INSTANCE_START_OFFSET(first_instance),
   );
}

template <chip CHIP>
static void
advk_draw_hw(struct advk_cmd_buffer *cmd,
             uint32_t vertex_count,
             uint32_t instance_count,
             uint32_t first_vertex,
             uint32_t first_instance)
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
   advk_emit_draw_common<CHIP>(cmd, (int32_t)first_vertex, first_instance, false);

   enum pc_di_primtype ptype = advk_prim_type(
      static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology));
   uint32_t initiator =
      CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(ptype) |
      CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
      CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY);

   struct advk_cs *cs = advk_draw_cs(cmd);
   advk_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 3);
   advk_cs_emit(cs, initiator);
   advk_cs_emit(cs, instance_count);
   advk_cs_emit(cs, vertex_count);

   cmd->need_cache_flush = true;
}

template <chip CHIP>
static void
advk_draw_indexed_hw(struct advk_cmd_buffer *cmd,
                     uint32_t index_count,
                     uint32_t instance_count,
                     uint32_t first_index,
                     int32_t vertex_offset,
                     uint32_t first_instance)
{
   if (!cmd->graphics_pipeline || !cmd->graphics_pipeline->vs)
      return;
   if (index_count == 0 || instance_count == 0 || !cmd->index_iova)
      return;

   if (cmd->device->instance->debug_flags & ADVK_DEBUG_CS) {
      mesa_logi("[ADVK:CS] DrawIndexed idx=%u inst=%u firstIdx=%u vtxOff=%d firstInst=%u topo=%u idxType=%d",
                index_count, instance_count, first_index, vertex_offset, first_instance,
                cmd->vk.dynamic_graphics_state.ia.primitive_topology, (int)cmd->index_type);
   }
   advk_emit_draw_common<CHIP>(cmd, vertex_offset, first_instance, true);

   enum pc_di_primtype ptype = advk_prim_type(
      static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology));
   uint32_t stride = advk_index_stride_bytes(cmd->index_type);
   uint32_t max_indices = cmd->index_size / stride;
   uint32_t initiator =
      CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(ptype) |
      CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_DMA) |
      CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY) |
      CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(advk_index_size(cmd->index_type));

   struct advk_cs *cs = advk_draw_cs(cmd);
   advk_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 7);
   advk_cs_emit(cs, initiator);
   advk_cs_emit(cs, instance_count);
   advk_cs_emit(cs, index_count);
   advk_cs_emit(cs, first_index);
   advk_cs_emit_qw(cs, cmd->index_iova);
   advk_cs_emit(cs, max_indices);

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
      cmd, vertexCount, instanceCount, firstVertex, firstInstance);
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
      cmd, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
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
   if (indexed && !cmd->index_iova)
      return;

   advk_emit_draw_common<CHIP>(cmd, 0, 0, indexed);

   enum pc_di_primtype ptype = advk_prim_type(
      static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology));
   uint32_t initiator =
      CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(ptype) |
      CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(indexed ? DI_SRC_SEL_DMA : DI_SRC_SEL_AUTO_INDEX) |
      CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY);
   uint32_t max_indices = 0;
   if (indexed) {
      initiator |= CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(advk_index_size(cmd->index_type));
      max_indices = cmd->index_size / advk_index_stride_bytes(cmd->index_type);
   }

   struct advk_cs *cs = advk_draw_cs(cmd);
   if (count_va) {
      enum a6xx_draw_indirect_opcode op =
         indexed ? INDIRECT_OP_INDIRECT_COUNT_INDEXED : INDIRECT_OP_INDIRECT_COUNT;
      advk_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, indexed ? 11 : 8);
      advk_cs_emit(cs, initiator);
      advk_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(op) |
                       A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(0));
      advk_cs_emit(cs, draw_count);
      if (indexed) {
         advk_cs_emit_qw(cs, cmd->index_iova);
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
                       A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(0));
      advk_cs_emit(cs, draw_count);
      if (indexed) {
         advk_cs_emit_qw(cs, cmd->index_iova);
         advk_cs_emit(cs, max_indices);
      }
      advk_cs_emit_qw(cs, indirect_va);
      advk_cs_emit(cs, stride);
   }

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
