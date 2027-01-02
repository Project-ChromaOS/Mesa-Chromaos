/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK A7xx/A8xx Hardware 2D Engine (A2D):
 *   - vkCmdCopyBufferToImage2
 *   - vkCmdCopyImageToBuffer2
 *   - vkCmdCopyImage2
 *   - vkCmdBlitImage2
 *   - vkCmdClearColorImage
 */

#include "advk_private.h"

#include "util/format/u_format.h"
#include "util/format_srgb.h"
#include "vk_format.h"

struct advk_a2d_fmt {
   enum pipe_format pfmt;
   enum a6xx_format hw_fmt;
   enum a3xx_color_swap swap;
   enum adreno_2d_ifmt ifmt;
   enum adreno_2d_output_ifmt_type out_type;
   bool srgb;
   bool half;
};

static struct advk_a2d_fmt
advk_a2d_raw_copy_fmt(uint32_t cpp)
{
   struct advk_a2d_fmt f = {};
   f.swap = WZYX;
   f.out_type = OUTPUT_IFMT_2D_UINT;
   switch (cpp) {
   case 1:
      f.pfmt = PIPE_FORMAT_R8_UINT;
      f.hw_fmt = FMT6_8_UINT;
      f.ifmt = R2D_INT8;
      f.half = false;
      break;
   case 2:
      f.pfmt = PIPE_FORMAT_R16_UINT;
      f.hw_fmt = FMT6_16_UINT;
      f.ifmt = R2D_INT16;
      f.half = false;
      break;
   case 4:
      f.pfmt = PIPE_FORMAT_R32_UINT;
      f.hw_fmt = FMT6_32_UINT;
      f.ifmt = R2D_INT32;
      break;
   case 8:
      f.pfmt = PIPE_FORMAT_R32G32_UINT;
      f.hw_fmt = FMT6_32_32_UINT;
      f.ifmt = R2D_INT32;
      break;
   default:
      f.pfmt = PIPE_FORMAT_R32G32B32A32_UINT;
      f.hw_fmt = FMT6_32_32_32_32_UINT;
      f.ifmt = R2D_INT32;
      break;
   }
   return f;
}

static struct advk_a2d_fmt
advk_a2d_color_fmt(enum pipe_format pfmt, enum a6xx_tile_mode tile_mode,
                   bool is_src = false, bool is_mutable = false)
{
   if (pfmt == PIPE_FORMAT_R64_UINT || pfmt == PIPE_FORMAT_R64_SINT)
      pfmt = PIPE_FORMAT_R32G32_UINT;
   struct advk_a2d_fmt f = {};
   f.pfmt = pfmt;
   f.hw_fmt = is_src ? fd6_texture_format(pfmt, tile_mode, false)
                     : fd6_color_format(pfmt, tile_mode);
   f.swap = is_src ? fd6_texture_swap(pfmt, tile_mode, is_mutable)
                   : fd6_color_swap(pfmt, tile_mode, is_mutable);
   f.srgb = util_format_is_srgb(pfmt);

   bool is_uint = util_format_is_pure_uint(pfmt);
   bool is_sint = util_format_is_pure_sint(pfmt);
   bool is_int = is_uint || is_sint;
   f.out_type = is_uint ? OUTPUT_IFMT_2D_UINT
                        : (is_sint ? OUTPUT_IFMT_2D_SINT : OUTPUT_IFMT_2D_FLOAT);

   if (f.srgb) {
      f.ifmt = R2D_UNORM8_SRGB;
      f.half = false;
   } else if (pfmt == PIPE_FORMAT_R9G9B9E5_FLOAT) {
      f.ifmt = R2D_FLOAT16;
      f.half = false;
   } else {
      unsigned bits = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 0);
      if (bits == 0)
         bits = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 3);
      if (bits <= 8) {
         f.ifmt = is_int ? R2D_INT8 : R2D_UNORM8;
         f.half = false;
      } else if (bits == 10 || bits == 11) {
         f.ifmt = is_int ? R2D_INT16 : R2D_FLOAT16;
         f.half = (pfmt == PIPE_FORMAT_R11G11B10_FLOAT);
      } else if (bits == 16) {
         if (util_format_is_float(pfmt)) {
            f.ifmt = R2D_FLOAT16;
            f.half = true;
         } else {
            f.ifmt = is_int ? R2D_INT16 : R2D_FLOAT32;
            f.half = false;
         }
      } else {
         f.ifmt = is_int ? R2D_INT32 : R2D_FLOAT32;
         f.half = false;
      }
   }
   return f;
}

static void
advk_pack_a2d_clear_color(enum pipe_format pfmt,
                          enum adreno_2d_ifmt ifmt,
                          const VkClearColorValue *color,
                          uint32_t clear_dw[4])
{
   memset(clear_dw, 0, 16);
   switch (ifmt) {
   case R2D_INT8:
   case R2D_INT16:
   case R2D_INT32:
      if (pfmt == PIPE_FORMAT_R64_UINT) {
         clear_dw[0] = color->uint32[0];
         clear_dw[1] = 0;
      } else if (pfmt == PIPE_FORMAT_R64_SINT) {
         clear_dw[0] = color->uint32[0];
         clear_dw[1] = (color->int32[0] < 0) ? 0xffffffffu : 0u;
      } else {
         memcpy(clear_dw, color->uint32, 16);
      }
      break;
   case R2D_FLOAT16:
      for (int c = 0; c < 4; c++)
         clear_dw[c] = _mesa_float_to_half(color->float32[c]);
      break;
   case R2D_FLOAT32:
      memcpy(clear_dw, color->float32, 16);
      break;
   case R2D_UNORM8_SRGB:
      for (int c = 0; c < 3; c++)
         clear_dw[c] = util_format_linear_float_to_srgb_8unorm(color->float32[c]);
      clear_dw[3] = (uint32_t)(CLAMP(color->float32[3], 0.0f, 1.0f) * 255.0f + 0.5f);
      break;
   default:
      if (util_format_is_snorm(pfmt)) {
         for (int c = 0; c < 4; c++) {
            float v = CLAMP(color->float32[c], -1.0f, 1.0f);
            clear_dw[c] = (uint32_t)(uint8_t)(int8_t)roundf(v * 127.0f);
         }
      } else {
         for (int c = 0; c < 4; c++) {
            float v = CLAMP(color->float32[c], 0.0f, 1.0f);
            clear_dw[c] = (uint32_t)(v * 255.0f + 0.5f);
         }
      }
      break;
   }
}

template <chip CHIP>
static void
advk_a2d_flush_before(struct advk_cmd_buffer *cmd)
{
   /* Fast path: consecutive independent A2D transfers/clears outside a render
    * pass share Sysmem Color CCU and require no inter-op WFI or L2 flush
    * (dependent ops are ordered by explicit Vulkan pipeline barriers). */
   if (!cmd->render.active &&
       cmd->ccu_mode == ADVK_CCU_SYSMEM &&
       cmd->last_op_was_a2d &&
       (cmd->pending_flushes & (ADVK_FLUSH_UCHE | ADVK_FLUSH_CCU_DEPTH |
                                ADVK_INV_CCU_COLOR)) == 0) {
      return;
   }

   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   enum advk_ccu_mode prev = cmd->ccu_mode;
   bool was_non_sysmem = (prev == ADVK_CCU_GMEM || prev == ADVK_CCU_HYBRID_Z);
   if (cmd->need_cache_flush && (cmd->pending_flushes & ADVK_FLUSH_WRITE_MASK) == 0) {
      cmd->pending_flushes |= ADVK_FLUSH_UCHE |
                              ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
   }
   uint32_t pf = cmd->pending_flushes;
   uint32_t wr = pf & ADVK_FLUSH_WRITE_MASK;
   bool emitted = false;
   if (wr != 0) {
      if (wr & ADVK_FLUSH_BLIT_CACHE)
         advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_BLIT_CACHE);
      if (wr & ADVK_FLUSH_CCU_COLOR)
         advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_COLOR);
      if (wr & ADVK_FLUSH_CCU_DEPTH)
         advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_DEPTH);
      if ((wr & ADVK_FLUSH_UCHE) ||
          ((wr & (ADVK_FLUSH_CCU_COLOR | ADVK_FLUSH_CCU_DEPTH)) &&
           cmd->device->pdev->info->props.ubwc_coherency_quirk))
         advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CACHE_CLEAN);
      emitted = true;
   }
   if (prev != ADVK_CCU_SYSMEM) {
      advk_emit_ccu_config_mode(cmd, ADVK_CCU_SYSMEM);
      if (was_non_sysmem) {
         advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
         advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
         emitted = true;
      }
   } else {
      if (pf & ADVK_INV_CCU_COLOR) {
         advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
         emitted = true;
      }
      if (pf & ADVK_INV_CCU_DEPTH) {
         advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
         emitted = true;
      }
   }
   if (emitted || (pf & ADVK_INV_UCHE)) {
      advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CACHE_INVALIDATE);
      advk_cs_emit_wfi(&cmd->cs);
   }
   cmd->pending_flushes = 0;
   cmd->need_cache_flush = false;
   cmd->last_op_was_a2d = false;
}

struct advk_a2d_ubwc {
   bool enabled;
   bool is_mutable;
   uint64_t flag_va;
   uint32_t flag_pitch;
   uint32_t flag_apitch;
};

static inline struct advk_a2d_ubwc
advk_a2d_ubwc_for(const struct advk_image *img,
                  const struct fdl_layout *l,
                  uint64_t plane_off,
                  uint32_t mip,
                  uint32_t slice)
{
   if (!fdl_ubwc_enabled(l, mip))
      return (struct advk_a2d_ubwc){};
   return (struct advk_a2d_ubwc){
      .enabled = true,
      .is_mutable = l->is_mutable && (fdl_tile_mode(l, mip) == TILE6_3),
      .flag_va = img->iova + plane_off + fdl_ubwc_offset(l, mip, slice),
      .flag_pitch = fdl_ubwc_pitch(l, mip),
      .flag_apitch = (uint32_t)(l->ubwc_layer_size >> 2),
   };
}

/* Build a lossless A2D copy format pair for raw buffer <-> image or image <-> image
 * transfers that accounts for Adreno's tiled WZYX canonical channel order vs linear
 * channel order (e.g. B8G8R8A8_*, A2R10G10B10_*, A1R5G5B5, A4R4G4B4, R4G4B4A4,
 * and A1B5G5R5 which uses FMT6_1_5_5_5_UNORM + WXYZ when linear on TPL1). */
static void
advk_a2d_pick_swap_copy_fmt(enum pipe_format pfmt,
                            enum a6xx_tile_mode src_base_tile,
                            bool src_mutable,
                            enum a6xx_tile_mode dst_base_tile,
                            bool dst_mutable,
                            struct advk_a2d_fmt *out_src,
                            struct advk_a2d_fmt *out_dst)
{
   uint32_t cpp = util_format_get_blocksize(pfmt);
   enum a3xx_color_swap src_swap = fd6_color_swap(pfmt, src_base_tile, src_mutable);
   enum a3xx_color_swap dst_swap = fd6_color_swap(pfmt, dst_base_tile, dst_mutable);
   unsigned bits0 = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 0);

   /* Adreno TILE6_3 uses a distinct 16x8 block layout for 2-channel 8-bit R8G8_*
    * formats (vs 32x4 for 16-bit single-channel formats), so raw copies MUST use
    * FMT6_8_8_UINT rather than FMT6_16_UINT to preserve tile swizzling. */
   if (cpp == 2 && bits0 == 8 && util_format_get_nr_components(pfmt) == 2) {
      *out_src = (struct advk_a2d_fmt){
         .pfmt = PIPE_FORMAT_R8G8_UINT,
         .hw_fmt = FMT6_8_8_UINT,
         .swap = src_swap,
         .ifmt = R2D_INT8,
         .out_type = OUTPUT_IFMT_2D_UINT,
      };
      *out_dst = *out_src;
      out_dst->swap = dst_swap;
      return;
   }

   if (src_swap == dst_swap) {
      *out_src = advk_a2d_raw_copy_fmt(cpp);
      *out_dst = *out_src;
      return;
   }

   if (cpp == 4 && bits0 == 8) {
      *out_src = (struct advk_a2d_fmt){
         .pfmt = PIPE_FORMAT_R8G8B8A8_UINT,
         .hw_fmt = FMT6_8_8_8_8_UINT,
         .swap = src_swap,
         .ifmt = R2D_INT8,
         .out_type = OUTPUT_IFMT_2D_UINT,
      };
      *out_dst = *out_src;
      out_dst->swap = dst_swap;
      return;
   }
   if (cpp == 4 && bits0 == 10) {
      *out_src = (struct advk_a2d_fmt){
         .pfmt = PIPE_FORMAT_R10G10B10A2_UINT,
         .hw_fmt = FMT6_10_10_10_2_UINT,
         .swap = src_swap,
         .ifmt = R2D_INT16,
         .out_type = OUTPUT_IFMT_2D_UINT,
      };
      *out_dst = *out_src;
      out_dst->swap = dst_swap;
      return;
   }

   /* 16-bit packed swapped UNORM formats: let fd6_texture_{format,swap} and
    * fd6_color_{format,swap} pick the exact HW format & swap (critical for
    * A1B5G5R5/A1R5G5B5 linear FMT6_1_5_5_5_UNORM!). */
   *out_src = advk_a2d_color_fmt(pfmt, src_base_tile, true, src_mutable);
   out_src->srgb = false;
   *out_dst = advk_a2d_color_fmt(pfmt, dst_base_tile, false, dst_mutable);
   out_dst->srgb = false;
}

/* Pick a lossless A2D format pair for buffer<->image and image<->image copies.
 * When either surface uses UBWC, the A2D hardware format MUST belong to the
 * same UBWC compression family as the image's native format (never FMT6_32_UINT
 * on an RGBA8_UNORM or Z32_FLOAT UBWC surface!). */
static void
advk_a2d_pick_copy_fmt(enum pipe_format pfmt,
                       enum a6xx_tile_mode src_base_tile,
                       bool src_mutable,
                       bool src_ubwc,
                       enum a6xx_tile_mode dst_base_tile,
                       bool dst_mutable,
                       bool dst_ubwc,
                       struct advk_a2d_fmt *out_src,
                       struct advk_a2d_fmt *out_dst)
{
   if (!src_ubwc && !dst_ubwc) {
      advk_a2d_pick_swap_copy_fmt(pfmt, src_base_tile, src_mutable,
                                  dst_base_tile, dst_mutable, out_src, out_dst);
      return;
   }

   if (pfmt == PIPE_FORMAT_Z32_FLOAT) {
      *out_src = (struct advk_a2d_fmt){
         .pfmt = PIPE_FORMAT_R32_FLOAT,
         .hw_fmt = FMT6_32_FLOAT,
         .swap = WZYX,
         .ifmt = R2D_FLOAT32,
         .out_type = OUTPUT_IFMT_2D_FLOAT,
      };
      *out_dst = *out_src;
      return;
   }
   if (pfmt == PIPE_FORMAT_Z16_UNORM) {
      *out_src = advk_a2d_color_fmt(PIPE_FORMAT_R16_UNORM, src_base_tile, true, src_mutable);
      *out_dst = advk_a2d_color_fmt(PIPE_FORMAT_R16_UNORM, dst_base_tile, false, dst_mutable);
      return;
   }

   uint32_t cpp = util_format_get_blocksize(pfmt);
   unsigned ncomp = util_format_get_nr_components(pfmt);
   unsigned bits0 = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 0);
   enum a3xx_color_swap src_swap = fd6_color_swap(pfmt, src_base_tile, src_mutable);
   enum a3xx_color_swap dst_swap = fd6_color_swap(pfmt, dst_base_tile, dst_mutable);
   bool is_float = util_format_is_float(pfmt);

   /* On A7xx/A8xx (ubwc_unorm_snorm_int_compatible), 8-bit and 16-bit uniform-width
    * non-float formats share UBWC compression with their matching-channel UINT
    * format while remaining 100% bit-exact (no sRGB / denorm modification). */
   if (!is_float && bits0 == 8 && cpp == 4 && ncomp >= 3) {
      *out_src = (struct advk_a2d_fmt){
         .pfmt = PIPE_FORMAT_R8G8B8A8_UINT,
         .hw_fmt = FMT6_8_8_8_8_UINT,
         .swap = src_swap,
         .ifmt = R2D_INT8,
         .out_type = OUTPUT_IFMT_2D_UINT,
      };
      *out_dst = *out_src;
      out_dst->swap = dst_swap;
      return;
   }
   if (!is_float && bits0 == 8 && cpp == 2 && ncomp == 2) {
      *out_src = (struct advk_a2d_fmt){
         .pfmt = PIPE_FORMAT_R8G8_UINT,
         .hw_fmt = FMT6_8_8_UINT,
         .swap = src_swap,
         .ifmt = R2D_INT8,
         .out_type = OUTPUT_IFMT_2D_UINT,
      };
      *out_dst = *out_src;
      out_dst->swap = dst_swap;
      return;
   }
   if (!is_float && bits0 == 16 && cpp == 2 && ncomp == 1) {
      *out_src = (struct advk_a2d_fmt){
         .pfmt = PIPE_FORMAT_R16_UINT,
         .hw_fmt = FMT6_16_UINT,
         .swap = src_swap,
         .ifmt = R2D_INT16,
         .out_type = OUTPUT_IFMT_2D_UINT,
      };
      *out_dst = *out_src;
      out_dst->swap = dst_swap;
      return;
   }
   if (!is_float && bits0 == 16 && cpp == 4 && ncomp == 2) {
      *out_src = (struct advk_a2d_fmt){
         .pfmt = PIPE_FORMAT_R16G16_UINT,
         .hw_fmt = FMT6_16_16_UINT,
         .swap = src_swap,
         .ifmt = R2D_INT16,
         .out_type = OUTPUT_IFMT_2D_UINT,
      };
      *out_dst = *out_src;
      out_dst->swap = dst_swap;
      return;
   }
   if (!is_float && bits0 == 16 && cpp == 8 && ncomp >= 3) {
      *out_src = (struct advk_a2d_fmt){
         .pfmt = PIPE_FORMAT_R16G16B16A16_UINT,
         .hw_fmt = FMT6_16_16_16_16_UINT,
         .swap = src_swap,
         .ifmt = R2D_INT16,
         .out_type = OUTPUT_IFMT_2D_UINT,
      };
      *out_dst = *out_src;
      out_dst->swap = dst_swap;
      return;
   }
   if (!is_float && bits0 == 32) {
      *out_src = advk_a2d_raw_copy_fmt(cpp);
      out_src->swap = src_swap;
      *out_dst = *out_src;
      out_dst->swap = dst_swap;
      return;
   }

   /* Float formats and packed formats (R5G6B5, A1R5G5B5, R4G4B4A4, R10G10B10A2,
    * R11G11B10F, etc.): use native channel format with sRGB disabled. */
   *out_src = advk_a2d_color_fmt(pfmt, src_base_tile, true, src_mutable);
   out_src->srgb = false;
   *out_dst = advk_a2d_color_fmt(pfmt, dst_base_tile, false, dst_mutable);
   out_dst->srgb = false;
}

template <chip CHIP>
static void
advk_a2d_flush_after(struct advk_cmd_buffer *cmd)
{
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_COLOR);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CACHE_INVALIDATE);
   advk_cs_emit_wfi(&cmd->cs);
   cmd->pending_flushes = 0;
   cmd->need_cache_flush = false;
   cmd->last_op_was_a2d = false;
}

/* Deferred flush tracking for top-level Vulkan transfer/clear/blit ops:
 * A2D writes through Color CCU, so record pending Color CCU clean + Depth/UCHE
 * invalidation and let the subsequent Vulkan barrier / RP / EndCB flush once. */
static inline void
advk_a2d_mark_written(struct advk_cmd_buffer *cmd)
{
   cmd->need_cache_flush = true;
   cmd->pending_flushes |= ADVK_FLUSH_CCU_COLOR | ADVK_FLUSH_BLIT_CACHE |
                           ADVK_INV_CCU_DEPTH | ADVK_INV_UCHE;
   cmd->last_op_was_a2d = true;
}

/* Minimal flush after A2D load-op clears immediately preceding a Sysmem render
 * pass: A2D writes through Color CCU (never UCHE), so only clean Color CCU and
 * invalidate the cleared target CCU(s); defer UCHE invalidate to next barrier. */
template <chip CHIP>
static void
advk_a2d_flush_after_clear(struct advk_cmd_buffer *cmd,
                           bool cleared_color,
                           bool cleared_depth)
{
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_COLOR);
   if (cleared_color)
      advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
   if (cleared_depth)
      advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
   advk_cs_emit_wfi(&cmd->cs);
   cmd->pending_flushes |= ADVK_INV_UCHE;
}

void
advk_a2d_flush_before_cmd(struct advk_cmd_buffer *cmd)
{
   ADVK_CALLX(cmd->device, advk_a2d_flush_before)(cmd);
}

void
advk_a2d_flush_after_cmd(struct advk_cmd_buffer *cmd)
{
   ADVK_CALLX(cmd->device, advk_a2d_flush_after)(cmd);
}

void
advk_a2d_flush_after_clear_cmd(struct advk_cmd_buffer *cmd,
                               bool cleared_color,
                               bool cleared_depth)
{
   ADVK_CALLX(cmd->device, advk_a2d_flush_after_clear)(cmd, cleared_color, cleared_depth);
}

static inline enum a3xx_msaa_samples
advk_a2d_msaa_samples(uint32_t samples)
{
   switch (samples) {
   case 2:  return MSAA_TWO;
   case 4:  return MSAA_FOUR;
   case 8:  return MSAA_EIGHT;
   default: return MSAA_ONE;
   }
}

template <chip CHIP>
static void
advk_a2d_emit_copy_2d(struct advk_cmd_buffer *cmd,
                      uint64_t src_va,
                      uint32_t src_pitch,
                      uint32_t src_w,
                      uint32_t src_h,
                      enum a6xx_tile_mode src_tile,
                      const struct advk_a2d_fmt *src_fmt,
                      int32_t sx0, int32_t sy0, int32_t sx1, int32_t sy1,
                      uint64_t dst_va,
                      uint32_t dst_pitch,
                      enum a6xx_tile_mode dst_tile,
                      const struct advk_a2d_fmt *dst_fmt,
                      uint32_t dx0, uint32_t dy0, uint32_t dx1, uint32_t dy1,
                      bool filter_linear,
                      bool raw_copy,
                      enum a6xx_a2d_pixel_op pixel_op = PIXEL_OP_DISABLED,
                      enum adreno_rb_blend_factor c_src = FACTOR_ZERO,
                      enum adreno_rb_blend_factor c_dst = FACTOR_ZERO,
                      enum adreno_rb_blend_factor a_src = FACTOR_ZERO,
                      enum adreno_rb_blend_factor a_dst = FACTOR_ZERO,
                      enum a6xx_rotation rotate = ROTATE_0,
                      struct advk_a2d_ubwc src_ubwc = {},
                      struct advk_a2d_ubwc dst_ubwc = {},
                      enum a3xx_msaa_samples src_samples = MSAA_ONE,
                      bool samples_average = false)
{
   struct advk_cs *cs = &cmd->cs;

   (void)raw_copy;

   advk_cs_emit_marker<CHIP>(cs, RM6_BLIT2DSCALE, false);

   /* Setup A2D BLT control (GRAS + RB + SP + TPL1).
    * Adreno HW requires SP_A2D_OUTPUT_INFO to remap 10_10_10_2_UNORM_DEST to
    * 16_16_16_16_FLOAT; programming 10_10_10_2_UNORM_DEST directly hangs A8xx. */
   bool is_z24s8_dst = (dst_fmt->hw_fmt == FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8);
   enum a6xx_format sp_out_fmt =
      (dst_fmt->hw_fmt == FMT6_10_10_10_2_UNORM_DEST)
         ? FMT6_16_16_16_16_FLOAT
         : dst_fmt->hw_fmt;
   advk_cs_emit_regs(cs,
      GRAS_A2D_BLT_CNTL(CHIP,
         .rotate = rotate,
         .color_format = dst_fmt->hw_fmt,
         .is_src_yuv = is_z24s8_dst,
         .mask = 0xf,
         .ifmt = dst_fmt->ifmt,
      ),
      A6XX_RB_A2D_BLT_CNTL(
         .rotate = rotate,
         .color_format = dst_fmt->hw_fmt,
         .is_src_yuv = is_z24s8_dst,
         .mask = 0xf,
         .ifmt = dst_fmt->ifmt,
      ),
      A6XX_RB_A2D_PIXEL_CNTL(
         .pixel_op = pixel_op,
         .color_src_factor = c_src,
         .color_dst_factor = c_dst,
         .alpha_src_factor = a_src,
         .alpha_dst_factor = a_dst,
      ),
      SP_A2D_OUTPUT_INFO(CHIP,
         .half_precision = dst_fmt->half,
         .ifmt_type = dst_fmt->out_type,
         .color_format = sp_out_fmt,
         .srgb = dst_fmt->srgb,
         .mask = 0xf,
      ),
      TPL1_A2D_BLT_CNTL(CHIP,
         .raw_copy = false,
         .type = A6XX_TEX_2D,
      ),
      TPL1_A2D_WINDOW_OFFSET(CHIP, .x = 0, .y = 0),
      GRAS_A2D_SCISSOR_TL(CHIP, .x = dx0, .y = dy0),
      GRAS_A2D_SCISSOR_BR(CHIP, .x = dx1, .y = dy1),
   );

   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs, TPL1_A2D_FILTER_CNTL(CHIP, 0));
   }

   /* Source texture setup (unk20/unk22 are mandatory on A7xx/A8xx TPL1 A2D!). */
   advk_cs_emit_regs(cs,
      TPL1_A2D_SRC_TEXTURE_INFO(CHIP,
         .color_format = src_fmt->hw_fmt,
         .tile_mode = src_tile,
         .color_swap = src_fmt->swap,
         .flags = src_ubwc.enabled,
         .srgb = src_fmt->srgb,
         .samples = src_samples,
         .filter = filter_linear,
         .samples_average = samples_average,
         .unk20 = true,
         .unk22 = true,
         .mutableen = src_ubwc.is_mutable,
      ),
      TPL1_A2D_SRC_TEXTURE_SIZE(CHIP,
         .width = src_w,
         .height = src_h,
      ),
      TPL1_A2D_SRC_TEXTURE_BASE(CHIP, .qword = src_va),
      TPL1_A2D_SRC_TEXTURE_PITCH(CHIP, .pitch = src_pitch),
      TPL1_A2D_SRC_TEXTURE_FLAG_BASE(CHIP, .qword = src_ubwc.flag_va),
      TPL1_A2D_SRC_TEXTURE_FLAG_PITCH(CHIP, src_ubwc.flag_pitch),
   );

   /* Destination surface setup. */
   advk_cs_emit_regs(cs,
      A6XX_RB_A2D_DEST_BUFFER_INFO(
         .color_format = dst_fmt->hw_fmt,
         .tile_mode = dst_tile,
         .color_swap = dst_fmt->swap,
         .flags = dst_ubwc.enabled,
         .srgb = dst_fmt->srgb,
         .samples = MSAA_ONE,
         .mutableen = dst_ubwc.is_mutable,
      ),
      A6XX_RB_A2D_DEST_BUFFER_BASE(.qword = dst_va),
      A6XX_RB_A2D_DEST_BUFFER_PITCH(dst_pitch),
      A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE(.qword = dst_ubwc.flag_va),
      A6XX_RB_A2D_DEST_FLAG_BUFFER_PITCH(
         .pitch = dst_ubwc.flag_pitch,
         .array_pitch = dst_ubwc.flag_apitch,
      ),
      RB_A2D_DEST_BUFFER_ARRAY_PITCH(CHIP, 0),
   );

   /* Source & destination rects (inclusive bottom-right). */
   advk_cs_emit_regs(cs,
      GRAS_A2D_SRC_XMIN(CHIP, sx0),
      GRAS_A2D_SRC_XMAX(CHIP, sx1),
      GRAS_A2D_SRC_YMIN(CHIP, sy0),
      GRAS_A2D_SRC_YMAX(CHIP, sy1),
      GRAS_A2D_DEST_TL(CHIP, .x = dx0, .y = dy0),
      GRAS_A2D_DEST_BR(CHIP, .x = dx1, .y = dy1),
   );

   /* Execute 2D blit. */
   advk_cs_emit_pkt7(cs, CP_BLIT, 1);
   advk_cs_emit(cs, CP_BLIT_0_OP(BLIT_OP_SCALE));
}

template <chip CHIP>
static void
advk_a2d_emit_clear_2d(struct advk_cmd_buffer *cmd,
                       uint64_t dst_va,
                       uint32_t dst_pitch,
                       enum a6xx_tile_mode dst_tile,
                       const struct advk_a2d_fmt *dst_fmt,
                       uint32_t dx0, uint32_t dy0, uint32_t dx1, uint32_t dy1,
                       const uint32_t clear_dw[4],
                       enum a6xx_a2d_pixel_op pixel_op = PIXEL_OP_DISABLED,
                       enum adreno_rb_blend_factor c_src = FACTOR_ZERO,
                       enum adreno_rb_blend_factor c_dst = FACTOR_ZERO,
                       enum adreno_rb_blend_factor a_src = FACTOR_ZERO,
                       enum adreno_rb_blend_factor a_dst = FACTOR_ZERO,
                       struct advk_a2d_ubwc dst_ubwc = {})
{
   struct advk_cs *cs = &cmd->cs;

   advk_cs_emit_marker<CHIP>(cs, RM6_BLIT2DSCALE, false);

   enum a6xx_format sp_out_fmt =
      (dst_fmt->hw_fmt == FMT6_10_10_10_2_UNORM_DEST)
         ? FMT6_16_16_16_16_FLOAT
         : dst_fmt->hw_fmt;

   advk_cs_emit_regs(cs,
      GRAS_A2D_BLT_CNTL(CHIP,
         .solid_color = true,
         .color_format = dst_fmt->hw_fmt,
         .is_src_yuv = false,
         .mask = 0xf,
         .ifmt = dst_fmt->ifmt,
         .raster_mode = TYPE_TILED,
      ),
      A6XX_RB_A2D_BLT_CNTL(
         .solid_color = true,
         .color_format = dst_fmt->hw_fmt,
         .is_src_yuv = false,
         .mask = 0xf,
         .ifmt = dst_fmt->ifmt,
         .raster_mode = TYPE_TILED,
      ),
      A6XX_RB_A2D_PIXEL_CNTL(
         .pixel_op = pixel_op,
         .color_src_factor = c_src,
         .color_dst_factor = c_dst,
         .alpha_src_factor = a_src,
         .alpha_dst_factor = a_dst,
      ),
      SP_A2D_OUTPUT_INFO(CHIP,
         .half_precision = dst_fmt->half,
         .ifmt_type = dst_fmt->out_type,
         .color_format = sp_out_fmt,
         .srgb = dst_fmt->srgb,
         .mask = 0xf,
      ),
      TPL1_A2D_BLT_CNTL(CHIP,
         .raw_copy = false,
         .type = A6XX_TEX_2D,
      ),
      A6XX_RB_A2D_DEST_BUFFER_INFO(
         .color_format = dst_fmt->hw_fmt,
         .tile_mode = dst_tile,
         .color_swap = dst_fmt->swap,
         .flags = dst_ubwc.enabled,
         .srgb = dst_fmt->srgb,
         .samples = MSAA_ONE,
         .mutableen = dst_ubwc.is_mutable,
      ),
      A6XX_RB_A2D_DEST_BUFFER_BASE(.qword = dst_va),
      A6XX_RB_A2D_DEST_BUFFER_PITCH(dst_pitch),
      A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE(.qword = dst_ubwc.flag_va),
      A6XX_RB_A2D_DEST_FLAG_BUFFER_PITCH(
         .pitch = dst_ubwc.flag_pitch,
         .array_pitch = dst_ubwc.flag_apitch,
      ),
      RB_A2D_DEST_BUFFER_ARRAY_PITCH(CHIP, 0),
      A6XX_RB_A2D_CLEAR_COLOR_DW0(clear_dw[0]),
      A6XX_RB_A2D_CLEAR_COLOR_DW1(clear_dw[1]),
      A6XX_RB_A2D_CLEAR_COLOR_DW2(clear_dw[2]),
      A6XX_RB_A2D_CLEAR_COLOR_DW3(clear_dw[3]),
      GRAS_A2D_SCISSOR_TL(CHIP, .x = dx0, .y = dy0),
      GRAS_A2D_SCISSOR_BR(CHIP, .x = dx1, .y = dy1),
      GRAS_A2D_DEST_TL(CHIP, .x = dx0, .y = dy0),
      GRAS_A2D_DEST_BR(CHIP, .x = dx1, .y = dy1),
   );

   advk_cs_emit_pkt7(cs, CP_BLIT, 1);
   advk_cs_emit(cs, CP_BLIT_0_OP(BLIT_OP_SCALE));
}

/* Linear byte-exact 1D/2D buffer copy:
 *   - Tiny 4B-aligned copies (<= 4 KiB): zero-overhead CP_MEMCPY.
 *   - Larger or unaligned copies: Hardware A2D 2D/1D blits (100+ GB/s vs
 *     ~10 MB/s SQE CP_MEMCPY, preventing KGSL 2s hangcheck timeouts on
 *     multi-megabyte Blender uploads!). */
template <chip CHIP>
static void
advk_a2d_copy_linear_bytes(struct advk_cmd_buffer *cmd,
                           uint64_t src_va,
                           uint64_t dst_va,
                           uint64_t bytes,
                           bool flush_before = false,
                           bool flush_after = true,
                           bool allow_memcpy = true,
                           uint32_t forced_block_size = 0)
{
   if (bytes == 0)
      return;

   /* Tiny 4-byte aligned copies (<= 4 KiB): CP_MEMCPY avoids A2D flush cost. */
   if (allow_memcpy && bytes <= 4096u &&
       (src_va & 3) == 0 && (dst_va & 3) == 0 && (bytes & 3) == 0) {
      if (flush_before) {
         advk_a2d_flush_before<CHIP>(cmd);
         advk_cs_emit_pkt7(&cmd->cs, CP_WAIT_MEM_WRITES, 0);
         advk_cs_emit_wfm(&cmd->cs);
      }
      advk_cs_emit_pkt7(&cmd->cs, CP_MEMCPY, 5);
      advk_cs_emit(&cmd->cs, (uint32_t)(bytes >> 2));
      advk_cs_emit_qw(&cmd->cs, src_va);
      advk_cs_emit_qw(&cmd->cs, dst_va);
      advk_cs_emit_wfm(&cmd->cs);
      /* CP_MEMCPY writes RAM directly, bypassing UCHE/CCU; mark dirty so any
       * subsequent A2D/GPU access invalidates stale cache lines. */
      cmd->need_cache_flush = true;
      cmd->pending_flushes |= ADVK_INV_UCHE | ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
      cmd->last_op_was_a2d = false;
      return;
   }

   /* Hardware A2D copy using the largest common element width (16B / 4B / 1B). */
   if (flush_before)
      advk_a2d_flush_before<CHIP>(cmd);

   uint64_t align_mask = src_va | dst_va | bytes;
   uint32_t block_size = forced_block_size
                            ? forced_block_size
                            : (!(align_mask & 15u) ? 16u : (!(align_mask & 3u) ? 4u : 1u));
   struct advk_a2d_fmt fmt = advk_a2d_raw_copy_fmt(block_size);

   /* 2D bulk path when src & dst share the same mod-64 offset (>= 16 KiB):
    * copies up to 128 MiB in a single CP_BLIT! */
   if ((src_va & 63u) == (dst_va & 63u) && bytes >= 16384u) {
      if (src_va & 63u) {
         uint32_t off_b = (uint32_t)(src_va & 63u);
         uint32_t head_b = 64u - off_b;
         uint32_t off_x = off_b / block_size;
         uint32_t w = head_b / block_size;
         advk_a2d_emit_copy_2d<CHIP>(
            cmd,
            src_va & ~63ULL, 0, off_x + w, 1, TILE6_LINEAR, &fmt,
            (int32_t)off_x, 0, (int32_t)(off_x + w - 1u), 0,
            dst_va & ~63ULL, 0, TILE6_LINEAR, &fmt,
            off_x, 0, off_x + w - 1u, 0,
            false, true);
         src_va += head_b;
         dst_va += head_b;
         bytes -= head_b;
      }

      const uint32_t row_bytes = 16384u;
      const uint32_t row_w = row_bytes / block_size;
      while (bytes >= row_bytes) {
         uint32_t rows = (uint32_t)MIN2(bytes / row_bytes, UINT64_C(8192));
         advk_a2d_emit_copy_2d<CHIP>(
            cmd,
            src_va, row_bytes, row_w, rows, TILE6_LINEAR, &fmt,
            0, 0, (int32_t)(row_w - 1u), (int32_t)(rows - 1u),
            dst_va, row_bytes, TILE6_LINEAR, &fmt,
            0, 0, row_w - 1u, rows - 1u,
            false, true);
         uint64_t chunk = (uint64_t)rows * row_bytes;
         src_va += chunk;
         dst_va += chunk;
         bytes -= chunk;
      }
   }

   /* General 1D strip path (mismatched mod-64 alignments or < 16 KiB tail). */
   uint64_t blocks = bytes / block_size;
   while (blocks > 0) {
      uint32_t src_x = (uint32_t)(src_va & 63u) / block_size;
      uint32_t dst_x = (uint32_t)(dst_va & 63u) / block_size;
      uint32_t w = (uint32_t)MIN2(blocks, (uint64_t)MIN2(16384u - src_x, 16384u - dst_x));

      advk_a2d_emit_copy_2d<CHIP>(
         cmd,
         src_va & ~63ULL, 0, src_x + w, 1, TILE6_LINEAR, &fmt,
         (int32_t)src_x, 0, (int32_t)(src_x + w - 1u), 0,
         dst_va & ~63ULL, 0, TILE6_LINEAR, &fmt,
         dst_x, 0, dst_x + w - 1u, 0,
         false, true);

      uint64_t chunk = (uint64_t)w * block_size;
      src_va += chunk;
      dst_va += chunk;
      blocks -= w;
   }

   if (flush_after)
      advk_a2d_mark_written(cmd);
}

template <chip CHIP>
static void
advk_a2d_copy_buffer_hw(struct advk_cmd_buffer *cmd,
                        uint64_t src_va,
                        uint64_t dst_va,
                        uint64_t bytes)
{
   advk_a2d_copy_linear_bytes<CHIP>(cmd, src_va, dst_va, bytes, true, true);
}

void
advk_a2d_copy_buffer(struct advk_cmd_buffer *cmd,
                     uint64_t src_va,
                     uint64_t dst_va,
                     uint64_t bytes)
{
   ADVK_CALLX(cmd->device, advk_a2d_copy_buffer_hw)(cmd, src_va, dst_va, bytes);
}

template <chip CHIP>
static void
advk_a2d_fill_buffer_hw(struct advk_cmd_buffer *cmd,
                        uint64_t dst_va,
                        uint64_t total_dw,
                        uint32_t data)
{
   if (total_dw == 0)
      return;

   advk_a2d_flush_before<CHIP>(cmd);

   struct advk_a2d_fmt r32 = advk_a2d_raw_copy_fmt(4);
   struct advk_a2d_fmt r32x4 = advk_a2d_raw_copy_fmt(16);
   uint32_t cdw1[4] = { data, 0, 0, 0 };
   uint32_t cdw4[4] = { data, data, data, data };

   /* Peel unaligned < 64B head via 1D R32_UINT clear so bulk clears start on a
    * fresh 64B cacheline boundary (zero CCU format-mismatch hazard). */
   if (dst_va & 63u) {
      uint32_t dst_x = (uint32_t)(dst_va & 63u) / 4u;
      uint32_t head_dw = (uint32_t)MIN2(total_dw, (uint64_t)(16u - dst_x));
      advk_a2d_emit_clear_2d<CHIP>(
         cmd, dst_va & ~63ULL, 0, TILE6_LINEAR, &r32,
         dst_x, 0, dst_x + head_dw - 1u, 0, cdw1);
      dst_va += (uint64_t)head_dw * 4u;
      total_dw -= head_dw;
   }

   /* Bulk 2D R32G32B32A32_UINT clear: 1024 px * 16B = 16 KiB/row, up to
    * 8192 rows = 128 MiB in a single hardware CP_BLIT! */
   const uint32_t row_dw = 4096u;
   const uint32_t row_bytes = 16384u;
   while (total_dw >= row_dw) {
      uint32_t rows = (uint32_t)MIN2(total_dw / row_dw, UINT64_C(8192));
      advk_a2d_emit_clear_2d<CHIP>(
         cmd, dst_va, row_bytes, TILE6_LINEAR, &r32x4,
         0, 0, 1023u, rows - 1u, cdw4);
      dst_va += (uint64_t)rows * row_bytes;
      total_dw -= (uint64_t)rows * row_dw;
   }

   /* Remaining < 16 KiB tail on a fresh 64B-aligned address via 1D R32_UINT. */
   if (total_dw > 0) {
      advk_a2d_emit_clear_2d<CHIP>(
         cmd, dst_va, 0, TILE6_LINEAR, &r32,
         0, 0, (uint32_t)total_dw - 1u, 0, cdw1);
   }

   advk_a2d_mark_written(cmd);
}

void
advk_a2d_fill_buffer(struct advk_cmd_buffer *cmd,
                     uint64_t dst_va,
                     uint64_t total_dw,
                     uint32_t data)
{
   ADVK_CALLX(cmd->device, advk_a2d_fill_buffer_hw)(cmd, dst_va, total_dw, data);
}

static enum a6xx_rotation
advk_qcom_transform_to_rot(const void *pNext, bool *out_swap_wh)
{
   *out_swap_wh = false;
   const VkCopyCommandTransformInfoQCOM *tr =
      vk_find_struct_const(pNext, COPY_COMMAND_TRANSFORM_INFO_QCOM);
   if (!tr)
      return ROTATE_0;
   switch (tr->transform) {
   case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:
      *out_swap_wh = true;
      return ROTATE_90;
   case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR:
      return ROTATE_180;
   case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR:
      *out_swap_wh = true;
      return ROTATE_270;
   default:
      return ROTATE_0;
   }
}

static uint32_t
advk_a2d_plane_for_aspect(const struct advk_image *img,
                          VkImageAspectFlags aspect,
                          uint64_t *out_base_iova,
                          enum pipe_format *out_pfmt)
{
   uint32_t plane = 0;
   if (img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      plane = (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) ? 1u : 0u;
   } else if (aspect & VK_IMAGE_ASPECT_PLANE_2_BIT) {
      plane = MIN2(2u, MAX2(img->plane_count, 1u) - 1u);
   } else if (aspect & VK_IMAGE_ASPECT_PLANE_1_BIT) {
      plane = MIN2(1u, MAX2(img->plane_count, 1u) - 1u);
   }
   *out_base_iova = img->plane_iova[plane] ? img->plane_iova[plane]
                                           : (img->iova + img->plane_offset[plane]);
   *out_pfmt = img->layout[plane].format;
   return plane;
}

struct advk_mem_img_region {
   uint64_t addr;
   uint32_t row_length;
   uint32_t image_height;
   VkImageSubresourceLayers subres;
   VkOffset3D offset;
   VkExtent3D extent;
   const void *pNext;
};

template <chip CHIP>
static void
advk_copy_mem_to_image_regions_hw(struct advk_cmd_buffer *cmd,
                                  struct advk_image *dst,
                                  uint32_t region_count,
                                  const struct advk_mem_img_region *regions)
{
   advk_a2d_flush_before<CHIP>(cmd);

   if (dst->ubwc_needs_init && dst->ubwc_enabled) {
      bool full_overwrite =
         (region_count == 1) && (dst->vk.mip_levels == 1) &&
         (regions[0].subres.mipLevel == 0) &&
         (regions[0].offset.x == 0) &&
         (regions[0].offset.y == 0) &&
         (regions[0].extent.width == dst->vk.extent.width) &&
         (regions[0].extent.height == dst->vk.extent.height) &&
         (dst->vk.image_type != VK_IMAGE_TYPE_3D
             ? (regions[0].subres.baseArrayLayer == 0 &&
                vk_image_subresource_layer_count(&dst->vk, &regions[0].subres) == dst->vk.array_layers)
             : (regions[0].offset.z == 0 &&
                regions[0].extent.depth == dst->vk.extent.depth));
      if (!full_overwrite) {
         advk_init_ubwc_flag_buffer(cmd, dst, 0, dst->vk.array_layers);
         advk_cs_emit_event<CHIP>(&cmd->cs, advk_global_iova(cmd->device, seqno_dummy), FD_CACHE_INVALIDATE);
         advk_cs_emit_wfi(&cmd->cs);
      }
      dst->ubwc_needs_init = false;
   }

   bool is_d32s8 = (dst->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT);
   for (uint32_t r_idx = 0; r_idx < region_count; r_idx++) {
      const struct advk_mem_img_region *r = &regions[r_idx];
      uint64_t dst_plane_base = 0;
      enum pipe_format pfmt = PIPE_FORMAT_NONE;
      uint32_t plane = advk_a2d_plane_for_aspect(dst, r->subres.aspectMask,
                                                 &dst_plane_base, &pfmt);
      const struct fdl_layout *pl = &dst->layout[plane];
      uint32_t bw = util_format_get_blockwidth(pfmt);
      uint32_t bh = util_format_get_blockheight(pfmt);
      uint32_t cpp = util_format_get_blocksize(pfmt);
      bool is_z24s8 = (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || pfmt == PIPE_FORMAT_Z24X8_UNORM);
      bool z24_stencil_only =
         is_z24s8 && (r->subres.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT);
      bool d32s8_stencil = is_d32s8 && (plane == 1);
      uint32_t eff_cpp = z24_stencil_only ? 1u : cpp;

      struct advk_a2d_fmt r_buf_fmt = advk_a2d_raw_copy_fmt(eff_cpp);
      struct advk_a2d_fmt r_img_fmt = r_buf_fmt;
      enum a6xx_a2d_pixel_op pop = PIXEL_OP_DISABLED;
      enum adreno_rb_blend_factor c_dst = FACTOR_ZERO, a_src = FACTOR_ZERO;
      if (is_z24s8) {
         r_buf_fmt = {
            .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
            .hw_fmt = FMT6_8_8_8_8_UNORM,
            .swap = WZYX,
            .ifmt = R2D_UNORM8,
            .out_type = OUTPUT_IFMT_2D_FLOAT,
         };
         r_img_fmt = r_buf_fmt;
         if (z24_stencil_only) {
            r_buf_fmt = {
               .pfmt = PIPE_FORMAT_A8_UNORM,
               .hw_fmt = FMT6_A8_UNORM,
               .swap = WZYX,
               .ifmt = R2D_UNORM8,
               .out_type = OUTPUT_IFMT_2D_FLOAT,
            };
            pop = PIXEL_OP_BLENDING;
            c_dst = FACTOR_ONE;
            a_src = FACTOR_ONE;
         }
      }

      bool swap_wh = false;
      enum a6xx_rotation rot = advk_qcom_transform_to_rot(r->pNext, &swap_wh);

      uint32_t mip = r->subres.mipLevel;
      uint32_t w = DIV_ROUND_UP(r->extent.width, bw);
      uint32_t h = DIV_ROUND_UP(r->extent.height, bh);
      uint32_t dx = r->offset.x / bw;
      uint32_t dy = r->offset.y / bh;
      if (w == 0 || h == 0)
         continue;

      uint32_t src_w_blk = swap_wh ? h : w;
      uint32_t src_h_blk = swap_wh ? w : h;
      uint32_t buf_row_texels = r->row_length
                                   ? r->row_length
                                   : (swap_wh ? r->extent.height : r->extent.width);
      uint32_t buf_img_rows = r->image_height
                                 ? r->image_height
                                 : (swap_wh ? r->extent.width : r->extent.height);
      uint32_t buf_row_bytes = DIV_ROUND_UP(buf_row_texels, bw) * eff_cpp;
      uint32_t copy_row_bytes = src_w_blk * eff_cpp;
      uint64_t buf_slice_bytes = (uint64_t)buf_row_bytes * DIV_ROUND_UP(buf_img_rows, bh);

      bool is_3d = (dst->vk.image_type == VK_IMAGE_TYPE_3D);
      uint32_t base_slice = is_3d ? (uint32_t)r->offset.z : r->subres.baseArrayLayer;
      uint32_t slice_count = is_3d ? r->extent.depth
                                   : vk_image_subresource_layer_count(&dst->vk, &r->subres);

      enum a6xx_tile_mode dst_tile = (enum a6xx_tile_mode)fdl_tile_mode(pl, mip);
      uint32_t dst_pitch = fdl_pitch(pl, mip);
      bool dst_is_ubwc = (plane == 0) && fdl_ubwc_enabled(pl, mip);
      if (is_z24s8 && dst_is_ubwc)
         r_img_fmt.hw_fmt = FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8;
      uint32_t x_scale = (!is_z24s8 && !is_d32s8 &&
                          (eff_cpp == 3 || eff_cpp == 6 || eff_cpp == 12)) ? 3u : 1u;
      if (x_scale == 3) {
         r_buf_fmt = advk_a2d_raw_copy_fmt(eff_cpp / 3u);
         r_img_fmt = r_buf_fmt;
         w *= 3u;
         src_w_blk *= 3u;
         dx *= 3u;
      } else if (is_d32s8 && !d32s8_stencil && dst_is_ubwc) {
         advk_a2d_pick_copy_fmt(PIPE_FORMAT_Z32_FLOAT, TILE6_LINEAR, false, false,
                                (enum a6xx_tile_mode)pl->tile_mode, pl->is_mutable, true,
                                &r_buf_fmt, &r_img_fmt);
      } else if (!is_z24s8 && !is_d32s8) {
         advk_a2d_pick_copy_fmt(pfmt, TILE6_LINEAR, false, false,
                                (enum a6xx_tile_mode)pl->tile_mode, pl->is_mutable, dst_is_ubwc,
                                &r_buf_fmt, &r_img_fmt);
      }

      uint64_t ubwc_plane_off = (plane == 0) ? 0 : dst->plane_offset[plane];
      for (uint32_t s = 0; s < slice_count; s++) {
         uint64_t src_va = r->addr + s * buf_slice_bytes;
         uint64_t dst_va = dst_plane_base + fdl_surface_offset(pl, mip, base_slice + s);
         struct advk_a2d_ubwc dst_ubwc =
            dst_is_ubwc ? advk_a2d_ubwc_for(dst, pl, ubwc_plane_off, mip, base_slice + s)
                        : (struct advk_a2d_ubwc){};

         if ((src_va & 63) == 0 && (buf_row_bytes & 63) == 0) {
            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src_va, buf_row_bytes, src_w_blk, src_h_blk, TILE6_LINEAR, &r_buf_fmt,
               0, 0, (int32_t)(src_w_blk - 1), (int32_t)(src_h_blk - 1),
               dst_va, dst_pitch, dst_tile, &r_img_fmt,
               dx, dy, dx + w - 1, dy + h - 1,
               false, true, pop, FACTOR_ZERO, c_dst, a_src, FACTOR_ZERO,
               rot, {}, dst_ubwc);
         } else {
            uint32_t aligned_pitch = align(copy_row_bytes, 64u);
            uint32_t total_bytes = aligned_pitch * src_h_blk;
            struct advk_cs_alloc stage = {};
            if (advk_cs_alloc_data(&cmd->sub_cs, DIV_ROUND_UP(total_bytes, 4u), 16u, &stage) != VK_SUCCESS)
               return;

            for (uint32_t y = 0; y < src_h_blk; y++) {
               advk_a2d_copy_linear_bytes<CHIP>(
                  cmd,
                  src_va + (uint64_t)y * buf_row_bytes,
                  stage.iova + (uint64_t)y * aligned_pitch,
                  copy_row_bytes, false, false, false);
            }
            advk_a2d_flush_after<CHIP>(cmd);
            advk_cs_emit_pkt7(&cmd->cs, CP_WAIT_MEM_WRITES, 0);
            advk_cs_emit_wfm(&cmd->cs);

            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               stage.iova, aligned_pitch, src_w_blk, src_h_blk, TILE6_LINEAR, &r_buf_fmt,
               0, 0, (int32_t)(src_w_blk - 1), (int32_t)(src_h_blk - 1),
               dst_va, dst_pitch, dst_tile, &r_img_fmt,
               dx, dy, dx + w - 1, dy + h - 1,
               false, true, pop, FACTOR_ZERO, c_dst, a_src, FACTOR_ZERO,
               rot, {}, dst_ubwc);
         }
      }
   }

   advk_a2d_mark_written(cmd);
}

template <chip CHIP>
static void
advk_copy_image_to_mem_regions_hw(struct advk_cmd_buffer *cmd,
                                  struct advk_image *src,
                                  uint32_t region_count,
                                  const struct advk_mem_img_region *regions)
{
   advk_a2d_flush_before<CHIP>(cmd);

   bool is_d32s8 = (src->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT);
   for (uint32_t r_idx = 0; r_idx < region_count; r_idx++) {
      const struct advk_mem_img_region *r = &regions[r_idx];
      uint64_t src_plane_base = 0;
      enum pipe_format pfmt = PIPE_FORMAT_NONE;
      uint32_t plane = advk_a2d_plane_for_aspect(src, r->subres.aspectMask,
                                                 &src_plane_base, &pfmt);
      const struct fdl_layout *pl = &src->layout[plane];
      uint32_t bw = util_format_get_blockwidth(pfmt);
      uint32_t bh = util_format_get_blockheight(pfmt);
      uint32_t cpp = util_format_get_blocksize(pfmt);
      bool is_z24s8 = (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || pfmt == PIPE_FORMAT_Z24X8_UNORM);
      bool z24_stencil_only =
         is_z24s8 && (r->subres.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT);
      bool d32s8_stencil = is_d32s8 && (plane == 1);
      uint32_t eff_cpp = z24_stencil_only ? 1u : cpp;

      struct advk_a2d_fmt r_buf_fmt = advk_a2d_raw_copy_fmt(eff_cpp);
      struct advk_a2d_fmt r_img_fmt = r_buf_fmt;
      if (is_z24s8) {
         r_buf_fmt = {
            .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
            .hw_fmt = FMT6_8_8_8_8_UNORM,
            .swap = WZYX,
            .ifmt = R2D_UNORM8,
            .out_type = OUTPUT_IFMT_2D_FLOAT,
         };
         r_img_fmt = r_buf_fmt;
         if (z24_stencil_only) {
            r_buf_fmt = {
               .pfmt = PIPE_FORMAT_A8_UNORM,
               .hw_fmt = FMT6_A8_UNORM,
               .swap = WZYX,
               .ifmt = R2D_UNORM8,
               .out_type = OUTPUT_IFMT_2D_FLOAT,
            };
         }
      }

      bool swap_wh = false;
      enum a6xx_rotation rot = advk_qcom_transform_to_rot(r->pNext, &swap_wh);

      uint32_t mip = r->subres.mipLevel;
      uint32_t w = DIV_ROUND_UP(r->extent.width, bw);
      uint32_t h = DIV_ROUND_UP(r->extent.height, bh);
      uint32_t sx = r->offset.x / bw;
      uint32_t sy = r->offset.y / bh;
      if (w == 0 || h == 0)
         continue;

      uint32_t dst_w_blk = swap_wh ? h : w;
      uint32_t dst_h_blk = swap_wh ? w : h;
      uint32_t buf_row_texels = r->row_length
                                   ? r->row_length
                                   : (swap_wh ? r->extent.height : r->extent.width);
      uint32_t buf_img_rows = r->image_height
                                 ? r->image_height
                                 : (swap_wh ? r->extent.width : r->extent.height);
      uint32_t buf_row_bytes = DIV_ROUND_UP(buf_row_texels, bw) * eff_cpp;
      uint32_t copy_row_bytes = dst_w_blk * eff_cpp;
      uint64_t buf_slice_bytes = (uint64_t)buf_row_bytes * DIV_ROUND_UP(buf_img_rows, bh);

      bool is_3d = (src->vk.image_type == VK_IMAGE_TYPE_3D);
      uint32_t base_slice = is_3d ? (uint32_t)r->offset.z : r->subres.baseArrayLayer;
      uint32_t slice_count = is_3d ? r->extent.depth
                                   : vk_image_subresource_layer_count(&src->vk, &r->subres);

      enum a6xx_tile_mode src_tile = (enum a6xx_tile_mode)fdl_tile_mode(pl, mip);
      uint32_t src_pitch = fdl_pitch(pl, mip);
      bool src_is_ubwc = (plane == 0) && fdl_ubwc_enabled(pl, mip);
      if (is_z24s8 && src_is_ubwc)
         r_img_fmt.hw_fmt = FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8;
      uint32_t src_w = DIV_ROUND_UP(u_minify(pl->width0, mip), bw);
      uint32_t src_h = DIV_ROUND_UP(u_minify(pl->height0, mip), bh);
      uint32_t x_scale = (!is_z24s8 && !is_d32s8 &&
                          (eff_cpp == 3 || eff_cpp == 6 || eff_cpp == 12)) ? 3u : 1u;
      if (x_scale == 3) {
         r_img_fmt = advk_a2d_raw_copy_fmt(eff_cpp / 3u);
         r_buf_fmt = r_img_fmt;
         w *= 3u;
         dst_w_blk *= 3u;
         sx *= 3u;
         src_w *= 3u;
      } else if (is_d32s8 && !d32s8_stencil && src_is_ubwc) {
         advk_a2d_pick_copy_fmt(PIPE_FORMAT_Z32_FLOAT,
                                (enum a6xx_tile_mode)pl->tile_mode, pl->is_mutable, true,
                                TILE6_LINEAR, false, false,
                                &r_img_fmt, &r_buf_fmt);
      } else if (!is_z24s8 && !is_d32s8) {
         advk_a2d_pick_copy_fmt(pfmt,
                                (enum a6xx_tile_mode)pl->tile_mode, pl->is_mutable, src_is_ubwc,
                                TILE6_LINEAR, false, false,
                                &r_img_fmt, &r_buf_fmt);
      }

      uint64_t ubwc_plane_off = (plane == 0) ? 0 : src->plane_offset[plane];
      for (uint32_t s = 0; s < slice_count; s++) {
         uint64_t src_va = src_plane_base + fdl_surface_offset(pl, mip, base_slice + s);
         uint64_t dst_va = r->addr + s * buf_slice_bytes;
         struct advk_a2d_ubwc src_ubwc =
            src_is_ubwc ? advk_a2d_ubwc_for(src, pl, ubwc_plane_off, mip, base_slice + s)
                        : (struct advk_a2d_ubwc){};

         if ((dst_va & 63) == 0 && (buf_row_bytes & 63) == 0) {
            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src_va, src_pitch, src_w, src_h, src_tile, &r_img_fmt,
               (int32_t)sx, (int32_t)sy, (int32_t)(sx + w - 1), (int32_t)(sy + h - 1),
               dst_va, buf_row_bytes, TILE6_LINEAR, &r_buf_fmt,
               0, 0, dst_w_blk - 1, dst_h_blk - 1,
               false, true,
               PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
               rot, src_ubwc, {});
         } else {
            uint32_t aligned_pitch = align(copy_row_bytes, 64u);
            uint32_t total_bytes = aligned_pitch * dst_h_blk;
            struct advk_cs_alloc stage = {};
            if (advk_cs_alloc_data(&cmd->sub_cs, DIV_ROUND_UP(total_bytes, 4u), 16u, &stage) != VK_SUCCESS)
               return;

            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src_va, src_pitch, src_w, src_h, src_tile, &r_img_fmt,
               (int32_t)sx, (int32_t)sy, (int32_t)(sx + w - 1), (int32_t)(sy + h - 1),
               stage.iova, aligned_pitch, TILE6_LINEAR, &r_buf_fmt,
               0, 0, dst_w_blk - 1, dst_h_blk - 1,
               false, true,
               PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
               rot, src_ubwc, {});
            advk_a2d_flush_after<CHIP>(cmd);
            advk_cs_emit_pkt7(&cmd->cs, CP_WAIT_MEM_WRITES, 0);
            advk_cs_emit_wfm(&cmd->cs);

            uint64_t row_align = dst_va | buf_row_bytes | copy_row_bytes;
            uint32_t row_bs = !(row_align & 15u) ? 16u : (!(row_align & 3u) ? 4u : 1u);
            for (uint32_t y = 0; y < dst_h_blk; y++) {
               advk_a2d_copy_linear_bytes<CHIP>(
                  cmd,
                  stage.iova + (uint64_t)y * aligned_pitch,
                  dst_va + (uint64_t)y * buf_row_bytes,
                  copy_row_bytes, false, false, false, row_bs);
            }
         }
      }
   }

   advk_a2d_mark_written(cmd);
}

template <chip CHIP>
static void
advk_copy_image_hw(struct advk_cmd_buffer *cmd, const VkCopyImageInfo2 *info)
{
   VK_FROM_HANDLE(advk_image, src, info->srcImage);
   VK_FROM_HANDLE(advk_image, dst, info->dstImage);
   enum pipe_format spfmt = vk_format_to_pipe_format(src->vk.format);
   enum pipe_format dpfmt = vk_format_to_pipe_format(dst->vk.format);
   bool src_d32s8 = (src->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT);
   bool dst_d32s8 = (dst->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT);
   uint32_t sbw = util_format_get_blockwidth(spfmt);
   uint32_t sbh = util_format_get_blockheight(spfmt);
   uint32_t dbw = util_format_get_blockwidth(dpfmt);
   uint32_t dbh = util_format_get_blockheight(dpfmt);

   advk_a2d_flush_before<CHIP>(cmd);

   if (dst->ubwc_needs_init && dst->ubwc_enabled) {
      bool full_overwrite =
         (info->regionCount == 1) && (dst->vk.mip_levels == 1) &&
         (info->pRegions[0].dstSubresource.mipLevel == 0) &&
         (info->pRegions[0].dstOffset.x == 0) &&
         (info->pRegions[0].dstOffset.y == 0) &&
         (info->pRegions[0].extent.width == dst->vk.extent.width) &&
         (info->pRegions[0].extent.height == dst->vk.extent.height) &&
         (dst->vk.image_type != VK_IMAGE_TYPE_3D
             ? (info->pRegions[0].dstSubresource.baseArrayLayer == 0 &&
                vk_image_subresource_layer_count(&dst->vk, &info->pRegions[0].dstSubresource) == dst->vk.array_layers)
             : (info->pRegions[0].dstOffset.z == 0 &&
                info->pRegions[0].extent.depth == dst->vk.extent.depth));
      if (!full_overwrite) {
         advk_init_ubwc_flag_buffer(cmd, dst, 0, dst->vk.array_layers);
         advk_cs_emit_event<CHIP>(&cmd->cs, advk_global_iova(cmd->device, seqno_dummy), FD_CACHE_INVALIDATE);
         advk_cs_emit_wfi(&cmd->cs);
      }
      dst->ubwc_needs_init = false;
   }

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];
      uint64_t s_plane_base = 0, d_plane_base = 0;
      enum pipe_format s_pfmt_r = PIPE_FORMAT_NONE, d_pfmt_r = PIPE_FORMAT_NONE;
      uint32_t s_plane = advk_a2d_plane_for_aspect(src, r->srcSubresource.aspectMask,
                                                   &s_plane_base, &s_pfmt_r);
      uint32_t d_plane = advk_a2d_plane_for_aspect(dst, r->dstSubresource.aspectMask,
                                                   &d_plane_base, &d_pfmt_r);
      bool s_stencil = src_d32s8 && (s_plane == 1);
      bool d_stencil = dst_d32s8 && (d_plane == 1);
      const struct fdl_layout *sl = &src->layout[s_plane];
      const struct fdl_layout *dl = &dst->layout[d_plane];
      uint64_t s_plane_off = (s_plane == 0) ? 0 : src->plane_offset[s_plane];
      uint64_t d_plane_off = (d_plane == 0) ? 0 : dst->plane_offset[d_plane];
      spfmt = s_pfmt_r;
      dpfmt = d_pfmt_r;
      sbw = util_format_get_blockwidth(spfmt);
      sbh = util_format_get_blockheight(spfmt);
      dbw = util_format_get_blockwidth(dpfmt);
      dbh = util_format_get_blockheight(dpfmt);

      uint32_t smip = r->srcSubresource.mipLevel;
      uint32_t dmip = r->dstSubresource.mipLevel;
      uint32_t w = DIV_ROUND_UP(r->extent.width, sbw);
      uint32_t h = DIV_ROUND_UP(r->extent.height, sbh);
      if (w == 0 || h == 0)
         continue;

      bool s3d = (src->vk.image_type == VK_IMAGE_TYPE_3D);
      bool d3d = (dst->vk.image_type == VK_IMAGE_TYPE_3D);
      uint32_t sbase = s3d ? (uint32_t)r->srcOffset.z : r->srcSubresource.baseArrayLayer;
      uint32_t dbase = d3d ? (uint32_t)r->dstOffset.z : r->dstSubresource.baseArrayLayer;
      uint32_t slices = (s3d || d3d) ? r->extent.depth
                                     : vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);

      enum a6xx_tile_mode stile = (enum a6xx_tile_mode)fdl_tile_mode(sl, smip);
      enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(dl, dmip);
      uint32_t spitch = fdl_pitch(sl, smip);
      uint32_t dpitch = fdl_pitch(dl, dmip);
      uint32_t sw = DIV_ROUND_UP(u_minify(sl->width0, smip), sbw);
      uint32_t sh = DIV_ROUND_UP(u_minify(sl->height0, smip), sbh);

      uint32_t sx = r->srcOffset.x / sbw;
      uint32_t sy = r->srcOffset.y / sbh;
      uint32_t dx = r->dstOffset.x / dbw;
      uint32_t dy = r->dstOffset.y / dbh;

      if (src->vk.samples > VK_SAMPLE_COUNT_1_BIT && src->vk.samples == dst->vk.samples) {
         uint32_t nr = (uint32_t)src->vk.samples;
         w *= nr;
         sx *= nr;
         dx *= nr;
         sw *= nr;
      }

      uint32_t cpp = (s_stencil || d_stencil) ? 1u
                     : ((src_d32s8 || dst_d32s8) ? 4u : util_format_get_blocksize(spfmt));
      bool is_3comp = (!src_d32s8 && !dst_d32s8 &&
                       (cpp == 3 || cpp == 6 || cpp == 12));
      struct advk_a2d_fmt sfmt = advk_a2d_raw_copy_fmt(is_3comp ? (cpp / 3u) : cpp);
      struct advk_a2d_fmt dfmt = sfmt;
      if (is_3comp) {
         w *= 3u;
         sx *= 3u;
         dx *= 3u;
         sw *= 3u;
      }

      bool s_ubwc_en = fdl_ubwc_enabled(sl, smip);
      bool d_ubwc_en = fdl_ubwc_enabled(dl, dmip);
      if (src_d32s8 && !s_stencil && (s_ubwc_en || d_ubwc_en)) {
         advk_a2d_pick_copy_fmt(PIPE_FORMAT_Z32_FLOAT,
                                (enum a6xx_tile_mode)sl->tile_mode, sl->is_mutable, s_ubwc_en,
                                (enum a6xx_tile_mode)dl->tile_mode, dl->is_mutable, d_ubwc_en,
                                &sfmt, &dfmt);
      } else if (!is_3comp && !src_d32s8 && !dst_d32s8 && !util_format_is_compressed(spfmt) &&
                 !util_format_is_compressed(dpfmt)) {
         enum a6xx_tile_mode s_base = (enum a6xx_tile_mode)sl->tile_mode;
         enum a6xx_tile_mode d_base = (enum a6xx_tile_mode)dl->tile_mode;
         if (s_ubwc_en || d_ubwc_en) {
            struct advk_a2d_fmt dummy;
            if (s_ubwc_en) {
               advk_a2d_pick_copy_fmt(spfmt, s_base, sl->is_mutable, true,
                                      d_base, dl->is_mutable, d_ubwc_en, &sfmt, &dummy);
            } else {
               advk_a2d_pick_copy_fmt(dpfmt, s_base, sl->is_mutable, false,
                                      d_base, dl->is_mutable, true, &sfmt, &dummy);
            }
            if (d_ubwc_en) {
               advk_a2d_pick_copy_fmt(dpfmt, s_base, sl->is_mutable, s_ubwc_en,
                                      d_base, dl->is_mutable, true, &dummy, &dfmt);
            } else {
               advk_a2d_pick_copy_fmt(spfmt, s_base, sl->is_mutable, true,
                                      d_base, dl->is_mutable, false, &dummy, &dfmt);
            }
         } else {
            enum a3xx_color_swap s_lin = fd6_color_swap(spfmt, TILE6_LINEAR, false);
            enum a3xx_color_swap s_mem = fd6_color_swap(spfmt, s_base, sl->is_mutable);
            enum a3xx_color_swap d_lin = fd6_color_swap(dpfmt, TILE6_LINEAR, false);
            enum a3xx_color_swap d_mem = fd6_color_swap(dpfmt, d_base, dl->is_mutable);
            bool s_swapped = (s_lin != s_mem);
            bool d_swapped = (d_lin != d_mem);
            bool s_r8g8 = (cpp == 2 && util_format_get_nr_components(spfmt) == 2 &&
                           util_format_get_component_bits(spfmt, UTIL_FORMAT_COLORSPACE_RGB, 0) == 8);
            bool d_r8g8 = (cpp == 2 && util_format_get_nr_components(dpfmt) == 2 &&
                           util_format_get_component_bits(dpfmt, UTIL_FORMAT_COLORSPACE_RGB, 0) == 8);
            if (s_r8g8 && d_r8g8) {
               advk_a2d_pick_swap_copy_fmt(spfmt, s_base, sl->is_mutable,
                                           d_base, dl->is_mutable, &sfmt, &dfmt);
            } else if (s_swapped && !d_swapped) {
               advk_a2d_pick_swap_copy_fmt(spfmt, s_base, sl->is_mutable,
                                           TILE6_LINEAR, false, &sfmt, &dfmt);
            } else if (!s_swapped && d_swapped) {
               advk_a2d_pick_swap_copy_fmt(dpfmt, TILE6_LINEAR, false,
                                           d_base, dl->is_mutable, &sfmt, &dfmt);
            } else if (s_swapped && d_swapped && (s_lin != d_lin || s_mem != d_mem)) {
               advk_a2d_pick_swap_copy_fmt(dpfmt, s_base, sl->is_mutable,
                                           d_base, dl->is_mutable, &sfmt, &dfmt);
            }
         }
      }

      bool s_z24s8 = (spfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || spfmt == PIPE_FORMAT_Z24X8_UNORM);
      bool d_z24s8 = (dpfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || dpfmt == PIPE_FORMAT_Z24X8_UNORM);
      if (s_z24s8 || d_z24s8) {
         struct advk_a2d_fmt z_unorm = {
            .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
            .hw_fmt = FMT6_8_8_8_8_UNORM,
            .swap = WZYX,
            .ifmt = R2D_UNORM8,
            .out_type = OUTPUT_IFMT_2D_FLOAT,
         };
         sfmt = z_unorm;
         dfmt = z_unorm;
         if (s_z24s8 && fdl_ubwc_enabled(sl, smip))
            sfmt.hw_fmt = FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8;
         if (d_z24s8 && fdl_ubwc_enabled(dl, dmip))
            dfmt.hw_fmt = FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8;
      }

      /* Cross-format raw CopyImage with UBWC (e.g. RGBA8_UNORM <-> R32_UINT):
       * A2D converts per-channel when src/dst channel layouts differ, so stage
       * bit-exactly through a linear scratch slice in sub_cs. */
      bool need_raw_stage = (s_ubwc_en || d_ubwc_en) &&
                            !s_z24s8 && !d_z24s8 &&
                            (sfmt.hw_fmt != dfmt.hw_fmt ||
                             sfmt.ifmt != dfmt.ifmt ||
                             sfmt.out_type != dfmt.out_type);
      if (need_raw_stage) {
         uint32_t stage_pitch = align(w * cpp, 64u);
         uint32_t stage_bytes = stage_pitch * h;
         struct advk_cs_alloc stage = {};
         if (advk_cs_alloc_data(&cmd->sub_cs, DIV_ROUND_UP(stage_bytes, 4u), 16u, &stage) == VK_SUCCESS) {
            struct advk_a2d_fmt s_lin_fmt = sfmt;
            s_lin_fmt.swap = fd6_color_swap(spfmt, TILE6_LINEAR, false);
            struct advk_a2d_fmt d_lin_fmt = dfmt;
            d_lin_fmt.swap = fd6_color_swap(dpfmt, TILE6_LINEAR, false);
            for (uint32_t s = 0; s < slices; s++) {
               struct advk_a2d_ubwc src_ubwc = advk_a2d_ubwc_for(src, sl, s_plane_off, smip, sbase + s);
               struct advk_a2d_ubwc dst_ubwc = advk_a2d_ubwc_for(dst, dl, d_plane_off, dmip, dbase + s);
               advk_a2d_emit_copy_2d<CHIP>(
                  cmd,
                  src->iova + s_plane_off + fdl_surface_offset(sl, smip, sbase + s),
                  spitch, sw, sh, stile, &sfmt,
                  (int32_t)sx, (int32_t)sy, (int32_t)(sx + w - 1), (int32_t)(sy + h - 1),
                  stage.iova, stage_pitch, TILE6_LINEAR, &s_lin_fmt,
                  0, 0, w - 1, h - 1,
                  false, true,
                  PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
                  ROTATE_0, src_ubwc, {});
               advk_a2d_flush_after<CHIP>(cmd);
               advk_a2d_emit_copy_2d<CHIP>(
                  cmd,
                  stage.iova, stage_pitch, w, h, TILE6_LINEAR, &d_lin_fmt,
                  0, 0, (int32_t)(w - 1), (int32_t)(h - 1),
                  dst->iova + d_plane_off + fdl_surface_offset(dl, dmip, dbase + s),
                  dpitch, dtile, &dfmt,
                  dx, dy, dx + w - 1, dy + h - 1,
                  false, true,
                  PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
                  ROTATE_0, {}, dst_ubwc);
               if (s + 1 < slices)
                  advk_a2d_flush_after<CHIP>(cmd);
            }
            continue;
         }
      }

      for (uint32_t s = 0; s < slices; s++) {
         struct advk_a2d_ubwc src_ubwc =
            (s_plane == 0) ? advk_a2d_ubwc_for(src, sl, s_plane_off, smip, sbase + s)
                           : (struct advk_a2d_ubwc){};
         struct advk_a2d_ubwc dst_ubwc =
            (d_plane == 0) ? advk_a2d_ubwc_for(dst, dl, d_plane_off, dmip, dbase + s)
                           : (struct advk_a2d_ubwc){};
         advk_a2d_emit_copy_2d<CHIP>(
            cmd,
            s_plane_base + fdl_surface_offset(sl, smip, sbase + s),
            spitch, sw, sh, stile, &sfmt,
            (int32_t)sx, (int32_t)sy, (int32_t)(sx + w - 1), (int32_t)(sy + h - 1),
            d_plane_base + fdl_surface_offset(dl, dmip, dbase + s),
            dpitch, dtile, &dfmt,
            dx, dy, dx + w - 1, dy + h - 1,
            false, true,
            PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
            ROTATE_0, src_ubwc, dst_ubwc);
      }
   }

   advk_a2d_mark_written(cmd);
}

template <chip CHIP>
static void
advk_blit_image_hw(struct advk_cmd_buffer *cmd, const VkBlitImageInfo2 *info)
{
   VK_FROM_HANDLE(advk_image, src, info->srcImage);
   VK_FROM_HANDLE(advk_image, dst, info->dstImage);
   const struct fdl_layout *sl = &src->layout[0];
   const struct fdl_layout *dl = &dst->layout[0];
   enum pipe_format spfmt = vk_format_to_pipe_format(src->vk.format);
   enum pipe_format dpfmt = vk_format_to_pipe_format(dst->vk.format);
   bool linear = (info->filter == VK_FILTER_LINEAR);

   advk_a2d_flush_before<CHIP>(cmd);

   if (dst->ubwc_needs_init && dst->ubwc_enabled) {
      advk_init_ubwc_flag_buffer(cmd, dst, 0, dst->vk.array_layers);
      advk_cs_emit_event<CHIP>(&cmd->cs, advk_global_iova(cmd->device, seqno_dummy), FD_CACHE_INVALIDATE);
      advk_cs_emit_wfi(&cmd->cs);
      dst->ubwc_needs_init = false;
   }

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageBlit2 *r = &info->pRegions[i];
      uint32_t smip = r->srcSubresource.mipLevel;
      uint32_t dmip = r->dstSubresource.mipLevel;
      uint32_t sw = u_minify(src->vk.extent.width, smip);
      uint32_t sh = u_minify(src->vk.extent.height, smip);
      bool is_3d = (src->vk.image_type == VK_IMAGE_TYPE_3D ||
                    dst->vk.image_type == VK_IMAGE_TYPE_3D);

      bool flip_x = (r->srcOffsets[0].x > r->srcOffsets[1].x) !=
                    (r->dstOffsets[0].x > r->dstOffsets[1].x);
      bool flip_y = (r->srcOffsets[0].y > r->srcOffsets[1].y) !=
                    (r->dstOffsets[0].y > r->dstOffsets[1].y);
      bool qcom_swap = false;
      enum a6xx_rotation qcom_rot = advk_qcom_transform_to_rot(r->pNext, &qcom_swap);
      enum a6xx_rotation rot =
         (qcom_rot != ROTATE_0)
            ? qcom_rot
            : (flip_x ? (flip_y ? ROTATE_180 : ROTATE_HFLIP)
                      : (flip_y ? ROTATE_VFLIP : ROTATE_0));

      int32_t s_x0 = MIN2(r->srcOffsets[0].x, r->srcOffsets[1].x);
      int32_t s_x1 = MAX2(r->srcOffsets[0].x, r->srcOffsets[1].x);
      int32_t s_y0 = MIN2(r->srcOffsets[0].y, r->srcOffsets[1].y);
      int32_t s_y1 = MAX2(r->srcOffsets[0].y, r->srcOffsets[1].y);
      uint32_t dx0 = (uint32_t)MIN2(r->dstOffsets[0].x, r->dstOffsets[1].x);
      uint32_t dx1_excl = (uint32_t)MAX2(r->dstOffsets[0].x, r->dstOffsets[1].x);
      uint32_t dy0 = (uint32_t)MIN2(r->dstOffsets[0].y, r->dstOffsets[1].y);
      uint32_t dy1_excl = (uint32_t)MAX2(r->dstOffsets[0].y, r->dstOffsets[1].y);
      if (dx1_excl <= dx0 || dy1_excl <= dy0 || s_x1 <= s_x0 || s_y1 <= s_y0)
         continue;

      if (util_format_is_depth_or_stencil(spfmt) || util_format_is_depth_or_stencil(dpfmt)) {
         VkImageAspectFlags aspects = r->srcSubresource.aspectMask & r->dstSubresource.aspectMask;
         bool blit_d = (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
         bool blit_s = (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
         uint32_t layers = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);

         if (src->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
             dst->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            if (blit_d) {
               const struct fdl_layout *dsl = &src->layout[0];
               const struct fdl_layout *ddl = &dst->layout[0];
               struct advk_a2d_fmt zfmt = {
                  .pfmt = PIPE_FORMAT_R32_FLOAT, .hw_fmt = FMT6_32_FLOAT, .swap = WZYX,
                  .ifmt = R2D_FLOAT32, .out_type = OUTPUT_IFMT_2D_FLOAT,
               };
               for (uint32_t lyr = 0; lyr < layers; lyr++) {
                  uint32_t s_slice = r->srcSubresource.baseArrayLayer + lyr;
                  uint32_t d_slice = r->dstSubresource.baseArrayLayer + lyr;
                  advk_a2d_emit_copy_2d<CHIP>(
                     cmd,
                     src->iova + fdl_surface_offset(dsl, smip, s_slice),
                     fdl_pitch(dsl, smip), sw, sh, (enum a6xx_tile_mode)fdl_tile_mode(dsl, smip), &zfmt,
                     s_x0, s_y0, s_x1 - 1, s_y1 - 1,
                     dst->iova + fdl_surface_offset(ddl, dmip, d_slice),
                     fdl_pitch(ddl, dmip), (enum a6xx_tile_mode)fdl_tile_mode(ddl, dmip), &zfmt,
                     dx0, dy0, dx1_excl - 1, dy1_excl - 1,
                     false, false,
                     PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
                     rot, advk_a2d_ubwc_for(src, dsl, 0, smip, s_slice),
                     advk_a2d_ubwc_for(dst, ddl, 0, dmip, d_slice));
               }
            }
            if (blit_s) {
               const struct fdl_layout *ssl =
                  (src->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) ? &src->layout[1] : &src->layout[0];
               const struct fdl_layout *sdl =
                  (dst->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) ? &dst->layout[1] : &dst->layout[0];
               uint64_t s_off = (src->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) ? src->plane_offset[1] : 0;
               uint64_t d_off = (dst->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) ? dst->plane_offset[1] : 0;
               struct advk_a2d_fmt stfmt = advk_a2d_raw_copy_fmt(1);
               for (uint32_t lyr = 0; lyr < layers; lyr++) {
                  uint32_t s_slice = r->srcSubresource.baseArrayLayer + lyr;
                  uint32_t d_slice = r->dstSubresource.baseArrayLayer + lyr;
                  advk_a2d_emit_copy_2d<CHIP>(
                     cmd,
                     src->iova + s_off + fdl_surface_offset(ssl, smip, s_slice),
                     fdl_pitch(ssl, smip), sw, sh, (enum a6xx_tile_mode)fdl_tile_mode(ssl, smip), &stfmt,
                     s_x0, s_y0, s_x1 - 1, s_y1 - 1,
                     dst->iova + d_off + fdl_surface_offset(sdl, dmip, d_slice),
                     fdl_pitch(sdl, dmip), (enum a6xx_tile_mode)fdl_tile_mode(sdl, dmip), &stfmt,
                     dx0, dy0, dx1_excl - 1, dy1_excl - 1,
                     false, false,
                     PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
                     rot, {}, {});
               }
            }
            continue;
         }

         enum a6xx_tile_mode stile = (enum a6xx_tile_mode)fdl_tile_mode(sl, smip);
         enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(dl, dmip);
         struct advk_a2d_fmt sfmt = {};
         struct advk_a2d_fmt dfmt = {};
         enum a6xx_a2d_pixel_op pop = PIXEL_OP_DISABLED;
         enum adreno_rb_blend_factor c_src = FACTOR_ZERO, c_dst = FACTOR_ZERO;
         enum adreno_rb_blend_factor a_src = FACTOR_ZERO, a_dst = FACTOR_ZERO;

         if (spfmt == PIPE_FORMAT_Z16_UNORM) {
            sfmt = advk_a2d_color_fmt(PIPE_FORMAT_R16_UNORM, (enum a6xx_tile_mode)sl->tile_mode, true, false);
            dfmt = advk_a2d_color_fmt(PIPE_FORMAT_R16_UNORM, (enum a6xx_tile_mode)dl->tile_mode, false, false);
         } else if (spfmt == PIPE_FORMAT_Z32_FLOAT) {
            sfmt = (struct advk_a2d_fmt){
               .pfmt = PIPE_FORMAT_R32_FLOAT, .hw_fmt = FMT6_32_FLOAT, .swap = WZYX,
               .ifmt = R2D_FLOAT32, .out_type = OUTPUT_IFMT_2D_FLOAT,
            };
            dfmt = sfmt;
         } else if (spfmt == PIPE_FORMAT_S8_UINT) {
            sfmt = advk_a2d_raw_copy_fmt(1);
            dfmt = sfmt;
         } else {
            /* Packed Z24_UNORM_S8_UINT / Z24X8_UNORM: RGB=Z24, A=S8 */
            sfmt = (struct advk_a2d_fmt){
               .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
               .hw_fmt = fdl_ubwc_enabled(sl, smip) ? FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8 : FMT6_8_8_8_8_UNORM,
               .swap = WZYX, .ifmt = R2D_UNORM8, .out_type = OUTPUT_IFMT_2D_FLOAT,
            };
            dfmt = sfmt;
            dfmt.hw_fmt = fdl_ubwc_enabled(dl, dmip) ? FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8 : FMT6_8_8_8_8_UNORM;
            if (spfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
               if (blit_d && !blit_s) {
                  pop = PIXEL_OP_BLENDING;
                  c_src = FACTOR_ONE;
                  a_dst = FACTOR_ONE;
               } else if (!blit_d && blit_s) {
                  pop = PIXEL_OP_BLENDING;
                  c_dst = FACTOR_ONE;
                  a_src = FACTOR_ONE;
               }
            }
         }
         for (uint32_t lyr = 0; lyr < layers; lyr++) {
            uint32_t s_slice = r->srcSubresource.baseArrayLayer + lyr;
            uint32_t d_slice = r->dstSubresource.baseArrayLayer + lyr;
            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src->iova + fdl_surface_offset(sl, smip, s_slice),
               fdl_pitch(sl, smip), sw, sh, stile, &sfmt,
               s_x0, s_y0, s_x1 - 1, s_y1 - 1,
               dst->iova + fdl_surface_offset(dl, dmip, d_slice),
               fdl_pitch(dl, dmip), dtile, &dfmt,
               dx0, dy0, dx1_excl - 1, dy1_excl - 1,
               false, false, pop, c_src, c_dst, a_src, a_dst,
               rot, advk_a2d_ubwc_for(src, sl, 0, smip, s_slice),
               advk_a2d_ubwc_for(dst, dl, 0, dmip, d_slice));
         }
         continue;
      }

      enum a6xx_tile_mode stile = (enum a6xx_tile_mode)fdl_tile_mode(sl, smip);
      enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(dl, dmip);
      struct advk_a2d_fmt sfmt =
         advk_a2d_color_fmt(spfmt, (enum a6xx_tile_mode)sl->tile_mode, true, sl->is_mutable);
      struct advk_a2d_fmt dfmt =
         advk_a2d_color_fmt(dpfmt, (enum a6xx_tile_mode)dl->tile_mode, false, dl->is_mutable);

      if (is_3d) {
         int32_t d_z0 = MIN2(r->dstOffsets[0].z, r->dstOffsets[1].z);
         int32_t d_z1 = MAX2(r->dstOffsets[0].z, r->dstOffsets[1].z);
         int32_t s_z0 = r->srcOffsets[0].z;
         int32_t s_z1 = r->srcOffsets[1].z;
         if (r->dstOffsets[0].z > r->dstOffsets[1].z) {
            int32_t tmp = s_z0;
            s_z0 = s_z1;
            s_z1 = tmp;
         }
         int32_t dst_d = d_z1 - d_z0;
         int32_t src_d = s_z1 - s_z0;
         uint32_t max_sz = u_minify(src->vk.extent.depth, smip);
         for (int32_t dz = 0; dz < dst_d; dz++) {
            double sf = (double)s_z0 + ((double)dz + 0.5) * (double)src_d / (double)dst_d;
            int32_t sz = (int32_t)floor(sf);
            sz = CLAMP(sz, 0, (int32_t)max_sz - 1);
            uint32_t s_slice = (src->vk.image_type == VK_IMAGE_TYPE_3D)
                                  ? (uint32_t)sz
                                  : r->srcSubresource.baseArrayLayer;
            uint32_t d_slice = (dst->vk.image_type == VK_IMAGE_TYPE_3D)
                                  ? (uint32_t)(d_z0 + dz)
                                  : r->dstSubresource.baseArrayLayer;
            struct advk_a2d_ubwc src_ubwc = advk_a2d_ubwc_for(src, sl, 0, smip, s_slice);
            struct advk_a2d_ubwc dst_ubwc = advk_a2d_ubwc_for(dst, dl, 0, dmip, d_slice);
            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src->iova + fdl_surface_offset(sl, smip, s_slice),
               fdl_pitch(sl, smip), sw, sh, stile, &sfmt,
               s_x0, s_y0, s_x1 - 1, s_y1 - 1,
               dst->iova + fdl_surface_offset(dl, dmip, d_slice),
               fdl_pitch(dl, dmip), dtile, &dfmt,
               dx0, dy0, dx1_excl - 1, dy1_excl - 1,
               linear, false,
               PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
               rot, src_ubwc, dst_ubwc);
         }
      } else {
         uint32_t layers = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);
         for (uint32_t lyr = 0; lyr < layers; lyr++) {
            uint32_t s_slice = r->srcSubresource.baseArrayLayer + lyr;
            uint32_t d_slice = r->dstSubresource.baseArrayLayer + lyr;
            struct advk_a2d_ubwc src_ubwc = advk_a2d_ubwc_for(src, sl, 0, smip, s_slice);
            struct advk_a2d_ubwc dst_ubwc = advk_a2d_ubwc_for(dst, dl, 0, dmip, d_slice);
            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src->iova + fdl_surface_offset(sl, smip, s_slice),
               fdl_pitch(sl, smip), sw, sh, stile, &sfmt,
               s_x0, s_y0, s_x1 - 1, s_y1 - 1,
               dst->iova + fdl_surface_offset(dl, dmip, d_slice),
               fdl_pitch(dl, dmip), dtile, &dfmt,
               dx0, dy0, dx1_excl - 1, dy1_excl - 1,
               linear, false,
               PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
               rot, src_ubwc, dst_ubwc);
         }
      }
   }

   advk_a2d_mark_written(cmd);
}

template <chip CHIP>
static void
advk_clear_color_image_hw(struct advk_cmd_buffer *cmd,
                          struct advk_image *img,
                          const VkClearColorValue *color,
                          uint32_t range_count,
                          const VkImageSubresourceRange *ranges)
{
   const struct fdl_layout *l = &img->layout[0];
   enum pipe_format pfmt = vk_format_to_pipe_format(img->vk.format);

   advk_a2d_flush_before<CHIP>(cmd);
   img->ubwc_needs_init = false;

   for (uint32_t i = 0; i < range_count; i++) {
      const VkImageSubresourceRange *r = &ranges[i];
      uint32_t lvl_cnt = vk_image_subresource_level_count(&img->vk, r);
      uint32_t lyr_cnt = vk_image_subresource_layer_count(&img->vk, r);

      for (uint32_t m = 0; m < lvl_cnt; m++) {
         uint32_t mip = r->baseMipLevel + m;
         uint32_t w = u_minify(img->vk.extent.width, mip);
         uint32_t h = u_minify(img->vk.extent.height, mip);
         uint32_t slices = (img->vk.image_type == VK_IMAGE_TYPE_3D)
                              ? u_minify(img->vk.extent.depth, mip)
                              : lyr_cnt;
         enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
         struct advk_a2d_fmt dfmt =
            advk_a2d_color_fmt(pfmt, (enum a6xx_tile_mode)l->tile_mode, false, l->is_mutable);
         uint32_t clear_dw[4];
         advk_pack_a2d_clear_color(pfmt, dfmt.ifmt, color, clear_dw);
         uint32_t dpitch = fdl_pitch(l, mip);

         uint32_t nr = MAX2((uint32_t)img->vk.samples, 1u);
         for (uint32_t s = 0; s < slices; s++) {
            uint32_t slice = (img->vk.image_type == VK_IMAGE_TYPE_3D)
                                ? s
                                : (r->baseArrayLayer + s);
            struct advk_a2d_ubwc dst_ubwc = advk_a2d_ubwc_for(img, l, 0, mip, slice);
            advk_a2d_emit_clear_2d<CHIP>(
               cmd,
               img->iova + fdl_surface_offset(l, mip, slice),
               dpitch, dtile, &dfmt,
               0, 0, w * nr - 1, h - 1, clear_dw,
               PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
               dst_ubwc);
         }
      }
   }

   advk_a2d_mark_written(cmd);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                           const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, src, pCopyBufferToImageInfo->srcBuffer);
   VK_FROM_HANDLE(advk_image, dst, pCopyBufferToImageInfo->dstImage);
   uint32_t n = pCopyBufferToImageInfo->regionCount;
   if (!src || !dst || n == 0)
      return;
   struct advk_mem_img_region stack_r[16];
   struct advk_mem_img_region *regs =
      (n <= 16) ? stack_r : static_cast<struct advk_mem_img_region *>(malloc(n * sizeof(*regs)));
   if (!regs)
      return;
   for (uint32_t i = 0; i < n; i++) {
      const VkBufferImageCopy2 *r = &pCopyBufferToImageInfo->pRegions[i];
      regs[i] = {
         .addr = src->iova + r->bufferOffset,
         .row_length = r->bufferRowLength,
         .image_height = r->bufferImageHeight,
         .subres = r->imageSubresource,
         .offset = r->imageOffset,
         .extent = r->imageExtent,
         .pNext = r->pNext,
      };
   }
   ADVK_CALLX(cmd->device, advk_copy_mem_to_image_regions_hw)(cmd, dst, n, regs);
   if (regs != stack_r)
      free(regs);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                           const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_image, src, pCopyImageToBufferInfo->srcImage);
   VK_FROM_HANDLE(advk_buffer, dst, pCopyImageToBufferInfo->dstBuffer);
   uint32_t n = pCopyImageToBufferInfo->regionCount;
   if (!src || !dst || n == 0)
      return;
   struct advk_mem_img_region stack_r[16];
   struct advk_mem_img_region *regs =
      (n <= 16) ? stack_r : static_cast<struct advk_mem_img_region *>(malloc(n * sizeof(*regs)));
   if (!regs)
      return;
   for (uint32_t i = 0; i < n; i++) {
      const VkBufferImageCopy2 *r = &pCopyImageToBufferInfo->pRegions[i];
      regs[i] = {
         .addr = dst->iova + r->bufferOffset,
         .row_length = r->bufferRowLength,
         .image_height = r->bufferImageHeight,
         .subres = r->imageSubresource,
         .offset = r->imageOffset,
         .extent = r->imageExtent,
         .pNext = r->pNext,
      };
   }
   ADVK_CALLX(cmd->device, advk_copy_image_to_mem_regions_hw)(cmd, src, n, regs);
   if (regs != stack_r)
      free(regs);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyMemoryToImageKHR(VkCommandBuffer commandBuffer,
                             const VkCopyDeviceMemoryImageInfoKHR *pCopyMemoryInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_image, dst, pCopyMemoryInfo->image);
   uint32_t n = pCopyMemoryInfo->regionCount;
   if (!dst || n == 0)
      return;
   struct advk_mem_img_region stack_r[16];
   struct advk_mem_img_region *regs =
      (n <= 16) ? stack_r : static_cast<struct advk_mem_img_region *>(malloc(n * sizeof(*regs)));
   if (!regs)
      return;
   for (uint32_t i = 0; i < n; i++) {
      const VkDeviceMemoryImageCopyKHR *r = &pCopyMemoryInfo->pRegions[i];
      regs[i] = {
         .addr = r->addressRange.address,
         .row_length = r->addressRowLength,
         .image_height = r->addressImageHeight,
         .subres = r->imageSubresource,
         .offset = r->imageOffset,
         .extent = r->imageExtent,
         .pNext = r->pNext,
      };
   }
   ADVK_CALLX(cmd->device, advk_copy_mem_to_image_regions_hw)(cmd, dst, n, regs);
   if (regs != stack_r)
      free(regs);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyImageToMemoryKHR(VkCommandBuffer commandBuffer,
                             const VkCopyDeviceMemoryImageInfoKHR *pCopyMemoryInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_image, src, pCopyMemoryInfo->image);
   uint32_t n = pCopyMemoryInfo->regionCount;
   if (!src || n == 0)
      return;
   struct advk_mem_img_region stack_r[16];
   struct advk_mem_img_region *regs =
      (n <= 16) ? stack_r : static_cast<struct advk_mem_img_region *>(malloc(n * sizeof(*regs)));
   if (!regs)
      return;
   for (uint32_t i = 0; i < n; i++) {
      const VkDeviceMemoryImageCopyKHR *r = &pCopyMemoryInfo->pRegions[i];
      regs[i] = {
         .addr = r->addressRange.address,
         .row_length = r->addressRowLength,
         .image_height = r->addressImageHeight,
         .subres = r->imageSubresource,
         .offset = r->imageOffset,
         .extent = r->imageExtent,
         .pNext = r->pNext,
      };
   }
   ADVK_CALLX(cmd->device, advk_copy_image_to_mem_regions_hw)(cmd, src, n, regs);
   if (regs != stack_r)
      free(regs);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyImage2(VkCommandBuffer commandBuffer,
                   const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   ADVK_CALLX(cmd->device, advk_copy_image_hw)(cmd, pCopyImageInfo);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBlitImage2(VkCommandBuffer commandBuffer,
                   const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   ADVK_CALLX(cmd->device, advk_blit_image_hw)(cmd, pBlitImageInfo);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdClearColorImage(VkCommandBuffer commandBuffer,
                        VkImage _image,
                        VkImageLayout imageLayout,
                        const VkClearColorValue *pColor,
                        uint32_t rangeCount,
                        const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_image, img, _image);
   ADVK_CALLX(cmd->device, advk_clear_color_image_hw)(cmd, img, pColor, rangeCount, pRanges);
}

template <chip CHIP>
static void
advk_a2d_clear_color_iview_hw(struct advk_cmd_buffer *cmd,
                              struct advk_image_view *iview,
                              const VkClearColorValue *color,
                              const VkRect2D *rect,
                              bool flush,
                              uint32_t view_mask)
{
   if (!iview || !iview->image || rect->extent.width == 0 || rect->extent.height == 0)
      return;
   struct advk_image *img = iview->image;
   const struct fdl_layout *l = &img->layout[0];
   enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);
   uint32_t mip = iview->vk.base_mip_level;
   uint32_t nr = MAX2((uint32_t)img->vk.samples, 1u);

   enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
   struct advk_a2d_fmt dfmt =
      advk_a2d_color_fmt(pfmt, (enum a6xx_tile_mode)l->tile_mode, false, l->is_mutable);
   uint32_t clear_dw[4];
   advk_pack_a2d_clear_color(pfmt, dfmt.ifmt, color, clear_dw);
   uint32_t dpitch = fdl_pitch(l, mip);
   uint32_t base_cpp = util_format_get_blocksize(pfmt);
   uint32_t dx0 = (uint32_t)rect->offset.x * nr;
   uint32_t dx1 = ((uint32_t)rect->offset.x + rect->extent.width) * nr - 1;
   uint32_t dy0 = (uint32_t)rect->offset.y;
   uint32_t dy1 = (uint32_t)rect->offset.y + rect->extent.height - 1;

   /* In Adreno TILE6_3 macrotiling, MSAA samples are packed contiguously per
    * pixel with cpp = base_cpp * nr_samples; A2D clear does not support
    * RB_A2D_DEST_BUFFER_INFO.samples > MSAA_ONE, so reinterpret tiled MSAA
    * surfaces as single-sample (base_cpp * nr) raw uint pixels! */
   if (nr > 1 && dtile != TILE6_LINEAR && base_cpp * nr <= 16u &&
       (base_cpp == 1 || base_cpp == 2 || base_cpp == 4 || base_cpp == 8)) {
      uint8_t px[16] = {};
      if (util_format_is_pure_uint(pfmt))
         util_format_pack_rgba(pfmt, px, color->uint32, 1);
      else if (util_format_is_pure_sint(pfmt))
         util_format_pack_rgba(pfmt, px, color->int32, 1);
      else
         util_format_pack_rgba(pfmt, px, color->float32, 1);
      if (dfmt.swap != WZYX && base_cpp == 4) {
         uint8_t b0 = px[0], b1 = px[1], b2 = px[2], b3 = px[3];
         if (dfmt.swap == ZYXW) {
            px[0] = b2; px[2] = b0;
         } else if (dfmt.swap == XYZW) {
            px[0] = b3; px[1] = b2; px[2] = b1; px[3] = b0;
         } else if (dfmt.swap == WXYZ) {
            px[0] = b2; px[1] = b1; px[2] = b0; px[3] = b3;
         }
      }
      uint8_t rep[16] = {};
      for (uint32_t s = 0; s < nr; s++)
         memcpy(rep + s * base_cpp, px, base_cpp);
      uint32_t total_cpp = base_cpp * nr;
      dfmt = advk_a2d_raw_copy_fmt(total_cpp);
      memset(clear_dw, 0, sizeof(clear_dw));
      if (total_cpp == 2) {
         uint16_t v16;
         memcpy(&v16, rep, 2);
         clear_dw[0] = v16;
      } else {
         memcpy(clear_dw, rep, total_cpp);
      }
      dx0 = (uint32_t)rect->offset.x;
      dx1 = (uint32_t)rect->offset.x + rect->extent.width - 1;
   }

   if (flush)
      advk_a2d_flush_before<CHIP>(cmd);
   auto emit_slice = [&](uint32_t slice) {
      struct advk_a2d_ubwc dst_ubwc = advk_a2d_ubwc_for(img, l, 0, mip, slice);
      advk_a2d_emit_clear_2d<CHIP>(
         cmd,
         img->iova + fdl_surface_offset(l, mip, slice),
         dpitch, dtile, &dfmt,
         dx0, dy0, dx1, dy1,
         clear_dw,
         PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
         dst_ubwc);
   };
   if (view_mask) {
      u_foreach_bit(v, view_mask)
         emit_slice(iview->vk.base_array_layer + v);
   } else {
      for (uint32_t s = 0; s < iview->vk.layer_count; s++)
         emit_slice(iview->vk.base_array_layer + s);
   }
   if (flush)
      advk_a2d_flush_after<CHIP>(cmd);
}

void
advk_a2d_clear_color_iview(struct advk_cmd_buffer *cmd,
                           struct advk_image_view *iview,
                           const VkClearColorValue *color,
                           const VkRect2D *rect,
                           bool flush,
                           uint32_t view_mask)
{
   ADVK_CALLX(cmd->device, advk_a2d_clear_color_iview_hw)(
      cmd, iview, color, rect, flush, view_mask);
}

static uint32_t
advk_pack_unorm_depth(float depth, unsigned bits)
{
   float v = CLAMP(depth, 0.0f, 1.0f);
   uint32_t max_val = BITFIELD_MASK(bits);
   if (v >= 1.0f)
      return max_val;
   double scaled = (double)v * (double)max_val + 0.5;
   return MIN2((uint32_t)scaled, max_val);
}

template <chip CHIP>
static void
advk_a2d_clear_depth_iview_hw(struct advk_cmd_buffer *cmd,
                              struct advk_image_view *iview,
                              float depth,
                              uint32_t stencil,
                              bool clear_depth,
                              bool clear_stencil,
                              const VkRect2D *rect,
                              bool flush,
                              uint32_t view_mask)
{
   if (!iview || !iview->image || rect->extent.width == 0 || rect->extent.height == 0)
      return;
   struct advk_image *img = iview->image;
   const struct fdl_layout *l = &img->layout[0];
   enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);
   uint32_t mip = iview->vk.base_mip_level;
   uint32_t nr = MAX2((uint32_t)img->vk.samples, 1u);
   enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
   uint32_t dpitch = fdl_pitch(l, mip);
   uint32_t dx0 = (uint32_t)rect->offset.x * nr;
   uint32_t dx1 = ((uint32_t)rect->offset.x + rect->extent.width) * nr - 1;
   uint32_t dy0 = (uint32_t)rect->offset.y;
   uint32_t dy1 = (uint32_t)rect->offset.y + rect->extent.height - 1;

   uint32_t clear_dw[4] = {};
   struct advk_a2d_fmt dfmt = {};
   enum a6xx_a2d_pixel_op pixel_op = PIXEL_OP_DISABLED;
   enum adreno_rb_blend_factor c_src = FACTOR_ZERO, c_dst = FACTOR_ZERO;
   enum adreno_rb_blend_factor a_src = FACTOR_ZERO, a_dst = FACTOR_ZERO;

   auto make_msaa_raw_clear = [&](uint32_t base_cpp, uint32_t sample_val,
                                  struct advk_a2d_fmt *out_fmt, uint32_t out_dw[4]) {
      uint32_t total_cpp = base_cpp * nr;
      *out_fmt = advk_a2d_raw_copy_fmt(total_cpp);
      memset(out_dw, 0, 16);
      if (base_cpp == 4) {
         for (uint32_t s = 0; s < nr; s++)
            out_dw[s] = sample_val;
      } else if (base_cpp == 2) {
         uint32_t pair = (sample_val & 0xffffu) | ((sample_val & 0xffffu) << 16);
         out_dw[0] = pair;
         if (nr >= 4)
            out_dw[1] = pair;
      } else if (base_cpp == 1) {
         uint32_t b = sample_val & 0xffu;
         out_dw[0] = (nr >= 4) ? (b * 0x01010101u) : (b | (b << 8));
      }
   };

   dfmt.swap = WZYX;
   if (pfmt == PIPE_FORMAT_Z16_UNORM) {
      if (!clear_depth)
         return;
      if (nr > 1 && dtile != TILE6_LINEAR) {
         make_msaa_raw_clear(2, advk_pack_unorm_depth(depth, 16), &dfmt, clear_dw);
         dx0 = (uint32_t)rect->offset.x;
         dx1 = (uint32_t)rect->offset.x + rect->extent.width - 1;
      } else if (fdl_ubwc_enabled(l, mip)) {
         dfmt = advk_a2d_color_fmt(PIPE_FORMAT_R16_UNORM, (enum a6xx_tile_mode)l->tile_mode, false, l->is_mutable);
         clear_dw[0] = fui(CLAMP(depth, 0.0f, 1.0f));
      } else {
         dfmt = advk_a2d_raw_copy_fmt(2);
         clear_dw[0] = advk_pack_unorm_depth(depth, 16);
      }
   } else if (pfmt == PIPE_FORMAT_Z32_FLOAT) {
      if (!clear_depth)
         return;
      if (nr > 1 && dtile != TILE6_LINEAR) {
         make_msaa_raw_clear(4, fui(depth), &dfmt, clear_dw);
         dx0 = (uint32_t)rect->offset.x;
         dx1 = (uint32_t)rect->offset.x + rect->extent.width - 1;
      } else if (fdl_ubwc_enabled(l, mip)) {
         dfmt = {
            .pfmt = PIPE_FORMAT_R32_FLOAT,
            .hw_fmt = FMT6_32_FLOAT,
            .swap = WZYX,
            .ifmt = R2D_FLOAT32,
            .out_type = OUTPUT_IFMT_2D_FLOAT,
         };
         clear_dw[0] = fui(depth);
      } else {
         dfmt = advk_a2d_raw_copy_fmt(4);
         clear_dw[0] = fui(depth);
      }
   } else if (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || pfmt == PIPE_FORMAT_Z24X8_UNORM) {
      uint32_t z24 = advk_pack_unorm_depth(depth, 24);
      if (nr > 1 && dtile != TILE6_LINEAR &&
          (pfmt == PIPE_FORMAT_Z24X8_UNORM || (clear_depth && clear_stencil))) {
         uint32_t packed = (z24 & 0xffffffu) | ((stencil & 0xffu) << 24);
         make_msaa_raw_clear(4, packed, &dfmt, clear_dw);
         dx0 = (uint32_t)rect->offset.x;
         dx1 = (uint32_t)rect->offset.x + rect->extent.width - 1;
      } else {
         dfmt = {
            .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
            .hw_fmt = fdl_ubwc_enabled(l, mip) ? FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8 : FMT6_8_8_8_8_UNORM,
            .swap = WZYX,
            .ifmt = R2D_UNORM8,
            .out_type = OUTPUT_IFMT_2D_FLOAT,
         };
         clear_dw[0] = z24 & 0xffu;
         clear_dw[1] = (z24 >> 8) & 0xffu;
         clear_dw[2] = (z24 >> 16) & 0xffu;
         clear_dw[3] = stencil & 0xffu;
         if (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
            if (clear_depth && !clear_stencil) {
               pixel_op = PIXEL_OP_BLENDING;
               c_src = FACTOR_ONE;
               a_dst = FACTOR_ONE;
            } else if (!clear_depth && clear_stencil) {
               pixel_op = PIXEL_OP_BLENDING;
               c_dst = FACTOR_ONE;
               a_src = FACTOR_ONE;
            }
         }
      }
   } else if (pfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
      if (flush)
         advk_a2d_flush_before<CHIP>(cmd);
      if (clear_depth) {
         struct advk_a2d_fmt zfmt = {};
         uint32_t zdw[4] = { fui(depth), 0, 0, 0 };
         uint32_t zdx0 = dx0, zdx1 = dx1;
         if (nr > 1 && dtile != TILE6_LINEAR) {
            make_msaa_raw_clear(4, fui(depth), &zfmt, zdw);
            zdx0 = (uint32_t)rect->offset.x;
            zdx1 = (uint32_t)rect->offset.x + rect->extent.width - 1;
         } else if (fdl_ubwc_enabled(l, mip)) {
            zfmt = (struct advk_a2d_fmt){
               .pfmt = PIPE_FORMAT_R32_FLOAT,
               .hw_fmt = FMT6_32_FLOAT,
               .swap = WZYX,
               .ifmt = R2D_FLOAT32,
               .out_type = OUTPUT_IFMT_2D_FLOAT,
            };
         } else {
            zfmt = advk_a2d_raw_copy_fmt(4);
         }
         auto emit_z = [&](uint32_t slice) {
            struct advk_a2d_ubwc z_ubwc = advk_a2d_ubwc_for(img, l, 0, mip, slice);
            advk_a2d_emit_clear_2d<CHIP>(
               cmd, img->iova + fdl_surface_offset(l, mip, slice),
               dpitch, dtile, &zfmt, zdx0, dy0, zdx1, dy1, zdw,
               PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
               z_ubwc);
         };
         if (view_mask) {
            u_foreach_bit(v, view_mask)
               emit_z(iview->vk.base_array_layer + v);
         } else {
            for (uint32_t s = 0; s < iview->vk.layer_count; s++)
               emit_z(iview->vk.base_array_layer + s);
         }
      }
      if (clear_stencil) {
         const struct fdl_layout *sl = &img->layout[1];
         struct advk_a2d_fmt sfmt = advk_a2d_raw_copy_fmt(1);
         uint32_t sdw[4] = { stencil & 0xffu, 0, 0, 0 };
         enum a6xx_tile_mode stile = (enum a6xx_tile_mode)fdl_tile_mode(sl, mip);
         uint32_t spitch = fdl_pitch(sl, mip);
         uint32_t sdx0 = dx0, sdx1 = dx1;
         if (nr > 1 && stile != TILE6_LINEAR) {
            make_msaa_raw_clear(1, stencil & 0xffu, &sfmt, sdw);
            sdx0 = (uint32_t)rect->offset.x;
            sdx1 = (uint32_t)rect->offset.x + rect->extent.width - 1;
         }
         auto emit_s = [&](uint32_t slice) {
            advk_a2d_emit_clear_2d<CHIP>(
               cmd, img->iova + img->plane_offset[1] + fdl_surface_offset(sl, mip, slice),
               spitch, stile, &sfmt, sdx0, dy0, sdx1, dy1, sdw);
         };
         if (view_mask) {
            u_foreach_bit(v, view_mask)
               emit_s(iview->vk.base_array_layer + v);
         } else {
            for (uint32_t s = 0; s < iview->vk.layer_count; s++)
               emit_s(iview->vk.base_array_layer + s);
         }
      }
      if (flush)
         advk_a2d_flush_after<CHIP>(cmd);
      return;
   } else if (pfmt == PIPE_FORMAT_S8_UINT) {
      if (!clear_stencil)
         return;
      if (nr > 1 && dtile != TILE6_LINEAR) {
         make_msaa_raw_clear(1, stencil & 0xffu, &dfmt, clear_dw);
         dx0 = (uint32_t)rect->offset.x;
         dx1 = (uint32_t)rect->offset.x + rect->extent.width - 1;
      } else {
         dfmt = advk_a2d_raw_copy_fmt(1);
         clear_dw[0] = stencil & 0xffu;
      }
   } else {
      return;
   }

   if (flush)
      advk_a2d_flush_before<CHIP>(cmd);
   auto emit_ds = [&](uint32_t slice) {
      struct advk_a2d_ubwc dst_ubwc = advk_a2d_ubwc_for(img, l, 0, mip, slice);
      advk_a2d_emit_clear_2d<CHIP>(
         cmd,
         img->iova + fdl_surface_offset(l, mip, slice),
         dpitch, dtile, &dfmt,
         dx0, dy0, dx1, dy1,
         clear_dw, pixel_op, c_src, c_dst, a_src, a_dst, dst_ubwc);
   };
   if (view_mask) {
      u_foreach_bit(v, view_mask)
         emit_ds(iview->vk.base_array_layer + v);
   } else {
      for (uint32_t s = 0; s < iview->vk.layer_count; s++)
         emit_ds(iview->vk.base_array_layer + s);
   }
   if (flush)
      advk_a2d_flush_after<CHIP>(cmd);
}

void
advk_a2d_clear_depth_iview(struct advk_cmd_buffer *cmd,
                           struct advk_image_view *iview,
                           float depth,
                           uint32_t stencil,
                           bool clear_depth,
                           bool clear_stencil,
                           const VkRect2D *rect,
                           bool flush,
                           uint32_t view_mask)
{
   ADVK_CALLX(cmd->device, advk_a2d_clear_depth_iview_hw)(
      cmd, iview, depth, stencil, clear_depth, clear_stencil, rect, flush, view_mask);
}

template <chip CHIP>
static void
advk_clear_depth_stencil_image_hw(struct advk_cmd_buffer *cmd,
                                  struct advk_image *img,
                                  const VkClearDepthStencilValue *pDS,
                                  uint32_t range_count,
                                  const VkImageSubresourceRange *ranges)
{
   const struct fdl_layout *l = &img->layout[0];
   enum pipe_format pfmt = vk_format_to_pipe_format(img->vk.format);

   for (uint32_t i = 0; i < range_count; i++) {
      const VkImageSubresourceRange *r = &ranges[i];
      bool cd = (r->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
      bool cs_bit = (r->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
      uint32_t lvl_cnt = vk_image_subresource_level_count(&img->vk, r);
      uint32_t lyr_cnt = vk_image_subresource_layer_count(&img->vk, r);

      uint32_t clear_dw[4] = {};
      struct advk_a2d_fmt dfmt = {};
      enum a6xx_a2d_pixel_op pixel_op = PIXEL_OP_DISABLED;
      enum adreno_rb_blend_factor c_src = FACTOR_ZERO, c_dst = FACTOR_ZERO;
      enum adreno_rb_blend_factor a_src = FACTOR_ZERO, a_dst = FACTOR_ZERO;
      dfmt.swap = WZYX;

      if (pfmt == PIPE_FORMAT_Z16_UNORM) {
         if (!cd) continue;
         dfmt = advk_a2d_raw_copy_fmt(2);
         clear_dw[0] = advk_pack_unorm_depth(pDS->depth, 16);
      } else if (pfmt == PIPE_FORMAT_Z32_FLOAT) {
         if (!cd) continue;
         dfmt = advk_a2d_raw_copy_fmt(4);
         clear_dw[0] = fui(pDS->depth);
      } else if (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || pfmt == PIPE_FORMAT_Z24X8_UNORM) {
         dfmt = {
            .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
            .hw_fmt = FMT6_8_8_8_8_UNORM,
            .swap = WZYX,
            .ifmt = R2D_UNORM8,
            .out_type = OUTPUT_IFMT_2D_FLOAT,
         };
         uint32_t z24 = advk_pack_unorm_depth(pDS->depth, 24);
         clear_dw[0] = z24 & 0xffu;
         clear_dw[1] = (z24 >> 8) & 0xffu;
         clear_dw[2] = (z24 >> 16) & 0xffu;
         clear_dw[3] = pDS->stencil & 0xffu;
         if (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
            if (cd && !cs_bit) {
               pixel_op = PIXEL_OP_BLENDING;
               c_src = FACTOR_ONE;
               a_dst = FACTOR_ONE;
            } else if (!cd && cs_bit) {
               pixel_op = PIXEL_OP_BLENDING;
               c_dst = FACTOR_ONE;
               a_src = FACTOR_ONE;
            }
         }
      } else if (pfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
         advk_a2d_flush_before<CHIP>(cmd);
         if (cd) {
            uint32_t zdw[4] = { fui(pDS->depth), 0, 0, 0 };
            for (uint32_t m = 0; m < lvl_cnt; m++) {
               uint32_t mip = r->baseMipLevel + m;
               uint32_t w = u_minify(img->vk.extent.width, mip);
               uint32_t h = u_minify(img->vk.extent.height, mip);
               struct advk_a2d_fmt zfmt = fdl_ubwc_enabled(l, mip)
                  ? (struct advk_a2d_fmt){
                       .pfmt = PIPE_FORMAT_R32_FLOAT,
                       .hw_fmt = FMT6_32_FLOAT,
                       .swap = WZYX,
                       .ifmt = R2D_FLOAT32,
                       .out_type = OUTPUT_IFMT_2D_FLOAT,
                    }
                  : advk_a2d_raw_copy_fmt(4);
               uint32_t nr = MAX2((uint32_t)img->vk.samples, 1u);
               for (uint32_t s = 0; s < lyr_cnt; s++) {
                  uint32_t slice = r->baseArrayLayer + s;
                  struct advk_a2d_ubwc z_ubwc = advk_a2d_ubwc_for(img, l, 0, mip, slice);
                  advk_a2d_emit_clear_2d<CHIP>(
                     cmd, img->iova + fdl_surface_offset(l, mip, slice),
                     fdl_pitch(l, mip), (enum a6xx_tile_mode)fdl_tile_mode(l, mip), &zfmt,
                     0, 0, w * nr - 1, h - 1, zdw,
                     PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
                     z_ubwc);
               }
            }
         }
         if (cs_bit) {
            const struct fdl_layout *sl = &img->layout[1];
            struct advk_a2d_fmt sfmt = advk_a2d_raw_copy_fmt(1);
            uint32_t sdw[4] = { pDS->stencil & 0xffu, 0, 0, 0 };
            uint32_t nr = MAX2((uint32_t)img->vk.samples, 1u);
            for (uint32_t m = 0; m < lvl_cnt; m++) {
               uint32_t mip = r->baseMipLevel + m;
               uint32_t w = u_minify(img->vk.extent.width, mip);
               uint32_t h = u_minify(img->vk.extent.height, mip);
               for (uint32_t s = 0; s < lyr_cnt; s++) {
                  advk_a2d_emit_clear_2d<CHIP>(
                     cmd, img->iova + img->plane_offset[1] + fdl_surface_offset(sl, mip, r->baseArrayLayer + s),
                     fdl_pitch(sl, mip), (enum a6xx_tile_mode)fdl_tile_mode(sl, mip), &sfmt,
                     0, 0, w * nr - 1, h - 1, sdw);
               }
            }
         }
         advk_a2d_mark_written(cmd);
         continue;
      } else if (pfmt == PIPE_FORMAT_S8_UINT) {
         if (!cs_bit) continue;
         dfmt = advk_a2d_raw_copy_fmt(1);
         clear_dw[0] = pDS->stencil & 0xffu;
      } else {
         continue;
      }

      advk_a2d_flush_before<CHIP>(cmd);
      for (uint32_t m = 0; m < lvl_cnt; m++) {
         uint32_t mip = r->baseMipLevel + m;
         uint32_t w = u_minify(img->vk.extent.width, mip);
         uint32_t h = u_minify(img->vk.extent.height, mip);
         enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
         uint32_t dpitch = fdl_pitch(l, mip);
         struct advk_a2d_fmt m_dfmt = dfmt;
         uint32_t m_clear_dw[4];
         memcpy(m_clear_dw, clear_dw, sizeof(m_clear_dw));
         if (fdl_ubwc_enabled(l, mip)) {
            if (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || pfmt == PIPE_FORMAT_Z24X8_UNORM) {
               m_dfmt.hw_fmt = FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8;
            } else if (pfmt == PIPE_FORMAT_Z32_FLOAT) {
               m_dfmt = {
                  .pfmt = PIPE_FORMAT_R32_FLOAT,
                  .hw_fmt = FMT6_32_FLOAT,
                  .swap = WZYX,
                  .ifmt = R2D_FLOAT32,
                  .out_type = OUTPUT_IFMT_2D_FLOAT,
               };
            } else if (pfmt == PIPE_FORMAT_Z16_UNORM) {
               m_dfmt = advk_a2d_color_fmt(PIPE_FORMAT_R16_UNORM, (enum a6xx_tile_mode)l->tile_mode, false, l->is_mutable);
               m_clear_dw[0] = fui(CLAMP(pDS->depth, 0.0f, 1.0f));
            }
         }
         uint32_t nr = MAX2((uint32_t)img->vk.samples, 1u);
         for (uint32_t s = 0; s < lyr_cnt; s++) {
            uint32_t slice = r->baseArrayLayer + s;
            struct advk_a2d_ubwc dst_ubwc = advk_a2d_ubwc_for(img, l, 0, mip, slice);
            advk_a2d_emit_clear_2d<CHIP>(
               cmd,
               img->iova + fdl_surface_offset(l, mip, slice),
               dpitch, dtile, &m_dfmt,
               0, 0, w * nr - 1, h - 1,
               m_clear_dw, pixel_op, c_src, c_dst, a_src, a_dst, dst_ubwc);
         }
      }
      advk_a2d_mark_written(cmd);
   }
   img->ubwc_needs_init = false;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer,
                               VkImage _image,
                               VkImageLayout imageLayout,
                               const VkClearDepthStencilValue *pDepthStencil,
                               uint32_t rangeCount,
                               const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_image, img, _image);
   (void)imageLayout;
   ADVK_CALLX(cmd->device, advk_clear_depth_stencil_image_hw)(
      cmd, img, pDepthStencil, rangeCount, pRanges);
}

template <chip CHIP>
static void
advk_a2d_resolve_slice(struct advk_cmd_buffer *cmd,
                       struct advk_image *src,
                       VkFormat src_vk_fmt,
                       uint32_t smip,
                       uint32_t s_slice,
                       int32_t sx0, int32_t sy0,
                       struct advk_image *dst,
                       VkFormat dst_vk_fmt,
                       uint32_t dmip,
                       uint32_t d_slice,
                       uint32_t dx0, uint32_t dy0,
                       uint32_t w, uint32_t h,
                       VkResolveModeFlagBits resolve_mode,
                       VkImageAspectFlags aspects)
{
   if (w == 0 || h == 0)
      return;
   enum pipe_format spfmt = vk_format_to_pipe_format(src_vk_fmt);
   enum pipe_format dpfmt = vk_format_to_pipe_format(dst_vk_fmt);
   enum a3xx_msaa_samples src_samples = advk_a2d_msaa_samples(src->vk.samples);
   uint32_t sw = u_minify(src->vk.extent.width, smip);
   uint32_t sh = u_minify(src->vk.extent.height, smip);

   bool is_zs = util_format_is_depth_or_stencil(spfmt);
   if (is_zs) {
      bool res_d = (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
      bool res_s = (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
      if (src->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         if (res_d) {
            const struct fdl_layout *sl = &src->layout[0];
            const struct fdl_layout *dl = &dst->layout[0];
            struct advk_a2d_fmt zfmt = {
               .pfmt = PIPE_FORMAT_R32_FLOAT,
               .hw_fmt = FMT6_32_FLOAT,
               .swap = WZYX,
               .ifmt = R2D_FLOAT32,
               .out_type = OUTPUT_IFMT_2D_FLOAT,
            };
            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src->iova + fdl_surface_offset(sl, smip, s_slice),
               fdl_pitch(sl, smip), sw, sh, (enum a6xx_tile_mode)fdl_tile_mode(sl, smip), &zfmt,
               sx0, sy0, sx0 + (int32_t)w - 1, sy0 + (int32_t)h - 1,
               dst->iova + fdl_surface_offset(dl, dmip, d_slice),
               fdl_pitch(dl, dmip), (enum a6xx_tile_mode)fdl_tile_mode(dl, dmip), &zfmt,
               dx0, dy0, dx0 + w - 1, dy0 + h - 1,
               false, false,
               PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
               ROTATE_0, advk_a2d_ubwc_for(src, sl, 0, smip, s_slice),
               advk_a2d_ubwc_for(dst, dl, 0, dmip, d_slice),
               src_samples, false);
         }
         if (res_s) {
            const struct fdl_layout *sl = &src->layout[1];
            const struct fdl_layout *dl = &dst->layout[1];
            struct advk_a2d_fmt sfmt = advk_a2d_raw_copy_fmt(1);
            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src->iova + src->plane_offset[1] + fdl_surface_offset(sl, smip, s_slice),
               fdl_pitch(sl, smip), sw, sh, (enum a6xx_tile_mode)fdl_tile_mode(sl, smip), &sfmt,
               sx0, sy0, sx0 + (int32_t)w - 1, sy0 + (int32_t)h - 1,
               dst->iova + dst->plane_offset[1] + fdl_surface_offset(dl, dmip, d_slice),
               fdl_pitch(dl, dmip), (enum a6xx_tile_mode)fdl_tile_mode(dl, dmip), &sfmt,
               dx0, dy0, dx0 + w - 1, dy0 + h - 1,
               false, false,
               PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
               ROTATE_0, {}, {}, src_samples, false);
         }
         return;
      }

      const struct fdl_layout *sl = &src->layout[0];
      const struct fdl_layout *dl = &dst->layout[0];
      struct advk_a2d_fmt sfmt = {};
      struct advk_a2d_fmt dfmt = {};
      enum a6xx_a2d_pixel_op pop = PIXEL_OP_DISABLED;
      enum adreno_rb_blend_factor c_src = FACTOR_ZERO, c_dst = FACTOR_ZERO;
      enum adreno_rb_blend_factor a_src = FACTOR_ZERO, a_dst = FACTOR_ZERO;

      if (spfmt == PIPE_FORMAT_Z16_UNORM) {
         sfmt = advk_a2d_color_fmt(PIPE_FORMAT_R16_UNORM, (enum a6xx_tile_mode)sl->tile_mode, true, false);
         dfmt = advk_a2d_color_fmt(PIPE_FORMAT_R16_UNORM, (enum a6xx_tile_mode)dl->tile_mode, false, false);
      } else if (spfmt == PIPE_FORMAT_Z32_FLOAT) {
         sfmt = (struct advk_a2d_fmt){
            .pfmt = PIPE_FORMAT_R32_FLOAT, .hw_fmt = FMT6_32_FLOAT, .swap = WZYX,
            .ifmt = R2D_FLOAT32, .out_type = OUTPUT_IFMT_2D_FLOAT,
         };
         dfmt = sfmt;
      } else if (spfmt == PIPE_FORMAT_S8_UINT) {
         sfmt = advk_a2d_raw_copy_fmt(1);
         dfmt = sfmt;
      } else {
         /* Packed Z24_UNORM_S8_UINT / Z24X8_UNORM */
         sfmt = (struct advk_a2d_fmt){
            .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
            .hw_fmt = fdl_ubwc_enabled(sl, smip) ? FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8 : FMT6_8_8_8_8_UNORM,
            .swap = WZYX, .ifmt = R2D_UNORM8, .out_type = OUTPUT_IFMT_2D_FLOAT,
         };
         dfmt = sfmt;
         dfmt.hw_fmt = fdl_ubwc_enabled(dl, dmip) ? FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8 : FMT6_8_8_8_8_UNORM;
         if (spfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
            if (res_d && !res_s) {
               pop = PIXEL_OP_BLENDING;
               c_src = FACTOR_ONE;
               a_dst = FACTOR_ONE;
            } else if (!res_d && res_s) {
               pop = PIXEL_OP_BLENDING;
               c_dst = FACTOR_ONE;
               a_src = FACTOR_ONE;
            }
         }
      }
      advk_a2d_emit_copy_2d<CHIP>(
         cmd,
         src->iova + fdl_surface_offset(sl, smip, s_slice),
         fdl_pitch(sl, smip), sw, sh, (enum a6xx_tile_mode)fdl_tile_mode(sl, smip), &sfmt,
         sx0, sy0, sx0 + (int32_t)w - 1, sy0 + (int32_t)h - 1,
         dst->iova + fdl_surface_offset(dl, dmip, d_slice),
         fdl_pitch(dl, dmip), (enum a6xx_tile_mode)fdl_tile_mode(dl, dmip), &dfmt,
         dx0, dy0, dx0 + w - 1, dy0 + h - 1,
         false, false, pop, c_src, c_dst, a_src, a_dst,
         ROTATE_0, advk_a2d_ubwc_for(src, sl, 0, smip, s_slice),
         advk_a2d_ubwc_for(dst, dl, 0, dmip, d_slice),
         src_samples, false);
      return;
   }

   const struct fdl_layout *sl = &src->layout[0];
   const struct fdl_layout *dl = &dst->layout[0];
   struct advk_a2d_fmt sfmt =
      advk_a2d_color_fmt(spfmt, (enum a6xx_tile_mode)sl->tile_mode, true, sl->is_mutable);
   struct advk_a2d_fmt dfmt =
      advk_a2d_color_fmt(dpfmt, (enum a6xx_tile_mode)dl->tile_mode, false, dl->is_mutable);
   bool avg = (src_samples > MSAA_ONE) &&
              (resolve_mode == VK_RESOLVE_MODE_AVERAGE_BIT) &&
              !util_format_is_pure_integer(spfmt);

   advk_a2d_emit_copy_2d<CHIP>(
      cmd,
      src->iova + fdl_surface_offset(sl, smip, s_slice),
      fdl_pitch(sl, smip), sw, sh, (enum a6xx_tile_mode)fdl_tile_mode(sl, smip), &sfmt,
      sx0, sy0, sx0 + (int32_t)w - 1, sy0 + (int32_t)h - 1,
      dst->iova + fdl_surface_offset(dl, dmip, d_slice),
      fdl_pitch(dl, dmip), (enum a6xx_tile_mode)fdl_tile_mode(dl, dmip), &dfmt,
      dx0, dy0, dx0 + w - 1, dy0 + h - 1,
      false, false,
      PIXEL_OP_DISABLED, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO, FACTOR_ZERO,
      ROTATE_0, advk_a2d_ubwc_for(src, sl, 0, smip, s_slice),
      advk_a2d_ubwc_for(dst, dl, 0, dmip, d_slice),
      src_samples, avg);
}

template <chip CHIP>
static void
advk_a2d_resolve_iview_hw(struct advk_cmd_buffer *cmd,
                          struct advk_image_view *src_iview,
                          struct advk_image_view *dst_iview,
                          VkResolveModeFlagBits resolve_mode,
                          VkImageAspectFlags aspects,
                          const VkRect2D *rect,
                          uint32_t view_mask,
                          bool flush)
{
   if (!src_iview || !src_iview->image || !dst_iview || !dst_iview->image ||
       rect->extent.width == 0 || rect->extent.height == 0)
      return;
   if (flush)
      advk_a2d_flush_before<CHIP>(cmd);
   if (dst_iview->image->ubwc_needs_init && dst_iview->image->ubwc_enabled) {
      advk_init_ubwc_flag_buffer(cmd, dst_iview->image, 0, dst_iview->image->vk.array_layers);
      advk_cs_emit_event<CHIP>(&cmd->cs, advk_global_iova(cmd->device, seqno_dummy), FD_CACHE_INVALIDATE);
      advk_cs_emit_wfi(&cmd->cs);
      dst_iview->image->ubwc_needs_init = false;
   }
   auto do_layer = [&](uint32_t idx) {
      advk_a2d_resolve_slice<CHIP>(
         cmd,
         src_iview->image, src_iview->vk.format, src_iview->vk.base_mip_level,
         src_iview->vk.base_array_layer + idx, rect->offset.x, rect->offset.y,
         dst_iview->image, dst_iview->vk.format, dst_iview->vk.base_mip_level,
         dst_iview->vk.base_array_layer + idx, (uint32_t)rect->offset.x, (uint32_t)rect->offset.y,
         rect->extent.width, rect->extent.height, resolve_mode, aspects);
   };
   if (view_mask) {
      u_foreach_bit(v, view_mask)
         do_layer(v);
   } else {
      uint32_t layers = MIN2(src_iview->vk.layer_count, dst_iview->vk.layer_count);
      for (uint32_t s = 0; s < layers; s++)
         do_layer(s);
   }
   if (flush)
      advk_a2d_flush_after<CHIP>(cmd);
}

void
advk_a2d_resolve_iview(struct advk_cmd_buffer *cmd,
                       struct advk_image_view *src_iview,
                       struct advk_image_view *dst_iview,
                       VkResolveModeFlagBits resolve_mode,
                       VkImageAspectFlags aspects,
                       const VkRect2D *rect,
                       uint32_t view_mask,
                       bool flush)
{
   ADVK_CALLX(cmd->device, advk_a2d_resolve_iview_hw)(
      cmd, src_iview, dst_iview, resolve_mode, aspects, rect, view_mask, flush);
}

template <chip CHIP>
static void
advk_resolve_image_hw(struct advk_cmd_buffer *cmd,
                      const VkResolveImageInfo2 *info)
{
   VK_FROM_HANDLE(advk_image, src, info->srcImage);
   VK_FROM_HANDLE(advk_image, dst, info->dstImage);
   if (!src || !dst || info->regionCount == 0)
      return;

   advk_a2d_flush_before<CHIP>(cmd);
   if (dst->ubwc_needs_init && dst->ubwc_enabled) {
      advk_init_ubwc_flag_buffer(cmd, dst, 0, dst->vk.array_layers);
      advk_cs_emit_event<CHIP>(&cmd->cs, advk_global_iova(cmd->device, seqno_dummy), FD_CACHE_INVALIDATE);
      advk_cs_emit_wfi(&cmd->cs);
      dst->ubwc_needs_init = false;
   }

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageResolve2 *r = &info->pRegions[i];
      uint32_t layers = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);
      for (uint32_t lyr = 0; lyr < layers; lyr++) {
         advk_a2d_resolve_slice<CHIP>(
            cmd,
            src, src->vk.format, r->srcSubresource.mipLevel,
            r->srcSubresource.baseArrayLayer + lyr, r->srcOffset.x, r->srcOffset.y,
            dst, dst->vk.format, r->dstSubresource.mipLevel,
            r->dstSubresource.baseArrayLayer + lyr, (uint32_t)r->dstOffset.x, (uint32_t)r->dstOffset.y,
            r->extent.width, r->extent.height,
            VK_RESOLVE_MODE_AVERAGE_BIT, r->srcSubresource.aspectMask);
      }
   }

   advk_a2d_mark_written(cmd);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdResolveImage2(VkCommandBuffer commandBuffer,
                      const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   ADVK_CALLX(cmd->device, advk_resolve_image_hw)(cmd, pResolveImageInfo);
}
