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
advk_a2d_color_fmt(enum pipe_format pfmt, enum a6xx_tile_mode tile_mode)
{
   struct advk_a2d_fmt f = {};
   f.pfmt = pfmt;
   f.hw_fmt = fd6_color_format(pfmt, tile_mode);
   f.swap = fd6_color_swap(pfmt, tile_mode, false);
   f.srgb = util_format_is_srgb(pfmt);

   if (util_format_is_pure_uint(pfmt)) {
      f.out_type = OUTPUT_IFMT_2D_UINT;
      unsigned bits = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 0);
      f.ifmt = (bits <= 8) ? R2D_INT8 : (bits <= 16 ? R2D_INT16 : R2D_INT32);
      f.half = false;
   } else if (util_format_is_pure_sint(pfmt)) {
      f.out_type = OUTPUT_IFMT_2D_SINT;
      unsigned bits = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 0);
      f.ifmt = (bits <= 8) ? R2D_INT8 : (bits <= 16 ? R2D_INT16 : R2D_INT32);
      f.half = false;
   } else if (f.srgb) {
      f.out_type = OUTPUT_IFMT_2D_FLOAT;
      f.ifmt = R2D_UNORM8_SRGB;
      f.half = false;
   } else if (util_format_is_snorm(pfmt)) {
      f.out_type = OUTPUT_IFMT_2D_FLOAT;
      f.ifmt = R2D_SNORM8;
      f.half = false;
   } else if (util_format_is_float(pfmt)) {
      f.out_type = OUTPUT_IFMT_2D_FLOAT;
      unsigned bits = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 0);
      f.ifmt = (bits <= 16) ? R2D_FLOAT16 : R2D_FLOAT32;
      f.half = (bits <= 16);
   } else {
      f.out_type = OUTPUT_IFMT_2D_FLOAT;
      unsigned bits = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 0);
      f.ifmt = (bits <= 8) ? R2D_UNORM8 : R2D_FLOAT32;
      f.half = false;
   }
   return f;
}

template <chip CHIP>
static void
advk_a2d_flush_before(struct advk_cmd_buffer *cmd)
{
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CACHE_CLEAN);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_COLOR);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CACHE_INVALIDATE);
   advk_cs_emit_wfi(&cmd->cs);
}

template <chip CHIP>
static void
advk_a2d_flush_after(struct advk_cmd_buffer *cmd)
{
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   advk_cs_emit_wfi(&cmd->cs);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_COLOR);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CACHE_INVALIDATE);
   advk_cs_emit_wfi(&cmd->cs);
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
                      bool raw_copy)
{
   struct advk_cs *cs = &cmd->cs;

   (void)raw_copy;

   advk_cs_emit_marker<CHIP>(cs, RM6_BLIT2DSCALE, false);

   /* Setup A2D BLT control (GRAS + RB + SP + TPL1). */
   bool is_z24s8_dst = (dst_fmt->hw_fmt == FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8);
   advk_cs_emit_regs(cs,
      GRAS_A2D_BLT_CNTL(CHIP,
         .color_format = dst_fmt->hw_fmt,
         .is_src_yuv = is_z24s8_dst,
         .mask = 0xf,
         .ifmt = dst_fmt->ifmt,
      ),
      A6XX_RB_A2D_BLT_CNTL(
         .color_format = dst_fmt->hw_fmt,
         .is_src_yuv = is_z24s8_dst,
         .mask = 0xf,
         .ifmt = dst_fmt->ifmt,
      ),
      A6XX_RB_A2D_PIXEL_CNTL(),
      SP_A2D_OUTPUT_INFO(CHIP,
         .half_precision = dst_fmt->half,
         .ifmt_type = dst_fmt->out_type,
         .color_format = dst_fmt->hw_fmt,
         .srgb = dst_fmt->srgb,
         .mask = 0xf,
      ),
      TPL1_A2D_BLT_CNTL(CHIP,
         .raw_copy = false,
         .type = A6XX_TEX_2D,
      ),
      TPL1_A2D_WINDOW_OFFSET(CHIP, .x = 0, .y = 0),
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
         .srgb = src_fmt->srgb,
         .samples = MSAA_ONE,
         .filter = filter_linear,
         .unk20 = true,
         .unk22 = true,
      ),
      TPL1_A2D_SRC_TEXTURE_SIZE(CHIP,
         .width = src_w,
         .height = src_h,
      ),
      TPL1_A2D_SRC_TEXTURE_BASE(CHIP, .qword = src_va),
      TPL1_A2D_SRC_TEXTURE_PITCH(CHIP, .pitch = src_pitch),
      TPL1_A2D_SRC_TEXTURE_FLAG_BASE(CHIP, .qword = 0),
      TPL1_A2D_SRC_TEXTURE_FLAG_PITCH(CHIP, 0),
   );

   /* Destination surface setup. */
   advk_cs_emit_regs(cs,
      A6XX_RB_A2D_DEST_BUFFER_INFO(
         .color_format = dst_fmt->hw_fmt,
         .tile_mode = dst_tile,
         .color_swap = dst_fmt->swap,
         .srgb = dst_fmt->srgb,
         .samples = MSAA_ONE,
      ),
      A6XX_RB_A2D_DEST_BUFFER_BASE(.qword = dst_va),
      A6XX_RB_A2D_DEST_BUFFER_PITCH(dst_pitch),
      A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE(.qword = 0),
      A6XX_RB_A2D_DEST_FLAG_BUFFER_PITCH(0),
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
                       const uint32_t clear_dw[4])
{
   struct advk_cs *cs = &cmd->cs;

   advk_cs_emit_marker<CHIP>(cs, RM6_BLIT2DSCALE, false);

   advk_cs_emit_regs(cs,
      GRAS_A2D_BLT_CNTL(CHIP,
         .solid_color = true,
         .color_format = dst_fmt->hw_fmt,
         .mask = 0xf,
         .ifmt = dst_fmt->ifmt,
         .raster_mode = TYPE_TILED,
      ),
      A6XX_RB_A2D_BLT_CNTL(
         .solid_color = true,
         .color_format = dst_fmt->hw_fmt,
         .mask = 0xf,
         .ifmt = dst_fmt->ifmt,
         .raster_mode = TYPE_TILED,
      ),
      A6XX_RB_A2D_PIXEL_CNTL(),
      SP_A2D_OUTPUT_INFO(CHIP,
         .half_precision = dst_fmt->half,
         .ifmt_type = dst_fmt->out_type,
         .color_format = dst_fmt->hw_fmt,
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
         .srgb = dst_fmt->srgb,
         .samples = MSAA_ONE,
      ),
      A6XX_RB_A2D_DEST_BUFFER_BASE(.qword = dst_va),
      A6XX_RB_A2D_DEST_BUFFER_PITCH(dst_pitch),
      A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE(.qword = 0),
      A6XX_RB_A2D_DEST_FLAG_BUFFER_PITCH(0),
      RB_A2D_DEST_BUFFER_ARRAY_PITCH(CHIP, 0),
      A6XX_RB_A2D_CLEAR_COLOR_DW0(clear_dw[0]),
      A6XX_RB_A2D_CLEAR_COLOR_DW1(clear_dw[1]),
      A6XX_RB_A2D_CLEAR_COLOR_DW2(clear_dw[2]),
      A6XX_RB_A2D_CLEAR_COLOR_DW3(clear_dw[3]),
      GRAS_A2D_DEST_TL(CHIP, .x = dx0, .y = dy0),
      GRAS_A2D_DEST_BR(CHIP, .x = dx1, .y = dy1),
   );

   advk_cs_emit_pkt7(cs, CP_BLIT, 1);
   advk_cs_emit(cs, CP_BLIT_0_OP(BLIT_OP_SCALE));
}

/* Linear byte-exact 1D copy using A2D R8_UINT (works for arbitrary byte alignments!). */
template <chip CHIP>
static void
advk_a2d_copy_linear_bytes(struct advk_cmd_buffer *cmd,
                           uint64_t src_va,
                           uint64_t dst_va,
                           uint32_t bytes)
{
   if (bytes == 0)
      return;

   /* Fast path: 4-byte aligned -> CP_MEMCPY directly! */
   if ((src_va & 3) == 0 && (dst_va & 3) == 0 && (bytes & 3) == 0) {
      advk_cs_emit_pkt7(&cmd->cs, CP_MEMCPY, 5);
      advk_cs_emit(&cmd->cs, bytes >> 2);
      advk_cs_emit_qw(&cmd->cs, src_va);
      advk_cs_emit_qw(&cmd->cs, dst_va);
      advk_cs_emit_wfm(&cmd->cs);
      return;
   }

   /* General byte-accurate path via A2D R8_UINT (64B-aligned base + x shift). */
   struct advk_a2d_fmt r8 = advk_a2d_raw_copy_fmt(1);
   while (bytes > 0) {
      uint32_t src_off = (uint32_t)(src_va & 63u);
      uint32_t dst_off = (uint32_t)(dst_va & 63u);
      uint32_t max_w = 16384u - MAX2(src_off, dst_off);
      uint32_t chunk = MIN2(bytes, max_w);
      uint32_t src_pitch = align(src_off + chunk, 64u);
      uint32_t dst_pitch = align(dst_off + chunk, 64u);

      advk_a2d_emit_copy_2d<CHIP>(
         cmd,
         src_va & ~63ULL, src_pitch, src_off + chunk, 1, TILE6_LINEAR, &r8,
         (int32_t)src_off, 0, (int32_t)(src_off + chunk - 1), 0,
         dst_va & ~63ULL, dst_pitch, TILE6_LINEAR, &r8,
         dst_off, 0, dst_off + chunk - 1, 0,
         false, true);

      src_va += chunk;
      dst_va += chunk;
      bytes -= chunk;
   }
   advk_a2d_flush_after<CHIP>(cmd);
}

template <chip CHIP>
static void
advk_copy_buffer_to_image_hw(struct advk_cmd_buffer *cmd,
                             const VkCopyBufferToImageInfo2 *info)
{
   VK_FROM_HANDLE(advk_buffer, src, info->srcBuffer);
   VK_FROM_HANDLE(advk_image, dst, info->dstImage);
   const struct fdl_layout *l = &dst->layout[0];
   enum pipe_format pfmt = vk_format_to_pipe_format(dst->vk.format);
   uint32_t bw = util_format_get_blockwidth(pfmt);
   uint32_t bh = util_format_get_blockheight(pfmt);
   uint32_t cpp = util_format_get_blocksize(pfmt);
   bool is_z24s8 = (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || pfmt == PIPE_FORMAT_Z24X8_UNORM);
   struct advk_a2d_fmt buf_fmt = advk_a2d_raw_copy_fmt(cpp);
   struct advk_a2d_fmt img_fmt = buf_fmt;
   if (is_z24s8) {
      buf_fmt = {
         .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
         .hw_fmt = FMT6_8_8_8_8_UNORM,
         .swap = WZYX,
         .ifmt = R2D_UNORM8,
         .out_type = OUTPUT_IFMT_2D_FLOAT,
      };
      img_fmt = buf_fmt;
   }

   advk_a2d_flush_before<CHIP>(cmd);

   for (uint32_t r_idx = 0; r_idx < info->regionCount; r_idx++) {
      const VkBufferImageCopy2 *r = &info->pRegions[r_idx];
      uint32_t mip = r->imageSubresource.mipLevel;
      uint32_t w = DIV_ROUND_UP(r->imageExtent.width, bw);
      uint32_t h = DIV_ROUND_UP(r->imageExtent.height, bh);
      uint32_t dx = r->imageOffset.x / bw;
      uint32_t dy = r->imageOffset.y / bh;
      if (w == 0 || h == 0)
         continue;

      uint32_t buf_row_texels = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
      uint32_t buf_img_rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
      uint32_t buf_row_bytes = DIV_ROUND_UP(buf_row_texels, bw) * cpp;
      uint32_t copy_row_bytes = w * cpp;
      uint64_t buf_slice_bytes = (uint64_t)buf_row_bytes * DIV_ROUND_UP(buf_img_rows, bh);

      bool is_3d = (dst->vk.image_type == VK_IMAGE_TYPE_3D);
      uint32_t base_slice = is_3d ? (uint32_t)r->imageOffset.z : r->imageSubresource.baseArrayLayer;
      uint32_t slice_count = is_3d ? r->imageExtent.depth
                                   : vk_image_subresource_layer_count(&dst->vk, &r->imageSubresource);

      enum a6xx_tile_mode dst_tile = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
      uint32_t dst_pitch = fdl_pitch(l, mip);

      for (uint32_t s = 0; s < slice_count; s++) {
         uint64_t src_va = src->iova + r->bufferOffset + s * buf_slice_bytes;
         uint64_t dst_va = dst->iova + fdl_surface_offset(l, mip, base_slice + s);

         if ((src_va & 63) == 0 && (buf_row_bytes & 63) == 0) {
            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src_va, buf_row_bytes, w, h, TILE6_LINEAR, &buf_fmt,
               0, 0, (int32_t)(w - 1), (int32_t)(h - 1),
               dst_va, dst_pitch, dst_tile, &img_fmt,
               dx, dy, dx + w - 1, dy + h - 1,
               false, true);
         } else {
            /* Stage into a 64B-aligned linear strip in sub_cs, then A2D into image. */
            uint32_t aligned_pitch = align(copy_row_bytes, 64u);
            uint32_t total_bytes = aligned_pitch * h;
            struct advk_cs_alloc stage = {};
            if (advk_cs_alloc_data(&cmd->sub_cs, DIV_ROUND_UP(total_bytes, 4u), 16u, &stage) != VK_SUCCESS)
               return;

            for (uint32_t y = 0; y < h; y++) {
               advk_a2d_copy_linear_bytes<CHIP>(
                  cmd,
                  src_va + (uint64_t)y * buf_row_bytes,
                  stage.iova + (uint64_t)y * aligned_pitch,
                  copy_row_bytes);
            }
            advk_a2d_flush_before<CHIP>(cmd);

            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               stage.iova, aligned_pitch, w, h, TILE6_LINEAR, &buf_fmt,
               0, 0, (int32_t)(w - 1), (int32_t)(h - 1),
               dst_va, dst_pitch, dst_tile, &img_fmt,
               dx, dy, dx + w - 1, dy + h - 1,
               false, true);
         }
      }
   }

   advk_a2d_flush_after<CHIP>(cmd);
   cmd->need_cache_flush = true;
}

template <chip CHIP>
static void
advk_copy_image_to_buffer_hw(struct advk_cmd_buffer *cmd,
                             const VkCopyImageToBufferInfo2 *info)
{
   VK_FROM_HANDLE(advk_image, src, info->srcImage);
   VK_FROM_HANDLE(advk_buffer, dst, info->dstBuffer);
   const struct fdl_layout *l = &src->layout[0];
   enum pipe_format pfmt = vk_format_to_pipe_format(src->vk.format);
   uint32_t bw = util_format_get_blockwidth(pfmt);
   uint32_t bh = util_format_get_blockheight(pfmt);
   uint32_t cpp = util_format_get_blocksize(pfmt);
   bool is_z24s8 = (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || pfmt == PIPE_FORMAT_Z24X8_UNORM);
   struct advk_a2d_fmt buf_fmt = advk_a2d_raw_copy_fmt(cpp);
   struct advk_a2d_fmt img_fmt = buf_fmt;
   if (is_z24s8) {
      buf_fmt = {
         .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
         .hw_fmt = FMT6_8_8_8_8_UNORM,
         .swap = WZYX,
         .ifmt = R2D_UNORM8,
         .out_type = OUTPUT_IFMT_2D_FLOAT,
      };
      img_fmt = buf_fmt;
   }

   advk_a2d_flush_before<CHIP>(cmd);

   for (uint32_t r_idx = 0; r_idx < info->regionCount; r_idx++) {
      const VkBufferImageCopy2 *r = &info->pRegions[r_idx];
      uint32_t mip = r->imageSubresource.mipLevel;
      uint32_t w = DIV_ROUND_UP(r->imageExtent.width, bw);
      uint32_t h = DIV_ROUND_UP(r->imageExtent.height, bh);
      uint32_t sx = r->imageOffset.x / bw;
      uint32_t sy = r->imageOffset.y / bh;
      if (w == 0 || h == 0)
         continue;

      uint32_t buf_row_texels = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
      uint32_t buf_img_rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
      uint32_t buf_row_bytes = DIV_ROUND_UP(buf_row_texels, bw) * cpp;
      uint32_t copy_row_bytes = w * cpp;
      uint64_t buf_slice_bytes = (uint64_t)buf_row_bytes * DIV_ROUND_UP(buf_img_rows, bh);

      bool is_3d = (src->vk.image_type == VK_IMAGE_TYPE_3D);
      uint32_t base_slice = is_3d ? (uint32_t)r->imageOffset.z : r->imageSubresource.baseArrayLayer;
      uint32_t slice_count = is_3d ? r->imageExtent.depth
                                   : vk_image_subresource_layer_count(&src->vk, &r->imageSubresource);

      enum a6xx_tile_mode src_tile = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
      uint32_t src_pitch = fdl_pitch(l, mip);
      uint32_t src_w = DIV_ROUND_UP(u_minify(src->vk.extent.width, mip), bw);
      uint32_t src_h = DIV_ROUND_UP(u_minify(src->vk.extent.height, mip), bh);

      for (uint32_t s = 0; s < slice_count; s++) {
         uint64_t src_va = src->iova + fdl_surface_offset(l, mip, base_slice + s);
         uint64_t dst_va = dst->iova + r->bufferOffset + s * buf_slice_bytes;

         if ((dst_va & 63) == 0 && (buf_row_bytes & 63) == 0) {
            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src_va, src_pitch, src_w, src_h, src_tile, &img_fmt,
               (int32_t)sx, (int32_t)sy, (int32_t)(sx + w - 1), (int32_t)(sy + h - 1),
               dst_va, buf_row_bytes, TILE6_LINEAR, &buf_fmt,
               0, 0, w - 1, h - 1,
               false, true);
         } else {
            uint32_t aligned_pitch = align(copy_row_bytes, 64u);
            uint32_t total_bytes = aligned_pitch * h;
            struct advk_cs_alloc stage = {};
            if (advk_cs_alloc_data(&cmd->sub_cs, DIV_ROUND_UP(total_bytes, 4u), 16u, &stage) != VK_SUCCESS)
               return;

            advk_a2d_emit_copy_2d<CHIP>(
               cmd,
               src_va, src_pitch, src_w, src_h, src_tile, &img_fmt,
               (int32_t)sx, (int32_t)sy, (int32_t)(sx + w - 1), (int32_t)(sy + h - 1),
               stage.iova, aligned_pitch, TILE6_LINEAR, &buf_fmt,
               0, 0, w - 1, h - 1,
               false, true);
            advk_a2d_flush_after<CHIP>(cmd);

            for (uint32_t y = 0; y < h; y++) {
               advk_a2d_copy_linear_bytes<CHIP>(
                  cmd,
                  stage.iova + (uint64_t)y * aligned_pitch,
                  dst_va + (uint64_t)y * buf_row_bytes,
                  copy_row_bytes);
            }
         }
      }
   }

   advk_a2d_flush_after<CHIP>(cmd);
   cmd->need_cache_flush = true;
}

template <chip CHIP>
static void
advk_copy_image_hw(struct advk_cmd_buffer *cmd, const VkCopyImageInfo2 *info)
{
   VK_FROM_HANDLE(advk_image, src, info->srcImage);
   VK_FROM_HANDLE(advk_image, dst, info->dstImage);
   const struct fdl_layout *sl = &src->layout[0];
   const struct fdl_layout *dl = &dst->layout[0];
   enum pipe_format spfmt = vk_format_to_pipe_format(src->vk.format);
   uint32_t bw = util_format_get_blockwidth(spfmt);
   uint32_t bh = util_format_get_blockheight(spfmt);
   uint32_t cpp = util_format_get_blocksize(spfmt);
   struct advk_a2d_fmt cfmt = advk_a2d_raw_copy_fmt(cpp);

   advk_a2d_flush_before<CHIP>(cmd);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];
      uint32_t smip = r->srcSubresource.mipLevel;
      uint32_t dmip = r->dstSubresource.mipLevel;
      uint32_t w = DIV_ROUND_UP(r->extent.width, bw);
      uint32_t h = DIV_ROUND_UP(r->extent.height, bh);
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
      uint32_t sw = DIV_ROUND_UP(u_minify(src->vk.extent.width, smip), bw);
      uint32_t sh = DIV_ROUND_UP(u_minify(src->vk.extent.height, smip), bh);

      uint32_t sx = r->srcOffset.x / bw;
      uint32_t sy = r->srcOffset.y / bh;
      uint32_t dx = r->dstOffset.x / bw;
      uint32_t dy = r->dstOffset.y / bh;

      for (uint32_t s = 0; s < slices; s++) {
         advk_a2d_emit_copy_2d<CHIP>(
            cmd,
            src->iova + fdl_surface_offset(sl, smip, sbase + s),
            spitch, sw, sh, stile, &cfmt,
            (int32_t)sx, (int32_t)sy, (int32_t)(sx + w - 1), (int32_t)(sy + h - 1),
            dst->iova + fdl_surface_offset(dl, dmip, dbase + s),
            dpitch, dtile, &cfmt,
            dx, dy, dx + w - 1, dy + h - 1,
            false, true);
      }
   }

   advk_a2d_flush_after<CHIP>(cmd);
   cmd->need_cache_flush = true;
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

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageBlit2 *r = &info->pRegions[i];
      uint32_t smip = r->srcSubresource.mipLevel;
      uint32_t dmip = r->dstSubresource.mipLevel;
      enum a6xx_tile_mode stile = (enum a6xx_tile_mode)fdl_tile_mode(sl, smip);
      enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(dl, dmip);
      struct advk_a2d_fmt sfmt = advk_a2d_color_fmt(spfmt, stile);
      struct advk_a2d_fmt dfmt = advk_a2d_color_fmt(dpfmt, dtile);

      uint32_t sw = u_minify(src->vk.extent.width, smip);
      uint32_t sh = u_minify(src->vk.extent.height, smip);
      uint32_t layers = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);

      int32_t sx0 = r->srcOffsets[0].x;
      int32_t sy0 = r->srcOffsets[0].y;
      int32_t sx1 = MAX2(r->srcOffsets[1].x - 1, sx0);
      int32_t sy1 = MAX2(r->srcOffsets[1].y - 1, sy0);
      uint32_t dx0 = (uint32_t)MIN2(r->dstOffsets[0].x, r->dstOffsets[1].x);
      uint32_t dy0 = (uint32_t)MIN2(r->dstOffsets[0].y, r->dstOffsets[1].y);
      uint32_t dx1 = (uint32_t)MAX2(MAX2(r->dstOffsets[0].x, r->dstOffsets[1].x) - 1, (int32_t)dx0);
      uint32_t dy1 = (uint32_t)MAX2(MAX2(r->dstOffsets[0].y, r->dstOffsets[1].y) - 1, (int32_t)dy0);

      for (uint32_t lyr = 0; lyr < layers; lyr++) {
         advk_a2d_emit_copy_2d<CHIP>(
            cmd,
            src->iova + fdl_surface_offset(sl, smip, r->srcSubresource.baseArrayLayer + lyr),
            fdl_pitch(sl, smip), sw, sh, stile, &sfmt,
            sx0, sy0, sx1, sy1,
            dst->iova + fdl_surface_offset(dl, dmip, r->dstSubresource.baseArrayLayer + lyr),
            fdl_pitch(dl, dmip), dtile, &dfmt,
            dx0, dy0, dx1, dy1,
            linear, false);
      }
   }

   advk_a2d_flush_after<CHIP>(cmd);
   cmd->need_cache_flush = true;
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

   uint32_t clear_dw[4] = {};
   if (util_format_is_pure_integer(pfmt)) {
      memcpy(clear_dw, color->uint32, 16);
   } else if (util_format_is_float(pfmt)) {
      unsigned bits = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 0);
      if (bits <= 16) {
         for (int c = 0; c < 4; c++)
            clear_dw[c] = _mesa_float_to_half(color->float32[c]);
      } else {
         memcpy(clear_dw, color->float32, 16);
      }
   } else {
      /* UNORM8 / SNORM8 / SRGB8 clear values are 8-bit per channel in DW0..3 */
      for (int c = 0; c < 4; c++) {
         float v = CLAMP(color->float32[c], 0.0f, 1.0f);
         clear_dw[c] = (uint32_t)(v * 255.0f + 0.5f);
      }
   }

   advk_a2d_flush_before<CHIP>(cmd);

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
         struct advk_a2d_fmt dfmt = advk_a2d_color_fmt(pfmt, dtile);
         uint32_t dpitch = fdl_pitch(l, mip);

         for (uint32_t s = 0; s < slices; s++) {
            uint32_t slice = (img->vk.image_type == VK_IMAGE_TYPE_3D)
                                ? s
                                : (r->baseArrayLayer + s);
            advk_a2d_emit_clear_2d<CHIP>(
               cmd,
               img->iova + fdl_surface_offset(l, mip, slice),
               dpitch, dtile, &dfmt,
               0, 0, w - 1, h - 1, clear_dw);
         }
      }
   }

   advk_a2d_flush_after<CHIP>(cmd);
   cmd->need_cache_flush = true;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                           const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   ADVK_CALLX(cmd->device, advk_copy_buffer_to_image_hw)(cmd, pCopyBufferToImageInfo);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                           const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   ADVK_CALLX(cmd->device, advk_copy_image_to_buffer_hw)(cmd, pCopyImageToBufferInfo);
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
                              const VkRect2D *rect)
{
   if (!iview || !iview->image || rect->extent.width == 0 || rect->extent.height == 0)
      return;
   struct advk_image *img = iview->image;
   const struct fdl_layout *l = &img->layout[0];
   enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);
   uint32_t mip = iview->vk.base_mip_level;

   uint32_t clear_dw[4] = {};
   if (util_format_is_pure_integer(pfmt)) {
      memcpy(clear_dw, color->uint32, 16);
   } else if (util_format_is_float(pfmt)) {
      unsigned bits = util_format_get_component_bits(pfmt, UTIL_FORMAT_COLORSPACE_RGB, 0);
      if (bits <= 16) {
         for (int c = 0; c < 4; c++)
            clear_dw[c] = _mesa_float_to_half(color->float32[c]);
      } else {
         memcpy(clear_dw, color->float32, 16);
      }
   } else {
      for (int c = 0; c < 4; c++) {
         float v = CLAMP(color->float32[c], 0.0f, 1.0f);
         clear_dw[c] = (uint32_t)(v * 255.0f + 0.5f);
      }
   }

   enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
   struct advk_a2d_fmt dfmt = advk_a2d_color_fmt(pfmt, dtile);
   uint32_t dpitch = fdl_pitch(l, mip);

   advk_a2d_flush_before<CHIP>(cmd);
   for (uint32_t s = 0; s < iview->vk.layer_count; s++) {
      uint32_t slice = iview->vk.base_array_layer + s;
      advk_a2d_emit_clear_2d<CHIP>(
         cmd,
         img->iova + fdl_surface_offset(l, mip, slice),
         dpitch, dtile, &dfmt,
         (uint32_t)rect->offset.x, (uint32_t)rect->offset.y,
         (uint32_t)rect->offset.x + rect->extent.width - 1,
         (uint32_t)rect->offset.y + rect->extent.height - 1,
         clear_dw);
   }
   advk_a2d_flush_after<CHIP>(cmd);
}

void
advk_a2d_clear_color_iview(struct advk_cmd_buffer *cmd,
                           struct advk_image_view *iview,
                           const VkClearColorValue *color,
                           const VkRect2D *rect)
{
   ADVK_CALLX(cmd->device, advk_a2d_clear_color_iview_hw)(cmd, iview, color, rect);
}

template <chip CHIP>
static void
advk_a2d_clear_depth_iview_hw(struct advk_cmd_buffer *cmd,
                              struct advk_image_view *iview,
                              float depth,
                              uint32_t stencil,
                              bool clear_depth,
                              bool clear_stencil,
                              const VkRect2D *rect)
{
   if (!iview || !iview->image || rect->extent.width == 0 || rect->extent.height == 0)
      return;
   struct advk_image *img = iview->image;
   const struct fdl_layout *l = &img->layout[0];
   enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);
   uint32_t mip = iview->vk.base_mip_level;
   enum a6xx_tile_mode dtile = (enum a6xx_tile_mode)fdl_tile_mode(l, mip);
   uint32_t dpitch = fdl_pitch(l, mip);

   uint32_t clear_dw[4] = {};
   struct advk_a2d_fmt dfmt = {};
   dfmt.swap = WZYX;
   if (pfmt == PIPE_FORMAT_Z16_UNORM) {
      dfmt = advk_a2d_raw_copy_fmt(2);
      clear_dw[0] = (uint32_t)(CLAMP(depth, 0.0f, 1.0f) * 65535.0f + 0.5f);
   } else if (pfmt == PIPE_FORMAT_Z32_FLOAT) {
      dfmt = advk_a2d_raw_copy_fmt(4);
      clear_dw[0] = fui(depth);
   } else if (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || pfmt == PIPE_FORMAT_Z24X8_UNORM) {
      dfmt = {
         .pfmt = PIPE_FORMAT_R8G8B8A8_UNORM,
         .hw_fmt = FMT6_8_8_8_8_UNORM,
         .swap = WZYX,
         .ifmt = R2D_UNORM8,
         .out_type = OUTPUT_IFMT_2D_FLOAT,
      };
      uint32_t z24 = (uint32_t)(CLAMP(depth, 0.0f, 1.0f) * 16777215.0f + 0.5f);
      clear_dw[0] = z24 & 0xffu;
      clear_dw[1] = (z24 >> 8) & 0xffu;
      clear_dw[2] = (z24 >> 16) & 0xffu;
      clear_dw[3] = stencil & 0xffu;
   } else if (pfmt == PIPE_FORMAT_S8_UINT) {
      dfmt = advk_a2d_raw_copy_fmt(1);
      clear_dw[0] = stencil & 0xffu;
   } else {
      return;
   }
   (void)clear_depth;
   (void)clear_stencil;

   advk_a2d_flush_before<CHIP>(cmd);
   for (uint32_t s = 0; s < iview->vk.layer_count; s++) {
      uint32_t slice = iview->vk.base_array_layer + s;
      advk_a2d_emit_clear_2d<CHIP>(
         cmd,
         img->iova + fdl_surface_offset(l, mip, slice),
         dpitch, dtile, &dfmt,
         (uint32_t)rect->offset.x, (uint32_t)rect->offset.y,
         (uint32_t)rect->offset.x + rect->extent.width - 1,
         (uint32_t)rect->offset.y + rect->extent.height - 1,
         clear_dw);
   }
   advk_a2d_flush_after<CHIP>(cmd);
}

void
advk_a2d_clear_depth_iview(struct advk_cmd_buffer *cmd,
                           struct advk_image_view *iview,
                           float depth,
                           uint32_t stencil,
                           bool clear_depth,
                           bool clear_stencil,
                           const VkRect2D *rect)
{
   ADVK_CALLX(cmd->device, advk_a2d_clear_depth_iview_hw)(
      cmd, iview, depth, stencil, clear_depth, clear_stencil, rect);
}
