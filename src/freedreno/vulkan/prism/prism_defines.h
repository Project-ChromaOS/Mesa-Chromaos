/*
 * Copyright (C) 2026 Project ChromaOS Contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#ifndef TU_PRISM_DEFINES_H
#define TU_PRISM_DEFINES_H

#define PRISM_FLAG_USE_DEPTH      (1u << 0)
#define PRISM_FLAG_USE_MV         (1u << 1)
#define PRISM_FLAG_RESET_HISTORY  (1u << 2)
#define PRISM_FLAG_HUDLESS        (1u << 3)
#define PRISM_FLAG_MV_IN_PIXELS   (1u << 4)
#define PRISM_FLAG_USE_NPU        (1u << 5)
#define PRISM_FLAG_GENERATE_FRAME (1u << 6)
#define PRISM_FLAG_MV_FLIP_Y      (1u << 7)
#define PRISM_FLAG_ENHANCE        (1u << 8)
#define PRISM_FLAG_NN_SR          (1u << 9)
#define PRISM_FLAG_NN_ENH         (1u << 10)
#define PRISM_FLAG_NN_GI_SINGLE   (1u << 11)
#define PRISM_FLAG_DEPTH_INVERTED (1u << 12)
#define PRISM_FLAG_NN_SUBPIXEL_HR (1u << 13)
#define PRISM_FLAG_UI_OVERLAY     (1u << 14)
#define PRISM_FLAG_PREV_DEPTH     (1u << 15)

#ifdef __cplusplus
#include <stdint.h>
typedef uint32_t prism_u32;
#else
#define prism_u32 uint
#endif

struct prism_luma_args {
   prism_u32 dst_w;
   prism_u32 dst_h;
   float inv_dst_w;
   float inv_dst_h;
};

struct prism_flow_args {
   prism_u32 flow_w;
   prism_u32 flow_h;
   prism_u32 luma_w;
   prism_u32 luma_h;
   float inv_flow_w;
   float inv_flow_h;
   float inv_luma_w;
   float inv_luma_h;
   prism_u32 search_r;
   prism_u32 reset;
   prism_u32 level;   /* 0 = coarse half-res, 1 = fine full-res seeded by coarse + prev */
   prism_u32 pad0;
};

struct prism_tsr_args {
   prism_u32 src_w;
   prism_u32 src_h;
   prism_u32 dst_w;
   prism_u32 dst_h;
   float inv_src_w;
   float inv_src_h;
   float inv_dst_w;
   float inv_dst_h;
   float jitter_x;
   float jitter_y;
   float mv_scale_x;
   float mv_scale_y;
   float sharpness;
   prism_u32 flags;
   prism_u32 frame_idx;
   float enh_strength;
   float uv_scale_x;
   float uv_scale_y;
   prism_u32 drs_pad0;
   prism_u32 drs_pad1;
};

struct prism_fg_args {
   prism_u32 dst_w;
   prism_u32 dst_h;
   float inv_dst_w;
   float inv_dst_h;
   float alpha;
   float mv_scale_x;
   float mv_scale_y;
   prism_u32 flags;
   prism_u32 src_w;
   prism_u32 src_h;
   float inv_src_w;
   float inv_src_h;
   prism_u32 has_depth;
   prism_u32 flow_w;
   prism_u32 flow_h;
   prism_u32 pad0;
};

struct prism_conv_args {
   prism_u32 out_w;
   prism_u32 out_h;
   prism_u32 in_w;
   prism_u32 in_h;
   prism_u32 in_c_a;
   prism_u32 in_c_b;
   prism_u32 out_c;
   prism_u32 ksize;
   prism_u32 stride;
   prism_u32 act;
   prism_u32 w_off;
   prism_u32 b_off;
   prism_u32 upsample_a;
   prism_u32 add_res_b;
   prism_u32 pad0;
   prism_u32 pad1;
};

#endif /* TU_PRISM_DEFINES_H */
