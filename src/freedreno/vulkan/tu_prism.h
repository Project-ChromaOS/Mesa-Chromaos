/*
 * Copyright (C) 2026 Project ChromaOS Contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#ifndef TU_PRISM_H
#define TU_PRISM_H

#include "tu_common.h"
#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

struct tu_device;
struct tu_cmd_buffer;
struct tu_image;

/* Public-compatible ABI structs matching VK_CHROMA_prism (vk_chroma_prism.h) */
#define TU_PRISM_MAX_SESSIONS 8

typedef struct tu_prism_create_info {
   VkStructureType sType;
   const void     *pNext;
   uint32_t        mode;
   uint32_t        flags;
   VkExtent2D      maxSrcExtent;
   VkExtent2D      maxDstExtent;
   VkFormat        dstFormat;
} tu_prism_create_info;

typedef struct tu_prism_execute_info {
   VkStructureType sType;
   const void     *pNext;
   VkImageView     srcColorView;
   VkImageView     dstColorView;
   VkImageView     depthView;
   VkImageView     motionVectorView;
   VkImageView     hudlessView;
   VkExtent2D      srcExtent;
   VkExtent2D      dstExtent;
   float           jitterOffsetX;
   float           jitterOffsetY;
   float           mvScaleX;
   float           mvScaleY;
   float           sharpness;
   float           interpAlpha;
   uint32_t        flags;
   uint32_t        mode;
} tu_prism_execute_info;

typedef struct tu_prism_status {
   VkStructureType sType;
   void           *pNext;
   uint32_t        activeBackend; /* 0=GPU, 1=NPU-HVX, 2=NPU-HTP */
   uint32_t        npuConnected;
   uint64_t        framesExecuted;
   uint64_t        framesGenerated;
   uint64_t        historyResets;
   uint32_t        lastFlowUs;
} tu_prism_status;

struct tu_prism_pacer_item {
   struct tu_queue *queue;
   VkSwapchainKHR swapchain;
   uint32_t img_idx;
   VkSemaphore pres_sem;
   VkFence gpu_fence;
   uint32_t slot;
   uint32_t sub_idx;
   uint32_t total_subs;
   bool is_proxy;
   uint64_t target_ns;
   uint64_t seq;
};

struct tu_prism_state {
   mtx_t mtx;
   void *sessions[TU_PRISM_MAX_SESSIONS];
   uint64_t next_handle;
   bool auto_enabled;
   uint32_t auto_mode;
   uint32_t auto_fg;
   uint32_t auto_pace_mode; /* 0=off, 1=async thread (Wayland), 2=inline (default, X11/gamescope-safe) */
   bool use_npu;
   /* Track A+ depth sniffer: last depth attachment observed in CmdBeginRendering */
   VkImageView last_depth_view;
   VkExtent2D last_depth_extent;

   /* Global QueuePresentKHR / CreateSwapchainKHR Track A+ auto-intercept state */
   uint32_t auto_dst_w, auto_dst_h;
   uint64_t auto_session;
   uint32_t auto_src_w, auto_src_h;
   uint32_t auto_max_src_w, auto_max_src_h;
   uint32_t auto_out_w, auto_out_h;
   uint32_t auto_qf;
   float auto_sharpness;
   VkImage auto_src_img, auto_dst_img, auto_fg_img;
   VkDeviceMemory auto_src_mem, auto_dst_mem, auto_fg_mem;
   VkImageView auto_src_view, auto_dst_view, auto_fg_view;
   VkFormat auto_sc_format;
   VkCommandPool auto_pool;
   VkSemaphore auto_pres_sem[8];
   /* Double-buffered submit slots to eliminate per-frame synchronous CPU fence stalls */
   VkCommandBuffer auto_cmd[2];
   VkFence auto_fence[2];
   bool auto_fence_used[2];
   /* Up to 3 generated intermediate frames per real frame (FG 2x/3x/4x) */
   VkCommandBuffer auto_fg_cmd[2][3];
   VkFence auto_fg_fence[2][3];
   VkSemaphore auto_fg_sem_acq[2][3];
   VkSemaphore auto_fg_chain_sem[2][2];
   VkSemaphore auto_fg_dep_sem[2];
   bool auto_fg_fence_used[2][3];
   uint64_t auto_frames;
   uint64_t auto_fg_gen;
   uint64_t auto_fg_skip;
   uint64_t auto_last_real_ns;
   uint64_t auto_ema_dt_ns;
   uint64_t auto_dt_var_ns;
   uint64_t auto_last_pace_ns;
   uint64_t auto_last_sleep_ns;
   uint64_t auto_pace_cap_ns;
   uint64_t auto_pace_target_dt_ns;
   uint32_t auto_pace_cooldown;

   /* Async frame-pacing presenter thread (strict lock order: st->mtx -> pacer_mtx;
    * pacer thread never takes st->mtx). */
   pthread_t pacer_thread;
   bool pacer_started;
   bool pacer_stop;
   pthread_mutex_t pacer_mtx;
   pthread_cond_t pacer_cv;
   pthread_cond_t pacer_idle_cv;
   uint32_t pacer_head, pacer_tail, pacer_count;
   uint32_t pacer_slot_pending[2];
   bool pacer_busy;
   uint64_t pacer_next_seq, pacer_flush_seq;
   uint64_t pacer_last_ready_ns;
   uint64_t pacer_ema_gpu_dt_ns;
   uint64_t pacer_last_glass_ns;
   uint64_t pacer_glass_sum_ns;
   uint64_t pacer_glass_min_ns;
   uint64_t pacer_glass_max_ns;
   uint32_t pacer_glass_cnt;
   VkResult pacer_last_res;
   struct tu_prism_pacer_item pacer_ring[16];

   /* Cross-resolution swapchain proxy (unmodified app src WxH -> real dst WxH) */
   VkSwapchainKHR proxy_sc;
   uint32_t proxy_src_w, proxy_src_h;
   uint32_t proxy_dst_w, proxy_dst_h;
   uint32_t proxy_count;
   VkImage proxy_imgs[8];
   VkDeviceMemory proxy_mems[8];

   /* Track B direct game-hook bridge (amd_fidelityfx_framegeneration_dx12.dll shim):
    * slots: 0 = HUD-less color, 1 = motion vectors, 2 = depth, 3 = independent Alpha UI overlay */
   bool trackb_active;
   bool trackb_depth_inv;
   bool trackb_mv_in_px;
   bool trackb_mv_flip_y;
   bool trackb_reset_pending;
   bool trackb_logged_arm;
   struct tu_image *trackb_img[4];
   VkImageView trackb_view[4];
   struct tu_image *trackb_view_img[4];
   VkImageView trackb_stale_view[4];
   uint64_t trackb_seq[4];
   uint64_t trackb_last_frame;
   uint32_t trackb_mv_w, trackb_mv_h;
   uint32_t trackb_dep_w, trackb_dep_h;
   uint32_t trackb_hl_w, trackb_hl_h;
   uint32_t trackb_ui_w, trackb_ui_h;
};

void tu_prism_device_init(struct tu_device *device);
void tu_prism_device_finish(struct tu_device *device);

/* Explicit VK_CHROMA_prism entry points (queried via vkGetDeviceProcAddr) */
VKAPI_ATTR VkResult VKAPI_CALL
tu_CreatePrismSessionCHROMA(VkDevice _device,
                            const tu_prism_create_info *pCreateInfo,
                            uint64_t *pSession);

VKAPI_ATTR void VKAPI_CALL
tu_DestroyPrismSessionCHROMA(VkDevice _device,
                             uint64_t session);

VKAPI_ATTR void VKAPI_CALL
tu_CmdPrismExecuteCHROMA(VkCommandBuffer commandBuffer,
                         uint64_t session,
                         const tu_prism_execute_info *pInfo);

VKAPI_ATTR VkResult VKAPI_CALL
tu_GetPrismStatusCHROMA(VkDevice _device,
                        uint64_t session,
                        tu_prism_status *pStatus);

PFN_vkVoidFunction tu_prism_get_device_proc_addr(const char *pName);

void tu_prism_note_depth_pass(struct tu_cmd_buffer *cmd,
                              VkImageView depth_view,
                              VkExtent2D extent);

void tu_prism_trackb_tag(struct tu_cmd_buffer *cmd,
                         struct tu_image *src_image,
                         uint32_t tag);

void tu_prism_on_destroy_image(struct tu_device *device,
                               struct tu_image *image);

#ifdef __cplusplus
}
#endif

#endif /* TU_PRISM_H */
