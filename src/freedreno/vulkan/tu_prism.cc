/*
 * Copyright (C) 2026 Project ChromaOS Contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Built-in VK_CHROMA_prism implementation for ChromaVK (Adreno 830):
 *   - NS2-style aggressive Temporal Super-Resolution (360p->900p, 480p->1080p,
 *     540p->1080p, 720p->1440p) via fused Catmull-Rom + YCoCg variance clip +
 *     motion-compensated high-res history + RCAS sharpening.
 *   - Bidirectional Multi-Frame Generation (2x / 3x / 4x) with occlusion weighting
 *     and static HUD protection.
 *   - Cross-block 3x3 bilateral confidence-weighted optical flow smoother
 *     (cleans both GPU fallback flow and Hexagon V79 HVX NPU coarse flow).
 *   - Live async prismd NPU (Hexagon V79 4T HVX 128B) worker over /run/prismd.sock
 *     with triple-buffered luma readback, double-buffered flow upload, and
 *     zero-crash instant fallback to GPU prism_flow.comp if prismd dies.
 */

#include "tu_prism.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include "tu_cmd_buffer.h"
#include "tu_device.h"
#include "tu_entrypoints.h"
#include "tu_image.h"
#include "tu_queue.h"
#include "vk_common_entrypoints.h"
#include "vk_meta.h"
#include "wsi_common_private.h"
#include "prism/prism_defines.h"

extern "C" {
VKAPI_ATTR VkResult VKAPI_CALL
wsi_CreateSwapchainKHR(VkDevice _device,
                       const VkSwapchainCreateInfoKHR *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkSwapchainKHR *pSwapchain);
VKAPI_ATTR void VKAPI_CALL
wsi_DestroySwapchainKHR(VkDevice _device,
                        VkSwapchainKHR _swapchain,
                        const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
wsi_GetSwapchainImagesKHR(VkDevice device,
                          VkSwapchainKHR _swapchain,
                          uint32_t *pSwapchainImageCount,
                          VkImage *pSwapchainImages);
}

static const uint32_t prism_luma_spv[] = {
#include "prism/prism_luma.spv.h"
};
static const uint32_t prism_luma_ds_spv[] = {
#include "prism/prism_luma_ds.spv.h"
};
static const uint32_t prism_flow_spv[] = {
#include "prism/prism_flow.spv.h"
};
static const uint32_t prism_flow_smooth_spv[] = {
#include "prism/prism_flow_smooth.spv.h"
};
static const uint32_t prism_scd_spv[] = {
#include "prism/prism_scd.spv.h"
};
static const uint32_t prism_fg_dilate_spv[] = {
#include "prism/prism_fg_dilate.spv.h"
};
static const uint32_t prism_nn_in_spv[] = {
#include "prism/prism_nn_in.spv.h"
};
static const uint32_t prism_nn_in_temporal_spv[] = {
#include "prism/prism_nn_in_temporal.spv.h"
};
static const uint32_t prism_conv_spv[] = {
#include "prism/prism_conv.spv.h"
};
static const uint32_t prism_tsr_sr_spv[] = {
#include "prism/prism_tsr_sr.spv.h"
};
static const uint32_t prism_fg_warp_spv[] = {
#include "prism/prism_fg_warp.spv.h"
};
static const uint32_t prism_fg_inpaint_pyr_spv[] = {
#include "prism/prism_fg_inpaint_pyr.spv.h"
};
static const uint32_t prism_fg_inpaint_spv[] = {
#include "prism/prism_fg_inpaint.spv.h"
};
static const uint32_t prism_fg_ui_spv[] = {
#include "prism/prism_fg_ui.spv.h"
};
static const uint32_t prism_fg_flow_in_spv[] = {
#include "prism/prism_fg_flow_in.spv.h"
};
static const uint32_t prism_fg_synth_in_spv[] = {
#include "prism/prism_fg_synth_in.spv.h"
};
static const uint32_t prism_fg_neural_comp_spv[] = {
#include "prism/prism_fg_neural_comp.spv.h"
};

#define PRISM_IPC_MAGIC 0x5052534Du /* "PRSM" */

struct prism_ipc_req {
   uint32_t magic;
   uint32_t cmd;      /* 1=ping, 2=flow_y */
   uint32_t width;
   uint32_t height;
   uint32_t search_r;
   uint32_t flags;
};

struct prism_ipc_resp {
   uint32_t magic;
   int32_t  status;
   uint32_t dsp_us;
   uint32_t rtt_us;
   uint32_t flow_bytes;
   uint32_t conf_bytes;
};

struct tu_prism_img {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
   VkExtent2D extent;
   VkFormat format;
   uint32_t layers;
};

struct prism_nn_layer_meta {
   uint32_t out_c, in_c, k, stride;
   uint32_t w4_off, b4_off;
};

struct tu_prism_buf {
   VkBuffer buffer;
   VkDeviceMemory memory;
   void *mapped;
   VkDeviceSize size;
};

struct tu_prism_session {
   struct tu_device *device;
   uint64_t handle;
   uint32_t mode;
   uint32_t flags;
   uint32_t max_src_w, max_src_h;
   uint32_t max_dst_w, max_dst_h;
   uint32_t flow_w, flow_h;
   uint32_t half_w, half_h;
   uint32_t flow_cw, flow_ch;
   VkFormat dst_format;

   struct tu_prism_img luma[2];
   struct tu_prism_img luma_half[2];
   struct tu_prism_img depth_hist[2];
   struct tu_prism_img flow_coarse;
   struct tu_prism_img flow_raw;
   struct tu_prism_img flow_smooth;
   struct tu_prism_img flow_dilated;
   struct tu_prism_img scd_img;
   struct tu_prism_img fg_work;
   struct tu_prism_img fg_inpaint[4];
   struct tu_prism_buf fg_ind_buf;
   struct tu_prism_img npu_enh_img;
   struct tu_prism_img hi_hist[2];
   VkImageView fg_sr_hud_view;
   VkSampler linear_sampler;

   VkDescriptorSetLayout dsl_luma;
   VkPipelineLayout pl_luma;
   VkPipeline pipe_luma;

   VkDescriptorSetLayout dsl_luma_ds;
   VkPipelineLayout pl_luma_ds;
   VkPipeline pipe_luma_ds;

   VkDescriptorSetLayout dsl_flow;
   VkPipelineLayout pl_flow;
   VkPipeline pipe_flow;

   VkDescriptorSetLayout dsl_flow_smooth;
   VkPipelineLayout pl_flow_smooth;
   VkPipeline pipe_flow_smooth;

   VkDescriptorSetLayout dsl_scd;
   VkPipelineLayout pl_scd;
   VkPipeline pipe_scd;

   VkDescriptorSetLayout dsl_fg_dilate;
   VkPipelineLayout pl_fg_dilate;
   VkPipeline pipe_fg_dilate;

   VkDescriptorSetLayout dsl_tsr;
   VkPipelineLayout pl_tsr;
   VkPipeline pipe_tsr;

   VkDescriptorSetLayout dsl_fg;
   VkPipelineLayout pl_fg;
   VkPipeline pipe_fg;

   VkDescriptorSetLayout dsl_fg_pyr;
   VkPipelineLayout pl_fg_pyr;
   VkPipeline pipe_fg_pyr;

   VkDescriptorSetLayout dsl_fg_inpaint;
   VkPipelineLayout pl_fg_inpaint;
   VkPipeline pipe_fg_inpaint;

   VkDescriptorSetLayout dsl_fg_ui;
   VkPipelineLayout pl_fg_ui;
   VkPipeline pipe_fg_ui;

   bool fg_depth_valid[2];
   bool luma_half_valid[2];
   bool scd_valid;
   bool fg_dilated_valid;
   uint64_t fg_dilated_frame;
   VkImageView fg_dilated_mv_view;

   VkDescriptorSetLayout dsl_nn_in;
   VkPipelineLayout pl_nn_in;
   VkPipeline pipe_nn_in;

   VkDescriptorSetLayout dsl_nn_in_temporal;
   VkPipelineLayout pl_nn_in_temporal;
   VkPipeline pipe_nn_in_temporal;

   VkDescriptorSetLayout dsl_conv;
   VkPipelineLayout pl_conv;
   VkPipeline pipe_conv;

   VkDescriptorSetLayout dsl_fg_flow_in;
   VkPipelineLayout pl_fg_flow_in;
   VkPipeline pipe_fg_flow_in;

   VkDescriptorSetLayout dsl_fg_synth_in;
   VkPipelineLayout pl_fg_synth_in;
   VkPipeline pipe_fg_synth_in;

   VkDescriptorSetLayout dsl_fg_neural_comp;
   VkPipelineLayout pl_fg_neural_comp;
   VkPipeline pipe_fg_neural_comp;

   /* PRISM-SR-UNet v2..v8 (PRSN v8: 12ch 2x2 HR-SubPixel Temporal SR) */
   bool nn_sr_ready;
   uint32_t nn_ver, nn_layers;
   uint32_t nn_pw, nn_ph;
   struct tu_prism_buf nn_weights;
   struct prism_nn_layer_meta nn_meta[32];
   struct tu_prism_img nn_lr0;
   struct tu_prism_img nn_s0;
   struct tu_prism_img nn_s1a;
   struct tu_prism_img nn_s1b;
   struct tu_prism_img nn_ba;
   struct tu_prism_img nn_bb;
   struct tu_prism_img nn_s3a;
   struct tu_prism_img nn_s3b;
   struct tu_prism_img nn_l4a;
   struct tu_prism_img nn_l4b;
   struct tu_prism_img nn_u0;
   struct tu_prism_img nn_res;

   /* PRISM-FG K2 (PRFG v1: Route F3 Dual-Mode 2x/3x/4x Neural MFG, 9L FlowHead + 11L SynthHead) */
   bool fg_nn_ready;
   bool fg_nn_flow_valid;
   bool fg_nn_flow_init;
   uint64_t fg_nn_flow_frame;
   uint32_t fg_sw, fg_sh, fg_fw, fg_fh;
   struct tu_prism_buf fg_nn_weights;
   struct prism_nn_layer_meta fg_nn_meta[20];
   struct tu_prism_img fg_fl_in, fg_fl_s0, fg_fl_s1a, fg_fl_s1b, fg_fl_s2a, fg_fl_s2b, fg_fl_s3a, fg_fl_s3b, fg_fl_u0, fg_fl_out;
   struct tu_prism_img fg_sy_in, fg_sy_s0, fg_sy_s1a, fg_sy_s1b, fg_sy_s2a, fg_sy_s2b, fg_sy_s3a, fg_sy_s3b, fg_sy_u0a, fg_sy_u0b, fg_sy_out;

   /* Async NPU (prismd) staging rings & worker thread */
   struct tu_prism_buf npu_luma_buf[3];
   struct tu_prism_buf npu_flow_buf[2];
   struct tu_prism_buf npu_enh_buf[2];
   uint8_t *npu_y_cpu;
   int16_t *npu_mv_tmp;
   uint8_t *npu_cf_tmp;
   uint8_t *npu_enh_tmp;

   mtx_t npu_mtx;
   cnd_t npu_cv;
   thrd_t npu_thread;
   bool npu_thread_started;
   bool npu_enabled;
   bool npu_stop;
   bool npu_busy;
   bool npu_flow_ready;
   bool npu_enh_ready;
   bool npu_enh_is_nn;
   bool npu_has_nn_enh;
   bool npu_job_want_flow;
   bool npu_job_want_enh;
   int npu_fd;
   int npu_flow_active;
   int npu_enh_active;
   uint64_t npu_seq;
   uint32_t npu_retry_cd;
   uint32_t npu_job_w, npu_job_h, npu_job_fw, npu_job_fh, npu_job_reset;
   int npu_job_slot;
   bool npu_luma_coherent;
   uint32_t last_enh_us;

   uint32_t ping;
   uint64_t frames_exec;
   uint64_t frames_gen;
   uint64_t resets;
   bool history_valid;
   uint32_t active_backend; /* 0=GPU, 1=NPU-HVX */
   uint32_t last_flow_us;
};

static inline uint8_t
prism_f16_to_u8(uint16_t h)
{
   uint32_t sign = (h >> 15) & 1u;
   uint32_t exp  = (h >> 10) & 0x1fu;
   uint32_t mant = h & 0x3ffu;
   if (sign || exp == 0)
      return 0;
   float f;
   if (exp == 31) {
      f = 1.0f;
   } else {
      uint32_t bits = ((exp + 112u) << 23) | (mant << 13);
      memcpy(&f, &bits, sizeof(f));
   }
   int v = (int)(f * 255.0f + 0.5f);
   if (v < 0) return 0;
   if (v > 255) return 255;
   return (uint8_t)v;
}

static inline uint16_t
prism_f32_to_f16(float f)
{
   uint32_t x;
   memcpy(&x, &f, sizeof(x));
   uint32_t sign = (x >> 16) & 0x8000u;
   int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
   uint32_t mant = x & 0x7fffffu;
   if (exp <= 0)
      return (uint16_t)sign;
   if (exp >= 31)
      return (uint16_t)(sign | 0x7bffu);
   return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static uint32_t
find_mem_type(struct tu_device *device, uint32_t type_bits,
              VkMemoryPropertyFlags want, VkMemoryPropertyFlags fallback)
{
   for (uint32_t i = 0; i < device->physical_device->memory.type_count; i++) {
      if ((type_bits & (1u << i)) &&
          (device->physical_device->memory.types[i] & want) == want)
         return i;
   }
   for (uint32_t i = 0; i < device->physical_device->memory.type_count; i++) {
      if ((type_bits & (1u << i)) &&
          (device->physical_device->memory.types[i] & fallback) == fallback)
         return i;
   }
   for (uint32_t i = 0; i < device->physical_device->memory.type_count; i++) {
      if (type_bits & (1u << i))
         return i;
   }
   return 0;
}

static VkResult
prism_create_img_array(struct tu_device *device, uint32_t w, uint32_t h,
                       uint32_t layers, VkFormat fmt, VkImageUsageFlags usage,
                       struct tu_prism_img *out)
{
   memset(out, 0, sizeof(*out));
   VkDevice dev = tu_device_to_handle(device);
   bool is_arr = (layers > 1u) || (fmt == VK_FORMAT_R16G16B16A16_SFLOAT && layers == 1u);

   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = { w, h, 1 },
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkResult res = tu_CreateImage(dev, &ici, NULL, &out->image);
   if (res != VK_SUCCESS)
      return res;

   VkMemoryRequirements mr;
   vk_common_GetImageMemoryRequirements(dev, out->image, &mr);

   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem_type(device, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   res = tu_AllocateMemory(dev, &mai, NULL, &out->memory);
   if (res != VK_SUCCESS) {
      tu_DestroyImage(dev, out->image, NULL);
      out->image = VK_NULL_HANDLE;
      return res;
   }

   res = vk_common_BindImageMemory(dev, out->image, out->memory, 0);
   if (res != VK_SUCCESS) {
      tu_FreeMemory(dev, out->memory, NULL);
      tu_DestroyImage(dev, out->image, NULL);
      memset(out, 0, sizeof(*out));
      return res;
   }

   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = out->image,
      .viewType = is_arr ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = fmt,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = 1,
         .baseArrayLayer = 0,
         .layerCount = layers,
      },
   };
   res = tu_CreateImageView(dev, &ivci, NULL, &out->view);
   if (res != VK_SUCCESS) {
      tu_FreeMemory(dev, out->memory, NULL);
      tu_DestroyImage(dev, out->image, NULL);
      memset(out, 0, sizeof(*out));
      return res;
   }

   out->extent = { w, h };
   out->format = fmt;
   out->layers = layers;
   return VK_SUCCESS;
}

static VkResult
prism_create_img(struct tu_device *device, uint32_t w, uint32_t h,
                 VkFormat fmt, VkImageUsageFlags usage,
                 struct tu_prism_img *out)
{
   memset(out, 0, sizeof(*out));
   VkDevice dev = tu_device_to_handle(device);

   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = { w, h, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkResult res = tu_CreateImage(dev, &ici, NULL, &out->image);
   if (res != VK_SUCCESS)
      return res;

   VkMemoryRequirements mr;
   vk_common_GetImageMemoryRequirements(dev, out->image, &mr);

   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem_type(device, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   res = tu_AllocateMemory(dev, &mai, NULL, &out->memory);
   if (res != VK_SUCCESS) {
      tu_DestroyImage(dev, out->image, NULL);
      out->image = VK_NULL_HANDLE;
      return res;
   }

   res = vk_common_BindImageMemory(dev, out->image, out->memory, 0);
   if (res != VK_SUCCESS) {
      tu_FreeMemory(dev, out->memory, NULL);
      tu_DestroyImage(dev, out->image, NULL);
      memset(out, 0, sizeof(*out));
      return res;
   }

   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = out->image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = fmt,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = 1,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
   };
   res = tu_CreateImageView(dev, &ivci, NULL, &out->view);
   if (res != VK_SUCCESS) {
      tu_FreeMemory(dev, out->memory, NULL);
      tu_DestroyImage(dev, out->image, NULL);
      memset(out, 0, sizeof(*out));
      return res;
   }

   out->extent = { w, h };
   out->format = fmt;
   out->layers = 1;
   return VK_SUCCESS;
}

static void
prism_destroy_img(struct tu_device *device, struct tu_prism_img *img)
{
   VkDevice dev = tu_device_to_handle(device);
   if (img->view)
      tu_DestroyImageView(dev, img->view, NULL);
   if (img->image)
      tu_DestroyImage(dev, img->image, NULL);
   if (img->memory)
      tu_FreeMemory(dev, img->memory, NULL);
   memset(img, 0, sizeof(*img));
}

static VkResult
prism_create_host_buf(struct tu_device *device, VkDeviceSize size,
                      VkBufferUsageFlags usage, bool prefer_cached,
                      bool *out_coherent, struct tu_prism_buf *out)
{
   memset(out, 0, sizeof(*out));
   VkDevice dev = tu_device_to_handle(device);
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkResult res = tu_CreateBuffer(dev, &bci, NULL, &out->buffer);
   if (res != VK_SUCCESS)
      return res;

   VkMemoryRequirements mr;
   device->vk.dispatch_table.GetBufferMemoryRequirements(dev, out->buffer, &mr);

   VkMemoryPropertyFlags want = prefer_cached
      ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
      : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VkMemoryPropertyFlags fb = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t mt = find_mem_type(device, mr.memoryTypeBits, want, fb);
   if (out_coherent)
      *out_coherent = (device->physical_device->memory.types[mt] & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = mt,
   };
   res = tu_AllocateMemory(dev, &mai, NULL, &out->memory);
   if (res != VK_SUCCESS) {
      tu_DestroyBuffer(dev, out->buffer, NULL);
      memset(out, 0, sizeof(*out));
      return res;
   }

   res = device->vk.dispatch_table.BindBufferMemory(dev, out->buffer, out->memory, 0);
   if (res == VK_SUCCESS)
      res = device->vk.dispatch_table.MapMemory(dev, out->memory, 0, size, 0, &out->mapped);
   if (res != VK_SUCCESS) {
      tu_FreeMemory(dev, out->memory, NULL);
      tu_DestroyBuffer(dev, out->buffer, NULL);
      memset(out, 0, sizeof(*out));
      return res;
   }
   out->size = size;
   return VK_SUCCESS;
}

static VkResult
prism_create_device_buf(struct tu_device *device, VkDeviceSize size,
                        VkBufferUsageFlags usage, struct tu_prism_buf *out)
{
   memset(out, 0, sizeof(*out));
   VkDevice dev = tu_device_to_handle(device);
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkResult res = tu_CreateBuffer(dev, &bci, NULL, &out->buffer);
   if (res != VK_SUCCESS)
      return res;

   VkMemoryRequirements mr;
   device->vk.dispatch_table.GetBufferMemoryRequirements(dev, out->buffer, &mr);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem_type(device, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   res = tu_AllocateMemory(dev, &mai, NULL, &out->memory);
   if (res != VK_SUCCESS) {
      tu_DestroyBuffer(dev, out->buffer, NULL);
      memset(out, 0, sizeof(*out));
      return res;
   }
   res = device->vk.dispatch_table.BindBufferMemory(dev, out->buffer, out->memory, 0);
   if (res != VK_SUCCESS) {
      tu_FreeMemory(dev, out->memory, NULL);
      tu_DestroyBuffer(dev, out->buffer, NULL);
      memset(out, 0, sizeof(*out));
      return res;
   }
   out->size = size;
   return VK_SUCCESS;
}

static void
prism_destroy_buf(struct tu_device *device, struct tu_prism_buf *b)
{
   VkDevice dev = tu_device_to_handle(device);
   if (b->mapped && b->memory)
      device->vk.dispatch_table.UnmapMemory(dev, b->memory);
   if (b->buffer)
      tu_DestroyBuffer(dev, b->buffer, NULL);
   if (b->memory)
      tu_FreeMemory(dev, b->memory, NULL);
   memset(b, 0, sizeof(*b));
}

static VkResult
prism_build_compute_pipe(struct tu_device *device,
                         const char *name,
                         const VkDescriptorSetLayoutBinding *bindings,
                         uint32_t binding_count,
                         const uint32_t *spv,
                         uint32_t spv_bytes,
                         uint32_t pc_bytes,
                         VkDescriptorSetLayout *out_dsl,
                         VkPipelineLayout *out_pl,
                         VkPipeline *out_pipe)
{
   size_t key_len = strlen(name);
   VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = binding_count,
      .pBindings = bindings,
   };
   VkResult res = vk_meta_create_descriptor_set_layout(&device->vk, &device->meta,
                                                       &dsl_ci, name, key_len,
                                                       out_dsl);
   if (res != VK_SUCCESS)
      return res;

   VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = pc_bytes,
   };
   VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = out_dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pc_range,
   };
   res = vk_meta_create_pipeline_layout(&device->vk, &device->meta,
                                        &pl_ci, name, key_len, out_pl);
   if (res != VK_SUCCESS)
      return res;

   VkPipeline cached = vk_meta_lookup_pipeline(&device->meta, name, key_len);
   if (cached != VK_NULL_HANDLE) {
      *out_pipe = cached;
      return VK_SUCCESS;
   }

   VkShaderModuleCreateInfo sm_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_bytes,
      .pCode = spv,
   };
   VkComputePipelineCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &sm_ci,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *out_pl,
   };
   return vk_meta_create_compute_pipeline(&device->vk, &device->meta,
                                          &cp_ci, name, key_len, out_pipe);
}

static void
prism_arr_barrier(struct tu_device *device, VkCommandBuffer cmd_buf, VkImage img,
                  uint32_t layers, VkImageLayout old_l, VkImageLayout new_l,
                  VkAccessFlags2 src_acc, VkAccessFlags2 dst_acc,
                  VkPipelineStageFlags2 src_st, VkPipelineStageFlags2 dst_st)
{
   VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_st,
      .srcAccessMask = src_acc,
      .dstStageMask = dst_st,
      .dstAccessMask = dst_acc,
      .oldLayout = old_l,
      .newLayout = new_l,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = 1,
         .baseArrayLayer = 0,
         .layerCount = layers,
      },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   device->vk.dispatch_table.CmdPipelineBarrier2(cmd_buf, &dep);
}

static FILE *
prism_open_model_file(const char *path, char *resolved, size_t rsz)
{
   FILE *fp = fopen(path, "rb");
   if (fp) {
      snprintf(resolved, rsz, "%s", path);
      return fp;
   }
   /* Inside Steam Linux Runtime (pressure-vessel / srt-bwrap), host /usr is at /run/host/usr */
   if (strncmp(path, "/usr/", 5) == 0) {
      snprintf(resolved, rsz, "/run/host%s", path);
      fp = fopen(resolved, "rb");
      if (fp)
         return fp;
   }
   /* Also check $HOME/.local/share/chromaos/prism/<basename> (1:1 visible inside containers) */
   const char *home = getenv("HOME");
   const char *base = strrchr(path, '/');
   if (home && *home && base && base[1]) {
      snprintf(resolved, rsz, "%s/.local/share/chromaos/prism/%s", home, base + 1);
      fp = fopen(resolved, "rb");
      if (fp)
         return fp;
   }
   return NULL;
}

static bool
prism_load_sr_unet_v2(struct tu_device *device, struct tu_prism_session *s)
{
   const char *path = getenv("PRISM_SR_MODEL");
   char resolved[512] = "";
   FILE *fp = NULL;
   if (path && *path) {
      fp = prism_open_model_file(path, resolved, sizeof(resolved));
      if (fp)
         path = resolved;
   } else {
      static const char *const kDefaultModels[] = {
         "/usr/share/chromaos/prism/prism_k2_temporal_sr_fp16.bin",
         "/var/tmp/prismd/prism_k2_temporal_sr_fp16.bin",
         "/usr/share/chromaos/prism/prism_k2_flash_fp16.bin",
         "/var/tmp/prismd/prism_k2_flash_fp16.bin",
         "/usr/share/chromaos/prism/prism_k2_pro_600k_fp16.bin",
         "/var/tmp/prismd/prism_k2_pro_600k_fp16.bin",
         "/usr/share/chromaos/prism/prism_k1_flash_fp16.bin",
         "/var/tmp/prismd/prism_k1_flash_fp16.bin",
         "/usr/share/chromaos/prism/prism_dlss5_multi_400k_fp16.bin",
         "/var/tmp/prismd/prism_dlss5_multi_400k_fp16.bin",
         "/var/tmp/prismd/prism_sr_unet_v2_fp16.bin",
      };
      for (size_t i = 0; i < sizeof(kDefaultModels) / sizeof(kDefaultModels[0]); i++) {
         fp = prism_open_model_file(kDefaultModels[i], resolved, sizeof(resolved));
         if (fp) {
            path = resolved;
            break;
         }
      }
   }
   if (!fp) {
      fprintf(stderr, "[ChromaVK PRISM] SR-UNet model not found: %s\n", path ? path : "(default)");
      return false;
   }
   uint8_t hdr[16];
   if (fread(hdr, 1, 16, fp) != 16 || memcmp(hdr, "PRSN", 4) != 0) {
      fclose(fp);
      return false;
   }
   uint32_t ver = 0, nl = 0, tot_f16 = 0;
   memcpy(&ver, hdr + 4, 4);
   memcpy(&nl, hdr + 8, 4);
   memcpy(&tot_f16, hdr + 12, 4);
   if (ver != 2u && ver != 3u && ver != 4u && ver != 5u && ver != 6u && ver != 7u && ver != 8u) {
      fclose(fp);
      return false;
   }
   if ((ver == 2u && nl != 11u) || (ver == 3u && nl != 27u) ||
       (ver == 4u && nl != 16u) || (ver == 5u && nl != 15u) ||
       (ver == 6u && nl != 19u) || (ver == 7u && nl != 16u) ||
       (ver == 8u && nl != 16u) ||
       nl > 32u || tot_f16 == 0u || tot_f16 > 32u * 1024u * 1024u) {
      fclose(fp);
      return false;
   }
   uint32_t raw_meta[32][6];
   if (fread(raw_meta, sizeof(uint32_t), (size_t)nl * 6u, fp) != (size_t)nl * 6u) {
      fclose(fp);
      return false;
   }
   uint16_t *raw_f16 = (uint16_t *)malloc((size_t)tot_f16 * 2u);
   if (!raw_f16 || fread(raw_f16, 2, tot_f16, fp) != tot_f16) {
      free(raw_f16);
      fclose(fp);
      return false;
   }
   fclose(fp);

   /* Compute packed f16vec4 count: [ol][il][ki][4] + bias [ol] per layer */
   size_t total_vec4 = 0;
   for (uint32_t i = 0; i < nl; i++) {
      uint32_t oc = raw_meta[i][0], ic = raw_meta[i][1], k = raw_meta[i][2];
      uint32_t ol = (oc + 3u) >> 2;
      uint32_t il = (ic + 3u) >> 2;
      total_vec4 += (size_t)ol * k * k * il * 4u + ol;
   }
   VkDeviceSize ssbo_bytes = (VkDeviceSize)total_vec4 * 8u;
   bool w_coh = true;
   if (prism_create_host_buf(device, ssbo_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             true, &w_coh, &s->nn_weights) != VK_SUCCESS) {
      free(raw_f16);
      return false;
   }

   uint16_t *dst = (uint16_t *)s->nn_weights.mapped;
   memset(dst, 0, (size_t)ssbo_bytes);
   uint32_t cur_v4 = 0;
   for (uint32_t i = 0; i < nl; i++) {
      uint32_t oc_n = raw_meta[i][0], ic_n = raw_meta[i][1];
      uint32_t k = raw_meta[i][2], st = raw_meta[i][3];
      uint32_t w_off = raw_meta[i][4], b_off = raw_meta[i][5];
      uint32_t ol_n = (oc_n + 3u) >> 2;
      uint32_t il_n = (ic_n + 3u) >> 2;
      uint32_t kk = k * k;

      /* Packed layout: [ol][il][ki][4] f16vec4 for sequential inner reads */
      s->nn_meta[i] = { oc_n, ic_n, k, st, cur_v4, 0u };
      for (uint32_t ol = 0; ol < ol_n; ol++) {
         for (uint32_t il = 0; il < il_n; il++) {
            for (uint32_t ki = 0; ki < kk; ki++) {
               uint32_t ky = ki / k, kx = ki % k;
               for (uint32_t m = 0; m < 4u; m++) {
                  uint32_t oc = (ol << 2) + m;
                  uint16_t *d4 = dst + (size_t)cur_v4 * 4u;
                  if (oc < oc_n) {
                     for (uint32_t c = 0; c < 4u; c++) {
                        uint32_t ic = (il << 2) + c;
                        if (ic < ic_n) {
                           d4[c] = raw_f16[w_off + ((oc * ic_n + ic) * k + ky) * k + kx];
                        }
                     }
                  }
                  cur_v4++;
               }
            }
         }
      }
      s->nn_meta[i].b4_off = cur_v4;
      for (uint32_t ol = 0; ol < ol_n; ol++) {
         uint16_t *d4 = dst + (size_t)cur_v4 * 4u;
         for (uint32_t m = 0; m < 4u; m++) {
            uint32_t oc = (ol << 2) + m;
            if (oc < oc_n)
               d4[m] = raw_f16[b_off + oc];
         }
         cur_v4++;
      }
   }
   if (!w_coh) {
      VkMappedMemoryRange rng = {
         .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
         .memory = s->nn_weights.memory,
         .offset = 0,
         .size = VK_WHOLE_SIZE,
      };
      device->vk.dispatch_table.FlushMappedMemoryRanges(tu_device_to_handle(device), 1, &rng);
   }
   free(raw_f16);
   s->nn_ver = ver;
   s->nn_layers = nl;
   fprintf(stderr, "[ChromaVK PRISM] Loaded PRSN v%u (%u layers): %s (%u f16vec4, %.2f MB packed SSBO, coh=%d)\n",
           ver, nl, path, cur_v4, (float)ssbo_bytes / (1024.0f * 1024.0f), w_coh ? 1 : 0);
   return true;
}

static bool
prism_load_fg_k2(struct tu_device *device, struct tu_prism_session *s)
{
   const char *path = getenv("PRISM_FG_MODEL");
   char resolved[512] = "";
   FILE *fp = NULL;
   if (path && *path) {
      fp = prism_open_model_file(path, resolved, sizeof(resolved));
      if (fp)
         path = resolved;
   } else {
      static const char *const kDefaultFgModels[] = {
         "/usr/share/chromaos/prism/prism_fg_k2_fp16.bin",
         "/var/tmp/prismd/prism_fg_k2_fp16.bin",
      };
      for (size_t i = 0; i < sizeof(kDefaultFgModels) / sizeof(kDefaultFgModels[0]); i++) {
         fp = prism_open_model_file(kDefaultFgModels[i], resolved, sizeof(resolved));
         if (fp) {
            path = resolved;
            break;
         }
      }
   }
   if (!fp)
      return false;

   uint8_t hdr[20];
   if (fread(hdr, 1, 20, fp) != 20 || memcmp(hdr, "PRFG", 4) != 0) {
      fclose(fp);
      return false;
   }
   uint32_t ver = 0, nf = 0, ns = 0, tot_f16 = 0;
   memcpy(&ver, hdr + 4, 4);
   memcpy(&nf, hdr + 8, 4);
   memcpy(&ns, hdr + 12, 4);
   memcpy(&tot_f16, hdr + 16, 4);
   uint32_t nl = nf + ns;
   if (ver != 1u || nf != 9u || ns != 11u || nl != 20u || tot_f16 == 0u || tot_f16 > 8u * 1024u * 1024u) {
      fclose(fp);
      return false;
   }

   uint32_t raw_meta[20][6];
   if (fread(raw_meta, sizeof(uint32_t), (size_t)nl * 6u, fp) != (size_t)nl * 6u) {
      fclose(fp);
      return false;
   }
   uint16_t *raw_f16 = (uint16_t *)malloc((size_t)tot_f16 * 2u);
   if (!raw_f16 || fread(raw_f16, 2, tot_f16, fp) != tot_f16) {
      free(raw_f16);
      fclose(fp);
      return false;
   }
   fclose(fp);

   size_t total_vec4 = 0;
   for (uint32_t i = 0; i < nl; i++) {
      uint32_t oc = raw_meta[i][0], ic = raw_meta[i][1], k = raw_meta[i][2];
      uint32_t ol = (oc + 3u) >> 2;
      uint32_t il = (ic + 3u) >> 2;
      total_vec4 += (size_t)ol * k * k * il * 4u + ol;
   }
   VkDeviceSize ssbo_bytes = (VkDeviceSize)total_vec4 * 8u;
   bool w_coh = true;
   if (prism_create_host_buf(device, ssbo_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             true, &w_coh, &s->fg_nn_weights) != VK_SUCCESS) {
      free(raw_f16);
      return false;
   }

   uint16_t *dst = (uint16_t *)s->fg_nn_weights.mapped;
   memset(dst, 0, (size_t)ssbo_bytes);
   uint32_t cur_v4 = 0;
   for (uint32_t i = 0; i < nl; i++) {
      uint32_t oc_n = raw_meta[i][0], ic_n = raw_meta[i][1];
      uint32_t k = raw_meta[i][2], st = raw_meta[i][3];
      uint32_t w_off = raw_meta[i][4], b_off = raw_meta[i][5];
      uint32_t ol_n = (oc_n + 3u) >> 2;
      uint32_t il_n = (ic_n + 3u) >> 2;
      uint32_t kk = k * k;
      s->fg_nn_meta[i] = { oc_n, ic_n, k, st, cur_v4, 0u };
      for (uint32_t ol = 0; ol < ol_n; ol++) {
         for (uint32_t il = 0; il < il_n; il++) {
            for (uint32_t ki = 0; ki < kk; ki++) {
               uint32_t ky = ki / k, kx = ki % k;
               for (uint32_t m = 0; m < 4u; m++) {
                  uint32_t oc = (ol << 2) + m;
                  uint16_t *d4 = dst + (size_t)cur_v4 * 4u;
                  if (oc < oc_n) {
                     for (uint32_t c = 0; c < 4u; c++) {
                        uint32_t ic = (il << 2) + c;
                        if (ic < ic_n)
                           d4[c] = raw_f16[w_off + ((oc * ic_n + ic) * k + ky) * k + kx];
                     }
                  }
                  cur_v4++;
               }
            }
         }
      }
      s->fg_nn_meta[i].b4_off = cur_v4;
      for (uint32_t ol = 0; ol < ol_n; ol++) {
         uint16_t *d4 = dst + (size_t)cur_v4 * 4u;
         for (uint32_t m = 0; m < 4u; m++) {
            uint32_t oc = (ol << 2) + m;
            if (oc < oc_n)
               d4[m] = raw_f16[b_off + oc];
         }
         cur_v4++;
      }
   }
   if (!w_coh) {
      VkMappedMemoryRange rng = {
         .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
         .memory = s->fg_nn_weights.memory,
         .offset = 0,
         .size = VK_WHOLE_SIZE,
      };
      device->vk.dispatch_table.FlushMappedMemoryRanges(tu_device_to_handle(device), 1, &rng);
   }
   free(raw_f16);
   fprintf(stderr, "[ChromaVK PRISM] Loaded PRFG v%u (%u+%uL): %s (%u f16vec4, %.2f MB packed SSBO, coh=%d)\n",
           ver, nf, ns, path, cur_v4, (float)ssbo_bytes / (1024.0f * 1024.0f), w_coh ? 1 : 0);
   return true;
}

static void
prism_img_barrier(struct tu_device *device, VkCommandBuffer cmd_buf, VkImage img,
                  VkImageLayout old_l, VkImageLayout new_l,
                  VkAccessFlags2 src_acc, VkAccessFlags2 dst_acc,
                  VkPipelineStageFlags2 src_st, VkPipelineStageFlags2 dst_st)
{
   VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_st,
      .srcAccessMask = src_acc,
      .dstStageMask = dst_st,
      .dstAccessMask = dst_acc,
      .oldLayout = old_l,
      .newLayout = new_l,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = 1,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   device->vk.dispatch_table.CmdPipelineBarrier2(cmd_buf, &dep);
}

static int
prism_write_full(int fd, const void *buf, size_t n)
{
   const uint8_t *p = (const uint8_t *)buf;
   while (n > 0) {
      ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
      if (w <= 0)
         return -1;
      p += w;
      n -= (size_t)w;
   }
   return 0;
}

static int
prism_read_full(int fd, void *buf, size_t n)
{
   uint8_t *p = (uint8_t *)buf;
   while (n > 0) {
      ssize_t r = recv(fd, p, n, 0);
      if (r <= 0)
         return -1;
      p += r;
      n -= (size_t)r;
   }
   return 0;
}

static int
prism_try_connect_npud(void)
{
   int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
   if (fd < 0)
      return -1;
   struct timeval tv = { .tv_sec = 0, .tv_usec = 200000 }; /* 200 ms safety timeout */
   setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
   setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
   struct sockaddr_un sun;
   memset(&sun, 0, sizeof(sun));
   sun.sun_family = AF_UNIX;
   const char *path = getenv("PRISMD_SOCKET");
   if (!path || !*path)
      path = "/run/prismd.sock";
   snprintf(sun.sun_path, sizeof(sun.sun_path), "%s", path);
   if (connect(fd, (struct sockaddr *)&sun, sizeof(sun)) < 0) {
      close(fd);
      return -1;
   }
   return fd;
}

static int
prism_npu_worker(void *arg)
{
   struct tu_prism_session *s = (struct tu_prism_session *)arg;
   for (;;) {
      mtx_lock(&s->npu_mtx);
      while (!s->npu_busy && !s->npu_stop)
         cnd_wait(&s->npu_cv, &s->npu_mtx);
      if (s->npu_stop) {
         mtx_unlock(&s->npu_mtx);
         break;
      }
      int fd = s->npu_fd;
      uint32_t w = s->npu_job_w;
      uint32_t h = s->npu_job_h;
      uint32_t fw = s->npu_job_fw;
      uint32_t fh = s->npu_job_fh;
      uint32_t reset = s->npu_job_reset;
      int rslot = s->npu_job_slot;
      bool need_inval = !s->npu_luma_coherent;
      bool want_flow = s->npu_job_want_flow;
      bool want_enh = s->npu_job_want_enh;
      int widx = s->npu_flow_active ^ 1;
      int eidx = s->npu_enh_active ^ 1;
      mtx_unlock(&s->npu_mtx);

      bool ok = false;
      bool flow_ok = false;
      bool enh_ok = false;
      uint32_t dsp_us = 0;
      uint32_t enh_us = 0;
      uint32_t ds = 1u;
      uint32_t nw = w, nh = h;
      while (nw > 1280u || nh > 720u) {
         ds *= 2u;
         nw = (w / ds) & ~7u;
         nh = (h / ds) & ~7u;
      }
      uint32_t bw = nw / 8u, bh = nh / 8u;
      size_t y_sz = (size_t)nw * (size_t)nh;
      size_t mv_bytes = (size_t)bw * (size_t)bh * 4u;
      size_t cf_bytes = (size_t)bw * (size_t)bh;

      if (fd >= 0 && nw >= 128u && nh >= 24u && bw > 0 && bh > 0 &&
          rslot >= 0 && rslot < 3 && s->npu_luma_buf[rslot].mapped && s->npu_y_cpu) {
         if (need_inval && s->device) {
            VkMappedMemoryRange rng = {
               .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
               .memory = s->npu_luma_buf[rslot].memory,
               .offset = 0,
               .size = VK_WHOLE_SIZE,
            };
            s->device->vk.dispatch_table.InvalidateMappedMemoryRanges(
               tu_device_to_handle(s->device), 1, &rng);
         }
         const uint16_t *hptr = (const uint16_t *)s->npu_luma_buf[rslot].mapped;
         if (ds == 1u) {
            for (size_t i = 0; i < y_sz; i++)
               s->npu_y_cpu[i] = prism_f16_to_u8(hptr[i]);
         } else {
            uint32_t step = ds;
            for (uint32_t ny = 0; ny < nh; ++ny) {
               uint32_t sy0 = ny * step;
               for (uint32_t nx = 0; nx < nw; ++nx) {
                  uint32_t sx0 = nx * step;
                  uint32_t sum = 0;
                  for (uint32_t dy = 0; dy < step; ++dy) {
                     const uint16_t *row = hptr + (size_t)(sy0 + dy) * w + sx0;
                     for (uint32_t dx = 0; dx < step; ++dx)
                        sum += prism_f16_to_u8(row[dx]);
                  }
                  s->npu_y_cpu[(size_t)ny * nw + nx] = (uint8_t)(sum / (step * step));
               }
            }
         }

         ok = true;
         if (want_flow && s->npu_mv_tmp && s->npu_cf_tmp) {
            struct prism_ipc_req req = {
               .magic = PRISM_IPC_MAGIC,
               .cmd = 2,
               .width = nw,
               .height = nh,
               .search_r = 8,
               .flags = reset ? 1u : 0u,
            };
            struct prism_ipc_resp resp;
            if (prism_write_full(fd, &req, sizeof(req)) == 0 &&
                prism_write_full(fd, s->npu_y_cpu, y_sz) == 0 &&
                prism_read_full(fd, &resp, sizeof(resp)) == 0 &&
                resp.magic == PRISM_IPC_MAGIC && resp.status == 0 &&
                resp.flow_bytes == mv_bytes && resp.conf_bytes == cf_bytes &&
                prism_read_full(fd, s->npu_mv_tmp, mv_bytes) == 0 &&
                prism_read_full(fd, s->npu_cf_tmp, cf_bytes) == 0) {
               uint16_t *dst = (uint16_t *)s->npu_flow_buf[widx].mapped;
               float inv_w = 1.0f / (float)nw;
               float inv_h = 1.0f / (float)nh;
               for (uint32_t by = 0; by < fh; ++by) {
                  uint32_t sy = (ds == 1u) ? ((by < bh) ? by : (bh - 1u)) : ((by * bh) / fh);
                  for (uint32_t bx = 0; bx < fw; ++bx) {
                     uint32_t sx = (ds == 1u) ? ((bx < bw) ? bx : (bw - 1u)) : ((bx * bw) / fw);
                     uint32_t sb = sy * bw + sx;
                     int16_t qx = s->npu_mv_tmp[sb * 2u + 0u];
                     int16_t qy = s->npu_mv_tmp[sb * 2u + 1u];
                     float mv_u = ((float)qx * (1.0f / 16.0f)) * inv_w;
                     float mv_v = ((float)qy * (1.0f / 16.0f)) * inv_h;
                     float conf = (float)s->npu_cf_tmp[sb] * (1.0f / 255.0f);
                     float stat = (abs(qx) <= 4 && abs(qy) <= 4 && conf > 0.72f) ? 1.0f : 0.0f;
                     uint32_t di = (by * fw + bx) * 4u;
                     dst[di + 0u] = prism_f32_to_f16(mv_u);
                     dst[di + 1u] = prism_f32_to_f16(mv_v);
                     dst[di + 2u] = prism_f32_to_f16(conf);
                     dst[di + 3u] = prism_f32_to_f16(stat);
                  }
               }
               dsp_us = resp.dsp_us;
               flow_ok = true;
            } else {
               ok = false;
            }
         }
         if (ok && want_enh && s->npu_enh_tmp) {
            bool use_nn_cmd = s->npu_has_nn_enh;
            uint32_t ecmd = use_nn_cmd ? 4u : 3u;
            struct prism_ipc_req ereq = {
               .magic = PRISM_IPC_MAGIC,
               .cmd = ecmd,
               .width = nw,
               .height = nh,
               .search_r = 0,
               .flags = 0,
            };
            struct prism_ipc_resp eresp;
            size_t ebytes = (size_t)bw * (size_t)bh * 4u;
            if (prism_write_full(fd, &ereq, sizeof(ereq)) == 0 &&
                prism_write_full(fd, s->npu_y_cpu, y_sz) == 0 &&
                prism_read_full(fd, &eresp, sizeof(eresp)) == 0 &&
                eresp.magic == PRISM_IPC_MAGIC && eresp.status == 0 &&
                eresp.flow_bytes == ebytes &&
                prism_read_full(fd, s->npu_enh_tmp, ebytes) == 0) {
               uint8_t *edst = (uint8_t *)s->npu_enh_buf[eidx].mapped;
               for (uint32_t by = 0; by < fh; ++by) {
                  uint32_t sy = (ds == 1u) ? ((by < bh) ? by : (bh - 1u)) : ((by * bh) / fh);
                  for (uint32_t bx = 0; bx < fw; ++bx) {
                     uint32_t sx = (ds == 1u) ? ((bx < bw) ? bx : (bw - 1u)) : ((bx * bw) / fw);
                     uint32_t sb = (sy * bw + sx) * 4u;
                     uint32_t di = (by * fw + bx) * 4u;
                     edst[di + 0u] = s->npu_enh_tmp[sb + 0u];
                     edst[di + 1u] = s->npu_enh_tmp[sb + 1u];
                     edst[di + 2u] = s->npu_enh_tmp[sb + 2u];
                     edst[di + 3u] = s->npu_enh_tmp[sb + 3u];
                  }
               }
               enh_us = eresp.dsp_us;
               s->npu_enh_is_nn = use_nn_cmd;
               enh_ok = true;
            } else {
               if (use_nn_cmd)
                  s->npu_has_nn_enh = false;
               ok = false;
            }
         }
      }

      mtx_lock(&s->npu_mtx);
      if (ok) {
         if (flow_ok) {
            s->npu_flow_active = widx;
            s->npu_flow_ready = true;
            s->last_flow_us = dsp_us;
         }
         if (enh_ok) {
            s->npu_enh_active = eidx;
            s->npu_enh_ready = true;
            s->last_enh_us = enh_us;
         }
         if (flow_ok || enh_ok)
            s->active_backend = 1u;
      } else {
         /* prismd died or timed out -> seamless instant GPU fallback */
         if (s->npu_fd == fd && fd >= 0) {
            close(s->npu_fd);
            s->npu_fd = -1;
         }
         s->npu_flow_ready = false;
         s->npu_enh_ready = false;
         s->active_backend = 0u;
         s->npu_retry_cd = 120u;
      }
      s->npu_busy = false;
      mtx_unlock(&s->npu_mtx);
   }
   return 0;
}

static void
prism_session_destroy_locked(struct tu_device *device, struct tu_prism_session *s)
{
   if (s->npu_thread_started) {
      mtx_lock(&s->npu_mtx);
      s->npu_stop = true;
      cnd_signal(&s->npu_cv);
      mtx_unlock(&s->npu_mtx);
      thrd_join(s->npu_thread, NULL);
   }
   if (s->npu_fd >= 0) {
      close(s->npu_fd);
      s->npu_fd = -1;
   }
   for (int i = 0; i < 3; i++)
      prism_destroy_buf(device, &s->npu_luma_buf[i]);
   for (int i = 0; i < 2; i++)
      prism_destroy_buf(device, &s->npu_flow_buf[i]);
   for (int i = 0; i < 2; i++)
      prism_destroy_buf(device, &s->npu_enh_buf[i]);
   free(s->npu_y_cpu);
   free(s->npu_mv_tmp);
   free(s->npu_cf_tmp);
   free(s->npu_enh_tmp);
   cnd_destroy(&s->npu_cv);
   mtx_destroy(&s->npu_mtx);

   prism_destroy_img(device, &s->luma[0]);
   prism_destroy_img(device, &s->luma[1]);
   prism_destroy_img(device, &s->luma_half[0]);
   prism_destroy_img(device, &s->luma_half[1]);
   prism_destroy_img(device, &s->depth_hist[0]);
   prism_destroy_img(device, &s->depth_hist[1]);
   prism_destroy_img(device, &s->flow_coarse);
   prism_destroy_img(device, &s->flow_raw);
   prism_destroy_img(device, &s->flow_smooth);
   prism_destroy_img(device, &s->flow_dilated);
   prism_destroy_img(device, &s->scd_img);
   prism_destroy_img(device, &s->fg_work);
   for (int i = 0; i < 4; i++)
      prism_destroy_img(device, &s->fg_inpaint[i]);
   prism_destroy_buf(device, &s->fg_ind_buf);
   prism_destroy_img(device, &s->npu_enh_img);
   prism_destroy_img(device, &s->hi_hist[0]);
   prism_destroy_img(device, &s->hi_hist[1]);
   prism_destroy_img(device, &s->nn_lr0);
   prism_destroy_img(device, &s->nn_s0);
   prism_destroy_img(device, &s->nn_s1a);
   prism_destroy_img(device, &s->nn_s1b);
   prism_destroy_img(device, &s->nn_ba);
   prism_destroy_img(device, &s->nn_bb);
   prism_destroy_img(device, &s->nn_s3a);
   prism_destroy_img(device, &s->nn_s3b);
   prism_destroy_img(device, &s->nn_l4a);
   prism_destroy_img(device, &s->nn_l4b);
   prism_destroy_img(device, &s->nn_u0);
   prism_destroy_img(device, &s->nn_res);
   prism_destroy_buf(device, &s->nn_weights);
   prism_destroy_img(device, &s->fg_fl_in);
   prism_destroy_img(device, &s->fg_fl_s0);
   prism_destroy_img(device, &s->fg_fl_s1a);
   prism_destroy_img(device, &s->fg_fl_s1b);
   prism_destroy_img(device, &s->fg_fl_s2a);
   prism_destroy_img(device, &s->fg_fl_s2b);
   prism_destroy_img(device, &s->fg_fl_s3a);
   prism_destroy_img(device, &s->fg_fl_s3b);
   prism_destroy_img(device, &s->fg_fl_u0);
   prism_destroy_img(device, &s->fg_fl_out);
   prism_destroy_img(device, &s->fg_sy_in);
   prism_destroy_img(device, &s->fg_sy_s0);
   prism_destroy_img(device, &s->fg_sy_s1a);
   prism_destroy_img(device, &s->fg_sy_s1b);
   prism_destroy_img(device, &s->fg_sy_s2a);
   prism_destroy_img(device, &s->fg_sy_s2b);
   prism_destroy_img(device, &s->fg_sy_s3a);
   prism_destroy_img(device, &s->fg_sy_s3b);
   prism_destroy_img(device, &s->fg_sy_u0a);
   prism_destroy_img(device, &s->fg_sy_u0b);
   prism_destroy_img(device, &s->fg_sy_out);
   prism_destroy_buf(device, &s->fg_nn_weights);
   /* Samplers / layouts / pipelines are cached & freed by device->meta */
   free(s);
}

static uint64_t
prism_mono_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void *
prism_pacer_thread_main(void *arg)
{
   struct tu_device *device = (struct tu_device *)arg;
   struct tu_prism_state *st = &device->prism;
   VkDevice dev = tu_device_to_handle(device);

   pthread_mutex_lock(&st->pacer_mtx);
   for (;;) {
      while (st->pacer_count == 0 && !st->pacer_stop) {
         st->pacer_busy = false;
         pthread_cond_broadcast(&st->pacer_idle_cv);
         pthread_cond_wait(&st->pacer_cv, &st->pacer_mtx);
      }
      if (st->pacer_stop && st->pacer_count == 0) {
         st->pacer_busy = false;
         pthread_cond_broadcast(&st->pacer_idle_cv);
         break;
      }

      struct tu_prism_pacer_item item = st->pacer_ring[st->pacer_head];
      st->pacer_head = (st->pacer_head + 1u) & 15u;
      st->pacer_count--;
      bool flush_now = (item.seq <= st->pacer_flush_seq) || st->pacer_stop;
      uint32_t queued_behind = st->pacer_count;
      st->pacer_busy = true;
      pthread_mutex_unlock(&st->pacer_mtx);

      /* Step 1: Wait for the GPU fence FIRST so pres_sem is already signaled when we
       * start the display pacing interval. Eliminates 20-30ms GPU-queue clumping! */
      if (item.gpu_fence != VK_NULL_HANDLE) {
         device->vk.dispatch_table.WaitForFences(dev, 1, &item.gpu_fence, VK_TRUE, 150000000ULL);
      }

      uint64_t ready_ns = prism_mono_ns();
      if (item.sub_idx == 0u) {
         if (st->pacer_last_ready_ns > 0ULL) {
            uint64_t gdt = ready_ns - st->pacer_last_ready_ns;
            if (gdt >= 8000000ULL && gdt <= 80000000ULL) {
               if (st->pacer_ema_gpu_dt_ns == 0ULL)
                  st->pacer_ema_gpu_dt_ns = gdt;
               else
                  st->pacer_ema_gpu_dt_ns = (st->pacer_ema_gpu_dt_ns * 3ULL + gdt) / 4ULL;
            }
         }
         st->pacer_last_ready_ns = ready_ns;
      }

      /* Step 2: Space EVERY presented frame evenly on the display glass using true GPU cadence */
      uint32_t subs = item.total_subs ? item.total_subs : 2u;
      uint64_t ema_dt = st->pacer_ema_gpu_dt_ns ? st->pacer_ema_gpu_dt_ns : 25000000ULL;
      uint64_t step_ns = ema_dt / (uint64_t)subs;
      if (step_ns < 4500000ULL)  step_ns = 4500000ULL;
      if (step_ns > 25000000ULL) step_ns = 25000000ULL;

      /* Gently compress step if > 1 full real frame is queued so latency stays bounded
       * without introducing visible cadence hitches */
      if (queued_behind >= subs * 2u) {
         step_ns = (step_ns * 80ULL) / 100ULL;
      } else if (queued_behind >= subs) {
         step_ns = (step_ns * 92ULL) / 100ULL;
      }

      if (!flush_now && st->pacer_last_glass_ns > 0ULL) {
         uint64_t target = st->pacer_last_glass_ns + step_ns;
         uint64_t max_target = ready_ns + step_ns;
         if (target > max_target) target = max_target;
         if (target > ready_ns + 250000ULL) {
            struct timespec ts;
            ts.tv_sec = (time_t)(target / 1000000000ULL);
            ts.tv_nsec = (long)(target % 1000000000ULL);
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
         }
      }

      VkPresentInfoKHR pi = {
         .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
         .waitSemaphoreCount = 1u,
         .pWaitSemaphores = &item.pres_sem,
         .swapchainCount = 1u,
         .pSwapchains = &item.swapchain,
         .pImageIndices = &item.img_idx,
      };
      VkResult res = wsi_common_queue_present(device->physical_device->vk.wsi_device,
                                              &item.queue->vk, &pi);

      uint64_t glass_now = prism_mono_ns();
      uint64_t glass_dt = (st->pacer_last_glass_ns > 0ULL && glass_now > st->pacer_last_glass_ns)
                             ? (glass_now - st->pacer_last_glass_ns)
                             : 0ULL;
      st->pacer_last_glass_ns = glass_now;

      pthread_mutex_lock(&st->pacer_mtx);
      if (glass_dt > 0ULL && glass_dt < 200000000ULL) {
         st->pacer_glass_sum_ns += glass_dt;
         if (st->pacer_glass_cnt == 0u || glass_dt < st->pacer_glass_min_ns)
            st->pacer_glass_min_ns = glass_dt;
         if (glass_dt > st->pacer_glass_max_ns)
            st->pacer_glass_max_ns = glass_dt;
         st->pacer_glass_cnt++;
      }
      if (res != VK_SUCCESS && !(item.is_proxy && res == VK_SUBOPTIMAL_KHR))
         st->pacer_last_res = res;
      if (item.slot < 2u && st->pacer_slot_pending[item.slot] > 0u)
         st->pacer_slot_pending[item.slot]--;
      st->pacer_busy = false;
      if (st->pacer_count == 0 || (item.slot < 2u && st->pacer_slot_pending[item.slot] == 0u))
         pthread_cond_broadcast(&st->pacer_idle_cv);
   }
   pthread_mutex_unlock(&st->pacer_mtx);
   return NULL;
}

static void
prism_pacer_wait_slot(struct tu_prism_state *st, uint32_t slot)
{
   pthread_mutex_lock(&st->pacer_mtx);
   if (st->pacer_started && slot < 2u) {
      while (st->pacer_slot_pending[slot] > 0u)
         pthread_cond_wait(&st->pacer_idle_cv, &st->pacer_mtx);
   }
   pthread_mutex_unlock(&st->pacer_mtx);
}

static void
prism_pacer_ensure_started(struct tu_device *device)
{
   struct tu_prism_state *st = &device->prism;
   pthread_mutex_lock(&st->pacer_mtx);
   if (!st->pacer_started) {
      st->pacer_stop = false;
      if (pthread_create(&st->pacer_thread, NULL, prism_pacer_thread_main, device) == 0)
         st->pacer_started = true;
   }
   pthread_mutex_unlock(&st->pacer_mtx);
}

static void
prism_pacer_flush(struct tu_prism_state *st)
{
   pthread_mutex_lock(&st->pacer_mtx);
   if (st->pacer_started) {
      if (st->pacer_count > 0) {
         st->pacer_flush_seq = st->pacer_next_seq;
         pthread_cond_broadcast(&st->pacer_cv);
      }
      while (st->pacer_count > 0 || st->pacer_busy)
         pthread_cond_wait(&st->pacer_idle_cv, &st->pacer_mtx);
   }
   pthread_mutex_unlock(&st->pacer_mtx);
}

static void
prism_pacer_stop(struct tu_prism_state *st)
{
   pthread_mutex_lock(&st->pacer_mtx);
   bool started = st->pacer_started;
   if (started) {
      st->pacer_stop = true;
      st->pacer_flush_seq = st->pacer_next_seq;
      pthread_cond_broadcast(&st->pacer_cv);
   }
   pthread_mutex_unlock(&st->pacer_mtx);
   if (started) {
      pthread_join(st->pacer_thread, NULL);
      pthread_mutex_lock(&st->pacer_mtx);
      st->pacer_started = false;
      st->pacer_stop = false;
      pthread_mutex_unlock(&st->pacer_mtx);
   }
}

void
tu_prism_device_init(struct tu_device *device)
{
   struct tu_prism_state *st = &device->prism;
   memset(st, 0, sizeof(*st));
   mtx_init(&st->mtx, mtx_plain);
   pthread_mutex_init(&st->pacer_mtx, NULL);
   pthread_condattr_t cattr;
   pthread_condattr_init(&cattr);
   pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
   pthread_cond_init(&st->pacer_cv, &cattr);
   pthread_condattr_destroy(&cattr);
   pthread_cond_init(&st->pacer_idle_cv, NULL);
   st->auto_ema_dt_ns = 33333333ULL;
   st->pacer_last_res = VK_SUCCESS;
   st->next_handle = 1;

   const char *env = getenv("CHROMAPRISM");
#if defined(__BIONIC__)
   const char *prog_name = getprogname();
#else
   const char *prog_name = program_invocation_short_name;
#endif
   bool is_gamescope = (prog_name != NULL &&
                        strcmp(prog_name, "gamescope") == 0);
   if (env && env[0] && env[0] != '0' && !is_gamescope) {
      st->auto_enabled = true;
      /* Default: Xiaomi Pad 8 Pro tablet-native 3:2 NS2 target (1920x1280) */
      st->auto_mode = 8;
      st->auto_dst_w = 1920;
      st->auto_dst_h = 1280;
      uint32_t pw = 0, ph = 0;
      if (!strcmp(env, "1068p") || !strcmp(env, "ultra32") || !strcmp(env, "half")) {
         st->auto_mode = 6; st->auto_dst_w = 1600; st->auto_dst_h = 1068;
      } else if (!strcmp(env, "1280p") || !strcmp(env, "ns2") || !strcmp(env, "1")) {
         st->auto_mode = 8; st->auto_dst_w = 1920; st->auto_dst_h = 1280;
      } else if (!strcmp(env, "1440p32")) {
         st->auto_mode = 5; st->auto_dst_w = 2160; st->auto_dst_h = 1440;
      } else if (!strcmp(env, "2136p") || !strcmp(env, "native") || !strcmp(env, "panel")) {
         st->auto_mode = 9; st->auto_dst_w = 3200; st->auto_dst_h = 2136;
      } else if (!strcmp(env, "900p")) {
         st->auto_mode = 1; st->auto_dst_w = 1600; st->auto_dst_h = 900;
      } else if (!strcmp(env, "1080p")) {
         st->auto_mode = 2; st->auto_dst_w = 1920; st->auto_dst_h = 1080;
      } else if (!strcmp(env, "1440p")) {
         st->auto_mode = 4; st->auto_dst_w = 2560; st->auto_dst_h = 1440;
      } else if (!strcmp(env, "inplace")) {
         st->auto_mode = 5; st->auto_dst_w = 0; st->auto_dst_h = 0;
      } else if (sscanf(env, "%ux%u", &pw, &ph) == 2 && pw >= 128 && ph >= 64) {
         st->auto_mode = 5; st->auto_dst_w = pw; st->auto_dst_h = ph;
      }
      const char *fg = getenv("CHROMAPRISM_FG");
      if (fg) {
         int n = atoi(fg);
         st->auto_fg = (n >= 2) ? (uint32_t)(n > 4 ? 4 : n) : 1u;
      } else {
         st->auto_fg = 1u;
      }
   }
   const char *pace = getenv("CHROMAPRISM_PACE");
   if (pace && pace[0] == '0')      st->auto_pace_mode = 0u;
   else if (pace && pace[0] == '1') st->auto_pace_mode = 1u;
   else                             st->auto_pace_mode = 2u;
   const char *npu = getenv("PRISM_NPU");
   st->use_npu = (npu && npu[0] != '0');
   const char *sh = getenv("CHROMAPRISM_SHARP");
   st->auto_sharpness = (sh && sh[0]) ? (float)atof(sh) : 0.45f;
   if (st->auto_sharpness < 0.0f) st->auto_sharpness = 0.0f;
   if (st->auto_sharpness > 1.0f) st->auto_sharpness = 1.0f;
}

static void
prism_wait_all_slots_locked(struct tu_device *device)
{
   struct tu_prism_state *st = &device->prism;
   VkDevice dev = tu_device_to_handle(device);
   for (int s = 0; s < 2; s++) {
      if (st->auto_fence[s] && st->auto_fence_used[s]) {
         device->vk.dispatch_table.WaitForFences(dev, 1, &st->auto_fence[s], VK_TRUE, UINT64_MAX);
         device->vk.dispatch_table.ResetFences(dev, 1, &st->auto_fence[s]);
         st->auto_fence_used[s] = false;
      }
      for (int k = 0; k < 3; k++) {
         if (st->auto_fg_fence[s][k] && st->auto_fg_fence_used[s][k]) {
            device->vk.dispatch_table.WaitForFences(dev, 1, &st->auto_fg_fence[s][k], VK_TRUE, UINT64_MAX);
            device->vk.dispatch_table.ResetFences(dev, 1, &st->auto_fg_fence[s][k]);
            st->auto_fg_fence_used[s][k] = false;
         }
      }
   }
}

static void
prism_auto_cleanup_locked(struct tu_device *device)
{
   struct tu_prism_state *st = &device->prism;
   VkDevice dev = tu_device_to_handle(device);
   prism_pacer_flush(st);
   pthread_mutex_lock(&st->pacer_mtx);
   st->pacer_last_ready_ns = 0ULL;
   st->pacer_ema_gpu_dt_ns = 0ULL;
   st->pacer_last_glass_ns = 0ULL;
   st->pacer_glass_sum_ns = 0ULL;
   st->pacer_glass_min_ns = 0ULL;
   st->pacer_glass_max_ns = 0ULL;
   st->pacer_glass_cnt = 0u;
   pthread_mutex_unlock(&st->pacer_mtx);
   prism_wait_all_slots_locked(device);
   for (int s = 0; s < 2; s++) {
      for (int k = 0; k < 3; k++) {
         if (st->auto_fg_fence[s][k])   device->vk.dispatch_table.DestroyFence(dev, st->auto_fg_fence[s][k], NULL);
         if (st->auto_fg_sem_acq[s][k]) device->vk.dispatch_table.DestroySemaphore(dev, st->auto_fg_sem_acq[s][k], NULL);
         st->auto_fg_fence[s][k] = VK_NULL_HANDLE;
         st->auto_fg_sem_acq[s][k] = VK_NULL_HANDLE;
         st->auto_fg_cmd[s][k] = VK_NULL_HANDLE;
      }
      for (int k = 0; k < 2; k++) {
         if (st->auto_fg_chain_sem[s][k]) device->vk.dispatch_table.DestroySemaphore(dev, st->auto_fg_chain_sem[s][k], NULL);
         st->auto_fg_chain_sem[s][k] = VK_NULL_HANDLE;
      }
      if (st->auto_fg_dep_sem[s]) device->vk.dispatch_table.DestroySemaphore(dev, st->auto_fg_dep_sem[s], NULL);
      st->auto_fg_dep_sem[s] = VK_NULL_HANDLE;
      if (st->auto_fence[s]) device->vk.dispatch_table.DestroyFence(dev, st->auto_fence[s], NULL);
      st->auto_fence[s] = VK_NULL_HANDLE;
      st->auto_cmd[s] = VK_NULL_HANDLE;
   }
   for (int k = 0; k < 8; k++) {
      if (st->auto_pres_sem[k]) device->vk.dispatch_table.DestroySemaphore(dev, st->auto_pres_sem[k], NULL);
      st->auto_pres_sem[k] = VK_NULL_HANDLE;
   }
   if (st->auto_src_view) tu_DestroyImageView(dev, st->auto_src_view, NULL);
   if (st->auto_src_img)  tu_DestroyImage(dev, st->auto_src_img, NULL);
   if (st->auto_src_mem)  tu_FreeMemory(dev, st->auto_src_mem, NULL);
   if (st->auto_dst_view) tu_DestroyImageView(dev, st->auto_dst_view, NULL);
   if (st->auto_dst_img)  tu_DestroyImage(dev, st->auto_dst_img, NULL);
   if (st->auto_dst_mem)  tu_FreeMemory(dev, st->auto_dst_mem, NULL);
   if (st->auto_fg_view)  tu_DestroyImageView(dev, st->auto_fg_view, NULL);
   if (st->auto_fg_img)   tu_DestroyImage(dev, st->auto_fg_img, NULL);
   if (st->auto_fg_mem)   tu_FreeMemory(dev, st->auto_fg_mem, NULL);
   if (st->auto_pool)     device->vk.dispatch_table.DestroyCommandPool(dev, st->auto_pool, NULL);
   st->auto_src_view = st->auto_dst_view = st->auto_fg_view = VK_NULL_HANDLE;
   st->auto_src_img  = st->auto_dst_img  = st->auto_fg_img  = VK_NULL_HANDLE;
   st->auto_src_mem  = st->auto_dst_mem  = st->auto_fg_mem  = VK_NULL_HANDLE;
   st->auto_pool = VK_NULL_HANDLE;
   st->auto_src_w = st->auto_src_h = 0;
   st->auto_max_src_w = st->auto_max_src_h = 0;
   st->auto_out_w = st->auto_out_h = 0;
   st->auto_fg_gen = 0;
   st->auto_fg_skip = 0;
   if (st->auto_session) {
      for (int i = 0; i < TU_PRISM_MAX_SESSIONS; i++) {
         struct tu_prism_session *s = (struct tu_prism_session *)st->sessions[i];
         if (s && s->handle == st->auto_session) {
            st->sessions[i] = NULL;
            prism_session_destroy_locked(device, s);
            break;
         }
      }
      st->auto_session = 0;
   }
}

static void
prism_proxy_cleanup_locked(struct tu_device *device)
{
   struct tu_prism_state *st = &device->prism;
   VkDevice dev = tu_device_to_handle(device);
   prism_pacer_flush(st);
   pthread_mutex_lock(&st->pacer_mtx);
   st->pacer_last_ready_ns = 0ULL;
   st->pacer_ema_gpu_dt_ns = 0ULL;
   st->pacer_last_glass_ns = 0ULL;
   st->pacer_glass_sum_ns = 0ULL;
   st->pacer_glass_min_ns = 0ULL;
   st->pacer_glass_max_ns = 0ULL;
   st->pacer_glass_cnt = 0u;
   pthread_mutex_unlock(&st->pacer_mtx);
   prism_wait_all_slots_locked(device);
   for (uint32_t i = 0; i < st->proxy_count; i++) {
      if (st->proxy_imgs[i]) tu_DestroyImage(dev, st->proxy_imgs[i], NULL);
      if (st->proxy_mems[i]) tu_FreeMemory(dev, st->proxy_mems[i], NULL);
      st->proxy_imgs[i] = VK_NULL_HANDLE;
      st->proxy_mems[i] = VK_NULL_HANDLE;
   }
   st->proxy_count = 0;
   st->proxy_sc = VK_NULL_HANDLE;
   st->proxy_src_w = st->proxy_src_h = 0;
   st->proxy_dst_w = st->proxy_dst_h = 0;
}

void
tu_prism_device_finish(struct tu_device *device)
{
   struct tu_prism_state *st = &device->prism;
   VkDevice dev = tu_device_to_handle(device);
   mtx_lock(&st->mtx);
   prism_pacer_stop(st);
   prism_auto_cleanup_locked(device);
   prism_proxy_cleanup_locked(device);
   for (int i = 0; i < 4; i++) {
      if (st->trackb_view[i]) {
         device->vk.dispatch_table.DestroyImageView(dev, st->trackb_view[i], NULL);
         st->trackb_view[i] = VK_NULL_HANDLE;
      }
      if (st->trackb_stale_view[i]) {
         device->vk.dispatch_table.DestroyImageView(dev, st->trackb_stale_view[i], NULL);
         st->trackb_stale_view[i] = VK_NULL_HANDLE;
      }
      st->trackb_img[i] = NULL;
      st->trackb_view_img[i] = NULL;
   }
   st->trackb_active = false;
   for (int i = 0; i < TU_PRISM_MAX_SESSIONS; i++) {
      if (st->sessions[i]) {
         prism_session_destroy_locked(device, (struct tu_prism_session *)st->sessions[i]);
         st->sessions[i] = NULL;
      }
   }
   mtx_unlock(&st->mtx);
   pthread_cond_destroy(&st->pacer_idle_cv);
   pthread_cond_destroy(&st->pacer_cv);
   pthread_mutex_destroy(&st->pacer_mtx);
   mtx_destroy(&st->mtx);
}

void
tu_prism_trackb_tag(struct tu_cmd_buffer *cmd,
                    struct tu_image *src_image,
                    uint32_t tag)
{
   if (!cmd || !src_image)
      return;
   uint32_t slot = tag & 0x3u;
   if (slot >= 4u)
      return;
   if (src_image->vk.extent.width < 128u || src_image->vk.extent.height < 64u)
      return;

   struct tu_prism_state *st = &cmd->device->prism;
   mtx_lock(&st->mtx);
   st->trackb_active = true;
   st->trackb_img[slot] = src_image;
   st->trackb_seq[slot]++;
   st->trackb_last_frame = st->auto_frames;
   if (slot == 0u) {
      st->trackb_hl_w = src_image->vk.extent.width;
      st->trackb_hl_h = src_image->vk.extent.height;
   } else if (slot == 1u) {
      st->trackb_mv_w = src_image->vk.extent.width;
      st->trackb_mv_h = src_image->vk.extent.height;
      if (tag & 0x04u)
         st->trackb_reset_pending = true;
      st->trackb_depth_inv = (tag & 0x08u) != 0u;
      st->trackb_mv_in_px = (tag & 0x10u) != 0u;
      st->trackb_mv_flip_y = (tag & 0x20u) != 0u;
   } else if (slot == 2u) {
      st->trackb_dep_w = src_image->vk.extent.width;
      st->trackb_dep_h = src_image->vk.extent.height;
   } else if (slot == 3u) {
      st->trackb_ui_w = src_image->vk.extent.width;
      st->trackb_ui_h = src_image->vk.extent.height;
   }
   mtx_unlock(&st->mtx);
}

void
tu_prism_on_destroy_image(struct tu_device *device,
                          struct tu_image *image)
{
   struct tu_prism_state *st = &device->prism;
   VkDevice dev = tu_device_to_handle(device);
   bool matched = false;
   VkImageView to_destroy[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
   VkFence wait_fences[8];
   uint32_t wait_count = 0;
   mtx_lock(&st->mtx);
   for (int i = 0; i < 4; i++) {
      if (st->trackb_img[i] == image) {
         st->trackb_img[i] = NULL;
         matched = true;
      }
      if (st->trackb_view_img[i] == image) {
         to_destroy[i] = st->trackb_view[i];
         st->trackb_view[i] = VK_NULL_HANDLE;
         st->trackb_view_img[i] = NULL;
         matched = true;
      }
   }
   if (matched) {
      for (int s = 0; s < 2; s++) {
         if (st->auto_fence[s] && st->auto_fence_used[s])
            wait_fences[wait_count++] = st->auto_fence[s];
         for (int k = 0; k < 3; k++) {
            if (st->auto_fg_fence[s][k] && st->auto_fg_fence_used[s][k])
               wait_fences[wait_count++] = st->auto_fg_fence[s][k];
         }
      }
   }
   mtx_unlock(&st->mtx);
   if (matched) {
      /* Drain in-flight PRISM / FG submits before vkDestroyImage frees GPU memory */
      if (wait_count > 0)
         device->vk.dispatch_table.WaitForFences(dev, wait_count, wait_fences, VK_TRUE, 2000000000ULL);
      for (int i = 0; i < 4; i++) {
         if (to_destroy[i])
            device->vk.dispatch_table.DestroyImageView(dev, to_destroy[i], NULL);
      }
   }
}

static VkImageView
prism_trackb_ensure_view_locked(struct tu_device *device, int slot)
{
   struct tu_prism_state *st = &device->prism;
   struct tu_image *img = st->trackb_img[slot];
   if (!img)
      return VK_NULL_HANDLE;
   if (st->trackb_view_img[slot] == img && st->trackb_view[slot])
      return st->trackb_view[slot];

   VkDevice dev = tu_device_to_handle(device);
   if (st->trackb_view[slot]) {
      if (st->trackb_stale_view[slot])
         device->vk.dispatch_table.DestroyImageView(dev, st->trackb_stale_view[slot], NULL);
      st->trackb_stale_view[slot] = st->trackb_view[slot];
      st->trackb_view[slot] = VK_NULL_HANDLE;
      st->trackb_view_img[slot] = NULL;
   }

   VkImageAspectFlags aspect = vk_format_is_depth_or_stencil(img->vk.format)
      ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = tu_image_to_handle(img),
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = img->vk.format,
      .subresourceRange = { aspect, 0, 1, 0, 1 },
   };
   VkImageView view = VK_NULL_HANDLE;
   if (device->vk.dispatch_table.CreateImageView(dev, &ivci, NULL, &view) == VK_SUCCESS) {
      st->trackb_view[slot] = view;
      st->trackb_view_img[slot] = img;
   }
   return view;
}

void
tu_prism_note_depth_pass(struct tu_cmd_buffer *cmd,
                         VkImageView depth_view,
                         VkExtent2D extent)
{
   if (!cmd || !cmd->device->prism.auto_enabled)
      return;
   cmd->device->prism.last_depth_view = depth_view;
   cmd->device->prism.last_depth_extent = extent;
}

static VkDescriptorSetLayoutBinding
ds_bind(uint32_t binding, VkDescriptorType type)
{
   return (VkDescriptorSetLayoutBinding) {
      .binding = binding,
      .descriptorType = type,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_CreatePrismSessionCHROMA(VkDevice _device,
                            const tu_prism_create_info *pCreateInfo,
                            uint64_t *pSession)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   if (!pCreateInfo || !pSession)
      return VK_ERROR_INITIALIZATION_FAILED;

   uint32_t sw = pCreateInfo->maxSrcExtent.width ? pCreateInfo->maxSrcExtent.width : 864;
   uint32_t sh = pCreateInfo->maxSrcExtent.height ? pCreateInfo->maxSrcExtent.height : 576;
   uint32_t dw = pCreateInfo->maxDstExtent.width ? pCreateInfo->maxDstExtent.width : 1920;
   uint32_t dh = pCreateInfo->maxDstExtent.height ? pCreateInfo->maxDstExtent.height : 1280;

   struct tu_prism_session *s = (struct tu_prism_session *)calloc(1, sizeof(*s));
   if (!s)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   mtx_init(&s->npu_mtx, mtx_plain);
   cnd_init(&s->npu_cv);
   s->device = device;
   s->npu_fd = -1;
   s->npu_has_nn_enh = true;
   s->mode = pCreateInfo->mode;
   s->flags = pCreateInfo->flags;
   s->max_src_w = sw;
   s->max_src_h = sh;
   s->max_dst_w = dw;
   s->max_dst_h = dh;
   s->flow_w = (sw + 7u) / 8u;
   s->flow_h = (sh + 7u) / 8u;
   s->half_w = (sw + 1u) / 2u;
   s->half_h = (sh + 1u) / 2u;
   if (s->half_w < 8u) s->half_w = 8u;
   if (s->half_h < 8u) s->half_h = 8u;
   s->flow_cw = (s->half_w + 7u) / 8u;
   s->flow_ch = (s->half_h + 7u) / 8u;
   s->nn_pw = (sw + 15u) & ~15u;
   s->nn_ph = (sh + 15u) & ~15u;
   {
      uint32_t rw = 0, rh = 0;
      const char *nn_res_env = getenv("PRISM_NN_RES");
      if (nn_res_env && sscanf(nn_res_env, "%ux%u", &rw, &rh) == 2 && rw >= 128u && rh >= 64u) {
         s->nn_pw = (rw + 15u) & ~15u;
         s->nn_ph = (rh + 15u) & ~15u;
      } else {
         /* Aspect-preserving mobile neural SR grid cap (~184K px: 576x320 for 16:9,
          * 528x352 for 3:2) so 480p/540p/720p->1080p stays ~4-5ms on Adreno 830
          * while PRSN v8's 2x2 Sub-Pixel HR head still predicts >1152x640 HR detail! */
         const uint64_t max_nn_px = 184320ULL; /* 576 * 320 */
         if ((uint64_t)s->nn_pw * (uint64_t)s->nn_ph > max_nn_px) {
            double sc = sqrt((double)max_nn_px / ((double)sw * (double)sh));
            uint32_t gw = ((uint32_t)(sw * sc + 8.0)) & ~15u;
            uint32_t gh = ((uint32_t)(sh * sc + 8.0)) & ~15u;
            if (gw < 128u) gw = 128u;
            if (gh < 64u)  gh = 64u;
            s->nn_pw = gw;
            s->nn_ph = gh;
         }
      }
   }
   s->dst_format = pCreateInfo->dstFormat ? pCreateInfo->dstFormat : VK_FORMAT_R16G16B16A16_SFLOAT;

   const VkImageUsageFlags usages =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

   VkResult res = VK_SUCCESS;
   res = prism_create_img(device, sw, sh, VK_FORMAT_R16_SFLOAT, usages, &s->luma[0]);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, sw, sh, VK_FORMAT_R16_SFLOAT, usages, &s->luma[1]);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, s->half_w, s->half_h, VK_FORMAT_R16_SFLOAT, usages, &s->luma_half[0]);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, s->half_w, s->half_h, VK_FORMAT_R16_SFLOAT, usages, &s->luma_half[1]);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, s->half_w, s->half_h, VK_FORMAT_R16_SFLOAT, usages, &s->depth_hist[0]);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, s->half_w, s->half_h, VK_FORMAT_R16_SFLOAT, usages, &s->depth_hist[1]);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, s->flow_cw, s->flow_ch, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->flow_coarse);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, s->flow_w, s->flow_h, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->flow_raw);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, s->flow_w, s->flow_h, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->flow_smooth);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, s->flow_w, s->flow_h, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->flow_dilated);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, 1u, 1u, VK_FORMAT_R16_SFLOAT, usages, &s->scd_img);
   VkFormat dst_fmt = s->dst_format;
   bool dst_is_hdr = (dst_fmt == VK_FORMAT_R16G16B16A16_SFLOAT ||
                      dst_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                      dst_fmt == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 ||
                      dst_fmt == VK_FORMAT_R32G32B32A32_SFLOAT);
   VkFormat hist_fmt = dst_is_hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
   VkFormat work_fmt = dst_is_hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
   if (res == VK_SUCCESS)
      res = prism_create_img(device, dw, dh, work_fmt, usages, &s->fg_work);
   for (int i = 0; i < 4 && res == VK_SUCCESS; i++) {
      uint32_t pw = (dw + (1u << (i + 3)) - 1u) >> (i + 3);
      uint32_t ph = (dh + (1u << (i + 3)) - 1u) >> (i + 3);
      if (pw < 1u) pw = 1u;
      if (ph < 1u) ph = 1u;
      res = prism_create_img(device, pw, ph, work_fmt, usages, &s->fg_inpaint[i]);
   }
   if (res == VK_SUCCESS) {
      uint32_t max_tiles = ((dw + 7u) / 8u) * ((dh + 7u) / 8u);
      VkDeviceSize ind_bytes = (VkDeviceSize)(max_tiles + 1u) * 16u;
      res = prism_create_device_buf(device, ind_bytes,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    &s->fg_ind_buf);
   }
   if (res == VK_SUCCESS)
      res = prism_create_img(device, s->flow_w, s->flow_h, VK_FORMAT_R8G8B8A8_UNORM, usages, &s->npu_enh_img);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, dw, dh, hist_fmt, usages, &s->hi_hist[0]);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, dw, dh, hist_fmt, usages, &s->hi_hist[1]);
   if (res == VK_SUCCESS)
      res = prism_create_img_array(device, s->nn_pw, s->nn_ph, 3u, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_res);
   if (res != VK_SUCCESS) {
      prism_session_destroy_locked(device, s);
      return res;
   }

   /* Shared cached linear clamp sampler */
   const char *sam_key = "prism_linear_clamp";
   s->linear_sampler = vk_meta_lookup_sampler(&device->meta, sam_key, strlen(sam_key));
   if (s->linear_sampler == VK_NULL_HANDLE) {
      VkSamplerCreateInfo sci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = VK_FILTER_LINEAR,
         .minFilter = VK_FILTER_LINEAR,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      };
      res = vk_meta_create_sampler(&device->vk, &device->meta, &sci,
                                   sam_key, strlen(sam_key), &s->linear_sampler);
      if (res != VK_SUCCESS) {
         prism_session_destroy_locked(device, s);
         return res;
      }
   }

   const VkDescriptorSetLayoutBinding b_luma[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
   };
   const VkDescriptorSetLayoutBinding b_flow[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
   };
   const VkDescriptorSetLayoutBinding b_fsmooth[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
   };
   const VkDescriptorSetLayoutBinding b_scd[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
   };
   const VkDescriptorSetLayoutBinding b_fg_dil[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
   };
   const VkDescriptorSetLayoutBinding b_tsr[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      ds_bind(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      ds_bind(6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
   };
   const VkDescriptorSetLayoutBinding b_nn_in[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
   };
   const VkDescriptorSetLayoutBinding b_conv[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
   };
   const VkDescriptorSetLayoutBinding b_fg[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      ds_bind(8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      ds_bind(9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      ds_bind(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
      ds_bind(11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
   };
   const VkDescriptorSetLayoutBinding b_fg_pyr[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      ds_bind(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      ds_bind(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      ds_bind(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
   };
   const VkDescriptorSetLayoutBinding b_fg_inp[] = {
      ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      ds_bind(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      ds_bind(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
   };

   res = prism_build_compute_pipe(device, "prism_luma_v1", b_luma, 2,
                                  prism_luma_spv, sizeof(prism_luma_spv),
                                  sizeof(struct prism_luma_args),
                                  &s->dsl_luma, &s->pl_luma, &s->pipe_luma);
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_luma_ds_v1", b_luma, 2,
                                     prism_luma_ds_spv, sizeof(prism_luma_ds_spv),
                                     sizeof(struct prism_luma_args),
                                     &s->dsl_luma_ds, &s->pl_luma_ds, &s->pipe_luma_ds);
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_flow_v2", b_flow, 5,
                                     prism_flow_spv, sizeof(prism_flow_spv),
                                     sizeof(struct prism_flow_args),
                                     &s->dsl_flow, &s->pl_flow, &s->pipe_flow);
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_flow_smooth_v2", b_fsmooth, 2,
                                     prism_flow_smooth_spv, sizeof(prism_flow_smooth_spv),
                                     sizeof(struct prism_flow_args),
                                     &s->dsl_flow_smooth, &s->pl_flow_smooth, &s->pipe_flow_smooth);
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_scd_v1", b_scd, 3,
                                     prism_scd_spv, sizeof(prism_scd_spv),
                                     sizeof(struct prism_flow_args),
                                     &s->dsl_scd, &s->pl_scd, &s->pipe_scd);
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_fg_dilate_v2", b_fg_dil, 3,
                                     prism_fg_dilate_spv, sizeof(prism_fg_dilate_spv),
                                     sizeof(struct prism_fg_args),
                                     &s->dsl_fg_dilate, &s->pl_fg_dilate, &s->pipe_fg_dilate);
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_tsr_v9", b_tsr, 11,
                                     prism_tsr_sr_spv, sizeof(prism_tsr_sr_spv),
                                     sizeof(struct prism_tsr_args),
                                     &s->dsl_tsr, &s->pl_tsr, &s->pipe_tsr);
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_nn_in_v1", b_nn_in, 2,
                                     prism_nn_in_spv, sizeof(prism_nn_in_spv),
                                     sizeof(struct prism_luma_args),
                                     &s->dsl_nn_in, &s->pl_nn_in, &s->pipe_nn_in);
   if (res == VK_SUCCESS) {
      const VkDescriptorSetLayoutBinding b_nn_in_t[] = {
         ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      };
      res = prism_build_compute_pipe(device, "prism_nn_in_temporal_v2", b_nn_in_t, 6,
                                     prism_nn_in_temporal_spv, sizeof(prism_nn_in_temporal_spv),
                                     sizeof(struct prism_tsr_args),
                                     &s->dsl_nn_in_temporal, &s->pl_nn_in_temporal, &s->pipe_nn_in_temporal);
   }
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_conv_v7", b_conv, 4,
                                     prism_conv_spv, sizeof(prism_conv_spv),
                                     sizeof(struct prism_conv_args),
                                     &s->dsl_conv, &s->pl_conv, &s->pipe_conv);
   if (res == VK_SUCCESS) {
      const VkDescriptorSetLayoutBinding b_fg_fl[] = {
         ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      };
      res = prism_build_compute_pipe(device, "prism_fg_flow_in_v1", b_fg_fl, 4,
                                     prism_fg_flow_in_spv, sizeof(prism_fg_flow_in_spv),
                                     sizeof(struct prism_fg_args),
                                     &s->dsl_fg_flow_in, &s->pl_fg_flow_in, &s->pipe_fg_flow_in);
   }
   if (res == VK_SUCCESS) {
      const VkDescriptorSetLayoutBinding b_fg_sy[] = {
         ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      };
      res = prism_build_compute_pipe(device, "prism_fg_synth_in_v1", b_fg_sy, 5,
                                     prism_fg_synth_in_spv, sizeof(prism_fg_synth_in_spv),
                                     sizeof(struct prism_fg_args),
                                     &s->dsl_fg_synth_in, &s->pl_fg_synth_in, &s->pipe_fg_synth_in);
   }
   if (res == VK_SUCCESS) {
      const VkDescriptorSetLayoutBinding b_fg_nc[] = {
         ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
         ds_bind(10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      };
      res = prism_build_compute_pipe(device, "prism_fg_neural_comp_v2", b_fg_nc, 13,
                                     prism_fg_neural_comp_spv, sizeof(prism_fg_neural_comp_spv),
                                     sizeof(struct prism_fg_args),
                                     &s->dsl_fg_neural_comp, &s->pl_fg_neural_comp, &s->pipe_fg_neural_comp);
   }
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_fg_v5", b_fg, 14,
                                     prism_fg_warp_spv, sizeof(prism_fg_warp_spv),
                                     sizeof(struct prism_fg_args),
                                     &s->dsl_fg, &s->pl_fg, &s->pipe_fg);
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_fg_pyr_v2", b_fg_pyr, 5,
                                     prism_fg_inpaint_pyr_spv, sizeof(prism_fg_inpaint_pyr_spv),
                                     sizeof(struct prism_fg_args),
                                     &s->dsl_fg_pyr, &s->pl_fg_pyr, &s->pipe_fg_pyr);
   if (res == VK_SUCCESS)
      res = prism_build_compute_pipe(device, "prism_fg_inpaint_v2", b_fg_inp, 7,
                                     prism_fg_inpaint_spv, sizeof(prism_fg_inpaint_spv),
                                     sizeof(struct prism_fg_args),
                                     &s->dsl_fg_inpaint, &s->pl_fg_inpaint, &s->pipe_fg_inpaint);
   if (res == VK_SUCCESS) {
      const VkDescriptorSetLayoutBinding b_fg_ui[] = {
         ds_bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
         ds_bind(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
         ds_bind(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      };
      res = prism_build_compute_pipe(device, "prism_fg_ui_v2", b_fg_ui, 4,
                                     prism_fg_ui_spv, sizeof(prism_fg_ui_spv),
                                     sizeof(struct prism_fg_args),
                                     &s->dsl_fg_ui, &s->pl_fg_ui, &s->pipe_fg_ui);
   }
   if (res != VK_SUCCESS) {
      prism_session_destroy_locked(device, s);
      return res;
   }

   /* Optional PRISM Neural SR (v2..v5 K1.x / v6 K2 Pro 600K) tensor pool & weights */
   const char *nn_env = getenv("PRISM_NN_SR");
   if ((s->flags & PRISM_FLAG_NN_SR) || (nn_env && nn_env[0] != '0')) {
      if (prism_load_sr_unet_v2(device, s)) {
         uint32_t pw = s->nn_pw, ph = s->nn_ph;
         uint32_t pw2 = pw / 2u, ph2 = ph / 2u;
         uint32_t pw4 = pw / 4u, ph4 = ph / 4u;
         uint32_t s0_layers = (s->nn_ver == 6u) ? 6u : 4u;
         uint32_t s1_layers = (s->nn_ver == 6u) ? 10u : 8u;
         uint32_t s2_layers = 16u;
         uint32_t in_layers = (s->nn_ver == 8u) ? 3u : 1u;
         VkResult nres = prism_create_img_array(device, pw, ph, in_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_lr0);
         if (nres == VK_SUCCESS)
            nres = prism_create_img_array(device, pw, ph, s0_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_s0);
         if (nres == VK_SUCCESS)
            nres = prism_create_img_array(device, pw2, ph2, s1_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_s1a);
         if (nres == VK_SUCCESS)
            nres = prism_create_img_array(device, pw2, ph2, s1_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_s1b);
         if (nres == VK_SUCCESS)
            nres = prism_create_img_array(device, pw4, ph4, s2_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_ba);
         if (nres == VK_SUCCESS)
            nres = prism_create_img_array(device, pw4, ph4, s2_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_bb);
         if (nres == VK_SUCCESS)
            nres = prism_create_img_array(device, pw, ph, s0_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_u0);
         if (nres == VK_SUCCESS && (s->nn_ver == 3u || s->nn_ver == 4u || s->nn_ver == 5u || s->nn_ver == 6u || s->nn_ver == 7u || s->nn_ver == 8u)) {
            uint32_t pw8 = pw / 8u, ph8 = ph / 8u;
            uint32_t pw16 = pw / 16u, ph16 = ph / 16u;
            uint32_t s3_layers = (s->nn_ver == 6u) ? 24u : ((s->nn_ver == 5u || s->nn_ver == 7u || s->nn_ver == 8u) ? 16u : 32u);
            uint32_t l4_layers = (s->nn_ver == 6u) ? 24u : ((s->nn_ver == 3u) ? 64u : ((s->nn_ver == 5u || s->nn_ver == 7u || s->nn_ver == 8u) ? 20u : 32u));
            nres = prism_create_img_array(device, pw8, ph8, s3_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_s3a);
            if (nres == VK_SUCCESS)
               nres = prism_create_img_array(device, pw8, ph8, s3_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_s3b);
            if (nres == VK_SUCCESS)
               nres = prism_create_img_array(device, pw16, ph16, l4_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_l4a);
            if (nres == VK_SUCCESS)
               nres = prism_create_img_array(device, pw16, ph16, l4_layers, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->nn_l4b);
         }
         if (nres == VK_SUCCESS)
            s->nn_sr_ready = true;
      }
   }

   /* Optional PRISM-FG K2 (PRFG v1, Dual-Mode 2x/3x/4x Neural MFG) tensor pool & weights */
   const char *nn_fg_env = getenv("PRISM_NN_FG");
   if (!(nn_fg_env && nn_fg_env[0] == '0')) {
      if (prism_load_fg_k2(device, s)) {
         /* Training-matched fast grid: 256x160 (2x) / 224x144 (3x/4x), 2.5-3x faster on Adreno 830! */
         uint32_t fgsw = (device->prism.auto_fg >= 3u) ? 224u : 256u;
         uint32_t fgsh = (device->prism.auto_fg >= 3u) ? 144u : 160u;
         const char *fg_res_env = getenv("PRISM_FG_RES");
         uint32_t rw = 0, rh = 0;
         if (fg_res_env && sscanf(fg_res_env, "%ux%u", &rw, &rh) == 2 && rw >= 128u && rh >= 64u) {
            fgsw = (rw + 15u) & ~15u;
            fgsh = (rh + 15u) & ~15u;
         }
         uint32_t fgfw = fgsw / 2u, fgfh = fgsh / 2u;
         s->fg_sw = fgsw; s->fg_sh = fgsh;
         s->fg_fw = fgfw; s->fg_fh = fgfh;
         VkResult fres = VK_SUCCESS;
         /* FlowHead (9L) tensors at fgfw x fgfh */
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw,      fgfh,      2u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_in);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw,      fgfh,      4u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_s0);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw / 2u, fgfh / 2u, 8u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_s1a);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw / 2u, fgfh / 2u, 8u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_s1b);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw / 4u, fgfh / 4u, 12u, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_s2a);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw / 4u, fgfh / 4u, 12u, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_s2b);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw / 8u, fgfh / 8u, 16u, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_s3a);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw / 8u, fgfh / 8u, 16u, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_s3b);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw,      fgfh,      4u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_u0);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgfw,      fgfh,      1u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_fl_out);
         /* SynthHead (11L) tensors at fgsw x fgsh */
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw,      fgsh,      3u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_in);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw,      fgsh,      5u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_s0);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw / 2u, fgsh / 2u, 8u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_s1a);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw / 2u, fgsh / 2u, 8u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_s1b);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw / 4u, fgsh / 4u, 12u, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_s2a);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw / 4u, fgsh / 4u, 12u, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_s2b);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw / 8u, fgsh / 8u, 16u, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_s3a);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw / 8u, fgsh / 8u, 16u, VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_s3b);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw,      fgsh,      5u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_u0a);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw,      fgsh,      5u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_u0b);
         if (fres == VK_SUCCESS) fres = prism_create_img_array(device, fgsw,      fgsh,      2u,  VK_FORMAT_R16G16B16A16_SFLOAT, usages, &s->fg_sy_out);
         if (fres == VK_SUCCESS)
            s->fg_nn_ready = true;
      }
   }

   /* Optional async NPU (prismd) staging rings & worker thread */
   const char *enh_env = getenv("PRISM_ENH");
   bool env_enh = (enh_env && enh_env[0] != '0');
   if (device->prism.use_npu || env_enh || (s->flags & (PRISM_FLAG_USE_NPU | PRISM_FLAG_ENHANCE))) {
      s->npu_enabled = true;
      VkDeviceSize y_bytes = (VkDeviceSize)sw * (VkDeviceSize)sh * 2u;
      VkDeviceSize f_bytes = (VkDeviceSize)s->flow_w * (VkDeviceSize)s->flow_h * 8u;
      VkDeviceSize e_bytes = (VkDeviceSize)s->flow_w * (VkDeviceSize)s->flow_h * 4u;
      bool ring_ok = true;
      s->npu_luma_coherent = true;
      for (int i = 0; i < 3 && ring_ok; i++) {
         bool coh = true;
         ring_ok = (prism_create_host_buf(device, y_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          true, &coh, &s->npu_luma_buf[i]) == VK_SUCCESS);
         if (i == 0) s->npu_luma_coherent = coh;
      }
      for (int i = 0; i < 2 && ring_ok; i++)
         ring_ok = (prism_create_host_buf(device, f_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                          false, NULL, &s->npu_flow_buf[i]) == VK_SUCCESS);
      for (int i = 0; i < 2 && ring_ok; i++)
         ring_ok = (prism_create_host_buf(device, e_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                          false, NULL, &s->npu_enh_buf[i]) == VK_SUCCESS);
      s->npu_y_cpu = (uint8_t *)malloc((size_t)sw * (size_t)sh);
      size_t max_blk = (size_t)(sw / 8u + 1u) * (size_t)(sh / 8u + 1u);
      s->npu_mv_tmp = (int16_t *)malloc(max_blk * 4u);
      s->npu_cf_tmp = (uint8_t *)malloc(max_blk);
      s->npu_enh_tmp = (uint8_t *)malloc(max_blk * 4u);
      if (ring_ok && s->npu_y_cpu && s->npu_mv_tmp && s->npu_cf_tmp && s->npu_enh_tmp) {
         if (thrd_create(&s->npu_thread, prism_npu_worker, s) == thrd_success) {
            s->npu_thread_started = true;
            s->npu_fd = prism_try_connect_npud();
            if (s->npu_fd < 0)
               s->npu_retry_cd = 60u;
         }
      } else {
         s->npu_enabled = false;
      }
   }

   mtx_lock(&device->prism.mtx);
   int slot = -1;
   for (int i = 0; i < TU_PRISM_MAX_SESSIONS; i++) {
      if (!device->prism.sessions[i]) {
         slot = i;
         break;
      }
   }
   if (slot < 0) {
      mtx_unlock(&device->prism.mtx);
      prism_session_destroy_locked(device, s);
      return VK_ERROR_TOO_MANY_OBJECTS;
   }
   s->handle = device->prism.next_handle++;
   device->prism.sessions[slot] = s;
   *pSession = s->handle;
   mtx_unlock(&device->prism.mtx);
   return VK_SUCCESS;
}

static struct tu_prism_session *
prism_lookup_session(struct tu_device *device, uint64_t handle)
{
   for (int i = 0; i < TU_PRISM_MAX_SESSIONS; i++) {
      struct tu_prism_session *s = (struct tu_prism_session *)device->prism.sessions[i];
      if (s && s->handle == handle)
         return s;
   }
   return NULL;
}

VKAPI_ATTR void VKAPI_CALL
tu_DestroyPrismSessionCHROMA(VkDevice _device, uint64_t session)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   mtx_lock(&device->prism.mtx);
   for (int i = 0; i < TU_PRISM_MAX_SESSIONS; i++) {
      struct tu_prism_session *s = (struct tu_prism_session *)device->prism.sessions[i];
      if (s && s->handle == session) {
         device->prism.sessions[i] = NULL;
         prism_session_destroy_locked(device, s);
         break;
      }
   }
   mtx_unlock(&device->prism.mtx);
}

static void
prism_dispatch_conv_ex(struct tu_device *device, VkCommandBuffer cb,
                       struct tu_prism_session *s,
                       const struct tu_prism_buf *weights,
                       const struct prism_nn_layer_meta *meta_arr,
                       uint32_t layer_idx,
                       struct tu_prism_img *in_a, struct tu_prism_img *in_b,
                       struct tu_prism_img *out,
                       uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h,
                       uint32_t in_c_a, uint32_t in_c_b,
                       uint32_t act, uint32_t upsample_a, uint32_t add_res_b)
{
   const struct prism_nn_layer_meta *m = &meta_arr[layer_idx];
   prism_arr_barrier(device, cb, out->image, out->layers,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     0, VK_ACCESS_2_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

   VkDescriptorBufferInfo db_w = { weights->buffer, 0, weights->size };
   VkDescriptorImageInfo di_a = { s->linear_sampler, in_a->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo di_b = { s->linear_sampler, in_b ? in_b->view : in_a->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo di_o = { VK_NULL_HANDLE, out->view, VK_IMAGE_LAYOUT_GENERAL };
   VkWriteDescriptorSet writes[4] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db_w },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_a },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_b },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_o },
   };
   struct prism_conv_args pc = {
      .out_w = out_w, .out_h = out_h,
      .in_w = in_w, .in_h = in_h,
      .in_c_a = in_c_a, .in_c_b = in_c_b,
      .out_c = m->out_c, .ksize = m->k, .stride = m->stride,
      .act = act, .w_off = m->w4_off, .b_off = m->b4_off,
      .upsample_a = upsample_a, .add_res_b = add_res_b,
   };
   device->vk.dispatch_table.CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_conv, 0, 4, writes);
   device->vk.dispatch_table.CmdPushConstants(cb, s->pl_conv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
   uint32_t out_l = (m->out_c + 3u) >> 2;
   device->vk.dispatch_table.CmdDispatch(cb, (out_w + 15u) / 16u, (out_h + 15u) / 16u, (out_l + 1u) >> 1);

   prism_arr_barrier(device, cb, out->image, out->layers,
                     VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
}

static void
prism_dispatch_conv(struct tu_device *device, VkCommandBuffer cb,
                    struct tu_prism_session *s, uint32_t layer_idx,
                    struct tu_prism_img *in_a, struct tu_prism_img *in_b,
                    struct tu_prism_img *out,
                    uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h,
                    uint32_t in_c_a, uint32_t in_c_b,
                    uint32_t act, uint32_t upsample_a, uint32_t add_res_b)
{
   prism_dispatch_conv_ex(device, cb, s, &s->nn_weights, s->nn_meta, layer_idx,
                          in_a, in_b, out, in_w, in_h, out_w, out_h,
                          in_c_a, in_c_b, act, upsample_a, add_res_b);
}

static void
prism_dispatch_fg_conv(struct tu_device *device, VkCommandBuffer cb,
                       struct tu_prism_session *s, uint32_t layer_idx,
                       struct tu_prism_img *in_a, struct tu_prism_img *in_b,
                       struct tu_prism_img *out,
                       uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h,
                       uint32_t in_c_a, uint32_t in_c_b,
                       uint32_t act, uint32_t upsample_a, uint32_t add_res_b)
{
   prism_dispatch_conv_ex(device, cb, s, &s->fg_nn_weights, s->fg_nn_meta, layer_idx,
                          in_a, in_b, out, in_w, in_h, out_w, out_h,
                          in_c_a, in_c_b, act, upsample_a, add_res_b);
}

static void
prism_run_sr_unet_v2(struct tu_device *device, VkCommandBuffer cb,
                     struct tu_prism_session *s, VkImageView src_view,
                     VkImageView prev_hist_view, VkImageView mv_view,
                     VkImageView depth_view, VkImageView prev_depth_view,
                     uint32_t sw, uint32_t sh, uint32_t tsr_flags,
                     float mv_scale_x, float mv_scale_y,
                     float uv_scale_x, float uv_scale_y)
{
   uint32_t pw = s->nn_pw;
   uint32_t ph = s->nn_ph;
   uint32_t pw2 = pw / 2u, ph2 = ph / 2u;
   uint32_t pw4 = pw / 4u, ph4 = ph / 4u;

   /* 0. Pack input tensor: PRSN v8 uses 12ch (3L) lossless 2x2 HR-subpixel temporal packer */
   uint32_t lr_layers = (s->nn_ver == 8u) ? 3u : 1u;
   prism_arr_barrier(device, cb, s->nn_lr0.image, lr_layers,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     0, VK_ACCESS_2_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   if (s->nn_ver == 8u) {
      VkDescriptorImageInfo di_s   = { s->linear_sampler, src_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_ph  = { s->linear_sampler, prev_hist_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_mv  = { s->linear_sampler, mv_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_cd  = { s->linear_sampler, depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_pd  = { s->linear_sampler, prev_depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_o   = { VK_NULL_HANDLE, s->nn_lr0.view, VK_IMAGE_LAYOUT_GENERAL };
      VkWriteDescriptorSet w_in[6] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_s },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ph },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_mv },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_cd },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_pd },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_o },
      };
      struct prism_tsr_args tpc_in = {
         .src_w = sw, .src_h = sh,
         .dst_w = pw, .dst_h = ph,
         .inv_src_w = 1.0f / (float)sw, .inv_src_h = 1.0f / (float)sh,
         .inv_dst_w = 1.0f / (float)pw, .inv_dst_h = 1.0f / (float)ph,
         .mv_scale_x = mv_scale_x, .mv_scale_y = mv_scale_y,
         .flags = tsr_flags,
         .uv_scale_x = uv_scale_x, .uv_scale_y = uv_scale_y,
      };
      device->vk.dispatch_table.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_nn_in_temporal);
      device->vk.dispatch_table.CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_nn_in_temporal, 0, 6, w_in);
      device->vk.dispatch_table.CmdPushConstants(cb, s->pl_nn_in_temporal, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tpc_in), &tpc_in);
      device->vk.dispatch_table.CmdDispatch(cb, (pw + 7u) / 8u, (ph + 7u) / 8u, 1);
   } else {
      VkDescriptorImageInfo di_s = { s->linear_sampler, src_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_o = { VK_NULL_HANDLE, s->nn_lr0.view, VK_IMAGE_LAYOUT_GENERAL };
      VkWriteDescriptorSet w_in[2] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_s },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_o },
      };
      struct prism_luma_args ipc = {
         .dst_w = pw, .dst_h = ph,
         .inv_dst_w = 1.0f / (float)pw,
         .inv_dst_h = 1.0f / (float)ph,
      };
      device->vk.dispatch_table.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_nn_in);
      device->vk.dispatch_table.CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_nn_in, 0, 2, w_in);
      device->vk.dispatch_table.CmdPushConstants(cb, s->pl_nn_in, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
      device->vk.dispatch_table.CmdDispatch(cb, (pw + 7u) / 8u, (ph + 7u) / 8u, 1);
   }
   prism_arr_barrier(device, cb, s->nn_lr0.image, lr_layers,
                     VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

   device->vk.dispatch_table.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_conv);
   if (s->nn_ver == 6u) {
      /* PRSN v6 (PRISM K2 Pro 600K): 19 layers, 593,276 params, true 2x2 sub-pixel 12ch HR head */
      uint32_t pw8 = pw / 8u, ph8 = ph / 8u;
      uint32_t pw16 = pw / 16u, ph16 = ph / 16u;
      prism_dispatch_conv(device, cb, s,  0, &s->nn_lr0, NULL,       &s->nn_u0,  pw,   ph,   pw,   ph,   3,  0,  1, 0, 0); /* enc0   3->24 */
      prism_dispatch_conv(device, cb, s,  1, &s->nn_u0,  &s->nn_u0,  &s->nn_s0,  pw,   ph,   pw,   ph,   24, 0,  1, 0, 1); /* enc0_r 24+res -> s0 */
      prism_dispatch_conv(device, cb, s,  2, &s->nn_s0,  NULL,       &s->nn_s1b, pw,   ph,   pw2,  ph2,  24, 0,  1, 0, 0); /* down1  24->40 */
      prism_dispatch_conv(device, cb, s,  3, &s->nn_s1b, &s->nn_s1b, &s->nn_s1a, pw2,  ph2,  pw2,  ph2,  40, 0,  1, 0, 1); /* enc1_r 40+res -> s1 */
      prism_dispatch_conv(device, cb, s,  4, &s->nn_s1a, NULL,       &s->nn_ba,  pw2,  ph2,  pw4,  ph4,  40, 0,  1, 0, 0); /* down2  40->64 */
      prism_dispatch_conv(device, cb, s,  5, &s->nn_ba,  &s->nn_ba,  &s->nn_bb,  pw4,  ph4,  pw4,  ph4,  64, 0,  1, 0, 1); /* enc2_r 64+res -> s2 */
      prism_dispatch_conv(device, cb, s,  6, &s->nn_bb,  NULL,       &s->nn_s3a, pw4,  ph4,  pw8,  ph8,  64, 0,  1, 0, 0); /* down3  64->96 -> s3 */
      prism_dispatch_conv(device, cb, s,  7, &s->nn_s3a, NULL,       &s->nn_l4a, pw8,  ph8,  pw16, ph16, 96, 0,  1, 0, 0); /* down4  96->96 */
      struct tu_prism_img *last_b = &s->nn_l4a;
      for (uint32_t bi = 0; bi < 4u; bi++) {
         struct tu_prism_img *src_b = (bi & 1u) ? &s->nn_l4b : &s->nn_l4a;
         struct tu_prism_img *dst_b = (bi & 1u) ? &s->nn_l4a : &s->nn_l4b;
         prism_dispatch_conv(device, cb, s, 8u + bi, src_b, src_b, dst_b, pw16, ph16, pw16, ph16, 96, 0, 1, 0, 1); /* bot0..3 */
         last_b = dst_b;
      }
      prism_dispatch_conv(device, cb, s, 12, last_b,     &s->nn_s3a, &s->nn_s3b, pw16, ph16, pw8,  ph8,  96, 96, 1, 1, 0); /* up3_p 96+96->64 */
      prism_dispatch_conv(device, cb, s, 13, &s->nn_s3b, &s->nn_bb,  &s->nn_ba,  pw8,  ph8,  pw4,  ph4,  64, 64, 1, 1, 0); /* up2_p 64+64->40 */
      prism_dispatch_conv(device, cb, s, 14, &s->nn_ba,  &s->nn_s1a, &s->nn_s1b, pw4,  ph4,  pw2,  ph2,  40, 40, 1, 1, 0); /* up1_p 40+40->24 */
      prism_dispatch_conv(device, cb, s, 15, &s->nn_s1b, &s->nn_s1b, &s->nn_s1a, pw2,  ph2,  pw2,  ph2,  24, 0,  1, 0, 1); /* up1_r 24+res */
      prism_dispatch_conv(device, cb, s, 16, &s->nn_s1a, &s->nn_s0,  &s->nn_u0,  pw2,  ph2,  pw,   ph,   24, 24, 1, 1, 0); /* up0_p 24+24->24 */
      prism_dispatch_conv(device, cb, s, 17, &s->nn_u0,  &s->nn_u0,  &s->nn_s0,  pw,   ph,   pw,   ph,   24, 0,  1, 0, 1); /* up0_r 24+res */
      prism_dispatch_conv(device, cb, s, 18, &s->nn_s0,  NULL,       &s->nn_res, pw,   ph,   pw,   ph,   24, 0,  0, 0, 0); /* head  24->12 linear */
   } else if (s->nn_ver == 7u || s->nn_ver == 8u) {
      /* PRSN v7 (K2-Flash 367K, 3ch) / PRSN v8 (K2-Temporal SR 368K, 12ch 2x2 HR-History):
       * Identical 16-layer backbone + true 2x2 sub-pixel 12ch HR residual head! */
      uint32_t pw8 = pw / 8u, ph8 = ph / 8u;
      uint32_t pw16 = pw / 16u, ph16 = ph / 16u;
      uint32_t in_c0 = (s->nn_ver == 8u) ? 12u : 3u;
      prism_dispatch_conv(device, cb, s,  0, &s->nn_lr0, NULL,       &s->nn_s0,  pw,   ph,   pw,   ph,   in_c0, 0,  1, 0, 0); /* enc0   3/12->16 -> s0 */
      prism_dispatch_conv(device, cb, s,  1, &s->nn_s0,  NULL,       &s->nn_s1b, pw,   ph,   pw2,  ph2,  16, 0,  1, 0, 0); /* down1  16->32 */
      prism_dispatch_conv(device, cb, s,  2, &s->nn_s1b, &s->nn_s1b, &s->nn_s1a, pw2,  ph2,  pw2,  ph2,  32, 0,  1, 0, 1); /* enc1_r 32+res -> s1 */
      prism_dispatch_conv(device, cb, s,  3, &s->nn_s1a, NULL,       &s->nn_ba,  pw2,  ph2,  pw4,  ph4,  32, 0,  1, 0, 0); /* down2  32->48 */
      prism_dispatch_conv(device, cb, s,  4, &s->nn_ba,  &s->nn_ba,  &s->nn_bb,  pw4,  ph4,  pw4,  ph4,  48, 0,  1, 0, 1); /* enc2_r 48+res -> s2 */
      prism_dispatch_conv(device, cb, s,  5, &s->nn_bb,  NULL,       &s->nn_s3a, pw4,  ph4,  pw8,  ph8,  48, 0,  1, 0, 0); /* down3  48->64 -> s3 */
      prism_dispatch_conv(device, cb, s,  6, &s->nn_s3a, NULL,       &s->nn_l4a, pw8,  ph8,  pw16, ph16, 64, 0,  1, 0, 0); /* down4  64->80 */
      struct tu_prism_img *last_b = &s->nn_l4a;
      for (uint32_t bi = 0; bi < 4u; bi++) {
         struct tu_prism_img *src_b = (bi & 1u) ? &s->nn_l4b : &s->nn_l4a;
         struct tu_prism_img *dst_b = (bi & 1u) ? &s->nn_l4a : &s->nn_l4b;
         prism_dispatch_conv(device, cb, s, 7u + bi, src_b, src_b, dst_b, pw16, ph16, pw16, ph16, 80, 0, 1, 0, 1); /* bot0..3 */
         last_b = dst_b;
      }
      prism_dispatch_conv(device, cb, s, 11, last_b,     &s->nn_s3a, &s->nn_s3b, pw16, ph16, pw8,  ph8,  80, 64, 1, 1, 0); /* up3_p 80+64->48 */
      prism_dispatch_conv(device, cb, s, 12, &s->nn_s3b, &s->nn_bb,  &s->nn_ba,  pw8,  ph8,  pw4,  ph4,  48, 48, 1, 1, 0); /* up2_p 48+48->32 */
      prism_dispatch_conv(device, cb, s, 13, &s->nn_ba,  &s->nn_s1a, &s->nn_s1b, pw4,  ph4,  pw2,  ph2,  32, 32, 1, 1, 0); /* up1_p 32+32->16 */
      prism_dispatch_conv(device, cb, s, 14, &s->nn_s1b, &s->nn_s0,  &s->nn_u0,  pw2,  ph2,  pw,   ph,   16, 16, 1, 1, 0); /* up0_p 16+16->16 */
      prism_dispatch_conv(device, cb, s, 15, &s->nn_u0,  NULL,       &s->nn_res, pw,   ph,   pw,   ph,   16, 0,  0, 0, 0); /* head  16->12 linear */
   } else if (s->nn_ver == 3u || s->nn_ver == 4u || s->nn_ver == 5u) {
      /* PRSN v3: 27L (10.49M) | PRSN v4: 16L (1.18M) | PRSN v5: 15L (401K) */
      uint32_t pw8 = pw / 8u, ph8 = ph / 8u;
      uint32_t pw16 = pw / 16u, ph16 = ph / 16u;
      uint32_t c2 = (s->nn_ver == 5u) ? 48u : 64u;
      uint32_t c3 = (s->nn_ver == 5u) ? 64u : 128u;
      uint32_t bot_c = (s->nn_ver == 3u) ? 256u : ((s->nn_ver == 5u) ? 80u : 128u);
      uint32_t n_bot = (s->nn_ver == 3u) ? 17u : ((s->nn_ver == 5u) ? 5u : 6u);
      prism_dispatch_conv(device, cb, s, 0, &s->nn_lr0, NULL,       &s->nn_s0,  pw,  ph,  pw,   ph,   3,  0, 1, 0, 0); /* enc0 */
      prism_dispatch_conv(device, cb, s, 1, &s->nn_s0,  NULL,       &s->nn_s1a, pw,  ph,  pw2,  ph2,  16, 0, 1, 0, 0); /* down1 */
      prism_dispatch_conv(device, cb, s, 2, &s->nn_s1a, NULL,       &s->nn_bb,  pw2, ph2, pw4,  ph4,  32, 0, 1, 0, 0); /* down2 -> s2(bb) */
      prism_dispatch_conv(device, cb, s, 3, &s->nn_bb,  NULL,       &s->nn_s3a, pw4, ph4, pw8,  ph8,  c2, 0, 1, 0, 0); /* down3 -> s3a */
      prism_dispatch_conv(device, cb, s, 4, &s->nn_s3a, NULL,       &s->nn_l4a, pw8, ph8, pw16, ph16, c3, 0, 1, 0, 0); /* down4 -> l4a */
      struct tu_prism_img *last_b = &s->nn_l4a;
      for (uint32_t bi = 0; bi < n_bot; bi++) {
         struct tu_prism_img *src_b = (bi & 1u) ? &s->nn_l4b : &s->nn_l4a;
         struct tu_prism_img *dst_b = (bi & 1u) ? &s->nn_l4a : &s->nn_l4b;
         prism_dispatch_conv(device, cb, s, 5u + bi, src_b, src_b, dst_b, pw16, ph16, pw16, ph16, bot_c, 0, 1, 0, 1);
         last_b = dst_b;
      }
      uint32_t base_up = 5u + n_bot;
      prism_dispatch_conv(device, cb, s, base_up + 0u, last_b,    &s->nn_s3a, &s->nn_s3b, pw16, ph16, pw8, ph8, bot_c, c3, 1, 1, 0); /* up3_p */
      prism_dispatch_conv(device, cb, s, base_up + 1u, &s->nn_s3b, &s->nn_bb,  &s->nn_ba,  pw8,  ph8,  pw4, ph4, c3,    c2, 1, 1, 0); /* up2_p */
      prism_dispatch_conv(device, cb, s, base_up + 2u, &s->nn_ba,  &s->nn_s1a, &s->nn_s1b, pw4,  ph4,  pw2, ph2, c2,    32, 1, 1, 0); /* up1_p */
      prism_dispatch_conv(device, cb, s, base_up + 3u, &s->nn_s1b, &s->nn_s0,  &s->nn_u0,  pw2,  ph2,  pw,  ph,  32,    16, 1, 1, 0); /* up0_p */
      prism_dispatch_conv(device, cb, s, base_up + 4u, &s->nn_u0,  NULL,       &s->nn_res, pw,   ph,   pw,  ph,  16,    0,  0, 0, 0); /* head */
   } else {
      /* 1..11: Exact PRISM-SR-UNet v2 graph (158,492 FP16 params) */
      prism_dispatch_conv(device, cb, s, 0,  &s->nn_lr0, NULL,       &s->nn_s0,  pw,  ph,  pw,  ph,  3,  0,  1, 0, 0); /* enc0 */
      prism_dispatch_conv(device, cb, s, 1,  &s->nn_s0,  NULL,       &s->nn_s1a, pw,  ph,  pw2, ph2, 16, 0,  1, 0, 0); /* down1 */
      prism_dispatch_conv(device, cb, s, 2,  &s->nn_s1a, &s->nn_s1a, &s->nn_s1b, pw2, ph2, pw2, ph2, 32, 0,  1, 0, 1); /* enc1 + res */
      prism_dispatch_conv(device, cb, s, 3,  &s->nn_s1b, NULL,       &s->nn_ba,  pw2, ph2, pw4, ph4, 32, 0,  1, 0, 0); /* down2 */
      prism_dispatch_conv(device, cb, s, 4,  &s->nn_ba,  &s->nn_ba,  &s->nn_bb,  pw4, ph4, pw4, ph4, 64, 0,  1, 0, 1); /* bot1 + res */
      prism_dispatch_conv(device, cb, s, 5,  &s->nn_bb,  &s->nn_bb,  &s->nn_ba,  pw4, ph4, pw4, ph4, 64, 0,  1, 0, 1); /* bot2 + res */
      prism_dispatch_conv(device, cb, s, 6,  &s->nn_ba,  &s->nn_ba,  &s->nn_bb,  pw4, ph4, pw4, ph4, 64, 0,  1, 0, 1); /* bot3 + res */
      prism_dispatch_conv(device, cb, s, 7,  &s->nn_bb,  &s->nn_s1b, &s->nn_s1a, pw4, ph4, pw2, ph2, 64, 32, 1, 1, 0); /* up1_p concat */
      prism_dispatch_conv(device, cb, s, 8,  &s->nn_s1a, &s->nn_s1a, &s->nn_s1b, pw2, ph2, pw2, ph2, 32, 0,  1, 0, 1); /* up1_r + res */
      prism_dispatch_conv(device, cb, s, 9,  &s->nn_s1b, &s->nn_s0,  &s->nn_u0,  pw2, ph2, pw,  ph,  32, 16, 1, 1, 0); /* up0_p concat */
      prism_dispatch_conv(device, cb, s, 10, &s->nn_u0,  NULL,       &s->nn_res, pw,  ph,  pw,  ph,  16, 0,  0, 0, 0); /* head (linear) */
   }
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdPrismExecuteCHROMA(VkCommandBuffer commandBuffer,
                         uint64_t session,
                         const tu_prism_execute_info *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   if (!pInfo || !pInfo->srcColorView || !pInfo->dstColorView)
      return;

   struct tu_device *device = cmd->device;
   mtx_lock(&device->prism.mtx);
   struct tu_prism_session *s = prism_lookup_session(device, session);
   mtx_unlock(&device->prism.mtx);
   if (!s)
      return;

   uint32_t sw = pInfo->srcExtent.width ? pInfo->srcExtent.width : s->max_src_w;
   uint32_t sh = pInfo->srcExtent.height ? pInfo->srcExtent.height : s->max_src_h;
   uint32_t dw = pInfo->dstExtent.width ? pInfo->dstExtent.width : s->max_dst_w;
   uint32_t dh = pInfo->dstExtent.height ? pInfo->dstExtent.height : s->max_dst_h;
   if (sw > s->max_src_w) sw = s->max_src_w;
   if (sh > s->max_src_h) sh = s->max_src_h;
   if (dw > s->max_dst_w) dw = s->max_dst_w;
   if (dh > s->max_dst_h) dh = s->max_dst_h;
   uint32_t fw = (sw + 7u) / 8u;
   uint32_t fh = (sh + 7u) / 8u;

   /* Zero-Reset DRS: derive exact active sub-rect UV scale from bound src image extent */
   VK_FROM_HANDLE(tu_image_view, src_iv, pInfo->srcColorView);
   float uv_sx = 1.0f, uv_sy = 1.0f;
   if (src_iv && src_iv->image && src_iv->image->vk.extent.width > 0u && src_iv->image->vk.extent.height > 0u) {
      uv_sx = (float)sw / (float)src_iv->image->vk.extent.width;
      uv_sy = (float)sh / (float)src_iv->image->vk.extent.height;
      if (uv_sx > 1.0f) uv_sx = 1.0f;
      if (uv_sy > 1.0f) uv_sy = 1.0f;
   }

   VkImageView tb_ui_view_exec = VK_NULL_HANDLE;
   if (pInfo->flags & PRISM_FLAG_UI_OVERLAY) {
      mtx_lock(&device->prism.mtx);
      tb_ui_view_exec = device->prism.trackb_view[3];
      mtx_unlock(&device->prism.mtx);
   }

   bool do_reset = ((pInfo->flags & PRISM_FLAG_RESET_HISTORY) != 0) || !s->history_valid;
   if (do_reset)
      s->resets++;

   uint32_t cur = s->ping & 1u;
   uint32_t prv = cur ^ 1u;
   bool is_fg = (pInfo->flags & PRISM_FLAG_GENERATE_FRAME) != 0;

   struct tu_saved_compute_state saved;
   tu_save_compute_state(cmd, &saved);

   if (is_fg) {
      bool use_mv_fg = ((pInfo->flags & PRISM_FLAG_USE_MV) != 0) && pInfo->motionVectorView != VK_NULL_HANDLE;
      VkImageView mv_view = use_mv_fg ? pInfo->motionVectorView : s->flow_smooth.view;
      bool fg_has_dep = s->fg_depth_valid[cur] && s->fg_depth_valid[prv];
      VkImageView cur_dep_view = fg_has_dep ? s->depth_hist[cur].view : s->hi_hist[cur].view;
      VkImageView prv_dep_view = fg_has_dep ? s->depth_hist[prv].view : s->hi_hist[cur].view;

      if (!s->scd_valid) {
         prism_img_barrier(device, commandBuffer, s->scd_img.image,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           0, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
         s->scd_valid = true;
      }

      bool use_hudless_fg = ((pInfo->flags & PRISM_FLAG_HUDLESS) != 0) &&
                            pInfo->hudlessView != VK_NULL_HANDLE &&
                            pInfo->srcColorView != VK_NULL_HANDLE;
      bool use_ui_ov_fg = ((pInfo->flags & PRISM_FLAG_UI_OVERLAY) != 0) &&
                          tb_ui_view_exec != VK_NULL_HANDLE;
      uint32_t fg_flags = pInfo->flags;
      if (!use_mv_fg)
         fg_flags &= ~PRISM_FLAG_USE_MV;
      if (!use_hudless_fg)
         fg_flags &= ~PRISM_FLAG_HUDLESS;
      if (!use_ui_ov_fg)
         fg_flags &= ~PRISM_FLAG_UI_OVERLAY;
      struct prism_fg_args pc = {
         .dst_w = dw,
         .dst_h = dh,
         .inv_dst_w = 1.0f / (float)dw,
         .inv_dst_h = 1.0f / (float)dh,
         .alpha = pInfo->interpAlpha > 0.0f ? pInfo->interpAlpha : 0.5f,
         .mv_scale_x = (use_mv_fg && pInfo->mvScaleX != 0.0f) ? pInfo->mvScaleX : 1.0f,
         .mv_scale_y = (use_mv_fg && pInfo->mvScaleY != 0.0f) ? pInfo->mvScaleY : 1.0f,
         .flags = fg_flags,
         .src_w = sw,
         .src_h = sh,
         .inv_src_w = 1.0f / (float)sw,
         .inv_src_h = 1.0f / (float)sh,
         .has_depth = fg_has_dep ? 1u : 0u,
         .flow_w = fw,
         .flow_h = fh,
         .pad0 = 0u,
      };

      /* Route F3 Neural MFG fast path (PRISM-FG K2, PRFG v1, 2x/3x/4x Dual-Mode):
       * Replaces 4-pass heuristic warp+pyr+inpaint with 9L cached Track-A FlowHead +
       * 11L SynthHead + 1 fused full-res composite (with fused Track B HR HUD-less UI)! */
      const char *nn_fg_env = getenv("PRISM_NN_FG");
      bool use_nn_fg = s->fg_nn_ready && !(nn_fg_env && nn_fg_env[0] == '0');
      if (use_nn_fg) {
         uint32_t fgfw = s->fg_fw, fgfh = s->fg_fh;
         uint32_t fgsw = s->fg_sw, fgsh = s->fg_sh;
         if (!use_mv_fg) {
            bool reuse_fl = s->fg_nn_flow_valid && (s->fg_nn_flow_frame == s->frames_exec);
            if (!reuse_fl) {
               /* Stage 1 (Track A, cached once per real frame): FlowHead input + 9L UNet */
               prism_arr_barrier(device, commandBuffer, s->fg_fl_in.image, 2u,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                 0, VK_ACCESS_2_SHADER_WRITE_BIT,
                                 VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
               VkDescriptorImageInfo df_p = { s->linear_sampler, s->hi_hist[prv].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
               VkDescriptorImageInfo df_c = { s->linear_sampler, s->hi_hist[cur].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
               VkDescriptorImageInfo df_m = { s->linear_sampler, mv_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
               VkDescriptorImageInfo df_o = { VK_NULL_HANDLE, s->fg_fl_in.view, VK_IMAGE_LAYOUT_GENERAL };
               VkWriteDescriptorSet w_flin[4] = {
                  { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &df_p },
                  { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &df_c },
                  { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &df_m },
                  { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &df_o },
               };
               struct prism_fg_args fpc_in = pc;
               fpc_in.dst_w = fgfw; fpc_in.dst_h = fgfh;
               fpc_in.inv_dst_w = 1.0f / (float)fgfw; fpc_in.inv_dst_h = 1.0f / (float)fgfh;
               device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_fg_flow_in);
               device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_fg_flow_in, 0, 4, w_flin);
               device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_fg_flow_in, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc_in), &fpc_in);
               device->vk.dispatch_table.CmdDispatch(commandBuffer, (fgfw + 7u) / 8u, (fgfh + 7u) / 8u, 1);
               prism_arr_barrier(device, commandBuffer, s->fg_fl_in.image, 2u,
                                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

               uint32_t fw2 = fgfw / 2u, fh2 = fgfh / 2u;
               uint32_t fw4 = fgfw / 4u, fh4 = fgfh / 4u;
               uint32_t fw8 = fgfw / 8u, fh8 = fgfh / 8u;
               device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_conv);
               prism_dispatch_fg_conv(device, commandBuffer, s, 0, &s->fg_fl_in,  NULL,          &s->fg_fl_s0,  fgfw, fgfh, fgfw, fgfh, 8,  0,  1, 0, 0);
               prism_dispatch_fg_conv(device, commandBuffer, s, 1, &s->fg_fl_s0,  NULL,          &s->fg_fl_s1a, fgfw, fgfh, fw2,  fh2,  16, 0,  1, 0, 0);
               prism_dispatch_fg_conv(device, commandBuffer, s, 2, &s->fg_fl_s1a, NULL,          &s->fg_fl_s2a, fw2,  fh2,  fw4,  fh4,  32, 0,  1, 0, 0);
               prism_dispatch_fg_conv(device, commandBuffer, s, 3, &s->fg_fl_s2a, NULL,          &s->fg_fl_s3a, fw4,  fh4,  fw8,  fh8,  48, 0,  1, 0, 0);
               prism_dispatch_fg_conv(device, commandBuffer, s, 4, &s->fg_fl_s3a, &s->fg_fl_s3a, &s->fg_fl_s3b, fw8,  fh8,  fw8,  fh8,  64, 0,  1, 0, 1);
               prism_dispatch_fg_conv(device, commandBuffer, s, 5, &s->fg_fl_s3b, &s->fg_fl_s2a, &s->fg_fl_s2b, fw8,  fh8,  fw4,  fh4,  64, 48, 1, 1, 0);
               prism_dispatch_fg_conv(device, commandBuffer, s, 6, &s->fg_fl_s2b, &s->fg_fl_s1a, &s->fg_fl_s1b, fw4,  fh4,  fw2,  fh2,  48, 32, 1, 1, 0);
               prism_dispatch_fg_conv(device, commandBuffer, s, 7, &s->fg_fl_s1b, &s->fg_fl_s0,  &s->fg_fl_u0,  fw2,  fh2,  fgfw, fgfh, 32, 16, 1, 1, 0);
               prism_dispatch_fg_conv(device, commandBuffer, s, 8, &s->fg_fl_u0,  NULL,          &s->fg_fl_out, fgfw, fgfh, fgfw, fgfh, 16, 0,  0, 0, 0);
               s->fg_nn_flow_valid = true;
               s->fg_nn_flow_init = true;
               s->fg_nn_flow_frame = s->frames_exec;
            }
         } else if (!s->fg_nn_flow_init) {
            prism_arr_barrier(device, commandBuffer, s->fg_fl_out.image, 1u,
                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              0, VK_ACCESS_2_SHADER_READ_BIT,
                              VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
            s->fg_nn_flow_init = true;
         }

         /* Stage 2 (Track A & B): SynthHead 12ch input packer + 11L UNet at fgsw x fgsh */
         prism_arr_barrier(device, commandBuffer, s->fg_sy_in.image, 3u,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                           0, VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
         VkDescriptorImageInfo ds_p = { s->linear_sampler, s->hi_hist[prv].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo ds_c = { s->linear_sampler, s->hi_hist[cur].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo ds_m = { s->linear_sampler, mv_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo ds_f = { s->linear_sampler, s->fg_fl_out.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo ds_o = { VK_NULL_HANDLE, s->fg_sy_in.view, VK_IMAGE_LAYOUT_GENERAL };
         VkWriteDescriptorSet w_syin[5] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ds_p },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ds_c },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ds_m },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ds_f },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ds_o },
         };
         struct prism_fg_args spc_in = pc;
         spc_in.dst_w = fgsw; spc_in.dst_h = fgsh;
         spc_in.inv_dst_w = 1.0f / (float)fgsw; spc_in.inv_dst_h = 1.0f / (float)fgsh;
         spc_in.flow_w = fgfw; spc_in.flow_h = fgfh;
         device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_fg_synth_in);
         device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_fg_synth_in, 0, 5, w_syin);
         device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_fg_synth_in, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc_in), &spc_in);
         device->vk.dispatch_table.CmdDispatch(commandBuffer, (fgsw + 7u) / 8u, (fgsh + 7u) / 8u, 1);
         prism_arr_barrier(device, commandBuffer, s->fg_sy_in.image, 3u,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

         uint32_t sw2 = fgsw / 2u, sh2 = fgsh / 2u;
         uint32_t sw4 = fgsw / 4u, sh4 = fgsh / 4u;
         uint32_t sw8 = fgsw / 8u, sh8 = fgsh / 8u;
         device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_conv);
         prism_dispatch_fg_conv(device, commandBuffer, s,  9, &s->fg_sy_in,  NULL,          &s->fg_sy_s0,  fgsw, fgsh, fgsw, fgsh, 12, 0,  1, 0, 0);
         prism_dispatch_fg_conv(device, commandBuffer, s, 10, &s->fg_sy_s0,  NULL,          &s->fg_sy_s1a, fgsw, fgsh, sw2,  sh2,  20, 0,  1, 0, 0);
         prism_dispatch_fg_conv(device, commandBuffer, s, 11, &s->fg_sy_s1a, NULL,          &s->fg_sy_s2a, sw2,  sh2,  sw4,  sh4,  32, 0,  1, 0, 0);
         prism_dispatch_fg_conv(device, commandBuffer, s, 12, &s->fg_sy_s2a, NULL,          &s->fg_sy_s3a, sw4,  sh4,  sw8,  sh8,  48, 0,  1, 0, 0);
         prism_dispatch_fg_conv(device, commandBuffer, s, 13, &s->fg_sy_s3a, &s->fg_sy_s3a, &s->fg_sy_s3b, sw8,  sh8,  sw8,  sh8,  64, 0,  1, 0, 1);
         prism_dispatch_fg_conv(device, commandBuffer, s, 14, &s->fg_sy_s3b, &s->fg_sy_s3b, &s->fg_sy_s3a, sw8,  sh8,  sw8,  sh8,  64, 0,  1, 0, 1);
         prism_dispatch_fg_conv(device, commandBuffer, s, 15, &s->fg_sy_s3a, &s->fg_sy_s2a, &s->fg_sy_s2b, sw8,  sh8,  sw4,  sh4,  64, 48, 1, 1, 0);
         prism_dispatch_fg_conv(device, commandBuffer, s, 16, &s->fg_sy_s2b, &s->fg_sy_s1a, &s->fg_sy_s1b, sw4,  sh4,  sw2,  sh2,  48, 32, 1, 1, 0);
         prism_dispatch_fg_conv(device, commandBuffer, s, 17, &s->fg_sy_s1b, &s->fg_sy_s0,  &s->fg_sy_u0a, sw2,  sh2,  fgsw, fgsh, 32, 20, 1, 1, 0);
         prism_dispatch_fg_conv(device, commandBuffer, s, 18, &s->fg_sy_u0a, &s->fg_sy_u0a, &s->fg_sy_u0b, fgsw, fgsh, fgsw, fgsh, 20, 0,  1, 0, 1);
         prism_dispatch_fg_conv(device, commandBuffer, s, 19, &s->fg_sy_u0b, NULL,          &s->fg_sy_out, fgsw, fgsh, fgsw, fgsh, 20, 0,  0, 0, 0);

         /* Stage 3: Single fused full-res neural composite (with dual-depth guard + native Track B Alpha UI) */
         struct prism_fg_args cpc = pc;
         cpc.flow_w = fgfw;
         cpc.flow_h = fgfh;
         cpc.pad0 = (fgsw & 0xffffu) | ((fgsh & 0xffffu) << 16u);
         VkDescriptorImageInfo dc_p   = { s->linear_sampler, s->hi_hist[prv].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_c   = { s->linear_sampler, s->hi_hist[cur].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_m   = { s->linear_sampler, mv_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_fl  = { s->linear_sampler, s->fg_fl_out.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_sy  = { s->linear_sampler, s->fg_sy_out.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_scd = { s->linear_sampler, s->scd_img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_hud = { s->linear_sampler, pInfo->srcColorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_hl  = { s->linear_sampler, use_hudless_fg ? pInfo->hudlessView : pInfo->srcColorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_sr  = { s->linear_sampler, (use_hudless_fg && s->fg_sr_hud_view) ? s->fg_sr_hud_view : pInfo->srcColorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_dst = { VK_NULL_HANDLE, pInfo->dstColorView, VK_IMAGE_LAYOUT_GENERAL };
         VkDescriptorImageInfo dc_cd  = { s->linear_sampler, cur_dep_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_pd  = { s->linear_sampler, prv_dep_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo dc_ui  = { s->linear_sampler, use_ui_ov_fg ? tb_ui_view_exec : pInfo->srcColorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkWriteDescriptorSet w_nc[13] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_p },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_c },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_m },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_fl },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_sy },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_scd },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_hud },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_hl },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_sr },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &dc_dst },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_cd },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_pd },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 12, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dc_ui },
         };
         device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_fg_neural_comp);
         device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_fg_neural_comp, 0, 13, w_nc);
         device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_fg_neural_comp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
         device->vk.dispatch_table.CmdDispatch(commandBuffer, (dw + 7u) / 8u, (dh + 7u) / 8u, 1);
         s->frames_gen++;
         tu_restore_compute_state(cmd, &saved);
         return;
      }

      /* Step 1: Reset indirect header; run fg_dilate ONLY ONCE per real frame (reused on 3x/4x MFG sub-frames!) */
      bool reuse_dilated = s->fg_dilated_valid && (s->fg_dilated_frame == s->frames_exec) &&
                           (s->fg_dilated_mv_view == mv_view);
      const uint32_t ind_init[4] = { 0u, 1u, 1u, 0u };
      VkBufferMemoryBarrier2 bb_rst = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = s->fg_ind_buf.buffer,
         .offset = 0,
         .size = sizeof(ind_init),
      };
      VkImageMemoryBarrier2 ib_dil = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = s->flow_dilated.image,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      VkDependencyInfo dep_rst = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb_rst,
         .imageMemoryBarrierCount = reuse_dilated ? 0u : 1u,
         .pImageMemoryBarriers = reuse_dilated ? NULL : &ib_dil,
      };
      device->vk.dispatch_table.CmdPipelineBarrier2(commandBuffer, &dep_rst);
      device->vk.dispatch_table.CmdUpdateBuffer(commandBuffer, s->fg_ind_buf.buffer, 0, sizeof(ind_init), ind_init);
      if (!reuse_dilated) {
         VkDescriptorImageInfo d_mvd_in  = { s->linear_sampler, mv_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo d_mvd_dep = { s->linear_sampler, cur_dep_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo d_mvd_out = { VK_NULL_HANDLE, s->flow_dilated.view, VK_IMAGE_LAYOUT_GENERAL };
         VkWriteDescriptorSet w_dil[3] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_mvd_in },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_mvd_dep },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_mvd_out },
         };
         device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_fg_dilate);
         device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_fg_dilate, 0, 3, w_dil);
         device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_fg_dilate, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
         device->vk.dispatch_table.CmdDispatch(commandBuffer, (fw + 7u) / 8u, (fh + 7u) / 8u, 1);
         s->fg_dilated_valid = true;
         s->fg_dilated_frame = s->frames_exec;
         s->fg_dilated_mv_view = mv_view;
      }

      /* Single merged barrier: (optional flow_dilated) + fg_ind_buf + fg_work + pyr0 */
      VkImageMemoryBarrier2 ib_pre[3] = {
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .srcAccessMask = 0,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
           .newLayout = VK_IMAGE_LAYOUT_GENERAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_work.image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .srcAccessMask = 0,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
           .newLayout = VK_IMAGE_LAYOUT_GENERAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_inpaint[0].image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT, .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
           .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->flow_dilated.image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
      };
      VkBufferMemoryBarrier2 bb_init = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = s->fg_ind_buf.buffer,
         .offset = 0,
         .size = sizeof(ind_init),
      };
      VkDependencyInfo dep_init = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb_init,
         .imageMemoryBarrierCount = reuse_dilated ? 2u : 3u,
         .pImageMemoryBarriers = ib_pre,
      };
      device->vk.dispatch_table.CmdPipelineBarrier2(commandBuffer, &dep_init);

      /* Step 2: Dual-candidate warp + fused Track B HUD-less HR UI stamping! */
      VkDescriptorImageInfo di_prev = { s->linear_sampler, s->hi_hist[prv].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_curr = { s->linear_sampler, s->hi_hist[cur].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_mvc  = { s->linear_sampler, mv_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_mvd  = { s->linear_sampler, s->flow_dilated.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_cdep = { s->linear_sampler, cur_dep_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_pdep = { s->linear_sampler, prv_dep_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_scd  = { s->linear_sampler, s->scd_img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_work = { VK_NULL_HANDLE, s->fg_work.view, VK_IMAGE_LAYOUT_GENERAL };
      VkDescriptorImageInfo di_dst  = { VK_NULL_HANDLE, pInfo->dstColorView, VK_IMAGE_LAYOUT_GENERAL };
      VkDescriptorImageInfo di_p0w  = { VK_NULL_HANDLE, s->fg_inpaint[0].view, VK_IMAGE_LAYOUT_GENERAL };
      VkDescriptorBufferInfo db_ind = { s->fg_ind_buf.buffer, 0, s->fg_ind_buf.size };
      VkDescriptorImageInfo di_hud  = { s->linear_sampler, pInfo->srcColorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_hl   = { s->linear_sampler, use_hudless_fg ? pInfo->hudlessView : pInfo->srcColorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo di_sr   = { s->linear_sampler, (use_hudless_fg && s->fg_sr_hud_view) ? s->fg_sr_hud_view : pInfo->srcColorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkWriteDescriptorSet writes[14] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_prev },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_curr },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_mvc },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_mvd },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_cdep },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_pdep },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_scd },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_work },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_dst },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_p0w },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db_ind },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_hud },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 12, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_hl },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 13, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sr },
      };
      device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_fg);
      device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_fg, 0, 14, writes);
      device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_fg, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      device->vk.dispatch_table.CmdDispatch(commandBuffer, (dw + 7u) / 8u, (dh + 7u) / 8u, 1);

      /* Single combined barrier for fg_work + pyr0 + pyr1..3 + indirect buffer */
      VkImageMemoryBarrier2 ib_post[5] = {
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT, .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
           .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_work.image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT, .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
           .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_inpaint[0].image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .srcAccessMask = 0,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
           .newLayout = VK_IMAGE_LAYOUT_GENERAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_inpaint[1].image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .srcAccessMask = 0,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
           .newLayout = VK_IMAGE_LAYOUT_GENERAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_inpaint[2].image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .srcAccessMask = 0,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
           .newLayout = VK_IMAGE_LAYOUT_GENERAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_inpaint[3].image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
      };
      VkBufferMemoryBarrier2 bb_ind = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = s->fg_ind_buf.buffer,
         .offset = 0,
         .size = s->fg_ind_buf.size,
      };
      VkDependencyInfo dep_post = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb_ind,
         .imageMemoryBarrierCount = 5,
         .pImageMemoryBarriers = ib_post,
      };
      device->vk.dispatch_table.CmdPipelineBarrier2(commandBuffer, &dep_post);

      /* Step 3: Single fused dispatch pyr0 -> pyr1/2/3 (early-exits when indX == 0) */
      uint32_t p0w = (dw + 7u) / 8u, p0h = (dh + 7u) / 8u;
      struct prism_fg_args ppc = pc;
      ppc.dst_w = p0w;
      ppc.dst_h = p0h;
      ppc.inv_dst_w = 1.0f / (float)p0w;
      ppc.inv_dst_h = 1.0f / (float)p0h;
      VkDescriptorImageInfo d_pr0 = { s->linear_sampler, s->fg_inpaint[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_pr1 = { VK_NULL_HANDLE, s->fg_inpaint[1].view, VK_IMAGE_LAYOUT_GENERAL };
      VkDescriptorImageInfo d_pr2 = { VK_NULL_HANDLE, s->fg_inpaint[2].view, VK_IMAGE_LAYOUT_GENERAL };
      VkDescriptorImageInfo d_pr3 = { VK_NULL_HANDLE, s->fg_inpaint[3].view, VK_IMAGE_LAYOUT_GENERAL };
      VkWriteDescriptorSet w_pyr[5] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_pr0 },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_pr1 },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_pr2 },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_pr3 },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db_ind },
      };
      device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_fg_pyr);
      device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_fg_pyr, 0, 5, w_pyr);
      device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_fg_pyr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
      device->vk.dispatch_table.CmdDispatch(commandBuffer, (p0w + 7u) / 8u, (p0h + 7u) / 8u, 1);

      /* Transition pyr1..3 + ensure dstOut write visibility before indirect patch */
      VkImageMemoryBarrier2 ib_inp[3] = {
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT, .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
           .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_inpaint[1].image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT, .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
           .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_inpaint[2].image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
         { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT, .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
           .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
           .image = s->fg_inpaint[3].image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
      };
      VkDependencyInfo dep_inp = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 3,
         .pImageMemoryBarriers = ib_inp,
      };
      device->vk.dispatch_table.CmdPipelineBarrier2(commandBuffer, &dep_inp);

      /* Step 4: Indirect hole-tile-only FSR 3.0 inpainting composite */
      VkDescriptorImageInfo d_iw = { s->linear_sampler, s->fg_work.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_p0 = { s->linear_sampler, s->fg_inpaint[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_p1 = { s->linear_sampler, s->fg_inpaint[1].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_p2 = { s->linear_sampler, s->fg_inpaint[2].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_p3 = { s->linear_sampler, s->fg_inpaint[3].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_dst = { VK_NULL_HANDLE, pInfo->dstColorView, VK_IMAGE_LAYOUT_GENERAL };
      VkWriteDescriptorSet w_inp[7] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_iw },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_p0 },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_p1 },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_p2 },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_p3 },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_dst },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db_ind },
      };
      device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_fg_inpaint);
      device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_fg_inpaint, 0, 7, w_inp);
      device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_fg_inpaint, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      device->vk.dispatch_table.CmdDispatchIndirect(commandBuffer, s->fg_ind_buf.buffer, 0);

      /* Track B HUD-less UI stamping is now fused into prism_fg_warp (Step 2) — zero extra full-res pass! */
      s->frames_gen++;
      tu_restore_compute_state(cmd, &saved);
      return;
   }

   /* Advance ping-pong only on real frame TSR execution; invalidate cached FG dilation & neural flow */
   s->fg_dilated_valid = false;
   s->fg_nn_flow_valid = false;
   cur = (s->ping + 1u) & 1u;
   prv = cur ^ 1u;
   s->ping = cur;

   /* Snapshot linear depth at half-res for Track B FSR 3.0 disocclusion checks */
   if (((pInfo->flags & PRISM_FLAG_USE_DEPTH) != 0) && pInfo->depthView != VK_NULL_HANDLE) {
      uint32_t dhw = (sw + 1u) / 2u;
      uint32_t dhh = (sh + 1u) / 2u;
      if (dhw > s->half_w) dhw = s->half_w;
      if (dhh > s->half_h) dhh = s->half_h;
      prism_img_barrier(device, commandBuffer, s->depth_hist[cur].image,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      VkDescriptorImageInfo d_ds_in  = { s->linear_sampler, pInfo->depthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_ds_out = { VK_NULL_HANDLE, s->depth_hist[cur].view, VK_IMAGE_LAYOUT_GENERAL };
      VkWriteDescriptorSet w_dep[2] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_ds_in },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_ds_out },
      };
      struct prism_luma_args dpc = {
         .dst_w = dhw, .dst_h = dhh,
         .inv_dst_w = 1.0f / (float)dhw,
         .inv_dst_h = 1.0f / (float)dhh,
      };
      device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_luma_ds);
      device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_luma_ds, 0, 2, w_dep);
      device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_luma_ds, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
      device->vk.dispatch_table.CmdDispatch(commandBuffer, (dhw + 7u) / 8u, (dhh + 7u) / 8u, 1);
      prism_img_barrier(device, commandBuffer, s->depth_hist[cur].image,
                        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      s->fg_depth_valid[cur] = true;
   } else {
      s->fg_depth_valid[cur] = false;
   }
   if (do_reset)
      s->fg_depth_valid[prv] = false;

   bool use_mv = ((pInfo->flags & PRISM_FLAG_USE_MV) != 0) && pInfo->motionVectorView != VK_NULL_HANDLE;
   const char *enh_env = getenv("PRISM_ENH");
   bool want_enh = ((pInfo->flags & PRISM_FLAG_ENHANCE) != 0) || (enh_env && enh_env[0] != '0');
   int upload_enh_slot = -1;
   bool ran_npu_flow = false;

   /* Run luma downsample whenever we need optical flow OR async NPU image enhancement */
   if (!use_mv || (want_enh && s->npu_enabled && s->npu_thread_started)) {
      prism_img_barrier(device, commandBuffer, s->luma[cur].image,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                        0, VK_ACCESS_2_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      VkDescriptorImageInfo d_src  = { s->linear_sampler, pInfo->srcColorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_luma = { VK_NULL_HANDLE, s->luma[cur].view, VK_IMAGE_LAYOUT_GENERAL };
      VkWriteDescriptorSet w_luma[2] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_src },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_luma },
      };
      struct prism_luma_args lpc = {
         .dst_w = sw, .dst_h = sh,
         .inv_dst_w = uv_sx / (float)sw,
         .inv_dst_h = uv_sy / (float)sh,
      };
      device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_luma);
      device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_luma, 0, 2, w_luma);
      device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_luma, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(lpc), &lpc);
      device->vk.dispatch_table.CmdDispatch(commandBuffer, (sw + 7u) / 8u, (sh + 7u) / 8u, 1);

      /* Optional async prismd NPU flow + enhancement path */
      bool npu_copy_luma = false;
      int copy_luma_slot = 0;
      int upload_flow_slot = -1;

      if (s->npu_enabled && s->npu_thread_started) {
         mtx_lock(&s->npu_mtx);
         if (do_reset) {
            s->npu_seq = 0;
            s->npu_flow_ready = false;
            s->npu_enh_ready = false;
         }
         if (s->npu_fd < 0) {
            if (s->npu_retry_cd > 0)
               s->npu_retry_cd--;
            else {
               s->npu_fd = prism_try_connect_npud();
               if (s->npu_fd < 0)
                  s->npu_retry_cd = 120u;
            }
         }
         if (s->npu_fd >= 0 && sw >= 128 && sh >= 24) {
            copy_luma_slot = (int)(s->npu_seq % 3u);
            npu_copy_luma = true;

            /* Dispatch CPU->NPU worker on a slot guaranteed GPU-complete (>=2 frames old) */
            if (s->npu_seq >= 3u && !s->npu_busy) {
               s->npu_job_slot = (int)((s->npu_seq - 2u) % 3u);
               s->npu_job_w = sw;
               s->npu_job_h = sh;
               s->npu_job_fw = fw;
               s->npu_job_fh = fh;
               s->npu_job_want_flow = !use_mv;
               s->npu_job_want_enh = want_enh;
               s->npu_job_reset = (s->npu_seq == 3u) ? 1u : 0u;
               s->npu_busy = true;
               cnd_signal(&s->npu_cv);
            }
            if (!use_mv && s->npu_flow_ready && !do_reset)
               upload_flow_slot = s->npu_flow_active;
            if (want_enh && s->npu_enh_ready)
               upload_enh_slot = s->npu_enh_active;
            s->npu_seq++;
         } else {
            s->active_backend = 0u;
         }
         mtx_unlock(&s->npu_mtx);
      }

      if (npu_copy_luma) {
         prism_img_barrier(device, commandBuffer, s->luma[cur].image,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
         VkBufferImageCopy lcpy = {
            .bufferOffset = 0,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageExtent = { sw, sh, 1 },
         };
         device->vk.dispatch_table.CmdCopyImageToBuffer(commandBuffer, s->luma[cur].image,
                                                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                        s->npu_luma_buf[copy_luma_slot].buffer, 1, &lcpy);
         prism_img_barrier(device, commandBuffer, s->luma[cur].image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      } else {
         prism_img_barrier(device, commandBuffer, s->luma[cur].image,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      }

      if (upload_enh_slot >= 0) {
         prism_img_barrier(device, commandBuffer, s->npu_enh_img.image,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           0, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
         VkBufferImageCopy ecpy = {
            .bufferOffset = 0,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageExtent = { fw, fh, 1 },
         };
         device->vk.dispatch_table.CmdCopyBufferToImage(commandBuffer, s->npu_enh_buf[upload_enh_slot].buffer,
                                                        s->npu_enh_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                        1, &ecpy);
         prism_img_barrier(device, commandBuffer, s->npu_enh_img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      }

      if (!use_mv) {
         if (upload_flow_slot >= 0) {
            prism_img_barrier(device, commandBuffer, s->flow_raw.image,
                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              0, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
            VkBufferImageCopy fcpy = {
               .bufferOffset = 0,
               .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
               .imageExtent = { fw, fh, 1 },
            };
            device->vk.dispatch_table.CmdCopyBufferToImage(commandBuffer, s->npu_flow_buf[upload_flow_slot].buffer,
                                                           s->flow_raw.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                           1, &fcpy);
            prism_img_barrier(device, commandBuffer, s->flow_raw.image,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                              VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
            ran_npu_flow = true;
         }

      struct prism_flow_args fpc = {
         .flow_w = fw, .flow_h = fh,
         .luma_w = sw, .luma_h = sh,
         .inv_flow_w = 1.0f / (float)fw,
         .inv_flow_h = 1.0f / (float)fh,
         .inv_luma_w = 1.0f / (float)sw,
         .inv_luma_h = 1.0f / (float)sh,
         .search_r = 8,
         .reset = do_reset ? 1u : 0u,
         .level = 1u,
         .pad0 = 0u,
      };

      /* Ensure previous-frame luma & temporal flow images are valid before reading */
      if (do_reset) {
         prism_img_barrier(device, commandBuffer, s->luma[prv].image,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           0, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
         prism_img_barrier(device, commandBuffer, s->luma_half[prv].image,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           0, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
         prism_img_barrier(device, commandBuffer, s->flow_smooth.image,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           0, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      }

      /* 1-workgroup FSR 3.0 Gaussian-smoothed luma histogram scene-change detector */
      prism_img_barrier(device, commandBuffer, s->scd_img.image,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                        0, VK_ACCESS_2_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      VkDescriptorImageInfo d_slc = { s->linear_sampler, s->luma[cur].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_slp = { s->linear_sampler, s->luma[prv].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_sco = { VK_NULL_HANDLE, s->scd_img.view, VK_IMAGE_LAYOUT_GENERAL };
      VkWriteDescriptorSet w_scd[3] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_slc },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_slp },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_sco },
      };
      device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_scd);
      device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_scd, 0, 3, w_scd);
      device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_scd, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
      device->vk.dispatch_table.CmdDispatch(commandBuffer, 1, 1, 1);
      prism_img_barrier(device, commandBuffer, s->scd_img.image,
                        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      s->scd_valid = true;

      if (!ran_npu_flow) {
         bool reset_coarse = do_reset || !s->luma_half_valid[prv];
         uint32_t hw = (sw + 1u) / 2u, hh = (sh + 1u) / 2u;
         if (hw > s->half_w) hw = s->half_w;
         if (hh > s->half_h) hh = s->half_h;
         uint32_t fcw = (hw + 7u) / 8u, fch = (hh + 7u) / 8u;
         if (fcw > s->flow_cw) fcw = s->flow_cw;
         if (fch > s->flow_ch) fch = s->flow_ch;

         /* Downsample luma -> luma_half[cur] for 2-level coarse-to-fine flow */
         prism_img_barrier(device, commandBuffer, s->luma_half[cur].image,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                           0, VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
         VkDescriptorImageInfo d_hsrc = { s->linear_sampler, s->luma[cur].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo d_hdst = { VK_NULL_HANDLE, s->luma_half[cur].view, VK_IMAGE_LAYOUT_GENERAL };
         VkWriteDescriptorSet w_lds[2] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_hsrc },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_hdst },
         };
         struct prism_luma_args hpc = {
            .dst_w = hw, .dst_h = hh,
            .inv_dst_w = 1.0f / (float)hw,
            .inv_dst_h = 1.0f / (float)hh,
         };
         device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_luma_ds);
         device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_luma_ds, 0, 2, w_lds);
         device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_luma_ds, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
         device->vk.dispatch_table.CmdDispatch(commandBuffer, (hw + 7u) / 8u, (hh + 7u) / 8u, 1);
         prism_img_barrier(device, commandBuffer, s->luma_half[cur].image,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
         s->luma_half_valid[cur] = true;

         /* Coarse level=0 flow at half-res (covers +-16..+-20 full-res px) */
         prism_img_barrier(device, commandBuffer, s->flow_coarse.image,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                           0, VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
         struct prism_flow_args cpc = {
            .flow_w = fcw, .flow_h = fch,
            .luma_w = hw, .luma_h = hh,
            .inv_flow_w = 1.0f / (float)fcw,
            .inv_flow_h = 1.0f / (float)fch,
            .inv_luma_w = 1.0f / (float)hw,
            .inv_luma_h = 1.0f / (float)hh,
            .search_r = 8,
            .reset = reset_coarse ? 1u : 0u,
            .level = 0u,
            .pad0 = 0u,
         };
         VkDescriptorImageInfo d_hlc  = { s->linear_sampler, s->luma_half[cur].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo d_hlp  = { s->linear_sampler, s->luma_half[prv].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo d_pfsm = { s->linear_sampler, s->flow_smooth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo d_fco  = { VK_NULL_HANDLE, s->flow_coarse.view, VK_IMAGE_LAYOUT_GENERAL };
         VkWriteDescriptorSet w_fl0[5] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_hlc },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_hlp },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_pfsm },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_pfsm },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_fco },
         };
         device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_flow);
         device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_flow, 0, 5, w_fl0);
         device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_flow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
         device->vk.dispatch_table.CmdDispatch(commandBuffer, (fcw + 7u) / 8u, (fch + 7u) / 8u, 1);
         prism_img_barrier(device, commandBuffer, s->flow_coarse.image,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

         /* Fine level=1 flow seeded by coarse pyramid + previous smoothed flow */
         prism_img_barrier(device, commandBuffer, s->flow_raw.image,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                           0, VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

         VkDescriptorImageInfo d_lc   = { s->linear_sampler, s->luma[cur].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo d_lp   = { s->linear_sampler, s->luma[prv].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo d_seed = { s->linear_sampler, s->flow_coarse.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
         VkDescriptorImageInfo d_fl   = { VK_NULL_HANDLE, s->flow_raw.view, VK_IMAGE_LAYOUT_GENERAL };
         VkWriteDescriptorSet w_fl[5] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_lc },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_lp },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_seed },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_pfsm },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_fl },
         };
         device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_flow, 0, 5, w_fl);
         device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_flow, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
         device->vk.dispatch_table.CmdDispatch(commandBuffer, (fw + 7u) / 8u, (fh + 7u) / 8u, 1);

         prism_img_barrier(device, commandBuffer, s->flow_raw.image,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      }

      /* Cross-block 3x3 bilateral confidence-weighted smoothing (removes 8x8 wobble) */
      prism_img_barrier(device, commandBuffer, s->flow_smooth.image,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                        0, VK_ACCESS_2_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      VkDescriptorImageInfo d_fraw = { s->linear_sampler, s->flow_raw.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkDescriptorImageInfo d_fsm  = { VK_NULL_HANDLE, s->flow_smooth.view, VK_IMAGE_LAYOUT_GENERAL };
      VkWriteDescriptorSet w_fsm[2] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_fraw },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_fsm },
      };
      device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_flow_smooth);
      device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_flow_smooth, 0, 2, w_fsm);
      device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_flow_smooth, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
      device->vk.dispatch_table.CmdDispatch(commandBuffer, (fw + 7u) / 8u, (fh + 7u) / 8u, 1);

      prism_img_barrier(device, commandBuffer, s->flow_smooth.image,
                        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      } /* end if (!use_mv) */
   } /* end if (!use_mv || enh) */

   if (upload_enh_slot < 0 && do_reset) {
      prism_img_barrier(device, commandBuffer, s->npu_enh_img.image,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        0, VK_ACCESS_2_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   }

   /* Ensure previous history image is in READ_ONLY layout BEFORE temporal PRSN v8 runs */
   if (do_reset) {
      prism_img_barrier(device, commandBuffer, s->hi_hist[prv].image,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        0, VK_ACCESS_2_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   }

   VkImageView mv_view = use_mv ? pInfo->motionVectorView : s->flow_smooth.view;
   bool has_dep_sr = ((pInfo->flags & PRISM_FLAG_USE_DEPTH) != 0) && pInfo->depthView != VK_NULL_HANDLE;
   VkImageView depth_view = has_dep_sr ? pInfo->depthView : pInfo->srcColorView;
   bool has_prev_dep_sr = has_dep_sr && (!do_reset) && s->fg_depth_valid[prv];
   VkImageView prev_depth_view = has_prev_dep_sr ? s->depth_hist[prv].view : depth_view;

   /* Optional PRISM neural inference (with optional PRISM_NN_INTERVAL temporal GI reuse) */
   const char *nn_env = getenv("PRISM_NN_SR");
   const char *ni_env = getenv("PRISM_NN_INTERVAL");
   uint32_t nn_interval = (ni_env && ni_env[0]) ? (uint32_t)atoi(ni_env) : 1u;
   if (nn_interval < 1u) nn_interval = 1u;
   if (nn_interval > 4u) nn_interval = 4u;
   bool want_nn = ((pInfo->flags & PRISM_FLAG_NN_SR) != 0) || (nn_env && nn_env[0] != '0');
   bool nn_active = want_nn && s->nn_sr_ready;
   if (nn_active) {
      if (do_reset || (s->frames_exec % nn_interval) == 0u) {
         uint32_t nn_in_flags = pInfo->flags;
         if (do_reset) nn_in_flags |= PRISM_FLAG_RESET_HISTORY;
         if (!use_mv)  nn_in_flags &= ~PRISM_FLAG_USE_MV;
         if (!has_dep_sr) nn_in_flags &= ~PRISM_FLAG_USE_DEPTH;
         if (has_prev_dep_sr) nn_in_flags |= PRISM_FLAG_PREV_DEPTH;
         else                 nn_in_flags &= ~PRISM_FLAG_PREV_DEPTH;
         float nn_mv_sx = (use_mv && pInfo->mvScaleX != 0.0f) ? pInfo->mvScaleX : 1.0f;
         float nn_mv_sy = (use_mv && pInfo->mvScaleY != 0.0f) ? pInfo->mvScaleY : 1.0f;
         prism_run_sr_unet_v2(device, commandBuffer, s, pInfo->srcColorView,
                              s->hi_hist[prv].view, mv_view, depth_view, prev_depth_view,
                              sw, sh, nn_in_flags, nn_mv_sx, nn_mv_sy, uv_sx, uv_sy);
      }
   } else if (do_reset) {
      prism_arr_barrier(device, commandBuffer, s->nn_res.image, 3u,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        0, VK_ACCESS_2_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   }

   prism_img_barrier(device, commandBuffer, s->hi_hist[cur].image,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

   VkImageView hl_view = ((pInfo->flags & PRISM_FLAG_HUDLESS) && pInfo->hudlessView != VK_NULL_HANDLE)
                       ? pInfo->hudlessView : pInfo->srcColorView;
   bool use_ui_ov_sr = ((pInfo->flags & PRISM_FLAG_UI_OVERLAY) != 0) && tb_ui_view_exec != VK_NULL_HANDLE;
   VkImageView ui_view_sr = use_ui_ov_sr ? tb_ui_view_exec : pInfo->srcColorView;

   VkDescriptorImageInfo d_sc   = { s->linear_sampler, pInfo->srcColorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo d_ph   = { s->linear_sampler, s->hi_hist[prv].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo d_mv   = { s->linear_sampler, mv_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo d_dep  = { s->linear_sampler, depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo d_dst  = { VK_NULL_HANDLE, pInfo->dstColorView, VK_IMAGE_LAYOUT_GENERAL };
   VkDescriptorImageInfo d_ch   = { VK_NULL_HANDLE, s->hi_hist[cur].view, VK_IMAGE_LAYOUT_GENERAL };
   VkDescriptorImageInfo d_enh  = { s->linear_sampler, s->npu_enh_img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo d_nnr  = { s->linear_sampler, s->nn_res.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo d_hl   = { s->linear_sampler, hl_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo d_pdep = { s->linear_sampler, prev_depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   VkDescriptorImageInfo d_ui   = { s->linear_sampler, ui_view_sr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

   VkWriteDescriptorSet w_tsr[11] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_sc },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_ph },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_mv },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_dep },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_dst },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &d_ch },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_enh },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_nnr },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_hl },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_pdep },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &d_ui },
   };

   uint32_t eff_flags = pInfo->flags;
   if (do_reset) eff_flags |= PRISM_FLAG_RESET_HISTORY;
   if (!use_mv)  eff_flags &= ~PRISM_FLAG_USE_MV;
   if (!has_dep_sr) eff_flags &= ~PRISM_FLAG_USE_DEPTH;
   if (has_prev_dep_sr) eff_flags |= PRISM_FLAG_PREV_DEPTH;
   else                 eff_flags &= ~PRISM_FLAG_PREV_DEPTH;
   if (!use_ui_ov_sr)   eff_flags &= ~PRISM_FLAG_UI_OVERLAY;
   bool enh_active = want_enh && (upload_enh_slot >= 0);
   bool enh_is_nn = false;
   if (enh_active) {
      mtx_lock(&s->npu_mtx);
      enh_is_nn = s->npu_enh_is_nn;
      mtx_unlock(&s->npu_mtx);
      eff_flags |= PRISM_FLAG_ENHANCE;
      if (enh_is_nn) eff_flags |= PRISM_FLAG_NN_ENH;
      else           eff_flags &= ~PRISM_FLAG_NN_ENH;
   } else {
      eff_flags &= ~(PRISM_FLAG_ENHANCE | PRISM_FLAG_NN_ENH);
   }
   if (nn_active) {
      eff_flags |= PRISM_FLAG_NN_SR;
      if (s->nn_ver == 6u || s->nn_ver == 7u || s->nn_ver == 8u) {
         eff_flags |= PRISM_FLAG_NN_SUBPIXEL_HR;
         eff_flags &= ~PRISM_FLAG_NN_GI_SINGLE;
      } else if (s->nn_ver == 4u || s->nn_ver == 5u) {
         eff_flags |= PRISM_FLAG_NN_GI_SINGLE;
         eff_flags &= ~PRISM_FLAG_NN_SUBPIXEL_HR;
      } else {
         eff_flags &= ~(PRISM_FLAG_NN_GI_SINGLE | PRISM_FLAG_NN_SUBPIXEL_HR);
      }
   } else {
      eff_flags &= ~(PRISM_FLAG_NN_SR | PRISM_FLAG_NN_GI_SINGLE | PRISM_FLAG_NN_SUBPIXEL_HR);
   }
   if (!((pInfo->flags & PRISM_FLAG_HUDLESS) && pInfo->hudlessView != VK_NULL_HANDLE))
      eff_flags &= ~PRISM_FLAG_HUDLESS;
   const char *es_env = getenv("PRISM_ENH_STRENGTH");
   float enh_str = (es_env && es_env[0]) ? (float)atof(es_env) : (enh_is_nn ? 1.0f : 0.85f);
   if (enh_str < 0.0f) enh_str = 0.0f;
   if (enh_str > 1.5f) enh_str = 1.5f;

   struct prism_tsr_args tpc = {
      .src_w = sw, .src_h = sh,
      .dst_w = dw, .dst_h = dh,
      .inv_src_w = 1.0f / (float)sw,
      .inv_src_h = 1.0f / (float)sh,
      .inv_dst_w = 1.0f / (float)dw,
      .inv_dst_h = 1.0f / (float)dh,
      .jitter_x = pInfo->jitterOffsetX,
      .jitter_y = pInfo->jitterOffsetY,
      .mv_scale_x = (use_mv && pInfo->mvScaleX != 0.0f) ? pInfo->mvScaleX : 1.0f,
      .mv_scale_y = (use_mv && pInfo->mvScaleY != 0.0f) ? pInfo->mvScaleY : 1.0f,
      .sharpness = nn_active ? 0.0f : pInfo->sharpness,
      .flags = eff_flags,
      .frame_idx = (uint32_t)s->frames_exec,
      .enh_strength = enh_active ? enh_str : 0.0f,
      .uv_scale_x = uv_sx,
      .uv_scale_y = uv_sy,
   };

   device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe_tsr);
   device->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl_tsr, 0, 11, w_tsr);
   device->vk.dispatch_table.CmdPushConstants(commandBuffer, s->pl_tsr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tpc), &tpc);
   device->vk.dispatch_table.CmdDispatch(commandBuffer, (dw + 7u) / 8u, (dh + 7u) / 8u, 1);

   /* Transition current history to SHADER_READ_ONLY for next frame / FG */
   prism_img_barrier(device, commandBuffer, s->hi_hist[cur].image,
                     VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

   s->history_valid = true;
   s->frames_exec++;

   tu_restore_compute_state(cmd, &saved);
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_GetPrismStatusCHROMA(VkDevice _device, uint64_t session, tu_prism_status *pStatus)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   if (!pStatus)
      return VK_ERROR_INITIALIZATION_FAILED;
   mtx_lock(&device->prism.mtx);
   struct tu_prism_session *s = prism_lookup_session(device, session);
   if (!s) {
      mtx_unlock(&device->prism.mtx);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   mtx_lock(&s->npu_mtx);
   pStatus->activeBackend = s->active_backend;
   pStatus->npuConnected = (s->npu_fd >= 0) ? 1u : 0u;
   pStatus->lastFlowUs = s->last_flow_us ? s->last_flow_us : s->last_enh_us;
   mtx_unlock(&s->npu_mtx);
   pStatus->framesExecuted = s->frames_exec;
   pStatus->framesGenerated = s->frames_gen;
   pStatus->historyResets = s->resets;
   mtx_unlock(&device->prism.mtx);
   return VK_SUCCESS;
}

static bool
prism_auto_ensure_resources(struct tu_device *device, struct tu_queue *queue,
                            uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh)
{
   struct tu_prism_state *st = &device->prism;
   /* Zero-Reset DRS: reuse existing session + HR history buffer whenever input shrinks/scales within maxSrc! */
   if (st->auto_session && sw <= st->auto_max_src_w && sh <= st->auto_max_src_h &&
       st->auto_out_w == dw && st->auto_out_h == dh &&
       st->auto_qf == queue->vk.queue_family_index) {
      st->auto_src_w = sw;
      st->auto_src_h = sh;
      return true;
   }

   VkDevice dev = tu_device_to_handle(device);
   mtx_lock(&st->mtx);
   prism_auto_cleanup_locked(device);

   VkFormat sc_fmt = st->auto_sc_format;
   bool sc_is_hdr = (sc_fmt == VK_FORMAT_R16G16B16A16_SFLOAT ||
                     sc_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                     sc_fmt == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 ||
                     sc_fmt == VK_FORMAT_R32G32B32A32_SFLOAT);
   VkFormat auto_fmt = sc_is_hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_A2B10G10R10_UNORM_PACK32;

   struct tu_prism_img src = {0}, dst = {0}, fg = {0};
   const VkImageUsageFlags usg =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   VkResult res = prism_create_img(device, sw, sh, auto_fmt, usg, &src);
   if (res == VK_SUCCESS)
      res = prism_create_img(device, dw, dh, auto_fmt, usg, &dst);
   if (res == VK_SUCCESS && st->auto_fg >= 2u)
      res = prism_create_img(device, dw, dh, auto_fmt, usg, &fg);

   VkCommandPool pool = VK_NULL_HANDLE;
   VkCommandBuffer cmd[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
   VkCommandBuffer fg_cmd[2][3] = { {0}, {0} };
   VkFence fence[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
   VkSemaphore pres_sem[8] = {0};
   VkFence fg_fence[2][3] = { {0}, {0} };
   VkSemaphore fg_acq[2][3] = { {0}, {0} };
   VkSemaphore fg_chain[2][2] = { {0}, {0} };
   VkSemaphore fg_dep[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
   if (res == VK_SUCCESS) {
      VkCommandPoolCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = queue->vk.queue_family_index,
      };
      res = device->vk.dispatch_table.CreateCommandPool(dev, &cpci, NULL, &pool);
   }
   if (res == VK_SUCCESS) {
      VkCommandBuffer cbs[8] = {0};
      uint32_t n_cb = (st->auto_fg >= 2u) ? 8u : 2u;
      VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = n_cb,
      };
      res = device->vk.dispatch_table.AllocateCommandBuffers(dev, &cbai, cbs);
      if (res == VK_SUCCESS) {
         for (int s = 0; s < 2; s++) {
            cmd[s] = cbs[s * ((st->auto_fg >= 2u) ? 4 : 1)];
            if (st->auto_fg >= 2u) {
               fg_cmd[s][0] = cbs[s * 4 + 1];
               fg_cmd[s][1] = cbs[s * 4 + 2];
               fg_cmd[s][2] = cbs[s * 4 + 3];
            }
         }
      }
   }
   VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
   for (int k = 0; k < 8 && res == VK_SUCCESS; k++)
      res = device->vk.dispatch_table.CreateSemaphore(dev, &sci, NULL, &pres_sem[k]);
   for (int s = 0; s < 2 && res == VK_SUCCESS; s++) {
      res = device->vk.dispatch_table.CreateFence(dev, &fci, NULL, &fence[s]);
      if (res == VK_SUCCESS && st->auto_fg >= 2u) {
         res = device->vk.dispatch_table.CreateSemaphore(dev, &sci, NULL, &fg_dep[s]);
         for (int k = 0; k < 3 && res == VK_SUCCESS; k++)
            res = device->vk.dispatch_table.CreateFence(dev, &fci, NULL, &fg_fence[s][k]);
         for (int k = 0; k < 3 && res == VK_SUCCESS; k++)
            res = device->vk.dispatch_table.CreateSemaphore(dev, &sci, NULL, &fg_acq[s][k]);
         for (int k = 0; k < 2 && res == VK_SUCCESS; k++)
            res = device->vk.dispatch_table.CreateSemaphore(dev, &sci, NULL, &fg_chain[s][k]);
      }
   }
   if (res != VK_SUCCESS) {
      prism_destroy_img(device, &src);
      prism_destroy_img(device, &dst);
      prism_destroy_img(device, &fg);
      if (pool)   device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL);
      for (int k = 0; k < 8; k++) {
         if (pres_sem[k]) device->vk.dispatch_table.DestroySemaphore(dev, pres_sem[k], NULL);
      }
      for (int s = 0; s < 2; s++) {
         if (fence[s])  device->vk.dispatch_table.DestroyFence(dev, fence[s], NULL);
         if (fg_dep[s]) device->vk.dispatch_table.DestroySemaphore(dev, fg_dep[s], NULL);
         for (int k = 0; k < 3; k++) {
            if (fg_fence[s][k]) device->vk.dispatch_table.DestroyFence(dev, fg_fence[s][k], NULL);
            if (fg_acq[s][k])   device->vk.dispatch_table.DestroySemaphore(dev, fg_acq[s][k], NULL);
         }
         for (int k = 0; k < 2; k++) {
            if (fg_chain[s][k]) device->vk.dispatch_table.DestroySemaphore(dev, fg_chain[s][k], NULL);
         }
      }
      mtx_unlock(&st->mtx);
      return false;
   }

   st->auto_src_img = src.image; st->auto_src_mem = src.memory; st->auto_src_view = src.view;
   st->auto_dst_img = dst.image; st->auto_dst_mem = dst.memory; st->auto_dst_view = dst.view;
   st->auto_fg_img  = fg.image;  st->auto_fg_mem  = fg.memory;  st->auto_fg_view  = fg.view;
   st->auto_pool = pool;
   for (int k = 0; k < 8; k++)
      st->auto_pres_sem[k] = pres_sem[k];
   for (int s = 0; s < 2; s++) {
      st->auto_cmd[s] = cmd[s];
      st->auto_fence[s] = fence[s];
      st->auto_fence_used[s] = false;
      st->auto_fg_dep_sem[s] = fg_dep[s];
      for (int k = 0; k < 3; k++) {
         st->auto_fg_cmd[s][k] = fg_cmd[s][k];
         st->auto_fg_fence[s][k] = fg_fence[s][k];
         st->auto_fg_sem_acq[s][k] = fg_acq[s][k];
         st->auto_fg_fence_used[s][k] = false;
      }
      for (int k = 0; k < 2; k++)
         st->auto_fg_chain_sem[s][k] = fg_chain[s][k];
   }
   st->auto_src_w = sw; st->auto_src_h = sh;
   st->auto_max_src_w = sw; st->auto_max_src_h = sh;
   st->auto_out_w = dw; st->auto_out_h = dh;
   st->auto_qf = queue->vk.queue_family_index;
   st->auto_fg_gen = 0;
   st->auto_fg_skip = 0;
   st->auto_last_real_ns = 0;
   st->auto_ema_dt_ns = 33333333ULL;
   st->auto_dt_var_ns = 0;
   st->auto_last_sleep_ns = 0;
   st->auto_pace_cap_ns = 0;
   st->auto_pace_target_dt_ns = 0;
   st->auto_pace_cooldown = 0;
   mtx_unlock(&st->mtx);

   const char *a_enh = getenv("PRISM_ENH");
   const char *a_nn = getenv("PRISM_NN_SR");
   uint32_t a_flags = (st->use_npu ? PRISM_FLAG_USE_NPU : 0u)
                    | ((a_enh && a_enh[0] != '0') ? PRISM_FLAG_ENHANCE : 0u)
                    | ((a_nn && a_nn[0] != '0') ? PRISM_FLAG_NN_SR : 0u);
   tu_prism_create_info pci = {
      .sType = (VkStructureType)1000739000,
      .mode = st->auto_mode,
      .flags = a_flags,
      .maxSrcExtent = { sw, sh },
      .maxDstExtent = { dw, dh },
      .dstFormat = auto_fmt,
   };
   uint64_t sess = 0;
   if (tu_CreatePrismSessionCHROMA(dev, &pci, &sess) != VK_SUCCESS) {
      mtx_lock(&st->mtx);
      prism_auto_cleanup_locked(device);
      mtx_unlock(&st->mtx);
      return false;
   }
   mtx_lock(&st->mtx);
   st->auto_session = sess;
   st->auto_frames = 0;
   mtx_unlock(&st->mtx);
   fprintf(stderr, "[ChromaVK PRISM] auto intercept armed: %ux%u -> %ux%u (%.2fx, sharp=%.2f, fg=%ux, fmt=%s, npu=%d)\n",
           sw, sh, dw, dh, (float)dw / (float)sw, st->auto_sharpness,
           st->auto_fg, sc_is_hdr ? "RGBA16F" : "A2B10G10R10", st->use_npu ? 1 : 0);
   return true;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_prism_CreateSwapchainKHR(VkDevice _device,
                            const VkSwapchainCreateInfoKHR *pCreateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkSwapchainKHR *pSwapchain)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   struct tu_prism_state *st = &device->prism;
   if (likely(!st->auto_enabled) || !pCreateInfo || !pSwapchain)
      return wsi_CreateSwapchainKHR(_device, pCreateInfo, pAllocator, pSwapchain);

   st->auto_sc_format = pCreateInfo->imageFormat;
   uint32_t sw = pCreateInfo->imageExtent.width;
   uint32_t sh = pCreateInfo->imageExtent.height;
   uint32_t dw = st->auto_dst_w;
   uint32_t dh = st->auto_dst_h;
   bool want_proxy = (dw != 0 && dh != 0 && sw >= 128 && sh >= 64 && !(sw >= dw && sh >= dh));
   /* Reserve extra spare images so 3x/4x MFG + pacer never starve AcquireNextImage */
   uint32_t extra_imgs = (st->auto_fg >= 2u) ? (st->auto_fg + 2u) : 0u;

   if (!want_proxy) {
      if (extra_imgs == 0u)
         return wsi_CreateSwapchainKHR(_device, pCreateInfo, pAllocator, pSwapchain);
      /* Same-resolution FG: try extra_imgs, then auto_fg - 1, then baseline */
      VkSwapchainCreateInfoKHR fg_ci = *pCreateInfo;
      fg_ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      if (st->auto_pace_mode == 1u)
         fg_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
      for (uint32_t ex = extra_imgs; ex >= st->auto_fg - 1u; ex--) {
         fg_ci.minImageCount = pCreateInfo->minImageCount + ex;
         if (fg_ci.minImageCount > 8u) fg_ci.minImageCount = 8u;
         if (wsi_CreateSwapchainKHR(_device, &fg_ci, pAllocator, pSwapchain) == VK_SUCCESS)
            return VK_SUCCESS;
         if (ex == 0u) break;
      }
      return wsi_CreateSwapchainKHR(_device, pCreateInfo, pAllocator, pSwapchain);
   }

   /* Skip proxy if app already manages an explicit VK_CHROMA_prism session */
   mtx_lock(&st->mtx);
   bool has_explicit = false;
   for (int i = 0; i < TU_PRISM_MAX_SESSIONS; i++) {
      struct tu_prism_session *s = (struct tu_prism_session *)st->sessions[i];
      if (s && s->handle != st->auto_session) {
         has_explicit = true;
         break;
      }
   }
   mtx_unlock(&st->mtx);
   if (has_explicit)
      return wsi_CreateSwapchainKHR(_device, pCreateInfo, pAllocator, pSwapchain);

   /* Create real high-res swapchain (dw x dh), hand app proxy src (sw x sh) images */
   VkSwapchainCreateInfoKHR real_ci = *pCreateInfo;
   real_ci.imageExtent.width = dw;
   real_ci.imageExtent.height = dh;
   real_ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (extra_imgs > 0u) {
      real_ci.minImageCount = pCreateInfo->minImageCount + extra_imgs;
      if (real_ci.minImageCount > 8u) real_ci.minImageCount = 8u;
      if (st->auto_pace_mode == 1u)
         real_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
   }

   VkSwapchainKHR real_sc = VK_NULL_HANDLE;
   VkResult res = VK_ERROR_INITIALIZATION_FAILED;
   if (extra_imgs > 0u) {
      for (uint32_t ex = extra_imgs; ex >= st->auto_fg - 1u; ex--) {
         real_ci.minImageCount = pCreateInfo->minImageCount + ex;
         if (real_ci.minImageCount > 8u) real_ci.minImageCount = 8u;
         res = wsi_CreateSwapchainKHR(_device, &real_ci, pAllocator, &real_sc);
         if (res == VK_SUCCESS)
            break;
         if (ex == 0u) break;
      }
   }
   if (res != VK_SUCCESS) {
      real_ci.minImageCount = pCreateInfo->minImageCount;
      res = wsi_CreateSwapchainKHR(_device, &real_ci, pAllocator, &real_sc);
   }
   if (res != VK_SUCCESS)
      return wsi_CreateSwapchainKHR(_device, pCreateInfo, pAllocator, pSwapchain);

   uint32_t count = 0;
   wsi_GetSwapchainImagesKHR(_device, real_sc, &count, NULL);
   if (count == 0 || count > 8) {
      wsi_DestroySwapchainKHR(_device, real_sc, pAllocator);
      return wsi_CreateSwapchainKHR(_device, pCreateInfo, pAllocator, pSwapchain);
   }

   mtx_lock(&st->mtx);
   prism_proxy_cleanup_locked(device);
   bool ok = true;
   for (uint32_t i = 0; i < count && ok; i++) {
      VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = pCreateInfo->imageFormat,
         .extent = { sw, sh, 1 },
         .mipLevels = 1,
         .arrayLayers = pCreateInfo->imageArrayLayers ? pCreateInfo->imageArrayLayers : 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = pCreateInfo->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         .sharingMode = pCreateInfo->imageSharingMode,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      if (tu_CreateImage(_device, &ici, NULL, &st->proxy_imgs[i]) != VK_SUCCESS) {
         ok = false; break;
      }
      VkMemoryRequirements mr;
      vk_common_GetImageMemoryRequirements(_device, st->proxy_imgs[i], &mr);
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex = find_mem_type(device, mr.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
      };
      if (tu_AllocateMemory(_device, &mai, NULL, &st->proxy_mems[i]) != VK_SUCCESS ||
          vk_common_BindImageMemory(_device, st->proxy_imgs[i], st->proxy_mems[i], 0) != VK_SUCCESS) {
         ok = false; break;
      }
      st->proxy_count = i + 1;
   }
   if (!ok) {
      prism_proxy_cleanup_locked(device);
      mtx_unlock(&st->mtx);
      wsi_DestroySwapchainKHR(_device, real_sc, pAllocator);
      return wsi_CreateSwapchainKHR(_device, pCreateInfo, pAllocator, pSwapchain);
   }
   st->proxy_sc = real_sc;
   st->proxy_src_w = sw; st->proxy_src_h = sh;
   st->proxy_dst_w = dw; st->proxy_dst_h = dh;
   mtx_unlock(&st->mtx);

   *pSwapchain = real_sc;
   fprintf(stderr, "[ChromaVK PRISM] swapchain proxy armed: %ux%u -> %ux%u (%.2fx, %u imgs)\n",
           sw, sh, dw, dh, (float)dw / (float)sw, count);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_prism_GetSwapchainImagesKHR(VkDevice _device,
                               VkSwapchainKHR _swapchain,
                               uint32_t *pSwapchainImageCount,
                               VkImage *pSwapchainImages)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   struct tu_prism_state *st = &device->prism;
   if (likely(!st->auto_enabled))
      return wsi_GetSwapchainImagesKHR(_device, _swapchain, pSwapchainImageCount, pSwapchainImages);

   mtx_lock(&st->mtx);
   bool is_proxy = (st->proxy_sc != VK_NULL_HANDLE && st->proxy_sc == _swapchain);
   if (!is_proxy) {
      mtx_unlock(&st->mtx);
      return wsi_GetSwapchainImagesKHR(_device, _swapchain, pSwapchainImageCount, pSwapchainImages);
   }
   if (!pSwapchainImages) {
      *pSwapchainImageCount = st->proxy_count;
      mtx_unlock(&st->mtx);
      return VK_SUCCESS;
   }
   uint32_t n = (*pSwapchainImageCount < st->proxy_count) ? *pSwapchainImageCount : st->proxy_count;
   for (uint32_t i = 0; i < n; i++)
      pSwapchainImages[i] = st->proxy_imgs[i];
   *pSwapchainImageCount = n;
   VkResult res = (n < st->proxy_count) ? VK_INCOMPLETE : VK_SUCCESS;
   mtx_unlock(&st->mtx);
   return res;
}

static VKAPI_ATTR void VKAPI_CALL
tu_prism_DestroySwapchainKHR(VkDevice _device,
                             VkSwapchainKHR _swapchain,
                             const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   struct tu_prism_state *st = &device->prism;
   if (st->auto_enabled) {
      prism_pacer_flush(st);
      prism_wait_all_slots_locked(device);
      mtx_lock(&st->mtx);
      if (st->proxy_sc != VK_NULL_HANDLE && st->proxy_sc == _swapchain)
         prism_proxy_cleanup_locked(device);
      mtx_unlock(&st->mtx);
   }
   wsi_DestroySwapchainKHR(_device, _swapchain, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_prism_AcquireNextImage2KHR(VkDevice _device,
                              const VkAcquireNextImageInfoKHR *pAcquireInfo,
                              uint32_t *pImageIndex)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   struct tu_prism_state *st = &device->prism;
   VkResult res = wsi_common_acquire_next_image2(
      device->physical_device->vk.wsi_device, _device, pAcquireInfo, pImageIndex);
   if (likely(!st->auto_enabled) || !pAcquireInfo)
      return res;
   mtx_lock(&st->mtx);
   bool is_proxy = (st->proxy_sc != VK_NULL_HANDLE && st->proxy_sc == pAcquireInfo->swapchain);
   mtx_unlock(&st->mtx);
   if (is_proxy && res == VK_SUBOPTIMAL_KHR)
      return VK_SUCCESS;
   if (is_proxy && res != VK_SUCCESS) {
      static VkResult last_acq_res = VK_SUCCESS;
      if (res != last_acq_res) {
         last_acq_res = res;
         fprintf(stderr, "[ChromaVK PRISM] proxy acquire returned %d\n", (int)res);
      }
   }
   return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_prism_AcquireNextImageKHR(VkDevice _device,
                             VkSwapchainKHR swapchain,
                             uint64_t timeout,
                             VkSemaphore semaphore,
                             VkFence fence,
                             uint32_t *pImageIndex)
{
   VkAcquireNextImageInfoKHR ai = {
      .sType = VK_STRUCTURE_TYPE_ACQUIRE_NEXT_IMAGE_INFO_KHR,
      .swapchain = swapchain,
      .timeout = timeout,
      .semaphore = semaphore,
      .fence = fence,
      .deviceMask = 1u,
   };
   return tu_prism_AcquireNextImage2KHR(_device, &ai, pImageIndex);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_prism_QueuePresentKHR(VkQueue _queue, const VkPresentInfoKHR *pPresentInfo)
{
   VK_FROM_HANDLE(tu_queue, queue, _queue);
   struct tu_device *device = queue->device;
   struct tu_prism_state *st = &device->prism;

   if (likely(!st->auto_enabled) || !pPresentInfo || pPresentInfo->swapchainCount != 1)
      return wsi_common_queue_present(device->physical_device->vk.wsi_device,
                                      &queue->vk, pPresentInfo);

   /* If app created its own explicit VK_CHROMA_prism session, don't double-process */
   bool has_explicit = false;
   bool is_proxy = false;
   uint32_t img_idx = pPresentInfo->pImageIndices[0];
   VkImage src_vk_img = VK_NULL_HANDLE;
   uint32_t sw = 0, sh = 0, dw = 0, dh = 0;
   mtx_lock(&st->mtx);
   for (int i = 0; i < TU_PRISM_MAX_SESSIONS; i++) {
      struct tu_prism_session *s = (struct tu_prism_session *)st->sessions[i];
      if (s && s->handle != st->auto_session) {
         has_explicit = true;
         break;
      }
   }
   if (st->proxy_sc != VK_NULL_HANDLE && st->proxy_sc == pPresentInfo->pSwapchains[0] &&
       img_idx < st->proxy_count) {
      is_proxy = true;
      src_vk_img = st->proxy_imgs[img_idx];
      sw = st->proxy_src_w; sh = st->proxy_src_h;
      dw = st->proxy_dst_w; dh = st->proxy_dst_h;
   }
   mtx_unlock(&st->mtx);
   if (has_explicit)
      return wsi_common_queue_present(device->physical_device->vk.wsi_device,
                                      &queue->vk, pPresentInfo);

   VK_FROM_HANDLE(wsi_swapchain, chain, pPresentInfo->pSwapchains[0]);
   if (!chain || !chain->get_wsi_image)
      return wsi_common_queue_present(device->physical_device->vk.wsi_device,
                                      &queue->vk, pPresentInfo);
   struct wsi_image *wimg = chain->get_wsi_image(chain, img_idx);
   if (!wimg || !wimg->image)
      return wsi_common_queue_present(device->physical_device->vk.wsi_device,
                                      &queue->vk, pPresentInfo);

   VkImage dst_vk_img = wimg->image;
   if (!is_proxy) {
      VK_FROM_HANDLE(tu_image, timg, dst_vk_img);
      src_vk_img = dst_vk_img;
      sw = dw = timg->vk.extent.width;
      sh = dh = timg->vk.extent.height;
   }
   if (sw < 128 || sh < 64 || !prism_auto_ensure_resources(device, queue, sw, sh, dw, dh))
      return wsi_common_queue_present(device->physical_device->vk.wsi_device,
                                      &queue->vk, pPresentInfo);

   VkDevice dev = tu_device_to_handle(device);
   int slot = (int)(st->auto_frames & 1u);
   /* Ensure async pacer thread is done waiting on this slot's fences before ResetFences */
   prism_pacer_wait_slot(st, (uint32_t)slot);
   if (st->auto_fence_used[slot]) {
      device->vk.dispatch_table.WaitForFences(dev, 1, &st->auto_fence[slot], VK_TRUE, UINT64_MAX);
      device->vk.dispatch_table.ResetFences(dev, 1, &st->auto_fence[slot]);
      st->auto_fence_used[slot] = false;
   }
   for (int k = 0; k < 3; k++) {
      if (st->auto_fg_fence[slot][k] && st->auto_fg_fence_used[slot][k]) {
         device->vk.dispatch_table.WaitForFences(dev, 1, &st->auto_fg_fence[slot][k], VK_TRUE, UINT64_MAX);
         device->vk.dispatch_table.ResetFences(dev, 1, &st->auto_fg_fence[slot][k]);
         st->auto_fg_fence_used[slot][k] = false;
      }
   }

   /* Skip FG generation cleanly on Track B hard camera cuts (prevents 2-3 consecutive warped cut frames!) */
   bool tb_cut_this_frame = false;
   if (unlikely(st->trackb_active)) {
      mtx_lock(&st->mtx);
      tb_cut_this_frame = st->trackb_reset_pending;
      mtx_unlock(&st->mtx);
   }

   /* Acquire spare swapchain images with short timeout (6ms) to eliminate FG drops */
   uint32_t want_fg = (!tb_cut_this_frame && st->auto_fg >= 2u && st->auto_frames >= 1u && st->auto_fg_img)
                         ? (st->auto_fg - 1u)
                         : 0u;
   if (want_fg > 3u) want_fg = 3u;
   uint32_t n_fg = 0u;
   uint32_t fg_idx[3] = { 0u, 0u, 0u };
   VkImage fg_vk_img[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
   for (uint32_t k = 0; k < want_fg; k++) {
      VkAcquireNextImageInfoKHR ai = {
         .sType = VK_STRUCTURE_TYPE_ACQUIRE_NEXT_IMAGE_INFO_KHR,
         .swapchain = pPresentInfo->pSwapchains[0],
         .timeout = 6000000ULL,
         .semaphore = st->auto_fg_sem_acq[slot][k],
         .deviceMask = 1u,
      };
      uint32_t idx = 0u;
      VkResult ares = wsi_common_acquire_next_image2(device->physical_device->vk.wsi_device, dev, &ai, &idx);
      if (ares != VK_SUCCESS && ares != VK_SUBOPTIMAL_KHR) {
         st->auto_fg_skip++;
         break;
      }
      struct wsi_image *fw = chain->get_wsi_image(chain, idx);
      if (!fw || !fw->image || idx == img_idx) {
         st->auto_fg_skip++;
         break;
      }
      fg_idx[n_fg] = idx;
      fg_vk_img[n_fg] = fw->image;
      n_fg++;
   }

   VkCommandBuffer cb = st->auto_cmd[slot];
   device->vk.dispatch_table.ResetCommandBuffer(cb, 0);
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   device->vk.dispatch_table.BeginCommandBuffer(cb, &bi);

   /* src_vk_img -> auto_src (ALL_COMMANDS barrier guarantees ordering vs previous slot's FG read) */
   prism_img_barrier(device, cb, src_vk_img,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
   prism_img_barrier(device, cb, st->auto_src_img,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);

   VkImageBlit blit_in = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .srcOffsets = { { 0, 0, 0 }, { (int32_t)sw, (int32_t)sh, 1 } },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstOffsets = { { 0, 0, 0 }, { (int32_t)sw, (int32_t)sh, 1 } },
   };
   device->vk.dispatch_table.CmdBlitImage(cb, src_vk_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                          st->auto_src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                          1, &blit_in, VK_FILTER_NEAREST);

   prism_img_barrier(device, cb, st->auto_src_img,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   prism_img_barrier(device, cb, st->auto_dst_img,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

   /* Snapshot optional Track B direct engine MV / Depth / HUD-less / UI-Overlay views */
   VkImageView tb_mv_view = VK_NULL_HANDLE;
   VkImageView tb_dep_view = VK_NULL_HANDLE;
   VkImageView tb_hl_view = VK_NULL_HANDLE;
   VkImageView tb_ui_view = VK_NULL_HANDLE;
   uint32_t tb_flags = 0u;
   float tb_mv_sx = 1.0f, tb_mv_sy = 1.0f;
   bool tb_active_now = false;
   if (unlikely(st->trackb_active)) {
      bool any_stale = st->trackb_stale_view[0] || st->trackb_stale_view[1] ||
                       st->trackb_stale_view[2] || st->trackb_stale_view[3];
      if (any_stale)
         prism_wait_all_slots_locked(device);
      mtx_lock(&st->mtx);
      for (int i = 0; i < 4; i++) {
         if (st->trackb_stale_view[i]) {
            device->vk.dispatch_table.DestroyImageView(dev, st->trackb_stale_view[i], NULL);
            st->trackb_stale_view[i] = VK_NULL_HANDLE;
         }
      }
      bool fresh = st->trackb_img[1] && (st->auto_frames - st->trackb_last_frame <= 4u);
      if (fresh) {
         static int tb_env_init = 0;
         static bool tb_neg = false, tb_flipy = false, tb_use_hl = true;
         if (!tb_env_init) {
            const char *e1 = getenv("PRISM_TRACKB_NEG_MV");
            const char *e2 = getenv("PRISM_TRACKB_FLIP_Y");
            const char *e3 = getenv("PRISM_TRACKB_HUDLESS");
            tb_neg = (e1 && e1[0] != '0');
            tb_flipy = (e2 && e2[0] != '0');
            tb_use_hl = !(e3 && e3[0] == '0');
            tb_env_init = 1;
         }
         tb_mv_view = prism_trackb_ensure_view_locked(device, 1);
         tb_dep_view = prism_trackb_ensure_view_locked(device, 2);
         if (tb_use_hl)
            tb_hl_view = prism_trackb_ensure_view_locked(device, 0);
         tb_ui_view = prism_trackb_ensure_view_locked(device, 3);
         if (tb_mv_view) {
            tb_active_now = true;
            tb_flags |= PRISM_FLAG_USE_MV;
            if (tb_dep_view)
               tb_flags |= PRISM_FLAG_USE_DEPTH;
            if (tb_hl_view)
               tb_flags |= PRISM_FLAG_HUDLESS;
            if (tb_ui_view)
               tb_flags |= PRISM_FLAG_UI_OVERLAY;
            if (st->trackb_depth_inv)
               tb_flags |= PRISM_FLAG_DEPTH_INVERTED;
            if (st->trackb_mv_in_px)
               tb_flags |= PRISM_FLAG_MV_IN_PIXELS;
            if (st->trackb_mv_flip_y)
               tb_flags |= PRISM_FLAG_MV_FLIP_Y;
            if (st->trackb_reset_pending) {
               tb_flags |= PRISM_FLAG_RESET_HISTORY;
               st->trackb_reset_pending = false;
            }
            if (tb_neg) { tb_mv_sx = -1.0f; tb_mv_sy = -1.0f; }
            if (tb_flipy) tb_flags ^= PRISM_FLAG_MV_FLIP_Y;
            if (!st->trackb_logged_arm) {
               st->trackb_logged_arm = true;
               fprintf(stderr, "[ChromaVK PRISM] Track B armed! mv=%ux%u dep=%ux%u hl=%ux%u ui=%ux%u depth_inv=%d mv_px=%d flip_y=%d neg=%d hudless=%d ui_ov=%d\n",
                       st->trackb_mv_w, st->trackb_mv_h,
                       st->trackb_dep_w, st->trackb_dep_h,
                       st->trackb_hl_w, st->trackb_hl_h,
                       st->trackb_ui_w, st->trackb_ui_h,
                       (int)st->trackb_depth_inv, (int)st->trackb_mv_in_px,
                       (int)((tb_flags & PRISM_FLAG_MV_FLIP_Y) != 0u), (int)tb_neg,
                       tb_hl_view ? 1 : 0, tb_ui_view ? 1 : 0);
            }
         }
      }
      mtx_unlock(&st->mtx);
   }

   tu_prism_execute_info ei = {
      .sType = (VkStructureType)1000739001,
      .srcColorView = st->auto_src_view,
      .dstColorView = st->auto_dst_view,
      .depthView = tb_dep_view,
      .motionVectorView = tb_mv_view,
      .hudlessView = tb_hl_view,
      .srcExtent = { sw, sh },
      .dstExtent = { dw, dh },
      .mvScaleX = tb_mv_sx,
      .mvScaleY = tb_mv_sy,
      .sharpness = st->auto_sharpness,
      .flags = tb_flags | ((st->auto_frames == 0) ? PRISM_FLAG_RESET_HISTORY : 0u),
   };
   tu_CmdPrismExecuteCHROMA(cb, st->auto_session, &ei);

   /* auto_dst -> real swapchain image (dst_vk_img) */
   prism_img_barrier(device, cb, st->auto_dst_img,
                     VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
   if (is_proxy) {
      prism_img_barrier(device, cb, src_vk_img,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                        VK_ACCESS_2_TRANSFER_READ_BIT, 0,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
      prism_img_barrier(device, cb, dst_vk_img,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        0, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
   } else {
      prism_img_barrier(device, cb, dst_vk_img,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
   }

   VkImageBlit blit_out = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .srcOffsets = { { 0, 0, 0 }, { (int32_t)dw, (int32_t)dh, 1 } },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstOffsets = { { 0, 0, 0 }, { (int32_t)dw, (int32_t)dh, 1 } },
   };
   device->vk.dispatch_table.CmdBlitImage(cb, st->auto_dst_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                          dst_vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                          1, &blit_out, VK_FILTER_NEAREST);

   {
      mtx_lock(&st->mtx);
      struct tu_prism_session *as = prism_lookup_session(device, st->auto_session);
      if (as)
         as->fg_sr_hud_view = (n_fg > 0u) ? st->auto_dst_view : VK_NULL_HANDLE;
      mtx_unlock(&st->mtx);
   }
   if (n_fg > 0u) {
      prism_img_barrier(device, cb, st->auto_dst_img,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   }

   prism_img_barrier(device, cb, dst_vk_img,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
   device->vk.dispatch_table.EndCommandBuffer(cb);

   uint32_t wc = pPresentInfo->waitSemaphoreCount;
   VkPipelineStageFlags *stages = NULL;
   VkPipelineStageFlags stack_stages[8];
   if (wc > 0) {
      stages = (wc <= 8) ? stack_stages : (VkPipelineStageFlags *)malloc(wc * sizeof(VkPipelineStageFlags));
      for (uint32_t i = 0; i < wc; i++)
         stages[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
   }
   VkSemaphore cur_pres_sem = st->auto_pres_sem[img_idx & 7u];
   VkSemaphore cb1_sigs[2] = { cur_pres_sem, st->auto_fg_dep_sem[slot] };
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .waitSemaphoreCount = wc,
      .pWaitSemaphores = pPresentInfo->pWaitSemaphores,
      .pWaitDstStageMask = stages,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
      .signalSemaphoreCount = (n_fg > 0u) ? 2u : 1u,
      .pSignalSemaphores = cb1_sigs,
   };
   VkResult sres = device->vk.dispatch_table.QueueSubmit(_queue, 1, &si, st->auto_fence[slot]);
   if (stages && stages != stack_stages)
      free(stages);
   if (sres != VK_SUCCESS)
      return wsi_common_queue_present(device->physical_device->vk.wsi_device,
                                      &queue->vk, pPresentInfo);
   st->auto_fence_used[slot] = true;
   st->auto_frames++;

   /* Measure real frame cadence for smooth FG pacing.
    * Adaptive inline mode (PACE=2) only sleeps when cadence is locked to a
    * known frame-rate cap with idle limiter headroom; on CPU/GPU-bound or
    * drifting frames (e.g. crowded scenes), it immediately drops sleep to 0
    * so synchronous clock_nanosleep never compounds frame drops. */
   uint64_t now_ns = prism_mono_ns();
   uint64_t raw_dt_ns = 0ULL;
   if (st->auto_last_real_ns > 0) {
      uint64_t raw_dt = now_ns - st->auto_last_real_ns;
      if (raw_dt >= 8000000ULL && raw_dt <= 120000000ULL) {
         raw_dt_ns = raw_dt;
         uint64_t diff = (raw_dt > st->auto_ema_dt_ns)
            ? (raw_dt - st->auto_ema_dt_ns)
            : (st->auto_ema_dt_ns - raw_dt);
         st->auto_ema_dt_ns = (st->auto_ema_dt_ns * 3ULL + raw_dt) / 4ULL;
         st->auto_dt_var_ns = (st->auto_dt_var_ns * 3ULL + diff) / 4ULL;
      }
   }
   st->auto_last_real_ns = now_ns;
   uint64_t step_ns = (n_fg > 0u) ? (st->auto_ema_dt_ns / (uint64_t)(n_fg + 1u)) : 0ULL;
   if (step_ns > 35000000ULL) step_ns = 35000000ULL;
   if (step_ns < 4000000ULL && n_fg > 0u) step_ns = 4000000ULL;

   if (st->auto_pace_mode == 2u && n_fg > 0u) {
      static const uint64_t cap_periods_ns[] = {
         13888889ULL, /* 72 fps (144 Hz / 2) */
         16666667ULL, /* 60 fps */
         20833333ULL, /* 48 fps (144 Hz / 3) */
         25000000ULL, /* 40 fps */
         27777778ULL, /* 36 fps (144 Hz / 4) */
         33333333ULL, /* 30 fps */
         41666667ULL, /* 24 fps */
      };
      if (st->auto_pace_target_dt_ns > 0ULL && raw_dt_ns > 0ULL) {
         bool missed_raw = (raw_dt_ns > st->auto_pace_target_dt_ns + 2500000ULL);
         bool missed_ema = (st->auto_ema_dt_ns > st->auto_pace_target_dt_ns + 1500000ULL);
         bool drifted = (st->auto_dt_var_ns * 12ULL > st->auto_ema_dt_ns);
         if (missed_raw || missed_ema || drifted) {
            st->auto_pace_cap_ns = 0ULL;
            st->auto_pace_target_dt_ns = 0ULL;
            st->auto_pace_cooldown = 60u;
         }
      }
      if (st->auto_pace_cooldown > 0u) {
         st->auto_pace_cooldown--;
         st->auto_pace_cap_ns = 0ULL;
      } else if (st->auto_dt_var_ns * 20ULL <= st->auto_ema_dt_ns) {
         uint64_t matched = 0ULL;
         for (size_t ci = 0; ci < sizeof(cap_periods_ns) / sizeof(cap_periods_ns[0]); ci++) {
            uint64_t cp = cap_periods_ns[ci];
            uint64_t d = (st->auto_ema_dt_ns > cp) ? (st->auto_ema_dt_ns - cp) : (cp - st->auto_ema_dt_ns);
            if (d <= 1200000ULL) {
               matched = cp;
               break;
            }
         }
         if (matched > 0ULL) {
            st->auto_pace_target_dt_ns = matched;
            uint64_t goal = matched / (uint64_t)(n_fg + 1u);
            if (goal > 16000000ULL) goal = 16000000ULL;
            if (st->auto_pace_cap_ns + 1000000ULL < goal)
               st->auto_pace_cap_ns += 1000000ULL;
            else
               st->auto_pace_cap_ns = goal;
         } else {
            st->auto_pace_target_dt_ns = 0ULL;
            st->auto_pace_cap_ns = 0ULL;
         }
      } else if (st->auto_pace_target_dt_ns == 0ULL) {
         st->auto_pace_cap_ns = 0ULL;
      }
   } else {
      st->auto_pace_cap_ns = step_ns;
   }
   /* Optional opt-in uncapped MFG inline spacing (CHROMAPRISM_MFG_PACE=1).
    * Default off so CPU-bound uncapped games like CP2077 never stall their game thread;
    * locked-cap pacing above (30/36/40/48/60/72 fps) and async PACE=1 remain active. */
   static int mfg_pace_init = 0;
   static bool mfg_pace_enable = false;
   if (!mfg_pace_init) {
      const char *me = getenv("CHROMAPRISM_MFG_PACE");
      mfg_pace_enable = (me && me[0] == '1');
      mfg_pace_init = 1;
   }
   if (st->auto_pace_mode == 2u && n_fg >= 2u && st->auto_pace_cap_ns == 0ULL &&
       mfg_pace_enable && st->auto_ema_dt_ns > 0ULL && st->auto_ema_dt_ns < 38000000ULL) {
      uint64_t mfg_step = (st->auto_ema_dt_ns * 6ULL) / ((uint64_t)(n_fg + 1u) * 10ULL);
      if (mfg_step < 3500000ULL) mfg_step = 3500000ULL;
      if (mfg_step > 7200000ULL) mfg_step = 7200000ULL;
      st->auto_pace_cap_ns = mfg_step;
   }
   st->auto_last_pace_ns = (st->auto_pace_mode == 2u) ? st->auto_pace_cap_ns : step_ns;

   bool use_pacer = (st->auto_pace_mode == 1u) && n_fg > 0u;
   bool use_inline_pace = (st->auto_pace_mode == 2u) && n_fg > 0u && st->auto_pace_cap_ns >= 1000000ULL;
   if (use_pacer)
      prism_pacer_ensure_started(device);

   /* Step A: Record & QueueSubmit ALL n_fg intermediate frames BACK-TO-BACK first so the GPU
    * executes TSR -> FG1 -> FG2 continuously at full speed with ZERO CPU-sleep bubble! */
   uint32_t fg_submitted = 0u;
   VkSemaphore fg_pres_sems[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
   for (uint32_t k = 0; k < n_fg; k++) {
      VkCommandBuffer fcb = st->auto_fg_cmd[slot][k];
      device->vk.dispatch_table.ResetCommandBuffer(fcb, 0);
      device->vk.dispatch_table.BeginCommandBuffer(fcb, &bi);

      prism_img_barrier(device, fcb, st->auto_fg_img,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      tu_prism_execute_info fei = {
         .sType = (VkStructureType)1000739001,
         .srcColorView = st->auto_src_view,
         .dstColorView = st->auto_fg_view,
         .depthView = tb_dep_view,
         .motionVectorView = tb_mv_view,
         .hudlessView = tb_hl_view,
         .srcExtent = { sw, sh },
         .dstExtent = { dw, dh },
         .mvScaleX = tb_mv_sx,
         .mvScaleY = tb_mv_sy,
         .interpAlpha = (float)(k + 1u) / (float)st->auto_fg,
         .flags = (tb_flags & ~PRISM_FLAG_RESET_HISTORY) | PRISM_FLAG_GENERATE_FRAME,
      };
      tu_CmdPrismExecuteCHROMA(fcb, st->auto_session, &fei);

      prism_img_barrier(device, fcb, st->auto_fg_img,
                        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
      prism_img_barrier(device, fcb, fg_vk_img[k],
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        0, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
      device->vk.dispatch_table.CmdBlitImage(fcb, st->auto_fg_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                             fg_vk_img[k], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                             1, &blit_out, VK_FILTER_NEAREST);
      prism_img_barrier(device, fcb, fg_vk_img[k],
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT, 0,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
      device->vk.dispatch_table.EndCommandBuffer(fcb);

      VkSemaphore fg_waits[2] = {
         st->auto_fg_sem_acq[slot][k],
         (k == 0u) ? st->auto_fg_dep_sem[slot] : st->auto_fg_chain_sem[slot][k - 1u],
      };
      VkPipelineStageFlags fg_wstages[2] = {
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      };
      VkSemaphore fg_pres_sem = st->auto_pres_sem[fg_idx[k] & 7u];
      VkSemaphore fg_sigs[2] = {
         fg_pres_sem,
         (k + 1u < n_fg) ? st->auto_fg_chain_sem[slot][k] : VK_NULL_HANDLE,
      };
      VkSubmitInfo fsi = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .waitSemaphoreCount = 2u,
         .pWaitSemaphores = fg_waits,
         .pWaitDstStageMask = fg_wstages,
         .commandBufferCount = 1u,
         .pCommandBuffers = &fcb,
         .signalSemaphoreCount = (k + 1u < n_fg) ? 2u : 1u,
         .pSignalSemaphores = fg_sigs,
      };
      if (device->vk.dispatch_table.QueueSubmit(_queue, 1, &fsi, st->auto_fg_fence[slot][k]) != VK_SUCCESS)
         break;
      st->auto_fg_fence_used[slot][k] = true;
      st->auto_fg_gen++;
      fg_pres_sems[fg_submitted] = fg_pres_sem;
      fg_submitted++;
   }

   /* Step B: Present the already-submitted FG frames in chronological order with smooth pacing */
   uint64_t frame_sleep_ns = 0ULL;
   for (uint32_t k = 0; k < fg_submitted; k++) {
      VkSemaphore fg_pres_sem = fg_pres_sems[k];
      if (use_pacer && st->pacer_started) {
         pthread_mutex_lock(&st->pacer_mtx);
         if (st->pacer_count < 16u) {
            uint64_t seq = ++st->pacer_next_seq;
            st->pacer_ring[st->pacer_tail] = (struct tu_prism_pacer_item) {
               .queue = queue,
               .swapchain = pPresentInfo->pSwapchains[0],
               .img_idx = fg_idx[k],
               .pres_sem = fg_pres_sem,
               .gpu_fence = st->auto_fg_fence[slot][k],
               .slot = (uint32_t)slot,
               .sub_idx = k,
               .total_subs = fg_submitted + 1u,
               .is_proxy = is_proxy,
               .target_ns = now_ns + (uint64_t)k * step_ns,
               .seq = seq,
            };
            st->pacer_tail = (st->pacer_tail + 1u) & 15u;
            st->pacer_count++;
            st->pacer_slot_pending[slot]++;
            pthread_cond_signal(&st->pacer_cv);
         }
         pthread_mutex_unlock(&st->pacer_mtx);
      } else {
         VkPresentInfoKHR fg_pi = {
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = 1u,
            .pWaitSemaphores = &fg_pres_sem,
            .swapchainCount = 1u,
            .pSwapchains = pPresentInfo->pSwapchains,
            .pImageIndices = &fg_idx[k],
         };
         wsi_common_queue_present(device->physical_device->vk.wsi_device, &queue->vk, &fg_pi);
         if (use_inline_pace) {
            uint64_t pace_step = st->auto_pace_cap_ns;
            uint64_t next_target = now_ns + (uint64_t)(k + 1u) * pace_step;
            uint64_t max_target = now_ns + (uint64_t)(k + 1u) * 16000000ULL;
            if (next_target > max_target) next_target = max_target;
            uint64_t cur_ns = prism_mono_ns();
            if (next_target > cur_ns) {
               struct timespec rts;
               uint64_t rem = next_target - cur_ns;
               rts.tv_sec = (time_t)(rem / 1000000000ULL);
               rts.tv_nsec = (long)(rem % 1000000000ULL);
               clock_nanosleep(CLOCK_MONOTONIC, 0, &rts, NULL);
               uint64_t after_ns = prism_mono_ns();
               if (after_ns > cur_ns)
                  frame_sleep_ns += after_ns - cur_ns;
            }
         }
      }
   }
   st->auto_last_sleep_ns = frame_sleep_ns;

   if (st->auto_frames == 1 || st->auto_frames == 10 || (st->auto_frames % 60) == 0) {
      tu_prism_status pst = { .sType = (VkStructureType)1000739002 };
      double g_avg = 0.0, g_min = 0.0, g_max = 0.0;
      uint64_t pacer_dt_snap = 0ULL;
      pthread_mutex_lock(&st->pacer_mtx);
      pacer_dt_snap = st->pacer_ema_gpu_dt_ns;
      if (st->pacer_glass_cnt > 0u) {
         g_avg = ((double)st->pacer_glass_sum_ns / (double)st->pacer_glass_cnt) / 1e6;
         g_min = (double)st->pacer_glass_min_ns / 1e6;
         g_max = (double)st->pacer_glass_max_ns / 1e6;
         st->pacer_glass_sum_ns = 0ULL;
         st->pacer_glass_min_ns = 0ULL;
         st->pacer_glass_max_ns = 0ULL;
         st->pacer_glass_cnt = 0u;
      }
      pthread_mutex_unlock(&st->pacer_mtx);
      if (tu_GetPrismStatusCHROMA(dev, st->auto_session, &pst) == VK_SUCCESS) {
         fprintf(stderr, "[ChromaVK PRISM] %s frame=%llu gen=%llu skip=%llu %ux%u->%ux%u fg=%ux pace=%.1fms dt=%.1fms glass=%.1fms(%.1f..%.1f) trackB=%d backend=%s\n",
                 is_proxy ? "proxy" : "auto",
                 (unsigned long long)st->auto_frames,
                 (unsigned long long)st->auto_fg_gen,
                 (unsigned long long)st->auto_fg_skip,
                 sw, sh, dw, dh, st->auto_fg,
                 (double)(pacer_dt_snap ? (pacer_dt_snap / (st->auto_fg ? st->auto_fg : 1u)) : st->auto_last_pace_ns) / 1e6,
                 (double)(pacer_dt_snap ? pacer_dt_snap : st->auto_ema_dt_ns) / 1e6,
                 g_avg, g_min, g_max,
                 tb_active_now ? 1 : 0,
                 pst.activeBackend == 1 ? "NPU-HVX" : "GPU");
      }
   }

   if (use_pacer && st->pacer_started && fg_submitted > 0u) {
      VkResult prev_res = VK_SUCCESS;
      pthread_mutex_lock(&st->pacer_mtx);
      if (st->pacer_count < 16u) {
         uint64_t seq = ++st->pacer_next_seq;
         st->pacer_ring[st->pacer_tail] = (struct tu_prism_pacer_item) {
            .queue = queue,
            .swapchain = pPresentInfo->pSwapchains[0],
            .img_idx = img_idx,
            .pres_sem = cur_pres_sem,
            .gpu_fence = st->auto_fence[slot],
            .slot = (uint32_t)slot,
            .sub_idx = fg_submitted,
            .total_subs = fg_submitted + 1u,
            .is_proxy = is_proxy,
            .target_ns = now_ns + (uint64_t)fg_submitted * step_ns,
            .seq = seq,
         };
         st->pacer_tail = (st->pacer_tail + 1u) & 15u;
         st->pacer_count++;
         st->pacer_slot_pending[slot]++;
         pthread_cond_signal(&st->pacer_cv);
         prev_res = st->pacer_last_res;
         st->pacer_last_res = VK_SUCCESS;
      } else {
         pthread_mutex_unlock(&st->pacer_mtx);
         prism_pacer_flush(st);
         VkPresentInfoKHR mod_pi = *pPresentInfo;
         mod_pi.waitSemaphoreCount = 1;
         mod_pi.pWaitSemaphores = &cur_pres_sem;
         VkResult pres_res = wsi_common_queue_present(device->physical_device->vk.wsi_device,
                                                      &queue->vk, &mod_pi);
         if (is_proxy && pres_res == VK_SUBOPTIMAL_KHR) {
            if (pPresentInfo->pResults) pPresentInfo->pResults[0] = VK_SUCCESS;
            return VK_SUCCESS;
         }
         return pres_res;
      }
      pthread_mutex_unlock(&st->pacer_mtx);
      if (pPresentInfo->pResults)
         pPresentInfo->pResults[0] = prev_res;
      return prev_res;
   }

   prism_pacer_flush(st);
   VkPresentInfoKHR mod_pi = *pPresentInfo;
   mod_pi.waitSemaphoreCount = 1;
   mod_pi.pWaitSemaphores = &cur_pres_sem;
   VkResult pres_res = wsi_common_queue_present(device->physical_device->vk.wsi_device,
                                                &queue->vk, &mod_pi);
   /* Proxy intentionally presents dw x dh onto an app-sized sw x sh surface;
    * WSI reports VK_SUBOPTIMAL_KHR every frame, which causes DXGI/vkd3d-proton
    * to destroy and recreate the swapchain in a loop. */
   if (is_proxy && pres_res == VK_SUBOPTIMAL_KHR) {
      if (pPresentInfo->pResults)
         pPresentInfo->pResults[0] = VK_SUCCESS;
      return VK_SUCCESS;
   }
   if (is_proxy && pres_res != VK_SUCCESS) {
      static VkResult last_pres_res = VK_SUCCESS;
      if (pres_res != last_pres_res) {
         last_pres_res = pres_res;
         fprintf(stderr, "[ChromaVK PRISM] proxy present returned %d\n", (int)pres_res);
      }
   }
   return pres_res;
}

PFN_vkVoidFunction
tu_prism_get_device_proc_addr(const char *pName)
{
   if (!pName)
      return NULL;
   if (!strcmp(pName, "vkCreatePrismSessionCHROMA"))
      return (PFN_vkVoidFunction)tu_CreatePrismSessionCHROMA;
   if (!strcmp(pName, "vkDestroyPrismSessionCHROMA"))
      return (PFN_vkVoidFunction)tu_DestroyPrismSessionCHROMA;
   if (!strcmp(pName, "vkCmdPrismExecuteCHROMA"))
      return (PFN_vkVoidFunction)tu_CmdPrismExecuteCHROMA;
   if (!strcmp(pName, "vkGetPrismStatusCHROMA"))
      return (PFN_vkVoidFunction)tu_GetPrismStatusCHROMA;
   if (!strcmp(pName, "vkCreateSwapchainKHR"))
      return (PFN_vkVoidFunction)tu_prism_CreateSwapchainKHR;
   if (!strcmp(pName, "vkGetSwapchainImagesKHR"))
      return (PFN_vkVoidFunction)tu_prism_GetSwapchainImagesKHR;
   if (!strcmp(pName, "vkDestroySwapchainKHR"))
      return (PFN_vkVoidFunction)tu_prism_DestroySwapchainKHR;
   if (!strcmp(pName, "vkAcquireNextImageKHR"))
      return (PFN_vkVoidFunction)tu_prism_AcquireNextImageKHR;
   if (!strcmp(pName, "vkAcquireNextImage2KHR"))
      return (PFN_vkVoidFunction)tu_prism_AcquireNextImage2KHR;
   if (!strcmp(pName, "vkQueuePresentKHR"))
      return (PFN_vkVoidFunction)tu_prism_QueuePresentKHR;
   return NULL;
}
