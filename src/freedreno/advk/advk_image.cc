/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Image, ImageView & Sampler (backed directly by freedreno fdl6/fdl8).
 */

#include "advk_private.h"

#include "util/format/u_format_pack.h"
#include "util/format/u_format_zs.h"
#include "vk_format.h"
#ifdef VK_USE_PLATFORM_ANDROID_KHR
#include "vk_android.h"
#if ANDROID_API_LEVEL >= 26
#include <vndk/hardware_buffer.h>
#endif
#endif
#include <stdlib.h>

static enum fdl_view_type
advk_view_type(VkImageViewType t)
{
   switch (t) {
   case VK_IMAGE_VIEW_TYPE_1D:
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      return FDL_VIEW_TYPE_1D;
   case VK_IMAGE_VIEW_TYPE_CUBE:
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return FDL_VIEW_TYPE_CUBE;
   case VK_IMAGE_VIEW_TYPE_3D:
      return FDL_VIEW_TYPE_3D;
   default:
      return FDL_VIEW_TYPE_2D;
   }
}

static unsigned char
advk_swiz(VkComponentSwizzle sw, unsigned char identity)
{
   switch (sw) {
   case VK_COMPONENT_SWIZZLE_ZERO: return PIPE_SWIZZLE_0;
   case VK_COMPONENT_SWIZZLE_ONE:  return PIPE_SWIZZLE_1;
   case VK_COMPONENT_SWIZZLE_R:    return PIPE_SWIZZLE_X;
   case VK_COMPONENT_SWIZZLE_G:    return PIPE_SWIZZLE_Y;
   case VK_COMPONENT_SWIZZLE_B:    return PIPE_SWIZZLE_Z;
   case VK_COMPONENT_SWIZZLE_A:    return PIPE_SWIZZLE_W;
   default:                        return identity;
   }
}

bool
advk_format_supports_ubwc(const struct advk_physical_device *pdev,
                          VkFormat format)
{
   enum pipe_format pfmt = vk_format_to_pipe_format(format);
   if (pfmt == PIPE_FORMAT_NONE || util_format_is_compressed(pfmt))
      return false;
   if (util_format_get_num_planes(pfmt) > 1)
      return false;
   if (format == VK_FORMAT_D32_SFLOAT_S8_UINT)
      return !pdev->info->props.broken_ds_ubwc_quirk;
   if (util_format_is_depth_or_stencil(pfmt)) {
      if (pdev->info->props.broken_ds_ubwc_quirk)
         return false;
      if (pfmt == PIPE_FORMAT_S8_UINT)
         return pdev->info->props.has_8bpp_ubwc;
      return fd6_pipe2depth(pfmt) != (enum a6xx_depth_format)~0;
   }
   uint32_t cpp = util_format_get_blocksize(pfmt);
   if (!util_is_power_of_two_or_zero(cpp) || cpp == 0 || cpp > 32)
      return false;
   if (cpp == 1 && !pdev->info->props.has_8bpp_ubwc)
      return false;
   return fd6_color_format_supported(pdev->info, pfmt, TILE6_3);
}

static bool
advk_image_ubwc_possible(const struct advk_physical_device *pdev,
                         const VkImageCreateInfo *ci)
{
   if (pdev->instance->debug_flags & ADVK_DEBUG_NOUBWC)
      return false;
   if (ci->imageType == VK_IMAGE_TYPE_1D)
      return false;
   if (ci->imageType == VK_IMAGE_TYPE_3D && ci->mipLevels > 1)
      return false;
   if (ci->samples > VK_SAMPLE_COUNT_1_BIT)
      return false;
   if (ci->extent.width < 16)
      return false;
   if (!advk_format_supports_ubwc(pdev, ci->format))
      return false;
   if (ci->usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT)
      return false;
   /* Enable UBWC for storage images on A7xx/A8xx GPUs with hardware UAV UBWC
    * support (matching Turnip tu_image.cc); disable for FSR quality buffers
    * (GRAS_QUALITY_BUFFER has no flag buffer) and 64-bit integer images. */
   if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
       !pdev->info->props.supports_uav_ubwc)
      return false;
   if (ci->usage & VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR)
      return false;
   if (ci->format == VK_FORMAT_R64_UINT || ci->format == VK_FORMAT_R64_SINT)
      return false;
   if (ci->flags & (VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                    VK_IMAGE_CREATE_EXTENDED_USAGE_BIT))
      return false;

   if (ci->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
      if (pdev->info->props.ubwc_all_formats_compatible)
         return true;
      const VkImageFormatListCreateInfo *fmt_list =
         vk_find_struct_const(ci->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
      if (!fmt_list || fmt_list->viewFormatCount == 0)
         return false;
      enum fd6_ubwc_compat_type base =
         fd6_ubwc_compat_mode(pdev->info, vk_format_to_pipe_format(ci->format));
      if (base == FD6_UBWC_UNKNOWN_COMPAT)
         return false;
      for (uint32_t i = 0; i < fmt_list->viewFormatCount; i++) {
         enum pipe_format vf = vk_format_to_pipe_format(fmt_list->pViewFormats[i]);
         if (fd6_ubwc_compat_mode(pdev->info, vf) != base)
            return false;
      }
   }

   return true;
}

template <chip CHIP>
static void
advk_init_lrz_layout_hw(struct fdl_lrz_layout *lrz_layout,
                        struct fdl_layout *layout,
                        const struct fd_dev_info *info,
                        uint32_t lrz_offset,
                        uint32_t array_layers)
{
   fdl6_lrz_layout_init<CHIP>(lrz_layout, layout, 0, 0, info, lrz_offset, array_layers);
}

static bool
advk_host_copy_needs_linear(const struct advk_physical_device *pdev,
                            const VkImageCreateInfo *ci)
{
   enum pipe_format pfmt = vk_format_to_pipe_format(ci->format);
   if (pfmt == PIPE_FORMAT_NONE)
      return true;
   /* Hardware RB/CCU depth/stencil attachments do not support TILE6_LINEAR;
    * keep depth/stencil images tiled and handle partial D24S8 host copies
    * through fdl6 tiled staging. */
   if (util_format_is_depth_or_stencil(pfmt))
      return false;
   if (pdev->ubwc_config.macrotile_mode == FDL_MACROTILE_INVALID)
      return true;
   if (ci->samples > VK_SAMPLE_COUNT_1_BIT)
      return true;
   if (vk_format_get_plane_count(ci->format) > 1)
      return true;
   uint32_t cpp = util_format_get_blocksize(pfmt);
   if (cpp != 1 && cpp != 2 && cpp != 4 && cpp != 8 && cpp != 16)
      return true;
   bool is_mutable = (ci->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0;
   /* Avoid special single-sampled non-mutable R8G8 tile swizzle unsupported by fdl6_memcpy. */
   if (cpp == 2 && util_format_get_nr_components(pfmt) == 2 && !is_mutable)
      return true;
   /* Avoid channel-order mismatch on non-mutable tiled BGRA/ARGB/ABGR formats. */
   if (fd6_color_swap(pfmt, TILE6_LINEAR, false) !=
       fd6_color_swap(pfmt, TILE6_3, is_mutable))
      return true;
   return false;
}

static uint32_t
advk_aspect_to_plane(const struct advk_image *img, VkImageAspectFlags aspect)
{
   if (img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
      return (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) ? 1u : 0u;
   if (aspect & VK_IMAGE_ASPECT_PLANE_2_BIT)
      return MIN2(2u, img->plane_count - 1u);
   if (aspect & VK_IMAGE_ASPECT_PLANE_1_BIT)
      return MIN2(1u, img->plane_count - 1u);
   return 0u;
}

static VkResult
advk_image_init_layout(struct advk_device *dev,
                       struct advk_image *img,
                       const VkImageCreateInfo *pCreateInfo)
{
   struct advk_physical_device *pdev = dev->pdev;
   enum pipe_format pfmt = vk_format_to_pipe_format(pCreateInfo->format);
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(pCreateInfo->format);
   const struct wsi_image_create_info *wsi_info =
      vk_find_struct_const(pCreateInfo->pNext, WSI_IMAGE_CREATE_INFO_MESA);
   const VkImageAlignmentControlCreateInfoMESA *align_ctrl =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_ALIGNMENT_CONTROL_CREATE_INFO_MESA);

   bool linear = false;
   bool ubwc = false;
   bool force_ubwc = false;
   struct fdl_explicit_layout explicit_layout = {};
   const struct fdl_explicit_layout *explicit_ptr = NULL;
   img->drm_modifier = DRM_FORMAT_MOD_INVALID;
   img->plane_count = 1;

   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkImageDrmFormatModifierExplicitCreateInfoEXT *exp_info =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
      const VkImageDrmFormatModifierListCreateInfoEXT *list_info =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
      uint64_t chosen = DRM_FORMAT_MOD_LINEAR;
      if (exp_info) {
         chosen = exp_info->drmFormatModifier;
         if (exp_info->drmFormatModifierPlaneCount > 0 && exp_info->pPlaneLayouts) {
            explicit_layout.offset = exp_info->pPlaneLayouts[0].offset;
            explicit_layout.pitch = exp_info->pPlaneLayouts[0].rowPitch;
            explicit_ptr = &explicit_layout;
         }
      } else if (list_info) {
         bool has_qcom = false;
         bool has_lin = false;
         for (uint32_t i = 0; i < list_info->drmFormatModifierCount; i++) {
            if (list_info->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_QCOM_COMPRESSED)
               has_qcom = true;
            else if (list_info->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_LINEAR)
               has_lin = true;
         }
         if (has_qcom && advk_format_supports_ubwc(pdev, pCreateInfo->format) &&
             !(pdev->instance->debug_flags & ADVK_DEBUG_NOUBWC)) {
            chosen = DRM_FORMAT_MOD_QCOM_COMPRESSED;
         } else if (has_lin) {
            chosen = DRM_FORMAT_MOD_LINEAR;
         } else if (list_info->drmFormatModifierCount > 0) {
            chosen = list_info->pDrmFormatModifiers[0];
         }
      }
      img->drm_modifier = chosen;
      if (chosen == DRM_FORMAT_MOD_QCOM_COMPRESSED) {
         linear = false;
         ubwc = true;
         force_ubwc = true;
      } else {
         linear = true;
         ubwc = false;
      }
   } else if (pCreateInfo->tiling == VK_IMAGE_TILING_LINEAR ||
              (wsi_info && wsi_info->scanout) ||
              ycbcr_info != NULL) {
      linear = true;
      ubwc = false;
   } else {
      linear = false;
      ubwc = advk_image_ubwc_possible(pdev, pCreateInfo);
      if ((dev->vk.enabled_features.indirectMemoryToImageCopy ||
           dev->vk.enabled_features.indirectCopy) &&
          (pCreateInfo->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
         ubwc = false;
         /* Hardware RB depth/stencil does not support TILE6_LINEAR; keep D/S
          * tiled (copy_mem_to_img_indirect writes TILE6_3 via bindless fdl6_view). */
         if (!util_format_is_depth_or_stencil(pfmt) &&
             advk_host_copy_needs_linear(pdev, pCreateInfo))
            linear = true;
      }
      const VkImageCompressionControlEXT *comp_ctrl =
         vk_find_struct_const(pCreateInfo->pNext, IMAGE_COMPRESSION_CONTROL_EXT);
      if (comp_ctrl && comp_ctrl->flags == VK_IMAGE_COMPRESSION_DISABLED_EXT)
         ubwc = false;
      if (img->vk.tiling_control == VK_IMAGE_TILING_CONTROL_MIN_SIZE_EXT)
         ubwc = false;
      if ((pCreateInfo->usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT) &&
          !util_format_is_depth_or_stencil(pfmt) &&
          advk_host_copy_needs_linear(pdev, pCreateInfo)) {
         linear = true;
         ubwc = false;
         img->forced_linear_host = true;
      }
   }

   uint64_t total = 0;
   uint32_t align_req = 4096u;

   if (ycbcr_info && ycbcr_info->n_planes >= 2) {
      bool disjoint = (pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT) != 0;
      img->plane_count = ycbcr_info->n_planes;
      ubwc = false;
      for (uint32_t p = 0; p < ycbcr_info->n_planes; p++) {
         struct fdl_image_params pparams = {
            .format = vk_format_to_pipe_format(ycbcr_info->planes[p].format),
            .nr_samples = pCreateInfo->samples,
            .width0 = vk_format_get_plane_width(pCreateInfo->format, p, pCreateInfo->extent.width),
            .height0 = vk_format_get_plane_height(pCreateInfo->format, p, pCreateInfo->extent.height),
            .depth0 = pCreateInfo->extent.depth,
            .mip_levels = pCreateInfo->mipLevels,
            .array_size = pCreateInfo->arrayLayers,
            .tile_mode = linear ? TILE6_LINEAR : TILE6_3,
            .ubwc = false,
            .force_ubwc = false,
            .is_3d = pCreateInfo->imageType == VK_IMAGE_TYPE_3D,
            .is_mutable = !!(pCreateInfo->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT),
            .plane = p,
         };
         if (!fdl6_layout_image(&img->layout[p], pdev->info, &pparams, NULL))
            return vk_error(dev, VK_ERROR_FORMAT_NOT_SUPPORTED);
         uint32_t p_align = MAX2(img->layout[p].base_align, 4096u);
         img->plane_size[p] = align64(MAX2(img->layout[p].size, UINT64_C(4096)), 4096);
         if (disjoint) {
            img->plane_offset[p] = 0;
         } else {
            img->plane_offset[p] = align64(total, p_align);
            total = img->plane_offset[p] + img->plane_size[p];
         }
         align_req = MAX2(align_req, p_align);
      }
      if (disjoint)
         total = img->plane_size[0];
   } else {
      enum pipe_format layout_pfmt =
         (pCreateInfo->format == VK_FORMAT_D32_SFLOAT_S8_UINT) ? PIPE_FORMAT_Z32_FLOAT :
         (pfmt == PIPE_FORMAT_R64_UINT || pfmt == PIPE_FORMAT_R64_SINT) ? PIPE_FORMAT_R32G32_UINT :
         pfmt;
      struct fdl_image_params params = {
         .format = layout_pfmt,
         .nr_samples = pCreateInfo->samples,
         .width0 = pCreateInfo->extent.width,
         .height0 = pCreateInfo->extent.height,
         .depth0 = pCreateInfo->extent.depth,
         .mip_levels = pCreateInfo->mipLevels,
         .array_size = pCreateInfo->arrayLayers,
         .tile_mode = linear ? TILE6_LINEAR : TILE6_3,
         .ubwc = ubwc,
         .force_ubwc = force_ubwc,
         .is_3d = pCreateInfo->imageType == VK_IMAGE_TYPE_3D,
         .is_mutable = !!(pCreateInfo->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT),
      };

      if (!fdl6_layout_image(&img->layout[0], pdev->info, &params, explicit_ptr))
         return vk_error(dev, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      img->plane_offset[0] = 0;
      img->plane_size[0] = align64(MAX2(img->layout[0].size, UINT64_C(4096)), 4096);
      total = img->layout[0].size;
      align_req = MAX2(img->layout[0].base_align, 4096u);

      if (pCreateInfo->format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         img->plane_count = 2;
         params.format = PIPE_FORMAT_S8_UINT;
         params.ubwc = false;
         params.force_ubwc = false;
         fdl6_layout_image(&img->layout[1], pdev->info, &params, NULL);
         uint32_t s_align = MAX2(img->layout[1].base_align, 4096u);
         img->plane_offset[1] = align64(total, s_align);
         img->plane_size[1] = align64(MAX2(img->layout[1].size, UINT64_C(4096)), 4096);
         total = img->plane_offset[1] + img->layout[1].size;
         align_req = MAX2(align_req, s_align);
      }

      /* Allocate A7xx/A8xx LRZ early-Z buffer + fast-clear metadata for tiled 2D
       * single-sample depth images. */
      bool has_depth_aspect =
         (pCreateInfo->format == VK_FORMAT_D32_SFLOAT_S8_UINT) ||
         (pfmt != PIPE_FORMAT_S8_UINT && util_format_has_depth(util_format_description(pfmt)) &&
          fd6_pipe2depth(pfmt) != (enum a6xx_depth_format)~0);
      if (has_depth_aspect && !linear &&
          !(pdev->instance->debug_flags & ADVK_DEBUG_NOLRZ) &&
          pCreateInfo->tiling == VK_IMAGE_TILING_OPTIMAL &&
          pCreateInfo->imageType == VK_IMAGE_TYPE_2D &&
          pCreateInfo->samples == VK_SAMPLE_COUNT_1_BIT &&
          (pCreateInfo->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
          pdev->info->props.enable_lrz_fast_clear &&
          total < (UINT32_MAX - (16u << 20))) {
         uint32_t lrz_off = (uint32_t)align64(total, 4096);
         ADVK_CALLX(dev, advk_init_lrz_layout_hw)(
            &img->lrz_layout, &img->layout[0], pdev->info, lrz_off,
            pCreateInfo->arrayLayers);
         if (img->lrz_layout.lrz_total_size > 0 &&
             fdl6_lrz_fc_fully_covered(&img->lrz_layout)) {
            img->lrz_enabled = true;
            total = (uint64_t)lrz_off + img->lrz_layout.lrz_total_size;
         } else {
            memset(&img->lrz_layout, 0, sizeof(img->lrz_layout));
            img->lrz_enabled = false;
         }
      }
   }

   if (align_ctrl && align_ctrl->maximumRequestedAlignment >= 4096u)
      align_req = MIN2(align_req, align_ctrl->maximumRequestedAlignment);

   img->total_size = align64(MAX2(total, UINT64_C(4096)), 4096);
   img->alignment = align_req;
   img->ubwc_enabled = img->layout[0].ubwc;
   return VK_SUCCESS;
}

#ifdef VK_USE_PLATFORM_ANDROID_KHR
static VkResult
advk_image_init_anb_layout(struct advk_device *dev,
                           struct advk_image *img,
                           const VkImageCreateInfo *pCreateInfo,
                           const VkNativeBufferANDROID *anb)
{
   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info = {};
   VkSubresourceLayout layouts[3] = {};
   bool have_layout = false;

   if (vk_android_get_ugralloc() != NULL) {
      VkNativeBufferANDROID local_anb = *anb;
      local_anb.pNext = pCreateInfo->pNext;
      VkImageCreateInfo query_ci = *pCreateInfo;
      query_ci.pNext = &local_anb;

      if (vk_android_get_anb_layout(&query_ci, &mod_info, layouts,
                                    ARRAY_SIZE(layouts)) == VK_SUCCESS) {
         have_layout = true;
      }
   }

   if (!have_layout) {
      mod_info.sType =
         VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT;
      mod_info.drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
      mod_info.drmFormatModifierPlaneCount = 1;
      mod_info.pPlaneLayouts = layouts;
      layouts[0].offset = 0;
      layouts[0].rowPitch =
         (uint64_t)anb->stride * vk_format_get_blocksize(pCreateInfo->format);
   }

   if (mod_info.drmFormatModifier == DRM_FORMAT_MOD_QCOM_COMPRESSED) {
      if (!advk_format_supports_ubwc(dev->pdev, pCreateInfo->format) ||
          (dev->pdev->instance->debug_flags & ADVK_DEBUG_NOUBWC)) {
         mod_info.drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
      }
   } else if (mod_info.drmFormatModifier != DRM_FORMAT_MOD_LINEAR) {
      mod_info.drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
   }

   mod_info.pNext = pCreateInfo->pNext;
   VkImageCreateInfo local_ci = *pCreateInfo;
   local_ci.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   local_ci.pNext = &mod_info;
   img->vk.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;

   VkResult res = advk_image_init_layout(dev, img, &local_ci);
   if (res != VK_SUCCESS && mod_info.drmFormatModifierPlaneCount > 0) {
      /* Fallback if gralloc reported an unaligned stride for explicit layout. */
      mod_info.drmFormatModifierPlaneCount = 0;
      mod_info.pPlaneLayouts = NULL;
      res = advk_image_init_layout(dev, img, &local_ci);
   }
   return res;
}

#if ANDROID_API_LEVEL >= 26
VkResult
advk_image_init_ahb_layout(struct advk_device *dev,
                           struct advk_image *img,
                           struct AHardwareBuffer *ahb)
{
   const VkImageCreateInfo *ci = img->vk.android_deferred_create_info;
   if (!ci)
      return VK_SUCCESS;

   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info = {};
   VkSubresourceLayout layouts[3] = {};
   bool have_layout = false;

   if (vk_android_get_ugralloc() != NULL &&
       vk_android_get_ahb_layout(ahb, &mod_info, layouts,
                                 ARRAY_SIZE(layouts)) == VK_SUCCESS) {
      have_layout = true;
   }

   if (!have_layout) {
      AHardwareBuffer_Desc desc = {};
      AHardwareBuffer_describe(ahb, &desc);
      mod_info.sType =
         VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT;
      mod_info.drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
      mod_info.drmFormatModifierPlaneCount = 1;
      mod_info.pPlaneLayouts = layouts;
      layouts[0].offset = 0;
      layouts[0].rowPitch =
         (uint64_t)desc.stride * vk_format_get_blocksize(ci->format);
   }

   if (mod_info.drmFormatModifier == DRM_FORMAT_MOD_QCOM_COMPRESSED) {
      if (!advk_format_supports_ubwc(dev->pdev, ci->format) ||
          (dev->pdev->instance->debug_flags & ADVK_DEBUG_NOUBWC)) {
         mod_info.drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
      }
   } else if (mod_info.drmFormatModifier != DRM_FORMAT_MOD_LINEAR) {
      mod_info.drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
   }

   mod_info.pNext = ci->pNext;
   VkImageCreateInfo local_ci = *ci;
   local_ci.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   local_ci.pNext = &mod_info;
   img->vk.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;

   VkResult res = advk_image_init_layout(dev, img, &local_ci);
   if (res != VK_SUCCESS && mod_info.drmFormatModifierPlaneCount > 0) {
      mod_info.drmFormatModifierPlaneCount = 0;
      mod_info.pPlaneLayouts = NULL;
      res = advk_image_init_layout(dev, img, &local_ci);
   }
   return res;
}
#endif
#endif

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateImage(VkDevice _device,
                 const VkImageCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator,
                 VkImage *pImage)
{
   VK_FROM_HANDLE(advk_device, dev, _device);

   struct advk_image *img = static_cast<struct advk_image *>(
      vk_image_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*img)));
   if (!img)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

#ifdef VK_USE_PLATFORM_ANDROID_KHR
   const VkNativeBufferANDROID *anb =
      vk_find_struct_const(pCreateInfo->pNext, NATIVE_BUFFER_ANDROID);
   if (anb) {
      VkResult res = advk_image_init_anb_layout(dev, img, pCreateInfo, anb);
      if (res != VK_SUCCESS) {
         vk_image_destroy(&dev->vk, pAllocator, &img->vk);
         return res;
      }

      res = vk_android_import_anb(&dev->vk, pCreateInfo, pAllocator, &img->vk);
      if (res != VK_SUCCESS) {
         vk_image_destroy(&dev->vk, pAllocator, &img->vk);
         return vk_error(dev, res);
      }

      *pImage = advk_image_to_handle(img);
      return VK_SUCCESS;
   }

   const VkImageSwapchainCreateInfoKHR *swapchain_info =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_SWAPCHAIN_CREATE_INFO_KHR);
   bool defer_android = swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE;
#if ANDROID_API_LEVEL >= 26
   const VkExternalMemoryImageCreateInfo *ext_mem_info =
      vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO);
   if (ext_mem_info &&
       (ext_mem_info->handleTypes &
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)) {
      defer_android = true;
   }
#endif
   if (defer_android) {
      VkResult res = vk_android_init_deferred_image(&dev->vk, &img->vk,
                                                    pCreateInfo, pAllocator);
      if (res != VK_SUCCESS) {
         vk_image_destroy(&dev->vk, pAllocator, &img->vk);
         return vk_error(dev, res);
      }

      *pImage = advk_image_to_handle(img);
      return VK_SUCCESS;
   }
#endif

   VkResult res = advk_image_init_layout(dev, img, pCreateInfo);
   if (res != VK_SUCCESS) {
      vk_image_destroy(&dev->vk, pAllocator, &img->vk);
      return res;
   }

   *pImage = advk_image_to_handle(img);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetImageDrmFormatModifierPropertiesEXT(
   VkDevice _device,
   VkImage _image,
   VkImageDrmFormatModifierPropertiesEXT *pProperties)
{
   VK_FROM_HANDLE(advk_image, img, _image);
   pProperties->drmFormatModifier = img->drm_modifier;
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyImage(VkDevice _device,
                  VkImage _image,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_image, img, _image);
   if (!img)
      return;
   vk_image_destroy(&dev->vk, pAllocator, &img->vk);
}

static void
advk_fill_image_mem_reqs(struct advk_device *dev,
                         const struct advk_image *img,
                         VkImageAspectFlagBits plane_aspect,
                         VkMemoryRequirements2 *pMemoryRequirements)
{
   bool disjoint = (img->vk.create_flags & VK_IMAGE_CREATE_DISJOINT_BIT) != 0;
   uint64_t sz = img->total_size;
   uint32_t al = img->alignment;
   bool is_ahb = false;
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
   if (img->vk.external_handle_types &
       VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) {
      is_ahb = true;
      if (sz == 0) {
         sz = align64(MAX2((uint64_t)img->vk.extent.width * img->vk.extent.height *
                           vk_format_get_blocksize(img->vk.format), UINT64_C(4096)), 4096);
         al = MAX2(al, 4096u);
      }
   }
#endif
   if (disjoint && plane_aspect != 0) {
      uint32_t p = advk_aspect_to_plane(img, plane_aspect);
      sz = img->plane_size[p];
      al = MAX2(img->layout[p].base_align, 4096u);
   }
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = sz,
      .alignment = MAX2(al, 4096u),
      .memoryTypeBits = dev->pdev->has_cached_coherent ? 0x3u : 0x1u,
   };
   vk_foreach_struct(stype, ext, pMemoryRequirements->pNext) {
      if (stype == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         auto *ded = static_cast<VkMemoryDedicatedRequirements *>(ext);
         ded->prefersDedicatedAllocation = is_ahb ? VK_TRUE : VK_FALSE;
         ded->requiresDedicatedAllocation = is_ahb ? VK_TRUE : VK_FALSE;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_GetDeviceImageMemoryRequirements(
   VkDevice _device,
   const VkDeviceImageMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VkImage tmp_handle = VK_NULL_HANDLE;
   if (advk_CreateImage(_device, pInfo->pCreateInfo, NULL, &tmp_handle) != VK_SUCCESS) {
      memset(&pMemoryRequirements->memoryRequirements, 0, sizeof(VkMemoryRequirements));
      return;
   }
   VK_FROM_HANDLE(advk_image, img, tmp_handle);
   advk_fill_image_mem_reqs(dev, img, pInfo->planeAspect, pMemoryRequirements);
   advk_DestroyImage(_device, tmp_handle, NULL);
}

VKAPI_ATTR void VKAPI_CALL
advk_GetImageMemoryRequirements2(
   VkDevice _device,
   const VkImageMemoryRequirementsInfo2 *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_image, img, pInfo->image);
   const VkImagePlaneMemoryRequirementsInfo *plane_info =
      vk_find_struct_const(pInfo->pNext, IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO);
   advk_fill_image_mem_reqs(dev, img,
                            plane_info ? plane_info->planeAspect : (VkImageAspectFlagBits)0,
                            pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
advk_GetImageSubresourceLayout2(VkDevice _device,
                                VkImage _image,
                                const VkImageSubresource2 *pSubresource,
                                VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(advk_image, img, _image);
   uint32_t plane = advk_aspect_to_plane(img, pSubresource->imageSubresource.aspectMask);
   const struct fdl_layout *l = &img->layout[plane];
   uint32_t lvl = pSubresource->imageSubresource.mipLevel;
   uint32_t layer = pSubresource->imageSubresource.arrayLayer;
   bool disjoint = (img->vk.create_flags & VK_IMAGE_CREATE_DISJOINT_BIT) != 0;
   uint64_t p_off = disjoint ? 0 : img->plane_offset[plane];

   vk_foreach_struct(stype, ext, pLayout->pNext) {
      if (stype == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT) {
         auto *cp = static_cast<VkImageCompressionPropertiesEXT *>(ext);
         cp->imageCompressionFlags = img->ubwc_enabled
            ? VK_IMAGE_COMPRESSION_DEFAULT_EXT
            : VK_IMAGE_COMPRESSION_DISABLED_EXT;
         cp->imageCompressionFixedRateFlags = VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
      }
   }

   if (img->ubwc_enabled && plane == 0 &&
       (img->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT ||
        (pSubresource->imageSubresource.aspectMask & VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT))) {
      pLayout->subresourceLayout = (VkSubresourceLayout){
         .offset = fdl_ubwc_offset(l, lvl, layer),
         .size = l->size,
         .rowPitch = fdl_pitch(l, lvl),
         .arrayPitch = l->layer_size,
         .depthPitch = l->slices[lvl].size0,
      };
      return;
   }

   uint64_t slice_sz = l->slices[lvl].size0;
   uint64_t sub_sz = (img->vk.image_type == VK_IMAGE_TYPE_3D)
                        ? (slice_sz * u_minify(img->vk.extent.depth, lvl))
                        : slice_sz;

   pLayout->subresourceLayout = (VkSubresourceLayout){
      .offset = p_off + fdl_surface_offset(l, lvl, layer),
      .size = sub_sz,
      .rowPitch = fdl_pitch(l, lvl),
      .arrayPitch = l->layer_size,
      .depthPitch = slice_sz,
   };
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_BindImageMemory2(VkDevice _device,
                      uint32_t bindInfoCount,
                      const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   (void)dev;
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(advk_image, img, pBindInfos[i].image);
      VkDeviceMemory mem_handle = pBindInfos[i].memory;
      VkDeviceSize mem_offset = pBindInfos[i].memoryOffset;

#ifdef VK_USE_PLATFORM_ANDROID_KHR
      const VkNativeBufferANDROID *anb =
         vk_find_struct_const(pBindInfos[i].pNext, NATIVE_BUFFER_ANDROID);
      if (anb && img->vk.android_deferred_create_info) {
         VkResult res = advk_image_init_anb_layout(
            dev, img, img->vk.android_deferred_create_info, anb);
         if (res != VK_SUCCESS)
            return res;
         res = vk_android_import_anb_memory(&dev->vk, &img->vk, anb, &dev->vk.alloc);
         if (res != VK_SUCCESS)
            return vk_error(dev, res);
         mem_handle = img->vk.anb_memory;
         mem_offset = 0;
      }
#endif

      VK_FROM_HANDLE(advk_device_memory, mem, mem_handle);
      if (!mem)
         continue;
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
      if (mem->vk.ahardware_buffer && img->vk.android_deferred_create_info &&
          img->total_size == 0) {
         VkResult res = advk_image_init_ahb_layout(dev, img, mem->vk.ahardware_buffer);
         if (res != VK_SUCCESS)
            return res;
      }
#endif
      const VkBindImagePlaneMemoryInfo *plane_info =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_IMAGE_PLANE_MEMORY_INFO);
      if (plane_info) {
         uint32_t p = advk_aspect_to_plane(img, plane_info->planeAspect);
         img->plane_bo[p] = mem->bo;
         img->plane_bo_offset[p] = mem_offset;
         img->plane_iova[p] = mem->bo->iova + mem_offset;
         if (p == 0) {
            img->bo = mem->bo;
            img->bo_offset = mem_offset;
            img->iova = img->plane_iova[0];
         }
      } else {
         img->bo = mem->bo;
         img->bo_offset = mem_offset;
         img->iova = mem->bo->iova + mem_offset;
         uint32_t nplanes = MAX2(img->plane_count, 1u);
         for (uint32_t p = 0; p < nplanes; p++) {
            img->plane_bo[p] = mem->bo;
            img->plane_bo_offset[p] = mem_offset + img->plane_offset[p];
            img->plane_iova[p] = mem->bo->iova + img->plane_bo_offset[p];
         }
      }
      img->ubwc_needs_init = img->ubwc_enabled;
   }
   return VK_SUCCESS;
}

template <chip CHIP>
static void
advk_init_fdl_view_hw(struct fdl6_view *out_view,
                      const struct fdl_layout *plane_layout,
                      const struct fdl_view_args *args,
                      bool has_z24s8)
{
   const struct fdl_layout *layouts[3] = {
      plane_layout, NULL, NULL
   };
   fdl6_view_init<CHIP>(out_view, layouts, args, has_z24s8);
}

void
advk_init_fdl_view(struct advk_device *dev,
                   struct fdl6_view *out_view,
                   const struct fdl_layout *plane_layout,
                   const struct fdl_view_args *args)
{
   ADVK_CALLX(dev, advk_init_fdl_view_hw)(
      out_view, plane_layout, args, dev->pdev->info->props.has_z24uint_s8uint);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateImageView(VkDevice _device,
                     const VkImageViewCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkImageView *pView)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_image, img, pCreateInfo->image);

   struct advk_image_view *iview = static_cast<struct advk_image_view *>(
      vk_image_view_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*iview)));
   if (!iview)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   iview->image = img;
   iview->plane_count = 1;

   const VkImageViewMinLodCreateInfoEXT *min_lod_info =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT);
   const VkImageViewSlicedCreateInfoEXT *sliced_info =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_VIEW_SLICED_CREATE_INFO_EXT);

   uint32_t z_offset = 0;
   uint32_t z_count = iview->vk.extent.depth;
   if (sliced_info && img->vk.image_type == VK_IMAGE_TYPE_3D) {
      z_offset = sliced_info->sliceOffset;
      z_count = (sliced_info->sliceCount == VK_REMAINING_3D_SLICES_EXT)
                   ? (iview->vk.extent.depth - z_offset)
                   : sliced_info->sliceCount;
   }

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(iview->vk.format);
   if (ycbcr_info && ycbcr_info->n_planes >= 2) {
      iview->plane_count = ycbcr_info->n_planes;
      for (uint32_t p = 0; p < ycbcr_info->n_planes; p++) {
         struct fdl_view_args args = {
            .iova = img->plane_iova[p],
            .base_miplevel = iview->vk.base_mip_level,
            .level_count = iview->vk.level_count,
            .base_array_layer = iview->vk.base_array_layer,
            .layer_count = iview->vk.layer_count,
            .storage_z_slice_offset = z_offset,
            .storage_z_slice_count = z_count,
            .min_lod_clamp = min_lod_info ? min_lod_info->minLod : 0.0f,
            .swiz = { PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W },
            .format = vk_format_to_pipe_format(ycbcr_info->planes[p].format),
            .type = advk_view_type(iview->vk.view_type),
         };
         struct fdl6_view *dst_v = (p == 0) ? &iview->view : &iview->extra_views[p - 1];
         ADVK_CALLX(dev, advk_init_fdl_view_hw)(
            dst_v, &img->layout[p], &args, dev->pdev->info->props.has_z24uint_s8uint);
      }
      *pView = advk_image_view_to_handle(iview);
      return VK_SUCCESS;
   }

   uint32_t plane = advk_aspect_to_plane(img, iview->vk.aspects);
   const struct fdl_layout *plane_layout = &img->layout[plane];
   uint64_t plane_iova = img->plane_iova[plane] ? img->plane_iova[plane]
                                                : (img->iova + img->plane_offset[plane]);
   enum pipe_format view_pfmt = vk_format_to_pipe_format(iview->vk.format);
   if (img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      view_pfmt = (iview->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT)
                     ? PIPE_FORMAT_S8_UINT : PIPE_FORMAT_Z32_FLOAT;
   } else if (iview->vk.format == VK_FORMAT_D24_UNORM_S8_UINT &&
              iview->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT) {
      view_pfmt = PIPE_FORMAT_X24S8_UINT;
   } else if (view_pfmt == PIPE_FORMAT_R64_UINT || view_pfmt == PIPE_FORMAT_R64_SINT) {
      view_pfmt = PIPE_FORMAT_R32G32_UINT;
   }

   struct fdl_view_args args = {
      .iova = plane_iova,
      .base_miplevel = iview->vk.base_mip_level,
      .level_count = iview->vk.level_count,
      .base_array_layer = iview->vk.base_array_layer,
      .layer_count = iview->vk.layer_count,
      .storage_z_slice_offset = z_offset,
      .storage_z_slice_count = z_count,
      .min_lod_clamp = min_lod_info ? min_lod_info->minLod : 0.0f,
      .swiz = {
         ycbcr_info ? (unsigned char)PIPE_SWIZZLE_X : advk_swiz(pCreateInfo->components.r, PIPE_SWIZZLE_X),
         ycbcr_info ? (unsigned char)PIPE_SWIZZLE_Y : advk_swiz(pCreateInfo->components.g, PIPE_SWIZZLE_Y),
         ycbcr_info ? (unsigned char)PIPE_SWIZZLE_Z : advk_swiz(pCreateInfo->components.b, PIPE_SWIZZLE_Z),
         ycbcr_info ? (unsigned char)PIPE_SWIZZLE_W : advk_swiz(pCreateInfo->components.a, PIPE_SWIZZLE_W),
      },
      .format = view_pfmt,
      .type = advk_view_type(iview->vk.view_type),
   };

   ADVK_CALLX(dev, advk_init_fdl_view_hw)(
      &iview->view, plane_layout, &args, dev->pdev->info->props.has_z24uint_s8uint);

   *pView = advk_image_view_to_handle(iview);
   return VK_SUCCESS;
}

/* =========================================================================
 * VK_EXT_host_image_copy (Core Vulkan 1.4)
 * ========================================================================= */

static uint8_t *
advk_image_map_plane(struct advk_device *dev, struct advk_image *img, uint32_t plane)
{
   struct advk_bo *bo = img->plane_bo[plane] ? img->plane_bo[plane] : img->bo;
   uint64_t bo_off = img->plane_bo[plane] ? img->plane_bo_offset[plane]
                                          : (img->bo_offset + img->plane_offset[plane]);
   if (!bo)
      return NULL;
   void *base = advk_bo_map(dev, bo);
   if (!base)
      return NULL;
   return static_cast<uint8_t *>(base) + bo_off;
}

static void
advk_host_copy_mem_image_region(struct advk_device *dev,
                                struct advk_image *img,
                                void *host_ptr,
                                uint32_t mem_row_len,
                                uint32_t mem_img_height,
                                const VkImageSubresourceLayers *subres,
                                VkOffset3D offset,
                                VkExtent3D extent,
                                VkHostImageCopyFlags flags,
                                bool mem_to_img)
{
   uint32_t plane = advk_aspect_to_plane(img, subres->aspectMask);
   uint8_t *plane_base = advk_image_map_plane(dev, img, plane);
   if (!plane_base || !host_ptr)
      return;

   const struct fdl_layout *l = &img->layout[plane];
   enum pipe_format pfmt = l->format;
   uint32_t bw = util_format_get_blockwidth(pfmt);
   uint32_t bh = util_format_get_blockheight(pfmt);
   uint32_t cpp = l->cpp;
   uint32_t mip = subres->mipLevel;

   bool is_z24s8 = (img->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ||
                    img->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32);
   bool z24_depth_only = is_z24s8 && (subres->aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT);
   bool z24_stencil_only = is_z24s8 && (subres->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT);
   uint32_t mem_cpp = z24_stencil_only ? 1u : cpp;

   bool is_3d = (img->vk.image_type == VK_IMAGE_TYPE_3D);
   uint32_t base_slice = is_3d ? (uint32_t)offset.z : subres->baseArrayLayer;
   uint32_t slice_count = is_3d ? extent.depth
                                : vk_image_subresource_layer_count(&img->vk, subres);
   uint8_t *host = static_cast<uint8_t *>(host_ptr);

   if (flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) {
      uint64_t slice_sz = l->slices[mip].size0;
      for (uint32_t s = 0; s < slice_count; s++) {
         uint8_t *img_p = plane_base + fdl_surface_offset(l, mip, base_slice + s);
         uint8_t *mem_p = host + s * slice_sz;
         if (mem_to_img)
            memcpy(img_p, mem_p, slice_sz);
         else
            memcpy(mem_p, img_p, slice_sz);
      }
      return;
   }

   uint32_t w = DIV_ROUND_UP(extent.width, bw);
   uint32_t h = DIV_ROUND_UP(extent.height, bh);
   uint32_t x = (uint32_t)offset.x / bw;
   uint32_t y = (uint32_t)offset.y / bh;
   if (w == 0 || h == 0)
      return;

   uint32_t row_blocks = mem_row_len ? DIV_ROUND_UP(mem_row_len, bw) : w;
   uint32_t img_rows = mem_img_height ? DIV_ROUND_UP(mem_img_height, bh) : h;
   uint32_t mem_pitch = row_blocks * mem_cpp;
   uint64_t mem_slice_stride = (uint64_t)mem_pitch * img_rows;
   uint32_t img_pitch = fdl_pitch(l, mip);
   bool tiled = (fdl_tile_mode(l, mip) != TILE6_LINEAR);

   uint8_t *z24_tmp = NULL;
   uint32_t z24_tmp_pitch = w * 4u;
   if (tiled && (z24_stencil_only || z24_depth_only)) {
      z24_tmp = static_cast<uint8_t *>(malloc((size_t)z24_tmp_pitch * h));
      if (!z24_tmp)
         return;
   }

   for (uint32_t s = 0; s < slice_count; s++) {
      uint8_t *img_slice = plane_base + fdl_surface_offset(l, mip, base_slice + s);
      uint8_t *mem_slice = host + s * mem_slice_stride;

      if (z24_stencil_only || z24_depth_only) {
         if (tiled) {
            fdl6_memcpy_tiled_to_linear(
               x, y, w, h,
               reinterpret_cast<char *>(z24_tmp),
               reinterpret_cast<const char *>(img_slice),
               l, mip, z24_tmp_pitch, &dev->pdev->ubwc_config);
         }
         for (uint32_t row = 0; row < h; row++) {
            uint8_t *ip = tiled
               ? (z24_tmp + (size_t)row * z24_tmp_pitch)
               : (img_slice + (size_t)(y + row) * img_pitch + (size_t)x * 4u);
            uint8_t *mp = mem_slice + (size_t)row * mem_pitch;
            for (uint32_t col = 0; col < w; col++) {
               if (z24_stencil_only) {
                  if (mem_to_img)
                     ip[col * 4u + 3u] = mp[col];
                  else
                     mp[col] = ip[col * 4u + 3u];
               } else {
                  if (mem_to_img) {
                     ip[col * 4u + 0u] = mp[col * 4u + 0u];
                     ip[col * 4u + 1u] = mp[col * 4u + 1u];
                     ip[col * 4u + 2u] = mp[col * 4u + 2u];
                  } else {
                     mp[col * 4u + 0u] = ip[col * 4u + 0u];
                     mp[col * 4u + 1u] = ip[col * 4u + 1u];
                     mp[col * 4u + 2u] = ip[col * 4u + 2u];
                     mp[col * 4u + 3u] = 0;
                  }
               }
            }
         }
         if (tiled && mem_to_img) {
            fdl6_memcpy_linear_to_tiled(
               x, y, w, h,
               reinterpret_cast<char *>(img_slice),
               reinterpret_cast<const char *>(z24_tmp),
               l, mip, z24_tmp_pitch, &dev->pdev->ubwc_config);
         }
      } else if (tiled) {
         if (mem_to_img) {
            fdl6_memcpy_linear_to_tiled(
               x, y, w, h,
               reinterpret_cast<char *>(img_slice),
               reinterpret_cast<const char *>(mem_slice),
               l, mip, mem_pitch, &dev->pdev->ubwc_config);
         } else {
            fdl6_memcpy_tiled_to_linear(
               x, y, w, h,
               reinterpret_cast<char *>(mem_slice),
               reinterpret_cast<const char *>(img_slice),
               l, mip, mem_pitch, &dev->pdev->ubwc_config);
         }
      } else {
         uint32_t row_bytes = w * cpp;
         for (uint32_t row = 0; row < h; row++) {
            uint8_t *ip = img_slice + (size_t)(y + row) * img_pitch + (size_t)x * cpp;
            uint8_t *mp = mem_slice + (size_t)row * mem_pitch;
            if (mem_to_img)
               memcpy(ip, mp, row_bytes);
            else
               memcpy(mp, ip, row_bytes);
         }
      }
   }
   free(z24_tmp);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_TransitionImageLayout(VkDevice _device,
                           uint32_t transitionCount,
                           const VkHostImageLayoutTransitionInfo *pTransitions)
{
   (void)_device;
   (void)transitionCount;
   (void)pTransitions;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CopyMemoryToImage(VkDevice _device,
                       const VkCopyMemoryToImageInfo *pCopyMemoryToImageInfo)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_image, dst, pCopyMemoryToImageInfo->dstImage);
   for (uint32_t i = 0; i < pCopyMemoryToImageInfo->regionCount; i++) {
      const VkMemoryToImageCopy *r = &pCopyMemoryToImageInfo->pRegions[i];
      advk_host_copy_mem_image_region(
         dev, dst, const_cast<void *>(r->pHostPointer),
         r->memoryRowLength, r->memoryImageHeight,
         &r->imageSubresource, r->imageOffset, r->imageExtent,
         pCopyMemoryToImageInfo->flags, true);
   }
   __sync_synchronize();
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CopyImageToMemory(VkDevice _device,
                       const VkCopyImageToMemoryInfo *pCopyImageToMemoryInfo)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_image, src, pCopyImageToMemoryInfo->srcImage);
   __sync_synchronize();
   for (uint32_t i = 0; i < pCopyImageToMemoryInfo->regionCount; i++) {
      const VkImageToMemoryCopy *r = &pCopyImageToMemoryInfo->pRegions[i];
      advk_host_copy_mem_image_region(
         dev, src, r->pHostPointer,
         r->memoryRowLength, r->memoryImageHeight,
         &r->imageSubresource, r->imageOffset, r->imageExtent,
         pCopyImageToMemoryInfo->flags, false);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CopyImageToImage(VkDevice _device,
                      const VkCopyImageToImageInfo *pCopyImageToImageInfo)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_image, src, pCopyImageToImageInfo->srcImage);
   VK_FROM_HANDLE(advk_image, dst, pCopyImageToImageInfo->dstImage);
   __sync_synchronize();

   for (uint32_t i = 0; i < pCopyImageToImageInfo->regionCount; i++) {
      const VkImageCopy2 *r = &pCopyImageToImageInfo->pRegions[i];
      uint32_t s_plane = advk_aspect_to_plane(src, r->srcSubresource.aspectMask);
      uint32_t d_plane = advk_aspect_to_plane(dst, r->dstSubresource.aspectMask);
      uint8_t *s_base = advk_image_map_plane(dev, src, s_plane);
      uint8_t *d_base = advk_image_map_plane(dev, dst, d_plane);
      if (!s_base || !d_base)
         continue;

      const struct fdl_layout *sl = &src->layout[s_plane];
      const struct fdl_layout *dl = &dst->layout[d_plane];
      uint32_t smip = r->srcSubresource.mipLevel;
      uint32_t dmip = r->dstSubresource.mipLevel;
      uint32_t sbw = util_format_get_blockwidth(sl->format);
      uint32_t sbh = util_format_get_blockheight(sl->format);
      uint32_t dbw = util_format_get_blockwidth(dl->format);
      uint32_t dbh = util_format_get_blockheight(dl->format);
      uint32_t w = DIV_ROUND_UP(r->extent.width, sbw);
      uint32_t h = DIV_ROUND_UP(r->extent.height, sbh);
      if (w == 0 || h == 0)
         continue;

      uint32_t sx = (uint32_t)r->srcOffset.x / sbw;
      uint32_t sy = (uint32_t)r->srcOffset.y / sbh;
      uint32_t dx = (uint32_t)r->dstOffset.x / dbw;
      uint32_t dy = (uint32_t)r->dstOffset.y / dbh;
      bool s3d = (src->vk.image_type == VK_IMAGE_TYPE_3D);
      bool d3d = (dst->vk.image_type == VK_IMAGE_TYPE_3D);
      uint32_t sbase = s3d ? (uint32_t)r->srcOffset.z : r->srcSubresource.baseArrayLayer;
      uint32_t dbase = d3d ? (uint32_t)r->dstOffset.z : r->dstSubresource.baseArrayLayer;
      uint32_t slices = (s3d || d3d) ? r->extent.depth
                                     : vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);

      bool s_tiled = (fdl_tile_mode(sl, smip) != TILE6_LINEAR);
      bool d_tiled = (fdl_tile_mode(dl, dmip) != TILE6_LINEAR);
      uint32_t spitch = fdl_pitch(sl, smip);
      uint32_t dpitch = fdl_pitch(dl, dmip);
      uint32_t cpp = sl->cpp;

      bool s_z24 = (src->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ||
                    src->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32);
      bool d_z24 = (dst->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ||
                    dst->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32);
      bool partial_z24 = (s_z24 || d_z24) &&
                         (r->srcSubresource.aspectMask != (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));

      uint8_t *tmp = NULL;
      uint8_t *tmp2 = NULL;
      uint32_t tmp_pitch = w * cpp;
      if ((s_tiled && d_tiled) || (partial_z24 && (s_tiled || d_tiled))) {
         tmp = static_cast<uint8_t *>(malloc((size_t)tmp_pitch * h));
         if (!tmp)
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         if (partial_z24 && s_tiled && d_tiled) {
            tmp2 = static_cast<uint8_t *>(malloc((size_t)tmp_pitch * h));
            if (!tmp2) {
               free(tmp);
               return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
            }
         }
      }

      for (uint32_t s = 0; s < slices; s++) {
         uint8_t *s_slice = s_base + fdl_surface_offset(sl, smip, sbase + s);
         uint8_t *d_slice = d_base + fdl_surface_offset(dl, dmip, dbase + s);

         if (partial_z24) {
            bool do_d = (r->dstSubresource.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
            bool do_s = (r->dstSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
            uint8_t *s_lin = s_tiled ? tmp : NULL;
            uint8_t *d_lin = d_tiled ? (s_tiled ? tmp2 : tmp) : NULL;
            if (s_tiled) {
               fdl6_memcpy_tiled_to_linear(
                  sx, sy, w, h,
                  reinterpret_cast<char *>(s_lin),
                  reinterpret_cast<const char *>(s_slice),
                  sl, smip, tmp_pitch, &dev->pdev->ubwc_config);
            }
            if (d_tiled) {
               fdl6_memcpy_tiled_to_linear(
                  dx, dy, w, h,
                  reinterpret_cast<char *>(d_lin),
                  reinterpret_cast<const char *>(d_slice),
                  dl, dmip, tmp_pitch, &dev->pdev->ubwc_config);
            }
            for (uint32_t row = 0; row < h; row++) {
               uint8_t *sp = s_tiled
                  ? (s_lin + (size_t)row * tmp_pitch)
                  : (s_slice + (size_t)(sy + row) * spitch + (size_t)sx * 4u);
               uint8_t *dp = d_tiled
                  ? (d_lin + (size_t)row * tmp_pitch)
                  : (d_slice + (size_t)(dy + row) * dpitch + (size_t)dx * 4u);
               for (uint32_t col = 0; col < w; col++) {
                  if (do_d) {
                     dp[col * 4u + 0u] = sp[col * 4u + 0u];
                     dp[col * 4u + 1u] = sp[col * 4u + 1u];
                     dp[col * 4u + 2u] = sp[col * 4u + 2u];
                  }
                  if (do_s)
                     dp[col * 4u + 3u] = sp[col * 4u + 3u];
               }
            }
            if (d_tiled) {
               fdl6_memcpy_linear_to_tiled(
                  dx, dy, w, h,
                  reinterpret_cast<char *>(d_slice),
                  reinterpret_cast<const char *>(d_lin),
                  dl, dmip, tmp_pitch, &dev->pdev->ubwc_config);
            }
         } else if (!s_tiled && !d_tiled) {
            uint32_t row_bytes = w * cpp;
            for (uint32_t row = 0; row < h; row++) {
               memcpy(d_slice + (size_t)(dy + row) * dpitch + (size_t)dx * cpp,
                      s_slice + (size_t)(sy + row) * spitch + (size_t)sx * cpp,
                      row_bytes);
            }
         } else if (s_tiled && !d_tiled) {
            fdl6_memcpy_tiled_to_linear(
               sx, sy, w, h,
               reinterpret_cast<char *>(d_slice + (size_t)dy * dpitch + (size_t)dx * cpp),
               reinterpret_cast<const char *>(s_slice),
               sl, smip, dpitch, &dev->pdev->ubwc_config);
         } else if (!s_tiled && d_tiled) {
            fdl6_memcpy_linear_to_tiled(
               dx, dy, w, h,
               reinterpret_cast<char *>(d_slice),
               reinterpret_cast<const char *>(s_slice + (size_t)sy * spitch + (size_t)sx * cpp),
               dl, dmip, spitch, &dev->pdev->ubwc_config);
         } else {
            fdl6_memcpy_tiled_to_linear(
               sx, sy, w, h,
               reinterpret_cast<char *>(tmp),
               reinterpret_cast<const char *>(s_slice),
               sl, smip, tmp_pitch, &dev->pdev->ubwc_config);
            fdl6_memcpy_linear_to_tiled(
               dx, dy, w, h,
               reinterpret_cast<char *>(d_slice),
               reinterpret_cast<const char *>(tmp),
               dl, dmip, tmp_pitch, &dev->pdev->ubwc_config);
         }
      }
      free(tmp);
      free(tmp2);
   }

   __sync_synchronize();
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyImageView(VkDevice _device,
                      VkImageView _view,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_image_view, iview, _view);
   if (!iview)
      return;
   vk_image_view_destroy(&dev->vk, pAllocator, &iview->vk);
}

static enum a6xx_tex_clamp
advk_tex_clamp(VkSamplerAddressMode m)
{
   switch (m) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:               return A6XX_TEX_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:      return A6XX_TEX_MIRROR_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:        return A6XX_TEX_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:      return A6XX_TEX_CLAMP_TO_BORDER;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: return A6XX_TEX_MIRROR_CLAMP;
   default:                                           return A6XX_TEX_REPEAT;
   }
}

static enum a6xx_tex_filter
advk_tex_filter(VkFilter f, unsigned aniso)
{
   if (f == VK_FILTER_CUBIC_EXT)
      return A6XX_TEX_CUBIC;
   if (aniso > 0)
      return A6XX_TEX_ANISO;
   return f == VK_FILTER_LINEAR ? A6XX_TEX_LINEAR : A6XX_TEX_NEAREST;
}

static enum adreno_compare_func
advk_sampler_compare_op(VkCompareOp op)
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
   default:                             return FUNC_NEVER;
   }
}

static enum a6xx_reduction_mode
advk_reduction_mode(VkSamplerReductionMode mode)
{
   switch (mode) {
   case VK_SAMPLER_REDUCTION_MODE_MIN: return A6XX_REDUCTION_MODE_MIN;
   case VK_SAMPLER_REDUCTION_MODE_MAX: return A6XX_REDUCTION_MODE_MAX;
   default:                            return A6XX_REDUCTION_MODE_AVERAGE;
   }
}

void
advk_pack_border_color(struct advk_bcolor_entry *bcolor,
                       const VkClearColorValue *val,
                       bool is_int)
{
   memset(bcolor, 0, sizeof(*bcolor));
   memcpy(bcolor->fp32, val, 4 * sizeof(uint32_t));
   if (is_int) {
      uint32_t *fp16 = reinterpret_cast<uint32_t *>(&bcolor->fp16);
      fp16[0] = (val->uint32[0] & 0xffffu) | ((val->uint32[1] & 0xffffu) << 16);
      fp16[1] = (val->uint32[2] & 0xffffu) | ((val->uint32[3] & 0xffffu) << 16);
      bcolor->ui8 = (val->uint32[0] & 0xffu) |
                    ((val->uint32[1] & 0xffu) << 8) |
                    ((val->uint32[2] & 0xffu) << 16) |
                    ((val->uint32[3] & 0xffu) << 24);
      bcolor->si8 = bcolor->ui8;
      bcolor->rgb10a2 = (val->uint32[0] & 0x3ffu) |
                        ((val->uint32[1] & 0x3ffu) << 10) |
                        ((val->uint32[2] & 0x3ffu) << 20) |
                        ((val->uint32[3] & 0x3u) << 30);
      return;
   }
#define ADVK_PACK_F(field, fmt) \
   util_format_##fmt##_pack_rgba_float( \
      reinterpret_cast<uint8_t *>(&bcolor->field), 0, val->float32, 0, 1, 1)
   ADVK_PACK_F(ui16, r16g16b16a16_unorm);
   ADVK_PACK_F(si16, r16g16b16a16_snorm);
   ADVK_PACK_F(fp16, r16g16b16a16_float);
   ADVK_PACK_F(rgb565, r5g6b5_unorm);
   ADVK_PACK_F(rgb5a1, r5g5b5a1_unorm);
   ADVK_PACK_F(rgba4, r4g4b4a4_unorm);
   ADVK_PACK_F(ui8, r8g8b8a8_unorm);
   ADVK_PACK_F(si8, r8g8b8a8_snorm);
   ADVK_PACK_F(rgb10a2, r10g10b10a2_unorm);
   util_format_z24x8_unorm_pack_z_float(
      reinterpret_cast<uint8_t *>(&bcolor->z24), 0, val->float32, 0, 1, 1);
   ADVK_PACK_F(srgb, r16g16b16a16_float);
#undef ADVK_PACK_F
}

static int32_t
advk_alloc_custom_bcolor(struct advk_device *dev)
{
   simple_mtx_lock(&dev->bcolor_mtx);
   for (uint32_t w = 0; w < ARRAY_SIZE(dev->bcolor_used); w++) {
      uint64_t avail = ~dev->bcolor_used[w];
      if (avail) {
         uint32_t bit = (uint32_t)__builtin_ctzll(avail);
         dev->bcolor_used[w] |= (UINT64_C(1) << bit);
         simple_mtx_unlock(&dev->bcolor_mtx);
         return (int32_t)(w * 64 + bit);
      }
   }
   simple_mtx_unlock(&dev->bcolor_mtx);
   return -1;
}

static void
advk_free_custom_bcolor(struct advk_device *dev, int32_t idx)
{
   if (idx < 0 || idx >= ADVK_CUSTOM_BCOLOR_COUNT)
      return;
   simple_mtx_lock(&dev->bcolor_mtx);
   dev->bcolor_used[idx / 64] &= ~(UINT64_C(1) << (idx % 64));
   simple_mtx_unlock(&dev->bcolor_mtx);
}

static bool
advk_component_mapping_is_identity(const VkComponentMapping *m)
{
   return (m->r == VK_COMPONENT_SWIZZLE_IDENTITY || m->r == VK_COMPONENT_SWIZZLE_R) &&
          (m->g == VK_COMPONENT_SWIZZLE_IDENTITY || m->g == VK_COMPONENT_SWIZZLE_G) &&
          (m->b == VK_COMPONENT_SWIZZLE_IDENTITY || m->b == VK_COMPONENT_SWIZZLE_B) &&
          (m->a == VK_COMPONENT_SWIZZLE_IDENTITY || m->a == VK_COMPONENT_SWIZZLE_A);
}

static VkClearColorValue
advk_swizzle_bcolor_value(const VkClearColorValue *in,
                          const VkComponentMapping *m,
                          bool is_int)
{
   VkClearColorValue out = {};
   const VkComponentSwizzle sw[4] = { m->r, m->g, m->b, m->a };
   for (uint32_t i = 0; i < 4; i++) {
      VkComponentSwizzle s = sw[i];
      if (s == VK_COMPONENT_SWIZZLE_IDENTITY)
         s = static_cast<VkComponentSwizzle>(VK_COMPONENT_SWIZZLE_R + i);
      switch (s) {
      case VK_COMPONENT_SWIZZLE_ZERO:
         out.uint32[i] = 0;
         break;
      case VK_COMPONENT_SWIZZLE_ONE:
         if (is_int) out.uint32[i] = 1u;
         else out.float32[i] = 1.0f;
         break;
      case VK_COMPONENT_SWIZZLE_R: out.uint32[i] = in->uint32[0]; break;
      case VK_COMPONENT_SWIZZLE_G: out.uint32[i] = in->uint32[1]; break;
      case VK_COMPONENT_SWIZZLE_B: out.uint32[i] = in->uint32[2]; break;
      case VK_COMPONENT_SWIZZLE_A: out.uint32[i] = in->uint32[3]; break;
      default:                     out.uint32[i] = in->uint32[i]; break;
      }
   }
   return out;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateSampler(VkDevice _device,
                   const VkSamplerCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkSampler *pSampler)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   struct advk_sampler *samp = static_cast<struct advk_sampler *>(
      vk_sampler_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*samp)));
   if (!samp)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   samp->custom_bcolor_idx = -1;

   struct vk_sampler_state st;
   vk_sampler_state_init(&st, pCreateInfo);

   unsigned aniso = st.anisotropy_enable
      ? util_last_bit(MIN2(static_cast<uint32_t>(st.max_anisotropy) >> 1, 8u))
      : 0u;
   bool miplinear = (st.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR);
   float min_lod = CLAMP(st.min_lod, 0.0f, 4095.0f / 256.0f);
   float max_lod = CLAMP(st.max_lod, 0.0f, 4095.0f / 256.0f);

   enum a6xx_fast_border_color fast_bcolor = A6XX_BORDER_COLOR_0_0_0_0;
   bool fast_bcolor_en = true;
   uint32_t bcolor_idx = 0;

   bool has_bcolor_swiz = !advk_component_mapping_is_identity(&st.border_color_component_mapping);
   if (vk_border_color_is_custom(st.border_color) || has_bcolor_swiz) {
      fast_bcolor_en = false;
      int32_t cidx = advk_alloc_custom_bcolor(dev);
      if (cidx >= 0) {
         samp->custom_bcolor_idx = cidx;
         bcolor_idx = ADVK_BUILTIN_BCOLOR_COUNT + (uint32_t)cidx;
         bool is_int = vk_border_color_is_int(st.border_color);
         VkClearColorValue val = vk_border_color_is_custom(st.border_color)
            ? st.border_color_value
            : vk_border_color_value(st.border_color);
         if (has_bcolor_swiz)
            val = advk_swizzle_bcolor_value(&val, &st.border_color_component_mapping, is_int);
         advk_pack_border_color(&dev->global_map->bcolor_custom[cidx], &val, is_int);
      }
   } else {
      bcolor_idx = ((uint32_t)st.border_color < ADVK_BUILTIN_BCOLOR_COUNT)
                      ? (uint32_t)st.border_color : 0u;
      switch (st.border_color) {
      case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
      case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
         fast_bcolor = A6XX_BORDER_COLOR_0_0_0_0;
         break;
      case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
         fast_bcolor = A6XX_BORDER_COLOR_0_0_0_1;
         break;
      case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
      case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
         fast_bcolor = A6XX_BORDER_COLOR_1_1_1_1;
         break;
      default:
         fast_bcolor_en = false;
         break;
      }
   }

   if (dev->pdev->chip >= A8XX) {
      samp->descriptor[0] =
         COND(miplinear, A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR) |
         A8XX_TEX_SAMP_0_XY_MAG(advk_tex_filter(st.mag_filter, aniso)) |
         A8XX_TEX_SAMP_0_XY_MIN(advk_tex_filter(st.min_filter, aniso)) |
         A8XX_TEX_SAMP_0_WRAP_S(advk_tex_clamp(st.address_mode_u)) |
         A8XX_TEX_SAMP_0_WRAP_T(advk_tex_clamp(st.address_mode_v)) |
         A8XX_TEX_SAMP_0_WRAP_R(advk_tex_clamp(st.address_mode_w)) |
         A8XX_TEX_SAMP_0_LOD_BIAS(st.mip_lod_bias) |
         A8XX_TEX_SAMP_0_ANISO(static_cast<enum a6xx_tex_aniso>(aniso));

      samp->descriptor[1] =
         A8XX_TEX_SAMP_1_MAX_LOD(max_lod) |
         A8XX_TEX_SAMP_1_MIN_LOD(min_lod) |
         COND(st.compare_enable,
              A8XX_TEX_SAMP_1_COMPARE_FUNC(advk_sampler_compare_op(st.compare_op))) |
         COND(st.flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT,
              A8XX_TEX_SAMP_1_CUBEMAPSEAMLESSFILTOFF) |
         COND(st.unnormalized_coordinates, A8XX_TEX_SAMP_1_UNNORM_COORDS);

      if (st.reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
         samp->descriptor[1] |=
            A8XX_TEX_SAMP_1_REDUCTION_MODE(advk_reduction_mode(st.reduction_mode));
      }

      samp->descriptor[2] =
         A8XX_TEX_SAMP_2_BCOLOR(bcolor_idx) |
         A8XX_TEX_SAMP_2_FASTBORDERCOLOR(fast_bcolor) |
         COND(fast_bcolor_en, A8XX_TEX_SAMP_2_FASTBORDERCOLOREN);
      samp->descriptor[3] = 0;
   } else {
      samp->descriptor[0] =
         COND(miplinear, A6XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR) |
         A6XX_TEX_SAMP_0_XY_MAG(advk_tex_filter(st.mag_filter, aniso)) |
         A6XX_TEX_SAMP_0_XY_MIN(advk_tex_filter(st.min_filter, aniso)) |
         A6XX_TEX_SAMP_0_ANISO(static_cast<enum a6xx_tex_aniso>(aniso)) |
         A6XX_TEX_SAMP_0_WRAP_S(advk_tex_clamp(st.address_mode_u)) |
         A6XX_TEX_SAMP_0_WRAP_T(advk_tex_clamp(st.address_mode_v)) |
         A6XX_TEX_SAMP_0_WRAP_R(advk_tex_clamp(st.address_mode_w)) |
         A6XX_TEX_SAMP_0_LOD_BIAS(st.mip_lod_bias);

      samp->descriptor[1] =
         COND(st.flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT,
              A6XX_TEX_SAMP_1_CUBEMAPSEAMLESSFILTOFF) |
         COND(st.unnormalized_coordinates, A6XX_TEX_SAMP_1_UNNORM_COORDS) |
         A6XX_TEX_SAMP_1_MIN_LOD(min_lod) |
         A6XX_TEX_SAMP_1_MAX_LOD(max_lod) |
         COND(st.compare_enable,
              A6XX_TEX_SAMP_1_COMPARE_FUNC(advk_sampler_compare_op(st.compare_op)));

      samp->descriptor[2] =
         A6XX_TEX_SAMP_2_BCOLOR(bcolor_idx) |
         A6XX_TEX_SAMP_2_FASTBORDERCOLOR(fast_bcolor) |
         COND(fast_bcolor_en, A6XX_TEX_SAMP_2_FASTBORDERCOLOREN);
      if (st.reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
         samp->descriptor[2] |=
            A6XX_TEX_SAMP_2_REDUCTION_MODE(advk_reduction_mode(st.reduction_mode));
      }
      samp->descriptor[3] = 0;
   }

   *pSampler = advk_sampler_to_handle(samp);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroySampler(VkDevice _device,
                    VkSampler _sampler,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   VK_FROM_HANDLE(advk_sampler, samp, _sampler);
   if (!samp)
      return;
   if (samp->custom_bcolor_idx >= 0)
      advk_free_custom_bcolor(dev, samp->custom_bcolor_idx);
   vk_sampler_destroy(&dev->vk, pAllocator, &samp->vk);
}
