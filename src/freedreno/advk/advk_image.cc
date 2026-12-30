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
   /* Avoid UAV UBWC coherency quirk on storage images. */
   if (ci->usage & VK_IMAGE_USAGE_STORAGE_BIT)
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

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateImage(VkDevice _device,
                 const VkImageCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator,
                 VkImage *pImage)
{
   VK_FROM_HANDLE(advk_device, dev, _device);
   struct advk_physical_device *pdev = dev->pdev;

   struct advk_image *img = static_cast<struct advk_image *>(
      vk_image_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*img)));
   if (!img)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   enum pipe_format pfmt = vk_format_to_pipe_format(pCreateInfo->format);
   const struct wsi_image_create_info *wsi_info =
      vk_find_struct_const(pCreateInfo->pNext, WSI_IMAGE_CREATE_INFO_MESA);

   bool linear = false;
   bool ubwc = false;
   bool force_ubwc = false;
   struct fdl_explicit_layout explicit_layout = {};
   const struct fdl_explicit_layout *explicit_ptr = NULL;
   img->drm_modifier = DRM_FORMAT_MOD_INVALID;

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
              (wsi_info && wsi_info->scanout)) {
      linear = true;
      ubwc = false;
   } else {
      linear = false;
      ubwc = advk_image_ubwc_possible(pdev, pCreateInfo);
      const VkImageCompressionControlEXT *comp_ctrl =
         vk_find_struct_const(pCreateInfo->pNext, IMAGE_COMPRESSION_CONTROL_EXT);
      if (comp_ctrl && comp_ctrl->flags == VK_IMAGE_COMPRESSION_DISABLED_EXT)
         ubwc = false;
   }

   struct fdl_image_params params = {
      .format = (pCreateInfo->format == VK_FORMAT_D32_SFLOAT_S8_UINT)
                   ? PIPE_FORMAT_Z32_FLOAT : pfmt,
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

   if (!fdl6_layout_image(&img->layout[0], pdev->info, &params, explicit_ptr)) {
      vk_image_destroy(&dev->vk, pAllocator, &img->vk);
      return vk_error(dev, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
   }
   img->plane_offset[0] = 0;
   uint64_t total = img->layout[0].size;
   uint32_t align_req = MAX2(img->layout[0].base_align, 4096u);

   if (pCreateInfo->format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      params.format = PIPE_FORMAT_S8_UINT;
      params.ubwc = false;
      params.force_ubwc = false;
      fdl6_layout_image(&img->layout[1], pdev->info, &params, NULL);
      uint32_t s_align = MAX2(img->layout[1].base_align, 4096u);
      img->plane_offset[1] = align64(total, s_align);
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

   img->total_size = align64(MAX2(total, UINT64_C(4096)), 4096);
   img->alignment = align_req;
   img->ubwc_enabled = img->layout[0].ubwc;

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
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = img->total_size,
      .alignment = img->alignment,
      .memoryTypeBits = dev->pdev->has_cached_coherent ? 0x3u : 0x1u,
   };
   vk_foreach_struct(stype, ext, pMemoryRequirements->pNext) {
      if (stype == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         auto *ded = static_cast<VkMemoryDedicatedRequirements *>(ext);
         ded->prefersDedicatedAllocation = VK_FALSE;
         ded->requiresDedicatedAllocation = VK_FALSE;
      }
   }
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
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = img->total_size,
      .alignment = img->alignment,
      .memoryTypeBits = dev->pdev->has_cached_coherent ? 0x3u : 0x1u,
   };
   vk_foreach_struct(stype, ext, pMemoryRequirements->pNext) {
      if (stype == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         auto *ded = static_cast<VkMemoryDedicatedRequirements *>(ext);
         ded->prefersDedicatedAllocation = VK_FALSE;
         ded->requiresDedicatedAllocation = VK_FALSE;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_GetImageSubresourceLayout2(VkDevice _device,
                                VkImage _image,
                                const VkImageSubresource2 *pSubresource,
                                VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(advk_image, img, _image);
   const struct fdl_layout *l = &img->layout[0];
   uint32_t lvl = pSubresource->imageSubresource.mipLevel;
   uint32_t layer = pSubresource->imageSubresource.arrayLayer;

   vk_foreach_struct(stype, ext, pLayout->pNext) {
      if (stype == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT) {
         auto *cp = static_cast<VkImageCompressionPropertiesEXT *>(ext);
         cp->imageCompressionFlags = img->ubwc_enabled
            ? VK_IMAGE_COMPRESSION_DEFAULT_EXT
            : VK_IMAGE_COMPRESSION_DISABLED_EXT;
         cp->imageCompressionFixedRateFlags = VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
      }
   }

   if (img->ubwc_enabled &&
       (img->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT ||
        (pSubresource->imageSubresource.aspectMask & VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT))) {
      pLayout->subresourceLayout = (VkSubresourceLayout){
         .offset = fdl_ubwc_offset(l, lvl, layer),
         .size = l->size,
         .rowPitch = fdl_pitch(l, lvl),
         .arrayPitch = l->layer_size,
         .depthPitch = fdl_layer_stride(l, lvl),
      };
      return;
   }

   pLayout->subresourceLayout = (VkSubresourceLayout){
      .offset = fdl_surface_offset(l, lvl, layer),
      .size = fdl_layer_stride(l, lvl),
      .rowPitch = fdl_pitch(l, lvl),
      .arrayPitch = l->layer_size,
      .depthPitch = fdl_layer_stride(l, lvl),
   };
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_BindImageMemory2(VkDevice _device,
                      uint32_t bindInfoCount,
                      const VkBindImageMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(advk_image, img, pBindInfos[i].image);
      VK_FROM_HANDLE(advk_device_memory, mem, pBindInfos[i].memory);
      img->bo = mem->bo;
      img->iova = mem->bo->iova + pBindInfos[i].memoryOffset;
      img->ubwc_needs_init = img->ubwc_enabled;
   }
   return VK_SUCCESS;
}

template <chip CHIP>
static void
advk_init_image_view_hw(struct advk_image_view *iview,
                        const struct fdl_layout *plane_layout,
                        const struct fdl_view_args *args,
                        bool has_z24s8)
{
   const struct fdl_layout *layouts[3] = {
      plane_layout, NULL, NULL
   };
   fdl6_view_init<CHIP>(&iview->view, layouts, args, has_z24s8);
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
   const struct fdl_layout *plane_layout = &img->layout[0];
   uint64_t plane_iova = img->iova;
   enum pipe_format view_pfmt = vk_format_to_pipe_format(iview->vk.format);
   if (img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      if (iview->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT) {
         plane_layout = &img->layout[1];
         plane_iova = img->iova + img->plane_offset[1];
         view_pfmt = PIPE_FORMAT_S8_UINT;
      } else {
         view_pfmt = PIPE_FORMAT_Z32_FLOAT;
      }
   } else if (iview->vk.format == VK_FORMAT_D24_UNORM_S8_UINT &&
              iview->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT) {
      view_pfmt = PIPE_FORMAT_X24S8_UINT;
   }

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
         advk_swiz(pCreateInfo->components.r, PIPE_SWIZZLE_X),
         advk_swiz(pCreateInfo->components.g, PIPE_SWIZZLE_Y),
         advk_swiz(pCreateInfo->components.b, PIPE_SWIZZLE_Z),
         advk_swiz(pCreateInfo->components.a, PIPE_SWIZZLE_W),
      },
      .format = view_pfmt,
      .type = advk_view_type(iview->vk.view_type),
   };

   ADVK_CALLX(dev, advk_init_image_view_hw)(
      iview, plane_layout, &args, dev->pdev->info->props.has_z24uint_s8uint);

   *pView = advk_image_view_to_handle(iview);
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
         COND(min_lod == 0.0f && max_lod == 0.0f, A8XX_TEX_SAMP_0_MIPMAPING_DIS) |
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
