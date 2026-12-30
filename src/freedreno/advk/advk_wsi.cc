/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK WSI integration (Wayland / X11 / DRM).
 */

#include "advk_private.h"

#include "wsi_common_drm.h"

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
advk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(advk_physical_device, pdev, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(&pdev->instance->vk, pName);
}

VkResult
advk_init_wsi(struct advk_physical_device *pdev)
{
   const struct wsi_device_options options = { .sw_device = false };
   VkResult res = wsi_device_init(&pdev->wsi_device,
                                  advk_physical_device_to_handle(pdev),
                                  advk_wsi_proc_addr,
                                  &pdev->instance->vk.alloc,
                                  -1,
                                  NULL,
                                  &options);
   if (res != VK_SUCCESS)
      return res;

   pdev->wsi_device.supports_modifiers = true;
   pdev->wsi_device.has_present_wait = true;
   pdev->vk.wsi_device = &pdev->wsi_device;
   return VK_SUCCESS;
}

void
advk_finish_wsi(struct advk_physical_device *pdev)
{
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi_device, &pdev->instance->vk.alloc);
}
