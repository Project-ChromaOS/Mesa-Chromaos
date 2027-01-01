/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Vulkan 1.4 Instance & ICD Entry Points.
 */

#include "advk_private.h"

#include "util/build_id.h"

static struct vk_instance_extension_table
advk_get_instance_extensions(void)
{
   struct vk_instance_extension_table t = {};
#ifdef ADVK_USE_WSI_PLATFORM
   t.KHR_get_surface_capabilities2 = true;
   t.KHR_surface = true;
   t.KHR_surface_maintenance1 = true;
   t.KHR_surface_protected_capabilities = true;
   t.EXT_surface_maintenance1 = true;
   t.EXT_swapchain_colorspace = true;
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   t.KHR_wayland_surface = true;
#endif
#ifdef VK_USE_PLATFORM_XCB_KHR
   t.KHR_xcb_surface = true;
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   t.KHR_xlib_surface = true;
#endif
#if defined(VK_USE_PLATFORM_DISPLAY_KHR) && !defined(ADVK_USE_KGSL)
   t.KHR_display = true;
   t.KHR_get_display_properties2 = true;
   t.EXT_direct_mode_display = true;
   t.EXT_display_surface_counter = true;
   t.EXT_acquire_drm_display = true;
#ifdef VK_USE_PLATFORM_XLIB_XRANDR_EXT
   t.EXT_acquire_xlib_display = true;
#endif
#endif
   t.KHR_device_group_creation = true;
   t.KHR_external_fence_capabilities = true;
   t.KHR_external_memory_capabilities = true;
   t.KHR_external_semaphore_capabilities = true;
   t.KHR_get_physical_device_properties2 = true;
   t.EXT_debug_report = true;
   t.EXT_debug_utils = true;
   t.EXT_headless_surface = true;
   return t;
}

static const struct vk_instance_extension_table advk_instance_extensions =
   advk_get_instance_extensions();

VKAPI_ATTR VkResult VKAPI_CALL
advk_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   uint32_t override_ver = vk_get_version_override();
   *pApiVersion = override_ver ? override_ver : VK_MAKE_VERSION(1, 4, VK_HEADER_VERSION);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                          uint32_t *pPropertyCount,
                                          VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(
      &advk_instance_extensions, pPropertyCount, pProperties);
}

static uint32_t
advk_parse_debug_flags(void)
{
   static const struct debug_control flags[] = {
      { "startup", ADVK_DEBUG_STARTUP },
      { "shader",  ADVK_DEBUG_SHADER  },
      { "cs",      ADVK_DEBUG_CS      },
      { "sync",    ADVK_DEBUG_SYNC    },
      { "sysmem",  ADVK_DEBUG_SYSMEM  },
      { "noubwc",  ADVK_DEBUG_NOUBWC  },
      { "nolrz",   ADVK_DEBUG_NOLRZ   },
      { "nobin",   ADVK_DEBUG_NOBIN   },
      { "gmem",    ADVK_DEBUG_GMEM    },
      { "concb",   ADVK_DEBUG_CONCB   },
      { "fake_gs", ADVK_DEBUG_FAKE_GS },
      { "nohybridz", ADVK_DEBUG_NOHYBRIDZ },
      { NULL, 0 },
   };
   return (uint32_t)parse_debug_string(os_get_option("ADVK_DEBUG"), flags);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkInstance *pInstance)
{
   if (!pAllocator)
      pAllocator = vk_default_allocator();

   struct advk_instance *instance = static_cast<struct advk_instance *>(
      vk_zalloc(pAllocator, sizeof(*instance), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE));
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(&dispatch_table,
                                               &advk_instance_entrypoints,
                                               true);
   vk_instance_dispatch_table_from_entrypoints(&dispatch_table,
                                               &wsi_instance_entrypoints,
                                               false);

   VkResult result = vk_instance_init(&instance->vk, &advk_instance_extensions,
                                      &dispatch_table, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(pAllocator, instance);
      return result;
   }

   instance->debug_flags = advk_parse_debug_flags();
#ifdef ADVK_USE_KGSL
   instance->vk.physical_devices.enumerate = advk_kgsl_enumerate_devices;
#else
   instance->vk.physical_devices.try_create_for_drm =
      advk_create_drm_physical_device;
#endif
   instance->vk.physical_devices.destroy = advk_physical_device_destroy;

   const struct build_id_note *note =
      build_id_find_nhdr_for_addr((const void *)advk_CreateInstance);
   if (note) {
      unsigned len = MIN2(build_id_length(note), (unsigned)sizeof(instance->driver_build_sha));
      memcpy(instance->driver_build_sha, build_id_data(note), len);
   }

   if (instance->debug_flags & ADVK_DEBUG_STARTUP)
      mesa_logi("[ADVK] Vulkan 1.4 instance created (IR-Next native Adreno A7xx/A8xx driver)");

   *pInstance = advk_instance_to_handle(instance);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_DestroyInstance(VkInstance _instance,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(advk_instance, instance, _instance);
   if (!instance)
      return;

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
advk_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   VK_FROM_HANDLE(advk_instance, instance, _instance);
   return vk_instance_get_proc_addr(&instance->vk,
                                    &advk_instance_entrypoints,
                                    pName);
}

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return advk_GetInstanceProcAddr(instance, pName);
}
