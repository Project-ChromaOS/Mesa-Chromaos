/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK Physical Device (Adreno A7xx / A8xx ONLY) — features, properties,
 * formats, memory heaps, and standalone IR-Next compiler initialization.
 */

#include "advk_private.h"

#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <xf86drm.h>

#include "git_sha1.h"
#include "util/os_misc.h"
#include "vk_format.h"

static void
advk_get_device_extensions(const struct advk_physical_device *pdev,
                           struct vk_device_extension_table *ext)
{
   memset(ext, 0, sizeof(*ext));
#ifdef ADVK_USE_WSI_PLATFORM
   ext->KHR_swapchain = true;
   ext->KHR_swapchain_mutable_format = true;
#endif
   ext->KHR_16bit_storage = pdev->info->props.storage_16bit;
   ext->KHR_8bit_storage = pdev->info->props.storage_8bit;
   ext->KHR_bind_memory2 = true;
   ext->KHR_buffer_device_address = true;
   ext->KHR_copy_commands2 = true;
   ext->KHR_create_renderpass2 = true;
   ext->KHR_dedicated_allocation = true;
   ext->KHR_descriptor_update_template = true;
   ext->KHR_device_group = true;
   ext->KHR_draw_indirect_count = true;
   ext->KHR_driver_properties = true;
   ext->KHR_dynamic_rendering = true;
   ext->KHR_external_fence = true;
   ext->KHR_external_fence_fd = true;
   ext->KHR_external_memory = true;
   ext->KHR_external_memory_fd = true;
   ext->KHR_external_semaphore = true;
   ext->KHR_external_semaphore_fd = true;
   ext->KHR_get_memory_requirements2 = true;
   ext->KHR_index_type_uint8 = true;
   ext->KHR_line_rasterization = true;
   ext->KHR_maintenance1 = true;
   ext->KHR_maintenance2 = true;
   ext->KHR_maintenance3 = true;
   ext->KHR_maintenance4 = true;
   ext->KHR_maintenance5 = true;
   ext->KHR_map_memory2 = true;
   ext->KHR_relaxed_block_layout = true;
   ext->KHR_robustness2 = true;
   ext->KHR_sampler_mirror_clamp_to_edge = true;
   ext->KHR_shader_draw_parameters = true;
   ext->KHR_shader_float16_int8 = true;
   ext->KHR_shader_non_semantic_info = true;
   ext->KHR_shader_subgroup_extended_types = true;
   ext->KHR_shader_terminate_invocation = true;
   ext->KHR_spirv_1_4 = true;
   ext->KHR_storage_buffer_storage_class = true;
   ext->KHR_synchronization2 = true;
   ext->KHR_timeline_semaphore = true;
   ext->KHR_uniform_buffer_standard_layout = true;
   ext->KHR_variable_pointers = true;
   ext->KHR_vertex_attribute_divisor = true;
   ext->KHR_vulkan_memory_model = true;
   ext->KHR_zero_initialize_workgroup_memory = true;
   ext->EXT_color_write_enable = true;
   ext->EXT_custom_border_color = true;
   ext->EXT_depth_clip_enable = true;
   ext->EXT_extended_dynamic_state = true;
   ext->EXT_extended_dynamic_state2 = true;
   ext->EXT_external_memory_dma_buf = true;
   ext->EXT_image_drm_format_modifier = true;
   ext->EXT_index_type_uint8 = true;
   ext->EXT_line_rasterization = true;
   ext->EXT_non_seamless_cube_map = true;
   ext->EXT_primitive_topology_list_restart = true;
   ext->EXT_provoking_vertex = true;
   ext->EXT_robustness2 = true;
   ext->EXT_scalar_block_layout = true;
   ext->EXT_shader_demote_to_helper_invocation = true;
   ext->EXT_subgroup_size_control = true;
   ext->EXT_vertex_attribute_divisor = true;
}

static void
advk_get_features(const struct advk_physical_device *pdev,
                  struct vk_features *f)
{
   memset(f, 0, sizeof(*f));
   f->robustBufferAccess = true;
   f->fullDrawIndexUint32 = true;
   f->imageCubeArray = true;
   f->independentBlend = true;
   f->logicOp = true;
   f->multiDrawIndirect = true;
   f->drawIndirectFirstInstance = true;
   f->depthClamp = true;
   f->depthBiasClamp = true;
   f->fillModeNonSolid = true;
   f->depthBounds = true;
   f->samplerAnisotropy = true;
   f->textureCompressionETC2 = true;
   f->textureCompressionASTC_LDR = true;
   f->textureCompressionBC = true;
   f->fragmentStoresAndAtomics = true;
   f->vertexPipelineStoresAndAtomics = true;
   f->shaderStorageImageExtendedFormats = true;
   f->shaderStorageImageReadWithoutFormat = true;
   f->shaderStorageImageWriteWithoutFormat = true;
   f->shaderUniformBufferArrayDynamicIndexing = true;
   f->shaderSampledImageArrayDynamicIndexing = true;
   f->shaderStorageBufferArrayDynamicIndexing = true;
   f->shaderStorageImageArrayDynamicIndexing = true;
   f->shaderClipDistance = true;
   f->shaderCullDistance = true;
   f->shaderInt16 = true;
   f->shaderFloat64 = false;
   f->shaderInt64 = true;

   /* Vulkan 1.1 */
   f->storageBuffer16BitAccess = pdev->info->props.storage_16bit;
   f->uniformAndStorageBuffer16BitAccess = pdev->info->props.storage_16bit;
   f->shaderDrawParameters = true;
   f->variablePointersStorageBuffer = true;
   f->variablePointers = true;

   /* Vulkan 1.2 */
   f->storageBuffer8BitAccess = pdev->info->props.storage_8bit;
   f->uniformAndStorageBuffer8BitAccess = pdev->info->props.storage_8bit;
   f->shaderFloat16 = true;
   f->shaderInt8 = pdev->info->props.storage_8bit;
   f->scalarBlockLayout = true;
   f->uniformBufferStandardLayout = true;
   f->shaderSubgroupExtendedTypes = true;
   f->drawIndirectCount = true;
   f->timelineSemaphore = true;
   f->bufferDeviceAddress = true;
   f->vulkanMemoryModel = true;
   f->vulkanMemoryModelDeviceScope = true;
   f->hostQueryReset = true;

   /* Vulkan 1.3 */
   f->synchronization2 = true;
   f->dynamicRendering = true;
   f->maintenance4 = true;
   f->shaderDemoteToHelperInvocation = true;
   f->shaderTerminateInvocation = true;
   f->shaderZeroInitializeWorkgroupMemory = true;
   f->subgroupSizeControl = true;
   f->computeFullSubgroups = true;
   f->privateData = true;

   /* Vulkan 1.4 & Zink-critical EXT/KHR features */
   f->maintenance5 = true;
   f->indexTypeUint8 = true;
   f->rectangularLines = true;
   f->bresenhamLines = true;
   f->vertexAttributeInstanceRateDivisor = true;
   f->vertexAttributeInstanceRateZeroDivisor = true;
   f->extendedDynamicState = true;
   f->extendedDynamicState2 = true;
   f->provokingVertexLast = true;
   f->colorWriteEnable = true;
   f->depthClipEnable = true;
   f->customBorderColors = true;
   f->customBorderColorWithoutFormat = true;
   f->primitiveTopologyListRestart = true;
   f->nonSeamlessCubeMap = true;
   f->robustBufferAccess2 = true;
   f->robustImageAccess2 = true;
   f->nullDescriptor = true;
   f->hostImageCopy = false;
}

static void
advk_get_properties(const struct advk_physical_device *pdev,
                    struct vk_properties *p)
{
   memset(p, 0, sizeof(*p));

   p->apiVersion = VK_MAKE_VERSION(1, 4, VK_HEADER_VERSION);
   p->driverVersion = vk_get_driver_version();
   p->vendorID = 0x5143; /* Qualcomm */
   p->deviceID = (uint32_t)pdev->dev_id.chip_id;
   p->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
   snprintf(p->deviceName, sizeof(p->deviceName), "%s", pdev->name);
   memcpy(p->pipelineCacheUUID, pdev->cache_uuid, VK_UUID_SIZE);

   p->maxImageDimension1D = 16384;
   p->maxImageDimension2D = 16384;
   p->maxImageDimension3D = 2048;
   p->maxImageDimensionCube = 16384;
   p->maxImageArrayLayers = 2048;
   p->maxTexelBufferElements = 1u << 27;
   p->maxUniformBufferRange = 1u << 27;
   p->maxStorageBufferRange = 1u << 27;
   p->maxPushConstantsSize = ADVK_MAX_PUSH_CONSTANTS;
   p->maxMemoryAllocationCount = UINT32_MAX;
   p->maxSamplerAllocationCount = 65536;
   p->bufferImageGranularity = 64;
   p->maxBoundDescriptorSets = ADVK_MAX_SETS;
   p->maxPerStageDescriptorSamplers = 65536;
   p->maxPerStageDescriptorUniformBuffers = 65536;
   p->maxPerStageDescriptorStorageBuffers = 65536;
   p->maxPerStageDescriptorSampledImages = 65536;
   p->maxPerStageDescriptorStorageImages = 65536;
   p->maxPerStageDescriptorInputAttachments = 8;
   p->maxPerStageResources = 65536;
   p->maxDescriptorSetSamplers = 65536;
   p->maxDescriptorSetUniformBuffers = 65536;
   p->maxDescriptorSetUniformBuffersDynamic = 16;
   p->maxDescriptorSetStorageBuffers = 65536;
   p->maxDescriptorSetStorageBuffersDynamic = 16;
   p->maxDescriptorSetSampledImages = 65536;
   p->maxDescriptorSetStorageImages = 65536;
   p->maxDescriptorSetInputAttachments = 8;

   p->maxVertexInputAttributes = 32;
   p->maxVertexInputBindings = 32;
   p->maxVertexInputAttributeOffset = 4095;
   p->maxVertexInputBindingStride = 2048;
   p->maxVertexOutputComponents = 128;
   p->maxFragmentInputComponents = 128;
   p->maxFragmentOutputAttachments = ADVK_MAX_RTS;
   p->maxFragmentCombinedOutputResources = 64;

   uint32_t max_wg_inv = pdev->compiler.nir_options.max_workgroup_invocations;
   p->maxComputeSharedMemorySize = pdev->info->cs_shared_mem_size;
   p->maxComputeWorkGroupCount[0] = 65535;
   p->maxComputeWorkGroupCount[1] = 65535;
   p->maxComputeWorkGroupCount[2] = 65535;
   p->maxComputeWorkGroupInvocations = max_wg_inv;
   p->maxComputeWorkGroupSize[0] = max_wg_inv;
   p->maxComputeWorkGroupSize[1] = max_wg_inv;
   p->maxComputeWorkGroupSize[2] = 64;

   p->subPixelPrecisionBits = 8;
   p->subTexelPrecisionBits = 8;
   p->mipmapPrecisionBits = 8;
   p->maxDrawIndexedIndexValue = UINT32_MAX;
   p->maxDrawIndirectCount = UINT32_MAX;
   p->maxSamplerLodBias = 16.0f;
   p->maxSamplerAnisotropy = 16.0f;
   p->maxViewports = 16;
   p->maxViewportDimensions[0] = 16384;
   p->maxViewportDimensions[1] = 16384;
   p->viewportBoundsRange[0] = -32768.0f;
   p->viewportBoundsRange[1] = 32767.0f;
   p->viewportSubPixelBits = 8;
   p->minMemoryMapAlignment = 4096;
   p->minTexelBufferOffsetAlignment = 64;
   p->minUniformBufferOffsetAlignment = 64;
   p->minStorageBufferOffsetAlignment = 64;
   p->minTexelOffset = -16;
   p->maxTexelOffset = 15;
   p->minTexelGatherOffset = -32;
   p->maxTexelGatherOffset = 31;
   p->maxFramebufferWidth = 16384;
   p->maxFramebufferHeight = 16384;
   p->maxFramebufferLayers = 2048;
   p->framebufferColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   p->framebufferDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   p->framebufferStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   p->framebufferNoAttachmentsSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   p->maxColorAttachments = ADVK_MAX_RTS;
   p->sampledImageColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   p->sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   p->sampledImageDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   p->sampledImageStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   p->storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   p->timestampComputeAndGraphics = true;
   p->timestampPeriod = 1000000000.0f / 19200000.0f;
   p->maxClipDistances = 8;
   p->maxCullDistances = 8;
   p->maxCombinedClipAndCullDistances = 8;
   p->discreteQueuePriorities = 2;
   p->pointSizeRange[0] = 1.0f;
   p->pointSizeRange[1] = 4092.0f;
   p->lineWidthRange[0] = 1.0f;
   p->lineWidthRange[1] = 1.0f;
   p->pointSizeGranularity = 0.0625f;
   p->lineWidthGranularity = 0.0f;
   p->standardSampleLocations = true;
   p->optimalBufferCopyOffsetAlignment = 64;
   p->optimalBufferCopyRowPitchAlignment = 64;
   p->nonCoherentAtomSize = 64;

   /* Vulkan 1.1 / Subgroups */
   memcpy(p->deviceUUID, pdev->device_uuid, VK_UUID_SIZE);
   memcpy(p->driverUUID, pdev->driver_uuid, VK_UUID_SIZE);
   p->deviceNodeMask = 1;
   p->deviceLUIDValid = false;
   p->subgroupSize = pdev->info->threadsize_base;
   p->subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   p->subgroupSupportedOperations =
      VK_SUBGROUP_FEATURE_BASIC_BIT |
      VK_SUBGROUP_FEATURE_VOTE_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_BALLOT_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
      VK_SUBGROUP_FEATURE_QUAD_BIT;
   p->subgroupQuadOperationsInAllStages = true;
   p->maxMemoryAllocationSize = pdev->heap_size;
   p->maxPerSetDescriptors = 1024;

   /* Vulkan 1.2 / Driver identity */
   p->driverID = VK_DRIVER_ID_MESA_TURNIP;
   snprintf(p->driverName, sizeof(p->driverName), "ADVK");
   snprintf(p->driverInfo, sizeof(p->driverInfo),
            "ADVK (IR-Next Adreno Gen%u) Mesa " PACKAGE_VERSION MESA_GIT_SHA1,
            pdev->info->chip);
   p->conformanceVersion = (VkConformanceVersion){ 1, 4, 0, 0 };
   p->maxTimelineSemaphoreValueDifference = UINT64_MAX;

   /* Vulkan 1.3 / Subgroup Size Control & EXT properties */
   p->minSubgroupSize = pdev->info->threadsize_base;
   p->maxSubgroupSize = pdev->info->threadsize_base *
                        (pdev->info->props.supports_double_threadsize ? 2 : 1);
   p->maxComputeWorkgroupSubgroups = pdev->info->max_wg_waves;
   p->requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
   p->maxBufferSize = pdev->heap_size;
   p->robustStorageBufferAccessSizeAlignment = 4;
   p->robustUniformBufferAccessSizeAlignment = 64;
   p->maxVertexAttribDivisor = UINT32_MAX;
   p->supportsNonZeroFirstInstance = true;
   p->lineSubPixelPrecisionBits = 8;
   p->maxCustomBorderColorSamplers = ADVK_CUSTOM_BCOLOR_COUNT;

   /* DRM properties */
   p->drmHasRender = true;
   p->drmRenderMajor = major(pdev->render_dev);
   p->drmRenderMinor = minor(pdev->render_dev);
   p->drmHasPrimary = pdev->has_primary;
   if (pdev->has_primary) {
      p->drmPrimaryMajor = major(pdev->primary_dev);
      p->drmPrimaryMinor = minor(pdev->primary_dev);
   }
}

VkResult
advk_create_drm_physical_device(struct vk_instance *vk_instance,
                                struct _drmDevice *drm_device,
                                struct vk_physical_device **out)
{
   struct advk_instance *instance =
      container_of(vk_instance, struct advk_instance, vk);

   if (!(drm_device->available_nodes & (1 << DRM_NODE_RENDER)))
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   const char *render_path = drm_device->nodes[DRM_NODE_RENDER];
   int fd = open(render_path, O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   struct stat st_render = {};
   if (fstat(fd, &st_render) != 0) {
      close(fd);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   dev_t primary_dev = 0;
   bool has_primary = false;
   if (drm_device->available_nodes & (1 << DRM_NODE_PRIMARY)) {
      struct stat st_primary = {};
      if (stat(drm_device->nodes[DRM_NODE_PRIMARY], &st_primary) == 0) {
         primary_dev = st_primary.st_rdev;
         has_primary = true;
      }
   }

   struct advk_physical_device *pdev = NULL;
   VkResult res = advk_msm_probe_device(instance, fd, render_path,
                                        st_render.st_rdev, primary_dev,
                                        has_primary, &pdev);
   close(fd);
   if (res != VK_SUCCESS)
      return res;

   /* Name & heap size */
   const char *gpu_name = fd_dev_name(&pdev->dev_id);
   snprintf(pdev->name, sizeof(pdev->name), "ADVK %s",
            gpu_name ? gpu_name : "Adreno Gen7+");

   uint64_t sys_ram = 0;
   if (os_get_total_physical_memory(&sys_ram))
      pdev->heap_size = (sys_ram * 3) / 4;
   else
      pdev->heap_size = UINT64_C(4) << 30;

   /* Deterministic UUIDs */
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "ADVK-DEV", 8);
   _mesa_blake3_update(&ctx, &pdev->dev_id, sizeof(pdev->dev_id));
   _mesa_blake3_final(&ctx, pdev->device_uuid);

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "ADVK-DRV", 8);
   _mesa_blake3_update(&ctx, instance->driver_build_sha, sizeof(instance->driver_build_sha));
   _mesa_blake3_final(&ctx, pdev->driver_uuid);
   memcpy(pdev->cache_uuid, pdev->driver_uuid, VK_UUID_SIZE);

   /* Standalone IR-Next compiler init (ZERO libfreedreno_ir3!). */
   irn_compiler_init(&pdev->compiler, &pdev->dev_id, pdev->info,
                     pdev->info->props.storage_16bit,
                     pdev->info->props.storage_8bit);

   struct vk_device_extension_table exts;
   struct vk_features feats;
   struct vk_properties props;
   advk_get_device_extensions(pdev, &exts);
   advk_get_features(pdev, &feats);
   advk_get_properties(pdev, &props);

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &advk_physical_device_entrypoints, true);
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_physical_device_entrypoints, false);

   res = vk_physical_device_init(&pdev->vk, &instance->vk,
                                 &exts, &feats, &props, &dispatch_table);
   if (res != VK_SUCCESS) {
      vk_free(&instance->vk.alloc, pdev->render_path);
      vk_free(&instance->vk.alloc, pdev);
      return res;
   }

   pdev->vk.supported_sync_types = pdev->sync_types;

#ifdef ADVK_USE_WSI_PLATFORM
   res = advk_init_wsi(pdev);
   if (res != VK_SUCCESS) {
      vk_physical_device_finish(&pdev->vk);
      vk_free(&instance->vk.alloc, pdev->render_path);
      vk_free(&instance->vk.alloc, pdev);
      return res;
   }
#endif

   if (instance->debug_flags & ADVK_DEBUG_STARTUP) {
      mesa_logi("[ADVK] probed %s (chip=Gen%u, chip_id=0x%" PRIx64
                ", gmem=%u KiB, vm_bind=%d, cached_coherent=%d)",
                pdev->name, pdev->info->chip, pdev->dev_id.chip_id,
                (unsigned)(pdev->gmem_size / 1024),
                pdev->has_vm_bind, pdev->has_cached_coherent);
   }

   *out = &pdev->vk;
   return VK_SUCCESS;
}

void
advk_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct advk_physical_device *pdev =
      container_of(vk_pdev, struct advk_physical_device, vk);
#ifdef ADVK_USE_WSI_PLATFORM
   advk_finish_wsi(pdev);
#endif
   vk_physical_device_finish(&pdev->vk);
   vk_free(&pdev->instance->vk.alloc, pdev->render_path);
   vk_free(&pdev->instance->vk.alloc, pdev);
}

VKAPI_ATTR void VKAPI_CALL
advk_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice,
   uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out,
                          pQueueFamilyProperties, pQueueFamilyPropertyCount);
   vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
      p->queueFamilyProperties = (VkQueueFamilyProperties){
         .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
         .queueCount = 1,
         .timestampValidBits = 48,
         .minImageTransferGranularity = { 1, 1, 1 },
      };
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(advk_physical_device, pdev, physicalDevice);
   VkPhysicalDeviceMemoryProperties *mp = &pMemoryProperties->memoryProperties;

   mp->memoryHeapCount = 1;
   mp->memoryHeaps[0] = (VkMemoryHeap){
      .size = pdev->heap_size,
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
   };

   mp->memoryTypeCount = 1;
   mp->memoryTypes[0] = (VkMemoryType){
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      .heapIndex = 0,
   };
   if (pdev->has_cached_coherent) {
      mp->memoryTypes[1] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
         .heapIndex = 0,
      };
      mp->memoryTypeCount = 2;
   }
}

static VkFormatFeatureFlags2
advk_format_features(const struct advk_physical_device *pdev,
                     VkFormat format,
                     enum a6xx_tile_mode tile_mode)
{
   enum pipe_format pfmt = vk_format_to_pipe_format(format);
   if (pfmt == PIPE_FORMAT_NONE)
      return 0;

   VkFormatFeatureFlags2 feat = 0;
   if (util_format_is_depth_or_stencil(pfmt)) {
      if (pfmt == PIPE_FORMAT_S8_UINT ||
          fd6_pipe2depth(pfmt) != (enum a6xx_depth_format)~0) {
         feat |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                 VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT |
                 VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
                 VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
                 VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                 VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
         if (util_format_has_depth(util_format_description(pfmt)))
            feat |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
      }
      return feat;
   }

   if (fd6_texture_format_supported(pdev->info, pfmt, tile_mode, false)) {
      feat |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
              VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
              VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
              VK_FORMAT_FEATURE_2_BLIT_SRC_BIT;
      if (!util_format_is_compressed(pfmt) && !util_format_is_srgb(pfmt)) {
         feat |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                 VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                 VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
         if (format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT)
            feat |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;
      }
      if (!util_format_is_pure_integer(pfmt))
         feat |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
   }
   if (fd6_color_format_supported(pdev->info, pfmt, tile_mode)) {
      feat |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
              VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
      if (!util_format_is_pure_integer(pfmt))
         feat |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT;
   }
   return feat;
}

VKAPI_ATTR void VKAPI_CALL
advk_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice,
                                          VkFormat format,
                                          VkFormatProperties2 *pFormatProperties)
{
   VK_FROM_HANDLE(advk_physical_device, pdev, physicalDevice);
   enum pipe_format pfmt = vk_format_to_pipe_format(format);

   VkFormatFeatureFlags2 linear = advk_format_features(pdev, format, TILE6_LINEAR);
   VkFormatFeatureFlags2 optimal = advk_format_features(pdev, format, TILE6_3);
   VkFormatFeatureFlags2 buffer = 0;
   if (pfmt != PIPE_FORMAT_NONE) {
      if (fd6_vertex_format(pfmt) != FMT6_NONE)
         buffer |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;
      if (!util_format_is_depth_or_stencil(pfmt) &&
          !util_format_is_compressed(pfmt) &&
          fd6_texture_format_supported(pdev->info, pfmt, TILE6_LINEAR, false)) {
         buffer |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;
         if (!util_format_is_srgb(pfmt)) {
            buffer |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
                      VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                      VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
            if (format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT)
               buffer |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
         }
      }
   }

   pFormatProperties->formatProperties = (VkFormatProperties){
      .linearTilingFeatures = (VkFormatFeatureFlags)linear,
      .optimalTilingFeatures = (VkFormatFeatureFlags)optimal,
      .bufferFeatures = (VkFormatFeatureFlags)buffer,
   };

   vk_foreach_struct(stype, ext, pFormatProperties->pNext) {
      if (stype == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
         auto *fp3 = static_cast<VkFormatProperties3 *>(ext);
         fp3->linearTilingFeatures = linear;
         fp3->optimalTilingFeatures = optimal;
         fp3->bufferFeatures = buffer;
      } else if (stype == VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT) {
         auto *list = static_cast<VkDrmFormatModifierPropertiesListEXT *>(ext);
         VK_OUTARRAY_MAKE_TYPED(VkDrmFormatModifierPropertiesEXT, out,
                                list->pDrmFormatModifierProperties,
                                &list->drmFormatModifierCount);
         if (advk_format_supports_ubwc(pdev, format) &&
             !(pdev->instance->debug_flags & ADVK_DEBUG_NOUBWC)) {
            VkFormatFeatureFlags2 ubwc_feat =
               optimal & ~(VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                           VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT);
            if (ubwc_feat) {
               vk_outarray_append_typed(VkDrmFormatModifierPropertiesEXT, &out, p) {
                  p->drmFormatModifier = DRM_FORMAT_MOD_QCOM_COMPRESSED;
                  p->drmFormatModifierPlaneCount = 1;
                  p->drmFormatModifierTilingFeatures = (VkFormatFeatureFlags)ubwc_feat;
               }
            }
         }
         if (linear) {
            vk_outarray_append_typed(VkDrmFormatModifierPropertiesEXT, &out, p) {
               p->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
               p->drmFormatModifierPlaneCount = 1;
               p->drmFormatModifierTilingFeatures = (VkFormatFeatureFlags)linear;
            }
         }
      } else if (stype == VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT) {
         auto *list = static_cast<VkDrmFormatModifierPropertiesList2EXT *>(ext);
         VK_OUTARRAY_MAKE_TYPED(VkDrmFormatModifierProperties2EXT, out,
                                list->pDrmFormatModifierProperties,
                                &list->drmFormatModifierCount);
         if (advk_format_supports_ubwc(pdev, format) &&
             !(pdev->instance->debug_flags & ADVK_DEBUG_NOUBWC)) {
            VkFormatFeatureFlags2 ubwc_feat =
               optimal & ~(VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                           VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT);
            if (ubwc_feat) {
               vk_outarray_append_typed(VkDrmFormatModifierProperties2EXT, &out, p) {
                  p->drmFormatModifier = DRM_FORMAT_MOD_QCOM_COMPRESSED;
                  p->drmFormatModifierPlaneCount = 1;
                  p->drmFormatModifierTilingFeatures = ubwc_feat;
               }
            }
         }
         if (linear) {
            vk_outarray_append_typed(VkDrmFormatModifierProperties2EXT, &out, p) {
               p->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
               p->drmFormatModifierPlaneCount = 1;
               p->drmFormatModifierTilingFeatures = linear;
            }
         }
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   VK_FROM_HANDLE(advk_physical_device, pdev, physicalDevice);
   enum a6xx_tile_mode tm =
      (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR) ? TILE6_LINEAR : TILE6_3;
   bool is_ubwc_mod = false;

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkPhysicalDeviceImageDrmFormatModifierInfoEXT *mod_info =
         vk_find_struct_const(pImageFormatInfo->pNext,
                              PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT);
      if (!mod_info)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if (mod_info->drmFormatModifier == DRM_FORMAT_MOD_LINEAR) {
         tm = TILE6_LINEAR;
      } else if (mod_info->drmFormatModifier == DRM_FORMAT_MOD_QCOM_COMPRESSED) {
         if ((pdev->instance->debug_flags & ADVK_DEBUG_NOUBWC) ||
             !advk_format_supports_ubwc(pdev, pImageFormatInfo->format) ||
             pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
         tm = TILE6_3;
         is_ubwc_mod = true;
      } else {
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
   }

   VkFormatFeatureFlags2 feat = advk_format_features(pdev, pImageFormatInfo->format, tm);
   if (is_ubwc_mod) {
      feat &= ~(VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT);
   }
   if (feat == 0)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   VkImageUsageFlags usage = pImageFormatInfo->usage;
   if ((usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
       !(feat & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
       !(feat & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
       !(feat & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
       !(feat & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
       !(feat & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
       !(feat & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   uint32_t max_dim = (pImageFormatInfo->type == VK_IMAGE_TYPE_3D) ? 2048u : 16384u;
   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = {
         max_dim,
         pImageFormatInfo->type == VK_IMAGE_TYPE_1D ? 1u : max_dim,
         pImageFormatInfo->type == VK_IMAGE_TYPE_3D ? 2048u : 1u,
      },
      .maxMipLevels = 15,
      .maxArrayLayers = pImageFormatInfo->type == VK_IMAGE_TYPE_3D ? 1u : 2048u,
      .sampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxResourceSize = UINT32_MAX,
   };
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
advk_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount,
   VkSparseImageFormatProperties2 *pProperties)
{
   *pPropertyCount = 0;
}

VKAPI_ATTR void VKAPI_CALL
advk_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalBufferInfo *pExternalBufferInfo,
   VkExternalBufferProperties *pExternalBufferProperties)
{
   VkExternalMemoryFeatureFlags features = 0;
   VkExternalMemoryHandleTypeFlags compat = 0;
   if (pExternalBufferInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
       pExternalBufferInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) {
      features = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                 VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
      compat = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
               VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
   }
   pExternalBufferProperties->externalMemoryProperties = (VkExternalMemoryProperties){
      .externalMemoryFeatures = features,
      .exportFromImportedHandleTypes = compat,
      .compatibleHandleTypes = compat,
   };
}
