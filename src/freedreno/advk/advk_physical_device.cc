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
#ifndef ADVK_USE_KGSL
#include <xf86drm.h>
#endif

#include "git_sha1.h"
#include "util/os_misc.h"
#include "vk_format.h"
#ifdef VK_USE_PLATFORM_ANDROID_KHR
#include "vk_android.h"
#endif

uint64_t advk_total_mem_usage = 0;

static void
advk_get_device_extensions(const struct advk_physical_device *pdev,
                           struct vk_device_extension_table *ext)
{
   memset(ext, 0, sizeof(*ext));
#ifdef ADVK_USE_WSI_PLATFORM
   ext->KHR_swapchain = true;
   ext->KHR_swapchain_mutable_format = true;
   ext->KHR_incremental_present = true;
   ext->KHR_present_id = true;
   ext->KHR_present_id2 = true;
   ext->KHR_present_wait = true;
   ext->KHR_present_wait2 = true;
   ext->KHR_present_mode_fifo_latest_ready = true;
   ext->EXT_present_mode_fifo_latest_ready = true;
   ext->EXT_present_timing = true;
   ext->KHR_swapchain_maintenance1 = true;
   ext->EXT_swapchain_maintenance1 = true;
   ext->EXT_hdr_metadata = true;
   ext->EXT_image_compression_control_swapchain = true;
#endif
#if defined(VK_USE_PLATFORM_DISPLAY_KHR) && !defined(ADVK_USE_KGSL)
   ext->EXT_display_control = true;
#endif
#ifdef VK_USE_PLATFORM_ANDROID_KHR
   ext->ANDROID_native_buffer = true;
#if ANDROID_API_LEVEL >= 26
   ext->ANDROID_external_memory_android_hardware_buffer = true;
#endif
#endif
   ext->KHR_16bit_storage = pdev->info->props.storage_16bit;
   ext->KHR_8bit_storage = pdev->info->props.storage_8bit;
   ext->KHR_bind_memory2 = true;
   ext->KHR_buffer_device_address = true;
   ext->KHR_calibrated_timestamps = true;
   ext->KHR_compute_shader_derivatives = true;
   ext->KHR_cooperative_matrix = true;
   ext->KHR_copy_commands2 = true;
   ext->KHR_copy_memory_indirect = true;
   ext->KHR_create_renderpass2 = true;
   ext->KHR_dedicated_allocation = true;
   ext->KHR_deferred_host_operations = true;
   ext->KHR_depth_clamp_zero_one = true;
   ext->KHR_depth_stencil_resolve = true;
   ext->KHR_descriptor_update_template = true;
   ext->KHR_device_address_commands = true;
   ext->KHR_device_fault = true;
   ext->KHR_device_group = true;
   ext->KHR_draw_indirect_count = true;
   ext->KHR_driver_properties = true;
   ext->KHR_dynamic_rendering = true;
   ext->KHR_dynamic_rendering_local_read = true;
   ext->KHR_extended_flags = true;
   ext->KHR_external_fence = true;
   ext->KHR_external_fence_fd = true;
   ext->KHR_external_memory = true;
   ext->KHR_external_memory_fd = true;
   ext->KHR_external_semaphore = true;
   ext->KHR_external_semaphore_fd = true;
   ext->KHR_format_feature_flags2 = true;
   ext->KHR_get_memory_requirements2 = true;
   ext->KHR_global_priority = true;
   ext->KHR_image_format_list = true;
   ext->KHR_imageless_framebuffer = true;
   ext->KHR_index_type_uint8 = true;
   ext->KHR_internally_synchronized_queues = true;
   ext->KHR_line_rasterization = true;
   ext->KHR_load_store_op_none = true;
   ext->KHR_maintenance1 = true;
   ext->KHR_maintenance2 = true;
   ext->KHR_maintenance3 = true;
   ext->KHR_maintenance4 = true;
   ext->KHR_maintenance5 = true;
   ext->KHR_maintenance6 = true;
   ext->KHR_maintenance7 = true;
   ext->KHR_maintenance8 = true;
   ext->KHR_maintenance9 = true;
   ext->KHR_maintenance10 = true;
   ext->KHR_maintenance11 = true;
   ext->KHR_maintenance12 = true;
   ext->KHR_map_memory2 = true;
   ext->KHR_multiview = true;
   ext->KHR_pipeline_binary = true;
   ext->KHR_pipeline_executable_properties = true;
   ext->KHR_pipeline_library = true;
   ext->KHR_push_descriptor = true;
   ext->KHR_relaxed_block_layout = true;
   ext->KHR_robustness2 = true;
   ext->KHR_sampler_mirror_clamp_to_edge = true;
   ext->KHR_sampler_ycbcr_conversion = true;
   ext->KHR_separate_depth_stencil_layouts = true;
   ext->KHR_shader_abort = true;
   ext->KHR_shader_atomic_int64 = true;
   ext->KHR_shader_bfloat16 = true;
   ext->KHR_shader_clock = true;
   ext->KHR_shader_draw_parameters = true;
   ext->KHR_shader_expect_assume = true;
   ext->KHR_shader_float16_int8 = true;
   ext->KHR_shader_float_controls = true;
   ext->KHR_shader_float_controls2 = true;
   ext->KHR_shader_fma = true;
   ext->KHR_shader_integer_dot_product = true;
   ext->KHR_shader_maximal_reconvergence = true;
   ext->KHR_shader_non_semantic_info = true;
   ext->KHR_shader_quad_control = true;
   ext->KHR_shader_relaxed_extended_instruction = true;
   ext->KHR_shader_subgroup_extended_types = true;
   ext->KHR_shader_subgroup_rotate = true;
   ext->KHR_shader_subgroup_uniform_control_flow = true;
   ext->KHR_shader_terminate_invocation = true;
   ext->KHR_spirv_1_4 = true;
   ext->KHR_fragment_shading_rate = true;
   ext->KHR_shader_constant_data = true;
   ext->KHR_shader_untyped_pointers = true;
   ext->KHR_storage_buffer_storage_class = true;
   ext->KHR_synchronization2 = true;
   ext->KHR_timeline_semaphore = true;
   ext->KHR_unified_image_layouts = true;
   ext->KHR_uniform_buffer_standard_layout = true;
   ext->KHR_variable_pointers = true;
   ext->KHR_vertex_attribute_divisor = true;
   ext->KHR_vulkan_memory_model = true;
   ext->KHR_workgroup_memory_explicit_layout = true;
   ext->KHR_zero_initialize_workgroup_memory = true;
   ext->EXT_4444_formats = true;
   ext->EXT_attachment_feedback_loop_dynamic_state = true;
   ext->EXT_attachment_feedback_loop_layout = true;
   ext->EXT_border_color_swizzle = true;
   ext->EXT_buffer_device_address = true;
   ext->EXT_calibrated_timestamps = true;
   ext->EXT_color_write_enable = true;
   ext->EXT_conditional_rendering = true;
   ext->EXT_conservative_rasterization = true;
   ext->EXT_custom_border_color = true;
   ext->EXT_custom_resolve = true;
   ext->EXT_cooperative_matrix_maintenance1 = true;
   ext->EXT_debug_marker = true;
   ext->EXT_depth_bias_control = true;
   ext->EXT_depth_clamp_control = true;
   ext->EXT_depth_clamp_zero_one = true;
   ext->EXT_depth_clip_control = true;
   ext->EXT_depth_clip_enable = true;
   ext->EXT_depth_range_unrestricted = true;
   ext->EXT_descriptor_indexing = true;
   ext->EXT_device_address_binding_report = true;
   ext->EXT_device_fault = true;
   ext->EXT_device_memory_report = true;
   ext->EXT_discard_rectangles = true;
   ext->EXT_dynamic_rendering_unused_attachments = true;
   ext->EXT_extended_dynamic_state = true;
   ext->EXT_extended_dynamic_state2 = true;
   ext->EXT_extended_dynamic_state3 = true;
   ext->EXT_external_memory_acquire_unmodified = true;
   ext->EXT_external_memory_dma_buf = true;
#ifndef ADVK_USE_KGSL
   ext->EXT_external_semaphore_drm_syncobj = true;
#endif
   ext->EXT_filter_cubic = true;
   ext->EXT_global_priority = true;
   ext->EXT_global_priority_query = true;
   ext->EXT_graphics_pipeline_library = true;
   ext->EXT_host_image_copy = true;
   ext->EXT_host_query_reset = true;
   ext->EXT_image_2d_view_of_3d = true;
   ext->EXT_image_compression_control = true;
   ext->EXT_image_drm_format_modifier = true;
   ext->EXT_image_robustness = true;
   ext->EXT_image_sliced_view_of_3d = true;
   ext->EXT_image_tiling_control = true;
   ext->EXT_image_view_min_lod = true;
   ext->EXT_index_type_uint8 = true;
   ext->EXT_inline_uniform_block = true;
   ext->EXT_legacy_dithering = true;
   ext->EXT_legacy_vertex_attributes = true;
   ext->EXT_line_rasterization = true;
   ext->EXT_load_store_op_none = true;
   ext->EXT_map_memory_placed = true;
   ext->EXT_memory_budget = true;
   ext->EXT_memory_priority = true;
   ext->EXT_multi_draw = true;
   ext->EXT_mutable_descriptor_type = true;
   ext->EXT_nested_command_buffer = true;
   ext->EXT_non_seamless_cube_map = true;
   ext->EXT_pageable_device_local_memory = true;
#ifndef ADVK_USE_KGSL
   ext->EXT_physical_device_drm = true;
#endif
   ext->EXT_pipeline_creation_cache_control = true;
   ext->EXT_pipeline_creation_feedback = true;
   ext->EXT_pipeline_properties = true;
   ext->EXT_pipeline_protected_access = true;
   ext->EXT_pipeline_robustness = true;
   ext->EXT_post_depth_coverage = true;
   ext->EXT_primitive_restart_index = true;
   ext->EXT_primitive_topology_list_restart = true;
   ext->EXT_primitives_generated_query = true;
   ext->EXT_private_data = true;
   ext->EXT_provoking_vertex = true;
   ext->EXT_queue_family_foreign = true;
   ext->EXT_rasterization_order_attachment_access = true;
   ext->EXT_robustness2 = true;
   ext->EXT_sample_locations = true;
   ext->EXT_sampler_filter_minmax = true;
   ext->EXT_scalar_block_layout = true;
   ext->EXT_separate_stencil_usage = true;
   ext->EXT_shader_atomic_float = true;
   ext->EXT_shader_atomic_float2 = true;
   ext->EXT_shader_demote_to_helper_invocation = true;
   ext->EXT_shader_early_and_late_fragment_tests = true;
   ext->EXT_shader_float8 = true;
   ext->EXT_shader_image_atomic_int64 = true;
   ext->EXT_shader_long_vector = true;
   ext->EXT_shader_module_identifier = true;
   ext->EXT_shader_replicated_composites = true;
   ext->EXT_shader_split_barrier = true;
   ext->EXT_shader_stencil_export = true;
   ext->EXT_shader_subgroup_ballot = true;
   ext->EXT_shader_subgroup_partitioned = true;
   ext->EXT_shader_subgroup_vote = true;
   ext->EXT_shader_uniform_buffer_unsized_array = true;
   ext->EXT_shader_viewport_index_layer = true;
   ext->EXT_subgroup_size_control = true;
   ext->EXT_subpass_merge_feedback = true;
   ext->EXT_texel_buffer_alignment = true;
   ext->EXT_texture_compression_astc_hdr = true;
   ext->EXT_tooling_info = true;
   ext->EXT_vertex_address_binding_unrestricted = true;
   ext->EXT_vertex_attribute_divisor = true;
   ext->EXT_vertex_attribute_robustness = true;
   ext->EXT_vertex_input_dynamic_state = true;
   ext->EXT_zero_initialize_device_memory = true;
   ext->AMD_buffer_marker = true;
   ext->AMD_draw_indirect_count = true;
   ext->AMD_gcn_shader = true;
   ext->AMD_gpu_shader_half_float = true;
   ext->AMD_gpu_shader_int16 = true;
   ext->AMD_memory_overallocation_behavior = true;
   ext->AMD_shader_ballot = true;
   ext->AMD_shader_core_properties = true;
   ext->AMD_shader_core_properties2 = true;
   ext->AMD_shader_early_and_late_fragment_tests = true;
   ext->AMD_shader_trinary_minmax = true;
   ext->ARM_rasterization_order_attachment_access = true;
   ext->ARM_shader_core_builtins = true;
   ext->ARM_shader_core_properties = true;
   ext->GOOGLE_decorate_string = true;
   ext->GOOGLE_hlsl_functionality1 = true;
   ext->GOOGLE_user_type = true;
   ext->IMG_filter_cubic = true;
   ext->INTEL_shader_integer_functions2 = true;
   ext->MESA_image_alignment_control = true;
   ext->NV_compute_shader_derivatives = true;
   ext->NV_copy_memory_indirect = true;
   ext->NV_raw_access_chains = true;
   ext->NV_shader_sm_builtins = true;
   ext->NV_shader_subgroup_partitioned = true;
   ext->QCOM_multiview_per_view_render_areas = true;
   ext->QCOM_multiview_per_view_viewports = true;
   ext->QCOM_render_pass_store_ops = true;
   ext->QCOM_rotated_copy_commands = true;
   ext->QCOM_tile_properties = true;
   ext->VALVE_buffer_device_address_allocation_alignment = true;
   ext->VALVE_mutable_descriptor_type = true;
   ext->VALVE_shader_mixed_float_dot_product = true;
}

static void
advk_get_features(const struct advk_physical_device *pdev,
                  struct vk_features *f)
{
   memset(f, 0, sizeof(*f));
   f->robustBufferAccess = true;
   f->fullDrawIndexUint32 = true;
   f->imageCubeArray = true;
   f->geometryShader = (pdev->instance->debug_flags & ADVK_DEBUG_FAKE_GS) != 0;
   f->independentBlend = true;
   f->sampleRateShading = true;
   f->dualSrcBlend = true;
   f->logicOp = true;
   f->multiDrawIndirect = true;
   f->drawIndirectFirstInstance = true;
   f->depthClamp = true;
   f->depthBiasClamp = true;
   f->fillModeNonSolid = true;
   f->depthBounds = true;
   f->wideLines = true;
   f->largePoints = true;
   f->alphaToOne = true;
   f->multiViewport = true;
   f->samplerAnisotropy = true;
   f->textureCompressionETC2 = true;
   f->textureCompressionASTC_LDR = true;
   f->textureCompressionBC = true;
   f->occlusionQueryPrecise = true;
   f->pipelineStatisticsQuery = true;
   f->fragmentStoresAndAtomics = true;
   f->shaderImageGatherExtended = true;
   f->shaderStorageImageExtendedFormats = true;
   f->shaderStorageImageReadWithoutFormat = true;
   f->shaderStorageImageWriteWithoutFormat = true;
   f->shaderUniformBufferArrayDynamicIndexing = true;
   f->shaderSampledImageArrayDynamicIndexing = true;
   f->shaderStorageBufferArrayDynamicIndexing = true;
   f->shaderStorageImageArrayDynamicIndexing = true;
   f->shaderClipDistance = true;
   f->shaderCullDistance = true;
   f->shaderFloat64 = false;
   f->shaderInt64 = true;
   f->shaderInt16 = true;
   f->shaderResourceMinLod = true;
   f->variableMultisampleRate = true;
   f->inheritedQueries = true;
   f->vertexPipelineStoresAndAtomics = true;

   /* Vulkan 1.1 */
   f->storageBuffer16BitAccess = pdev->info->props.storage_16bit;
   f->uniformAndStorageBuffer16BitAccess = pdev->info->props.storage_16bit;
   f->storagePushConstant16 = pdev->info->props.storage_16bit;
   f->multiview = true;
   f->shaderDrawParameters = true;
   f->samplerYcbcrConversion = true;
   f->variablePointersStorageBuffer = true;
   f->variablePointers = true;

   /* Vulkan 1.2 */
   f->storageBuffer8BitAccess = pdev->info->props.storage_8bit;
   f->uniformAndStorageBuffer8BitAccess = pdev->info->props.storage_8bit;
   f->storagePushConstant8 = pdev->info->props.storage_8bit;
   f->shaderFloat16 = true;
   f->shaderInt8 = pdev->info->props.storage_8bit;
   f->scalarBlockLayout = true;
   f->uniformBufferStandardLayout = true;
   f->shaderSubgroupExtendedTypes = true;
   f->shaderOutputViewportIndex = true;
   f->shaderOutputLayer = true;
   f->drawIndirectCount = true;
   f->timelineSemaphore = true;
   f->bufferDeviceAddress = true;
   f->bufferDeviceAddressCaptureReplay = true;
   f->vulkanMemoryModel = true;
   f->vulkanMemoryModelDeviceScope = true;
   f->vulkanMemoryModelAvailabilityVisibilityChains = true;
   f->hostQueryReset = true;
   f->samplerMirrorClampToEdge = true;
   f->samplerFilterMinmax = true;
   f->imagelessFramebuffer = true;
   f->separateDepthStencilLayouts = true;
   f->subgroupBroadcastDynamicId = true;
   f->shaderBufferInt64Atomics = true;
   f->descriptorIndexing = true;
   f->shaderInputAttachmentArrayDynamicIndexing = true;
   f->shaderUniformTexelBufferArrayDynamicIndexing = true;
   f->shaderStorageTexelBufferArrayDynamicIndexing = true;
   f->shaderUniformBufferArrayNonUniformIndexing = true;
   f->shaderSampledImageArrayNonUniformIndexing = true;
   f->shaderStorageBufferArrayNonUniformIndexing = true;
   f->shaderStorageImageArrayNonUniformIndexing = true;
   f->shaderInputAttachmentArrayNonUniformIndexing = true;
   f->shaderUniformTexelBufferArrayNonUniformIndexing = true;
   f->shaderStorageTexelBufferArrayNonUniformIndexing = true;
   f->descriptorBindingUniformBufferUpdateAfterBind = true;
   f->descriptorBindingSampledImageUpdateAfterBind = true;
   f->descriptorBindingStorageImageUpdateAfterBind = true;
   f->descriptorBindingStorageBufferUpdateAfterBind = true;
   f->descriptorBindingUniformTexelBufferUpdateAfterBind = true;
   f->descriptorBindingStorageTexelBufferUpdateAfterBind = true;
   f->descriptorBindingUpdateUnusedWhilePending = true;
   f->descriptorBindingPartiallyBound = true;
   f->descriptorBindingVariableDescriptorCount = true;
   f->runtimeDescriptorArray = true;

   /* Vulkan 1.3 */
   f->robustImageAccess = true;
   f->inlineUniformBlock = true;
   f->descriptorBindingInlineUniformBlockUpdateAfterBind = true;
   f->pipelineCreationCacheControl = true;
   f->synchronization2 = true;
   f->dynamicRendering = true;
   f->maintenance4 = true;
   f->shaderDemoteToHelperInvocation = true;
   f->shaderTerminateInvocation = true;
   f->shaderZeroInitializeWorkgroupMemory = true;
   f->shaderIntegerDotProduct = true;
   f->subgroupSizeControl = true;
   f->computeFullSubgroups = true;
   f->privateData = true;
   f->textureCompressionASTC_HDR = true;

   /* Vulkan 1.4 & EXT/KHR features */
   f->globalPriorityQuery = true;
   f->shaderSubgroupRotate = true;
   f->shaderSubgroupRotateClustered = true;
   f->shaderFloatControls2 = true;
   f->shaderExpectAssume = true;
   f->pipelineProtectedAccess = true;
   f->pipelineRobustness = true;
   f->pushDescriptor = true;
   f->dynamicRenderingLocalRead = true;
   f->maintenance5 = true;
   f->maintenance6 = true;
   f->maintenance7 = true;
   f->maintenance8 = true;
   f->maintenance9 = true;
   f->maintenance10 = true;
   f->maintenance11 = true;
   f->maintenance12 = true;
   f->extendedFlags = true;
   f->internallySynchronizedQueues = true;
   f->mutableDescriptorType = true;
   f->indexTypeUint8 = true;
   f->rectangularLines = true;
   f->bresenhamLines = true;
   f->vertexAttributeInstanceRateDivisor = true;
   f->vertexAttributeInstanceRateZeroDivisor = true;
   f->vertexInputDynamicState = true;
   f->extendedDynamicState = true;
   f->extendedDynamicState2 = true;
   f->extendedDynamicState2LogicOp = true;
   f->extendedDynamicState3DepthClampEnable = true;
   f->extendedDynamicState3PolygonMode = true;
   f->extendedDynamicState3RasterizationSamples = true;
   f->extendedDynamicState3SampleMask = true;
   f->extendedDynamicState3AlphaToCoverageEnable = true;
   f->extendedDynamicState3AlphaToOneEnable = true;
   f->extendedDynamicState3LogicOpEnable = true;
   f->extendedDynamicState3ColorBlendEnable = true;
   f->extendedDynamicState3ColorBlendEquation = true;
   f->extendedDynamicState3ColorWriteMask = true;
   f->extendedDynamicState3DepthClipEnable = true;
   f->extendedDynamicState3ProvokingVertexMode = true;
   f->extendedDynamicState3LineRasterizationMode = true;
   f->extendedDynamicState3DepthClipNegativeOneToOne = true;
   f->extendedDynamicState3ConservativeRasterizationMode = true;
   f->extendedDynamicState3ExtraPrimitiveOverestimationSize = true;
   f->extendedDynamicState3SampleLocationsEnable = true;
   f->multiDraw = true;
   f->depthBiasControl = true;
   f->leastRepresentableValueForceUnormRepresentation = true;
   f->floatRepresentation = true;
   f->depthBiasExact = true;
   f->depthClampControl = true;
   f->primitiveRestartIndex = true;
   f->legacyDithering = true;
   f->multiviewPerViewRenderAreas = true;
   f->multiviewPerViewViewports = true;
   f->attachmentFeedbackLoopLayout = true;
   f->attachmentFeedbackLoopDynamicState = true;
   f->rasterizationOrderColorAttachmentAccess = true;
   f->rasterizationOrderDepthAttachmentAccess = true;
   f->rasterizationOrderStencilAttachmentAccess = true;
   f->nestedCommandBuffer = true;
   f->nestedCommandBufferRendering = true;
   f->nestedCommandBufferSimultaneousUse = true;
   f->conditionalRendering = true;
   f->inheritedConditionalRendering = true;
   f->subpassMergeFeedback = true;
   f->provokingVertexLast = true;
   f->colorWriteEnable = true;
   f->depthClipEnable = true;
   f->depthClipControl = true;
   f->depthClampZeroOne = true;
   f->customBorderColors = true;
   f->customBorderColorWithoutFormat = true;
   f->borderColorSwizzle = true;
   f->borderColorSwizzleFromImage = false;
   f->primitiveTopologyListRestart = true;
   f->nonSeamlessCubeMap = true;
   f->robustBufferAccess2 = true;
   f->robustImageAccess2 = true;
   f->nullDescriptor = true;
   f->hostImageCopy = true;
   f->graphicsPipelineLibrary = true;
   f->primitivesGeneratedQuery = true;
   f->primitivesGeneratedQueryWithRasterizerDiscard = true;
   f->primitivesGeneratedQueryWithNonZeroStreams = false;
   f->shaderSubgroupClock = true;
   f->shaderDeviceClock = true;
   f->memoryMapPlaced = true;
   f->memoryMapRangePlaced = false;
   f->memoryUnmapReserve = true;
   f->deviceFault = true;
   f->deviceFaultEXT = true;
   f->deviceFaultVendorBinary = false;
#ifndef ADVK_USE_KGSL
   f->externalSemaphoreDrmSyncobj = true;
#endif
   f->pipelinePropertiesIdentifier = true;
   f->pipelineExecutableInfo = true;
   f->imageAlignmentControl = true;
   f->imageTilingControl = true;
   f->formatA4R4G4B4 = true;
   f->formatA4B4G4R4 = true;
   f->image2DViewOf3D = true;
   f->sampler2DViewOf3D = true;
   f->imageSlicedViewOf3D = true;
   f->minLod = true;
   f->imageCompressionControl = true;
   f->imageCompressionControlSwapchain = true;
   f->texelBufferAlignment = true;
   f->shaderModuleIdentifier = true;
   f->shaderReplicatedComposites = true;
   f->shaderEarlyAndLateFragmentTests = true;
   f->shaderEarlyAndLateFragmentTestsAMD = true;
   f->shaderFmaFloat16 = true;
   f->shaderFmaFloat32 = true;
   f->shaderMaximalReconvergence = true;
   f->shaderQuadControl = true;
   f->shaderRelaxedExtendedInstruction = true;
   f->shaderSubgroupUniformControlFlow = true;
   f->workgroupMemoryExplicitLayout = true;
   f->workgroupMemoryExplicitLayoutScalarBlockLayout = true;
   f->workgroupMemoryExplicitLayout8BitAccess = pdev->info->props.storage_8bit;
   f->workgroupMemoryExplicitLayout16BitAccess = pdev->info->props.storage_16bit;
   f->shaderBufferFloat32Atomics = true;
   f->shaderBufferFloat32AtomicAdd = true;
   f->shaderBufferFloat32AtomicMinMax = true;
   f->shaderSharedFloat32Atomics = true;
   f->shaderSharedFloat32AtomicAdd = true;
   f->shaderSharedFloat32AtomicMinMax = true;
   f->shaderImageFloat32Atomics = true;
   f->shaderImageFloat32AtomicAdd = true;
   f->shaderImageFloat32AtomicMinMax = true;
   f->shaderImageInt64Atomics = true;
   f->sparseImageInt64Atomics = false;
   f->shaderBFloat16Type = true;
   f->shaderBFloat16DotProduct = true;
   f->shaderBFloat16CooperativeMatrix = true;
   f->shaderFloat8 = true;
   f->shaderFloat8CooperativeMatrix = true;
   f->shaderMixedFloatDotProductFloat16AccFloat32 = true;
   f->shaderMixedFloatDotProductFloat16AccFloat16 = true;
   f->shaderMixedFloatDotProductBFloat16Acc = true;
   f->shaderMixedFloatDotProductFloat8AccFloat32 = true;
   f->shaderAbort = true;
   f->vertexAddressBindingUnrestricted = true;
   f->computeDerivativeGroupQuads = true;
   f->computeDerivativeGroupLinear = true;
   f->dynamicRenderingUnusedAttachments = true;
   f->unifiedImageLayouts = true;
   f->legacyVertexAttributes = true;
   f->vertexAttributeRobustness = true;
   f->memoryPriority = true;
   f->pageableDeviceLocalMemory = true;
   f->deviceMemoryReport = true;
   f->reportAddressBinding = true;
   f->bufferDeviceAddressAllocationAlignment = true;
   f->shaderUntypedPointers = true;
   f->shaderRawAccessChains = true;
   f->shaderUniformBufferUnsizedArray = true;
   f->longVector = true;
   f->shaderConstantData = true;
   f->shaderSplitBarrier = true;
   f->shaderIntegerFunctions2 = true;
   f->shaderSubgroupPartitioned = true;
   f->indirectMemoryCopy = true;
   f->indirectMemoryToImageCopy = true;
   f->indirectCopy = true;
   f->deviceAddressCommands = true;
   f->customResolve = true;
   f->pipelineBinaries = true;
   f->cooperativeMatrix = true;
   f->cooperativeMatrixRobustBufferAccess = false;
   f->cooperativeMatrixProperties2 = true;
   f->cooperativeMatrixReductions = true;
   f->cooperativeMatrixConversions = true;
   f->cooperativeMatrixPerElementOperations = true;
   f->cooperativeMatrixGetCoordinate = true;
   f->shaderCoreBuiltins = true;
   f->shaderSMBuiltins = true;
   f->pipelineFragmentShadingRate = true;
   f->primitiveFragmentShadingRate = true;
   f->attachmentFragmentShadingRate = true;
   f->zeroInitializeDeviceMemory = true;
   f->tileProperties = true;
#ifdef ADVK_USE_WSI_PLATFORM
   f->presentId = true;
   f->presentId2 = true;
   f->presentWait = true;
   f->presentWait2 = true;
   f->presentModeFifoLatestReady = true;
   f->presentTiming = true;
   f->presentAtAbsoluteTime = true;
   f->presentAtRelativeTime = true;
   f->swapchainMaintenance1 = true;
#endif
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
   p->maxTexelBufferElements = (1u << 29) - 1u;
   p->maxUniformBufferRange = 1u << 27;
   p->maxStorageBufferRange = INT32_MAX;
   p->maxPushConstantsSize = ADVK_MAX_PUSH_CONSTANTS;
   p->maxMemoryAllocationCount = UINT32_MAX;
   p->maxSamplerAllocationCount = 65536;
   p->bufferImageGranularity = 64;
   p->maxBoundDescriptorSets = ADVK_MAX_SETS;
   p->maxPerStageDescriptorSamplers = 1u << 20;
   p->maxPerStageDescriptorUniformBuffers = 1u << 20;
   p->maxPerStageDescriptorStorageBuffers = 1u << 20;
   p->maxPerStageDescriptorSampledImages = 1u << 20;
   p->maxPerStageDescriptorStorageImages = 1u << 20;
   p->maxPerStageDescriptorInputAttachments = 8;
   p->maxPerStageResources = 1u << 20;
   p->maxDescriptorSetSamplers = 1u << 20;
   p->maxDescriptorSetUniformBuffers = 1u << 20;
   p->maxDescriptorSetUniformBuffersDynamic = 16;
   p->maxDescriptorSetStorageBuffers = 1u << 20;
   p->maxDescriptorSetStorageBuffersDynamic = 16;
   p->maxDescriptorSetSampledImages = 1u << 20;
   p->maxDescriptorSetStorageImages = 1u << 20;
   p->maxDescriptorSetInputAttachments = 8;

   p->maxVertexInputAttributes = 32;
   p->maxVertexInputBindings = 32;
   p->maxVertexInputAttributeOffset = 4095;
   p->maxVertexInputBindingStride = 2048;
   p->maxVertexOutputComponents = 128;
   p->maxTessellationGenerationLevel = 64;
   p->maxTessellationPatchSize = 32;
   p->maxTessellationControlPerVertexInputComponents = 128;
   p->maxTessellationControlPerVertexOutputComponents = 128;
   p->maxTessellationControlPerPatchOutputComponents = 120;
   p->maxTessellationControlTotalOutputComponents = 4096;
   p->maxTessellationEvaluationInputComponents = 128;
   p->maxTessellationEvaluationOutputComponents = 128;
   p->maxGeometryShaderInvocations = 32;
   p->maxGeometryInputComponents = 128;
   p->maxGeometryOutputComponents = 128;
   p->maxGeometryOutputVertices = 256;
   p->maxGeometryTotalOutputComponents = 1024;
   p->maxFragmentInputComponents = 128;
   p->maxFragmentOutputAttachments = ADVK_MAX_RTS;
   p->maxFragmentDualSrcAttachments = 1;
   p->maxFragmentCombinedOutputResources = 1u << 20;

   uint32_t max_wg_inv = pdev->compiler.nir_options.max_workgroup_invocations;
   p->maxComputeSharedMemorySize = pdev->info->cs_shared_mem_size;
   p->maxComputeWorkGroupCount[0] = 65535;
   p->maxComputeWorkGroupCount[1] = 65535;
   p->maxComputeWorkGroupCount[2] = 65535;
   p->maxComputeWorkGroupInvocations = max_wg_inv;
   p->maxComputeWorkGroupSize[0] = max_wg_inv;
   p->maxComputeWorkGroupSize[1] = max_wg_inv;
   p->maxComputeWorkGroupSize[2] = max_wg_inv;

   p->subPixelPrecisionBits = 8;
   p->subTexelPrecisionBits = 8;
   p->mipmapPrecisionBits = 8;
   p->minInterpolationOffset = -0.5f;
   p->maxInterpolationOffset = 0.4375f;
   p->subPixelInterpolationOffsetBits = 4;
   p->maxSampleMaskWords = 1;
   p->strictLines = true;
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
   p->minStorageBufferOffsetAlignment = 4;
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
   p->framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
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
   p->lineWidthRange[1] = 127.5f;
   p->pointSizeGranularity = 0.0625f;
   p->lineWidthGranularity = 0.5f;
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
      VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
      VK_SUBGROUP_FEATURE_QUAD_BIT |
      VK_SUBGROUP_FEATURE_PARTITIONED_BIT_EXT |
      VK_SUBGROUP_FEATURE_ROTATE_BIT |
      VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT;
   p->subgroupQuadOperationsInAllStages = true;
   p->quadDivergentImplicitLod = true;
   p->maxMemoryAllocationSize = pdev->heap_size;
   p->maxPerSetDescriptors = 1u << 20;
   p->maxMultiviewViewCount = 16;
   p->maxMultiviewInstanceIndex = INT32_MAX;
   p->supportedDepthResolveModes =
      VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_CUSTOM_BIT_EXT;
   p->supportedStencilResolveModes =
      VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_CUSTOM_BIT_EXT;
   p->independentResolveNone = true;
   p->independentResolve = true;

   /* Vulkan 1.2 / Driver identity & float controls & minmax */
   p->driverID = VK_DRIVER_ID_MESA_TURNIP;
   snprintf(p->driverName, sizeof(p->driverName), "ADVK");
   snprintf(p->driverInfo, sizeof(p->driverInfo),
            "ADVK (IR-Next Adreno Gen%u) Mesa " PACKAGE_VERSION MESA_GIT_SHA1,
            pdev->info->chip);
   p->conformanceVersion = (VkConformanceVersion){ 1, 4, 0, 0 };
   p->maxTimelineSemaphoreValueDifference = UINT64_MAX;
   p->filterMinmaxSingleComponentFormats = true;
   p->filterMinmaxImageComponentMapping = true;
   /* Adreno A6xx-A8xx FP hardware behavior: FP16 preserves denorms, FP32 flushes
    * denorms to zero, and FP ALU rounding is strictly RTE (only cov supports RTZ). */
   p->denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
   p->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
   p->shaderSignedZeroInfNanPreserveFloat16 = true;
   p->shaderSignedZeroInfNanPreserveFloat32 = true;
   p->shaderDenormPreserveFloat16 = true;
   p->shaderDenormPreserveFloat32 = false;
   p->shaderDenormFlushToZeroFloat16 = false;
   p->shaderDenormFlushToZeroFloat32 = true;
   p->shaderRoundingModeRTEFloat16 = true;
   p->shaderRoundingModeRTEFloat32 = true;
   p->shaderRoundingModeRTZFloat16 = false;
   p->shaderRoundingModeRTZFloat32 = false;

   /* Vulkan 1.3 / 1.4 / EXT properties */
   p->minSubgroupSize = pdev->info->threadsize_base;
   p->maxSubgroupSize = pdev->info->threadsize_base *
                        (pdev->info->props.supports_double_threadsize ? 2 : 1);
   p->maxComputeWorkgroupSubgroups = pdev->info->max_wg_waves;
   p->requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
   p->maxBufferSize = pdev->heap_size;
   p->storageTexelBufferOffsetAlignmentBytes = 64;
   p->storageTexelBufferOffsetSingleTexelAlignment = true;
   p->uniformTexelBufferOffsetAlignmentBytes = 64;
   p->uniformTexelBufferOffsetSingleTexelAlignment = true;
   p->robustStorageBufferAccessSizeAlignment = 4;
   p->robustUniformBufferAccessSizeAlignment = 64;
   p->defaultRobustnessStorageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED;
   p->defaultRobustnessUniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED;
   p->defaultRobustnessVertexInputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED;
   p->defaultRobustnessImages = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2;
   memcpy(p->shaderModuleIdentifierAlgorithmUUID,
          vk_shaderModuleIdentifierAlgorithmUUID, VK_UUID_SIZE);
   p->maxVertexAttribDivisor = UINT32_MAX;
   p->supportsNonZeroFirstInstance = true;
   p->lineSubPixelPrecisionBits = 8;
   p->maxCustomBorderColorSamplers = ADVK_CUSTOM_BCOLOR_COUNT;

   /* Vulkan 1.2 Descriptor Indexing, Inline UBO, Push Descriptors & Maint 6-9 */
   p->maxUpdateAfterBindDescriptorsInAllPools = 1u << 20;
   p->robustBufferAccessUpdateAfterBind = true;
   p->maxPerStageDescriptorUpdateAfterBindSamplers = 1u << 20;
   p->maxPerStageDescriptorUpdateAfterBindUniformBuffers = 1u << 20;
   p->maxPerStageDescriptorUpdateAfterBindStorageBuffers = 1u << 20;
   p->maxPerStageDescriptorUpdateAfterBindSampledImages = 1u << 20;
   p->maxPerStageDescriptorUpdateAfterBindStorageImages = 1u << 20;
   p->maxPerStageDescriptorUpdateAfterBindInputAttachments = 8;
   p->maxPerStageUpdateAfterBindResources = 1u << 20;
   p->maxDescriptorSetUpdateAfterBindSamplers = 1u << 20;
   p->maxDescriptorSetUpdateAfterBindUniformBuffers = 1u << 20;
   p->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 16;
   p->maxDescriptorSetUpdateAfterBindStorageBuffers = 1u << 20;
   p->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16;
   p->maxDescriptorSetUpdateAfterBindSampledImages = 1u << 20;
   p->maxDescriptorSetUpdateAfterBindStorageImages = 1u << 20;
   p->maxDescriptorSetUpdateAfterBindInputAttachments = 8;
   p->maxPushDescriptors = 32;
   p->maxInlineUniformBlockSize = 4096;
   p->maxPerStageDescriptorInlineUniformBlocks = 16;
   p->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 16;
   p->maxDescriptorSetInlineUniformBlocks = 16;
   p->maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 16;
   p->maxInlineUniformTotalSize = 4096;
   p->blockTexelViewCompatibleMultipleLayers = true;
   p->maxCombinedImageSamplerDescriptorCount = 3;
   p->robustFragmentShadingRateAttachmentAccess = false;
   p->separateDepthStencilAttachmentAccess = true;
   p->maxDescriptorSetTotalUniformBuffersDynamic = 16;
   p->maxDescriptorSetTotalStorageBuffersDynamic = 16;
   p->maxDescriptorSetTotalBuffersDynamic = 32;
   p->maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = 16;
   p->maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = 16;
   p->maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = 32;
   p->image2DViewOf3DSparse = false;
   p->defaultVertexAttributeValue = VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ONE_KHR;
   p->maxMultiDrawCount = 2048;
   p->maxCommandBufferNestingLevel = UINT32_MAX;
   p->dynamicPrimitiveTopologyUnrestricted = true;
   p->perViewPositionAllComponents = true;
   p->rgba4OpaqueBlackSwizzled = false;
   p->resolveSrgbFormatAppliesTransferFunction = true;
   p->resolveSrgbFormatSupportsTransferFunctionControl = false;
   p->maxInputAttachmentIndex = 7;
   p->dynamicRenderingLocalReadDepthStencilAttachments = true;
   p->dynamicRenderingLocalReadMultisampledAttachments = true;
   p->earlyFragmentMultisampleCoverageAfterSampleCounting = true;
   p->earlyFragmentSampleMaskTestBeforeSampleCounting = true;
   p->polygonModePointSize = true;

   /* Wave 4: Host Image Copy, Map Memory Placed, GPL, Image Alignment, Device Fault */
   static const VkImageLayout host_copy_layouts[] = {
      VK_IMAGE_LAYOUT_GENERAL,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      VK_IMAGE_LAYOUT_PREINITIALIZED,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
   };
   p->copySrcLayoutCount = ARRAY_SIZE(host_copy_layouts);
   p->pCopySrcLayouts = const_cast<VkImageLayout *>(host_copy_layouts);
   p->copyDstLayoutCount = ARRAY_SIZE(host_copy_layouts);
   p->pCopyDstLayouts = const_cast<VkImageLayout *>(host_copy_layouts);
   {
      struct mesa_blake3 ctx;
      uint8_t digest[BLAKE3_OUT_LEN];
      _mesa_blake3_init(&ctx);
      _mesa_blake3_update(&ctx, "ADVK-HIC", 8);
      _mesa_blake3_update(&ctx, &pdev->ubwc_config, sizeof(pdev->ubwc_config));
      _mesa_blake3_final(&ctx, digest);
      memcpy(p->optimalTilingLayoutUUID, digest, VK_UUID_SIZE);
   }
   p->identicalMemoryTypeRequirements = true;
   p->minPlacedMemoryMapAlignment = 4096;
   p->supportedImageAlignmentMask = 4096u | 65536u;
   p->graphicsPipelineLibraryFastLinking = true;
   p->graphicsPipelineLibraryIndependentInterpolationDecoration = true;
   p->maxDeviceFaultCount = 1;

   /* Wave 5A: Shader Core/SM, Long Vector, Conservative Ras, Sample Locations, FSR, BDA Align */
   p->maxVectorComponents = 1024;
   p->maxBufferDeviceAddressAllocationAlignment = 1u << 20;

   /* VK_AMD_shader_core_properties(2), VK_ARM_shader_core_properties/builtins, VK_NV_shader_sm_builtins */
   uint32_t sp_cores = MAX2(pdev->info->num_sp_cores, 1u);
   uint32_t max_waves = MAX2(pdev->info->max_waves, 1u);
   p->shaderEngineCount = MAX2(pdev->info->num_slices, 1u);
   p->shaderArraysPerEngineCount = 1;
   p->computeUnitsPerShaderArray = MAX2(sp_cores / p->shaderEngineCount, 1u);
   p->simdPerComputeUnit = 1;
   p->wavefrontsPerSimd = max_waves;
   p->wavefrontSize = pdev->info->threadsize_base;
   p->sgprsPerSimd = 32;
   p->minSgprAllocation = 1;
   p->maxSgprAllocation = 32;
   p->sgprAllocationGranularity = 1;
   p->vgprsPerSimd = pdev->info->props.reg_size_vec4 * 4;
   p->minVgprAllocation = 4;
   p->maxVgprAllocation = 192;
   p->vgprAllocationGranularity = 4;
   p->shaderCoreFeatures = 0;
   p->activeComputeUnitCount = sp_cores;
   p->pixelRate = sp_cores * 4;
   p->texelRate = sp_cores * 8;
   p->fmaRate = sp_cores * pdev->info->threadsize_base;
   p->shaderCoreMask = (sp_cores < 64) ? ((1ull << sp_cores) - 1ull) : ~0ull;
   p->shaderCoreCount = sp_cores;
   p->shaderWarpsPerCore = max_waves;
   p->shaderSMCount = sp_cores;
   p->shaderWarpsPerSM = max_waves;

   /* VK_EXT_conservative_rasterization */
   p->primitiveOverestimationSize = 0.5f + 1.0f / 256.0f;
   p->maxExtraPrimitiveOverestimationSize = 0.5f;
   p->extraPrimitiveOverestimationSizeGranularity = 0.5f;
   p->primitiveUnderestimation = false;
   p->conservativePointAndLineRasterization = false;
   p->degenerateTrianglesRasterized = true;
   p->degenerateLinesRasterized = false;
   p->fullyCoveredFragmentShaderInputVariable = false;
   p->conservativeRasterizationPostDepthCoverage = false;

   /* VK_EXT_sample_locations */
   p->sampleLocationSampleCounts =
      VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   p->maxSampleLocationGridSize = (VkExtent2D){ 1, 1 };
   p->sampleLocationCoordinateRange[0] = 0.0f;
   p->sampleLocationCoordinateRange[1] = 0.9375f;
   p->sampleLocationSubPixelBits = 4;
   p->variableSampleLocations = true;

   /* VK_KHR_fragment_shading_rate */
   p->minFragmentShadingRateAttachmentTexelSize = (VkExtent2D){ 8, 8 };
   p->maxFragmentShadingRateAttachmentTexelSize = (VkExtent2D){ 8, 8 };
   p->maxFragmentShadingRateAttachmentTexelSizeAspectRatio = 1;
   p->primitiveFragmentShadingRateWithMultipleViewports = true;
   p->layeredShadingRateAttachments = false;
   p->fragmentShadingRateNonTrivialCombinerOps = true;
   p->maxFragmentSize = (VkExtent2D){ 4, 4 };
   p->maxFragmentSizeAspectRatio = 4;
   p->maxFragmentShadingRateCoverageSamples = 16;
   p->maxFragmentShadingRateRasterizationSamples = VK_SAMPLE_COUNT_4_BIT;
   p->fragmentShadingRateWithShaderDepthStencilWrites = true;
   p->fragmentShadingRateWithSampleMask = true;
   p->fragmentShadingRateWithShaderSampleMask = true;
   p->fragmentShadingRateWithConservativeRasterization = true;
   p->fragmentShadingRateWithFragmentShaderInterlock = false;
   p->fragmentShadingRateWithCustomSampleLocations = true;
   p->fragmentShadingRateStrictMultiplyCombiner = true;
   p->fragmentShadingRateClampCombinerInputs = true;

   /* VK_KHR_copy_memory_indirect & VK_EXT_discard_rectangles */
   p->supportedQueues = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
   p->maxDiscardRectangles = 4;

   /* VK_KHR_pipeline_binary */
   p->pipelineBinaryInternalCache = false;
   p->pipelineBinaryInternalCacheControl = false;
   p->pipelineBinaryPrefersInternalCache = false;
   p->pipelineBinaryPrecompiledInternalCache = false;
   p->pipelineBinaryCompressedData = false;

   /* VK_KHR_cooperative_matrix & VK_KHR_shader_abort */
   p->cooperativeMatrixSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   p->maxShaderAbortMessageSize = 65536;

#ifdef VK_USE_PLATFORM_ANDROID_KHR
   p->sharedImage = !!vk_android_get_front_buffer_usage();
#endif

   /* DRM properties */
#ifndef ADVK_USE_KGSL
   p->drmHasRender = true;
   p->drmRenderMajor = major(pdev->render_dev);
   p->drmRenderMinor = minor(pdev->render_dev);
   p->drmHasPrimary = pdev->has_primary;
   if (pdev->has_primary) {
      p->drmPrimaryMajor = major(pdev->primary_dev);
      p->drmPrimaryMinor = minor(pdev->primary_dev);
   }
#endif
}

VkResult
advk_physical_device_finish_init(struct advk_instance *instance,
                                 struct advk_physical_device *pdev)
{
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
   /* Guard remaining NIR ALU ops not implemented in IR-Next from_nir.rs
    * (umul_32x16/imul_32x16/umad24/imad16 are now natively lowered in from_nir.rs). */
   pdev->compiler.nir_options.has_imad8 = false;
   pdev->compiler.nir_options.has_fmulz = false;

   /* A8xx Hybrid-Z GMEM layout: keep full SYSMEM-sized Color CCU and VPC
    * buffers while shrinking Depth CCU carveout to QUARTER (64 KiB/CCU)
    * since depth/stencil resides directly in GMEM (~9.56 MiB usable on A830,
    * fitting 1920x1080 / 1920x1200 D32F or D24S8 in a single 1x1 tile). */
   pdev->usable_gmem_size_hybrid_z = 0;
   if (pdev->chip >= A8XX && pdev->info->num_ccu >= 2) {
      uint32_t depth_cache_per_ccu = 64u * 1024u;
      uint32_t depth_cache_total = pdev->info->num_ccu * depth_cache_per_ccu;
      if (pdev->config_sysmem.color_ccu_offset > depth_cache_total &&
          pdev->gmem_size >
             2u * (pdev->gmem_size - pdev->config_sysmem.color_ccu_offset + depth_cache_total)) {
         pdev->config_hybrid_z = pdev->config_sysmem;
         pdev->config_hybrid_z.depth_cache_fraction = CCU_CACHE_SIZE_QUARTER;
         pdev->config_hybrid_z.depth_cache_size = depth_cache_per_ccu;
         pdev->config_hybrid_z.depth_ccu_offset =
            pdev->config_hybrid_z.color_ccu_offset - depth_cache_total;
         pdev->usable_gmem_size_hybrid_z = pdev->config_hybrid_z.depth_ccu_offset;
      }
   }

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

   VkResult res = vk_physical_device_init(&pdev->vk, &instance->vk,
                                          &exts, &feats, &props, &dispatch_table);
   if (res != VK_SUCCESS)
      return res;

   pdev->vk.supported_sync_types = pdev->sync_types;

#ifdef ADVK_USE_WSI_PLATFORM
   res = advk_init_wsi(pdev);
   if (res != VK_SUCCESS) {
      vk_physical_device_finish(&pdev->vk);
      return res;
   }
#endif

   if (instance->debug_flags & ADVK_DEBUG_STARTUP) {
      mesa_logi("[ADVK] probed %s (chip=Gen%u, chip_id=0x%" PRIx64
                ", gmem=%u KiB, hybrid_z=%u KiB, vm_bind=%d, cached_coherent=%d%s)",
                pdev->name, pdev->info->chip, pdev->dev_id.chip_id,
                (unsigned)(pdev->gmem_size / 1024),
                (unsigned)(pdev->usable_gmem_size_hybrid_z / 1024),
                pdev->has_vm_bind, pdev->has_cached_coherent,
                (instance->debug_flags & ADVK_DEBUG_FAKE_GS) ? ", fake_gs=1" : "");
   }

   return VK_SUCCESS;
}

#ifndef ADVK_USE_KGSL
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

   res = advk_physical_device_finish_init(instance, pdev);
   if (res != VK_SUCCESS) {
      vk_free(&instance->vk.alloc, pdev->render_path);
      vk_free(&instance->vk.alloc, pdev);
      return res;
   }

   *out = &pdev->vk;
   return VK_SUCCESS;
}
#endif

void
advk_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct advk_physical_device *pdev =
      container_of(vk_pdev, struct advk_physical_device, vk);
#ifdef ADVK_USE_WSI_PLATFORM
   advk_finish_wsi(pdev);
#endif
   vk_physical_device_finish(&pdev->vk);
#ifdef ADVK_USE_KGSL
   if (pdev->kgsl_dma_fd >= 0)
      close(pdev->kgsl_dma_fd);
   if (pdev->local_fd >= 0)
      close(pdev->local_fd);
#endif
   vk_free(&pdev->instance->vk.alloc, pdev->render_path);
   vk_free(&pdev->instance->vk.alloc, pdev);
}

VKAPI_ATTR void VKAPI_CALL
advk_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice,
   uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(advk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out,
                          pQueueFamilyProperties, pQueueFamilyPropertyCount);
   vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
      p->queueFamilyProperties = (VkQueueFamilyProperties){
         .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
         .queueCount = 1,
         .timestampValidBits = 48,
         .minImageTransferGranularity = { 1, 1, 1 },
      };
      vk_foreach_struct(stype, ext, p->pNext) {
         if (stype == VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES) {
            auto *gp = static_cast<VkQueueFamilyGlobalPriorityProperties *>(ext);
            if (pdev->submitqueue_priority_count >= 3) {
               gp->priorityCount = 4;
               gp->priorities[0] = VK_QUEUE_GLOBAL_PRIORITY_LOW;
               gp->priorities[1] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
               gp->priorities[2] = VK_QUEUE_GLOBAL_PRIORITY_HIGH;
               gp->priorities[3] = VK_QUEUE_GLOBAL_PRIORITY_REALTIME;
            } else {
               gp->priorityCount = 2;
               gp->priorities[0] = VK_QUEUE_GLOBAL_PRIORITY_LOW;
               gp->priorities[1] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
            }
         } else if (stype == VK_STRUCTURE_TYPE_QUEUE_FAMILY_OPTIMAL_IMAGE_TRANSFER_GRANULARITY_PROPERTIES_KHR) {
            auto *og = static_cast<VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR *>(ext);
            og->optimalImageTransferGranularity = { 1, 1, 1 };
         }
      }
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

   vk_foreach_struct(stype, ext, pMemoryProperties->pNext) {
      if (stype == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
         auto *b = static_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT *>(ext);
         memset(b->heapBudget, 0, sizeof(b->heapBudget));
         memset(b->heapUsage, 0, sizeof(b->heapUsage));
         uint64_t usage = p_atomic_read(&advk_total_mem_usage);
         uint64_t avail = 0;
         if (!os_get_available_system_memory(&avail))
            avail = pdev->heap_size;
         uint64_t budget = MIN2(avail + usage, pdev->heap_size);
         b->heapUsage[0] = usage;
         b->heapBudget[0] = MAX2(budget, usage);
      }
   }
}

static VkFormatFeatureFlags2
advk_format_features(const struct advk_physical_device *pdev,
                     VkFormat format,
                     enum a6xx_tile_mode tile_mode)
{
   const struct vk_format_ycbcr_info *ycbcr_info = vk_format_get_ycbcr_info(format);
   if (ycbcr_info) {
      for (uint32_t p = 0; p < ycbcr_info->n_planes; p++) {
         enum pipe_format ppfmt = vk_format_to_pipe_format(ycbcr_info->planes[p].format);
         if (ppfmt == PIPE_FORMAT_NONE ||
             !fd6_texture_format_supported(pdev->info, ppfmt, tile_mode, false))
            return 0;
      }
      VkFormatFeatureFlags2 yfeat =
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
         VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
         VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
         VK_FORMAT_FEATURE_2_COPY_IMAGE_INDIRECT_DST_BIT_KHR |
         VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT |
         VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT |
         VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT |
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT;
      if (ycbcr_info->n_planes >= 2)
         yfeat |= VK_FORMAT_FEATURE_2_DISJOINT_BIT;
      return yfeat;
   }

   enum pipe_format pfmt = vk_format_to_pipe_format(format);
   if (pfmt == PIPE_FORMAT_NONE)
      return 0;

   VkFormatFeatureFlags2 feat = 0;
   if (util_format_is_depth_or_stencil(pfmt)) {
      if (pfmt == PIPE_FORMAT_S8_UINT ||
          fd6_pipe2depth(pfmt) != (enum a6xx_depth_format)~0) {
         if (tile_mode != TILE6_LINEAR)
            feat |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
         feat |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                 VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT |
                 VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
                 VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
                 VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                 VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
                 VK_FORMAT_FEATURE_2_COPY_IMAGE_INDIRECT_DST_BIT_KHR |
                 VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT;
         if (util_format_has_depth(util_format_description(pfmt))) {
            feat |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
         }
      }
      return feat;
   }

   if (format == VK_FORMAT_R64_UINT || format == VK_FORMAT_R64_SINT) {
      return VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
             VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT |
             VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
             VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_2_COPY_IMAGE_INDIRECT_DST_BIT_KHR |
             VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT;
   }

   if (fd6_texture_format_supported(pdev->info, pfmt, tile_mode, false)) {
      feat |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
              VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
              VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
              VK_FORMAT_FEATURE_2_COPY_IMAGE_INDIRECT_DST_BIT_KHR |
              VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT |
              VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
              VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
      if (!util_format_is_compressed(pfmt) && !util_format_is_srgb(pfmt)) {
         feat |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                 VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                 VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
         if (format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT ||
             format == VK_FORMAT_R32_SFLOAT)
            feat |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;
      }
      if (!util_format_is_pure_integer(pfmt)) {
         feat |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                 VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT;
      }
      if (format == VK_FORMAT_R8_UINT)
         feat |= VK_FORMAT_FEATURE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
   }
   if (fd6_color_format_supported(pdev->info, pfmt, tile_mode)) {
      feat |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
              VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
              VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT;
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
            if (format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT ||
                format == VK_FORMAT_R32_SFLOAT)
               buffer |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
         }
      } else if (format == VK_FORMAT_R64_UINT || format == VK_FORMAT_R64_SINT) {
         buffer |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
                   VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT |
                   VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                   VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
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
   memset(&pImageFormatProperties->imageFormatProperties, 0,
          sizeof(pImageFormatProperties->imageFormatProperties));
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

   const VkImageUsageFlags2CreateInfoKHR *usage2_info =
      vk_find_struct_const(pImageFormatInfo->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
   VkImageUsageFlags2KHR usage =
      usage2_info ? usage2_info->usage : (VkImageUsageFlags2KHR)pImageFormatInfo->usage;
   const VkImageCreateFlags2CreateInfoKHR *create2_info =
      vk_find_struct_const(pImageFormatInfo->pNext, IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR);
   VkImageCreateFlags2KHR create_flags =
      create2_info ? create2_info->flags : (VkImageCreateFlags2KHR)pImageFormatInfo->flags;

   const VkImageUsageFlags2KHR supported_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_STORAGE_BIT |
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_HOST_TRANSFER_BIT |
      VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   if (usage & ~supported_usage)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                       VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                       VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
                       VK_IMAGE_CREATE_PROTECTED_BIT |
                       VK_IMAGE_CREATE_CORNER_SAMPLED_BIT_NV |
                       VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT |
                       VK_IMAGE_CREATE_FRAGMENT_DENSITY_MAP_OFFSET_BIT_EXT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((create_flags & (VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                        VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT)) &&
       pImageFormatInfo->type != VK_IMAGE_TYPE_3D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   bool ext_usage = (create_flags & (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                                     VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)) ==
                    (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                     VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
   if (!ext_usage) {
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
      if ((usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) &&
          !(feat & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                    VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
          !(feat & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
          !(feat & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT) &&
          !(feat & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage & VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR) &&
          !(feat & VK_FORMAT_FEATURE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(pImageFormatInfo->format);
   if (ycbcr_info && pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   enum pipe_format pfmt = vk_format_to_pipe_format(pImageFormatInfo->format);
   if ((create_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) &&
       !util_format_is_compressed(pfmt))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   VkSampleCountFlags sample_counts = VK_SAMPLE_COUNT_1_BIT;
   if (!ycbcr_info &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_2D &&
       pImageFormatInfo->tiling == VK_IMAGE_TILING_OPTIMAL &&
       !(create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       !(usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
       !util_format_is_compressed(pfmt) &&
       (feat & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT))) {
      sample_counts |= VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   }

   uint32_t max_dim = (pImageFormatInfo->type == VK_IMAGE_TYPE_3D) ? 2048u : 16384u;
   uint32_t max_mips = ycbcr_info ? 1u : ((pImageFormatInfo->type == VK_IMAGE_TYPE_3D) ? 12u : 15u);
   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = {
         max_dim,
         pImageFormatInfo->type == VK_IMAGE_TYPE_1D ? 1u : max_dim,
         pImageFormatInfo->type == VK_IMAGE_TYPE_3D ? 2048u : 1u,
      },
      .maxMipLevels = max_mips,
      .maxArrayLayers = pImageFormatInfo->type == VK_IMAGE_TYPE_3D ? 1u : 2048u,
      .sampleCounts = sample_counts,
      .maxResourceSize = UINT32_MAX,
   };
   const VkPhysicalDeviceImageViewImageFormatInfoEXT *iv_info =
      vk_find_struct_const(pImageFormatInfo->pNext, PHYSICAL_DEVICE_IMAGE_VIEW_IMAGE_FORMAT_INFO_EXT);
   const VkPhysicalDeviceExternalImageFormatInfo *ext_img_info =
      vk_find_struct_const(pImageFormatInfo->pNext, PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
   bool is_ahb_ext = false;
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
   if (ext_img_info &&
       ext_img_info->handleType ==
          VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) {
      VkResult ahb_res = vk_android_get_ahb_image_properties(
         physicalDevice, pImageFormatInfo, pImageFormatProperties);
      if (ahb_res != VK_SUCCESS)
         return ahb_res;
      is_ahb_ext = true;
   }
#endif
   vk_foreach_struct(stype, ext, pImageFormatProperties->pNext) {
      if (stype == VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES && !is_ahb_ext) {
         auto *efp = static_cast<VkExternalImageFormatProperties *>(ext);
         VkExternalMemoryFeatureFlags efeat = 0;
         VkExternalMemoryHandleTypeFlags ecompat = 0;
         if (ext_img_info &&
             (ext_img_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
              ext_img_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)) {
            efeat = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                    VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
            ecompat = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
         }
         efp->externalMemoryProperties = (VkExternalMemoryProperties){
            .externalMemoryFeatures = efeat,
            .exportFromImportedHandleTypes = ecompat,
            .compatibleHandleTypes = ecompat,
         };
      } else if (stype == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT) {
         auto *cp = static_cast<VkImageCompressionPropertiesEXT *>(ext);
         bool ubwc_ok = (tm == TILE6_3) &&
                        !(pdev->instance->debug_flags & ADVK_DEBUG_NOUBWC) &&
                        advk_format_supports_ubwc(pdev, pImageFormatInfo->format) &&
                        !(usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_HOST_TRANSFER_BIT));
         cp->imageCompressionFlags = ubwc_ok
            ? VK_IMAGE_COMPRESSION_DEFAULT_EXT
            : VK_IMAGE_COMPRESSION_DISABLED_EXT;
         cp->imageCompressionFixedRateFlags = VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
      } else if (stype == VK_STRUCTURE_TYPE_FILTER_CUBIC_IMAGE_VIEW_IMAGE_FORMAT_PROPERTIES_EXT) {
         auto *fc = static_cast<VkFilterCubicImageViewImageFormatPropertiesEXT *>(ext);
         bool cubic_ok = (feat & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT) != 0 &&
                         (!iv_info || iv_info->imageViewType == VK_IMAGE_VIEW_TYPE_2D ||
                          iv_info->imageViewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
         fc->filterCubic = cubic_ok;
         fc->filterCubicMinmax = cubic_ok;
      } else if (stype == VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES) {
         auto *yp = static_cast<VkSamplerYcbcrConversionImageFormatProperties *>(ext);
         yp->combinedImageSamplerDescriptorCount = ycbcr_info ? ycbcr_info->n_planes : 1u;
      } else if (stype == VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY) {
         auto *hq = static_cast<VkHostImageCopyDevicePerformanceQuery *>(ext);
         bool would_ubwc = (tm == TILE6_3) &&
                           !(pdev->instance->debug_flags & ADVK_DEBUG_NOUBWC) &&
                           advk_format_supports_ubwc(pdev, pImageFormatInfo->format) &&
                           !(usage & VK_IMAGE_USAGE_STORAGE_BIT);
         hq->optimalDeviceAccess = (tm == TILE6_3) ? VK_TRUE : VK_FALSE;
         hq->identicalMemoryLayout = (!would_ubwc) ? VK_TRUE : VK_FALSE;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   uint32_t *pPropertyCount,
   VkCooperativeMatrixPropertiesKHR *pProperties)
{
   (void)physicalDevice;
   struct advk_cmat_cfg {
      uint32_t M, N, K;
      VkComponentTypeKHR a, b, c, r;
      VkBool32 sat;
   };
   static const struct advk_cmat_cfg cfgs[] = {
      /* 8x8x8 (length = 1 scalar per lane in Wave64) */
      {  8,  8,  8, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_SINT8_KHR,   VK_COMPONENT_TYPE_SINT8_KHR,   VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_SINT8_KHR,   VK_COMPONENT_TYPE_SINT8_KHR,   VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_TRUE  },
      {  8,  8,  8, VK_COMPONENT_TYPE_UINT8_KHR,   VK_COMPONENT_TYPE_UINT8_KHR,   VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_UINT8_KHR,   VK_COMPONENT_TYPE_UINT8_KHR,   VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_TRUE  },
      {  8,  8,  8, VK_COMPONENT_TYPE_SINT16_KHR,  VK_COMPONENT_TYPE_SINT16_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_SINT16_KHR,  VK_COMPONENT_TYPE_SINT16_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_TRUE  },
      {  8,  8,  8, VK_COMPONENT_TYPE_UINT16_KHR,  VK_COMPONENT_TYPE_UINT16_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_UINT16_KHR,  VK_COMPONENT_TYPE_UINT16_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_TRUE  },
      {  8,  8,  8, VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_FALSE },
      {  8,  8,  8, VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_FALSE },
      /* 16x16x16 (length = 4 elements per lane in Wave64) */
      { 16, 16, 16, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_SINT8_KHR,   VK_COMPONENT_TYPE_SINT8_KHR,   VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_SINT8_KHR,   VK_COMPONENT_TYPE_SINT8_KHR,   VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_TRUE  },
      { 16, 16, 16, VK_COMPONENT_TYPE_UINT8_KHR,   VK_COMPONENT_TYPE_UINT8_KHR,   VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_UINT8_KHR,   VK_COMPONENT_TYPE_UINT8_KHR,   VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_TRUE  },
      { 16, 16, 16, VK_COMPONENT_TYPE_SINT16_KHR,  VK_COMPONENT_TYPE_SINT16_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_SINT16_KHR,  VK_COMPONENT_TYPE_SINT16_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_TRUE  },
      { 16, 16, 16, VK_COMPONENT_TYPE_UINT16_KHR,  VK_COMPONENT_TYPE_UINT16_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_UINT16_KHR,  VK_COMPONENT_TYPE_UINT16_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_TRUE  },
      { 16, 16, 16, VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  VK_FALSE },
      { 16, 16, 16, VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  VK_FALSE },
   };
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixPropertiesKHR, out,
                          pProperties, pPropertyCount);
   for (uint32_t i = 0; i < ARRAY_SIZE(cfgs); i++) {
      vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p) {
         p->MSize = cfgs[i].M;
         p->NSize = cfgs[i].N;
         p->KSize = cfgs[i].K;
         p->AType = cfgs[i].a;
         p->BType = cfgs[i].b;
         p->CType = cfgs[i].c;
         p->ResultType = cfgs[i].r;
         p->saturatingAccumulation = cfgs[i].sat;
         p->scope = VK_SCOPE_SUBGROUP_KHR;
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPhysicalDeviceCooperativeMatrixProperties2EXT(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceCooperativeMatrixInfo2EXT *pCooperativeMatrixInfo,
   uint32_t *pPropertyCount,
   VkCooperativeMatrixProperties2EXT *pProperties)
{
   (void)physicalDevice;
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixProperties2EXT, out,
                          pProperties, pPropertyCount);
   if (!pCooperativeMatrixInfo ||
       pCooperativeMatrixInfo->scope != VK_SCOPE_SUBGROUP_KHR)
      return vk_outarray_status(&out);
   if (pCooperativeMatrixInfo->subgroupSize != 0 &&
       pCooperativeMatrixInfo->subgroupSize != 64u)
      return vk_outarray_status(&out);

   bool sat = (pCooperativeMatrixInfo->flags &
               VK_COOPERATIVE_MATRIX_SATURATING_ACCUMULATION_BIT_EXT) != 0;

   struct advk_cmat2_cfg {
      VkComponentTypeKHR a, b, c, r;
      bool sat;
   };
   static const struct advk_cmat2_cfg cfgs[] = {
      { VK_COMPONENT_TYPE_FLOAT16_KHR,    VK_COMPONENT_TYPE_FLOAT16_KHR,    VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR, false },
      { VK_COMPONENT_TYPE_FLOAT16_KHR,    VK_COMPONENT_TYPE_FLOAT16_KHR,    VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, false },
      { VK_COMPONENT_TYPE_BFLOAT16_KHR,   VK_COMPONENT_TYPE_BFLOAT16_KHR,   VK_COMPONENT_TYPE_BFLOAT16_KHR,VK_COMPONENT_TYPE_BFLOAT16_KHR,false },
      { VK_COMPONENT_TYPE_BFLOAT16_KHR,   VK_COMPONENT_TYPE_BFLOAT16_KHR,   VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, false },
      { VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT,VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT,VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, false },
      { VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT,VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT,VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, false },
      { VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT,VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT,VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, false },
      { VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT,VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT,VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, false },
      { VK_COMPONENT_TYPE_FLOAT32_KHR,    VK_COMPONENT_TYPE_FLOAT32_KHR,    VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, false },
      { VK_COMPONENT_TYPE_SINT8_KHR,      VK_COMPONENT_TYPE_SINT8_KHR,      VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  false },
      { VK_COMPONENT_TYPE_SINT8_KHR,      VK_COMPONENT_TYPE_SINT8_KHR,      VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  true  },
      { VK_COMPONENT_TYPE_UINT8_KHR,      VK_COMPONENT_TYPE_UINT8_KHR,      VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  false },
      { VK_COMPONENT_TYPE_UINT8_KHR,      VK_COMPONENT_TYPE_UINT8_KHR,      VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  true  },
      { VK_COMPONENT_TYPE_SINT16_KHR,     VK_COMPONENT_TYPE_SINT16_KHR,     VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  false },
      { VK_COMPONENT_TYPE_SINT16_KHR,     VK_COMPONENT_TYPE_SINT16_KHR,     VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  true  },
      { VK_COMPONENT_TYPE_UINT16_KHR,     VK_COMPONENT_TYPE_UINT16_KHR,     VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  false },
      { VK_COMPONENT_TYPE_UINT16_KHR,     VK_COMPONENT_TYPE_UINT16_KHR,     VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  true  },
      { VK_COMPONENT_TYPE_SINT32_KHR,     VK_COMPONENT_TYPE_SINT32_KHR,     VK_COMPONENT_TYPE_SINT32_KHR,  VK_COMPONENT_TYPE_SINT32_KHR,  false },
      { VK_COMPONENT_TYPE_UINT32_KHR,     VK_COMPONENT_TYPE_UINT32_KHR,     VK_COMPONENT_TYPE_UINT32_KHR,  VK_COMPONENT_TYPE_UINT32_KHR,  false },
   };
   for (uint32_t i = 0; i < ARRAY_SIZE(cfgs); i++) {
      if (cfgs[i].sat != sat)
         continue;
      vk_outarray_append_typed(VkCooperativeMatrixProperties2EXT, &out, p) {
         p->MGranularity = 8;
         p->NGranularity = 8;
         p->KGranularity = 8;
         p->AType = cfgs[i].a;
         p->BType = cfgs[i].b;
         p->CType = cfgs[i].c;
         p->ResultType = cfgs[i].r;
      }
   }
   return vk_outarray_status(&out);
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
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
   if (pExternalBufferInfo->handleType ==
       VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) {
      vk_android_get_ahb_buffer_properties(physicalDevice,
                                           pExternalBufferInfo,
                                           pExternalBufferProperties);
      return;
   }
#endif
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

VKAPI_ATTR void VKAPI_CALL
advk_GetPhysicalDeviceMultisamplePropertiesEXT(
   VkPhysicalDevice physicalDevice,
   VkSampleCountFlagBits samples,
   VkMultisamplePropertiesEXT *pMultisampleProperties)
{
   if (samples == VK_SAMPLE_COUNT_1_BIT ||
       samples == VK_SAMPLE_COUNT_2_BIT ||
       samples == VK_SAMPLE_COUNT_4_BIT) {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){ 1, 1 };
   } else {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){ 0, 0 };
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_GetPhysicalDeviceFragmentShadingRatesKHR(
   VkPhysicalDevice physicalDevice,
   uint32_t *pFragmentShadingRateCount,
   VkPhysicalDeviceFragmentShadingRateKHR *pFragmentShadingRates)
{
   static const VkPhysicalDeviceFragmentShadingRateKHR rates[] = {
      { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, NULL,
        VK_SAMPLE_COUNT_1_BIT, { 4, 4 } },
      { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, NULL,
        VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT, { 4, 2 } },
      { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, NULL,
        VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT, { 2, 4 } },
      { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, NULL,
        VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, { 2, 2 } },
      { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, NULL,
        VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, { 2, 1 } },
      { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, NULL,
        VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT, { 1, 2 } },
      { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR, NULL,
        ~0u, { 1, 1 } },
   };
   VK_OUTARRAY_MAKE_TYPED(VkPhysicalDeviceFragmentShadingRateKHR, out,
                          pFragmentShadingRates, pFragmentShadingRateCount);
   for (uint32_t i = 0; i < ARRAY_SIZE(rates); i++) {
      vk_outarray_append_typed(VkPhysicalDeviceFragmentShadingRateKHR, &out, r) {
         *r = rates[i];
      }
   }
   return vk_outarray_status(&out);
}
