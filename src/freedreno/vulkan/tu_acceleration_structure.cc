/*
 * Copyright © 2021 Bas Nieuwenhuizen
 * Copyright © 2024 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "tu_acceleration_structure.h"

#include "util/u_hexdump.h"
#include "vk_acceleration_structure.h"

#include "bvh/tu_bvh_defines.h"
#include "tu_buffer.h"
#include "tu_cmd_buffer.h"
#include "tu_device.h"

static const uint32_t encode_spv[] = {
#include "bvh/encode.spv.h"
};

static const uint32_t compress_leaves_spv[] = {
#include "bvh/compress_leaves.spv.h"
};

static const uint32_t tlas_refit_spv[] = {
#include "bvh/tlas_refit.spv.h"
};

static const uint32_t header_spv[] = {
#include "bvh/header.spv.h"
};

static const uint32_t copy_spv[] = {
#include "bvh/copy.spv.h"
};

static const uint32_t omm_build_spv[] = {
#include "bvh/omm_build.spv.h"
};

static const uint32_t omm_header_spv[] = {
#include "bvh/omm_header.spv.h"
};

static const uint32_t omm_patch_leaves_spv[] = {
#include "bvh/omm_patch_leaves.spv.h"
};

static_assert(sizeof(struct tu_instance_descriptor) == AS_RECORD_SIZE);
static_assert(sizeof(struct tu_accel_struct_header) == AS_RECORD_SIZE);
static_assert(sizeof(struct tu_internal_node) == AS_NODE_SIZE);
static_assert(sizeof(struct tu_leaf_node) == AS_NODE_SIZE);
static_assert(offsetof(struct tu_accel_struct_header, self_ptr) == 80);
static_assert(sizeof(struct tu_omm_geom_info) % 8 == 0);

static VkResult
get_pipeline_spv(struct tu_device *device,
                 const char *name, const uint32_t *spv, uint32_t spv_size,
                 unsigned push_constant_size,
                 VkPipeline *pipeline, VkPipelineLayout *layout)
{
   size_t key_size = strlen(name);

   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = push_constant_size,
   };

   VkResult result = vk_meta_get_pipeline_layout(&device->vk,
                                                 &device->meta, NULL,
                                                 &pc_range, name, key_size,
                                                 layout);

   if (result != VK_SUCCESS)
      return result;

   VkPipeline pipeline_from_cache = vk_meta_lookup_pipeline(&device->meta, name, key_size);
   if (pipeline_from_cache != VK_NULL_HANDLE) {
      *pipeline = pipeline_from_cache;
      return VK_SUCCESS;
   }

   VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .pNext = NULL,
      .flags = 0,
      .codeSize = spv_size,
      .pCode = spv,
   };

   VkPipelineShaderStageCreateInfo shader_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &module_info,
      .flags = 0,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .pName = "main",
      .pSpecializationInfo = NULL,
   };

   VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = 0,
      .stage = shader_stage,
      .layout = *layout,
   };

   return vk_meta_create_compute_pipeline(&device->vk, &device->meta, &pipeline_info,
                                          name, key_size, pipeline);
}

struct bvh_layout {
   uint64_t bvh_offset;
   uint64_t size;
};

static void
get_bvh_layout(VkGeometryTypeKHR geometry_type,
               uint32_t leaf_count,
               struct bvh_layout *layout)
{
   uint32_t internal_count = MAX2(leaf_count, 2) - 1;

   uint64_t offset = sizeof(struct tu_accel_struct_header);

   /* Instance descriptors, one per instance. */
   if (geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
      offset += leaf_count * sizeof(struct tu_instance_descriptor);
   }

   /* Parent links, which have to go directly before bvh_offset as we index
    * them using negative offsets from there.
    */
   offset += (internal_count + leaf_count) * sizeof(uint32_t);

   /* The BVH and hence bvh_offset needs 64 byte alignment for RT nodes. */
   offset = align64(offset, 64);
   layout->bvh_offset = offset;

   offset += internal_count * sizeof(struct tu_internal_node) +
      leaf_count * sizeof(struct tu_leaf_node);

   layout->size = offset;
}

static VkDeviceSize
get_bvh_size(VkDevice device,
             const struct vk_acceleration_structure_build_state *state)
{
   struct bvh_layout layout;
   get_bvh_layout(vk_get_as_geometry_type(state->build_info),
                  state->leaf_node_count, &layout);
   return layout.size;
}

static void
tu_get_build_config(VkDevice device,
                    struct vk_acceleration_structure_build_state *state)
{
}

static void
tu_init_scratch(VkCommandBuffer commandBuffer,
                const struct vk_acceleration_structure_build_state *states,
                uint32_t build_count)
{
   for (uint32_t i = 0; i < build_count; ++i) {
      const struct vk_acceleration_structure_build_state *state = &states[i];

      struct vk_ir_header header = VK_IR_HEADER_INIT;
      tu_write_buffer_cp(commandBuffer, state->build_info->scratchData.deviceAddress + state->scratch.header_offset,
                         &header, sizeof(header));
   }

   tu_flush_buffer_write_cp(commandBuffer);

   VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = 0,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   vk_common_CmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, /* dependencyFlags */
                                1, &barrier, 0, NULL, 0, NULL);
}

static void
tu_encode(VkCommandBuffer commandBuffer,
          struct vk_device *vk_device,
          struct vk_meta_device *meta,
          const struct vk_acceleration_structure_build_args *args,
          struct vk_acceleration_structure_build_state *states,
          uint32_t build_count, bool flushed_compute_after_init_scratch)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmdbuf, commandBuffer);
   struct tu_device *device = cmdbuf->device;
   VkResult result;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   /* Insert barrier so that build data gets reflected properly for encode pass */
   vk_bvh_build_barrier_compute_to_compute(commandBuffer, true);

   result = get_pipeline_spv(device, "encode", encode_spv, sizeof(encode_spv), sizeof(encode_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmdbuf->vk, result);
      return;
   }

   tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   bool has_compaction = false;
   bool has_omm = false;
   bool has_compress = false;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];

      if (state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)
         has_compaction = true;

      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
      VkGeometryTypeKHR geometry_type = vk_get_as_geometry_type(state->build_info);

      if (geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
         for (uint32_t g = 0; g < state->build_info->geometryCount; g++) {
            const VkAccelerationStructureGeometryKHR *geom =
               state->build_info->pGeometries ? &state->build_info->pGeometries[g]
                                              : state->build_info->ppGeometries[g];
            if (vk_find_struct_const(geom->geometry.triangles.pNext,
                                     ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_KHR)) {
               has_omm = true;
               break;
            }
         }
      }

      uint64_t intermediate_header_addr = state->build_info->scratchData.deviceAddress + state->scratch.header_offset;
      uint64_t intermediate_bvh_addr = state->build_info->scratchData.deviceAddress + state->scratch.ir_offset;

      struct bvh_layout bvh_layout;
      get_bvh_layout(geometry_type, state->leaf_node_count, &bvh_layout);

      /* Compressed 2/3/4-triangle leaves trigger rb 2 GPU hangchecks on A830
       * (reproduced in Cyberpunk 2077 DXR 1.2); keep opt-in until fixed.
       */
      static int compress_env = -1;
      if (compress_env < 0)
         compress_env = debug_get_bool_option("TU_COMPRESS_LEAVES", false) ? 1 : 0;

      bool state_has_omm = false;
      if (geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
         for (uint32_t g = 0; g < state->build_info->geometryCount; g++) {
            const VkAccelerationStructureGeometryKHR *geom =
               state->build_info->pGeometries ? &state->build_info->pGeometries[g]
                                              : state->build_info->ppGeometries[g];
            if (vk_find_struct_const(geom->geometry.triangles.pNext,
                                     ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_KHR)) {
               state_has_omm = true;
               break;
            }
         }
      }

      bool compress_leaves =
         compress_env != 0 &&
         geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
         !state_has_omm &&
         !(state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR) &&
         state->build_info->geometryCount <= 256 &&
         state->leaf_node_count < (1u << 24);

      const struct encode_args args = {
         .intermediate_bvh = intermediate_bvh_addr,
         .output_bvh = vk_acceleration_structure_get_va(dst) + bvh_layout.bvh_offset,
         .header = intermediate_header_addr,
         .output_bvh_offset = bvh_layout.bvh_offset,
         .leaf_node_count = state->leaf_node_count,
         .geometry_type = geometry_type,
         .compress_leaves = compress_leaves ? 1u : 0u,
         .pad = 0u,
      };
      if (compress_leaves)
         has_compress = true;
      vk_common_CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);

      tu_dispatch_unaligned_indirect(commandBuffer,
                                     intermediate_header_addr + offsetof(struct vk_ir_header, ir_internal_node_count));
   }

   if (has_compaction || has_omm || has_compress) {
      static const VkMemoryBarrier mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      };

      vk_common_CmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
   }

   if (has_compress) {
      result = get_pipeline_spv(device, "compress_leaves", compress_leaves_spv,
                                sizeof(compress_leaves_spv), sizeof(tu_compress_leaves_args),
                                &pipeline, &layout);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmdbuf->vk, result);
         return;
      }

      tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

      static int compress_env2 = -1;
      if (compress_env2 < 0)
         compress_env2 = debug_get_bool_option("TU_COMPRESS_LEAVES", false) ? 1 : 0;

      for (uint32_t i = 0; i < build_count; i++) {
         const struct vk_acceleration_structure_build_state *state = &states[i];
         VkGeometryTypeKHR geometry_type = vk_get_as_geometry_type(state->build_info);
         if (!compress_env2 || geometry_type != VK_GEOMETRY_TYPE_TRIANGLES_KHR)
            continue;
         if ((state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR) ||
             state->build_info->geometryCount > 256 ||
             state->leaf_node_count >= (1u << 24))
            continue;
         bool state_has_omm = false;
         for (uint32_t g = 0; g < state->build_info->geometryCount; g++) {
            const VkAccelerationStructureGeometryKHR *geom =
               state->build_info->pGeometries ? &state->build_info->pGeometries[g]
                                              : state->build_info->ppGeometries[g];
            if (vk_find_struct_const(geom->geometry.triangles.pNext,
                                     ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_KHR)) {
               state_has_omm = true;
               break;
            }
         }
         if (state_has_omm)
            continue;

         VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
         struct bvh_layout bvh_layout;
         get_bvh_layout(geometry_type, state->leaf_node_count, &bvh_layout);

         const struct tu_compress_leaves_args cargs = {
            .output_bvh = vk_acceleration_structure_get_va(dst) + bvh_layout.bvh_offset,
            .ir_header = state->build_info->scratchData.deviceAddress + state->scratch.header_offset,
         };
         vk_common_CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cargs), &cargs);

         uint32_t max_nodes = (MAX2(state->leaf_node_count, 2) - 1) + state->leaf_node_count;
         vk_common_CmdDispatch(commandBuffer, DIV_ROUND_UP(max_nodes, 64), 1, 1);
      }

      static const VkMemoryBarrier cmb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      };
      vk_common_CmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cmb, 0, NULL, 0, NULL);
   }

   if (has_omm) {
      result = get_pipeline_spv(device, "omm_patch_leaves", omm_patch_leaves_spv,
                                sizeof(omm_patch_leaves_spv), sizeof(tu_omm_patch_args),
                                &pipeline, &layout);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmdbuf->vk, result);
         return;
      }

      tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

      for (uint32_t i = 0; i < build_count; i++) {
         const struct vk_acceleration_structure_build_state *state = &states[i];
         if (vk_get_as_geometry_type(state->build_info) != VK_GEOMETRY_TYPE_TRIANGLES_KHR)
            continue;

         uint32_t geom_count = state->build_info->geometryCount;
         if (!geom_count)
            continue;

         bool state_has_omm = false;
         for (uint32_t g = 0; g < geom_count; g++) {
            const VkAccelerationStructureGeometryKHR *geom =
               state->build_info->pGeometries ? &state->build_info->pGeometries[g]
                                              : state->build_info->ppGeometries[g];
            if (vk_find_struct_const(geom->geometry.triangles.pNext,
                                     ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_KHR)) {
               state_has_omm = true;
               break;
            }
         }
         if (!state_has_omm)
            continue;

         struct tu_cs_memory mem;
         result = tu_cs_alloc(&cmdbuf->sub_cs,
                              geom_count * (sizeof(struct tu_omm_geom_info) / 8),
                              2, &mem);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmdbuf->vk, result);
            return;
         }

         struct tu_omm_geom_info *gi = reinterpret_cast<struct tu_omm_geom_info *>(mem.map);
         for (uint32_t g = 0; g < geom_count; g++) {
            const VkAccelerationStructureGeometryKHR *geom =
               state->build_info->pGeometries ? &state->build_info->pGeometries[g]
                                              : state->build_info->ppGeometries[g];
            const VkAccelerationStructureTrianglesOpacityMicromapKHR *omm =
               vk_find_struct_const(geom->geometry.triangles.pNext,
                                    ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_KHR);
            memset(&gi[g], 0, sizeof(gi[g]));
            if (omm) {
               VK_FROM_HANDLE(vk_acceleration_structure, omm_as, omm->micromap);
               gi[g].omm_va = omm_as ? vk_acceleration_structure_get_va(omm_as) : 0;
               gi[g].index_buffer = omm->indexBuffer;
               gi[g].index_stride = omm->indexStride;
               gi[g].index_type = omm->indexType;
               gi[g].base_triangle = omm->baseTriangle;
               gi[g].has_omm = 1u;
            }
         }

         VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
         struct bvh_layout bvh_layout;
         get_bvh_layout(VK_GEOMETRY_TYPE_TRIANGLES_KHR, state->leaf_node_count, &bvh_layout);

         const struct tu_omm_patch_args pargs = {
            .output_bvh = vk_acceleration_structure_get_va(dst) + bvh_layout.bvh_offset,
            .dst_header = vk_acceleration_structure_get_va(dst),
            .ir_header = state->build_info->scratchData.deviceAddress + state->scratch.header_offset,
            .omm_geoms = mem.iova,
            .geom_count = geom_count,
         };
         vk_common_CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pargs), &pargs);

         uint32_t max_nodes = (MAX2(state->leaf_node_count, 2) - 1) + state->leaf_node_count;
         vk_common_CmdDispatch(commandBuffer, DIV_ROUND_UP(max_nodes, 64), 1, 1);
      }
   }

   if (has_compaction) {
      result =
         get_pipeline_spv(device, "header", header_spv, sizeof(header_spv), sizeof(header_args), &pipeline, &layout);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmdbuf->vk, result);
         return;
      }

      tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   }

   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];

      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
      VkGeometryTypeKHR geometry_type = vk_get_as_geometry_type(state->build_info);

      struct bvh_layout bvh_layout;
      get_bvh_layout(geometry_type, state->leaf_node_count, &bvh_layout);

      uint64_t intermediate_header_addr = state->build_info->scratchData.deviceAddress + state->scratch.header_offset;
      VkDeviceAddress header_addr = vk_acceleration_structure_get_va(dst);

      size_t base = offsetof(struct tu_accel_struct_header, copy_dispatch_size);

      uint32_t instance_count = geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR ? state->leaf_node_count : 0;

      if (state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR) {
         base = offsetof(struct tu_accel_struct_header, instance_count);

         struct header_args args = {
            .src = intermediate_header_addr,
            .dst = vk_acceleration_structure_get_va(dst),
            .bvh_offset = bvh_layout.bvh_offset,
            .instance_count = instance_count,
         };

         vk_common_CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);

         vk_common_CmdDispatch(commandBuffer, 1, 1, 1);
      }

      struct tu_accel_struct_header header = {};

      header.instance_count = instance_count;
      header.self_ptr = header_addr;
      header.compacted_size = bvh_layout.size;

      header.copy_dispatch_size[0] = DIV_ROUND_UP(header.compacted_size, 16 * 128);
      header.copy_dispatch_size[1] = 1;
      header.copy_dispatch_size[2] = 1;

      header.serialization_size = header.compacted_size + sizeof(struct vk_accel_struct_serialization_header) +
                                  sizeof(uint64_t) * header.instance_count;

      header.size = header.serialization_size - sizeof(struct vk_accel_struct_serialization_header) -
                    sizeof(uint64_t) * header.instance_count;

      struct tu_cs *cs = &cmdbuf->cs;

      size_t header_size = sizeof(struct tu_accel_struct_header) - base;
      assert(base % sizeof(uint32_t) == 0);
      assert(header_size % sizeof(uint32_t) == 0);
      uint32_t *header_ptr = reinterpret_cast<uint32_t *>(reinterpret_cast<char *>(&header) + base);

      tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + header_size / sizeof(uint32_t));
      tu_cs_emit_qw(cs, header_addr + base);
      tu_cs_emit_array(cs, header_ptr, header_size / sizeof(uint32_t));
   }
}

const struct vk_acceleration_structure_build_ops tu_as_build_ops = {
   .get_build_config = tu_get_build_config,
   .get_as_size = get_bvh_size,
   .init_scratch = tu_init_scratch,
   .encode = tu_encode,
};


static void
get_omm_build_layout(const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
                     uint32_t *out_tri_count,
                     uint32_t *out_desc_offset,
                     uint32_t *out_data_base_offset,
                     VkDeviceSize *out_size,
                     VkDeviceSize *out_scratch_size)
{
   uint64_t total_triangles = 0;
   uint64_t max_data_bytes = 0;

   for (uint32_t i = 0; i < pBuildInfo->geometryCount; i++) {
      const VkAccelerationStructureGeometryKHR *geom =
         pBuildInfo->pGeometries ? &pBuildInfo->pGeometries[i] : pBuildInfo->ppGeometries[i];
      if (geom->geometryType != VK_GEOMETRY_TYPE_MICROMAP_KHR)
         continue;

      const VkAccelerationStructureGeometryMicromapDataKHR *mm =
         vk_find_struct_const(geom->pNext, ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR);
      if (!mm)
         continue;

      for (uint32_t u = 0; u < mm->usageCountsCount; u++) {
         const VkMicromapUsageKHR *usage =
            mm->ppUsageCounts ? mm->ppUsageCounts[u] : &mm->pUsageCounts[u];
         uint32_t bits_per_micro = (usage->format == VK_OPACITY_MICROMAP_FORMAT_4_STATE_KHR) ? 2u : 1u;
         uint32_t level = MIN2(usage->subdivisionLevel, TU_OMM_MAX_SUBDIV_LEVEL);
         uint32_t total_bits = bits_per_micro << (2u * level);
         uint32_t raw_bytes = MAX2(1u, DIV_ROUND_UP(total_bits, 8u));
         uint32_t aligned_bytes = ALIGN_POT(raw_bytes, 4u);
         total_triangles += usage->count;
         max_data_bytes += (uint64_t)usage->count * aligned_bytes;
      }
   }

   uint32_t desc_offset = sizeof(struct tu_accel_struct_header);
   uint64_t data_base = align64(desc_offset + total_triangles * sizeof(struct tu_omm_desc), 16);
   uint64_t total_size = align64(data_base + max_data_bytes, 16);

   if (out_tri_count)
      *out_tri_count = (uint32_t)total_triangles;
   if (out_desc_offset)
      *out_desc_offset = desc_offset;
   if (out_data_base_offset)
      *out_data_base_offset = (uint32_t)data_base;
   if (out_size)
      *out_size = total_size;
   if (out_scratch_size)
      *out_scratch_size = 64;
}

static void
tu_build_opacity_micromap_cmd(VkCommandBuffer commandBuffer,
                              struct tu_cmd_buffer *cmd,
                              const VkAccelerationStructureBuildGeometryInfoKHR *info)
{
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dstAccelerationStructure);
   VkDeviceAddress dst_addr = vk_acceleration_structure_get_va(dst);

   uint32_t total_triangles = 0;
   uint32_t desc_offset = 0;
   uint32_t data_base_offset = 0;
   get_omm_build_layout(info, &total_triangles, &desc_offset, &data_base_offset, NULL, NULL);

   if (total_triangles == 0) {
      struct tu_accel_struct_header hdr = {};
      hdr.compacted_size = data_base_offset;
      hdr.size = data_base_offset;
      hdr.serialization_size = sizeof(struct vk_accel_struct_serialization_header) + data_base_offset;
      hdr.copy_dispatch_size[0] = DIV_ROUND_UP(data_base_offset, 16 * 128);
      hdr.copy_dispatch_size[1] = 1;
      hdr.copy_dispatch_size[2] = 1;
      hdr.instance_count = 0;
      hdr.self_ptr = dst_addr;
      hdr.padding[0] = TU_AS_MAGIC_OMM;
      hdr.padding[1] = 0;
      tu_write_buffer_cp(commandBuffer, dst_addr, &hdr, sizeof(hdr));
      tu_flush_buffer_write_cp(commandBuffer);
      return;
   }

   VkDeviceAddress scratch_addr = info->scratchData.deviceAddress;
   uint32_t zero_words[4] = {};
   tu_write_buffer_cp(commandBuffer, scratch_addr, zero_words, sizeof(zero_words));
   tu_flush_buffer_write_cp(commandBuffer);

   VkMemoryBarrier init_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = 0,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   vk_common_CmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                1, &init_barrier, 0, NULL, 0, NULL);

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result = get_pipeline_spv(cmd->device, "omm_build", omm_build_spv,
                                      sizeof(omm_build_spv), sizeof(tu_omm_build_args),
                                      &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   uint32_t cur_desc_offset = desc_offset;
   for (uint32_t g = 0; g < info->geometryCount; g++) {
      const VkAccelerationStructureGeometryKHR *geom =
         info->pGeometries ? &info->pGeometries[g] : info->ppGeometries[g];
      if (geom->geometryType != VK_GEOMETRY_TYPE_MICROMAP_KHR)
         continue;

      const VkAccelerationStructureGeometryMicromapDataKHR *mm =
         vk_find_struct_const(geom->pNext, ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR);
      if (!mm)
         continue;

      uint32_t geom_tris = 0;
      for (uint32_t u = 0; u < mm->usageCountsCount; u++) {
         const VkMicromapUsageKHR *usage =
            mm->ppUsageCounts ? mm->ppUsageCounts[u] : &mm->pUsageCounts[u];
         geom_tris += usage->count;
      }
      if (!geom_tris)
         continue;

      const struct tu_omm_build_args bargs = {
         .dst_header = dst_addr,
         .src_triangles = mm->triangleArray,
         .src_data = mm->data,
         .scratch_addr = scratch_addr,
         .triangle_count = geom_tris,
         .triangle_stride = mm->triangleArrayStride ? (uint32_t)mm->triangleArrayStride : 8u,
         .desc_offset = cur_desc_offset,
         .data_base_offset = data_base_offset,
      };
      vk_common_CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bargs), &bargs);
      vk_common_CmdDispatch(commandBuffer, DIV_ROUND_UP(geom_tris, 64), 1, 1);

      cur_desc_offset += geom_tris * sizeof(struct tu_omm_desc);
   }

   static const VkMemoryBarrier mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   vk_common_CmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                1, &mb, 0, NULL, 0, NULL);

   result = get_pipeline_spv(cmd->device, "omm_header", omm_header_spv,
                             sizeof(omm_header_spv), sizeof(tu_omm_header_args),
                             &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   const struct tu_omm_header_args hargs = {
      .dst_header = dst_addr,
      .scratch_addr = scratch_addr,
      .triangle_count = total_triangles,
      .data_base_offset = data_base_offset,
   };
   vk_common_CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hargs), &hargs);
   vk_common_CmdDispatch(commandBuffer, 1, 1, 1);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdBuildAccelerationStructuresKHR(VkCommandBuffer commandBuffer, uint32_t infoCount,
                                     const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
                                     const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_device *device = cmd->device;
   struct tu_saved_compute_state state;

   tu_save_compute_state(cmd, &state);

   uint32_t omm_count = 0;
   for (uint32_t i = 0; i < infoCount; i++) {
      if (pInfos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR)
         omm_count++;
   }

   /* Fast 1-workgroup in-place TLAS AABB refit on MODE_UPDATE (keeps PLOC topology!). */
   static int refit_env = -1;
   if (refit_env < 0)
      refit_env = debug_get_bool_option("TU_NO_TLAS_REFIT", false) ? 0 : 1;
   if (refit_env != 0 && omm_count == 0 && infoCount == 1 &&
       pInfos[0].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
       pInfos[0].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR &&
       pInfos[0].srcAccelerationStructure == pInfos[0].dstAccelerationStructure &&
       pInfos[0].geometryCount == 1 &&
       ppBuildRangeInfos[0][0].primitiveCount > 0 &&
       ppBuildRangeInfos[0][0].primitiveCount <= 512) {
      const VkAccelerationStructureGeometryKHR *g =
         pInfos[0].pGeometries ? &pInfos[0].pGeometries[0] : pInfos[0].ppGeometries[0];
      if (g->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR && !g->geometry.instances.arrayOfPointers) {
         VkPipeline rpipe = VK_NULL_HANDLE;
         VkPipelineLayout rlayout = VK_NULL_HANDLE;
         VkResult rres = get_pipeline_spv(device, "tlas_refit", tlas_refit_spv,
                                          sizeof(tlas_refit_spv), sizeof(tu_tlas_refit_args),
                                          &rpipe, &rlayout);
         if (rres == VK_SUCCESS) {
            VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfos[0].dstAccelerationStructure);
            uint32_t count = ppBuildRangeInfos[0][0].primitiveCount;
            struct bvh_layout layout;
            get_bvh_layout(VK_GEOMETRY_TYPE_INSTANCES_KHR, count, &layout);
            uint32_t max_nodes = (MAX2(count, 2u) - 1u) + count;
            tu_tlas_refit_args rargs = {
               .output_bvh = vk_acceleration_structure_get_va(dst) + layout.bvh_offset,
               .instances_addr = g->geometry.instances.data.deviceAddress + ppBuildRangeInfos[0][0].primitiveOffset,
               .output_bvh_offset = (uint32_t)layout.bvh_offset,
               .instance_count = count,
               .instance_stride = (uint32_t)sizeof(VkAccelerationStructureInstanceKHR),
               .max_nodes = max_nodes,
            };
            tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, rpipe);
            vk_common_CmdPushConstants(commandBuffer, rlayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rargs), &rargs);
            vk_common_CmdDispatch(commandBuffer, 1, 1, 1);
            tu_restore_compute_state(cmd, &state);
            return;
         }
      }
   }

   if (omm_count > 0) {
      for (uint32_t i = 0; i < infoCount; i++) {
         if (pInfos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR)
            tu_build_opacity_micromap_cmd(commandBuffer, cmd, &pInfos[i]);
      }

      if (omm_count < infoCount) {
         uint32_t bvh_count = infoCount - omm_count;
         STACK_ARRAY(VkAccelerationStructureBuildGeometryInfoKHR, bvh_infos, bvh_count);
         STACK_ARRAY(const VkAccelerationStructureBuildRangeInfoKHR *, bvh_ranges, bvh_count);
         uint32_t idx = 0;
         for (uint32_t i = 0; i < infoCount; i++) {
            if (pInfos[i].type != VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR) {
               bvh_infos[idx] = pInfos[i];
               bvh_ranges[idx] = ppBuildRangeInfos[i];
               idx++;
            }
         }

         struct vk_acceleration_structure_build_args args = {
            .subgroup_size = device->physical_device->info->threadsize_base *
                             (device->physical_device->expose_double_threadsize ? 2 : 1),
            .bvh_bounds_offset = offsetof(tu_accel_struct_header, aabb),
            .morton_sort_workgroup_size = 512,
            .morton_sort_kvs_per_thread = 2,
            .emit_markers = false,
         };

         vk_cmd_build_acceleration_structures(commandBuffer,
                                              &device->vk,
                                              &device->meta,
                                              bvh_count,
                                              bvh_infos,
                                              bvh_ranges,
                                              &args);
         STACK_ARRAY_FINISH(bvh_ranges);
         STACK_ARRAY_FINISH(bvh_infos);
      }
   } else {
      struct vk_acceleration_structure_build_args args = {
         .subgroup_size = device->physical_device->info->threadsize_base *
                          (device->physical_device->expose_double_threadsize ? 2 : 1),
         .bvh_bounds_offset = offsetof(tu_accel_struct_header, aabb),
         .morton_sort_workgroup_size = 512,
         .morton_sort_kvs_per_thread = 2,
         .emit_markers = false,
      };

      vk_cmd_build_acceleration_structures(commandBuffer,
                                           &device->vk,
                                           &device->meta,
                                           infoCount,
                                           pInfos,
                                           ppBuildRangeInfos,
                                           &args);
   }

   tu_restore_compute_state(cmd, &state);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdCopyAccelerationStructureKHR(VkCommandBuffer commandBuffer, const VkCopyAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);
   struct tu_saved_compute_state state;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result =
      get_pipeline_spv(cmd->device, "copy", copy_spv, sizeof(copy_spv),
                    sizeof(copy_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_save_compute_state(cmd, &state);

   tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   struct copy_args consts = {
      .src_addr = vk_acceleration_structure_get_va(src),
      .dst_addr = vk_acceleration_structure_get_va(dst),
      .mode = TU_COPY_MODE_COPY,
   };

   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(consts),
                              &consts);

   const VkDispatchIndirect2InfoKHR dispatch_info = {
      .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
      .addressRange = {
         .address = consts.src_addr + offsetof(struct tu_accel_struct_header, copy_dispatch_size),
         .size = sizeof(uint32_t) * 3,
      },
   };
   TU_CALLX(cmd->device, tu_CmdDispatchIndirect2KHR)(commandBuffer, &dispatch_info);

   tu_restore_compute_state(cmd, &state);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdCopyMemoryToAccelerationStructureKHR(VkCommandBuffer commandBuffer,
                                           const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);
   struct tu_saved_compute_state state;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result =
      get_pipeline_spv(cmd->device, "copy", copy_spv, sizeof(copy_spv),
                    sizeof(copy_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_save_compute_state(cmd, &state);

   tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   const struct copy_args consts = {
      .src_addr = pInfo->src.deviceAddress,
      .dst_addr = vk_acceleration_structure_get_va(dst),
      .mode = TU_COPY_MODE_DESERIALIZE,
   };

   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(consts),
                              &consts);

   vk_common_CmdDispatch(commandBuffer, 256, 1, 1);

   tu_restore_compute_state(cmd, &state);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdCopyAccelerationStructureToMemoryKHR(VkCommandBuffer commandBuffer,
                                           const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   struct tu_saved_compute_state state;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result =
      get_pipeline_spv(cmd->device, "copy", copy_spv, sizeof(copy_spv),
                    sizeof(copy_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_save_compute_state(cmd, &state);

   tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   const struct copy_args consts = {
      .src_addr = vk_acceleration_structure_get_va(src),
      .dst_addr = pInfo->dst.deviceAddress,
      .mode = TU_COPY_MODE_SERIALIZE,
   };

   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(consts),
                              &consts);

   const VkDispatchIndirect2InfoKHR dispatch_info = {
      .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
      .addressRange = {
         .address = consts.src_addr + offsetof(struct tu_accel_struct_header, copy_dispatch_size),
         .size = sizeof(uint32_t) * 3,
      },
   };
   TU_CALLX(cmd->device, tu_CmdDispatchIndirect2KHR)(commandBuffer, &dispatch_info);

   tu_restore_compute_state(cmd, &state);

   /* Set the header of the serialized data. */
   uint32_t header_data[2 * VK_UUID_SIZE / 4];
   memcpy(header_data, cmd->device->physical_device->driver_uuid, VK_UUID_SIZE);
   memcpy(header_data + VK_UUID_SIZE / 4, cmd->device->physical_device->cache_uuid, VK_UUID_SIZE);

   struct tu_cs *cs = &cmd->cs;

   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + ARRAY_SIZE(header_data));
   tu_cs_emit_qw(cs, pInfo->dst.deviceAddress);
   tu_cs_emit_array(cs, header_data, ARRAY_SIZE(header_data));
}

VKAPI_ATTR void VKAPI_CALL
tu_GetAccelerationStructureBuildSizesKHR(VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
                                         const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
                                         const uint32_t *pMaxPrimitiveCounts,
                                         VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo)
{
   VK_FROM_HANDLE(tu_device, device, _device);

   if (pBuildInfo->type == VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR) {
      VkDeviceSize as_size = 0, scratch_size = 0;
      get_omm_build_layout(pBuildInfo, NULL, NULL, NULL, &as_size, &scratch_size);
      pSizeInfo->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
      pSizeInfo->accelerationStructureSize = as_size;
      pSizeInfo->buildScratchSize = scratch_size;
      pSizeInfo->updateScratchSize = scratch_size;
      return;
   }

   struct vk_acceleration_structure_build_args args = {
      .subgroup_size = device->physical_device->info->threadsize_base *
                       (device->physical_device->expose_double_threadsize ? 2 : 1),
      .morton_sort_workgroup_size = 512,
      .morton_sort_kvs_per_thread = 2,
   };

   vk_get_as_build_sizes(_device, buildType, pBuildInfo, pMaxPrimitiveCounts,
                         pSizeInfo, &args);
}

VKAPI_ATTR void VKAPI_CALL
tu_GetDeviceAccelerationStructureCompatibilityKHR(VkDevice _device,
                                                  const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
                                                  VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   bool compat =
      memcmp(pVersionInfo->pVersionData, device->physical_device->driver_uuid, VK_UUID_SIZE) == 0 &&
      memcmp(pVersionInfo->pVersionData + VK_UUID_SIZE, device->physical_device->cache_uuid, VK_UUID_SIZE) == 0;
   *pCompatibility = compat ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
                            : VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}

VkResult
tu_init_null_accel_struct(struct tu_device *device)
{
   VkResult result = tu_bo_init_new(device, NULL,
                                    &device->null_accel_struct_bo,
                                    sizeof(tu_accel_struct_header) +
                                    sizeof(tu_internal_node),
                                    TU_BO_ALLOC_NO_FLAGS, "null AS");
   if (result != VK_SUCCESS) {
      return result;
   }

   result = tu_bo_map(device, device->null_accel_struct_bo, NULL);
   if (result != VK_SUCCESS) {
      tu_bo_finish(device, device->null_accel_struct_bo);
      return result;
   }

   struct tu_accel_struct_header header = {
      .bvh_ptr = device->null_accel_struct_bo->iova +
         sizeof(tu_accel_struct_header),
      .self_ptr = device->null_accel_struct_bo->iova,
   };

   struct tu_internal_node node = {
      .child_count = 0,
      .type_flags = 0,
   };

   for (unsigned i = 0; i < 8; i++) {
      node.mantissas[i][0][0] = 0xff;
      node.mantissas[i][0][1] = 0xff;
      node.mantissas[i][0][2] = 0xff;
   }

   memcpy(device->null_accel_struct_bo->map, &header, sizeof(header));
   memcpy(static_cast<char *>(device->null_accel_struct_bo->map) + sizeof(header),
          &node, sizeof(node));
   return VK_SUCCESS;
}

struct tu_node {
   uint32_t data[16];
};

static void
dump_leaf(struct tu_leaf_node *node)
{
   unsigned ntris = ((node->type_flags >> 28) & 3u) + 1u;
   if (ntris > 1u) {
      fprintf(stderr, "\tcompressed %u-tri leaf base_id=0x%x flags=0x%x\n",
              ntris, node->id, node->type_flags);
      return;
   }
   fprintf(stderr, "\tID: %d\n", node->id);
   fprintf(stderr, "\tgeometry ID: %d\n", node->geometry_id);
   bool aabb = node->type_flags & TU_NODE_TYPE_AABB;
   for (unsigned i = 0; i < (aabb ? 2 : 3); i++) {
      fprintf(stderr, "\t(");
      for (unsigned j = 0; j < 3; j++) {
         if (j != 0)
            fprintf(stderr, ", ");
         fprintf(stderr, "%f", node->coords[i][j]);
      }
      fprintf(stderr, ")\n");
   }
}

static void
dump_internal(struct tu_internal_node *node, uint32_t *max_child)
{
   *max_child = MAX2(*max_child, node->id + node->child_count);
   float base[3];
   unsigned exponents[3];
   for (unsigned i = 0; i < 3; i++) {
      base[i] = uif(node->bases[i] << 16);
      exponents[i] = node->exponents[i] - 134;
   }

   for (unsigned i = 0; i < node->child_count; i++) {
      fprintf(stderr, "\tchild %d\n", node->id + i);
      for (unsigned vert = 0; vert < 2; vert++) {
         fprintf(stderr, "\t\t(");
         for (unsigned coord = 0; coord < 3; coord++) {
            unsigned mantissa = node->mantissas[i][vert][coord];
            if (coord != 0)
               fprintf(stderr, ", ");
            fprintf(stderr, "%f", base[coord] + ldexp(static_cast<float>(mantissa),
                                                      exponents[coord]));
         }
         fprintf(stderr, ")\n");
      }
   }
}

static void
dump_as(struct vk_acceleration_structure *as)
{
   VK_FROM_HANDLE(tu_buffer, buf, vk_buffer_to_handle(as->buffer));

   struct tu_accel_struct_header *hdr =
      reinterpret_cast<struct tu_accel_struct_header *>(static_cast<char *>(buf->bo->map) + as->offset);

   fprintf(stderr, "dumping AS at %" PRIx64 "\n",
           vk_buffer_address(&buf->vk, as->offset));
   u_hexdump(stderr, reinterpret_cast<uint8_t *>(hdr), sizeof(*hdr), false);

   char *base = (static_cast<char *>(buf->bo->map) + (hdr->bvh_ptr - buf->vk.device_address));
   struct tu_node *node = reinterpret_cast<struct tu_node *>(base);

   fprintf(stderr, "dumping nodes at %" PRIx64 "\n", hdr->bvh_ptr);

   uint32_t max_child = 1;
   for (unsigned i = 0; i < max_child; i++) {
      uint32_t *parent_ptr = reinterpret_cast<uint32_t*>(base - (4 + 4 * i));
      uint32_t parent = *parent_ptr;
      fprintf(stderr, "node %d parent %d\n", i, parent);
      u_hexdump(stderr, reinterpret_cast<uint8_t *>(node), sizeof(*node), false);
      if (node->data[15] & TU_NODE_TYPE_LEAF) {
         /* TODO compressed leaves */
         dump_leaf(reinterpret_cast<struct tu_leaf_node *>(node));
      } else {
         dump_internal(reinterpret_cast<struct tu_internal_node *>(node), &max_child);
      }

      node++;
   }
}

static bool
as_finished(struct tu_device *dev, struct vk_acceleration_structure *as)
{
   VK_FROM_HANDLE(tu_buffer, buf, vk_buffer_to_handle(as->buffer));
   tu_bo_map(dev, buf->bo, NULL);

   struct tu_accel_struct_header *hdr =
      reinterpret_cast<struct tu_accel_struct_header *>(static_cast<char *>(buf->bo->map) + as->offset);
   return hdr->self_ptr == vk_buffer_address(&buf->vk, as->offset);
}

VKAPI_ATTR void VKAPI_CALL
tu_DestroyAccelerationStructureKHR(VkDevice _device,
                                   VkAccelerationStructureKHR accelerationStructure,
                                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   if (TU_DEBUG(DUMPAS)) {
      VK_FROM_HANDLE(vk_acceleration_structure, as, accelerationStructure);
      if (as_finished(device, as))
         dump_as(as);
   }

   vk_common_DestroyAccelerationStructureKHR(_device, accelerationStructure,
                                             pAllocator);
}
