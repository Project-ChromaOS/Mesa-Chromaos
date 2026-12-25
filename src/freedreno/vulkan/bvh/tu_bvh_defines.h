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

#ifndef TU_BVH_H
#define TU_BVH_H

#ifdef VULKAN
#define VK_UUID_SIZE 16
#else
#include <vulkan/vulkan.h>
#endif

#include "vk_bvh_defines.h"

/* The size in bytes of each record in the D3D-style UAV descriptor for
 * acceleration structures. The first record is the acceleration struct header
 * and the rest are the instances.
 */
#define AS_RECORD_SIZE 128

/* The size of a BVH node as defined by the HW. */
#define AS_NODE_SIZE 64

struct tu_accel_struct_header {
   vk_aabb aabb;

   uint64_t bvh_ptr;

   /* This word contains flags that should be set in the leaf nodes for
    * instances pointing to this BLAS. ALL_NODES_{OPAQUE_NONOPAQUE} may be
    * modified by the FORCE_OPAQUE and FORCE_NON_OPAQUE instance flags.
    */
   uint32_t instance_flags;

   /* Everything after this gets either updated/copied from the CPU or written by header.comp. */
   uint32_t copy_dispatch_size[3];

   uint64_t compacted_size;
   uint64_t serialization_size;
   uint64_t size;

   /* Everything after this gets updated/copied from the CPU. */
   uint64_t instance_count;

   uint64_t self_ptr;

   uint32_t padding[10];
};

/* See
 * https://gitlab.freedesktop.org/freedreno/freedreno/-/wikis/a7xx-ray-tracing
 * for details of the encoding.
 */

#define TU_NODE_TYPE_TLAS      (1u << 24)
#define TU_NODE_TYPE_LEAF      (1u << 25)
#define TU_NODE_TYPE_NONOPAQUE (1u << 26)
#define TU_NODE_TYPE_AABB      (1u << 27)

#define TU_INTERSECTION_TYPE_TLAS      (1u << 8)
#define TU_INTERSECTION_TYPE_LEAF      (1u << 9)
#define TU_INTERSECTION_TYPE_NONOPAQUE (1u << 10)
#define TU_INTERSECTION_TYPE_AABB      (1u << 11)
#define TU_INTERSECTION_BACK_FACE      (1u << 12)

#define TU_INSTANCE_ALL_OPAQUE    (1u << 2)
#define TU_INSTANCE_ALL_NONOPAQUE (1u << 3)
#define TU_INSTANCE_ALL_AABB      (1u << 6)
#define TU_INSTANCE_PACKED_ID     (1u << 7)
#define TU_INSTANCE_HAS_OMM       (1u << 8)

/* Compressed triangle leaf node bits in byte 63 (type_flags[31:24]):
 *   bits [5:4]: triangle_count - 1 (0 -> 1 tri, 1 -> 2, 2 -> 3, 3 -> 4).
 *   For N >= 2:
 *     bytes  0..3:  base primitive ID (packed (geom_id<<24)|prim_id when PACKED_ID).
 *     bytes  4..15: ordered uint32 base vertex v0 (x, y, z).
 *     bytes 16..B:  prim_id deltas (1..3 B each, 0 B when d==1) + X/Y deltas up,
 *                   Z deltas right-aligned to byte B (B=56/52/48 for N=2/3/4).
 *     bytes W..:    2-bit prim_id width codes followed by 2-bit vertex delta
 *                   width codes (0->0b, 1->16b, 2->20b, 3->24b), W=57/53/50.
 *     bytes P..:    1-bit predictor-select flags, P=61/60/59.
 *     rotations:    2 bits/tri at 62[7:4] (N=2), 59[7:4]+62[7:6] (N=3), 49[7:0] (N=4).
 */

#define TU_AS_MAGIC_OMM 0x4f4d4d31u

#define TU_LEAF_HAS_OMM     (1u << 0)
#define TU_LEAF_ORIG_OPAQUE (1u << 1)

#define TU_OMM_FORMAT_2_STATE   1u
#define TU_OMM_FORMAT_4_STATE   2u
#define TU_OMM_MAX_SUBDIV_LEVEL 12u

struct tu_leaf_node {
   uint32_t id;
   float coords[3][3];
   uint32_t geometry_id; /* Ignored by HW, we use it to stash the geometry ID */
   uint32_t padding[4];
   uint32_t type_flags;
};

struct tu_internal_node {
   uint32_t id;
   uint16_t bases[3];
   uint8_t mantissas[8][2][3];
   uint8_t exponents[3];
   uint8_t child_count;
   uint16_t type_flags;
};

struct tu_compressed_node {
   uint32_t id;
   uint32_t bases[3];
   uint32_t data[12];
};

struct tu_instance_descriptor {
   /* Bit 0 encodes TU_INSTANCE_PACKED_ID so ray traversal only needs to fetch
    * cacheline 0 (bytes 0..63) on TLAS -> BLAS transition; bvh_ptr is always
    * 64-byte aligned (AS_NODE_SIZE).
    */
   uint64_t bvh_ptr;

   uint32_t custom_instance_index;

   /* lower 24 bits are the sbt offset, upper 8 bits are the
    * VkGeometryInstanceFlagsKHR
    */
   uint32_t sbt_offset_and_flags;

   mat3x4 wto_matrix;

   uint32_t bvh_offset;

   /* Pad to make the size a power of 2 so that addressing math is
    * simplified.
    */
   uint32_t reserved[3];
   
   /* Object to world matrix inverted from the initial transform. */
   mat3x4 otw_matrix;
};

#ifdef VULKAN
struct tu_vk_micromap_triangle {
   uint32_t data_offset;
   uint16_t subdivision_level;
   uint16_t format;
};

struct tu_omm_desc {
   uint64_t data_offset;
   uint16_t subdivision_level;
   uint16_t format;
   uint32_t reserved;
};

struct tu_omm_geom_info {
   uint64_t omm_va;
   uint64_t index_buffer;
   uint64_t index_stride;
   uint32_t index_type;
   uint32_t base_triangle;
   uint32_t has_omm;
   uint32_t pad;
};

TYPE(tu_accel_struct_header, 8);
TYPE(tu_leaf_node, 4);
TYPE(tu_internal_node, 4);
TYPE(tu_compressed_node, 4);
TYPE(tu_instance_descriptor, 8);
TYPE(tu_vk_micromap_triangle, 4);
TYPE(tu_omm_desc, 8);
TYPE(tu_omm_geom_info, 8);
#else
struct tu_omm_desc {
   uint64_t data_offset;
   uint16_t subdivision_level;
   uint16_t format;
   uint32_t reserved;
};

struct tu_omm_geom_info {
   uint64_t omm_va;
   uint64_t index_buffer;
   uint64_t index_stride;
   uint32_t index_type;
   uint32_t base_triangle;
   uint32_t has_omm;
   uint32_t pad;
};
#endif

struct tu_omm_build_args {
   VOID_REF dst_header;
   VOID_REF src_triangles;
   VOID_REF src_data;
   VOID_REF scratch_addr;
   uint32_t triangle_count;
   uint32_t triangle_stride;
   uint32_t desc_offset;
   uint32_t data_base_offset;
};

struct tu_omm_header_args {
   VOID_REF dst_header;
   VOID_REF scratch_addr;
   uint32_t triangle_count;
   uint32_t data_base_offset;
};

struct tu_omm_patch_args {
   VOID_REF output_bvh;
   REF(tu_accel_struct_header) dst_header;
   REF(vk_ir_header) ir_header;
   VOID_REF omm_geoms;
   uint32_t geom_count;
   uint32_t pad;
};

struct tu_tlas_refit_args {
   VOID_REF output_bvh;
   VOID_REF instances_addr;
   uint32_t output_bvh_offset;
   uint32_t instance_count;
   uint32_t instance_stride;
   uint32_t max_nodes;
};

struct tu_compress_leaves_args {
   VOID_REF output_bvh;
   REF(vk_ir_header) ir_header;
};

struct encode_args {
   VOID_REF intermediate_bvh;
   VOID_REF output_bvh;
   REF(vk_ir_header) header;
   uint32_t output_bvh_offset;
   uint32_t leaf_node_count;
   uint32_t geometry_type;
   uint32_t compress_leaves;
   uint32_t pad;
};

struct header_args {
   REF(vk_ir_header) src;
   REF(tu_accel_struct_header) dst;
   uint32_t bvh_offset;
   uint32_t instance_count;
};

#define TU_COPY_MODE_COPY        0
#define TU_COPY_MODE_SERIALIZE   1
#define TU_COPY_MODE_DESERIALIZE 2

struct copy_args {
   VOID_REF src_addr;
   VOID_REF dst_addr;
   uint32_t mode;
};

#endif

