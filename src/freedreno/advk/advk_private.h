/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK: Clean-slate modern Vulkan 1.4 driver for Adreno A7xx / A8xx GPUs,
 * powered natively by the Rust IR-Next shader compiler backend.
 */

#ifndef ADVK_PRIVATE_H_
#define ADVK_PRIVATE_H_

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>

#include "util/compiler.h"
#include "util/list.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "util/u_vector.h"
#include "util/vma.h"

#include "vk_alloc.h"
#include "vk_buffer.h"
#include "vk_buffer_view.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_descriptor_set_layout.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#ifdef ADVK_USE_KGSL
#include "util/cnd_monotonic.h"
#else
#include "vk_drm_syncobj.h"
#endif
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_image.h"
#include "vk_instance.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_physical_device.h"
#include "vk_pipeline_layout.h"
#include "vk_query_pool.h"
#include "vk_queue.h"
#include "vk_sampler.h"
#include "vk_shader_module.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"
#include "vk_util.h"
#include "vk_ycbcr_conversion.h"

struct nir_shader;

#include "wsi_common.h"

#include "common/fd6_gmem_cache.h"
#include "common/fd6_hw.h"
#include "common/freedreno_dev_info.h"
#include "common/freedreno_gpu_event.h"
#include "fdl/fd6_format_table.h"
#include "fdl/freedreno_layout.h"
#include "fdl/freedreno_lrz_layout.h"
#include "ir3/ir3_compiler.h"
#include "ir3/ir3_shader.h"
#include "ir_next/irn.h"

#include "drm-uapi/drm_fourcc.h"
#include "drm-uapi/msm_drm.h"
#include "common/freedreno_ubwc.h"

#include "advk_entrypoints.h"

/* Adreno A7xx/A8xx native bindless hardware supports 8 base registers:
 *   sets 0..6 -> application descriptor sets (7 sets)
 *   set  7    -> reserved driver dynamic-descriptor set
 */
#define ADVK_MAX_SETS            7
#define ADVK_DYNAMIC_SET_IDX     7
#define ADVK_TOTAL_BINDLESS_SETS 8
#define ADVK_MAX_PUSH_CONSTANTS  256
#define ADVK_MAX_RTS             8
#define ADVK_MAX_VBS             32
#define ADVK_DESC_STRIDE_DWORDS  FDL6_TEX_CONST_DWORDS /* 16 dwords = 64 bytes */
#define ADVK_DESC_STRIDE_BYTES   (ADVK_DESC_STRIDE_DWORDS * 4)

enum advk_debug_flags {
   ADVK_DEBUG_STARTUP = 1u << 0,
   ADVK_DEBUG_SHADER  = 1u << 1,
   ADVK_DEBUG_CS      = 1u << 2,
   ADVK_DEBUG_SYNC    = 1u << 3,
   ADVK_DEBUG_SYSMEM  = 1u << 4,
   ADVK_DEBUG_NOUBWC  = 1u << 5,
   ADVK_DEBUG_NOLRZ   = 1u << 6,
   ADVK_DEBUG_NOBIN   = 1u << 7,
   ADVK_DEBUG_GMEM    = 1u << 8,
   ADVK_DEBUG_CONCB   = 1u << 9,
   ADVK_DEBUG_FAKE_GS = 1u << 10,
   ADVK_DEBUG_NOHYBRIDZ = 1u << 11,
};

enum advk_draw_state_group {
   ADVK_SDS_PROG_BINNING = 0,
   ADVK_SDS_PROG_RENDER  = 1,
   ADVK_SDS_VFD_BINNING  = 2,
   ADVK_SDS_VFD_RENDER   = 3,
};

struct advk_instance {
   struct vk_instance vk;
   uint32_t debug_flags;
   uint8_t driver_build_sha[BLAKE3_KEY_LEN];
};

VK_DEFINE_HANDLE_CASTS(advk_instance, vk.base, VkInstance,
                       VK_OBJECT_TYPE_INSTANCE);

struct advk_bo {
   uint32_t gem_handle;
   uint32_t bo_list_idx;
   uint64_t size;
   uint64_t iova;
   void *map;
   uint32_t msm_flags;
   bool implicit_sync;
   int shared_fd;
   bool never_unmap;
   int32_t refcnt;
};

#define ADVK_BUILTIN_BCOLOR_COUNT 6
#define ADVK_CUSTOM_BCOLOR_COUNT  4096

struct alignas(128) advk_bcolor_entry {
   uint32_t fp32[4];
   uint64_t ui16;
   uint64_t si16;
   uint64_t fp16;
   uint16_t rgb565;
   uint16_t rgb5a1;
   uint16_t rgba4;
   uint8_t _pad0[2];
   uint32_t ui8;
   uint32_t si8;
   uint32_t rgb10a2;
   uint32_t z24;
   uint64_t srgb;
   uint8_t _pad1[56];
};
static_assert(sizeof(struct advk_bcolor_entry) == 128, "");

struct advk_global_bo_layout {
   uint32_t seqno_dummy;
   uint32_t vsc_overflow;
   uint32_t dummy_vtx_data[8]; /* [0..3]={0,0,0,1.0f}, [4..7]={0,0,0,1u} */
   volatile uint32_t vsc_draw_overflow;
   volatile uint32_t vsc_prim_overflow;
   uint32_t _pad[20]; /* 128-byte align bcolor table (TPL1_*_BORDER_COLOR_BASE) */
   struct advk_bcolor_entry bcolor_builtin[ADVK_BUILTIN_BCOLOR_COUNT];
   struct advk_bcolor_entry bcolor_custom[ADVK_CUSTOM_BCOLOR_COUNT];
   uint32_t cs_scratch[64];
   uint32_t bin_preamble_data[2048]; /* 8 KiB for GMEM / Hybrid-Z / BV preemption preambles */
};
static_assert(offsetof(struct advk_global_bo_layout, bcolor_builtin) % 128 == 0, "");
static_assert(offsetof(struct advk_global_bo_layout, bin_preamble_data) % 64 == 0, "");

struct advk_physical_device {
   struct vk_physical_device vk;
   struct advk_instance *instance;
   struct wsi_device wsi_device;

   char *render_path;
   dev_t render_dev;
   dev_t primary_dev;
   bool has_primary;
#ifdef ADVK_USE_KGSL
   int local_fd;
   int kgsl_dma_fd;
   int kgsl_dma_type;
#endif

   int msm_major;
   int msm_minor;
   bool has_vm_bind;
   bool has_set_iova;
   bool has_preemption;
   bool has_cached_coherent;
   uint64_t va_start;
   uint64_t va_size;
   uint32_t submitqueue_priority_count;

   struct fd_dev_id dev_id;
   struct fd_dev_info dev_info;
   const struct fd_dev_info *info;
   enum chip chip; /* Strictly A7XX or A8XX */
   char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];

   uint64_t gmem_size;
   uint64_t gmem_base;
   uint32_t usable_gmem_size;
   uint32_t usable_gmem_size_hybrid_z;
   uint64_t uche_trap_base;
   struct fdl_ubwc_config ubwc_config;
   struct fd6_gmem_config config_gmem;
   struct fd6_gmem_config config_sysmem;
   struct fd6_gmem_config config_hybrid_z;

   uint64_t heap_size;
   uint8_t device_uuid[VK_UUID_SIZE];
   uint8_t driver_uuid[VK_UUID_SIZE];
   uint8_t cache_uuid[VK_UUID_SIZE];

   struct vk_sync_type syncobj_type;
   struct vk_sync_timeline_type timeline_type;
   const struct vk_sync_type *sync_types[3];

   /* Standalone IR-Next compiler config (ZERO libfreedreno_ir3 dependency). */
   struct ir3_compiler compiler;
};

VK_DEFINE_HANDLE_CASTS(advk_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE);

struct advk_queue {
   struct vk_queue vk;
   struct advk_device *device;
   uint32_t msm_queue_id;
   uint32_t sparse_queue_id;
   uint32_t gfx_syncobj;
   uint32_t sparse_syncobj;
   uint64_t gfx_timepoint;
   uint64_t sparse_timepoint;
   uint32_t last_fence;
   int32_t fence;
};

VK_DEFINE_HANDLE_CASTS(advk_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE);

struct advk_device {
   struct vk_device vk;
   struct advk_physical_device *pdev;
   struct advk_instance *instance;

   int fd;
#ifdef ADVK_USE_KGSL
   mtx_t submit_mutex;
   struct u_cnd_monotonic timeline_cond;
#endif
   uint32_t vm_bind_queue_id;
   int vm_bind_fence_fd;
   simple_mtx_t vm_bind_mtx;

   simple_mtx_t vma_mtx;
   struct util_vma_heap vma;

   /* Legacy (non-VM_BIND) kernel BO submit list. */
   simple_mtx_t bo_list_mtx;
   struct drm_msm_gem_submit_bo *submit_bo_list;
   struct advk_bo **submit_bo_ptrs;
   uint32_t submit_bo_count;
   uint32_t submit_bo_capacity;
   uint32_t implicit_sync_bo_count;

   uint64_t fault_count;

   struct advk_bo *global_bo;
   struct advk_global_bo_layout *global_map;
   simple_mtx_t bcolor_mtx;
   uint64_t bcolor_used[ADVK_CUSTOM_BCOLOR_COUNT / 64];
   struct advk_bo *pvtmem_bo;
   uint64_t pvtmem_bo_size;
   uint32_t pvtmem_per_fiber_size;
   uint32_t pvtmem_per_sp_size;

   /* VSC visibility stream BOs for A7xx/A8xx HW binning (slot 0 for serial
    * binning; 2 slots when concurrent binning is enabled). */
#define ADVK_VSC_SLOTS 4
   simple_mtx_t vsc_mtx;
   struct advk_bo *vsc_draw_bo[ADVK_VSC_SLOTS];
   struct advk_bo *vsc_prim_bo[ADVK_VSC_SLOTS];
   uint32_t vsc_draw_bo_size[ADVK_VSC_SLOTS];
   uint32_t vsc_prim_bo_size[ADVK_VSC_SLOTS];
   uint32_t vsc_draw_strm_pitch;
   uint32_t vsc_prim_strm_pitch;
   uint32_t vsc_slot_next;

   /* Pre-baked primary command buffer hardware initialization PM4 stream. */
   uint32_t init_ib_dwords[512];
   uint32_t init_ib_count;

   /* Pre-baked BIN_PREAMBLE IB slices inside global_bo (for KGSL L1 preemption). */
   uint64_t bin_preamble_gmem_iova;
   uint32_t bin_preamble_gmem_dwords;
   uint64_t bin_preamble_hybrid_z_iova;
   uint32_t bin_preamble_hybrid_z_dwords;
   uint64_t bin_preamble_bv_iova;
   uint32_t bin_preamble_bv_dwords;

   /* Lazily-compiled internal meta compute pipelines (e.g. copy_memory_indirect). */
   simple_mtx_t meta_mtx;
   struct advk_pipeline *copy_mem_indirect_pipe;
   struct advk_pipeline *copy_mem_to_img_indirect_pipe;

   /* In-memory compiled shader cache (deduplicates pipelines & GPL links). */
   simple_mtx_t shader_cache_mtx;
   struct hash_table *shader_cache;

   /* VK_KHR_shader_abort message buffer (first uint32_t = byte offset, init 4). */
   struct advk_bo *abort_bo;
   volatile uint32_t *abort_map;
   uint32_t abort_bo_size;

   struct advk_queue queue;
};

VK_DEFINE_HANDLE_CASTS(advk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE);

struct advk_device_memory {
   struct vk_device_memory vk;
   struct advk_bo *bo;
   void *placed_map;
   uint64_t placed_size;
   float priority;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY);

struct advk_buffer {
   struct vk_buffer vk;
   struct advk_bo *bo;
   uint64_t iova;
   uint64_t opaque_capture_address;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER);

struct advk_buffer_view {
   struct vk_buffer_view vk;
   uint32_t descriptor[ADVK_DESC_STRIDE_DWORDS];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW);

struct advk_image {
   struct vk_image vk;
   struct fdl_layout layout[3];
   uint64_t plane_offset[3];
   uint64_t plane_size[3];
   uint32_t plane_count;
   struct fdl_lrz_layout lrz_layout;
   uint64_t total_size;
   uint32_t alignment;
   struct advk_bo *bo;
   uint64_t bo_offset;
   uint64_t iova;
   struct advk_bo *plane_bo[3];
   uint64_t plane_bo_offset[3];
   uint64_t plane_iova[3];
   uint64_t drm_modifier;
   bool ubwc_enabled;
   bool ubwc_needs_init;
   bool lrz_enabled;
   bool forced_linear_host;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_image, vk.base, VkImage,
                               VK_OBJECT_TYPE_IMAGE);

struct advk_image_view {
   struct vk_image_view vk;
   struct advk_image *image;
   struct fdl6_view view;
   struct fdl6_view extra_views[2];
   uint32_t plane_count;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_image_view, vk.base, VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW);

struct advk_sampler {
   struct vk_sampler vk;
   uint32_t descriptor[4];
   int32_t custom_bcolor_idx;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_sampler, vk.base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER);

struct advk_event {
   struct vk_object_base base;
   struct advk_bo *bo;
   volatile uint32_t *map;
   uint64_t iova;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_event, base, VkEvent,
                               VK_OBJECT_TYPE_EVENT);

struct advk_query_pool {
   struct vk_query_pool vk;
   struct advk_bo *bo;
   uint8_t *map;
   uint64_t iova;
   uint32_t stride;
   uint32_t stat_count;
   uint32_t stat_bits[11];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL);

struct advk_desc_binding {
   VkDescriptorType type;
   uint32_t array_size;
   uint32_t offset_dwords;       /* offset in set BO (in 32-bit dwords) */
   uint32_t stride_dwords;       /* dwords per array element (multiple of 16) */
   uint32_t inline_data_offset_dwords; /* for INLINE_UNIFORM_BLOCK data in set BO */
   int32_t dynamic_offset_idx;   /* >= 0: index into Vulkan pDynamicOffsets */
   int32_t dynamic_slot_offset;  /* >= 0: 64B slot offset within this set's dynamic slice */
   bool has_immutable_samplers;
   bool has_ycbcr_samplers;
   bool is_variable;
   struct advk_sampler **immutable_samplers;
};

struct advk_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;
   uint32_t binding_count;
   uint32_t size_bytes;
   uint32_t dynamic_count;       /* # of Vulkan dynamic offsets in this set */
   uint32_t dynamic_slot_count;  /* # of 64B HW slots in bindless set 7 for this set */
   bool has_immutable_samplers;
   bool has_inline_uniforms;
   bool has_variable_descriptors;
   uint32_t variable_binding;
   uint32_t variable_offset_dwords;
   uint32_t variable_stride_dwords;
   struct advk_desc_binding *bindings;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_descriptor_set_layout, vk.base,
                               VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);

struct advk_descriptor_pool {
   struct vk_object_base base;
   struct advk_bo *bo;
   uint32_t size_bytes;
   uint32_t current_offset;
   struct list_head sets;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL);

#define ADVK_MAX_DYNAMIC_BUFFERS 64

struct advk_dynamic_buf {
   uint64_t iova;
   uint32_t range;
   bool is_ssbo;
};

struct advk_descriptor_set {
   struct vk_object_base base;
   struct list_head pool_link;
   struct advk_descriptor_set_layout *layout;
   struct advk_descriptor_pool *pool;
   uint32_t *mapped_ptr;
   uint64_t iova;
   uint32_t var_descriptor_count;
   struct advk_dynamic_buf *dynamic_bufs;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET);

struct advk_shader {
   int32_t refcnt;
   mesa_shader_stage stage;
   /* ralloc-allocated because IR-Next calls ralloc_array(v, ...) for v->bin. */
   struct ir3_shader_variant *variant;
   struct ir3_const_state const_state;
   struct advk_bo *bo;
   uint64_t binary_iova;
   uint32_t const_data_offset;
   uint32_t const_data_size;
   uint32_t push_consts_vec4;
   uint32_t push_consts_dwords;
   uint32_t vs_int_input_mask;
   int32_t discard_rect_ubo_idx;
   bool early_fragment_tests;
};

static inline struct advk_shader *
advk_shader_ref(struct advk_shader *sh)
{
   if (sh)
      p_atomic_inc(&sh->refcnt);
   return sh;
}

struct advk_pipeline {
   struct vk_object_base base;
   VkPipelineBindPoint bind_point;
   struct advk_shader *cs;
   struct advk_shader *vs;
   struct advk_shader *bs; /* Position-only binning VS compiled via IR-Next */
   struct advk_shader *fs;
   uint32_t push_constant_size;
   uint32_t dynamic_slot_base[ADVK_MAX_SETS];
   uint32_t total_dynamic_slots;
   bool sample_shading_enable;
   float min_sample_shading;
   bool has_feedback_loop;
   bool has_fsr_attachment;
   bool is_multiview;
   bool is_library;
   VkGraphicsPipelineLibraryFlagsEXT lib_flags;
   struct vk_graphics_pipeline_state saved_state;
   void *saved_state_alloc;
   /* Compact serialized NIR blobs for GPL libraries (replaces live ralloc NIR trees). */
   void *vs_nir_blob;
   size_t vs_nir_blob_size;
   uint8_t vs_nir_hash[BLAKE3_OUT_LEN];
   void *fs_nir_blob;
   size_t fs_nir_blob_size;
   uint8_t fs_nir_hash[BLAKE3_OUT_LEN];
   struct vk_pipeline_layout *saved_layout;
   uint8_t pipeline_uuid[VK_UUID_SIZE];
   bool captured_data;
   struct vk_dynamic_graphics_state dynamic_state;
   struct vk_vertex_input_state vi_storage;
   struct vk_sample_locations_state sl_storage;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_pipeline, base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE);

struct advk_pipeline_binary {
   struct vk_object_base base;
   uint8_t key[BLAKE3_OUT_LEN];
   void *data;
   size_t size;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(advk_pipeline_binary, base, VkPipelineBinaryKHR,
                               VK_OBJECT_TYPE_PIPELINE_BINARY_KHR);

#include "advk_cs.h"

#define ADVK_MAX_PUSH_DESC_DWORDS (128 * ADVK_DESC_STRIDE_DWORDS)

struct advk_descriptor_state {
   struct advk_descriptor_set *sets[ADVK_MAX_SETS];
   uint32_t dynamic_offsets[ADVK_MAX_SETS][ADVK_MAX_DYNAMIC_BUFFERS];
   uint32_t dynamic_offset_count[ADVK_MAX_SETS];
   uint64_t dynamic_iova;
   bool dirty;
   struct advk_descriptor_set push_set;
   uint32_t push_desc_shadow[ADVK_MAX_PUSH_DESC_DWORDS];
};

struct advk_vertex_buffer_binding {
   uint64_t iova;
   uint32_t size;
   uint32_t stride;
};

struct advk_render_attachment {
   struct advk_image_view *iview;
   struct advk_image_view *resolve_iview;
   VkResolveModeFlagBits resolve_mode;
   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkClearValue clear_value;
   uint32_t gmem_offset;
   uint32_t cpp;
};

#define ADVK_MAX_GMEM_CLEARS 64

struct advk_gmem_clear_op {
   uint32_t draw_cs_end_entry;
   VkImageAspectFlags aspect_mask;
   uint32_t color_attachment;
   VkClearValue clear_value;
   VkRect2D rect;
};

enum advk_lrz_dir {
   ADVK_LRZ_DIR_UNKNOWN = 0,
   ADVK_LRZ_DIR_LESS    = 1,
   ADVK_LRZ_DIR_GREATER = 2,
};

struct advk_render_state {
   bool active;
   bool use_gmem;
   bool hybrid_z;
   bool inherited;
   bool force_sysmem;
   bool had_prior_work;
   bool lrz_enabled;
   bool lrz_valid;
   enum advk_lrz_dir lrz_dir;
   bool can_hw_bin;
   bool draw_cs_uses_sds;
   bool any_blend;
   bool legacy_dithering;
   bool per_view_viewports;
   bool suspending;
   bool custom_resolve_pass;
   bool in_custom_resolve;
   uint32_t view_mask;
   uint32_t samples;
   uint32_t vsc_draw_count;
   uint64_t vsc_prim_count;
   uint32_t diag_desc_emits;
   uint32_t diag_push_emits;
   VkRect2D render_area;
   uint32_t layer_count;
   uint32_t color_count;
   struct advk_image_view *color_views[ADVK_MAX_RTS];
   struct advk_image_view *depth_view;
   struct advk_image_view *stencil_view;
   struct advk_image_view *fsr_view;
   VkExtent2D fsr_texel_size;
   VkFormat color_formats[ADVK_MAX_RTS];
   VkFormat depth_format;
   VkFormat stencil_format;

   struct advk_render_attachment color[ADVK_MAX_RTS];
   struct advk_render_attachment depth;
   struct advk_render_attachment stencil;
   uint32_t draw_cs_start_entry;
   struct advk_gmem_clear_op gmem_clears[ADVK_MAX_GMEM_CLEARS];
   uint32_t gmem_clear_count;
   uint32_t tile_w;
   uint32_t tile_h;
   uint32_t tile_x_start;
   uint32_t tile_y_start;
   uint32_t tile_x_end;
   uint32_t tile_y_end;
};

enum advk_ccu_mode {
   ADVK_CCU_UNKNOWN = 0,
   ADVK_CCU_SYSMEM = 1,
   ADVK_CCU_GMEM = 2,
   ADVK_CCU_HYBRID_Z = 3,
};

enum advk_pending_flush_bits {
   ADVK_FLUSH_CCU_COLOR  = 1u << 0,
   ADVK_FLUSH_CCU_DEPTH  = 1u << 1,
   ADVK_FLUSH_BLIT_CACHE = 1u << 2,
   ADVK_FLUSH_UCHE       = 1u << 3,
   ADVK_INV_CCU_COLOR    = 1u << 4,
   ADVK_INV_CCU_DEPTH    = 1u << 5,
   ADVK_INV_UCHE         = 1u << 6,
   ADVK_INV_BINDLESS     = 1u << 7,
};

#define ADVK_FLUSH_WRITE_MASK \
   (ADVK_FLUSH_CCU_COLOR | ADVK_FLUSH_CCU_DEPTH | ADVK_FLUSH_BLIT_CACHE | ADVK_FLUSH_UCHE)
#define ADVK_INV_ALL_MASK \
   (ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH | ADVK_INV_UCHE)

struct advk_cmd_buffer {
   struct vk_command_buffer vk;
   struct advk_device *device;

   struct advk_cs cs;      /* Primary IB1 command stream */
   struct advk_cs sub_cs;  /* Inline constant / dynamic descriptor / SDS data stream */
   struct advk_cs draw_cs; /* Per-renderpass draw stream replayed across GMEM tiles */

   /* Extra BOs referenced by this CB (e.g. VSC visibility buffers). */
   struct advk_bo **ref_bos;
   uint32_t ref_bo_count;
   uint32_t ref_bo_capacity;

   bool is_reset;
   bool hw_initialized;
   bool simultaneous_use;
   enum advk_ccu_mode ccu_mode;
   uint32_t pending_flushes;
   struct advk_pipeline *compute_pipeline;
   struct advk_pipeline *graphics_pipeline;
   struct advk_descriptor_state compute_desc;
   struct advk_descriptor_state graphics_desc;
   uint64_t last_cs_desc_va[ADVK_TOTAL_BINDLESS_SETS];
   bool last_cs_desc_valid;
   uint64_t last_gfx_desc_va[ADVK_TOTAL_BINDLESS_SETS];
   bool last_gfx_desc_valid;
   bool last_op_was_a2d;
   bool vfd_offsets_valid;
   uint32_t last_vertex_offset;
   uint32_t last_first_instance;
   bool last_vs_dp_valid;
   uint32_t last_vs_dp_draw_id;
   uint32_t last_vs_dp_vtxid_base;
   uint32_t last_vs_dp_instid_base;
   uint32_t last_vs_dp_is_indexed;
   uint64_t last_vs_dp_iova;
   int32_t last_vs_dp_ubo_idx;
   uint32_t last_cb_mrt_count;
   uint8_t push_constants[ADVK_MAX_PUSH_CONSTANTS];
   uint64_t gfx_push_dirty_dwords;
   bool compute_pipeline_dirty;
   bool compute_push_dirty;
   bool graphics_pipeline_dirty;
   bool graphics_push_dirty;
   bool vfd_dirty;
   bool index_type_dirty;
   bool need_cache_flush;
   bool cond_render_active;
   bool cond_render_inverted;
   uint64_t cond_render_iova;
   uint32_t active_external_queries;

   struct advk_render_state render;
   struct vk_vertex_input_state vi_state;
   struct vk_sample_locations_state sample_locations;
   struct advk_vertex_buffer_binding vbs[ADVK_MAX_VBS];
   uint64_t index_iova;
   uint32_t index_size;
   VkIndexType index_type;
};

VK_DEFINE_HANDLE_CASTS(advk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);

/* A7xx / A8xx runtime chip dispatch (ZERO A6xx!). */
#define ADVK_CALLX(dev, func) \
   ((dev)->pdev->chip >= A8XX ? func<A8XX> : func<A7XX>)

/* Kernel MSM winsys interface (advk_knl_msm.cc). */
VkResult advk_msm_probe_device(struct advk_instance *instance,
                               int fd,
                               const char *render_path,
                               dev_t render_dev,
                               dev_t primary_dev,
                               bool has_primary,
                               struct advk_physical_device **out_pdev);
VkResult advk_msm_device_init(struct advk_device *dev);
void advk_msm_device_finish(struct advk_device *dev);
VkResult advk_msm_queue_init(struct advk_device *dev, struct advk_queue *queue,
                             VkQueueGlobalPriority global_priority);
void advk_msm_queue_finish(struct advk_device *dev, struct advk_queue *queue);
VkResult advk_bo_alloc(struct advk_device *dev,
                       uint64_t size,
                       uint32_t msm_flags,
                       const char *name,
                       struct advk_bo **out_bo,
                       bool implicit_sync = false,
                       uint64_t align = 4096,
                       uint64_t fixed_iova = 0);
VkResult advk_bo_import_dmabuf(struct advk_device *dev,
                               int prime_fd,
                               uint64_t size,
                               struct advk_bo **out_bo);
int advk_bo_export_dmabuf(struct advk_device *dev, struct advk_bo *bo);
void *advk_bo_map(struct advk_device *dev, struct advk_bo *bo);
void *advk_bo_map_placed(struct advk_device *dev, struct advk_bo *bo, void *addr);
void advk_bo_unref(struct advk_device *dev, struct advk_bo *bo);
VkResult advk_queue_submit(struct vk_queue *vk_queue,
                           struct vk_queue_submit *submit);
VkResult advk_msm_device_check_status(struct advk_device *dev);
VkResult advk_msm_get_timestamp(struct advk_device *dev, uint64_t *ts);
VkResult advk_msm_get_fault_count(struct advk_device *dev, uint64_t *faults);

/* Physical device & WSI hooks. */
extern uint64_t advk_total_mem_usage;
VkResult advk_physical_device_finish_init(struct advk_instance *instance,
                                          struct advk_physical_device *pdev);
#ifdef ADVK_USE_KGSL
VkResult advk_kgsl_enumerate_devices(struct vk_instance *vk_instance);
#else
VkResult advk_create_drm_physical_device(struct vk_instance *vk_instance,
                                         struct _drmDevice *drm_device,
                                         struct vk_physical_device **out);
#endif
void advk_physical_device_destroy(struct vk_physical_device *vk_pdev);
VkResult advk_init_wsi(struct advk_physical_device *pdev);
void advk_finish_wsi(struct advk_physical_device *pdev);

/* Shader & descriptor helpers (advk_shader.cc / advk_descriptor.cc / advk_a2d.cc). */
void advk_shader_destroy(struct advk_device *dev, struct advk_shader *shader);
void advk_shader_cache_init(struct advk_device *dev);
void advk_shader_cache_finish(struct advk_device *dev);
bool advk_shader_cache_lookup(struct advk_device *dev,
                              const uint8_t key[BLAKE3_OUT_LEN],
                              struct advk_shader **out_cs,
                              struct advk_shader **out_vs,
                              struct advk_shader **out_bs,
                              struct advk_shader **out_fs);
void advk_shader_cache_insert(struct advk_device *dev,
                              const uint8_t key[BLAKE3_OUT_LEN],
                              struct advk_shader *cs,
                              struct advk_shader *vs,
                              struct advk_shader *bs,
                              struct advk_shader *fs);
bool advk_vk_pipeline_cache_lookup(struct advk_device *dev,
                                   VkPipelineCache pipelineCache,
                                   const uint8_t key[BLAKE3_OUT_LEN],
                                   struct advk_shader **out_cs,
                                   struct advk_shader **out_vs,
                                   struct advk_shader **out_bs,
                                   struct advk_shader **out_fs);
void advk_vk_pipeline_cache_insert(struct advk_device *dev,
                                   VkPipelineCache pipelineCache,
                                   const uint8_t key[BLAKE3_OUT_LEN],
                                   struct advk_shader *cs,
                                   struct advk_shader *vs,
                                   struct advk_shader *bs,
                                   struct advk_shader *fs);
bool advk_hash_graphics_shaders_key(struct advk_device *dev,
                                    VkPipelineCreateFlags2KHR flags,
                                    const VkPipelineShaderStageCreateInfo *vs_si,
                                    const uint8_t *vs_blob_hash,
                                    const VkPipelineShaderStageCreateInfo *fs_si,
                                    const uint8_t *fs_blob_hash,
                                    const struct vk_pipeline_layout *layout,
                                    const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                                    uint32_t push_constant_size,
                                    bool is_multiview,
                                    uint8_t out_key[BLAKE3_OUT_LEN]);
bool advk_serialize_nir_blob(const struct nir_shader *nir,
                             void **out_data,
                             size_t *out_size,
                             uint8_t out_hash[BLAKE3_OUT_LEN]);
struct nir_shader *advk_deserialize_nir_blob(struct advk_device *dev,
                                             void *mem_ctx,
                                             const void *data,
                                             size_t size);
void advk_trim_host_memory(void);
void advk_compute_pipeline_uuid(struct advk_pipeline *pipe);
VkResult advk_lower_and_compile_nir(struct advk_device *dev,
                                    struct nir_shader *nir,
                                    const struct vk_pipeline_layout *layout,
                                    const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                                    uint32_t push_constant_size,
                                    struct advk_shader **out_shader,
                                    bool binning_pass = false,
                                    struct advk_shader *nonbinning_vs = NULL,
                                    bool is_multiview = false);
VkResult advk_pipeline_import_binary(struct advk_device *dev,
                                     struct advk_pipeline *pipe,
                                     const VkPipelineBinaryInfoKHR *bin_info);
VkResult advk_parse_stage_to_nir(struct advk_device *dev,
                                 VkPipelineCreateFlags2KHR pipeline_flags,
                                 const VkPipelineShaderStageCreateInfo *stage_info,
                                 void *mem_ctx,
                                 struct nir_shader **out_nir);
VkResult advk_compile_graphics_nirs_take(struct advk_device *dev,
                                         void *vs_ctx,
                                         struct nir_shader *vs_nir,
                                         void *fs_ctx,
                                         struct nir_shader *fs_nir,
                                         const struct vk_pipeline_layout *layout,
                                         const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                                         uint32_t push_constant_size,
                                         struct advk_shader **out_vs,
                                         struct advk_shader **out_bs,
                                         struct advk_shader **out_fs,
                                         bool is_multiview = false);
VkResult advk_compile_stage(struct advk_device *dev,
                            VkPipelineCreateFlags2KHR pipeline_flags,
                            const VkPipelineShaderStageCreateInfo *stage_info,
                            const struct vk_pipeline_layout *layout,
                            const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                            uint32_t push_constant_size,
                            struct advk_shader **out_shader,
                            bool binning_pass = false,
                            struct advk_shader *nonbinning_vs = NULL);
VkResult advk_compile_graphics_stages(struct advk_device *dev,
                                      VkPipelineCreateFlags2KHR pipeline_flags,
                                      const VkPipelineShaderStageCreateInfo *vs_info,
                                      const VkPipelineShaderStageCreateInfo *fs_info,
                                      const struct vk_pipeline_layout *layout,
                                      const uint32_t dynamic_slot_base[ADVK_MAX_SETS],
                                      uint32_t push_constant_size,
                                      struct advk_shader **out_vs,
                                      struct advk_shader **out_bs,
                                      struct advk_shader **out_fs,
                                      bool is_multiview = false);
uint32_t advk_compute_push_constant_size(const struct vk_pipeline_layout *layout);
uint32_t advk_compute_dynamic_slot_layout(const struct vk_pipeline_layout *layout,
                                          uint32_t dynamic_slot_base[ADVK_MAX_SETS]);
uint32_t advk_desc_stride_dwords(const struct advk_physical_device *pdev,
                                 VkDescriptorType type);
void advk_write_ssbo_descriptor(struct advk_device *dev,
                                uint32_t *dst,
                                uint64_t iova,
                                uint32_t range);
void advk_write_ubo_descriptor(uint32_t *dst, uint64_t iova, uint32_t range);
void advk_pack_border_color(struct advk_bcolor_entry *bcolor,
                            const VkClearColorValue *val,
                            bool is_int);
void advk_materialize_dynamic_set(struct advk_cmd_buffer *cmd,
                                  struct advk_pipeline *pipe,
                                  struct advk_descriptor_state *ds);
void advk_init_fdl_view(struct advk_device *dev,
                        struct fdl6_view *out_view,
                        const struct fdl_layout *plane_layout,
                        const struct fdl_view_args *args);
#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
struct AHardwareBuffer;
VkResult advk_image_init_ahb_layout(struct advk_device *dev,
                                    struct advk_image *img,
                                    struct AHardwareBuffer *ahb);
#endif
void advk_a2d_copy_buffer(struct advk_cmd_buffer *cmd,
                          uint64_t src_va,
                          uint64_t dst_va,
                          uint64_t bytes);
void advk_a2d_fill_buffer(struct advk_cmd_buffer *cmd,
                          uint64_t dst_va,
                          uint64_t total_dw,
                          uint32_t data);
void advk_a2d_flush_before_cmd(struct advk_cmd_buffer *cmd);
void advk_a2d_flush_after_cmd(struct advk_cmd_buffer *cmd);
void advk_a2d_flush_after_clear_cmd(struct advk_cmd_buffer *cmd,
                                    bool cleared_color,
                                    bool cleared_depth);
void advk_a2d_clear_color_iview(struct advk_cmd_buffer *cmd,
                                struct advk_image_view *iview,
                                const VkClearColorValue *color,
                                const VkRect2D *rect,
                                bool flush = true,
                                uint32_t view_mask = 0);
void advk_a2d_clear_depth_iview(struct advk_cmd_buffer *cmd,
                                struct advk_image_view *iview,
                                float depth,
                                uint32_t stencil,
                                bool clear_depth,
                                bool clear_stencil,
                                const VkRect2D *rect,
                                bool flush = true,
                                uint32_t view_mask = 0);
void advk_a2d_resolve_iview(struct advk_cmd_buffer *cmd,
                            struct advk_image_view *src_iview,
                            struct advk_image_view *dst_iview,
                            VkResolveModeFlagBits resolve_mode,
                            VkImageAspectFlags aspects,
                            const VkRect2D *rect,
                            uint32_t view_mask = 0,
                            bool flush = true);

/* Command buffer ops & helpers (advk_cmd_buffer.cc). */
extern const struct vk_command_buffer_ops advk_cmd_buffer_ops;
void advk_build_init_ib(struct advk_device *dev);
void advk_emit_set_bin_preamble(struct advk_cs *cs, struct advk_device *dev, bool hybrid_z);
void advk_emit_ccu_config_mode(struct advk_cmd_buffer *cmd, enum advk_ccu_mode mode);
void advk_emit_ccu_config(struct advk_cmd_buffer *cmd, bool gmem);
void advk_cmd_ref_bo(struct advk_cmd_buffer *cmd, struct advk_bo *bo);
void advk_device_get_vsc_pitches(struct advk_device *dev,
                                 uint32_t *out_draw_pitch,
                                 uint32_t *out_prim_pitch);
VkResult advk_device_get_vsc_bos(struct advk_device *dev,
                                 struct advk_cmd_buffer *cmd,
                                 uint32_t draw_bytes,
                                 uint32_t prim_bytes,
                                 bool use_conc_bin,
                                 uint64_t *out_draw_iova,
                                 uint64_t *out_prim_iova,
                                 uint32_t *out_slot = NULL);
void advk_device_get_pvtmem(struct advk_device *dev,
                            struct advk_cmd_buffer *cmd,
                            uint32_t needed_per_fiber,
                            bool per_wave,
                            uint64_t *out_iova,
                            uint32_t *out_per_fiber,
                            uint32_t *out_per_sp);
void advk_init_ubwc_flag_buffer(struct advk_cmd_buffer *cmd,
                                struct advk_image *img,
                                uint32_t base_layer,
                                uint32_t layer_count);
bool advk_format_supports_ubwc(const struct advk_physical_device *pdev,
                               VkFormat format);

static inline struct advk_cs *
advk_draw_cs(struct advk_cmd_buffer *cmd)
{
   return (cmd->render.active && cmd->render.use_gmem) ? &cmd->draw_cs : &cmd->cs;
}

/* Helper: global BO GPU virtual address of a field. */
#define advk_global_iova(dev, field) \
   ((dev)->global_bo->iova + offsetof(struct advk_global_bo_layout, field))

/* Helper: find sysval regid in ir3_shader_variant (header-only, zero ir3 link). */
static inline uint32_t
advk_find_sysval_regid(const struct ir3_shader_variant *v, gl_system_value sv)
{
   for (unsigned i = 0; i < v->inputs_count; i++) {
      if (v->inputs[i].sysval && v->inputs[i].slot == sv)
         return v->inputs[i].regid;
   }
   return regid(63, 0);
}

static inline uint32_t
advk_branchstack_hw(const struct ir3_shader_variant *v)
{
   if (v->branchstack > 0) {
      uint32_t bs = v->branchstack / 2 + 1;
      return MIN2(bs, v->compiler->max_branchstack);
   }
   return 0;
}

#endif /* ADVK_PRIVATE_H_ */
