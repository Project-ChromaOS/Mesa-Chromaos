/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * SPDX-License-Identifier: MIT
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 */

#ifndef TU_SHADER_H
#define TU_SHADER_H

#include "tu_common.h"

#include "util/format/u_formats.h"

#include "tu_cs.h"
#include "tu_descriptor_set.h"
#include "tu_suballoc.h"

struct tu_inline_ubo
{
   /* Push the data at BINDLESS_BASE[base] + offset */
   unsigned base;
   unsigned offset;

   /* If true, push the base address instead */
   bool push_address;

   /* Push it to this location in the const file, in vec4s */
   unsigned const_offset_vec4;

   /* How much to push */
   unsigned size_vec4;
};

/* The meaning of the range depends on "type". If it's
 * IR3_PUSH_CONSTS_PER_STAGE, then it's the range used by this shader. If
 * it's IR3_PUSH_CONSTS_SHARED then it's the overall range as provided by
 * the pipeline layout and must match between shaders where it's non-zero.
 */
struct tu_push_constant_range
{
   uint32_t lo_dwords;
   uint32_t dwords;
   enum ir3_push_consts_type type;
};

struct tu_const_state
{
   struct tu_push_constant_range push_consts;
   uint32_t dynamic_offset_loc;
   unsigned num_inline_ubos;
   struct tu_inline_ubo ubos[MAX_INLINE_UBOS];
   uint32_t num_bindless_base_addresses;
   uint32_t bindless_base_const_offset_vec4;

   struct ir3_driver_ubo fdm_ubo;
   struct ir3_driver_ubo discard_rects_ubo;
   struct ir3_driver_ubo dynamic_offsets_ubo;
   struct ir3_driver_ubo inline_uniforms_ubo;
   struct ir3_driver_ubo bindless_base_addrs_ubo;
   struct ir3_driver_ubo rt_params_ubo;
   bool uses_descriptor_heaps;
};

struct tu_pvtmem_config {
   uint64_t iova;
   uint32_t per_fiber_size;
   uint32_t per_sp_size;
   bool per_wave;
};

struct tu_shader
{
   struct vk_pipeline_cache_object base;

   const struct ir3_shader_variant *variant;
   const struct ir3_shader_variant *safe_const_variant;

   struct tu_suballoc_bo bo;
   struct tu_cs cs;
   struct tu_bo *pvtmem_bo;

   uint32_t embedded_sampler_count;
   uint32_t (*embedded_samplers)[A6XX_TEX_SAMP_DWORDS];
   uint64_t embedded_samplers_iova;

   struct tu_draw_state state;
   struct tu_draw_state safe_const_state;
   struct tu_draw_state binning_state;
   struct tu_draw_state safe_const_binning_state;
   uint64_t binary_iova;
   uint64_t safe_const_binary_iova;
   struct tu_pvtmem_config pvtmem_config;

   struct tu_const_state const_state;
   uint32_t view_mask;
   uint8_t active_desc_sets;

   /* The dynamic buffer descriptor size for descriptor sets that we know
    * about. This is used when linking to piece together the sizes and from
    * there calculate the offsets. It's -1 if we don't know because the
    * descriptor set layout is NULL.
    */
   int dynamic_descriptor_sizes[MAX_SETS];

   /* For all shader types other than FS, store whether the viewport was
    * rewritten to equal the layer.
    */
   bool per_layer_viewport;

   union {
      struct {
         unsigned patch_type;
         enum a6xx_tess_output tess_output_upper_left, tess_output_lower_left;
         enum a6xx_tess_spacing tess_spacing;
      } tes;

      struct {
         /* Set if the FS should be run at sample rate instead of pixel rate (by
          * sample-rate variable usage, or
          * VkPipelineMultisampleStateCreateInfo->sampleShadingEnable.
          */
         bool sample_shading;
         bool has_fdm;

         uint16_t dynamic_input_attachments_used;
         bool reads_input_attachments;
         bool uses_fbfetch_output;
         bool fbfetch_coherent;
         bool uses_interlock;
         bool uses_barycentric;

         struct {
            uint32_t status;
            bool force_late_z;
         } lrz;

         /* If per_layer_viewport is true, the maximum number of layers written to.
          */
         uint8_t max_fdm_layers;

         /* Whether there are read-only input attachments, i.e. input
          * attachments that are not patched to read from GMEM. Only used for
          * dynamic rendering.
          */
         bool read_only_input_attachments;
      } fs;

      struct {
         uint32_t payload_size;
         uint16_t local_size[3];
      } task;

      struct {
         uint32_t prim_type;
         uint32_t max_vertices_out;
         uint32_t max_primitives_out;
         uint32_t vertex_stride;
         uint32_t pp_dwords;
         uint32_t payload_size;
         uint32_t vis_stride;
         uint16_t local_size[3];
         uint8_t pv_count;
         struct {
            uint8_t slot;
            uint8_t compmask;
            uint8_t byte_offset;
            uint8_t components;
         } pv[32];
         uint8_t pp_count;
         struct {
            uint8_t slot;
            uint8_t compmask;
            uint8_t byte_offset;
            uint8_t components;
         } pp[32];
         int8_t pos_attr;
         int8_t psiz_attr;
         int8_t layer_attr;
         int8_t prim_id_attr;
         int8_t viewport_attr;
         int8_t shading_rate_attr;
         uint8_t clip_dist_mask;
         uint8_t cull_dist_mask;
         bool writes_clip_dist;
         bool writes_cull_primitive;
         bool writes_shading_rate;
         bool uses_task_payload;
      } mesh;
   };
};

struct tu_shader_key {
   unsigned multiview_mask;
   uint16_t read_only_input_attachments;
   uint8_t max_fdm_layers;
   uint8_t unscaled_input_fragcoord;

   bool force_sample_interp : 1; /* Set when VkPipelineMultisampleStateCreateInfo->sampleShadingEnable */
   bool fragment_density_map : 1;
   bool fdm_per_layer : 1;
   bool dynamic_renderpass : 1;
   bool robust_storage_access2 : 1;
   bool robust_uniform_access2 : 1;
   bool mesh_multiview : 1;
   bool lower_view_index_to_device_index : 1;
   bool custom_resolve : 1;
   bool emulate_alpha_to_coverage : 1;
   bool has_discard_rectangles : 1;
   uint32_t padding : 22;

   uint8_t advanced_blend_mask;
   uint8_t advanced_blend_dyn_enable_mask;
   uint8_t advanced_blend_samples;
   struct {
      uint16_t format;
      uint8_t mode;
      uint8_t overlap;
      uint8_t src_premultiplied : 1;
      uint8_t dst_premultiplied : 1;
   } advanced_blend[MAX_RTS];

   enum ir3_wavesize_option api_wavesize, real_wavesize;

   struct {
      uint8_t pp_count;
      struct {
         uint8_t slot;
         uint8_t offset;
         uint8_t components;
      } pp[32];
   } mesh_pp;

   /* Shader version to force recompilation when TU_BUILD_ID_OVERRIDE is used. */
   uint8_t version;
};

/* Information needed for tu_shader creation that is gathered during NIR
 * lowering.
 */
struct vk_sampler_state;

struct tu_shader_info {
   bool per_layer_viewport;
   bool uses_descriptor_heaps;
   uint32_t embedded_sampler_count;
   struct vk_sampler_state *embedded_samplers;
};

extern const struct vk_pipeline_cache_object_ops tu_shader_ops;

void
tu_destroy_softfloat(struct tu_device *device);

bool
tu_nir_lower_multiview(nir_shader *nir, uint32_t mask, struct tu_device *dev,
                       bool last_stage);

bool
tu_nir_lower_multiview_sw_vs(nir_shader *nir);

bool
tu_nir_lower_multiview_sw_fs(nir_shader *nir);

bool
tu_nir_lower_cooperative_matrix(nir_shader *nir,
                                unsigned subgroup_size,
                                bool has_bffmad_mixed_ir3);

struct tu_rt_traversal_result {
   nir_def *committed_type;   /* 0 = miss, 1 = triangle, 2 = aabb */
   nir_def *t;                /* f32: committed t (or original tmax on miss) */
   nir_def *barycentrics;     /* vec2 f32 */
   nir_def *prim_id;          /* u32 */
   nir_def *geom_id;          /* u32 */
   nir_def *inst_id;          /* u32 */
   nir_def *inst_custom_idx;  /* u32 */
   nir_def *hit_kind;         /* u32 */
   nir_def *inst_addr;        /* u64 */
   nir_def *prim_addr;        /* u64 */
   nir_def *sbt_offset;       /* u32 */
   nir_def *hit_attribs[8];   /* u32[8] */
};

struct tu_rt_traversal_cbs {
   void (*run_any_hit)(nir_builder *b,
                       nir_def *geom_id,
                       nir_def *prim_id,
                       nir_def *hit_t,
                       nir_def *hit_kind,
                       nir_def *inst_id,
                       nir_def *inst_custom_idx,
                       nir_def *inst_addr,
                       nir_def *prim_addr,
                       nir_def *sbt_idx_offset,
                       nir_def *obj_origin,
                       nir_def *obj_dir,
                       nir_def *bary_or_attribs[8],
                       nir_def **accepted_out,
                       nir_def **terminate_out,
                       void *user_data);

   void (*run_intersection)(nir_builder *b,
                            nir_def *geom_id,
                            nir_def *prim_id,
                            nir_def *closest_t,
                            nir_def *inst_id,
                            nir_def *inst_custom_idx,
                            nir_def *inst_addr,
                            nir_def *prim_addr,
                            nir_def *sbt_idx_offset,
                            nir_def *obj_origin,
                            nir_def *obj_dir,
                            nir_def *is_opaque,
                            nir_def **hit_t_out,
                            nir_def **hit_kind_out,
                            nir_def **accepted_out,
                            nir_def **terminate_out,
                            nir_def *attribs_out[8],
                            void *user_data);
};

nir_def *
tu_nir_build_vec3_mat_mult(nir_builder *b, nir_def *vec, nir_def *matrix[], bool translation);

void
tu_nir_build_hw_ray_traversal(nir_builder *b,
                              nir_variable_mode temp_mode,
                              nir_def *accel_struct,
                              nir_def *ray_flags,
                              nir_def *cull_mask,
                              nir_def *world_origin,
                              nir_def *tmin,
                              nir_def *world_direction,
                              nir_def *tmax,
                              const struct tu_rt_traversal_cbs *cbs,
                              void *cb_data,
                              bool allow_omm,
                              struct tu_rt_traversal_result *out,
                              uint32_t max_lds_size = 0);

bool
tu_nir_lower_ray_queries(nir_shader *nir, bool allow_omm,
                         bool use_lds_stack = false,
                         uint32_t max_lds_size = 0);

bool
tu_nir_lower_mesh_shader(nir_shader *nir,
                         struct tu_device *dev,
                         struct tu_shader *shader,
                         const struct tu_shader_key *key);

template <chip CHIP>
void
tu6_emit_cs_config(struct tu_cs *cs,
                   const struct ir3_shader_variant *v,
                   const struct tu_pvtmem_config *pvtmem,
                   uint64_t binary_iova);

bool
tu_nir_lower_demote_samples(nir_shader *nir);

#define TU_BARY_MODE_MASK             0x3u
#define TU_BARY_MODE_TRI              0u
#define TU_BARY_MODE_LINE             1u
#define TU_BARY_MODE_POINT            2u
#define TU_BARY_FLAG_PROVOKING_LAST   BITFIELD_BIT(2)
#define TU_BARY_FLAG_SWAP_ODD_PRIMID  BITFIELD_BIT(3)

bool
tu_nir_fixup_fs_per_vertex_inputs(nir_shader *nir);

bool
tu_nir_lower_barycentric(nir_shader *last_geom, nir_shader *fs);

nir_shader *
tu_spirv_to_nir(struct tu_device *dev,
                void *mem_ctx,
                VkPipelineCreateFlags2KHR pipeline_flags,
                const VkPipelineShaderStageCreateInfo *stage_info,
                const struct tu_shader_key *key,
                mesa_shader_stage stage,
                struct tu_shader_info *info,
                bool use_lds_rq_stack = false);

template <chip CHIP>
void
tu6_emit_xs(struct tu_crb &crb,
            struct tu_device *device,
            mesa_shader_stage stage,
            const struct ir3_shader_variant *xs,
            const struct tu_pvtmem_config *pvtmem,
            uint64_t binary_iova);

void
tu6_emit_xs_constants(struct tu_cs *cs,
                      mesa_shader_stage stage,
                      const struct ir3_shader_variant *xs,
                      uint64_t binary_iova);

template <chip CHIP>
void
tu6_emit_vs(struct tu_cs *cs, const struct ir3_shader_variant *vs,
            uint32_t view_mask);

template <chip CHIP>
void
tu6_emit_hs(struct tu_cs *cs, const struct ir3_shader_variant *hs);

template <chip CHIP>
void
tu6_emit_ds(struct tu_cs *cs, const struct ir3_shader_variant *hs);

template <chip CHIP>
void
tu6_emit_gs(struct tu_cs *cs, const struct ir3_shader_variant *hs);

template <chip CHIP>
void
tu6_emit_fs(struct tu_cs *cs, const struct ir3_shader_variant *fs);

template <chip CHIP>
void
tu6_emit_mesh_custom_primid_cntl(struct tu_cs *cs,
                                 const struct ir3_shader_variant *fs);

void
tu_lower_nir(struct tu_device *dev,
             nir_shader *nir,
             const struct tu_shader_key *key,
             const struct ir3_shader_key *ir3_key,
             struct tu_shader_info *info);

VkResult
tu_shader_create(struct tu_device *dev,
                 struct tu_shader **shader_out,
                 nir_shader *nir,
                 const struct tu_shader_key *key,
                 const struct tu_shader_info *shader_info,
                 const struct ir3_shader_key *ir3_key,
                 const void *key_data,
                 size_t key_size,
                 struct tu_pipeline_layout *layout,
                 bool executable_info);

void
tu_shader_key_subgroup_size(struct tu_shader_key *key,
                            bool allow_varying_subgroup_size,
                            bool require_full_subgroups,
                            const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup_info,
                            struct tu_device *dev);

void
tu_shader_key_robustness(struct tu_shader_key *key,
                         const struct vk_pipeline_robustness_state *rs);

VkResult
tu_compile_shaders(struct tu_device *device,
                   VkPipelineCreateFlags2KHR pipeline_flags,
                   const VkPipelineShaderStageCreateInfo **stage_infos,
                   nir_shader **nir,
                   const struct tu_shader_key *keys,
                   struct tu_pipeline_layout *layout,
                   const unsigned char *pipeline_blake3,
                   struct tu_shader **shaders,
                   char **nir_initial_disasm,
                   void *nir_initial_disasm_mem_ctx,
                   nir_shader **nir_out,
                   VkPipelineCreationFeedback *stage_feedbacks);

VkResult
tu_init_empty_shaders(struct tu_device *device);

void
tu_destroy_empty_shaders(struct tu_device *device);

void
tu_shader_destroy(struct tu_device *dev,
                  struct tu_shader *shader);

#endif /* TU_SHADER_H */
