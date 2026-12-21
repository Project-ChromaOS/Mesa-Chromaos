/*
 * Copyright © 2026 ChromaOS / code002
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "tu_common.h"

#include "common/freedreno_pm4.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_math.h"
#include "vk_meta.h"
#include "vk_shader_module.h"
#include "vk_util.h"

#include "tu_buffer.h"
#include "tu_cmd_buffer.h"
#include "tu_cs.h"
#include "tu_descriptor_set.h"
#include "tu_device.h"
#include "tu_pipeline.h"
#include "tu_shader.h"
#include "tu_util.h"

#define TU_DGC_MAX_PC_TOKENS          64
#define TU_DGC_MAX_VB_TOKENS          32
#define TU_DGC_MAX_DRAW_STATE_DWORDS  (1 + 3 * (10 + TU_DYNAMIC_STATE_COUNT))

#define TU_DGC_FLAG_HAS_IES           (1u << 0)
#define TU_DGC_FLAG_HAS_INDEX_TOKEN   (1u << 1)
#define TU_DGC_FLAG_INDEX_DXGI        (1u << 2)
#define TU_DGC_FLAG_INDEXED_DRAW      (1u << 3)
#define TU_DGC_FLAG_DRAW_COUNT        (1u << 4)
#define TU_DGC_FLAG_HAS_SEQ_COUNT     (1u << 5)
#define TU_DGC_FLAG_HAS_VB_STRIDE_IB  (1u << 6)
#define TU_DGC_FLAG_IS_MESH_PRE_PC    (1u << 7)

struct tu_dgc_pc_desc {
   uint32_t src_off;
   uint32_t dst_dw;
   uint32_t dw_count;
   uint32_t is_seq_idx;
};

struct tu_dgc_vb_desc {
   uint32_t src_off;
   uint32_t binding;
};

struct tu_dgc_ies_cs_entry {
   uint64_t shader_state_iova;
   uint32_t shader_state_size;
   uint32_t ndrange0;
   uint32_t wge_cntl;
   uint32_t ndrange7;
   int32_t driver_params_ubo_idx;
   int32_t bindless_ubo_idx;
   int32_t dyn_offsets_ubo_idx;
   uint32_t instrlen;
   uint32_t dyn_offsets[MAX_SETS];
   uint32_t _pad[6];
};
static_assert(sizeof(struct tu_dgc_ies_cs_entry) == 96);

struct tu_dgc_ies_gfx_entry {
   uint32_t set_draw_states_dwords;
   uint32_t draw_initiator_base;
   uint32_t initiator_is_dynamic_pt;
   uint32_t vs_params_dst_off;
   int32_t vs_driver_params_ubo_idx;
   uint32_t vb_stride_size;
   uint64_t vb_stride_iova;
   int32_t bindless_ubo_idx[5]; /* VS, HS, DS, GS, FS */
   uint32_t draw_states[TU_DGC_MAX_DRAW_STATE_DWORDS];
   uint32_t _pad;
};

struct tu_dgc_prep_consts {
   uint64_t indirect_addr;
   uint64_t seq_count_addr;
   uint64_t preprocess_addr;
   uint64_t ies_table_addr;
   uint64_t global_dgc_addr;
   uint64_t zero_vec4_addr;
   uint64_t static_index_va;
   uint64_t token_table_addr;

   uint32_t indirect_stride;
   uint32_t max_seq_count;
   uint32_t max_draw_count;
   uint32_t ib3_seq_dw;
   uint32_t ib3_offset_bytes;
   uint32_t scratch_offset_bytes;
   uint32_t flags;
   uint32_t ies_max_count;

   uint32_t ies_token_off;
   uint32_t action_token_off;
   uint32_t index_token_off;
   uint32_t pc_token_count;
   uint32_t vb_token_count;
   uint32_t shared_const_reg_base;
   uint32_t pc_restart_reg;
   uint32_t draw_initiator;

   uint32_t static_max_index_count;
   uint32_t static_index_hw_size;
   uint32_t vs_params_dst_off;
   uint32_t cs_ndrange0;
   uint32_t cs_wge_cntl;
   uint32_t cs_ndrange7;
   uint32_t usable_sets_vec4s;
   uint32_t pad0;
};
static_assert(sizeof(struct tu_dgc_prep_consts) <= MAX_PUSH_CONSTANTS_SIZE);

struct tu_dgc_mesh_consts {
   uint64_t indirect_addr;
   uint64_t seq_count_addr;
   uint64_t preprocess_addr;
   uint64_t template_addr;
   uint64_t token_table_addr;
   uint64_t meta_addr;

   uint32_t indirect_stride;
   uint32_t max_seq_count;
   uint32_t max_draw_count;
   uint32_t flags;
   uint32_t ib3_offset_bytes;
   uint32_t total_ib3_dwords;
   uint32_t scratch_offset_bytes;
   uint32_t template_bytes;

   uint32_t desc_rel_off_bytes;
   uint32_t desc_reloc_mask;
   uint32_t aqe_pkt_dw;
   uint32_t aqe_desc_lo_dw;
   uint32_t aqe_ind_lo_dw;
   uint32_t action_token_off;
   uint32_t pc_token_count;
   uint32_t pc_patch_count;
   uint32_t per_seq_pc;
   uint32_t pad_;
};
static_assert(sizeof(struct tu_dgc_mesh_consts) <= MAX_PUSH_CONSTANTS_SIZE);

struct tu_indirect_execution_set {
   struct vk_object_base base;
   VkIndirectExecutionSetInfoTypeEXT type;
   VkPipelineBindPoint bind_point;
   uint32_t max_count;
   struct tu_pipeline *initial_pipeline;
   struct tu_pipeline **pipelines;
   struct tu_bo *gpu_bo;
   void *gpu_map;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(tu_indirect_execution_set, base,
                               VkIndirectExecutionSetEXT,
                               VK_OBJECT_TYPE_INDIRECT_EXECUTION_SET_EXT)

struct tu_indirect_commands_layout {
   struct vk_object_base base;

   VkIndirectCommandsLayoutUsageFlagsEXT usage_flags;
   VkShaderStageFlags shader_stages;
   uint32_t indirect_stride;

   bool has_ies;
   uint32_t ies_offset;
   VkShaderStageFlags ies_stages;

   bool has_index_token;
   VkIndirectCommandsInputModeFlagBitsEXT index_mode;
   uint32_t index_offset;

   bool has_action;
   VkIndirectCommandsTokenTypeEXT action_type;
   uint32_t action_offset;

   uint32_t pc_token_count;
   struct tu_dgc_pc_desc pc_tokens[TU_DGC_MAX_PC_TOKENS];
   uint32_t total_pc_dwords;

   uint32_t vb_token_count;
   struct tu_dgc_vb_desc vb_tokens[TU_DGC_MAX_VB_TOKENS];

   /* GPU-resident copy of pc_tokens followed by vb_tokens */
   struct tu_bo *tokens_bo;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(tu_indirect_commands_layout, base,
                               VkIndirectCommandsLayoutEXT,
                               VK_OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT)

static uint32_t
tu_dgc_gfx_seq_dwords(const struct tu_indirect_commands_layout *layout)
{
   uint32_t dw = 0;

   if (layout->has_ies) {
      dw += TU_DGC_MAX_DRAW_STATE_DWORDS; /* CP_SET_DRAW_STATE */
      dw += MAX_VBS * 2 + 2;               /* inline VB stride writes */
      dw += 5 * 6;                         /* up to 5 stages bindless_base_addrs_ubo */
      dw += 6;                             /* VS driver_params_ubo */
   }

   dw += layout->total_pc_dwords;          /* 1 hdr + count dwords per PC/SI token */
   dw += layout->vb_token_count * 5;       /* PKT4(VFD_VERTEX_BUFFER_BASE, 4) per VB */
   if (layout->has_index_token)
      dw += 2;                             /* PKT4(PC_RESTART_INDEX, 1) */

   bool indexed = layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT ||
                  layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT;
   dw += indexed ? 10 : 7;                 /* CP_DRAW_INDIRECT_MULTI */

   return MAX2(dw, 2u);
}

static uint32_t
tu_dgc_cs_seq_dwords(const struct tu_indirect_commands_layout *layout)
{
   uint32_t dw = 0;

   if (layout->has_ies) {
      dw += 4; /* CP_INDIRECT_BUFFER(shader->state) */
      dw += 6; /* bindless_base_addrs_ubo */
      dw += 6; /* dynamic_offsets_ubo */
   }
   dw += 6;    /* driver_params_ubo (num_workgroups) */
   dw += layout->total_pc_dwords;
   dw += 9;    /* PKT4(SP_CS_NDRANGE_0, 8) */
   dw += 2;    /* PKT4(SP_CS_NDRANGE_7, 1) */
   dw += 5;    /* CP_EXEC_CS */
   return MAX2(dw, 2u);
}

static void
tu_dgc_write_ies_cs_slot(struct tu_device *dev,
                         struct tu_indirect_execution_set *ies,
                         uint32_t slot,
                         struct tu_compute_pipeline *cp)
{
   struct tu_dgc_ies_cs_entry *entries =
      static_cast<struct tu_dgc_ies_cs_entry *>(ies->gpu_map);
   struct tu_dgc_ies_cs_entry *e = &entries[slot];
   memset(e, 0, sizeof(*e));

   struct tu_shader *shader = cp->base.shaders[MESA_SHADER_COMPUTE];
   const struct ir3_shader_variant *v = shader->variant;
   const uint16_t *local_size = v->local_size;

   e->shader_state_iova = shader->state.iova;
   e->shader_state_size = shader->state.size;

   if (dev->physical_device->info->chip >= 8) {
      e->ndrange0 = A6XX_SP_CS_NDRANGE_0_KERNELDIM(3) |
                    A6XX_SP_CS_NDRANGE_0_LOCALSIZEX(local_size[0] - 1) |
                    A6XX_SP_CS_NDRANGE_0_LOCALSIZEY(local_size[1] - 1) |
                    A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ(local_size[2] - 1);
      e->ndrange7 = A7XX_SP_CS_NDRANGE_7_LOCALSIZEX(local_size[0] - 1) |
                    A7XX_SP_CS_NDRANGE_7_LOCALSIZEY(local_size[1] - 1) |
                    A7XX_SP_CS_NDRANGE_7_LOCALSIZEZ(local_size[2] - 1);
      e->wge_cntl = TU_CALLX(dev, tu_dgc_cs_wge_cntl_val)(dev, v);
   } else {
      e->ndrange0 = A6XX_SP_CS_NDRANGE_0_KERNELDIM(3) |
                    A6XX_SP_CS_NDRANGE_0_LOCALSIZEX(local_size[0] - 1) |
                    A6XX_SP_CS_NDRANGE_0_LOCALSIZEY(local_size[1] - 1) |
                    A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ(local_size[2] - 1);
      e->ndrange7 = A7XX_SP_CS_NDRANGE_7_LOCALSIZEX(local_size[0] - 1) |
                    A7XX_SP_CS_NDRANGE_7_LOCALSIZEY(local_size[1] - 1) |
                    A7XX_SP_CS_NDRANGE_7_LOCALSIZEZ(local_size[2] - 1);
      e->wge_cntl = TU_CALLX(dev, tu_dgc_cs_wge_cntl_val)(dev, v);
   }

   e->driver_params_ubo_idx = ir3_const_state(v)->driver_params_ubo.idx;
   e->bindless_ubo_idx = shader->const_state.bindless_base_addrs_ubo.idx;
   e->dyn_offsets_ubo_idx = shader->const_state.dynamic_offsets_ubo.idx;

   for (unsigned s = 0; s < dev->physical_device->usable_sets; s++) {
      e->dyn_offsets[s] =
         cp->base.program.dynamic_descriptor_offsets[s] /
         (FDL6_TEX_CONST_DWORDS * 4);
   }
}

static void
emit_draw_state_words(const struct tu_device *dev, uint32_t *dst, uint32_t *idx,
                      uint32_t group_id, struct tu_draw_state state)
{
   uint32_t enable_mask = 0;
   switch (group_id) {
   case TU_DRAW_STATE_DESC_SETS_LOAD:
      enable_mask = CP_SET_DRAW_STATE__0_GMEM | CP_SET_DRAW_STATE__0_SYSMEM;
      break;
   case TU_DRAW_STATE_VS_BINNING:
   case TU_DRAW_STATE_GS_BINNING:
      enable_mask = CP_SET_DRAW_STATE__0_BINNING;
      break;
   case TU_DRAW_STATE_INPUT_ATTACHMENTS_GMEM:
      enable_mask = CP_SET_DRAW_STATE__0_GMEM;
      break;
   case TU_DRAW_STATE_PRIM_MODE_GMEM:
      enable_mask = dev->physical_device->info->props.has_coherent_ubwc_flag_caches
         ? (CP_SET_DRAW_STATE__0_GMEM | CP_SET_DRAW_STATE__0_SYSMEM | CP_SET_DRAW_STATE__0_BINNING)
         : CP_SET_DRAW_STATE__0_GMEM;
      break;
   case TU_DRAW_STATE_INPUT_ATTACHMENTS_SYSMEM:
      enable_mask = CP_SET_DRAW_STATE__0_SYSMEM;
      break;
   case TU_DRAW_STATE_DYNAMIC + TU_DYNAMIC_STATE_PRIM_MODE_SYSMEM:
      enable_mask = dev->physical_device->info->props.has_coherent_ubwc_flag_caches
         ? (CP_SET_DRAW_STATE__0_GMEM | CP_SET_DRAW_STATE__0_SYSMEM | CP_SET_DRAW_STATE__0_BINNING)
         : (CP_SET_DRAW_STATE__0_SYSMEM | CP_SET_DRAW_STATE__0_BINNING);
      break;
   default:
      enable_mask = CP_SET_DRAW_STATE__0_GMEM |
                    CP_SET_DRAW_STATE__0_SYSMEM |
                    CP_SET_DRAW_STATE__0_BINNING;
      break;
   }

   dst[(*idx)++] = CP_SET_DRAW_STATE__0_COUNT(state.size) |
                   enable_mask |
                   CP_SET_DRAW_STATE__0_GROUP_ID(group_id) |
                   COND(state.size == 0, CP_SET_DRAW_STATE__0_DISABLE);
   dst[(*idx)++] = CP_SET_DRAW_STATE__1_ADDR_LO(state.iova);
   dst[(*idx)++] = CP_SET_DRAW_STATE__2_ADDR_HI(state.iova >> 32);
}

static void
tu_dgc_write_ies_gfx_slot(struct tu_device *dev,
                          struct tu_indirect_execution_set *ies,
                          uint32_t slot,
                          struct tu_graphics_pipeline *gp)
{
   struct tu_dgc_ies_gfx_entry *entries =
      static_cast<struct tu_dgc_ies_gfx_entry *>(ies->gpu_map);
   struct tu_dgc_ies_gfx_entry *e = &entries[slot];
   memset(e, 0, sizeof(*e));

   const struct tu_program_state *prog = &gp->base.program;
   bool is_dyn_pt = false;
   e->draw_initiator_base = tu_dgc_pipeline_initiator_base(gp, &is_dyn_pt);
   e->initiator_is_dynamic_pt = is_dyn_pt ? 1u : 0u;

   const struct tu_shader *vs = gp->base.shaders[MESA_SHADER_VERTEX];
   if (vs && vs->variant) {
      e->vs_params_dst_off = tu_dgc_vs_params_dst_off(vs);
      e->vs_driver_params_ubo_idx = ir3_const_state(vs->variant)->driver_params_ubo.idx;
   } else {
      e->vs_params_dst_off = 0;
      e->vs_driver_params_ubo_idx = -1;
   }

   for (unsigned s = 0; s < 5; s++) {
      const struct tu_shader *sh = gp->base.shaders[s];
      e->bindless_ubo_idx[s] =
         (sh && sh->variant) ? sh->const_state.bindless_base_addrs_ubo.idx : -1;
   }

   uint32_t set_mask = gp->base.set_state_mask;
   if (set_mask & BIT(TU_DYNAMIC_STATE_VB_STRIDE)) {
      e->vb_stride_iova = gp->base.dynamic_state[TU_DYNAMIC_STATE_VB_STRIDE].iova;
      e->vb_stride_size = gp->base.dynamic_state[TU_DYNAMIC_STATE_VB_STRIDE].size;
      set_mask &= ~BIT(TU_DYNAMIC_STATE_VB_STRIDE);
   }

   uint32_t total_groups = 10 + util_bitcount(set_mask);
   uint32_t idx = 0;
   e->draw_states[idx++] = pm4_pkt7_hdr(CP_SET_DRAW_STATE, 3 * total_groups);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_PROGRAM_CONFIG, prog->config_state);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_VS, prog->vs_state);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_VS_BINNING, prog->vs_binning_state);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_HS, prog->hs_state);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_DS, prog->ds_state);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_GS, prog->gs_state);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_GS_BINNING, prog->gs_binning_state);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_FS, prog->fs_state);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_VPC, prog->vpc_state);
   emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_PRIM_MODE_GMEM, gp->base.prim_order.state_gmem);

   u_foreach_bit(i, set_mask) {
      emit_draw_state_words(dev, e->draw_states, &idx, TU_DRAW_STATE_DYNAMIC + i,
                            gp->base.dynamic_state[i]);
   }
   assert(idx <= TU_DGC_MAX_DRAW_STATE_DWORDS);
   e->set_draw_states_dwords = idx;
}

static nir_def *
dgc_load_pc32(nir_builder *b, uint32_t byte_off, uint32_t range)
{
   return nir_load_push_constant(b, 1, 32, nir_imm_int(b, byte_off),
                                 .base = 0, .range = range);
}

static nir_def *
dgc_load_pc64(nir_builder *b, uint32_t byte_off, uint32_t range)
{
   return nir_pack_64_2x32_split(
      b,
      dgc_load_pc32(b, byte_off, range),
      dgc_load_pc32(b, byte_off + 4, range));
}

static nir_def *
dgc_load_u32(nir_builder *b, nir_def *va)
{
   return nir_load_global(b, 1, 32, va, .align_mul = 4);
}

static nir_def *
dgc_load_u64(nir_builder *b, nir_def *va)
{
   return nir_pack_64_2x32_split(
      b,
      dgc_load_u32(b, va),
      dgc_load_u32(b, nir_iadd_imm(b, va, 4)));
}

static void
dgc_emit_dw(nir_builder *b, nir_variable *cur_var, nir_def *val)
{
   nir_def *va = nir_load_var(b, cur_var);
   nir_store_global(b, val, va, .write_mask = 0x1, .align_mul = 4);
   nir_store_var(b, cur_var, nir_iadd_imm(b, va, 4), 1);
}

static void
dgc_emit_qw(nir_builder *b, nir_variable *cur_var, nir_def *va_val)
{
   dgc_emit_dw(b, cur_var, nir_unpack_64_2x32_split_x(b, va_val));
   dgc_emit_dw(b, cur_var, nir_unpack_64_2x32_split_y(b, va_val));
}

static nir_def *
dgc_pkt7_hdr_nir(nir_builder *b, nir_def *opcode, nir_def *cnt)
{
   /* type 7 header:
    * (7 << 28) | (odd_parity(opcode) << 23) | ((opcode & 0x7f) << 16) |
    * (odd_parity(cnt) << 15) | (cnt & 0x7fff)
    */
   nir_def *op7 = nir_iand_imm(b, opcode, 0x7fu);
   nir_def *c15 = nir_iand_imm(b, cnt, 0x7fffu);
   nir_def *p_op = nir_ixor(b, nir_iand_imm(b, nir_bit_count(b, op7), 1), nir_imm_int(b, 1));
   nir_def *p_cnt = nir_ixor(b, nir_iand_imm(b, nir_bit_count(b, c15), 1), nir_imm_int(b, 1));
   return nir_ior(
      b,
      nir_ior(b, nir_imm_int(b, 7u << 28),
              nir_ior(b, nir_ishl_imm(b, p_op, 23), nir_ishl_imm(b, op7, 16))),
      nir_ior(b, nir_ishl_imm(b, p_cnt, 15), c15));
}

static void
dgc_emit_nop(nir_builder *b, nir_def *va, nir_def *total_dwords)
{
   nir_def *cnt = nir_iadd_imm(b, total_dwords, -1);
   nir_store_global(b, dgc_pkt7_hdr_nir(b, nir_imm_int(b, CP_NOP), cnt), va,
                    .write_mask = 0x1, .align_mul = 4);
}

static nir_def *
dgc_pkt4_hdr_nir(nir_builder *b, nir_def *reg, nir_def *cnt)
{
   /* type 4 header:
    * (4 << 28) | (odd_parity(reg) << 27) | ((reg & 0x3ffff) << 8) |
    * (odd_parity(cnt) << 7) | (cnt & 0x7f)
    */
   nir_def *r18 = nir_iand_imm(b, reg, 0x3ffffu);
   nir_def *c7 = nir_iand_imm(b, cnt, 0x7fu);
   nir_def *p_reg = nir_ixor(b, nir_iand_imm(b, nir_bit_count(b, r18), 1), nir_imm_int(b, 1));
   nir_def *p_cnt = nir_ixor(b, nir_iand_imm(b, nir_bit_count(b, c7), 1), nir_imm_int(b, 1));
   return nir_ior(
      b,
      nir_ior(b, nir_imm_int(b, 4u << 28), nir_ishl_imm(b, p_reg, 27)),
      nir_ior(b, nir_ishl_imm(b, r18, 8),
              nir_ior(b, nir_ishl_imm(b, p_cnt, 7), c7)));
}

static void
dgc_emit_load_state6_ubo(nir_builder *b, nir_variable *cur_var,
                         nir_def *opcode, nir_def *sb, nir_def *dst_off,
                         nir_def *ubo_va, nir_def *size_vec4s)
{
   nir_def *w0 = nir_ior(
      b,
      nir_ior(b, nir_iand_imm(b, dst_off, 0x3fffu),
              nir_imm_int(b, CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                             CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                             CP_LOAD_STATE6_0_NUM_UNIT(1))),
      nir_ishl_imm(b, nir_iand_imm(b, sb, 0xfu), 18));

   nir_def *hdr = dgc_pkt7_hdr_nir(b, opcode, nir_imm_int(b, 5));

   dgc_emit_dw(b, cur_var, hdr);
   dgc_emit_dw(b, cur_var, w0);
   dgc_emit_dw(b, cur_var, nir_imm_int(b, 0));
   dgc_emit_dw(b, cur_var, nir_imm_int(b, 0));
   dgc_emit_dw(b, cur_var, nir_unpack_64_2x32_split_x(b, ubo_va));
   dgc_emit_dw(b, cur_var,
               nir_ior(b, nir_unpack_64_2x32_split_y(b, ubo_va), size_vec4s));
}

static void
dgc_emit_pc_tokens(nir_builder *b, nir_variable *cur_var,
                   nir_def *in_va, nir_def *tid,
                   nir_def *pc_token_count, nir_def *token_table_addr,
                   nir_def *shared_const_reg_base)
{
   nir_variable *i_var = nir_local_variable_create(b->impl, glsl_uint_type(), "pc_i");
   nir_store_var(b, i_var, nir_imm_int(b, 0), 1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, i_var);
      nir_break_if(b, nir_uge(b, i, pc_token_count));

      nir_def *tva = nir_iadd(b, token_table_addr,
                              nir_imul_imm(b, nir_u2u64(b, i), sizeof(struct tu_dgc_pc_desc)));
      nir_def *src_off = dgc_load_u32(b, tva);
      nir_def *dst_dw = dgc_load_u32(b, nir_iadd_imm(b, tva, 4));
      nir_def *dw_count = dgc_load_u32(b, nir_iadd_imm(b, tva, 8));
      nir_def *is_seq = dgc_load_u32(b, nir_iadd_imm(b, tva, 12));

      nir_def *reg = nir_iadd(b, shared_const_reg_base, dst_dw);
      dgc_emit_dw(b, cur_var, dgc_pkt4_hdr_nir(b, reg, dw_count));

      nir_push_if(b, nir_ine_imm(b, is_seq, 0));
      {
         dgc_emit_dw(b, cur_var, tid);
      }
      nir_push_else(b, NULL);
      {
         nir_variable *k_var = nir_local_variable_create(b->impl, glsl_uint_type(), "pc_k");
         nir_store_var(b, k_var, nir_imm_int(b, 0), 1);
         nir_loop *k_loop = nir_push_loop(b);
         {
            nir_def *k = nir_load_var(b, k_var);
            nir_break_if(b, nir_uge(b, k, dw_count));
            nir_def *src = nir_iadd(b, in_va,
                                    nir_u2u64(b, nir_iadd(b, src_off, nir_ishl_imm(b, k, 2))));
            dgc_emit_dw(b, cur_var, dgc_load_u32(b, src));
            nir_store_var(b, k_var, nir_iadd_imm(b, k, 1), 1);
         }
         nir_pop_loop(b, k_loop);
      }
      nir_pop_if(b, NULL);

      nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, loop);
}

static nir_shader *
build_dgc_gfx_cs(const struct nir_shader_compiler_options *opts)
{
   nir_builder _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts, "tu-dgc-gfx");
   nir_builder *b = &_b;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   const uint32_t R = sizeof(struct tu_dgc_prep_consts);
   #define PC32(fld) dgc_load_pc32(b, offsetof(struct tu_dgc_prep_consts, fld), R)
   #define PC64(fld) dgc_load_pc64(b, offsetof(struct tu_dgc_prep_consts, fld), R)

   nir_def *indirect_addr = PC64(indirect_addr);
   nir_def *seq_count_addr = PC64(seq_count_addr);
   nir_def *preprocess_addr = PC64(preprocess_addr);
   nir_def *ies_table_addr = PC64(ies_table_addr);
   nir_def *global_dgc_addr = PC64(global_dgc_addr);
   nir_def *zero_vec4_addr = PC64(zero_vec4_addr);
   nir_def *static_index_va = PC64(static_index_va);
   nir_def *token_table_addr = PC64(token_table_addr);

   nir_def *indirect_stride = PC32(indirect_stride);
   nir_def *max_seq_count = PC32(max_seq_count);
   nir_def *max_draw_count = PC32(max_draw_count);
   nir_def *ib3_seq_dw = PC32(ib3_seq_dw);
   nir_def *ib3_offset_bytes = PC32(ib3_offset_bytes);
   nir_def *flags = PC32(flags);
   nir_def *ies_max_count = PC32(ies_max_count);
   nir_def *ies_token_off = PC32(ies_token_off);
   nir_def *action_token_off = PC32(action_token_off);
   nir_def *index_token_off = PC32(index_token_off);
   nir_def *pc_token_count = PC32(pc_token_count);
   nir_def *vb_token_count = PC32(vb_token_count);
   nir_def *shared_const_reg_base = PC32(shared_const_reg_base);
   nir_def *pc_restart_reg = PC32(pc_restart_reg);
   nir_def *draw_initiator_pc = PC32(draw_initiator);
   nir_def *static_max_index_count = PC32(static_max_index_count);
   nir_def *static_index_hw_size = PC32(static_index_hw_size);
   nir_def *vs_params_dst_off_pc = PC32(vs_params_dst_off);
   nir_def *usable_sets_vec4s = PC32(usable_sets_vec4s);

   nir_def *tid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);

   nir_push_if(b, nir_ult(b, tid, max_seq_count));
   {
      nir_def *has_seq_cnt = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_HAS_SEQ_COUNT), 0);
      nir_def *actual_cnt = max_seq_count;
      nir_variable *act_var = nir_local_variable_create(b->impl, glsl_uint_type(), "actual_cnt");
      nir_store_var(b, act_var, actual_cnt, 1);
      nir_push_if(b, has_seq_cnt);
      {
         nir_def *dyn_cnt = dgc_load_u32(b, seq_count_addr);
         nir_store_var(b, act_var, nir_umin(b, dyn_cnt, max_seq_count), 1);
      }
      nir_pop_if(b, NULL);
      actual_cnt = nir_load_var(b, act_var);

      nir_def *out_va = nir_iadd(
         b,
         nir_iadd(b, preprocess_addr, nir_u2u64(b, ib3_offset_bytes)),
         nir_imul(b, nir_u2u64(b, tid), nir_imul_imm(b, nir_u2u64(b, ib3_seq_dw), 4)));
      nir_def *end_va = nir_iadd(b, out_va, nir_imul_imm(b, nir_u2u64(b, ib3_seq_dw), 4));

      nir_push_if(b, nir_uge(b, tid, actual_cnt));
      {
         dgc_emit_nop(b, out_va, ib3_seq_dw);
      }
      nir_push_else(b, NULL);
      {
         nir_def *in_va = nir_iadd(b, indirect_addr,
                                   nir_imul(b, nir_u2u64(b, tid), nir_u2u64(b, indirect_stride)));
         nir_variable *cur_var = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "cur_va");
         nir_store_var(b, cur_var, out_va, 1);

         nir_variable *init_var = nir_local_variable_create(b->impl, glsl_uint_type(), "initiator");
         nir_variable *dst_off_var = nir_local_variable_create(b->impl, glsl_uint_type(), "dst_off");
         nir_store_var(b, init_var, draw_initiator_pc, 1);
         nir_store_var(b, dst_off_var, vs_params_dst_off_pc, 1);

         nir_def *has_ies = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_HAS_IES), 0);
         nir_push_if(b, has_ies);
         {
            nir_def *raw_idx = dgc_load_u32(b, nir_iadd(b, in_va, nir_u2u64(b, ies_token_off)));
            nir_def *max_idx = nir_iadd_imm(b, ies_max_count, -1);
            nir_def *shader_idx = nir_umin(b, raw_idx, max_idx);
            nir_def *entry_va = nir_iadd(
               b, ies_table_addr,
               nir_imul_imm(b, nir_u2u64(b, shader_idx), sizeof(struct tu_dgc_ies_gfx_entry)));

            nir_def *sds_dw = dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_gfx_entry, set_draw_states_dwords)));
            nir_def *e_init_base = dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_gfx_entry, draw_initiator_base)));
            nir_def *e_dyn_pt = dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_gfx_entry, initiator_is_dynamic_pt)));
            nir_def *e_dst_off = dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_gfx_entry, vs_params_dst_off)));
            nir_def *e_vs_ubo = dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_gfx_entry, vs_driver_params_ubo_idx)));
            nir_def *e_vbs_sz = dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_gfx_entry, vb_stride_size)));
            nir_def *e_vbs_va = dgc_load_u64(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_gfx_entry, vb_stride_iova)));

            nir_def *src_sel_mask = nir_iand_imm(
               b, draw_initiator_pc,
               CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT__MASK |
               CP_DRAW_INDX_OFFSET_0_VIS_CULL__MASK);
            nir_def *dyn_pt_mask = nir_bcsel(
               b, nir_ine_imm(b, e_dyn_pt, 0),
               nir_iand_imm(b, draw_initiator_pc, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE__MASK),
               nir_imm_int(b, 0));
            nir_store_var(b, init_var, nir_ior(b, e_init_base, nir_ior(b, src_sel_mask, dyn_pt_mask)), 1);
            nir_store_var(b, dst_off_var, e_dst_off, 1);

            /* Copy CP_SET_DRAW_STATE packet words */
            nir_variable *k_var = nir_local_variable_create(b->impl, glsl_uint_type(), "ds_k");
            nir_store_var(b, k_var, nir_imm_int(b, 0), 1);
            nir_def *ds_base = nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_gfx_entry, draw_states));
            nir_loop *ds_loop = nir_push_loop(b);
            {
               nir_def *k = nir_load_var(b, k_var);
               nir_break_if(b, nir_uge(b, k, sds_dw));
               nir_def *w = dgc_load_u32(b, nir_iadd(b, ds_base, nir_ishl_imm(b, nir_u2u64(b, k), 2)));
               dgc_emit_dw(b, cur_var, w);
               nir_store_var(b, k_var, nir_iadd_imm(b, k, 1), 1);
            }
            nir_pop_loop(b, ds_loop);

            /* Emit static VB stride words inline (avoids IB4 nesting inside IB3) */
            nir_push_if(b, nir_ine_imm(b, e_vbs_sz, 0));
            {
               nir_variable *vk_var = nir_local_variable_create(b->impl, glsl_uint_type(), "vbs_k");
               nir_store_var(b, vk_var, nir_imm_int(b, 0), 1);
               nir_loop *vbs_loop = nir_push_loop(b);
               {
                  nir_def *k = nir_load_var(b, vk_var);
                  nir_break_if(b, nir_uge(b, k, e_vbs_sz));
                  nir_def *w = dgc_load_u32(b, nir_iadd(b, e_vbs_va, nir_ishl_imm(b, nir_u2u64(b, k), 2)));
                  dgc_emit_dw(b, cur_var, w);
                  nir_store_var(b, vk_var, nir_iadd_imm(b, k, 1), 1);
               }
               nir_pop_loop(b, vbs_loop);
            }
            nir_pop_if(b, NULL);

            /* Emit bindless_base_addrs_ubo for VS, HS, DS, GS, FS */
            const uint32_t stage_opcodes[5] = {
               CP_LOAD_STATE6_GEOM, CP_LOAD_STATE6_GEOM, CP_LOAD_STATE6_GEOM,
               CP_LOAD_STATE6_GEOM, CP_LOAD_STATE6_FRAG
            };
            const uint32_t stage_blocks[5] = {
               SB6_VS_SHADER, SB6_HS_SHADER, SB6_DS_SHADER, SB6_GS_SHADER, SB6_FS_SHADER
            };
            for (unsigned s = 0; s < 5; s++) {
               nir_def *ubo_idx = dgc_load_u32(
                  b, nir_iadd_imm(b, entry_va,
                                  offsetof(struct tu_dgc_ies_gfx_entry, bindless_ubo_idx) +
                                  s * sizeof(int32_t)));
               nir_push_if(b, nir_ige_imm(b, ubo_idx, 0));
               {
                  dgc_emit_load_state6_ubo(b, cur_var,
                                           nir_imm_int(b, stage_opcodes[s]),
                                           nir_imm_int(b, stage_blocks[s]),
                                           ubo_idx, global_dgc_addr, usable_sets_vec4s);
               }
               nir_pop_if(b, NULL);
            }

            /* Emit VS driver_params_ubo (zeroed draw_id_offset/view_index) */
            nir_push_if(b, nir_ige_imm(b, e_vs_ubo, 0));
            {
               dgc_emit_load_state6_ubo(b, cur_var,
                                        nir_imm_int(b, CP_LOAD_STATE6_GEOM),
                                        nir_imm_int(b, SB6_VS_SHADER),
                                        e_vs_ubo, zero_vec4_addr,
                                        nir_imm_int(b, A6XX_UBO_1_SIZE(1)));
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);

         /* Push constant & sequence index tokens */
         dgc_emit_pc_tokens(b, cur_var, in_va, tid, pc_token_count,
                            token_table_addr, shared_const_reg_base);

         /* Vertex buffer tokens */
         nir_variable *vb_i = nir_local_variable_create(b->impl, glsl_uint_type(), "vb_i");
         nir_store_var(b, vb_i, nir_imm_int(b, 0), 1);
         nir_def *vb_table = nir_iadd(
            b, token_table_addr,
            nir_imul_imm(b, nir_u2u64(b, pc_token_count), sizeof(struct tu_dgc_pc_desc)));
         nir_loop *vb_loop = nir_push_loop(b);
         {
            nir_def *i = nir_load_var(b, vb_i);
            nir_break_if(b, nir_uge(b, i, vb_token_count));

            nir_def *tva = nir_iadd(b, vb_table,
                                    nir_imul_imm(b, nir_u2u64(b, i), sizeof(struct tu_dgc_vb_desc)));
            nir_def *src_off = dgc_load_u32(b, tva);
            nir_def *binding = dgc_load_u32(b, nir_iadd_imm(b, tva, 4));
            nir_def *vb_cmd = nir_iadd(b, in_va, nir_u2u64(b, src_off));

            nir_def *addr_lo = dgc_load_u32(b, vb_cmd);
            nir_def *addr_hi = dgc_load_u32(b, nir_iadd_imm(b, vb_cmd, 4));
            nir_def *sz = dgc_load_u32(b, nir_iadd_imm(b, vb_cmd, 8));
            nir_def *stride = dgc_load_u32(b, nir_iadd_imm(b, vb_cmd, 12));

            nir_def *is_null = nir_ieq_imm(b, nir_ior(b, addr_lo, addr_hi), 0);
            nir_def *reg = nir_iadd(b, nir_imm_int(b, REG_A6XX_VFD_VERTEX_BUFFER_BASE(0)),
                                    nir_ishl_imm(b, binding, 2));
            dgc_emit_dw(b, cur_var, dgc_pkt4_hdr_nir(b, reg, nir_imm_int(b, 4)));
            dgc_emit_dw(b, cur_var, nir_bcsel(b, is_null, nir_imm_int(b, 0), addr_lo));
            dgc_emit_dw(b, cur_var, nir_bcsel(b, is_null, nir_imm_int(b, 0), addr_hi));
            dgc_emit_dw(b, cur_var, nir_bcsel(b, is_null, nir_imm_int(b, 0), sz));
            dgc_emit_dw(b, cur_var, nir_iand_imm(b, stride, 0xfffu));

            nir_store_var(b, vb_i, nir_iadd_imm(b, i, 1), 1);
         }
         nir_pop_loop(b, vb_loop);

         /* Index buffer tracking + token */
         nir_variable *idx_va_var = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "idx_va");
         nir_variable *idx_max_var = nir_local_variable_create(b->impl, glsl_uint_type(), "idx_max");
         nir_variable *idx_hw_var = nir_local_variable_create(b->impl, glsl_uint_type(), "idx_hw");
         nir_store_var(b, idx_va_var, static_index_va, 1);
         nir_store_var(b, idx_max_var, static_max_index_count, 1);
         nir_store_var(b, idx_hw_var, static_index_hw_size, 1);

         nir_def *has_ib_tok = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_HAS_INDEX_TOKEN), 0);
         nir_push_if(b, has_ib_tok);
         {
            nir_def *ib_cmd = nir_iadd(b, in_va, nir_u2u64(b, index_token_off));
            nir_def *ib_lo = dgc_load_u32(b, ib_cmd);
            nir_def *ib_hi = dgc_load_u32(b, nir_iadd_imm(b, ib_cmd, 4));
            nir_def *ib_sz = dgc_load_u32(b, nir_iadd_imm(b, ib_cmd, 8));
            nir_def *ib_type = dgc_load_u32(b, nir_iadd_imm(b, ib_cmd, 12));
            nir_def *ib_va = nir_pack_64_2x32_split(b, ib_lo, ib_hi);
            nir_def *ib_null = nir_ieq_imm(b, nir_ior(b, ib_lo, ib_hi), 0);

            nir_def *is_dxgi = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_INDEX_DXGI), 0);
            nir_def *is_16 = nir_bcsel(
               b, is_dxgi, nir_ieq_imm(b, ib_type, 57u /* DXGI_FORMAT_R16_UINT */),
               nir_ieq_imm(b, ib_type, VK_INDEX_TYPE_UINT16));
            nir_def *is_32 = nir_bcsel(
               b, is_dxgi, nir_ieq_imm(b, ib_type, 42u /* DXGI_FORMAT_R32_UINT */),
               nir_ieq_imm(b, ib_type, VK_INDEX_TYPE_UINT32));

            nir_def *hw_sz = nir_bcsel(
               b, is_32, nir_imm_int(b, INDEX4_SIZE_32_BIT),
               nir_bcsel(b, is_16, nir_imm_int(b, INDEX4_SIZE_16_BIT),
                         nir_imm_int(b, INDEX4_SIZE_8_BIT)));
            nir_def *shift = nir_bcsel(
               b, is_32, nir_imm_int(b, 2),
               nir_bcsel(b, is_16, nir_imm_int(b, 1), nir_imm_int(b, 0)));
            nir_def *restart_val = nir_bcsel(
               b, is_32, nir_imm_int(b, 0xffffffffu),
               nir_bcsel(b, is_16, nir_imm_int(b, 0xffffu), nir_imm_int(b, 0xffu)));

            dgc_emit_dw(b, cur_var, dgc_pkt4_hdr_nir(b, pc_restart_reg, nir_imm_int(b, 1)));
            dgc_emit_dw(b, cur_var, restart_val);

            nir_store_var(b, idx_va_var, ib_va, 1);
            nir_store_var(b, idx_max_var,
                          nir_bcsel(b, ib_null, nir_imm_int(b, 0), nir_ushr(b, ib_sz, shift)), 1);
            nir_store_var(b, idx_hw_var, hw_sz, 1);
         }
         nir_pop_if(b, NULL);

         /* Action Draw Packet */
         nir_def *is_indexed = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_INDEXED_DRAW), 0);
         nir_def *is_count = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_DRAW_COUNT), 0);
         nir_def *act_va = nir_iadd(b, in_va, nir_u2u64(b, action_token_off));

         nir_variable *draw_cnt_var = nir_local_variable_create(b->impl, glsl_uint_type(), "draw_cnt");
         nir_variable *draw_ind_var = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "draw_ind");
         nir_variable *draw_str_var = nir_local_variable_create(b->impl, glsl_uint_type(), "draw_str");

         nir_push_if(b, is_count);
         {
            nir_def *c_addr = dgc_load_u64(b, act_va);
            nir_def *c_stride = dgc_load_u32(b, nir_iadd_imm(b, act_va, 8));
            nir_def *c_cnt = dgc_load_u32(b, nir_iadd_imm(b, act_va, 12));
            nir_def *clamped = nir_umin(b, c_cnt, max_draw_count);
            nir_def *valid_addr = nir_ine_imm(b, c_addr, 0);
            nir_store_var(b, draw_cnt_var, nir_bcsel(b, valid_addr, clamped, nir_imm_int(b, 0)), 1);
            nir_store_var(b, draw_ind_var, c_addr, 1);
            nir_store_var(b, draw_str_var, c_stride, 1);
         }
         nir_push_else(b, NULL);
         {
            nir_store_var(b, draw_cnt_var, nir_imm_int(b, 1), 1);
            nir_store_var(b, draw_ind_var, act_va, 1);
            nir_store_var(b, draw_str_var,
                          nir_bcsel(b, is_indexed, nir_imm_int(b, 20), nir_imm_int(b, 16)), 1);
         }
         nir_pop_if(b, NULL);

         nir_def *draw_cnt = nir_load_var(b, draw_cnt_var);
         nir_def *draw_ind = nir_load_var(b, draw_ind_var);
         nir_def *draw_str = nir_load_var(b, draw_str_var);

         nir_push_if(b, nir_ine_imm(b, draw_cnt, 0));
         {
            nir_def *initiator = nir_load_var(b, init_var);
            nir_def *dst_off = nir_load_var(b, dst_off_var);

            nir_push_if(b, is_indexed);
            {
               nir_def *idx_hw = nir_load_var(b, idx_hw_var);
               nir_def *init_clean = nir_iand_imm(
                  b, initiator, ~CP_DRAW_INDX_OFFSET_0_INDEX_SIZE__MASK);
               nir_def *init_final = nir_ior(
                  b, init_clean,
                  nir_ishl_imm(b, nir_iand_imm(b, idx_hw, 3u),
                               CP_DRAW_INDX_OFFSET_0_INDEX_SIZE__SHIFT));
               nir_def *op_dst = nir_ior(
                  b,
                  nir_imm_int(b, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_INDEXED)),
                  nir_ishl_imm(b, dst_off, A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF__SHIFT));

               dgc_emit_dw(b, cur_var, nir_imm_int(b, pm4_pkt7_hdr(CP_DRAW_INDIRECT_MULTI, 9)));
               dgc_emit_dw(b, cur_var, init_final);
               dgc_emit_dw(b, cur_var, op_dst);
               dgc_emit_dw(b, cur_var, draw_cnt);
               dgc_emit_qw(b, cur_var, nir_load_var(b, idx_va_var));
               dgc_emit_dw(b, cur_var, nir_load_var(b, idx_max_var));
               dgc_emit_qw(b, cur_var, draw_ind);
               dgc_emit_dw(b, cur_var, draw_str);
            }
            nir_push_else(b, NULL);
            {
               nir_def *op_dst = nir_ior(
                  b,
                  nir_imm_int(b, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_NORMAL)),
                  nir_ishl_imm(b, dst_off, A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF__SHIFT));

               dgc_emit_dw(b, cur_var, nir_imm_int(b, pm4_pkt7_hdr(CP_DRAW_INDIRECT_MULTI, 6)));
               dgc_emit_dw(b, cur_var, initiator);
               dgc_emit_dw(b, cur_var, op_dst);
               dgc_emit_dw(b, cur_var, draw_cnt);
               dgc_emit_qw(b, cur_var, draw_ind);
               dgc_emit_dw(b, cur_var, draw_str);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);

         /* Pad remainder of this sequence's fixed slot with CP_NOP */
         nir_def *cur_va = nir_load_var(b, cur_var);
         nir_push_if(b, nir_ult(b, cur_va, end_va));
         {
            nir_def *rem_dw = nir_u2u32(b, nir_ushr_imm(b, nir_isub(b, end_va, cur_va), 2));
            dgc_emit_nop(b, cur_va, rem_dw);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   #undef PC32
   #undef PC64
   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
   return b->shader;
}

static nir_shader *
build_dgc_cs_cs(const struct nir_shader_compiler_options *opts)
{
   nir_builder _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts, "tu-dgc-cs");
   nir_builder *b = &_b;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   const uint32_t R = sizeof(struct tu_dgc_prep_consts);
   #define PC32(fld) dgc_load_pc32(b, offsetof(struct tu_dgc_prep_consts, fld), R)
   #define PC64(fld) dgc_load_pc64(b, offsetof(struct tu_dgc_prep_consts, fld), R)

   nir_def *indirect_addr = PC64(indirect_addr);
   nir_def *seq_count_addr = PC64(seq_count_addr);
   nir_def *preprocess_addr = PC64(preprocess_addr);
   nir_def *ies_table_addr = PC64(ies_table_addr);
   nir_def *global_dgc_addr = PC64(global_dgc_addr);
   nir_def *token_table_addr = PC64(token_table_addr);

   nir_def *indirect_stride = PC32(indirect_stride);
   nir_def *max_seq_count = PC32(max_seq_count);
   nir_def *ib3_seq_dw = PC32(ib3_seq_dw);
   nir_def *ib3_offset_bytes = PC32(ib3_offset_bytes);
   nir_def *scratch_offset_bytes = PC32(scratch_offset_bytes);
   nir_def *flags = PC32(flags);
   nir_def *ies_max_count = PC32(ies_max_count);
   nir_def *ies_token_off = PC32(ies_token_off);
   nir_def *action_token_off = PC32(action_token_off);
   nir_def *pc_token_count = PC32(pc_token_count);
   nir_def *shared_const_reg_base = PC32(shared_const_reg_base);
   nir_def *drv_ubo_pc = PC32(vs_params_dst_off);
   nir_def *cs_ndrange0_pc = PC32(cs_ndrange0);
   nir_def *cs_wge_cntl_pc = PC32(cs_wge_cntl);
   nir_def *cs_ndrange7_pc = PC32(cs_ndrange7);
   nir_def *usable_sets_vec4s = PC32(usable_sets_vec4s);

   nir_def *tid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);

   nir_push_if(b, nir_ult(b, tid, max_seq_count));
   {
      nir_def *has_seq_cnt = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_HAS_SEQ_COUNT), 0);
      nir_variable *act_var = nir_local_variable_create(b->impl, glsl_uint_type(), "cs_act");
      nir_store_var(b, act_var, max_seq_count, 1);
      nir_push_if(b, has_seq_cnt);
      {
         nir_store_var(b, act_var, nir_umin(b, dgc_load_u32(b, seq_count_addr), max_seq_count), 1);
      }
      nir_pop_if(b, NULL);
      nir_def *actual_cnt = nir_load_var(b, act_var);

      nir_def *out_va = nir_iadd(
         b,
         nir_iadd(b, preprocess_addr, nir_u2u64(b, ib3_offset_bytes)),
         nir_imul(b, nir_u2u64(b, tid), nir_imul_imm(b, nir_u2u64(b, ib3_seq_dw), 4)));
      nir_def *end_va = nir_iadd(b, out_va, nir_imul_imm(b, nir_u2u64(b, ib3_seq_dw), 4));

      nir_def *in_va = nir_iadd(b, indirect_addr,
                                nir_imul(b, nir_u2u64(b, tid), nir_u2u64(b, indirect_stride)));
      nir_def *disp_va = nir_iadd(b, in_va, nir_u2u64(b, action_token_off));
      nir_def *gx = dgc_load_u32(b, disp_va);
      nir_def *gy = dgc_load_u32(b, nir_iadd_imm(b, disp_va, 4));
      nir_def *gz = dgc_load_u32(b, nir_iadd_imm(b, disp_va, 8));

      nir_def *zero_disp = nir_ior(
         b, nir_ior(b, nir_ieq_imm(b, gx, 0), nir_ieq_imm(b, gy, 0)),
         nir_ieq_imm(b, gz, 0));

      nir_push_if(b, nir_ior(b, nir_uge(b, tid, actual_cnt), zero_disp));
      {
         dgc_emit_nop(b, out_va, ib3_seq_dw);
      }
      nir_push_else(b, NULL);
      {
         nir_variable *cur_var = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "cur_va");
         nir_store_var(b, cur_var, out_va, 1);

         nir_variable *nd0_var = nir_local_variable_create(b->impl, glsl_uint_type(), "nd0");
         nir_variable *wge_var = nir_local_variable_create(b->impl, glsl_uint_type(), "wge");
         nir_variable *nd7_var = nir_local_variable_create(b->impl, glsl_uint_type(), "nd7");
         nir_variable *drv_var = nir_local_variable_create(b->impl, glsl_uint_type(), "drv");
         nir_store_var(b, nd0_var, cs_ndrange0_pc, 1);
         nir_store_var(b, wge_var, cs_wge_cntl_pc, 1);
         nir_store_var(b, nd7_var, cs_ndrange7_pc, 1);
         nir_store_var(b, drv_var, drv_ubo_pc, 1);

         nir_def *has_ies = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_HAS_IES), 0);
         nir_push_if(b, has_ies);
         {
            nir_def *raw_idx = dgc_load_u32(b, nir_iadd(b, in_va, nir_u2u64(b, ies_token_off)));
            nir_def *shader_idx = nir_umin(b, raw_idx, nir_iadd_imm(b, ies_max_count, -1));
            nir_def *entry_va = nir_iadd(
               b, ies_table_addr,
               nir_imul_imm(b, nir_u2u64(b, shader_idx), sizeof(struct tu_dgc_ies_cs_entry)));

            nir_def *st_iova = dgc_load_u64(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_cs_entry, shader_state_iova)));
            nir_def *st_sz = dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_cs_entry, shader_state_size)));

            nir_store_var(b, nd0_var, dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_cs_entry, ndrange0))), 1);
            nir_store_var(b, wge_var, dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_cs_entry, wge_cntl))), 1);
            nir_store_var(b, nd7_var, dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_cs_entry, ndrange7))), 1);
            nir_store_var(b, drv_var, dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_cs_entry, driver_params_ubo_idx))), 1);

            dgc_emit_dw(b, cur_var, nir_imm_int(b, pm4_pkt7_hdr(CP_INDIRECT_BUFFER, 3)));
            dgc_emit_qw(b, cur_var, st_iova);
            dgc_emit_dw(b, cur_var, st_sz);

            nir_def *bindless_idx = dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_cs_entry, bindless_ubo_idx)));
            nir_push_if(b, nir_ige_imm(b, bindless_idx, 0));
            {
               dgc_emit_load_state6_ubo(b, cur_var,
                                        nir_imm_int(b, CP_LOAD_STATE6_FRAG),
                                        nir_imm_int(b, SB6_CS_SHADER),
                                        bindless_idx, global_dgc_addr, usable_sets_vec4s);
            }
            nir_pop_if(b, NULL);

            nir_def *dyn_idx = dgc_load_u32(
               b, nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_cs_entry, dyn_offsets_ubo_idx)));
            nir_push_if(b, nir_ige_imm(b, dyn_idx, 0));
            {
               nir_def *dyn_va = nir_iadd_imm(b, entry_va, offsetof(struct tu_dgc_ies_cs_entry, dyn_offsets));
               dgc_emit_load_state6_ubo(b, cur_var,
                                        nir_imm_int(b, CP_LOAD_STATE6_FRAG),
                                        nir_imm_int(b, SB6_CS_SHADER),
                                        dyn_idx, dyn_va, usable_sets_vec4s);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);

         /* Compute gl_NumWorkGroups driver param UBO */
         nir_def *drv_idx = nir_load_var(b, drv_var);
         nir_push_if(b, nir_ige_imm(b, drv_idx, 0));
         {
            nir_def *scratch_va = nir_iadd(
               b,
               nir_iadd(b, preprocess_addr, nir_u2u64(b, scratch_offset_bytes)),
               nir_imul_imm(b, nir_u2u64(b, tid), 16));
            nir_store_global(b, nir_vec4(b, gx, gy, gz, nir_imm_int(b, 0)),
                             scratch_va, .write_mask = 0xf, .align_mul = 16);
            dgc_emit_load_state6_ubo(b, cur_var,
                                     nir_imm_int(b, CP_LOAD_STATE6_FRAG),
                                     nir_imm_int(b, SB6_CS_SHADER),
                                     drv_idx, scratch_va,
                                     nir_imm_int(b, A6XX_UBO_1_SIZE(1)));
         }
         nir_pop_if(b, NULL);

         /* Push constant & sequence index tokens */
         dgc_emit_pc_tokens(b, cur_var, in_va, tid, pc_token_count,
                            token_table_addr, shared_const_reg_base);

         /* SP_CS_NDRANGE_0..6 + SP_CS_WGE_CNTL + SP_CS_NDRANGE_7 + CP_EXEC_CS */
         dgc_emit_dw(b, cur_var, nir_imm_int(b, pm4_pkt4_hdr(REG_A7XX_SP_CS_NDRANGE_0, 8)));
         dgc_emit_dw(b, cur_var, nir_load_var(b, nd0_var));
         dgc_emit_dw(b, cur_var, gx);
         dgc_emit_dw(b, cur_var, nir_imm_int(b, 0));
         dgc_emit_dw(b, cur_var, gy);
         dgc_emit_dw(b, cur_var, nir_imm_int(b, 0));
         dgc_emit_dw(b, cur_var, gz);
         dgc_emit_dw(b, cur_var, nir_imm_int(b, 0));
         dgc_emit_dw(b, cur_var, nir_load_var(b, wge_var));

         dgc_emit_dw(b, cur_var, nir_imm_int(b, pm4_pkt4_hdr(REG_A7XX_SP_CS_NDRANGE_7, 1)));
         dgc_emit_dw(b, cur_var, nir_load_var(b, nd7_var));

         dgc_emit_dw(b, cur_var, nir_imm_int(b, pm4_pkt7_hdr(CP_EXEC_CS, 4)));
         dgc_emit_dw(b, cur_var, nir_imm_int(b, 0));
         dgc_emit_dw(b, cur_var, gx);
         dgc_emit_dw(b, cur_var, gy);
         dgc_emit_dw(b, cur_var, gz);

         nir_def *cur_va = nir_load_var(b, cur_var);
         nir_push_if(b, nir_ult(b, cur_va, end_va));
         {
            nir_def *rem_dw = nir_u2u32(b, nir_ushr_imm(b, nir_isub(b, end_va, cur_va), 2));
            dgc_emit_nop(b, cur_va, rem_dw);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   #undef PC32
   #undef PC64
   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
   return b->shader;
}

static nir_shader *
build_dgc_mesh_scan_cs(const struct nir_shader_compiler_options *opts)
{
   nir_builder _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts, "tu-dgc-mesh-scan");
   nir_builder *b = &_b;
   b->shader->info.workgroup_size[0] = 1;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   const uint32_t R = sizeof(struct tu_dgc_mesh_consts);
   #define MC32(fld) dgc_load_pc32(b, offsetof(struct tu_dgc_mesh_consts, fld), R)
   #define MC64(fld) dgc_load_pc64(b, offsetof(struct tu_dgc_mesh_consts, fld), R)

   nir_def *indirect_addr = MC64(indirect_addr);
   nir_def *seq_count_addr = MC64(seq_count_addr);
   nir_def *meta_addr = MC64(meta_addr);
   nir_def *indirect_stride = MC32(indirect_stride);
   nir_def *max_seq_count = MC32(max_seq_count);
   nir_def *max_draw_count = MC32(max_draw_count);
   nir_def *flags = MC32(flags);
   nir_def *action_token_off = MC32(action_token_off);

   nir_def *has_seq = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_HAS_SEQ_COUNT), 0);
   nir_variable *act_var = nir_local_variable_create(b->impl, glsl_uint_type(), "act");
   nir_store_var(b, act_var, max_seq_count, 1);
   nir_push_if(b, has_seq);
   {
      nir_store_var(b, act_var, nir_umin(b, dgc_load_u32(b, seq_count_addr), max_seq_count), 1);
   }
   nir_pop_if(b, NULL);
   nir_def *actual_cnt = nir_load_var(b, act_var);

   nir_variable *i_var = nir_local_variable_create(b->impl, glsl_uint_type(), "i");
   nir_variable *run_var = nir_local_variable_create(b->impl, glsl_uint_type(), "running");
   nir_store_var(b, i_var, nir_imm_int(b, 0), 1);
   nir_store_var(b, run_var, nir_imm_int(b, 0), 1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, i_var);
      nir_break_if(b, nir_uge(b, i, max_seq_count));

      nir_def *running = nir_load_var(b, run_var);
      nir_variable *clamped_var = nir_local_variable_create(b->impl, glsl_uint_type(), "clamped");
      nir_store_var(b, clamped_var, nir_imm_int(b, 0), 1);

      nir_push_if(b, nir_ult(b, i, actual_cnt));
      {
         nir_def *in_va = nir_iadd(b, indirect_addr,
                                   nir_imul(b, nir_u2u64(b, i), nir_u2u64(b, indirect_stride)));
         nir_def *act_va = nir_iadd(b, in_va, nir_u2u64(b, action_token_off));
         nir_def *buf_va = dgc_load_u64(b, act_va);
         nir_def *raw_cnt = dgc_load_u32(b, nir_iadd_imm(b, act_va, 12));
         nir_def *rem = nir_isub(b, max_draw_count, running);
         nir_def *cnt = nir_bcsel(b, nir_ine_imm(b, buf_va, 0),
                                  nir_umin(b, raw_cnt, rem), nir_imm_int(b, 0));
         nir_store_var(b, clamped_var, cnt, 1);
      }
      nir_pop_if(b, NULL);

      nir_def *clamped = nir_load_var(b, clamped_var);
      nir_def *mva = nir_iadd(b, meta_addr, nir_imul_imm(b, nir_u2u64(b, i), 8));
      nir_store_global(b, nir_vec2(b, running, clamped), mva, .write_mask = 0x3, .align_mul = 8);
      nir_store_var(b, run_var, nir_iadd(b, running, clamped), 1);
      nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, loop);

   /* Store total draw count at meta[max_seq_count].x */
   nir_def *tot_va = nir_iadd(b, meta_addr, nir_imul_imm(b, nir_u2u64(b, max_seq_count), 8));
   nir_store_global(b, nir_load_var(b, run_var), tot_va, .write_mask = 0x1, .align_mul = 4);

   #undef MC32
   #undef MC64
   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
   return b->shader;
}

static void
dgc_emit_mesh_one_slot(nir_builder *b,
                       nir_def *slot_va,
                       nir_def *template_addr,
                       nir_def *dst_tmpl_va,
                       nir_def *tmpl_bytes,
                       nir_def *desc_rel_off,
                       nir_def *desc_reloc_mask,
                       nir_def *gx,
                       nir_def *gy,
                       nir_def *gz,
                       nir_def *active,
                       nir_def *per_seq_pc,
                       nir_def *in_va,
                       nir_def *tid,
                       nir_def *pc_token_count,
                       nir_def *pc_patch_count,
                       nir_def *token_table_addr)
{
   nir_store_global(b, nir_vec4(b, gx, gy, gz, active), slot_va,
                    .write_mask = 0xf, .align_mul = 16);

   /* Copy and patch mesh template (mib + tib + desc_mem) when per_seq_pc && active */
   nir_push_if(b, nir_iand(b, nir_ine_imm(b, per_seq_pc, 0), nir_ine_imm(b, active, 0)));
   {
      nir_def *tmpl_dw = nir_ushr_imm(b, tmpl_bytes, 2);
      nir_variable *j_var = nir_local_variable_create(b->impl, glsl_uint_type(), "mj");
      nir_store_var(b, j_var, nir_imm_int(b, 0), 1);
      nir_loop *cp_loop = nir_push_loop(b);
      {
         nir_def *j = nir_load_var(b, j_var);
         nir_break_if(b, nir_uge(b, j, tmpl_dw));
         nir_def *off = nir_ishl_imm(b, nir_u2u64(b, j), 2);
         nir_store_global(b, dgc_load_u32(b, nir_iadd(b, template_addr, off)),
                          nir_iadd(b, dst_tmpl_va, off), .write_mask = 0x1, .align_mul = 4);
         nir_store_var(b, j_var, nir_iadd_imm(b, j, 1), 1);
      }
      nir_pop_loop(b, cp_loop);

      /* Relocate internal tib/mib pointers inside desc_mem */
      nir_def *desc_va = nir_iadd(b, dst_tmpl_va, nir_u2u64(b, desc_rel_off));
      nir_variable *rk_var = nir_local_variable_create(b->impl, glsl_uint_type(), "rk");
      nir_store_var(b, rk_var, nir_imm_int(b, 0), 1);
      nir_loop *rk_loop = nir_push_loop(b);
      {
         nir_def *k = nir_load_var(b, rk_var);
         nir_break_if(b, nir_uge_imm(b, k, 25));
         nir_def *bit = nir_ishl(b, nir_imm_int(b, 1), k);
         nir_push_if(b, nir_ine_imm(b, nir_iand(b, desc_reloc_mask, bit), 0));
         {
            nir_def *p = nir_iadd(b, desc_va, nir_ishl_imm(b, nir_u2u64(b, k), 2));
            nir_def *rel = dgc_load_u64(b, p);
            nir_def *abs_va = nir_iadd(b, dst_tmpl_va, rel);
            nir_store_global(b, nir_vec2(b, nir_unpack_64_2x32_split_x(b, abs_va),
                                         nir_unpack_64_2x32_split_y(b, abs_va)),
                             p, .write_mask = 0x3, .align_mul = 4);
         }
         nir_pop_if(b, NULL);
         nir_store_var(b, rk_var, nir_iadd_imm(b, k, 1), 1);
      }
      nir_pop_loop(b, rk_loop);

      /* Patch push constants inside tib/mib according to pc_patch table stored right
       * after token_table + pc_token_count * 16: (ib_dw, pc_dw_idx) pairs.
       */
      nir_def *patch_tbl = nir_iadd(
         b, token_table_addr,
         nir_imul_imm(b, nir_u2u64(b, pc_token_count), sizeof(struct tu_dgc_pc_desc)));

      nir_variable *pi = nir_local_variable_create(b->impl, glsl_uint_type(), "pi");
      nir_store_var(b, pi, nir_imm_int(b, 0), 1);
      nir_loop *pi_loop = nir_push_loop(b);
      {
         nir_def *i = nir_load_var(b, pi);
         nir_break_if(b, nir_uge(b, i, pc_token_count));
         nir_def *tva = nir_iadd(b, token_table_addr,
                                 nir_imul_imm(b, nir_u2u64(b, i), sizeof(struct tu_dgc_pc_desc)));
         nir_def *src_off = dgc_load_u32(b, tva);
         nir_def *dst_dw = dgc_load_u32(b, nir_iadd_imm(b, tva, 4));
         nir_def *dw_cnt = dgc_load_u32(b, nir_iadd_imm(b, tva, 8));
         nir_def *is_seq = dgc_load_u32(b, nir_iadd_imm(b, tva, 12));

         nir_variable *pj = nir_local_variable_create(b->impl, glsl_uint_type(), "pj");
         nir_store_var(b, pj, nir_imm_int(b, 0), 1);
         nir_loop *pj_loop = nir_push_loop(b);
         {
            nir_def *j = nir_load_var(b, pj);
            nir_break_if(b, nir_uge(b, j, pc_patch_count));
            nir_def *pva = nir_iadd(b, patch_tbl, nir_imul_imm(b, nir_u2u64(b, j), 8));
            nir_def *ib_dw = dgc_load_u32(b, pva);
            nir_def *pc_dw_idx = dgc_load_u32(b, nir_iadd_imm(b, pva, 4));

            nir_def *in_range = nir_iand(b, nir_uge(b, pc_dw_idx, dst_dw),
                                         nir_ult(b, pc_dw_idx, nir_iadd(b, dst_dw, dw_cnt)));
            nir_push_if(b, in_range);
            {
               nir_def *rel_dw = nir_isub(b, pc_dw_idx, dst_dw);
               nir_def *src = nir_iadd(b, in_va,
                                       nir_u2u64(b, nir_iadd(b, src_off, nir_ishl_imm(b, rel_dw, 2))));
               nir_def *val = nir_bcsel(b, nir_ine_imm(b, is_seq, 0), tid, dgc_load_u32(b, src));
               nir_store_global(b, val, nir_iadd(b, dst_tmpl_va, nir_ishl_imm(b, nir_u2u64(b, ib_dw), 2)),
                                .write_mask = 0x1, .align_mul = 4);
            }
            nir_pop_if(b, NULL);
            nir_store_var(b, pj, nir_iadd_imm(b, j, 1), 1);
         }
         nir_pop_loop(b, pj_loop);
         nir_store_var(b, pi, nir_iadd_imm(b, i, 1), 1);
      }
      nir_pop_loop(b, pi_loop);
   }
   nir_pop_if(b, NULL);
}

static nir_shader *
build_dgc_mesh_cs(const struct nir_shader_compiler_options *opts)
{
   nir_builder _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts, "tu-dgc-mesh-v2");
   nir_builder *b = &_b;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   const uint32_t R = sizeof(struct tu_dgc_mesh_consts);
   #define MC32(fld) dgc_load_pc32(b, offsetof(struct tu_dgc_mesh_consts, fld), R)
   #define MC64(fld) dgc_load_pc64(b, offsetof(struct tu_dgc_mesh_consts, fld), R)

   nir_def *indirect_addr = MC64(indirect_addr);
   nir_def *seq_count_addr = MC64(seq_count_addr);
   nir_def *preprocess_addr = MC64(preprocess_addr);
   nir_def *template_addr = MC64(template_addr);
   nir_def *token_table_addr = MC64(token_table_addr);
   nir_def *meta_addr = MC64(meta_addr);

   nir_def *indirect_stride = MC32(indirect_stride);
   nir_def *max_seq_count = MC32(max_seq_count);
   nir_def *max_draw_count = MC32(max_draw_count);
   nir_def *flags = MC32(flags);
   nir_def *exec_offset_bytes = MC32(ib3_offset_bytes);
   nir_def *scratch_offset_bytes = MC32(scratch_offset_bytes);
   nir_def *tmpl_bytes = MC32(template_bytes);
   nir_def *desc_rel_off = MC32(desc_rel_off_bytes);
   nir_def *desc_reloc_mask = MC32(desc_reloc_mask);
   nir_def *action_token_off = MC32(action_token_off);
   nir_def *pc_token_count = MC32(pc_token_count);
   nir_def *pc_patch_count = MC32(pc_patch_count);
   nir_def *per_seq_pc = MC32(per_seq_pc);

   nir_def *tid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *exec_base = nir_iadd(b, preprocess_addr, nir_u2u64(b, exec_offset_bytes));
   nir_def *scratch_base = nir_iadd(b, preprocess_addr, nir_u2u64(b, scratch_offset_bytes));
   nir_def *is_count = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_DRAW_COUNT), 0);

   nir_push_if(b, nir_ult(b, tid, max_seq_count));
   {
      nir_def *in_va = nir_iadd(b, indirect_addr,
                                nir_imul(b, nir_u2u64(b, tid), nir_u2u64(b, indirect_stride)));
      nir_def *act_va = nir_iadd(b, in_va, nir_u2u64(b, action_token_off));

      nir_push_if(b, is_count);
      {
         nir_def *mva = nir_iadd(b, meta_addr, nir_imul_imm(b, nir_u2u64(b, tid), 8));
         nir_def *excl = dgc_load_u32(b, mva);
         nir_def *cnt = dgc_load_u32(b, nir_iadd_imm(b, mva, 4));
         nir_def *buf_va = dgc_load_u64(b, act_va);
         nir_def *buf_stride = dgc_load_u32(b, nir_iadd_imm(b, act_va, 8));

         nir_variable *d_var = nir_local_variable_create(b->impl, glsl_uint_type(), "md");
         nir_store_var(b, d_var, nir_imm_int(b, 0), 1);
         nir_loop *d_loop = nir_push_loop(b);
         {
            nir_def *d = nir_load_var(b, d_var);
            nir_break_if(b, nir_uge(b, d, cnt));
            nir_def *gdraw = nir_iadd(b, excl, d);
            nir_def *slot_va = nir_iadd(b, exec_base, nir_imul_imm(b, nir_u2u64(b, gdraw), 16u));
            nir_def *dst_tmpl_va = nir_bcsel(
               b, nir_ine_imm(b, per_seq_pc, 0),
               nir_iadd(b, scratch_base, nir_imul_imm(b, nir_u2u64(b, gdraw), 4096u)),
               template_addr);
            nir_def *d_va = nir_iadd(b, buf_va, nir_imul(b, nir_u2u64(b, d), nir_u2u64(b, buf_stride)));
            nir_def *gx = dgc_load_u32(b, d_va);
            nir_def *gy = dgc_load_u32(b, nir_iadd_imm(b, d_va, 4));
            nir_def *gz = dgc_load_u32(b, nir_iadd_imm(b, d_va, 8));
            nir_def *nonzero = nir_iand(
               b, nir_iand(b, nir_ine_imm(b, gx, 0), nir_ine_imm(b, gy, 0)),
               nir_ine_imm(b, gz, 0));
            nir_def *active = nir_bcsel(b, nonzero, nir_imm_int(b, 1), nir_imm_int(b, 0));

            dgc_emit_mesh_one_slot(b, slot_va, template_addr, dst_tmpl_va, tmpl_bytes,
                                   desc_rel_off, desc_reloc_mask, gx, gy, gz, active,
                                   per_seq_pc, in_va, tid,
                                   pc_token_count, pc_patch_count, token_table_addr);
            nir_store_var(b, d_var, nir_iadd_imm(b, d, 1), 1);
         }
         nir_pop_loop(b, d_loop);
      }
      nir_push_else(b, NULL);
      {
         nir_def *has_seq = nir_ine_imm(b, nir_iand_imm(b, flags, TU_DGC_FLAG_HAS_SEQ_COUNT), 0);
         nir_variable *act_var = nir_local_variable_create(b->impl, glsl_uint_type(), "m_act");
         nir_store_var(b, act_var, max_seq_count, 1);
         nir_push_if(b, has_seq);
         {
            nir_store_var(b, act_var, nir_umin(b, dgc_load_u32(b, seq_count_addr), max_seq_count), 1);
         }
         nir_pop_if(b, NULL);
         nir_def *actual_cnt = nir_load_var(b, act_var);

         nir_def *slot_va = nir_iadd(b, exec_base, nir_imul_imm(b, nir_u2u64(b, tid), 16u));
         nir_def *dst_tmpl_va = nir_bcsel(
            b, nir_ine_imm(b, per_seq_pc, 0),
            nir_iadd(b, scratch_base, nir_imul_imm(b, nir_u2u64(b, tid), 4096u)),
            template_addr);
         nir_def *gx = dgc_load_u32(b, act_va);
         nir_def *gy = dgc_load_u32(b, nir_iadd_imm(b, act_va, 4));
         nir_def *gz = dgc_load_u32(b, nir_iadd_imm(b, act_va, 8));
         nir_def *nonzero = nir_iand(
            b, nir_iand(b, nir_ine_imm(b, gx, 0), nir_ine_imm(b, gy, 0)),
            nir_ine_imm(b, gz, 0));
         nir_def *active = nir_bcsel(
            b, nir_iand(b, nir_ult(b, tid, actual_cnt), nonzero),
            nir_imm_int(b, 1), nir_imm_int(b, 0));

         dgc_emit_mesh_one_slot(b, slot_va, template_addr, dst_tmpl_va, tmpl_bytes,
                                desc_rel_off, desc_reloc_mask, gx, gy, gz, active,
                                per_seq_pc, in_va, tid,
                                pc_token_count, pc_patch_count, token_table_addr);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   /* For DRAW_MESH_TASKS_COUNT_EXT, mark trailing draw slots [tot_draws .. max_draw_count) inactive */
   nir_push_if(b, nir_iand(b, is_count, nir_ult(b, tid, max_draw_count)));
   {
      nir_def *tot_draws = dgc_load_u32(
         b, nir_iadd(b, meta_addr, nir_imul_imm(b, nir_u2u64(b, max_seq_count), 8)));
      nir_push_if(b, nir_uge(b, tid, tot_draws));
      {
         nir_def *slot_va = nir_iadd(b, exec_base, nir_imul_imm(b, nir_u2u64(b, tid), 16u));
         nir_store_global(b, nir_imm_ivec4(b, 0, 0, 0, 0), slot_va,
                          .write_mask = 0xf, .align_mul = 16);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   #undef MC32
   #undef MC64
   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
   return b->shader;
}

static VkResult
get_dgc_pipeline(struct tu_device *device,
                 const char *name,
                 uint32_t pc_size,
                 nir_shader *(*builder_fn)(const struct nir_shader_compiler_options *),
                 VkPipeline *pipeline)
{
   size_t key_size = strlen(name);
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = pc_size,
   };

   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkResult result = vk_meta_get_pipeline_layout(
      &device->vk, &device->meta, NULL, &pc_range, name, key_size, &layout);
   if (result != VK_SUCCESS)
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&device->meta, name, key_size);
   if (cached != VK_NULL_HANDLE) {
      *pipeline = cached;
      return VK_SUCCESS;
   }

   nir_shader *cs = builder_fn(ir3_get_compiler_options(device->compiler));
   struct vk_shader_module mod = {};
   mod.base.type = VK_OBJECT_TYPE_SHADER_MODULE;
   mod.nir = cs;

   const VkPipelineShaderStageCreateInfo stage_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .module = vk_shader_module_to_handle(&mod),
      .pName = "main",
   };
   const VkComputePipelineCreateInfo pipe_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = stage_info,
      .layout = layout,
   };

   result = vk_meta_create_compute_pipeline(
      &device->vk, &device->meta, &pipe_info, name, key_size, pipeline);
   ralloc_free(cs);
   return result;
}

static struct tu_pipeline *
dgc_resolve_pipeline(struct tu_cmd_buffer *cmd,
                     const void *pNext,
                     VkPipelineBindPoint bind_point)
{
   const VkGeneratedCommandsPipelineInfoEXT *pipe_info =
      vk_find_struct_const(pNext, GENERATED_COMMANDS_PIPELINE_INFO_EXT);
   if (pipe_info && pipe_info->pipeline != VK_NULL_HANDLE)
      return tu_pipeline_from_handle(pipe_info->pipeline);

   if (!cmd)
      return NULL;

   /* Fall back to pipeline implied by currently bound command buffer shaders */
   return NULL;
}

static uint32_t
dgc_calc_ib3_offset_bytes(const struct tu_indirect_commands_layout *layout)
{
   if (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT ||
       layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT) {
      /* Reserve header region (8 KB) for mesh template + token patch table + scan meta */
      return 8192;
   }
   return 64;
}

static uint32_t
dgc_calc_ib3_dwords(const struct tu_indirect_commands_layout *layout,
                    uint32_t max_seq_count,
                    uint32_t max_draw_count)
{
   if (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT)
      return tu_dgc_cs_seq_dwords(layout) * max_seq_count;
   if (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT)
      return 4u * max_seq_count;
   if (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT)
      return 4u * MAX2(max_draw_count, 1u);
   if (layout->has_action)
      return tu_dgc_gfx_seq_dwords(layout) * max_seq_count;
   return 2u * max_seq_count;
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_CreateIndirectExecutionSetEXT(
   VkDevice _device,
   const VkIndirectExecutionSetCreateInfoEXT *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkIndirectExecutionSetEXT *pIndirectExecutionSet)
{
   VK_FROM_HANDLE(tu_device, device, _device);

   assert(pCreateInfo->type == VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT);
   const VkIndirectExecutionSetPipelineInfoEXT *pinfo = pCreateInfo->info.pPipelineInfo;
   struct tu_pipeline *initial = tu_pipeline_from_handle(pinfo->initialPipeline);

   struct tu_indirect_execution_set *ies = static_cast<struct tu_indirect_execution_set *>(
      vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*ies), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
   if (!ies)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&device->vk, &ies->base, VK_OBJECT_TYPE_INDIRECT_EXECUTION_SET_EXT);
   ies->type = pCreateInfo->type;
   ies->max_count = MAX2(pinfo->maxPipelineCount, 1u);
   ies->initial_pipeline = initial;
   ies->bind_point = (initial->type == TU_PIPELINE_COMPUTE)
      ? VK_PIPELINE_BIND_POINT_COMPUTE
      : VK_PIPELINE_BIND_POINT_GRAPHICS;

   ies->pipelines = static_cast<struct tu_pipeline **>(
      vk_zalloc2(&device->vk.alloc, pAllocator,
                 ies->max_count * sizeof(struct tu_pipeline *), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
   if (!ies->pipelines) {
      vk_object_base_finish(&ies->base);
      vk_free2(&device->vk.alloc, pAllocator, ies);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint64_t entry_stride = (ies->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE)
      ? sizeof(struct tu_dgc_ies_cs_entry)
      : sizeof(struct tu_dgc_ies_gfx_entry);
   uint64_t bo_size = align64(ies->max_count * entry_stride, 64);

   VkResult result = tu_bo_init_new(device, &ies->base, &ies->gpu_bo, bo_size,
                                    TU_BO_ALLOC_ALLOW_DUMP, "dgc_ies");
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, pAllocator, ies->pipelines);
      vk_object_base_finish(&ies->base);
      vk_free2(&device->vk.alloc, pAllocator, ies);
      return result;
   }

   result = tu_bo_map(device, ies->gpu_bo, NULL);
   if (result != VK_SUCCESS) {
      tu_bo_finish(device, ies->gpu_bo);
      vk_free2(&device->vk.alloc, pAllocator, ies->pipelines);
      vk_object_base_finish(&ies->base);
      vk_free2(&device->vk.alloc, pAllocator, ies);
      return result;
   }
   ies->gpu_map = ies->gpu_bo->map;
   memset(ies->gpu_map, 0, bo_size);

   ies->pipelines[0] = initial;
   if (ies->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
      tu_dgc_write_ies_cs_slot(device, ies, 0,
                               container_of(initial, struct tu_compute_pipeline, base));
   } else {
      tu_dgc_write_ies_gfx_slot(device, ies, 0,
                                container_of(initial, struct tu_graphics_pipeline, base));
   }

   *pIndirectExecutionSet = tu_indirect_execution_set_to_handle(ies);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
tu_DestroyIndirectExecutionSetEXT(
   VkDevice _device,
   VkIndirectExecutionSetEXT indirectExecutionSet,
   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   VK_FROM_HANDLE(tu_indirect_execution_set, ies, indirectExecutionSet);

   if (!ies)
      return;

   if (ies->gpu_bo)
      tu_bo_finish(device, ies->gpu_bo);
   vk_free2(&device->vk.alloc, pAllocator, ies->pipelines);
   vk_object_base_finish(&ies->base);
   vk_free2(&device->vk.alloc, pAllocator, ies);
}

VKAPI_ATTR void VKAPI_CALL
tu_UpdateIndirectExecutionSetPipelineEXT(
   VkDevice _device,
   VkIndirectExecutionSetEXT indirectExecutionSet,
   uint32_t executionSetWriteCount,
   const VkWriteIndirectExecutionSetPipelineEXT *pExecutionSetWrites)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   VK_FROM_HANDLE(tu_indirect_execution_set, ies, indirectExecutionSet);

   for (uint32_t i = 0; i < executionSetWriteCount; i++) {
      uint32_t slot = pExecutionSetWrites[i].index;
      if (slot >= ies->max_count)
         continue;
      struct tu_pipeline *pipe = tu_pipeline_from_handle(pExecutionSetWrites[i].pipeline);
      ies->pipelines[slot] = pipe;
      if (ies->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
         tu_dgc_write_ies_cs_slot(device, ies, slot,
                                  container_of(pipe, struct tu_compute_pipeline, base));
      } else {
         tu_dgc_write_ies_gfx_slot(device, ies, slot,
                                   container_of(pipe, struct tu_graphics_pipeline, base));
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
tu_UpdateIndirectExecutionSetShaderEXT(
   VkDevice _device,
   VkIndirectExecutionSetEXT indirectExecutionSet,
   uint32_t executionSetWriteCount,
   const VkWriteIndirectExecutionSetShaderEXT *pExecutionSetWrites)
{
   UNREACHABLE("VK_EXT_shader_object is not supported");
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_CreateIndirectCommandsLayoutEXT(
   VkDevice _device,
   const VkIndirectCommandsLayoutCreateInfoEXT *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkIndirectCommandsLayoutEXT *pIndirectCommandsLayout)
{
   VK_FROM_HANDLE(tu_device, device, _device);

   struct tu_indirect_commands_layout *layout =
      static_cast<struct tu_indirect_commands_layout *>(
         vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*layout), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
   if (!layout)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&device->vk, &layout->base, VK_OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT);
   layout->usage_flags = pCreateInfo->flags;
   layout->shader_stages = pCreateInfo->shaderStages;
   layout->indirect_stride = pCreateInfo->indirectStride;

   for (uint32_t i = 0; i < pCreateInfo->tokenCount; i++) {
      const VkIndirectCommandsLayoutTokenEXT *tok = &pCreateInfo->pTokens[i];
      switch (tok->type) {
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT:
         layout->has_ies = true;
         layout->ies_offset = tok->offset;
         layout->ies_stages = tok->data.pExecutionSet->shaderStages;
         break;
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT: {
         if (layout->pc_token_count < TU_DGC_MAX_PC_TOKENS) {
            struct tu_dgc_pc_desc *d = &layout->pc_tokens[layout->pc_token_count++];
            d->src_off = tok->offset;
            d->dst_dw = tok->data.pPushConstant->updateRange.offset / 4;
            d->dw_count = tok->data.pPushConstant->updateRange.size / 4;
            d->is_seq_idx = 0;
            layout->total_pc_dwords += 1 + d->dw_count;
         }
         break;
      }
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT: {
         if (layout->pc_token_count < TU_DGC_MAX_PC_TOKENS) {
            struct tu_dgc_pc_desc *d = &layout->pc_tokens[layout->pc_token_count++];
            d->src_off = 0;
            d->dst_dw = tok->data.pPushConstant->updateRange.offset / 4;
            d->dw_count = 1;
            d->is_seq_idx = 1;
            layout->total_pc_dwords += 2;
         }
         break;
      }
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT: {
         if (layout->vb_token_count < TU_DGC_MAX_VB_TOKENS) {
            struct tu_dgc_vb_desc *d = &layout->vb_tokens[layout->vb_token_count++];
            d->src_off = tok->offset;
            d->binding = tok->data.pVertexBuffer->vertexBindingUnit;
         }
         break;
      }
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT:
         layout->has_index_token = true;
         layout->index_mode = tok->data.pIndexBuffer->mode;
         layout->index_offset = tok->offset;
         break;
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_COUNT_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT:
         layout->has_action = true;
         layout->action_type = tok->type;
         layout->action_offset = tok->offset;
         break;
      default:
         break;
      }
   }

   uint32_t tbl_bytes = MAX2(
      layout->pc_token_count * sizeof(struct tu_dgc_pc_desc) +
      layout->vb_token_count * sizeof(struct tu_dgc_vb_desc),
      64u);
   VkResult result = tu_bo_init_new(device, &layout->base, &layout->tokens_bo, tbl_bytes,
                                    TU_BO_ALLOC_ALLOW_DUMP, "dgc_tokens");
   if (result != VK_SUCCESS) {
      vk_object_base_finish(&layout->base);
      vk_free2(&device->vk.alloc, pAllocator, layout);
      return result;
   }

   result = tu_bo_map(device, layout->tokens_bo, NULL);
   if (result != VK_SUCCESS) {
      tu_bo_finish(device, layout->tokens_bo);
      vk_object_base_finish(&layout->base);
      vk_free2(&device->vk.alloc, pAllocator, layout);
      return result;
   }

   uint8_t *ptr = static_cast<uint8_t *>(layout->tokens_bo->map);
   if (layout->pc_token_count) {
      size_t sz = layout->pc_token_count * sizeof(struct tu_dgc_pc_desc);
      memcpy(ptr, layout->pc_tokens, sz);
      ptr += sz;
   }
   if (layout->vb_token_count) {
      memcpy(ptr, layout->vb_tokens, layout->vb_token_count * sizeof(struct tu_dgc_vb_desc));
   }

   *pIndirectCommandsLayout = tu_indirect_commands_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
tu_DestroyIndirectCommandsLayoutEXT(
   VkDevice _device,
   VkIndirectCommandsLayoutEXT indirectCommandsLayout,
   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   VK_FROM_HANDLE(tu_indirect_commands_layout, layout, indirectCommandsLayout);

   if (!layout)
      return;

   if (layout->tokens_bo)
      tu_bo_finish(device, layout->tokens_bo);
   vk_object_base_finish(&layout->base);
   vk_free2(&device->vk.alloc, pAllocator, layout);
}

VKAPI_ATTR void VKAPI_CALL
tu_GetGeneratedCommandsMemoryRequirementsEXT(
   VkDevice _device,
   const VkGeneratedCommandsMemoryRequirementsInfoEXT *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(tu_indirect_commands_layout, layout, pInfo->indirectCommandsLayout);

   uint32_t ib3_off = dgc_calc_ib3_offset_bytes(layout);
   uint32_t ib3_dw = dgc_calc_ib3_dwords(layout, pInfo->maxSequenceCount, pInfo->maxDrawCount);
   uint32_t scratch_bytes = 0;

   if (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT) {
      scratch_bytes = align(MAX2(pInfo->maxSequenceCount, 1u) * 16u, 64u);
   } else if (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT ||
              layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT) {
      bool is_mcount = (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT);
      uint32_t max_draws = is_mcount ? MAX2(pInfo->maxDrawCount, 1u)
                                     : MAX2(pInfo->maxSequenceCount, 1u);
      if (layout->pc_token_count > 0 || layout->has_ies) {
         /* Reserve up to 4096 bytes per draw for desc_mem + mib + tib */
         scratch_bytes = max_draws * 4096u;
      } else {
         scratch_bytes = 64u;
      }
      /* Scan metadata buffer: 8 bytes per seq + 8 byte tail total */
      scratch_bytes += align((MAX2(pInfo->maxSequenceCount, 1u) + 1u) * 8u, 64u);
   }

   uint64_t total_size = MAX2(align64(ib3_off + static_cast<uint64_t>(ib3_dw) * 4u, 64u) + scratch_bytes, 64ull);

   pMemoryRequirements->memoryRequirements.size = total_size;
   pMemoryRequirements->memoryRequirements.alignment = 64;
   pMemoryRequirements->memoryRequirements.memoryTypeBits = 0x7;
}

template <chip CHIP>
static void
tu_dgc_preprocess_mesh_impl(struct tu_cmd_buffer *cmd,
                            const VkGeneratedCommandsInfoEXT *pInfo,
                            const struct tu_indirect_commands_layout *layout,
                            bool is_preprocessed)
{
   uint32_t max_seq = pInfo->maxSequenceCount;
   if (max_seq == 0)
      return;

   struct tu_pipeline *explicit_pipe = dgc_resolve_pipeline(cmd, pInfo->pNext, VK_PIPELINE_BIND_POINT_GRAPHICS);
   struct tu_graphics_pipeline *gp = explicit_pipe
      ? container_of(explicit_pipe, struct tu_graphics_pipeline, base)
      : NULL;

   struct tu_shader *ts = gp ? gp->base.shaders[MESA_SHADER_TASK] : cmd->state.shaders[MESA_SHADER_TASK];
   struct tu_shader *ms = gp ? gp->base.shaders[MESA_SHADER_MESH] : cmd->state.shaders[MESA_SHADER_MESH];
   struct tu_shader *fs = gp ? gp->base.shaders[MESA_SHADER_FRAGMENT] : cmd->state.shaders[MESA_SHADER_FRAGMENT];

   bool per_seq_pc = (layout->pc_token_count > 0);

   struct tu_dgc_mesh_template_info tmpl = {};
   VkResult res = tu_dgc_capture_mesh_template<CHIP>(
      cmd, ts, ms, fs, cmd->push_constants, 0, per_seq_pc, is_preprocessed, &tmpl);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   bool is_count = (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT);
   uint32_t max_draws = is_count ? MAX2(pInfo->maxDrawCount, 1u) : max_seq;
   uint32_t ib3_off = dgc_calc_ib3_offset_bytes(layout);
   uint32_t total_ib3_dw = dgc_calc_ib3_dwords(layout, max_seq, pInfo->maxDrawCount);
   uint32_t scratch_off = align(ib3_off + total_ib3_dw * 4u, 64u);

   /* Pack static template bytes at preprocess_addr + 64,
    * followed by pc_tokens[] + pc_patch table at preprocess_addr + 4096,
    * exec draw slots (16B each) at exec_off, per-draw scratch at scratch_off,
    * and scan metadata buffer after scratch!
    */
   assert(64u + tmpl.template_bytes <= 4096u);
   assert(tmpl.template_bytes <= 4096u);
   uint64_t tmpl_gpu_va = pInfo->preprocessAddress + 64u;
   if (!per_seq_pc && tmpl.desc_reloc_mask) {
      uint32_t *w = static_cast<uint32_t *>(tmpl.template_cpu_copy);
      uint32_t desc_dw = tmpl.desc_rel_off_bytes / 4;
      u_foreach_bit(k, tmpl.desc_reloc_mask) {
         uint64_t rel = w[desc_dw + k] | (static_cast<uint64_t>(w[desc_dw + k + 1]) << 32);
         uint64_t abs_va = tmpl_gpu_va + rel;
         w[desc_dw + k] = static_cast<uint32_t>(abs_va);
         w[desc_dw + k + 1] = static_cast<uint32_t>(abs_va >> 32);
      }
   }
   tu_write_buffer_cp(tu_cmd_buffer_to_handle(cmd), tmpl_gpu_va, tmpl.template_cpu_copy, tmpl.template_bytes);

   uint64_t token_tbl_gpu = pInfo->preprocessAddress + 4096u;
   if (layout->pc_token_count) {
      tu_write_buffer_cp(tu_cmd_buffer_to_handle(cmd), token_tbl_gpu,
                         const_cast<void *>(static_cast<const void *>(layout->pc_tokens)),
                         layout->pc_token_count * sizeof(struct tu_dgc_pc_desc));
   }
   if (per_seq_pc && tmpl.pc_patch_count) {
      uint32_t patch_pairs[320];
      for (uint32_t i = 0; i < tmpl.pc_patch_count; i++) {
         patch_pairs[2 * i + 0] = tmpl.pc_patch_ib_dw[i];
         patch_pairs[2 * i + 1] = tmpl.pc_patch_idx[i];
      }
      tu_write_buffer_cp(tu_cmd_buffer_to_handle(cmd),
                         token_tbl_gpu + layout->pc_token_count * sizeof(struct tu_dgc_pc_desc),
                         patch_pairs, tmpl.pc_patch_count * 8u);
   }
   tu_flush_buffer_write_cp(tu_cmd_buffer_to_handle(cmd));

   uint32_t meta_off = scratch_off + (per_seq_pc ? max_draws * 4096u : 64u);
   uint64_t meta_gpu_va = pInfo->preprocessAddress + meta_off;

   uint32_t dgc_flags =
      (layout->has_ies ? TU_DGC_FLAG_HAS_IES : 0) |
      (is_count ? TU_DGC_FLAG_DRAW_COUNT : 0) |
      (pInfo->sequenceCountAddress ? TU_DGC_FLAG_HAS_SEQ_COUNT : 0);

   struct tu_dgc_mesh_consts mc = {
      .indirect_addr = pInfo->indirectAddress,
      .seq_count_addr = pInfo->sequenceCountAddress,
      .preprocess_addr = pInfo->preprocessAddress,
      .template_addr = tmpl_gpu_va,
      .token_table_addr = token_tbl_gpu,
      .meta_addr = meta_gpu_va,
      .indirect_stride = layout->indirect_stride,
      .max_seq_count = max_seq,
      .max_draw_count = pInfo->maxDrawCount,
      .flags = dgc_flags,
      .ib3_offset_bytes = ib3_off,
      .total_ib3_dwords = total_ib3_dw,
      .scratch_offset_bytes = scratch_off,
      .template_bytes = tmpl.template_bytes,
      .desc_rel_off_bytes = tmpl.desc_rel_off_bytes,
      .desc_reloc_mask = tmpl.desc_reloc_mask,
      .aqe_pkt_dw = tmpl.aqe_pkt_dw,
      .aqe_desc_lo_dw = tmpl.aqe_desc_lo_dw,
      .aqe_ind_lo_dw = tmpl.aqe_ind_lo_dw,
      .action_token_off = layout->action_offset,
      .pc_token_count = layout->pc_token_count,
      .pc_patch_count = tmpl.pc_patch_count,
      .per_seq_pc = per_seq_pc ? 1u : 0u,
   };

   if (is_count) {
      VkPipeline scan_pipe = VK_NULL_HANDLE;
      res = get_dgc_pipeline(cmd->device, "tu-dgc-mesh-scan", sizeof(mc),
                             build_dgc_mesh_scan_cs, &scan_pipe);
      if (res != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, res);
         tu_dgc_free_mesh_template(&tmpl);
         return;
      }
      struct tu_compute_pipeline *scan_cp = container_of(
         tu_pipeline_from_handle(scan_pipe), struct tu_compute_pipeline, base);
      tu_dgc_dispatch_prep_cs<CHIP>(cmd, scan_cp, &mc, sizeof(mc), 1, 1, 1);

      cmd->state.cache.flush_bits |=
         TU_CMD_FLAG_WAIT_FOR_IDLE | TU_CMD_FLAG_CACHE_CLEAN |
         TU_CMD_FLAG_CACHE_INVALIDATE | TU_CMD_FLAG_WAIT_MEM_WRITES |
         TU_CMD_FLAG_WAIT_FOR_ME;
      tu_emit_cache_flush<CHIP>(cmd);
   }

   VkPipeline mesh_pipe = VK_NULL_HANDLE;
   res = get_dgc_pipeline(cmd->device, "tu-dgc-mesh-v2", sizeof(mc),
                          build_dgc_mesh_cs, &mesh_pipe);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      tu_dgc_free_mesh_template(&tmpl);
      return;
   }
   struct tu_compute_pipeline *mesh_cp = container_of(
      tu_pipeline_from_handle(mesh_pipe), struct tu_compute_pipeline, base);
   uint32_t dispatch_cnt = MAX2(max_seq, is_count ? pInfo->maxDrawCount : 0u);
   tu_dgc_dispatch_prep_cs<CHIP>(cmd, mesh_cp, &mc, sizeof(mc),
                                 DIV_ROUND_UP(dispatch_cnt, 64), 1, 1);

   tu_dgc_free_mesh_template(&tmpl);
}

template <chip CHIP>
static void
tu_dgc_preprocess_common(struct tu_cmd_buffer *cmd,
                         const VkGeneratedCommandsInfoEXT *pInfo,
                         const struct tu_indirect_commands_layout *layout,
                         struct tu_indirect_execution_set *ies,
                         bool is_preprocessed,
                         uint64_t override_global_dgc_addr,
                         uint32_t gfx_draw_initiator,
                         uint32_t gfx_vs_dst_off,
                         uint64_t gfx_index_va,
                         uint32_t gfx_max_index_cnt,
                         uint32_t gfx_index_hw_sz,
                         uint32_t cs_ndrange0,
                         uint32_t cs_wge_cntl,
                         uint32_t cs_ndrange7,
                         int32_t cs_drv_ubo_idx)
{
   if (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT ||
       layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT) {
      tu_dgc_preprocess_mesh_impl<CHIP>(cmd, pInfo, layout, is_preprocessed);
      return;
   }

   uint32_t max_seq = pInfo->maxSequenceCount;
   if (max_seq == 0)
      return;

   bool is_compute = (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT);

   /* Resolve IES / static pipeline metadata */
   struct tu_pipeline *explicit_pipe =
      dgc_resolve_pipeline(cmd, pInfo->pNext,
                           is_compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS);

   if (explicit_pipe && is_compute && !ies) {
      struct tu_compute_pipeline *cp = container_of(explicit_pipe, struct tu_compute_pipeline, base);
      struct tu_shader *sh = cp->base.shaders[MESA_SHADER_COMPUTE];
      const struct ir3_shader_variant *v = sh->variant;
      const uint16_t *ls = v->local_size;
      cs_ndrange0 = A6XX_SP_CS_NDRANGE_0_KERNELDIM(3) |
                    A6XX_SP_CS_NDRANGE_0_LOCALSIZEX(ls[0] - 1) |
                    A6XX_SP_CS_NDRANGE_0_LOCALSIZEY(ls[1] - 1) |
                    A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ(ls[2] - 1);
      cs_ndrange7 = A7XX_SP_CS_NDRANGE_7_LOCALSIZEX(ls[0] - 1) |
                    A7XX_SP_CS_NDRANGE_7_LOCALSIZEY(ls[1] - 1) |
                    A7XX_SP_CS_NDRANGE_7_LOCALSIZEZ(ls[2] - 1);
      cs_wge_cntl = tu_dgc_cs_wge_cntl_val<CHIP>(cmd->device, v);
      cs_drv_ubo_idx = ir3_const_state(v)->driver_params_ubo.idx;
   } else if (explicit_pipe && !is_compute && !ies && is_preprocessed) {
      struct tu_graphics_pipeline *gp = container_of(explicit_pipe, struct tu_graphics_pipeline, base);
      bool dyn_pt = false;
      bool is_indexed = layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT ||
                        layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT;
      gfx_draw_initiator = tu_dgc_pipeline_initiator_base(gp, &dyn_pt) |
         CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(is_indexed ? DI_SRC_SEL_DMA : DI_SRC_SEL_AUTO_INDEX);
      const struct tu_shader *vs = gp->base.shaders[MESA_SHADER_VERTEX];
      gfx_vs_dst_off = tu_dgc_vs_params_dst_off(vs);
   }

   uint32_t ib3_off = dgc_calc_ib3_offset_bytes(layout);
   uint32_t ib3_seq_dw = is_compute ? tu_dgc_cs_seq_dwords(layout) : tu_dgc_gfx_seq_dwords(layout);
   uint32_t scratch_off = align(ib3_off + ib3_seq_dw * max_seq * 4u, 64u);

   bool is_indexed = layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT ||
                     layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT;
   bool is_count = layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_COUNT_EXT ||
                   layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT;

   uint32_t dgc_flags =
      (ies ? TU_DGC_FLAG_HAS_IES : 0) |
      (layout->has_index_token ? TU_DGC_FLAG_HAS_INDEX_TOKEN : 0) |
      ((layout->index_mode == VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT)
          ? TU_DGC_FLAG_INDEX_DXGI : 0) |
      (is_indexed ? TU_DGC_FLAG_INDEXED_DRAW : 0) |
      (is_count ? TU_DGC_FLAG_DRAW_COUNT : 0) |
      (pInfo->sequenceCountAddress ? TU_DGC_FLAG_HAS_SEQ_COUNT : 0);

   uint32_t shared_reg = (CHIP >= A8XX)
      ? REG_A8XX_SP_SHARED_CONSTANT_GFX(0)
      : REG_A7XX_SP_SHARED_CONSTANT_GFX(0);
   uint32_t restart_reg = (CHIP >= A8XX)
      ? REG_A8XX_PC_RESTART_INDEX
      : REG_A6XX_PC_RESTART_INDEX;

   uint64_t global_dgc = override_global_dgc_addr
      ? override_global_dgc_addr
      : (is_compute
            ? (cmd->device->global_bo->iova + gb_offset(dgc_bindless_addrs[1]))
            : (cmd->device->global_bo->iova + gb_offset(dgc_bindless_addrs[0])));

   uint32_t sets_vec4s = DIV_ROUND_UP(cmd->device->physical_device->usable_sets * 2, 4);

   struct tu_dgc_prep_consts pc = {
      .indirect_addr = pInfo->indirectAddress,
      .seq_count_addr = pInfo->sequenceCountAddress,
      .preprocess_addr = pInfo->preprocessAddress,
      .ies_table_addr = ies ? ies->gpu_bo->iova : 0,
      .global_dgc_addr = global_dgc,
      .zero_vec4_addr = cmd->device->global_bo->iova + gb_offset(dgc_zero_vec4),
      .static_index_va = gfx_index_va,
      .token_table_addr = layout->tokens_bo->iova,
      .indirect_stride = layout->indirect_stride,
      .max_seq_count = max_seq,
      .max_draw_count = pInfo->maxDrawCount,
      .ib3_seq_dw = ib3_seq_dw,
      .ib3_offset_bytes = ib3_off,
      .scratch_offset_bytes = scratch_off,
      .flags = dgc_flags,
      .ies_max_count = ies ? ies->max_count : 0,
      .ies_token_off = layout->ies_offset,
      .action_token_off = layout->action_offset,
      .index_token_off = layout->index_offset,
      .pc_token_count = layout->pc_token_count,
      .vb_token_count = layout->vb_token_count,
      .shared_const_reg_base = shared_reg,
      .pc_restart_reg = restart_reg,
      .draw_initiator = gfx_draw_initiator,
      .static_max_index_count = gfx_max_index_cnt,
      .static_index_hw_size = gfx_index_hw_sz,
      .vs_params_dst_off = is_compute ? static_cast<uint32_t>(cs_drv_ubo_idx) : gfx_vs_dst_off,
      .cs_ndrange0 = cs_ndrange0,
      .cs_wge_cntl = cs_wge_cntl,
      .cs_ndrange7 = cs_ndrange7,
      .usable_sets_vec4s = static_cast<uint32_t>(A6XX_UBO_1_SIZE(sets_vec4s)),
   };

   VkPipeline prep_pipe = VK_NULL_HANDLE;
   VkResult res = get_dgc_pipeline(
      cmd->device,
      is_compute ? "tu-dgc-cs" : "tu-dgc-gfx",
      sizeof(pc),
      is_compute ? build_dgc_cs_cs : build_dgc_gfx_cs,
      &prep_pipe);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   struct tu_compute_pipeline *prep_cp =
      container_of(tu_pipeline_from_handle(prep_pipe), struct tu_compute_pipeline, base);
   tu_dgc_dispatch_prep_cs<CHIP>(cmd, prep_cp, &pc, sizeof(pc),
                                 DIV_ROUND_UP(max_seq, 64), 1, 1);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdPreprocessGeneratedCommandsEXT(
   VkCommandBuffer commandBuffer,
   const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo,
   VkCommandBuffer stateCommandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_cmd_buffer, state_cmd, stateCommandBuffer);
   VK_FROM_HANDLE(tu_indirect_commands_layout, layout,
                  pGeneratedCommandsInfo->indirectCommandsLayout);
   VK_FROM_HANDLE(tu_indirect_execution_set, ies,
                  pGeneratedCommandsInfo->indirectExecutionSet);

   if (pGeneratedCommandsInfo->maxSequenceCount == 0)
      return;

   bool is_compute = (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT);
   uint32_t gfx_init = 0, gfx_dst_off = 0, gfx_max_idx = 0, gfx_idx_sz = 0;
   uint64_t gfx_idx_va = 0;
   uint32_t cs_nd0 = 0, cs_wge = 0, cs_nd7 = 0;
   int32_t cs_drv = -1;

   struct tu_cmd_buffer *meta_cmd = state_cmd ? state_cmd : cmd;
   if (is_compute) {
      tu_dgc_emit_cs_execute<CHIP>(meta_cmd, ies != NULL, layout->pc_token_count > 0, false,
                                   0, 0, &cs_nd0, &cs_wge, &cs_nd7, &cs_drv);
   } else if (layout->has_action &&
              layout->action_type != VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT &&
              layout->action_type != VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT) {
      bool indexed = layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT ||
                     layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT;
      tu_dgc_emit_gfx_execute<CHIP>(meta_cmd, indexed, ies != NULL, layout->vb_token_count > 0,
                                    layout->pc_token_count > 0, false, 0, 0,
                                    &gfx_init, &gfx_dst_off, &gfx_idx_va,
                                    &gfx_max_idx, &gfx_idx_sz);
   }

   tu_dgc_preprocess_common<CHIP>(
      cmd, pGeneratedCommandsInfo, layout, ies, true, 0,
      gfx_init, gfx_dst_off, gfx_idx_va, gfx_max_idx, gfx_idx_sz,
      cs_nd0, cs_wge, cs_nd7, cs_drv);

   cmd->state.cache.pending_flush_bits |=
      TU_CMD_FLAG_CACHE_CLEAN | TU_CMD_FLAG_ALL_INVALIDATE;
}
TU_GENX(tu_CmdPreprocessGeneratedCommandsEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdExecuteGeneratedCommandsEXT(
   VkCommandBuffer commandBuffer,
   VkBool32 isPreprocessed,
   const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_indirect_commands_layout, layout,
                  pGeneratedCommandsInfo->indirectCommandsLayout);
   VK_FROM_HANDLE(tu_indirect_execution_set, ies,
                  pGeneratedCommandsInfo->indirectExecutionSet);

   uint32_t max_seq = pGeneratedCommandsInfo->maxSequenceCount;
   if (max_seq == 0)
      return;

   uint32_t ib3_off = dgc_calc_ib3_offset_bytes(layout);
   uint32_t ib3_dwords = dgc_calc_ib3_dwords(layout, max_seq, pGeneratedCommandsInfo->maxDrawCount);
   uint64_t ib3_iova = pGeneratedCommandsInfo->preprocessAddress + ib3_off;

   bool is_compute = (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT);
   bool is_mesh = (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT ||
                   layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT);

   uint32_t gfx_init = 0, gfx_dst_off = 0, gfx_max_idx = 0, gfx_idx_sz = 0;
   uint64_t gfx_idx_va = 0;
   uint32_t cs_nd0 = 0, cs_wge = 0, cs_nd7 = 0;
   int32_t cs_drv = -1;

   uint64_t per_call_bindless_iova = 0;

   if (!isPreprocessed) {
      if (ies && !is_mesh) {
         /* Allocate an immutable per-call copy of set_iova in sub_cs so concurrent
          * binning (BV + BR) can execute back-to-back DGC calls without racing on
          * global_bo!
          */
         struct tu_cs_memory bindless_mem;
         if (tu_cs_alloc(&cmd->sub_cs, DIV_ROUND_UP(MAX_SETS * 2, 4), 4, &bindless_mem) == VK_SUCCESS) {
            memcpy(bindless_mem.map,
                   cmd->descriptors[is_compute ? VK_PIPELINE_BIND_POINT_COMPUTE
                                               : VK_PIPELINE_BIND_POINT_GRAPHICS].set_iova,
                   MAX_SETS * sizeof(uint64_t));
            per_call_bindless_iova = bindless_mem.iova;
         }
      }

      if (is_compute) {
         tu_dgc_emit_cs_execute<CHIP>(cmd, ies != NULL, layout->pc_token_count > 0, false,
                                      0, 0, &cs_nd0, &cs_wge, &cs_nd7, &cs_drv);
      } else if (!is_mesh && layout->has_action) {
         bool indexed = layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT ||
                        layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT;
         tu_dgc_emit_gfx_execute<CHIP>(cmd, indexed, ies != NULL, layout->vb_token_count > 0,
                                       layout->pc_token_count > 0, false, 0, 0,
                                       &gfx_init, &gfx_dst_off, &gfx_idx_va,
                                       &gfx_max_idx, &gfx_idx_sz);
      }

      tu_dgc_preprocess_common<CHIP>(
         cmd, pGeneratedCommandsInfo, layout, ies, false, per_call_bindless_iova,
         gfx_init, gfx_dst_off, gfx_idx_va, gfx_max_idx, gfx_idx_sz,
         cs_nd0, cs_wge, cs_nd7, cs_drv);

      /* Sync compute preprocess writes to CP + UCHE/CCHE reads before executing IB3 */
      cmd->state.cache.flush_bits |=
         TU_CMD_FLAG_WAIT_FOR_IDLE |
         TU_CMD_FLAG_CACHE_CLEAN |
         TU_CMD_FLAG_CCHE_INVALIDATE |
         TU_CMD_FLAG_WAIT_MEM_WRITES |
         TU_CMD_FLAG_WAIT_FOR_ME;
      tu_emit_cache_flush<CHIP>(cmd);
   } else {
      /* Even with explicit pipeline barrier from user, ensure CCHE/WFI if needed */
      cmd->state.cache.flush_bits |= TU_CMD_FLAG_CCHE_INVALIDATE | TU_CMD_FLAG_WAIT_FOR_ME;
   }

   if (is_compute) {
      tu_dgc_emit_cs_execute<CHIP>(cmd, ies != NULL,
                                   layout->pc_token_count > 0,
                                   (ies != NULL) && isPreprocessed,
                                   ib3_iova, ib3_dwords,
                                   NULL, NULL, NULL, NULL);
   } else if (is_mesh) {
      struct tu_pipeline *explicit_pipe = dgc_resolve_pipeline(
         cmd, pGeneratedCommandsInfo->pNext, VK_PIPELINE_BIND_POINT_GRAPHICS);
      struct tu_graphics_pipeline *gp = explicit_pipe
         ? container_of(explicit_pipe, struct tu_graphics_pipeline, base)
         : NULL;
      struct tu_shader *ts = gp ? gp->base.shaders[MESA_SHADER_TASK] : cmd->state.shaders[MESA_SHADER_TASK];
      struct tu_shader *ms = gp ? gp->base.shaders[MESA_SHADER_MESH] : cmd->state.shaders[MESA_SHADER_MESH];
      struct tu_shader *fs = gp ? gp->base.shaders[MESA_SHADER_FRAGMENT] : cmd->state.shaders[MESA_SHADER_FRAGMENT];
      bool is_count = (layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT);
      uint32_t max_draws = is_count ? pGeneratedCommandsInfo->maxDrawCount : max_seq;
      uint32_t scratch_off = align(ib3_off + ib3_dwords * 4u, 64u);
      tu_dgc_emit_mesh_execute<CHIP>(cmd, ts, ms, fs,
                                     pGeneratedCommandsInfo->preprocessAddress,
                                     ib3_off, scratch_off, max_draws,
                                     layout->pc_token_count > 0);
   } else if (layout->has_action) {
      bool indexed = layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT ||
                     layout->action_type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT;
      tu_dgc_emit_gfx_execute<CHIP>(cmd, indexed, ies != NULL,
                                    layout->vb_token_count > 0,
                                    layout->pc_token_count > 0,
                                    (ies != NULL) && isPreprocessed,
                                    ib3_iova, ib3_dwords,
                                    NULL, NULL, NULL, NULL, NULL);
   }
}
TU_GENX(tu_CmdExecuteGeneratedCommandsEXT);
