/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK A7xx/A8xx Command Buffer Recording, Hardware Init,
 * Compute Dispatch, Barriers, and Buffer Transfer Engine.
 */

#include "advk_private.h"
#include "common/freedreno_vrs.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"
#include "vk_render_pass.h"

static VkResult
advk_cmd_buffer_create(struct vk_command_pool *pool,
                       VkCommandBufferLevel level,
                       struct vk_command_buffer **cmd_buffer_out)
{
   struct advk_device *dev = container_of(pool->base.device, struct advk_device, vk);
   struct advk_cmd_buffer *cmd = static_cast<struct advk_cmd_buffer *>(
      vk_zalloc(&pool->alloc, sizeof(*cmd), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
   if (!cmd)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult res = vk_command_buffer_init(pool, &cmd->vk, &advk_cmd_buffer_ops, level);
   if (res != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd);
      return res;
   }

   cmd->device = dev;
   cmd->vk.dynamic_graphics_state.vi = &cmd->vi_state;
   cmd->vk.dynamic_graphics_state.ms.sample_locations = &cmd->sample_locations;
   cmd->gfx_push_dirty_dwords = ~0ull;
   cmd->vfd_dirty = true;
   cmd->index_type_dirty = true;
   cmd->is_reset = true;
   advk_cs_init(&cmd->cs, dev, 65536);
   advk_cs_init(&cmd->sub_cs, dev, 65536);
   advk_cs_init(&cmd->draw_cs, dev, 65536);

   *cmd_buffer_out = &cmd->vk;
   return VK_SUCCESS;
}

void
advk_cmd_ref_bo(struct advk_cmd_buffer *cmd, struct advk_bo *bo)
{
   if (!bo)
      return;
   for (uint32_t i = 0; i < cmd->ref_bo_count; i++) {
      if (cmd->ref_bos[i] == bo)
         return;
   }
   if (cmd->ref_bo_count == cmd->ref_bo_capacity) {
      uint32_t new_cap = MAX2(cmd->ref_bo_capacity * 2, 4u);
      auto **nb = static_cast<struct advk_bo **>(
         vk_realloc(&cmd->device->vk.alloc, cmd->ref_bos,
                    new_cap * sizeof(*cmd->ref_bos), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
      if (!nb)
         return;
      cmd->ref_bos = nb;
      cmd->ref_bo_capacity = new_cap;
   }
   p_atomic_inc(&bo->refcnt);
   cmd->ref_bos[cmd->ref_bo_count++] = bo;
}

static void
advk_cmd_release_ref_bos(struct advk_cmd_buffer *cmd)
{
   for (uint32_t i = 0; i < cmd->ref_bo_count; i++)
      advk_bo_unref(cmd->device, cmd->ref_bos[i]);
   cmd->ref_bo_count = 0;
}

static void
advk_cmd_buffer_reset(struct vk_command_buffer *vk_cmd,
                      VkCommandBufferResetFlags flags)
{
   struct advk_cmd_buffer *cmd = container_of(vk_cmd, struct advk_cmd_buffer, vk);
   vk_command_buffer_reset(&cmd->vk);
   advk_cmd_release_ref_bos(cmd);
   advk_cs_reset(&cmd->cs);
   advk_cs_reset(&cmd->sub_cs);
   advk_cs_reset(&cmd->draw_cs);

   cmd->is_reset = true;
   cmd->hw_initialized = false;
   cmd->simultaneous_use = false;
   cmd->ccu_mode = ADVK_CCU_UNKNOWN;
   cmd->pending_flushes = 0;
   cmd->compute_pipeline = NULL;
   cmd->graphics_pipeline = NULL;
   /* Zero descriptor state up to push_desc_shadow (8 KiB each); push_desc_shadow
    * is lazily zeroed by advk_push_desc_prepare_and_upload when push_set.layout != sl. */
   memset(&cmd->compute_desc, 0,
          offsetof(struct advk_descriptor_state, push_desc_shadow));
   memset(&cmd->graphics_desc, 0,
          offsetof(struct advk_descriptor_state, push_desc_shadow));
   cmd->last_cs_desc_valid = false;
   cmd->last_gfx_desc_valid = false;
   cmd->last_op_was_a2d = false;
   cmd->vfd_offsets_valid = false;
   cmd->last_vs_dp_valid = false;
   cmd->last_vs_dp_ubo_idx = -1;
   cmd->last_cb_mrt_count = ADVK_MAX_RTS;
   memset(cmd->push_constants, 0, sizeof(cmd->push_constants));
   cmd->gfx_push_dirty_dwords = ~0ull;
   cmd->compute_pipeline_dirty = false;
   cmd->compute_push_dirty = false;
   cmd->graphics_pipeline_dirty = false;
   cmd->graphics_push_dirty = false;
   cmd->vfd_dirty = true;
   cmd->index_type_dirty = true;
   cmd->need_cache_flush = false;
   cmd->cond_render_active = false;
   cmd->cond_render_inverted = false;
   cmd->cond_render_iova = 0;
   cmd->active_external_queries = 0;
   memset(&cmd->render, 0, sizeof(cmd->render));
   memset(&cmd->vi_state, 0, sizeof(cmd->vi_state));
   memset(&cmd->sample_locations, 0, sizeof(cmd->sample_locations));
   memset(cmd->vbs, 0, sizeof(cmd->vbs));
   cmd->index_iova = 0;
   cmd->index_size = 0;
   cmd->vk.dynamic_graphics_state.vi = &cmd->vi_state;
   cmd->vk.dynamic_graphics_state.ms.sample_locations = &cmd->sample_locations;
}

static void
advk_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd)
{
   struct advk_cmd_buffer *cmd = container_of(vk_cmd, struct advk_cmd_buffer, vk);
   advk_cmd_release_ref_bos(cmd);
   vk_free(&cmd->device->vk.alloc, cmd->ref_bos);
   advk_cs_finish(&cmd->cs);
   advk_cs_finish(&cmd->sub_cs);
   advk_cs_finish(&cmd->draw_cs);
   vk_command_buffer_finish(&cmd->vk);
   vk_free(&cmd->vk.pool->alloc, cmd);
}

const struct vk_command_buffer_ops advk_cmd_buffer_ops = {
   .create = advk_cmd_buffer_create,
   .reset = advk_cmd_buffer_reset,
   .destroy = advk_cmd_buffer_destroy,
};

/* =========================================================================
 * A7xx / A8xx Clean Hardware Initialization
 * ========================================================================= */

template <chip CHIP>
static void
advk_emit_ccu_regs(struct advk_device *dev,
                   struct advk_cs *cs,
                   enum advk_ccu_mode target,
                   bool bv,
                   bool emit_thread_switch)
{
   struct advk_physical_device *pdev = dev->pdev;
   const struct fd6_gmem_config *cfg =
      (CHIP >= A8XX && target == ADVK_CCU_HYBRID_Z)
         ? &pdev->config_hybrid_z
         : ((target == ADVK_CCU_GMEM) ? &pdev->config_gmem : &pdev->config_sysmem);

   if constexpr (CHIP >= A8XX) {
      if (!bv) {
         advk_cs_emit_regs(cs,
            RB_CCU_CACHE_CNTL(CHIP,
               .depth_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->depth_cache_fraction),
               .depth_offset = cfg->depth_ccu_offset,
               .color_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->color_cache_fraction),
               .color_offset = cfg->color_ccu_offset,
            ),
         );
      }
      if (emit_thread_switch)
         advk_cs_emit_thread_control(cs, CP_SET_THREAD_BOTH, false);
      advk_cs_emit_regs(cs,
         VPC_ATTR_BUF_GMEM_SIZE(CHIP, cfg->vpc_attr_buf_size),
         VPC_ATTR_BUF_GMEM_BASE(CHIP, cfg->vpc_attr_buf_offset),
         PC_ATTR_BUF_GMEM_SIZE(CHIP, cfg->vpc_attr_buf_size),
         VPC_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_pos_buf_size),
         VPC_POS_BUF_GMEM_BASE(CHIP, cfg->vpc_pos_buf_offset),
         PC_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_pos_buf_size),
         VPC_BV_POS_BUF_GMEM_BASE(CHIP, cfg->vpc_bv_pos_buf_offset),
         VPC_BV_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_bv_pos_buf_size),
         PC_BV_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_bv_pos_buf_size),
      );
      if (emit_thread_switch)
         advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, false);
   } else {
      if (!bv) {
         bool gmem = (target == ADVK_CCU_GMEM);
         enum a6xx_ccu_cache_size color_frac = static_cast<enum a6xx_ccu_cache_size>(
            gmem ? pdev->info->props.gmem_ccu_color_cache_fraction
                 : pdev->info->props.sysmem_ccu_color_cache_fraction);
         uint32_t ccu_val =
            A7XX_RB_CCU_CACHE_CNTL_DEPTH_OFFSET_HI(cfg->depth_ccu_offset >> 21) |
            A7XX_RB_CCU_CACHE_CNTL_COLOR_OFFSET_HI(cfg->color_ccu_offset >> 21) |
            A7XX_RB_CCU_CACHE_CNTL_DEPTH_CACHE_SIZE(static_cast<enum a6xx_ccu_cache_size>(cfg->depth_cache_fraction)) |
            A7XX_RB_CCU_CACHE_CNTL_DEPTH_OFFSET(cfg->depth_ccu_offset) |
            A7XX_RB_CCU_CACHE_CNTL_COLOR_CACHE_SIZE(color_frac) |
            A7XX_RB_CCU_CACHE_CNTL_COLOR_OFFSET(cfg->color_ccu_offset);
         advk_cs_emit_write_reg(cs, REG_A7XX_RB_CCU_CACHE_CNTL, ccu_val);
      }
      if (pdev->info->props.has_gmem_vpc_attr_buf) {
         if (emit_thread_switch)
            advk_cs_emit_thread_control(cs, CP_SET_THREAD_BOTH, false);
         advk_cs_emit_regs(cs,
            VPC_ATTR_BUF_GMEM_SIZE(CHIP, cfg->vpc_attr_buf_size),
            VPC_ATTR_BUF_GMEM_BASE(CHIP, cfg->vpc_attr_buf_offset),
            PC_ATTR_BUF_GMEM_SIZE(CHIP, cfg->vpc_attr_buf_size),
         );
         if (emit_thread_switch)
            advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, false);
      }
   }
}

template <chip CHIP>
static void
advk_emit_ccu_config_hw(struct advk_cmd_buffer *cmd,
                        enum advk_ccu_mode target,
                        bool in_both_thread = false)
{
   /* Secondary command buffers execute inside IB2 where CP_SET_THREAD_CONTROL
    * is illegal; the primary CB ensures Sysmem CCU before ExecuteCommands. */
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return;

   enum advk_ccu_mode prev = cmd->ccu_mode;
   if (prev == target)
      return;
   cmd->ccu_mode = target;

   struct advk_cs *cs = &cmd->cs;
   bool disable_cb = (cmd->device->instance->debug_flags & ADVK_DEBUG_CONCB) == 0;

   if (!in_both_thread && prev != ADVK_CCU_UNKNOWN)
      advk_cs_emit_wfi(cs);

   advk_emit_ccu_regs<CHIP>(cmd->device, cs, target, /*bv=*/false,
                            /*emit_thread_switch=*/(!in_both_thread && !disable_cb));
}

void
advk_emit_ccu_config_mode(struct advk_cmd_buffer *cmd, enum advk_ccu_mode mode)
{
   ADVK_CALLX(cmd->device, advk_emit_ccu_config_hw)(cmd, mode, false);
}

void
advk_emit_ccu_config(struct advk_cmd_buffer *cmd, bool gmem)
{
   advk_emit_ccu_config_mode(cmd, gmem ? ADVK_CCU_GMEM : ADVK_CCU_SYSMEM);
}

template <chip CHIP>
static void
advk_emit_static_regs(struct advk_device *dev,
                      struct advk_cs *cs,
                      bool bv,
                      bool emit_thread_switch)
{
   struct advk_physical_device *pdev = dev->pdev;

   if (!bv) {
      if constexpr (CHIP == A7XX) {
         advk_cs_emit_regs(cs, RB_CCU_CNTL(A7XX,
            .gmem_fast_clear_disable = !pdev->info->props.has_gmem_fast_clear,
            .concurrent_resolve = pdev->info->props.concurrent_resolve,
         ));
      }

      /* Emit silicon-specific magic register table (BR-only on A7XX because it
       * contains non-context chicken bits; on A8XX emit RB_* in BR and GRAS/SP/
       * TPL1/PC context regs in BOTH/BV below). */
      if constexpr (CHIP < A8XX) {
         for (unsigned i = 0; i < ARRAY_SIZE(pdev->info->magic_raw); i++) {
            uint32_t reg = pdev->info->magic_raw[i].reg;
            uint32_t val = pdev->info->magic_raw[i].value;
            if (!reg)
               break;
            switch (reg) {
            case REG_A6XX_TPL1_DBG_ECO_CNTL:
               val = (val & ~A6XX_TPL1_DBG_ECO_CNTL_LINEAR_MIPMAP_FALLBACK_IN_BLOCKS) |
                     (pdev->info->props.supports_linear_mipmap_threshold_in_blocks
                         ? A6XX_TPL1_DBG_ECO_CNTL_LINEAR_MIPMAP_FALLBACK_IN_BLOCKS
                         : 0);
               break;
            case REG_A6XX_TPL1_DBG_ECO_CNTL1:
               val = (val & ~A6XX_TPL1_DBG_ECO_CNTL1_TP_UBWC_FLAG_HINT) |
                     (pdev->info->props.enable_tp_ubwc_flag_hint
                         ? A6XX_TPL1_DBG_ECO_CNTL1_TP_UBWC_FLAG_HINT
                         : 0);
               break;
            case REG_A6XX_SP_CHICKEN_BITS:
               val = (val & ~A6XX_SP_CHICKEN_BITS_EOLM_ENABLE) |
                     (pdev->info->props.has_eolm_eogm
                         ? A6XX_SP_CHICKEN_BITS_EOLM_ENABLE
                         : 0);
               break;
            }
            advk_cs_emit_write_reg(cs, reg, val);
         }
         advk_cs_emit_regs(cs, A6XX_TPL1_PS_ROTATION_CNTL(0));
      } else {
         for (unsigned i = 0; i < ARRAY_SIZE(pdev->info->magic_raw); i++) {
            uint32_t reg = pdev->info->magic_raw[i].reg;
            uint32_t val = pdev->info->magic_raw[i].value;
            if (!reg)
               break;
            if (reg >= 0x8800 && reg < 0x9000)
               advk_cs_emit_write_reg(cs, reg, val);
         }
      }

      /* BR-only RB static regs. */
      advk_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_8818, 0);
      advk_cs_emit_regs(cs,
         A6XX_RB_MODE_CNTL(0x10),
         A6XX_RB_ALPHA_TEST_CNTL(),
         RB_A2D_DEST_BUFFER_ARRAY_PITCH(CHIP, 0),
      );
      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs,
            RB_RESOLVE_GMEM_DIMENSION(CHIP, .width = 0, .height = 0),
            RB_RESOLVE_GMEM_BUFFER_CNTL(CHIP, .full_in_gmem = false),
            RB_RESOLVE_GMEM_PARTITION(CHIP, 0),
            RB_RESOLVE_CNTL_4(CHIP, 0),
         );
      }
   }

   /* Context-banked SP / TPL1 / VPC / VFD / PC / GRAS static state executed
    * independently by BOTH BV and BR (zero WFI, zero CCU, zero RB!). */
   if (emit_thread_switch)
      advk_cs_emit_thread_control(cs, CP_SET_THREAD_BOTH, false);

   if constexpr (CHIP >= A8XX) {
      for (unsigned i = 0; i < ARRAY_SIZE(pdev->info->magic_raw); i++) {
         uint32_t reg = pdev->info->magic_raw[i].reg;
         uint32_t val = pdev->info->magic_raw[i].value;
         if (!reg)
            break;
         if (reg < 0x8800 || reg >= 0x9000)
            advk_cs_emit_write_reg(cs, reg, val);
      }
   }

   advk_cs_emit_write_reg(cs, REG_A6XX_SP_UNKNOWN_A9A8, 0);
   if constexpr (CHIP < A8XX) {
      advk_cs_emit_regs(cs, A6XX_TPL1_PS_ROTATION_CNTL(0));
   }
   advk_cs_emit_regs(cs,
      A6XX_SP_PERFCTR_SHADER_MASK(
         .vs = true, .hs = true, .ds = true,
         .gs = true, .fs = true, .cs = true,
      ),
      SP_GFX_USIZE(CHIP, 0),
      A6XX_TPL1_PS_SWIZZLE_CNTL(0),
      A6XX_SP_MODE_CNTL(
         .constant_demotion_enable = true,
         .isammode = ISAMMODE_GL,
         .shared_consts_enable = false,
      ),
      A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true),
      A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS),
      GRAS_MODE_CNTL(CHIP, 0x2),
      VPC_REPLACE_MODE_CNTL(CHIP, false),
      VPC_ROTATION_CNTL(CHIP),
      VPC_SO_OVERRIDE(CHIP, true),
      GRAS_SC_SCREEN_SCISSOR_CNTL(CHIP),
      SP_REG_PROG_ID_3(CHIP, .dword = 0xfc),
      A6XX_TPL1_GFX_BORDER_COLOR_BASE(.qword = advk_global_iova(dev, bcolor_builtin)),
      A6XX_TPL1_CS_BORDER_COLOR_BASE(.qword = advk_global_iova(dev, bcolor_builtin)),
      PC_HS_BUFFER_SIZE(CHIP, 0x20000),
      PC_TF_BUFFER_SIZE(CHIP, 0x10000),
      A6XX_SP_PS_CNTL_0(),
      SP_VS_CONST_CONFIG(CHIP, .constlen = 8, .enabled = true),
      VPC_MESH_CNTL(CHIP, 0),
   );

   if (pdev->info->props.has_attachment_shading_rate) {
      for (int i = 0; i < 2; i++) {
         advk_cs_emit_regs(cs, GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(CHIP, i, fd_gras_shading_rate_lut(i)));
      }
   }

   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs,
         TPL1_MODE_CNTL(CHIP,
            .isammode = ISAMMODE_GL,
            .texcoordroundmode = COORD_TRUNCATE,
            .arraycoordroundmode = COORD_ROUND_NEAREST_EVEN,
            .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
            .destdatatypeoverride = true,
            .clamp_disable = true,
         ),
         SP_ALPHA_TEST_CNTL(CHIP, 0),
         SP_PS_HYSTERESIS(CHIP, 0xc00),
         SP_VS_HYSTERESIS(CHIP, 0x400),
         SP_CS_HYSTERESIS(CHIP, 0),
      );
   } else {
      advk_cs_emit_regs(cs,
         TPL1_MODE_CNTL(CHIP,
            .isammode = ISAMMODE_GL,
            .texcoordroundmode = COORD_TRUNCATE,
            .arraycoordroundmode = COORD_ROUND_NEAREST_EVEN,
            .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
            .destdatatypeoverride = true,
            .clamp_disable = true,
         ),
         TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 0, 0),
         TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 1, 0x3fe05ff4),
         TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 2, 0x3fa0ebee),
         TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 3, 0x3f5193ed),
         TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 4, 0x3f0243f0),
      );
   }
}

/* Pre-baked BIN_PREAMBLE executed by SQE between bins after KGSL L1 preemption
 * with skipsaverestore (matches Turnip tu_emit_bin_preamble). */
template <chip CHIP>
static void
advk_emit_bin_preamble_cs(struct advk_device *dev,
                          struct advk_cs *cs,
                          bool bv,
                          bool hybrid_z)
{
   advk_emit_static_regs<CHIP>(dev, cs, bv, /*emit_thread_switch=*/false);
   advk_emit_ccu_regs<CHIP>(dev, cs,
                            hybrid_z ? ADVK_CCU_HYBRID_Z : ADVK_CCU_GMEM,
                            bv, /*emit_thread_switch=*/false);
   advk_cs_emit_regs(cs,
      GRAS_LRZ_BUFFER_BASE(CHIP, .qword = 0),
      GRAS_LRZ_BUFFER_PITCH(CHIP),
      A6XX_GRAS_LRZ_VIEW_INFO(),
      A6XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE(.qword = 0),
      GRAS_LRZ_DEPTH_BUFFER_INFO(CHIP),
      GRAS_LRZ_CNTL2(CHIP),
      GRAS_LRZ_CB_CNTL(CHIP),
      GRAS_LRZ_CNTL(CHIP),
      GRAS_QUALITY_BUFFER_BASE(CHIP, .qword = 0),
   );
   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs, GRAS_LRZ_BUFFER_SLICE_PITCH(CHIP));
   }
   advk_cs_emit_bindless_invalidate<CHIP>(cs, true, true);
   if (!bv) {
      advk_cs_emit_regs(cs,
         A6XX_RB_LRZ_CNTL(),
         RB_LRZ_CNTL2(CHIP),
         A6XX_RB_SAMPLE_COUNTER_CNTL(),
         A6XX_RB_SAMPLE_COUNTER_BASE(.qword = 0),
      );
      if constexpr (CHIP >= A8XX) {
         if (hybrid_z) {
            advk_cs_emit_regs(cs,
               RB_BUFFER_CNTL(CHIP,
                  .rt0_sysmem = true,
                  .rt1_sysmem = true,
                  .rt2_sysmem = true,
                  .rt3_sysmem = true,
                  .rt4_sysmem = true,
                  .rt5_sysmem = true,
                  .rt6_sysmem = true,
                  .rt7_sysmem = true,
                  .z_full_in_gmem = true,
                  .s_full_in_gmem = true,
               ),
            );
         } else {
            advk_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP, 0x0));
         }
      } else {
         advk_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP, 0x0));
      }
      advk_cs_emit_regs(cs, RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_GMEM));
   }
}

void
advk_emit_set_bin_preamble(struct advk_cs *cs, struct advk_device *dev, bool hybrid_z)
{
   uint64_t iova = hybrid_z ? dev->bin_preamble_hybrid_z_iova : dev->bin_preamble_gmem_iova;
   uint32_t dwords = hybrid_z ? dev->bin_preamble_hybrid_z_dwords : dev->bin_preamble_gmem_dwords;
   if (!dwords)
      return;
   advk_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
   advk_cs_emit_qw(cs, iova);
   advk_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(dwords) |
                    CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));
}

template <chip CHIP>
static void
advk_emit_init_hw_cs(struct advk_device *dev, struct advk_cs *cs)
{
   uint64_t seqno_va = advk_global_iova(dev, seqno_dummy);
   bool disable_cb = (dev->instance->debug_flags & ADVK_DEBUG_CONCB) == 0;

   /* Initialize BOTH BV and BR context state cleanly (matching Turnip tu_init_hw)
    * so BV never retains stale preemption/amble/LRZ state from another process
    * even when serial binning (disable_cb) is active. */
   advk_cs_emit_thread_control(cs, CP_SET_THREAD_BOTH, false);

   /* Clear residual context caches cleanly (matches Turnip tu_init_hw).
    * IMPORTANT: NEVER emit FD_LRZ_FLUSH here — GRAS_LRZ_FAST_CLEAR_BUFFER_BASE
    * may still hold a freed depth image VA from a previous CB, causing UCHE
    * write translation faults at base + 0x2000 + slice*0x40 (e.g. ...080)! */
   advk_cs_emit_regs(cs,
      GRAS_LRZ_BUFFER_BASE(CHIP, .qword = 0),
      A6XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE(.qword = 0),
      GRAS_LRZ_CNTL(CHIP),
      GRAS_LRZ_CNTL2(CHIP),
      GRAS_QUALITY_BUFFER_BASE(CHIP, .qword = 0),
   );
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_LRZ_INVALIDATE);
   advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_INVALIDATE);
   advk_cs_emit_wfi(cs);
   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_pkt7(cs, CP_CCHE_INVALIDATE, 0);
   }

   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true, .hs_state = true, .ds_state = true,
         .gs_state = true, .fs_state = true, .cs_state = true,
      ));
   } else {
      advk_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true, .hs_state = true, .ds_state = true,
         .gs_state = true, .fs_state = true, .cs_state = true,
         .cs_uav = true, .gfx_uav = true,
         .cs_bindless = 0xff, .gfx_bindless = 0xff,
      ));
   }
   advk_cs_emit_bindless_invalidate<CHIP>(cs, true, true);
   advk_cs_emit_wfi(cs);

   /* Emit BR-only RB regs first, then context-banked regs in BOTH (advk_emit_static_regs
    * switches to CP_SET_THREAD_BOTH when emit_thread_switch=true). */
   advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, false);
   advk_cs_emit_regs(cs,
      A6XX_RB_LRZ_CNTL(),
      RB_LRZ_CNTL2(CHIP),
      A6XX_RB_SAMPLE_COUNTER_CNTL(),
      A6XX_RB_SAMPLE_COUNTER_BASE(.qword = 0),
   );
   advk_emit_static_regs<CHIP>(dev, cs, /*bv=*/false, /*emit_thread_switch=*/true);

   /* Disable all residual CP draw state groups, IB2 skipping, and draw predication
    * on BOTH BV and BR. */
   advk_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
   advk_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                    CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                    CP_SET_DRAW_STATE__0_GROUP_ID(0));
   advk_cs_emit_qw(cs, 0);

   advk_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   advk_cs_emit(cs, 0);

   advk_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_GLOBAL, 1);
   advk_cs_emit(cs, 0);

   advk_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_LOCAL, 1);
   advk_cs_emit(cs, 0);

   advk_cs_emit_bv_br_offset(cs, 1u);

   /* Install BIN_PREAMBLE for KGSL L1 preemption (skipsaverestore) unconditionally
    * on BOTH BR and BV (matches Turnip tu_init_hw). */
   advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, false);
   advk_emit_set_bin_preamble(cs, dev, /*hybrid_z=*/false);
   if (dev->bin_preamble_bv_dwords > 0) {
      advk_cs_emit_thread_control(cs, CP_SET_THREAD_BV, false);
      advk_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      advk_cs_emit_qw(cs, dev->bin_preamble_bv_iova);
      advk_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(dev->bin_preamble_bv_dwords) |
                       CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));
   }

   /* Disable switch-back/switch-away pre/post amble IBs on BOTH threads. */
   advk_cs_emit_thread_control(cs, CP_SET_THREAD_BOTH, false);
   static const enum amble_type ambles[2] = {
      PREAMBLE_AMBLE_TYPE, POSTAMBLE_AMBLE_TYPE
   };
   for (unsigned i = 0; i < 2; i++) {
      advk_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      advk_cs_emit_qw(cs, 0);
      advk_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(0) |
                       CP_SET_AMBLE_2_TYPE(ambles[i]));
   }

   /* Default execution thread is BR (serial unless ADVK_DEBUG=concb). */
   advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, disable_cb);
}

void
advk_build_init_ib(struct advk_device *dev)
{
   /* Build pre-baked BIN_PREAMBLE IBs inside global_bo first so init_ib can
    * embed their IOVAs directly in CP_SET_AMBLE(BIN_PREAMBLE_AMBLE_TYPE). */
   uint32_t *base = dev->global_map->bin_preamble_data;
   uint64_t base_iova = advk_global_iova(dev, bin_preamble_data);
   uint32_t cap = ARRAY_SIZE(dev->global_map->bin_preamble_data);
   uint32_t off = 0;

   auto bake_preamble = [&](bool bv, bool hybrid_z,
                            uint64_t *out_iova, uint32_t *out_dwords) {
      off = align(off, 16u);
      struct advk_cs pcs = {};
      pcs.device = dev;
      pcs.start = base + off;
      pcs.cur = pcs.start;
      pcs.end = base + cap;
      ADVK_CALLX(dev, advk_emit_bin_preamble_cs)(dev, &pcs, bv, hybrid_z);
      uint32_t dw = (uint32_t)(pcs.cur - pcs.start);
      assert(off + dw <= cap);
      *out_iova = base_iova + (uint64_t)off * sizeof(uint32_t);
      *out_dwords = dw;
      off += dw;
   };

   bake_preamble(/*bv=*/false, /*hybrid_z=*/false,
                 &dev->bin_preamble_gmem_iova, &dev->bin_preamble_gmem_dwords);
   if (dev->pdev->chip >= A8XX && dev->pdev->usable_gmem_size_hybrid_z > 0) {
      bake_preamble(/*bv=*/false, /*hybrid_z=*/true,
                    &dev->bin_preamble_hybrid_z_iova, &dev->bin_preamble_hybrid_z_dwords);
   }
   if (dev->pdev->info->props.has_bv) {
      bake_preamble(/*bv=*/true, /*hybrid_z=*/false,
                    &dev->bin_preamble_bv_iova, &dev->bin_preamble_bv_dwords);
   }

   struct advk_cs tmp = {};
   tmp.device = dev;
   tmp.start = dev->init_ib_dwords;
   tmp.cur = dev->init_ib_dwords;
   tmp.end = dev->init_ib_dwords + ARRAY_SIZE(dev->init_ib_dwords);
   ADVK_CALLX(dev, advk_emit_init_hw_cs)(dev, &tmp);
   dev->init_ib_count = (uint32_t)(tmp.cur - dev->init_ib_dwords);
   assert(dev->init_ib_count <= ARRAY_SIZE(dev->init_ib_dwords));
}

/* =========================================================================
 * Command Buffer Lifecycle
 * ========================================================================= */

VKAPI_ATTR VkResult VKAPI_CALL
advk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                        const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);

   if (!cmd->is_reset)
      advk_cmd_buffer_reset(&cmd->vk, 0);
   cmd->is_reset = false;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   cmd->simultaneous_use =
      (pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) != 0;

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      struct advk_device *dev = cmd->device;
      if (dev->init_ib_count > 0 && advk_cs_ensure(&cmd->cs, dev->init_ib_count)) {
         memcpy(cmd->cs.cur, dev->init_ib_dwords,
                dev->init_ib_count * sizeof(uint32_t));
         cmd->cs.cur += dev->init_ib_count;
      }
      cmd->hw_initialized = true;
   } else if ((pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) &&
              pBeginInfo->pInheritanceInfo) {
      const VkCommandBufferInheritanceRenderingInfo *iri =
         vk_get_command_buffer_inheritance_rendering_info(cmd->vk.level, pBeginInfo);
      if (iri) {
         struct advk_render_state *rs = &cmd->render;
         memset(rs, 0, sizeof(*rs));
         rs->active = true;
         rs->use_gmem = false;
         rs->inherited = true;
         rs->view_mask = iri->viewMask;
         rs->samples = MAX2((uint32_t)iri->rasterizationSamples, 1u);
         rs->layer_count = rs->view_mask ? (uint32_t)util_last_bit(rs->view_mask) : 1u;
         rs->color_count = MIN2(iri->colorAttachmentCount, (uint32_t)ADVK_MAX_RTS);
         for (uint32_t i = 0; i < rs->color_count; i++) {
            rs->color_formats[i] = iri->pColorAttachmentFormats
                                      ? iri->pColorAttachmentFormats[i]
                                      : VK_FORMAT_UNDEFINED;
         }
         rs->depth_format = iri->depthAttachmentFormat;
         rs->stencil_format = iri->stencilAttachmentFormat;
      }
      const VkRenderingAttachmentLocationInfo *rli =
         vk_get_command_buffer_rendering_attachment_location_info(cmd->vk.level, pBeginInfo);
      if (rli)
         vk_cmd_set_rendering_attachment_locations(&cmd->vk, rli);
      const VkCommandBufferInheritanceConditionalRenderingInfoEXT *cri =
         vk_find_struct_const(pBeginInfo->pInheritanceInfo->pNext,
                              COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT);
      if (cri && cri->conditionalRenderingEnable)
         cmd->cond_render_active = true;
      const VkCustomResolveCreateInfoEXT *crc =
         vk_find_struct_const(pBeginInfo->pInheritanceInfo->pNext,
                              CUSTOM_RESOLVE_CREATE_INFO_EXT);
      if (crc && crc->customResolve) {
         struct advk_render_state *rs = &cmd->render;
         rs->samples = 1;
         rs->custom_resolve_pass = true;
         rs->in_custom_resolve = true;
         rs->color_count = MIN2(crc->colorAttachmentCount, (uint32_t)ADVK_MAX_RTS);
         for (uint32_t i = 0; i < rs->color_count; i++) {
            rs->color_formats[i] = crc->pColorAttachmentFormats
                                      ? crc->pColorAttachmentFormats[i]
                                      : VK_FORMAT_UNDEFINED;
         }
         rs->depth_format = crc->depthAttachmentFormat;
         rs->stencil_format = crc->stencilAttachmentFormat;
      }
   }

   return VK_SUCCESS;
}

template <chip CHIP>
static void
advk_emit_end_flush(struct advk_cmd_buffer *cmd)
{
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   bool disable_cb = (cmd->device->instance->debug_flags & ADVK_DEBUG_CONCB) == 0;
   uint32_t pf = cmd->pending_flushes;
   if (pf & ADVK_FLUSH_CCU_COLOR)
      advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_COLOR);
   if (pf & ADVK_FLUSH_CCU_DEPTH)
      advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_DEPTH);
   if (pf & ADVK_FLUSH_BLIT_CACHE)
      advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CCU_CLEAN_BLIT_CACHE);
   advk_cs_emit_event<CHIP>(&cmd->cs, seqno_va, FD_CACHE_CLEAN);
   advk_cs_emit_wfi(&cmd->cs);
   if (!disable_cb && cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      advk_cs_emit_thread_control(&cmd->cs, CP_SET_THREAD_BR, false, true);
   cmd->pending_flushes = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
advk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);

   if (cmd->need_cache_flush || (cmd->pending_flushes & ADVK_FLUSH_WRITE_MASK)) {
      ADVK_CALLX(cmd->device, advk_emit_end_flush)(cmd);
      cmd->need_cache_flush = false;
      cmd->pending_flushes = 0;
   }

   advk_cs_end_entry(&cmd->cs);
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   if (cmd->cs.status != VK_SUCCESS)
      return cmd->cs.status;
   if (cmd->sub_cs.status != VK_SUCCESS)
      return cmd->sub_cs.status;
   return cmd->draw_cs.status;
}

/* =========================================================================
 * Pipeline, Descriptor & Push Constant Binding
 * ========================================================================= */

VKAPI_ATTR void VKAPI_CALL
advk_CmdBindPipeline(VkCommandBuffer commandBuffer,
                     VkPipelineBindPoint pipelineBindPoint,
                     VkPipeline _pipeline)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_pipeline, pipe, _pipeline);

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
      if (cmd->compute_pipeline != pipe) {
         cmd->compute_pipeline = pipe;
         cmd->compute_pipeline_dirty = true;
         cmd->compute_push_dirty = true;
         cmd->compute_desc.dirty = true;
      }
   } else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      if (cmd->graphics_pipeline != pipe) {
         cmd->graphics_pipeline = pipe;
         cmd->graphics_pipeline_dirty = true;
         cmd->graphics_push_dirty = true;
         cmd->graphics_desc.dirty = true;
         cmd->vfd_dirty = true;
      }
      if (pipe)
         vk_cmd_set_dynamic_graphics_state(&cmd->vk, &pipe->dynamic_state);
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBindDescriptorSets2(VkCommandBuffer commandBuffer,
                            const VkBindDescriptorSetsInfo *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);

   bool bind_compute =
      (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
   bool bind_graphics =
      (pBindDescriptorSetsInfo->stageFlags & ~VK_SHADER_STAGE_COMPUTE_BIT) != 0;

   struct advk_descriptor_state *targets[2];
   uint32_t target_count = 0;
   if (bind_compute)
      targets[target_count++] = &cmd->compute_desc;
   if (bind_graphics)
      targets[target_count++] = &cmd->graphics_desc;

   for (uint32_t t = 0; t < target_count; t++) {
      struct advk_descriptor_state *ds = targets[t];
      uint32_t dyn_cursor = 0;
      bool changed = false;
      for (uint32_t i = 0; i < pBindDescriptorSetsInfo->descriptorSetCount; i++) {
         uint32_t set_idx = pBindDescriptorSetsInfo->firstSet + i;
         if (set_idx >= ADVK_MAX_SETS)
            continue;
         VK_FROM_HANDLE(advk_descriptor_set, set,
                        pBindDescriptorSetsInfo->pDescriptorSets[i]);
         if (ds->sets[set_idx] != set) {
            ds->sets[set_idx] = set;
            changed = true;
         }
         uint32_t n_dyn = set ? set->layout->dynamic_count : 0;
         n_dyn = MIN2(n_dyn, (uint32_t)ADVK_MAX_DYNAMIC_BUFFERS);
         if (ds->dynamic_offset_count[set_idx] != n_dyn) {
            ds->dynamic_offset_count[set_idx] = n_dyn;
            changed = true;
         }
         for (uint32_t d = 0; d < n_dyn; d++) {
            uint32_t new_off = (dyn_cursor < pBindDescriptorSetsInfo->dynamicOffsetCount)
                                  ? pBindDescriptorSetsInfo->pDynamicOffsets[dyn_cursor++]
                                  : 0;
            if (ds->dynamic_offsets[set_idx][d] != new_off) {
               ds->dynamic_offsets[set_idx][d] = new_off;
               changed = true;
            }
         }
      }
      if (changed)
         ds->dirty = true;
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdPushConstants2(VkCommandBuffer commandBuffer,
                       const VkPushConstantsInfo *pPushConstantsInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (pPushConstantsInfo->offset >= ADVK_MAX_PUSH_CONSTANTS)
      return;
   uint32_t copy_size = MIN2(pPushConstantsInfo->size,
                             (uint32_t)ADVK_MAX_PUSH_CONSTANTS - pPushConstantsInfo->offset);
   if (copy_size == 0)
      return;
   memcpy(cmd->push_constants + pPushConstantsInfo->offset,
          pPushConstantsInfo->pValues, copy_size);
   uint32_t lo_dw = pPushConstantsInfo->offset / 4u;
   uint32_t hi_dw = MIN2(DIV_ROUND_UP(pPushConstantsInfo->offset + copy_size, 4u),
                         (uint32_t)(ADVK_MAX_PUSH_CONSTANTS / 4u));
   if (hi_dw > lo_dw) {
      uint32_t cnt = hi_dw - lo_dw;
      uint64_t mask = (cnt >= 64u) ? ~0ull : (((1ull << cnt) - 1ull) << lo_dw);
      cmd->gfx_push_dirty_dwords |= mask;
   }
   cmd->compute_push_dirty = true;
   cmd->graphics_push_dirty = true;
}

/* =========================================================================
 * Synchronization Barriers
 * ========================================================================= */

template <chip CHIP>
static void
advk_emit_barrier_hw_ex(struct advk_cmd_buffer *cmd,
                        bool flush_cache,
                        bool inv_cache,
                        bool wfi,
                        bool sync_bv,
                        uint32_t flush_mask,
                        uint32_t inv_mask,
                        bool need_wfm)
{
   struct advk_cs *cs = advk_draw_cs(cmd);
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   bool disable_cb = (cmd->device->instance->debug_flags & ADVK_DEBUG_CONCB) == 0;
   if (cmd->render.active) {
      /* Subpass self-dependency barrier: demote GMEM pass to single-pass
       * Sysmem replay and clean CCU so subsequent subpassLoad/txf reads see
       * prior color/depth/stencil writes coherently. */
      if (cmd->render.use_gmem)
         cmd->render.force_sysmem = true;
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_DEPTH);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_CLEAN);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_INVALIDATE);
      advk_cs_emit_wfi(cs);
      return;
   }

   /* Normalize legacy producers that only set need_cache_flush (compute
    * dispatch, CP_MEMCPY/CP_MEM_WRITE) into explicit UCHE write bits. */
   if (cmd->need_cache_flush && (cmd->pending_flushes & ADVK_FLUSH_WRITE_MASK) == 0) {
      cmd->pending_flushes |= ADVK_FLUSH_UCHE |
                              ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
   }
   cmd->last_op_was_a2d = false;

   bool emitted_any = false;
   bool cleaned_ccu_color = false;
   bool cleaned_ccu_depth = false;
   bool cleaned_blit = false;
   if (flush_cache) {
      uint32_t pf = cmd->pending_flushes;
      /* Secondary CBs don't observe prior primary writes, so flush requested bits. */
      uint32_t todo = (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                         ? (pf & flush_mask)
                         : flush_mask;
      if (todo & ADVK_FLUSH_CCU_COLOR) {
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
         cleaned_ccu_color = true;
         emitted_any = true;
      }
      if (todo & ADVK_FLUSH_CCU_DEPTH) {
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_DEPTH);
         cleaned_ccu_depth = true;
         emitted_any = true;
      }
      if (todo & ADVK_FLUSH_BLIT_CACHE) {
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_BLIT_CACHE);
         cleaned_blit = true;
         emitted_any = true;
      }
      /* Adreno ubwc_coherency_quirk: also clean UCHE when cleaning CCU for
       * UCHE consumers, or whenever UCHE writes are pending. */
      bool clean_uche =
         (todo & ADVK_FLUSH_UCHE) != 0 ||
         ((todo & (ADVK_FLUSH_CCU_COLOR | ADVK_FLUSH_CCU_DEPTH)) != 0 &&
          (inv_mask & ADVK_INV_UCHE) != 0 &&
          cmd->device->pdev->info->props.ubwc_coherency_quirk);
      if (clean_uche) {
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_CLEAN);
         emitted_any = true;
      }
      cmd->pending_flushes &= ~(todo | (clean_uche ? ADVK_FLUSH_UCHE : 0u));
      if ((cmd->pending_flushes & ADVK_FLUSH_WRITE_MASK) == 0)
         cmd->need_cache_flush = false;
   }
   bool inv_cche = false;
   if (inv_cache) {
      uint32_t pf = cmd->pending_flushes;
      /* UCHE is coherent across UCHE writers and UCHE readers (matching Turnip
       * tu_flush_for_access): only invalidate UCHE L2 when a non-UCHE writer
       * (CCU/Blit/CP/Host) wrote data or on secondary CBs; for coherent
       * UCHE->UCHE barriers, invalidate only CCHE after WFI. */
      bool cleaned_non_uche = cleaned_ccu_color || cleaned_ccu_depth || cleaned_blit;
      uint32_t inv_all = inv_mask & ADVK_INV_ALL_MASK;
      uint32_t todo = (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cleaned_non_uche)
                         ? (pf & inv_all)
                         : inv_all;
      /* Adreno HW rule (matches Turnip tu6_emit_flushes): never invalidate CCU
       * while it still holds dirty data — always clean before invalidating. */
      if (todo & ADVK_INV_CCU_COLOR) {
         if (!cleaned_ccu_color && (cmd->pending_flushes & ADVK_FLUSH_CCU_COLOR)) {
            advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_COLOR);
            cmd->pending_flushes &= ~ADVK_FLUSH_CCU_COLOR;
         }
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_COLOR);
         emitted_any = true;
      }
      if (todo & ADVK_INV_CCU_DEPTH) {
         if (!cleaned_ccu_depth && (cmd->pending_flushes & ADVK_FLUSH_CCU_DEPTH)) {
            advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_CLEAN_DEPTH);
            cmd->pending_flushes &= ~ADVK_FLUSH_CCU_DEPTH;
         }
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CCU_INVALIDATE_DEPTH);
         emitted_any = true;
      }
      if (todo & ADVK_INV_UCHE) {
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_INVALIDATE);
         emitted_any = true;
      } else if constexpr (CHIP >= A7XX) {
         if (inv_mask & ADVK_INV_UCHE)
            inv_cche = true;
      }
      if (inv_mask & ADVK_INV_BINDLESS) {
         advk_cs_emit_bindless_invalidate<CHIP>(cs, true, true);
         emitted_any = true;
      }
      cmd->pending_flushes &= ~todo;
      if ((cmd->pending_flushes & ADVK_FLUSH_WRITE_MASK) == 0)
         cmd->need_cache_flush = false;
   }
   if (wfi || emitted_any || inv_cche) {
      advk_cs_emit_wfi(cs);
      if constexpr (CHIP >= A7XX) {
         if (inv_cche)
            advk_cs_emit_pkt7(cs, CP_CCHE_INVALIDATE, 0);
      }
      if (need_wfm)
         advk_cs_emit_wfm(cs);
   }
   if (sync_bv && !disable_cb && cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      advk_cs_emit_thread_control(cs, CP_SET_THREAD_BR, false, true);
}

template <chip CHIP>
static void
advk_emit_barrier_hw(struct advk_cmd_buffer *cmd,
                     bool flush_cache,
                     bool inv_cache,
                     bool wfi,
                     bool sync_bv)
{
   advk_emit_barrier_hw_ex<CHIP>(cmd, flush_cache, inv_cache, wfi, sync_bv,
                                 ADVK_FLUSH_WRITE_MASK, ADVK_INV_ALL_MASK, true);
}

static void
advk_fill_iova_u32(struct advk_cmd_buffer *cmd,
                   uint64_t va,
                   uint64_t total_dw,
                   uint32_t data)
{
   struct advk_cs *cs = &cmd->cs;
   if (total_dw == 0)
      return;

   if (total_dw <= 1024u) {
      if (cmd->pending_flushes != 0)
         advk_a2d_flush_before_cmd(cmd);
      while (total_dw > 0) {
         uint32_t chunk = (uint32_t)MIN2(total_dw, UINT64_C(256));
         advk_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + chunk);
         advk_cs_emit_qw(cs, va);
         for (uint32_t i = 0; i < chunk; i++)
            advk_cs_emit(cs, data);
         va += (uint64_t)chunk * 4u;
         total_dw -= chunk;
      }
      advk_cs_emit_wfm(cs);
      cmd->need_cache_flush = true;
      cmd->pending_flushes |= ADVK_FLUSH_UCHE | ADVK_INV_UCHE |
                              ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
   } else {
      /* Large fills (> 4 KiB): use Hardware A2D solid-color 2D blit instead
       * of 4 KiB SQE CP_MEMCPY loops (100+ GB/s vs ~10 MB/s, avoiding KGSL
       * 2-second hangcheck timeouts on large Blender buffer/UBWC clears!). */
      advk_a2d_fill_buffer(cmd, va, total_dw, data);
   }
}

void
advk_init_ubwc_flag_buffer(struct advk_cmd_buffer *cmd,
                           struct advk_image *img,
                           uint32_t base_layer,
                           uint32_t layer_count)
{
   if (!img || !img->ubwc_enabled || !img->iova)
      return;
   const struct fdl_layout *l = &img->layout[0];
   if (l->ubwc_layer_size == 0)
      return;

   uint64_t start_off;
   uint64_t bytes;
   if (img->vk.image_type == VK_IMAGE_TYPE_3D) {
      start_off = 0;
      bytes = l->ubwc_layer_size * img->vk.extent.depth;
   } else {
      uint32_t max_layers = img->vk.array_layers;
      if (base_layer >= max_layers)
         return;
      uint32_t cnt = MIN2(layer_count, max_layers - base_layer);
      start_off = (uint64_t)base_layer * l->ubwc_layer_size;
      bytes = (uint64_t)cnt * l->ubwc_layer_size;
   }

   /* 0xff marks every UBWC 16x4 tile as uncompressed so stale pooled memory
    * flag bytes can never corrupt partial A2D/Sysmem updates. */
   uint64_t total_dw = bytes / 4u;
   advk_fill_iova_u32(cmd, img->iova + start_off, total_dw, 0xffffffffu);
   if (total_dw > 1024u)
      advk_a2d_flush_after_cmd(cmd);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                         const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);

   bool inited_any = false;
   if (!cmd->render.active && pDependencyInfo && pDependencyInfo->imageMemoryBarrierCount > 0) {
      for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
         const VkImageMemoryBarrier2 *b = &pDependencyInfo->pImageMemoryBarriers[i];
         if (b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
             b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
             b->newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
             b->newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            continue;
         VK_FROM_HANDLE(advk_image, img, b->image);
         if (!img || !img->ubwc_enabled)
            continue;
         /* Defer UBWC flag init on TRANSFER_DST_OPTIMAL so full-image clears
          * and full-image copies overwrite UBWC flags directly with ZERO
          * CP_MEMCPY traffic! Partial copies/blits materialize it lazily. */
         if (b->newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
            img->ubwc_needs_init = true;
            continue;
         }
         if (!inited_any && cmd->need_cache_flush) {
            ADVK_CALLX(cmd->device, advk_emit_barrier_hw)(cmd, true, false, true, false);
         }
         inited_any = true;
         uint32_t layers = vk_image_subresource_layer_count(&img->vk, &b->subresourceRange);
         advk_init_ubwc_flag_buffer(cmd, img, b->subresourceRange.baseArrayLayer, layers);
         img->ubwc_needs_init = false;
      }
   }

   bool sync_bv = false;
   bool need_wfm = false;
   bool need_exec_wfi = false;
   uint32_t want_flush = 0;
   uint32_t want_inv = 0;

   if (!cmd->render.active && pDependencyInfo) {
      const VkPipelineStageFlags2 bv_stages =
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
         VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
         VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
         VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
         VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
         VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
         VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
      const VkPipelineStageFlags2 cp_read_stages =
         VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
         VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
         VK_PIPELINE_STAGE_2_HOST_BIT |
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      const VkAccessFlags2 cp_read_access =
         VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
         VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
         VK_ACCESS_2_HOST_READ_BIT;
      const VkAccessFlags2 uche_write_access =
         VK_ACCESS_2_SHADER_WRITE_BIT |
         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
         VK_ACCESS_2_TRANSFER_WRITE_BIT |
         VK_ACCESS_2_HOST_WRITE_BIT |
         VK_ACCESS_2_MEMORY_WRITE_BIT |
         VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
         VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
      const VkAccessFlags2 uche_read_access =
         VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
         VK_ACCESS_2_INDEX_READ_BIT |
         VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
         VK_ACCESS_2_UNIFORM_READ_BIT |
         VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
         VK_ACCESS_2_SHADER_READ_BIT |
         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
         VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
         VK_ACCESS_2_TRANSFER_READ_BIT |
         VK_ACCESS_2_HOST_READ_BIT |
         VK_ACCESS_2_MEMORY_READ_BIT |
         VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;

      auto accum = [&](VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                       VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
         if ((dst_stage & bv_stages) && dst_access != 0)
            sync_bv = true;
         if ((dst_access & cp_read_access) != 0 ||
             ((dst_stage & cp_read_stages) != 0 &&
              (dst_access == 0 || (dst_access & VK_ACCESS_2_MEMORY_READ_BIT) != 0)))
            need_wfm = true;
         if (src_access & (VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT))
            want_flush |= ADVK_FLUSH_CCU_COLOR | ADVK_FLUSH_BLIT_CACHE;
         if (src_access & (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT))
            want_flush |= ADVK_FLUSH_CCU_DEPTH | ADVK_FLUSH_BLIT_CACHE;
         if (src_access & VK_ACCESS_2_TRANSFER_WRITE_BIT)
            want_flush |= ADVK_FLUSH_CCU_COLOR | ADVK_FLUSH_CCU_DEPTH | ADVK_FLUSH_BLIT_CACHE | ADVK_FLUSH_UCHE;
         if (src_access & uche_write_access)
            want_flush |= ADVK_FLUSH_UCHE;
         if (dst_access & (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT))
            want_inv |= ADVK_INV_CCU_COLOR;
         if (dst_access & (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT))
            want_inv |= ADVK_INV_CCU_DEPTH;
         if (dst_access & uche_read_access)
            want_inv |= ADVK_INV_UCHE;
         if (dst_access & VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT)
            want_inv |= ADVK_INV_BINDLESS;
         if (src_stage != 0 && dst_stage != 0 &&
             src_stage != VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT &&
             dst_stage != VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT) {
            need_exec_wfi = true;
         }
      };

      for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; i++) {
         const auto &b = pDependencyInfo->pMemoryBarriers[i];
         accum(b.srcStageMask, b.srcAccessMask, b.dstStageMask, b.dstAccessMask);
      }
      for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; i++) {
         const auto &b = pDependencyInfo->pBufferMemoryBarriers[i];
         accum(b.srcStageMask, b.srcAccessMask, b.dstStageMask, b.dstAccessMask);
      }
      for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
         const auto &b = pDependencyInfo->pImageMemoryBarriers[i];
         accum(b.srcStageMask, b.srcAccessMask, b.dstStageMask, b.dstAccessMask);
         if (b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
             b.newLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
            /* Match Turnip: undefined->defined transitions must ensure any stale
             * CCU lines from aliased/recycled memory are cleaned/invalidated. */
            want_flush |= ADVK_FLUSH_CCU_COLOR | ADVK_FLUSH_CCU_DEPTH | ADVK_FLUSH_BLIT_CACHE;
            want_inv |= ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH | ADVK_INV_UCHE;
         }
      }
      const VkMemoryRangeBarriersInfoKHR *mrb =
         vk_find_struct_const(pDependencyInfo->pNext, MEMORY_RANGE_BARRIERS_INFO_KHR);
      if (mrb) {
         for (uint32_t i = 0; i < mrb->memoryRangeBarrierCount; i++) {
            const auto &b = mrb->pMemoryRangeBarriers[i];
            accum(b.srcStageMask, b.srcAccessMask, b.dstStageMask, b.dstAccessMask);
         }
      }
   } else {
      want_flush = ADVK_FLUSH_WRITE_MASK;
      want_inv = ADVK_INV_ALL_MASK;
      need_wfm = true;
      need_exec_wfi = true;
   }

   if (inited_any) {
      want_flush |= ADVK_FLUSH_UCHE | ADVK_FLUSH_CCU_COLOR | ADVK_FLUSH_BLIT_CACHE;
      want_inv |= ADVK_INV_UCHE | ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
      need_wfm = true;
   }

   /* Pure buffer-only UCHE->UCHE barriers (no image/global barriers, no CCU or
    * CP/Host consumers) stay fully coherent inside Adreno's UCHE L2 cache; skip
    * DRAM FD_CACHE_CLEAN and emit only WFI + CP_CCHE_INVALIDATE! */
   if (!cmd->render.active && pDependencyInfo &&
       pDependencyInfo->imageMemoryBarrierCount == 0 &&
       pDependencyInfo->memoryBarrierCount == 0 &&
       !inited_any && !need_wfm &&
       (want_inv & (ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH)) == 0) {
      want_flush &= ~ADVK_FLUSH_UCHE;
   }

   /* On primary CBs, skip redundant barriers when no matching pending writes
    * or invalidations exist (e.g. back-to-back layout transitions or pure
    * read-after-read barriers). */
   if (cmd->need_cache_flush && (cmd->pending_flushes & ADVK_FLUSH_WRITE_MASK) == 0) {
      cmd->pending_flushes |= ADVK_FLUSH_UCHE |
                              ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
   }
   uint32_t pending_wr = cmd->pending_flushes & ADVK_FLUSH_WRITE_MASK;
   uint32_t pending_inv = cmd->pending_flushes & ADVK_INV_ALL_MASK;
   bool has_matching_flush = (pending_wr & want_flush) != 0;
   bool has_matching_inv = (pending_inv & want_inv) != 0;
   bool want_bindless_inv = (want_inv & ADVK_INV_BINDLESS) != 0;
   bool want_cche_inv = (cmd->device->pdev->chip >= A7XX) &&
                        (want_inv & ADVK_INV_UCHE) != 0 &&
                        (pending_wr & ADVK_FLUSH_UCHE) != 0;
   if (!cmd->render.active &&
       cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
       !has_matching_flush && !has_matching_inv && !want_bindless_inv &&
       !inited_any && !sync_bv) {
      /* Execution-only or coherent UCHE->UCHE buffer barrier with active prior
       * work still needs WFI (and CCHE invalidate if UCHE reads follow UCHE writes). */
      if ((need_exec_wfi && pending_wr != 0) || want_cche_inv) {
         advk_cs_emit_wfi(&cmd->cs);
         if (want_cche_inv)
            advk_cs_emit_pkt7(&cmd->cs, CP_CCHE_INVALIDATE, 0);
         cmd->last_op_was_a2d = false;
      }
      return;
   }

   bool do_flush = cmd->render.active || has_matching_flush || inited_any ||
                   (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY && want_flush != 0);
   bool do_inv = cmd->render.active ||
                 (want_inv != 0 && (has_matching_inv || want_bindless_inv ||
                                    want_cche_inv || do_flush ||
                                    cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY));
   bool do_wfi = do_flush || do_inv || need_exec_wfi;
   ADVK_CALLX(cmd->device, advk_emit_barrier_hw_ex)(
      cmd, do_flush, do_inv, do_wfi, sync_bv, want_flush, want_inv, need_wfm);
}

/* =========================================================================
 * A7xx / A8xx Compute Pipeline State & Dispatch Emission
 * ========================================================================= */

static enum a6xx_const_ram_mode
advk_cs_const_ram_mode(uint32_t constlen)
{
   if (constlen > 256)
      return CONSTLEN_512;
   if (constlen > 192)
      return CONSTLEN_256;
   if (constlen > 128)
      return CONSTLEN_192;
   return CONSTLEN_128;
}

static void
advk_cs_load_ubo(struct advk_cs *cs, uint32_t ubo_idx, uint64_t iova, uint32_t size_bytes)
{
   uint32_t desc[2];
   uint32_t size_vec4 = MIN2(DIV_ROUND_UP(size_bytes, 16u), (1u << 15) - 1u);
   desc[0] = A6XX_UBO_0_BASE_LO((uint32_t)iova);
   desc[1] = A6XX_UBO_1_BASE_HI((uint32_t)(iova >> 32)) |
             A6XX_UBO_1_SIZE(size_vec4);

   advk_cs_emit_pkt7(cs, CP_LOAD_STATE6_FRAG, 3 + 2);
   advk_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(ubo_idx) |
                    CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                    CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                    CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER) |
                    CP_LOAD_STATE6_0_NUM_UNIT(1));
   advk_cs_emit_qw(cs, 0);
   advk_cs_emit(cs, desc[0]);
   advk_cs_emit(cs, desc[1]);
}

static void
advk_cs_load_consts_direct(struct advk_cs *cs,
                           uint32_t dst_vec4,
                           const uint32_t *data,
                           uint32_t num_vec4)
{
   if (num_vec4 == 0)
      return;
   uint32_t dwords = num_vec4 * 4u;
   advk_cs_emit_pkt7(cs, CP_LOAD_STATE6_FRAG, 3 + dwords);
   advk_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(dst_vec4) |
                    CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                    CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                    CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER) |
                    CP_LOAD_STATE6_0_NUM_UNIT(num_vec4));
   advk_cs_emit_qw(cs, 0);
   advk_cs_emit_array(cs, data, dwords);
}

void
advk_materialize_dynamic_set(struct advk_cmd_buffer *cmd,
                             struct advk_pipeline *pipe,
                             struct advk_descriptor_state *ds)
{
   if (pipe->total_dynamic_slots == 0) {
      ds->dynamic_iova = 0;
      return;
   }

   uint32_t dwords = pipe->total_dynamic_slots * ADVK_DESC_STRIDE_DWORDS;
   struct advk_cs_alloc alloc = {};
   if (advk_cs_alloc_data(&cmd->sub_cs, dwords, ADVK_DESC_STRIDE_DWORDS, &alloc) != VK_SUCCESS)
      return;

   memset(alloc.map, 0, dwords * 4u);

   for (uint32_t s = 0; s < ADVK_MAX_SETS; s++) {
      struct advk_descriptor_set *set = ds->sets[s];
      if (!set || !set->dynamic_bufs || set->layout->dynamic_slot_count == 0)
         continue;
      const struct advk_descriptor_set_layout *sl = set->layout;
      uint32_t set_base_slot = pipe->dynamic_slot_base[s];

      for (uint32_t b = 0; b < sl->binding_count; b++) {
         const struct advk_desc_binding *bind = &sl->bindings[b];
         if (bind->dynamic_slot_offset < 0)
            continue;
         uint32_t stride_slots = bind->stride_dwords / ADVK_DESC_STRIDE_DWORDS;
         for (uint32_t e = 0; e < bind->array_size; e++) {
            uint32_t didx = (uint32_t)bind->dynamic_offset_idx + e;
            if (didx >= ADVK_MAX_DYNAMIC_BUFFERS || didx >= sl->dynamic_count)
               continue;
            const struct advk_dynamic_buf *db = &set->dynamic_bufs[didx];
            uint32_t dyn_off = (didx < ds->dynamic_offset_count[s])
                                  ? ds->dynamic_offsets[s][didx]
                                  : 0;
            uint64_t va = db->iova ? (db->iova + dyn_off) : 0;
            uint32_t slot = set_base_slot + (uint32_t)bind->dynamic_slot_offset + e * stride_slots;
            uint32_t *dst = alloc.map + slot * ADVK_DESC_STRIDE_DWORDS;
            if (db->is_ssbo)
               advk_write_ssbo_descriptor(cmd->device, dst, va, db->range);
            else
               advk_write_ubo_descriptor(dst, va, db->range);
         }
      }
   }

   ds->dynamic_iova = alloc.iova;
}

template <chip CHIP>
static void
advk_emit_compute_state(struct advk_cmd_buffer *cmd,
                        uint32_t group_x,
                        uint32_t group_y,
                        uint32_t group_z,
                        uint32_t base_x,
                        uint32_t base_y,
                        uint32_t base_z,
                        uint64_t indirect_iova)
{
   struct advk_device *dev = cmd->device;
   struct advk_physical_device *pdev = dev->pdev;
   struct advk_pipeline *pipe = cmd->compute_pipeline;
   struct advk_shader *shader = pipe->cs;
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_state *cstate = &shader->const_state;
   struct advk_cs *cs = &cmd->cs;

   /* Match Turnip (tu_shader.cc / tu_cmd_buffer.cc): GPUs without
    * supports_double_threadsize (e.g. Adreno 830 / A8xx) must program
    * THREAD128 for compute waves to achieve full wave size & occupancy. */
   const enum a6xx_threadsize thrsz =
      pdev->info->props.supports_double_threadsize
         ? (v->info.double_threadsize ? THREAD128 : THREAD64)
         : THREAD128;
   const uint32_t linear_id_reg = advk_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_INDEX);
   cmd->last_op_was_a2d = false;

   if (cmd->compute_pipeline_dirty) {
      if constexpr (CHIP >= A8XX) {
         advk_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP, .cs_state = true));
      } else {
         advk_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP, .cs_state = true, .cs_uav = true));
      }

      /* Match Turnip (tu_shader.cc:3666): SP_CS_CNTL_1.SHARED_SIZE == 0 enables
       * ALL 32 KiB of local memory per workgroup (limiting occupancy to 1 WG/SP!),
       * whereas values >= 1 allocate (SHARED_SIZE + 1) * 1 KiB. Clamp minimum to 1! */
      uint32_t shared_size_reg =
         MIN2((uint32_t)MAX2((static_cast<int>(v->shared_size) - 1) / 1024, 1), 31u);
      uint64_t pvt_iova = 0;
      uint32_t pvt_per_fiber = 512, pvt_per_sp = 0;
      advk_device_get_pvtmem(dev, cmd, v->pvtmem_size, v->pvtmem_per_wave,
                             &pvt_iova, &pvt_per_fiber, &pvt_per_sp);

      uint32_t local_id_reg = v->cs.local_invocation_id;
      uint32_t wg_id_const = v->cs.work_group_id;

      advk_cs_emit_regs(cs,
         SP_CS_CONST_CONFIG(CHIP,
            .constlen = v->constlen,
            .enabled = true,
         ),
         A6XX_SP_CS_CONFIG(
            .bindless_tex = v->bindless_tex,
            .bindless_samp = v->bindless_samp,
            .bindless_uav = v->bindless_ibo,
            .bindless_ubo = v->bindless_ubo,
            .enabled = true,
            .ntex = v->num_samp,
            .nsamp = v->num_samp,
            .nuav = 0,
         ),
         A6XX_SP_CS_CNTL_0(
            .threadmode = MULTI,
            .halfregfootprint = v->info.max_half_reg + 1,
            .fullregfootprint = v->info.max_reg + 1,
            .branchstack = advk_branchstack_hw(v),
            .threadsize = thrsz,
            .computerrmodeen = v->cs.round_robin_mode,
            .earlypreamble = v->early_preamble,
            .mergedregs = true,
         ),
         A6XX_SP_CS_INSTR_SIZE(v->instrlen),
         A6XX_SP_CS_PROGRAM_COUNTER_OFFSET(0),
         A6XX_SP_CS_BASE(.qword = shader->binary_iova),
         A6XX_SP_CS_PVT_MEM_PARAM(
            .memsizeperitem = pvt_per_fiber,
            .hwstacksizeperthread = 0,
         ),
         A6XX_SP_CS_PVT_MEM_BASE(.qword = pvt_iova),
         A6XX_SP_CS_PVT_MEM_SIZE(
            .totalpvtmemsize = pvt_per_sp,
            .perwavememlayout = v->pvtmem_per_wave,
         ),
         A6XX_SP_CS_PVT_MEM_STACK_OFFSET(.offset = pvt_per_sp),
         SP_CS_VGS_CNTL(CHIP, 0),
         A6XX_SP_CS_CNTL_1(
            .shared_size = shared_size_reg,
            .constantrammode = advk_cs_const_ram_mode(v->constlen),
         ),
         A6XX_SP_CS_WIE_CNTL_0(
            .wgidconstid = wg_id_const,
            .wgsizeconstid = regid(63, 0),
            .wgoffsetconstid = regid(63, 0),
            .localidregid = local_id_reg,
         ),
         SP_CS_WIE_CNTL_1(CHIP,
            .linearlocalidregid = linear_id_reg,
            .threadsize = thrsz,
            .workitemrastorder = v->cs.force_linear_dispatch
                                    ? WORKITEMRASTORDER_LINEAR
                                    : WORKITEMRASTORDER_TILED,
         ),
         SP_PS_WAVE_CNTL(CHIP, .threadsize = THREAD64),
      );

      /* Upload constant_data UBO if shader references NIR constant_data. */
      if (cstate->consts_ubo.idx >= 0 && shader->const_data_size > 0) {
         advk_cs_load_ubo(cs, (uint32_t)cstate->consts_ubo.idx,
                          shader->binary_iova + shader->const_data_offset,
                          shader->const_data_size);
      }

      /* Upload inline immediate constants if IR-Next emitted any. */
      if (v->imm_state.count > 0 && v->imm_state.values) {
         uint32_t imm_vec4 = DIV_ROUND_UP(v->imm_state.count, 4u);
         uint32_t imm_off = cstate->allocs.max_const_offset_vec4;
         uint32_t padded[256] = {};
         uint32_t cnt = MIN2(v->imm_state.count, (uint32_t)ARRAY_SIZE(padded));
         memcpy(padded, v->imm_state.values, cnt * 4u);
         advk_cs_load_consts_direct(cs, imm_off, padded,
                                    MIN2(imm_vec4, (uint32_t)(ARRAY_SIZE(padded) / 4)));
      }

      cmd->compute_pipeline_dirty = false;
   }

   /* Upload push constants at c0..cN whenever dirty. */
   if (cmd->compute_push_dirty && shader->push_consts_vec4 > 0) {
      uint32_t pc_vec4 = MIN2(shader->push_consts_vec4, (uint32_t)v->constlen);
      if (pc_vec4 > 0) {
         advk_cs_load_consts_direct(
            cs, 0, reinterpret_cast<const uint32_t *>(cmd->push_constants), pc_vec4);
      }
      cmd->compute_push_dirty = false;
   }

   /* Upload compute driver params (num_workgroups, base_workgroup_id,
    * subgroup_size, local_size, subgroup_id_shift). */
   if (cstate->driver_params_ubo.idx >= 0 || cstate->num_driver_params > 0) {
      uint32_t sg_size = v->info.subgroup_size
                            ? v->info.subgroup_size
                            : (pdev->info->threadsize_base * (v->info.double_threadsize ? 2u : 1u));
      struct ir3_driver_params_cs dp = {};
      dp.num_work_groups_x = group_x;
      dp.num_work_groups_y = group_y;
      dp.num_work_groups_z = group_z;
      dp.work_dim = 3;
      dp.base_group_x = base_x;
      dp.base_group_y = base_y;
      dp.base_group_z = base_z;
      dp.subgroup_size = sg_size;
      dp.local_group_size_x = v->local_size[0];
      dp.local_group_size_y = v->local_size[1];
      dp.local_group_size_z = v->local_size[2];
      dp.subgroup_id_shift = util_logbase2(sg_size);

      if (cstate->driver_params_ubo.idx >= 0) {
         struct advk_cs_alloc dp_alloc = {};
         /* For indirect dispatches, allocate a dedicated 64B-aligned 64B line
          * inside sub_cs (fresh since CB-start UCHE/CCHE invalidate) so
          * CP_MEMCPY writes cleanly without forcing a global UCHE invalidate + WFI! */
         uint32_t alloc_dw = indirect_iova ? MAX2((uint32_t)(sizeof(dp) / 4u), 16u)
                                           : (uint32_t)(sizeof(dp) / 4u);
         uint32_t alloc_align = indirect_iova ? 16u : 4u;
         if (advk_cs_alloc_data(&cmd->sub_cs, alloc_dw, alloc_align, &dp_alloc) == VK_SUCCESS) {
            memcpy(dp_alloc.map, &dp, sizeof(dp));
            if (indirect_iova) {
               advk_cs_emit_pkt7(cs, CP_MEMCPY, 5);
               advk_cs_emit(cs, 3);
               advk_cs_emit_qw(cs, indirect_iova);
               advk_cs_emit_qw(cs, dp_alloc.iova);
               advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
               advk_cs_emit_wfm(cs);
            }
            advk_cs_load_ubo(cs, (uint32_t)cstate->driver_params_ubo.idx,
                             dp_alloc.iova, sizeof(dp));
         }
      } else {
         uint32_t dp_off = cstate->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
         uint32_t dp_vec4 = cstate->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4;
         if (dp_vec4 > 0 && dp_off < v->constlen) {
            advk_cs_load_consts_direct(
               cs, dp_off, reinterpret_cast<const uint32_t *>(&dp),
               MIN2(dp_vec4, (uint32_t)(sizeof(dp) / 16u)));
         }
      }
   }

   /* Emit bindless descriptor base registers (sets 0..6 + dynamic set 7) in a
    * single coalesced PKT4 only when the VA tuple changed (CB-start init_ib
    * already invalidates the bindless cache once per CB, matching Turnip). */
   if (cmd->compute_desc.dirty) {
      advk_materialize_dynamic_set(cmd, pipe, &cmd->compute_desc);

      uint64_t va[8];
      for (uint32_t s = 0; s < ADVK_MAX_SETS; s++)
         va[s] = cmd->compute_desc.sets[s] ? cmd->compute_desc.sets[s]->iova : 0;
      va[ADVK_DYNAMIC_SET_IDX] = cmd->compute_desc.dynamic_iova;
      if (!cmd->last_cs_desc_valid ||
          memcmp(cmd->last_cs_desc_va, va, sizeof(va)) != 0) {
         advk_cs_emit_regs(cs,
            SP_CS_BINDLESS_BASE_DESCRIPTOR(CHIP, 0, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[0]),
            SP_CS_BINDLESS_BASE_DESCRIPTOR(CHIP, 1, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[1]),
            SP_CS_BINDLESS_BASE_DESCRIPTOR(CHIP, 2, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[2]),
            SP_CS_BINDLESS_BASE_DESCRIPTOR(CHIP, 3, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[3]),
            SP_CS_BINDLESS_BASE_DESCRIPTOR(CHIP, 4, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[4]),
            SP_CS_BINDLESS_BASE_DESCRIPTOR(CHIP, 5, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[5]),
            SP_CS_BINDLESS_BASE_DESCRIPTOR(CHIP, 6, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[6]),
            SP_CS_BINDLESS_BASE_DESCRIPTOR(CHIP, 7, .desc_size = BINDLESS_DESCRIPTOR_64B, .qword = va[7]),
         );
         advk_cs_emit_bindless_invalidate<CHIP>(cs, false, true);
         memcpy(cmd->last_cs_desc_va, va, sizeof(va));
         cmd->last_cs_desc_valid = true;
      }
      cmd->compute_desc.dirty = false;
   }

   /* Emit compute WGE 2D workgroup tiling + NDRange + dispatch packet! */
   uint32_t lx = MAX2(v->local_size[0], 1u);
   uint32_t ly = MAX2(v->local_size[1], 1u);
   uint32_t lz = MAX2(v->local_size[2], 1u);
   uint32_t groups[3] = { group_x, group_y, group_z };
   bool z_column_order = ir3_cs_z_column_order(v, v->local_size, indirect_iova ? NULL : groups);
   unsigned tile_height = ir3_cs_wg_tile_height(ly, z_column_order);

   advk_cs_emit_marker<CHIP>(cs, RM6_COMPUTE, false);

   advk_cs_emit_regs(cs,
      SP_CS_WGE_CNTL(CHIP,
         .linearlocalidregid = linear_id_reg,
         .threadsize = thrsz,
         .workgrouprastorderzfirsten = z_column_order,
         .wgtilewidth = 4,
         .wgtileheight = tile_height,
      ),
      SP_CS_NDRANGE_0(CHIP,
         .kerneldim = 3,
         .localsizex = lx - 1,
         .localsizey = ly - 1,
         .localsizez = lz - 1,
      ),
      SP_CS_NDRANGE_1(CHIP, .globalsize_x = group_x * lx),
      SP_CS_NDRANGE_2(CHIP, .globaloff_x = base_x * lx),
      SP_CS_NDRANGE_3(CHIP, .globalsize_y = group_y * ly),
      SP_CS_NDRANGE_4(CHIP, .globaloff_y = base_y * ly),
      SP_CS_NDRANGE_5(CHIP, .globalsize_z = group_z * lz),
      SP_CS_NDRANGE_6(CHIP, .globaloff_z = base_z * lz),
      SP_CS_NDRANGE_7(CHIP,
         .localsizex = lx - 1,
         .localsizey = ly - 1,
         .localsizez = lz - 1,
      ),
   );

   if (indirect_iova) {
      advk_cs_emit_pkt7(cs, CP_EXEC_CS_INDIRECT, 4);
      advk_cs_emit(cs, 0);
      advk_cs_emit_qw(cs, indirect_iova);
      advk_cs_emit(cs, A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEX(lx - 1) |
                       A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEY(ly - 1) |
                       A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEZ(lz - 1));
   } else {
      advk_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
      advk_cs_emit(cs, 0);
      advk_cs_emit(cs, group_x);
      advk_cs_emit(cs, group_y);
      advk_cs_emit(cs, group_z);
   }

   cmd->need_cache_flush = true;
   cmd->pending_flushes |= ADVK_FLUSH_UCHE |
                           ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;

   if (dev->instance->debug_flags & ADVK_DEBUG_SYNC) {
      uint64_t seqno_va = advk_global_iova(dev, seqno_dummy);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_CACHE_CLEAN);
      advk_cs_emit_wfi(cs);
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDispatchBase(VkCommandBuffer commandBuffer,
                     uint32_t baseGroupX,
                     uint32_t baseGroupY,
                     uint32_t baseGroupZ,
                     uint32_t groupCountX,
                     uint32_t groupCountY,
                     uint32_t groupCountZ)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!cmd->compute_pipeline || !cmd->compute_pipeline->cs)
      return;
   if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0)
      return;

   ADVK_CALLX(cmd->device, advk_emit_compute_state)(
      cmd, groupCountX, groupCountY, groupCountZ,
      baseGroupX, baseGroupY, baseGroupZ, 0);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDispatchIndirect(VkCommandBuffer commandBuffer,
                         VkBuffer _buffer,
                         VkDeviceSize offset)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, buf, _buffer);
   if (!cmd->compute_pipeline || !cmd->compute_pipeline->cs || !buf)
      return;

   ADVK_CALLX(cmd->device, advk_emit_compute_state)(
      cmd, 1, 1, 1, 0, 0, 0, buf->iova + offset);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdDispatchIndirect2KHR(VkCommandBuffer commandBuffer,
                             const VkDispatchIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!cmd->compute_pipeline || !cmd->compute_pipeline->cs ||
       !pInfo || !pInfo->addressRange.address)
      return;

   ADVK_CALLX(cmd->device, advk_emit_compute_state)(
      cmd, 1, 1, 1, 0, 0, 0, pInfo->addressRange.address);
}

/* =========================================================================
 * Buffer Transfer Commands (CP_MEMCPY / CP_MEM_WRITE)
 * ========================================================================= */

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                    const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, src, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(advk_buffer, dst, pCopyBufferInfo->dstBuffer);

   for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; i++) {
      const VkBufferCopy2 *r = &pCopyBufferInfo->pRegions[i];
      if (r->size == 0)
         continue;
      advk_a2d_copy_buffer(cmd, src->iova + r->srcOffset,
                           dst->iova + r->dstOffset, r->size);
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyMemoryKHR(VkCommandBuffer commandBuffer,
                      const VkCopyDeviceMemoryInfoKHR *pCopyMemoryInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pCopyMemoryInfo)
      return;

   for (uint32_t i = 0; i < pCopyMemoryInfo->regionCount; i++) {
      const VkDeviceMemoryCopyKHR *r = &pCopyMemoryInfo->pRegions[i];
      uint64_t sz = MIN2(r->srcRange.size, r->dstRange.size);
      if (sz == 0 || !r->srcRange.address || !r->dstRange.address)
         continue;
      advk_a2d_copy_buffer(cmd, r->srcRange.address, r->dstRange.address, sz);
   }
}

static void
advk_update_iova(struct advk_cmd_buffer *cmd,
                 uint64_t va,
                 VkDeviceSize dataSize,
                 const void *pData)
{
   struct advk_cs *cs = &cmd->cs;
   const uint32_t *words = static_cast<const uint32_t *>(pData);
   uint32_t total_dw = (uint32_t)(dataSize / 4u);

   while (total_dw > 0) {
      uint32_t chunk = MIN2(total_dw, 512u);
      advk_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + chunk);
      advk_cs_emit_qw(cs, va);
      advk_cs_emit_array(cs, words, chunk);
      va += (uint64_t)chunk * 4u;
      words += chunk;
      total_dw -= chunk;
   }

   advk_cs_emit_wfm(cs);
   cmd->need_cache_flush = true;
   cmd->pending_flushes |= ADVK_FLUSH_UCHE | ADVK_INV_UCHE |
                           ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdUpdateBuffer(VkCommandBuffer commandBuffer,
                     VkBuffer dstBuffer,
                     VkDeviceSize dstOffset,
                     VkDeviceSize dataSize,
                     const void *pData)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, dst, dstBuffer);
   if (!dst || dataSize == 0)
      return;
   advk_update_iova(cmd, dst->iova + dstOffset, dataSize, pData);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdUpdateMemoryKHR(VkCommandBuffer commandBuffer,
                        const VkDeviceAddressRangeKHR *pDstRange,
                        VkAddressCommandFlagsKHR dstFlags,
                        VkDeviceSize dataSize,
                        const void *pData)
{
   (void)dstFlags;
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pDstRange || !pDstRange->address || dataSize == 0)
      return;
   advk_update_iova(cmd, pDstRange->address, dataSize, pData);
}

/* =========================================================================
 * VK_KHR_copy_memory_indirect (IR-Next Meta Compute Copy)
 * ========================================================================= */

static struct advk_pipeline *
advk_get_copy_mem_indirect_pipe(struct advk_device *dev)
{
   simple_mtx_lock(&dev->meta_mtx);
   if (dev->copy_mem_indirect_pipe) {
      struct advk_pipeline *p = dev->copy_mem_indirect_pipe;
      simple_mtx_unlock(&dev->meta_mtx);
      return p;
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &dev->pdev->compiler.nir_options,
      "advk_copy_mem_indirect");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *pc_addr_lo = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                                .base = 0, .range = 16);
   nir_def *pc_addr_hi = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4),
                                                .base = 0, .range = 16);
   nir_def *pc_stride  = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8),
                                                .base = 0, .range = 16);
   nir_def *cmd_base = nir_pack_64_2x32_split(&b, pc_addr_lo, pc_addr_hi);
   nir_def *wg_x = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *lid  = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

   nir_def *cmd_addr = nir_iadd(&b, cmd_base,
                                nir_imul(&b, nir_u2u64(&b, wg_x), nir_u2u64(&b, pc_stride)));
   nir_def *src_addr = nir_load_global(&b, 1, 64, cmd_addr, .align_mul = 8);
   nir_def *dst_addr = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, cmd_addr, 8), .align_mul = 8);
   nir_def *copy_sz  = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, cmd_addr, 16), .align_mul = 8);

   nir_def *sz_aligned = nir_iand_imm(&b, copy_sz, ~UINT64_C(3));
   nir_variable *off_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "off");
   nir_store_var(&b, off_var, nir_imul_imm(&b, nir_u2u64(&b, lid), 4), 1);

   nir_push_loop(&b);
   {
      nir_def *off = nir_load_var(&b, off_var);
      nir_push_if(&b, nir_uge(&b, off, sz_aligned));
      {
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, NULL);
      nir_def *dw = nir_load_global(&b, 1, 32, nir_iadd(&b, src_addr, off), .align_mul = 4);
      nir_store_global(&b, dw, nir_iadd(&b, dst_addr, off), .write_mask = 1, .align_mul = 4);
      nir_store_var(&b, off_var, nir_iadd_imm(&b, off, 256), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *tail_off = nir_iadd(&b, sz_aligned, nir_u2u64(&b, lid));
   nir_push_if(&b, nir_ult(&b, tail_off, copy_sz));
   {
      nir_def *bv = nir_load_global(&b, 1, 8, nir_iadd(&b, src_addr, tail_off), .align_mul = 1);
      nir_store_global(&b, bv, nir_iadd(&b, dst_addr, tail_off), .write_mask = 1, .align_mul = 1);
   }
   nir_pop_if(&b, NULL);

   uint32_t dyn_base[ADVK_MAX_SETS] = {};
   struct advk_shader *cs_sh = NULL;
   VkResult res = advk_lower_and_compile_nir(dev, b.shader, NULL, dyn_base, 16, &cs_sh);
   ralloc_free(b.shader);

   struct advk_pipeline *pipe = NULL;
   if (res == VK_SUCCESS && cs_sh) {
      pipe = static_cast<struct advk_pipeline *>(
         vk_object_zalloc(&dev->vk, NULL, sizeof(*pipe), VK_OBJECT_TYPE_PIPELINE));
      if (pipe) {
         pipe->bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
         pipe->push_constant_size = 16;
         pipe->cs = cs_sh;
         dev->copy_mem_indirect_pipe = pipe;
      } else {
         advk_shader_destroy(dev, cs_sh);
      }
   }
   simple_mtx_unlock(&dev->meta_mtx);
   return pipe;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyMemoryIndirectKHR(VkCommandBuffer commandBuffer,
                              const VkCopyMemoryIndirectInfoKHR *pCopyMemoryIndirectInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pCopyMemoryIndirectInfo || pCopyMemoryIndirectInfo->copyCount == 0)
      return;

   struct advk_pipeline *meta = advk_get_copy_mem_indirect_pipe(cmd->device);
   if (!meta || !meta->cs)
      return;

   struct advk_pipeline *saved_pipe = cmd->compute_pipeline;
   uint8_t saved_pc[16];
   memcpy(saved_pc, cmd->push_constants, sizeof(saved_pc));

   cmd->compute_pipeline = meta;
   uint64_t addr = pCopyMemoryIndirectInfo->copyAddressRange.address;
   uint32_t stride = (uint32_t)pCopyMemoryIndirectInfo->copyAddressRange.stride;
   uint32_t remaining = pCopyMemoryIndirectInfo->copyCount;

   while (remaining > 0) {
      uint32_t chunk = MIN2(remaining, 65535u);
      uint32_t pc_words[4] = {
         (uint32_t)(addr & 0xffffffffu),
         (uint32_t)(addr >> 32),
         stride,
         0u,
      };
      memcpy(cmd->push_constants, pc_words, sizeof(pc_words));
      cmd->compute_pipeline_dirty = true;
      cmd->compute_push_dirty = true;
      ADVK_CALLX(cmd->device, advk_emit_compute_state)(cmd, chunk, 1, 1, 0, 0, 0, 0);
      addr += (uint64_t)chunk * stride;
      remaining -= chunk;
   }

   cmd->compute_pipeline = saved_pipe;
   memcpy(cmd->push_constants, saved_pc, sizeof(saved_pc));
   cmd->compute_pipeline_dirty = true;
   cmd->compute_push_dirty = true;
}

static struct advk_pipeline *
advk_get_copy_mem_to_img_indirect_pipe(struct advk_device *dev)
{
   simple_mtx_lock(&dev->meta_mtx);
   if (dev->copy_mem_to_img_indirect_pipe) {
      struct advk_pipeline *p = dev->copy_mem_to_img_indirect_pipe;
      simple_mtx_unlock(&dev->meta_mtx);
      return p;
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &dev->pdev->compiler.nir_options,
      "advk_copy_mem_to_img_indirect");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   auto load_pc = [&](uint32_t off) {
      return nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, off), .base = 0, .range = 32);
   };
   nir_def *cmd_base   = nir_pack_64_2x32_split(&b, load_pc(0), load_pc(4));
   nir_def *cmd_stride = load_pc(8);
   nir_def *is_3d      = load_pc(12);
   nir_def *meta_base  = nir_pack_64_2x32_split(&b, load_pc(16), load_pc(20));
   nir_def *bw         = load_pc(24);
   nir_def *bh         = load_pc(28);

   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *wg_x = nir_channel(&b, wg, 0);
   nir_def *wg_y = nir_channel(&b, wg, 1);
   nir_def *lid  = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

   /* Load GPU indirect command: VkCopyMemoryToImageIndirectCommandKHR (56 bytes). */
   nir_def *cmd_addr = nir_iadd(&b, cmd_base,
                                nir_imul(&b, nir_u2u64(&b, wg_x), nir_u2u64(&b, cmd_stride)));
   nir_def *src_addr    = nir_load_global(&b, 1, 64, cmd_addr, .align_mul = 8);
   nir_def *buf_row_len = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, cmd_addr, 8), .align_mul = 4);
   nir_def *buf_img_h   = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, cmd_addr, 12), .align_mul = 4);
   nir_def *off_x       = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, cmd_addr, 32), .align_mul = 4);
   nir_def *off_y       = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, cmd_addr, 36), .align_mul = 4);
   nir_def *off_z       = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, cmd_addr, 40), .align_mul = 4);
   nir_def *ext_w       = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, cmd_addr, 44), .align_mul = 4);
   nir_def *ext_h       = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, cmd_addr, 48), .align_mul = 4);
   nir_def *ext_d       = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, cmd_addr, 52), .align_mul = 4);

   /* Load CPU-prepared per-region metadata (32 bytes per region). */
   nir_def *meta_addr = nir_iadd(&b, meta_base, nir_imul_imm(&b, nir_u2u64(&b, wg_x), 32));
   nir_def *dst_base_va      = nir_load_global(&b, 1, 64, meta_addr, .align_mul = 8);
   nir_def *dst_pitch        = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, meta_addr, 8), .align_mul = 4);
   nir_def *dst_slice_stride = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, meta_addr, 12), .align_mul = 4);
   nir_def *cpp              = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, meta_addr, 16), .align_mul = 4);
   nir_def *mode             = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, meta_addr, 20), .align_mul = 4);
   nir_def *layer_cnt        = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, meta_addr, 24), .align_mul = 4);
   nir_def *desc_slot        = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, meta_addr, 28), .align_mul = 4);

   nir_def *w_blk = nir_udiv(&b, nir_iadd(&b, ext_w, nir_iadd_imm(&b, bw, -1)), bw);
   nir_def *h_blk = nir_udiv(&b, nir_iadd(&b, ext_h, nir_iadd_imm(&b, bh, -1)), bh);
   nir_def *dx_blk = nir_udiv(&b, off_x, bw);
   nir_def *dy_blk = nir_udiv(&b, off_y, bh);

   nir_def *row_blk = nir_bcsel(&b, nir_ine_imm(&b, buf_row_len, 0),
                                nir_udiv(&b, nir_iadd(&b, buf_row_len, nir_iadd_imm(&b, bw, -1)), bw),
                                w_blk);
   nir_def *img_rows = nir_bcsel(&b, nir_ine_imm(&b, buf_img_h, 0),
                                 nir_udiv(&b, nir_iadd(&b, buf_img_h, nir_iadd_imm(&b, bh, -1)), bh),
                                 h_blk);
   nir_def *mem_cpp = nir_bcsel(&b, nir_ieq_imm(&b, mode, 3), nir_imm_int(&b, 1), cpp);
   nir_def *src_row_bytes = nir_imul(&b, nir_u2u64(&b, row_blk), nir_u2u64(&b, mem_cpp));
   nir_def *src_slice_bytes = nir_imul(&b, src_row_bytes, nir_u2u64(&b, img_rows));
   nir_def *slices = nir_bcsel(&b, nir_ine_imm(&b, is_3d, 0), ext_d, layer_cnt);
   nir_def *dst_z0 = nir_bcsel(&b, nir_ine_imm(&b, is_3d, 0), off_z, nir_imm_int(&b, 0));

   nir_def *img_handle = nir_bindless_resource_ir3(&b, 32, desc_slot, .desc_set = 0);

   nir_variable *s_var = nir_local_variable_create(b.impl, glsl_uint_type(), "s");
   nir_variable *y_var = nir_local_variable_create(b.impl, glsl_uint_type(), "y");
   nir_variable *x_var = nir_local_variable_create(b.impl, glsl_uint_type(), "x");
   nir_store_var(&b, s_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *s = nir_load_var(&b, s_var);
      nir_push_if(&b, nir_uge(&b, s, slices));
      {
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, NULL);

      nir_def *src_slice = nir_iadd(&b, src_addr, nir_imul(&b, nir_u2u64(&b, s), src_slice_bytes));
      nir_def *dst_z = nir_iadd(&b, dst_z0, s);
      nir_def *dst_slice = nir_iadd(&b, dst_base_va,
                                    nir_imul(&b, nir_u2u64(&b, dst_z), nir_u2u64(&b, dst_slice_stride)));

      nir_store_var(&b, y_var, wg_y, 1);
      nir_push_loop(&b);
      {
         nir_def *y = nir_load_var(&b, y_var);
         nir_push_if(&b, nir_uge(&b, y, h_blk));
         {
            nir_jump(&b, nir_jump_break);
         }
         nir_pop_if(&b, NULL);

         nir_def *src_row = nir_iadd(&b, src_slice, nir_imul(&b, nir_u2u64(&b, y), src_row_bytes));
         nir_def *dst_y = nir_iadd(&b, dy_blk, y);
         nir_def *dst_row = nir_iadd(&b, dst_slice,
                                     nir_imul(&b, nir_u2u64(&b, dst_y), nir_u2u64(&b, dst_pitch)));

         nir_store_var(&b, x_var, lid, 1);
         nir_push_loop(&b);
         {
            nir_def *x = nir_load_var(&b, x_var);
            nir_push_if(&b, nir_uge(&b, x, w_blk));
            {
               nir_jump(&b, nir_jump_break);
            }
            nir_pop_if(&b, NULL);

            nir_def *sp = nir_iadd(&b, src_row, nir_imul(&b, nir_u2u64(&b, x), nir_u2u64(&b, mem_cpp)));
            nir_def *dst_x = nir_iadd(&b, dx_blk, x);

            nir_push_if(&b, nir_ieq_imm(&b, mode, 1));
            {
               /* Tiled (TILE6_3) write via bindless storage image descriptor. */
               nir_def *coord = nir_vec4(&b, dst_x, dst_y, dst_z, nir_imm_int(&b, 0));
               nir_def *zero = nir_imm_int(&b, 0);
               nir_push_if(&b, nir_ieq_imm(&b, cpp, 16));
               {
                  nir_def *v = nir_load_global(&b, 4, 32, sp, .align_mul = 4);
                  nir_bindless_image_store(&b, img_handle, coord, zero, v, zero,
                                           .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true,
                                           .format = PIPE_FORMAT_R32G32B32A32_UINT,
                                           .src_type = nir_type_uint32);
               }
               nir_push_else(&b, NULL);
               {
                  nir_push_if(&b, nir_ieq_imm(&b, cpp, 8));
                  {
                     nir_def *v = nir_load_global(&b, 2, 32, sp, .align_mul = 4);
                     nir_def *v4 = nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), zero, zero);
                     nir_bindless_image_store(&b, img_handle, coord, zero, v4, zero,
                                              .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true,
                                              .format = PIPE_FORMAT_R32G32_UINT,
                                              .src_type = nir_type_uint32);
                  }
                  nir_push_else(&b, NULL);
                  {
                     nir_push_if(&b, nir_ieq_imm(&b, cpp, 4));
                     {
                        nir_def *v = nir_load_global(&b, 1, 32, sp, .align_mul = 4);
                        nir_def *v4 = nir_vec4(&b, v, zero, zero, zero);
                        nir_bindless_image_store(&b, img_handle, coord, zero, v4, zero,
                                                 .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true,
                                                 .format = PIPE_FORMAT_R32_UINT,
                                                 .src_type = nir_type_uint32);
                     }
                     nir_push_else(&b, NULL);
                     {
                        nir_push_if(&b, nir_ieq_imm(&b, cpp, 2));
                        {
                           nir_def *v = nir_u2u32(&b, nir_load_global(&b, 1, 16, sp, .align_mul = 2));
                           nir_def *v4 = nir_vec4(&b, v, zero, zero, zero);
                           nir_bindless_image_store(&b, img_handle, coord, zero, v4, zero,
                                                    .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true,
                                                    .format = PIPE_FORMAT_R16_UINT,
                                                    .src_type = nir_type_uint32);
                        }
                        nir_push_else(&b, NULL);
                        {
                           nir_def *v = nir_u2u32(&b, nir_load_global(&b, 1, 8, sp, .align_mul = 1));
                           nir_def *v4 = nir_vec4(&b, v, zero, zero, zero);
                           nir_bindless_image_store(&b, img_handle, coord, zero, v4, zero,
                                                    .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true,
                                                    .format = PIPE_FORMAT_R8_UINT,
                                                    .src_type = nir_type_uint32);
                        }
                        nir_pop_if(&b, NULL);
                     }
                     nir_pop_if(&b, NULL);
                  }
                  nir_pop_if(&b, NULL);
               }
               nir_pop_if(&b, NULL);
            }
            nir_push_else(&b, NULL);
            {
               /* Linear surface direct memory write (supports all cpp + D24S8 aspects). */
               nir_def *dp = nir_iadd(&b, dst_row, nir_imul(&b, nir_u2u64(&b, dst_x), nir_u2u64(&b, cpp)));
               nir_push_if(&b, nir_ieq_imm(&b, mode, 0));
               {
                  nir_variable *bi_var = nir_local_variable_create(b.impl, glsl_uint_type(), "bi");
                  nir_store_var(&b, bi_var, nir_imm_int(&b, 0), 1);
                  nir_push_loop(&b);
                  {
                     nir_def *bi = nir_load_var(&b, bi_var);
                     nir_push_if(&b, nir_uge(&b, bi, cpp));
                     {
                        nir_jump(&b, nir_jump_break);
                     }
                     nir_pop_if(&b, NULL);
                     nir_def *bi64 = nir_u2u64(&b, bi);
                     nir_def *bv = nir_load_global(&b, 1, 8, nir_iadd(&b, sp, bi64), .align_mul = 1);
                     nir_store_global(&b, bv, nir_iadd(&b, dp, bi64), .write_mask = 1, .align_mul = 1);
                     nir_store_var(&b, bi_var, nir_iadd_imm(&b, bi, 1), 1);
                  }
                  nir_pop_loop(&b, NULL);
               }
               nir_push_else(&b, NULL);
               {
                  nir_def *old_v = nir_load_global(&b, 1, 32, dp, .align_mul = 4);
                  nir_push_if(&b, nir_ieq_imm(&b, mode, 2));
                  {
                     nir_def *sv = nir_load_global(&b, 1, 32, sp, .align_mul = 4);
                     nir_def *nv = nir_ior(&b, nir_iand_imm(&b, old_v, 0xff000000u),
                                               nir_iand_imm(&b, sv, 0x00ffffffu));
                     nir_store_global(&b, nv, dp, .write_mask = 1, .align_mul = 4);
                  }
                  nir_push_else(&b, NULL);
                  {
                     nir_def *sv = nir_u2u32(&b, nir_load_global(&b, 1, 8, sp, .align_mul = 1));
                     nir_def *nv = nir_ior(&b, nir_iand_imm(&b, old_v, 0x00ffffffu),
                                               nir_ishl_imm(&b, sv, 24));
                     nir_store_global(&b, nv, dp, .write_mask = 1, .align_mul = 4);
                  }
                  nir_pop_if(&b, NULL);
               }
               nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);

            nir_store_var(&b, x_var, nir_iadd_imm(&b, x, 64), 1);
         }
         nir_pop_loop(&b, NULL);

         nir_store_var(&b, y_var, nir_iadd_imm(&b, y, 8), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_store_var(&b, s_var, nir_iadd_imm(&b, s, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   uint32_t dyn_base[ADVK_MAX_SETS] = {};
   struct advk_shader *cs_sh = NULL;
   VkResult res = advk_lower_and_compile_nir(dev, b.shader, NULL, dyn_base, 32, &cs_sh);
   ralloc_free(b.shader);

   struct advk_pipeline *pipe = NULL;
   if (res == VK_SUCCESS && cs_sh) {
      pipe = static_cast<struct advk_pipeline *>(
         vk_object_zalloc(&dev->vk, NULL, sizeof(*pipe), VK_OBJECT_TYPE_PIPELINE));
      if (pipe) {
         pipe->bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
         pipe->push_constant_size = 32;
         pipe->cs = cs_sh;
         dev->copy_mem_to_img_indirect_pipe = pipe;
      } else {
         advk_shader_destroy(dev, cs_sh);
      }
   }
   simple_mtx_unlock(&dev->meta_mtx);
   return pipe;
}

static enum pipe_format
advk_raw_storage_pfmt(uint32_t cpp)
{
   switch (cpp) {
   case 1:  return PIPE_FORMAT_R8_UINT;
   case 2:  return PIPE_FORMAT_R16_UINT;
   case 4:  return PIPE_FORMAT_R32_UINT;
   case 8:  return PIPE_FORMAT_R32G32_UINT;
   case 16: return PIPE_FORMAT_R32G32B32A32_UINT;
   default: return PIPE_FORMAT_R32_UINT;
   }
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyMemoryIndirectNV(VkCommandBuffer commandBuffer,
                             VkDeviceAddress copyBufferAddress,
                             uint32_t copyCount,
                             uint32_t stride)
{
   VkCopyMemoryIndirectInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_INDIRECT_INFO_KHR,
      .copyCount = copyCount,
      .copyAddressRange = {
         .address = copyBufferAddress,
         .size = (uint64_t)copyCount * stride,
         .stride = stride,
      },
   };
   advk_CmdCopyMemoryIndirectKHR(commandBuffer, &info);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyMemoryToImageIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToImageIndirectInfoKHR *pCopyMemoryToImageIndirectInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pCopyMemoryToImageIndirectInfo ||
       pCopyMemoryToImageIndirectInfo->copyCount == 0 ||
       !pCopyMemoryToImageIndirectInfo->dstImage ||
       !pCopyMemoryToImageIndirectInfo->pImageSubresources)
      return;

   VK_FROM_HANDLE(advk_image, dst, pCopyMemoryToImageIndirectInfo->dstImage);
   struct advk_pipeline *meta = advk_get_copy_mem_to_img_indirect_pipe(cmd->device);
   if (!meta || !meta->cs)
      return;

   if (dst->ubwc_enabled && dst->ubwc_needs_init) {
      advk_init_ubwc_flag_buffer(cmd, dst, 0, dst->vk.array_layers);
      dst->ubwc_needs_init = false;
   }

   struct advk_pipeline *saved_pipe = cmd->compute_pipeline;
   struct advk_descriptor_set *saved_set0 = cmd->compute_desc.sets[0];
   uint8_t saved_pc[32];
   memcpy(saved_pc, cmd->push_constants, sizeof(saved_pc));

   bool is_3d = (dst->vk.image_type == VK_IMAGE_TYPE_3D);
   uint64_t addr = pCopyMemoryToImageIndirectInfo->copyAddressRange.address;
   uint32_t stride = (uint32_t)pCopyMemoryToImageIndirectInfo->copyAddressRange.stride;
   uint32_t total = pCopyMemoryToImageIndirectInfo->copyCount;
   uint32_t offset_idx = 0;

   struct advk_copy_m2i_meta {
      uint64_t dst_base_va;
      uint32_t dst_pitch;
      uint32_t dst_slice_stride;
      uint32_t cpp;
      uint32_t mode;
      uint32_t layer_count;
      uint32_t desc_slot;
   };

   while (offset_idx < total) {
      uint32_t chunk = MIN2(total - offset_idx, 256u);
      struct advk_cs_alloc meta_alloc = {};
      struct advk_cs_alloc desc_alloc = {};
      if (advk_cs_alloc_data(&cmd->sub_cs, chunk * (sizeof(struct advk_copy_m2i_meta) / 4u),
                             16u, &meta_alloc) != VK_SUCCESS ||
          advk_cs_alloc_data(&cmd->sub_cs, chunk * ADVK_DESC_STRIDE_DWORDS,
                             16u, &desc_alloc) != VK_SUCCESS)
         break;

      auto *metas = reinterpret_cast<struct advk_copy_m2i_meta *>(meta_alloc.map);
      uint32_t *descs = desc_alloc.map;
      memset(descs, 0, chunk * ADVK_DESC_STRIDE_BYTES);

      uint32_t bw0 = 1, bh0 = 1;
      for (uint32_t i = 0; i < chunk; i++) {
         const VkImageSubresourceLayers *sub =
            &pCopyMemoryToImageIndirectInfo->pImageSubresources[offset_idx + i];
         uint32_t plane = 0;
         if (dst->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
            plane = (sub->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT) ? 1u : 0u;
         else if (sub->aspectMask & VK_IMAGE_ASPECT_PLANE_2_BIT)
            plane = MIN2(2u, MAX2(dst->plane_count, 1u) - 1u);
         else if (sub->aspectMask & VK_IMAGE_ASPECT_PLANE_1_BIT)
            plane = MIN2(1u, MAX2(dst->plane_count, 1u) - 1u);

         const struct fdl_layout *pl = &dst->layout[plane];
         enum pipe_format pfmt = pl->format;
         uint32_t bw = util_format_get_blockwidth(pfmt);
         uint32_t bh = util_format_get_blockheight(pfmt);
         uint32_t cpp = util_format_get_blocksize(pfmt);
         if (i == 0) {
            bw0 = bw;
            bh0 = bh;
         }
         uint32_t mip = sub->mipLevel;
         uint32_t base_layer = is_3d ? 0u : sub->baseArrayLayer;
         uint32_t layer_cnt = is_3d ? 1u : vk_image_subresource_layer_count(&dst->vk, sub);
         uint64_t plane_va = dst->plane_iova[plane] ? dst->plane_iova[plane]
                                                    : (dst->iova + dst->plane_offset[plane]);
         bool is_z24s8 = (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT || pfmt == PIPE_FORMAT_Z24X8_UNORM);
         bool tiled = (fdl_tile_mode(pl, mip) != TILE6_LINEAR);

         uint32_t mode = 0;
         if (is_z24s8 && sub->aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT)
            mode = 2;
         else if (is_z24s8 && sub->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT)
            mode = 3;
         else if (tiled && (cpp == 1 || cpp == 2 || cpp == 4 || cpp == 8 || cpp == 16))
            mode = 1;

         metas[i] = {
            .dst_base_va = plane_va + fdl_surface_offset(pl, mip, base_layer),
            .dst_pitch = fdl_pitch(pl, mip),
            .dst_slice_stride = fdl_layer_stride(pl, mip),
            .cpp = cpp,
            .mode = mode,
            .layer_count = layer_cnt,
            .desc_slot = i,
         };

         if (mode == 1) {
            struct fdl_layout raw_l = *pl;
            raw_l.format = advk_raw_storage_pfmt(cpp);
            raw_l.width0 = DIV_ROUND_UP(u_minify(pl->width0, mip), bw);
            raw_l.height0 = DIV_ROUND_UP(u_minify(pl->height0, mip), bh);
            raw_l.depth0 = is_3d ? u_minify(pl->depth0, mip) : 1u;
            raw_l.mip_levels = 1;
            raw_l.ubwc = false;
            raw_l.slices[0] = pl->slices[mip];
            if (pl->tile_mode != TILE6_LINEAR)
               raw_l.tile_mode = fdl_tile_mode(pl, mip);

            struct fdl_view_args vargs = {
               .iova = plane_va,
               .base_miplevel = 0,
               .level_count = 1,
               .base_array_layer = base_layer,
               .layer_count = is_3d ? 1u : layer_cnt,
               .storage_z_slice_offset = 0,
               .storage_z_slice_count = is_3d ? raw_l.depth0 : 1u,
               .swiz = { PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W },
               .format = raw_l.format,
               .type = is_3d ? FDL_VIEW_TYPE_3D : FDL_VIEW_TYPE_2D,
            };
            struct fdl6_view view = {};
            advk_init_fdl_view(cmd->device, &view, &raw_l, &vargs);
            memcpy(descs + i * ADVK_DESC_STRIDE_DWORDS, view.storage_descriptor,
                   sizeof(view.storage_descriptor));
         }
      }

      uint32_t pc_words[8] = {
         (uint32_t)(addr & 0xffffffffu),
         (uint32_t)(addr >> 32),
         stride,
         is_3d ? 1u : 0u,
         (uint32_t)(meta_alloc.iova & 0xffffffffu),
         (uint32_t)(meta_alloc.iova >> 32),
         bw0,
         bh0,
      };
      struct advk_descriptor_set tmp_set = {};
      tmp_set.iova = desc_alloc.iova;
      cmd->compute_pipeline = meta;
      cmd->compute_desc.sets[0] = &tmp_set;
      cmd->compute_desc.dirty = true;
      memcpy(cmd->push_constants, pc_words, sizeof(pc_words));
      cmd->compute_pipeline_dirty = true;
      cmd->compute_push_dirty = true;

      ADVK_CALLX(cmd->device, advk_emit_compute_state)(cmd, chunk, 8, 1, 0, 0, 0, 0);

      addr += (uint64_t)chunk * stride;
      offset_idx += chunk;
   }

   cmd->compute_pipeline = saved_pipe;
   cmd->compute_desc.sets[0] = saved_set0;
   memcpy(cmd->push_constants, saved_pc, sizeof(saved_pc));
   cmd->compute_pipeline_dirty = true;
   cmd->compute_push_dirty = true;
   cmd->compute_desc.dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyMemoryToImageIndirectNV(
   VkCommandBuffer commandBuffer,
   VkDeviceAddress copyBufferAddress,
   uint32_t copyCount,
   uint32_t stride,
   VkImage dstImage,
   VkImageLayout dstImageLayout,
   const VkImageSubresourceLayers *pImageSubresources)
{
   VkCopyMemoryToImageIndirectInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INDIRECT_INFO_KHR,
      .copyCount = copyCount,
      .copyAddressRange = {
         .address = copyBufferAddress,
         .size = (uint64_t)copyCount * stride,
         .stride = stride,
      },
      .dstImage = dstImage,
      .dstImageLayout = dstImageLayout,
      .pImageSubresources = pImageSubresources,
   };
   advk_CmdCopyMemoryToImageIndirectKHR(commandBuffer, &info);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdFillBuffer(VkCommandBuffer commandBuffer,
                   VkBuffer dstBuffer,
                   VkDeviceSize dstOffset,
                   VkDeviceSize size,
                   uint32_t data)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, dst, dstBuffer);
   if (!dst)
      return;

   uint64_t actual_size = vk_buffer_range(&dst->vk, dstOffset, size);
   advk_fill_iova_u32(cmd, dst->iova + dstOffset, actual_size / 4u, data);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdFillMemoryKHR(VkCommandBuffer commandBuffer,
                      const VkDeviceAddressRangeKHR *pDstRange,
                      VkAddressCommandFlagsKHR dstFlags,
                      uint32_t data)
{
   (void)dstFlags;
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pDstRange || !pDstRange->address || pDstRange->size < 4)
      return;
   advk_fill_iova_u32(cmd, pDstRange->address, pDstRange->size / 4u, data);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdExecuteCommands(VkCommandBuffer commandBuffer,
                        uint32_t commandBufferCount,
                        const VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);

   /* Secondary CBs only run Sysmem/A2D/compute and cannot issue
    * CP_SET_THREAD_CONTROL inside IB2; flush any pending Hybrid-Z/GMEM state
    * and ensure Sysmem CCU in primary IB1. */
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cmd->render.active) {
      if (cmd->pending_flushes != 0 ||
          (cmd->ccu_mode != ADVK_CCU_UNKNOWN && cmd->ccu_mode != ADVK_CCU_SYSMEM)) {
         ADVK_CALLX(cmd->device, advk_emit_barrier_hw)(cmd, true, true, true, false);
         cmd->need_cache_flush = false;
         cmd->pending_flushes = 0;
      }
      advk_emit_ccu_config_mode(cmd, ADVK_CCU_SYSMEM);
   }

   /* For VK_EXT_nested_command_buffer: flatten secondary-in-secondary into
    * flat cs.entries[] so primary execution only ever issues 1-level IB1->IB2
    * on both A7xx and A8xx (arbitrary nesting depth, zero IB2->IB2 faults!). */
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      advk_cs_end_entry(&cmd->cs);
      for (uint32_t i = 0; i < commandBufferCount; i++) {
         VK_FROM_HANDLE(advk_cmd_buffer, sec, pCommandBuffers[i]);
         if (!sec)
            continue;
         uint32_t base_entry = cmd->cs.entry_count;
         for (uint32_t e = 0; e < sec->cs.entry_count; e++) {
            const struct advk_cs_entry *ent = &sec->cs.entries[e];
            if (!ent->bo || ent->size == 0)
               continue;
            advk_cs_append_entry(&cmd->cs, ent);
            advk_cmd_ref_bo(cmd, ent->bo);
         }
         for (uint32_t b = 0; b < sec->ref_bo_count; b++)
            advk_cmd_ref_bo(cmd, sec->ref_bos[b]);
         if (sec->render.inherited && cmd->render.inherited) {
            for (uint32_t c = 0; c < sec->render.gmem_clear_count; c++) {
               if (cmd->render.gmem_clear_count < ADVK_MAX_GMEM_CLEARS) {
                  struct advk_gmem_clear_op cop = sec->render.gmem_clears[c];
                  cop.draw_cs_end_entry += base_entry;
                  cmd->render.gmem_clears[cmd->render.gmem_clear_count++] = cop;
               }
            }
         }
         if (sec->need_cache_flush || sec->pending_flushes) {
            cmd->need_cache_flush = true;
            cmd->pending_flushes |= sec->pending_flushes;
         }
      }
   } else {
      struct advk_cs *cs = advk_draw_cs(cmd);

      for (uint32_t i = 0; i < commandBufferCount; i++) {
         VK_FROM_HANDLE(advk_cmd_buffer, sec, pCommandBuffers[i]);
         if (!sec)
            continue;
         for (uint32_t b = 0; b < sec->ref_bo_count; b++)
            advk_cmd_ref_bo(cmd, sec->ref_bos[b]);
         uint32_t cur_entry = 0;
         uint32_t clear_cnt = sec->render.inherited ? sec->render.gmem_clear_count : 0u;
         for (uint32_t c = 0; c < clear_cnt; c++) {
            const struct advk_gmem_clear_op *cop = &sec->render.gmem_clears[c];
            for (uint32_t e = cur_entry; e < cop->draw_cs_end_entry && e < sec->cs.entry_count; e++) {
               const struct advk_cs_entry *ent = &sec->cs.entries[e];
               if (!ent->bo || ent->size == 0)
                  continue;
               advk_cmd_ref_bo(cmd, ent->bo);
               advk_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
               advk_cs_emit_qw(cs, ent->bo->iova + ent->offset);
               advk_cs_emit(cs, ent->size / 4u);
            }
            cur_entry = cop->draw_cs_end_entry;

            VkClearAttachment att = {
               .aspectMask = cop->aspect_mask,
               .colorAttachment = cop->color_attachment,
               .clearValue = cop->clear_value,
            };
            VkClearRect rect = {
               .rect = cop->rect,
               .baseArrayLayer = 0,
               .layerCount = 1,
            };
            advk_CmdClearAttachments(commandBuffer, 1, &att, 1, &rect);
         }
         for (uint32_t e = cur_entry; e < sec->cs.entry_count; e++) {
            const struct advk_cs_entry *ent = &sec->cs.entries[e];
            if (!ent->bo || ent->size == 0)
               continue;
            advk_cmd_ref_bo(cmd, ent->bo);
            advk_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
            advk_cs_emit_qw(cs, ent->bo->iova + ent->offset);
            advk_cs_emit(cs, ent->size / 4u);
         }
         if (sec->need_cache_flush || sec->pending_flushes) {
            cmd->need_cache_flush = true;
            cmd->pending_flushes |= sec->pending_flushes;
         }
      }
   }

   /* Secondary command buffers clobber GPU state; force primary re-emission. */
   cmd->graphics_pipeline_dirty = true;
   cmd->graphics_desc.dirty = true;
   cmd->last_gfx_desc_valid = false;
   cmd->last_cs_desc_valid = false;
   cmd->last_op_was_a2d = false;
   cmd->graphics_push_dirty = true;
   cmd->gfx_push_dirty_dwords = ~0ull;
   cmd->vfd_dirty = true;
   cmd->index_type_dirty = true;
   cmd->compute_pipeline_dirty = true;
   cmd->compute_desc.dirty = true;
   cmd->compute_push_dirty = true;
   vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
}

static void
advk_begin_cond_render_iova(struct advk_cmd_buffer *cmd,
                            uint64_t src_va,
                            bool inverted)
{
   if (cmd->render.active && cmd->render.use_gmem)
      cmd->render.force_sysmem = true;

   uint64_t scratch_va = advk_global_iova(cmd->device, cs_scratch[0]);
   struct advk_cs *cs = advk_draw_cs(cmd);

   /* Zero-extend the 32-bit Vulkan predicate dword into a 64-bit slot for
    * Adreno's native 64-bit CP_SET_DRAW_PREDICATE(PRED_SRC_MEM). */
   advk_cs_emit_pkt7(cs, CP_MEM_WRITE, 4);
   advk_cs_emit_qw(cs, scratch_va);
   advk_cs_emit(cs, 0);
   advk_cs_emit(cs, 0);

   advk_cs_emit_pkt7(cs, CP_MEMCPY, 5);
   advk_cs_emit(cs, 1);
   advk_cs_emit_qw(cs, src_va);
   advk_cs_emit_qw(cs, scratch_va);

   advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   advk_cs_emit_wfm(cs);

   /* CP_DRAW_PRED_ENABLE_GLOBAL(1) resets the internal predicate to passing
    * and sets local enable=1, so it MUST precede CP_SET_DRAW_PREDICATE! */
   advk_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_GLOBAL, 1);
   advk_cs_emit(cs, 1);

   advk_cs_emit_pkt7(cs, CP_SET_DRAW_PREDICATE, 3);
   advk_cs_emit(cs, CP_SET_DRAW_PREDICATE_0_SRC(PRED_SRC_MEM) |
                    CP_SET_DRAW_PREDICATE_0_TEST(inverted ? EQ_0_PASS : NE_0_PASS));
   advk_cs_emit_qw(cs, scratch_va);

   advk_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_LOCAL, 1);
   advk_cs_emit(cs, 1);

   cmd->cond_render_active = true;
   cmd->cond_render_inverted = inverted;
   cmd->cond_render_iova = src_va;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBeginConditionalRenderingEXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfoEXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_buffer, buf, pConditionalRenderingBegin->buffer);
   if (!buf)
      return;

   bool inverted =
      (pConditionalRenderingBegin->flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0;
   advk_begin_cond_render_iova(cmd, buf->iova + pConditionalRenderingBegin->offset, inverted);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBeginConditionalRendering2EXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pConditionalRenderingBegin || !pConditionalRenderingBegin->addressRange.address)
      return;

   bool inverted =
      (pConditionalRenderingBegin->flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0;
   advk_begin_cond_render_iova(cmd, pConditionalRenderingBegin->addressRange.address, inverted);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   struct advk_cs *cs = advk_draw_cs(cmd);
   advk_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_LOCAL, 1);
   advk_cs_emit(cs, 0);
   advk_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_GLOBAL, 1);
   advk_cs_emit(cs, 0);
   cmd->cond_render_active = false;
   cmd->cond_render_inverted = false;
   cmd->cond_render_iova = 0;
   cmd->active_external_queries = 0;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdSetEvent2(VkCommandBuffer commandBuffer,
                  VkEvent _event,
                  const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_event, ev, _event);
   (void)pDependencyInfo;
   if (!ev)
      return;
   if (cmd->need_cache_flush) {
      ADVK_CALLX(cmd->device, advk_emit_barrier_hw)(cmd, true, false, true, false);
      cmd->need_cache_flush = false;
   }
   struct advk_cs *cs = advk_draw_cs(cmd);
   advk_cmd_ref_bo(cmd, ev->bo);
   advk_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   advk_cs_emit_qw(cs, ev->iova);
   advk_cs_emit(cs, 1);
   advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdResetEvent2(VkCommandBuffer commandBuffer,
                    VkEvent _event,
                    VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_event, ev, _event);
   (void)stageMask;
   if (!ev)
      return;
   if (cmd->need_cache_flush) {
      ADVK_CALLX(cmd->device, advk_emit_barrier_hw)(cmd, true, false, true, false);
      cmd->need_cache_flush = false;
   }
   struct advk_cs *cs = advk_draw_cs(cmd);
   advk_cmd_ref_bo(cmd, ev->bo);
   advk_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   advk_cs_emit_qw(cs, ev->iova);
   advk_cs_emit(cs, 0);
   advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdWaitEvents2(VkCommandBuffer commandBuffer,
                    uint32_t eventCount,
                    const VkEvent *pEvents,
                    const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   (void)pDependencyInfos;
   struct advk_cs *cs = advk_draw_cs(cmd);
   for (uint32_t i = 0; i < eventCount; i++) {
      VK_FROM_HANDLE(advk_event, ev, pEvents[i]);
      if (!ev)
         continue;
      advk_cmd_ref_bo(cmd, ev->bo);
      advk_cs_emit_pkt7(cs, CP_WAIT_REG_MEM, 6);
      advk_cs_emit(cs, CP_WAIT_REG_MEM_0_FUNCTION(WRITE_EQ) |
                       CP_WAIT_REG_MEM_0_POLL(POLL_MEMORY));
      advk_cs_emit_qw(cs, ev->iova);
      advk_cs_emit(cs, 1);
      advk_cs_emit(cs, ~0u);
      advk_cs_emit(cs, 16);
   }
   ADVK_CALLX(cmd->device, advk_emit_barrier_hw)(cmd, true, true, true, true);
   if (!cmd->render.active)
      cmd->need_cache_flush = false;
}

/* =========================================================================
 * A7xx / A8xx Hardware Queries & AMD Buffer Markers
 * ========================================================================= */

template <chip CHIP>
static inline void
advk_emit_counter_barrier(struct advk_cs *cs)
{
   advk_cs_emit_wfi(cs);
   if constexpr (CHIP >= A8XX) {
      advk_cs_emit_pkt7(cs, CP_BARRIER, 1);
      advk_cs_emit(cs, 1);
   }
}

template <chip CHIP>
static inline uint32_t
advk_alwayson_reg(void)
{
   if constexpr (CHIP >= A8XX)
      return REG_A8XX_CP_ALWAYS_ON_COUNTER;
   else
      return REG_A6XX_CP_ALWAYS_ON_COUNTER;
}

template <chip CHIP>
static uint32_t
advk_pipestat_reg(uint32_t vk_bit)
{
   if constexpr (CHIP >= A8XX) {
      switch (vk_bit) {
      case 0:  return REG_A8XX_RBBM_PIPESTAT_IAVERTICES;
      case 1:  return REG_A8XX_RBBM_PIPESTAT_IAPRIMITIVES;
      case 2:  return REG_A8XX_RBBM_PIPESTAT_VSINVOCATIONS;
      case 3:  return REG_A8XX_RBBM_PIPESTAT_GSINVOCATIONS;
      case 4:  return REG_A8XX_RBBM_PIPESTAT_GSPRIMITIVES;
      case 5:  return REG_A8XX_RBBM_PIPESTAT_CINVOCATIONS;
      case 6:  return REG_A8XX_RBBM_PIPESTAT_CPRIMITIVES;
      case 7:  return REG_A8XX_RBBM_PIPESTAT_PSINVOCATIONS;
      case 8:  return REG_A8XX_RBBM_PIPESTAT_HSINVOCATIONS;
      case 9:  return REG_A8XX_RBBM_PIPESTAT_DSINVOCATIONS;
      case 10: return REG_A8XX_RBBM_PIPESTAT_CSINVOCATIONS;
      default: return REG_A8XX_RBBM_PIPESTAT_CINVOCATIONS;
      }
   } else {
      switch (vk_bit) {
      case 0:  return REG_A6XX_RBBM_PIPESTAT_IAVERTICES;
      case 1:  return REG_A6XX_RBBM_PIPESTAT_IAPRIMITIVES;
      case 2:  return REG_A6XX_RBBM_PIPESTAT_VSINVOCATIONS;
      case 3:  return REG_A6XX_RBBM_PIPESTAT_GSINVOCATIONS;
      case 4:  return REG_A6XX_RBBM_PIPESTAT_GSPRIMITIVES;
      case 5:  return REG_A6XX_RBBM_PIPESTAT_CINVOCATIONS;
      case 6:  return REG_A6XX_RBBM_PIPESTAT_CPRIMITIVES;
      case 7:  return REG_A6XX_RBBM_PIPESTAT_PSINVOCATIONS;
      case 8:  return REG_A6XX_RBBM_PIPESTAT_HSINVOCATIONS;
      case 9:  return REG_A6XX_RBBM_PIPESTAT_DSINVOCATIONS;
      case 10: return REG_A6XX_RBBM_PIPESTAT_CSINVOCATIONS;
      default: return REG_A6XX_RBBM_PIPESTAT_CINVOCATIONS;
      }
   }
}

static inline void
advk_emit_reg_to_mem64(struct advk_cs *cs, uint32_t reg, uint64_t dst_va)
{
   advk_cs_emit_pkt7(cs, CP_REG_TO_MEM, 3);
   advk_cs_emit(cs, CP_REG_TO_MEM_0_REG(reg) |
                    CP_REG_TO_MEM_0_CNT(2) |
                    CP_REG_TO_MEM_0_IS_64B);
   advk_cs_emit_qw(cs, dst_va);
}

static inline void
advk_emit_accum_diff64(struct advk_cs *cs,
                       uint64_t res_va,
                       uint64_t stop_va,
                       uint64_t start_va)
{
   advk_cs_emit_pkt7(cs, CP_MEM_TO_MEM, 9);
   advk_cs_emit(cs, CP_MEM_TO_MEM_0_NEG_C |
                    CP_MEM_TO_MEM_0_DOUBLE |
                    CP_MEM_TO_MEM_0_WAIT_FOR_MEM_WRITES);
   advk_cs_emit_qw(cs, res_va);
   advk_cs_emit_qw(cs, res_va);
   advk_cs_emit_qw(cs, stop_va);
   advk_cs_emit_qw(cs, start_va);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdResetQueryPool(VkCommandBuffer commandBuffer,
                       VkQueryPool _queryPool,
                       uint32_t firstQuery,
                       uint32_t queryCount)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pool || queryCount == 0 || firstQuery >= pool->vk.query_count)
      return;

   uint32_t cnt = MIN2(queryCount, pool->vk.query_count - firstQuery);
   advk_cmd_ref_bo(cmd, pool->bo);
   advk_cs_emit_wfi(&cmd->cs);
   uint64_t va = pool->iova + (uint64_t)firstQuery * pool->stride;
   advk_fill_iova_u32(cmd, va, (cnt * pool->stride) / 4u, 0);
   advk_cs_emit_pkt7(&cmd->cs, CP_WAIT_MEM_WRITES, 0);
   advk_cs_emit_wfm(&cmd->cs);
}

template <chip CHIP>
static void
advk_cmd_begin_query_hw(struct advk_cmd_buffer *cmd,
                        struct advk_query_pool *pool,
                        uint32_t query,
                        uint32_t index)
{
   if (cmd->render.active) {
      if (cmd->render.use_gmem)
         cmd->render.force_sysmem = true;
      if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION)
         cmd->render.lrz_valid = false;
   } else {
      cmd->active_external_queries++;
   }

   advk_cmd_ref_bo(cmd, pool->bo);
   struct advk_cs *cs = advk_draw_cs(cmd);
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   uint64_t slot_va = pool->iova + (uint64_t)query * pool->stride;

   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION: {
      uint64_t start_va = slot_va + 16;
      advk_cs_emit_regs(cs, A6XX_RB_SAMPLE_COUNTER_CNTL(.copy = true));
      if (cmd->device->pdev->info->props.has_event_write_sample_count) {
         advk_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 3);
         advk_cs_emit(cs, CP_EVENT_WRITE7_0(
            .event = ZPASS_DONE,
            .write_sample_count = true,
         ).value);
         advk_cs_emit_qw(cs, start_va);
      } else {
         advk_cs_emit_regs(cs, A6XX_RB_SAMPLE_COUNTER_BASE(.qword = start_va));
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_ZPASS_DONE);
      }
      break;
   }
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT: {
      if (index > 0)
         break;
      advk_emit_counter_barrier<CHIP>(cs);
      advk_cs_emit_event<CHIP>(cs, seqno_va, FD_START_PRIMITIVE_CTRS);
      advk_emit_reg_to_mem64(cs, advk_pipestat_reg<CHIP>(5), slot_va + 16);
      break;
   }
   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      advk_emit_counter_barrier<CHIP>(cs);
      bool need_prim = false, need_frag = false, need_comp = false;
      for (uint32_t s = 0; s < pool->stat_count; s++) {
         uint32_t b = pool->stat_bits[s];
         if (b == 7) need_frag = true;
         else if (b == 10) need_comp = true;
         else need_prim = true;
      }
      if (need_prim)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_START_PRIMITIVE_CTRS);
      if (need_frag)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_START_FRAGMENT_CTRS);
      if (need_comp)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_START_COMPUTE_CTRS);
      for (uint32_t s = 0; s < pool->stat_count; s++) {
         advk_emit_reg_to_mem64(cs, advk_pipestat_reg<CHIP>(pool->stat_bits[s]),
                                slot_va + 16 + s * 32);
      }
      break;
   }
   default:
      break;
   }
}

template <chip CHIP>
static void
advk_cmd_end_query_hw(struct advk_cmd_buffer *cmd,
                      struct advk_query_pool *pool,
                      uint32_t query,
                      uint32_t index)
{
   if (!cmd->render.active && cmd->active_external_queries > 0)
      cmd->active_external_queries--;

   advk_cmd_ref_bo(cmd, pool->bo);
   struct advk_cs *cs = advk_draw_cs(cmd);
   uint64_t seqno_va = advk_global_iova(cmd->device, seqno_dummy);
   uint64_t slot_va = pool->iova + (uint64_t)query * pool->stride;

   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION: {
      uint64_t start_va = slot_va + 16;
      uint64_t res_va = slot_va + 24;
      uint64_t stop_va = slot_va + 32;
      advk_cs_emit_regs(cs, A6XX_RB_SAMPLE_COUNTER_CNTL(.copy = true));
      if (cmd->device->pdev->info->props.has_event_write_sample_count) {
         advk_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 3);
         advk_cs_emit(cs, CP_EVENT_WRITE7_0(
            .event = ZPASS_DONE,
            .write_sample_count = true,
         ).value);
         advk_cs_emit_qw(cs, stop_va);
      } else {
         advk_cs_emit_regs(cs, A6XX_RB_SAMPLE_COUNTER_BASE(.qword = stop_va));
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_ZPASS_DONE);
      }
      advk_emit_counter_barrier<CHIP>(cs);
      advk_emit_accum_diff64(cs, res_va, stop_va, start_va);
      break;
   }
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT: {
      if (index == 0) {
         advk_emit_counter_barrier<CHIP>(cs);
         advk_emit_reg_to_mem64(cs, advk_pipestat_reg<CHIP>(5), slot_va + 32);
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_STOP_PRIMITIVE_CTRS);
         advk_emit_accum_diff64(cs, slot_va + 24, slot_va + 32, slot_va + 16);
      }
      break;
   }
   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      advk_emit_counter_barrier<CHIP>(cs);
      bool need_prim = false, need_frag = false, need_comp = false;
      for (uint32_t s = 0; s < pool->stat_count; s++) {
         uint32_t b = pool->stat_bits[s];
         if (b == 7) need_frag = true;
         else if (b == 10) need_comp = true;
         else need_prim = true;
         advk_emit_reg_to_mem64(cs, advk_pipestat_reg<CHIP>(b),
                                slot_va + 16 + s * 32 + 16);
      }
      if (need_prim)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_STOP_PRIMITIVE_CTRS);
      if (need_frag)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_STOP_FRAGMENT_CTRS);
      if (need_comp)
         advk_cs_emit_event<CHIP>(cs, seqno_va, FD_STOP_COMPUTE_CTRS);
      for (uint32_t s = 0; s < pool->stat_count; s++) {
         uint64_t base = slot_va + 16 + s * 32;
         advk_emit_accum_diff64(cs, base + 8, base + 16, base);
      }
      break;
   }
   default:
      break;
   }

   advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   uint32_t mv_cnt = (cmd->render.active && cmd->render.view_mask)
                        ? (uint32_t)util_bitcount(cmd->render.view_mask) : 1u;
   for (uint32_t m = 0; m < mv_cnt && query + m < pool->vk.query_count; m++) {
      uint64_t avail_va = pool->iova + (uint64_t)(query + m) * pool->stride;
      advk_cs_emit_pkt7(cs, CP_MEM_WRITE, 4);
      advk_cs_emit_qw(cs, avail_va);
      advk_cs_emit(cs, 1);
      advk_cs_emit(cs, 0);
   }
   advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBeginQuery(VkCommandBuffer commandBuffer,
                   VkQueryPool _queryPool,
                   uint32_t query,
                   VkQueryControlFlags flags)
{
   (void)flags;
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pool || query >= pool->vk.query_count)
      return;
   ADVK_CALLX(cmd->device, advk_cmd_begin_query_hw)(cmd, pool, query, 0);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer,
                             VkQueryPool _queryPool,
                             uint32_t query,
                             VkQueryControlFlags flags,
                             uint32_t index)
{
   (void)flags;
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pool || query >= pool->vk.query_count)
      return;
   ADVK_CALLX(cmd->device, advk_cmd_begin_query_hw)(cmd, pool, query, index);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdEndQuery(VkCommandBuffer commandBuffer,
                 VkQueryPool _queryPool,
                 uint32_t query)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pool || query >= pool->vk.query_count)
      return;
   ADVK_CALLX(cmd->device, advk_cmd_end_query_hw)(cmd, pool, query, 0);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer,
                           VkQueryPool _queryPool,
                           uint32_t query,
                           uint32_t index)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pool || query >= pool->vk.query_count)
      return;
   ADVK_CALLX(cmd->device, advk_cmd_end_query_hw)(cmd, pool, query, index);
}

template <chip CHIP>
static void
advk_cmd_write_timestamp2_hw(struct advk_cmd_buffer *cmd,
                             VkPipelineStageFlags2 stage,
                             struct advk_query_pool *pool,
                             uint32_t query)
{
   if (cmd->render.active && cmd->render.use_gmem)
      cmd->render.force_sysmem = true;

   advk_cmd_ref_bo(cmd, pool->bo);
   struct advk_cs *cs = advk_draw_cs(cmd);
   if (stage != VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
      advk_emit_counter_barrier<CHIP>(cs);

   uint32_t mv_cnt = (cmd->render.active && cmd->render.view_mask)
                        ? (uint32_t)util_bitcount(cmd->render.view_mask) : 1u;
   for (uint32_t m = 0; m < mv_cnt && query + m < pool->vk.query_count; m++) {
      uint64_t slot_va = pool->iova + (uint64_t)(query + m) * pool->stride;
      advk_emit_reg_to_mem64(cs, advk_alwayson_reg<CHIP>(), slot_va + 16);
      advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
      advk_cs_emit_pkt7(cs, CP_MEM_WRITE, 4);
      advk_cs_emit_qw(cs, slot_va);
      advk_cs_emit(cs, 1);
      advk_cs_emit(cs, 0);
   }
   advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                        VkPipelineStageFlags2 stage,
                        VkQueryPool _queryPool,
                        uint32_t query)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pool || query >= pool->vk.query_count)
      return;
   ADVK_CALLX(cmd->device, advk_cmd_write_timestamp2_hw)(cmd, stage, pool, query);
}

static void
advk_copy_query_pool_results_iova(struct advk_cmd_buffer *cmd,
                                  struct advk_query_pool *pool,
                                  uint32_t firstQuery,
                                  uint32_t queryCount,
                                  uint64_t dst_base_va,
                                  VkDeviceSize stride,
                                  VkQueryResultFlags flags)
{
   if (!pool || !dst_base_va || queryCount == 0 || firstQuery >= pool->vk.query_count)
      return;

   advk_cmd_ref_bo(cmd, pool->bo);
   struct advk_cs *cs = &cmd->cs;
   const bool wait = (flags & VK_QUERY_RESULT_WAIT_BIT) != 0;
   const bool partial = (flags & VK_QUERY_RESULT_PARTIAL_BIT) != 0;
   const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
   const bool is_64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
   const uint32_t val_dw = is_64 ? 2u : 1u;
   const uint32_t val_bytes = val_dw * 4u;
   const uint32_t num_vals = (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS)
                                ? pool->stat_count : 1u;

   advk_cs_emit_wfi(cs);
   advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   advk_cs_emit_wfm(cs);

   for (uint32_t i = 0; i < queryCount; i++) {
      uint32_t q = firstQuery + i;
      if (q >= pool->vk.query_count)
         break;
      uint64_t slot_va = pool->iova + (uint64_t)q * pool->stride;
      uint64_t dst_va = dst_base_va + i * stride;

      if (wait) {
         advk_cs_emit_pkt7(cs, CP_WAIT_REG_MEM, 6);
         advk_cs_emit(cs, CP_WAIT_REG_MEM_0_FUNCTION(WRITE_NE) |
                          CP_WAIT_REG_MEM_0_POLL(POLL_MEMORY));
         advk_cs_emit_qw(cs, slot_va);
         advk_cs_emit(cs, 0);
         advk_cs_emit(cs, ~0u);
         advk_cs_emit(cs, 16);
      }

      if (!wait && !partial) {
         /* Keep CP_COND_EXEC + all CP_MEMCPY packets contiguous in the same BO. */
         uint32_t body_dw = 6u * num_vals;
         if (!advk_cs_ensure(cs, 7u + body_dw))
            return;
         advk_cs_emit_pkt7(cs, CP_COND_EXEC, 6);
         advk_cs_emit_qw(cs, slot_va);
         advk_cs_emit_qw(cs, advk_global_iova(cmd->device, seqno_dummy));
         advk_cs_emit(cs, 1);
         advk_cs_emit(cs, body_dw);
      }

      for (uint32_t s = 0; s < num_vals; s++) {
         uint64_t src_val_va;
         if (pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP)
            src_val_va = slot_va + 16;
         else if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS)
            src_val_va = slot_va + 16 + s * 32 + 8;
         else
            src_val_va = slot_va + 24;

         advk_cs_emit_pkt7(cs, CP_MEMCPY, 5);
         advk_cs_emit(cs, val_dw);
         advk_cs_emit_qw(cs, src_val_va);
         advk_cs_emit_qw(cs, dst_va + (uint64_t)s * val_bytes);
      }

      if (with_avail) {
         advk_cs_emit_pkt7(cs, CP_MEMCPY, 5);
         advk_cs_emit(cs, val_dw);
         advk_cs_emit_qw(cs, slot_va);
         advk_cs_emit_qw(cs, dst_va + (uint64_t)num_vals * val_bytes);
      }
   }

   advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   advk_cs_emit_wfm(cs);
   cmd->need_cache_flush = true;
   cmd->pending_flushes |= ADVK_FLUSH_UCHE | ADVK_INV_UCHE |
                           ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer,
                             VkQueryPool _queryPool,
                             uint32_t firstQuery,
                             uint32_t queryCount,
                             VkBuffer _dstBuffer,
                             VkDeviceSize dstOffset,
                             VkDeviceSize stride,
                             VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   VK_FROM_HANDLE(advk_buffer, dst, _dstBuffer);
   if (!dst)
      return;
   advk_copy_query_pool_results_iova(cmd, pool, firstQuery, queryCount,
                                     dst->iova + dstOffset, stride, flags);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdCopyQueryPoolResultsToMemoryKHR(
   VkCommandBuffer commandBuffer,
   VkQueryPool _queryPool,
   uint32_t firstQuery,
   uint32_t queryCount,
   const VkStridedDeviceAddressRangeKHR *pDstRange,
   VkAddressCommandFlagsKHR dstFlags,
   VkQueryResultFlags queryResultFlags)
{
   (void)dstFlags;
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(advk_query_pool, pool, _queryPool);
   if (!pDstRange)
      return;
   advk_copy_query_pool_results_iova(cmd, pool, firstQuery, queryCount,
                                     pDstRange->address, pDstRange->stride,
                                     queryResultFlags);
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdWriteMarkerToMemoryAMD(VkCommandBuffer commandBuffer,
                               const VkMemoryMarkerInfoAMD *pInfo)
{
   VK_FROM_HANDLE(advk_cmd_buffer, cmd, commandBuffer);
   if (!pInfo || !pInfo->dstRange.address)
      return;
   struct advk_cs *cs = advk_draw_cs(cmd);
   if (pInfo->stage != VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
      advk_cs_emit_wfi(cs);
   advk_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   advk_cs_emit_qw(cs, pInfo->dstRange.address);
   advk_cs_emit(cs, pInfo->marker);
   advk_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   cmd->need_cache_flush = true;
   cmd->pending_flushes |= ADVK_FLUSH_UCHE | ADVK_INV_UCHE |
                           ADVK_INV_CCU_COLOR | ADVK_INV_CCU_DEPTH;
}

VKAPI_ATTR void VKAPI_CALL
advk_CmdWriteBufferMarker2AMD(VkCommandBuffer commandBuffer,
                              VkPipelineStageFlags2 stage,
                              VkBuffer dstBuffer,
                              VkDeviceSize dstOffset,
                              uint32_t marker)
{
   VK_FROM_HANDLE(advk_buffer, buf, dstBuffer);
   if (!buf || !buf->iova)
      return;
   VkMemoryMarkerInfoAMD info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
      .stage = stage,
      .dstRange = { .address = buf->iova + dstOffset, .size = 4 },
      .marker = marker,
   };
   advk_CmdWriteMarkerToMemoryAMD(commandBuffer, &info);
}
