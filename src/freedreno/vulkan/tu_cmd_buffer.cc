/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * SPDX-License-Identifier: MIT
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 */

#include "tu_cmd_buffer.h"

#include "vk_common_entrypoints.h"
#include "vk_log.h"
#include "vk_render_pass.h"
#include "vk_meta.h"
#include "vk_shader_module.h"
#include "vk_util.h"
#include "nir/nir_builder.h"

#include "common/freedreno_gpu_event.h"
#include "common/freedreno_lrz.h"
#include "common/freedreno_vrs.h"
#include "tu_autotune.h"
#include "tu_pipeline.h"
#include "tu_buffer.h"
#include "tu_clear_blit.h"
#include "tu_cs.h"
#include "tu_event.h"
#include "tu_image.h"
#include "tu_knl.h"
#include "tu_perfetto.h"
#include "tu_query_pool.h"
#include "tu_scratch_ram.h"
#include "tu_subsampled_image.h"
#include "tu_tile_config.h"
#include "tu_tracepoints.h"
#include "tu_trace_bin_layout.h"

enum tu_cmd_buffer_status {
   TU_CMD_BUFFER_STATUS_IDLE = 0,
   TU_CMD_BUFFER_STATUS_ACTIVE = 1,
};

static struct tu_bo *
tu_cmd_buffer_setup_status_tracking(struct tu_device *device)
{
   struct tu_bo *status_bo;
   VkResult result;

   result = tu_bo_init_new_explicit_iova(
      device, NULL, &status_bo, sizeof(enum tu_cmd_buffer_status), 0, 0,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
         (device->physical_device->preferred_uncached_as_cached_index >= 0 ?
          VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0)
         ,
      TU_BO_ALLOC_INTERNAL_RESOURCE, NULL, "cmd_buffer_status");
   if (result != VK_SUCCESS)
      return NULL;

   result = tu_bo_map(device, status_bo, NULL);
   if (result != VK_SUCCESS)
      return NULL;

   return status_bo;
}

static VkResult
tu_cmd_buffer_status_check_idle(struct tu_cmd_buffer *cmd_buffer)
{
   if (cmd_buffer->status_bo == NULL)
      return VK_SUCCESS;

   const enum tu_cmd_buffer_status status =
      *static_cast<enum tu_cmd_buffer_status *>(cmd_buffer->status_bo->map);

   switch (status) {
   case TU_CMD_BUFFER_STATUS_IDLE:
      return VK_SUCCESS;

   case TU_CMD_BUFFER_STATUS_ACTIVE:
      mesa_loge("Trying to reset or destroy cmd_buffer %p while in use",
                cmd_buffer);
      return vk_errorf(cmd_buffer, VK_ERROR_UNKNOWN,
                       "Trying to reset or destroy while being used");
   default:
      mesa_loge("Something went wrong with cmd_buffer status tracking");
      return vk_error(cmd_buffer, VK_ERROR_UNKNOWN);
   }
}

static inline void
tu_cmd_buffer_status_gpu_write(struct tu_cmd_buffer *cmd_buffer,
                               enum tu_cmd_buffer_status status)
{
   struct tu_cs *cs = &cmd_buffer->cs;

   if (cmd_buffer->status_bo == NULL)
      return;

   static_assert(sizeof(uint32_t) == sizeof(status),
                 "Code below needs adjusting");
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   tu_cs_emit_qw(cs, cmd_buffer->status_bo->iova);
   tu_cs_emit(cs, static_cast<uint32_t>(status));
}

static void
tu_emit_rb_done_ts(struct tu_cs *cs, uint32_t onchip_addr, uint32_t value)
{
   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
   tu_cs_emit(cs, CP_EVENT_WRITE7_0(
      .event = RB_DONE_TS,
      .write_src = EV_WRITE_USER_32B,
      .write_dst = EV_DST_ONCHIP,
      .write_enabled = true).value);
   tu_cs_emit_qw(cs, onchip_addr);
   tu_cs_emit(cs, value);
}

static void
tu_wait_for_rb_done(struct tu_cs *cs, uint32_t onchip_addr, uint32_t seqno, bool clear)
{
   tu_emit_rb_done_ts(cs, onchip_addr, seqno);

   tu_cs_emit_pkt7(cs, CP_WAIT_REG_MEM, 6);
   tu_cs_emit(cs, CP_WAIT_REG_MEM_0_FUNCTION(WRITE_EQ) | CP_WAIT_REG_MEM_0_POLL(POLL_ON_CHIP));
   tu_cs_emit_qw(cs, onchip_addr);
   tu_cs_emit(cs, CP_WAIT_REG_MEM_3_REF(seqno));
   tu_cs_emit(cs, CP_WAIT_REG_MEM_4_MASK(~0u));
   tu_cs_emit(cs, CP_WAIT_REG_MEM_5_DELAY_LOOP_CYCLES(2));

   if (clear)
      tu_emit_rb_done_ts(cs, onchip_addr, 0);
}

/* Wait until the writes of all previously issued events that write through
 * RB_DONE_TS (e.g. RB_DONE_TS writes or ZPASS_DONE accumulation) have landed.
 * The only way to wait for them is to wait on a value they wrote, however we
 * don't know the value nor can rely on the previous value being zero. So we
 * have to issue our own RB_DONE_TS with a known value and wait for it.
 */
void
tu7_wait_for_rb_done(struct tu_cs *cs, enum cp_thread threads, bool clear)
{
   static uint32_t seqno = 0;
   uint32_t value = p_atomic_add_return(&seqno, 1);
   /* 0 is the cleared value. */
   if (value == 0)
      value = p_atomic_add_return(&seqno, 1);

   if (threads & CP_SET_THREAD_BR) {
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) | CP_COND_REG_EXEC_0_BR);
      tu_wait_for_rb_done(cs, TU_ONCHIP_BR_RB_DONE_BARRIER, value, clear);
      tu_cond_exec_end(cs);
   }

   if (threads & CP_SET_THREAD_BV) {
      /* BV can race BR so we cannot wait on the same addr in both since it can be overwritten. */
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) | CP_COND_REG_EXEC_0_BV);
      tu_wait_for_rb_done(cs, TU_ONCHIP_BV_RB_DONE_BARRIER, value, clear);
      tu_cond_exec_end(cs);
   }
}

template <chip CHIP>
static void
tu_clone_trace_range(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                     struct u_trace *dst,
                     struct u_trace_iterator begin, struct u_trace_iterator end)
{
   if (u_trace_iterator_equal(begin, end))
      return;

   /* TODO: Maybe we can do this only when we copy from memory written by RB_DONE_TS? */
   if constexpr (CHIP >= A7XX)
      tu7_wait_for_rb_done(cs, CP_SET_THREAD_BOTH, false);

   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   u_trace_clone_append(begin, end, dst, cs, tu_copy_buffer);
}

template <chip CHIP>
static void
tu_clone_trace(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
               struct u_trace *dst, struct u_trace *src)
{
   tu_clone_trace_range<CHIP>(cmd, cs, dst, u_trace_begin_iterator(src), u_trace_end_iterator(src));
}

template <chip CHIP>
void
tu_emit_raw_event_write(struct tu_cmd_buffer *cmd,
                        struct tu_cs *cs,
                        enum vgt_event_type event,
                        bool needs_seqno)
{
   if (CHIP == A6XX) {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, needs_seqno ? 4 : 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(event));
   } else {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, needs_seqno ? 4 : 1);
      tu_cs_emit(cs,
         CP_EVENT_WRITE7_0(.event = event,
                           .write_src = EV_WRITE_USER_32B,
                           .write_dst = EV_DST_RAM,
                           .write_enabled = needs_seqno).value);
   }

   if (needs_seqno) {
      tu_cs_emit_qw(cs, global_iova(cmd, seqno_dummy));
      tu_cs_emit(cs, 0);
   }
}
TU_GENX(tu_emit_raw_event_write);

template <chip CHIP>
void
tu_emit_event_write(struct tu_cmd_buffer *cmd,
                    struct tu_cs *cs,
                    enum fd_gpu_event event)
{
   struct fd_gpu_event_info event_info = fd_gpu_events<CHIP>[event];
   assert(event_info.raw_event);
   tu_emit_raw_event_write<CHIP>(cmd, cs, event_info.raw_event,
                                 event_info.needs_seqno);
}
TU_GENX(tu_emit_event_write);

/* Emits the tessfactor address to the top-level CS if it may be invalid.
 * On A6XX updating PC_TESS_BASE requires a WFI if outstanding drawing is
 * using it, but tu6_init_hardware() will have WFIed before we started and
 * no other draws could be using PC_TESS_BASE with different address.
 */
template <chip CHIP>
static void
tu6_lazy_emit_tessfactor_addr(struct tu_cmd_buffer *cmd)
{
   if (cmd->state.tessfactor_addr_set)
      return;
   cmd->state.tessfactor_addr_set = true;

   tu_cs_emit_regs(&cmd->cs, PC_TESS_BASE(CHIP, .qword = cmd->device->tess_bo->iova));
   /* Updating PC_TESS_BASE could race with the next draw which uses it. */
   if (CHIP == A6XX)
      cmd->state.cache.flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
}

static void
tu6_lazy_init_vsc(struct tu_cmd_buffer *cmd)
{
   struct tu_device *dev = cmd->device;
   uint32_t num_vsc_pipes = dev->physical_device->info->num_vsc_pipes;

   /* VSC buffers:
    * use vsc pitches from the largest values used so far with this device
    * if there hasn't been overflow, there will already be a scratch bo
    * allocated for these sizes
    *
    * if overflow is detected, the stream size is increased by 2x
    */
   mtx_lock(&dev->mutex);

   struct tu6_global *global = dev->global_bo_map;

   uint32_t vsc_draw_overflow = global->vsc_draw_overflow;
   uint32_t vsc_prim_overflow = global->vsc_prim_overflow;

   if (vsc_draw_overflow >= dev->vsc_draw_strm_pitch) {
      dev->vsc_draw_strm_pitch = (dev->vsc_draw_strm_pitch - VSC_PAD) * 2 + VSC_PAD;
      perf_debug(cmd->device, "VSC draw stream overflow, increasing pitch to %u", dev->vsc_draw_strm_pitch);
   }

   if (vsc_prim_overflow >= dev->vsc_prim_strm_pitch) {
      dev->vsc_prim_strm_pitch = (dev->vsc_prim_strm_pitch - VSC_PAD) * 2 + VSC_PAD;
      perf_debug(cmd->device, "VSC prim stream overflow, increasing pitch to %u", dev->vsc_prim_strm_pitch);
   }

   cmd->vsc_prim_strm_pitch = dev->vsc_prim_strm_pitch;
   cmd->vsc_draw_strm_pitch = dev->vsc_draw_strm_pitch;

   mtx_unlock(&dev->mutex);

   uint32_t prim_strm_size = cmd->vsc_prim_strm_pitch * num_vsc_pipes;
   uint32_t draw_strm_size = cmd->vsc_draw_strm_pitch * num_vsc_pipes;
   uint32_t draw_strm_size_size = 4 * num_vsc_pipes;
   uint32_t state_size = 4 * num_vsc_pipes;

   cmd->vsc_size =
      prim_strm_size + draw_strm_size + draw_strm_size_size + state_size;

   cmd->vsc_prim_strm_offset = 0;
   cmd->vsc_draw_strm_offset = prim_strm_size;
   cmd->vsc_draw_strm_size_offset = cmd->vsc_draw_strm_offset + draw_strm_size;
   cmd->vsc_state_offset = cmd->vsc_draw_strm_size_offset + draw_strm_size_size;
   cmd->vsc_initialized = true;
}

static void
tu_emit_vis_stream_patchpoint(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                              uint32_t offset)
{
   struct tu_vis_stream_patchpoint patchpoint = {
      .render_pass_idx = cmd->state.tile_render_pass_count,
      .data = cs->cur,
      .iova = tu_cs_get_cur_iova(cs),
      .offset = offset,
   };

   util_dynarray_append(&cmd->vis_stream_patchpoints, patchpoint);
   tu_cs_emit_qw(cs, offset);
}

/* A simultaneous-use command buffer's vis stream patchpoints are written on
 * the GPU right before it runs, which the CP misses if it has already
 * prefetched the IB1 holding them. So emit the patched packets into an IB2,
 * which is only fetched once it's called. A secondary's are also written on
 * the GPU when a simultaneous-use primary executes it, which it can't know.
 */
static struct tu_cs *
tu_vis_stream_patch_begin(struct tu_cmd_buffer *cmd, struct tu_cs *cs, struct tu_cs *patch_cs, uint32_t size)
{
   if (!(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) &&
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY)
      return cs;

   tu_cs_set_writeable(&cmd->sub_cs, true);
   tu_cs_begin_sub_stream(&cmd->sub_cs, size, patch_cs);
   return patch_cs;
}

static void
tu_vis_stream_patch_end(struct tu_cmd_buffer *cmd, struct tu_cs *cs, struct tu_cs *patch_cs)
{
   if (patch_cs == cs)
      return;

   struct tu_cs_entry entry = tu_cs_end_sub_stream(&cmd->sub_cs, patch_cs);
   tu_cs_set_writeable(&cmd->sub_cs, false);
   if (entry.size)
      tu_cs_emit_ib(cs, &entry);
}

template <chip CHIP>
static uint32_t
tu_vsc_size()
{
   return CHIP == A6XX ? 9 : 10;
}

template <chip CHIP>
static void
tu_emit_vsc(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   if (CHIP == A6XX) {
      tu_cs_emit_pkt4(cs, REG_A6XX_VSC_SIZE_BASE, 2);
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_draw_strm_size_offset);
      tu_cs_emit_pkt4(cs, REG_A6XX_VSC_PIPE_DATA_PRIM_BASE, 2);
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_prim_strm_offset);
      tu_cs_emit_pkt4(cs, REG_A6XX_VSC_PIPE_DATA_DRAW_BASE, 2);
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_draw_strm_offset);
   } else {
      tu_cs_emit_pkt7(cs, CP_SET_PSEUDO_REG, 3 * 3);
      tu_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_DRAW_BASE));
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_draw_strm_offset);
      tu_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_SIZE_BASE));
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_draw_strm_size_offset);
      tu_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_PRIM_BASE));
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_prim_strm_offset);
   }
}

struct tu_set_render_mode {
   enum a6xx_marker mode;
   bool uses_gmem;
   bool shader_uses_rt;
};

template <chip CHIP>
static void
tu_set_render_mode(struct tu_cs *cs, tu_set_render_mode args)
{
   tu_cs_emit_pkt7(cs, CP_SET_MARKER, 1);
   if (CHIP >= A8XX) {
      tu_cs_emit(cs, A8XX_CP_SET_MARKER_0_MODE(args.mode) |
                     COND(args.uses_gmem, A8XX_CP_SET_MARKER_0_USES_GMEM));
   } else {
      tu_cs_emit(cs, A6XX_CP_SET_MARKER_0_MODE(args.mode) |
                     COND(args.uses_gmem, A6XX_CP_SET_MARKER_0_USES_GMEM) |
                     COND(args.shader_uses_rt, A6XX_CP_SET_MARKER_0_SHADER_USES_RT));
   }
}

/* This workaround, copied from the blob, seems to ensure that the BVH node
 * cache is invalidated so that we don't read stale values when multiple BVHs
 * share the same address.
 */
template <chip CHIP>
static void
tu_emit_rt_workaround(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   tu_cs_emit_pkt7(cs, CP_SET_MARKER, 1);
   tu_cs_emit(cs, A6XX_CP_SET_MARKER_0_RT_WA_START);

   tu_cs_emit_regs(cs, SP_CS_HYSTERESIS(CHIP, .dword = 0x10000));
   tu_cs_emit_regs(cs, SP_PS_HYSTERESIS(CHIP, .dword = 0x10000));
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);
   tu_cs_emit_regs(cs, SP_CS_HYSTERESIS(CHIP, .dword = 0));
   tu_cs_emit_regs(cs, SP_PS_HYSTERESIS(CHIP, .dword = 0));
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);

   tu_cs_emit_pkt7(cs, CP_SET_MARKER, 1);
   tu_cs_emit(cs, A6XX_CP_SET_MARKER_0_RT_WA_END);
}

template <chip CHIP>
static void
tu6_emit_flushes(struct tu_cmd_buffer *cmd_buffer,
                 struct tu_cs *cs,
                 struct tu_cache_state *cache)
{
   BITMASK_ENUM(tu_cmd_flush_bits) flushes = cache->flush_bits;
   cache->flush_bits = 0;

   if (TU_DEBUG(FLUSHALL))
      flushes |= TU_CMD_FLAG_ALL_CLEAN | TU_CMD_FLAG_ALL_INVALIDATE;

   if (TU_DEBUG(SYNCDRAW))
      flushes |= TU_CMD_FLAG_WAIT_MEM_WRITES |
                 TU_CMD_FLAG_WAIT_FOR_IDLE |
                 TU_CMD_FLAG_WAIT_FOR_ME;

   /* Experiments show that invalidating CCU while it still has data in it
    * doesn't work, so make sure to always flush before invalidating in case
    * any data remains that hasn't yet been made available through a barrier.
    * However it does seem to work for UCHE.
    */
   if (flushes & (TU_CMD_FLAG_CCU_CLEAN_COLOR |
                  TU_CMD_FLAG_CCU_INVALIDATE_COLOR))
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_CLEAN_COLOR);
   if (flushes & (TU_CMD_FLAG_CCU_CLEAN_DEPTH |
                  TU_CMD_FLAG_CCU_INVALIDATE_DEPTH))
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_CLEAN_DEPTH);
   if (flushes & TU_CMD_FLAG_CCU_INVALIDATE_COLOR)
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_INVALIDATE_COLOR);
   if (flushes & TU_CMD_FLAG_CCU_INVALIDATE_DEPTH)
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_INVALIDATE_DEPTH);
   if (flushes & TU_CMD_FLAG_CACHE_CLEAN)
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CACHE_CLEAN);
   if (flushes & TU_CMD_FLAG_CACHE_INVALIDATE)
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CACHE_INVALIDATE);
   if (flushes & TU_CMD_FLAG_BINDLESS_DESCRIPTOR_INVALIDATE) {
      if (CHIP < A8XX) {
         tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
               .cs_bindless = CHIP == A6XX ? 0x1f : 0xff,
               .gfx_bindless = CHIP == A6XX ? 0x1f : 0xff,
         ));
      }
      tu_cs_emit_regs(cs, A6XX_SP_CS_BINDLESS_INVALIDATE(1));
      tu_cs_emit_regs(cs, A6XX_SP_GFX_BINDLESS_INVALIDATE(1));
   }

   /* SUBPASS_SLICE_FENCE is a weaker version of:
    * - CACHE_INVALIDATE (only invalidate UCHE GMEM aperture)
    * - WAIT_FOR_IDLE (only make FS executions within a slice wait for RB done)
    * We split the functionality in two flags. For each flag, if we already
    * needed the stronger flush/wait, we can ignore it.
    */
   bool emit_cache_invalidate_gmem =
      (flushes & TU_CMD_FLAG_CACHE_INVALIDATE_GMEM) &&
      !(flushes & TU_CMD_FLAG_CACHE_INVALIDATE);
   bool emit_subpass_slice_wait =
       (flushes & TU_CMD_FLAG_SUBPASS_SLICE_FENCE) &&
        !(flushes & TU_CMD_FLAG_WAIT_FOR_IDLE);
   bool emit_subpass_slice_fence =
      emit_cache_invalidate_gmem || emit_subpass_slice_wait;

   if (CHIP >= A7XX && (flushes & TU_CMD_FLAG_BLIT_CACHE_CLEAN) &&
       /* On newer HW SUBPASS_FENCE implicitly waits for resolve events to
        * finish, so we don't need this if we're emitting it.
        */
       (!emit_subpass_slice_fence ||
         !cmd_buffer->device->physical_device->info->props.subpass_fence_cleans_resolve))
      /* On A7XX, blit cache flushes are required to ensure blit writes are visible
       * via UCHE. This isn't necessary on A6XX, all writes should be visible implictly.
       */
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_CLEAN_BLIT_CACHE);
   if (CHIP >= A7XX && (flushes & TU_CMD_FLAG_CCHE_INVALIDATE) &&
       /* Invalidating UCHE seems to also invalidate CCHE */
       !(flushes & TU_CMD_FLAG_CACHE_INVALIDATE)) {
      /* CP_CCHE_INVALIDATE is just a plain register write underneath, so
       * it needs WFI before it, in order to invalidate at the right point.
       */
      tu_cs_emit_wfi(cs);
      tu_cs_emit_pkt7(cs, CP_CCHE_INVALIDATE, 0);
   }
   if (CHIP == A7XX && (flushes & TU_CMD_FLAG_RTU_INVALIDATE) &&
       FD_QUIRK(cmd_buffer->device->physical_device->info, QCTDD10497382_rt_workaround))
      tu_emit_rt_workaround<CHIP>(cmd_buffer, cs);
   if (flushes & TU_CMD_FLAG_WAIT_MEM_WRITES)
      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   if (emit_subpass_slice_fence) {
      /* Emit the stronger flushes in sysmem mode. We need this from
       * experimentation.
       */
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                             CP_COND_REG_EXEC_0_SYSMEM);
      if (emit_cache_invalidate_gmem)
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CACHE_INVALIDATE);
      if (emit_subpass_slice_wait)
         tu_cs_emit_wfi(cs);
      tu_cond_exec_end(cs);

      if (CHIP >= A8XX) {
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_LABEL);
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_SUBPASS_SLICE_FENCE);
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_LABEL);
      } else {
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_SUBPASS_FENCE);
      }
   }
   if (flushes & TU_CMD_FLAG_WAIT_FOR_IDLE)
      tu_cs_emit_wfi(cs);
   if (flushes & TU_CMD_FLAG_WAIT_FOR_ME)
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
}

static void
tu7_write_onchip_val(struct tu_cs *cs, enum tu_onchip_addr addr,
                     uint32_t val)
{
   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
   tu_cs_emit(cs, CP_EVENT_WRITE7_0_WRITE_DST(EV_DST_ONCHIP) |
                  CP_EVENT_WRITE7_0_WRITE_SRC(EV_WRITE_USER_32B) |
                  CP_EVENT_WRITE7_0_EVENT(DUMMY_EVENT) |
                  CP_EVENT_WRITE7_0_WRITE_ENABLED);
   tu_cs_emit_qw(cs, addr);
   tu_cs_emit(cs, val);
}

static void
tu_add_cb_barrier_info(struct tu_cmd_buffer *cmd_buffer)
{
   /* Future concurrent binning cannot happen earlier than the barrier,
    * so we won't need to patch previous patchpoints. Pop them now.
    */
   uint32_t size = util_dynarray_num_elements(&cmd_buffer->cb_control_points,
                                              struct tu_cb_control_point);
   for (int32_t idx = size - 1; idx >= 0; idx--) {
      struct tu_cb_control_point *info = util_dynarray_element(
         &cmd_buffer->cb_control_points, struct tu_cb_control_point, idx);
      if (info->type == TU_CB_CONTROL_TYPE_CB_ENABLED) {
         break;
      }
      static_cast<void>(util_dynarray_pop(&cmd_buffer->cb_control_points,
                               struct tu_cb_control_point));
   }

   struct tu_cb_control_point barrier_info = {
      .type = TU_CB_CONTROL_TYPE_BARRIER,
   };
   util_dynarray_append(&cmd_buffer->cb_control_points, barrier_info);
}

void
tu7_set_thread_br_patchpoint(struct tu_cmd_buffer *cmd,
                             struct tu_cs *cs,
                             bool force_disable_cb)
{
   tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);

   if (!force_disable_cb) {
      struct tu_cb_control_point info = {
         .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
         .patchpoint = cs->cur,
         .patch_value = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR),
         .original_value = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                           CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE,
      };
      util_dynarray_append(&cmd->cb_control_points, info);
   }

   tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                     CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
}

void
tu7_set_thread_both_patchpoint(struct tu_cmd_buffer *cmd,
                               struct tu_cs *cs)
{
   tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);

   struct tu_cb_control_point info = {
      .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
      .patchpoint = cs->cur,
      .patch_value = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH),
      .original_value = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                        CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE,
   };
   util_dynarray_append(&cmd->cb_control_points, info);

   tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                     CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
}

/* "Normal" cache flushes outside the renderpass, that don't require any special handling */
template <chip CHIP>
void
tu_emit_cache_flush(struct tu_cmd_buffer *cmd_buffer)
{
   struct tu_cs *cs = &cmd_buffer->cs;
   struct tu_cache_state *cache = &cmd_buffer->state.cache;
   BITMASK_ENUM(tu_cmd_flush_bits) flushes = cache->flush_bits;

   tu6_emit_flushes<CHIP>(cmd_buffer, cs, cache);

   if ((flushes & TU_CMD_FLAG_WAIT_FOR_BR) && CHIP >= A7XX &&
       !(cmd_buffer->state.pass && cmd_buffer->state.renderpass_cb_disabled) &&
       cmd_buffer->device->instance->drirc.perf.allow_concurrent_binning) {
      trace_start_concurrent_binning_barrier(&cmd_buffer->trace, cs, cmd_buffer);

      /* Wait-for-BR when repeated a lot of times per frame can add up
       * and tank performance.
       */
      struct tu_cs_patchable_state cb_state = tu_cs_patchable_start(cs, 64);

      tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
      tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH));

      tu_cs_emit_pkt7(cs, CP_MODIFY_TIMESTAMP, 1);
      tu_cs_emit(cs, CP_MODIFY_TIMESTAMP_0_ADD(1) |
                     CP_MODIFY_TIMESTAMP_0_OP(MODIFY_TIMESTAMP_ADD_LOCAL));

      tu7_thread_control(cs, CP_SET_THREAD_BV);

      tu7_write_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      tu7_thread_control(cs, CP_SET_THREAD_BR);

      /* Wait for the previous WAIT_FOR_BR to execute on BV and reset the wait
       * value.
       */
      tu7_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      /* Signal the wait value. */
      tu7_write_onchip_val(cs, TU_ONCHIP_BARRIER, 1);

      tu7_thread_control(cs, CP_SET_THREAD_BV);

      /* Wait for the value. Note that we must use CP_WAIT_REG_MEM due to a
       * firmware bug which makes CP_WAIT_TIMESTAMP on BV deadlock with
       * preemption when BV waits for BR. Without this bug the whole thing
       * would be much, much simpler.
       */
      tu7_wait_onchip_val(cs, TU_ONCHIP_BARRIER, 1);

      /* Reset the wait value. */
      tu7_write_onchip_val(cs, TU_ONCHIP_BARRIER, 0);

      /* Resetting the wait value happens asynchronously (since it's an
       * EVENT_WRITE), but waiting for it happens synchronously. We need to
       * prevent BV from racing ahead to the next wait before it's reset.
       */
      tu7_wait_onchip_val(cs, TU_ONCHIP_BARRIER, 0);

      tu7_thread_control(cs, CP_SET_THREAD_BR);

      tu_cs_patchable_end(cs, false, &cb_state);

      tu_add_cb_barrier_info(cmd_buffer);

      struct tu_cb_control_point cb_patch = {
         .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
         .patchpoint = cb_state.nop_header,
         .patch_value = cb_state.enable_patch,
         .original_value = cb_state.disable_patch,
      };
      util_dynarray_append(&cmd_buffer->cb_control_points, cb_patch);

      trace_end_concurrent_binning_barrier(&cmd_buffer->trace, cs);
   }
}
TU_GENX(tu_emit_cache_flush);

/* Renderpass cache flushes inside the draw_cs */
template <chip CHIP>
void
tu_emit_cache_flush_renderpass(struct tu_cmd_buffer *cmd_buffer)
{
   if (!cmd_buffer->state.renderpass_cache.flush_bits &&
       likely(!tu_env.debug))
      return;

   struct tu_cs *cs = &cmd_buffer->draw_cs;
   struct tu_cache_state *cache = &cmd_buffer->state.renderpass_cache;

   if (cache->flush_bits & TU_CMD_FLAG_BLIT_CACHE_CLEAN) {
      cmd_buffer->state.blit_cache_cleaned = true;
   }
   tu6_emit_flushes<CHIP>(cmd_buffer, cs, cache);
}
TU_GENX(tu_emit_cache_flush_renderpass);

static const struct fd6_gmem_config *
tu_get_gmem_config(const struct tu_device *dev, enum tu_cmd_ccu_state ccu_state)
{
   if (ccu_state == TU_CMD_CCU_HYBRID_Z)
      return &dev->physical_device->config_hybrid_z;
   return (ccu_state == TU_CMD_CCU_GMEM) ?
      &dev->physical_device->config_gmem :
      &dev->physical_device->config_sysmem;
}

template <chip CHIP>
static void
emit_vpc_attr_buf(struct tu_cs *cs, struct tu_device *dev,
                  enum tu_cmd_ccu_state ccu_state)
{
   if (!dev->physical_device->info->props.has_gmem_vpc_attr_buf)
      return;

   tu_crb crb(cs, 9);

   const struct fd6_gmem_config *cfg = tu_get_gmem_config(dev, ccu_state);

   crb.add(VPC_ATTR_BUF_GMEM_SIZE(CHIP, cfg->vpc_attr_buf_size));
   crb.add(VPC_ATTR_BUF_GMEM_BASE(CHIP, cfg->vpc_attr_buf_offset));
   crb.add(PC_ATTR_BUF_GMEM_SIZE(CHIP, cfg->vpc_attr_buf_size));

   if (CHIP >= A8XX) {
      crb.add(VPC_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_pos_buf_size));
      crb.add(VPC_POS_BUF_GMEM_BASE(CHIP, cfg->vpc_pos_buf_offset));
      crb.add(PC_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_pos_buf_size));
      crb.add(VPC_BV_POS_BUF_GMEM_BASE(CHIP, cfg->vpc_bv_pos_buf_offset));
      crb.add(VPC_BV_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_bv_pos_buf_size));
      crb.add(PC_BV_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_bv_pos_buf_size));
   }
}

template <chip CHIP>
static void
emit_rb_ccu_cntl(struct tu_cs *cs, struct tu_device *dev,
                 enum tu_cmd_ccu_state ccu_state)
{
   /* The CCUs are a cache that allocates memory from GMEM while facilitating
    * framebuffer caching for sysmem rendering. The CCU is split into two parts,
    * one for color and one for depth. The size and offset of these in GMEM can
    * be configured separately.
    *
    * The most common configuration for the CCU is to occupy as much as possible
    * of GMEM (CACHE_SIZE_FULL) during sysmem rendering as GMEM is unused. On
    * the other hand, when rendering to GMEM, the CCUs can be left enabled at
    * any configuration as they don't interfere with GMEM rendering and only
    * overwrite GMEM when sysmem operations are performed.
    *
    * The vast majority of GMEM rendering doesn't need any sysmem operations
    * but there are some cases where it is required. For example:
    * - Framebuffer isn't aligned to the tile size;
    * - Certain MSAA resolves;
    * - Custom shader resolves with color/depth outputs.
    *
    * To correctly handle these cases, we need to be able to switch between
    * sysmem and GMEM rendering. We do this by allocating a carveout at the
    * end of GMEM for the color CCU or color + depth CCU. The GMEM size
    * available to the GMEM layout calculations is adjusted accordingly.
    */
   const bool gmem = ccu_state == TU_CMD_CCU_GMEM;
   const struct fd6_gmem_config *cfg = tu_get_gmem_config(dev, ccu_state);

   uint32_t color_offset = cfg->color_ccu_offset;
   uint32_t color_offset_hi = color_offset >> 21;
   color_offset &= 0x1fffff;

   uint32_t depth_offset = cfg->depth_ccu_offset;
   uint32_t depth_offset_hi = depth_offset >> 21;
   depth_offset &= 0x1fffff;

   enum a6xx_ccu_cache_size color_cache_size = !gmem ? CCU_CACHE_SIZE_FULL : !gmem ? CCU_CACHE_SIZE_FULL :
      static_cast<a6xx_ccu_cache_size>(dev->physical_device->info->props.gmem_ccu_color_cache_fraction);

   if (CHIP == A8XX) {
      tu_cs_emit_regs(cs, RB_CCU_CACHE_CNTL(CHIP,
         .depth_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->depth_cache_fraction),
         .depth_offset = cfg->depth_ccu_offset,
         .color_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->color_cache_fraction),
         .color_offset = cfg->color_ccu_offset,
      ));
   } else if (CHIP == A7XX) {
      tu_cs_emit_regs(cs, RB_CCU_CACHE_CNTL(CHIP,
         .depth_offset_hi = depth_offset_hi,
         .color_offset_hi = color_offset_hi,
         .depth_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->depth_cache_fraction),
         .depth_offset = depth_offset,
         .color_cache_size = color_cache_size,
         .color_offset = color_offset
      ));
   } else if (CHIP == A6XX) {
      tu_cs_emit_regs(cs, RB_CCU_CNTL(CHIP,
         .gmem_fast_clear_disable =
            !dev->physical_device->info->props.has_gmem_fast_clear,
         .concurrent_resolve =
            dev->physical_device->info->props.concurrent_resolve,
         .depth_offset_hi = depth_offset_hi,
         .color_offset_hi = color_offset_hi,
         .depth_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->depth_cache_fraction),
         .depth_offset = depth_offset,
         .color_cache_size = color_cache_size,
         .color_offset = color_offset
      ));
   }
}

/* Cache flushes for things that use the color/depth read/write path (i.e.
 * blits and draws). This deals with changing CCU state as well as the usual
 * cache flushing.
 */
template <chip CHIP>
void
tu_emit_cache_flush_ccu(struct tu_cmd_buffer *cmd_buffer,
                        struct tu_cs *cs,
                        enum tu_cmd_ccu_state ccu_state)
{
   assert(ccu_state != TU_CMD_CCU_UNKNOWN);
   /* It's unsafe to flush inside condition because we clear flush_bits */
   assert(!cs->cond_stack_depth);

   /* Changing CCU state must involve invalidating the CCU. In sysmem mode,
    * the CCU may also contain data that we haven't flushed out yet, so we
    * also need to flush. Also, in order to program RB_CCU_CNTL, we need to
    * emit a WFI as it isn't pipelined.
    *
    * Note: On A7XX, with the introduction of RB_CCU_CACHE_CNTL, we no longer need
    * to emit a WFI when changing a subset of CCU state.
    */
   if (ccu_state != cmd_buffer->state.ccu_state) {
      if (cmd_buffer->state.ccu_state != TU_CMD_CCU_GMEM) {
         cmd_buffer->state.cache.flush_bits |=
            TU_CMD_FLAG_CCU_CLEAN_COLOR |
            TU_CMD_FLAG_CCU_CLEAN_DEPTH;
         cmd_buffer->state.cache.pending_flush_bits &= ~(
            TU_CMD_FLAG_CCU_CLEAN_COLOR |
            TU_CMD_FLAG_CCU_CLEAN_DEPTH);
      }
      cmd_buffer->state.cache.flush_bits |=
         TU_CMD_FLAG_CCU_INVALIDATE_COLOR |
         TU_CMD_FLAG_CCU_INVALIDATE_DEPTH |
         (CHIP == A6XX ? TU_CMD_FLAG_WAIT_FOR_IDLE : 0);
      cmd_buffer->state.cache.pending_flush_bits &= ~(
         TU_CMD_FLAG_CCU_INVALIDATE_COLOR |
         TU_CMD_FLAG_CCU_INVALIDATE_DEPTH |
         (CHIP == A6XX ? TU_CMD_FLAG_WAIT_FOR_IDLE : 0));
   }

   tu_emit_cache_flush<CHIP>(cmd_buffer);

   if (ccu_state != cmd_buffer->state.ccu_state) {
      emit_rb_ccu_cntl<CHIP>(cs, cmd_buffer->device, ccu_state);
      if (cmd_buffer->device->physical_device->info->props.has_gmem_vpc_attr_buf) {
         tu7_thread_control(cs, CP_SET_THREAD_BOTH);

         emit_vpc_attr_buf<CHIP>(cs, cmd_buffer->device, ccu_state);

         tu7_set_thread_br_patchpoint(cmd_buffer, cs, false);
      }
      cmd_buffer->state.ccu_state = ccu_state;
   }
}
TU_GENX(tu_emit_cache_flush_ccu);

template <chip CHIP>
static void
tu6_emit_zs(struct tu_cmd_buffer *cmd,
            const struct tu_subpass *subpass,
            struct tu_cs *cs)
{
   const uint32_t a = subpass->depth_stencil_attachment.attachment;
   if (a == VK_ATTACHMENT_UNUSED) {
      tu_cs_emit_regs(cs,
                      RB_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE),
                      A6XX_RB_DEPTH_BUFFER_PITCH(0),
                      A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(0),
                      A6XX_RB_DEPTH_BUFFER_BASE(0),
                      A6XX_RB_DEPTH_GMEM_BASE(0));

      tu_cs_emit_regs(cs,
                      GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE));

      tu_cs_emit_regs(cs, RB_STENCIL_BUFFER_INFO(CHIP, 0));

      return;
   }

   const struct tu_image_view *iview = cmd->state.attachments[a];
   const struct tu_render_pass_attachment *attachment =
      &cmd->state.pass->attachments[a];
   enum a6xx_depth_format fmt = tu6_pipe2depth(attachment->format);
   const struct fdl6_view *depth_fdl_view = tu_image_view_fdl_view(iview, false);
   const struct fdl6_view *stencil_fdl_view = tu_image_view_fdl_view(iview, true);

   tu_cs_emit_regs(cs,
      RB_DEPTH_BUFFER_INFO(CHIP,
         .depth_format = fmt,
         .tilemode = TILE6_3,
         .losslesscompen = depth_fdl_view->ubwc_enabled,
      ),
      A6XX_RB_DEPTH_BUFFER_PITCH(depth_fdl_view->pitch),
      A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(depth_fdl_view->layer_size),
      A6XX_RB_DEPTH_BUFFER_BASE(tu_layer_address(depth_fdl_view, 0)),
      A6XX_RB_DEPTH_GMEM_BASE(
         tu_attachment_gmem_offset(cmd, attachment, 0)
      ),
   );

   tu_cs_emit_regs(cs, GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = fmt));

   tu_cs_emit_pkt4(cs, REG_A6XX_RB_DEPTH_FLAG_BUFFER_BASE, 3);
   tu_cs_image_flag_ref(cs, depth_fdl_view, 0);

   if (attachment->format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
       attachment->format == VK_FORMAT_S8_UINT) {
      unsigned stencil_gmem_offset;
      if (attachment->format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         stencil_gmem_offset = tu_attachment_gmem_offset_stencil(cmd, attachment, 0);
      } else {
         stencil_gmem_offset = tu_attachment_gmem_offset(cmd, attachment, 0);
      }

      tu_cs_emit_regs(cs,
         RB_STENCIL_BUFFER_INFO(CHIP,
            .separate_stencil = true,
            .tilemode = TILE6_3,
         ),
         A6XX_RB_STENCIL_BUFFER_PITCH(stencil_fdl_view->pitch),
         A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(stencil_fdl_view->layer_size),
         A6XX_RB_STENCIL_BUFFER_BASE(tu_layer_address(stencil_fdl_view, 0)),
         A6XX_RB_STENCIL_GMEM_BASE(stencil_gmem_offset),
      );
   } else {
      tu_cs_emit_regs(cs,
                     RB_STENCIL_BUFFER_INFO(CHIP, 0));
   }
}

template <chip CHIP>
static void
tu6_emit_mrt(struct tu_cmd_buffer *cmd,
             const struct tu_subpass *subpass,
             struct tu_cs *cs)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;

   enum a6xx_format mrt0_format = FMT6_NONE;

   tu_crb crb = cs->crb(10 * MAX_RTS + 6);

   uint32_t written = 0;
   for (uint32_t i = 0; i < subpass->color_count; ++i) {
      uint32_t a = subpass->color_attachments[i].attachment;
      unsigned remapped = cmd->vk.dynamic_graphics_state.cal.color_map[i];
      if (a == VK_ATTACHMENT_UNUSED ||
          remapped == MESA_VK_ATTACHMENT_UNUSED)
         continue;

      const struct tu_image_view *iview = cmd->state.attachments[a];

      crb.add(RB_MRT_BUF_INFO(CHIP, remapped,
                              .dword = iview->view.RB_MRT_BUF_INFO));
      crb.add(A6XX_RB_MRT_PITCH(remapped, iview->view.pitch));
      crb.add(A6XX_RB_MRT_ARRAY_PITCH(remapped, iview->view.layer_size));
      crb.add(A6XX_RB_MRT_BASE(remapped,
                               .qword = tu_layer_address(&iview->view, 0)));
      crb.add(A6XX_RB_MRT_BASE_GMEM(
         remapped, tu_attachment_gmem_offset(
                      cmd, &cmd->state.pass->attachments[a], 0)));
      crb.add(
         A6XX_SP_PS_MRT_REG(remapped, .dword = iview->view.SP_PS_MRT_REG));
      crb.add(A6XX_RB_COLOR_FLAG_BUFFER_ADDR(
         remapped, .qword = tu_layer_flag_address(&iview->view, 0)));
      crb.add(A6XX_RB_COLOR_FLAG_BUFFER_PITCH(
         remapped, .dword = iview->view.FLAG_BUFFER_PITCH));

      if (remapped == 0)
         mrt0_format = static_cast<enum a6xx_format>(iview->view.SP_PS_MRT_REG & 0xff);

      written |= 1u << remapped;
   }

   u_foreach_bit (i, ~written) {
      if (i >= MAX_RTS)
         break;

      /* From the VkPipelineRenderingCreateInfo definition:
       *
       *    Valid formats indicate that an attachment can be used - but it
       *    is still valid to set the attachment to NULL when beginning
       *    rendering.
       *
       * This means that with dynamic rendering, pipelines may write to
       * some attachments that are UNUSED here. Setting the format to 0
       * here should prevent them from writing to anything. This also seems
       * to also be required for alpha-to-coverage which can use the alpha
       * value for an otherwise-unused attachment.
       *
       * With VK_EXT_dynamic_rendering_unused_attachments, pipelines may also
       * write to attachments beyond those that exist in the render pass, so
       * we have all attachments not written up to MAX_RTS.
       */
      crb.add(RB_MRT_BUF_INFO(CHIP, i));
      crb.add(A6XX_RB_MRT_PITCH(i));
      crb.add(A6XX_RB_MRT_ARRAY_PITCH(i));
      crb.add(A6XX_RB_MRT_BASE(i));
      crb.add(A6XX_RB_MRT_BASE_GMEM(i));
      crb.add(A6XX_SP_PS_MRT_REG(i, .dword = 0));
   }

   crb.add(GRAS_LRZ_MRT_BUFFER_INFO_0(CHIP, .color_format = mrt0_format));

   const bool dither = subpass->legacy_dithering_enabled;
   const uint32_t dither_cntl =
      A6XX_RB_DITHER_CNTL(
            .dither_mode_mrt0 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt1 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt2 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt3 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt4 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt5 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt6 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt7 = dither ? DITHER_ALWAYS : DITHER_DISABLE, )
         .value;
   crb.add(A6XX_RB_DITHER_CNTL(.dword = dither_cntl));
   if (CHIP >= A7XX) {
      crb.add(SP_DITHER_CNTL(CHIP, .dword = dither_cntl));
   }

   crb.add(A6XX_RB_SRGB_CNTL(.dword = subpass->srgb_cntl));
   crb.add(A6XX_SP_SRGB_CNTL(.dword = subpass->srgb_cntl));
   unsigned layers = MAX2(fb->layers, util_logbase2(subpass->multiview_mask) + 1);
   crb.add(GRAS_CL_ARRAY_SIZE(CHIP, layers - 1));
}

struct tu_bin_size_params {
   enum a6xx_render_mode render_mode;
   bool force_lrz_write_dis;
   enum a6xx_buffers_location buffers_location;
   enum a6xx_lrz_feedback_mask lrz_feedback_zmode_mask;
   bool force_lrz_dis;
   bool cons_vis_in_binning;
   bool force_bi_dir_lrz_disable;
   bool hybrid_z;
};

template <chip CHIP>
static void
tu6_emit_bin_size(struct tu_cs *cs,
                  uint32_t bin_w,
                  uint32_t bin_h,
                  struct tu_bin_size_params &&p)
{
   tu_cs_emit_regs(
      cs, GRAS_SC_BIN_CNTL(CHIP, .binw = bin_w,
                                 .binh = bin_h,
                                 .render_mode = p.render_mode,
                                 .force_lrz_write_dis = p.force_lrz_write_dis,
                                 .buffers_location = p.buffers_location,
                                 .lrz_feedback_zmode_mask = p.lrz_feedback_zmode_mask,
                                 .force_lrz_dis = p.force_lrz_dis,
                                 .cons_vis_in_binning = p.cons_vis_in_binning,
                                 .force_bi_dir_lrz_disable = p.force_bi_dir_lrz_disable,
                              ));

   tu_cs_emit_regs(cs, RB_CNTL(CHIP,
                        .binw = bin_w,
                        .binh = bin_h,
                        .render_mode = p.render_mode,
                        .force_lrz_write_dis = p.force_lrz_write_dis,
                        .buffers_location = p.buffers_location,
                        .lrz_feedback_zmode_mask = p.lrz_feedback_zmode_mask, ));

   if (CHIP >= A8XX) {
      tu_crb crb = cs->crb(13);

      crb.add(TPL1_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h));
      crb.add(TPL1_A2D_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h));
      crb.add(SP_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h));

      for (int i = 0; i < 8; i++) {
         // gen8 TODO: 0x0 if !cbuf_cpp[i]
         crb.add(RB_MRT_GMEM_DIMENSION_REG(CHIP, i,
            .width = p.hybrid_z ? 0 : bin_w,
            .height = p.hybrid_z ? 0 : bin_h,
         ));
      }
      // gen8 TODO: 0x0 if !zsbuf_cpp[0]
      crb.add(RB_DEPTH_GMEM_DIMENSION(CHIP,
         .width = bin_w,
         .height = bin_h,
      ));
      // gen8 TODO: 0x0 if !(zsbuf_cpp[0] || zsbuf_cpp[1])
      crb.add(RB_STENCIL_GMEM_DIMENSION(CHIP,
         .width = bin_w,
         .height = bin_h,
      ));
   }

   /* no flag for RB_RESOLVE_CNTL_3... */
   tu_cs_emit_regs(cs, RB_RESOLVE_CNTL_3(CHIP, .binw = bin_w, .binh = bin_h));
}

template <chip CHIP>
static void
tu6_emit_render_cntl(struct tu_cmd_buffer *cmd,
                     const struct tu_subpass *subpass,
                     struct tu_cs *cs,
                     bool binning);

template <>
void
tu6_emit_render_cntl<A6XX>(struct tu_cmd_buffer *cmd,
                     const struct tu_subpass *subpass,
                     struct tu_cs *cs,
                     bool binning)
{
   /* doesn't RB_RENDER_CNTL set differently for binning pass: */
   bool no_track = !cmd->device->physical_device->info->props.has_cp_reg_write;
   uint32_t cntl = 0;
   cntl |= A6XX_RB_RENDER_CNTL_CCUSINGLECACHELINESIZE(2);
   if (binning) {
      if (no_track)
         return;
      cntl |= A6XX_RB_RENDER_CNTL_FS_DISABLE;
   } else {
      uint32_t mrts_ubwc_enable = 0;
      for (uint32_t i = 0; i < subpass->color_count; ++i) {
         uint32_t a = subpass->color_attachments[i].attachment;
         unsigned remapped = cmd->vk.dynamic_graphics_state.cal.color_map[i];
         if (a == VK_ATTACHMENT_UNUSED ||
             remapped == MESA_VK_ATTACHMENT_UNUSED)
            continue;

         const struct tu_image_view *iview = cmd->state.attachments[a];
         if (iview->view.ubwc_enabled)
            mrts_ubwc_enable |= 1 << remapped;
      }

      cntl |= A6XX_RB_RENDER_CNTL_FLAG_MRTS(mrts_ubwc_enable);

      const uint32_t a = subpass->depth_stencil_attachment.attachment;
      if (a != VK_ATTACHMENT_UNUSED) {
         const struct tu_image_view *iview = cmd->state.attachments[a];
         if (tu_image_view_fdl_view(iview, false)->ubwc_enabled)
            cntl |= A6XX_RB_RENDER_CNTL_FLAG_DEPTH;
      }

      if (no_track) {
         tu_cs_emit_pkt4(cs, RB_RENDER_CNTL(A6XX).reg, 1);
         tu_cs_emit(cs, cntl);
         return;
      }

      /* In the !binning case, we need to set RB_RENDER_CNTL in the draw_cs
       * in order to set it correctly for the different subpasses. However,
       * that means the packets we're emitting also happen during binning. So
       * we need to guard the write on !BINNING at CP execution time.
       */
      tu_cs_reserve(cs, 3 + 4);
      tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 2);
      tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                     CP_COND_REG_EXEC_0_GMEM | CP_COND_REG_EXEC_0_SYSMEM);
      tu_cs_emit(cs, RENDER_MODE_CP_COND_REG_EXEC_1_DWORDS(4));
   }

   tu_cs_emit_pkt7(cs, CP_REG_WRITE, 3);
   tu_cs_emit(cs, CP_REG_WRITE_0_TRACKER(TRACK_RENDER_CNTL));
   tu_cs_emit(cs, RB_RENDER_CNTL(A6XX).reg);
   tu_cs_emit(cs, cntl);
}

template <>
void
tu6_emit_render_cntl<A7XX>(struct tu_cmd_buffer *cmd,
                     const struct tu_subpass *subpass,
                     struct tu_cs *cs,
                     bool binning)
{
}

template <>
void
tu6_emit_render_cntl<A8XX>(struct tu_cmd_buffer *cmd,
                     const struct tu_subpass *subpass,
                     struct tu_cs *cs,
                     bool binning)
{
}

void
tu6_emit_blit_scissor(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                      unsigned view, bool align)
{
   struct tu_physical_device *phys_dev = cmd->device->physical_device;
   const VkRect2D *render_area = &cmd->state.render_areas[view];

   /* Avoid assertion fails with an empty render area at (0, 0) where the
    * subtraction below wraps around. Empty render areas should be forced to
    * the sysmem path by use_sysmem_rendering(). It's not even clear whether
    * an empty scissor here works, and the blob seems to force sysmem too as
    * it sets something wrong (non-empty) for the scissor.
    */
   if (render_area->extent.width == 0 ||
       render_area->extent.height == 0)
      return;

   uint32_t x1 = render_area->offset.x;
   uint32_t y1 = render_area->offset.y;
   uint32_t x2 = x1 + render_area->extent.width - 1;
   uint32_t y2 = y1 + render_area->extent.height - 1;

   if (align) {
      x1 = x1 & ~(phys_dev->info->gmem_align_w - 1);
      y1 = y1 & ~(phys_dev->info->gmem_align_h - 1);
      x2 = ALIGN_POT(x2 + 1, phys_dev->info->gmem_align_w) - 1;
      y2 = ALIGN_POT(y2 + 1, phys_dev->info->gmem_align_h) - 1;
   }

   tu_cs_emit_regs(cs,
                   A6XX_RB_RESOLVE_CNTL_1(.x = x1, .y = y1),
                   A6XX_RB_RESOLVE_CNTL_2(.x = x2, .y = y2));
}

template <chip CHIP>
void
tu6_emit_window_scissor(struct tu_cs *cs,
                        uint32_t x1,
                        uint32_t y1,
                        uint32_t x2,
                        uint32_t y2)
{
   tu_cs_emit_regs(cs,
                   GRAS_SC_WINDOW_SCISSOR_TL(CHIP, .x = x1, .y = y1),
                   GRAS_SC_WINDOW_SCISSOR_BR(CHIP, .x = x2, .y = y2));

   tu_cs_emit_regs(cs,
                   GRAS_A2D_SCISSOR_TL(CHIP, .x = x1, .y = y1),
                   GRAS_A2D_SCISSOR_BR(CHIP, .x = x2, .y = y2));
}
TU_GENX(tu6_emit_window_scissor);

template <chip CHIP>
void
tu6_emit_window_offset(struct tu_cs *cs, uint32_t x1, uint32_t y1)
{
   tu_crb crb = cs->crb(5);

   crb.add(A6XX_RB_WINDOW_OFFSET(.x = x1, .y = y1));
   crb.add(A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = x1, .y = y1));
   crb.add(SP_WINDOW_OFFSET(CHIP, .x = x1, .y = y1));
   crb.add(A6XX_TPL1_WINDOW_OFFSET(.x = x1, .y = y1));
   if (CHIP >= A7XX) {
      crb.add(TPL1_A2D_WINDOW_OFFSET(CHIP, .x = x1, .y = y1));
   }
}

void
tu6_apply_depth_bounds_workaround(struct tu_device *device,
                                  uint32_t *rb_depth_cntl)
{
   if (!device->physical_device->info->props.depth_bounds_require_depth_test_quirk)
      return;

   /* On some GPUs it is necessary to enable z test for depth bounds test when
    * UBWC is enabled. Otherwise, the GPU would hang. FUNC_ALWAYS is required to
    * pass z test. Relevant tests:
    *  dEQP-VK.pipeline.extended_dynamic_state.two_draws_dynamic.depth_bounds_test_disable
    *  dEQP-VK.dynamic_state.ds_state.depth_bounds_1
    */
   *rb_depth_cntl |= A6XX_RB_DEPTH_CNTL_Z_TEST_ENABLE |
                     A6XX_RB_DEPTH_CNTL_ZFUNC(FUNC_ALWAYS);
}

void
tu_cs_emit_draw_state(struct tu_cs *cs, uint32_t id, struct tu_draw_state state)
{
   uint32_t enable_mask;
   switch (id) {
   case TU_DRAW_STATE_VS:
   case TU_DRAW_STATE_FS:
   case TU_DRAW_STATE_VPC:
   /* The blob seems to not enable this (DESC_SETS_LOAD) for binning, even
    * when resources would actually be used in the binning shader.
    * Presumably the overhead of prefetching the resources isn't
    * worth it.
    */
   case TU_DRAW_STATE_DESC_SETS_LOAD:
      enable_mask = CP_SET_DRAW_STATE__0_GMEM |
                    CP_SET_DRAW_STATE__0_SYSMEM;
      break;
   case TU_DRAW_STATE_VS_BINNING:
   case TU_DRAW_STATE_GS_BINNING:
      enable_mask = CP_SET_DRAW_STATE__0_BINNING;
      break;
   case TU_DRAW_STATE_INPUT_ATTACHMENTS_GMEM:
      enable_mask = CP_SET_DRAW_STATE__0_GMEM;
      break;
   case TU_DRAW_STATE_PRIM_MODE_GMEM:
      /* On a7xx the prim mode is the same for gmem and sysmem, and it no
       * longer depends on dynamic state, so we reuse the gmem state for
       * everything:
       */
      if (cs->device->physical_device->info->props.has_coherent_ubwc_flag_caches) {
         enable_mask = CP_SET_DRAW_STATE__0_GMEM |
                       CP_SET_DRAW_STATE__0_SYSMEM |
                       CP_SET_DRAW_STATE__0_BINNING;
      } else {
         enable_mask = CP_SET_DRAW_STATE__0_GMEM;
      }
      break;
   case TU_DRAW_STATE_INPUT_ATTACHMENTS_SYSMEM:
      enable_mask = CP_SET_DRAW_STATE__0_SYSMEM;
      break;
   case TU_DRAW_STATE_DYNAMIC + TU_DYNAMIC_STATE_PRIM_MODE_SYSMEM:
      if (!cs->device->physical_device->info->props.has_coherent_ubwc_flag_caches) {
         /* By also applying the state during binning we ensure that there
         * is no rotation applied, by previous A6XX_GRAS_SC_CNTL::rotation.
         */
         enable_mask =
            CP_SET_DRAW_STATE__0_SYSMEM | CP_SET_DRAW_STATE__0_BINNING;
      } else {
         static_assert(TU_DYNAMIC_STATE_PRIM_MODE_SYSMEM ==
                       TU_DYNAMIC_STATE_A7XX_FRAGMENT_SHADING_RATE);
         enable_mask = CP_SET_DRAW_STATE__0_GMEM |
                       CP_SET_DRAW_STATE__0_SYSMEM |
                       CP_SET_DRAW_STATE__0_BINNING;
      }

      break;
   default:
      enable_mask = CP_SET_DRAW_STATE__0_GMEM |
                    CP_SET_DRAW_STATE__0_SYSMEM |
                    CP_SET_DRAW_STATE__0_BINNING;
      break;
   }

   STATIC_ASSERT(TU_DRAW_STATE_COUNT <= 32);

   /* We need to reload the descriptors every time the descriptor sets
    * change. However, the commands we send only depend on the pipeline
    * because the whole point is to cache descriptors which are used by the
    * pipeline. There's a problem here, in that the firmware has an
    * "optimization" which skips executing groups that are set to the same
    * value as the last draw. This means that if the descriptor sets change
    * but not the pipeline, we'd try to re-execute the same buffer which
    * the firmware would ignore and we wouldn't pre-load the new
    * descriptors. Set the DIRTY bit to avoid this optimization.
    *
    * We set the dirty bit for shader draw states because they contain
    * CP_LOAD_STATE packets that are invalidated by the PROGRAM_CONFIG draw
    * state, so if PROGRAM_CONFIG changes but one of the shaders stays the
    * same then we still need to re-emit everything. The GLES blob which
    * implements separate shader draw states does the same thing.
    *
    * We also need to set this bit for draw states which may be patched by the
    * GPU, because their underlying memory may change between setting the draw
    * state.
    */
   if (id == TU_DRAW_STATE_DESC_SETS_LOAD ||
       id == TU_DRAW_STATE_VS ||
       id == TU_DRAW_STATE_VS_BINNING ||
       id == TU_DRAW_STATE_HS ||
       id == TU_DRAW_STATE_DS ||
       id == TU_DRAW_STATE_GS ||
       id == TU_DRAW_STATE_GS_BINNING ||
       id == TU_DRAW_STATE_FS ||
       state.writeable)
      enable_mask |= CP_SET_DRAW_STATE__0_DIRTY;

   tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(state.size) |
                  enable_mask |
                  CP_SET_DRAW_STATE__0_GROUP_ID(id) |
                  COND(!state.size || !state.iova, CP_SET_DRAW_STATE__0_DISABLE));
   tu_cs_emit_qw(cs, state.iova);
}

template <chip CHIP>
void
tu6_emit_msaa(struct tu_cs *cs, VkSampleCountFlagBits vk_samples,
              bool msaa_disable)
{
   const enum a3xx_msaa_samples samples = tu_msaa_samples(vk_samples);
   msaa_disable |= (samples == MSAA_ONE);

   tu_crb crb = cs->crb(6);

   crb.add(A6XX_TPL1_RAS_MSAA_CNTL(samples));
   crb.add(A6XX_TPL1_DEST_MSAA_CNTL(.samples = samples,
                                    .msaa_disable = msaa_disable));

   crb.add(GRAS_SC_RAS_MSAA_CNTL(CHIP, samples));
   crb.add(GRAS_SC_DEST_MSAA_CNTL(CHIP, .samples = samples,
                                  .msaa_disable = msaa_disable));

   crb.add(A6XX_RB_RAS_MSAA_CNTL(samples));
   crb.add(A6XX_RB_DEST_MSAA_CNTL(.samples = samples,
                                  .msaa_disable = msaa_disable));
}
TU_GENX(tu6_emit_msaa);

template <chip CHIP>
static void
tu6_update_msaa(struct tu_cmd_buffer *cmd)
{
   VkSampleCountFlagBits samples =
      cmd->vk.dynamic_graphics_state.ms.rasterization_samples;;

   /* The samples may not be set by the pipeline or dynamically if raster
    * discard is enabled. We can set any valid value, but don't set the
    * default invalid value of 0.
    */
   if (samples == 0)
      samples = VK_SAMPLE_COUNT_1_BIT;
   tu6_emit_msaa<CHIP>(&cmd->draw_cs, samples, cmd->state.msaa_disable);
}

template <chip CHIP>
static void
tu6_update_msaa_disable(struct tu_cmd_buffer *cmd)
{
   VkPrimitiveTopology topology =
      static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology);
   bool is_line =
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ||
      (topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
       cmd->state.shaders[MESA_SHADER_TESS_EVAL] &&
       cmd->state.shaders[MESA_SHADER_TESS_EVAL]->variant &&
       cmd->state.shaders[MESA_SHADER_TESS_EVAL]->variant->key.tessellation == IR3_TESS_ISOLINES) ||
      (cmd->state.shaders[MESA_SHADER_MESH] &&
       cmd->state.shaders[MESA_SHADER_MESH]->mesh.prim_type == MESA_PRIM_LINES);
   bool msaa_disable = is_line &&
      cmd->vk.dynamic_graphics_state.rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;

   if (cmd->state.msaa_disable != msaa_disable) {
      cmd->state.msaa_disable = msaa_disable;
      tu6_update_msaa<CHIP>(cmd);
   }
}

static const struct tu_vsc_config *
tu_vsc_config(struct tu_cmd_buffer *cmd, const struct tu_tiling_config *tiling)
{
   if (tu_enable_fdm_offset(cmd))
      return &tiling->fdm_offset_vsc;
   return &tiling->vsc;
}

static bool
use_hw_binning(struct tu_cmd_buffer *cmd)
{
   if (cmd->state.hybrid_z)
      return false;

   struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_tiling_config *tiling =
      tu_framebuffer_get_tiling_config(fb, cmd->device, cmd->state.pass, cmd->state.gmem_layout, cmd->state.gmem_layout_divisor);
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);

   /* XFB commands are emitted for BINNING || SYSMEM, which makes it
    * incompatible with non-hw binning GMEM rendering. this is required because
    * some of the XFB commands need to only be executed once.
    * use_sysmem_rendering() should have made sure we only ended up here if no
    * XFB was used.
    */
   if (cmd->state.rp.xfb_used) {
      assert(vsc->binning_possible);
      return true;
   }

   /* VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT emulates GL_PRIMITIVES_GENERATED,
    * which wasn't designed to care about tilers and expects the result not to
    * be multiplied by tile count.
    * See https://gitlab.khronos.org/vulkan/vulkan/-/issues/3131
    */
   if (cmd->state.rp.has_prim_generated_query_in_rp ||
       cmd->state.prim_generated_query_running_before_rp) {
      assert(vsc->binning_possible);
      return true;
   }

   return vsc->binning_possible && vsc->binning_useful;
}

/* An imageless framebuffer bounds its tiles by the layers of its attachment
 * views, which can let them outgrow the LRZ padding of an image with more
 * layers.
 */
static bool
fdm_offset_tiles_exceed_lrz_padding(const struct tu_cmd_buffer *cmd)
{
   const VkExtent2D tile0 = cmd->state.tiling->tile0;

   for (unsigned i = 0; i < cmd->state.pass->attachment_count; i++) {
      const struct tu_image_view *iview = cmd->state.attachments[i];
      if (iview && (tile0.width > iview->image->max_tile_w_constraint_fdm ||
                    tile0.height > iview->image->max_tile_h_constraint_fdm))
         return true;
   }

   return false;
}

static bool
use_sysmem_rendering(struct tu_cmd_buffer *cmd,
                     tu_autotune::rp_ctx_t *rp_ctx,
                     tu_autotune::rp_key_opt rp_key)
{
   if (TU_DEBUG(SYSMEM)) {
      cmd->state.rp.force_render_mode_reason = "TU_DEBUG(SYSMEM)";
      return true;
   }

   /* can't fit attachments into gmem */
   if (!cmd->state.tiling->possible) {
      cmd->state.rp.force_render_mode_reason = "Can't fit attachments into gmem";
      return true;
   }

   if (cmd->state.pass->has_fdm && fdm_offset_tiles_exceed_lrz_padding(cmd)) {
      cmd->state.rp.force_render_mode_reason = "Tiles exceed the FDM offset LRZ padding";
      return true;
   }

   /* Use sysmem for empty render areas */
   if (cmd->state.per_layer_render_area) {
      for (unsigned i = 0; i < tu_fdm_num_layers(cmd); i++) {
         if (cmd->state.render_areas[i].extent.width == 0 ||
             cmd->state.render_areas[i].extent.height == 0) {
            cmd->state.rp.force_render_mode_reason = "Render area is empty";
            return true;
         }
      }
   } else if (cmd->state.render_areas[0].extent.width == 0 ||
              cmd->state.render_areas[0].extent.height == 0) {
      cmd->state.rp.force_render_mode_reason = "Render area is empty";
      return true;
   }

   if (cmd->state.rp.has_tess) {
      cmd->state.rp.force_render_mode_reason = "Uses tessellation shaders";
      return true;
   }

   if (cmd->state.rp.has_mesh) {
      cmd->state.rp.force_render_mode_reason = "Uses AQE mesh shaders";
      return true;
   }

   if (cmd->state.rp.disable_gmem) {
      /* force_render_mode_reason is set where disable_gmem is set. */
      return true;
   }

   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, cmd->state.tiling);

   /* XFB is incompatible with non-hw binning GMEM rendering, see use_hw_binning */
   if (cmd->state.rp.xfb_used && !vsc->binning_possible) {
      cmd->state.rp.force_render_mode_reason =
         "XFB is incompatible with non-hw binning GMEM rendering";
      return true;
   }

   /* QUERY_TYPE_PRIMITIVES_GENERATED is incompatible with non-hw binning
    * GMEM rendering, see use_hw_binning.
    */
   if ((cmd->state.rp.has_prim_generated_query_in_rp ||
        cmd->state.prim_generated_query_running_before_rp) &&
       !vsc->binning_possible) {
      cmd->state.rp.force_render_mode_reason =
         "QUERY_TYPE_PRIMITIVES_GENERATED is incompatible with non-hw binning GMEM rendering";
      return true;
   }

   if (TU_DEBUG(GMEM)) {
      cmd->state.rp.force_render_mode_reason = "TU_DEBUG(GMEM)";
      return false;
   }

   /* This is a case where it's better to avoid GMEM, too many tiles but no HW binning possible. */
   if (!vsc->binning_possible && vsc->binning_useful) {
      cmd->state.rp.force_render_mode_reason =
         "Too many tiles and HW binning is not possible";
      return true;
   }

   tu_autotune::render_mode optimal_mode =
      cmd->device->autotune->get_optimal_mode(cmd, rp_ctx, rp_key);

   return optimal_mode == tu_autotune::render_mode::SYSMEM;
}

/* Optimization: there is no reason to load gmem if there is no
 * geometry to process. COND_REG_EXEC predicate is set here,
 * but the actual skip happens in tu_load_gmem_attachment() and tile_store_cs,
 * for each blit separately.
 */
template <chip CHIP>
static void
tu6_emit_cond_for_load_stores(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                              uint32_t pipe, uint32_t slot, bool skip_wfm)
{
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, cmd->state.tiling);

   if (vsc->binning_possible &&
       cmd->state.pass->has_cond_load_store) {
      if (CHIP >= A7XX) {
         tu_cs_emit_pkt7(cs, CP_REG_TEST, 1);
         tu_cs_emit(cs, A6XX_CP_REG_TEST_0_OC_MEM_OFFSET(pipe) |
                        A6XX_CP_REG_TEST_0_SOURCE(SOURCE_OC_MEM) |
                        A6XX_CP_REG_TEST_0_BIT(slot) |
                        A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME);
      } else {
         tu_cs_emit_pkt7(cs, CP_REG_TEST, 1);
         tu_cs_emit(cs, A6XX_CP_REG_TEST_0_REG(REG_A6XX_VSC_CHANNEL_VISIBILITY(pipe)) |
                        A6XX_CP_REG_TEST_0_BIT(slot) |
                        COND(skip_wfm, A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME));
      }
   } else {
      /* COND_REG_EXECs are not emitted in non-binning case */
   }
}

template <chip CHIP>
static void
tu6_emit_bin_size_gmem(struct tu_cmd_buffer *cmd,
                       struct tu_cs *cs,
                       VkExtent2D gmem_extent,
                       enum a6xx_buffers_location buffers_location,
                       bool disable_lrz)
{
   struct tu_physical_device *phys_dev = cmd->device->physical_device;
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   bool hw_binning = use_hw_binning(cmd);
   enum a6xx_lrz_feedback_mask feedback_mask =
      phys_dev->info->props.has_lrz_feedback
                     ? (hw_binning ? LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z :
                        LRZ_FEEDBACK_EARLY_Z_LATE_Z)
                     : LRZ_FEEDBACK_NONE;
   if (cmd->state.pass->has_fdm && (CHIP >= A8XX))
      feedback_mask = LRZ_FEEDBACK_NONE;
   tu6_emit_bin_size<CHIP>(
      cs, buffers_location == BUFFERS_IN_GMEM ?
      tiling->tile0.width * gmem_extent.width : 0,
      buffers_location == BUFFERS_IN_GMEM ?
      tiling->tile0.height * gmem_extent.height : 0,
      {
         .render_mode = RENDERING_PASS,
         .force_lrz_write_dis = !phys_dev->info->props.has_lrz_feedback,
         .buffers_location = buffers_location,
         .lrz_feedback_zmode_mask = feedback_mask,
         .force_lrz_dis = CHIP >= A7XX && disable_lrz,
         .force_bi_dir_lrz_disable = cmd->state.pass->has_fdm,
         .hybrid_z = cmd->state.hybrid_z,
      });

}

/* Set always-identical registers used specifically for GMEM */
template <chip CHIP>
static void
tu7_emit_tile_render_begin_regs(struct tu_cs *cs, bool hybrid_z = false)
{
   if (CHIP >= A8XX && hybrid_z) {
      tu_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP,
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
      ));
   } else {
      tu_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP, 0x0));
   }
   tu_cs_emit_regs(cs, RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_GMEM));
}

/* Set always-identical registers used specifically for sysmem */
template <chip CHIP>
static void
tu7_emit_sysmem_render_begin_regs(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   tu_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP,
      .z_sysmem = true,
      .s_sysmem = true,
      .rt0_sysmem = true,
      .rt1_sysmem = true,
      .rt2_sysmem = true,
      .rt3_sysmem = true,
      .rt4_sysmem = true,
      .rt5_sysmem = true,
      .rt6_sysmem = true,
      .rt7_sysmem = true,
   ));

   tu_cs_emit_regs(cs, RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_SYSMEM));
}

static bool
tu_bin_is_scaled(struct tu_cmd_buffer *cmd, const struct tu_tile_config *tile)
{
   unsigned views = tu_fdm_num_layers(cmd);

   if (cmd->state.pass->has_fdm) {
      for (unsigned i = 0; i < views; i++) {
         if (tile->frag_areas[i].width != 1 ||
             tile->frag_areas[i].height != 1) {
            return true;
         }
      }
   }

   return false;
}

template <chip CHIP>
static bool
tu_use_hw_bin_scaling(struct tu_cmd_buffer *cmd,
                      const struct tu_tile_config *tile,
                      const VkOffset2D *fdm_offsets)
{
   unsigned layers = MAX2(cmd->state.pass->num_views,
                          cmd->state.framebuffer->layers);

   if (!cmd->device->physical_device->info->props.has_hw_bin_scaling ||
       layers > MAX_HW_SCALED_VIEWS)
      return false;

   if (CHIP >= A8XX) {
      return tu_bin_is_scaled(cmd, tile) ||
             (fdm_offsets && !cmd->state.rp.shared_viewport);
   }

   return !cmd->state.rp.shared_viewport && tu_bin_is_scaled(cmd, tile);
}

template <chip CHIP>
static void
tu_emit_fdm_state(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                  const struct tu_tile_config *tile, bool bin_scale_en,
                  const VkOffset2D *frag_offsets)
{
   unsigned views = tu_fdm_num_layers(cmd);
   unsigned layers = MAX2(cmd->state.pass->num_views,
                          cmd->state.framebuffer->layers);

   if (bin_scale_en) {
      VkExtent2D frag_areas[MAX_HW_SCALED_VIEWS];

      for (unsigned i = 0; i < MAX_HW_SCALED_VIEWS; i++) {
         /* The HW bin offset is always per-layer, whereas if there is
          * more than 1 layer (i.e. layered rendering instead of
          * multiview rendering) and FDM is not per-layer then all
          * layers implicitly use the scale from FDM layer 0. We have to
          * explicitly broadcast it here.
          */
         unsigned view = MIN2(i, views - 1);

         if (!(tile->visible_views & (1u << view)) || i >= layers) {
            /* Make sure unused views aren't garbage */
            frag_areas[i] = (VkExtent2D) {1, 1};
            continue;
         }

         frag_areas[i] = tile->frag_areas[view];
      }

      with_crb (cs, 26) {
         crb.add(GRAS_BIN_FOVEAT(CHIP,
               .binscaleen = bin_scale_en,
               .xscale_0 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[0].width)),
               .yscale_0 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[0].height)),
               .xscale_1 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[1].width)),
               .yscale_1 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[1].height)),
               .xscale_2 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[2].width)),
               .yscale_2 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[2].height)),
               .xscale_3 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[3].width)),
               .yscale_3 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[3].height)),
               .xscale_4 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[4].width)),
               .yscale_4 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[4].height)),
               .xscale_5 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[5].width)),
               .yscale_5 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[5].height)),
            ))
            .add(RB_BIN_FOVEAT(CHIP,
               .binscaleen = bin_scale_en));

         if (CHIP >= A8XX) {
            for (unsigned i = 0; i < MAX_HW_SCALED_VIEWS; i++) {
               crb.add(GRAS_BIN_FOVEAT_XY_OFFSET(CHIP, i,
                  .xoffset = frag_offsets[i].x,
                  .yoffset = frag_offsets[i].y,
               ));
               crb.add(RB_BIN_FOVEAT_XY_OFFSET(CHIP, i,
                  .xoffset = frag_offsets[i].x,
                  .yoffset = frag_offsets[i].y,
               ));
               crb.add(GRAS_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, i));
               crb.add(RB_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, i));
            }
         } else {
            crb.add(GRAS_BIN_FOVEAT_OFFSET_0(CHIP,
                     .xoffset_0 = frag_offsets[0].x,
                     .xoffset_1 = frag_offsets[1].x,
                     .xoffset_2 = frag_offsets[2].x))
               .add(GRAS_BIN_FOVEAT_OFFSET_1(CHIP,
                     .xoffset_3 = frag_offsets[3].x,
                     .xoffset_4 = frag_offsets[4].x,
                     .xoffset_5 = frag_offsets[5].x))
               .add(GRAS_BIN_FOVEAT_OFFSET_2(CHIP,
                     .yoffset_0 = frag_offsets[0].y,
                     .yoffset_1 = frag_offsets[1].y,
                     .yoffset_2 = frag_offsets[2].y))
               .add(GRAS_BIN_FOVEAT_OFFSET_3(CHIP,
                     .yoffset_3 = frag_offsets[3].y,
                     .yoffset_4 = frag_offsets[4].y,
                     .yoffset_5 = frag_offsets[5].y));
         }
      }

   } else {
      tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
      tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP));
   }
}

template <chip CHIP>
static void
tu6_emit_tile_select(struct tu_cmd_buffer *cmd,
                     struct tu_cs *cs,
                     const struct tu_tile_config *tile,
                     const VkOffset2D *fdm_offsets)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);
   bool hw_binning = use_hw_binning(cmd);

   tu_set_render_mode<CHIP>(cs, { .mode = RM6_BIN_RENDER_START, .uses_gmem = true });

   if (CHIP == A6XX && cmd->device->physical_device->has_preemption) {
      struct tu_cs patch_cs;
      struct tu_cs *vsc_cs = tu_vis_stream_patch_begin(cmd, cs, &patch_cs, tu_vsc_size<CHIP>());
      tu_emit_vsc<CHIP>(cmd, vsc_cs);
      tu_vis_stream_patch_end(cmd, cs, vsc_cs);
   }

   unsigned views = tu_fdm_num_layers(cmd);
   unsigned layers = MAX2(cmd->state.pass->num_views,
                          cmd->state.framebuffer->layers);
   bool bin_is_scaled = tu_bin_is_scaled(cmd, tile);

   bool bin_scale_en = tile->hw_bin_scale;

   /* We cannot support LRZ if we cannot use HW bin scaling and the bin is
    * scaled (i.e. less than full resolution)
    */
   bool disable_lrz = bin_is_scaled && !bin_scale_en;

   /* We cannot support LRZ for the first row and column because the offset
    * required wouldn't be aligned to HW requirements.
    */
   if (fdm_offsets && (tile->pos.x == 0 || tile->pos.y == 0))
      disable_lrz = true;

   if (CHIP >= A8XX && fdm_offsets)
      disable_lrz = true;

   /* When using custom resolve we need to re-emit these regs as they are
    * overwritten when switching to sysmem.
    */
   if (CHIP >= A7XX &&
       cmd->state.pass->subpasses[cmd->state.pass->subpass_count - 1].custom_resolve) {
      tu7_emit_tile_render_begin_regs<CHIP>(cs);
   }

   /* The GMEM stride is hardcoded when we emit input attachments and 3d
    * loads, so the width can't be changed currently.
    */
   assert(tile->gmem_extent.width == 1);

   tu6_emit_bin_size_gmem<CHIP>(cmd, cs, tile->gmem_extent, BUFFERS_IN_GMEM, disable_lrz);

   tu_cs_emit_regs(cs,
                   A6XX_VFD_RENDER_MODE(RENDERING_PASS));

   const uint32_t x1 = tiling->tile0.width * tile->pos.x;
   const uint32_t y1 = tiling->tile0.height * tile->pos.y;

   const uint32_t x2 = MIN2(x1 + tiling->tile0.width, MAX_VIEWPORT_SIZE);
   const uint32_t y2 =
      MIN2(y1 + tiling->tile0.height * tile->gmem_extent.height,
           MAX_VIEWPORT_SIZE);

   if (bin_scale_en) {
      if (CHIP >= A8XX) {
         if (fdm_offsets && !cmd->state.rp.shared_viewport) {
            uint32_t width = fb->width + tiling->tile0.width;
            uint32_t height = fb->height + tiling->tile0.height;
            tu6_emit_window_scissor<CHIP>(cs, 0, 0, width, height);
         } else {
            /* We mostly don't need special handling, compared to non-FDM case.
             * Other than needing to account for bin-merging.
             */
            uint32_t sx2 = MIN2(x1 + tiling->tile0.width * tile->sysmem_extent.width,
                               MAX_VIEWPORT_SIZE);
            uint32_t sy2 = MIN2(y1 + tiling->tile0.height * tile->sysmem_extent.height,
                               MAX_VIEWPORT_SIZE);
            tu6_emit_window_scissor<CHIP>(cs, x1, y1, sx2 - 1, sy2 - 1);
         }
      } else {
         /* It seems that the window scissor happens *before*
          * GRAS_BIN_FOVEAT_OFFSET_* is applied to the fragment coordinates,
          * unlike the window offset which happens after it is applied. This
          * means that the window scissor cannot do its job and we have to
          * disable it by setting it to the entire FB size (plus an extra tile
          * size, in case GRAS_BIN_FOVEAT_OFFSET_* is not in use). With FDM it is
          * effectively replaced by the user's scissor anyway.
          */
         uint32_t width = fb->width + tiling->tile0.width;
         uint32_t height = fb->height + tiling->tile0.height;
         tu6_emit_window_scissor<CHIP>(cs, 0, 0, width, height);
      }
   } else {
      tu6_emit_window_scissor<CHIP>(cs, x1, y1, x2 - 1, y2 - 1);
   }
   tu6_emit_window_offset<CHIP>(cs, x1, y1);

   unsigned slot = ffs(tile->slot_mask) - 1;

   if (hw_binning) {
      bool abs_mask =
         cmd->device->physical_device->info->props.has_abs_bin_mask;
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

      tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
      tu_cs_emit(cs, 0x0);

      tu_cs_emit_pkt7(cs, CP_SET_BIN_DATA5_OFFSET, abs_mask ? 5 : 4);
      /* A702 also sets BIT(0) but that hangchecks */
      tu_cs_emit(cs, vsc->pipe_sizes[tile->pipe] |
                     CP_SET_BIN_DATA5_0_VSC_N(slot) |
                     CP_SET_BIN_DATA5_0_VSC_MASK(tile->slot_mask >> slot) |
                     COND(abs_mask, CP_SET_BIN_DATA5_0_ABS_MASK(ABS_MASK)));
      if (abs_mask)
         tu_cs_emit(cs, tile->slot_mask);
      tu_cs_emit(cs, tile->pipe * cmd->vsc_draw_strm_pitch);
      tu_cs_emit(cs, tile->pipe * 4);
      tu_cs_emit(cs, tile->pipe * cmd->vsc_prim_strm_pitch);
   }

   if (util_is_power_of_two_nonzero(tile->slot_mask))
      tu6_emit_cond_for_load_stores<CHIP>(cmd, cs, tile->pipe, slot, hw_binning);

   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, !hw_binning);

   tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   tu_cs_emit(cs, 0x0);

   if (cmd->state.pass->has_fdm || cmd->fdm_bin_patchpoints.size) {
      VkRect2D bin = {
         { x1, y1 },
         {
            tiling->tile0.width * tile->sysmem_extent.width,
            tiling->tile0.height * tile->sysmem_extent.height
         }
      };
      VkRect2D bins[views];
      VkOffset2D frag_offsets[MAX_VIEWS];
      for (unsigned i = 0; i < views; i++) {
         frag_offsets[i] = (VkOffset2D) { 0, 0 };

         /* This makes the bin empty for non-visible views, which makes us not
          * render anything. This frees up the GMEM space for the non-visible
          * view to be used to combine tiles.
          */
         if (!(tile->visible_views & (1u << i))) {
            bins[i] = { { 0, 0 }, { 0, 0 } };
            continue;
         }

         if (!fdm_offsets || cmd->state.rp.shared_viewport) {
            bins[i] = bin;
            continue;
         }

         VkOffset2D bin_offset = tu_bin_offset(fdm_offsets[i], tiling);

         bins[i].offset.x = MAX2(0, static_cast<int32_t>(x1) - bin_offset.x);
         bins[i].offset.y = MAX2(0, static_cast<int32_t>(y1) - bin_offset.y);
         bins[i].extent.width =
            MAX2(MIN2(static_cast<int32_t>(x1) + bin.extent.width - bin_offset.x, MAX_VIEWPORT_SIZE) -
                 bins[i].offset.x, 0);
         bins[i].extent.height =
            MAX2(MIN2(static_cast<int32_t>(y1) + bin.extent.height - bin_offset.y, MAX_VIEWPORT_SIZE) -
                 bins[i].offset.y, 0);
      }

      if (cmd->device->physical_device->info->props.has_hw_bin_scaling) {
         if (bin_scale_en) {
            for (unsigned i = 0; i < MAX_HW_SCALED_VIEWS; i++) {
               /* The HW bin offset is always per-layer, whereas if there is
                * more than 1 layer (i.e. layered rendering instead of
                * multiview rendering) and FDM is not per-layer then all
                * layers implicitly use the scale from FDM layer 0. We have to
                * explicitly broadcast it here.
                */
               unsigned view = MIN2(i, views - 1);

               if (!(tile->visible_views & (1u << view)) || i >= layers) {
                  /* Make sure unused views aren't garbage */
                  frag_offsets[i] = (VkOffset2D) { 0, 0 };
                  continue;
               }

               if (CHIP >= A8XX) {
                  frag_offsets[i] =
                     tu_fdm_per_bin_offset(tile->frag_areas[view], bins[view],
                                           (VkOffset2D) {
                                              static_cast<int32_t>(x1),
                                              static_cast<int32_t>(y1) });
               } else {
                  frag_offsets[i].x = x1 - x1 / tile->frag_areas[view].width;
                  frag_offsets[i].y = y1 - y1 / tile->frag_areas[view].height;
               }
            }
         }

         tu_emit_fdm_state<CHIP>(cmd, cs, tile, bin_scale_en, frag_offsets);
      }

      if (CHIP >= A7XX) {
         /* Without FDM offset, b_s = b_cs which is always aligned. With FDM
          * offset, none may be aligned. With FDM offset, it may not be
          * aligned.  However with FDM offset and subsampled, we shift the
          * subsampled coordinates to align the bins, so we can enable the
          * fast path except for the last row/column where the end has to be
          * aligned to the framebuffer end.
          *
          * We don't just directly check for aligned-ness because that depends
          * on the actual offset, and signficantly changing the performance
          * could result in jank between frames as the offset changes.
          */
         bool non_subsampled_use_fast_store = !fdm_offsets && !bin_scale_en;
         bool subsampled_use_fast_store = non_subsampled_use_fast_store ||
            (tile->subsampled_views == tile->visible_views &&
             !tile->subsampled_border);

         tu7_set_pred_mask(cs, (1u << TU_PREDICATE_SUBSAMPLED_FAST_STORE) |
                               (1u << TU_PREDICATE_SUBSAMPLED_NO_FAST_STORE),
                               (1u << (subsampled_use_fast_store ?
                                       TU_PREDICATE_SUBSAMPLED_FAST_STORE :
                                       TU_PREDICATE_SUBSAMPLED_NO_FAST_STORE)));
         tu7_set_pred_mask(cs, (1u << TU_PREDICATE_NON_SUBSAMPLED_FAST_STORE) |
                               (1u << TU_PREDICATE_NON_SUBSAMPLED_NO_FAST_STORE),
                               (1u << (non_subsampled_use_fast_store ?
                                       TU_PREDICATE_NON_SUBSAMPLED_FAST_STORE :
                                       TU_PREDICATE_NON_SUBSAMPLED_NO_FAST_STORE)));
      }

      util_dynarray_foreach (&cmd->fdm_bin_patchpoints,
                             struct tu_fdm_bin_patchpoint, patch) {
         tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + patch->size);
         tu_cs_emit_qw(cs, patch->iova);
         patch->apply(cmd, cs, patch->data, (VkOffset2D) { x1, y1 },
                      frag_offsets, views, tile, bins, false);
      }

      /* Make the CP wait until the CP_MEM_WRITE's to the command buffers
       * land. When loading FS params via UBOs, we also need to invalidate
       * UCHE because the FS param patchpoint is read through UCHE.
       */
      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
      if (cmd->device->compiler->info->props.load_shader_consts_via_preamble) {
         tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
         tu_cs_emit_wfi(cs);
      }
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   } else if (cmd->device->physical_device->info->props.has_hw_bin_scaling) {
      tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP, 0));
      tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP, 0));
   }
}

template <chip CHIP>
static void
tu6_emit_sysmem_resolve(struct tu_cmd_buffer *cmd,
                        struct tu_cs *cs,
                        uint32_t layer_mask,
                        uint32_t a,
                        uint32_t gmem_a,
                        bool resolve_skip_transfer_function,
                        VkImageAspectFlags resolve_aspect_mask)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_image_view *dst = cmd->state.attachments[a];
   const struct tu_image_view *src = cmd->state.attachments[gmem_a];

   tu_resolve_sysmem<CHIP>(cmd, cs, src, dst, layer_mask, fb->layers,
                           cmd->state.per_layer_render_area,
                           cmd->state.render_areas,
                           resolve_skip_transfer_function,
                           resolve_aspect_mask);
}

template <chip CHIP>
static void
tu6_emit_sysmem_resolves(struct tu_cmd_buffer *cmd,
                         struct tu_cs *cs,
                         const struct tu_subpass *subpass)
{
   if (subpass->resolve_attachments) {
      /* From the documentation for vkCmdNextSubpass, section 7.4 "Render Pass
       * Commands":
       *
       *    End-of-subpass multisample resolves are treated as color
       *    attachment writes for the purposes of synchronization.
       *    This applies to resolve operations for both color and
       *    depth/stencil attachments. That is, they are considered to
       *    execute in the VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
       *    pipeline stage and their writes are synchronized with
       *    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT. Synchronization between
       *    rendering within a subpass and any resolve operations at the end
       *    of the subpass occurs automatically, without need for explicit
       *    dependencies or pipeline barriers. However, if the resolve
       *    attachment is also used in a different subpass, an explicit
       *    dependency is needed.
       *
       * We use the CP_BLIT path for sysmem resolves, which is really a
       * transfer command, so we have to manually flush similar to the gmem
       * resolve case. However, a flush afterwards isn't needed because of the
       * last sentence and the fact that we're in sysmem mode.
       */
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_COLOR);
      if (subpass->resolve_depth_stencil)
         tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_DEPTH);

      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);

      /* Wait for the flushes to land before using the 2D engine */
      tu_cs_emit_wfi(cs);

      for (unsigned i = 0; i < subpass->resolve_count; i++) {
         uint32_t a = subpass->resolve_attachments[i].attachment;
         if (a == VK_ATTACHMENT_UNUSED)
            continue;

         uint32_t gmem_a = tu_subpass_get_attachment_to_resolve(subpass, i);
         bool skip_tf = subpass->resolve_attachments[i].resolve_skip_transfer_function;

         tu6_emit_sysmem_resolve<CHIP>(cmd, cs, subpass->multiview_mask, a, gmem_a, skip_tf,
                                       subpass->resolve_attachments[i].resolve_aspect_mask);
      }
   }
}

template <chip CHIP>
static void
tu6_emit_sysmem_unresolve(struct tu_cmd_buffer *cmd,
                          struct tu_cs *cs,
                          uint32_t layer_mask,
                          uint32_t a,
                          uint32_t gmem_a)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_image_view *src = cmd->state.attachments[a];
   const struct tu_image_view *dst = cmd->state.attachments[gmem_a];

   tu_resolve_sysmem<CHIP>(cmd, cs, src, dst, layer_mask, fb->layers,
                           cmd->state.per_layer_render_area,
                           cmd->state.render_areas);
}

template <chip CHIP>
static void
tu6_emit_sysmem_unresolves(struct tu_cmd_buffer *cmd,
                           struct tu_cs *cs,
                           const struct tu_subpass *subpass)
{
   if (subpass->unresolve_count) {
      /* Similar to above, we need to explicitly flush afterwards to keep this
       * in sync with draw commands. However we also don't currently insert
       * dependencies when a resolve is followed by an unresolve so we also
       * need to manually flush for that case.
       */
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_COLOR);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);

      /* Wait for the flushes to land before using the 2D engine */
      tu_cs_emit_wfi(cs);

      bool unresolve_ds = false;
      for (unsigned i = 0; i < subpass->unresolve_count; i++) {
         uint32_t a = subpass->unresolve_attachments[i].attachment;
         if (a == VK_ATTACHMENT_UNUSED)
            continue;

         if (vk_format_is_depth_or_stencil(cmd->state.pass->attachments[a].format))
            unresolve_ds = true;

         uint32_t gmem_a = tu_subpass_get_attachment_to_unresolve(subpass, i);

         tu6_emit_sysmem_unresolve<CHIP>(cmd, cs, subpass->multiview_mask, a, gmem_a);
      }

      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_COLOR);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_COLOR);
      if (unresolve_ds) {
         tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_DEPTH);
         tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_DEPTH);
      }
      tu_cs_emit_wfi(cs);
   }
}
template <chip CHIP>
static void
tu6_emit_gmem_resolves(struct tu_cmd_buffer *cmd,
                       const struct tu_subpass *subpass,
                       struct tu_resolve_group *resolve_group,
                       struct tu_cs *cs)
{
   const struct tu_render_pass *pass = cmd->state.pass;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   bool per_layer_render_area = cmd->state.per_layer_render_area;

   if (subpass->resolve_attachments) {
      for (unsigned i = 0; i < subpass->resolve_count; i++) {
         uint32_t a = subpass->resolve_attachments[i].attachment;
         if (a == VK_ATTACHMENT_UNUSED)
            continue;

         uint32_t gmem_a = tu_subpass_get_attachment_to_resolve(subpass, i);

         tu_store_gmem_attachment<CHIP>(cmd, cs, resolve_group, a, gmem_a,
                                        fb->layers, subpass->multiview_mask,
                                        per_layer_render_area, false,
                                        subpass->resolve_attachments[i].resolve_skip_transfer_function,
                                        subpass->resolve_attachments[i].resolve_aspect_mask);

         if (pass->attachments[a].gmem) {
            /* check if the resolved attachment is needed by later subpasses,
             * if it is, should be doing a GMEM->GMEM resolve instead of
             * GMEM->MEM->GMEM..
             */
            perf_debug(cmd->device,
                       "TODO: missing GMEM->GMEM resolve path\n");
            if (CHIP >= A7XX)
               tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_BLIT_CACHE);
            tu_load_gmem_attachment<CHIP>(cmd, cs, resolve_group, a, a,
                                          per_layer_render_area, false, true);
         }
      }
   }
}

/* Emits any tile stores at the end of a subpass.
 *
 * These are emitted into draw_cs for non-final subpasses, and tile_store_cs for
 * the final subpass. The draw_cs ones mean that we have to disable IB2 skipping
 * for the draw_cs so we don't exit before storing.  The separate tile_store_cs
 * lets us leave IB2 skipping enabled in the common case of a single-subpass
 * renderpass (or dynamic rendering).
 *
 * To do better in the multi-subpass case, we'd need the individual CS entries
 * of draw_cs to have a flag for whether they can be skipped or not, and
 * interleave drawing cs entries with store cs entries.
 *
 * This is independent of cond_store_allowed, which is about "can we skip doing
 * the store if no other rendering happened in the tile?"  We can only skip if
 * the cond that we set up at the start of the tile (or reset just before
 * calling tile_store_cs) is still in place.
 */
template <chip CHIP>
static void
tu6_emit_gmem_stores(struct tu_cmd_buffer *cmd,
                     struct tu_cs *cs,
                     struct tu_resolve_group *resolve_group,
                     const struct tu_subpass *subpass)
{
   const struct tu_render_pass *pass = cmd->state.pass;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, cmd->state.tiling);
   uint32_t subpass_idx = subpass - cmd->state.pass->subpasses;
   const bool cond_exec_allowed = vsc->binning_possible &&
                                  cmd->state.pass->has_cond_load_store &&
                                  (!cmd->state.rp.draw_cs_writes_to_cond_pred ||
                                  cs != &cmd->draw_cs);

   bool per_layer_render_area = cmd->state.per_layer_render_area;

   bool scissor_emitted = false;

   /* Resolve should happen before store in case BLIT_EVENT_STORE_AND_CLEAR is
    * used for a store.
    *
    * Note that we're emitting the resolves into the tile store CS, which is
    * unconditionally executed (unlike draw_cs which depends on geometry having
    * been generated).  a7xx has HW conditional resolve support that may skip
    * the resolve if geometry didn't cover it, anyway.
    */
   if (subpass->resolve_attachments) {
      if (!scissor_emitted && !per_layer_render_area) {
         tu6_emit_blit_scissor(cmd, cs, 0, true);
         scissor_emitted = true;
      }
      tu6_emit_gmem_resolves<CHIP>(cmd, subpass, resolve_group, cs);
   }

   for (uint32_t a = 0; a < pass->attachment_count; ++a) {
      const struct tu_render_pass_attachment *att = &pass->attachments[a];
      if (cmd->state.hybrid_z && (int32_t)a != pass->hybrid_z_ds_att)
         continue;
      /* Note: att->cond_store_allowed implies at least one of att->store_* set */
      if (pass->attachments[a].gmem && att->last_subpass_idx == subpass_idx) {
         if (!scissor_emitted && !per_layer_render_area) {
            tu6_emit_blit_scissor(cmd, cs, 0, true);
            scissor_emitted = true;
         }
         tu_store_gmem_attachment<CHIP>(cmd, cs, resolve_group, a, a,
                                  fb->layers, att->used_views,
                                  per_layer_render_area, cond_exec_allowed);
      }
   }
}

template <chip CHIP>
static void
tu6_emit_tile_store_cs(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   const struct tu_render_pass *pass = cmd->state.pass;
   uint32_t subpass_idx = pass->subpass_count - 1;
   const struct tu_subpass *subpass = &pass->subpasses[subpass_idx];

   if (pass->has_fdm)
      tu_cs_set_writeable(cs, true);

   /* We believe setting the marker affects what state HW blocks save/restore
    * during preemption.  So we only emit it before the stores at the end of the
    * last subpass, not other resolves.
    */
   tu_set_render_mode<CHIP>(cs, { .mode = RM6_BIN_RESOLVE, .uses_gmem = true });

   struct tu_resolve_group resolve_group = {};

   tu6_emit_gmem_stores<CHIP>(cmd, cs, &resolve_group, subpass);

   tu_emit_resolve_group<CHIP>(cmd, cs, &resolve_group);

   if (pass->has_fdm)
      tu_cs_set_writeable(cs, false);

}

void
tu_disable_draw_states(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                     CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                     CP_SET_DRAW_STATE__0_GROUP_ID(0));
   tu_cs_emit(cs, CP_SET_DRAW_STATE__1_ADDR_LO(0));
   tu_cs_emit(cs, CP_SET_DRAW_STATE__2_ADDR_HI(0));

   cmd->state.dirty |= TU_CMD_DIRTY_DRAW_STATE;
}

template <chip CHIP>
static void
tu6_init_static_regs(struct tu_device *dev, struct tu_cs *cs)
{
   const struct tu_physical_device *phys_dev = dev->physical_device;

   if (CHIP == A7XX) {
      /* On A7XX, RB_CCU_CNTL was broken into two registers, RB_CCU_CNTL which has
       * static properties that can be set once, this requires a WFI to take effect.
       * While the newly introduced register RB_CCU_CACHE_CNTL has properties that may
       * change per-RP and don't require a WFI to take effect, only CCU inval/flush
       * events are required.
       */

      enum a7xx_concurrent_resolve_mode resolve_mode = CONCURRENT_RESOLVE_MODE_2;
      if (TU_DEBUG(NO_CONCURRENT_RESOLVES))
         resolve_mode = CONCURRENT_RESOLVE_MODE_DISABLED;

      enum a7xx_concurrent_unresolve_mode unresolve_mode = CONCURRENT_UNRESOLVE_MODE_FULL;
      if (TU_DEBUG(NO_CONCURRENT_UNRESOLVES))
         unresolve_mode = CONCURRENT_UNRESOLVE_MODE_DISABLED;

      tu_cs_emit_regs(cs, RB_CCU_CNTL(A7XX,
         .gmem_fast_clear_disable =
           !dev->physical_device->info->props.has_gmem_fast_clear,
         .concurrent_resolve_mode = resolve_mode,
         .concurrent_unresolve_mode = unresolve_mode,
      ));
   }

   for (size_t i = 0; i < ARRAY_SIZE(phys_dev->info->magic_raw); i++) {
      auto magic_reg = phys_dev->info->magic_raw[i];
      if (!magic_reg.reg)
         break;

      uint32_t value = magic_reg.value;
      switch(magic_reg.reg) {
         case REG_A6XX_TPL1_DBG_ECO_CNTL:
            value = (value & ~A6XX_TPL1_DBG_ECO_CNTL_LINEAR_MIPMAP_FALLBACK_IN_BLOCKS) |
                    (phys_dev->info->props.supports_linear_mipmap_threshold_in_blocks
                        ? A6XX_TPL1_DBG_ECO_CNTL_LINEAR_MIPMAP_FALLBACK_IN_BLOCKS
                        : 0);
            break;
         case REG_A6XX_TPL1_DBG_ECO_CNTL1:
            value = (value & ~A6XX_TPL1_DBG_ECO_CNTL1_TP_UBWC_FLAG_HINT) |
                    (phys_dev->info->props.enable_tp_ubwc_flag_hint
                        ? A6XX_TPL1_DBG_ECO_CNTL1_TP_UBWC_FLAG_HINT
                        : 0);
            break;
         case REG_A6XX_SP_CHICKEN_BITS:
            value = (value & ~A6XX_SP_CHICKEN_BITS_EOLM_ENABLE) |
                    (phys_dev->info->props.has_eolm_eogm
                        ? A6XX_SP_CHICKEN_BITS_EOLM_ENABLE
                        : 0);
            break;
         case SP_CHICKEN_BITS_2(A7XX).reg:
            if (phys_dev->info->props.has_independent_icache_miss &&
                dev->instance->drirc.perf.independent_icache_miss)
               value |= A7XX_SP_CHICKEN_BITS_2_INDEPENDENT_ICACHE_MISS;
            break;
      }

      tu_cs_emit_write_reg(cs, magic_reg.reg, value);
   }

   if (dev->physical_device->info->props.has_attachment_shading_rate) {
      tu_cs_emit_regs(cs, GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(CHIP, 0,
                           fd_gras_shading_rate_lut(0)));
      tu_cs_emit_regs(cs, GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(CHIP, 1,
                           fd_gras_shading_rate_lut(1)));
   }

   if (CHIP < A8XX) {
      tu_cs_emit_write_reg(cs, REG_A6XX_SP_NC_MODE_CNTL_2, 0);
   }
   tu_cs_emit_write_reg(cs, REG_A6XX_SP_PERFCTR_SHADER_MASK, 0x3f);
   if (CHIP == A6XX && !cs->device->physical_device->info->props.is_a702)
      tu_cs_emit_regs(cs, TPL1_UNKNOWN_B605(CHIP, .dword = 0x44));
   if (CHIP == A6XX) {
      tu_cs_emit_regs(cs, HLSQ_UNKNOWN_BE00(CHIP, .dword = 0x80));
      tu_cs_emit_regs(cs, HLSQ_UNKNOWN_BE01(CHIP));
   }

   tu_cs_emit_regs(cs, SP_GFX_USIZE(CHIP));
   tu_cs_emit_write_reg(cs, REG_A6XX_TPL1_PS_ROTATION_CNTL, 0);
   if (CHIP == A6XX)
      tu_cs_emit_regs(cs, HLSQ_SHARED_CONSTS(CHIP, .enable = false));
   tu_cs_emit_write_reg(cs, REG_A6XX_SP_UNKNOWN_A9A8, 0);
   tu_cs_emit_regs(cs, A6XX_SP_MODE_CNTL(.constant_demotion_enable = true,
                                            .isammode = ISAMMODE_GL,
                                            .shared_consts_enable = false));

   tu_cs_emit_regs(cs, A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true));
   tu_cs_emit_write_reg(cs, REG_A6XX_RB_MODE_CNTL, 0x00000010);

   tu_cs_emit_regs(cs, GRAS_MODE_CNTL(CHIP, 0x2));

   tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_8818, 0);

   if (CHIP == A6XX) {
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_8819, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881A, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881B, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881C, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881D, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881E, 0);

      tu_cs_emit_regs(cs, RB_UNKNOWN_88F0(CHIP));
   }

   tu_cs_emit_regs(cs, VPC_REPLACE_MODE_CNTL(CHIP, false));
   tu_cs_emit_regs(cs, VPC_ROTATION_CNTL(CHIP));

   tu_cs_emit_regs(cs, VPC_SO_OVERRIDE(CHIP, true));

   tu_cs_emit_write_reg(cs, REG_A6XX_TPL1_PS_SWIZZLE_CNTL, 0);

   tu_cs_emit_regs(cs, GRAS_SC_SCREEN_SCISSOR_CNTL(CHIP));
   if (CHIP == A6XX) {
      tu_cs_emit_regs(cs, GRAS_SU_CONSERVATIVE_RAS_CNTL(CHIP, 0));
      tu_cs_emit_regs(cs, PC_DGEN_SU_CONSERVATIVE_RAS_CNTL(CHIP));

      tu_cs_emit_regs(cs, VPC_UNKNOWN_9210(CHIP));
      tu_cs_emit_regs(cs, VPC_UNKNOWN_9211(CHIP));
   }

   if (CHIP < A8XX) {
      tu_cs_emit_regs(cs, VPC_LB_MODE_CNTL(CHIP));
      tu_cs_emit_regs(cs, PC_CONTEXT_SWITCH_GFX_PREEMPTION_MODE(CHIP));
   }

   tu_cs_emit_regs(cs, TPL1_MODE_CNTL(CHIP, .isammode = ISAMMODE_GL,
                                            .texcoordroundmode = dev->instance->drirc.misc.use_tex_coord_round_nearest_even_mode
                                               ? COORD_ROUND_NEAREST_EVEN
                                               : COORD_TRUNCATE,
                                            .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
                                            .destdatatypeoverride = true,
                                            .clamp_disable = true));
   tu_cs_emit_regs(cs, SP_REG_PROG_ID_3(CHIP, .dword = 0xfc));

   tu_cs_emit_write_reg(cs, REG_A6XX_VFD_RENDER_MODE, 0x00000000);

   tu_cs_emit_regs(cs, A6XX_RB_ALPHA_TEST_CNTL()); /* always disable alpha test */
   if (CHIP >= A8XX) {
      tu_cs_emit_regs(cs, SP_ALPHA_TEST_CNTL(CHIP));
      tu_cs_emit_regs(cs, SP_PS_HYSTERESIS(CHIP, .dword = 0x00000c00));
      tu_cs_emit_regs(cs, SP_VS_HYSTERESIS(CHIP, .dword = 0x00000400));
   }

   tu_cs_emit_regs(cs, A6XX_TPL1_GFX_BORDER_COLOR_BASE(.qword = dev->global_bo->iova + gb_offset(bcolor_builtin)));
   tu_cs_emit_regs(cs, A6XX_TPL1_CS_BORDER_COLOR_BASE(.qword = dev->global_bo->iova + gb_offset(bcolor_builtin)));

   /* BR-only registers */
   /* non-ctx regs programmed by KMD (and blocked from UMD) on gen8+ */
   if (CHIP < A8XX) {
      if (CHIP == A7XX)
         tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                              CP_COND_REG_EXEC_0_BR);
      if (CHIP == A7XX) {
         tu_cs_emit_regs(cs, RB_UNKNOWN_8E09(CHIP, 0x7));
         tu_cond_exec_end(cs);
      }
   }

   if (CHIP == A7XX) {
      tu_cs_emit_regs(cs, TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 0, 0),
                      TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 1, 0x3fe05ff4),
                      TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 2, 0x3fa0ebee),
                      TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 3, 0x3f5193ed),
                      TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 4, 0x3f0243f0), );
   }

   if (CHIP >= A7XX) {
      /* Blob sets these two per draw. */
      tu_cs_emit_regs(cs, PC_HS_BUFFER_SIZE(CHIP, TU_TESS<CHIP>::PARAM_SIZE));
      /* Blob adds a bit more space ({0x10, 0x20, 0x30, 0x40} bytes)
       * but the meaning of this additional space is not known,
       * so we play safe and don't add it.
       */
      tu_cs_emit_regs(cs, PC_TF_BUFFER_SIZE(CHIP, TU_TESS<CHIP>::FACTOR_SIZE));
   }

   /* There is an optimization to skip executing draw states for draws with no
    * instances. Instead of simply skipping the draw, internally the firmware
    * sets a bit in PC_DRAW_INITIATOR that seemingly skips the draw. However
    * there is a hardware bug where this bit does not always cause the FS
    * early preamble to be skipped. Because the draw states were skipped,
    * SP_PS_CNTL_0, SP_PS_BASE and so on are never updated and a
    * random FS preamble from the last draw is executed. If the last visible
    * draw is from the same submit, it shouldn't be a problem because we just
    * re-execute the same preamble and preambles don't have side effects, but
    * if it's from another process then we could execute a garbage preamble
    * leading to hangs and faults. To make sure this doesn't happen, we reset
    * SP_PS_CNTL_0 here, making sure that the EARLYPREAMBLE bit isn't set
    * so any leftover early preamble doesn't get executed. Other stages don't
    * seem to be affected.
    */
   if (phys_dev->info->props.has_early_preamble) {
      tu_cs_emit_regs(cs, A6XX_SP_PS_CNTL_0());
   }

   /* Workaround for draw state with constlen not being applied for
    * zero-instance draw calls. See IR3_CONST_ALLOC_DRIVER_PARAMS allocation
    * for more info.
    */
   tu_cs_emit_regs(cs, SP_VS_CONST_CONFIG(CHIP,
      .constlen = 8,
      .enabled = true,
   ));
}

/* Emit the bin restore preamble, which runs in between bins when L1
 * preemption with skipsaverestore happens and we switch back to this context.
 * We need to restore static registers normally programmed at cmdbuf start
 * which weren't saved, and we need to program the CCU state which is normally
 * programmed before rendering the bins and isn't saved/restored by the CP
 * because it is always the same for GMEM render passes.
 */
template <chip CHIP>
static void
tu_emit_bin_preamble(struct tu_device *dev, struct tu_cs *cs, bool bv,
                     bool hybrid_z = false)
{
   tu6_init_static_regs<CHIP>(dev, cs);

   enum tu_cmd_ccu_state ccu_state =
      hybrid_z ? TU_CMD_CCU_HYBRID_Z : TU_CMD_CCU_GMEM;

   if (!bv)
      emit_rb_ccu_cntl<CHIP>(cs, dev, ccu_state);
   emit_vpc_attr_buf<CHIP>(cs, dev, ccu_state);

   if (CHIP >= A7XX && !bv) {
      tu7_emit_tile_render_begin_regs<CHIP>(cs, hybrid_z);
   }

   if (CHIP == A6XX) {
      cs->mem_to_reg(A6XX_VSC_CHANNEL_VISIBILITY_REG(0),
                     dev->global_bo->iova + gb_offset(vsc_state),
                     { .cnt = 32 });
   }
}

VkResult
tu_init_bin_preamble(struct tu_device *device)
{
   struct tu_cs preamble_cs;
   VkResult result = tu_cs_begin_sub_stream(&device->sub_cs, 256, &preamble_cs);
   if (result != VK_SUCCESS)
      return vk_startup_errorf(device->instance, result, "bin restore");

   TU_CALLX(device, tu_emit_bin_preamble)(device, &preamble_cs, false, false);

   device->bin_preamble_entry = tu_cs_end_sub_stream(&device->sub_cs, &preamble_cs);

   if (device->physical_device->info->props.has_bv) {
      result = tu_cs_begin_sub_stream(&device->sub_cs, 256, &preamble_cs);
      if (result != VK_SUCCESS)
         return vk_startup_errorf(device->instance, result, "bin restore");

      TU_CALLX(device, tu_emit_bin_preamble)(device, &preamble_cs, true, false);

      device->bin_preamble_bv_entry = tu_cs_end_sub_stream(&device->sub_cs, &preamble_cs);
   }

   if (device->physical_device->usable_gmem_size_hybrid_z > 0) {
      result = tu_cs_begin_sub_stream(&device->sub_cs, 256, &preamble_cs);
      if (result != VK_SUCCESS)
         return vk_startup_errorf(device->instance, result, "hybrid-z bin restore");

      TU_CALLX(device, tu_emit_bin_preamble)(device, &preamble_cs, false, true);

      device->bin_preamble_hybrid_z_entry = tu_cs_end_sub_stream(&device->sub_cs, &preamble_cs);
   }

   uint32_t switch_away_size = device->autotune->get_switch_away_amble_size();
   if (switch_away_size > 0) {
      result = tu_cs_begin_sub_stream(&device->sub_cs, switch_away_size, &preamble_cs);
      if (result != VK_SUCCESS)
         return vk_startup_errorf(device->instance, result, "switch away amble");

      device->autotune->emit_switch_away_amble(&preamble_cs);
      device->switch_away_amble_entry = tu_cs_end_sub_stream(&device->sub_cs, &preamble_cs);
   }

   uint32_t switch_back_size = device->autotune->get_switch_back_amble_size();
   if (switch_back_size > 0) {
      result = tu_cs_begin_sub_stream(&device->sub_cs, switch_back_size, &preamble_cs);
      if (result != VK_SUCCESS)
         return vk_startup_errorf(device->instance, result, "switch back amble");

      device->autotune->emit_switch_back_amble(&preamble_cs);
      device->switch_back_amble_entry = tu_cs_end_sub_stream(&device->sub_cs, &preamble_cs);
   }

   device->autotune->init_reset_rp_hash_draw_state();

   return VK_SUCCESS;
}

template <chip CHIP>
void
tu_init_hw_rp(struct tu_cs *cs)
{
   if (CHIP >= A7XX) {
      tu_cs_emit_regs(cs, VPC_MESH_CNTL(CHIP));
      tu_cs_emit_regs(cs, RB_A2D_DEST_BUFFER_ARRAY_PITCH(CHIP));
   }
}
TU_GENX(tu_init_hw_rp);

template <chip CHIP>
static void
tu_init_hw(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   struct tu_device *dev = cmd->device;
   const struct tu_physical_device *phys_dev = dev->physical_device;

   if (CHIP == A6XX) {
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
   } else {
      tu7_thread_control(cs, CP_SET_THREAD_BOTH);

      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_COLOR);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_DEPTH);
      tu_emit_event_write<CHIP>(cmd, cs, FD_LRZ_INVALIDATE);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
      tu_cs_emit_wfi(cs);
   }

   tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true,
         .hs_state = true,
         .ds_state = true,
         .gs_state = true,
         .fs_state = true,
         .cs_state = true,
         .cs_uav = true,
         .gfx_uav = true,
         .cs_shared_const = true,
         .gfx_shared_const = true,
         .cs_bindless = CHIP == A6XX ? 0x1f : 0xff,
         .gfx_bindless = CHIP == A6XX ? 0x1f : 0xff,));
   if (CHIP >= A8XX)
      tu_emit_bindless_invalidate<CHIP>(cs, true, true);

   tu_cs_emit_wfi(cs);

   if (dev->dbg_cmdbuf_stomp_cs) {
      tu_cs_emit_call(cs, dev->dbg_cmdbuf_stomp_cs);
   }

   cmd->state.cache.pending_flush_bits &=
      ~(TU_CMD_FLAG_WAIT_FOR_IDLE | TU_CMD_FLAG_CACHE_INVALIDATE);

   tu6_init_static_regs<CHIP>(cmd->device, cs);
   tu_init_hw_rp<CHIP>(cs);

   emit_rb_ccu_cntl<CHIP>(cs, cmd->device, TU_CMD_CCU_SYSMEM);
   emit_vpc_attr_buf<CHIP>(cs, cmd->device, TU_CMD_CCU_SYSMEM);
   cmd->state.ccu_state = TU_CMD_CCU_SYSMEM;

   tu_disable_draw_states(cmd, cs);

   if (FD_QUIRK(phys_dev->info, QCTDD09112208_cmdbuf_start_cs)) {
      tu_cs_reserve(cs, 3 + 4);
      tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 2);
      tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                     CP_COND_REG_EXEC_0_BR | CP_COND_REG_EXEC_0_LPAC);
      tu_cs_emit(cs, RENDER_MODE_CP_COND_REG_EXEC_1_DWORDS(4));
      tu_cs_emit_ib(cs, &dev->cmdbuf_QCTDD09112208_cmdbuf_start_cs_entry);
   }

   if (CHIP >= A7XX) {
      if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
         tu_cs_set_writeable(cs, true);

      /* This sets the amount BV is allowed to be ahead of BR when we do
       * BV_WAIT_FOR_BR. By setting it based on the vis stream count we
       * prevent write-after-read races with the vis stream.
       */
      tu_cs_emit_pkt7(cs, CP_BV_BR_COUNT_OPS, 2);
      tu_cs_emit(cs, CP_BV_BR_COUNT_OPS_0_OP(PIPE_SET_BR_OFFSET));

      struct tu_vis_stream_patchpoint *patchpoint =
         &cmd->vis_stream_count_patchpoint;
      patchpoint->data = cs->cur;
      patchpoint->iova = tu_cs_get_cur_iova(cs);
      tu_cs_emit(cs, 1);

      if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
         tu_cs_set_writeable(cs, false);

      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }

   bool track_preempt_latency = dev->autotune->emit_preempt_latency_tracking_setup(cmd, cs);

   tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
   tu_cs_emit_qw(cs, cmd->device->bin_preamble_entry.bo->iova +
                     cmd->device->bin_preamble_entry.offset);
   tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(cmd->device->bin_preamble_entry.size /
                                        sizeof(uint32_t)) |
                  CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));

   if (phys_dev->info->props.has_bv) {
      tu7_thread_control(cs, CP_SET_THREAD_BV);

      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, cmd->device->bin_preamble_bv_entry.bo->iova +
                        cmd->device->bin_preamble_bv_entry.offset);
      tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(cmd->device->bin_preamble_bv_entry.size /
                                           sizeof(uint32_t)) |
                     CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));
   }

   if (CHIP >= A7XX) {
      tu7_thread_control(cs, CP_SET_THREAD_BOTH);

      tu7_set_pred_mask(cs, (1u << TU_PREDICATE_VTX_STATS_RUNNING) |
                            (1u << TU_PREDICATE_VTX_STATS_NOT_RUNNING),
                            (1u << TU_PREDICATE_VTX_STATS_NOT_RUNNING));
   }

   if (dev->switch_back_amble_entry.size > 0 && track_preempt_latency) {
      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, dev->switch_back_amble_entry.bo->iova + dev->switch_back_amble_entry.offset);
      tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(dev->switch_back_amble_entry.size / sizeof(uint32_t)) |
                        CP_SET_AMBLE_2_TYPE(PREAMBLE_AMBLE_TYPE));
   } else {
      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, 0);
      tu_cs_emit(cs, CP_SET_AMBLE_2_TYPE(PREAMBLE_AMBLE_TYPE));
   }
   
   if (dev->switch_away_amble_entry.size > 0 && track_preempt_latency) {
      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, dev->switch_away_amble_entry.bo->iova + dev->switch_away_amble_entry.offset);
      tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(dev->switch_away_amble_entry.size / sizeof(uint32_t)) |
                        CP_SET_AMBLE_2_TYPE(POSTAMBLE_AMBLE_TYPE));
   } else {
      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, 0);
      tu_cs_emit(cs, CP_SET_AMBLE_2_TYPE(POSTAMBLE_AMBLE_TYPE));
   }

   if (CHIP >= A7XX) {
      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }

   tu_cs_sanity_check(cs);
}

bool
tu_enable_fdm_offset(struct tu_cmd_buffer *cmd)
{
   if (!cmd->state.pass)
      return false;

   if (!cmd->state.pass->has_fdm)
      return false;

   unsigned fdm_a = cmd->state.pass->fragment_density_map.attachment;
   if (fdm_a == VK_ATTACHMENT_UNUSED)
      return TU_DEBUG(FDM_OFFSET);

   const struct tu_image_view *fdm = cmd->state.attachments[fdm_a];
   return fdm->image->vk.create_flags &
      VK_IMAGE_CREATE_FRAGMENT_DENSITY_MAP_OFFSET_BIT_EXT;
}

template <chip CHIP>
static void
update_vsc_pipe(struct tu_cmd_buffer *cmd,
                struct tu_cs *cs,
                uint32_t num_vsc_pipes)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);

   tu_cs_emit_regs(cs,
                   VSC_BIN_SIZE(CHIP, .binw = tiling->tile0.width,
                                     .binh = tiling->tile0.height));

   tu_cs_emit_regs(cs,
                   A6XX_VSC_EXPANDED_BIN_CNTL(.nx = vsc->tile_count.width,
                                              .ny = vsc->tile_count.height));

   tu_cs_emit_pkt4(cs, REG_A6XX_VSC_PIPE_CONFIG_REG(0), num_vsc_pipes);
   tu_cs_emit_array(cs, vsc->pipe_config, num_vsc_pipes);

   tu_cs_emit_regs(cs,
                   A6XX_VSC_PIPE_DATA_PRIM_STRIDE(cmd->vsc_prim_strm_pitch),
                   A6XX_VSC_PIPE_DATA_PRIM_LENGTH(cmd->vsc_prim_strm_pitch - VSC_PAD));

   tu_cs_emit_regs(cs,
                   A6XX_VSC_PIPE_DATA_DRAW_STRIDE(cmd->vsc_draw_strm_pitch),
                   A6XX_VSC_PIPE_DATA_DRAW_LENGTH(cmd->vsc_draw_strm_pitch - VSC_PAD));

   if (CHIP >= A7XX)
      tu_cs_emit_regs(cs, VSC_UNKNOWN_0D08(CHIP, 0));
}

static void
emit_vsc_overflow_test(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);
   const uint32_t used_pipe_count =
      vsc->pipe_count.width * vsc->pipe_count.height;

   for (int i = 0; i < used_pipe_count; i++) {
      cs->cond_write(tu_gpuva(global_iova(cmd, vsc_draw_overflow)),
                     A6XX_VSC_PIPE_DATA_DRAW_SIZE_REG(i), {
                        .function = WRITE_GE,
                        .ref = cmd->vsc_draw_strm_pitch - VSC_PAD,
                        .write_data = cmd->vsc_draw_strm_pitch,
                      });

      cs->cond_write(tu_gpuva(global_iova(cmd, vsc_prim_overflow)),
                     A6XX_VSC_PIPE_DATA_PRIM_SIZE_REG(i), {
                        .function = WRITE_GE,
                        .ref = cmd->vsc_prim_strm_pitch - VSC_PAD,
                        .write_data = cmd->vsc_prim_strm_pitch,
                      });
   }

   tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

template <chip CHIP>
static void
tu6_emit_binning_pass(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                      const VkOffset2D *fdm_offsets, bool use_cb,
                      tu_autotune::rp_ctx_t rp_ctx)
{
   struct tu_physical_device *phys_dev = cmd->device->physical_device;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_tiling_config *tiling = cmd->state.tiling;

   cmd->device->autotune->begin_binning(cs, rp_ctx);

   /* If this command buffer may be executed multiple times, then
    * viewports/scissor states may have been changed by previous executions
    * and we need to reset them before executing the binning IB. With FDM
    * offset the viewport also needs to be transformed during the binning
    * phase.
    */
   if ((!(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) ||
        fdm_offsets) && cmd->state.pass->has_fdm) {
      unsigned num_views = tu_fdm_num_layers(cmd);
      struct tu_tile_config dummy_config = {};
      VkRect2D bins[num_views];
      VkOffset2D frag_offsets[num_views];
      for (unsigned i = 0; i < num_views; i++) {
         dummy_config.frag_areas[i] = (VkExtent2D) { 1, 1 };
         frag_offsets[i] = (VkOffset2D) { 0, 0 };
         if (fdm_offsets && !cmd->state.rp.shared_viewport) {
            /* We need to shift over the viewport and scissor during the
             * binning pass to match the shift applied when rendering. The way
             * to do this is to make the per-view bin start negative. In the
             * actual rendering pass, the per-view bin start is shifted in a
             * negative direction but the first bin is clipped so that the bin
             * start is never negative, but we need to do this to avoid
             * clipping the user scissor to a non-zero common bin start. We
             * skip patching load/store below in order to avoid patching loads
             * and stores to a crazy negative-offset bin. The parts of the
             * framebuffer left or above the origin correspond to the
             * non-visible parts of the left or top bins that will be
             * discarded. The framebuffer still needs to extend to the
             * original bottom and right, to avoid incorrectly clipping the
             * user scissor, so we need to add to the width and height to
             * compensate.
             */
            VkOffset2D bin_offset = tu_bin_offset(fdm_offsets[i], tiling);
            bins[i] = {
               { -bin_offset.x, -bin_offset.y },
               { fb->width + bin_offset.x, fb->height + bin_offset.y },
            };
         } else {
            bins[i] = { { 0, 0 }, { fb->width, fb->height } };
         }
      }

      util_dynarray_foreach (&cmd->fdm_bin_patchpoints,
                             struct tu_fdm_bin_patchpoint, patch) {
         if (patch->flags & TU_FDM_SKIP_BINNING)
            continue;
         tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + patch->size);
         tu_cs_emit_qw(cs, patch->iova);
         patch->apply(cmd, cs, patch->data, (VkOffset2D) {0, 0}, frag_offsets,
                      num_views, &dummy_config, bins, true);
      }

      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   }

   uint32_t width = fb->width + (fdm_offsets ? tiling->tile0.width : 0);
   uint32_t height = fb->height + (fdm_offsets ? tiling->tile0.height : 0);

   tu6_emit_window_scissor<CHIP>(cs, 0, 0, width - 1, height - 1);

   tu_set_render_mode<CHIP>(cs, {RM6_BIN_VISIBILITY});

   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, 0x1);

   tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   tu_cs_emit(cs, 0x1);

   tu_cs_emit_wfi(cs);

   tu_cs_emit_regs(cs,
                   A6XX_VFD_RENDER_MODE(.render_mode = BINNING_PASS));

   update_vsc_pipe<CHIP>(cmd, cs, phys_dev->info->num_vsc_pipes);

   tu_emit_event_write<CHIP>(cmd, cs, FD_VSC_BINNING_START);

   tu_cs_emit_regs(cs,
                   A6XX_RB_WINDOW_OFFSET(.x = 0, .y = 0));

   tu_cs_emit_regs(cs,
                   A6XX_TPL1_WINDOW_OFFSET(.x = 0, .y = 0));

   if (use_cb)
      trace_start_concurrent_binning_ib(&cmd->trace, cs, cmd);
   else
      trace_start_binning_ib(&cmd->trace, cs, cmd);

   /* emit IB to binning drawcmds: */
   tu_cs_emit_call(cs, &cmd->draw_cs);

   tu_clone_trace_range<CHIP>(cmd, cs, &cmd->trace, cmd->trace_renderpass_start, u_trace_end_iterator(&cmd->rp_trace));

   if (use_cb)
      trace_end_concurrent_binning_ib(&cmd->trace, cs);
   else
      trace_end_binning_ib(&cmd->trace, cs);

   /* switching from binning pass to GMEM pass will cause a switch from
    * PROGRAM_BINNING to PROGRAM, which invalidates const state (XS_CONST states)
    * so make sure these states are re-emitted
    * (eventually these states shouldn't exist at all with shader prologue)
    * only VS and GS are invalidated, as FS isn't emitted in binning pass,
    * and we don't use HW binning when tesselation is used
    */
   tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                  CP_SET_DRAW_STATE__0_DISABLE |
                  CP_SET_DRAW_STATE__0_GROUP_ID(TU_DRAW_STATE_CONST));
   tu_cs_emit(cs, CP_SET_DRAW_STATE__1_ADDR_LO(0));
   tu_cs_emit(cs, CP_SET_DRAW_STATE__2_ADDR_HI(0));

   if (cmd->fdm_bin_patchpoints.size != 0) {
      /* TU_DYNAMIC_STATE_RAST has CP_COND_REG_EXEC_0_BINNING when pipeline supports FDM */
      tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
      tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                        CP_SET_DRAW_STATE__0_DISABLE |
                        CP_SET_DRAW_STATE__0_GROUP_ID(TU_DRAW_STATE_DYNAMIC + TU_DYNAMIC_STATE_RAST));
      tu_cs_emit(cs, CP_SET_DRAW_STATE__1_ADDR_LO(0));
      tu_cs_emit(cs, CP_SET_DRAW_STATE__2_ADDR_HI(0));
   }

   tu_emit_event_write<CHIP>(cmd, cs, FD_VSC_BINNING_END);

   /* This flush is probably required because the VSC, which produces the
    * visibility stream, is a client of UCHE, whereas the CP needs to read the
    * visibility stream (without caching) to do draw skipping. The
    * WFI+WAIT_FOR_ME combination guarantees that the binning commands
    * submitted are finished before reading the VSC regs (in
    * emit_vsc_overflow_test) or the VSC_DATA buffer directly (implicitly as
    * part of draws).
    */
   tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_CLEAN);

   tu_cs_emit_wfi(cs);

   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

   emit_vsc_overflow_test(cmd, cs);

   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, 0x0);

   tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   tu_cs_emit(cs, 0x0);

   cmd->device->autotune->end_binning(cs, rp_ctx);
}

template <chip CHIP>
static struct tu_draw_state
tu_emit_input_attachments(struct tu_cmd_buffer *cmd,
                          const struct tu_subpass *subpass,
                          bool gmem)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   uint32_t layers = MAX2(cmd->state.framebuffer->layers,
                          cmd->state.pass->num_views);

   /* note: we can probably emit input attachments just once for the whole
    * renderpass, this would avoid emitting both sysmem/gmem versions
    *
    * emit two texture descriptors for each input, as a workaround for
    * d24s8/d32s8, which can be sampled as both float (depth) and integer (stencil)
    * tu_shader lowers uint input attachment loads to use the 2nd descriptor
    * in the pair
    * TODO: a smarter workaround
    */

   bool emit_fb_read =
      (cmd->device->vk.enabled_extensions.EXT_blend_operation_advanced ||
       cmd->device->vk.enabled_extensions.EXT_shader_tile_image) &&
      subpass->color_count > 0;
   bool emit_tile_ds =
      !subpass->input_count &&
      cmd->device->vk.enabled_extensions.EXT_shader_tile_image &&
      subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED;
   if (!subpass->input_count && !emit_fb_read && !emit_tile_ds)
      return (struct tu_draw_state) {};

   uint32_t tex_slots = MAX2(subpass->input_count, emit_tile_ds ? 1u : 0u) * 2;
   if (emit_fb_read) {
      assert(subpass->input_count * 2 <= TU_FB_READ_TEX_BASE);
      uint32_t max_remapped_rt = 0;
      for (unsigned i = 0; i < subpass->color_count; i++) {
         unsigned remapped = cmd->vk.dynamic_graphics_state.cal.color_map[i];
         if (remapped != MESA_VK_ATTACHMENT_UNUSED && remapped < MAX_RTS)
            max_remapped_rt = MAX2(max_remapped_rt, remapped + 1);
      }
      tex_slots = MAX2(tex_slots, TU_FB_READ_TEX_BASE + max_remapped_rt);
   }

   struct tu_cs_memory texture;
   VkResult result = tu_cs_alloc(&cmd->sub_cs, tex_slots,
                                 FDL6_TEX_CONST_DWORDS, &texture);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct tu_draw_state) {};
   }

   uint32_t ds_slots = emit_tile_ds ? 2u : subpass->input_count * 2;
   for (unsigned i = 0; i < ds_slots; i++) {
      uint32_t a = emit_tile_ds ? subpass->depth_stencil_attachment.attachment
                                : subpass->input_attachments[i / 2].attachment;
      bool patch_gmem = emit_tile_ds || subpass->input_attachments[i / 2].patch_input_gmem;
      if (a == VK_ATTACHMENT_UNUSED)
         continue;

      const struct tu_image_view *iview = cmd->state.attachments[a];
      const struct tu_render_pass_attachment *att =
         &cmd->state.pass->attachments[a];
      uint32_t dst[FDL6_TEX_CONST_DWORDS];
      uint32_t gmem_offset = tu_attachment_gmem_offset(cmd, att, 0);
      uint32_t cpp = att->cpp;

      memcpy(dst, iview->view.descriptor, FDL6_TEX_CONST_DWORDS * 4);

      /* Cube descriptors require a different sampling instruction in shader,
       * however we don't know whether image is a cube or not until the start
       * of a renderpass. We have to patch the descriptor to make it compatible
       * with how it is sampled in shader.
       */
      enum a6xx_tex_type tex_type = tu_desc_get_type<CHIP>(dst);
      if (tex_type == A6XX_TEX_CUBE) {
         tu_desc_set_type<CHIP>(dst, A6XX_TEX_2D);

         uint32_t depth = tu_desc_get_depth<CHIP>(dst);
         tu_desc_set_depth<CHIP>(dst, depth * 6);
      }

      if (i % 2 == 1 && att->format == VK_FORMAT_D24_UNORM_S8_UINT) {
         /* note this works because spec says fb and input attachments
          * must use identity swizzle
          *
          * Also we clear swap to WZYX.  This is because the view might have
          * picked XYZW to work better with border colors.
          */
         tu_desc_set_swap<CHIP>(dst, WZYX);
         if (!cmd->device->physical_device->info->props.has_z24uint_s8uint) {
            tu_desc_set_format<CHIP>(dst, FMT6_8_8_8_8_UINT);
            tu_desc_set_swiz<CHIP>(dst, tu_swiz(W, 0, 0, 1));
         } else {
            tu_desc_set_format<CHIP>(dst, FMT6_Z24_UINT_S8_UINT);
            tu_desc_set_swiz<CHIP>(dst, tu_swiz(Y, 0, 0, 1));
         }
      }

      if (i % 2 == 1 && att->format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         const struct fdl6_view *stencil_fdl_view = tu_image_view_fdl_view(iview, true);

         tu_desc_set_format<CHIP>(dst, FMT6_8_UINT);
         tu_desc_set_min_line_offset<CHIP>(dst, 0);
         tu_desc_set_tex_line_offset<CHIP>(dst, stencil_fdl_view->pitch);
         tu_desc_set_addr<CHIP>(dst, stencil_fdl_view->base_addr);
         tu_desc_set_array_slice_offset<CHIP>(dst, 0);
         tu_desc_set_ubwc<CHIP>(dst, 0);

         cpp = att->samples;
         gmem_offset = att->gmem_offset_stencil[cmd->state.gmem_layout];
      }

      if (!gmem || !patch_gmem ||
          /* Skip GMEM patching when tiling is impossible as we may get
           * assertion failures from register packing below.
           */
          !tiling->possible) {
         memcpy(&texture.map[i * FDL6_TEX_CONST_DWORDS], dst, sizeof(dst));
         continue;
      }

      /* patched for gmem */
      tu_desc_set_tile_mode<CHIP>(dst, TILE6_2);

      if (!iview->view.is_mutable)
         tu_desc_set_swap<CHIP>(dst, WZYX);

      /* If FDM offset is used, the last row and column extend beyond the
       * framebuffer but are shifted over when storing. Expand the width and
       * height to account for that.
       */
      if (tu_enable_fdm_offset(cmd)) {
         uint32_t width, height;

         tu_desc_get_dim<CHIP>(dst, &width, &height);
         width += cmd->state.tiling->tile0.width;
         height += cmd->state.tiling->tile0.height;
         tu_desc_set_dim<CHIP>(dst, width, height);
      }

      tu_desc_set_type<CHIP>(dst, A6XX_TEX_2D);
      tu_desc_set_min_line_offset<CHIP>(dst, 0);
      tu_desc_set_tex_line_offset<CHIP>(dst, tiling->tile0.width * cpp);
      tu_desc_set_ubwc<CHIP>(dst, 0);
      /* Note: it seems the HW implicitly calculates the array pitch, except
       * when rendering to sysmem (i.e. in a custom resolve subpass). We only
       * guarantee the pitch is valid when there is more than 1 layer, so skip
       * emitting it otherwise to avoid asserts.
       */
      if (layers > 1) {
         uint32_t array_pitch = tiling->tile0.width * tiling->tile0.height * cpp;
         tu_desc_set_array_slice_offset<CHIP>(dst, array_pitch);
      } else {
         tu_desc_set_array_slice_offset<CHIP>(dst, 0);
      }

      uint64_t va = gmem_offset;
      if (CHIP < A8XX) {
         /* For gen8, address is simply gmem_offset if tile_mode is gmem
         * tiling (TILE6_2)
         */
         va += cmd->device->physical_device->gmem_base;
      }

      tu_desc_set_addr<CHIP>(dst, va);

      memcpy(&texture.map[i * FDL6_TEX_CONST_DWORDS], dst, sizeof(dst));
   }

   if (emit_fb_read) {
      for (unsigned i = 0; i < subpass->color_count; i++) {
         uint32_t a = subpass->color_attachments[i].attachment;
         unsigned remapped = cmd->vk.dynamic_graphics_state.cal.color_map[i];
         if (a == VK_ATTACHMENT_UNUSED ||
             remapped == MESA_VK_ATTACHMENT_UNUSED ||
             remapped >= MAX_RTS)
            continue;

         const struct tu_image_view *iview = cmd->state.attachments[a];
         const struct tu_render_pass_attachment *att =
            &cmd->state.pass->attachments[a];
         uint32_t dst[FDL6_TEX_CONST_DWORDS];
         memcpy(dst, iview->view.descriptor, FDL6_TEX_CONST_DWORDS * 4);

         enum a6xx_tex_type tex_type = tu_desc_get_type<CHIP>(dst);
         if (tex_type == A6XX_TEX_CUBE) {
            tu_desc_set_type<CHIP>(dst, A6XX_TEX_2D);
            uint32_t depth = tu_desc_get_depth<CHIP>(dst);
            tu_desc_set_depth<CHIP>(dst, depth * 6);
         }

         if (gmem && att->gmem && tiling->possible) {
            uint32_t gmem_offset = tu_attachment_gmem_offset(cmd, att, 0);
            tu_desc_set_tile_mode<CHIP>(dst, TILE6_2);
            if (!iview->view.is_mutable)
               tu_desc_set_swap<CHIP>(dst, WZYX);
            if (tu_enable_fdm_offset(cmd)) {
               uint32_t width, height;
               tu_desc_get_dim<CHIP>(dst, &width, &height);
               width += cmd->state.tiling->tile0.width;
               height += cmd->state.tiling->tile0.height;
               tu_desc_set_dim<CHIP>(dst, width, height);
            }
            tu_desc_set_type<CHIP>(dst, A6XX_TEX_2D);
            tu_desc_set_min_line_offset<CHIP>(dst, 0);
            tu_desc_set_tex_line_offset<CHIP>(dst, tiling->tile0.width * att->cpp);
            tu_desc_set_ubwc<CHIP>(dst, 0);
            if (layers > 1) {
               uint32_t array_pitch = tiling->tile0.width * tiling->tile0.height * att->cpp;
               tu_desc_set_array_slice_offset<CHIP>(dst, array_pitch);
            } else {
               tu_desc_set_array_slice_offset<CHIP>(dst, 0);
            }
            uint64_t va = gmem_offset;
            if (CHIP < A8XX)
               va += cmd->device->physical_device->gmem_base;
            tu_desc_set_addr<CHIP>(dst, va);
         }

         memcpy(&texture.map[(TU_FB_READ_TEX_BASE + remapped) * FDL6_TEX_CONST_DWORDS],
                dst, sizeof(dst));
      }
   }

   struct tu_cs cs;
   struct tu_draw_state ds = tu_cs_draw_state(&cmd->sub_cs, &cs, 9);

   tu_cs_emit_pkt7(&cs, CP_LOAD_STATE6_FRAG, 3);
   tu_cs_emit(&cs, CP_LOAD_STATE6_0_DST_OFF(0) |
                  CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                  CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                  CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX) |
                  CP_LOAD_STATE6_0_NUM_UNIT(tex_slots));
   tu_cs_emit_qw(&cs, texture.iova);

   tu_cs_emit_regs(&cs, A6XX_SP_PS_TEXMEMOBJ_BASE(.qword = texture.iova));

   tu_cs_emit_regs(&cs, A6XX_SP_PS_TSIZE(tex_slots));

   assert(cs.cur == cs.end); /* validate draw state size */

   return ds;
}

template <chip CHIP>
static void
tu_set_input_attachments(struct tu_cmd_buffer *cmd, const struct tu_subpass *subpass)
{
   struct tu_cs *cs = &cmd->draw_cs;
   struct tu_draw_state sysmem_ds = tu_emit_input_attachments<CHIP>(cmd, subpass, false);

   cmd->state.input_attachments_sysmem = sysmem_ds;
   tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 6);
   tu_cs_emit_draw_state(cs, TU_DRAW_STATE_INPUT_ATTACHMENTS_GMEM,
                         tu_emit_input_attachments<CHIP>(cmd, subpass, true));
   tu_cs_emit_draw_state(cs, TU_DRAW_STATE_INPUT_ATTACHMENTS_SYSMEM, sysmem_ds);
}

static void
tu_trace_start_render_pass(struct tu_cmd_buffer *cmd)
{
   if (!u_trace_enabled(&cmd->device->trace_context))
      return;

   uint32_t load_cpp = 0;
   uint32_t store_cpp = 0;
   uint32_t clear_cpp = 0;
   bool has_depth = false;
   char ubwc[MAX_RTS + 3];
   for (uint32_t i = 0; i < cmd->state.pass->attachment_count; i++) {
      const struct tu_render_pass_attachment *attachment =
         &cmd->state.pass->attachments[i];
      if (attachment->load) {
         load_cpp += attachment->cpp;
      }

      if (attachment->store) {
         store_cpp += attachment->cpp;
      }

      if (attachment->clear_mask) {
         clear_cpp += attachment->cpp;
      }

      has_depth |= vk_format_has_depth(attachment->format);
   }

   uint8_t ubwc_len = 0;
   const struct tu_subpass *subpass = &cmd->state.pass->subpasses[0];
   for (uint32_t i = 0; i < subpass->color_count; i++) {
      uint32_t att = subpass->color_attachments[i].attachment;
      ubwc[ubwc_len++] = att == VK_ATTACHMENT_UNUSED ? '-'
                         : cmd->state.attachments[att]->view.ubwc_enabled
                            ? 'y'
                            : 'n';
   }
   if (subpass->depth_used) {
      const struct tu_image_view *view = cmd->state.attachments[subpass->depth_stencil_attachment.attachment];
      ubwc[ubwc_len++] = '|';
      ubwc[ubwc_len++] = tu_image_view_fdl_view(view, false)->ubwc_enabled ? 'y' : 'n';
   }
   ubwc[ubwc_len] = '\0';

   uint32_t max_samples = 0;
   for (uint32_t i = 0; i < cmd->state.pass->subpass_count; i++) {
      max_samples = MAX2(max_samples, cmd->state.pass->subpasses[i].samples);
   }

   trace_start_render_pass(&cmd->trace, &cmd->cs, cmd, cmd->state.framebuffer,
                           cmd->state.tiling, max_samples, clear_cpp,
                           load_cpp, store_cpp, has_depth, ubwc, cmd->state.pass->has_msrtss,
                           cmd->state.rp.cb_disable_reason ? cmd->state.rp.cb_disable_reason : "");
}

template <chip CHIP>
static void
tu_trace_end_render_pass(struct tu_cmd_buffer *cmd, bool gmem,
                         struct tu_bin_layout_data *bin_info)
{
   if (!u_trace_enabled(&cmd->device->trace_context))
      return;

   uint32_t avg_per_sample_bandwidth =
      cmd->state.rp.drawcall_bandwidth_per_sample_sum /
      MAX2(cmd->state.rp.drawcall_count, 1);

   struct u_trace_address addr = {};
   if (cmd->state.lrz.image_view) {
      struct tu_image *image = cmd->state.lrz.image_view->image;
      addr.offset = image->iova +
                    image->lrz_layout.lrz_fc_offset +
                    offsetof(fd_lrzfc_layout<CHIP>, buffer[0].dir_track);
   }

   int32_t lrz_disabled_at_draw = cmd->state.rp.lrz_disable_reason
                                     ? cmd->state.rp.lrz_disabled_at_draw
                                     : -1;
   int32_t lrz_write_disabled_at_draw =
      cmd->state.rp.lrz_write_disable_reason
         ? cmd->state.rp.lrz_write_disabled_at_draw
         : -1;
   trace_end_render_pass(
      &cmd->trace, &cmd->cs, gmem,
      cmd->state.rp.force_render_mode_reason
         ? cmd->state.rp.force_render_mode_reason
         : "",
      cmd->state.rp.drawcall_count, avg_per_sample_bandwidth,
      cmd->state.lrz.valid,
      cmd->state.rp.lrz_disable_reason ? cmd->state.rp.lrz_disable_reason
                                       : "",
      lrz_disabled_at_draw,
      cmd->state.rp.lrz_write_disable_reason
         ? cmd->state.rp.lrz_write_disable_reason
         : "",
      lrz_write_disabled_at_draw, addr, bin_info);
}

static void
tu_renderpass_begin(struct tu_cmd_buffer *cmd)
{
   if (cmd->state.pass->warn_fdm_force_disabled) {
      trace_warning_fdm_force_disabled(&cmd->trace, &cmd->cs, cmd);
   }

   /* We need to re-emit any draw states that are patched in order for them to
    * be correctly added to the per-renderpass patchpoint list, even if they
    * are the same as before.
    */
   if (cmd->state.pass->has_fdm)
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;

   /* We need to re-emit MSAA at the beginning of every renderpass because it
    * isn't part of a draw state that gets automatically re-emitted.
    */
   BITSET_SET(cmd->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
   /* PC_CNTL isn't a part of a draw state and may be changed
    * by blits.
    */
   BITSET_SET(cmd->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   /* PC_RESTART_INDEX is emitted directly into draw_cs and must be re-emitted
    * for each renderpass.
    */
   BITSET_SET(cmd->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_INDEX);

   cmd->state.fdm_enabled = cmd->state.pass->has_fdm;

   cmd->state.fdm_any_subsampled = false;
   cmd->state.fdm_custom_resolve_subsampled = false;

   for (unsigned i = 0; i < cmd->state.framebuffer->attachment_count; i++) {
      const struct tu_image_view *iview = cmd->state.attachments[i];
      if (iview && (iview->image->vk.create_flags &
                    VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT)) {
         cmd->state.fdm_any_subsampled = true;
      }
   }

   if (cmd->state.fdm_any_subsampled) {
      for (unsigned i = 0; i < cmd->state.pass->subpass_count; i++) {
         const struct tu_subpass *subpass = &cmd->state.pass->subpasses[i];
         if (!subpass->custom_resolve)
            continue;

         for (unsigned j = 0; j < subpass->color_count; j++) {
            uint32_t a = subpass->color_attachments[j].attachment;
            if (a == VK_ATTACHMENT_UNUSED)
               continue;
            const tu_image_view *iview = cmd->state.attachments[a];
            if (iview->image->vk.create_flags &
                VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT) {
               cmd->state.fdm_custom_resolve_subsampled = true;
               break;
            }
         }

         uint32_t a = subpass->depth_stencil_attachment.attachment;
         if (a != VK_ATTACHMENT_UNUSED) {
            const tu_image_view *iview = cmd->state.attachments[a];
            if (iview->image->vk.create_flags &
                VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT) {
               cmd->state.fdm_custom_resolve_subsampled = true;
            }
         }

         /* only one subpass can be custom resolve */
         break;
      }
   }

   /* On A830, high-IOVA GRAS_QUALITY_BUFFER_BASE (observed in both 0x12cxxxxxx
    * and >= 0x140000000 ranges) faults in UCHE (PLVL=1). Copy FSR attachments
    * into the early low-IOVA device->fsr_shadow_bo on &cmd->cs before draw_cs
    * executes the render pass.
    */
   cmd->state.fsr_shadow_count = 0;
   if (cmd->device->fsr_shadow_bo && cmd->state.pass && cmd->state.attachments) {
      struct tu_bo *shadow_bo = cmd->device->fsr_shadow_bo;
      uint64_t shadow_off = 0;
      bool emitted_flush = false;
      for (unsigned i = 0; i < cmd->state.pass->subpass_count; i++) {
         const struct tu_subpass *subpass = &cmd->state.pass->subpasses[i];
         if (subpass->fsr_attachment == VK_ATTACHMENT_UNUSED)
            continue;
         const struct tu_image_view *iview =
            cmd->state.attachments[subpass->fsr_attachment];
         if (!iview || !iview->image)
            continue;
         if ((iview->view.base_addr & 3ull) != 0)
            continue;

         bool seen = false;
         for (unsigned k = 0; k < cmd->state.fsr_shadow_count; k++) {
            if (cmd->state.fsr_shadows[k].orig_iova == iview->view.base_addr) {
               seen = true;
               break;
            }
         }
         if (seen || cmd->state.fsr_shadow_count >= ARRAY_SIZE(cmd->state.fsr_shadows))
            continue;

         uint64_t img_end = iview->image->iova + iview->image->total_size;
         uint64_t copy_size = img_end > iview->view.base_addr
                                 ? align64(img_end - iview->view.base_addr, 4)
                                 : 0;
         if (copy_size == 0 || copy_size > UINT32_MAX ||
             shadow_off + copy_size > shadow_bo->size ||
             shadow_bo->iova + shadow_off + copy_size > 0x140000000ull)
            continue;

         if (!emitted_flush) {
            cmd->state.cache.flush_bits |= TU_CMD_FLAG_CACHE_CLEAN |
                                           TU_CMD_FLAG_WAIT_MEM_WRITES |
                                           TU_CMD_FLAG_WAIT_FOR_IDLE |
                                           TU_CMD_FLAG_WAIT_FOR_ME;
            TU_CALLX(cmd->device, tu_emit_cache_flush)(cmd);
            emitted_flush = true;
         }

         uint64_t shadow_iova = shadow_bo->iova + shadow_off;
         tu_cs_emit_pkt7(&cmd->cs, CP_MEMCPY, 5);
         tu_cs_emit(&cmd->cs, copy_size / sizeof(uint32_t));
         tu_cs_emit_qw(&cmd->cs, iview->view.base_addr);
         tu_cs_emit_qw(&cmd->cs, shadow_iova);

         cmd->state.fsr_shadows[cmd->state.fsr_shadow_count].orig_iova =
            iview->view.base_addr;
         cmd->state.fsr_shadows[cmd->state.fsr_shadow_count].shadow_iova =
            shadow_iova;
         cmd->state.fsr_shadow_count++;

         shadow_off = align64(shadow_off + copy_size, 4096);
      }
      if (emitted_flush) {
         tu_cs_emit_pkt7(&cmd->cs, CP_WAIT_MEM_WRITES, 0);
         tu_cs_emit_pkt7(&cmd->cs, CP_WAIT_FOR_ME, 0);
         tu_cs_emit_wfi(&cmd->cs);
      }
   }
}

static inline bool
tu7_cb_disable_reason(bool disable_cb,
                      struct tu_cmd_buffer *cmd,
                      const char *reason)
{
   if (disable_cb && !cmd->state.rp.cb_disable_reason) {
      cmd->state.rp.cb_disable_reason = reason;
   }
   return disable_cb;
}

static bool
tu7_emit_concurrent_binning_start(struct tu_cmd_buffer *cmd,
                                  struct tu_cs *cs,
                                  bool disable_cb)
{
   if (tu7_cb_disable_reason(disable_cb, cmd, "disable_cb") ||
       /* LRZ can only be cleared via fast clear in BV. Disable CB if we can't
        * use it.
        */
       tu7_cb_disable_reason(
          (!cmd->state.lrz.fast_clear && cmd->state.lrz.image_view), cmd,
          "LRZ fast clear disabled") ||
       /* A partially covering flag RAM needs the uncovered blocks cleared by a
        * blit, which can only be emitted in BR. BV would then run against an
        * LRZ buffer whose tail still holds stale depths and over-cull.
        */
       tu7_cb_disable_reason(
          cmd->state.lrz.image_view &&
          !fdl6_lrz_fc_fully_covered(&cmd->state.lrz.image_view->image->lrz_layout),
          cmd, "partial LRZ fast clear") ||
       tu7_cb_disable_reason(!cmd->device->instance->drirc.perf.allow_concurrent_binning, cmd,
                             "globally disabled")) {
     tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
     tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                    CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
     tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, false);
     cmd->state.renderpass_cb_disabled = true;

     tu_add_cb_barrier_info(cmd);

     return false;
  }

  return true;
}

static void
tu7_emit_concurrent_binning(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   assert(!cmd->state.renderpass_cb_disabled);

   tu7_thread_control(cs, CP_SET_THREAD_BOTH);

   /* Increment timestamp to make it unique in subsequent commands */
   tu_cs_emit_pkt7(cs, CP_MODIFY_TIMESTAMP, 1);
   tu_cs_emit(cs, CP_MODIFY_TIMESTAMP_0_ADD(1) |
                  CP_MODIFY_TIMESTAMP_0_OP(MODIFY_TIMESTAMP_ADD_LOCAL));

   /* We initialize the "is concurrent binning enabled?" predicate to true and
    * disable it later if necessary.
    */
   tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, true);

   tu7_thread_control(cs, CP_SET_THREAD_BV);

   /* If there was an overflow in the BR resource table the register will be
    * set to 1 by CP_RESOURCE_LIST. Wait for it to clear here.
    */
   tu7_wait_onchip_val(cs, TU_ONCHIP_CB_RESLIST_OVERFLOW, 0);

   tu_lrz_cb_begin(cmd, cs);
}

template <chip CHIP>
static void
tu7_emit_concurrent_binning_sysmem(struct tu_cmd_buffer *cmd,
                                   struct tu_cs *cs)
{
   /* Why all the complexity?
    * The logic necessary to support concurrent binning running in parallel to
    * sysmem has enough overhead to reduce performance for a workload with
    * high number of renderpasses, so we have to patch out the CB logic if
    * CB cannot run in parallel to this renderpass.
    * It does everything in IB1 because from testing the CB logic hangs in IB2.
    */

   struct tu_cs_patchable_state cb_state = tu_cs_patchable_start(cs, 128);

   /* It seems that for sysmem render passes we have to use BV to clear LRZ
    * before the renderpass. Otherwise the clear doesn't become visible to
    * subsequent draws when LRZ has been flipped an odd number of times.
    * Presumably this works if concurrent binning is disabled, because the
    * blob relies on this, but that requires synchronizing BR and BV
    * unnecessarily, and we want BV to skip ahead across sysmem renderpasses.
    *
    * In the future, we may also support writing LRZ in BV.
    */
   {
      tu7_emit_concurrent_binning(cmd, cs);

      tu_set_render_mode<CHIP>(cs, {RM6_BIN_VISIBILITY});

      tu_lrz_sysmem_begin<CHIP>(cmd, cs);

      tu_lrz_after_bv<CHIP>(cmd, cs);

      tu7_write_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      tu_set_render_mode<CHIP>(cs, {RM7_BIN_VISIBILITY_END});

      tu7_thread_control(cs, CP_SET_THREAD_BR);

      tu7_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      tu_lrz_before_sysmem_br<CHIP>(cmd, cs);
   }
   tu_cs_patchable_end(cs, false, &cb_state);

   struct tu_cs_patchable_state no_cb_state = tu_cs_patchable_start(cs, 64);
   {
      tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
      tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                        CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
      tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, false);
      tu_lrz_sysmem_begin<CHIP>(cmd, cs);
   }
   tu_cs_patchable_end(cs, true, &no_cb_state);

   struct tu_cb_control_point enable_cb_patch = {
      .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
      .patchpoint = cb_state.nop_header,
      .patch_value = cb_state.enable_patch,
      .original_value = cb_state.disable_patch,
   };
   util_dynarray_append(&cmd->cb_control_points, enable_cb_patch);

   struct tu_cb_control_point disable_no_cb_patch = {
      .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
      .patchpoint = no_cb_state.nop_header,
      .patch_value = no_cb_state.disable_patch,
      .original_value = no_cb_state.enable_patch,
   };
   util_dynarray_append(&cmd->cb_control_points, disable_no_cb_patch);
}

template <chip CHIP>
static void
tu6_sysmem_render_begin(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                        tu_autotune::rp_ctx_t rp_ctx)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;

   if (CHIP == A6XX) {
      tu_lrz_sysmem_begin<CHIP>(cmd, cs);
   } else {
      if (tu7_emit_concurrent_binning_start(cmd, cs, cmd->state.rp.has_mesh)) {
         tu7_emit_concurrent_binning_sysmem<CHIP>(cmd, cs);
      } else {
         tu_lrz_sysmem_begin<CHIP>(cmd, cs);
      }
   }

   assert(fb->width > 0 && fb->height > 0);
   tu6_emit_window_scissor<CHIP>(cs, 0, 0, fb->width - 1, fb->height - 1);
   tu6_emit_window_offset<CHIP>(cs, 0, 0);

   tu6_emit_bin_size<CHIP>(cs, 0, 0, {
      .render_mode = RENDERING_PASS,
      .force_lrz_write_dis =
         !cmd->device->physical_device->info->props.has_lrz_feedback,
      .buffers_location = BUFFERS_IN_SYSMEM,
      .lrz_feedback_zmode_mask =
         cmd->device->physical_device->info->props.has_lrz_feedback
            ? LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z
            : LRZ_FEEDBACK_NONE,
   });

   if (CHIP >= A7XX) {
      tu7_emit_sysmem_render_begin_regs<CHIP>(cmd, cs);
   }

   tu_set_render_mode<CHIP>(cs, {RM6_DIRECT_RENDER});

   /* A7XX TODO: blob doesn't use CP_SKIP_IB2_ENABLE_* */
   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0x0);

   tu_emit_cache_flush_ccu<CHIP>(cmd, cs, TU_CMD_CCU_SYSMEM);

   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, 0x1);

   tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   tu_cs_emit(cs, 0x0);

   /* Reset bin scaling. */
   if (cmd->device->physical_device->info->props.has_hw_bin_scaling) {
      tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
      tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP));
   }

   cmd->device->autotune->init_renderpass(rp_ctx, true, 0);
   cmd->device->autotune->begin_renderpass(cmd, cs, rp_ctx);

   tu_cs_sanity_check(cs);
}

template <chip CHIP>
static void
tu6_sysmem_render_end(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                      tu_autotune::rp_ctx_t rp_ctx)
{
   /* Do any resolves of the last subpass. These are handled in the
    * tile_store_cs in the gmem path.
    */
   tu6_emit_sysmem_resolves<CHIP>(cmd, cs, cmd->state.subpass);

   tu_cs_emit_call(cs, &cmd->draw_epilogue_cs);

   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0x0);

   if (cmd->state.fdm_any_subsampled) {
      for (unsigned i = 0; i < cmd->state.pass->attachment_count; i++) {
         if (i != cmd->state.pass->fragment_density_map.attachment &&
             (cmd->state.pass->attachments[i].store ||
              cmd->state.pass->attachments[i].store_stencil) &&
             (cmd->state.attachments[i]->image->vk.create_flags &
              VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT)) {
            /* emit dummy subsampled metadata since we didn't use FDM */
            tu_emit_subsampled_metadata(cmd, &cmd->cs, i,
                                        NULL, NULL, NULL,
                                        cmd->state.framebuffer, NULL);
         }
      }
   }

   tu_lrz_sysmem_end<CHIP>(cmd, cs);

   /* Clear the resource list for any LRZ resources we emitted at the
    * beginning.
    */
   if (CHIP >= A7XX) {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE7_0_EVENT(DUMMY_EVENT) |
                     CP_EVENT_WRITE7_0_CLEAR_RENDER_RESOURCE |
                     CP_EVENT_WRITE7_0_WRITE_DST(EV_DST_ONCHIP) |
                     CP_EVENT_WRITE7_0_WRITE_SRC(EV_WRITE_USER_32B) |
                     CP_EVENT_WRITE7_0_WRITE_ENABLED);
      tu_cs_emit_qw(cs, TU_ONCHIP_CB_RESLIST_OVERFLOW);
      tu_cs_emit(cs, 0); /* value */
   }

   cmd->device->autotune->end_renderpass(cmd, cs, rp_ctx);

   tu_cs_sanity_check(cs);
}

static void
tu7_write_and_wait_onchip_timestamp(struct tu_cs *cs, enum tu_onchip_addr onchip_addr)
{
   tu7_write_onchip_timestamp(cs, onchip_addr);
   tu7_wait_onchip_timestamp(cs, onchip_addr);
}

static bool
tu7_emit_concurrent_binning_gmem(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                                 bool use_hw_binning)
{
   /* xfb queries use data from the binning pass. If they are running outside
    * of a RP then we may have to deal with a mix of GMEM/sysmem renderpasses
    * where the counters increase on different processors. Just disable CB so
    * that everything happens on BR and we don't need difficult merging of BV
    * and BR results. In addition, RBBM primitive counters seem to not work
    * at all with concurrent binning, so disable if they are running before
    * the RP.
    */
   bool disable_cb =
      cmd->state.xfb_query_running_before_rp ||
      cmd->state.rp.has_prim_generated_query_in_rp ||
      cmd->state.rp.has_vtx_stats_query_in_rp ||
      cmd->state.prim_counters_running > 0;

   tu7_cb_disable_reason(disable_cb, cmd,
      "xfb/prim-gen/prim-counters/vtx-stats query is running");
   tu7_cb_disable_reason(!use_hw_binning, cmd, "hw binning disabled");

   if (!tu7_emit_concurrent_binning_start(cmd, cs, disable_cb || !use_hw_binning))
      return false;

   tu7_emit_concurrent_binning(cmd, cs);

   struct tu_cb_control_point cb_enabled_info = {
      .type = TU_CB_CONTROL_TYPE_CB_ENABLED,
   };
   util_dynarray_append(&cmd->cb_control_points, cb_enabled_info);

   /* We want to disable concurrent binning if BV isn't far enough ahead of
    * BR. The core idea is to write a timestamp in BR and BV, and compare the
    * BR and BV timestamps for equality. if BR is fast enough, it will write
    * the timestamp ahead of BV and then when BV compares for equality it will
    * find them equal. BR cannot race too far ahead of BV because it must wait
    * for BV's determination to finish, which we do via another timestamp, so
    * either BV is ahead of BR or the timestamps are equal.
    *
    * We need to communicate the determination from BV to BR so they both
    * agree on whether concurrent binning is enabled or not. The easiest way
    * to do it is via a "when was concurrent binning last disabled" timestamp,
    * because we only have to set it when disabling concurrent binning.
    */

   if (!TU_DEBUG(FORCE_CONCURRENT_BINNING)) {
      tu7_write_and_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      tu7_thread_control(cs, CP_SET_THREAD_BR);
      tu7_write_and_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BR_TIMESTAMP);

      tu7_thread_control(cs, CP_SET_THREAD_BV);

      /* If in a secondary, dynamically disable CB if a vtx stats query is
       * running.
       */
      if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
         tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                                CP_COND_REG_EXEC_0_PRED_BIT(TU_PREDICATE_VTX_STATS_RUNNING));
      }

      const uint32_t bv_cond_dwords = 3 + 4 + 4;
      tu_cs_reserve(cs, 4 + bv_cond_dwords);

      tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 3);
      tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(REG_COMPARE) |
                     CP_COND_REG_EXEC_0_REG0(TU_ONCHIP_CB_BR_TIMESTAMP) |
                     CP_COND_REG_EXEC_0_ONCHIP_MEM);
      tu_cs_emit(cs, REG_COMPARE_CP_COND_REG_EXEC_1_REG1(TU_ONCHIP_CB_BV_TIMESTAMP) |
                     REG_COMPARE_CP_COND_REG_EXEC_1_ONCHIP_MEM);
      tu_cs_emit(cs, bv_cond_dwords);
      if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY)
         tu_cond_exec_end(cs);
      /* if (BR_TIMESTAMP == BV_TIMESTAMP) */ {
         tu7_write_and_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_DISABLED_TIMESTAMP);
         tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, false);
      }
      tu7_write_onchip_timestamp(cs,
                                 TU_ONCHIP_CB_BV_DETERMINATION_FINISHED_TIMESTAMP);

      tu7_thread_control(cs, CP_SET_THREAD_BR);

      tu7_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_DETERMINATION_FINISHED_TIMESTAMP);

      const uint32_t br_cond_dwords = 4;
      tu_cs_reserve(cs, 4 + br_cond_dwords);

      tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 3);
      tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(REG_COMPARE) |
                     CP_COND_REG_EXEC_0_REG0(TU_ONCHIP_CB_BR_TIMESTAMP) |
                     CP_COND_REG_EXEC_0_ONCHIP_MEM);
      tu_cs_emit(cs, REG_COMPARE_CP_COND_REG_EXEC_1_REG1(TU_ONCHIP_CB_BV_DISABLED_TIMESTAMP) |
                     REG_COMPARE_CP_COND_REG_EXEC_1_ONCHIP_MEM);
      tu_cs_emit(cs, br_cond_dwords);
      /* if (BR_TIMESTAMP == BV_DISABLED_TIMESTAMP) */ {
         tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, false);
      }
   }

   /* At this point BV and BR are agreed on whether CB is enabled. If CB is
    * enabled, set the thread to BV for the binning pass, otherwise set BR and
    * disable concurrent binning.
    */
   tu7_thread_control(cs, CP_SET_THREAD_BOTH);

   const uint32_t if_dwords = 5;
   const uint32_t else_dwords = 2;
   tu_cs_reserve(cs, 3 + if_dwords + else_dwords);

   tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 2);
   tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                  CP_COND_REG_EXEC_0_PRED_BIT(TU_PREDICATE_CB_ENABLED) |
                  CP_COND_REG_EXEC_0_SKIP_WAIT_FOR_ME);
   tu_cs_emit(cs, if_dwords);
   /* if (CB is enabled) */ {
      tu7_thread_control(cs, CP_SET_THREAD_BV);

      /* Wait for BR vis stream reads to finish */
      tu_cs_emit_pkt7(cs, CP_BV_BR_COUNT_OPS, 1);
      tu_cs_emit(cs, CP_BV_BR_COUNT_OPS_0_OP(PIPE_BV_WAIT_FOR_BR));

      /* This is the NOP-as-else trick. If CB is disabled, this CP_NOP is
       * skipped and its body (the else) is executed.
       */
      tu_cs_emit_pkt7(cs, CP_NOP, else_dwords);
   } /* else */ {
      tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
      tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                     CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
   }

   return true;
}

template <chip CHIP>
static void
tu6_tile_render_begin(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                      tu_autotune::rp_ctx_t rp_ctx,
                      const VkOffset2D *fdm_offsets)
{
   struct tu_physical_device *phys_dev = cmd->device->physical_device;
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);
   const struct tu_render_pass *pass = cmd->state.pass;
   bool use_binning = use_hw_binning(cmd);
   uint32_t tile_count = vsc->tile_count.width * vsc->tile_count.height;

   cmd->device->autotune->init_renderpass(rp_ctx, false, tile_count);

   /* User flushes should always be executed on BR. */
   tu_emit_cache_flush_ccu<CHIP>(cmd, cs,
      cmd->state.hybrid_z ? TU_CMD_CCU_HYBRID_Z : TU_CMD_CCU_GMEM);

   bool use_cb = false;

   if (CHIP >= A7XX) {
      if (cmd->state.hybrid_z && cmd->device->bin_preamble_hybrid_z_entry.bo) {
         tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
         tu_cs_emit_qw(cs, cmd->device->bin_preamble_hybrid_z_entry.bo->iova +
                           cmd->device->bin_preamble_hybrid_z_entry.offset);
         tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(cmd->device->bin_preamble_hybrid_z_entry.size /
                                              sizeof(uint32_t)) |
                        CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));
      }
      tu7_emit_tile_render_begin_regs<CHIP>(cs, cmd->state.hybrid_z);
      use_cb = tu7_emit_concurrent_binning_gmem(cmd, cs, use_binning);
   }

   if (!use_cb)
      tu_trace_start_render_pass(cmd);

   tu_lrz_tiling_begin<CHIP>(cmd, cs);

   /* tu_lrz_tiling_begin() can accumulate additional flushes. If that happens
    * CB should be disabled, so it's safe to just emit them here.
    */
   tu_emit_cache_flush_ccu<CHIP>(cmd, cs, TU_CMD_CCU_GMEM);

   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0x0);

   /* Reset bin scaling. */
   if (phys_dev->info->props.has_hw_bin_scaling) {
      tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
      tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP));
   }

   if (!cmd->vsc_initialized) {
      tu6_lazy_init_vsc(cmd);
   }

   if (use_binning) {
      /* We always emit VSC before each renderpass, because due to
       * skipsaverestore the underlying VSC registers may have become
       * invalid. Normally we'd need to WFI before setting these non-context
       * registers, but we should be safe because we're only setting it to the
       * same value it had before.
       *
       * TODO: On a6xx, we have to emit this per-bin or make the amble include
       * these registers, because CP_SET_BIN_DATA5_OFFSET will use the
       * register instead of the pseudo register and its value won't survive
       * across preemptions. The blob seems to take the second approach and
       * emits the preamble lazily. We chose the per-bin approach but blob's
       * should be a better one.
       */
      struct tu_cs patch_cs;
      struct tu_cs *vsc_cs = tu_vis_stream_patch_begin(cmd, cs, &patch_cs, tu_vsc_size<CHIP>());
      tu_emit_vsc<CHIP>(cmd, vsc_cs);
      tu_vis_stream_patch_end(cmd, cs, vsc_cs);

      tu6_emit_bin_size<CHIP>(cs, tiling->tile0.width, tiling->tile0.height,
                              {
                                 .render_mode = BINNING_PASS,
                                 .buffers_location = BUFFERS_IN_GMEM,
                                 .lrz_feedback_zmode_mask =
                                    phys_dev->info->props.has_lrz_feedback &&
                                    !((CHIP >= A8XX) && cmd->state.pass->has_fdm)
                                       ? LRZ_FEEDBACK_EARLY_Z_LATE_Z
                                       : LRZ_FEEDBACK_NONE,
                                 .cons_vis_in_binning = pass->has_fdm &&
                                    !cmd->device->instance->drirc.misc.disable_conservative_fdm_binning,
                                 .force_bi_dir_lrz_disable = cmd->state.pass->has_fdm,
                              });

      tu6_emit_render_cntl<CHIP>(cmd, cmd->state.subpass, cs, true);

      tu6_emit_binning_pass<CHIP>(cmd, cs, fdm_offsets, use_cb, rp_ctx);

      /* With FDM, the slice interleaving in binning pass is full resolution,
       * which can differ from rendering pass.  Which means slices need to
       * be able to see other slices lrz status.
       *
       * So we must insert an LRZ_CACHE_FLUSH.
       */
      if ((CHIP >= A8XX) && cmd->state.pass->has_fdm)
         tu_emit_event_write<CHIP>(cmd, cs, FD_LRZ_FLUSH);


      /* Enable early return from CP_INDIRECT_BUFFER once the visibility stream
       * is done.  We don't enable this if there are stores in a non-final
       * subpass, because it's more important to be able to share gmem space
       * between attachments by storing early, than it is to do IB2 skipping
       * (which has an effect we struggle to even measure).
       */
      if (pass->allow_ib2_skipping) {
         tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
         tu_cs_emit(cs, 0x1);
         tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_LOCAL, 1);
         tu_cs_emit(cs, 0x1);
      }
   } else {
      if (vsc->binning_possible) {
         /* Mark all tiles as visible for tu6_emit_cond_for_load_stores(), since
          * the actual binner didn't run.
          */
         int pipe_count = vsc->pipe_count.width * vsc->pipe_count.height;
         tu_cs_emit_pkt4(cs, REG_A6XX_VSC_CHANNEL_VISIBILITY(0), pipe_count);
         for (int i = 0; i < pipe_count; i++)
            tu_cs_emit(cs, ~0);
      }
   }

   if (vsc->binning_possible) {
      /* Upload state regs to memory to be restored on skipsaverestore
       * preemption. On a7xx this is considered part of the vis stream that
       * requires a patchpoint.
       */
      struct tu_cs patch_cs;
      struct tu_cs *vsc_cs = CHIP >= A7XX ? tu_vis_stream_patch_begin(cmd, cs, &patch_cs, 4) : cs;

      tu_cs_emit_pkt7(vsc_cs, CP_REG_TO_MEM, 3);
      tu_cs_emit(vsc_cs, CP_REG_TO_MEM_0_REG(REG_A6XX_VSC_CHANNEL_VISIBILITY(0)) | CP_REG_TO_MEM_0_CNT(32));
      if (CHIP >= A7XX)
         tu_emit_vis_stream_patchpoint(cmd, vsc_cs, cmd->vsc_state_offset);
      else
         tu_cs_emit_qw(vsc_cs, global_iova(cmd, vsc_state));

      tu_vis_stream_patch_end(cmd, cs, vsc_cs);

      if (CHIP >= A7XX) {
         uint32_t num_vsc_pipes = phys_dev->info->num_vsc_pipes;

         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

         if (use_binning) {
            tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
            tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BV));

            tu_lrz_after_bv<CHIP>(cmd, cs);

            /* Signal that BV is done for this render pass. This always has to
             * be executed, even when CB is dynamically disabled, because we
             * need to keep BR and BV counts in sync with which visibility
             * streams are in use.
             */
            tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 1);
            tu_cs_emit(cs, CP_EVENT_WRITE7_0_EVENT(DUMMY_EVENT) |
                           CP_EVENT_WRITE7_0_INC_BV_COUNT);

            /* This mode seems to be only used by BV and signals that a
             * simpler save/restore procedure can be used in between render
             * passes.
             */
            tu_set_render_mode<CHIP>(cs, {RM7_BIN_VISIBILITY_END});
         }

         tu7_thread_control(cs, CP_SET_THREAD_BR);

         if (use_binning) {
            /* Wait for the BV to be done for this render pass. */
            tu_cs_emit_pkt7(cs, CP_BV_BR_COUNT_OPS, 1);
            tu_cs_emit(cs, CP_BV_BR_COUNT_OPS_0_OP(PIPE_BR_WAIT_FOR_BV));
         }

         /* The VSC and CP_MEM_TO_OC_MEM */
         vsc_cs = tu_vis_stream_patch_begin(cmd, cs, &patch_cs, tu_vsc_size<CHIP>() + 5);

         /* Emit vis stream on BR */
         if (use_binning)
            tu_emit_vsc<CHIP>(cmd, vsc_cs);

         tu_cs_emit_pkt7(vsc_cs, CP_MEM_TO_OC_MEM, 4);
         tu_cs_emit(vsc_cs, num_vsc_pipes); /* count */
         tu_cs_emit(vsc_cs, 0);             /* offset */
         tu_emit_vis_stream_patchpoint(cmd, vsc_cs, cmd->vsc_state_offset);

         tu_vis_stream_patch_end(cmd, cs, vsc_cs);
      }
   } else if (CHIP >= A7XX) {
      /* Earlier we disabled concurrent binning to make LRZ fast-clear work
       * with no HW binning, now re-enable it while staying on BR.
       */
      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }

   tu_lrz_before_tiles<CHIP>(cmd, cs, use_cb);

   if (use_cb)
      tu_trace_start_render_pass(cmd);

   cmd->device->autotune->begin_renderpass(cmd, cs, rp_ctx);

   tu_cs_sanity_check(cs);
}

template <chip CHIP>
static void
tu6_render_tile(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                const struct tu_tile_config *tile,
                const VkOffset2D *fdm_offsets,
                tu_autotune::rp_ctx_t rp_ctx,
                const struct tu_vsc_config *vsc)
{
   uint32_t tile_idx = (tile->pos.y * vsc->tile_count.width) + tile->pos.x;
   tu6_emit_tile_select<CHIP>(cmd, &cmd->cs, tile, fdm_offsets);
   tu_lrz_before_tile<CHIP>(cmd, &cmd->cs);

   trace_start_draw_ib_gmem(&cmd->trace, &cmd->cs, cmd);

   cmd->device->autotune->begin_tile(cmd, cs, rp_ctx, tile_idx);

   /* Primitives that passed all tests are still counted in in each
    * tile even with HW binning beforehand. Do not permit it.
    */
   if (cmd->state.prim_generated_query_running_before_rp)
      tu_emit_event_write<CHIP>(cmd, cs, FD_STOP_PRIMITIVE_CTRS);

   tu_occlusion_query_draws_begin<CHIP>(cmd, cs);
   tu_cs_emit_call(cs, &cmd->draw_cs);
   tu_occlusion_query_draws_end<CHIP>(cmd, cs);

   if (cmd->state.prim_generated_query_running_before_rp)
      tu_emit_event_write<CHIP>(cmd, cs, FD_START_PRIMITIVE_CTRS);

   cmd->device->autotune->end_tile(cmd, cs, rp_ctx, tile_idx);

   if (use_hw_binning(cmd)) {
      tu_set_render_mode<CHIP>(cs, { .mode = RM6_BIN_END_OF_DRAWS, .uses_gmem = true });
   }

   /* Predicate is changed in draw_cs so we have to re-emit it */
   if (cmd->state.rp.draw_cs_writes_to_cond_pred &&
       util_is_power_of_two_nonzero(tile->slot_mask)) {
      uint32_t slot = ffs(tile->slot_mask) - 1;
      tu6_emit_cond_for_load_stores<CHIP>(cmd, cs, tile->pipe, slot, false);
   }

   if (cmd->state.pass->allow_ib2_skipping) {
      /* Disable CP_INDIRECT_BUFFER/CP_DRAW skipping again at the end of the
       * pass -- tile_store_cs is for stores that can't be skipped based on
       * visibility.
       */
      tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
      tu_cs_emit(cs, 0x0);
   }

   tu_cs_emit_call(cs, &cmd->tile_store_cs);

   tu_clone_trace_range<CHIP>(cmd, cs, &cmd->trace, cmd->trace_renderpass_start, u_trace_end_iterator(&cmd->rp_trace));
   tu_cs_emit_wfi(cs);

   tu_set_render_mode<CHIP>(cs, {RM6_BIN_RENDER_END});

   tu_cs_sanity_check(cs);

   trace_end_draw_ib_gmem(&cmd->trace, &cmd->cs);
}

template <chip CHIP>
static void
tu6_tile_render_end(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                    tu_autotune::rp_ctx_t rp_ctx)
{
   tu_cs_emit_call(cs, &cmd->draw_epilogue_cs);

   tu_lrz_tiling_end<CHIP>(cmd, cs);

   bool hw_binning = use_hw_binning(cmd);
   if (hw_binning) {
      cmd->state.tile_render_pass_count++;
   }

   /* If we are using HW binning, signal that we are done with reading the vis
    * stream for this render pass by advancing the counter. Also clear render
    * resources, currently only used for LRZ, and reset the overflow onchip
    * register.
    */
   if (CHIP >= A7XX) {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE7_0_EVENT(DUMMY_EVENT) |
                     COND(hw_binning, CP_EVENT_WRITE7_0_INC_BR_COUNT) |
                     CP_EVENT_WRITE7_0_CLEAR_RENDER_RESOURCE |
                     CP_EVENT_WRITE7_0_WRITE_DST(EV_DST_ONCHIP) |
                     CP_EVENT_WRITE7_0_WRITE_SRC(EV_WRITE_USER_32B) |
                     CP_EVENT_WRITE7_0_WRITE_ENABLED);
      tu_cs_emit_qw(cs, TU_ONCHIP_CB_RESLIST_OVERFLOW);
      tu_cs_emit(cs, 0); /* value */
   }

   if (cmd->state.hybrid_z) {
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_COLOR);
      if (cmd->device->bin_preamble_entry.bo) {
         tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
         tu_cs_emit_qw(cs, cmd->device->bin_preamble_entry.bo->iova +
                           cmd->device->bin_preamble_entry.offset);
         tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(cmd->device->bin_preamble_entry.size /
                                              sizeof(uint32_t)) |
                        CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));
      }
   }

   tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_BLIT_CACHE);

   cmd->device->autotune->end_renderpass(cmd, cs, rp_ctx);

   tu_cs_sanity_check(cs);
}

static VkResult
tu_allocate_transient_attachments(struct tu_cmd_buffer *cmd, bool sysmem)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_render_pass *rp = cmd->state.pass;

   for (unsigned i = 0; i < fb->attachment_count; i++) {
      const struct tu_image_view *iview = cmd->state.attachments[i];
      if (iview && !(iview->image->vk.create_flags &
                     VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
          !iview->image->mem->bo &&
          (sysmem || rp->attachments[i].load ||
           rp->attachments[i].load_stencil ||
           rp->attachments[i].store ||
           rp->attachments[i].store_stencil ||
           iview == cmd->state.lrz.image_view)) {
         VkResult result = tu_allocate_lazy_memory(cmd->device,
                                                   iview->image->mem);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}

template <chip CHIP>
static void
tu_emit_subsampled(struct tu_cmd_buffer *cmd,
                   const struct tu_tile_config *tiles,
                   const struct tu_tiling_config *tiling,
                   const struct tu_vsc_config *vsc,
                   const struct tu_framebuffer *fb,
                   const VkOffset2D *fdm_offsets)
{
   struct tu_cs *cs = &cmd->cs;

   if (cmd->state.rp.shared_viewport)
      fdm_offsets = NULL;

   for (unsigned i = 0; i < cmd->state.pass->attachment_count; i++) {
      if (i != cmd->state.pass->fragment_density_map.attachment &&
          (cmd->state.pass->attachments[i].store ||
           cmd->state.pass->attachments[i].store_stencil) &&
          (cmd->state.attachments[i]->image->vk.create_flags &
           VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT)) {
         tu_emit_subsampled_metadata(cmd, cs, i,
                                     tiles, tiling, vsc,
                                     cmd->state.framebuffer,
                                     fdm_offsets);
      }
   }

   /* We may have subsampled images without FDM if FDM is disabled due to
    * multisampled loads/stores, in which case we only need to emit the
    * metadata.
    */
   if (!tiles)
      return;

   /* Flush for GMEM -> UCHE */
   cmd->state.cache.pending_flush_bits |=
      TU_CMD_FLAG_CACHE_INVALIDATE |
      TU_CMD_FLAG_WAIT_FOR_IDLE;

   VkRect2D *dst =
      static_cast<VkRect2D *>(malloc(8 * vsc->tile_count.width * vsc->tile_count.height *
                         (sizeof(VkRect2D) + sizeof(struct tu_rect2d_float))));
   struct tu_rect2d_float *src =
      reinterpret_cast<struct tu_rect2d_float *>(dst + 8 * vsc->tile_count.width * vsc->tile_count.height);
   unsigned count;

   /* Iterate over layers and then attachments so that we don't recompute the
    * list of areas to copy for each attachment.
    */
   for (unsigned layer = 0; layer < MAX2(cmd->state.pass->num_views,
                                         fb->layers); layer++) {
      unsigned view = fb->layers > 1 ?
         (cmd->state.fdm_per_layer ? layer : 0) : layer;
      count = tu_calc_subsampled_aprons(dst, src, view, tiles, tiling, vsc, fb,
                                        fdm_offsets);

      if (count != 0) {
         for (unsigned i = 0; i < cmd->state.pass->attachment_count; i++) {
            if (i != cmd->state.pass->fragment_density_map.attachment &&
                (cmd->state.pass->attachments[i].store || cmd->state.pass->attachments[i].store_stencil) &&
                (cmd->state.attachments[i]->image->vk.create_flags &
                 VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT) &&
                (cmd->state.pass->num_views == 0 || (cmd->state.pass->attachments[i].used_views & (1u << layer)) ||
                 (cmd->state.pass->attachments[i].resolve_views & (1u << layer)))) {
               tu_blit_subsampled_apron<CHIP>(cmd, cs, cmd->state.attachments[i], cmd->state.pass->attachments[i].store,
                                              cmd->state.pass->attachments[i].store_stencil, layer, dst, src, count);
            }
         }
      }
   }

   free(dst);
}

template <chip CHIP>
static void
tu_cmd_render_tiles(struct tu_cmd_buffer *cmd,
                    tu_autotune::rp_ctx_t rp_ctx,
                    const VkOffset2D *fdm_offsets)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);
   const struct tu_image_view *fdm = NULL;

   /* For dynamic rendering, if we have read-only input attachments that are
    * read at any point after an INPUT_ATTACHMENT_READ barrier, we may have to
    * emit a CACHE_INVALIDATE before the whole render pass. This is because
    * inside the render pass we will only emit a SUBPASS_FENCE, and unlike
    * with classic renderpasses, we don't know whether there are read-only
    * input attachments when emitting the barrier.
    */
   if (cmd->state.rp.read_only_input_attachments &&
       cmd->state.rp.input_attachment_read_barrier) {
      tu_flush_for_access<CHIP>(cmd->device, &cmd->state.cache, TU_ACCESS_NONE,
                                TU_ACCESS_UCHE_READ);
   }

   /* Preamble save/restore for BINs doesn't handle PC_TESS_BASE, so we
    * assume that PC_TESS_BASE is invalid after any GMEM pass.
    */
   cmd->state.tessfactor_addr_set = false;

   VkResult result = tu_allocate_transient_attachments(cmd, false);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   if (cmd->state.pass->fragment_density_map.attachment != VK_ATTACHMENT_UNUSED) {
      fdm = cmd->state.attachments[cmd->state.pass->fragment_density_map.attachment];
   }

   bool has_fdm = fdm || (TU_DEBUG(FDM) && cmd->state.pass->has_fdm);

   /* If not using FDM make sure not to accidentally apply the offsets */
   if (!has_fdm)
      fdm_offsets = NULL;

   struct tu_tile_config *tiles = NULL;
   if (has_fdm)
      tiles = tu_calc_tile_config(cmd, vsc, fdm, fdm_offsets);

   /* Create gmem stores now (at EndRenderPass time)) because they needed to
    * know whether to allow their conditional execution, which was tied to a
    * state that was known only at the end of the renderpass.  They will be
    * called from tu6_render_tile().
    */
   tu_cs_begin(&cmd->tile_store_cs);
   tu6_emit_tile_store_cs<CHIP>(cmd, &cmd->tile_store_cs);
   tu_cs_end(&cmd->tile_store_cs);

   tu6_tile_render_begin<CHIP>(cmd, &cmd->cs, rp_ctx, fdm_offsets);

#ifdef HAVE_PERFETTO
   const unsigned views = tu_fdm_num_layers(cmd);
   const int tile_count = vsc->tile_count.height * vsc->tile_count.width;

   struct tu_bin_layout_data *bin_layout_data =
      tu_bin_layout_data_create(cmd, views, fdm_offsets, tile_count);
#endif

   /* Note: we reverse the order of walking the pipes and tiles on every
    * other row, to improve texture cache locality compared to raster order.
    */
   for (uint32_t py = 0; py < vsc->pipe_count.height; py++) {
      uint32_t pipe_row = py * vsc->pipe_count.width;
      for (uint32_t pipe_row_i = 0; pipe_row_i < vsc->pipe_count.width; pipe_row_i++) {
         uint32_t px;
         if (py & 1)
            px = vsc->pipe_count.width - 1 - pipe_row_i;
         else
            px = pipe_row_i;
         uint32_t pipe = pipe_row + px;
         uint32_t tx1 = px * vsc->pipe0.width;
         uint32_t ty1 = py * vsc->pipe0.height;
         uint32_t tx2 = MIN2(tx1 + vsc->pipe0.width, vsc->tile_count.width);
         uint32_t ty2 = MIN2(ty1 + vsc->pipe0.height, vsc->tile_count.height);

         uint32_t tile_row_stride = tx2 - tx1;
         uint32_t slot_row = 0;
         for (uint32_t ty = ty1; ty < ty2; ty++) {
            for (uint32_t tile_row_i = 0; tile_row_i < tile_row_stride; tile_row_i++) {
               uint32_t tx;
               if (ty & 1)
                  tx = tile_row_stride - 1 - tile_row_i;
               else
                  tx = tile_row_i;

               struct tu_tile_config _tile;
               struct tu_tile_config *tile = &_tile;
               if (has_fdm) {
                  tile = &tiles[ty * vsc->tile_count.width + (tx1 + tx)];
                  if (tile->merged_tile || !tile->visible_views)
                     continue;
               } else {
                  _tile = tu_calc_tile(cmd, tx1 + tx, ty, pipe,
                                       1u << (slot_row + tx), fdm, fdm_offsets);
               }

               tile->hw_bin_scale =
                  tu_use_hw_bin_scaling<CHIP>(cmd, tile, fdm_offsets);

#ifdef HAVE_PERFETTO
               if (bin_layout_data) {
                  bin_layout_data->tiles[bin_layout_data->tile_count] = *tile;
                  bin_layout_data->tile_count++;
               }
#endif

               tu6_render_tile<CHIP>(cmd, &cmd->cs, tile, fdm_offsets, rp_ctx, vsc);
            }
            slot_row += tile_row_stride;
         }
      }
   }

   tu6_tile_render_end<CHIP>(cmd, &cmd->cs, rp_ctx);

   /* Outside of renderpasses we assume all draw states are disabled. We do
    * this outside the draw CS for the normal case where 3d gmem stores aren't
    * used. Do this before emitting subsampled blits.
    */
   tu_disable_draw_states(cmd, &cmd->cs);

   if (cmd->state.fdm_any_subsampled) {
      tu_emit_subsampled<CHIP>(cmd, tiles, tiling, vsc, cmd->state.framebuffer,
                               fdm_offsets);
   }

#ifdef HAVE_PERFETTO
   tu_trace_end_render_pass<CHIP>(cmd, true, bin_layout_data);
   ralloc_free(bin_layout_data);
#else
   tu_trace_end_render_pass<CHIP>(cmd, true, NULL);
#endif

   /* We have trashed the dynamically-emitted viewport, scissor, and FS params
    * via the patchpoints, so we need to re-emit them if they are reused for a
    * later render pass.
    */
   if (cmd->fdm_bin_patchpoints.size != 0)
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;

   /* Reset the gmem store CS entry lists so that the next render pass
    * does its own stores.
    */
   tu_cs_discard_entries(&cmd->tile_store_cs);

   free(tiles);
}

template <chip CHIP>
static void
tu_cmd_render_sysmem(struct tu_cmd_buffer *cmd,
                     tu_autotune::rp_ctx_t rp_ctx)
{
   VkResult result = tu_allocate_transient_attachments(cmd, true);

   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_trace_start_render_pass(cmd);

   tu6_sysmem_render_begin<CHIP>(cmd, &cmd->cs, rp_ctx);

   trace_start_draw_ib_sysmem(&cmd->trace, &cmd->cs, cmd);

   tu_occlusion_query_draws_begin<CHIP>(cmd, &cmd->cs);
   tu_cs_emit_call(&cmd->cs, &cmd->draw_cs);
   tu_occlusion_query_draws_end<CHIP>(cmd, &cmd->cs);

   trace_end_draw_ib_sysmem(&cmd->trace, &cmd->cs);

   tu6_sysmem_render_end<CHIP>(cmd, &cmd->cs, rp_ctx);

   /* Outside of renderpasses we assume all draw states are disabled. */
   tu_disable_draw_states(cmd, &cmd->cs);

   tu_clone_trace_range<CHIP>(cmd, &cmd->cs, &cmd->trace, cmd->trace_renderpass_start,
                              u_trace_end_iterator(&cmd->rp_trace));

   tu_trace_end_render_pass<CHIP>(cmd, false, NULL);
}

template <chip CHIP>
void
tu_cmd_render(struct tu_cmd_buffer *cmd_buffer,
              const VkOffset2D *fdm_offsets)
{
   if (cmd_buffer->state.rp.has_tess)
      tu6_lazy_emit_tessfactor_addr<CHIP>(cmd_buffer);

   tu_autotune::rp_key_opt rp_key = cmd_buffer->device->autotune->emit_preempt_latency_tracking_rp_hash(cmd_buffer);

   tu_occlusion_query_render_begin<CHIP>(cmd_buffer);

   tu_autotune::rp_ctx_t rp_ctx = NULL;
   if (use_sysmem_rendering(cmd_buffer, &rp_ctx, rp_key))
      tu_cmd_render_sysmem<CHIP>(cmd_buffer, rp_ctx);
   else
      tu_cmd_render_tiles<CHIP>(cmd_buffer, rp_ctx, fdm_offsets);

   tu_occlusion_query_render_end<CHIP>(cmd_buffer);
}

static void tu_reset_render_pass(struct tu_cmd_buffer *cmd_buffer)
{
   /* discard draw_cs and draw_epilogue_cs entries now that the tiles are
      rendered */
   tu_cs_discard_entries(&cmd_buffer->draw_cs);
   tu_cs_begin(&cmd_buffer->draw_cs);
   tu_cs_discard_entries(&cmd_buffer->draw_epilogue_cs);
   tu_cs_begin(&cmd_buffer->draw_epilogue_cs);

   cmd_buffer->state.pass = NULL;
   cmd_buffer->state.subpass = NULL;
   cmd_buffer->state.framebuffer = NULL;
   cmd_buffer->state.attachments = NULL;
   cmd_buffer->state.clear_values = NULL;
   cmd_buffer->state.gmem_layout = TU_GMEM_LAYOUT_COUNT; /* invalid value to prevent looking up gmem offsets */
   cmd_buffer->state.gmem_layout_divisor = 0;
   cmd_buffer->state.hybrid_z = false;
   cmd_buffer->state.renderpass_cb_disabled = false;
   memset(&cmd_buffer->state.rp, 0, sizeof(cmd_buffer->state.rp));

   /* LRZ is not valid next time we use it */
   cmd_buffer->state.lrz.valid = false;
   cmd_buffer->state.dirty |= TU_CMD_DIRTY_LRZ;

   /* Patchpoints have been executed */
   util_dynarray_clear(&cmd_buffer->fdm_bin_patchpoints);
   ralloc_free(cmd_buffer->patchpoints_ctx);
   cmd_buffer->patchpoints_ctx = NULL;

   /* Discard RP trace contents */
   u_trace_disable_event_range(cmd_buffer->trace_renderpass_start,
                               u_trace_end_iterator(&cmd_buffer->rp_trace));
   cmd_buffer->trace_renderpass_start =
      u_trace_end_iterator(&cmd_buffer->rp_trace);
}

static VkResult
tu_create_cmd_buffer(struct vk_command_pool *pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct tu_device *device =
      container_of(pool->base.device, struct tu_device, vk);
   struct tu_cmd_buffer *cmd_buffer;

   cmd_buffer = static_cast<struct tu_cmd_buffer *>(vk_zalloc(
      &pool->alloc, sizeof(*cmd_buffer), 8,
      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));

   if (cmd_buffer == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init(pool, &cmd_buffer->vk,
                                            &tu_cmd_buffer_ops, level);
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd_buffer);
      return result;
   }

   cmd_buffer->device = device;

   u_trace_init(&cmd_buffer->trace, &device->trace_context);
   u_trace_init(&cmd_buffer->rp_trace, &device->trace_context);
   u_trace_init(&cmd_buffer->pre_chain.rp_trace, &device->trace_context);
   cmd_buffer->trace_renderpass_start =
      u_trace_begin_iterator(&cmd_buffer->rp_trace);
   new (&cmd_buffer->autotune_ctx) tu_autotune::cmd_buf_ctx(*device->autotune);

   if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS)) {
      cmd_buffer->status_bo = tu_cmd_buffer_setup_status_tracking(device);
      if (cmd_buffer->status_bo == NULL) {
         mesa_logw("Failed creating cmd_buffer status_bo. "
                   "Won't track status for this cmd_buffer.");
      }
   }

   tu_cs_init_ib1(&cmd_buffer->cs, device, TU_CS_MODE_GROW, 4096, "cmd cs");
   tu_cs_init(&cmd_buffer->draw_cs, device, TU_CS_MODE_GROW, 4096, "draw cs");
   tu_cs_init(&cmd_buffer->tile_store_cs, device, TU_CS_MODE_GROW, 2048, "tile store cs");
   tu_cs_init(&cmd_buffer->draw_epilogue_cs, device, TU_CS_MODE_GROW, 4096, "draw epilogue cs");
   tu_cs_init(&cmd_buffer->sub_cs, device, TU_CS_MODE_SUB_STREAM, 2048, "draw sub cs");
   tu_cs_init(&cmd_buffer->pre_chain.draw_cs, device, TU_CS_MODE_GROW, 4096, "prechain draw cs");
   tu_cs_init(&cmd_buffer->pre_chain.draw_epilogue_cs, device, TU_CS_MODE_GROW, 4096, "prechain draw epiligoue cs");

   for (unsigned i = 0; i < MAX_BIND_POINTS; i++)
      cmd_buffer->descriptors[i].push_set.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;

   *cmd_buffer_out = &cmd_buffer->vk;

   return VK_SUCCESS;
}

static void
tu_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd_buffer)
{
   struct tu_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buffer, struct tu_cmd_buffer, vk);

   tu_cs_finish(&cmd_buffer->cs);
   tu_cs_finish(&cmd_buffer->draw_cs);
   tu_cs_finish(&cmd_buffer->tile_store_cs);
   tu_cs_finish(&cmd_buffer->draw_epilogue_cs);
   tu_cs_finish(&cmd_buffer->sub_cs);
   tu_cs_finish(&cmd_buffer->pre_chain.draw_cs);
   tu_cs_finish(&cmd_buffer->pre_chain.draw_epilogue_cs);

   if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS)) {
      tu_cmd_buffer_status_check_idle(cmd_buffer);
      tu_bo_unmap(cmd_buffer->device, cmd_buffer->status_bo, false);
      tu_bo_finish(cmd_buffer->device, cmd_buffer->status_bo);
   }

   u_trace_fini(&cmd_buffer->trace);
   u_trace_fini(&cmd_buffer->rp_trace);
   u_trace_fini(&cmd_buffer->pre_chain.rp_trace);

   cmd_buffer->autotune_ctx.~cmd_buf_ctx();

   for (unsigned i = 0; i < MAX_BIND_POINTS; i++) {
      if (cmd_buffer->descriptors[i].push_set.layout)
         vk_descriptor_set_layout_unref(&cmd_buffer->device->vk,
                                        &cmd_buffer->descriptors[i].push_set.layout->vk);
      vk_free(&cmd_buffer->device->vk.alloc,
              cmd_buffer->descriptors[i].push_set.mapped_ptr);
   }

   util_dynarray_foreach (&cmd_buffer->msrtss_color_temporaries,
                          struct tu_device_memory *, mem) {
      tu_destroy_memory(cmd_buffer->device, *mem);
   }
   util_dynarray_fini(&cmd_buffer->msrtss_color_temporaries);
   util_dynarray_foreach (&cmd_buffer->msrtss_depth_temporaries,
                          struct tu_device_memory *, mem) {
      tu_destroy_memory(cmd_buffer->device, *mem);
   }
   util_dynarray_fini(&cmd_buffer->msrtss_depth_temporaries);

   ralloc_free(cmd_buffer->patchpoints_ctx);
   ralloc_free(cmd_buffer->pre_chain.patchpoints_ctx);
   util_dynarray_fini(&cmd_buffer->fdm_bin_patchpoints);
   util_dynarray_fini(&cmd_buffer->pre_chain.fdm_bin_patchpoints);
   util_dynarray_fini(&cmd_buffer->vis_stream_patchpoints);
   util_dynarray_fini(&cmd_buffer->cb_control_points);

   util_dynarray_foreach (&cmd_buffer->vis_stream_bos, struct tu_bo *,
                          bo) {
      tu_bo_finish(cmd_buffer->device, *bo);
   }

   mtx_lock(&cmd_buffer->device->vis_stream_suballocator_mtx);
   util_dynarray_foreach (&cmd_buffer->vis_stream_cs_bos,
                          struct tu_vis_stream_patchpoint_cs,
                          bo) {
      tu_suballoc_bo_free(&cmd_buffer->device->vis_stream_suballocator,
                          &bo->cs_bo);
      tu_suballoc_bo_free(&cmd_buffer->device->vis_stream_suballocator,
                          &bo->fence_bo);
   }
   mtx_unlock(&cmd_buffer->device->vis_stream_suballocator_mtx);

   util_dynarray_fini(&cmd_buffer->vis_stream_bos);
   util_dynarray_fini(&cmd_buffer->vis_stream_cs_bos);

   vk_command_buffer_finish(&cmd_buffer->vk);
   vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer);
}

static void
tu_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    UNUSED VkCommandBufferResetFlags flags)
{
   struct tu_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buffer, struct tu_cmd_buffer, vk);

   VkResult status_check_result = VK_SUCCESS;
   if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS))
      status_check_result = tu_cmd_buffer_status_check_idle(cmd_buffer);

    vk_command_buffer_reset(&cmd_buffer->vk);

    if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS) &&
        status_check_result != VK_SUCCESS) {
       cmd_buffer->vk.record_result = status_check_result;
    }

   tu_cs_reset(&cmd_buffer->cs);
   tu_cs_reset(&cmd_buffer->draw_cs);
   tu_cs_reset(&cmd_buffer->tile_store_cs);
   tu_cs_reset(&cmd_buffer->draw_epilogue_cs);
   tu_cs_reset(&cmd_buffer->sub_cs);
   tu_cs_reset(&cmd_buffer->pre_chain.draw_cs);
   tu_cs_reset(&cmd_buffer->pre_chain.draw_epilogue_cs);

   cmd_buffer->autotune_ctx.reset(*cmd_buffer->device->autotune);

   for (unsigned i = 0; i < MAX_BIND_POINTS; i++) {
      memset(&cmd_buffer->descriptors[i].sets, 0, sizeof(cmd_buffer->descriptors[i].sets));
      if (cmd_buffer->descriptors[i].push_set.layout) {
         vk_descriptor_set_layout_unref(&cmd_buffer->device->vk,
                                        &cmd_buffer->descriptors[i].push_set.layout->vk);
      }
      vk_free(&cmd_buffer->device->vk.alloc, cmd_buffer->descriptors[i].push_set.mapped_ptr);
      memset(&cmd_buffer->descriptors[i].push_set, 0, sizeof(cmd_buffer->descriptors[i].push_set));
      cmd_buffer->descriptors[i].push_set.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
      cmd_buffer->descriptors[i].max_sets_bound = 0;
      cmd_buffer->descriptors[i].max_dynamic_offset_size = 0;
   }

   util_dynarray_foreach (&cmd_buffer->msrtss_color_temporaries,
                          struct tu_device_memory *, mem) {
      tu_destroy_memory(cmd_buffer->device, *mem);
   }
   util_dynarray_clear(&cmd_buffer->msrtss_color_temporaries);
   util_dynarray_foreach (&cmd_buffer->msrtss_depth_temporaries,
                          struct tu_device_memory *, mem) {
      tu_destroy_memory(cmd_buffer->device, *mem);
   }
   util_dynarray_clear(&cmd_buffer->msrtss_depth_temporaries);

   u_trace_fini(&cmd_buffer->trace);
   u_trace_init(&cmd_buffer->trace, &cmd_buffer->device->trace_context);
   u_trace_fini(&cmd_buffer->rp_trace);
   u_trace_init(&cmd_buffer->rp_trace, &cmd_buffer->device->trace_context);
   u_trace_fini(&cmd_buffer->pre_chain.rp_trace);
   u_trace_init(&cmd_buffer->pre_chain.rp_trace,
                &cmd_buffer->device->trace_context);
   cmd_buffer->trace_renderpass_start =
      u_trace_begin_iterator(&cmd_buffer->rp_trace);

   cmd_buffer->state.max_vbs_bound = 0;

   cmd_buffer->vsc_initialized = false;
   cmd_buffer->prev_fsr_is_null = false;

   ralloc_free(cmd_buffer->patchpoints_ctx);
   ralloc_free(cmd_buffer->pre_chain.patchpoints_ctx);
   cmd_buffer->patchpoints_ctx = NULL;
   cmd_buffer->pre_chain.patchpoints_ctx = NULL;
   util_dynarray_clear(&cmd_buffer->fdm_bin_patchpoints);
   util_dynarray_clear(&cmd_buffer->pre_chain.fdm_bin_patchpoints);
   util_dynarray_clear(&cmd_buffer->vis_stream_patchpoints);
   util_dynarray_clear(&cmd_buffer->cb_control_points);

   util_dynarray_foreach (&cmd_buffer->vis_stream_bos, struct tu_bo *,
                          bo) {
      tu_bo_finish(cmd_buffer->device, *bo);
   }

   mtx_lock(&cmd_buffer->device->vis_stream_suballocator_mtx);
   util_dynarray_foreach (&cmd_buffer->vis_stream_cs_bos,
                          struct tu_vis_stream_patchpoint_cs,
                          bo) {
      tu_suballoc_bo_free(&cmd_buffer->device->vis_stream_suballocator,
                          &bo->cs_bo);
      tu_suballoc_bo_free(&cmd_buffer->device->vis_stream_suballocator,
                          &bo->fence_bo);
   }
   mtx_unlock(&cmd_buffer->device->vis_stream_suballocator_mtx);

   util_dynarray_clear(&cmd_buffer->vis_stream_bos);
   util_dynarray_clear(&cmd_buffer->vis_stream_cs_bos);
}

const struct vk_command_buffer_ops tu_cmd_buffer_ops = {
   .create = tu_create_cmd_buffer,
   .reset = tu_reset_cmd_buffer,
   .destroy = tu_cmd_buffer_destroy,
};

/* Initialize the cache, assuming all necessary flushes have happened but *not*
 * invalidations.
 */
static void
tu_cache_init(struct tu_cache_state *cache)
{
   cache->flush_bits = 0;
   cache->pending_flush_bits = TU_CMD_FLAG_ALL_INVALIDATE;
}

/* Unlike the public entrypoint, this doesn't handle cache tracking, and
 * tracking the CCU state. It's used for the driver to insert its own command
 * buffer in the middle of a submit.
 */
VkResult
tu_cmd_buffer_begin(struct tu_cmd_buffer *cmd_buffer,
                    const VkCommandBufferBeginInfo *pBeginInfo)
{
   vk_command_buffer_begin(&cmd_buffer->vk, pBeginInfo);

   memset(&cmd_buffer->state, 0, sizeof(cmd_buffer->state));
   vk_dynamic_graphics_state_init(&cmd_buffer->vk.dynamic_graphics_state);
   cmd_buffer->vk.dynamic_graphics_state.vi = &cmd_buffer->state.vi;
   cmd_buffer->vk.dynamic_graphics_state.ms.sample_locations = &cmd_buffer->state.sl;
   cmd_buffer->state.index_size = 0xff; /* dirty restart index */
   cmd_buffer->state.gmem_layout = TU_GMEM_LAYOUT_COUNT; /* dirty value */

   tu_cache_init(&cmd_buffer->state.cache);
   tu_cache_init(&cmd_buffer->state.renderpass_cache);
   cmd_buffer->usage_flags = pBeginInfo->flags;

   tu_cs_begin(&cmd_buffer->cs);
   tu_cs_begin(&cmd_buffer->draw_cs);
   tu_cs_begin(&cmd_buffer->draw_epilogue_cs);

   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      if (u_trace_enabled(&cmd_buffer->device->trace_context)) {
         trace_start_cmd_buffer(&cmd_buffer->trace, &cmd_buffer->cs,
                                cmd_buffer, tu_env_debug_as_string(),
                                ir3_shader_debug_as_string());
      }
   }

   tu_cmd_buffer_status_gpu_write(cmd_buffer, TU_CMD_BUFFER_STATUS_ACTIVE);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VkResult result = tu_cmd_buffer_begin(cmd_buffer, pBeginInfo);
   if (result != VK_SUCCESS)
      return result;

   /* setup initial configuration into command buffer */
   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      switch (cmd_buffer->queue_family_index) {
      case TU_QUEUE_GENERAL:
         TU_CALLX(cmd_buffer->device, tu_init_hw)(cmd_buffer, &cmd_buffer->cs);
         result = tu_cs_get_status(&cmd_buffer->cs);
         if (result != VK_SUCCESS)
            return vk_command_buffer_set_error(&cmd_buffer->vk, result);
         break;
      default:
         break;
      }
   } else if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      const bool pass_continue =
         pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;

      if (u_trace_enabled(&cmd_buffer->device->trace_context)) {
         trace_start_secondary_cmd_buffer(
            pass_continue ? &cmd_buffer->rp_trace : &cmd_buffer->trace,
            pass_continue ? &cmd_buffer->draw_cs : &cmd_buffer->cs,
            cmd_buffer);
      }

      assert(pBeginInfo->pInheritanceInfo);

      cmd_buffer->inherited_pipeline_statistics =
         pBeginInfo->pInheritanceInfo->pipelineStatistics;
      cmd_buffer->inherited_occlusion_query =
         pBeginInfo->pInheritanceInfo->occlusionQueryEnable;

      cmd_buffer->state.occlusion_query_may_be_running =
         pBeginInfo->pInheritanceInfo->occlusionQueryEnable;

      vk_foreach_struct_const(sType, ext, pBeginInfo->pInheritanceInfo) {
         switch (sType) {
         case VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT: {
            const VkCommandBufferInheritanceConditionalRenderingInfoEXT *cond_rend =
               static_cast<const VkCommandBufferInheritanceConditionalRenderingInfoEXT *>(ext);
            cmd_buffer->state.predication_active = cond_rend->conditionalRenderingEnable;
            break;
         }
         case VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_DESCRIPTOR_HEAP_INFO_EXT: {
            const VkCommandBufferInheritanceDescriptorHeapInfoEXT *heap_info =
               static_cast<const VkCommandBufferInheritanceDescriptorHeapInfoEXT *>(ext);
            if (heap_info->pSamplerHeapBindInfo)
               tu_CmdBindSamplerHeapEXT(commandBuffer, heap_info->pSamplerHeapBindInfo);
            if (heap_info->pResourceHeapBindInfo)
               tu_CmdBindResourceHeapEXT(commandBuffer, heap_info->pResourceHeapBindInfo);
            break;
         }
         default:
            break;
         }
      }

      if (pass_continue) {
         const VkCommandBufferInheritanceRenderingInfo *rendering_info =
            vk_find_struct_const(pBeginInfo->pInheritanceInfo->pNext,
                                 COMMAND_BUFFER_INHERITANCE_RENDERING_INFO);

         if (TU_DEBUG(DYNAMIC)) {
            rendering_info =
               vk_get_command_buffer_inheritance_rendering_info(cmd_buffer->vk.level,
                                                                pBeginInfo);
         }

         if (rendering_info) {
            tu_setup_dynamic_inheritance(cmd_buffer, rendering_info);
            cmd_buffer->state.pass = &cmd_buffer->dynamic_pass;
            cmd_buffer->state.subpass = &cmd_buffer->dynamic_subpasses[0];

            const VkRenderingAttachmentLocationInfoKHR *location_info =
               vk_find_struct_const(pBeginInfo->pInheritanceInfo->pNext,
                                    RENDERING_ATTACHMENT_LOCATION_INFO_KHR);
            if (location_info) {
               vk_common_CmdSetRenderingAttachmentLocationsKHR(commandBuffer,
                                                               location_info);
            }
            /* Unfortunately with dynamic renderpasses we get no indication
             * whether FDM is used in secondaries, so we have to assume it
             * always might be enabled.
             */
            cmd_buffer->state.fdm_enabled =
               cmd_buffer->device->vk.enabled_features.fragmentDensityMap ||
               TU_DEBUG(FDM);
         } else {
            cmd_buffer->state.pass = tu_render_pass_from_handle(pBeginInfo->pInheritanceInfo->renderPass);
            cmd_buffer->state.subpass =
               &cmd_buffer->state.pass->subpasses[pBeginInfo->pInheritanceInfo->subpass];
            cmd_buffer->state.fdm_enabled = cmd_buffer->state.pass->has_fdm;
         }
         tu_fill_render_pass_state(&cmd_buffer->state.vk_rp,
                                   &cmd_buffer->state.vk_mv,
                                   cmd_buffer->state.pass,
                                   cmd_buffer->state.subpass);
         vk_cmd_set_cb_attachment_count(&cmd_buffer->vk,
                                        cmd_buffer->state.subpass->color_count);
         cmd_buffer->state.dirty |= TU_CMD_DIRTY_SUBPASS;

         cmd_buffer->patchpoints_ctx = ralloc_context(NULL);

         /* We can't set the gmem layout here, because the state.pass only has
          * to be compatible (same formats/sample counts) with the primary's
          * renderpass, rather than exactly equal.
          */

         tu_lrz_begin_secondary_cmdbuf(cmd_buffer);
      } else {
         /* When executing in the middle of another command buffer, the CCU
          * state is unknown.
          */
         cmd_buffer->state.ccu_state = TU_CMD_CCU_UNKNOWN;
      }
   }

   return VK_SUCCESS;
}

static struct tu_cs
tu_cmd_dynamic_state(struct tu_cmd_buffer *cmd, uint32_t id, uint32_t size)
{
   struct tu_cs cs;

   assert(id < ARRAY_SIZE(cmd->state.dynamic_state));
   cmd->state.dynamic_state[id] = tu_cs_draw_state(&cmd->sub_cs, &cs, size);

   /* note: this also avoids emitting draw states before renderpass clears,
    * which may use the 3D clear path (for MSAA cases)
    */
   if (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)
      return cs;

   tu_cs_emit_pkt7(&cmd->draw_cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit_draw_state(&cmd->draw_cs, TU_DRAW_STATE_DYNAMIC + id, cmd->state.dynamic_state[id]);

   return cs;
}

static void
tu_cmd_end_dynamic_state(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                         uint32_t id)
{
   assert(id < ARRAY_SIZE(cmd->state.dynamic_state));
   cmd->state.dynamic_state[id] = tu_cs_end_draw_state(&cmd->sub_cs, cs);

   /* note: this also avoids emitting draw states before renderpass clears,
    * which may use the 3D clear path (for MSAA cases)
    */
   if (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)
      return;

   tu_cs_emit_pkt7(&cmd->draw_cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit_draw_state(&cmd->draw_cs, TU_DRAW_STATE_DYNAMIC + id, cmd->state.dynamic_state[id]);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer,
                         uint32_t firstBinding,
                         uint32_t bindingCount,
                         const VkBuffer *pBuffers,
                         const VkDeviceSize *pOffsets,
                         const VkDeviceSize *pSizes,
                         const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs cs;

   cmd->state.max_vbs_bound = MAX2(
      cmd->state.max_vbs_bound, firstBinding + bindingCount);

   if (pStrides) {
      vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding, bindingCount,
                                        pStrides);
   }

   cmd->state.vertex_buffers.size = 4 * cmd->state.max_vbs_bound;
   cmd->state.vertex_buffers.iova =
      tu_cs_draw_state(&cmd->sub_cs, &cs, cmd->state.vertex_buffers.size).iova;

   for (uint32_t i = 0; i < bindingCount; i++) {
      if (pBuffers[i] == VK_NULL_HANDLE) {
         cmd->state.vb[firstBinding + i].base = 0;
         cmd->state.vb[firstBinding + i].size = 0;
      } else {
         struct tu_buffer *buf = tu_buffer_from_handle(pBuffers[i]);
         cmd->state.vb[firstBinding + i].base = vk_buffer_address(&buf->vk, pOffsets[i]);
         cmd->state.vb[firstBinding + i].size =
            vk_buffer_range(&buf->vk, pOffsets[i], pSizes ? pSizes[i] : VK_WHOLE_SIZE);
      }
   }

   for (uint32_t i = 0; i < cmd->state.max_vbs_bound; i++) {
      tu_cs_emit_regs(&cs,
                      A6XX_VFD_VERTEX_BUFFER_BASE(i, .qword = cmd->state.vb[i].base),
                      A6XX_VFD_VERTEX_BUFFER_SIZE(i, cmd->state.vb[i].size));
   }

   cmd->state.dirty |= TU_CMD_DIRTY_VERTEX_BUFFERS;
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBindVertexBuffers3KHR(VkCommandBuffer commandBuffer,
                            uint32_t firstBinding,
                            uint32_t bindingCount,
                            const VkBindVertexBuffer3InfoKHR *pBindingInfos)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs cs;

   cmd->state.max_vbs_bound = MAX2(
      cmd->state.max_vbs_bound, firstBinding + bindingCount);

   cmd->state.vertex_buffers.size = 4 * cmd->state.max_vbs_bound;
   cmd->state.vertex_buffers.iova =
      tu_cs_draw_state(&cmd->sub_cs, &cs, cmd->state.vertex_buffers.size).iova;

   for (uint32_t i = 0; i < bindingCount; i++) {
      const VkBindVertexBuffer3InfoKHR *info = &pBindingInfos[i];
      if (info->setStride) {
         VkDeviceSize stride = info->addressRange.stride;
         vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding + i, 1,
                                           &stride);
      }

      if (info->addressRange.address == 0) {
         cmd->state.vb[firstBinding + i].base = 0;
         cmd->state.vb[firstBinding + i].size = 0;
      } else {
         cmd->state.vb[firstBinding + i].base = info->addressRange.address;
         cmd->state.vb[firstBinding + i].size =
            MIN2(info->addressRange.size, UINT32_MAX);
      }
   }

   for (uint32_t i = 0; i < cmd->state.max_vbs_bound; i++) {
      tu_cs_emit_regs(&cs,
                      A6XX_VFD_VERTEX_BUFFER_BASE(i, .qword = cmd->state.vb[i].base),
                      A6XX_VFD_VERTEX_BUFFER_SIZE(i, cmd->state.vb[i].size));
   }

   cmd->state.dirty |= TU_CMD_DIRTY_VERTEX_BUFFERS;
}
TU_GENX(tu_CmdBindVertexBuffers3KHR);

template <chip CHIP>
static void
tu_bind_index_buffer_addr(struct tu_cmd_buffer *cmd,
                          uint64_t va,
                          VkDeviceSize size,
                          VkIndexType indexType)
{
   uint32_t index_size, index_shift;

   switch (indexType) {
   case VK_INDEX_TYPE_UINT16:
      index_size = INDEX4_SIZE_16_BIT;
      index_shift = 1;
      break;
   case VK_INDEX_TYPE_UINT32:
      index_size = INDEX4_SIZE_32_BIT;
      index_shift = 2;
      break;
   case VK_INDEX_TYPE_UINT8_KHR:
      index_size = INDEX4_SIZE_8_BIT;
      index_shift = 0;
      break;
   default:
      UNREACHABLE("invalid VkIndexType");
   }

   /* From the Vulkan 1.4.348 spec, vkCmdSetPrimitiveRestartIndexEXT():
    *
    *    "Binding an index buffer invalidates the custom index value."
    *
    * Updating the dynamic state here resets the restart index to the type's
    * default and lets the draw path re-emit PC_RESTART_INDEX.
    */
   vk_cmd_set_index_buffer_type(&cmd->vk, indexType);

   if (va) {
      cmd->state.index_va = va;
      cmd->state.max_index_count = size >> index_shift;
      cmd->state.index_size = index_size;
   } else {
      cmd->state.index_va = 0;
      cmd->state.max_index_count = 0;
      cmd->state.index_size = 0;
   }
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBindIndexBuffer2KHR(VkCommandBuffer commandBuffer,
                          VkBuffer buffer,
                          VkDeviceSize offset,
                          VkDeviceSize size,
                          VkIndexType indexType)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, buffer);

   uint64_t va = buf ? vk_buffer_address(&buf->vk, offset) : 0;
   size = buf ? vk_buffer_range(&buf->vk, offset, size) : 0;
   tu_bind_index_buffer_addr<CHIP>(cmd, va, size, indexType);
}
TU_GENX(tu_CmdBindIndexBuffer2KHR);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBindIndexBuffer3KHR(VkCommandBuffer commandBuffer,
                          const VkBindIndexBuffer3InfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   tu_bind_index_buffer_addr<CHIP>(cmd, pInfo->addressRange.address,
                                   pInfo->addressRange.size, pInfo->indexType);
}
TU_GENX(tu_CmdBindIndexBuffer3KHR);

template <chip CHIP>
static void
tu6_emit_descriptor_sets(struct tu_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   struct tu_descriptor_state *descriptors_state =
      tu_get_descriptors_state(cmd, bind_point);
   uint32_t sp_bindless_base_reg, hlsq_bindless_base_reg;
   struct tu_cs *cs, state_cs;

   bool uses_heaps = false;
   uint64_t heap_iova[MAX_SETS] = {};
   unsigned heap_bases = 0;

   if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE ||
       bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
      struct tu_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
      uses_heaps = shader && shader->const_state.uses_descriptor_heaps;
      if (uses_heaps && shader->embedded_samplers_iova) {
         heap_iova[TU_HEAP_EMBEDDED_BASE] =
            shader->embedded_samplers_iova | BINDLESS_DESCRIPTOR_16B;
         heap_bases = TU_HEAP_EMBEDDED_BASE + 1;
      }
   } else {
      for (uint32_t s = MESA_SHADER_VERTEX; s <= MESA_SHADER_FRAGMENT; s++) {
         struct tu_shader *shader = cmd->state.shaders[s];
         if (!shader)
            continue;
         if (shader->const_state.uses_descriptor_heaps)
            uses_heaps = true;
         if (shader->embedded_samplers_iova) {
            unsigned slot = TU_HEAP_EMBEDDED_BASE + s;
            assert(slot < ARRAY_SIZE(heap_iova));
            heap_iova[slot] =
               shader->embedded_samplers_iova | BINDLESS_DESCRIPTOR_16B;
            heap_bases = MAX2(heap_bases, slot + 1);
         }
      }
   }

   if (uses_heaps) {
      if (descriptors_state->resource_heap_iova) {
         heap_iova[TU_HEAP_RESOURCE] =
            (descriptors_state->resource_heap_iova & ~0x3full) | BINDLESS_DESCRIPTOR_64B;
         heap_bases = MAX2(heap_bases, TU_HEAP_RESOURCE + 1);
      }
      if (descriptors_state->sampler_heap_iova) {
         heap_iova[TU_HEAP_SAMPLER] =
            (descriptors_state->sampler_heap_iova & ~0x3full) | BINDLESS_DESCRIPTOR_16B;
         heap_bases = MAX2(heap_bases, TU_HEAP_SAMPLER + 1);
      }
   }

   unsigned sets_bound = uses_heaps ? heap_bases : descriptors_state->max_sets_bound;
   unsigned dyn_size = uses_heaps ? 0 : descriptors_state->max_dynamic_offset_size;
   const uint64_t *bases_ptr = uses_heaps ? heap_iova : descriptors_state->set_iova;

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      sp_bindless_base_reg = __SP_GFX_BINDLESS_BASE_DESCRIPTOR<CHIP>(0, {}).reg;
      hlsq_bindless_base_reg = REG_A6XX_HLSQ_BINDLESS_BASE(0);

      unsigned bindless_pkt_size = sets_bound ? 1 + 2 * sets_bound : 0;

      if (CHIP == A6XX) {
         cmd->state.desc_sets =
            tu_cs_draw_state(&cmd->sub_cs, &state_cs,
                             2 + 2 * bindless_pkt_size + (dyn_size ? 6 : 0));
      } else {
         cmd->state.desc_sets =
            tu_cs_draw_state(&cmd->sub_cs, &state_cs,
                             2 + bindless_pkt_size + (dyn_size ? 3 : 0));
      }
      cs = &state_cs;
   } else {
      assert(bind_point == VK_PIPELINE_BIND_POINT_COMPUTE ||
             bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);

      sp_bindless_base_reg = __SP_CS_BINDLESS_BASE_DESCRIPTOR<CHIP>(0, {}).reg;
      hlsq_bindless_base_reg = REG_A6XX_HLSQ_CS_BINDLESS_BASE(0);

      cs = &cmd->cs;
   }

   if (sets_bound > 0) {
      tu_cs_emit_pkt4(cs, sp_bindless_base_reg, 2 * sets_bound);
      tu_cs_emit_array(cs, reinterpret_cast<const uint32_t*>(bases_ptr),
                       2 * sets_bound);
      if (CHIP == A6XX) {
         tu_cs_emit_pkt4(cs, hlsq_bindless_base_reg, 2 * sets_bound);
         tu_cs_emit_array(cs, reinterpret_cast<const uint32_t*>(bases_ptr),
                          2 * sets_bound);
      }
   }

   /* Dynamic descriptors get the reserved descriptor set. */
   if (dyn_size) {
      int reserved_set_idx = cmd->device->physical_device->reserved_set_idx;
      assert(reserved_set_idx >= 0); /* reserved set must be bound */

      tu_cs_emit_pkt4(cs, sp_bindless_base_reg + reserved_set_idx * 2, 2);
      tu_cs_emit_qw(cs, descriptors_state->set_iova[reserved_set_idx]);
      if (CHIP == A6XX) {
         tu_cs_emit_pkt4(cs, hlsq_bindless_base_reg + reserved_set_idx * 2, 2);
         tu_cs_emit_qw(cs, descriptors_state->set_iova[reserved_set_idx]);
      }
   }

   tu_emit_bindless_invalidate<CHIP>(cs,
      bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS,
      bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS);

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      assert(cs->cur == cs->end); /* validate draw state size */
      /* note: this also avoids emitting draw states before renderpass clears,
       * which may use the 3D clear path (for MSAA cases)
       */
      if (!(cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
         tu_cs_emit_pkt7(&cmd->draw_cs, CP_SET_DRAW_STATE, 3);
         tu_cs_emit_draw_state(&cmd->draw_cs, TU_DRAW_STATE_DESC_SETS, cmd->state.desc_sets);
      }
   }
}

/* We lazily emit the draw state for desciptor sets at draw time, so that we can
 * batch together multiple tu_CmdBindDescriptorSets() calls.  ANGLE and zink
 * will often emit multiple bind calls in a draw.
 */
static void
tu_dirty_desc_sets(struct tu_cmd_buffer *cmd,
                   VkPipelineBindPoint pipelineBindPoint)
{
   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   } else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
      cmd->state.dirty |= TU_CMD_DIRTY_RT_DESC_SETS;
   } else {
      assert(pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS);
      cmd->state.dirty |= TU_CMD_DIRTY_DESC_SETS;
   }
}

template <chip CHIP>
static void
tu_bind_descriptor_sets(struct tu_cmd_buffer *cmd,
                        const VkBindDescriptorSetsInfoKHR *info,
                        VkPipelineBindPoint bind_point)
{
   VK_FROM_HANDLE(tu_pipeline_layout, layout, info->layout);
   unsigned dyn_idx = 0;

   struct tu_descriptor_state *descriptors_state =
      tu_get_descriptors_state(cmd, bind_point);

   descriptors_state->max_sets_bound =
      MAX2(descriptors_state->max_sets_bound,
           info->firstSet + info->descriptorSetCount);

   unsigned dynamic_offset_offset = 0;
   for (unsigned i = 0; i < info->firstSet; i++) {
      if (layout->set[i].layout)
         dynamic_offset_offset += layout->set[i].layout->dynamic_offset_size;
   }

   for (unsigned i = 0; i < info->descriptorSetCount; ++i) {
      unsigned idx = i + info->firstSet;
      VK_FROM_HANDLE(tu_descriptor_set, set, info->pDescriptorSets[i]);

      descriptors_state->sets[idx] = set;
      descriptors_state->set_iova[idx] = set ?
         (set->va | BINDLESS_DESCRIPTOR_64B) : 0;

      /* Compute consts are emitted on every dispatch. */
      if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && cmd->state.program &&
          cmd->state.program->uses_bindless_base_addrs)
         cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;

      if (!set)
         continue;

      if (set->layout->has_inline_uniforms)
         cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;

      if (!set->layout->dynamic_offset_size)
         continue;

      uint32_t *src = set->dynamic_descriptors;
      uint32_t *dst = descriptors_state->dynamic_descriptors +
         dynamic_offset_offset / 4;
      for (unsigned j = 0; j < set->layout->binding_count; j++) {
         struct tu_descriptor_set_binding_layout *binding =
            &set->layout->binding[j];
         if (vk_descriptor_type_is_dynamic(binding->type)) {
            for (unsigned k = 0; k < binding->array_size; k++, dyn_idx++) {
               assert(dyn_idx < info->dynamicOffsetCount);
               uint32_t offset = info->pDynamicOffsets[dyn_idx];
               memcpy(dst, src, binding->size);

               if (binding->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
                  /* Note: we can assume here that the addition won't roll
                   * over and change the SIZE field.
                   */
                  uint64_t va = src[0] | (static_cast<uint64_t>(src[1]) << 32);
                  va += offset;
                  dst[0] = va;
                  dst[1] = va >> 32;
               } else {
                  uint32_t *dst_desc = dst;
                  for (unsigned i = 0;
                       i < binding->size / (4 * FDL6_TEX_CONST_DWORDS);
                       i++, dst_desc += FDL6_TEX_CONST_DWORDS) {
                     uint64_t va = tu_desc_get_buffer_addr<CHIP>(dst_desc);
                     if (CHIP >= A8XX) {
                        /* gen8 buffer descriptors take a byte address, and
                         * the STARTOFFSETTEXELS field no longer exists.
                         * So no further munging required:
                         */
                        va += offset;
                     } else {
                        uint32_t desc_offset = pkt_field_get(
                           A6XX_TEX_MEMOBJ_2_STARTOFFSETTEXELS, dst_desc[2]);

                        /* Use descriptor's format to determine the shift amount
                        * that's to be used on the offset value.
                        */
                        enum a6xx_format format = tu_desc_get_format<CHIP>(dst_desc);
                        unsigned offset_shift;
                        switch (format) {
                        case FMT6_16_UINT:
                           offset_shift = 1;
                           break;
                        case FMT6_32_UINT:
                           offset_shift = 2;
                           break;
                        case FMT6_8_UINT:
                        default:
                           offset_shift = 0;
                           break;
                        }

                        va += desc_offset << offset_shift;
                        va += offset;

                        if (cmd->device->physical_device->compiler_options.enable_ssbo_emulation) {
                           dst_desc[FDL6_EMULATED_SSBO_ADDR_DWORD] = va;
                           dst_desc[FDL6_EMULATED_SSBO_ADDR_DWORD + 1] = va >> 32;
                        }

                        unsigned new_offset = (va & 0x3f) >> offset_shift;
                        va &= ~0x3full;
                        dst_desc[2] =
                           pkt_field_set(A6XX_TEX_MEMOBJ_2_STARTOFFSETTEXELS,
                                       dst_desc[2], new_offset);
                     }
                     tu_desc_set_buffer_addr<CHIP>(dst_desc, va);
                  }
               }

               dst += binding->size / 4;
               src += binding->size / 4;
            }
         }
      }

      if (layout->set[idx].layout)
         dynamic_offset_offset += layout->set[idx].layout->dynamic_offset_size;
   }
   assert(dyn_idx == info->dynamicOffsetCount);

   /* dynamic_offset_offset also counts sets below firstSet, so it
    * can be nonzero even when this call consumed no dynamic
    * offsets. Only refresh the reserved set when dyn_idx shows
    * that we wrote new dynamic descriptors above.
    */
   if (dyn_idx) {
      descriptors_state->max_dynamic_offset_size =
         MAX2(descriptors_state->max_dynamic_offset_size, dynamic_offset_offset);

      /* allocate and fill out dynamic descriptor set */
      struct tu_cs_memory dynamic_desc_set;
      int reserved_set_idx = cmd->device->physical_device->reserved_set_idx;
      VkResult result =
         tu_cs_alloc(&cmd->sub_cs,
                     descriptors_state->max_dynamic_offset_size /
                     (4 * FDL6_TEX_CONST_DWORDS),
                     FDL6_TEX_CONST_DWORDS, &dynamic_desc_set);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }

      memcpy(dynamic_desc_set.map, descriptors_state->dynamic_descriptors,
             descriptors_state->max_dynamic_offset_size);
      assert(reserved_set_idx >= 0); /* reserved set must be bound */
      descriptors_state->set_iova[reserved_set_idx] = dynamic_desc_set.iova | BINDLESS_DESCRIPTOR_64B;
   }

   tu_dirty_desc_sets(cmd, bind_point);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      tu_bind_descriptor_sets<CHIP>(cmd, pBindDescriptorSetsInfo,
                                    VK_PIPELINE_BIND_POINT_COMPUTE);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      tu_bind_descriptor_sets<CHIP>(cmd, pBindDescriptorSetsInfo,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS);
   }

   if (pBindDescriptorSetsInfo->stageFlags & TU_SHADER_STAGE_ALL_RT) {
      tu_bind_descriptor_sets<CHIP>(cmd, pBindDescriptorSetsInfo,
                                    VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
   }
}
TU_GENX(tu_CmdBindDescriptorSets2KHR);

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindDescriptorBuffersEXT(
   VkCommandBuffer commandBuffer,
   uint32_t bufferCount,
   const VkDescriptorBufferBindingInfoEXT *pBindingInfos)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   for (unsigned i = 0; i < bufferCount; i++)
      cmd->state.descriptor_buffer_iova[i] = pBindingInfos[i].address;
}

static void
tu_set_descriptor_buffer_offsets(
   struct tu_cmd_buffer *cmd,
   const VkSetDescriptorBufferOffsetsInfoEXT *info,
   VkPipelineBindPoint bind_point)
{
   VK_FROM_HANDLE(tu_pipeline_layout, layout, info->layout);

   struct tu_descriptor_state *descriptors_state =
      tu_get_descriptors_state(cmd, bind_point);

   descriptors_state->max_sets_bound = MAX2(descriptors_state->max_sets_bound,
                                            info->firstSet + info->setCount);

   for (unsigned i = 0; i < info->setCount; ++i) {
      unsigned idx = i + info->firstSet;
      struct tu_descriptor_set_layout *set_layout = layout->set[idx].layout;

      descriptors_state->set_iova[idx] =
         (cmd->state.descriptor_buffer_iova[info->pBufferIndices[i]] +
          info->pOffsets[i]) |
         BINDLESS_DESCRIPTOR_64B;

      /* Compute consts are emitted on every dispatch. */
      if ((bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && cmd->state.program &&
           cmd->state.program->uses_bindless_base_addrs) ||
          set_layout->has_inline_uniforms)
         cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;
   }

   tu_dirty_desc_sets(cmd, bind_point);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdSetDescriptorBufferOffsets2EXT(
   VkCommandBuffer commandBuffer,
   const VkSetDescriptorBufferOffsetsInfoEXT *pSetDescriptorBufferOffsetsInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (pSetDescriptorBufferOffsetsInfo->stageFlags &
       VK_SHADER_STAGE_COMPUTE_BIT) {
      tu_set_descriptor_buffer_offsets(cmd, pSetDescriptorBufferOffsetsInfo,
                                       VK_PIPELINE_BIND_POINT_COMPUTE);
   }

   if (pSetDescriptorBufferOffsetsInfo->stageFlags &
       VK_SHADER_STAGE_ALL_GRAPHICS) {
      tu_set_descriptor_buffer_offsets(cmd, pSetDescriptorBufferOffsetsInfo,
                                       VK_PIPELINE_BIND_POINT_GRAPHICS);
   }

   if (pSetDescriptorBufferOffsetsInfo->stageFlags & TU_SHADER_STAGE_ALL_RT) {
      tu_set_descriptor_buffer_offsets(cmd, pSetDescriptorBufferOffsetsInfo,
                                       VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
   }
}

static void
tu_bind_descriptor_buffer_embedded_samplers(
   struct tu_cmd_buffer *cmd,
   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT *info,
   VkPipelineBindPoint bind_point)
{
   VK_FROM_HANDLE(tu_pipeline_layout, layout, info->layout);

   struct tu_descriptor_set_layout *set_layout =
      layout->set[info->set].layout;

   struct tu_descriptor_state *descriptors_state =
      tu_get_descriptors_state(cmd, bind_point);

   descriptors_state->max_sets_bound =
      MAX2(descriptors_state->max_sets_bound, info->set + 1);

   descriptors_state->set_iova[info->set] =
      set_layout->embedded_samplers->iova | BINDLESS_DESCRIPTOR_64B;

   tu_dirty_desc_sets(cmd, bind_point);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindDescriptorBufferEmbeddedSamplers2EXT(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT
      *pBindDescriptorBufferEmbeddedSamplersInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorBufferEmbeddedSamplersInfo->stageFlags &
       VK_SHADER_STAGE_COMPUTE_BIT) {
      tu_bind_descriptor_buffer_embedded_samplers(
         cmd, pBindDescriptorBufferEmbeddedSamplersInfo,
         VK_PIPELINE_BIND_POINT_COMPUTE);
   }

   if (pBindDescriptorBufferEmbeddedSamplersInfo->stageFlags &
       VK_SHADER_STAGE_ALL_GRAPHICS) {
      tu_bind_descriptor_buffer_embedded_samplers(
         cmd, pBindDescriptorBufferEmbeddedSamplersInfo,
         VK_PIPELINE_BIND_POINT_GRAPHICS);
   }

   if (pBindDescriptorBufferEmbeddedSamplersInfo->stageFlags &
       TU_SHADER_STAGE_ALL_RT) {
      tu_bind_descriptor_buffer_embedded_samplers(
         cmd, pBindDescriptorBufferEmbeddedSamplersInfo,
         VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
   }
}

static VkResult
tu_push_descriptor_set_update_layout(struct tu_device *device,
                                     struct tu_descriptor_set *set,
                                     struct tu_descriptor_set_layout *layout)
{
   if (set->layout == layout)
      return VK_SUCCESS;

   if (set->layout)
      vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
   vk_descriptor_set_layout_ref(&layout->vk);
   set->layout = layout;

   if (set->host_size < layout->size) {
      void *new_buf =
         vk_realloc(&device->vk.alloc, set->mapped_ptr, layout->size, 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!new_buf)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      set->mapped_ptr = static_cast<uint32_t *>(new_buf);
      set->host_size = layout->size;
   }
   return VK_SUCCESS;
}

template <chip CHIP>
static void
tu_push_descriptor_set(struct tu_cmd_buffer *cmd,
                       const VkPushDescriptorSetInfoKHR *info,
                       VkPipelineBindPoint bind_point)
{
   VK_FROM_HANDLE(tu_pipeline_layout, pipe_layout, info->layout);
   struct tu_descriptor_set_layout *layout =
      pipe_layout->set[info->set].layout;
   struct tu_descriptor_set *set =
      &tu_get_descriptors_state(cmd, bind_point)->push_set;

   struct tu_cs_memory set_mem;
   VkResult result = tu_cs_alloc(&cmd->sub_cs,
                                 DIV_ROUND_UP(layout->size, FDL6_TEX_CONST_DWORDS * 4),
                                 FDL6_TEX_CONST_DWORDS, &set_mem);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   result = tu_push_descriptor_set_update_layout(cmd->device, set, layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_update_descriptor_sets<CHIP>(cmd->device, tu_descriptor_set_to_handle(set),
                                   info->descriptorWriteCount,
                                   info->pDescriptorWrites, 0, NULL);

   memcpy(set_mem.map, set->mapped_ptr, layout->size);
   set->va = set_mem.iova;

   const VkDescriptorSet desc_set[] = { tu_descriptor_set_to_handle(set) };
   vk_common_CmdBindDescriptorSets(tu_cmd_buffer_to_handle(cmd), bind_point,
                                   info->layout, info->set, 1, desc_set, 0,
                                   NULL);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      tu_push_descriptor_set<CHIP>(cmd, pPushDescriptorSetInfo,
                                   VK_PIPELINE_BIND_POINT_COMPUTE);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      tu_push_descriptor_set<CHIP>(cmd, pPushDescriptorSetInfo,
                                   VK_PIPELINE_BIND_POINT_GRAPHICS);
   }

   if (pPushDescriptorSetInfo->stageFlags & TU_SHADER_STAGE_ALL_RT) {
      tu_push_descriptor_set<CHIP>(cmd, pPushDescriptorSetInfo,
                                   VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
   }
}
TU_GENX(tu_CmdPushDescriptorSet2KHR);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfoKHR
      *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_pipeline_layout, pipe_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);
   VK_FROM_HANDLE(
      tu_descriptor_update_template, templ,
      pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   struct tu_descriptor_set_layout *layout =
      pipe_layout->set[pPushDescriptorSetWithTemplateInfo->set].layout;
   struct tu_descriptor_set *set =
      &tu_get_descriptors_state(cmd, templ->bind_point)->push_set;

   struct tu_cs_memory set_mem;
   VkResult result = tu_cs_alloc(&cmd->sub_cs,
                                 DIV_ROUND_UP(layout->size, FDL6_TEX_CONST_DWORDS * 4),
                                 FDL6_TEX_CONST_DWORDS, &set_mem);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   result = tu_push_descriptor_set_update_layout(cmd->device, set, layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_update_descriptor_set_with_template<CHIP>(
      cmd->device, set,
      pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate,
      pPushDescriptorSetWithTemplateInfo->pData);

   memcpy(set_mem.map, set->mapped_ptr, layout->size);
   set->va = set_mem.iova;

   const VkDescriptorSet desc_set[] = { tu_descriptor_set_to_handle(set) };
   vk_common_CmdBindDescriptorSets(
      tu_cmd_buffer_to_handle(cmd), templ->bind_point,
      pPushDescriptorSetWithTemplateInfo->layout,
      pPushDescriptorSetWithTemplateInfo->set, 1, desc_set, 0, NULL);
}
TU_GENX(tu_CmdPushDescriptorSetWithTemplate2KHR);

template <chip CHIP>
static void
tu_bind_xfb_buffer_addr(struct tu_cmd_buffer *cmd,
                        struct tu_cs *cs,
                        uint32_t idx,
                        uint64_t iova,
                        uint32_t size)
{
   /* BUFFER_BASE is 32-byte aligned, add remaining offset to BUFFER_OFFSET */
   uint32_t offset = iova & 0x1f;
   iova &= ~static_cast<uint64_t>(0x1f);

   tu_cs_emit_regs(cs, VPC_SO_BUFFER_BASE(CHIP, idx, .qword = iova),
                   VPC_SO_BUFFER_SIZE(CHIP, idx, size + offset));

   cmd->state.streamout_offset[idx] = offset;
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer commandBuffer,
                                      uint32_t firstBinding,
                                      uint32_t bindingCount,
                                      const VkBuffer *pBuffers,
                                      const VkDeviceSize *pOffsets,
                                      const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   /* using COND_REG_EXEC for xfb commands matches the blob behavior
    * presumably there isn't any benefit using a draw state when the
    * condition is (SYSMEM | BINNING)
    */
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_SYSMEM |
                          CP_COND_REG_EXEC_0_BINNING);

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(tu_buffer, buf, pBuffers[i]);
      uint64_t iova = vk_buffer_address(&buf->vk, pOffsets[i]);
      uint32_t size = vk_buffer_range(&buf->vk, pOffsets[i],
                                      pSizes ? pSizes[i] : VK_WHOLE_SIZE);
      tu_bind_xfb_buffer_addr<CHIP>(cmd, cs, i + firstBinding, iova, size);
   }

   tu_cond_exec_end(cs);
}
TU_GENX(tu_CmdBindTransformFeedbackBuffersEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBindTransformFeedbackBuffers2EXT(VkCommandBuffer commandBuffer,
                                       uint32_t firstBinding,
                                       uint32_t bindingCount,
                                       const VkBindTransformFeedbackBuffer2InfoEXT *pBindingInfos)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_SYSMEM |
                          CP_COND_REG_EXEC_0_BINNING);

   for (uint32_t i = 0; i < bindingCount; i++) {
      uint64_t iova = pBindingInfos[i].addressRange.address;
      uint32_t size = iova ? MIN2(pBindingInfos[i].addressRange.size, UINT32_MAX) : 0;
      tu_bind_xfb_buffer_addr<CHIP>(cmd, cs, i + firstBinding, iova, size);
   }

   tu_cond_exec_end(cs);
}
TU_GENX(tu_CmdBindTransformFeedbackBuffers2EXT);

template <chip CHIP>
static void
tu_begin_xfb_counter_addr(struct tu_cmd_buffer *cmd,
                          struct tu_cs *cs,
                          uint32_t idx,
                          uint64_t counter_iova)
{
   uint32_t offset = cmd->state.streamout_offset[idx];

   cs->mem_to_reg(VPC_SO_BUFFER_OFFSET(CHIP, idx),
                  counter_iova,
                  { .cnt = 1, .wait_cache_flush = true });

   if (offset) {
      /* Without a WFI, CP_REG_RMW may read a stale value. */
      tu_cs_emit_wfi(cs);

      cs->rmw(VPC_SO_BUFFER_OFFSET(CHIP, idx), {
         .src1_add = true,
         .src0 = 0xffffffff,
         .src1 = offset,
      });
   }
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                                uint32_t firstCounterBuffer,
                                uint32_t counterBufferCount,
                                const VkBuffer *pCounterBuffers,
                                const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_SYSMEM |
                          CP_COND_REG_EXEC_0_BINNING);

   tu_cs_emit_regs(cs, VPC_SO_OVERRIDE(CHIP, false));

   /* TODO: only update offset for active buffers */
   for (uint32_t i = 0; i < IR3_MAX_SO_BUFFERS; i++)
      tu_cs_emit_regs(cs, VPC_SO_BUFFER_OFFSET(CHIP, i, cmd->state.streamout_offset[i]));

   for (uint32_t i = 0; i < (pCounterBuffers ? counterBufferCount : 0); i++) {
      uint32_t idx = firstCounterBuffer + i;
      uint64_t counter_buffer_offset = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0u;

      if (!pCounterBuffers[i])
         continue;

      VK_FROM_HANDLE(tu_buffer, buf, pCounterBuffers[i]);
      tu_begin_xfb_counter_addr<CHIP>(cmd, cs, idx,
                                      vk_buffer_address(&buf->vk, counter_buffer_offset));
   }

   tu_cond_exec_end(cs);
}
TU_GENX(tu_CmdBeginTransformFeedbackEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginTransformFeedback2EXT(VkCommandBuffer commandBuffer,
                                 uint32_t firstCounterRange,
                                 uint32_t counterRangeCount,
                                 const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfos)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_SYSMEM |
                          CP_COND_REG_EXEC_0_BINNING);

   tu_cs_emit_regs(cs, VPC_SO_OVERRIDE(CHIP, false));

   for (uint32_t i = 0; i < IR3_MAX_SO_BUFFERS; i++)
      tu_cs_emit_regs(cs, VPC_SO_BUFFER_OFFSET(CHIP, i, cmd->state.streamout_offset[i]));

   for (uint32_t i = 0; i < (pCounterInfos ? counterRangeCount : 0); i++) {
      uint64_t counter_iova = pCounterInfos[i].addressRange.address;
      if (!counter_iova)
         continue;

      tu_begin_xfb_counter_addr<CHIP>(cmd, cs, firstCounterRange + i,
                                      counter_iova);
   }

   tu_cond_exec_end(cs);
}
TU_GENX(tu_CmdBeginTransformFeedback2EXT);

template <chip CHIP>
static void
tu_end_xfb_counter_addr(struct tu_cmd_buffer *cmd,
                        struct tu_cs *cs,
                        uint32_t idx,
                        uint64_t counter_iova)
{
   uint32_t offset = cmd->state.streamout_offset[idx];

   /* VPC_SO_FLUSH_BASE has dwords counter, but counter should be in bytes */
   cs->mem_to_reg(tu_scratch_reg<CHIP>(0), global_iova_arr(cmd, flush_base, idx),
                  { .one_reg_wr = true, .shift_by_2 = CHIP == A6XX, .wait_cache_flush = true });

   if (offset) {
      cs->rmw(tu_scratch_reg<CHIP>(0), {
         .src1_add = true,
         .src0 = 0xffffffff,
         .src1 = -offset,
      });
   }

   cs->reg_to_mem(counter_iova, tu_scratch_reg<CHIP>(0));
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdEndTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                              uint32_t firstCounterBuffer,
                              uint32_t counterBufferCount,
                              const VkBuffer *pCounterBuffers,
                              const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_SYSMEM |
                          CP_COND_REG_EXEC_0_BINNING);

   tu_cs_emit_regs(cs, VPC_SO_OVERRIDE(CHIP, true));

   /* TODO: only flush buffers that need to be flushed */
   for (uint32_t i = 0; i < IR3_MAX_SO_BUFFERS; i++) {
      /* note: FLUSH_BASE is always the same, so it could go in init_hw()? */
      tu_cs_emit_regs(cs, VPC_SO_FLUSH_BASE(CHIP, i, .qword = global_iova_arr(cmd, flush_base, i)));
      tu_emit_event_write<CHIP>(cmd, cs, static_cast<enum fd_gpu_event>(FD_FLUSH_SO_0 + i));
   }

   for (uint32_t i = 0; i < (pCounterBuffers ? counterBufferCount : 0); i++) {
      uint32_t idx = firstCounterBuffer + i;
      uint64_t counter_buffer_offset = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0u;

      if (!pCounterBuffers[i])
         continue;

      VK_FROM_HANDLE(tu_buffer, buf, pCounterBuffers[i]);
      tu_end_xfb_counter_addr<CHIP>(cmd, cs, idx,
                                    vk_buffer_address(&buf->vk, counter_buffer_offset));
   }

   tu_cond_exec_end(cs);

   cmd->state.rp.xfb_used = true;
}
TU_GENX(tu_CmdEndTransformFeedbackEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdEndTransformFeedback2EXT(VkCommandBuffer commandBuffer,
                               uint32_t firstCounterRange,
                               uint32_t counterRangeCount,
                               const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfos)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_SYSMEM |
                          CP_COND_REG_EXEC_0_BINNING);

   tu_cs_emit_regs(cs, VPC_SO_OVERRIDE(CHIP, true));

   for (uint32_t i = 0; i < IR3_MAX_SO_BUFFERS; i++) {
      tu_cs_emit_regs(cs, VPC_SO_FLUSH_BASE(CHIP, i, .qword = global_iova_arr(cmd, flush_base, i)));
      tu_emit_event_write<CHIP>(cmd, cs, static_cast<enum fd_gpu_event>(FD_FLUSH_SO_0 + i));
   }

   for (uint32_t i = 0; i < (pCounterInfos ? counterRangeCount : 0); i++) {
      uint64_t counter_iova = pCounterInfos[i].addressRange.address;
      if (!counter_iova)
         continue;

      tu_end_xfb_counter_addr<CHIP>(cmd, cs, firstCounterRange + i,
                                    counter_iova);
   }

   tu_cond_exec_end(cs);

   cmd->state.rp.xfb_used = true;
}
TU_GENX(tu_CmdEndTransformFeedback2EXT);

VKAPI_ATTR void VKAPI_CALL
tu_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   memcpy(reinterpret_cast<char *>(cmd->push_constants) + pPushConstantsInfo->offset,
          pPushConstantsInfo->pValues, pPushConstantsInfo->size);
   cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindSamplerHeapEXT(VkCommandBuffer commandBuffer,
                         const VkBindHeapInfoEXT *pBindInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   uint64_t addr = pBindInfo ? pBindInfo->heapRange.address : 0;

   tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS)->sampler_heap_iova = addr;
   tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_COMPUTE)->sampler_heap_iova = addr;
   tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR)->sampler_heap_iova = addr;
   cmd->state.dirty |= TU_CMD_DIRTY_DESC_SETS | TU_CMD_DIRTY_CS_ALL;
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindResourceHeapEXT(VkCommandBuffer commandBuffer,
                          const VkBindHeapInfoEXT *pBindInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   uint64_t addr = pBindInfo ? pBindInfo->heapRange.address : 0;

   tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS)->resource_heap_iova = addr;
   tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_COMPUTE)->resource_heap_iova = addr;
   tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR)->resource_heap_iova = addr;
   cmd->state.dirty |= TU_CMD_DIRTY_DESC_SETS | TU_CMD_DIRTY_CS_ALL |
                       TU_CMD_DIRTY_SHADER_CONSTS;
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdPushDataEXT(VkCommandBuffer commandBuffer,
                  const VkPushDataInfoEXT *pPushDataInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   if (pPushDataInfo->data.size > 0) {
      memcpy(reinterpret_cast<char *>(cmd->push_constants) + pPushDataInfo->offset,
             pPushDataInfo->data.address, pPushDataInfo->data.size);
      cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;
   }
}

/* Clean everything which has been made available but we haven't actually
 * cleaned yet.
 */
static void
tu_clean_all_pending(struct tu_cache_state *cache)
{
   cache->flush_bits |= cache->pending_flush_bits & TU_CMD_FLAG_ALL_CLEAN;
   cache->pending_flush_bits &= ~TU_CMD_FLAG_ALL_CLEAN;
}

template <chip CHIP>
VKAPI_ATTR VkResult VKAPI_CALL
tu_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);

   /* We currently flush CCU at the end of the command buffer, like
    * what the blob does. There's implicit synchronization around every
    * vkQueueSubmit, but the kernel only flushes the UCHE, and we don't
    * know yet if this command buffer will be the last in the submit so we
    * have to defensively flush everything else.
    *
    * TODO: We could definitely do better than this, since these flushes
    * aren't required by Vulkan, but we'd need kernel support to do that.
    * Ideally, we'd like the kernel to flush everything afterwards, so that we
    * wouldn't have to do any flushes here, and when submitting multiple
    * command buffers there wouldn't be any unnecessary flushes in between.
    */
   if (cmd_buffer->state.pass) {
      tu_clean_all_pending(&cmd_buffer->state.renderpass_cache);
      tu_emit_cache_flush_renderpass<CHIP>(cmd_buffer);
   }

   /* A suspended chain is rendered after cs, so in order to not lose the flushes - do them here. */
   if (!cmd_buffer->state.pass ||
       cmd_buffer->state.suspend_resume == SR_IN_CHAIN ||
       cmd_buffer->state.suspend_resume == SR_IN_CHAIN_AFTER_PRE_CHAIN) {
      tu_clean_all_pending(&cmd_buffer->state.cache);
      cmd_buffer->state.cache.flush_bits |=
         TU_CMD_FLAG_CCU_CLEAN_COLOR |
         TU_CMD_FLAG_CCU_CLEAN_DEPTH;
      tu_emit_cache_flush<CHIP>(cmd_buffer);
   }

   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      struct u_trace_address addr_preempt_latency = {};
      addr_preempt_latency.offset = global_iova(cmd_buffer, max_preemption_latency);

      struct u_trace_address addr_preempt_latency_rp_hash = {};
      addr_preempt_latency_rp_hash.offset = global_iova(cmd_buffer, max_preemption_latency_rp_hash);

      trace_end_cmd_buffer(&cmd_buffer->trace, &cmd_buffer->cs, cmd_buffer, addr_preempt_latency, addr_preempt_latency_rp_hash);

      cmd_buffer->autotune_ctx.snapshot_preempt_data(&cmd_buffer->cs);
   } else {
      trace_end_secondary_cmd_buffer(
         cmd_buffer->state.pass ? &cmd_buffer->rp_trace : &cmd_buffer->trace,
         cmd_buffer->state.pass ? &cmd_buffer->draw_cs : &cmd_buffer->cs);
   }

   if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS))
      tu_cmd_buffer_status_gpu_write(cmd_buffer, TU_CMD_BUFFER_STATUS_IDLE);

   tu_cs_end(&cmd_buffer->cs);
   tu_cs_end(&cmd_buffer->draw_cs);
   tu_cs_end(&cmd_buffer->draw_epilogue_cs);

   for (struct tu_cs *cs : { &cmd_buffer->cs, &cmd_buffer->draw_cs, &cmd_buffer->draw_epilogue_cs,
                             &cmd_buffer->tile_store_cs, &cmd_buffer->sub_cs }) {
      VkResult result = tu_cs_get_status(cs);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd_buffer->vk, result);
         break;
      }
   }

   return vk_command_buffer_end(&cmd_buffer->vk);
}
TU_GENX(tu_EndCommandBuffer);

static void
tu_bind_vs(struct tu_cmd_buffer *cmd, struct tu_shader *vs)
{
   if (cmd->state.shaders[MESA_SHADER_VERTEX] != vs) {
      cmd->state.shaders[MESA_SHADER_VERTEX] = vs;
      cmd->state.dirty |= TU_CMD_DIRTY_VS;
   }
}

static void
tu_bind_tcs(struct tu_cmd_buffer *cmd, struct tu_shader *tcs)
{
   if (cmd->state.shaders[MESA_SHADER_TESS_CTRL] != tcs) {
      cmd->state.shaders[MESA_SHADER_TESS_CTRL] = tcs;
      cmd->state.dirty |= TU_CMD_DIRTY_TCS;
   }
}

static void
tu_bind_tes(struct tu_cmd_buffer *cmd, struct tu_shader *tes)
{
   if (cmd->state.shaders[MESA_SHADER_TESS_EVAL] != tes) {
      cmd->state.shaders[MESA_SHADER_TESS_EVAL] = tes;
      cmd->state.dirty |= TU_CMD_DIRTY_TES;

      if (!cmd->state.tess_params.valid ||
          cmd->state.tess_params.output_upper_left !=
          tes->tes.tess_output_upper_left ||
          cmd->state.tess_params.output_lower_left !=
          tes->tes.tess_output_lower_left ||
          cmd->state.tess_params.spacing != tes->tes.tess_spacing) {
         cmd->state.tess_params.output_upper_left =
            tes->tes.tess_output_upper_left;
         cmd->state.tess_params.output_lower_left =
            tes->tes.tess_output_lower_left;
         cmd->state.tess_params.spacing = tes->tes.tess_spacing;
         cmd->state.tess_params.valid = true;
         cmd->state.dirty |= TU_CMD_DIRTY_TESS_PARAMS;
      }
   }
}

static void
tu_bind_gs(struct tu_cmd_buffer *cmd, struct tu_shader *gs)
{
   cmd->state.shaders[MESA_SHADER_GEOMETRY] = gs;
}

static void
tu_bind_fs(struct tu_cmd_buffer *cmd, struct tu_shader *fs)
{
   if (cmd->state.shaders[MESA_SHADER_FRAGMENT] != fs) {
      cmd->state.shaders[MESA_SHADER_FRAGMENT] = fs;
      cmd->state.dirty |= TU_CMD_DIRTY_LRZ | TU_CMD_DIRTY_FS;
   }
}

/* We cannot do this only at pipeline bind time since pipeline
 * could have been bound at any time before current renderpass,
 * e.g. in the previous renderpass.
 */
static void
tu_pipeline_update_rp_state(struct tu_cmd_state *cmd_state)
{
   if (cmd_state->pipeline_disable_gmem &&
       !cmd_state->rp.disable_gmem) {
      /* VK_EXT_attachment_feedback_loop_layout allows feedback loop to involve
       * not only input attachments but also sampled images or image resources.
       * But we cannot just patch gmem for image in the descriptors.
       *
       * At the moment, in context of DXVK, it is expected that only a few
       * drawcalls in a frame would use feedback loop and they would be wrapped
       * in their own renderpasses, so it should be ok to force sysmem.
       *
       * However, there are two further possible optimizations if need would
       * arise for other translation layer:
       * - Tiling could be enabled if we ensure that there is no barrier in
       *   the renderpass;
       * - Check that both pipeline and attachments agree that feedback loop
       *   is needed.
       */
      perf_debug(
         cmd->device,
         "Disabling gmem due to VK_EXT_attachment_feedback_loop_layout");
      cmd_state->rp.disable_gmem = true;
      cmd_state->rp.force_render_mode_reason =
         "VK_EXT_attachment_feedback_loop_layout may involve textures";
   }

   if (cmd_state->pipeline_sysmem_single_prim_mode &&
       !cmd_state->rp.sysmem_single_prim_mode) {
      perf_debug(cmd->device, "single_prim_mode due to pipeline settings");
      cmd_state->rp.sysmem_single_prim_mode = true;
   }

   if (cmd_state->pipeline_has_tess) {
      cmd_state->rp.has_tess = true;
   }
   if (cmd_state->pipeline_has_mesh) {
      cmd_state->rp.has_mesh = true;
   }
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindPipeline(VkCommandBuffer commandBuffer,
                   VkPipelineBindPoint pipelineBindPoint,
                   VkPipeline _pipeline)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_pipeline, pipeline, _pipeline);

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
      struct tu_ray_tracing_pipeline *rt = tu_pipeline_to_ray_tracing(pipeline);
      cmd->state.rt_pipeline = rt;
      cmd->state.dirty |= TU_CMD_DIRTY_RT_DESC_SETS;
      return;
   }

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
      struct tu_shader *prev = cmd->state.shaders[MESA_SHADER_COMPUTE];
      struct tu_shader *next = pipeline->shaders[MESA_SHADER_COMPUTE];
      if ((prev && prev->const_state.uses_descriptor_heaps) ||
          next->const_state.uses_descriptor_heaps) {
         cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
      }
      cmd->state.shaders[MESA_SHADER_COMPUTE] = next;
      tu_cs_emit_state_ib(&cmd->cs, next->state);
      cmd->state.compute_load_state = pipeline->load_state;
      return;
   }

   assert(pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS);

   struct tu_graphics_pipeline *gfx_pipeline = tu_pipeline_to_graphics(pipeline);
   cmd->state.dirty |= TU_CMD_DIRTY_DESC_SETS | TU_CMD_DIRTY_SHADER_CONSTS |
                       TU_CMD_DIRTY_VS_PARAMS | TU_CMD_DIRTY_PROGRAM;

   tu_bind_vs(cmd, pipeline->shaders[MESA_SHADER_VERTEX]);
   tu_bind_tcs(cmd, pipeline->shaders[MESA_SHADER_TESS_CTRL]);
   tu_bind_tes(cmd, pipeline->shaders[MESA_SHADER_TESS_EVAL]);
   tu_bind_gs(cmd, pipeline->shaders[MESA_SHADER_GEOMETRY]);
   tu_bind_fs(cmd, pipeline->shaders[MESA_SHADER_FRAGMENT]);
   cmd->state.shaders[MESA_SHADER_TASK] = pipeline->shaders[MESA_SHADER_TASK];
   cmd->state.shaders[MESA_SHADER_MESH] = pipeline->shaders[MESA_SHADER_MESH];

   /* We precompile static state and count it as dynamic, so we have to
    * manually clear bitset that tells which dynamic state is set, in order to
    * make sure that future dynamic state will be emitted. The issue is that
    * framework remembers only a past REAL dynamic state and compares a new
    * dynamic state against it, and not against our static state masquaraded
    * as dynamic.
    */
   BITSET_ANDNOT(cmd->vk.dynamic_graphics_state.set,
                 cmd->vk.dynamic_graphics_state.set,
                 pipeline->static_state_mask);

   vk_cmd_set_dynamic_graphics_state(&cmd->vk,
                                     &gfx_pipeline->dynamic_state);
   cmd->state.program = &pipeline->program;

   cmd->state.load_state = pipeline->load_state;
   cmd->state.prim_order_gmem = pipeline->prim_order.state_gmem;
   cmd->state.pipeline_sysmem_single_prim_mode = pipeline->prim_order.sysmem_single_prim_mode;
   cmd->state.pipeline_has_tess = pipeline->active_stages & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
   cmd->state.pipeline_has_mesh = (pipeline->shaders[MESA_SHADER_MESH] != NULL);
   if (cmd->state.pipeline_has_mesh) {
      cmd->state.dirty &= ~TU_CMD_DIRTY_VS_PARAMS;
      cmd->state.vs_params = (struct tu_draw_state) {};
      cmd->state.vertex_buffers = (struct tu_draw_state) {};
      cmd->state.dynamic_state[TU_DYNAMIC_STATE_VERTEX_INPUT] = (struct tu_draw_state) {};
      cmd->state.dynamic_state[TU_DYNAMIC_STATE_VB_STRIDE] = (struct tu_draw_state) {};
      cmd->state.dynamic_state[TU_DYNAMIC_STATE_PATCH_CONTROL_POINTS] = (struct tu_draw_state) {};
   }
   cmd->state.pipeline_disable_gmem = gfx_pipeline->feedback_loop_may_involve_textures;

   tu_pipeline_update_rp_state(&cmd->state);

   if (pipeline->lrz_blend.valid) {
      if (cmd->state.lrz_blend_status !=
          pipeline->lrz_blend.lrz_blend_status) {
         cmd->state.lrz_blend_status = pipeline->lrz_blend.lrz_blend_status;
         cmd->state.dirty |= TU_CMD_DIRTY_LRZ;
      }
   }
   cmd->state.pipeline_blend_lrz = pipeline->lrz_blend.valid;

   if (pipeline->disable_fs.valid) {
      if (cmd->state.disable_fs != pipeline->disable_fs.disable_fs) {
         cmd->state.disable_fs = pipeline->disable_fs.disable_fs;
         cmd->state.dirty |= TU_CMD_DIRTY_RAST | TU_CMD_DIRTY_LRZ;
      }
   }
   cmd->state.pipeline_disable_fs = pipeline->disable_fs.valid;

   if (pipeline->bandwidth.valid)
      cmd->state.bandwidth = pipeline->bandwidth;
   cmd->state.pipeline_bandwidth = pipeline->bandwidth.valid;

   /* Ignore pipeline's enabled depth/stencil state if render pass doesn't provide
    * depth/stencil attachments, or if pipeline was bound outside of renderpass.
    * That way the correct state can be computed based on the presence of the
    * relevant attachments.
    */
   uint32_t set_state_mask = pipeline->set_state_mask;
   if (cmd->vk.dynamic_graphics_state.ds.depth.test_enable &&
       (!cmd->state.pass || !(cmd->state.vk_rp.attachments & MESA_VK_RP_ATTACHMENT_DEPTH_BIT)))
      set_state_mask &= ~(1u << TU_DYNAMIC_STATE_RB_DEPTH_CNTL);
   if (cmd->vk.dynamic_graphics_state.ds.stencil.test_enable &&
       (!cmd->state.pass || !(cmd->state.vk_rp.attachments & MESA_VK_RP_ATTACHMENT_STENCIL_BIT)))
      set_state_mask &= ~(1u << TU_DYNAMIC_STATE_DS);

   /* note: this also avoids emitting draw states before renderpass clears,
    * which may use the 3D clear path (for MSAA cases)
    */
   if (!(cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      struct tu_cs *cs = &cmd->draw_cs;

      tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3 * (10 + util_bitcount(set_state_mask)));
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_PROGRAM_CONFIG, pipeline->program.config_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS, pipeline->program.vs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_BINNING, pipeline->program.vs_binning_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_HS, pipeline->program.hs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DS, pipeline->program.ds_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_GS, pipeline->program.gs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_GS_BINNING, pipeline->program.gs_binning_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_FS, pipeline->program.fs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VPC, pipeline->program.vpc_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_PRIM_MODE_GMEM, pipeline->prim_order.state_gmem);

      u_foreach_bit(i, set_state_mask)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DYNAMIC + i, pipeline->dynamic_state[i]);
   }

   if (cmd->state.pipeline_draw_states & ~set_state_mask)
      BITSET_SET_RANGE(cmd->vk.dynamic_graphics_state.dirty, 0,
                       MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX - 1);

   cmd->state.pipeline_draw_states = set_state_mask;
   u_foreach_bit(i, set_state_mask)
      cmd->state.dynamic_state[i] = pipeline->dynamic_state[i];

   if (pipeline->shaders[MESA_SHADER_FRAGMENT]->fs.has_fdm !=
       cmd->state.has_fdm) {
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;
      cmd->state.has_fdm =
         pipeline->shaders[MESA_SHADER_FRAGMENT]->fs.has_fdm;
   }

   if (pipeline->program.per_layer_viewport != cmd->state.per_layer_viewport ||
       pipeline->shaders[MESA_SHADER_FRAGMENT]->fs.max_fdm_layers !=
       cmd->state.max_fdm_layers) {
      cmd->state.per_layer_viewport = pipeline->program.per_layer_viewport;
      cmd->state.max_fdm_layers =
         pipeline->shaders[MESA_SHADER_FRAGMENT]->fs.max_fdm_layers;
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;
   }

   if (pipeline->program.per_view_viewport != cmd->state.per_view_viewport ||
       pipeline->program.fake_single_viewport != cmd->state.fake_single_viewport) {
      cmd->state.per_view_viewport = pipeline->program.per_view_viewport;
      cmd->state.fake_single_viewport =
         pipeline->program.fake_single_viewport;
      cmd->state.dirty |= TU_CMD_DIRTY_PER_VIEW_VIEWPORT;
   }

   if (gfx_pipeline->feedback_loops != cmd->state.pipeline_feedback_loops) {
      cmd->state.pipeline_feedback_loops = gfx_pipeline->feedback_loops;
      cmd->state.dirty |= TU_CMD_DIRTY_FEEDBACK_LOOPS | TU_CMD_DIRTY_LRZ;
   }

   if (pipeline->program.writes_shading_rate !=
          cmd->state.pipeline_writes_shading_rate ||
       pipeline->program.reads_shading_rate !=
          cmd->state.pipeline_reads_shading_rate) {
      cmd->state.pipeline_writes_shading_rate =
         pipeline->program.writes_shading_rate;
      cmd->state.pipeline_reads_shading_rate =
         pipeline->program.reads_shading_rate;
      cmd->state.dirty |= TU_CMD_DIRTY_SHADING_RATE;
   }

   bool raster_order_attachment_access =
      pipeline->output.raster_order_attachment_access ||
      pipeline->ds.raster_order_attachment_access;
   if (!cmd->state.raster_order_attachment_access_valid ||
       raster_order_attachment_access !=
       cmd->state.raster_order_attachment_access) {
      cmd->state.raster_order_attachment_access =
         raster_order_attachment_access;
      cmd->state.dirty |= TU_CMD_DIRTY_RAST_ORDER;
      cmd->state.raster_order_attachment_access_valid = true;
   }
}

template <chip CHIP>
void
tu_flush_for_access(struct tu_device *dev,
                    struct tu_cache_state *cache,
                    enum tu_cmd_access_mask src_mask,
                    enum tu_cmd_access_mask dst_mask)
{
   BITMASK_ENUM(tu_cmd_flush_bits) flush_bits = 0;

   if (src_mask & TU_ACCESS_SYSMEM_WRITE) {
      cache->pending_flush_bits |= TU_CMD_FLAG_ALL_INVALIDATE;
   }

   if (src_mask & TU_ACCESS_CP_WRITE) {
      /* Flush the CP write queue.
       */
      cache->pending_flush_bits |=
         TU_CMD_FLAG_WAIT_MEM_WRITES |
         TU_CMD_FLAG_ALL_INVALIDATE;
   }

#define SRC_FLUSH(domain, clean, invalidate) \
   if (src_mask & TU_ACCESS_##domain##_WRITE) {                      \
      cache->pending_flush_bits |= TU_CMD_FLAG_##clean |             \
         (TU_CMD_FLAG_ALL_INVALIDATE & ~TU_CMD_FLAG_##invalidate);   \
   }

   SRC_FLUSH(UCHE, CACHE_CLEAN, CACHE_INVALIDATE)
   SRC_FLUSH(CCU_COLOR, CCU_CLEAN_COLOR, CCU_INVALIDATE_COLOR)
   SRC_FLUSH(CCU_DEPTH, CCU_CLEAN_DEPTH, CCU_INVALIDATE_DEPTH)

#undef SRC_FLUSH

#define SRC_INCOHERENT_FLUSH(domain, clean, invalidate)              \
   if (src_mask & TU_ACCESS_##domain##_INCOHERENT_WRITE) {           \
      flush_bits |= TU_CMD_FLAG_##clean;                             \
      cache->pending_flush_bits |=                                   \
         (TU_CMD_FLAG_ALL_INVALIDATE & ~TU_CMD_FLAG_##invalidate);   \
   }

   SRC_INCOHERENT_FLUSH(CCU_COLOR, CCU_CLEAN_COLOR, CCU_INVALIDATE_COLOR)
   SRC_INCOHERENT_FLUSH(CCU_DEPTH, CCU_CLEAN_DEPTH, CCU_INVALIDATE_DEPTH)
   SRC_INCOHERENT_FLUSH(UCHE, CACHE_CLEAN, CACHE_INVALIDATE)

#undef SRC_INCOHERENT_FLUSH

   /* Treat host & sysmem write accesses the same, since the kernel implicitly
    * drains the queue before signalling completion to the host.
    */
   if (dst_mask & (TU_ACCESS_SYSMEM_READ | TU_ACCESS_SYSMEM_WRITE)) {
      flush_bits |= cache->pending_flush_bits & TU_CMD_FLAG_ALL_CLEAN;
   }

#define DST_FLUSH(domain, clean, invalidate) \
   if (dst_mask & (TU_ACCESS_##domain##_READ |                 \
                   TU_ACCESS_##domain##_WRITE)) {              \
      flush_bits |= cache->pending_flush_bits &                \
         (TU_CMD_FLAG_##invalidate |                           \
          (TU_CMD_FLAG_ALL_CLEAN & ~TU_CMD_FLAG_##clean));     \
   }

   DST_FLUSH(UCHE, CACHE_CLEAN, CACHE_INVALIDATE)
   DST_FLUSH(CCU_COLOR, CCU_CLEAN_COLOR, CCU_INVALIDATE_COLOR)
   DST_FLUSH(CCU_DEPTH, CCU_CLEAN_DEPTH, CCU_INVALIDATE_DEPTH)

#undef DST_FLUSH

#define DST_INCOHERENT_FLUSH(domain, flush, invalidate) \
   if (dst_mask & (TU_ACCESS_##domain##_INCOHERENT_READ |      \
                   TU_ACCESS_##domain##_INCOHERENT_WRITE)) {   \
      flush_bits |= TU_CMD_FLAG_##invalidate |                 \
          (cache->pending_flush_bits &                         \
           (TU_CMD_FLAG_ALL_CLEAN & ~TU_CMD_FLAG_##flush));    \
   }

   DST_INCOHERENT_FLUSH(CCU_COLOR, CCU_CLEAN_COLOR, CCU_INVALIDATE_COLOR)
   DST_INCOHERENT_FLUSH(CCU_DEPTH, CCU_CLEAN_DEPTH, CCU_INVALIDATE_DEPTH)
   DST_INCOHERENT_FLUSH(UCHE, CACHE_CLEAN, CACHE_INVALIDATE)

   if (dst_mask & TU_ACCESS_BINDLESS_DESCRIPTOR_READ) {
      flush_bits |= TU_CMD_FLAG_BINDLESS_DESCRIPTOR_INVALIDATE;
   }

   /* There are multiple incoherent copies of CCHE, so any read through it may
    * require invalidating it and we cannot optimize away invalidates.
    */
   if (dst_mask & TU_ACCESS_CCHE_READ) {
      flush_bits |= TU_CMD_FLAG_CCHE_INVALIDATE;
   }

   if (dst_mask & TU_ACCESS_UCHE_READ_GMEM) {
      /* When available (A7XX gen2+), use SUBPASS_FENCE (SUBPASS_SLICE_FENCE on a8xx)
       * which guarantees accesses for GMEM accesses through UCHE instead of
       * invalidating all of UCHE.
       */
      if (dev->physical_device->info->props.has_subpass_fence) {
         flush_bits |= TU_CMD_FLAG_CACHE_INVALIDATE_GMEM;
      } else {
         flush_bits |= TU_CMD_FLAG_CACHE_INVALIDATE;
      }
   }

   /* The blit cache is a special case dependency between CP_EVENT_WRITE::BLIT
    * (from GMEM loads/clears) to any GMEM attachment reads done via the UCHE
    * (Eg: Input attachments/CP_BLIT) which needs an explicit BLIT_CACHE_CLEAN
    * for the event blit writes to land, it has the following properties:
    * - Set on reads rather than on writes, like flushes.
    * - Not executed automatically if pending, like invalidates.
    * - Pending bits passed through to secondary command buffers, if they're
    *   continuing the render pass.
    */
   if (src_mask & TU_ACCESS_BLIT_WRITE_GMEM) {
      cache->pending_flush_bits |= TU_CMD_FLAG_BLIT_CACHE_CLEAN;
   }

   if ((dst_mask & TU_ACCESS_UCHE_READ_GMEM) &&
       (cache->pending_flush_bits & TU_CMD_FLAG_BLIT_CACHE_CLEAN)) {
      flush_bits |= TU_CMD_FLAG_BLIT_CACHE_CLEAN;
   }

   /* Nothing writes through the RTU cache so there's no point trying to
    * optimize this. Just always invalidate.
    */
   if (dst_mask & TU_ACCESS_RTU_READ)
      flush_bits |= TU_CMD_FLAG_RTU_INVALIDATE;

#undef DST_INCOHERENT_FLUSH

   cache->flush_bits |= flush_bits;
   cache->pending_flush_bits &= ~flush_bits;
}
TU_GENX(tu_flush_for_access);

/* When translating Vulkan access flags to which cache is accessed
 * (CCU/UCHE/sysmem), we should take into account both the access flags and
 * the stage so that accesses with MEMORY_READ_BIT/MEMORY_WRITE_BIT + a
 * specific stage return something sensible. The specification for
 * VK_KHR_synchronization2 says that we should do this:
 *
 *    Additionally, scoping the pipeline stages into the barrier structs
 *    allows the use of the MEMORY_READ and MEMORY_WRITE flags without
 *    sacrificing precision. The per-stage access flags should be used to
 *    disambiguate specific accesses in a given stage or set of stages - for
 *    instance, between uniform reads and sampling operations.
 *
 * Note that while in all known cases the stage is actually enough, we should
 * still narrow things down based on the access flags to handle "old-style"
 * barriers that may specify a wider range of stages but more precise access
 * flags. These helpers allow us to do both.
 */

static bool
filter_read_access(VkAccessFlags2 flags, VkPipelineStageFlags2 stages,
                   VkAccessFlags2 tu_flags, VkPipelineStageFlags2 tu_stages)
{
   return (flags & (tu_flags | VK_ACCESS_2_MEMORY_READ_BIT)) &&
      (stages & (tu_stages | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));
}

static bool
filter_write_access(VkAccessFlags2 flags, VkPipelineStageFlags2 stages,
                    VkAccessFlags2 tu_flags, VkPipelineStageFlags2 tu_stages)
{
   return (flags & (tu_flags | VK_ACCESS_2_MEMORY_WRITE_BIT)) &&
      (stages & (tu_stages | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));
}

static bool
gfx_read_access(VkAccessFlags2 flags, VkPipelineStageFlags2 stages,
                VkAccessFlags2 tu_flags, VkPipelineStageFlags2 tu_stages)
{
   return filter_read_access(flags, stages, tu_flags,
                             tu_stages | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
}

static bool
gfx_write_access(VkAccessFlags2 flags, VkPipelineStageFlags2 stages,
                 VkAccessFlags2 tu_flags, VkPipelineStageFlags2 tu_stages)
{
   return filter_write_access(flags, stages, tu_flags,
                              tu_stages | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
}

static enum tu_cmd_access_mask
vk2tu_access(VkAccessFlags2 flags, VkAccessFlags3KHR flags2,
             VkPipelineStageFlags2 stages, bool image_only, bool gmem,
             bool sparse_aliasing)
{
   BITMASK_ENUM(tu_cmd_access_mask) mask = 0;

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
                       VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
                       VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT |
                       VK_ACCESS_2_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                       VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
                       VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
                       VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT |
                       VK_PIPELINE_STAGE_2_HOST_BIT)) {
      mask |= TU_ACCESS_SYSMEM_READ;
      if (gfx_read_access(flags, stages,
                          VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                          VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT,
                          VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                          VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT))
         mask |= TU_ACCESS_CCHE_READ;
   }

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
                        VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT))
      mask |= TU_ACCESS_CP_WRITE;

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_HOST_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_HOST_BIT))
      mask |= TU_ACCESS_SYSMEM_WRITE;

#define SHADER_STAGES \
   (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | \
    VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT | \
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR)


   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_INDEX_READ_BIT |
                       VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                       VK_ACCESS_2_UNIFORM_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT,
                       VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                       VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                       VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |
                       VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT |
                       SHADER_STAGES)) {
      if (sparse_aliasing)
         mask |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         mask |= TU_ACCESS_UCHE_READ;
      mask |= TU_ACCESS_CCHE_READ;
   }

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                       SHADER_STAGES))
       mask |= TU_ACCESS_UCHE_READ | TU_ACCESS_CCHE_READ | TU_ACCESS_RTU_READ;

   /* Reading the AS for copying involves doing CmdDispatchIndirect with the
    * copy size as a parameter, so it's read by the CP as well as a shader.
    */
   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR))
       mask |= TU_ACCESS_SYSMEM_READ | TU_ACCESS_UCHE_READ |
          TU_ACCESS_CCHE_READ;


   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
                       SHADER_STAGES)) {
       mask |= TU_ACCESS_UCHE_READ_GMEM;
   }

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT,
                       SHADER_STAGES)) {
      if (sparse_aliasing)
         mask |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         mask |= TU_ACCESS_UCHE_READ;
      mask |= TU_ACCESS_BINDLESS_DESCRIPTOR_READ |
              TU_ACCESS_CCHE_READ;
   }

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_SHADER_WRITE_BIT |
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                        VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
                        VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT,
                        VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
                        VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT |
                        SHADER_STAGES)) {
      if (sparse_aliasing)
         mask |= TU_ACCESS_UCHE_INCOHERENT_WRITE;
      else
         mask |= TU_ACCESS_UCHE_WRITE;
   }

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR))
       mask |= TU_ACCESS_UCHE_WRITE | TU_ACCESS_CP_WRITE;

   /* When using GMEM, the CCU is always flushed automatically to GMEM, and
    * then GMEM is flushed to sysmem. Furthermore, we already had to flush any
    * previous writes in sysmem mode when transitioning to GMEM. Therefore we
    * can ignore CCU and pretend that color attachments and transfers use
    * sysmem directly.
    */

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)) {
      if (gmem)
         mask |= TU_ACCESS_SYSMEM_READ;
      else
         mask |= TU_ACCESS_CCU_COLOR_INCOHERENT_READ;
   }

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)) {
      if (gmem)
         mask |= TU_ACCESS_SYSMEM_READ;
      else
         mask |= TU_ACCESS_CCU_DEPTH_INCOHERENT_READ;
   }

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)) {
      if (gmem) {
         mask |= TU_ACCESS_SYSMEM_WRITE;
      } else {
         mask |= TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE;
      }
   }

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)) {
      if (gmem) {
         mask |= TU_ACCESS_SYSMEM_WRITE;
      } else {
         mask |= TU_ACCESS_CCU_DEPTH_INCOHERENT_WRITE;
      }
   }

   if (filter_write_access(flags, stages,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COPY_BIT |
                           VK_PIPELINE_STAGE_2_BLIT_BIT |
                           VK_PIPELINE_STAGE_2_CLEAR_BIT |
                           VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)) {
      if (gmem) {
         mask |= TU_ACCESS_SYSMEM_WRITE;
      } else if (image_only && !sparse_aliasing) {
         /* Because we always split up blits/copies of images involving
          * multiple layers, we always access each layer in the same way, with
          * the same base address, same format, etc. This means we can avoid
          * flushing between multiple writes to the same image. This elides
          * flushes between e.g. multiple blits to the same image.
          */
         mask |= TU_ACCESS_CCU_COLOR_WRITE;
      } else {
         mask |= TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE;
      }
   }

   if (filter_read_access(flags, stages,
                          VK_ACCESS_2_TRANSFER_READ_BIT,
                          VK_PIPELINE_STAGE_2_COPY_BIT |
                          VK_PIPELINE_STAGE_2_BLIT_BIT |
                          VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                          VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)) {
      if (sparse_aliasing)
         mask |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         mask |= TU_ACCESS_UCHE_READ;
      mask |= TU_ACCESS_CCHE_READ;
   }

   return mask;
}

/* These helpers deal with legacy BOTTOM_OF_PIPE/TOP_OF_PIPE stages.
 */

static VkPipelineStageFlags2
sanitize_src_stage(VkPipelineStageFlags2 stage_mask)
{
   /* From the Vulkan spec:
    *
    *    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT is ...  equivalent to
    *    VK_PIPELINE_STAGE_2_NONE in the first scope.
    *
    *    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT is equivalent to
    *    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT with VkAccessFlags2 set to 0
    *    when specified in the first synchronization scope, ...
    */
   if (stage_mask & VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
      return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

   return stage_mask & ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
}

static VkPipelineStageFlags2
sanitize_dst_stage(VkPipelineStageFlags2 stage_mask)
{
   /* From the Vulkan spec:
    *
    *    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT is equivalent to
    *    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT with VkAccessFlags2 set to 0
    *    when specified in the second synchronization scope, ...
    *
    *    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT is ... equivalent to
    *    VK_PIPELINE_STAGE_2_NONE in the second scope.
    *
    */
   if (stage_mask & VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
      return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

   return stage_mask & ~VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
}

static enum tu_stage
vk2tu_single_stage(struct tu_device *dev,
                   VkPipelineStageFlags2 vk_stage, bool dst)
{
   /* If the destination stage is executed on the CP, then the CP also has to
    * wait for any WFI's to finish. This is already done for draw calls,
    * including before indirect param reads, for the most part, so we just
    * need to WFI and can use TU_STAGE_GPU.
    *
    * However, some indirect draw opcodes, depending on firmware, don't have
    * implicit CP_WAIT_FOR_ME so we have to handle it manually.
    *
    * Transform feedback counters are read via CP_MEM_TO_REG, which implicitly
    * does CP_WAIT_FOR_ME, so we don't include them here.
    *
    * Currently we read the draw predicate using CP_MEM_TO_MEM, which
    * also implicitly does CP_WAIT_FOR_ME. However CP_SET_DRAW_PREDICATE does *not*
    * implicitly do CP_WAIT_FOR_ME, it seems to only wait for counters to
    * complete since it's written for DX11 where you can only predicate on the
    * result of a query object. So if we implement 64-bit comparisons in the
    * future, or if CP_SET_DRAW_PREDICATE grows the capability to do 32-bit
    * comparisons, then this will have to be dealt with.
    */
   if (vk_stage == VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT ||
       vk_stage == VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT ||
       vk_stage == VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT ||
       (dst && vk_stage == VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT))
      return TU_STAGE_BV_CP;

   if (vk_stage == VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT ||
       vk_stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
      return dst ? TU_STAGE_BV_CP : TU_STAGE_BR;

   if (vk_stage == VK_PIPELINE_STAGE_2_HOST_BIT)
      return dst ? TU_STAGE_BOTTOM : TU_STAGE_BV_CP;

   if (dev->physical_device->info->chip >= 7) {
      if (vk_stage == VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT ||
          vk_stage == VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT ||
          vk_stage == VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT ||
          vk_stage == VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT) {
         return dst ? TU_STAGE_BV : TU_STAGE_BR;
      }
   }

   return TU_STAGE_BR;
}

static enum tu_stage
vk2tu_src_stage(struct tu_device *dev,
                VkPipelineStageFlags2 vk_stages)
{
   enum tu_stage stage = TU_STAGE_BV_CP;
   u_foreach_bit64 (bit, vk_stages) {
      enum tu_stage new_stage = vk2tu_single_stage(dev, 1ull << bit, false);
      stage = MAX2(stage, new_stage);
   }

   return stage;
}

enum tu_stage
vk2tu_dst_stage(struct tu_device *dev,
                VkPipelineStageFlags2 vk_stages)
{
   enum tu_stage stage = TU_STAGE_BOTTOM;
   u_foreach_bit64 (bit, vk_stages) {
      enum tu_stage new_stage = vk2tu_single_stage(dev, 1ull << bit, true);
      stage = MIN2(stage, new_stage);
   }

   return stage;
}

template <chip CHIP>
static void
tu_flush_for_stage(struct tu_device *dev,
                   struct tu_cache_state *cache,
                   enum tu_stage src_stage, enum tu_stage dst_stage,
                   bool by_region)
{
   /* Even if the source is the host or CP, the destination access could
    * generate invalidates that we have to wait to complete.
    */
   if (src_stage < TU_STAGE_BR &&
       (cache->flush_bits & TU_CMD_FLAG_ALL_INVALIDATE))
      src_stage = TU_STAGE_BR;

   if (src_stage >= dst_stage) {
      if (dst_stage <= TU_STAGE_BV) {
         cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
         cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_BR;

         /* Extending on the comment in vk2tu_single_stage(), up to a8xx,
          * indirect opcodes rely on an implicit wait before reading indirect
          * parameters, which can help avoid emitting CP_WAIT_FOR_ME. Exception
          * to this are devices with bugged firmware that enable indirect_draw_wfm_quirk.
          * a8xx removes this implicit wait, so CP_WAIT_FOR_ME should be emitted
          * without delay, which also matches proprietary driver.
          */
         if (dst_stage == TU_STAGE_BV_CP) {
            if (CHIP >= A8XX)
               cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_ME;
            else
               cache->pending_flush_bits |= TU_CMD_FLAG_WAIT_FOR_ME;
         }
      } else {
         if (by_region && dev->physical_device->info->props.has_subpass_fence)
            cache->flush_bits |= TU_CMD_FLAG_SUBPASS_SLICE_FENCE;
         else
            cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
      }
   }
}

static void
tu_render_pass_state_merge(struct tu_cmd_buffer *cmd, const struct tu_render_pass_state *src, struct tu_cs *cs)
{
   tu_lrz_merge_stencil_tag_state_at_rp_boundary(cmd, *src, cs);

   struct tu_render_pass_state *dst = &cmd->state.rp;
   dst->xfb_used |= src->xfb_used;
   dst->has_tess |= src->has_tess;
   dst->has_mesh |= src->has_mesh;
   dst->has_prim_generated_query_in_rp |= src->has_prim_generated_query_in_rp;
   dst->has_vtx_stats_query_in_rp |= src->has_vtx_stats_query_in_rp;
   dst->has_zpass_done_sample_count_write_in_rp |= src->has_zpass_done_sample_count_write_in_rp;
   dst->disable_gmem |= src->disable_gmem;
   dst->sysmem_single_prim_mode |= src->sysmem_single_prim_mode;
   dst->lrz_disable_for_next_rp |= src->lrz_disable_for_next_rp;
   dst->lrz_write_disabled |= src->lrz_write_disabled;
   dst->draw_cs_writes_to_cond_pred |= src->draw_cs_writes_to_cond_pred;
   dst->shared_viewport |= src->shared_viewport;
   dst->read_only_input_attachments |= src->read_only_input_attachments;
   dst->input_attachment_read_barrier |= src->input_attachment_read_barrier;
   dst->unflushed_draw_writes |= src->unflushed_draw_writes;

   dst->drawcall_bandwidth_per_sample_sum +=
      src->drawcall_bandwidth_per_sample_sum;
   if (!dst->lrz_disable_reason && src->lrz_disable_reason) {
      dst->lrz_disable_reason = src->lrz_disable_reason;
      dst->lrz_disabled_at_draw =
         dst->drawcall_count + src->lrz_disabled_at_draw;
   }
   if (!dst->lrz_write_disable_reason &&
       src->lrz_write_disable_reason) {
      dst->lrz_write_disable_reason = src->lrz_write_disable_reason;
      dst->lrz_write_disabled_at_draw =
         dst->drawcall_count + src->lrz_write_disabled_at_draw;
   }
   if (!dst->force_render_mode_reason && src->force_render_mode_reason) {
      dst->force_render_mode_reason = src->force_render_mode_reason;
   }

   dst->drawcall_count += src->drawcall_count;
}

void
tu_restore_suspended_pass(struct tu_cmd_buffer *cmd,
                          struct tu_cmd_buffer *suspended)
{
   cmd->state.pass = suspended->state.suspended_pass.pass;
   cmd->state.subpass = suspended->state.suspended_pass.subpass;
   cmd->state.framebuffer = suspended->state.suspended_pass.framebuffer;
   cmd->state.attachments = suspended->state.suspended_pass.attachments;
   cmd->state.clear_values = suspended->state.suspended_pass.clear_values;
   memcpy(cmd->state.render_areas,
          suspended->state.suspended_pass.render_areas,
          sizeof(cmd->state.render_areas));
   cmd->state.per_layer_render_area = suspended->state.suspended_pass.per_layer_render_area;
   cmd->state.fdm_any_subsampled = suspended->state.suspended_pass.fdm_any_subsampled;
   cmd->state.fdm_custom_resolve_subsampled =
      suspended->state.suspended_pass.fdm_custom_resolve_subsampled;
   cmd->state.gmem_layout = suspended->state.suspended_pass.gmem_layout;
   cmd->state.gmem_layout_divisor = suspended->state.suspended_pass.gmem_layout_divisor;
   cmd->state.hybrid_z = suspended->state.suspended_pass.hybrid_z;
   cmd->state.tiling = cmd->state.hybrid_z ?
      &cmd->state.framebuffer->tiling_hybrid_z :
      tu_framebuffer_get_tiling_config(cmd->state.framebuffer, cmd->device, cmd->state.pass,
                                       cmd->state.gmem_layout, cmd->state.gmem_layout_divisor);
   cmd->state.lrz = suspended->state.suspended_pass.lrz;
   cmd->state.rp.lrz_write_disabled |= suspended->state.suspended_pass.lrz_write_disabled;

#ifdef HAVE_PERFETTO
   cmd->vk.dynamic_graphics_state.vp = suspended->vk.dynamic_graphics_state.vp;
#endif
}

/* Take the saved pre-chain in "secondary" and copy its commands to "cmd",
 * appending it after any saved-up commands in "cmd".
 */
void
tu_append_pre_chain(struct tu_cmd_buffer *cmd,
                    struct tu_cmd_buffer *secondary)
{
   tu_render_pass_state_merge(cmd, &secondary->pre_chain.state, &cmd->draw_cs);

   tu_cs_add_entries(&cmd->draw_cs, &secondary->pre_chain.draw_cs);
   tu_cs_add_entries(&cmd->draw_epilogue_cs,
                     &secondary->pre_chain.draw_epilogue_cs);

   TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->draw_cs, &cmd->rp_trace, &secondary->pre_chain.rp_trace);
   util_dynarray_append_dynarray(&cmd->fdm_bin_patchpoints,
                                 &secondary->pre_chain.fdm_bin_patchpoints);

   cmd->pre_chain.fdm_offset = secondary->pre_chain.fdm_offset;
   if (secondary->pre_chain.fdm_offset) {
      memcpy(cmd->pre_chain.fdm_offsets,
             secondary->pre_chain.fdm_offsets,
             sizeof(cmd->pre_chain.fdm_offsets));
   }
}

/* Take the saved post-chain in "secondary" and copy it to "cmd".
 */
void
tu_append_post_chain(struct tu_cmd_buffer *cmd,
                     struct tu_cmd_buffer *secondary)
{
   tu_cs_add_entries(&cmd->draw_cs, &secondary->draw_cs);
   tu_cs_add_entries(&cmd->draw_epilogue_cs, &secondary->draw_epilogue_cs);

   TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->draw_cs, &cmd->rp_trace, &secondary->rp_trace);
   cmd->state.rp = secondary->state.rp;
   util_dynarray_append_dynarray(&cmd->fdm_bin_patchpoints,
                                 &secondary->fdm_bin_patchpoints);
}

/* Assuming "secondary" is just a sequence of suspended and resuming passes,
 * copy its state to "cmd". This also works instead of tu_append_post_chain(),
 * but it's a bit slower because we don't assume that the chain begins in
 * "secondary" and therefore have to care about the command buffer's
 * renderpass state.
 */
void
tu_append_pre_post_chain(struct tu_cmd_buffer *cmd,
                         struct tu_cmd_buffer *secondary)
{
   tu_render_pass_state_merge(cmd, &secondary->state.rp, &cmd->draw_cs);

   tu_cs_add_entries(&cmd->draw_cs, &secondary->draw_cs);
   tu_cs_add_entries(&cmd->draw_epilogue_cs, &secondary->draw_epilogue_cs);

   TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->draw_cs, &cmd->rp_trace, &secondary->rp_trace);
   util_dynarray_append_dynarray(&cmd->fdm_bin_patchpoints,
                                 &secondary->fdm_bin_patchpoints);
}

/* Take the current render pass state and save it to "pre_chain" to be
 * combined later.
 */
static void
tu_save_pre_chain(struct tu_cmd_buffer *cmd)
{
   tu_cs_add_entries(&cmd->pre_chain.draw_cs,
                     &cmd->draw_cs);
   tu_cs_add_entries(&cmd->pre_chain.draw_epilogue_cs,
                     &cmd->draw_epilogue_cs);
   u_trace_move(&cmd->pre_chain.rp_trace, &cmd->rp_trace);
   cmd->pre_chain.state = cmd->state.rp;
   util_dynarray_append_dynarray(&cmd->pre_chain.fdm_bin_patchpoints,
                                 &cmd->fdm_bin_patchpoints);
   cmd->pre_chain.patchpoints_ctx = cmd->patchpoints_ctx;
   cmd->patchpoints_ctx = NULL;
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdExecuteCommands(VkCommandBuffer commandBuffer,
                      uint32_t commandBufferCount,
                      const VkCommandBuffer *pCmdBuffers)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VkResult result;

   assert(commandBufferCount > 0);

   /* Emit any pending flushes. */
   if (cmd->state.pass) {
      tu_clean_all_pending(&cmd->state.renderpass_cache);
      TU_CALLX(cmd->device, tu_emit_cache_flush_renderpass)(cmd);
   } else {
      tu_clean_all_pending(&cmd->state.cache);
      TU_CALLX(cmd->device, tu_emit_cache_flush)(cmd);
   }

   for (uint32_t i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(tu_cmd_buffer, secondary, pCmdBuffers[i]);

#ifdef HAVE_PERFETTO
      /* Propagate viewport/scissor state so that we can emit the correct
       * state for Perfetto's binInfo. Avoid setting dirty flags to prevent
       * unnecessary GPU command re-emission.
       */
      if (BITSET_TEST(secondary->vk.dynamic_graphics_state.set,
                      MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT)) {
         const struct vk_dynamic_graphics_state *sec =
            &secondary->vk.dynamic_graphics_state;
         cmd->vk.dynamic_graphics_state.vp.viewport_count =
            sec->vp.viewport_count;
         typed_memcpy(cmd->vk.dynamic_graphics_state.vp.viewports,
               sec->vp.viewports, sec->vp.viewport_count);
      }

      if (BITSET_TEST(secondary->vk.dynamic_graphics_state.set,
                      MESA_VK_DYNAMIC_VP_SCISSOR_COUNT)) {
         const struct vk_dynamic_graphics_state *sec =
            &secondary->vk.dynamic_graphics_state;
         cmd->vk.dynamic_graphics_state.vp.scissor_count =
            sec->vp.scissor_count;
         typed_memcpy(cmd->vk.dynamic_graphics_state.vp.scissors,
               sec->vp.scissors, sec->vp.scissor_count);
      }
#endif

      if (secondary->usage_flags &
          VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) {
         assert(tu_cs_is_empty(&secondary->cs));

         tu_render_pass_state_merge(cmd, &secondary->state.rp, &cmd->draw_cs);

         TU_CALLX(cmd->device, tu_lrz_flush_valid_at_secondary_rp_boundary)(cmd, secondary->state.lrz, &cmd->draw_cs);

         result = tu_cs_add_entries(&cmd->draw_cs, &secondary->draw_cs);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            break;
         }

         result = tu_cs_add_entries(&cmd->draw_epilogue_cs,
               &secondary->draw_epilogue_cs);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            break;
         }

         /* If LRZ was made invalid in secondary - we should disable
          * LRZ retroactively for the whole renderpass.
          */
         if (!secondary->state.lrz.valid)
            cmd->state.lrz.valid = false;
         if (secondary->state.lrz.gpu_dir_set)
            cmd->state.lrz.gpu_dir_set = true;
         if (cmd->state.lrz.prev_direction == TU_LRZ_UNKNOWN &&
             secondary->state.lrz.prev_direction != TU_LRZ_UNKNOWN)
            cmd->state.lrz.prev_direction =
               secondary->state.lrz.prev_direction;

         cmd->state.lrz.color_written_with_z_test |=
            secondary->state.lrz.color_written_with_z_test;

         TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->draw_cs, &cmd->rp_trace, &secondary->rp_trace);
         util_dynarray_append_dynarray(&cmd->fdm_bin_patchpoints,
                                       &secondary->fdm_bin_patchpoints);
      } else {
         struct tu_cs *cs = &cmd->cs;

         /* If the secondary can be used multiple times, we have to set its
          * patchpoints on the GPU. Set them here, and create a new
          * patchpoint pointing to the CP_MEM_WRITE packet. Otherwise just
          * copy them over adjusting the index.
          */
         bool simultaneous_use = secondary->usage_flags &
             VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

         /* If this cmdbuf itself can be used multiple times in a submit then
          * its patchpoint will also be updated on the GPU.
          */
         uint32_t patchpoint_count =
            util_dynarray_num_elements(&secondary->vis_stream_patchpoints, struct tu_vis_stream_patchpoint);
         struct tu_cs patch_cs;
         struct tu_cs *write_cs = simultaneous_use && patchpoint_count
                                     ? tu_vis_stream_patch_begin(cmd, cs, &patch_cs, 5 * patchpoint_count)
                                     : cs;

         util_dynarray_foreach (&secondary->vis_stream_patchpoints,
                                struct tu_vis_stream_patchpoint,
                                secondary_patchpoint) {
            struct tu_vis_stream_patchpoint patchpoint =
               *secondary_patchpoint;
            patchpoint.render_pass_idx += cmd->state.tile_render_pass_count;

            if (simultaneous_use) {
               tu_cs_reserve_space(write_cs, 5);
               tu_cs_emit_pkt7(write_cs, CP_MEM_WRITE, 4);
               tu_cs_emit_qw(write_cs, patchpoint.iova);
               patchpoint.iova = tu_cs_get_cur_iova(write_cs);
               patchpoint.data = write_cs->cur;
               tu_cs_emit_qw(write_cs, 0);
            }

            util_dynarray_append(&cmd->vis_stream_patchpoints,
                                 patchpoint);
         }

         tu_vis_stream_patch_end(cmd, cs, write_cs);

         if (simultaneous_use) {
            tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
            tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

            /* Make BV wait for updates on BR to land */
            if (cmd->device->physical_device->info->chip >= 7) {
               tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
               tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                              CP_THREAD_CONTROL_0_SYNC_THREADS);
            }
         }

         cmd->state.tile_render_pass_count +=
            secondary->state.tile_render_pass_count;
         cmd->vsc_size = MAX2(cmd->vsc_size, secondary->vsc_size);

         switch (secondary->state.suspend_resume) {
         case SR_NONE:
            assert(tu_cs_is_empty(&secondary->draw_cs));
            assert(tu_cs_is_empty(&secondary->draw_epilogue_cs));
            TU_CALLX(cmd->device, tu_occlusion_query_execute_begin)(cmd, secondary);
            tu_cs_add_entries(&cmd->cs, &secondary->cs);
            TU_CALLX(cmd->device, tu_occlusion_query_execute_end)(cmd, secondary);
            TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->cs, &cmd->trace, &secondary->trace);
            break;

         case SR_IN_PRE_CHAIN:
            /* cmd may be empty, which means that the chain begins before cmd
             * in which case we have to update its state.
             */
            if (cmd->state.suspend_resume == SR_NONE) {
               cmd->state.suspend_resume = SR_IN_PRE_CHAIN;
            }

            /* The secondary is just a continuous suspend/resume chain so we
             * just have to append it to the the command buffer.
             */
            assert(tu_cs_is_empty(&secondary->cs));
            tu_append_pre_post_chain(cmd, secondary);
            break;

         case SR_AFTER_PRE_CHAIN:
         case SR_IN_CHAIN:
         case SR_IN_CHAIN_AFTER_PRE_CHAIN:
            if (secondary->state.suspend_resume == SR_AFTER_PRE_CHAIN ||
                secondary->state.suspend_resume == SR_IN_CHAIN_AFTER_PRE_CHAIN) {
               tu_append_pre_chain(cmd, secondary);

               /* We're about to render, so we need to end the command stream
                * in case there were any extra commands generated by copying
                * the trace.
                */
               tu_cs_end(&cmd->draw_cs);
               tu_cs_end(&cmd->draw_epilogue_cs);

               switch (cmd->state.suspend_resume) {
               case SR_NONE:
               case SR_IN_PRE_CHAIN:
                  /* The renderpass chain ends in the secondary but isn't
                   * started in the primary, so we have to move the state to
                   * `pre_chain`.
                   */
                  tu_save_pre_chain(cmd);
                  cmd->state.suspend_resume = SR_AFTER_PRE_CHAIN;
                  break;
               case SR_IN_CHAIN:
               case SR_IN_CHAIN_AFTER_PRE_CHAIN: {
                  /* The renderpass ends in the secondary and starts somewhere
                   * earlier in this primary. Since the last render pass in
                   * the chain is in the secondary, we are technically outside
                   * of a render pass.  Fix that here by reusing the dynamic
                   * render pass that was setup for the last suspended render
                   * pass before the secondary.
                   */
                  tu_restore_suspended_pass(cmd, cmd);

                  const struct VkOffset2D *fdm_offsets =
                     cmd->pre_chain.fdm_offset ?
                     cmd->pre_chain.fdm_offsets : NULL;
                  TU_CALLX(cmd->device, tu_cmd_render)(cmd, fdm_offsets);
                  if (cmd->state.suspend_resume == SR_IN_CHAIN)
                     cmd->state.suspend_resume = SR_NONE;
                  else
                     cmd->state.suspend_resume = SR_AFTER_PRE_CHAIN;
                  break;
               }
               case SR_AFTER_PRE_CHAIN:
                  UNREACHABLE("resuming render pass is not preceded by suspending one");
               }

               tu_reset_render_pass(cmd);
            }

            TU_CALLX(cmd->device, tu_occlusion_query_execute_begin)(cmd, secondary);
            tu_cs_add_entries(&cmd->cs, &secondary->cs);
            TU_CALLX(cmd->device, tu_occlusion_query_execute_end)(cmd, secondary);

            if (secondary->state.suspend_resume == SR_IN_CHAIN_AFTER_PRE_CHAIN ||
                secondary->state.suspend_resume == SR_IN_CHAIN) {
               /* The secondary ends in a "post-chain" (the opposite of a
                * pre-chain) that we need to copy into the current command
                * buffer.
                */
               tu_append_post_chain(cmd, secondary);
               cmd->state.suspended_pass = secondary->state.suspended_pass;

               switch (cmd->state.suspend_resume) {
               case SR_NONE:
                  cmd->state.suspend_resume = SR_IN_CHAIN;
                  break;
               case SR_AFTER_PRE_CHAIN:
                  cmd->state.suspend_resume = SR_IN_CHAIN_AFTER_PRE_CHAIN;
                  break;
               default:
                  UNREACHABLE("suspending render pass is followed by a not resuming one");
               }
            }
         }

         cmd->state.total_renderpasses += secondary->state.total_renderpasses;
         cmd->state.total_dispatches += secondary->state.total_dispatches;
      }

      cmd->state.index_size = secondary->state.index_size; /* for restart index update */
   }
   cmd->state.dirty = ~0u; /* TODO: set dirty only what needs to be */

   if (!cmd->state.lrz.gpu_dir_tracking && cmd->state.pass) {
      /* After a secondary command buffer is executed, LRZ is not valid
       * until it is cleared again.
       */
      cmd->state.lrz.valid = false;
   }

   /* After executing secondary command buffers, there may have been arbitrary
    * flushes executed, so when we encounter a pipeline barrier with a
    * srcMask, we have to assume that we need to invalidate. Therefore we need
    * to re-initialize the cache with all pending invalidate bits set.
    */
   if (cmd->state.pass) {
      struct tu_cache_state *cache = &cmd->state.renderpass_cache;
      BITMASK_ENUM(tu_cmd_flush_bits) retained_pending_flush_bits =
         cache->pending_flush_bits & TU_CMD_FLAG_BLIT_CACHE_CLEAN;
      tu_cache_init(cache);
      cache->pending_flush_bits |= retained_pending_flush_bits;
   } else {
      tu_cache_init(&cmd->state.cache);
   }
}

template <chip CHIP>
static void
tu_subpass_barrier(struct tu_cmd_buffer *cmd_buffer,
                   const struct tu_subpass_barrier *barrier,
                   bool external)
{
   /* Note: we don't know until the end of the subpass whether we'll use
    * sysmem, so assume sysmem here to be safe.
    */
   struct tu_cache_state *cache =
      external ? &cmd_buffer->state.cache : &cmd_buffer->state.renderpass_cache;
   VkPipelineStageFlags2 src_stage_vk =
      sanitize_src_stage(barrier->src_stage_mask);
   VkPipelineStageFlags2 dst_stage_vk =
      sanitize_dst_stage(barrier->dst_stage_mask);
   BITMASK_ENUM(tu_cmd_access_mask) src_flags =
      vk2tu_access(barrier->src_access_mask, barrier->src_access_mask2,
                   src_stage_vk, false, false,
                   cmd_buffer->device->vk.enabled_features.sparseResidencyAliased);
   BITMASK_ENUM(tu_cmd_access_mask) dst_flags =
      vk2tu_access(barrier->dst_access_mask, barrier->dst_access_mask2,
                   dst_stage_vk, false, false,
                   cmd_buffer->device->vk.enabled_features.sparseResidencyAliased);

   if (barrier->incoherent_ccu_color)
      src_flags |= TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE;
   if (barrier->incoherent_ccu_depth)
      src_flags |= TU_ACCESS_CCU_DEPTH_INCOHERENT_WRITE;

   /* If there may be accesses to input attachments not in GMEM, expand the
    * invalidate to all of UCHE.
    */
   if (barrier->read_only_input_attachments &&
       (dst_flags & TU_ACCESS_UCHE_READ_GMEM)) {
      if (cmd_buffer->device->vk.enabled_features.sparseResidencyAliased)
         dst_flags |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         dst_flags |= TU_ACCESS_UCHE_READ;
   }

   tu_flush_for_access<CHIP>(cmd_buffer->device, cache, src_flags, dst_flags);

   enum tu_stage src_stage = vk2tu_src_stage(cmd_buffer->device, src_stage_vk);
   enum tu_stage dst_stage = vk2tu_dst_stage(cmd_buffer->device, dst_stage_vk);
   tu_flush_for_stage<CHIP>(cmd_buffer->device, cache, src_stage, dst_stage,
                            !barrier->non_fb_local);
}

template <chip CHIP>
static void
tu_emit_subpass_begin_gmem(struct tu_cmd_buffer *cmd, struct tu_resolve_group *resolve_group)
{
   struct tu_cs *cs = &cmd->draw_cs;
   const struct tu_subpass *subpass = cmd->state.subpass;
   uint32_t subpass_idx = subpass - cmd->state.pass->subpasses;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, cmd->state.tiling);
   bool per_layer_render_area = cmd->state.per_layer_render_area;

   /* Shader resolve subpasses don't use GMEM */
   if (subpass->custom_resolve)
      return;

   /* If we might choose to bin, then put the loads under a check for geometry
    * having been binned to this tile.  If we don't choose to bin in the end,
    * then we will have manually set those registers to say geometry is present.
    *
    * However, if the draw CS has a write to the condition for some other reason
    * (perf queries), then we can't do this optimization since the
    * start-of-the-CS geometry condition will have been overwritten.
    */
   bool cond_load_allowed = vsc->binning_possible &&
                            cmd->state.pass->has_cond_load_store &&
                            !cmd->state.rp.draw_cs_writes_to_cond_pred;

   if (cmd->state.pass->has_fdm)
      tu_cs_set_writeable(cs, true);

   tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_GMEM);

   /* This appears to be necessary when stores are followed by loads to the
    * same memory in GMEM, to prevent the loads from starting before the
    * stores have completed. See
    * dEQP-VK.pipeline.monolithic.multisample.multisampled_render_to_single_sampled.input_attachments.initialize.r8g8b8a8_unorm_r16g16b16a16_sfloat_r16g16b16a16_sint_d16_unorm.2x.ds_resolve_sample_zero.whole_framebuffer
    * for a testcase.
    *
    * TODO: why is this not necessary between the end of one tile and the
    * start of another?
    */
   if (subpass_idx != 0) {
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_BLIT_CACHE);
   }

   /* Emit gmem loads that are first used in this subpass. */
   bool emitted_scissor = false;
   for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
      struct tu_render_pass_attachment *att = &cmd->state.pass->attachments[i];
      if (cmd->state.hybrid_z && (int32_t)i != cmd->state.pass->hybrid_z_ds_att)
         continue;
      if ((att->load || att->load_stencil) && att->first_subpass_idx == subpass_idx) {
         if (!emitted_scissor && !per_layer_render_area) {
            tu6_emit_blit_scissor(cmd, cs, 0, true);
            emitted_scissor = true;
         }
         tu_load_gmem_attachment<CHIP>(cmd, cs, resolve_group, i, i,
                                       per_layer_render_area,
                                       cond_load_allowed, false);
      }
   }


   /* Emit unresolves that replicate single-sampled attachments into
    * multisampled GMEM attachments.
    */
   for (uint32_t i = 0; i < cmd->state.subpass->unresolve_count; ++i) {
      uint32_t a = cmd->state.subpass->unresolve_attachments[i].attachment;
      if (a == VK_ATTACHMENT_UNUSED)
         continue;

      if (!emitted_scissor && !per_layer_render_area) {
         tu6_emit_blit_scissor(cmd, cs, 0, true);
         emitted_scissor = true;
      }

      uint32_t gmem_a =
         tu_subpass_get_attachment_to_unresolve(cmd->state.subpass, i);

      tu_load_gmem_attachment<CHIP>(cmd, cs, resolve_group, a, gmem_a,
                                    per_layer_render_area,
                                    cond_load_allowed, true);
   }

   if (!cmd->device->physical_device->info->props.has_generic_clear) {
      /* Emit gmem clears that are first used in this subpass. */
      emitted_scissor = false;
      for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
         struct tu_render_pass_attachment *att =
            &cmd->state.pass->attachments[i];
         if (att->gmem && att->clear_mask && att->first_subpass_idx == subpass_idx) {
            if (!emitted_scissor && !per_layer_render_area) {
               tu6_emit_blit_scissor(cmd, cs, 0, false);
               emitted_scissor = true;
            }
            tu_clear_gmem_attachment<CHIP>(cmd, cs, resolve_group,
                                           per_layer_render_area, i);
         }
      }
   }

   tu_cond_exec_end(cs); /* CP_COND_EXEC_0_RENDER_MODE_GMEM */

   if (cmd->state.pass->has_fdm)
      tu_cs_set_writeable(cs, false);

}

/* Emits sysmem clears that are first used in this subpass. */
template <chip CHIP>
static void
tu_emit_subpass_begin_sysmem(struct tu_cmd_buffer *cmd)
{
   if (cmd->device->physical_device->info->props.has_generic_clear &&
       !cmd->state.subpass->unresolve_count)
      return;

   struct tu_cs *cs = &cmd->draw_cs;
   const struct tu_subpass *subpass = cmd->state.subpass;
   uint32_t subpass_idx = subpass - cmd->state.pass->subpasses;

   if (!subpass->custom_resolve)
      tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_SYSMEM);

   tu6_emit_sysmem_unresolves<CHIP>(cmd, cs, cmd->state.subpass);

   for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
      struct tu_render_pass_attachment *att = &cmd->state.pass->attachments[i];
      if (att->clear_mask && att->first_subpass_idx == subpass_idx)
         tu_clear_sysmem_attachment<CHIP>(cmd, cs, i);
   }

   if (!subpass->custom_resolve)
      tu_cond_exec_end(cs); /* sysmem */
}

static void
tu7_emit_subpass_clear(struct tu_cmd_buffer *cmd, struct tu_resolve_group *resolve_group)
{
   bool emit_blit_scissor = !cmd->state.per_layer_render_area;

   if (emit_blit_scissor &&
       (cmd->state.render_areas[0].extent.width == 0 ||
        cmd->state.render_areas[0].extent.height == 0))
      return;

   struct tu_cs *cs = &cmd->draw_cs;
   uint32_t subpass_idx = cmd->state.subpass - cmd->state.pass->subpasses;

   if (cmd->state.fdm_enabled)
      tu_cs_set_writeable(cs, true);

   if (!cmd->state.hybrid_z) {
      bool has_non_gmem_clear = false;
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                             CP_COND_REG_EXEC_0_GMEM |
                             CP_COND_REG_EXEC_0_SYSMEM);

      bool emitted_scissor = false;
      for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
         struct tu_render_pass_attachment *att =
            &cmd->state.pass->attachments[i];
         if (att->clear_mask && att->first_subpass_idx == subpass_idx) {
            if (!att->gmem) {
               has_non_gmem_clear = true;
               continue;
            }
            if (!emitted_scissor && emit_blit_scissor) {
               tu6_emit_blit_scissor(cmd, cs, 0, false);
               emitted_scissor = true;
            }
            tu7_generic_clear_attachment(cmd, cs, resolve_group,
                                         cmd->state.per_layer_render_area, i);
         }
      }

      tu_cond_exec_end(cs);

      if (has_non_gmem_clear) {
         tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                                CP_COND_REG_EXEC_0_SYSMEM);
         emitted_scissor = false;
         for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
            struct tu_render_pass_attachment *att =
               &cmd->state.pass->attachments[i];
            if (!att->gmem && att->clear_mask && att->first_subpass_idx == subpass_idx) {
               if (!emitted_scissor && emit_blit_scissor) {
                  tu6_emit_blit_scissor(cmd, cs, 0, false);
                  emitted_scissor = true;
               }
               tu7_generic_clear_attachment(cmd, cs, resolve_group,
                                            cmd->state.per_layer_render_area, i);
            }
         }
         tu_cond_exec_end(cs);

         tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                                CP_COND_REG_EXEC_0_GMEM);
         emitted_scissor = false;
         for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
            struct tu_render_pass_attachment *att =
               &cmd->state.pass->attachments[i];
            if (!att->gmem && att->clear_mask && att->first_subpass_idx == subpass_idx) {
               if (!emitted_scissor && emit_blit_scissor) {
                  tu6_emit_blit_scissor(cmd, cs, 0, false);
                  emitted_scissor = true;
               }
               tu_cs_emit_regs(cs, RB_CLEAR_TARGET(A7XX, .clear_mode = CLEAR_MODE_SYSMEM));
               tu7_generic_clear_attachment(cmd, cs, resolve_group,
                                            cmd->state.per_layer_render_area, i);
               tu_cs_emit_regs(cs, RB_CLEAR_TARGET(A7XX, .clear_mode = CLEAR_MODE_GMEM));
            }
         }
         tu_cond_exec_end(cs);
      }
   } else {
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                             CP_COND_REG_EXEC_0_SYSMEM);
      bool emitted_scissor = false;
      for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
         struct tu_render_pass_attachment *att =
            &cmd->state.pass->attachments[i];
         if (att->clear_mask && att->first_subpass_idx == subpass_idx) {
            if (!emitted_scissor && emit_blit_scissor) {
               tu6_emit_blit_scissor(cmd, cs, 0, false);
               emitted_scissor = true;
            }
            tu7_generic_clear_attachment(cmd, cs, resolve_group,
                                         cmd->state.per_layer_render_area, i);
         }
      }
      tu_cond_exec_end(cs);

      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                             CP_COND_REG_EXEC_0_GMEM);
      emitted_scissor = false;
      for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
         struct tu_render_pass_attachment *att =
            &cmd->state.pass->attachments[i];
         if (att->clear_mask && att->first_subpass_idx == subpass_idx) {
            if (!emitted_scissor && emit_blit_scissor) {
               tu6_emit_blit_scissor(cmd, cs, 0, false);
               emitted_scissor = true;
            }
            if (!att->gmem || (int32_t)i != cmd->state.pass->hybrid_z_ds_att) {
               tu_cs_emit_regs(cs, RB_CLEAR_TARGET(A7XX, .clear_mode = CLEAR_MODE_SYSMEM));
               tu7_generic_clear_attachment(cmd, cs, resolve_group,
                                            cmd->state.per_layer_render_area, i);
               tu_cs_emit_regs(cs, RB_CLEAR_TARGET(A7XX, .clear_mode = CLEAR_MODE_GMEM));
            } else {
               tu7_generic_clear_attachment(cmd, cs, resolve_group,
                                            cmd->state.per_layer_render_area, i);
            }
         }
      }
      tu_cond_exec_end(cs);
   }

   if (cmd->state.fdm_enabled)
      tu_cs_set_writeable(cs, false);
}

template <chip CHIP>
static void
tu7_emit_subpass_shading_rate(struct tu_cmd_buffer *cmd,
                              const struct tu_subpass *subpass,
                              struct tu_cs *cs)
{
   if (subpass->fsr_attachment == VK_ATTACHMENT_UNUSED) {
      tu_cs_emit_regs(cs, GRAS_QUALITY_BUFFER_INFO(CHIP),
                      GRAS_QUALITY_BUFFER_DIMENSION(CHIP));
      tu_cs_emit_regs(cs, GRAS_QUALITY_BUFFER_PITCH(CHIP));
      tu_cs_emit_regs(cs, GRAS_QUALITY_BUFFER_BASE(CHIP));
      /* We need to invalidate cache when changing to NULL FSR attachment, but
       * only once.
       */
      if (!cmd->prev_fsr_is_null) {
         tu_emit_raw_event_write<A7XX>(cmd, cs, LRZ_Q_CACHE_INVALIDATE,
                                       false);
         cmd->prev_fsr_is_null = true;
      }
      return;
   }

   const struct tu_image_view *iview =
      cmd->state.attachments[subpass->fsr_attachment];
   assert(iview->vk.format == VK_FORMAT_R8_UINT);

   tu_cs_emit_regs(
      cs,
      GRAS_QUALITY_BUFFER_INFO(
         CHIP, .layered = true,
         .tile_mode = static_cast<a6xx_tile_mode>(iview->image->layout[0].tile_mode), ),
      GRAS_QUALITY_BUFFER_DIMENSION(CHIP, .width = iview->view.width,
                                    .height = iview->view.height));
   tu_cs_emit_regs(
      cs, GRAS_QUALITY_BUFFER_PITCH(CHIP, .pitch = iview->view.pitch,
                                    .array_pitch = iview->view.layer_size));
   uint64_t fsr_base = iview->view.base_addr;
   for (unsigned k = 0; k < cmd->state.fsr_shadow_count; k++) {
      if (cmd->state.fsr_shadows[k].orig_iova == fsr_base) {
         fsr_base = cmd->state.fsr_shadows[k].shadow_iova;
         break;
      }
   }
   tu_cs_emit_regs(
      cs, GRAS_QUALITY_BUFFER_BASE(CHIP, .qword = fsr_base));

   tu_emit_raw_event_write<A7XX>(cmd, cs, LRZ_Q_CACHE_INVALIDATE, false);
   cmd->prev_fsr_is_null = false;
}

/* If this is a shader resolve subpass, switch to writing to sysmem.
 */
template <chip CHIP>
static void
tu_emit_subpass_custom_resolve(struct tu_cmd_buffer *cmd)
{
   struct tu_cs *cs = &cmd->draw_cs;
   const struct tu_subpass *subpass = cmd->state.subpass;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_tiling_config *tiling = cmd->state.tiling;

   if (!subpass->custom_resolve)
      return;

   trace_start_custom_resolve(&cmd->rp_trace, cs, cmd);

   /* Since a7xx, buffer location can be controlled per-buffer. We also have
    * to update the steering register so that generic clears use sysmem.
    */
   if (CHIP >= A7XX) {
      tu7_emit_sysmem_render_begin_regs<CHIP>(cmd, cs);

      /* On a8xx changing *_BIN_FOVEAT while draws from the previous subpass
       * are still in flight makes some of their fragments in scaled bins go
       * missing. A by-region dependency only gives us a subpass slice
       * fence, which isn't enough, so wait for idle.
       */
      if (CHIP >= A8XX && cmd->state.pass->has_fdm)
         tu_cs_emit_wfi(cs);

      /* Disable foveation offset here. It's not necessary for custom resolve.
       */
      tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
      tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP));
   } else {
      tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_GMEM);

      /* On a6xx the location is set in *_BIN_CONTROL */
      tu6_emit_bin_size_gmem<CHIP>(cmd, cs, (VkExtent2D) {1, 1},
                                   BUFFERS_IN_SYSMEM, false);

      tu_cond_exec_end(cs);
   }

   /* With FDM and non-subsampled images, we switch from rendering space to
    * framebuffer space in the custom resolve subpass when not in the binning
    * pass because we are writing directly to the user-visible attachment. We
    * already aren't relying on the window scissor whenever FDM is enabled,
    * but it can get in the way if FDM offset is being used because it is
    * specified in rendering space, so the origin is shifted to the right and
    * down compared to the framebuffer-space bin coordinates and part of the
    * bin gets incorrectly clipped. Just disable it here by setting it to the
    * entire framebuffer. Add an extra tile size for when we are in the
    * binning pass and still using rendering space.
    */
   if (tu_enable_fdm_offset(cmd)) {
      tu6_emit_window_scissor<CHIP>(cs, 0, 0,
                                    fb->width + tiling->tile0.width - 1,
                                    fb->height + tiling->tile0.height - 1);
   }

   /* If FDM is enabled, we need to re-emit all FDM-related state. */
   if (cmd->state.pass->fragment_density_map.attachment !=
       VK_ATTACHMENT_UNUSED) {
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;
   }
}

/* If the last subpass is a shader resolve pass, emit flushes after switching
 * to sysmem, similar to fixed-function 3D resolves. Our flushing code assumes
 * that when in GMEM mode CCU isn't in use so we have to flush it ourselves.
 */
template<chip CHIP>
static void
tu_emit_custom_resolve_end(struct tu_cmd_buffer *cmd)
{
   struct tu_cs *cs = &cmd->draw_cs;

   const struct tu_subpass *subpass = cmd->state.subpass;

   if (!subpass->custom_resolve)
      return;

   if (subpass->color_count)
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_COLOR);
   if (subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED)
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_DEPTH);

   trace_end_custom_resolve(&cmd->rp_trace, cs);
}

/* emit loads, clears, and mrt/zs/msaa/ubwc state for the subpass that is
 * starting (either at vkCmdBeginRenderPass2() or vkCmdNextSubpass2())
 *
 * Clears and loads have to happen at this point, because with
 * VK_ATTACHMENT_DESCRIPTION_MAY_ALIAS_BIT the loads may depend on the output of
 * a previous aliased attachment's store.
 */
template <chip CHIP>
static void
tu_emit_subpass_begin(struct tu_cmd_buffer *cmd)
{
   struct tu_resolve_group resolve_group = {};

   tu_emit_subpass_custom_resolve<CHIP>(cmd);
   tu_emit_subpass_begin_gmem<CHIP>(cmd, &resolve_group);
   tu_emit_subpass_begin_sysmem<CHIP>(cmd);
   if (cmd->device->physical_device->info->props.has_generic_clear) {
      tu7_emit_subpass_clear(cmd, &resolve_group);
   }

   tu_emit_resolve_group<CHIP>(cmd, &cmd->draw_cs, &resolve_group);

   tu6_emit_zs<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs);
   tu6_emit_mrt<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs);
   tu6_emit_render_cntl<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs, false);

   if (CHIP >= A7XX) {
      tu7_emit_subpass_shading_rate<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs);
   }

   tu_set_input_attachments<CHIP>(cmd, cmd->state.subpass);

   vk_cmd_set_cb_attachment_count(&cmd->vk, cmd->state.subpass->color_count);

   cmd->state.dirty |= TU_CMD_DIRTY_SUBPASS;
}

static void
tu_set_render_area(struct tu_cmd_buffer *cmd,
                   const VkRect2D *render_area,
                   const void *pNext)
{
   const struct VkMultiviewPerViewRenderAreasRenderPassBeginInfoQCOM *info =
      vk_find_struct_const(pNext,
                           MULTIVIEW_PER_VIEW_RENDER_AREAS_RENDER_PASS_BEGIN_INFO_QCOM);

   if (info && info->perViewRenderAreaCount != 0) {
      memcpy(cmd->state.render_areas, info->pPerViewRenderAreas,
             sizeof(VkRect2D) * info->perViewRenderAreaCount);

      /* It's not clear from the spec, but if multiview isn't enabled then
       * presumably we should use the first area as the render area for all
       * layers, as if it wasn't specified. Use the name per_layer_render_area
       * to denote that it's actually per-layer and not per-view, because
       * there may be only one view but more than one layer when multiview is
       * disabled.
       */
      cmd->state.per_layer_render_area = cmd->state.pass->num_views;
   } else {
      cmd->state.render_areas[0] = *render_area;
      cmd->state.per_layer_render_area = false;
   }
}

/* Sometimes, due to feedback loops, input attachments may read the result of
 * clears or resolve events without any intervening draw that would otherwise
 * require a pipeline barrier/dependency. When this happens we have to
 * invalidate ourselves.
 */
template <chip CHIP>
static void
tu_feedback_invalidate(struct tu_cmd_buffer *cmd)
{
   tu_flush_for_access<CHIP>(cmd->device, &cmd->state.renderpass_cache,
                             TU_ACCESS_BLIT_WRITE_GMEM,
                             TU_ACCESS_UCHE_READ_GMEM);
   tu_flush_for_stage<CHIP>(cmd->device, &cmd->state.renderpass_cache,
                            TU_STAGE_BR, TU_STAGE_BR, true);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginRenderPass2(VkCommandBuffer commandBuffer,
                       const VkRenderPassBeginInfo *pRenderPassBegin,
                       const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (TU_DEBUG(DYNAMIC)) {
      vk_common_CmdBeginRenderPass2(commandBuffer, pRenderPassBegin,
                                    pSubpassBeginInfo);
      return;
   }

   VK_FROM_HANDLE(tu_render_pass, pass, pRenderPassBegin->renderPass);
   VK_FROM_HANDLE(tu_framebuffer, fb, pRenderPassBegin->framebuffer);

   const struct VkRenderPassAttachmentBeginInfo *pAttachmentInfo =
      vk_find_struct_const(pRenderPassBegin->pNext,
                           RENDER_PASS_ATTACHMENT_BEGIN_INFO);

   cmd->state.pass = pass;
   cmd->state.subpass = pass->subpasses;
   cmd->state.framebuffer = fb;
   tu_set_render_area(cmd, &pRenderPassBegin->renderArea,
                      pRenderPassBegin->pNext);
   cmd->state.fdm_per_layer = pass->has_layered_fdm;

   if (pass->attachment_count > 0) {
      VK_MULTIALLOC(ma);
      vk_multialloc_add(&ma, &cmd->state.attachments,
                        const struct tu_image_view *, pass->attachment_count);
      vk_multialloc_add(&ma, &cmd->state.clear_values, VkClearValue,
                        pass->attachment_count);
      if (!vk_multialloc_alloc(&ma, &cmd->vk.pool->alloc,
                               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
   }

   if (cmd->device->dbg_renderpass_stomp_cs) {
      tu_cs_emit_call(&cmd->cs, cmd->device->dbg_renderpass_stomp_cs);
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   }

   for (unsigned i = 0; i < pass->user_attachment_count; i++) {
      cmd->state.attachments[i] = pAttachmentInfo ?
         tu_image_view_from_handle(pAttachmentInfo->pAttachments[i]) :
         cmd->state.framebuffer->attachments[i];
   }

   for (unsigned i = 0; i < pass->attachment_count - pass->user_attachment_count; i++) {
      /* With imageless attachments, the only attachments in the framebuffer
       * are MSRTSS attachments. Without imageless attachments, they are after
       * the user's attachments.
       */
      unsigned fb_idx = i + (pAttachmentInfo ? 0 : pass->user_attachment_count);
      cmd->state.attachments[i + pass->user_attachment_count] =
         cmd->state.framebuffer->attachments[fb_idx];
   }

   if (pass->attachment_count) {
      for (unsigned i = 0; i < MIN2(pRenderPassBegin->clearValueCount,
                                    pass->user_attachment_count); i++) {
         struct tu_render_pass_attachment *att = &pass->attachments[i];
         uint32_t idx = i;
         /* Clear values have to be remapped for MSRTSS, because they may be
          * moved to the multisample attachment.
          */
         if (att->remapped_clear_att != VK_ATTACHMENT_UNUSED)
            idx = att->remapped_clear_att;
         cmd->state.clear_values[idx] = pRenderPassBegin->pClearValues[i];
      }
   }

   tu_choose_gmem_layout(cmd);

   /* Note: because this is external, any flushes will happen before draw_cs
    * gets called. However deferred flushes could have to happen later as part
    * of the subpass.
    */
   tu_subpass_barrier<CHIP>(cmd, &pass->subpasses[0].start_barrier, true);
   cmd->state.renderpass_cache.pending_flush_bits =
      cmd->state.cache.pending_flush_bits;
   cmd->state.renderpass_cache.flush_bits = 0;
   cmd->state.blit_cache_cleaned = false;
   cmd->state.dirty |= TU_CMD_DIRTY_FS;

   if (pass->subpasses[0].feedback_invalidate) {
      tu_feedback_invalidate<CHIP>(cmd);
   }

   tu_lrz_begin_renderpass<CHIP>(cmd);

   tu_fill_render_pass_state(&cmd->state.vk_rp,
                             &cmd->state.vk_mv,
                             pass, cmd->state.subpass);
   tu_renderpass_begin(cmd);

   cmd->patchpoints_ctx = ralloc_context(NULL);

   tu_emit_subpass_begin<CHIP>(cmd);
}
TU_GENX(tu_CmdBeginRenderPass2);

template <chip CHIP>
static void
tu_emit_rendering_attachment_locations(struct tu_cmd_buffer *cmd)
{
   tu6_emit_mrt<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs);
   tu6_emit_render_cntl<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs, false);

   bool skips_att = false;
   for (unsigned i = 0; i < cmd->state.subpass->color_count; i++) {
      if (cmd->state.subpass->color_attachments[i].attachment == VK_ATTACHMENT_UNUSED)
         continue;

      if (cmd->vk.dynamic_graphics_state.cal.color_map[i] == MESA_VK_ATTACHMENT_UNUSED) {
         skips_att = true;
         break;
      }
   }

   /* Same case as a drawcall not writing to some color attachments. */
   if (skips_att && cmd->state.lrz.valid && !cmd->state.rp.lrz_write_disabled) {
      tu_lrz_disable_write_for_rp(cmd, "CmdSetRenderingAttachmentLocations with skipped color attachments");
      cmd->state.dirty |= TU_CMD_DIRTY_LRZ;
   }

   /* Because this is just a remapping and not a different "reference", there
    * doesn't need to be a barrier between accesses to the same attachment
    * with a different index. This is different from "classic" renderpasses.
    * Before a7xx the CCU includes the render target ID in the cache location
    * calculation, so we need to manually flush/invalidate color CCU here
    * since the same render target/attachment may be in a different location.
    */
   if (cmd->device->physical_device->info->chip == 6) {
      struct tu_cache_state *cache = &cmd->state.renderpass_cache;
      tu_flush_for_access<CHIP>(cmd->device, cache,
                                TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE,
                                TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE);
      cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
   }
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginRendering(VkCommandBuffer commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   tu_setup_dynamic_render_pass(cmd, pRenderingInfo);
   tu_setup_dynamic_framebuffer(cmd, pRenderingInfo);

   cmd->state.pass = &cmd->dynamic_pass;
   cmd->state.subpass = &cmd->dynamic_subpasses[0];
   cmd->state.framebuffer = &cmd->dynamic_framebuffer;
   tu_set_render_area(cmd, &pRenderingInfo->renderArea,
                      pRenderingInfo->pNext);
   cmd->state.fdm_per_layer =
      pRenderingInfo->flags & VK_RENDERING_PER_LAYER_FRAGMENT_DENSITY_BIT_VALVE;
   cmd->state.blit_cache_cleaned = false;

   cmd->state.attachments = cmd->dynamic_attachments;
   cmd->state.clear_values = cmd->dynamic_clear_values;

   for (unsigned i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      if (!pRenderingInfo->pColorAttachments[i].imageView)
         continue;
      uint32_t a = cmd->dynamic_subpasses[0].color_attachments[i].attachment;

      cmd->state.clear_values[a] =
         pRenderingInfo->pColorAttachments[i].clearValue;

      /* With MSRTSS, the user's attachment corresponds to the
       * resolve/unresolve attachment, not the color attachment. The color
       * attachment is the transient multisample attachment. However the clear
       * happens on the multisample attachment, so we don't remap the
       * clear_values assignment above.
       */
      bool msrtss = false;
      if (a >= cmd->dynamic_pass.user_attachment_count) {
         a = cmd->dynamic_pass.attachments[a].user_att;
         msrtss = true;
      }
      VK_FROM_HANDLE(tu_image_view, view,
                     pRenderingInfo->pColorAttachments[i].imageView);
      cmd->state.attachments[a] = view;

      /* A fixed-function resolve mixed into a custom resolve pass lives on
       * the main subpass, not the custom resolve subpass.
       */
      if (cmd->dynamic_pass.subpass_count > 1 &&
          cmd->dynamic_subpasses[1].color_attachments[i].attachment !=
             VK_ATTACHMENT_UNUSED) {
         a = cmd->dynamic_subpasses[1].color_attachments[i].attachment;
      } else {
         a = cmd->dynamic_subpasses[0].resolve_attachments[i].attachment;
      }

      if (!msrtss && a != VK_ATTACHMENT_UNUSED) {
         VK_FROM_HANDLE(tu_image_view, resolve_view,
                        pRenderingInfo->pColorAttachments[i].resolveImageView);
         cmd->state.attachments[a] = resolve_view;
      }
   }

   uint32_t a = cmd->dynamic_subpasses[0].depth_stencil_attachment.attachment;
   if (pRenderingInfo->pDepthAttachment || pRenderingInfo->pStencilAttachment) {
      if (pRenderingInfo->pDepthAttachment && pRenderingInfo->pDepthAttachment->imageView) {
         tu_prism_note_depth_pass(cmd, pRenderingInfo->pDepthAttachment->imageView,
                                  pRenderingInfo->renderArea.extent);
      }
      const struct VkRenderingAttachmentInfo *common_info =
         (pRenderingInfo->pDepthAttachment &&
          pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE) ?
         pRenderingInfo->pDepthAttachment :
         pRenderingInfo->pStencilAttachment;
      if (common_info && common_info->imageView != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(tu_image_view, view, common_info->imageView);
         if (pRenderingInfo->pDepthAttachment) {
            cmd->state.clear_values[a].depthStencil.depth =
               pRenderingInfo->pDepthAttachment->clearValue.depthStencil.depth;
         }

         if (pRenderingInfo->pStencilAttachment) {
            cmd->state.clear_values[a].depthStencil.stencil =
               pRenderingInfo->pStencilAttachment->clearValue.depthStencil.stencil;
         }

         bool msrtss = false;
         if (a >= cmd->dynamic_pass.user_attachment_count) {
            a = cmd->dynamic_pass.attachments[a].user_att;
            msrtss = true;
         }

         cmd->state.attachments[a] = view;

         if (!msrtss && cmd->dynamic_subpasses[0].resolve_count >
             cmd->dynamic_subpasses[0].color_count) {
            VK_FROM_HANDLE(tu_image_view, resolve_view,
                           common_info->resolveImageView);
            a = cmd->dynamic_subpasses[0].resolve_attachments[cmd->dynamic_subpasses[0].color_count].attachment;
            cmd->state.attachments[a] = resolve_view;
         }

         /* A fixed-function resolve mixed into a custom resolve pass lives on
          * the main subpass, not the custom resolve subpass.
          */
         if (cmd->dynamic_pass.subpass_count > 1 &&
             cmd->dynamic_subpasses[1].depth_stencil_attachment.attachment !=
             VK_ATTACHMENT_UNUSED) {
            a = cmd->dynamic_subpasses[1].depth_stencil_attachment.attachment;
            if (a != VK_ATTACHMENT_UNUSED) {
               VK_FROM_HANDLE(tu_image_view, resolve_view,
                              common_info->resolveImageView);
               cmd->state.attachments[a] = resolve_view;
            }
         }
      }
   }

   a = cmd->dynamic_pass.fragment_density_map.attachment;
   if (a != VK_ATTACHMENT_UNUSED) {
      const VkRenderingFragmentDensityMapAttachmentInfoEXT *fdm_info =
         vk_find_struct_const(pRenderingInfo->pNext,
                              RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_INFO_EXT);
      VK_FROM_HANDLE(tu_image_view, view, fdm_info->imageView);
      cmd->state.attachments[a] = view;
   }

   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);

   const VkRenderingInputAttachmentIndexInfoKHR rial_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_common_CmdSetRenderingInputAttachmentIndicesKHR(commandBuffer, &rial_info);

   a = cmd->dynamic_subpasses[0].fsr_attachment;
   if (a != VK_ATTACHMENT_UNUSED) {
      const VkRenderingFragmentShadingRateAttachmentInfoKHR *fsr_info =
         vk_find_struct_const(pRenderingInfo->pNext,
                              RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR);
      VK_FROM_HANDLE(tu_image_view, view, fsr_info->imageView);
      cmd->state.attachments[a] = view;
   }

   VkResult result = tu_setup_dynamic_msrtss(cmd);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_choose_gmem_layout(cmd);

   cmd->state.renderpass_cache.pending_flush_bits =
      cmd->state.cache.pending_flush_bits;
   cmd->state.renderpass_cache.flush_bits = 0;

   bool resuming = pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT;
   bool suspending = pRenderingInfo->flags & VK_RENDERING_SUSPENDING_BIT;
   cmd->state.suspending = suspending;
   cmd->state.resuming = resuming;

   /* A chain still suspended at vkEndCommandBuffer() is rendered from a new
    * command buffer by tu_insert_dynamic_cmdbufs(), which starts with no
    * pending flushes, so emit the flushes of earlier barriers here.
    */
   if (suspending && !resuming)
      tu_emit_cache_flush<CHIP>(cmd);

   if (!resuming && cmd->device->dbg_renderpass_stomp_cs) {
      tu_cs_emit_call(&cmd->cs, cmd->device->dbg_renderpass_stomp_cs);
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   }

   /* We can't track LRZ across command buffer boundaries, so we have to
    * disable LRZ when resuming/suspending unless we can track on the GPU.
    */
   if ((resuming || suspending) &&
       !cmd->device->physical_device->info->props.has_lrz_dir_tracking) {
      cmd->state.lrz.valid = false;
   } else {
      if (resuming)
         tu_lrz_begin_resumed_renderpass<CHIP>(cmd);
      else
         tu_lrz_begin_renderpass<CHIP>(cmd);
   }

   tu_renderpass_begin(cmd);

   if (suspending) {
      cmd->state.suspended_pass.pass = cmd->state.pass;
      cmd->state.suspended_pass.subpass = cmd->state.subpass;
      cmd->state.suspended_pass.framebuffer = cmd->state.framebuffer;
      memcpy(cmd->state.suspended_pass.render_areas,
             cmd->state.render_areas, sizeof(cmd->state.render_areas));
      cmd->state.suspended_pass.per_layer_render_area =
         cmd->state.per_layer_render_area;
      cmd->state.suspended_pass.fdm_any_subsampled =
         cmd->state.fdm_any_subsampled;
      cmd->state.suspended_pass.fdm_custom_resolve_subsampled =
         cmd->state.fdm_custom_resolve_subsampled;
      cmd->state.suspended_pass.attachments = cmd->state.attachments;
      cmd->state.suspended_pass.clear_values = cmd->state.clear_values;
      cmd->state.suspended_pass.gmem_layout = cmd->state.gmem_layout;
      cmd->state.suspended_pass.gmem_layout_divisor = cmd->state.gmem_layout_divisor;
      cmd->state.suspended_pass.hybrid_z = cmd->state.hybrid_z;
   }

   tu_fill_render_pass_state(&cmd->state.vk_rp,
                             &cmd->state.vk_mv,
                             cmd->state.pass, cmd->state.subpass);

   if (!cmd->patchpoints_ctx)
      cmd->patchpoints_ctx = ralloc_context(NULL);

   if (!resuming) {
      tu_emit_subpass_begin<CHIP>(cmd);
   } else {
      /* Even resuming vkCmdBeginRendering resets RT and input attachment locations, so we have to re-emit them. */
      tu_emit_rendering_attachment_locations<CHIP>(cmd);
      tu_set_input_attachments<CHIP>(cmd, cmd->state.subpass);
   }

   if (suspending && !resuming) {
      /* entering a chain */
      switch (cmd->state.suspend_resume) {
      case SR_NONE:
         cmd->state.suspend_resume = SR_IN_CHAIN;
         break;
      case SR_AFTER_PRE_CHAIN:
         cmd->state.suspend_resume = SR_IN_CHAIN_AFTER_PRE_CHAIN;
         break;
      case SR_IN_PRE_CHAIN:
      case SR_IN_CHAIN:
      case SR_IN_CHAIN_AFTER_PRE_CHAIN:
         UNREACHABLE("suspending render pass not followed by resuming pass");
         break;
      }
   }

   if (resuming && cmd->state.suspend_resume == SR_NONE)
      cmd->state.suspend_resume = SR_IN_PRE_CHAIN;
}
TU_GENX(tu_CmdBeginRendering);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdSetRenderingAttachmentLocationsKHR(
   VkCommandBuffer commandBuffer,
   const VkRenderingAttachmentLocationInfoKHR *pLocationInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   vk_common_CmdSetRenderingAttachmentLocationsKHR(commandBuffer, pLocationInfo);

   tu_emit_rendering_attachment_locations<CHIP>(cmd);
   if ((cmd->device->vk.enabled_extensions.EXT_blend_operation_advanced ||
        cmd->device->vk.enabled_extensions.EXT_shader_tile_image) &&
       cmd->state.subpass->color_count > 0)
      tu_set_input_attachments<CHIP>(cmd, cmd->state.subpass);
}
TU_GENX(tu_CmdSetRenderingAttachmentLocationsKHR);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdSetRenderingInputAttachmentIndicesKHR(
   VkCommandBuffer commandBuffer,
   const VkRenderingInputAttachmentIndexInfoKHR *pLocationInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   const uint8_t old_depth_att = cmd->vk.dynamic_graphics_state.ial.depth_att;
   const uint8_t old_stencil_att = cmd->vk.dynamic_graphics_state.ial.stencil_att;

   vk_common_CmdSetRenderingInputAttachmentIndicesKHR(commandBuffer, pLocationInfo);

   const struct vk_input_attachment_location_state *ial =
      &cmd->vk.dynamic_graphics_state.ial;

   if (old_depth_att != ial->depth_att ||
       old_stencil_att != ial->stencil_att)
      cmd->state.dirty |= TU_CMD_DIRTY_LRZ;

   struct tu_subpass *subpass = &cmd->dynamic_subpasses[0];

   for (unsigned i = 0; i < ARRAY_SIZE(cmd->dynamic_input_attachments); i++) {
      subpass->input_attachments[i].attachment = VK_ATTACHMENT_UNUSED;
   }

   unsigned input_count = 0;
   for (unsigned i = 0; i < subpass->color_count; i++) {
      if (ial->color_map[i] == MESA_VK_ATTACHMENT_UNUSED)
         continue;
      subpass->input_attachments[ial->color_map[i] + TU_DYN_INPUT_ATT_OFFSET].attachment =
         subpass->color_attachments[i].attachment;
      input_count = MAX2(input_count, ial->color_map[i] + TU_DYN_INPUT_ATT_OFFSET + 1);
   }

   if (ial->depth_att != MESA_VK_ATTACHMENT_UNUSED) {
      if (ial->depth_att == MESA_VK_ATTACHMENT_NO_INDEX) {
         subpass->input_attachments[0].attachment =
            subpass->depth_stencil_attachment.attachment;
         input_count = MAX2(input_count, 1);
      } else {
         subpass->input_attachments[ial->depth_att + TU_DYN_INPUT_ATT_OFFSET].attachment =
            subpass->depth_stencil_attachment.attachment;
         input_count = MAX2(input_count, ial->depth_att + TU_DYN_INPUT_ATT_OFFSET + 1);
      }
   }

   if (ial->stencil_att != MESA_VK_ATTACHMENT_UNUSED) {
      if (ial->stencil_att == MESA_VK_ATTACHMENT_NO_INDEX) {
         subpass->input_attachments[0].attachment =
            subpass->depth_stencil_attachment.attachment;
         input_count = MAX2(input_count, 1);
      } else {
         subpass->input_attachments[ial->stencil_att + TU_DYN_INPUT_ATT_OFFSET].attachment =
            subpass->depth_stencil_attachment.attachment;
         input_count = MAX2(input_count, ial->stencil_att + TU_DYN_INPUT_ATT_OFFSET + 1);
      }
   }

   subpass->input_count = input_count;
   /* input_attachments point to the same cmd_buffer->dynamic_input_attachments for main and custom resolve subpasses,
    * while input_count needs to be explicitly set for both.
    */
   if (cmd->dynamic_pass.subpass_count > 1) {
      cmd->dynamic_subpasses[1].input_count = input_count;
   }

   tu_set_input_attachments<CHIP>(cmd, cmd->state.subpass);
}
TU_GENX(tu_CmdSetRenderingInputAttachmentIndicesKHR);

template <chip CHIP>
static void
tu_next_subpass_lrz(struct tu_cmd_buffer *cmd,
                    const struct tu_subpass *subpass,
                    const struct tu_subpass *new_subpass)
{
   /* LRZ state depends on tu_subpass::input_attachments_written */
   cmd->state.dirty |= TU_CMD_DIRTY_LRZ;

   /* If custom resolve writes depth LRZ shouldn't be used for it. */
   if (new_subpass->custom_resolve) {
      if (new_subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED)
         tu_lrz_disable_during_renderpass<CHIP>(cmd, "Custom resolve writes depth");
      return;
   }

   /* Track LRZ valid state
    *
    * TODO: Improve this tracking for keeping the state of the past depth/stencil images,
    * so if they become active again, we reuse its old state.
    */
   if (new_subpass->depth_stencil_attachment.attachment != subpass->depth_stencil_attachment.attachment) {
      tu_lrz_disable_during_renderpass<CHIP>(cmd, "Depth/stencil attachment changed between subpasses");
   }
}

template <chip CHIP>
static void
tu_emit_subpass_stores(struct tu_cmd_buffer *cmd,
                       const struct tu_subpass *subpass)
{
   struct tu_cs *cs = &cmd->draw_cs;

   if (cmd->state.tiling->possible) {
      if (cmd->state.pass->has_fdm)
         tu_cs_set_writeable(cs, true);

      tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_GMEM);

      struct tu_resolve_group resolve_group = {};

      tu6_emit_gmem_stores<CHIP>(cmd, &cmd->draw_cs, &resolve_group, subpass);

      tu_emit_resolve_group<CHIP>(cmd, cs, &resolve_group);

      tu_cond_exec_end(cs);

      if (cmd->state.pass->has_fdm)
         tu_cs_set_writeable(cs, false);

      tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_SYSMEM);
   }

   tu6_emit_sysmem_resolves<CHIP>(cmd, cs, subpass);

   if (cmd->state.tiling->possible)
      tu_cond_exec_end(cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdNextSubpass2(VkCommandBuffer commandBuffer,
                   const VkSubpassBeginInfo *pSubpassBeginInfo,
                   const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (TU_DEBUG(DYNAMIC)) {
      vk_common_CmdNextSubpass2(commandBuffer, pSubpassBeginInfo,
                                pSubpassEndInfo);
      return;
   }

   const struct tu_subpass *subpass = cmd->state.subpass++;
   const struct tu_subpass *new_subpass = cmd->state.subpass;

   tu_next_subpass_lrz<CHIP>(cmd, subpass, new_subpass);

   tu_emit_subpass_stores<CHIP>(cmd, subpass);

   /* Handle dependencies for the next subpass */
   tu_subpass_barrier<CHIP>(cmd, &cmd->state.subpass->start_barrier, false);
   cmd->state.blit_cache_cleaned = false;
   cmd->state.dirty |= TU_CMD_DIRTY_FS;

   if (cmd->state.subpass->feedback_invalidate) {
      tu_feedback_invalidate<CHIP>(cmd);
   }

   tu_fill_render_pass_state(&cmd->state.vk_rp,
                             &cmd->state.vk_mv,
                             cmd->state.pass, new_subpass);
   tu_emit_subpass_begin<CHIP>(cmd);
}
TU_GENX(tu_CmdNextSubpass2);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginCustomResolveEXT(VkCommandBuffer commandBuffer,
                            const VkBeginCustomResolveInfoEXT *pBeginShaderResolveInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   const struct tu_subpass *subpass = &cmd->dynamic_subpasses[0];

   const struct tu_subpass *new_subpass = &cmd->dynamic_subpasses[1];
   cmd->state.subpass = new_subpass;

   tu_next_subpass_lrz<CHIP>(cmd, subpass, new_subpass);
   tu_emit_subpass_stores<CHIP>(cmd, subpass);

   tu_fill_render_pass_state(&cmd->state.vk_rp,
                             &cmd->state.vk_mv,
                             cmd->state.pass, new_subpass);
   tu_emit_subpass_begin<CHIP>(cmd);
}
TU_GENX(tu_CmdBeginCustomResolveEXT);

static uint32_t
tu6_user_consts_size(const struct tu_const_state *const_state,
                     bool ldgk,
                     bool load_shader_consts_via_preamble,
                     mesa_shader_stage type)
{
   uint32_t dwords = 0;

   if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE) {
      unsigned num_units = const_state->push_consts.dwords;
      dwords += 4 + num_units;
      assert(num_units > 0);
   }

   if (ldgk) {
      dwords += 6 + (2 * const_state->num_inline_ubos + 4);
   } else {
      dwords += 8 * const_state->num_inline_ubos;
   }

   if (const_state->num_bindless_base_addresses > 0) {
      if (load_shader_consts_via_preamble) {
         if (const_state->bindless_base_addrs_ubo.idx != -1)
            dwords += 6 + (2 * const_state->num_bindless_base_addresses + 4);
      } else {
         dwords += 4 + align(const_state->num_bindless_base_addresses * 2, 4);
      }
   }

   return dwords;
}

static void
tu6_emit_per_stage_push_consts(struct tu_cs *cs,
                               const struct tu_const_state *const_state,
                               const struct ir3_const_state *ir_const_state,
                               mesa_shader_stage type,
                               uint32_t *push_constants)
{
   if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE) {
      unsigned num_units = const_state->push_consts.dwords;
      unsigned offset_vec4 =
         ir_const_state->allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS]
            .offset_vec4;
      assert(num_units > 0);

      /* DST_OFF and NUM_UNIT requires vec4 units */
      tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3 + num_units);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset_vec4) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(num_units / 4));
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);

      unsigned lo = const_state->push_consts.lo_dwords;
      for (unsigned i = 0; i < num_units; i++)
         tu_cs_emit(cs, push_constants[i + lo]);
   }
}

static void
tu6_emit_inline_ubo(struct tu_cs *cs,
                    const struct tu_const_state *const_state,
                    unsigned constlen,
                    mesa_shader_stage type,
                    struct tu_descriptor_state *descriptors)
{
   assert(const_state->num_inline_ubos == 0 || !cs->device->physical_device->info->props.load_shader_consts_via_preamble);

   /* Emit loads of inline uniforms. These load directly from the uniform's
    * storage space inside the descriptor set.
    */
   for (unsigned i = 0; i < const_state->num_inline_ubos; i++) {
      const struct tu_inline_ubo *ubo = &const_state->ubos[i];

      if (constlen <= ubo->const_offset_vec4)
         continue;

      uint64_t va = descriptors->set_iova[ubo->base] & ~0x3f;

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), ubo->push_address ? 7 : 3);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(ubo->const_offset_vec4) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
            CP_LOAD_STATE6_0_STATE_SRC(ubo->push_address ? SS6_DIRECT : SS6_INDIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(MIN2(ubo->size_vec4, constlen - ubo->const_offset_vec4)));
      if (ubo->push_address) {
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit_qw(cs, va + ubo->offset);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
      } else {
         tu_cs_emit_qw(cs, va + ubo->offset);
      }
   }
}

static void
tu7_emit_inline_ubo(struct tu_cs *cs,
                    const struct tu_const_state *const_state,
                    const struct ir3_const_state *ir_const_state,
                    unsigned constlen,
                    mesa_shader_stage type,
                    struct tu_descriptor_state *descriptors)
{
   uint64_t addresses[7] = {0};
   unsigned offset = const_state->inline_uniforms_ubo.idx;

   if (offset == -1)
      return;

   for (unsigned i = 0; i < const_state->num_inline_ubos; i++) {
      const struct tu_inline_ubo *ubo = &const_state->ubos[i];

      uint64_t va = descriptors->set_iova[ubo->base] & ~0x3f;
      addresses[i] = va + ubo->offset;
   }

   /* A7XX TODO: Emit data via sub_cs instead of NOP */
   uint64_t iova = tu_cs_emit_data_nop(cs, reinterpret_cast<uint32_t *>(addresses),
                                       const_state->num_inline_ubos * 2, 4);

   tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 5);
   tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(1));
   tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
   tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
   int size_vec4s = DIV_ROUND_UP(const_state->num_inline_ubos * 2, 4);
   tu_cs_emit_qw(cs, iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32));
}

static void
tu_emit_inline_ubo(struct tu_cs *cs,
                   const struct tu_const_state *const_state,
                   const struct ir3_const_state *ir_const_state,
                   unsigned constlen,
                   mesa_shader_stage type,
                   struct tu_descriptor_state *descriptors)
{
   if (!const_state->num_inline_ubos)
      return;

   if (cs->device->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk) {
      tu7_emit_inline_ubo(cs, const_state, ir_const_state, constlen, type, descriptors);
   } else {
      tu6_emit_inline_ubo(cs, const_state, constlen, type, descriptors);
   }
}

static void
tu6_emit_shared_consts(struct tu_cs *cs,
                       const struct tu_push_constant_range *shared_consts,
                       uint32_t *push_constants,
                       bool compute)
{
   if (shared_consts->dwords > 0) {
      /* Offset and num_units for shared consts are in units of dwords. */
      unsigned num_units = shared_consts->dwords;
      unsigned offset = shared_consts->lo_dwords;

      enum a6xx_state_type st = compute ? ST6_UBO : ST6_CONSTANTS;
      uint32_t cp_load_state = compute ? CP_LOAD_STATE6_FRAG : CP_LOAD_STATE6;

      tu_cs_emit_pkt7(cs, cp_load_state, 3 + num_units);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
            CP_LOAD_STATE6_0_STATE_TYPE(st) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(SB6_UAV) |
            CP_LOAD_STATE6_0_NUM_UNIT(num_units));
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);

      for (unsigned i = 0; i < num_units; i++)
         tu_cs_emit(cs, push_constants[i + offset]);
   }
}

template <chip CHIP>
static void
tu7_emit_shared_preamble_consts(
   struct tu_cs *cs,
   const struct tu_push_constant_range *shared_consts,
   uint32_t *push_constants)
{
   tu_cs_emit_pkt4(cs, SP_SHARED_CONSTANT_GFX_REG(CHIP, shared_consts->lo_dwords).reg,
                   shared_consts->dwords);
   tu_cs_emit_array(cs, push_constants + shared_consts->lo_dwords,
                    shared_consts->dwords);
}

static uint32_t
tu6_const_size(struct tu_cmd_buffer *cmd,
               const struct tu_push_constant_range *shared_consts,
               bool compute)
{
   uint32_t dwords = 0;

   if (shared_consts->type == IR3_PUSH_CONSTS_SHARED) {
      dwords += shared_consts->dwords + 4;
   } else if (shared_consts->type == IR3_PUSH_CONSTS_SHARED_PREAMBLE) {
      dwords += shared_consts->dwords + 1;
   }

   bool ldgk = cmd->device->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk;
   bool load_shader_consts_via_preamble =
      cmd->device->physical_device->info->props.load_shader_consts_via_preamble;
   if (compute) {
      dwords +=
         tu6_user_consts_size(&cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state,
                              ldgk,
                              load_shader_consts_via_preamble,
                              MESA_SHADER_COMPUTE);
   } else {
      for (uint32_t type = MESA_SHADER_VERTEX; type <= MESA_SHADER_FRAGMENT; type++) {
         if (!cmd->state.shaders[type])
            continue;
         dwords += tu6_user_consts_size(&cmd->state.shaders[type]->const_state,
                                        ldgk,
                                        load_shader_consts_via_preamble,
                                        static_cast<mesa_shader_stage>(type));
      }
   }

   return dwords;
}

static void
fill_bindless_base_addresses(const struct tu_const_state *const_state,
                             struct tu_descriptor_state *descriptors,
                             uint64_t *addresses)
{
   assert(const_state->num_bindless_base_addresses <= MAX_SETS);

   if (const_state->uses_descriptor_heaps) {
      if (const_state->num_bindless_base_addresses > TU_HEAP_RESOURCE)
         addresses[TU_HEAP_RESOURCE] = descriptors->resource_heap_iova & ~0x3full;
      return;
   }

   for (unsigned i = 0; i < const_state->num_bindless_base_addresses; i++)
      addresses[i] = descriptors->set_iova[i] & ~0x3f;
}

static void
tu6_emit_bindless_base_addresses(struct tu_cs *cs,
                                 const struct tu_const_state *const_state,
                                 const struct ir3_const_state *ir_const_state,
                                 mesa_shader_stage type,
                                 struct tu_descriptor_state *descriptors)
{
   uint64_t addresses[MAX_SETS] = {0};
   fill_bindless_base_addresses(const_state, descriptors, addresses);

   uint32_t offset =
      ir_const_state->allocs.consts[IR3_CONST_ALLOC_BINDLESS_BASE_ADDRS]
         .offset_vec4;
   unsigned num_dwords = align(const_state->num_bindless_base_addresses * 2, 4);

   tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3 + num_dwords);
   tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(num_dwords / 4));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);

   for (unsigned i = 0; i < const_state->num_bindless_base_addresses; i++)
      tu_cs_emit_qw(cs, addresses[i]);

   for (unsigned i = const_state->num_bindless_base_addresses * 2;
        i < num_dwords; i++)
      tu_cs_emit(cs, 0);
}

static void
tu7_emit_bindless_base_addresses(struct tu_cs *cs,
                                 const struct tu_const_state *const_state,
                                 mesa_shader_stage type,
                                 struct tu_descriptor_state *descriptors)
{
   uint64_t addresses[MAX_SETS] = {0};
   int ubo_offset = const_state->bindless_base_addrs_ubo.idx;
   if (ubo_offset < 0)
      return;

   fill_bindless_base_addresses(const_state, descriptors, addresses);

   /* A7XX TODO: Emit data via sub_cs instead of NOP */
   uint64_t iova = tu_cs_emit_data_nop(
      cs, reinterpret_cast<uint32_t *>(addresses), const_state->num_bindless_base_addresses * 2, 4);
   unsigned size_vec4s =
      DIV_ROUND_UP(const_state->num_bindless_base_addresses * 2, 4);

   tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 5);
   tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(ubo_offset) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(1));
   tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
   tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
   tu_cs_emit_qw(cs, iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32));
}

static void
tu_emit_bindless_base_addresses(struct tu_cs *cs,
                                const struct tu_const_state *const_state,
                                const struct ir3_const_state *ir_const_state,
                                mesa_shader_stage type,
                                struct tu_descriptor_state *descriptors)
{
   if (!const_state->num_bindless_base_addresses)
      return;

   if (cs->device->physical_device->info->props.load_shader_consts_via_preamble) {
      tu7_emit_bindless_base_addresses(cs, const_state, type, descriptors);
   } else {
      tu6_emit_bindless_base_addresses(cs, const_state, ir_const_state, type,
                                       descriptors);
   }
}

template <chip CHIP>
static struct tu_draw_state
tu_emit_consts(struct tu_cmd_buffer *cmd, bool compute)
{
   uint32_t dwords = 0;
   const struct tu_push_constant_range *shared_consts =
      compute ? &cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state.push_consts :
      &cmd->state.program->shared_consts;

   dwords = tu6_const_size(cmd, shared_consts, compute);

   if (dwords == 0)
      return (struct tu_draw_state) {};

   struct tu_cs cs;
   tu_cs_begin_sub_stream(&cmd->sub_cs, dwords, &cs);

   if (shared_consts->type == IR3_PUSH_CONSTS_SHARED) {
      tu6_emit_shared_consts(&cs, shared_consts, cmd->push_constants, compute);
   } else if (shared_consts->type == IR3_PUSH_CONSTS_SHARED_PREAMBLE) {
      tu7_emit_shared_preamble_consts<CHIP>(&cs, shared_consts, cmd->push_constants);
   }

   if (compute) {
      tu6_emit_per_stage_push_consts(
         &cs, &cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state,
         cmd->state.shaders[MESA_SHADER_COMPUTE]->variant->const_state,
         MESA_SHADER_COMPUTE, cmd->push_constants);
      VkPipelineBindPoint comp_bp = cmd->state.dispatching_rt
         ? VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR
         : VK_PIPELINE_BIND_POINT_COMPUTE;
      tu_emit_inline_ubo(
         &cs, &cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state,
         cmd->state.shaders[MESA_SHADER_COMPUTE]->variant->const_state,
         cmd->state.shaders[MESA_SHADER_COMPUTE]->variant->constlen,
         MESA_SHADER_COMPUTE,
         tu_get_descriptors_state(cmd, comp_bp));
      tu_emit_bindless_base_addresses(
         &cs, &cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state,
         cmd->state.shaders[MESA_SHADER_COMPUTE]->variant->const_state,
         MESA_SHADER_COMPUTE,
         tu_get_descriptors_state(cmd, comp_bp));
   } else {
      struct tu_descriptor_state *descriptors =
         tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      for (uint32_t type = MESA_SHADER_VERTEX; type <= MESA_SHADER_FRAGMENT; type++) {
         if (!cmd->state.shaders[type])
            continue;
         const struct tu_program_descriptor_linkage *link =
            &cmd->state.program->link[type];
         tu6_emit_per_stage_push_consts(&cs, &link->tu_const_state,
                                        &link->const_state,
                                        static_cast<mesa_shader_stage>(type),
                                        cmd->push_constants);
         tu_emit_inline_ubo(&cs, &link->tu_const_state,
                            &link->const_state, link->constlen,
                            static_cast<mesa_shader_stage>(type), descriptors);
         tu_emit_bindless_base_addresses(&cs, &link->tu_const_state,
                                         &link->const_state,
                                         static_cast<mesa_shader_stage>(type),
                                         descriptors);
      }
   }

   return tu_cs_end_draw_state(&cmd->sub_cs, &cs);
}

/* Returns true if stencil may be written when depth test fails.
 * This could be either from stencil written on depth test fail itself,
 * or stencil written on the stencil test failure where subsequent depth
 * test may also fail.
 */
static bool
tu6_stencil_written_on_depth_fail(
   const struct vk_stencil_test_face_state *face)
{
   switch (face->op.compare) {
   case VK_COMPARE_OP_ALWAYS:
      /* The stencil op always passes, no need to worry about failOp. */
      return face->op.depth_fail != VK_STENCIL_OP_KEEP;
   case VK_COMPARE_OP_NEVER:
      /* The stencil op always fails, so failOp will always be used. */
      return face->op.fail != VK_STENCIL_OP_KEEP;
   default:
      /* If the stencil test fails, depth may fail as well, so we can write
       * stencil when the depth fails if failOp is not VK_STENCIL_OP_KEEP.
       */
      return face->op.fail != VK_STENCIL_OP_KEEP ||
             face->op.depth_fail != VK_STENCIL_OP_KEEP;
   }
}

/* Returns true if the stencil write result may change based on the result of a
 * depth test.
 */
static bool
tu6_stencil_written_based_on_depth_test(
   const struct vk_stencil_test_face_state *face)
{
   switch (face->op.compare) {
   case VK_COMPARE_OP_ALWAYS:
      /* The stencil op always passes, no need to worry about failOp. */
      return face->op.depth_fail != VK_STENCIL_OP_KEEP ||
             face->op.pass != VK_STENCIL_OP_KEEP;
   case VK_COMPARE_OP_NEVER:
      /* The stencil op always fails, so failOp will always be used. */
      return face->op.fail != VK_STENCIL_OP_KEEP;
   default:
      /* If the stencil test fails, depth may fail as well, so we can write
       * stencil when the depth fails if failOp is not VK_STENCIL_OP_KEEP.
       */
      return face->op.fail != VK_STENCIL_OP_KEEP ||
             face->op.pass != VK_STENCIL_OP_KEEP ||
             face->op.depth_fail != VK_STENCIL_OP_KEEP;
   }
}

/* Various frontends (ANGLE, zink at least) will enable stencil testing with
 * what works out to be no-op writes.  Simplify what they give us into flags
 * that LRZ can use.
 */
static void
tu6_update_simplified_stencil_state(struct tu_cmd_buffer *cmd)
{
   const struct vk_depth_stencil_state *ds =
      &cmd->vk.dynamic_graphics_state.ds;
   bool stencil_test_enable = ds->stencil.test_enable;

   if (!stencil_test_enable) {
      cmd->state.stencil_front_write = false;
      cmd->state.stencil_back_write = false;
      cmd->state.stencil_written_on_depth_fail = false;
      cmd->state.stencil_written_based_on_depth_test = false;
      return;
   }

   bool stencil_front_writemask = ds->stencil.front.write_mask;
   bool stencil_back_writemask = ds->stencil.back.write_mask;

   VkStencilOp front_fail_op = static_cast<VkStencilOp>(ds->stencil.front.op.fail);
   VkStencilOp front_pass_op = static_cast<VkStencilOp>(ds->stencil.front.op.pass);
   VkStencilOp front_depth_fail_op = static_cast<VkStencilOp>(ds->stencil.front.op.depth_fail);
   VkStencilOp back_fail_op = static_cast<VkStencilOp>(ds->stencil.back.op.fail);
   VkStencilOp back_pass_op = static_cast<VkStencilOp>(ds->stencil.back.op.pass);
   VkStencilOp back_depth_fail_op = static_cast<VkStencilOp>(ds->stencil.back.op.depth_fail);

   bool stencil_front_op_writes =
      front_pass_op != VK_STENCIL_OP_KEEP ||
      front_fail_op != VK_STENCIL_OP_KEEP ||
      front_depth_fail_op != VK_STENCIL_OP_KEEP;

   bool stencil_back_op_writes =
      back_pass_op != VK_STENCIL_OP_KEEP ||
      back_fail_op != VK_STENCIL_OP_KEEP ||
      back_depth_fail_op != VK_STENCIL_OP_KEEP;

   cmd->state.stencil_front_write =
      stencil_front_op_writes && stencil_front_writemask;
   cmd->state.stencil_back_write =
      stencil_back_op_writes && stencil_back_writemask;
   cmd->state.stencil_written_on_depth_fail =
      (cmd->state.stencil_front_write &&
       tu6_stencil_written_on_depth_fail(&ds->stencil.front)) ||
      (cmd->state.stencil_back_write &&
       tu6_stencil_written_on_depth_fail(&ds->stencil.back));
   cmd->state.stencil_written_based_on_depth_test =
      (cmd->state.stencil_front_write &&
       tu6_stencil_written_based_on_depth_test(&ds->stencil.front)) ||
      (cmd->state.stencil_back_write &&
       tu6_stencil_written_based_on_depth_test(&ds->stencil.back));
}

static bool
tu6_writes_depth(struct tu_cmd_buffer *cmd, bool depth_test_enable)
{
   bool depth_write_enable =
      cmd->vk.dynamic_graphics_state.ds.depth.write_enable;

   VkCompareOp depth_compare_op = static_cast<VkCompareOp>(
      cmd->vk.dynamic_graphics_state.ds.depth.compare_op);

   bool depth_compare_op_writes = depth_compare_op != VK_COMPARE_OP_NEVER;

   return depth_test_enable && depth_write_enable && depth_compare_op_writes;
}

static bool
tu6_writes_stencil(struct tu_cmd_buffer *cmd)
{
   return cmd->state.stencil_front_write || cmd->state.stencil_back_write;
}

static bool
tu_fs_reads_dynamic_ds_input_attachment(struct tu_cmd_buffer *cmd,
                                        const struct tu_shader *fs)
{
   uint8_t depth_att = cmd->vk.dynamic_graphics_state.ial.depth_att;
   if (depth_att == MESA_VK_ATTACHMENT_UNUSED)
      return false;
   unsigned depth_idx = (depth_att == MESA_VK_ATTACHMENT_NO_INDEX) ? 0 : depth_att + TU_DYN_INPUT_ATT_OFFSET;
   return fs->fs.dynamic_input_attachments_used & (1u << depth_idx);
}

template <chip CHIP>
static void
tu6_build_depth_plane_z_mode(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   enum a6xx_ztest_mode zmode = A6XX_EARLY_Z;
   bool depth_test_enable = cmd->vk.dynamic_graphics_state.ds.depth.test_enable;
   bool stencil_test_enable = cmd->vk.dynamic_graphics_state.ds.stencil.test_enable;
   bool ds_test_enable = depth_test_enable || stencil_test_enable;
   bool depth_write = tu6_writes_depth(cmd, depth_test_enable);
   bool stencil_write = tu6_writes_stencil(cmd);
   const struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   const struct tu_render_pass *pass = cmd->state.pass;
   const struct tu_subpass *subpass = cmd->state.subpass;

   VkFormat depth_format = VK_FORMAT_UNDEFINED;
   if (subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED)
      depth_format = pass->attachments[subpass->depth_stencil_attachment.attachment].format;

   bool fs_kill_fragments =
      fs->variant->has_kill ||
      /* EARLY_Z causes D/S to be written before FS but gl_SampleMask can
       * kill fragments, we cannot have EARLY_Z + gl_SampleMask + D/S writes.
       */
      fs->variant->writes_smask ||
      /* Alpha-to-coverage behaves like a discard. */
      cmd->vk.dynamic_graphics_state.ms.alpha_to_coverage_enable;

   if ((fs_kill_fragments ||
        (cmd->state.pipeline_feedback_loops & VK_IMAGE_ASPECT_DEPTH_BIT) ||
        (cmd->vk.dynamic_graphics_state.feedback_loops &
         VK_IMAGE_ASPECT_DEPTH_BIT) ||
        tu_fs_reads_dynamic_ds_input_attachment(cmd, fs)) &&
       (depth_write || stencil_write)) {
      zmode = A6XX_EARLY_Z_LATE_Z;
   }

   /* If there is explicit depth direction in FS writing gl_FragDepth
    * may be compatible with LRZ test.
    */
   if (fs->variant->writes_pos && zmode == A6XX_EARLY_Z &&
       (cmd->state.lrz.enabled || !cmd->state.lrz.force_late_z)) {
      zmode = A6XX_EARLY_Z_LATE_Z;
   }

   /* "EARLY_Z + discard" would yield incorrect occlusion query result,
    * since Vulkan expects occlusion query to happen after fragment shader.
    */
   if (zmode == A6XX_EARLY_Z && fs_kill_fragments &&
       cmd->state.occlusion_query_may_be_running)
      zmode = A6XX_EARLY_Z_LATE_Z;

   VkCompareOp compare_op =
      cmd->vk.dynamic_graphics_state.ds.depth.compare_op;
   /* This state combination wedges something in GPU causing hang.
    * Forcing A6XX_LATE_Z prevents it. Prop driver does the same.
    */
   if (zmode == A6XX_EARLY_Z_LATE_Z && !depth_write &&
       cmd->state.occlusion_query_may_be_running &&
       (compare_op == VK_COMPARE_OP_ALWAYS ||
        compare_op == VK_COMPARE_OP_NEVER)) {
      zmode = A6XX_LATE_Z;
   }

   if (zmode == A6XX_EARLY_Z_LATE_Z &&
       (cmd->state.stencil_written_on_depth_fail || fs->fs.sample_shading ||
        !vk_format_has_depth(depth_format) || !ds_test_enable)) {
      zmode = A6XX_LATE_Z;
   }

   /* A6XX may hang in sysmem with this combination of states. */
   if (CHIP == A6XX && zmode == A6XX_EARLY_Z_LATE_Z &&
       depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT && fs_kill_fragments &&
       stencil_test_enable && !depth_test_enable)
      zmode = A6XX_LATE_Z;

   if (CHIP == A6XX && FD_QUIRK(cmd->device->physical_device->info, QCTDD05884411_stencil_toggle) &&
       zmode == A6XX_EARLY_Z_LATE_Z && depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT && stencil_test_enable)
      zmode = A6XX_LATE_Z;

   if ((stencil_test_enable && depth_format == VK_FORMAT_S8_UINT) ||
       (ds_test_enable &&
        (fs->fs.lrz.force_late_z || cmd->state.lrz.force_late_z)))
      zmode = A6XX_LATE_Z;

   /* User defined early tests take precedence above all else */
   if (fs->variant->fs.early_fragment_tests)
      zmode = A6XX_EARLY_Z;
   else if (fs->variant->fs.early_and_late_fragment_tests) {
      bool depth_replacing =
         fs->variant->writes_pos ||
         (fs->variant->fs.depth_layout != FRAG_DEPTH_LAYOUT_NONE &&
          fs->variant->fs.depth_layout != FRAG_DEPTH_LAYOUT_UNCHANGED);
      if (!depth_replacing && !fs->variant->writes_stencilref)
         zmode = A6XX_EARLY_Z;
      else
         zmode = A6XX_LATE_Z;
   }

   /* FS bypass requires early Z */
   if (cmd->state.disable_fs)
      zmode = A6XX_EARLY_Z;

   tu_cs_emit_regs(cs, GRAS_SU_DEPTH_PLANE_CNTL(CHIP, .z_mode = zmode));
   tu_cs_emit_regs(cs, A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = zmode));
}

static uint32_t
fs_params_offset(struct tu_cmd_buffer *cmd)
{
   const struct tu_program_descriptor_linkage *link =
      &cmd->state.program->link[MESA_SHADER_FRAGMENT];
   const struct ir3_const_state *const_state = &link->const_state;

   if (const_state->num_driver_params <= IR3_DP_FS_DYNAMIC)
      return 0;

   uint32_t param_offset =
      const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;

   if (param_offset + IR3_DP_FS_DYNAMIC / 4 >= link->constlen)
      return 0;

   return param_offset + IR3_DP_FS_DYNAMIC / 4;
}

static uint32_t
fs_params_size(struct tu_cmd_buffer *cmd)
{
   const struct tu_program_descriptor_linkage *link =
      &cmd->state.program->link[MESA_SHADER_FRAGMENT];
   const struct ir3_const_state *const_state = &link->const_state;

   return DIV_ROUND_UP(const_state->num_driver_params - IR3_DP_FS_DYNAMIC, 4);
}

struct apply_fs_params_state {
   unsigned num_consts;
   bool custom_resolve;
};

static void
fdm_apply_fs_params(struct tu_cmd_buffer *cmd,
                    struct tu_cs *cs,
                    void *data,
                    VkOffset2D common_bin_offset,
                    const VkOffset2D *hw_viewport_offsets,
                    unsigned views,
                    const struct tu_tile_config *config,
                    const VkRect2D *bins,
                    bool binning)
{
   const struct apply_fs_params_state *state =
      static_cast<const struct apply_fs_params_state *>(data);
   unsigned num_consts = state->num_consts;

   for (unsigned i = 0; i < DIV_ROUND_UP(num_consts, 2); i++) {
      /* FDM per layer may be enabled in the shader but not in the renderpass,
       * in which case views will be 1 and we have to replicate the one view
       * to all of the layers.
       */
      unsigned view = MIN2(i, views - 1);
      VkExtent2D tile_frag_area = config->frag_areas[view];
      VkRect2D bin = bins[MIN2(i, views - 1)];
      /* The space HW FragCoord (as well as viewport and scissor) is in is:
       *   - Without custom resolve, rendering space as usual.
       *   - With custom resolve to non-subsampled images, framebuffer
       *     space.
       *   - With custom resolve to subsampled images, subsampled space. Its
       *     origin is subsampled_pos.offset, and it may or may not be scaled
       *     down depending on whether the view is subsampled.
       *
       * For user FragCoord, we need to transform from this space to
       * framebuffer space. However the transform in the shader performs the
       * opposite, so we actually need to transform from framebuffer space to
       * this "custom rendering space". For GMEM FragCoord, we need to
       * transform this space to rendering space.
       */
      VkOffset2D tile_start = common_bin_offset;
      VkExtent2D rendering_frag_area = tile_frag_area;
      VkExtent2D gmem_frag_area = (VkExtent2D) { 1, 1 };
      if (state->custom_resolve) {
         if (config->custom_resolve_subsampled)
            tile_start = config->subsampled_pos[view].offset;
         else
            tile_start = bin.offset;
         if (!(config->subsampled_views & (1u << view)) ||
             !config->custom_resolve_subsampled) {
            rendering_frag_area = (VkExtent2D){ 1, 1 };
            gmem_frag_area = tile_frag_area;
         }
      }
      VkRect2D gmem_bin = bin;
      gmem_bin.offset = tile_start;

      VkOffset2D offset = tu_fdm_per_bin_offset(rendering_frag_area, bin, tile_start);
      VkOffset2D gmem_offset = tu_fdm_per_bin_offset(gmem_frag_area, gmem_bin,
                                                     common_bin_offset);

      tu_cs_emit(cs, rendering_frag_area.width);
      tu_cs_emit(cs, rendering_frag_area.height);
      tu_cs_emit(cs, fui(offset.x));
      tu_cs_emit(cs, fui(offset.y));

      if (i * 2 + 1 < num_consts) {
         tu_cs_emit(cs, fui(1. / gmem_frag_area.width));
         tu_cs_emit(cs, fui(1. / gmem_frag_area.height));
         tu_cs_emit(cs, fui(gmem_offset.x));
         tu_cs_emit(cs, fui(gmem_offset.y));
      }
   }
}

static uint32_t
tu_calc_bary_flags(const struct tu_cmd_buffer *cmd)
{
   uint32_t mode = TU_BARY_MODE_TRI;
   bool allow_strip_primid_swap = false;

   VkPolygonMode poly_mode = cmd->vk.dynamic_graphics_state.rs.polygon_mode;

   if (cmd->state.pipeline_has_mesh && cmd->state.shaders[MESA_SHADER_MESH]) {
      uint32_t prim = cmd->state.shaders[MESA_SHADER_MESH]->mesh.prim_type;
      if (prim == MESA_PRIM_POINTS) {
         mode = TU_BARY_MODE_POINT;
      } else if (prim == MESA_PRIM_LINES) {
         mode = TU_BARY_MODE_LINE;
      } else if (poly_mode == VK_POLYGON_MODE_POINT) {
         mode = TU_BARY_MODE_POINT;
      } else if (poly_mode == VK_POLYGON_MODE_LINE) {
         mode = TU_BARY_MODE_LINE;
      }
   } else if (cmd->state.shaders[MESA_SHADER_GEOMETRY] &&
              cmd->state.shaders[MESA_SHADER_GEOMETRY]->variant) {
      uint32_t prim =
         cmd->state.shaders[MESA_SHADER_GEOMETRY]->variant->gs.output_primitive;
      if (prim == MESA_PRIM_POINTS) {
         mode = TU_BARY_MODE_POINT;
      } else if (prim == MESA_PRIM_LINES || prim == MESA_PRIM_LINE_STRIP ||
                 prim == MESA_PRIM_LINE_LOOP) {
         mode = TU_BARY_MODE_LINE;
      } else if (poly_mode == VK_POLYGON_MODE_POINT) {
         mode = TU_BARY_MODE_POINT;
      } else if (poly_mode == VK_POLYGON_MODE_LINE) {
         mode = TU_BARY_MODE_LINE;
      }
   } else if (cmd->state.shaders[MESA_SHADER_TESS_EVAL] &&
              cmd->state.shaders[MESA_SHADER_TESS_EVAL]->variant) {
      const struct tu_shader *tes = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
      if (tes->tes.tess_output_lower_left == TESS_POINTS) {
         mode = TU_BARY_MODE_POINT;
      } else if (tes->tes.tess_output_lower_left == TESS_LINES) {
         mode = TU_BARY_MODE_LINE;
      } else if (poly_mode == VK_POLYGON_MODE_POINT) {
         mode = TU_BARY_MODE_POINT;
      } else if (poly_mode == VK_POLYGON_MODE_LINE) {
         mode = TU_BARY_MODE_LINE;
      }
   } else {
      VkPrimitiveTopology top = static_cast<VkPrimitiveTopology>(
         cmd->vk.dynamic_graphics_state.ia.primitive_topology);
      switch (top) {
      case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
         mode = TU_BARY_MODE_POINT;
         break;
      case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
         mode = TU_BARY_MODE_LINE;
         break;
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
         allow_strip_primid_swap = true;
         FALLTHROUGH;
      default:
         if (poly_mode == VK_POLYGON_MODE_POINT)
            mode = TU_BARY_MODE_POINT;
         else if (poly_mode == VK_POLYGON_MODE_LINE)
            mode = TU_BARY_MODE_LINE;
         break;
      }
   }

   bool provoking_last =
      cmd->vk.dynamic_graphics_state.rs.provoking_vertex ==
      VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;

   uint32_t flags = mode;
   if (provoking_last)
      flags |= TU_BARY_FLAG_PROVOKING_LAST;
   (void)allow_strip_primid_swap;
   return flags;
}

static void
tu_emit_fdm_params(struct tu_cmd_buffer *cmd,
                   struct tu_cs *cs, struct tu_shader *fs,
                   unsigned num_units)
{
   STATIC_ASSERT(IR3_DP_FS(frag_invocation_count) == IR3_DP_FS_DYNAMIC);
   STATIC_ASSERT(IR3_DP_FS(advanced_blend_enables) == IR3_DP_FS_DYNAMIC + 2);
   STATIC_ASSERT(IR3_DP_FS(bary_flags) == IR3_DP_FS_DYNAMIC + 3);
   uint32_t adv_blend_enables = 0;
   for (uint32_t i = 0;
        i < MIN2(cmd->vk.dynamic_graphics_state.cb.attachment_count, MAX_RTS);
        i++) {
      unsigned loc = cmd->vk.dynamic_graphics_state.cal.color_map[i];
      if (loc != MESA_VK_ATTACHMENT_UNUSED && loc < MAX_RTS &&
          cmd->vk.dynamic_graphics_state.cb.attachments[i].blend_enable) {
         adv_blend_enables |= 1u << loc;
      }
   }
   tu_cs_emit(cs, fs->fs.sample_shading ?
              cmd->vk.dynamic_graphics_state.ms.rasterization_samples : 1);
   tu_cs_emit(cs, cmd->vk.dynamic_graphics_state.ms.alpha_to_coverage_enable);
   tu_cs_emit(cs, adv_blend_enables);
   tu_cs_emit(cs, tu_calc_bary_flags(cmd));

   STATIC_ASSERT(IR3_DP_FS(frag_size) == IR3_DP_FS_DYNAMIC + 4);
   STATIC_ASSERT(IR3_DP_FS(frag_offset) == IR3_DP_FS_DYNAMIC + 6);
   if (num_units > 1) {
      if (fs->fs.has_fdm) {
         struct apply_fs_params_state state = {
            .num_consts = num_units - 1,
            .custom_resolve = cmd->state.subpass->custom_resolve,
         };
         tu_create_fdm_bin_patchpoint(cmd, cs, 4 * (num_units - 1),
                                      TU_FDM_SKIP_BINNING,
                                      fdm_apply_fs_params, state);
      } else {
         for (unsigned i = 0; i < DIV_ROUND_UP((num_units - 1), 2); i++) {
            tu_cs_emit(cs, 1);
            tu_cs_emit(cs, 1);
            tu_cs_emit(cs, fui(0.0f));
            tu_cs_emit(cs, fui(0.0f));
            if (i * 2 + 1 < num_units - 1) {
               tu_cs_emit(cs, fui(1.0));
               tu_cs_emit(cs, fui(1.0));
               tu_cs_emit(cs, fui(0.0));
               tu_cs_emit(cs, fui(0.0));
            }
         }
      }
   }
}

static void
tu6_emit_fs_params(struct tu_cmd_buffer *cmd)
{
   uint32_t offset = fs_params_offset(cmd);

   if (offset == 0) {
      cmd->state.fs_params = (struct tu_draw_state) {};
      return;
   }

   struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   unsigned num_units = fs_params_size(cmd);

   if (fs->fs.has_fdm)
      tu_cs_set_writeable(&cmd->sub_cs, true);

   struct tu_cs cs;
   VkResult result = tu_cs_begin_sub_stream(&cmd->sub_cs, 4 + 4 * num_units, &cs);
   if (result != VK_SUCCESS) {
      tu_cs_set_writeable(&cmd->sub_cs, false);
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_cs_emit_pkt7(&cs, CP_LOAD_STATE6_FRAG, 3 + 4 * num_units);
   tu_cs_emit(&cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
         CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
         CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
         CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_SHADER) |
         CP_LOAD_STATE6_0_NUM_UNIT(num_units));
   tu_cs_emit(&cs, 0);
   tu_cs_emit(&cs, 0);

   tu_emit_fdm_params(cmd, &cs, fs, num_units);

   cmd->state.fs_params = tu_cs_end_draw_state(&cmd->sub_cs, &cs);

   if (fs->fs.has_fdm)
      tu_cs_set_writeable(&cmd->sub_cs, false);
}

static void
tu_emit_discard_rects_params(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   const auto &dr = cmd->vk.dynamic_graphics_state.dr;
   uint32_t rect_count = MIN2(dr.rectangle_count, MESA_VK_MAX_DISCARD_RECTANGLES);

   tu_cs_emit(cs, dr.enable ? 1u : 0u);
   tu_cs_emit(cs, (dr.mode == VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT) ? 1u : 0u);
   tu_cs_emit(cs, rect_count);
   tu_cs_emit(cs, 0u);

   for (unsigned i = 0; i < MESA_VK_MAX_DISCARD_RECTANGLES; i++) {
      if (i < rect_count) {
         const VkRect2D *r = &dr.rectangles[i];
         int64_t x0 = r->offset.x;
         int64_t y0 = r->offset.y;
         int64_t x1 = x0 + (int64_t)r->extent.width;
         int64_t y1 = y0 + (int64_t)r->extent.height;
         tu_cs_emit(cs, (uint32_t)(int32_t)CLAMP(x0, INT32_MIN, INT32_MAX));
         tu_cs_emit(cs, (uint32_t)(int32_t)CLAMP(y0, INT32_MIN, INT32_MAX));
         tu_cs_emit(cs, (uint32_t)(int32_t)CLAMP(x1, INT32_MIN, INT32_MAX));
         tu_cs_emit(cs, (uint32_t)(int32_t)CLAMP(y1, INT32_MIN, INT32_MAX));
      } else {
         tu_cs_emit(cs, 0u);
         tu_cs_emit(cs, 0u);
         tu_cs_emit(cs, 0u);
         tu_cs_emit(cs, 0u);
      }
   }
}

static void
tu7_emit_fs_params(struct tu_cmd_buffer *cmd)
{
   struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   int ubo_offset = fs->const_state.fdm_ubo.idx;
   int dr_offset = fs->const_state.discard_rects_ubo.idx;
   if (ubo_offset < 0 && dr_offset < 0) {
      cmd->state.fs_params = (struct tu_draw_state) {};
      return;
   }

   struct tu_draw_state fdm_ubo = {};
   unsigned num_units = 0;
   if (ubo_offset >= 0) {
      num_units = DIV_ROUND_UP(fs->const_state.fdm_ubo.size, 4);

      if (fs->fs.has_fdm)
         tu_cs_set_writeable(&cmd->sub_cs, true);

      struct tu_cs cs;
      VkResult result =
         tu_cs_begin_sub_stream_aligned(&cmd->sub_cs, num_units, 4, &cs);
      if (result != VK_SUCCESS) {
         tu_cs_set_writeable(&cmd->sub_cs, false);
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }

      tu_emit_fdm_params(cmd, &cs, fs, num_units);

      fdm_ubo = tu_cs_end_draw_state(&cmd->sub_cs, &cs);

      if (fs->fs.has_fdm)
         tu_cs_set_writeable(&cmd->sub_cs, false);
   }

   struct tu_draw_state dr_ubo = {};
   unsigned dr_units = 0;
   if (dr_offset >= 0) {
      dr_units = DIV_ROUND_UP(fs->const_state.discard_rects_ubo.size, 4);
      struct tu_cs cs;
      VkResult result =
         tu_cs_begin_sub_stream_aligned(&cmd->sub_cs, dr_units, 4, &cs);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      tu_emit_discard_rects_params(cmd, &cs);
      dr_ubo = tu_cs_end_draw_state(&cmd->sub_cs, &cs);
   }

   unsigned pkt_dwords = 6 * ((ubo_offset >= 0 ? 1 : 0) + (dr_offset >= 0 ? 1 : 0));
   struct tu_cs cs;
   VkResult result = tu_cs_begin_sub_stream(&cmd->sub_cs, pkt_dwords, &cs);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   if (ubo_offset >= 0) {
      tu_cs_emit_pkt7(&cs, CP_LOAD_STATE6_FRAG, 5);
      tu_cs_emit(&cs,
                 CP_LOAD_STATE6_0_DST_OFF(ubo_offset) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO)|
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_SHADER) |
                 CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(&cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(&cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      tu_cs_emit_qw(&cs,
                    fdm_ubo.iova |
                    static_cast<uint64_t>(A6XX_UBO_1_SIZE(num_units)) << 32);
   }

   if (dr_offset >= 0) {
      tu_cs_emit_pkt7(&cs, CP_LOAD_STATE6_FRAG, 5);
      tu_cs_emit(&cs,
                 CP_LOAD_STATE6_0_DST_OFF(dr_offset) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_SHADER) |
                 CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(&cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(&cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      tu_cs_emit_qw(&cs,
                    dr_ubo.iova |
                    static_cast<uint64_t>(A6XX_UBO_1_SIZE(dr_units)) << 32);
   }

   cmd->state.fs_params = tu_cs_end_draw_state(&cmd->sub_cs, &cs);
}

static void
tu_emit_fs_params(struct tu_cmd_buffer *cmd)
{
   if (cmd->device->compiler->info->props.load_shader_consts_via_preamble)
      tu7_emit_fs_params(cmd);
   else
      tu6_emit_fs_params(cmd);
}

template<chip CHIP>
static void
tu_flush_dynamic_input_attachments(struct tu_cmd_buffer *cmd)
{
   struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   if (fs->fs.read_only_input_attachments)
      cmd->state.rp.read_only_input_attachments = true;

   if (!fs->fs.dynamic_input_attachments_used &&
       !fs->variant->fs.uses_fbfetch_output &&
       !fs->variant->fs.fbfetch_coherent)
      return;

   /* Input attachments may read data from a load op, so we have to invalidate
    * UCHE and force pending blits to complete unless we know it's already
    * been invalidated. This is the same as tu_subpass::feedback_invalidate
    * but for dynamic renderpasses.
    */
   if (!cmd->state.blit_cache_cleaned) {
      tu_feedback_invalidate<CHIP>(cmd);
   }
}

template <chip CHIP>
static VkResult
tu6_draw_common(struct tu_cmd_buffer *cmd,
                struct tu_cs *cs,
                bool indexed,
                /* note: draw_count is 0 for indirect */
                uint32_t draw_count)
{
   const struct tu_program_state *program = cmd->state.program;
   struct tu_render_pass_state *rp = &cmd->state.rp;

   trace_start_draw(
      &cmd->rp_trace, &cmd->draw_cs, cmd, draw_count,
      const_cast<char *>(program->stage_blake3[MESA_SHADER_VERTEX]),
      const_cast<char *>(program->stage_blake3[MESA_SHADER_TESS_CTRL]),
      const_cast<char *>(program->stage_blake3[MESA_SHADER_TESS_EVAL]),
      const_cast<char *>(program->stage_blake3[MESA_SHADER_GEOMETRY]),
      const_cast<char *>(program->stage_blake3[MESA_SHADER_FRAGMENT]));

   if (cmd->state.pipeline_has_mesh) {
      cmd->state.dirty &= ~(TU_CMD_DIRTY_VS_PARAMS | TU_CMD_DIRTY_VERTEX_BUFFERS);
      cmd->state.vs_params = (struct tu_draw_state) {};
      cmd->state.vertex_buffers = (struct tu_draw_state) {};
   }

   /* Emit state first, because it's needed for bandwidth calculations */
   uint32_t dynamic_draw_state_dirty = 0;
   if (!BITSET_IS_EMPTY(cmd->vk.dynamic_graphics_state.dirty) ||
       (cmd->state.dirty & ~TU_CMD_DIRTY_CS_ALL)) {
      dynamic_draw_state_dirty = tu_emit_draw_state<CHIP>(cmd);
   }

   /* Primitive restart value works in non-indexed draws, we have to disable
    * prim restart for such draws since we may read stale restart index.
    */
   if (cmd->state.last_draw_indexed != indexed) {
      cmd->state.last_draw_indexed = indexed;
      BITSET_SET(cmd->vk.dynamic_graphics_state.dirty,
                 MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   }

   /* Fill draw stats for autotuner */
   rp->drawcall_count++;

   rp->drawcall_bandwidth_per_sample_sum +=
      cmd->state.bandwidth.color_bandwidth_per_sample;

   /* add depth memory bandwidth cost */
   const uint32_t depth_bandwidth = cmd->state.bandwidth.depth_cpp_per_sample;
   if (cmd->vk.dynamic_graphics_state.ds.depth.write_enable)
      rp->drawcall_bandwidth_per_sample_sum += depth_bandwidth;
   if (cmd->vk.dynamic_graphics_state.ds.depth.test_enable)
      rp->drawcall_bandwidth_per_sample_sum += depth_bandwidth;

   /* add stencil memory bandwidth cost */
   const uint32_t stencil_bandwidth =
      cmd->state.bandwidth.stencil_cpp_per_sample;
   if (cmd->vk.dynamic_graphics_state.ds.stencil.test_enable)
      rp->drawcall_bandwidth_per_sample_sum += stencil_bandwidth * 2;

   if (cmd->state.dirty & TU_CMD_DIRTY_FS)
      tu_flush_dynamic_input_attachments<CHIP>(cmd);

   struct tu_shader *cur_fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   bool cur_coherent_tile = cur_fs && cur_fs->variant && cur_fs->variant->fs.fbfetch_coherent;
   if (cur_coherent_tile) {
      if (rp->unflushed_draw_writes) {
         tu_flush_for_access<CHIP>(
            cmd->device, &cmd->state.renderpass_cache,
            static_cast<enum tu_cmd_access_mask>(
               TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE |
               TU_ACCESS_CCU_DEPTH_INCOHERENT_WRITE),
            TU_ACCESS_UCHE_READ_GMEM);
         tu_flush_for_stage<CHIP>(cmd->device, &cmd->state.renderpass_cache,
                                  TU_STAGE_BR, TU_STAGE_BR, true);
         rp->unflushed_draw_writes = false;
      }
   } else if (!(cmd->state.raster_order_attachment_access ||
                cmd->state.pipeline_sysmem_single_prim_mode)) {
      rp->unflushed_draw_writes = true;
   }

   tu_emit_cache_flush_renderpass<CHIP>(cmd);

  if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX) ||
      (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      bool primitive_restart_enabled =
         cmd->vk.dynamic_graphics_state.ia.primitive_restart_enable;

      bool primitive_restart = primitive_restart_enabled && indexed;
      bool provoking_vtx_last =
         cmd->vk.dynamic_graphics_state.rs.provoking_vertex ==
         VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;

      uint32_t primitive_cntl_0 =
         PC_CNTL(CHIP, .primitive_restart = primitive_restart,
                 .provoking_vtx_last = provoking_vtx_last)
            .value;
      tu_cs_emit_regs(cs, PC_CNTL(CHIP, .dword = primitive_cntl_0));
      if (CHIP >= A7XX) {
         tu_cs_emit_regs(cs, VPC_PC_CNTL(CHIP, .dword = primitive_cntl_0));
      }
   }

   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_INDEX) ||
       (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      tu_cs_emit_regs(cs, PC_RESTART_INDEX(CHIP,
         cmd->vk.dynamic_graphics_state.ia.primitive_restart_index));
   }

   if (FD_QUIRK(cmd->device->physical_device->info, QCTDD10497382_rt_workaround) &&
       cmd->state.program->uses_ray_intersection) {
      tu_set_render_mode<CHIP>(cs, { .shader_uses_rt = true });
   }

   /* Early exit if there is nothing to emit, saves CPU cycles */
   uint32_t dirty = cmd->state.dirty;
   if (!dynamic_draw_state_dirty && !(dirty & ~TU_CMD_DIRTY_CS_ALL))
      return VK_SUCCESS;

   struct tu_tess_params *tess_params = &cmd->state.tess_params;
   if ((dirty & TU_CMD_DIRTY_TESS_PARAMS) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_TS_DOMAIN_ORIGIN) ||
       (dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      bool tess_upper_left_domain_origin =
         static_cast<VkTessellationDomainOrigin>(cmd->vk.dynamic_graphics_state.ts.domain_origin) ==
         VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT;
      tu_cs_emit_regs(cs, PC_DS_PARAM(CHIP,
            .spacing = tess_params->spacing,
            .output = tess_upper_left_domain_origin ?
               tess_params->output_upper_left :
               tess_params->output_lower_left));
   }

   if (((cmd->state.dirty & (TU_CMD_DIRTY_TES | TU_CMD_DIRTY_TCS)) ||
        BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                    MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS)) &&
       cmd->state.shaders[MESA_SHADER_TESS_CTRL]->variant) {
      const struct tu_shader *tes = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
      const struct tu_shader *tcs = cmd->state.shaders[MESA_SHADER_TESS_CTRL];

      /* maximum number of patches that can fit in tess factor/param buffers */
      uint32_t subdraw_size =
         tcs->variant->output_size != 0
            ? MIN2(
                 TU_TESS<CHIP>::FACTOR_SIZE /
                    ir3_tess_factor_stride(tes->variant->key.tessellation),
                 TU_TESS<CHIP>::PARAM_SIZE / (tcs->variant->output_size * 4))
            : 0;

      /* For gen8 tess_bo is sized for two draws, adjust subdraw size accordingly: */
      if (CHIP >= A8XX)
         subdraw_size /= 2;

      /* convert from # of patches to draw count */
      subdraw_size *= cmd->vk.dynamic_graphics_state.ts.patch_control_points;

      tu_cs_emit_pkt7(cs, CP_SET_SUBDRAW_SIZE, 1);
      tu_cs_emit(cs, subdraw_size);
   }

   bool dirty_lrz =
      (dirty & (TU_CMD_DIRTY_LRZ | TU_CMD_DIRTY_DISABLE_FS)) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_STENCIL_OP) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE);

   if (dirty_lrz) {
      struct tu_cs cs;
      uint32_t size = 8 +
                      (cmd->device->physical_device->info->props.lrz_track_quirk ? 2 : 0) +
                      (CHIP >= A7XX ? 2 : 0); // A7XX has extra packets from LRZ_CNTL2.

      cmd->state.lrz_and_depth_plane_state =
         tu_cs_draw_state(&cmd->sub_cs, &cs, size);
      tu6_update_simplified_stencil_state(cmd);
      tu6_emit_lrz<CHIP>(cmd, &cs);
      tu6_build_depth_plane_z_mode<CHIP>(cmd, &cs);
   }

   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE)) {
      if (cmd->vk.dynamic_graphics_state.feedback_loops &&
          !cmd->state.rp.disable_gmem) {
         perf_debug(
            cmd->device,
            "Disabling gmem due to VK_EXT_attachment_feedback_loop_layout");
         cmd->state.rp.disable_gmem = true;
         cmd->state.rp.force_render_mode_reason =
            "MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE";
      }
   }

   if (dirty & TU_CMD_DIRTY_SHADER_CONSTS)
      cmd->state.shader_const = tu_emit_consts<CHIP>(cmd, false);

   if (dirty & TU_CMD_DIRTY_DESC_SETS)
      tu6_emit_descriptor_sets<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_RS_LINE_MODE) ||
       (cmd->state.dirty & TU_CMD_DIRTY_TES) ||
       (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      tu6_update_msaa_disable<CHIP>(cmd);
   }

   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
       (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      tu6_update_msaa<CHIP>(cmd);
   }

   bool dirty_fs_params = false;
   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_CB_BLEND_ENABLES) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_DR_ENABLE) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_DR_MODE) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_DR_RECTANGLES) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_RS_POLYGON_MODE) ||
       (cmd->state.dirty & (TU_CMD_DIRTY_PROGRAM | TU_CMD_DIRTY_FDM |
                            TU_CMD_DIRTY_TES | TU_CMD_DIRTY_DRAW_STATE))) {
      tu_emit_fs_params(cmd);
      dirty_fs_params = true;
   }

   /* for the first draw in a renderpass, re-emit all the draw states
    *
    * and if a draw-state disabling path (CmdClearAttachments 3D fallback) was
    * used, then draw states must be re-emitted. note however this only happens
    * in the sysmem path, so this can be skipped this for the gmem path (TODO)
    *
    * the two input attachment states are excluded because secondary command
    * buffer doesn't have a state ib to restore it, and not re-emitting them
    * is OK since CmdClearAttachments won't disable/overwrite them
    */
   if (dirty & TU_CMD_DIRTY_DRAW_STATE) {
      tu_pipeline_update_rp_state(&cmd->state);

      tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3 * (TU_DRAW_STATE_COUNT - 2));

      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_PROGRAM_CONFIG, program->config_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS, program->vs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_BINNING, program->vs_binning_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_HS, program->hs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DS, program->ds_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_GS, program->gs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_GS_BINNING, program->gs_binning_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_FS, program->fs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VPC, program->vpc_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_PRIM_MODE_GMEM, cmd->state.prim_order_gmem);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_CONST, cmd->state.shader_const);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DESC_SETS, cmd->state.desc_sets);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DESC_SETS_LOAD, cmd->state.load_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VB, cmd->state.vertex_buffers);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_PARAMS, cmd->state.vs_params);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_FS_PARAMS, cmd->state.fs_params);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_LRZ_AND_DEPTH_PLANE, cmd->state.lrz_and_depth_plane_state);

      for (uint32_t i = 0; i < ARRAY_SIZE(cmd->state.dynamic_state); i++) {
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DYNAMIC + i,
                               cmd->state.dynamic_state[i]);
      }
   } else {
      /* emit draw states that were just updated */
      uint32_t draw_state_count =
         util_bitcount(dynamic_draw_state_dirty) +
         ((dirty & TU_CMD_DIRTY_SHADER_CONSTS) ? 1 : 0) +
         ((dirty & TU_CMD_DIRTY_DESC_SETS) ? 1 : 0) +
         ((dirty & TU_CMD_DIRTY_VERTEX_BUFFERS) ? 1 : 0) +
         ((dirty & TU_CMD_DIRTY_VS_PARAMS) ? 1 : 0) +
         (dirty_fs_params ? 1 : 0) +
         (dirty_lrz ? 1 : 0);

      if (draw_state_count > 0)
         tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3 * draw_state_count);

      if (dirty & TU_CMD_DIRTY_SHADER_CONSTS)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_CONST, cmd->state.shader_const);
      if (dirty & TU_CMD_DIRTY_DESC_SETS) {
         /* tu6_emit_descriptor_sets emitted the cmd->state.desc_sets draw state. */
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DESC_SETS_LOAD, cmd->state.load_state);
      }
      if (dirty & TU_CMD_DIRTY_VERTEX_BUFFERS)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VB, cmd->state.vertex_buffers);
      u_foreach_bit (i, dynamic_draw_state_dirty) {
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DYNAMIC + i,
                               cmd->state.dynamic_state[i]);
      }
      if (dirty & TU_CMD_DIRTY_VS_PARAMS)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_PARAMS, cmd->state.vs_params);
      if (dirty_fs_params)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_FS_PARAMS, cmd->state.fs_params);
      if (dirty_lrz) {
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_LRZ_AND_DEPTH_PLANE, cmd->state.lrz_and_depth_plane_state);
      }
   }

   tu_cs_sanity_check(cs);

   /* There are too many graphics dirty bits to list here, so just list the
    * bits to preserve instead. The only things not emitted here are
    * compute-related state.
    */
   cmd->state.dirty &= TU_CMD_DIRTY_CS_ALL;
   BITSET_ZERO(cmd->vk.dynamic_graphics_state.dirty);
   return VK_SUCCESS;
}

static uint32_t
tu_draw_initiator(struct tu_cmd_buffer *cmd, enum pc_di_src_sel src_sel)
{
   enum pc_di_primtype primtype =
      tu6_primtype(static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology));

   if (primtype == DI_PT_PATCHES0)
      primtype = static_cast<enum pc_di_primtype>(primtype +
                                        cmd->vk.dynamic_graphics_state.ts.patch_control_points);

   uint32_t initiator =
      CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(primtype) |
      CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(src_sel) |
      CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(static_cast<enum a4xx_index_size>(cmd->state.index_size)) |
      CP_DRAW_INDX_OFFSET_0_VIS_CULL(USE_VISIBILITY);

   if (cmd->state.shaders[MESA_SHADER_GEOMETRY]->variant)
      initiator |= CP_DRAW_INDX_OFFSET_0_GS_ENABLE;

   const struct tu_shader *tes = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   if (tes->variant) {
      switch (tes->variant->key.tessellation) {
      case IR3_TESS_TRIANGLES:
         initiator |= CP_DRAW_INDX_OFFSET_0_PATCH_TYPE(TESS_TRIANGLES) |
                      CP_DRAW_INDX_OFFSET_0_TESS_ENABLE;
         break;
      case IR3_TESS_ISOLINES:
         initiator |= CP_DRAW_INDX_OFFSET_0_PATCH_TYPE(TESS_ISOLINES) |
                      CP_DRAW_INDX_OFFSET_0_TESS_ENABLE;
         break;
      case IR3_TESS_QUADS:
         initiator |= CP_DRAW_INDX_OFFSET_0_PATCH_TYPE(TESS_QUADS) |
                      CP_DRAW_INDX_OFFSET_0_TESS_ENABLE;
         break;
      }
   }
   return initiator;
}


static uint32_t
vs_params_offset(struct tu_cmd_buffer *cmd)
{
   const struct tu_program_descriptor_linkage *link =
      &cmd->state.program->link[MESA_SHADER_VERTEX];
   const struct ir3_const_state *const_state = &link->const_state;

   uint32_t param_offset =
      const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;

   if (!ir3_const_can_upload(&const_state->allocs,
                             IR3_CONST_ALLOC_DRIVER_PARAMS, link->constlen))
      return 0;

   /* this layout is required by CP_DRAW_INDIRECT_MULTI */
   STATIC_ASSERT(IR3_DP_VS(draw_id) == 0);
   STATIC_ASSERT(IR3_DP_VS(vtxid_base) == 1);
   STATIC_ASSERT(IR3_DP_VS(instid_base) == 2);
   STATIC_ASSERT(sizeof(struct ir3_driver_params_vs) % 16 == 0);
   STATIC_ASSERT(sizeof(struct ir3_driver_params_vs) == 40 * sizeof(uint32_t));
   /* SW multiview relies on view_index living in the second vec4 (dword 5)
    * so that it survives the zeroing of dwords 0-3 that
    * CP_DRAW_INDIRECT_MULTI does at DST_OFF for indirect draws.
    */
   STATIC_ASSERT(IR3_DP_VS(view_index) == 5);
   STATIC_ASSERT(IR3_DP_VS(draw_id_offset) == 6);

   /* 0 means disabled for CP_DRAW_INDIRECT_MULTI */
   assert(param_offset != 0);

   return param_offset;
}

static struct ir3_driver_params_vs
tu6_build_driver_params_vs(uint32_t draw_id,
                           uint32_t vertex_offset,
                           uint32_t first_instance,
                           uint32_t view_index,
                           uint32_t draw_id_offset)
{
   return (struct ir3_driver_params_vs) {
      .draw_id = draw_id,
      .vtxid_base = vertex_offset,
      .instid_base = first_instance,
      .view_index = view_index,
      .draw_id_offset = draw_id_offset,
   };
}

static void
tu6_get_driver_params_ubo_info(struct tu_cmd_buffer *cmd,
                               int32_t *driver_params_ubo_idx,
                               uint32_t *driver_params_size_vec4)
{
   const struct tu_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   const struct ir3_shader_variant *variant = vs->variant;
   const struct ir3_const_state *const_state = variant->const_state;

   *driver_params_ubo_idx = const_state->driver_params_ubo.idx;
   *driver_params_size_vec4 = DIV_ROUND_UP(const_state->driver_params_ubo.size, 4);
}

static void
tu6_emit_driver_params_ubo(struct tu_cs *cs,
                           uint64_t driver_params_iova,
                           int32_t driver_params_ubo_idx,
                           uint32_t driver_params_size_vec4)
{
   tu_cs_emit_pkt7(cs, CP_LOAD_STATE6_GEOM, 5);
   tu_cs_emit(cs,
              CP_LOAD_STATE6_0_DST_OFF(driver_params_ubo_idx) |
              CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
              CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
              CP_LOAD_STATE6_0_STATE_BLOCK(SB6_VS_SHADER) |
              CP_LOAD_STATE6_0_NUM_UNIT(1));

   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_qw(cs, driver_params_iova |
                 ((uint64_t)A6XX_UBO_1_SIZE(driver_params_size_vec4) << 32));
}

static bool
tu6_allocate_driver_params_vs(struct tu_cmd_buffer *cmd,
                              const struct ir3_driver_params_vs *params,
                              uint64_t *iova)
{
   const unsigned num_vec4 = DIV_ROUND_UP(sizeof(*params), 16);
   struct tu_cs_memory mem;
   VkResult result = tu_cs_alloc(&cmd->sub_cs, num_vec4, 4, &mem);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return false;
   }

   memcpy(mem.map, params, sizeof(*params));
   *iova = mem.iova;
   return true;
}

static void
tu6_emit_driver_params_consts(struct tu_cs *cs,
                              uint32_t offset,
                              unsigned num_vec4,
                              uint64_t consts_iova)
{
   tu_cs_emit_pkt7(cs, CP_LOAD_STATE6_GEOM, 3);
   tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
                   CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                   CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                   CP_LOAD_STATE6_0_STATE_BLOCK(SB6_VS_SHADER) |
                   CP_LOAD_STATE6_0_NUM_UNIT(num_vec4));
   tu_cs_emit_qw(cs, consts_iova);
}

template <chip CHIP>
static void
tu6_emit_vs_params(struct tu_cmd_buffer *cmd,
                   struct tu_cs *indirect_draw_cs,
                   uint32_t draw_id,
                   uint32_t vertex_offset,
                   uint32_t first_instance,
                   uint32_t draw_id_offset = 0,
                   bool indirect = false)
{
   uint32_t offset = vs_params_offset(cmd);

   const bool lower_draw_id = cmd->device->compiler->options.lower_draw_id;
   const bool load_shader_consts_via_preamble =
      cmd->device->physical_device->info->props.load_shader_consts_via_preamble;

   /* When emulating multiview in software the current view index is passed to
    * the VS as a driver param, see tu_sw_multiview_draw(). It lives in the
    * second vec4 so that CP_DRAW_INDIRECT_MULTI, which overwrites the first
    * vec4 at DST_OFF, cannot clobber it.
    */
   const bool sw_multiview = cmd->state.sw_multiview;
   const uint32_t view_index = sw_multiview ? cmd->state.sw_view_index : 0;
   const unsigned num_vec4 = (sw_multiview || lower_draw_id) ? 2 : 1;

   /* Beside re-emitting params when they are changed, we should re-emit
    * them after constants are invalidated via SP_UPDATE_CNTL or after we
    * emit an empty vs params.
    */
   if (!(cmd->state.dirty & (TU_CMD_DIRTY_DRAW_STATE | TU_CMD_DIRTY_VS_PARAMS |
                             TU_CMD_DIRTY_PROGRAM)) &&
       !cmd->state.last_vs_params.empty &&
       (offset == 0 || draw_id == cmd->state.last_vs_params.draw_id) &&
       vertex_offset == cmd->state.last_vs_params.vertex_offset &&
       first_instance == cmd->state.last_vs_params.first_instance &&
       sw_multiview == cmd->state.last_vs_params.sw_multiview &&
       view_index == cmd->state.last_vs_params.view_index &&
       draw_id_offset == cmd->state.last_vs_params.draw_id_offset &&
       indirect == cmd->state.last_vs_params.indirect) {
      return;
   }

   struct ir3_driver_params_vs params = tu6_build_driver_params_vs(
      draw_id, vertex_offset, first_instance, view_index, draw_id_offset);

   uint64_t iova = 0;
   int32_t driver_params_ubo_idx = -1;
   uint32_t driver_params_size_vec4 = 0;
   bool need_ubo = load_shader_consts_via_preamble;
   const bool need_consts = !load_shader_consts_via_preamble || !indirect;

   if (offset) {
      if (need_ubo) {
         tu6_get_driver_params_ubo_info(cmd, &driver_params_ubo_idx,
                                        &driver_params_size_vec4);
         need_ubo = driver_params_ubo_idx >= 0 && driver_params_size_vec4 > 0;
      }

      if (need_ubo || need_consts) {
         if (!tu6_allocate_driver_params_vs(cmd, &params, &iova)) {
            return;
         }
      }
   }

   const bool emit_indirect_ubo_state = need_ubo && indirect_draw_cs;

   uint32_t vs_params_size = 0;
   if (!indirect)
      vs_params_size += 3; /* VFD regs (3) */
   if (emit_indirect_ubo_state)
      vs_params_size += 2; /* SP_UPDATE_CNTL (2) */
   if (offset) {
      if (need_consts)
         vs_params_size += 4; /* CONSTS packet (4) */
      if (need_ubo)
         vs_params_size += 6; /* UBO packet (6) */
   }

   struct tu_cs cs;
   VkResult result = tu_cs_begin_sub_stream(&cmd->sub_cs, vs_params_size, &cs);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   if (!indirect) {
      tu_cs_emit_regs(&cs,
                      A6XX_VFD_INDEX_OFFSET(vertex_offset),
                      A6XX_VFD_INSTANCE_START_OFFSET(first_instance));
   }

   if (emit_indirect_ubo_state) {
      /* Preserve VS state invalidation from tu6_emit_empty_vs_params() so
       * prior CP_LOAD_STATE6_GEOM constant loads cannot override DST_OFF.
       */
      tu_cs_emit_regs(&cs, SP_UPDATE_CNTL(CHIP, .vs_state = true));
   }

   /* It is implemented as INDIRECT load even on a750+ because with UBO
    * lowering it would be tricky to get const offset for to use in multidraw,
    * also we would need to ensure the offset is not 0.
    */
   if (offset) {
      if (need_ubo) {
         tu6_emit_driver_params_ubo(&cs, iova,
                             driver_params_ubo_idx, driver_params_size_vec4);
      }
      if (need_consts)
         tu6_emit_driver_params_consts(&cs, offset,
                                       need_ubo ? 1 : num_vec4, iova);
   }

   cmd->state.last_vs_params.vertex_offset = vertex_offset;
   cmd->state.last_vs_params.first_instance = first_instance;
   cmd->state.last_vs_params.draw_id = draw_id;
   cmd->state.last_vs_params.view_index = view_index;
   cmd->state.last_vs_params.draw_id_offset = draw_id_offset;
   cmd->state.last_vs_params.sw_multiview = sw_multiview;
   cmd->state.last_vs_params.indirect = indirect;
   cmd->state.last_vs_params.empty = false;

   struct tu_cs_entry entry = tu_cs_end_sub_stream(&cmd->sub_cs, &cs);
   cmd->state.vs_params = (struct tu_draw_state) {entry.bo->iova + entry.offset, entry.size / 4};

   cmd->state.dirty |= TU_CMD_DIRTY_VS_PARAMS;

   if (emit_indirect_ubo_state) {
      tu_cs_emit_pkt7(indirect_draw_cs, CP_SET_DRAW_STATE, 3);
      tu_cs_emit_draw_state(indirect_draw_cs, TU_DRAW_STATE_VS_PARAMS,
                            cmd->state.vs_params);
   }
}

template <chip CHIP>
static void
tu6_emit_empty_vs_params(struct tu_cmd_buffer *cmd)
{
   if (cmd->state.sw_multiview && vs_params_offset(cmd)) {
      /* We still have to upload the view index of the current replay. Skip the
       * VFD registers though: CP_DRAW_INDIRECT_MULTI sources VFD_INDEX_OFFSET
       * and VFD_INSTANCE_START_OFFSET from the indirect buffer, and a draw
       * state writing them would clobber those values.
       */
      tu6_emit_vs_params<CHIP>(cmd, NULL, 0, 0, 0, 0, /* indirect = */ true);
      return;
   }

   if (cmd->state.last_vs_params.empty)
      return;

   if (cmd->device->physical_device->info->props.load_shader_consts_via_preamble) {
      struct tu_cs cs;
      cmd->state.vs_params = tu_cs_draw_state(&cmd->sub_cs, &cs, 2);

      /* CP_LOAD_STATE6_GEOM from previous draws can override consts loaded for
       * indirect draws, causing problems like incorrect vertex index computation.
       * VS state invalidation avoids that.
       */
      tu_cs_emit_regs(&cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true));
      assert(cs.cur == cs.end);
   } else {
      cmd->state.vs_params = (struct tu_draw_state) {};
   }
   cmd->state.dirty |= TU_CMD_DIRTY_VS_PARAMS;

   cmd->state.last_vs_params.empty = true;
}

template <chip CHIP>
static struct tu_reg_value
tu_cs_wge_cntl(const struct tu_device *dev, const struct ir3_shader_variant *v, const uint32_t *num_groups);

template <chip CHIP>
static void
tu_emit_mesh_stage_ib(struct tu_cmd_buffer *cmd,
                      mesa_shader_stage stage,
                      uint32_t draw_id,
                      uint32_t view_index,
                      struct tu_draw_state *state_out)
{
   struct tu_shader *shader = cmd->state.shaders[stage];
   const struct ir3_shader_variant *v = shader->variant;
   const struct tu_program_state *prog = cmd->state.program;
   struct tu_descriptor_state *desc =
      tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

   const struct ir3_const_state *ir_cs = v->const_state;
   struct tu_cs_memory dp_mem = {};
   uint32_t dp_vec4s = 0;
   bool emit_dp = false;
   if (cmd->device->physical_device->info->props.load_shader_consts_via_preamble &&
       ir_cs->driver_params_ubo.size > 0) {
      unsigned num_consts = ir_cs->driver_params_ubo.size;
      unsigned subgroup_size = v->info.subgroup_size;
      unsigned subgroup_shift = util_logbase2(subgroup_size);
      struct ir3_driver_params_cs dp = {
         .work_dim = draw_id,
         .subgroup_size = subgroup_size,
         .subgroup_id_shift = subgroup_shift,
         .view_index = view_index,
      };
      dp_vec4s = DIV_ROUND_UP(num_consts, 4);
      if (tu_cs_alloc(&cmd->sub_cs, MAX2(dp_vec4s, 1u), 4, &dp_mem) == VK_SUCCESS) {
         memset(dp_mem.map, 0, MAX2(dp_vec4s, 1u) * 16u);
         memcpy(dp_mem.map, &dp, MIN2(num_consts * 4u, (uint32_t)sizeof(dp)));
         emit_dp = true;
      }
   }

   struct tu_cs ib;
   VkResult res = tu_cs_begin_sub_stream(&cmd->sub_cs, 512, &ib);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      *state_out = (struct tu_draw_state) {};
      return;
   }

   tu6_emit_cs_config<CHIP>(&ib, v, &shader->pvtmem_config, shader->binary_iova);

   bool uses_heaps = shader->const_state.uses_descriptor_heaps;
   uint64_t heap_iova[MAX_SETS] = {};
   unsigned heap_bases = 0;
   if (uses_heaps) {
      if (shader->embedded_samplers_iova) {
         heap_iova[TU_HEAP_EMBEDDED_BASE] =
            shader->embedded_samplers_iova | BINDLESS_DESCRIPTOR_16B;
         heap_bases = TU_HEAP_EMBEDDED_BASE + 1;
      }
      if (desc->resource_heap_iova) {
         heap_iova[TU_HEAP_RESOURCE] =
            (desc->resource_heap_iova & ~0x3full) | BINDLESS_DESCRIPTOR_64B;
         heap_bases = MAX2(heap_bases, TU_HEAP_RESOURCE + 1);
      }
      if (desc->sampler_heap_iova) {
         heap_iova[TU_HEAP_SAMPLER] =
            (desc->sampler_heap_iova & ~0x3full) | BINDLESS_DESCRIPTOR_16B;
         heap_bases = MAX2(heap_bases, TU_HEAP_SAMPLER + 1);
      }
   }
   unsigned sets_bound = uses_heaps ? heap_bases : desc->max_sets_bound;
   unsigned dyn_size = uses_heaps ? 0 : desc->max_dynamic_offset_size;
   const uint64_t *bases_ptr = uses_heaps ? heap_iova : desc->set_iova;
   uint32_t cs_bindless_reg =
      __SP_CS_BINDLESS_BASE_DESCRIPTOR<CHIP>(0, {}).reg;
   {
      /* AQE TASK_IB / MESH_IB parser expects CP_CONTEXT_REG_BUNCH + LOAD_STATE6 packets, not pkt4. */
      with_crb (&ib) {
         for (unsigned i = 0; i < sets_bound; i++) {
            uint64_t val = bases_ptr[i];
            crb.add({ .reg = cs_bindless_reg + i * 2, .value = (uint32_t)val });
            crb.add({ .reg = cs_bindless_reg + i * 2 + 1, .value = (uint32_t)(val >> 32) });
         }
         if (dyn_size) {
            int reserved_set_idx = cmd->device->physical_device->reserved_set_idx;
            assert(reserved_set_idx >= 0);
            uint64_t val = desc->set_iova[reserved_set_idx];
            crb.add({ .reg = cs_bindless_reg + reserved_set_idx * 2, .value = (uint32_t)val });
            crb.add({ .reg = cs_bindless_reg + reserved_set_idx * 2 + 1, .value = (uint32_t)(val >> 32) });
         }
         crb.add(SP_UPDATE_CNTL(CHIP,
            .cs_state = true,
            .cs_uav = true,
            .cs_shared_const = true,
            .cs_bindless = CHIP == A6XX ? 0x1f : 0xff));
      }
   }

   if (prog && prog->shared_consts.type == IR3_PUSH_CONSTS_SHARED) {
      tu6_emit_shared_consts(&ib, &prog->shared_consts, cmd->push_constants, true);
   } else if (prog && prog->shared_consts.type == IR3_PUSH_CONSTS_SHARED_PREAMBLE) {
      if (prog->shared_consts.dwords > 0) {
         with_crb (&ib) {
            for (uint32_t i = 0; i < prog->shared_consts.dwords; i++) {
               crb.add({
                  .reg = SP_SHARED_CONSTANT_GFX_REG(CHIP, prog->shared_consts.lo_dwords + i).reg,
                  .value = cmd->push_constants[prog->shared_consts.lo_dwords + i],
               });
            }
         }
      }
   }

   if (prog) {
      const struct tu_program_descriptor_linkage *link = &prog->link[stage];
      tu6_emit_per_stage_push_consts(&ib, &link->tu_const_state,
                                     &link->const_state, stage, cmd->push_constants);
      tu_emit_inline_ubo(&ib, &link->tu_const_state, &link->const_state,
                         link->constlen, stage, desc);
      tu_emit_bindless_base_addresses(&ib, &link->tu_const_state,
                                      &link->const_state, stage, desc);
      tu6_emit_dynamic_offset(&ib, v, shader, prog);
   }

   if (emit_dp) {
      tu_cs_emit_pkt7(&ib, CP_LOAD_STATE6_FRAG, 5);
      tu_cs_emit(&ib, CP_LOAD_STATE6_0_DST_OFF(ir_cs->driver_params_ubo.idx) |
                      CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                      CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                      CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER) |
                      CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(&ib, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(&ib, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      tu_cs_emit_qw(&ib, dp_mem.iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(dp_vec4s)) << 32));
   }

   with_crb (&ib) {
      if (CHIP >= A7XX)
         crb.add(tu_cs_wge_cntl<CHIP>(cmd->device, v, NULL));
      crb.add(SP_CS_NDRANGE_0(CHIP,
         .kerneldim = 3,
         .localsizex = MAX2(v->local_size[0], 1u) - 1,
         .localsizey = MAX2(v->local_size[1], 1u) - 1,
         .localsizez = MAX2(v->local_size[2], 1u) - 1));
   }

   *state_out = tu_cs_end_draw_state(&cmd->sub_cs, &ib);
}

template <chip CHIP>
static void
tu_emit_mesh_aqe_dispatch(struct tu_cmd_buffer *cmd,
                          struct tu_cs *cs,
                          uint32_t draw_id,
                          uint32_t view_index,
                          bool multiview_en,
                          bool indirect,
                          uint64_t indirect_iova,
                          uint32_t groupCountX,
                          uint32_t groupCountY,
                          uint32_t groupCountZ)
{
   struct tu_shader *ts = cmd->state.shaders[MESA_SHADER_TASK];
   struct tu_shader *ms = cmd->state.shaders[MESA_SHADER_MESH];
   struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   assert(ms && ms->variant);

   uint32_t idx_prim_bytes =
      ms->mesh.prim_type == MESA_PRIM_TRIANGLES ? 8 :
      (ms->mesh.prim_type == MESA_PRIM_LINES ? 6 : 2);
   uint32_t prim_count_mesh_stride = 4;
   uint32_t index_mesh_stride = align(MAX2(ms->mesh.max_primitives_out, 1u) * idx_prim_bytes, 16);
   uint32_t vbe_mesh_stride = ms->mesh.vertex_stride > 0
      ? MAX2(ms->mesh.max_vertices_out, 1u) * ms->mesh.vertex_stride : 0;
   uint32_t spv_mesh_stride = ms->mesh.pp_dwords > 0
      ? align(MAX2(ms->mesh.max_primitives_out, 1u) * ms->mesh.pp_dwords * 4u, 16) : 0;
   uint32_t vis_stride = MAX2(ms->mesh.vis_stride, 0u);

   uint32_t payload_stride = ts ? ts->task.payload_size : ms->mesh.payload_size;
   if (ts && ms->mesh.payload_size > payload_stride)
      payload_stride = ms->mesh.payload_size;
   payload_stride = MAX2(payload_stride, 16u);

   uint32_t bytes_per_mesh = align(prim_count_mesh_stride, 16) + index_mesh_stride +
      vbe_mesh_stride + spv_mesh_stride + align(vis_stride, 16);
   uint32_t mpc = CLAMP((1024u * 1024u) / MAX2(bytes_per_mesh, 16u), 1u, 32u);
   uint32_t tpc = ts ? CLAMP((256u * 1024u) / MAX2(payload_stride, 16u), 1u, 32u) : 1u;

   /* AQE ping-pong double-buffers every scratch ring across chunks (halving
    * each ring size per chunk), so allocate 2x the per-chunk byte size. */
   uint32_t prim_count_sz = align(MAX2(prim_count_mesh_stride * mpc, 64u), 64) * 2u;
   uint32_t index_sz = align(MAX2(index_mesh_stride * mpc, 64u), 64) * 2u;
   uint32_t vbe_sz = align(MAX2(vbe_mesh_stride * mpc, 64u), 64) * 2u;
   uint32_t spv_sz = align(MAX2(spv_mesh_stride * mpc, 64u), 64) * 2u;
   uint32_t vis_sz = align(MAX2(vis_stride * mpc, 64u), 64) * 2u;
   uint32_t payload_sz = align(MAX2(payload_stride * tpc, 64u), 64) * 2u;
   uint32_t mcnt_sz = align(MAX2(24u * tpc, 64u), 64) * 2u;

   uint64_t total_sz = (uint64_t)prim_count_sz + index_sz + vbe_sz +
                       spv_sz + vis_sz + payload_sz + mcnt_sz;
   if (tu_device_ensure_mesh_scratch(cmd->device, total_sz) != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   uint64_t scratch_iova = cmd->device->mesh_scratch_bo->iova;
   uint64_t prim_count_iova = scratch_iova;
   uint64_t index_iova = prim_count_iova + prim_count_sz;
   uint64_t vbe_iova = index_iova + index_sz;
   uint64_t spv_iova = vbe_iova + vbe_sz;
   uint64_t vis_iova = spv_iova + spv_sz;
   uint64_t payload_iova = vis_iova + vis_sz;
   uint64_t mcnt_iova = payload_iova + payload_sz;

   struct tu_draw_state tib_entry = {}, mib_entry = {};
   if (ts)
      tu_emit_mesh_stage_ib<CHIP>(cmd, MESA_SHADER_TASK, draw_id, view_index, &tib_entry);
   tu_emit_mesh_stage_ib<CHIP>(cmd, MESA_SHADER_MESH, draw_id, view_index, &mib_entry);

   struct tu_cs_memory desc_mem;
   if (tu_cs_alloc(&cmd->sub_cs, 26, 4, &desc_mem) != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   enum a8xx_mesh_prim_type mesh_pt =
      ms->mesh.prim_type == MESA_PRIM_POINTS ? MESH_PT_POINTLIST :
      (ms->mesh.prim_type == MESA_PRIM_LINES ? MESH_PT_LINELIST : MESH_PT_TRILIST);

   uint32_t *d = reinterpret_cast<uint32_t *>(desc_mem.map);
   memset(d, 0, 26 * 4);
   d[REG_A8XX_MESH_SHADER_0] =
      COND(ts != NULL, A8XX_MESH_SHADER_0_TASK_SHADER_EN) |
      COND(ms->mesh.writes_cull_primitive, A8XX_MESH_SHADER_0_MESH_VIS_EN) |
      COND(ms->mesh.pp_dwords > 0,
           A8XX_MESH_SHADER_0_USE_PRIMITIVE_VARYINGS |
           A8XX_MESH_SHADER_0_PS_PER_PRIMITIVE_VARYING) |
      A8XX_MESH_SHADER_0_PRIM_TYPE(mesh_pt) |
      A8XX_MESH_SHADER_0_SET_CS_BASE |
      COND(fs != NULL, A8XX_MESH_SHADER_0_SET_PS_BASE);
   if (ts) {
      d[REG_A8XX_MESH_SHADER_TASK_IB_BASE] = (uint32_t)tib_entry.iova;
      d[REG_A8XX_MESH_SHADER_TASK_IB_BASE + 1] = (uint32_t)(tib_entry.iova >> 32);
      d[REG_A8XX_MESH_SHADER_3] = tib_entry.size;
      d[REG_A8XX_MESH_SHADER_TASK_NDRANGE_0] =
         A8XX_MESH_SHADER_TASK_NDRANGE_0_KERNELDIM(3) |
         A8XX_MESH_SHADER_TASK_NDRANGE_0_LOCALSIZEX(MAX2(ts->variant->local_size[0], 1u) - 1) |
         A8XX_MESH_SHADER_TASK_NDRANGE_0_LOCALSIZEY(MAX2(ts->variant->local_size[1], 1u) - 1) |
         A8XX_MESH_SHADER_TASK_NDRANGE_0_LOCALSIZEZ(MAX2(ts->variant->local_size[2], 1u) - 1);
      d[REG_A8XX_MESH_SHADER_TASK_CS_BASE] = (uint32_t)ts->binary_iova;
      d[REG_A8XX_MESH_SHADER_TASK_CS_BASE + 1] = (uint32_t)(ts->binary_iova >> 32);
   }
   d[REG_A8XX_MESH_SHADER_MESH_IB_BASE] = (uint32_t)mib_entry.iova;
   d[REG_A8XX_MESH_SHADER_MESH_IB_BASE + 1] = (uint32_t)(mib_entry.iova >> 32);
   d[REG_A8XX_MESH_SHADER_6] = mib_entry.size;
   d[REG_A8XX_MESH_SHADER_INDEX_MESH_STRIDE] = index_mesh_stride / 2;
   d[REG_A8XX_MESH_SHADER_VARYING_MESH_STRIDE] = vbe_mesh_stride;
   d[REG_A8XX_MESH_SHADER_PRIMITIVE_VARYING_MESH_STRIDE] = spv_mesh_stride;
   d[REG_A8XX_MESH_SHADER_MESH_VIS_MESH_STRIDE] = vis_stride;
   d[REG_A8XX_MESH_SHADER_VERTEX_OFFSET_VIEW_STRIDE] = ms->mesh.max_vertices_out;
   bool uses_idx_siv = (ms->mesh.prim_type != MESA_PRIM_POINTS);
   d[REG_A8XX_MESH_SHADER_17] =
      A8XX_MESH_SHADER_17_MESHSHADEREN |
      COND(uses_idx_siv && ms->mesh.viewport_attr >= 0, A8XX_MESH_SHADER_17_VIEW) |
      COND(uses_idx_siv && ms->mesh.layer_attr >= 0, A8XX_MESH_SHADER_17_LAYER) |
      COND(uses_idx_siv && ms->mesh.writes_shading_rate, A8XX_MESH_SHADER_17_SHADINGRATE);
   d[REG_A8XX_MESH_SHADER_MESH_NDRANGE_0] =
      A8XX_MESH_SHADER_MESH_NDRANGE_0_KERNELDIM(3) |
      A8XX_MESH_SHADER_MESH_NDRANGE_0_LOCALSIZEX(MAX2(ms->variant->local_size[0], 1u) - 1) |
      A8XX_MESH_SHADER_MESH_NDRANGE_0_LOCALSIZEY(MAX2(ms->variant->local_size[1], 1u) - 1) |
      A8XX_MESH_SHADER_MESH_NDRANGE_0_LOCALSIZEZ(MAX2(ms->variant->local_size[2], 1u) - 1);
   d[REG_A8XX_MESH_SHADER_MESH_CS_BASE] = (uint32_t)ms->binary_iova;
   d[REG_A8XX_MESH_SHADER_MESH_CS_BASE + 1] = (uint32_t)(ms->binary_iova >> 32);
   uint64_t fs_iova = fs ? fs->binary_iova : 0;
   d[REG_A8XX_MESH_SHADER_SP_PS_BASE] = (uint32_t)fs_iova;
   d[REG_A8XX_MESH_SHADER_SP_PS_BASE + 1] = (uint32_t)(fs_iova >> 32);

   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

   uint32_t stereo_cntl = 0;

   if (indirect) {
      tu_cs_emit_pkt7(cs, CP_SEND_ME_TO_AQE, 30);
      tu_cs_emit(cs, CP_SEND_ME_TO_AQE_0_OPCODE(AQE_DISPATCH_MESH_INDIRECT));
      tu_cs_emit_qw(cs, indirect_iova);
      tu_cs_emit_qw(cs, desc_mem.iova);
      tu_cs_emit(cs, stereo_cntl);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, tpc);
      tu_cs_emit(cs, mpc);
   } else {
      tu_cs_emit_pkt7(cs, CP_SEND_ME_TO_AQE, 31);
      tu_cs_emit(cs, CP_SEND_ME_TO_AQE_0_OPCODE(AQE_DISPATCH_MESH));
      tu_cs_emit(cs, groupCountX);
      tu_cs_emit(cs, groupCountY);
      tu_cs_emit(cs, groupCountZ);
      tu_cs_emit_qw(cs, desc_mem.iova);
      tu_cs_emit(cs, stereo_cntl);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, tpc);
      tu_cs_emit(cs, mpc);
   }
   tu_cs_emit_qw(cs, prim_count_iova); tu_cs_emit(cs, prim_count_sz);
   tu_cs_emit_qw(cs, index_iova);      tu_cs_emit(cs, index_sz);
   tu_cs_emit_qw(cs, vbe_iova);        tu_cs_emit(cs, vbe_sz);
   tu_cs_emit_qw(cs, spv_iova);        tu_cs_emit(cs, spv_sz);
   tu_cs_emit_qw(cs, vis_iova);        tu_cs_emit(cs, vis_sz);
   tu_cs_emit_qw(cs, payload_iova);    tu_cs_emit(cs, payload_sz);
   tu_cs_emit_qw(cs, mcnt_iova);       tu_cs_emit(cs, mcnt_sz);
   tu_cs_emit_wfi(cs);
}

static void
tu_apply_mesh_draw_states(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   /* CP_SEND_ME_TO_AQE does not flush deferred CP_SET_DRAW_STATE groups
    * like CP_DRAW_* does, so execute all active state IBs inline and clear
    * the SDS table so any later graphics draws re-emit dirty groups.
    */
   const struct tu_program_state *program = cmd->state.program;
   if (program) {
      tu_cs_emit_state_ib(cs, program->config_state);
      tu_cs_emit_state_ib(cs, program->vs_state);
      tu_cs_emit_state_ib(cs, program->hs_state);
      tu_cs_emit_state_ib(cs, program->ds_state);
      tu_cs_emit_state_ib(cs, program->gs_state);
      tu_cs_emit_state_ib(cs, program->fs_state);
      tu_cs_emit_state_ib(cs, program->vpc_state);
   }
   tu_cs_emit_state_ib(cs, cmd->state.prim_order_gmem);
   tu_cs_emit_state_ib(cs, cmd->state.desc_sets);
   tu_cs_emit_state_ib(cs, cmd->state.load_state);
   tu_cs_emit_state_ib(cs, cmd->state.shader_const);
   tu_cs_emit_state_ib(cs, cmd->state.fs_params);
   tu_cs_emit_state_ib(cs, cmd->state.lrz_and_depth_plane_state);
   tu_cs_emit_state_ib(cs, cmd->state.input_attachments_sysmem);
   for (uint32_t i = 0; i < TU_DYNAMIC_STATE_COUNT; i++) {
      if (i == TU_DYNAMIC_STATE_VERTEX_INPUT ||
          i == TU_DYNAMIC_STATE_VB_STRIDE ||
          i == TU_DYNAMIC_STATE_PATCH_CONTROL_POINTS)
         continue;
      tu_cs_emit_state_ib(cs, cmd->state.dynamic_state[i]);
   }
   tu_disable_draw_states(cmd, cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawMeshTasksEXT(VkCommandBuffer commandBuffer,
                       uint32_t groupCountX,
                       uint32_t groupCountY,
                       uint32_t groupCountZ)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0)
      return;

   tu6_draw_common<CHIP>(cmd, cs, false, 1);
   tu_apply_mesh_draw_states(cmd, cs);
   uint32_t view_mask = cmd->state.vk_mv.view_mask;
   if (!view_mask) {
      tu_emit_mesh_aqe_dispatch<CHIP>(cmd, cs, 0, 0, false, false, 0,
                                      groupCountX, groupCountY, groupCountZ);
   } else {
      u_foreach_bit(view, view_mask) {
         tu_emit_mesh_aqe_dispatch<CHIP>(cmd, cs, 0, view, true, false, 0,
                                         groupCountX, groupCountY, groupCountZ);
      }
   }
   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawMeshTasksEXT);

template <chip CHIP>
static void
tu_draw_mesh_tasks_indirect_addr(struct tu_cmd_buffer *cmd,
                                 uint64_t base_iova,
                                 uint32_t drawCount,
                                 uint32_t stride)
{
   struct tu_cs *cs = &cmd->draw_cs;

   if (drawCount == 0)
      return;

   tu6_draw_common<CHIP>(cmd, cs, false, 0);
   tu_apply_mesh_draw_states(cmd, cs);
   uint32_t view_mask = cmd->state.vk_mv.view_mask;
   if (!view_mask) {
      for (uint32_t i = 0; i < drawCount; i++) {
         tu_emit_mesh_aqe_dispatch<CHIP>(cmd, cs, i, 0, false, true,
                                         base_iova + (uint64_t)i * stride,
                                         0, 0, 0);
      }
   } else {
      u_foreach_bit(view, view_mask) {
         for (uint32_t i = 0; i < drawCount; i++) {
            tu_emit_mesh_aqe_dispatch<CHIP>(cmd, cs, i, view, true, true,
                                            base_iova + (uint64_t)i * stride,
                                            0, 0, 0);
         }
      }
   }
   trace_end_draw(&cmd->rp_trace, cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawMeshTasksIndirectEXT(VkCommandBuffer commandBuffer,
                               VkBuffer _buffer,
                               VkDeviceSize offset,
                               uint32_t drawCount,
                               uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buffer, _buffer);
   tu_draw_mesh_tasks_indirect_addr<CHIP>(cmd, vk_buffer_address(&buffer->vk, offset),
                                          drawCount, stride);
}
TU_GENX(tu_CmdDrawMeshTasksIndirectEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawMeshTasksIndirect2EXT(VkCommandBuffer commandBuffer,
                                const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_draw_mesh_tasks_indirect_addr<CHIP>(cmd, pInfo->addressRange.address,
                                          pInfo->drawCount, pInfo->addressRange.stride);
}
TU_GENX(tu_CmdDrawMeshTasksIndirect2EXT);

template <chip CHIP>
static void
tu_draw_mesh_tasks_indirect_count_addr(struct tu_cmd_buffer *cmd,
                                       uint64_t base_iova,
                                       uint64_t count_iova,
                                       uint32_t maxDrawCount,
                                       uint32_t stride)
{
   struct tu_cs *cs = &cmd->draw_cs;

   if (maxDrawCount == 0)
      return;

   struct tu_cs_memory one_mem;
   if (tu_cs_alloc(&cmd->sub_cs, 1, 1, &one_mem) != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   *reinterpret_cast<uint32_t *>(one_mem.map) = 1;

   tu6_draw_common<CHIP>(cmd, cs, false, 0);
   tu_apply_mesh_draw_states(cmd, cs);

   uint32_t view_mask = cmd->state.vk_mv.view_mask;
   if (!view_mask) {
      for (uint32_t i = 0; i < maxDrawCount; i++) {
         tu_cs_reserve(cs, 48);
         tu_cs_emit_pkt7(cs, CP_COND_EXEC, 6);
         tu_cs_emit_qw(cs, one_mem.iova);
         tu_cs_emit_qw(cs, count_iova);
         tu_cs_emit(cs, 0x80000000u + i);
         uint32_t *dwords_ptr = cs->cur;
         tu_cs_emit(cs, 0);
         uint32_t *body_start = cs->cur;
         tu_emit_mesh_aqe_dispatch<CHIP>(cmd, cs, i, 0, false, true,
                                         base_iova + (uint64_t)i * stride,
                                         0, 0, 0);
         *dwords_ptr = static_cast<uint32_t>(cs->cur - body_start);
      }
   } else {
      u_foreach_bit(view, view_mask) {
         for (uint32_t i = 0; i < maxDrawCount; i++) {
            tu_cs_reserve(cs, 48);
            tu_cs_emit_pkt7(cs, CP_COND_EXEC, 6);
            tu_cs_emit_qw(cs, one_mem.iova);
            tu_cs_emit_qw(cs, count_iova);
            tu_cs_emit(cs, 0x80000000u + i);
            uint32_t *dwords_ptr = cs->cur;
            tu_cs_emit(cs, 0);
            uint32_t *body_start = cs->cur;
            tu_emit_mesh_aqe_dispatch<CHIP>(cmd, cs, i, view, true, true,
                                            base_iova + (uint64_t)i * stride,
                                            0, 0, 0);
            *dwords_ptr = static_cast<uint32_t>(cs->cur - body_start);
         }
      }
   }
   trace_end_draw(&cmd->rp_trace, cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawMeshTasksIndirectCountEXT(VkCommandBuffer commandBuffer,
                                    VkBuffer _buffer,
                                    VkDeviceSize offset,
                                    VkBuffer _countBuffer,
                                    VkDeviceSize countBufferOffset,
                                    uint32_t maxDrawCount,
                                    uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buffer, _buffer);
   VK_FROM_HANDLE(tu_buffer, count_buf, _countBuffer);
   tu_draw_mesh_tasks_indirect_count_addr<CHIP>(
      cmd, vk_buffer_address(&buffer->vk, offset),
      vk_buffer_address(&count_buf->vk, countBufferOffset),
      maxDrawCount, stride);
}
TU_GENX(tu_CmdDrawMeshTasksIndirectCountEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawMeshTasksIndirectCount2EXT(VkCommandBuffer commandBuffer,
                                     const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_draw_mesh_tasks_indirect_count_addr<CHIP>(
      cmd, pInfo->addressRange.address,
      pInfo->countAddressRange.address,
      pInfo->maxDrawCount, pInfo->addressRange.stride);
}
TU_GENX(tu_CmdDrawMeshTasksIndirectCount2EXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDraw(VkCommandBuffer commandBuffer,
           uint32_t vertexCount,
           uint32_t instanceCount,
           uint32_t firstVertex,
           uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu6_emit_vs_params<CHIP>(cmd, NULL, 0, firstVertex, firstInstance);

   tu6_draw_common<CHIP>(cmd, cs, false, vertexCount);

   tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 3);
   tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
   tu_cs_emit(cs, instanceCount);
   tu_cs_emit(cs, vertexCount);

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDraw);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawMultiEXT(VkCommandBuffer commandBuffer,
                   uint32_t drawCount,
                   const VkMultiDrawInfoEXT *pVertexInfo,
                   uint32_t instanceCount,
                   uint32_t firstInstance,
                   uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   if (!drawCount)
      return;

   bool has_tess = cmd->state.shaders[MESA_SHADER_TESS_CTRL]->variant;

   uint32_t max_vertex_count = 0;
   if (has_tess) {
      uint32_t i = 0;
      vk_foreach_multi_draw(draw, i, pVertexInfo, drawCount, stride) {
         max_vertex_count = MAX2(max_vertex_count, draw->vertexCount);
      }
   }

   uint32_t i = 0;
   vk_foreach_multi_draw(draw, i, pVertexInfo, drawCount, stride) {
      tu6_emit_vs_params<CHIP>(cmd, NULL, i, draw->firstVertex, firstInstance);

      if (i == 0)
         tu6_draw_common<CHIP>(cmd, cs, false, max_vertex_count);

      if (cmd->state.dirty & TU_CMD_DIRTY_VS_PARAMS) {
         tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_PARAMS, cmd->state.vs_params);
         cmd->state.dirty &= ~TU_CMD_DIRTY_VS_PARAMS;
      }

      tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 3);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
      tu_cs_emit(cs, instanceCount);
      tu_cs_emit(cs, draw->vertexCount);
   }

   if (i != 0)
      trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawMultiEXT);

/* Splitting must preserve primitive assembly and shader side effects. */
template <chip CHIP>
static bool
tu_indexed_draw_can_split(struct tu_cmd_buffer *cmd,
                          uint32_t indexCount,
                          uint32_t instanceCount)
{
   if (CHIP < A8XX || !cmd->device->split_indexed_draws ||
       instanceCount != 1 || indexCount <= cmd->device->indexed_draw_chunk)
      return false;

   const struct vk_dynamic_graphics_state *ds = &cmd->vk.dynamic_graphics_state;
   if (ds->ia.primitive_topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ||
       ds->ia.primitive_restart_enable)
      return false;

   if (cmd->state.shaders[MESA_SHADER_TESS_CTRL]->variant ||
       cmd->state.shaders[MESA_SHADER_GEOMETRY]->variant)
      return false;

   const struct ir3_shader_variant *vs =
      cmd->state.shaders[MESA_SHADER_VERTEX]->variant;
   if (!vs || !vs->has_no_side_effects || vs->stream_output.num_outputs)
      return false;

   const struct ir3_shader_variant *fs =
      cmd->state.shaders[MESA_SHADER_FRAGMENT]->variant;
   return !fs || !fs->reads_primid;
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndexed(VkCommandBuffer commandBuffer,
                  uint32_t indexCount,
                  uint32_t instanceCount,
                  uint32_t firstIndex,
                  int32_t vertexOffset,
                  uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu6_emit_vs_params<CHIP>(cmd, NULL, 0, vertexOffset, firstInstance);

   tu6_draw_common<CHIP>(cmd, cs, true, indexCount);

   if (tu_indexed_draw_can_split<CHIP>(cmd, indexCount, instanceCount)) {
      const uint32_t chunk = cmd->device->indexed_draw_chunk;
      for (uint32_t offset = 0; offset < indexCount;) {
         const uint32_t count = MIN2(chunk, indexCount - offset);
         tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 7);
         tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
         tu_cs_emit(cs, 1);
         tu_cs_emit(cs, count);
         tu_cs_emit(cs, firstIndex + offset);
         tu_cs_emit_qw(cs, cmd->state.index_va);
         tu_cs_emit(cs, cmd->state.max_index_count);
         tu_cs_emit_pkt7(cs, CP_WAIT_FOR_IDLE, 0);
         offset += count;
      }
      trace_end_draw(&cmd->rp_trace, cs);
      return;
   }

   tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 7);
   tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
   tu_cs_emit(cs, instanceCount);
   tu_cs_emit(cs, indexCount);
   tu_cs_emit(cs, firstIndex);
   tu_cs_emit_qw(cs, cmd->state.index_va);
   tu_cs_emit(cs, cmd->state.max_index_count);

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawIndexed);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer,
                          uint32_t drawCount,
                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                          uint32_t instanceCount,
                          uint32_t firstInstance,
                          uint32_t stride,
                          const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   if (!drawCount)
      return;

   bool has_tess = cmd->state.shaders[MESA_SHADER_TESS_CTRL]->variant;

   uint32_t max_index_count = 0;
   if (has_tess) {
      uint32_t i = 0;
      vk_foreach_multi_draw_indexed(draw, i, pIndexInfo, drawCount, stride) {
         max_index_count = MAX2(max_index_count, draw->indexCount);
      }
   }

   uint32_t i = 0;
   vk_foreach_multi_draw_indexed(draw, i, pIndexInfo, drawCount, stride) {
      int32_t vertexOffset = pVertexOffset ? *pVertexOffset : draw->vertexOffset;
      tu6_emit_vs_params<CHIP>(cmd, NULL, i, vertexOffset, firstInstance);

      if (i == 0)
         tu6_draw_common<CHIP>(cmd, cs, true, max_index_count);

      if (cmd->state.dirty & TU_CMD_DIRTY_VS_PARAMS) {
         tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_PARAMS, cmd->state.vs_params);
         cmd->state.dirty &= ~TU_CMD_DIRTY_VS_PARAMS;
      }

      tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 7);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
      tu_cs_emit(cs, instanceCount);
      tu_cs_emit(cs, draw->indexCount);
      tu_cs_emit(cs, draw->firstIndex);
      tu_cs_emit_qw(cs, cmd->state.index_va);
      tu_cs_emit(cs, cmd->state.max_index_count);
   }

   if (i != 0)
      trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawMultiIndexedEXT);

/* Various firmware bugs/inconsistencies mean that some indirect draw opcodes
 * do not wait for WFI's to complete before executing. Add a WAIT_FOR_ME if
 * pending for these opcodes. This may result in a few extra WAIT_FOR_ME's
 * with these opcodes, but the alternative would add unnecessary WAIT_FOR_ME's
 * before draw opcodes that don't need it.
 */
static void
draw_wfm(struct tu_cmd_buffer *cmd)
{
   cmd->state.renderpass_cache.flush_bits |=
      cmd->state.renderpass_cache.pending_flush_bits & TU_CMD_FLAG_WAIT_FOR_ME;
   cmd->state.renderpass_cache.pending_flush_bits &= ~TU_CMD_FLAG_WAIT_FOR_ME;
}

template <chip CHIP>
static uint32_t
tu_indirect_draw_max_count(uint32_t stride)
{
   if (CHIP < A8XX)
      return UINT32_MAX;

   if (stride == 0)
      return UINT32_MAX;

   const uint32_t max_fetch_size = ((1 << 20) - 1) * 4;
   /* Emit at least one draw per packet, even when stride exceeds max_fetch_size. */
   return MAX2(max_fetch_size / stride, 1);
}

/* See indirect_multi_binning_quirk. Returns true if legacy packets must be used. */
template <chip CHIP>
static bool
tu6_indirect_draw_quirk(struct tu_cmd_buffer *cmd, bool can_use_legacy)
{
   if (CHIP > A6XX || !cmd->device->physical_device->info->props.indirect_multi_binning_quirk)
      return false;

   if (cmd->state.rp.disable_gmem)
      return false;

   if (can_use_legacy && cmd->device->a6xx_use_legacy_indirect_draws && !vs_params_offset(cmd))
      return true;

   cmd->state.rp.disable_gmem = true;
   cmd->state.rp.force_render_mode_reason = "Indirect draw on a630_sqe firmware (CP_DRAW_INDIRECT_MULTI hang)";
   return false;
}

template <chip CHIP>
static void
tu_draw_indirect_addr(struct tu_cmd_buffer *cmd,
                      uint64_t indirect_va,
                      uint32_t drawCount,
                      uint32_t stride)
{
   struct tu_cs *cs = &cmd->draw_cs;

   const bool legacy = tu6_indirect_draw_quirk<CHIP>(cmd, true);
   tu6_emit_empty_vs_params<CHIP>(cmd);

   if (cmd->device->physical_device->info->props.indirect_draw_wfm_quirk)
      draw_wfm(cmd);

   tu6_draw_common<CHIP>(cmd, cs, false, 0);

   if (legacy) {
      for (uint32_t i = 0; i < drawCount; i++) {
         tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT, 3);
         tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
         tu_cs_emit_qw(cs, indirect_va + (uint64_t) i * stride);
      }
      trace_end_draw(&cmd->rp_trace, cs);
      return;
   }

   const uint32_t dst_off = vs_params_offset(cmd);
   const uint32_t limit = tu_indirect_draw_max_count<CHIP>(stride);
   uint32_t remaining = drawCount;
   uint32_t draw_id_offset = 0;
   do {
      uint32_t chunk = MIN2(remaining, limit);

      if (dst_off)
         tu6_emit_vs_params<CHIP>(cmd, cs, 0, 0, 0, draw_id_offset, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, 6);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_NORMAL) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, chunk);
      tu_cs_emit_qw(cs, indirect_va);
      tu_cs_emit(cs, stride);

      remaining -= chunk;
      indirect_va += (uint64_t)chunk * stride;
      draw_id_offset += chunk;
   } while (remaining > 0);

   trace_end_draw(&cmd->rp_trace, cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndirect(VkCommandBuffer commandBuffer,
                   VkBuffer _buffer,
                   VkDeviceSize offset,
                   uint32_t drawCount,
                   uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   tu_draw_indirect_addr<CHIP>(cmd, vk_buffer_address(&buf->vk, offset),
                               drawCount, stride);
}
TU_GENX(tu_CmdDrawIndirect);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndirect2KHR(VkCommandBuffer commandBuffer,
                       const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_draw_indirect_addr<CHIP>(cmd, pInfo->addressRange.address,
                               pInfo->drawCount, pInfo->addressRange.stride);
}
TU_GENX(tu_CmdDrawIndirect2KHR);

template <chip CHIP>
static void
tu_draw_indexed_indirect_addr(struct tu_cmd_buffer *cmd,
                              uint64_t indirect_va,
                              uint32_t drawCount,
                              uint32_t stride)
{
   struct tu_cs *cs = &cmd->draw_cs;

   const bool legacy = tu6_indirect_draw_quirk<CHIP>(cmd, true);
   tu6_emit_empty_vs_params<CHIP>(cmd);

   if (cmd->device->physical_device->info->props.indirect_draw_wfm_quirk)
      draw_wfm(cmd);

   tu6_draw_common<CHIP>(cmd, cs, true, 0);

   if (legacy) {
      for (uint32_t i = 0; i < drawCount; i++) {
         tu_cs_emit_pkt7(cs, CP_DRAW_INDX_INDIRECT, 6);
         tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
         tu_cs_emit_qw(cs, cmd->state.index_va);
         tu_cs_emit(cs, cmd->state.max_index_count);
         tu_cs_emit_qw(cs, indirect_va + (uint64_t) i * stride);
      }
      trace_end_draw(&cmd->rp_trace, cs);
      return;
   }

   const uint32_t dst_off = vs_params_offset(cmd);
   const uint32_t limit = tu_indirect_draw_max_count<CHIP>(stride);
   uint32_t remaining = drawCount;
   uint32_t draw_id_offset = 0;
   do {
      uint32_t chunk = MIN2(remaining, limit);

      if (dst_off)
         tu6_emit_vs_params<CHIP>(cmd, cs, 0, 0, 0, draw_id_offset, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, 9);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_INDEXED) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, chunk);
      tu_cs_emit_qw(cs, cmd->state.index_va);
      tu_cs_emit(cs, cmd->state.max_index_count);
      tu_cs_emit_qw(cs, indirect_va);
      tu_cs_emit(cs, stride);

      remaining -= chunk;
      indirect_va += (uint64_t)chunk * stride;
      draw_id_offset += chunk;
   } while (remaining > 0);

   trace_end_draw(&cmd->rp_trace, cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer,
                          VkBuffer _buffer,
                          VkDeviceSize offset,
                          uint32_t drawCount,
                          uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   tu_draw_indexed_indirect_addr<CHIP>(cmd, vk_buffer_address(&buf->vk, offset),
                                       drawCount, stride);
}
TU_GENX(tu_CmdDrawIndexedIndirect);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndexedIndirect2KHR(VkCommandBuffer commandBuffer,
                              const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_draw_indexed_indirect_addr<CHIP>(cmd, pInfo->addressRange.address,
                                       pInfo->drawCount, pInfo->addressRange.stride);
}
TU_GENX(tu_CmdDrawIndexedIndirect2KHR);

/* Split an *IndirectCount draw into multiple CP_DRAW_INDIRECT_MULTI packets,
 * each processing at most `limit` draws.
 *
 * The hardware reads the actual draw count from a GPU-side count buffer and
 * clamps it to the application's max_draw_count. Since the final count is
 * only known at execution time, per-packet counts are computed on the GPU:
 *
 *   slot[0] = min(count_buffer_value, max_draw_count)
 *   slot[i] = max(slot[0] - i * limit, 0)
 *
 * Each packet then uses INDIRECT_OP_INDIRECT_COUNT with slot[i] as its count
 * buffer and `limit` as the packet's maxDrawCount, so the hardware executes
 * min(slot[i], limit) draws from the corresponding slice of the indirect buffer
 */
template <chip CHIP>
static void
tu6_emit_indirect_count_split(struct tu_cmd_buffer *cmd,
                              struct tu_cs *cs,
                              enum a6xx_draw_indirect_opcode opcode,
                              uint32_t draw_initiator,
                              uint64_t indirect_va,
                              uint64_t count_va,
                              uint32_t stride,
                              uint32_t max_draw_count,
                              uint32_t limit,
                              uint32_t dst_off)
{
   assert(CHIP >= A8XX);

   max_draw_count = MIN2(max_draw_count, UINT32_MAX - limit);

   const uint32_t packets = max_draw_count ? 1 + (max_draw_count - 1) / limit : 0;
   const bool indexed = opcode == INDIRECT_OP_INDIRECT_COUNT_INDEXED;

   tu_cs_set_writeable(&cmd->sub_cs, true);
   struct tu_cs_memory counts;
   VkResult result = tu_cs_alloc(&cmd->sub_cs, packets, 1, &counts);
   tu_cs_set_writeable(&cmd->sub_cs, false);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const struct tu_reg_value pipe_scratch = CP_SCRATCH_PIPE_REG(CHIP, 0, 0);

   /* Slot 0 = min(count, max_draw_count). */
   cs->mem_to_reg(pipe_scratch, count_va);
   cs->cond_write(pipe_scratch, pipe_scratch, {
                     .function = WRITE_GT,
                     .ref = max_draw_count,
                     .write_data = max_draw_count,
                  });
   cs->reg_to_mem(counts.iova, pipe_scratch);

   /* Slots 1.. hold max(clamped_count - i*limit, 0). */
   for (uint32_t i = 1; i < packets; i++) {
      const uint64_t slot_va = counts.iova + (uint64_t)i * sizeof(uint32_t);

      cs->rmw(pipe_scratch, {
                 .src1_add = true,
                 .src0 = 0xffffffff,
                 .src1 = -limit,
              });

      /* Underflow wraps above max_draw_count, so reset it to 0. */
      cs->cond_write(pipe_scratch, pipe_scratch, {
                        .function = WRITE_GT,
                        .ref = max_draw_count,
                        .write_data = 0,
                     });

      cs->reg_to_mem(slot_va, pipe_scratch);
   }

   /* Ensure count writes are visible before indirect draws read them. */
   tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

   for (uint32_t i = 0; i < packets; i++) {
      const uint64_t slot_va = counts.iova + (uint64_t)i * sizeof(uint32_t);
      const uint64_t indirect_slice_va = indirect_va + (uint64_t)i * limit * stride;

      if (dst_off)
         tu6_emit_vs_params<CHIP>(cmd, cs, 0, 0, 0, i * limit, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, indexed ? 11 : 8);
      tu_cs_emit(cs, draw_initiator);
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(opcode) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, limit);
      if (indexed) {
         tu_cs_emit_qw(cs, cmd->state.index_va);
         tu_cs_emit(cs, cmd->state.max_index_count);
      }
      tu_cs_emit_qw(cs, indirect_slice_va);
      tu_cs_emit_qw(cs, slot_va);
      tu_cs_emit(cs, stride);
   }
}

template <chip CHIP>
static void
tu_draw_indirect_count_addr(struct tu_cmd_buffer *cmd,
                            uint64_t indirect_va,
                            uint64_t count_va,
                            uint32_t drawCount,
                            uint32_t stride)
{
   struct tu_cs *cs = &cmd->draw_cs;

   tu6_indirect_draw_quirk<CHIP>(cmd, false);
   tu6_emit_empty_vs_params<CHIP>(cmd);

   /* It turns out that the firmware we have for a650 only partially fixed the
    * problem with CP_DRAW_INDIRECT_MULTI not waiting for WFI's to complete
    * before reading indirect parameters. It waits for WFI's before reading
    * the draw parameters, but after reading the indirect count :(.
    */
   draw_wfm(cmd);

   tu6_draw_common<CHIP>(cmd, cs, false, 0);

   const uint32_t dst_off = vs_params_offset(cmd);
   const uint32_t limit = tu_indirect_draw_max_count<CHIP>(stride);

   if (limit < drawCount) {
      tu6_emit_indirect_count_split<CHIP>(cmd, cs,
                                    INDIRECT_OP_INDIRECT_COUNT,
                                    tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX),
                                    indirect_va, count_va, stride, drawCount,
                                    limit, dst_off);
   } else {
      if (dst_off)
         tu6_emit_vs_params<CHIP>(cmd, cs, 0, 0, 0, 0, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, 8);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_INDIRECT_COUNT) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, drawCount);
      tu_cs_emit_qw(cs, indirect_va);
      tu_cs_emit_qw(cs, count_va);
      tu_cs_emit(cs, stride);
   }

   trace_end_draw(&cmd->rp_trace, cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndirectCount(VkCommandBuffer commandBuffer,
                        VkBuffer _buffer,
                        VkDeviceSize offset,
                        VkBuffer countBuffer,
                        VkDeviceSize countBufferOffset,
                        uint32_t drawCount,
                        uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   VK_FROM_HANDLE(tu_buffer, count_buf, countBuffer);
   tu_draw_indirect_count_addr<CHIP>(cmd, vk_buffer_address(&buf->vk, offset),
                                     vk_buffer_address(&count_buf->vk, countBufferOffset),
                                     drawCount, stride);
}
TU_GENX(tu_CmdDrawIndirectCount);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndirectCount2KHR(VkCommandBuffer commandBuffer,
                            const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_draw_indirect_count_addr<CHIP>(cmd, pInfo->addressRange.address,
                                     pInfo->countAddressRange.address,
                                     pInfo->maxDrawCount,
                                     pInfo->addressRange.stride);
}
TU_GENX(tu_CmdDrawIndirectCount2KHR);

template <chip CHIP>
static void
tu_draw_indexed_indirect_count_addr(struct tu_cmd_buffer *cmd,
                                    uint64_t indirect_va,
                                    uint64_t count_va,
                                    uint32_t drawCount,
                                    uint32_t stride)
{
   struct tu_cs *cs = &cmd->draw_cs;

   tu6_indirect_draw_quirk<CHIP>(cmd, false);
   tu6_emit_empty_vs_params<CHIP>(cmd);

   draw_wfm(cmd);

   tu6_draw_common<CHIP>(cmd, cs, true, 0);

   const uint32_t dst_off = vs_params_offset(cmd);
   const uint32_t limit = tu_indirect_draw_max_count<CHIP>(stride);

   if (limit < drawCount) {
      tu6_emit_indirect_count_split<CHIP>(cmd, cs,
                                    INDIRECT_OP_INDIRECT_COUNT_INDEXED,
                                    tu_draw_initiator(cmd, DI_SRC_SEL_DMA),
                                    indirect_va, count_va, stride, drawCount,
                                    limit, dst_off);
   } else {
      if (dst_off)
         tu6_emit_vs_params<CHIP>(cmd, cs, 0, 0, 0, 0, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, 11);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_INDIRECT_COUNT_INDEXED) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, drawCount);
      tu_cs_emit_qw(cs, cmd->state.index_va);
      tu_cs_emit(cs, cmd->state.max_index_count);
      tu_cs_emit_qw(cs, indirect_va);
      tu_cs_emit_qw(cs, count_va);
      tu_cs_emit(cs, stride);
   }

   trace_end_draw(&cmd->rp_trace, cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndexedIndirectCount(VkCommandBuffer commandBuffer,
                               VkBuffer _buffer,
                               VkDeviceSize offset,
                               VkBuffer countBuffer,
                               VkDeviceSize countBufferOffset,
                               uint32_t drawCount,
                               uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   VK_FROM_HANDLE(tu_buffer, count_buf, countBuffer);
   tu_draw_indexed_indirect_count_addr<CHIP>(cmd, vk_buffer_address(&buf->vk, offset),
                                             vk_buffer_address(&count_buf->vk, countBufferOffset),
                                             drawCount, stride);
}
TU_GENX(tu_CmdDrawIndexedIndirectCount);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndexedIndirectCount2KHR(VkCommandBuffer commandBuffer,
                                   const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_draw_indexed_indirect_count_addr<CHIP>(cmd, pInfo->addressRange.address,
                                             pInfo->countAddressRange.address,
                                             pInfo->maxDrawCount,
                                             pInfo->addressRange.stride);
}
TU_GENX(tu_CmdDrawIndexedIndirectCount2KHR);

template <chip CHIP>
static void
tu_draw_indirect_byte_count_addr(struct tu_cmd_buffer *cmd,
                                 uint32_t instanceCount,
                                 uint32_t firstInstance,
                                 uint64_t counter_va,
                                 uint32_t counterOffset,
                                 uint32_t vertexStride)
{
   struct tu_cs *cs = &cmd->draw_cs;

   /* All known firmware versions do not wait for WFI's with CP_DRAW_AUTO.
    * Plus, for the common case where the counter buffer is written by
    * vkCmdEndTransformFeedback, we need to wait for the CP_WAIT_MEM_WRITES to
    * complete which means we need a WAIT_FOR_ME anyway.
    */
   draw_wfm(cmd);

   tu6_emit_vs_params<CHIP>(cmd, NULL, 0, 0, firstInstance);

   tu6_draw_common<CHIP>(cmd, cs, false, 0);

   if (cmd->device->physical_device->info->props.draw_auto_stale_stride_quirk)
      tu_cs_emit_regs(cs, A6XX_PC_AUTO_VERTEX_STRIDE(vertexStride));

   tu_cs_emit_pkt7(cs, CP_DRAW_AUTO, 6);
   tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_XFB));
   if (CHIP >= A7XX) {
      /* On a7xx the counter value and offset are shifted right by 2, so
       * the vertexStride should also be in units of dwords.
       */
      vertexStride = vertexStride >> 2;
   } else {
      /* On a6xx only the offset is shifted right by 2, so scale it up to
       * match the byte counter and stride.
       */
      counterOffset = counterOffset << 2;
   }
   tu_cs_emit(cs, instanceCount);
   tu_cs_emit_qw(cs, counter_va);
   tu_cs_emit(cs, counterOffset);
   tu_cs_emit(cs, vertexStride);

   trace_end_draw(&cmd->rp_trace, cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndirectByteCountEXT(VkCommandBuffer commandBuffer,
                               uint32_t instanceCount,
                               uint32_t firstInstance,
                               VkBuffer _counterBuffer,
                               VkDeviceSize counterBufferOffset,
                               uint32_t counterOffset,
                               uint32_t vertexStride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _counterBuffer);
   tu_draw_indirect_byte_count_addr<CHIP>(cmd, instanceCount, firstInstance,
                                          vk_buffer_address(&buf->vk, counterBufferOffset),
                                          counterOffset, vertexStride);
}
TU_GENX(tu_CmdDrawIndirectByteCountEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndirectByteCount2EXT(VkCommandBuffer commandBuffer,
                                uint32_t instanceCount,
                                uint32_t firstInstance,
                                const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfo,
                                uint32_t counterOffset,
                                uint32_t vertexStride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_draw_indirect_byte_count_addr<CHIP>(cmd, instanceCount, firstInstance,
                                          pCounterInfo->addressRange.address,
                                          counterOffset, vertexStride);
}
TU_GENX(tu_CmdDrawIndirectByteCount2EXT);

/* Devices without HW multiview emulate it by replaying every draw once per
 * view, with the view index handed to the VS through a driver param which the
 * shader forwards to gl_Layer (see tu_nir_lower_multiview()).
 *
 * Instead of open-coding that loop in every draw entrypoint, the normal
 * entrypoints are wrapped in the dispatch table, so that rendering outside of
 * a multiview render pass - which is the vast majority of it - keeps taking
 * the exact same path as on devices with HW multiview.
 */
template <auto DRAW, typename... Args>
static VKAPI_ATTR void VKAPI_CALL
tu_sw_multiview_draw(VkCommandBuffer commandBuffer, Args... args)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   uint32_t view_mask = cmd->state.vk_mv.view_mask;
   if (!view_mask) {
      DRAW(commandBuffer, args...);
      return;
   }

   assert(!cmd->state.sw_multiview);
   cmd->state.sw_multiview = true;
   u_foreach_bit(view, view_mask) {
      cmd->state.sw_view_index = view;
      DRAW(commandBuffer, args...);
   }
   cmd->state.sw_multiview = false;
}

template <chip CHIP>
static void
tu_install_sw_multiview_draws(struct vk_device_dispatch_table *dispatch_table)
{
   dispatch_table->CmdDraw =
      tu_sw_multiview_draw<tu_CmdDraw<CHIP>>;
   dispatch_table->CmdDrawMultiEXT =
      tu_sw_multiview_draw<tu_CmdDrawMultiEXT<CHIP>>;
   dispatch_table->CmdDrawIndexed =
      tu_sw_multiview_draw<tu_CmdDrawIndexed<CHIP>>;
   dispatch_table->CmdDrawMultiIndexedEXT =
      tu_sw_multiview_draw<tu_CmdDrawMultiIndexedEXT<CHIP>>;
   dispatch_table->CmdDrawIndirect =
      tu_sw_multiview_draw<tu_CmdDrawIndirect<CHIP>>;
   dispatch_table->CmdDrawIndexedIndirect =
      tu_sw_multiview_draw<tu_CmdDrawIndexedIndirect<CHIP>>;
   dispatch_table->CmdDrawIndirectCount =
      tu_sw_multiview_draw<tu_CmdDrawIndirectCount<CHIP>>;
   dispatch_table->CmdDrawIndexedIndirectCount =
      tu_sw_multiview_draw<tu_CmdDrawIndexedIndirectCount<CHIP>>;
   dispatch_table->CmdDrawIndirectByteCountEXT =
      tu_sw_multiview_draw<tu_CmdDrawIndirectByteCountEXT<CHIP>>;
   dispatch_table->CmdDrawIndirect2KHR =
      tu_sw_multiview_draw<tu_CmdDrawIndirect2KHR<CHIP>>;
   dispatch_table->CmdDrawIndexedIndirect2KHR =
      tu_sw_multiview_draw<tu_CmdDrawIndexedIndirect2KHR<CHIP>>;
   dispatch_table->CmdDrawIndirectCount2KHR =
      tu_sw_multiview_draw<tu_CmdDrawIndirectCount2KHR<CHIP>>;
   dispatch_table->CmdDrawIndexedIndirectCount2KHR =
      tu_sw_multiview_draw<tu_CmdDrawIndexedIndirectCount2KHR<CHIP>>;
   dispatch_table->CmdDrawIndirectByteCount2EXT =
      tu_sw_multiview_draw<tu_CmdDrawIndirectByteCount2EXT<CHIP>>;
}

void
tu_install_sw_multiview_draw_entrypoints(
   struct vk_device_dispatch_table *dispatch_table,
   const struct fd_dev_info *info)
{
   assert(!info->props.has_hw_multiview);
   FD_CALLX(info, tu_install_sw_multiview_draws)(dispatch_table);
}



static inline struct ir3_driver_params_cs
build_driver_params_cs(const struct ir3_shader_variant *variant,
                       const struct tu_dispatch_info *info)
{
   unsigned subgroup_size = variant->info.subgroup_size;
   unsigned subgroup_shift = util_logbase2(subgroup_size);

   return (struct ir3_driver_params_cs) {
      .num_work_groups_x = info->blocks[0],
      .num_work_groups_y = info->blocks[1],
      .num_work_groups_z = info->blocks[2],
      .work_dim = 0,
      .base_group_x = info->offsets[0],
      .base_group_y = info->offsets[1],
      .base_group_z = info->offsets[2],
      .subgroup_size = subgroup_size,
      .local_group_size_x = 0,
      .local_group_size_y = 0,
      .local_group_size_z = 0,
      .subgroup_id_shift = subgroup_shift,
   };
}

template <chip CHIP>
static void
tu_emit_compute_driver_params(struct tu_cmd_buffer *cmd,
                              struct tu_cs *cs,
                              const struct tu_dispatch_info *info)
{
   mesa_shader_stage type = MESA_SHADER_COMPUTE;
   const struct tu_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   const struct ir3_shader_variant *variant = shader->variant;
   const struct ir3_const_state *const_state = variant->const_state;
   unsigned subgroup_size = variant->info.subgroup_size;
   unsigned subgroup_shift = util_logbase2(subgroup_size);

   if (cmd->device->physical_device->info->props.load_shader_consts_via_preamble) {
      uint32_t num_consts = const_state->driver_params_ubo.size;
      if (num_consts == 0)
         return;

      bool direct_indirect_load =
         !(info->indirect & 0xf) &&
         !(info->indirect && num_consts > IR3_DP_CS(base_group_x));

      uint64_t iova = 0;

      if (!info->indirect) {
         struct ir3_driver_params_cs driver_params =
            build_driver_params_cs(variant, info);

         assert(num_consts <= dword_sizeof(driver_params));

         struct tu_cs_memory consts;
         uint32_t consts_vec4 = DIV_ROUND_UP(num_consts, 4);
         VkResult result = tu_cs_alloc(&cmd->sub_cs, consts_vec4, 4, &consts);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         memcpy(consts.map, &driver_params, num_consts * sizeof(uint32_t));
         iova = consts.iova;
      } else if (direct_indirect_load) {
         iova = info->indirect;
      } else {
         /* Vulkan guarantees only 4 byte alignment for indirect_offset.
          * However, CP_LOAD_STATE.EXT_SRC_ADDR needs 16 byte alignment.
          */

         uint64_t indirect_iova = info->indirect;

         /* Wait for any previous uses to finish. */
         tu_cs_emit_wfi(cs);

         for (uint32_t i = 0; i < 3; i++) {
            tu_cs_emit_pkt7(cs, CP_MEM_TO_MEM, 5);
            tu_cs_emit(cs, 0);
            tu_cs_emit_qw(cs, global_iova_arr(cmd, cs_indirect_xyz, i));
            tu_cs_emit_qw(cs, indirect_iova + i * sizeof(uint32_t));
         }

         /* Fill out IR3_DP_CS_SUBGROUP_SIZE and IR3_DP_SUBGROUP_ID_SHIFT for
          * indirect dispatch.
          */
         if (info->indirect && num_consts > IR3_DP_CS(base_group_x)) {
            uint32_t indirect_driver_params[8] = {
               0, 0, 0, subgroup_size,
               0, 0, 0, subgroup_shift,
            };
            bool emit_local = num_consts > IR3_DP_CS(local_group_size_x);
            uint32_t emit_size = emit_local ? 8 : 4;

            tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + emit_size);
            tu_cs_emit_qw(cs, global_iova_arr(cmd, cs_indirect_xyz, 0) + 4 * sizeof(uint32_t));
            for (uint32_t i = 0; i < emit_size; i++) {
               tu_cs_emit(cs, indirect_driver_params[i]);
            }
         }

         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
         tu_cs_emit_wfi(cs);

         iova = global_iova(cmd, cs_indirect_xyz[0]);
      }

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 5);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(const_state->driver_params_ubo.idx) |
               CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
               CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
               CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
               CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      int size_vec4s = DIV_ROUND_UP(num_consts, 4);
      tu_cs_emit_qw(cs, iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32));

   } else {
      uint32_t offset =
         const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
      if (!ir3_const_can_upload(&const_state->allocs,
                                IR3_CONST_ALLOC_DRIVER_PARAMS,
                                variant->constlen))
         return;

      uint32_t num_consts = MIN2(const_state->num_driver_params,
                                 (variant->constlen - offset) * 4);

      if (!info->indirect) {
         struct ir3_driver_params_cs driver_params =
            build_driver_params_cs(variant, info);

         assert(num_consts <= dword_sizeof(driver_params));

         /* push constants */
         tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3 + num_consts);
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
                  CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                  CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                  CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
                  CP_LOAD_STATE6_0_NUM_UNIT(num_consts / 4));
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit_array(cs, reinterpret_cast<uint32_t *>(&driver_params), num_consts);
      } else if (!(info->indirect & 0xf)) {
         tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3);
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
                     CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                     CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                     CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
                     CP_LOAD_STATE6_0_NUM_UNIT(1));
         tu_cs_emit_qw(cs, info->indirect);
      } else {
         /* Vulkan guarantees only 4 byte alignment for indirect_offset.
          * However, CP_LOAD_STATE.EXT_SRC_ADDR needs 16 byte alignment.
          */

         /* Wait for any previous uses to finish. */
         tu_cs_emit_wfi(cs);

         for (uint32_t i = 0; i < 3; i++) {
            tu_cs_emit_pkt7(cs, CP_MEM_TO_MEM, 5);
            tu_cs_emit(cs, 0);
            tu_cs_emit_qw(cs, global_iova_arr(cmd, cs_indirect_xyz, i));
            tu_cs_emit_qw(cs, info->indirect + i * 4);
         }

         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
         tu_cs_emit_wfi(cs);

         tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3);
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
                     CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                     CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                     CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
                     CP_LOAD_STATE6_0_NUM_UNIT(1));
         tu_cs_emit_qw(cs, global_iova(cmd, cs_indirect_xyz[0]));
      }

      /* Fill out IR3_DP_CS_SUBGROUP_SIZE and IR3_DP_SUBGROUP_ID_SHIFT for
       * indirect dispatch.
       */
      if (info->indirect && num_consts > IR3_DP_CS(base_group_x)) {
         bool emit_local = num_consts > IR3_DP_CS(local_group_size_x);
         tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 7 + (emit_local ? 4 : 0));
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset + (IR3_DP_CS(base_group_x) / 4)) |
                  CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                  CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                  CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
                  CP_LOAD_STATE6_0_NUM_UNIT((num_consts - IR3_DP_CS(base_group_x)) / 4));
         tu_cs_emit_qw(cs, 0);
         tu_cs_emit(cs, 0); /* BASE_GROUP_X */
         tu_cs_emit(cs, 0); /* BASE_GROUP_Y */
         tu_cs_emit(cs, 0); /* BASE_GROUP_Z */
         tu_cs_emit(cs, subgroup_size);
         if (emit_local) {
            assert(num_consts == align(IR3_DP_CS(subgroup_id_shift), 4));
            tu_cs_emit(cs, 0); /* LOCAL_GROUP_SIZE_X */
            tu_cs_emit(cs, 0); /* LOCAL_GROUP_SIZE_Y */
            tu_cs_emit(cs, 0); /* LOCAL_GROUP_SIZE_Z */
            tu_cs_emit(cs, subgroup_shift);
         }
      }
   }
}

/* num_groups is NULL when it is not known. */
template <chip CHIP>
static struct tu_reg_value
tu_cs_wge_cntl(const struct tu_device *dev, const struct ir3_shader_variant *v, const uint32_t *num_groups)
{
   enum a6xx_threadsize thrsz = v->info.double_threadsize ? THREAD128 : THREAD64;
   enum a6xx_threadsize thrsz_cs = dev->physical_device->info->props.supports_double_threadsize ? thrsz : THREAD128;
   bool z_column_order = ir3_cs_z_column_order(v, v->local_size, num_groups);
   unsigned tile_height = ir3_cs_wg_tile_height(v->local_size[1], z_column_order);
   return SP_CS_WGE_CNTL(CHIP, .linearlocalidregid = regid(63, 0), .threadsize = thrsz_cs,
                         .workgrouprastorderzfirsten = z_column_order, .wgtilewidth = 4, .wgtileheight = tile_height);
}

template <chip CHIP>
static void
tu_dispatch(struct tu_cmd_buffer *cmd,
            const struct tu_dispatch_info *info)
{
   if (!info->indirect &&
       (info->blocks[0] == 0 || info->blocks[1] == 0 || info->blocks[2] == 0))
      return;

   struct tu_cs *cs = &cmd->cs;
   struct tu_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];

   bool emit_instrlen_workaround =
      shader->variant->instrlen >
      cmd->device->physical_device->info->props.instr_cache_size;

   /* We don't use draw states for dispatches, so the bound pipeline
    * could be overwritten by reg stomping in a renderpass or blit.
    */
   if (cmd->device->dbg_renderpass_stomp_cs) {
      tu_cs_emit_state_ib(&cmd->cs, shader->state);
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   }

   /* There appears to be a HW bug where in some rare circumstances it appears
    * to accidentally use the FS instrlen instead of the CS instrlen, which
    * affects all known gens. Based on various experiments it appears that the
    * issue is that when prefetching a branch destination and there is a cache
    * miss, when fetching from memory the HW bounds-checks the fetch against
    * SP_CS_INSTR_SIZE, except when one of the two register contexts is active
    * it accidentally fetches SP_PS_INSTR_SIZE from the other (inactive)
    * context. To workaround it we set the FS instrlen here and do a dummy
    * event to roll the context (because it fetches SP_PS_INSTR_SIZE from the
    * "wrong" context). Because the bug seems to involve cache misses, we
    * don't emit this if the entire CS program fits in cache, which will
    * hopefully be the majority of cases.
    *
    * See https://gitlab.freedesktop.org/mesa/mesa/-/issues/5892
    */
   if (emit_instrlen_workaround) {
      tu_cs_emit_regs(cs, A6XX_SP_PS_INSTR_SIZE(shader->variant->instrlen));
      tu_emit_event_write<CHIP>(cmd, cs, FD_LABEL);
   }

   cmd->device->autotune->emit_reset_rp_hash_draw_state(cmd, cs);

   /* TODO: We could probably flush less if we add a compute_flush_bits
    * bitfield.
    */
   tu_emit_cache_flush<CHIP>(cmd);

   /* note: no reason to have this in a separate IB */
   tu_cs_emit_state_ib(cs, tu_emit_consts<CHIP>(cmd, true));

   tu_emit_compute_driver_params<CHIP>(cmd, cs, info);

   if (cmd->state.dispatching_rt && shader->const_state.rt_params_ubo.idx >= 0) {
      unsigned rt_units = DIV_ROUND_UP(shader->const_state.rt_params_ubo.size, 4);
      struct tu_cs_memory rt_mem;
      if (tu_cs_alloc(&cmd->sub_cs, MAX2(rt_units, 1u), 4, &rt_mem) == VK_SUCCESS) {
         uint32_t *rmap = static_cast<uint32_t *>(rt_mem.map);
         rmap[0] = cmd->state.rt_params_iova;
         rmap[1] = cmd->state.rt_params_iova >> 32;
         rmap[2] = cmd->state.rt_scratch_iova;
         rmap[3] = cmd->state.rt_scratch_iova >> 32;
         if (rt_units > 1) {
            rmap[4] = cmd->state.rt_dispatch_stack_stride;
            rmap[5] = 0;
            rmap[6] = 0;
            rmap[7] = 0;
         }
         tu_cs_emit_pkt7(cs, CP_LOAD_STATE6_FRAG, 5);
         tu_cs_emit(cs,
                    CP_LOAD_STATE6_0_DST_OFF(shader->const_state.rt_params_ubo.idx) |
                    CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                    CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                    CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER) |
                    CP_LOAD_STATE6_0_NUM_UNIT(1));
         tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
         tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
         tu_cs_emit_qw(cs,
                       rt_mem.iova |
                       (static_cast<uint64_t>(A6XX_UBO_1_SIZE(rt_units)) << 32));
      }
   }

   if (cmd->state.dispatching_rt) {
      if (cmd->state.dirty & TU_CMD_DIRTY_RT_DESC_SETS) {
         tu6_emit_descriptor_sets<CHIP>(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
         tu_cs_emit_state_ib(cs, cmd->state.compute_load_state);
      }
      cmd->state.dirty &= ~TU_CMD_DIRTY_RT_DESC_SETS;
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   } else {
      if (cmd->state.dirty & TU_CMD_DIRTY_COMPUTE_DESC_SETS) {
         tu6_emit_descriptor_sets<CHIP>(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
         tu_cs_emit_state_ib(cs, cmd->state.compute_load_state);
      }
      cmd->state.dirty &= ~TU_CMD_DIRTY_COMPUTE_DESC_SETS;
      cmd->state.dirty |= TU_CMD_DIRTY_RT_DESC_SETS;
   }

   tu_set_render_mode<CHIP>(cs, {RM6_COMPUTE});

   const uint16_t *local_size = shader->variant->local_size;
   const uint32_t *num_groups = info->blocks;

   if (CHIP >= A7XX) {
      bool num_groups_known = !info->indirect && !info->unaligned;
      tu_cs_emit_regs(cs, tu_cs_wge_cntl<CHIP>(cmd->device, shader->variant, num_groups_known ? num_groups : NULL));
   }

   if (info->unaligned) {
      assert(CHIP >= A7XX);

      if (info->indirect) {
         /* This path is tailored for BVH building and currently only supports
          * 1-dimensional dispatches with a power-of-two local size. We use
          * CP_RUN_OPENCL instead of CP_EXEC_CS in order to dynamically set
          * SP_CS_KERNEL_GROUP_X, which is usually set implicitly by the
          * packet, to the number of workgroups. The registers for Y and Z
          * dimensions should be unused because we set the kernel dimension to
          * 1.
          */
         assert(local_size[1] == 1 && local_size[2] == 1);
         assert(util_is_power_of_two_nonzero(local_size[0]));

         tu_cs_emit_regs(cs,
                         SP_CS_NDRANGE_0(CHIP, .kerneldim = 1,
                                                 .localsizex = local_size[0] - 1));

         tu_cs_emit_regs(cs, SP_CS_NDRANGE_2(CHIP, .globaloff_x = 0));

         /* This does:
          * - waits for pending cache flushes to finish
          * - CP_WAIT_FOR_ME
          *
          * In a sequence of indirect dispatches this shouldn't wait for the
          * previous dispatches to finish.
          */
         cs->mem_to_reg(SP_CS_NDRANGE_1(CHIP), info->indirect);

         cs->scratch_write(tu_scratch(tu_dispatch.scratch0), ~0);

         /* CP_REG_RMW and CP_REG_TO_SCRATCH implicitly do a CP_WAIT_FOR_ME
          * and on A750 CP_WAIT_FOR_IDLE (which is a full pipeline stall) that
          * we don't want, so manually wait for the CP_MEM_TO_REG write to land
          * and then skip waiting below with SKIP_WAIT_FOR_ME.
          *
          * On A8XX, the RMWs may still read a stale SP_CS_NDRANGE_1 without a WFI.
          */
         if (CHIP >= A8XX)
            tu_cs_emit_wfi(cs);
         tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

         /* scratch0 = ((scratch0 & CS_NDRANGE_1) + -1
          *          = ((~0 & CS_NDRANGE_1) + -1
          *          =  CS_NDRANGE_1 - 1
          */
         cs->rmw(tu_scratch(tu_dispatch.scratch0), {
            .skip_wfm = true,
            .src1_add = true,
            .src0 = SP_CS_NDRANGE_1(CHIP),
            .src1 = -1,
         });

         /* scratch0 = ((scratch0 & (local_size - 1)) rot 2
          *          = ((scratch0 & (local_size - 1)) << 2
          */
         cs->rmw(tu_scratch(tu_dispatch.scratch0), {
            .skip_wfm = true,
            .rotate = A7XX_SP_CS_NDRANGE_7_LOCALSIZEX__SHIFT,
            .src0 = local_size[0] - 1,
            .src1 = 0,
         });

         /* write scratch0 to SP_CS_NDRANGE_7 */
         cs->scratch_to_reg(SP_CS_NDRANGE_7(CHIP), tu_scratch(tu_dispatch.scratch0), 1);

         cs->scratch_write(tu_scratch(tu_dispatch.scratch0), ~0);


         /* scratch0 = (scratch0 & CS_NDRANGE_1) + local_size - 1
          *          = (~0u & CS_NDRANGE_1) + local_size - 1
          *          = CS_NDRANGE_1 + local_size - 1
          */
         cs->rmw(tu_scratch(tu_dispatch.scratch0), {
            .skip_wfm = true,
            .src1_add = true,
            .src0 = SP_CS_NDRANGE_1(CHIP),
            .src1 = local_size[0] - 1,
         });

         unsigned local_size_log2 = util_logbase2(local_size[0]);

         /* scratch0 = (scratch0 & (~(local_size - 1)) rot (32 - log2(local_size))
          *          = scratch0 >> log2(local_size)
          *          = scratch0 / local_size
          *          = (CS_NDRANGE_1 + local_size - 1) / local_size
          */
         cs->rmw(tu_scratch(tu_dispatch.scratch0), {
            .skip_wfm = true,
            .rotate = (32 - local_size_log2) & 0x1f,
            .src0 = ~(local_size[0] - 1),
            .src1 = 0,
         });

         /* write scratch0 to SP_CS_KERNEL_GROUP_X */
         cs->scratch_to_reg(SP_CS_KERNEL_GROUP_X(CHIP), tu_scratch(tu_dispatch.scratch0), 1);
      } else {
         tu_cs_emit_regs(cs,
                         SP_CS_NDRANGE_0(CHIP, .kerneldim = 3,
                                                 .localsizex = local_size[0] - 1,
                                                 .localsizey = local_size[1] - 1,
                                                 .localsizez = local_size[2] - 1),
                         SP_CS_NDRANGE_1(CHIP, .globalsize_x = num_groups[0]),
                         SP_CS_NDRANGE_2(CHIP, .globaloff_x = 0),
                         SP_CS_NDRANGE_3(CHIP, .globalsize_y = num_groups[1]),
                         SP_CS_NDRANGE_4(CHIP, .globaloff_y = 0),
                         SP_CS_NDRANGE_5(CHIP, .globalsize_z = num_groups[2]),
                         SP_CS_NDRANGE_6(CHIP, .globaloff_z = 0));
         uint32_t last_local_size[3];
         for (unsigned i = 0; i < 3; i++)
            last_local_size[i] = ((num_groups[i] - 1) % local_size[i]) + 1;
         tu_cs_emit_regs(cs,
                         SP_CS_NDRANGE_7(CHIP, .localsizex = last_local_size[0] - 1,
                                                      .localsizey = last_local_size[1] - 1,
                                                      .localsizez = last_local_size[2] - 1));
      }
   } else {
      tu_cs_emit_regs(cs,
                      SP_CS_NDRANGE_0(CHIP, .kerneldim = 3,
                                              .localsizex = local_size[0] - 1,
                                              .localsizey = local_size[1] - 1,
                                              .localsizez = local_size[2] - 1),
                      SP_CS_NDRANGE_1(CHIP, .globalsize_x = local_size[0] * num_groups[0]),
                      SP_CS_NDRANGE_2(CHIP, .globaloff_x = 0),
                      SP_CS_NDRANGE_3(CHIP, .globalsize_y = local_size[1] * num_groups[1]),
                      SP_CS_NDRANGE_4(CHIP, .globaloff_y = 0),
                      SP_CS_NDRANGE_5(CHIP, .globalsize_z = local_size[2] * num_groups[2]),
                      SP_CS_NDRANGE_6(CHIP, .globaloff_z = 0));
      if (CHIP >= A7XX) {
         tu_cs_emit_regs(cs,
                         SP_CS_NDRANGE_7(CHIP, .localsizex = local_size[0] - 1,
                                                      .localsizey = local_size[1] - 1,
                                                      .localsizez = local_size[2] - 1));
      }
   }

   if (FD_QUIRK(cmd->device->physical_device->info, QCTDD10497382_rt_workaround) &&
       shader->variant->info.uses_ray_intersection) {
      tu_set_render_mode<CHIP>(cs, { .shader_uses_rt = true });
   }

   if (info->indirect) {
      trace_start_compute_indirect(&cmd->trace, cs, cmd, info->unaligned,
                                   const_cast<char *>(shader->variant->blake3_str));

      if (info->unaligned) {
         tu_cs_emit_pkt7(cs, CP_RUN_OPENCL, 1);
         tu_cs_emit(cs, 0x00000000);
      } else {
         tu_cs_emit_pkt7(cs, CP_EXEC_CS_INDIRECT, 4);
         tu_cs_emit(cs, 0x00000000);
         tu_cs_emit_qw(cs, info->indirect);
         tu_cs_emit(cs,
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEX(local_size[0] - 1) |
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEY(local_size[1] - 1) |
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEZ(local_size[2] - 1));

      }

      trace_end_compute_indirect(&cmd->trace, cs,
                                 (struct u_trace_address) {
                                    .bo = NULL,
                                    .offset = info->indirect,
                                 });
   } else {
      trace_start_compute(&cmd->trace, cs, cmd, info->indirect != 0,
                          info->unaligned, local_size[0], local_size[1],
                          local_size[2], info->blocks[0], info->blocks[1],
                          info->blocks[2], const_cast<char *>(shader->variant->blake3_str));

      if (info->unaligned) {
         tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
         tu_cs_emit(cs, 0x00000000);
         tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(DIV_ROUND_UP(info->blocks[0],
                                                            local_size[0])));
         tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(DIV_ROUND_UP(info->blocks[1],
                                                            local_size[1])));
         tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(DIV_ROUND_UP(info->blocks[2],
                                                            local_size[2])));
      } else {
         tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
         tu_cs_emit(cs, 0x00000000);
         tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(info->blocks[0]));
         tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(info->blocks[1]));
         tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(info->blocks[2]));
      }

      trace_end_compute(&cmd->trace, cs);
   }

   /* For the workaround above, because it's using the "wrong" context for
    * SP_PS_INSTR_SIZE we should emit another dummy event write to avoid a
    * potential race between writing the register and the CP_EXEC_CS we just
    * did. We don't need to reset the register because it will be re-emitted
    * anyway when the next renderpass starts.
    */
   if (emit_instrlen_workaround) {
      tu_emit_event_write<CHIP>(cmd, cs, FD_LABEL);
   }

   cmd->state.total_dispatches++;
}
TU_GENX(tu_dispatch);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDispatchBase(VkCommandBuffer commandBuffer,
                   uint32_t base_x,
                   uint32_t base_y,
                   uint32_t base_z,
                   uint32_t x,
                   uint32_t y,
                   uint32_t z)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu_dispatch_info info = {};

   info.blocks[0] = x;
   info.blocks[1] = y;
   info.blocks[2] = z;

   info.offsets[0] = base_x;
   info.offsets[1] = base_y;
   info.offsets[2] = base_z;
   tu_dispatch<CHIP>(cmd_buffer, &info);
}
TU_GENX(tu_CmdDispatchBase);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDispatchIndirect(VkCommandBuffer commandBuffer,
                       VkBuffer _buffer,
                       VkDeviceSize offset)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buffer, _buffer);
   struct tu_dispatch_info info = {};

   info.indirect = vk_buffer_address(&buffer->vk, offset);

   tu_dispatch<CHIP>(cmd_buffer, &info);
}
TU_GENX(tu_CmdDispatchIndirect);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDispatchIndirect2KHR(VkCommandBuffer commandBuffer,
                           const VkDispatchIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu_dispatch_info info = {};

   info.indirect = pInfo->addressRange.address;

   tu_dispatch<CHIP>(cmd_buffer, &info);
}
TU_GENX(tu_CmdDispatchIndirect2KHR);

void
tu_dispatch_unaligned(VkCommandBuffer commandBuffer,
                      uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu_dispatch_info info = {};

   info.unaligned = true;
   info.blocks[0] = x;
   info.blocks[1] = y;
   info.blocks[2] = z;
   TU_CALLX(cmd_buffer->device, tu_dispatch)(cmd_buffer, &info);
}

void
tu_dispatch_unaligned_indirect(VkCommandBuffer commandBuffer,
                               VkDeviceAddress size_addr)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu_dispatch_info info = {};

   info.unaligned = true;
   info.indirect = size_addr;

   TU_CALLX(cmd_buffer->device, tu_dispatch)(cmd_buffer, &info);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdEndRenderPass2(VkCommandBuffer commandBuffer,
                     const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);

   if (TU_DEBUG(DYNAMIC)) {
      vk_common_CmdEndRenderPass2(commandBuffer, pSubpassEndInfo);
      return;
   }

   const VkRenderPassFragmentDensityMapOffsetEndInfoEXT *fdm_offset_info =
      vk_find_struct_const(pSubpassEndInfo->pNext,
                           RENDER_PASS_FRAGMENT_DENSITY_MAP_OFFSET_END_INFO_EXT);
   const VkOffset2D *fdm_offsets =
      (fdm_offset_info && fdm_offset_info->fragmentDensityOffsetCount > 0) ?
      fdm_offset_info->pFragmentDensityOffsets : NULL;

   VkOffset2D test_offsets[MAX_VIEWS];
   if (TU_DEBUG(FDM) && TU_DEBUG(FDM_OFFSET)) {
      for (unsigned i = 0; i < tu_fdm_num_layers(cmd_buffer); i++) {
         test_offsets[i] = { 64, 64 };
      }
      fdm_offsets = test_offsets;
   }

   TU_CALLX(cmd_buffer->device, tu_emit_custom_resolve_end)(cmd_buffer);

   tu_cs_end(&cmd_buffer->draw_cs);
   tu_cs_end(&cmd_buffer->draw_epilogue_cs);
   TU_CALLX(cmd_buffer->device, tu_cmd_render)(cmd_buffer, fdm_offsets);

   cmd_buffer->state.cache.pending_flush_bits |=
      cmd_buffer->state.renderpass_cache.pending_flush_bits;
   TU_CALLX(cmd_buffer->device, tu_subpass_barrier)(cmd_buffer, &cmd_buffer->state.pass->end_barrier, true);

   vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer->state.attachments);

   tu_reset_render_pass(cmd_buffer);

   cmd_buffer->state.total_renderpasses++;
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdEndRendering2EXT(VkCommandBuffer commandBuffer,
                       const VkRenderingEndInfoEXT *pRenderingEndInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);

   if (cmd_buffer->state.suspending) {
      cmd_buffer->state.suspended_pass.lrz = cmd_buffer->state.lrz;
      cmd_buffer->state.suspended_pass.lrz_write_disabled = cmd_buffer->state.rp.lrz_write_disabled;
      /* Flush LRZ validity and sticky write-disable state across the
       * resuming renderpass, which cannot inherit our CPU-tracked LRZ state.
       */
      TU_CALLX(cmd_buffer->device, tu_lrz_flush_valid_at_suspending_rp_boundary)(cmd_buffer, &cmd_buffer->draw_cs);
   } else {
      TU_CALLX(cmd_buffer->device, tu_emit_custom_resolve_end)(cmd_buffer);
   }

   const VkRenderPassFragmentDensityMapOffsetEndInfoEXT *fdm_offset_info =
      vk_find_struct_const(pRenderingEndInfo,
                           RENDER_PASS_FRAGMENT_DENSITY_MAP_OFFSET_END_INFO_EXT);
   const VkOffset2D *fdm_offsets =
      (fdm_offset_info && fdm_offset_info->fragmentDensityOffsetCount > 0) ?
      fdm_offset_info->pFragmentDensityOffsets : NULL;

   VkOffset2D test_offsets[MAX_VIEWS];
   if (TU_DEBUG(FDM) && TU_DEBUG(FDM_OFFSET)) {
      for (unsigned i = 0; i < tu_fdm_num_layers(cmd_buffer); i++) {
         test_offsets[i] = { 64, 64 };
      }
      fdm_offsets = test_offsets;
   }

   if (!cmd_buffer->state.suspending) {
      tu_cs_end(&cmd_buffer->draw_cs);
      tu_cs_end(&cmd_buffer->draw_epilogue_cs);

      if (cmd_buffer->state.suspend_resume == SR_IN_PRE_CHAIN) {
         tu_save_pre_chain(cmd_buffer);
         cmd_buffer->pre_chain.fdm_offset = !!fdm_offsets;
         if (fdm_offsets) {
            memcpy(cmd_buffer->pre_chain.fdm_offsets,
                   fdm_offsets, sizeof(VkOffset2D) *
                   tu_fdm_num_layers(cmd_buffer));
         }

         /* Even we don't call tu_cmd_render here, renderpass is finished
          * and draw states should be disabled.
          */
         tu_disable_draw_states(cmd_buffer, &cmd_buffer->cs);
      } else {
         TU_CALLX(cmd_buffer->device, tu_cmd_render)(cmd_buffer, fdm_offsets);
      }

      tu_reset_render_pass(cmd_buffer);
   }

   if (cmd_buffer->state.resuming && !cmd_buffer->state.suspending) {
      /* exiting suspend/resume chain */
      switch (cmd_buffer->state.suspend_resume) {
      case SR_IN_CHAIN:
         cmd_buffer->state.suspend_resume = SR_NONE;
         break;
      case SR_IN_PRE_CHAIN:
      case SR_IN_CHAIN_AFTER_PRE_CHAIN:
         cmd_buffer->state.suspend_resume = SR_AFTER_PRE_CHAIN;
         break;
      default:
         UNREACHABLE("suspending render pass not followed by resuming pass");
      }
   }

   if (!cmd_buffer->state.suspending) {
      cmd_buffer->state.total_renderpasses++;
   }
}

void
tu_barrier(struct tu_cmd_buffer *cmd,
           uint32_t dep_count,
           const VkDependencyInfo *dep_infos,
           bool no_sync)
{
   VkPipelineStageFlags2 srcStage = 0;
   VkPipelineStageFlags2 dstStage = 0;
   BITMASK_ENUM(tu_cmd_access_mask) src_flags = 0;
   BITMASK_ENUM(tu_cmd_access_mask) dst_flags = 0;

   /* Inside a renderpass, we don't know yet whether we'll be using sysmem
    * so we have to use the sysmem flushes.
    */
   bool gmem = cmd->state.ccu_state == TU_CMD_CCU_GMEM &&
      !cmd->state.pass;

   for (uint32_t dep_idx = 0; dep_idx < dep_count; dep_idx++) {
      const VkDependencyInfo *dep_info = &dep_infos[dep_idx];

      for (uint32_t i = 0; i < dep_info->memoryBarrierCount; i++) {
         const VkMemoryBarrier2 *barrier = &dep_info->pMemoryBarriers[i];
         VkPipelineStageFlags2 sanitized_src_stage =
            sanitize_src_stage(barrier->srcStageMask);
         VkPipelineStageFlags2 sanitized_dst_stage =
            sanitize_dst_stage(barrier->dstStageMask);

         VkAccessFlags3KHR src_access_mask2 = 0, dst_access_mask2 = 0;
         const VkMemoryBarrierAccessFlags3KHR *access3 =
            vk_find_struct_const(barrier->pNext, MEMORY_BARRIER_ACCESS_FLAGS_3_KHR);
         if (access3) {
            src_access_mask2 = access3->srcAccessMask3;
            dst_access_mask2 = access3->dstAccessMask3;
         }

         src_flags |= vk2tu_access(barrier->srcAccessMask, src_access_mask2,
                                   sanitized_src_stage, false, gmem,
                                   cmd->device->vk.enabled_features.sparseResidencyAliased);
         dst_flags |= vk2tu_access(barrier->dstAccessMask, dst_access_mask2,
                                   sanitized_dst_stage, false, gmem,
                                   cmd->device->vk.enabled_features.sparseResidencyAliased);
         srcStage |= sanitized_src_stage;
         dstStage |= sanitized_dst_stage;
      }

      for (uint32_t i = 0; i < dep_info->bufferMemoryBarrierCount; i++) {
         const VkBufferMemoryBarrier2 *barrier =
            &dep_info->pBufferMemoryBarriers[i];
         VK_FROM_HANDLE(tu_buffer, buffer, barrier->buffer);
         bool sparse_aliasing =
            buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
         VkPipelineStageFlags2 sanitized_src_stage =
            sanitize_src_stage(barrier->srcStageMask);
         VkPipelineStageFlags2 sanitized_dst_stage =
            sanitize_dst_stage(barrier->dstStageMask);

         VkAccessFlags3KHR src_access_mask2 = 0, dst_access_mask2 = 0;
         const VkMemoryBarrierAccessFlags3KHR *access3 =
            vk_find_struct_const(barrier->pNext, MEMORY_BARRIER_ACCESS_FLAGS_3_KHR);
         if (access3) {
            src_access_mask2 = access3->srcAccessMask3;
            dst_access_mask2 = access3->dstAccessMask3;
         }

         src_flags |= vk2tu_access(barrier->srcAccessMask, src_access_mask2,
                                   sanitized_src_stage, false, gmem,
                                   sparse_aliasing);
         dst_flags |= vk2tu_access(barrier->dstAccessMask, dst_access_mask2,
                                   sanitized_dst_stage, false, gmem,
                                   sparse_aliasing);
         srcStage |= sanitized_src_stage;
         dstStage |= sanitized_dst_stage;
      }

      for (uint32_t i = 0; i < dep_info->imageMemoryBarrierCount; i++) {
         const VkImageMemoryBarrier2 *barrier =
            &dep_info->pImageMemoryBarriers[i];
         VK_FROM_HANDLE(tu_image, image, barrier->image);

         VkImageLayout old_layout = barrier->oldLayout;

         bool sparse_aliasing =
            image->vk.create_flags & VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
         if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED ||
             old_layout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT) {
            /* The underlying memory for this image may have been used earlier
             * within the same queue submission for a different image, which
             * means that there may be old, stale cache entries which are in the
             * "wrong" location, which could cause problems later after writing
             * to the image. We don't want these entries being flushed later and
             * overwriting the actual image, so we need to flush the CCU.
             */
            if (vk_format_is_depth_or_stencil(image->vk.format)) {
               src_flags |= TU_ACCESS_CCU_DEPTH_INCOHERENT_WRITE;
            } else {
               src_flags |= TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE;
            }
         }
         VkPipelineStageFlags2 sanitized_src_stage =
            sanitize_src_stage(barrier->srcStageMask);
         VkPipelineStageFlags2 sanitized_dst_stage =
            sanitize_dst_stage(barrier->dstStageMask);

         VkAccessFlags3KHR src_access_mask2 = 0, dst_access_mask2 = 0;
         const VkMemoryBarrierAccessFlags3KHR *access3 =
            vk_find_struct_const(barrier->pNext, MEMORY_BARRIER_ACCESS_FLAGS_3_KHR);
         if (access3) {
            src_access_mask2 = access3->srcAccessMask3;
            dst_access_mask2 = access3->dstAccessMask3;
         }

         src_flags |= vk2tu_access(barrier->srcAccessMask, src_access_mask2,
                                   sanitized_src_stage, true, gmem,
                                   sparse_aliasing);
         dst_flags |= vk2tu_access(barrier->dstAccessMask, dst_access_mask2,
                                   sanitized_dst_stage, true, gmem,
                                   sparse_aliasing);
         srcStage |= sanitized_src_stage;
         dstStage |= sanitized_dst_stage;
      }
   }

   bool by_region = false;
   if (cmd->state.pass) {
      const VkPipelineStageFlags2 framebuffer_space_stages =
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

      /* We cannot have non-by-region "fb-space to fb-space" barriers.
       *
       * From the Vulkan 1.2.185 spec, section 7.6.1 "Subpass Self-dependency":
       *
       *    If the source and destination stage masks both include
       *    framebuffer-space stages, then dependencyFlags must include
       *    VK_DEPENDENCY_BY_REGION_BIT.
       *    [...]
       *    Each of the synchronization scopes and access scopes of a
       *    vkCmdPipelineBarrier2 or vkCmdPipelineBarrier command inside
       *    a render pass instance must be a subset of the scopes of one of
       *    the self-dependencies for the current subpass.
       *
       *    If the self-dependency has VK_DEPENDENCY_BY_REGION_BIT or
       *    VK_DEPENDENCY_VIEW_LOCAL_BIT set, then so must the pipeline barrier.
       *
       * By-region barriers are ok for gmem. All other barriers would involve
       * vtx stages which are NOT ok for gmem rendering.
       * See dep_invalid_for_gmem().
       */
      if ((srcStage & ~framebuffer_space_stages) ||
          (dstStage & ~framebuffer_space_stages)) {
         cmd->state.rp.disable_gmem = true;
         cmd->state.rp.force_render_mode_reason = "Non-framebuffer-space barrier";
         by_region = false;
      } else {
         by_region = true;
      }
   }

   struct tu_cache_state *cache =
      cmd->state.pass ? &cmd->state.renderpass_cache : &cmd->state.cache;

   /* Assume that pipeline barriers outside of the renderpass that use
    * INPUT_ATTACHMENT_READ_BIT refer to read-only input attachments.
    */
   if (!cmd->state.pass && (dst_flags & TU_ACCESS_UCHE_READ_GMEM)) {
      if (cmd->device->vk.enabled_features.sparseResidencyAliased)
         dst_flags |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         dst_flags |= TU_ACCESS_UCHE_READ;
   }

   /* a750 has a HW bug where writing a UBWC compressed image with a compute
    * shader followed by reading it as a texture (or readonly image) requires
    * a CACHE_CLEAN event. Some notes about this bug:
    * - It only happens after a blit happens.
    * - It's fast-clear related, it happens when the image is fast cleared
    *   before the write and the value read is (incorrectly) the fast clear
    *   color.
    * - CACHE_FLUSH is supposed to be the same as CACHE_CLEAN +
    *   CACHE_INVALIDATE, but it doesn't work whereas CACHE_CLEAN +
    *   CACHE_INVALIDATE does.
    *
    * The srcAccess can be replaced by a OpMemoryBarrier(MakeAvailable), so
    * we can't use that to insert the flush. Instead we use the shader source
    * stage.
    */
   if (cmd->device->physical_device->info->props.ubwc_coherency_quirk &&
       (srcStage &
        (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
         VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
         VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
         VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
         VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
         VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
         VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
         VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))) {
      cache->flush_bits |= TU_CMD_FLAG_CACHE_CLEAN;
      cache->pending_flush_bits &= ~TU_CMD_FLAG_CACHE_CLEAN;
   }

   if (cmd->state.pass && (dst_flags & TU_ACCESS_UCHE_READ_GMEM))
      cmd->state.rp.input_attachment_read_barrier = true;

   TU_CALLX(cmd->device, tu_flush_for_access)(cmd->device, cache, src_flags,
                                              dst_flags);

   if (!no_sync) {
      enum tu_stage src_stage = vk2tu_src_stage(cmd->device, srcStage);
      enum tu_stage dst_stage = vk2tu_dst_stage(cmd->device, dstStage);
      TU_CALLX(cmd->device, tu_flush_for_stage)(cmd->device, cache, src_stage,
                                                dst_stage, by_region);
   }
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);

   tu_barrier(cmd_buffer, 1, pDependencyInfo, false);
}

template <chip CHIP>
void
tu_write_event(struct tu_cmd_buffer *cmd, struct tu_event *event,
               VkPipelineStageFlags2 stageMask, unsigned value)
{
   struct tu_cs *cs = &cmd->cs;

   /* vkCmdSetEvent/vkCmdResetEvent cannot be called inside a render pass */
   assert(!cmd->state.pass);

   tu_emit_cache_flush<CHIP>(cmd);

   /* Flags that only require a top-of-pipe event. DrawIndirect parameters are
    * read by the CP, so the draw indirect stage counts as top-of-pipe too.
    */
   VkPipelineStageFlags2 top_of_pipe_flags =
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;

   if (!(stageMask & ~top_of_pipe_flags)) {
      tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
      tu_cs_emit_qw(cs, event->bo.iova); /* ADDR_LO/HI */
      tu_cs_emit(cs, value);
   } else {
      /* Use a RB_DONE_TS event to wait for everything to complete. */
      if (CHIP == A6XX) {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(RB_DONE_TS));
      } else {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE7_0(.event = RB_DONE_TS,
                                          .write_src = EV_WRITE_USER_32B,
                                          .write_dst = EV_DST_RAM,
                                          .write_enabled = true).value);
      }

      tu_cs_emit_qw(cs, event->bo.iova);
      tu_cs_emit(cs, value);
   }
}
TU_GENX(tu_write_event);

template <chip CHIP>
static void
tu_begin_conditional_rendering_addr(struct tu_cmd_buffer *cmd,
                                    uint64_t iova,
                                    VkConditionalRenderingFlagsEXT flags)
{
   cmd->state.predication_active = true;
   cmd->state.predication_inverted =
      (flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0;

   /* Conditional rendering inside a renderpass predicates only some of its draws,
    * which hangs hw binning with some a630_sqe.fw versions (see predicated_binning_quirk).
    * XFB and primitives-generated queries require hw binning, and gmem rendering without
    * binning almost never makes sense anyway.
    */
   if (cmd->state.pass && cmd->device->physical_device->info->props.predicated_binning_quirk &&
       !cmd->state.rp.disable_gmem) {
      cmd->state.rp.disable_gmem = true;
      cmd->state.rp.force_render_mode_reason = "Conditional rendering inside a renderpass with buggy a630_sqe.fw";
   }

   struct tu_cs *cs = cmd->state.pass ? &cmd->draw_cs : &cmd->cs;

   /* Wait for any writes to the predicate to land */
   if (cmd->state.pass)
      tu_emit_cache_flush_renderpass<CHIP>(cmd);
   else
      tu_emit_cache_flush<CHIP>(cmd);

   /* qcom doesn't support 32-bit reference values, only 64-bit, but Vulkan
    * mandates 32-bit comparisons. Our workaround is to copy the the reference
    * value to the low 32-bits of a location where the high 32 bits are known
    * to be 0 and then compare that.
    *
    * BR and BV use separate predicate values so that setting the predicate
    * doesn't have to be synchronized between them.
    */
   if (CHIP >= A7XX) {
      if (!cmd->state.pass) {
         tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
         tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH));
      }
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                             CP_COND_REG_EXEC_0_BR);
   }

   tu_cs_emit_pkt7(cs, CP_MEM_TO_MEM, 5);
   tu_cs_emit(cs, 0);
   tu_cs_emit_qw(cs, global_iova(cmd, predicate));
   tu_cs_emit_qw(cs, iova);

   if (CHIP >= A7XX) {
      tu_cond_exec_end(cs);
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                             CP_COND_REG_EXEC_0_BV);
      tu_cs_emit_pkt7(cs, CP_MEM_TO_MEM, 5);
      tu_cs_emit(cs, 0);
      tu_cs_emit_qw(cs, global_iova(cmd, bv_predicate));
      tu_cs_emit_qw(cs, iova);
      tu_cond_exec_end(cs);
   }

   tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

   tu_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 1);

   bool inv = flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;

   if (CHIP >= A7XX) {
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                             CP_COND_REG_EXEC_0_BR);
   }
   tu_cs_emit_pkt7(cs, CP_SET_DRAW_PREDICATE, 3);
   tu_cs_emit(cs, CP_SET_DRAW_PREDICATE_0_SRC(PRED_SRC_MEM) |
                  CP_SET_DRAW_PREDICATE_0_TEST(inv ? EQ_0_PASS : NE_0_PASS));
   tu_cs_emit_qw(cs, global_iova(cmd, predicate));

   if (CHIP >= A7XX) {
      tu_cond_exec_end(cs);
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                             CP_COND_REG_EXEC_0_BV);
      tu_cs_emit_pkt7(cs, CP_SET_DRAW_PREDICATE, 3);
      tu_cs_emit(cs, CP_SET_DRAW_PREDICATE_0_SRC(PRED_SRC_MEM) |
                     CP_SET_DRAW_PREDICATE_0_TEST(inv ? EQ_0_PASS : NE_0_PASS));
      tu_cs_emit_qw(cs, global_iova(cmd, bv_predicate));
      tu_cond_exec_end(cs);
   }

   /* Restore original BR thread after setting BOTH */
   if (CHIP >= A7XX && !cmd->state.pass) {
      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginConditionalRenderingEXT(VkCommandBuffer commandBuffer,
                                   const VkConditionalRenderingBeginInfoEXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, pConditionalRenderingBegin->buffer);
   uint64_t iova = vk_buffer_address(&buf->vk, pConditionalRenderingBegin->offset);
   tu_begin_conditional_rendering_addr<CHIP>(cmd, iova, pConditionalRenderingBegin->flags);
}
TU_GENX(tu_CmdBeginConditionalRenderingEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginConditionalRendering2EXT(VkCommandBuffer commandBuffer,
                                    const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_begin_conditional_rendering_addr<CHIP>(cmd,
                                           pConditionalRenderingBegin->addressRange.address,
                                           pConditionalRenderingBegin->flags);
}
TU_GENX(tu_CmdBeginConditionalRendering2EXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   cmd->state.predication_active = false;
   cmd->state.predication_inverted = false;

   struct tu_cs *cs = cmd->state.pass ? &cmd->draw_cs : &cmd->cs;

   if (CHIP >= A7XX && !cmd->state.pass) {
      tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
      tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH));
   }

   tu_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0);

   if (CHIP >= A7XX && !cmd->state.pass) {
      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }
}
TU_GENX(tu_CmdEndConditionalRenderingEXT);

template <chip CHIP>
static void
tu_write_marker_addr(struct tu_cmd_buffer *cmd,
                     VkPipelineStageFlagBits2 pipelineStage,
                     uint64_t va,
                     uint32_t marker)
{
   /* Almost the same as tu_write_event, but also allowed in renderpass */

   struct tu_cs *cs = cmd->state.pass ? &cmd->draw_cs : &cmd->cs;
   struct tu_cache_state *cache =
      cmd->state.pass ? &cmd->state.renderpass_cache : &cmd->state.cache;

   /* From the Vulkan 1.2.203 spec:
    *
    *    The access scope for buffer marker writes falls under
    *    the VK_ACCESS_TRANSFER_WRITE_BIT, and the pipeline stages for
    *    identifying the synchronization scope must include both pipelineStage
    *    and VK_PIPELINE_STAGE_TRANSFER_BIT.
    *
    * Transfer operations use CCU however here we write via CP.
    * Flush CCU in order to make the results of previous transfer
    * operation visible to CP.
    */
   tu_flush_for_access<CHIP>(cmd->device, cache, TU_ACCESS_NONE,
                             TU_ACCESS_SYSMEM_WRITE);

   /* Flags that only require a top-of-pipe event. DrawIndirect parameters are
    * read by the CP, so the draw indirect stage counts as top-of-pipe too.
    */
   VkPipelineStageFlags2 top_of_pipe_flags =
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;

   bool is_top_of_pipe = !(pipelineStage & ~top_of_pipe_flags);

   /* We have to WFI only if we flushed CCU here and are using CP_MEM_WRITE.
    * Otherwise:
    * - We do CP_EVENT_WRITE(RB_DONE_TS) which should wait for flushes;
    * - There was a barrier to synchronize other writes with WriteBufferMarkerAMD
    *   and they had to include our pipelineStage which forces the WFI.
    */
   if (cache->flush_bits && is_top_of_pipe) {
      cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
   }

   if (cmd->state.pass) {
      tu_emit_cache_flush_renderpass<CHIP>(cmd);
   } else {
      tu_emit_cache_flush<CHIP>(cmd);
   }

   if (is_top_of_pipe) {
      tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
      tu_cs_emit_qw(cs, va); /* ADDR_LO/HI */
      tu_cs_emit(cs, marker);
   } else {
      /* Use a RB_DONE_TS event to wait for everything to complete. */
      if (CHIP == A6XX) {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(RB_DONE_TS));
      } else {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE7_0(.event = RB_DONE_TS,
                                          .write_src = EV_WRITE_USER_32B,
                                          .write_dst = EV_DST_RAM,
                                          .write_enabled = true).value);
      }
      tu_cs_emit_qw(cs, va);
      tu_cs_emit(cs, marker);
   }

   /* Make sure the result of this write is visible to others. */
   tu_flush_for_access<CHIP>(cmd->device, cache, TU_ACCESS_CP_WRITE,
                             TU_ACCESS_NONE);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdWriteBufferMarker2AMD(VkCommandBuffer commandBuffer,
                            VkPipelineStageFlagBits2 pipelineStage,
                            VkBuffer dstBuffer,
                            VkDeviceSize dstOffset,
                            uint32_t marker)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buffer, dstBuffer);

   tu_write_marker_addr<CHIP>(cmd, pipelineStage,
                              vk_buffer_address(&buffer->vk, dstOffset), marker);
}
TU_GENX(tu_CmdWriteBufferMarker2AMD);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdWriteMarkerToMemoryAMD(VkCommandBuffer commandBuffer,
                             const VkMemoryMarkerInfoAMD *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   tu_write_marker_addr<CHIP>(cmd, pInfo->stage, pInfo->dstRange.address,
                              pInfo->marker);
}
TU_GENX(tu_CmdWriteMarkerToMemoryAMD);

void
tu_write_buffer_cp(VkCommandBuffer commandBuffer,
                   VkDeviceAddress addr,
                   void *data, uint32_t size)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   TU_CALLX(cmd->device, tu_emit_cache_flush)(cmd);

   struct tu_cs *cs = &cmd->cs;

   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + size / 4);
   tu_cs_emit_qw(cs, addr);
   tu_cs_emit_array(cs, static_cast<uint32_t *>(data), size / 4);
}

void
tu_flush_buffer_write_cp(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   struct tu_cache_state *cache = &cmd->state.cache;
   TU_CALLX(cmd->device, tu_flush_for_access)(cmd->device, cache,
                                              TU_ACCESS_CP_WRITE,
                                              static_cast<enum tu_cmd_access_mask>(0));
}

struct tu_copy_mem_indirect_prep_consts {
   uint64_t cmd_addr;
   uint32_t stride;
   uint32_t copy_count;
   uint64_t indirect_addr;
};

struct tu_copy_mem_indirect_exec_consts {
   uint64_t entry_addr;
};

static nir_def *
load_u64_unaligned32(nir_builder *b, nir_def *addr, nir_def **lo_out)
{
   nir_def *lo = nir_load_global(b, 1, 32, addr, .align_mul = 4);
   nir_def *hi = nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, 4), .align_mul = 4);
   if (lo_out)
      *lo_out = lo;
   return nir_pack_64_2x32_split(b, lo, hi);
}

static nir_shader *
build_copy_mem_indirect_prep_cs(void)
{
   nir_builder _b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tu-copy-mem-indirect-prep");
   nir_builder *b = &_b;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *cmd_addr = nir_pack_64_2x32_split(
      b,
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = 0, .range = 24),
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 4), .base = 0, .range = 24));
   nir_def *stride =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 8), .base = 0, .range = 24);
   nir_def *copy_count =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 12), .base = 0, .range = 24);
   nir_def *indirect_addr = nir_pack_64_2x32_split(
      b,
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 16), .base = 0, .range = 24),
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 20), .base = 0, .range = 24));

   nir_push_if(b, nir_ult(b, tid, copy_count));
   {
      nir_def *entry = nir_iadd(b, cmd_addr, nir_imul(b, nir_u2u64(b, tid), nir_u2u64(b, stride)));
      nir_def *src_lo = nir_load_global(b, 1, 32, entry, .align_mul = 4);
      nir_def *dst_lo = nir_load_global(b, 1, 32, nir_iadd_imm(b, entry, 8), .align_mul = 4);
      nir_def *sz_lo = NULL;
      nir_def *size = load_u64_unaligned32(b, nir_iadd_imm(b, entry, 16), &sz_lo);
      nir_def *or_lo = nir_ior(b, nir_ior(b, src_lo, dst_lo), sz_lo);

      nir_def *shift = nir_bcsel(
         b, nir_ieq_imm(b, nir_iand_imm(b, or_lo, 15), 0), nir_imm_int(b, 4),
         nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, or_lo, 3), 0), nir_imm_int(b, 2),
                   nir_imm_int(b, 0)));

      nir_def *items = nir_ushr(b, size, shift);
      nir_def *wg64 = nir_ushr_imm(b, nir_iadd_imm(b, items, 63), 6);
      nir_def *wg_clamped = nir_u2u32(b, nir_umin(b, wg64, nir_imm_int64(b, 65535)));
      nir_def *wg_x = nir_bcsel(b, nir_ieq_imm(b, size, 0), nir_imm_int(b, 0), wg_clamped);

      nir_def *out_addr = nir_iadd(b, indirect_addr, nir_imul_imm(b, nir_u2u64(b, tid), 16));
      nir_store_global(b, nir_vec3(b, wg_x, nir_imm_int(b, 1), nir_imm_int(b, 1)),
                       out_addr, .write_mask = 0x7, .align_mul = 4);
   }
   nir_pop_if(b, NULL);

   return b->shader;
}

static void
emit_copy_mem_indirect_loop(nir_builder *b, unsigned comp, unsigned bits,
                            unsigned shift, nir_def *src, nir_def *dst,
                            nir_def *size, nir_def *tid, nir_def *grid_threads)
{
   nir_variable *off_var = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "off");
   nir_def *start = nir_ishl_imm(b, tid, shift);
   nir_def *step = nir_ishl_imm(b, grid_threads, shift);
   nir_store_var(b, off_var, start, 1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *off = nir_load_var(b, off_var);
      nir_break_if(b, nir_uge(b, off, size));
      nir_def *val = nir_load_global(b, comp, bits, nir_iadd(b, src, off),
                                     .align_mul = (comp * bits) / 8);
      nir_store_global(b, val, nir_iadd(b, dst, off),
                       .write_mask = nir_component_mask(comp),
                       .align_mul = (comp * bits) / 8);
      nir_store_var(b, off_var, nir_iadd(b, off, step), 1);
   }
   nir_pop_loop(b, loop);
}

static nir_shader *
build_copy_mem_indirect_exec_cs(void)
{
   nir_builder _b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tu-copy-mem-indirect-exec");
   nir_builder *b = &_b;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *entry = nir_pack_64_2x32_split(
      b,
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = 0, .range = 8),
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 4), .base = 0, .range = 8));

   nir_def *src_lo = NULL, *dst_lo = NULL, *sz_lo = NULL;
   nir_def *src = load_u64_unaligned32(b, entry, &src_lo);
   nir_def *dst = load_u64_unaligned32(b, nir_iadd_imm(b, entry, 8), &dst_lo);
   nir_def *size = load_u64_unaligned32(b, nir_iadd_imm(b, entry, 16), &sz_lo);
   nir_def *or_lo = nir_ior(b, nir_ior(b, src_lo, dst_lo), sz_lo);

   nir_def *tid = nir_u2u64(b, nir_channel(b, nir_load_global_invocation_id(b, 32), 0));
   nir_def *grid_threads =
      nir_imul_imm(b, nir_u2u64(b, nir_channel(b, nir_load_num_workgroups(b), 0)), 64);

   nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, or_lo, 15), 0));
   {
      emit_copy_mem_indirect_loop(b, 4, 32, 4, src, dst, size, tid, grid_threads);
   }
   nir_push_else(b, NULL);
   {
      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, or_lo, 3), 0));
      {
         emit_copy_mem_indirect_loop(b, 1, 32, 2, src, dst, size, tid, grid_threads);
      }
      nir_push_else(b, NULL);
      {
         emit_copy_mem_indirect_loop(b, 1, 8, 0, src, dst, size, tid, grid_threads);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
   return b->shader;
}

static VkResult
get_copy_mem_indirect_pipeline(struct tu_device *device, const char *key_name,
                               unsigned pc_size, nir_shader *(*builder_fn)(void),
                               VkPipeline *pipeline, VkPipelineLayout *layout)
{
   size_t key_size = strlen(key_name);
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = pc_size,
   };

   VkResult result = vk_meta_get_pipeline_layout(
      &device->vk, &device->meta, NULL, &pc_range, key_name, key_size, layout);
   if (result != VK_SUCCESS)
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&device->meta, key_name, key_size);
   if (cached != VK_NULL_HANDLE) {
      *pipeline = cached;
      return VK_SUCCESS;
   }

   nir_shader *cs = builder_fn();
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
      .layout = *layout,
   };

   result = vk_meta_create_compute_pipeline(
      &device->vk, &device->meta, &pipe_info, key_name, key_size, pipeline);
   ralloc_free(cs);
   return result;
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdCopyMemoryIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryIndirectInfoKHR *pCopyMemoryIndirectInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   uint32_t total = pCopyMemoryIndirectInfo->copyCount;
   if (total == 0)
      return;

   VkPipeline prep_pipe = VK_NULL_HANDLE, exec_pipe = VK_NULL_HANDLE;
   VkPipelineLayout prep_layout = VK_NULL_HANDLE, exec_layout = VK_NULL_HANDLE;
   VkResult result;

   result = get_copy_mem_indirect_pipeline(
      cmd->device, "tu-copy-mem-indirect-prep",
      sizeof(struct tu_copy_mem_indirect_prep_consts),
      build_copy_mem_indirect_prep_cs, &prep_pipe, &prep_layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   result = get_copy_mem_indirect_pipeline(
      cmd->device, "tu-copy-mem-indirect-exec",
      sizeof(struct tu_copy_mem_indirect_exec_consts),
      build_copy_mem_indirect_exec_cs, &exec_pipe, &exec_layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct tu_saved_compute_state saved_state;
   tu_save_compute_state(cmd, &saved_state);

   const uint64_t stride = pCopyMemoryIndirectInfo->copyAddressRange.stride;
   const uint32_t max_batch = 1024;

   for (uint32_t base = 0; base < total; base += max_batch) {
      uint32_t count = MIN2(total - base, max_batch);
      uint64_t batch_cmd_addr =
         pCopyMemoryIndirectInfo->copyAddressRange.address + base * stride;

      struct tu_cs_memory indirect_mem;
      tu_cs_set_writeable(&cmd->sub_cs, true);
      result = tu_cs_alloc(&cmd->sub_cs, count, 4, &indirect_mem);
      tu_cs_set_writeable(&cmd->sub_cs, false);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         break;
      }

      tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, prep_pipe);
      const struct tu_copy_mem_indirect_prep_consts prep_pc = {
         .cmd_addr = batch_cmd_addr,
         .stride = static_cast<uint32_t>(stride),
         .copy_count = count,
         .indirect_addr = indirect_mem.iova,
      };
      vk_common_CmdPushConstants(commandBuffer, prep_layout,
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(prep_pc), &prep_pc);
      struct tu_dispatch_info prep_info = {};
      prep_info.blocks[0] = DIV_ROUND_UP(count, 64);
      prep_info.blocks[1] = 1;
      prep_info.blocks[2] = 1;
      tu_dispatch<CHIP>(cmd, &prep_info);

      const VkMemoryBarrier2 prep_barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                          VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      const VkDependencyInfo prep_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &prep_barrier,
      };
      tu_CmdPipelineBarrier2(commandBuffer, &prep_dep);

      tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, exec_pipe);
      for (uint32_t i = 0; i < count; i++) {
         const struct tu_copy_mem_indirect_exec_consts exec_pc = {
            .entry_addr = batch_cmd_addr + i * stride,
         };
         vk_common_CmdPushConstants(commandBuffer, exec_layout,
                                    VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(exec_pc), &exec_pc);
         struct tu_dispatch_info dispatch_info = {};
         dispatch_info.indirect = indirect_mem.iova + i * 16;
         tu_dispatch<CHIP>(cmd, &dispatch_info);
      }
   }

   const VkMemoryBarrier2 end_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                       VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT |
                       VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo end_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &end_barrier,
   };
   tu_CmdPipelineBarrier2(commandBuffer, &end_dep);

   tu_restore_compute_state(cmd, &saved_state);
}
TU_GENX(tu_CmdCopyMemoryIndirectKHR);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdCopyMemoryIndirectNV(VkCommandBuffer commandBuffer,
                           VkDeviceAddress copyBufferAddress,
                           uint32_t copyCount,
                           uint32_t stride)
{
   const VkCopyMemoryIndirectInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_INDIRECT_INFO_KHR,
      .copyCount = copyCount,
      .copyAddressRange = {
         .address = copyBufferAddress,
         .size = copyCount ? (VkDeviceSize)stride * copyCount : 0,
         .stride = stride,
      },
   };
   tu_CmdCopyMemoryIndirectKHR<CHIP>(commandBuffer, &info);
}
TU_GENX(tu_CmdCopyMemoryIndirectNV);

enum tu_copy_img_mode {
   TU_COPY_IMG_UINT_1 = 0,
   TU_COPY_IMG_UINT_2,
   TU_COPY_IMG_R8G8,
   TU_COPY_IMG_UINT_4,
   TU_COPY_IMG_UINT_10_10_10_2,
   TU_COPY_IMG_UINT_16_16,
   TU_COPY_IMG_FLOAT_1,
   TU_COPY_IMG_UINT_8,
   TU_COPY_IMG_UINT_16,
   TU_COPY_IMG_D24S8_DEPTH,
   TU_COPY_IMG_D24S8_STENCIL,
   TU_COPY_IMG_X8D24,
   TU_COPY_IMG_MODE_COUNT,
};

struct tu_copy_mem_to_img_indirect_prep_consts {
   uint64_t cmd_addr;
   uint32_t stride;
   uint32_t copy_count;
   uint64_t indirect_addr;
   uint64_t layer_counts_addr;
   uint32_t blk_w;
   uint32_t blk_h;
};

struct tu_copy_mem_to_img_indirect_exec_consts {
   uint64_t entry_addr;
   uint32_t blk_w;
   uint32_t blk_h;
   uint32_t is_3d;
   uint32_t cpu_layers;
   uint32_t swap_mask[4];
   uint32_t swap_src_shift[4];
   uint32_t swap_dst_shift[4];
};

static nir_def *
tu_apply_copy_img_swap(nir_builder *b, nir_def *u)
{
   const uint32_t range = sizeof(struct tu_copy_mem_to_img_indirect_exec_consts);
   nir_def *out = nir_imm_int(b, 0);
   for (unsigned c = 0; c < 4; c++) {
      nir_def *mask = nir_load_push_constant(
         b, 1, 32,
         nir_imm_int(b, offsetof(struct tu_copy_mem_to_img_indirect_exec_consts, swap_mask) + c * 4),
         .base = 0, .range = range);
      nir_def *src_shift = nir_load_push_constant(
         b, 1, 32,
         nir_imm_int(b, offsetof(struct tu_copy_mem_to_img_indirect_exec_consts, swap_src_shift) + c * 4),
         .base = 0, .range = range);
      nir_def *dst_shift = nir_load_push_constant(
         b, 1, 32,
         nir_imm_int(b, offsetof(struct tu_copy_mem_to_img_indirect_exec_consts, swap_dst_shift) + c * 4),
         .base = 0, .range = range);
      nir_def *part = nir_ishl(b, nir_iand(b, nir_ushr(b, u, src_shift), mask), dst_shift);
      out = nir_ior(b, out, part);
   }
   return out;
}

static void
tu_fill_copy_img_swap(enum pipe_format plane_fmt,
                      const struct fdl_layout *layout,
                      VkFormat vk_format,
                      struct tu_copy_mem_to_img_indirect_exec_consts *pc)
{
   pc->swap_mask[0] = ~0u;

   if (vk_format_is_compressed(vk_format) ||
       vk_format == VK_FORMAT_D24_UNORM_S8_UINT ||
       vk_format == VK_FORMAT_X8_D24_UNORM_PACK32)
      return;

   enum a3xx_color_swap tiled_swap =
      fd6_color_swap(plane_fmt, (enum a6xx_tile_mode)layout->tile_mode, layout->is_mutable);
   enum a3xx_color_swap linear_swap =
      fd6_color_swap(plane_fmt, TILE6_LINEAR, false);
   if (tiled_swap == linear_swap)
      return;

   const struct util_format_description *desc = util_format_description(plane_fmt);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       (desc->block.bits != 16 && desc->block.bits != 32))
      return;

   pc->swap_mask[0] = 0;
   bool used[4] = {};
   uint32_t cur_dst_shift = 0;
   for (unsigned c = 0; c < 4; c++) {
      int ch = desc->swizzle[c];
      if (ch >= 4) {
         if (c == 3 && desc->nr_channels == 4) {
            for (int k = 0; k < 4; k++) {
               if (!used[k]) {
                  ch = k;
                  break;
               }
            }
         }
         if (ch >= 4)
            continue;
      }
      used[ch] = true;
      uint32_t sz = desc->channel[ch].size;
      pc->swap_mask[c] = (sz == 32) ? ~0u : ((1u << sz) - 1u);
      pc->swap_src_shift[c] = desc->channel[ch].shift;
      pc->swap_dst_shift[c] = cur_dst_shift;
      cur_dst_shift += sz;
   }
}

static nir_shader *
build_copy_mem_to_img_indirect_prep_cs(void)
{
   nir_builder _b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tu-copy-mem-to-img-indirect-prep");
   nir_builder *b = &_b;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *cmd_addr = nir_pack_64_2x32_split(
      b,
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = 0, .range = 40),
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 4), .base = 0, .range = 40));
   nir_def *stride =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 8), .base = 0, .range = 40);
   nir_def *copy_count =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 12), .base = 0, .range = 40);
   nir_def *indirect_addr = nir_pack_64_2x32_split(
      b,
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 16), .base = 0, .range = 40),
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 20), .base = 0, .range = 40));
   nir_def *layer_counts_addr = nir_pack_64_2x32_split(
      b,
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 24), .base = 0, .range = 40),
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 28), .base = 0, .range = 40));
   nir_def *blk_w =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 32), .base = 0, .range = 40);
   nir_def *blk_h =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 36), .base = 0, .range = 40);

   nir_push_if(b, nir_ult(b, tid, copy_count));
   {
      nir_def *entry =
         nir_iadd(b, cmd_addr, nir_imul(b, nir_u2u64(b, tid), nir_u2u64(b, stride)));
      nir_def *extent =
         nir_load_global(b, 3, 32, nir_iadd_imm(b, entry, 44), .align_mul = 4);
      nir_def *w = nir_channel(b, extent, 0);
      nir_def *h = nir_channel(b, extent, 1);
      nir_def *d = nir_channel(b, extent, 2);

      nir_def *cpu_layers = nir_load_global(
         b, 1, 32, nir_iadd(b, layer_counts_addr, nir_imul_imm(b, nir_u2u64(b, tid), 4)),
         .align_mul = 4);

      nir_def *blk_x =
         nir_udiv(b, nir_iadd_imm(b, nir_iadd(b, w, blk_w), -1), blk_w);
      nir_def *blk_y =
         nir_udiv(b, nir_iadd_imm(b, nir_iadd(b, h, blk_h), -1), blk_h);
      nir_def *wg_x = nir_ushr_imm(b, nir_iadd_imm(b, blk_x, 7), 3);
      nir_def *wg_y = nir_ushr_imm(b, nir_iadd_imm(b, blk_y, 7), 3);
      nir_def *wg_z = nir_bcsel(b, nir_ieq_imm(b, cpu_layers, 0), d, cpu_layers);

      nir_def *empty = nir_ior(
         b,
         nir_ior(b, nir_ieq_imm(b, w, 0), nir_ieq_imm(b, h, 0)),
         nir_ior(b, nir_ieq_imm(b, d, 0), nir_ieq_imm(b, wg_z, 0)));
      nir_def *wg = nir_bcsel(
         b, empty, nir_imm_ivec3(b, 0, 0, 0), nir_vec3(b, wg_x, wg_y, wg_z));

      nir_def *out_addr =
         nir_iadd(b, indirect_addr, nir_imul_imm(b, nir_u2u64(b, tid), 16));
      nir_store_global(b, wg, out_addr, .write_mask = 0x7, .align_mul = 4);
   }
   nir_pop_if(b, NULL);

   return b->shader;
}

static void
tu_emit_copy_img_store(nir_builder *b, nir_variable *img_var,
                       enum glsl_sampler_dim dim, bool is_array,
                       nir_def *coord, nir_def *pixel_va,
                       enum tu_copy_img_mode mode)
{
   bool is_d24_float = (mode == TU_COPY_IMG_D24S8_DEPTH ||
                        mode == TU_COPY_IMG_D24S8_STENCIL ||
                        mode == TU_COPY_IMG_X8D24 ||
                        mode == TU_COPY_IMG_FLOAT_1);
   enum gl_access_qualifier access =
      (mode == TU_COPY_IMG_D24S8_DEPTH || mode == TU_COPY_IMG_D24S8_STENCIL)
         ? static_cast<enum gl_access_qualifier>(0)
         : ACCESS_NON_READABLE;

   nir_deref_instr *img_deref = nir_build_deref_var(b, img_var);
   nir_def *undef = nir_undef(b, 1, 32);
   nir_def *zero_lod = nir_imm_int(b, 0);
   nir_def *val = NULL;

   switch (mode) {
   case TU_COPY_IMG_UINT_1: {
      nir_def *v = nir_u2u32(b, nir_load_global(b, 1, 8, pixel_va, .align_mul = 1));
      val = nir_vec4(b, v, zero_lod, zero_lod, zero_lod);
      break;
   }
   case TU_COPY_IMG_UINT_2: {
      nir_def *b0 = nir_u2u32(b, nir_load_global(b, 1, 8, pixel_va, .align_mul = 1));
      nir_def *b1 = nir_u2u32(
         b, nir_load_global(b, 1, 8, nir_iadd_imm(b, pixel_va, 1), .align_mul = 1));
      nir_def *v = tu_apply_copy_img_swap(b, nir_ior(b, b0, nir_ishl_imm(b, b1, 8)));
      val = nir_vec4(b, v, zero_lod, zero_lod, zero_lod);
      break;
   }
   case TU_COPY_IMG_R8G8: {
      nir_def *b0 = nir_u2u32(b, nir_load_global(b, 1, 8, pixel_va, .align_mul = 1));
      nir_def *b1 = nir_u2u32(
         b, nir_load_global(b, 1, 8, nir_iadd_imm(b, pixel_va, 1), .align_mul = 1));
      val = nir_vec4(b, b0, b1, zero_lod, zero_lod);
      break;
   }
   case TU_COPY_IMG_UINT_4: {
      nir_def *u0 = tu_apply_copy_img_swap(
         b, nir_load_global(b, 1, 32, pixel_va, .align_mul = 4));
      val = nir_vec4(b, u0, zero_lod, zero_lod, zero_lod);
      break;
   }
   case TU_COPY_IMG_UINT_10_10_10_2: {
      nir_def *u0 = tu_apply_copy_img_swap(
         b, nir_load_global(b, 1, 32, pixel_va, .align_mul = 4));
      nir_def *c0 = nir_iand_imm(b, u0, 0x3ff);
      nir_def *c1 = nir_iand_imm(b, nir_ushr_imm(b, u0, 10), 0x3ff);
      nir_def *c2 = nir_iand_imm(b, nir_ushr_imm(b, u0, 20), 0x3ff);
      nir_def *c3 = nir_iand_imm(b, nir_ushr_imm(b, u0, 30), 0x3);
      val = nir_vec4(b, c0, c1, c2, c3);
      break;
   }
   case TU_COPY_IMG_UINT_16_16: {
      nir_def *u0 = nir_load_global(b, 1, 32, pixel_va, .align_mul = 4);
      nir_def *c0 = nir_iand_imm(b, u0, 0xffff);
      nir_def *c1 = nir_ushr_imm(b, u0, 16);
      val = nir_vec4(b, c0, c1, zero_lod, zero_lod);
      break;
   }
   case TU_COPY_IMG_FLOAT_1: {
      nir_def *u0 = nir_load_global(b, 1, 32, pixel_va, .align_mul = 4);
      val = nir_vec4(b, u0, zero_lod, zero_lod, zero_lod);
      break;
   }
   case TU_COPY_IMG_UINT_8: {
      nir_def *u0 = nir_load_global(b, 1, 32, pixel_va, .align_mul = 4);
      nir_def *u1 =
         nir_load_global(b, 1, 32, nir_iadd_imm(b, pixel_va, 4), .align_mul = 4);
      val = nir_vec4(b, u0, u1, zero_lod, zero_lod);
      break;
   }
   case TU_COPY_IMG_UINT_16: {
      nir_def *u0 = nir_load_global(b, 1, 32, pixel_va, .align_mul = 4);
      nir_def *u1 =
         nir_load_global(b, 1, 32, nir_iadd_imm(b, pixel_va, 4), .align_mul = 4);
      nir_def *u2 =
         nir_load_global(b, 1, 32, nir_iadd_imm(b, pixel_va, 8), .align_mul = 4);
      nir_def *u3 =
         nir_load_global(b, 1, 32, nir_iadd_imm(b, pixel_va, 12), .align_mul = 4);
      val = nir_vec4(b, u0, u1, u2, u3);
      break;
   }
   case TU_COPY_IMG_D24S8_DEPTH: {
      nir_def *u = nir_load_global(b, 1, 32, pixel_va, .align_mul = 4);
      nir_def *old = nir_image_deref_load(
         b, 4, 32, &img_deref->def, coord, undef, zero_lod,
         .image_dim = dim, .image_array = is_array,
         .format = PIPE_FORMAT_NONE, .access = access,
         .dest_type = nir_type_float32);
      nir_def *c0 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, u, 0xff)), 1.0 / 255.0);
      nir_def *c1 = nir_fmul_imm(
         b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, u, 8), 0xff)), 1.0 / 255.0);
      nir_def *c2 = nir_fmul_imm(
         b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, u, 16), 0xff)), 1.0 / 255.0);
      val = nir_vec4(b, c0, c1, c2, nir_channel(b, old, 3));
      break;
   }
   case TU_COPY_IMG_D24S8_STENCIL: {
      nir_def *s = nir_u2u32(b, nir_load_global(b, 1, 8, pixel_va, .align_mul = 1));
      nir_def *old = nir_image_deref_load(
         b, 4, 32, &img_deref->def, coord, undef, zero_lod,
         .image_dim = dim, .image_array = is_array,
         .format = PIPE_FORMAT_NONE, .access = access,
         .dest_type = nir_type_float32);
      nir_def *c3 = nir_fmul_imm(b, nir_u2f32(b, s), 1.0 / 255.0);
      val = nir_vec4(b, nir_channel(b, old, 0), nir_channel(b, old, 1),
                     nir_channel(b, old, 2), c3);
      break;
   }
   case TU_COPY_IMG_X8D24: {
      nir_def *u = nir_load_global(b, 1, 32, pixel_va, .align_mul = 4);
      nir_def *c0 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, u, 0xff)), 1.0 / 255.0);
      nir_def *c1 = nir_fmul_imm(
         b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, u, 8), 0xff)), 1.0 / 255.0);
      nir_def *c2 = nir_fmul_imm(
         b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, u, 16), 0xff)), 1.0 / 255.0);
      nir_def *c3 = nir_fmul_imm(
         b, nir_u2f32(b, nir_ushr_imm(b, u, 24)), 1.0 / 255.0);
      val = nir_vec4(b, c0, c1, c2, c3);
      break;
   }
   default:
      UNREACHABLE("bad copy img mode");
   }

   nir_image_deref_store(b, &img_deref->def, coord, undef, val, zero_lod,
                         .image_dim = dim, .image_array = is_array,
                         .format = PIPE_FORMAT_NONE, .access = access,
                         .src_type = is_d24_float ? nir_type_float32 : nir_type_uint32);
}

static nir_shader *
build_copy_mem_to_img_indirect_exec_cs(enum tu_copy_img_mode mode)
{
   nir_builder _b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tu-copy-mem-to-img-indirect-exec");
   nir_builder *b = &_b;
   b->shader->info.workgroup_size[0] = 8;
   b->shader->info.workgroup_size[1] = 8;
   b->shader->info.workgroup_size[2] = 1;

   bool is_d24_float = (mode == TU_COPY_IMG_D24S8_DEPTH ||
                        mode == TU_COPY_IMG_D24S8_STENCIL ||
                        mode == TU_COPY_IMG_X8D24 ||
                        mode == TU_COPY_IMG_FLOAT_1);
   enum glsl_base_type base_type = is_d24_float ? GLSL_TYPE_FLOAT : GLSL_TYPE_UINT;
   const struct glsl_type *img_type_2d =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, true, base_type);
   const struct glsl_type *img_type_3d =
      glsl_image_type(GLSL_SAMPLER_DIM_3D, false, base_type);

   nir_variable *out_img_2d =
      nir_variable_create(b->shader, nir_var_image, img_type_2d, "out_img_2d");
   out_img_2d->data.descriptor_set = 0;
   out_img_2d->data.binding = 0;

   nir_variable *out_img_3d =
      nir_variable_create(b->shader, nir_var_image, img_type_3d, "out_img_3d");
   out_img_3d->data.descriptor_set = 0;
   out_img_3d->data.binding = 0;

   static const uint32_t cpp_by_mode[] = {
      [TU_COPY_IMG_UINT_1] = 1,
      [TU_COPY_IMG_UINT_2] = 2,
      [TU_COPY_IMG_R8G8] = 2,
      [TU_COPY_IMG_UINT_4] = 4,
      [TU_COPY_IMG_UINT_10_10_10_2] = 4,
      [TU_COPY_IMG_UINT_16_16] = 4,
      [TU_COPY_IMG_FLOAT_1] = 4,
      [TU_COPY_IMG_UINT_8] = 8,
      [TU_COPY_IMG_UINT_16] = 16,
      [TU_COPY_IMG_D24S8_DEPTH] = 4,
      [TU_COPY_IMG_D24S8_STENCIL] = 1,
      [TU_COPY_IMG_X8D24] = 4,
   };
   const uint32_t src_cpp = cpp_by_mode[mode];

   const uint32_t exec_pc_range = sizeof(struct tu_copy_mem_to_img_indirect_exec_consts);
   nir_def *entry = nir_pack_64_2x32_split(
      b,
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = 0, .range = exec_pc_range),
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 4), .base = 0, .range = exec_pc_range));
   nir_def *blk_w =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 8), .base = 0, .range = exec_pc_range);
   nir_def *blk_h =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 12), .base = 0, .range = exec_pc_range);
   nir_def *is_3d =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 16), .base = 0, .range = exec_pc_range);
   nir_def *cpu_layers =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 20), .base = 0, .range = exec_pc_range);

   nir_def *gid = nir_load_global_invocation_id(b, 32);
   nir_def *gx = nir_channel(b, gid, 0);
   nir_def *gy = nir_channel(b, gid, 1);
   nir_def *gz = nir_channel(b, gid, 2);

   nir_def *src_lo = NULL;
   nir_def *src_addr = load_u64_unaligned32(b, entry, &src_lo);
   nir_def *row_len =
      nir_load_global(b, 1, 32, nir_iadd_imm(b, entry, 8), .align_mul = 4);
   nir_def *img_h =
      nir_load_global(b, 1, 32, nir_iadd_imm(b, entry, 12), .align_mul = 4);
   nir_def *offset =
      nir_load_global(b, 3, 32, nir_iadd_imm(b, entry, 32), .align_mul = 4);
   nir_def *extent =
      nir_load_global(b, 3, 32, nir_iadd_imm(b, entry, 44), .align_mul = 4);

   nir_def *w = nir_channel(b, extent, 0);
   nir_def *h = nir_channel(b, extent, 1);
   nir_def *d = nir_channel(b, extent, 2);

   nir_def *blk_ext_x =
      nir_udiv(b, nir_iadd_imm(b, nir_iadd(b, w, blk_w), -1), blk_w);
   nir_def *blk_ext_y =
      nir_udiv(b, nir_iadd_imm(b, nir_iadd(b, h, blk_h), -1), blk_h);
   nir_def *slices = nir_bcsel(b, nir_ine_imm(b, is_3d, 0), d, cpu_layers);

   nir_def *in_bounds = nir_iand(
      b, nir_iand(b, nir_ult(b, gx, blk_ext_x), nir_ult(b, gy, blk_ext_y)),
      nir_ult(b, gz, slices));

   nir_push_if(b, in_bounds);
   {
      nir_def *row_texels = nir_bcsel(b, nir_ieq_imm(b, row_len, 0), w, row_len);
      nir_def *img_texels_h = nir_bcsel(b, nir_ieq_imm(b, img_h, 0), h, img_h);
      nir_def *row_blocks =
         nir_udiv(b, nir_iadd_imm(b, nir_iadd(b, row_texels, blk_w), -1), blk_w);
      nir_def *img_blocks_h =
         nir_udiv(b, nir_iadd_imm(b, nir_iadd(b, img_texels_h, blk_h), -1), blk_h);

      nir_def *row_pitch_elem = nir_iadd(
         b, nir_imul(b, nir_u2u64(b, gy), nir_u2u64(b, row_blocks)),
         nir_u2u64(b, gx));
      nir_def *slice_pitch_elem = nir_imul(
         b, nir_u2u64(b, gz),
         nir_imul(b, nir_u2u64(b, img_blocks_h), nir_u2u64(b, row_blocks)));
      nir_def *pixel_va = nir_iadd(
         b, src_addr,
         nir_imul_imm(b, nir_iadd(b, slice_pitch_elem, row_pitch_elem), src_cpp));

      nir_def *dst_x =
         nir_iadd(b, nir_udiv(b, nir_channel(b, offset, 0), blk_w), gx);
      nir_def *dst_y =
         nir_iadd(b, nir_udiv(b, nir_channel(b, offset, 1), blk_h), gy);
      nir_def *dst_z = nir_bcsel(
         b, nir_ine_imm(b, is_3d, 0), nir_iadd(b, nir_channel(b, offset, 2), gz), gz);
      nir_def *coord = nir_vec4(b, dst_x, dst_y, dst_z, nir_undef(b, 1, 32));

      nir_push_if(b, nir_ine_imm(b, is_3d, 0));
      {
         tu_emit_copy_img_store(b, out_img_3d, GLSL_SAMPLER_DIM_3D, false,
                                coord, pixel_va, mode);
      }
      nir_push_else(b, NULL);
      {
         tu_emit_copy_img_store(b, out_img_2d, GLSL_SAMPLER_DIM_2D, true,
                                coord, pixel_va, mode);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   return b->shader;
}

static VkResult
get_copy_mem_to_img_exec_pipeline(struct tu_device *device,
                                  enum tu_copy_img_mode mode,
                                  VkPipeline *pipeline,
                                  VkPipelineLayout *layout)
{
   static const char *layout_key = "tu-copy-mem-to-img-indirect-exec-layout";
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo desc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct tu_copy_mem_to_img_indirect_exec_consts),
   };

   VkResult result = vk_meta_get_pipeline_layout(
      &device->vk, &device->meta, &desc_info, &pc_range,
      layout_key, strlen(layout_key), layout);
   if (result != VK_SUCCESS)
      return result;

   char pipe_key[64];
   snprintf(pipe_key, sizeof(pipe_key), "tu-copy-mem-to-img-indirect-exec-%d", mode);
   size_t pipe_key_size = strlen(pipe_key);

   VkPipeline cached =
      vk_meta_lookup_pipeline(&device->meta, pipe_key, pipe_key_size);
   if (cached != VK_NULL_HANDLE) {
      *pipeline = cached;
      return VK_SUCCESS;
   }

   nir_shader *cs = build_copy_mem_to_img_indirect_exec_cs(mode);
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
      .layout = *layout,
   };

   result = vk_meta_create_compute_pipeline(
      &device->vk, &device->meta, &pipe_info, pipe_key, pipe_key_size, pipeline);
   ralloc_free(cs);
   return result;
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdCopyMemoryToImageIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToImageIndirectInfoKHR *pCopyMemoryToImageIndirectInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_image, dst_image, pCopyMemoryToImageIndirectInfo->dstImage);

   uint32_t total = pCopyMemoryToImageIndirectInfo->copyCount;
   if (total == 0)
      return;

   VkPipeline prep_pipe = VK_NULL_HANDLE;
   VkPipelineLayout prep_layout = VK_NULL_HANDLE;
   VkResult result = get_copy_mem_indirect_pipeline(
      cmd->device, "tu-copy-mem-to-img-indirect-prep",
      sizeof(struct tu_copy_mem_to_img_indirect_prep_consts),
      build_copy_mem_to_img_indirect_prep_cs, &prep_pipe, &prep_layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct tu_saved_compute_state saved_state;
   tu_save_compute_state(cmd, &saved_state);
   struct tu_draw_state saved_compute_load_state = cmd->state.compute_load_state;
   struct tu_descriptor_state *comp_desc =
      &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   struct tu_descriptor_set *saved_set0 = comp_desc->sets[0];
   uint64_t saved_iova0 = comp_desc->set_iova[0];
   uint32_t saved_max_sets = comp_desc->max_sets_bound;

   const uint64_t stride = pCopyMemoryToImageIndirectInfo->copyAddressRange.stride;
   const uint32_t blk_w = vk_format_get_blockwidth(dst_image->vk.format);
   const uint32_t blk_h = vk_format_get_blockheight(dst_image->vk.format);
   const bool is_3d = dst_image->vk.image_type == VK_IMAGE_TYPE_3D;
   const uint32_t max_batch = 1024;

   for (uint32_t base = 0; base < total; base += max_batch) {
      uint32_t count = MIN2(total - base, max_batch);
      uint64_t batch_cmd_addr =
         pCopyMemoryToImageIndirectInfo->copyAddressRange.address + base * stride;

      struct tu_cs_memory indirect_mem, layers_mem;
      tu_cs_set_writeable(&cmd->sub_cs, true);
      result = tu_cs_alloc(&cmd->sub_cs, count, 4, &indirect_mem);
      tu_cs_set_writeable(&cmd->sub_cs, false);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         break;
      }

      result = tu_cs_alloc(&cmd->sub_cs, count, 1, &layers_mem);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         break;
      }
      for (uint32_t i = 0; i < count; i++) {
         const VkImageSubresourceLayers *subres =
            &pCopyMemoryToImageIndirectInfo->pImageSubresources[base + i];
         layers_mem.map[i] = is_3d
            ? 0
            : vk_image_subresource_layer_count(&dst_image->vk, subres);
      }

      tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, prep_pipe);
      const struct tu_copy_mem_to_img_indirect_prep_consts prep_pc = {
         .cmd_addr = batch_cmd_addr,
         .stride = static_cast<uint32_t>(stride),
         .copy_count = count,
         .indirect_addr = indirect_mem.iova,
         .layer_counts_addr = layers_mem.iova,
         .blk_w = blk_w,
         .blk_h = blk_h,
      };
      vk_common_CmdPushConstants(commandBuffer, prep_layout,
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(prep_pc), &prep_pc);
      struct tu_dispatch_info prep_info = {};
      prep_info.blocks[0] = DIV_ROUND_UP(count, 64);
      prep_info.blocks[1] = 1;
      prep_info.blocks[2] = 1;
      tu_dispatch<CHIP>(cmd, &prep_info);

      const VkMemoryBarrier2 prep_barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                          VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      const VkDependencyInfo prep_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &prep_barrier,
      };
      tu_CmdPipelineBarrier2(commandBuffer, &prep_dep);

      enum tu_copy_img_mode last_mode = TU_COPY_IMG_MODE_COUNT;
      VkPipeline exec_pipe = VK_NULL_HANDLE;
      VkPipelineLayout exec_layout = VK_NULL_HANDLE;

      for (uint32_t i = 0; i < count; i++) {
         const VkImageSubresourceLayers *subres =
            &pCopyMemoryToImageIndirectInfo->pImageSubresources[base + i];
         uint32_t cpu_layers = is_3d
            ? 0
            : vk_image_subresource_layer_count(&dst_image->vk, subres);

         VkImageAspectFlags layout_aspect = subres->aspectMask;
         if (dst_image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT)
            layout_aspect = VK_IMAGE_ASPECT_COLOR_BIT;

         unsigned plane = tu6_plane_index(dst_image->vk.format, layout_aspect);
         const struct fdl_layout *layout = &dst_image->layout[plane];

         enum pipe_format plane_fmt =
            tu_copy_format(dst_image->vk.format, subres->aspectMask);
         enum pipe_format view_fmt;
         enum tu_copy_img_mode mode;

         if (dst_image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT) {
            view_fmt = PIPE_FORMAT_Z24_UNORM_S8_UINT;
            mode = (subres->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT)
                      ? TU_COPY_IMG_D24S8_STENCIL
                      : TU_COPY_IMG_D24S8_DEPTH;
         } else if (dst_image->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32) {
            view_fmt = PIPE_FORMAT_Z24_UNORM_S8_UINT;
            mode = TU_COPY_IMG_X8D24;
         } else {
            uint32_t cpp = util_format_get_blocksize(plane_fmt);
            if (fdl6_is_r8g8_layout(layout)) {
               view_fmt = PIPE_FORMAT_R8G8_UINT;
               mode = TU_COPY_IMG_R8G8;
            } else {
               switch (cpp) {
               case 1:
                  view_fmt = PIPE_FORMAT_R8_UINT;
                  mode = TU_COPY_IMG_UINT_1;
                  break;
               case 2:
                  view_fmt = PIPE_FORMAT_R16_UINT;
                  mode = TU_COPY_IMG_UINT_2;
                  break;
               case 4:
                  if (plane_fmt == PIPE_FORMAT_R16G16_UNORM ||
                      plane_fmt == PIPE_FORMAT_R16G16_SNORM ||
                      plane_fmt == PIPE_FORMAT_R16G16_UINT ||
                      plane_fmt == PIPE_FORMAT_R16G16_SINT ||
                      plane_fmt == PIPE_FORMAT_R16G16_FLOAT) {
                     view_fmt = PIPE_FORMAT_R16G16_UINT;
                     mode = TU_COPY_IMG_UINT_16_16;
                  } else if (plane_fmt == PIPE_FORMAT_R10G10B10A2_UNORM ||
                      plane_fmt == PIPE_FORMAT_R10G10B10A2_UINT ||
                      plane_fmt == PIPE_FORMAT_R10G10B10A2_SNORM ||
                      plane_fmt == PIPE_FORMAT_R10G10B10A2_SINT ||
                      plane_fmt == PIPE_FORMAT_B10G10R10A2_UNORM ||
                      plane_fmt == PIPE_FORMAT_B10G10R10A2_UINT ||
                      plane_fmt == PIPE_FORMAT_B10G10R10A2_SNORM ||
                      plane_fmt == PIPE_FORMAT_B10G10R10A2_SINT ||
                      plane_fmt == PIPE_FORMAT_B10G10R10X2_UNORM ||
                      plane_fmt == PIPE_FORMAT_R10G10B10X2_UNORM) {
                     view_fmt = PIPE_FORMAT_R10G10B10A2_UINT;
                     mode = TU_COPY_IMG_UINT_10_10_10_2;
                  } else if (plane_fmt == PIPE_FORMAT_R32_FLOAT ||
                             plane_fmt == PIPE_FORMAT_Z32_FLOAT) {
                     view_fmt = PIPE_FORMAT_R32_FLOAT;
                     mode = TU_COPY_IMG_FLOAT_1;
                  } else {
                     view_fmt = PIPE_FORMAT_R32_UINT;
                     mode = TU_COPY_IMG_UINT_4;
                  }
                  break;
               case 8:
                  view_fmt = PIPE_FORMAT_R32G32_UINT;
                  mode = TU_COPY_IMG_UINT_8;
                  break;
               case 16:
                  view_fmt = PIPE_FORMAT_R32G32B32A32_UINT;
                  mode = TU_COPY_IMG_UINT_16;
                  break;
               default:
                  UNREACHABLE("unhandled copy memory to image cpp");
               }
            }
         }

         if (mode != last_mode) {
            result = get_copy_mem_to_img_exec_pipeline(
               cmd->device, mode, &exec_pipe, &exec_layout);
            if (result != VK_SUCCESS) {
               vk_command_buffer_set_error(&cmd->vk, result);
               break;
            }
            tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, exec_pipe);
            last_mode = mode;
         }

         struct fdl_layout mutable_layout = *layout;
         const struct fdl_layout *view_layout = layout;
         if (layout->ubwc && layout->tile_mode == TILE6_3 &&
             !fdl6_is_r8g8_layout(layout) &&
             view_fmt != PIPE_FORMAT_R10G10B10A2_UINT &&
             view_fmt != PIPE_FORMAT_R16G16_UINT &&
             view_fmt != PIPE_FORMAT_R32_FLOAT &&
             dst_image->vk.format != VK_FORMAT_D24_UNORM_S8_UINT &&
             dst_image->vk.format != VK_FORMAT_X8_D24_UNORM_PACK32) {
            mutable_layout.is_mutable = true;
            view_layout = &mutable_layout;
         }

         struct fdl6_view dst_view;
         const struct fdl_view_args args = {
            .iova = dst_image->iova,
            .base_miplevel = subres->mipLevel,
            .level_count = 1,
            .base_array_layer = is_3d ? 0 : subres->baseArrayLayer,
            .layer_count = is_3d ? 1 : cpu_layers,
            .swiz = {
               PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W
            },
            .format = view_fmt,
            .type = is_3d ? FDL_VIEW_TYPE_3D : FDL_VIEW_TYPE_2D,
         };
         fdl6_view_init<CHIP>(&dst_view, &view_layout, &args, false);

         struct tu_cs_memory desc_mem;
         result = tu_cs_alloc(&cmd->sub_cs, 1, FDL6_TEX_CONST_DWORDS, &desc_mem);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            break;
         }
         memcpy(desc_mem.map, dst_view.storage_descriptor,
                FDL6_TEX_CONST_DWORDS * sizeof(uint32_t));

         comp_desc->set_iova[0] = desc_mem.iova;
         comp_desc->max_sets_bound = MAX2(saved_max_sets, 1u);
         cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;

         struct tu_copy_mem_to_img_indirect_exec_consts exec_pc = {
            .entry_addr = batch_cmd_addr + i * stride,
            .blk_w = blk_w,
            .blk_h = blk_h,
            .is_3d = is_3d ? 1u : 0u,
            .cpu_layers = cpu_layers,
         };
         tu_fill_copy_img_swap(plane_fmt, layout, dst_image->vk.format, &exec_pc);
         vk_common_CmdPushConstants(commandBuffer, exec_layout,
                                    VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(exec_pc), &exec_pc);

         struct tu_dispatch_info dispatch_info = {};
         dispatch_info.indirect = indirect_mem.iova + i * 16;
         tu_dispatch<CHIP>(cmd, &dispatch_info);
      }
   }

   const VkMemoryBarrier2 end_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                       VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT |
                       VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo end_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &end_barrier,
   };
   tu_CmdPipelineBarrier2(commandBuffer, &end_dep);

   if (dst_image->lrz_layout.lrz_total_size)
      tu_disable_lrz<CHIP>(cmd, &cmd->cs, dst_image);

   comp_desc->sets[0] = saved_set0;
   comp_desc->set_iova[0] = saved_iova0;
   comp_desc->max_sets_bound = saved_max_sets;
   cmd->state.compute_load_state = saved_compute_load_state;
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   tu_restore_compute_state(cmd, &saved_state);
}
TU_GENX(tu_CmdCopyMemoryToImageIndirectKHR);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdCopyMemoryToImageIndirectNV(VkCommandBuffer commandBuffer,
                                  VkDeviceAddress copyBufferAddress,
                                  uint32_t copyCount,
                                  uint32_t stride,
                                  VkImage dstImage,
                                  VkImageLayout dstImageLayout,
                                  const VkImageSubresourceLayers *pImageSubresources)
{
   const VkCopyMemoryToImageIndirectInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INDIRECT_INFO_KHR,
      .copyCount = copyCount,
      .copyAddressRange = {
         .address = copyBufferAddress,
         .size = copyCount ? (VkDeviceSize)stride * copyCount : 0,
         .stride = stride,
      },
      .dstImage = dstImage,
      .dstImageLayout = dstImageLayout,
      .pImageSubresources = pImageSubresources,
   };
   tu_CmdCopyMemoryToImageIndirectKHR<CHIP>(commandBuffer, &info);
}
TU_GENX(tu_CmdCopyMemoryToImageIndirectNV);

template <chip CHIP>
void
tu_dgc_dispatch_prep_cs(struct tu_cmd_buffer *cmd,
                        struct tu_compute_pipeline *cp,
                        const void *pc_data,
                        uint32_t pc_size,
                        uint32_t gx,
                        uint32_t gy,
                        uint32_t gz)
{
   if constexpr (CHIP < A7XX) {
      return;
   } else {
      if (gx == 0 || gy == 0 || gz == 0)
         return;

      struct tu_cs *cs = &cmd->cs;
      struct tu_shader *shader = cp->base.shaders[MESA_SHADER_COMPUTE];
      const struct ir3_shader_variant *v = shader->variant;

      tu_emit_cache_flush<CHIP>(cmd);
      tu_cs_emit_state_ib(cs, shader->state);

      if (cmd->device->physical_device->info->props.load_shader_consts_via_preamble &&
          v->const_state->driver_params_ubo.size > 0) {
         uint32_t num_dp = v->const_state->driver_params_ubo.size;
         uint32_t dp_vec4 = DIV_ROUND_UP(num_dp, 4);
         struct tu_cs_memory dp_mem;
         if (tu_cs_alloc(&cmd->sub_cs, MAX2(dp_vec4, 1u), 4, &dp_mem) == VK_SUCCESS) {
            struct tu_dispatch_info dinfo = {};
            dinfo.blocks[0] = gx;
            dinfo.blocks[1] = gy;
            dinfo.blocks[2] = gz;
            struct ir3_driver_params_cs dp = build_driver_params_cs(v, &dinfo);
            memset(dp_mem.map, 0, MAX2(dp_vec4, 1u) * 16u);
            memcpy(dp_mem.map, &dp, MIN2(num_dp * 4u, (uint32_t)sizeof(dp)));
            tu_cs_emit_pkt7(cs, CP_LOAD_STATE6_FRAG, 5);
            tu_cs_emit(cs,
                       CP_LOAD_STATE6_0_DST_OFF(v->const_state->driver_params_ubo.idx) |
                       CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                       CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                       CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER) |
                       CP_LOAD_STATE6_0_NUM_UNIT(1));
            tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
            tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
            tu_cs_emit_qw(cs, dp_mem.iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(dp_vec4)) << 32));
         }
      }

      if (pc_size > 0) {
         const uint32_t *pc_words = static_cast<const uint32_t *>(pc_data);
         uint32_t pc_dw = pc_size / 4;
         if (shader->const_state.push_consts.type == IR3_PUSH_CONSTS_SHARED_PREAMBLE) {
            uint32_t reg_base = (CHIP >= A8XX)
               ? REG_A8XX_SP_SHARED_CONSTANT_GFX(0)
               : REG_A7XX_SP_SHARED_CONSTANT_GFX(0);
            tu_cs_emit_pkt4(cs, reg_base, pc_dw);
            tu_cs_emit_array(cs, pc_words, pc_dw);
         } else if (shader->const_state.push_consts.type == IR3_PUSH_CONSTS_PER_STAGE &&
                    v->constlen > shader->const_state.push_consts.lo_dwords / 4) {
            uint32_t num_units = align(pc_dw, 4) / 4;
            tu_cs_emit_pkt7(cs, CP_LOAD_STATE6_FRAG, 3 + num_units * 4);
            tu_cs_emit(cs,
                       CP_LOAD_STATE6_0_DST_OFF(shader->const_state.push_consts.lo_dwords / 4) |
                       CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                       CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                       CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER) |
                       CP_LOAD_STATE6_0_NUM_UNIT(num_units));
            tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
            tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
            tu_cs_emit_array(cs, pc_words, pc_dw);
            for (uint32_t p = pc_dw; p < num_units * 4; p++)
               tu_cs_emit(cs, 0);
         }
      }

      tu_set_render_mode<CHIP>(cs, {RM6_COMPUTE});

      const uint32_t blocks[3] = { gx, gy, gz };
      tu_cs_emit_regs(cs, tu_cs_wge_cntl<CHIP>(cmd->device, v, blocks));

      const uint16_t *local_size = v->local_size;
      tu_cs_emit_regs(cs,
                      SP_CS_NDRANGE_0(CHIP, .kerneldim = 3,
                                              .localsizex = local_size[0] - 1,
                                              .localsizey = local_size[1] - 1,
                                              .localsizez = local_size[2] - 1),
                      SP_CS_NDRANGE_1(CHIP, .globalsize_x = gx),
                      SP_CS_NDRANGE_2(CHIP, .globaloff_x = 0),
                      SP_CS_NDRANGE_3(CHIP, .globalsize_y = gy),
                      SP_CS_NDRANGE_4(CHIP, .globaloff_y = 0),
                      SP_CS_NDRANGE_5(CHIP, .globalsize_z = gz),
                      SP_CS_NDRANGE_6(CHIP, .globaloff_z = 0));

      tu_cs_emit_regs(cs,
                      SP_CS_NDRANGE_7(CHIP,
                                      .localsizex = local_size[0] - 1,
                                      .localsizey = local_size[1] - 1,
                                      .localsizez = local_size[2] - 1));

      /* DGC prep CS writes the IB3 / indirect dispatch parameters consumed by
       * CP_INDIRECT_BUFFER or CP_SEND_ME_TO_AQE. It must always execute even
       * when conditional rendering is active and false, otherwise IB3 memory
       * remains uninitialized and CP_INDIRECT_BUFFER hangs the GPU.
       */
      if (cmd->state.predication_active) {
         tu_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_GLOBAL, 1);
         tu_cs_emit(cs, 0);
      }

      tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(gx));
      tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(gy));
      tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(gz));

      if (cmd->state.predication_active) {
         tu_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_GLOBAL, 1);
         tu_cs_emit(cs, 1);
      }

      if (cmd->state.shaders[MESA_SHADER_COMPUTE]) {
         tu_cs_emit_state_ib(cs, cmd->state.shaders[MESA_SHADER_COMPUTE]->state);
      }
   }
}
TU_GENX(tu_dgc_dispatch_prep_cs);

template <chip CHIP>
void
tu_dgc_emit_gfx_execute(struct tu_cmd_buffer *cmd,
                        bool indexed,
                        bool has_ies,
                        bool has_vb,
                        bool has_pc,
                        bool update_global_bindless,
                        uint64_t ib3_iova,
                        uint32_t ib3_dwords,
                        uint32_t *out_draw_initiator,
                        uint32_t *out_vs_dst_off,
                        uint64_t *out_index_va,
                        uint32_t *out_max_index_count,
                        uint32_t *out_index_hw_size)
{
   uint32_t dst_off = vs_params_offset(cmd);
   if (out_draw_initiator)
      *out_draw_initiator = tu_draw_initiator(cmd, indexed ? DI_SRC_SEL_DMA : DI_SRC_SEL_AUTO_INDEX);
   if (out_vs_dst_off)
      *out_vs_dst_off = dst_off;
   if (out_index_va)
      *out_index_va = cmd->state.index_va;
   if (out_max_index_count)
      *out_max_index_count = cmd->state.max_index_count;
   if (out_index_hw_size)
      *out_index_hw_size = cmd->state.index_size;

   if (ib3_iova == 0 || ib3_dwords == 0)
      return;

   tu_emit_cache_flush<CHIP>(cmd);
   struct tu_cs *cs = &cmd->draw_cs;

   tu6_indirect_draw_quirk<CHIP>(cmd, false);
   tu6_emit_empty_vs_params<CHIP>(cmd);

   if (cmd->device->physical_device->info->props.indirect_draw_wfm_quirk)
      draw_wfm(cmd);

   if (dst_off && !has_ies)
      tu6_emit_vs_params<CHIP>(cmd, cs, 0, 0, 0, 0, true);

   tu6_draw_common<CHIP>(cmd, cs, indexed, 0);

   if (has_ies) {
      if (update_global_bindless) {
         /* Update runtime descriptor set IOVAs in global_bo so IB3 IES
          * pipelines (preprocessed with isPreprocessed = VK_TRUE) reading
          * bindless_base_addrs_ubo see currently bound descriptor sets.
          */
         const uint32_t *set_words = reinterpret_cast<const uint32_t *>(
            cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS].set_iova);
         tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + MAX_SETS * 2);
         tu_cs_emit_qw(cs, global_iova(cmd, dgc_bindless_addrs[0]));
         tu_cs_emit_array(cs, set_words, MAX_SETS * 2);

         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         tu_cs_emit_pkt7(cs, CP_WAIT_FOR_IDLE, 0);
         tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
         tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
      }

      /* Flush full push constant buffer so any IES pipeline with a larger range
       * than the initially bound pipeline gets all current static push constants.
       */
      if (CHIP >= A7XX && cmd->device->compiler->options.shared_push_consts) {
         uint32_t reg_base = (CHIP >= A8XX)
            ? REG_A8XX_SP_SHARED_CONSTANT_GFX(0)
            : REG_A7XX_SP_SHARED_CONSTANT_GFX(0);
         tu_cs_emit_pkt4(cs, reg_base, MAX_PUSH_CONSTANTS_SIZE / 4);
         tu_cs_emit_array(cs, cmd->push_constants, MAX_PUSH_CONSTANTS_SIZE / 4);
      }
   }

   bool disable_vb = has_vb;
   bool disable_vb_stride = has_vb || has_ies;
   bool disable_const = has_pc || has_ies;
   bool disable_vs_params = has_ies;

   /* Re-emit initial static state before disabling the corresponding draw-state
    * groups so unmodified VBs, strides, or push constants stay active across IB3.
    */
   if (disable_vb && cmd->state.vertex_buffers.size)
      tu_cs_emit_state_ib(cs, cmd->state.vertex_buffers);
   if (disable_vb_stride && cmd->state.dynamic_state[TU_DYNAMIC_STATE_VB_STRIDE].size)
      tu_cs_emit_state_ib(cs, cmd->state.dynamic_state[TU_DYNAMIC_STATE_VB_STRIDE]);
   if (disable_const && cmd->state.shader_const.size)
      tu_cs_emit_state_ib(cs, cmd->state.shader_const);

   uint32_t dis_cnt = (disable_vb ? 1 : 0) + (disable_vb_stride ? 1 : 0) +
                      (disable_const ? 1 : 0) + (disable_vs_params ? 1 : 0);
   if (dis_cnt > 0) {
      tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3 * dis_cnt);
      if (disable_vb)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VB, {});
      if (disable_vb_stride)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DYNAMIC + TU_DYNAMIC_STATE_VB_STRIDE, {});
      if (disable_const)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_CONST, {});
      if (disable_vs_params)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_PARAMS, {});
   }

   tu_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
   tu_cs_emit_qw(cs, ib3_iova);
   tu_cs_emit(cs, ib3_dwords);

   if (disable_vb)
      cmd->state.dirty |= TU_CMD_DIRTY_VERTEX_BUFFERS;
   if (disable_vb_stride)
      BITSET_SET(cmd->vk.dynamic_graphics_state.dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES);
   if (disable_const)
      cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;
   if (disable_vs_params) {
      cmd->state.dirty |= TU_CMD_DIRTY_VS_PARAMS;
      cmd->state.last_vs_params.empty = true;
   }
   if (has_ies)
      cmd->state.dirty |= TU_CMD_DIRTY_PROGRAM | TU_CMD_DIRTY_DRAW_STATE |
                          TU_CMD_DIRTY_TESS_PARAMS | TU_CMD_DIRTY_TCS | TU_CMD_DIRTY_TES;
   cmd->state.index_size = 0xff;
   BITSET_SET(cmd->vk.dynamic_graphics_state.dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   BITSET_SET(cmd->vk.dynamic_graphics_state.dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_INDEX);

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_dgc_emit_gfx_execute);

template <chip CHIP>
void
tu_dgc_emit_cs_execute(struct tu_cmd_buffer *cmd,
                       bool has_ies,
                       bool has_pc,
                       bool update_global_bindless,
                       uint64_t ib3_iova,
                       uint32_t ib3_dwords,
                       uint32_t *out_ndrange0,
                       uint32_t *out_wge_cntl,
                       uint32_t *out_ndrange7,
                       int32_t *out_driver_params_ubo_idx)
{
   if constexpr (CHIP < A7XX) {
      return;
   } else {
      struct tu_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
      if (shader && shader->variant) {
         const struct ir3_shader_variant *v = shader->variant;
         const uint16_t *local_size = v->local_size;
         if (out_ndrange0) {
            *out_ndrange0 =
               SP_CS_NDRANGE_0(CHIP, .kerneldim = 3,
                               .localsizex = local_size[0] - 1,
                               .localsizey = local_size[1] - 1,
                               .localsizez = local_size[2] - 1).value;
         }
         if (out_wge_cntl)
            *out_wge_cntl = tu_cs_wge_cntl<CHIP>(cmd->device, v, NULL).value;
         if (out_ndrange7) {
            *out_ndrange7 =
               SP_CS_NDRANGE_7(CHIP, .localsizex = local_size[0] - 1,
                               .localsizey = local_size[1] - 1,
                               .localsizez = local_size[2] - 1).value;
         }
         if (out_driver_params_ubo_idx)
            *out_driver_params_ubo_idx = ir3_const_state(v)->driver_params_ubo.idx;
      } else {
         if (out_driver_params_ubo_idx)
            *out_driver_params_ubo_idx = -1;
      }

      if (ib3_iova == 0 || ib3_dwords == 0)
         return;

      struct tu_cs *cs = &cmd->cs;
      tu_emit_cache_flush<CHIP>(cmd);

      if (shader && shader->variant && !has_ies) {
         tu_cs_emit_state_ib(cs, shader->state);
      }

      /* Emit baseline static push consts & compute descriptors */
      if (shader && shader->variant) {
         tu_cs_emit_state_ib(cs, tu_emit_consts<CHIP>(cmd, true));
         if (cmd->state.dirty & TU_CMD_DIRTY_COMPUTE_DESC_SETS) {
            tu6_emit_descriptor_sets<CHIP>(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
            tu_cs_emit_state_ib(cs, cmd->state.compute_load_state);
         }
         cmd->state.dirty &= ~TU_CMD_DIRTY_COMPUTE_DESC_SETS;
         cmd->state.dirty |= TU_CMD_DIRTY_RT_DESC_SETS;
      } else {
         /* Even if bound compute shader isn't used (e.g., IES only), flush
          * current compute descriptors and shared push constants.
          */
         tu6_emit_descriptor_sets<CHIP>(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
         tu_cs_emit_state_ib(cs, cmd->state.compute_load_state);
         cmd->state.dirty &= ~TU_CMD_DIRTY_COMPUTE_DESC_SETS;
         cmd->state.dirty |= TU_CMD_DIRTY_RT_DESC_SETS;
      }

      if (has_ies) {
         if (update_global_bindless) {
            const uint32_t *set_words = reinterpret_cast<const uint32_t *>(
               cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].set_iova);
            tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + MAX_SETS * 2);
            tu_cs_emit_qw(cs, global_iova(cmd, dgc_bindless_addrs[1]));
            tu_cs_emit_array(cs, set_words, MAX_SETS * 2);

            tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
            tu_cs_emit_pkt7(cs, CP_WAIT_FOR_IDLE, 0);
            tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
            tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
         }

         if (cmd->device->compiler->options.shared_push_consts) {
            uint32_t reg_base = (CHIP >= A8XX)
               ? REG_A8XX_SP_SHARED_CONSTANT_GFX(0)
               : REG_A7XX_SP_SHARED_CONSTANT_GFX(0);
            tu_cs_emit_pkt4(cs, reg_base, MAX_PUSH_CONSTANTS_SIZE / 4);
            tu_cs_emit_array(cs, cmd->push_constants, MAX_PUSH_CONSTANTS_SIZE / 4);
         }
      }

      tu_set_render_mode<CHIP>(cs, {RM6_COMPUTE});

      if (cmd->state.predication_active) {
         if (!cmd->state.predication_inverted) {
            struct tu_cs_memory zero_mem;
            if (tu_cs_alloc(&cmd->sub_cs, 1, 1, &zero_mem) == VK_SUCCESS) {
               *reinterpret_cast<uint32_t *>(zero_mem.map) = 0u;
               tu_cs_reserve(cs, 12);
               tu_cs_emit_pkt7(cs, CP_COND_EXEC, 6);
               tu_cs_emit_qw(cs, global_iova(cmd, predicate));
               tu_cs_emit_qw(cs, zero_mem.iova);
               tu_cs_emit(cs, 1u);
               tu_cs_emit(cs, 4u);
               tu_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
               tu_cs_emit_qw(cs, ib3_iova);
               tu_cs_emit(cs, ib3_dwords);
            }
         } else {
            const uint32_t scratch_reg = CP_SCRATCH_PIPE_REG(CHIP, 0, 0).reg;
            tu_cs_reserve(cs, 14);
            tu_cs_emit_pkt7(cs, CP_MEM_TO_REG, 3);
            tu_cs_emit(cs, CP_MEM_TO_REG_0_REG(scratch_reg) |
                           CP_MEM_TO_REG_0_CNT(1));
            tu_cs_emit_qw(cs, global_iova(cmd, predicate));
            tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
            tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 3);
            tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(REG_COMPARE_IMM) |
                           CP_COND_REG_EXEC_0_REG0(scratch_reg));
            tu_cs_emit(cs, 0u);
            tu_cs_emit(cs, 4u);
            tu_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
            tu_cs_emit_qw(cs, ib3_iova);
            tu_cs_emit(cs, ib3_dwords);
         }
      } else {
         tu_cs_emit_pkt7(cs, CP_INDIRECT_BUFFER, 3);
         tu_cs_emit_qw(cs, ib3_iova);
         tu_cs_emit(cs, ib3_dwords);
      }

      if (has_ies && shader && shader->variant) {
         tu_cs_emit_state_ib(cs, shader->state);
      }
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   }
}
TU_GENX(tu_dgc_emit_cs_execute);

template <chip CHIP>
void
tu_dgc_emit_mesh_execute(struct tu_cmd_buffer *cmd,
                         const struct tu_dgc_mesh_exec_pipe *pipes,
                         uint32_t num_pipes,
                         bool has_ies,
                         uint64_t preprocess_addr,
                         uint32_t exec_slot_offset_bytes,
                         uint64_t exec_scratch_iova,
                         uint32_t exec_slot_stride,
                         uint32_t exec_pc_off,
                         uint32_t total_max_draws,
                         bool need_per_draw_tmpl,
                         bool per_seq_pc)
{
   if constexpr (CHIP < A8XX) {
      return;
   } else {
      if (preprocess_addr == 0 || total_max_draws == 0 || num_pipes == 0)
         return;

      struct tu_cs_memory zero_mem;
      if (tu_cs_alloc(&cmd->sub_cs, 1, 1, &zero_mem) != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      *reinterpret_cast<uint32_t *>(zero_mem.map) = 0u;

      const struct tu_program_state *saved_prog = cmd->state.program;
      struct tu_shader *saved_shaders[MESA_SHADER_MESH + 1];
      for (unsigned s = 0; s <= MESA_SHADER_MESH; s++)
         saved_shaders[s] = cmd->state.shaders[s];

      /* Ensure draw_common + initial mesh draw states have a valid mesh program/shaders */
      if (!cmd->state.program || (!has_ies && pipes[0].prog)) {
         cmd->state.program = pipes[0].prog;
         cmd->state.shaders[MESA_SHADER_TASK] = pipes[0].ts;
         cmd->state.shaders[MESA_SHADER_MESH] = pipes[0].ms;
         cmd->state.shaders[MESA_SHADER_FRAGMENT] = pipes[0].fs;
         cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS | TU_CMD_DIRTY_PROGRAM;
      }

      struct tu_cs *cs = &cmd->draw_cs;
      tu6_draw_common<CHIP>(cmd, cs, false, 0);
      tu_apply_mesh_draw_states(cmd, cs);

      /* Precompute per-IES pipeline FS consts IB (bindless_base_addrs_ubo, inline_ubo,
       * per-stage PC, shared PC) using the live bound graphics descriptors.
       */
      struct tu_draw_state *ies_fs_consts = NULL;
      if (has_ies) {
         ies_fs_consts = static_cast<struct tu_draw_state *>(
            calloc(num_pipes, sizeof(*ies_fs_consts)));
         if (!ies_fs_consts) {
            cmd->state.program = saved_prog;
            for (unsigned s = 0; s <= MESA_SHADER_MESH; s++)
               cmd->state.shaders[s] = saved_shaders[s];
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         for (uint32_t p = 0; p < num_pipes; p++) {
            cmd->state.program = pipes[p].prog;
            for (unsigned s = MESA_SHADER_VERTEX; s < MESA_SHADER_FRAGMENT; s++)
               cmd->state.shaders[s] = NULL;
            cmd->state.shaders[MESA_SHADER_FRAGMENT] = pipes[p].fs;
            ies_fs_consts[p] = tu_emit_consts<CHIP>(cmd, false);
         }
      }

      cmd->state.program = saved_prog;
      for (unsigned s = 0; s <= MESA_SHADER_MESH; s++)
         cmd->state.shaders[s] = saved_shaders[s];

      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_IDLE, 0);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

      auto emit_aqe_pkt = [&](const struct tu_dgc_mesh_template_info &tmpl,
                              uint64_t slot_va,
                              uint64_t desc_va) {
         for (uint32_t k = 0; k < tmpl.aqe_pkt_dw; k++) {
            uint32_t w = tmpl.aqe_pkt[k];
            if (k == tmpl.aqe_ind_lo_dw)
               w = static_cast<uint32_t>(slot_va);
            else if (k == tmpl.aqe_ind_lo_dw + 1)
               w = static_cast<uint32_t>(slot_va >> 32);
            else if (k == tmpl.aqe_desc_lo_dw)
               w = static_cast<uint32_t>(desc_va);
            else if (k == tmpl.aqe_desc_lo_dw + 1)
               w = static_cast<uint32_t>(desc_va >> 32);
            tu_cs_emit(cs, w);
         }
      };

      auto emit_fs_pc_update = [&](const struct tu_program_state *prog, uint64_t exec_pc_va) {
         if (!per_seq_pc || !prog)
            return;
         if (prog->shared_consts.type == IR3_PUSH_CONSTS_SHARED_PREAMBLE &&
             prog->shared_consts.dwords > 0) {
            uint32_t reg_base =
               SP_SHARED_CONSTANT_GFX_REG(CHIP, prog->shared_consts.lo_dwords).reg;
            tu_cs_emit_pkt7(cs, CP_MEM_TO_REG, 3);
            tu_cs_emit(cs, CP_MEM_TO_REG_0_REG(reg_base) |
                           CP_MEM_TO_REG_0_CNT(prog->shared_consts.dwords));
            tu_cs_emit_qw(cs, exec_pc_va + prog->shared_consts.lo_dwords * 4u);
            tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
         }
      };

      const uint32_t scratch_reg = CP_SCRATCH_PIPE_REG(CHIP, 0, 0).reg;

      for (uint32_t d = 0; d < total_max_draws; d++) {
         uint64_t slot_va = preprocess_addr + exec_slot_offset_bytes + static_cast<uint64_t>(d) * 16u;
         uint64_t active_va = slot_va + 12u;
         uint64_t draw_scratch_va = exec_scratch_iova + static_cast<uint64_t>(d) * exec_slot_stride;
         uint64_t draw_pc_va = draw_scratch_va + exec_pc_off;

         if (!has_ies) {
            const struct tu_dgc_mesh_exec_pipe &ep = pipes[0];
            uint64_t desc_va = need_per_draw_tmpl
               ? (draw_scratch_va + ep.tmpl.desc_rel_off_bytes)
               : (ep.static_tmpl_iova + ep.tmpl.desc_rel_off_bytes);

            tu_cs_reserve(cs, 16u + ep.tmpl.aqe_pkt_dw);
            tu_cs_emit_pkt7(cs, CP_COND_EXEC, 6);
            tu_cs_emit_qw(cs, active_va);
            tu_cs_emit_qw(cs, zero_mem.iova);
            tu_cs_emit(cs, 1u);
            uint32_t *dwords_ptr = cs->cur;
            tu_cs_emit(cs, 0);
            uint32_t *body_start = cs->cur;

            emit_fs_pc_update(ep.prog, draw_pc_va);
            emit_aqe_pkt(ep.tmpl, slot_va, desc_va);

            *dwords_ptr = static_cast<uint32_t>(cs->cur - body_start);
         } else {
            /* Load exec_key (0 if inactive, p+1 if active with IES pipeline p) */
            tu_cs_reserve(cs, 8);
            tu_cs_emit_pkt7(cs, CP_MEM_TO_REG, 3);
            tu_cs_emit(cs, CP_MEM_TO_REG_0_REG(scratch_reg) |
                           CP_MEM_TO_REG_0_CNT(1));
            tu_cs_emit_qw(cs, active_va);
            tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

            for (uint32_t p = 0; p < num_pipes; p++) {
               const struct tu_dgc_mesh_exec_pipe &ep = pipes[p];
               uint64_t desc_va = need_per_draw_tmpl
                  ? (draw_scratch_va + ep.tmpl.desc_rel_off_bytes)
                  : (ep.static_tmpl_iova + ep.tmpl.desc_rel_off_bytes);

               uint32_t dyn_cnt = ep.gp ? util_bitcount(ep.gp->base.set_state_mask) : 0;
               uint32_t est_dw = 12u + 24u + dyn_cnt * 4u + 6u + ep.tmpl.aqe_pkt_dw + 4u;
               tu_cs_reserve(cs, est_dw);

               tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 3);
               tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(REG_COMPARE_IMM) |
                              CP_COND_REG_EXEC_0_REG0(scratch_reg));
               tu_cs_emit(cs, p + 1u);
               uint32_t *dwords_ptr = cs->cur;
               tu_cs_emit(cs, 0);
               uint32_t *body_start = cs->cur;

               if (ep.prog) {
                  tu_cs_emit_state_ib(cs, ep.prog->config_state);
                  tu_cs_emit_state_ib(cs, ep.prog->fs_state);
                  tu_cs_emit_state_ib(cs, ep.prog->vpc_state);
               }
               if (ep.gp) {
                  tu_cs_emit_state_ib(cs, ep.gp->base.prim_order.state_gmem);
                  u_foreach_bit(i, ep.gp->base.set_state_mask) {
                     if (i == TU_DYNAMIC_STATE_VERTEX_INPUT ||
                         i == TU_DYNAMIC_STATE_VB_STRIDE ||
                         i == TU_DYNAMIC_STATE_PATCH_CONTROL_POINTS)
                        continue;
                     tu_cs_emit_state_ib(cs, ep.gp->base.dynamic_state[i]);
                  }
               }
               tu_cs_emit_state_ib(cs, ies_fs_consts[p]);
               emit_fs_pc_update(ep.prog, draw_pc_va);
               emit_aqe_pkt(ep.tmpl, slot_va, desc_va);

               /* Clear scratch_reg so subsequent pipeline checks cannot match */
               tu_cs_emit_pkt4(cs, scratch_reg, 1);
               tu_cs_emit(cs, 0u);

               *dwords_ptr = static_cast<uint32_t>(cs->cur - body_start);
            }
         }
      }

      free(ies_fs_consts);
      cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS | TU_CMD_DIRTY_PROGRAM | TU_CMD_DIRTY_DRAW_STATE;
      trace_end_draw(&cmd->rp_trace, cs);
   }
}
TU_GENX(tu_dgc_emit_mesh_execute);

template <chip CHIP>
VkResult
tu_dgc_capture_mesh_template(struct tu_cmd_buffer *cmd,
                             const struct tu_program_state *prog,
                             struct tu_shader *ts,
                             struct tu_shader *ms,
                             struct tu_shader *fs,
                             const uint32_t *push_constants,
                             bool per_seq_pc,
                             bool need_draw_id_patch,
                             struct tu_dgc_mesh_template_info *out)
{
   memset(out, 0, sizeof(*out));
   if constexpr (CHIP < A8XX) {
      return VK_ERROR_FEATURE_NOT_PRESENT;
   } else {
      struct tu_device *dev = cmd->device;
      const struct tu_program_state *saved_prog = cmd->state.program;
      struct tu_shader *saved_ts = cmd->state.shaders[MESA_SHADER_TASK];
      struct tu_shader *saved_ms = cmd->state.shaders[MESA_SHADER_MESH];
      struct tu_shader *saved_fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
      uint32_t saved_pc[MAX_PUSH_CONSTANTS_SIZE / 4];
      memcpy(saved_pc, cmd->push_constants, sizeof(saved_pc));
      struct tu_cs saved_sub_cs = cmd->sub_cs;

      if (prog)
         cmd->state.program = prog;
      cmd->state.shaders[MESA_SHADER_TASK] = ts;
      cmd->state.shaders[MESA_SHADER_MESH] = ms;
      cmd->state.shaders[MESA_SHADER_FRAGMENT] = fs;

      const uint64_t magic1 = 0x123456789abcde00ull;
      const uint64_t magic2 = 0xfedcba9876543200ull;
      const uint32_t did_a = need_draw_id_patch ? 0x1a2b3c4du : 0u;
      const uint32_t did_b = need_draw_id_patch ? 0x5e6f7081u : 0u;

      struct tu_cs sub_a, sub_b, pkt_a, pkt_b;
      tu_cs_init(&sub_a, dev, TU_CS_MODE_SUB_STREAM, 4096, "dgc_mesh_a");
      tu_cs_init(&sub_b, dev, TU_CS_MODE_SUB_STREAM, 4096, "dgc_mesh_b");
      tu_cs_init(&pkt_a, dev, TU_CS_MODE_GROW, 64, "dgc_pkt_a");
      tu_cs_init(&pkt_b, dev, TU_CS_MODE_GROW, 64, "dgc_pkt_b");

      for (uint32_t i = 0; i < MAX_PUSH_CONSTANTS_SIZE / 4; i++)
         cmd->push_constants[i] = per_seq_pc ? (0x4a5c0000u | i) : push_constants[i];
      cmd->sub_cs = sub_a;
      tu_cs_begin(&pkt_a);
      tu_emit_mesh_aqe_dispatch<CHIP>(cmd, &pkt_a, did_a, 0, false, true,
                                      magic1, 0, 0, 0);
      tu_cs_end(&pkt_a);
      sub_a = cmd->sub_cs;

      for (uint32_t i = 0; i < MAX_PUSH_CONSTANTS_SIZE / 4; i++)
         cmd->push_constants[i] = per_seq_pc ? (0x5b6d0000u | i) : push_constants[i];
      cmd->sub_cs = sub_b;
      tu_cs_begin(&pkt_b);
      tu_emit_mesh_aqe_dispatch<CHIP>(cmd, &pkt_b, did_b, 0, false, true,
                                      magic2, 0, 0, 0);
      tu_cs_end(&pkt_b);
      sub_b = cmd->sub_cs;

      /* Restore command buffer state */
      cmd->sub_cs = saved_sub_cs;
      memcpy(cmd->push_constants, saved_pc, sizeof(saved_pc));
      cmd->state.program = saved_prog;
      cmd->state.shaders[MESA_SHADER_TASK] = saved_ts;
      cmd->state.shaders[MESA_SHADER_MESH] = saved_ms;
      cmd->state.shaders[MESA_SHADER_FRAGMENT] = saved_fs;

      const struct tu_cs_entry *ea = pkt_a.entry_count ? &pkt_a.entries[0] : NULL;
      const struct tu_cs_entry *eb = pkt_b.entry_count ? &pkt_b.entries[0] : NULL;
      if (!ea || !eb || sub_a.read_only.bo_count != 1 || sub_b.read_only.bo_count != 1) {
         tu_cs_finish(&pkt_a);
         tu_cs_finish(&pkt_b);
         tu_cs_finish(&sub_a);
         tu_cs_finish(&sub_b);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }

      uint32_t pkt_dw = ea->size / 4;
      if (pkt_dw > ARRAY_SIZE(out->aqe_pkt)) {
         tu_cs_finish(&pkt_a);
         tu_cs_finish(&pkt_b);
         tu_cs_finish(&sub_a);
         tu_cs_finish(&sub_b);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
      out->aqe_pkt_dw = pkt_dw;
      const uint32_t *pa = reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(ea->bo->map) + ea->offset);
      const uint32_t *pb = reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(eb->bo->map) + eb->offset);
      memcpy(out->aqe_pkt, pa, pkt_dw * 4);

      struct tu_bo *bo_a = sub_a.read_only.bos[0];
      struct tu_bo *bo_b = sub_b.read_only.bos[0];
      uint64_t bo_iova_a = bo_a->iova;
      uint64_t bo_iova_b = bo_b->iova;
      uint32_t used_a = sub_a.cur - static_cast<uint32_t *>(bo_a->map);
      uint32_t used_bytes = align(used_a * 4, 64);

      out->template_bytes = used_bytes;
      out->template_cpu_copy = malloc(used_bytes);
      if (!out->template_cpu_copy) {
         tu_cs_finish(&pkt_a);
         tu_cs_finish(&pkt_b);
         tu_cs_finish(&sub_a);
         tu_cs_finish(&sub_b);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      memcpy(out->template_cpu_copy, bo_a->map, used_a * 4);
      if (used_bytes > used_a * 4)
         memset(static_cast<uint8_t *>(out->template_cpu_copy) + used_a * 4, 0, used_bytes - used_a * 4);

      const uint32_t *words_a = static_cast<const uint32_t *>(bo_a->map);
      const uint32_t *words_b = static_cast<const uint32_t *>(bo_b->map);
      uint32_t *dst_w = static_cast<uint32_t *>(out->template_cpu_copy);

      /* Identify AQE packet descriptor & indirect address dwords */
      for (uint32_t k = 1; k + 1 < pkt_dw; k++) {
         uint64_t qa = pa[k] | (static_cast<uint64_t>(pa[k + 1]) << 32);
         uint64_t qb = pb[k] | (static_cast<uint64_t>(pb[k + 1]) << 32);
         if (qa >= bo_iova_a && qa < bo_iova_a + used_bytes &&
             qb >= bo_iova_b && qb < bo_iova_b + used_bytes &&
             (qa - bo_iova_a) == (qb - bo_iova_b)) {
            out->aqe_desc_lo_dw = k;
            out->desc_rel_off_bytes = static_cast<uint32_t>(qa - bo_iova_a);
         }
         if (qa == magic1 && qb == magic2) {
            out->aqe_ind_lo_dw = k;
         }
      }

      /* Identify ALL internal template pointers across desc_mem, tib, and mib
       * (including 49-bit UBO addresses with A6XX_UBO_1_SIZE packed in bits [17:31]
       * of the hi dword such as driver_params_ubo and bindless_base_addrs_ubo).
       */
      const uint32_t hi_mask = A6XX_UBO_1_SIZE__MASK;
      const uint64_t va_mask = 0xffffffffull | (static_cast<uint64_t>(~hi_mask) << 32);
      for (uint32_t k = 0; k + 1 < used_a; k++) {
         uint32_t hi_a = words_a[k + 1] & hi_mask;
         uint32_t hi_b = words_b[k + 1] & hi_mask;
         if (hi_a != hi_b)
            continue;
         uint64_t qa = (words_a[k] | (static_cast<uint64_t>(words_a[k + 1]) << 32)) & va_mask;
         uint64_t qb = (words_b[k] | (static_cast<uint64_t>(words_b[k + 1]) << 32)) & va_mask;
         if (qa >= bo_iova_a && qa < bo_iova_a + used_bytes &&
             qb >= bo_iova_b && qb < bo_iova_b + used_bytes &&
             (qa - bo_iova_a) == (qb - bo_iova_b)) {
            if (out->reloc_count < ARRAY_SIZE(out->relocs)) {
               out->relocs[out->reloc_count++] = {
                  .dw_off = k,
                  .rel_bytes = static_cast<uint32_t>(qa - bo_iova_a),
                  .hi_bits = hi_a,
                  ._pad = 0,
               };
            }
            k++;
         }
      }

      /* Identify gl_DrawID (driver_params_cs.work_dim) dwords inside dp_mem */
      if (need_draw_id_patch) {
         for (uint32_t i = 0; i < used_a; i++) {
            if (words_a[i] == did_a && words_b[i] == did_b) {
               if (out->draw_id_count < ARRAY_SIZE(out->draw_id_dw))
                  out->draw_id_dw[out->draw_id_count++] = i;
               dst_w[i] = 0u;
            }
         }
      }

      /* Identify push constant dwords inside tib/mib via sentinel XOR diff and
       * overwrite template with initial push_constants
       */
      if (per_seq_pc) {
         for (uint32_t i = 0; i < used_a; i++) {
            if ((words_a[i] ^ words_b[i]) == (0x4a5c0000u ^ 0x5b6d0000u) &&
                (words_a[i] & 0xffff0000u) == 0x4a5c0000u) {
               uint32_t pc_idx = words_a[i] & 0xffffu;
               if (pc_idx < MAX_PUSH_CONSTANTS_SIZE / 4 && out->pc_patch_count < ARRAY_SIZE(out->pc_patch_ib_dw)) {
                  out->pc_patch_ib_dw[out->pc_patch_count] = i;
                  out->pc_patch_idx[out->pc_patch_count] = pc_idx;
                  out->pc_patch_count++;
                  dst_w[i] = push_constants[pc_idx];
               }
            }
         }
      }

      tu_cs_finish(&pkt_a);
      tu_cs_finish(&pkt_b);
      tu_cs_finish(&sub_a);
      tu_cs_finish(&sub_b);
      return VK_SUCCESS;
   }
}
TU_GENX(tu_dgc_capture_mesh_template);

void
tu_dgc_free_mesh_template(struct tu_dgc_mesh_template_info *info)
{
   free(info->template_cpu_copy);
   info->template_cpu_copy = NULL;
}

uint32_t
tu_dgc_pipeline_initiator_base(struct tu_graphics_pipeline *gp,
                               bool *is_dynamic_pt)
{
   uint32_t initiator = CP_DRAW_INDX_OFFSET_0_VIS_CULL(USE_VISIBILITY);

   bool dyn_pt = !BITSET_TEST(gp->base.static_state_mask,
                              MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) &&
                 !BITSET_TEST(gp->dynamic_state.set,
                              MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   enum pc_di_primtype pt = DI_PT_TRILIST;
   if (!dyn_pt) {
      pt = tu6_primtype(static_cast<VkPrimitiveTopology>(gp->dynamic_state.ia.primitive_topology));
      if (pt == DI_PT_PATCHES0) {
         if (BITSET_TEST(gp->base.static_state_mask,
                         MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS) ||
             BITSET_TEST(gp->dynamic_state.set,
                         MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS)) {
            pt = static_cast<enum pc_di_primtype>(pt + gp->dynamic_state.ts.patch_control_points);
         } else {
            dyn_pt = true;
         }
      }
      if (!dyn_pt)
         initiator |= CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(pt);
   }

   if (gp->base.shaders[MESA_SHADER_GEOMETRY] &&
       gp->base.shaders[MESA_SHADER_GEOMETRY]->variant)
      initiator |= CP_DRAW_INDX_OFFSET_0_GS_ENABLE;

   const struct tu_shader *tes = gp->base.shaders[MESA_SHADER_TESS_EVAL];
   if (tes && tes->variant) {
      switch (tes->variant->key.tessellation) {
      case IR3_TESS_TRIANGLES:
         initiator |= CP_DRAW_INDX_OFFSET_0_PATCH_TYPE(TESS_TRIANGLES) |
                      CP_DRAW_INDX_OFFSET_0_TESS_ENABLE;
         break;
      case IR3_TESS_ISOLINES:
         initiator |= CP_DRAW_INDX_OFFSET_0_PATCH_TYPE(TESS_ISOLINES) |
                      CP_DRAW_INDX_OFFSET_0_TESS_ENABLE;
         break;
      case IR3_TESS_QUADS:
         initiator |= CP_DRAW_INDX_OFFSET_0_PATCH_TYPE(TESS_QUADS) |
                      CP_DRAW_INDX_OFFSET_0_TESS_ENABLE;
         break;
      }
   }

   if (is_dynamic_pt)
      *is_dynamic_pt = dyn_pt;
   return initiator;
}

template <chip CHIP>
void
tu_dgc_fill_tess_info(struct tu_graphics_pipeline *gp,
                      uint32_t *out_has_tess,
                      uint32_t *out_ds_param_ul,
                      uint32_t *out_ds_param_ll,
                      uint32_t *out_domain_origin_static,
                      uint32_t *out_subdraw_patches,
                      uint32_t *out_static_patch_cp)
{
   *out_has_tess = 0;
   *out_ds_param_ul = 0;
   *out_ds_param_ll = 0;
   *out_domain_origin_static = 0;
   *out_subdraw_patches = 0;
   *out_static_patch_cp = 0;

   const struct tu_shader *tcs = gp->base.shaders[MESA_SHADER_TESS_CTRL];
   const struct tu_shader *tes = gp->base.shaders[MESA_SHADER_TESS_EVAL];
   if (!tes || !tes->variant)
      return;

   *out_has_tess = 1u;
   *out_ds_param_ul = PC_DS_PARAM(CHIP,
      .spacing = tes->tes.tess_spacing,
      .output = tes->tes.tess_output_upper_left).value;
   *out_ds_param_ll = PC_DS_PARAM(CHIP,
      .spacing = tes->tes.tess_spacing,
      .output = tes->tes.tess_output_lower_left).value;

   if (BITSET_TEST(gp->base.static_state_mask, MESA_VK_DYNAMIC_TS_DOMAIN_ORIGIN) ||
       BITSET_TEST(gp->dynamic_state.set, MESA_VK_DYNAMIC_TS_DOMAIN_ORIGIN)) {
      *out_domain_origin_static =
         (static_cast<VkTessellationDomainOrigin>(gp->dynamic_state.ts.domain_origin) ==
          VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT) ? 1u : 2u;
   }

   if (tcs && tcs->variant && tcs->variant->output_size != 0) {
      uint32_t patches = MIN2(
         TU_TESS<CHIP>::FACTOR_SIZE /
            ir3_tess_factor_stride(tes->variant->key.tessellation),
         TU_TESS<CHIP>::PARAM_SIZE / (tcs->variant->output_size * 4));
      if (CHIP >= A8XX)
         patches /= 2;
      *out_subdraw_patches = patches;
   }

   if (BITSET_TEST(gp->base.static_state_mask, MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS) ||
       BITSET_TEST(gp->dynamic_state.set, MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS)) {
      *out_static_patch_cp = gp->dynamic_state.ts.patch_control_points;
   }
}
TU_GENX(tu_dgc_fill_tess_info);

uint32_t
tu_dgc_vs_params_dst_off(const struct tu_shader *vs)
{
   if (!vs || !vs->variant)
      return 0;
   const struct ir3_shader_variant *v = vs->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   if (!ir3_const_can_upload(&const_state->allocs, IR3_CONST_ALLOC_DRIVER_PARAMS, v->constlen))
      return 0;
   return const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
}

template <chip CHIP>
uint32_t
tu_dgc_cs_wge_cntl_val(const struct tu_device *dev,
                       const struct ir3_shader_variant *v)
{
   if constexpr (CHIP < A7XX)
      return 0;
   else
      return tu_cs_wge_cntl<CHIP>(dev, v, NULL).value;
}
TU_GENX(tu_dgc_cs_wge_cntl_val);
