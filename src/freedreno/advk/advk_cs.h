/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ADVK A7xx/A8xx PM4 Command Stream Builder.
 */

#ifndef ADVK_CS_H_
#define ADVK_CS_H_

#include <assert.h>
#include <stdint.h>
#include <string.h>

#include "common/freedreno_pm4.h"

struct advk_device;
struct advk_bo;

struct advk_reg_pair {
   uint32_t reg;
   uint64_t value;
   bool is_address;
};

#define fd_reg_pair advk_reg_pair

#include "common/fd6_hw.h"
#include "a6xx-pack.xml.h"
#include "adreno-pm4-pack.xml.h"

struct advk_cs_entry {
   struct advk_bo *bo;
   uint32_t offset;
   uint32_t size; /* bytes */
};

struct advk_cs_alloc {
   uint32_t *map;
   uint64_t iova;
};

struct advk_cs {
   struct advk_device *device;
   struct advk_bo **bos;
   uint32_t bo_count;
   uint32_t bo_capacity;

   struct advk_cs_entry *entries;
   uint32_t entry_count;
   uint32_t entry_capacity;

   uint32_t *start;
   uint32_t *cur;
   uint32_t *end;
   struct advk_bo *cur_bo;
   uint32_t cur_bo_idx;
   uint32_t cur_bo_offset;
   uint32_t chunk_size;
   VkResult status;
};

void advk_cs_init(struct advk_cs *cs, struct advk_device *dev, uint32_t chunk_size);
void advk_cs_reset(struct advk_cs *cs);
void advk_cs_finish(struct advk_cs *cs);
VkResult advk_cs_reserve_space(struct advk_cs *cs, uint32_t dwords);
void advk_cs_end_entry(struct advk_cs *cs);
void advk_cs_append_entry(struct advk_cs *cs, const struct advk_cs_entry *ent);
VkResult advk_cs_alloc_data(struct advk_cs *cs,
                            uint32_t dwords,
                            uint32_t align_dwords,
                            struct advk_cs_alloc *out);

static inline bool
advk_cs_ensure(struct advk_cs *cs, uint32_t dwords)
{
   if (unlikely(!cs->cur || (uint32_t)(cs->end - cs->cur) < dwords)) {
      if (advk_cs_reserve_space(cs, dwords) != VK_SUCCESS)
         return false;
   }
   return true;
}

static inline void
advk_cs_emit(struct advk_cs *cs, uint32_t v)
{
   *cs->cur++ = v;
}

static inline void
advk_cs_emit_qw(struct advk_cs *cs, uint64_t v)
{
   *cs->cur++ = (uint32_t)v;
   *cs->cur++ = (uint32_t)(v >> 32);
}

static inline void
advk_cs_emit_array(struct advk_cs *cs, const uint32_t *data, uint32_t dwords)
{
   memcpy(cs->cur, data, dwords * sizeof(uint32_t));
   cs->cur += dwords;
}

static inline void
advk_cs_emit_pkt4(struct advk_cs *cs, uint32_t reg, uint32_t count)
{
   if (!advk_cs_ensure(cs, 1 + count))
      return;
   advk_cs_emit(cs, pm4_pkt4_hdr(reg, count));
}

static inline void
advk_cs_emit_pkt7(struct advk_cs *cs, uint8_t opcode, uint32_t count)
{
   if (!advk_cs_ensure(cs, 1 + count))
      return;
   advk_cs_emit(cs, pm4_pkt7_hdr(opcode, count));
}

static inline void
advk_cs_emit_write_reg(struct advk_cs *cs, uint32_t reg, uint32_t val)
{
   advk_cs_emit_pkt4(cs, reg, 1);
   advk_cs_emit(cs, val);
}

static inline void
advk_cs_emit_reg(struct advk_cs *cs, struct advk_reg_pair pair)
{
   if (pair.reg == 0)
      return;
   if (pair.is_address) {
      advk_cs_emit_pkt4(cs, pair.reg, 2);
      advk_cs_emit_qw(cs, pair.value);
   } else {
      advk_cs_emit_pkt4(cs, pair.reg, 1);
      advk_cs_emit(cs, (uint32_t)pair.value);
   }
}

static inline void
advk_cs_emit_regs_list(struct advk_cs *cs, const struct advk_reg_pair *pairs, uint32_t count)
{
   uint32_t i = 0;
   while (i < count) {
      if (pairs[i].reg == 0) {
         i++;
         continue;
      }
      uint32_t start_reg = pairs[i].reg;
      uint32_t run_dwords = pairs[i].is_address ? 2u : 1u;
      uint32_t j = i + 1;
      while (j < count) {
         if (pairs[j].reg == 0)
            break;
         uint32_t dw = pairs[j].is_address ? 2u : 1u;
         if (pairs[j].reg != start_reg + run_dwords || run_dwords + dw > 64u)
            break;
         run_dwords += dw;
         j++;
      }
      if (!advk_cs_ensure(cs, 1u + run_dwords))
         return;
      advk_cs_emit(cs, pm4_pkt4_hdr(start_reg, run_dwords));
      for (uint32_t k = i; k < j; k++) {
         if (pairs[k].is_address)
            advk_cs_emit_qw(cs, pairs[k].value);
         else
            advk_cs_emit(cs, (uint32_t)pairs[k].value);
      }
      i = j;
   }
}

#define advk_cs_emit_regs(cs, ...)                                           \
   do {                                                                      \
      const struct advk_reg_pair _p[] = { __VA_ARGS__ };                     \
      advk_cs_emit_regs_list((cs), _p, ARRAY_SIZE(_p));                      \
   } while (0)

static inline void
advk_cs_emit_wfi(struct advk_cs *cs)
{
   advk_cs_emit_pkt7(cs, CP_WAIT_FOR_IDLE, 0);
}

static inline void
advk_cs_emit_wfm(struct advk_cs *cs)
{
   advk_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
}

static inline void
advk_cs_emit_thread_control(struct advk_cs *cs,
                            enum cp_thread thread,
                            bool disable_cb = false,
                            bool sync_threads = false)
{
   advk_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
   advk_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(thread) |
                    COND(disable_cb, CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE) |
                    COND(sync_threads, CP_THREAD_CONTROL_0_SYNC_THREADS));
}

static inline void
advk_cs_emit_bv_br_op(struct advk_cs *cs, enum pipe_count_op op)
{
   advk_cs_emit_pkt7(cs, CP_BV_BR_COUNT_OPS, 1);
   advk_cs_emit(cs, CP_BV_BR_COUNT_OPS_0_OP(op));
}

static inline void
advk_cs_emit_bv_br_offset(struct advk_cs *cs, uint32_t offset)
{
   advk_cs_emit_pkt7(cs, CP_BV_BR_COUNT_OPS, 2);
   advk_cs_emit(cs, CP_BV_BR_COUNT_OPS_0_OP(PIPE_SET_BR_OFFSET));
   advk_cs_emit(cs, CP_BV_BR_COUNT_OPS_1_BR_OFFSET(offset));
}

template <chip CHIP>
static inline void
advk_cs_emit_event(struct advk_cs *cs, uint64_t seqno_iova, enum fd_gpu_event ev)
{
   struct fd_gpu_event_info info = fd_gpu_events<CHIP>[ev];
   assert(info.raw_event);
   advk_cs_emit_pkt7(cs, CP_EVENT_WRITE7, info.needs_seqno ? 4 : 1);
   advk_cs_emit(cs, CP_EVENT_WRITE7_0(
      .event = info.raw_event,
      .write_src = EV_WRITE_USER_32B,
      .write_dst = EV_DST_RAM,
      .write_enabled = info.needs_seqno,
   ).value);
   if (info.needs_seqno) {
      advk_cs_emit_qw(cs, seqno_iova);
      advk_cs_emit(cs, 0);
   }
}

template <chip CHIP>
static inline void
advk_cs_emit_event_bv_br(struct advk_cs *cs,
                         uint64_t seqno_iova,
                         enum fd_gpu_event ev,
                         bool inc_bv,
                         bool inc_br)
{
   struct fd_gpu_event_info info = fd_gpu_events<CHIP>[ev];
   assert(info.raw_event);
   advk_cs_emit_pkt7(cs, CP_EVENT_WRITE7, info.needs_seqno ? 4 : 1);
   advk_cs_emit(cs, CP_EVENT_WRITE7_0(
      .event = info.raw_event,
      .inc_bv_count = inc_bv,
      .inc_br_count = inc_br,
      .write_src = EV_WRITE_USER_32B,
      .write_dst = EV_DST_RAM,
      .write_enabled = info.needs_seqno,
   ).value);
   if (info.needs_seqno) {
      advk_cs_emit_qw(cs, seqno_iova);
      advk_cs_emit(cs, 0);
   }
}

static inline void
advk_cs_emit_raw_event(struct advk_cs *cs, enum vgt_event_type raw_event)
{
   advk_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 1);
   advk_cs_emit(cs, CP_EVENT_WRITE7_0(
      .event = raw_event,
      .write_src = EV_WRITE_USER_32B,
      .write_dst = EV_DST_RAM,
      .write_enabled = false,
   ).value);
}

template <chip CHIP>
static inline void
advk_cs_emit_marker(struct advk_cs *cs, enum a6xx_marker mode, bool uses_gmem = false)
{
   advk_cs_emit_pkt7(cs, CP_SET_MARKER, 1);
   if constexpr (CHIP >= A8XX) {
      advk_cs_emit(cs, A8XX_CP_SET_MARKER_0_MODE(mode) |
                       COND(uses_gmem, A8XX_CP_SET_MARKER_0_USES_GMEM));
   } else {
      advk_cs_emit(cs, A6XX_CP_SET_MARKER_0_MODE(mode) |
                       COND(uses_gmem, A6XX_CP_SET_MARKER_0_USES_GMEM));
   }
}

template <chip CHIP>
static inline void
advk_cs_emit_bindless_invalidate(struct advk_cs *cs, bool gfx, bool compute)
{
   if constexpr (CHIP >= A8XX) {
      if (gfx)
         advk_cs_emit_regs(cs, A6XX_SP_GFX_BINDLESS_INVALIDATE(1));
      if (compute)
         advk_cs_emit_regs(cs, A6XX_SP_CS_BINDLESS_INVALIDATE(1));
   } else {
      advk_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .cs_bindless = compute ? 0xffu : 0u,
         .gfx_bindless = gfx ? 0xffu : 0u,
      ));
   }
}

#endif /* ADVK_CS_H_ */
