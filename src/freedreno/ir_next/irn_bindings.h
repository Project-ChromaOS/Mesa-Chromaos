/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Bindgen header exposing Adreno A7xx/A8xx compiler structs and IR-Next C
 * NIR-prep / memory helpers to the Rust ir_next crate.
 */

#ifndef IRN_BINDINGS_H_
#define IRN_BINDINGS_H_

#include <stdbool.h>
#include <stdint.h>

#include "compiler/nir/nir.h"
#include "freedreno/ir3/ir3_compiler.h"
#include "freedreno/ir3/ir3_shader.h"
#include "irn.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Clean A7xx/A8xx-only core NIR preparation for CS / VS / FS (ZERO ir3_nir_* calls). */
int irn_nir_prepare_shader(const struct ir3_compiler *compiler,
                           struct nir_shader *nir,
                           struct ir3_shader_variant *v);

/* Allocate v->bin via ralloc owned by v and copy encoded machine words. */
bool irn_variant_set_bin(struct ir3_shader_variant *v,
                         const uint32_t *dwords,
                         uint32_t count);

/* Return const_state for v (handles binning VS sharing nonbinning->const_state). */
const struct ir3_const_state *irn_variant_const_state(const struct ir3_shader_variant *v);

/* Record a non-sysval stage input (VS attribute / FS varying) into v->inputs[]. */
int irn_variant_add_stage_input(struct ir3_shader_variant *v,
                                uint8_t slot,
                                uint8_t regid,
                                uint8_t compmask,
                                uint8_t inloc,
                                bool bary,
                                bool flat,
                                bool half);

/* Record a system-value input into v->inputs[] and return its index. */
int irn_variant_add_sysval_input(struct ir3_shader_variant *v,
                                 uint8_t slot,
                                 uint8_t regid,
                                 uint8_t compmask);

/* Record a stage output (VS varying / FS color or depth) into v->outputs[]. */
int irn_variant_add_stage_output(struct ir3_shader_variant *v,
                                 uint8_t slot,
                                 uint8_t regid,
                                 bool half,
                                 uint8_t view,
                                 uint8_t aliased_components);

/* Record a hardware FS initial texture prefetch (`SP_PS_INITIAL_TEX_LOAD_CMD`). */
int irn_variant_add_tex_prefetch(struct ir3_shader_variant *v,
                                 uint8_t src_inloc,
                                 uint8_t dst_regid,
                                 uint8_t wrmask,
                                 bool half_precision,
                                 bool bindless,
                                 uint8_t tex_id,
                                 uint8_t samp_id,
                                 uint16_t tex_bindless_id,
                                 uint16_t samp_bindless_id);

/* Ensure driver-param const allocation exists and return base offset (dwords). */
int32_t irn_const_state_driver_params_dwords(struct ir3_shader_variant *v);

/* On A7xx/A8xx (load_shader_consts_via_preamble), allocate driver_params_ubo
 * and return its bindful UBO slot index (>= 0), or -1 if direct consts apply. */
int32_t irn_const_state_driver_params_ubo(struct ir3_shader_variant *v);

/* Number of color components for a pipe_format (for typed image stores). */
uint8_t irn_format_num_components(uint32_t fmt);

/* Logging helpers routed through Mesa's logger. */
void irn_log_info(const char *msg);
void irn_log_err(const char *msg);

#ifdef __cplusplus
}
#endif

#endif /* IRN_BINDINGS_H_ */
