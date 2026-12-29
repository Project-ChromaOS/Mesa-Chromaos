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

/* Clean A7xx/A8xx-only core NIR preparation (ZERO legacy ir3_nir_* calls). */
int irn_nir_prepare_cs(const struct ir3_compiler *compiler,
                       struct nir_shader *nir,
                       struct ir3_shader_variant *v);

/* Allocate v->bin via ralloc owned by v and copy encoded machine words. */
bool irn_variant_set_bin(struct ir3_shader_variant *v,
                         const uint32_t *dwords,
                         uint32_t count);

/* Record a system-value input into v->inputs[] and return its index. */
int irn_variant_add_sysval_input(struct ir3_shader_variant *v,
                                 uint8_t slot,
                                 uint8_t regid,
                                 uint8_t compmask);

/* Ensure driver-param const allocation exists and return base offset (dwords). */
int32_t irn_const_state_driver_params_dwords(struct ir3_shader_variant *v);

/* On A7xx/A8xx (load_shader_consts_via_preamble), allocate driver_params_ubo
 * and return its bindful UBO slot index (>= 0), or -1 if direct consts apply. */
int32_t irn_const_state_driver_params_ubo(struct ir3_shader_variant *v);

/* Logging helpers routed through Mesa's logger. */
void irn_log_info(const char *msg);
void irn_log_err(const char *msg);

#ifdef __cplusplus
}
#endif

#endif /* IRN_BINDINGS_H_ */
