/*
 * Copyright (C) 2026 Project-ChromaOS
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * IR-Next: Modern Rust shader compiler backend for Adreno A7xx / A8xx.
 */

#ifndef IRN_H_
#define IRN_H_

#include <stdbool.h>
#include <stdint.h>

#include "compiler/shader_enums.h"

struct ir3_compiler;
struct ir3_shader_variant;
struct ir3_shader_options;
struct nir_shader;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Returns true if IR-Next should attempt to compile this shader stage on the
 * given Adreno A7xx/A8xx compiler instance. Always returns false for gen < 7.
 */
bool irn_is_enabled(mesa_shader_stage stage, const struct ir3_compiler *compiler);

/**
 * Compile a shader directly from NIR using the IR-Next Rust backend
 * (bypassing legacy ir3_nir_* lowering, ir3_compiler_nir, ir3_ra, ir3_sched,
 * ir3_legalize, and libir3encode).
 *
 * Returns:
 *   0        - compiled successfully; v->bin and all variant metadata populated.
 *   -ENOTSUP - shader uses an opcode/feature not yet implemented in IR-Next;
 *              caller may safely fall back to legacy ir3 on the untouched NIR.
 *   < 0      - hard compilation error.
 */
int irn_compile_shader(struct ir3_compiler *compiler,
                       struct nir_shader *nir,
                       struct ir3_shader_variant *v,
                       const struct ir3_shader_options *options);

#ifdef __cplusplus
}
#endif

#endif /* IRN_H_ */
