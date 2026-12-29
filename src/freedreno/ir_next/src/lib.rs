// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Modern Rust shader compiler backend for Adreno A7xx / A8xx.
//
// Environment controls via `IRN_DEBUG` (comma-separated flags):
//   enable   - enable IR-Next for supported stages (currently Compute on A7xx/A8xx)
//   cs       - enable IR-Next for Compute Shaders
//   all      - enable IR-Next for all implemented stages
//   ir       - dump IR-Next SSA IR (before opt, after opt, after RA)
//   disasm   - dump disassembled machine code via ir3_shader_disasm
//   stats    - log per-shader instruction/nop/reg/wave/compile-time stats
//   fallback - log why any shader fell back to legacy ir3

#![allow(non_upper_case_globals, dead_code)]

mod encode;
mod from_nir;
mod ir;
mod isa;
mod isa_gen;
mod legalize;
mod opt;
mod ra;

use std::ffi::{CStr, CString};
use std::sync::OnceLock;
use std::time::Instant;

use compiler::bindings::{mesa_shader_stage, nir_shader, MESA_SHADER_COMPUTE};
use ir_next_bindings::{
    ir3_compiler, ir3_shader_options, ir3_shader_variant, irn_log_err, irn_log_info,
    irn_nir_prepare_cs,
};

const ENOTSUP: i32 = 95;

#[derive(Copy, Clone, Debug, Default)]
pub struct IrnConfig {
    pub enable_cs: bool,
    pub dump_ir: bool,
    pub dump_disasm: bool,
    pub dump_stats: bool,
    pub log_fallback: bool,
}

static CONFIG: OnceLock<IrnConfig> = OnceLock::new();

pub fn config() -> IrnConfig {
    *CONFIG.get_or_init(|| {
        let mut cfg = IrnConfig::default();
        if let Ok(val) = std::env::var("IRN_DEBUG") {
            for tok in val.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                match tok {
                    "1" | "enable" | "cs" | "all" => cfg.enable_cs = true,
                    "ir" => cfg.dump_ir = true,
                    "disasm" => cfg.dump_disasm = true,
                    "stats" => cfg.dump_stats = true,
                    "fallback" => cfg.log_fallback = true,
                    _ => {}
                }
            }
        }
        cfg
    })
}

pub fn log_info(msg: &str) {
    if let Ok(cs) = CString::new(msg) {
        unsafe { irn_log_info(cs.as_ptr()) };
    }
}

pub fn log_err(msg: &str) {
    if let Ok(cs) = CString::new(msg) {
        unsafe { irn_log_err(cs.as_ptr()) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn irn_is_enabled(
    stage: mesa_shader_stage,
    compiler: *const ir3_compiler,
) -> bool {
    if compiler.is_null() {
        return false;
    }
    let gpu_gen = unsafe { (*compiler).gen_ };
    if gpu_gen < 7 {
        return false;
    }
    let cfg = config();
    match stage {
        MESA_SHADER_COMPUTE => cfg.enable_cs,
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn irn_compile_shader(
    compiler: *mut ir3_compiler,
    nir: *mut nir_shader,
    v: *mut ir3_shader_variant,
    options: *const ir3_shader_options,
) -> i32 {
    if compiler.is_null() || nir.is_null() || v.is_null() || options.is_null() {
        return -ENOTSUP;
    }

    let cfg = config();
    let t0 = Instant::now();

    let gpu_gen = unsafe { (*compiler).gen_ as u32 };
    if gpu_gen < 7 {
        return -ENOTSUP;
    }

    let stage = unsafe { (*nir).info.stage() };
    if stage != MESA_SHADER_COMPUTE {
        return -ENOTSUP;
    }

    // 1. Clean A7xx/A8xx core NIR preparation (ZERO legacy ir3_nir_* calls).
    let prep_ret = unsafe { irn_nir_prepare_cs(compiler, nir, v) };
    if prep_ret != 0 {
        return prep_ret;
    }

    let shader_name = unsafe {
        if (*nir).info.name.is_null() {
            "unnamed".to_string()
        } else {
            CStr::from_ptr((*nir).info.name).to_string_lossy().into_owned()
        }
    };

    // 2. Direct NIR -> IR-Next Pure SSA Machine IR.
    let mut shader = match from_nir::lower_cs(
        unsafe { &*compiler },
        unsafe { &*nir },
        unsafe { &mut *v },
        unsafe { &*options },
        gpu_gen,
        shader_name.clone(),
    ) {
        Ok(s) => s,
        Err(reason) => {
            if cfg.log_fallback {
                log_info(&format!(
                    "[IR-Next] fallback to ir3 for '{}': {}",
                    shader_name, reason
                ));
            }
            return -ENOTSUP;
        }
    };

    if cfg.dump_ir {
        log_info(&format!("[IR-Next] === After from_nir ===\n{}", shader.dump()));
    }

    // 3. Pure-SSA Mid-End Optimization.
    opt::optimize(&mut shader);

    if cfg.dump_ir {
        log_info(&format!("[IR-Next] === After opt ===\n{}", shader.dump()));
    }

    // 4. SSA Register Allocation + CSSA/ParCopy Lowering.
    if let Err(reason) = ra::allocate_regs(&mut shader, unsafe { &*compiler }, unsafe { &*options })
    {
        if cfg.log_fallback {
            log_info(&format!(
                "[IR-Next] RA fallback to ir3 for '{}': {}",
                shader_name, reason
            ));
        }
        return -ENOTSUP;
    }

    // 5. A7xx/A8xx Legalization, Scoreboard `(ss)/(sy)/(nopN)`, Branch Offsets.
    let linear = match legalize::legalize_and_schedule(&mut shader, unsafe { &*compiler }) {
        Ok(l) => l,
        Err(reason) => {
            if cfg.log_fallback {
                log_info(&format!(
                    "[IR-Next] legalize fallback to ir3 for '{}': {}",
                    shader_name, reason
                ));
            }
            return -ENOTSUP;
        }
    };

    // 6. XML-Generated A7xx/A8xx ISA Binary Encoding & Variant Population.
    let stats = match encode::encode_variant(
        &shader,
        &linear,
        unsafe { &*compiler },
        unsafe { &mut *v },
    ) {
        Ok(st) => st,
        Err(reason) => {
            log_err(&format!(
                "[IR-Next] encode error for '{}': {}",
                shader_name, reason
            ));
            return -ENOTSUP;
        }
    };

    if cfg.dump_stats {
        let elapsed_us = t0.elapsed().as_micros();
        log_info(&format!(
            "[IR-Next] compiled '{}' (gen{}): {} instrs ({} nops), {} full / {} half regs, constlen={}, wave{}, {} us",
            shader_name,
            gpu_gen,
            stats.instr_count,
            stats.nop_count,
            shader.max_full_reg + 1,
            shader.max_half_reg + 1,
            stats.constlen,
            if shader.double_threadsize { 128 } else { 64 },
            elapsed_us,
        ));
    }

    0
}
