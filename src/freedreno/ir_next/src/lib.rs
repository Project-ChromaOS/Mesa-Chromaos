// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Modern Rust shader compiler backend for Adreno A7xx / A8xx.
//
// Environment controls via `IRN_DEBUG` (comma-separated flags):
//   enable   - enable IR-Next for Compute Shaders on A7xx/A8xx
//   cs       - enable IR-Next for Compute Shaders
//   vs       - enable IR-Next for Vertex Shaders (+ Binning VS)
//   fs       - enable IR-Next for Fragment Shaders
//   gfx      - enable IR-Next for Graphics (VS + FS)
//   all      - enable IR-Next for all implemented stages (CS + VS + FS)
//   nopre    - disable general Early Preamble hoisting
//   nosched  - disable post-RA list scheduler
//   spilltest- cap RA pool to 4 vec4s to stress-test private-memory ldp/stp spilling
//   ir       - dump IR-Next SSA IR (before opt, after opt)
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
mod preamble;
mod ra;
mod sched;

use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use compiler::bindings::{
    mesa_shader_stage, nir_shader, MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX,
};
use ir_next_bindings::{
    ir3_compiler, ir3_shader_options, ir3_shader_variant, irn_log_err, irn_log_info,
    irn_nir_prepare_shader,
};

const ENOTSUP: i32 = 95;

#[derive(Copy, Clone, Debug, Default)]
pub struct IrnConfig {
    pub enable_cs: bool,
    pub enable_vs: bool,
    pub enable_fs: bool,
    pub disable_preamble: bool,
    pub disable_sched: bool,
    pub disable_rpt: bool,
    pub disable_prefetch: bool,
    pub disable_alias: bool,
    pub disable_last: bool,
    pub spill_test: bool,
    pub dump_ir: bool,
    pub dump_disasm: bool,
    pub dump_stats: bool,
    pub log_fallback: bool,
}

static CONFIG: OnceLock<IrnConfig> = OnceLock::new();

#[derive(Debug, Default)]
struct StageFilter {
    range: Option<(u32, u32)>,
    only: Vec<String>,
    skip: Vec<String>,
}

impl StageFilter {
    fn from_env(prefix: &str) -> Self {
        let range = std::env::var(format!("{prefix}_RANGE")).ok().and_then(|s| {
            let s = s.trim();
            if s.is_empty() {
                return None;
            }
            if let Some((a, b)) = s.split_once(':').or_else(|| s.split_once('-')) {
                let lo = a.trim().parse::<u32>().ok()?;
                let hi = b.trim().parse::<u32>().ok()?;
                Some((lo, hi))
            } else {
                let v = s.parse::<u32>().ok()?;
                Some((v, v))
            }
        });
        let parse_list = |suffix: &str| -> Vec<String> {
            std::env::var(format!("{prefix}_{suffix}"))
                .ok()
                .map(|s| {
                    s.split(',')
                        .map(|t| t.trim().to_string())
                        .filter(|t| !t.is_empty())
                        .collect()
                })
                .unwrap_or_default()
        };
        Self {
            range,
            only: parse_list("ONLY"),
            skip: parse_list("SKIP"),
        }
    }

    fn is_active(&self) -> bool {
        self.range.is_some() || !self.only.is_empty() || !self.skip.is_empty()
    }

    fn allows(&self, idx: u32, name: &str) -> bool {
        if let Some((lo, hi)) = self.range {
            if idx < lo || idx > hi {
                return false;
            }
        }
        if !self.only.is_empty() && !self.only.iter().any(|sub| name.contains(sub.as_str())) {
            return false;
        }
        if self.skip.iter().any(|sub| name.contains(sub.as_str())) {
            return false;
        }
        true
    }
}

#[derive(Debug, Default)]
struct StageFilters {
    fs: StageFilter,
    cs: StageFilter,
}

static STAGE_FILTERS: OnceLock<StageFilters> = OnceLock::new();
static FS_IDX: AtomicU32 = AtomicU32::new(0);
static CS_IDX: AtomicU32 = AtomicU32::new(0);

fn stage_filters() -> &'static StageFilters {
    STAGE_FILTERS.get_or_init(|| StageFilters {
        fs: StageFilter::from_env("IRN_FS"),
        cs: StageFilter::from_env("IRN_CS"),
    })
}

pub fn config() -> IrnConfig {
    *CONFIG.get_or_init(|| {
        let mut cfg = IrnConfig::default();
        if let Ok(val) = std::env::var("IRN_DEBUG") {
            for tok in val.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                match tok {
                    "1" | "enable" | "cs" => cfg.enable_cs = true,
                    "vs" => cfg.enable_vs = true,
                    "fs" => cfg.enable_fs = true,
                    "gfx" => {
                        cfg.enable_vs = true;
                        cfg.enable_fs = true;
                    }
                    "all" => {
                        cfg.enable_cs = true;
                        cfg.enable_vs = true;
                        cfg.enable_fs = true;
                    }
                    "nopre" => cfg.disable_preamble = true,
                    "nosched" => cfg.disable_sched = true,
                    "norpt" => cfg.disable_rpt = true,
                    "noprefetch" => cfg.disable_prefetch = true,
                    "noalias" => cfg.disable_alias = true,
                    "nolast" => cfg.disable_last = true,
                    "spilltest" => cfg.spill_test = true,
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
        MESA_SHADER_VERTEX => cfg.enable_vs,
        MESA_SHADER_FRAGMENT => cfg.enable_fs,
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
    if stage != MESA_SHADER_COMPUTE && stage != MESA_SHADER_VERTEX && stage != MESA_SHADER_FRAGMENT
    {
        return -ENOTSUP;
    }

    let shader_name = unsafe {
        if (*nir).info.name.is_null() {
            "unnamed".to_string()
        } else {
            CStr::from_ptr((*nir).info.name).to_string_lossy().into_owned()
        }
    };

    // Lightweight per-stage bisect filters (`IRN_{FS,CS}_{RANGE,ONLY,SKIP}`),
    // checked BEFORE `irn_nir_prepare_shader` so skipped shaders fall back cleanly!
    let filters = stage_filters();
    let stage_idx: Option<u32> = match stage {
        MESA_SHADER_FRAGMENT => {
            let idx = FS_IDX.fetch_add(1, Ordering::Relaxed);
            if !filters.fs.allows(idx, &shader_name) {
                if cfg.dump_stats || cfg.log_fallback {
                    log_info(&format!(
                        "[IR-Next] FS #{} '{}' -> fallback(filter)",
                        idx, shader_name
                    ));
                }
                return -ENOTSUP;
            }
            if filters.fs.is_active() && (cfg.dump_stats || cfg.log_fallback) {
                log_info(&format!("[IR-Next] FS #{} '{}' -> ir_next", idx, shader_name));
            }
            Some(idx)
        }
        MESA_SHADER_COMPUTE => {
            let idx = CS_IDX.fetch_add(1, Ordering::Relaxed);
            if !filters.cs.allows(idx, &shader_name) {
                if cfg.dump_stats || cfg.log_fallback {
                    log_info(&format!(
                        "[IR-Next] CS #{} '{}' -> fallback(filter)",
                        idx, shader_name
                    ));
                }
                return -ENOTSUP;
            }
            if filters.cs.is_active() && (cfg.dump_stats || cfg.log_fallback) {
                log_info(&format!("[IR-Next] CS #{} '{}' -> ir_next", idx, shader_name));
            }
            Some(idx)
        }
        _ => None,
    };

    // Ensure `v->shader_options` mirrors `*options` for both NIR preparation
    // (`irn_nir_prepare_shader`) and final machine-code emission (`encode.rs`).
    unsafe {
        std::ptr::copy_nonoverlapping(options, &mut (*v).shader_options, 1);
    }

    // 1. Clean A7xx/A8xx core NIR preparation (ZERO legacy ir3_nir_* calls).
    let prep_ret = unsafe { irn_nir_prepare_shader(compiler, nir, v) };
    if prep_ret != 0 {
        return prep_ret;
    }

    // 2. Direct NIR -> IR-Next Pure SSA Machine IR (CS / VS / Binning VS / FS).
    let mut shader = match from_nir::lower_shader(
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
                    "[IR-Next] fallback to ir3 for '{}' (stage={}): {}",
                    shader_name, stage, reason
                ));
            }
            return -ENOTSUP;
        }
    };

    if cfg.dump_ir {
        log_info(&format!("[IR-Next] === After from_nir ===\n{}", shader.dump()));
    }

    // 3. Early DCE (strips dead UBO loads in Binning VS) + abs(mul/rcp) folding
    //    (while positive float immediates are still visible) + Wave Uniformity
    //    Analysis & General A7xx/A8xx Early Preamble Hoisting.
    opt::dce(&mut shader);
    opt::fold_abs_into_mul_rcp(&mut shader);
    if !cfg.disable_preamble {
        preamble::hoist_to_early_preamble(&mut shader, unsafe { &*v });
    }

    // 4. Pure-SSA Mid-End Optimization + FS Hardware Initial Texture Prefetch +
    //    Dead Texture Channel Trimming + Gen7/Gen8 `alias.tex` & `alias.rt`.
    opt::optimize(&mut shader);
    let has_fs_tex_prefetch =
        unsafe { !(*compiler).info.is_null() && (*(*compiler).info).props.has_fs_tex_prefetch };
    if !cfg.disable_prefetch && has_fs_tex_prefetch {
        opt::lower_fs_tex_prefetch(&mut shader);
    }
    opt::trim_dead_tex_channels(&mut shader);
    if !cfg.disable_alias {
        opt::lower_cat5_alias_tex(&mut shader);
        opt::lower_fs_alias_rt(&mut shader, unsafe { &*compiler }, unsafe { &*v });
    }
    opt::scalarize_uniform_loops(&mut shader);

    if cfg.dump_ir {
        log_info(&format!("[IR-Next] === After opt ===\n{}", shader.dump()));
    }

    // 4.5. Pre-RA Pure-SSA Texture-Batching & Vector-Grouping Scheduler.
    if !cfg.disable_sched {
        sched::schedule_pre_ra(&mut shader);
    }

    // 5. SSA Register Allocation + Spill/Reload (`ldp`/`stp`) + CSSA/ParCopy Lowering.
    if let Err(reason) = ra::allocate_regs(
        &mut shader,
        unsafe { &*compiler },
        unsafe { &*options },
        unsafe { &*v },
    ) {
        if cfg.log_fallback {
            log_info(&format!(
                "[IR-Next] RA fallback to ir3 for '{}': {}",
                shader_name, reason
            ));
        }
        return -ENOTSUP;
    }

    // 6. Post-RA Latency-Aware DAG List Scheduler.
    if !cfg.disable_sched {
        sched::schedule_post_ra(&mut shader, unsafe { &*compiler });
    }

    // 7. A7xx/A8xx Legalization, Scoreboard `(ss)/(sy)/(nopN)`, `(ei)`, `(last)`,
    //    `alias.tex` lowering + icache alignment, and Branch Offsets.
    let preamble_len = encode::preamble_instr_count(&shader, unsafe { &*v });
    let linear = match legalize::legalize_and_schedule(
        &mut shader,
        unsafe { &*compiler },
        preamble_len,
    ) {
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

    if cfg.dump_disasm {
        let mut s = format!("[IR-Next] === Linear (stage={} max_reg={} max_half={} inputs={:?}) ===\n",
            stage, shader.max_full_reg, shader.max_half_reg, shader.sysval_inputs);
        for (idx, ins) in linear.instrs.iter().enumerate() {
            s.push_str(&format!("  {:4}: {:?} {:?} = {:?} (br={})\n",
                idx, ins.flags, ins.dst, ins.op, linear.branch_offsets[idx]));
        }
        log_info(&s);
    }

    // 8. XML-Generated A7xx/A8xx ISA Binary Encoding & Variant Population.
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
        let stage_tag = match stage {
            MESA_SHADER_VERTEX => {
                if unsafe { (*v).binning_pass } {
                    "BVS"
                } else {
                    "VS"
                }
            }
            MESA_SHADER_FRAGMENT => "FS",
            _ => "CS",
        };
        let idx_tag = match stage_idx {
            Some(i) => format!(" #{i}"),
            None => String::new(),
        };
        log_info(&format!(
            "[IR-Next] compiled {}{} '{}' (gen{}): {} instrs ({} nops, {} pre), {} full / {} half regs, constlen={}, pvt={}, wave{}, {} us",
            stage_tag,
            idx_tag,
            shader_name,
            gpu_gen,
            stats.instr_count,
            stats.nop_count,
            stats.preamble_instrs,
            shader.max_full_reg + 1,
            shader.max_half_reg + 1,
            stats.constlen,
            shader.pvtmem_size,
            if shader.double_threadsize { 128 } else { 64 },
            elapsed_us,
        ));
    }

    0
}
