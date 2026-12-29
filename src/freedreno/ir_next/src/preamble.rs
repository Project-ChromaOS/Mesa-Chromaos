// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Wave Uniformity Analysis & General A7xx/A8xx Early Preamble Pass.
//
// Analyzes Pure-SSA IR to identify wave-uniform values and hoists uniform
// entry-block UBO loads (`ldc` with immediate UBO & vec4 offset, including
// A7xx/A8xx `driver_params_ubo`) out of per-fiber execution into the hardware
// Early Preamble (`shps` / `getone` / `ldc.u` / `(sy)stc.u32` / `shpe`).
//
// Main-shader uses are rewritten to zero-latency constant-file accesses
// (`Src::Const`), reducing per-fiber memory traffic, `(sy)` stalls, and GPR
// register pressure across Compute, Vertex, and Fragment shaders.

use std::collections::HashMap;

use ir_next_bindings::{ir3_shader_variant, irn_variant_const_state};

use crate::ir::{Dst, Instr, Op, Reg, RegFile, Shader, Src, SsaId};
use crate::isa::HwType;

/// Shared scratch register (`r49.x..r49.w`) used exclusively inside Early Preamble.
/// Never aliases per-fiber GPRs (`r0..r47`) or Compute `workgroup_id` (`r48.x..r48.z`).
const PREAMBLE_SCRATCH_BASE: u16 = 49 * 4;

/// Maximum scalar constant-file index reachable by direct `#const-dst-imm` `stc`
/// without needing `a1.x` (`0..255` = 64 vec4s).
const MAX_DIRECT_STC_COMP: u16 = 252;

/// Compute conservative wave-uniformity for every SSA definition in the shader.
pub fn analyze_uniformity(shader: &Shader) -> Vec<bool> {
    let n = shader.ssa.len();
    let mut uniform = vec![false; n];

    let is_src_uniform = |s: Src, unif: &[bool]| -> bool {
        match s {
            Src::ImmU(_) | Src::ImmI(_) | Src::Const(_) | Src::Undef => true,
            Src::Reg(r) => r.file.is_shared(),
            Src::Ssa(SsaId(id)) => unif[id as usize],
        }
    };

    let mut changed = true;
    while changed {
        changed = false;
        for b in &shader.blocks {
            for ins in &b.instrs {
                let Dst::Ssa(SsaId(dst_id)) = ins.dst else {
                    continue;
                };
                if uniform[dst_id as usize] {
                    continue;
                }
                let u = match &ins.op {
                    Op::Input { .. } => shader.ssa[dst_id as usize]
                        .fixed_reg
                        .is_some_and(|r| r.file.is_shared()),
                    Op::Undef => true,
                    Op::Copy { src, .. } | Op::Mov { src, .. } | Op::Split { src, .. } => {
                        is_src_uniform(*src, &uniform)
                    }
                    Op::Collect { srcs, .. } => srcs.iter().all(|&s| is_src_uniform(s, &uniform)),
                    Op::Cat2 { op, src1, src2, .. } => {
                        is_src_uniform(*src1, &uniform)
                            && (op.is_unary() || is_src_uniform(*src2, &uniform))
                    }
                    Op::Cat3 {
                        src1, src2, src3, ..
                    } => {
                        is_src_uniform(*src1, &uniform)
                            && is_src_uniform(*src2, &uniform)
                            && is_src_uniform(*src3, &uniform)
                    }
                    Op::Cat4 { src, .. } => is_src_uniform(*src, &uniform),
                    Op::Ldc {
                        ubo,
                        ubo_uniform,
                        offset,
                        ..
                    } => {
                        (*ubo_uniform || matches!(ubo, Src::ImmU(_)))
                            && is_src_uniform(*ubo, &uniform)
                            && is_src_uniform(*offset, &uniform)
                    }
                    Op::ResinfoB {
                        uav, uav_uniform, ..
                    } => (*uav_uniform || matches!(uav, Src::ImmU(_))) && is_src_uniform(*uav, &uniform),
                    _ => false,
                };
                if u {
                    uniform[dst_id as usize] = true;
                    changed = true;
                }
            }
        }
    }

    uniform
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct UboLoadKey {
    bindless: bool,
    base: u8,
    ubo_idx: u32,
    vec4_off: u32,
    comp_offset: u8,
    comps: u8,
}

/// Hoist entry-block constant-offset uniform UBO loads (`Op::Ldc`) into the
/// A7xx/A8xx Early Preamble (`ldc.u` + `(sy)stc.u32`).
pub fn hoist_to_early_preamble(shader: &mut Shader, variant: &ir3_shader_variant) {
    if shader.gpu_gen < 7 || shader.blocks.is_empty() {
        return;
    }

    // Reserve constant slots strictly above Turnip's static/push/driver allocations.
    let cs_ptr = unsafe { irn_variant_const_state(variant) };
    let alloc_vec4 = if !cs_ptr.is_null() {
        unsafe { (*cs_ptr).allocs.max_const_offset_vec4 }
    } else {
        0
    };
    let start_vec4 = alloc_vec4.max(shader.max_const_vec4);
    let mut next_const_comp: u16 = (start_vec4 * 4) as u16;
    if next_const_comp >= MAX_DIRECT_STC_COMP {
        return;
    }

    let _uniform = analyze_uniformity(shader);

    // Map hoisted UBO load key -> assigned base constant component.
    let mut hoisted_keys: HashMap<UboLoadKey, u16> = HashMap::new();
    // Map hoisted `Ldc` SSA vector ID -> (base_const_comp, comps).
    let mut hoisted_ldc_ssa: HashMap<u32, (u16, u8)> = HashMap::new();

    // Pass 1: Scan entry block (block 0, always unconditionally executed) for
    // constant-offset 32-bit UBO loads.
    let entry = &shader.blocks[0];
    let mut new_preamble: Vec<Instr> = Vec::new();
    let mut hoisted_indices: Vec<usize> = Vec::new();

    for (idx, ins) in entry.instrs.iter().enumerate() {
        let Dst::Ssa(SsaId(dst_id)) = ins.dst else {
            continue;
        };
        let ssa_info = shader.ssa[dst_id as usize];
        if ssa_info.file != RegFile::Full || ssa_info.fixed_reg.is_some() {
            continue;
        }
        if let Op::Ldc {
            bindless,
            base,
            comp_offset,
            comps,
            ubo: Src::ImmU(ubo_idx),
            offset: Src::ImmU(vec4_off),
            ..
        } = ins.op
        {
            if comps == 0 || comps > 4 {
                continue;
            }
            let key = UboLoadKey {
                bindless,
                base,
                ubo_idx,
                vec4_off,
                comp_offset,
                comps,
            };
            let dst_const = if let Some(&existing) = hoisted_keys.get(&key) {
                existing
            } else {
                if next_const_comp + (comps as u16) > MAX_DIRECT_STC_COMP {
                    continue;
                }
                let base_c = next_const_comp;
                next_const_comp += comps as u16;
                hoisted_keys.insert(key, base_c);

                // Emit `(ss)nop` before reusing `r49.x` after a prior `stc.u32` (WAR safety!).
                if !new_preamble.is_empty() {
                    let mut ssnop = Instr::new(Dst::None, Op::Nop);
                    ssnop.flags.ss = true;
                    new_preamble.push(ssnop);
                }
                // Emit `ldc.u` into shared scratch `r49.x` + `(sy)stc.u32` to `c[base_c]`.
                let scratch = Reg::shared_full(PREAMBLE_SCRATCH_BASE);
                new_preamble.push(Instr::with_comps(
                    Dst::Reg(scratch),
                    comps,
                    Op::Ldc {
                        bindless,
                        base,
                        comp_offset,
                        comps,
                        ubo: Src::ImmU(ubo_idx),
                        ubo_uniform: true,
                        offset: Src::ImmU(vec4_off),
                        u: true,
                    },
                ));
                let mut stc = Instr::new(
                    Dst::None,
                    Op::Stc {
                        ty: HwType::U32,
                        size: comps,
                        dst_const: base_c,
                        src: Src::Reg(scratch),
                    },
                );
                stc.flags.sy = true;
                new_preamble.push(stc);
                base_c
            };

            hoisted_ldc_ssa.insert(dst_id, (dst_const, comps));
            hoisted_indices.push(idx);
        }
    }

    if hoisted_ldc_ssa.is_empty() {
        return;
    }

    // Record constant file footprint and preamble instructions.
    shader.record_const_comp(next_const_comp.saturating_sub(1));
    shader.preamble_instrs.extend(new_preamble);
    shader.has_early_preamble = true;

    // Pass 2: Rewrite hoisted `Ldc` (scalar) and `Split(hoisted_ldc, comp)` across
    // all blocks into zero-latency `Mov(Src::Const(c))` (which `opt.rs` folds directly
    // into Cat2/Cat3 instructions!).
    for (bi, b) in shader.blocks.iter_mut().enumerate() {
        for (ii, ins) in b.instrs.iter_mut().enumerate() {
            if bi == 0 && hoisted_indices.binary_search(&ii).is_ok() {
                if let Dst::Ssa(SsaId(dst_id)) = ins.dst {
                    let (base_c, comps) = hoisted_ldc_ssa[&dst_id];
                    if comps == 1 {
                        ins.op = Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::Const(base_c),
                            round: 0,
                        };
                    } else {
                        // Multi-component vector: consumers read via `Op::Split` below,
                        // so replace with harmless `Undef` (cleaned up by DCE!).
                        ins.op = Op::Undef;
                    }
                }
                continue;
            }

            if let Op::Split {
                src: Src::Ssa(SsaId(vec_id)),
                comp,
            } = ins.op
            {
                if let Some(&(base_c, _)) = hoisted_ldc_ssa.get(&vec_id) {
                    ins.op = Op::Mov {
                        src_ty: HwType::U32,
                        dst_ty: HwType::U32,
                        src: Src::Const(base_c + comp as u16),
                        round: 0,
                    };
                }
            }
        }
    }
}
