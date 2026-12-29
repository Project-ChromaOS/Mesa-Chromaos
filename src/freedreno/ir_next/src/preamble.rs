// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Wave Uniformity Analysis & General A7xx/A8xx Early Preamble Pass.
//
// Analyzes Pure-SSA IR to hoist wave-uniform work into the hardware Early Preamble,
// executing ONCE per wave instead of 64/128x per fiber:
//   1. Contiguous aligned UBO ranges -> bulk `mova1.u` + `ldc.N.k` (3 instrs for entire
//      4x4/3x3 matrices instead of 30 `ldc.u` + `stc.u32` instructions!).
//   2. Entry-block constant-offset UBO / `driver_params_ubo` loads -> `ldc.u` + `(sy)stc.u32`.
//   3. Entry-block uniform 32-bit Scalar ALU chains -> keep intermediates live in
//      dedicated shared GPRs (`r50.x..r60.w`, NEVER reading back `c[N]` written by
//      `stc.u32` inside the same preamble!) and publish to `c[N]` via `stc.u32`.
//   4. Non-FLUT 32-bit immediate constant pool -> upload via `mov r49.*` + `stc.u32`
//      so `opt.rs` folds them directly into Cat2/Cat3 without per-fiber `mov` stalls.

use std::collections::{BTreeMap, HashMap, HashSet};

use ir_next_bindings::{ir3_shader_variant, irn_variant_const_state};

use crate::ir::{Cat2Op, Cat3Op, Dst, Instr, Op, Reg, RegFile, Shader, Src, SrcMod, SsaId};
use crate::isa::{HwCond, HwType};

/// Shared scratch vec4 (`r49.x..r49.w`) for transient `ldc.u` / immediate packing.
/// Never aliases per-fiber GPRs (`r0..r47`) or Compute `workgroup_id` (`r48.x..r48.z`).
const PREAMBLE_SCRATCH_BASE: u16 = 49 * 4;
/// Dedicated live shared GPR allocator range (`r50.x..r55.w` = 24 scalar shared GPRs).
/// Hardware shared RF on Adreno A7xx/A8xx is strictly `r48.x..r55.w` (8 vec4s);
/// `r56..r63` are non-GPR / special registers (a0/a1/p0/discard)!
const PREAMBLE_LIVE_START: u16 = 50 * 4;
const PREAMBLE_LIVE_END: u16 = 56 * 4; // exclusive (`r55.w` is the last hardware shared GPR!)

/// Maximum scalar constant-file index reachable by direct `#const-dst-imm` `stc`
/// without needing `a1.x` (`0..255` = 64 vec4s).
const MAX_DIRECT_STC_COMP: u16 = 252;

/// Convert a 32-bit IEEE float bit pattern into `(flut_idx, is_neg)` if it is
/// representable by Adreno's inline `#flut` table (with optional `(neg)` modifier).
fn f32_bits_to_flut(bits: u32) -> Option<(u8, bool)> {
    let neg = (bits & 0x8000_0000) != 0;
    let idx = match bits & 0x7fff_ffff {
        0x0000_0000 => 0,  // 0.0
        0x3f00_0000 => 1,  // 0.5
        0x3f80_0000 => 2,  // 1.0
        0x4000_0000 => 3,  // 2.0
        0x402d_f854 => 4,  // e
        0x4049_0fdb => 5,  // pi
        0x3ea2_f983 => 6,  // 1/pi
        0x3f31_7218 => 7,  // 1/log2(e)
        0x3fb8_aa3b => 8,  // log2(e)
        0x3e9a_209b => 9,  // 1/log2(10)
        0x4054_9a78 => 10, // log2(10)
        0x4080_0000 => 11, // 4.0
        _ => return None,
    };
    Some((idx, neg))
}

/// Check whether a 32-bit float bit pattern is covered by Adreno's inline `#flut` table.
fn is_f32_flut(bits: u32) -> bool {
    f32_bits_to_flut(bits).is_some()
}

fn is_float_cat2(op: Cat2Op) -> bool {
    matches!(
        op,
        Cat2Op::AddF | Cat2Op::MulF | Cat2Op::MinF | Cat2Op::MaxF | Cat2Op::AbsNegF | Cat2Op::CmpSF
    )
}

/// Verified A7xx/A8xx hardware Scalar ALU Cat2 opcodes (excludes `mull.u`, etc.).
fn is_safe_scalar_cat2(op: Cat2Op) -> bool {
    matches!(
        op,
        Cat2Op::AddF
            | Cat2Op::MulF
            | Cat2Op::MinF
            | Cat2Op::MaxF
            | Cat2Op::AbsNegF
            | Cat2Op::FloorF
            | Cat2Op::CeilF
            | Cat2Op::TruncF
            | Cat2Op::RndneF
            | Cat2Op::AddU
            | Cat2Op::SubU
            | Cat2Op::AddS
            | Cat2Op::SubS
            | Cat2Op::MinU
            | Cat2Op::MaxU
            | Cat2Op::MinS
            | Cat2Op::MaxS
            | Cat2Op::AndB
            | Cat2Op::OrB
            | Cat2Op::XorB
            | Cat2Op::NotB
            | Cat2Op::ShlB
            | Cat2Op::ShrB
            | Cat2Op::AshrB
            | Cat2Op::CmpSS
            | Cat2Op::CmpSU
            | Cat2Op::CmpSF
    )
}

/// Verified A7xx/A8xx hardware Scalar ALU Cat3 opcodes (excludes `madsh.*`).
fn is_safe_scalar_cat3(op: Cat3Op) -> bool {
    matches!(op, Cat3Op::MadF32 | Cat3Op::SelB32 | Cat3Op::SelS32)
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

/// Convert an Adreno `#flut` index (`0..=11`) to its exact 32-bit IEEE float bits.
fn flut_f32_bits(idx: u8) -> Option<u32> {
    match idx {
        0 => Some(0x0000_0000),  // 0.0
        1 => Some(0x3f00_0000),  // 0.5
        2 => Some(0x3f80_0000),  // 1.0
        3 => Some(0x4000_0000),  // 2.0
        4 => Some(0x402d_f854),  // e
        5 => Some(0x4049_0fdb),  // pi
        6 => Some(0x3ea2_f983),  // 1/pi
        7 => Some(0x3f31_7218),  // 1/log2(e)
        8 => Some(0x3fb8_aa3b),  // log2(e)
        9 => Some(0x3e9a_209b),  // 1/log2(10)
        10 => Some(0x4054_9a78), // log2(10)
        11 => Some(0x4080_0000), // 4.0
        _ => None,
    }
}

/// A value available INSIDE the preamble without ever reading back a `c[N]` slot
/// written by `stc.u32` in this same preamble!
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum PreVal {
    /// Live in a dedicated preamble shared register (`r50.x..r60.w`), already synced.
    Shared(Reg),
    /// Pre-existing static/push constant (`< start_const_comp`, readable before `shpe`).
    StaticConst(u16),
    ImmU(u32),
    ImmI(i32),
}

fn emit_ss_nop(out: &mut Vec<Instr>) {
    let mut nop = Instr::new(Dst::None, Op::Nop);
    nop.flags.ss = true;
    out.push(nop);
}

/// Emit an explicit delay `nop` (`1..=6` cycles) with optional `(ss)` sync.
/// On Adreno A7xx/A8xx (`has_scalar_alu = true`), Scalar ALU ops execute on a
/// pipelined scalar ALU requiring explicit cycle delays (3 cycles ALU->ALU,
/// 6 cycles ALU->`stc`) rather than relying on `(ss)` alone!
fn emit_nop_cycles(out: &mut Vec<Instr>, cycles: u8, ss: bool) {
    let mut nop = Instr::new(Dst::None, Op::Nop);
    nop.flags.repeat = cycles.saturating_sub(1).min(5);
    nop.flags.ss = ss;
    out.push(nop);
}

fn emit_mova1_u(out: &mut Vec<Instr>, dst_const_comp: u16) {
    let mut ins = Instr::new(
        Dst::Reg(Reg {
            file: RegFile::Addr,
            idx: 1,
        }),
        Op::Mov {
            src_ty: HwType::U16,
            dst_ty: HwType::U16,
            src: Src::ImmU(dst_const_comp as u32),
            round: 0,
        },
    );
    // `encode.rs` maps `f.ul` on `dst == a1.x` to `src_r = true` (`mova1.u`).
    ins.flags.ul = true;
    out.push(ins);
}

fn load_pre_val_to_shared(out: &mut Vec<Instr>, scratch_reg: Reg, val: PreVal) -> Reg {
    match val {
        PreVal::Shared(r) => r,
        PreVal::StaticConst(c) => {
            out.push(Instr::new(
                Dst::Reg(scratch_reg),
                Op::Mov {
                    src_ty: HwType::U32,
                    dst_ty: HwType::U32,
                    src: Src::Const(c),
                    round: 0,
                },
            ));
            scratch_reg
        }
        PreVal::ImmU(u) => {
            out.push(Instr::new(
                Dst::Reg(scratch_reg),
                Op::Mov {
                    src_ty: HwType::U32,
                    dst_ty: HwType::U32,
                    src: Src::ImmU(u),
                    round: 0,
                },
            ));
            scratch_reg
        }
        PreVal::ImmI(i) => {
            out.push(Instr::new(
                Dst::Reg(scratch_reg),
                Op::Mov {
                    src_ty: HwType::U32,
                    dst_ty: HwType::U32,
                    src: Src::ImmI(i),
                    round: 0,
                },
            ));
            scratch_reg
        }
    }
}

/// Hoist entry-block constant-offset uniform UBO loads (`ldc.N.k` / `ldc.u`+`stc.u32`),
/// uniform 32-bit Scalar ALU chains, and 32-bit immediate constants into Early Preamble.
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
    let start_const_comp: u16 = (start_vec4 * 4) as u16;
    let mut next_const_comp: u16 = start_const_comp;
    if next_const_comp >= MAX_DIRECT_STC_COMP {
        return;
    }

    let mut new_preamble: Vec<Instr> = Vec::new();
    let mut next_live_shared: u16 = PREAMBLE_LIVE_START;
    let mut hoisted_ldc_ssa: HashMap<u32, (u16, u8)> = HashMap::new();
    let mut hoisted_scalar_const: HashMap<u32, u16> = HashMap::new();
    let mut hoisted_mad_prods: HashMap<(PreVal, bool, PreVal, bool), u16> = HashMap::new();
    let mut hoisted_mad_to_add: HashMap<usize, u16> = HashMap::new();
    let mut hoisted_indices: HashSet<usize> = HashSet::new();
    let mut pre_vals: HashMap<u32, PreVal> = HashMap::new();

    // -------------------------------------------------------------------------
    // Phase 1: Bulk-coalesce contiguous aligned entry-block UBO loads (`ldc.N.k`).
    // Group all entry-block constant-offset `Op::Ldc` by `(bindless, base, ubo_idx)`
    // and check for runs of >= 2 consecutive vec4s starting at a multiple of 4 vec4s
    // (required by Adreno `ldc.k`).
    // -------------------------------------------------------------------------
    let mut ubo_vec4s: HashMap<(bool, u8, u32), BTreeMap<u32, Vec<(usize, u32, u8, u8)>>> =
        HashMap::new();
    for (idx, ins) in shader.blocks[0].instrs.iter().enumerate() {
        let Dst::Ssa(SsaId(dst_id)) = ins.dst else { continue };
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
            if comps >= 1 && comps <= 4 && (comp_offset + comps) <= 4 {
                ubo_vec4s
                    .entry((bindless, base, ubo_idx))
                    .or_default()
                    .entry(vec4_off)
                    .or_default()
                    .push((idx, dst_id, comp_offset, comps));
            }
        }
    }

    // Track which UBO loads were satisfied by bulk `ldc.N.k`!
    let mut bulk_covered: HashSet<usize> = HashSet::new();
    let mut ubo_groups: Vec<((bool, u8, u32), BTreeMap<u32, Vec<(usize, u32, u8, u8)>>)> =
        ubo_vec4s.into_iter().collect();
    ubo_groups.sort_by_key(|(k, _)| *k);

    for ((bindless, base, ubo_idx), vmap) in ubo_groups {
        let offsets: Vec<u32> = vmap.keys().copied().collect();
        let mut i = 0;
        while i < offsets.len() {
            let start_v4 = offsets[i];
            let mut end_i = i;
            while end_i + 1 < offsets.len() && offsets[end_i + 1] == offsets[end_i] + 1 {
                end_i += 1;
            }
            let run_len = (end_i - i + 1) as u32;
            // `ldc.k` requires `start_v4 % 4 == 0` and `dst_const_vec4 % 4 == 0`.
            let aligned_dst_comp = next_const_comp.div_ceil(16) * 16;
            let needed_comps = (run_len * 4) as u16;
            if run_len >= 2
                && (start_v4 & 3) == 0
                && run_len <= 64
                && aligned_dst_comp + needed_comps <= 2048
            {
                next_const_comp = aligned_dst_comp + needed_comps;
                if !new_preamble.is_empty() {
                    emit_ss_nop(&mut new_preamble);
                }
                emit_mova1_u(&mut new_preamble, aligned_dst_comp);
                emit_ss_nop(&mut new_preamble);
                new_preamble.push(Instr::new(
                    Dst::None,
                    Op::LdcK {
                        bindless,
                        base,
                        load_size: run_len as u8,
                        ubo: Src::ImmU(ubo_idx),
                        ubo_uniform: true,
                        offset: Src::ImmU(start_v4),
                        dst_const_comp: aligned_dst_comp,
                    },
                ));
                for k in i..=end_i {
                    let v4 = offsets[k];
                    let base_c = aligned_dst_comp + ((v4 - start_v4) * 4) as u16;
                    for &(ins_idx, dst_id, comp_off, comps) in &vmap[&v4] {
                        hoisted_ldc_ssa.insert(dst_id, (base_c + comp_off as u16, comps));
                        hoisted_indices.insert(ins_idx);
                        bulk_covered.insert(ins_idx);
                    }
                }
            }
            i = end_i + 1;
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Hoist remaining entry-block UBO loads (`ldc.u` + `(sy)stc.u32`)
    // AND uniform 32-bit Scalar ALU chains (reading ONLY from live shared regs
    // `r50.x..r55.w`, pre-existing static/push constants, FLUT, or immediates!).
    //
    // A7xx/A8xx Scalar ALU sync rules (verified against hardware ISA):
    //   - Scalar ALU -> Scalar ALU (same 32-bit width): 0 nops!
    //   - Scalar ALU -> `stc.u32` (Cat6): 1 `(ss)nop` before a batched `stc.u32`!
    //   - `ldc.u` -> first consumer (`stc.u32` or Scalar ALU): `(sy)` flag!
    // -------------------------------------------------------------------------
    let mut hoisted_keys: HashMap<UboLoadKey, (u16, Option<Reg>)> = HashMap::new();
    let mut imm_shared_cache: HashMap<u32, Reg> = HashMap::new();
    let mut pending_stcs: Vec<(u16, Reg)> = Vec::new();
    let mut need_sy_for_ldc = false;
    let mut need_ss_before_scratch = false;
    let mut hoisted_alu_count: usize = 0;

    let flush_pending_stcs = |out: &mut Vec<Instr>,
                              stcs: &mut Vec<(u16, Reg)>,
                              need_sy: &mut bool,
                              need_ss_scratch: &mut bool| {
        if stcs.is_empty() {
            return;
        }
        emit_ss_nop(out);
        let mut i = 0;
        while i < stcs.len() {
            let (c0, r0) = stcs[i];
            let mut run = 1usize;
            while run < 4
                && i + run < stcs.len()
                && stcs[i + run].0 == c0 + run as u16
                && stcs[i + run].1 == r0.offset(run as u16)
            {
                run += 1;
            }
            let mut stc = Instr::new(
                Dst::None,
                Op::Stc {
                    ty: HwType::U32,
                    size: run as u8,
                    dst_const: c0,
                    src: Src::Reg(r0),
                },
            );
            if *need_sy {
                stc.flags.sy = true;
                *need_sy = false;
            }
            out.push(stc);
            i += run;
        }
        stcs.clear();
        *need_ss_scratch = true;
    };

    // Materialize a `PreVal` into a shared register, caching non-FLUT immediates
    // in `r50..r55` when space permits so repeated constants (e.g. `0x3f4ccccd`)
    // are loaded ONCE per wave instead of once per ALU op!
    let load_val_cached = |out: &mut Vec<Instr>,
                           val: PreVal,
                           scratch_slot: u16,
                           next_live: &mut u16,
                           imm_cache: &mut HashMap<u32, Reg>,
                           need_ss_scratch: &mut bool|
     -> Reg {
        match val {
            PreVal::Shared(r) => r,
            PreVal::ImmU(u) => {
                if let Some(&r) = imm_cache.get(&u) {
                    return r;
                }
                if *next_live < PREAMBLE_LIVE_END {
                    let r = Reg::shared_full(*next_live);
                    *next_live += 1;
                    out.push(Instr::new(
                        Dst::Reg(r),
                        Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::ImmU(u),
                            round: 0,
                        },
                    ));
                    imm_cache.insert(u, r);
                    r
                } else {
                    if *need_ss_scratch {
                        emit_ss_nop(out);
                        *need_ss_scratch = false;
                    }
                    load_pre_val_to_shared(out, Reg::shared_full(scratch_slot), val)
                }
            }
            _ => {
                if *need_ss_scratch {
                    emit_ss_nop(out);
                    *need_ss_scratch = false;
                }
                load_pre_val_to_shared(out, Reg::shared_full(scratch_slot), val)
            }
        }
    };

    let resolve_pre = |s: Src, pmap: &HashMap<u32, PreVal>| -> Option<(PreVal, bool)> {
        match s {
            Src::Const(c) if c < start_const_comp => Some((PreVal::StaticConst(c), true)),
            Src::ImmU(u) => Some((PreVal::ImmU(u), false)),
            Src::ImmI(i) => Some((PreVal::ImmI(i), false)),
            Src::Flut(k) => flut_f32_bits(k).map(|u| (PreVal::ImmU(u), false)),
            Src::Ssa(SsaId(id)) => pmap.get(&id).copied().map(|v| {
                let is_dyn = matches!(v, PreVal::Shared(_) | PreVal::StaticConst(_));
                (v, is_dyn)
            }),
            _ => None,
        }
    };

    let entry = &shader.blocks[0];
    for (idx, ins) in entry.instrs.iter().enumerate() {
        let Dst::Ssa(SsaId(dst_id)) = ins.dst else { continue };
        let ssa_info = shader.ssa[dst_id as usize];
        if ssa_info.file != RegFile::Full || ssa_info.fixed_reg.is_some() {
            continue;
        }
        if bulk_covered.contains(&idx) {
            continue;
        }

        match &ins.op {
            Op::Ldc {
                bindless,
                base,
                comp_offset,
                comps,
                ubo: Src::ImmU(ubo_idx),
                offset: Src::ImmU(vec4_off),
                ..
            } if *comps >= 1 && *comps <= 4 => {
                let key = UboLoadKey {
                    bindless: *bindless,
                    base: *base,
                    ubo_idx: *ubo_idx,
                    vec4_off: *vec4_off,
                    comp_offset: *comp_offset,
                    comps: *comps,
                };
                let (dst_const, live_sh) = if let Some(&existing) = hoisted_keys.get(&key) {
                    existing
                } else {
                    if next_const_comp + (*comps as u16) > MAX_DIRECT_STC_COMP {
                        continue;
                    }
                    let base_c = next_const_comp;
                    next_const_comp += *comps as u16;

                    let (ldc_dst, live_opt) =
                        if next_live_shared + (*comps as u16) <= PREAMBLE_LIVE_END {
                            let r = Reg::shared_full(next_live_shared);
                            next_live_shared += *comps as u16;
                            (r, Some(r))
                        } else {
                            flush_pending_stcs(
                                &mut new_preamble,
                                &mut pending_stcs,
                                &mut need_sy_for_ldc,
                                &mut need_ss_before_scratch,
                            );
                            if need_ss_before_scratch {
                                emit_ss_nop(&mut new_preamble);
                                need_ss_before_scratch = false;
                            }
                            (Reg::shared_full(PREAMBLE_SCRATCH_BASE), None)
                        };

                    new_preamble.push(Instr::with_comps(
                        Dst::Reg(ldc_dst),
                        *comps,
                        Op::Ldc {
                            bindless: *bindless,
                            base: *base,
                            comp_offset: *comp_offset,
                            comps: *comps,
                            ubo: Src::ImmU(*ubo_idx),
                            ubo_uniform: true,
                            offset: Src::ImmU(*vec4_off),
                            u: true,
                        },
                    ));
                    let mut stc = Instr::new(
                        Dst::None,
                        Op::Stc {
                            ty: HwType::U32,
                            size: *comps,
                            dst_const: base_c,
                            src: Src::Reg(ldc_dst),
                        },
                    );
                    stc.flags.sy = true;
                    new_preamble.push(stc);
                    need_sy_for_ldc = false;
                    if live_opt.is_none() {
                        need_ss_before_scratch = true;
                    }
                    hoisted_keys.insert(key, (base_c, live_opt));
                    (base_c, live_opt)
                };

                hoisted_ldc_ssa.insert(dst_id, (dst_const, *comps));
                if *comps == 1 {
                    if let Some(r) = live_sh {
                        pre_vals.insert(dst_id, PreVal::Shared(r));
                    }
                }
                hoisted_indices.insert(idx);
            }

            Op::Split {
                src: Src::Ssa(SsaId(vec_id)),
                comp,
            } => {
                if let Some(&(base_c, _)) = hoisted_ldc_ssa.get(vec_id) {
                    if let Some(&(_, Some(r))) =
                        hoisted_keys.values().find(|&&(bc, _)| bc == base_c)
                    {
                        pre_vals.insert(dst_id, PreVal::Shared(r.offset(*comp as u16)));
                    }
                }
            }

            Op::Mov {
                src_ty,
                dst_ty,
                src,
                round: 0,
            } if src_ty == dst_ty && !ins.flags.sat => match *src {
                Src::Const(c) if c < start_const_comp => {
                    pre_vals.insert(dst_id, PreVal::StaticConst(c));
                }
                Src::ImmU(u) => {
                    pre_vals.insert(dst_id, PreVal::ImmU(u));
                }
                Src::ImmI(i) => {
                    pre_vals.insert(dst_id, PreVal::ImmI(i));
                }
                Src::Ssa(SsaId(sid)) => {
                    if let Some(&v) = pre_vals.get(&sid) {
                        pre_vals.insert(dst_id, v);
                    }
                }
                _ => {}
            },

            Op::Copy { src, .. } if !ins.flags.sat => {
                if let Some((v, _)) = resolve_pre(*src, &pre_vals) {
                    pre_vals.insert(dst_id, v);
                }
            }

            // Hoist verified uniform 32-bit Scalar ALU Cat2 ops (0-nop chaining + batched stc)!
            Op::Cat2 {
                op,
                full: true,
                dst_conv: false,
                cond,
                src1,
                mod1,
                src2,
                mod2,
            } if is_safe_scalar_cat2(*op)
                && ssa_info.comps == 1
                && hoisted_alu_count < 24
                && next_const_comp < MAX_DIRECT_STC_COMP
                && next_live_shared < PREAMBLE_LIVE_END =>
            {
                let Some((v1, d1)) = resolve_pre(*src1, &pre_vals) else { continue };
                let (v2_opt, d2) = if op.is_unary() {
                    (None, false)
                } else {
                    let Some((v2, d2)) = resolve_pre(*src2, &pre_vals) else { continue };
                    (Some(v2), d2)
                };
                if !(d1 || d2) {
                    continue;
                }

                let dst_c = next_const_comp;
                next_const_comp += 1;
                hoisted_alu_count += 1;

                let is_flt = is_float_cat2(*op);
                let mut m1 = *mod1;
                let s1_src = match v1 {
                    PreVal::ImmU(u) if is_flt && f32_bits_to_flut(u).is_some() => {
                        let (k, neg) = f32_bits_to_flut(u).unwrap();
                        if neg {
                            m1 = m1.combine_neg();
                        }
                        Src::Flut(k)
                    }
                    PreVal::StaticConst(c) => Src::Const(c),
                    _ => Src::Reg(load_val_cached(
                        &mut new_preamble,
                        v1,
                        PREAMBLE_SCRATCH_BASE,
                        &mut next_live_shared,
                        &mut imm_shared_cache,
                        &mut need_ss_before_scratch,
                    )),
                };

                let mut m2 = *mod2;
                let s2_src = match v2_opt {
                    None => Src::Undef,
                    Some(PreVal::ImmU(u)) if is_flt && f32_bits_to_flut(u).is_some() => {
                        let (k, neg) = f32_bits_to_flut(u).unwrap();
                        if neg {
                            m2 = m2.combine_neg();
                        }
                        Src::Flut(k)
                    }
                    Some(PreVal::ImmI(i)) if !is_flt && (-1024..=1023).contains(&i) => Src::ImmI(i),
                    Some(PreVal::ImmU(u)) if !is_flt && u <= 1023 => Src::ImmI(u as i32),
                    Some(PreVal::StaticConst(c)) if !matches!(s1_src, Src::Const(_)) => {
                        Src::Const(c)
                    }
                    Some(v2) => Src::Reg(load_val_cached(
                        &mut new_preamble,
                        v2,
                        PREAMBLE_SCRATCH_BASE + 1,
                        &mut next_live_shared,
                        &mut imm_shared_cache,
                        &mut need_ss_before_scratch,
                    )),
                };

                // Allocate `r_dst` AFTER loading cached immediates so consecutive
                // vector ALU results (`r51.y, r51.z, r51.w`) stay contiguous for 1 `stc.u32`!
                if next_live_shared >= PREAMBLE_LIVE_END {
                    next_const_comp -= 1;
                    continue;
                }
                let r_dst = Reg::shared_full(next_live_shared);
                next_live_shared += 1;

                let mut alu = Instr::new(
                    Dst::Reg(r_dst),
                    Op::Cat2 {
                        op: *op,
                        full: true,
                        dst_conv: false,
                        cond: *cond,
                        src1: s1_src,
                        mod1: m1,
                        src2: s2_src,
                        mod2: m2,
                    },
                );
                alu.flags.sat = ins.flags.sat;
                if need_sy_for_ldc {
                    alu.flags.sy = true;
                    need_sy_for_ldc = false;
                }
                new_preamble.push(alu);
                pending_stcs.push((dst_c, r_dst));

                hoisted_scalar_const.insert(dst_id, dst_c);
                pre_vals.insert(dst_id, PreVal::Shared(r_dst));
                hoisted_indices.insert(idx);
            }

            // Hoist verified uniform 32-bit Scalar ALU Cat3 ops (`mad.f32`, `sel.b32`, `sel.s32`),
            // OR hoist the wave-uniform product `u1 * u2` inside `mad.f32(u1, u2, div_s3)`
            // so the main shader collapses `mov + mad.f32` into a single `add.f(div_s3, cN)`!
            Op::Cat3 {
                op,
                src1,
                mod1,
                src2,
                mod2,
                src3,
                mod3,
            } if is_safe_scalar_cat3(*op) && ssa_info.comps == 1 => {
                if let (Some((v1, d1)), Some((v2, d2)), Some((v3, d3))) = (
                    resolve_pre(*src1, &pre_vals),
                    resolve_pre(*src2, &pre_vals),
                    resolve_pre(*src3, &pre_vals),
                ) {
                    if !(d1 || d2 || d3)
                        || hoisted_alu_count >= 24
                        || next_const_comp >= MAX_DIRECT_STC_COMP
                        || next_live_shared >= PREAMBLE_LIVE_END
                    {
                        continue;
                    }

                    let dst_c = next_const_comp;
                    next_const_comp += 1;
                    let r_dst = Reg::shared_full(next_live_shared);
                    next_live_shared += 1;
                    hoisted_alu_count += 1;

                    let r_s0 = load_val_cached(
                        &mut new_preamble,
                        v1,
                        PREAMBLE_SCRATCH_BASE,
                        &mut next_live_shared,
                        &mut imm_shared_cache,
                        &mut need_ss_before_scratch,
                    );
                    let r_s1 = load_val_cached(
                        &mut new_preamble,
                        v2,
                        PREAMBLE_SCRATCH_BASE + 1,
                        &mut next_live_shared,
                        &mut imm_shared_cache,
                        &mut need_ss_before_scratch,
                    );
                    let r_s2 = load_val_cached(
                        &mut new_preamble,
                        v3,
                        PREAMBLE_SCRATCH_BASE + 2,
                        &mut next_live_shared,
                        &mut imm_shared_cache,
                        &mut need_ss_before_scratch,
                    );

                    let mut alu = Instr::new(
                        Dst::Reg(r_dst),
                        Op::Cat3 {
                            op: *op,
                            src1: Src::Reg(r_s0),
                            mod1: *mod1,
                            src2: Src::Reg(r_s1),
                            mod2: *mod2,
                            src3: Src::Reg(r_s2),
                            mod3: *mod3,
                        },
                    );
                    alu.flags.sat = ins.flags.sat;
                    if need_sy_for_ldc {
                        alu.flags.sy = true;
                        need_sy_for_ldc = false;
                    }
                    new_preamble.push(alu);
                    pending_stcs.push((dst_c, r_dst));

                    hoisted_scalar_const.insert(dst_id, dst_c);
                    pre_vals.insert(dst_id, PreVal::Shared(r_dst));
                    hoisted_indices.insert(idx);
                } else if *op == Cat3Op::MadF32 && matches!(*src3, Src::Ssa(_)) {
                    let (Some((v1, d1)), Some((v2, d2))) = (
                        resolve_pre(*src1, &pre_vals),
                        resolve_pre(*src2, &pre_vals),
                    ) else {
                        continue;
                    };
                    if !(d1 || d2) {
                        continue;
                    }
                    let key = (v1, *mod1, v2, *mod2);
                    let dst_c = if let Some(&existing_c) = hoisted_mad_prods.get(&key) {
                        existing_c
                    } else {
                        if hoisted_alu_count >= 32 || next_const_comp >= MAX_DIRECT_STC_COMP {
                            continue;
                        }
                        let c = next_const_comp;
                        next_const_comp += 1;
                        hoisted_alu_count += 1;

                        let mut m1 = if *mod1 { SrcMod::Neg } else { SrcMod::None };
                        let s1_src = match v1 {
                            PreVal::ImmU(u) if f32_bits_to_flut(u).is_some() => {
                                let (k, neg) = f32_bits_to_flut(u).unwrap();
                                if neg {
                                    m1 = m1.combine_neg();
                                }
                                Src::Flut(k)
                            }
                            PreVal::StaticConst(sc) => Src::Const(sc),
                            _ => Src::Reg(load_val_cached(
                                &mut new_preamble,
                                v1,
                                PREAMBLE_SCRATCH_BASE,
                                &mut next_live_shared,
                                &mut imm_shared_cache,
                                &mut need_ss_before_scratch,
                            )),
                        };

                        let mut m2 = if *mod2 { SrcMod::Neg } else { SrcMod::None };
                        let s2_src = match v2 {
                            PreVal::ImmU(u) if f32_bits_to_flut(u).is_some() => {
                                let (k, neg) = f32_bits_to_flut(u).unwrap();
                                if neg {
                                    m2 = m2.combine_neg();
                                }
                                Src::Flut(k)
                            }
                            PreVal::StaticConst(sc) if !matches!(s1_src, Src::Const(_)) => {
                                Src::Const(sc)
                            }
                            _ => Src::Reg(load_val_cached(
                                &mut new_preamble,
                                v2,
                                PREAMBLE_SCRATCH_BASE + 1,
                                &mut next_live_shared,
                                &mut imm_shared_cache,
                                &mut need_ss_before_scratch,
                            )),
                        };

                        let use_live = next_live_shared < PREAMBLE_LIVE_END;
                        let r_prod = if use_live {
                            let r = Reg::shared_full(next_live_shared);
                            next_live_shared += 1;
                            r
                        } else {
                            flush_pending_stcs(
                                &mut new_preamble,
                                &mut pending_stcs,
                                &mut need_sy_for_ldc,
                                &mut need_ss_before_scratch,
                            );
                            if need_ss_before_scratch {
                                emit_ss_nop(&mut new_preamble);
                                need_ss_before_scratch = false;
                            }
                            Reg::shared_full(PREAMBLE_SCRATCH_BASE + 3)
                        };

                        let mut mul = Instr::new(
                            Dst::Reg(r_prod),
                            Op::Cat2 {
                                op: Cat2Op::MulF,
                                full: true,
                                dst_conv: false,
                                cond: HwCond::Lt,
                                src1: s1_src,
                                mod1: m1,
                                src2: s2_src,
                                mod2: m2,
                            },
                        );
                        if need_sy_for_ldc {
                            mul.flags.sy = true;
                            need_sy_for_ldc = false;
                        }
                        new_preamble.push(mul);
                        pending_stcs.push((c, r_prod));
                        if !use_live {
                            flush_pending_stcs(
                                &mut new_preamble,
                                &mut pending_stcs,
                                &mut need_sy_for_ldc,
                                &mut need_ss_before_scratch,
                            );
                        }
                        hoisted_mad_prods.insert(key, c);
                        c
                    };
                    hoisted_mad_to_add.insert(idx, dst_c);
                }
            }

            _ => {}
        }
    }

    // Note: keep `pending_stcs` open across Phase 3 so cached immediates and the
    // first 4-wide imm-pool chunk share ONE single `(ss)nop` sync barrier!

    // -------------------------------------------------------------------------
    // Phase 3: Preamble 32-bit Immediate Constant Pool!
    // Collect non-FLUT, non-imm11 32-bit immediates read by Cat2/Cat3 in the main
    // shader (only when a preamble is already worth having or >= 3 distinct imms),
    // upload them via `mov r49.x..w` + `(ss)nop` + `stc.u32`, and rewrite those
    // `Mov(ImmU)` into `Mov(Const(c))` so `opt.rs` folds them directly into ALU!
    // -------------------------------------------------------------------------
    let mut alu_read_ssa: HashSet<u32> = HashSet::new();
    for b in &shader.blocks {
        for ins in &b.instrs {
            match &ins.op {
                Op::Cat2 { src1, src2, .. } => {
                    if let Src::Ssa(SsaId(id)) = *src1 {
                        alu_read_ssa.insert(id);
                    }
                    if let Src::Ssa(SsaId(id)) = *src2 {
                        alu_read_ssa.insert(id);
                    }
                }
                Op::Cat3 { src1, src3, .. } => {
                    if let Src::Ssa(SsaId(id)) = *src1 {
                        alu_read_ssa.insert(id);
                    }
                    if let Src::Ssa(SsaId(id)) = *src3 {
                        alu_read_ssa.insert(id);
                    }
                }
                _ => {}
            }
        }
    }

    let mut imm_pool_order: Vec<u32> = Vec::new();
    let mut imm_to_const: HashMap<u32, u16> = HashMap::new();
    let mut imm_ssa_to_val: HashMap<u32, u32> = HashMap::new();
    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            if bi == 0 && hoisted_indices.contains(&ii) {
                continue;
            }
            let Dst::Ssa(SsaId(dst_id)) = ins.dst else { continue };
            if !alu_read_ssa.contains(&dst_id) || shader.ssa[dst_id as usize].file != RegFile::Full {
                continue;
            }
            if let Op::Mov {
                src_ty,
                dst_ty,
                src: Src::ImmU(u),
                round: 0,
            } = ins.op
            {
                if src_ty == dst_ty && !dst_ty.is_half() && u > 1023 && !is_f32_flut(u) {
                    imm_ssa_to_val.insert(dst_id, u);
                    if !imm_to_const.contains_key(&u) && imm_pool_order.len() < 16 {
                        imm_to_const.insert(u, 0);
                        imm_pool_order.push(u);
                    }
                }
            }
        }
    }

    let emit_imm_pool = !imm_pool_order.is_empty()
        && (!new_preamble.is_empty() || imm_pool_order.len() >= 3)
        && (next_const_comp + imm_pool_order.len() as u16) <= MAX_DIRECT_STC_COMP;

    if emit_imm_pool {
        // Queue `stc.u32` for any pooled immediate ALREADY live in `imm_shared_cache`
        // into `pending_stcs` (shares the exact same `(ss)nop` barrier!), then batch
        // uncached immediates via `r49.x..r49.w` (first chunk also piggybacks on the
        // same `(ss)nop` barrier when `r49.*` isn't pending!).
        let mut uncached: Vec<u32> = Vec::with_capacity(imm_pool_order.len());
        for &u in &imm_pool_order {
            if let Some(&cached_r) = imm_shared_cache.get(&u) {
                let c = next_const_comp;
                next_const_comp += 1;
                imm_to_const.insert(u, c);
                pending_stcs.push((c, cached_r));
            } else {
                uncached.push(u);
            }
        }

        let mut idx = 0;
        if !uncached.is_empty() && !need_ss_before_scratch {
            let chunk = uncached.len().min(4);
            let base_c = next_const_comp;
            next_const_comp += chunk as u16;
            for k in 0..chunk {
                let u = uncached[k];
                imm_to_const.insert(u, base_c + k as u16);
                let r = Reg::shared_full(PREAMBLE_SCRATCH_BASE + k as u16);
                new_preamble.push(Instr::new(
                    Dst::Reg(r),
                    Op::Mov {
                        src_ty: HwType::U32,
                        dst_ty: HwType::U32,
                        src: Src::ImmU(u),
                        round: 0,
                    },
                ));
                pending_stcs.push((base_c + k as u16, r));
            }
            idx = chunk;
        }

        flush_pending_stcs(
            &mut new_preamble,
            &mut pending_stcs,
            &mut need_sy_for_ldc,
            &mut need_ss_before_scratch,
        );

        while idx < uncached.len() {
            let chunk = (uncached.len() - idx).min(4);
            let base_c = next_const_comp;
            next_const_comp += chunk as u16;
            if need_ss_before_scratch {
                emit_ss_nop(&mut new_preamble);
            }
            for k in 0..chunk {
                let u = uncached[idx + k];
                imm_to_const.insert(u, base_c + k as u16);
                new_preamble.push(Instr::new(
                    Dst::Reg(Reg::shared_full(PREAMBLE_SCRATCH_BASE + k as u16)),
                    Op::Mov {
                        src_ty: HwType::U32,
                        dst_ty: HwType::U32,
                        src: Src::ImmU(u),
                        round: 0,
                    },
                ));
            }
            // Scalar ALU `mov r49.*` -> Cat6 `stc.u32` requires only ONE `(ss)nop`!
            emit_ss_nop(&mut new_preamble);
            new_preamble.push(Instr::new(
                Dst::None,
                Op::Stc {
                    ty: HwType::U32,
                    size: chunk as u8,
                    dst_const: base_c,
                    src: Src::Reg(Reg::shared_full(PREAMBLE_SCRATCH_BASE)),
                },
            ));
            need_ss_before_scratch = true;
            idx += chunk;
        }
    } else {
        flush_pending_stcs(
            &mut new_preamble,
            &mut pending_stcs,
            &mut need_sy_for_ldc,
            &mut need_ss_before_scratch,
        );
        imm_to_const.clear();
    }

    if hoisted_ldc_ssa.is_empty()
        && hoisted_scalar_const.is_empty()
        && hoisted_mad_to_add.is_empty()
        && imm_to_const.is_empty()
    {
        return;
    }

    shader.record_const_comp(next_const_comp.saturating_sub(1));
    shader.preamble_instrs.extend(new_preamble);
    shader.has_early_preamble = true;

    // Final Pass: Rewrite hoisted instructions, their Splits, partial MadF32->AddF,
    // and pooled Imms into `Const` operands.
    for (bi, b) in shader.blocks.iter_mut().enumerate() {
        for (ii, ins) in b.instrs.iter_mut().enumerate() {
            if bi == 0 {
                if let Some(&dst_c) = hoisted_mad_to_add.get(&ii) {
                    if let Op::Cat3 {
                        op: Cat3Op::MadF32,
                        src3,
                        mod3,
                        ..
                    } = ins.op
                    {
                        ins.op = Op::Cat2 {
                            op: Cat2Op::AddF,
                            full: true,
                            dst_conv: false,
                            cond: HwCond::Lt,
                            src1: src3,
                            mod1: if mod3 { SrcMod::Neg } else { SrcMod::None },
                            src2: Src::Const(dst_c),
                            mod2: SrcMod::None,
                        };
                        continue;
                    }
                }
            }
            if bi == 0 && hoisted_indices.contains(&ii) {
                if let Dst::Ssa(SsaId(dst_id)) = ins.dst {
                    if let Some(&dst_c) = hoisted_scalar_const.get(&dst_id) {
                        ins.op = Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::Const(dst_c),
                            round: 0,
                        };
                        ins.flags.sat = false;
                    } else if let Some(&(base_c, comps)) = hoisted_ldc_ssa.get(&dst_id) {
                        if comps == 1 {
                            ins.op = Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::Const(base_c),
                                round: 0,
                            };
                        } else {
                            ins.op = Op::Undef;
                        }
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
                    continue;
                }
            }

            if !imm_to_const.is_empty() {
                if let Dst::Ssa(SsaId(dst_id)) = ins.dst {
                    if let Some(&u) = imm_ssa_to_val.get(&dst_id) {
                        if let Some(&c) = imm_to_const.get(&u) {
                            ins.op = Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::Const(c),
                                round: 0,
                            };
                        }
                    }
                }
            }
        }
    }
}
