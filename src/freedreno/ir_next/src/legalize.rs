// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Adreno A7xx / A8xx Legalizer, Scoreboard `(ss)/(sy)/(nopN)`,
// Join-Point `(jp)`, and Relative Branch Offset Resolver.
//
// Adreno A7xx/A8xx explicit synchronization rules:
// - `(sy)` waits for all outstanding long-latency global/UAV/UBO/tex/shfl ops.
// - `(ss)` waits for all outstanding short-latency SFU (Cat4) / LDS (`ldl`) / `getfiberid` ops.
// - ALU RAW latency (Cat1/Cat2/Cat3 -> consumer): 3 cycles (encoded inline as `(nopN)`
//   on the preceding Cat2/Cat3 when `N <= 3`, or explicit `(rpt{N-1})nop`).
// - Cat2 writing `p0` -> Cat0 `br`: 3 delay cycles (2-3 nops).
// - Cat1/Cat2/Cat3 writing GPR -> Cat6 memory/address operand: 3 delay cycles.
// - Shader termination: `end` followed by 4 trailing `nop`s for instruction prefetch.

use ir_next_bindings::ir3_compiler;

use crate::ir::{
    BlockId, Cat3Op, Cat5Desc, Cat5Op, Dst, Instr, Op, Reg, RegFile, Shader, Src,
};
use crate::isa::HwType;

pub struct LinearProgram {
    pub instrs: Vec<Instr>,
    /// Relative signed instruction offset for every `Jump` / `Br` (0 for non-branches).
    pub branch_offsets: Vec<i32>,
}

const RF_SLOTS: usize = 256; // covers r0.x..r63.w (0..255) + p0/a0 mapped via hw_slot()

#[inline(always)]
fn reg_slot(r: Reg) -> usize {
    match r.file {
        RegFile::Full | RegFile::SharedFull => (r.idx as usize) & 0xff,
        // Half reg `hrN.c` shares physical RF slot `idx / 2` with full reg!
        RegFile::Half | RegFile::SharedHalf => ((r.idx as usize) >> 1) & 0xff,
        RegFile::Pred => 248 + ((r.idx as usize) & 3),
        RegFile::Addr => 244 + ((r.idx as usize) & 1),
    }
}

/// Required ALU RAW cycle gap between producer and consumer on Adreno A7xx/A8xx.
/// Returns `delay_cycles + 1` because `elapsed = cycle - last_write_cycle == 1`
/// corresponds to 0 intervening cycles (adjacent instructions).
fn required_alu_gap(
    compiler: &ir3_compiler,
    prod: &Op,
    prod_half: bool,
    cons: &Op,
    cons_half: bool,
    is_cat3_src3_only: bool,
) -> u32 {
    let prod_is_alu = matches!(
        prod,
        Op::Mov { .. } | Op::Cat2 { .. } | Op::Cat3 { .. } | Op::BaryF { .. } | Op::FlatB { .. }
    );
    if !prod_is_alu {
        return 0;
    }
    let non_alu = compiler.delay_slots.non_alu.max(5);
    let alu_to_alu = compiler.delay_slots.alu_to_alu.max(2);
    let delay = match cons {
        Op::Br { .. }
        | Op::Ball { .. }
        | Op::Bany { .. }
        | Op::BrRel { .. }
        | Op::BallRel { .. }
        | Op::BanyRel { .. }
        | Op::Ballot { .. }
        | Op::VoteAny { .. }
        | Op::VoteAll { .. }
        | Op::Kill { .. }
        | Op::Cat4 { .. }
        | Op::Cat5 { .. }
        | Op::QuadShuffle { .. }
        | Op::Ldg { .. }
        | Op::Stg { .. }
        | Op::Ldl { .. }
        | Op::Stl { .. }
        | Op::Ldp { .. }
        | Op::Stp { .. }
        | Op::LdibB { .. }
        | Op::StibB { .. }
        | Op::AtomicB { .. }
        | Op::AtomicL { .. }
        | Op::AtomicG { .. }
        | Op::Ldc { .. }
        | Op::LdcK { .. }
        | Op::Stc { .. }
        | Op::ResinfoB { .. }
        | Op::Shfl { .. } => non_alu,
        Op::Cat3 { op, .. }
            if is_cat3_src3_only
                && matches!(
                    op,
                    Cat3Op::MadF32
                        | Cat3Op::MadF16
                        | Cat3Op::MadU24
                        | Cat3Op::MadS24
                        | Cat3Op::MadU16
                        | Cat3Op::MadS16
                        | Cat3Op::MadshM16
                        | Cat3Op::MadshU16
                ) =>
        {
            let mismatch = if prod_half != cons_half { 3 } else { 0 };
            (alu_to_alu + mismatch).saturating_sub(compiler.delay_slots.cat3_src2_read)
        }
        Op::Cat2 { .. } | Op::Cat3 { .. } | Op::Mov { .. } | Op::BaryF { .. } | Op::FlatB { .. } => {
            let mismatch = if prod_half != cons_half { 3 } else { 0 };
            alu_to_alu + mismatch
        }
        _ => alu_to_alu,
    };
    delay + 1
}

/// Check whether `ins` writes any register slot in `mask`.
fn writes_any_slot(ins: &Instr, mask: &[bool; RF_SLOTS]) -> bool {
    if let Dst::Reg(dr) = ins.dst {
        let comps = ins.dst_comps.max(1) as u16;
        for c in 0..comps {
            if mask[reg_slot(dr.offset(c))] {
                return true;
            }
        }
    }
    false
}

/// Check whether `ins` reads any register slot in `mask`.
fn reads_any_slot(ins: &Instr, mask: &[bool; RF_SLOTS]) -> bool {
    let mut hit = false;
    ins.for_each_src(|s| {
        if let Src::Reg(r) = s {
            let comps = src_comps_for_op(&ins.op, s);
            for c in 0..comps {
                if mask[reg_slot(r.offset(c))] {
                    hit = true;
                }
            }
        }
    });
    hit
}

fn src_comps_for_op(op: &Op, s: Src) -> u16 {
    match op {
        Op::Ldg { addr, .. } if *addr == s => 2,
        Op::Stg { addr, .. } if *addr == s => 2,
        Op::Stg { data, size, .. } if *data == s => *size as u16,
        Op::Stl { data, size, .. } if *data == s => *size as u16,
        Op::Stp { data, size, .. } if *data == s => *size as u16,
        Op::StibB { data, comps, .. } if *data == s => *comps as u16,
        Op::StibB { coord, dim, .. } if *coord == s => *dim as u16,
        Op::LdibB { coord, dim, .. } if *coord == s => *dim as u16,
        Op::AtomicB { coord, coord_comps, .. } if *coord == s => *coord_comps as u16,
        Op::AtomicB { data, data_comps, .. } if *data == s => *data_comps as u16,
        Op::AtomicL { data, data_comps, .. } if *data == s => *data_comps as u16,
        Op::AtomicG { addr, .. } if *addr == s => 2,
        Op::AtomicG { data, data_comps, .. } if *data == s => *data_comps as u16,
        Op::BaryF { ij, .. } if *ij == s => 2,
        Op::Stc { src, size, .. } if *src == s => *size as u16,
        Op::Cat5 { desc, src1, src1_comps, src2, src2_comps, .. } => {
            if let Cat5Desc::BindlessIndirect { samp_tex, .. } = desc {
                if *samp_tex == s {
                    return 2;
                }
            }
            if *src1 == Some(s) {
                return (*src1_comps).max(1) as u16;
            }
            if *src2 == Some(s) {
                return (*src2_comps).max(1) as u16;
            }
            1
        }
        _ => 1,
    }
}

pub fn legalize_and_schedule(
    shader: &mut Shader,
    compiler: &ir3_compiler,
) -> Result<LinearProgram, String> {
    let n_blk = shader.blocks.len();
    if n_blk == 0 {
        return Err("empty shader".to_string());
    }

    // 1. Identify join-point blocks (targets of branches/jumps or >1 predecessor).
    let mut is_jp_block = vec![false; n_blk];
    let mut has_any_branch = false;
    for (bi, b) in shader.blocks.iter().enumerate() {
        if b.preds.len() > 1 {
            is_jp_block[bi] = true;
        }
        for ins in &b.instrs {
            match ins.op {
                Op::Br { target, .. }
                | Op::Ball { target, .. }
                | Op::Bany { target, .. }
                | Op::Shps { target }
                | Op::Getone { target } => {
                    is_jp_block[target.0 as usize] = true;
                    has_any_branch = true;
                }
                Op::Ballot { .. } | Op::VoteAny { .. } | Op::VoteAll { .. } | Op::Elect => {
                    has_any_branch = true;
                }
                Op::Jump { target } => {
                    // Redundant fallthrough jump will be dropped, only real jumps mark jp.
                    if target.0 as usize != bi + 1 {
                        is_jp_block[target.0 as usize] = true;
                        has_any_branch = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Conservative branchstack depth for nested control flow.
    shader.branchstack = if has_any_branch { 4 } else { 0 };

    // 2. Linearize blocks while inserting exact `(ss)` / `(sy)` / `(nopN)` synchronization.
    let mut out: Vec<Instr> = Vec::with_capacity(256);
    let mut blk_instr_start: Vec<usize> = vec![0; n_blk];

    // Scoreboard state across the linearized stream (RAW + Cat4/Cat6 WAR hazards).
    let mut pending_sy = [false; RF_SLOTS];
    let mut pending_ss = [false; RF_SLOTS];
    let mut pending_ss_war = [false; RF_SLOTS];
    let mut pending_ss_or_sy_war = [false; RF_SLOTS];
    let mut any_sy_inflight = false;
    let mut any_ss_inflight = false;

    // Last ALU write cycle, producer op, and half-reg flag per physical slot.
    let mut last_write_cycle = [0u32; RF_SLOTS];
    let mut last_write_op: Vec<Option<Op>> = vec![None; RF_SLOTS];
    let mut last_write_half = [false; RF_SLOTS];
    let mut cycle: u32 = 16; // start > max delay so initial reads see 0 delay

    let sync_all_pending = |ins: &mut Instr,
                            pending_sy: &mut [bool; RF_SLOTS],
                            pending_ss: &mut [bool; RF_SLOTS],
                            pending_ss_war: &mut [bool; RF_SLOTS],
                            pending_ss_or_sy_war: &mut [bool; RF_SLOTS],
                            any_sy: &mut bool,
                            any_ss: &mut bool| {
        if *any_sy {
            ins.flags.sy = true;
            pending_sy.fill(false);
            pending_ss_or_sy_war.fill(false);
            *any_sy = false;
        }
        if *any_ss {
            ins.flags.ss = true;
            pending_ss.fill(false);
            pending_ss_war.fill(false);
            pending_ss_or_sy_war.fill(false);
            *any_ss = false;
        }
    };

    for bi in 0..n_blk {
        blk_instr_start[bi] = out.len();
        let is_jp = is_jp_block[bi];
        let mut need_jp = is_jp;

        // At any join point, conservatively clear ALU cycle tracking (after draining
        // at predecessors) so no cross-edge hazard can slip past.
        if is_jp {
            cycle += 6;
        }

        let block_instrs = std::mem::take(&mut shader.blocks[bi].instrs);
        let blk_len = block_instrs.len();

        for (ii, mut ins) in block_instrs.into_iter().enumerate() {
            // Drop redundant fallthrough jump to immediately next block.
            if ii + 1 == blk_len {
                if let Op::Jump { target } = ins.op {
                    if target.0 as usize == bi + 1 {
                        // Still drain pending scoreboards if next block is a join point!
                        if is_jp_block[bi + 1] && (any_sy_inflight || any_ss_inflight) {
                            let mut nop = Instr::new(Dst::None, Op::Nop);
                            if need_jp {
                                nop.flags.jp = true;
                                need_jp = false;
                            }
                            sync_all_pending(
                                &mut nop,
                                &mut pending_sy,
                                &mut pending_ss,
                                &mut pending_ss_war,
                                &mut pending_ss_or_sy_war,
                                &mut any_sy_inflight,
                                &mut any_ss_inflight,
                            );
                            out.push(nop);
                            cycle += 1;
                        }
                        continue;
                    }
                }
            }

            // Clamp standalone `Op::MovMsk` (`ballot(true)`) to actual hardware wave width
            // (`w64` = 2 dwords in Wave64, `w128` = 4 dwords in Wave128) and zero upper lanes!
            if let Op::MovMsk { comps } = ins.op {
                let hw_comps = comps.min(if shader.double_threadsize { 4 } else { 2 });
                if comps > hw_comps {
                    if let Some(dr) = ins.dst.as_reg() {
                        for c in (hw_comps as u16)..(comps as u16) {
                            let mut z = Instr::new(
                                Dst::Reg(dr.offset(c)),
                                Op::Mov {
                                    src_ty: HwType::U32,
                                    dst_ty: HwType::U32,
                                    src: Src::ImmU(0),
                                    round: 0,
                                },
                            );
                            if need_jp {
                                z.flags.jp = true;
                                need_jp = false;
                            }
                            out.push(z);
                            let slot = reg_slot(dr.offset(c));
                            pending_ss[slot] = true;
                            any_ss_inflight = true;
                            last_write_op[slot] = None;
                            cycle += 1;
                        }
                    }
                    ins.op = Op::MovMsk { comps: hw_comps };
                    ins.dst_comps = hw_comps;
                }
            }

            // Expand Adreno subgroup macros (`Ballot`, `VoteAny`, `VoteAll`, `Elect`)
            // into exact hardware Cat0/Cat1 sequences with relative offsets!
            let is_subgroup_macro = matches!(
                ins.op,
                Op::Ballot { .. } | Op::VoteAny { .. } | Op::VoteAll { .. } | Op::Elect
            );
            if is_subgroup_macro {
                // First wait any ALU RAW delay on the predicate operand (`p0.x`).
                let mut max_wait: u32 = 0;
                ins.for_each_src(|s| {
                    if let Src::Reg(r) = s {
                        let slot = reg_slot(r);
                        if let Some(ref prod_op) = last_write_op[slot] {
                            let req = required_alu_gap(
                                compiler,
                                prod_op,
                                last_write_half[slot],
                                &ins.op,
                                r.file.is_half(),
                                false,
                            );
                            let elapsed = cycle.saturating_sub(last_write_cycle[slot]);
                            if req > elapsed {
                                max_wait = max_wait.max(req - elapsed);
                            }
                        }
                    }
                });
                if max_wait > 0 {
                    let mut rem = max_wait;
                    while rem > 0 {
                        let chunk = rem.min(6);
                        let mut nop = Instr::new(Dst::None, Op::Nop);
                        nop.flags.repeat = (chunk - 1) as u8;
                        if need_jp {
                            nop.flags.jp = true;
                            need_jp = false;
                        }
                        out.push(nop);
                        cycle += chunk;
                        rem -= chunk;
                    }
                }
                // Drain in-flight scoreboards conservatively before subgroup CF.
                if any_sy_inflight || any_ss_inflight {
                    let mut nop = Instr::new(Dst::None, Op::Nop);
                    if need_jp {
                        nop.flags.jp = true;
                        need_jp = false;
                    }
                    sync_all_pending(
                        &mut nop,
                        &mut pending_sy,
                        &mut pending_ss,
                        &mut pending_ss_war,
                        &mut pending_ss_or_sy_war,
                        &mut any_sy_inflight,
                        &mut any_ss_inflight,
                    );
                    out.push(nop);
                    cycle += 1;
                }

                let dr = ins
                    .dst
                    .as_reg()
                    .ok_or("subgroup macro requires allocated dst reg")?;
                match ins.op {
                    Op::Ballot { pred, comps } => {
                        for c in 0..(comps as u16) {
                            let mut init = Instr::new(
                                Dst::Reg(dr.offset(c)),
                                Op::Mov {
                                    src_ty: HwType::U32,
                                    dst_ty: HwType::U32,
                                    src: Src::ImmU(0),
                                    round: 0,
                                },
                            );
                            if need_jp {
                                init.flags.jp = true;
                                need_jp = false;
                            }
                            out.push(init);
                            cycle += 1;
                        }
                        let mut br = Instr::new(
                            Dst::None,
                            Op::BrRel {
                                pred,
                                inv: true,
                                rel: 2,
                            },
                        );
                        br.flags.ss = true;
                        out.push(br);
                        let hw_comps = comps.min(if shader.double_threadsize { 4 } else { 2 });
                        let msk = Instr::with_comps(
                            Dst::Reg(dr),
                            hw_comps,
                            Op::MovMsk { comps: hw_comps },
                        );
                        out.push(msk);
                        let mut join = Instr::new(Dst::None, Op::Nop);
                        join.flags.jp = true;
                        join.flags.ss = true;
                        out.push(join);
                        cycle += 3;
                        for c in 0..(comps as u16) {
                            let slot = reg_slot(dr.offset(c));
                            last_write_op[slot] = None;
                        }
                    }
                    Op::VoteAny { pred } => {
                        let mut init = Instr::new(
                            Dst::Reg(dr),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::ImmU(0),
                                round: 0,
                            },
                        );
                        if need_jp {
                            init.flags.jp = true;
                            need_jp = false;
                        }
                        out.push(init);
                        // Skip `mov 1` if ALL lanes have `!pred` (De Morgan: !any(p) == all(!p)).
                        out.push(Instr::new(
                            Dst::None,
                            Op::BallRel {
                                pred,
                                inv: true,
                                rel: 2,
                            },
                        ));
                        out.push(Instr::new(
                            Dst::Reg(dr),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::ImmU(1),
                                round: 0,
                            },
                        ));
                        let mut join = Instr::new(Dst::None, Op::Nop);
                        join.flags.jp = true;
                        out.push(join);
                        cycle += 4;
                        let slot = reg_slot(dr);
                        last_write_cycle[slot] = cycle - 1;
                        last_write_op[slot] = Some(Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::ImmU(1),
                            round: 0,
                        });
                        last_write_half[slot] = false;
                    }
                    Op::VoteAll { pred } => {
                        let mut init = Instr::new(
                            Dst::Reg(dr),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::ImmU(0),
                                round: 0,
                            },
                        );
                        if need_jp {
                            init.flags.jp = true;
                            need_jp = false;
                        }
                        out.push(init);
                        // Skip `mov 1` if ANY lane has `!pred` (De Morgan: !all(p) == any(!p)).
                        out.push(Instr::new(
                            Dst::None,
                            Op::BanyRel {
                                pred,
                                inv: true,
                                rel: 2,
                            },
                        ));
                        out.push(Instr::new(
                            Dst::Reg(dr),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::ImmU(1),
                                round: 0,
                            },
                        ));
                        let mut join = Instr::new(Dst::None, Op::Nop);
                        join.flags.jp = true;
                        out.push(join);
                        cycle += 4;
                        let slot = reg_slot(dr);
                        last_write_cycle[slot] = cycle - 1;
                        last_write_op[slot] = Some(Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::ImmU(1),
                            round: 0,
                        });
                        last_write_half[slot] = false;
                    }
                    Op::Elect => {
                        let mut init = Instr::new(
                            Dst::Reg(dr),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::ImmU(0),
                                round: 0,
                            },
                        );
                        if need_jp {
                            init.flags.jp = true;
                            need_jp = false;
                        }
                        out.push(init);
                        out.push(Instr::new(Dst::None, Op::GetoneRel { rel: 2 }));
                        out.push(Instr::new(
                            Dst::Reg(dr),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::ImmU(1),
                                round: 0,
                            },
                        ));
                        let mut join = Instr::new(Dst::None, Op::Nop);
                        join.flags.jp = true;
                        out.push(join);
                        cycle += 4;
                        let slot = reg_slot(dr);
                        last_write_cycle[slot] = cycle - 1;
                        last_write_op[slot] = Some(Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::ImmU(1),
                            round: 0,
                        });
                        last_write_half[slot] = false;
                    }
                    _ => unreachable!(),
                }
                continue;
            }

            // Before control-flow / barrier / end instructions, drain all pending
            // scoreboards conservatively so loop back-edges and barriers are 100% safe!
            let is_cf_or_bar = matches!(
                ins.op,
                Op::Jump { .. }
                    | Op::Br { .. }
                    | Op::Ball { .. }
                    | Op::Bany { .. }
                    | Op::Kill { .. }
                    | Op::Shps { .. }
                    | Op::Getone { .. }
                    | Op::Shpe
                    | Op::Bar { .. }
                    | Op::Fence { .. }
                    | Op::End
            );

            // If this instruction requires `a1.x` (`Cat5` BindlessA1* or `LdcK`),
            // emit `mova1 a1.x, imm` + required `non_alu` delay ahead of it!
            let a1_imm_needed: Option<u32> = match &ins.op {
                Op::Cat5 {
                    desc: Cat5Desc::BindlessA1Imm { a1_val, .. },
                    ..
                } => Some(*a1_val),
                Op::Cat5 {
                    desc: Cat5Desc::BindlessIndirect { a1_val: Some(v), .. },
                    ..
                } => Some(*v),
                Op::LdcK { dst_const_comp, .. } => Some(*dst_const_comp as u32),
                _ => None,
            };
            if let Some(a1_val) = a1_imm_needed {
                let mut mova1 = Instr::new(
                    Dst::Reg(Reg { file: RegFile::Addr, idx: 1 }),
                    Op::Mov {
                        src_ty: HwType::U16,
                        dst_ty: HwType::U16,
                        src: Src::ImmU(a1_val),
                        round: 0,
                    },
                );
                if need_jp {
                    mova1.flags.jp = true;
                    need_jp = false;
                }
                out.push(mova1);
                let a1_slot = reg_slot(Reg { file: RegFile::Addr, idx: 1 });
                last_write_cycle[a1_slot] = cycle;
                last_write_op[a1_slot] = Some(Op::Mov {
                    src_ty: HwType::U16,
                    dst_ty: HwType::U16,
                    src: Src::ImmU(a1_val),
                    round: 0,
                });
                last_write_half[a1_slot] = true;
                cycle += 1;
                // Wait non_alu cycles before Cat5/Cat6 reads a1.x!
                let wait = compiler.delay_slots.non_alu.max(5);
                let mut nop = Instr::new(Dst::None, Op::Nop);
                nop.flags.repeat = (wait.min(6) - 1) as u8;
                out.push(nop);
                cycle += wait.min(6);
            }

            // Check if any source needs `(sy)` or `(ss)`.
            let is_bar = matches!(ins.op, Op::Bar { .. });
            let is_mem_or_atomic = matches!(
                ins.op,
                Op::Stg { .. }
                    | Op::StibB { .. }
                    | Op::Stp { .. }
                    | Op::Ldg { .. }
                    | Op::LdibB { .. }
                    | Op::Ldp { .. }
                    | Op::Ldl { .. }
                    | Op::Stl { .. }
                    | Op::AtomicB { .. }
                    | Op::AtomicL { .. }
                    | Op::AtomicG { .. }
            );
            let need_sy = is_bar
                || (any_sy_inflight
                    && (is_cf_or_bar
                        || reads_any_slot(&ins, &pending_sy)
                        || writes_any_slot(&ins, &pending_sy)))
                || (is_mem_or_atomic && any_sy_inflight);
            let need_ss = is_bar
                || (any_ss_inflight
                    && (is_cf_or_bar
                        || reads_any_slot(&ins, &pending_ss)
                        || writes_any_slot(&ins, &pending_ss)))
                || (matches!(ins.op, Op::Ldl { .. } | Op::Stl { .. } | Op::AtomicL { .. })
                    && any_ss_inflight)
                || writes_any_slot(&ins, &pending_ss_war)
                || (!need_sy && writes_any_slot(&ins, &pending_ss_or_sy_war));

            // Compute maximum required ALU RAW delay across all read sources.
            let mut max_wait: u32 = 0;
            ins.for_each_src(|s| {
                if let Src::Reg(r) = s {
                    let comps = src_comps_for_op(&ins.op, s);
                    let cons_half = r.file.is_half();
                    let is_src3_only = matches!(
                        ins.op,
                        Op::Cat3 { src1, src2, src3, .. }
                            if src3 == s && src1 != s && src2 != s
                    );
                    for c in 0..comps {
                        let slot = reg_slot(r.offset(c));
                        if let Some(ref prod_op) = last_write_op[slot] {
                            let req = required_alu_gap(
                                compiler,
                                prod_op,
                                last_write_half[slot],
                                &ins.op,
                                cons_half,
                                is_src3_only,
                            );
                            let elapsed = cycle.saturating_sub(last_write_cycle[slot]);
                            if req > elapsed {
                                max_wait = max_wait.max(req - elapsed);
                            }
                        }
                    }
                }
            });

            // Wait ALU delay slots via inline `(nopN)` on previous Cat2/Cat3 or explicit `nop`.
            if max_wait > 0 {
                let mut rem = max_wait;
                // Can attach inline `(nop1..=3)` to previous Cat2/Cat3 if we are NOT at a jp
                // boundary and previous instr has repeat==0 and nop==0.
                if !need_jp {
                    if let Some(prev) = out.last_mut() {
                        let can_inline = matches!(prev.op, Op::Cat2 { .. } | Op::Cat3 { .. })
                            && prev.flags.repeat == 0
                            && prev.flags.nop == 0;
                        if can_inline {
                            let inline = rem.min(3);
                            prev.flags.nop = inline as u8;
                            cycle += inline;
                            rem -= inline;
                        }
                    }
                }
                while rem > 0 {
                    let chunk = rem.min(6);
                    let mut nop = Instr::new(Dst::None, Op::Nop);
                    nop.flags.repeat = (chunk - 1) as u8;
                    if need_jp {
                        nop.flags.jp = true;
                        need_jp = false;
                    }
                    out.push(nop);
                    cycle += chunk;
                    rem -= chunk;
                }
            }

            // Attach `(jp)` to the first emitted instruction of this block.
            // Never place `(jp)` directly on a control-flow instruction:
            // emit a dedicated `(jp)nop` anchor before control-flow instructions.
            if need_jp {
                if matches!(
                    ins.op,
                    Op::Jump { .. }
                        | Op::Br { .. }
                        | Op::Ball { .. }
                        | Op::Bany { .. }
                        | Op::Kill { .. }
                        | Op::End
                ) {
                    let mut jpnop = Instr::new(Dst::None, Op::Nop);
                    jpnop.flags.jp = true;
                    out.push(jpnop);
                    cycle += 1;
                } else {
                    ins.flags.jp = true;
                }
                need_jp = false;
            }

            // Attach `(sy)` / `(ss)` — note: Cat5 and Cat6 instructions don't encode `(ss)`,
            // so if a Cat5/Cat6 instruction needs `(ss)`, emit a `(ss)nop` right before it!
            let no_ss_field = matches!(
                ins.op,
                Op::Cat5 { .. }
                    | Op::QuadShuffle { .. }
                    | Op::Ldg { .. }
                    | Op::Stg { .. }
                    | Op::Ldl { .. }
                    | Op::Stl { .. }
                    | Op::Ldp { .. }
                    | Op::Stp { .. }
                    | Op::Ldlv { .. }
                    | Op::LdibB { .. }
                    | Op::StibB { .. }
                    | Op::AtomicB { .. }
                    | Op::AtomicL { .. }
                    | Op::AtomicG { .. }
                    | Op::Ldc { .. }
                    | Op::LdcK { .. }
                    | Op::Stc { .. }
                    | Op::Stsc { .. }
                    | Op::ResinfoB { .. }
                    | Op::GetFiberId
                    | Op::Shfl { .. }
            );

            if need_ss && no_ss_field {
                let mut ssnop = Instr::new(Dst::None, Op::Nop);
                ssnop.flags.ss = true;
                if ins.flags.jp {
                    ssnop.flags.jp = true;
                    ins.flags.jp = false;
                }
                out.push(ssnop);
                pending_ss.fill(false);
                pending_ss_war.fill(false);
                pending_ss_or_sy_war.fill(false);
                any_ss_inflight = false;
                cycle += 1;
            } else if need_ss {
                ins.flags.ss = true;
                pending_ss.fill(false);
                pending_ss_war.fill(false);
                pending_ss_or_sy_war.fill(false);
                any_ss_inflight = false;
            }

            if need_sy {
                ins.flags.sy = true;
                pending_sy.fill(false);
                pending_ss_or_sy_war.fill(false);
                any_sy_inflight = false;
            }

            // Track WAR hazards for asynchronous Cat4 (SFU), Cat5 (tex), and Cat6
            // source operands (they may read source regs after issue!).
            let is_store_op = matches!(
                ins.op,
                Op::Stg { .. }
                    | Op::Stl { .. }
                    | Op::Stp { .. }
                    | Op::StibB { .. }
                    | Op::Stc { .. }
            );
            let is_war_ss = is_store_op || ins.is_ss_producer();
            let is_war_sy = ins.is_sy_producer();
            if is_war_ss || is_war_sy {
                ins.for_each_src(|s| {
                    if let Src::Reg(r) = s {
                        let comps = src_comps_for_op(&ins.op, s);
                        for c in 0..comps {
                            let slot = reg_slot(r.offset(c));
                            if is_war_ss {
                                pending_ss_war[slot] = true;
                                any_ss_inflight = true;
                            } else {
                                pending_ss_or_sy_war[slot] = true;
                            }
                        }
                    }
                });
            }

            // Record destination scoreboard / ALU write cycle.
            if let Dst::Reg(dr) = ins.dst {
                let comps = ins.dst_comps.max(1) as u16;
                let is_sy = ins.is_sy_producer();
                let is_ss = ins.is_ss_producer();
                let prod_half = dr.file.is_half();
                for c in 0..comps {
                    let slot = reg_slot(dr.offset(c));
                    if is_sy {
                        pending_sy[slot] = true;
                        any_sy_inflight = true;
                        last_write_op[slot] = None;
                    } else if is_ss {
                        pending_ss[slot] = true;
                        any_ss_inflight = true;
                        last_write_op[slot] = None;
                    } else {
                        last_write_cycle[slot] = cycle;
                        last_write_op[slot] = Some(ins.op.clone());
                        last_write_half[slot] = prod_half;
                    }
                }
            }
            // Stores, atomics, preamble const loads, and barriers engage memory pipelines.
            match ins.op {
                Op::Stg { .. }
                | Op::StibB { .. }
                | Op::Stp { .. }
                | Op::AtomicB { .. }
                | Op::AtomicG { .. }
                | Op::LdcK { .. } => {
                    any_sy_inflight = true;
                }
                Op::Stl { .. } | Op::AtomicL { .. } | Op::Stc { .. } | Op::Stsc { .. } => {
                    any_ss_inflight = true;
                }
                Op::Bar { .. } | Op::Fence { .. } => {
                    any_sy_inflight = true;
                    any_ss_inflight = true;
                }
                _ => {}
            }

            // Expand Adreno fine derivatives (`dsxpp.1` / `dsypp.1`):
            // hardware requires TWO back-to-back instructions (pass 0 with `p=false`,
            // then pass 1 with `p=true`) with NO intervening sync.
            let is_fine_deriv = matches!(
                ins.op,
                Op::Cat5 {
                    op: Cat5Op::Dsxpp1 | Cat5Op::Dsypp1,
                    ..
                }
            );
            if is_fine_deriv {
                let mut pass2 = ins.clone();
                pass2.flags.jp = false;
                pass2.flags.sy = false;
                pass2.flags.ss = false;
                if let Op::Cat5 { ref mut is_proj, .. } = pass2.op {
                    *is_proj = true;
                }
                out.push(ins);
                out.push(pass2);
                cycle += 2;
            } else {
                out.push(ins);
                cycle += 1;
            }
        }

        // If a join-point block was completely empty, emit a `(jp)nop` anchor so
        // branch targets land on a real instruction!
        if need_jp {
            let mut nop = Instr::new(Dst::None, Op::Nop);
            nop.flags.jp = true;
            out.push(nop);
            cycle += 1;
        }
    }

    // Ensure Fragment Shader releases varying local memory via `(ei)` on its
    // last varying fetch (`bary.f`, or trailing dummy `bary.f (ei)r63.x, 0, r0.x`
    // if last varying fetch is `flat.b`/`ldlv` to avoid A7xx/A8xx QCTDD10204462).
    let last_varying_idx = out
        .iter()
        .rposition(|i| matches!(i.op, Op::BaryF { .. } | Op::FlatB { .. } | Op::Ldlv { .. }));
    if let Some(vidx) = last_varying_idx {
        match &mut out[vidx].op {
            Op::BaryF { ei, .. } => {
                *ei = true;
            }
            Op::FlatB { .. } | Op::Ldlv { .. } => {
                // Insert dummy `(ss)bary.f (ei)r63.x, 0, r0.x` right after it!
                // Note: shift blk_instr_start for any block starting after vidx.
                let mut dummy_bary = Instr::new(
                    Dst::Reg(Reg::shared_full(63 * 4)),
                    Op::BaryF {
                        inloc: 0,
                        ij: Src::Reg(Reg::full(0)),
                        ei: true,
                    },
                );
                dummy_bary.flags.ss = true;
                let insert_pos = vidx + 1;
                out.insert(insert_pos, dummy_bary);
                for bs in &mut blk_instr_start {
                    if *bs > vidx {
                        *bs += 1;
                    }
                }
            }
            _ => {}
        }
    }

    // Ensure shader ends with `end` + 4 trailing `nop`s (required by Adreno HW prefetch).
    if !matches!(out.last().map(|i| &i.op), Some(Op::End)) {
        let mut end = Instr::new(Dst::None, Op::End);
        if any_sy_inflight {
            end.flags.sy = true;
        }
        if any_ss_inflight {
            end.flags.ss = true;
        }
        out.push(end);
    }
    for _ in 0..4 {
        out.push(Instr::new(Dst::None, Op::Nop));
    }

    // 3. Patch exact relative signed branch offsets (in 64-bit instruction units).
    let mut branch_offsets = vec![0i32; out.len()];
    for (idx, ins) in out.iter().enumerate() {
        let target: Option<BlockId> = match ins.op {
            Op::Jump { target }
            | Op::Br { target, .. }
            | Op::Ball { target, .. }
            | Op::Bany { target, .. }
            | Op::Shps { target }
            | Op::Getone { target } => Some(target),
            _ => None,
        };
        if let Some(BlockId(t)) = target {
            let target_idx = blk_instr_start[t as usize];
            branch_offsets[idx] = (target_idx as i32) - (idx as i32);
        }
    }

    Ok(LinearProgram {
        instrs: out,
        branch_offsets,
    })
}
