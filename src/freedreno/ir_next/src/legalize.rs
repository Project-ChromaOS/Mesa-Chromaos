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

/// Required ALU RAW cycle gap between an ALU producer and consumer on Adreno A7xx/A8xx.
/// Returns `delay_cycles + 1` because `elapsed = cycle - last_write_cycle == 1`
/// corresponds to 0 intervening cycles (adjacent instructions).
fn required_alu_gap(
    compiler: &ir3_compiler,
    prod_half: bool,
    cons: &Op,
    cons_half: bool,
    is_cat3_src3_only: bool,
) -> u32 {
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
        | Op::Shfl { .. }
        | Op::Movs { .. } => non_alu,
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
    preamble_len: usize,
) -> Result<LinearProgram, String> {
    let n_blk = shader.blocks.len();
    if n_blk == 0 {
        return Err("empty shader".to_string());
    }

    // 0. Peephole branch inversion & single-jump trampoline collapse:
    //    Case 1: `bb[bi]` ends with `Br(pred, inv, next_nonempty); Jump(exit)`
    //            ==> `Br(pred, !inv, exit)` (falls straight into `next_nonempty`).
    //    Case 2: `bb[bi]` ends with `Br(pred, inv, bi+2)` falling through to
    //            trampoline `bb[bi+1]: Jump(exit)` (sole pred `bi`), optionally
    //            followed by fallthrough `bb[bi+2]: Jump(bi+3)` (sole pred `bi`)
    //            ==> `Br(pred, !inv, exit)` + clear dead trampoline(s), removing
    //            an unconditional jump, a taken branch, and `(jp)nop` on every loop iter!
    for bi in 0..n_blk {
        let len = shader.blocks[bi].instrs.len();
        if len >= 2 {
            if let (
                Op::Br { pred, inv, target: t_br },
                Op::Jump { target: t_jmp },
            ) = (
                &shader.blocks[bi].instrs[len - 2].op,
                &shader.blocks[bi].instrs[len - 1].op,
            ) {
                let t_br_i = t_br.0 as usize;
                let t_jmp_i = t_jmp.0 as usize;
                let next_nonempty =
                    ((bi + 1)..n_blk).find(|&k| !shader.blocks[k].instrs.is_empty());
                if next_nonempty == Some(t_br_i) && t_jmp_i != t_br_i {
                    shader.blocks[bi].instrs[len - 2].op = Op::Br {
                        pred: *pred,
                        inv: !*inv,
                        target: *t_jmp,
                    };
                    shader.blocks[bi].instrs.pop();
                    continue;
                }
            }
        }
        if len >= 1 && bi + 2 < n_blk {
            if let Op::Br {
                pred,
                inv,
                target: t_br,
            } = shader.blocks[bi].instrs[len - 1].op
            {
                let t_br_i = t_br.0 as usize;
                if t_br_i == bi + 2
                    && shader.blocks[bi + 1].instrs.len() == 1
                    && shader.blocks[bi + 1].preds.len() == 1
                    && shader.blocks[bi + 1].preds[0].0 as usize == bi
                {
                    if let Op::Jump { target: t_jmp } = shader.blocks[bi + 1].instrs[0].op {
                        let t_jmp_i = t_jmp.0 as usize;
                        if t_jmp_i != t_br_i {
                            shader.blocks[bi].instrs[len - 1].op = Op::Br {
                                pred,
                                inv: !inv,
                                target: t_jmp,
                            };
                            shader.blocks[bi + 1].instrs.clear();
                            shader.blocks[bi + 1].preds.clear();
                            for p in &mut shader.blocks[t_jmp_i].preds {
                                if p.0 as usize == bi + 1 {
                                    *p = BlockId(bi as u32);
                                }
                            }
                            if bi + 3 < n_blk
                                && shader.blocks[bi + 2].instrs.len() == 1
                                && shader.blocks[bi + 2].preds.len() == 1
                                && shader.blocks[bi + 2].preds[0].0 as usize == bi
                            {
                                if let Op::Jump { target: t2 } = shader.blocks[bi + 2].instrs[0].op
                                {
                                    if t2.0 as usize == bi + 3 {
                                        shader.blocks[bi + 2].instrs.clear();
                                        shader.blocks[bi + 2].preds.clear();
                                        for p in &mut shader.blocks[bi + 3].preds {
                                            if p.0 as usize == bi + 2 {
                                                *p = BlockId(bi as u32);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 1. Identify true reconvergence join-point blocks `(jp)`:
    //    On Adreno A7xx/A8xx, `(jp)` triggers hardware branch-stack reconvergence.
    //    A pure loop header (entered via 1 forward fallthrough + 1 back-edge `Jump`)
    //    is NOT a reconvergence point — omitting `(jp)` on loop headers eliminates
    //    per-iteration branch-stack stalls (matching ir3 `mark_xvergence_points`).
    let mut is_jp_block = vec![false; n_blk];
    let mut has_any_branch = false;
    let mut backedge_jmp_cnt = vec![0u32; n_blk];
    for (bi, b) in shader.blocks.iter().enumerate() {
        let fwd_preds = b.preds.iter().filter(|p| (p.0 as usize) < bi).count();
        if fwd_preds > 1 {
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
                    let ti = target.0 as usize;
                    if ti > bi + 1 {
                        // Non-fallthrough forward jump (e.g., if/else merge) -> reconvergence!
                        is_jp_block[ti] = true;
                        has_any_branch = true;
                    } else if ti <= bi {
                        // Loop back-edge jump: only a jp if >=2 back-edges merge (e.g. `continue`).
                        backedge_jmp_cnt[ti] += 1;
                        if backedge_jmp_cnt[ti] > 1 {
                            is_jp_block[ti] = true;
                        }
                        has_any_branch = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Exact conservative branchstack depth from max overlapping CF spans.
    shader.branchstack = if !has_any_branch {
        0
    } else {
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut extra_subg = 0u32;
        for (bi, b) in shader.blocks.iter().enumerate() {
            for ins in &b.instrs {
                match ins.op {
                    Op::Br { target, .. }
                    | Op::Ball { target, .. }
                    | Op::Bany { target, .. } => {
                        let ti = target.0 as usize;
                        spans.push((bi.min(ti), bi.max(ti)));
                    }
                    Op::Jump { target } => {
                        let ti = target.0 as usize;
                        if ti <= bi {
                            spans.push((ti, bi));
                        }
                    }
                    Op::Ballot { .. } | Op::VoteAny { .. } | Op::VoteAll { .. } | Op::Elect => {
                        extra_subg = 1;
                    }
                    _ => {}
                }
            }
        }
        let mut max_depth = 0u32;
        for bi in 0..n_blk {
            let d = spans.iter().filter(|&&(lo, hi)| lo <= bi && bi <= hi).count() as u32;
            max_depth = max_depth.max(d);
        }
        (max_depth + extra_subg).clamp(2, 8)
    };

    // 2. Linearize blocks while inserting exact `(ss)` / `(sy)` / `(nopN)` synchronization.
    let mut out: Vec<Instr> = Vec::with_capacity(256);
    let mut blk_instr_start: Vec<usize> = vec![0; n_blk];

    // Scoreboard state across the linearized stream (RAW + Cat4/Cat6 WAR hazards).
    let mut pending_sy = [false; RF_SLOTS];
    let mut pending_ss = [false; RF_SLOTS];
    let mut pending_ss_scalar = [false; RF_SLOTS];
    let mut pending_ss_war = [false; RF_SLOTS];
    let mut pending_ss_scalar_war = [false; RF_SLOTS];
    let mut pending_ss_or_sy_war = [false; RF_SLOTS];
    let mut any_sy_inflight = false;
    let mut any_ss_inflight = false;

    // Hardware FS initial texture prefetches (`SP_PS_INITIAL_TEX_LOAD_CMD`) run
    // asynchronously on the texture pipe (`sy`) at wave launch — the first shader
    // instruction reading any prefetched register MUST carry `(sy)`!
    for pf in &shader.tex_prefetches {
        let base_reg = if pf.half {
            Reg::half(pf.dst_regid as u16)
        } else {
            Reg::full(pf.dst_regid as u16)
        };
        for c in 0..4u16 {
            if (pf.wrmask & (1u8 << c)) != 0 {
                pending_sy[reg_slot(base_reg.offset(c))] = true;
                any_sy_inflight = true;
            }
        }
    }

    // Last ALU write cycle per physical slot, split by full-width vs half-width producer,
    // plus per-block exit age snapshots so inter-block & join-point ALU delays are exact!
    let mut last_write_full = [0u32; RF_SLOTS];
    let mut last_write_half = [0u32; RF_SLOTS];
    let mut exit_age_full: Vec<[u8; RF_SLOTS]> = vec![[8u8; RF_SLOTS]; n_blk];
    let mut exit_age_half: Vec<[u8; RF_SLOTS]> = vec![[8u8; RF_SLOTS]; n_blk];
    let mut cycle: u32;

    let sync_all_pending = |ins: &mut Instr,
                            pending_sy: &mut [bool; RF_SLOTS],
                            pending_ss: &mut [bool; RF_SLOTS],
                            pending_ss_scalar: &mut [bool; RF_SLOTS],
                            pending_ss_war: &mut [bool; RF_SLOTS],
                            pending_ss_scalar_war: &mut [bool; RF_SLOTS],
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
            pending_ss_scalar.fill(false);
            pending_ss_war.fill(false);
            pending_ss_scalar_war.fill(false);
            pending_ss_or_sy_war.fill(false);
            *any_ss = false;
        }
    };

    for bi in 0..n_blk {
        blk_instr_start[bi] = out.len();
        let is_jp = is_jp_block[bi];
        let mut need_jp = is_jp;

        // Propagate exact minimum ALU-write age across all already-emitted predecessors
        // (meet semilattice: min age = worst-case remaining latency across incoming paths).
        cycle = 16;
        last_write_full.fill(0);
        last_write_half.fill(0);
        if !shader.blocks[bi].preds.is_empty() {
            let mut min_age_full = [8u8; RF_SLOTS];
            let mut min_age_half = [8u8; RF_SLOTS];
            for &p in &shader.blocks[bi].preds {
                let pi = p.0 as usize;
                if pi < bi {
                    for s in 0..RF_SLOTS {
                        min_age_full[s] = min_age_full[s].min(exit_age_full[pi][s]);
                        min_age_half[s] = min_age_half[s].min(exit_age_half[pi][s]);
                    }
                }
            }
            for s in 0..RF_SLOTS {
                if min_age_full[s] < 8 {
                    last_write_full[s] = cycle - min_age_full[s] as u32;
                }
                if min_age_half[s] < 8 {
                    last_write_half[s] = cycle - min_age_half[s] as u32;
                }
            }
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
                                &mut pending_ss_scalar,
                                &mut pending_ss_war,
                                &mut pending_ss_scalar_war,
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
                            last_write_full[slot] = 0;
                            last_write_half[slot] = 0;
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
                        let cons_half = r.file.is_half();
                        if last_write_full[slot] > 0 {
                            let req = required_alu_gap(compiler, false, &ins.op, cons_half, false);
                            let elapsed = cycle.saturating_sub(last_write_full[slot]);
                            if req > elapsed {
                                max_wait = max_wait.max(req - elapsed);
                            }
                        }
                        if last_write_half[slot] > 0 {
                            let req = required_alu_gap(compiler, true, &ins.op, cons_half, false);
                            let elapsed = cycle.saturating_sub(last_write_half[slot]);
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
                        &mut pending_ss_scalar,
                        &mut pending_ss_war,
                        &mut pending_ss_scalar_war,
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
                            last_write_full[slot] = 0;
                            last_write_half[slot] = 0;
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
                        last_write_full[slot] = cycle - 1;
                        last_write_half[slot] = 0;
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
                        last_write_full[slot] = cycle - 1;
                        last_write_half[slot] = 0;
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
                        last_write_full[slot] = cycle - 1;
                        last_write_half[slot] = 0;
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
                last_write_half[a1_slot] = cycle;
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
            let is_scalar_pred = shader.gpu_gen >= 7
                && matches!(ins.dst, Dst::Reg(r) if r.file == RegFile::Pred)
                && matches!(
                    ins.op,
                    Op::Cat2 { op, src1, src2, .. } if {
                        let is_sh = |s: Src| matches!(s, Src::Reg(r) if r.file == RegFile::SharedFull);
                        let is_uni = |s: Src| matches!(s, Src::Const(_) | Src::ImmI(_) | Src::ImmU(_) | Src::Flut(_)) || is_sh(s);
                        if op.is_unary() {
                            is_sh(src1)
                        } else {
                            (is_sh(src1) || is_sh(src2)) && is_uni(src1) && is_uni(src2)
                        }
                    }
                );
            let is_scalar_alu = is_scalar_pred
                || (matches!(
                    ins.op,
                    Op::Mov { .. } | Op::Cat2 { .. } | Op::Cat3 { .. }
                ) && matches!(ins.dst, Dst::Reg(r) if r.file == RegFile::SharedFull));

            let mut defer_backedge_scalar_ss: Option<usize> = None;
            if let Op::Jump { target } = ins.op {
                let tbi = target.0 as usize;
                if tbi <= bi
                    && any_ss_inflight
                    && !pending_ss.iter().any(|&b| b)
                    && !pending_ss_war.iter().any(|&b| b)
                    && !pending_ss_or_sy_war.iter().any(|&b| b)
                {
                    // Only Scalar ALU (`pending_ss_scalar` / `pending_ss_scalar_war`) is pending
                    // at a loop back-edge `Jump` (e.g. `mov r48.z, r48.w; jump #l85`).
                    // Defer `(ss)` onto the first non-scalar-ALU instruction in `target` that
                    // reads/writes those shared regs (hiding scalar ALU + branch latency!).
                    let t_start = blk_instr_start[tbi];
                    for idx in t_start..out.len() {
                        let tins = &out[idx];
                        let t_is_sp = shader.gpu_gen >= 7
                            && matches!(tins.dst, Dst::Reg(r) if r.file == RegFile::Pred)
                            && matches!(
                                tins.op,
                                Op::Cat2 { op, src1, src2, .. } if {
                                    let is_sh = |s: Src| matches!(s, Src::Reg(r) if r.file == RegFile::SharedFull);
                                    let is_uni = |s: Src| matches!(s, Src::Const(_) | Src::ImmI(_) | Src::ImmU(_) | Src::Flut(_)) || is_sh(s);
                                    if op.is_unary() { is_sh(src1) } else { (is_sh(src1) || is_sh(src2)) && is_uni(src1) && is_uni(src2) }
                                }
                            );
                        let t_is_salu = t_is_sp
                            || (matches!(tins.op, Op::Mov { .. } | Op::Cat2 { .. } | Op::Cat3 { .. })
                                && matches!(tins.dst, Dst::Reg(r) if r.file == RegFile::SharedFull));
                        let t_is_cf = matches!(
                            tins.op,
                            Op::Jump { .. } | Op::Br { .. } | Op::Ball { .. } | Op::Bany { .. } | Op::End
                        );
                        if !t_is_salu
                            && (reads_any_slot(tins, &pending_ss_scalar)
                                || writes_any_slot(tins, &pending_ss_scalar)
                                || writes_any_slot(tins, &pending_ss_scalar_war)
                                || t_is_cf)
                        {
                            // Can attach `(ss)` directly iff `tins` supports `(ss)` (Cat0–Cat4).
                            let t_supports_ss = matches!(
                                tins.op,
                                Op::Nop
                                    | Op::Mov { .. }
                                    | Op::Cat2 { .. }
                                    | Op::Cat3 { .. }
                                    | Op::Cat4 { .. }
                                    | Op::BaryF { .. }
                                    | Op::FlatB { .. }
                                    | Op::Br { .. }
                                    | Op::Jump { .. }
                                    | Op::End
                            );
                            if t_supports_ss {
                                defer_backedge_scalar_ss = Some(idx);
                            }
                            break;
                        }
                        if tins.flags.ss {
                            // Already synced before any conflict!
                            defer_backedge_scalar_ss = Some(idx);
                            break;
                        }
                    }
                }
            }
            if let Some(tidx) = defer_backedge_scalar_ss {
                out[tidx].flags.ss = true;
                pending_ss_scalar.fill(false);
                pending_ss_scalar_war.fill(false);
                any_ss_inflight = false;
            }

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
                        || writes_any_slot(&ins, &pending_ss)
                        || (!is_scalar_alu
                            && (reads_any_slot(&ins, &pending_ss_scalar)
                                || writes_any_slot(&ins, &pending_ss_scalar)
                                || writes_any_slot(&ins, &pending_ss_scalar_war)))))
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
                        if last_write_full[slot] > 0 {
                            let req = required_alu_gap(
                                compiler,
                                false,
                                &ins.op,
                                cons_half,
                                is_src3_only,
                            );
                            let elapsed = cycle.saturating_sub(last_write_full[slot]);
                            if req > elapsed {
                                max_wait = max_wait.max(req - elapsed);
                            }
                        }
                        if last_write_half[slot] > 0 {
                            let req = required_alu_gap(
                                compiler,
                                true,
                                &ins.op,
                                cons_half,
                                is_src3_only,
                            );
                            let elapsed = cycle.saturating_sub(last_write_half[slot]);
                            if req > elapsed {
                                max_wait = max_wait.max(req - elapsed);
                            }
                        }
                    }
                }
            });

            // For loop back-edges (`target <= bi`), verify that no ALU write in this
            // block reaches the first 6 cycles of `target` before its RAW delay expires!
            let backedge_target = match ins.op {
                Op::Jump { target }
                | Op::Br { target, .. }
                | Op::Ball { target, .. }
                | Op::Bany { target, .. }
                    if (target.0 as usize) <= bi =>
                {
                    Some(target.0 as usize)
                }
                _ => None,
            };
            if let Some(tbi) = backedge_target {
                let mut t_off: u32 = 1; // branch/jump itself occupies 1 cycle
                let mut tidx = blk_instr_start[tbi];
                while tidx < out.len() && t_off < 7 {
                    let tins = &out[tidx];
                    if matches!(tins.op, Op::Jump { .. } | Op::End) {
                        break;
                    }
                    tins.for_each_src(|s| {
                        if let Src::Reg(r) = s {
                            let comps = src_comps_for_op(&tins.op, s);
                            let cons_half = r.file.is_half();
                            let is_src3_only = matches!(
                                tins.op,
                                Op::Cat3 { src1, src2, src3, .. }
                                    if src3 == s && src1 != s && src2 != s
                            );
                            for c in 0..comps {
                                let slot = reg_slot(r.offset(c));
                                if last_write_full[slot] > 0 {
                                    let req = required_alu_gap(
                                        compiler,
                                        false,
                                        &tins.op,
                                        cons_half,
                                        is_src3_only,
                                    );
                                    let elapsed =
                                        (cycle + t_off).saturating_sub(last_write_full[slot]);
                                    if req > elapsed {
                                        max_wait = max_wait.max(req - elapsed);
                                    }
                                }
                                if last_write_half[slot] > 0 {
                                    let req = required_alu_gap(
                                        compiler,
                                        true,
                                        &tins.op,
                                        cons_half,
                                        is_src3_only,
                                    );
                                    let elapsed =
                                        (cycle + t_off).saturating_sub(last_write_half[slot]);
                                    if req > elapsed {
                                        max_wait = max_wait.max(req - elapsed);
                                    }
                                }
                            }
                        }
                    });
                    if matches!(
                        tins.op,
                        Op::Br { .. } | Op::Ball { .. } | Op::Bany { .. }
                    ) {
                        break;
                    }
                    t_off += 1 + tins.flags.repeat as u32 + tins.flags.nop as u32;
                    tidx += 1;
                }
            }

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
                    | Op::GetSpId
                    | Op::GetWId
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
                pending_ss_scalar.fill(false);
                pending_ss_war.fill(false);
                pending_ss_scalar_war.fill(false);
                pending_ss_or_sy_war.fill(false);
                any_ss_inflight = false;
                cycle += 1;
            } else if need_ss {
                ins.flags.ss = true;
                pending_ss.fill(false);
                pending_ss_scalar.fill(false);
                pending_ss_war.fill(false);
                pending_ss_scalar_war.fill(false);
                pending_ss_or_sy_war.fill(false);
                any_ss_inflight = false;
            }

            if need_sy {
                ins.flags.sy = true;
                pending_sy.fill(false);
                pending_ss_or_sy_war.fill(false);
                any_sy_inflight = false;
            }

            // Track WAR hazards for asynchronous Cat4 (SFU), Cat5 (tex), Cat6, and
            // Scalar ALU source operands (they may read source regs after issue!).
            let is_store_op = matches!(
                ins.op,
                Op::Stg { .. }
                    | Op::Stl { .. }
                    | Op::Stp { .. }
                    | Op::StibB { .. }
                    | Op::Stc { .. }
            );
            let is_war_ss = is_store_op || (ins.is_ss_producer() && !is_scalar_alu);
            let is_war_sy = ins.is_sy_producer();
            if is_war_ss || is_war_sy || is_scalar_alu {
                ins.for_each_src(|s| {
                    if let Src::Reg(r) = s {
                        let comps = src_comps_for_op(&ins.op, s);
                        for c in 0..comps {
                            let slot = reg_slot(r.offset(c));
                            if is_scalar_alu {
                                if r.file == RegFile::SharedFull {
                                    pending_ss_scalar_war[slot] = true;
                                    any_ss_inflight = true;
                                }
                            } else if is_war_ss {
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
                let is_alu = matches!(
                    ins.op,
                    Op::Mov { .. }
                        | Op::Cat2 { .. }
                        | Op::Cat3 { .. }
                        | Op::BaryF { .. }
                        | Op::FlatB { .. }
                );
                let prod_half = dr.file.is_half();
                for c in 0..comps {
                    let slot = reg_slot(dr.offset(c));
                    if is_sy {
                        pending_sy[slot] = true;
                        any_sy_inflight = true;
                        last_write_full[slot] = 0;
                        last_write_half[slot] = 0;
                    } else if is_scalar_pred {
                        // `up0.c` writes `p0.c` asynchronously via `(ss)` (per ir3_legalize.c).
                        pending_ss[slot] = true;
                        any_ss_inflight = true;
                        last_write_full[slot] = 0;
                        last_write_half[slot] = 0;
                    } else if is_scalar_alu {
                        pending_ss_scalar[slot] = true;
                        any_ss_inflight = true;
                        last_write_full[slot] = 0;
                        last_write_half[slot] = 0;
                    } else if is_ss {
                        pending_ss[slot] = true;
                        any_ss_inflight = true;
                        last_write_full[slot] = 0;
                        last_write_half[slot] = 0;
                    } else if is_alu {
                        if prod_half {
                            last_write_half[slot] = cycle;
                        } else {
                            last_write_full[slot] = cycle;
                            last_write_half[slot] = 0;
                        }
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

            // Dynamic `Op::Movs` with a register lane requires loading `a0.x` via
            // `mov.s16s16 a0.x, hr_lane` + `non_alu` delay right before `EncMovsA0`.
            // All RAW/(sy)/(ss)/(jp) waits on `src` and `lane` are already satisfied above!
            if let Op::Movs {
                lane: Src::Reg(lr), ..
            } = ins.op
            {
                let mut mova = Instr::new(
                    Dst::Reg(Reg {
                        file: RegFile::Addr,
                        idx: 0,
                    }),
                    Op::Mov {
                        src_ty: HwType::S16,
                        dst_ty: HwType::S16,
                        src: Src::Reg(lr),
                        round: 0,
                    },
                );
                mova.flags.jp = ins.flags.jp;
                mova.flags.ss = ins.flags.ss;
                mova.flags.sy = ins.flags.sy;
                ins.flags.jp = false;
                ins.flags.ss = false;
                ins.flags.sy = false;
                out.push(mova);
                let wait = compiler.delay_slots.non_alu.max(5);
                let mut nop = Instr::new(Dst::None, Op::Nop);
                nop.flags.repeat = (wait.min(6) - 1) as u8;
                out.push(nop);
                cycle += 1 + wait.min(6);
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

        // Snapshot exact exit ALU write ages for downstream successors.
        for s in 0..RF_SLOTS {
            exit_age_full[bi][s] = if last_write_full[s] > 0 {
                cycle.saturating_sub(last_write_full[s]).min(8) as u8
            } else {
                8
            };
            exit_age_half[bi][s] = if last_write_half[s] > 0 {
                cycle.saturating_sub(last_write_half[s]).min(8) as u8
            } else {
                8
            };
        }
    }

    // Ensure Fragment Shader releases varying local memory via `(ei)` on its
    // last varying fetch (`bary.f`, or trailing dummy `bary.f (ei)r63.x, 0, r0.x`
    // if last varying fetch is `flat.b`/`ldlv` to avoid A7xx/A8xx QCTDD10204462,
    // or leading dummy `bary.f (ei)r63.x, 0, r0.x` when all varyings were moved
    // into hardware `tex_prefetches`!).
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
    } else if !shader.tex_prefetches.is_empty() {
        // Hardware initial tex prefetch without any remaining body bary.f requires
        // a leading dummy `bary.f (ei)r63.x, 0, r0.x` to unblock varying storage!
        let mut dummy_bary = Instr::new(
            Dst::Reg(Reg::shared_full(63 * 4)),
            Op::BaryF {
                inloc: 0,
                ij: Src::Reg(Reg::full(0)),
                ei: true,
            },
        );
        dummy_bary.flags.ss = true;
        out.insert(0, dummy_bary);
        for bs in blk_instr_start.iter_mut().skip(1) {
            *bs += 1;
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

    // 2.5. Adreno `(rpt1..rpt3)` Vector Instruction Packing (shrinks code size &
    //      instruction fetch bandwidth while preserving exact per-cycle timing!).
    if !crate::config().disable_rpt {
        pack_repeats(&mut out, &mut blk_instr_start);
    }

    // 2.6. Adreno Gen8 `(eogm)` End-of-Global-Memory hint (Fragment & Compute only,
    //      runs before `insert_alias_tex` so icache line alignment stays exact):
    //      - If the shader body has ZERO global/UBO/texture memory ops (e.g., all UBOs
    //        hoisted to Early Preamble, even with loops!), emit `(eogm)nop` at entry
    //        so the GPU immediately frees global-memory queue slots for all waves!
    //      - Otherwise (branchless shader with body mem ops), mark the first existing
    //        `nop` after the final Cat5/Cat6 op or emit `(eogm)nop` right after it.
    if unsafe { (*compiler.info).props.has_eolm_eogm }
        && matches!(
            shader.stage,
            compiler::bindings::MESA_SHADER_FRAGMENT | compiler::bindings::MESA_SHADER_COMPUTE
        )
    {
        let last_gm = out.iter().rposition(|i| {
            matches!(
                i.op,
                Op::Cat5 { .. }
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
                    | Op::Shfl { .. }
            )
        });
        if last_gm.is_none() && shader.tex_prefetches.is_empty() && !out.is_empty() {
            let mut eogm_nop = Instr::new(Dst::None, Op::Nop);
            eogm_nop.flags.eogm = true;
            // Inherit `(jp)` if `out[0]` had one (preamble join point stays on instruction 0).
            if out[0].flags.jp {
                eogm_nop.flags.jp = true;
                out[0].flags.jp = false;
            }
            out.insert(0, eogm_nop);
            for bs in blk_instr_start.iter_mut().skip(1) {
                *bs += 1;
            }
        } else if !has_any_branch {
            if let Some(gm_idx) = last_gm {
                if let Some(end_idx) = out.iter().position(|i| matches!(i.op, Op::End)) {
                    if let Some(nop_ins) = out[(gm_idx + 1)..end_idx]
                        .iter_mut()
                        .find(|i| matches!(i.op, Op::Nop))
                    {
                        nop_ins.flags.eogm = true;
                    } else if end_idx > gm_idx + 8 {
                        let mut eogm_nop = Instr::new(Dst::None, Op::Nop);
                        eogm_nop.flags.eogm = true;
                        out.insert(gm_idx + 1, eogm_nop);
                        for bs in &mut blk_instr_start {
                            if *bs > gm_idx {
                                *bs += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2.7. Adreno A6xx+ `(eq)` End-of-Quad helper invocation kill (Fragment Shaders):
    //      On Adreno A6xx–A8xx, implicit-derivative ops (`sam`/`samb`/`getlod`/`dsx`/`dsy`)
    //      do NOT need helper lanes active when they execute — only the calculation of
    //      their coordinate sources needs helpers! Backward dataflow places `(eq)nop`
    //      immediately after the final coordinate-writing instruction (BEFORE the last
    //      `sam`!), skipping up to 50% of helper-lane texture fetches on small triangles!
    if shader.stage == compiler::bindings::MESA_SHADER_FRAGMENT
        && shader.need_pixlod
        && shader.gpu_gen >= 6
    {
        if let Some(end_idx) = out.iter().position(|i| matches!(i.op, Op::End)) {
            let mut needs_helpers = RfHalfMask::default();
            let mut any_helper_op = false;
            let mut last_helper_idx: Option<usize> = None;
            let mut last_cat5_helper_idx: Option<usize> = None;

            for idx in (0..end_idx).rev() {
                let ins = &out[idx];
                let is_direct_helper = matches!(
                    ins.op,
                    Op::QuadShuffle { .. }
                        | Op::MovMsk { .. }
                        | Op::Ball { .. }
                        | Op::Bany { .. }
                        | Op::BallRel { .. }
                        | Op::BanyRel { .. }
                        | Op::Ballot { .. }
                        | Op::VoteAny { .. }
                        | Op::VoteAll { .. }
                        | Op::Elect
                        | Op::ReadFirst { .. }
                        | Op::Movs { .. }
                        | Op::Shfl { .. }
                );
                if is_direct_helper {
                    any_helper_op = true;
                    last_helper_idx = Some(idx);
                    break;
                }

                // Check if this instruction writes any register currently needed by a
                // later implicit-derivative op (`sam`/`samb`/`getlod`/`dsx`/`dsy`).
                let mut writes_helper_reg = false;
                if let Dst::Reg(dr) = ins.dst {
                    match &ins.op {
                        Op::Cat5 { wrmask, .. } => {
                            for c in 0..4u16 {
                                if (*wrmask & (1u8 << c)) != 0
                                    && needs_helpers.any_live(dr.offset(c), 1)
                                {
                                    writes_helper_reg = true;
                                }
                            }
                        }
                        Op::Mov { .. }
                        | Op::BaryF { .. }
                        | Op::FlatB { .. }
                        | Op::Cat2 { .. }
                        | Op::Cat3 { .. } => {
                            if needs_helpers.any_live(dr, (ins.flags.repeat as u16) + 1) {
                                writes_helper_reg = true;
                            }
                        }
                        _ => {
                            if needs_helpers.any_live(dr, ins.dst_comps.max(1) as u16) {
                                writes_helper_reg = true;
                            }
                        }
                    }
                }
                if writes_helper_reg {
                    last_helper_idx = Some(idx);
                    break;
                }

                // Implicit-derivative Cat5 ops require helpers while computing their coords,
                // and `dsx`/`dsy`/`dsxpp.1`/`dsypp.1` need helpers active when they execute
                // (especially when reading preloaded sysval regs like `gl_FragCoord`!).
                if let Op::Cat5 {
                    op:
                        op @ (Cat5Op::Sam
                        | Cat5Op::Samb
                        | Cat5Op::Getlod
                        | Cat5Op::Dsx
                        | Cat5Op::Dsy
                        | Cat5Op::Dsxpp1
                        | Cat5Op::Dsypp1),
                    is_3d,
                    src1,
                    src1_comps,
                    src1_alias,
                    ..
                } = &ins.op
                {
                    any_helper_op = true;
                    if matches!(
                        op,
                        Cat5Op::Dsx | Cat5Op::Dsy | Cat5Op::Dsxpp1 | Cat5Op::Dsypp1
                    ) {
                        last_cat5_helper_idx = Some(last_cat5_helper_idx.map_or(idx, |p| p.max(idx)));
                    }
                    let ncoords: u16 = match op {
                        Cat5Op::Sam | Cat5Op::Samb | Cat5Op::Getlod => {
                            if *is_3d { 3 } else { 2 }
                        }
                        _ => (*src1_comps).max(1) as u16,
                    };
                    if let Some(elems) = src1_alias {
                        for e in elems.iter().take(ncoords as usize) {
                            if let Src::Reg(r) = *e {
                                needs_helpers.mark_reg(r, 1, true);
                            }
                        }
                    } else if let Some(Src::Reg(r)) = *src1 {
                        needs_helpers.mark_reg(r, ncoords, true);
                    }
                }
            }

            if let Some(c5) = last_cat5_helper_idx {
                last_helper_idx = Some(last_helper_idx.map_or(c5, |p| p.max(c5)));
            }

            if !any_helper_op {
                shader.prefetch_end_of_quad = true;
            } else if !has_any_branch {
                let h_idx = last_helper_idx.unwrap_or(0);
                if end_idx > h_idx + 4 {
                    if matches!(out[h_idx + 1].op, Op::Nop) && !out[h_idx + 1].flags.eogm {
                        out[h_idx + 1].flags.eq = true;
                    } else {
                        let mut eq_nop = Instr::new(Dst::None, Op::Nop);
                        eq_nop.flags.eq = true;
                        out.insert(h_idx + 1, eq_nop);
                        for bs in &mut blk_instr_start {
                            if *bs > h_idx {
                                *bs += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2.8. Adreno A7xx/A8xx `(last)` Register-Kill Liveness Analysis (runs before
    //      `insert_alias_tex` so `Cat5.src1_alias` still holds exact physical regs).
    if shader.gpu_gen >= 7 && !crate::config().disable_last {
        mark_last_uses(&mut out, &blk_instr_start, shader);
    }

    // 2.9. Lower Gen7/Gen8 `Cat5` scalar coordinate lists (`src1_alias`) into
    //      zero-cycle `alias.tex` instructions with 16-instr icache line alignment.
    insert_alias_tex(&mut out, &mut blk_instr_start, preamble_len)?;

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

/// Check if source `sm` at repeat offset `m` (`1..=3`) is compatible with base
/// source `s0` under Adreno `(rptN)` rules, returning the required `(r)` flag.
fn check_src_rpt(
    s0: Src,
    sm: Src,
    m: u16,
    allow_imm_r: bool,
    cur_r: Option<bool>,
) -> Option<bool> {
    match (s0, sm) {
        (Src::Reg(r0), Src::Reg(rm)) => {
            if r0.file != rm.file {
                return None;
            }
            if rm.idx == r0.idx {
                if cur_r != Some(true) {
                    Some(false)
                } else {
                    None
                }
            } else if matches!(r0.file, RegFile::Full | RegFile::Half)
                && rm.idx == r0.idx + m
                && (r0.idx as usize) + (m as usize) < 48 * 4
            {
                if cur_r != Some(false) {
                    Some(true)
                } else {
                    None
                }
            } else {
                None
            }
        }
        (Src::Const(c0), Src::Const(cm)) => {
            if cm == c0 {
                if cur_r != Some(true) {
                    Some(false)
                } else {
                    None
                }
            } else if cm == c0 + m {
                if cur_r != Some(false) {
                    Some(true)
                } else {
                    None
                }
            } else {
                None
            }
        }
        (Src::ImmI(a), Src::ImmI(b)) => {
            if a == b {
                if cur_r != Some(true) {
                    Some(false)
                } else {
                    None
                }
            } else if allow_imm_r && b == a + (m as i32) {
                if cur_r != Some(false) {
                    Some(true)
                } else {
                    None
                }
            } else {
                None
            }
        }
        (Src::ImmU(a), Src::ImmU(b)) if a == b => {
            if cur_r != Some(true) {
                Some(false)
            } else {
                None
            }
        }
        (Src::Flut(a), Src::Flut(b)) if a == b => {
            if cur_r != Some(true) {
                Some(false)
            } else {
                None
            }
        }
        (Src::Undef, Src::Undef) => Some(false),
        _ => None,
    }
}

/// Check if `cand` reads any RF slot already written by `dr0.offset(0..k)`.
fn has_intra_rpt_raw(dr0: Reg, k: u16, cand: &Instr) -> bool {
    let mut hit = false;
    cand.for_each_src(|s| {
        if let Src::Reg(r) = s {
            let comps = src_comps_for_op(&cand.op, s);
            for c in 0..comps {
                let rslot = reg_slot(r.offset(c));
                for m in 0..k {
                    if reg_slot(dr0.offset(m)) == rslot {
                        hit = true;
                    }
                }
            }
        }
    });
    hit
}

/// Pack consecutive vector-compatible `Mov`, `BaryF`, `FlatB`, `Cat2`, and `Cat3`
/// instructions into Adreno `(rpt1..rpt3)` instructions while preserving exact
/// cycle timing, intra-group RAW hazards, relative subgroup branches, and block targets.
fn pack_repeats(out: &mut Vec<Instr>, blk_instr_start: &mut [usize]) {
    let n = out.len();
    if n < 2 {
        return;
    }

    // Never merge across block entry points or inside hardcoded `*Rel` branch spans.
    let mut protected = vec![false; n];
    for &start in blk_instr_start.iter() {
        if start < n {
            protected[start] = true;
        }
    }
    for (idx, ins) in out.iter().enumerate() {
        let rel = match ins.op {
            Op::BrRel { rel, .. }
            | Op::BallRel { rel, .. }
            | Op::BanyRel { rel, .. }
            | Op::GetoneRel { rel } => Some(rel),
            _ => None,
        };
        if let Some(r) = rel {
            if r > 0 {
                let end = (idx + r as usize).min(n - 1);
                for p in &mut protected[idx..=end] {
                    *p = true;
                }
            }
        }
    }

    let mut packed: Vec<Instr> = Vec::with_capacity(n);
    let mut old_to_new: Vec<usize> = vec![0; n];
    let mut i = 0usize;

    while i < n {
        let base = &out[i];
        let base_ok = base.flags.repeat == 0
            && base.flags.nop == 0
            && matches!(
                base.dst,
                Dst::Reg(r) if matches!(r.file, RegFile::Full | RegFile::Half)
            )
            && matches!(
                base.op,
                Op::Mov { .. }
                    | Op::BaryF { ei: false, .. }
                    | Op::FlatB { ei: false, .. }
                    | Op::Cat2 { .. }
                    | Op::Cat3 { .. }
            );

        if !base_ok {
            old_to_new[i] = packed.len();
            packed.push(out[i].clone());
            i += 1;
            continue;
        }

        let Dst::Reg(dr0) = base.dst else { unreachable!() };
        let mut s1_r: Option<bool> = None;
        let mut s2_r: Option<bool> = None;
        let mut s3_r: Option<bool> = None;
        let mut best_k = 0usize;
        let mut trailing_nop = 0u8;
        let mut end_with_ei = false;

        for k in 1..=3usize {
            if i + k >= n || protected[i + k] {
                break;
            }
            let cand = &out[i + k];
            if cand.flags.jp
                || cand.flags.ss
                || cand.flags.sy
                || cand.flags.repeat != 0
                || cand.flags.sat != base.flags.sat
                || cand.flags.ul != base.flags.ul
            {
                break;
            }
            // Only allow inline `(nopN)` on the final merged element when `k >= 2`
            // (so splitting out 1 explicit `nop` still reduces total instructions!).
            if cand.flags.nop != 0 && k < 2 {
                break;
            }
            if (dr0.idx as usize) + k >= 48 * 4 {
                break;
            }
            if cand.dst != Dst::Reg(dr0.offset(k as u16)) {
                break;
            }
            if has_intra_rpt_raw(dr0, k as u16, cand) {
                break;
            }

            let m = k as u16;
            let matched = match (&base.op, &cand.op) {
                (
                    Op::Mov {
                        src_ty: st0,
                        dst_ty: dt0,
                        src: src0,
                        round: r0,
                    },
                    Op::Mov {
                        src_ty: stm,
                        dst_ty: dtm,
                        src: srcm,
                        round: rm,
                    },
                ) if st0 == stm && dt0 == dtm && r0 == rm => {
                    if let Some(f1) = check_src_rpt(*src0, *srcm, m, false, s1_r) {
                        s1_r = Some(f1);
                        true
                    } else {
                        false
                    }
                }
                (
                    Op::BaryF {
                        inloc: in0,
                        ij: ij0,
                        ei: false,
                    },
                    Op::BaryF {
                        inloc: inm,
                        ij: ijm,
                        ei: ei_m,
                    },
                ) if *inm == *in0 + m && ij0 == ijm => {
                    s1_r = Some(true);
                    s2_r = Some(false);
                    if *ei_m {
                        end_with_ei = true;
                    }
                    true
                }
                (
                    Op::FlatB {
                        inloc: in0,
                        ei: false,
                    },
                    Op::FlatB {
                        inloc: inm,
                        ei: false,
                    },
                ) if *inm == *in0 + m => {
                    s1_r = Some(true);
                    s2_r = Some(true);
                    true
                }
                (
                    Op::Cat2 {
                        op: op0,
                        full: f0,
                        dst_conv: dc0,
                        cond: c0,
                        src1: a0,
                        mod1: m10,
                        src2: b0,
                        mod2: m20,
                    },
                    Op::Cat2 {
                        op: opm,
                        full: fm,
                        dst_conv: dcm,
                        cond: cm,
                        src1: am,
                        mod1: m1m,
                        src2: bm,
                        mod2: m2m,
                    },
                ) if op0 == opm
                    && f0 == fm
                    && dc0 == dcm
                    && c0 == cm
                    && m10 == m1m
                    && m20 == m2m =>
                {
                    if let Some(f1) = check_src_rpt(*a0, *am, m, false, s1_r) {
                        if op0.is_unary() {
                            s1_r = Some(f1);
                            true
                        } else if let Some(f2) = check_src_rpt(*b0, *bm, m, false, s2_r) {
                            s1_r = Some(f1);
                            s2_r = Some(f2);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                (
                    Op::Cat3 {
                        op: op0,
                        src1: a0,
                        mod1: m10,
                        src2: b0,
                        mod2: m20,
                        src3: c0,
                        mod3: m30,
                    },
                    Op::Cat3 {
                        op: opm,
                        src1: am,
                        mod1: m1m,
                        src2: bm,
                        mod2: m2m,
                        src3: cm,
                        mod3: m3m,
                    },
                ) if op0 == opm && m10 == m1m && m20 == m2m && m30 == m3m => {
                    if let (Some(f1), Some(f2), Some(f3)) = (
                        check_src_rpt(*a0, *am, m, false, s1_r),
                        check_src_rpt(*b0, *bm, m, false, s2_r),
                        check_src_rpt(*c0, *cm, m, false, s3_r),
                    ) {
                        s1_r = Some(f1);
                        s2_r = Some(f2);
                        s3_r = Some(f3);
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            };

            if !matched {
                break;
            }
            best_k = k;
            if cand.flags.nop != 0 {
                trailing_nop = cand.flags.nop;
                break;
            }
            if end_with_ei {
                break;
            }
        }

        let new_idx = packed.len();
        for j in i..=(i + best_k) {
            old_to_new[j] = new_idx;
        }
        let mut head = out[i].clone();
        if best_k > 0 {
            head.flags.repeat = best_k as u8;
            head.flags.src1_r = s1_r.unwrap_or(false);
            head.flags.src2_r = s2_r.unwrap_or(false);
            head.flags.src3_r = s3_r.unwrap_or(false);
            if end_with_ei {
                if let Op::BaryF { ref mut ei, .. } = head.op {
                    *ei = true;
                }
            }
        }
        packed.push(head);
        if trailing_nop > 0 {
            let mut nop = Instr::new(Dst::None, Op::Nop);
            nop.flags.repeat = trailing_nop - 1;
            packed.push(nop);
        }
        i += best_k + 1;
    }

    for bs in blk_instr_start.iter_mut() {
        if *bs < old_to_new.len() {
            *bs = old_to_new[*bs];
        } else {
            *bs = packed.len();
        }
    }
    *out = packed;
}

/// Exact 384-bit merged-RF half-unit mask (`r0.x..r47.w` = half-units 0..384,
/// `hr0.x..hr47.w` = half-units 0..192) for Adreno A7xx/A8xx `(last)` liveness.
#[derive(Copy, Clone, Default, PartialEq, Eq)]
struct RfHalfMask([u64; 6]);

impl RfHalfMask {
    #[inline(always)]
    fn or_with(&mut self, other: &Self) {
        for i in 0..6 {
            self.0[i] |= other.0[i];
        }
    }

    #[inline(always)]
    fn set_unit(&mut self, u: usize, val: bool) {
        if u < 384 {
            let w = u >> 6;
            let b = 1u64 << (u & 63);
            if val {
                self.0[w] |= b;
            } else {
                self.0[w] &= !b;
            }
        }
    }

    #[inline(always)]
    fn get_unit(&self, u: usize) -> bool {
        if u < 384 {
            (self.0[u >> 6] & (1u64 << (u & 63))) != 0
        } else {
            true
        }
    }

    fn mark_reg(&mut self, r: Reg, comps: u16, live: bool) {
        match r.file {
            RegFile::Full => {
                for c in 0..comps {
                    let f = (r.idx + c) as usize;
                    if f < 192 {
                        self.set_unit(f * 2, live);
                        self.set_unit(f * 2 + 1, live);
                    }
                }
            }
            RegFile::Half => {
                for c in 0..comps {
                    let h = (r.idx + c) as usize;
                    if h < 192 {
                        self.set_unit(h, live);
                    }
                }
            }
            _ => {}
        }
    }

    fn any_live(&self, r: Reg, comps: u16) -> bool {
        match r.file {
            RegFile::Full => (0..comps).any(|c| {
                let f = (r.idx + c) as usize;
                f >= 192 || self.get_unit(f * 2) || self.get_unit(f * 2 + 1)
            }),
            RegFile::Half => (0..comps).any(|c| {
                let h = (r.idx + c) as usize;
                h >= 192 || self.get_unit(h)
            }),
            _ => true,
        }
    }
}

fn reg_spans_overlap(a: Reg, a_comps: u16, b: Reg, b_comps: u16) -> bool {
    let span = |r: Reg, comps: u16| -> Option<(u16, u16)> {
        match r.file {
            RegFile::Full => Some((r.idx * 2, (r.idx + comps) * 2)),
            RegFile::Half => Some((r.idx, r.idx + comps)),
            _ => None,
        }
    };
    if let (Some((a0, a1)), Some((b0, b1))) = (span(a, a_comps), span(b, b_comps)) {
        a0 < b1 && b0 < a1
    } else {
        false
    }
}

/// Backward fixed-point physical-RF liveness analysis to annotate final per-fiber
/// GPR reads with Adreno A7xx/A8xx `(last)` kill hints on `Mov`, `BaryF`, `Cat2`,
/// `Cat3`, and `Cat4`.
fn mark_last_uses(out: &mut [Instr], blk_instr_start: &[usize], shader: &Shader) {
    let n_blk = shader.blocks.len();
    if n_blk == 0 || out.is_empty() {
        return;
    }

    let mut stage_out_mask = RfHalfMask::default();
    for so in &shader.stage_outputs {
        if !so.has_gpr {
            continue;
        }
        let r = if so.half {
            Reg::half(so.regid as u16)
        } else {
            Reg::full(so.regid as u16)
        };
        let comps = shader.ssa[so.ssa.0 as usize].comps.max(1) as u16;
        stage_out_mask.mark_reg(r, comps, true);
    }

    let mut blk_live_in = vec![RfHalfMask::default(); n_blk];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_blk).rev() {
            let start = blk_instr_start[bi];
            let end = if bi + 1 < n_blk {
                blk_instr_start[bi + 1]
            } else {
                out.len()
            };

            let mut will_read = RfHalfMask::default();
            for &succ in &shader.blocks[bi].succs {
                will_read.or_with(&blk_live_in[succ.0 as usize]);
            }

            for idx in (start..end).rev() {
                let ins = &mut out[idx];
                if matches!(ins.op, Op::End) {
                    will_read.or_with(&stage_out_mask);
                    continue;
                }

                // 1. Clear physical registers overwritten by this instruction.
                if let Dst::Reg(dr) = ins.dst {
                    match &ins.op {
                        Op::Cat5 { wrmask, .. } => {
                            for c in 0..4u16 {
                                if (*wrmask & (1u8 << c)) != 0 {
                                    will_read.mark_reg(dr.offset(c), 1, false);
                                }
                            }
                        }
                        Op::Mov { .. }
                        | Op::BaryF { .. }
                        | Op::FlatB { .. }
                        | Op::Cat2 { .. }
                        | Op::Cat3 { .. } => {
                            will_read.mark_reg(dr, (ins.flags.repeat as u16) + 1, false);
                        }
                        _ => {
                            will_read.mark_reg(dr, ins.dst_comps.max(1) as u16, false);
                        }
                    }
                }

                // 2. Mark reads and annotate `(last)` on eligible ALU/Mov/BaryF sources.
                ins.flags.src1_last = false;
                ins.flags.src2_last = false;
                ins.flags.src3_last = false;
                let rpt = ins.flags.repeat as u16;

                match &ins.op {
                    Op::Mov { src: Src::Reg(r), .. }
                        if matches!(r.file, RegFile::Full | RegFile::Half) =>
                    {
                        let r = *r;
                        let inc = rpt > 0 && ins.flags.src1_r;
                        let comps = if inc { rpt + 1 } else { 1 };
                        let eligible = rpt == 0 || inc;
                        if eligible && !will_read.any_live(r, comps) {
                            ins.flags.src1_last = true;
                        }
                        will_read.mark_reg(r, comps, true);
                    }
                    Op::BaryF { ij: Src::Reg(r), .. }
                        if matches!(r.file, RegFile::Full | RegFile::Half) =>
                    {
                        let r = *r;
                        if rpt == 0 && !will_read.any_live(r, 2) {
                            ins.flags.src2_last = true;
                        }
                        will_read.mark_reg(r, 2, true);
                    }
                    Op::Cat2 { op, src1, src2, .. } => {
                        let unary = op.is_unary();
                        let s1_reg = match *src1 {
                            Src::Reg(r) if matches!(r.file, RegFile::Full | RegFile::Half) => {
                                Some((r, if rpt > 0 && ins.flags.src1_r { rpt + 1 } else { 1 }, rpt == 0 || ins.flags.src1_r))
                            }
                            _ => None,
                        };
                        let s2_reg = if unary {
                            None
                        } else {
                            match *src2 {
                                Src::Reg(r) if matches!(r.file, RegFile::Full | RegFile::Half) => {
                                    Some((r, if rpt > 0 && ins.flags.src2_r { rpt + 1 } else { 1 }, rpt == 0 || ins.flags.src2_r))
                                }
                                _ => None,
                            }
                        };
                        let rpt_overlap = if rpt > 0 {
                            match (s1_reg, s2_reg) {
                                (Some((r1, c1, _)), Some((r2, c2, _))) => {
                                    reg_spans_overlap(r1, c1, r2, c2)
                                }
                                _ => false,
                            }
                        } else {
                            false
                        };
                        if let Some((r1, c1, elig1)) = s1_reg {
                            if elig1 && !rpt_overlap && !will_read.any_live(r1, c1) {
                                ins.flags.src1_last = true;
                            }
                            will_read.mark_reg(r1, c1, true);
                        }
                        if let Some((r2, c2, elig2)) = s2_reg {
                            if elig2 && !rpt_overlap && !will_read.any_live(r2, c2) {
                                ins.flags.src2_last = true;
                            }
                            will_read.mark_reg(r2, c2, true);
                        }
                    }
                    Op::Cat3 { src1, src2, src3, .. } => {
                        let s1_reg = match *src1 {
                            Src::Reg(r) if matches!(r.file, RegFile::Full | RegFile::Half) => {
                                Some((r, if rpt > 0 && ins.flags.src1_r { rpt + 1 } else { 1 }, rpt == 0 || ins.flags.src1_r))
                            }
                            _ => None,
                        };
                        let s2_reg = match *src2 {
                            Src::Reg(r) if matches!(r.file, RegFile::Full | RegFile::Half) => {
                                Some((r, if rpt > 0 && ins.flags.src2_r { rpt + 1 } else { 1 }))
                            }
                            _ => None,
                        };
                        let s3_reg = match *src3 {
                            Src::Reg(r) if matches!(r.file, RegFile::Full | RegFile::Half) => {
                                Some((r, if rpt > 0 && ins.flags.src3_r { rpt + 1 } else { 1 }, rpt == 0 || ins.flags.src3_r))
                            }
                            _ => None,
                        };
                        let ov12 = matches!((s1_reg, s2_reg), (Some((a, ac, _)), Some((b, bc))) if reg_spans_overlap(a, ac, b, bc));
                        let ov13 = matches!((s1_reg, s3_reg), (Some((a, ac, _)), Some((b, bc, _))) if reg_spans_overlap(a, ac, b, bc));
                        let ov23 = matches!((s2_reg, s3_reg), (Some((a, ac)), Some((b, bc, _))) if reg_spans_overlap(a, ac, b, bc));
                        if let Some((r1, c1, elig1)) = s1_reg {
                            if elig1 && !(rpt > 0 && (ov12 || ov13)) && !will_read.any_live(r1, c1) {
                                ins.flags.src1_last = true;
                            }
                            will_read.mark_reg(r1, c1, true);
                        }
                        if let Some((r2, c2)) = s2_reg {
                            // Cat3 src2 has no hardware `(last)` bit; still mark live!
                            will_read.mark_reg(r2, c2, true);
                        }
                        if let Some((r3, c3, elig3)) = s3_reg {
                            if elig3 && !(rpt > 0 && (ov13 || ov23)) && !will_read.any_live(r3, c3) {
                                ins.flags.src3_last = true;
                            }
                            will_read.mark_reg(r3, c3, true);
                        }
                    }
                    Op::Cat4 { src: Src::Reg(r), .. }
                        if matches!(r.file, RegFile::Full | RegFile::Half) =>
                    {
                        let r = *r;
                        if !will_read.any_live(r, 1) {
                            ins.flags.src1_last = true;
                        }
                        will_read.mark_reg(r, 1, true);
                    }
                    _ => {
                        ins.for_each_src(|s| {
                            if let Src::Reg(r) = s {
                                let comps = src_comps_for_op(&ins.op, s);
                                will_read.mark_reg(r, comps, true);
                            }
                        });
                    }
                }
            }

            if blk_live_in[bi] != will_read {
                blk_live_in[bi] = will_read;
                changed = true;
            }
        }
    }
}

/// Lower post-legalize `Op::Cat5` `src1_alias` scalar coordinate operands into
/// Gen7/Gen8 zero-cycle `Op::AliasTex` instructions right before each `Cat5` op,
/// padding with `nop`s if an `alias.tex..sam` sequence would cross a 16-instr
/// icache line boundary (Adreno hardware erratum workaround).
fn insert_alias_tex(
    out: &mut Vec<Instr>,
    blk_instr_start: &mut [usize],
    preamble_len: usize,
) -> Result<(), String> {
    let any = out.iter().any(|ins| {
        matches!(
            ins.op,
            Op::Cat5 {
                src1_alias: Some(_),
                ..
            } | Op::Cat5 {
                samp_tex_alias: Some(_),
                ..
            } | Op::Cat5 {
                src2_alias: Some(_),
                ..
            }
        )
    });
    if !any {
        return Ok(());
    }

    let n = out.len();
    let mut expanded: Vec<Instr> = Vec::with_capacity(n + 32);
    let mut old_to_new: Vec<usize> = vec![0; n];

    for (idx, mut ins) in std::mem::take(out).into_iter().enumerate() {
        old_to_new[idx] = expanded.len();

        let alias_entries = if let Op::Cat5 {
            ref mut src1,
            src1_comps,
            ref mut src1_alias,
            ref mut samp_tex_alias,
            ref mut src2,
            src2_comps,
            ref mut src2_alias,
            ref mut desc,
            full_src,
            ..
        } = ins.op
        {
            let has_s1 = src1_alias.is_some();
            let has_st = samp_tex_alias.is_some();
            let has_s2 = src2_alias.is_some();
            if has_s1 || has_st || has_s2 {
                // Track occupied full-file virtual/physical slots so alias targets NEVER
                // collide with `src1`, `src2`, or `BindlessIndirect.samp_tex`!
                let mut forbidden_full = [false; 192];
                let mut forbidden_half = [false; 192];
                let mark_forb = |r: Reg, comps: u16, ff: &mut [bool; 192], fh: &mut [bool; 192]| {
                    for c in 0..comps {
                        let i = (r.idx + c) as usize;
                        if i < 192 {
                            match r.file {
                                RegFile::Full => ff[i] = true,
                                RegFile::Half => fh[i] = true,
                                _ => {}
                            }
                        }
                    }
                };
                if !has_s1 {
                    if let Some(Src::Reg(s1r)) = *src1 {
                        mark_forb(s1r, src1_comps.max(1) as u16, &mut forbidden_full, &mut forbidden_half);
                    }
                }
                if !has_s2 {
                    if let Some(Src::Reg(s2r)) = *src2 {
                        mark_forb(s2r, src2_comps.max(1) as u16, &mut forbidden_full, &mut forbidden_half);
                    }
                }
                if !has_st {
                    if let Cat5Desc::BindlessIndirect {
                        samp_tex: Src::Reg(str_r),
                        ..
                    } = desc
                    {
                        mark_forb(*str_r, 2, &mut forbidden_full, &mut forbidden_half);
                    }
                }

                // `(dst_reg, src_operand, is_half)`
                let mut entries: Vec<(Reg, Src, bool)> = Vec::new();

                if let Some(elems) = src1_alias.take() {
                    let mut regs: Vec<Reg> = Vec::with_capacity(elems.len());
                    for e in elems {
                        let r = e
                            .as_reg()
                            .ok_or_else(|| format!("alias.tex coord must be Reg: {e:?}"))?;
                        regs.push(r);
                    }
                    let len = regs.len() as u16;
                    let file = regs[0].file;
                    let is_half = !full_src || file.is_half();
                    let forb = if file == RegFile::Half {
                        &mut forbidden_half
                    } else {
                        &mut forbidden_full
                    };

                    let can_use_r0 = ((regs[0].idx as usize) + (len as usize) <= 192)
                        && (0..len).all(|k| {
                            let slot = (regs[0].idx + k) as usize;
                            !forb[slot]
                        });
                    let base = if can_use_r0 {
                        regs[0]
                    } else {
                        let mut chosen = None;
                        for start in (160..=(192 - len as usize)).chain(0..160) {
                            if (0..len as usize).all(|k| !forb[start + k]) {
                                chosen = Some(Reg {
                                    file,
                                    idx: start as u16,
                                });
                                break;
                            }
                        }
                        chosen.ok_or("no free alias.tex virtual register window")?
                    };
                    for k in 0..len {
                        let target = base.offset(k);
                        forb[target.idx as usize] = true;
                        if regs[k as usize] != target {
                            entries.push((target, Src::Reg(regs[k as usize]), is_half));
                        }
                    }
                    *src1 = Some(Src::Reg(base));
                }

                if let Some([h0, h1]) = samp_tex_alias.take() {
                    // Pick a collision-free 2-slot Full virtual window (prefer r40.x = idx 160).
                    let mut chosen = None;
                    for start in (160..=190).chain(0..160) {
                        if !forbidden_full[start] && !forbidden_full[start + 1] {
                            chosen = Some(Reg::full(start as u16));
                            break;
                        }
                    }
                    let base = chosen.ok_or("no free alias.tex bindless descriptor window")?;
                    forbidden_full[base.idx as usize] = true;
                    forbidden_full[base.idx as usize + 1] = true;
                    entries.push((base, h0, false));
                    entries.push((base.offset(1), h1, false));
                    if let Cat5Desc::BindlessIndirect { samp_tex, .. } = desc {
                        *samp_tex = Src::Reg(base);
                    }
                }

                if let Some(s2_op) = src2_alias.take() {
                    let mut chosen = None;
                    for start in (160..192).chain(0..160) {
                        if !forbidden_full[start] {
                            chosen = Some(Reg::full(start as u16));
                            break;
                        }
                    }
                    let slot = chosen.ok_or("no free alias.tex src2 window")?;
                    entries.push((slot, s2_op, false));
                    *src2 = Some(Src::Reg(slot));
                }

                Some(entries)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(entries) = alias_entries {
            let cnt = entries.len();
            if cnt > 0 {
                let mut move_jp = ins.flags.jp;
                let mut move_sy = ins.flags.sy;
                let mut move_ss = ins.flags.ss;
                ins.flags.jp = false;
                ins.flags.sy = false;
                ins.flags.ss = false;

                // Adreno HW erratum: an `alias.tex..sam` group (`cnt + 1` words)
                // must never cross a 16-instruction icache line boundary!
                let ip = preamble_len + expanded.len();
                if (ip / 16) != ((ip + cnt) / 16) {
                    let pad = 16 - (ip % 16);
                    for pi in 0..pad {
                        let mut nop = Instr::new(Dst::None, Op::Nop);
                        if pi == 0 {
                            nop.flags.jp = move_jp;
                            nop.flags.sy = move_sy;
                            nop.flags.ss = move_ss;
                            move_jp = false;
                            move_sy = false;
                            move_ss = false;
                        }
                        expanded.push(nop);
                    }
                }

                for (ai, (dst_r, src_op, is_half)) in entries.into_iter().enumerate() {
                    let mut ains = Instr::new(
                        Dst::None,
                        Op::AliasTex {
                            dst: dst_r,
                            src: src_op,
                            table_size_minus_one: if ai == 0 { (cnt - 1) as u8 } else { 0 },
                            is_half,
                        },
                    );
                    if ai == 0 {
                        ains.flags.jp = move_jp;
                        ains.flags.sy = move_sy;
                        ains.flags.ss = move_ss;
                    }
                    expanded.push(ains);
                }
            }
        }

        expanded.push(ins);
    }

    for bs in blk_instr_start.iter_mut() {
        if *bs < old_to_new.len() {
            *bs = old_to_new[*bs];
        } else {
            *bs = expanded.len();
        }
    }
    *out = expanded;
    Ok(())
}
