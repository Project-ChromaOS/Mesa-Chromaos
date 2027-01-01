// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Post-RA Intra-Block Latency-Aware List Scheduler for Adreno A7xx/A8xx.
//
// Runs immediately after register allocation (so physical register pressure is
// strictly preserved) and before legalization. Within each barrier-free region
// of a basic block, builds the exact physical RAW/WAR/WAW + memory dependency
// DAG and schedules instructions to:
//   1. Issue long-latency Cat5/Cat6 loads (`ldg`, `ldib.b`, `ldc`, `sam`, `ldp`)
//      as early as possible to maximize memory-level parallelism (MLP).
//   2. Fill Adreno's 3-cycle ALU and 6-cycle ALU->non-ALU RAW delay windows
//      with independent instructions, eliminating `(nopN)` stalls.
//   3. Separate asynchronous Cat4/Cat5/Cat6 source reads from subsequent writes
//      to avoid unnecessary `(ss)/(sy)` WAR stalls.

use ir_next_bindings::ir3_compiler;

use crate::ir::{Cat3Op, Cat5Desc, Cat5Op, Dst, Instr, Op, Reg, RegFile, Shader, Src, SsaId};

const RF_SLOTS: usize = 256;
const MAX_REGION_LEN: usize = 512;

fn alu_rpt_key(op: &Op) -> u16 {
    match op {
        Op::Cat2 { op, full, dst_conv, .. } => {
            1 + ((*op as u16) * 4) + (u16::from(*full) * 2) + u16::from(*dst_conv)
        }
        Op::Cat3 { op, .. } => 300 + (*op as u16),
        Op::Mov { src_ty, dst_ty, round, .. } => {
            400 + ((*src_ty as u16) * 32) + ((*dst_ty as u16) * 4) + (*round as u16)
        }
        Op::BaryF { .. } => 700,
        Op::FlatB { .. } => 701,
        _ => 0,
    }
}

fn is_batchable_tex(op: &Op) -> bool {
    matches!(
        op,
        Op::Cat5 {
            op: Cat5Op::Sam
                | Cat5Op::Saml
                | Cat5Op::Samb
                | Cat5Op::Samgq
                | Cat5Op::Isam
                | Cat5Op::Gather4R
                | Cat5Op::Gather4G
                | Cat5Op::Gather4B
                | Cat5Op::Gather4A,
            ..
        }
    )
}

#[inline(always)]
fn reg_slot(r: Reg) -> usize {
    match r.file {
        RegFile::Full | RegFile::SharedFull => (r.idx as usize) & 0xff,
        RegFile::Half | RegFile::SharedHalf => ((r.idx as usize) >> 1) & 0xff,
        RegFile::Pred => 248 + ((r.idx as usize) & 3),
        RegFile::Addr => 244 + ((r.idx as usize) & 1),
    }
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
        Op::Cat5 {
            desc,
            src1,
            src1_comps,
            src2,
            src2_comps,
            ..
        } => {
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

fn is_region_barrier(op: &Op) -> bool {
    matches!(
        op,
        Op::Input { .. }
            | Op::Phi(_)
            | Op::ParCopy(_)
            | Op::Nop
            | Op::End
            | Op::Jump { .. }
            | Op::Br { .. }
            | Op::Ball { .. }
            | Op::Bany { .. }
            | Op::BrRel { .. }
            | Op::BallRel { .. }
            | Op::BanyRel { .. }
            | Op::GetoneRel { .. }
            | Op::Ballot { .. }
            | Op::VoteAny { .. }
            | Op::VoteAll { .. }
            | Op::Elect
            | Op::ReadFirst { .. }
            | Op::Movs { .. }
            | Op::Kill { .. }
            | Op::Shps { .. }
            | Op::Getone { .. }
            | Op::Shpe
            | Op::MovMsk { .. }
            | Op::LdcK { .. }
            | Op::Stc { .. }
            | Op::Stsc { .. }
            | Op::Bar { .. }
            | Op::Fence { .. }
    )
}

fn is_mem_write(op: &Op) -> bool {
    matches!(
        op,
        Op::Stg { .. }
            | Op::Stl { .. }
            | Op::Stp { .. }
            | Op::StibB { .. }
            | Op::AtomicB { .. }
            | Op::AtomicL { .. }
            | Op::AtomicG { .. }
    )
}

fn is_mem_read_aliasing(op: &Op) -> bool {
    matches!(
        op,
        Op::Ldg { .. } | Op::Ldl { .. } | Op::Ldp { .. } | Op::LdibB { .. } | Op::Cat5 { .. }
    )
}

fn is_non_alu_consumer(op: &Op) -> bool {
    !matches!(
        op,
        Op::Mov { .. } | Op::Cat2 { .. } | Op::Cat3 { .. } | Op::BaryF { .. } | Op::FlatB { .. }
    )
}

fn is_scalar_pred_sched(ins: &Instr) -> bool {
    matches!(ins.dst, Dst::Reg(r) if r.file == RegFile::Pred)
        && matches!(
            ins.op,
            Op::Cat2 { op, src1, src2, .. } if {
                let is_sh = |s: Src| matches!(s, Src::Reg(r) if r.file == RegFile::SharedFull);
                let is_uni = |s: Src| matches!(s, Src::Const(_) | Src::ImmI(_) | Src::ImmU(_) | Src::Flut(_)) || is_sh(s);
                if op.is_unary() { is_sh(src1) } else { (is_sh(src1) || is_sh(src2)) && is_uni(src1) && is_uni(src2) }
            }
        )
}

fn is_scalar_alu_sched(ins: &Instr) -> bool {
    is_scalar_pred_sched(ins)
        || (matches!(ins.op, Op::Mov { .. } | Op::Cat2 { .. } | Op::Cat3 { .. })
            && matches!(ins.dst, Dst::Reg(r) if r.file == RegFile::SharedFull))
}

fn counts_alu_cycle_sched(ins: &Instr) -> bool {
    match ins.op {
        Op::Nop => true,
        Op::Mov { .. }
        | Op::Cat2 { .. }
        | Op::Cat3 { .. }
        | Op::BaryF { .. }
        | Op::FlatB { .. } => !is_scalar_alu_sched(ins),
        _ => false,
    }
}

fn raw_latency(
    compiler: &ir3_compiler,
    prod: &Instr,
    prod_half: bool,
    cons: &Instr,
    cons_half: bool,
    is_cat3_src3_only: bool,
) -> u32 {
    if prod.is_sy_producer() {
        return 64;
    }
    // Scalar ALU -> Scalar ALU (including `mul.f r48.*` -> `cmps up0.x`) uses the
    // 1-cycle fast feedback path on Adreno A7xx/A8xx (ZERO `(ss)` stall!).
    if is_scalar_alu_sched(prod) && is_scalar_alu_sched(cons) {
        return 1;
    }
    if prod.is_ss_producer() || is_scalar_pred_sched(prod) {
        return 14;
    }
    let alu_to_alu = compiler.delay_slots.alu_to_alu.max(2);
    let non_alu = compiler.delay_slots.non_alu.max(5);
    if is_non_alu_consumer(&cons.op) {
        non_alu + 1
    } else {
        let mismatch = if prod_half != cons_half { 3 } else { 0 };
        let mut delay = alu_to_alu + mismatch;
        if is_cat3_src3_only
            && matches!(
                cons.op,
                Op::Cat3 {
                    op: Cat3Op::MadF32
                        | Cat3Op::MadF16
                        | Cat3Op::MadU24
                        | Cat3Op::MadS24
                        | Cat3Op::MadU16
                        | Cat3Op::MadS16
                        | Cat3Op::MadshM16
                        | Cat3Op::MadshU16,
                    ..
                }
            )
        {
            delay = delay.saturating_sub(compiler.delay_slots.cat3_src2_read);
        }
        delay + 1
    }
}

fn schedule_region(instrs: &mut [Instr], compiler: &ir3_compiler, has_preds: bool) {
    let n = instrs.len();
    if n <= 2 {
        return;
    }

    // Adjacency list: `succs[u]` contains `(v, latency)`.
    let mut succs: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    let mut in_deg: Vec<u32> = vec![0; n];

    let mut add_edge = |u: usize, v: usize, lat: u32| {
        if u == v {
            return;
        }
        // Avoid duplicate edges; keep max latency if edge already exists.
        if let Some(e) = succs[u].iter_mut().find(|(dst, _)| *dst == v) {
            if lat > e.1 {
                e.1 = lat;
            }
        } else {
            succs[u].push((v, lat));
            in_deg[v] += 1;
        }
    };

    // Track per-RF-slot last def (index, is_half) and readers since last def.
    let mut last_def: [Option<(usize, bool)>; RF_SLOTS] = [None; RF_SLOTS];
    let mut last_reads: Vec<Vec<(usize, bool)>> = vec![Vec::new(); RF_SLOTS];

    // Conservative memory ordering chains.
    let mut last_mem_w: Option<usize> = None;
    let mut mem_reads_since_w: Vec<usize> = Vec::new();
    // Serialize `a1.x`-using instructions so `mova1` sequences never tangle.
    let mut last_a1_user: Option<usize> = None;

    // Track non-ALU ops that read a block live-in register (no in-region producer) so
    // at loop headers / join blocks (`has_preds`) we defer them past `non_alu` (5) cycles
    // when ready ALU ops exist — eliminating `(jp)(rpt5)nop` inside hot loops!
    let mut reads_live_in = vec![false; n];
    for i in 0..n {
        let ins = &instrs[i];

        // 1. Register RAW dependencies.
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
                    if let Some((def_idx, prod_half)) = last_def[slot] {
                        let lat = raw_latency(
                            compiler,
                            &instrs[def_idx],
                            prod_half,
                            ins,
                            cons_half,
                            is_src3_only,
                        );
                        add_edge(def_idx, i, lat);
                    } else if has_preds
                        && is_non_alu_consumer(&ins.op)
                        && matches!(r.file, RegFile::Full | RegFile::Half)
                    {
                        reads_live_in[i] = true;
                    }
                }
            }
        });

        // 2. Register WAR and WAW dependencies.
        if let Dst::Reg(dr) = ins.dst {
            let comps = ins.dst_comps.max(1) as u16;
            for c in 0..comps {
                let slot = reg_slot(dr.offset(c));
                if let Some((def_idx, _)) = last_def[slot] {
                    // Avoid pulling a WAW writer into an in-flight async sy/ss producer's shadow!
                    let waw_lat = if instrs[def_idx].is_sy_producer() {
                        64
                    } else if instrs[def_idx].is_ss_producer() {
                        14
                    } else {
                        1
                    };
                    add_edge(def_idx, i, waw_lat);
                }
                for &(rd_idx, rd_async) in &last_reads[slot] {
                    // Async Cat4/Cat5/Cat6 readers benefit from strong WAR separation
                    // so SFU batches and `sam` fetches never trigger spurious `(ss)` WAR stalls.
                    let war_lat = if rd_async {
                        if instrs[rd_idx].is_sy_producer() { 32 } else { 14 }
                    } else {
                        1
                    };
                    add_edge(rd_idx, i, war_lat);
                }
            }
        }

        // 3. Memory ordering dependencies.
        let mem_w = is_mem_write(&ins.op);
        let mem_r = is_mem_read_aliasing(&ins.op);
        if mem_w {
            if let Some(prev_w) = last_mem_w {
                add_edge(prev_w, i, 1);
            }
            for &r_idx in &mem_reads_since_w {
                add_edge(r_idx, i, 1);
            }
            mem_reads_since_w.clear();
            last_mem_w = Some(i);
        } else if mem_r {
            if let Some(prev_w) = last_mem_w {
                add_edge(prev_w, i, 1);
            }
            mem_reads_since_w.push(i);
        }

        // 4. Implicit `a1.x` dependency for Cat5 BindlessA1 ops.
        let uses_a1 = matches!(
            ins.op,
            Op::Cat5 {
                desc: Cat5Desc::BindlessA1Imm { .. }
                    | Cat5Desc::BindlessIndirect { a1_val: Some(_), .. },
                ..
            }
        );
        if uses_a1 {
            if let Some(prev) = last_a1_user {
                add_edge(prev, i, 1);
            }
            last_a1_user = Some(i);
        }

        // 5. Update slot trackers (reads first, then writes — handles tied dst==src).
        let is_async_reader =
            ins.is_sy_producer() || ins.is_ss_producer() || is_mem_write(&ins.op);
        ins.for_each_src(|s| {
            if let Src::Reg(r) = s {
                let comps = src_comps_for_op(&ins.op, s);
                for c in 0..comps {
                    let slot = reg_slot(r.offset(c));
                    last_reads[slot].push((i, is_async_reader));
                }
            }
        });
        if let Dst::Reg(dr) = ins.dst {
            let comps = ins.dst_comps.max(1) as u16;
            let is_half = dr.file.is_half();
            for c in 0..comps {
                let slot = reg_slot(dr.offset(c));
                last_def[slot] = Some((i, is_half));
                last_reads[slot].clear();
            }
        }
    }

    // Compute critical-path height backwards (DAG is topologically ordered 0..n).
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let mut h = 0u32;
        for &(v, lat) in &succs[i] {
            h = h.max(height[v] + lat);
        }
        height[i] = h;
    }

    // Priority list scheduling with post-RA `(rptN)` vector continuity affinity
    // and global `(ss)` SFU-batch drain protection.
    let mut ready: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let non_alu_entry = compiler.delay_slots.non_alu.max(5);
    let mut earliest: Vec<u32> = (0..n)
        .map(|i| if reads_live_in[i] { non_alu_entry } else { 0 })
        .collect();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut cur_cycle: u32 = 0;
    let mut prev_rpt_alu: Option<(u16, Reg)> = None;
    // Track currently in-flight `is_ss_producer()` instructions and their direct
    // non-scalar-fast-feedback consumers so we never insert nops to launch a late
    // SFU right before an already-ready `(ss)` consumer drains the previous SFU batch!
    let mut ss_inflight = vec![false; n];
    let mut ss_preds_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for u in 0..n {
        if instrs[u].is_ss_producer() {
            let u_salu = is_scalar_alu_sched(&instrs[u]);
            for &(v, _) in &succs[u] {
                if !(u_salu && is_scalar_alu_sched(&instrs[v])) {
                    ss_preds_of[v].push(u);
                }
            }
        }
    }

    while !ready.is_empty() {
        let any_ready_drains_ss = ready.iter().any(|&r| {
            ss_preds_of[r].iter().any(|&p| ss_inflight[p])
        });
        let best_pos = ready
            .iter()
            .enumerate()
            .min_by_key(|&(_, &idx)| {
                let stall = earliest[idx].saturating_sub(cur_cycle);
                let is_ready_now = stall == 0;
                let load_prio: u8 = if instrs[idx].is_sy_producer() {
                    0
                } else if instrs[idx].is_ss_producer() {
                    1
                } else if is_scalar_pred_sched(&instrs[idx]) {
                    2
                } else {
                    3
                };
                // Keep contiguous same-op vector elements (`rX.x, rX.y, rX.z`) glued
                // together so `pack_repeats()` packs them into `(rpt1..rpt3)`!
                let k = alu_rpt_key(&instrs[idx].op);
                let rpt_cont: u8 = if is_ready_now {
                    if let (Some((pk, pr)), Dst::Reg(dr)) = (prev_rpt_alu, instrs[idx].dst) {
                        if k != 0 && k == pk && dr == pr.offset(1) {
                            0
                        } else {
                            1
                        }
                    } else {
                        1
                    }
                } else {
                    1
                };
                // Avoid starting in the middle of a contiguous `(rptN)` vector (`G,B` before `R`)
                // when the vector head (`dr.idx - 1..3`) is already in `ready` within <= 2 cycles!
                let mut eff_stall = stall;
                // Don't insert nop stalls to launch a brand new SFU right before an
                // already-ready `(ss)` consumer drains the older in-flight SFU batch!
                if any_ready_drains_ss && stall > 0 && instrs[idx].is_ss_producer() {
                    eff_stall = eff_stall.max(16);
                }
                if rpt_cont == 1 && k != 0 {
                    if let Dst::Reg(dr) = instrs[idx].dst {
                        if matches!(dr.file, RegFile::Full | RegFile::Half) {
                            for &other in &ready {
                                if other == idx {
                                    continue;
                                }
                                if alu_rpt_key(&instrs[other].op) == k {
                                    if let Dst::Reg(odr) = instrs[other].dst {
                                        if odr.file == dr.file
                                            && odr.idx < dr.idx
                                            && dr.idx - odr.idx <= 3
                                        {
                                            let head_stall =
                                                earliest[other].saturating_sub(cur_cycle);
                                            if head_stall <= 2 {
                                                eff_stall = eff_stall.max(head_stall + 1);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if eff_stall == 0 {
                    (0u32, rpt_cont, load_prio, std::cmp::Reverse(height[idx]), idx)
                } else {
                    (eff_stall, 1u8, load_prio, std::cmp::Reverse(height[idx]), idx)
                }
            })
            .map(|(pos, _)| pos)
            .unwrap();

        let u = ready.swap_remove(best_pos);
        cur_cycle = cur_cycle.max(earliest[u]);
        order.push(u);

        if ss_preds_of[u].iter().any(|&p| ss_inflight[p]) {
            ss_inflight.fill(false);
        }
        if instrs[u].is_ss_producer() {
            ss_inflight[u] = true;
        }

        let k = alu_rpt_key(&instrs[u].op);
        if k != 0 {
            if let Dst::Reg(dr) = instrs[u].dst {
                if matches!(dr.file, RegFile::Full | RegFile::Half) {
                    prev_rpt_alu = Some((k, dr));
                } else {
                    prev_rpt_alu = None;
                }
            } else {
                prev_rpt_alu = None;
            }
        } else {
            prev_rpt_alu = None;
        }

        for &(v, lat) in &succs[u] {
            let ready_at = cur_cycle + lat;
            if ready_at > earliest[v] {
                earliest[v] = ready_at;
            }
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.push(v);
            }
        }
        if counts_alu_cycle_sched(&instrs[u]) {
            cur_cycle += 1;
        }
    }

    debug_assert_eq!(order.len(), n);
    if order.len() == n {
        let orig: Vec<Option<Instr>> = instrs.iter().cloned().map(Some).collect();
        let mut orig = orig;
        for (dst_idx, &src_idx) in order.iter().enumerate() {
            instrs[dst_idx] = orig[src_idx].take().unwrap();
        }
    }
}

pub fn schedule_post_ra(shader: &mut Shader, compiler: &ir3_compiler) {
    for b in &mut shader.blocks {
        let has_preds = !b.preds.is_empty();
        let len = b.instrs.len();
        let mut start = 0usize;
        while start < len {
            if is_region_barrier(&b.instrs[start].op) {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < len
                && (end - start) < MAX_REGION_LEN
                && !is_region_barrier(&b.instrs[end].op)
            {
                end += 1;
            }
            if end - start > 2 {
                schedule_region(&mut b.instrs[start..end], compiler, has_preds && start == 0);
            }
            start = end;
        }
    }
}

/// Pre-RA Pure-SSA Texture-Batching & Vector-Grouping Scheduler.
///
/// Runs BEFORE register allocation (where zero false WAR/WAW edges exist) on
/// multi-texture regions (`>= 2` `Cat5` texture ops). Hoists UV coordinate setup
/// and batches independent `sam` fetches together under a register-pressure budget
/// (keeping high Adreno A7xx/A8xx wave occupancy with zero spills), reducing
/// serialized `(sy)` stalls while preserving sibling RGB/RGBA channel ordering for
/// contiguous RA and `(rptN)` packing!
pub fn schedule_pre_ra(shader: &mut Shader) {
    let n_ssa = shader.ssa.len();
    if n_ssa == 0 {
        return;
    }

    // Count global SSA uses so we know whether an SSA value dies inside a region.
    let mut global_uses = vec![0u32; n_ssa];
    for b in &shader.blocks {
        for ins in &b.instrs {
            ins.for_each_src(|s| {
                if let Src::Ssa(SsaId(id)) = s {
                    global_uses[id as usize] += 1;
                }
            });
        }
    }
    for out in &shader.stage_outputs {
        if out.has_gpr {
            global_uses[out.ssa.0 as usize] += 1;
        }
    }

    for b in &mut shader.blocks {
        let len = b.instrs.len();
        let mut start = 0usize;
        while start < len {
            let is_bar = |op: &Op| {
                is_region_barrier(op) || matches!(op, Op::TexPrefetch { .. } | Op::Undef)
            };
            if is_bar(&b.instrs[start].op) {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < len && (end - start) < MAX_REGION_LEN && !is_bar(&b.instrs[end].op) {
                end += 1;
            }
            let slice = &mut b.instrs[start..end];
            let tex_cnt = slice.iter().filter(|ins| is_batchable_tex(&ins.op)).count();
            let cat6_load_cnt = slice
                .iter()
                .filter(|ins| {
                    matches!(
                        ins.op,
                        Op::Ldg { .. }
                            | Op::LdibB { .. }
                            | Op::Ldc { .. }
                            | Op::Ldl { .. }
                            | Op::Ldp { .. }
                    )
                })
                .count();
            let sfu_cnt = slice
                .iter()
                .filter(|ins| matches!(ins.op, Op::Cat4 { .. }))
                .count();
            if tex_cnt >= 3 && slice.len() > 4 {
                schedule_pre_ra_region(slice, &shader.ssa, &global_uses);
            } else if sfu_cnt >= 2 && slice.len() >= 5 {
                schedule_pre_ra_sfu_region(slice, &shader.ssa, &global_uses);
            } else if tex_cnt >= 2 && slice.len() > 4 {
                schedule_pre_ra_region(slice, &shader.ssa, &global_uses);
            } else if (tex_cnt + cat6_load_cnt) >= 2 && slice.len() >= 6 {
                schedule_pre_ra_sfu_region(slice, &shader.ssa, &global_uses);
            }
            start = end;
        }
        // Sink pure single-use intra-block `Mov(Imm/Const)` right before its sole user
        // so constant alpha/pad lanes (`1.0`, `0`) never bloat `Collect` live ranges!
        sink_pure_const_movs(&mut b.instrs, &global_uses);
    }
}

fn sink_pure_const_movs(instrs: &mut Vec<Instr>, global_uses: &[u32]) {
    let n = instrs.len();
    if n < 3 {
        return;
    }
    // Find pure `Mov(Imm/Const/Flut)` defs with exactly 1 global use inside this block.
    let mut moved = vec![false; n];
    let mut attach_before: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let Dst::Ssa(SsaId(did)) = instrs[i].dst else { continue };
        if global_uses[did as usize] != 1 {
            continue;
        }
        let is_pure_const = matches!(
            instrs[i].op,
            Op::Mov {
                src: Src::ImmU(_) | Src::ImmI(_) | Src::Const(_) | Src::Flut(_),
                ..
            }
        );
        if !is_pure_const {
            continue;
        }
        // Locate sole use after `i` in the same block (don't cross terminators/barriers).
        let mut use_idx = None;
        for j in (i + 1)..n {
            let mut hit = false;
            instrs[j].for_each_src(|s| {
                if s == Src::Ssa(SsaId(did)) {
                    hit = true;
                }
            });
            if hit {
                use_idx = Some(j);
                break;
            }
        }
        if let Some(u) = use_idx {
            if u > i + 1 {
                moved[i] = true;
                attach_before[u].push(i);
            }
        }
    }
    if !moved.iter().any(|&m| m) {
        return;
    }
    let mut orig: Vec<Option<Instr>> = instrs.drain(..).map(Some).collect();
    for i in 0..n {
        for &m in &attach_before[i] {
            if let Some(ins) = orig[m].take() {
                instrs.push(ins);
            }
        }
        if !moved[i] {
            if let Some(ins) = orig[i].take() {
                instrs.push(ins);
            }
        }
    }
}

fn schedule_pre_ra_region(
    instrs: &mut [Instr],
    ssa_info: &[crate::ir::SsaInfo],
    global_uses: &[u32],
) {
    let n = instrs.len();
    let n_ssa = ssa_info.len();

    // Map region-defined SSA IDs to local instruction index 0..n.
    let mut def_local: Vec<Option<usize>> = vec![None; n_ssa];
    let mut local_uses: Vec<u32> = vec![0; n_ssa];
    for (i, ins) in instrs.iter().enumerate() {
        if let Dst::Ssa(SsaId(id)) = ins.dst {
            def_local[id as usize] = Some(i);
        }
        ins.for_each_src(|s| {
            if let Src::Ssa(SsaId(id)) = s {
                local_uses[id as usize] += 1;
            }
        });
    }

    // Build Pure-SSA + conservative memory ordering DAG.
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<u32> = vec![0; n];

    let mut add_edge = |u: usize, v: usize| {
        if u == v || succs[u].contains(&v) {
            return;
        }
        succs[u].push(v);
        preds[v].push(u);
        in_deg[v] += 1;
    };

    let mut last_mem_w: Option<usize> = None;
    let mut mem_reads: Vec<usize> = Vec::new();
    for (i, ins) in instrs.iter().enumerate() {
        ins.for_each_src(|s| {
            if let Src::Ssa(SsaId(id)) = s {
                if let Some(d) = def_local[id as usize] {
                    add_edge(d, i);
                }
            }
        });
        let mw = is_mem_write(&ins.op);
        let mr = is_mem_read_aliasing(&ins.op);
        if mw {
            if let Some(pw) = last_mem_w {
                add_edge(pw, i);
            }
            for &r in &mem_reads {
                add_edge(r, i);
            }
            mem_reads.clear();
            last_mem_w = Some(i);
        } else if mr {
            if let Some(pw) = last_mem_w {
                add_edge(pw, i);
            }
            mem_reads.push(i);
        }
    }

    // Mark every instruction that feeds (directly or transitively) a batchable texture op.
    let mut feeds_tex = vec![false; n];
    for i in (0..n).rev() {
        if is_batchable_tex(&instrs[i].op) {
            feeds_tex[i] = true;
        } else if succs[i].iter().any(|&v| feeds_tex[v]) {
            feeds_tex[i] = true;
        }
    }

    // Track remaining uses inside this region to estimate live scalar pressure cleanly.
    // Ignore `Op::Split` since it aliases its parent vector at zero register cost.
    let mut rem_uses = local_uses.clone();
    let mut is_split_ssa = vec![false; n_ssa];
    let mut split_parent: Vec<Option<usize>> = vec![None; n_ssa];
    for ins in instrs.iter() {
        if let (Dst::Ssa(SsaId(did)), Op::Split { src: Src::Ssa(SsaId(pid)), .. }) =
            (ins.dst, &ins.op)
        {
            is_split_ssa[did as usize] = true;
            split_parent[did as usize] = Some(*pid as usize);
        }
    }
    // Count how many non-Split uses keep each vector parent live.
    let mut parent_live_uses = vec![0u32; n_ssa];
    for ins in instrs.iter() {
        if matches!(ins.op, Op::Split { .. }) {
            continue;
        }
        ins.for_each_src(|s| {
            if let Src::Ssa(SsaId(id)) = s {
                if let Some(p) = split_parent[id as usize] {
                    parent_live_uses[p] += 1;
                } else {
                    parent_live_uses[id as usize] += 1;
                }
            }
        });
    }

    // Initial live scalars = externally-defined values used inside this region.
    let mut live_scalars: i32 = 0;
    for (id, &lu) in local_uses.iter().enumerate() {
        if lu > 0 && def_local[id].is_none() && !is_split_ssa[id] {
            live_scalars += ssa_info[id].comps as i32;
        }
    }

    // Keep live register pressure strictly inside 9 full vec4s (36 scalars -> 20 max_waves on Adreno 830!)
    // while allowing up to 8 simultaneous 3-comp `sam` fetches in flight per batch (with
    // RA in-place dying-input reuse absorbing the first consumer vector at 0 extra regs)!
    const PRESSURE_BUDGET: i32 = 32;

    let mut ready: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut in_flight_tex: u32 = 0;

    while !ready.is_empty() {
        let under_budget = live_scalars < PRESSURE_BUDGET && in_flight_tex < 8;

        let best_pos = ready
            .iter()
            .enumerate()
            .min_by_key(|&(_, &idx)| {
                let op = &instrs[idx].op;
                if matches!(op, Op::Split { .. }) {
                    return (0u8, idx);
                }
                // Defer zero-input pure immediate/const `Mov`s that don't feed any
                // texture op so they never pin output `Collect` registers early!
                let is_late_const_mov = !feeds_tex[idx]
                    && preds[idx].is_empty()
                    && matches!(
                        op,
                        Op::Mov {
                            src: Src::ImmU(_) | Src::ImmI(_) | Src::Const(_) | Src::Flut(_),
                            ..
                        }
                    );
                if is_late_const_mov {
                    return (4u8, idx);
                }
                let is_tex = is_batchable_tex(op)
                    || matches!(
                        op,
                        Op::Ldg { .. }
                            | Op::LdibB { .. }
                            | Op::Ldc { .. }
                            | Op::Ldl { .. }
                    );
                if under_budget {
                    // Compute UV / coordinate setup (`feeds_tex`) contiguously BEFORE
                    // issuing the `sam` batch so long-lived UV scalars pack together at
                    // the bottom of the RF without fragmenting 3-comp `sam` slots!
                    if feeds_tex[idx] && !is_tex {
                        (1u8, idx)
                    } else if is_tex {
                        (2u8, idx)
                    } else {
                        (3u8, idx)
                    }
                } else {
                    // Pressure high: drain non-tex consumers in original RGB order first!
                    if !is_tex && !feeds_tex[idx] {
                        (1u8, idx)
                    } else if !is_tex {
                        (2u8, idx)
                    } else {
                        (3u8, idx)
                    }
                }
            })
            .map(|(pos, _)| pos)
            .unwrap();

        let u = ready.swap_remove(best_pos);
        order.push(u);

        let ins_u = &instrs[u];
        if is_batchable_tex(&ins_u.op) {
            in_flight_tex += 1;
        }
        // Update live scalar pressure estimate.
        if !matches!(ins_u.op, Op::Split { .. }) {
            if let Dst::Ssa(SsaId(did)) = ins_u.dst {
                live_scalars += ssa_info[did as usize].comps as i32;
            }
            ins_u.for_each_src(|s| {
                if let Src::Ssa(SsaId(id)) = s {
                    let root = split_parent[id as usize].unwrap_or(id as usize);
                    if parent_live_uses[root] > 0 {
                        parent_live_uses[root] -= 1;
                        if parent_live_uses[root] == 0
                            && local_uses[id as usize] == global_uses[id as usize]
                        {
                            live_scalars =
                                (live_scalars - ssa_info[root].comps as i32).max(0);
                            if let Some(didx) = def_local[root] {
                                if is_batchable_tex(&instrs[didx].op) && in_flight_tex > 0 {
                                    in_flight_tex -= 1;
                                }
                            }
                        }
                    }
                    rem_uses[id as usize] = rem_uses[id as usize].saturating_sub(1);
                }
            });
        }

        for &v in &succs[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.push(v);
            }
        }
    }

    debug_assert_eq!(order.len(), n);
    if order.len() == n {
        let mut orig: Vec<Option<Instr>> = instrs.iter().cloned().map(Some).collect();
        for (dst_idx, &src_idx) in order.iter().enumerate() {
            instrs[dst_idx] = orig[src_idx].take().unwrap();
        }
    }
}

/// Pre-RA Pure-SSA SFU-Batching & ALU-Interleaving Scheduler.
///
/// For compute/shading blocks with >= 2 Cat4 SFU ops (`rcp`/`rsq`/`log2`/`exp2`/etc.,
/// e.g. Phong lighting & vector normalization), schedules BEFORE RA (where zero false
/// WAR/WAW edges exist) to:
///   1. Keep contiguous `bary.f` sequences grouped for `(rptN)` packing.
///   2. Fire `rcp` and independent `dot -> rsq` chains interleaved so ALU RAW
///      windows fill naturally (eliminating `(nop1)/(nop3)` stalls) and multiple
///      SFU ops overlap in flight before a single `(ss)` sync.
///   3. Respect a strict live-scalar budget (`<= 28` scalars -> `<= 7` full regs =
///      full 32 `max_waves` occupancy on Adreno 830!).
fn schedule_pre_ra_sfu_region(
    instrs: &mut [Instr],
    ssa_info: &[crate::ir::SsaInfo],
    global_uses: &[u32],
) {
    let n = instrs.len();
    let n_ssa = ssa_info.len();

    let mut def_local: Vec<Option<usize>> = vec![None; n_ssa];
    let mut local_uses: Vec<u32> = vec![0; n_ssa];
    for (i, ins) in instrs.iter().enumerate() {
        if let Dst::Ssa(SsaId(id)) = ins.dst {
            def_local[id as usize] = Some(i);
        }
        ins.for_each_src(|s| {
            if let Src::Ssa(SsaId(id)) = s {
                local_uses[id as usize] += 1;
            }
        });
    }

    let mut succs: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<u32> = vec![0; n];

    let mut add_edge = |u: usize, v: usize, lat: u32| {
        if u == v {
            return;
        }
        if let Some(e) = succs[u].iter_mut().find(|(d, _)| *d == v) {
            if lat > e.1 {
                e.1 = lat;
            }
        } else {
            succs[u].push((v, lat));
            preds[v].push(u);
            in_deg[v] += 1;
        }
    };

    // Look through zero-cost `Op::Split` and `Op::Collect` meta ops so true
    // hardware latencies (64-cycle `sam`/`saml`, 14-cycle `Cat4`, 6-cycle `ALU->Cat5`)
    // propagate accurately into `earliest[]` and `height[]`!
    let mut split_prod: Vec<Option<usize>> = vec![None; n_ssa];
    let mut collect_prods: Vec<Option<Vec<usize>>> = vec![None; n_ssa];
    for ins in instrs.iter() {
        let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
        match &ins.op {
            Op::Split {
                src: Src::Ssa(SsaId(pid)),
                ..
            } => {
                split_prod[did as usize] = def_local[*pid as usize];
            }
            Op::Collect { srcs, .. } => {
                let mut ds = Vec::with_capacity(srcs.len());
                for s in srcs {
                    if let Src::Ssa(SsaId(sid)) = *s {
                        if let Some(d) = def_local[sid as usize] {
                            let rp = if matches!(instrs[d].op, Op::Split { .. }) {
                                split_prod[sid as usize].unwrap_or(d)
                            } else {
                                d
                            };
                            ds.push(rp);
                        }
                    }
                }
                collect_prods[did as usize] = Some(ds);
            }
            _ => {}
        }
    }

    let edge_lat = |prod: &Instr, cons: &Instr, src_match: Src| -> u32 {
        if prod.is_sy_producer() {
            64
        } else if prod.is_ss_producer() {
            14
        } else if is_non_alu_consumer(&cons.op) {
            6
        } else {
            let is_src3_only = matches!(
                cons.op,
                Op::Cat3 {
                    op: Cat3Op::MadF32 | Cat3Op::MadF16,
                    src1,
                    src2,
                    src3,
                    ..
                } if src3 == src_match && src1 != src_match && src2 != src_match
            );
            if is_src3_only { 2 } else { 4 }
        }
    };

    let mut last_mem_w: Option<usize> = None;
    let mut mem_reads: Vec<usize> = Vec::new();
    for (i, ins) in instrs.iter().enumerate() {
        let cons_is_meta = matches!(ins.op, Op::Split { .. } | Op::Collect { .. });
        ins.for_each_src(|s| {
            if let Src::Ssa(SsaId(id)) = s {
                if let Some(d) = def_local[id as usize] {
                    if cons_is_meta {
                        add_edge(d, i, 0);
                    } else if matches!(instrs[d].op, Op::Split { .. }) {
                        add_edge(d, i, 0);
                        if let Some(rp) = split_prod[id as usize] {
                            add_edge(rp, i, edge_lat(&instrs[rp], ins, s));
                        }
                    } else if matches!(instrs[d].op, Op::Collect { .. }) {
                        add_edge(d, i, 0);
                        if let Some(ref ds) = collect_prods[id as usize] {
                            for &rp in ds {
                                add_edge(rp, i, edge_lat(&instrs[rp], ins, s));
                            }
                        }
                    } else {
                        add_edge(d, i, edge_lat(&instrs[d], ins, s));
                    }
                }
            }
        });
        let mw = is_mem_write(&ins.op);
        let mr = is_mem_read_aliasing(&ins.op);
        if mw {
            if let Some(pw) = last_mem_w {
                add_edge(pw, i, 1);
            }
            for &r in &mem_reads {
                add_edge(r, i, 1);
            }
            mem_reads.clear();
            last_mem_w = Some(i);
        } else if mr {
            if let Some(pw) = last_mem_w {
                add_edge(pw, i, 1);
            }
            mem_reads.push(i);
        }
    }

    // Critical-path height (bottom-up) and texture-feed marking.
    let mut height = vec![0u32; n];
    let mut feeds_tex = vec![false; n];
    for i in (0..n).rev() {
        let mut h = 0u32;
        if is_batchable_tex(&instrs[i].op) {
            feeds_tex[i] = true;
        }
        for &(v, lat) in &succs[i] {
            h = h.max(height[v] + lat);
            if feeds_tex[v] {
                feeds_tex[i] = true;
            }
        }
        height[i] = h;
    }

    // Track live scalar pressure cleanly.
    let mut rem_uses = local_uses.clone();
    let mut live_scalars: i32 = 0;
    for (id, &lu) in local_uses.iter().enumerate() {
        if lu > 0 && def_local[id].is_none() {
            live_scalars += ssa_info[id].comps as i32;
        }
    }

    const SFU_PRESSURE_BUDGET: i32 = 24;

    let mut ready: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let mut earliest = vec![0u32; n];
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut cur_cycle: u32 = 0;
    let mut prev_bary_inloc: Option<u16> = None;
    let mut in_flight_tex: u32 = 0;
    // Preserve consecutive original-order vector groups (e.g. 4-wide MVP `(rpt3)mad.f32`
    // or 3-wide RGB `(rpt2)mul.f`) so we NEVER shatter `(rptN)` vectors while batching SFUs!
    let mut prev_vec_group: Option<(u16, usize, usize)> = None; // (rpt_key, last_orig_idx, run_len)

    while !ready.is_empty() {
        let high_pressure = live_scalars >= SFU_PRESSURE_BUDGET;

        let best_pos = ready
            .iter()
            .enumerate()
            .min_by_key(|&(_, &idx)| {
                let op = &instrs[idx].op;
                if matches!(op, Op::Split { .. }) {
                    return (0u8, 0u32, 0u8, std::cmp::Reverse(height[idx]), idx);
                }
                // Defer stage-output `Op::Collect` (no in-region users) to the end of the
                // region so multi-component output vectors don't pin registers early!
                if matches!(op, Op::Collect { .. }) && succs[idx].is_empty() {
                    return (5u8, 0u32, 0u8, std::cmp::Reverse(height[idx]), idx);
                }
                // Keep consecutive `bary.f` inlocs glued so `(rptN)bary.f` packs cleanly!
                if let (Some(prev_loc), Op::BaryF { inloc, .. }) = (prev_bary_inloc, op) {
                    if *inloc == prev_loc + 1 {
                        return (0u8, 0u32, 1u8, std::cmp::Reverse(height[idx]), idx);
                    }
                }
                let stall = earliest[idx].saturating_sub(cur_cycle);
                // Keep contiguous original-order vector siblings (same op, nearby idx,
                // ready now, `run_len < 4`, no intra-group RAW) glued for `(rpt1..rpt3)`!
                if stall == 0 {
                    if let Some((pk, last_i, run_len)) = prev_vec_group {
                        if run_len < 4
                            && idx > last_i
                            && idx <= last_i + 4
                            && alu_rpt_key(op) == pk
                            && !preds[idx].contains(&last_i)
                        {
                            return (0u8, 0u32, 2u8, std::cmp::Reverse(height[idx]), idx);
                        }
                    }
                }
                let is_late_const_mov = !feeds_tex[idx]
                    && preds[idx].is_empty()
                    && matches!(
                        op,
                        Op::Mov {
                            src: Src::ImmU(_) | Src::ImmI(_) | Src::Const(_) | Src::Flut(_),
                            ..
                        }
                    );
                if is_late_const_mov {
                    return (4u8, 0u32, 2u8, std::cmp::Reverse(height[idx]), idx);
                }

                let is_tex = is_batchable_tex(op)
                    || matches!(
                        op,
                        Op::Ldg { .. }
                            | Op::LdibB { .. }
                            | Op::Ldc { .. }
                            | Op::Ldl { .. }
                    );
                let is_sfu = matches!(op, Op::Cat4 { .. });
                let is_bary = matches!(op, Op::BaryF { .. });

                // Always hoist texture coordinate setup & first 2 textures as soon as
                // ready (`stall == 0`) so independent `bary.f` / ALU fills delay slots
                // while both textures issue early for MLP + early `(eq)`/`(eogm)` release!
                if (is_tex || feeds_tex[idx]) && in_flight_tex < 2 && live_scalars < 32 && stall == 0 {
                    let tprio: u8 = if is_bary {
                        0
                    } else if feeds_tex[idx] && !is_tex {
                        1
                    } else {
                        2
                    };
                    return (0u8, 0u32, 3 + tprio, std::cmp::Reverse(height[idx]), idx);
                }

                if high_pressure {
                    // Never pick a long-stalled `(sy)` texture consumer (`stall >= 16`)
                    // ahead of ready/short-latency independent `dot`/`rsq` chains —
                    // otherwise RA reuses texture outputs for `rsq`s and handcuffs post-RA!
                    let sy_wait = u8::from(stall >= 16);
                    // Estimate net live-scalar delta (`<= 0` kills inputs and relieves pressure).
                    let mut kills: i32 = 0;
                    instrs[idx].for_each_src(|s| {
                        if let Src::Ssa(SsaId(id)) = s {
                            if rem_uses[id as usize] == 1
                                && local_uses[id as usize] == global_uses[id as usize]
                            {
                                kills += ssa_info[id as usize].comps as i32;
                            }
                        }
                    });
                    let def_sz = match instrs[idx].dst {
                        Dst::Ssa(SsaId(d)) => ssa_info[d as usize].comps as i32,
                        _ => 0,
                    };
                    let delta_prio: u8 = if def_sz <= kills { 0 } else { 1 };
                    // While still below the 8-vec4 (32-scalar) ceiling (`live_scalars < 30`),
                    // let a zero-stall independent `mul` fill a 1-cycle `mad` stall bubble
                    // so parallel `dot` chains interleave with ZERO `(nop1)` stalls!
                    let prio_grp: u8 = if sy_wait > 0 {
                        3 + delta_prio
                    } else if live_scalars < 30 {
                        if stall == 0 {
                            1
                        } else {
                            2 + delta_prio
                        }
                    } else {
                        1 + delta_prio
                    };
                    return (
                        prio_grp,
                        stall,
                        if is_sfu { 0 } else if is_tex { 1 } else { 2 },
                        std::cmp::Reverse(height[idx]),
                        idx,
                    );
                }

                let kind_prio: u8 = if is_bary {
                    0
                } else if is_tex {
                    1
                } else if is_sfu {
                    2
                } else {
                    3
                };
                (1u8, stall, kind_prio, std::cmp::Reverse(height[idx]), idx)
            })
            .map(|(pos, _)| pos)
            .unwrap();

        let u = ready.swap_remove(best_pos);
        cur_cycle = cur_cycle.max(earliest[u]);
        order.push(u);
        if is_batchable_tex(&instrs[u].op) {
            in_flight_tex += 1;
        }

        prev_bary_inloc = match instrs[u].op {
            Op::BaryF { inloc, .. } => Some(inloc),
            _ => None,
        };
        let uk = alu_rpt_key(&instrs[u].op);
        if uk != 0 {
            if let Some((pk, last_i, run_len)) = prev_vec_group {
                if pk == uk && u > last_i && u <= last_i + 4 && run_len < 4 {
                    prev_vec_group = Some((uk, u, run_len + 1));
                } else {
                    prev_vec_group = Some((uk, u, 1));
                }
            } else {
                prev_vec_group = Some((uk, u, 1));
            }
        } else {
            prev_vec_group = None;
        }

        let ins_u = &instrs[u];
        let is_meta = matches!(ins_u.op, Op::Split { .. } | Op::Collect { .. });
        if !is_meta {
            if let Dst::Ssa(SsaId(did)) = ins_u.dst {
                live_scalars += ssa_info[did as usize].comps as i32;
            }
            ins_u.for_each_src(|s| {
                if let Src::Ssa(SsaId(id)) = s {
                    if rem_uses[id as usize] > 0 {
                        rem_uses[id as usize] -= 1;
                        if rem_uses[id as usize] == 0
                            && local_uses[id as usize] == global_uses[id as usize]
                        {
                            live_scalars = (live_scalars - ssa_info[id as usize].comps as i32).max(0);
                        }
                    }
                }
            });
            cur_cycle += 1;
        }

        for &(v, lat) in &succs[u] {
            let ready_at = cur_cycle.saturating_sub(if is_meta { 0 } else { 1 }) + lat;
            if ready_at > earliest[v] {
                earliest[v] = ready_at;
            }
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.push(v);
            }
        }
    }

    debug_assert_eq!(order.len(), n);
    if order.len() == n {
        let mut orig: Vec<Option<Instr>> = instrs.iter().cloned().map(Some).collect();
        for (dst_idx, &src_idx) in order.iter().enumerate() {
            instrs[dst_idx] = orig[src_idx].take().unwrap();
        }
    }
}
