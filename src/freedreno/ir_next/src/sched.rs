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

use crate::ir::{Cat3Op, Cat5Desc, Dst, Instr, Op, Reg, RegFile, Shader, Src};

const RF_SLOTS: usize = 256;
const MAX_REGION_LEN: usize = 512;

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

fn raw_latency(
    compiler: &ir3_compiler,
    prod: &Instr,
    prod_half: bool,
    cons: &Instr,
    cons_half: bool,
    is_cat3_src3_only: bool,
) -> u32 {
    if prod.is_sy_producer() {
        return 28;
    }
    if prod.is_ss_producer() {
        return 10;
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

fn schedule_region(instrs: &mut [Instr], compiler: &ir3_compiler) {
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
                        28
                    } else if instrs[def_idx].is_ss_producer() {
                        10
                    } else {
                        1
                    };
                    add_edge(def_idx, i, waw_lat);
                }
                for &(rd_idx, rd_async) in &last_reads[slot] {
                    // Async Cat4/Cat5/Cat6 readers benefit from extra WAR separation.
                    add_edge(rd_idx, i, if rd_async { 6 } else { 1 });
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

    // Priority list scheduling.
    let mut ready: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let mut earliest = vec![0u32; n];
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut cur_cycle: u32 = 0;

    while !ready.is_empty() {
        // Choose best ready instruction:
        //  - Prefer zero-stall (`earliest[i] <= cur_cycle`) over stalled.
        //  - Among zero-stall: prioritize `sy` loads (MLP), then `ss` loads, then max critical height.
        //  - Among stalled: pick minimum `earliest[i]`, then max critical height.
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
                } else {
                    2
                };
                if is_ready_now {
                    (0u32, load_prio, std::cmp::Reverse(height[idx]), idx)
                } else {
                    (stall, load_prio, std::cmp::Reverse(height[idx]), idx)
                }
            })
            .map(|(pos, _)| pos)
            .unwrap();

        let u = ready.swap_remove(best_pos);
        cur_cycle = cur_cycle.max(earliest[u]);
        order.push(u);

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
        cur_cycle += 1;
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
                schedule_region(&mut b.instrs[start..end], compiler);
            }
            start = end;
        }
    }
}
