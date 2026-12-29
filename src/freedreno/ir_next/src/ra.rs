// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: SSA Register Allocator & CSSA / ParCopy Lowering for Adreno A7xx/A8xx.
//
// Hardware register file model (mergedregs = true on A7xx/A8xx):
// - Physical per-fiber pool: 48 full vec4s = 192 full scalar slots = 384 half-units.
//   * Full scalar `rN.c` (idx `f` in 0..192) occupies half-units `[2*f, 2*f + 1]`.
//   * Half scalar `hrN.c` (idx `h` in 0..192) occupies half-unit `[h]` (shares RF 2:1 with r0..r23!).
// - Shared GPR pool: `r48.x..r63.w` (hw regid 192..255), separate from per-fiber RF.
// - Predicate pool: `p0.x..p0.w` (4 scalar slots).
// - Wave128 (`double_threadsize`): enabled when max full reg < 24 (<= 24 full vec4s).

use std::collections::HashMap;

use compiler::bindings::MESA_SHADER_VERTEX;
use ir_next_bindings::{ir3_compiler, ir3_shader_options, IR3_SINGLE_ONLY};

use crate::ir::{
    BlockId, Cat5Op, Dst, Instr, Op, Reg, RegFile, Shader, Src, SsaId, TexPrefetchDesc,
};
use crate::isa::HwType;

const MAX_FULL_SCALARS: usize = 48 * 4; // 192 full scalars (r0.x..r47.w)
const MAX_HALF_UNITS: usize = MAX_FULL_SCALARS * 2; // 384 half-units
const MAX_HALF_SCALARS: usize = 48 * 4; // hr0.x..hr47.w (half-units 0..191)
const MAX_SHARED_SCALARS: usize = 8 * 4; // r48.x..r55.w (32 hardware shared scalars)
const MAX_PRED_SCALARS: usize = 4; // p0.x..p0.w

/// Compact bitset over SSA IDs for fast iterative backward liveness dataflow.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SsaBitSet {
    words: Vec<u64>,
}

impl SsaBitSet {
    fn new(n: usize) -> Self {
        Self {
            words: vec![0u64; n.div_ceil(64)],
        }
    }

    #[inline(always)]
    fn insert(&mut self, id: u32) -> bool {
        let w = (id as usize) >> 6;
        let b = 1u64 << (id & 63);
        let old = self.words[w];
        self.words[w] = old | b;
        (old & b) == 0
    }

    #[inline(always)]
    fn remove(&mut self, id: u32) {
        let w = (id as usize) >> 6;
        let b = 1u64 << (id & 63);
        self.words[w] &= !b;
    }

    #[inline(always)]
    fn contains(&self, id: u32) -> bool {
        let w = (id as usize) >> 6;
        (self.words[w] & (1u64 << (id & 63))) != 0
    }

    fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            let next = *a | b;
            if next != *a {
                *a = next;
                changed = true;
            }
        }
        changed
    }

    fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &w)| {
            let mut rem = w;
            let base = (wi as u32) << 6;
            std::iter::from_fn(move || {
                if rem == 0 {
                    None
                } else {
                    let tz = rem.trailing_zeros();
                    rem &= rem - 1;
                    Some(base + tz)
                }
            })
        })
    }
}

/// Linearized live interval `[start, end]` in global instruction-point coordinates.
#[derive(Copy, Clone, Debug)]
struct Interval {
    ssa: u32,
    start: u32,
    end: u32,
    file: RegFile,
    comps: u8,
    fixed: Option<Reg>,
}

/// Reserve a physical register in the unified half-unit / shared / pred pools.
struct RegPools {
    /// Unified per-fiber RF half-unit occupancy (`0..384`).
    rf_units: [bool; MAX_HALF_UNITS],
    /// Shared per-wave RF (`r48.x..r63.w`, indexed `0..64`).
    shared_used: [bool; MAX_SHARED_SCALARS],
    /// Predicate RF (`p0.x..p0.w`, indexed `0..4`).
    pred_used: [bool; MAX_PRED_SCALARS],
    /// Round-robin cursors inside the zero-occupancy-cost max-waves window so
    /// independent ALU chains receive distinct registers for post-RA ILP scheduling!
    rr_full: usize,
    rr_half: usize,
    rr_full_window: usize,
}

impl RegPools {
    fn new(rr_full_window: usize) -> Self {
        Self {
            rf_units: [false; MAX_HALF_UNITS],
            shared_used: [false; MAX_SHARED_SCALARS],
            pred_used: [false; MAX_PRED_SCALARS],
            rr_full: 0,
            rr_half: 0,
            rr_full_window,
        }
    }

    /// Try to allocate a single scalar at exact physical register `r` if completely free.
    fn try_alloc_at(&mut self, r: Reg, full_limit: usize) -> Option<Reg> {
        match r.file {
            RegFile::Full => {
                let f = r.idx as usize;
                if f >= full_limit {
                    return None;
                }
                if !self.rf_units[f * 2] && !self.rf_units[f * 2 + 1] {
                    self.mark(r, 1, true);
                    if self.rr_full_window > 0 && f < self.rr_full_window {
                        self.rr_full = (f + 1) % self.rr_full_window;
                    }
                    Some(r)
                } else {
                    None
                }
            }
            RegFile::Half => {
                let h = r.idx as usize;
                let max_h = (full_limit * 2).min(MAX_HALF_SCALARS);
                if h >= max_h {
                    return None;
                }
                if !self.rf_units[h] {
                    self.mark(r, 1, true);
                    let win = (self.rr_full_window * 2).min(max_h);
                    if win > 0 && h < win {
                        self.rr_half = (h + 1) % win;
                    }
                    Some(r)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Find the first free contiguous run of `run_len` scalars (`2..=4`) without
    /// allocating all of them, returning its starting register (used to align
    /// consecutive same-op scalar ALU vectors for Adreno `(rptN)` packing).
    fn find_free_run_start(&self, file: RegFile, run_len: usize, full_limit: usize) -> Option<Reg> {
        if run_len < 2 || run_len > 4 {
            return None;
        }
        match file {
            RegFile::Full => {
                if full_limit < run_len {
                    return None;
                }
                let limit_start = full_limit - run_len;
                // Search lowest-first so vector runs fill dead low holes (e.g. `r0.x..r0.y`
                // freed right after `bary.f`) instead of pushing `max_full_reg` upward!
                for f in 0..=limit_start {
                    if (0..run_len)
                        .all(|k| !self.rf_units[(f + k) * 2] && !self.rf_units[(f + k) * 2 + 1])
                    {
                        return Some(Reg::full(f as u16));
                    }
                }
                None
            }
            RegFile::Half => {
                let max_h = (full_limit * 2).min(MAX_HALF_SCALARS);
                if max_h < run_len {
                    return None;
                }
                for h in 0..=(max_h - run_len) {
                    if (0..run_len).all(|k| !self.rf_units[h + k]) {
                        return Some(Reg::half(h as u16));
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn mark(&mut self, r: Reg, comps: u8, busy: bool) {
        let c = comps as usize;
        match r.file {
            RegFile::Full => {
                let start = (r.idx as usize) * 2;
                for u in start..(start + c * 2) {
                    self.rf_units[u] = busy;
                }
            }
            RegFile::Half => {
                let start = r.idx as usize;
                for u in start..(start + c) {
                    self.rf_units[u] = busy;
                }
            }
            RegFile::SharedFull | RegFile::SharedHalf => {
                let base = (r.idx as usize).saturating_sub(48 * 4);
                for u in base..(base + c) {
                    if u < MAX_SHARED_SCALARS {
                        self.shared_used[u] = busy;
                    }
                }
            }
            RegFile::Pred => {
                for u in (r.idx as usize)..((r.idx as usize) + c) {
                    if u < MAX_PRED_SCALARS {
                        self.pred_used[u] = busy;
                    }
                }
            }
            RegFile::Addr => {}
        }
    }

    /// Allocate `comps` contiguous registers from `file`, leaving `reserve_full`
    /// top full scalar slots free for ParCopy/legalize scratch if needed.
    fn alloc(&mut self, file: RegFile, comps: u8, max_full_limit: usize) -> Option<Reg> {
        let c = comps as usize;
        match file {
            RegFile::Full => {
                // Full scalar `f` uses half-units `[2*f .. 2*(f+c)]`.
                // Reserve the top 2 full scalars (190..191) for cycle-breaking scratch.
                let limit = max_full_limit.min(MAX_FULL_SCALARS - 2);
                // First try round-robin inside the free max-occupancy window (zero occupancy cost!).
                let win = self.rr_full_window.min(limit);
                if win >= c {
                    let span = win - c + 1;
                    let start = self.rr_full % span;
                    for step in 0..span {
                        let f = (start + step) % span;
                        let u0 = f * 2;
                        let u1 = (f + c) * 2;
                        if self.rf_units[u0..u1].iter().all(|&b| !b) {
                            for u in u0..u1 {
                                self.rf_units[u] = true;
                            }
                            self.rr_full = (f + c) % win.max(1);
                            return Some(Reg::full(f as u16));
                        }
                    }
                }
                // Overflow beyond max-occupancy window: pack tightly from lowest free reg.
                for f in 0..=limit.saturating_sub(c) {
                    let u0 = f * 2;
                    let u1 = (f + c) * 2;
                    if self.rf_units[u0..u1].iter().all(|&b| !b) {
                        for u in u0..u1 {
                            self.rf_units[u] = true;
                        }
                        return Some(Reg::full(f as u16));
                    }
                }
                None
            }
            RegFile::Half => {
                let limit = MAX_HALF_SCALARS.min(max_full_limit * 2);
                let win = (self.rr_full_window * 2).min(limit);
                if win >= c {
                    let span = win - c + 1;
                    let start = self.rr_half % span;
                    for step in 0..span {
                        let h = (start + step) % span;
                        if self.rf_units[h..(h + c)].iter().all(|&b| !b) {
                            for u in h..(h + c) {
                                self.rf_units[u] = true;
                            }
                            self.rr_half = (h + c) % win.max(1);
                            return Some(Reg::half(h as u16));
                        }
                    }
                }
                for h in 0..=limit.saturating_sub(c) {
                    if self.rf_units[h..(h + c)].iter().all(|&b| !b) {
                        for u in h..(h + c) {
                            self.rf_units[u] = true;
                        }
                        return Some(Reg::half(h as u16));
                    }
                }
                None
            }
            RegFile::SharedFull | RegFile::SharedHalf => {
                for s in 0..=MAX_SHARED_SCALARS.saturating_sub(c) {
                    if self.shared_used[s..(s + c)].iter().all(|&b| !b) {
                        for u in s..(s + c) {
                            self.shared_used[u] = true;
                        }
                        return Some(Reg {
                            file,
                            idx: (48 * 4 + s) as u16,
                        });
                    }
                }
                None
            }
            RegFile::Pred => {
                for p in 0..=MAX_PRED_SCALARS.saturating_sub(c) {
                    if self.pred_used[p..(p + c)].iter().all(|&b| !b) {
                        for u in p..(p + c) {
                            self.pred_used[u] = true;
                        }
                        return Some(Reg::pred(p as u16));
                    }
                }
                None
            }
            RegFile::Addr => Some(Reg { file, idx: 0 }),
        }
    }
}

pub fn allocate_regs(
    shader: &mut Shader,
    compiler: &ir3_compiler,
    options: &ir3_shader_options,
) -> Result<(), String> {
    // Allow up to 6 spill/rewrite passes (3 for very large >3500-SSA shaders to keep
    // compile time and memory bounded) so high-pressure shaders spill cleanly via stp/ldp.
    let max_passes = if shader.ssa.len() > 3500 { 3 } else { 6 };
    for spill_iter in 0..max_passes {
        match try_allocate_regs(shader, compiler, options) {
            Ok(()) => return Ok(()),
            Err(RaError::NeedSpill(victims)) if spill_iter + 1 < max_passes => {
                spill_ssa_values(shader, &victims);
            }
            Err(RaError::NeedSpill(_)) => {
                return Err(format!("register spill did not converge within {max_passes} passes"));
            }
            Err(RaError::Fatal(msg)) => return Err(msg),
        }
    }
    Err("register allocation failed".to_string())
}

enum RaError {
    NeedSpill(Vec<u32>),
    Fatal(String),
}

fn spill_ssa_values(shader: &mut Shader, victims: &[u32]) {
    if victims.is_empty() {
        return;
    }
    // Allocate aligned private-memory byte offsets for each spilled SSA ID.
    let mut slot_map: HashMap<u32, (u32, RegFile, u8)> = HashMap::with_capacity(victims.len());
    for &sid in victims {
        let info = shader.ssa[sid as usize];
        let elem_bytes: u32 = if info.file.is_half() { 2 } else { 4 };
        let total_bytes = elem_bytes * (info.comps as u32);
        let align = total_bytes.max(4);
        let off = shader.pvtmem_size.div_ceil(align) * align;
        shader.pvtmem_size = off + total_bytes;
        shader.pvtmem_per_wave = false;
        slot_map.insert(sid, (off, info.file, info.comps));
    }

    let make_addr = |shader: &mut Shader, out: &mut Vec<Instr>, byte_off: u32| -> (SsaId, i32) {
        let (addr_imm, disp) = if byte_off <= 4095 {
            (0u32, byte_off as i32)
        } else {
            (byte_off, 0i32)
        };
        let addr = shader.new_ssa(RegFile::Full, 1);
        out.push(Instr::new(
            Dst::Ssa(addr),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::ImmU(addr_imm),
                round: 0,
            },
        ));
        (addr, disp)
    };

    // Collect spilled Phi incoming uses that need reloads at predecessor block exits.
    let mut pred_phi_keys: Vec<(u32, u32)> = Vec::new();
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Op::Phi(srcs) = &ins.op {
                for &(BlockId(pred_id), s) in srcs {
                    if let Src::Ssa(SsaId(sid)) = s {
                        if slot_map.contains_key(&sid) && !pred_phi_keys.contains(&(pred_id, sid)) {
                            pred_phi_keys.push((pred_id, sid));
                        }
                    }
                }
            }
        }
    }
    let mut pred_phi_reloads: HashMap<(u32, u32), SsaId> = HashMap::new();
    for (pred_id, sid) in pred_phi_keys {
        let (_, file, comps) = slot_map[&sid];
        let rel = shader.new_ssa(file, comps);
        pred_phi_reloads.insert((pred_id, sid), rel);
    }
    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            if let Op::Phi(srcs) = &mut ins.op {
                for (BlockId(pred_id), s) in srcs {
                    if let Src::Ssa(SsaId(sid)) = *s {
                        if let Some(&rel) = pred_phi_reloads.get(&(*pred_id, sid)) {
                            *s = Src::Ssa(rel);
                        }
                    }
                }
            }
        }
    }

    let n_blk = shader.blocks.len();
    for bi in 0..n_blk {
        let old_instrs = std::mem::take(&mut shader.blocks[bi].instrs);
        let mut new_instrs = Vec::with_capacity(old_instrs.len() + 16);
        let mut pending_phi_stores: Vec<(SsaId, u32, RegFile, u8)> = Vec::new();
        let mut flushed_phi_stores = false;

        for mut ins in old_instrs {
            let is_phi = matches!(ins.op, Op::Phi(_));
            if !is_phi && !flushed_phi_stores {
                flushed_phi_stores = true;
                for (tmp_def, off, file, comps) in pending_phi_stores.drain(..) {
                    let (addr, disp) = make_addr(shader, &mut new_instrs, off);
                    let ty = if file.is_half() { HwType::U16 } else { HwType::U32 };
                    new_instrs.push(Instr::new(
                        Dst::None,
                        Op::Stp {
                            ty,
                            size: comps,
                            addr: Src::Ssa(addr),
                            data: Src::Ssa(tmp_def),
                            offset: disp,
                        },
                    ));
                }
            }

            if is_phi {
                if let Dst::Ssa(SsaId(sid)) = ins.dst {
                    if let Some(&(off, file, comps)) = slot_map.get(&sid) {
                        let tmp_def = shader.new_ssa(file, comps);
                        ins.dst = Dst::Ssa(tmp_def);
                        pending_phi_stores.push((tmp_def, off, file, comps));
                    }
                }
                new_instrs.push(ins);
                continue;
            }

            // Reload any spilled SSA read by this instruction right before it.
            let mut local_reloads: Vec<(u32, SsaId)> = Vec::new();
            ins.for_each_src_mut(|s| {
                if let Src::Ssa(SsaId(sid)) = *s {
                    if let Some(&(off, file, comps)) = slot_map.get(&sid) {
                        if let Some(&(_, existing)) =
                            local_reloads.iter().find(|&&(k, _)| k == sid)
                        {
                            *s = Src::Ssa(existing);
                        } else {
                            let (addr, disp) = make_addr(shader, &mut new_instrs, off);
                            let ty = if file.is_half() { HwType::U16 } else { HwType::U32 };
                            let rel = shader.new_ssa(file, comps);
                            new_instrs.push(Instr::with_comps(
                                Dst::Ssa(rel),
                                comps,
                                Op::Ldp {
                                    ty,
                                    size: comps,
                                    addr: Src::Ssa(addr),
                                    offset: disp,
                                },
                            ));
                            local_reloads.push((sid, rel));
                            *s = Src::Ssa(rel);
                        }
                    }
                }
            });

            // Spill any spilled SSA defined by this instruction right after it.
            let post_store = if let Dst::Ssa(SsaId(sid)) = ins.dst {
                if let Some(&(off, file, comps)) = slot_map.get(&sid) {
                    let tmp_def = shader.new_ssa(file, comps);
                    ins.dst = Dst::Ssa(tmp_def);
                    Some((tmp_def, off, file, comps))
                } else {
                    None
                }
            } else {
                None
            };

            new_instrs.push(ins);

            if let Some((tmp_def, off, file, comps)) = post_store {
                let (addr, disp) = make_addr(shader, &mut new_instrs, off);
                let ty = if file.is_half() { HwType::U16 } else { HwType::U32 };
                new_instrs.push(Instr::new(
                    Dst::None,
                    Op::Stp {
                        ty,
                        size: comps,
                        addr: Src::Ssa(addr),
                        data: Src::Ssa(tmp_def),
                        offset: disp,
                    },
                ));
            }
        }

        // Flush any remaining phi stores if the block had only phis.
        if !flushed_phi_stores {
            for (tmp_def, off, file, comps) in pending_phi_stores.drain(..) {
                let (addr, disp) = make_addr(shader, &mut new_instrs, off);
                let ty = if file.is_half() { HwType::U16 } else { HwType::U32 };
                new_instrs.push(Instr::new(
                    Dst::None,
                    Op::Stp {
                        ty,
                        size: comps,
                        addr: Src::Ssa(addr),
                        data: Src::Ssa(tmp_def),
                        offset: disp,
                    },
                ));
            }
        }

        // Insert any predecessor reloads needed for successor Phi nodes before terminator.
        let mut exit_reloads: Vec<(u32, SsaId)> = Vec::new();
        for (&(pred_id, sid), &rel_ssa) in &pred_phi_reloads {
            if pred_id == bi as u32 {
                exit_reloads.push((sid, rel_ssa));
            }
        }
        if !exit_reloads.is_empty() {
            let term = if matches!(
                new_instrs.last().map(|i| &i.op),
                Some(Op::Jump { .. } | Op::Br { .. } | Op::Ball { .. } | Op::Bany { .. } | Op::End)
            ) {
                new_instrs.pop()
            } else {
                None
            };
            for (sid, rel_ssa) in exit_reloads {
                let (off, file, comps) = slot_map[&sid];
                let (addr, disp) = make_addr(shader, &mut new_instrs, off);
                let ty = if file.is_half() { HwType::U16 } else { HwType::U32 };
                new_instrs.push(Instr::with_comps(
                    Dst::Ssa(rel_ssa),
                    comps,
                    Op::Ldp {
                        ty,
                        size: comps,
                        addr: Src::Ssa(addr),
                        offset: disp,
                    },
                ));
            }
            if let Some(t) = term {
                new_instrs.push(t);
            }
        }

        shader.blocks[bi].instrs = new_instrs;
    }
}

fn try_allocate_regs(
    shader: &mut Shader,
    compiler: &ir3_compiler,
    options: &ir3_shader_options,
) -> Result<(), RaError> {
    let n_ssa = shader.ssa.len();
    let n_blk = shader.blocks.len();
    if n_ssa == 0 || n_blk == 0 {
        shader.max_full_reg = 0;
        shader.max_half_reg = -1;
        shader.double_threadsize = options.real_wavesize != IR3_SINGLE_ONLY;
        return Ok(());
    }

    // 1. Compute global instruction positions per block & iterative backward liveness.
    let mut blk_start = vec![0u32; n_blk];
    let mut blk_end = vec![0u32; n_blk];
    let mut pos = 0u32;
    for (bi, b) in shader.blocks.iter().enumerate() {
        blk_start[bi] = pos;
        pos += (b.instrs.len() as u32).max(1);
        blk_end[bi] = pos;
    }

    let mut live_in: Vec<SsaBitSet> = (0..n_blk).map(|_| SsaBitSet::new(n_ssa)).collect();
    let mut live_out: Vec<SsaBitSet> = (0..n_blk).map(|_| SsaBitSet::new(n_ssa)).collect();

    // Precompute phi uses contributed along each incoming edge `(pred -> succ)`.
    let mut phi_edge_uses: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (bi, b) in shader.blocks.iter().enumerate() {
        for ins in &b.instrs {
            if let Op::Phi(srcs) = &ins.op {
                for &(pred, s) in srcs {
                    if let Src::Ssa(SsaId(id)) = s {
                        phi_edge_uses.entry((pred.0, bi as u32)).or_default().push(id);
                    }
                }
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_blk).rev() {
            let mut out_set = SsaBitSet::new(n_ssa);
            for &succ in &shader.blocks[bi].succs {
                out_set.union_with(&live_in[succ.0 as usize]);
                // Remove succ's phi defs from edge liveness, add phi incoming uses from `bi`.
                for ins in &shader.blocks[succ.0 as usize].instrs {
                    if matches!(ins.op, Op::Phi(_)) {
                        if let Dst::Ssa(SsaId(id)) = ins.dst {
                            out_set.remove(id);
                        }
                    } else {
                        break;
                    }
                }
                if let Some(uses) = phi_edge_uses.get(&(bi as u32, succ.0)) {
                    for &u in uses {
                        out_set.insert(u);
                    }
                }
            }

            let mut cur = out_set.clone();
            for ins in shader.blocks[bi].instrs.iter().rev() {
                if let Dst::Ssa(SsaId(id)) = ins.dst {
                    cur.remove(id);
                }
                if !matches!(ins.op, Op::Phi(_)) {
                    ins.for_each_src(|s| {
                        if let Src::Ssa(SsaId(id)) = s {
                            cur.insert(id);
                        }
                    });
                }
            }

            if live_out[bi] != out_set {
                live_out[bi] = out_set;
                changed = true;
            }
            if live_in[bi] != cur {
                live_in[bi] = cur;
                changed = true;
            }
        }
    }

    // 2. Build conservative linear live intervals `[start, end]` covering all loops/uses.
    let mut start_pt = vec![u32::MAX; n_ssa];
    let mut end_pt = vec![0u32; n_ssa];
    let extend = |start_pt: &mut [u32], end_pt: &mut [u32], id: u32, p: u32| {
        let i = id as usize;
        if p < start_pt[i] {
            start_pt[i] = p;
        }
        if p > end_pt[i] {
            end_pt[i] = p;
        }
    };

    for (bi, b) in shader.blocks.iter().enumerate() {
        let bs = blk_start[bi];
        let be = blk_end[bi];
        for id in live_in[bi].iter() {
            extend(&mut start_pt, &mut end_pt, id, bs);
        }
        for id in live_out[bi].iter() {
            extend(&mut start_pt, &mut end_pt, id, be);
        }
        for (ii, ins) in b.instrs.iter().enumerate() {
            let p = bs + ii as u32;
            if let Dst::Ssa(SsaId(id)) = ins.dst {
                extend(&mut start_pt, &mut end_pt, id, p);
                // Fixed entry inputs must be held from program point 0!
                if shader.ssa[id as usize].fixed_reg.is_some() {
                    extend(&mut start_pt, &mut end_pt, id, 0);
                }
            }
            if !matches!(ins.op, Op::Phi(_)) {
                ins.for_each_src(|s| {
                    if let Src::Ssa(SsaId(id)) = s {
                        extend(&mut start_pt, &mut end_pt, id, p);
                    }
                });
            }
        }
    }

    // Keep every non-fully-aliased stage output SSA live until program end (`pos`)
    // so all VS/FS outputs occupy distinct, non-overlapping physical registers at `end`!
    let mut is_stage_output = vec![false; n_ssa];
    for out in &shader.stage_outputs {
        if out.has_gpr {
            is_stage_output[out.ssa.0 as usize] = true;
            extend(&mut start_pt, &mut end_pt, out.ssa.0, pos);
        }
    }

    // 2b. Coalesce tied operands (e.g., `atomic.b.*` ties `dst` to `data` src1)
    //     so they receive the exact same physical register and merged live range!
    let mut tied_to: Vec<Option<u32>> = vec![None; n_ssa];
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let (Dst::Ssa(SsaId(dst_id)), Some(SsaId(src_id))) = (ins.dst, ins.tied_src_ssa()) {
                let mut root = src_id;
                while let Some(r) = tied_to[root as usize] {
                    root = r;
                }
                if root != dst_id {
                    tied_to[dst_id as usize] = Some(root);
                    let ds = start_pt[dst_id as usize];
                    let de = end_pt[dst_id as usize];
                    if ds != u32::MAX {
                        extend(&mut start_pt, &mut end_pt, root, ds);
                        extend(&mut start_pt, &mut end_pt, root, de);
                    }
                    // Suppress independent interval creation for the tied dst.
                    start_pt[dst_id as usize] = u32::MAX;
                }
            }
        }
    }

    // 2c. Zero-Copy Split Aliasing & Collect Pre-Allocation!
    //     - `s = Split(vec_id, comp)` aliases directly onto `(vec_id, comp)` with
    //       per-component lifetime tracking -> emits ZERO `mov` instructions!
    //     - `col = Collect([s0..sk-1])` pre-allocates `col` covering its scalar
    //       producers -> producers write DIRECTLY into `rC.0..rC.(k-1)` -> ZERO `mov`s!
    let mut comp_end: Vec<[u32; 4]> = vec![[0u32; 4]; n_ssa];
    for id in 0..n_ssa {
        if start_pt[id] != u32::MAX {
            let e = end_pt[id].max(start_pt[id]);
            for c in 0..(shader.ssa[id].comps.min(4) as usize) {
                comp_end[id][c] = e;
            }
        }
    }

    let mut is_tied_root = vec![false; n_ssa];
    for &t in &tied_to {
        if let Some(r) = t {
            is_tied_root[r as usize] = true;
        }
    }

    // Track `(parent_vec_ssa, comp_offset)` for any SSA aliased into a vector.
    let mut vec_alias: Vec<Option<(u32, u8)>> = vec![None; n_ssa];
    let mut split_aliased_parent = vec![false; n_ssa];

    // Pass A: Alias `Op::Split` scalars onto their parent vector's exact component!
    for b in &shader.blocks {
        for ins in &b.instrs {
            let Dst::Ssa(SsaId(dst_id)) = ins.dst else { continue };
            if start_pt[dst_id as usize] == u32::MAX
                || shader.ssa[dst_id as usize].fixed_reg.is_some()
                || tied_to[dst_id as usize].is_some()
                || is_tied_root[dst_id as usize]
                || is_stage_output[dst_id as usize]
            {
                continue;
            }
            if let Op::Split {
                src: Src::Ssa(SsaId(vec_id)),
                comp,
            } = ins.op
            {
                // Resolve chained ties (e.g., Split(AtomicB_res, 0) -> AtomicB data_vec!).
                let mut parent = vec_id;
                while let Some(r) = tied_to[parent as usize] {
                    parent = r;
                }
                if start_pt[parent as usize] == u32::MAX || vec_alias[parent as usize].is_some() {
                    continue;
                }
                let pinfo = shader.ssa[parent as usize];
                let dinfo = shader.ssa[dst_id as usize];
                if pinfo.file == dinfo.file
                    && dinfo.comps == 1
                    && (comp as u8) < pinfo.comps
                    && pinfo.comps <= 4
                {
                    let de = end_pt[dst_id as usize].max(start_pt[dst_id as usize]);
                    if de > comp_end[parent as usize][comp as usize] {
                        comp_end[parent as usize][comp as usize] = de;
                    }
                    vec_alias[dst_id as usize] = Some((parent, comp));
                    split_aliased_parent[parent as usize] = true;
                    start_pt[dst_id as usize] = u32::MAX;
                }
            }
        }
    }

    // Pass B: Pre-allocate `Op::Collect` around its scalar producers so producers
    // write directly into the contiguous vector registers (eliminates output/sam/stib movs!).
    // First locate which block defines each SSA so we only coalesce intra-block producers.
    let mut def_blk: Vec<Option<usize>> = vec![None; n_ssa];
    let mut def_is_phi_or_input = vec![false; n_ssa];
    let mut is_tex_prefetch = vec![false; n_ssa];
    let mut has_any_tex_prefetch = false;
    for (bi, b) in shader.blocks.iter().enumerate() {
        for ins in &b.instrs {
            if let Dst::Ssa(SsaId(id)) = ins.dst {
                def_blk[id as usize] = Some(bi);
                if matches!(ins.op, Op::Phi(_) | Op::Input { .. } | Op::TexPrefetch { .. }) {
                    def_is_phi_or_input[id as usize] = true;
                }
                if matches!(ins.op, Op::TexPrefetch { .. }) {
                    is_tex_prefetch[id as usize] = true;
                    has_any_tex_prefetch = true;
                    // Hardware pre-loads texels BEFORE shader instruction 0!
                    start_pt[id as usize] = 0;
                }
            }
        }
    }
    // Keep fixed hardware inputs (e.g. `PERSP_PIXEL` at `r0.x..r0.y`) live through
    // point 1 when `TexPrefetch` is active so prefetched texels never clobber `r0.x`!
    if has_any_tex_prefetch {
        for ins in &shader.blocks[0].instrs {
            if matches!(ins.op, Op::Input { .. }) {
                if let Dst::Ssa(SsaId(id)) = ins.dst {
                    start_pt[id as usize] = 0;
                    end_pt[id as usize] = end_pt[id as usize].max(1);
                }
            }
        }
    }

    let mut is_collect_coalesced = vec![false; n_ssa];
    for (bi, b) in shader.blocks.iter().enumerate() {
        for ins in &b.instrs {
            let Dst::Ssa(SsaId(cid)) = ins.dst else { continue };
            if start_pt[cid as usize] == u32::MAX
                || shader.ssa[cid as usize].fixed_reg.is_some()
                || is_tied_root[cid as usize]
                || tied_to[cid as usize].is_some()
                || split_aliased_parent[cid as usize]
            {
                continue;
            }
            let Op::Collect { srcs, .. } = &ins.op else { continue };
            let cinfo = shader.ssa[cid as usize];
            if srcs.len() < 2 || srcs.len() > 4 || srcs.len() as u8 != cinfo.comps {
                continue;
            }
            let ce = end_pt[cid as usize].max(start_pt[cid as usize]);
            let mut elem_ids: Vec<u32> = Vec::with_capacity(srcs.len());
            let mut ok = true;
            let mut min_start = start_pt[cid as usize];

            for s in srcs {
                let Src::Ssa(SsaId(sid)) = *s else {
                    ok = false;
                    break;
                };
                if elem_ids.contains(&sid)
                    || start_pt[sid as usize] == u32::MAX
                    || shader.ssa[sid as usize].fixed_reg.is_some()
                    || shader.ssa[sid as usize].file != cinfo.file
                    || shader.ssa[sid as usize].comps != 1
                    || def_blk[sid as usize] != Some(bi)
                    || def_is_phi_or_input[sid as usize]
                    || tied_to[sid as usize].is_some()
                    || is_tied_root[sid as usize]
                    || is_stage_output[sid as usize]
                    || vec_alias[sid as usize].is_some()
                    || split_aliased_parent[sid as usize]
                    || is_collect_coalesced[sid as usize]
                    || end_pt[sid as usize] > ce
                {
                    ok = false;
                    break;
                }
                min_start = min_start.min(start_pt[sid as usize]);
                elem_ids.push(sid);
            }

            if ok {
                start_pt[cid as usize] = min_start;
                for (comp, &sid) in elem_ids.iter().enumerate() {
                    vec_alias[sid as usize] = Some((cid, comp as u8));
                    start_pt[sid as usize] = u32::MAX;
                    comp_end[cid as usize][comp] = ce;
                }
                is_collect_coalesced[cid as usize] = true;
            }
        }
    }

    let mut intervals: Vec<Interval> = Vec::with_capacity(n_ssa);
    for id in 0..n_ssa {
        if start_pt[id] == u32::MAX {
            continue;
        }
        let info = shader.ssa[id];
        let mut max_e = end_pt[id].max(start_pt[id]);
        for c in 0..(info.comps.min(4) as usize) {
            if comp_end[id][c] > max_e {
                max_e = comp_end[id][c];
            }
        }
        intervals.push(Interval {
            ssa: id as u32,
            start: start_pt[id],
            end: max_e,
            file: info.file,
            comps: info.comps,
            fixed: info.fixed_reg,
        });
    }
    // Sort by start point (fixed inputs first when equal).
    intervals.sort_by_key(|iv| (iv.start, if iv.fixed.is_some() { 0 } else { 1 }, iv.ssa));

    // 3. Linear-scan allocation over unified mergedregs physical RF!
    let ra_full_limit = if crate::config().spill_test {
        10usize // Force real ldp/stp spilling even on tiny shaders for silicon verification!
    } else {
        MAX_FULL_SCALARS
    };
    let rr_window = if crate::config().spill_test {
        0usize
    } else {
        let hw_max = unsafe { (*compiler.info).max_waves }.max(1);
        let wave_gran = unsafe { (*compiler.info).wave_granularity }.max(1) as u32;
        let max_pairs = (hw_max / wave_gran).max(1);
        let supports_double = unsafe { (*compiler.info).props.supports_double_threadsize };
        let is_wave128_cand = shader.stage != MESA_SHADER_VERTEX
            && supports_double
            && options.real_wavesize != IR3_SINGLE_ONLY;
        let denom = max_pairs * if is_wave128_cand { 2 } else { 1 };
        let free_vec4s = (compiler.reg_size_vec4 / denom).clamp(3, 12) as usize;
        (free_vec4s * 4).min(ra_full_limit.saturating_sub(2))
    };
    let mut pools = RegPools::new(rr_window);
    let mut active: Vec<(u32, u32, Reg, u8, bool)> = Vec::new(); // (end, ssa, reg, comps, fixed)
    let mut assign: Vec<Option<Reg>> = vec![None; n_ssa];

    // Classify scalar ALU ops by `(block, op_key)` and record their SSA inputs so
    // consecutive independent sibling RGB/RGBA operations get contiguous registers
    // (for `(rpt1..rpt3)` packing) without letting RAW-dependent reduction chains
    // climb monotonically into higher registers!
    let mut alu_op_key: Vec<u16> = vec![0; n_ssa];
    let mut def_src_ssas: Vec<[u32; 3]> = vec![[u32::MAX; 3]; n_ssa];
    for b in &shader.blocks {
        for ins in &b.instrs {
            let Dst::Ssa(SsaId(id)) = ins.dst else { continue };
            let key: u16 = match &ins.op {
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
            };
            alu_op_key[id as usize] = key;
            if key != 0 {
                let mut si = 0usize;
                ins.for_each_src(|s| {
                    if let Src::Ssa(SsaId(sid)) = s {
                        if si < 3 {
                            def_src_ssas[id as usize][si] = sid;
                            si += 1;
                        }
                    }
                });
            }
        }
    }

    let reads_any_in = |ssa: u32, group: &[u32; 4], len: usize| -> bool {
        let srcs = def_src_ssas[ssa as usize];
        srcs.iter()
            .any(|&s| s != u32::MAX && group[..len].contains(&s))
    };

    let mut spill_victims: Vec<u32> = Vec::new();
    // `(blk, op_key, last_reg, run_len, group_ssas)` capped at 4 and broken on RAW!
    let mut prev_alu: Option<(Option<usize>, u16, Reg, usize, [u32; 4])> = None;

    for (iv_idx, iv) in intervals.iter().enumerate() {
        let op_k = alu_op_key[iv.ssa as usize];
        let blk_k = def_blk[iv.ssa as usize];
        // Pure scalar Cat2/Cat3 instructions read inputs before writing dst, so a
        // same-file single-scalar operand dying right at `iv.start` (`end == iv.start`)
        // can be safely reused in-place (`add.f r3.x, (last)r3.x, (last)r4.w`)!
        let allow_inplace = iv.fixed.is_none()
            && iv.comps == 1
            && (1..400).contains(&op_k)
            && matches!(iv.file, RegFile::Full | RegFile::Half);

        // Expire finished intervals (`end < iv.start`, or `end <= iv.start` for in-place scalar ALU).
        let mut i = 0;
        while i < active.len() {
            let expired = active[i].0 < iv.start
                || (allow_inplace
                    && active[i].0 == iv.start
                    && active[i].3 == 1
                    && !active[i].4
                    && active[i].2.file == iv.file);
            if expired {
                let (_, _, reg, comps, _) = active.swap_remove(i);
                pools.mark(reg, comps, false);
            } else {
                i += 1;
            }
        }

        let mut hint_alloc: Option<Reg> = None;
        let mut continued_group: Option<(usize, [u32; 4])> = None;
        if iv.fixed.is_none()
            && iv.comps == 1
            && op_k != 0
            && matches!(iv.file, RegFile::Full | RegFile::Half)
        {
            if let Some((pb, pk, pr, plen, pgroup)) = prev_alu {
                if pb == blk_k
                    && pk == op_k
                    && pr.file == iv.file
                    && plen < 4
                    && !reads_any_in(iv.ssa, &pgroup, plen)
                {
                    if let Some(hr) = pools.try_alloc_at(pr.offset(1), ra_full_limit) {
                        hint_alloc = Some(hr);
                        let mut ng = pgroup;
                        ng[plen] = iv.ssa;
                        continued_group = Some((plen + 1, ng));
                    }
                }
            }
            if hint_alloc.is_none() {
                let mut run = 1usize;
                let mut look_group = [u32::MAX; 4];
                look_group[0] = iv.ssa;
                let mut prev_start = iv.start;
                while run < 4 && iv_idx + run < intervals.len() {
                    let nxt = &intervals[iv_idx + run];
                    if nxt.comps == 1
                        && nxt.fixed.is_none()
                        && nxt.file == iv.file
                        && def_blk[nxt.ssa as usize] == blk_k
                        && alu_op_key[nxt.ssa as usize] == op_k
                        && nxt.start <= prev_start + 2
                        && !reads_any_in(nxt.ssa, &look_group, run)
                    {
                        look_group[run] = nxt.ssa;
                        prev_start = nxt.start;
                        run += 1;
                    } else {
                        break;
                    }
                }
                if run >= 2 {
                    // For scalar Cat2/Cat3 vector groups, first check if one of `iv`'s own
                    // just-expired input regs starts a contiguous `run` where every beat `k`
                    // is either already free or dying right at `intervals[iv_idx + k].start`!
                    if allow_inplace {
                        let max_slot = if iv.file == RegFile::Full {
                            ra_full_limit
                        } else {
                            (ra_full_limit * 2).min(MAX_HALF_SCALARS)
                        };
                        for &src_ssa in &def_src_ssas[iv.ssa as usize] {
                            if src_ssa == u32::MAX {
                                continue;
                            }
                            let src_reg = if let Some((parent, comp)) = vec_alias[src_ssa as usize] {
                                assign[parent as usize].map(|pr| pr.offset(comp as u16))
                            } else {
                                assign[src_ssa as usize]
                            };
                            let Some(base_r) = src_reg else { continue };
                            if base_r.file != iv.file || (base_r.idx as usize) + run > max_slot {
                                continue;
                            }
                            let all_ok = (1..run).all(|k| {
                                let target = base_r.offset(k as u16);
                                let k_start = intervals[iv_idx + k].start;
                                let mut blockers = active.iter().filter(|&&(_, _, ar, ac, _)| {
                                    (0..(ac as u16)).any(|c| regs_overlap(ar.offset(c), target))
                                });
                                match blockers.next() {
                                    None => true,
                                    Some(&(end, _, ar, ac, fixed)) => {
                                        blockers.next().is_none()
                                            && !fixed
                                            && ac == 1
                                            && ar == target
                                            && end <= k_start
                                    }
                                }
                            });
                            if all_ok {
                                if let Some(hr) = pools.try_alloc_at(base_r, ra_full_limit) {
                                    hint_alloc = Some(hr);
                                    break;
                                }
                            }
                        }
                    }
                    if hint_alloc.is_none() {
                        if let Some(start_r) = pools.find_free_run_start(iv.file, run, ra_full_limit)
                        {
                            hint_alloc = pools.try_alloc_at(start_r, ra_full_limit);
                        }
                    }
                }
            }
        }

        let reg = if let Some(fixed) = iv.fixed {
            pools.mark(fixed, iv.comps, true);
            fixed
        } else if let Some(hr) = hint_alloc {
            hr
        } else if let Some(r) = pools.alloc(iv.file, iv.comps, ra_full_limit) {
            r
        } else {
            // Register pressure exceeded: choose best spill victims (furthest end)
            // among active non-fixed, non-tied, non-aliased GPR intervals!
            if matches!(iv.file, RegFile::Full | RegFile::Half) {
                let mut cands: Vec<(u32, u32, usize)> = active
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(_, sid, r, _, fixed))| {
                        !fixed
                            && !is_tied_root[sid as usize]
                            && !is_stage_output[sid as usize]
                            && !is_tex_prefetch[sid as usize]
                            && !split_aliased_parent[sid as usize]
                            && !is_collect_coalesced[sid as usize]
                            && matches!(r.file, RegFile::Full | RegFile::Half)
                            && (end_pt[sid as usize].saturating_sub(start_pt[sid as usize]) > 3)
                            && !spill_victims.contains(&sid)
                    })
                    .map(|(ai, &(end, sid, _, _, _))| (end, sid, ai))
                    .collect();
                // Fallback: if all active intervals are coalesced vectors, allow spilling them too.
                if cands.is_empty() {
                    cands = active
                        .iter()
                        .enumerate()
                        .filter(|&(_, &(_, sid, r, _, fixed))| {
                            !fixed
                                && !is_tied_root[sid as usize]
                                && !is_stage_output[sid as usize]
                                && !is_tex_prefetch[sid as usize]
                                && matches!(r.file, RegFile::Full | RegFile::Half)
                                && !spill_victims.contains(&sid)
                        })
                        .map(|(ai, &(end, sid, _, _, _))| (end, sid, ai))
                        .collect();
                }
                cands.sort_by(|a, b| b.0.cmp(&a.0));
                if let Some(&(_, victim_ssa, ai)) = cands.first() {
                    spill_victims.push(victim_ssa);
                    let (_, _, vreg, vcomps, _) = active.swap_remove(ai);
                    pools.mark(vreg, vcomps, false);
                    if let Some(r2) = pools.alloc(iv.file, iv.comps, ra_full_limit) {
                        r2
                    } else {
                        if let Some(&(_, v2, _)) = cands.get(1) {
                            spill_victims.push(v2);
                        }
                        return Err(RaError::NeedSpill(spill_victims));
                    }
                } else {
                    return Err(RaError::Fatal(format!(
                        "no spillable candidate for {:?} comps={}",
                        iv.file, iv.comps
                    )));
                }
            } else {
                return Err(RaError::Fatal(format!(
                    "non-spillable reg file exhausted: {:?} (comps={})",
                    iv.file, iv.comps
                )));
            }
        };

        assign[iv.ssa as usize] = Some(reg);
        if iv.comps == 1 && op_k != 0 && matches!(reg.file, RegFile::Full | RegFile::Half) {
            if let Some((nlen, ng)) = continued_group {
                prev_alu = Some((blk_k, op_k, reg, nlen, ng));
            } else {
                let mut ng = [u32::MAX; 4];
                ng[0] = iv.ssa;
                prev_alu = Some((blk_k, op_k, reg, 1, ng));
            }
        } else {
            prev_alu = None;
        }
        // Push per-component expiry entries for split-aliased vectors so unused
        // components expire immediately while used splits hold only their lane!
        if split_aliased_parent[iv.ssa as usize] && iv.comps > 1 && iv.comps <= 4 {
            for c in 0..(iv.comps as u16) {
                let ce = comp_end[iv.ssa as usize][c as usize].max(iv.start);
                active.push((ce, iv.ssa, reg.offset(c), 1, iv.fixed.is_some()));
            }
        } else {
            active.push((iv.end, iv.ssa, reg, iv.comps, iv.fixed.is_some()));
        }
    }

    if !spill_victims.is_empty() {
        return Err(RaError::NeedSpill(spill_victims));
    }

    // Propagate physical register assignments to tied SSA destinations and
    // zero-copy Split/Collect aliases.
    for id in 0..n_ssa {
        if let Some(mut root) = tied_to[id] {
            while let Some(r) = tied_to[root as usize] {
                root = r;
            }
            assign[id] = assign[root as usize];
        }
    }
    for id in 0..n_ssa {
        if let Some((parent, comp)) = vec_alias[id] {
            if let Some(pr) = assign[parent as usize] {
                assign[id] = Some(pr.offset(comp as u16));
            }
        }
    }

    // Record allocated physical register IDs for all VS/FS stage outputs.
    for out in &mut shader.stage_outputs {
        if !out.has_gpr {
            out.regid = 0xfc; // INVALID_REG (all 4 RT components aliased via alias.rt)
        } else if let Some(r) = assign[out.ssa.0 as usize] {
            out.regid = r.idx as u8;
            out.half = r.file.is_half();
        }
    }

    // Track highest physical registers used across the shader.
    let mut max_full_scalar: i32 = -1;
    let mut max_half_scalar: i32 = -1;
    let mut max_shared_scalar: i32 = -1;

    let mut record_reg = |r: Reg, comps: u8| {
        let last = r.idx as i32 + comps as i32 - 1;
        match r.file {
            RegFile::Full => {
                if last > max_full_scalar {
                    max_full_scalar = last;
                }
            }
            RegFile::Half => {
                if last > max_half_scalar {
                    max_half_scalar = last;
                }
            }
            RegFile::SharedFull | RegFile::SharedHalf => {
                if last > max_shared_scalar {
                    max_shared_scalar = last;
                }
            }
            RegFile::Pred | RegFile::Addr => {}
        }
    };

    for iv in &intervals {
        if let Some(r) = assign[iv.ssa as usize] {
            record_reg(r, iv.comps);
        }
    }

    // 4. Lower Phi nodes to edge `ParCopy` instructions in predecessors (CSSA).
    let mut edge_copies: HashMap<u32, Vec<(Reg, Src, HwType)>> = HashMap::new();
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Op::Phi(srcs) = &ins.op {
                let Dst::Ssa(SsaId(dst_id)) = ins.dst else { continue };
                let Some(dst_reg) = assign[dst_id as usize] else { continue };
                let ty = if dst_reg.file.is_half() {
                    HwType::U16
                } else {
                    HwType::U32
                };
                for &(BlockId(pred_id), s) in srcs {
                    let mapped_src = match s {
                        Src::Ssa(SsaId(sid)) => match assign[sid as usize] {
                            Some(sr) => Src::Reg(sr),
                            None => Src::ImmU(0),
                        },
                        other => other,
                    };
                    if mapped_src != Src::Reg(dst_reg) {
                        edge_copies
                            .entry(pred_id)
                            .or_default()
                            .push((dst_reg, mapped_src, ty));
                    }
                }
            }
        }
    }

    // Scratch full register for ParCopy cycle breaking (only allocated if a real cycle occurs).
    // Pick the lowest free full scalar strictly above `max_full_scalar` (and above half RF)
    // so breaking a cycle in a small shader NEVER inflates `max_reg` to r47!
    let min_free_full = ((max_full_scalar + 1).max((max_half_scalar + 2) / 2)).max(0) as usize;
    let scratch_full = Reg::full(min_free_full.min(MAX_FULL_SCALARS - 1) as u16);
    let mut used_scratch = false;

    // 5. Rewrite every instruction's SSA defs/uses to physical registers, lower
    //    `Collect`, `Split`, `Copy`, and emit lowered `ParCopy`s at block exits.
    let mut collected_prefetches: Vec<TexPrefetchDesc> = Vec::new();
    for (bi, b) in shader.blocks.iter_mut().enumerate() {
        let old_instrs = std::mem::take(&mut b.instrs);
        let mut new_instrs = Vec::with_capacity(old_instrs.len() + 8);

        for mut ins in old_instrs {
            // Drop pure SSA meta instructions that are handled separately.
            match ins.op {
                Op::Phi(_) | Op::Input { .. } | Op::Undef => continue,
                Op::TexPrefetch {
                    src_inloc,
                    wrmask,
                    half,
                    bindless,
                    tex_id,
                    samp_id,
                    tex_bindless_id,
                    samp_bindless_id,
                } => {
                    if let Dst::Ssa(SsaId(id)) = ins.dst {
                        if let Some(dr) = assign[id as usize] {
                            if dr.idx > 0x3f {
                                return Err(RaError::Fatal(format!(
                                    "tex_prefetch dst {} exceeds hardware 0x3f limit",
                                    dr
                                )));
                            }
                            collected_prefetches.push(TexPrefetchDesc {
                                src_inloc,
                                dst_regid: dr.idx as u8,
                                wrmask,
                                half,
                                bindless,
                                tex_id,
                                samp_id,
                                tex_bindless_id,
                                samp_bindless_id,
                            });
                        }
                    }
                    continue;
                }
                _ => {}
            }

            // Rewrite dst SSA -> Reg.
            let dst_reg_opt = match ins.dst {
                Dst::Ssa(SsaId(id)) => match assign[id as usize] {
                    Some(r) => {
                        ins.dst = Dst::Reg(r);
                        Some(r)
                    }
                    None => {
                        // Dead unused def with no side effects.
                        if !ins.has_side_effects() {
                            continue;
                        }
                        ins.dst = Dst::None;
                        None
                    }
                },
                Dst::Reg(r) => Some(r),
                Dst::None => None,
            };

            // Rewrite all src SSAs -> Regs.
            ins.for_each_src_mut(|s| {
                if let Src::Ssa(SsaId(id)) = *s {
                    *s = match assign[id as usize] {
                        Some(r) => Src::Reg(r),
                        None => Src::ImmU(0),
                    };
                }
            });

            // Lower pseudo ops (`Copy`, `Collect`, `Split`) to concrete Cat1 `Mov`.
            match ins.op {
                Op::Copy { src, ty } => {
                    if let Some(dr) = dst_reg_opt {
                        if src != Src::Reg(dr) {
                            new_instrs.push(Instr::new(
                                Dst::Reg(dr),
                                Op::Mov {
                                    src_ty: ty,
                                    dst_ty: ty,
                                    src,
                                    round: 0,
                                },
                            ));
                        }
                    }
                }
                Op::Split { src, comp } => {
                    if let (Some(dr), Some(sr)) = (dst_reg_opt, src.as_reg()) {
                        let src_comp = sr.offset(comp as u16);
                        if src_comp != dr {
                            let ty = if dr.file.is_half() {
                                HwType::U16
                            } else {
                                HwType::U32
                            };
                            new_instrs.push(Instr::new(
                                Dst::Reg(dr),
                                Op::Mov {
                                    src_ty: ty,
                                    dst_ty: ty,
                                    src: Src::Reg(src_comp),
                                    round: 0,
                                },
                            ));
                        }
                    }
                }
                Op::Collect { srcs, ty } => {
                    if let Some(dr) = dst_reg_opt {
                        let mut pairs = Vec::with_capacity(srcs.len());
                        for (i, s) in srcs.into_iter().enumerate() {
                            let d = dr.offset(i as u16);
                            if s != Src::Reg(d) {
                                pairs.push((d, s, ty));
                            }
                        }
                        if !pairs.is_empty() {
                            let broke = lower_par_copy(&mut new_instrs, pairs, scratch_full);
                            used_scratch |= broke;
                        }
                    }
                }
                _ => new_instrs.push(ins),
            }
        }

        // Emit edge ParCopies right before the block's terminator (`Jump`/`Br`/`End`).
        if let Some(copies) = edge_copies.remove(&(bi as u32)) {
            let term = if matches!(
                new_instrs.last().map(|i| &i.op),
                Some(Op::Jump { .. } | Op::Br { .. } | Op::End)
            ) {
                new_instrs.pop()
            } else {
                None
            };
            // Also preserve any `cmps` defining `p0` right before `Br` so `ParCopy`
            // doesn't reorder around branch condition if it reads a phi dest.
            // (Since `p0` is never a phi dest here, placing ParCopy before `Br` is safe
            // unless `Br`'s predicate was computed before `ParCopy` — which is already in `p0`!)
            let broke = lower_par_copy(&mut new_instrs, copies, scratch_full);
            used_scratch |= broke;
            if let Some(t) = term {
                new_instrs.push(t);
            }
        }

        b.instrs = new_instrs;
    }

    shader.tex_prefetches = collected_prefetches;
    if !shader.tex_prefetches.is_empty() {
        let mut body_uses_helpers = false;
        for b in &shader.blocks {
            for ins in &b.instrs {
                if matches!(
                    ins.op,
                    Op::Cat5 {
                        op: Cat5Op::Sam
                            | Cat5Op::Samb
                            | Cat5Op::Getlod
                            | Cat5Op::Dsx
                            | Cat5Op::Dsy
                            | Cat5Op::Dsxpp1
                            | Cat5Op::Dsypp1,
                        ..
                    } | Op::QuadShuffle { .. }
                ) {
                    body_uses_helpers = true;
                }
            }
        }
        shader.prefetch_end_of_quad = !body_uses_helpers;
    } else {
        shader.prefetch_end_of_quad = false;
    }

    if used_scratch {
        max_full_scalar = max_full_scalar.max(scratch_full.idx as i32);
    }

    // 6. Compute Adreno A7xx/A8xx `max_reg` / `max_half_reg` / `double_threadsize`.
    let max_full_vec4 = if max_full_scalar >= 0 {
        max_full_scalar / 4
    } else {
        -1
    };
    let max_half_vec4 = if max_half_scalar >= 0 {
        max_half_scalar / 4
    } else {
        -1
    };
    // With mergedregs=true, hardware `max_reg` must cover half regs as well (`half / 2`).
    let merged_full_vec4 = if max_half_vec4 >= 0 {
        max_full_vec4.max(max_half_vec4 / 2)
    } else {
        max_full_vec4
    };

    shader.max_full_reg = merged_full_vec4;
    shader.max_half_reg = max_half_vec4;
    shader.max_shared_reg = if max_shared_scalar >= 0 {
        max_shared_scalar / 4
    } else {
        -1
    };

    let supports_double = unsafe { (*compiler.info).props.supports_double_threadsize };
    // Wave128 (`double_threadsize`) applies to Compute and Fragment stages
    // when max_reg < 24; Vertex shaders always execute Wave64 on Adreno.
    shader.double_threadsize = shader.stage != MESA_SHADER_VERTEX
        && supports_double
        && options.real_wavesize != IR3_SINGLE_ONLY
        && merged_full_vec4 < 24;

    Ok(())
}

/// Check whether two physical registers share any underlying merged-RF half-unit!
/// On Adreno A7xx/A8xx (`mergedregs = true`), `Full(f)` occupies half-units
/// `[2*f, 2*f + 2)` and `Half(h)` occupies half-unit `[h, h + 1)`.
#[inline(always)]
fn regs_overlap(a: Reg, b: Reg) -> bool {
    let half_span = |r: Reg| -> Option<(u16, u16)> {
        match r.file {
            RegFile::Full => Some((r.idx * 2, r.idx * 2 + 2)),
            RegFile::Half => Some((r.idx, r.idx + 1)),
            _ => None,
        }
    };
    if let (Some((a0, a1)), Some((b0, b1))) = (half_span(a), half_span(b)) {
        return a0 < b1 && b0 < a1;
    }
    a == b
}

/// Classic cycle-breaking parallel copy lowering, fully aware of Adreno merged
/// Full/Half register half-unit aliasing (`rN.c` overlaps `hr(2*idx)` & `hr(2*idx+1)`).
/// Returns `true` if `scratch` was used to break a swap cycle.
fn lower_par_copy(
    out: &mut Vec<Instr>,
    pending_in: Vec<(Reg, Src, HwType)>,
    scratch: Reg,
) -> bool {
    let mut used_scratch = false;
    // Track `(dst, src, src_ty, dst_ty)` so mixed Full/Half cycle breaking can
    // spill a Half reg through a Full scratch reg above `r24` if ever needed.
    let mut pending: Vec<(Reg, Src, HwType, HwType)> = pending_in
        .into_iter()
        .filter(|&(d, s, _)| s != Src::Reg(d))
        .map(|(d, s, ty)| (d, s, ty, ty))
        .collect();

    while !pending.is_empty() {
        // A copy writing `d` is safe iff NO remaining pending copy reads any reg
        // that physically overlaps `d` in the merged register file!
        let ready_idx = pending.iter().position(|&(d, _, _, _)| {
            !pending
                .iter()
                .any(|&(_, s, _, _)| matches!(s, Src::Reg(sr) if regs_overlap(d, sr)))
        });

        if let Some(idx) = ready_idx {
            let (d, s, sty, dty) = pending.swap_remove(idx);
            out.push(Instr::new(
                Dst::Reg(d),
                Op::Mov {
                    src_ty: sty,
                    dst_ty: dty,
                    src: s,
                    round: 0,
                },
            ));
        } else {
            // Pure cycle: save the source(s) conflicting with `pending[0].dst` into `scratch`.
            let cyc_dst = pending[0].0;
            used_scratch = true;
            match cyc_dst.file {
                RegFile::Full => {
                    // Save full 32-bit reg `cyc_dst` into `scratch` (also saves both its halves!).
                    out.push(Instr::new(
                        Dst::Reg(scratch),
                        Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::Reg(cyc_dst),
                            round: 0,
                        },
                    ));
                    let lo_h = Reg::half(cyc_dst.idx * 2);
                    let hi_h = Reg::half(cyc_dst.idx * 2 + 1);
                    for (_, s, sty, _) in &mut pending {
                        if *s == Src::Reg(cyc_dst) {
                            *s = Src::Reg(scratch);
                        } else if *s == Src::Reg(lo_h) && (scratch.idx as usize) * 2 < MAX_HALF_SCALARS {
                            *s = Src::Reg(Reg::half(scratch.idx * 2));
                        } else if *s == Src::Reg(hi_h) && (scratch.idx as usize) * 2 + 1 < MAX_HALF_SCALARS {
                            *s = Src::Reg(Reg::half(scratch.idx * 2 + 1));
                        } else if *s == Src::Reg(lo_h) {
                            // High-pressure shader (>= r24): copy lo_h via u16->u32 into scratch.
                            *s = Src::Reg(scratch);
                            *sty = HwType::U32;
                        }
                    }
                }
                RegFile::Half => {
                    // Check if any pending copy reads the enclosing Full reg of `cyc_dst`.
                    let parent_full = Reg::full(cyc_dst.idx >> 1);
                    let reads_parent = pending
                        .iter()
                        .any(|&(_, s, _, _)| s == Src::Reg(parent_full));
                    if reads_parent {
                        out.push(Instr::new(
                            Dst::Reg(scratch),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::Reg(parent_full),
                                round: 0,
                            },
                        ));
                        let lo_h = Reg::half(parent_full.idx * 2);
                        let hi_h = Reg::half(parent_full.idx * 2 + 1);
                        for (_, s, sty, _) in &mut pending {
                            if *s == Src::Reg(parent_full) {
                                *s = Src::Reg(scratch);
                            } else if *s == Src::Reg(lo_h) && (scratch.idx as usize) * 2 < MAX_HALF_SCALARS {
                                *s = Src::Reg(Reg::half(scratch.idx * 2));
                            } else if *s == Src::Reg(hi_h) && (scratch.idx as usize) * 2 + 1 < MAX_HALF_SCALARS {
                                *s = Src::Reg(Reg::half(scratch.idx * 2 + 1));
                            } else if *s == Src::Reg(lo_h) {
                                *s = Src::Reg(scratch);
                                *sty = HwType::U32;
                            }
                        }
                    } else if (scratch.idx as usize) * 2 < MAX_HALF_SCALARS {
                        let tmp = Reg::half(scratch.idx * 2);
                        out.push(Instr::new(
                            Dst::Reg(tmp),
                            Op::Mov {
                                src_ty: HwType::U16,
                                dst_ty: HwType::U16,
                                src: Src::Reg(cyc_dst),
                                round: 0,
                            },
                        ));
                        for (_, s, _, _) in &mut pending {
                            if *s == Src::Reg(cyc_dst) {
                                *s = Src::Reg(tmp);
                            }
                        }
                    } else {
                        out.push(Instr::new(
                            Dst::Reg(scratch),
                            Op::Mov {
                                src_ty: HwType::U16,
                                dst_ty: HwType::U32,
                                src: Src::Reg(cyc_dst),
                                round: 0,
                            },
                        ));
                        for (_, s, sty, _) in &mut pending {
                            if *s == Src::Reg(cyc_dst) {
                                *s = Src::Reg(scratch);
                                *sty = HwType::U32;
                            }
                        }
                    }
                }
                _ => {
                    let ty = pending[0].2;
                    out.push(Instr::new(
                        Dst::Reg(scratch),
                        Op::Mov {
                            src_ty: ty,
                            dst_ty: ty,
                            src: Src::Reg(cyc_dst),
                            round: 0,
                        },
                    ));
                    for (_, s, _, _) in &mut pending {
                        if *s == Src::Reg(cyc_dst) {
                            *s = Src::Reg(scratch);
                        }
                    }
                }
            }
        }
    }

    used_scratch
}
