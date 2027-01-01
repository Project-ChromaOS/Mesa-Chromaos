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

use compiler::bindings::{MESA_SHADER_COMPUTE, MESA_SHADER_VERTEX};
use ir_next_bindings::{
    ir3_compiler, ir3_shader_options, ir3_shader_variant, IR3_DOUBLE_ONLY, IR3_SINGLE_ONLY,
};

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
    /// Shared per-wave RF (`r48.x..r55.w`, indexed `0..32`).
    shared_used: [bool; MAX_SHARED_SCALARS],
    /// Permanently pinned shared RF slots (CS `r48.x..r48.z` workgroup_id and any
    /// physical shared GPRs live-in from `preamble.rs` / `from_nir.rs`).
    shared_pinned: [bool; MAX_SHARED_SCALARS],
    /// Predicate RF (`p0.x..p0.w`, indexed `0..4`).
    pred_used: [bool; MAX_PRED_SCALARS],
    /// Round-robin cursors inside the zero-occupancy-cost max-waves window so
    /// independent ALU chains receive distinct registers for post-RA ILP scheduling!
    rr_full: usize,
    rr_half: usize,
    rr_full_window: usize,
    /// When true, prefer allocating Full registers in r24..r47 first so r0..r23
    /// (which aliases hr0..hr47) remains free for high-pressure Half shaders.
    prefer_high_full: bool,
}

impl RegPools {
    fn new(rr_full_window: usize, prefer_high_full: bool) -> Self {
        Self {
            rf_units: [false; MAX_HALF_UNITS],
            shared_used: [false; MAX_SHARED_SCALARS],
            shared_pinned: [false; MAX_SHARED_SCALARS],
            pred_used: [false; MAX_PRED_SCALARS],
            rr_full: 0,
            rr_half: 0,
            rr_full_window,
            prefer_high_full,
        }
    }

    fn pin_shared(&mut self, r: Reg, comps: u8) {
        if r.file.is_shared() && r.idx >= 48 * 4 {
            let base = (r.idx - 48 * 4) as usize;
            let c = comps.max(1) as usize;
            for u in base..(base + c) {
                if u < MAX_SHARED_SCALARS {
                    self.shared_pinned[u] = true;
                }
            }
        }
    }

    /// Try to allocate a single scalar at exact physical register `r` if completely free.
    fn try_alloc_at(&mut self, r: Reg, full_limit: usize) -> Option<Reg> {
        match r.file {
            RegFile::Full => {
                let limit = full_limit.min(MAX_FULL_SCALARS - 2);
                let f = r.idx as usize;
                if f >= limit {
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
                let limit = full_limit.min(MAX_FULL_SCALARS - 2);
                if limit < run_len {
                    return None;
                }
                let limit_start = limit - run_len;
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

    /// Allocate `comps` contiguous registers from `file`, avoiding WAR-hot Full
    /// registers recently read by an async Cat4/Cat5/Cat6 op when a clean free slot
    /// already exists inside `rr_window` or the current `peak_full_vec4` occupancy tier!
    fn alloc_avoid_war(
        &mut self,
        file: RegFile,
        comps: u8,
        max_full_limit: usize,
        reg_async_read_pt: &[u32; MAX_FULL_SCALARS],
        cur_pt: u32,
        peak_full_vec4: usize,
    ) -> Option<Reg> {
        if file == RegFile::Full {
            let c = comps as usize;
            let limit = max_full_limit.min(MAX_FULL_SCALARS - 2);
            let is_war_hot = |f: usize| -> bool {
                (f..(f + c)).any(|k| reg_async_read_pt[k] > 0 && cur_pt <= reg_async_read_pt[k] + 10)
            };
            // Pass 1: clean round-robin inside max-occupancy window.
            let win = self.rr_full_window.min(limit);
            if win >= c {
                let span = win - c + 1;
                let start = self.rr_full % span;
                for step in 0..span {
                    let f = (start + step) % span;
                    let u0 = f * 2;
                    let u1 = (f + c) * 2;
                    if !is_war_hot(f) && self.rf_units[u0..u1].iter().all(|&b| !b) {
                        for u in u0..u1 {
                            self.rf_units[u] = true;
                        }
                        self.rr_full = (f + c) % win.max(1);
                        return Some(Reg::full(f as u16));
                    }
                }
            }
            // Pass 2: clean slot inside existing `peak_full_vec4` tier (zero occupancy cost!).
            let tier_limit = ((peak_full_vec4 + 1) * 4).min(limit);
            if tier_limit >= c {
                for f in 0..=(tier_limit - c) {
                    let u0 = f * 2;
                    let u1 = (f + c) * 2;
                    if !is_war_hot(f) && self.rf_units[u0..u1].iter().all(|&b| !b) {
                        for u in u0..u1 {
                            self.rf_units[u] = true;
                        }
                        return Some(Reg::full(f as u16));
                    }
                }
            }
        }
        self.alloc(file, comps, max_full_limit)
    }

    /// Tight lowest-first allocation (used for stage-output Collects to pack outputs
    /// densely into low dead holes without round-robin jumping to a higher vec4 tier).
    fn alloc_tight(&mut self, file: RegFile, comps: u8, max_full_limit: usize) -> Option<Reg> {
        let c = comps as usize;
        if file == RegFile::Full {
            let limit = max_full_limit.min(MAX_FULL_SCALARS - 2);
            if limit < c {
                return None;
            }
            for f in 0..=(limit - c) {
                let u0 = f * 2;
                let u1 = (f + c) * 2;
                if self.rf_units[u0..u1].iter().all(|&b| !b) {
                    for u in u0..u1 {
                        self.rf_units[u] = true;
                    }
                    return Some(Reg::full(f as u16));
                }
            }
            return None;
        }
        self.alloc(file, comps, max_full_limit)
    }

    /// Allocate `comps` contiguous registers from `file`, leaving `reserve_full`
    /// top full scalar slots free for ParCopy/legalize scratch if needed.
    fn alloc(&mut self, file: RegFile, comps: u8, max_full_limit: usize) -> Option<Reg> {
        let c = comps as usize;
        match file {
            RegFile::Full => {
                // Full scalar `f` uses half-units `[2*f .. 2*(f+c)]`.
                // Reserve the top 2 full scalars for cycle-breaking scratch.
                let limit = max_full_limit.min(MAX_FULL_SCALARS - 2);
                if limit < c {
                    return None;
                }
                if self.prefer_high_full {
                    let half_full_split = (MAX_HALF_SCALARS / 2).min(limit);
                    if limit >= half_full_split + c {
                        for f in half_full_split..=(limit - c) {
                            let u0 = f * 2;
                            let u1 = (f + c) * 2;
                            if self.rf_units[u0..u1].iter().all(|&b| !b) {
                                for u in u0..u1 {
                                    self.rf_units[u] = true;
                                }
                                return Some(Reg::full(f as u16));
                            }
                        }
                    }
                    // Fall back to low Full regs (highest-down) only if r24..r47 is full.
                    if half_full_split >= c {
                        for f in (0..=(half_full_split - c)).rev() {
                            let u0 = f * 2;
                            let u1 = (f + c) * 2;
                            if self.rf_units[u0..u1].iter().all(|&b| !b) {
                                for u in u0..u1 {
                                    self.rf_units[u] = true;
                                }
                                return Some(Reg::full(f as u16));
                            }
                        }
                    }
                    return None;
                }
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
                for f in 0..=(limit - c) {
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
                if limit < c {
                    return None;
                }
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
                for h in 0..=(limit - c) {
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
                // Reserve top shared scalar `r55.w` (slot 31) for ParCopy cycle-breaking scratch,
                // and skip any permanently pinned shared slots (CS `r48.x..r48.z` and preamble live-ins).
                let limit = MAX_SHARED_SCALARS - 1;
                if c <= limit {
                    for s in 0..=(limit - c) {
                        if (s..(s + c))
                            .all(|u| !self.shared_used[u] && !self.shared_pinned[u])
                        {
                            for u in s..(s + c) {
                                self.shared_used[u] = true;
                            }
                            return Some(Reg {
                                file,
                                idx: (48 * 4 + s) as u16,
                            });
                        }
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

/// Match `ir3_ra.c:calc_cs_barrier_reg_budget` + `ir3.c:ir3_get_waves_per_wg`:
/// when a compute shader executes a workgroup barrier (`bar.g`), ALL waves in
/// a workgroup MUST be concurrently resident in the SP register file, otherwise
/// the barrier deadlocks the GPU!
fn calc_cs_barrier_max_vec4(
    shader: &Shader,
    compiler: &ir3_compiler,
    options: &ir3_shader_options,
    v: &ir3_shader_variant,
) -> Option<u32> {
    if shader.stage != MESA_SHADER_COMPUTE {
        return None;
    }
    let has_bar = shader.has_barrier
        || shader
            .blocks
            .iter()
            .any(|b| b.instrs.iter().any(|i| matches!(i.op, Op::Bar { .. })));
    if !has_bar {
        return None;
    }

    let info = unsafe { &*compiler.info };
    let threadsize_base = info.threadsize_base.max(1);
    let wave_gran = info.wave_granularity.max(1) as u32;
    let double_ts =
        info.props.supports_double_threadsize && options.real_wavesize != IR3_SINGLE_ONLY;

    let threads_per_wg: u32 = if v.local_size_variable {
        compiler.max_variable_workgroup_size.max(1)
    } else {
        let lx = (v.local_size[0] as u32).max(1);
        let ly = (v.local_size[1] as u32).max(1);
        let lz = (v.local_size[2] as u32).max(1);
        lx.saturating_mul(ly).saturating_mul(lz)
    };

    let ts_mult = if double_ts { 2u32 } else { 1u32 };
    let threads_per_pair = threadsize_base
        .saturating_mul(ts_mult)
        .saturating_mul(wave_gran)
        .max(1);
    let wave_pairs_per_wg = threads_per_wg.div_ceil(threads_per_pair).max(1);

    let vec4_budget = compiler.reg_size_vec4 / (wave_pairs_per_wg * ts_mult);
    let max_vec4 = vec4_budget.clamp(1, (MAX_FULL_SCALARS / 4) as u32);
    Some(max_vec4)
}

pub fn allocate_regs(
    shader: &mut Shader,
    compiler: &ir3_compiler,
    options: &ir3_shader_options,
    v: &ir3_shader_variant,
) -> Result<(), String> {
    // Allow up to 48 passes so tight-budget shaders (e.g. 12-vec4 barrier CS on A830)
    // first retry high-full & tight non-coalesced allocation BEFORE spilling a single
    // byte to private memory, and when spilling is truly needed only evict the minimal
    // set of values instead of over-spilling!
    let max_passes = 48;
    let mut prefer_high_full = false;
    let mut allow_loop_coalesce = true;
    for spill_iter in 0..max_passes {
        match try_allocate_regs(
            shader,
            compiler,
            options,
            v,
            prefer_high_full,
            allow_loop_coalesce,
        ) {
            Ok(()) => return Ok(()),
            Err(RaError::RetryHighFull) if !prefer_high_full => {
                prefer_high_full = true;
            }
            Err(RaError::NeedSpill(_)) if allow_loop_coalesce => {
                // Retry once without loop/collect live-range stretching or RR padding
                // before touching private memory (`stp`/`ldp`) at all!
                allow_loop_coalesce = false;
            }
            Err(RaError::NeedSpill(victims)) if spill_iter + 1 < max_passes => {
                spill_ssa_values(shader, &victims);
            }
            Err(RaError::NeedSpill(_)) | Err(RaError::RetryHighFull) => {
                return Err(format!(
                    "register spill did not converge within {max_passes} passes"
                ));
            }
            Err(RaError::Fatal(msg)) => return Err(msg),
        }
    }
    Err("register allocation failed".to_string())
}

enum RaError {
    RetryHighFull,
    NeedSpill(Vec<u32>),
    Fatal(String),
}

fn spill_ssa_values(shader: &mut Shader, victims: &[u32]) {
    if victims.is_empty() {
        return;
    }

    // Detect cheap read-only `Op::Mov` victims (immediates, constants, and pinned CS
    // `workgroup_id` `r48.xyz`) that can be rematerialized before each use with ZERO
    // private memory (`pvtmem`) and ZERO `stp`/`ldp`!
    let is_remat_src = |src: Src| -> bool {
        match src {
            Src::ImmU(_) | Src::ImmI(_) | Src::Flut(_) | Src::Const(_) => true,
            Src::Reg(r)
                if shader.stage == MESA_SHADER_COMPUTE
                    && r.file == RegFile::SharedFull
                    && (192..=194).contains(&r.idx) =>
            {
                true
            }
            _ => false,
        }
    };
    let mut remat_map: HashMap<u32, (HwType, HwType, Src, u8, RegFile)> = HashMap::new();
    let victim_set: std::collections::HashSet<u32> = victims.iter().copied().collect();
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Dst::Ssa(SsaId(sid)) = ins.dst {
                if victim_set.contains(&sid) {
                    if let Op::Mov {
                        src_ty,
                        dst_ty,
                        src,
                        round,
                    } = &ins.op
                    {
                        if is_remat_src(*src) && shader.ssa[sid as usize].comps == 1 {
                            remat_map.insert(
                                sid,
                                (*src_ty, *dst_ty, *src, *round, shader.ssa[sid as usize].file),
                            );
                        }
                    }
                }
            }
        }
    }

    // Allocate aligned private-memory byte offsets only for non-rematerializable victims.
    let mut slot_map: HashMap<u32, (u32, RegFile, u8)> = HashMap::with_capacity(victims.len());
    for &sid in victims {
        if remat_map.contains_key(&sid) || slot_map.contains_key(&sid) {
            continue;
        }
        let info = shader.ssa[sid as usize];
        let elem_bytes: u32 = if info.file.is_half() { 2 } else { 4 };
        let total_bytes = elem_bytes * (info.comps as u32);
        let align = total_bytes.max(4);
        let off = shader.pvtmem_size.div_ceil(align) * align;
        shader.pvtmem_size = off + total_bytes;
        slot_map.insert(sid, (off, info.file, info.comps));
    }

    // When a multi-component vector SSA (`comps > 1`, e.g. `LdibB` vec4) is spilled,
    // redirect its `Op::Split` scalar children directly to the exact sub-slot inside
    // the parent's private-memory block and drop those `Op::Split` instructions.
    // Without this, `Op::Split` immediately reloads the entire 4-wide vector at its
    // definition site and Pass A re-aliases the split onto the reloaded vector,
    // causing infinite re-spilling of the same vector!
    let stage_out_set: std::collections::HashSet<u32> =
        shader.stage_outputs.iter().map(|o| o.ssa.0).collect();
    let mut dropped_splits: std::collections::HashSet<u32> = std::collections::HashSet::new();
    loop {
        let mut added = false;
        for b in &shader.blocks {
            for ins in &b.instrs {
                if let (
                    Dst::Ssa(SsaId(dst_id)),
                    Op::Split {
                        src: Src::Ssa(SsaId(vec_id)),
                        comp,
                    },
                ) = (ins.dst, &ins.op)
                {
                    if slot_map.contains_key(&dst_id)
                        || remat_map.contains_key(&dst_id)
                        || stage_out_set.contains(&dst_id)
                    {
                        continue;
                    }
                    if let Some(&(off, file, comps)) = slot_map.get(vec_id) {
                        let dinfo = shader.ssa[dst_id as usize];
                        if comps > 1
                            && matches!(file, RegFile::Full | RegFile::Half)
                            && dinfo.fixed_reg.is_none()
                            && dinfo.file == file
                            && dinfo.comps == 1
                            && *comp < comps
                        {
                            let elem_bytes: u32 = if file.is_half() { 2 } else { 4 };
                            slot_map.insert(dst_id, (off + (*comp as u32) * elem_bytes, file, 1));
                            dropped_splits.insert(dst_id);
                            added = true;
                        }
                    }
                }
            }
        }
        if !added {
            break;
        }
    }

    let split_wide_spills =
        shader.stage == MESA_SHADER_COMPUTE && shader.gpu_gen >= 6;

    let make_addr = |shader: &mut Shader,
                     out: &mut Vec<Instr>,
                     blk_zero: &mut Option<(SsaId, usize)>,
                     byte_off: u32|
     -> (SsaId, i32) {
        if byte_off <= 4095 {
            let cur_len = out.len();
            if let Some((z, last_len)) = *blk_zero {
                if cur_len.saturating_sub(last_len) <= 24 {
                    *blk_zero = Some((z, cur_len));
                    return (z, byte_off as i32);
                }
            }
            let z = shader.new_ssa(RegFile::Full, 1);
            out.push(Instr::new(
                Dst::Ssa(z),
                Op::Mov {
                    src_ty: HwType::U32,
                    dst_ty: HwType::U32,
                    src: Src::ImmU(0),
                    round: 0,
                },
            ));
            *blk_zero = Some((z, out.len()));
            (z, byte_off as i32)
        } else {
            let addr = shader.new_ssa(RegFile::Full, 1);
            out.push(Instr::new(
                Dst::Ssa(addr),
                Op::Mov {
                    src_ty: HwType::U32,
                    dst_ty: HwType::U32,
                    src: Src::ImmU(byte_off),
                    round: 0,
                },
            ));
            (addr, 0i32)
        }
    };

    let emit_spill_store = |shader: &mut Shader,
                            out: &mut Vec<Instr>,
                            blk_zero: &mut Option<(SsaId, usize)>,
                            off: u32,
                            file: RegFile,
                            comps: u8,
                            val_ssa: SsaId| {
        let ty = if file.is_half() { HwType::U16 } else { HwType::U32 };
        let elem_bytes: u32 = if file.is_half() { 2 } else { 4 };
        if comps > 1 && split_wide_spills {
            for c in 0..comps {
                let c_ssa = shader.new_ssa(file, 1);
                out.push(Instr::new(
                    Dst::Ssa(c_ssa),
                    Op::Split {
                        src: Src::Ssa(val_ssa),
                        comp: c,
                    },
                ));
                let (addr, disp) =
                    make_addr(shader, out, blk_zero, off + (c as u32) * elem_bytes);
                out.push(Instr::new(
                    Dst::None,
                    Op::Stp {
                        ty,
                        size: 1,
                        addr: Src::Ssa(addr),
                        data: Src::Ssa(c_ssa),
                        offset: disp,
                    },
                ));
            }
        } else {
            let (addr, disp) = make_addr(shader, out, blk_zero, off);
            out.push(Instr::new(
                Dst::None,
                Op::Stp {
                    ty,
                    size: comps,
                    addr: Src::Ssa(addr),
                    data: Src::Ssa(val_ssa),
                    offset: disp,
                },
            ));
        }
    };

    let emit_spill_load = |shader: &mut Shader,
                           out: &mut Vec<Instr>,
                           blk_zero: &mut Option<(SsaId, usize)>,
                           off: u32,
                           file: RegFile,
                           comps: u8,
                           dst_ssa: SsaId| {
        let ty = if file.is_half() { HwType::U16 } else { HwType::U32 };
        let elem_bytes: u32 = if file.is_half() { 2 } else { 4 };
        if comps > 1 && split_wide_spills {
            let mut parts: Vec<Src> = Vec::with_capacity(comps as usize);
            for c in 0..comps {
                let (addr, disp) =
                    make_addr(shader, out, blk_zero, off + (c as u32) * elem_bytes);
                let c_ssa = shader.new_ssa(file, 1);
                out.push(Instr::new(
                    Dst::Ssa(c_ssa),
                    Op::Ldp {
                        ty,
                        size: 1,
                        addr: Src::Ssa(addr),
                        offset: disp,
                    },
                ));
                parts.push(Src::Ssa(c_ssa));
            }
            out.push(Instr::with_comps(
                Dst::Ssa(dst_ssa),
                comps,
                Op::Collect { srcs: parts, ty },
            ));
        } else {
            let (addr, disp) = make_addr(shader, out, blk_zero, off);
            out.push(Instr::with_comps(
                Dst::Ssa(dst_ssa),
                comps,
                Op::Ldp {
                    ty,
                    size: comps,
                    addr: Src::Ssa(addr),
                    offset: disp,
                },
            ));
        }
    };

    // Identify spilled Phis eligible for Direct Phi Spilling: a Phi `P` in block `bi`
    // can be directly spilled (each predecessor stores its incoming value into `P`'s
    // spill slot before its terminator and the `Phi` is deleted) whenever no predecessor
    // has another successor where `P` is already live (true for ALL forward if/else and
    // if-without-else diamonds where every predecessor `pred_id < bi`!).
    let mut direct_phi_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    // Per-predecessor list of `(phi_off, file, comps, incoming_src)` to store before terminator.
    let mut pred_direct_stores: HashMap<u32, Vec<(u32, RegFile, u8, Src)>> = HashMap::new();
    for (bi, b) in shader.blocks.iter().enumerate() {
        for ins in &b.instrs {
            let Op::Phi(srcs) = &ins.op else { break };
            let Dst::Ssa(SsaId(pid)) = ins.dst else { continue };
            let Some(&(off, file, comps)) = slot_map.get(&pid) else { continue };
            // Safe when every predecessor either has sole successor `bi` OR is strictly
            // before `bi` (`pred_id < bi`, so `bi` does not dominate any other successor
            // of `pred_id` and `P` cannot be live there in valid SSA!).
            let can_direct = !srcs.is_empty()
                && srcs.iter().all(|&(BlockId(pred_id), _)| {
                    let p = pred_id as usize;
                    p != bi
                        && (p < bi
                            || (shader.blocks[p].succs.len() == 1
                                && shader.blocks[p].succs[0] == BlockId(bi as u32)))
                });
            if can_direct {
                direct_phi_ids.insert(pid);
                for &(BlockId(pred_id), s) in srcs {
                    pred_direct_stores
                        .entry(pred_id)
                        .or_default()
                        .push((off, file, comps, s));
                }
            }
        }
    }

    // Collect spilled Phi incoming uses (for NON-direct-spilled Phis) that need reloads
    // at predecessor block exits.
    let mut pred_phi_keys: Vec<(u32, u32)> = Vec::new();
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Op::Phi(srcs) = &ins.op {
                if let Dst::Ssa(SsaId(pid)) = ins.dst {
                    if direct_phi_ids.contains(&pid) {
                        continue;
                    }
                }
                for &(BlockId(pred_id), s) in srcs {
                    if let Src::Ssa(SsaId(sid)) = s {
                        if (slot_map.contains_key(&sid) || remat_map.contains_key(&sid))
                            && !pred_phi_keys.contains(&(pred_id, sid))
                        {
                            pred_phi_keys.push((pred_id, sid));
                        }
                    }
                }
            }
        }
    }
    let mut pred_phi_reloads: HashMap<(u32, u32), SsaId> = HashMap::new();
    for (pred_id, sid) in pred_phi_keys {
        let (file, comps) = if let Some(&(_, _, _, _, f)) = remat_map.get(&sid) {
            (f, 1u8)
        } else {
            let (_, f, c) = slot_map[&sid];
            (f, c)
        };
        let rel = shader.new_ssa(file, comps);
        pred_phi_reloads.insert((pred_id, sid), rel);
    }
    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            if let Op::Phi(srcs) = &mut ins.op {
                if let Dst::Ssa(SsaId(pid)) = ins.dst {
                    if direct_phi_ids.contains(&pid) {
                        continue;
                    }
                }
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
        let mut pending_phi_stores: Vec<(u32, SsaId, u32, RegFile, u8)> = Vec::new();
        let mut flushed_phi_stores = false;
        let mut blk_zero: Option<(SsaId, usize)> = None;
        // Short-window per-block CSE for scalar spill reloads (eliminates 8-10x
        // back-to-back reloads of the same slot in one basic block without
        // stretching live ranges across large blocks).
        let mut blk_reloads: Vec<(u32, SsaId, usize)> = Vec::new();

        for mut ins in old_instrs {
            let is_phi = matches!(ins.op, Op::Phi(_));
            if !is_phi && !flushed_phi_stores {
                flushed_phi_stores = true;
                for (orig_sid, tmp_def, off, file, comps) in pending_phi_stores.drain(..) {
                    emit_spill_store(
                        shader,
                        &mut new_instrs,
                        &mut blk_zero,
                        off,
                        file,
                        comps,
                        tmp_def,
                    );
                    if comps == 1 {
                        if blk_reloads.len() >= 2 {
                            blk_reloads.remove(0);
                        }
                        blk_reloads.push((orig_sid, tmp_def, new_instrs.len()));
                    }
                }
            }

            if is_phi {
                if let Dst::Ssa(SsaId(sid)) = ins.dst {
                    if direct_phi_ids.contains(&sid) {
                        // Direct-spilled Phi: values are stored by each predecessor.
                        continue;
                    }
                    if let Some(&(off, file, comps)) = slot_map.get(&sid) {
                        let tmp_def = shader.new_ssa(file, comps);
                        ins.dst = Dst::Ssa(tmp_def);
                        pending_phi_stores.push((sid, tmp_def, off, file, comps));
                    }
                }
                new_instrs.push(ins);
                continue;
            }

            // Drop original definitions of rematerialized immediate `Op::Mov`s and
            // `Op::Split`s whose scalar uses now reload directly from the parent spill slot.
            if let Dst::Ssa(SsaId(sid)) = ins.dst {
                if remat_map.contains_key(&sid) || dropped_splits.contains(&sid) {
                    continue;
                }
            }

            if matches!(ins.op, Op::Bar { .. }) {
                blk_zero = None;
                blk_reloads.clear();
            }

            // Reload/rematerialize any spilled SSA read by this instruction right before it.
            let cur_pos = new_instrs.len();
            blk_reloads.retain(|&(_, _, last_p)| cur_pos.saturating_sub(last_p) <= 16);
            let mut local_reloads: Vec<(u32, SsaId)> = Vec::new();
            ins.for_each_src_mut(|s| {
                if let Src::Ssa(SsaId(sid)) = *s {
                    if let Some(&(src_ty, dst_ty, imm_src, round, file)) = remat_map.get(&sid) {
                        if let Some(&(_, existing)) =
                            local_reloads.iter().find(|&&(k, _)| k == sid)
                        {
                            *s = Src::Ssa(existing);
                        } else {
                            let rel = shader.new_ssa(file, 1);
                            new_instrs.push(Instr::new(
                                Dst::Ssa(rel),
                                Op::Mov {
                                    src_ty,
                                    dst_ty,
                                    src: imm_src,
                                    round,
                                },
                            ));
                            local_reloads.push((sid, rel));
                            *s = Src::Ssa(rel);
                        }
                    } else if let Some(&(off, file, comps)) = slot_map.get(&sid) {
                        if let Some(&(_, existing)) =
                            local_reloads.iter().find(|&&(k, _)| k == sid)
                        {
                            *s = Src::Ssa(existing);
                        } else if comps == 1 {
                            if let Some(slot) = blk_reloads.iter_mut().find(|x| x.0 == sid) {
                                slot.2 = new_instrs.len();
                                let existing = slot.1;
                                local_reloads.push((sid, existing));
                                *s = Src::Ssa(existing);
                            } else {
                                let rel = shader.new_ssa(file, 1);
                                emit_spill_load(
                                    shader,
                                    &mut new_instrs,
                                    &mut blk_zero,
                                    off,
                                    file,
                                    1,
                                    rel,
                                );
                                local_reloads.push((sid, rel));
                                if blk_reloads.len() >= 2 {
                                    blk_reloads.remove(0);
                                }
                                blk_reloads.push((sid, rel, new_instrs.len()));
                                *s = Src::Ssa(rel);
                            }
                        } else {
                            let rel = shader.new_ssa(file, comps);
                            emit_spill_load(
                                shader,
                                &mut new_instrs,
                                &mut blk_zero,
                                off,
                                file,
                                comps,
                                rel,
                            );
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
                    Some((sid, tmp_def, off, file, comps))
                } else {
                    None
                }
            } else {
                None
            };

            new_instrs.push(ins);

            if let Some((orig_sid, tmp_def, off, file, comps)) = post_store {
                emit_spill_store(
                    shader,
                    &mut new_instrs,
                    &mut blk_zero,
                    off,
                    file,
                    comps,
                    tmp_def,
                );
                if comps == 1 {
                    if blk_reloads.len() >= 2 {
                        blk_reloads.remove(0);
                    }
                    blk_reloads.push((orig_sid, tmp_def, new_instrs.len()));
                }
            }
        }

        // Flush any remaining phi stores if the block had only phis.
        if !flushed_phi_stores {
            for (_, tmp_def, off, file, comps) in pending_phi_stores.drain(..) {
                emit_spill_store(
                    shader,
                    &mut new_instrs,
                    &mut blk_zero,
                    off,
                    file,
                    comps,
                    tmp_def,
                );
            }
        }

        // Insert any predecessor reloads (for normal Phis) and direct Phi stores
        // right before the block terminator. Read all spilled incoming values first
        // so simultaneous Phi swaps never clobber each other's slots!
        let mut exit_reloads: Vec<(u32, SsaId)> = Vec::new();
        for (&(pred_id, sid), &rel_ssa) in &pred_phi_reloads {
            if pred_id == bi as u32 {
                exit_reloads.push((sid, rel_ssa));
            }
        }
        let direct_stores = pred_direct_stores.remove(&(bi as u32)).unwrap_or_default();
        if !exit_reloads.is_empty() || !direct_stores.is_empty() {
            let term = if matches!(
                new_instrs.last().map(|i| &i.op),
                Some(Op::Jump { .. } | Op::Br { .. } | Op::Ball { .. } | Op::Bany { .. } | Op::End)
            ) {
                new_instrs.pop()
            } else {
                None
            };
            // Materialize all direct-store values before issuing any `Stp`.
            let mut mat_stores: Vec<(u32, RegFile, u8, SsaId)> =
                Vec::with_capacity(direct_stores.len());
            for (phi_off, file, comps, src) in direct_stores {
                let ty = if file.is_half() { HwType::U16 } else { HwType::U32 };
                let val_ssa = match src {
                    Src::Ssa(SsaId(sid)) => {
                        if let Some(&(src_ty, dst_ty, imm_src, round, rfile)) = remat_map.get(&sid) {
                            let tmp = shader.new_ssa(rfile, 1);
                            new_instrs.push(Instr::new(
                                Dst::Ssa(tmp),
                                Op::Mov {
                                    src_ty,
                                    dst_ty,
                                    src: imm_src,
                                    round,
                                },
                            ));
                            tmp
                        } else if let Some(&(s_off, s_file, s_comps)) = slot_map.get(&sid) {
                            let tmp = shader.new_ssa(s_file, s_comps);
                            emit_spill_load(
                                shader,
                                &mut new_instrs,
                                &mut blk_zero,
                                s_off,
                                s_file,
                                s_comps,
                                tmp,
                            );
                            tmp
                        } else {
                            SsaId(sid)
                        }
                    }
                    other => {
                        let tmp = shader.new_ssa(file, 1);
                        new_instrs.push(Instr::new(
                            Dst::Ssa(tmp),
                            Op::Mov {
                                src_ty: ty,
                                dst_ty: ty,
                                src: other,
                                round: 0,
                            },
                        ));
                        tmp
                    }
                };
                mat_stores.push((phi_off, file, comps, val_ssa));
            }
            for (phi_off, file, comps, val_ssa) in mat_stores {
                emit_spill_store(
                    shader,
                    &mut new_instrs,
                    &mut blk_zero,
                    phi_off,
                    file,
                    comps,
                    val_ssa,
                );
            }
            for (sid, rel_ssa) in exit_reloads {
                if let Some(&(src_ty, dst_ty, imm_src, round, _)) = remat_map.get(&sid) {
                    new_instrs.push(Instr::new(
                        Dst::Ssa(rel_ssa),
                        Op::Mov {
                            src_ty,
                            dst_ty,
                            src: imm_src,
                            round,
                        },
                    ));
                } else {
                    let (off, file, comps) = slot_map[&sid];
                    emit_spill_load(
                        shader,
                        &mut new_instrs,
                        &mut blk_zero,
                        off,
                        file,
                        comps,
                        rel_ssa,
                    );
                }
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
    v: &ir3_shader_variant,
    prefer_high_full: bool,
    allow_loop_coalesce: bool,
) -> Result<(), RaError> {
    let n_ssa = shader.ssa.len();
    let n_blk = shader.blocks.len();
    if n_ssa == 0 || n_blk == 0 {
        shader.max_full_reg = 0;
        shader.max_half_reg = -1;
        let supports_double = unsafe { (*compiler.info).props.supports_double_threadsize };
        shader.double_threadsize = shader.stage != MESA_SHADER_VERTEX
            && supports_double
            && options.real_wavesize != IR3_SINGLE_ONLY;
        shader.pvtmem_per_wave = shader.gpu_gen >= 6 && shader.stage == MESA_SHADER_COMPUTE;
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
                // Compute per-edge liveness independently so removing `succ`'s phi defs
                // never clobbers liveness contributed by a sibling successor!
                let mut edge_set = live_in[succ.0 as usize].clone();
                for ins in &shader.blocks[succ.0 as usize].instrs {
                    if matches!(ins.op, Op::Phi(_)) {
                        if let Dst::Ssa(SsaId(id)) = ins.dst {
                            edge_set.remove(id);
                        }
                    } else {
                        break;
                    }
                }
                if let Some(uses) = phi_edge_uses.get(&(bi as u32, succ.0)) {
                    for &u in uses {
                        edge_set.insert(u);
                    }
                }
                out_set.union_with(&edge_set);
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

    // Track genuine HW tied roots (e.g., `atomic.b.*`) separately from optional
    // loop-latch Phi coalescing so register spilling can always release Phi roots.
    let mut is_hw_tied_root = vec![false; n_ssa];
    for &t in &tied_to {
        if let Some(r) = t {
            is_hw_tied_root[r as usize] = true;
        }
    }

    // 2b2. Loop-Latch Phi Coalescing: coalesce a loop-carried scalar Phi `P` with
    //      its back-edge ALU update `B` (`P = mad.f32(..., P)`, `i = add.f(i, 1.0)`)
    //      when `P` is never read after `B` is defined, eliminating loop-latch `mov`s!
    if allow_loop_coalesce {
        let mut ssa_def_loc: Vec<Option<(usize, usize)>> = vec![None; n_ssa];
        let mut non_phi_uses: Vec<Vec<(usize, usize, bool)>> = vec![Vec::new(); n_ssa];
        let mut phi_inc_cnt: Vec<u32> = vec![0; n_ssa];
        for (bi, b) in shader.blocks.iter().enumerate() {
            for (ii, ins) in b.instrs.iter().enumerate() {
                if let Dst::Ssa(SsaId(id)) = ins.dst {
                    ssa_def_loc[id as usize] = Some((bi, ii));
                }
                if let Op::Phi(srcs) = &ins.op {
                    for &(_, s) in srcs {
                        if let Src::Ssa(SsaId(sid)) = s {
                            phi_inc_cnt[sid as usize] += 1;
                        }
                    }
                } else {
                    let is_async_r = ins.is_ss_producer()
                        || ins.is_sy_producer()
                        || matches!(
                            ins.op,
                            Op::Stg { .. } | Op::Stl { .. } | Op::Stp { .. } | Op::StibB { .. }
                        );
                    ins.for_each_src(|s| {
                        if let Src::Ssa(SsaId(sid)) = s {
                            non_phi_uses[sid as usize].push((bi, ii, is_async_r));
                        }
                    });
                }
            }
        }

        let mut tied_roots: Vec<bool> = vec![false; n_ssa];
        for &t in &tied_to {
            if let Some(r) = t {
                tied_roots[r as usize] = true;
            }
        }

        for (h, blk) in shader.blocks.iter().enumerate() {
            for ins in &blk.instrs {
                let Op::Phi(srcs) = &ins.op else { break };
                let Dst::Ssa(SsaId(p_id)) = ins.dst else { continue };
                let pinfo = shader.ssa[p_id as usize];
                if pinfo.comps != 1
                    || !matches!(
                        pinfo.file,
                        RegFile::Full | RegFile::Half | RegFile::SharedFull
                    )
                    || pinfo.fixed_reg.is_some()
                    || start_pt[p_id as usize] == u32::MAX
                    || tied_to[p_id as usize].is_some()
                    || tied_roots[p_id as usize]
                    || is_stage_output[p_id as usize]
                    || phi_inc_cnt[p_id as usize] != 0
                {
                    continue;
                }
                let back_edges: Vec<(usize, u32)> = srcs
                    .iter()
                    .filter_map(|&(BlockId(pred), s)| {
                        if (pred as usize) >= h {
                            if let Src::Ssa(SsaId(bid)) = s {
                                Some((pred as usize, bid))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    })
                    .collect();
                if back_edges.len() != 1 {
                    continue;
                }
                let (latch_blk, b_id) = back_edges[0];
                if b_id == p_id {
                    continue;
                }
                let binfo = shader.ssa[b_id as usize];
                if binfo.comps != 1
                    || binfo.file != pinfo.file
                    || binfo.fixed_reg.is_some()
                    || start_pt[b_id as usize] == u32::MAX
                    || tied_to[b_id as usize].is_some()
                    || tied_roots[b_id as usize]
                    || is_stage_output[b_id as usize]
                    || phi_inc_cnt[b_id as usize] != 1
                {
                    continue;
                }
                let Some((d_blk, d_idx)) = ssa_def_loc[b_id as usize] else {
                    continue;
                };
                if d_blk < h || d_blk > latch_blk {
                    continue;
                }
                let def_ins = &shader.blocks[d_blk].instrs[d_idx];
                if matches!(
                    def_ins.op,
                    Op::Phi(_)
                        | Op::Input { .. }
                        | Op::TexPrefetch { .. }
                        | Op::Split { .. }
                        | Op::Collect { .. }
                ) {
                    continue;
                }
                let mut def_reads_p = false;
                def_ins.for_each_src(|s| {
                    if s == Src::Ssa(SsaId(p_id)) {
                        def_reads_p = true;
                    }
                });
                let is_sync_alu = matches!(
                    def_ins.op,
                    Op::Cat2 { .. } | Op::Cat3 { .. } | Op::Mov { .. }
                );
                if def_reads_p && !is_sync_alu {
                    continue;
                }
                // Ensure no block in `d_blk..=latch_blk` branches back to any block in `(h+1)..=d_blk`.
                let mut has_inner_backedge = false;
                for bi in d_blk..=latch_blk {
                    for &succ in &shader.blocks[bi].succs {
                        let s = succ.0 as usize;
                        if s > h && s <= d_blk {
                            has_inner_backedge = true;
                            break;
                        }
                    }
                    if has_inner_backedge {
                        break;
                    }
                }
                if has_inner_backedge {
                    continue;
                }
                // Every use of `P` across the shader must occur in `h..=d_blk` at or before `d_idx`,
                // with no async reader of `P` in `d_blk` (to avoid creating a WAR `(ss)` stall!).
                let all_uses_safe = non_phi_uses[p_id as usize].iter().all(|&(ub, ui, u_async)| {
                    ub >= h
                        && ((ub < d_blk) || (ub == d_blk && ui <= d_idx))
                        && !(ub == d_blk && u_async)
                });
                if !all_uses_safe {
                    continue;
                }

                tied_to[b_id as usize] = Some(p_id);
                tied_roots[p_id as usize] = true;
                let bs = start_pt[b_id as usize];
                let be = end_pt[b_id as usize];
                extend(&mut start_pt, &mut end_pt, p_id, bs);
                extend(&mut start_pt, &mut end_pt, p_id, be);
                start_pt[b_id as usize] = u32::MAX;

                // Also coalesce single-use preheader/entry scalar ALU producer `E -> P`
                // so entering an inner loop emits ZERO setup `mov`s (e.g. `r3.w -> r4.y`)!
                let fwd_edges: Vec<u32> = srcs
                    .iter()
                    .filter_map(|&(BlockId(pred), s)| {
                        if (pred as usize) < h {
                            if let Src::Ssa(SsaId(eid)) = s {
                                Some(eid)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    })
                    .collect();
                if fwd_edges.len() == 1 {
                    let e_id = fwd_edges[0];
                    if e_id != p_id
                        && e_id != b_id
                        && shader.ssa[e_id as usize].comps == 1
                        && shader.ssa[e_id as usize].file == pinfo.file
                        && shader.ssa[e_id as usize].fixed_reg.is_none()
                        && start_pt[e_id as usize] != u32::MAX
                        && tied_to[e_id as usize].is_none()
                        && !tied_roots[e_id as usize]
                        && !is_stage_output[e_id as usize]
                        && phi_inc_cnt[e_id as usize] == 1
                        && non_phi_uses[e_id as usize].is_empty()
                    {
                        if let Some((e_blk, e_idx)) = ssa_def_loc[e_id as usize] {
                            let e_ins = &shader.blocks[e_blk].instrs[e_idx];
                            // Only coalesce immediate-preheader defs so we never stretch a
                            // local loop Phi live range all the way back to bb0 across
                            // unrelated loops (which blows up register pressure in multi-loop shaders!).
                            if e_blk + 1 == h
                                && matches!(
                                    e_ins.op,
                                    Op::Cat2 { .. } | Op::Cat3 { .. } | Op::Mov { .. }
                                )
                            {
                                tied_to[e_id as usize] = Some(p_id);
                                let es = start_pt[e_id as usize];
                                let ee = end_pt[e_id as usize];
                                extend(&mut start_pt, &mut end_pt, p_id, es);
                                extend(&mut start_pt, &mut end_pt, p_id, ee);
                                start_pt[e_id as usize] = u32::MAX;
                            }
                        }
                    }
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

    // Count stage-output `Op::Collect`s in single-block VS so high-output VS
    // shaders (e.g. >= 4 varyings + pos) pack all outputs tightly via a unified
    // terminal ParCopy into the lowest occupancy tier (e.g. 6 full = 32 max_waves)!
    let mut vs_output_collect_cnt = 0usize;
    if shader.stage == MESA_SHADER_VERTEX && shader.blocks.len() == 1 {
        for ins in &shader.blocks[0].instrs {
            if matches!(ins.op, Op::Collect { .. }) {
                if let Dst::Ssa(SsaId(cid)) = ins.dst {
                    if is_stage_output[cid as usize] {
                        vs_output_collect_cnt += 1;
                    }
                }
            }
        }
    }

    let mut is_collect_coalesced = vec![false; n_ssa];
    if allow_loop_coalesce {
        for (bi, b) in shader.blocks.iter().enumerate() {
            for ins in &b.instrs {
                let Dst::Ssa(SsaId(cid)) = ins.dst else { continue };
                if start_pt[cid as usize] == u32::MAX
                    || shader.ssa[cid as usize].fixed_reg.is_some()
                    || is_tied_root[cid as usize]
                    || tied_to[cid as usize].is_some()
                    || split_aliased_parent[cid as usize]
                    || (vs_output_collect_cnt >= 4 && is_stage_output[cid as usize])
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

                if ok && is_stage_output[cid as usize] && start_pt[cid as usize].saturating_sub(min_start) > 16 {
                    ok = false;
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
    }

    // Track non-coalesced `Op::Collect` SSAs (lowered via cycle-safe `lower_par_copy`
    // at `iv.start`, so dying input/source regs with `end == iv.start` can be reused!).
    let mut is_parcopy_collect = vec![false; n_ssa];
    for b in &shader.blocks {
        for ins in &b.instrs {
            if matches!(ins.op, Op::Collect { .. }) {
                if let Dst::Ssa(SsaId(cid)) = ins.dst {
                    if !is_collect_coalesced[cid as usize] {
                        is_parcopy_collect[cid as usize] = true;
                    }
                }
            }
        }
    }

    // Unified Terminal Stage-Output Collect Tail (single-block VS):
    // When multiple non-coalesced `stage_output` `Op::Collect`s sit contiguously
    // right before `Op::End` and don't read each other, treat the entire tail as
    // ONE joint parallel copy at `tail_start_pt` so ALL dying output sources expire
    // together and all VS outputs pack densely into the lowest occupancy tier!
    let mut terminal_collect_tail: Option<(usize, usize)> = None; // (tail_start_idx, end_idx) in block 0
    if shader.stage == MESA_SHADER_VERTEX && shader.blocks.len() == 1 {
        let instrs0 = &shader.blocks[0].instrs;
        let end_idx = instrs0
            .iter()
            .rposition(|i| matches!(i.op, Op::End))
            .unwrap_or(instrs0.len());
        let mut tail_start = end_idx;
        let mut tail_ssas: Vec<u32> = Vec::new();
        while tail_start > 0 {
            let ins = &instrs0[tail_start - 1];
            if let (Dst::Ssa(SsaId(cid)), Op::Collect { .. }) = (ins.dst, &ins.op) {
                if is_stage_output[cid as usize]
                    && is_parcopy_collect[cid as usize]
                    && start_pt[cid as usize] != u32::MAX
                    && shader.ssa[cid as usize].fixed_reg.is_none()
                {
                    tail_ssas.push(cid);
                    tail_start -= 1;
                    continue;
                }
            }
            break;
        }
        if tail_ssas.len() >= 2 {
            // Verify no instruction in the tail reads an SSA defined in the tail.
            let self_ref = instrs0[tail_start..end_idx].iter().any(|ins| {
                let mut hit = false;
                ins.for_each_src(|s| {
                    if let Src::Ssa(SsaId(sid)) = s {
                        if tail_ssas.contains(&sid) {
                            hit = true;
                        }
                    }
                });
                hit
            });
            if !self_ref {
                let tail_pt = blk_start[0] + tail_start as u32;
                let end_pt_limit = blk_start[0] + end_idx as u32;
                for &cid in &tail_ssas {
                    start_pt[cid as usize] = tail_pt;
                }
                for id in 0..n_ssa {
                    if start_pt[id] != u32::MAX && start_pt[id] < tail_pt {
                        if end_pt[id] > tail_pt && end_pt[id] < end_pt_limit {
                            end_pt[id] = tail_pt;
                        }
                        for c in 0..4 {
                            if comp_end[id][c] > tail_pt && comp_end[id][c] < end_pt_limit {
                                comp_end[id][c] = tail_pt;
                            }
                        }
                    }
                }
                terminal_collect_tail = Some((tail_start, end_idx));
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
    let cs_barrier_max_vec4 = calc_cs_barrier_max_vec4(shader, compiler, options, v);
    let mut ra_full_limit = if crate::config().spill_test {
        10usize // Force real ldp/stp spilling even on tiny shaders for silicon verification!
    } else if options.real_wavesize == IR3_DOUBLE_ONLY && shader.stage != MESA_SHADER_VERTEX {
        24 * 4 // Cap to 24 full vec4s so Wave128 (`double_threadsize`) is guaranteed!
    } else {
        MAX_FULL_SCALARS
    };
    if let Some(max_vec4) = cs_barrier_max_vec4 {
        ra_full_limit = ra_full_limit.min((max_vec4 as usize) * 4);
    }
    // Always reserve the top 2 full scalars within `ra_full_limit` for ParCopy cycle-breaking
    // scratch so cycle lowering NEVER pushes `max_full_reg` past a hard wave/barrier budget!
    let ra_alloc_limit = ra_full_limit.saturating_sub(2).max(1);
    // Keep RR window inside the max-occupancy free tier (`free_vec4s * 4`, e.g.
    // 24 scalars = 6 vec4s = 32 max_waves = 2 WG/SP on A830) even for barrier CS
    // so independent loop calculations interleave without WAR `(nop3)` chains!
    // Drop RR window to 0 only when retrying tightly (`!allow_loop_coalesce`).
    let rr_window = if crate::config().spill_test || !allow_loop_coalesce {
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
        (free_vec4s * 4).min(ra_alloc_limit)
    };

    // Precompute loop-depth & conditional-guard weighted use counts per SSA so
    // spill victim selection ALWAYS spills cold guarded values (e.g. `view_mat`
    // used once inside `if (local_id == 0)`) instead of hot unconditional loop
    // counters (`lod`, `tile_co`)!
    let mut blk_loop_depth = vec![0u32; n_blk];
    let mut blk_cond_depth = vec![0u32; n_blk];
    for (bi, b) in shader.blocks.iter().enumerate() {
        for &succ in &b.succs {
            let s = succ.0 as usize;
            if s <= bi {
                for k in s..=bi {
                    blk_loop_depth[k] += 1;
                }
            }
        }
        if let Some(last) = b.instrs.last() {
            if let Op::Br { target, .. } | Op::Ball { target, .. } | Op::Bany { target, .. } =
                last.op
            {
                let t = target.0 as usize;
                if t > bi + 1 && t <= n_blk {
                    for k in (bi + 1)..t {
                        blk_cond_depth[k] += 1;
                    }
                }
            }
        }
    }
    let mut weighted_uses = vec![0u64; n_ssa];
    for (bi, b) in shader.blocks.iter().enumerate() {
        let base: u64 = 64u64 << (blk_loop_depth[bi].min(3) * 3);
        let w: u64 = (base >> (blk_cond_depth[bi].min(4) * 2)).max(1);
        for ins in &b.instrs {
            if matches!(ins.op, Op::Split { .. }) {
                continue;
            }
            ins.for_each_src(|s| {
                if let Src::Ssa(SsaId(mut sid)) = s {
                    if let Some((parent, _)) = vec_alias[sid as usize] {
                        weighted_uses[parent as usize] =
                            weighted_uses[parent as usize].saturating_add(w);
                    }
                    while let Some(r) = tied_to[sid as usize] {
                        sid = r;
                    }
                    weighted_uses[sid as usize] = weighted_uses[sid as usize].saturating_add(w);
                }
            });
        }
    }
    let mut pools = RegPools::new(rr_window, prefer_high_full);
    // Permanently reserve hardware CS `r48.x..r48.z` (`SYSTEM_VALUE_WORKGROUP_ID`)
    // and every physical shared GPR already live-in from `preamble.rs` / `from_nir.rs`.
    if shader.stage == MESA_SHADER_COMPUTE {
        pools.pin_shared(Reg::shared_full(48 * 4), 3);
    }
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Dst::Reg(r) = ins.dst {
                if r.file.is_shared() {
                    pools.pin_shared(r, ins.dst_comps.max(1));
                }
            }
            ins.for_each_src(|s| {
                if let Src::Reg(r) = s {
                    if r.file.is_shared() {
                        pools.pin_shared(r, 1);
                    }
                }
            });
        }
    }
    let mut active: Vec<(u32, u32, Reg, u8, bool)> = Vec::new(); // (end, ssa, reg, comps, fixed)
    let mut assign: Vec<Option<Reg>> = vec![None; n_ssa];

    // Classify scalar ALU ops by `(block, op_key)` and record their SSA inputs so
    // consecutive independent sibling RGB/RGBA operations get contiguous registers
    // (for `(rpt1..rpt3)` packing) without letting RAW-dependent reduction chains
    // climb monotonically into higher registers!
    let mut alu_op_key: Vec<u16> = vec![0; n_ssa];
    let mut is_cat4_def: Vec<bool> = vec![false; n_ssa];
    let mut def_src_ssas: Vec<[u32; 3]> = vec![[u32::MAX; 3]; n_ssa];
    for b in &shader.blocks {
        for ins in &b.instrs {
            let Dst::Ssa(SsaId(id)) = ins.dst else { continue };
            if matches!(ins.op, Op::Cat4 { .. }) {
                is_cat4_def[id as usize] = true;
            }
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

    let mut is_remat_imm = vec![false; n_ssa];
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let (Dst::Ssa(SsaId(id)), Op::Mov { src, .. }) = (ins.dst, &ins.op) {
                let remat_ok = match *src {
                    Src::ImmU(_) | Src::ImmI(_) | Src::Flut(_) | Src::Const(_) => true,
                    Src::Reg(r)
                        if shader.stage == MESA_SHADER_COMPUTE
                            && r.file == RegFile::SharedFull
                            && (192..=194).contains(&r.idx) =>
                    {
                        true
                    }
                    _ => false,
                };
                if remat_ok && shader.ssa[id as usize].comps == 1 {
                    is_remat_imm[id as usize] = true;
                }
            }
        }
    }

    let mut spill_victims: Vec<u32> = Vec::new();
    // `(blk, op_key, last_reg, run_len, group_ssas)` capped at 4 and broken on RAW!
    let mut prev_alu: Option<(Option<usize>, u16, Reg, usize, [u32; 4])> = None;
    let mut peak_full_vec4: usize = 0;

    // Track the latest global instruction point at which an asynchronous op
    // (Cat4 SFU, Cat5 tex, global/local/private/image store/load) reads each SSA,
    // mapped onto physical full registers during allocation to eliminate intra-block
    // `(ss)` WAR stalls (e.g., `rcp r5.y, r4.w` followed by `sin r4.w, r3.w`)!
    let mut ssa_async_read_pt = vec![0u32; n_ssa];
    let mut has_cat5 = false;
    for (bi, b) in shader.blocks.iter().enumerate() {
        let bs = blk_start[bi];
        for (ii, ins) in b.instrs.iter().enumerate() {
            if matches!(ins.op, Op::Cat5 { .. }) {
                has_cat5 = true;
            }
            let is_async = ins.is_ss_producer()
                || ins.is_sy_producer()
                || matches!(
                    ins.op,
                    Op::Stg { .. } | Op::Stl { .. } | Op::Stp { .. } | Op::StibB { .. }
                );
            if is_async {
                let p = bs + ii as u32;
                ins.for_each_src(|s| {
                    if let Src::Ssa(SsaId(mut sid)) = s {
                        while let Some(r) = tied_to[sid as usize] {
                            sid = r;
                        }
                        if p > ssa_async_read_pt[sid as usize] {
                            ssa_async_read_pt[sid as usize] = p;
                        }
                    }
                });
            }
        }
    }
    let mut reg_async_read_pt = [0u32; MAX_FULL_SCALARS];

    for (iv_idx, iv) in intervals.iter().enumerate() {
        let op_k = alu_op_key[iv.ssa as usize];
        let blk_k = def_blk[iv.ssa as usize];
        // Pure scalar Cat2/Cat3 instructions read inputs before writing dst, so a
        // same-file single-scalar operand dying right at `iv.start` (`end == iv.start`)
        // can be safely reused in-place (`add.f r3.x, (last)r3.x, (last)r4.w`)!
        // Non-coalesced `Op::Collect` lowers via cycle-safe `lower_par_copy` at `iv.start`,
        // so ANY interval (even a fixed vertex input!) dying at `end == iv.start` can be
        // safely reused for the output vector (prevents double-allocating VS outputs!).
        let allow_inplace = iv.fixed.is_none()
            && iv.comps == 1
            && (1..400).contains(&op_k)
            && matches!(iv.file, RegFile::Full | RegFile::Half);
        let allow_collect_inplace = iv.fixed.is_none() && is_parcopy_collect[iv.ssa as usize];

        // Expire finished intervals (`end < iv.start`, or `end <= iv.start` for in-place ALU / Collect).
        let mut i = 0;
        while i < active.len() {
            let expired = active[i].0 < iv.start
                || (allow_collect_inplace && active[i].0 == iv.start)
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
                    let next_r = pr.offset(1);
                    // Never cross into a higher full vec4 occupancy tier (>= 6 vec4s)
                    // purely for a `(rptN)` hint — wave occupancy beats saving 1 ALU word!
                    let crosses_tier = next_r.file == RegFile::Full
                        && ((next_r.idx as usize) >> 2) > peak_full_vec4
                        && peak_full_vec4 >= 5;
                    let war_hot = has_cat5
                        && next_r.file == RegFile::Full
                        && (next_r.idx as usize) < MAX_FULL_SCALARS
                        && reg_async_read_pt[next_r.idx as usize] > 0
                        && iv.start <= reg_async_read_pt[next_r.idx as usize] + 10;
                    if !crosses_tier && !war_hot {
                        if let Some(hr) = pools.try_alloc_at(next_r, ra_alloc_limit) {
                            hint_alloc = Some(hr);
                            let mut ng = pgroup;
                            ng[plen] = iv.ssa;
                            continued_group = Some((plen + 1, ng));
                        }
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
                            ra_alloc_limit
                        } else {
                            (ra_alloc_limit * 2).min(MAX_HALF_SCALARS)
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
                                if let Some(hr) = pools.try_alloc_at(base_r, ra_alloc_limit) {
                                    hint_alloc = Some(hr);
                                    break;
                                }
                            }
                        }
                    }
                    if hint_alloc.is_none() {
                        if let Some(start_r) =
                            pools.find_free_run_start(iv.file, run, ra_alloc_limit)
                        {
                            let end_v4 = ((start_r.idx as usize) + run - 1) >> 2;
                            let crosses_tier = start_r.file == RegFile::Full
                                && end_v4 > peak_full_vec4
                                && peak_full_vec4 >= 5;
                            if !crosses_tier {
                                hint_alloc = pools.try_alloc_at(start_r, ra_alloc_limit);
                            }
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
        } else if let Some(r) = if allow_collect_inplace && is_stage_output[iv.ssa as usize] {
            // Pack multi-component stage-output Collects tightly from r0.x upward so
            // all VS outputs fit inside the lowest occupancy tier (e.g. 6 full = 32 waves!).
            pools.alloc_tight(iv.file, iv.comps, ra_alloc_limit)
        } else if is_cat4_def[iv.ssa as usize]
            || (iv.comps == 1
                && (1..400).contains(&op_k)
                && reg_async_read_pt
                    .iter()
                    .any(|&p| {
                        let win = if has_cat5 { 10 } else { 4 };
                        p > 0 && iv.start <= p + win && iv.start >= p
                    }))
        {
            pools.alloc_avoid_war(
                iv.file,
                iv.comps,
                ra_alloc_limit,
                &reg_async_read_pt,
                iv.start,
                peak_full_vec4,
            )
        } else {
            pools.alloc(iv.file, iv.comps, ra_alloc_limit)
        } {
            r
        } else {
            // Register pressure exceeded: if Half ran out of r0..r23 while Full regs
            // are occupying r0..r23, retry once with Full preferring r24..r47 before spilling!
            if iv.file == RegFile::Half
                && !prefer_high_full
                && !crate::config().spill_test
                && ra_alloc_limit > MAX_HALF_SCALARS / 2
            {
                return Err(RaError::RetryHighFull);
            }
            // Choose best spill victims (furthest end) among active GPR intervals
            // that actually overlap the needed register file region, evicting until
            // `iv` fits so all excess pressure across the shader is collected in 1 pass!
            if matches!(iv.file, RegFile::Full | RegFile::Half) {
                let half_limit = MAX_HALF_SCALARS.min(ra_alloc_limit * 2);
                let overlaps_target = |r: Reg| -> bool {
                    match iv.file {
                        RegFile::Half => match r.file {
                            RegFile::Half => (r.idx as usize) < half_limit,
                            RegFile::Full => (r.idx as usize) * 2 < half_limit,
                            _ => false,
                        },
                        RegFile::Full => matches!(r.file, RegFile::Full | RegFile::Half),
                        _ => false,
                    }
                };
                let mut allocated: Option<Reg> = None;
                for _ in 0..32 {
                    let best = active
                        .iter()
                        .enumerate()
                        .filter(|&(_, &(_, sid, r, _, fixed))| {
                            !fixed
                                && !is_hw_tied_root[sid as usize]
                                && !is_stage_output[sid as usize]
                                && !is_tex_prefetch[sid as usize]
                                && overlaps_target(r)
                                && !spill_victims.contains(&sid)
                        })
                        .max_by_key(|&(_, &(end, sid, _, comps, _))| {
                            let len = end_pt[sid as usize].saturating_sub(start_pt[sid as usize]);
                            // Prefer rematerializable immediate `Mov`s FIRST (zero pvtmem cost!),
                            // then non-tied values ranked by `(live_len * comps) / weighted_uses`
                            // so cold guarded vectors (e.g. `view_mat` inside `if(local_id==0)`)
                            // spill BEFORE hot unconditional loop variables (`lod`, `tile_co`)!
                            let tier: u8 = if is_remat_imm[sid as usize] && len > 2 {
                                4
                            } else if !is_tied_root[sid as usize]
                                && !is_collect_coalesced[sid as usize]
                                && len > 3
                            {
                                3
                            } else if !is_tied_root[sid as usize] && len > 2 {
                                2
                            } else if len > 2 {
                                1
                            } else {
                                0
                            };
                            let w_use = weighted_uses[sid as usize].max(1);
                            let benefit: u64 = ((len as u64) * (comps.max(1) as u64) * 65536) / w_use;
                            (tier, benefit, end)
                        });
                    let Some((ai, &(_, victim_ssa, vreg, vcomps, _))) = best else {
                        break;
                    };
                    spill_victims.push(victim_ssa);
                    if split_aliased_parent[victim_ssa as usize] {
                        let mut k = 0;
                        while k < active.len() {
                            if active[k].1 == victim_ssa {
                                let (_, _, lr, lc, _) = active.swap_remove(k);
                                pools.mark(lr, lc, false);
                            } else {
                                k += 1;
                            }
                        }
                    } else {
                        active.swap_remove(ai);
                        pools.mark(vreg, vcomps, false);
                    }
                    if allocated.is_none() {
                        allocated = pools.alloc(iv.file, iv.comps, ra_alloc_limit);
                    }
                    // Stop evicting the instant the needed interval fits so we NEVER
                    // over-spill healthy live values to private memory (`stp`/`ldp`)!
                    if allocated.is_some() {
                        break;
                    }
                }
                if let Some(r2) = allocated {
                    r2
                } else if !spill_victims.is_empty() {
                    return Err(RaError::NeedSpill(spill_victims));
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
        if reg.file == RegFile::Full {
            let top_v4 = ((reg.idx as usize) + (iv.comps as usize).saturating_sub(1)) >> 2;
            if top_v4 > peak_full_vec4 {
                peak_full_vec4 = top_v4;
            }
            let arp = ssa_async_read_pt[iv.ssa as usize];
            if arp > 0 {
                for c in 0..(iv.comps as usize) {
                    let f = reg.idx as usize + c;
                    if f < MAX_FULL_SCALARS && arp > reg_async_read_pt[f] {
                        reg_async_read_pt[f] = arp;
                    }
                }
            }
        }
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
        // If any spilled victim feeds a Phi across a non-critical merge jump, also
        // spill that Phi so Direct Phi Spilling eliminates the long if/else-diamond
        // live range in 1 single pass instead of re-spilling `pred_phi_reloads`!
        let mut extra_phis: Vec<u32> = Vec::new();
        for (bi, b) in shader.blocks.iter().enumerate() {
            for ins in &b.instrs {
                let Op::Phi(srcs) = &ins.op else { break };
                let Dst::Ssa(SsaId(pid)) = ins.dst else { continue };
                if spill_victims.contains(&pid) || extra_phis.contains(&pid) {
                    continue;
                }
                let pinfo = shader.ssa[pid as usize];
                if !matches!(pinfo.file, RegFile::Full | RegFile::Half)
                    || pinfo.fixed_reg.is_some()
                    || is_stage_output[pid as usize]
                    || is_hw_tied_root[pid as usize]
                {
                    continue;
                }
                let feeds_victim = srcs.iter().any(|&(_, s)| {
                    matches!(s, Src::Ssa(SsaId(sid)) if spill_victims.contains(&sid))
                });
                let can_direct = !srcs.is_empty()
                    && srcs.iter().all(|&(BlockId(pred_id), _)| {
                        let p = pred_id as usize;
                        p != bi
                            && (p < bi
                                || (shader.blocks[p].succs.len() == 1
                                    && shader.blocks[p].succs[0] == BlockId(bi as u32)))
                    });
                if feeds_victim && can_direct {
                    extra_phis.push(pid);
                }
            }
        }
        spill_victims.extend(extra_phis);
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
    for (slot, &pinned) in pools.shared_pinned.iter().enumerate() {
        if pinned {
            record_reg(Reg::shared_full((48 * 4 + slot) as u16), 1);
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

    // Scratch full register base for ParCopy cycle breaking (only allocated if a real cycle occurs).
    // Pick the lowest free full scalar strictly above `max_full_scalar` (and above half RF),
    // clamped to `ra_alloc_limit` (`ra_full_limit - 2`) so at least TWO distinct scratch scalars
    // remain available strictly inside `0..ra_full_limit`!
    let min_free_full = ((max_full_scalar + 1).max((max_half_scalar + 2) / 2)).max(0) as usize;
    let scratch_full = Reg::full(min_free_full.min(ra_alloc_limit) as u16);

    // 5. Rewrite every instruction's SSA defs/uses to physical registers, lower
    //    `Collect`, `Split`, `Copy`, and emit lowered `ParCopy`s at block exits.
    let mut collected_prefetches: Vec<TexPrefetchDesc> = Vec::new();
    for (bi, b) in shader.blocks.iter_mut().enumerate() {
        let old_instrs = std::mem::take(&mut b.instrs);
        let mut new_instrs = Vec::with_capacity(old_instrs.len() + 8);
        let mut joint_tail_pairs: Vec<(Reg, Src, HwType)> = Vec::new();
        let tail_range = if bi == 0 { terminal_collect_tail } else { None };

        let collect_live_out_regs = || -> Vec<Reg> {
            let mut out_regs = Vec::new();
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
                for c in 0..comps {
                    out_regs.push(r.offset(c));
                }
            }
            out_regs
        };

        for (ii, mut ins) in old_instrs.into_iter().enumerate() {
            if let Some((_, te)) = tail_range {
                if ii == te && !joint_tail_pairs.is_empty() {
                    let pairs = std::mem::take(&mut joint_tail_pairs);
                    let live_out = collect_live_out_regs();
                    let tier_end =
                        (((max_full_scalar.max(0) as usize) | 3) + 1).min(ra_full_limit);
                    let (max_used_full, used_sh) = lower_par_copy_with_pool(
                        &mut new_instrs,
                        pairs,
                        scratch_full,
                        ra_full_limit,
                        Some((&live_out, tier_end)),
                    );
                    if let Some(m) = max_used_full {
                        max_full_scalar = max_full_scalar.max(m as i32);
                    }
                    if used_sh {
                        max_shared_scalar =
                            max_shared_scalar.max((48 * 4 + MAX_SHARED_SCALARS - 1) as i32);
                    }
                }
            }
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
                        let in_tail = matches!(tail_range, Some((ts, te)) if ii >= ts && ii < te);
                        if in_tail {
                            for (i, s) in srcs.into_iter().enumerate() {
                                let d = dr.offset(i as u16);
                                if s != Src::Reg(d) {
                                    joint_tail_pairs.push((d, s, ty));
                                }
                            }
                        } else {
                            let mut pairs = Vec::with_capacity(srcs.len());
                            for (i, s) in srcs.into_iter().enumerate() {
                                let d = dr.offset(i as u16);
                                if s != Src::Reg(d) {
                                    pairs.push((d, s, ty));
                                }
                            }
                            if !pairs.is_empty() {
                                let (max_used_full, used_sh) = lower_par_copy(
                                    &mut new_instrs,
                                    pairs,
                                    scratch_full,
                                    ra_full_limit,
                                );
                                if let Some(m) = max_used_full {
                                    max_full_scalar = max_full_scalar.max(m as i32);
                                }
                                if used_sh {
                                    max_shared_scalar = max_shared_scalar
                                        .max((48 * 4 + MAX_SHARED_SCALARS - 1) as i32);
                                }
                            }
                        }
                    }
                }
                _ => new_instrs.push(ins),
            }
        }
        if !joint_tail_pairs.is_empty() {
            let live_out = collect_live_out_regs();
            let tier_end = (((max_full_scalar.max(0) as usize) | 3) + 1).min(ra_full_limit);
            let (max_used_full, used_sh) = lower_par_copy_with_pool(
                &mut new_instrs,
                joint_tail_pairs,
                scratch_full,
                ra_full_limit,
                Some((&live_out, tier_end)),
            );
            if let Some(m) = max_used_full {
                max_full_scalar = max_full_scalar.max(m as i32);
            }
            if used_sh {
                max_shared_scalar =
                    max_shared_scalar.max((48 * 4 + MAX_SHARED_SCALARS - 1) as i32);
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
            // Reuse any dead register within the current occupancy vec4 tier
            // before bumping `max_full_scalar` across a wave-pair cliff!
            let mut edge_live = collect_live_out_regs();
            for sid in live_out[bi].iter() {
                let sidx = sid as usize;
                if let Some(r) = assign[sidx] {
                    let comps = shader.ssa[sidx].comps.max(1) as u16;
                    for c in 0..comps {
                        edge_live.push(r.offset(c));
                    }
                }
            }
            let tier_end = (((max_full_scalar.max(0) as usize) | 3) + 1).min(ra_full_limit);
            let (max_used_full, used_sh) = lower_par_copy_with_pool(
                &mut new_instrs,
                copies,
                scratch_full,
                ra_full_limit,
                Some((&edge_live, tier_end)),
            );
            if let Some(m) = max_used_full {
                max_full_scalar = max_full_scalar.max(m as i32);
            }
            if used_sh {
                max_shared_scalar =
                    max_shared_scalar.max((48 * 4 + MAX_SHARED_SCALARS - 1) as i32);
            }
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

    // Match `ir3_shader.c:244` & `ir3.c:474`: per-wave pvtmem layout is ONLY valid
    // when there are NO multi-dword `ldp`/`stp` instructions (which straddle double-words
    // under per-wave layout), and is used by default on Gen6+ compute shaders.
    let mut has_multi_dword_ldp_stp = false;
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Op::Ldp { size, .. } | Op::Stp { size, .. } = ins.op {
                if size > 1 {
                    has_multi_dword_ldp_stp = true;
                }
            }
        }
    }
    shader.pvtmem_per_wave =
        shader.gpu_gen >= 6 && !has_multi_dword_ldp_stp && shader.stage == MESA_SHADER_COMPUTE;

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

    if let Some(max_vec4) = cs_barrier_max_vec4 {
        let used_vec4 = (merged_full_vec4 + 1).max(0) as u32;
        if used_vec4 > max_vec4 {
            return Err(RaError::Fatal(format!(
                "cs barrier reg budget exceeded: used {} vec4s > max {} vec4s",
                used_vec4, max_vec4
            )));
        }
    }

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
/// Returns `(max_used_full_scratch, used_shared_scratch)`.
fn lower_par_copy(
    out: &mut Vec<Instr>,
    pending_in: Vec<(Reg, Src, HwType)>,
    scratch: Reg,
    full_scratch_end: usize,
) -> (Option<u16>, bool) {
    lower_par_copy_with_pool(out, pending_in, scratch, full_scratch_end, None)
}

fn lower_par_copy_with_pool(
    out: &mut Vec<Instr>,
    pending_in: Vec<(Reg, Src, HwType)>,
    fallback_scratch: Reg,
    full_scratch_end: usize,
    live_out_pool: Option<(&[Reg], usize)>,
) -> (Option<u16>, bool) {
    let mut max_used_full_scratch: Option<u16> = None;
    let mut used_shared_scratch = false;
    // Track `(dst, src, src_ty, dst_ty)` so mixed Full/Half cycle breaking can
    // spill Half regs through Full scratch regs above `r24` if ever needed.
    let mut pending: Vec<(Reg, Src, HwType, HwType)> = pending_in
        .into_iter()
        .filter(|&(d, s, _)| s != Src::Reg(d))
        .map(|(d, s, ty)| (d, s, ty, ty))
        .collect();

    let all_dsts: Vec<Reg> = pending.iter().map(|&(d, _, _, _)| d).collect();

    let pick_full_scratch = |pending: &[(Reg, Src, HwType, HwType)],
                             exclude: Option<Reg>,
                             max_used_full: &mut Option<u16>|
     -> Reg {
        let is_busy = |cand: Reg| -> bool {
            if exclude.is_some_and(|ex| regs_overlap(ex, cand)) {
                return true;
            }
            if all_dsts.iter().any(|&d| regs_overlap(d, cand)) {
                return true;
            }
            pending.iter().any(|&(d, src, _, _)| {
                regs_overlap(d, cand) || matches!(src, Src::Reg(sr) if regs_overlap(sr, cand))
            })
        };
        if let Some((live_out, tier_end)) = live_out_pool {
            for s in 0..tier_end {
                let cand = Reg::full(s as u16);
                if !live_out.iter().any(|&lr| regs_overlap(lr, cand)) && !is_busy(cand) {
                    *max_used_full = Some(max_used_full.map_or(cand.idx, |p| p.max(cand.idx)));
                    return cand;
                }
            }
        }
        let scratch_end = full_scratch_end.min(MAX_FULL_SCALARS).max(1);
        for s in (fallback_scratch.idx as usize)..scratch_end {
            let cand = Reg::full(s as u16);
            if !is_busy(cand) {
                *max_used_full = Some(max_used_full.map_or(cand.idx, |p| p.max(cand.idx)));
                return cand;
            }
        }
        let cand = if exclude == Some(fallback_scratch) {
            Reg::full(((fallback_scratch.idx as usize) + 1).min(scratch_end - 1) as u16)
        } else {
            fallback_scratch
        };
        *max_used_full = Some(max_used_full.map_or(cand.idx, |p| p.max(cand.idx)));
        cand
    };

    let save_full_and_redirect = |full_reg: Reg,
                                  out: &mut Vec<Instr>,
                                  pending: &mut [(Reg, Src, HwType, HwType)],
                                  max_used_full: &mut Option<u16>| {
        let scratch = pick_full_scratch(pending, None, max_used_full);
        let lo_h = Reg::half(full_reg.idx * 2);
        let hi_h = Reg::half(full_reg.idx * 2 + 1);
        let scratch_has_halves = (scratch.idx as usize) * 2 + 1 < MAX_HALF_SCALARS;
        let hi_scratch = if !scratch_has_halves
            && pending.iter().any(|&(_, s, _, _)| s == Src::Reg(hi_h))
        {
            let s2 = pick_full_scratch(pending, Some(scratch), max_used_full);
            out.push(Instr::new(
                Dst::Reg(s2),
                Op::Mov {
                    src_ty: HwType::U16,
                    dst_ty: HwType::U32,
                    src: Src::Reg(hi_h),
                    round: 0,
                },
            ));
            Some(s2)
        } else {
            None
        };
        out.push(Instr::new(
            Dst::Reg(scratch),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::Reg(full_reg),
                round: 0,
            },
        ));
        for (_, s, sty, _) in pending.iter_mut() {
            if *s == Src::Reg(full_reg) {
                *s = Src::Reg(scratch);
            } else if *s == Src::Reg(lo_h) {
                if scratch_has_halves {
                    *s = Src::Reg(Reg::half(scratch.idx * 2));
                } else {
                    // `cov.u32u16` extracts the lower 16 bits (`lo_h`) of `scratch`.
                    *s = Src::Reg(scratch);
                    *sty = HwType::U32;
                }
            } else if *s == Src::Reg(hi_h) {
                if scratch_has_halves {
                    *s = Src::Reg(Reg::half(scratch.idx * 2 + 1));
                } else if let Some(s2) = hi_scratch {
                    *s = Src::Reg(s2);
                    *sty = HwType::U32;
                }
            }
        }
    };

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
            let cyc_dst = pending[0].0;
            match cyc_dst.file {
                RegFile::Full => {
                    save_full_and_redirect(
                        cyc_dst,
                        out,
                        &mut pending,
                        &mut max_used_full_scratch,
                    );
                }
                RegFile::Half => {
                    // Check if any pending copy reads the enclosing Full reg of `cyc_dst`.
                    let parent_full = Reg::full(cyc_dst.idx >> 1);
                    let reads_parent = pending
                        .iter()
                        .any(|&(_, s, _, _)| s == Src::Reg(parent_full));
                    if reads_parent {
                        save_full_and_redirect(
                            parent_full,
                            out,
                            &mut pending,
                            &mut max_used_full_scratch,
                        );
                    } else {
                        let scratch =
                            pick_full_scratch(&pending, None, &mut max_used_full_scratch);
                        if (scratch.idx as usize) * 2 < MAX_HALF_SCALARS {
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
                }
                RegFile::SharedFull | RegFile::SharedHalf => {
                    let sh_scratch = Reg {
                        file: cyc_dst.file,
                        idx: (48 * 4 + MAX_SHARED_SCALARS - 1) as u16,
                    };
                    let ty = if cyc_dst.file.is_half() {
                        HwType::U16
                    } else {
                        HwType::U32
                    };
                    used_shared_scratch = true;
                    out.push(Instr::new(
                        Dst::Reg(sh_scratch),
                        Op::Mov {
                            src_ty: ty,
                            dst_ty: ty,
                            src: Src::Reg(cyc_dst),
                            round: 0,
                        },
                    ));
                    for (_, s, _, _) in &mut pending {
                        if *s == Src::Reg(cyc_dst) {
                            *s = Src::Reg(sh_scratch);
                        }
                    }
                }
                _ => {
                    let scratch = pick_full_scratch(&pending, None, &mut max_used_full_scratch);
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

    (max_used_full_scratch, used_shared_scratch)
}
