// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Wave Uniformity Analysis & General A7xx/A8xx Early Preamble Pass.
//
// Analyzes Pure-SSA IR to hoist wave-uniform work into the hardware Early Preamble,
// executing ONCE per wave instead of 64/128x per fiber:
//   1. Contiguous aligned UBO ranges -> bulk `mova1.u` + `ldc.N.k`, exposing all
//      loaded constants to downstream preamble Scalar ALU / SFU chains.
//   2. Entry-block constant-offset UBO / `driver_params_ubo` loads -> `ldc.u` + `(sy)stc.u32`.
//   3. Cross-block (including loop-invariant!) uniform 32-bit Scalar ALU (`Mov`/`Cov`,
//      `Cat2`, `Cat3`, partial `mad.f32` uniform products) and `Cat4` SFU (`rcp`/`rsq`/
//      `log2`/`exp2`/`sin`/`cos`/`sqrt`) chains, backed by a dynamic 24-slot shared-GPR
//      recycling allocator (`r50.x..r55.w`) with automatic `stc.u32` eviction to `c[N]`.
//   4. Non-FLUT 32-bit immediate constant pool -> batched `mov r49.*` + `stc.u32`.

use std::collections::{BTreeMap, HashMap, HashSet};

use ir_next_bindings::{ir3_shader_variant, irn_variant_const_state};

use crate::ir::{Cat2Op, Cat3Op, Cat4Op, Dst, Instr, Op, Reg, RegFile, Shader, Src, SrcMod, SsaId};
use crate::isa::{HwCond, HwType};

/// Shared scratch vec4 (`r49.x..r49.w`) for transient `ldc.u` / immediate packing.
/// Never aliases per-fiber GPRs (`r0..r47`) or Compute `workgroup_id` (`r48.x..r48.z`).
const PREAMBLE_SCRATCH_BASE: u16 = 49 * 4;
/// Dedicated live shared GPR pool:
///   - Compute: `r50.x..r55.w` (24 scalars, preserving `r48.x..r48.z` for `workgroup_id`).
///   - VS / FS: `r50.x..r55.w` + `r48.x..r48.w` (28 scalars!).
/// Hardware shared RF on Adreno A7xx/A8xx is strictly `r48.x..r55.w` (8 vec4s);
/// `r56..r63` are non-GPR / special registers (a0/a1/p0/discard)!
const PREAMBLE_LIVE_START: u16 = 50 * 4;
const PREAMBLE_LIVE_CS_COUNT: usize = 24; // 6 vec4s = r50.x..r55.w
const PREAMBLE_LIVE_MAX_COUNT: usize = 28; // + r48.x..r48.w for non-CS stages

/// Maximum scalar constant-file index reachable by direct `#const-dst-imm` `stc`
/// without `a1.x` (`0..255` = 64 vec4s). Indices >= 256 use `#const-dst-a1`
/// (`mova1.u` + bit 8 set) materialized by `materialize_stc_a1_addrs`.
const MAX_DIRECT_STC_COMP: u16 = 256;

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

/// Verified A7xx/A8xx hardware Scalar ALU Cat3 opcodes (`INSTR3S` in `ir3.h`).
/// Hardware Scalar ALU does NOT support `mad.*` (including `mad.f32`), so full-uniform
/// `MadF32` is expanded to Scalar ALU `MulF` + `AddF` instead.
fn is_safe_scalar_cat3(op: Cat3Op) -> bool {
    matches!(op, Cat3Op::SelB32 | Cat3Op::SelS32)
}

/// Verified A7xx/A8xx preamble Cat4 SFU opcodes (32-bit float).
fn is_safe_preamble_cat4(op: Cat4Op) -> bool {
    matches!(
        op,
        Cat4Op::Rcp | Cat4Op::Rsq | Cat4Op::Log2 | Cat4Op::Exp2 | Cat4Op::Sin | Cat4Op::Cos | Cat4Op::Sqrt
    )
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

/// A value available INSIDE the Early Preamble.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum PreVal {
    /// Live in a dedicated preamble shared register (`r50.x..r55.w`).
    Shared(Reg),
    /// Constant register `c[N]` already populated (static/push/ldc.k/evicted-stc).
    Const(u16),
    ImmU(u32),
    ImmI(i32),
}

fn emit_ss_nop(out: &mut Vec<Instr>) {
    let mut nop = Instr::new(Dst::None, Op::Nop);
    nop.flags.ss = true;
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

/// Dynamic 24/28-slot shared-GPR pool (`r50.x..r55.w`, plus `r48.x..r48.w` on VS/FS)
/// with dead-value expiration and automatic `stc.u32` flush + eviction to `PreVal::Const(c)`
/// so arbitrarily deep preamble chains never hit a shared-register wall!
struct SharedPool {
    count: usize,
    busy: [bool; PREAMBLE_LIVE_MAX_COUNT],
    /// Constant slot backing this shared reg once flushed (`Some(c)` for hoisted
    /// SSA defs, `None` for cached immediates).
    backed_const: [Option<u16>; PREAMBLE_LIVE_MAX_COUNT],
    /// Whether any owner of this slot is consumed by the non-preamble shader body.
    body_live: [bool; PREAMBLE_LIVE_MAX_COUNT],
    /// SSA IDs currently pointing to `PreVal::Shared(slot)` so eviction updates them.
    owners: [Vec<u32>; PREAMBLE_LIVE_MAX_COUNT],
    /// Latest global instruction index across the shader reading any owner of this slot.
    last_use: [u32; PREAMBLE_LIVE_MAX_COUNT],
    /// Cursor for contiguous round-robin allocation (keeps consecutive ALU outputs
    /// adjacent for 4-wide `stc.u32` batching!).
    cursor: usize,
}

impl SharedPool {
    fn new(allow_r48: bool) -> Self {
        Self {
            count: if allow_r48 {
                PREAMBLE_LIVE_MAX_COUNT
            } else {
                PREAMBLE_LIVE_CS_COUNT
            },
            busy: [false; PREAMBLE_LIVE_MAX_COUNT],
            backed_const: [None; PREAMBLE_LIVE_MAX_COUNT],
            body_live: [false; PREAMBLE_LIVE_MAX_COUNT],
            owners: std::array::from_fn(|_| Vec::new()),
            last_use: [0; PREAMBLE_LIVE_MAX_COUNT],
            cursor: 0,
        }
    }

    #[inline(always)]
    fn slot_reg(slot: usize) -> Reg {
        if slot < PREAMBLE_LIVE_CS_COUNT {
            Reg::shared_full(PREAMBLE_LIVE_START + slot as u16)
        } else {
            Reg::shared_full(48 * 4 + (slot - PREAMBLE_LIVE_CS_COUNT) as u16)
        }
    }

    #[inline(always)]
    fn reg_slot(&self, r: Reg) -> Option<usize> {
        if r.file != RegFile::SharedFull {
            return None;
        }
        if r.idx >= PREAMBLE_LIVE_START
            && (r.idx - PREAMBLE_LIVE_START) < PREAMBLE_LIVE_CS_COUNT as u16
        {
            Some((r.idx - PREAMBLE_LIVE_START) as usize)
        } else if self.count > PREAMBLE_LIVE_CS_COUNT && r.idx >= 48 * 4 && r.idx < 49 * 4 {
            Some(PREAMBLE_LIVE_CS_COUNT + (r.idx - 48 * 4) as usize)
        } else {
            None
        }
    }

    /// Release any shared slots whose owners are dead (`last_use < gpos`).
    /// Preamble-only dead slots (`!body_live`) are freed immediately and dropped
    /// from `pending_stcs` (never needing a `stc.u32` store!).
    fn expire_dead(&mut self, gpos: u32, pending_stcs: &mut Vec<(u16, Reg)>) {
        for s in 0..self.count {
            if !self.busy[s] || self.backed_const[s].is_none() {
                continue;
            }
            if self.last_use[s] < gpos {
                let r = Self::slot_reg(s);
                if !self.body_live[s] {
                    pending_stcs.retain(|&(_, pr)| pr != r);
                    self.busy[s] = false;
                    self.backed_const[s] = None;
                    self.body_live[s] = false;
                    self.owners[s].clear();
                    self.last_use[s] = 0;
                } else if !pending_stcs.iter().any(|&(_, pr)| pr == r) {
                    self.busy[s] = false;
                    self.backed_const[s] = None;
                    self.body_live[s] = false;
                    self.owners[s].clear();
                    self.last_use[s] = 0;
                }
            }
        }
    }

    /// Try to allocate `count` (`1..=4`) contiguous free shared slots
    /// (never straddling the `r55.w -> r48.x` bank boundary!).
    fn try_alloc(&mut self, count: usize) -> Option<Reg> {
        if count == 0 || count > self.count {
            return None;
        }
        let limit = self.count - count + 1;
        // Prefer starting at `cursor` so back-to-back scalar ALUs land contiguously
        // and coalesce into a single multi-component `stc.u32`!
        let start = self.cursor % limit;
        for step in 0..limit {
            let s = (start + step) % limit;
            let same_bank = (s + count <= PREAMBLE_LIVE_CS_COUNT)
                || (s >= PREAMBLE_LIVE_CS_COUNT && s + count <= self.count);
            if same_bank && (0..count).all(|k| !self.busy[s + k]) {
                for k in 0..count {
                    self.busy[s + k] = true;
                    self.backed_const[s + k] = None;
                    self.body_live[s + k] = false;
                    self.owners[s + k].clear();
                    self.last_use[s + k] = u32::MAX;
                }
                self.cursor = (s + count) % self.count;
                return Some(Self::slot_reg(s));
            }
        }
        None
    }

    fn bind_owner(
        &mut self,
        r: Reg,
        ssa_id: u32,
        const_slot: Option<u16>,
        last_use: u32,
        is_body_live: bool,
    ) {
        if let Some(s) = self.reg_slot(r) {
            if let Some(c) = const_slot {
                self.backed_const[s] = Some(c);
            }
            if is_body_live {
                self.body_live[s] = true;
            }
            if !self.owners[s].contains(&ssa_id) {
                self.owners[s].push(ssa_id);
            }
            if self.last_use[s] == u32::MAX || last_use > self.last_use[s] {
                self.last_use[s] = last_use;
            }
        }
    }

    /// Evict ALL non-pinned slots (after `pending_stcs` has been flushed to `c[N]`!)
    /// updating `pre_vals` from `Shared(r)` -> `Const(c)` and clearing `imm_cache`
    /// for evicted immediates. Returns `true` if any live const-backed reg was evicted
    /// (requiring `(ss)nop` so `stc.u32` commits before subsequent `c[N]` reads).
    fn evict_all(
        &mut self,
        pinned: &[Reg],
        pre_vals: &mut HashMap<u32, PreVal>,
        imm_cache: &mut HashMap<u32, Reg>,
    ) -> bool {
        let mut evicted_const = false;
        for s in 0..self.count {
            if !self.busy[s] {
                continue;
            }
            let r = Self::slot_reg(s);
            if pinned.contains(&r) {
                continue;
            }
            if let Some(c) = self.backed_const[s] {
                for &sid in &self.owners[s] {
                    if pre_vals.get(&sid) == Some(&PreVal::Shared(r)) {
                        pre_vals.insert(sid, PreVal::Const(c));
                        evicted_const = true;
                    }
                }
            }
            imm_cache.retain(|_, &mut cr| cr != r);
            self.busy[s] = false;
            self.backed_const[s] = None;
            self.body_live[s] = false;
            self.owners[s].clear();
            self.last_use[s] = 0;
        }
        self.cursor = 0;
        evicted_const
    }
}

/// Hoist entry-block constant-offset uniform UBO loads (`ldc.N.k` / `ldc.u`+`stc.u32`),
/// cross-block (including loop-invariant!) uniform 32-bit Scalar ALU & Cat4 SFU chains,
/// and 32-bit immediate constants into the A7xx/A8xx Early Preamble.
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
    // Stage-aware constant file budget (keeps VS + FS <= 384 <= 512 vec4s,
    // respects `safe_constlen` = 96 vec4s = 384 dwords < 100 vec4s, and keeps
    // Compute with local/shared memory within CONSTLEN_128 = 512 dwords).
    let max_const_comp: u16 =
        if unsafe { variant.key.__bindgen_anon_1.__bindgen_anon_1.safe_constlen() } != 0 {
            384
        } else if shader.stage == compiler::bindings::MESA_SHADER_FRAGMENT {
            1024
        } else if shader.stage == compiler::bindings::MESA_SHADER_COMPUTE {
            if variant.shared_size > 0 {
                512
            } else {
                1024
            }
        } else {
            512
        };
    if next_const_comp >= max_const_comp {
        return;
    }

    // Precompute global instruction index and last-use position for every SSA ID
    // so `SharedPool` recycles dead preamble temps immediately!
    let n_ssa = shader.ssa.len();
    let mut ssa_last_use = vec![0u32; n_ssa];
    let mut blk_base_pos: Vec<u32> = Vec::with_capacity(shader.blocks.len());
    let mut total_pos: u32 = 0;
    for b in &shader.blocks {
        blk_base_pos.push(total_pos);
        for (ii, ins) in b.instrs.iter().enumerate() {
            let gp = if matches!(ins.op, Op::Phi(_)) {
                u32::MAX
            } else {
                total_pos + ii as u32
            };
            ins.for_each_src(|s| {
                if let Src::Ssa(SsaId(id)) = s {
                    if gp > ssa_last_use[id as usize] {
                        ssa_last_use[id as usize] = gp;
                    }
                }
            });
        }
        total_pos += b.instrs.len() as u32;
    }

    let mut new_preamble: Vec<Instr> = Vec::new();
    let allow_r48 = shader.stage != compiler::bindings::MESA_SHADER_COMPUTE;
    let mut pool = SharedPool::new(allow_r48);
    let mut hoisted_ldc_ssa: HashMap<u32, (u16, u8)> = HashMap::new();
    let mut hoisted_scalar_const: HashMap<u32, u16> = HashMap::new();
    let mut hoisted_mad_prods: HashMap<(PreVal, bool, PreVal, bool), u16> = HashMap::new();
    let mut hoisted_mad_to_add: HashMap<(usize, usize), u16> = HashMap::new();
    let mut hoisted_indices: HashSet<(usize, usize)> = HashSet::new();
    let mut pre_vals: HashMap<u32, PreVal> = HashMap::new();

    // Quick uniformity + body-use pre-analysis so Phase 1 `ldc.k` ONLY allocates
    // persistent `c[N]` constant-RAM slots for UBO vec4s actually read by the
    // divergent shader body (preamble-only matrices/light vectors stay in shared
    // GPRs via batched `ldc.u`, shrinking `constlen` AND batching `(sy)` loads!).
    let last_blk_idx_pre = shader.blocks.len().saturating_sub(1);
    let shader_has_kill_pre = shader
        .blocks
        .iter()
        .any(|b| b.instrs.iter().any(|i| matches!(i.op, Op::Kill { .. })));
    let mut pre_uniform = vec![false; n_ssa];
    let mut split_of: Vec<Option<u32>> = vec![None; n_ssa];
    let is_src_uni = |s: Src, uni: &[bool]| -> bool {
        match s {
            Src::Const(c) if c < start_const_comp => true,
            Src::ImmU(_) | Src::ImmI(_) | Src::Flut(_) => true,
            Src::Ssa(SsaId(id)) => uni[id as usize],
            _ => false,
        }
    };
    for (bi, b) in shader.blocks.iter().enumerate() {
        let ldc_ok = bi == 0 || (bi == last_blk_idx_pre && !shader_has_kill_pre);
        for ins in &b.instrs {
            let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
            let info = shader.ssa[did as usize];
            if info.file != RegFile::Full || info.fixed_reg.is_some() {
                continue;
            }
            let u = match &ins.op {
                Op::Ldc {
                    ubo: Src::ImmU(_),
                    offset: Src::ImmU(_),
                    comps,
                    can_speculate,
                    ..
                } if (ldc_ok || *can_speculate) && (1..=4).contains(comps) => true,
                Op::Split {
                    src: Src::Ssa(SsaId(vid)),
                    ..
                } => {
                    split_of[did as usize] = Some(*vid);
                    pre_uniform[*vid as usize]
                }
                Op::Mov {
                    src_ty,
                    dst_ty,
                    src,
                    round: 0,
                } if !ins.flags.sat && !src_ty.is_half() && !dst_ty.is_half() => {
                    is_src_uni(*src, &pre_uniform)
                }
                Op::Cat2 {
                    op,
                    full: true,
                    dst_conv: false,
                    src1,
                    src2,
                    ..
                } if is_safe_scalar_cat2(*op) => {
                    is_src_uni(*src1, &pre_uniform)
                        && (op.is_unary() || is_src_uni(*src2, &pre_uniform))
                }
                Op::Cat3 {
                    op,
                    src1,
                    src2,
                    src3,
                    ..
                } if is_safe_scalar_cat3(*op) || *op == Cat3Op::MadF32 => {
                    is_src_uni(*src1, &pre_uniform)
                        && is_src_uni(*src2, &pre_uniform)
                        && is_src_uni(*src3, &pre_uniform)
                }
                Op::Cat4 {
                    op,
                    full: true,
                    dst_conv: false,
                    src,
                    ..
                } if is_safe_preamble_cat4(*op) => is_src_uni(*src, &pre_uniform),
                _ => false,
            };
            if u {
                pre_uniform[did as usize] = true;
            }
        }
    }
    let mut used_by_body = vec![false; n_ssa];
    for b in &shader.blocks {
        for ins in &b.instrs {
            let dst_is_uni = matches!(ins.dst, Dst::Ssa(SsaId(id)) if pre_uniform[id as usize]);
            if dst_is_uni {
                continue;
            }
            // Partial `mad.f32(u1, u2, div3)` only keeps `div3` in body (`u1*u2` hoists!).
            if let Op::Cat3 {
                op: Cat3Op::MadF32,
                src1,
                src2,
                src3,
                ..
            } = ins.op
            {
                if is_src_uni(src1, &pre_uniform) && is_src_uni(src2, &pre_uniform) {
                    if let Src::Ssa(SsaId(id)) = src3 {
                        used_by_body[id as usize] = true;
                    }
                    continue;
                }
            }
            ins.for_each_src(|s| {
                if let Src::Ssa(SsaId(id)) = s {
                    used_by_body[id as usize] = true;
                }
            });
        }
    }
    for out in &shader.stage_outputs {
        if out.has_gpr {
            used_by_body[out.ssa.0 as usize] = true;
        }
    }
    for id in 0..n_ssa {
        if used_by_body[id] {
            if let Some(vid) = split_of[id] {
                used_by_body[vid as usize] = true;
            }
        }
    }

    // Propagate last-use of split children onto their parent UBO vector so
    // `expire_dead` never recycles a batched `ldc.u` reg while a `Split` is still live!
    for id in 0..n_ssa {
        if let Some(vid) = split_of[id] {
            if ssa_last_use[id] > ssa_last_use[vid as usize] {
                ssa_last_use[vid as usize] = ssa_last_use[id];
            }
        }
    }

    // Scoreboard state inside the preamble:
    //   - `need_sy`: pending `ldc.k` or `ldc.u` write not yet synced with `(sy)`
    //   - `need_ss_alu`: pending Scalar ALU (`mov`/`Cat2`/`Cat3`) write not yet synced with `(ss)`
    //   - `need_ss_sfu`: pending Cat4 SFU (`rcp`/`rsq`/`log2`/`exp2`/`sin`/`cos`/`sqrt`) write
    //   - `need_ss_scratch`: `stc.u32` recently read `r49.*` (needs `(ss)` before overwriting `r49.*`)
    let mut need_sy = false;
    let mut need_ss_alu = false;
    let mut need_ss_sfu = false;
    let mut need_ss_scratch = false;

    // -------------------------------------------------------------------------
    // Phase 1: Bulk-coalesce contiguous aligned entry-block UBO loads (`ldc.N.k`).
    // Phase 1: Bulk contiguous UBO loads (`mova1.u` + `ldc.N.k`).
    // On A7xx/A8xx (`load_shader_consts_via_preamble`), `ldc.k` supports 1-vec4
    // alignment for both source UBO offset and destination const offset, up to
    // 256 vec4s per instruction. Coalesce 1..2 vec4 gaps so whole UBO structs
    // and matrices transfer in a single bulk `ldc.N.k`!
    // -------------------------------------------------------------------------
    let last_blk_idx_p1 = shader.blocks.len() - 1;
    let mut ubo_vec4s: HashMap<(bool, u8, u32), BTreeMap<u32, Vec<(usize, usize, u32, u8, u8)>>> =
        HashMap::new();
    for (bi, blk) in shader.blocks.iter().enumerate() {
        let blk_ldc_ok = bi == 0 || (bi == last_blk_idx_p1 && !shader_has_kill_pre);
        for (idx, ins) in blk.instrs.iter().enumerate() {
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
                can_speculate,
                ..
            } = ins.op
            {
                if (blk_ldc_ok || can_speculate)
                    && (1..=4).contains(&comps)
                    && (comp_offset + comps) <= 4
                    && used_by_body[dst_id as usize]
                {
                    ubo_vec4s
                        .entry((bindless, base, ubo_idx))
                        .or_default()
                        .entry(vec4_off)
                        .or_default()
                        .push((bi, idx, dst_id, comp_offset, comps));
                }
            }
        }
    }

    let mut bulk_covered: HashSet<(usize, usize)> = HashSet::new();
    let mut ubo_groups: Vec<((bool, u8, u32), BTreeMap<u32, Vec<(usize, usize, u32, u8, u8)>>)> =
        ubo_vec4s.into_iter().collect();
    ubo_groups.sort_by_key(|(k, _)| *k);

    // Reserve headroom for Phase 2 uniform ALU/SFU & immediate pool when large UBOs exist.
    let ldc_k_cap: u16 = max_const_comp.saturating_sub(64).max(start_const_comp);
    for ((bindless, base, ubo_idx), vmap) in ubo_groups {
        let offsets: Vec<u32> = vmap.keys().copied().collect();
        let mut i = 0;
        while i < offsets.len() {
            let start_v4 = offsets[i];
            let mut end_i = i;
            // Coalesce contiguous runs and small 1..2 vec4 gaps within 255 vec4s
            // (load_size is u8: 1..=255 -> load_size_minus_one = 0..=254).
            while end_i + 1 < offsets.len()
                && offsets[end_i + 1] <= offsets[end_i] + 3
                && (offsets[end_i + 1] - start_v4 + 1) <= 255
            {
                end_i += 1;
            }
            let span_v4 = offsets[end_i] - start_v4 + 1;
            let aligned_dst_comp = next_const_comp.div_ceil(4) * 4;
            let needed_comps = (span_v4 * 4) as u16;
            if span_v4 >= 1
                && span_v4 <= 255
                && aligned_dst_comp.saturating_add(needed_comps) <= ldc_k_cap
            {
                next_const_comp = aligned_dst_comp + needed_comps;
                if !new_preamble.is_empty() {
                    emit_ss_nop(&mut new_preamble);
                    need_ss_alu = false;
                    need_ss_sfu = false;
                    need_ss_scratch = false;
                }
                emit_mova1_u(&mut new_preamble, aligned_dst_comp);
                emit_ss_nop(&mut new_preamble);
                new_preamble.push(Instr::new(
                    Dst::None,
                    Op::LdcK {
                        bindless,
                        base,
                        load_size: span_v4 as u8,
                        ubo: Src::ImmU(ubo_idx),
                        ubo_uniform: true,
                        offset: Src::ImmU(start_v4),
                        dst_const_comp: aligned_dst_comp,
                    },
                ));
                need_sy = true;
                for k in i..=end_i {
                    let v4 = offsets[k];
                    let base_c = aligned_dst_comp + ((v4 - start_v4) * 4) as u16;
                    for &(blk_i, ins_idx, dst_id, comp_off, comps) in &vmap[&v4] {
                        let c0 = base_c + comp_off as u16;
                        hoisted_ldc_ssa.insert(dst_id, (c0, comps));
                        if comps == 1 {
                            pre_vals.insert(dst_id, PreVal::Const(c0));
                        }
                        hoisted_indices.insert((blk_i, ins_idx));
                        bulk_covered.insert((blk_i, ins_idx));
                    }
                }
            }
            i = end_i + 1;
        }
    }

    let ldc_k_end: u16 = next_const_comp;

    // -------------------------------------------------------------------------
    // Phase 2: Entry-block `ldc.u` + Cross-Block Uniform Scalar ALU & Cat4 SFU
    // Hoisting (including Loop-Invariant Code Motion into Early Preamble!).
    // -------------------------------------------------------------------------
    let mut hoisted_keys: HashMap<UboLoadKey, (u16, Option<Reg>)> = HashMap::new();
    let mut imm_shared_cache: HashMap<u32, Reg> = HashMap::new();
    let mut pending_stcs: Vec<(u16, Reg)> = Vec::new();
    let mut hoisted_alu_count: usize = 0;

    let flush_pending_stcs = |out: &mut Vec<Instr>,
                              stcs: &mut Vec<(u16, Reg)>,
                              n_sy: &mut bool,
                              n_ss_alu: &mut bool,
                              n_ss_sfu: &mut bool,
                              n_ss_scratch: &mut bool| {
        if stcs.is_empty() {
            return;
        }
        if *n_ss_alu || *n_ss_sfu {
            emit_ss_nop(out);
            *n_ss_alu = false;
            *n_ss_sfu = false;
        }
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
            if *n_sy {
                stc.flags.sy = true;
                *n_sy = false;
            }
            out.push(stc);
            i += run;
        }
        stcs.clear();
        *n_ss_scratch = true;
    };

    // Allocate `count` contiguous shared regs, recycling dead slots or flushing+evicting
    // to `c[N]` if the 24-slot pool fills up!
    #[allow(clippy::too_many_arguments)]
    let alloc_shared = |count: usize,
                        gpos: u32,
                        pinned: &[Reg],
                        pool: &mut SharedPool,
                        out: &mut Vec<Instr>,
                        stcs: &mut Vec<(u16, Reg)>,
                        pre_vals: &mut HashMap<u32, PreVal>,
                        imm_cache: &mut HashMap<u32, Reg>,
                        n_sy: &mut bool,
                        n_ss_alu: &mut bool,
                        n_ss_sfu: &mut bool,
                        n_ss_scratch: &mut bool|
     -> Option<Reg> {
        pool.expire_dead(gpos, stcs);
        if let Some(r) = pool.try_alloc(count) {
            return Some(r);
        }
        // Flush pending stcs so newly completed values can expire or evict to `c[N]`.
        flush_pending_stcs(out, stcs, n_sy, n_ss_alu, n_ss_sfu, n_ss_scratch);
        pool.expire_dead(gpos, stcs);
        if let Some(r) = pool.try_alloc(count) {
            return Some(r);
        }
        let evicted = pool.evict_all(pinned, pre_vals, imm_cache);
        if evicted || *n_ss_scratch {
            // Ensure all `stc.u32` writes have retired before evicted `c[N]` is read or
            // evicted shared regs are overwritten (WAR)!
            emit_ss_nop(out);
            *n_ss_alu = false;
            *n_ss_sfu = false;
            *n_ss_scratch = false;
        }
        pool.try_alloc(count)
    };

    // Materialize a `PreVal` into a shared reg (caching repeated immediates in `pool`,
    // falling back to `r49.*` scratch if needed).
    #[allow(clippy::too_many_arguments)]
    let load_val_to_reg = |val: PreVal,
                           scratch_slot: u16,
                           gpos: u32,
                           pinned: &[Reg],
                           pool: &mut SharedPool,
                           out: &mut Vec<Instr>,
                           stcs: &mut Vec<(u16, Reg)>,
                           pre_vals: &mut HashMap<u32, PreVal>,
                           imm_cache: &mut HashMap<u32, Reg>,
                           n_sy: &mut bool,
                           n_ss_alu: &mut bool,
                           n_ss_sfu: &mut bool,
                           n_ss_scratch: &mut bool|
     -> Reg {
        match val {
            PreVal::Shared(r) => r,
            PreVal::ImmU(u) => {
                if let Some(&r) = imm_cache.get(&u) {
                    return r;
                }
                if let Some(r) = alloc_shared(
                    1,
                    gpos,
                    pinned,
                    pool,
                    out,
                    stcs,
                    pre_vals,
                    imm_cache,
                    n_sy,
                    n_ss_alu,
                    n_ss_sfu,
                    n_ss_scratch,
                ) {
                    let mut mv = Instr::new(
                        Dst::Reg(r),
                        Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::ImmU(u),
                            round: 0,
                        },
                    );
                    if *n_ss_sfu {
                        mv.flags.ss = true;
                        *n_ss_sfu = false;
                    }
                    out.push(mv);
                    *n_ss_alu = true;
                    imm_cache.insert(u, r);
                    r
                } else {
                    if *n_ss_scratch {
                        emit_ss_nop(out);
                        *n_ss_alu = false;
                        *n_ss_sfu = false;
                        *n_ss_scratch = false;
                    }
                    let sr = Reg::shared_full(scratch_slot);
                    let mut mv = Instr::new(
                        Dst::Reg(sr),
                        Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::ImmU(u),
                            round: 0,
                        },
                    );
                    if *n_ss_sfu {
                        mv.flags.ss = true;
                        *n_ss_sfu = false;
                    }
                    out.push(mv);
                    *n_ss_alu = true;
                    sr
                }
            }
            PreVal::Const(c) => {
                if *n_ss_scratch {
                    emit_ss_nop(out);
                    *n_ss_alu = false;
                    *n_ss_sfu = false;
                    *n_ss_scratch = false;
                }
                let sr = Reg::shared_full(scratch_slot);
                let mut mv = Instr::new(
                    Dst::Reg(sr),
                    Op::Mov {
                        src_ty: HwType::U32,
                        dst_ty: HwType::U32,
                        src: Src::Const(c),
                        round: 0,
                    },
                );
                if *n_sy {
                    mv.flags.sy = true;
                    *n_sy = false;
                }
                if *n_ss_sfu {
                    mv.flags.ss = true;
                    *n_ss_sfu = false;
                }
                out.push(mv);
                *n_ss_alu = true;
                sr
            }
            PreVal::ImmI(i) => {
                if *n_ss_scratch {
                    emit_ss_nop(out);
                    *n_ss_alu = false;
                    *n_ss_sfu = false;
                    *n_ss_scratch = false;
                }
                let sr = Reg::shared_full(scratch_slot);
                let mut mv = Instr::new(
                    Dst::Reg(sr),
                    Op::Mov {
                        src_ty: HwType::U32,
                        dst_ty: HwType::U32,
                        src: Src::ImmI(i),
                        round: 0,
                    },
                );
                if *n_ss_sfu {
                    mv.flags.ss = true;
                    *n_ss_sfu = false;
                }
                out.push(mv);
                *n_ss_alu = true;
                sr
            }
        }
    };

    let resolve_pre = |s: Src, pmap: &HashMap<u32, PreVal>| -> Option<(PreVal, bool)> {
        match s {
            Src::Const(c) if c < start_const_comp => Some((PreVal::Const(c), true)),
            Src::ImmU(u) => Some((PreVal::ImmU(u), false)),
            Src::ImmI(i) => Some((PreVal::ImmI(i), false)),
            Src::Flut(k) => flut_f32_bits(k).map(|u| (PreVal::ImmU(u), false)),
            Src::Ssa(SsaId(id)) => pmap.get(&id).copied().map(|v| {
                let is_dyn = matches!(v, PreVal::Shared(_) | PreVal::Const(_));
                (v, is_dyn)
            }),
            _ => None,
        }
    };

    let last_blk_idx = shader.blocks.len().saturating_sub(1);
    let shader_has_kill = shader
        .blocks
        .iter()
        .any(|b| b.instrs.iter().any(|i| matches!(i.op, Op::Kill { .. })));

    // -------------------------------------------------------------------------
    // Phase 2a: Pre-batch all constant-offset `ldc.u` loads into the shared pool
    // BEFORE emitting preamble ALU so all independent UBO fetches overlap in
    // flight under ONE single `(sy)` sync (eliminating 4–6x serialized `(sy)` stalls)!
    // -------------------------------------------------------------------------
    let mut prebatched_ldc: HashSet<(usize, usize)> = HashSet::new();
    for (bi, blk) in shader.blocks.iter().enumerate() {
        let blk_ldc_ok = bi == 0 || (bi == last_blk_idx && !shader_has_kill);
        for (ii, ins) in blk.instrs.iter().enumerate() {
            if bulk_covered.contains(&(bi, ii)) {
                continue;
            }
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
                can_speculate,
                ..
            } = ins.op
            {
                if !(blk_ldc_ok || can_speculate) || !(1..=4).contains(&comps) {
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
                if let Some(&(dst_const, live_sh)) = hoisted_keys.get(&key) {
                    hoisted_ldc_ssa.insert(dst_id, (dst_const, comps));
                    if comps == 1 {
                        if let Some(r) = live_sh {
                            pre_vals.insert(dst_id, PreVal::Shared(r));
                        } else {
                            pre_vals.insert(dst_id, PreVal::Const(dst_const));
                        }
                    }
                    hoisted_indices.insert((bi, ii));
                    prebatched_ldc.insert((bi, ii));
                    continue;
                }
                if next_const_comp + (comps as u16) > max_const_comp {
                    continue;
                }
                // Keep >= 8 free shared slots for downstream ALU temps so batched
                // `ldc.u` loads never trigger premature eviction into `c[N]`!
                let free_slots = (0..pool.count).filter(|&s| !pool.busy[s]).count();
                if free_slots < (comps as usize) + 8 {
                    continue;
                }
                let Some(ldc_dst) = pool.try_alloc(comps as usize) else {
                    continue;
                };
                let base_c = next_const_comp;
                next_const_comp += comps as u16;
                new_preamble.push(Instr::with_comps(
                    Dst::Reg(ldc_dst),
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
                        can_speculate: true,
                    },
                ));
                need_sy = true;
                let lu = ssa_last_use[dst_id as usize];
                let bl = used_by_body[dst_id as usize];
                for c in 0..(comps as u16) {
                    let rc = ldc_dst.offset(c);
                    pool.bind_owner(rc, dst_id, Some(base_c + c), lu, bl);
                    pending_stcs.push((base_c + c, rc));
                }
                hoisted_keys.insert(key, (base_c, Some(ldc_dst)));
                hoisted_ldc_ssa.insert(dst_id, (base_c, comps));
                if comps == 1 {
                    pre_vals.insert(dst_id, PreVal::Shared(ldc_dst));
                }
                hoisted_indices.insert((bi, ii));
                prebatched_ldc.insert((bi, ii));
            }
        }
    }

    for (bi, blk) in shader.blocks.iter().enumerate() {
        let base_gp = blk_base_pos[bi];
        let ldc_hoist_blk = bi == 0 || (bi == last_blk_idx && !shader_has_kill);
        for (ii, ins) in blk.instrs.iter().enumerate() {
            let gpos = base_gp + ii as u32;
            let Dst::Ssa(SsaId(dst_id)) = ins.dst else { continue };
            let ssa_info = shader.ssa[dst_id as usize];
            if ssa_info.file != RegFile::Full || ssa_info.fixed_reg.is_some() {
                continue;
            }
            if bulk_covered.contains(&(bi, ii)) || prebatched_ldc.contains(&(bi, ii)) {
                continue;
            }

            match &ins.op {
                // Entry-block & post-dominating epilogue constant-offset UBO loads (`ldc.u` + `(sy)stc.u32`).
                Op::Ldc {
                    bindless,
                    base,
                    comp_offset,
                    comps,
                    ubo: Src::ImmU(ubo_idx),
                    offset: Src::ImmU(vec4_off),
                    can_speculate,
                    ..
                } if (ldc_hoist_blk || *can_speculate) && (1..=4).contains(comps) => {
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
                        if next_const_comp + (*comps as u16) > max_const_comp {
                            continue;
                        }
                        let base_c = next_const_comp;
                        next_const_comp += *comps as u16;

                        let live_opt = alloc_shared(
                            *comps as usize,
                            gpos,
                            &[],
                            &mut pool,
                            &mut new_preamble,
                            &mut pending_stcs,
                            &mut pre_vals,
                            &mut imm_shared_cache,
                            &mut need_sy,
                            &mut need_ss_alu,
                            &mut need_ss_sfu,
                            &mut need_ss_scratch,
                        );
                        let ldc_dst = if let Some(r) = live_opt {
                            r
                        } else {
                            flush_pending_stcs(
                                &mut new_preamble,
                                &mut pending_stcs,
                                &mut need_sy,
                                &mut need_ss_alu,
                                &mut need_ss_sfu,
                                &mut need_ss_scratch,
                            );
                            if need_ss_scratch {
                                emit_ss_nop(&mut new_preamble);
                                need_ss_alu = false;
                                need_ss_sfu = false;
                                need_ss_scratch = false;
                            }
                            Reg::shared_full(PREAMBLE_SCRATCH_BASE)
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
                                can_speculate: true,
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
                        need_sy = false;
                        if live_opt.is_none() {
                            need_ss_scratch = true;
                        } else if let Some(r) = live_opt {
                            let lu = ssa_last_use[dst_id as usize];
                            let bl = used_by_body[dst_id as usize];
                            for c in 0..(*comps as u16) {
                                pool.bind_owner(r.offset(c), dst_id, Some(base_c + c), lu, bl);
                            }
                        }
                        hoisted_keys.insert(key, (base_c, live_opt));
                        (base_c, live_opt)
                    };

                    hoisted_ldc_ssa.insert(dst_id, (dst_const, *comps));
                    if *comps == 1 {
                        if let Some(r) = live_sh {
                            pre_vals.insert(dst_id, PreVal::Shared(r));
                        } else {
                            pre_vals.insert(dst_id, PreVal::Const(dst_const));
                        }
                    }
                    hoisted_indices.insert((bi, ii));
                }

                // Expose scalar components split from any hoisted UBO vector (ldc.k OR ldc.u)!
                Op::Split {
                    src: Src::Ssa(SsaId(vec_id)),
                    comp,
                } => {
                    if let Some(&(base_c, _)) = hoisted_ldc_ssa.get(vec_id) {
                        let c_slot = base_c + *comp as u16;
                        if let Some(&(_, Some(r))) =
                            hoisted_keys.values().find(|&&(bc, _)| bc == base_c)
                        {
                            let elem_r = r.offset(*comp as u16);
                            if pool
                                .reg_slot(elem_r)
                                .is_some_and(|s| pool.busy[s] && pool.backed_const[s] == Some(c_slot))
                            {
                                pool.bind_owner(
                                    elem_r,
                                    dst_id,
                                    Some(c_slot),
                                    ssa_last_use[dst_id as usize],
                                    used_by_body[dst_id as usize],
                                );
                                pre_vals.insert(dst_id, PreVal::Shared(elem_r));
                            } else {
                                pre_vals.insert(dst_id, PreVal::Const(c_slot));
                            }
                        } else {
                            pre_vals.insert(dst_id, PreVal::Const(c_slot));
                        }
                    }
                }

                // Pure identity Mov propagation (zero preamble cost).
                Op::Mov {
                    src_ty,
                    dst_ty,
                    src,
                    round: 0,
                } if src_ty == dst_ty && !ins.flags.sat => match *src {
                    Src::Const(c) if c < start_const_comp => {
                        pre_vals.insert(dst_id, PreVal::Const(c));
                    }
                    Src::ImmU(u) => {
                        pre_vals.insert(dst_id, PreVal::ImmU(u));
                    }
                    Src::ImmI(i) => {
                        pre_vals.insert(dst_id, PreVal::ImmI(i));
                    }
                    Src::Flut(k) => {
                        if let Some(bits) = flut_f32_bits(k) {
                            pre_vals.insert(dst_id, PreVal::ImmU(bits));
                        }
                    }
                    Src::Ssa(SsaId(sid)) => {
                        if let Some(&v) = pre_vals.get(&sid) {
                            pre_vals.insert(dst_id, v);
                        }
                    }
                    _ => {}
                },

                // Hoist uniform 32-bit type conversions (`cov.f32u32`, `cov.u32f32`, `cov.s32f32`, `cov.f32s32`)!
                // Never hoist narrowing integer conversions (A8xx `has_salu_int_narrowing_quirk`).
                Op::Mov {
                    src_ty,
                    dst_ty,
                    src,
                    round,
                } if src_ty != dst_ty
                    && !src_ty.is_half()
                    && !dst_ty.is_half()
                    && !matches!(dst_ty, HwType::U8_32)
                    && ssa_info.comps == 1
                    && hoisted_alu_count < 128
                    && next_const_comp < max_const_comp =>
                {
                    let Some((v1, d1)) = resolve_pre(*src, &pre_vals) else { continue };
                    if !d1 {
                        continue;
                    }
                    let pinned: Vec<Reg> = match v1 {
                        PreVal::Shared(r) => vec![r],
                        _ => Vec::new(),
                    };
                    let Some(r_dst) = alloc_shared(
                        1,
                        gpos,
                        &pinned,
                        &mut pool,
                        &mut new_preamble,
                        &mut pending_stcs,
                        &mut pre_vals,
                        &mut imm_shared_cache,
                        &mut need_sy,
                        &mut need_ss_alu,
                        &mut need_ss_sfu,
                        &mut need_ss_scratch,
                    ) else {
                        continue;
                    };
                    let s_op = match v1 {
                        PreVal::Shared(r) => Src::Reg(r),
                        PreVal::Const(c) => Src::Const(c),
                        PreVal::ImmU(u) => Src::ImmU(u),
                        PreVal::ImmI(i) => Src::ImmI(i),
                    };
                    let dst_c = next_const_comp;
                    next_const_comp += 1;
                    hoisted_alu_count += 1;

                    let mut cov = Instr::new(
                        Dst::Reg(r_dst),
                        Op::Mov {
                            src_ty: *src_ty,
                            dst_ty: *dst_ty,
                            src: s_op,
                            round: *round,
                        },
                    );
                    cov.flags.sat = ins.flags.sat;
                    if need_sy && matches!(s_op, Src::Const(_)) {
                        cov.flags.sy = true;
                        need_sy = false;
                    }
                    if need_ss_sfu {
                        cov.flags.ss = true;
                        need_ss_sfu = false;
                    }
                    new_preamble.push(cov);
                    need_ss_alu = true;
                    pending_stcs.push((dst_c, r_dst));

                    pool.bind_owner(r_dst, dst_id, Some(dst_c), ssa_last_use[dst_id as usize], used_by_body[dst_id as usize]);
                    hoisted_scalar_const.insert(dst_id, dst_c);
                    pre_vals.insert(dst_id, PreVal::Shared(r_dst));
                    hoisted_indices.insert((bi, ii));
                }

                Op::Copy { src, .. } if !ins.flags.sat => {
                    if let Some((v, _)) = resolve_pre(*src, &pre_vals) {
                        pre_vals.insert(dst_id, v);
                    }
                }

                // Hoist verified uniform 32-bit Scalar ALU Cat2 ops!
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
                    && hoisted_alu_count < 128
                    && next_const_comp < max_const_comp =>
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

                    let mut pinned: Vec<Reg> = Vec::with_capacity(3);
                    if let PreVal::Shared(r) = v1 {
                        pinned.push(r);
                    }
                    if let Some(PreVal::Shared(r)) = v2_opt {
                        pinned.push(r);
                    }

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
                        PreVal::Const(c) => Src::Const(c),
                        _ => {
                            let r = load_val_to_reg(
                                v1,
                                PREAMBLE_SCRATCH_BASE,
                                gpos,
                                &pinned,
                                &mut pool,
                                &mut new_preamble,
                                &mut pending_stcs,
                                &mut pre_vals,
                                &mut imm_shared_cache,
                                &mut need_sy,
                                &mut need_ss_alu,
                                &mut need_ss_sfu,
                                &mut need_ss_scratch,
                            );
                            pinned.push(r);
                            Src::Reg(r)
                        }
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
                        Some(PreVal::ImmI(i)) if !is_flt && (-1024..=1023).contains(&i) => {
                            Src::ImmI(i)
                        }
                        Some(PreVal::ImmU(u)) if !is_flt && u <= 1023 => Src::ImmI(u as i32),
                        Some(PreVal::Const(c)) if !matches!(s1_src, Src::Const(_)) => Src::Const(c),
                        Some(v2) => {
                            let r = load_val_to_reg(
                                v2,
                                PREAMBLE_SCRATCH_BASE + 1,
                                gpos,
                                &pinned,
                                &mut pool,
                                &mut new_preamble,
                                &mut pending_stcs,
                                &mut pre_vals,
                                &mut imm_shared_cache,
                                &mut need_sy,
                                &mut need_ss_alu,
                                &mut need_ss_sfu,
                                &mut need_ss_scratch,
                            );
                            pinned.push(r);
                            Src::Reg(r)
                        }
                    };

                    let Some(r_dst) = alloc_shared(
                        1,
                        gpos,
                        &pinned,
                        &mut pool,
                        &mut new_preamble,
                        &mut pending_stcs,
                        &mut pre_vals,
                        &mut imm_shared_cache,
                        &mut need_sy,
                        &mut need_ss_alu,
                        &mut need_ss_sfu,
                        &mut need_ss_scratch,
                    ) else {
                        continue;
                    };

                    let dst_c = next_const_comp;
                    next_const_comp += 1;
                    hoisted_alu_count += 1;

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
                    if need_sy && (matches!(s1_src, Src::Const(_)) || matches!(s2_src, Src::Const(_)))
                    {
                        alu.flags.sy = true;
                        need_sy = false;
                    }
                    if need_ss_sfu {
                        alu.flags.ss = true;
                        need_ss_sfu = false;
                    }
                    new_preamble.push(alu);
                    need_ss_alu = true;
                    pending_stcs.push((dst_c, r_dst));

                    pool.bind_owner(r_dst, dst_id, Some(dst_c), ssa_last_use[dst_id as usize], used_by_body[dst_id as usize]);
                    hoisted_scalar_const.insert(dst_id, dst_c);
                    pre_vals.insert(dst_id, PreVal::Shared(r_dst));
                    hoisted_indices.insert((bi, ii));
                }

                // Hoist verified uniform 32-bit Cat4 SFU ops (`rcp`, `rsq`, `log2`, `exp2`, `sin`, `cos`, `sqrt`)!
                Op::Cat4 {
                    op,
                    full: true,
                    dst_conv: false,
                    src,
                    src_mod,
                } if is_safe_preamble_cat4(*op)
                    && ssa_info.comps == 1
                    && hoisted_alu_count < 128
                    && next_const_comp < max_const_comp =>
                {
                    let Some((v1, d1)) = resolve_pre(*src, &pre_vals) else { continue };
                    if !d1 {
                        continue;
                    }
                    let mut pinned: Vec<Reg> = Vec::with_capacity(2);
                    if let PreVal::Shared(r) = v1 {
                        pinned.push(r);
                    }
                    let sm = *src_mod;
                    // Adreno Cat4 SFU forbids Const/Imm/Flut operands (`ir3.c:1908`) and
                    // requires `(dst is Shared) == (src is Shared)`, so ALWAYS materialize
                    // the source into a SharedFull GPR first!
                    let r_src = load_val_to_reg(
                        v1,
                        PREAMBLE_SCRATCH_BASE,
                        gpos,
                        &pinned,
                        &mut pool,
                        &mut new_preamble,
                        &mut pending_stcs,
                        &mut pre_vals,
                        &mut imm_shared_cache,
                        &mut need_sy,
                        &mut need_ss_alu,
                        &mut need_ss_sfu,
                        &mut need_ss_scratch,
                    );
                    pinned.push(r_src);
                    let s_src = Src::Reg(r_src);
                    let Some(r_dst) = alloc_shared(
                        1,
                        gpos,
                        &pinned,
                        &mut pool,
                        &mut new_preamble,
                        &mut pending_stcs,
                        &mut pre_vals,
                        &mut imm_shared_cache,
                        &mut need_sy,
                        &mut need_ss_alu,
                        &mut need_ss_sfu,
                        &mut need_ss_scratch,
                    ) else {
                        continue;
                    };

                    let dst_c = next_const_comp;
                    next_const_comp += 1;
                    hoisted_alu_count += 1;

                    let mut sfu = Instr::new(
                        Dst::Reg(r_dst),
                        Op::Cat4 {
                            op: *op,
                            full: true,
                            dst_conv: false,
                            src: s_src,
                            src_mod: sm,
                        },
                    );
                    sfu.flags.sat = ins.flags.sat;
                    if need_sy && matches!(s_src, Src::Const(_)) {
                        sfu.flags.sy = true;
                        need_sy = false;
                    }
                    // Scalar ALU -> Cat4 SFU and SFU -> SFU require `(ss)` directly on Cat4!
                    if need_ss_alu || need_ss_sfu {
                        sfu.flags.ss = true;
                        need_ss_alu = false;
                    }
                    new_preamble.push(sfu);
                    need_ss_sfu = true;
                    pending_stcs.push((dst_c, r_dst));

                    pool.bind_owner(r_dst, dst_id, Some(dst_c), ssa_last_use[dst_id as usize], used_by_body[dst_id as usize]);
                    hoisted_scalar_const.insert(dst_id, dst_c);
                    pre_vals.insert(dst_id, PreVal::Shared(r_dst));
                    hoisted_indices.insert((bi, ii));
                }

                // Hoist uniform 32-bit Scalar ALU Cat3 ops (`SelB32`/`SelS32`),
                // full-uniform `MadF32` expanded to Scalar ALU `MulF` + `AddF`
                // (Adreno Scalar ALU does NOT support `mad.*`!), or partial `mad.f32(u1, u2, div_s3)`.
                Op::Cat3 {
                    op,
                    src1,
                    mod1,
                    src2,
                    mod2,
                    src3,
                    mod3,
                } if (is_safe_scalar_cat3(*op) || *op == Cat3Op::MadF32)
                    && ssa_info.comps == 1 =>
                {
                    if let (Some((v1, d1)), Some((v2, d2)), Some((v3, d3))) = (
                        resolve_pre(*src1, &pre_vals),
                        resolve_pre(*src2, &pre_vals),
                        resolve_pre(*src3, &pre_vals),
                    ) {
                        if !(d1 || d2 || d3)
                            || hoisted_alu_count >= 128
                            || next_const_comp >= max_const_comp
                        {
                            continue;
                        }
                        let mut pinned: Vec<Reg> = Vec::with_capacity(4);
                        for v in [v1, v2, v3] {
                            if let PreVal::Shared(r) = v {
                                pinned.push(r);
                            }
                        }

                        if *op == Cat3Op::MadF32 {
                            // Expand `mad.f32(a, b, c)` -> Scalar ALU `mul.f r_dst, a, b`
                            // followed by `add.f r_dst, r_dst, c` (matching `ir3_compiler_nir.c:738`).
                            let mut m1 = if *mod1 { SrcMod::Neg } else { SrcMod::None };
                            let s1_src = match v1 {
                                PreVal::ImmU(u) if f32_bits_to_flut(u).is_some() => {
                                    let (k, neg) = f32_bits_to_flut(u).unwrap();
                                    if neg {
                                        m1 = m1.combine_neg();
                                    }
                                    Src::Flut(k)
                                }
                                PreVal::Const(c) => Src::Const(c),
                                _ => {
                                    let r = load_val_to_reg(
                                        v1,
                                        PREAMBLE_SCRATCH_BASE,
                                        gpos,
                                        &pinned,
                                        &mut pool,
                                        &mut new_preamble,
                                        &mut pending_stcs,
                                        &mut pre_vals,
                                        &mut imm_shared_cache,
                                        &mut need_sy,
                                        &mut need_ss_alu,
                                        &mut need_ss_sfu,
                                        &mut need_ss_scratch,
                                    );
                                    pinned.push(r);
                                    Src::Reg(r)
                                }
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
                                PreVal::Const(c) if !matches!(s1_src, Src::Const(_)) => {
                                    Src::Const(c)
                                }
                                _ => {
                                    let r = load_val_to_reg(
                                        v2,
                                        PREAMBLE_SCRATCH_BASE + 1,
                                        gpos,
                                        &pinned,
                                        &mut pool,
                                        &mut new_preamble,
                                        &mut pending_stcs,
                                        &mut pre_vals,
                                        &mut imm_shared_cache,
                                        &mut need_sy,
                                        &mut need_ss_alu,
                                        &mut need_ss_sfu,
                                        &mut need_ss_scratch,
                                    );
                                    pinned.push(r);
                                    Src::Reg(r)
                                }
                            };
                            let mut m3 = if *mod3 { SrcMod::Neg } else { SrcMod::None };
                            let s3_src = match v3 {
                                PreVal::ImmU(u) if f32_bits_to_flut(u).is_some() => {
                                    let (k, neg) = f32_bits_to_flut(u).unwrap();
                                    if neg {
                                        m3 = m3.combine_neg();
                                    }
                                    Src::Flut(k)
                                }
                                PreVal::Const(c) => Src::Const(c),
                                _ => {
                                    let r = load_val_to_reg(
                                        v3,
                                        PREAMBLE_SCRATCH_BASE + 2,
                                        gpos,
                                        &pinned,
                                        &mut pool,
                                        &mut new_preamble,
                                        &mut pending_stcs,
                                        &mut pre_vals,
                                        &mut imm_shared_cache,
                                        &mut need_sy,
                                        &mut need_ss_alu,
                                        &mut need_ss_sfu,
                                        &mut need_ss_scratch,
                                    );
                                    pinned.push(r);
                                    Src::Reg(r)
                                }
                            };

                            let Some(r_dst) = alloc_shared(
                                1,
                                gpos,
                                &pinned,
                                &mut pool,
                                &mut new_preamble,
                                &mut pending_stcs,
                                &mut pre_vals,
                                &mut imm_shared_cache,
                                &mut need_sy,
                                &mut need_ss_alu,
                                &mut need_ss_sfu,
                                &mut need_ss_scratch,
                            ) else {
                                continue;
                            };

                            let dst_c = next_const_comp;
                            next_const_comp += 1;
                            hoisted_alu_count += 2;

                            let mut mul = Instr::new(
                                Dst::Reg(r_dst),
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
                            if need_sy
                                && (matches!(s1_src, Src::Const(_))
                                    || matches!(s2_src, Src::Const(_)))
                            {
                                mul.flags.sy = true;
                                need_sy = false;
                            }
                            if need_ss_sfu {
                                mul.flags.ss = true;
                                need_ss_sfu = false;
                            }
                            new_preamble.push(mul);

                            let mut add = Instr::new(
                                Dst::Reg(r_dst),
                                Op::Cat2 {
                                    op: Cat2Op::AddF,
                                    full: true,
                                    dst_conv: false,
                                    cond: HwCond::Lt,
                                    src1: Src::Reg(r_dst),
                                    mod1: SrcMod::None,
                                    src2: s3_src,
                                    mod2: m3,
                                },
                            );
                            add.flags.sat = ins.flags.sat;
                            if need_sy && matches!(s3_src, Src::Const(_)) {
                                add.flags.sy = true;
                                need_sy = false;
                            }
                            new_preamble.push(add);
                            need_ss_alu = true;
                            pending_stcs.push((dst_c, r_dst));

                            pool.bind_owner(
                                r_dst,
                                dst_id,
                                Some(dst_c),
                                ssa_last_use[dst_id as usize],
                                used_by_body[dst_id as usize],
                            );
                            hoisted_scalar_const.insert(dst_id, dst_c);
                            pre_vals.insert(dst_id, PreVal::Shared(r_dst));
                            hoisted_indices.insert((bi, ii));
                            continue;
                        }

                        // Cat3 src1 and src3 can directly read `Const` (one const per instr),
                        // while `src2` MUST be a GPR (`SharedFull`).
                        let s1_src = match v1 {
                            PreVal::Const(c) => Src::Const(c),
                            _ => {
                                let r = load_val_to_reg(
                                    v1,
                                    PREAMBLE_SCRATCH_BASE,
                                    gpos,
                                    &pinned,
                                    &mut pool,
                                    &mut new_preamble,
                                    &mut pending_stcs,
                                    &mut pre_vals,
                                    &mut imm_shared_cache,
                                    &mut need_sy,
                                    &mut need_ss_alu,
                                    &mut need_ss_sfu,
                                    &mut need_ss_scratch,
                                );
                                pinned.push(r);
                                Src::Reg(r)
                            }
                        };
                        let r_s1 = load_val_to_reg(
                            v2,
                            PREAMBLE_SCRATCH_BASE + 1,
                            gpos,
                            &pinned,
                            &mut pool,
                            &mut new_preamble,
                            &mut pending_stcs,
                            &mut pre_vals,
                            &mut imm_shared_cache,
                            &mut need_sy,
                            &mut need_ss_alu,
                            &mut need_ss_sfu,
                            &mut need_ss_scratch,
                        );
                        pinned.push(r_s1);
                        let s3_src = match v3 {
                            PreVal::Const(c) if !matches!(s1_src, Src::Const(_)) => Src::Const(c),
                            _ => {
                                let r = load_val_to_reg(
                                    v3,
                                    PREAMBLE_SCRATCH_BASE + 2,
                                    gpos,
                                    &pinned,
                                    &mut pool,
                                    &mut new_preamble,
                                    &mut pending_stcs,
                                    &mut pre_vals,
                                    &mut imm_shared_cache,
                                    &mut need_sy,
                                    &mut need_ss_alu,
                                    &mut need_ss_sfu,
                                    &mut need_ss_scratch,
                                );
                                pinned.push(r);
                                Src::Reg(r)
                            }
                        };

                        let Some(r_dst) = alloc_shared(
                            1,
                            gpos,
                            &pinned,
                            &mut pool,
                            &mut new_preamble,
                            &mut pending_stcs,
                            &mut pre_vals,
                            &mut imm_shared_cache,
                            &mut need_sy,
                            &mut need_ss_alu,
                            &mut need_ss_sfu,
                            &mut need_ss_scratch,
                        ) else {
                            continue;
                        };

                        let dst_c = next_const_comp;
                        next_const_comp += 1;
                        hoisted_alu_count += 1;

                        let mut alu = Instr::new(
                            Dst::Reg(r_dst),
                            Op::Cat3 {
                                op: *op,
                                src1: s1_src,
                                mod1: *mod1,
                                src2: Src::Reg(r_s1),
                                mod2: *mod2,
                                src3: s3_src,
                                mod3: *mod3,
                            },
                        );
                        alu.flags.sat = ins.flags.sat;
                        if need_sy
                            && (matches!(s1_src, Src::Const(_)) || matches!(s3_src, Src::Const(_)))
                        {
                            alu.flags.sy = true;
                            need_sy = false;
                        }
                        if need_ss_sfu {
                            alu.flags.ss = true;
                            need_ss_sfu = false;
                        }
                        new_preamble.push(alu);
                        need_ss_alu = true;
                        pending_stcs.push((dst_c, r_dst));

                        pool.bind_owner(r_dst, dst_id, Some(dst_c), ssa_last_use[dst_id as usize], used_by_body[dst_id as usize]);
                        hoisted_scalar_const.insert(dst_id, dst_c);
                        pre_vals.insert(dst_id, PreVal::Shared(r_dst));
                        hoisted_indices.insert((bi, ii));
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
                            if hoisted_alu_count >= 128 || next_const_comp >= max_const_comp {
                                continue;
                            }
                            let mut pinned: Vec<Reg> = Vec::with_capacity(3);
                            if let PreVal::Shared(r) = v1 {
                                pinned.push(r);
                            }
                            if let PreVal::Shared(r) = v2 {
                                pinned.push(r);
                            }

                            let mut m1 = if *mod1 { SrcMod::Neg } else { SrcMod::None };
                            let s1_src = match v1 {
                                PreVal::ImmU(u) if f32_bits_to_flut(u).is_some() => {
                                    let (k, neg) = f32_bits_to_flut(u).unwrap();
                                    if neg {
                                        m1 = m1.combine_neg();
                                    }
                                    Src::Flut(k)
                                }
                                PreVal::Const(sc) => Src::Const(sc),
                                _ => {
                                    let r = load_val_to_reg(
                                        v1,
                                        PREAMBLE_SCRATCH_BASE,
                                        gpos,
                                        &pinned,
                                        &mut pool,
                                        &mut new_preamble,
                                        &mut pending_stcs,
                                        &mut pre_vals,
                                        &mut imm_shared_cache,
                                        &mut need_sy,
                                        &mut need_ss_alu,
                                        &mut need_ss_sfu,
                                        &mut need_ss_scratch,
                                    );
                                    pinned.push(r);
                                    Src::Reg(r)
                                }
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
                                PreVal::Const(sc) if !matches!(s1_src, Src::Const(_)) => {
                                    Src::Const(sc)
                                }
                                _ => {
                                    let r = load_val_to_reg(
                                        v2,
                                        PREAMBLE_SCRATCH_BASE + 1,
                                        gpos,
                                        &pinned,
                                        &mut pool,
                                        &mut new_preamble,
                                        &mut pending_stcs,
                                        &mut pre_vals,
                                        &mut imm_shared_cache,
                                        &mut need_sy,
                                        &mut need_ss_alu,
                                        &mut need_ss_sfu,
                                        &mut need_ss_scratch,
                                    );
                                    pinned.push(r);
                                    Src::Reg(r)
                                }
                            };

                            let Some(r_prod) = alloc_shared(
                                1,
                                gpos,
                                &pinned,
                                &mut pool,
                                &mut new_preamble,
                                &mut pending_stcs,
                                &mut pre_vals,
                                &mut imm_shared_cache,
                                &mut need_sy,
                                &mut need_ss_alu,
                                &mut need_ss_sfu,
                                &mut need_ss_scratch,
                            ) else {
                                continue;
                            };

                            let c = next_const_comp;
                            next_const_comp += 1;
                            hoisted_alu_count += 1;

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
                            if need_sy
                                && (matches!(s1_src, Src::Const(_))
                                    || matches!(s2_src, Src::Const(_)))
                            {
                                mul.flags.sy = true;
                                need_sy = false;
                            }
                            if need_ss_sfu {
                                mul.flags.ss = true;
                                need_ss_sfu = false;
                            }
                            new_preamble.push(mul);
                            need_ss_alu = true;
                            pending_stcs.push((c, r_prod));
                            // Product is consumed only in main shader via `c`, so free after flush.
                            pool.bind_owner(r_prod, u32::MAX, Some(c), 0, true);
                            hoisted_mad_prods.insert(key, c);
                            c
                        };
                        hoisted_mad_to_add.insert((bi, ii), dst_c);
                    }
                }

                _ => {}
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 3: Preamble 32-bit Immediate Constant Pool!
    // Collect non-FLUT, non-imm11 32-bit immediates read by remaining Cat2/Cat3/Cat4
    // AND small immediates (`u <= 1023`) read by 32-bit Cat3 `src1`/`src3` (which
    // cannot encode inline `#imm11` in hardware, e.g. `sel.b32`/`madsh.m16`), and
    // upload them via batched `mov r49.*` + `stc.u32`.
    // -------------------------------------------------------------------------
    let mut alu_read_ssa: HashSet<u32> = HashSet::new();
    let mut cat3_imm_ssa: HashSet<u32> = HashSet::new();
    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            if hoisted_indices.contains(&(bi, ii)) {
                continue;
            }
            match &ins.op {
                Op::Cat2 { src1, src2, .. } => {
                    if let Src::Ssa(SsaId(id)) = *src1 {
                        alu_read_ssa.insert(id);
                    }
                    if let Src::Ssa(SsaId(id)) = *src2 {
                        alu_read_ssa.insert(id);
                    }
                }
                Op::Cat3 { op, src1, src2, src3, .. } => {
                    let is_32bit_non_fmad = matches!(
                        op,
                        Cat3Op::SelB32
                            | Cat3Op::SelS32
                            | Cat3Op::MadU24
                            | Cat3Op::MadS24
                            | Cat3Op::MadshM16
                            | Cat3Op::MadshU16
                            | Cat3Op::SadS32
                    );
                    if let Src::Ssa(SsaId(id)) = *src1 {
                        alu_read_ssa.insert(id);
                        if is_32bit_non_fmad {
                            cat3_imm_ssa.insert(id);
                        }
                    }
                    if let Src::Ssa(SsaId(id)) = *src2 {
                        alu_read_ssa.insert(id);
                    }
                    if let Src::Ssa(SsaId(id)) = *src3 {
                        alu_read_ssa.insert(id);
                        if is_32bit_non_fmad {
                            cat3_imm_ssa.insert(id);
                        }
                    }
                }
                Op::Cat4 { src, .. } => {
                    if let Src::Ssa(SsaId(id)) = *src {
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
    let mut cat3_small_imm_ssa: HashMap<u32, u32> = HashMap::new();
    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            if hoisted_indices.contains(&(bi, ii)) {
                continue;
            }
            let Dst::Ssa(SsaId(dst_id)) = ins.dst else { continue };
            if !alu_read_ssa.contains(&dst_id) || shader.ssa[dst_id as usize].file != RegFile::Full
            {
                continue;
            }
            if let Op::Mov {
                src_ty,
                dst_ty,
                src: Src::ImmU(u),
                round: 0,
            } = ins.op
            {
                if src_ty == dst_ty && !dst_ty.is_half() {
                    if u > 1023 && !is_f32_flut(u) {
                        imm_ssa_to_val.insert(dst_id, u);
                        if !imm_to_const.contains_key(&u) && imm_pool_order.len() < 48 {
                            imm_to_const.insert(u, 0);
                            imm_pool_order.push(u);
                        }
                    } else if u <= 1023
                        && cat3_imm_ssa.contains(&dst_id)
                        && !new_preamble.is_empty()
                    {
                        cat3_small_imm_ssa.insert(dst_id, u);
                        if !imm_to_const.contains_key(&u) && imm_pool_order.len() < 48 {
                            imm_to_const.insert(u, 0);
                            imm_pool_order.push(u);
                        }
                    }
                }
            }
        }
    }

    let emit_imm_pool = !imm_pool_order.is_empty()
        && (!new_preamble.is_empty() || imm_pool_order.len() >= 3)
        && (next_const_comp + imm_pool_order.len() as u16) <= max_const_comp;

    if emit_imm_pool {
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
        if !uncached.is_empty() && !need_ss_scratch {
            let chunk = uncached.len().min(4);
            let base_c = next_const_comp;
            next_const_comp += chunk as u16;
            for k in 0..chunk {
                let u = uncached[k];
                imm_to_const.insert(u, base_c + k as u16);
                let r = Reg::shared_full(PREAMBLE_SCRATCH_BASE + k as u16);
                let mut mv = Instr::new(
                    Dst::Reg(r),
                    Op::Mov {
                        src_ty: HwType::U32,
                        dst_ty: HwType::U32,
                        src: Src::ImmU(u),
                        round: 0,
                    },
                );
                if need_ss_sfu {
                    mv.flags.ss = true;
                    need_ss_sfu = false;
                }
                new_preamble.push(mv);
                need_ss_alu = true;
                pending_stcs.push((base_c + k as u16, r));
            }
            idx = chunk;
        }

        flush_pending_stcs(
            &mut new_preamble,
            &mut pending_stcs,
            &mut need_sy,
            &mut need_ss_alu,
            &mut need_ss_sfu,
            &mut need_ss_scratch,
        );

        while idx < uncached.len() {
            let chunk = (uncached.len() - idx).min(4);
            let base_c = next_const_comp;
            next_const_comp += chunk as u16;
            if need_ss_scratch {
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
            need_ss_scratch = true;
            idx += chunk;
        }
    } else {
        flush_pending_stcs(
            &mut new_preamble,
            &mut pending_stcs,
            &mut need_sy,
            &mut need_ss_alu,
            &mut need_ss_sfu,
            &mut need_ss_scratch,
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

    // Final Pass: Rewrite hoisted instructions, their Splits, partial MadF32->AddF,
    // and pooled Imms into `Const` operands.
    for (bi, b) in shader.blocks.iter_mut().enumerate() {
        for (ii, ins) in b.instrs.iter_mut().enumerate() {
            if let Some(&dst_c) = hoisted_mad_to_add.get(&(bi, ii)) {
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
            if hoisted_indices.contains(&(bi, ii)) {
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
                if let Op::Cat3 { op, src1, src3, .. } = &mut ins.op {
                    let is_32bit_non_fmad = matches!(
                        op,
                        Cat3Op::SelB32
                            | Cat3Op::SelS32
                            | Cat3Op::MadU24
                            | Cat3Op::MadS24
                            | Cat3Op::MadshM16
                            | Cat3Op::MadshU16
                            | Cat3Op::SadS32
                    );
                    if is_32bit_non_fmad {
                        if let Src::Ssa(SsaId(id)) = *src1 {
                            if let Some(&u) = cat3_small_imm_ssa.get(&id) {
                                if let Some(&c) = imm_to_const.get(&u) {
                                    *src1 = Src::Const(c);
                                }
                            }
                        }
                        if let Src::Ssa(SsaId(id)) = *src3 {
                            if let Some(&u) = cat3_small_imm_ssa.get(&id) {
                                if let Some(&c) = imm_to_const.get(&u) {
                                    *src3 = Src::Const(c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Strip dead rewritten intermediate `Mov(Const)` ops before scanning live
    // body constant references so `compact_preamble_consts` drops dead `stc.u32`s!
    crate::opt::dce(shader);

    // Compact scalar `stc.u32` constant slots in `[ldc_k_end .. next_const_comp)`
    // by dropping dead intermediate stores that are never read by the shader body
    // or by later preamble instructions (dramatically shrinks `constlen` and preamble size!).
    let final_next_const = compact_preamble_consts(
        shader,
        &mut new_preamble,
        ldc_k_end,
        next_const_comp,
    );
    if final_next_const > 0 {
        shader.record_const_comp(final_next_const - 1);
    }
    let a1_preamble = materialize_stc_a1_addrs(new_preamble);
    let legalized_preamble = legalize_preamble_sync(a1_preamble);
    shader.preamble_instrs.extend(legalized_preamble);
    shader.has_early_preamble = true;
}

/// Insert `mova1.u` before any `Op::Stc` targeting `c[256..]` and split any
/// `Op::Stc` straddling a 256-dword page boundary so `#const-dst-a1` always
/// encodes `c[a1.x + (dst & 0xff)]` without wrapping.
fn materialize_stc_a1_addrs(instrs: Vec<Instr>) -> Vec<Instr> {
    let mut out = Vec::with_capacity(instrs.len() + 8);
    let mut cur_a1: Option<u16> = None;

    for ins in instrs {
        match ins.op {
            Op::Mov {
                src: Src::ImmU(v), ..
            } if matches!(ins.dst, Dst::Reg(Reg { file: RegFile::Addr, idx: 1 })) => {
                cur_a1 = Some(v as u16);
                out.push(ins);
            }
            Op::Stc {
                ty,
                size,
                dst_const,
                src: Src::Reg(sr),
            } => {
                let mut done: u16 = 0;
                let total = size as u16;
                while done < total {
                    let c = dst_const + done;
                    let page_rem = 256u16 - (c & 0xff);
                    let chunk = (total - done).min(page_rem);
                    if c >= MAX_DIRECT_STC_COMP {
                        let page = c & !0xff;
                        if cur_a1 != Some(page) {
                            emit_mova1_u(&mut out, page);
                            cur_a1 = Some(page);
                        }
                    }
                    let mut stc = Instr::new(
                        Dst::None,
                        Op::Stc {
                            ty,
                            size: chunk as u8,
                            dst_const: c,
                            src: Src::Reg(sr.offset(done)),
                        },
                    );
                    if done == 0 {
                        stc.flags = ins.flags;
                    }
                    out.push(stc);
                    done += chunk;
                }
            }
            _ => {
                if matches!(ins.dst, Dst::Reg(Reg { file: RegFile::Addr, .. })) {
                    cur_a1 = None;
                }
                out.push(ins);
            }
        }
    }
    out
}

/// Eliminate dead preamble `stc.u32` lanes in `[compact_start .. orig_end)` that are
/// never read by the shader body or preamble, and compact live slots densely so
/// `constlen` and preamble instruction count stay minimal.
fn compact_preamble_consts(
    shader: &mut Shader,
    preamble: &mut Vec<Instr>,
    compact_start: u16,
    orig_end: u16,
) -> u16 {
    if compact_start >= orig_end {
        return orig_end;
    }

    let mut used: HashSet<u16> = HashSet::new();
    for b in &shader.blocks {
        for ins in &b.instrs {
            ins.for_each_src(|s| {
                if let Src::Const(c) = s {
                    if c >= compact_start && c < orig_end {
                        used.insert(c);
                    }
                }
            });
        }
    }
    for ins in preamble.iter() {
        ins.for_each_src(|s| {
            if let Src::Const(c) = s {
                if c >= compact_start && c < orig_end {
                    used.insert(c);
                }
            }
        });
    }

    // Assign compacted dense slots in original ascending order (preserving contiguous runs!).
    let mut live_sorted: Vec<u16> = used.into_iter().collect();
    live_sorted.sort_unstable();
    let mut remap: HashMap<u16, u16> = HashMap::with_capacity(live_sorted.len());
    let mut cursor = compact_start;
    for old_c in live_sorted {
        remap.insert(old_c, cursor);
        cursor += 1;
    }

    if cursor == orig_end {
        return orig_end;
    }

    // Rewrite & shrink `Op::Stc` instructions in `preamble`, plus any `Src::Const` reads.
    let mut compacted: Vec<Instr> = Vec::with_capacity(preamble.len());
    for mut ins in std::mem::take(preamble) {
        if let Op::Stc {
            ty,
            size,
            dst_const,
            src: Src::Reg(sr),
        } = ins.op
        {
            if dst_const >= compact_start && dst_const < orig_end {
                let mut k = 0u16;
                while k < size as u16 {
                    let old_c = dst_const + k;
                    let Some(&new_c0) = remap.get(&old_c) else {
                        k += 1;
                        continue;
                    };
                    let mut run = 1u16;
                    while (k + run) < size as u16
                        && remap.get(&(dst_const + k + run)) == Some(&(new_c0 + run))
                    {
                        run += 1;
                    }
                    compacted.push(Instr::new(
                        Dst::None,
                        Op::Stc {
                            ty,
                            size: run as u8,
                            dst_const: new_c0,
                            src: Src::Reg(sr.offset(k)),
                        },
                    ));
                    k += run;
                }
                continue;
            }
        }
        ins.for_each_src_mut(|s| {
            if let Src::Const(c) = *s {
                if let Some(&nc) = remap.get(&c) {
                    *s = Src::Const(nc);
                }
            }
        });
        compacted.push(ins);
    }
    *preamble = compacted;

    // Rewrite `Src::Const` in shader body blocks.
    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            ins.for_each_src_mut(|s| {
                if let Src::Const(c) = *s {
                    if let Some(&nc) = remap.get(&c) {
                        *s = Src::Const(nc);
                    }
                }
            });
        }
    }

    cursor
}

/// Exact Adreno A7xx/A8xx Early Preamble scoreboard legalizer.
///
/// Tracks every shared register (`r48.x..r55.w`), `a1.x`, and constant slot (`c[0..2048]`)
/// for RAW, WAW, and WAR hazards across `ldc.u`, `ldc.k`, `stc.u32`, `Cat4` SFU, `mova1.u`,
/// and Scalar ALU (`mov`/`Cat2`/`Cat3`). Inserts `(ss)` / `(sy)` directly on Cat1–Cat4
/// instructions or emits `(ss)nop` strictly before Cat6 instructions (which lack an `(ss)` bit).
fn legalize_preamble_sync(raw_instrs: Vec<Instr>) -> Vec<Instr> {
    const SH_SLOTS: usize = 32; // r48.x..r55.w (idx 192..224)
    const MAX_CONSTS: usize = 2048;

    #[inline(always)]
    fn sh_slot(r: Reg) -> Option<usize> {
        if matches!(r.file, RegFile::SharedFull | RegFile::SharedHalf) && r.idx >= 48 * 4 {
            let s = (r.idx - 48 * 4) as usize;
            if s < SH_SLOTS {
                return Some(s);
            }
        }
        None
    }

    let mut needs_sy_reg = [false; SH_SLOTS];
    let mut needs_ss_reg = [false; SH_SLOTS];
    let mut needs_ss_scalar_reg = [false; SH_SLOTS];
    let mut needs_ss_war = [false; SH_SLOTS];
    let mut needs_ss_scalar_war = [false; SH_SLOTS];
    let mut needs_ss_a1 = false;
    let mut needs_ss_a1_war = false;
    let mut needs_sy_a1_war = false;
    let mut needs_sy_const = vec![false; MAX_CONSTS];
    let mut needs_ss_const = vec![false; MAX_CONSTS];

    let apply_ss = |needs_ss_reg: &mut [bool; SH_SLOTS],
                    needs_ss_scalar_reg: &mut [bool; SH_SLOTS],
                    needs_ss_war: &mut [bool; SH_SLOTS],
                    needs_ss_scalar_war: &mut [bool; SH_SLOTS],
                    needs_ss_a1: &mut bool,
                    needs_ss_a1_war: &mut bool,
                    needs_ss_const: &mut [bool]| {
        needs_ss_reg.fill(false);
        needs_ss_scalar_reg.fill(false);
        needs_ss_war.fill(false);
        needs_ss_scalar_war.fill(false);
        *needs_ss_a1 = false;
        *needs_ss_a1_war = false;
        needs_ss_const.fill(false);
    };

    let apply_sy = |needs_sy_reg: &mut [bool; SH_SLOTS],
                    needs_sy_a1_war: &mut bool,
                    needs_sy_const: &mut [bool]| {
        needs_sy_reg.fill(false);
        *needs_sy_a1_war = false;
        needs_sy_const.fill(false);
    };

    let mut out = Vec::with_capacity(raw_instrs.len() + 8);
    for mut ins in raw_instrs {
        // Strip legacy ad-hoc sync nops & flags; re-synthesize exact minimal sync.
        if matches!(ins.op, Op::Nop) {
            continue;
        }
        ins.flags.ss = false;
        ins.flags.sy = false;

        let is_cat6 = matches!(
            ins.op,
            Op::Ldc { .. } | Op::LdcK { .. } | Op::Stc { .. } | Op::Stsc { .. }
        );
        let is_scalar_alu = matches!(
            ins.op,
            Op::Mov { .. } | Op::Cat2 { .. } | Op::Cat3 { .. }
        ) && matches!(ins.dst, Dst::Reg(r) if sh_slot(r).is_some());

        let mut req_sy = false;
        let mut req_ss = false;

        // 1. Source RAW checks.
        ins.for_each_src(|s| match s {
            Src::Reg(r) => {
                let comps = match ins.op {
                    Op::Stc { size, .. } => size as u16,
                    _ => 1,
                };
                for c in 0..comps {
                    if let Some(slot) = sh_slot(r.offset(c)) {
                        if needs_sy_reg[slot] {
                            req_sy = true;
                        }
                        if needs_ss_reg[slot] {
                            req_ss = true;
                        }
                        if needs_ss_scalar_reg[slot] {
                            req_ss = true;
                        }
                    }
                }
            }
            Src::Const(c) => {
                let ci = c as usize;
                if ci < MAX_CONSTS {
                    if needs_sy_const[ci] {
                        req_sy = true;
                    }
                    if needs_ss_const[ci] {
                        req_ss = true;
                    }
                }
            }
            _ => {}
        });

        // Special implicit `a1.x` & const-file checks.
        match ins.op {
            Op::LdcK {
                dst_const_comp,
                load_size,
                ..
            } => {
                if needs_ss_a1 {
                    req_ss = true;
                }
                let c0 = dst_const_comp as usize;
                let c1 = (c0 + (load_size as usize) * 4).min(MAX_CONSTS);
                for ci in c0..c1 {
                    if needs_sy_const[ci] {
                        req_sy = true;
                    }
                    if needs_ss_const[ci] {
                        req_ss = true;
                    }
                }
            }
            Op::Stc {
                dst_const, size, ..
            } => {
                if dst_const >= MAX_DIRECT_STC_COMP && needs_ss_a1 {
                    req_ss = true;
                }
                let c0 = dst_const as usize;
                let c1 = (c0 + size as usize).min(MAX_CONSTS);
                for ci in c0..c1 {
                    if needs_sy_const[ci] {
                        req_sy = true;
                    }
                    if needs_ss_const[ci] {
                        req_ss = true;
                    }
                }
            }
            Op::Mov { .. } if matches!(ins.dst, Dst::Reg(Reg { file: RegFile::Addr, .. })) => {
                if needs_ss_a1 || needs_ss_a1_war {
                    req_ss = true;
                }
                if needs_sy_a1_war {
                    req_sy = true;
                }
            }
            _ => {}
        }

        // 2. Destination WAW & WAR checks.
        if let Dst::Reg(dr) = ins.dst {
            let comps = ins.dst_comps.max(1) as u16;
            for c in 0..comps {
                if let Some(slot) = sh_slot(dr.offset(c)) {
                    if needs_sy_reg[slot] {
                        req_sy = true;
                    }
                    if needs_ss_reg[slot] || needs_ss_war[slot] {
                        req_ss = true;
                    }
                    if needs_ss_scalar_reg[slot] || needs_ss_scalar_war[slot] {
                        req_ss = true;
                    }
                }
            }
        }

        // 3. Emit required `(ss)` / `(sy)` sync.
        if req_ss {
            if is_cat6 {
                let mut nop = Instr::new(Dst::None, Op::Nop);
                nop.flags.ss = true;
                out.push(nop);
            } else {
                ins.flags.ss = true;
            }
            apply_ss(
                &mut needs_ss_reg,
                &mut needs_ss_scalar_reg,
                &mut needs_ss_war,
                &mut needs_ss_scalar_war,
                &mut needs_ss_a1,
                &mut needs_ss_a1_war,
                &mut needs_ss_const,
            );
        }
        if req_sy {
            ins.flags.sy = true;
            apply_sy(&mut needs_sy_reg, &mut needs_sy_a1_war, &mut needs_sy_const);
        }

        // 4. Update scoreboard state after issuing `ins`.
        match ins.op {
            Op::Ldc { comps, .. } => {
                if let Dst::Reg(dr) = ins.dst {
                    for c in 0..(comps as u16) {
                        if let Some(slot) = sh_slot(dr.offset(c)) {
                            needs_sy_reg[slot] = true;
                        }
                    }
                }
            }
            Op::LdcK {
                dst_const_comp,
                load_size,
                ..
            } => {
                let c0 = dst_const_comp as usize;
                let c1 = (c0 + (load_size as usize) * 4).min(MAX_CONSTS);
                for ci in c0..c1 {
                    needs_sy_const[ci] = true;
                }
                needs_sy_a1_war = true;
            }
            Op::Stc {
                dst_const,
                size,
                src: Src::Reg(sr),
                ..
            } => {
                let c0 = dst_const as usize;
                let c1 = (c0 + size as usize).min(MAX_CONSTS);
                for ci in c0..c1 {
                    needs_ss_const[ci] = true;
                }
                if dst_const >= MAX_DIRECT_STC_COMP {
                    needs_ss_a1_war = true;
                }
                for c in 0..(size as u16) {
                    if let Some(slot) = sh_slot(sr.offset(c)) {
                        needs_ss_war[slot] = true;
                    }
                }
            }
            Op::Cat4 { src, .. } => {
                if let Src::Reg(sr) = src {
                    if let Some(slot) = sh_slot(sr) {
                        needs_ss_war[slot] = true;
                    }
                }
                if let Dst::Reg(dr) = ins.dst {
                    if let Some(slot) = sh_slot(dr) {
                        needs_ss_reg[slot] = true;
                    }
                }
            }
            Op::Mov { .. } if matches!(ins.dst, Dst::Reg(Reg { file: RegFile::Addr, .. })) => {
                needs_ss_a1 = true;
            }
            _ if is_scalar_alu => {
                ins.for_each_src(|s| {
                    if let Src::Reg(sr) = s {
                        if let Some(slot) = sh_slot(sr) {
                            needs_ss_scalar_war[slot] = true;
                        }
                    }
                });
                if let Dst::Reg(dr) = ins.dst {
                    if let Some(slot) = sh_slot(dr) {
                        needs_ss_scalar_reg[slot] = true;
                    }
                }
            }
            _ => {}
        }

        out.push(ins);
    }

    out
}
