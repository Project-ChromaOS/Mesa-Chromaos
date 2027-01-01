// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Pure-SSA mid-end optimizations for Adreno A7xx / A8xx.
// - Copy propagation
// - Source modifier folding (`fneg`/`fabs`/`not` folded directly into Cat2/Cat4)
// - Destination `(sat)` folding
// - `mul.f + add.f -> mad.f32 / mad.f16` fusion
// - Small 11-bit immediate folding into Cat2 `#multisrc`
// - Reverse-liveness Dead Code Elimination (DCE)

use compiler::bindings::{
    FRAG_RESULT_DATA0, FRAG_RESULT_DATA7, MESA_SHADER_FRAGMENT,
    SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL, SYSTEM_VALUE_FRAG_COORD,
};
use ir_next_bindings::{ir3_compiler, ir3_shader_variant};

use crate::ir::{
    Cat2Op, Cat3Op, Cat5Desc, Cat5Op, Dst, Instr, Op, Reg, Shader, Src, SrcMod, SsaId,
};
use crate::isa::HwType;

pub fn optimize(shader: &mut Shader) {
    // Run two clean passes: split/collect simplify + copy-prop + fold +
    // abs-push into mul/rcp + mad-fuse + fsat folding + boolean branch opt + dce.
    for _ in 0..2 {
        simplify_split_collect(shader);
        copy_prop(shader);
        fold_modifiers_and_imms(shader);
        fold_abs_into_mul_rcp(shader);
        copy_prop(shader);
        fold_modifiers_and_imms(shader);
        fuse_mad(shader);
        fold_sat(shader);
        fold_bool_branch(shader);
        fold_ssbo_imm_offsets(shader);
        dce(shader);
    }
    hoist_loop_invariants(shader);
    trim_fragcoord_compmask(shader);
}

/// Fold `AddU(base, small_imm)` (`1..=127` elements) directly into Adreno A7xx/A8xx
/// hardware 7-bit `imm_offset` on 1D SSBO `LdibB`/`StibB` instructions, saving both
/// the address add ALU and its 6-cycle non-ALU delay window before Cat6!
fn fold_ssbo_imm_offsets(shader: &mut Shader) {
    let n = shader.ssa.len();
    // Map each SSA id to either a constant u32 or `(base_ssa, const_add_u32)`.
    let mut const_u32: Vec<Option<u32>> = vec![None; n];
    let mut add_imm: Vec<Option<(SsaId, u32)>> = vec![None; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
            match ins.op {
                Op::Mov {
                    src_ty: HwType::U32 | HwType::S32,
                    dst_ty: HwType::U32 | HwType::S32,
                    src: Src::ImmU(v),
                    round: 0,
                } if !ins.flags.sat => {
                    const_u32[did as usize] = Some(v);
                }
                Op::Mov {
                    src_ty: HwType::U32 | HwType::S32,
                    dst_ty: HwType::U32 | HwType::S32,
                    src: Src::ImmI(v),
                    round: 0,
                } if !ins.flags.sat && v >= 0 => {
                    const_u32[did as usize] = Some(v as u32);
                }
                _ => {}
            }
        }
    }
    let resolve_imm = |s: Src| -> Option<u32> {
        match s {
            Src::ImmU(v) => Some(v),
            Src::ImmI(v) if v >= 0 => Some(v as u32),
            Src::Ssa(SsaId(id)) => const_u32[id as usize],
            _ => None,
        }
    };
    for b in &shader.blocks {
        for ins in &b.instrs {
            let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
            if let Op::Cat2 {
                op: Cat2Op::AddU,
                full: true,
                dst_conv: false,
                src1,
                mod1: SrcMod::None,
                src2,
                mod2: SrcMod::None,
                ..
            } = ins.op
            {
                if let (Src::Ssa(base), Some(c)) = (src1, resolve_imm(src2)) {
                    if c > 0 && c <= 127 && const_u32[base.0 as usize].is_none() {
                        add_imm[did as usize] = Some((base, c));
                    }
                } else if let (Some(c), Src::Ssa(base)) = (resolve_imm(src1), src2) {
                    if c > 0 && c <= 127 && const_u32[base.0 as usize].is_none() {
                        add_imm[did as usize] = Some((base, c));
                    }
                }
            }
        }
    }
    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            match &mut ins.op {
                Op::LdibB {
                    dim: 1,
                    typed: false,
                    coord,
                    imm_offset,
                    ..
                }
                | Op::StibB {
                    dim: 1,
                    typed: false,
                    coord,
                    imm_offset,
                    ..
                } => {
                    if let Src::Ssa(SsaId(cid)) = *coord {
                        if let Some((base, c)) = add_imm[cid as usize] {
                            let total = (*imm_offset as u32) + c;
                            if total <= 127 {
                                *coord = Src::Ssa(base);
                                *imm_offset = total as u8;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Shrink `fragcoord_compmask` (and `SYSTEM_VALUE_FRAG_COORD` sysval width) to only
/// the channels actually read after DCE (e.g. `0x3` when only `.xy` is used, avoiding
/// wasted GRAS/RB `.zw` interpolation and 2 extra sysval registers on Adreno 830!).
fn trim_fragcoord_compmask(shader: &mut Shader) {
    if shader.stage != MESA_SHADER_FRAGMENT || shader.fragcoord_compmask == 0 {
        return;
    }
    let fc_slot = SYSTEM_VALUE_FRAG_COORD as u8;
    let Some(sv_idx) = shader
        .sysval_inputs
        .iter()
        .position(|&(slot, _, _)| slot == fc_slot)
    else {
        return;
    };
    let fc_regid = shader.sysval_inputs[sv_idx].1;
    let mut fc_ssa: Option<u32> = None;
    for b in &shader.blocks {
        for ins in &b.instrs {
            if matches!(ins.op, Op::Input { .. }) {
                if let Dst::Ssa(SsaId(id)) = ins.dst {
                    if let Some(r) = shader.ssa[id as usize].fixed_reg {
                        if r.file == crate::ir::RegFile::Full && r.idx == fc_regid as u16 {
                            fc_ssa = Some(id);
                            break;
                        }
                    }
                }
            }
        }
        if fc_ssa.is_some() {
            break;
        }
    }
    let Some(fc_id) = fc_ssa else { return };
    let mut mask = 0u8;
    let mut non_split = false;
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Op::Split {
                src: Src::Ssa(SsaId(sid)),
                comp,
            } = ins.op
            {
                if sid == fc_id && comp < 4 {
                    mask |= 1u8 << comp;
                }
            } else {
                ins.for_each_src(|s| {
                    if s == Src::Ssa(SsaId(fc_id)) {
                        non_split = true;
                    }
                });
            }
        }
    }
    if non_split || mask == 0 {
        return;
    }
    shader.fragcoord_compmask = mask;
    shader.sysval_inputs[sv_idx].2 = mask;
    if (mask & 0xc) == 0 && shader.ssa[fc_id as usize].comps > 2 {
        shader.ssa[fc_id as usize].comps = 2;
    }
}

/// Pure-SSA Loop-Invariant Code Motion (LICM):
/// Hoists pure, side-effect-free scalar ALU instructions (`Cat2`, `Cat3`, `Mov`)
/// from a natural loop header `H` into its sole forward preheader `P = H - 1`
/// whenever every SSA operand is defined strictly outside the loop (`def_blk < H`).
fn hoist_loop_invariants(shader: &mut Shader) {
    let n_blk = shader.blocks.len();
    if n_blk < 2 {
        return;
    }
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for h in 1..n_blk {
        let mut max_back = 0usize;
        let mut has_back = false;
        let mut fwd_preds = Vec::new();
        for &p in &shader.blocks[h].preds {
            let pi = p.0 as usize;
            if pi >= h {
                has_back = true;
                max_back = max_back.max(pi);
            } else {
                fwd_preds.push(pi);
            }
        }
        if !has_back || fwd_preds.len() != 1 || fwd_preds[0] != h - 1 {
            continue;
        }
        let p = h - 1;
        let p_term_ok = match shader.blocks[p].instrs.last().map(|i| &i.op) {
            Some(Op::Br { .. } | Op::Ball { .. } | Op::Bany { .. } | Op::Kill { .. } | Op::End) => {
                false
            }
            Some(Op::Jump { target }) => target.0 as usize == h,
            _ => true,
        };
        if p_term_ok {
            loops.push((h, max_back));
        }
    }
    if loops.is_empty() {
        return;
    }

    let n_ssa = shader.ssa.len();
    let mut def_blk: Vec<Option<usize>> = vec![None; n_ssa];
    for (bi, b) in shader.blocks.iter().enumerate() {
        for ins in &b.instrs {
            if let Dst::Ssa(SsaId(id)) = ins.dst {
                def_blk[id as usize] = Some(bi);
            }
        }
    }

    // Iterate outer-to-inner (and repeat once for nested invariant chains) so ops
    // hoisted out of an inner loop can continue hoisting out of an outer loop!
    for _ in 0..2 {
        let mut any_moved = false;
        for &(h, _max_back) in loops.iter().rev() {
            let p = h - 1;
            let mut moved_instrs: Vec<Instr> = Vec::new();
            let mut keep_instrs: Vec<Instr> = Vec::with_capacity(shader.blocks[h].instrs.len());
            let old = std::mem::take(&mut shader.blocks[h].instrs);
            for ins in old {
                let is_pure_alu = match &ins.op {
                    Op::Cat2 { op, .. } => !op.is_cmp(),
                    Op::Cat3 { .. } => true,
                    Op::Mov { .. } => true,
                    _ => false,
                };
                let dst_ok = matches!(ins.dst, Dst::Ssa(SsaId(did)) if {
                    let info = shader.ssa[did as usize];
                    info.comps == 1
                        && matches!(info.file, crate::ir::RegFile::Full | crate::ir::RegFile::Half)
                        && info.fixed_reg.is_none()
                });
                let mut all_inv = is_pure_alu && dst_ok;
                if all_inv {
                    ins.for_each_src(|s| {
                        if let Src::Ssa(SsaId(sid)) = s {
                            match def_blk[sid as usize] {
                                Some(db) if db < h => {}
                                _ => all_inv = false,
                            }
                        }
                    });
                }
                if all_inv {
                    if let Dst::Ssa(SsaId(did)) = ins.dst {
                        def_blk[did as usize] = Some(p);
                    }
                    moved_instrs.push(ins);
                    any_moved = true;
                } else {
                    keep_instrs.push(ins);
                }
            }
            shader.blocks[h].instrs = keep_instrs;
            if !moved_instrs.is_empty() {
                let insert_at = match shader.blocks[p].instrs.last().map(|i| &i.op) {
                    Some(Op::Jump { .. }) => shader.blocks[p].instrs.len() - 1,
                    _ => shader.blocks[p].instrs.len(),
                };
                for (k, mins) in moved_instrs.into_iter().enumerate() {
                    shader.blocks[p].instrs.insert(insert_at + k, mins);
                }
            }
        }
        if !any_moved {
            break;
        }
    }
}

/// Eliminate redundant `Split(Collect(...))` and identity `Collect(Split(V, 0..k))`
/// patterns directly in Pure SSA before register allocation.
fn simplify_split_collect(shader: &mut Shader) {
    let n = shader.ssa.len();
    // Map collect SSA -> its component sources; split SSA -> (vec_ssa, comp).
    let mut collect_srcs: Vec<Option<Vec<Src>>> = vec![None; n];
    let mut split_of: Vec<Option<(SsaId, u8)>> = vec![None; n];

    for b in &shader.blocks {
        for ins in &b.instrs {
            let Dst::Ssa(SsaId(dst)) = ins.dst else { continue };
            match &ins.op {
                Op::Collect { srcs, .. } => {
                    collect_srcs[dst as usize] = Some(srcs.clone());
                }
                Op::Split {
                    src: Src::Ssa(vec_id),
                    comp,
                } => {
                    split_of[dst as usize] = Some((*vec_id, *comp));
                }
                _ => {}
            }
        }
    }

    // 1. Replace `Split(Collect([s0..sk]), c)` -> `Copy(s_c)`.
    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            if let Op::Split {
                src: Src::Ssa(SsaId(cid)),
                comp,
            } = ins.op
            {
                if let Some(ref srcs) = collect_srcs[cid as usize] {
                    if let Some(&elem) = srcs.get(comp as usize) {
                        if let Dst::Ssa(SsaId(did)) = ins.dst {
                            let ty = if shader.ssa[did as usize].file.is_half() {
                                crate::isa::HwType::U16
                            } else {
                                crate::isa::HwType::U32
                            };
                            ins.op = Op::Copy { src: elem, ty };
                        }
                    }
                }
            }
        }
    }

    // 2. Detect identity `Collect([Split(V, 0), Split(V, 1), ..., Split(V, k-1)])`
    //    where `V` has the exact same component count and register file (not a tied root).
    let mut is_tied_src = vec![false; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Some(SsaId(tid)) = ins.tied_src_ssa() {
                is_tied_src[tid as usize] = true;
            }
        }
    }

    let mut vec_repl: Vec<Option<SsaId>> = vec![None; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            let Dst::Ssa(SsaId(cid)) = ins.dst else { continue };
            if is_tied_src[cid as usize] || shader.ssa[cid as usize].fixed_reg.is_some() {
                continue;
            }
            if let Op::Collect { srcs, .. } = &ins.op {
                if srcs.is_empty() {
                    continue;
                }
                let mut base_vec: Option<SsaId> = None;
                let mut ok = true;
                for (i, s) in srcs.iter().enumerate() {
                    if let Src::Ssa(SsaId(sid)) = *s {
                        if let Some((vid, comp)) = split_of[sid as usize] {
                            if comp as usize == i {
                                match base_vec {
                                    None => base_vec = Some(vid),
                                    Some(prev) if prev == vid => {}
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    ok = false;
                    break;
                }
                if ok {
                    if let Some(vid) = base_vec {
                        let vinfo = shader.ssa[vid.0 as usize];
                        let cinfo = shader.ssa[cid as usize];
                        if vinfo.file == cinfo.file && vinfo.comps == cinfo.comps {
                            vec_repl[cid as usize] = Some(vid);
                        }
                    }
                }
            }
        }
    }

    if vec_repl.iter().any(|r| r.is_some()) {
        for b in &mut shader.blocks {
            for ins in &mut b.instrs {
                ins.for_each_src_mut(|s| {
                    if let Src::Ssa(SsaId(id)) = *s {
                        if let Some(orig) = vec_repl[id as usize] {
                            *s = Src::Ssa(orig);
                        }
                    }
                });
            }
        }
        // Only redirect a stage output to `orig` if no other stage output already aliases it
        // (distinct outputs must hold distinct physical regs at `end`).
        let mut used_out_ssas: Vec<SsaId> = Vec::new();
        for out in &mut shader.stage_outputs {
            if !out.has_gpr {
                continue;
            }
            if let Some(orig) = vec_repl[out.ssa.0 as usize] {
                if !used_out_ssas.contains(&orig) {
                    out.ssa = orig;
                }
            }
            used_out_ssas.push(out.ssa);
        }
    }
}

/// Propagate `Copy` and identity `Mov` (same src/dst type, no round/sat) directly
/// across SSA uses.
fn copy_prop(shader: &mut Shader) {
    let n = shader.ssa.len();
    let mut repl: Vec<Option<Src>> = vec![None; n];

    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Dst::Ssa(dst_id) = ins.dst {
                if shader.ssa[dst_id.0 as usize].fixed_reg.is_some() {
                    continue;
                }
                match &ins.op {
                    Op::Copy { src, .. } if !ins.flags.sat => {
                        if let Src::Ssa(s) = *src {
                            if shader.ssa[s.0 as usize].file == shader.ssa[dst_id.0 as usize].file
                                && shader.ssa[s.0 as usize].comps == 1
                                && shader.ssa[dst_id.0 as usize].comps == 1
                            {
                                repl[dst_id.0 as usize] = Some(*src);
                            }
                        }
                    }
                    Op::Mov {
                        src_ty,
                        dst_ty,
                        src,
                        round: 0,
                    } if src_ty == dst_ty && !ins.flags.sat => {
                        if let Src::Ssa(s) = *src {
                            if shader.ssa[s.0 as usize].file == shader.ssa[dst_id.0 as usize].file
                                && shader.ssa[s.0 as usize].comps == 1
                                && shader.ssa[dst_id.0 as usize].comps == 1
                            {
                                repl[dst_id.0 as usize] = Some(*src);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Resolve chains defensively (with step cap to prevent any cycle).
    let resolve = |mut s: Src| -> Src {
        for _ in 0..16 {
            if let Src::Ssa(id) = s {
                if let Some(next) = repl[id.0 as usize] {
                    s = next;
                    continue;
                }
            }
            break;
        }
        s
    };

    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            ins.for_each_src_mut(|s| *s = resolve(*s));
        }
    }
}

/// Map a 32-bit IEEE-754 float bit pattern to `(flut_idx, is_neg)` if it is one
/// of Adreno's 12 inline hardware `#flut` immediates (or their negation).
fn match_f32_flut(bits: u32) -> Option<(u8, bool)> {
    let neg = (bits & 0x8000_0000) != 0;
    let abs_bits = bits & 0x7fff_ffff;
    let idx = match abs_bits {
        0x0000_0000 => 0, // 0.0
        0x3f00_0000 => 1, // 0.5
        0x3f80_0000 => 2, // 1.0
        0x4000_0000 => 3, // 2.0
        0x402d_f854 => 4, // e
        0x4049_0fdb => 5, // pi
        0x3ea2_f983 => 6, // 1/pi
        0x3f31_7218 => 7, // 1/log2(e)
        0x3fb8_aa3b => 8, // log2(e)
        0x3e9a_209b => 9, // 1/log2(10)
        0x4054_9a78 => 10, // log2(10)
        0x4080_0000 => 11, // 4.0
        _ => return None,
    };
    Some((idx, neg))
}

/// Map a 16-bit IEEE-754 half-float bit pattern to `(flut_idx, is_neg)`.
fn match_f16_flut(bits: u16) -> Option<(u8, bool)> {
    let neg = (bits & 0x8000) != 0;
    let abs_bits = bits & 0x7fff;
    let idx = match abs_bits {
        0x0000 => 0, // 0.0
        0x3800 => 1, // 0.5
        0x3c00 => 2, // 1.0
        0x4000 => 3, // 2.0
        0x4400 => 11, // 4.0
        _ => return None,
    };
    Some((idx, neg))
}

/// Fold standalone `absneg.f` into downstream float Cat2/Cat3/Cat4 instructions,
/// fold 11-bit integer immediates and `#flut` float immediates, and fold `Const`
/// loads directly into Cat2/Cat3 operands.
fn fold_modifiers_and_imms(shader: &mut Shader) {
    let n = shader.ssa.len();
    let mut fmod_def: Vec<Option<(Src, SrcMod, bool)>> = vec![None; n];
    let mut imm11_def: Vec<Option<(i32, bool)>> = vec![None; n];
    let mut flut_def: Vec<Option<(u8, bool, bool)>> = vec![None; n]; // (idx, neg, is_full)
    let mut const_def: Vec<Option<(u16, bool)>> = vec![None; n];

    for b in &shader.blocks {
        for ins in &b.instrs {
            let Dst::Ssa(dst) = ins.dst else { continue };
            if ins.flags.sat {
                continue;
            }
            match &ins.op {
                Op::Cat2 {
                    op: Cat2Op::AbsNegF,
                    full,
                    dst_conv: false,
                    src1,
                    mod1,
                    ..
                } => {
                    if matches!(src1, Src::Ssa(_)) {
                        fmod_def[dst.0 as usize] = Some((*src1, *mod1, *full));
                    }
                }
                Op::Mov {
                    src_ty,
                    dst_ty,
                    src: Src::ImmI(val),
                    round: 0,
                } if src_ty == dst_ty => {
                    let is_full = !dst_ty.is_half();
                    if (-1024..=1023).contains(val) {
                        imm11_def[dst.0 as usize] = Some((*val, is_full));
                    }
                    let fl = if is_full {
                        match_f32_flut(*val as u32)
                    } else {
                        match_f16_flut(*val as u16)
                    };
                    if let Some((idx, neg)) = fl {
                        flut_def[dst.0 as usize] = Some((idx, neg, is_full));
                    }
                }
                Op::Mov {
                    src_ty,
                    dst_ty,
                    src: Src::ImmU(val),
                    round: 0,
                } if src_ty == dst_ty => {
                    let is_full = !dst_ty.is_half();
                    if *val <= 1023 {
                        imm11_def[dst.0 as usize] = Some((*val as i32, is_full));
                    }
                    let fl = if is_full {
                        match_f32_flut(*val)
                    } else {
                        match_f16_flut(*val as u16)
                    };
                    if let Some((idx, neg)) = fl {
                        flut_def[dst.0 as usize] = Some((idx, neg, is_full));
                    }
                }
                Op::Mov {
                    src_ty,
                    dst_ty,
                    src: Src::Const(c),
                    round: 0,
                } if src_ty == dst_ty => {
                    const_def[dst.0 as usize] = Some((*c, !dst_ty.is_half()));
                }
                _ => {}
            }
        }
    }

    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            match &mut ins.op {
                Op::Cat2 {
                    op,
                    full,
                    src1,
                    mod1,
                    src2,
                    mod2,
                    ..
                } => {
                    // 1. Fold fneg/fabs into float Cat2 sources.
                    if op.supports_float_mods() {
                        if let Src::Ssa(id) = *src1 {
                            if let Some((orig, m, m_full)) = fmod_def[id.0 as usize] {
                                if m_full == *full {
                                    *src1 = orig;
                                    *mod1 = combine_src_mod(*mod1, m);
                                }
                            }
                        }
                        if !op.is_unary() {
                            if let Src::Ssa(id) = *src2 {
                                if let Some((orig, m, m_full)) = fmod_def[id.0 as usize] {
                                    if m_full == *full {
                                        *src2 = orig;
                                        *mod2 = combine_src_mod(*mod2, m);
                                    }
                                }
                            }
                        }
                    }

                    let has_non_gpr = |s: Src| !matches!(s, Src::Ssa(_) | Src::Reg(_));

                    // 2. Fold Adreno `#flut` float immediates into float Cat2 (at most 1 non-GPR).
                    if op.supports_float_mods() {
                        if op.is_unary() {
                            if let Src::Ssa(id) = *src1 {
                                if let Some((fidx, fneg, f_full)) = flut_def[id.0 as usize] {
                                    if f_full == *full {
                                        *src1 = Src::Flut(fidx);
                                        if fneg {
                                            *mod1 = combine_src_mod(*mod1, SrcMod::Neg);
                                        }
                                    }
                                }
                            }
                        } else if !has_non_gpr(*src1) && !has_non_gpr(*src2) {
                            let mut folded = false;
                            if let Src::Ssa(id) = *src2 {
                                if let Some((fidx, fneg, f_full)) = flut_def[id.0 as usize] {
                                    if f_full == *full {
                                        *src2 = Src::Flut(fidx);
                                        if fneg {
                                            *mod2 = combine_src_mod(*mod2, SrcMod::Neg);
                                        }
                                        folded = true;
                                    }
                                }
                            }
                            if !folded {
                                if let Src::Ssa(id) = *src1 {
                                    if let Some((fidx, fneg, f_full)) = flut_def[id.0 as usize] {
                                        if f_full == *full {
                                            *src1 = Src::Flut(fidx);
                                            if fneg {
                                                *mod1 = combine_src_mod(*mod1, SrcMod::Neg);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 3. Fold small integer immediates into integer Cat2 src2.
                    if !op.is_unary()
                        && !op.supports_float_mods()
                        && matches!(src1, Src::Ssa(_) | Src::Reg(_))
                    {
                        if let Src::Ssa(id) = *src2 {
                            if let Some((imm, imm_full)) = imm11_def[id.0 as usize] {
                                if imm_full == *full && *mod2 == SrcMod::None {
                                    *src2 = Src::ImmI(imm);
                                }
                            }
                        }
                    }

                    // 4. Fold preamble/push constant loads directly into Cat2 `#multisrc`
                    // (Adreno allows at most one non-GPR operand per Cat2 instruction).
                    if op.is_unary() {
                        if let Src::Ssa(id) = *src1 {
                            if let Some((c, c_full)) = const_def[id.0 as usize] {
                                if c_full == *full {
                                    *src1 = Src::Const(c);
                                }
                            }
                        }
                    } else if !has_non_gpr(*src1) && !has_non_gpr(*src2) {
                        let mut folded = false;
                        if let Src::Ssa(id) = *src2 {
                            if let Some((c, c_full)) = const_def[id.0 as usize] {
                                if c_full == *full {
                                    *src2 = Src::Const(c);
                                    folded = true;
                                }
                            }
                        }
                        if !folded {
                            if let Src::Ssa(id) = *src1 {
                                if let Some((c, c_full)) = const_def[id.0 as usize] {
                                    if c_full == *full {
                                        *src1 = Src::Const(c);
                                    }
                                }
                            }
                        }
                    }
                }
                Op::Cat3 {
                    op,
                    src1,
                    mod1,
                    src2,
                    mod2,
                    src3,
                    mod3,
                } => {
                    let is_float_mad = matches!(op, Cat3Op::MadF32 | Cat3Op::MadF16);
                    let is_full = !matches!(
                        op,
                        Cat3Op::MadF16
                            | Cat3Op::MadU16
                            | Cat3Op::MadS16
                            | Cat3Op::SelB16
                            | Cat3Op::SelS16
                    );

                    // 1. Fold pure `fneg` (`AbsNegF` with `SrcMod::Neg`) into `mad.f32`/`mad.f16`!
                    if is_float_mad {
                        if let Src::Ssa(id) = *src1 {
                            if let Some((orig, SrcMod::Neg, m_full)) = fmod_def[id.0 as usize] {
                                if m_full == is_full {
                                    *src1 = orig;
                                    *mod1 = !*mod1;
                                }
                            }
                        }
                        if let Src::Ssa(id) = *src2 {
                            if let Some((orig, SrcMod::Neg, m_full)) = fmod_def[id.0 as usize] {
                                if m_full == is_full {
                                    *src2 = orig;
                                    *mod2 = !*mod2;
                                }
                            }
                        }
                        if let Src::Ssa(id) = *src3 {
                            if let Some((orig, SrcMod::Neg, m_full)) = fmod_def[id.0 as usize] {
                                if m_full == is_full {
                                    *src3 = orig;
                                    *mod3 = !*mod3;
                                }
                            }
                        }
                    }

                    // 2. Fold Const directly into BOTH `src1` AND `src3`!
                    //    (Adreno Cat3 supports independent `#cat3-src` Const on both src1 and src3;
                    //    only src2 must stay a GPR! For commutative `mad.*`, swap src1/src2
                    //    when src2 is a Const and src1 is a GPR so zero `mov`s are needed!)
                    let is_comm_12 = matches!(
                        op,
                        Cat3Op::MadF32
                            | Cat3Op::MadF16
                            | Cat3Op::MadU24
                            | Cat3Op::MadS24
                            | Cat3Op::MadU16
                            | Cat3Op::MadS16
                    );
                    let allow_cat3_flut = shader.gpu_gen >= 8 && is_float_mad;
                    if is_comm_12 {
                        let s1_is_non_gpr = matches!(
                            *src1,
                            Src::Const(_) | Src::Flut(_)
                        ) || matches!(
                            *src1,
                            Src::Ssa(id) if matches!(const_def[id.0 as usize], Some((_, cf)) if cf == is_full)
                                || (allow_cat3_flut && matches!(flut_def[id.0 as usize], Some((_, _, ff)) if ff == is_full))
                        );
                        if !s1_is_non_gpr {
                            if let Src::Ssa(id2) = *src2 {
                                let s2_const = matches!(const_def[id2.0 as usize], Some((_, cf)) if cf == is_full);
                                let s2_flut = allow_cat3_flut
                                    && !matches!(*src3, Src::Flut(_))
                                    && matches!(flut_def[id2.0 as usize], Some((_, _, ff)) if ff == is_full);
                                if s2_const || s2_flut {
                                    std::mem::swap(src1, src2);
                                    std::mem::swap(mod1, mod2);
                                }
                            }
                        }
                    }
                    if let Src::Ssa(id) = *src1 {
                        if let Some((c, c_full)) = const_def[id.0 as usize] {
                            if c_full == is_full {
                                *src1 = Src::Const(c);
                            }
                        } else if allow_cat3_flut && !matches!(*src3, Src::Flut(_)) {
                            if let Some((fidx, fneg, f_full)) = flut_def[id.0 as usize] {
                                if f_full == is_full {
                                    *src1 = Src::Flut(fidx);
                                    if fneg {
                                        *mod1 = !*mod1;
                                    }
                                }
                            }
                        }
                    }
                    if let Src::Ssa(id) = *src3 {
                        if let Some((c, c_full)) = const_def[id.0 as usize] {
                            if c_full == is_full {
                                *src3 = Src::Const(c);
                            }
                        } else if allow_cat3_flut && !matches!(*src1, Src::Flut(_)) {
                            // Adreno Gen8 Cat3 has a single FLUT immediate bus: never fold
                            // `Src::Flut` into both `src1` and `src3` simultaneously!
                            if let Some((fidx, fneg, f_full)) = flut_def[id.0 as usize] {
                                if f_full == is_full {
                                    *src3 = Src::Flut(fidx);
                                    if fneg {
                                        *mod3 = !*mod3;
                                    }
                                }
                            }
                        }
                    }
                }
                Op::Cat4 {
                    full,
                    src,
                    src_mod,
                    ..
                } => {
                    // Adreno Cat4 SFU forbids Const/Imm/Flut operands (`ir3.c:1908`);
                    // only fold source modifiers from another SSA register, never `const_def`!
                    if let Src::Ssa(id) = *src {
                        if let Some((orig, m, m_full)) = fmod_def[id.0 as usize] {
                            if m_full == *full && matches!(orig, Src::Ssa(_)) {
                                *src = orig;
                                *src_mod = combine_src_mod(*src_mod, m);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

#[inline]
fn combine_src_mod(outer: SrcMod, inner: SrcMod) -> SrcMod {
    // Apply `inner` first, then `outer`.
    let mut res = inner;
    if outer.has_abs() {
        res = res.combine_abs();
    }
    if outer.has_neg() {
        res = res.combine_neg();
    }
    res
}

/// Push `fabs` (`AbsNegF` with `(abs)`) upward into single-use `rcp(x)` or
/// `mul.f(a, b)` using the IEEE-754 identities:
///   - `abs(rcp(x))`  -> `rcp(abs(x))`
///   - `abs(a * b)`   -> `abs(a) * abs(b)` (omitting `(abs)` on known positive constants)
/// Eliminates standalone `(nop3) absneg.f` stalls before `mad.f32` (which lacks `(abs)`).
pub fn fold_abs_into_mul_rcp(shader: &mut Shader) {
    let n = shader.ssa.len();
    let mut use_cnt = vec![0u32; n];
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut pos_finite_f32 = vec![false; n];
    let mut pos_finite_f16 = vec![false; n];

    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            if let Dst::Ssa(SsaId(did)) = ins.dst {
                def_loc[did as usize] = Some((bi, ii));
                if let Op::Mov {
                    src_ty,
                    dst_ty,
                    src,
                    round: 0,
                } = ins.op
                {
                    if src_ty == dst_ty && !ins.flags.sat {
                        let bits_opt = match src {
                            Src::ImmU(u) => Some(u),
                            Src::ImmI(i) => Some(i as u32),
                            _ => None,
                        };
                        if let Some(u) = bits_opt {
                            if !dst_ty.is_half() {
                                let mag = u & 0x7fff_ffff;
                                if (u & 0x8000_0000) == 0 && mag != 0 && (u & 0x7f80_0000) != 0x7f80_0000 {
                                    pos_finite_f32[did as usize] = true;
                                }
                            } else {
                                let h = u as u16;
                                let mag = h & 0x7fff;
                                if (h & 0x8000) == 0 && mag != 0 && (h & 0x7c00) != 0x7c00 {
                                    pos_finite_f16[did as usize] = true;
                                }
                            }
                        }
                    }
                }
            }
            ins.for_each_src(|s| {
                if let Src::Ssa(SsaId(sid)) = s {
                    use_cnt[sid as usize] += 1;
                }
            });
        }
    }
    for out in &shader.stage_outputs {
        if out.has_gpr {
            use_cnt[out.ssa.0 as usize] += 1;
        }
    }

    let is_pos_src = |s: Src, m: SrcMod, full: bool| -> bool {
        if m.has_neg() {
            return false;
        }
        if m.has_abs() {
            return true;
        }
        match s {
            Src::Flut(k) => k > 0, // FLUT 1..11 are all strictly positive finite floats!
            Src::Ssa(SsaId(id)) => {
                if full {
                    pos_finite_f32[id as usize]
                } else {
                    pos_finite_f16[id as usize]
                }
            }
            _ => false,
        }
    };

    enum PushAction {
        Rcp(usize, usize),
        Mul(usize, usize, bool, bool), // (pbi, pii, abs_src1, abs_src2)
    }

    let mut actions: Vec<(usize, usize, SsaId, bool, bool, PushAction)> = Vec::new();
    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            if ins.flags.sat {
                continue;
            }
            if let Op::Cat2 {
                op: Cat2Op::AbsNegF,
                full,
                dst_conv: false,
                src1: Src::Ssa(x),
                mod1,
                ..
            } = ins.op
            {
                if !mod1.has_abs() || use_cnt[x.0 as usize] != 1 {
                    continue;
                }
                let Some((pbi, pii)) = def_loc[x.0 as usize] else { continue };
                let prod = &shader.blocks[pbi].instrs[pii];
                if prod.flags.sat {
                    continue;
                }
                match prod.op {
                    Op::Cat4 {
                        op: crate::ir::Cat4Op::Rcp,
                        full: pf,
                        dst_conv: false,
                        ..
                    } if pf == full => {
                        actions.push((bi, ii, x, full, mod1.has_neg(), PushAction::Rcp(pbi, pii)));
                    }
                    Op::Cat2 {
                        op: Cat2Op::MulF,
                        full: pf,
                        dst_conv: false,
                        src1,
                        mod1: pm1,
                        src2,
                        mod2: pm2,
                        ..
                    } if pf == full => {
                        let abs1 = !is_pos_src(src1, pm1, full);
                        let abs2 = !is_pos_src(src2, pm2, full);
                        actions.push((
                            bi,
                            ii,
                            x,
                            full,
                            mod1.has_neg(),
                            PushAction::Mul(pbi, pii, abs1, abs2),
                        ));
                    }
                    _ => {}
                }
            }
        }
    }

    for (bi, ii, x, full, keep_neg, act) in actions {
        match act {
            PushAction::Rcp(pbi, pii) => {
                if let Op::Cat4 { src_mod, .. } = &mut shader.blocks[pbi].instrs[pii].op {
                    *src_mod = src_mod.combine_abs();
                }
            }
            PushAction::Mul(pbi, pii, abs1, abs2) => {
                if let Op::Cat2 { mod1, mod2, .. } = &mut shader.blocks[pbi].instrs[pii].op {
                    if abs1 {
                        *mod1 = mod1.combine_abs();
                    }
                    if abs2 {
                        *mod2 = mod2.combine_abs();
                    }
                }
            }
        }
        let ins = &mut shader.blocks[bi].instrs[ii];
        if keep_neg {
            if let Op::Cat2 { mod1, .. } = &mut ins.op {
                *mod1 = SrcMod::Neg;
            }
        } else {
            ins.op = Op::Copy {
                src: Src::Ssa(x),
                ty: if full { HwType::U32 } else { HwType::U16 },
            };
        }
    }
}

/// Fuse single-use `mul.f(a, b)` + `add.f(prod, c)` -> `mad.f32(a, b, c)` (or `mad.f16`).
fn fuse_mad(shader: &mut Shader) {
    let n = shader.ssa.len();
    let mut use_cnt = vec![0u32; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            ins.for_each_src(|s| {
                if let Src::Ssa(id) = s {
                    use_cnt[id.0 as usize] += 1;
                }
            });
        }
    }

    // Record candidate single-use `mul.f` definitions (only GPR/SSA operands with simple neg mods).
    #[derive(Copy, Clone)]
    struct MulInfo {
        full: bool,
        src1: Src,
        neg1: bool,
        src2: Src,
        neg2: bool,
    }
    let allow_flut = shader.gpu_gen >= 8;
    let mut mul_defs: Vec<Option<MulInfo>> = vec![None; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            let Dst::Ssa(dst) = ins.dst else { continue };
            if use_cnt[dst.0 as usize] != 1 || ins.flags.sat {
                continue;
            }
            if let Op::Cat2 {
                op: Cat2Op::MulF,
                full,
                dst_conv: false,
                src1,
                mod1,
                src2,
                mod2,
                ..
            } = ins.op
            {
                if !mod1.has_abs() && !mod2.has_abs() {
                    let s1_ok = matches!(src1, Src::Ssa(_) | Src::Const(_))
                        || (allow_flut && matches!(src1, Src::Flut(_)));
                    let s2_non_gpr = matches!(src2, Src::Const(_))
                        || (allow_flut && matches!(src2, Src::Flut(_)));
                    if s1_ok && matches!(src2, Src::Ssa(_)) {
                        mul_defs[dst.0 as usize] = Some(MulInfo {
                            full,
                            src1,
                            neg1: mod1.has_neg(),
                            src2,
                            neg2: mod2.has_neg(),
                        });
                    } else if s2_non_gpr && matches!(src1, Src::Ssa(_)) {
                        // Commute `mul.f(gpr, const/flut)` -> `mad(const/flut, gpr, c)`.
                        mul_defs[dst.0 as usize] = Some(MulInfo {
                            full,
                            src1: src2,
                            neg1: mod2.has_neg(),
                            src2: src1,
                            neg2: mod1.has_neg(),
                        });
                    }
                }
            }
        }
    }

    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            if let Op::Cat2 {
                op: Cat2Op::AddF,
                full,
                dst_conv: false,
                src1,
                mod1,
                src2,
                mod2,
                ..
            } = ins.op
            {
                if mod1.has_abs() || mod2.has_abs() {
                    continue;
                }
                let try_fuse = |mul_src: Src, mul_neg: bool, add_src: Src, add_neg: bool| -> Option<Op> {
                    let Src::Ssa(mid) = mul_src else { return None };
                    let m = mul_defs[mid.0 as usize]?;
                    // Adreno Gen8 Cat3 only supports a single FLUT immediate operand per instruction.
                    let add_ok = matches!(add_src, Src::Ssa(_) | Src::Const(_))
                        || (allow_flut
                            && matches!(add_src, Src::Flut(_))
                            && !matches!(m.src1, Src::Flut(_)));
                    if m.full != full || !add_ok {
                        return None;
                    }
                    // Negate the product by flipping mod1 if `mul_neg` is set.
                    let m1 = m.neg1 ^ mul_neg;
                    Some(Op::Cat3 {
                        op: if full { Cat3Op::MadF32 } else { Cat3Op::MadF16 },
                        src1: m.src1,
                        mod1: m1,
                        src2: m.src2,
                        mod2: m.neg2,
                        src3: add_src,
                        mod3: add_neg,
                    })
                };

                if let Some(new_op) = try_fuse(src1, mod1.has_neg(), src2, mod2.has_neg())
                    .or_else(|| try_fuse(src2, mod2.has_neg(), src1, mod1.has_neg()))
                {
                    ins.op = new_op;
                }
            }
        }
    }
}

/// Fold `max.f (sat) d, x, x` (`fsat`) directly onto a single-use float ALU producer
/// (`def(x).flags.sat = true`), eliminating standalone `max.f (sat)` instructions and stalls!
fn fold_sat(shader: &mut Shader) {
    let n = shader.ssa.len();
    let mut use_cnt = vec![0u32; n];
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; n];
    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            if let Dst::Ssa(SsaId(did)) = ins.dst {
                def_loc[did as usize] = Some((bi, ii));
            }
            ins.for_each_src(|s| {
                if let Src::Ssa(SsaId(sid)) = s {
                    use_cnt[sid as usize] += 1;
                }
            });
        }
    }
    for out in &shader.stage_outputs {
        if out.has_gpr {
            use_cnt[out.ssa.0 as usize] += 1;
        }
    }

    let mut sat_targets: Vec<(usize, usize, usize, usize, SsaId, bool)> = Vec::new();
    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            if !ins.flags.sat {
                continue;
            }
            if let Op::Cat2 {
                op: Cat2Op::MaxF,
                full,
                dst_conv: false,
                src1: Src::Ssa(x),
                mod1: SrcMod::None,
                src2: Src::Ssa(y),
                mod2: SrcMod::None,
                ..
            } = ins.op
            {
                // `max.f (sat) d, x, x` reads `x` twice, so sole-user count is 2.
                if x == y && use_cnt[x.0 as usize] == 2 {
                    if let Some((pbi, pii)) = def_loc[x.0 as usize] {
                        let prod = &shader.blocks[pbi].instrs[pii];
                        let can_sat = match prod.op {
                            Op::Cat2 {
                                op,
                                full: pf,
                                dst_conv: false,
                                ..
                            } => {
                                pf == full
                                    && matches!(
                                        op,
                                        Cat2Op::AddF
                                            | Cat2Op::MulF
                                            | Cat2Op::MinF
                                            | Cat2Op::MaxF
                                            | Cat2Op::AbsNegF
                                            | Cat2Op::FloorF
                                            | Cat2Op::CeilF
                                            | Cat2Op::RndneF
                                            | Cat2Op::RndazF
                                            | Cat2Op::TruncF
                                    )
                            }
                            Op::Cat3 { op, .. } => {
                                (full && op == Cat3Op::MadF32) || (!full && op == Cat3Op::MadF16)
                            }
                            Op::Cat4 {
                                full: pf,
                                dst_conv: false,
                                ..
                            } => pf == full,
                            _ => false,
                        };
                        if can_sat {
                            sat_targets.push((bi, ii, pbi, pii, x, full));
                        }
                    }
                }
            }
        }
    }

    for (bi, ii, pbi, pii, x, full) in sat_targets {
        shader.blocks[pbi].instrs[pii].flags.sat = true;
        let ins = &mut shader.blocks[bi].instrs[ii];
        ins.flags.sat = false;
        ins.op = Op::Copy {
            src: Src::Ssa(x),
            ty: if full { HwType::U32 } else { HwType::U16 },
        };
    }
}

/// Eliminate redundant `xor.b (cmp_bool), 1` + `cmps.s.ne p0, r, 0` chains feeding
/// predicated branches (`br`/`ball`/`bany`/`kill`), writing `cmps.*` directly to `p0`!
fn fold_bool_branch(shader: &mut Shader) {
    let n = shader.ssa.len();
    let mut use_cnt = vec![0u32; n];
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; n];
    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            if let Dst::Ssa(SsaId(did)) = ins.dst {
                def_loc[did as usize] = Some((bi, ii));
            }
            ins.for_each_src(|s| {
                if let Src::Ssa(SsaId(sid)) = s {
                    use_cnt[sid as usize] += 1;
                }
            });
        }
    }

    // Track single-use boolean `cmps.*` producing 0/1 in a Full GPR.
    let mut is_bool_cmp = vec![false; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Dst::Ssa(SsaId(did)) = ins.dst {
                if shader.ssa[did as usize].file == crate::ir::RegFile::Full
                    && matches!(
                        ins.op,
                        Op::Cat2 {
                            op: Cat2Op::CmpSF | Cat2Op::CmpSS | Cat2Op::CmpSU,
                            dst_conv: false,
                            ..
                        }
                    )
                {
                    is_bool_cmp[did as usize] = true;
                }
            }
        }
    }

    // 1. Fold `xor.b(bool_cmp, 1)` into `cmps.s.{ne,eq} p0, ..., 0` by flipping `ne <-> eq`!
    let mut xor_not_of: Vec<Option<SsaId>> = vec![None; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let (
                Dst::Ssa(SsaId(did)),
                Op::Cat2 {
                    op: Cat2Op::XorB,
                    full: true,
                    dst_conv: false,
                    src1: Src::Ssa(inner),
                    mod1: SrcMod::None,
                    src2: Src::ImmI(1) | Src::ImmU(1),
                    mod2: SrcMod::None,
                    ..
                },
            ) = (ins.dst, &ins.op)
            {
                if is_bool_cmp[inner.0 as usize] {
                    xor_not_of[did as usize] = Some(*inner);
                }
            }
        }
    }

    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            if let (
                Dst::Ssa(SsaId(pd)),
                Op::Cat2 {
                    op: Cat2Op::CmpSS | Cat2Op::CmpSU,
                    full: true,
                    dst_conv: false,
                    cond,
                    src1,
                    mod1: SrcMod::None,
                    src2: Src::ImmI(0) | Src::ImmU(0),
                    mod2: SrcMod::None,
                },
            ) = (ins.dst, &mut ins.op)
            {
                if shader.ssa[pd as usize].file == crate::ir::RegFile::Pred
                    && matches!(*cond, crate::isa::HwCond::Ne | crate::isa::HwCond::Eq)
                {
                    if let Src::Ssa(SsaId(sid)) = *src1 {
                        if let Some(inner) = xor_not_of[sid as usize] {
                            *src1 = Src::Ssa(inner);
                            *cond = if *cond == crate::isa::HwCond::Ne {
                                crate::isa::HwCond::Eq
                            } else {
                                crate::isa::HwCond::Ne
                            };
                        }
                    }
                }
            }
        }
    }

    // 2. Fold `p0 = cmps.s.{ne,eq}(cmp_res, 0)` directly into `p0 = cmp_op(a, b)`
    //    when `cmp_res` is single-use in the same block and all users of `p0` can invert!
    let mut pred_all_invertible = vec![true; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            let is_inv_user = matches!(
                ins.op,
                Op::Br { .. } | Op::Ball { .. } | Op::Bany { .. } | Op::Kill { .. }
            );
            if !is_inv_user {
                ins.for_each_src(|s| {
                    if let Src::Ssa(SsaId(sid)) = s {
                        pred_all_invertible[sid as usize] = false;
                    }
                });
            }
        }
    }

    let mut flip_preds: Vec<u32> = Vec::new();
    for bi in 0..shader.blocks.len() {
        let len = shader.blocks[bi].instrs.len();
        for ii in 0..len {
            let (pd, cond, cid) = match (shader.blocks[bi].instrs[ii].dst, &shader.blocks[bi].instrs[ii].op) {
                (
                    Dst::Ssa(SsaId(pd)),
                    Op::Cat2 {
                        op: Cat2Op::CmpSS | Cat2Op::CmpSU,
                        full: true,
                        dst_conv: false,
                        cond,
                        src1: Src::Ssa(SsaId(cid)),
                        mod1: SrcMod::None,
                        src2: Src::ImmI(0) | Src::ImmU(0),
                        mod2: SrcMod::None,
                    },
                ) if shader.ssa[pd as usize].file == crate::ir::RegFile::Pred
                    && matches!(*cond, crate::isa::HwCond::Ne | crate::isa::HwCond::Eq)
                    && is_bool_cmp[*cid as usize] =>
                {
                    (pd, *cond, *cid)
                }
                _ => continue,
            };

            let need_flip = cond == crate::isa::HwCond::Eq;
            if need_flip && !pred_all_invertible[pd as usize] {
                continue;
            }
            if let Some((cbi, cii)) = def_loc[cid as usize] {
                // Only inline if `cid` is defined in the same block (avoids cross-block moves).
                if cbi == bi && cii < ii {
                    let cmp_op = shader.blocks[cbi].instrs[cii].op.clone();
                    shader.blocks[bi].instrs[ii].op = cmp_op;
                    if need_flip {
                        flip_preds.push(pd);
                    }
                }
            }
        }
    }

    if !flip_preds.is_empty() {
        for b in &mut shader.blocks {
            for ins in &mut b.instrs {
                match &mut ins.op {
                    Op::Br { pred: Src::Ssa(SsaId(id)), inv, .. }
                    | Op::Ball { pred: Src::Ssa(SsaId(id)), inv, .. }
                    | Op::Bany { pred: Src::Ssa(SsaId(id)), inv, .. }
                    | Op::Kill { pred: Src::Ssa(SsaId(id)), inv }
                        if flip_preds.contains(id) =>
                    {
                        *inv = !*inv;
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Pure-SSA Dead Code Elimination (fixed-point worklist over SSA uses).
pub fn dce(shader: &mut Shader) {
    let n = shader.ssa.len();
    let mut live = vec![false; n];
    // Seed live set with all non-fully-aliased stage outputs (VS varyings / FS color & depth).
    for out in &shader.stage_outputs {
        if out.has_gpr {
            live[out.ssa.0 as usize] = true;
        }
    }
    let mut changed = true;

    while changed {
        changed = false;
        for b in shader.blocks.iter().rev() {
            for ins in b.instrs.iter().rev() {
                let keep = ins.has_side_effects()
                    || matches!(ins.dst, Dst::Ssa(SsaId(id)) if live[id as usize]);
                if keep {
                    ins.for_each_src(|s| {
                        if let Src::Ssa(SsaId(id)) = s {
                            if !live[id as usize] {
                                live[id as usize] = true;
                                changed = true;
                            }
                        }
                    });
                }
            }
        }
    }

    for b in &mut shader.blocks {
        b.instrs.retain(|ins| {
            ins.has_side_effects()
                || matches!(ins.dst, Dst::Ssa(SsaId(id)) if live[id as usize])
                || matches!(ins.dst, Dst::Reg(_))
        });
    }
}

/// Promote eligible entry-block FS 2D `sam` instructions (sampling directly from
/// `PERSP_PIXEL` interpolated UVs with constant descriptors) into Adreno A7xx/A8xx
/// hardware initial texture prefetches (`SP_PS_INITIAL_TEX_LOAD_CMD`, up to 4).
pub fn lower_fs_tex_prefetch(shader: &mut Shader) {
    if shader.stage != MESA_SHADER_FRAGMENT || shader.blocks.is_empty() {
        return;
    }

    // Hardware initial tex prefetch reads IJ_PERSP_PIXEL from r0.x (or disables IJ write
    // if no other bary.f needs it). Verify PERSP_PIXEL is at r0.x if present.
    let persp_slot = SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL as u8;
    let mut persp_ssa: Option<SsaId> = None;
    for ins in &shader.blocks[0].instrs {
        if let Op::Input { slot, .. } = ins.op {
            if slot == persp_slot {
                if let Dst::Ssa(id) = ins.dst {
                    if shader.ssa[id.0 as usize].fixed_reg == Some(Reg::full(0)) {
                        persp_ssa = Some(id);
                    }
                }
            }
        }
    }
    let Some(ij_id) = persp_ssa else {
        return;
    };

    // Map SSA defs in block 0 for `BaryF`, `cov.f32f16(BaryF)` (mediump UVs),
    // and 2-component `Collect`.
    let n_ssa = shader.ssa.len();
    let mut bary_inloc: Vec<Option<u16>> = vec![None; n_ssa];
    let mut collect2: Vec<Option<(SsaId, SsaId)>> = vec![None; n_ssa];
    for ins in &shader.blocks[0].instrs {
        let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
        match &ins.op {
            Op::BaryF { inloc, ij, .. } if *ij == Src::Ssa(ij_id) => {
                bary_inloc[did as usize] = Some(*inloc);
            }
            Op::Mov {
                src_ty: HwType::F32,
                dst_ty: HwType::F16,
                src: Src::Ssa(SsaId(sid)),
                ..
            } if !ins.flags.sat => {
                if let Some(inloc) = bary_inloc[*sid as usize] {
                    bary_inloc[did as usize] = Some(inloc);
                }
            }
            Op::Collect { srcs, .. } if srcs.len() == 2 => {
                if let (Src::Ssa(s0), Src::Ssa(s1)) = (srcs[0], srcs[1]) {
                    collect2[did as usize] = Some((s0, s1));
                }
            }
            _ => {}
        }
    }

    // Scan entry block before any side-effecting barrier/kill/branch/store.
    let mut promoted: Vec<(usize, Instr)> = Vec::new();
    for (idx, ins) in shader.blocks[0].instrs.iter().enumerate() {
        if promoted.len() >= 4 {
            break;
        }
        match &ins.op {
            Op::Kill { .. }
            | Op::Jump { .. }
            | Op::Br { .. }
            | Op::Ball { .. }
            | Op::Bany { .. }
            | Op::Bar { .. }
            | Op::Fence { .. }
            | Op::End => break,
            Op::Cat5 {
                op: Cat5Op::Sam,
                ty,
                wrmask,
                is_3d: false,
                is_array: false,
                is_shadow: false,
                has_offset: false,
                is_proj: false,
                has_clp: false,
                desc,
                src1: Some(Src::Ssa(SsaId(cvec))),
                src1_comps: 2,
                src2: None,
                ..
            } => {
                let half = match ty {
                    HwType::F32 => false,
                    HwType::F16 => true,
                    _ => continue,
                };
                if *wrmask == 0 || *wrmask > 0xf {
                    continue;
                }
                let Some((SsaId(b0), SsaId(b1))) = collect2[*cvec as usize] else {
                    continue;
                };
                let (Some(in0), Some(in1)) =
                    (bary_inloc[b0 as usize], bary_inloc[b1 as usize])
                else {
                    continue;
                };
                if in1 != in0 + 1 || in0 > 250 {
                    continue;
                }
                let (bindless, tex_id, samp_id, tex_bindless_id, samp_bindless_id) = match *desc {
                    Cat5Desc::Bindful { tex, samp } if tex <= 0x1f && samp <= 0xf => {
                        (false, tex, samp, 0u16, 0u16)
                    }
                    Cat5Desc::BindlessImm { base, tex, samp } if base <= 0xf => {
                        (true, base, base, tex as u16, samp as u16)
                    }
                    Cat5Desc::BindlessA1Imm { base, a1_val, tex }
                        if base <= 0x1f && (a1_val & 7) <= 0xf =>
                    {
                        let samp_base = (a1_val & 7) as u8;
                        let samp_idx = (a1_val >> 3) as u16;
                        (true, base, samp_base, tex as u16, samp_idx)
                    }
                    _ => continue,
                };

                promoted.push((
                    idx,
                    Instr::with_comps(
                        ins.dst,
                        ins.dst_comps,
                        Op::TexPrefetch {
                            src_inloc: in0 as u8,
                            wrmask: *wrmask,
                            half,
                            bindless,
                            tex_id,
                            samp_id,
                            tex_bindless_id,
                            samp_bindless_id,
                        },
                    ),
                ));
            }
            _ => {}
        }
    }

    if promoted.is_empty() {
        return;
    }

    // Remove promoted `Cat5` instructions from their original positions (reverse order)
    // and place the `Op::TexPrefetch` pseudo-inputs right after `Op::Input`s at block 0 front!
    for &(orig_idx, _) in promoted.iter().rev() {
        shader.blocks[0].instrs.remove(orig_idx);
    }
    let insert_pos = shader.blocks[0]
        .instrs
        .iter()
        .position(|ins| !matches!(ins.op, Op::Input { .. }))
        .unwrap_or(shader.blocks[0].instrs.len());
    for (k, (_, pf_ins)) in promoted.into_iter().enumerate() {
        shader.blocks[0].instrs.insert(insert_pos + k, pf_ins);
    }

    // Dead-code-eliminate any now-unused UV `bary.f` and `collect` instructions!
    // NOTE: Keep `PERSP_PIXEL` (`r0.x`) in `sysval_inputs` and `blocks[0]` so:
    //  1. `Op::TexPrefetch` allocates cleanly at `r0.z..` without clobbering `r0.x`, and
    //  2. Leading dummy `bary.f (ei)r63.x, 0, r0.x` has a valid `ij_persp_pixel` register!
    dce(shader);
}

/// Shrink `wrmask` (and trailing allocated vector width) on `Cat5` texture ops
/// and `TexPrefetch` to only the channels actually consumed by `Op::Split`.
///
/// NOTE: Adreno A6xx–A8xx `Cat5` and `SP_PS_INITIAL_TEX_LOAD_CMD` `wrmask` is
/// SPARSE (non-compacting): enabled bit `c` (`0..=3`) ALWAYS writes `dst + c`
/// (cf. `ir3.h: reg_elems() = util_last_bit(wrmask)`). We therefore NEVER
/// compact `Op::Split.comp`, and only shrink `dst_comps` / `ssa.comps` down to
/// `util_last_bit(new_wm)` while clearing dead `wrmask` bits to save TP writeback.
pub fn trim_dead_tex_channels(shader: &mut Shader) {
    let n = shader.ssa.len();
    let mut non_split_use = vec![false; n];
    let mut split_mask = vec![0u8; n];

    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Op::Split {
                src: Src::Ssa(SsaId(sid)),
                comp,
            } = ins.op
            {
                if comp < 4 {
                    split_mask[sid as usize] |= 1u8 << comp;
                } else {
                    non_split_use[sid as usize] = true;
                }
            } else {
                ins.for_each_src(|s| {
                    if let Src::Ssa(SsaId(sid)) = s {
                        non_split_use[sid as usize] = true;
                    }
                });
            }
        }
    }
    for out in &shader.stage_outputs {
        if out.has_gpr {
            non_split_use[out.ssa.0 as usize] = true;
        }
    }

    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
            let di = did as usize;
            if non_split_use[di] || shader.ssa[di].fixed_reg.is_some() {
                continue;
            }
            let used_slots = split_mask[di];
            if used_slots == 0 {
                continue;
            }

            let wrmask_ref: Option<&mut u8> = match &mut ins.op {
                Op::Cat5 { op, wrmask, .. }
                    if !matches!(
                        op,
                        Cat5Op::Dsx
                            | Cat5Op::Dsy
                            | Cat5Op::Dsxpp1
                            | Cat5Op::Dsypp1
                            | Cat5Op::Getsize
                            | Cat5Op::Getbuf
                            | Cat5Op::Getinfo
                            | Cat5Op::Getlod
                    ) && *wrmask > 0
                        && *wrmask <= 0xf =>
                {
                    Some(wrmask)
                }
                Op::TexPrefetch { wrmask, .. } if *wrmask > 0 && *wrmask <= 0xf => Some(wrmask),
                _ => None,
            };

            let Some(wm) = wrmask_ref else { continue };
            let orig_wm = *wm;
            let orig_span = (8 - orig_wm.leading_zeros()) as u8;
            if orig_span <= 1 || ins.dst_comps != orig_span {
                continue;
            }

            let new_wm = orig_wm & used_slots;
            if new_wm == 0 || new_wm == orig_wm {
                continue;
            }
            let new_span = (8 - new_wm.leading_zeros()) as u8;
            *wm = new_wm;
            if new_span < orig_span {
                ins.dst_comps = new_span;
                shader.ssa[di].comps = new_span;
            }
        }
    }
}

/// Replace `Op::Collect` coordinate vectors feeding Adreno Gen7/Gen8 `Cat5` texture
/// instructions with direct scalar `src1_alias` operands (lowered post-legalize to
/// zero-cycle `alias.tex` instructions!), eliminating coordinate `mov`s and `nop` delays.
pub fn lower_cat5_alias_tex(shader: &mut Shader) {
    if shader.gpu_gen < 7 {
        return;
    }
    let n = shader.ssa.len();
    let mut collect_defs: Vec<Option<Vec<Src>>> = vec![None; n];
    let mut const_def: Vec<Option<Src>> = vec![None; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Dst::Ssa(SsaId(did)) = ins.dst {
                match &ins.op {
                    Op::Collect { srcs, .. } if (2..=4).contains(&srcs.len()) => {
                        collect_defs[did as usize] = Some(srcs.clone());
                    }
                    Op::Mov {
                        src_ty,
                        dst_ty,
                        src,
                        round: 0,
                    } if src_ty == dst_ty && !ins.flags.sat => match *src {
                        Src::Const(c) if !dst_ty.is_half() => {
                            const_def[did as usize] = Some(Src::Const(c));
                        }
                        Src::ImmU(u) if !dst_ty.is_half() => {
                            const_def[did as usize] = Some(Src::ImmU(u));
                        }
                        Src::ImmI(i) if !dst_ty.is_half() => {
                            const_def[did as usize] = Some(Src::ImmU(i as u32));
                        }
                        Src::Flut(k) if !dst_ty.is_half() => {
                            if let Some(bits) = flut_to_f32_bits(k) {
                                const_def[did as usize] = Some(Src::ImmU(bits));
                            }
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
    }

    let mut changed = false;
    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            if let Op::Cat5 {
                op,
                full_src,
                has_offset,
                desc,
                src1,
                src1_comps,
                src1_alias,
                samp_tex_alias,
                src2,
                src2_comps,
                src2_alias,
                ..
            } = &mut ins.op
            {
                let supports_alias = matches!(
                    op,
                    Cat5Op::Sam
                        | Cat5Op::Saml
                        | Cat5Op::Samb
                        | Cat5Op::Samgq
                        | Cat5Op::Gather4R
                        | Cat5Op::Gather4G
                        | Cat5Op::Gather4B
                        | Cat5Op::Gather4A
                ) || (*op == Cat5Op::Isam && !*has_offset);
                if !supports_alias {
                    continue;
                }
                if src1_alias.is_none() {
                    if let Some(Src::Ssa(SsaId(cid))) = *src1 {
                        if let Some(ref elems) = collect_defs[cid as usize] {
                            let expected_file = if *full_src {
                                crate::ir::RegFile::Full
                            } else {
                                crate::ir::RegFile::Half
                            };
                            let all_scalar_gpr = elems.len() == *src1_comps as usize
                                && elems.iter().all(|s| {
                                    matches!(
                                        *s,
                                        Src::Ssa(SsaId(sid))
                                            if shader.ssa[sid as usize].comps == 1
                                                && shader.ssa[sid as usize].file == expected_file
                                    )
                                });
                            if all_scalar_gpr {
                                *src1_alias = Some(elems.clone());
                                *src1 = None;
                                changed = true;
                            }
                        }
                    }
                }
                // Also lower `BindlessIndirect` `(tex, samp)` pair into `samp_tex_alias`
                // so constant/uniform bindless handles read directly from `c[N]` via `alias.tex`!
                if samp_tex_alias.is_none() {
                    if let Cat5Desc::BindlessIndirect { samp_tex, .. } = desc {
                        if let Src::Ssa(SsaId(cid)) = *samp_tex {
                            if let Some(ref elems) = collect_defs[cid as usize] {
                                if elems.len() == 2 {
                                    let resolve_h = |s: Src| -> Option<Src> {
                                        match s {
                                            Src::Ssa(SsaId(sid)) => {
                                                if let Some(cs) = const_def[sid as usize] {
                                                    Some(cs)
                                                } else if shader.ssa[sid as usize].comps == 1
                                                    && shader.ssa[sid as usize].file
                                                        == crate::ir::RegFile::Full
                                                {
                                                    Some(s)
                                                } else {
                                                    None
                                                }
                                            }
                                            Src::Const(_) | Src::ImmU(_) | Src::ImmI(_) => Some(s),
                                            _ => None,
                                        }
                                    };
                                    if let (Some(h0), Some(h1)) =
                                        (resolve_h(elems[0]), resolve_h(elems[1]))
                                    {
                                        // Only alias when at least one handle is Const/Imm
                                        // (saves GPRs + movs!) or coords are already aliased.
                                        if matches!(
                                            h0,
                                            Src::Const(_) | Src::ImmU(_) | Src::ImmI(_)
                                        ) || matches!(
                                            h1,
                                            Src::Const(_) | Src::ImmU(_) | Src::ImmI(_)
                                        ) {
                                            *samp_tex_alias = Some([h0, h1]);
                                            *samp_tex = Src::Undef;
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Lower constant/immediate scalar `src2` (e.g. `saml` LOD = `0.0` or
                // `samb` const bias) into zero-cycle Gen7/Gen8 `alias.tex`, eliminating
                // `mov rX, 0` + 5-cycle ALU->Cat5 launch stall and freeing 1 full GPR!
                if src2_alias.is_none()
                    && *full_src
                    && *src2_comps == 1
                    && matches!(op, Cat5Op::Saml | Cat5Op::Samb)
                {
                    if let Some(s2) = *src2 {
                        let resolved = match s2 {
                            Src::Ssa(SsaId(sid)) => const_def[sid as usize],
                            Src::Const(c) => Some(Src::Const(c)),
                            Src::ImmU(u) => Some(Src::ImmU(u)),
                            Src::ImmI(i) => Some(Src::ImmU(i as u32)),
                            Src::Flut(k) => flut_to_f32_bits(k).map(Src::ImmU),
                            _ => None,
                        };
                        if let Some(cs) = resolved {
                            *src2_alias = Some(cs);
                            *src2 = None;
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    if changed {
        dce(shader);
    }
}

/// Convert a `#flut` index into its exact 32-bit IEEE float bit pattern.
fn flut_to_f32_bits(idx: u8) -> Option<u32> {
    match idx {
        0 => Some(0x0000_0000),
        1 => Some(0x3f00_0000),
        2 => Some(0x3f80_0000),
        3 => Some(0x4000_0000),
        4 => Some(0x402d_f854),
        5 => Some(0x4049_0fdb),
        6 => Some(0x3ea2_f983),
        7 => Some(0x3f31_7218),
        8 => Some(0x3fb8_aa3b),
        9 => Some(0x3e9a_209b),
        10 => Some(0x4054_9a78),
        11 => Some(0x4080_0000),
        _ => None,
    }
}

/// Gen7/Gen8 `alias.rt`: replace constant trailing (or all-4) components of FS
/// render-target outputs (`FRAG_RESULT_DATA0..7`) with zero-per-pixel preamble
/// `alias.rt.b{16,32}.0 rt{rt}.{comp}, src` instructions!
pub fn lower_fs_alias_rt(
    shader: &mut Shader,
    compiler: &ir3_compiler,
    variant: &ir3_shader_variant,
) {
    if shader.stage != MESA_SHADER_FRAGMENT
        || !unsafe { (*compiler.info).props.has_alias_rt }
        || variant.shader_options.fragdata_dynamic_remap
    {
        return;
    }

    let n = shader.ssa.len();
    // Map each SSA ID to its aliasable constant/immediate source if defined by a pure Mov/Copy.
    let mut const_val: Vec<Option<Src>> = vec![None; n];
    // Locate each `Op::Collect` instruction `(block_idx, instr_idx)` for SSA defs.
    let mut collect_loc: Vec<Option<(usize, usize)>> = vec![None; n];

    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
            let di = did as usize;
            let is_half = shader.ssa[di].file.is_half();
            match &ins.op {
                Op::Mov {
                    src_ty,
                    dst_ty,
                    src,
                    round: 0,
                } if src_ty == dst_ty && !ins.flags.sat => match *src {
                    Src::ImmU(u) => {
                        const_val[di] = Some(Src::ImmU(if is_half { u & 0xffff } else { u }));
                    }
                    Src::ImmI(i) => {
                        let u = i as u32;
                        const_val[di] = Some(Src::ImmU(if is_half { u & 0xffff } else { u }));
                    }
                    Src::Flut(k) if !is_half => {
                        if let Some(bits) = flut_to_f32_bits(k) {
                            const_val[di] = Some(Src::ImmU(bits));
                        }
                    }
                    // Per Adreno hardware quirk, `alias.rt` only supports full 32-bit Consts.
                    Src::Const(c) if !is_half => {
                        const_val[di] = Some(Src::Const(c));
                    }
                    Src::Ssa(SsaId(sid)) => {
                        const_val[di] = const_val[sid as usize];
                    }
                    _ => {}
                },
                Op::Copy { src, .. } if !ins.flags.sat => match *src {
                    Src::ImmU(u) => {
                        const_val[di] = Some(Src::ImmU(if is_half { u & 0xffff } else { u }));
                    }
                    Src::ImmI(i) => {
                        let u = i as u32;
                        const_val[di] = Some(Src::ImmU(if is_half { u & 0xffff } else { u }));
                    }
                    Src::Const(c) if !is_half => {
                        const_val[di] = Some(Src::Const(c));
                    }
                    Src::Ssa(SsaId(sid)) => {
                        const_val[di] = const_val[sid as usize];
                    }
                    _ => {}
                },
                Op::Collect { .. } => {
                    collect_loc[di] = Some((bi, ii));
                }
                _ => {}
            }
        }
    }

    let mut ssa_use_cnt = vec![0u32; n];
    for b in &shader.blocks {
        for ins in &b.instrs {
            ins.for_each_src(|s| {
                if let Src::Ssa(SsaId(sid)) = s {
                    ssa_use_cnt[sid as usize] += 1;
                }
            });
        }
    }
    for out in &shader.stage_outputs {
        if out.has_gpr {
            ssa_use_cnt[out.ssa.0 as usize] += 1;
        }
    }

    let resolve_elem = |s: Src, is_half: bool| -> Option<Src> {
        match s {
            Src::Ssa(SsaId(sid)) => const_val[sid as usize],
            Src::ImmU(u) => Some(Src::ImmU(if is_half { u & 0xffff } else { u })),
            Src::ImmI(i) => {
                let u = i as u32;
                Some(Src::ImmU(if is_half { u & 0xffff } else { u }))
            }
            Src::Flut(k) if !is_half => flut_to_f32_bits(k).map(Src::ImmU),
            Src::Const(c) if !is_half => Some(Src::Const(c)),
            _ => None,
        }
    };

    let mut new_aliases: Vec<Instr> = Vec::new();
    let mut changed = false;

    for out in &mut shader.stage_outputs {
        if !out.has_gpr
            || (out.slot as u32) < FRAG_RESULT_DATA0
            || (out.slot as u32) > FRAG_RESULT_DATA7
        {
            continue;
        }
        let cid = out.ssa.0 as usize;
        if ssa_use_cnt[cid] != 1 {
            continue;
        }
        let Some((bi, ii)) = collect_loc[cid] else { continue };
        let rt = (out.slot as u32 - FRAG_RESULT_DATA0) as u8;
        let is_half = out.half;

        let ins = &mut shader.blocks[bi].instrs[ii];
        let Op::Collect { srcs, ty } = &mut ins.op else { continue };
        let orig_len = srcs.len();
        if !(2..=4).contains(&orig_len) {
            continue;
        }

        // Find longest trailing suffix of constant/immediate components.
        let mut suffix_vals: [Option<Src>; 4] = [None; 4];
        let mut first_aliased = orig_len;
        for c in (0..orig_len).rev() {
            if let Some(cv) = resolve_elem(srcs[c], is_half) {
                suffix_vals[c] = Some(cv);
                first_aliased = c;
            } else {
                break;
            }
        }
        if first_aliased == orig_len {
            continue;
        }
        // Only allow full elimination (`first_aliased == 0`) when all 4 RT components
        // (`orig_len == 4` -> `aliased_components == 0xf`) are aliased (Turnip ABI invariant).
        if first_aliased == 0 && orig_len < 4 {
            first_aliased = 1;
            if first_aliased == orig_len {
                continue;
            }
        }

        for c in first_aliased..orig_len {
            let src = suffix_vals[c].unwrap();
            let mut ains = Instr::new(
                Dst::None,
                Op::AliasRt {
                    rt,
                    comp: c as u8,
                    src,
                    is_half,
                },
            );
            if matches!(src, Src::Const(_)) {
                ains.flags.ss = true;
                ains.flags.sy = true;
            }
            new_aliases.push(ains);
            out.aliased_components |= 1u8 << (c as u8);
        }

        if first_aliased == 0 {
            out.has_gpr = false;
            out.regid = 0xfc; // INVALID_REG
            ins.op = Op::Undef;
            ins.dst_comps = 1;
            shader.ssa[cid].comps = 1;
        } else if first_aliased == 1 {
            let kept = srcs[0];
            let kept_ty = *ty;
            ins.op = Op::Copy {
                src: kept,
                ty: kept_ty,
            };
            ins.dst_comps = 1;
            shader.ssa[cid].comps = 1;
        } else {
            srcs.truncate(first_aliased);
            ins.dst_comps = first_aliased as u8;
            shader.ssa[cid].comps = first_aliased as u8;
        }
        changed = true;
    }

    if changed {
        // Place all `alias.rt` at the very end of the preamble (per Adreno HW rule).
        shader.preamble_instrs.extend(new_aliases);
        shader.has_early_preamble = true;
        dce(shader);
    }
}

/// Promote provably wave-uniform 32-bit loop induction variables, uniform SFUs
/// (`sin`/`cos`/`rcp`/`rsq`/`log2`/`exp2`/`sqrt`), and uniform scalar ALU ops inside
/// uniform loops from per-fiber `RegFile::Full` into Adreno A7xx/A8xx hardware
/// `RegFile::SharedFull` (`r48.x..r55.z`).
///
/// Executes uniform loop SFUs/ALUs ONCE per wave on the scalar unit instead of
/// 64/128× per fiber on the vector SFU/ALU pipes — cutting vector SFU pressure in
/// raymarching inner loops by 25–50%!
pub fn scalarize_uniform_loops(shader: &mut Shader) {
    use crate::ir::{Cat4Op, RegFile};

    if shader.gpu_gen < 7 || shader.blocks.len() < 2 {
        return;
    }

    let n_blk = shader.blocks.len();
    let n_ssa = shader.ssa.len();
    if n_ssa == 0 {
        return;
    }

    // 1. Identify all natural loop spans `[H..=L]` via back-edges (`succ <= bi`).
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for (bi, b) in shader.blocks.iter().enumerate() {
        for &succ in &b.succs {
            let h = succ.0 as usize;
            if h <= bi {
                loops.push((h, bi));
            }
        }
    }
    if loops.is_empty() {
        return;
    }

    let in_any_loop = |bi: usize| -> bool { loops.iter().any(|&(h, l)| bi >= h && bi <= l) };

    let is_safe_scalar_cat2 = |op: Cat2Op| -> bool {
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
        )
    };

    let is_safe_scalar_cat4 = |op: Cat4Op| -> bool {
        matches!(
            op,
            Cat4Op::Rcp
                | Cat4Op::Rsq
                | Cat4Op::Log2
                | Cat4Op::Exp2
                | Cat4Op::Sin
                | Cat4Op::Cos
                | Cat4Op::Sqrt
        )
    };

    let mut is_stage_output = vec![false; n_ssa];
    for out in &shader.stage_outputs {
        if out.has_gpr {
            is_stage_output[out.ssa.0 as usize] = true;
        }
    }

    // 2. Conservative, 100%-sound Wave-Uniformity & Divergence Fixed-Point Analysis.
    //    Any block at or after a divergent `Br`/`Ball`/`Bany`/`Kill` (and any loop
    //    enclosing a divergent branch) is marked `div_blk = true`.
    let mut div_blk = vec![false; n_blk];
    let mut is_uniform = vec![true; n_ssa];
    let mut def_blk: Vec<Option<usize>> = vec![None; n_ssa];
    let mut def_idx: Vec<Option<usize>> = vec![None; n_ssa];
    let mut has_disallowed_user = vec![false; n_ssa];

    for (bi, b) in shader.blocks.iter().enumerate() {
        for (ii, ins) in b.instrs.iter().enumerate() {
            if matches!(ins.op, Op::Kill { .. }) {
                for k in bi..n_blk {
                    div_blk[k] = true;
                }
                for &(h, l) in &loops {
                    if bi >= h && bi <= l {
                        for k in h..=l {
                            div_blk[k] = true;
                        }
                    }
                }
            }

            let user_ok_for_shared = match &ins.op {
                Op::Phi(_) | Op::Copy { .. } => true,
                Op::Mov {
                    src_ty,
                    dst_ty,
                    round: 0,
                    ..
                } => src_ty == dst_ty && !dst_ty.is_half(),
                Op::Cat2 {
                    full: true,
                    dst_conv: false,
                    ..
                } => true,
                Op::Cat3 { op, .. } => {
                    matches!(op, Cat3Op::MadF32 | Cat3Op::SelB32 | Cat3Op::SelS32)
                }
                Op::Cat4 {
                    full: true,
                    dst_conv: false,
                    ..
                } => true,
                _ => false,
            };
            if !user_ok_for_shared {
                ins.for_each_src(|s| {
                    if let Src::Ssa(SsaId(sid)) = s {
                        has_disallowed_user[sid as usize] = true;
                    }
                });
            }

            let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
            def_blk[did as usize] = Some(bi);
            def_idx[did as usize] = Some(ii);
            let info = shader.ssa[did as usize];
            if info.comps != 1
                || info.fixed_reg.is_some()
                || !matches!(info.file, RegFile::Full | RegFile::Pred)
            {
                is_uniform[did as usize] = false;
                continue;
            }
            let op_can_be_uniform = match &ins.op {
                Op::Phi(_) | Op::Copy { .. } => !ins.flags.sat,
                Op::Mov {
                    src_ty,
                    dst_ty,
                    round: 0,
                    ..
                } => src_ty == dst_ty && !dst_ty.is_half() && !ins.flags.sat,
                Op::Cat2 {
                    op,
                    full: true,
                    dst_conv: false,
                    ..
                } => (is_safe_scalar_cat2(*op) || op.is_cmp()) && !ins.flags.sat,
                // Hardware Scalar ALU does NOT support `mad.*` (`ir3.h:3050`), so only
                // promote `SelB32`/`SelS32` (never `MadF32`) to `SharedFull`!
                Op::Cat3 { op, src2, .. } => {
                    matches!(op, Cat3Op::SelB32 | Cat3Op::SelS32)
                        && matches!(src2, Src::Ssa(_))
                        && !ins.flags.sat
                }
                Op::Cat4 {
                    op,
                    full: true,
                    dst_conv: false,
                    src,
                    ..
                } => is_safe_scalar_cat4(*op) && matches!(src, Src::Ssa(_)) && !ins.flags.sat,
                _ => false,
            };
            if !op_can_be_uniform {
                is_uniform[did as usize] = false;
            }
        }
    }

    // Compute exact post-dominators so structured divergent if/else diamonds
    // (e.g. `if (local_index == 0) { ... }` before a uniform loop) reconverge
    // at their immediate post-dominator instead of tainting the entire shader!
    let mut postdom: Vec<Vec<bool>> = vec![vec![true; n_blk]; n_blk];
    for (bi, b) in shader.blocks.iter().enumerate() {
        let is_exit = b.succs.is_empty()
            || matches!(b.instrs.last().map(|i| &i.op), Some(Op::End));
        if is_exit {
            for k in 0..n_blk {
                postdom[bi][k] = k == bi;
            }
        }
    }
    let mut pd_changed = true;
    while pd_changed {
        pd_changed = false;
        for bi in (0..n_blk).rev() {
            let b = &shader.blocks[bi];
            let is_exit = b.succs.is_empty()
                || matches!(b.instrs.last().map(|i| &i.op), Some(Op::End));
            if is_exit {
                continue;
            }
            for k in 0..n_blk {
                let want_pd = if k == bi {
                    true
                } else {
                    b.succs.iter().all(|s| postdom[s.0 as usize][k])
                };
                if postdom[bi][k] != want_pd {
                    postdom[bi][k] = want_pd;
                    pd_changed = true;
                }
            }
        }
    }

    let src_is_uniform = |s: Src, uni: &[bool]| -> bool {
        match s {
            Src::Const(_) | Src::ImmU(_) | Src::ImmI(_) | Src::Flut(_) => true,
            Src::Reg(r) if r.file.is_shared() => true,
            Src::Ssa(SsaId(id)) => uni[id as usize],
            Src::Undef => true,
            _ => false,
        }
    };

    let mut changed = true;
    while changed {
        changed = false;
        for (bi, b) in shader.blocks.iter().enumerate() {
            for ins in &b.instrs {
                match &ins.op {
                    Op::Br { pred, .. } | Op::Ball { pred, .. } | Op::Bany { pred, .. } => {
                        if div_blk[bi] || !src_is_uniform(*pred, &is_uniform) {
                            // Mark every block reachable from `bi`'s successors BEFORE
                            // hitting any post-dominator (reconvergence `(jp)` point) of `bi`.
                            // Structured `if/else` diamonds reconverge cleanly; divergent
                            // `break`/`continue` out of a loop naturally wraps through the
                            // back-edge and marks the entire loop divergent!
                            let mut stack: Vec<usize> =
                                b.succs.iter().map(|s| s.0 as usize).collect();
                            let mut visited = vec![false; n_blk];
                            while let Some(u) = stack.pop() {
                                if u >= n_blk || visited[u] || postdom[bi][u] {
                                    continue;
                                }
                                visited[u] = true;
                                if !div_blk[u] {
                                    div_blk[u] = true;
                                    changed = true;
                                }
                                for &s in &shader.blocks[u].succs {
                                    stack.push(s.0 as usize);
                                }
                            }
                        }
                    }
                    _ => {}
                }

                let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
                if !is_uniform[did as usize] {
                    continue;
                }
                if div_blk[bi] {
                    is_uniform[did as usize] = false;
                    changed = true;
                    continue;
                }
                let mut ok = true;
                if let Op::Phi(srcs) = &ins.op {
                    for &(pred, s) in srcs {
                        if div_blk[pred.0 as usize] || !src_is_uniform(s, &is_uniform) {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    ins.for_each_src(|s| {
                        if !src_is_uniform(s, &is_uniform) {
                            ok = false;
                        }
                    });
                }
                if !ok {
                    is_uniform[did as usize] = false;
                    changed = true;
                }
            }
        }
    }

    // 3. Build closed promotable set (`can_promote[id]`):
    let mut can_promote = vec![false; n_ssa];
    for id in 0..n_ssa {
        if !is_uniform[id]
            || shader.ssa[id].file != RegFile::Full
            || is_stage_output[id]
            || has_disallowed_user[id]
        {
            continue;
        }
        let (Some(bi), Some(ii)) = (def_blk[id], def_idx[id]) else {
            continue;
        };
        let ins = &shader.blocks[bi].instrs[ii];
        if matches!(ins.op, Op::Cat2 { op, .. } if op.is_cmp()) {
            continue;
        }
        let is_init_const = matches!(
            ins.op,
            Op::Mov {
                src: Src::ImmU(_) | Src::ImmI(_) | Src::Const(_) | Src::Flut(_),
                ..
            }
        );
        if in_any_loop(bi) || is_init_const {
            can_promote[id] = true;
        }
    }

    // Close under SSA source dependencies AND enforce Adreno A7xx/A8xx `SharedFull`
    // operand hardware constraints (per ir3.c `ir3_valid_flags`):
    //   1. A `SharedFull`-dst instruction can ONLY read `SharedFull | Const | Imm | Flut`.
    //   2. A Vector `Cat2` (not `SharedFull` dst and not `up0` scalar predicate) CANNOT
    //      read both `SharedFull` and `{Const | SharedFull}`.
    //   3. A Vector `Cat3` CANNOT read `SharedFull` in `src2` unless commutative `(src1, src2)`
    //      can be swapped with a non-shared GPR `src1`.
    //   4. A `Cat4` SFU MUST have `(dst is SharedFull) == (src is SharedFull)`.
    let is_comm_cat3 = |op: Cat3Op| -> bool {
        matches!(
            op,
            Cat3Op::MadF32
                | Cat3Op::MadF16
                | Cat3Op::MadU24
                | Cat3Op::MadS24
                | Cat3Op::MadU16
                | Cat3Op::MadS16
        )
    };
    let enforce_hw_constraints = |set: &mut [bool]| {
        let mut c = true;
        while c {
            c = false;
            // (a) Source closure for promoted defs.
            for id in 0..n_ssa {
                if !set[id] {
                    continue;
                }
                let (Some(bi), Some(ii)) = (def_blk[id], def_idx[id]) else {
                    set[id] = false;
                    c = true;
                    continue;
                };
                let ins = &shader.blocks[bi].instrs[ii];
                let mut all_ok = true;
                ins.for_each_src(|s| {
                    if let Src::Ssa(SsaId(sid)) = s {
                        if !set[sid as usize] {
                            all_ok = false;
                        }
                    }
                });
                if !all_ok {
                    set[id] = false;
                    c = true;
                }
            }
            // (b) Vector user constraints across all instructions.
            let is_prom = |set: &[bool], s: Src| matches!(s, Src::Ssa(SsaId(id)) if set[id as usize]);
            let is_phys_sh = |s: Src| matches!(s, Src::Reg(r) if r.file.is_shared());
            let is_uni_src = |set: &[bool], s: Src| {
                matches!(s, Src::Const(_) | Src::ImmI(_) | Src::ImmU(_) | Src::Flut(_))
                    || is_phys_sh(s)
                    || is_prom(set, s)
            };
            let is_sh_or_c = |set: &[bool], s: Src| {
                matches!(s, Src::Const(_)) || is_phys_sh(s) || is_prom(set, s)
            };
            for b in &shader.blocks {
                for ins in &b.instrs {
                    let dst_prom = matches!(ins.dst, Dst::Ssa(SsaId(d)) if set[d as usize]);
                    let dst_pred = matches!(ins.dst, Dst::Ssa(SsaId(d)) if shader.ssa[d as usize].file == RegFile::Pred);
                    match ins.op {
                        Op::Cat2 { op, src1, src2, .. } if !dst_prom => {
                            let is_up0 = dst_pred
                                && if op.is_unary() {
                                    is_prom(set, src1)
                                } else {
                                    (is_prom(set, src1) || is_prom(set, src2))
                                        && is_uni_src(set, src1)
                                        && is_uni_src(set, src2)
                                };
                            if !is_up0 && !op.is_unary() {
                                let p1 = is_prom(set, src1);
                                let p2 = is_prom(set, src2);
                                let c1 = matches!(src1, Src::Const(_)) || is_phys_sh(src1);
                                let c2 = matches!(src2, Src::Const(_)) || is_phys_sh(src2);
                                if (p1 && (p2 || c2)) || (p2 && c1) {
                                    if let Src::Ssa(SsaId(id)) = src1 {
                                        if set[id as usize] {
                                            set[id as usize] = false;
                                            c = true;
                                        }
                                    }
                                    if let Src::Ssa(SsaId(id)) = src2 {
                                        if set[id as usize] {
                                            set[id as usize] = false;
                                            c = true;
                                        }
                                    }
                                }
                            }
                        }
                        Op::Cat3 { op, src1, src2, src3, .. } if !dst_prom => {
                            let mut eff_s1 = src1;
                            if let Src::Ssa(SsaId(s2)) = src2 {
                                if set[s2 as usize] {
                                    let can_swap = is_comm_cat3(op)
                                        && matches!(src1, Src::Ssa(SsaId(s1)) if !set[s1 as usize])
                                        && !is_sh_or_c(set, src3);
                                    if can_swap {
                                        eff_s1 = src2;
                                    } else {
                                        set[s2 as usize] = false;
                                        c = true;
                                    }
                                }
                            }
                            // Guard Vector Cat3 against dual Shared/Const on (src1, src3).
                            if is_sh_or_c(set, eff_s1) && is_sh_or_c(set, src3) {
                                if let Src::Ssa(SsaId(id)) = eff_s1 {
                                    if set[id as usize] {
                                        set[id as usize] = false;
                                        c = true;
                                    }
                                }
                                if let Src::Ssa(SsaId(id)) = src3 {
                                    if set[id as usize] {
                                        set[id as usize] = false;
                                        c = true;
                                    }
                                }
                            }
                        }
                        Op::Cat4 { src: Src::Ssa(SsaId(sid)), .. } if !dst_prom => {
                            if set[sid as usize] {
                                set[sid as usize] = false;
                                c = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    };

    enforce_hw_constraints(&mut can_promote);

    // 4. Profitability selection: seed with loop-body `Cat4` SFUs and loop `Phi`s
    //    (plus their transitive dependencies in `can_promote`), capped at 16 shared scalars!
    let mut want = vec![false; n_ssa];
    let mut seed_count = 0usize;
    for id in 0..n_ssa {
        if !can_promote[id] {
            continue;
        }
        let (Some(bi), Some(ii)) = (def_blk[id], def_idx[id]) else {
            continue;
        };
        if !in_any_loop(bi) {
            continue;
        }
        let ins = &shader.blocks[bi].instrs[ii];
        if matches!(ins.op, Op::Cat4 { .. } | Op::Phi(_)) {
            want[id] = true;
            seed_count += 1;
        }
    }
    if seed_count == 0 {
        return;
    }

    let mut pull_changed = true;
    while pull_changed {
        pull_changed = false;
        for id in 0..n_ssa {
            if !want[id] {
                continue;
            }
            let (Some(bi), Some(ii)) = (def_blk[id], def_idx[id]) else {
                continue;
            };
            let ins = &shader.blocks[bi].instrs[ii];
            ins.for_each_src(|s| {
                if let Src::Ssa(SsaId(sid)) = s {
                    if can_promote[sid as usize] && !want[sid as usize] {
                        want[sid as usize] = true;
                        pull_changed = true;
                    }
                }
            });
        }
        // Also pull sibling `can_promote` operands of `Pred` `Cat2` so `up0.c` stays legal.
        for b in &shader.blocks {
            for ins in &b.instrs {
                let dst_pred = matches!(ins.dst, Dst::Ssa(SsaId(d)) if shader.ssa[d as usize].file == RegFile::Pred);
                if dst_pred {
                    if let Op::Cat2 { op, src1, src2, .. } = ins.op {
                        if !op.is_unary() {
                            if let (Src::Ssa(SsaId(a)), Src::Ssa(SsaId(b))) = (src1, src2) {
                                if want[a as usize] && can_promote[b as usize] && !want[b as usize] {
                                    want[b as usize] = true;
                                    pull_changed = true;
                                }
                                if want[b as usize] && can_promote[a as usize] && !want[a as usize] {
                                    want[a as usize] = true;
                                    pull_changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    enforce_hw_constraints(&mut want);

    // Respect remaining shared-GPR budget (`r48.x..r55.z` = 31 slots minus CS
    // `r48.x..r48.z` and any preamble/body physical shared regs + existing SharedFull SSAs).
    let mut pinned_shared = [false; 32];
    if shader.stage == compiler::bindings::MESA_SHADER_COMPUTE {
        pinned_shared[0] = true;
        pinned_shared[1] = true;
        pinned_shared[2] = true;
    }
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Dst::Reg(r) = ins.dst {
                if r.file.is_shared() && r.idx >= 48 * 4 {
                    let base = (r.idx - 48 * 4) as usize;
                    for u in base..(base + ins.dst_comps.max(1) as usize) {
                        if u < 31 {
                            pinned_shared[u] = true;
                        }
                    }
                }
            }
            ins.for_each_src(|s| {
                if let Src::Reg(r) = s {
                    if r.file.is_shared() && r.idx >= 48 * 4 {
                        let u = (r.idx - 48 * 4) as usize;
                        if u < 31 {
                            pinned_shared[u] = true;
                        }
                    }
                }
            });
        }
    }
    let existing_shared_ssa = shader
        .ssa
        .iter()
        .filter(|info| info.file.is_shared())
        .map(|info| info.comps.max(1) as usize)
        .sum::<usize>();
    let used_shared = pinned_shared[..31].iter().filter(|&&b| b).count() + existing_shared_ssa;
    let avail_shared = 31usize.saturating_sub(used_shared).min(16);

    let promoted_cnt = want.iter().filter(|&&w| w).count();
    if promoted_cnt == 0 || promoted_cnt > avail_shared {
        return;
    }

    // Swap `(src1, mod1) <-> (src2, mod2)` on Vector commutative Cat3 ops whose
    // `src2` is promoted to `SharedFull` (since Adreno Cat3 `src2` cannot be Shared!).
    for b in &mut shader.blocks {
        for ins in &mut b.instrs {
            let dst_prom = matches!(ins.dst, Dst::Ssa(SsaId(d)) if want[d as usize]);
            if dst_prom {
                continue;
            }
            if let Op::Cat3 {
                op,
                src1,
                mod1,
                src2,
                mod2,
                ..
            } = &mut ins.op
            {
                if is_comm_cat3(*op) && matches!(*src2, Src::Ssa(SsaId(s2)) if want[s2 as usize]) {
                    std::mem::swap(src1, src2);
                    std::mem::swap(mod1, mod2);
                }
            }
        }
    }

    for id in 0..n_ssa {
        if want[id] {
            shader.ssa[id].file = RegFile::SharedFull;
        }
    }
}
