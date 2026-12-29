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
    FRAG_RESULT_DATA0, FRAG_RESULT_DATA7, MESA_SHADER_FRAGMENT, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL,
};
use ir_next_bindings::{ir3_compiler, ir3_shader_variant};

use crate::ir::{
    Cat2Op, Cat3Op, Cat5Desc, Cat5Op, Dst, Instr, Op, Reg, Shader, Src, SrcMod, SsaId,
};
use crate::isa::HwType;

pub fn optimize(shader: &mut Shader) {
    // Run two clean passes: split/collect simplify + copy-prop + fold + mad-fuse + dce.
    for _ in 0..2 {
        simplify_split_collect(shader);
        copy_prop(shader);
        fold_modifiers_and_imms(shader);
        fuse_mad(shader);
        dce(shader);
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
                    if is_comm_12 {
                        let s1_is_const = matches!(
                            *src1,
                            Src::Const(_)
                        ) || matches!(
                            *src1,
                            Src::Ssa(id) if matches!(const_def[id.0 as usize], Some((_, cf)) if cf == is_full)
                        );
                        if !s1_is_const {
                            if let Src::Ssa(id2) = *src2 {
                                if matches!(const_def[id2.0 as usize], Some((_, cf)) if cf == is_full) {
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
                        }
                    }
                    if let Src::Ssa(id) = *src3 {
                        if let Some((c, c_full)) = const_def[id.0 as usize] {
                            if c_full == is_full {
                                *src3 = Src::Const(c);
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
                    if let Src::Ssa(id) = *src {
                        if let Some((orig, m, m_full)) = fmod_def[id.0 as usize] {
                            if m_full == *full {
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
                    if matches!(src1, Src::Ssa(_) | Src::Const(_)) && matches!(src2, Src::Ssa(_)) {
                        mul_defs[dst.0 as usize] = Some(MulInfo {
                            full,
                            src1,
                            neg1: mod1.has_neg(),
                            src2,
                            neg2: mod2.has_neg(),
                        });
                    } else if matches!(src2, Src::Const(_)) && matches!(src1, Src::Ssa(_)) {
                        // Commute `mul.f(gpr, const)` -> `mad(const, gpr, c)`.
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
                    if m.full != full || !matches!(add_src, Src::Ssa(_) | Src::Const(_)) {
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

    // Map SSA defs in block 0 for `BaryF` and 2-component `Collect`.
    let n_ssa = shader.ssa.len();
    let mut bary_inloc: Vec<Option<u16>> = vec![None; n_ssa];
    let mut collect2: Vec<Option<(SsaId, SsaId)>> = vec![None; n_ssa];
    for ins in &shader.blocks[0].instrs {
        let Dst::Ssa(SsaId(did)) = ins.dst else { continue };
        match &ins.op {
            Op::BaryF { inloc, ij, .. } if *ij == Src::Ssa(ij_id) => {
                bary_inloc[did as usize] = Some(*inloc);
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
                full_src: true,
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

/// Shrink `wrmask` and allocated vector width on `Cat5` texture ops and `TexPrefetch`
/// to only the channels actually consumed by `Op::Split` (e.g. `xyzw` -> `xyz`),
/// saving 25–75% of texture writeback bandwidth and register pressure.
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

    // Track which SSA IDs were trimmed so we can compact their `Split.comp` indices.
    let mut remap: Vec<Option<[u8; 4]>> = vec![None; n];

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
                        Cat5Op::Dsx | Cat5Op::Dsy | Cat5Op::Dsxpp1 | Cat5Op::Dsypp1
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
            let orig_comps = orig_wm.count_ones() as u8;
            if orig_comps <= 1 || ins.dst_comps != orig_comps {
                continue;
            }

            // Map each enabled bit of `orig_wm` (logical slot 0..orig_comps) to new mask.
            let mut new_wm = 0u8;
            let mut slot_to_new = [0u8; 4];
            let mut logical = 0u8;
            let mut compacted = 0u8;
            for hw_bit in 0..4u8 {
                if (orig_wm & (1u8 << hw_bit)) != 0 {
                    if (used_slots & (1u8 << logical)) != 0 {
                        new_wm |= 1u8 << hw_bit;
                        slot_to_new[logical as usize] = compacted;
                        compacted += 1;
                    }
                    logical += 1;
                }
            }

            if new_wm != 0 && new_wm != orig_wm && compacted < orig_comps {
                *wm = new_wm;
                ins.dst_comps = compacted;
                shader.ssa[di].comps = compacted;
                remap[di] = Some(slot_to_new);
            }
        }
    }

    if remap.iter().any(|r| r.is_some()) {
        for b in &mut shader.blocks {
            for ins in &mut b.instrs {
                if let Op::Split {
                    src: Src::Ssa(SsaId(sid)),
                    comp,
                } = &mut ins.op
                {
                    if let Some(map) = remap[*sid as usize] {
                        if (*comp as usize) < 4 {
                            *comp = map[*comp as usize];
                        }
                    }
                }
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
    for b in &shader.blocks {
        for ins in &b.instrs {
            if let Dst::Ssa(SsaId(did)) = ins.dst {
                if let Op::Collect { srcs, .. } = &ins.op {
                    if (2..=4).contains(&srcs.len()) {
                        collect_defs[did as usize] = Some(srcs.clone());
                    }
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
                src1,
                src1_comps,
                src1_alias,
                ..
            } = &mut ins.op
            {
                if src1_alias.is_some() {
                    continue;
                }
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
                let Some(Src::Ssa(SsaId(cid))) = *src1 else {
                    continue;
                };
                let Some(ref elems) = collect_defs[cid as usize] else {
                    continue;
                };
                if elems.len() != *src1_comps as usize {
                    continue;
                }
                let expected_file = if *full_src {
                    crate::ir::RegFile::Full
                } else {
                    crate::ir::RegFile::Half
                };
                let all_scalar_gpr = elems.iter().all(|s| {
                    matches!(
                        *s,
                        Src::Ssa(SsaId(sid))
                            if shader.ssa[sid as usize].comps == 1
                                && shader.ssa[sid as usize].file == expected_file
                    )
                });
                if !all_scalar_gpr {
                    continue;
                }
                *src1_alias = Some(elems.clone());
                *src1 = None;
                changed = true;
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
