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

use crate::ir::{Cat2Op, Cat3Op, Dst, Op, Shader, Src, SrcMod, SsaId};

pub fn optimize(shader: &mut Shader) {
    // Run two clean passes: copy-prop + fold + mad-fuse + dce.
    for _ in 0..2 {
        copy_prop(shader);
        fold_modifiers_and_imms(shader);
        fuse_mad(shader);
        dce(shader);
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

/// Fold standalone `absneg.f` into downstream float Cat2/Cat4 instructions,
/// and fold 11-bit signed constants from `Mov(Imm)` into Cat2 `#multisrc`.
fn fold_modifiers_and_imms(shader: &mut Shader) {
    let n = shader.ssa.len();
    // Map SSA -> (src, mod) for pure absneg.f instructions, SSA -> i32 for imm11,
    // and SSA -> const_comp for pure `Mov(Const)`.
    let mut fmod_def: Vec<Option<(Src, SrcMod, bool)>> = vec![None; n];
    let mut imm11_def: Vec<Option<(i32, bool)>> = vec![None; n];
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
                } if src_ty == dst_ty && (-1024..=1023).contains(val) => {
                    imm11_def[dst.0 as usize] = Some((*val, !dst_ty.is_half()));
                }
                Op::Mov {
                    src_ty,
                    dst_ty,
                    src: Src::ImmU(val),
                    round: 0,
                } if src_ty == dst_ty && *val <= 1023 => {
                    imm11_def[dst.0 as usize] = Some((*val as i32, !dst_ty.is_half()));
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
                    // Fold fneg/fabs into float Cat2 sources.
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

                    // Fold small integer immediates into Cat2 src2 (never both immeds,
                    // and never into float ops since Cat2 integer imm isn't float!).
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

                    // Fold preamble/push constant loads directly into Cat2 `#multisrc`
                    // (Adreno allows at most one non-GPR operand per Cat2 instruction).
                    let has_non_gpr = |s: Src| !matches!(s, Src::Ssa(_) | Src::Reg(_));
                    if op.is_unary() {
                        if let Src::Ssa(id) = *src1 {
                            if let Some((c, c_full)) = const_def[id.0 as usize] {
                                if c_full == *full {
                                    *src1 = Src::Const(c);
                                }
                            }
                        }
                    } else if !has_non_gpr(*src1) && !has_non_gpr(*src2) {
                        if let Src::Ssa(id) = *src2 {
                            if let Some((c, c_full)) = const_def[id.0 as usize] {
                                if c_full == *full {
                                    *src2 = Src::Const(c);
                                }
                            }
                        } else if let Src::Ssa(id) = *src1 {
                            if let Some((c, c_full)) = const_def[id.0 as usize] {
                                if c_full == *full {
                                    *src1 = Src::Const(c);
                                }
                            }
                        }
                    }
                }
                Op::Cat3 {
                    op,
                    src1,
                    src2,
                    src3,
                    ..
                } => {
                    // Cat3 allows at most one constant in src1 or src3 (never src2!).
                    let is_full = !matches!(
                        op,
                        crate::ir::Cat3Op::MadF16
                            | crate::ir::Cat3Op::MadU16
                            | crate::ir::Cat3Op::MadS16
                            | crate::ir::Cat3Op::SelB16
                            | crate::ir::Cat3Op::SelS16
                    );
                    let _ = src2;
                    if !matches!(src1, Src::Const(_)) && !matches!(src3, Src::Const(_)) {
                        if let Src::Ssa(id) = *src3 {
                            if let Some((c, c_full)) = const_def[id.0 as usize] {
                                if c_full == is_full {
                                    *src3 = Src::Const(c);
                                }
                            }
                        } else if let Src::Ssa(id) = *src1 {
                            if let Some((c, c_full)) = const_def[id.0 as usize] {
                                if c_full == is_full {
                                    *src1 = Src::Const(c);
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
                if !mod1.has_abs()
                    && !mod2.has_abs()
                    && matches!(src1, Src::Ssa(_) | Src::Const(_))
                    && matches!(src2, Src::Ssa(_))
                {
                    mul_defs[dst.0 as usize] = Some(MulInfo {
                        full,
                        src1,
                        neg1: mod1.has_neg(),
                        src2,
                        neg2: mod2.has_neg(),
                    });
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
                    // Cat3 cannot have two const srcs; ensure at most one const.
                    if matches!(m.src1, Src::Const(_)) && matches!(add_src, Src::Const(_)) {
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
fn dce(shader: &mut Shader) {
    let n = shader.ssa.len();
    let mut live = vec![false; n];
    // Seed live set with all stage outputs (VS varyings / FS color & depth).
    for out in &shader.stage_outputs {
        live[out.ssa.0 as usize] = true;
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
