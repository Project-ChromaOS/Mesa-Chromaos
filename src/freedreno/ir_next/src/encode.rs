// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: A7xx / A8xx XML-driven Machine Code Encoder & `ir3_shader_variant`
// metadata publisher.
//
// Every 64-bit hardware instruction word is emitted through the auto-generated
// `isa_gen` encoders (derived directly from `src/freedreno/isa/ir3.xml`).

use ir_next_bindings::{
    ir3_compiler, ir3_shader_variant, irn_variant_add_stage_input, irn_variant_add_stage_output,
    irn_variant_add_sysval_input, irn_variant_add_tex_prefetch, irn_variant_const_state,
    irn_variant_set_bin, IR3_CONST_ALLOC_PUSH_CONSTS, IR3_PUSH_CONSTS_SHARED_PREAMBLE,
};

use crate::ir::{
    AtomicOp, Cat2Op, Cat3Op, Cat4Op, Cat5Desc, Cat5Op, Instr, Op, QuadMode, Reg, Shader,
    ShflMode, Src, SrcMod,
};
use crate::isa::{
    self, enc_cat3_const, enc_cat3_flut, enc_cat3_gpr, enc_dst_cat2, enc_multisrc_const,
    enc_multisrc_flut, enc_multisrc_gpr, enc_multisrc_imm, enc_reg_const, enc_reg_gpr, hw_reg_id,
    HwType, IsaCat5S2enBindlessDescMode, IsaCat6ShflMode, IsaCat6SrcMode,
};
use crate::legalize::LinearProgram;

pub struct EncodeStats {
    pub instr_count: usize,
    pub nop_count: usize,
    pub preamble_instrs: u32,
    pub constlen: u32,
}

fn enc_multisrc(s: Src, full: bool, m: SrcMod, last: bool) -> Result<u32, String> {
    match s {
        Src::Reg(r) => Ok(enc_multisrc_gpr(r, last, m)),
        Src::ImmI(i) => Ok(enc_multisrc_imm(i, m)),
        Src::ImmU(u) if u <= 1023 => Ok(enc_multisrc_imm(u as i32, m)),
        Src::Flut(idx) => Ok(enc_multisrc_flut(idx, full, m)),
        Src::Const(c) => Ok(enc_multisrc_const(c, m)),
        other => Err(format!("invalid multisrc operand: {other:?}")),
    }
}

fn enc_cat3_src(s: Src, half: bool, gpu_gen: u32, last: bool) -> Result<u32, String> {
    match s {
        Src::Reg(r) => Ok(enc_cat3_gpr(r, last)),
        Src::Const(c) => Ok(enc_cat3_const(c)),
        Src::Flut(idx) if gpu_gen >= 8 => Ok(enc_cat3_flut(idx, half)),
        other => Err(format!("invalid cat3 src operand: {other:?}")),
    }
}

fn preamble_needs_trailing_sync_nop(shader: &Shader) -> bool {
    shader
        .preamble_instrs
        .iter()
        .any(|i| matches!(i.op, Op::LdcK { .. } | Op::Stc { .. }))
}

/// Exact number of 64-bit hardware preamble instructions emitted before `program.instrs[0]`.
pub fn preamble_instr_count(shader: &Shader, v: &ir3_shader_variant) -> usize {
    let cs_ptr = unsafe { irn_variant_const_state(v) };
    let emit_stsc = shader.gpu_gen >= 7
        && v.shader_options.push_consts_type == IR3_PUSH_CONSTS_SHARED_PREAMBLE
        && v.shader_options.push_consts_dwords > 0
        && !cs_ptr.is_null();
    let emit_general_preamble = shader.gpu_gen >= 7 && !shader.preamble_instrs.is_empty();
    if !(emit_stsc || emit_general_preamble) {
        return 0;
    }
    let body = usize::from(emit_stsc)
        + usize::from(emit_stsc && emit_general_preamble)
        + shader.preamble_instrs.len()
        + usize::from(emit_general_preamble && preamble_needs_trailing_sync_nop(shader));
    body + 3
}

fn dst_reg(ins: &Instr) -> Result<Reg, String> {
    ins.dst
        .as_reg()
        .ok_or_else(|| format!("expected allocated dst reg on {:?}", ins.op))
}

fn encode_one(ins: &Instr, rel_branch: i32, gpu_gen: u32) -> Result<u64, String> {
    let f = &ins.flags;
    match &ins.op {
        Op::Nop => Ok(isa::EncNop {
            repeat: f.repeat as u32,
            ss: f.ss,
            sy: f.sy,
            jp: f.jp,
            eogm: f.eogm,
            eq: f.eq,
            ..Default::default()
        }
        .encode()),

        Op::End => Ok(isa::EncEnd {
            ss: f.ss,
            sy: f.sy,
            jp: f.jp,
            ..Default::default()
        }
        .encode()),

        Op::Jump { .. } => Ok(isa::EncJump {
            immed: rel_branch,
            ss: f.ss,
            sy: f.sy,
            jp: f.jp,
            ..Default::default()
        }
        .encode()),

        Op::Br { pred, inv, .. } => {
            let pr = pred
                .as_reg()
                .ok_or_else(|| format!("br pred must be reg: {pred:?}"))?;
            Ok(isa::EncBr {
                immed: rel_branch,
                comp1: (pr.idx & 3) as u32,
                inv1: *inv,
                ss: f.ss,
                sy: f.sy,
                jp: f.jp,
                ..Default::default()
            }
            .encode())
        }

        Op::Ball { pred, inv, .. } => {
            let pr = pred
                .as_reg()
                .ok_or_else(|| format!("ball pred must be reg: {pred:?}"))?;
            Ok(isa::EncBall {
                immed: rel_branch,
                comp1: (pr.idx & 3) as u32,
                inv1: *inv,
                ss: f.ss,
                sy: f.sy,
                jp: f.jp,
                ..Default::default()
            }
            .encode())
        }

        Op::Bany { pred, inv, .. } => {
            let pr = pred
                .as_reg()
                .ok_or_else(|| format!("bany pred must be reg: {pred:?}"))?;
            Ok(isa::EncBany {
                immed: rel_branch,
                comp1: (pr.idx & 3) as u32,
                inv1: *inv,
                ss: f.ss,
                sy: f.sy,
                jp: f.jp,
                ..Default::default()
            }
            .encode())
        }

        Op::BrRel { pred, inv, rel } => {
            let pr = pred.as_reg().ok_or("br.rel pred must be reg")?;
            Ok(isa::EncBr {
                immed: *rel,
                comp1: (pr.idx & 3) as u32,
                inv1: *inv,
                ss: f.ss,
                sy: f.sy,
                jp: f.jp,
                ..Default::default()
            }
            .encode())
        }

        Op::BallRel { pred, inv, rel } => {
            let pr = pred.as_reg().ok_or("ball.rel pred must be reg")?;
            Ok(isa::EncBall {
                immed: *rel,
                comp1: (pr.idx & 3) as u32,
                inv1: *inv,
                ss: f.ss,
                sy: f.sy,
                jp: f.jp,
                ..Default::default()
            }
            .encode())
        }

        Op::BanyRel { pred, inv, rel } => {
            let pr = pred.as_reg().ok_or("bany.rel pred must be reg")?;
            Ok(isa::EncBany {
                immed: *rel,
                comp1: (pr.idx & 3) as u32,
                inv1: *inv,
                ss: f.ss,
                sy: f.sy,
                jp: f.jp,
                ..Default::default()
            }
            .encode())
        }

        Op::GetoneRel { rel } => Ok(isa::EncGetone {
            immed: *rel,
            ss: f.ss,
            sy: f.sy,
            jp: f.jp,
            ..Default::default()
        }
        .encode()),

        Op::ReadFirst { src, src_ty, dst_ty } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let sr = src.as_reg().ok_or("read_first src must be reg")?;
            Ok(isa::EncMovGpr {
                src: enc_reg_gpr(sr),
                dst: d,
                src_type: *src_ty as u32,
                dst_type: *dst_ty as u32,
                ss: f.ss,
                sy: f.sy,
                jp: f.jp,
                ul: f.ul,
                ..Default::default()
            }
            .encode())
        }

        Op::Movs { src, src_ty, lane } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let sr = src.as_reg().ok_or("movs src must be reg")?;
            match *lane {
                Src::ImmU(inv) => Ok(isa::EncMovsImmed {
                    src: enc_reg_gpr(sr),
                    invocation: inv & 0x7f,
                    dst: d,
                    src_type: *src_ty as u32,
                    dst_type: HwType::U32 as u32,
                    ss: f.ss,
                    sy: f.sy,
                    jp: f.jp,
                    ul: f.ul,
                    ..Default::default()
                }
                .encode()),
                Src::Reg(_) => Ok(isa::EncMovsA0 {
                    src: enc_reg_gpr(sr),
                    dst: d,
                    src_type: *src_ty as u32,
                    dst_type: HwType::U32 as u32,
                    ss: f.ss,
                    sy: f.sy,
                    jp: f.jp,
                    ul: f.ul,
                    ..Default::default()
                }
                .encode()),
                other => Err(format!("movs lane must be imm or reg: {other:?}")),
            }
        }

        Op::QuadShuffle {
            mode,
            ty,
            src,
            lane,
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let s1 = enc_reg_gpr(src.as_reg().ok_or("quad_shuffle src must be reg")?);
            let s2 = match lane {
                Some(Src::Reg(r)) => enc_reg_gpr(*r),
                None => 0,
                other => return Err(format!("quad_shuffle lane must be reg: {other:?}")),
            };
            let full = !ty.is_half();
            macro_rules! enc_qs {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        full,
                        src1: s1,
                        src2: s2,
                        samp: 0,
                        tex: 0,
                        dst: d,
                        wrmask: 0b0001,
                        ty: *ty as u32,
                        f_3d: false,
                        a: false,
                        s2en_bindless: false,
                        o: false,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }
            match mode {
                QuadMode::Horiz => enc_qs!(EncQuadShuffleHoriz),
                QuadMode::Vert => enc_qs!(EncQuadShuffleVert),
                QuadMode::Diag => enc_qs!(EncQuadShuffleDiag),
                QuadMode::Brcst => enc_qs!(EncQuadShuffleBrcst),
            }
        }

        Op::Kill { pred, inv } => {
            let pr = pred
                .as_reg()
                .ok_or_else(|| format!("kill pred must be reg: {pred:?}"))?;
            Ok(isa::EncKill {
                comp1: (pr.idx & 3) as u32,
                inv1: *inv,
                ss: f.ss,
                sy: f.sy,
                jp: f.jp,
                ..Default::default()
            }
            .encode())
        }

        Op::Shps { .. } => Ok(isa::EncShps {
            immed: rel_branch,
            ss: f.ss,
            sy: f.sy,
            jp: f.jp,
            ..Default::default()
        }
        .encode()),

        Op::Getone { .. } => Ok(isa::EncGetone {
            immed: rel_branch,
            ss: f.ss,
            sy: f.sy,
            jp: f.jp,
            ..Default::default()
        }
        .encode()),

        Op::Shpe => Ok(isa::EncShpe {
            ss: f.ss,
            sy: f.sy,
            jp: f.jp,
            ..Default::default()
        }
        .encode()),

        Op::MovMsk { comps } => Ok(isa::EncMovmsk {
            dst: enc_reg_gpr(dst_reg(ins)?),
            repeat: (*comps as u32).saturating_sub(1),
            ss: f.ss,
            sy: f.sy,
            jp: f.jp,
            ul: f.ul,
            ..Default::default()
        }
        .encode()),

        Op::BaryF { inloc, ij, ei } => {
            let d = enc_dst_cat2(dst_reg(ins)?);
            let ijr = ij.as_reg().ok_or("bary.f ij must be reg")?;
            let (src1_r, src2_r) = if f.repeat > 0 {
                (f.src1_r, f.src2_r)
            } else {
                ((f.nop & 1) != 0, (f.nop & 2) != 0)
            };
            Ok(isa::EncBaryF {
                src1: enc_multisrc_imm(*inloc as i32, SrcMod::None),
                src2: enc_multisrc_gpr(ijr, f.src2_last, SrcMod::None),
                dst: d,
                repeat: f.repeat as u32,
                sat: false,
                src1_r,
                src2_r,
                ss: f.ss,
                ul: f.ul,
                dst_conv: false,
                ei: *ei,
                full: true,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::FlatB { inloc, ei } => {
            let d = enc_dst_cat2(dst_reg(ins)?);
            let imm = enc_multisrc_imm(*inloc as i32, SrcMod::None);
            let (src1_r, src2_r) = if f.repeat > 0 {
                (f.src1_r, f.src2_r)
            } else {
                ((f.nop & 1) != 0, (f.nop & 2) != 0)
            };
            Ok(isa::EncFlatB {
                src1: imm,
                src2: imm,
                dst: d,
                repeat: f.repeat as u32,
                sat: false,
                src1_r,
                src2_r,
                ss: f.ss,
                ul: f.ul,
                dst_conv: false,
                ei: *ei,
                full: true,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Mov {
            src_ty,
            dst_ty,
            src,
            round,
        } => {
            let dr = dst_reg(ins)?;
            let d = enc_reg_gpr(dr);
            let st = *src_ty as u32;
            let dt = *dst_ty as u32;
            // `src_r` on `mova1` (dst = a1.x) encodes `.u` (uniform/scalar ALU mova1.u).
            let mova_u = dr.file == crate::ir::RegFile::Addr && dr.idx == 1 && f.ul;
            let mov_src_r = if mova_u { true } else { f.repeat > 0 && f.src1_r };
            match *src {
                Src::Reg(r) => Ok(isa::EncMovGpr {
                    src: enc_reg_gpr(r),
                    dst: d,
                    src_type: st,
                    dst_type: dt,
                    round: *round as u32,
                    dm: f.sat,
                    last: f.src1_last,
                    src_r: mov_src_r,
                    ss: f.ss,
                    sy: f.sy,
                    jp: f.jp,
                    ul: if mova_u { false } else { f.ul },
                    repeat: f.repeat as u32,
                    ..Default::default()
                }
                .encode()),
                Src::ImmU(u) => Ok(isa::EncMovImmed {
                    src: u,
                    dst: d,
                    src_type: st,
                    dst_type: dt,
                    round: *round as u32,
                    dm: f.sat,
                    src_r: mova_u,
                    ss: f.ss,
                    sy: f.sy,
                    jp: f.jp,
                    ul: if mova_u { false } else { f.ul },
                    repeat: f.repeat as u32,
                    ..Default::default()
                }
                .encode()),
                Src::ImmI(i) => Ok(isa::EncMovImmed {
                    src: i as u32,
                    dst: d,
                    src_type: st,
                    dst_type: dt,
                    round: *round as u32,
                    dm: f.sat,
                    src_r: mova_u,
                    ss: f.ss,
                    sy: f.sy,
                    jp: f.jp,
                    ul: if mova_u { false } else { f.ul },
                    repeat: f.repeat as u32,
                    ..Default::default()
                }
                .encode()),
                Src::Const(c) => Ok(isa::EncMovConst {
                    src: enc_reg_const(c),
                    dst: d,
                    src_type: st,
                    dst_type: dt,
                    round: *round as u32,
                    dm: f.sat,
                    src_r: mov_src_r,
                    ss: f.ss,
                    sy: f.sy,
                    jp: f.jp,
                    ul: f.ul,
                    repeat: f.repeat as u32,
                    ..Default::default()
                }
                .encode()),
                other => Err(format!("unsupported mov src: {other:?}")),
            }
        }

        Op::Cat2 {
            op,
            full,
            dst_conv,
            cond,
            src1,
            mod1,
            src2,
            mod2,
        } => {
            let dr = dst_reg(ins)?;
            let is_sh = |s: Src| matches!(s, Src::Reg(r) if r.file == crate::ir::RegFile::SharedFull);
            let is_uni = |s: Src| {
                matches!(
                    s,
                    Src::Const(_) | Src::ImmI(_) | Src::ImmU(_) | Src::Flut(_)
                ) || is_sh(s)
            };
            // On Adreno A7xx/A8xx, encoding a Cat2 predicate destination as `a0.c` (`0xf4 + c`)
            // executes on the Scalar ALU (`up0.c`) and writes `p0.c`!
            let is_up0 = gpu_gen >= 7
                && dr.file == crate::ir::RegFile::Pred
                && if op.is_unary() {
                    is_sh(*src1)
                } else {
                    (is_sh(*src1) || is_sh(*src2)) && is_uni(*src1) && is_uni(*src2)
                };
            let d = if is_up0 {
                (61u32 << 2) | ((dr.idx as u32) & 3)
            } else {
                enc_dst_cat2(dr)
            };
            let s1 = enc_multisrc(*src1, *full, *mod1, f.src1_last)?;
            let s2 = if op.is_unary() { 0 } else { enc_multisrc(*src2, *full, *mod2, f.src2_last)? };
            // When repeat == 0, SRC1_R/SRC2_R encode inline (nopN) 0..3;
            // when repeat > 0, they encode `(r)` source auto-increment flags!
            let (src1_r, src2_r) = if f.repeat > 0 {
                (f.src1_r, f.src2_r)
            } else {
                ((f.nop & 1) != 0, (f.nop & 2) != 0)
            };

            macro_rules! enc2 {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        src1: s1,
                        src2: s2,
                        dst: d,
                        repeat: f.repeat as u32,
                        sat: f.sat,
                        src1_r,
                        src2_r,
                        ss: f.ss,
                        ul: f.ul,
                        dst_conv: *dst_conv,
                        ei: false,
                        full: *full,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }
            macro_rules! enc1 {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        src1: s1,
                        dst: d,
                        repeat: f.repeat as u32,
                        sat: f.sat,
                        src1_r,
                        src2_r,
                        ss: f.ss,
                        ul: f.ul,
                        dst_conv: *dst_conv,
                        ei: false,
                        full: *full,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }
            macro_rules! enccmp {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        src1: s1,
                        src2: s2,
                        dst: d,
                        repeat: f.repeat as u32,
                        sat: f.sat,
                        src1_r,
                        src2_r,
                        ss: f.ss,
                        ul: f.ul,
                        dst_conv: *dst_conv,
                        ei: false,
                        cond: *cond as u32,
                        full: *full,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }

            match op {
                Cat2Op::AddF => enc2!(EncAddF),
                Cat2Op::MulF => enc2!(EncMulF),
                Cat2Op::MinF => enc2!(EncMinF),
                Cat2Op::MaxF => enc2!(EncMaxF),
                Cat2Op::AbsNegF => enc1!(EncAbsnegF),
                Cat2Op::FloorF => enc1!(EncFloorF),
                Cat2Op::CeilF => enc1!(EncCeilF),
                Cat2Op::RndneF => enc1!(EncRndneF),
                Cat2Op::RndazF => enc1!(EncRndazF),
                Cat2Op::TruncF => enc1!(EncTruncF),
                Cat2Op::SignF => enc1!(EncSignF),
                Cat2Op::CmpSF => enccmp!(EncCmpsF),
                Cat2Op::AddU => enc2!(EncAddU),
                Cat2Op::SubU => enc2!(EncSubU),
                Cat2Op::AddS => enc2!(EncAddS),
                Cat2Op::SubS => enc2!(EncSubS),
                Cat2Op::MinU => enc2!(EncMinU),
                Cat2Op::MaxU => enc2!(EncMaxU),
                Cat2Op::MinS => enc2!(EncMinS),
                Cat2Op::MaxS => enc2!(EncMaxS),
                Cat2Op::AbsNegS => enc1!(EncAbsnegS),
                Cat2Op::MulU24 => enc2!(EncMulU24),
                Cat2Op::MulS24 => enc2!(EncMulS24),
                Cat2Op::MullU => enc2!(EncMullU),
                Cat2Op::CmpSS => enccmp!(EncCmpsS),
                Cat2Op::CmpSU => enccmp!(EncCmpsU),
                Cat2Op::AndB => enc2!(EncAndB),
                Cat2Op::OrB => enc2!(EncOrB),
                Cat2Op::XorB => enc2!(EncXorB),
                Cat2Op::NotB => enc1!(EncNotB),
                Cat2Op::ShlB => enc2!(EncShlB),
                Cat2Op::ShrB => enc2!(EncShrB),
                Cat2Op::AshrB => enc2!(EncAshrB),
                Cat2Op::ClzB => enc1!(EncClzB),
                Cat2Op::ClzS => enc1!(EncClzS),
                Cat2Op::BfrevB => enc1!(EncBfrevB),
                Cat2Op::CbitsB => enc1!(EncCbitsB),
                Cat2Op::GetbitB => enc2!(EncGetbitB),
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
            let dr = dst_reg(ins)?;
            let d = enc_reg_gpr(dr);
            let is_half = dr.file.is_half();
            if matches!(src1, Src::Flut(_)) && matches!(src3, Src::Flut(_)) {
                return Err("cat3 cannot encode FLUT in both src1 and src3".to_string());
            }
            let s1 = enc_cat3_src(*src1, is_half, gpu_gen, f.src1_last)?;
            let s2r = src2
                .as_reg()
                .ok_or_else(|| format!("cat3 src2 must be GPR: {src2:?}"))?;
            let s2 = enc_reg_gpr(s2r);
            let s3 = enc_cat3_src(*src3, is_half, gpu_gen, f.src3_last)?;
            let (src1_r, src2_r, src3_r) = if f.repeat > 0 {
                (f.src1_r, f.src2_r, f.src3_r)
            } else {
                ((f.nop & 1) != 0, (f.nop & 2) != 0, false)
            };

            macro_rules! enc3 {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        src1: s1,
                        src1_mod: *mod1,
                        src2_r,
                        src3: s3,
                        src3_r,
                        src2_mod: *mod2,
                        src3_mod: *mod3,
                        dst: d,
                        repeat: f.repeat as u32,
                        sat: f.sat,
                        src1_r,
                        ss: f.ss,
                        ul: f.ul,
                        dst_conv: false,
                        src2: s2,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }
            let dr_full = !dst_reg(ins)?.file.is_half();
            macro_rules! enc3_noconv {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        src1: s1,
                        src1_mod: *mod1,
                        src2_r,
                        src3: s3,
                        src3_r,
                        src2_mod: *mod2,
                        src3_mod: *mod3,
                        dst: d,
                        repeat: f.repeat as u32,
                        full: dr_full,
                        src1_r,
                        ss: f.ss,
                        ul: f.ul,
                        dst_conv: false,
                        src2: s2,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }

            match op {
                Cat3Op::MadF32 => enc3!(EncMadF32),
                Cat3Op::MadF16 => enc3!(EncMadF16),
                Cat3Op::MadU24 => enc3!(EncMadU24),
                Cat3Op::MadS24 => enc3!(EncMadS24),
                Cat3Op::MadU16 => enc3!(EncMadU16),
                Cat3Op::MadS16 => enc3!(EncMadS16),
                Cat3Op::MadshM16 => enc3!(EncMadshM16),
                Cat3Op::MadshU16 => enc3!(EncMadshU16),
                Cat3Op::SelB32 => enc3!(EncSelB32),
                Cat3Op::SelB16 => enc3!(EncSelB16),
                Cat3Op::SelS32 => enc3!(EncSelS32),
                Cat3Op::SelS16 => enc3!(EncSelS16),
                Cat3Op::SadS32 => enc3!(EncSadS32),
                Cat3Op::Shrm => enc3_noconv!(EncShrm),
                Cat3Op::Shlm => enc3_noconv!(EncShlm),
                Cat3Op::Andg => enc3_noconv!(EncAndg),
            }
        }

        Op::Cat4 {
            op,
            full,
            dst_conv,
            src,
            src_mod,
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let s = enc_multisrc(*src, *full, *src_mod, f.src1_last)?;
            macro_rules! enc4 {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        src: s,
                        dst: d,
                        repeat: 0,
                        sat: f.sat,
                        src_r: false,
                        ss: f.ss,
                        ul: f.ul,
                        dst_conv: *dst_conv,
                        full: *full,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }
            match op {
                Cat4Op::Rcp => enc4!(EncRcp),
                Cat4Op::Rsq => {
                    if *full {
                        enc4!(EncRsq)
                    } else {
                        enc4!(EncHrsq)
                    }
                }
                Cat4Op::Log2 => {
                    if *full {
                        enc4!(EncLog2)
                    } else {
                        enc4!(EncHlog2)
                    }
                }
                Cat4Op::Exp2 => {
                    if *full {
                        enc4!(EncExp2)
                    } else {
                        enc4!(EncHexp2)
                    }
                }
                Cat4Op::Sin => enc4!(EncSin),
                Cat4Op::Cos => enc4!(EncCos),
                Cat4Op::Sqrt => enc4!(EncSqrt),
            }
        }

        Op::Cat5 {
            op,
            ty,
            wrmask,
            full_src,
            is_3d,
            is_array,
            is_shadow,
            has_offset,
            is_proj,
            has_clp,
            desc,
            src1,
            src2,
            ..
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let s1 = match src1 {
                Some(Src::Reg(r)) => enc_reg_gpr(*r),
                None => 0,
                other => return Err(format!("cat5 src1 must be reg: {other:?}")),
            };
            let s2 = match src2 {
                Some(Src::Reg(r)) => enc_reg_gpr(*r),
                None => 0,
                other => return Err(format!("cat5 src2 must be reg: {other:?}")),
            };
            let (s2en_bindless, base, base_hi, samp, tex, src3, desc_mode) = match *desc {
                Cat5Desc::None => (false, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32),
                Cat5Desc::Bindful { tex, samp } => {
                    (false, 0, 0, samp as u32, tex as u32, 0, 0)
                }
                Cat5Desc::BindlessImm { base, tex, samp } => (
                    true,
                    (base as u32) & 1,
                    (base as u32) >> 1,
                    0,
                    0,
                    (((tex as u32) & 0xf) << 4) | ((samp as u32) & 0xf),
                    IsaCat5S2enBindlessDescMode::CAT5BINDLESSIMM as u32,
                ),
                Cat5Desc::BindlessA1Imm { base, tex, .. } => (
                    true,
                    (base as u32) & 1,
                    (base as u32) >> 1,
                    0,
                    0,
                    tex as u32,
                    IsaCat5S2enBindlessDescMode::CAT5BINDLESSA1IMM as u32,
                ),
                Cat5Desc::BindlessIndirect {
                    base,
                    a1_val,
                    samp_tex,
                    uniform,
                } => {
                    let sr = samp_tex
                        .as_reg()
                        .ok_or("cat5 bindless indirect samp_tex must be reg")?;
                    let mode = match (a1_val.is_some(), uniform) {
                        (false, true) => IsaCat5S2enBindlessDescMode::CAT5BINDLESSUNIFORM as u32,
                        (false, false) => {
                            IsaCat5S2enBindlessDescMode::CAT5BINDLESSNONUNIFORM as u32
                        }
                        (true, true) => IsaCat5S2enBindlessDescMode::CAT5BINDLESSA1UNIFORM as u32,
                        (true, false) => {
                            IsaCat5S2enBindlessDescMode::CAT5BINDLESSA1NONUNIFORM as u32
                        }
                    };
                    (
                        true,
                        (base as u32) & 1,
                        (base as u32) >> 1,
                        0,
                        0,
                        enc_reg_gpr(sr),
                        mode,
                    )
                }
            };

            if *op == Cat5Op::Isam {
                Ok(isa::EncIsam {
                    full: *full_src,
                    src1: s1,
                    src2: s2,
                    f_1d: 0,
                    base_hi,
                    samp,
                    src3,
                    tex,
                    desc_mode,
                    dst: d,
                    wrmask: *wrmask as u32,
                    ty: *ty as u32,
                    base,
                    f_3d: *is_3d,
                    a: *is_array,
                    sv: false,
                    s2en_bindless,
                    o: *has_offset,
                    src2_imm_offset: false,
                    jp: f.jp,
                    sy: f.sy,
                }
                .encode())
            } else {
                macro_rules! enc5 {
                    ($enc:ident) => {
                        Ok(isa::$enc {
                            full: *full_src,
                            src1: s1,
                            src2: s2,
                            clp: *has_clp,
                            base_hi,
                            samp,
                            src3,
                            tex,
                            desc_mode,
                            dst: d,
                            wrmask: *wrmask as u32,
                            ty: *ty as u32,
                            base,
                            f_3d: *is_3d,
                            a: *is_array,
                            sv: *is_shadow,
                            s2en_bindless,
                            o: *has_offset,
                            p: *is_proj,
                            jp: f.jp,
                            sy: f.sy,
                        }
                        .encode())
                    };
                }
                match op {
                    Cat5Op::Sam => enc5!(EncSam),
                    Cat5Op::Samb => enc5!(EncSamb),
                    Cat5Op::Saml => enc5!(EncSaml),
                    Cat5Op::Samgq => enc5!(EncSamgq),
                    Cat5Op::Isaml => enc5!(EncIsaml),
                    Cat5Op::Isamm => enc5!(EncIsamm),
                    Cat5Op::Getinfo => enc5!(EncGetinfo),
                    Cat5Op::Getsize => enc5!(EncGetsize),
                    Cat5Op::Getbuf => enc5!(EncGetbuf),
                    Cat5Op::Getlod => enc5!(EncGetlod),
                    Cat5Op::Gather4R => enc5!(EncGather4r),
                    Cat5Op::Gather4G => enc5!(EncGather4g),
                    Cat5Op::Gather4B => enc5!(EncGather4b),
                    Cat5Op::Gather4A => enc5!(EncGather4a),
                    Cat5Op::Dsx => enc5!(EncDsx),
                    Cat5Op::Dsy => enc5!(EncDsy),
                    Cat5Op::Dsxpp1 => enc5!(EncDsxpp1),
                    Cat5Op::Dsypp1 => enc5!(EncDsypp1),
                    Cat5Op::Isam => unreachable!(),
                }
            }
        }

        Op::Ldp {
            ty,
            size,
            addr,
            offset,
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let ar = addr.as_reg().ok_or("ldp addr must be reg")?;
            Ok(isa::EncLdp {
                off: *offset,
                src: enc_reg_gpr(ar),
                size: *size as u32,
                dst: d,
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Stp {
            ty,
            size,
            addr,
            data,
            offset,
        } => {
            let ar = addr.as_reg().ok_or("stp addr must be reg")?;
            let dr = data.as_reg().ok_or("stp data must be reg")?;
            let off_u = *offset as u32;
            Ok(isa::EncStp {
                src: enc_reg_gpr(dr),
                off_hi: *offset >> 8,
                size: *size as u32,
                off_lo: off_u & 0xff,
                dst: enc_reg_gpr(ar),
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Ldlv { ty, size, inloc } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            Ok(isa::EncLdlv {
                off: *inloc as u32,
                size: *size as u32,
                dst: d,
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::AtomicB {
            op,
            ty,
            base,
            typed,
            dim,
            comps,
            uav,
            uav_uniform,
            coord,
            data,
            ..
        } => {
            let cr = coord.as_reg().ok_or("atomic.b coord must be reg")?;
            let dr = data.as_reg().ok_or("atomic.b data/dst must be reg")?;
            let (mode, uav_bits) = match *uav {
                Src::ImmU(idx) => (IsaCat6SrcMode::Imm as u32, idx),
                Src::Reg(r) => (
                    if *uav_uniform {
                        IsaCat6SrcMode::Uniform as u32
                    } else {
                        IsaCat6SrcMode::Nonuniform as u32
                    },
                    hw_reg_id(r),
                ),
                other => return Err(format!("invalid atomic.b uav: {other:?}")),
            };
            macro_rules! enc_ab {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        base: *base as u32,
                        mode,
                        bindless: true,
                        d_minus_one: (*dim as u32).saturating_sub(1),
                        typed: u32::from(*typed),
                        type_size_minus_one: (*comps as u32).saturating_sub(1),
                        src2: enc_reg_gpr(cr),
                        src1: enc_reg_gpr(dr),
                        rck: false,
                        uav: uav_bits,
                        ty: *ty as u32,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }
            match op {
                AtomicOp::Add => enc_ab!(EncAtomicBAdd),
                AtomicOp::Sub => enc_ab!(EncAtomicBSub),
                AtomicOp::Xchg => enc_ab!(EncAtomicBXchg),
                AtomicOp::Cmpxchg => enc_ab!(EncAtomicBCmpxchg),
                AtomicOp::Min => enc_ab!(EncAtomicBMin),
                AtomicOp::Max => enc_ab!(EncAtomicBMax),
                AtomicOp::And => enc_ab!(EncAtomicBAnd),
                AtomicOp::Or => enc_ab!(EncAtomicBOr),
                AtomicOp::Xor => enc_ab!(EncAtomicBXor),
            }
        }

        Op::AtomicL {
            op,
            ty,
            addr,
            data,
            ..
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let (s1_im, s1) = match *addr {
                Src::ImmU(u) => (true, u),
                Src::Reg(r) => (false, hw_reg_id(r)),
                other => return Err(format!("invalid atomic.l addr: {other:?}")),
            };
            let (s2_im, s2) = match *data {
                Src::ImmU(u) => (true, u),
                Src::Reg(r) => (false, hw_reg_id(r)),
                other => return Err(format!("invalid atomic.l data: {other:?}")),
            };
            macro_rules! enc_al {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        d_minus_one: 0,
                        typed: 0,
                        type_size_minus_one: 0,
                        src1: s1,
                        src1_im: s1_im,
                        src2_im: s2_im,
                        src2: s2,
                        dst: d,
                        ty: *ty as u32,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }
            match op {
                AtomicOp::Add => enc_al!(EncAtomicAdd),
                AtomicOp::Sub => enc_al!(EncAtomicSub),
                AtomicOp::Xchg => enc_al!(EncAtomicXchg),
                AtomicOp::Cmpxchg => enc_al!(EncAtomicCmpxchg),
                AtomicOp::Min => enc_al!(EncAtomicMin),
                AtomicOp::Max => enc_al!(EncAtomicMax),
                AtomicOp::And => enc_al!(EncAtomicAnd),
                AtomicOp::Or => enc_al!(EncAtomicOr),
                AtomicOp::Xor => enc_al!(EncAtomicXor),
            }
        }

        Op::AtomicG {
            op,
            ty,
            addr,
            data,
            ..
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let ar = addr.as_reg().ok_or("atomic.g addr must be reg")?;
            let dr = data.as_reg().ok_or("atomic.g data must be reg")?;
            macro_rules! enc_ag {
                ($enc:ident) => {
                    Ok(isa::$enc {
                        d_minus_one: 0,
                        typed: 0,
                        type_size_minus_one: 0,
                        src1: enc_reg_gpr(ar),
                        src1_im: false,
                        src2_im: false,
                        src2: enc_reg_gpr(dr),
                        dst: d,
                        ty: *ty as u32,
                        jp: f.jp,
                        sy: f.sy,
                    }
                    .encode())
                };
            }
            match op {
                AtomicOp::Add => enc_ag!(EncAtomicGAdd),
                AtomicOp::Sub => enc_ag!(EncAtomicGSub),
                AtomicOp::Xchg => enc_ag!(EncAtomicGXchg),
                AtomicOp::Cmpxchg => enc_ag!(EncAtomicGCmpxchg),
                AtomicOp::Min => enc_ag!(EncAtomicGMin),
                AtomicOp::Max => enc_ag!(EncAtomicGMax),
                AtomicOp::And => enc_ag!(EncAtomicGAnd),
                AtomicOp::Or => enc_ag!(EncAtomicGOr),
                AtomicOp::Xor => enc_ag!(EncAtomicGXor),
            }
        }

        Op::LdcK {
            bindless,
            base,
            load_size,
            ubo,
            ubo_uniform,
            offset,
            ..
        } => {
            let (mode, ubo_bits) = match *ubo {
                Src::ImmU(idx) => (IsaCat6SrcMode::Imm as u32, idx),
                Src::Reg(r) => (
                    if *ubo_uniform {
                        IsaCat6SrcMode::Uniform as u32
                    } else {
                        IsaCat6SrcMode::Nonuniform as u32
                    },
                    hw_reg_id(r),
                ),
                other => return Err(format!("invalid ldc.k ubo: {other:?}")),
            };
            let (src1_im, src1_bits) = match *offset {
                Src::ImmU(off) => (true, off),
                Src::Reg(r) => (false, hw_reg_id(r)),
                other => return Err(format!("invalid ldc.k offset: {other:?}")),
            };
            Ok(isa::EncLdcK {
                base: *base as u32,
                mode,
                bindless: *bindless,
                type_size_minus_one: 0,
                sp: gpu_gen >= 8,
                src1_im,
                src1: src1_bits,
                load_size_minus_one: (*load_size as u32).saturating_sub(1),
                ubo: ubo_bits,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Stc {
            ty,
            size,
            dst_const,
            src,
        } => {
            let sr = src.as_reg().ok_or("stc src must be reg")?;
            // `#const-dst`: bit 8 == 0 -> direct `c[0..255]`; bit 8 == 1 -> `c[a1.x + (dst & 0xff)]`.
            let dst_enc = if *dst_const >= 256 {
                0x100u32 | ((*dst_const as u32) & 0xff)
            } else {
                *dst_const as u32
            };
            Ok(isa::EncStc {
                src: enc_reg_gpr(sr),
                size: *size as u32,
                dst: dst_enc,
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Stsc {
            dst_dw,
            src_dw,
            size_dw,
        } => Ok(isa::EncStsc {
            src: *src_dw,
            dst_hi: *dst_dw >> 8,
            size: *size_dw,
            dst_lo: *dst_dw & 0xff,
            ty: HwType::U32 as u32,
            jp: f.jp,
            sy: f.sy,
        }
        .encode()),

        Op::Ldg {
            ty,
            size,
            addr,
            offset,
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let ar = addr.as_reg().ok_or("ldg addr must be reg")?;
            Ok(isa::EncLdg {
                off: *offset,
                src1: enc_reg_gpr(ar),
                size: *size as u32,
                dst: d,
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Stg {
            ty,
            size,
            addr,
            data,
            offset,
        } => {
            let ar = addr.as_reg().ok_or("stg addr must be reg")?;
            let dr = data.as_reg().ok_or("stg data must be reg")?;
            let off_u = *offset as u32;
            Ok(isa::EncStg {
                src3: enc_reg_gpr(dr),
                off_hi: (*offset >> 8),
                size: *size as u32,
                off_lo: off_u & 0xff,
                dst_off: true,
                src1: enc_reg_gpr(ar),
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Ldl {
            ty,
            size,
            addr,
            offset,
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let ar = addr.as_reg().ok_or("ldl addr must be reg")?;
            Ok(isa::EncLdl {
                off: *offset,
                src: enc_reg_gpr(ar),
                size: *size as u32,
                dst: d,
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Stl {
            ty,
            size,
            addr,
            data,
            offset,
        } => {
            let ar = addr.as_reg().ok_or("stl addr must be reg")?;
            let dr = data.as_reg().ok_or("stl data must be reg")?;
            let off_u = *offset as u32;
            Ok(isa::EncStl {
                src: enc_reg_gpr(dr),
                off_hi: (*offset >> 8),
                size: *size as u32,
                off_lo: off_u & 0xff,
                dst: enc_reg_gpr(ar),
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::LdibB {
            ty,
            base,
            typed,
            dim,
            comps,
            uav,
            uav_uniform,
            coord,
            imm_offset,
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let cr = coord.as_reg().ok_or("ldib.b coord must be reg")?;
            let (mode, uav_bits) = match *uav {
                Src::ImmU(idx) => (IsaCat6SrcMode::Imm as u32, idx),
                Src::Reg(r) => (
                    if *uav_uniform {
                        IsaCat6SrcMode::Uniform as u32
                    } else {
                        IsaCat6SrcMode::Nonuniform as u32
                    },
                    hw_reg_id(r),
                ),
                other => return Err(format!("invalid ldib.b uav: {other:?}")),
            };
            Ok(isa::EncLdibB {
                base: *base as u32,
                offset_hi: (*imm_offset as u32) >> 5,
                mode,
                bindless: true,
                d_minus_one: (*dim as u32).saturating_sub(1),
                typed: u32::from(*typed),
                type_size_minus_one: (*comps as u32).saturating_sub(1),
                has_offset: *imm_offset != 0,
                src2: enc_reg_gpr(cr),
                src1: d,
                rck: false,
                uav: uav_bits,
                ty: *ty as u32,
                offset_lo: (*imm_offset as u32) & 0x1f,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::StibB {
            ty,
            base,
            typed,
            dim,
            comps,
            uav,
            uav_uniform,
            coord,
            data,
            imm_offset,
        } => {
            let cr = coord.as_reg().ok_or("stib.b coord must be reg")?;
            let dr = data.as_reg().ok_or("stib.b data must be reg")?;
            let (mode, uav_bits) = match *uav {
                Src::ImmU(idx) => (IsaCat6SrcMode::Imm as u32, idx),
                Src::Reg(r) => (
                    if *uav_uniform {
                        IsaCat6SrcMode::Uniform as u32
                    } else {
                        IsaCat6SrcMode::Nonuniform as u32
                    },
                    hw_reg_id(r),
                ),
                other => return Err(format!("invalid stib.b uav: {other:?}")),
            };
            Ok(isa::EncStibB {
                base: *base as u32,
                offset_hi: (*imm_offset as u32) >> 5,
                mode,
                bindless: true,
                d_minus_one: (*dim as u32).saturating_sub(1),
                typed: u32::from(*typed),
                type_size_minus_one: (*comps as u32).saturating_sub(1),
                has_offset: *imm_offset != 0,
                src2: enc_reg_gpr(cr),
                src1: enc_reg_gpr(dr),
                rck: false,
                uav: uav_bits,
                ty: *ty as u32,
                offset_lo: (*imm_offset as u32) & 0x1f,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Ldc {
            bindless,
            base,
            comp_offset,
            comps,
            ubo,
            ubo_uniform,
            offset,
            u,
            ..
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let (mode, ubo_bits) = match *ubo {
                Src::ImmU(idx) => (IsaCat6SrcMode::Imm as u32, idx),
                Src::Reg(r) => (
                    if *ubo_uniform {
                        IsaCat6SrcMode::Uniform as u32
                    } else {
                        IsaCat6SrcMode::Nonuniform as u32
                    },
                    hw_reg_id(r),
                ),
                other => return Err(format!("invalid ldc ubo: {other:?}")),
            };
            let (src1_im, src1_bits) = match *offset {
                Src::ImmU(off) => (true, off),
                Src::Reg(r) => (false, hw_reg_id(r)),
                other => return Err(format!("invalid ldc offset: {other:?}")),
            };
            Ok(isa::EncLdc {
                base: *base as u32,
                mode,
                bindless: *bindless,
                offset: *comp_offset as u32,
                u: *u,
                type_size_minus_one: (*comps as u32).saturating_sub(1),
                sp: gpu_gen >= 8,
                src1_im,
                src1: src1_bits,
                dst: d,
                ubo: ubo_bits,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::ResinfoB {
            ty,
            base,
            typed,
            dim,
            comps,
            uav,
            uav_uniform,
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let (mode, uav_bits) = match *uav {
                Src::ImmU(idx) => (IsaCat6SrcMode::Imm as u32, idx),
                Src::Reg(r) => (
                    if *uav_uniform {
                        IsaCat6SrcMode::Uniform as u32
                    } else {
                        IsaCat6SrcMode::Nonuniform as u32
                    },
                    hw_reg_id(r),
                ),
                other => return Err(format!("invalid resinfo.b uav: {other:?}")),
            };
            Ok(isa::EncResinfoB {
                base: *base as u32,
                mode,
                bindless: true,
                d_minus_one: (*dim as u32).saturating_sub(1),
                typed: u32::from(*typed),
                type_size_minus_one: (*comps as u32).saturating_sub(1),
                dst: d,
                uav: uav_bits,
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::GetFiberId => Ok(isa::EncGetfiberid {
            dst: enc_reg_gpr(dst_reg(ins)?),
            ty: HwType::U32 as u32,
            jp: f.jp,
            sy: f.sy,
            ..Default::default()
        }
        .encode()),

        Op::GetSpId => Ok(isa::EncGetspid {
            dst: enc_reg_gpr(dst_reg(ins)?),
            ty: HwType::U32 as u32,
            jp: f.jp,
            sy: f.sy,
            ..Default::default()
        }
        .encode()),

        Op::GetWId => Ok(isa::EncGetwid {
            dst: enc_reg_gpr(dst_reg(ins)?),
            ty: HwType::U32 as u32,
            jp: f.jp,
            sy: f.sy,
            ..Default::default()
        }
        .encode()),

        Op::Shfl {
            mode,
            ty,
            src,
            lane,
        } => {
            let d = enc_reg_gpr(dst_reg(ins)?);
            let sr = src.as_reg().ok_or("shfl src must be reg")?;
            let (src2_im, src2_bits) = match *lane {
                Src::ImmU(u) => (true, u),
                Src::Reg(r) => (false, hw_reg_id(r)),
                other => return Err(format!("invalid shfl lane: {other:?}")),
            };
            let m = match mode {
                ShflMode::Xor => IsaCat6ShflMode::Xor as u32,
                ShflMode::Up => IsaCat6ShflMode::Up as u32,
                ShflMode::Down => IsaCat6ShflMode::Down as u32,
                ShflMode::Rup => IsaCat6ShflMode::Rup as u32,
                ShflMode::Rdown => IsaCat6ShflMode::Rdown as u32,
            };
            Ok(isa::EncShfl {
                src1: enc_reg_gpr(sr),
                src2_im,
                src2: src2_bits,
                dst: d,
                mode: m,
                ty: *ty as u32,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::Bar { g, l, r, w } => Ok(isa::EncBar {
            g: *g,
            l: *l,
            r: *r,
            w: *w,
            ss: f.ss,
            jp: f.jp,
            sy: f.sy,
        }
        .encode()),

        Op::Fence { g, l, r, w, .. } => Ok(isa::EncFence {
            g: *g,
            l: *l,
            r: *r,
            w: *w,
            ss: f.ss,
            jp: f.jp,
            sy: f.sy,
        }
        .encode()),

        Op::Ccinv => Ok(isa::EncCcinv {
            ss: f.ss,
            jp: f.jp,
            sy: f.sy,
        }
        .encode()),

        Op::AliasTex {
            dst,
            src,
            table_size_minus_one,
            is_half,
        } => {
            let (src_bits, src_reg_type) = match *src {
                Src::Reg(r) => (enc_reg_gpr(r), 0u32),
                Src::Const(c) => (enc_reg_const(c), 1u32),
                Src::ImmU(u) => (u, 2u32),
                Src::ImmI(i) => (i as u32, 2u32),
                other => return Err(format!("unsupported alias.tex src: {other:?}")),
            };
            Ok(isa::EncAlias {
                src: src_bits,
                dst: enc_reg_gpr(*dst),
                table_size_minus_one: *table_size_minus_one as u32,
                ss: f.ss,
                scope_lo: 0,
                ty: 1, // `.b`
                scope_hi: 0,
                type_size: if *is_half { 0 } else { 1 },
                src_reg_type,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        Op::AliasRt {
            rt,
            comp,
            src,
            is_half,
        } => {
            let (src_bits, src_reg_type) = match *src {
                Src::Const(c) => (enc_reg_const(c), 1u32),
                Src::ImmU(u) => (u, 2u32),
                Src::ImmI(i) => (i as u32, 2u32),
                other => return Err(format!("unsupported alias.rt src: {other:?}")),
            };
            Ok(isa::EncAlias {
                src: src_bits,
                dst: (((*rt as u32) & 0x7) << 2) | ((*comp as u32) & 0x3),
                table_size_minus_one: 0,
                ss: f.ss,
                scope_lo: 1, // ALIAS_RT (SCOPE = 1)
                ty: 1,       // `.b`
                scope_hi: 0,
                type_size: if *is_half { 0 } else { 1 },
                src_reg_type,
                jp: f.jp,
                sy: f.sy,
            }
            .encode())
        }

        other => Err(format!("unlowered pseudo op at encode stage: {other:?}")),
    }
}

pub fn encode_variant(
    shader: &Shader,
    program: &LinearProgram,
    compiler: &ir3_compiler,
    v: &mut ir3_shader_variant,
) -> Result<EncodeStats, String> {
    let mut words: Vec<u64> = Vec::with_capacity(program.instrs.len() + 20);
    let mut nop_count = 0usize;

    // A7xx/A8xx Native Early Preamble (`shps` / `getone` / `stsc` / hoisted `ldc.u`+`stc` / `shpe`).
    let cs_ptr = unsafe { irn_variant_const_state(v) };
    let emit_stsc = shader.gpu_gen >= 7
        && v.shader_options.push_consts_type == IR3_PUSH_CONSTS_SHARED_PREAMBLE
        && v.shader_options.push_consts_dwords > 0
        && !cs_ptr.is_null();
    let emit_general_preamble = shader.gpu_gen >= 7 && !shader.preamble_instrs.is_empty();
    let has_preamble = emit_stsc || emit_general_preamble;

    let preamble_instrs = if has_preamble {
        let mut pre_body: Vec<u64> = Vec::with_capacity(shader.preamble_instrs.len() + 3);
        if emit_stsc {
            let dst_dw = unsafe {
                (*cs_ptr).allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS as usize].offset_vec4 * 4
            };
            let src_dw = v.shader_options.push_consts_base;
            let size_dw = v.shader_options.push_consts_dwords;
            pre_body.push(
                isa::EncStsc {
                    src: src_dw,
                    dst_hi: dst_dw >> 8,
                    size: size_dw,
                    dst_lo: dst_dw & 0xff,
                    ty: HwType::U32 as u32,
                    jp: false,
                    sy: false,
                }
                .encode(),
            );
            if emit_general_preamble {
                // `stsc.u32` is a Cat6 instruction writing push constants into c[0..N]
                // asynchronously; synchronize both `(sy)` and `(ss)` before hoisted
                // preamble ALU instructions read them!
                pre_body.push(
                    isa::EncNop {
                        ss: true,
                        sy: true,
                        ..Default::default()
                    }
                    .encode(),
                );
            }
        }
        for pins in &shader.preamble_instrs {
            pre_body.push(encode_one(pins, 0, shader.gpu_gen)?);
        }
        if emit_general_preamble && preamble_needs_trailing_sync_nop(shader) {
            // Explicit `(sy)(ss)nop` before `shpe` satisfies Gen8 `ldc.k` const sync.
            pre_body.push(
                isa::EncNop {
                    ss: true,
                    sy: true,
                    ..Default::default()
                }
                .encode(),
            );
        }
        // Total preamble = `shps` + `getone` + `pre_body` + `(sy)(ss)shpe`.
        let total = (pre_body.len() + 3) as i32;
        words.push(isa::EncShps { immed: total, ..Default::default() }.encode());
        words.push(isa::EncGetone { immed: total - 1, ..Default::default() }.encode());
        words.extend(pre_body);
        words.push(
            isa::EncShpe {
                ss: true,
                sy: true,
                ..Default::default()
            }
            .encode(),
        );
        total as u32
    } else {
        0u32
    };

    for (idx, ins) in program.instrs.iter().enumerate() {
        let rel_branch = program.branch_offsets[idx];
        if matches!(ins.op, Op::Nop) {
            nop_count += 1 + ins.flags.repeat as usize;
        }
        nop_count += ins.flags.nop as usize;
        if idx == 0 && has_preamble && !ins.flags.jp {
            let mut first = ins.clone();
            first.flags.jp = true;
            words.push(encode_one(&first, rel_branch, shader.gpu_gen)?);
        } else {
            words.push(encode_one(ins, rel_branch, shader.gpu_gen)?);
        }
    }

    let instr_count = words.len();

    // Adreno A7xx/A8xx requires shader binary size padded to instruction group
    // size (`instr_align`, 16 instructions = 128 bytes on A7xx/A8xx).
    let align_instrs = (compiler.instr_align as usize).max(16);
    let padded_instrs = instr_count.div_ceil(align_instrs) * align_instrs;
    let nop_word = isa::EncNop::default().encode();
    while words.len() < padded_instrs {
        words.push(nop_word);
    }

    // Convert 64-bit instructions to little-endian u32 dword array.
    let mut dwords: Vec<u32> = Vec::with_capacity(words.len() * 2);
    for w in &words {
        dwords.push(*w as u32);
        dwords.push((*w >> 32) as u32);
    }

    let ok = unsafe { irn_variant_set_bin(v, dwords.as_ptr(), dwords.len() as u32) };
    if !ok {
        return Err("irn_variant_set_bin allocation failed".to_string());
    }

    // Populate `v->info` and `ir3_shader_variant` hardware metadata.
    let mut ss_count = 0u32;
    let mut sy_count = 0u32;
    for ins in &program.instrs {
        if ins.flags.ss {
            ss_count += 1;
        }
        if ins.flags.sy {
            sy_count += 1;
        }
    }

    v.info.size = (dwords.len() * 4) as u32;
    v.info.sizedwords = dwords.len() as u32;
    v.info.instrs_count = instr_count as u32;
    v.info.preamble_instrs_count = preamble_instrs;
    v.info.nops_count = nop_count as u32;
    v.info.ss = ss_count;
    v.info.sy = sy_count;
    v.info.max_reg = shader.max_full_reg as i8;
    v.info.max_half_reg = shader.max_half_reg as i8;
    v.info.double_threadsize = shader.double_threadsize;
    v.info.subgroup_size = if shader.double_threadsize { 128 } else { 64 };
    v.info.max_waves = {
        let hw_max = unsafe { (*compiler.info).max_waves }.max(1);
        let wave_gran = unsafe { (*compiler.info).wave_granularity }.max(1) as u32;
        let reg_size = compiler.reg_size_vec4.max(1);
        let reg_cnt = (shader.max_full_reg + 1).max(0) as u32;
        let reg_waves = if reg_cnt == 0 {
            hw_max
        } else {
            let mut pairs = reg_size / (reg_cnt * if shader.double_threadsize { 2 } else { 1 });
            let fs_pair = unsafe { (*compiler.info).props.has_fs_wave_pair_mode };
            if shader.stage == compiler::bindings::MESA_SHADER_FRAGMENT && fs_pair && pairs > 1 {
                pairs &= !1;
            }
            (pairs * wave_gran).max(wave_gran)
        };
        hw_max.min(reg_waves) as i8
    };

    v.instrlen = (words.len() / align_instrs) as u32;
    // Ensure constlen covers driver/push/UBO const allocations + any direct const regs.
    let alloc_consts = if !cs_ptr.is_null() {
        unsafe { (*cs_ptr).allocs.max_const_offset_vec4 }
    } else {
        0
    };
    let constlen = shader.max_const_vec4.max(alloc_consts);
    // On A4xx–A8xx, constlen must be a multiple of 4 vec4s (16 dwords).
    let unit = (compiler.const_upload_unit as u32).max(4);
    let mut v_constlen = constlen.div_ceil(unit) * unit;
    if shader.stage == compiler::bindings::MESA_SHADER_FRAGMENT
        && unsafe { (*compiler.info).quirks.QCTDD08517960_fs_constlen() }
    {
        v_constlen = v_constlen.max(4);
    }
    v.constlen = v_constlen;
    v.info.constlen = v.constlen;

    v.mergedregs = compiler.mergedregs;
    let max_bs = compiler.max_branchstack.max(2);
    v.branchstack = shader
        .branchstack
        .max(if has_preamble { 1 } else { 0 })
        .min(max_bs);
    v.has_ssbo = shader.has_ssbo;
    v.has_barrier = shader.has_barrier;
    v.bindless_ibo = shader.bindless_ibo;
    v.bindless_ubo = shader.bindless_ubo;
    v.bindless_tex = shader.bindless_tex;
    v.bindless_samp = shader.bindless_samp;
    v.need_driver_params = shader.need_driver_params;
    v.num_samp = shader.num_samp;
    v.has_kill = shader.has_kill;
    v.no_earlyz = shader.no_earlyz;
    v.need_pixlod = shader.need_pixlod;
    v.need_full_quad = shader.need_full_quad;
    v.writes_pos = shader.writes_pos;
    v.writes_psize = shader.writes_psize;
    v.writes_smask = shader.writes_smask;
    v.writes_viewport = shader.writes_viewport;
    v.writes_stencilref = shader.writes_stencilref;
    v.writes_shading_rate = shader.writes_shading_rate;
    v.frag_face = shader.frag_face;
    v.sample_shading |= shader.sample_shading;
    v.reads_primid = shader.reads_primid;
    v.reads_shading_rate = shader.reads_shading_rate;
    v.reads_smask = shader.reads_smask;
    v.has_no_side_effects = !shader.writes_memory;
    if shader.stage == compiler::bindings::MESA_SHADER_FRAGMENT {
        v.has_no_ds_effects = !shader.has_kill
            && !shader.writes_pos
            && !shader.writes_smask
            && !shader.writes_stencilref;
        v.empty = !has_preamble
            && shader.stage_outputs.is_empty()
            && shader.tex_prefetches.is_empty()
            && program
                .instrs
                .iter()
                .all(|i| matches!(i.op, Op::Nop | Op::End));
    }
    v.fragcoord_compmask = shader.fragcoord_compmask;
    v.total_in = shader.total_in;
    v.varying_in = shader.varying_in;
    v.attr_in = shader.attr_in;
    v.early_preamble = has_preamble;
    v.info.early_preamble = has_preamble;
    let pvt_align = compiler.pvtmem_per_fiber_align.max(1);
    let aligned_pvt = if shader.pvtmem_size > 0 {
        shader.pvtmem_size.div_ceil(pvt_align) * pvt_align
    } else {
        0
    };
    if compiler.max_pvtmem_size > 0 && aligned_pvt > compiler.max_pvtmem_size {
        return Err(format!(
            "pvtmem_size {} exceeds max {}",
            aligned_pvt, compiler.max_pvtmem_size
        ));
    }
    v.pvtmem_size = aligned_pvt;
    v.pvtmem_per_wave = shader.pvtmem_per_wave;

    // Register normal stage inputs FIRST (required by Turnip/ir3 ABI: sysvals come after!).
    for inp in &shader.stage_inputs {
        let rc = unsafe {
            irn_variant_add_stage_input(
                v,
                inp.slot,
                inp.regid,
                inp.compmask,
                inp.inloc,
                inp.bary,
                inp.flat,
                inp.half,
            )
        };
        if rc < 0 {
            return Err("exceeded v->inputs capacity (stage_inputs)".to_string());
        }
    }

    // Register sysval inputs (`local_invocation_id`, `workgroup_id`, VS/FS sysvals).
    for &(slot, regid, compmask) in &shader.sysval_inputs {
        let rc = unsafe { irn_variant_add_sysval_input(v, slot, regid, compmask) };
        if rc < 0 {
            return Err("exceeded v->inputs capacity".to_string());
        }
    }

    // Register stage outputs (VS varyings / FS color & depth outputs).
    for out in &shader.stage_outputs {
        let rc = unsafe {
            irn_variant_add_stage_output(
                v,
                out.slot,
                out.regid,
                out.half,
                out.view,
                out.aliased_components,
            )
        };
        if rc < 0 {
            return Err("exceeded v->outputs capacity".to_string());
        }
    }

    // Register FS hardware initial texture prefetches (`SP_PS_INITIAL_TEX_LOAD_CMD`).
    for pf in &shader.tex_prefetches {
        let rc = unsafe {
            irn_variant_add_tex_prefetch(
                v,
                pf.src_inloc,
                pf.dst_regid,
                pf.wrmask,
                pf.half,
                pf.bindless,
                pf.tex_id,
                pf.samp_id,
                pf.tex_bindless_id,
                pf.samp_bindless_id,
            )
        };
        if rc < 0 {
            return Err("exceeded v->sampler_prefetch capacity".to_string());
        }
    }
    v.prefetch_end_of_quad = shader.prefetch_end_of_quad;

    Ok(EncodeStats {
        instr_count,
        nop_count,
        preamble_instrs,
        constlen: v.constlen,
    })
}
