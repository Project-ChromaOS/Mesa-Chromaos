// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Direct NIR -> Pure SSA Machine IR lowering for Adreno A7xx / A8xx
// Compute Shaders (ZERO dependency on legacy `ir3_compiler_nir.c` or `ir3_nir_*`).

use std::collections::HashMap;

use compiler::bindings::*;
use compiler::nir::*;
use ir_next_bindings::{
    ir3_compiler, ir3_shader_options, ir3_shader_variant, irn_const_state_driver_params_dwords,
    irn_const_state_driver_params_ubo,
};

use crate::ir::{
    BlockId, Cat2Op, Cat3Op, Cat4Op, Dst, Instr, Op, Reg, RegFile, Shader, ShflMode, Src, SrcMod,
    SsaId,
};
use crate::isa::{HwCond, HwType};

/// Bindless descriptor info tracked from `nir_intrinsic_bindless_resource_ir3`.
#[derive(Copy, Clone, Debug)]
struct BindlessDesc {
    base: u8,
    idx: Src, // ImmU(u32) or Ssa(SsaId)
    uniform: bool,
}

/// Scalar SSA values representing a NIR `nir_def` (up to 4 components, or 2x32 for u64).
#[derive(Clone, Debug)]
enum NirVal {
    Scalars(Vec<SsaId>),
    /// 64-bit scalar value stored as `(lo_u32, hi_u32)`.
    U64(SsaId, SsaId),
    Bindless(BindlessDesc),
}

impl NirVal {
    fn comp(&self, idx: usize) -> Result<SsaId, String> {
        match self {
            NirVal::Scalars(v) => v
                .get(idx)
                .copied()
                .ok_or_else(|| format!("component {idx} out of range (len {})", v.len())),
            NirVal::U64(lo, hi) => match idx {
                0 => Ok(*lo),
                1 => Ok(*hi),
                _ => Err(format!("u64 component {idx} out of range")),
            },
            NirVal::Bindless(_) => Err("cannot read bindless descriptor as scalar".to_string()),
        }
    }

    fn as_u64(&self) -> Result<(SsaId, SsaId), String> {
        match self {
            NirVal::U64(lo, hi) => Ok((*lo, *hi)),
            NirVal::Scalars(v) if v.len() == 2 => Ok((v[0], v[1])),
            other => Err(format!("expected 64-bit value, got {other:?}")),
        }
    }
}

struct LoopCtx {
    header: BlockId,
    after: BlockId,
}

struct LowerCtx<'a> {
    shader: Shader,
    compiler: &'a ir3_compiler,
    variant: &'a mut ir3_shader_variant,
    options: &'a ir3_shader_options,
    dp_base_dwords: Option<u16>,

    /// Map `nir_def` raw pointer -> lowered `NirVal`.
    defs: HashMap<usize, NirVal>,
    /// Map `nir_block` raw pointer -> `BlockId`.
    blocks: HashMap<usize, BlockId>,
    /// Deferred phi fixups: `(phi_block, instr_idx, vec_of_(nir_pred_ptr, nir_src_def_ptr, comp))`.
    pending_phis: Vec<(BlockId, usize, Vec<(usize, usize, usize)>)>,

    cur_block: BlockId,
    loop_stack: Vec<LoopCtx>,

    // Lazily allocated entry-block sysvals.
    local_id_ssa: Option<[SsaId; 3]>,
    wg_id_ssa: Option<[SsaId; 3]>,
    entry_block: BlockId,
}

impl<'a> LowerCtx<'a> {
    fn emit(&mut self, ins: Instr) {
        self.shader.blocks[self.cur_block.0 as usize].instrs.push(ins);
    }

    fn emit_in(&mut self, block: BlockId, ins: Instr) {
        self.shader.blocks[block.0 as usize].instrs.push(ins);
    }

    fn emit_entry_front(&mut self, ins: Instr) {
        self.shader.blocks[self.entry_block.0 as usize]
            .instrs
            .insert(0, ins);
    }

    fn block_for(&self, nb: &nir_block) -> Result<BlockId, String> {
        let key = nb as *const nir_block as usize;
        self.blocks
            .get(&key)
            .copied()
            .ok_or_else(|| "missing nir_block in map".to_string())
    }

    fn get_def(&self, d: &nir_def) -> Result<&NirVal, String> {
        let key = d as *const nir_def as usize;
        self.defs
            .get(&key)
            .ok_or_else(|| format!("undefined nir_def %{}(bits={}, comps={})", d.index, d.bit_size, d.num_components))
    }

    fn set_def(&mut self, d: &nir_def, val: NirVal) {
        self.defs.insert(d as *const nir_def as usize, val);
    }

    fn reg_file_for_bits(bit_size: u8) -> Result<RegFile, String> {
        match bit_size {
            1 | 32 => Ok(RegFile::Full),
            16 => Ok(RegFile::Half),
            other => Err(format!("unsupported scalar bit_size {other}")),
        }
    }

    fn hw_type_u(bit_size: u8) -> Result<HwType, String> {
        match bit_size {
            1 | 32 => Ok(HwType::U32),
            16 => Ok(HwType::U16),
            8 => Ok(HwType::U8),
            other => Err(format!("unsupported unsigned bit_size {other}")),
        }
    }

    fn emit_imm_u32(&mut self, val: u32) -> SsaId {
        let dst = self.shader.new_ssa(RegFile::Full, 1);
        self.emit(Instr::new(
            Dst::Ssa(dst),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::ImmU(val),
                round: 0,
            },
        ));
        dst
    }

    fn emit_imm_u16(&mut self, val: u16) -> SsaId {
        let dst = self.shader.new_ssa(RegFile::Half, 1);
        self.emit(Instr::new(
            Dst::Ssa(dst),
            Op::Mov {
                src_ty: HwType::U16,
                dst_ty: HwType::U16,
                src: Src::ImmU(val as u32),
                round: 0,
            },
        ));
        dst
    }

    fn emit_const_load(&mut self, const_comp: u16, bit_size: u8) -> Result<SsaId, String> {
        self.shader.record_const_comp(const_comp);
        let file = Self::reg_file_for_bits(bit_size)?;
        let ty = Self::hw_type_u(bit_size)?;
        let dst = self.shader.new_ssa(file, 1);
        self.emit(Instr::new(
            Dst::Ssa(dst),
            Op::Mov {
                src_ty: ty,
                dst_ty: ty,
                src: Src::Const(const_comp),
                round: 0,
            },
        ));
        Ok(dst)
    }

    fn ensure_local_id(&mut self) -> [SsaId; 3] {
        if let Some(arr) = self.local_id_ssa {
            return arr;
        }
        // Pre-colored r0.x, r0.y, r0.z for SYSTEM_VALUE_LOCAL_INVOCATION_ID.
        let vec_ssa = self.shader.new_fixed_ssa(Reg::full(0), 3);
        self.shader.sysval_inputs.push((
            SYSTEM_VALUE_LOCAL_INVOCATION_ID as u8,
            0,
            0x7,
        ));
        let x = self.shader.new_ssa(RegFile::Full, 1);
        let y = self.shader.new_ssa(RegFile::Full, 1);
        let z = self.shader.new_ssa(RegFile::Full, 1);
        // Insert splits after input at entry block front (reverse order for insert(0)).
        self.emit_entry_front(Instr::new(Dst::Ssa(z), Op::Split { src: Src::Ssa(vec_ssa), comp: 2 }));
        self.emit_entry_front(Instr::new(Dst::Ssa(y), Op::Split { src: Src::Ssa(vec_ssa), comp: 1 }));
        self.emit_entry_front(Instr::new(Dst::Ssa(x), Op::Split { src: Src::Ssa(vec_ssa), comp: 0 }));
        self.emit_entry_front(Instr::with_comps(
            Dst::Ssa(vec_ssa),
            3,
            Op::Input {
                slot: SYSTEM_VALUE_LOCAL_INVOCATION_ID as u8,
                compmask: 0x7,
            },
        ));
        let arr = [x, y, z];
        self.local_id_ssa = Some(arr);
        arr
    }

    fn ensure_wg_id(&mut self) -> [SsaId; 3] {
        if let Some(arr) = self.wg_id_ssa {
            return arr;
        }
        // Pre-colored r48.x, r48.y, r48.z (shared GPR) for SYSTEM_VALUE_WORKGROUP_ID.
        // IMPORTANT: On Adreno A7xx/A8xx, writing shared GPRs (r48..r63) outside a
        // preamble (`shps`..`shpe`) is illegal — copy DIRECTLY from hardware
        // r48.x/y/z into normal Full GPRs without any intermediate SharedFull copy!
        let regid = 48u16 * 4;
        let vec_ssa = self.shader.new_fixed_ssa(Reg::shared_full(regid), 3);
        self.shader.sysval_inputs.push((
            SYSTEM_VALUE_WORKGROUP_ID as u8,
            regid as u8,
            0x7,
        ));
        let x = self.shader.new_ssa(RegFile::Full, 1);
        let y = self.shader.new_ssa(RegFile::Full, 1);
        let z = self.shader.new_ssa(RegFile::Full, 1);

        // Insert at entry block front (reverse order).
        self.emit_entry_front(Instr::new(
            Dst::Ssa(z),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::Reg(Reg::shared_full(regid + 2)),
                round: 0,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(y),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::Reg(Reg::shared_full(regid + 1)),
                round: 0,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(x),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::Reg(Reg::shared_full(regid)),
                round: 0,
            },
        ));
        self.emit_entry_front(Instr::with_comps(
            Dst::Ssa(vec_ssa),
            3,
            Op::Input {
                slot: SYSTEM_VALUE_WORKGROUP_ID as u8,
                compmask: 0x7,
            },
        ));
        let arr = [x, y, z];
        self.wg_id_ssa = Some(arr);
        arr
    }

    fn emit_collect(&mut self, srcs: Vec<SsaId>, file: RegFile, ty: HwType) -> SsaId {
        if srcs.len() == 1 {
            return srcs[0];
        }
        let comps = srcs.len() as u8;
        let dst = self.shader.new_ssa(file, comps);
        self.emit(Instr::with_comps(
            Dst::Ssa(dst),
            comps,
            Op::Collect {
                srcs: srcs.into_iter().map(Src::Ssa).collect(),
                ty,
            },
        ));
        dst
    }

    fn emit_splits(&mut self, vec_ssa: SsaId, file: RegFile, comps: u8) -> Vec<SsaId> {
        if comps == 1 {
            return vec![vec_ssa];
        }
        let mut out = Vec::with_capacity(comps as usize);
        for c in 0..comps {
            let s = self.shader.new_ssa(file, 1);
            self.emit(Instr::new(
                Dst::Ssa(s),
                Op::Split {
                    src: Src::Ssa(vec_ssa),
                    comp: c,
                },
            ));
            out.push(s);
        }
        out
    }

    fn emit_cat2(
        &mut self,
        op: Cat2Op,
        full: bool,
        dst_file: RegFile,
        cond: HwCond,
        s1: Src,
        mod1: SrcMod,
        s2: Src,
        mod2: SrcMod,
    ) -> SsaId {
        let dst = self.shader.new_ssa(dst_file, 1);
        let dst_conv = if dst_file == RegFile::Pred {
            false
        } else {
            full == dst_file.is_half()
        };
        self.emit(Instr::new(
            Dst::Ssa(dst),
            Op::Cat2 {
                op,
                full,
                dst_conv,
                cond,
                src1: s1,
                mod1,
                src2: s2,
                mod2,
            },
        ));
        dst
    }

    fn emit_cat3(
        &mut self,
        op: Cat3Op,
        dst_file: RegFile,
        s1: Src,
        m1: bool,
        s2: Src,
        m2: bool,
        s3: Src,
        m3: bool,
    ) -> SsaId {
        let dst = self.shader.new_ssa(dst_file, 1);
        self.emit(Instr::new(
            Dst::Ssa(dst),
            Op::Cat3 {
                op,
                src1: s1,
                mod1: m1,
                src2: s2,
                mod2: m2,
                src3: s3,
                mod3: m3,
            },
        ));
        dst
    }

    fn emit_cat4(&mut self, op: Cat4Op, full: bool, s: Src, m: SrcMod) -> SsaId {
        let file = if full { RegFile::Full } else { RegFile::Half };
        let dst = self.shader.new_ssa(file, 1);
        self.emit(Instr::new(
            Dst::Ssa(dst),
            Op::Cat4 {
                op,
                full,
                dst_conv: false,
                src: s,
                src_mod: m,
            },
        ));
        dst
    }

    /// 32x32 -> 32 integer multiply using Adreno's native 3-instruction sequence:
    ///   lo  = mull.u a, b
    ///   hi1 = madsh.m16 a, b, lo
    ///   res = madsh.m16 b, a, hi1
    fn emit_imul32(&mut self, a: SsaId, b: SsaId) -> SsaId {
        let lo = self.emit_cat2(
            Cat2Op::MullU,
            true,
            RegFile::Full,
            HwCond::Lt,
            Src::Ssa(a),
            SrcMod::None,
            Src::Ssa(b),
            SrcMod::None,
        );
        let hi1 = self.emit_cat3(
            Cat3Op::MadshM16,
            RegFile::Full,
            Src::Ssa(a),
            false,
            Src::Ssa(b),
            false,
            Src::Ssa(lo),
            false,
        );
        self.emit_cat3(
            Cat3Op::MadshM16,
            RegFile::Full,
            Src::Ssa(b),
            false,
            Src::Ssa(a),
            false,
            Src::Ssa(hi1),
            false,
        )
    }

    fn alu_src_ssa(&self, alu: &nir_alu_instr, idx: usize) -> Result<SsaId, String> {
        let asrc = alu.get_src(idx);
        let def = asrc.src.as_def();
        let val = self.get_def(def)?;
        val.comp(asrc.swizzle[0] as usize)
    }

    fn lower_alu(&mut self, alu: &nir_alu_instr) -> Result<(), String> {
        let dst_def = &alu.def;
        let bits = dst_def.bit_size;
        let comps = dst_def.num_components;

        // Handle vector pack (`vec2/3/4`) and 64-bit pack/unpack cleanly.
        match alu.op {
            nir_op_vec2 | nir_op_vec3 | nir_op_vec4 => {
                let mut v = Vec::with_capacity(comps as usize);
                for i in 0..(comps as usize) {
                    v.push(self.alu_src_ssa(alu, i)?);
                }
                self.set_def(dst_def, NirVal::Scalars(v));
                return Ok(());
            }
            nir_op_pack_64_2x32_split => {
                let lo = self.alu_src_ssa(alu, 0)?;
                let hi = self.alu_src_ssa(alu, 1)?;
                self.set_def(dst_def, NirVal::U64(lo, hi));
                return Ok(());
            }
            nir_op_pack_64_2x32 => {
                let asrc = alu.get_src(0);
                let val = self.get_def(asrc.src.as_def())?;
                let lo = val.comp(asrc.swizzle[0] as usize)?;
                let hi = val.comp(asrc.swizzle[1] as usize)?;
                self.set_def(dst_def, NirVal::U64(lo, hi));
                return Ok(());
            }
            nir_op_unpack_64_2x32_split_x => {
                let (lo, _) = self.get_def(alu.get_src(0).src.as_def())?.as_u64()?;
                self.set_def(dst_def, NirVal::Scalars(vec![lo]));
                return Ok(());
            }
            nir_op_unpack_64_2x32_split_y => {
                let (_, hi) = self.get_def(alu.get_src(0).src.as_def())?.as_u64()?;
                self.set_def(dst_def, NirVal::Scalars(vec![hi]));
                return Ok(());
            }
            nir_op_unpack_64_2x32 => {
                let (lo, hi) = self.get_def(alu.get_src(0).src.as_def())?.as_u64()?;
                self.set_def(dst_def, NirVal::Scalars(vec![lo, hi]));
                return Ok(());
            }
            _ => {}
        }

        if comps != 1 {
            return Err(format!("non-scalar ALU {:?} (comps={})", alu.info().name(), comps));
        }

        // Handle 64-bit mov / bcsel.
        if bits == 64 {
            match alu.op {
                nir_op_mov => {
                    let (lo, hi) = self.get_def(alu.get_src(0).src.as_def())?.as_u64()?;
                    self.set_def(dst_def, NirVal::U64(lo, hi));
                    return Ok(());
                }
                nir_op_bcsel => {
                    let cond = self.alu_src_ssa(alu, 0)?;
                    let (alo, ahi) = self.get_def(alu.get_src(1).src.as_def())?.as_u64()?;
                    let (blo, bhi) = self.get_def(alu.get_src(2).src.as_def())?.as_u64()?;
                    let rlo = self.emit_cat3(
                        Cat3Op::SelB32,
                        RegFile::Full,
                        Src::Ssa(alo),
                        false,
                        Src::Ssa(cond),
                        false,
                        Src::Ssa(blo),
                        false,
                    );
                    let rhi = self.emit_cat3(
                        Cat3Op::SelB32,
                        RegFile::Full,
                        Src::Ssa(ahi),
                        false,
                        Src::Ssa(cond),
                        false,
                        Src::Ssa(bhi),
                        false,
                    );
                    self.set_def(dst_def, NirVal::U64(rlo, rhi));
                    return Ok(());
                }
                _ => {
                    return Err(format!("unsupported 64-bit ALU {}", alu.info().name()));
                }
            }
        }

        let dst_file = Self::reg_file_for_bits(bits)?;
        let full = bits != 16;

        let res: SsaId = match alu.op {
            nir_op_mov => self.alu_src_ssa(alu, 0)?,

            // ---- Float binary / unary ----
            nir_op_fadd => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::AddF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_fsub => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::AddF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::Neg)
            }
            nir_op_fmul => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MulF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_ffma | nir_op_fmad => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let c = self.alu_src_ssa(alu, 2)?;
                let op = if full { Cat3Op::MadF32 } else { Cat3Op::MadF16 };
                self.emit_cat3(op, dst_file, Src::Ssa(a), false, Src::Ssa(b), false, Src::Ssa(c), false)
            }
            nir_op_fmin => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MinF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_fmax => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MaxF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_fabs => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::AbsNegF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::Abs, Src::Undef, SrcMod::None)
            }
            nir_op_fneg => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::AbsNegF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::Neg, Src::Undef, SrcMod::None)
            }
            nir_op_fsat => {
                let a = self.alu_src_ssa(alu, 0)?;
                let dst = self.shader.new_ssa(dst_file, 1);
                let mut ins = Instr::new(
                    Dst::Ssa(dst),
                    Op::Cat2 {
                        op: Cat2Op::MaxF,
                        full,
                        dst_conv: false,
                        cond: HwCond::Lt,
                        src1: Src::Ssa(a),
                        mod1: SrcMod::None,
                        src2: Src::Ssa(a),
                        mod2: SrcMod::None,
                    },
                );
                ins.flags.sat = true;
                self.emit(ins);
                dst
            }
            nir_op_ffloor => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::FloorF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_fceil => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::CeilF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_ftrunc => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::TruncF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_fround_even => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::RndneF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_fsign => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::SignF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_frcp => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat4(Cat4Op::Rcp, full, Src::Ssa(a), SrcMod::None)
            }
            nir_op_frsq => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat4(Cat4Op::Rsq, full, Src::Ssa(a), SrcMod::None)
            }
            nir_op_fsqrt => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat4(Cat4Op::Sqrt, full, Src::Ssa(a), SrcMod::None)
            }
            nir_op_fexp2 => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat4(Cat4Op::Exp2, full, Src::Ssa(a), SrcMod::None)
            }
            nir_op_flog2 => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat4(Cat4Op::Log2, full, Src::Ssa(a), SrcMod::None)
            }
            nir_op_fsin => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat4(Cat4Op::Sin, full, Src::Ssa(a), SrcMod::None)
            }
            nir_op_fcos => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat4(Cat4Op::Cos, full, Src::Ssa(a), SrcMod::None)
            }
            nir_op_fdiv => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let rcp_b = self.emit_cat4(Cat4Op::Rcp, full, Src::Ssa(b), SrcMod::None);
                self.emit_cat2(Cat2Op::MulF, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(rcp_b), SrcMod::None)
            }

            // ---- Integer arithmetic ----
            nir_op_iadd => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::AddU, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_iadd3 => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let c = self.alu_src_ssa(alu, 2)?;
                let ab = self.emit_cat2(Cat2Op::AddU, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None);
                self.emit_cat2(Cat2Op::AddU, full, dst_file, HwCond::Lt, Src::Ssa(ab), SrcMod::None, Src::Ssa(c), SrcMod::None)
            }
            nir_op_isub => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::SubU, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_uadd_sat => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let sum = self.emit_cat2(Cat2Op::AddU, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None);
                let ovf = self.emit_cat2(Cat2Op::CmpSU, full, dst_file, HwCond::Lt, Src::Ssa(sum), SrcMod::None, Src::Ssa(a), SrcMod::None);
                let sat_val = if full { self.emit_imm_u32(u32::MAX) } else { self.emit_imm_u16(u16::MAX) };
                let sel_op = if full { Cat3Op::SelB32 } else { Cat3Op::SelB16 };
                self.emit_cat3(sel_op, dst_file, Src::Ssa(sat_val), false, Src::Ssa(ovf), false, Src::Ssa(sum), false)
            }
            nir_op_usub_sat => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let diff = self.emit_cat2(Cat2Op::SubU, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None);
                let gt = self.emit_cat2(Cat2Op::CmpSU, full, dst_file, HwCond::Gt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None);
                let zero = if full { self.emit_imm_u32(0) } else { self.emit_imm_u16(0) };
                let sel_op = if full { Cat3Op::SelB32 } else { Cat3Op::SelB16 };
                self.emit_cat3(sel_op, dst_file, Src::Ssa(diff), false, Src::Ssa(gt), false, Src::Ssa(zero), false)
            }
            nir_op_ineg => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::AbsNegS, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::Neg, Src::Undef, SrcMod::None)
            }
            nir_op_iabs => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::AbsNegS, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::Abs, Src::Undef, SrcMod::None)
            }
            nir_op_imin => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MinS, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_imax => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MaxS, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_umin => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MinU, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_umax => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MaxU, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_imul => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                if full {
                    self.emit_imul32(a, b)
                } else {
                    self.emit_cat2(Cat2Op::MullU, false, RegFile::Half, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
                }
            }
            nir_op_umul_high => {
                if !full {
                    return Err("16-bit umul_high should be lowered to 32-bit".to_string());
                }
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let mask16 = self.emit_imm_u32(0xffff);
                let a_lo = self.emit_cat2(Cat2Op::AndB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(mask16), SrcMod::None);
                let b_lo = self.emit_cat2(Cat2Op::AndB, true, RegFile::Full, HwCond::Lt, Src::Ssa(b), SrcMod::None, Src::Ssa(mask16), SrcMod::None);
                let a_hi = self.emit_cat2(Cat2Op::ShrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::ImmI(16), SrcMod::None);
                let b_hi = self.emit_cat2(Cat2Op::ShrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(b), SrcMod::None, Src::ImmI(16), SrcMod::None);

                let ll = self.emit_cat2(Cat2Op::MullU, true, RegFile::Full, HwCond::Lt, Src::Ssa(a_lo), SrcMod::None, Src::Ssa(b_lo), SrcMod::None);
                let lh = self.emit_cat2(Cat2Op::MullU, true, RegFile::Full, HwCond::Lt, Src::Ssa(a_lo), SrcMod::None, Src::Ssa(b_hi), SrcMod::None);
                let hl = self.emit_cat2(Cat2Op::MullU, true, RegFile::Full, HwCond::Lt, Src::Ssa(a_hi), SrcMod::None, Src::Ssa(b_lo), SrcMod::None);
                let hh = self.emit_cat2(Cat2Op::MullU, true, RegFile::Full, HwCond::Lt, Src::Ssa(a_hi), SrcMod::None, Src::Ssa(b_hi), SrcMod::None);

                let ll_hi = self.emit_cat2(Cat2Op::ShrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(ll), SrcMod::None, Src::ImmI(16), SrcMod::None);
                let t1 = self.emit_cat2(Cat2Op::AddU, true, RegFile::Full, HwCond::Lt, Src::Ssa(ll_hi), SrcMod::None, Src::Ssa(lh), SrcMod::None);
                let t1_lo = self.emit_cat2(Cat2Op::AndB, true, RegFile::Full, HwCond::Lt, Src::Ssa(t1), SrcMod::None, Src::Ssa(mask16), SrcMod::None);
                let t1_hi = self.emit_cat2(Cat2Op::ShrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(t1), SrcMod::None, Src::ImmI(16), SrcMod::None);

                let t2 = self.emit_cat2(Cat2Op::AddU, true, RegFile::Full, HwCond::Lt, Src::Ssa(t1_lo), SrcMod::None, Src::Ssa(hl), SrcMod::None);
                let t2_hi = self.emit_cat2(Cat2Op::ShrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(t2), SrcMod::None, Src::ImmI(16), SrcMod::None);

                let hi0 = self.emit_cat2(Cat2Op::AddU, true, RegFile::Full, HwCond::Lt, Src::Ssa(hh), SrcMod::None, Src::Ssa(t1_hi), SrcMod::None);
                self.emit_cat2(Cat2Op::AddU, true, RegFile::Full, HwCond::Lt, Src::Ssa(hi0), SrcMod::None, Src::Ssa(t2_hi), SrcMod::None)
            }
            nir_op_umul24 => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MulU24, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_imul24 => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MulS24, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }

            // ---- Bitwise & Shift ----
            nir_op_iand => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::AndB, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_ior => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::OrB, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_ixor => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::XorB, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_inot => {
                let a = self.alu_src_ssa(alu, 0)?;
                if bits == 1 {
                    // 1-bit boolean NOT: `{0, 1} ^ 1`.
                    self.emit_cat2(Cat2Op::XorB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::ImmI(1), SrcMod::None)
                } else {
                    self.emit_cat2(Cat2Op::NotB, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
                }
            }
            nir_op_ishl => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::ShlB, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_ushr => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::ShrB, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_ishr => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::AshrB, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_bit_count => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::CbitsB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_bitfield_reverse => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::BfrevB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_find_lsb => {
                let a = self.alu_src_ssa(alu, 0)?;
                let rev = self.emit_cat2(Cat2Op::BfrevB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None);
                // On Adreno gen >= 4, `clz.b(0) == -1`, matching NIR `find_lsb(0) == -1`!
                self.emit_cat2(Cat2Op::ClzB, true, RegFile::Full, HwCond::Lt, Src::Ssa(rev), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_ufind_msb_rev => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::ClzB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_ufind_msb => {
                let a = self.alu_src_ssa(alu, 0)?;
                let lz = self.emit_cat2(Cat2Op::ClzB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None);
                // If a == 0, lz == -1; else 31 - lz.
                let inv = self.emit_cat2(Cat2Op::SubS, true, RegFile::Full, HwCond::Lt, Src::ImmI(31), SrcMod::None, Src::Ssa(lz), SrcMod::None);
                let is_nz = self.emit_cat2(Cat2Op::CmpSU, true, RegFile::Full, HwCond::Ne, Src::Ssa(a), SrcMod::None, Src::ImmI(0), SrcMod::None);
                let neg1 = self.emit_imm_u32(u32::MAX);
                self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(inv), false, Src::Ssa(is_nz), false, Src::Ssa(neg1), false)
            }

            // ---- Comparisons (produce 0/1 in Full GPR) ----
            nir_op_ieq | nir_op_ine | nir_op_ilt | nir_op_ige | nir_op_ult | nir_op_uge
            | nir_op_feq | nir_op_fneu | nir_op_flt | nir_op_fge => {
                let src_bits = alu.get_src(0).bit_size();
                if src_bits == 64 {
                    return Err("64-bit comparison not yet implemented".to_string());
                }
                let src_full = src_bits != 16;
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let (op, cond) = match alu.op {
                    nir_op_ieq => (Cat2Op::CmpSS, HwCond::Eq),
                    nir_op_ine => (Cat2Op::CmpSS, HwCond::Ne),
                    nir_op_ilt => (Cat2Op::CmpSS, HwCond::Lt),
                    nir_op_ige => (Cat2Op::CmpSS, HwCond::Ge),
                    nir_op_ult => (Cat2Op::CmpSU, HwCond::Lt),
                    nir_op_uge => (Cat2Op::CmpSU, HwCond::Ge),
                    nir_op_feq => (Cat2Op::CmpSF, HwCond::Eq),
                    nir_op_fneu => (Cat2Op::CmpSF, HwCond::Ne),
                    nir_op_flt => (Cat2Op::CmpSF, HwCond::Lt),
                    nir_op_fge => (Cat2Op::CmpSF, HwCond::Ge),
                    _ => unreachable!(),
                };
                if src_full {
                    self.emit_cat2(op, true, RegFile::Full, cond, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
                } else {
                    // On Adreno Cat2, 16-bit `cmps.{f,s,u}` (full=false) writes a Half GPR (`hr*`).
                    // Widen to canonical 32-bit `Full` boolean via `cov.u16u32`.
                    let hres = self.emit_cat2(op, false, RegFile::Half, cond, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None);
                    let fres = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(fres),
                        Op::Mov {
                            src_ty: HwType::U16,
                            dst_ty: HwType::U32,
                            src: Src::Ssa(hres),
                            round: 0,
                        },
                    ));
                    fres
                }
            }

            // ---- Select (`bcsel(cond, a, b)` -> `sel.b32 a, cond, b`) ----
            nir_op_bcsel => {
                let cond = self.alu_src_ssa(alu, 0)?;
                let a = self.alu_src_ssa(alu, 1)?;
                let b = self.alu_src_ssa(alu, 2)?;
                if full {
                    self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(a), false, Src::Ssa(cond), false, Src::Ssa(b), false)
                } else {
                    // `sel.b16` requires half condition register!
                    let cond_h = self.shader.new_ssa(RegFile::Half, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(cond_h),
                        Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U16,
                            src: Src::Ssa(cond),
                            round: 0,
                        },
                    ));
                    self.emit_cat3(Cat3Op::SelB16, RegFile::Half, Src::Ssa(a), false, Src::Ssa(cond_h), false, Src::Ssa(b), false)
                }
            }
            nir_op_icsel_eqz => {
                let cond = self.alu_src_ssa(alu, 0)?;
                let a = self.alu_src_ssa(alu, 1)?;
                let b = self.alu_src_ssa(alu, 2)?;
                let cond_bits = alu.get_src(0).bit_size();
                let (t_val, f_val) = (b, a);
                if full {
                    let c32 = if cond_bits == 16 {
                        let tmp = self.shader.new_ssa(RegFile::Full, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(tmp),
                            Op::Mov { src_ty: HwType::U16, dst_ty: HwType::U32, src: Src::Ssa(cond), round: 0 },
                        ));
                        tmp
                    } else {
                        cond
                    };
                    self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(t_val), false, Src::Ssa(c32), false, Src::Ssa(f_val), false)
                } else {
                    let c16 = if cond_bits != 16 {
                        let tmp = self.shader.new_ssa(RegFile::Half, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(tmp),
                            Op::Mov { src_ty: HwType::U32, dst_ty: HwType::U16, src: Src::Ssa(cond), round: 0 },
                        ));
                        tmp
                    } else {
                        cond
                    };
                    self.emit_cat3(Cat3Op::SelB16, RegFile::Half, Src::Ssa(t_val), false, Src::Ssa(c16), false, Src::Ssa(f_val), false)
                }
            }
            nir_op_fcsel_gt | nir_op_fcsel_ge => {
                let c_val = self.alu_src_ssa(alu, 0)?;
                let a = self.alu_src_ssa(alu, 1)?;
                let b = self.alu_src_ssa(alu, 2)?;
                let c_bits = alu.get_src(0).bit_size();
                let c_full = c_bits != 16;
                let zero = if c_full { self.emit_imm_u32(0) } else { self.emit_imm_u16(0) };
                let cmp_cond = if alu.op == nir_op_fcsel_gt { HwCond::Gt } else { HwCond::Ge };
                let cmp_file = if c_full { RegFile::Full } else { RegFile::Half };
                let cmp = self.emit_cat2(Cat2Op::CmpSF, c_full, cmp_file, cmp_cond, Src::Ssa(c_val), SrcMod::None, Src::Ssa(zero), SrcMod::None);
                if full {
                    let c32 = if !c_full {
                        let tmp = self.shader.new_ssa(RegFile::Full, 1);
                        self.emit(Instr::new(Dst::Ssa(tmp), Op::Mov { src_ty: HwType::U16, dst_ty: HwType::U32, src: Src::Ssa(cmp), round: 0 }));
                        tmp
                    } else {
                        cmp
                    };
                    self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(a), false, Src::Ssa(c32), false, Src::Ssa(b), false)
                } else {
                    let c16 = if c_full {
                        let tmp = self.shader.new_ssa(RegFile::Half, 1);
                        self.emit(Instr::new(Dst::Ssa(tmp), Op::Mov { src_ty: HwType::U32, dst_ty: HwType::U16, src: Src::Ssa(cmp), round: 0 }));
                        tmp
                    } else {
                        cmp
                    };
                    self.emit_cat3(Cat3Op::SelB16, RegFile::Half, Src::Ssa(a), false, Src::Ssa(c16), false, Src::Ssa(b), false)
                }
            }

            // ---- Type Conversions (Cat1 `cov.*`) ----
            nir_op_f2i32 | nir_op_f2u32 | nir_op_f2i16 | nir_op_f2u16
            | nir_op_i2f32 | nir_op_u2f32 | nir_op_i2f16 | nir_op_u2f16
            | nir_op_f2f16 | nir_op_f2f16_rtne | nir_op_f2f16_rtz | nir_op_f2f32
            | nir_op_i2i32 | nir_op_i2i16 | nir_op_u2u32 | nir_op_u2u16 => {
                let src_bits = alu.get_src(0).bit_size();
                if src_bits == 64 || src_bits == 8 {
                    return Err(format!("unsupported conv src bit_size {src_bits}"));
                }
                let s = self.alu_src_ssa(alu, 0)?;
                let src_ty = match alu.op {
                    nir_op_f2i32 | nir_op_f2u32 | nir_op_f2i16 | nir_op_f2u16
                    | nir_op_f2f16 | nir_op_f2f16_rtne | nir_op_f2f16_rtz | nir_op_f2f32 => {
                        if src_bits == 16 { HwType::F16 } else { HwType::F32 }
                    }
                    nir_op_i2f32 | nir_op_i2f16 | nir_op_i2i32 | nir_op_i2i16 => {
                        if src_bits == 16 { HwType::S16 } else { HwType::S32 }
                    }
                    _ => {
                        if src_bits == 16 { HwType::U16 } else { HwType::U32 }
                    }
                };
                let dst_ty = match alu.op {
                    nir_op_f2i32 | nir_op_i2i32 => HwType::S32,
                    nir_op_f2u32 | nir_op_u2u32 => HwType::U32,
                    nir_op_f2i16 | nir_op_i2i16 => HwType::S16,
                    nir_op_f2u16 | nir_op_u2u16 => HwType::U16,
                    nir_op_i2f32 | nir_op_u2f32 | nir_op_f2f32 => HwType::F32,
                    nir_op_i2f16 | nir_op_u2f16 | nir_op_f2f16 | nir_op_f2f16_rtne | nir_op_f2f16_rtz => HwType::F16,
                    _ => unreachable!(),
                };
                // Adreno Cat1 `#round`: 0 = zero (RTZ), 1 = even (IEEE-754 RTE).
                // Integer->float and f2f16_rtne default to RTE (`(even)`).
                let round = match alu.op {
                    nir_op_i2f32 | nir_op_u2f32 | nir_op_i2f16 | nir_op_u2f16
                    | nir_op_f2f16 | nir_op_f2f16_rtne => 1,
                    _ => 0,
                };
                let dst = self.shader.new_ssa(dst_file, 1);
                self.emit(Instr::new(
                    Dst::Ssa(dst),
                    Op::Mov {
                        src_ty,
                        dst_ty,
                        src: Src::Ssa(s),
                        round,
                    },
                ));
                dst
            }

            nir_op_b2i32 | nir_op_b2i16 => {
                let s = self.alu_src_ssa(alu, 0)?;
                if bits == 32 {
                    s // Already 0 or 1 in Full GPR!
                } else {
                    let dst = self.shader.new_ssa(RegFile::Half, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(dst),
                        Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U16,
                            src: Src::Ssa(s),
                            round: 0,
                        },
                    ));
                    dst
                }
            }
            nir_op_b2f32 | nir_op_b2f16 => {
                let s = self.alu_src_ssa(alu, 0)?;
                let dst_ty = if bits == 32 { HwType::F32 } else { HwType::F16 };
                let dst = self.shader.new_ssa(dst_file, 1);
                self.emit(Instr::new(
                    Dst::Ssa(dst),
                    Op::Mov {
                        src_ty: HwType::U32,
                        dst_ty,
                        src: Src::Ssa(s),
                        round: 0,
                    },
                ));
                dst
            }
            _ => {
                return Err(format!("unsupported ALU op '{}' (bits={bits})", alu.info().name()));
            }
        };

        self.set_def(dst_def, NirVal::Scalars(vec![res]));
        Ok(())
    }

    fn resolve_bindless(&self, src: &nir_src, access: gl_access_qualifier) -> Result<BindlessDesc, String> {
        let val = self.get_def(src.as_def())?;
        match val {
            &NirVal::Bindless(mut desc) => {
                if (access & ACCESS_NON_UNIFORM) != 0 {
                    desc.uniform = false;
                }
                Ok(desc)
            }
            _ => Err("non-bindless resource access (fallback)".to_string()),
        }
    }

    fn lower_scaled_elem_offset(
        &mut self,
        off_src: &nir_src,
        target_shift: i32,
        cur_shift: i32,
    ) -> Result<SsaId, String> {
        let delta = target_shift - cur_shift;
        if delta == 0 {
            return self.get_def(off_src.as_def())?.comp(0);
        }
        if let Some(c) = off_src.as_uint() {
            let scaled = if delta > 0 {
                (c as u32) >> (delta as u32)
            } else {
                (c as u32) << ((-delta) as u32)
            };
            return Ok(self.emit_imm_u32(scaled));
        }
        let off_ssa = self.get_def(off_src.as_def())?.comp(0)?;
        if delta > 0 {
            Ok(self.emit_cat2(
                Cat2Op::ShrB,
                true,
                RegFile::Full,
                HwCond::Lt,
                Src::Ssa(off_ssa),
                SrcMod::None,
                Src::ImmI(delta),
                SrcMod::None,
            ))
        } else {
            Ok(self.emit_cat2(
                Cat2Op::ShlB,
                true,
                RegFile::Full,
                HwCond::Lt,
                Src::Ssa(off_ssa),
                SrcMod::None,
                Src::ImmI(-delta),
                SrcMod::None,
            ))
        }
    }

    fn lower_byte_to_elem_offset(&mut self, off_src: &nir_src, shift: u32) -> Result<SsaId, String> {
        self.lower_scaled_elem_offset(off_src, shift as i32, 0)
    }

    fn lower_intrinsic(&mut self, intr: &nir_intrinsic_instr) -> Result<(), String> {
        match intr.intrinsic {
            nir_intrinsic_load_local_invocation_id => {
                let ids = self.ensure_local_id();
                let n = intr.def.num_components as usize;
                self.set_def(&intr.def, NirVal::Scalars(ids[..n].to_vec()));
            }

            nir_intrinsic_load_workgroup_id => {
                let ids = self.ensure_wg_id();
                let n = intr.def.num_components as usize;
                self.set_def(&intr.def, NirVal::Scalars(ids[..n].to_vec()));
            }

            nir_intrinsic_load_num_workgroups
            | nir_intrinsic_load_base_workgroup_id
            | nir_intrinsic_load_subgroup_size
            | nir_intrinsic_load_workgroup_size => {
                self.shader.need_driver_params = true;
                let dp_off = match intr.intrinsic {
                    nir_intrinsic_load_num_workgroups => 0u16,
                    nir_intrinsic_load_base_workgroup_id => 4u16,
                    nir_intrinsic_load_subgroup_size => 7u16,
                    nir_intrinsic_load_workgroup_size => 8u16,
                    _ => unreachable!(),
                };
                let n = intr.def.num_components;
                let dp_ubo = unsafe { irn_const_state_driver_params_ubo(self.variant) };
                if dp_ubo >= 0 {
                    // A7xx/A8xx Turnip path (`load_shader_consts_via_preamble`):
                    // driver params live in bindful UBO slot `dp_ubo` (ST6_UBO).
                    let vec4_idx = (dp_off >> 2) as u32;
                    let comp_off = (dp_off & 3) as u8;
                    let dst_vec = self.shader.new_ssa(RegFile::Full, n);
                    self.emit(Instr::with_comps(
                        Dst::Ssa(dst_vec),
                        n,
                        Op::Ldc {
                            bindless: false,
                            base: 0,
                            comp_offset: comp_off,
                            comps: n,
                            ubo: Src::ImmU(dp_ubo as u32),
                            ubo_uniform: true,
                            offset: Src::ImmU(vec4_idx),
                        },
                    ));
                    let splits = self.emit_splits(dst_vec, RegFile::Full, n);
                    self.set_def(&intr.def, NirVal::Scalars(splits));
                } else {
                    // Direct const-file path (Gallium / non-preamble consts).
                    let dp_base = match self.dp_base_dwords {
                        Some(b) => b,
                        None => {
                            let d = unsafe { irn_const_state_driver_params_dwords(self.variant) };
                            if d < 0 {
                                return Err("driver_params const allocation failed".to_string());
                            }
                            self.dp_base_dwords = Some(d as u16);
                            d as u16
                        }
                    };
                    let mut out = Vec::with_capacity(n as usize);
                    for i in 0..(n as usize) {
                        let c = dp_base + dp_off + (i as u16);
                        out.push(self.emit_const_load(c, 32)?);
                    }
                    self.set_def(&intr.def, NirVal::Scalars(out));
                }
            }

            nir_intrinsic_load_subgroup_invocation => {
                let dst = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(Dst::Ssa(dst), Op::GetFiberId));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }

            nir_intrinsic_load_const_ir3 => {
                let off_src = intr.get_src(0);
                let Some(off_u) = off_src.as_uint() else {
                    return Err("dynamic load_const_ir3 not yet implemented".to_string());
                };
                let base = intr.base() as u16;
                let bits = intr.def.bit_size;
                let n = intr.def.num_components as usize;
                if bits == 64 && n == 1 {
                    let lo = self.emit_const_load(base + off_u as u16, 32)?;
                    let hi = self.emit_const_load(base + off_u as u16 + 1, 32)?;
                    self.set_def(&intr.def, NirVal::U64(lo, hi));
                } else {
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        out.push(self.emit_const_load(base + off_u as u16 + i as u16, bits)?);
                    }
                    self.set_def(&intr.def, NirVal::Scalars(out));
                }
            }

            nir_intrinsic_load_push_constant => {
                let off_src = intr.get_src(0);
                let Some(byte_off) = off_src.as_uint() else {
                    return Err("dynamic load_push_constant not yet implemented".to_string());
                };
                let pc_base = if self.options.push_consts_type
                    == ir_next_bindings::IR3_PUSH_CONSTS_SHARED_PREAMBLE
                    && !self.variant.const_state.is_null()
                {
                    (unsafe {
                        (*self.variant.const_state).allocs.consts
                            [ir_next_bindings::IR3_CONST_ALLOC_PUSH_CONSTS as usize]
                            .offset_vec4
                    } * 4) as u16
                } else {
                    self.options.push_consts_base as u16
                };
                let base_bytes = intr.base() as u32 + byte_off as u32;
                if (base_bytes & 3) != 0 {
                    return Err("unaligned push constant offset".to_string());
                }
                let start_dw = pc_base + (base_bytes >> 2) as u16;
                let bits = intr.def.bit_size;
                let n = intr.def.num_components as usize;
                if bits == 64 && n == 1 {
                    let lo = self.emit_const_load(start_dw, 32)?;
                    let hi = self.emit_const_load(start_dw + 1, 32)?;
                    self.set_def(&intr.def, NirVal::U64(lo, hi));
                } else {
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        out.push(self.emit_const_load(start_dw + i as u16, bits)?);
                    }
                    self.set_def(&intr.def, NirVal::Scalars(out));
                }
            }

            nir_intrinsic_bindless_resource_ir3 => {
                let desc_set = intr.get_const_index(NIR_INTRINSIC_DESC_SET) as u8;
                let idx_src = intr.get_src(0);
                let idx = if let Some(u) = idx_src.as_uint() {
                    if u < 256 {
                        Src::ImmU(u as u32)
                    } else {
                        Src::Ssa(self.get_def(idx_src.as_def())?.comp(0)?)
                    }
                } else {
                    Src::Ssa(self.get_def(idx_src.as_def())?.comp(0)?)
                };
                self.set_def(
                    &intr.def,
                    NirVal::Bindless(BindlessDesc {
                        base: desc_set,
                        idx,
                        uniform: true,
                    }),
                );
            }

            nir_intrinsic_load_ubo_vec4 => {
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                if bits != 32 || n > 4 {
                    return Err(format!("load_ubo_vec4 bits={bits} n={n} not yet implemented"));
                }
                let comp_off = intr.component() as u8;
                let off_src = intr.get_src(1);
                let offset = if let Some(v4) = off_src.as_uint() {
                    if v4 < 256 {
                        Src::ImmU(v4 as u32)
                    } else {
                        Src::Ssa(self.get_def(off_src.as_def())?.comp(0)?)
                    }
                } else {
                    Src::Ssa(self.get_def(off_src.as_def())?.comp(0)?)
                };
                self.shader.bindless_ubo = true;
                let dst_vec = self.shader.new_ssa(RegFile::Full, n);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    n,
                    Op::Ldc {
                        bindless: true,
                        base: desc.base,
                        comp_offset: comp_off,
                        comps: n,
                        ubo: desc.idx,
                        ubo_uniform: desc.uniform,
                        offset,
                    },
                ));
                let splits = self.emit_splits(dst_vec, RegFile::Full, n);
                self.set_def(&intr.def, NirVal::Scalars(splits));
            }

            nir_intrinsic_load_ubo => {
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                if bits != 32 || n > 4 {
                    return Err(format!("load_ubo bits={bits} n={n} not yet implemented"));
                }
                let off_src = intr.get_src(1);
                let (vec4_off, comp_off) = if let Some(b) = off_src.as_uint() {
                    let v4 = b >> 4;
                    let c = ((b >> 2) & 3) as u8;
                    if (b & 3) != 0 || (c + n) > 4 {
                        return Err("straddling load_ubo should be lowered by nir_lower_ubo_vec4".to_string());
                    }
                    if v4 < 256 {
                        (Src::ImmU(v4 as u32), c)
                    } else {
                        (Src::Ssa(self.emit_imm_u32(v4 as u32)), c)
                    }
                } else {
                    return Err("dynamic load_ubo should be lowered by nir_lower_ubo_vec4".to_string());
                };
                self.shader.bindless_ubo = true;
                let dst_vec = self.shader.new_ssa(RegFile::Full, n);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    n,
                    Op::Ldc {
                        bindless: true,
                        base: desc.base,
                        comp_offset: comp_off,
                        comps: n,
                        ubo: desc.idx,
                        ubo_uniform: desc.uniform,
                        offset: vec4_off,
                    },
                ));
                let splits = self.emit_splits(dst_vec, RegFile::Full, n);
                self.set_def(&intr.def, NirVal::Scalars(splits));
            }

            nir_intrinsic_load_ssbo => {
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                if (bits != 32 && bits != 16) || n > 4 {
                    return Err(format!("load_ssbo bits={bits} n={n} not yet implemented"));
                }
                let target_shift = if bits == 32 { 2i32 } else { 1i32 };
                let cur_shift = intr.get_const_index(NIR_INTRINSIC_OFFSET_SHIFT) as i32;
                let elem_off = self.lower_scaled_elem_offset(intr.get_src(1), target_shift, cur_shift)?;
                let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                let ty = if bits == 32 { HwType::U32 } else { HwType::U16 };
                self.shader.has_ssbo = true;
                self.shader.bindless_ibo = true;

                let dst_vec = self.shader.new_ssa(file, n);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    n,
                    Op::LdibB {
                        ty,
                        base: desc.base,
                        typed: false,
                        dim: 1,
                        comps: n,
                        uav: desc.idx,
                        uav_uniform: desc.uniform,
                        coord: Src::Ssa(elem_off),
                        imm_offset: 0,
                    },
                ));
                let splits = self.emit_splits(dst_vec, file, n);
                self.set_def(&intr.def, NirVal::Scalars(splits));
            }

            nir_intrinsic_store_ssbo => {
                let val_def = intr.get_src(0).as_def();
                let bits = val_def.bit_size;
                let wrmask = intr.write_mask();
                let n = val_def.num_components;
                if (bits != 32 && bits != 16) || n > 4 || wrmask == 0 {
                    return Err(format!("store_ssbo bits={bits} n={n} mask={wrmask:#x}"));
                }
                let desc = self.resolve_bindless(intr.get_src(1), intr.access())?;
                let target_shift = if bits == 32 { 2i32 } else { 1i32 };
                let cur_shift = intr.get_const_index(NIR_INTRINSIC_OFFSET_SHIFT) as i32;
                let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                let ty = if bits == 32 { HwType::U32 } else { HwType::U16 };
                self.shader.has_ssbo = true;
                self.shader.bindless_ibo = true;

                let base_elem = self.lower_scaled_elem_offset(intr.get_src(2), target_shift, cur_shift)?;
                let vals: Vec<SsaId> = {
                    let nv = self.get_def(val_def)?;
                    let mut v = Vec::with_capacity(n as usize);
                    for i in 0..(n as usize) {
                        v.push(nv.comp(i)?);
                    }
                    v
                };

                // Fast path: contiguous mask starting at bit 0 (e.g. 0x1, 0x3, 0x7, 0xf).
                let full_mask = (1u32 << n) - 1;
                if wrmask == full_mask {
                    let data_vec = self.emit_collect(vals, file, ty);
                    self.emit(Instr::new(
                        Dst::None,
                        Op::StibB {
                            ty,
                            base: desc.base,
                            typed: false,
                            dim: 1,
                            comps: n,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(base_elem),
                            data: Src::Ssa(data_vec),
                            imm_offset: 0,
                        },
                    ));
                } else {
                    for c in 0..(n as usize) {
                        if (wrmask & (1u32 << c)) == 0 {
                            continue;
                        }
                        let coord = if c == 0 {
                            base_elem
                        } else {
                            self.emit_cat2(
                                Cat2Op::AddU,
                                true,
                                RegFile::Full,
                                HwCond::Lt,
                                Src::Ssa(base_elem),
                                SrcMod::None,
                                Src::ImmI(c as i32),
                                SrcMod::None,
                            )
                        };
                        self.emit(Instr::new(
                            Dst::None,
                            Op::StibB {
                                ty,
                                base: desc.base,
                                typed: false,
                                dim: 1,
                                comps: 1,
                                uav: desc.idx,
                                uav_uniform: desc.uniform,
                                coord: Src::Ssa(coord),
                                data: Src::Ssa(vals[c]),
                                imm_offset: 0,
                            },
                        ));
                    }
                }
            }

            nir_intrinsic_load_global => {
                let (alo, ahi) = self.get_def(intr.get_src(0).as_def())?.as_u64()?;
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                if (bits != 32 && bits != 16) || n > 4 {
                    return Err(format!("load_global bits={bits} n={n}"));
                }
                let addr_vec = self.emit_collect(vec![alo, ahi], RegFile::Full, HwType::U32);
                let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                let ty = if bits == 32 { HwType::U32 } else { HwType::U16 };
                let dst_vec = self.shader.new_ssa(file, n);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    n,
                    Op::Ldg {
                        ty,
                        size: n,
                        addr: Src::Ssa(addr_vec),
                        offset: 0,
                    },
                ));
                let splits = self.emit_splits(dst_vec, file, n);
                self.set_def(&intr.def, NirVal::Scalars(splits));
            }

            nir_intrinsic_store_global => {
                let val_def = intr.get_src(0).as_def();
                let bits = val_def.bit_size;
                let n = val_def.num_components;
                let wrmask = intr.write_mask();
                if (bits != 32 && bits != 16) || n > 4 || wrmask != ((1u32 << n) - 1) {
                    return Err(format!("store_global bits={bits} n={n} mask={wrmask:#x}"));
                }
                let (alo, ahi) = self.get_def(intr.get_src(1).as_def())?.as_u64()?;
                let vals: Vec<SsaId> = {
                    let nv = self.get_def(val_def)?;
                    let mut v = Vec::with_capacity(n as usize);
                    for i in 0..(n as usize) {
                        v.push(nv.comp(i)?);
                    }
                    v
                };
                let addr_vec = self.emit_collect(vec![alo, ahi], RegFile::Full, HwType::U32);
                let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                let ty = if bits == 32 { HwType::U32 } else { HwType::U16 };
                let data_vec = self.emit_collect(vals, file, ty);
                self.emit(Instr::new(
                    Dst::None,
                    Op::Stg {
                        ty,
                        size: n,
                        addr: Src::Ssa(addr_vec),
                        data: Src::Ssa(data_vec),
                        offset: 0,
                    },
                ));
            }

            nir_intrinsic_load_shared => {
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                if (bits != 32 && bits != 16) || n > 4 {
                    return Err(format!("load_shared bits={bits} n={n}"));
                }
                let addr = self.get_def(intr.get_src(0).as_def())?.comp(0)?;
                let base_off = intr.base();
                let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                let ty = if bits == 32 { HwType::U32 } else { HwType::U16 };
                let dst_vec = self.shader.new_ssa(file, n);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    n,
                    Op::Ldl {
                        ty,
                        size: n,
                        addr: Src::Ssa(addr),
                        offset: base_off,
                    },
                ));
                let splits = self.emit_splits(dst_vec, file, n);
                self.set_def(&intr.def, NirVal::Scalars(splits));
            }

            nir_intrinsic_store_shared => {
                let val_def = intr.get_src(0).as_def();
                let bits = val_def.bit_size;
                let n = val_def.num_components;
                let wrmask = intr.write_mask();
                if (bits != 32 && bits != 16) || n > 4 || wrmask != ((1u32 << n) - 1) {
                    return Err(format!("store_shared bits={bits} n={n} mask={wrmask:#x}"));
                }
                let addr = self.get_def(intr.get_src(1).as_def())?.comp(0)?;
                let base_off = intr.base();
                let vals: Vec<SsaId> = {
                    let nv = self.get_def(val_def)?;
                    let mut v = Vec::with_capacity(n as usize);
                    for i in 0..(n as usize) {
                        v.push(nv.comp(i)?);
                    }
                    v
                };
                let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                let ty = if bits == 32 { HwType::U32 } else { HwType::U16 };
                let data_vec = self.emit_collect(vals, file, ty);
                self.emit(Instr::new(
                    Dst::None,
                    Op::Stl {
                        ty,
                        size: n,
                        addr: Src::Ssa(addr),
                        data: Src::Ssa(data_vec),
                        offset: base_off,
                    },
                ));
            }

            nir_intrinsic_shuffle_xor | nir_intrinsic_shuffle_up | nir_intrinsic_shuffle_down => {
                let bits = intr.def.bit_size;
                if (bits != 32 && bits != 16) || intr.def.num_components != 1 {
                    return Err(format!("shfl bits={bits} comps={}", intr.def.num_components));
                }
                let src = self.get_def(intr.get_src(0).as_def())?.comp(0)?;
                let lane_src = intr.get_src(1);
                let lane = if let Some(u) = lane_src.as_uint() {
                    if u < 256 {
                        Src::ImmU(u as u32)
                    } else {
                        Src::Ssa(self.get_def(lane_src.as_def())?.comp(0)?)
                    }
                } else {
                    Src::Ssa(self.get_def(lane_src.as_def())?.comp(0)?)
                };
                let mode = match intr.intrinsic {
                    nir_intrinsic_shuffle_xor => ShflMode::Xor,
                    nir_intrinsic_shuffle_up => ShflMode::Up,
                    nir_intrinsic_shuffle_down => ShflMode::Down,
                    _ => unreachable!(),
                };
                let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                let ty = if bits == 32 { HwType::U32 } else { HwType::U16 };
                let dst = self.shader.new_ssa(file, 1);
                self.emit(Instr::new(
                    Dst::Ssa(dst),
                    Op::Shfl {
                        mode,
                        ty,
                        src: Src::Ssa(src),
                        lane,
                    },
                ));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }

            nir_intrinsic_barrier => {
                let exec_scope = intr.execution_scope();
                let mem_modes = intr.memory_modes();
                let semantics = intr.memory_semantics() & (NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE);
                let mem_any = (mem_modes
                    & (nir_var_mem_shared | nir_var_mem_ssbo | nir_var_mem_global | nir_var_image))
                    != 0;
                if mem_any && semantics != 0 {
                    let g = (mem_modes & (nir_var_mem_ssbo | nir_var_mem_global | nir_var_image)) != 0;
                    let l = (mem_modes & (nir_var_mem_ssbo | nir_var_image)) != 0;
                    self.emit(Instr::new(
                        Dst::None,
                        Op::Fence {
                            g,
                            l,
                            r: true,
                            w: true,
                        },
                    ));
                }
                if exec_scope >= SCOPE_WORKGROUP {
                    self.shader.has_barrier = true;
                    self.emit(Instr::new(
                        Dst::None,
                        Op::Bar {
                            g: true,
                            l: false,
                            r: false,
                            w: false,
                        },
                    ));
                }
            }

            nir_intrinsic_get_ssbo_size => {
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                self.shader.has_ssbo = true;
                self.shader.bindless_ibo = true;
                // Hardware `resinfo.b` ALWAYS writes 3 consecutive GPRs (x, y, z)
                // even for 1D buffers, and returns size in descriptor elements
                // (2-byte units if `storage_16bit`, else 4-byte units).
                let dst_vec = self.shader.new_ssa(RegFile::Full, 3);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    3,
                    Op::ResinfoB {
                        ty: HwType::U32,
                        base: desc.base,
                        typed: false,
                        dim: 1,
                        comps: 1,
                        uav: desc.idx,
                        uav_uniform: desc.uniform,
                    },
                ));
                let raw_size = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(
                    Dst::Ssa(raw_size),
                    Op::Split {
                        src: Src::Ssa(dst_vec),
                        comp: 0,
                    },
                ));
                let shift = if self.compiler.options.storage_16bit { 1 } else { 2 };
                let bytes = self.emit_cat2(
                    Cat2Op::ShlB,
                    true,
                    RegFile::Full,
                    HwCond::Lt,
                    Src::Ssa(raw_size),
                    SrcMod::None,
                    Src::ImmI(shift),
                    SrcMod::None,
                );
                self.set_def(&intr.def, NirVal::Scalars(vec![bytes]));
            }

            _ => {
                return Err(format!("unsupported intrinsic '{}'", intr.info().name()));
            }
        }
        Ok(())
    }

    fn lower_block(&mut self, nb: &nir_block) -> Result<(), String> {
        let bid = self.block_for(nb)?;
        self.cur_block = bid;

        for instr in nb.iter_instr_list() {
            if let Some(lc) = instr.as_load_const() {
                let bits = lc.def.bit_size;
                let comps = lc.def.num_components as usize;
                let vals = lc.values();
                if bits == 64 && comps == 1 {
                    let v64 = unsafe { vals[0].u64_ };
                    let lo = self.emit_imm_u32(v64 as u32);
                    let hi = self.emit_imm_u32((v64 >> 32) as u32);
                    self.set_def(&lc.def, NirVal::U64(lo, hi));
                } else {
                    let mut out = Vec::with_capacity(comps);
                    for c in 0..comps {
                        let ssa = match bits {
                            1 => self.emit_imm_u32(u32::from(unsafe { vals[c].b })),
                            16 => self.emit_imm_u16(unsafe { vals[c].u16_ }),
                            32 => self.emit_imm_u32(unsafe { vals[c].u32_ }),
                            other => return Err(format!("unsupported load_const bits {other}")),
                        };
                        out.push(ssa);
                    }
                    self.set_def(&lc.def, NirVal::Scalars(out));
                }
            } else if let Some(u) = instr.as_undef() {
                let bits = u.def.bit_size;
                let comps = u.def.num_components as usize;
                if bits == 64 && comps == 1 {
                    let lo = self.emit_imm_u32(0);
                    let hi = self.emit_imm_u32(0);
                    self.set_def(&u.def, NirVal::U64(lo, hi));
                } else {
                    let mut out = Vec::with_capacity(comps);
                    for _ in 0..comps {
                        let ssa = if bits == 16 {
                            self.emit_imm_u16(0)
                        } else {
                            self.emit_imm_u32(0)
                        };
                        out.push(ssa);
                    }
                    self.set_def(&u.def, NirVal::Scalars(out));
                }
            } else if let Some(phi) = instr.as_phi() {
                let bits = phi.def.bit_size;
                let comps = phi.def.num_components as usize;
                if bits == 64 || comps != 1 {
                    return Err(format!("unsupported phi bits={bits} comps={comps}"));
                }
                let file = Self::reg_file_for_bits(bits)?;
                let dst = self.shader.new_ssa(file, 1);
                let instr_idx = self.shader.blocks[bid.0 as usize].instrs.len();
                self.emit(Instr::new(Dst::Ssa(dst), Op::Phi(Vec::new())));
                let mut srcs_raw = Vec::new();
                for ps in phi.iter_srcs() {
                    let pred_ptr = ps.pred() as *const nir_block as usize;
                    let def_ptr = ps.src.as_def() as *const nir_def as usize;
                    srcs_raw.push((pred_ptr, def_ptr, 0usize));
                }
                self.pending_phis.push((bid, instr_idx, srcs_raw));
                self.set_def(&phi.def, NirVal::Scalars(vec![dst]));
            } else if let Some(alu) = instr.as_alu() {
                self.lower_alu(alu)?;
            } else if let Some(intr) = instr.as_intrinsic() {
                self.lower_intrinsic(intr)?;
            } else if let Some(jmp) = instr.as_jump() {
                match jmp.type_ {
                    nir_jump_break => {
                        let lctx = self.loop_stack.last().ok_or("break outside loop")?;
                        let after = lctx.after;
                        self.emit(Instr::new(Dst::None, Op::Jump { target: after }));
                        self.shader.add_edge(bid, after);
                    }
                    nir_jump_continue => {
                        let lctx = self.loop_stack.last().ok_or("continue outside loop")?;
                        let header = lctx.header;
                        self.emit(Instr::new(Dst::None, Op::Jump { target: header }));
                        self.shader.add_edge(bid, header);
                    }
                    nir_jump_return => {
                        self.emit(Instr::new(Dst::None, Op::End));
                    }
                    _ => return Err("unsupported nir_jump type".to_string()),
                }
            } else {
                return Err(format!("unsupported nir_instr type {}", instr.type_));
            }
        }
        Ok(())
    }

    fn block_is_terminated(&self, bid: BlockId) -> bool {
        matches!(
            self.shader.blocks[bid.0 as usize].instrs.last().map(|i| &i.op),
            Some(Op::Jump { .. } | Op::Br { .. } | Op::End)
        )
    }

    fn lower_cf_list(
        &mut self,
        iter: impl Iterator<Item = &'a nir_cf_node>,
        fallthrough: Option<BlockId>,
    ) -> Result<Option<BlockId>, String> {
        let nodes: Vec<&nir_cf_node> = iter.collect();
        let mut last_open: Option<BlockId> = None;

        for (idx, node) in nodes.iter().enumerate() {
            let next_target = if idx + 1 < nodes.len() {
                match nodes[idx + 1].as_block() {
                    Some(nb) => Some(self.block_for(nb)?),
                    None => fallthrough,
                }
            } else {
                fallthrough
            };

            if let Some(nb) = node.as_block() {
                let bid = self.block_for(nb)?;
                if let Some(prev) = last_open {
                    if !self.block_is_terminated(prev) {
                        self.emit_in(prev, Instr::new(Dst::None, Op::Jump { target: bid }));
                        self.shader.add_edge(prev, bid);
                    }
                }
                self.lower_block(nb)?;
                last_open = if self.block_is_terminated(bid) {
                    None
                } else {
                    Some(bid)
                };
            } else if let Some(nif) = node.as_if() {
                let pred_bid = last_open.ok_or("nir_if without preceding block")?;
                let cond_ssa = self.get_def(nif.condition.as_def())?.comp(0)?;
                let then_start = self.block_for(nif.first_then_block())?;
                let else_start = self.block_for(nif.first_else_block())?;
                let after_bid = self.block_for(nif.following_block())?;

                self.cur_block = pred_bid;
                let pred_reg = self.emit_cat2(
                    Cat2Op::CmpSS,
                    true,
                    RegFile::Pred,
                    HwCond::Ne,
                    Src::Ssa(cond_ssa),
                    SrcMod::None,
                    Src::ImmI(0),
                    SrcMod::None,
                );
                // If `!pred`, branch to else_start; otherwise fall through to then_start.
                self.emit(Instr::new(
                    Dst::None,
                    Op::Br {
                        pred: Src::Ssa(pred_reg),
                        inv: true,
                        target: else_start,
                    },
                ));
                self.shader.add_edge(pred_bid, then_start);
                self.shader.add_edge(pred_bid, else_start);

                // Emit then-branch.
                if let Some(then_end) = self.lower_cf_list(nif.iter_then_list(), Some(after_bid))? {
                    if !self.block_is_terminated(then_end) {
                        self.emit_in(then_end, Instr::new(Dst::None, Op::Jump { target: after_bid }));
                        self.shader.add_edge(then_end, after_bid);
                    }
                }
                // Emit else-branch.
                if let Some(else_end) = self.lower_cf_list(nif.iter_else_list(), Some(after_bid))? {
                    if !self.block_is_terminated(else_end) {
                        self.emit_in(else_end, Instr::new(Dst::None, Op::Jump { target: after_bid }));
                        self.shader.add_edge(else_end, after_bid);
                    }
                }
                last_open = None;
            } else if let Some(nloop) = node.as_loop() {
                let header = self.block_for(nloop.first_block())?;
                let after = self.block_for(nloop.following_block())?;
                if let Some(prev) = last_open {
                    if !self.block_is_terminated(prev) {
                        self.emit_in(prev, Instr::new(Dst::None, Op::Jump { target: header }));
                        self.shader.add_edge(prev, header);
                    }
                }
                self.loop_stack.push(LoopCtx { header, after });
                if let Some(body_end) = self.lower_cf_list(nloop.iter_body(), Some(header))? {
                    if !self.block_is_terminated(body_end) {
                        self.emit_in(body_end, Instr::new(Dst::None, Op::Jump { target: header }));
                        self.shader.add_edge(body_end, header);
                    }
                }
                self.loop_stack.pop();
                last_open = None;
            } else {
                let _ = next_target;
                return Err("unknown nir_cf_node type".to_string());
            }
        }

        Ok(last_open)
    }

    fn resolve_pending_phis(&mut self) -> Result<(), String> {
        let pending = std::mem::take(&mut self.pending_phis);
        for (bid, instr_idx, raw_srcs) in pending {
            let mut resolved = Vec::with_capacity(raw_srcs.len());
            for (pred_ptr, def_ptr, comp) in raw_srcs {
                let pred_bid = *self
                    .blocks
                    .get(&pred_ptr)
                    .ok_or("missing phi predecessor block")?;
                let val = self
                    .defs
                    .get(&def_ptr)
                    .ok_or("missing phi source nir_def")?;
                let ssa = val.comp(comp)?;
                resolved.push((pred_bid, Src::Ssa(ssa)));
            }
            self.shader.blocks[bid.0 as usize].instrs[instr_idx].op = Op::Phi(resolved);
        }
        Ok(())
    }
}

pub fn lower_cs(
    compiler: &ir3_compiler,
    nir: &nir_shader,
    variant: &mut ir3_shader_variant,
    options: &ir3_shader_options,
    gpu_gen: u32,
    name: String,
) -> Result<Shader, String> {
    let entry = nir.get_entrypoint().ok_or("no NIR entrypoint")?;

    let mut shader = Shader::new(gpu_gen, name);
    let mut blocks_map = HashMap::new();
    let mut first_bid = None;
    for nb in entry.iter_blocks() {
        let bid = shader.new_block();
        if first_bid.is_none() {
            first_bid = Some(bid);
        }
        blocks_map.insert(nb as *const nir_block as usize, bid);
    }
    let entry_block = first_bid.ok_or("empty NIR function")?;

    let mut ctx = LowerCtx {
        shader,
        compiler,
        variant,
        options,
        dp_base_dwords: None,
        defs: HashMap::with_capacity(256),
        blocks: blocks_map,
        pending_phis: Vec::new(),
        cur_block: entry_block,
        loop_stack: Vec::new(),
        local_id_ssa: None,
        wg_id_ssa: None,
        entry_block,
    };

    if let Some(last) = ctx.lower_cf_list(entry.iter_body(), None)? {
        if !ctx.block_is_terminated(last) {
            ctx.emit_in(last, Instr::new(Dst::None, Op::End));
        }
    }

    ctx.resolve_pending_phis()?;
    Ok(ctx.shader)
}
