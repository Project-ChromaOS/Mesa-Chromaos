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
    irn_const_state_driver_params_ubo, irn_format_num_components, irn_variant_const_state,
};

use crate::ir::{
    AtomicOp, AtomicType, BlockId, Cat2Op, Cat3Op, Cat4Op, Cat5Desc, Cat5Op, Dst, Instr, Op,
    QuadMode, Reg, RegFile, Shader, ShaderInputDesc, ShaderOutputDesc, ShflMode, Src, SrcMod,
    SsaId,
};
use crate::isa::{HwCond, HwType};

/// Bindless descriptor info tracked from `nir_intrinsic_bindless_resource_ir3`.
#[derive(Copy, Clone, Debug)]
struct BindlessDesc {
    base: u8,
    idx: Src, // ImmU(u32) or Ssa(SsaId)
    uniform: bool,
    can_speculate: bool,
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
    stage: mesa_shader_stage,
    binning_pass: bool,
    rtz_f16: bool,
    rtz_f32: bool,
    dp_base_dwords: Option<u16>,

    /// Map `nir_def` raw pointer -> lowered `NirVal`.
    defs: HashMap<usize, NirVal>,
    /// Map `nir_block` raw pointer -> `BlockId`.
    blocks: HashMap<usize, BlockId>,
    /// Deferred phi fixups: `(phi_block, instr_idx, vec_of_(nir_pred_ptr, nir_src_def_ptr, comp))`.
    pending_phis: Vec<(BlockId, usize, Vec<(usize, usize, usize)>)>,

    cur_block: BlockId,
    loop_stack: Vec<LoopCtx>,

    // Lazily allocated entry-block sysvals (Compute).
    local_id_ssa: Option<[SsaId; 3]>,
    wg_id_ssa: Option<[SsaId; 3]>,
    entry_block: BlockId,

    // Graphics (VS / FS) input/sysval/output tracking.
    next_input_full_reg: u16,
    vs_inputs: HashMap<u8, (SsaId, u8)>, // slot -> (vec_ssa, comps)
    scalar_sysvals: HashMap<u8, SsaId>,  // gl_system_value -> scalar SsaId
    fs_bary_sysvals: HashMap<u8, SsaId>, // gl_system_value -> 2-comp vec SsaId
    bary_def_vec: HashMap<usize, SsaId>, // nir_def ptr of load_barycentric_* -> 2-comp vec SsaId
    fs_varyings: HashMap<(u8, bool), (u8, u8)>, // (slot, is_flat) -> (inloc, compmask)
    fs_frag_coord: Option<[SsaId; 4]>,
    fs_front_face: Option<SsaId>,
    output_files: HashMap<(u8, u8), RegFile>,          // (slot, view) -> file
    output_written_mask: HashMap<(u8, u8), u8>,        // (slot, view) -> component bitmask
    output_defs: HashMap<(u8, u8, usize, BlockId), SsaId>, // (slot, view, comp, block) -> SsaId
}

impl<'a> LowerCtx<'a> {
    fn mark_memory_write(&mut self) {
        self.shader.writes_memory = true;
        if self.stage == MESA_SHADER_FRAGMENT && !self.shader.early_fragment_tests {
            self.shader.no_earlyz = true;
        }
    }

    #[inline(always)]
    fn fs_varying_comp_inloc(base_inloc: u8, mask: u8, comp: u8) -> u16 {
        let lower_bits = mask & ((1u8 << comp) - 1);
        (base_inloc + lower_bits.count_ones() as u8) as u16
    }

    /// Add an unsigned 32-bit offset (`add_lo`, zero-extended) to 64-bit `(alo, ahi)`.
    fn emit_add_u64_u32(&mut self, alo: SsaId, ahi: SsaId, add_lo: SsaId) -> (SsaId, SsaId) {
        let sum_lo = self.emit_cat2(
            Cat2Op::AddU,
            true,
            RegFile::Full,
            HwCond::Lt,
            Src::Ssa(alo),
            SrcMod::None,
            Src::Ssa(add_lo),
            SrcMod::None,
        );
        let carry = self.emit_cat2(
            Cat2Op::CmpSU,
            true,
            RegFile::Full,
            HwCond::Lt,
            Src::Ssa(sum_lo),
            SrcMod::None,
            Src::Ssa(alo),
            SrcMod::None,
        );
        let sum_hi = self.emit_cat2(
            Cat2Op::AddU,
            true,
            RegFile::Full,
            HwCond::Lt,
            Src::Ssa(ahi),
            SrcMod::None,
            Src::Ssa(carry),
            SrcMod::None,
        );
        (sum_lo, sum_hi)
    }

    /// Add a constant unsigned 64-bit byte offset to 64-bit `(alo, ahi)`.
    fn emit_add_u64_u64(&mut self, alo: SsaId, ahi: SsaId, add: u64) -> (SsaId, SsaId) {
        if add == 0 {
            return (alo, ahi);
        }
        let off_lo = self.emit_imm_u32(add as u32);
        let (sum_lo, hi1) = self.emit_add_u64_u32(alo, ahi, off_lo);
        let hi_part = (add >> 32) as u32;
        if hi_part == 0 {
            (sum_lo, hi1)
        } else {
            let off_hi = self.emit_imm_u32(hi_part);
            let sum_hi = self.emit_cat2(
                Cat2Op::AddU,
                true,
                RegFile::Full,
                HwCond::Lt,
                Src::Ssa(hi1),
                SrcMod::None,
                Src::Ssa(off_hi),
                SrcMod::None,
            );
            (sum_lo, sum_hi)
        }
    }

    /// Lower `load_global*_offset` / `store_global_offset` addressing (matching `ir3_ldg_stg.h`):
    /// includes `intr.base()` with `offset_shift`, zero-extends dynamic 32-bit offsets,
    /// and folds offsets exceeding 13-bit signed `Ldg`/`Stg` range (incl. `max_delta`).
    fn resolve_global_offset(
        &mut self,
        intr: &nir_intrinsic_instr,
        off_src_idx: usize,
        alo: SsaId,
        ahi: SsaId,
        max_delta: i32,
    ) -> Result<(SsaId, SsaId, i32), String> {
        let has_base_shift = matches!(
            intr.intrinsic,
            nir_intrinsic_load_global_offset | nir_intrinsic_store_global_offset
        );
        let base_u = if has_base_shift { intr.base() as u32 } else { 0 };
        let shift = if has_base_shift { intr.offset_shift() } else { 0 };
        let off_src = intr.get_src(off_src_idx);
        if let Some(off_u) = off_src.as_uint() {
            let full_bytes: u64 = (base_u.wrapping_add(off_u as u32) as u64) << shift;
            if full_bytes + (max_delta as u64) <= 4095 {
                Ok((alo, ahi, full_bytes as i32))
            } else {
                let (nlo, nhi) = self.emit_add_u64_u64(alo, ahi, full_bytes);
                Ok((nlo, nhi, 0))
            }
        } else {
            let mut dyn_off = self.get_def(off_src.as_def())?.comp(0)?;
            if shift > 0 {
                dyn_off = self.emit_cat2(
                    Cat2Op::ShlB,
                    true,
                    RegFile::Full,
                    HwCond::Lt,
                    Src::Ssa(dyn_off),
                    SrcMod::None,
                    Src::ImmI(shift as i32),
                    SrcMod::None,
                );
            }
            let (mut nlo, mut nhi) = self.emit_add_u64_u32(alo, ahi, dyn_off);
            let base_bytes: u64 = (base_u as u64) << shift;
            if base_bytes + (max_delta as u64) <= 4095 {
                Ok((nlo, nhi, base_bytes as i32))
            } else {
                (nlo, nhi) = self.emit_add_u64_u64(nlo, nhi, base_bytes);
                Ok((nlo, nhi, 0))
            }
        }
    }

    fn emit_zero_in_block(&mut self, blk: BlockId, file: RegFile) -> SsaId {
        let dst = self.shader.new_ssa(file, 1);
        let ins = if file.is_half() {
            Instr::new(
                Dst::Ssa(dst),
                Op::Mov {
                    src_ty: HwType::U16,
                    dst_ty: HwType::U16,
                    src: Src::ImmU(0),
                    round: 0,
                },
            )
        } else {
            Instr::new(
                Dst::Ssa(dst),
                Op::Mov {
                    src_ty: HwType::U32,
                    dst_ty: HwType::U32,
                    src: Src::ImmU(0),
                    round: 0,
                },
            )
        };
        let instrs = &mut self.shader.blocks[blk.0 as usize].instrs;
        let insert_pos = instrs
            .iter()
            .position(|i| !matches!(i.op, Op::Phi(_) | Op::Input { .. }))
            .unwrap_or(instrs.len());
        instrs.insert(insert_pos, ins);
        dst
    }

    fn read_output_at(
        &mut self,
        slot: u8,
        view: u8,
        comp: usize,
        blk: BlockId,
        file: RegFile,
    ) -> SsaId {
        if let Some(&ssa) = self.output_defs.get(&(slot, view, comp, blk)) {
            return ssa;
        }
        let preds = self.shader.blocks[blk.0 as usize].preds.clone();
        if preds.is_empty() {
            let z = self.emit_zero_in_block(blk, file);
            self.output_defs.insert((slot, view, comp, blk), z);
            return z;
        }
        if preds.len() == 1 {
            let v = self.read_output_at(slot, view, comp, preds[0], file);
            self.output_defs.insert((slot, view, comp, blk), v);
            return v;
        }
        // Multiple predecessors: insert cycle-safe Phi (Braun et al. SSA construction).
        let phi_ssa = self.shader.new_ssa(file, 1);
        self.output_defs.insert((slot, view, comp, blk), phi_ssa);
        let mut incoming: Vec<(BlockId, Src)> = Vec::with_capacity(preds.len());
        let mut unique: Option<SsaId> = None;
        let mut is_trivial = true;
        let mut self_ref = false;
        for p in preds {
            let v = self.read_output_at(slot, view, comp, p, file);
            incoming.push((p, Src::Ssa(v)));
            if v == phi_ssa {
                self_ref = true;
            } else {
                match unique {
                    None => unique = Some(v),
                    Some(u) if u == v => {}
                    Some(_) => is_trivial = false,
                }
            }
        }
        if is_trivial && !self_ref {
            if let Some(u) = unique {
                self.output_defs.insert((slot, view, comp, blk), u);
                return u;
            }
        }
        self.shader.blocks[blk.0 as usize]
            .instrs
            .insert(0, Instr::new(Dst::Ssa(phi_ssa), Op::Phi(incoming)));
        phi_ssa
    }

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
            8 | 16 => Ok(RegFile::Half),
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
        // Split via proper SSA `Op::Split` + `Op::Mov` to per-fiber Full GPRs so `vec_ssa`
        // stays live across the copies and cannot be clobbered by `SharedFull` RA!
        let regid = 48u16 * 4;
        let vec_ssa = self.shader.new_fixed_ssa(Reg::shared_full(regid), 3);
        self.shader.sysval_inputs.push((
            SYSTEM_VALUE_WORKGROUP_ID as u8,
            regid as u8,
            0x7,
        ));
        let sh_x = self.shader.new_ssa(RegFile::SharedFull, 1);
        let sh_y = self.shader.new_ssa(RegFile::SharedFull, 1);
        let sh_z = self.shader.new_ssa(RegFile::SharedFull, 1);
        let x = self.shader.new_ssa(RegFile::Full, 1);
        let y = self.shader.new_ssa(RegFile::Full, 1);
        let z = self.shader.new_ssa(RegFile::Full, 1);

        // Insert at entry block front (reverse order).
        self.emit_entry_front(Instr::new(
            Dst::Ssa(z),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::Ssa(sh_z),
                round: 0,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(y),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::Ssa(sh_y),
                round: 0,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(x),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::Ssa(sh_x),
                round: 0,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(sh_z),
            Op::Split {
                src: Src::Ssa(vec_ssa),
                comp: 2,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(sh_y),
            Op::Split {
                src: Src::Ssa(vec_ssa),
                comp: 1,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(sh_x),
            Op::Split {
                src: Src::Ssa(vec_ssa),
                comp: 0,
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

    fn map_atomic_op(op: nir_atomic_op) -> Result<(AtomicOp, bool), String> {
        match op {
            nir_atomic_op_iadd => Ok((AtomicOp::Add, false)),
            nir_atomic_op_imin => Ok((AtomicOp::Min, true)),
            nir_atomic_op_umin => Ok((AtomicOp::Min, false)),
            nir_atomic_op_imax => Ok((AtomicOp::Max, true)),
            nir_atomic_op_umax => Ok((AtomicOp::Max, false)),
            nir_atomic_op_iand => Ok((AtomicOp::And, false)),
            nir_atomic_op_ior => Ok((AtomicOp::Or, false)),
            nir_atomic_op_ixor => Ok((AtomicOp::Xor, false)),
            nir_atomic_op_xchg => Ok((AtomicOp::Xchg, false)),
            nir_atomic_op_cmpxchg => Ok((AtomicOp::Cmpxchg, false)),
            other => Err(format!("unsupported nir_atomic_op {other}")),
        }
    }

    fn image_coord_comps(dim: glsl_sampler_dim, is_array: bool) -> Result<u8, String> {
        let base: u8 = match dim {
            GLSL_SAMPLER_DIM_1D | GLSL_SAMPLER_DIM_BUF => 1,
            GLSL_SAMPLER_DIM_2D | GLSL_SAMPLER_DIM_RECT | GLSL_SAMPLER_DIM_MS
            | GLSL_SAMPLER_DIM_EXTERNAL | GLSL_SAMPLER_DIM_SUBPASS
            | GLSL_SAMPLER_DIM_SUBPASS_MS => 2,
            GLSL_SAMPLER_DIM_3D | GLSL_SAMPLER_DIM_CUBE => 3,
            other => return Err(format!("unsupported image_dim {other}")),
        };
        Ok(if is_array && dim != GLSL_SAMPLER_DIM_CUBE {
            base + 1
        } else {
            base
        })
    }

    fn hw_type_from_alu(ty: ALUType, bits: u8) -> Result<HwType, String> {
        let base = ty.base_type();
        if base == ALUType::FLOAT {
            match bits {
                16 => Ok(HwType::F16),
                32 => Ok(HwType::F32),
                _ => Err(format!("unsupported float image bits {bits}")),
            }
        } else if base == ALUType::INT {
            match bits {
                16 => Ok(HwType::S16),
                32 => Ok(HwType::S32),
                _ => Err(format!("unsupported int image bits {bits}")),
            }
        } else {
            match bits {
                16 => Ok(HwType::U16),
                32 => Ok(HwType::U32),
                _ => Err(format!("unsupported uint image bits {bits}")),
            }
        }
    }

    fn hw_type_from_nir_alu_type(ty: nir_alu_type) -> Result<HwType, String> {
        match ty {
            nir_type_float32 => Ok(HwType::F32),
            nir_type_float16 => Ok(HwType::F16),
            nir_type_int32 => Ok(HwType::S32),
            nir_type_int16 => Ok(HwType::S16),
            nir_type_uint32 | nir_type_bool32 => Ok(HwType::U32),
            nir_type_uint16 => Ok(HwType::U16),
            other => Err(format!("unsupported tex dest_type {other}")),
        }
    }

    fn format_num_comps(fmt: u32) -> u8 {
        unsafe { irn_format_num_components(fmt) }
    }

    fn scale_ssbo_offset(&mut self, offset_ssa: SsaId, offset_shift: u32, elem_shift: u32) -> SsaId {
        if elem_shift > offset_shift {
            self.emit_cat2(
                Cat2Op::ShrB,
                true,
                RegFile::Full,
                HwCond::Lt,
                Src::Ssa(offset_ssa),
                SrcMod::None,
                Src::ImmI((elem_shift - offset_shift) as i32),
                SrcMod::None,
            )
        } else if offset_shift > elem_shift {
            self.emit_cat2(
                Cat2Op::ShlB,
                true,
                RegFile::Full,
                HwCond::Lt,
                Src::Ssa(offset_ssa),
                SrcMod::None,
                Src::ImmI((offset_shift - elem_shift) as i32),
                SrcMod::None,
            )
        } else {
            offset_ssa
        }
    }

    fn resolve_cat5_desc(&mut self, tex: &nir_tex_instr) -> Result<Cat5Desc, String> {
        let mut tex_handle: Option<&nir_src> = None;
        let mut samp_handle: Option<&nir_src> = None;
        let mut has_dyn_offset = false;
        for ts in tex.srcs_as_slice() {
            match ts.src_type {
                nir_tex_src_texture_handle => tex_handle = Some(&ts.src),
                nir_tex_src_sampler_handle => samp_handle = Some(&ts.src),
                nir_tex_src_texture_offset | nir_tex_src_sampler_offset => has_dyn_offset = true,
                nir_tex_src_texture_2_handle | nir_tex_src_sampler_2_handle => {
                    return Err("QCOM dual-texture handle not yet supported".to_string());
                }
                _ => {}
            }
        }

        if tex_handle.is_none() && samp_handle.is_none() {
            if has_dyn_offset {
                return Err("bindful dynamic tex/sampler offset not yet supported".to_string());
            }
            let ti = tex.texture_index as u8;
            let si = tex.sampler_index as u8;
            self.shader.num_samp = self.shader.num_samp.max(ti as i32 + 1);
            return Ok(Cat5Desc::Bindful { tex: ti, samp: si });
        }

        let uniform = !tex.texture_non_uniform && !tex.sampler_non_uniform;
        let tex_desc = if let Some(th) = tex_handle {
            self.shader.bindless_tex = true;
            Some(self.resolve_bindless(th, 0)?)
        } else {
            None
        };
        let samp_desc = if let Some(sh) = samp_handle {
            self.shader.bindless_samp = true;
            Some(self.resolve_bindless(sh, 0)?)
        } else {
            None
        };

        let tex_base = tex_desc.map_or(0, |d| d.base);
        let samp_base = samp_desc.map_or(tex_base, |d| d.base);
        let tex_const = match tex_desc {
            Some(d) => match d.idx {
                Src::ImmU(u) => Some(u),
                _ => None,
            },
            None => Some(0),
        };
        let samp_const = match samp_desc {
            Some(d) => match d.idx {
                Src::ImmU(u) => Some(u),
                _ => None,
            },
            None => Some(0),
        };

        let same_base = tex_desc.is_none() || samp_desc.is_none() || tex_base == samp_base;
        if let (Some(ti), Some(si)) = (tex_const, samp_const) {
            if ti < 16 && si < 16 && same_base {
                return Ok(Cat5Desc::BindlessImm {
                    base: tex_base,
                    tex: ti as u8,
                    samp: si as u8,
                });
            }
            if ti < 256 && si < 256 {
                // Gen7+ A1 encoding: a1.x = (samp_idx << 3) | samp_base; src3 = tex_idx.
                return Ok(Cat5Desc::BindlessA1Imm {
                    base: tex_base,
                    a1_val: (si << 3) | (samp_base as u32),
                    tex: ti as u8,
                });
            }
        }

        // General indirect bindless: vec2(tex_idx, samp_idx) GPR, optional a1.x = samp_base.
        let tex_ssa = match tex_desc.map(|d| d.idx) {
            Some(Src::Ssa(id)) => id,
            Some(Src::ImmU(u)) => self.emit_imm_u32(u),
            _ => self.emit_imm_u32(0),
        };
        let samp_ssa = match samp_desc.map(|d| d.idx) {
            Some(Src::Ssa(id)) => id,
            Some(Src::ImmU(u)) => self.emit_imm_u32(u),
            _ => self.emit_imm_u32(0),
        };
        let vec = self.emit_collect(vec![tex_ssa, samp_ssa], RegFile::Full, HwType::U32);
        Ok(Cat5Desc::BindlessIndirect {
            base: tex_base,
            a1_val: if same_base { None } else { Some(samp_base as u32) },
            samp_tex: Src::Ssa(vec),
            uniform,
        })
    }

    fn lower_tex(&mut self, tex: &nir_tex_instr) -> Result<(), String> {
        if tex.is_sparse {
            return Err("sparse texture ops not yet supported".to_string());
        }

        let dst_ty = Self::hw_type_from_nir_alu_type(tex.dest_type)?;
        let dst_file = if dst_ty.is_half() {
            RegFile::Half
        } else {
            RegFile::Full
        };
        let desc = self.resolve_cat5_desc(tex)?;

        // Query ops (`query_levels`, `txs`).
        if tex.op == nir_texop_query_levels {
            // `getinfo.u32 (z)dst` writes sparse component 2 (`dst + 2`), NOT `dst + 0`
            // (per `ir3_compiler_nir.c:4241-4246`), so allocate 3 comps and Split comp 2!
            let raw_vec = self.shader.new_ssa(dst_file, 3);
            self.emit(Instr::with_comps(
                Dst::Ssa(raw_vec),
                3,
                Op::Cat5 {
                    op: Cat5Op::Getinfo,
                    ty: dst_ty,
                    wrmask: 0b0100,
                    full_src: true,
                    is_3d: false,
                    is_array: false,
                    is_shadow: false,
                    has_offset: false,
                    is_proj: false,
                    has_clp: false,
                    desc,
                    src1: None,
                    src1_comps: 0,
                    src1_alias: None,
                    samp_tex_alias: None,
                    src2: None,
                    src2_comps: 0,
                    src2_alias: None,
                },
            ));
            let raw = self.shader.new_ssa(dst_file, 1);
            self.emit(Instr::new(
                Dst::Ssa(raw),
                Op::Split {
                    src: Src::Ssa(raw_vec),
                    comp: 2,
                },
            ));
            let res = if self.compiler.levels_add_one {
                self.emit_cat2(
                    Cat2Op::AddU,
                    !dst_file.is_half(),
                    dst_file,
                    HwCond::Lt,
                    Src::Ssa(raw),
                    SrcMod::None,
                    Src::ImmI(1),
                    SrcMod::None,
                )
            } else {
                raw
            };
            self.set_def(&tex.def, NirVal::Scalars(vec![res]));
            return Ok(());
        }

        if tex.op == nir_texop_txs {
            let mut lod_ssa: Option<SsaId> = None;
            for ts in tex.srcs_as_slice() {
                if ts.src_type == nir_tex_src_lod {
                    lod_ssa = Some(self.get_def(ts.src.as_def())?.comp(0)?);
                }
            }
            let is_buf = tex.sampler_dim == GLSL_SAMPLER_DIM_BUF;
            if !is_buf && lod_ssa.is_none() {
                lod_ssa = Some(self.emit_imm_u32(0));
            }
            let mut coords = match tex.sampler_dim {
                GLSL_SAMPLER_DIM_1D | GLSL_SAMPLER_DIM_BUF => 1usize,
                GLSL_SAMPLER_DIM_2D | GLSL_SAMPLER_DIM_RECT | GLSL_SAMPLER_DIM_MS
                | GLSL_SAMPLER_DIM_CUBE | GLSL_SAMPLER_DIM_EXTERNAL => 2usize,
                GLSL_SAMPLER_DIM_3D => 3usize,
                other => return Err(format!("unsupported txs dim {other}")),
            };
            let is_3d = tex.sampler_dim == GLSL_SAMPLER_DIM_3D
                || tex.sampler_dim == GLSL_SAMPLER_DIM_CUBE;
            let dst_vec = self.shader.new_ssa(dst_file, 4);
            self.emit(Instr::with_comps(
                Dst::Ssa(dst_vec),
                4,
                Op::Cat5 {
                    op: if is_buf { Cat5Op::Getbuf } else { Cat5Op::Getsize },
                    ty: dst_ty,
                    wrmask: 0b1111,
                    full_src: true,
                    is_3d,
                    is_array: tex.is_array,
                    is_shadow: false,
                    has_offset: false,
                    is_proj: false,
                    has_clp: false,
                    desc,
                    src1: if is_buf { None } else { lod_ssa.map(Src::Ssa) },
                    src1_comps: if is_buf { 0 } else { 1 },
                    src1_alias: None,
                    samp_tex_alias: None,
                    src2: None,
                    src2_comps: 0,
                    src2_alias: None,
                },
            ));
            let mut splits = self.emit_splits(dst_vec, dst_file, 4);
            if tex.is_array && coords < 4 {
                let layers = if self.compiler.levels_add_one {
                    self.emit_cat2(
                        Cat2Op::AddU,
                        !dst_file.is_half(),
                        dst_file,
                        HwCond::Lt,
                        Src::Ssa(splits[3]),
                        SrcMod::None,
                        Src::ImmI(1),
                        SrcMod::None,
                    )
                } else {
                    splits[3]
                };
                splits[coords] = layers;
                coords += 1;
            }
            let _ = coords;
            splits.truncate(tex.def.num_components as usize);
            self.set_def(&tex.def, NirVal::Scalars(splits));
            return Ok(());
        }

        // Gather standard texture sources.
        let mut coord_vals: Option<(Vec<SsaId>, u8)> = None;
        let mut lod: Option<SsaId> = None;
        let mut has_lod = false;
        let mut has_bias = false;
        let mut lod_zero = false;
        let mut compare: Option<SsaId> = None;
        let mut proj: Option<SsaId> = None;
        let mut off_vals: Option<Vec<SsaId>> = None;
        let mut ddx_vals: Option<Vec<SsaId>> = None;
        let mut ddy_vals: Option<Vec<SsaId>> = None;
        let mut ms_index: Option<SsaId> = None;
        let mut min_lod: Option<SsaId> = None;

        for ts in tex.srcs_as_slice() {
            match ts.src_type {
                nir_tex_src_coord => {
                    let d = ts.src.as_def();
                    let nv = self.get_def(d)?;
                    let mut v = Vec::with_capacity(d.num_components as usize);
                    for c in 0..(d.num_components as usize) {
                        v.push(nv.comp(c)?);
                    }
                    coord_vals = Some((v, d.bit_size));
                }
                nir_tex_src_bias => {
                    lod = Some(self.get_def(ts.src.as_def())?.comp(0)?);
                    has_bias = true;
                }
                nir_tex_src_lod => {
                    lod_zero = ts.src.as_uint() == Some(0);
                    lod = Some(self.get_def(ts.src.as_def())?.comp(0)?);
                    has_lod = true;
                }
                nir_tex_src_comparator => {
                    compare = Some(self.get_def(ts.src.as_def())?.comp(0)?);
                }
                nir_tex_src_projector => {
                    proj = Some(self.get_def(ts.src.as_def())?.comp(0)?);
                }
                nir_tex_src_offset => {
                    let d = ts.src.as_def();
                    let nv = self.get_def(d)?;
                    let mut v = Vec::with_capacity(d.num_components as usize);
                    for c in 0..(d.num_components as usize) {
                        v.push(nv.comp(c)?);
                    }
                    off_vals = Some(v);
                }
                nir_tex_src_ddx => {
                    let d = ts.src.as_def();
                    let nv = self.get_def(d)?;
                    let mut v = Vec::with_capacity(d.num_components as usize);
                    for c in 0..(d.num_components as usize) {
                        v.push(nv.comp(c)?);
                    }
                    ddx_vals = Some(v);
                }
                nir_tex_src_ddy => {
                    let d = ts.src.as_def();
                    let nv = self.get_def(d)?;
                    let mut v = Vec::with_capacity(d.num_components as usize);
                    for c in 0..(d.num_components as usize) {
                        v.push(nv.comp(c)?);
                    }
                    ddy_vals = Some(v);
                }
                nir_tex_src_ms_index => {
                    ms_index = Some(self.get_def(ts.src.as_def())?.comp(0)?);
                }
                nir_tex_src_min_lod => {
                    min_lod = Some(self.get_def(ts.src.as_def())?.comp(0)?);
                }
                nir_tex_src_texture_handle
                | nir_tex_src_sampler_handle
                | nir_tex_src_texture_offset
                | nir_tex_src_sampler_offset => {}
                other => return Err(format!("unsupported nir_tex_src_type {other}")),
            }
        }

        let cat5_op = match tex.op {
            nir_texop_tex => {
                if has_lod {
                    Cat5Op::Saml
                } else {
                    Cat5Op::Sam
                }
            }
            nir_texop_txb => Cat5Op::Samb,
            nir_texop_txl => Cat5Op::Saml,
            nir_texop_txd => Cat5Op::Samgq,
            nir_texop_txf => {
                if lod_zero || !has_lod {
                    has_lod = false;
                    Cat5Op::Isam
                } else {
                    Cat5Op::Isaml
                }
            }
            nir_texop_txf_ms => Cat5Op::Isamm,
            nir_texop_lod => Cat5Op::Getlod,
            nir_texop_tg4 => match tex.component() {
                0 => Cat5Op::Gather4R,
                1 => Cat5Op::Gather4G,
                2 => Cat5Op::Gather4B,
                3 => Cat5Op::Gather4A,
                c => return Err(format!("invalid tg4 component {c}")),
            },
            other => return Err(format!("unsupported nir_texop {other}")),
        };

        if matches!(cat5_op, Cat5Op::Sam | Cat5Op::Samb | Cat5Op::Getlod) {
            self.shader.need_pixlod = true;
        }

        let (coords_vec, coord_bits) = coord_vals.ok_or("tex missing coord src")?;
        if coord_bits != 32 && coord_bits != 16 {
            return Err(format!("unsupported tex coord bit_size {coord_bits}"));
        }
        let coord_file = if coord_bits == 16 {
            RegFile::Half
        } else {
            RegFile::Full
        };
        let coord_ty = if coord_bits == 16 {
            HwType::U16
        } else {
            HwType::U32
        };

        let dim_coords: usize = match tex.sampler_dim {
            GLSL_SAMPLER_DIM_1D | GLSL_SAMPLER_DIM_BUF => 1,
            GLSL_SAMPLER_DIM_2D | GLSL_SAMPLER_DIM_RECT | GLSL_SAMPLER_DIM_MS
            | GLSL_SAMPLER_DIM_EXTERNAL => 2,
            GLSL_SAMPLER_DIM_3D | GLSL_SAMPLER_DIM_CUBE => 3,
            other => return Err(format!("unsupported tex dim {other}")),
        };
        let is_3d = dim_coords == 3;
        let is_shadow = tex.is_shadow && tex.op != nir_texop_lod;
        let is_array = tex.is_array && tex.op != nir_texop_lod;

        // Pack src0: coords (+ 1D pad) + shadow_ref + array_layer + proj (+ ddx/ddy or ms_index).
        let mut s0: Vec<SsaId> = Vec::with_capacity(8);
        if tex.sampler_dim == GLSL_SAMPLER_DIM_CUBE
            && !matches!(cat5_op, Cat5Op::Isam | Cat5Op::Isaml | Cat5Op::Isamm)
            && unsafe { (*self.compiler.info).props.cube_coord_hang_quirk }
        {
            // A8xx hardware cubemap sampler hangs on degenerate (0, 0, 0) / NaN / Inf
            // coordinates. Clamp each component to finite range (flushing NaN/Inf without
            // perturbing any finite value) and substitute z = 1.0 when max(|x|,|y|,|z|) == 0.
            let full = coord_bits == 32;
            let (fmax, fzero, fone) = if full {
                (
                    self.emit_imm_u32(f32::MAX.to_bits()),
                    self.emit_imm_u32(0),
                    self.emit_imm_u32(1.0f32.to_bits()),
                )
            } else {
                (
                    self.emit_imm_u16(0x7bff), // f16 max (65504.0)
                    self.emit_imm_u16(0),
                    self.emit_imm_u16(0x3c00), // f16 1.0
                )
            };
            let mut fin = [coords_vec[0], coords_vec[1], coords_vec[2]];
            for c in 0..3 {
                let lo = self.emit_cat2(
                    Cat2Op::MaxF,
                    full,
                    coord_file,
                    HwCond::Lt,
                    Src::Ssa(fin[c]),
                    SrcMod::None,
                    Src::Ssa(fmax),
                    SrcMod::Neg,
                );
                fin[c] = self.emit_cat2(
                    Cat2Op::MinF,
                    full,
                    coord_file,
                    HwCond::Lt,
                    Src::Ssa(lo),
                    SrcMod::None,
                    Src::Ssa(fmax),
                    SrcMod::None,
                );
            }
            let m0 = self.emit_cat2(
                Cat2Op::MaxF,
                full,
                coord_file,
                HwCond::Lt,
                Src::Ssa(fin[0]),
                SrcMod::Abs,
                Src::Ssa(fin[1]),
                SrcMod::Abs,
            );
            let m = self.emit_cat2(
                Cat2Op::MaxF,
                full,
                coord_file,
                HwCond::Lt,
                Src::Ssa(m0),
                SrcMod::None,
                Src::Ssa(fin[2]),
                SrcMod::Abs,
            );
            let is_zero = self.emit_cat2(
                Cat2Op::CmpSF,
                full,
                coord_file,
                HwCond::Eq,
                Src::Ssa(m),
                SrcMod::None,
                Src::Ssa(fzero),
                SrcMod::None,
            );
            fin[2] = self.emit_cat3(
                if full { Cat3Op::SelB32 } else { Cat3Op::SelB16 },
                coord_file,
                Src::Ssa(fone),
                false,
                Src::Ssa(is_zero),
                false,
                Src::Ssa(fin[2]),
                false,
            );
            s0.extend_from_slice(&fin);
        } else {
            for c in 0..dim_coords {
                s0.push(coords_vec[c]);
            }
        }
        if dim_coords == 1 {
            // Hardware treats 1D as 2D with y = 0 (isam) or 0.5 (sam).
            let pad = if matches!(cat5_op, Cat5Op::Isam | Cat5Op::Isaml | Cat5Op::Isamm) {
                if coord_bits == 16 {
                    self.emit_imm_u16(0)
                } else {
                    self.emit_imm_u32(0)
                }
            } else if coord_bits == 16 {
                self.emit_imm_u16(0x3800) // f16(0.5)
            } else {
                self.emit_imm_u32(0.5f32.to_bits())
            };
            s0.push(pad);
        }
        if is_shadow {
            s0.push(compare.ok_or("shadow tex missing comparator")?);
        }
        if is_array {
            s0.push(coords_vec[dim_coords]);
        }
        if let Some(p) = proj {
            s0.push(p);
        }
        if cat5_op == Cat5Op::Samgq {
            let zero = if coord_bits == 16 {
                self.emit_imm_u16(0)
            } else {
                self.emit_imm_u32(0)
            };
            while s0.len() < 4 {
                s0.push(zero);
            }
            let ddx = ddx_vals.ok_or("txd missing ddx")?;
            let ddy = ddy_vals.ok_or("txd missing ddy")?;
            for c in 0..dim_coords {
                s0.push(ddx[c]);
            }
            if dim_coords < 2 {
                s0.push(zero);
            }
            for c in 0..dim_coords {
                s0.push(ddy[c]);
            }
            if dim_coords < 2 {
                s0.push(zero);
            }
        }
        if cat5_op == Cat5Op::Isamm {
            s0.push(ms_index.ok_or("txf_ms missing ms_index")?);
        }

        // Pack src1 (optional): offset + lod/bias + min_lod.
        let mut s1: Vec<SsaId> = Vec::new();
        if let Some(ref ov) = off_vals {
            let off_c = if tex.sampler_dim == GLSL_SAMPLER_DIM_CUBE {
                dim_coords - 1
            } else {
                dim_coords
            };
            for c in 0..off_c {
                s1.push(ov[c]);
            }
            if off_c < 2 {
                let zero = if coord_bits == 16 {
                    self.emit_imm_u16(0)
                } else {
                    self.emit_imm_u32(0)
                };
                s1.push(zero);
            }
        }
        if has_lod || has_bias {
            s1.push(lod.ok_or("tex missing lod/bias")?);
        }
        if let Some(ml) = min_lod {
            s1.push(ml);
        }

        let s0_comps = s0.len() as u8;
        let s0_vec = self.emit_collect(s0, coord_file, coord_ty);
        let s1_comps = s1.len() as u8;
        let s1_opt = if s1.is_empty() {
            None
        } else {
            Some(Src::Ssa(self.emit_collect(s1, coord_file, coord_ty)))
        };

        let ncomp = tex.def.num_components;
        let wrmask = ((1u8 << ncomp) - 1) & 0xf;
        let hw_ty = if cat5_op == Cat5Op::Getlod {
            HwType::S32
        } else {
            dst_ty
        };
        let hw_file = if hw_ty.is_half() {
            RegFile::Half
        } else {
            RegFile::Full
        };
        let dst_vec = self.shader.new_ssa(hw_file, ncomp);
        self.emit(Instr::with_comps(
            Dst::Ssa(dst_vec),
            ncomp,
            Op::Cat5 {
                op: cat5_op,
                ty: hw_ty,
                wrmask,
                full_src: coord_bits == 32,
                is_3d,
                is_array,
                is_shadow,
                has_offset: off_vals.is_some(),
                is_proj: proj.is_some(),
                has_clp: min_lod.is_some(),
                desc,
                src1: Some(Src::Ssa(s0_vec)),
                src1_comps: s0_comps,
                src1_alias: None,
                samp_tex_alias: None,
                src2: s1_opt,
                src2_comps: s1_comps,
                src2_alias: None,
            },
        ));

        let mut splits = self.emit_splits(dst_vec, hw_file, ncomp);
        if cat5_op == Cat5Op::Getlod {
            // GETLOD returns 4.8 signed fixed point; convert to float * (1/256).
            let half = tex.def.bit_size == 16;
            let f_file = if half { RegFile::Half } else { RegFile::Full };
            let factor = if half {
                self.emit_imm_u16(0x1c00) // f16(1/256)
            } else {
                self.emit_imm_u32((1.0f32 / 256.0f32).to_bits())
            };
            for s in &mut splits {
                let flt = self.shader.new_ssa(f_file, 1);
                self.emit(Instr::new(
                    Dst::Ssa(flt),
                    Op::Mov {
                        src_ty: HwType::S32,
                        dst_ty: if half { HwType::F16 } else { HwType::F32 },
                        src: Src::Ssa(*s),
                        round: 1,
                    },
                ));
                *s = self.emit_cat2(
                    Cat2Op::MulF,
                    !half,
                    f_file,
                    HwCond::Lt,
                    Src::Ssa(flt),
                    SrcMod::None,
                    Src::Ssa(factor),
                    SrcMod::None,
                );
            }
        }
        self.set_def(&tex.def, NirVal::Scalars(splits));
        Ok(())
    }

    fn ensure_scalar_sysval(&mut self, slot: u8) -> SsaId {
        if let Some(&ssa) = self.scalar_sysvals.get(&slot) {
            return ssa;
        }
        let regid = self.next_input_full_reg;
        self.next_input_full_reg += 1;
        let ssa = self.shader.new_fixed_ssa(Reg::full(regid), 1);
        self.shader.sysval_inputs.push((slot, regid as u8, 0x1));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(ssa),
            Op::Input {
                slot,
                compmask: 0x1,
            },
        ));
        self.scalar_sysvals.insert(slot, ssa);
        ssa
    }

    fn ensure_fs_bary(&mut self, slot: u8) -> SsaId {
        if let Some(&vec_ssa) = self.fs_bary_sysvals.get(&slot) {
            return vec_ssa;
        }
        let comps: u8 = if slot == SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTER_RHW as u8 {
            1
        } else {
            2
        };
        let mask: u8 = (1u8 << comps) - 1;
        let regid = self.next_input_full_reg;
        self.next_input_full_reg += comps as u16;
        let vec_ssa = self.shader.new_fixed_ssa(Reg::full(regid), comps);
        self.shader.sysval_inputs.push((slot, regid as u8, mask));
        self.emit_entry_front(Instr::with_comps(
            Dst::Ssa(vec_ssa),
            comps,
            Op::Input {
                slot,
                compmask: mask,
            },
        ));
        self.fs_bary_sysvals.insert(slot, vec_ssa);
        vec_ssa
    }

    fn ensure_fs_frag_coord(&mut self) -> [SsaId; 4] {
        if let Some(arr) = self.fs_frag_coord {
            return arr;
        }
        let regid = self.next_input_full_reg;
        self.next_input_full_reg += 4;
        let vec_ssa = self.shader.new_fixed_ssa(Reg::full(regid), 4);
        let slot = SYSTEM_VALUE_FRAG_COORD as u8;
        self.shader.sysval_inputs.push((slot, regid as u8, 0xf));
        self.shader.fragcoord_compmask = 0xf;

        let rx = self.shader.new_ssa(RegFile::Full, 1);
        let ry = self.shader.new_ssa(RegFile::Full, 1);
        let rz = self.shader.new_ssa(RegFile::Full, 1);
        let rw = self.shader.new_ssa(RegFile::Full, 1);

        // Hardware frag_coord.xy arrives as unsigned 16.4 fixed-point:
        // convert u32 -> f32 and multiply by 1/16.0.
        let fx_u = self.shader.new_ssa(RegFile::Full, 1);
        let fy_u = self.shader.new_ssa(RegFile::Full, 1);
        let scale = self.shader.new_ssa(RegFile::Full, 1);
        let fx = self.shader.new_ssa(RegFile::Full, 1);
        let fy = self.shader.new_ssa(RegFile::Full, 1);

        // Emit in reverse order at entry block front.
        self.emit_entry_front(Instr::new(
            Dst::Ssa(fy),
            Op::Cat2 {
                op: Cat2Op::MulF,
                full: true,
                dst_conv: false,
                cond: HwCond::Lt,
                src1: Src::Ssa(fy_u),
                mod1: SrcMod::None,
                src2: Src::Ssa(scale),
                mod2: SrcMod::None,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(fx),
            Op::Cat2 {
                op: Cat2Op::MulF,
                full: true,
                dst_conv: false,
                cond: HwCond::Lt,
                src1: Src::Ssa(fx_u),
                mod1: SrcMod::None,
                src2: Src::Ssa(scale),
                mod2: SrcMod::None,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(scale),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U32,
                src: Src::ImmU((1.0f32 / 16.0f32).to_bits()),
                round: 0,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(fy_u),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::F32,
                src: Src::Ssa(ry),
                round: 1,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(fx_u),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::F32,
                src: Src::Ssa(rx),
                round: 1,
            },
        ));
        self.emit_entry_front(Instr::new(Dst::Ssa(rw), Op::Split { src: Src::Ssa(vec_ssa), comp: 3 }));
        self.emit_entry_front(Instr::new(Dst::Ssa(rz), Op::Split { src: Src::Ssa(vec_ssa), comp: 2 }));
        self.emit_entry_front(Instr::new(Dst::Ssa(ry), Op::Split { src: Src::Ssa(vec_ssa), comp: 1 }));
        self.emit_entry_front(Instr::new(Dst::Ssa(rx), Op::Split { src: Src::Ssa(vec_ssa), comp: 0 }));
        self.emit_entry_front(Instr::with_comps(
            Dst::Ssa(vec_ssa),
            4,
            Op::Input {
                slot,
                compmask: 0xf,
            },
        ));

        let arr = [fx, fy, rz, rw];
        self.fs_frag_coord = Some(arr);
        arr
    }

    fn ensure_fs_sample_id(&mut self) -> SsaId {
        let slot = SYSTEM_VALUE_SAMPLE_ID as u8;
        if let Some(&ssa) = self.scalar_sysvals.get(&slot) {
            return ssa;
        }
        self.shader.sample_shading = true;
        // Adreno HW loads SP_REG_PROG_ID_0::SAMPLEID into a 16-bit half reg.
        let half_idx = self.next_input_full_reg * 2;
        self.next_input_full_reg += 1;
        let hw_id = self.shader.new_fixed_ssa(Reg::half(half_idx), 1);
        self.shader.sysval_inputs.push((slot, half_idx as u8, 0x1));
        let id_u32 = self.shader.new_ssa(RegFile::Full, 1);

        // Emit in reverse order at entry block front.
        self.emit_entry_front(Instr::new(
            Dst::Ssa(id_u32),
            Op::Mov {
                src_ty: HwType::U16,
                dst_ty: HwType::U32,
                src: Src::Ssa(hw_id),
                round: 0,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(hw_id),
            Op::Input {
                slot,
                compmask: 0x1,
            },
        ));
        self.scalar_sysvals.insert(slot, id_u32);
        id_u32
    }

    fn ensure_fs_front_face(&mut self) -> SsaId {
        if let Some(ssa) = self.fs_front_face {
            return ssa;
        }
        // Hardware frag_face is Half: -1 for back-facing, 0 for front-facing.
        let half_idx = self.next_input_full_reg * 2;
        self.next_input_full_reg += 1;
        let slot = SYSTEM_VALUE_FRONT_FACE as u8;
        let hw_face = self.shader.new_fixed_ssa(Reg::half(half_idx), 1);
        self.shader.sysval_inputs.push((slot, half_idx as u8, 0x1));
        self.shader.frag_face = true;

        let cmp_h = self.shader.new_ssa(RegFile::Half, 1);
        let bool_f = self.shader.new_ssa(RegFile::Full, 1);

        // Emit in reverse order at entry block front.
        self.emit_entry_front(Instr::new(
            Dst::Ssa(bool_f),
            Op::Mov {
                src_ty: HwType::U16,
                dst_ty: HwType::U32,
                src: Src::Ssa(cmp_h),
                round: 0,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(cmp_h),
            Op::Cat2 {
                op: Cat2Op::CmpSS,
                full: false,
                dst_conv: false,
                cond: HwCond::Eq,
                src1: Src::Ssa(hw_face),
                mod1: SrcMod::None,
                src2: Src::ImmI(0),
                mod2: SrcMod::None,
            },
        ));
        self.emit_entry_front(Instr::new(
            Dst::Ssa(hw_face),
            Op::Input {
                slot,
                compmask: 0x1,
            },
        ));
        self.fs_front_face = Some(bool_f);
        bool_f
    }

    fn emit_driver_param(&mut self, dp_off: u16, n: u8) -> Result<Vec<SsaId>, String> {
        self.shader.need_driver_params = true;
        let dp_ubo = unsafe { irn_const_state_driver_params_ubo(self.variant) };
        if dp_ubo >= 0 {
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
                    u: false,
                    can_speculate: true,
                },
            ));
            Ok(self.emit_splits(dst_vec, RegFile::Full, n))
        } else {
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
                out.push(self.emit_const_load(dp_base + dp_off + (i as u16), 32)?);
            }
            Ok(out)
        }
    }

    fn prescan_stage_inputs(&mut self, entry: &nir_function_impl) -> Result<(), String> {
        if self.stage == MESA_SHADER_VERTEX {
            if self.binning_pass && !self.variant.nonbinning.is_null() {
                // Keep VBO `attr_in` aligned with nonbinning Draw VS, while ONLY
                // allocating GPRs and VFD writemasks for vertex attributes actually
                // read in the binning pass (dead attributes get `r63.x / mask=0`)!
                let nb = unsafe { &*self.variant.nonbinning };
                self.shader.attr_in = nb.attr_in;
                let mut used_slots: HashMap<u8, u8> = HashMap::new();
                for nblk in entry.iter_blocks() {
                    for ins in nblk.iter_instr_list() {
                        let Some(intr) = ins.as_intrinsic() else { continue };
                        if intr.intrinsic != nir_intrinsic_load_input {
                            continue;
                        }
                        if let Some(off) = intr.get_src(0).as_uint() {
                            let io = intr.io_semantics();
                            let slot = (io.location() + off as u32) as u8;
                            let frac = intr.component();
                            let ncomp = intr.def.num_components as u32;
                            let mask = (((1u32 << ncomp) - 1) << frac) as u8;
                            *used_slots.entry(slot).or_insert(0) |= mask;
                        }
                    }
                }
                for i in 0..(nb.inputs_count as usize) {
                    let inp = &nb.inputs[i];
                    if inp.sysval() {
                        continue;
                    }
                    let Some(&used_mask) = used_slots.get(&inp.slot) else {
                        continue;
                    };
                    let mask = inp.compmask & used_mask;
                    let comps = (8 - mask.leading_zeros()) as u8;
                    if comps == 0 {
                        continue;
                    }
                    let regid = self.next_input_full_reg;
                    self.next_input_full_reg += comps as u16;
                    let vec_ssa = self.shader.new_fixed_ssa(Reg::full(regid), comps);
                    self.shader.stage_inputs.push(ShaderInputDesc {
                        slot: inp.slot,
                        regid: regid as u8,
                        compmask: mask,
                        inloc: 0,
                        sysval: false,
                        bary: false,
                        flat: false,
                        half: false,
                    });
                    self.shader.total_in += mask.count_ones();
                    self.emit_entry_front(Instr::with_comps(
                        Dst::Ssa(vec_ssa),
                        comps,
                        Op::Input {
                            slot: inp.slot,
                            compmask: mask,
                        },
                    ));
                    self.vs_inputs.insert(inp.slot, (vec_ssa, comps));
                }
                return Ok(());
            }

            // Draw VS: gather all `load_input` slots and component masks.
            let mut attr_masks: HashMap<u8, u8> = HashMap::new();
            for nb in entry.iter_blocks() {
                for ins in nb.iter_instr_list() {
                    let Some(intr) = ins.as_intrinsic() else { continue };
                    if intr.intrinsic != nir_intrinsic_load_input {
                        continue;
                    }
                    if intr.def.bit_size != 32 {
                        return Err(format!("VS load_input bit_size {} not yet supported", intr.def.bit_size));
                    }
                    let off = intr.get_src(0).as_uint().ok_or("dynamic VS load_input offset")?;
                    let io = intr.io_semantics();
                    let slot = (io.location() + off as u32) as u8;
                    let frac = intr.component();
                    let ncomp = intr.def.num_components as u32;
                    let mask = (((1u32 << ncomp) - 1) << frac) as u8;
                    *attr_masks.entry(slot).or_insert(0) |= mask;
                }
            }
            let mut slots: Vec<(u8, u8)> = attr_masks.into_iter().collect();
            slots.sort_by_key(|&(s, _)| s);
            for (slot, mask) in slots {
                let comps = (8 - mask.leading_zeros()) as u8;
                let regid = self.next_input_full_reg;
                self.next_input_full_reg += comps as u16;
                let vec_ssa = self.shader.new_fixed_ssa(Reg::full(regid), comps);
                self.shader.stage_inputs.push(ShaderInputDesc {
                    slot,
                    regid: regid as u8,
                    compmask: mask,
                    inloc: 0,
                    sysval: false,
                    bary: false,
                    flat: false,
                    half: false,
                });
                self.shader.total_in += mask.count_ones();
                if slot as u32 >= VERT_ATTRIB_GENERIC0 {
                    let attr = (slot as u32 - VERT_ATTRIB_GENERIC0) + 1;
                    self.shader.attr_in = self.shader.attr_in.max(attr);
                }
                self.emit_entry_front(Instr::with_comps(
                    Dst::Ssa(vec_ssa),
                    comps,
                    Op::Input {
                        slot,
                        compmask: mask,
                    },
                ));
                self.vs_inputs.insert(slot, (vec_ssa, comps));
            }
        } else if self.stage == MESA_SHADER_FRAGMENT {
            // FS: gather all varyings (`load_interpolated_input`, `load_input`,
            // `load_primitive_id`, `load_layer_id`, `load_view_index`), tracking
            // smooth vs flat masks separately so mixed slots get distinct VPC entries!
            let mut var_info: HashMap<u8, (u8, u8)> = HashMap::new(); // slot -> (smooth_mask, flat_mask)
            for nb in entry.iter_blocks() {
                for ins in nb.iter_instr_list() {
                    let Some(intr) = ins.as_intrinsic() else { continue };
                    if intr.intrinsic == nir_intrinsic_load_primitive_id {
                        let slot = VARYING_SLOT_PRIMITIVE_ID as u8;
                        let entry = var_info.entry(slot).or_insert((0, 0));
                        entry.1 |= 0x1;
                        self.shader.reads_primid = true;
                        continue;
                    }
                    if intr.intrinsic == nir_intrinsic_load_layer_id {
                        let slot = VARYING_SLOT_LAYER as u8;
                        let entry = var_info.entry(slot).or_insert((0, 0));
                        entry.1 |= 0x1;
                        continue;
                    }
                    if intr.intrinsic == nir_intrinsic_load_view_index {
                        let slot = VARYING_SLOT_VIEW_INDEX as u8;
                        let entry = var_info.entry(slot).or_insert((0, 0));
                        entry.1 |= 0x1;
                        continue;
                    }
                    if intr.intrinsic == nir_intrinsic_load_point_coord {
                        let slot = VARYING_SLOT_PNTC as u8;
                        let entry = var_info.entry(slot).or_insert((0, 0));
                        entry.0 |= 0x3;
                        continue;
                    }
                    let (off_idx, is_flat) = match intr.intrinsic {
                        nir_intrinsic_load_interpolated_input => (1usize, false),
                        nir_intrinsic_load_input => (0usize, true),
                        _ => continue,
                    };
                    if intr.def.bit_size != 32 && intr.def.bit_size != 16 {
                        return Err(format!("FS varying bit_size {} not yet supported", intr.def.bit_size));
                    }
                    let off = intr
                        .get_src(off_idx)
                        .as_uint()
                        .ok_or("dynamic FS varying offset")?;
                    let io = intr.io_semantics();
                    let slot = (io.location() + off as u32) as u8;
                    if slot == VARYING_SLOT_POS as u8 {
                        return Err("FS load_input VARYING_SLOT_POS unexpected".to_string());
                    }
                    let frac = intr.component();
                    let ncomp = intr.def.num_components as u32;
                    let mask = (((1u32 << ncomp) - 1) << frac) as u8;
                    let entry = var_info.entry(slot).or_insert((0, 0));
                    if is_flat {
                        entry.1 |= mask;
                    } else {
                        entry.0 |= mask;
                    }
                }
            }
            let mut vars: Vec<(u8, u8, u8)> = var_info
                .into_iter()
                .map(|(s, (sm, fm))| (s, sm, fm))
                .collect();
            // Sort normal varyings first, VARYING_SLOT_PRIMITIVE_ID last.
            vars.sort_by_key(|&(s, _, _)| (s == VARYING_SLOT_PRIMITIVE_ID as u8, s));

            let mut inloc: u8 = 0;
            for (slot, smooth_mask, flat_mask) in vars {
                if smooth_mask != 0 && flat_mask != 0 {
                    // Mixed smooth + flat components packed in the same slot:
                    // emit separate `stage_inputs` entries so `tu6_vpc_varying_mode`
                    // sets `INTERP_SMOOTH` vs `INTERP_FLAT` accurately per component!
                    let sm_span = (8 - smooth_mask.leading_zeros()) as u8;
                    self.shader.stage_inputs.push(ShaderInputDesc {
                        slot,
                        regid: 0,
                        compmask: smooth_mask,
                        inloc,
                        sysval: false,
                        bary: true,
                        flat: false,
                        half: false,
                    });
                    self.fs_varyings.insert((slot, false), (inloc, smooth_mask));
                    inloc += sm_span;

                    let fm_span = (8 - flat_mask.leading_zeros()) as u8;
                    self.shader.stage_inputs.push(ShaderInputDesc {
                        slot,
                        regid: 0,
                        compmask: flat_mask,
                        inloc,
                        sysval: false,
                        bary: true,
                        flat: true,
                        half: false,
                    });
                    self.fs_varyings.insert((slot, true), (inloc, flat_mask));
                    inloc += fm_span;
                } else {
                    let (mask, flat) = if flat_mask != 0 {
                        (flat_mask, true)
                    } else {
                        (smooth_mask, false)
                    };
                    let maxcomp = (8 - mask.leading_zeros()) as u8;
                    let packed_mask = (1u8 << maxcomp) - 1;
                    self.shader.stage_inputs.push(ShaderInputDesc {
                        slot,
                        regid: 0,
                        compmask: packed_mask,
                        inloc,
                        sysval: false,
                        bary: true,
                        flat,
                        half: false,
                    });
                    self.fs_varyings.insert((slot, flat), (inloc, packed_mask));
                    inloc += maxcomp;
                }
            }
            self.shader.total_in = inloc as u32;
            self.shader.varying_in = if inloc > 0 {
                (inloc as u32).div_ceil(4) * 4
            } else {
                0
            };
        }
        Ok(())
    }

    fn emit_stage_outputs(&mut self, exit_block: BlockId) -> Result<(), String> {
        if self.output_written_mask.is_empty() {
            return Ok(());
        }
        self.cur_block = exit_block;
        // Pop trailing `Op::End` if already emitted so output collects sit right before `End`.
        let had_end = matches!(
            self.shader.blocks[exit_block.0 as usize].instrs.last().map(|i| &i.op),
            Some(Op::End)
        );
        let saved_end = if had_end {
            self.shader.blocks[exit_block.0 as usize].instrs.pop()
        } else {
            None
        };

        let mut items: Vec<((u8, u8), u8, RegFile)> = self
            .output_written_mask
            .iter()
            .map(|(&k, &mask)| (k, mask, self.output_files[&k]))
            .collect();
        items.sort_by_key(|&(k, _, _)| k);

        for ((slot, view), written_mask, file) in items {
            let max_c = (8 - written_mask.leading_zeros()) as usize;
            if max_c == 0 {
                continue;
            }
            let ty = if file.is_half() {
                HwType::U16
            } else {
                HwType::U32
            };
            let mut vec_ssas = Vec::with_capacity(max_c);
            for c in 0..max_c {
                let s = if (written_mask & (1u8 << c)) != 0 {
                    self.read_output_at(slot, view, c, exit_block, file)
                } else if file.is_half() {
                    self.emit_imm_u16(0)
                } else {
                    self.emit_imm_u32(0)
                };
                vec_ssas.push(s);
            }
            self.cur_block = exit_block;
            let out_vec = self.emit_collect(vec_ssas, file, ty);
            self.shader.stage_outputs.push(ShaderOutputDesc {
                slot,
                ssa: out_vec,
                regid: 0,
                half: file.is_half(),
                view,
                aliased_components: 0,
                has_gpr: true,
            });
        }

        if let Some(end) = saved_end {
            self.emit(end);
        }
        Ok(())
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

    /// Mask an 8-bit value stored in a `Half` GPR to clean unsigned 0..255.
    fn emit_zext8_to_u16(&mut self, s: SsaId) -> SsaId {
        self.emit_cat2(
            Cat2Op::AndB,
            false,
            RegFile::Half,
            HwCond::Lt,
            Src::Ssa(s),
            SrcMod::None,
            Src::ImmI(0xff),
            SrcMod::None,
        )
    }

    /// Sign-extend an 8-bit value stored in a `Half` GPR to 16-bit signed (`Half`).
    fn emit_sext8_to_s16(&mut self, s: SsaId) -> SsaId {
        let shl = self.emit_cat2(
            Cat2Op::ShlB,
            false,
            RegFile::Half,
            HwCond::Lt,
            Src::Ssa(s),
            SrcMod::None,
            Src::ImmI(8),
            SrcMod::None,
        );
        self.emit_cat2(
            Cat2Op::AshrB,
            false,
            RegFile::Half,
            HwCond::Lt,
            Src::Ssa(shl),
            SrcMod::None,
            Src::ImmI(8),
            SrcMod::None,
        )
    }

    /// Pack two 16-bit `Half` scalars `(lo16, hi16)` into one 32-bit `Full` scalar.
    fn emit_pack_2x16(&mut self, lo16: SsaId, hi16: SsaId) -> SsaId {
        let lo32 = self.shader.new_ssa(RegFile::Full, 1);
        self.emit(Instr::new(
            Dst::Ssa(lo32),
            Op::Mov {
                src_ty: HwType::U16,
                dst_ty: HwType::U32,
                src: Src::Ssa(lo16),
                round: 0,
            },
        ));
        let hi32 = self.shader.new_ssa(RegFile::Full, 1);
        self.emit(Instr::new(
            Dst::Ssa(hi32),
            Op::Mov {
                src_ty: HwType::U16,
                dst_ty: HwType::U32,
                src: Src::Ssa(hi16),
                round: 0,
            },
        ));
        let hi_shl = self.emit_cat2(
            Cat2Op::ShlB,
            true,
            RegFile::Full,
            HwCond::Lt,
            Src::Ssa(hi32),
            SrcMod::None,
            Src::ImmI(16),
            SrcMod::None,
        );
        self.emit_cat2(
            Cat2Op::OrB,
            true,
            RegFile::Full,
            HwCond::Lt,
            Src::Ssa(lo32),
            SrcMod::None,
            Src::Ssa(hi_shl),
            SrcMod::None,
        )
    }

    /// Unpack one 32-bit `Full` scalar into two 16-bit `Half` scalars `(lo16, hi16)`.
    fn emit_unpack_2x16(&mut self, v32: SsaId) -> (SsaId, SsaId) {
        let lo16 = self.shader.new_ssa(RegFile::Half, 1);
        self.emit(Instr::new(
            Dst::Ssa(lo16),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U16,
                src: Src::Ssa(v32),
                round: 0,
            },
        ));
        let hi32 = self.emit_cat2(
            Cat2Op::ShrB,
            true,
            RegFile::Full,
            HwCond::Lt,
            Src::Ssa(v32),
            SrcMod::None,
            Src::ImmI(16),
            SrcMod::None,
        );
        let hi16 = self.shader.new_ssa(RegFile::Half, 1);
        self.emit(Instr::new(
            Dst::Ssa(hi16),
            Op::Mov {
                src_ty: HwType::U32,
                dst_ty: HwType::U16,
                src: Src::Ssa(hi32),
                round: 0,
            },
        ));
        (lo16, hi16)
    }

    /// Pack four 8-bit values (in `Half` GPRs) into one 32-bit `Full` scalar.
    fn emit_pack_4x8(&mut self, bytes: [SsaId; 4]) -> SsaId {
        let mut acc: Option<SsaId> = None;
        for (i, b) in bytes.into_iter().enumerate() {
            let masked = self.emit_zext8_to_u16(b);
            let b32 = self.shader.new_ssa(RegFile::Full, 1);
            self.emit(Instr::new(
                Dst::Ssa(b32),
                Op::Mov {
                    src_ty: HwType::U16,
                    dst_ty: HwType::U32,
                    src: Src::Ssa(masked),
                    round: 0,
                },
            ));
            let shifted = if i == 0 {
                b32
            } else {
                self.emit_cat2(
                    Cat2Op::ShlB,
                    true,
                    RegFile::Full,
                    HwCond::Lt,
                    Src::Ssa(b32),
                    SrcMod::None,
                    Src::ImmI((i * 8) as i32),
                    SrcMod::None,
                )
            };
            acc = Some(match acc {
                None => shifted,
                Some(prev) => self.emit_cat2(
                    Cat2Op::OrB,
                    true,
                    RegFile::Full,
                    HwCond::Lt,
                    Src::Ssa(prev),
                    SrcMod::None,
                    Src::Ssa(shifted),
                    SrcMod::None,
                ),
            });
        }
        acc.unwrap()
    }

    /// Unpack one 32-bit `Full` scalar into four 8-bit values (stored in `Half` GPRs).
    fn emit_unpack_4x8(&mut self, v32: SsaId) -> [SsaId; 4] {
        let mut out = [v32; 4];
        for i in 0..4 {
            let shifted = if i == 0 {
                v32
            } else {
                self.emit_cat2(
                    Cat2Op::ShrB,
                    true,
                    RegFile::Full,
                    HwCond::Lt,
                    Src::Ssa(v32),
                    SrcMod::None,
                    Src::ImmI((i * 8) as i32),
                    SrcMod::None,
                )
            };
            let h = self.shader.new_ssa(RegFile::Half, 1);
            self.emit(Instr::new(
                Dst::Ssa(h),
                Op::Mov {
                    src_ty: HwType::U32,
                    dst_ty: HwType::U16,
                    src: Src::Ssa(shifted),
                    round: 0,
                },
            ));
            out[i] = self.emit_zext8_to_u16(h);
        }
        out
    }

    /// High 32 bits of 32x32 unsigned (`signed=false`) or signed (`signed=true`) multiply.
    fn emit_mul_high32(&mut self, a: SsaId, b: SsaId, signed: bool) -> SsaId {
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
        let uhi = self.emit_cat2(Cat2Op::AddU, true, RegFile::Full, HwCond::Lt, Src::Ssa(hi0), SrcMod::None, Src::Ssa(t2_hi), SrcMod::None);
        if !signed {
            return uhi;
        }
        // Signed adjustment: floor(a*b / 2^32) == umul_high(a,b) - (a<0 ? b : 0) - (b<0 ? a : 0) (mod 2^32).
        let zero = self.emit_imm_u32(0);
        let a_neg = self.emit_cat2(Cat2Op::AshrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::ImmI(31), SrcMod::None);
        let b_neg = self.emit_cat2(Cat2Op::AshrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(b), SrcMod::None, Src::ImmI(31), SrcMod::None);
        let sub_a = self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(b), false, Src::Ssa(a_neg), false, Src::Ssa(zero), false);
        let sub_b = self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(a), false, Src::Ssa(b_neg), false, Src::Ssa(zero), false);
        let adj = self.emit_cat2(Cat2Op::SubU, true, RegFile::Full, HwCond::Lt, Src::Ssa(uhi), SrcMod::None, Src::Ssa(sub_a), SrcMod::None);
        self.emit_cat2(Cat2Op::SubU, true, RegFile::Full, HwCond::Lt, Src::Ssa(adj), SrcMod::None, Src::Ssa(sub_b), SrcMod::None)
    }

    fn emit_ufind_msb32(&mut self, a: SsaId) -> SsaId {
        let lz = self.emit_cat2(Cat2Op::ClzB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None);
        let inv = self.emit_cat2(Cat2Op::SubS, true, RegFile::Full, HwCond::Lt, Src::ImmI(31), SrcMod::None, Src::Ssa(lz), SrcMod::None);
        let is_nz = self.emit_cat2(Cat2Op::CmpSU, true, RegFile::Full, HwCond::Ne, Src::Ssa(a), SrcMod::None, Src::ImmI(0), SrcMod::None);
        let neg1 = self.emit_imm_u32(u32::MAX);
        self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(inv), false, Src::Ssa(is_nz), false, Src::Ssa(neg1), false)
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
            nir_op_pack_32_2x16 => {
                let asrc = alu.get_src(0);
                let val = self.get_def(asrc.src.as_def())?;
                let lo = val.comp(asrc.swizzle[0] as usize)?;
                let hi = val.comp(asrc.swizzle[1] as usize)?;
                let packed = self.emit_pack_2x16(lo, hi);
                self.set_def(dst_def, NirVal::Scalars(vec![packed]));
                return Ok(());
            }
            nir_op_pack_32_2x16_split => {
                let lo = self.alu_src_ssa(alu, 0)?;
                let hi = self.alu_src_ssa(alu, 1)?;
                let packed = self.emit_pack_2x16(lo, hi);
                self.set_def(dst_def, NirVal::Scalars(vec![packed]));
                return Ok(());
            }
            nir_op_unpack_32_2x16 => {
                let v = self.alu_src_ssa(alu, 0)?;
                let (lo, hi) = self.emit_unpack_2x16(v);
                self.set_def(dst_def, NirVal::Scalars(vec![lo, hi]));
                return Ok(());
            }
            nir_op_unpack_32_2x16_split_x => {
                let v = self.alu_src_ssa(alu, 0)?;
                let (lo, _) = self.emit_unpack_2x16(v);
                self.set_def(dst_def, NirVal::Scalars(vec![lo]));
                return Ok(());
            }
            nir_op_unpack_32_2x16_split_y => {
                let v = self.alu_src_ssa(alu, 0)?;
                let (_, hi) = self.emit_unpack_2x16(v);
                self.set_def(dst_def, NirVal::Scalars(vec![hi]));
                return Ok(());
            }
            nir_op_pack_half_2x16 => {
                let asrc = alu.get_src(0);
                let val = self.get_def(asrc.src.as_def())?;
                let fx = val.comp(asrc.swizzle[0] as usize)?;
                let fy = val.comp(asrc.swizzle[1] as usize)?;
                let hx = self.shader.new_ssa(RegFile::Half, 1);
                let hy = self.shader.new_ssa(RegFile::Half, 1);
                self.emit(Instr::new(Dst::Ssa(hx), Op::Mov { src_ty: HwType::F32, dst_ty: HwType::F16, src: Src::Ssa(fx), round: 1 }));
                self.emit(Instr::new(Dst::Ssa(hy), Op::Mov { src_ty: HwType::F32, dst_ty: HwType::F16, src: Src::Ssa(fy), round: 1 }));
                let packed = self.emit_pack_2x16(hx, hy);
                self.set_def(dst_def, NirVal::Scalars(vec![packed]));
                return Ok(());
            }
            nir_op_pack_half_2x16_split | nir_op_pack_half_2x16_rtz_split => {
                let fx = self.alu_src_ssa(alu, 0)?;
                let fy = self.alu_src_ssa(alu, 1)?;
                let round = if alu.op == nir_op_pack_half_2x16_rtz_split { 0 } else { 1 };
                let hx = self.shader.new_ssa(RegFile::Half, 1);
                let hy = self.shader.new_ssa(RegFile::Half, 1);
                self.emit(Instr::new(Dst::Ssa(hx), Op::Mov { src_ty: HwType::F32, dst_ty: HwType::F16, src: Src::Ssa(fx), round }));
                self.emit(Instr::new(Dst::Ssa(hy), Op::Mov { src_ty: HwType::F32, dst_ty: HwType::F16, src: Src::Ssa(fy), round }));
                let packed = self.emit_pack_2x16(hx, hy);
                self.set_def(dst_def, NirVal::Scalars(vec![packed]));
                return Ok(());
            }
            nir_op_unpack_half_2x16 => {
                let v = self.alu_src_ssa(alu, 0)?;
                let (hx, hy) = self.emit_unpack_2x16(v);
                let fx = self.shader.new_ssa(RegFile::Full, 1);
                let fy = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(Dst::Ssa(fx), Op::Mov { src_ty: HwType::F16, dst_ty: HwType::F32, src: Src::Ssa(hx), round: 0 }));
                self.emit(Instr::new(Dst::Ssa(fy), Op::Mov { src_ty: HwType::F16, dst_ty: HwType::F32, src: Src::Ssa(hy), round: 0 }));
                self.set_def(dst_def, NirVal::Scalars(vec![fx, fy]));
                return Ok(());
            }
            nir_op_pack_32_4x8 => {
                let asrc = alu.get_src(0);
                let val = self.get_def(asrc.src.as_def())?;
                let bytes = [
                    val.comp(asrc.swizzle[0] as usize)?,
                    val.comp(asrc.swizzle[1] as usize)?,
                    val.comp(asrc.swizzle[2] as usize)?,
                    val.comp(asrc.swizzle[3] as usize)?,
                ];
                let packed = self.emit_pack_4x8(bytes);
                self.set_def(dst_def, NirVal::Scalars(vec![packed]));
                return Ok(());
            }
            nir_op_pack_32_4x8_split => {
                let bytes = [
                    self.alu_src_ssa(alu, 0)?,
                    self.alu_src_ssa(alu, 1)?,
                    self.alu_src_ssa(alu, 2)?,
                    self.alu_src_ssa(alu, 3)?,
                ];
                let packed = self.emit_pack_4x8(bytes);
                self.set_def(dst_def, NirVal::Scalars(vec![packed]));
                return Ok(());
            }
            nir_op_unpack_32_4x8 => {
                let v = self.alu_src_ssa(alu, 0)?;
                let b = self.emit_unpack_4x8(v);
                self.set_def(dst_def, NirVal::Scalars(b.to_vec()));
                return Ok(());
            }
            nir_op_pack_64_4x16 => {
                let asrc = alu.get_src(0);
                let val = self.get_def(asrc.src.as_def())?;
                let c0 = val.comp(asrc.swizzle[0] as usize)?;
                let c1 = val.comp(asrc.swizzle[1] as usize)?;
                let c2 = val.comp(asrc.swizzle[2] as usize)?;
                let c3 = val.comp(asrc.swizzle[3] as usize)?;
                let lo = self.emit_pack_2x16(c0, c1);
                let hi = self.emit_pack_2x16(c2, c3);
                self.set_def(dst_def, NirVal::U64(lo, hi));
                return Ok(());
            }
            nir_op_unpack_64_4x16 => {
                let (lo, hi) = self.get_def(alu.get_src(0).src.as_def())?.as_u64()?;
                let (c0, c1) = self.emit_unpack_2x16(lo);
                let (c2, c3) = self.emit_unpack_2x16(hi);
                self.set_def(dst_def, NirVal::Scalars(vec![c0, c1, c2, c3]));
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
        let full = bits == 32 || bits == 1;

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
            nir_op_umul_high | nir_op_imul_high => {
                if !full {
                    return Err("16-bit mul_high should be lowered to 32-bit".to_string());
                }
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_mul_high32(a, b, alu.op == nir_op_imul_high)
            }
            nir_op_isign => {
                let a = self.alu_src_ssa(alu, 0)?;
                let gt0 = self.emit_cat2(Cat2Op::CmpSS, full, dst_file, HwCond::Gt, Src::Ssa(a), SrcMod::None, Src::ImmI(0), SrcMod::None);
                let lt0 = self.emit_cat2(Cat2Op::CmpSS, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::ImmI(0), SrcMod::None);
                self.emit_cat2(Cat2Op::SubS, full, dst_file, HwCond::Lt, Src::Ssa(gt0), SrcMod::None, Src::Ssa(lt0), SrcMod::None)
            }
            nir_op_fquantize2f16 => {
                let a = self.alu_src_ssa(alu, 0)?;
                let h = self.shader.new_ssa(RegFile::Half, 1);
                self.emit(Instr::new(Dst::Ssa(h), Op::Mov { src_ty: HwType::F32, dst_ty: HwType::F16, src: Src::Ssa(a), round: 1 }));
                let f = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(Dst::Ssa(f), Op::Mov { src_ty: HwType::F16, dst_ty: HwType::F32, src: Src::Ssa(h), round: 0 }));
                f
            }
            nir_op_bitnz | nir_op_bitz => {
                let sbits = alu.get_src(0).bit_size();
                let sfull = sbits == 32 || sbits == 1;
                let mut a = self.alu_src_ssa(alu, 0)?;
                if sbits == 8 {
                    a = self.emit_zext8_to_u16(a);
                }
                let bit_asrc = alu.get_src(1);
                let bit_src = if let Some(u) = (bit_asrc.src.bit_size() >= 8)
                    .then(|| bit_asrc.src.comp_as_uint(bit_asrc.swizzle[0]))
                    .flatten()
                {
                    if u <= 1023 {
                        Src::ImmI(u as i32)
                    } else {
                        let b = self.alu_src_ssa(alu, 1)?;
                        if !sfull && bit_asrc.bit_size() != 16 {
                            let bh = self.shader.new_ssa(RegFile::Half, 1);
                            self.emit(Instr::new(Dst::Ssa(bh), Op::Mov { src_ty: HwType::U32, dst_ty: HwType::U16, src: Src::Ssa(b), round: 0 }));
                            Src::Ssa(bh)
                        } else {
                            Src::Ssa(b)
                        }
                    }
                } else {
                    let b = self.alu_src_ssa(alu, 1)?;
                    if !sfull && bit_asrc.bit_size() != 16 {
                        let bh = self.shader.new_ssa(RegFile::Half, 1);
                        self.emit(Instr::new(Dst::Ssa(bh), Op::Mov { src_ty: HwType::U32, dst_ty: HwType::U16, src: Src::Ssa(b), round: 0 }));
                        Src::Ssa(bh)
                    } else {
                        Src::Ssa(b)
                    }
                };
                let sfile = if sfull { RegFile::Full } else { RegFile::Half };
                let bit = self.emit_cat2(Cat2Op::GetbitB, sfull, sfile, HwCond::Lt, Src::Ssa(a), SrcMod::None, bit_src, SrcMod::None);
                let b32 = if sfull {
                    bit
                } else {
                    let res = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(Dst::Ssa(res), Op::Mov { src_ty: HwType::U16, dst_ty: HwType::U32, src: Src::Ssa(bit), round: 0 }));
                    res
                };
                if alu.op == nir_op_bitz {
                    self.emit_cat2(Cat2Op::XorB, true, RegFile::Full, HwCond::Lt, Src::Ssa(b32), SrcMod::None, Src::ImmI(1), SrcMod::None)
                } else {
                    b32
                }
            }
            nir_op_umul24 | nir_op_umul24_relaxed => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MulU24, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_imul24 | nir_op_imul24_relaxed => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MulS24, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_umul_16x16 => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                self.emit_cat2(Cat2Op::MullU, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None)
            }
            nir_op_umul_32x16 => {
                // `src0 * (uint16_t)src1` = `madsh.m16(b, a, mull.u(a, b))` (per `ir3_nir_imul.py:11`).
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let lo = self.emit_cat2(Cat2Op::MullU, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(b), SrcMod::None);
                self.emit_cat3(Cat3Op::MadshM16, RegFile::Full, Src::Ssa(b), false, Src::Ssa(a), false, Src::Ssa(lo), false)
            }
            nir_op_imul_32x16 => {
                // `src0 * (int16_t)src1`: sign-extend low 16 bits of `b`, then 32-bit imul.
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let b_shl = self.emit_cat2(Cat2Op::ShlB, true, RegFile::Full, HwCond::Lt, Src::Ssa(b), SrcMod::None, Src::ImmI(16), SrcMod::None);
                let b_sext = self.emit_cat2(Cat2Op::AshrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(b_shl), SrcMod::None, Src::ImmI(16), SrcMod::None);
                self.emit_imul32(a, b_sext)
            }
            nir_op_umad24 | nir_op_umad24_relaxed => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let c = self.alu_src_ssa(alu, 2)?;
                self.emit_cat3(Cat3Op::MadU24, RegFile::Full, Src::Ssa(a), false, Src::Ssa(b), false, Src::Ssa(c), false)
            }
            nir_op_imad24_ir3 => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let c = self.alu_src_ssa(alu, 2)?;
                self.emit_cat3(Cat3Op::MadS24, RegFile::Full, Src::Ssa(a), false, Src::Ssa(b), false, Src::Ssa(c), false)
            }
            nir_op_imadsh_mix16_ir3 => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let c = self.alu_src_ssa(alu, 2)?;
                self.emit_cat3(Cat3Op::MadshM16, RegFile::Full, Src::Ssa(a), false, Src::Ssa(b), false, Src::Ssa(c), false)
            }
            nir_op_imad => {
                let a = self.alu_src_ssa(alu, 0)?;
                let b = self.alu_src_ssa(alu, 1)?;
                let c = self.alu_src_ssa(alu, 2)?;
                if !full {
                    self.emit_cat3(Cat3Op::MadU16, RegFile::Half, Src::Ssa(a), false, Src::Ssa(b), false, Src::Ssa(c), false)
                } else {
                    let prod = self.emit_imul32(a, b);
                    self.emit_cat2(Cat2Op::AddU, true, RegFile::Full, HwCond::Lt, Src::Ssa(prod), SrcMod::None, Src::Ssa(c), SrcMod::None)
                }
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
            nir_op_ishl | nir_op_ushr | nir_op_ishr => {
                let a = self.alu_src_ssa(alu, 0)?;
                let shift_op = match alu.op {
                    nir_op_ishl => Cat2Op::ShlB,
                    nir_op_ushr => Cat2Op::ShrB,
                    nir_op_ishr => Cat2Op::AshrB,
                    _ => unreachable!(),
                };
                let b_asrc = alu.get_src(1);
                let b_src = if let Some(u) = (b_asrc.src.bit_size() >= 8)
                    .then(|| b_asrc.src.comp_as_uint(b_asrc.swizzle[0]))
                    .flatten()
                {
                    if u <= 1023 {
                        Src::ImmI(u as i32)
                    } else {
                        let b = self.alu_src_ssa(alu, 1)?;
                        if !full && b_asrc.bit_size() != 16 {
                            let bh = self.shader.new_ssa(RegFile::Half, 1);
                            self.emit(Instr::new(
                                Dst::Ssa(bh),
                                Op::Mov {
                                    src_ty: HwType::U32,
                                    dst_ty: HwType::U16,
                                    src: Src::Ssa(b),
                                    round: 0,
                                },
                            ));
                            Src::Ssa(bh)
                        } else {
                            Src::Ssa(b)
                        }
                    }
                } else {
                    let b = self.alu_src_ssa(alu, 1)?;
                    // In NIR, shift count src[1] is ALWAYS 32-bit even when src[0]/dst are 16-bit!
                    // Adreno 16-bit Cat2 shifts (`full=false`) read src2 as a Half reg (`hr*`),
                    // so narrow 32-bit `Full` shift counts via `cov.u32u16`.
                    if !full && b_asrc.bit_size() != 16 {
                        let bh = self.shader.new_ssa(RegFile::Half, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(bh),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U16,
                                src: Src::Ssa(b),
                                round: 0,
                            },
                        ));
                        Src::Ssa(bh)
                    } else {
                        Src::Ssa(b)
                    }
                };
                self.emit_cat2(shift_op, full, dst_file, HwCond::Lt, Src::Ssa(a), SrcMod::None, b_src, SrcMod::None)
            }
            nir_op_bit_count => {
                // On Adreno A5xx-A8xx, hardware `cbits.b` only counts 16-bit half
                // registers! Split 32-bit inputs into (lo16, hi16), count each
                // half with `cbits.b`, sum in Half, and widen to u32.
                let sbits = alu.get_src(0).bit_size();
                let mut a = self.alu_src_ssa(alu, 0)?;
                if sbits == 32 {
                    let (lo16, hi16) = self.emit_unpack_2x16(a);
                    let c_lo = self.emit_cat2(
                        Cat2Op::CbitsB,
                        false,
                        RegFile::Half,
                        HwCond::Lt,
                        Src::Ssa(lo16),
                        SrcMod::None,
                        Src::Undef,
                        SrcMod::None,
                    );
                    let c_hi = self.emit_cat2(
                        Cat2Op::CbitsB,
                        false,
                        RegFile::Half,
                        HwCond::Lt,
                        Src::Ssa(hi16),
                        SrcMod::None,
                        Src::Undef,
                        SrcMod::None,
                    );
                    let sum16 = self.emit_cat2(
                        Cat2Op::AddU,
                        false,
                        RegFile::Half,
                        HwCond::Lt,
                        Src::Ssa(c_lo),
                        SrcMod::None,
                        Src::Ssa(c_hi),
                        SrcMod::None,
                    );
                    let sum32 = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(sum32),
                        Op::Mov {
                            src_ty: HwType::U16,
                            dst_ty: HwType::U32,
                            src: Src::Ssa(sum16),
                            round: 0,
                        },
                    ));
                    sum32
                } else {
                    if sbits == 8 {
                        a = self.emit_zext8_to_u16(a);
                    }
                    let c16 = self.emit_cat2(
                        Cat2Op::CbitsB,
                        false,
                        RegFile::Half,
                        HwCond::Lt,
                        Src::Ssa(a),
                        SrcMod::None,
                        Src::Undef,
                        SrcMod::None,
                    );
                    let c32 = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(c32),
                        Op::Mov {
                            src_ty: HwType::U16,
                            dst_ty: HwType::U32,
                            src: Src::Ssa(c16),
                            round: 0,
                        },
                    ));
                    c32
                }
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
                self.emit_ufind_msb32(a)
            }
            nir_op_ifind_msb_rev => {
                let a = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::ClzS, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Undef, SrcMod::None)
            }
            nir_op_ifind_msb => {
                let a = self.alu_src_ssa(alu, 0)?;
                let sign = self.emit_cat2(Cat2Op::AshrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::ImmI(31), SrcMod::None);
                let norm = self.emit_cat2(Cat2Op::XorB, true, RegFile::Full, HwCond::Lt, Src::Ssa(a), SrcMod::None, Src::Ssa(sign), SrcMod::None);
                self.emit_ufind_msb32(norm)
            }
            nir_op_bfm => {
                let count = self.alu_src_ssa(alu, 0)?;
                let offset = self.alu_src_ssa(alu, 1)?;
                let one = self.emit_imm_u32(1);
                let sh = self.emit_cat2(Cat2Op::ShlB, true, RegFile::Full, HwCond::Lt, Src::Ssa(one), SrcMod::None, Src::Ssa(count), SrcMod::None);
                let mask0 = self.emit_cat2(Cat2Op::SubU, true, RegFile::Full, HwCond::Lt, Src::Ssa(sh), SrcMod::None, Src::ImmI(1), SrcMod::None);
                self.emit_cat2(Cat2Op::ShlB, true, RegFile::Full, HwCond::Lt, Src::Ssa(mask0), SrcMod::None, Src::Ssa(offset), SrcMod::None)
            }
            nir_op_bfi => {
                let mask = self.alu_src_ssa(alu, 0)?;
                let insert = self.alu_src_ssa(alu, 1)?;
                let base = self.alu_src_ssa(alu, 2)?;
                let nmask = self.emit_cat2(Cat2Op::NotB, true, RegFile::Full, HwCond::Lt, Src::Ssa(mask), SrcMod::None, Src::Undef, SrcMod::None);
                let p1 = self.emit_cat2(Cat2Op::AndB, true, RegFile::Full, HwCond::Lt, Src::Ssa(mask), SrcMod::None, Src::Ssa(insert), SrcMod::None);
                let p2 = self.emit_cat2(Cat2Op::AndB, true, RegFile::Full, HwCond::Lt, Src::Ssa(nmask), SrcMod::None, Src::Ssa(base), SrcMod::None);
                self.emit_cat2(Cat2Op::OrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(p1), SrcMod::None, Src::Ssa(p2), SrcMod::None)
            }
            nir_op_ubfe | nir_op_ibfe => {
                let base = self.alu_src_ssa(alu, 0)?;
                let offset = self.alu_src_ssa(alu, 1)?;
                let count = self.alu_src_ssa(alu, 2)?;
                let sh_right = self.emit_cat2(Cat2Op::SubU, true, RegFile::Full, HwCond::Lt, Src::ImmI(32), SrcMod::None, Src::Ssa(count), SrcMod::None);
                let sh_left = self.emit_cat2(Cat2Op::SubU, true, RegFile::Full, HwCond::Lt, Src::Ssa(sh_right), SrcMod::None, Src::Ssa(offset), SrcMod::None);
                let shifted_l = self.emit_cat2(Cat2Op::ShlB, true, RegFile::Full, HwCond::Lt, Src::Ssa(base), SrcMod::None, Src::Ssa(sh_left), SrcMod::None);
                let shr_op = if alu.op == nir_op_ibfe { Cat2Op::AshrB } else { Cat2Op::ShrB };
                let ext = self.emit_cat2(shr_op, true, RegFile::Full, HwCond::Lt, Src::Ssa(shifted_l), SrcMod::None, Src::Ssa(sh_right), SrcMod::None);
                let ge32 = self.emit_cat2(Cat2Op::CmpSU, true, RegFile::Full, HwCond::Ge, Src::Ssa(count), SrcMod::None, Src::ImmI(32), SrcMod::None);
                let is_zero = self.emit_cat2(Cat2Op::CmpSU, true, RegFile::Full, HwCond::Eq, Src::Ssa(count), SrcMod::None, Src::ImmI(0), SrcMod::None);
                let r1 = self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(base), false, Src::Ssa(ge32), false, Src::Ssa(ext), false);
                let zero = self.emit_imm_u32(0);
                self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(zero), false, Src::Ssa(is_zero), false, Src::Ssa(r1), false)
            }
            nir_op_bitfield_insert => {
                let base = self.alu_src_ssa(alu, 0)?;
                let insert = self.alu_src_ssa(alu, 1)?;
                let offset = self.alu_src_ssa(alu, 2)?;
                let count = self.alu_src_ssa(alu, 3)?;
                let one = self.emit_imm_u32(1);
                let all_ones = self.emit_imm_u32(u32::MAX);
                let zero = self.emit_imm_u32(0);
                let sh1 = self.emit_cat2(Cat2Op::ShlB, true, RegFile::Full, HwCond::Lt, Src::Ssa(one), SrcMod::None, Src::Ssa(count), SrcMod::None);
                let raw_mask = self.emit_cat2(Cat2Op::SubU, true, RegFile::Full, HwCond::Lt, Src::Ssa(sh1), SrcMod::None, Src::ImmI(1), SrcMod::None);
                let ge32 = self.emit_cat2(Cat2Op::CmpSU, true, RegFile::Full, HwCond::Ge, Src::Ssa(count), SrcMod::None, Src::ImmI(32), SrcMod::None);
                let is_zero = self.emit_cat2(Cat2Op::CmpSU, true, RegFile::Full, HwCond::Eq, Src::Ssa(count), SrcMod::None, Src::ImmI(0), SrcMod::None);
                let m0 = self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(all_ones), false, Src::Ssa(ge32), false, Src::Ssa(raw_mask), false);
                let m1 = self.emit_cat2(Cat2Op::ShlB, true, RegFile::Full, HwCond::Lt, Src::Ssa(m0), SrcMod::None, Src::Ssa(offset), SrcMod::None);
                let mask = self.emit_cat3(Cat3Op::SelB32, RegFile::Full, Src::Ssa(zero), false, Src::Ssa(is_zero), false, Src::Ssa(m1), false);
                let nmask = self.emit_cat2(Cat2Op::NotB, true, RegFile::Full, HwCond::Lt, Src::Ssa(mask), SrcMod::None, Src::Undef, SrcMod::None);
                let ins_sh = self.emit_cat2(Cat2Op::ShlB, true, RegFile::Full, HwCond::Lt, Src::Ssa(insert), SrcMod::None, Src::Ssa(offset), SrcMod::None);
                let p1 = self.emit_cat2(Cat2Op::AndB, true, RegFile::Full, HwCond::Lt, Src::Ssa(ins_sh), SrcMod::None, Src::Ssa(mask), SrcMod::None);
                let p2 = self.emit_cat2(Cat2Op::AndB, true, RegFile::Full, HwCond::Lt, Src::Ssa(base), SrcMod::None, Src::Ssa(nmask), SrcMod::None);
                self.emit_cat2(Cat2Op::OrB, true, RegFile::Full, HwCond::Lt, Src::Ssa(p1), SrcMod::None, Src::Ssa(p2), SrcMod::None)
            }

            // ---- Comparisons (produce 0/1 in Full GPR) ----
            nir_op_ieq | nir_op_ine | nir_op_ilt | nir_op_ige | nir_op_ult | nir_op_uge
            | nir_op_feq | nir_op_fneu | nir_op_flt | nir_op_fge => {
                let src_bits = alu.get_src(0).bit_size();
                if src_bits == 64 {
                    return Err("64-bit comparison not yet implemented".to_string());
                }
                let src_full = src_bits == 32 || src_bits == 1;
                let mut a = self.alu_src_ssa(alu, 0)?;
                let mut b = self.alu_src_ssa(alu, 1)?;
                if src_bits == 8 {
                    if matches!(alu.op, nir_op_ilt | nir_op_ige) {
                        a = self.emit_sext8_to_s16(a);
                        b = self.emit_sext8_to_s16(b);
                    } else {
                        a = self.emit_zext8_to_u16(a);
                        b = self.emit_zext8_to_u16(b);
                    }
                }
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

            // ---- Type Conversions (Cat1 `cov.*`, including 8-bit zext/sext) ----
            nir_op_f2i32 | nir_op_f2u32 | nir_op_f2i16 | nir_op_f2u16
            | nir_op_f2i8 | nir_op_f2u8
            | nir_op_i2f32 | nir_op_u2f32 | nir_op_i2f16 | nir_op_u2f16
            | nir_op_f2f16 | nir_op_f2f16_rtne | nir_op_f2f16_rtz | nir_op_f2f32
            | nir_op_i2i32 | nir_op_i2i16 | nir_op_i2i8
            | nir_op_u2u32 | nir_op_u2u16 | nir_op_u2u8 => {
                let src_bits = alu.get_src(0).bit_size();
                if src_bits == 64 {
                    return Err(format!("unsupported conv src bit_size {src_bits}"));
                }
                let mut s = self.alu_src_ssa(alu, 0)?;
                let is_signed_src = matches!(
                    alu.op,
                    nir_op_i2f32 | nir_op_i2f16 | nir_op_i2i32 | nir_op_i2i16 | nir_op_i2i8
                );
                if src_bits == 8 {
                    s = if is_signed_src {
                        self.emit_sext8_to_s16(s)
                    } else {
                        self.emit_zext8_to_u16(s)
                    };
                }
                let src_is_half = src_bits == 16 || src_bits == 8;
                let src_ty = match alu.op {
                    nir_op_f2i32 | nir_op_f2u32 | nir_op_f2i16 | nir_op_f2u16
                    | nir_op_f2i8 | nir_op_f2u8
                    | nir_op_f2f16 | nir_op_f2f16_rtne | nir_op_f2f16_rtz | nir_op_f2f32 => {
                        if src_is_half { HwType::F16 } else { HwType::F32 }
                    }
                    nir_op_i2f32 | nir_op_i2f16 | nir_op_i2i32 | nir_op_i2i16 | nir_op_i2i8 => {
                        if src_is_half { HwType::S16 } else { HwType::S32 }
                    }
                    _ => {
                        if src_is_half { HwType::U16 } else { HwType::U32 }
                    }
                };
                let dst_ty = match alu.op {
                    nir_op_f2i32 | nir_op_i2i32 => HwType::S32,
                    nir_op_f2u32 | nir_op_u2u32 => HwType::U32,
                    nir_op_f2i16 | nir_op_i2i16 | nir_op_f2i8 | nir_op_i2i8 => HwType::S16,
                    nir_op_f2u16 | nir_op_u2u16 | nir_op_f2u8 | nir_op_u2u8 => HwType::U16,
                    nir_op_i2f32 | nir_op_u2f32 | nir_op_f2f32 => HwType::F32,
                    nir_op_i2f16 | nir_op_u2f16 | nir_op_f2f16 | nir_op_f2f16_rtne | nir_op_f2f16_rtz => HwType::F16,
                    _ => unreachable!(),
                };
                // Adreno Cat1 `#round`: 0 = zero (RTZ), 1 = even (IEEE-754 RTE).
                // Honor explicit RTZ/RTE ops and shader float_controls execution mode.
                let round = match alu.op {
                    nir_op_f2f16_rtne => 1,
                    nir_op_f2f16_rtz => 0,
                    nir_op_f2f16 | nir_op_i2f16 | nir_op_u2f16 => if self.rtz_f16 { 0 } else { 1 },
                    nir_op_i2f32 | nir_op_u2f32 => if self.rtz_f32 { 0 } else { 1 },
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
                if matches!(alu.op, nir_op_u2u8 | nir_op_f2u8) {
                    self.emit_zext8_to_u16(dst)
                } else {
                    dst
                }
            }

            nir_op_b2i32 | nir_op_b2i16 | nir_op_b2i8 => {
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
            nir_op_b2b32 => {
                let s = self.alu_src_ssa(alu, 0)?;
                self.emit_cat2(Cat2Op::AbsNegS, true, RegFile::Full, HwCond::Lt, Src::Ssa(s), SrcMod::Neg, Src::Undef, SrcMod::None)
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
            | nir_intrinsic_load_workgroup_size
            | nir_intrinsic_load_subgroup_id_shift_ir3 => {
                let dp_off = match intr.intrinsic {
                    nir_intrinsic_load_num_workgroups => 0u16,
                    nir_intrinsic_load_base_workgroup_id => 4u16,
                    nir_intrinsic_load_subgroup_size => 7u16,
                    nir_intrinsic_load_workgroup_size => 8u16,
                    nir_intrinsic_load_subgroup_id_shift_ir3 => 11u16,
                    _ => unreachable!(),
                };
                let vals = self.emit_driver_param(dp_off, intr.def.num_components)?;
                self.set_def(&intr.def, NirVal::Scalars(vals));
            }

            // ---- Graphics VS / FS Sysvals & Driver Params ----
            nir_intrinsic_load_vertex_id | nir_intrinsic_load_vertex_id_zero_base => {
                let ssa = self.ensure_scalar_sysval(SYSTEM_VALUE_VERTEX_ID as u8);
                self.set_def(&intr.def, NirVal::Scalars(vec![ssa]));
            }
            nir_intrinsic_load_instance_id => {
                let ssa = self.ensure_scalar_sysval(SYSTEM_VALUE_INSTANCE_ID as u8);
                self.set_def(&intr.def, NirVal::Scalars(vec![ssa]));
            }
            nir_intrinsic_load_view_index => {
                if self.stage == MESA_SHADER_FRAGMENT {
                    let &(inloc, mask) = self
                        .fs_varyings
                        .get(&(VARYING_SLOT_VIEW_INDEX as u8, true))
                        .ok_or("missing prescanned FS view_index slot")?;
                    let s = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(s),
                        Op::FlatB {
                            inloc: Self::fs_varying_comp_inloc(inloc, mask, 0),
                            ei: false,
                        },
                    ));
                    self.set_def(&intr.def, NirVal::Scalars(vec![s]));
                } else {
                    let ssa = self.ensure_scalar_sysval(SYSTEM_VALUE_VIEW_INDEX as u8);
                    self.set_def(&intr.def, NirVal::Scalars(vec![ssa]));
                }
            }
            nir_intrinsic_load_draw_id => {
                let vals = self.emit_driver_param(0, 1)?; // IR3_DP_VS(draw_id)
                self.set_def(&intr.def, NirVal::Scalars(vals));
            }
            nir_intrinsic_load_first_vertex | nir_intrinsic_load_base_vertex => {
                let vals = self.emit_driver_param(1, 1)?; // IR3_DP_VS(vtxid_base)
                self.set_def(&intr.def, NirVal::Scalars(vals));
            }
            nir_intrinsic_load_base_instance => {
                let vals = self.emit_driver_param(2, 1)?; // IR3_DP_VS(instid_base)
                self.set_def(&intr.def, NirVal::Scalars(vals));
            }
            nir_intrinsic_load_is_indexed_draw => {
                let vals = self.emit_driver_param(4, 1)?; // IR3_DP_VS(is_indexed_draw)
                self.set_def(&intr.def, NirVal::Scalars(vals));
            }
            nir_intrinsic_load_frag_coord => {
                let arr = self.ensure_fs_frag_coord();
                let n = intr.def.num_components as usize;
                self.set_def(&intr.def, NirVal::Scalars(arr[..n].to_vec()));
            }
            nir_intrinsic_load_front_face => {
                let ssa = self.ensure_fs_front_face();
                self.set_def(&intr.def, NirVal::Scalars(vec![ssa]));
            }
            nir_intrinsic_load_sample_id => {
                let ssa = self.ensure_fs_sample_id();
                self.set_def(&intr.def, NirVal::Scalars(vec![ssa]));
            }
            nir_intrinsic_load_sample_mask_in => {
                self.shader.reads_smask = true;
                let ssa = self.ensure_scalar_sysval(SYSTEM_VALUE_SAMPLE_MASK_IN as u8);
                self.set_def(&intr.def, NirVal::Scalars(vec![ssa]));
            }
            nir_intrinsic_load_frag_shading_rate => {
                self.shader.reads_shading_rate = true;
                let ssa = self.ensure_scalar_sysval(SYSTEM_VALUE_FRAG_SHADING_RATE as u8);
                self.set_def(&intr.def, NirVal::Scalars(vec![ssa]));
            }
            nir_intrinsic_load_core_id | nir_intrinsic_load_sm_id_nv => {
                let dst = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(Dst::Ssa(dst), Op::GetSpId));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }
            nir_intrinsic_load_warp_id_arm | nir_intrinsic_load_warp_id_nv => {
                let dst = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(Dst::Ssa(dst), Op::GetWId));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }
            nir_intrinsic_load_core_count_arm | nir_intrinsic_load_sm_count_nv => {
                let cnt = unsafe { (*self.compiler.info).__bindgen_anon_1.num_sp_cores };
                let dst = self.emit_imm_u32(cnt);
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }
            nir_intrinsic_load_core_max_id_arm => {
                let cnt = unsafe { (*self.compiler.info).__bindgen_anon_1.num_sp_cores };
                let dst = self.emit_imm_u32(cnt.saturating_sub(1));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }
            nir_intrinsic_load_warps_per_sm_nv => {
                let w = unsafe { (*self.compiler.info).max_waves };
                let dst = self.emit_imm_u32(w);
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }
            nir_intrinsic_load_warp_max_id_arm => {
                let w = unsafe { (*self.compiler.info).max_waves };
                let dst = self.emit_imm_u32(w.saturating_sub(1));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }
            nir_intrinsic_load_barycentric_pixel
            | nir_intrinsic_load_barycentric_centroid
            | nir_intrinsic_load_barycentric_sample => {
                let linear = intr.interp_mode() == INTERP_MODE_NOPERSPECTIVE;
                let slot = match (intr.intrinsic, linear) {
                    (nir_intrinsic_load_barycentric_pixel, false) => {
                        SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL as u8
                    }
                    (nir_intrinsic_load_barycentric_pixel, true) => {
                        SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL as u8
                    }
                    (nir_intrinsic_load_barycentric_centroid, false) => {
                        SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID as u8
                    }
                    (nir_intrinsic_load_barycentric_centroid, true) => {
                        SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID as u8
                    }
                    (nir_intrinsic_load_barycentric_sample, false) => {
                        self.shader.sample_shading = true;
                        SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE as u8
                    }
                    (nir_intrinsic_load_barycentric_sample, true) => {
                        self.shader.sample_shading = true;
                        SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE as u8
                    }
                    _ => unreachable!(),
                };
                let vec_ssa = self.ensure_fs_bary(slot);
                self.bary_def_vec
                    .insert(&intr.def as *const nir_def as usize, vec_ssa);
                let splits = self.emit_splits(vec_ssa, RegFile::Full, 2);
                self.set_def(&intr.def, NirVal::Scalars(splits));
            }
            nir_intrinsic_load_input => {
                let off = intr.get_src(0).as_uint().ok_or("dynamic load_input offset")?;
                let io = intr.io_semantics();
                let slot = (io.location() + off as u32) as u8;
                let frac = intr.component() as u8;
                let ncomp = intr.def.num_components;
                if self.stage == MESA_SHADER_VERTEX {
                    let &(vec_ssa, total_c) = self
                        .vs_inputs
                        .get(&slot)
                        .ok_or_else(|| format!("missing prescanned VS input slot {slot}"))?;
                    let mut out = Vec::with_capacity(ncomp as usize);
                    for c in 0..ncomp {
                        let comp = frac + c;
                        if total_c == 1 && comp == 0 {
                            out.push(vec_ssa);
                        } else {
                            let s = self.shader.new_ssa(RegFile::Full, 1);
                            self.emit(Instr::new(
                                Dst::Ssa(s),
                                Op::Split {
                                    src: Src::Ssa(vec_ssa),
                                    comp,
                                },
                            ));
                            out.push(s);
                        }
                    }
                    self.set_def(&intr.def, NirVal::Scalars(out));
                } else if self.stage == MESA_SHADER_FRAGMENT {
                    let &(base_inloc, mask) = self
                        .fs_varyings
                        .get(&(slot, true))
                        .ok_or_else(|| format!("missing prescanned FS flat input slot {slot}"))?;
                    let is_half = intr.def.bit_size == 16;
                    let mut out = Vec::with_capacity(ncomp as usize);
                    for c in 0..ncomp {
                        let s = self.shader.new_ssa(RegFile::Full, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(s),
                            Op::FlatB {
                                inloc: Self::fs_varying_comp_inloc(base_inloc, mask, frac + c),
                                ei: false,
                            },
                        ));
                        if is_half {
                            let h = self.shader.new_ssa(RegFile::Half, 1);
                            self.emit(Instr::new(
                                Dst::Ssa(h),
                                Op::Mov {
                                    src_ty: HwType::U32,
                                    dst_ty: HwType::U16,
                                    src: Src::Ssa(s),
                                    round: 0,
                                },
                            ));
                            out.push(h);
                        } else {
                            out.push(s);
                        }
                    }
                    self.set_def(&intr.def, NirVal::Scalars(out));
                } else {
                    return Err("load_input in unsupported stage".to_string());
                }
            }
            nir_intrinsic_load_primitive_id | nir_intrinsic_load_layer_id => {
                if self.stage != MESA_SHADER_FRAGMENT {
                    return Err("load_primitive_id/layer_id outside FS".to_string());
                }
                let slot = if intr.intrinsic == nir_intrinsic_load_primitive_id {
                    VARYING_SLOT_PRIMITIVE_ID as u8
                } else {
                    VARYING_SLOT_LAYER as u8
                };
                let &(inloc, mask) = self
                    .fs_varyings
                    .get(&(slot, true))
                    .ok_or("missing prescanned primid/layer slot")?;
                let s = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(
                    Dst::Ssa(s),
                    Op::FlatB {
                        inloc: Self::fs_varying_comp_inloc(inloc, mask, 0),
                        ei: false,
                    },
                ));
                self.set_def(&intr.def, NirVal::Scalars(vec![s]));
            }
            nir_intrinsic_load_point_coord => {
                if self.stage != MESA_SHADER_FRAGMENT {
                    return Err("load_point_coord outside FS".to_string());
                }
                let bary_vec = self.ensure_fs_bary(SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL as u8);
                let &(base_inloc, mask) = self
                    .fs_varyings
                    .get(&(VARYING_SLOT_PNTC as u8, false))
                    .ok_or("missing prescanned VARYING_SLOT_PNTC slot")?;
                let mut out = Vec::with_capacity(2);
                for c in 0..2u8 {
                    let s = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(s),
                        Op::BaryF {
                            inloc: Self::fs_varying_comp_inloc(base_inloc, mask, c),
                            ij: Src::Ssa(bary_vec),
                            ei: false,
                        },
                    ));
                    out.push(s);
                }
                self.set_def(&intr.def, NirVal::Scalars(out));
            }
            nir_intrinsic_load_interpolated_input => {
                if self.stage != MESA_SHADER_FRAGMENT {
                    return Err("load_interpolated_input outside FS".to_string());
                }
                let bary_def = intr.get_src(0).as_def();
                let bary_key = bary_def as *const nir_def as usize;
                let bary_vec = if let Some(&v) = self.bary_def_vec.get(&bary_key) {
                    v
                } else {
                    let nv = self.get_def(bary_def)?;
                    let c0 = nv.comp(0)?;
                    let c1 = nv.comp(1)?;
                    let collect = self.emit_collect(vec![c0, c1], RegFile::Full, HwType::F32);
                    self.bary_def_vec.insert(bary_key, collect);
                    collect
                };
                let off = intr
                    .get_src(1)
                    .as_uint()
                    .ok_or("dynamic FS interpolated input offset")?;
                let io = intr.io_semantics();
                let slot = (io.location() + off as u32) as u8;
                let frac = intr.component() as u8;
                let ncomp = intr.def.num_components;
                let is_half = intr.def.bit_size == 16;
                let &(base_inloc, mask) = self
                    .fs_varyings
                    .get(&(slot, false))
                    .ok_or_else(|| format!("missing prescanned FS varying slot {slot}"))?;
                // Emit all `bary.f` instructions consecutively FIRST so `(rpt1..rpt3)bary.f`
                // packing still triggers even when mediump converts outputs to F16!
                let mut full_vals = Vec::with_capacity(ncomp as usize);
                for c in 0..ncomp {
                    let s = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(s),
                        Op::BaryF {
                            inloc: Self::fs_varying_comp_inloc(base_inloc, mask, frac + c),
                            ij: Src::Ssa(bary_vec),
                            ei: false,
                        },
                    ));
                    full_vals.push(s);
                }
                let out = if is_half {
                    let mut half_vals = Vec::with_capacity(ncomp as usize);
                    for s in full_vals {
                        let h = self.shader.new_ssa(RegFile::Half, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(h),
                            Op::Mov {
                                src_ty: HwType::F32,
                                dst_ty: HwType::F16,
                                src: Src::Ssa(s),
                                round: 1,
                            },
                        ));
                        half_vals.push(h);
                    }
                    half_vals
                } else {
                    full_vals
                };
                self.set_def(&intr.def, NirVal::Scalars(out));
            }
            nir_intrinsic_store_output => {
                let off = intr.get_src(1).as_uint().ok_or("dynamic store_output offset")?;
                let io = intr.io_semantics();
                let mut slot = (io.location() + off as u32) as u8;
                let frac = intr.component() as usize;
                let val_def = intr.get_src(0).as_def();
                let bits = val_def.bit_size;
                let ncomp = val_def.num_components as usize;
                let wrmask = intr.write_mask();
                if (bits != 32 && bits != 16) || frac + ncomp > 4 {
                    return Err(format!("store_output bits={bits} frac={frac} n={ncomp}"));
                }

                if self.stage == MESA_SHADER_VERTEX {
                    let is_binning_slot = matches!(
                        slot as u32,
                        VARYING_SLOT_POS
                            | VARYING_SLOT_PSIZ
                            | VARYING_SLOT_CLIP_DIST0
                            | VARYING_SLOT_CLIP_DIST1
                            | VARYING_SLOT_LAYER
                            | VARYING_SLOT_VIEWPORT
                            | VARYING_SLOT_PRIMITIVE_SHADING_RATE
                    );
                    if self.binning_pass && !is_binning_slot {
                        // Binning VS strips non-position varyings automatically!
                        return Ok(());
                    }
                    match slot as u32 {
                        VARYING_SLOT_POS => self.shader.writes_pos = true,
                        VARYING_SLOT_PSIZ => self.shader.writes_psize = true,
                        VARYING_SLOT_VIEWPORT => self.shader.writes_viewport = true,
                        VARYING_SLOT_PRIMITIVE_SHADING_RATE => self.shader.writes_shading_rate = true,
                        _ => {}
                    }
                } else if self.stage == MESA_SHADER_FRAGMENT {
                    if slot as u32 == FRAG_RESULT_COLOR {
                        return Err("FS legacy FRAG_RESULT_COLOR fallback".to_string());
                    }
                    if io.dual_source_blend_index() != 0 {
                        if slot as u32 == FRAG_RESULT_DATA0 && io.dual_source_blend_index() == 1 {
                            slot = FRAG_RESULT_DATA1 as u8;
                        } else {
                            return Err("FS unsupported dual-source slot/index".to_string());
                        }
                    }
                    match slot as u32 {
                        FRAG_RESULT_DEPTH => self.shader.writes_pos = true,
                        FRAG_RESULT_SAMPLE_MASK => self.shader.writes_smask = true,
                        FRAG_RESULT_STENCIL => self.shader.writes_stencilref = true,
                        _ => {}
                    }
                } else {
                    return Err("store_output in unsupported stage".to_string());
                }

                let file = if bits == 16 { RegFile::Half } else { RegFile::Full };
                let vals: Vec<SsaId> = {
                    let nv = self.get_def(val_def)?;
                    let mut v = Vec::with_capacity(ncomp);
                    for c in 0..ncomp {
                        v.push(nv.comp(c)?);
                    }
                    v
                };
                let key = (slot, 0u8);
                if let Some(&prev_file) = self.output_files.get(&key) {
                    if prev_file != file {
                        return Err("mixed half/full store_output on same slot".to_string());
                    }
                } else {
                    self.output_files.insert(key, file);
                }
                let mask_entry = self.output_written_mask.entry(key).or_insert(0);
                for c in 0..ncomp {
                    if (wrmask & (1u32 << c)) != 0 {
                        *mask_entry |= 1u8 << (frac + c);
                        self.output_defs
                            .insert((slot, 0, frac + c, self.cur_block), vals[c]);
                    }
                }
            }
            nir_intrinsic_ddx
            | nir_intrinsic_ddx_coarse
            | nir_intrinsic_ddy
            | nir_intrinsic_ddy_coarse
            | nir_intrinsic_ddx_fine
            | nir_intrinsic_ddy_fine => {
                let bits = intr.def.bit_size;
                let n = intr.def.num_components as usize;
                if bits != 32 && bits != 16 {
                    return Err(format!("ddx/ddy unsupported bits {bits}"));
                }
                let full = bits == 32;
                let dst_file = if full { RegFile::Full } else { RegFile::Half };
                let ty = if full { HwType::F32 } else { HwType::F16 };
                self.shader.need_pixlod = true;
                let cat5_op = match intr.intrinsic {
                    nir_intrinsic_ddx | nir_intrinsic_ddx_coarse => Cat5Op::Dsx,
                    nir_intrinsic_ddy | nir_intrinsic_ddy_coarse => Cat5Op::Dsy,
                    nir_intrinsic_ddx_fine => {
                        self.shader.need_full_quad = true;
                        Cat5Op::Dsxpp1
                    }
                    nir_intrinsic_ddy_fine => {
                        self.shader.need_full_quad = true;
                        Cat5Op::Dsypp1
                    }
                    _ => unreachable!(),
                };
                let src_nv = self.get_def(intr.get_src(0).as_def())?;
                let mut srcs = Vec::with_capacity(n);
                for c in 0..n {
                    srcs.push(src_nv.comp(c)?);
                }
                let negate_y = matches!(cat5_op, Cat5Op::Dsy | Cat5Op::Dsypp1);
                let mut out = Vec::with_capacity(n);
                for a in srcs {
                    let raw = self.shader.new_ssa(dst_file, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(raw),
                        Op::Cat5 {
                            op: cat5_op,
                            ty,
                            wrmask: 0b0001,
                            full_src: full,
                            is_3d: false,
                            is_array: false,
                            is_shadow: false,
                            has_offset: false,
                            is_proj: false,
                            has_clp: false,
                            desc: Cat5Desc::None,
                            src1: Some(Src::Ssa(a)),
                            src1_comps: 1,
                            src1_alias: None,
                            samp_tex_alias: None,
                            src2: None,
                            src2_comps: 0,
                            src2_alias: None,
                        },
                    ));
                    if negate_y {
                        // Adreno `dsy` / `dsypp.1` compute `top - bottom` (Y-up),
                        // opposite to Vulkan framebuffer Y-down (+d/dy).
                        let neg = self.emit_cat2(
                            Cat2Op::AbsNegF,
                            full,
                            dst_file,
                            HwCond::Lt,
                            Src::Ssa(raw),
                            SrcMod::Neg,
                            Src::Undef,
                            SrcMod::None,
                        );
                        out.push(neg);
                    } else {
                        out.push(raw);
                    }
                }
                self.set_def(&intr.def, NirVal::Scalars(out));
            }
            nir_intrinsic_demote | nir_intrinsic_terminate => {
                self.shader.has_kill = true;
                let one = self.emit_imm_u32(1);
                let pred = self.emit_cat2(
                    Cat2Op::CmpSS,
                    true,
                    RegFile::Pred,
                    HwCond::Ne,
                    Src::Ssa(one),
                    SrcMod::None,
                    Src::ImmI(0),
                    SrcMod::None,
                );
                self.emit(Instr::new(
                    Dst::None,
                    Op::Kill {
                        pred: Src::Ssa(pred),
                        inv: false,
                    },
                ));
            }
            nir_intrinsic_demote_if | nir_intrinsic_terminate_if => {
                self.shader.has_kill = true;
                let cond = self.get_def(intr.get_src(0).as_def())?.comp(0)?;
                let pred = self.emit_cat2(
                    Cat2Op::CmpSS,
                    true,
                    RegFile::Pred,
                    HwCond::Ne,
                    Src::Ssa(cond),
                    SrcMod::None,
                    Src::ImmI(0),
                    SrcMod::None,
                );
                self.emit(Instr::new(
                    Dst::None,
                    Op::Kill {
                        pred: Src::Ssa(pred),
                        inv: false,
                    },
                ));
            }

            nir_intrinsic_load_subgroup_invocation => {
                let dst = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(Dst::Ssa(dst), Op::GetFiberId));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }

            nir_intrinsic_ballot => {
                let n = intr.def.num_components;
                let bits = intr.def.bit_size;
                if bits != 32 || n == 0 || n > 4 {
                    return Err(format!("ballot bits={bits} comps={n}"));
                }
                let cond_src = intr.get_src(0);
                let cond_is_true = if let Some(lc) = cond_src.as_load_const() {
                    if lc.def.bit_size == 1 {
                        unsafe { lc.values()[0].b }
                    } else {
                        cond_src.as_uint() == Some(1)
                    }
                } else {
                    false
                };
                let shared_vec = self.shader.new_ssa(RegFile::SharedFull, n);
                if cond_is_true {
                    // `ballot(true)` compiles to a single `movmsk` instruction!
                    self.emit(Instr::with_comps(
                        Dst::Ssa(shared_vec),
                        n,
                        Op::MovMsk { comps: n },
                    ));
                } else {
                    let cond = self.get_def(cond_src.as_def())?.comp(0)?;
                    let pred = self.emit_cat2(
                        Cat2Op::CmpSS,
                        true,
                        RegFile::Pred,
                        HwCond::Ne,
                        Src::Ssa(cond),
                        SrcMod::None,
                        Src::ImmI(0),
                        SrcMod::None,
                    );
                    self.emit(Instr::with_comps(
                        Dst::Ssa(shared_vec),
                        n,
                        Op::Ballot {
                            pred: Src::Ssa(pred),
                            comps: n,
                        },
                    ));
                }
                // Copy shared wave mask into per-fiber Full scalars.
                let sh_splits = self.emit_splits(shared_vec, RegFile::SharedFull, n);
                let mut out = Vec::with_capacity(n as usize);
                for sh in sh_splits {
                    let f = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(f),
                        Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U32,
                            src: Src::Ssa(sh),
                            round: 0,
                        },
                    ));
                    out.push(f);
                }
                self.set_def(&intr.def, NirVal::Scalars(out));
            }

            nir_intrinsic_ballot_bitfield_extract => {
                let bal_nv = self.get_def(intr.get_src(0).as_def())?;
                let n = intr.get_src(0).as_def().num_components as usize;
                let mut words = Vec::with_capacity(n);
                for c in 0..n {
                    words.push(bal_nv.comp(c)?);
                }
                let bit_idx = self.get_def(intr.get_src(1).as_def())?.comp(0)?;
                let sel_word = if n == 1 {
                    words[0]
                } else {
                    let word_idx = self.emit_cat2(
                        Cat2Op::ShrB,
                        true,
                        RegFile::Full,
                        HwCond::Lt,
                        Src::Ssa(bit_idx),
                        SrcMod::None,
                        Src::ImmI(5),
                        SrcMod::None,
                    );
                    let mut cur = words[0];
                    for (wi, &w) in words.iter().enumerate().skip(1) {
                        let is_wi = self.emit_cat2(
                            Cat2Op::CmpSS,
                            true,
                            RegFile::Full,
                            HwCond::Eq,
                            Src::Ssa(word_idx),
                            SrcMod::None,
                            Src::ImmI(wi as i32),
                            SrcMod::None,
                        );
                        cur = self.emit_cat3(
                            Cat3Op::SelB32,
                            RegFile::Full,
                            Src::Ssa(w),
                            false,
                            Src::Ssa(is_wi),
                            false,
                            Src::Ssa(cur),
                            false,
                        );
                    }
                    cur
                };
                let bit_off = self.emit_cat2(
                    Cat2Op::AndB,
                    true,
                    RegFile::Full,
                    HwCond::Lt,
                    Src::Ssa(bit_idx),
                    SrcMod::None,
                    Src::ImmI(31),
                    SrcMod::None,
                );
                let shifted = self.emit_cat2(
                    Cat2Op::ShrB,
                    true,
                    RegFile::Full,
                    HwCond::Lt,
                    Src::Ssa(sel_word),
                    SrcMod::None,
                    Src::Ssa(bit_off),
                    SrcMod::None,
                );
                let res = self.emit_cat2(
                    Cat2Op::AndB,
                    true,
                    RegFile::Full,
                    HwCond::Lt,
                    Src::Ssa(shifted),
                    SrcMod::None,
                    Src::ImmI(1),
                    SrcMod::None,
                );
                self.set_def(&intr.def, NirVal::Scalars(vec![res]));
            }

            nir_intrinsic_vote_any | nir_intrinsic_vote_all => {
                let cond = self.get_def(intr.get_src(0).as_def())?.comp(0)?;
                let pred = self.emit_cat2(
                    Cat2Op::CmpSS,
                    true,
                    RegFile::Pred,
                    HwCond::Ne,
                    Src::Ssa(cond),
                    SrcMod::None,
                    Src::ImmI(0),
                    SrcMod::None,
                );
                let dst = self.shader.new_ssa(RegFile::Full, 1);
                let op = if intr.intrinsic == nir_intrinsic_vote_any {
                    Op::VoteAny { pred: Src::Ssa(pred) }
                } else {
                    Op::VoteAll { pred: Src::Ssa(pred) }
                };
                self.emit(Instr::new(Dst::Ssa(dst), op));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }

            nir_intrinsic_elect => {
                let dst = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(Dst::Ssa(dst), Op::Elect));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }

            nir_intrinsic_read_first_invocation => {
                let bits = intr.def.bit_size;
                let n = intr.def.num_components as usize;
                if bits == 64 && n == 1 {
                    let (lo, hi) = self.get_def(intr.get_src(0).as_def())?.as_u64()?;
                    let mut out = [lo, hi];
                    for s in &mut out {
                        let sh = self.shader.new_ssa(RegFile::SharedFull, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(sh),
                            Op::ReadFirst {
                                src: Src::Ssa(*s),
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                            },
                        ));
                        let f = self.shader.new_ssa(RegFile::Full, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(f),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::Ssa(sh),
                                round: 0,
                            },
                        ));
                        *s = f;
                    }
                    self.set_def(&intr.def, NirVal::U64(out[0], out[1]));
                } else {
                    if bits != 32 && bits != 16 && bits != 8 && bits != 1 {
                        return Err(format!("read_first_invocation bits={bits}"));
                    }
                    let src_nv = self.get_def(intr.get_src(0).as_def())?;
                    let mut srcs = Vec::with_capacity(n);
                    for c in 0..n {
                        srcs.push(src_nv.comp(c)?);
                    }
                    let is_half = bits == 16 || bits == 8;
                    let dst_file = if is_half { RegFile::Half } else { RegFile::Full };
                    let src_ty = if is_half { HwType::U16 } else { HwType::U32 };
                    let mut out = Vec::with_capacity(n);
                    for s in srcs {
                        // Always write SharedFull (`U32`) to avoid QCTDD06363318 half-shared quirk!
                        let sh = self.shader.new_ssa(RegFile::SharedFull, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(sh),
                            Op::ReadFirst {
                                src: Src::Ssa(s),
                                src_ty,
                                dst_ty: HwType::U32,
                            },
                        ));
                        let f = self.shader.new_ssa(dst_file, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(f),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: src_ty,
                                src: Src::Ssa(sh),
                                round: 0,
                            },
                        ));
                        let val = if bits == 1 {
                            self.emit_cat2(
                                Cat2Op::AndB,
                                true,
                                RegFile::Full,
                                HwCond::Lt,
                                Src::Ssa(f),
                                SrcMod::None,
                                Src::ImmI(1),
                                SrcMod::None,
                            )
                        } else {
                            f
                        };
                        out.push(val);
                    }
                    self.set_def(&intr.def, NirVal::Scalars(out));
                }
            }

            nir_intrinsic_read_invocation => {
                let bits = intr.def.bit_size;
                let n = intr.def.num_components as usize;
                let lane_src = intr.get_src(1);
                let lane = if let Some(u) = lane_src.as_uint() {
                    if u < 128 {
                        Src::ImmU(u as u32)
                    } else {
                        let l32 = self.get_def(lane_src.as_def())?.comp(0)?;
                        let lh = self.shader.new_ssa(RegFile::Half, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(lh),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U16,
                                src: Src::Ssa(l32),
                                round: 0,
                            },
                        ));
                        Src::Ssa(lh)
                    }
                } else {
                    let l32 = self.get_def(lane_src.as_def())?.comp(0)?;
                    let lh = self.shader.new_ssa(RegFile::Half, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(lh),
                        Op::Mov {
                            src_ty: HwType::U32,
                            dst_ty: HwType::U16,
                            src: Src::Ssa(l32),
                            round: 0,
                        },
                    ));
                    Src::Ssa(lh)
                };

                if bits == 64 && n == 1 {
                    let (lo, hi) = self.get_def(intr.get_src(0).as_def())?.as_u64()?;
                    let mut out = [lo, hi];
                    for s in &mut out {
                        let sh = self.shader.new_ssa(RegFile::SharedFull, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(sh),
                            Op::Movs {
                                src: Src::Ssa(*s),
                                src_ty: HwType::U32,
                                lane,
                            },
                        ));
                        let f = self.shader.new_ssa(RegFile::Full, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(f),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: HwType::U32,
                                src: Src::Ssa(sh),
                                round: 0,
                            },
                        ));
                        *s = f;
                    }
                    self.set_def(&intr.def, NirVal::U64(out[0], out[1]));
                } else {
                    if bits != 32 && bits != 16 && bits != 8 && bits != 1 {
                        return Err(format!("read_invocation bits={bits}"));
                    }
                    let src_nv = self.get_def(intr.get_src(0).as_def())?;
                    let mut srcs = Vec::with_capacity(n);
                    for c in 0..n {
                        srcs.push(src_nv.comp(c)?);
                    }
                    let is_half = bits == 16 || bits == 8;
                    let dst_file = if is_half { RegFile::Half } else { RegFile::Full };
                    let src_ty = if is_half { HwType::U16 } else { HwType::U32 };
                    let mut out = Vec::with_capacity(n);
                    for s in srcs {
                        // Always write SharedFull (`U32`) to avoid QCTDD06363318_movs_half!
                        let sh = self.shader.new_ssa(RegFile::SharedFull, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(sh),
                            Op::Movs {
                                src: Src::Ssa(s),
                                src_ty,
                                lane,
                            },
                        ));
                        let f = self.shader.new_ssa(dst_file, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(f),
                            Op::Mov {
                                src_ty: HwType::U32,
                                dst_ty: src_ty,
                                src: Src::Ssa(sh),
                                round: 0,
                            },
                        ));
                        let val = if bits == 1 {
                            self.emit_cat2(
                                Cat2Op::AndB,
                                true,
                                RegFile::Full,
                                HwCond::Lt,
                                Src::Ssa(f),
                                SrcMod::None,
                                Src::ImmI(1),
                                SrcMod::None,
                            )
                        } else {
                            f
                        };
                        out.push(val);
                    }
                    self.set_def(&intr.def, NirVal::Scalars(out));
                }
            }

            nir_intrinsic_quad_swap_horizontal
            | nir_intrinsic_quad_swap_vertical
            | nir_intrinsic_quad_swap_diagonal
            | nir_intrinsic_quad_broadcast => {
                let bits = intr.def.bit_size;
                let n = intr.def.num_components as usize;
                let mode = match intr.intrinsic {
                    nir_intrinsic_quad_swap_horizontal => QuadMode::Horiz,
                    nir_intrinsic_quad_swap_vertical => QuadMode::Vert,
                    nir_intrinsic_quad_swap_diagonal => QuadMode::Diag,
                    nir_intrinsic_quad_broadcast => QuadMode::Brcst,
                    _ => unreachable!(),
                };
                if bits == 64 && n == 1 {
                    let lane_opt = if mode == QuadMode::Brcst {
                        Some(Src::Ssa(self.get_def(intr.get_src(1).as_def())?.comp(0)?))
                    } else {
                        None
                    };
                    let (lo, hi) = self.get_def(intr.get_src(0).as_def())?.as_u64()?;
                    let mut out = [lo, hi];
                    for s in &mut out {
                        let dst = self.shader.new_ssa(RegFile::Full, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(dst),
                            Op::QuadShuffle {
                                mode,
                                ty: HwType::U32,
                                src: Src::Ssa(*s),
                                lane: lane_opt,
                            },
                        ));
                        *s = dst;
                    }
                    self.set_def(&intr.def, NirVal::U64(out[0], out[1]));
                } else {
                    if bits != 32 && bits != 16 && bits != 8 && bits != 1 {
                        return Err(format!("quad_shuffle bits={bits}"));
                    }
                    let is_half = bits == 16 || bits == 8;
                    let file = if is_half { RegFile::Half } else { RegFile::Full };
                    let ty = if is_half { HwType::U16 } else { HwType::U32 };
                    let lane_opt = if mode == QuadMode::Brcst {
                        let mut l = self.get_def(intr.get_src(1).as_def())?.comp(0)?;
                        if is_half {
                            let lh = self.shader.new_ssa(RegFile::Half, 1);
                            self.emit(Instr::new(
                                Dst::Ssa(lh),
                                Op::Mov {
                                    src_ty: HwType::U32,
                                    dst_ty: HwType::U16,
                                    src: Src::Ssa(l),
                                    round: 0,
                                },
                            ));
                            l = lh;
                        }
                        Some(Src::Ssa(l))
                    } else {
                        None
                    };
                    let src_nv = self.get_def(intr.get_src(0).as_def())?;
                    let mut srcs = Vec::with_capacity(n);
                    for c in 0..n {
                        srcs.push(src_nv.comp(c)?);
                    }
                    let mut out = Vec::with_capacity(n);
                    for s in srcs {
                        let dst = self.shader.new_ssa(file, 1);
                        self.emit(Instr::new(
                            Dst::Ssa(dst),
                            Op::QuadShuffle {
                                mode,
                                ty,
                                src: Src::Ssa(s),
                                lane: lane_opt,
                            },
                        ));
                        out.push(dst);
                    }
                    self.set_def(&intr.def, NirVal::Scalars(out));
                }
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
                let cs_ptr = unsafe { irn_variant_const_state(self.variant) };
                let pc_base = if self.options.push_consts_type
                    == ir_next_bindings::IR3_PUSH_CONSTS_SHARED_PREAMBLE
                    && !cs_ptr.is_null()
                {
                    (unsafe {
                        (*cs_ptr).allocs.consts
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
                let can_spec = (intr.access() & ACCESS_CAN_SPECULATE) != 0;
                self.set_def(
                    &intr.def,
                    NirVal::Bindless(BindlessDesc {
                        base: desc_set,
                        idx,
                        uniform: true,
                        can_speculate: can_spec,
                    }),
                );
            }

            nir_intrinsic_load_ubo_vec4 => {
                let (bindless, base, ubo_src, ubo_uniform, desc_spec) =
                    match self.resolve_bindless(intr.get_src(0), intr.access()) {
                        Ok(desc) => {
                            self.shader.bindless_ubo = true;
                            (true, desc.base, desc.idx, desc.uniform, desc.can_speculate)
                        }
                        Err(_) => {
                            let s0 = intr.get_src(0);
                            let Some(idx) = (s0.num_components() == 1).then(|| s0.as_uint()).flatten() else {
                                return Err("dynamic bindful load_ubo_vec4".to_string());
                            };
                            (false, 0u8, Src::ImmU(idx as u32), true, true)
                        }
                    };
                let can_speculate =
                    desc_spec || ((intr.access() & ACCESS_CAN_SPECULATE) != 0);
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                let comp_off = intr.component() as u8;
                let (hw_comps, is_u64) = if bits == 64 && n == 1 && comp_off <= 2 {
                    (2u8, true)
                } else if bits == 32 && n <= 4 {
                    (n, false)
                } else {
                    return Err(format!("load_ubo_vec4 bits={bits} n={n} not yet implemented"));
                };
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
                let dst_vec = self.shader.new_ssa(RegFile::Full, hw_comps);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    hw_comps,
                    Op::Ldc {
                        bindless,
                        base,
                        comp_offset: comp_off,
                        comps: hw_comps,
                        ubo: ubo_src,
                        ubo_uniform,
                        offset,
                        u: false,
                        can_speculate,
                    },
                ));
                let splits = self.emit_splits(dst_vec, RegFile::Full, hw_comps);
                if is_u64 {
                    self.set_def(&intr.def, NirVal::U64(splits[0], splits[1]));
                } else {
                    self.set_def(&intr.def, NirVal::Scalars(splits));
                }
            }

            nir_intrinsic_load_ubo => {
                let (bindless, base, ubo_src, ubo_uniform, desc_spec) =
                    match self.resolve_bindless(intr.get_src(0), intr.access()) {
                        Ok(desc) => {
                            self.shader.bindless_ubo = true;
                            (true, desc.base, desc.idx, desc.uniform, desc.can_speculate)
                        }
                        Err(_) => {
                            let s0 = intr.get_src(0);
                            let Some(idx) = (s0.num_components() == 1).then(|| s0.as_uint()).flatten() else {
                                return Err("dynamic bindful load_ubo".to_string());
                            };
                            (false, 0u8, Src::ImmU(idx as u32), true, true)
                        }
                    };
                let can_speculate =
                    desc_spec || ((intr.access() & ACCESS_CAN_SPECULATE) != 0);
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                let (hw_comps, is_u64) = if bits == 64 && n == 1 {
                    (2u8, true)
                } else if bits == 32 && n <= 4 {
                    (n, false)
                } else {
                    return Err(format!("load_ubo bits={bits} n={n} not yet implemented"));
                };
                let off_src = intr.get_src(1);
                let (vec4_off, comp_off) = if let Some(b) = off_src.as_uint() {
                    let v4 = b >> 4;
                    let c = ((b >> 2) & 3) as u8;
                    if (b & 3) != 0 || (c + hw_comps) > 4 {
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
                let dst_vec = self.shader.new_ssa(RegFile::Full, hw_comps);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    hw_comps,
                    Op::Ldc {
                        bindless,
                        base,
                        comp_offset: comp_off,
                        comps: hw_comps,
                        ubo: ubo_src,
                        ubo_uniform,
                        offset: vec4_off,
                        u: false,
                        can_speculate,
                    },
                ));
                let splits = self.emit_splits(dst_vec, RegFile::Full, hw_comps);
                if is_u64 {
                    self.set_def(&intr.def, NirVal::U64(splits[0], splits[1]));
                } else {
                    self.set_def(&intr.def, NirVal::Scalars(splits));
                }
            }

            nir_intrinsic_load_ssbo => {
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                let (file, ty, typed, hw_comps, target_shift, is_u64) = if bits == 64 && n == 1 {
                    (RegFile::Full, HwType::U32, false, 2u8, 2i32, true)
                } else if bits == 8 && n == 1 {
                    // Turnip binds 8-bit SSBOs to the dedicated R8_UINT (+1) descriptor
                    // (typed 1D u16.1 load with byte-element offset).
                    (RegFile::Half, HwType::U16, true, 1u8, 0i32, false)
                } else if (bits == 32 || bits == 16) && n <= 4 {
                    (
                        if bits == 32 { RegFile::Full } else { RegFile::Half },
                        if bits == 32 { HwType::U32 } else { HwType::U16 },
                        false,
                        n,
                        if bits == 32 { 2i32 } else { 1i32 },
                        false,
                    )
                } else {
                    return Err(format!("load_ssbo bits={bits} n={n} not yet implemented"));
                };
                let cur_shift = intr.get_const_index(NIR_INTRINSIC_OFFSET_SHIFT) as i32;
                let elem_off = self.lower_scaled_elem_offset(intr.get_src(1), target_shift, cur_shift)?;
                self.shader.has_ssbo = true;
                self.shader.bindless_ibo = true;

                let dst_vec = self.shader.new_ssa(file, hw_comps);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    hw_comps,
                    Op::LdibB {
                        ty,
                        base: desc.base,
                        typed,
                        dim: 1,
                        comps: hw_comps,
                        uav: desc.idx,
                        uav_uniform: desc.uniform,
                        coord: Src::Ssa(elem_off),
                        imm_offset: 0,
                    },
                ));
                let splits = self.emit_splits(dst_vec, file, hw_comps);
                if is_u64 {
                    self.set_def(&intr.def, NirVal::U64(splits[0], splits[1]));
                } else {
                    self.set_def(&intr.def, NirVal::Scalars(splits));
                }
            }

            nir_intrinsic_store_ssbo => {
                let val_def = intr.get_src(0).as_def();
                let bits = val_def.bit_size;
                let wrmask = intr.write_mask();
                let n = val_def.num_components;
                let desc = self.resolve_bindless(intr.get_src(1), intr.access())?;
                let cur_shift = intr.get_const_index(NIR_INTRINSIC_OFFSET_SHIFT) as i32;
                self.shader.has_ssbo = true;
                self.shader.bindless_ibo = true;
                self.mark_memory_write();

                if bits == 64 && n == 1 && wrmask == 1 {
                    let base_elem = self.lower_scaled_elem_offset(intr.get_src(2), 2, cur_shift)?;
                    let (lo, hi) = self.get_def(val_def)?.as_u64()?;
                    let data_vec = self.emit_collect(vec![lo, hi], RegFile::Full, HwType::U32);
                    self.emit(Instr::new(
                        Dst::None,
                        Op::StibB {
                            ty: HwType::U32,
                            base: desc.base,
                            typed: false,
                            dim: 1,
                            comps: 2,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(base_elem),
                            data: Src::Ssa(data_vec),
                            imm_offset: 0,
                        },
                    ));
                } else if bits == 8 && n == 1 && wrmask == 1 {
                    // Hardware 8-bit SSBO store: mask upper bits to 0xff, then emit
                    // `stib.b.typed.1d.u16.4` on the R8_UINT (+1) descriptor with byte offset!
                    let base_elem = self.lower_scaled_elem_offset(intr.get_src(2), 0, cur_shift)?;
                    let raw = self.get_def(val_def)?.comp(0)?;
                    let masked = self.emit_zext8_to_u16(raw);
                    self.emit(Instr::new(
                        Dst::None,
                        Op::StibB {
                            ty: HwType::U16,
                            base: desc.base,
                            typed: true,
                            dim: 1,
                            comps: 4,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(base_elem),
                            data: Src::Ssa(masked),
                            imm_offset: 0,
                        },
                    ));
                } else {
                    if (bits != 32 && bits != 16) || n > 4 || wrmask == 0 {
                        return Err(format!("store_ssbo bits={bits} n={n} mask={wrmask:#x}"));
                    }
                    let target_shift = if bits == 32 { 2i32 } else { 1i32 };
                    let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                    let ty = if bits == 32 { HwType::U32 } else { HwType::U16 };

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
            }

            nir_intrinsic_load_global
            | nir_intrinsic_load_global_constant
            | nir_intrinsic_load_global_offset
            | nir_intrinsic_load_global_constant_offset => {
                let (mut alo, mut ahi) = self.get_def(intr.get_src(0).as_def())?.as_u64()?;
                let mut imm_off: i32 = 0;
                if matches!(
                    intr.intrinsic,
                    nir_intrinsic_load_global_offset | nir_intrinsic_load_global_constant_offset
                ) {
                    (alo, ahi, imm_off) = self.resolve_global_offset(intr, 1, alo, ahi, 0)?;
                }
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                let (file, ty, sz, is_u64) = if bits == 64 && n == 1 {
                    (RegFile::Full, HwType::U32, 2u8, true)
                } else if (bits == 32 || bits == 16 || bits == 8) && n <= 4 {
                    (
                        if bits == 32 { RegFile::Full } else { RegFile::Half },
                        match bits {
                            32 => HwType::U32,
                            16 => HwType::U16,
                            _ => HwType::U8,
                        },
                        n,
                        false,
                    )
                } else {
                    return Err(format!("load_global bits={bits} n={n}"));
                };
                let addr_vec = self.emit_collect(vec![alo, ahi], RegFile::Full, HwType::U32);
                let dst_vec = self.shader.new_ssa(file, sz);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    sz,
                    Op::Ldg {
                        ty,
                        size: sz,
                        addr: Src::Ssa(addr_vec),
                        offset: imm_off,
                    },
                ));
                let splits = self.emit_splits(dst_vec, file, sz);
                if is_u64 {
                    self.set_def(&intr.def, NirVal::U64(splits[0], splits[1]));
                } else {
                    self.set_def(&intr.def, NirVal::Scalars(splits));
                }
            }

            nir_intrinsic_store_global | nir_intrinsic_store_global_offset => {
                self.mark_memory_write();
                let val_def = intr.get_src(0).as_def();
                let bits = val_def.bit_size;
                let n = val_def.num_components;
                let wrmask = intr.write_mask();
                let (mut alo, mut ahi) = self.get_def(intr.get_src(1).as_def())?.as_u64()?;
                let elem_bytes = (bits / 8) as i32;
                let full_mask = (1u32 << n) - 1;
                let max_delta = if (bits == 32 || bits == 16 || bits == 8)
                    && n <= 4
                    && wrmask != full_mask
                {
                    ((n as i32) - 1).max(0) * elem_bytes
                } else {
                    0
                };
                let mut imm_off: i32 = 0;
                if intr.intrinsic == nir_intrinsic_store_global_offset {
                    (alo, ahi, imm_off) =
                        self.resolve_global_offset(intr, 2, alo, ahi, max_delta)?;
                }
                let addr_vec = self.emit_collect(vec![alo, ahi], RegFile::Full, HwType::U32);
                if bits == 64 && n == 1 && wrmask == 1 {
                    let (lo, hi) = self.get_def(val_def)?.as_u64()?;
                    let data_vec = self.emit_collect(vec![lo, hi], RegFile::Full, HwType::U32);
                    self.emit(Instr::new(
                        Dst::None,
                        Op::Stg {
                            ty: HwType::U32,
                            size: 2,
                            addr: Src::Ssa(addr_vec),
                            data: Src::Ssa(data_vec),
                            offset: imm_off,
                        },
                    ));
                } else if (bits == 32 || bits == 16 || bits == 8) && n <= 4 && wrmask != 0 {
                    let nv = self.get_def(val_def)?;
                    let mut vals = Vec::with_capacity(n as usize);
                    for i in 0..(n as usize) {
                        vals.push(nv.comp(i)?);
                    }
                    let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                    let ty = match bits {
                        32 => HwType::U32,
                        16 => HwType::U16,
                        _ => HwType::U8,
                    };
                    if wrmask == full_mask {
                        let data_vec = self.emit_collect(vals, file, ty);
                        self.emit(Instr::new(
                            Dst::None,
                            Op::Stg {
                                ty,
                                size: n,
                                addr: Src::Ssa(addr_vec),
                                data: Src::Ssa(data_vec),
                                offset: imm_off,
                            },
                        ));
                    } else {
                        for c in 0..(n as usize) {
                            if (wrmask & (1u32 << c)) == 0 {
                                continue;
                            }
                            self.emit(Instr::new(
                                Dst::None,
                                Op::Stg {
                                    ty,
                                    size: 1,
                                    addr: Src::Ssa(addr_vec),
                                    data: Src::Ssa(vals[c]),
                                    offset: imm_off + (c as i32) * elem_bytes,
                                },
                            ));
                        }
                    }
                } else {
                    return Err(format!("store_global bits={bits} n={n} mask={wrmask:#x}"));
                }
            }

            nir_intrinsic_load_shared => {
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                let (file, ty, sz, is_u64) = if bits == 64 && n == 1 {
                    (RegFile::Full, HwType::U32, 2u8, true)
                } else if (bits == 32 || bits == 16 || bits == 8) && n <= 4 {
                    (
                        if bits == 32 { RegFile::Full } else { RegFile::Half },
                        match bits {
                            32 => HwType::U32,
                            16 => HwType::U16,
                            _ => HwType::U8,
                        },
                        n,
                        false,
                    )
                } else {
                    return Err(format!("load_shared bits={bits} n={n}"));
                };
                let mut addr = self.get_def(intr.get_src(0).as_def())?.comp(0)?;
                let mut base_off = intr.base();
                if !(-4096..=4095).contains(&base_off) {
                    let off_imm = self.emit_imm_u32(base_off as u32);
                    addr = self.emit_cat2(
                        Cat2Op::AddU,
                        true,
                        RegFile::Full,
                        HwCond::Lt,
                        Src::Ssa(addr),
                        SrcMod::None,
                        Src::Ssa(off_imm),
                        SrcMod::None,
                    );
                    base_off = 0;
                }
                let dst_vec = self.shader.new_ssa(file, sz);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    sz,
                    Op::Ldl {
                        ty,
                        size: sz,
                        addr: Src::Ssa(addr),
                        offset: base_off,
                    },
                ));
                let splits = self.emit_splits(dst_vec, file, sz);
                if is_u64 {
                    self.set_def(&intr.def, NirVal::U64(splits[0], splits[1]));
                } else {
                    self.set_def(&intr.def, NirVal::Scalars(splits));
                }
            }

            nir_intrinsic_store_shared => {
                let val_def = intr.get_src(0).as_def();
                let bits = val_def.bit_size;
                let n = val_def.num_components;
                let wrmask = intr.write_mask();
                let mut addr = self.get_def(intr.get_src(1).as_def())?.comp(0)?;
                let mut base_off = intr.base();
                let elem_bytes = (bits / 8) as i32;
                let full_mask = (1u32 << n) - 1;
                let max_delta = if (bits == 32 || bits == 16 || bits == 8)
                    && n <= 4
                    && wrmask != full_mask
                {
                    ((n as i32) - 1).max(0) * elem_bytes
                } else {
                    0
                };
                if base_off < -4096 || (base_off as i64) + (max_delta as i64) > 4095 {
                    let off_imm = self.emit_imm_u32(base_off as u32);
                    addr = self.emit_cat2(
                        Cat2Op::AddU,
                        true,
                        RegFile::Full,
                        HwCond::Lt,
                        Src::Ssa(addr),
                        SrcMod::None,
                        Src::Ssa(off_imm),
                        SrcMod::None,
                    );
                    base_off = 0;
                }
                if bits == 64 && n == 1 && wrmask == 1 {
                    let (lo, hi) = self.get_def(val_def)?.as_u64()?;
                    let data_vec = self.emit_collect(vec![lo, hi], RegFile::Full, HwType::U32);
                    self.emit(Instr::new(
                        Dst::None,
                        Op::Stl {
                            ty: HwType::U32,
                            size: 2,
                            addr: Src::Ssa(addr),
                            data: Src::Ssa(data_vec),
                            offset: base_off,
                        },
                    ));
                } else if (bits == 32 || bits == 16 || bits == 8) && n <= 4 && wrmask != 0 {
                    let nv = self.get_def(val_def)?;
                    let mut vals = Vec::with_capacity(n as usize);
                    for i in 0..(n as usize) {
                        vals.push(nv.comp(i)?);
                    }
                    let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                    let ty = match bits {
                        32 => HwType::U32,
                        16 => HwType::U16,
                        _ => HwType::U8,
                    };
                    if wrmask == full_mask {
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
                    } else {
                        for c in 0..(n as usize) {
                            if (wrmask & (1u32 << c)) == 0 {
                                continue;
                            }
                            self.emit(Instr::new(
                                Dst::None,
                                Op::Stl {
                                    ty,
                                    size: 1,
                                    addr: Src::Ssa(addr),
                                    data: Src::Ssa(vals[c]),
                                    offset: base_off + (c as i32) * elem_bytes,
                                },
                            ));
                        }
                    }
                } else {
                    return Err(format!("store_shared bits={bits} n={n} mask={wrmask:#x}"));
                }
            }

            nir_intrinsic_shuffle_xor
            | nir_intrinsic_shuffle_up
            | nir_intrinsic_shuffle_down
            | nir_intrinsic_rotate => {
                let bits = intr.def.bit_size;
                if (bits != 32 && bits != 16 && bits != 1) || intr.def.num_components != 1 {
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
                // Adreno `shfl.rup`/`shfl.rdown` rotate across the full wave, matching
                // NIR `shuffle_up` / `shuffle_down` / `rotate` semantics on A7xx/A8xx!
                let mode = match intr.intrinsic {
                    nir_intrinsic_shuffle_xor => ShflMode::Xor,
                    nir_intrinsic_shuffle_up => ShflMode::Rup,
                    nir_intrinsic_shuffle_down | nir_intrinsic_rotate => ShflMode::Rdown,
                    _ => unreachable!(),
                };
                let is_half = bits == 16;
                let file = if is_half { RegFile::Half } else { RegFile::Full };
                let ty = if is_half { HwType::U16 } else { HwType::U32 };
                let raw = self.shader.new_ssa(file, 1);
                self.emit(Instr::new(
                    Dst::Ssa(raw),
                    Op::Shfl {
                        mode,
                        ty,
                        src: Src::Ssa(src),
                        lane,
                    },
                ));
                let dst = if bits == 1 {
                    // Guard against inactive source lane leaving non-0/1 bits.
                    self.emit_cat2(
                        Cat2Op::AndB,
                        true,
                        RegFile::Full,
                        HwCond::Lt,
                        Src::Ssa(raw),
                        SrcMod::None,
                        Src::ImmI(1),
                        SrcMod::None,
                    )
                } else {
                    raw
                };
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }

            nir_intrinsic_barrier => {
                let exec_scope = intr.execution_scope();
                let mem_scope = intr.memory_scope();
                let mem_modes = intr.memory_modes();
                let mem_sem = intr.memory_semantics();
                let semantics = mem_sem & (NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE);
                let mem_any = (mem_modes
                    & (nir_var_mem_shared | nir_var_mem_ssbo | nir_var_mem_global | nir_var_image))
                    != 0;
                if mem_any && semantics != 0 {
                    let g = (mem_modes & (nir_var_mem_ssbo | nir_var_mem_global | nir_var_image)) != 0;
                    let mut l = (mem_modes & (nir_var_mem_ssbo | nir_var_image)) != 0;
                    let mut r = true;
                    let w = true;
                    let ccinv = self.shader.gpu_gen >= 7
                        && mem_scope > SCOPE_WORKGROUP
                        && (mem_modes & (nir_var_mem_ssbo | nir_var_image)) != 0
                        && (semantics & NIR_MEMORY_ACQUIRE) != 0;
                    if ccinv {
                        // Cross-WG acquire uses `ccinv` after `fence`; `r + l` are redundant.
                        r = false;
                        l = false;
                    }
                    self.emit(Instr::new(
                        Dst::None,
                        Op::Fence { g, l, r, w, ccinv },
                    ));
                }
                if exec_scope >= SCOPE_WORKGROUP
                    && (mem_sem & NIR_MEMORY_CONTROL_ARRIVE_WAIT) != NIR_MEMORY_CONTROL_ARRIVE
                {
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

            nir_intrinsic_ssbo_atomic | nir_intrinsic_ssbo_atomic_swap => {
                let bits = intr.def.bit_size;
                let (aop, signed) = Self::map_atomic_op(intr.atomic_op())?;
                // Adreno A7xx/A8xx hardware only supports 64-bit `cmpxchg` and `xchg`!
                if bits != 32
                    && !(bits == 64 && matches!(aop, AtomicOp::Cmpxchg | AtomicOp::Xchg))
                {
                    return Err(format!("ssbo_atomic unsupported bit_size {bits} op {aop:?}"));
                }
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                self.shader.has_ssbo = true;
                self.shader.bindless_ibo = true;
                self.mark_memory_write();

                let raw_off = self.get_def(intr.get_src(1).as_def())?.comp(0)?;
                let elem_off = self.scale_ssbo_offset(raw_off, intr.offset_shift(), 2);

                if bits == 64 {
                    let d0 = self.emit_imm_u32(0);
                    let d1 = self.emit_imm_u32(0);
                    let (data_vec, data_comps) = if aop == AtomicOp::Cmpxchg {
                        let (clo, chi) = self.get_def(intr.get_src(2).as_def())?.as_u64()?;
                        let (vlo, vhi) = self.get_def(intr.get_src(3).as_def())?.as_u64()?;
                        (
                            self.emit_collect(
                                vec![d0, d1, vlo, vhi, clo, chi],
                                RegFile::Full,
                                HwType::U32,
                            ),
                            6u8,
                        )
                    } else {
                        let (vlo, vhi) = self.get_def(intr.get_src(2).as_def())?.as_u64()?;
                        (
                            self.emit_collect(vec![d0, d1, vlo, vhi], RegFile::Full, HwType::U32),
                            4u8,
                        )
                    };
                    let atom_res = self.shader.new_ssa(RegFile::Full, data_comps);
                    self.emit(Instr::with_comps(
                        Dst::Ssa(atom_res),
                        data_comps,
                        Op::AtomicB {
                            op: aop,
                            ty: AtomicType::U64,
                            base: desc.base,
                            typed: false,
                            dim: 1,
                            comps: 1,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(elem_off),
                            coord_comps: 1,
                            data: Src::Ssa(data_vec),
                            data_comps,
                        },
                    ));
                    let olo = self.shader.new_ssa(RegFile::Full, 1);
                    let ohi = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(Dst::Ssa(olo), Op::Split { src: Src::Ssa(atom_res), comp: 0 }));
                    self.emit(Instr::new(Dst::Ssa(ohi), Op::Split { src: Src::Ssa(atom_res), comp: 1 }));
                    self.set_def(&intr.def, NirVal::U64(olo, ohi));
                } else {
                    let dummy = self.emit_imm_u32(0);
                    // Adreno `atomic.b.*`: src1 = (dummy/dst, data) or (dummy/dst, swap_val, compare).
                    let (data_vec, data_comps) = if aop == AtomicOp::Cmpxchg {
                        let cmp = self.get_def(intr.get_src(2).as_def())?.comp(0)?;
                        let val = self.get_def(intr.get_src(3).as_def())?.comp(0)?;
                        (self.emit_collect(vec![dummy, val, cmp], RegFile::Full, HwType::U32), 3u8)
                    } else {
                        let val = self.get_def(intr.get_src(2).as_def())?.comp(0)?;
                        (self.emit_collect(vec![dummy, val], RegFile::Full, HwType::U32), 2u8)
                    };

                    let atom_res = self.shader.new_ssa(RegFile::Full, data_comps);
                    self.emit(Instr::with_comps(
                        Dst::Ssa(atom_res),
                        data_comps,
                        Op::AtomicB {
                            op: aop,
                            ty: if signed { AtomicType::S32 } else { AtomicType::U32 },
                            base: desc.base,
                            typed: false,
                            dim: 1,
                            comps: 1,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(elem_off),
                            coord_comps: 1,
                            data: Src::Ssa(data_vec),
                            data_comps,
                        },
                    ));
                    let out = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(out),
                        Op::Split {
                            src: Src::Ssa(atom_res),
                            comp: 0,
                        },
                    ));
                    self.set_def(&intr.def, NirVal::Scalars(vec![out]));
                }
            }

            nir_intrinsic_shared_atomic | nir_intrinsic_shared_atomic_swap => {
                let bits = intr.def.bit_size;
                if bits != 32 {
                    return Err(format!("shared_atomic unsupported bit_size {bits}"));
                }
                let (aop, signed) = Self::map_atomic_op(intr.atomic_op())?;
                let mut addr = self.get_def(intr.get_src(0).as_def())?.comp(0)?;
                let base_off = intr.base();
                if base_off != 0 {
                    let off_src = if (-1024..=1023).contains(&base_off) {
                        Src::ImmI(base_off)
                    } else {
                        Src::Ssa(self.emit_imm_u32(base_off as u32))
                    };
                    addr = self.emit_cat2(
                        Cat2Op::AddU,
                        true,
                        RegFile::Full,
                        HwCond::Lt,
                        Src::Ssa(addr),
                        SrcMod::None,
                        off_src,
                        SrcMod::None,
                    );
                }
                let (data, data_comps) = if aop == AtomicOp::Cmpxchg {
                    let cmp = self.get_def(intr.get_src(1).as_def())?.comp(0)?;
                    let val = self.get_def(intr.get_src(2).as_def())?.comp(0)?;
                    (self.emit_collect(vec![val, cmp], RegFile::Full, HwType::U32), 2u8)
                } else {
                    (self.get_def(intr.get_src(1).as_def())?.comp(0)?, 1u8)
                };
                let dst = self.shader.new_ssa(RegFile::Full, 1);
                self.emit(Instr::new(
                    Dst::Ssa(dst),
                    Op::AtomicL {
                        op: aop,
                        ty: if signed { HwType::S32 } else { HwType::U32 },
                        addr: Src::Ssa(addr),
                        data: Src::Ssa(data),
                        data_comps,
                    },
                ));
                self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
            }

            nir_intrinsic_global_atomic | nir_intrinsic_global_atomic_swap => {
                let bits = intr.def.bit_size;
                let (aop, signed) = Self::map_atomic_op(intr.atomic_op())?;
                if bits != 32
                    && !(bits == 64 && matches!(aop, AtomicOp::Cmpxchg | AtomicOp::Xchg))
                {
                    return Err(format!("global_atomic unsupported bit_size {bits} op {aop:?}"));
                }
                self.mark_memory_write();
                let (alo, ahi) = self.get_def(intr.get_src(0).as_def())?.as_u64()?;
                let addr_vec = self.emit_collect(vec![alo, ahi], RegFile::Full, HwType::U32);
                if bits == 64 {
                    let (data, data_comps) = if aop == AtomicOp::Cmpxchg {
                        let (clo, chi) = self.get_def(intr.get_src(1).as_def())?.as_u64()?;
                        let (vlo, vhi) = self.get_def(intr.get_src(2).as_def())?.as_u64()?;
                        (
                            self.emit_collect(vec![vlo, vhi, clo, chi], RegFile::Full, HwType::U32),
                            4u8,
                        )
                    } else {
                        let (vlo, vhi) = self.get_def(intr.get_src(1).as_def())?.as_u64()?;
                        (self.emit_collect(vec![vlo, vhi], RegFile::Full, HwType::U32), 2u8)
                    };
                    let dst = self.shader.new_ssa(RegFile::Full, 2);
                    self.emit(Instr::with_comps(
                        Dst::Ssa(dst),
                        2,
                        Op::AtomicG {
                            op: aop,
                            ty: AtomicType::U64,
                            addr: Src::Ssa(addr_vec),
                            data: Src::Ssa(data),
                            data_comps,
                        },
                    ));
                    let splits = self.emit_splits(dst, RegFile::Full, 2);
                    self.set_def(&intr.def, NirVal::U64(splits[0], splits[1]));
                } else {
                    let (data, data_comps) = if aop == AtomicOp::Cmpxchg {
                        let cmp = self.get_def(intr.get_src(1).as_def())?.comp(0)?;
                        let val = self.get_def(intr.get_src(2).as_def())?.comp(0)?;
                        (self.emit_collect(vec![val, cmp], RegFile::Full, HwType::U32), 2u8)
                    } else {
                        (self.get_def(intr.get_src(1).as_def())?.comp(0)?, 1u8)
                    };
                    let dst = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(dst),
                        Op::AtomicG {
                            op: aop,
                            ty: if signed { AtomicType::S32 } else { AtomicType::U32 },
                            addr: Src::Ssa(addr_vec),
                            data: Src::Ssa(data),
                            data_comps,
                        },
                    ));
                    self.set_def(&intr.def, NirVal::Scalars(vec![dst]));
                }
            }

            nir_intrinsic_bindless_image_load => {
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                if (bits != 32 && bits != 16 && !(bits == 64 && n == 1)) || n > 4 {
                    return Err(format!("bindless_image_load bits={bits} n={n}"));
                }
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                self.shader.bindless_ibo = true;
                let ncoords = Self::image_coord_comps(intr.image_dim(), intr.image_array())?;
                let coord_nv = self.get_def(intr.get_src(1).as_def())?;
                let mut coords = Vec::with_capacity(ncoords as usize);
                for c in 0..(ncoords as usize) {
                    coords.push(coord_nv.comp(c)?);
                }
                let coord_vec = self.emit_collect(coords, RegFile::Full, HwType::U32);
                if bits == 64 {
                    let dst_vec = self.shader.new_ssa(RegFile::Full, 2);
                    self.emit(Instr::with_comps(
                        Dst::Ssa(dst_vec),
                        2,
                        Op::LdibB {
                            ty: HwType::U32,
                            base: desc.base,
                            typed: true,
                            dim: ncoords,
                            comps: 2,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(coord_vec),
                            imm_offset: 0,
                        },
                    ));
                    let splits = self.emit_splits(dst_vec, RegFile::Full, 2);
                    self.set_def(&intr.def, NirVal::U64(splits[0], splits[1]));
                } else {
                    let ty = Self::hw_type_from_alu(intr.dest_type(), bits)?;
                    let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                    let dst_vec = self.shader.new_ssa(file, n);
                    self.emit(Instr::with_comps(
                        Dst::Ssa(dst_vec),
                        n,
                        Op::LdibB {
                            ty,
                            base: desc.base,
                            typed: true,
                            dim: ncoords,
                            comps: n,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(coord_vec),
                            imm_offset: 0,
                        },
                    ));
                    let splits = self.emit_splits(dst_vec, file, n);
                    self.set_def(&intr.def, NirVal::Scalars(splits));
                }
            }

            nir_intrinsic_bindless_image_store => {
                let val_def = intr.get_src(3).as_def();
                let bits = val_def.bit_size;
                if bits != 32 && bits != 16 && bits != 64 {
                    return Err(format!("bindless_image_store bits={bits}"));
                }
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                self.shader.bindless_ibo = true;
                self.mark_memory_write();
                let ncoords = Self::image_coord_comps(intr.image_dim(), intr.image_array())?;
                let coord_nv = self.get_def(intr.get_src(1).as_def())?;
                let mut coords = Vec::with_capacity(ncoords as usize);
                for c in 0..(ncoords as usize) {
                    coords.push(coord_nv.comp(c)?);
                }
                let coord_vec = self.emit_collect(coords, RegFile::Full, HwType::U32);
                if bits == 64 {
                    let (lo, hi) = self.get_def(val_def)?.as_u64()?;
                    let data_vec = self.emit_collect(vec![lo, hi], RegFile::Full, HwType::U32);
                    self.emit(Instr::new(
                        Dst::None,
                        Op::StibB {
                            ty: HwType::U32,
                            base: desc.base,
                            typed: true,
                            dim: ncoords,
                            comps: 2,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(coord_vec),
                            data: Src::Ssa(data_vec),
                            imm_offset: 0,
                        },
                    ));
                } else {
                    let ncomp = Self::format_num_comps(intr.get_const_index(NIR_INTRINSIC_FORMAT))
                        .min(val_def.num_components);
                    let vals: Vec<SsaId> = {
                        let nv = self.get_def(val_def)?;
                        let mut v = Vec::with_capacity(ncomp as usize);
                        for c in 0..(ncomp as usize) {
                            v.push(nv.comp(c)?);
                        }
                        v
                    };
                    let ty = Self::hw_type_from_alu(intr.src_type(), bits)?;
                    let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                    let data_vec = self.emit_collect(vals, file, ty);
                    self.emit(Instr::new(
                        Dst::None,
                        Op::StibB {
                            ty,
                            base: desc.base,
                            typed: true,
                            dim: ncoords,
                            comps: ncomp,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(coord_vec),
                            data: Src::Ssa(data_vec),
                            imm_offset: 0,
                        },
                    ));
                }
            }

            nir_intrinsic_bindless_image_atomic | nir_intrinsic_bindless_image_atomic_swap => {
                let bits = intr.def.bit_size;
                let (aop, signed) = Self::map_atomic_op(intr.atomic_op())?;
                if bits != 32
                    && !(bits == 64 && matches!(aop, AtomicOp::Cmpxchg | AtomicOp::Xchg))
                {
                    return Err(format!("bindless_image_atomic unsupported bits={bits} op={aop:?}"));
                }
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                self.shader.bindless_ibo = true;
                self.mark_memory_write();
                let ncoords = Self::image_coord_comps(intr.image_dim(), intr.image_array())?;
                let coord_nv = self.get_def(intr.get_src(1).as_def())?;
                let mut coords = Vec::with_capacity(ncoords as usize);
                for c in 0..(ncoords as usize) {
                    coords.push(coord_nv.comp(c)?);
                }
                let coord_vec = self.emit_collect(coords, RegFile::Full, HwType::U32);
                if bits == 64 {
                    let d0 = self.emit_imm_u32(0);
                    let d1 = self.emit_imm_u32(0);
                    let (data_vec, data_comps) = if aop == AtomicOp::Cmpxchg {
                        let (clo, chi) = self.get_def(intr.get_src(3).as_def())?.as_u64()?;
                        let (vlo, vhi) = self.get_def(intr.get_src(4).as_def())?.as_u64()?;
                        (
                            self.emit_collect(
                                vec![d0, d1, vlo, vhi, clo, chi],
                                RegFile::Full,
                                HwType::U32,
                            ),
                            6u8,
                        )
                    } else {
                        let (vlo, vhi) = self.get_def(intr.get_src(3).as_def())?.as_u64()?;
                        (
                            self.emit_collect(vec![d0, d1, vlo, vhi], RegFile::Full, HwType::U32),
                            4u8,
                        )
                    };
                    let atom_res = self.shader.new_ssa(RegFile::Full, data_comps);
                    self.emit(Instr::with_comps(
                        Dst::Ssa(atom_res),
                        data_comps,
                        Op::AtomicB {
                            op: aop,
                            ty: AtomicType::U64,
                            base: desc.base,
                            typed: true,
                            dim: ncoords,
                            comps: 2,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(coord_vec),
                            coord_comps: ncoords,
                            data: Src::Ssa(data_vec),
                            data_comps,
                        },
                    ));
                    let olo = self.shader.new_ssa(RegFile::Full, 1);
                    let ohi = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(Dst::Ssa(olo), Op::Split { src: Src::Ssa(atom_res), comp: 0 }));
                    self.emit(Instr::new(Dst::Ssa(ohi), Op::Split { src: Src::Ssa(atom_res), comp: 1 }));
                    self.set_def(&intr.def, NirVal::U64(olo, ohi));
                } else {
                    let dummy = self.emit_imm_u32(0);
                    let (data_vec, data_comps) = if aop == AtomicOp::Cmpxchg {
                        let cmp = self.get_def(intr.get_src(3).as_def())?.comp(0)?;
                        let val = self.get_def(intr.get_src(4).as_def())?.comp(0)?;
                        (self.emit_collect(vec![dummy, val, cmp], RegFile::Full, HwType::U32), 3u8)
                    } else {
                        let val = self.get_def(intr.get_src(3).as_def())?.comp(0)?;
                        (self.emit_collect(vec![dummy, val], RegFile::Full, HwType::U32), 2u8)
                    };
                    let atom_res = self.shader.new_ssa(RegFile::Full, data_comps);
                    self.emit(Instr::with_comps(
                        Dst::Ssa(atom_res),
                        data_comps,
                        Op::AtomicB {
                            op: aop,
                            ty: if signed { AtomicType::S32 } else { AtomicType::U32 },
                            base: desc.base,
                            typed: true,
                            dim: ncoords,
                            comps: 1,
                            uav: desc.idx,
                            uav_uniform: desc.uniform,
                            coord: Src::Ssa(coord_vec),
                            coord_comps: ncoords,
                            data: Src::Ssa(data_vec),
                            data_comps,
                        },
                    ));
                    let out = self.shader.new_ssa(RegFile::Full, 1);
                    self.emit(Instr::new(
                        Dst::Ssa(out),
                        Op::Split {
                            src: Src::Ssa(atom_res),
                            comp: 0,
                        },
                    ));
                    self.set_def(&intr.def, NirVal::Scalars(vec![out]));
                }
            }

            nir_intrinsic_bindless_image_size => {
                let n = intr.def.num_components;
                if n > 3 {
                    return Err(format!("bindless_image_size n={n}"));
                }
                let desc = self.resolve_bindless(intr.get_src(0), intr.access())?;
                self.shader.bindless_ibo = true;
                let dst_vec = self.shader.new_ssa(RegFile::Full, 3);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    3,
                    Op::ResinfoB {
                        ty: HwType::U32,
                        base: desc.base,
                        typed: false,
                        dim: n,
                        comps: 1,
                        uav: desc.idx,
                        uav_uniform: desc.uniform,
                    },
                ));
                let mut splits = self.emit_splits(dst_vec, RegFile::Full, 3);
                splits.truncate(n as usize);
                self.set_def(&intr.def, NirVal::Scalars(splits));
            }

            nir_intrinsic_load_scratch => {
                let bits = intr.def.bit_size;
                let n = intr.def.num_components;
                let (file, ty, sz, is_u64) = if bits == 64 && n == 1 {
                    (RegFile::Full, HwType::U32, 2u8, true)
                } else if (bits == 32 || bits == 16 || bits == 8) && n <= 4 {
                    (
                        if bits == 32 { RegFile::Full } else { RegFile::Half },
                        match bits {
                            32 => HwType::U32,
                            16 => HwType::U16,
                            _ => HwType::U8,
                        },
                        n,
                        false,
                    )
                } else {
                    return Err(format!("load_scratch bits={bits} n={n}"));
                };
                let addr = self.get_def(intr.get_src(0).as_def())?.comp(0)?;
                let dst_vec = self.shader.new_ssa(file, sz);
                self.emit(Instr::with_comps(
                    Dst::Ssa(dst_vec),
                    sz,
                    Op::Ldp {
                        ty,
                        size: sz,
                        addr: Src::Ssa(addr),
                        offset: 0,
                    },
                ));
                let splits = self.emit_splits(dst_vec, file, sz);
                if is_u64 {
                    self.set_def(&intr.def, NirVal::U64(splits[0], splits[1]));
                } else {
                    self.set_def(&intr.def, NirVal::Scalars(splits));
                }
            }

            nir_intrinsic_store_scratch => {
                let val_def = intr.get_src(0).as_def();
                let bits = val_def.bit_size;
                let n = val_def.num_components;
                let wrmask = intr.write_mask();
                let addr = self.get_def(intr.get_src(1).as_def())?.comp(0)?;
                if bits == 64 && n == 1 && wrmask == 1 {
                    let (lo, hi) = self.get_def(val_def)?.as_u64()?;
                    let data_vec = self.emit_collect(vec![lo, hi], RegFile::Full, HwType::U32);
                    self.emit(Instr::new(
                        Dst::None,
                        Op::Stp {
                            ty: HwType::U32,
                            size: 2,
                            addr: Src::Ssa(addr),
                            data: Src::Ssa(data_vec),
                            offset: 0,
                        },
                    ));
                } else if (bits == 32 || bits == 16 || bits == 8) && n <= 4 && wrmask != 0 {
                    let vals: Vec<SsaId> = {
                        let nv = self.get_def(val_def)?;
                        let mut v = Vec::with_capacity(n as usize);
                        for c in 0..(n as usize) {
                            v.push(nv.comp(c)?);
                        }
                        v
                    };
                    let file = if bits == 32 { RegFile::Full } else { RegFile::Half };
                    let ty = match bits {
                        32 => HwType::U32,
                        16 => HwType::U16,
                        _ => HwType::U8,
                    };
                    let elem_bytes = (bits / 8) as i32;
                    let full_mask = (1u32 << n) - 1;
                    if wrmask == full_mask {
                        let data_vec = self.emit_collect(vals, file, ty);
                        self.emit(Instr::new(
                            Dst::None,
                            Op::Stp {
                                ty,
                                size: n,
                                addr: Src::Ssa(addr),
                                data: Src::Ssa(data_vec),
                                offset: 0,
                            },
                        ));
                    } else {
                        for c in 0..(n as usize) {
                            if (wrmask & (1u32 << c)) == 0 {
                                continue;
                            }
                            self.emit(Instr::new(
                                Dst::None,
                                Op::Stp {
                                    ty,
                                    size: 1,
                                    addr: Src::Ssa(addr),
                                    data: Src::Ssa(vals[c]),
                                    offset: (c as i32) * elem_bytes,
                                },
                            ));
                        }
                    }
                } else {
                    return Err(format!("store_scratch bits={bits} n={n} mask={wrmask:#x}"));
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
                            8 => self.emit_imm_u16(unsafe { vals[c].u8_ } as u16),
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
                        let ssa = if bits == 16 || bits == 8 {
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
            } else if let Some(tex) = instr.as_tex() {
                self.lower_tex(tex)?;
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
                    nir_jump_return | nir_jump_abort => {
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

pub fn lower_shader(
    compiler: &ir3_compiler,
    nir: &nir_shader,
    variant: &mut ir3_shader_variant,
    options: &ir3_shader_options,
    gpu_gen: u32,
    name: String,
) -> Result<Shader, String> {
    let entry = nir.get_entrypoint().ok_or("no NIR entrypoint")?;
    let stage = nir.info.stage();
    let binning_pass = variant.binning_pass;

    let mut shader = Shader::new(gpu_gen, name);
    shader.stage = stage;
    shader.pvtmem_size = nir.scratch_size;
    shader.num_samp = 0;
    shader.writes_memory = nir.info.writes_memory();
    if stage == MESA_SHADER_FRAGMENT {
        let fs_info = unsafe { &nir.info.__bindgen_anon_1.fs };
        let early_z =
            fs_info.early_fragment_tests() || fs_info.early_and_late_fragment_tests();
        shader.early_fragment_tests = early_z;
        if !early_z && shader.writes_memory {
            shader.no_earlyz = true;
        }
        if fs_info.needs_coarse_quad_helper_invocations() {
            shader.need_pixlod = true;
        }
        if fs_info.needs_full_quad_helper_invocations() {
            shader.need_full_quad = true;
            shader.need_pixlod = true;
        }
    }

    let mut blocks_map = HashMap::new();
    let mut first_bid = None;
    let mut last_bid = None;
    for nb in entry.iter_blocks() {
        let bid = shader.new_block();
        if first_bid.is_none() {
            first_bid = Some(bid);
        }
        last_bid = Some(bid);
        blocks_map.insert(nb as *const nir_block as usize, bid);
    }
    let entry_block = first_bid.ok_or("empty NIR function")?;
    let fallback_exit = last_bid.unwrap_or(entry_block);

    let fc_mode = nir.info.float_controls_execution_mode;
    let rtz_f16 = (fc_mode & compiler::bindings::FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16) != 0;
    let rtz_f32 = (fc_mode & compiler::bindings::FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32) != 0;

    let mut ctx = LowerCtx {
        shader,
        compiler,
        variant,
        options,
        stage,
        binning_pass,
        rtz_f16,
        rtz_f32,
        dp_base_dwords: None,
        defs: HashMap::with_capacity(256),
        blocks: blocks_map,
        pending_phis: Vec::new(),
        cur_block: entry_block,
        loop_stack: Vec::new(),
        local_id_ssa: None,
        wg_id_ssa: None,
        entry_block,
        next_input_full_reg: 0,
        vs_inputs: HashMap::new(),
        scalar_sysvals: HashMap::new(),
        fs_bary_sysvals: HashMap::new(),
        bary_def_vec: HashMap::new(),
        fs_varyings: HashMap::new(),
        fs_frag_coord: None,
        fs_front_face: None,
        output_files: HashMap::new(),
        output_written_mask: HashMap::new(),
        output_defs: HashMap::new(),
    };

    // Pre-scan & assign fixed hardware input registers for VS / FS before lowering body.
    ctx.prescan_stage_inputs(entry)?;

    let exit_bid = match ctx.lower_cf_list(entry.iter_body(), None)? {
        Some(last) => {
            if !ctx.block_is_terminated(last) {
                ctx.emit_in(last, Instr::new(Dst::None, Op::End));
            }
            last
        }
        None => fallback_exit,
    };

    ctx.resolve_pending_phis()?;
    ctx.emit_stage_outputs(exit_bid)?;
    Ok(ctx.shader)
}
