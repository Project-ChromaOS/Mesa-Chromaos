// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: A7xx / A8xx hardware ISA operand helpers wrapping the XML-generated
// `isa_gen` module (generated from src/freedreno/isa/ir3.xml).

use crate::ir::{Reg, RegFile, SrcMod};
pub use crate::isa_gen::*;

/// Hardware special register encodings (Adreno A7xx/A8xx 8-bit GPR encoding).
pub const HW_REG_A0_X: u32 = 61 * 4;
pub const HW_REG_A1_X: u32 = 61 * 4 + 1;
pub const HW_REG_P0_X: u32 = 62 * 4;
pub const HW_REG_UNUSED: u32 = 63 * 4;

/// Encode a GPR/Shared/Pred/Addr physical register to its 8-bit hardware ID.
#[inline(always)]
pub fn hw_reg_id(r: Reg) -> u32 {
    match r.file {
        RegFile::Full | RegFile::Half => {
            debug_assert!(r.idx < 48 * 4, "GPR reg out of range: {:?}", r);
            r.idx as u32
        }
        RegFile::SharedFull | RegFile::SharedHalf => {
            debug_assert!(
                r.idx >= 48 * 4 && r.idx < 64 * 4,
                "Shared reg out of range: {:?}",
                r
            );
            r.idx as u32
        }
        RegFile::Pred => {
            debug_assert!(r.idx < 4, "Pred comp out of range: {:?}", r);
            HW_REG_P0_X + r.idx as u32
        }
        RegFile::Addr => {
            debug_assert!(r.idx < 2, "Addr reg out of range: {:?}", r);
            HW_REG_A0_X + r.idx as u32
        }
    }
}

/// Encode `#reg-gpr` (8 bits) via XML-generated `SubRegGpr`.
#[inline(always)]
pub fn enc_reg_gpr(r: Reg) -> u32 {
    let id = hw_reg_id(r);
    SubRegGpr {
        gpr: id >> 2,
        swiz: id & 3,
    }
    .encode()
}

/// Encode `#dst-gpr-cat2` (8 bits) via XML-generated `SubDstGprCat2`.
#[inline(always)]
pub fn enc_dst_cat2(r: Reg) -> u32 {
    let id = hw_reg_id(r);
    SubDstGprCat2 {
        gpr: id >> 2,
        swiz: id & 3,
    }
    .encode()
}

/// Encode `#reg-const` (11 bits) via XML-generated `SubRegConst`.
#[inline(always)]
pub fn enc_reg_const(const_comp: u16) -> u32 {
    let id = const_comp as u32;
    SubRegConst {
        const_: id >> 2,
        swiz: id & 3,
    }
    .encode()
}

#[inline(always)]
pub fn src_mod_to_absneg(m: SrcMod) -> u32 {
    match m {
        SrcMod::None => IsaAbsneg::Val0 as u32,
        SrcMod::Neg | SrcMod::Not => IsaAbsneg::Neg as u32,
        SrcMod::Abs => IsaAbsneg::Abs as u32,
        SrcMod::AbsNeg => IsaAbsneg::Absneg as u32,
    }
}

/// Encode Cat2/Cat4 `#multisrc` GPR operand (16 bits).
#[inline(always)]
pub fn enc_multisrc_gpr(r: Reg, last: bool, m: SrcMod) -> u32 {
    SubMultisrcGpr {
        src: enc_reg_gpr(r),
        last,
        absneg: src_mod_to_absneg(m),
    }
    .encode()
}

/// Encode Cat2/Cat4 `#multisrc` 11-bit signed immediate operand (16 bits).
#[inline(always)]
pub fn enc_multisrc_imm(imm: i32, m: SrcMod) -> u32 {
    debug_assert!((-1024..=1023).contains(&imm), "imm11 out of range: {imm}");
    SubMultisrcImmed {
        immed: imm,
        absneg: src_mod_to_absneg(m),
    }
    .encode()
}

/// Encode Cat2/Cat4 `#multisrc` constant-register operand (16 bits).
#[inline(always)]
pub fn enc_multisrc_const(c: u16, m: SrcMod) -> u32 {
    SubMultisrcConst {
        src: enc_reg_const(c),
        absneg: src_mod_to_absneg(m),
    }
    .encode()
}

/// Encode Cat2/Cat4 `#multisrc` float lookup-table (`#flut`) immediate (16 bits).
#[inline(always)]
pub fn enc_multisrc_flut(idx: u8, full: bool, m: SrcMod) -> u32 {
    if full {
        SubMultisrcImmedFlutFull {
            immed: idx as u32,
            absneg: src_mod_to_absneg(m),
        }
        .encode()
    } else {
        SubMultisrcImmedFlutHalf {
            immed: idx as u32,
            absneg: src_mod_to_absneg(m),
        }
        .encode()
    }
}

/// Encode Cat3 `#cat3-src` GPR operand (13 bits).
#[inline(always)]
pub fn enc_cat3_gpr(r: Reg, last: bool) -> u32 {
    SubCat3SrcGpr {
        src: enc_reg_gpr(r),
        last,
    }
    .encode()
}

/// Encode Cat3 `#cat3-src` constant-register operand (13 bits).
#[inline(always)]
pub fn enc_cat3_const(c: u16) -> u32 {
    let id = c as u32;
    SubCat3SrcConstOrImmed {
        immed: 0,
        const_: id >> 2,
        swiz: id & 3,
    }
    .encode()
}

/// Encode Cat3 `#cat3-src-flut` operand (Gen8+ only, 13 bits).
#[inline(always)]
pub fn enc_cat3_flut(idx: u8, half: bool) -> u32 {
    SubCat3SrcFlut {
        immed: idx as u32,
        half,
    }
    .encode()
}

/// Cat1/Cat6 hardware `#type` codes (validated against XML `IsaType`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HwType {
    F16 = IsaType::F16 as u32,
    F32 = IsaType::F32 as u32,
    U16 = IsaType::U16 as u32,
    U32 = IsaType::U32 as u32,
    S16 = IsaType::S16 as u32,
    S32 = IsaType::S32 as u32,
    U8 = IsaType::U8 as u32,
    U8_32 = IsaType::U832 as u32,
}

impl HwType {
    #[inline(always)]
    pub fn is_half(self) -> bool {
        matches!(self, HwType::F16 | HwType::U16 | HwType::S16 | HwType::U8)
    }
}

/// Cat2 `#cond` comparison codes (from XML `IsaCond`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HwCond {
    Lt = IsaCond::Lt as u32,
    Le = IsaCond::Le as u32,
    Gt = IsaCond::Gt as u32,
    Ge = IsaCond::Ge as u32,
    Eq = IsaCond::Eq as u32,
    Ne = IsaCond::Ne as u32,
}
