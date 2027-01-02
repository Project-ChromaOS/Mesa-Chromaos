// Copyright (C) 2026 Project-ChromaOS
// SPDX-License-Identifier: GPL-3.0-or-later
//
// IR-Next: Pure SSA Machine IR for Adreno A7xx / A8xx.
//
// Design principles:
// - Dense arena-indexed storage (no intrusive linked lists, zero pointer chasing).
// - Register file (`Full` / `Half` / `SharedFull` / `SharedHalf` / `Pred` / `Addr`)
//   is strictly tracked per SSA definition.
// - Explicit separation of virtual SSA (`Src::Ssa`) vs allocated physical (`Src::Reg`).
// - Native A7xx/A8xx instruction categories (`Cat0..Cat7`) with clean Display printing.

use std::fmt;

use crate::isa::{HwCond, HwType, IsaTypeAtomic};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SsaId(pub u32);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RegFile {
    /// 32-bit per-fiber GPR: `r0.x..r47.w` (hw regid 0..191)
    Full,
    /// 16-bit per-fiber GPR: `hr0.x..hr47.w` (hw regid 0..191; shares RF 2:1 with Full)
    Half,
    /// 32-bit per-wave shared GPR: `r48.x..r63.w` (hw regid 192..255)
    SharedFull,
    /// 16-bit per-wave shared GPR: `hr48.x..hr63.w` (hw regid 192..255)
    SharedHalf,
    /// Predicate register: `p0.x..p0.w` (idx 0..3 -> hw regid 248..251)
    Pred,
    /// Address register: `a0.x` (idx 0 -> 244), `a1.x` (idx 1 -> 245)
    Addr,
}

impl RegFile {
    #[inline(always)]
    pub fn is_half(self) -> bool {
        matches!(self, RegFile::Half | RegFile::SharedHalf)
    }

    #[inline(always)]
    pub fn is_shared(self) -> bool {
        matches!(self, RegFile::SharedFull | RegFile::SharedHalf)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Reg {
    pub file: RegFile,
    pub idx: u16,
}

impl Reg {
    #[inline(always)]
    pub const fn full(idx: u16) -> Self {
        Self { file: RegFile::Full, idx }
    }

    #[inline(always)]
    pub const fn half(idx: u16) -> Self {
        Self { file: RegFile::Half, idx }
    }

    #[inline(always)]
    pub const fn shared_full(idx: u16) -> Self {
        Self { file: RegFile::SharedFull, idx }
    }

    #[inline(always)]
    pub const fn pred(comp: u16) -> Self {
        Self { file: RegFile::Pred, idx: comp }
    }

    #[inline(always)]
    pub const fn offset(self, delta: u16) -> Self {
        Self { file: self.file, idx: self.idx + delta }
    }
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SWIZ: [char; 4] = ['x', 'y', 'z', 'w'];
        match self.file {
            RegFile::Full | RegFile::SharedFull => {
                write!(f, "r{}.{}", self.idx >> 2, SWIZ[(self.idx & 3) as usize])
            }
            RegFile::Half | RegFile::SharedHalf => {
                write!(f, "hr{}.{}", self.idx >> 2, SWIZ[(self.idx & 3) as usize])
            }
            RegFile::Pred => write!(f, "p0.{}", SWIZ[(self.idx & 3) as usize]),
            RegFile::Addr => write!(f, "a{}.x", self.idx),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum SrcMod {
    #[default]
    None,
    Neg,
    Abs,
    AbsNeg,
    Not,
}

impl SrcMod {
    #[inline(always)]
    pub fn has_neg(self) -> bool {
        matches!(self, SrcMod::Neg | SrcMod::AbsNeg)
    }

    #[inline(always)]
    pub fn has_abs(self) -> bool {
        matches!(self, SrcMod::Abs | SrcMod::AbsNeg)
    }

    #[inline(always)]
    pub fn combine_neg(self) -> Self {
        match self {
            SrcMod::None => SrcMod::Neg,
            SrcMod::Neg => SrcMod::None,
            SrcMod::Abs => SrcMod::AbsNeg,
            SrcMod::AbsNeg => SrcMod::Abs,
            SrcMod::Not => SrcMod::Not,
        }
    }

    #[inline(always)]
    pub fn combine_abs(self) -> Self {
        match self {
            SrcMod::None | SrcMod::Neg => SrcMod::Abs,
            SrcMod::Abs | SrcMod::AbsNeg => SrcMod::Abs,
            SrcMod::Not => SrcMod::Not,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Src {
    Ssa(SsaId),
    Reg(Reg),
    ImmU(u32),
    ImmI(i32),
    /// Adreno hardware float lookup-table immediate (`#flut`, 0..=11: 0.0, 0.5, 1.0, 2.0, ...).
    Flut(u8),
    /// Constant register `cN.comp` indexed by scalar component (`N * 4 + comp`).
    Const(u16),
    Undef,
}

impl Src {
    #[inline(always)]
    pub fn as_ssa(self) -> Option<SsaId> {
        if let Src::Ssa(id) = self { Some(id) } else { None }
    }

    #[inline(always)]
    pub fn as_reg(self) -> Option<Reg> {
        if let Src::Reg(r) = self { Some(r) } else { None }
    }
}

impl fmt::Display for Src {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SWIZ: [char; 4] = ['x', 'y', 'z', 'w'];
        const FLUT: [&str; 12] = [
            "(0.0)", "(0.5)", "(1.0)", "(2.0)", "(e)", "(pi)",
            "(1/pi)", "(1/log2e)", "(log2e)", "(1/log2_10)", "(log2_10)", "(4.0)",
        ];
        match *self {
            Src::Ssa(id) => write!(f, "%{}", id.0),
            Src::Reg(r) => write!(f, "{r}"),
            Src::ImmU(u) => write!(f, "0x{u:x}"),
            Src::ImmI(i) => write!(f, "{i}"),
            Src::Flut(k) => write!(f, "{}", FLUT.get(k as usize).copied().unwrap_or("(flut?)")),
            Src::Const(c) => write!(f, "c{}.{}", c >> 2, SWIZ[(c & 3) as usize]),
            Src::Undef => write!(f, "undef"),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Dst {
    None,
    Ssa(SsaId),
    Reg(Reg),
}

impl Dst {
    #[inline(always)]
    pub fn as_ssa(self) -> Option<SsaId> {
        if let Dst::Ssa(id) = self { Some(id) } else { None }
    }

    #[inline(always)]
    pub fn as_reg(self) -> Option<Reg> {
        if let Dst::Reg(r) = self { Some(r) } else { None }
    }
}

impl fmt::Display for Dst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Dst::None => Ok(()),
            Dst::Ssa(id) => write!(f, "%{}", id.0),
            Dst::Reg(r) => write!(f, "{r}"),
        }
    }
}

/// Metadata for every SSA value allocated in the shader arena.
#[derive(Copy, Clone, Debug)]
pub struct SsaInfo {
    pub file: RegFile,
    /// Number of contiguous scalar components (1 for normal scalars, 2..4 for vectors).
    pub comps: u8,
    /// Optional fixed hardware register (e.g. sysval inputs `r0.x` / `r48.x`).
    pub fixed_reg: Option<Reg>,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct InstrFlags {
    pub ss: bool,
    pub sy: bool,
    pub jp: bool,
    pub ul: bool,
    pub sat: bool,
    pub repeat: u8,
    /// Inline Cat2/Cat3 delay slots (`0..=3`, encoded via SRC1_R/SRC2_R when repeat==0).
    pub nop: u8,
    /// Vector repeat `(r)` source auto-increment flags (used ONLY when `repeat > 0`).
    pub src1_r: bool,
    pub src2_r: bool,
    pub src3_r: bool,
    /// Adreno `(last)` register-kill hints for final GPR reads.
    pub src1_last: bool,
    pub src2_last: bool,
    pub src3_last: bool,
    /// Adreno A8xx `(eogm)` end-of-global-memory hint on `nop`.
    pub eogm: bool,
    /// Adreno A6xx+ `(eq)` end-of-quad helper-invocation kill hint on `nop`.
    pub eq: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Cat2Op {
    // Float
    AddF,
    MulF,
    MinF,
    MaxF,
    AbsNegF,
    FloorF,
    CeilF,
    RndneF,
    RndazF,
    TruncF,
    SignF,
    CmpSF,
    // Integer arithmetic
    AddU,
    SubU,
    AddS,
    SubS,
    MinU,
    MaxU,
    MinS,
    MaxS,
    AbsNegS,
    MulU24,
    MulS24,
    MullU,
    CmpSS,
    CmpSU,
    // Bitwise / shift
    AndB,
    OrB,
    XorB,
    NotB,
    ShlB,
    ShrB,
    AshrB,
    ClzB,
    ClzS,
    BfrevB,
    CbitsB,
    GetbitB,
}

impl Cat2Op {
    pub fn is_unary(self) -> bool {
        matches!(
            self,
            Cat2Op::AbsNegF
                | Cat2Op::FloorF
                | Cat2Op::CeilF
                | Cat2Op::RndneF
                | Cat2Op::RndazF
                | Cat2Op::TruncF
                | Cat2Op::SignF
                | Cat2Op::AbsNegS
                | Cat2Op::NotB
                | Cat2Op::ClzB
                | Cat2Op::ClzS
                | Cat2Op::BfrevB
                | Cat2Op::CbitsB
        )
    }

    pub fn is_cmp(self) -> bool {
        matches!(self, Cat2Op::CmpSF | Cat2Op::CmpSS | Cat2Op::CmpSU)
    }

    pub fn supports_float_mods(self) -> bool {
        matches!(
            self,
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
                | Cat2Op::SignF
                | Cat2Op::CmpSF
        )
    }

    pub fn supports_bnot_mod(self) -> bool {
        matches!(self, Cat2Op::AndB | Cat2Op::OrB | Cat2Op::XorB | Cat2Op::ClzB)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Cat3Op {
    MadF32,
    MadF16,
    MadU24,
    MadS24,
    MadU16,
    MadS16,
    MadshM16,
    MadshU16,
    SelB32,
    SelB16,
    SelS32,
    SelS16,
    SadS32,
    Shrm,
    Shlm,
    Andg,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Cat4Op {
    Rcp,
    Rsq,
    Log2,
    Exp2,
    Sin,
    Cos,
    Sqrt,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AtomicOp {
    Add,
    Sub,
    Xchg,
    Cmpxchg,
    Min,
    Max,
    And,
    Or,
    Xor,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AtomicType {
    F16 = IsaTypeAtomic::F16 as u32,
    F32 = IsaTypeAtomic::F32 as u32,
    U16 = IsaTypeAtomic::U16 as u32,
    U32 = IsaTypeAtomic::U32 as u32,
    S16 = IsaTypeAtomic::S16 as u32,
    S32 = IsaTypeAtomic::S32 as u32,
    U64 = IsaTypeAtomic::U64 as u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Cat5Op {
    Sam,
    Samb,
    Saml,
    Samgq,
    Isam,
    Isaml,
    Isamm,
    Getinfo,
    Getsize,
    Getbuf,
    Getlod,
    Gather4R,
    Gather4G,
    Gather4B,
    Gather4A,
    Dsx,
    Dsy,
    Dsxpp1,
    Dsypp1,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Cat5Desc {
    /// Derivatives (`dsx`/`dsy`/`dsxpp.1`/`dsypp.1`) have no texture/sampler descriptor.
    None,
    /// Traditional bindful immediate texture + sampler indices.
    Bindful { tex: u8, samp: u8 },
    /// Bindless immediate: tex and samp share `base`, both indices < 16.
    BindlessImm { base: u8, tex: u8, samp: u8 },
    /// Bindless immediate using `a1.x = (samp_idx << 3) | samp_base`, 8-bit `tex`.
    BindlessA1Imm { base: u8, a1_val: u32, tex: u8 },
    /// Bindless indirect: `samp_tex` is a vec2 GPR `(tex_idx, samp_idx)`.
    /// If `a1_val` is `Some(samp_base)`, `a1.x` carries the sampler descriptor set.
    BindlessIndirect {
        base: u8,
        a1_val: Option<u32>,
        samp_tex: Src,
        uniform: bool,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QuadMode {
    Horiz,
    Vert,
    Diag,
    Brcst,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShflMode {
    Xor,
    Up,
    Down,
    Rup,
    Rdown,
}

#[derive(Clone, Debug)]
pub enum Op {
    // ---- SSA / Meta ----
    /// Pre-colored shader hardware input (sysval register loaded by HW at launch).
    Input { slot: u8, compmask: u8 },
    /// Hardware FS initial texture prefetch (`SP_PS_INITIAL_TEX_LOAD_CMD`, zero code words).
    TexPrefetch {
        src_inloc: u8,
        wrmask: u8,
        half: bool,
        bindless: bool,
        tex_id: u8,
        samp_id: u8,
        tex_bindless_id: u16,
        samp_bindless_id: u16,
    },
    /// SSA Phi node at start of basic block: `(pred_block, incoming_src)`.
    Phi(Vec<(BlockId, Src)>),
    /// Scalar copy (eliminated by copy-prop or lowered to Cat1 `mov`).
    Copy { src: Src, ty: HwType },
    /// Parallel copy emitted during CSSA / Phi elimination: `(dst_reg, src, ty)`.
    ParCopy(Vec<(Reg, Src, HwType)>),
    /// Pack 2..4 scalar values into a contiguous vector register (`dst`).
    Collect { srcs: Vec<Src>, ty: HwType },
    /// Extract scalar component `comp` from a multi-component vector `src`.
    Split { src: Src, comp: u8 },
    /// Undefined value placeholder.
    Undef,

    // ---- Cat0 (Control Flow & Preamble) ----
    Nop,
    End,
    Jump { target: BlockId },
    Br { pred: Src, inv: bool, target: BlockId },
    Ball { pred: Src, inv: bool, target: BlockId },
    Bany { pred: Src, inv: bool, target: BlockId },
    /// Direct relative-offset branches emitted during subgroup macro legalization.
    BrRel { pred: Src, inv: bool, rel: i32 },
    BallRel { pred: Src, inv: bool, rel: i32 },
    BanyRel { pred: Src, inv: bool, rel: i32 },
    GetoneRel { rel: i32 },
    Kill { pred: Src, inv: bool },
    Shps { target: BlockId },
    Getone { target: BlockId },
    Shpe,

    // ---- Subgroup Macro Ops (expanded post-RA in `legalize.rs`) ----
    /// `ballot(pred)` -> writes `comps`-wide wave mask into `SharedFull` dst.
    Ballot { pred: Src, comps: u8 },
    /// `vote_any(pred)` -> writes 0/1 into `Full` dst.
    VoteAny { pred: Src },
    /// `vote_all(pred)` -> writes 0/1 into `Full` dst.
    VoteAll { pred: Src },
    /// `elect()` -> writes 1 on first active fiber, 0 on others.
    Elect,
    /// `read_first_invocation(src)` -> mov into SharedFull GPR (reads first active lane).
    ReadFirst {
        src: Src,
        src_ty: HwType,
        dst_ty: HwType,
    },
    /// `read_invocation(src, lane)` -> Cat1 `movs` into SharedFull GPR (`EncMovsImmed` or `mova a0.x + EncMovsA0`).
    Movs {
        src: Src,
        src_ty: HwType,
        lane: Src,
    },
    /// Quad-level Cat5 shuffle (`quad_shuffle.{horiz,vert,diag,brcst}`).
    QuadShuffle {
        mode: QuadMode,
        ty: HwType,
        src: Src,
        lane: Option<Src>,
    },

    // ---- Cat1 (Move / Convert) ----
    Mov {
        src_ty: HwType,
        dst_ty: HwType,
        src: Src,
        round: u8,
    },
    /// Wave active-lane bitmask (`movmsk.w{32..128}`).
    MovMsk { comps: u8 },

    // ---- Cat2 (1/2-src ALU & FS Interpolation) ----
    Cat2 {
        op: Cat2Op,
        full: bool,
        dst_conv: bool,
        cond: HwCond,
        src1: Src,
        mod1: SrcMod,
        src2: Src,
        mod2: SrcMod,
    },
    /// Fragment varying interpolation (`bary.f (ei)dst, inloc, ij`).
    BaryF {
        inloc: u16,
        ij: Src,
        ei: bool,
    },
    /// Fragment flat varying fetch (`flat.b (ei)dst, inloc, inloc`).
    FlatB {
        inloc: u16,
        ei: bool,
    },

    // ---- Cat3 (3-src ALU) ----
    Cat3 {
        op: Cat3Op,
        src1: Src,
        mod1: bool,
        src2: Src,
        mod2: bool,
        src3: Src,
        mod3: bool,
    },

    // ---- Cat4 (SFU) ----
    Cat4 {
        op: Cat4Op,
        full: bool,
        dst_conv: bool,
        src: Src,
        src_mod: SrcMod,
    },

    // ---- Cat5 (Texture / Sampling / Derivatives) ----
    Cat5 {
        op: Cat5Op,
        ty: HwType,
        wrmask: u8,
        full_src: bool,
        is_3d: bool,
        is_array: bool,
        is_shadow: bool,
        has_offset: bool,
        is_proj: bool,
        has_clp: bool,
        desc: Cat5Desc,
        src1: Option<Src>,
        src1_comps: u8,
        /// Optional scalar coordinate sources lowered post-legalize to Gen7/Gen8 `alias.tex`.
        src1_alias: Option<Vec<Src>>,
        /// Optional bindless indirect `(tex, samp)` pair lowered to Gen7/Gen8 `alias.tex`.
        samp_tex_alias: Option<[Src; 2]>,
        src2: Option<Src>,
        src2_comps: u8,
        /// Optional scalar `src2` (e.g. `saml`/`samb` constant LOD/bias) lowered to Gen7/Gen8 `alias.tex`.
        src2_alias: Option<Src>,
    },

    // ---- Cat6 (Memory / Bindless / Atomics / Private / Preamble / Subgroup) ----
    /// Global 64-bit load (`ldg.ty dst, g[addr + off], size`).
    Ldg {
        ty: HwType,
        size: u8,
        addr: Src, // 2-component contiguous reg (lo, hi)
        offset: i32,
    },
    /// Global 64-bit store (`stg.ty g[addr + off], data, size`).
    Stg {
        ty: HwType,
        size: u8,
        addr: Src, // 2-component contiguous reg (lo, hi)
        data: Src, // `size`-component contiguous reg
        offset: i32,
    },
    /// Shared / LDS load (`ldl.ty dst, l[addr + off], size`).
    Ldl {
        ty: HwType,
        size: u8,
        addr: Src,
        offset: i32,
    },
    /// Shared / LDS store (`stl.ty l[addr + off], data, size`).
    Stl {
        ty: HwType,
        size: u8,
        addr: Src,
        data: Src,
        offset: i32,
    },
    /// Private memory / spill load (`ldp.ty dst, p[addr + off], size`).
    Ldp {
        ty: HwType,
        size: u8,
        addr: Src,
        offset: i32,
    },
    /// Private memory / spill store (`stp.ty p[addr + off], data, size`).
    Stp {
        ty: HwType,
        size: u8,
        addr: Src,
        data: Src,
        offset: i32,
    },
    /// Fragment flat varying load (`ldlv.u32 dst, l[inloc], size`).
    Ldlv {
        ty: HwType,
        size: u8,
        inloc: u16,
    },
    /// Bindless SSBO / image load (`ldib.b`).
    LdibB {
        ty: HwType,
        base: u8,
        typed: bool,
        dim: u8,
        comps: u8,
        uav: Src, // ImmU or GPR (uniform/nonuniform)
        uav_uniform: bool,
        coord: Src,
        imm_offset: u8,
    },
    /// Bindless SSBO / image store (`stib.b`).
    StibB {
        ty: HwType,
        base: u8,
        typed: bool,
        dim: u8,
        comps: u8,
        uav: Src,
        uav_uniform: bool,
        coord: Src,
        data: Src,
        imm_offset: u8,
    },
    /// Bindless SSBO / image atomic (`atomic.b.*`).
    /// Hardware ties `dst` to `data` (`src1.x` receives old value; `src1.y..` carries operand(s)).
    AtomicB {
        op: AtomicOp,
        ty: AtomicType,
        base: u8,
        typed: bool,
        dim: u8,
        comps: u8,
        uav: Src,
        uav_uniform: bool,
        coord: Src,
        coord_comps: u8,
        data: Src,
        data_comps: u8,
    },
    /// Shared / LDS atomic (`atomic.* dst, l[addr], data`).
    AtomicL {
        op: AtomicOp,
        ty: HwType,
        addr: Src,
        data: Src,
        data_comps: u8,
    },
    /// Global 64-bit IOVA atomic (`atomic.g.* dst, addr, data`).
    AtomicG {
        op: AtomicOp,
        ty: AtomicType,
        addr: Src, // vec2 (lo, hi)
        data: Src, // scalar or vec2 (swap_val, compare)
        data_comps: u8,
    },
    /// Bindless or bindful UBO load (`ldc` / `ldc.u`).
    Ldc {
        bindless: bool,
        base: u8,
        comp_offset: u8, // component offset within vec4 (0..=3)
        comps: u8,
        ubo: Src,
        ubo_uniform: bool,
        offset: Src, // vec4 offset (ImmU or GPR)
        u: bool,     // uniform GPR destination (used inside Early Preamble)
        can_speculate: bool,
    },
    /// Preamble bulk UBO -> const file copy (`ldc.k c[a1.x], offset, ubo`).
    LdcK {
        bindless: bool,
        base: u8,
        load_size: u8, // vec4s to copy (1..=256)
        dst_const_comp: u16, // loaded into a1.x before ldc.k
        ubo: Src,
        ubo_uniform: bool,
        offset: Src, // vec4 offset (multiple of 4)
    },
    /// Preamble scalar store to constant file (`stc.ty c[dst_const], src, size`).
    Stc {
        ty: HwType,
        size: u8,
        dst_const: u16,
        src: Src,
    },
    /// Preamble shared-const copy (`stsc.u32 c[dst_dw], src_dw, size_dw`).
    Stsc {
        dst_dw: u32,
        src_dw: u32,
        size_dw: u32,
    },
    /// Bindless resource size query (`resinfo.b`).
    ResinfoB {
        ty: HwType,
        base: u8,
        typed: bool,
        dim: u8,
        comps: u8,
        uav: Src,
        uav_uniform: bool,
    },
    /// Subgroup invocation ID (`getfiberid.u32`).
    GetFiberId,
    /// Shader processor / core ID (`getspid.u32`).
    GetSpId,
    /// Hardware wavefront / warp ID (`getwid.u32`).
    GetWId,
    /// Subgroup shuffle (`shfl.{xor,up,down,rup,rdown}`).
    Shfl {
        mode: ShflMode,
        ty: HwType,
        src: Src,
        lane: Src,
    },

    // ---- Cat7 (Synchronization & Gen7/Gen8 Register Aliasing) ----
    Bar { g: bool, l: bool, r: bool, w: bool },
    Fence { g: bool, l: bool, r: bool, w: bool, ccinv: bool },
    /// Gen7/Gen8 cross-workgroup cache invalidate (`ccinv`), emitted after acquire `fence`.
    Ccinv,
    /// Gen7/Gen8 zero-cycle texture source alias (`alias.tex.b{16,32}.{N-1} dst, src`).
    AliasTex {
        dst: Reg,
        src: Src,
        table_size_minus_one: u8,
        is_half: bool,
    },
    /// Gen7/Gen8 preamble render-target constant alias (`alias.rt.b{16,32}.0 rt{rt}.{comp}, src`).
    AliasRt {
        rt: u8,
        comp: u8,
        src: Src,
        is_half: bool,
    },
}

#[derive(Clone, Debug)]
pub struct Instr {
    pub dst: Dst,
    pub dst_comps: u8,
    pub op: Op,
    pub flags: InstrFlags,
}

impl Instr {
    pub fn new(dst: Dst, op: Op) -> Self {
        Self {
            dst,
            dst_comps: if matches!(dst, Dst::None) { 0 } else { 1 },
            op,
            flags: InstrFlags::default(),
        }
    }

    pub fn with_comps(dst: Dst, dst_comps: u8, op: Op) -> Self {
        Self {
            dst,
            dst_comps,
            op,
            flags: InstrFlags::default(),
        }
    }

    /// If this instruction ties its destination register to a source SSA operand
    /// (e.g., Adreno `atomic.b.*` returns into `src1.x`), return that source SSA ID.
    pub fn tied_src_ssa(&self) -> Option<SsaId> {
        match &self.op {
            Op::AtomicB { data, .. } => data.as_ssa(),
            _ => None,
        }
    }

    /// Visit every `Src` operand read by this instruction (read-only).
    pub fn for_each_src(&self, mut f: impl FnMut(Src)) {
        match &self.op {
            Op::Input { .. }
            | Op::TexPrefetch { .. }
            | Op::Undef
            | Op::Nop
            | Op::End
            | Op::Jump { .. }
            | Op::GetoneRel { .. }
            | Op::Elect
            | Op::Shps { .. }
            | Op::Getone { .. }
            | Op::Shpe
            | Op::MovMsk { .. }
            | Op::FlatB { .. }
            | Op::Ldlv { .. }
            | Op::Stsc { .. }
            | Op::GetFiberId
            | Op::GetSpId
            | Op::GetWId
            | Op::Bar { .. }
            | Op::Fence { .. }
            | Op::Ccinv => {}
            Op::Phi(srcs) => {
                for &(_, s) in srcs {
                    f(s);
                }
            }
            Op::Copy { src, .. }
            | Op::Split { src, .. }
            | Op::Mov { src, .. }
            | Op::ReadFirst { src, .. } => f(*src),
            Op::Movs { src, lane, .. } => {
                f(*src);
                f(*lane);
            }
            Op::ParCopy(pairs) => {
                for &(_, s, _) in pairs {
                    f(s);
                }
            }
            Op::Collect { srcs, .. } => {
                for &s in srcs {
                    f(s);
                }
            }
            Op::Br { pred, .. }
            | Op::Ball { pred, .. }
            | Op::Bany { pred, .. }
            | Op::BrRel { pred, .. }
            | Op::BallRel { pred, .. }
            | Op::BanyRel { pred, .. }
            | Op::Ballot { pred, .. }
            | Op::VoteAny { pred }
            | Op::VoteAll { pred }
            | Op::Kill { pred, .. } => f(*pred),
            Op::QuadShuffle { src, lane, .. } => {
                f(*src);
                if let Some(l) = lane {
                    f(*l);
                }
            }
            Op::Cat2 { op, src1, src2, .. } => {
                f(*src1);
                if !op.is_unary() {
                    f(*src2);
                }
            }
            Op::BaryF { ij, .. } => f(*ij),
            Op::Cat3 { src1, src2, src3, .. } => {
                f(*src1);
                f(*src2);
                f(*src3);
            }
            Op::Cat4 { src, .. } => f(*src),
            Op::Cat5 { desc, src1, src1_alias, samp_tex_alias, src2, src2_alias, .. } => {
                if let Cat5Desc::BindlessIndirect { samp_tex, .. } = desc {
                    f(*samp_tex);
                }
                if let Some(s1) = src1 {
                    f(*s1);
                }
                if let Some(elems) = src1_alias {
                    for &e in elems {
                        f(e);
                    }
                }
                if let Some(pair) = samp_tex_alias {
                    f(pair[0]);
                    f(pair[1]);
                }
                if let Some(s2) = src2 {
                    f(*s2);
                }
                if let Some(s2a) = src2_alias {
                    f(*s2a);
                }
            }
            Op::AliasTex { src, .. } | Op::AliasRt { src, .. } => f(*src),
            Op::Ldg { addr, .. } | Op::Ldl { addr, .. } | Op::Ldp { addr, .. } => f(*addr),
            Op::Stg { addr, data, .. }
            | Op::Stl { addr, data, .. }
            | Op::Stp { addr, data, .. }
            | Op::AtomicL { addr, data, .. }
            | Op::AtomicG { addr, data, .. } => {
                f(*addr);
                f(*data);
            }
            Op::LdibB { uav, coord, .. } => {
                f(*uav);
                f(*coord);
            }
            Op::StibB { uav, coord, data, .. } | Op::AtomicB { uav, coord, data, .. } => {
                f(*uav);
                f(*coord);
                f(*data);
            }
            Op::Ldc { ubo, offset, .. } | Op::LdcK { ubo, offset, .. } => {
                f(*ubo);
                f(*offset);
            }
            Op::Stc { src, .. } => f(*src),
            Op::ResinfoB { uav, .. } => f(*uav),
            Op::Shfl { src, lane, .. } => {
                f(*src);
                f(*lane);
            }
        }
    }

    /// Visit every `Src` operand mutably (for copy-prop, RA rewriting, legalization).
    pub fn for_each_src_mut(&mut self, mut f: impl FnMut(&mut Src)) {
        match &mut self.op {
            Op::Input { .. }
            | Op::TexPrefetch { .. }
            | Op::Undef
            | Op::Nop
            | Op::End
            | Op::Jump { .. }
            | Op::GetoneRel { .. }
            | Op::Elect
            | Op::Shps { .. }
            | Op::Getone { .. }
            | Op::Shpe
            | Op::MovMsk { .. }
            | Op::FlatB { .. }
            | Op::Ldlv { .. }
            | Op::Stsc { .. }
            | Op::GetFiberId
            | Op::GetSpId
            | Op::GetWId
            | Op::Bar { .. }
            | Op::Fence { .. }
            | Op::Ccinv => {}
            Op::Phi(srcs) => {
                for (_, s) in srcs {
                    f(s);
                }
            }
            Op::Copy { src, .. }
            | Op::Split { src, .. }
            | Op::Mov { src, .. }
            | Op::ReadFirst { src, .. } => f(src),
            Op::Movs { src, lane, .. } => {
                f(src);
                f(lane);
            }
            Op::ParCopy(pairs) => {
                for (_, s, _) in pairs {
                    f(s);
                }
            }
            Op::Collect { srcs, .. } => {
                for s in srcs {
                    f(s);
                }
            }
            Op::Br { pred, .. }
            | Op::Ball { pred, .. }
            | Op::Bany { pred, .. }
            | Op::BrRel { pred, .. }
            | Op::BallRel { pred, .. }
            | Op::BanyRel { pred, .. }
            | Op::Ballot { pred, .. }
            | Op::VoteAny { pred }
            | Op::VoteAll { pred }
            | Op::Kill { pred, .. } => f(pred),
            Op::QuadShuffle { src, lane, .. } => {
                f(src);
                if let Some(l) = lane {
                    f(l);
                }
            }
            Op::Cat2 { op, src1, src2, .. } => {
                f(src1);
                if !op.is_unary() {
                    f(src2);
                }
            }
            Op::BaryF { ij, .. } => f(ij),
            Op::Cat3 { src1, src2, src3, .. } => {
                f(src1);
                f(src2);
                f(src3);
            }
            Op::Cat4 { src, .. } => f(src),
            Op::Cat5 { desc, src1, src1_alias, samp_tex_alias, src2, src2_alias, .. } => {
                if let Cat5Desc::BindlessIndirect { samp_tex, .. } = desc {
                    f(samp_tex);
                }
                if let Some(s1) = src1 {
                    f(s1);
                }
                if let Some(elems) = src1_alias {
                    for e in elems {
                        f(e);
                    }
                }
                if let Some(pair) = samp_tex_alias {
                    f(&mut pair[0]);
                    f(&mut pair[1]);
                }
                if let Some(s2) = src2 {
                    f(s2);
                }
                if let Some(s2a) = src2_alias {
                    f(s2a);
                }
            }
            Op::AliasTex { src, .. } | Op::AliasRt { src, .. } => f(src),
            Op::Ldg { addr, .. } | Op::Ldl { addr, .. } | Op::Ldp { addr, .. } => f(addr),
            Op::Stg { addr, data, .. }
            | Op::Stl { addr, data, .. }
            | Op::Stp { addr, data, .. }
            | Op::AtomicL { addr, data, .. }
            | Op::AtomicG { addr, data, .. } => {
                f(addr);
                f(data);
            }
            Op::LdibB { uav, coord, .. } => {
                f(uav);
                f(coord);
            }
            Op::StibB { uav, coord, data, .. } | Op::AtomicB { uav, coord, data, .. } => {
                f(uav);
                f(coord);
                f(data);
            }
            Op::Ldc { ubo, offset, .. } | Op::LdcK { ubo, offset, .. } => {
                f(ubo);
                f(offset);
            }
            Op::Stc { src, .. } => f(src),
            Op::ResinfoB { uav, .. } => f(uav),
            Op::Shfl { src, lane, .. } => {
                f(src);
                f(lane);
            }
        }
    }

    pub fn has_side_effects(&self) -> bool {
        matches!(
            self.op,
            Op::Input { .. }
                | Op::TexPrefetch { .. }
                | Op::Nop
                | Op::End
                | Op::Jump { .. }
                | Op::Br { .. }
                | Op::Ball { .. }
                | Op::Bany { .. }
                | Op::Kill { .. }
                | Op::Shps { .. }
                | Op::Getone { .. }
                | Op::Shpe
                | Op::ParCopy(_)
                | Op::Stg { .. }
                | Op::Stl { .. }
                | Op::Stp { .. }
                | Op::StibB { .. }
                | Op::AtomicB { .. }
                | Op::AtomicL { .. }
                | Op::AtomicG { .. }
                | Op::LdcK { .. }
                | Op::Stc { .. }
                | Op::Stsc { .. }
                | Op::Bar { .. }
                | Op::Fence { .. }
                | Op::Ccinv
                | Op::AliasTex { .. }
                | Op::AliasRt { .. }
        )
    }

    /// True if instruction writes via long-latency memory/tex pipeline `(sy)`.
    pub fn is_sy_producer(&self) -> bool {
        matches!(
            self.op,
            Op::Cat5 { .. }
                | Op::QuadShuffle { .. }
                | Op::Ldg { .. }
                | Op::Ldp { .. }
                | Op::Ldlv { .. }
                | Op::LdibB { .. }
                | Op::AtomicB { .. }
                | Op::AtomicG { .. }
                | Op::Ldc { .. }
        )
    }

    /// True if instruction writes via SFU/local-mem/atomic-local/resinfo/shared short scoreboard `(ss)`.
    pub fn is_ss_producer(&self) -> bool {
        if matches!(
            self.op,
            Op::Cat4 { .. }
                | Op::Ldl { .. }
                | Op::AtomicL { .. }
                | Op::ResinfoB { .. }
                | Op::GetFiberId
                | Op::GetSpId
                | Op::GetWId
                | Op::Shfl { .. }
                | Op::MovMsk { .. }
                | Op::Ballot { .. }
                | Op::ReadFirst { .. }
                | Op::Movs { .. }
        ) {
            return true;
        }
        // Any ALU writing a shared GPR (`r48..r63`) produces via `(ss)` on Adreno.
        if let Dst::Reg(r) = self.dst {
            if r.file.is_shared() {
                return true;
            }
        }
        false
    }
}

#[derive(Clone, Debug, Default)]
pub struct BasicBlock {
    pub id: u32,
    pub preds: Vec<BlockId>,
    pub succs: Vec<BlockId>,
    pub instrs: Vec<Instr>,
}

/// Graphics (VS / FS) input descriptor recorded by IR-Next.
#[derive(Copy, Clone, Debug)]
pub struct ShaderInputDesc {
    pub slot: u8,
    pub regid: u8,
    pub compmask: u8,
    pub inloc: u8,
    pub sysval: bool,
    pub bary: bool,
    pub flat: bool,
    pub half: bool,
}

/// Graphics (VS / FS) output descriptor recorded by IR-Next.
#[derive(Copy, Clone, Debug)]
pub struct ShaderOutputDesc {
    pub slot: u8,
    pub ssa: SsaId,
    pub regid: u8,
    pub half: bool,
    pub view: u8,
    /// Bitmask of render-target components aliased via Gen7/Gen8 preamble `alias.rt`.
    pub aliased_components: u8,
    /// False when all 4 RT components are aliased (`regid = 0xfc` = `INVALID_REG`).
    pub has_gpr: bool,
}

/// Hardware FS initial texture prefetch entry (`SP_PS_INITIAL_TEX_LOAD_CMD`).
#[derive(Copy, Clone, Debug)]
pub struct TexPrefetchDesc {
    pub src_inloc: u8,
    pub dst_regid: u8,
    pub wrmask: u8,
    pub half: bool,
    pub bindless: bool,
    pub tex_id: u8,
    pub samp_id: u8,
    pub tex_bindless_id: u16,
    pub samp_bindless_id: u16,
}

/// Complete IR-Next shader compilation unit.
pub struct Shader {
    pub gpu_gen: u32,
    pub stage: i32, // mesa_shader_stage
    pub name: String,
    pub ssa: Vec<SsaInfo>,
    pub blocks: Vec<BasicBlock>,

    // Optional A7xx/A8xx Early Preamble instructions (lowered ahead of main body).
    pub preamble_instrs: Vec<Instr>,
    pub has_early_preamble: bool,

    // Resource & ABI usage tracked directly during IR construction.
    pub has_ssbo: bool,
    pub has_barrier: bool,
    pub bindless_ibo: bool,
    pub bindless_ubo: bool,
    pub bindless_tex: bool,
    pub bindless_samp: bool,
    pub need_driver_params: bool,
    pub max_const_vec4: u32,
    pub branchstack: u32,
    pub num_samp: i32,

    // Private memory / spill state (`ldp` / `stp`).
    pub pvtmem_size: u32,
    pub pvtmem_per_wave: bool,

    // Graphics (VS / FS) stage metadata.
    pub has_kill: bool,
    pub no_earlyz: bool,
    pub need_pixlod: bool,
    pub need_full_quad: bool,
    pub writes_pos: bool,
    pub writes_psize: bool,
    pub writes_smask: bool,
    pub writes_viewport: bool,
    pub writes_stencilref: bool,
    pub writes_shading_rate: bool,
    pub frag_face: bool,
    pub sample_shading: bool,
    pub reads_primid: bool,
    pub reads_shading_rate: bool,
    pub reads_smask: bool,
    pub writes_memory: bool,
    pub early_fragment_tests: bool,
    pub fragcoord_compmask: u8,
    pub total_in: u32,
    pub varying_in: u32,
    pub attr_in: u32,
    pub clip_mask: u8,
    pub cull_mask: u8,

    // Register allocation results (populated by `ra.rs`).
    pub max_full_reg: i32,
    pub max_half_reg: i32,
    pub max_shared_reg: i32,
    pub double_threadsize: bool,

    // Recorded hardware sysval inputs: `(slot, regid, compmask)`.
    pub sysval_inputs: Vec<(u8, u8, u8)>,
    // Recorded graphics (VS/FS) non-sysval inputs & outputs.
    pub stage_inputs: Vec<ShaderInputDesc>,
    pub stage_outputs: Vec<ShaderOutputDesc>,
    // Recorded FS hardware initial texture prefetches (`SP_PS_INITIAL_TEX_LOAD_CMD`).
    pub tex_prefetches: Vec<TexPrefetchDesc>,
    pub prefetch_end_of_quad: bool,
}

impl Shader {
    pub fn new(gpu_gen: u32, name: String) -> Self {
        Self {
            gpu_gen,
            stage: 0,
            name,
            ssa: Vec::with_capacity(256),
            blocks: Vec::new(),
            preamble_instrs: Vec::new(),
            has_early_preamble: false,
            has_ssbo: false,
            has_barrier: false,
            bindless_ibo: false,
            bindless_ubo: false,
            bindless_tex: false,
            bindless_samp: false,
            need_driver_params: false,
            max_const_vec4: 0,
            branchstack: 0,
            num_samp: 0,
            pvtmem_size: 0,
            pvtmem_per_wave: false,
            has_kill: false,
            no_earlyz: false,
            need_pixlod: false,
            need_full_quad: false,
            writes_pos: false,
            writes_psize: false,
            writes_smask: false,
            writes_viewport: false,
            writes_stencilref: false,
            writes_shading_rate: false,
            frag_face: false,
            sample_shading: false,
            reads_primid: false,
            reads_shading_rate: false,
            reads_smask: false,
            writes_memory: false,
            early_fragment_tests: false,
            fragcoord_compmask: 0,
            total_in: 0,
            varying_in: 0,
            attr_in: 0,
            clip_mask: 0,
            cull_mask: 0,
            max_full_reg: -1,
            max_half_reg: -1,
            max_shared_reg: -1,
            double_threadsize: false,
            sysval_inputs: Vec::new(),
            stage_inputs: Vec::new(),
            stage_outputs: Vec::new(),
            tex_prefetches: Vec::new(),
            prefetch_end_of_quad: false,
        }
    }

    pub fn new_ssa(&mut self, file: RegFile, comps: u8) -> SsaId {
        let id = SsaId(self.ssa.len() as u32);
        self.ssa.push(SsaInfo {
            file,
            comps,
            fixed_reg: None,
        });
        id
    }

    pub fn new_fixed_ssa(&mut self, reg: Reg, comps: u8) -> SsaId {
        let id = SsaId(self.ssa.len() as u32);
        self.ssa.push(SsaInfo {
            file: reg.file,
            comps,
            fixed_reg: Some(reg),
        });
        id
    }

    pub fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            id: id.0,
            preds: Vec::new(),
            succs: Vec::new(),
            instrs: Vec::new(),
        });
        id
    }

    pub fn add_edge(&mut self, from: BlockId, to: BlockId) {
        if !self.blocks[from.0 as usize].succs.contains(&to) {
            self.blocks[from.0 as usize].succs.push(to);
        }
        if !self.blocks[to.0 as usize].preds.contains(&from) {
            self.blocks[to.0 as usize].preds.push(from);
        }
    }

    pub fn record_const_comp(&mut self, comp: u16) {
        let vec4 = (comp as u32 / 4) + 1;
        if vec4 > self.max_const_vec4 {
            self.max_const_vec4 = vec4;
        }
    }

    pub fn dump(&self) -> String {
        let mut out = format!("=== IR-Next (gen{}) shader '{}' ===\n", self.gpu_gen, self.name);
        for b in &self.blocks {
            out.push_str(&format!("bb{} (preds: {:?}, succs: {:?}):\n", b.id, b.preds, b.succs));
            for ins in &b.instrs {
                out.push_str("  ");
                if ins.flags.sy { out.push_str("(sy)"); }
                if ins.flags.ss { out.push_str("(ss)"); }
                if ins.flags.jp { out.push_str("(jp)"); }
                if ins.flags.nop > 0 { out.push_str(&format!("(nop{}) ", ins.flags.nop)); }
                if !matches!(ins.dst, Dst::None) {
                    out.push_str(&format!("{} = ", ins.dst));
                }
                out.push_str(&format!("{:?}\n", ins.op));
            }
        }
        out
    }
}
