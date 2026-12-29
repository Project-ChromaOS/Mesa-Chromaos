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

use crate::isa::{HwCond, HwType};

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
        match *self {
            Src::Ssa(id) => write!(f, "%{}", id.0),
            Src::Reg(r) => write!(f, "{r}"),
            Src::ImmU(u) => write!(f, "0x{u:x}"),
            Src::ImmI(i) => write!(f, "{i}"),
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

    // ---- Cat0 (Control Flow) ----
    Nop,
    End,
    Jump { target: BlockId },
    Br { pred: Src, inv: bool, target: BlockId },

    // ---- Cat1 (Move / Convert) ----
    Mov {
        src_ty: HwType,
        dst_ty: HwType,
        src: Src,
        round: u8,
    },

    // ---- Cat2 (1/2-src ALU) ----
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

    // ---- Cat6 (Memory / Bindless / Subgroup) ----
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
    /// Bindless or bindful UBO load (`ldc`).
    Ldc {
        bindless: bool,
        base: u8,
        comp_offset: u8, // component offset within vec4 (0..=3)
        comps: u8,
        ubo: Src,
        ubo_uniform: bool,
        offset: Src, // vec4 offset (ImmU or GPR)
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
    /// Subgroup shuffle (`shfl.{xor,up,down,rup,rdown}`).
    Shfl {
        mode: ShflMode,
        ty: HwType,
        src: Src,
        lane: Src,
    },

    // ---- Cat7 (Synchronization) ----
    Bar { g: bool, l: bool, r: bool, w: bool },
    Fence { g: bool, l: bool, r: bool, w: bool },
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

    /// Visit every `Src` operand read by this instruction (read-only).
    pub fn for_each_src(&self, mut f: impl FnMut(Src)) {
        match &self.op {
            Op::Input { .. } | Op::Undef | Op::Nop | Op::End | Op::Jump { .. }
            | Op::GetFiberId | Op::Bar { .. } | Op::Fence { .. } => {}
            Op::Phi(srcs) => {
                for &(_, s) in srcs {
                    f(s);
                }
            }
            Op::Copy { src, .. } | Op::Split { src, .. } | Op::Mov { src, .. } => f(*src),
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
            Op::Br { pred, .. } => f(*pred),
            Op::Cat2 { op, src1, src2, .. } => {
                f(*src1);
                if !op.is_unary() {
                    f(*src2);
                }
            }
            Op::Cat3 { src1, src2, src3, .. } => {
                f(*src1);
                f(*src2);
                f(*src3);
            }
            Op::Cat4 { src, .. } => f(*src),
            Op::Ldg { addr, .. } | Op::Ldl { addr, .. } => f(*addr),
            Op::Stg { addr, data, .. } | Op::Stl { addr, data, .. } => {
                f(*addr);
                f(*data);
            }
            Op::LdibB { uav, coord, .. } => {
                f(*uav);
                f(*coord);
            }
            Op::StibB { uav, coord, data, .. } => {
                f(*uav);
                f(*coord);
                f(*data);
            }
            Op::Ldc { ubo, offset, .. } => {
                f(*ubo);
                f(*offset);
            }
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
            Op::Input { .. } | Op::Undef | Op::Nop | Op::End | Op::Jump { .. }
            | Op::GetFiberId | Op::Bar { .. } | Op::Fence { .. } => {}
            Op::Phi(srcs) => {
                for (_, s) in srcs {
                    f(s);
                }
            }
            Op::Copy { src, .. } | Op::Split { src, .. } | Op::Mov { src, .. } => f(src),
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
            Op::Br { pred, .. } => f(pred),
            Op::Cat2 { op, src1, src2, .. } => {
                f(src1);
                if !op.is_unary() {
                    f(src2);
                }
            }
            Op::Cat3 { src1, src2, src3, .. } => {
                f(src1);
                f(src2);
                f(src3);
            }
            Op::Cat4 { src, .. } => f(src),
            Op::Ldg { addr, .. } | Op::Ldl { addr, .. } => f(addr),
            Op::Stg { addr, data, .. } | Op::Stl { addr, data, .. } => {
                f(addr);
                f(data);
            }
            Op::LdibB { uav, coord, .. } => {
                f(uav);
                f(coord);
            }
            Op::StibB { uav, coord, data, .. } => {
                f(uav);
                f(coord);
                f(data);
            }
            Op::Ldc { ubo, offset, .. } => {
                f(ubo);
                f(offset);
            }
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
                | Op::Nop
                | Op::End
                | Op::Jump { .. }
                | Op::Br { .. }
                | Op::ParCopy(_)
                | Op::Stg { .. }
                | Op::Stl { .. }
                | Op::StibB { .. }
                | Op::Bar { .. }
                | Op::Fence { .. }
        )
    }

    /// True if instruction writes via long-latency memory/tex pipeline `(sy)`.
    pub fn is_sy_producer(&self) -> bool {
        matches!(
            self.op,
            Op::Ldg { .. }
                | Op::LdibB { .. }
                | Op::Ldc { .. }
                | Op::ResinfoB { .. }
                | Op::Shfl { .. }
        )
    }

    /// True if instruction writes via SFU/local-mem short scoreboard `(ss)`.
    pub fn is_ss_producer(&self) -> bool {
        matches!(
            self.op,
            Op::Cat4 { .. } | Op::Ldl { .. } | Op::GetFiberId
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct BasicBlock {
    pub id: u32,
    pub preds: Vec<BlockId>,
    pub succs: Vec<BlockId>,
    pub instrs: Vec<Instr>,
}

/// Complete IR-Next shader compilation unit.
pub struct Shader {
    pub gpu_gen: u32,
    pub name: String,
    pub ssa: Vec<SsaInfo>,
    pub blocks: Vec<BasicBlock>,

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

    // Register allocation results (populated by `ra.rs`).
    pub max_full_reg: i32,
    pub max_half_reg: i32,
    pub max_shared_reg: i32,
    pub double_threadsize: bool,

    // Recorded hardware sysval inputs: `(slot, regid, compmask)`.
    pub sysval_inputs: Vec<(u8, u8, u8)>,
}

impl Shader {
    pub fn new(gpu_gen: u32, name: String) -> Self {
        Self {
            gpu_gen,
            name,
            ssa: Vec::with_capacity(256),
            blocks: Vec::new(),
            has_ssbo: false,
            has_barrier: false,
            bindless_ibo: false,
            bindless_ubo: false,
            bindless_tex: false,
            bindless_samp: false,
            need_driver_params: false,
            max_const_vec4: 0,
            branchstack: 0,
            max_full_reg: -1,
            max_half_reg: -1,
            max_shared_reg: -1,
            double_threadsize: false,
            sysval_inputs: Vec::new(),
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
