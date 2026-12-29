//! AMDA Core / Tile IR, PTX lowering, legalization passes, LLVM AMDGPU IR emitter,
//! and binary `.amda.ir` serialization.

use crate::error::CompileError;
use crate::ptx::ast::{
    PtxFunc, PtxInstruction, PtxKernel, PtxModule, PtxOperand, PtxStatement, PtxType,
};
use crate::ptx::legalize_sm80::HwMmaSyncShape;
use crate::tile::Bf16OperandAbi;
use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

mod scalar_video;
mod simd_video;

/// Symbol suffix appended to Wave64 `2×32 -> 64-lane` warp-packed companion kernels.
pub const WARP_PACK64_SUFFIX: &str = "__amda_wp64";

/// Symbol suffix appended to Wave64 `"amdgpu-flat-work-group-size"="1,256"` companion kernels.
pub const WG256_SUFFIX: &str = "__amda_wg256";

/// Symbol suffix appended to Wave64 `2×` thread-coarsened `block=128` companion kernels (`128,128`).
pub const TC2_SUFFIX: &str = "__amda_tc2";

/// Symbol suffix appended to Wave64 `2×` thread-coarsened `block=128` companion kernels (`256,256`).
pub const TC4_SUFFIX: &str = "__amda_tc4";

/// Optional specialization controls for Tier 1 LLVM IR emission.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct LlvmEmitOptions {
    /// Observed CUDA launch `blockDim` (`[bx, by, bz]`) for exact workgroup specialization.
    pub block_dim: Option<[u32; 3]>,
}

/// Maximum per-CTA static shared memory (bytes) eligible for `2×32 -> 64-lane` Wave64 CTA-pair packing.
pub const MAX_WARP_PACK64_SHARED_BYTES: u32 = 16_384;

/// Returns the per-subwarp LDS stride (16-byte aligned) when a Wave64 warp-packed companion kernel
/// allocates partitioned shared memory, or `0` when the kernel does not touch shared memory.
pub fn warp_pack64_subwarp_lds_stride(kernel: &IrKernel) -> u32 {
    let touches_shared = kernel.shared_bytes > 0
        || kernel.insts.iter().any(|i| {
            matches!(
                i.op,
                IrOp::Load {
                    space: AddressSpace::Shared,
                    ..
                } | IrOp::Store {
                    space: AddressSpace::Shared,
                    ..
                } | IrOp::Atomic {
                    space: AddressSpace::Shared,
                    ..
                }
            )
        });
    if touches_shared {
        align_up_u32(kernel.shared_bytes.max(16), 16)
    } else {
        0
    }
}

fn kernel_uses_mma(kernel: &IrKernel) -> bool {
    kernel
        .insts
        .iter()
        .any(|inst| matches!(inst.op, IrOp::MmaSync { .. }))
}

fn kernel_uses_dyn_shared(kernel: &IrKernel) -> bool {
    if kernel.shared_bytes != 0 {
        return false;
    }
    kernel.insts.iter().any(|inst| {
        matches!(
            inst.op,
            IrOp::Load {
                space: AddressSpace::Shared,
                ..
            } | IrOp::Store {
                space: AddressSpace::Shared,
                ..
            } | IrOp::Atomic {
                space: AddressSpace::Shared,
                ..
            }
        )
    })
}

fn kernel_uses_extern_shared_or_mma(kernel: &IrKernel) -> bool {
    kernel_uses_mma(kernel) || kernel_uses_dyn_shared(kernel)
}

/// Returns `true` when `kernel` can safely pack two `block = [32, 1, 1]` CUDA warps into a
/// single `64`-lane hardware Wave64 workgroup on `target` (static or dynamic `shared_bytes <= 16 KiB`,
/// no generic `cvta.to.shared` pointer escaping, no unresolved generic accesses alongside LDS,
/// no `mma.sync`, and `max_flat_workgroup_size` either `32` or `>= 64`).
pub fn is_wave64_warp_pack_eligible(kernel: &IrKernel, target: IsaTarget) -> bool {
    let max_wg = kernel.metadata.max_flat_workgroup_size;
    if target.native_wave_size() != 64
        || crate::lds_spill::is_lds_spill_kernel(kernel)
        || kernel_uses_mma(kernel)
        || !kernel.funcs.is_empty()
        || kernel.shared_bytes > MAX_WARP_PACK64_SHARED_BYTES
        || (max_wg != 32 && max_wg < 64)
    {
        return false;
    }
    let uses_lds = warp_pack64_subwarp_lds_stride(kernel) > 0;
    if uses_lds {
        let local_escaped = has_escaped_local_ptr(kernel);
        let reg_spaces = detect_reg_addr_spaces(kernel, local_escaped, false);
        let is_proven_global = |base: &IrOperand| match base {
            IrOperand::Param(p) => kernel.params.get(*p as usize).is_some_and(|pm| pm.is_global_ptr),
            IrOperand::Reg(r) => reg_spaces.get(*r as usize).copied() == Some(RegAddrSpace::Global),
            _ => false,
        };
        for inst in &kernel.insts {
            match &inst.op {
                IrOp::CvtaToShared { .. } => return false,
                IrOp::Load {
                    space: AddressSpace::Generic,
                    base,
                    ..
                }
                | IrOp::Store {
                    space: AddressSpace::Generic,
                    base,
                    ..
                }
                | IrOp::Atomic {
                    space: AddressSpace::Generic,
                    base,
                    ..
                } if !is_proven_global(base) => return false,
                _ => {}
            }
        }
        for span in &kernel.llvm_spans {
            match &span.op {
                LlvmCustomOp::VecLoad {
                    space: AddressSpace::Generic,
                    base,
                    ..
                }
                | LlvmCustomOp::VecStore {
                    space: AddressSpace::Generic,
                    base,
                    ..
                }
                | LlvmCustomOp::VolatileLoad {
                    space: AddressSpace::Generic,
                    base,
                    ..
                }
                | LlvmCustomOp::VolatileStore {
                    space: AddressSpace::Generic,
                    base,
                    ..
                }
                | LlvmCustomOp::VolatileVecLoad {
                    space: AddressSpace::Generic,
                    base,
                    ..
                }
                | LlvmCustomOp::VolatileVecStore {
                    space: AddressSpace::Generic,
                    base,
                    ..
                } if !is_proven_global(base) => return false,
                _ => {}
            }
        }
    } else if kernel
        .insts
        .iter()
        .any(|i| matches!(i.op, IrOp::CvtaToShared { .. }))
    {
        return false;
    }
    true
}

/// Returns `true` when a register-heavy Wave64 kernel without explicit `<= 256` launch bounds
/// should emit an `"amdgpu-flat-work-group-size"="1,256"` companion kernel (`__amda_wg256`).
pub fn is_wg256_companion_eligible(kernel: &IrKernel, target: IsaTarget) -> bool {
    let vgpr_slots: usize = kernel
        .reg_types
        .iter()
        .map(|t| (t.byte_size().max(4) / 4) as usize)
        .sum();
    target.native_wave_size() == 64
        && !crate::lds_spill::is_lds_spill_kernel(kernel)
        && !kernel_uses_extern_shared_or_mma(kernel)
        && kernel.metadata.max_flat_workgroup_size > 256
        && vgpr_slots >= 192
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompanionMode {
    Primary,
    WarpPack64,
    Wg256,
    TcBody,
}

impl CompanionMode {
    const fn suffix(self) -> &'static str {
        match self {
            Self::Primary | Self::TcBody => "",
            Self::WarpPack64 => WARP_PACK64_SUFFIX,
            Self::Wg256 => WG256_SUFFIX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WgAttrSpec {
    min_wg: u32,
    max_wg: u32,
    no_dispatch_ptr: bool,
    no_workitem_y: bool,
    no_workitem_z: bool,
}

fn find_or_push_wg_attr_spec(custom_wg_attrs: &mut Vec<WgAttrSpec>, spec: WgAttrSpec) -> usize {
    if spec.min_wg == 1
        && spec.max_wg == 1024
        && !spec.no_dispatch_ptr
        && !spec.no_workitem_y
        && !spec.no_workitem_z
    {
        return 0;
    }
    if let Some(pos) = custom_wg_attrs.iter().position(|s| *s == spec) {
        return 6 + pos;
    }
    let idx = 6 + custom_wg_attrs.len();
    custom_wg_attrs.push(spec);
    idx
}

#[derive(Debug, Default, Clone, Copy)]
struct KernelSpecialRegFlags {
    uses_tidx: bool,
    uses_tidy: bool,
    uses_tidz: bool,
    uses_ctaid_x: bool,
    uses_ntid_any: bool,
    uses_nctaid_x: bool,
    uses_nctaid_any: bool,
    uses_lane_id: bool,
}

fn kernel_special_reg_flags(kernel: &IrKernel) -> KernelSpecialRegFlags {
    fn visit_opnd(flags: &mut KernelSpecialRegFlags, opnd: &IrOperand) {
        if let IrOperand::Special(sp) = opnd {
            match sp {
                SpecialReg::TidX => flags.uses_tidx = true,
                SpecialReg::TidY => flags.uses_tidy = true,
                SpecialReg::TidZ => flags.uses_tidz = true,
                SpecialReg::CtaIdX => flags.uses_ctaid_x = true,
                SpecialReg::NtidX | SpecialReg::NtidY | SpecialReg::NtidZ => {
                    flags.uses_ntid_any = true;
                }
                SpecialReg::NctaIdX => {
                    flags.uses_nctaid_x = true;
                    flags.uses_nctaid_any = true;
                }
                SpecialReg::NctaIdY | SpecialReg::NctaIdZ => flags.uses_nctaid_any = true,
                SpecialReg::LaneId => flags.uses_lane_id = true,
                _ => {}
            }
        }
    }
    fn visit_op(flags: &mut KernelSpecialRegFlags, op: &IrOp) {
        match op {
            IrOp::Load { base, .. }
            | IrOp::CvtaToGlobal { src: base, .. }
            | IrOp::CvtaToShared { src: base, .. }
            | IrOp::Mov { src: base, .. }
            | IrOp::Cvt { src: base, .. }
            | IrOp::Neg { src: base, .. }
            | IrOp::Abs { src: base, .. }
            | IrOp::UnaryMath { src: base, .. } => visit_opnd(flags, base),
            IrOp::Store { base, src, .. }
            | IrOp::Bin {
                lhs: base,
                rhs: src,
                ..
            }
            | IrOp::Setp {
                lhs: base,
                rhs: src,
                ..
            }
            | IrOp::WarpShuffle {
                src: base,
                lane_delta: src,
                ..
            } => {
                visit_opnd(flags, base);
                visit_opnd(flags, src);
            }
            IrOp::Selp { a, b, .. } => {
                visit_opnd(flags, a);
                visit_opnd(flags, b);
            }
            IrOp::Mad { a, b, c, .. }
            | IrOp::Prmt { a, b, sel: c, .. }
            | IrOp::Dp4a { a, b, c, .. }
            | IrOp::Bfe {
                src: a,
                pos: b,
                len: c,
                ..
            } => {
                visit_opnd(flags, a);
                visit_opnd(flags, b);
                visit_opnd(flags, c);
            }
            IrOp::Bfi {
                insert,
                base,
                pos,
                len,
                ..
            } => {
                visit_opnd(flags, insert);
                visit_opnd(flags, base);
                visit_opnd(flags, pos);
                visit_opnd(flags, len);
            }
            IrOp::Atomic {
                base, val, cmp, ..
            } => {
                visit_opnd(flags, base);
                visit_opnd(flags, val);
                if let Some(c) = cmp {
                    visit_opnd(flags, c);
                }
            }
            IrOp::CvtFp8x2 { a, b, .. } => {
                visit_opnd(flags, a);
                if let Some(x) = b {
                    visit_opnd(flags, x);
                }
            }
            IrOp::Call { args, .. } => {
                for a in args {
                    visit_opnd(flags, a);
                }
            }
            IrOp::LoadParam { .. }
            | IrOp::Label(_)
            | IrOp::Branch(_)
            | IrOp::Barrier
            | IrOp::MemBar
            | IrOp::WarpVote { .. }
            | IrOp::MmaSync { .. }
            | IrOp::Return => {}
        }
    }
    let mut flags = KernelSpecialRegFlags::default();
    for inst in &kernel.insts {
        visit_op(&mut flags, &inst.op);
    }
    for sp in &kernel.llvm_spans {
        match &sp.op {
            LlvmCustomOp::Floating { op, .. } => visit_op(&mut flags, op),
            LlvmCustomOp::Clz { src, .. }
            | LlvmCustomOp::Popc { src, .. }
            | LlvmCustomOp::Brev { src, .. }
            | LlvmCustomOp::CvtRound { src, .. }
            | LlvmCustomOp::IsSpaceP { src, .. }
            | LlvmCustomOp::Cttz { src, .. } => visit_opnd(&mut flags, src),
            LlvmCustomOp::F16x2 { a, b, c, .. } => {
                visit_opnd(&mut flags, a);
                if let Some(x) = b {
                    visit_opnd(&mut flags, x);
                }
                if let Some(x) = c {
                    visit_opnd(&mut flags, x);
                }
            }
            LlvmCustomOp::VolatileLoad { base, .. }
            | LlvmCustomOp::VolatileVecLoad { base, .. }
            | LlvmCustomOp::VecLoad { base, .. } => {
                visit_opnd(&mut flags, base);
            }
            LlvmCustomOp::VolatileStore { base, src, .. } => {
                visit_opnd(&mut flags, base);
                visit_opnd(&mut flags, src);
            }
            LlvmCustomOp::VolatileVecStore { base, srcs, .. }
            | LlvmCustomOp::VecStore { base, srcs, .. } => {
                visit_opnd(&mut flags, base);
                for s in srcs {
                    visit_opnd(&mut flags, s);
                }
            }
            LlvmCustomOp::CvtBf16x2FromF32 { hi, lo, .. } => {
                visit_opnd(&mut flags, hi);
                visit_opnd(&mut flags, lo);
            }
            LlvmCustomOp::ReadCycleCounter { .. } | LlvmCustomOp::BarRed { .. } => {}
        }
    }
    flags
}

/// Returns `true` when a pure 1D `block=128` elementwise kernel on Wave64 can emit `__amda_tc2`
/// (`128,128`) and `__amda_tc4` (`256,256`) `2×` thread-coarsened companion kernels.
pub fn is_tc_coarsen_eligible(kernel: &IrKernel, target: IsaTarget) -> bool {
    if target.native_wave_size() != 64
        || crate::lds_spill::is_lds_spill_kernel(kernel)
        || kernel.shared_bytes != 0
        || !kernel.funcs.is_empty()
        || kernel.reg_types.len() > 240
    {
        return false;
    }
    for inst in &kernel.insts {
        match &inst.op {
            IrOp::Barrier
            | IrOp::MemBar
            | IrOp::WarpShuffle { .. }
            | IrOp::WarpVote { .. }
            | IrOp::MmaSync { .. }
            | IrOp::Atomic { .. }
            | IrOp::Call { .. }
            | IrOp::CvtaToShared { .. } => return false,
            IrOp::Load {
                space: AddressSpace::Shared,
                ..
            }
            | IrOp::Store {
                space: AddressSpace::Shared,
                ..
            } => return false,
            _ => {}
        }
    }
    for sp in &kernel.llvm_spans {
        match &sp.op {
            LlvmCustomOp::VecLoad {
                space: AddressSpace::Shared,
                ..
            }
            | LlvmCustomOp::VecStore {
                space: AddressSpace::Shared,
                ..
            }
            | LlvmCustomOp::VolatileLoad {
                space: AddressSpace::Shared,
                ..
            }
            | LlvmCustomOp::VolatileStore {
                space: AddressSpace::Shared,
                ..
            }
            | LlvmCustomOp::VolatileVecLoad {
                space: AddressSpace::Shared,
                ..
            }
            | LlvmCustomOp::VolatileVecStore {
                space: AddressSpace::Shared,
                ..
            }
            | LlvmCustomOp::BarRed { .. } => return false,
            _ => {}
        }
    }
    let flags = kernel_special_reg_flags(kernel);
    !flags.uses_lane_id && flags.uses_tidx && flags.uses_ctaid_x
}

/// Returns `true` when specializing `kernel` for an observed `block_dim` can tighten launch bounds,
/// fold special-register intrinsics, or unlock `__amda_tc2`/`__amda_tc4` coarsening companions.
pub fn kernel_benefits_from_blockdim_spec(
    kernel: &IrKernel,
    target: IsaTarget,
    block_dim: [u32; 3],
) -> bool {
    if block_dim.contains(&0) {
        return false;
    }
    let flat_wg = u64::from(block_dim[0])
        .saturating_mul(u64::from(block_dim[1]))
        .saturating_mul(u64::from(block_dim[2]));
    if flat_wg == 0 || flat_wg > 1024 {
        return false;
    }
    if block_dim == [128, 1, 1] && is_tc_coarsen_eligible(kernel, target) {
        return true;
    }
    if u64::from(kernel.metadata.max_flat_workgroup_size) != flat_wg {
        return true;
    }
    let flags = kernel_special_reg_flags(kernel);
    flags.uses_ntid_any
        || flags.uses_nctaid_any
        || (block_dim[1] == 1 && flags.uses_tidy)
        || (block_dim[2] == 1 && flags.uses_tidz)
}

fn inst_escapes_local_ptr(inst: &IrInst) -> bool {
    matches!(
        inst.op,
        IrOp::Bin {
            op: BinOp::Add,
            rhs: IrOperand::ImmU64(LOCAL_TAG),
            ..
        }
    )
}

fn has_escaped_local_ptr(kernel: &IrKernel) -> bool {
    kernel.insts.iter().any(inst_escapes_local_ptr)
        || kernel
            .funcs
            .iter()
            .any(|f| f.insts.iter().any(inst_escapes_local_ptr))
}

fn has_private_atomic(kernel: &IrKernel) -> bool {
    kernel.insts.iter().any(|inst| {
        matches!(
            inst.op,
            IrOp::Atomic {
                space: AddressSpace::Private,
                ..
            }
        )
    })
}

fn local_ssa_vector_bytes(kernel: &IrKernel) -> Option<u32> {
    if kernel.private_bytes > 0
        && kernel.private_bytes <= 32
        && kernel.funcs.is_empty()
        && !has_escaped_local_ptr(kernel)
        && !has_private_atomic(kernel)
    {
        Some(kernel.private_bytes.next_power_of_two().clamp(4, 32))
    } else {
        None
    }
}

const IR_BINARY_MAGIC: [u8; 8] = *b"AMDAIR05";
const IR_BINARY_MAGIC_V6: [u8; 8] = *b"AMDAIR06";
const IR_BINARY_MAGIC_V7: [u8; 8] = *b"AMDAIR07";

// Packed PTX atomic scope/ordering byte stored per `IrOp::Atomic` / `IrOp::MemBar` PC in `IrKernel::atomic_modes`:
// - bits [1:0]: scope (0 = workgroup/.cta, 1 = agent/.gpu, 2 = system/.sys, 3 = singlethread/bar.warp)
// - bits [3:2]: ordering (0 = monotonic/.weak/.relaxed, 1 = acquire, 2 = release, 3 = acq_rel)
const ATOMIC_SCOPE_WORKGROUP: u8 = 0;
const ATOMIC_SCOPE_AGENT: u8 = 1;
const ATOMIC_SCOPE_SYSTEM: u8 = 2;
const ATOMIC_SCOPE_SINGLETHREAD: u8 = 3;
const ATOMIC_ORD_MONOTONIC: u8 = 0;
const ATOMIC_ORD_ACQUIRE: u8 = 1;
const ATOMIC_ORD_RELEASE: u8 = 2;
const ATOMIC_ORD_ACQ_REL: u8 = 3;

fn encode_ptx_atomic_mode(modifiers: &[String], space: AddressSpace) -> u8 {
    let scope = if modifiers.iter().any(|m| m == "sys") {
        ATOMIC_SCOPE_SYSTEM
    } else if modifiers.iter().any(|m| m == "cta") {
        ATOMIC_SCOPE_WORKGROUP
    } else if modifiers.iter().any(|m| m == "gpu") {
        ATOMIC_SCOPE_AGENT
    } else if space == AddressSpace::Shared {
        ATOMIC_SCOPE_WORKGROUP
    } else {
        // PTX default scope for global/generic atomics is device (.gpu -> agent), not system.
        ATOMIC_SCOPE_AGENT
    };
    let ord = if modifiers.iter().any(|m| m == "acq_rel") {
        ATOMIC_ORD_ACQ_REL
    } else if modifiers.iter().any(|m| m == "acquire") {
        ATOMIC_ORD_ACQUIRE
    } else if modifiers.iter().any(|m| m == "release") {
        ATOMIC_ORD_RELEASE
    } else {
        // PTX default ordering for `atom`/`red` without ordering modifiers is relaxed/weak.
        ATOMIC_ORD_MONOTONIC
    };
    scope | (ord << 2)
}

/// Strongly typed scalar values in AMDA IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrType {
    U32 = 1,
    I32 = 2,
    U64 = 3,
    I64 = 4,
    F32 = 5,
    F64 = 6,
    Pred = 7,
    U8 = 8,
    I8 = 9,
    U16 = 10,
    I16 = 11,
    F16 = 12,
    Bf16 = 13,
}

impl IrType {
    /// Converts a PTX type into its corresponding AMDA IR register type.
    pub const fn from_ptx(ty: PtxType) -> Self {
        match ty {
            PtxType::Pred => Self::Pred,
            PtxType::B8 | PtxType::U8 => Self::U8,
            PtxType::S8 => Self::I8,
            PtxType::B16 | PtxType::U16 => Self::U16,
            PtxType::S16 => Self::I16,
            PtxType::F16 => Self::F16,
            PtxType::Bf16 => Self::Bf16,
            PtxType::B32 | PtxType::U32 | PtxType::F16x2 => Self::U32,
            PtxType::S32 => Self::I32,
            PtxType::B64 | PtxType::U64 => Self::U64,
            PtxType::S64 => Self::I64,
            PtxType::F32 => Self::F32,
            PtxType::F64 => Self::F64,
        }
    }

    /// Size of this IR scalar type in bytes.
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Pred | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    const fn llvm_ty(self) -> &'static str {
        match self {
            Self::U8 | Self::I8 => "i8",
            Self::U16 | Self::I16 => "i16",
            Self::F16 => "half",
            Self::Bf16 => "bfloat",
            Self::U32 | Self::I32 => "i32",
            Self::U64 | Self::I64 => "i64",
            Self::F32 => "float",
            Self::F64 => "double",
            Self::Pred => "i1",
        }
    }

    const fn is_signed_int_ty(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::U32),
            2 => Ok(Self::I32),
            3 => Ok(Self::U64),
            4 => Ok(Self::I64),
            5 => Ok(Self::F32),
            6 => Ok(Self::F64),
            7 => Ok(Self::Pred),
            8 => Ok(Self::U8),
            9 => Ok(Self::I8),
            10 => Ok(Self::U16),
            11 => Ok(Self::I16),
            12 => Ok(Self::F16),
            13 => Ok(Self::Bf16),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown IrType tag {tag}"
            ))),
        }
    }
}

/// AMDGPU memory address spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AddressSpace {
    /// Flat generic pointer (`addrspace(0)`).
    Generic = 0,
    /// Global VRAM buffer (`addrspace(1)`).
    Global = 1,
    /// Workgroup shared LDS (`addrspace(3)`).
    Shared = 3,
    /// Constant memory (`addrspace(4)`).
    Constant = 4,
    /// Per-lane private scratch (`addrspace(5)`).
    Private = 5,
}

impl AddressSpace {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Generic),
            1 => Ok(Self::Global),
            3 => Ok(Self::Shared),
            4 => Ok(Self::Constant),
            5 => Ok(Self::Private),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown AddressSpace tag {tag}"
            ))),
        }
    }
}

/// Legalized wavefront execution mode targeting RDNA vs CDNA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WaveMode {
    /// RDNA native Wave32 (1:1 mapping for CUDA 32-lane warps).
    NativeWave32 = 1,
    /// CDNA Wave64 emulating two 32-lane virtual CUDA warps per hardware wavefront.
    EmulatedWave32OnWave64 = 2,
    /// CDNA native Wave64 (no 32-lane warp assumptions detected).
    NativeWave64 = 3,
}

impl WaveMode {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::NativeWave32),
            2 => Ok(Self::EmulatedWave32OnWave64),
            3 => Ok(Self::NativeWave64),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown WaveMode tag {tag}"
            ))),
        }
    }
}

/// Thread/workgroup identification special registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpecialReg {
    TidX = 0,
    TidY = 1,
    TidZ = 2,
    CtaIdX = 3,
    CtaIdY = 4,
    CtaIdZ = 5,
    NtidX = 6,
    NtidY = 7,
    NtidZ = 8,
    NctaIdX = 9,
    NctaIdY = 10,
    NctaIdZ = 11,
    LaneId = 12,
}

impl SpecialReg {
    fn from_name(s: &str) -> Option<Self> {
        match s {
            "%tid.x" => Some(Self::TidX),
            "%tid.y" => Some(Self::TidY),
            "%tid.z" => Some(Self::TidZ),
            "%ctaid.x" => Some(Self::CtaIdX),
            "%ctaid.y" => Some(Self::CtaIdY),
            "%ctaid.z" => Some(Self::CtaIdZ),
            "%ntid.x" => Some(Self::NtidX),
            "%ntid.y" => Some(Self::NtidY),
            "%ntid.z" => Some(Self::NtidZ),
            "%nctaid.x" => Some(Self::NctaIdX),
            "%nctaid.y" => Some(Self::NctaIdY),
            "%nctaid.z" => Some(Self::NctaIdZ),
            "%laneid" => Some(Self::LaneId),
            _ => None,
        }
    }

    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::TidX),
            1 => Ok(Self::TidY),
            2 => Ok(Self::TidZ),
            3 => Ok(Self::CtaIdX),
            4 => Ok(Self::CtaIdY),
            5 => Ok(Self::CtaIdZ),
            6 => Ok(Self::NtidX),
            7 => Ok(Self::NtidY),
            8 => Ok(Self::NtidZ),
            9 => Ok(Self::NctaIdX),
            10 => Ok(Self::NctaIdY),
            11 => Ok(Self::NctaIdZ),
            12 => Ok(Self::LaneId),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown SpecialReg tag {tag}"
            ))),
        }
    }
}

/// Comparison predicates for `Setp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CmpOp {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Le = 3,
    Gt = 4,
    Ge = 5,
}

impl CmpOp {
    fn from_modifiers(mods: &[String]) -> Option<Self> {
        for m in mods {
            match m.as_str() {
                "eq" | "equ" => return Some(Self::Eq),
                "ne" | "neu" => return Some(Self::Ne),
                "lt" | "ltu" | "lo" => return Some(Self::Lt),
                "le" | "leu" | "ls" => return Some(Self::Le),
                "gt" | "gtu" | "hi" => return Some(Self::Gt),
                "ge" | "geu" | "hs" => return Some(Self::Ge),
                _ => {}
            }
        }
        None
    }

    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Eq),
            1 => Ok(Self::Ne),
            2 => Ok(Self::Lt),
            3 => Ok(Self::Le),
            4 => Ok(Self::Gt),
            5 => Ok(Self::Ge),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown CmpOp tag {tag}"
            ))),
        }
    }
}

/// Binary arithmetic and bitwise operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BinOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    MulWide = 3,
    Div = 4,
    Shl = 5,
    Shr = 6,
    And = 7,
    Or = 8,
    Xor = 9,
    Min = 10,
    Max = 11,
    Rem = 12,
}

impl BinOp {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Add),
            1 => Ok(Self::Sub),
            2 => Ok(Self::Mul),
            3 => Ok(Self::MulWide),
            4 => Ok(Self::Div),
            5 => Ok(Self::Shl),
            6 => Ok(Self::Shr),
            7 => Ok(Self::And),
            8 => Ok(Self::Or),
            9 => Ok(Self::Xor),
            10 => Ok(Self::Min),
            11 => Ok(Self::Max),
            12 => Ok(Self::Rem),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown BinOp tag {tag}"
            ))),
        }
    }
}

/// Unary transcendental and reciprocal math operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum UnaryMathOp {
    Rcp = 0,
    Sqrt = 1,
    Rsqrt = 2,
    Ex2 = 3,
    Lg2 = 4,
    Sin = 5,
    Cos = 6,
    Tanh = 7,
}

impl UnaryMathOp {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Rcp),
            1 => Ok(Self::Sqrt),
            2 => Ok(Self::Rsqrt),
            3 => Ok(Self::Ex2),
            4 => Ok(Self::Lg2),
            5 => Ok(Self::Sin),
            6 => Ok(Self::Cos),
            7 => Ok(Self::Tanh),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown UnaryMathOp tag {tag}"
            ))),
        }
    }
}

/// Warp shuffle direction mode (`shfl.sync`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShuffleMode {
    Down = 0,
    Up = 1,
    Bfly = 2,
    Idx = 3,
}

impl ShuffleMode {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Down),
            1 => Ok(Self::Up),
            2 => Ok(Self::Bfly),
            3 => Ok(Self::Idx),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown ShuffleMode tag {tag}"
            ))),
        }
    }
}

/// Warp predicate vote mode (`vote.sync`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VoteMode {
    Ballot = 0,
    Any = 1,
    All = 2,
}

impl VoteMode {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Ballot),
            1 => Ok(Self::Any),
            2 => Ok(Self::All),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown VoteMode tag {tag}"
            ))),
        }
    }
}

/// Atomic read-modify-write operation (`atom` / `red`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AtomicOp {
    Add = 0,
    Min = 1,
    Max = 2,
    And = 3,
    Or = 4,
    Xor = 5,
    Exch = 6,
    Cas = 7,
    Inc = 8,
    Dec = 9,
}

impl AtomicOp {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Add),
            1 => Ok(Self::Min),
            2 => Ok(Self::Max),
            3 => Ok(Self::And),
            4 => Ok(Self::Or),
            5 => Ok(Self::Xor),
            6 => Ok(Self::Exch),
            7 => Ok(Self::Cas),
            8 => Ok(Self::Inc),
            9 => Ok(Self::Dec),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown AtomicOp tag {tag}"
            ))),
        }
    }
}

/// Operands in AMDA IR instructions.
#[derive(Debug, Clone, PartialEq)]
pub enum IrOperand {
    /// Virtual register index.
    Reg(u32),
    /// Unsigned integer immediate.
    ImmU64(u64),
    /// Signed integer immediate.
    ImmI64(i64),
    /// Floating-point immediate.
    ImmF64(f64),
    /// Built-in hardware thread/block/lane special register.
    Special(SpecialReg),
    /// Kernel parameter index.
    Param(u32),
    /// Byte offset of a `.shared` LDS symbol.
    SharedOffset(u32),
    /// Byte offset of a `.local` per-thread scratch symbol.
    LocalOffset(u32),
    /// Index into `IrKernel::global_vars` for a `.global` (including `.attribute(.managed)`) symbol.
    GlobalSymbol(u32),
}

/// Optional instruction execution predicate guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrPredGuard {
    pub reg: u32,
    pub negated: bool,
}

/// Single AMDA IR instruction.
#[derive(Debug, Clone, PartialEq)]
pub struct IrInst {
    pub pred: Option<IrPredGuard>,
    pub op: IrOp,
}

/// AMDA IR operation variants.
#[derive(Debug, Clone, PartialEq)]
pub enum IrOp {
    LoadParam {
        dst: u32,
        ty: IrType,
        param_idx: u32,
        offset: u32,
    },
    Load {
        dst: u32,
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
    },
    Store {
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
        src: IrOperand,
    },
    CvtaToGlobal {
        dst: u32,
        src: IrOperand,
    },
    CvtaToShared {
        dst: u32,
        src: IrOperand,
    },
    Mov {
        dst: u32,
        ty: IrType,
        src: IrOperand,
    },
    Cvt {
        dst: u32,
        dst_ty: IrType,
        src_ty: IrType,
        src: IrOperand,
    },
    Neg {
        dst: u32,
        ty: IrType,
        src: IrOperand,
    },
    Abs {
        dst: u32,
        ty: IrType,
        src: IrOperand,
    },
    Bin {
        op: BinOp,
        dst: u32,
        ty: IrType,
        lhs: IrOperand,
        rhs: IrOperand,
    },
    Mad {
        dst: u32,
        ty: IrType,
        a: IrOperand,
        b: IrOperand,
        c: IrOperand,
    },
    Setp {
        cmp: CmpOp,
        dst: u32,
        ty: IrType,
        lhs: IrOperand,
        rhs: IrOperand,
    },
    Selp {
        dst: u32,
        ty: IrType,
        a: IrOperand,
        b: IrOperand,
        pred: u32,
    },
    Label(String),
    Branch(String),
    Barrier,
    MemBar,
    UnaryMath {
        op: UnaryMathOp,
        dst: u32,
        ty: IrType,
        src: IrOperand,
    },
    Bfe {
        dst: u32,
        signed: bool,
        src: IrOperand,
        pos: IrOperand,
        len: IrOperand,
    },
    Bfi {
        dst: u32,
        insert: IrOperand,
        base: IrOperand,
        pos: IrOperand,
        len: IrOperand,
    },
    Prmt {
        dst: u32,
        a: IrOperand,
        b: IrOperand,
        sel: IrOperand,
    },
    Dp4a {
        dst: u32,
        a_signed: bool,
        b_signed: bool,
        a: IrOperand,
        b: IrOperand,
        c: IrOperand,
    },
    Atomic {
        op: AtomicOp,
        dst: Option<u32>,
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
        val: IrOperand,
        cmp: Option<IrOperand>,
    },
    WarpShuffle {
        dst: u32,
        mode: ShuffleMode,
        src: IrOperand,
        lane_delta: IrOperand,
        width: u32,
    },
    WarpVote {
        mode: VoteMode,
        dst: u32,
        pred: u32,
        negated: bool,
    },
    MmaSync {
        kind: MmaSyncKind,
        dsts: [u32; 4],
        a: [u32; 4],
        b: [u32; 2],
        c: [u32; 4],
    },
    CvtFp8x2 {
        op: Fp8x2CvtOp,
        dst: u32,
        a: IrOperand,
        b: Option<IrOperand>,
    },
    /// Call to a lowered recursive PTX `.func` emitted as an LLVM IR function.
    Call {
        dsts: Vec<u32>,
        func_name: String,
        args: Vec<IrOperand>,
    },
    Return,
}

/// Packed FP8 / FP6 / FP4 / `ue8m0` vector conversion kinds (`sm_89`–`sm_120`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Fp8x2CvtOp {
    F32x2ToE4m3x2 = 1,
    F32x2ToE5m2x2 = 2,
    E4m3x2ToF16x2 = 3,
    E5m2x2ToF16x2 = 4,
    F32x2ToE2m1x2 = 5,
    E2m1x2ToF16x2 = 6,
    E2m1x2ToF16x2Relu = 7,
    F32x2ToE3m2x2 = 8,
    E3m2x2ToF16x2 = 9,
    F32x2ToE2m3x2 = 10,
    E2m3x2ToF16x2 = 11,
    F32x2ToUe8m0x2RpSat = 12,
    F32x2ToUe8m0x2Rp = 13,
    F32x2ToUe8m0x2RzSat = 14,
    F32x2ToUe8m0x2Rz = 15,
    Ue8m0x2ToBf16x2 = 16,
}

impl Fp8x2CvtOp {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::F32x2ToE4m3x2),
            2 => Ok(Self::F32x2ToE5m2x2),
            3 => Ok(Self::E4m3x2ToF16x2),
            4 => Ok(Self::E5m2x2ToF16x2),
            5 => Ok(Self::F32x2ToE2m1x2),
            6 => Ok(Self::E2m1x2ToF16x2),
            7 => Ok(Self::E2m1x2ToF16x2Relu),
            8 => Ok(Self::F32x2ToE3m2x2),
            9 => Ok(Self::E3m2x2ToF16x2),
            10 => Ok(Self::F32x2ToE2m3x2),
            11 => Ok(Self::E2m3x2ToF16x2),
            12 => Ok(Self::F32x2ToUe8m0x2RpSat),
            13 => Ok(Self::F32x2ToUe8m0x2Rp),
            14 => Ok(Self::F32x2ToUe8m0x2RzSat),
            15 => Ok(Self::F32x2ToUe8m0x2Rz),
            16 => Ok(Self::Ue8m0x2ToBf16x2),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown Fp8x2CvtOp tag {tag}"
            ))),
        }
    }

    /// Evaluates this packed conversion in software with bit-exact parity against LLVM codegen.
    pub fn eval(self, a_bits: u64, b_bits: Option<u64>) -> u32 {
        match self {
            Self::F32x2ToE4m3x2 => {
                let hi = sw_f32_to_e4m3(a_bits as u32);
                let lo = sw_f32_to_e4m3(b_bits.unwrap_or(0) as u32);
                (u32::from(hi) << 8) | u32::from(lo)
            }
            Self::F32x2ToE5m2x2 => {
                let hi = sw_f32_to_e5m2(a_bits as u32);
                let lo = sw_f32_to_e5m2(b_bits.unwrap_or(0) as u32);
                (u32::from(hi) << 8) | u32::from(lo)
            }
            Self::E4m3x2ToF16x2 => {
                let hi = sw_e4m3_to_f16(((a_bits >> 8) & 0xFF) as u8);
                let lo = sw_e4m3_to_f16((a_bits & 0xFF) as u8);
                (u32::from(hi) << 16) | u32::from(lo)
            }
            Self::E5m2x2ToF16x2 => {
                let hi = (((a_bits >> 8) & 0xFF) as u16) << 8;
                let lo = ((a_bits & 0xFF) as u16) << 8;
                (u32::from(hi) << 16) | u32::from(lo)
            }
            Self::F32x2ToE2m1x2 => {
                let hi = sw_f32_to_e2m1(a_bits as u32);
                let lo = sw_f32_to_e2m1(b_bits.unwrap_or(0) as u32);
                u32::from((hi << 4) | lo)
            }
            Self::E2m1x2ToF16x2 | Self::E2m1x2ToF16x2Relu => {
                let relu = self == Self::E2m1x2ToF16x2Relu;
                let hi = sw_e2m1_to_f16(((a_bits >> 4) & 0x0F) as u8, relu);
                let lo = sw_e2m1_to_f16((a_bits & 0x0F) as u8, relu);
                (u32::from(hi) << 16) | u32::from(lo)
            }
            Self::F32x2ToE3m2x2 => {
                let hi = sw_f32_to_e3m2(a_bits as u32);
                let lo = sw_f32_to_e3m2(b_bits.unwrap_or(0) as u32);
                (u32::from(hi) << 8) | u32::from(lo)
            }
            Self::E3m2x2ToF16x2 => {
                let hi = sw_e3m2_to_f16(((a_bits >> 8) & 0x3F) as u8);
                let lo = sw_e3m2_to_f16((a_bits & 0x3F) as u8);
                (u32::from(hi) << 16) | u32::from(lo)
            }
            Self::F32x2ToE2m3x2 => {
                let hi = sw_f32_to_e2m3(a_bits as u32);
                let lo = sw_f32_to_e2m3(b_bits.unwrap_or(0) as u32);
                (u32::from(hi) << 8) | u32::from(lo)
            }
            Self::E2m3x2ToF16x2 => {
                let hi = sw_e2m3_to_f16(((a_bits >> 8) & 0x3F) as u8);
                let lo = sw_e2m3_to_f16((a_bits & 0x3F) as u8);
                (u32::from(hi) << 16) | u32::from(lo)
            }
            Self::F32x2ToUe8m0x2RpSat
            | Self::F32x2ToUe8m0x2Rp
            | Self::F32x2ToUe8m0x2RzSat
            | Self::F32x2ToUe8m0x2Rz => {
                let rp = matches!(self, Self::F32x2ToUe8m0x2RpSat | Self::F32x2ToUe8m0x2Rp);
                let sat = matches!(self, Self::F32x2ToUe8m0x2RpSat | Self::F32x2ToUe8m0x2RzSat);
                let hi = sw_f32_to_ue8m0(a_bits as u32, rp, sat);
                let lo = sw_f32_to_ue8m0(b_bits.unwrap_or(0) as u32, rp, sat);
                (u32::from(hi) << 8) | u32::from(lo)
            }
            Self::Ue8m0x2ToBf16x2 => {
                let hi = sw_ue8m0_to_bf16(((a_bits >> 8) & 0xFF) as u8);
                let lo = sw_ue8m0_to_bf16((a_bits & 0xFF) as u8);
                (u32::from(hi) << 16) | u32::from(lo)
            }
        }
    }
}

fn sw_f32_to_e4m3(u: u32) -> u8 {
    let sign8 = ((u >> 24) as u8) & 0x80;
    let mag = u & 0x7FFF_FFFF;
    if mag > 0x7F80_0000 {
        return sign8 | 127;
    }
    if mag >= 0x43E0_0000 {
        return sign8 | 126;
    }
    if mag >= 0x3C80_0000 {
        let nm = mag - 0x3C00_0000;
        let nlsb = (nm >> 20) & 1;
        return sign8 | (((nm + 524_287 + nlsb) >> 20) as u8);
    }
    if mag >= 0x3A00_0000 {
        let exp = mag >> 23;
        let sh = 141 - exp;
        let mant24 = (mag & 0x007F_FFFF) | 0x0080_0000;
        let half = (1u32 << (sh - 1)) - 1;
        let slsb = (mant24 >> sh) & 1;
        return sign8 | (((mant24 + half + slsb) >> sh) as u8);
    }
    sign8
}

fn sw_f32_to_e5m2(u: u32) -> u8 {
    let sign8 = ((u >> 24) as u8) & 0x80;
    let mag = u & 0x7FFF_FFFF;
    if mag > 0x7F80_0000 {
        return sign8 | 127;
    }
    if mag >= 0x4760_0000 {
        return sign8 | 123;
    }
    if mag >= 0x3880_0000 {
        let nm = mag - 0x3800_0000;
        let nlsb = (nm >> 21) & 1;
        return sign8 | (((nm + 1_048_575 + nlsb) >> 21) as u8);
    }
    if mag >= 0x3600_0000 {
        let exp = mag >> 23;
        let sh = 134 - exp;
        let mant24 = (mag & 0x007F_FFFF) | 0x0080_0000;
        let half = (1u32 << (sh - 1)) - 1;
        let slsb = (mant24 >> sh) & 1;
        return sign8 | (((mant24 + half + slsb) >> sh) as u8);
    }
    sign8
}

fn sw_e4m3_to_f16(b: u8) -> u16 {
    let u = u16::from(b);
    let sign = (u & 0x80) << 8;
    let abs7 = u & 0x7F;
    if abs7 == 127 {
        return sign | 32256;
    }
    if (abs7 >> 3) == 0 {
        let tbl: [u8; 8] = [0, 0x18, 0x1c, 0x1e, 0x20, 0x21, 0x22, 0x23];
        return sign | (u16::from(tbl[(abs7 & 7) as usize]) << 8);
    }
    sign | ((abs7 << 7) + 8192)
}

fn sw_f32_to_e2m1(u: u32) -> u8 {
    let sign4 = ((u >> 28) as u8) & 0x08;
    let mag = u & 0x7FFF_FFFF;
    if mag > 0x7F80_0000 {
        return 0;
    }
    let m3 = u8::from(mag > 0x3E80_0000)
        + u8::from(mag >= 0x3F40_0000)
        + u8::from(mag > 0x3FA0_0000)
        + u8::from(mag >= 0x3FE0_0000)
        + u8::from(mag > 0x4020_0000)
        + u8::from(mag >= 0x4060_0000)
        + u8::from(mag > 0x40A0_0000);
    sign4 | m3
}

fn sw_e2m1_to_f16(nib: u8, relu: bool) -> u16 {
    let v = nib & 0x0F;
    if relu && (v & 0x08) != 0 {
        return 0;
    }
    let sign = u16::from(v & 0x08) << 12;
    let tbl: [u8; 8] = [0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46];
    sign | (u16::from(tbl[(v & 0x07) as usize]) << 8)
}

fn sw_f32_to_e3m2(u: u32) -> u8 {
    let sign6 = ((u >> 26) as u8) & 0x20;
    let mag = u & 0x7FFF_FFFF;
    if mag > 0x7F80_0000 {
        return 0;
    }
    if mag >= 0x41E0_0000 {
        return sign6 | 0x1F;
    }
    if mag >= 0x3E80_0000 {
        let nm = mag - 0x3E00_0000;
        let nlsb = (nm >> 21) & 1;
        let rounded = ((nm + 1_048_575 + nlsb) >> 21).min(0x1F) as u8;
        return sign6 | rounded;
    }
    if mag > 0x3D00_0000 {
        let exp = mag >> 23;
        let sh = 147 - exp;
        let mant24 = (mag & 0x007F_FFFF) | 0x0080_0000;
        let half = (1u32 << (sh - 1)) - 1;
        let slsb = (mant24 >> sh) & 1;
        return sign6 | (((mant24 + half + slsb) >> sh) as u8);
    }
    sign6
}

fn sw_e3m2_to_f16(b: u8) -> u16 {
    let u = u16::from(b & 0x3F);
    let sign = (u & 0x20) << 10;
    let abs5 = u & 0x1F;
    if (abs5 >> 2) == 0 {
        let tbl: [u8; 4] = [0x00, 0x2C, 0x30, 0x32];
        return sign | (u16::from(tbl[(abs5 & 3) as usize]) << 8);
    }
    sign | ((abs5 << 8) + 12288)
}

fn sw_f32_to_e2m3(u: u32) -> u8 {
    let sign6 = ((u >> 26) as u8) & 0x20;
    let mag = u & 0x7FFF_FFFF;
    if mag > 0x7F80_0000 {
        return 0;
    }
    if mag >= 0x40F0_0000 {
        return sign6 | 0x1F;
    }
    if mag >= 0x3F80_0000 {
        let nm = mag - 0x3F00_0000;
        let nlsb = (nm >> 20) & 1;
        let rounded = ((nm + 524_287 + nlsb) >> 20).min(0x1F) as u8;
        return sign6 | rounded;
    }
    if mag > 0x3D80_0000 {
        let exp = mag >> 23;
        let sh = 149 - exp;
        let mant24 = (mag & 0x007F_FFFF) | 0x0080_0000;
        let half = (1u32 << (sh - 1)) - 1;
        let slsb = (mant24 >> sh) & 1;
        return sign6 | (((mant24 + half + slsb) >> sh) as u8);
    }
    sign6
}

fn sw_e2m3_to_f16(b: u8) -> u16 {
    let u = u16::from(b & 0x3F);
    let sign = (u & 0x20) << 10;
    let abs5 = u & 0x1F;
    if (abs5 >> 3) == 0 {
        let tbl: [u8; 8] = [0x00, 0x30, 0x34, 0x36, 0x38, 0x39, 0x3A, 0x3B];
        return sign | (u16::from(tbl[(abs5 & 7) as usize]) << 8);
    }
    sign | ((abs5 << 7) + 14336)
}

fn sw_f32_to_ue8m0(u: u32, rp: bool, sat: bool) -> u8 {
    let mag = u & 0x7FFF_FFFF;
    if mag == 0 {
        return 0;
    }
    if (u & 0x8000_0000) != 0 || mag > 0x7F80_0000 {
        return 0xFF;
    }
    if mag == 0x7F80_0000 {
        return if sat { 0xFE } else { 0xFF };
    }
    let exp = mag >> 23;
    let mant = mag & 0x007F_FFFF;
    let raw_code = if exp == 0 {
        u32::from(rp && mag > 0x0040_0000)
    } else {
        exp + u32::from(rp && mant != 0)
    };
    if raw_code >= 255 {
        if sat { 0xFE } else { 0xFF }
    } else {
        raw_code as u8
    }
}

fn sw_ue8m0_to_bf16(b: u8) -> u16 {
    match b {
        0x00 => 0x0040,
        0xFF => 0x7FC0,
        e => u16::from(e) << 7,
    }
}

/// Supported PTX `mma.sync.aligned` shapes lowered to hardware `MFMA`/`WMMA` intrinsics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MmaSyncKind {
    F32F16M16N8K16 = 1,
    F32Bf16M16N8K16 = 2,
    S32S8M16N8K32 = 3,
    F32E4m3E4m3M16N8K32 = 4,
    F32E4m3E5m2M16N8K32 = 5,
    F32E5m2E4m3M16N8K32 = 6,
    F32E5m2E5m2M16N8K32 = 7,
}

impl MmaSyncKind {
    const fn fb_suffix(self) -> &'static str {
        match self {
            Self::F32F16M16N8K16 => "f32_f16_m16n8k16",
            Self::F32Bf16M16N8K16 => "f32_bf16_m16n8k16",
            Self::S32S8M16N8K32 => "s32_s8_m16n8k32",
            Self::F32E4m3E4m3M16N8K32 => "f32_e4m3_e4m3_m16n8k32",
            Self::F32E4m3E5m2M16N8K32 => "f32_e4m3_e5m2_m16n8k32",
            Self::F32E5m2E4m3M16N8K32 => "f32_e5m2_e4m3_m16n8k32",
            Self::F32E5m2E5m2M16N8K32 => "f32_e5m2_e5m2_m16n8k32",
        }
    }

    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::F32F16M16N8K16),
            2 => Ok(Self::F32Bf16M16N8K16),
            3 => Ok(Self::S32S8M16N8K32),
            4 => Ok(Self::F32E4m3E4m3M16N8K32),
            5 => Ok(Self::F32E4m3E5m2M16N8K32),
            6 => Ok(Self::F32E5m2E4m3M16N8K32),
            7 => Ok(Self::F32E5m2E5m2M16N8K32),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown MmaSyncKind tag {tag}"
            ))),
        }
    }

    pub const fn is_fp8(self) -> bool {
        matches!(
            self,
            Self::F32E4m3E4m3M16N8K32
                | Self::F32E4m3E5m2M16N8K32
                | Self::F32E5m2E4m3M16N8K32
                | Self::F32E5m2E5m2M16N8K32
        )
    }

    const fn fp8_operand_pair(self) -> Option<(bool, bool)> {
        match self {
            Self::F32E4m3E4m3M16N8K32 => Some((false, false)),
            Self::F32E4m3E5m2M16N8K32 => Some((false, true)),
            Self::F32E5m2E4m3M16N8K32 => Some((true, false)),
            Self::F32E5m2E5m2M16N8K32 => Some((true, true)),
            _ => None,
        }
    }
}

/// Kernel parameter descriptor in AMDA IR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrParam {
    pub name: String,
    pub ty: IrType,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
    pub is_global_ptr: bool,
}

/// Packed FP16x2 vector operation lowered to `<2 x half>` in LLVM IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum F16x2Op {
    Add = 1,
    Sub = 2,
    Mul = 3,
    Fma = 4,
    Neg = 5,
    Abs = 6,
    Min = 7,
    Max = 8,
}

impl F16x2Op {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::Add),
            2 => Ok(Self::Sub),
            3 => Ok(Self::Mul),
            4 => Ok(Self::Fma),
            5 => Ok(Self::Neg),
            6 => Ok(Self::Abs),
            7 => Ok(Self::Min),
            8 => Ok(Self::Max),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown F16x2Op tag {tag}"
            ))),
        }
    }
}

/// Float-to-integral-value rounding modifier on `cvt.{rni,rzi,rmi,rpi}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum FloatRoundIntMode {
    Rni = 1,
    Rzi = 2,
    Rmi = 3,
    Rpi = 4,
}

impl FloatRoundIntMode {
    fn from_modifiers(mods: &[String]) -> Option<Self> {
        for m in mods {
            match m.as_str() {
                "rni" => return Some(Self::Rni),
                "rzi" => return Some(Self::Rzi),
                "rmi" => return Some(Self::Rmi),
                "rpi" => return Some(Self::Rpi),
                _ => {}
            }
        }
        None
    }

    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            1 => Ok(Self::Rni),
            2 => Ok(Self::Rzi),
            3 => Ok(Self::Rmi),
            4 => Ok(Self::Rpi),
            _ => Err(CompileError::InvalidIrPayload(format!(
                "unknown FloatRoundIntMode tag {tag}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BarRedOp {
    Or = 0,
    And = 1,
    Popc = 2,
}

impl BarRedOp {
    fn from_tag(tag: u8) -> Result<Self, CompileError> {
        match tag {
            0 => Ok(Self::Or),
            1 => Ok(Self::And),
            2 => Ok(Self::Popc),
            other => Err(CompileError::InvalidIrPayload(format!(
                "unknown BarRedOp tag {other}"
            ))),
        }
    }
}

/// Direct LLVM intrinsic / vector-IR specialization attached to an instruction range `[start_pc..=end_pc]`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum LlvmCustomOp {
    Floating {
        mode: u8,
        ftz: bool,
        precise: bool,
        propagate_nan: bool,
        op: Box<IrOp>,
        round_int: Option<FloatRoundIntMode>,
        sat: bool,
    },
    Clz {
        dst: u32,
        src: IrOperand,
        is_64: bool,
    },
    Popc {
        dst: u32,
        src: IrOperand,
        is_64: bool,
    },
    Brev {
        dst: u32,
        src: IrOperand,
        is_64: bool,
    },
    F16x2 {
        op: F16x2Op,
        sat: bool,
        dst: u32,
        a: IrOperand,
        b: Option<IrOperand>,
        c: Option<IrOperand>,
    },
    CvtRound {
        dst: u32,
        dst_ty: IrType,
        src_ty: IrType,
        src: IrOperand,
        round_int: Option<FloatRoundIntMode>,
        sat: bool,
        satfinite: bool,
    },
    ReadCycleCounter {
        dst: u32,
        is_64: bool,
    },
    VolatileLoad {
        dst: u32,
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
    },
    VolatileStore {
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
        src: IrOperand,
    },
    VolatileVecLoad {
        dsts: Vec<u32>,
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
    },
    VolatileVecStore {
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
        srcs: Vec<IrOperand>,
    },
    VecLoad {
        dsts: Vec<u32>,
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
    },
    VecStore {
        ty: IrType,
        space: AddressSpace,
        base: IrOperand,
        offset: i64,
        srcs: Vec<IrOperand>,
    },
    IsSpaceP {
        dst: u32,
        src: IrOperand,
        space: AddressSpace,
    },
    CvtBf16x2FromF32 {
        dst: u32,
        hi: IrOperand,
        lo: IrOperand,
    },
    Cttz {
        dst: u32,
        src: IrOperand,
        is_64: bool,
    },
    BarRed {
        dst: u32,
        pred_reg: u32,
        op: BarRedOp,
        slot_off: u32,
    },
}

/// Span `[start_pc..=end_pc]` in `IrKernel::insts` replaced with native LLVM IR during Tier 1 emission.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LlvmSpan {
    pub start_pc: u32,
    pub end_pc: u32,
    pub op: LlvmCustomOp,
}

/// Module- or kernel-scope `.global` variable (including `.attribute(.managed)`) lowered to a
/// writable `addrspace(1)` LLVM global symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrGlobalVar {
    pub name: String,
    pub align: u32,
    pub size: u32,
    pub init_bytes: Vec<u8>,
    pub is_managed: bool,
}

/// Lowered PTX `.func` emitted as a real LLVM IR helper function (used for direct/mutual recursion).
#[derive(Debug, Clone, PartialEq)]
pub struct IrFunc {
    pub name: String,
    pub params: Vec<IrType>,
    pub ret_tys: Vec<IrType>,
    pub reg_types: Vec<IrType>,
    pub shared_bytes: u32,
    pub private_bytes: u32,
    pub insts: Vec<IrInst>,
    pub global_vars: Vec<IrGlobalVar>,
    pub const_data: Vec<u8>,
}

/// Lowered AMDA IR kernel ready for LLVM IR emission or virtual GPU execution.
#[derive(Debug, Clone, PartialEq)]
pub struct IrKernel {
    pub name: String,
    pub params: Vec<IrParam>,
    /// Register table storing the IR type of each `Reg(idx)`.
    pub reg_types: Vec<IrType>,
    /// Static LDS shared memory required per workgroup in bytes.
    pub shared_bytes: u32,
    /// Static `.local` private scratch memory required per work-item in bytes.
    pub private_bytes: u32,
    /// Legalized wavefront execution mode.
    pub wave_mode: WaveMode,
    /// Instruction stream.
    pub insts: Vec<IrInst>,
    /// Computed HSACO metadata.
    pub metadata: KernelMetadata,
    /// Packed `.const` / constant `.global` data emitted into `addrspace(4)`.
    pub const_data: Vec<u8>,
    /// Writable `.global` variables (including `.attribute(.managed)`) emitted into `addrspace(1)`.
    pub global_vars: Vec<IrGlobalVar>,
    /// Recursive PTX `.func` helpers lowered as real LLVM IR functions (no infinite inlining).
    pub funcs: Vec<IrFunc>,
    /// Direct LLVM intrinsic / `<2 x half>` spans for Tier 1 codegen.
    pub(crate) llvm_spans: Vec<LlvmSpan>,
    /// Starting PCs of 4-instruction runs lowered from 16-byte-aligned non-volatile
    /// `ld.global.v4.{b32,u32,s32,f32}` / `st.global.v4.{b32,u32,s32,f32}` instructions.
    /// Consumed by Tier 0 to emit native `B128` (`dwordx4`) global loads/stores without
    /// altering Tier 1 LLVM IR emission.
    pub(crate) vec4_global_pcs: Vec<u32>,
    /// Sorted `(pc, mode)` hints capturing PTX scope/ordering for `IrOp::Atomic` instructions
    /// so Tier 1 avoids forcing system-scope `acq_rel` on device-scope relaxed atomics (e.g.
    /// `atom.global.add.f64` -> `global_atomic_add_f64` on `gfx942`).
    pub(crate) atomic_modes: Vec<(u32, u8)>,
    /// Sorted PCs of non-volatile PTX `.nc` (`ld.global.nc`) loads lowered to `!invariant.load !0`.
    pub(crate) nc_load_pcs: Vec<u32>,
    pub(crate) signature: crate::ggml_fingerprint::SignatureCache,
}

/// Lowered AMDA IR module containing one or more kernels.
#[derive(Debug, Clone, PartialEq)]
pub struct IrModule {
    pub target: IsaTarget,
    pub kernels: Vec<IrKernel>,
}

/// Fusion opportunity detected between adjacent kernel launches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionCandidate {
    pub kernel_names: Vec<String>,
    pub fusion_kind: String,
    pub estimated_bandwidth_saved_pct: u32,
}

/// Analyzes adjacent kernels for cross-boundary producer-consumer fusion opportunities.
pub fn analyze_kernel_fusion(kernels: &[&IrKernel]) -> Vec<FusionCandidate> {
    let mut out = Vec::new();
    for pair in kernels.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let a_writes_global = a
            .insts
            .iter()
            .any(|i| matches!(i.op, IrOp::Store { space: AddressSpace::Global, .. }));
        let b_reads_global = b
            .insts
            .iter()
            .any(|i| matches!(i.op, IrOp::Load { space: AddressSpace::Global, .. }));
        if a_writes_global && b_reads_global && a.shared_bytes == 0 && b.shared_bytes == 0 {
            out.push(FusionCandidate {
                kernel_names: vec![a.name.clone(), b.name.clone()],
                fusion_kind: "ElementwiseProducerConsumer".to_owned(),
                estimated_bandwidth_saved_pct: 33,
            });
        }
    }
    out
}

/// Lowers a parsed [`PtxModule`] into an AMDA [`IrModule`] legalized for `target`.
/// Lowers a parsed [`PtxModule`] into an AMDA [`IrModule`] legalized for `target`.
pub fn lower_ptx_to_ir(module: &PtxModule, target: IsaTarget) -> Result<IrModule, CompileError> {
    let (ir, gated) = lower_ptx_to_ir_partitioned(module, target)?;
    if ir.kernels.is_empty() && !gated.is_empty() {
        return Err(CompileError::LoweringError(
            gated[0]
                .1
                .strip_prefix("IR lowering error: ")
                .unwrap_or(&gated[0].1)
                .to_owned(),
        ));
    }
    Ok(ir)
}

/// Lowers `module` per-entry to AMDA IR, isolating `sm_90+`/`sm_100+` hardware-gated entries
/// (`wgmma`, `tcgen05`, TMA tensor-map, NVSwitch `multimem`, multi-CTA DSMEM) into the returned
/// `(kernel_name, reason)` list so sibling `sm_80`/`sm_89` kernels in the same module compile cleanly.
pub fn lower_ptx_to_ir_partitioned(
    module: &PtxModule,
    target: IsaTarget,
) -> Result<(IrModule, Vec<(String, String)>), CompileError> {
    let keep_hw_mma_sync = crate::cache::tier1_has_external_llvm()
        && crate::mmq::mmq_matrix_supported(target)
        && std::env::var("AMDA_DISABLE_HW_MMA_SYNC").as_deref() != Ok("1");
    let (work_mod, mut gated) =
        if crate::ptx::legalize_sm80::module_needs_sm80_legalization_with_options(
            module,
            keep_hw_mma_sync,
        ) {
            crate::ptx::legalize_sm80::legalize_sm80_partitioned(module, keep_hw_mma_sync)?
        } else {
            (module.clone(), Vec::new())
        };
    let mut kernels = Vec::with_capacity(work_mod.kernels.len());
    for ptx_k in &work_mod.kernels {
        match lower_kernel(&work_mod, ptx_k, target) {
            Ok(ir_k) => kernels.push(ir_k),
            Err(e) if crate::ptx::legalize_sm80::is_sm90_plus_hardware_gated_error(&e) => {
                gated.push((ptx_k.name.clone(), e.to_string()));
            }
            Err(e) => return Err(e),
        }
    }
    Ok((IrModule { target, kernels }, gated))
}

fn lower_kernel(
    module: &PtxModule,
    ptx_k: &PtxKernel,
    target: IsaTarget,
) -> Result<IrKernel, CompileError> {
    let func_map: HashMap<&str, &PtxFunc> =
        module.funcs.iter().map(|f| (f.name.as_str(), f)).collect();
    let recursive_funcs = detect_recursive_funcs(&module.funcs);

    // 1. Register allocation map
    let mut reg_map: HashMap<String, u32> = HashMap::new();
    let mut reg_types: Vec<IrType> = Vec::new();

    for decl in &ptx_k.regs {
        let ir_ty = IrType::from_ptx(decl.ty);
        match decl.count {
            Some(n) => {
                for idx in 0..n {
                    let name = format!("{}{idx}", decl.prefix);
                    if let std::collections::hash_map::Entry::Vacant(e) = reg_map.entry(name) {
                        let id = reg_types.len() as u32;
                        e.insert(id);
                        reg_types.push(ir_ty);
                    }
                }
            }
            None => {
                if !reg_map.contains_key(&decl.prefix) {
                    let id = reg_types.len() as u32;
                    reg_map.insert(decl.prefix.clone(), id);
                    reg_types.push(ir_ty);
                }
            }
        }
    }

    // 2. Shared memory symbol table (module-level + kernel-level, incl. `.extern .shared`)
    let mut shared_offsets: HashMap<String, u32> = HashMap::new();
    let mut shared_bytes = 0u32;
    for s in module
        .shared_decls
        .iter()
        .chain(ptx_k.shared_decls.iter())
        .filter(|s| !s.is_extern)
    {
        let align = s.align.max(s.ty.byte_size()).max(1);
        shared_bytes = align_up_u32(shared_bytes, align);
        shared_offsets.insert(s.name.clone(), shared_bytes);
        shared_bytes += s.ty.byte_size() * s.count.max(1);
    }
    let has_bar_red = {
        let stmt_has_bar_red = |st: &PtxStatement| {
            matches!(
                st,
                PtxStatement::Instruction(i)
                    if matches!(i.opcode.as_str(), "bar" | "barrier")
                        && i.modifiers.iter().any(|m| m == "red")
            )
        };
        let has_call = ptx_k
            .statements
            .iter()
            .any(|st| matches!(st, PtxStatement::Instruction(i) if i.opcode == "call"));
        ptx_k.statements.iter().any(stmt_has_bar_red)
            || (has_call
                && module
                    .funcs
                    .iter()
                    .flat_map(|f| f.statements.iter())
                    .any(stmt_has_bar_red))
    };
    let bar_red_shared_offset = if has_bar_red {
        shared_bytes = align_up_u32(shared_bytes, 4);
        let off = shared_bytes;
        shared_bytes += 4;
        Some(off)
    } else {
        None
    };
    shared_bytes = align_up_u32(shared_bytes, 16);
    for s in module
        .shared_decls
        .iter()
        .chain(ptx_k.shared_decls.iter())
        .filter(|s| s.is_extern)
    {
        let align = s.align.max(s.ty.byte_size()).max(1);
        let ext_off = align_up_u32(shared_bytes, align);
        shared_offsets.insert(s.name.clone(), ext_off);
    }

    // 2b. Module- and kernel-scope `.const` / `.global` allocations.
    // Managed `.global .attribute(.managed)` symbols become writable `addrspace(1)` globals;
    // `.const` and non-managed `.global` stay packed into `const_data` (`addrspace(4)`).
    let mut const_offsets: HashMap<String, u32> = HashMap::new();
    let mut const_data: Vec<u8> = Vec::new();
    let mut global_sym_map: HashMap<String, u32> = HashMap::new();
    let mut global_vars: Vec<IrGlobalVar> = Vec::new();
    for c in module
        .const_decls
        .iter()
        .chain(ptx_k.const_decls.iter())
        .chain(module.funcs.iter().flat_map(|f| f.const_decls.iter()))
        .filter(|c| !c.is_extern)
    {
        if c.is_managed {
            if global_sym_map.contains_key(&c.name) {
                continue;
            }
            let align = c.align.max(c.ty.byte_size()).max(1);
            let size = c
                .init_bytes
                .len()
                .max((c.count.max(1) * c.ty.byte_size()) as usize) as u32;
            let mut init_bytes = c.init_bytes.clone();
            if init_bytes.len() < size as usize {
                init_bytes.resize(size as usize, 0);
            }
            let idx = global_vars.len() as u32;
            global_sym_map.insert(c.name.clone(), idx);
            global_vars.push(IrGlobalVar {
                name: c.name.clone(),
                align,
                size,
                init_bytes,
                is_managed: true,
            });
            continue;
        }
        if const_offsets.contains_key(&c.name) {
            continue;
        }
        let align = c.align.max(c.ty.byte_size()).max(1);
        let aligned_off = align_up_u32(const_data.len() as u32, align);
        const_data.resize(aligned_off as usize, 0);
        const_offsets.insert(c.name.clone(), aligned_off);
        const_data.extend_from_slice(&c.init_bytes);
    }

    // 2c. Per-thread `.local` private scratch allocations
    let mut local_offsets: HashMap<String, u32> = HashMap::new();
    let mut private_bytes = 0u32;
    for l in &ptx_k.local_decls {
        let align = l.align.max(l.ty.byte_size()).max(1);
        private_bytes = align_up_u32(private_bytes, align);
        local_offsets.insert(l.name.clone(), private_bytes);
        private_bytes += l.ty.byte_size() * l.count.max(1);
    }
    private_bytes = align_up_u32(private_bytes, 16);

    // 3. Determine which params are used as global pointers via cvta/global ld/st
    let mut param_name_to_idx: HashMap<String, u32> = HashMap::new();
    for (idx, p) in ptx_k.params.iter().enumerate() {
        param_name_to_idx.insert(p.name.clone(), idx as u32);
    }

    // Track register address spaces for legalization
    let mut reg_spaces: HashMap<u32, AddressSpace> = HashMap::new();
    let mut ptr_params: HashSet<u32> = HashSet::new();
    let mut addr_taken_params: HashSet<u32> = HashSet::new();
    let mut uses_warp_ops = false;

    // Pre-scan for `ld.param` -> `cvta.to.global` provenance and warp instructions (kernel + helpers)
    let mut param_dest_regs: HashMap<u32, u32> = HashMap::new();
    for stmt in ptx_k
        .statements
        .iter()
        .chain(module.funcs.iter().flat_map(|f| f.statements.iter()))
    {
        if let PtxStatement::Instruction(inst) = stmt {
            if matches!(
                inst.opcode.as_str(),
                "shfl" | "vote" | "activemask" | "match" | "elect" | "mma"
            ) {
                uses_warp_ops = true;
            }
            if inst.opcode == "ld" && inst.modifiers.iter().any(|m| m == "param") {
                if let (Some(PtxOperand::Reg(dst)), Some(PtxOperand::Mem { base, .. })) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    if let (Some(&reg_id), Some(&pidx)) =
                        (reg_map.get(dst), param_name_to_idx.get(base))
                    {
                        param_dest_regs.insert(reg_id, pidx);
                    }
                }
            }
            if inst.opcode == "cvta" && inst.modifiers.iter().any(|m| m == "global") {
                if let (Some(PtxOperand::Reg(dst)), Some(PtxOperand::Reg(src))) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    if let Some(&src_id) = reg_map.get(src) {
                        if let Some(&pidx) = param_dest_regs.get(&src_id) {
                            ptr_params.insert(pidx);
                        }
                    }
                    if let Some(&dst_id) = reg_map.get(dst) {
                        reg_spaces.insert(dst_id, AddressSpace::Global);
                    }
                }
            }
            for op in &inst.operands {
                if operand_mentions_warp_reg(op) {
                    uses_warp_ops = true;
                }
                collect_addr_taken_params(op, &param_name_to_idx, &mut addr_taken_params);
            }
        }
    }

    // 4. Compute kernarg offsets & metadata
    let mut ir_params = Vec::with_capacity(ptx_k.params.len());
    let mut arg_metas = Vec::with_capacity(ptx_k.params.len());
    let mut offset = 0u32;

    for (idx, p) in ptx_k.params.iter().enumerate() {
        let ir_ty = IrType::from_ptx(p.ty);
        let size = p.ty.byte_size() * p.count.max(1);
        let is_global_ptr = size == 8
            && p.count <= 1
            && (p.is_ptr
                || ptr_params.contains(&(idx as u32))
                || matches!(p.ty, PtxType::U64 | PtxType::B64));
        // Only non-pointer aggregate (`byref([N x i8])`) params honor explicit PTX `.align N`
        // in AMDGPU kernarg layout; scalar and pointer params always use natural LLVM ABI
        // alignment because PTX `.ptr .global .align N` specifies pointee alignment.
        let natural_align = size.min(8).next_power_of_two();
        let align = if !is_global_ptr && size > p.ty.byte_size() {
            p.align.unwrap_or(natural_align).clamp(1, 16)
        } else {
            natural_align
        };
        offset = align_up_u32(offset, align);

        // LLVM's `NonGlobalValueMaxNameSize` defaults to 1024 bytes and truncates longer SSA
        // argument names (`%arg_...`), causing `LLParser` to fail with `redefinition of argument`.
        let ir_param_name = if p.name.len() > 256 {
            format!("__p{idx}")
        } else {
            sanitize_llvm_ident(&p.name)
        };
        ir_params.push(IrParam {
            name: ir_param_name,
            ty: ir_ty,
            offset,
            size,
            align,
            is_global_ptr,
        });
        arg_metas.push(KernelArgMetadata {
            name: p.name.clone(),
            offset,
            size,
            value_kind: if is_global_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        });
        offset += size;
    }
    let kernarg_segment_size = align_up_u32(offset, 8);

    // 5. Lower instructions with address space inference and `.func` inlining
    let mut insts = Vec::with_capacity(ptx_k.statements.len());
    let mut llvm_spans = Vec::new();
    let mut vec4_global_pcs = Vec::new();
    let mut atomic_modes = Vec::new();
    let mut nc_load_pcs = Vec::new();
    let mut carry_reg: Option<u32> = None;

    // Spill scalar/pointer and small (< 256 B) address-taken kernel parameters into 8-byte-aligned
    // `.local` private scratch so unaligned 2..255 B functor/iterator structs never hit hardware
    // SMEM `s_load_dword` alignment truncation; large aggregate `byref([N x i8])` parameters
    // (`p.size >= 256`, such as PyTorch `multi_tensor_apply_kernel`'s 25.7 KiB `TensorListMetadata`)
    // remain zero-copy directly in 64-bit `addrspace(4)` kernarg memory (`%arg_{p.name}`).
    const ZERO_COPY_BYREF_MIN_BYTES: u32 = 256;
    if !addr_taken_params.is_empty() {
        let mut sorted_pidxs: Vec<u32> = addr_taken_params.into_iter().collect();
        sorted_pidxs.sort_unstable();
        for pidx in sorted_pidxs {
            if let Some(p) = ir_params.get(pidx as usize) {
                if p.size >= ZERO_COPY_BYREF_MIN_BYTES && p.size > p.ty.byte_size() {
                    continue;
                }
                private_bytes = align_up_u32(private_bytes, 8);
                let slot_off = private_bytes;
                let raw_name = ptx_k
                    .params
                    .get(pidx as usize)
                    .map_or_else(|| p.name.clone(), |raw| raw.name.clone());
                local_offsets.insert(raw_name, slot_off);
                private_bytes = align_up_u32(private_bytes + p.size.max(1), 8);

                let mut cur = 0u32;
                while cur < p.size {
                    let rem = p.size - cur;
                    let (chunk_ty, step) = if rem >= 8 && cur.is_multiple_of(8) {
                        (IrType::U64, 8u32)
                    } else if rem >= 4 && cur.is_multiple_of(4) {
                        (IrType::U32, 4u32)
                    } else {
                        (IrType::U8, 1u32)
                    };
                    let tmp = reg_types.len() as u32;
                    reg_types.push(chunk_ty);
                    insts.push(IrInst {
                        pred: None,
                        op: IrOp::LoadParam {
                            dst: tmp,
                            ty: chunk_ty,
                            param_idx: pidx,
                            offset: cur,
                        },
                    });
                    insts.push(IrInst {
                        pred: None,
                        op: IrOp::Store {
                            ty: chunk_ty,
                            space: AddressSpace::Private,
                            base: IrOperand::LocalOffset(slot_off),
                            offset: i64::from(cur),
                            src: IrOperand::Reg(tmp),
                        },
                    });
                    cur += step;
                }
            }
        }
        private_bytes = align_up_u32(private_bytes, 16);
    }

    let cluster_ctas = ptx_k
        .cluster_dim
        .map_or(1u64, |[cx, cy, cz]| u64::from(cx) * u64::from(cy) * u64::from(cz))
        .max(1);
    let mut max_private_bytes = private_bytes;
    let mut inline_stack: Vec<String> = Vec::new();
    let mut called_recursive: Vec<String> = Vec::new();
    let mut inline_ctx = LowerCtx {
        target,
        cluster_ctas,
        func_map: &func_map,
        recursive_funcs: &recursive_funcs,
        inline_stack: &mut inline_stack,
        called_recursive: &mut called_recursive,
        reg_map: &mut reg_map,
        reg_types: &mut reg_types,
        reg_spaces: &mut reg_spaces,
        param_map: &param_name_to_idx,
        shared_offsets: &shared_offsets,
        const_offsets: &const_offsets,
        global_sym_map: &global_sym_map,
        local_offsets: &mut local_offsets,
        private_bytes: &mut private_bytes,
        max_private_bytes: &mut max_private_bytes,
        carry_reg: &mut carry_reg,
        llvm_spans: &mut llvm_spans,
        vec4_global_pcs: &mut vec4_global_pcs,
        atomic_modes: &mut atomic_modes,
        nc_load_pcs: &mut nc_load_pcs,
        bar_red_shared_offset,
        inline_counter: 0,
    };

    for stmt in &ptx_k.statements {
        match stmt {
            PtxStatement::Label(lbl) => insts.push(IrInst {
                pred: None,
                op: IrOp::Label(lbl.clone()),
            }),
            PtxStatement::Instruction(inst) => {
                lower_instruction(
                    inst,
                    &mut inline_ctx,
                    &HashMap::new(),
                    &HashMap::new(),
                    None,
                    &mut insts,
                    0,
                )?;
            }
        }
    }
    private_bytes = private_bytes.max(max_private_bytes);

    // Lower any recursive `.func` transitively called by this kernel exactly once into `IrFunc`.
    let mut lowered_funcs: Vec<IrFunc> = Vec::new();
    let mut lowered_func_names: HashSet<String> = HashSet::new();
    let mut worklist = called_recursive;
    while let Some(fname) = worklist.pop() {
        if !lowered_func_names.insert(fname.clone()) {
            continue;
        }
        let Some(&pfunc) = func_map.get(fname.as_str()) else {
            continue;
        };
        let (ir_fn, extra_callees) = lower_recursive_func(
            pfunc,
            target,
            &func_map,
            &recursive_funcs,
            &shared_offsets,
            &const_offsets,
            &global_sym_map,
            &global_vars,
            &const_data,
        )?;
        if ir_fn.name.starts_with("__amda_noinline_mma_")
            || ir_fn.insts.iter().any(|i| {
                matches!(i.op, IrOp::WarpShuffle { .. } | IrOp::WarpVote { .. })
            })
        {
            uses_warp_ops = true;
        }
        lowered_funcs.push(ir_fn);
        for c in extra_callees {
            if !lowered_func_names.contains(&c) {
                worklist.push(c);
            }
        }
    }

    let wave_mode = if target.is_rdna() {
        WaveMode::NativeWave32
    } else if uses_warp_ops {
        WaveMode::EmulatedWave32OnWave64
    } else {
        WaveMode::NativeWave64
    };

    let max_flat_workgroup_size = ptx_k
        .maxntid
        .or(ptx_k.reqntid)
        .map(|[x, y, z]| x.saturating_mul(y).saturating_mul(z).clamp(1, 1024))
        .unwrap_or(1024);

    let metadata = KernelMetadata {
        name: ptx_k.name.clone(),
        symbol: format!("{}.kd", ptx_k.name),
        kernarg_segment_size,
        group_segment_fixed_size: shared_bytes,
        private_segment_fixed_size: private_bytes,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size,
        args: arg_metas,
    };

    nc_load_pcs.sort_unstable();
    nc_load_pcs.dedup();
    let local_escaped_for_coalesce = insts.iter().any(inst_escapes_local_ptr)
        || lowered_funcs
            .iter()
            .any(|f| f.insts.iter().any(inst_escapes_local_ptr));
    coalesce_adjacent_vec_spans(
        &insts,
        &ir_params,
        &reg_types,
        &mut llvm_spans,
        &nc_load_pcs,
        private_bytes,
        shared_bytes,
        !const_data.is_empty(),
        !lowered_funcs.is_empty(),
        local_escaped_for_coalesce,
    );

    Ok(IrKernel {
        name: ptx_k.name.clone(),
        params: ir_params,
        reg_types,
        shared_bytes,
        private_bytes,
        wave_mode,
        insts,
        metadata,
        const_data,
        global_vars,
        funcs: lowered_funcs,
        llvm_spans,
        vec4_global_pcs,
        atomic_modes,
        nc_load_pcs,
        signature: Default::default(),
    })
}

fn operand_mentions_warp_reg(op: &PtxOperand) -> bool {
    match op {
        PtxOperand::Reg(r) | PtxOperand::NegatedReg(r) => matches!(
            r.as_str(),
            "%laneid"
                | "%lanemask_eq"
                | "%lanemask_lt"
                | "%lanemask_le"
                | "%lanemask_gt"
                | "%lanemask_ge"
        ),
        PtxOperand::Tuple(items) => items.iter().any(operand_mentions_warp_reg),
        _ => false,
    }
}

struct LowerCtx<'a> {
    target: IsaTarget,
    cluster_ctas: u64,
    func_map: &'a HashMap<&'a str, &'a PtxFunc>,
    recursive_funcs: &'a HashSet<String>,
    inline_stack: &'a mut Vec<String>,
    called_recursive: &'a mut Vec<String>,
    reg_map: &'a mut HashMap<String, u32>,
    reg_types: &'a mut Vec<IrType>,
    reg_spaces: &'a mut HashMap<u32, AddressSpace>,
    param_map: &'a HashMap<String, u32>,
    shared_offsets: &'a HashMap<String, u32>,
    const_offsets: &'a HashMap<String, u32>,
    global_sym_map: &'a HashMap<String, u32>,
    local_offsets: &'a mut HashMap<String, u32>,
    private_bytes: &'a mut u32,
    max_private_bytes: &'a mut u32,
    carry_reg: &'a mut Option<u32>,
    llvm_spans: &'a mut Vec<LlvmSpan>,
    vec4_global_pcs: &'a mut Vec<u32>,
    atomic_modes: &'a mut Vec<(u32, u8)>,
    nc_load_pcs: &'a mut Vec<u32>,
    bar_red_shared_offset: Option<u32>,
    inline_counter: u32,
}

fn extract_call_callee(inst: &PtxInstruction) -> Option<&str> {
    match inst.operands.as_slice() {
        [PtxOperand::Tuple(_), PtxOperand::Ident(fname), PtxOperand::Tuple(_), ..]
        | [PtxOperand::Ident(fname), PtxOperand::Tuple(_), ..]
        | [PtxOperand::Ident(fname)]
        | [PtxOperand::Reg(_), PtxOperand::Ident(fname), PtxOperand::Tuple(_), ..] => {
            Some(fname.as_str())
        }
        _ => None,
    }
}

/// Computes the set of PTX `.func` names that participate in a call-graph cycle (direct or mutual
/// recursion) so they are lowered as real LLVM IR functions instead of being infinitely inlined.
fn detect_recursive_funcs(funcs: &[PtxFunc]) -> HashSet<String> {
    let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
    let known: HashSet<&str> = funcs.iter().map(|f| f.name.as_str()).collect();
    for f in funcs {
        let mut callees = Vec::new();
        for stmt in &f.statements {
            if let PtxStatement::Instruction(inst) = stmt {
                if inst.opcode == "call" {
                    if let Some(callee) = extract_call_callee(inst) {
                        if known.contains(callee) && !callees.contains(&callee) {
                            callees.push(callee);
                        }
                    }
                }
            }
        }
        adj.insert(f.name.as_str(), callees);
    }

    let mut recursive = HashSet::new();
    for f in funcs {
        if f.name.starts_with("__amda_noinline_") {
            recursive.insert(f.name.clone());
            continue;
        }
        let start = f.name.as_str();
        let mut stack: Vec<&str> = adj.get(start).cloned().unwrap_or_default();
        let mut visited: HashSet<&str> = HashSet::new();
        while let Some(cur) = stack.pop() {
            if cur == start {
                recursive.insert(start.to_owned());
                break;
            }
            if !visited.insert(cur) {
                continue;
            }
            if let Some(nexts) = adj.get(cur) {
                stack.extend(nexts.iter().copied());
            }
        }
    }
    recursive
}

#[allow(clippy::too_many_arguments)]
fn lower_recursive_func(
    func: &PtxFunc,
    target: IsaTarget,
    func_map: &HashMap<&str, &PtxFunc>,
    recursive_funcs: &HashSet<String>,
    shared_offsets: &HashMap<String, u32>,
    const_offsets: &HashMap<String, u32>,
    global_sym_map: &HashMap<String, u32>,
    global_vars: &[IrGlobalVar],
    const_data: &[u8],
) -> Result<(IrFunc, Vec<String>), CompileError> {
    let mut reg_map: HashMap<String, u32> = HashMap::new();
    let mut reg_types: Vec<IrType> = Vec::new();
    let mut reg_spaces: HashMap<u32, AddressSpace> = HashMap::new();
    let mut local_in_params: HashMap<String, u32> = HashMap::new();
    let mut local_ret_params: HashMap<String, u32> = HashMap::new();
    let mut params: Vec<IrType> = Vec::with_capacity(func.in_params.len());
    let mut ret_tys: Vec<IrType> = Vec::with_capacity(func.ret_params.len());

    // Reserve vregs `0..in_params.len()` for input params and `in_params.len()..+ret_params.len()`
    // for return params so LLVM IR emission can bind arguments/returns purely by index.
    for p in &func.in_params {
        let pty = IrType::from_ptx(p.ty);
        let vreg = reg_types.len() as u32;
        reg_types.push(pty);
        params.push(pty);
        local_in_params.insert(p.name.clone(), vreg);
        if p.name.starts_with('%') {
            reg_map.insert(p.name.clone(), vreg);
        }
    }
    for p in &func.ret_params {
        let rty = IrType::from_ptx(p.ty);
        let vreg = reg_types.len() as u32;
        reg_types.push(rty);
        ret_tys.push(rty);
        local_ret_params.insert(p.name.clone(), vreg);
        if p.name.starts_with('%') {
            reg_map.insert(p.name.clone(), vreg);
        }
    }
    for decl in &func.regs {
        let ir_ty = IrType::from_ptx(decl.ty);
        match decl.count {
            Some(n) => {
                for ridx in 0..n {
                    let rname = format!("{}{ridx}", decl.prefix);
                    reg_map.entry(rname).or_insert_with(|| {
                        let vreg = reg_types.len() as u32;
                        reg_types.push(ir_ty);
                        vreg
                    });
                }
            }
            None => {
                if !reg_map.contains_key(&decl.prefix) {
                    let vreg = reg_types.len() as u32;
                    reg_types.push(ir_ty);
                    reg_map.insert(decl.prefix.clone(), vreg);
                }
            }
        }
    }

    let mut local_offsets: HashMap<String, u32> = HashMap::new();
    let mut private_bytes = 0u32;
    for l in &func.local_decls {
        let align = l.align.max(l.ty.byte_size()).max(1);
        private_bytes = align_up_u32(private_bytes, align);
        local_offsets.insert(l.name.clone(), private_bytes);
        private_bytes += l.ty.byte_size() * l.count.max(1);
    }
    private_bytes = align_up_u32(private_bytes, 16);

    let mut max_private_bytes = private_bytes;
    let mut inline_stack = Vec::new();
    let mut called_recursive = Vec::new();
    let empty_pmap = HashMap::new();
    let mut carry_reg = None;
    let mut llvm_spans = Vec::new();
    let mut vec4_global_pcs = Vec::new();
    let mut atomic_modes = Vec::new();
    let mut nc_load_pcs = Vec::new();
    let mut insts = Vec::with_capacity(func.statements.len());

    {
        let mut ctx = LowerCtx {
            target,
            cluster_ctas: 1,
            func_map,
            recursive_funcs,
            inline_stack: &mut inline_stack,
            called_recursive: &mut called_recursive,
            reg_map: &mut reg_map,
            reg_types: &mut reg_types,
            reg_spaces: &mut reg_spaces,
            param_map: &empty_pmap,
            shared_offsets,
            const_offsets,
            global_sym_map,
            local_offsets: &mut local_offsets,
            private_bytes: &mut private_bytes,
            max_private_bytes: &mut max_private_bytes,
            carry_reg: &mut carry_reg,
            llvm_spans: &mut llvm_spans,
            vec4_global_pcs: &mut vec4_global_pcs,
            atomic_modes: &mut atomic_modes,
            nc_load_pcs: &mut nc_load_pcs,
            bar_red_shared_offset: None,
            inline_counter: 0,
        };
        for stmt in &func.statements {
            match stmt {
                PtxStatement::Label(lbl) => insts.push(IrInst {
                    pred: None,
                    op: IrOp::Label(lbl.clone()),
                }),
                PtxStatement::Instruction(cinst) => {
                    lower_instruction(
                        cinst,
                        &mut ctx,
                        &local_in_params,
                        &local_ret_params,
                        None,
                        &mut insts,
                        0,
                    )?;
                }
            }
        }
    }
    private_bytes = private_bytes.max(max_private_bytes);

    Ok((
        IrFunc {
            name: func.name.clone(),
            params,
            ret_tys,
            reg_types,
            shared_bytes: 0,
            private_bytes,
            insts,
            global_vars: global_vars.to_vec(),
            const_data: const_data.to_vec(),
        },
        called_recursive,
    ))
}

fn lower_bar_red(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let red_op = inst
        .modifiers
        .iter()
        .find_map(|m| match m.as_str() {
            "or" => Some("or"),
            "and" => Some("and"),
            "popc" => Some("popc"),
            _ => None,
        })
        .ok_or_else(|| {
            CompileError::LoweringError(format!(
                "unsupported bar.red modifiers: {:?}",
                inst.modifiers
            ))
        })?;
    let slot_off = ctx.bar_red_shared_offset.ok_or_else(|| {
        CompileError::LoweringError("bar.red missing reserved shared-memory slot".to_owned())
    })? as u64;

    let dst_name = expect_reg_operand(&inst.operands, 0, "bar.red dst")?;
    let dst_ty = if red_op == "popc" {
        IrType::U32
    } else {
        IrType::Pred
    };
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);

    let pred_op = inst
        .operands
        .last()
        .ok_or_else(|| CompileError::LoweringError("bar.red missing predicate operand".to_owned()))?;
    let pred_reg = match pred_op {
        PtxOperand::Reg(name) => resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred),
        PtxOperand::NegatedReg(name) => {
            let base_p = resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred);
            let inv_p = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst: inv_p,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(base_p),
                    rhs: IrOperand::ImmU64(1),
                },
            });
            inv_p
        }
        PtxOperand::ImmInt(v) => {
            let c = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Setp {
                    cmp: CmpOp::Ne,
                    dst: c,
                    ty: IrType::U32,
                    lhs: IrOperand::ImmU64(u64::from(*v != 0)),
                    rhs: IrOperand::ImmU64(0),
                },
            });
            c
        }
        _ => {
            return Err(CompileError::LoweringError(
                "bar.red expects a predicate register or immediate".to_owned(),
            ));
        }
    };

    // Convert predicate to 0/1 u32 for shared-memory reduction.
    let bar_red_start_pc = (pred.is_none()).then_some(out.len() as u32);
    let bar_red_saved_spans = ctx.llvm_spans.len();
    let contrib = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst: contrib,
            ty: IrType::U32,
            a: IrOperand::ImmU64(1),
            b: IrOperand::ImmU64(0),
            pred: pred_reg,
        },
    });

    let init_val: u64 = u64::from(red_op == "and");
    let tx = alloc_anon_reg(ctx, IrType::U32);
    let ty = alloc_anon_reg(ctx, IrType::U32);
    let tz = alloc_anon_reg(ctx, IrType::U32);
    let txy = alloc_anon_reg(ctx, IrType::U32);
    let txyz = alloc_anon_reg(ctx, IrType::U32);
    let not_t0 = alloc_anon_reg(ctx, IrType::Pred);
    let skip_lbl = format!("__amda_bar_red_skip_{}", ctx.inline_counter);
    ctx.inline_counter = ctx.inline_counter.wrapping_add(1);

    // 1. Barrier before resetting slot so prior bar.red reads finish.
    out.push(IrInst {
        pred: None,
        op: IrOp::Barrier,
    });
    // 2. Thread (0, 0, 0) initializes the 4-byte shared reduction slot.
    for (r, sr) in [
        (tx, SpecialReg::TidX),
        (ty, SpecialReg::TidY),
        (tz, SpecialReg::TidZ),
    ] {
        out.push(IrInst {
            pred: None,
            op: IrOp::Mov {
                dst: r,
                ty: IrType::U32,
                src: IrOperand::Special(sr),
            },
        });
    }
    out.push(IrInst {
        pred: None,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst: txy,
            ty: IrType::U32,
            lhs: IrOperand::Reg(tx),
            rhs: IrOperand::Reg(ty),
        },
    });
    out.push(IrInst {
        pred: None,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst: txyz,
            ty: IrType::U32,
            lhs: IrOperand::Reg(txy),
            rhs: IrOperand::Reg(tz),
        },
    });
    out.push(IrInst {
        pred: None,
        op: IrOp::Setp {
            cmp: CmpOp::Ne,
            dst: not_t0,
            ty: IrType::U32,
            lhs: IrOperand::Reg(txyz),
            rhs: IrOperand::ImmU64(0),
        },
    });
    out.push(IrInst {
        pred: Some(IrPredGuard {
            reg: not_t0,
            negated: false,
        }),
        op: IrOp::Branch(skip_lbl.clone()),
    });
    out.push(IrInst {
        pred: None,
        op: IrOp::Store {
            ty: IrType::U32,
            space: AddressSpace::Shared,
            base: IrOperand::ImmU64(slot_off),
            offset: 0,
            src: IrOperand::ImmU64(init_val),
        },
    });
    out.push(IrInst {
        pred: None,
        op: IrOp::Label(skip_lbl),
    });
    // 3. Barrier before threads atomically combine into the slot.
    out.push(IrInst {
        pred: None,
        op: IrOp::Barrier,
    });
    let atomic_op = match red_op {
        "or" => AtomicOp::Or,
        "and" => AtomicOp::And,
        _ => AtomicOp::Add,
    };
    out.push(IrInst {
        pred,
        op: IrOp::Atomic {
            op: atomic_op,
            dst: None,
            ty: IrType::U32,
            space: AddressSpace::Shared,
            base: IrOperand::ImmU64(slot_off),
            offset: 0,
            val: IrOperand::Reg(contrib),
            cmp: None,
        },
    });
    // 4. Barrier before every thread reads the reduced result.
    out.push(IrInst {
        pred: None,
        op: IrOp::Barrier,
    });
    let raw_res = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred: None,
        op: IrOp::Load {
            dst: raw_res,
            ty: IrType::U32,
            space: AddressSpace::Shared,
            base: IrOperand::ImmU64(slot_off),
            offset: 0,
        },
    });
    if red_op == "popc" {
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst,
                ty: IrType::U32,
                src: IrOperand::Reg(raw_res),
            },
        });
    } else {
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp: CmpOp::Ne,
                dst,
                ty: IrType::U32,
                lhs: IrOperand::Reg(raw_res),
                rhs: IrOperand::ImmU64(0),
            },
        });
    }
    if let Some(start_pc) = bar_red_start_pc {
        let end_pc = (out.len() - 1) as u32;
        ctx.llvm_spans.truncate(bar_red_saved_spans);
        let br_op = match red_op {
            "or" => BarRedOp::Or,
            "and" => BarRedOp::And,
            _ => BarRedOp::Popc,
        };
        ctx.llvm_spans.push(LlvmSpan {
            start_pc,
            end_pc,
            op: LlvmCustomOp::BarRed {
                dst,
                pred_reg,
                op: br_op,
                slot_off: slot_off as u32,
            },
        });
    }
    Ok(())
}

/// Software local aperture outside gfx1030 global VA. The low word is
/// the byte offset in the PTX frame, including offset zero.
pub const LOCAL_TAG: u64 = 0xffff_ffff_0000_0000;

/// Lower bound of the tagged software `.local` aperture, accommodating transient negative byte
/// offsets (e.g. `[%rd + -16]` from `.local` offset `0` -> `0xffff_fffe_ffff_fff0`) without
/// falling into `AddressSpace::Global`.
pub const LOCAL_APERTURE_MIN: u64 = 0xffff_fffe_0000_0000;

pub(crate) mod floating;

#[allow(clippy::too_many_arguments)]
fn lower_instruction(
    inst: &PtxInstruction,
    ctx: &mut LowerCtx<'_>,
    local_in_params: &HashMap<String, u32>,
    local_ret_params: &HashMap<String, u32>,
    callee_ret_label: Option<&str>,
    out: &mut Vec<IrInst>,
    inline_depth: usize,
) -> Result<(), CompileError> {
    let start = out.len();
    lower_instruction_body(
        inst,
        ctx,
        local_in_params,
        local_ret_params,
        callee_ret_label,
        out,
        inline_depth,
    )?;
    floating::attach(inst, start, ctx, out);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_instruction_body(
    inst: &PtxInstruction,
    ctx: &mut LowerCtx<'_>,
    local_in_params: &HashMap<String, u32>,
    local_ret_params: &HashMap<String, u32>,
    callee_ret_label: Option<&str>,
    out: &mut Vec<IrInst>,
    inline_depth: usize,
) -> Result<(), CompileError> {
    let pred = match &inst.pred {
        Some(p) => {
            let reg = resolve_reg(ctx.reg_map, ctx.reg_types, &p.reg, IrType::Pred);
            Some(IrPredGuard {
                reg,
                negated: p.negated,
            })
        }
        None => None,
    };

    let inst_ty = infer_inst_type(&inst.modifiers).unwrap_or(IrType::U32);
    let vec_len: usize = if inst.modifiers.iter().any(|m| m == "v8") {
        8
    } else if inst.modifiers.iter().any(|m| m == "v4") {
        4
    } else if inst.modifiers.iter().any(|m| m == "v2") {
        2
    } else {
        1
    };

    match inst.opcode.as_str() {
        "call" => {
            return inline_ptx_call(inst, pred, ctx, out, inline_depth);
        }
        "ld" => {
            if inst.modifiers.iter().any(|m| m == "shared::cluster") {
                return Err(CompileError::LoweringError(
                    "multi-CTA distributed shared memory ld.shared::cluster is not supported on AMDA targets"
                        .to_owned(),
                ));
            }
            let (base_name, offset) = expect_mem_operand(&inst.operands, 1, "ld src")?;
            let is_param_space = inst.modifiers.iter().any(|m| m == "param");
            if is_param_space {
                if let Some(&param_vreg) = local_in_params.get(base_name) {
                    if vec_len > 1 {
                        let dst_names =
                            extract_reg_list(&inst.operands[0], vec_len, "ld.param inline vector dst")?;
                        let elem_bits = inst_ty.byte_size() * 8;
                        let base_bit_off = u32::try_from(offset.max(0)).unwrap_or(0) * 8;
                        for (i, dname) in dst_names.iter().enumerate() {
                            if *dname == "_" {
                                continue;
                            }
                            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dname, inst_ty);
                            let shift = base_bit_off + (i as u32) * elem_bits;
                            let src_ty = ctx.reg_types[param_vreg as usize];
                            if shift == 0 {
                                emit_reg_copy_or_widen(dst, param_vreg, inst_ty, pred, ctx, out);
                            } else {
                                let sh_reg = alloc_anon_reg(ctx, src_ty);
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::Shr,
                                        dst: sh_reg,
                                        ty: src_ty,
                                        lhs: IrOperand::Reg(param_vreg),
                                        rhs: IrOperand::ImmU64(u64::from(shift)),
                                    },
                                });
                                emit_reg_copy_or_widen(dst, sh_reg, inst_ty, pred, ctx, out);
                            }
                        }
                        return Ok(());
                    }
                    let dst_name = expect_reg_operand(&inst.operands, 0, "ld.param inline dst")?;
                    if dst_name != "_" {
                        let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
                        emit_reg_copy_or_widen(dst, param_vreg, inst_ty, pred, ctx, out);
                    }
                    return Ok(());
                }
                if let Some(&param_idx) = ctx.param_map.get(base_name) {
                    if vec_len > 1 {
                        let dst_names =
                            extract_reg_list(&inst.operands[0], vec_len, "ld.param vector dst")?;
                        let stride = inst_ty.byte_size();
                        for (i, dname) in dst_names.iter().enumerate() {
                            if *dname == "_" {
                                continue;
                            }
                            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dname, inst_ty);
                            let off_u32 = u32::try_from(offset + (i as i64) * i64::from(stride))
                                .map_err(|_| {
                                    CompileError::LoweringError(
                                        "negative ld.param offset".to_owned(),
                                    )
                                })?;
                            emit_load_param_maybe_widen(
                                dst, inst_ty, param_idx, off_u32, pred, ctx, out,
                            );
                        }
                    } else {
                        let dst_name = expect_reg_operand(&inst.operands, 0, "ld dst")?;
                        if dst_name != "_" {
                            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
                            let off_u32 = u32::try_from(offset).map_err(|_| {
                                CompileError::LoweringError("negative ld.param offset".to_owned())
                            })?;
                            emit_load_param_maybe_widen(
                                dst, inst_ty, param_idx, off_u32, pred, ctx, out,
                            );
                        }
                    }
                    return Ok(());
                }
                if (base_name.starts_with("%__s") || base_name.starts_with("%__r_"))
                    && ctx.reg_map.contains_key(base_name)
                {
                    let call_vreg = ctx.reg_map[base_name];
                    let src_ty = ctx.reg_types[call_vreg as usize];
                    let base_bit_off = u32::try_from(offset.max(0)).unwrap_or(0) * 8;
                    if vec_len > 1 {
                        let dst_names =
                            extract_reg_list(&inst.operands[0], vec_len, "ld.param retval dst")?;
                        let elem_bits = inst_ty.byte_size() * 8;
                        for (i, dname) in dst_names.iter().enumerate() {
                            if *dname == "_" {
                                continue;
                            }
                            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dname, inst_ty);
                            let shift = base_bit_off + (i as u32) * elem_bits;
                            if shift == 0 {
                                emit_reg_copy_or_widen(dst, call_vreg, inst_ty, pred, ctx, out);
                            } else {
                                let sh_reg = alloc_anon_reg(ctx, src_ty);
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::Shr,
                                        dst: sh_reg,
                                        ty: src_ty,
                                        lhs: IrOperand::Reg(call_vreg),
                                        rhs: IrOperand::ImmU64(u64::from(shift)),
                                    },
                                });
                                emit_reg_copy_or_widen(dst, sh_reg, inst_ty, pred, ctx, out);
                            }
                        }
                        return Ok(());
                    }
                    let dst_name = expect_reg_operand(&inst.operands, 0, "ld.param retval dst")?;
                    if dst_name != "_" {
                        let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
                        if base_bit_off == 0 {
                            emit_reg_copy_or_widen(dst, call_vreg, inst_ty, pred, ctx, out);
                        } else {
                            let sh_reg = alloc_anon_reg(ctx, src_ty);
                            out.push(IrInst {
                                pred,
                                op: IrOp::Bin {
                                    op: BinOp::Shr,
                                    dst: sh_reg,
                                    ty: src_ty,
                                    lhs: IrOperand::Reg(call_vreg),
                                    rhs: IrOperand::ImmU64(u64::from(base_bit_off)),
                                },
                            });
                            emit_reg_copy_or_widen(dst, sh_reg, inst_ty, pred, ctx, out);
                        }
                    }
                    return Ok(());
                }
                // Otherwise `base_name` is a `.local`-backed struct `.param` or 64-bit register
                // pointing into spilled `.param` private scratch (`AddressSpace::Private`).
            }

            let (base_op, inferred_space) = resolve_addr_base(
                base_name,
                ctx.reg_map,
                ctx.reg_types,
                ctx.reg_spaces,
                ctx.shared_offsets,
                ctx.const_offsets,
                ctx.global_sym_map,
                ctx.local_offsets,
            )?;
            let explicit_space = if is_param_space {
                if inferred_space == AddressSpace::Private && !ctx.local_offsets.is_empty() {
                    Some(AddressSpace::Private)
                } else {
                    Some(AddressSpace::Global)
                }
            } else {
                space_from_modifiers(&inst.modifiers)
            };
            let space = if inferred_space == AddressSpace::Constant {
                AddressSpace::Constant
            } else {
                explicit_space.unwrap_or(inferred_space)
            };
            let is_volatile = inst.modifiers.iter().any(|m| {
                matches!(
                    m.as_str(),
                    "volatile" | "cv" | "relaxed" | "acquire" | "acq_rel"
                )
            });
            let is_acquire = inst
                .modifiers
                .iter()
                .any(|m| matches!(m.as_str(), "acquire" | "acq_rel"));
            let is_nc = !is_volatile
                && matches!(space, AddressSpace::Global | AddressSpace::Generic)
                && inst.modifiers.iter().any(|m| m == "nc");

            if vec_len > 1 {
                let dst_names = extract_reg_list(&inst.operands[0], vec_len, "ld vector dst")?;
                let stride = i64::from(inst_ty.byte_size());
                // CUB publishes and polls (status, prefix) with st.cg/ld.cg.
                // Scalarization lets LLVM sink the payload read past the polling loop.
                let cg_pair = vec_len == 2
                    && inst_ty.byte_size() == 4
                    && inst.modifiers.iter().any(|m| m == "cg");
                if is_volatile || cg_pair {
                    let start_pc = out.len() as u32;
                    let mut load_dsts = Vec::with_capacity(dst_names.len());
                    let mut widen_cvts = Vec::new();
                    for (i, dname) in dst_names.iter().enumerate() {
                        let dst = if *dname == "_" {
                            alloc_anon_reg(ctx, inst_ty)
                        } else {
                            resolve_reg(ctx.reg_map, ctx.reg_types, dname, inst_ty)
                        };
                        let dst_reg_ty = ctx.reg_types[dst as usize];
                        let load_dst = if let Some(target_ty) = widened_int_target(inst_ty, dst_reg_ty)
                        {
                            let tmp = alloc_anon_reg(ctx, inst_ty);
                            widen_cvts.push((dst, target_ty, tmp));
                            tmp
                        } else {
                            dst
                        };
                        load_dsts.push(load_dst);
                        out.push(IrInst {
                            pred,
                            op: IrOp::Load {
                                dst: load_dst,
                                ty: inst_ty,
                                space,
                                base: base_op.clone(),
                                offset: offset + (i as i64) * stride,
                            },
                        });
                    }
                    let end_pc = (out.len() as u32).saturating_sub(1);
                    ctx.llvm_spans.push(LlvmSpan {
                        start_pc,
                        end_pc,
                        op: LlvmCustomOp::VolatileVecLoad {
                            dsts: load_dsts,
                            ty: inst_ty,
                            space,
                            base: base_op,
                            offset,
                        },
                    });
                    for (dst, target_ty, tmp) in widen_cvts {
                        out.push(IrInst {
                            pred,
                            op: IrOp::Cvt {
                                dst,
                                dst_ty: target_ty,
                                src_ty: inst_ty,
                                src: IrOperand::Reg(tmp),
                            },
                        });
                    }
                } else {
                    let start_pc = out.len() as u32;
                    let use_vec_span = (vec_len == 2 || vec_len == 4)
                        && matches!(
                            space,
                            AddressSpace::Global | AddressSpace::Generic | AddressSpace::Shared
                        )
                        && inst_ty.byte_size() * (vec_len as u32) <= 16;
                    if use_vec_span {
                        let mut load_dsts = Vec::with_capacity(dst_names.len());
                        let mut widen_cvts = Vec::new();
                        for (i, dname) in dst_names.iter().enumerate() {
                            let dst = if *dname == "_" {
                                alloc_anon_reg(ctx, inst_ty)
                            } else {
                                resolve_reg(ctx.reg_map, ctx.reg_types, dname, inst_ty)
                            };
                            let dst_reg_ty = ctx.reg_types[dst as usize];
                            let load_dst =
                                if let Some(target_ty) = widened_int_target(inst_ty, dst_reg_ty) {
                                    let tmp = alloc_anon_reg(ctx, inst_ty);
                                    widen_cvts.push((dst, target_ty, tmp));
                                    tmp
                                } else {
                                    dst
                                };
                            load_dsts.push(load_dst);
                            out.push(IrInst {
                                pred,
                                op: IrOp::Load {
                                    dst: load_dst,
                                    ty: inst_ty,
                                    space,
                                    base: base_op.clone(),
                                    offset: offset + (i as i64) * stride,
                                },
                            });
                        }
                        let end_pc = (out.len() as u32).saturating_sub(1);
                        if vec_len == 4
                            && space == AddressSpace::Global
                            && inst_ty.byte_size() == 4
                            && pred.is_none()
                            && !dst_names.contains(&"_")
                            && out.len() == start_pc as usize + 4
                        {
                            ctx.vec4_global_pcs.push(start_pc);
                        }
                        if is_nc {
                            ctx.nc_load_pcs.push(start_pc);
                        }
                        ctx.llvm_spans.push(LlvmSpan {
                            start_pc,
                            end_pc,
                            op: LlvmCustomOp::VecLoad {
                                dsts: load_dsts,
                                ty: inst_ty,
                                space,
                                base: base_op,
                                offset,
                            },
                        });
                        for (dst, target_ty, tmp) in widen_cvts {
                            out.push(IrInst {
                                pred,
                                op: IrOp::Cvt {
                                    dst,
                                    dst_ty: target_ty,
                                    src_ty: inst_ty,
                                    src: IrOperand::Reg(tmp),
                                },
                            });
                        }
                    } else {
                        for (i, dname) in dst_names.iter().enumerate() {
                            if *dname == "_" {
                                continue;
                            }
                            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dname, inst_ty);
                            emit_load_maybe_widen(
                                dst,
                                inst_ty,
                                space,
                                base_op.clone(),
                                offset + (i as i64) * stride,
                                false,
                                is_nc,
                                pred,
                                ctx,
                                out,
                            );
                        }
                        if vec_len == 4
                            && space == AddressSpace::Global
                            && inst_ty.byte_size() == 4
                            && pred.is_none()
                            && out.len() == start_pc as usize + 4
                        {
                            ctx.vec4_global_pcs.push(start_pc);
                        }
                    }
                }
            } else {
                let dst_name = expect_reg_operand(&inst.operands, 0, "ld dst")?;
                let dst = if dst_name == "_" {
                    alloc_anon_reg(ctx, inst_ty)
                } else {
                    resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty)
                };
                emit_load_maybe_widen(
                    dst, inst_ty, space, base_op, offset, is_volatile, is_nc, pred, ctx, out,
                );
            }
            if is_acquire {
                out.push(IrInst {
                    pred,
                    op: IrOp::MemBar,
                });
            }
            return Ok(());
        }
        "st" => {
            if inst
                .modifiers
                .iter()
                .any(|m| m == "shared::cluster" || m == "async")
            {
                return Err(CompileError::LoweringError(
                    "multi-CTA distributed shared memory st.async/shared::cluster is not supported on AMDA targets"
                        .to_owned(),
                ));
            }
            let (base_name, offset) = expect_mem_operand(&inst.operands, 0, "st dst")?;
            if inst.modifiers.iter().any(|m| m == "param") {
                if let Some(param_vreg) = local_ret_params
                    .get(base_name)
                    .copied()
                    .or_else(|| {
                        if base_name.starts_with("%__s") || base_name.starts_with("%__r_") {
                            ctx.reg_map.get(base_name).copied()
                        } else {
                            None
                        }
                    })
                {
                    let dst_ty = ctx.reg_types[param_vreg as usize];
                    let base_bit_off = u32::try_from(offset.max(0)).unwrap_or(0) * 8;
                    if vec_len > 1 {
                        if let Some(PtxOperand::Tuple(items)) = inst.operands.get(1) {
                            if dst_ty.byte_size() == 8 && vec_len == 2 && items.len() >= 2 && inst_ty.byte_size() == 4 {
                                let lo_op = lower_op_ctx(&items[0], pred, ctx, out, IrType::U32)?;
                                let hi_op = lower_op_ctx(&items[1], pred, ctx, out, IrType::U32)?;
                                let lo64 = alloc_anon_reg(ctx, IrType::U64);
                                let hi64 = alloc_anon_reg(ctx, IrType::U64);
                                let hi_sh = alloc_anon_reg(ctx, IrType::U64);
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Cvt {
                                        dst: lo64,
                                        dst_ty: IrType::U64,
                                        src_ty: IrType::U32,
                                        src: lo_op,
                                    },
                                });
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Cvt {
                                        dst: hi64,
                                        dst_ty: IrType::U64,
                                        src_ty: IrType::U32,
                                        src: hi_op,
                                    },
                                });
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::Shl,
                                        dst: hi_sh,
                                        ty: IrType::U64,
                                        lhs: IrOperand::Reg(hi64),
                                        rhs: IrOperand::ImmU64(32),
                                    },
                                });
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::Or,
                                        dst: param_vreg,
                                        ty: IrType::U64,
                                        lhs: IrOperand::Reg(lo64),
                                        rhs: IrOperand::Reg(hi_sh),
                                    },
                                });
                            } else if let Some(first) = items.first() {
                                let src = lower_op_ctx(first, pred, ctx, out, dst_ty)?;
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Mov {
                                        dst: param_vreg,
                                        ty: dst_ty,
                                        src,
                                    },
                                });
                            }
                        }
                        return Ok(());
                    }
                    let src_op = inst.operands.get(1).ok_or_else(|| {
                        CompileError::LoweringError("st.param missing src".to_owned())
                    })?;
                    if base_bit_off > 0 && dst_ty.byte_size() == 8 && inst_ty.byte_size() <= 4 {
                        let elem_op = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
                        let elem_uint_ty = match inst_ty.byte_size() {
                            1 => IrType::U8,
                            2 => IrType::U16,
                            8 => IrType::U64,
                            _ => IrType::U32,
                        };
                        let elem_u32 = if matches!(inst_ty, IrType::F32 | IrType::F16 | IrType::Bf16) {
                            let r = alloc_anon_reg(ctx, elem_uint_ty);
                            out.push(IrInst {
                                pred,
                                op: IrOp::Mov {
                                    dst: r,
                                    ty: elem_uint_ty,
                                    src: elem_op,
                                },
                            });
                            IrOperand::Reg(r)
                        } else {
                            elem_op
                        };
                        let wide = alloc_anon_reg(ctx, IrType::U64);
                        let shifted = alloc_anon_reg(ctx, IrType::U64);
                        let mask_reg = alloc_anon_reg(ctx, IrType::U64);
                        let elem_mask = if inst_ty.byte_size() == 4 {
                            0xFFFF_FFFFu64
                        } else if inst_ty.byte_size() == 2 {
                            0xFFFFu64
                        } else {
                            0xFFu64
                        };
                        out.push(IrInst {
                            pred,
                            op: IrOp::Cvt {
                                dst: wide,
                                dst_ty: IrType::U64,
                                src_ty: elem_uint_ty,
                                src: elem_u32,
                            },
                        });
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::Shl,
                                dst: shifted,
                                ty: IrType::U64,
                                lhs: IrOperand::Reg(wide),
                                rhs: IrOperand::ImmU64(u64::from(base_bit_off)),
                            },
                        });
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::And,
                                dst: mask_reg,
                                ty: IrType::U64,
                                lhs: IrOperand::Reg(param_vreg),
                                rhs: IrOperand::ImmU64(!(elem_mask << base_bit_off)),
                            },
                        });
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::Or,
                                dst: param_vreg,
                                ty: IrType::U64,
                                lhs: IrOperand::Reg(mask_reg),
                                rhs: IrOperand::Reg(shifted),
                            },
                        });
                        return Ok(());
                    }
                    let src = lower_op_ctx(src_op, pred, ctx, out, dst_ty)?;
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst: param_vreg,
                            ty: dst_ty,
                            src,
                        },
                    });
                    return Ok(());
                }
            }
            let explicit_space = space_from_modifiers(&inst.modifiers);
            let (base_op, inferred_space) = resolve_addr_base(
                base_name,
                ctx.reg_map,
                ctx.reg_types,
                ctx.reg_spaces,
                ctx.shared_offsets,
                ctx.const_offsets,
                ctx.global_sym_map,
                ctx.local_offsets,
            )?;
            let space = if inferred_space == AddressSpace::Constant {
                AddressSpace::Constant
            } else {
                explicit_space.unwrap_or(inferred_space)
            };
            let is_volatile = inst.modifiers.iter().any(|m| {
                matches!(
                    m.as_str(),
                    "volatile" | "wt" | "relaxed" | "release" | "acq_rel"
                )
            });
            let is_release = inst
                .modifiers
                .iter()
                .any(|m| matches!(m.as_str(), "release" | "acq_rel"));
            if is_release {
                out.push(IrInst {
                    pred,
                    op: IrOp::MemBar,
                });
            }

            if vec_len > 1 {
                let src_op = inst.operands.get(1).ok_or_else(|| {
                    CompileError::LoweringError("st.v* missing tuple operand".to_owned())
                })?;
                let items = match src_op {
                    PtxOperand::Tuple(v) if v.len() >= vec_len => v,
                    _ => {
                        return Err(CompileError::LoweringError(
                            "expected vector tuple operand for st.v2/v4".to_owned(),
                        ))
                    }
                };
                let stride = i64::from(inst_ty.byte_size());
                let mut srcs = Vec::with_capacity(vec_len);
                for item in items.iter().take(vec_len) {
                    srcs.push(lower_op_ctx(item, pred, ctx, out, inst_ty)?);
                }
                let start_pc = out.len() as u32;
                for (i, src) in srcs.iter().enumerate() {
                    out.push(IrInst {
                        pred,
                        op: IrOp::Store {
                            ty: inst_ty,
                            space,
                            base: base_op.clone(),
                            offset: offset + (i as i64) * stride,
                            src: src.clone(),
                        },
                    });
                }
                // CUB publishes and polls (status, prefix) with st.cg/ld.cg.
                // Scalarization lets LLVM sink the payload read past the polling loop.
                let cg_pair = vec_len == 2
                    && inst_ty.byte_size() == 4
                    && inst.modifiers.iter().any(|m| m == "cg");
                if is_volatile || cg_pair {
                    let end_pc = (out.len() as u32).saturating_sub(1);
                    ctx.llvm_spans.push(LlvmSpan {
                        start_pc,
                        end_pc,
                        op: LlvmCustomOp::VolatileVecStore {
                            ty: inst_ty,
                            space,
                            base: base_op,
                            offset,
                            srcs,
                        },
                    });
                } else {
                    if vec_len == 4
                        && space == AddressSpace::Global
                        && inst_ty.byte_size() == 4
                        && pred.is_none()
                        && out.len() == start_pc as usize + 4
                    {
                        ctx.vec4_global_pcs.push(start_pc);
                    }
                    if (vec_len == 2 || vec_len == 4)
                        && matches!(
                            space,
                            AddressSpace::Global | AddressSpace::Generic | AddressSpace::Shared
                        )
                        && inst_ty.byte_size() * (vec_len as u32) <= 16
                    {
                        let end_pc = (out.len() as u32).saturating_sub(1);
                        ctx.llvm_spans.push(LlvmSpan {
                            start_pc,
                            end_pc,
                            op: LlvmCustomOp::VecStore {
                                ty: inst_ty,
                                space,
                                base: base_op,
                                offset,
                                srcs,
                            },
                        });
                    }
                }
            } else {
                let src_op = inst.operands.get(1).ok_or_else(|| {
                    CompileError::LoweringError("st missing source operand".to_owned())
                })?;
                let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
                let pc = out.len() as u32;
                out.push(IrInst {
                    pred,
                    op: IrOp::Store {
                        ty: inst_ty,
                        space,
                        base: base_op.clone(),
                        offset,
                        src: src.clone(),
                    },
                });
                if is_volatile {
                    ctx.llvm_spans.push(LlvmSpan {
                        start_pc: pc,
                        end_pc: pc,
                        op: LlvmCustomOp::VolatileStore {
                            ty: inst_ty,
                            space,
                            base: base_op,
                            offset,
                            src,
                        },
                    });
                }
            }
            return Ok(());
        }
        _ => {}
    }

    // Handle multi-instruction lowering cases (`mov` pack/unpack, `f16x2`/`bf16x2`, `mul.hi`, carry-chain,
    // `lop3`, `clz`/`popc`/`brev`, `sad`, `not`/`cnot`, `cvt` round/sat/f16x2, `setp` combiner)
    let is_f16x2 = inst.modifiers.iter().any(|m| m == "f16x2");
    let is_bf16x2 = inst
        .modifiers
        .iter()
        .any(|m| matches!(m.as_str(), "bf16x2" | "bfloat16x2"));
    if (is_f16x2 || is_bf16x2)
        && matches!(
            inst.opcode.as_str(),
            "add" | "sub" | "mul" | "fma" | "mad" | "neg" | "abs" | "min" | "max" | "ex2" | "tanh"
        )
    {
        return lower_packed16x2_inst(inst, is_bf16x2, pred, ctx, out);
    }

    match inst.opcode.as_str() {
        "mov" => {
            if inst.operands.len() >= 2 {
                match (&inst.operands[0], &inst.operands[1]) {
                    (PtxOperand::Tuple(dsts), src_op) if dsts.len() == 2 => {
                        return lower_tuple_unpack_mov(inst_ty, dsts, src_op, pred, ctx, out);
                    }
                    (PtxOperand::Reg(dst_name), PtxOperand::Tuple(srcs)) if srcs.len() == 2 => {
                        return lower_tuple_pack_mov(inst_ty, dst_name, srcs, pred, ctx, out);
                    }
                    _ => {}
                }
            }
        }
        "cvt" => {
            if let Some(handled) = try_lower_packed_cvt(inst, pred, ctx, out)? {
                return Ok(handled);
            }
            let round_int = FloatRoundIntMode::from_modifiers(&inst.modifiers);
            let (dst, src) = infer_cvt_types(&inst.modifiers);
            if inst.modifiers.iter().all(|m| {
                matches!(
                    m.as_str(),
                    "s16"
                        | "u16"
                        | "s32"
                        | "u32"
                        | "s64"
                        | "u64"
                        | "f16"
                        | "f32"
                        | "f64"
                        | "rn"
                        | "rz"
                        | "rm"
                        | "rp"
                        | "rni"
                        | "rzi"
                        | "rmi"
                        | "rpi"
                        | "sat"
                        | "ftz"
                )
            }) {
                let fp_round = inst
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), "rn" | "rz" | "rm" | "rp"));
                let loses_precision =
                    dst.is_float_ty() && (!src.is_float_ty() || dst.byte_size() < src.byte_size());
                let int_round = src.is_float_ty() && (!dst.is_float_ty() || dst == src);
                let redundant_sat = !src.is_float_ty()
                    && !dst.is_float_ty()
                    && (src.is_signed_int_ty() == dst.is_signed_int_ty()
                        && dst.byte_size() >= src.byte_size()
                        || !src.is_signed_int_ty() && dst.byte_size() > src.byte_size());
                if fp_round != loses_precision
                    || round_int.is_some() && !int_round
                    || src.is_float_ty() && !dst.is_float_ty() && round_int.is_none()
                    || redundant_sat && inst.modifiers.iter().any(|m| m == "sat")
                    || ![src, dst].contains(&IrType::F32)
                        && inst.modifiers.iter().any(|m| m == "ftz")
                {
                    return Err(CompileError::LoweringError(format!(
                        "invalid cvt.{}",
                        inst.modifiers.join(".")
                    )));
                }
            }
            let sat = inst.modifiers.iter().any(|m| m == "sat");
            let satfinite = inst.modifiers.iter().any(|m| m == "satfinite");
            if round_int.is_some() || sat || satfinite {
                return lower_cvt_round_or_sat(inst, pred, round_int, sat, satfinite, ctx, out);
            }
        }
        "not" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "not dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("not missing src".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let mask = if inst_ty == IrType::Pred {
                IrOperand::ImmU64(1)
            } else {
                IrOperand::ImmI64(-1)
            };
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst,
                    ty: inst_ty,
                    lhs: src,
                    rhs: mask,
                },
            });
            return Ok(());
        }
        "cnot" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "cnot dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("cnot missing src".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let p_tmp = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Setp {
                    cmp: CmpOp::Eq,
                    dst: p_tmp,
                    ty: inst_ty,
                    lhs: src,
                    rhs: IrOperand::ImmU64(0),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Selp {
                    dst,
                    ty: inst_ty,
                    a: IrOperand::ImmU64(1),
                    b: IrOperand::ImmU64(0),
                    pred: p_tmp,
                },
            });
            return Ok(());
        }
        "lop3" => {
            return lower_lop3(inst, pred, ctx, out);
        }
        "clz" | "popc" | "brev" => {
            return lower_bit_intrinsic(inst, pred, inst_ty, ctx, out);
        }
        "bfind" => {
            return lower_bfind(inst, pred, inst_ty, ctx, out);
        }
        "sad" => {
            return lower_sad(inst, pred, inst_ty, ctx, out);
        }
        "addc" | "subc" | "madc" => {
            return lower_carry_arith(inst, pred, inst_ty, ctx, out);
        }
        "add" | "sub" if inst.modifiers.iter().any(|m| m == "cc") => {
            return lower_carry_arith(inst, pred, inst_ty, ctx, out);
        }
        "mul" if inst.modifiers.iter().any(|m| m == "hi") => {
            return lower_mul_hi(inst, pred, inst_ty, ctx, out);
        }
        "mad"
            if inst
                .modifiers
                .iter()
                .any(|m| m == "hi" || m == "cc") =>
        {
            if inst.modifiers.iter().any(|m| m == "cc") {
                return lower_carry_arith(inst, pred, inst_ty, ctx, out);
            }
            return lower_mad_hi(inst, pred, inst_ty, ctx, out);
        }
        "set" => {
            return lower_set_inst(inst, pred, ctx, out);
        }
        "shf" => {
            return lower_shf_inst(inst, pred, ctx, out);
        }
        "slct" => {
            return lower_slct_inst(inst, pred, ctx, out);
        }
        "setp" => {
            return lower_setp_extended(inst, pred, inst_ty, ctx, out);
        }
        "copysign" => {
            return lower_copysign_inst(inst, pred, inst_ty, ctx, out);
        }
        op if scalar_video::is_scalar_video(op) => {
            return scalar_video::lower_scalar_video(inst, pred, ctx, out);
        }
        op if simd_video::parse_opcode(op).is_some() => {
            return simd_video::lower_simd_video(inst, pred, ctx, out);
        }
        "griddepcontrol" => {
            // A kernel starts only after the previous one in its stream has completed, so
            // `.wait` is already satisfied and `.launch_dependents` has nothing to release early.
            return match inst.modifiers.as_slice() {
                [action] if action == "wait" || action == "launch_dependents" => Ok(()),
                _ => Err(CompileError::LoweringError(format!(
                    "unsupported griddepcontrol.{}",
                    inst.modifiers.join(".")
                ))),
            };
        }
        "prefetch" | "prefetchu" | "nanosleep" | "trap" | "brkpt" => {
            // Hints / debug traps: safe no-op in lowered IR.
            return Ok(());
        }
        "createpolicy" => {
            // L2 cache eviction policy handle for optional `.L2::cache_hint` loads/stores.
            // AMDGPU treats cache hints orthogonally, so returning a zero policy handle is sound.
            if let Some(PtxOperand::Reg(dst_name)) = inst.operands.first() {
                let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U64);
                out.push(IrInst {
                    pred,
                    op: IrOp::Mov {
                        dst,
                        ty: IrType::U64,
                        src: IrOperand::ImmU64(0),
                    },
                });
            }
            return Ok(());
        }
        "elect" => {
            return lower_elect_sync(inst, pred, ctx, out);
        }
        _ => {}
    }

    let op = match inst.opcode.as_str() {
        "cvta" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "cvta dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U64);
            let src_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("cvta missing source operand".to_owned())
            })?;
            let is_const_sym = operand_is_const_sym(src_op, ctx.const_offsets);
            let src = lower_op_ctx(src_op, pred, ctx, out, IrType::U64)?;
            let src_is_const_reg = matches!(
                src,
                IrOperand::Reg(sr) if ctx.reg_spaces.get(&sr) == Some(&AddressSpace::Constant)
            );

            if inst.modifiers.iter().any(|m| {
                matches!(m.as_str(), "shared" | "shared::cta" | "shared::cluster")
            }) {
                ctx.reg_spaces.insert(dst, AddressSpace::Shared);
                IrOp::CvtaToShared { dst, src }
            } else if inst.modifiers.iter().any(|m| m == "local") {
                let to_local = inst.modifiers.iter().any(|m| m == "to");
                let space = if to_local {
                    AddressSpace::Private
                } else {
                    AddressSpace::Generic
                };
                ctx.reg_spaces.insert(dst, space);
                if to_local {
                    // Strip LOCAL_TAG when converting a runtime generic pointer back to addrspace(5).
                    let is_tagged = alloc_anon_reg(ctx, IrType::Pred);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Setp {
                            cmp: CmpOp::Ge,
                            dst: is_tagged,
                            ty: IrType::U64,
                            lhs: src.clone(),
                            rhs: IrOperand::ImmU64(LOCAL_APERTURE_MIN),
                        },
                    });
                    let untagged = alloc_anon_reg(ctx, IrType::U64);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Sub,
                            dst: untagged,
                            ty: IrType::U64,
                            lhs: src.clone(),
                            rhs: IrOperand::ImmU64(LOCAL_TAG),
                        },
                    });
                    IrOp::Selp {
                        dst,
                        ty: IrType::U64,
                        a: IrOperand::Reg(untagged),
                        b: src,
                        pred: is_tagged,
                    }
                } else {
                    IrOp::Bin {
                        op: BinOp::Add,
                        dst,
                        ty: IrType::U64,
                        lhs: src,
                        rhs: IrOperand::ImmU64(LOCAL_TAG),
                    }
                }
            } else if inst.modifiers.iter().any(|m| m == "const") || is_const_sym || src_is_const_reg
            {
                ctx.reg_spaces.insert(dst, AddressSpace::Constant);
                IrOp::Mov {
                    dst,
                    ty: IrType::U64,
                    src,
                }
            } else {
                ctx.reg_spaces.insert(dst, AddressSpace::Global);
                IrOp::CvtaToGlobal { dst, src }
            }
        }
        "mov" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "mov dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("mov missing source operand".to_owned())
            })?;
            let is_const_sym = operand_is_const_sym(src_op, ctx.const_offsets);
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            if matches!(src, IrOperand::SharedOffset(_)) {
                ctx.reg_spaces.insert(dst, AddressSpace::Shared);
            } else if matches!(src, IrOperand::LocalOffset(_)) {
                ctx.reg_spaces.insert(dst, AddressSpace::Private);
            } else if matches!(src, IrOperand::GlobalSymbol(_) | IrOperand::Param(_)) {
                ctx.reg_spaces.insert(dst, AddressSpace::Global);
            } else if is_const_sym {
                ctx.reg_spaces.insert(dst, AddressSpace::Constant);
            } else if let IrOperand::Reg(sr) = src {
                if let Some(&sp) = ctx.reg_spaces.get(&sr) {
                    ctx.reg_spaces.insert(dst, sp);
                }
            }
            IrOp::Mov {
                dst,
                ty: inst_ty,
                src,
            }
        }
        "cvt" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "cvt dst")?;
            let (dst_ty, src_ty) = infer_cvt_types(&inst.modifiers);
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);
            let src_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("cvt missing source operand".to_owned())
            })?;
            let src = lower_op_ctx(src_op, pred, ctx, out, src_ty)?;
            IrOp::Cvt {
                dst,
                dst_ty,
                src_ty,
                src,
            }
        }
        "neg" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "neg dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("neg missing src".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            IrOp::Neg {
                dst,
                ty: inst_ty,
                src,
            }
        }
        "abs" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "abs dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("abs missing src".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            IrOp::Abs {
                dst,
                ty: inst_ty,
                src,
            }
        }
        "bmsk" => {
            // bmsk.{clamp,wrap}.b32 d, a, b: d = ((1 << b) - 1) << a, truncated to 32 bits.
            // .clamp limits a and b to 32, .wrap keeps their low 5 bits. The shifts are done
            // in 64 bits, so no shift amount reaches the operand width.
            let (limit_op, limit) = if inst.modifiers.iter().any(|m| m == "wrap") {
                (BinOp::And, 31)
            } else {
                (BinOp::Min, 32)
            };
            let dst_name = expect_reg_operand(&inst.operands, 0, "bmsk dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
            let (Some(a_op), Some(b_op)) = (inst.operands.get(1), inst.operands.get(2)) else {
                return Err(CompileError::LoweringError(
                    "bmsk missing operand".to_owned(),
                ));
            };
            let a = lower_op_ctx(a_op, pred, ctx, out, IrType::U32)?;
            let b = lower_op_ctx(b_op, pred, ctx, out, IrType::U32)?;
            let mut widen = |src: IrOperand, ctx: &mut LowerCtx<'_>| -> u32 {
                let limited = alloc_anon_reg(ctx, IrType::U32);
                let wide = alloc_anon_reg(ctx, IrType::U64);
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: limit_op,
                        dst: limited,
                        ty: IrType::U32,
                        lhs: src,
                        rhs: IrOperand::ImmU64(limit),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Cvt {
                        dst: wide,
                        dst_ty: IrType::U64,
                        src_ty: IrType::U32,
                        src: IrOperand::Reg(limited),
                    },
                });
                wide
            };
            let pos = widen(a, ctx);
            let width = widen(b, ctx);
            let ones = alloc_anon_reg(ctx, IrType::U64);
            let low = alloc_anon_reg(ctx, IrType::U64);
            let mask = alloc_anon_reg(ctx, IrType::U64);
            for (op, op_dst, lhs, rhs) in [
                (
                    BinOp::Shl,
                    ones,
                    IrOperand::ImmU64(1),
                    IrOperand::Reg(width),
                ),
                (BinOp::Sub, low, IrOperand::Reg(ones), IrOperand::ImmU64(1)),
                (BinOp::Shl, mask, IrOperand::Reg(low), IrOperand::Reg(pos)),
            ] {
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op,
                        dst: op_dst,
                        ty: IrType::U64,
                        lhs,
                        rhs,
                    },
                });
            }
            IrOp::Cvt {
                dst,
                dst_ty: IrType::U32,
                src_ty: IrType::U64,
                src: IrOperand::Reg(mask),
            }
        }
        "rcp" | "sqrt" | "rsqrt" | "ex2" | "lg2" | "sin" | "cos" | "tanh" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "unary math dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("unary math missing src".to_owned())
            })?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let op = match inst.opcode.as_str() {
                "rcp" => UnaryMathOp::Rcp,
                "sqrt" => UnaryMathOp::Sqrt,
                "rsqrt" => UnaryMathOp::Rsqrt,
                "ex2" => UnaryMathOp::Ex2,
                "lg2" => UnaryMathOp::Lg2,
                "sin" => UnaryMathOp::Sin,
                "cos" => UnaryMathOp::Cos,
                "tanh" => UnaryMathOp::Tanh,
                _ => unreachable!(),
            };
            IrOp::UnaryMath {
                op,
                dst,
                ty: inst_ty,
                src,
            }
        }
        "add" | "sub" | "mul" | "div" | "rem" | "shl" | "shr" | "and" | "or" | "xor" | "min"
        | "max" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "binop dst")?;
            let is_wide = inst.opcode == "mul" && inst.modifiers.iter().any(|m| m == "wide");
            let dst_ty = if is_wide {
                mul_wide_dst_spec(inst_ty).0
            } else {
                inst_ty
            };
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);

            let lhs_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError(format!("{} missing lhs", inst.opcode))
            })?;
            let rhs_op = inst.operands.get(2).ok_or_else(|| {
                CompileError::LoweringError(format!("{} missing rhs", inst.opcode))
            })?;

            let rhs_hint = if matches!(inst.opcode.as_str(), "shl" | "shr") {
                IrType::U32
            } else {
                inst_ty
            };
            let lhs = lower_op_ctx(lhs_op, pred, ctx, out, inst_ty)?;
            let rhs = lower_op_ctx(rhs_op, pred, ctx, out, rhs_hint)?;

            // A different predecessor can assign a global pointer to the
            // same register. Keep a generic join generic.
            if (inst.opcode == "add" || inst.opcode == "sub")
                && ctx.reg_spaces.get(&dst) != Some(&AddressSpace::Generic)
            {
                let lhs_sp = match lhs {
                    IrOperand::Reg(lhs_reg) => ctx.reg_spaces.get(&lhs_reg).copied(),
                    IrOperand::Param(_) => Some(AddressSpace::Global),
                    _ => None,
                };
                let rhs_sp = if inst.opcode == "add" {
                    match rhs {
                        IrOperand::Reg(rhs_reg) => ctx.reg_spaces.get(&rhs_reg).copied(),
                        IrOperand::Param(_) => Some(AddressSpace::Global),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(sp) = lhs_sp.or(rhs_sp) {
                    ctx.reg_spaces.insert(dst, sp);
                }
            }

            let op = match inst.opcode.as_str() {
                "add" => BinOp::Add,
                "sub" => BinOp::Sub,
                "mul" if is_wide => BinOp::MulWide,
                "mul" => BinOp::Mul,
                "div" => BinOp::Div,
                "rem" => BinOp::Rem,
                "shl" => BinOp::Shl,
                "shr" => BinOp::Shr,
                "and" => BinOp::And,
                "or" => BinOp::Or,
                "xor" => BinOp::Xor,
                "min" => BinOp::Min,
                "max" => BinOp::Max,
                _ => unreachable!(),
            };

            let bin_op = IrOp::Bin {
                op,
                dst,
                ty: inst_ty,
                lhs,
                rhs,
            };
            if inst_ty == IrType::I32
                && matches!(op, BinOp::Add | BinOp::Sub)
                && inst.modifiers.iter().any(|m| m == "sat")
            {
                integer::saturate(IrInst { pred, op: bin_op }, ctx, out);
                return Ok(());
            }
            if inst.modifiers.iter().any(|m| m == "sat") && inst_ty == IrType::F32 {
                out.push(IrInst { pred, op: bin_op });
                emit_clamp_f32_unit(dst, pred, out);
                return Ok(());
            }
            bin_op
        }
        "mad" | "fma" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "mad/fma dst")?;
            let is_wide = inst.opcode == "mad" && inst.modifiers.iter().any(|m| m == "wide");
            if is_wide {
                return lower_mad_wide(inst, pred, inst_ty, ctx, out);
            }
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let a_op = inst.operands.get(1).ok_or_else(|| {
                CompileError::LoweringError("mad/fma missing operand a".to_owned())
            })?;
            let b_op = inst.operands.get(2).ok_or_else(|| {
                CompileError::LoweringError("mad/fma missing operand b".to_owned())
            })?;
            let c_op = inst.operands.get(3).ok_or_else(|| {
                CompileError::LoweringError("mad/fma missing operand c".to_owned())
            })?;
            let a = lower_op_ctx(a_op, pred, ctx, out, inst_ty)?;
            let b = lower_op_ctx(b_op, pred, ctx, out, inst_ty)?;
            let c = lower_op_ctx(c_op, pred, ctx, out, inst_ty)?;
            if inst.opcode == "mad"
                && matches!(inst_ty, IrType::U64 | IrType::I64)
                && ctx.reg_spaces.get(&dst) != Some(&AddressSpace::Generic)
            {
                let c_sp = match c {
                    IrOperand::Reg(c_reg) => ctx.reg_spaces.get(&c_reg).copied(),
                    IrOperand::Param(_) => Some(AddressSpace::Global),
                    _ => None,
                };
                if let Some(sp) = c_sp {
                    ctx.reg_spaces.insert(dst, sp);
                }
            }
            let mad_op = IrOp::Mad {
                dst,
                ty: inst_ty,
                a,
                b,
                c,
            };
            if inst.modifiers.iter().any(|m| m == "sat") && inst_ty == IrType::F32 {
                out.push(IrInst { pred, op: mad_op });
                emit_clamp_f32_unit(dst, pred, out);
                return Ok(());
            }
            mad_op
        }
        "bfe" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "bfe dst")?;
            let signed = inst_ty.is_signed_int_ty();
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("bfe missing src".to_owned()))?;
            let pos_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("bfe missing pos".to_owned()))?;
            let len_op = inst
                .operands
                .get(3)
                .ok_or_else(|| CompileError::LoweringError("bfe missing len".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let pos = lower_op_ctx(pos_op, pred, ctx, out, IrType::U32)?;
            let len = lower_op_ctx(len_op, pred, ctx, out, IrType::U32)?;
            IrOp::Bfe {
                dst,
                signed,
                src,
                pos,
                len,
            }
        }
        "bfi" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "bfi dst")?;
            let bfi_ty = if inst_ty.byte_size() == 8 {
                IrType::U64
            } else {
                IrType::U32
            };
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, bfi_ty);
            let ins_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("bfi missing insert".to_owned()))?;
            let base_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("bfi missing base".to_owned()))?;
            let pos_op = inst
                .operands
                .get(3)
                .ok_or_else(|| CompileError::LoweringError("bfi missing pos".to_owned()))?;
            let len_op = inst
                .operands
                .get(4)
                .ok_or_else(|| CompileError::LoweringError("bfi missing len".to_owned()))?;
            let insert = lower_op_ctx(ins_op, pred, ctx, out, bfi_ty)?;
            let base = lower_op_ctx(base_op, pred, ctx, out, bfi_ty)?;
            let pos = lower_op_ctx(pos_op, pred, ctx, out, IrType::U32)?;
            let len = lower_op_ctx(len_op, pred, ctx, out, IrType::U32)?;
            IrOp::Bfi {
                dst,
                insert,
                base,
                pos,
                len,
            }
        }
        "prmt" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "prmt dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
            let a_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("prmt missing a".to_owned()))?;
            let b_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("prmt missing b".to_owned()))?;
            let sel_op = inst
                .operands
                .get(3)
                .ok_or_else(|| CompileError::LoweringError("prmt missing sel".to_owned()))?;
            let a = lower_op_ctx(a_op, pred, ctx, out, IrType::U32)?;
            let b = lower_op_ctx(b_op, pred, ctx, out, IrType::U32)?;
            let sel = lower_op_ctx(sel_op, pred, ctx, out, IrType::U32)?;
            IrOp::Prmt { dst, a, b, sel }
        }
        "dp4a" => {
            let mut ptys = Vec::new();
            for m in &inst.modifiers {
                if let Some(pt) = PtxType::from_modifier(m) {
                    ptys.push(pt);
                }
            }
            let a_signed = ptys.first().map(|p| p.is_signed()).unwrap_or(true);
            let b_signed = ptys
                .get(1)
                .copied()
                .or(ptys.first().copied())
                .map(|p| p.is_signed())
                .unwrap_or(true);
            let dst_name = expect_reg_operand(&inst.operands, 0, "dp4a dst")?;
            let dst_ty = if a_signed || b_signed {
                IrType::I32
            } else {
                IrType::U32
            };
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);
            let a_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("dp4a missing a".to_owned()))?;
            let b_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("dp4a missing b".to_owned()))?;
            let c_op = inst
                .operands
                .get(3)
                .ok_or_else(|| CompileError::LoweringError("dp4a missing c".to_owned()))?;
            let a = lower_op_ctx(a_op, pred, ctx, out, IrType::U32)?;
            let b = lower_op_ctx(b_op, pred, ctx, out, IrType::U32)?;
            let c = lower_op_ctx(c_op, pred, ctx, out, dst_ty)?;
            IrOp::Dp4a {
                dst,
                a_signed,
                b_signed,
                a,
                b,
                c,
            }
        }
        "atom" | "red" => {
            if inst
                .modifiers
                .iter()
                .any(|m| m == "async" || m == "shared::cluster")
            {
                return Err(CompileError::LoweringError(
                    "multi-CTA shared::cluster/async atomic or reduction is not supported on AMDA targets"
                        .to_owned(),
                ));
            }
            let aop = inst
                .modifiers
                .iter()
                .find_map(|m| match m.as_str() {
                    "add" => Some(AtomicOp::Add),
                    "inc" => Some(AtomicOp::Inc),
                    "dec" => Some(AtomicOp::Dec),
                    "min" => Some(AtomicOp::Min),
                    "max" => Some(AtomicOp::Max),
                    "and" => Some(AtomicOp::And),
                    "or" => Some(AtomicOp::Or),
                    "xor" => Some(AtomicOp::Xor),
                    "exch" => Some(AtomicOp::Exch),
                    "cas" => Some(AtomicOp::Cas),
                    _ => None,
                })
                .ok_or_else(|| {
                    CompileError::LoweringError(format!(
                        "unsupported atomic op modifiers: {:?}",
                        inst.modifiers
                    ))
                })?;

            let is_packed_f16x2 = inst.modifiers.iter().any(|m| m == "f16x2");
            let is_packed_bf16x2 = inst
                .modifiers
                .iter()
                .any(|m| matches!(m.as_str(), "bf16x2" | "bfloat16x2"));
            if aop == AtomicOp::Add && (is_packed_f16x2 || is_packed_bf16x2) {
                let elem_ty = if is_packed_bf16x2 {
                    IrType::Bf16
                } else {
                    IrType::F16
                };
                let (want_dst, mem_idx) = match inst.operands.first() {
                    Some(PtxOperand::Mem { .. }) => (None, 0usize),
                    Some(PtxOperand::Ident(s)) if s == "_" => (None, 1usize),
                    Some(PtxOperand::Reg(d)) if d == "_" => (None, 1usize),
                    Some(PtxOperand::Reg(d)) => {
                        (Some(resolve_reg(ctx.reg_map, ctx.reg_types, d, IrType::U32)), 1usize)
                    }
                    _ => {
                        return Err(CompileError::LoweringError(
                            "atom/red missing target or address".to_owned(),
                        ))
                    }
                };
                let (base_name, offset) = expect_mem_operand(&inst.operands, mem_idx, "atom mem")?;
                let explicit_space = space_from_modifiers(&inst.modifiers);
                let (base, inferred_space) = resolve_addr_base(
                    base_name,
                    ctx.reg_map,
                    ctx.reg_types,
                    ctx.reg_spaces,
                    ctx.shared_offsets,
                    ctx.const_offsets,
                    ctx.global_sym_map,
                    ctx.local_offsets,
                )?;
                let space = explicit_space.unwrap_or(inferred_space);
                let val_raw = inst.operands.get(mem_idx + 1).ok_or_else(|| {
                    CompileError::LoweringError("atom/red missing value operand".to_owned())
                })?;
                let packed_val = lower_op_ctx(val_raw, pred, ctx, out, IrType::U32)?;
                let raw32 = alloc_anon_reg(ctx, IrType::U32);
                let hi_sh = alloc_anon_reg(ctx, IrType::U32);
                let lo_u16 = alloc_anon_reg(ctx, IrType::U16);
                let hi_u16 = alloc_anon_reg(ctx, IrType::U16);
                let lo_h = alloc_anon_reg(ctx, elem_ty);
                let hi_h = alloc_anon_reg(ctx, elem_ty);
                out.push(IrInst {
                    pred,
                    op: IrOp::Mov {
                        dst: raw32,
                        ty: IrType::U32,
                        src: packed_val,
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Shr,
                        dst: hi_sh,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(raw32),
                        rhs: IrOperand::ImmU64(16),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Cvt {
                        dst: lo_u16,
                        dst_ty: IrType::U16,
                        src_ty: IrType::U32,
                        src: IrOperand::Reg(raw32),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Cvt {
                        dst: hi_u16,
                        dst_ty: IrType::U16,
                        src_ty: IrType::U32,
                        src: IrOperand::Reg(hi_sh),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Mov {
                        dst: lo_h,
                        ty: elem_ty,
                        src: IrOperand::Reg(lo_u16),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Mov {
                        dst: hi_h,
                        ty: elem_ty,
                        src: IrOperand::Reg(hi_u16),
                    },
                });
                let old_lo = want_dst.map(|_| alloc_anon_reg(ctx, elem_ty));
                let old_hi = want_dst.map(|_| alloc_anon_reg(ctx, elem_ty));
                let mode_bits = encode_ptx_atomic_mode(&inst.modifiers, space);
                ctx.atomic_modes.push((out.len() as u32, mode_bits));
                out.push(IrInst {
                    pred,
                    op: IrOp::Atomic {
                        op: AtomicOp::Add,
                        dst: old_lo,
                        ty: elem_ty,
                        space,
                        base: base.clone(),
                        offset,
                        val: IrOperand::Reg(lo_h),
                        cmp: None,
                    },
                });
                ctx.atomic_modes.push((out.len() as u32, mode_bits));
                out.push(IrInst {
                    pred,
                    op: IrOp::Atomic {
                        op: AtomicOp::Add,
                        dst: old_hi,
                        ty: elem_ty,
                        space,
                        base,
                        offset: offset + 2,
                        val: IrOperand::Reg(hi_h),
                        cmp: None,
                    },
                });
                if let (Some(d), Some(olo), Some(ohi)) = (want_dst, old_lo, old_hi) {
                    let olo_u16 = alloc_anon_reg(ctx, IrType::U16);
                    let ohi_u16 = alloc_anon_reg(ctx, IrType::U16);
                    let olo_u32 = alloc_anon_reg(ctx, IrType::U32);
                    let ohi_u32 = alloc_anon_reg(ctx, IrType::U32);
                    let ohi_sh = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst: olo_u16,
                            ty: IrType::U16,
                            src: IrOperand::Reg(olo),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst: ohi_u16,
                            ty: IrType::U16,
                            src: IrOperand::Reg(ohi),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Cvt {
                            dst: olo_u32,
                            dst_ty: IrType::U32,
                            src_ty: IrType::U16,
                            src: IrOperand::Reg(olo_u16),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Cvt {
                            dst: ohi_u32,
                            dst_ty: IrType::U32,
                            src_ty: IrType::U16,
                            src: IrOperand::Reg(ohi_u16),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Shl,
                            dst: ohi_sh,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(ohi_u32),
                            rhs: IrOperand::ImmU64(16),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Or,
                            dst: d,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(olo_u32),
                            rhs: IrOperand::Reg(ohi_sh),
                        },
                    });
                }
                return Ok(());
            }

            let (dst, mem_idx) = match inst.operands.first() {
                Some(PtxOperand::Mem { .. }) => (None, 0usize),
                Some(PtxOperand::Ident(s)) if s == "_" => (None, 1usize),
                Some(PtxOperand::Reg(d)) if d == "_" => (None, 1usize),
                Some(PtxOperand::Reg(d)) => {
                    (Some(resolve_reg(ctx.reg_map, ctx.reg_types, d, inst_ty)), 1usize)
                }
                _ => {
                    return Err(CompileError::LoweringError(
                        "atom/red missing target or address".to_owned(),
                    ))
                }
            };
            let (base_name, offset) = expect_mem_operand(&inst.operands, mem_idx, "atom mem")?;
            let explicit_space = space_from_modifiers(&inst.modifiers);
            let (base, inferred_space) = resolve_addr_base(
                base_name,
                ctx.reg_map,
                ctx.reg_types,
                ctx.reg_spaces,
                ctx.shared_offsets,
                ctx.const_offsets,
                ctx.global_sym_map,
                ctx.local_offsets,
            )?;
            let space = explicit_space.unwrap_or(inferred_space);

            let (val_op, cmp_op) = if aop == AtomicOp::Cas {
                let cmp_raw = inst.operands.get(mem_idx + 1).ok_or_else(|| {
                    CompileError::LoweringError("atom.cas missing cmp".to_owned())
                })?;
                let val_raw = inst.operands.get(mem_idx + 2).ok_or_else(|| {
                    CompileError::LoweringError("atom.cas missing new value".to_owned())
                })?;
                (
                    lower_op_ctx(val_raw, pred, ctx, out, inst_ty)?,
                    Some(lower_op_ctx(cmp_raw, pred, ctx, out, inst_ty)?),
                )
            } else {
                let val_raw = inst.operands.get(mem_idx + 1).ok_or_else(|| {
                    CompileError::LoweringError("atom/red missing value operand".to_owned())
                })?;
                (lower_op_ctx(val_raw, pred, ctx, out, inst_ty)?, None)
            };

            ctx.atomic_modes
                .push((out.len() as u32, encode_ptx_atomic_mode(&inst.modifiers, space)));
            IrOp::Atomic {
                op: aop,
                dst,
                ty: inst_ty,
                space,
                base,
                offset,
                val: val_op,
                cmp: cmp_op,
            }
        }
        "selp" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "selp dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
            let a_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("selp missing a".to_owned()))?;
            let b_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("selp missing b".to_owned()))?;
            let a = lower_op_ctx(a_op, pred, ctx, out, inst_ty)?;
            let b = lower_op_ctx(b_op, pred, ctx, out, inst_ty)?;
            let pred_reg = match inst.operands.get(3) {
                Some(PtxOperand::Reg(name)) => {
                    resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred)
                }
                Some(PtxOperand::NegatedReg(name)) => {
                    let base_p = resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred);
                    let inv_p = alloc_anon_reg(ctx, IrType::Pred);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Xor,
                            dst: inv_p,
                            ty: IrType::Pred,
                            lhs: IrOperand::Reg(base_p),
                            rhs: IrOperand::ImmU64(1),
                        },
                    });
                    inv_p
                }
                _ => {
                    return Err(CompileError::LoweringError(
                        "expected register operand for selp predicate".to_owned(),
                    ))
                }
            };
            IrOp::Selp {
                dst,
                ty: inst_ty,
                a,
                b,
                pred: pred_reg,
            }
        }
        "bra" => {
            let target = match inst.operands.first() {
                Some(PtxOperand::Ident(lbl)) => lbl.clone(),
                _ => {
                    return Err(CompileError::LoweringError(
                        "bra expects a label identifier".to_owned(),
                    ))
                }
            };
            IrOp::Branch(target)
        }
        "bar" | "barrier" => {
            if inst.modifiers.iter().any(|m| m == "cluster") {
                if ctx.cluster_ctas > 1 {
                    return Err(CompileError::LoweringError(format!(
                        "multi-CTA barrier.cluster.* (.cluster_dim = {} CTAs) is not supported on AMDA targets",
                        ctx.cluster_ctas
                    )));
                }
                // Single-CTA (`1x1x1`) cluster arrive/wait reduces to a workgroup barrier.
                IrOp::Barrier
            } else if inst.modifiers.iter().any(|m| m == "red") {
                return lower_bar_red(inst, pred, ctx, out);
            } else if inst.modifiers.iter().any(|m| m == "warp") {
                ctx.atomic_modes.push((
                    out.len() as u32,
                    ATOMIC_SCOPE_SINGLETHREAD | (ATOMIC_ORD_ACQ_REL << 2),
                ));
                IrOp::MemBar
            } else {
                IrOp::Barrier
            }
        }
        "membar" | "fence" => {
            let scope = if inst.modifiers.iter().any(|m| m == "cta") {
                ATOMIC_SCOPE_WORKGROUP
            } else if inst.modifiers.iter().any(|m| m == "sys") {
                ATOMIC_SCOPE_SYSTEM
            } else {
                ATOMIC_SCOPE_AGENT
            };
            ctx.atomic_modes
                .push((out.len() as u32, scope | (ATOMIC_ORD_ACQ_REL << 2)));
            IrOp::MemBar
        }
        "activemask" => {
            let dst_name = expect_reg_operand(&inst.operands, 0, "activemask dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
            let t_pred = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: t_pred,
                    ty: IrType::Pred,
                    src: IrOperand::ImmU64(1),
                },
            });
            IrOp::WarpVote {
                mode: VoteMode::Ballot,
                dst,
                pred: t_pred,
                negated: false,
            }
        }
        "match" => {
            return lower_match_sync(inst, pred, ctx, out);
        }
        "testp" => {
            return lower_testp(inst, pred, ctx, out);
        }
        "shfl" => {
            let mode = inst
                .modifiers
                .iter()
                .find_map(|m| match m.as_str() {
                    "down" => Some(ShuffleMode::Down),
                    "up" => Some(ShuffleMode::Up),
                    "bfly" => Some(ShuffleMode::Bfly),
                    "idx" => Some(ShuffleMode::Idx),
                    _ => None,
                })
                .unwrap_or(ShuffleMode::Down);

            let is_sink =
                |op: &PtxOperand| matches!(op, PtxOperand::Ident(s) | PtxOperand::Reg(s) if s == "_");
            let (dst, opt_pred_dst) = match inst.operands.first() {
                Some(op) if is_sink(op) => (alloc_anon_reg(ctx, inst_ty), None),
                Some(PtxOperand::Reg(r)) => (
                    resolve_reg(ctx.reg_map, ctx.reg_types, r, inst_ty),
                    None,
                ),
                Some(PtxOperand::Tuple(items)) => {
                    let first = items.first().ok_or_else(|| {
                        CompileError::LoweringError(
                            "shfl destination tuple missing register".to_owned(),
                        )
                    })?;
                    let d = if is_sink(first) {
                        alloc_anon_reg(ctx, inst_ty)
                    } else if let PtxOperand::Reg(r) = first {
                        resolve_reg(ctx.reg_map, ctx.reg_types, r, inst_ty)
                    } else {
                        return Err(CompileError::LoweringError(
                            "shfl destination tuple missing register".to_owned(),
                        ));
                    };
                    let p_opt = match items.get(1) {
                        Some(op) if is_sink(op) => None,
                        Some(PtxOperand::Reg(p)) => Some(p.as_str()),
                        _ => None,
                    };
                    (d, p_opt)
                }
                _ => {
                    return Err(CompileError::LoweringError(
                        "shfl missing destination register".to_owned(),
                    ))
                }
            };
            let src_op = inst
                .operands
                .get(1)
                .ok_or_else(|| CompileError::LoweringError("shfl missing src".to_owned()))?;
            let delta_op = inst
                .operands
                .get(2)
                .ok_or_else(|| CompileError::LoweringError("shfl missing delta".to_owned()))?;
            let src = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
            let lane_delta = lower_op_ctx(delta_op, pred, ctx, out, IrType::U32)?;
            let width = match inst.operands.get(3) {
                Some(PtxOperand::ImmInt(c)) => {
                    let cu = *c as u32;
                    let seg_mask = (cu >> 8) & 0x1F;
                    if seg_mask == 0 && mode != ShuffleMode::Up {
                        let clamp_w = (cu & 0x1F) + 1;
                        if clamp_w.is_power_of_two() && clamp_w <= 32 {
                            clamp_w
                        } else {
                            32
                        }
                    } else {
                        let seg_w = 32u32.saturating_sub(seg_mask);
                        if seg_w.is_power_of_two() && seg_w > 0 && seg_w <= 32 {
                            seg_w
                        } else {
                            32
                        }
                    }
                }
                _ => 32,
            };
            // A register clamp cannot be represented by the static shuffle width.
            // PTX returns the caller's value on a failed bounds check, even
            // when the instruction omits the optional predicate destination.
            let dynamic_down = mode == ShuffleMode::Down
                && matches!(inst.operands.get(3), Some(PtxOperand::Reg(_)));
            let mut lane_delta = lane_delta;
            if opt_pred_dst.is_some() || dynamic_down {
                let p_dst = match opt_pred_dst {
                    Some(name) => resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred),
                    None => alloc_anon_reg(ctx, IrType::Pred),
                };
                if dynamic_down {
                    let delta = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::And,
                            dst: delta,
                            ty: IrType::U32,
                            lhs: lane_delta,
                            rhs: IrOperand::ImmU64(31),
                        },
                    });
                    lane_delta = IrOperand::Reg(delta);
                }
                let lane32 = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::And,
                        dst: lane32,
                        ty: IrType::U32,
                        lhs: IrOperand::Special(SpecialReg::LaneId),
                        rhs: IrOperand::ImmU64(31),
                    },
                });
                let imm_c = match inst.operands.get(3) {
                    Some(PtxOperand::ImmInt(c)) => Some(*c as u32),
                    None => Some(0x1f),
                    _ => None,
                };
                let imm_delta = match &lane_delta {
                    IrOperand::ImmU64(v) => Some(*v as u32),
                    _ => None,
                };
                let mut folded_pred = false;
                if let Some(cu) = imm_c {
                    let fval = cu & 31;
                    let segmask = (cu >> 8) & 31;
                    let not_segmask = segmask ^ 31;
                    let fval_masked = fval & not_segmask;
                    if segmask == 0 {
                        match (mode, fval, imm_delta) {
                            (ShuffleMode::Bfly, 31, Some(d)) if d < 32 => {
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Mov {
                                        dst: p_dst,
                                        ty: IrType::Pred,
                                        src: IrOperand::ImmU64(1),
                                    },
                                });
                                folded_pred = true;
                            }
                            (ShuffleMode::Idx, 31, _) => {
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Mov {
                                        dst: p_dst,
                                        ty: IrType::Pred,
                                        src: IrOperand::ImmU64(1),
                                    },
                                });
                                folded_pred = true;
                            }
                            (ShuffleMode::Down, 31, Some(d)) => {
                                if d == 0 {
                                    out.push(IrInst {
                                        pred,
                                        op: IrOp::Mov {
                                            dst: p_dst,
                                            ty: IrType::Pred,
                                            src: IrOperand::ImmU64(1),
                                        },
                                    });
                                } else if d >= 32 {
                                    out.push(IrInst {
                                        pred,
                                        op: IrOp::Mov {
                                            dst: p_dst,
                                            ty: IrType::Pred,
                                            src: IrOperand::ImmU64(0),
                                        },
                                    });
                                } else {
                                    out.push(IrInst {
                                        pred,
                                        op: IrOp::Setp {
                                            dst: p_dst,
                                            cmp: CmpOp::Lt,
                                            ty: IrType::U32,
                                            lhs: IrOperand::Reg(lane32),
                                            rhs: IrOperand::ImmU64(u64::from(32 - d)),
                                        },
                                    });
                                }
                                folded_pred = true;
                            }
                            (ShuffleMode::Up, 0, Some(d)) => {
                                if d == 0 {
                                    out.push(IrInst {
                                        pred,
                                        op: IrOp::Mov {
                                            dst: p_dst,
                                            ty: IrType::Pred,
                                            src: IrOperand::ImmU64(1),
                                        },
                                    });
                                } else if d >= 32 {
                                    out.push(IrInst {
                                        pred,
                                        op: IrOp::Mov {
                                            dst: p_dst,
                                            ty: IrType::Pred,
                                            src: IrOperand::ImmU64(0),
                                        },
                                    });
                                } else {
                                    out.push(IrInst {
                                        pred,
                                        op: IrOp::Setp {
                                            dst: p_dst,
                                            cmp: CmpOp::Ge,
                                            ty: IrType::U32,
                                            lhs: IrOperand::Reg(lane32),
                                            rhs: IrOperand::ImmU64(u64::from(d)),
                                        },
                                    });
                                }
                                folded_pred = true;
                            }
                            _ => {}
                        }
                    }
                    if !folded_pred {
                        let min_lane_op = if segmask == 0 {
                            IrOperand::ImmU64(0)
                        } else {
                            let ml = alloc_anon_reg(ctx, IrType::U32);
                            out.push(IrInst {
                                pred,
                                op: IrOp::Bin {
                                    op: BinOp::And,
                                    dst: ml,
                                    ty: IrType::U32,
                                    lhs: IrOperand::Reg(lane32),
                                    rhs: IrOperand::ImmU64(u64::from(segmask)),
                                },
                            });
                            IrOperand::Reg(ml)
                        };
                        let max_lane_op = if segmask == 0 {
                            IrOperand::ImmU64(u64::from(fval_masked))
                        } else {
                            let mxl = alloc_anon_reg(ctx, IrType::U32);
                            out.push(IrInst {
                                pred,
                                op: IrOp::Bin {
                                    op: BinOp::Or,
                                    dst: mxl,
                                    ty: IrType::U32,
                                    lhs: min_lane_op.clone(),
                                    rhs: IrOperand::ImmU64(u64::from(fval_masked)),
                                },
                            });
                            IrOperand::Reg(mxl)
                        };
                        match mode {
                            ShuffleMode::Up => {
                                let src_lane = alloc_anon_reg(ctx, IrType::I32);
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::Sub,
                                        dst: src_lane,
                                        ty: IrType::I32,
                                        lhs: IrOperand::Reg(lane32),
                                        rhs: lane_delta.clone(),
                                    },
                                });
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Setp {
                                        dst: p_dst,
                                        cmp: CmpOp::Ge,
                                        ty: IrType::I32,
                                        lhs: IrOperand::Reg(src_lane),
                                        rhs: max_lane_op,
                                    },
                                });
                            }
                            ShuffleMode::Down => {
                                let src_lane = alloc_anon_reg(ctx, IrType::U32);
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::Add,
                                        dst: src_lane,
                                        ty: IrType::U32,
                                        lhs: IrOperand::Reg(lane32),
                                        rhs: lane_delta.clone(),
                                    },
                                });
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Setp {
                                        dst: p_dst,
                                        cmp: CmpOp::Le,
                                        ty: IrType::U32,
                                        lhs: IrOperand::Reg(src_lane),
                                        rhs: max_lane_op,
                                    },
                                });
                            }
                            ShuffleMode::Bfly => {
                                let src_lane = alloc_anon_reg(ctx, IrType::U32);
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::Xor,
                                        dst: src_lane,
                                        ty: IrType::U32,
                                        lhs: IrOperand::Reg(lane32),
                                        rhs: lane_delta.clone(),
                                    },
                                });
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Setp {
                                        dst: p_dst,
                                        cmp: CmpOp::Le,
                                        ty: IrType::U32,
                                        lhs: IrOperand::Reg(src_lane),
                                        rhs: max_lane_op,
                                    },
                                });
                            }
                            ShuffleMode::Idx => {
                                let src_lane = alloc_anon_reg(ctx, IrType::U32);
                                let b_masked = alloc_anon_reg(ctx, IrType::U32);
                                let off_seg = alloc_anon_reg(ctx, IrType::U32);
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::And,
                                        dst: b_masked,
                                        ty: IrType::U32,
                                        lhs: lane_delta.clone(),
                                        rhs: IrOperand::ImmU64(31),
                                    },
                                });
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::And,
                                        dst: off_seg,
                                        ty: IrType::U32,
                                        lhs: IrOperand::Reg(b_masked),
                                        rhs: IrOperand::ImmU64(u64::from(not_segmask)),
                                    },
                                });
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Bin {
                                        op: BinOp::Or,
                                        dst: src_lane,
                                        ty: IrType::U32,
                                        lhs: min_lane_op,
                                        rhs: IrOperand::Reg(off_seg),
                                    },
                                });
                                out.push(IrInst {
                                    pred,
                                    op: IrOp::Setp {
                                        dst: p_dst,
                                        cmp: CmpOp::Le,
                                        ty: IrType::U32,
                                        lhs: IrOperand::Reg(src_lane),
                                        rhs: max_lane_op,
                                    },
                                });
                            }
                        }
                        folded_pred = true;
                    }
                }
                if !folded_pred {
                    let c_op = match inst.operands.get(3) {
                        Some(op3) => lower_op_ctx(op3, pred, ctx, out, IrType::U32)?,
                        None => IrOperand::ImmU64(0x1f),
                    };
                    let fval = alloc_anon_reg(ctx, IrType::U32);
                    let seg_shift = alloc_anon_reg(ctx, IrType::U32);
                    let segmask = alloc_anon_reg(ctx, IrType::U32);
                    let not_segmask = alloc_anon_reg(ctx, IrType::U32);
                    let min_lane = alloc_anon_reg(ctx, IrType::U32);
                    let fval_masked = alloc_anon_reg(ctx, IrType::U32);
                    let max_lane = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::And,
                            dst: fval,
                            ty: IrType::U32,
                            lhs: c_op.clone(),
                            rhs: IrOperand::ImmU64(31),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Shr,
                            dst: seg_shift,
                            ty: IrType::U32,
                            lhs: c_op,
                            rhs: IrOperand::ImmU64(8),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::And,
                            dst: segmask,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(seg_shift),
                            rhs: IrOperand::ImmU64(31),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Xor,
                            dst: not_segmask,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(segmask),
                            rhs: IrOperand::ImmU64(31),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::And,
                            dst: min_lane,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(lane32),
                            rhs: IrOperand::Reg(segmask),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::And,
                            dst: fval_masked,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(fval),
                            rhs: IrOperand::Reg(not_segmask),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Or,
                            dst: max_lane,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(min_lane),
                            rhs: IrOperand::Reg(fval_masked),
                        },
                    });
                    match mode {
                        ShuffleMode::Up => {
                            let src_lane = alloc_anon_reg(ctx, IrType::I32);
                            out.push(IrInst {
                                pred,
                                op: IrOp::Bin {
                                    op: BinOp::Sub,
                                    dst: src_lane,
                                    ty: IrType::I32,
                                    lhs: IrOperand::Reg(lane32),
                                    rhs: lane_delta.clone(),
                                },
                            });
                            out.push(IrInst {
                                pred,
                                op: IrOp::Setp {
                                    dst: p_dst,
                                    cmp: CmpOp::Ge,
                                    ty: IrType::I32,
                                    lhs: IrOperand::Reg(src_lane),
                                    rhs: IrOperand::Reg(max_lane),
                                },
                            });
                        }
                        ShuffleMode::Down => {
                            let src_lane = alloc_anon_reg(ctx, IrType::U32);
                            out.push(IrInst {
                                pred,
                                op: IrOp::Bin {
                                    op: BinOp::Add,
                                    dst: src_lane,
                                    ty: IrType::U32,
                                    lhs: IrOperand::Reg(lane32),
                                    rhs: lane_delta.clone(),
                                },
                            });
                            out.push(IrInst {
                                pred,
                                op: IrOp::Setp {
                                    dst: p_dst,
                                    cmp: CmpOp::Le,
                                    ty: IrType::U32,
                                    lhs: IrOperand::Reg(src_lane),
                                    rhs: IrOperand::Reg(max_lane),
                                },
                            });
                        }
                        ShuffleMode::Bfly => {
                            let src_lane = alloc_anon_reg(ctx, IrType::U32);
                            out.push(IrInst {
                                pred,
                                op: IrOp::Bin {
                                    op: BinOp::Xor,
                                    dst: src_lane,
                                    ty: IrType::U32,
                                    lhs: IrOperand::Reg(lane32),
                                    rhs: lane_delta.clone(),
                                },
                            });
                            out.push(IrInst {
                                pred,
                                op: IrOp::Setp {
                                    dst: p_dst,
                                    cmp: CmpOp::Le,
                                    ty: IrType::U32,
                                    lhs: IrOperand::Reg(src_lane),
                                    rhs: IrOperand::Reg(max_lane),
                                },
                            });
                        }
                        ShuffleMode::Idx => {
                            let src_lane = alloc_anon_reg(ctx, IrType::U32);
                            let b_masked = alloc_anon_reg(ctx, IrType::U32);
                            let off_seg = alloc_anon_reg(ctx, IrType::U32);
                            out.push(IrInst {
                                pred,
                                op: IrOp::Bin {
                                    op: BinOp::And,
                                    dst: b_masked,
                                    ty: IrType::U32,
                                    lhs: lane_delta.clone(),
                                    rhs: IrOperand::ImmU64(31),
                                },
                            });
                            out.push(IrInst {
                                pred,
                                op: IrOp::Bin {
                                    op: BinOp::And,
                                    dst: off_seg,
                                    ty: IrType::U32,
                                    lhs: IrOperand::Reg(b_masked),
                                    rhs: IrOperand::Reg(not_segmask),
                                },
                            });
                            out.push(IrInst {
                                pred,
                                op: IrOp::Bin {
                                    op: BinOp::Or,
                                    dst: src_lane,
                                    ty: IrType::U32,
                                    lhs: IrOperand::Reg(min_lane),
                                    rhs: IrOperand::Reg(off_seg),
                                },
                            });
                            out.push(IrInst {
                                pred,
                                op: IrOp::Setp {
                                    dst: p_dst,
                                    cmp: CmpOp::Le,
                                    ty: IrType::U32,
                                    lhs: IrOperand::Reg(src_lane),
                                    rhs: IrOperand::Reg(max_lane),
                                },
                            });
                        }
                    }
                }
                if dynamic_down {
                    // A zero offset reads self without disabling any source lanes.
                    let offset = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Selp {
                            dst: offset,
                            ty: IrType::U32,
                            a: lane_delta,
                            b: IrOperand::ImmU64(0),
                            pred: p_dst,
                        },
                    });
                    lane_delta = IrOperand::Reg(offset);
                }
            }
            IrOp::WarpShuffle {
                dst,
                mode,
                src,
                lane_delta,
                width,
            }
        }
        "vote" => {
            let mode = inst
                .modifiers
                .iter()
                .find_map(|m| match m.as_str() {
                    "ballot" => Some(VoteMode::Ballot),
                    "any" => Some(VoteMode::Any),
                    "all" => Some(VoteMode::All),
                    _ => None,
                })
                .unwrap_or(VoteMode::Any);
            let dst_ty = if mode == VoteMode::Ballot {
                IrType::U32
            } else {
                IrType::Pred
            };
            let dst = match inst.operands.first() {
                Some(PtxOperand::Ident(s) | PtxOperand::Reg(s)) if s == "_" => {
                    alloc_anon_reg(ctx, dst_ty)
                }
                _ => {
                    let dst_name = expect_reg_operand(&inst.operands, 0, "vote dst")?;
                    resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty)
                }
            };
            let (pred_reg, negated) = match inst.operands.get(1) {
                Some(PtxOperand::Reg(r)) => (
                    resolve_reg(ctx.reg_map, ctx.reg_types, r, IrType::Pred),
                    false,
                ),
                Some(PtxOperand::NegatedReg(r)) => (
                    resolve_reg(ctx.reg_map, ctx.reg_types, r, IrType::Pred),
                    true,
                ),
                Some(PtxOperand::ImmInt(v)) => {
                    let tmp = alloc_anon_reg(ctx, IrType::Pred);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst: tmp,
                            ty: IrType::Pred,
                            src: IrOperand::ImmU64(u64::from(*v != 0)),
                        },
                    });
                    (tmp, false)
                }
                _ => {
                    return Err(CompileError::LoweringError(
                        "vote missing predicate operand".to_owned(),
                    ))
                }
            };
            IrOp::WarpVote {
                mode,
                dst,
                pred: pred_reg,
                negated,
            }
        }
        "mma" => {
            let shape = crate::ptx::legalize_sm80::classify_hw_mma_sync(inst).ok_or_else(|| {
                CompileError::LoweringError(format!(
                    "unsupported mma instruction reaching IR lowering: {}",
                    inst.modifiers.join(".")
                ))
            })?;
            let kind = match shape {
                HwMmaSyncShape::F32F16M16N8K16 => MmaSyncKind::F32F16M16N8K16,
                HwMmaSyncShape::F32Bf16M16N8K16 => MmaSyncKind::F32Bf16M16N8K16,
                HwMmaSyncShape::S32S8M16N8K32 => MmaSyncKind::S32S8M16N8K32,
                HwMmaSyncShape::F32E4m3E4m3M16N8K32 => MmaSyncKind::F32E4m3E4m3M16N8K32,
                HwMmaSyncShape::F32E4m3E5m2M16N8K32 => MmaSyncKind::F32E4m3E5m2M16N8K32,
                HwMmaSyncShape::F32E5m2E4m3M16N8K32 => MmaSyncKind::F32E5m2E4m3M16N8K32,
                HwMmaSyncShape::F32E5m2E5m2M16N8K32 => MmaSyncKind::F32E5m2E5m2M16N8K32,
            };
            let acc_ty = if kind == MmaSyncKind::S32S8M16N8K32 {
                IrType::I32
            } else {
                IrType::F32
            };
            fn resolve_mma_tuple<const N: usize>(
                ctx: &mut LowerCtx<'_>,
                op: Option<&PtxOperand>,
                ty: IrType,
                what: &str,
            ) -> Result<[u32; N], CompileError> {
                let Some(PtxOperand::Tuple(v)) = op else {
                    return Err(CompileError::LoweringError(format!(
                        "mma.sync missing {what} tuple"
                    )));
                };
                if v.len() != N {
                    return Err(CompileError::LoweringError(format!(
                        "mma.sync {what} expected {N} regs, got {}",
                        v.len()
                    )));
                }
                let mut out = [0u32; N];
                for (i, elem) in v.iter().enumerate() {
                    let PtxOperand::Reg(name) = elem else {
                        return Err(CompileError::LoweringError(format!(
                            "mma.sync {what} requires registers"
                        )));
                    };
                    out[i] = resolve_reg(ctx.reg_map, ctx.reg_types, name, ty);
                }
                Ok(out)
            }
            let dsts = resolve_mma_tuple::<4>(ctx, inst.operands.first(), acc_ty, "d")?;
            let a = resolve_mma_tuple::<4>(ctx, inst.operands.get(1), IrType::U32, "a")?;
            let b = resolve_mma_tuple::<2>(ctx, inst.operands.get(2), IrType::U32, "b")?;
            let c = resolve_mma_tuple::<4>(ctx, inst.operands.get(3), acc_ty, "c")?;
            IrOp::MmaSync { kind, dsts, a, b, c }
        }
        "wgmma" => {
            return Err(CompileError::LoweringError(
                "Hopper wgmma.* is not supported on AMDA CDNA/RDNA targets".to_owned(),
            ));
        }
        "tcgen05" => {
            return Err(CompileError::LoweringError(
                "Blackwell tcgen05.* tensor-memory op is not supported on AMDA targets".to_owned(),
            ));
        }
        "tensormap" => {
            return Err(CompileError::LoweringError(
                "TMA tensormap.* is not supported on AMDA targets".to_owned(),
            ));
        }
        "multimem" => {
            return Err(CompileError::LoweringError(
                "NVSwitch multimem.* is not supported on AMDA targets".to_owned(),
            ));
        }
        "clusterlaunchcontrol" | "mapa" | "getctarank" => {
            return Err(CompileError::LoweringError(format!(
                "multi-CTA cluster op '{}' is not supported on AMDA targets",
                inst.opcode
            )));
        }
        "setmaxnreg" | "discard" | "pmevent" => {
            return Ok(());
        }
        "dp2a" => {
            if inst.operands.len() < 4 {
                return Err(CompileError::LoweringError(
                    "dp2a expects 4 operands (d, a, b, c)".to_owned(),
                ));
            }
            let dst_name = expect_reg_operand(&inst.operands, 0, "dp2a dst")?;
            let is_hi = inst.modifiers.iter().any(|m| m == "hi");
            let type_mods: Vec<&str> = inst
                .modifiers
                .iter()
                .map(String::as_str)
                .filter(|m| matches!(*m, "u32" | "s32"))
                .collect();
            let a_signed = type_mods.first().copied() == Some("s32");
            let b_signed = type_mods.get(1).copied().or(type_mods.first().copied()) == Some("s32");
            let out_ty = if a_signed || b_signed {
                IrType::I32
            } else {
                IrType::U32
            };
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, out_ty);
            let a_op = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U32)?;
            let b_op = lower_op_ctx(&inst.operands[2], pred, ctx, out, IrType::U32)?;
            let c_op = lower_op_ctx(&inst.operands[3], pred, ctx, out, out_ty)?;

            let a0 = alloc_anon_reg(ctx, out_ty);
            let a1 = alloc_anon_reg(ctx, out_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Bfe {
                    dst: a0,
                    signed: a_signed,
                    src: a_op.clone(),
                    pos: IrOperand::ImmU64(0),
                    len: IrOperand::ImmU64(16),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bfe {
                    dst: a1,
                    signed: a_signed,
                    src: a_op,
                    pos: IrOperand::ImmU64(16),
                    len: IrOperand::ImmU64(16),
                },
            });
            let b_base_pos = if is_hi { 16u64 } else { 0u64 };
            let b0 = alloc_anon_reg(ctx, out_ty);
            let b1 = alloc_anon_reg(ctx, out_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Bfe {
                    dst: b0,
                    signed: b_signed,
                    src: b_op.clone(),
                    pos: IrOperand::ImmU64(b_base_pos),
                    len: IrOperand::ImmU64(8),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bfe {
                    dst: b1,
                    signed: b_signed,
                    src: b_op,
                    pos: IrOperand::ImmU64(b_base_pos + 8),
                    len: IrOperand::ImmU64(8),
                },
            });
            let p0 = alloc_anon_reg(ctx, out_ty);
            let p1 = alloc_anon_reg(ctx, out_ty);
            let sum01 = alloc_anon_reg(ctx, out_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Mul,
                    dst: p0,
                    ty: out_ty,
                    lhs: IrOperand::Reg(a0),
                    rhs: IrOperand::Reg(b0),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Mul,
                    dst: p1,
                    ty: out_ty,
                    lhs: IrOperand::Reg(a1),
                    rhs: IrOperand::Reg(b1),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: sum01,
                    ty: out_ty,
                    lhs: IrOperand::Reg(p0),
                    rhs: IrOperand::Reg(p1),
                },
            });
            IrOp::Bin {
                op: BinOp::Add,
                dst,
                ty: out_ty,
                lhs: IrOperand::Reg(sum01),
                rhs: c_op,
            }
        }
        "isspacep" => {
            if inst.modifiers.iter().any(|m| m == "shared::cluster") {
                return Err(CompileError::LoweringError(
                    "multi-CTA distributed shared memory isspacep.shared::cluster is not supported on AMDA targets"
                        .to_owned(),
                ));
            }
            if inst.operands.len() < 2 {
                return Err(CompileError::LoweringError(
                    "isspacep expects 2 operands (pred_dst, ptr_src)".to_owned(),
                ));
            }
            let dst_name = expect_reg_operand(&inst.operands, 0, "isspacep dst")?;
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::Pred);
            let target_space = if inst
                .modifiers
                .iter()
                .any(|m| m == "shared" || m == "shared::cta")
            {
                AddressSpace::Shared
            } else if inst.modifiers.iter().any(|m| m == "local") {
                AddressSpace::Private
            } else if inst.modifiers.iter().any(|m| m == "const") {
                AddressSpace::Constant
            } else if inst.modifiers.iter().any(|m| m == "global") {
                AddressSpace::Global
            } else {
                return Err(CompileError::LoweringError(format!(
                    "unsupported isspacep modifier: {}",
                    inst.modifiers.join(".")
                )));
            };
            let src_op = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U64)?;
            let known_space = match &src_op {
                IrOperand::SharedOffset(_) => Some(AddressSpace::Shared),
                IrOperand::LocalOffset(_) => Some(AddressSpace::Private),
                IrOperand::GlobalSymbol(_) => Some(AddressSpace::Global),
                IrOperand::Reg(r) => ctx
                    .reg_spaces
                    .get(r)
                    .copied()
                    .filter(|&sp| sp != AddressSpace::Generic),
                _ => None,
            };
            if let Some(ksp) = known_space {
                let is_match = ksp == target_space
                    || (target_space == AddressSpace::Global && ksp == AddressSpace::Constant);
                IrOp::Mov {
                    dst,
                    ty: IrType::Pred,
                    src: IrOperand::ImmU64(u64::from(is_match)),
                }
            } else {
                let pc = out.len() as u32;
                out.push(IrInst {
                    pred,
                    op: IrOp::Mov {
                        dst,
                        ty: IrType::Pred,
                        src: IrOperand::ImmU64(u64::from(target_space == AddressSpace::Global)),
                    },
                });
                ctx.llvm_spans.push(LlvmSpan {
                    start_pc: pc,
                    end_pc: pc,
                    op: LlvmCustomOp::IsSpaceP {
                        dst,
                        src: src_op,
                        space: target_space,
                    },
                });
                return Ok(());
            }
        }
        "ret" | "exit" => {
            if let Some(lbl) = callee_ret_label {
                IrOp::Branch(lbl.to_owned())
            } else {
                IrOp::Return
            }
        }
        other => {
            return Err(CompileError::LoweringError(format!(
                "unsupported PTX instruction '{other}'"
            )))
        }
    };

    out.push(IrInst { pred, op });
    Ok(())
}

fn extract_reg_list<'a>(
    op: &'a PtxOperand,
    expected: usize,
    ctx_msg: &str,
) -> Result<Vec<&'a str>, CompileError> {
    match op {
        PtxOperand::Tuple(items) if items.len() >= expected => {
            let mut names = Vec::with_capacity(expected);
            for item in items.iter().take(expected) {
                match item {
                    PtxOperand::Reg(r) => names.push(r.as_str()),
                    PtxOperand::Ident(s) if s == "_" => names.push("_"),
                    _ => {
                        return Err(CompileError::LoweringError(format!(
                            "expected register in {ctx_msg}"
                        )))
                    }
                }
            }
            Ok(names)
        }
        _ => Err(CompileError::LoweringError(format!(
            "expected {expected}-element register tuple for {ctx_msg}"
        ))),
    }
}

fn inline_ptx_call(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
    inline_depth: usize,
) -> Result<(), CompileError> {
    if inline_depth >= 8 {
        return Err(CompileError::LoweringError(
            "max PTX .func inline depth exceeded (recursion not supported)".to_owned(),
        ));
    }

    let (ret_ops, func_name, arg_ops): (Vec<&PtxOperand>, &str, Vec<&PtxOperand>) =
        match inst.operands.as_slice() {
            [PtxOperand::Tuple(rets), PtxOperand::Ident(fname), PtxOperand::Tuple(args), ..] => (
                rets.iter().collect(),
                fname.as_str(),
                args.iter().collect(),
            ),
            [PtxOperand::Ident(fname), PtxOperand::Tuple(args), ..] => {
                (Vec::new(), fname.as_str(), args.iter().collect())
            }
            [PtxOperand::Ident(fname)] => (Vec::new(), fname.as_str(), Vec::new()),
            [PtxOperand::Reg(ret_r), PtxOperand::Ident(fname), PtxOperand::Tuple(args), ..] => {
                let _ = ret_r;
                (
                    vec![&inst.operands[0]],
                    fname.as_str(),
                    args.iter().collect(),
                )
            }
            _ => {
                return Err(CompileError::LoweringError(
                    "malformed PTX call instruction operands".to_owned(),
                ))
            }
        };

    let Some(&func) = ctx.func_map.get(func_name) else {
        if matches!(
            func_name,
            "vprintf"
                | "__assertfail"
                | "malloc"
                | "free"
                | "__cuda_syscall"
                | "cudaGraphSetConditional"
                | "cudaTriggerProgrammaticLaunchCompletion"
                | "cudaGridDependencySynchronize"
        ) {
            for caller_ret in &ret_ops {
                if let PtxOperand::Reg(cname) = caller_ret {
                    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, cname, IrType::U32);
                    let rty = ctx.reg_types[dst as usize];
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst,
                            ty: rty,
                            src: IrOperand::ImmU64(0),
                        },
                    });
                }
            }
            return Ok(());
        }
        return Err(CompileError::LoweringError(format!(
            "unknown PTX .func '{func_name}' in call"
        )));
    };

    // Lower direct or mutually recursive `.func` calls to real LLVM IR `call` instructions
    // instead of unrolling them during inlining.
    if ctx.recursive_funcs.contains(func_name) {
        if !ctx.called_recursive.iter().any(|n| n == func_name) {
            ctx.called_recursive.push(func_name.to_owned());
        }
        let mut args = Vec::with_capacity(arg_ops.len());
        for (idx, aop) in arg_ops.iter().enumerate() {
            let pty = func
                .in_params
                .get(idx)
                .map(|p| IrType::from_ptx(p.ty))
                .unwrap_or(IrType::U32);
            args.push(lower_op_ctx(aop, pred, ctx, out, pty)?);
        }
        let mut dsts = Vec::with_capacity(ret_ops.len());
        for (idx, rop) in ret_ops.iter().enumerate() {
            let rty = func
                .ret_params
                .get(idx)
                .map(|p| IrType::from_ptx(p.ty))
                .unwrap_or(IrType::U32);
            if let PtxOperand::Reg(cname) = rop {
                dsts.push(resolve_reg(ctx.reg_map, ctx.reg_types, cname, rty));
            }
        }
        out.push(IrInst {
            pred,
            op: IrOp::Call {
                dsts,
                func_name: func_name.to_owned(),
                args,
            },
        });
        return Ok(());
    }

    if ctx.inline_stack.iter().any(|s| s == func_name) {
        return Err(CompileError::LoweringError(format!(
            "cycle detected while inlining PTX .func '{func_name}'"
        )));
    }

    ctx.inline_counter += 1;
    let id = ctx.inline_counter;
    let prefix = format!("__inline_{id}_{}_", sanitize_llvm_ident(func_name));
    let ret_label = format!("{prefix}ret");
    let skip_label = format!("{prefix}skip");

    // Predicated call guard
    if let Some(pg) = pred {
        out.push(IrInst {
            pred: Some(IrPredGuard {
                reg: pg.reg,
                negated: !pg.negated,
            }),
            op: IrOp::Branch(skip_label.clone()),
        });
    }

    let mut callee_reg_map: HashMap<String, u32> = HashMap::new();
    let mut callee_spaces: HashMap<u32, AddressSpace> = HashMap::new();
    let mut local_in_params: HashMap<String, u32> = HashMap::new();
    let mut local_ret_params: HashMap<String, u32> = HashMap::new();

    for decl in &func.regs {
        let ir_ty = IrType::from_ptx(decl.ty);
        match decl.count {
            Some(n) => {
                for ridx in 0..n {
                    let cname = format!("{}{ridx}", decl.prefix);
                    let vreg = ctx.reg_types.len() as u32;
                    ctx.reg_types.push(ir_ty);
                    callee_reg_map.insert(cname, vreg);
                }
            }
            None => {
                let vreg = ctx.reg_types.len() as u32;
                ctx.reg_types.push(ir_ty);
                callee_reg_map.insert(decl.prefix.clone(), vreg);
            }
        }
    }

    // Allocate callee `.local` scratch reusing sequential sibling call frames while tracking high-water mark.
    let frame_base = *ctx.private_bytes;
    let mut call_cursor = frame_base;
    let mut callee_locals = ctx.local_offsets.clone();
    for l in &func.local_decls {
        let align = l.align.max(l.ty.byte_size()).max(1);
        call_cursor = align_up_u32(call_cursor, align);
        callee_locals.insert(l.name.clone(), call_cursor);
        call_cursor += l.ty.byte_size() * l.count.max(1);
    }

    let caller_local_off = |op: &PtxOperand, locals: &HashMap<String, u32>| -> Option<u32> {
        match op {
            PtxOperand::Reg(name) | PtxOperand::Ident(name) => locals.get(name).copied(),
            _ => None,
        }
    };

    // Bind input parameters into callee virtual registers or `.local` byte-array frames
    for (p, caller_arg) in func.in_params.iter().zip(arg_ops.iter()) {
        let p_bytes = p.ty.byte_size() * p.count.max(1);
        if let Some(src_off) = caller_local_off(caller_arg, ctx.local_offsets) {
            call_cursor = align_up_u32(call_cursor, p.align.unwrap_or(16).max(16));
            let dst_off = call_cursor;
            call_cursor += p_bytes;
            let mut copied = 0u32;
            while copied < p_bytes {
                let rem = p_bytes - copied;
                let (cty, step) = if rem >= 8 && (copied & 7) == 0 {
                    (IrType::U64, 8)
                } else if rem >= 4 && (copied & 3) == 0 {
                    (IrType::U32, 4)
                } else {
                    (IrType::U8, 1)
                };
                let tmp = alloc_anon_reg(ctx, cty);
                out.push(IrInst {
                    pred: None,
                    op: IrOp::Load {
                        dst: tmp,
                        ty: cty,
                        space: AddressSpace::Private,
                        base: IrOperand::LocalOffset(src_off),
                        offset: i64::from(copied),
                    },
                });
                out.push(IrInst {
                    pred: None,
                    op: IrOp::Store {
                        ty: cty,
                        space: AddressSpace::Private,
                        base: IrOperand::LocalOffset(dst_off),
                        offset: i64::from(copied),
                        src: IrOperand::Reg(tmp),
                    },
                });
                copied += step;
            }
            callee_locals.insert(p.name.clone(), dst_off);
            continue;
        }
        if p.count > 1 && p_bytes > 8 {
            let pty = IrType::from_ptx(p.ty);
            let arg_val = lower_op_ctx(caller_arg, None, ctx, out, pty)?;
            call_cursor = align_up_u32(call_cursor, p.align.unwrap_or(16).max(16));
            let dst_off = call_cursor;
            call_cursor += p_bytes;
            out.push(IrInst {
                pred: None,
                op: IrOp::Store {
                    ty: pty,
                    space: AddressSpace::Private,
                    base: IrOperand::LocalOffset(dst_off),
                    offset: 0,
                    src: arg_val,
                },
            });
            callee_locals.insert(p.name.clone(), dst_off);
            continue;
        }
        let pty = IrType::from_ptx(p.ty);
        let arg_val = lower_op_ctx(caller_arg, None, ctx, out, pty)?;
        let arg_space = match &arg_val {
            IrOperand::SharedOffset(_) => Some(AddressSpace::Shared),
            IrOperand::LocalOffset(_) => Some(AddressSpace::Private),
            IrOperand::Reg(sr) => ctx.reg_spaces.get(sr).copied(),
            _ => None,
        };
        let pvreg = ctx.reg_types.len() as u32;
        ctx.reg_types.push(pty);
        out.push(IrInst {
            pred: None,
            op: IrOp::Mov {
                dst: pvreg,
                ty: pty,
                src: arg_val,
            },
        });
        if let Some(sp) = arg_space {
            callee_spaces.insert(pvreg, sp);
        }
        local_in_params.insert(p.name.clone(), pvreg);
        if p.name.starts_with('%') {
            callee_reg_map.insert(p.name.clone(), pvreg);
        }
    }

    // Allocate callee return parameter registers or direct `.local` return buffers
    let mut ret_vregs: Vec<Option<(u32, IrType)>> = Vec::new();
    for (idx, p) in func.ret_params.iter().enumerate() {
        let p_bytes = p.ty.byte_size() * p.count.max(1);
        if let Some(dst_off) = ret_ops
            .get(idx)
            .and_then(|op| caller_local_off(op, ctx.local_offsets))
        {
            callee_locals.insert(p.name.clone(), dst_off);
            ret_vregs.push(None);
            continue;
        }
        if p.count > 1 && p_bytes > 8 {
            call_cursor = align_up_u32(call_cursor, p.align.unwrap_or(16).max(16));
            let dst_off = call_cursor;
            call_cursor += p_bytes;
            callee_locals.insert(p.name.clone(), dst_off);
            ret_vregs.push(None);
            continue;
        }
        let pty = IrType::from_ptx(p.ty);
        let rvreg = ctx.reg_types.len() as u32;
        ctx.reg_types.push(pty);
        local_ret_params.insert(p.name.clone(), rvreg);
        if p.name.starts_with('%') {
            callee_reg_map.insert(p.name.clone(), rvreg);
        }
        ret_vregs.push(Some((rvreg, pty)));
    }
    call_cursor = align_up_u32(call_cursor, 16);
    *ctx.max_private_bytes = (*ctx.max_private_bytes).max(call_cursor);

    let empty_pmap: HashMap<String, u32> = HashMap::new();
    let mut callee_carry: Option<u32> = None;
    ctx.inline_stack.push(func_name.to_owned());
    let mut sub_ctx = LowerCtx {
        target: ctx.target,
        cluster_ctas: ctx.cluster_ctas,
        func_map: ctx.func_map,
        recursive_funcs: ctx.recursive_funcs,
        inline_stack: ctx.inline_stack,
        called_recursive: ctx.called_recursive,
        reg_map: &mut callee_reg_map,
        reg_types: ctx.reg_types,
        reg_spaces: &mut callee_spaces,
        param_map: &empty_pmap,
        shared_offsets: ctx.shared_offsets,
        const_offsets: ctx.const_offsets,
        global_sym_map: ctx.global_sym_map,
        local_offsets: &mut callee_locals,
        private_bytes: &mut call_cursor,
        max_private_bytes: ctx.max_private_bytes,
        carry_reg: &mut callee_carry,
        llvm_spans: ctx.llvm_spans,
        vec4_global_pcs: ctx.vec4_global_pcs,
        atomic_modes: ctx.atomic_modes,
        nc_load_pcs: ctx.nc_load_pcs,
        bar_red_shared_offset: ctx.bar_red_shared_offset,
        inline_counter: ctx.inline_counter,
    };

    let inline_res: Result<(), CompileError> = (|| {
        for stmt in &func.statements {
            match stmt {
                PtxStatement::Label(lbl) => out.push(IrInst {
                    pred: None,
                    op: IrOp::Label(format!("{prefix}{lbl}")),
                }),
                PtxStatement::Instruction(cinst) => {
                    // Rewrite internal branch targets cleanly with inline prefix
                    let mut cloned = cinst.clone();
                    if cloned.opcode == "bra" {
                        if let Some(PtxOperand::Ident(lbl)) = cloned.operands.first_mut() {
                            *lbl = format!("{prefix}{lbl}");
                        }
                    }
                    lower_instruction(
                        &cloned,
                        &mut sub_ctx,
                        &local_in_params,
                        &local_ret_params,
                        Some(&ret_label),
                        out,
                        inline_depth + 1,
                    )?;
                }
            }
        }
        Ok(())
    })();
    ctx.inline_counter = sub_ctx.inline_counter;
    ctx.inline_stack.pop();
    inline_res?;
    *ctx.max_private_bytes = (*ctx.max_private_bytes).max(call_cursor);

    out.push(IrInst {
        pred: None,
        op: IrOp::Label(ret_label),
    });

    // Copy return registers back into caller destinations
    for (caller_ret, ret_slot) in ret_ops.iter().zip(ret_vregs.iter()) {
        let Some((rvreg, rty)) = ret_slot else {
            continue;
        };
        if let PtxOperand::Reg(cname) = caller_ret {
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, cname, *rty);
            if let Some(&sp) = callee_spaces.get(rvreg) {
                match ctx.reg_spaces.get(&dst).copied() {
                    Some(existing) if existing != sp && pred.is_some() => {
                        ctx.reg_spaces.insert(dst, AddressSpace::Generic);
                    }
                    Some(AddressSpace::Generic) => {}
                    _ => {
                        ctx.reg_spaces.insert(dst, sp);
                    }
                }
            }
            out.push(IrInst {
                pred: None,
                op: IrOp::Mov {
                    dst,
                    ty: *rty,
                    src: IrOperand::Reg(*rvreg),
                },
            });
        }
    }

    if pred.is_some() {
        out.push(IrInst {
            pred: None,
            op: IrOp::Label(skip_label),
        });
    }

    Ok(())
}

fn resolve_reg(
    reg_map: &mut HashMap<String, u32>,
    reg_types: &mut Vec<IrType>,
    name: &str,
    default_ty: IrType,
) -> u32 {
    if let Some(&id) = reg_map.get(name) {
        return id;
    }
    let id = reg_types.len() as u32;
    reg_map.insert(name.to_owned(), id);
    reg_types.push(default_ty);
    id
}

fn alloc_anon_reg(ctx: &mut LowerCtx<'_>, ty: IrType) -> u32 {
    let id = ctx.reg_types.len() as u32;
    ctx.reg_types.push(ty);
    id
}

fn collect_addr_taken_params(
    op: &PtxOperand,
    param_map: &HashMap<String, u32>,
    out: &mut HashSet<u32>,
) {
    match op {
        PtxOperand::Ident(sym) | PtxOperand::SymbolOffset { sym, .. } => {
            if let Some(&pidx) = param_map.get(sym) {
                out.insert(pidx);
            }
        }
        PtxOperand::Tuple(items) => {
            for item in items {
                collect_addr_taken_params(item, param_map, out);
            }
        }
        _ => {}
    }
}

fn widened_int_target(src_ty: IrType, dst_reg_ty: IrType) -> Option<IrType> {
    let is_flt = |t: IrType| matches!(t, IrType::F16 | IrType::Bf16 | IrType::F32 | IrType::F64);
    if dst_reg_ty.byte_size() <= src_ty.byte_size() || is_flt(src_ty) || is_flt(dst_reg_ty) {
        return None;
    }
    let signed = matches!(src_ty, IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64);
    Some(match (dst_reg_ty.byte_size(), signed) {
        (2, true) => IrType::I16,
        (2, false) => IrType::U16,
        (4, true) => IrType::I32,
        (4, false) => IrType::U32,
        (8, true) => IrType::I64,
        (8, false) => IrType::U64,
        _ => return None,
    })
}

fn emit_reg_copy_or_widen(
    dst: u32,
    src_vreg: u32,
    inst_ty: IrType,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    if let Some(&sp) = ctx.reg_spaces.get(&src_vreg) {
        if ctx.reg_spaces.get(&dst) != Some(&AddressSpace::Generic) {
            ctx.reg_spaces.insert(dst, sp);
        }
    }
    let dst_reg_ty = ctx.reg_types[dst as usize];
    if let Some(target_ty) = widened_int_target(inst_ty, dst_reg_ty) {
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst,
                dst_ty: target_ty,
                src_ty: inst_ty,
                src: IrOperand::Reg(src_vreg),
            },
        });
    } else {
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst,
                ty: inst_ty,
                src: IrOperand::Reg(src_vreg),
            },
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_load_param_maybe_widen(
    dst: u32,
    inst_ty: IrType,
    param_idx: u32,
    offset: u32,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    let dst_reg_ty = ctx.reg_types[dst as usize];
    if let Some(target_ty) = widened_int_target(inst_ty, dst_reg_ty) {
        let tmp = alloc_anon_reg(ctx, inst_ty);
        out.push(IrInst {
            pred,
            op: IrOp::LoadParam {
                dst: tmp,
                ty: inst_ty,
                param_idx,
                offset,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst,
                dst_ty: target_ty,
                src_ty: inst_ty,
                src: IrOperand::Reg(tmp),
            },
        });
    } else {
        out.push(IrInst {
            pred,
            op: IrOp::LoadParam {
                dst,
                ty: inst_ty,
                param_idx,
                offset,
            },
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_load_maybe_widen(
    dst: u32,
    inst_ty: IrType,
    space: AddressSpace,
    base_op: IrOperand,
    offset: i64,
    is_volatile: bool,
    is_nc: bool,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    let dst_reg_ty = ctx.reg_types[dst as usize];
    if let Some(target_ty) = widened_int_target(inst_ty, dst_reg_ty) {
        let tmp = alloc_anon_reg(ctx, inst_ty);
        let pc = out.len() as u32;
        out.push(IrInst {
            pred,
            op: IrOp::Load {
                dst: tmp,
                ty: inst_ty,
                space,
                base: base_op.clone(),
                offset,
            },
        });
        if is_nc {
            ctx.nc_load_pcs.push(pc);
        }
        if is_volatile {
            ctx.llvm_spans.push(LlvmSpan {
                start_pc: pc,
                end_pc: pc,
                op: LlvmCustomOp::VolatileLoad {
                    dst: tmp,
                    ty: inst_ty,
                    space,
                    base: base_op,
                    offset,
                },
            });
        }
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst,
                dst_ty: target_ty,
                src_ty: inst_ty,
                src: IrOperand::Reg(tmp),
            },
        });
    } else {
        let pc = out.len() as u32;
        out.push(IrInst {
            pred,
            op: IrOp::Load {
                dst,
                ty: inst_ty,
                space,
                base: base_op.clone(),
                offset,
            },
        });
        if is_nc {
            ctx.nc_load_pcs.push(pc);
        }
        if is_volatile {
            ctx.llvm_spans.push(LlvmSpan {
                start_pc: pc,
                end_pc: pc,
                op: LlvmCustomOp::VolatileLoad {
                    dst,
                    ty: inst_ty,
                    space,
                    base: base_op,
                    offset,
                },
            });
        }
    }
}

const fn mul_wide_dst_spec(src_ty: IrType) -> (IrType, &'static str) {
    match src_ty {
        IrType::I8 => (IrType::I16, "sext"),
        IrType::U8 => (IrType::U16, "zext"),
        IrType::I16 => (IrType::I32, "sext"),
        IrType::U16 => (IrType::U32, "zext"),
        IrType::I32 => (IrType::I64, "sext"),
        _ => (IrType::U64, "zext"),
    }
}

fn operand_is_const_sym(op: &PtxOperand, const_offsets: &HashMap<String, u32>) -> bool {
    match op {
        PtxOperand::Ident(sym) | PtxOperand::SymbolOffset { sym, .. } => {
            const_offsets.contains_key(sym)
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_addr_base(
    base_name: &str,
    reg_map: &mut HashMap<String, u32>,
    reg_types: &mut Vec<IrType>,
    reg_spaces: &HashMap<u32, AddressSpace>,
    shared_offsets: &HashMap<String, u32>,
    const_offsets: &HashMap<String, u32>,
    global_sym_map: &HashMap<String, u32>,
    local_offsets: &HashMap<String, u32>,
) -> Result<(IrOperand, AddressSpace), CompileError> {
    if let Some(&off) = shared_offsets.get(base_name) {
        return Ok((IrOperand::SharedOffset(off), AddressSpace::Shared));
    }
    if let Some(&gidx) = global_sym_map.get(base_name) {
        return Ok((IrOperand::GlobalSymbol(gidx), AddressSpace::Global));
    }
    if let Some(&off) = const_offsets.get(base_name) {
        return Ok((IrOperand::ImmU64(u64::from(off)), AddressSpace::Constant));
    }
    if let Some(&off) = local_offsets.get(base_name) {
        return Ok((IrOperand::LocalOffset(off), AddressSpace::Private));
    }
    if base_name.starts_with('%') {
        let reg_id = resolve_reg(reg_map, reg_types, base_name, IrType::U64);
        let space = reg_spaces
            .get(&reg_id)
            .copied()
            .unwrap_or(AddressSpace::Generic);
        return Ok((IrOperand::Reg(reg_id), space));
    }
    Err(CompileError::LoweringError(format!(
        "unknown memory base '{base_name}'"
    )))
}

fn lower_op_ctx(
    op: &PtxOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
    hint_ty: IrType,
) -> Result<IrOperand, CompileError> {
    match op {
        PtxOperand::Reg(name) => {
            if let Some(sp) = SpecialReg::from_name(name) {
                return Ok(IrOperand::Special(sp));
            }
            match name.as_str() {
                "%warpid" => {
                    let y_mul = alloc_anon_reg(ctx, IrType::U32);
                    let xy = alloc_anon_reg(ctx, IrType::U32);
                    let z_xy = alloc_anon_reg(ctx, IrType::U32);
                    let z_mul = alloc_anon_reg(ctx, IrType::U32);
                    let flat = alloc_anon_reg(ctx, IrType::U32);
                    let warp = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Mul,
                            dst: y_mul,
                            ty: IrType::U32,
                            lhs: IrOperand::Special(SpecialReg::TidY),
                            rhs: IrOperand::Special(SpecialReg::NtidX),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Add,
                            dst: xy,
                            ty: IrType::U32,
                            lhs: IrOperand::Special(SpecialReg::TidX),
                            rhs: IrOperand::Reg(y_mul),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Mul,
                            dst: z_xy,
                            ty: IrType::U32,
                            lhs: IrOperand::Special(SpecialReg::NtidX),
                            rhs: IrOperand::Special(SpecialReg::NtidY),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Mul,
                            dst: z_mul,
                            ty: IrType::U32,
                            lhs: IrOperand::Special(SpecialReg::TidZ),
                            rhs: IrOperand::Reg(z_xy),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Add,
                            dst: flat,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(xy),
                            rhs: IrOperand::Reg(z_mul),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Shr,
                            dst: warp,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(flat),
                            rhs: IrOperand::ImmU64(5),
                        },
                    });
                    Ok(IrOperand::Reg(warp))
                }
                "%lanemask_eq" | "%lanemask_lt" | "%lanemask_le" | "%lanemask_gt"
                | "%lanemask_ge" => {
                    let eq = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Shl,
                            dst: eq,
                            ty: IrType::U32,
                            lhs: IrOperand::ImmU64(1),
                            rhs: IrOperand::Special(SpecialReg::LaneId),
                        },
                    });
                    if name == "%lanemask_eq" {
                        return Ok(IrOperand::Reg(eq));
                    }
                    let lt = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Sub,
                            dst: lt,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(eq),
                            rhs: IrOperand::ImmU64(1),
                        },
                    });
                    if name == "%lanemask_lt" {
                        return Ok(IrOperand::Reg(lt));
                    }
                    if name == "%lanemask_ge" {
                        let ge = alloc_anon_reg(ctx, IrType::U32);
                        out.push(IrInst {
                            pred,
                            op: IrOp::Bin {
                                op: BinOp::Xor,
                                dst: ge,
                                ty: IrType::U32,
                                lhs: IrOperand::Reg(lt),
                                rhs: IrOperand::ImmI64(-1),
                            },
                        });
                        return Ok(IrOperand::Reg(ge));
                    }
                    let le = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Or,
                            dst: le,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(lt),
                            rhs: IrOperand::Reg(eq),
                        },
                    });
                    if name == "%lanemask_le" {
                        return Ok(IrOperand::Reg(le));
                    }
                    let gt = alloc_anon_reg(ctx, IrType::U32);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Xor,
                            dst: gt,
                            ty: IrType::U32,
                            lhs: IrOperand::Reg(le),
                            rhs: IrOperand::ImmI64(-1),
                        },
                    });
                    Ok(IrOperand::Reg(gt))
                }
                "%clock" | "%clock64" | "%globaltimer" | "%globaltimer_lo" | "%globaltimer_hi" => {
                    let is_64 = matches!(name.as_str(), "%clock64" | "%globaltimer");
                    let ty = if is_64 { IrType::U64 } else { IrType::U32 };
                    let dst = alloc_anon_reg(ctx, ty);
                    let pc = out.len() as u32;
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst,
                            ty,
                            src: IrOperand::ImmU64(0),
                        },
                    });
                    if pred.is_none() {
                        ctx.llvm_spans.push(LlvmSpan {
                            start_pc: pc,
                            end_pc: pc,
                            op: LlvmCustomOp::ReadCycleCounter { dst, is_64 },
                        });
                    }
                    Ok(IrOperand::Reg(dst))
                }
                "%nsmid" | "%nwarpid" => Ok(IrOperand::ImmU64(32)),
                "%smid" | "%gridid" => Ok(IrOperand::ImmU64(0)),
                "%cluster_ctarank"
                | "%cluster_ctaid.x"
                | "%cluster_ctaid.y"
                | "%cluster_ctaid.z" => {
                    if ctx.cluster_ctas > 1 {
                        return Err(CompileError::LoweringError(format!(
                            "multi-CTA special register '{name}' (.cluster_dim = {} CTAs) is not supported on AMDA targets",
                            ctx.cluster_ctas
                        )));
                    }
                    Ok(IrOperand::ImmU64(0))
                }
                "%is_explicit_cluster" => Ok(IrOperand::ImmU64(0)),
                "%cluster_nctarank"
                | "%cluster_nctaid.x"
                | "%cluster_nctaid.y"
                | "%cluster_nctaid.z" => {
                    if ctx.cluster_ctas > 1 {
                        return Err(CompileError::LoweringError(format!(
                            "multi-CTA special register '{name}' (.cluster_dim = {} CTAs) is not supported on AMDA targets",
                            ctx.cluster_ctas
                        )));
                    }
                    Ok(IrOperand::ImmU64(1))
                }
                "%clusterid.x" => Ok(IrOperand::Special(SpecialReg::CtaIdX)),
                "%clusterid.y" => Ok(IrOperand::Special(SpecialReg::CtaIdY)),
                "%clusterid.z" => Ok(IrOperand::Special(SpecialReg::CtaIdZ)),
                "%nclusterid.x" => Ok(IrOperand::Special(SpecialReg::NctaIdX)),
                "%nclusterid.y" => Ok(IrOperand::Special(SpecialReg::NctaIdY)),
                "%nclusterid.z" => Ok(IrOperand::Special(SpecialReg::NctaIdZ)),
                _ => Ok(IrOperand::Reg(resolve_reg(
                    ctx.reg_map,
                    ctx.reg_types,
                    name,
                    hint_ty,
                ))),
            }
        }
        PtxOperand::NegatedReg(name) => {
            let base_p = resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred);
            let inv_p = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst: inv_p,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(base_p),
                    rhs: IrOperand::ImmU64(1),
                },
            });
            Ok(IrOperand::Reg(inv_p))
        }
        PtxOperand::ImmInt(v) => {
            if matches!(
                hint_ty,
                IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64
            ) || *v < 0
            {
                Ok(IrOperand::ImmI64(*v as i64))
            } else {
                Ok(IrOperand::ImmU64(*v as u64))
            }
        }
        PtxOperand::ImmFloat(v) => Ok(IrOperand::ImmF64(*v)),
        PtxOperand::Ident(sym) => {
            if sym == "WARP_SZ" {
                Ok(IrOperand::ImmU64(32))
            } else if let Some(&off) = ctx.shared_offsets.get(sym) {
                Ok(IrOperand::SharedOffset(off))
            } else if let Some(&gidx) = ctx.global_sym_map.get(sym) {
                Ok(IrOperand::GlobalSymbol(gidx))
            } else if let Some(&off) = ctx.const_offsets.get(sym) {
                Ok(IrOperand::ImmU64(u64::from(off)))
            } else if let Some(&off) = ctx.local_offsets.get(sym) {
                Ok(IrOperand::LocalOffset(off))
            } else if let Some(&pidx) = ctx.param_map.get(sym) {
                Ok(IrOperand::Param(pidx))
            } else {
                Err(CompileError::LoweringError(format!(
                    "unresolved symbol operand '{sym}'"
                )))
            }
        }
        PtxOperand::SymbolOffset { sym, offset } => {
            if sym == "WARP_SZ" {
                Ok(IrOperand::ImmI64(32 + *offset))
            } else if let Some(&off) = ctx.shared_offsets.get(sym) {
                let eff = (i64::from(off) + *offset).max(0) as u32;
                Ok(IrOperand::SharedOffset(eff))
            } else if let Some(&gidx) = ctx.global_sym_map.get(sym) {
                if *offset == 0 {
                    Ok(IrOperand::GlobalSymbol(gidx))
                } else {
                    let dst = alloc_anon_reg(ctx, IrType::U64);
                    ctx.reg_spaces.insert(dst, AddressSpace::Global);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Add,
                            dst,
                            ty: IrType::U64,
                            lhs: IrOperand::GlobalSymbol(gidx),
                            rhs: IrOperand::ImmI64(*offset),
                        },
                    });
                    Ok(IrOperand::Reg(dst))
                }
            } else if let Some(&off) = ctx.const_offsets.get(sym) {
                let eff = (i64::from(off) + *offset).max(0) as u64;
                Ok(IrOperand::ImmU64(eff))
            } else if let Some(&off) = ctx.local_offsets.get(sym) {
                let eff = (i64::from(off) + *offset).max(0) as u32;
                Ok(IrOperand::LocalOffset(eff))
            } else if let Some(&pidx) = ctx.param_map.get(sym) {
                if *offset == 0 {
                    Ok(IrOperand::Param(pidx))
                } else {
                    let dst = alloc_anon_reg(ctx, IrType::U64);
                    ctx.reg_spaces.insert(dst, AddressSpace::Global);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Add,
                            dst,
                            ty: IrType::U64,
                            lhs: IrOperand::Param(pidx),
                            rhs: IrOperand::ImmI64(*offset),
                        },
                    });
                    Ok(IrOperand::Reg(dst))
                }
            } else {
                Err(CompileError::LoweringError(format!(
                    "unresolved symbol+offset operand '{sym} + {offset}'"
                )))
            }
        }
        PtxOperand::Tuple(items) if items.len() == 1 => {
            lower_op_ctx(&items[0], pred, ctx, out, hint_ty)
        }
        PtxOperand::Mem { .. } | PtxOperand::Tuple(_) => Err(CompileError::LoweringError(
            "unexpected memory/tuple operand".to_owned(),
        )),
    }
}

fn emit_clamp_f32_range(
    dst: u32,
    lo: f64,
    hi: f64,
    pred: Option<IrPredGuard>,
    out: &mut Vec<IrInst>,
) {
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Max,
            dst,
            ty: IrType::F32,
            lhs: IrOperand::Reg(dst),
            rhs: IrOperand::ImmF64(lo),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Min,
            dst,
            ty: IrType::F32,
            lhs: IrOperand::Reg(dst),
            rhs: IrOperand::ImmF64(hi),
        },
    });
}

fn lower_copysign_inst(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    // PTX syntax: `copysign.type d, a, b;` -> sign from `a`, magnitude from `b`.
    let dst_name = expect_reg_operand(&inst.operands, 0, "copysign dst")?;
    let a_op = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("copysign missing sign operand".to_owned()))?;
    let b_op = inst
        .operands
        .get(2)
        .ok_or_else(|| CompileError::LoweringError("copysign missing mag operand".to_owned()))?;

    let (flt_ty, int_ty, sign_mask) = match inst_ty {
        IrType::F64 => (IrType::F64, IrType::U64, 0x8000_0000_0000_0000u64),
        IrType::F16 => (IrType::F16, IrType::U16, 0x8000u64),
        IrType::Bf16 => (IrType::Bf16, IrType::U16, 0x8000u64),
        _ => (IrType::F32, IrType::U32, 0x8000_0000u64),
    };
    let mag_mask = !sign_mask
        & match int_ty {
            IrType::U16 => 0xFFFFu64,
            IrType::U32 => 0xFFFF_FFFFu64,
            _ => u64::MAX,
        };

    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, flt_ty);
    let sign_src = lower_op_ctx(a_op, pred, ctx, out, flt_ty)?;
    let mag_src = lower_op_ctx(b_op, pred, ctx, out, flt_ty)?;

    // Ensure float operands live in typed float regs so subsequent integer bitwise ops
    // emit IEEE-754 bitcasts via `coerce_val` rather than numeric conversions.
    let sign_f = match sign_src {
        IrOperand::Reg(r) if ctx.reg_types.get(r as usize).copied() == Some(flt_ty) => r,
        other => {
            let tmp = alloc_anon_reg(ctx, flt_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: tmp,
                    ty: flt_ty,
                    src: other,
                },
            });
            tmp
        }
    };
    let mag_f = match mag_src {
        IrOperand::Reg(r) if ctx.reg_types.get(r as usize).copied() == Some(flt_ty) => r,
        other => {
            let tmp = alloc_anon_reg(ctx, flt_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: tmp,
                    ty: flt_ty,
                    src: other,
                },
            });
            tmp
        }
    };

    let sign_bits = alloc_anon_reg(ctx, int_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: sign_bits,
            ty: int_ty,
            lhs: IrOperand::Reg(sign_f),
            rhs: IrOperand::ImmU64(sign_mask),
        },
    });
    let mag_bits = alloc_anon_reg(ctx, int_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: mag_bits,
            ty: int_ty,
            lhs: IrOperand::Reg(mag_f),
            rhs: IrOperand::ImmU64(mag_mask),
        },
    });
    let combined = alloc_anon_reg(ctx, int_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst: combined,
            ty: int_ty,
            lhs: IrOperand::Reg(sign_bits),
            rhs: IrOperand::Reg(mag_bits),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst,
            ty: flt_ty,
            src: IrOperand::Reg(combined),
        },
    });
    Ok(())
}

fn emit_clamp_f32_unit(dst: u32, pred: Option<IrPredGuard>, out: &mut Vec<IrInst>) {
    emit_clamp_f32_range(dst, 0.0, 1.0, pred, out);
}

fn lower_tuple_unpack_mov(
    inst_ty: IrType,
    dsts: &[PtxOperand],
    src_op: &PtxOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let (int_ty, half_ty, half_bits) = match inst_ty.byte_size() {
        8 => (IrType::U64, IrType::U32, 32u64),
        4 => (IrType::U32, IrType::U16, 16u64),
        _ => (IrType::U16, IrType::U8, 8u64),
    };
    let src_val = lower_op_ctx(src_op, pred, ctx, out, inst_ty)?;
    let full_reg = alloc_anon_reg(ctx, int_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: full_reg,
            ty: int_ty,
            src: src_val,
        },
    });

    if let Some(PtxOperand::Reg(lo_name)) = dsts.first() {
        if lo_name != "_" {
            let d_lo = resolve_reg(ctx.reg_map, ctx.reg_types, lo_name, half_ty);
            let d_lo_ty = ctx.reg_types[d_lo as usize];
            let lo_bits = alloc_anon_reg(ctx, half_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: lo_bits,
                    dst_ty: half_ty,
                    src_ty: int_ty,
                    src: IrOperand::Reg(full_reg),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: d_lo,
                    ty: d_lo_ty,
                    src: IrOperand::Reg(lo_bits),
                },
            });
        }
    }

    if let Some(PtxOperand::Reg(hi_name)) = dsts.get(1) {
        if hi_name != "_" {
            let d_hi = resolve_reg(ctx.reg_map, ctx.reg_types, hi_name, half_ty);
            let d_hi_ty = ctx.reg_types[d_hi as usize];
            let shifted = alloc_anon_reg(ctx, int_ty);
            let hi_bits = alloc_anon_reg(ctx, half_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: shifted,
                    ty: int_ty,
                    lhs: IrOperand::Reg(full_reg),
                    rhs: IrOperand::ImmU64(half_bits),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: hi_bits,
                    dst_ty: half_ty,
                    src_ty: int_ty,
                    src: IrOperand::Reg(shifted),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: d_hi,
                    ty: d_hi_ty,
                    src: IrOperand::Reg(hi_bits),
                },
            });
        }
    }
    Ok(())
}

fn lower_tuple_pack_mov(
    inst_ty: IrType,
    dst_name: &str,
    srcs: &[PtxOperand],
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let (int_ty, half_ty, half_bits) = match inst_ty.byte_size() {
        8 => (IrType::U64, IrType::U32, 32u64),
        4 => (IrType::U32, IrType::U16, 16u64),
        _ => (IrType::U16, IrType::U8, 8u64),
    };
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
    let dst_ty = ctx.reg_types[dst as usize];

    let s0 = lower_op_ctx(&srcs[0], pred, ctx, out, half_ty)?;
    let s1 = lower_op_ctx(&srcs[1], pred, ctx, out, half_ty)?;
    let r0 = alloc_anon_reg(ctx, half_ty);
    let r1 = alloc_anon_reg(ctx, half_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: r0,
            ty: half_ty,
            src: s0,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: r1,
            ty: half_ty,
            src: s1,
        },
    });
    let lo_w = alloc_anon_reg(ctx, int_ty);
    let hi_w0 = alloc_anon_reg(ctx, int_ty);
    let hi_w = alloc_anon_reg(ctx, int_ty);
    let packed = alloc_anon_reg(ctx, int_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_w,
            dst_ty: int_ty,
            src_ty: half_ty,
            src: IrOperand::Reg(r0),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_w0,
            dst_ty: int_ty,
            src_ty: half_ty,
            src: IrOperand::Reg(r1),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: hi_w,
            ty: int_ty,
            lhs: IrOperand::Reg(hi_w0),
            rhs: IrOperand::ImmU64(half_bits),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst: packed,
            ty: int_ty,
            lhs: IrOperand::Reg(lo_w),
            rhs: IrOperand::Reg(hi_w),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst,
            ty: dst_ty,
            src: IrOperand::Reg(packed),
        },
    });
    Ok(())
}

mod integer;

fn try_lower_packed_cvt(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<Option<()>, CompileError> {
    let has = |m: &str| inst.modifiers.iter().any(|x| x == m);
    if has("pack") {
        return integer::pack(inst, pred, ctx, out).map(Some);
    }
    if has("f16x2")
        && (has("e4m3x2") || has("e5m2x2") || has("e2m1x2") || has("e3m2x2") || has("e2m3x2"))
        && inst.operands.len() >= 2
    {
        let op = if has("e5m2x2") {
            Fp8x2CvtOp::E5m2x2ToF16x2
        } else if has("e4m3x2") {
            Fp8x2CvtOp::E4m3x2ToF16x2
        } else if has("e2m1x2") {
            if has("relu") {
                Fp8x2CvtOp::E2m1x2ToF16x2Relu
            } else {
                Fp8x2CvtOp::E2m1x2ToF16x2
            }
        } else if has("e3m2x2") {
            Fp8x2CvtOp::E3m2x2ToF16x2
        } else {
            Fp8x2CvtOp::E2m3x2ToF16x2
        };
        let dst_name = expect_reg_operand(&inst.operands, 0, "cvt.f16x2.subbyte dst")?;
        let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
        let src_ty = if has("e2m1x2") { IrType::U8 } else { IrType::U16 };
        let src = lower_op_ctx(&inst.operands[1], pred, ctx, out, src_ty)?;
        out.push(IrInst {
            pred,
            op: IrOp::CvtFp8x2 {
                op,
                dst,
                a: src,
                b: None,
            },
        });
        return Ok(Some(()));
    }
    if has("bf16x2") && has("ue8m0x2") && inst.operands.len() >= 2 {
        let dst_name = expect_reg_operand(&inst.operands, 0, "cvt.bf16x2.ue8m0x2 dst")?;
        let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
        let src = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U16)?;
        out.push(IrInst {
            pred,
            op: IrOp::CvtFp8x2 {
                op: Fp8x2CvtOp::Ue8m0x2ToBf16x2,
                dst,
                a: src,
                b: None,
            },
        });
        return Ok(Some(()));
    }
    if (has("e4m3x2")
        || has("e5m2x2")
        || has("e2m1x2")
        || has("e3m2x2")
        || has("e2m3x2")
        || has("ue8m0x2"))
        && has("f32")
        && inst.operands.len() >= 3
    {
        let op = if has("e5m2x2") {
            Fp8x2CvtOp::F32x2ToE5m2x2
        } else if has("e4m3x2") {
            Fp8x2CvtOp::F32x2ToE4m3x2
        } else if has("e2m1x2") {
            Fp8x2CvtOp::F32x2ToE2m1x2
        } else if has("e3m2x2") {
            Fp8x2CvtOp::F32x2ToE3m2x2
        } else if has("e2m3x2") {
            Fp8x2CvtOp::F32x2ToE2m3x2
        } else {
            let rp = !has("rz");
            let sat = has("satfinite") || has("sat");
            match (rp, sat) {
                (true, true) => Fp8x2CvtOp::F32x2ToUe8m0x2RpSat,
                (true, false) => Fp8x2CvtOp::F32x2ToUe8m0x2Rp,
                (false, true) => Fp8x2CvtOp::F32x2ToUe8m0x2RzSat,
                (false, false) => Fp8x2CvtOp::F32x2ToUe8m0x2Rz,
            }
        };
        let default_dst_ty = if has("e2m1x2") { IrType::U8 } else { IrType::U16 };
        let dst_name = expect_reg_operand(&inst.operands, 0, "cvt.packed.f32 dst")?;
        let dst_ty = ctx
            .reg_map
            .get(dst_name)
            .and_then(|&id| ctx.reg_types.get(id as usize))
            .copied()
            .unwrap_or(default_dst_ty);
        let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);
        let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::F32)?;
        let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, IrType::F32)?;
        out.push(IrInst {
            pred,
            op: IrOp::CvtFp8x2 {
                op,
                dst,
                a,
                b: Some(b),
            },
        });
        return Ok(Some(()));
    }
    if (has("f16x2") || has("bf16x2")) && inst.operands.len() >= 3 {
        let elem_ty = if has("bf16x2") {
            IrType::Bf16
        } else {
            IrType::F16
        };
        lower_cvt_f16x2_from_f32x2(inst, elem_ty, pred, ctx, out)?;
        return Ok(Some(()));
    }
    Ok(None)
}

fn lower_cvt_f16x2_from_f32x2(
    inst: &PtxInstruction,
    elem_ty: IrType,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    // PTX ISA: `cvt.rn.{f16x2,bf16x2}.f32 d, a, b` places `a` (`operands[1]`) in `d[31:16]` and `b` (`operands[2]`) in `d[15:0]`.
    let dst_name = expect_reg_operand(&inst.operands, 0, "cvt.f16x2/bf16x2 dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let a_f32 = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::F32)?;
    let b_f32 = lower_op_ctx(&inst.operands[2], pred, ctx, out, IrType::F32)?;
    let sat = inst.modifiers.iter().any(|m| m == "sat" || m == "relu");

    let hi_f = alloc_anon_reg(ctx, IrType::F32);
    let lo_f = alloc_anon_reg(ctx, IrType::F32);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: hi_f,
            ty: IrType::F32,
            src: a_f32,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: lo_f,
            ty: IrType::F32,
            src: b_f32,
        },
    });
    if inst.modifiers.iter().any(|m| m == "sat") {
        emit_clamp_f32_unit(hi_f, pred, out);
        emit_clamp_f32_unit(lo_f, pred, out);
    } else if sat {
        for r in [hi_f, lo_f] {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Max,
                    dst: r,
                    ty: IrType::F32,
                    lhs: IrOperand::Reg(r),
                    rhs: IrOperand::ImmF64(0.0),
                },
            });
        }
    }

    let hi_h = alloc_anon_reg(ctx, elem_ty);
    let lo_h = alloc_anon_reg(ctx, elem_ty);
    let hi_u16 = alloc_anon_reg(ctx, IrType::U16);
    let lo_u16 = alloc_anon_reg(ctx, IrType::U16);
    let hi_u32 = alloc_anon_reg(ctx, IrType::U32);
    let lo_u32 = alloc_anon_reg(ctx, IrType::U32);
    let hi_sh = alloc_anon_reg(ctx, IrType::U32);
    let pack_start_pc = out.len() as u32;
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_h,
            dst_ty: elem_ty,
            src_ty: IrType::F32,
            src: IrOperand::Reg(hi_f),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_h,
            dst_ty: elem_ty,
            src_ty: IrType::F32,
            src: IrOperand::Reg(lo_f),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: hi_u16,
            ty: IrType::U16,
            src: IrOperand::Reg(hi_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: lo_u16,
            ty: IrType::U16,
            src: IrOperand::Reg(lo_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_u32,
            dst_ty: IrType::U32,
            src_ty: IrType::U16,
            src: IrOperand::Reg(hi_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_u32,
            dst_ty: IrType::U32,
            src_ty: IrType::U16,
            src: IrOperand::Reg(lo_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: hi_sh,
            ty: IrType::U32,
            lhs: IrOperand::Reg(hi_u32),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst,
            ty: IrType::U32,
            lhs: IrOperand::Reg(lo_u32),
            rhs: IrOperand::Reg(hi_sh),
        },
    });
    if elem_ty == IrType::Bf16 {
        let pack_end_pc = (out.len() as u32).saturating_sub(1);
        ctx.llvm_spans.push(LlvmSpan {
            start_pc: pack_start_pc,
            end_pc: pack_end_pc,
            op: LlvmCustomOp::CvtBf16x2FromF32 {
                dst,
                hi: IrOperand::Reg(hi_f),
                lo: IrOperand::Reg(lo_f),
            },
        });
    }
    Ok(())
}

fn lower_cvt_round_or_sat(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    round_int: Option<FloatRoundIntMode>,
    sat: bool,
    satfinite: bool,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let dst_name = expect_reg_operand(&inst.operands, 0, "cvt dst")?;
    let (dst_ty, src_ty) = infer_cvt_types(&inst.modifiers);
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);
    let src_op = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("cvt missing source operand".to_owned()))?;
    let src = lower_op_ctx(src_op, pred, ctx, out, src_ty)?;

    let start_pc = out.len() as u32;
    let mut cur_src = src.clone();
    let mut cur_ty = src_ty;

    if (sat || satfinite) && dst_ty.is_float_ty() {
        let f_tmp = alloc_anon_reg(ctx, IrType::F32);
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: f_tmp,
                dst_ty: IrType::F32,
                src_ty: cur_ty,
                src: cur_src,
            },
        });
        if satfinite {
            let (lo, hi) = match dst_ty {
                IrType::F16 => (-65504.0, 65504.0),
                IrType::Bf16 => (-3.389_531_3e38, 3.389_531_3e38),
                _ => (-f64::from(f32::MAX), f64::from(f32::MAX)),
            };
            emit_clamp_f32_range(f_tmp, lo, hi, pred, out);
        } else {
            emit_clamp_f32_unit(f_tmp, pred, out);
        }
        cur_src = IrOperand::Reg(f_tmp);
        cur_ty = IrType::F32;
    } else if sat && !dst_ty.is_float_ty() && !cur_ty.is_float_ty() {
        let (lo_lim, hi_lim): (Option<i64>, Option<u64>) = match dst_ty {
            IrType::I8 => (Some(-128), Some(127)),
            IrType::U8 => (Some(0), Some(255)),
            IrType::I16 => (Some(-32768), Some(32767)),
            IrType::U16 => (Some(0), Some(65535)),
            IrType::I32 => (Some(i64::from(i32::MIN)), Some(i32::MAX as u64)),
            IrType::U32 => (Some(0), Some(u64::from(u32::MAX))),
            _ => (None, None),
        };
        if let (Some(lo_v), Some(hi_v)) = (lo_lim, hi_lim) {
            let wide_ty = if cur_ty.is_signed_int_ty() {
                IrType::I64
            } else {
                IrType::U64
            };
            let w_reg = alloc_anon_reg(ctx, wide_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: w_reg,
                    dst_ty: wide_ty,
                    src_ty: cur_ty,
                    src: cur_src,
                },
            });
            if wide_ty == IrType::I64 {
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Max,
                        dst: w_reg,
                        ty: IrType::I64,
                        lhs: IrOperand::Reg(w_reg),
                        rhs: IrOperand::ImmI64(lo_v),
                    },
                });
                if hi_v <= i64::MAX as u64 {
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Min,
                            dst: w_reg,
                            ty: IrType::I64,
                            lhs: IrOperand::Reg(w_reg),
                            rhs: IrOperand::ImmI64(hi_v as i64),
                        },
                    });
                }
            } else {
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Min,
                        dst: w_reg,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(w_reg),
                        rhs: IrOperand::ImmU64(hi_v),
                    },
                });
            }
            cur_src = IrOperand::Reg(w_reg);
            cur_ty = wide_ty;
        }
    }

    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst,
            dst_ty,
            src_ty: cur_ty,
            src: cur_src,
        },
    });
    let end_pc = (out.len() - 1) as u32;

    ctx.llvm_spans.push(LlvmSpan {
        start_pc,
        end_pc,
        op: LlvmCustomOp::CvtRound {
            dst,
            dst_ty,
            src_ty,
            src,
            round_int,
            sat,
            satfinite,
        },
    });
    Ok(())
}

fn unpack_f16x2_lanes_f32(
    src: &IrOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> (u32, u32) {
    let raw32 = alloc_anon_reg(ctx, IrType::U32);
    let lo_u16 = alloc_anon_reg(ctx, IrType::U16);
    let hi_sh = alloc_anon_reg(ctx, IrType::U32);
    let hi_u16 = alloc_anon_reg(ctx, IrType::U16);
    let lo_h = alloc_anon_reg(ctx, IrType::F16);
    let hi_h = alloc_anon_reg(ctx, IrType::F16);
    let lo_f = alloc_anon_reg(ctx, IrType::F32);
    let hi_f = alloc_anon_reg(ctx, IrType::F32);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: raw32,
            ty: IrType::U32,
            src: src.clone(),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_u16,
            dst_ty: IrType::U16,
            src_ty: IrType::U32,
            src: IrOperand::Reg(raw32),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: hi_sh,
            ty: IrType::U32,
            lhs: IrOperand::Reg(raw32),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_u16,
            dst_ty: IrType::U16,
            src_ty: IrType::U32,
            src: IrOperand::Reg(hi_sh),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: lo_h,
            ty: IrType::F16,
            src: IrOperand::Reg(lo_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: hi_h,
            ty: IrType::F16,
            src: IrOperand::Reg(hi_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_f,
            dst_ty: IrType::F32,
            src_ty: IrType::F16,
            src: IrOperand::Reg(lo_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_f,
            dst_ty: IrType::F32,
            src_ty: IrType::F16,
            src: IrOperand::Reg(hi_h),
        },
    });
    (lo_f, hi_f)
}

fn lower_packed16x2_inst(
    inst: &PtxInstruction,
    is_bf16x2: bool,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let elem_ty = if is_bf16x2 { IrType::Bf16 } else { IrType::F16 };
    let sat = inst.modifiers.iter().any(|m| m == "sat");
    let relu = inst.modifiers.iter().any(|m| m == "relu");
    let dst_name = expect_reg_operand(&inst.operands, 0, "f16x2/bf16x2 dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U32)?;

    if matches!(inst.opcode.as_str(), "ex2" | "tanh") {
        let uop = if inst.opcode == "ex2" {
            UnaryMathOp::Ex2
        } else {
            UnaryMathOp::Tanh
        };
        let (alo, ahi) = if is_bf16x2 {
            unpack_bf16x2_lanes_f32(&a, pred, ctx, out)
        } else {
            unpack_f16x2_lanes_f32(&a, pred, ctx, out)
        };
        let rlo = alloc_anon_reg(ctx, IrType::F32);
        let rhi = alloc_anon_reg(ctx, IrType::F32);
        for (r_lane, a_lane) in [(rlo, alo), (rhi, ahi)] {
            out.push(IrInst {
                pred,
                op: IrOp::UnaryMath {
                    op: uop,
                    dst: r_lane,
                    ty: IrType::F32,
                    src: IrOperand::Reg(a_lane),
                },
            });
            if sat {
                emit_clamp_f32_unit(r_lane, pred, out);
            }
        }
        pack_f32_lanes_to_u32(dst, rlo, rhi, elem_ty, pred, ctx, out);
        return Ok(());
    }

    let fop = match inst.opcode.as_str() {
        "add" => F16x2Op::Add,
        "sub" => F16x2Op::Sub,
        "mul" => F16x2Op::Mul,
        "fma" | "mad" => F16x2Op::Fma,
        "neg" => F16x2Op::Neg,
        "abs" => F16x2Op::Abs,
        "min" => F16x2Op::Min,
        "max" => F16x2Op::Max,
        _ => unreachable!(),
    };
    let b = match fop {
        F16x2Op::Neg | F16x2Op::Abs => None,
        _ => Some(lower_op_ctx(
            inst.operands.get(2).ok_or_else(|| {
                CompileError::LoweringError("f16x2/bf16x2 op missing operand b".to_owned())
            })?,
            pred,
            ctx,
            out,
            IrType::U32,
        )?),
    };
    let c = if fop == F16x2Op::Fma {
        Some(lower_op_ctx(
            inst.operands.get(3).ok_or_else(|| {
                CompileError::LoweringError("fma.f16x2/bf16x2 missing operand c".to_owned())
            })?,
            pred,
            ctx,
            out,
            IrType::U32,
        )?)
    } else {
        None
    };

    let start_pc = out.len() as u32;
    let unpack = |op_ref: &IrOperand, ctx: &mut LowerCtx<'_>, out: &mut Vec<IrInst>| {
        if is_bf16x2 {
            unpack_bf16x2_lanes_f32(op_ref, pred, ctx, out)
        } else {
            unpack_f16x2_lanes_f32(op_ref, pred, ctx, out)
        }
    };
    let (alo, ahi) = unpack(&a, ctx, out);
    let b_lanes = b.as_ref().map(|bv| unpack(bv, ctx, out));
    let c_lanes = c.as_ref().map(|cv| unpack(cv, ctx, out));

    let rlo = alloc_anon_reg(ctx, IrType::F32);
    let rhi = alloc_anon_reg(ctx, IrType::F32);
    for (r_lane, a_lane, b_lane, c_lane) in [
        (
            rlo,
            alo,
            b_lanes.map(|p| p.0),
            c_lanes.map(|p| p.0),
        ),
        (
            rhi,
            ahi,
            b_lanes.map(|p| p.1),
            c_lanes.map(|p| p.1),
        ),
    ] {
        let op = match fop {
            F16x2Op::Neg => IrOp::Neg {
                dst: r_lane,
                ty: IrType::F32,
                src: IrOperand::Reg(a_lane),
            },
            F16x2Op::Abs => IrOp::Abs {
                dst: r_lane,
                ty: IrType::F32,
                src: IrOperand::Reg(a_lane),
            },
            F16x2Op::Add | F16x2Op::Sub | F16x2Op::Mul | F16x2Op::Min | F16x2Op::Max => {
                let bop = match fop {
                    F16x2Op::Add => BinOp::Add,
                    F16x2Op::Sub => BinOp::Sub,
                    F16x2Op::Mul => BinOp::Mul,
                    F16x2Op::Min => BinOp::Min,
                    F16x2Op::Max => BinOp::Max,
                    _ => unreachable!(),
                };
                IrOp::Bin {
                    op: bop,
                    dst: r_lane,
                    ty: IrType::F32,
                    lhs: IrOperand::Reg(a_lane),
                    rhs: IrOperand::Reg(b_lane.unwrap()),
                }
            }
            F16x2Op::Fma => IrOp::Mad {
                dst: r_lane,
                ty: IrType::F32,
                a: IrOperand::Reg(a_lane),
                b: IrOperand::Reg(b_lane.unwrap()),
                c: IrOperand::Reg(c_lane.unwrap()),
            },
        };
        out.push(IrInst { pred, op });
        if sat {
            emit_clamp_f32_unit(r_lane, pred, out);
        } else if relu {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Max,
                    dst: r_lane,
                    ty: IrType::F32,
                    lhs: IrOperand::Reg(r_lane),
                    rhs: IrOperand::ImmF64(0.0),
                },
            });
        }
    }

    pack_f32_lanes_to_u32(dst, rlo, rhi, elem_ty, pred, ctx, out);
    let end_pc = (out.len() - 1) as u32;

    if !is_bf16x2 && !relu && pred.is_none() {
        ctx.llvm_spans.push(LlvmSpan {
            start_pc,
            end_pc,
            op: LlvmCustomOp::F16x2 {
                op: fop,
                sat,
                dst,
                a,
                b,
                c,
            },
        });
    }
    Ok(())
}

fn pack_f32_lanes_to_u32(
    dst: u32,
    rlo: u32,
    rhi: u32,
    elem_ty: IrType,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    let olo_h = alloc_anon_reg(ctx, elem_ty);
    let ohi_h = alloc_anon_reg(ctx, elem_ty);
    let olo_u16 = alloc_anon_reg(ctx, IrType::U16);
    let ohi_u16 = alloc_anon_reg(ctx, IrType::U16);
    let olo_u32 = alloc_anon_reg(ctx, IrType::U32);
    let ohi_u32 = alloc_anon_reg(ctx, IrType::U32);
    let ohi_sh = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: olo_h,
            dst_ty: elem_ty,
            src_ty: IrType::F32,
            src: IrOperand::Reg(rlo),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: ohi_h,
            dst_ty: elem_ty,
            src_ty: IrType::F32,
            src: IrOperand::Reg(rhi),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: olo_u16,
            ty: IrType::U16,
            src: IrOperand::Reg(olo_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: ohi_u16,
            ty: IrType::U16,
            src: IrOperand::Reg(ohi_h),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: olo_u32,
            dst_ty: IrType::U32,
            src_ty: IrType::U16,
            src: IrOperand::Reg(olo_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: ohi_u32,
            dst_ty: IrType::U32,
            src_ty: IrType::U16,
            src: IrOperand::Reg(ohi_u16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: ohi_sh,
            ty: IrType::U32,
            lhs: IrOperand::Reg(ohi_u32),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst,
            ty: IrType::U32,
            lhs: IrOperand::Reg(olo_u32),
            rhs: IrOperand::Reg(ohi_sh),
        },
    });
}

fn lower_lop3(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let dst_name = match inst.operands.first() {
        Some(PtxOperand::Reg(r)) => r.as_str(),
        Some(PtxOperand::Tuple(items)) => match items.first() {
            Some(PtxOperand::Reg(r)) => r.as_str(),
            _ => {
                return Err(CompileError::LoweringError(
                    "lop3 tuple dst missing register".to_owned(),
                ))
            }
        },
        _ => {
            return Err(CompileError::LoweringError(
                "lop3 missing dst register".to_owned(),
            ))
        }
    };
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let a = lower_op_ctx(
        inst.operands
            .get(1)
            .ok_or_else(|| CompileError::LoweringError("lop3 missing a".to_owned()))?,
        pred,
        ctx,
        out,
        IrType::U32,
    )?;
    let b = lower_op_ctx(
        inst.operands
            .get(2)
            .ok_or_else(|| CompileError::LoweringError("lop3 missing b".to_owned()))?,
        pred,
        ctx,
        out,
        IrType::U32,
    )?;
    let c = lower_op_ctx(
        inst.operands
            .get(3)
            .ok_or_else(|| CompileError::LoweringError("lop3 missing c".to_owned()))?,
        pred,
        ctx,
        out,
        IrType::U32,
    )?;
    let imm = match inst.operands.get(4) {
        Some(PtxOperand::ImmInt(v)) => *v as u8,
        _ => {
            return Err(CompileError::LoweringError(
                "lop3 requires immediate 8-bit truth table".to_owned(),
            ))
        }
    };

    match imm {
        0x00 => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: IrOperand::ImmU64(0),
                },
            });
            return Ok(());
        }
        0xFF => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: IrOperand::ImmI64(-1),
                },
            });
            return Ok(());
        }
        0xF0 => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: a,
                },
            });
            return Ok(());
        }
        0xCC => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: b,
                },
            });
            return Ok(());
        }
        0xAA => {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: c,
                },
            });
            return Ok(());
        }
        0x80 | 0xFE | 0x96 => {
            let bop = match imm {
                0x80 => BinOp::And,
                0xFE => BinOp::Or,
                _ => BinOp::Xor,
            };
            let t = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst: t,
                    ty: IrType::U32,
                    lhs: a,
                    rhs: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(t),
                    rhs: c,
                },
            });
            return Ok(());
        }
        _ => {}
    }

    let ra = alloc_anon_reg(ctx, IrType::U32);
    let rb = alloc_anon_reg(ctx, IrType::U32);
    let rc = alloc_anon_reg(ctx, IrType::U32);
    let na = alloc_anon_reg(ctx, IrType::U32);
    let nb = alloc_anon_reg(ctx, IrType::U32);
    let nc = alloc_anon_reg(ctx, IrType::U32);
    for (r, s) in [(ra, a), (rb, b), (rc, c)] {
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst: r,
                ty: IrType::U32,
                src: s,
            },
        });
    }
    for (nr, r) in [(na, ra), (nb, rb), (nc, rc)] {
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Xor,
                dst: nr,
                ty: IrType::U32,
                lhs: IrOperand::Reg(r),
                rhs: IrOperand::ImmI64(-1),
            },
        });
    }

    let mut acc: Option<u32> = None;
    for k in 0..8u8 {
        if ((imm >> k) & 1) == 0 {
            continue;
        }
        let ka = if (k & 4) != 0 { ra } else { na };
        let kb = if (k & 2) != 0 { rb } else { nb };
        let kc = if (k & 1) != 0 { rc } else { nc };
        let ab = alloc_anon_reg(ctx, IrType::U32);
        let term = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: ab,
                ty: IrType::U32,
                lhs: IrOperand::Reg(ka),
                rhs: IrOperand::Reg(kb),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: term,
                ty: IrType::U32,
                lhs: IrOperand::Reg(ab),
                rhs: IrOperand::Reg(kc),
            },
        });
        acc = Some(match acc {
            None => term,
            Some(prev) => {
                let comb = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: comb,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(prev),
                        rhs: IrOperand::Reg(term),
                    },
                });
                comb
            }
        });
    }

    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst,
            ty: IrType::U32,
            src: acc.map_or(IrOperand::ImmU64(0), IrOperand::Reg),
        },
    });
    Ok(())
}

fn emit_swar_popc32(
    src_reg: u32,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> u32 {
    let sh1 = alloc_anon_reg(ctx, IrType::U32);
    let m1 = alloc_anon_reg(ctx, IrType::U32);
    let v1 = alloc_anon_reg(ctx, IrType::U32);
    let a2 = alloc_anon_reg(ctx, IrType::U32);
    let sh2 = alloc_anon_reg(ctx, IrType::U32);
    let b2 = alloc_anon_reg(ctx, IrType::U32);
    let v2 = alloc_anon_reg(ctx, IrType::U32);
    let sh4 = alloc_anon_reg(ctx, IrType::U32);
    let s4 = alloc_anon_reg(ctx, IrType::U32);
    let m4 = alloc_anon_reg(ctx, IrType::U32);
    let prod = alloc_anon_reg(ctx, IrType::U32);
    let cnt = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: sh1,
            ty: IrType::U32,
            lhs: IrOperand::Reg(src_reg),
            rhs: IrOperand::ImmU64(1),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: m1,
            ty: IrType::U32,
            lhs: IrOperand::Reg(sh1),
            rhs: IrOperand::ImmU64(0x5555_5555),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Sub,
            dst: v1,
            ty: IrType::U32,
            lhs: IrOperand::Reg(src_reg),
            rhs: IrOperand::Reg(m1),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: a2,
            ty: IrType::U32,
            lhs: IrOperand::Reg(v1),
            rhs: IrOperand::ImmU64(0x3333_3333),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: sh2,
            ty: IrType::U32,
            lhs: IrOperand::Reg(v1),
            rhs: IrOperand::ImmU64(2),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: b2,
            ty: IrType::U32,
            lhs: IrOperand::Reg(sh2),
            rhs: IrOperand::ImmU64(0x3333_3333),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst: v2,
            ty: IrType::U32,
            lhs: IrOperand::Reg(a2),
            rhs: IrOperand::Reg(b2),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: sh4,
            ty: IrType::U32,
            lhs: IrOperand::Reg(v2),
            rhs: IrOperand::ImmU64(4),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst: s4,
            ty: IrType::U32,
            lhs: IrOperand::Reg(v2),
            rhs: IrOperand::Reg(sh4),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: m4,
            ty: IrType::U32,
            lhs: IrOperand::Reg(s4),
            rhs: IrOperand::ImmU64(0x0F0F_0F0F),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Mul,
            dst: prod,
            ty: IrType::U32,
            lhs: IrOperand::Reg(m4),
            rhs: IrOperand::ImmU64(0x0101_0101),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: cnt,
            ty: IrType::U32,
            lhs: IrOperand::Reg(prod),
            rhs: IrOperand::ImmU64(24),
        },
    });
    cnt
}

fn emit_swar_brev32(
    src_reg: u32,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> u32 {
    let mut cur = src_reg;
    for (shift, mask) in [
        (1u64, 0x5555_5555u64),
        (2, 0x3333_3333),
        (4, 0x0F0F_0F0F),
        (8, 0x00FF_00FF),
    ] {
        let shr = alloc_anon_reg(ctx, IrType::U32);
        let lo = alloc_anon_reg(ctx, IrType::U32);
        let ml = alloc_anon_reg(ctx, IrType::U32);
        let shl = alloc_anon_reg(ctx, IrType::U32);
        let nxt = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shr,
                dst: shr,
                ty: IrType::U32,
                lhs: IrOperand::Reg(cur),
                rhs: IrOperand::ImmU64(shift),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: lo,
                ty: IrType::U32,
                lhs: IrOperand::Reg(shr),
                rhs: IrOperand::ImmU64(mask),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: ml,
                ty: IrType::U32,
                lhs: IrOperand::Reg(cur),
                rhs: IrOperand::ImmU64(mask),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shl,
                dst: shl,
                ty: IrType::U32,
                lhs: IrOperand::Reg(ml),
                rhs: IrOperand::ImmU64(shift),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Or,
                dst: nxt,
                ty: IrType::U32,
                lhs: IrOperand::Reg(lo),
                rhs: IrOperand::Reg(shl),
            },
        });
        cur = nxt;
    }
    let shr16 = alloc_anon_reg(ctx, IrType::U32);
    let shl16 = alloc_anon_reg(ctx, IrType::U32);
    let res = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shr,
            dst: shr16,
            ty: IrType::U32,
            lhs: IrOperand::Reg(cur),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: shl16,
            ty: IrType::U32,
            lhs: IrOperand::Reg(cur),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst: res,
            ty: IrType::U32,
            lhs: IrOperand::Reg(shr16),
            rhs: IrOperand::Reg(shl16),
        },
    });
    res
}

fn lower_elect_sync(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let resolve_opt_dest = |op: Option<&PtxOperand>, ty: IrType, ctx: &mut LowerCtx<'_>| {
        match op {
            Some(PtxOperand::Reg(r)) => Some(resolve_reg(ctx.reg_map, ctx.reg_types, r, ty)),
            Some(PtxOperand::Ident(s)) if s == "_" => None,
            _ => None,
        }
    };
    let (d_reg, p_reg) = match inst.operands.first() {
        Some(PtxOperand::Tuple(v)) if v.len() == 2 => (
            resolve_opt_dest(v.first(), IrType::U32, ctx),
            resolve_opt_dest(v.get(1), IrType::Pred, ctx),
        ),
        Some(op) => (resolve_opt_dest(Some(op), IrType::U32, ctx), None),
        None => {
            return Err(CompileError::LoweringError(
                "elect.sync missing destination operand".to_owned(),
            ))
        }
    };
    let mask_op = match inst.operands.get(1) {
        Some(op) => lower_op_ctx(op, pred, ctx, out, IrType::U32)?,
        None => IrOperand::ImmU64(0xFFFF_FFFF),
    };
    let true_p = alloc_anon_reg(ctx, IrType::Pred);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: true_p,
            ty: IrType::Pred,
            src: IrOperand::ImmU64(1),
        },
    });
    let ballot = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::WarpVote {
            mode: VoteMode::Ballot,
            dst: ballot,
            pred: true_p,
            negated: false,
        },
    });
    let masked = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: masked,
            ty: IrType::U32,
            lhs: IrOperand::Reg(ballot),
            rhs: mask_op,
        },
    });
    let elect_start_pc = out.len() as u32;
    let elect_saved_spans = ctx.llvm_spans.len();
    let rev = alloc_anon_reg(ctx, IrType::U32);
    lower_bit_intrinsic_core("brev", false, rev, IrOperand::Reg(masked), pred, ctx, out);
    let leader = d_reg.unwrap_or_else(|| alloc_anon_reg(ctx, IrType::U32));
    lower_bit_intrinsic_core("clz", false, leader, IrOperand::Reg(rev), pred, ctx, out);
    let elect_end_pc = (out.len() - 1) as u32;
    ctx.llvm_spans.truncate(elect_saved_spans);
    ctx.llvm_spans.push(LlvmSpan {
        start_pc: elect_start_pc,
        end_pc: elect_end_pc,
        op: LlvmCustomOp::Cttz {
            dst: leader,
            src: IrOperand::Reg(masked),
            is_64: false,
        },
    });
    if let Some(p_dst) = p_reg {
        let ptx_lane = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: ptx_lane,
                ty: IrType::U32,
                lhs: IrOperand::Special(SpecialReg::LaneId),
                rhs: IrOperand::ImmU64(31),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp: CmpOp::Eq,
                dst: p_dst,
                ty: IrType::U32,
                lhs: IrOperand::Reg(ptx_lane),
                rhs: IrOperand::Reg(leader),
            },
        });
    }
    Ok(())
}

fn lower_match_sync(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let is_all = inst.modifiers.iter().any(|m| m == "all");
    let is_64 = inst
        .modifiers
        .iter()
        .any(|m| matches!(m.as_str(), "b64" | "u64" | "s64"));
    let val_ty = if is_64 { IrType::U64 } else { IrType::U32 };

    let (d_reg, p_reg) = match inst.operands.first() {
        Some(PtxOperand::Reg(r)) if r != "_" => (
            Some(resolve_reg(ctx.reg_map, ctx.reg_types, r, IrType::U32)),
            None,
        ),
        Some(PtxOperand::Reg(_)) | Some(PtxOperand::Ident(_)) => (None, None),
        Some(PtxOperand::Tuple(items)) => {
            let d = match items.first() {
                Some(PtxOperand::Reg(r)) if r != "_" => {
                    Some(resolve_reg(ctx.reg_map, ctx.reg_types, r, IrType::U32))
                }
                _ => None,
            };
            let p = match items.get(1) {
                Some(PtxOperand::Reg(r)) if r != "_" => {
                    Some(resolve_reg(ctx.reg_map, ctx.reg_types, r, IrType::Pred))
                }
                _ => None,
            };
            (d, p)
        }
        _ => {
            return Err(CompileError::LoweringError(
                "match missing destination operand".to_owned(),
            ))
        }
    };

    let val_raw = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("match missing value operand".to_owned()))?;
    let mask_raw = inst
        .operands
        .get(2)
        .ok_or_else(|| CompileError::LoweringError("match missing membermask operand".to_owned()))?;

    ctx.inline_counter += 1;
    let id = ctx.inline_counter;
    let skip_lbl = format!("__amda_match_{id}_skip");
    let loop_lbl = format!("__amda_match_{id}_loop");

    if let Some(pg) = pred {
        out.push(IrInst {
            pred: Some(IrPredGuard {
                reg: pg.reg,
                negated: !pg.negated,
            }),
            op: IrOp::Branch(skip_lbl.clone()),
        });
    }

    let val_op = lower_op_ctx(val_raw, None, ctx, out, val_ty)?;
    let mask_op = lower_op_ctx(mask_raw, None, ctx, out, IrType::U32)?;

    let (val_lo, val_hi) = if is_64 {
        let lo = alloc_anon_reg(ctx, IrType::U32);
        let hi64 = alloc_anon_reg(ctx, IrType::U64);
        let hi = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::Cvt {
                dst: lo,
                dst_ty: IrType::U32,
                src_ty: IrType::U64,
                src: val_op.clone(),
            },
        });
        out.push(IrInst {
            pred: None,
            op: IrOp::Bin {
                op: BinOp::Shr,
                dst: hi64,
                ty: IrType::U64,
                lhs: val_op,
                rhs: IrOperand::ImmU64(32),
            },
        });
        out.push(IrInst {
            pred: None,
            op: IrOp::Cvt {
                dst: hi,
                dst_ty: IrType::U32,
                src_ty: IrType::U64,
                src: IrOperand::Reg(hi64),
            },
        });
        (lo, Some(hi))
    } else {
        let lo = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::Mov {
                dst: lo,
                ty: IrType::U32,
                src: val_op,
            },
        });
        (lo, None)
    };

    let t_pred = alloc_anon_reg(ctx, IrType::Pred);
    out.push(IrInst {
        pred: None,
        op: IrOp::Mov {
            dst: t_pred,
            ty: IrType::Pred,
            src: IrOperand::ImmU64(1),
        },
    });
    let active = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred: None,
        op: IrOp::WarpVote {
            mode: VoteMode::Ballot,
            dst: active,
            pred: t_pred,
            negated: false,
        },
    });
    let part = alloc_anon_reg(ctx, IrType::U32);
    out.push(IrInst {
        pred: None,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: part,
            ty: IrType::U32,
            lhs: IrOperand::Reg(active),
            rhs: mask_op,
        },
    });

    if let Some(d) = d_reg {
        out.push(IrInst {
            pred: None,
            op: IrOp::Mov {
                dst: d,
                ty: IrType::U32,
                src: IrOperand::ImmU64(0),
            },
        });
    }
    if let Some(p) = p_reg {
        out.push(IrInst {
            pred: None,
            op: IrOp::Mov {
                dst: p,
                ty: IrType::Pred,
                src: IrOperand::ImmU64(0),
            },
        });
    }

    let has_part = alloc_anon_reg(ctx, IrType::Pred);
    out.push(IrInst {
        pred: None,
        op: IrOp::Setp {
            cmp: CmpOp::Eq,
            dst: has_part,
            ty: IrType::U32,
            lhs: IrOperand::Reg(part),
            rhs: IrOperand::ImmU64(0),
        },
    });
    out.push(IrInst {
        pred: Some(IrPredGuard {
            reg: has_part,
            negated: false,
        }),
        op: IrOp::Branch(skip_lbl.clone()),
    });

    let emit_leader_eq =
        |ctx: &mut LowerCtx<'_>, out: &mut Vec<IrInst>, mask_reg: u32| -> u32 {
            let rev = alloc_anon_reg(ctx, IrType::U32);
            lower_bit_intrinsic_core("brev", false, rev, IrOperand::Reg(mask_reg), None, ctx, out);
            let leader = alloc_anon_reg(ctx, IrType::U32);
            lower_bit_intrinsic_core("clz", false, leader, IrOperand::Reg(rev), None, ctx, out);

            let l_lo = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred: None,
                op: IrOp::WarpShuffle {
                    dst: l_lo,
                    mode: ShuffleMode::Idx,
                    src: IrOperand::Reg(val_lo),
                    lane_delta: IrOperand::Reg(leader),
                    width: 32,
                },
            });
            let eq_lo = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred: None,
                op: IrOp::Setp {
                    cmp: CmpOp::Eq,
                    dst: eq_lo,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(val_lo),
                    rhs: IrOperand::Reg(l_lo),
                },
            });
            if let Some(vh) = val_hi {
                let l_hi = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred: None,
                    op: IrOp::WarpShuffle {
                        dst: l_hi,
                        mode: ShuffleMode::Idx,
                        src: IrOperand::Reg(vh),
                        lane_delta: IrOperand::Reg(leader),
                        width: 32,
                    },
                });
                let eq_hi = alloc_anon_reg(ctx, IrType::Pred);
                out.push(IrInst {
                    pred: None,
                    op: IrOp::Setp {
                        cmp: CmpOp::Eq,
                        dst: eq_hi,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(vh),
                        rhs: IrOperand::Reg(l_hi),
                    },
                });
                let both = alloc_anon_reg(ctx, IrType::Pred);
                out.push(IrInst {
                    pred: None,
                    op: IrOp::Bin {
                        op: BinOp::And,
                        dst: both,
                        ty: IrType::Pred,
                        lhs: IrOperand::Reg(eq_lo),
                        rhs: IrOperand::Reg(eq_hi),
                    },
                });
                both
            } else {
                eq_lo
            }
        };

    if is_all {
        let same = emit_leader_eq(ctx, out, part);
        let match_raw = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::WarpVote {
                mode: VoteMode::Ballot,
                dst: match_raw,
                pred: same,
                negated: false,
            },
        });
        let match_masked = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: match_masked,
                ty: IrType::U32,
                lhs: IrOperand::Reg(match_raw),
                rhs: IrOperand::Reg(part),
            },
        });
        let all_ok = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred: None,
            op: IrOp::Setp {
                cmp: CmpOp::Eq,
                dst: all_ok,
                ty: IrType::U32,
                lhs: IrOperand::Reg(match_masked),
                rhs: IrOperand::Reg(part),
            },
        });
        if let Some(d) = d_reg {
            out.push(IrInst {
                pred: None,
                op: IrOp::Selp {
                    dst: d,
                    ty: IrType::U32,
                    a: IrOperand::Reg(part),
                    b: IrOperand::ImmU64(0),
                    pred: all_ok,
                },
            });
        }
        if let Some(p) = p_reg {
            out.push(IrInst {
                pred: None,
                op: IrOp::Mov {
                    dst: p,
                    ty: IrType::Pred,
                    src: IrOperand::Reg(all_ok),
                },
            });
        }
    } else {
        let ptx_lane = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: ptx_lane,
                ty: IrType::U32,
                lhs: IrOperand::Special(SpecialReg::LaneId),
                rhs: IrOperand::ImmU64(31),
            },
        });
        let lane_bit = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::Bin {
                op: BinOp::Shl,
                dst: lane_bit,
                ty: IrType::U32,
                lhs: IrOperand::ImmU64(1),
                rhs: IrOperand::Reg(ptx_lane),
            },
        });
        let rem = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::Mov {
                dst: rem,
                ty: IrType::U32,
                src: IrOperand::Reg(part),
            },
        });
        let result = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::Mov {
                dst: result,
                ty: IrType::U32,
                src: IrOperand::ImmU64(0),
            },
        });

        out.push(IrInst {
            pred: None,
            op: IrOp::Label(loop_lbl.clone()),
        });
        let same = emit_leader_eq(ctx, out, rem);
        let group_raw = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::WarpVote {
                mode: VoteMode::Ballot,
                dst: group_raw,
                pred: same,
                negated: false,
            },
        });
        let group = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: group,
                ty: IrType::U32,
                lhs: IrOperand::Reg(group_raw),
                rhs: IrOperand::Reg(rem),
            },
        });
        let in_group_bits = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred: None,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: in_group_bits,
                ty: IrType::U32,
                lhs: IrOperand::Reg(group),
                rhs: IrOperand::Reg(lane_bit),
            },
        });
        let in_group = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred: None,
            op: IrOp::Setp {
                cmp: CmpOp::Ne,
                dst: in_group,
                ty: IrType::U32,
                lhs: IrOperand::Reg(in_group_bits),
                rhs: IrOperand::ImmU64(0),
            },
        });
        out.push(IrInst {
            pred: None,
            op: IrOp::Selp {
                dst: result,
                ty: IrType::U32,
                a: IrOperand::Reg(group),
                b: IrOperand::Reg(result),
                pred: in_group,
            },
        });
        out.push(IrInst {
            pred: None,
            op: IrOp::Bin {
                op: BinOp::Xor,
                dst: rem,
                ty: IrType::U32,
                lhs: IrOperand::Reg(rem),
                rhs: IrOperand::Reg(group),
            },
        });
        let cont = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred: None,
            op: IrOp::Setp {
                cmp: CmpOp::Ne,
                dst: cont,
                ty: IrType::U32,
                lhs: IrOperand::Reg(rem),
                rhs: IrOperand::ImmU64(0),
            },
        });
        out.push(IrInst {
            pred: Some(IrPredGuard {
                reg: cont,
                negated: false,
            }),
            op: IrOp::Branch(loop_lbl),
        });
        if let Some(d) = d_reg {
            out.push(IrInst {
                pred: None,
                op: IrOp::Mov {
                    dst: d,
                    ty: IrType::U32,
                    src: IrOperand::Reg(result),
                },
            });
        }
    }

    out.push(IrInst {
        pred: None,
        op: IrOp::Label(skip_lbl),
    });
    Ok(())
}

fn lower_testp(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let dst_name = expect_reg_operand(&inst.operands, 0, "testp dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::Pred);
    let src_raw = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("testp missing source operand".to_owned()))?;

    let is_f64 = inst.modifiers.iter().any(|m| m == "f64");
    let (flt_ty, int_ty, sign_mask, exp_mask, min_norm, norm_span, sub_span) = if is_f64 {
        (
            IrType::F64,
            IrType::U64,
            0x7FFF_FFFF_FFFF_FFFFu64,
            0x7FF0_0000_0000_0000u64,
            0x0010_0000_0000_0000u64,
            0x7FE0_0000_0000_0000u64,
            0x000F_FFFF_FFFF_FFFFu64,
        )
    } else {
        (
            IrType::F32,
            IrType::U32,
            0x7FFF_FFFFu64,
            0x7F80_0000u64,
            0x0080_0000u64,
            0x7F00_0000u64,
            0x007F_FFFFu64,
        )
    };

    let src = lower_op_ctx(src_raw, pred, ctx, out, flt_ty)?;
    let bits = alloc_anon_reg(ctx, int_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: bits,
            ty: flt_ty,
            src,
        },
    });
    let abs_bits = alloc_anon_reg(ctx, int_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: abs_bits,
            ty: int_ty,
            lhs: IrOperand::Reg(bits),
            rhs: IrOperand::ImmU64(sign_mask),
        },
    });

    let test_op = inst
        .modifiers
        .iter()
        .find_map(|m| match m.as_str() {
            "finite" | "infinite" | "number" | "notanumber" | "normal" | "subnormal" => {
                Some(m.as_str())
            }
            _ => None,
        })
        .ok_or_else(|| {
            CompileError::LoweringError(format!(
                "unsupported testp predicate modifier: {}",
                inst.modifiers.join(".")
            ))
        })?;

    let (lhs, cmp, rhs) = match test_op {
        "finite" => (IrOperand::Reg(abs_bits), CmpOp::Lt, exp_mask),
        "infinite" => (IrOperand::Reg(abs_bits), CmpOp::Eq, exp_mask),
        "number" => (IrOperand::Reg(abs_bits), CmpOp::Le, exp_mask),
        "notanumber" => (IrOperand::Reg(abs_bits), CmpOp::Gt, exp_mask),
        "normal" => {
            let shifted = alloc_anon_reg(ctx, int_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst: shifted,
                    ty: int_ty,
                    lhs: IrOperand::Reg(abs_bits),
                    rhs: IrOperand::ImmU64(min_norm),
                },
            });
            (IrOperand::Reg(shifted), CmpOp::Lt, norm_span)
        }
        "subnormal" => {
            let shifted = alloc_anon_reg(ctx, int_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst: shifted,
                    ty: int_ty,
                    lhs: IrOperand::Reg(abs_bits),
                    rhs: IrOperand::ImmU64(1),
                },
            });
            (IrOperand::Reg(shifted), CmpOp::Lt, sub_span)
        }
        _ => unreachable!(),
    };

    out.push(IrInst {
        pred,
        op: IrOp::Setp {
            cmp,
            dst,
            ty: int_ty,
            lhs,
            rhs: IrOperand::ImmU64(rhs),
        },
    });
    Ok(())
}

fn lower_bit_intrinsic(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let is_64 = inst_ty.byte_size() == 8;
    // PTX ISA: `clz.b64` and `popc.b64` write a `.u32` destination, while `brev.b64` writes `.b64`.
    let dst_default_ty = if inst.opcode == "brev" && is_64 {
        IrType::U64
    } else {
        IrType::U32
    };
    let src_ty = if is_64 { IrType::U64 } else { IrType::U32 };
    let dst_name = expect_reg_operand(&inst.operands, 0, "bit intrinsic dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_default_ty);
    let src_op = inst.operands.get(1).ok_or_else(|| {
        CompileError::LoweringError(format!("{} missing src", inst.opcode))
    })?;
    let src = lower_op_ctx(src_op, pred, ctx, out, src_ty)?;
    lower_bit_intrinsic_core(inst.opcode.as_str(), is_64, dst, src, pred, ctx, out);
    Ok(())
}

fn lower_bfind(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let is_64 = inst_ty.byte_size() == 8;
    let is_signed = matches!(inst_ty, IrType::I32 | IrType::I64);
    let is_shiftamt = inst.modifiers.iter().any(|m| m == "shiftamt");
    let src_ty = if is_signed {
        if is_64 {
            IrType::I64
        } else {
            IrType::I32
        }
    } else if is_64 {
        IrType::U64
    } else {
        IrType::U32
    };
    let u_ty = if is_64 { IrType::U64 } else { IrType::U32 };

    let dst_name = expect_reg_operand(&inst.operands, 0, "bfind dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let src_op = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("bfind missing src".to_owned()))?;
    let src = lower_op_ctx(src_op, pred, ctx, out, src_ty)?;

    let eff_reg = if is_signed {
        let sign_mask = alloc_anon_reg(ctx, src_ty);
        let eff = alloc_anon_reg(ctx, u_ty);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shr,
                dst: sign_mask,
                ty: src_ty,
                lhs: src.clone(),
                rhs: IrOperand::ImmU64(if is_64 { 63 } else { 31 }),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Xor,
                dst: eff,
                ty: u_ty,
                lhs: src,
                rhs: IrOperand::Reg(sign_mask),
            },
        });
        eff
    } else {
        let eff = alloc_anon_reg(ctx, u_ty);
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst: eff,
                ty: u_ty,
                src,
            },
        });
        eff
    };

    let clz_reg = alloc_anon_reg(ctx, IrType::U32);
    lower_bit_intrinsic_core(
        "clz",
        is_64,
        clz_reg,
        IrOperand::Reg(eff_reg),
        pred,
        ctx,
        out,
    );

    let is_zero = alloc_anon_reg(ctx, IrType::Pred);
    out.push(IrInst {
        pred,
        op: IrOp::Setp {
            cmp: CmpOp::Eq,
            dst: is_zero,
            ty: u_ty,
            lhs: IrOperand::Reg(eff_reg),
            rhs: IrOperand::ImmU64(0),
        },
    });

    let val_op = if is_shiftamt {
        IrOperand::Reg(clz_reg)
    } else {
        let pos = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Sub,
                dst: pos,
                ty: IrType::U32,
                lhs: IrOperand::ImmU64(if is_64 { 63 } else { 31 }),
                rhs: IrOperand::Reg(clz_reg),
            },
        });
        IrOperand::Reg(pos)
    };

    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst,
            ty: IrType::U32,
            a: IrOperand::ImmU64(0xFFFF_FFFF),
            b: val_op,
            pred: is_zero,
        },
    });
    Ok(())
}

fn lower_bit_intrinsic_core(
    opcode: &str,
    is_64: bool,
    dst: u32,
    src: IrOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    let src_ty = if is_64 { IrType::U64 } else { IrType::U32 };
    let start_pc = out.len() as u32;
    let in_reg = alloc_anon_reg(ctx, src_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: in_reg,
            ty: src_ty,
            src: src.clone(),
        },
    });

    match (opcode, is_64) {
        ("popc", false) => {
            let cnt = emit_swar_popc32(in_reg, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: IrOperand::Reg(cnt),
                },
            });
        }
        ("popc", true) => {
            let lo = alloc_anon_reg(ctx, IrType::U32);
            let hi64 = alloc_anon_reg(ctx, IrType::U64);
            let hi = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: lo,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(in_reg),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: hi64,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(in_reg),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: hi,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(hi64),
                },
            });
            let c_lo = emit_swar_popc32(lo, pred, ctx, out);
            let c_hi = emit_swar_popc32(hi, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(c_lo),
                    rhs: IrOperand::Reg(c_hi),
                },
            });
        }
        ("clz", false) => {
            let mut smeared = in_reg;
            for sh in [1u64, 2, 4, 8, 16] {
                let s = alloc_anon_reg(ctx, IrType::U32);
                let o = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Shr,
                        dst: s,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(smeared),
                        rhs: IrOperand::ImmU64(sh),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: o,
                        ty: IrType::U32,
                        lhs: IrOperand::Reg(smeared),
                        rhs: IrOperand::Reg(s),
                    },
                });
                smeared = o;
            }
            let ones = emit_swar_popc32(smeared, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst,
                    ty: IrType::U32,
                    lhs: IrOperand::ImmU64(32),
                    rhs: IrOperand::Reg(ones),
                },
            });
        }
        ("clz", true) => {
            let mut smeared = in_reg;
            for sh in [1u64, 2, 4, 8, 16, 32] {
                let s = alloc_anon_reg(ctx, IrType::U64);
                let o = alloc_anon_reg(ctx, IrType::U64);
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Shr,
                        dst: s,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(smeared),
                        rhs: IrOperand::ImmU64(sh),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: o,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(smeared),
                        rhs: IrOperand::Reg(s),
                    },
                });
                smeared = o;
            }
            let lo = alloc_anon_reg(ctx, IrType::U32);
            let hi64 = alloc_anon_reg(ctx, IrType::U64);
            let hi = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: lo,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(smeared),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: hi64,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(smeared),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: hi,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(hi64),
                },
            });
            let c_lo = emit_swar_popc32(lo, pred, ctx, out);
            let c_hi = emit_swar_popc32(hi, pred, ctx, out);
            let ones = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: ones,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(c_lo),
                    rhs: IrOperand::Reg(c_hi),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst,
                    ty: IrType::U32,
                    lhs: IrOperand::ImmU64(64),
                    rhs: IrOperand::Reg(ones),
                },
            });
        }
        ("brev", false) => {
            let rev = emit_swar_brev32(in_reg, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: IrType::U32,
                    src: IrOperand::Reg(rev),
                },
            });
        }
        ("brev", true) => {
            let lo = alloc_anon_reg(ctx, IrType::U32);
            let hi64 = alloc_anon_reg(ctx, IrType::U64);
            let hi = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: lo,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(in_reg),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: hi64,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(in_reg),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: hi,
                    dst_ty: IrType::U32,
                    src_ty: IrType::U64,
                    src: IrOperand::Reg(hi64),
                },
            });
            let r_lo = emit_swar_brev32(lo, pred, ctx, out);
            let r_hi = emit_swar_brev32(hi, pred, ctx, out);
            let r_lo64 = alloc_anon_reg(ctx, IrType::U64);
            let r_hi64 = alloc_anon_reg(ctx, IrType::U64);
            let r_lo_sh = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: r_lo64,
                    dst_ty: IrType::U64,
                    src_ty: IrType::U32,
                    src: IrOperand::Reg(r_lo),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: r_hi64,
                    dst_ty: IrType::U64,
                    src_ty: IrType::U32,
                    src: IrOperand::Reg(r_hi),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shl,
                    dst: r_lo_sh,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(r_lo64),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Or,
                    dst,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(r_hi64),
                    rhs: IrOperand::Reg(r_lo_sh),
                },
            });
        }
        _ => unreachable!(),
    }
    let end_pc = (out.len() - 1) as u32;

    if pred.is_none() {
        let custom = match opcode {
            "clz" => LlvmCustomOp::Clz { dst, src, is_64 },
            "popc" => LlvmCustomOp::Popc { dst, src, is_64 },
            _ => LlvmCustomOp::Brev { dst, src, is_64 },
        };
        ctx.llvm_spans.push(LlvmSpan {
            start_pc,
            end_pc,
            op: custom,
        });
    }
}

fn lower_sad(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let acc_ty = if inst_ty.byte_size() == 8 {
        IrType::U64
    } else {
        IrType::U32
    };
    let dst_name = expect_reg_operand(&inst.operands, 0, "sad dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, acc_ty);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
    let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
    let c = lower_op_ctx(&inst.operands[3], pred, ctx, out, acc_ty)?;

    let p_ge = alloc_anon_reg(ctx, IrType::Pred);
    let hi = alloc_anon_reg(ctx, inst_ty);
    let lo = alloc_anon_reg(ctx, inst_ty);
    let hi_u = alloc_anon_reg(ctx, acc_ty);
    let lo_u = alloc_anon_reg(ctx, acc_ty);
    let diff = alloc_anon_reg(ctx, acc_ty);
    out.push(IrInst {
        pred,
        op: IrOp::Setp {
            cmp: CmpOp::Ge,
            dst: p_ge,
            ty: inst_ty,
            lhs: a.clone(),
            rhs: b.clone(),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst: hi,
            ty: inst_ty,
            a: a.clone(),
            b: b.clone(),
            pred: p_ge,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst: lo,
            ty: inst_ty,
            a: b,
            b: a,
            pred: p_ge,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: hi_u,
            dst_ty: acc_ty,
            src_ty: inst_ty,
            src: IrOperand::Reg(hi),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: lo_u,
            dst_ty: acc_ty,
            src_ty: inst_ty,
            src: IrOperand::Reg(lo),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Sub,
            dst: diff,
            ty: acc_ty,
            lhs: IrOperand::Reg(hi_u),
            rhs: IrOperand::Reg(lo_u),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst,
            ty: acc_ty,
            lhs: IrOperand::Reg(diff),
            rhs: c,
        },
    });
    Ok(())
}

fn emit_mul_hi_into(
    dst: u32,
    inst_ty: IrType,
    a: IrOperand,
    b: IrOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) {
    match inst_ty {
        IrType::U16 | IrType::I16 => {
            let wide_ty = if inst_ty == IrType::I16 {
                IrType::I32
            } else {
                IrType::U32
            };
            let aw = alloc_anon_reg(ctx, wide_ty);
            let bw = alloc_anon_reg(ctx, wide_ty);
            let prod = alloc_anon_reg(ctx, wide_ty);
            let sh = alloc_anon_reg(ctx, wide_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: aw,
                    dst_ty: wide_ty,
                    src_ty: inst_ty,
                    src: a,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst: bw,
                    dst_ty: wide_ty,
                    src_ty: inst_ty,
                    src: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Mul,
                    dst: prod,
                    ty: wide_ty,
                    lhs: IrOperand::Reg(aw),
                    rhs: IrOperand::Reg(bw),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: sh,
                    ty: wide_ty,
                    lhs: IrOperand::Reg(prod),
                    rhs: IrOperand::ImmU64(16),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst,
                    dst_ty: inst_ty,
                    src_ty: wide_ty,
                    src: IrOperand::Reg(sh),
                },
            });
        }
        IrType::U32 | IrType::I32 => {
            let wide_ty = if inst_ty == IrType::I32 {
                IrType::I64
            } else {
                IrType::U64
            };
            let prod = alloc_anon_reg(ctx, wide_ty);
            let sh = alloc_anon_reg(ctx, wide_ty);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::MulWide,
                    dst: prod,
                    ty: inst_ty,
                    lhs: a,
                    rhs: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: sh,
                    ty: wide_ty,
                    lhs: IrOperand::Reg(prod),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Cvt {
                    dst,
                    dst_ty: inst_ty,
                    src_ty: wide_ty,
                    src: IrOperand::Reg(sh),
                },
            });
        }
        _ => {
            // 64x64 -> high 64 schoolbook product (`mulhi_u64`, with signed adjustment when `I64`).
            let signed = inst_ty == IrType::I64;
            let au = alloc_anon_reg(ctx, IrType::U64);
            let bu = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: au,
                    ty: IrType::U64,
                    src: a,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: bu,
                    ty: IrType::U64,
                    src: b,
                },
            });
            let alo = alloc_anon_reg(ctx, IrType::U64);
            let ahi = alloc_anon_reg(ctx, IrType::U64);
            let blo = alloc_anon_reg(ctx, IrType::U64);
            let bhi = alloc_anon_reg(ctx, IrType::U64);
            for (lo_r, hi_r, s_r) in [(alo, ahi, au), (blo, bhi, bu)] {
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::And,
                        dst: lo_r,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s_r),
                        rhs: IrOperand::ImmU64(0xFFFF_FFFF),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Shr,
                        dst: hi_r,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s_r),
                        rhs: IrOperand::ImmU64(32),
                    },
                });
            }
            let p0 = alloc_anon_reg(ctx, IrType::U64);
            let p1 = alloc_anon_reg(ctx, IrType::U64);
            let p2 = alloc_anon_reg(ctx, IrType::U64);
            let p3 = alloc_anon_reg(ctx, IrType::U64);
            for (pr, l, r) in [(p0, alo, blo), (p1, alo, bhi), (p2, ahi, blo), (p3, ahi, bhi)] {
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Mul,
                        dst: pr,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(l),
                        rhs: IrOperand::Reg(r),
                    },
                });
            }
            let p0_hi = alloc_anon_reg(ctx, IrType::U64);
            let p1_lo = alloc_anon_reg(ctx, IrType::U64);
            let p2_lo = alloc_anon_reg(ctx, IrType::U64);
            let mid0 = alloc_anon_reg(ctx, IrType::U64);
            let mid = alloc_anon_reg(ctx, IrType::U64);
            let mid_hi = alloc_anon_reg(ctx, IrType::U64);
            let p1_hi = alloc_anon_reg(ctx, IrType::U64);
            let p2_hi = alloc_anon_reg(ctx, IrType::U64);
            let t0 = alloc_anon_reg(ctx, IrType::U64);
            let t1 = alloc_anon_reg(ctx, IrType::U64);
            let mut uhi = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: p0_hi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p0),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::And,
                    dst: p1_lo,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p1),
                    rhs: IrOperand::ImmU64(0xFFFF_FFFF),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::And,
                    dst: p2_lo,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p2),
                    rhs: IrOperand::ImmU64(0xFFFF_FFFF),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: mid0,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p0_hi),
                    rhs: IrOperand::Reg(p1_lo),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: mid,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(mid0),
                    rhs: IrOperand::Reg(p2_lo),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: mid_hi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(mid),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: p1_hi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p1),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Shr,
                    dst: p2_hi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p2),
                    rhs: IrOperand::ImmU64(32),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: t0,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(p3),
                    rhs: IrOperand::Reg(p1_hi),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: t1,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(t0),
                    rhs: IrOperand::Reg(p2_hi),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: uhi,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(t1),
                    rhs: IrOperand::Reg(mid_hi),
                },
            });

            if signed {
                for (chk, sub_val) in [(au, bu), (bu, au)] {
                    let s_chk = alloc_anon_reg(ctx, IrType::I64);
                    let p_neg = alloc_anon_reg(ctx, IrType::Pred);
                    let adj = alloc_anon_reg(ctx, IrType::U64);
                    let nxt = alloc_anon_reg(ctx, IrType::U64);
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst: s_chk,
                            ty: IrType::I64,
                            src: IrOperand::Reg(chk),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Setp {
                            cmp: CmpOp::Lt,
                            dst: p_neg,
                            ty: IrType::I64,
                            lhs: IrOperand::Reg(s_chk),
                            rhs: IrOperand::ImmI64(0),
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Selp {
                            dst: adj,
                            ty: IrType::U64,
                            a: IrOperand::Reg(sub_val),
                            b: IrOperand::ImmU64(0),
                            pred: p_neg,
                        },
                    });
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: BinOp::Sub,
                            dst: nxt,
                            ty: IrType::U64,
                            lhs: IrOperand::Reg(uhi),
                            rhs: IrOperand::Reg(adj),
                        },
                    });
                    uhi = nxt;
                }
            }
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: inst_ty,
                    src: IrOperand::Reg(uhi),
                },
            });
        }
    }
}

fn lower_mul_hi(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let dst_name = expect_reg_operand(&inst.operands, 0, "mul.hi dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
    let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
    emit_mul_hi_into(dst, inst_ty, a, b, pred, ctx, out);
    Ok(())
}

fn lower_mad_hi(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let dst_name = expect_reg_operand(&inst.operands, 0, "mad.hi dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
    let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
    let c = lower_op_ctx(&inst.operands[3], pred, ctx, out, inst_ty)?;
    let hi = alloc_anon_reg(ctx, inst_ty);
    emit_mul_hi_into(hi, inst_ty, a, b, pred, ctx, out);
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst,
            ty: inst_ty,
            lhs: IrOperand::Reg(hi),
            rhs: c,
        },
    });
    Ok(())
}

fn lower_mad_wide(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let wide_ty = match inst_ty {
        IrType::I8 | IrType::I16 => IrType::I32,
        IrType::U8 | IrType::U16 => IrType::U32,
        IrType::I32 => IrType::I64,
        _ => IrType::U64,
    };
    let dst_name = expect_reg_operand(&inst.operands, 0, "mad.wide dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, wide_ty);
    let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
    let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
    let c = lower_op_ctx(&inst.operands[3], pred, ctx, out, wide_ty)?;

    let prod = alloc_anon_reg(ctx, wide_ty);
    if matches!(inst_ty, IrType::U32 | IrType::I32) {
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::MulWide,
                dst: prod,
                ty: inst_ty,
                lhs: a,
                rhs: b,
            },
        });
    } else {
        let aw = alloc_anon_reg(ctx, wide_ty);
        let bw = alloc_anon_reg(ctx, wide_ty);
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: aw,
                dst_ty: wide_ty,
                src_ty: inst_ty,
                src: a,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: bw,
                dst_ty: wide_ty,
                src_ty: inst_ty,
                src: b,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Mul,
                dst: prod,
                ty: wide_ty,
                lhs: IrOperand::Reg(aw),
                rhs: IrOperand::Reg(bw),
            },
        });
    }
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst,
            ty: wide_ty,
            lhs: IrOperand::Reg(prod),
            rhs: c,
        },
    });
    Ok(())
}

fn lower_carry_arith(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let uses_cin = matches!(inst.opcode.as_str(), "addc" | "subc" | "madc");
    let sets_cc = inst.modifiers.iter().any(|m| m == "cc");
    let dst_name = expect_reg_operand(&inst.operands, 0, "carry arith dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, inst_ty);

    let cin_op = if uses_cin {
        if let Some(cr) = *ctx.carry_reg {
            IrOperand::Reg(cr)
        } else {
            // Default PTX CC.CF if unread: 1 for `subc` (no borrow), 0 for `addc`/`madc`.
            IrOperand::ImmU64(u64::from(inst.opcode == "subc"))
        }
    } else if inst.opcode == "sub" {
        IrOperand::ImmU64(1)
    } else {
        IrOperand::ImmU64(0)
    };

    if inst_ty.byte_size() == 8 {
        // 64-bit `.u64`/`.s64` carry-chain (`add.cc.u64`, `addc.u64`, `sub.cc.u64`, `subc.u64`)
        let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U64)?;
        let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, IrType::U64)?;
        let cin64 = alloc_anon_reg(ctx, IrType::U64);
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: cin64,
                dst_ty: IrType::U64,
                src_ty: IrType::U32,
                src: cin_op,
            },
        });
        if matches!(inst.opcode.as_str(), "sub" | "subc") {
            // Borrow = 1 - CF; `res = a - b - brw`.
            let brw = alloc_anon_reg(ctx, IrType::U64);
            let s1 = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst: brw,
                    ty: IrType::U64,
                    lhs: IrOperand::ImmU64(1),
                    rhs: IrOperand::Reg(cin64),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst: s1,
                    ty: IrType::U64,
                    lhs: a.clone(),
                    rhs: b.clone(),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Sub,
                    dst,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(s1),
                    rhs: IrOperand::Reg(brw),
                },
            });
            if sets_cc {
                let p1 = alloc_anon_reg(ctx, IrType::Pred);
                let p2 = alloc_anon_reg(ctx, IrType::Pred);
                let pb = alloc_anon_reg(ctx, IrType::Pred);
                let p_cf = alloc_anon_reg(ctx, IrType::Pred);
                let cf_r = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Setp {
                        cmp: CmpOp::Lt,
                        dst: p1,
                        ty: IrType::U64,
                        lhs: a,
                        rhs: b,
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Setp {
                        cmp: CmpOp::Lt,
                        dst: p2,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s1),
                        rhs: IrOperand::Reg(brw),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: pb,
                        ty: IrType::Pred,
                        lhs: IrOperand::Reg(p1),
                        rhs: IrOperand::Reg(p2),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Xor,
                        dst: p_cf,
                        ty: IrType::Pred,
                        lhs: IrOperand::Reg(pb),
                        rhs: IrOperand::ImmU64(1),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Cvt {
                        dst: cf_r,
                        dst_ty: IrType::U32,
                        src_ty: IrType::Pred,
                        src: IrOperand::Reg(p_cf),
                    },
                });
                *ctx.carry_reg = Some(cf_r);
            }
        } else {
            let s1 = alloc_anon_reg(ctx, IrType::U64);
            let s2 = alloc_anon_reg(ctx, IrType::U64);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: s1,
                    ty: IrType::U64,
                    lhs: a.clone(),
                    rhs: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Add,
                    dst: s2,
                    ty: IrType::U64,
                    lhs: IrOperand::Reg(s1),
                    rhs: IrOperand::Reg(cin64),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst,
                    ty: inst_ty,
                    src: IrOperand::Reg(s2),
                },
            });
            if sets_cc {
                let c1 = alloc_anon_reg(ctx, IrType::Pred);
                let c2 = alloc_anon_reg(ctx, IrType::Pred);
                let cout_p = alloc_anon_reg(ctx, IrType::Pred);
                let cout_r = alloc_anon_reg(ctx, IrType::U32);
                out.push(IrInst {
                    pred,
                    op: IrOp::Setp {
                        cmp: CmpOp::Lt,
                        dst: c1,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s1),
                        rhs: a,
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Setp {
                        cmp: CmpOp::Lt,
                        dst: c2,
                        ty: IrType::U64,
                        lhs: IrOperand::Reg(s2),
                        rhs: IrOperand::Reg(s1),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Bin {
                        op: BinOp::Or,
                        dst: cout_p,
                        ty: IrType::Pred,
                        lhs: IrOperand::Reg(c1),
                        rhs: IrOperand::Reg(c2),
                    },
                });
                out.push(IrInst {
                    pred,
                    op: IrOp::Cvt {
                        dst: cout_r,
                        dst_ty: IrType::U32,
                        src_ty: IrType::Pred,
                        src: IrOperand::Reg(cout_p),
                    },
                });
                *ctx.carry_reg = Some(cout_r);
            }
        }
        return Ok(());
    }

    // 32-bit `.u32` / `.s32` extended-precision carry arithmetic via exact 64-bit accumulator:
    let (lhs32_reg, rhs32_reg) = if matches!(inst.opcode.as_str(), "mad" | "madc") {
        let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, inst_ty)?;
        let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, inst_ty)?;
        let c = lower_op_ctx(&inst.operands[3], pred, ctx, out, IrType::U32)?;
        let is_hi = inst.modifiers.iter().any(|m| m == "hi");
        let prod_r = alloc_anon_reg(ctx, IrType::U32);
        if is_hi {
            let hi_r = alloc_anon_reg(ctx, inst_ty);
            emit_mul_hi_into(hi_r, inst_ty, a, b, pred, ctx, out);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: prod_r,
                    ty: IrType::U32,
                    src: IrOperand::Reg(hi_r),
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Mul,
                    dst: prod_r,
                    ty: IrType::U32,
                    lhs: a,
                    rhs: b,
                },
            });
        }
        let cr = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst: cr,
                ty: IrType::U32,
                src: c,
            },
        });
        (prod_r, cr)
    } else {
        let a = lower_op_ctx(&inst.operands[1], pred, ctx, out, IrType::U32)?;
        let b = lower_op_ctx(&inst.operands[2], pred, ctx, out, IrType::U32)?;
        let ar = alloc_anon_reg(ctx, IrType::U32);
        let br = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Mov {
                dst: ar,
                ty: IrType::U32,
                src: a,
            },
        });
        if matches!(inst.opcode.as_str(), "sub" | "subc") {
            let tmp_b = alloc_anon_reg(ctx, IrType::U32);
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: tmp_b,
                    ty: IrType::U32,
                    src: b,
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst: br,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(tmp_b),
                    rhs: IrOperand::ImmI64(-1),
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: br,
                    ty: IrType::U32,
                    src: b,
                },
            });
        }
        (ar, br)
    };

    let l64 = alloc_anon_reg(ctx, IrType::U64);
    let r64 = alloc_anon_reg(ctx, IrType::U64);
    let c64 = alloc_anon_reg(ctx, IrType::U64);
    let s1 = alloc_anon_reg(ctx, IrType::U64);
    let sum64 = alloc_anon_reg(ctx, IrType::U64);
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: l64,
            dst_ty: IrType::U64,
            src_ty: IrType::U32,
            src: IrOperand::Reg(lhs32_reg),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: r64,
            dst_ty: IrType::U64,
            src_ty: IrType::U32,
            src: IrOperand::Reg(rhs32_reg),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: c64,
            dst_ty: IrType::U64,
            src_ty: IrType::U32,
            src: cin_op,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst: s1,
            ty: IrType::U64,
            lhs: IrOperand::Reg(l64),
            rhs: IrOperand::Reg(r64),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Add,
            dst: sum64,
            ty: IrType::U64,
            lhs: IrOperand::Reg(s1),
            rhs: IrOperand::Reg(c64),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst,
            dst_ty: inst_ty,
            src_ty: IrType::U64,
            src: IrOperand::Reg(sum64),
        },
    });
    if sets_cc {
        let sh64 = alloc_anon_reg(ctx, IrType::U64);
        let cout = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shr,
                dst: sh64,
                ty: IrType::U64,
                lhs: IrOperand::Reg(sum64),
                rhs: IrOperand::ImmU64(32),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Cvt {
                dst: cout,
                dst_ty: IrType::U32,
                src_ty: IrType::U64,
                src: IrOperand::Reg(sh64),
            },
        });
        *ctx.carry_reg = Some(cout);
    }
    Ok(())
}

fn eval_cmp_predicate(
    mods: &[String],
    pred: Option<IrPredGuard>,
    cmp_ty: IrType,
    lhs: IrOperand,
    rhs: IrOperand,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<u32, CompileError> {
    let is_num = mods.iter().any(|m| m == "num");
    let is_nan = mods.iter().any(|m| m == "nan");
    let unordered_float = cmp_ty.is_float_ty()
        && mods
            .iter()
            .any(|m| matches!(m.as_str(), "equ" | "neu" | "ltu" | "leu" | "gtu" | "geu"));

    let raw_p = alloc_anon_reg(ctx, IrType::Pred);
    if is_num || is_nan {
        let pa = alloc_anon_reg(ctx, IrType::Pred);
        let pb = alloc_anon_reg(ctx, IrType::Pred);
        let both = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp: CmpOp::Eq,
                dst: pa,
                ty: cmp_ty,
                lhs: lhs.clone(),
                rhs: lhs,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp: CmpOp::Eq,
                dst: pb,
                ty: cmp_ty,
                lhs: rhs.clone(),
                rhs,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::And,
                dst: both,
                ty: IrType::Pred,
                lhs: IrOperand::Reg(pa),
                rhs: IrOperand::Reg(pb),
            },
        });
        if is_nan {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst: raw_p,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(both),
                    rhs: IrOperand::ImmU64(1),
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: raw_p,
                    ty: IrType::Pred,
                    src: IrOperand::Reg(both),
                },
            });
        }
    } else if unordered_float {
        let inv_ordered = mods
            .iter()
            .find_map(|m| match m.as_str() {
                "equ" => Some(CmpOp::Ne),
                "neu" => Some(CmpOp::Eq),
                "ltu" => Some(CmpOp::Ge),
                "leu" => Some(CmpOp::Gt),
                "gtu" => Some(CmpOp::Le),
                "geu" => Some(CmpOp::Lt),
                _ => None,
            })
            .unwrap();
        let ord_p = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp: inv_ordered,
                dst: ord_p,
                ty: cmp_ty,
                lhs,
                rhs,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Xor,
                dst: raw_p,
                ty: IrType::Pred,
                lhs: IrOperand::Reg(ord_p),
                rhs: IrOperand::ImmU64(1),
            },
        });
    } else {
        let cmp = CmpOp::from_modifiers(mods).ok_or_else(|| {
            CompileError::LoweringError(format!("missing comparison modifier: {mods:?}"))
        })?;
        out.push(IrInst {
            pred,
            op: IrOp::Setp {
                cmp,
                dst: raw_p,
                ty: cmp_ty,
                lhs,
                rhs,
            },
        });
    }
    Ok(raw_p)
}

fn unpack_bf16x2_lanes_f32(
    src: &IrOperand,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> (u32, u32) {
    let raw32 = alloc_anon_reg(ctx, IrType::U32);
    let lo_u32 = alloc_anon_reg(ctx, IrType::U32);
    let hi_u32 = alloc_anon_reg(ctx, IrType::U32);
    let lo_f = alloc_anon_reg(ctx, IrType::F32);
    let hi_f = alloc_anon_reg(ctx, IrType::F32);
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: raw32,
            ty: IrType::U32,
            src: src.clone(),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: lo_u32,
            ty: IrType::U32,
            lhs: IrOperand::Reg(raw32),
            rhs: IrOperand::ImmU64(16),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::And,
            dst: hi_u32,
            ty: IrType::U32,
            lhs: IrOperand::Reg(raw32),
            rhs: IrOperand::ImmU64(0xFFFF_0000),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: lo_f,
            ty: IrType::F32,
            src: IrOperand::Reg(lo_u32),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst: hi_f,
            ty: IrType::F32,
            src: IrOperand::Reg(hi_u32),
        },
    });
    (lo_f, hi_f)
}

fn lower_optional_set_c_pred(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    bool_comb: Option<BinOp>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<Option<IrOperand>, CompileError> {
    if bool_comb.is_none() {
        return Ok(None);
    }
    match inst.operands.get(3) {
        Some(PtxOperand::NegatedReg(name)) => {
            let base_p = resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::Pred);
            let inv_p = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: BinOp::Xor,
                    dst: inv_p,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(base_p),
                    rhs: IrOperand::ImmU64(1),
                },
            });
            Ok(Some(IrOperand::Reg(inv_p)))
        }
        Some(c_op) => Ok(Some(lower_op_ctx(c_op, pred, ctx, out, IrType::Pred)?)),
        None => Ok(None),
    }
}

fn lower_set_inst(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let type_mods: Vec<&str> = inst
        .modifiers
        .iter()
        .map(String::as_str)
        .filter(|m| matches!(*m, "f16x2" | "bf16x2" | "bfloat16x2") || PtxType::from_modifier(m).is_some())
        .collect();
    let (dtype_str, stype_str) = match type_mods.as_slice() {
        [dt, st, ..] => (*dt, *st),
        [only] => (*only, *only),
        [] => {
            return Err(CompileError::LoweringError(format!(
                "set instruction missing dtype/stype modifiers: {:?}",
                inst.modifiers
            )))
        }
    };
    let bool_comb = inst.modifiers.iter().find_map(|m| match m.as_str() {
        "and" => Some(BinOp::And),
        "or" => Some(BinOp::Or),
        "xor" => Some(BinOp::Xor),
        _ => None,
    });
    let dst_name = expect_reg_operand(&inst.operands, 0, "set dst")?;
    let lhs_op = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("set missing lhs".to_owned()))?;
    let rhs_op = inst
        .operands
        .get(2)
        .ok_or_else(|| CompileError::LoweringError("set missing rhs".to_owned()))?;
    let c_pred = lower_optional_set_c_pred(inst, pred, bool_comb, ctx, out)?;

    if matches!(stype_str, "f16x2" | "bf16x2" | "bfloat16x2") {
        let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
        let lhs = lower_op_ctx(lhs_op, pred, ctx, out, IrType::U32)?;
        let rhs = lower_op_ctx(rhs_op, pred, ctx, out, IrType::U32)?;
        let (alo, ahi, blo, bhi) = if stype_str == "f16x2" {
            let (alo, ahi) = unpack_f16x2_lanes_f32(&lhs, pred, ctx, out);
            let (blo, bhi) = unpack_f16x2_lanes_f32(&rhs, pred, ctx, out);
            (alo, ahi, blo, bhi)
        } else {
            let (alo, ahi) = unpack_bf16x2_lanes_f32(&lhs, pred, ctx, out);
            let (blo, bhi) = unpack_bf16x2_lanes_f32(&rhs, pred, ctx, out);
            (alo, ahi, blo, bhi)
        };
        let mut plo = eval_cmp_predicate(
            &inst.modifiers,
            pred,
            IrType::F32,
            IrOperand::Reg(alo),
            IrOperand::Reg(blo),
            ctx,
            out,
        )?;
        let mut phi = eval_cmp_predicate(
            &inst.modifiers,
            pred,
            IrType::F32,
            IrOperand::Reg(ahi),
            IrOperand::Reg(bhi),
            ctx,
            out,
        )?;
        if let (Some(bop), Some(cp)) = (bool_comb, c_pred) {
            let comb_lo = alloc_anon_reg(ctx, IrType::Pred);
            let comb_hi = alloc_anon_reg(ctx, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst: comb_lo,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(plo),
                    rhs: cp.clone(),
                },
            });
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst: comb_hi,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(phi),
                    rhs: cp,
                },
            });
            plo = comb_lo;
            phi = comb_hi;
        }
        let (lo_mask, hi_mask) = match dtype_str {
            "f16x2" => (0x0000_3C00u64, 0x3C00_0000u64),
            "bf16x2" | "bfloat16x2" => (0x0000_3F80u64, 0x3F80_0000u64),
            _ => (0x0000_FFFFu64, 0xFFFF_0000u64),
        };
        let lo_word = alloc_anon_reg(ctx, IrType::U32);
        let hi_word = alloc_anon_reg(ctx, IrType::U32);
        out.push(IrInst {
            pred,
            op: IrOp::Selp {
                dst: lo_word,
                ty: IrType::U32,
                a: IrOperand::ImmU64(lo_mask),
                b: IrOperand::ImmU64(0),
                pred: plo,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Selp {
                dst: hi_word,
                ty: IrType::U32,
                a: IrOperand::ImmU64(hi_mask),
                b: IrOperand::ImmU64(0),
                pred: phi,
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Or,
                dst,
                ty: IrType::U32,
                lhs: IrOperand::Reg(lo_word),
                rhs: IrOperand::Reg(hi_word),
            },
        });
        return Ok(());
    }

    let src_ptx = PtxType::from_modifier(stype_str).ok_or_else(|| {
        CompileError::LoweringError(format!("unsupported set source type '.{stype_str}'"))
    })?;
    let dst_ty = if matches!(dtype_str, "bf16x2" | "bfloat16x2") {
        IrType::U32
    } else {
        let dst_ptx = PtxType::from_modifier(dtype_str).ok_or_else(|| {
            CompileError::LoweringError(format!("unsupported set destination type '.{dtype_str}'"))
        })?;
        IrType::from_ptx(dst_ptx)
    };
    let src_ty = IrType::from_ptx(src_ptx);
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, dst_ty);
    let lhs = lower_op_ctx(lhs_op, pred, ctx, out, src_ty)?;
    let rhs = lower_op_ctx(rhs_op, pred, ctx, out, src_ty)?;
    let raw_p = eval_cmp_predicate(&inst.modifiers, pred, src_ty, lhs, rhs, ctx, out)?;
    let final_p = if let (Some(bop), Some(cp)) = (bool_comb, c_pred) {
        let combined = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: bop,
                dst: combined,
                ty: IrType::Pred,
                lhs: IrOperand::Reg(raw_p),
                rhs: cp,
            },
        });
        combined
    } else {
        raw_p
    };
    let true_val = if dst_ty.is_float_ty() {
        IrOperand::ImmU64(1)
    } else {
        IrOperand::ImmU64(u64::MAX)
    };
    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst,
            ty: dst_ty,
            a: true_val,
            b: IrOperand::ImmU64(0),
            pred: final_p,
        },
    });
    Ok(())
}

fn lower_shf_inst(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let is_left = inst.modifiers.iter().any(|m| m == "l");
    let is_clamp = inst.modifiers.iter().any(|m| m == "clamp");
    let dst_name = expect_reg_operand(&inst.operands, 0, "shf dst")?;
    let a_op = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("shf missing operand a".to_owned()))?;
    let b_op = inst
        .operands
        .get(2)
        .ok_or_else(|| CompileError::LoweringError("shf missing operand b".to_owned()))?;
    let c_op = inst
        .operands
        .get(3)
        .ok_or_else(|| CompileError::LoweringError("shf missing operand c".to_owned()))?;

    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let a = lower_op_ctx(a_op, pred, ctx, out, IrType::U32)?;
    let b = lower_op_ctx(b_op, pred, ctx, out, IrType::U32)?;
    let c = lower_op_ctx(c_op, pred, ctx, out, IrType::U32)?;

    let a64 = alloc_anon_reg(ctx, IrType::U64);
    let b64 = alloc_anon_reg(ctx, IrType::U64);
    let b_hi = alloc_anon_reg(ctx, IrType::U64);
    let x64 = alloc_anon_reg(ctx, IrType::U64);
    let shift32 = alloc_anon_reg(ctx, IrType::U32);
    let shift64 = alloc_anon_reg(ctx, IrType::U64);
    let res64 = alloc_anon_reg(ctx, IrType::U64);

    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: a64,
            dst_ty: IrType::U64,
            src_ty: IrType::U32,
            src: a,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: b64,
            dst_ty: IrType::U64,
            src_ty: IrType::U32,
            src: b,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Shl,
            dst: b_hi,
            ty: IrType::U64,
            lhs: IrOperand::Reg(b64),
            rhs: IrOperand::ImmU64(32),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: BinOp::Or,
            dst: x64,
            ty: IrType::U64,
            lhs: IrOperand::Reg(b_hi),
            rhs: IrOperand::Reg(a64),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Bin {
            op: if is_clamp { BinOp::Min } else { BinOp::And },
            dst: shift32,
            ty: IrType::U32,
            lhs: c,
            rhs: IrOperand::ImmU64(if is_clamp { 32 } else { 31 }),
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst: shift64,
            dst_ty: IrType::U64,
            src_ty: IrType::U32,
            src: IrOperand::Reg(shift32),
        },
    });

    if is_left {
        let shifted64 = alloc_anon_reg(ctx, IrType::U64);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shl,
                dst: shifted64,
                ty: IrType::U64,
                lhs: IrOperand::Reg(x64),
                rhs: IrOperand::Reg(shift64),
            },
        });
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shr,
                dst: res64,
                ty: IrType::U64,
                lhs: IrOperand::Reg(shifted64),
                rhs: IrOperand::ImmU64(32),
            },
        });
    } else {
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Shr,
                dst: res64,
                ty: IrType::U64,
                lhs: IrOperand::Reg(x64),
                rhs: IrOperand::Reg(shift64),
            },
        });
    }
    out.push(IrInst {
        pred,
        op: IrOp::Cvt {
            dst,
            dst_ty: IrType::U32,
            src_ty: IrType::U64,
            src: IrOperand::Reg(res64),
        },
    });
    Ok(())
}

/// `slct{.ftz}.dtype.{s32,f32} d, a, b, c`: `d = (c >= 0) ? a : b`, with `b` for a NaN `c`.
fn lower_slct_inst(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let unsupported = || {
        CompileError::LoweringError(format!(
            "unsupported form of 'slct.{}'",
            inst.modifiers.join(".")
        ))
    };
    let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
    let (ftz, dtype, ctype) = match mods.as_slice() {
        ["ftz", d, "f32"] => (true, *d, IrType::F32),
        [d, "f32"] => (false, *d, IrType::F32),
        [d, "s32"] => (false, *d, IrType::I32),
        _ => return Err(unsupported()),
    };
    let ty = infer_inst_type(&[dtype.to_owned()]).ok_or_else(unsupported)?;
    let [d, a, b, c] = inst.operands.as_slice() else {
        return Err(unsupported());
    };
    let dst_name = expect_reg_operand(core::slice::from_ref(d), 0, "slct dst")?;
    let a = lower_op_ctx(a, pred, ctx, out, ty)?;
    let b = lower_op_ctx(b, pred, ctx, out, ty)?;
    let c = lower_op_ctx(c, pred, ctx, out, ctype)?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, ty);
    let (cmp, zero) = match ctype {
        // Every flushed negative subnormal lies above the largest negative normal number.
        IrType::F32 if ftz => (CmpOp::Gt, IrOperand::ImmF64(-f64::from(f32::MIN_POSITIVE))),
        IrType::F32 => (CmpOp::Ge, IrOperand::ImmF64(0.0)),
        _ => (CmpOp::Ge, IrOperand::ImmI64(0)),
    };
    let sel = alloc_anon_reg(ctx, IrType::Pred);
    out.push(IrInst {
        pred,
        op: IrOp::Setp {
            cmp,
            dst: sel,
            ty: ctype,
            lhs: c,
            rhs: zero,
        },
    });
    out.push(IrInst {
        pred,
        op: IrOp::Selp {
            dst,
            ty,
            a,
            b,
            pred: sel,
        },
    });
    Ok(())
}

fn lower_setp_extended(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    inst_ty: IrType,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let (dst1_name, dst2_name): (Option<&str>, Option<&str>) = match inst.operands.first() {
        Some(PtxOperand::Reg(r)) => (if r == "_" { None } else { Some(r.as_str()) }, None),
        Some(PtxOperand::Ident(s)) if s == "_" => (None, None),
        Some(PtxOperand::Tuple(items)) => {
            let p1 = match items.first() {
                Some(PtxOperand::Reg(r)) if r != "_" => Some(r.as_str()),
                _ => None,
            };
            let p2 = match items.get(1) {
                Some(PtxOperand::Reg(r)) if r != "_" => Some(r.as_str()),
                _ => None,
            };
            (p1, p2)
        }
        _ => {
            return Err(CompileError::LoweringError(
                "setp missing destination predicate".to_owned(),
            ))
        }
    };

    let lhs_op = inst
        .operands
        .get(1)
        .ok_or_else(|| CompileError::LoweringError("setp missing lhs".to_owned()))?;
    let rhs_op = inst
        .operands
        .get(2)
        .ok_or_else(|| CompileError::LoweringError("setp missing rhs".to_owned()))?;
    let lhs = lower_op_ctx(lhs_op, pred, ctx, out, inst_ty)?;
    let rhs = lower_op_ctx(rhs_op, pred, ctx, out, inst_ty)?;

    let is_num = inst.modifiers.iter().any(|m| m == "num");
    let is_nan = inst.modifiers.iter().any(|m| m == "nan");
    let unordered_float = inst_ty.is_float_ty()
        && inst
            .modifiers
            .iter()
            .any(|m| matches!(m.as_str(), "equ" | "neu" | "ltu" | "leu" | "gtu" | "geu"));

    let bool_comb = inst.modifiers.iter().find_map(|m| match m.as_str() {
        "and" => Some(BinOp::And),
        "or" => Some(BinOp::Or),
        "xor" => Some(BinOp::Xor),
        _ => None,
    });

    let is_f16x2_setp = inst.modifiers.iter().any(|m| m == "f16x2");
    let is_bf16x2_setp = inst
        .modifiers
        .iter()
        .any(|m| matches!(m.as_str(), "bf16x2" | "bfloat16x2"));
    if is_f16x2_setp || is_bf16x2_setp {
        let lhs_u32 = lower_op_ctx(lhs_op, pred, ctx, out, IrType::U32)?;
        let rhs_u32 = lower_op_ctx(rhs_op, pred, ctx, out, IrType::U32)?;
        let (alo, ahi, blo, bhi) = if is_bf16x2_setp {
            let (alo, ahi) = unpack_bf16x2_lanes_f32(&lhs_u32, pred, ctx, out);
            let (blo, bhi) = unpack_bf16x2_lanes_f32(&rhs_u32, pred, ctx, out);
            (alo, ahi, blo, bhi)
        } else {
            let (alo, ahi) = unpack_f16x2_lanes_f32(&lhs_u32, pred, ctx, out);
            let (blo, bhi) = unpack_f16x2_lanes_f32(&rhs_u32, pred, ctx, out);
            (alo, ahi, blo, bhi)
        };
        let plo = eval_cmp_predicate(
            &inst.modifiers,
            pred,
            IrType::F32,
            IrOperand::Reg(alo),
            IrOperand::Reg(blo),
            ctx,
            out,
        )?;
        let phi = eval_cmp_predicate(
            &inst.modifiers,
            pred,
            IrType::F32,
            IrOperand::Reg(ahi),
            IrOperand::Reg(bhi),
            ctx,
            out,
        )?;
        let c_pred = lower_optional_set_c_pred(inst, pred, bool_comb, ctx, out)?;
        for (d_opt, lane_p) in [(dst1_name, plo), (dst2_name, phi)] {
            if let Some(d_str) = d_opt {
                let d_reg = resolve_reg(ctx.reg_map, ctx.reg_types, d_str, IrType::Pred);
                if let (Some(bop), Some(ref cp)) = (bool_comb, &c_pred) {
                    out.push(IrInst {
                        pred,
                        op: IrOp::Bin {
                            op: bop,
                            dst: d_reg,
                            ty: IrType::Pred,
                            lhs: IrOperand::Reg(lane_p),
                            rhs: cp.clone(),
                        },
                    });
                } else {
                    out.push(IrInst {
                        pred,
                        op: IrOp::Mov {
                            dst: d_reg,
                            ty: IrType::Pred,
                            src: IrOperand::Reg(lane_p),
                        },
                    });
                }
            }
        }
        return Ok(());
    }

    // Fast single-instruction path for ordinary 3-operand ordered `setp`
    if dst2_name.is_none()
        && bool_comb.is_none()
        && inst.operands.len() <= 3
        && !is_num
        && !is_nan
        && !unordered_float
    {
        let cmp = CmpOp::from_modifiers(&inst.modifiers).ok_or_else(|| {
            CompileError::LoweringError(format!(
                "missing comparison modifier in setp: {:?}",
                inst.modifiers
            ))
        })?;
        if let Some(d1_str) = dst1_name {
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, d1_str, IrType::Pred);
            out.push(IrInst {
                pred,
                op: IrOp::Setp {
                    cmp,
                    dst,
                    ty: inst_ty,
                    lhs,
                    rhs,
                },
            });
        }
        return Ok(());
    }

    let raw_p = eval_cmp_predicate(&inst.modifiers, pred, inst_ty, lhs, rhs, ctx, out)?;

    let c_pred = lower_optional_set_c_pred(inst, pred, bool_comb, ctx, out)?;

    if let Some(d1_str) = dst1_name {
        let d1 = resolve_reg(ctx.reg_map, ctx.reg_types, d1_str, IrType::Pred);
        if let (Some(bop), Some(ref cp)) = (bool_comb, &c_pred) {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst: d1,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(raw_p),
                    rhs: cp.clone(),
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: d1,
                    ty: IrType::Pred,
                    src: IrOperand::Reg(raw_p),
                },
            });
        }
    }

    if let Some(d2_str) = dst2_name {
        let d2 = resolve_reg(ctx.reg_map, ctx.reg_types, d2_str, IrType::Pred);
        let neg_raw = alloc_anon_reg(ctx, IrType::Pred);
        out.push(IrInst {
            pred,
            op: IrOp::Bin {
                op: BinOp::Xor,
                dst: neg_raw,
                ty: IrType::Pred,
                lhs: IrOperand::Reg(raw_p),
                rhs: IrOperand::ImmU64(1),
            },
        });
        if let (Some(bop), Some(cp)) = (bool_comb, c_pred) {
            out.push(IrInst {
                pred,
                op: IrOp::Bin {
                    op: bop,
                    dst: d2,
                    ty: IrType::Pred,
                    lhs: IrOperand::Reg(neg_raw),
                    rhs: cp,
                },
            });
        } else {
            out.push(IrInst {
                pred,
                op: IrOp::Mov {
                    dst: d2,
                    ty: IrType::Pred,
                    src: IrOperand::Reg(neg_raw),
                },
            });
        }
    }

    Ok(())
}

fn expect_reg_operand<'a>(
    operands: &'a [PtxOperand],
    idx: usize,
    ctx: &str,
) -> Result<&'a str, CompileError> {
    match operands.get(idx) {
        Some(PtxOperand::Reg(r)) => Ok(r.as_str()),
        Some(PtxOperand::Ident(s)) if s == "_" => Ok("_"),
        Some(PtxOperand::Tuple(items)) if items.len() == 1 => {
            match items.first() {
                Some(PtxOperand::Reg(r)) => Ok(r.as_str()),
                Some(PtxOperand::Ident(s)) if s == "_" => Ok("_"),
                _ => Err(CompileError::LoweringError(format!(
                    "expected register operand for {ctx}"
                ))),
            }
        }
        _ => Err(CompileError::LoweringError(format!(
            "expected register operand for {ctx}"
        ))),
    }
}

fn expect_mem_operand<'a>(
    operands: &'a [PtxOperand],
    idx: usize,
    ctx: &str,
) -> Result<(&'a str, i64), CompileError> {
    match operands.get(idx) {
        Some(PtxOperand::Mem { base, offset }) => Ok((base.as_str(), *offset)),
        _ => Err(CompileError::LoweringError(format!(
            "expected memory operand for {ctx}"
        ))),
    }
}

fn space_from_modifiers(mods: &[String]) -> Option<AddressSpace> {
    for m in mods {
        match m.as_str() {
            "global" => return Some(AddressSpace::Global),
            "shared" | "shared::cta" | "shared::cluster" => return Some(AddressSpace::Shared),
            "const" => return Some(AddressSpace::Constant),
            "local" => return Some(AddressSpace::Private),
            _ => {}
        }
    }
    None
}

fn infer_inst_type(mods: &[String]) -> Option<IrType> {
    for m in mods.iter().rev() {
        if let Some(pt) = PtxType::from_modifier(m) {
            return Some(IrType::from_ptx(pt));
        }
    }
    None
}

fn infer_cvt_types(mods: &[String]) -> (IrType, IrType) {
    let mut found = Vec::new();
    for m in mods {
        if let Some(pt) = PtxType::from_modifier(m) {
            found.push(IrType::from_ptx(pt));
        }
    }
    match found.as_slice() {
        [dst, src, ..] => (*dst, *src),
        [only] => (*only, *only),
        [] => (IrType::U32, IrType::U32),
    }
}

const fn align_up_u32(val: u32, align: u32) -> u32 {
    if align <= 1 {
        val
    } else if align.is_power_of_two() {
        (val + align - 1) & !(align - 1)
    } else {
        let rem = val % align;
        if rem == 0 {
            val
        } else {
            val + (align - rem)
        }
    }
}

/// Emits complete, opaque-pointer SSA LLVM IR targeting `amdgcn-amd-amdhsa` from an [`IrModule`].
pub fn emit_llvm_ir(module: &IrModule, target: IsaTarget) -> String {
    emit_llvm_ir_with_bf16_and_options(
        module,
        target,
        Bf16OperandAbi::I16,
        LlvmEmitOptions::default(),
    )
}

/// Emits LLVM IR targeting `amdgcn-amd-amdhsa` with optional `blockDim` specialization and
/// `2×` thread-coarsened `__amda_tc2`/`__amda_tc4` companions.
pub fn emit_llvm_ir_with_options(
    module: &IrModule,
    target: IsaTarget,
    opts: LlvmEmitOptions,
) -> String {
    emit_llvm_ir_with_bf16_and_options(module, target, Bf16OperandAbi::I16, opts)
}

pub(crate) fn emit_llvm_ir_with_bf16_and_options(
    module: &IrModule,
    target: IsaTarget,
    bf16_abi: Bf16OperandAbi,
    opts: LlvmEmitOptions,
) -> String {
    let mut out = String::with_capacity(8192);
    let _ = writeln!(out, "; ModuleID = 'amda_module'");
    let _ = writeln!(
        out,
        "target datalayout = \"e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9\""
    );
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"");
    let _ = writeln!(out);

    // Intrinsic declarations
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workitem.id.x() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workitem.id.y() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workitem.id.z() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workgroup.id.x() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workgroup.id.y() #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.workgroup.id.z() #1");
    let _ = writeln!(out, "declare ptr addrspace(4) @llvm.amdgcn.dispatch.ptr() #1");
    let _ = writeln!(out, "declare i1 @llvm.amdgcn.is.shared(ptr nocapture) #1");
    let _ = writeln!(out, "declare i1 @llvm.amdgcn.is.private(ptr nocapture) #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.mbcnt.hi(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.ballot.i32(i1) #1");
    let _ = writeln!(out, "declare i64 @llvm.amdgcn.ballot.i64(i1) #1");
    let _ = writeln!(out, "declare void @llvm.amdgcn.s.barrier() #2");
    let _ = writeln!(out, "declare half @llvm.fma.f16(half, half, half) #1");
    let _ = writeln!(out, "declare float @llvm.fma.f32(float, float, float) #1");
    let _ = writeln!(out, "declare double @llvm.fma.f64(double, double, double) #1");
    let _ = writeln!(out, "declare half @llvm.fabs.f16(half) #1");
    let _ = writeln!(out, "declare i1 @llvm.is.fpclass.f32(float, i32 immarg) #1");
    let _ = writeln!(out, "declare float @llvm.canonicalize.f32(float) #1");
    let _ = writeln!(out, "declare float @llvm.fabs.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.fabs.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.sqrt.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.sqrt.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.exp2.f32(float) #1");
    let _ = writeln!(out, "declare float @llvm.log2.f32(float) #1");
    let _ = writeln!(out, "declare float @llvm.sin.f32(float) #1");
    let _ = writeln!(out, "declare float @llvm.cos.f32(float) #1");
    let _ = writeln!(out, "declare half @llvm.minnum.f16(half, half) #1");
    let _ = writeln!(out, "declare float @llvm.minnum.f32(float, float) #1");
    let _ = writeln!(out, "declare double @llvm.minnum.f64(double, double) #1");
    let _ = writeln!(out, "declare half @llvm.maxnum.f16(half, half) #1");
    let _ = writeln!(out, "declare float @llvm.maxnum.f32(float, float) #1");
    let _ = writeln!(out, "declare double @llvm.maxnum.f64(double, double) #1");
    let _ = writeln!(out, "declare i32 @llvm.smin.i32(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.smax.i32(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.umin.i32(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.umax.i32(i32, i32) #1");
    let _ = writeln!(out, "declare i32 @llvm.ctlz.i32(i32, i1 immarg) #1");
    let _ = writeln!(out, "declare i64 @llvm.ctlz.i64(i64, i1 immarg) #1");
    let _ = writeln!(out, "declare i32 @llvm.cttz.i32(i32, i1 immarg) #1");
    let _ = writeln!(out, "declare i64 @llvm.cttz.i64(i64, i1 immarg) #1");
    let _ = writeln!(out, "declare i32 @llvm.ctpop.i32(i32) #1");
    let _ = writeln!(out, "declare i64 @llvm.ctpop.i64(i64) #1");
    let _ = writeln!(out, "declare i32 @llvm.bitreverse.i32(i32) #1");
    let _ = writeln!(out, "declare i64 @llvm.bitreverse.i64(i64) #1");
    let _ = writeln!(out, "declare float @llvm.rint.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.rint.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.trunc.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.trunc.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.floor.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.floor.f64(double) #1");
    let _ = writeln!(out, "declare float @llvm.ceil.f32(float) #1");
    let _ = writeln!(out, "declare double @llvm.ceil.f64(double) #1");
    for intr in ["llvm.fptosi.sat", "llvm.fptoui.sat"] {
        for (flt_ll, flt_sfx) in [("float", "f32"), ("double", "f64")] {
            for int_ll in ["i8", "i16", "i32", "i64"] {
                let _ = writeln!(out, "declare {int_ll} @{intr}.{int_ll}.{flt_sfx}({flt_ll}) #1");
            }
        }
    }
    let _ = writeln!(
        out,
        "declare <2 x half> @llvm.fma.v2f16(<2 x half>, <2 x half>, <2 x half>) #1"
    );
    let _ = writeln!(out, "declare <2 x half> @llvm.fabs.v2f16(<2 x half>) #1");
    let _ = writeln!(
        out,
        "declare <2 x half> @llvm.minnum.v2f16(<2 x half>, <2 x half>) #1"
    );
    let _ = writeln!(
        out,
        "declare <2 x half> @llvm.maxnum.v2f16(<2 x half>, <2 x half>) #1"
    );
    let _ = writeln!(out, "declare i64 @llvm.readcyclecounter() #3");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.sdot4(i32, i32, i32, i1 immarg) #1");
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.udot4(i32, i32, i32, i1 immarg) #1");
    let _ = writeln!(
        out,
        "declare i32 @llvm.amdgcn.sudot4(i1 immarg, i32, i1 immarg, i32, i32, i1 immarg) #1"
    );
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.perm(i32, i32, i32) #1");
    let _ = writeln!(
        out,
        "declare i32 @llvm.amdgcn.update.dpp.i32(i32, i32, i32 immarg, i32 immarg, i32 immarg, i1 immarg) #4"
    );
    let _ = writeln!(out, "declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #4");
    let mut has_mma_f16 = false;
    let mut has_mma_bf16 = false;
    let mut has_mma_s8 = false;
    let mut has_mma_fp8 = [false; 4]; // [fp8_fp8, fp8_bf8, bf8_fp8, bf8_bf8]
    let mut used_mma_kinds: Vec<MmaSyncKind> = Vec::new();
    for k in &module.kernels {
        let iter_insts = k
            .insts
            .iter()
            .chain(k.funcs.iter().flat_map(|f| f.insts.iter()));
        for inst in iter_insts {
            if let IrOp::MmaSync { kind, .. } = &inst.op {
                if !used_mma_kinds.contains(kind) {
                    used_mma_kinds.push(*kind);
                }
                match kind {
                    MmaSyncKind::F32F16M16N8K16 => has_mma_f16 = true,
                    MmaSyncKind::F32Bf16M16N8K16 => has_mma_bf16 = true,
                    MmaSyncKind::S32S8M16N8K32 => has_mma_s8 = true,
                    MmaSyncKind::F32E4m3E4m3M16N8K32 => has_mma_fp8[0] = true,
                    MmaSyncKind::F32E4m3E5m2M16N8K32 => has_mma_fp8[1] = true,
                    MmaSyncKind::F32E5m2E4m3M16N8K32 => has_mma_fp8[2] = true,
                    MmaSyncKind::F32E5m2E5m2M16N8K32 => has_mma_fp8[3] = true,
                }
            }
        }
    }
    let bf_elem = match bf16_abi {
        Bf16OperandAbi::Bfloat => "bfloat",
        Bf16OperandAbi::I16 => "i16",
    };
    if target.native_wave_size() == 64 {
        if has_mma_f16 {
            let _ = writeln!(
                out,
                "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #1"
            );
        }
        if has_mma_bf16 {
            let _ = writeln!(
                out,
                "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x {bf_elem}>, <4 x {bf_elem}>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #1"
            );
        }
        if has_mma_s8 {
            let _ = writeln!(
                out,
                "declare <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64, i64, <4 x i32>, i32 immarg, i32 immarg, i32 immarg) #1"
            );
        }
        if matches!(target, IsaTarget::Gfx942 | IsaTarget::Gfx950) {
            for (flag, suffix) in [
                (has_mma_fp8[0], "fp8.fp8"),
                (has_mma_fp8[1], "fp8.bf8"),
                (has_mma_fp8[2], "bf8.fp8"),
                (has_mma_fp8[3], "bf8.bf8"),
            ] {
                if flag {
                    let _ = writeln!(
                        out,
                        "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.{suffix}(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #1"
                    );
                }
            }
        }
    } else if target.is_gfx11_family() {
        if has_mma_f16 {
            let _ = writeln!(
                out,
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<16 x half>, <16 x half>, <8 x float>) #1"
            );
        }
        if has_mma_bf16 {
            let _ = writeln!(
                out,
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<16 x {bf_elem}>, <16 x {bf_elem}>, <8 x float>) #1"
            );
        }
        if has_mma_s8 {
            let _ = writeln!(
                out,
                "declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 immarg, <4 x i32>, i1 immarg, <4 x i32>, <8 x i32>, i1 immarg) #1"
            );
        }
    } else if target.is_gfx12_family() {
        if has_mma_f16 {
            let _ = writeln!(
                out,
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<8 x half>, <8 x half>, <8 x float>) #1"
            );
        }
        if has_mma_bf16 {
            let _ = writeln!(
                out,
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<8 x {bf_elem}>, <8 x {bf_elem}>, <8 x float>) #1"
            );
        }
        if has_mma_s8 {
            let _ = writeln!(
                out,
                "declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 immarg, <2 x i32>, i1 immarg, <2 x i32>, <8 x i32>, i1 immarg) #1"
            );
        }
    }
    let _ = writeln!(out);

    // Self-contained AMDA math & quantization bitcode helpers
    emit_llvm_math_helpers(&mut out);

    // Emit unique module-scope `.global` (including `.attribute(.managed)`) symbols once.
    let mut emitted_globals: HashSet<String> = HashSet::new();
    for gv in module
        .kernels
        .iter()
        .flat_map(|k| k.global_vars.iter().chain(k.funcs.iter().flat_map(|f| f.global_vars.iter())))
    {
        if !emitted_globals.insert(gv.name.clone()) {
            continue;
        }
        let sym = sanitize_llvm_ident(&gv.name);
        let align = gv.align.max(1);
        let all_zero = gv.init_bytes.iter().all(|&b| b == 0);
        if all_zero {
            let _ = writeln!(
                out,
                "@{sym} = addrspace(1) global [{} x i8] zeroinitializer, align {align}",
                gv.size
            );
        } else {
            let _ = write!(out, "@{sym} = addrspace(1) global [{} x i8] [", gv.size);
            for (idx, b) in gv.init_bytes.iter().enumerate() {
                if idx > 0 {
                    let _ = write!(out, ", ");
                }
                let _ = write!(out, "i8 {b}");
            }
            let _ = writeln!(out, "], align {align}");
        }
    }
    if !emitted_globals.is_empty() {
        let _ = writeln!(out);
    }

    // Collect unique recursive helper functions across all kernels in the module.
    let mut emitted_funcs: Vec<&IrFunc> = Vec::new();
    let mut seen_func_names: HashSet<String> = HashSet::new();
    for k in &module.kernels {
        for f in &k.funcs {
            if seen_func_names.insert(f.name.clone()) {
                emitted_funcs.push(f);
            }
        }
    }
    let mut func_sigs: HashMap<String, (Vec<IrType>, Vec<IrType>)> = HashMap::new();
    for f in &emitted_funcs {
        func_sigs.insert(f.name.clone(), (f.params.clone(), f.ret_tys.clone()));
    }

    let mut custom_wg_attrs: Vec<WgAttrSpec> = Vec::new();
    let mut used_no_fine_grained_md = false;
    let mut attr_seq = 0usize;
    let enable_no_attrs = opts.block_dim.is_some();
    let spec_flat_wg = opts.block_dim.map(|[bx, by, bz]| {
        bx.saturating_mul(by).saturating_mul(bz).clamp(1, 1024)
    });
    let finalize_attr = |out: &mut String,
                         fn_start: usize,
                         placeholder: &str,
                         min_wg: u32,
                         max_wg: u32,
                         allow_no_attrs: bool,
                         extra_scan: &str,
                         attrs: &mut Vec<WgAttrSpec>| {
        let body = &out[fn_start..];
        let spec = WgAttrSpec {
            min_wg,
            max_wg,
            no_dispatch_ptr: allow_no_attrs
                && !body.contains("@llvm.amdgcn.dispatch.ptr()")
                && !extra_scan.contains("@llvm.amdgcn.dispatch.ptr()"),
            no_workitem_y: allow_no_attrs
                && !body.contains("@llvm.amdgcn.workitem.id.y()")
                && !extra_scan.contains("@llvm.amdgcn.workitem.id.y()"),
            no_workitem_z: allow_no_attrs
                && !body.contains("@llvm.amdgcn.workitem.id.z()")
                && !extra_scan.contains("@llvm.amdgcn.workitem.id.z()"),
        };
        let real_idx = find_or_push_wg_attr_spec(attrs, spec);
        let needle = format!("#{placeholder}");
        let repl = format!("#{real_idx}");
        let patched = body.replace(&needle, &repl);
        out.replace_range(fn_start.., &patched);
    };

    for kernel in &module.kernels {
        let (min_wg, max_wg) = match spec_flat_wg {
            Some(fw) => (fw, fw),
            None => (1, kernel.metadata.max_flat_workgroup_size.clamp(1, 1024)),
        };
        let placeholder = format!("__AMDA_ATTR_{attr_seq}__");
        attr_seq += 1;
        let fn_start = out.len();
        used_no_fine_grained_md |= emit_llvm_kernel_with_attr_token(
            &mut out,
            kernel,
            target,
            &placeholder,
            CompanionMode::Primary,
            bf16_abi,
            &func_sigs,
            opts.block_dim,
            false,
        );
        finalize_attr(
            &mut out,
            fn_start,
            &placeholder,
            min_wg,
            max_wg,
            enable_no_attrs && kernel.funcs.is_empty(),
            "",
            &mut custom_wg_attrs,
        );
    }
    if opts.block_dim.is_none() || opts.block_dim == Some([32, 1, 1]) {
        for kernel in &module.kernels {
            if is_wave64_warp_pack_eligible(kernel, target) {
                let placeholder = format!("__AMDA_ATTR_{attr_seq}__");
                attr_seq += 1;
                let fn_start = out.len();
                used_no_fine_grained_md |= emit_llvm_kernel_with_attr_token(
                    &mut out,
                    kernel,
                    target,
                    &placeholder,
                    CompanionMode::WarpPack64,
                    bf16_abi,
                    &func_sigs,
                    None,
                    false,
                );
                finalize_attr(
                    &mut out,
                    fn_start,
                    &placeholder,
                    64,
                    64,
                    enable_no_attrs && kernel.funcs.is_empty(),
                    "",
                    &mut custom_wg_attrs,
                );
            }
        }
    }
    if opts.block_dim.is_none() {
        for kernel in &module.kernels {
            if is_wg256_companion_eligible(kernel, target) {
                let placeholder = format!("__AMDA_ATTR_{attr_seq}__");
                attr_seq += 1;
                let fn_start = out.len();
                used_no_fine_grained_md |= emit_llvm_kernel_with_attr_token(
                    &mut out,
                    kernel,
                    target,
                    &placeholder,
                    CompanionMode::Wg256,
                    bf16_abi,
                    &func_sigs,
                    None,
                    false,
                );
                finalize_attr(
                    &mut out,
                    fn_start,
                    &placeholder,
                    1,
                    256,
                    false,
                    "",
                    &mut custom_wg_attrs,
                );
            }
        }
    }
    let mut emitted_tc_body = false;
    if opts.block_dim == Some([128, 1, 1]) {
        for kernel in &module.kernels {
            if !is_tc_coarsen_eligible(kernel, target) {
                continue;
            }
            emitted_tc_body = true;
            let k_flags = kernel_special_reg_flags(kernel);
            let body_sym = format!("@__amda_tc_body_{}", sanitize_llvm_ident(&kernel.name));
            let body_start = out.len();
            used_no_fine_grained_md |= emit_llvm_kernel_with_attr_token(
                &mut out,
                kernel,
                target,
                "__AMDA_TC_BODY_ATTR__",
                CompanionMode::TcBody,
                bf16_abi,
                &func_sigs,
                Some([128, 1, 1]),
                k_flags.uses_nctaid_x,
            );
            let tc_body_snapshot = out[body_start..].to_owned();
            let ro_params = detect_readonly_global_ptr_params(kernel);
            for (suffix, wg_size, cta_shift) in [(TC2_SUFFIX, 128u32, 1u32), (TC4_SUFFIX, 256u32, 2u32)] {
                let placeholder = format!("__AMDA_ATTR_{attr_seq}__");
                attr_seq += 1;
                let fn_start = out.len();
                let _ = write!(out, "define amdgpu_kernel void @{}{suffix}(", kernel.name);
                for (idx, p) in kernel.params.iter().enumerate() {
                    if idx > 0 {
                        let _ = write!(out, ", ");
                    }
                    if p.is_global_ptr {
                        if ro_params.get(idx).copied().unwrap_or(false) {
                            let _ = write!(out, "ptr addrspace(1) readonly %arg_{}", p.name);
                        } else {
                            let _ = write!(out, "ptr addrspace(1) %arg_{}", p.name);
                        }
                    } else if p.size > p.ty.byte_size() {
                        let align = p.align.max(1);
                        let _ = write!(
                            out,
                            "ptr addrspace(4) byref([{} x i8]) align {align} %arg_{}",
                            p.size, p.name
                        );
                    } else {
                        let _ = write!(out, "{} %arg_{}", p.ty.llvm_ty(), p.name);
                    }
                }
                let _ = writeln!(out, ") #{placeholder} {{");
                let _ = writeln!(out, "entry:");
                let _ = writeln!(out, "  %hw_wg = call i32 @llvm.amdgcn.workgroup.id.x()");
                let _ = writeln!(out, "  %hw_tid = call i32 @llvm.amdgcn.workitem.id.x()");
                let _ = writeln!(out, "  %wg_sh = shl i32 %hw_wg, {cta_shift}");
                let _ = writeln!(out, "  %half = lshr i32 %hw_tid, 6");
                let _ = writeln!(out, "  %cta = or i32 %wg_sh, %half");
                let _ = writeln!(out, "  %lane = and i32 %hw_tid, 63");
                let _ = writeln!(out, "  %tid1 = or i32 %lane, 64");
                if k_flags.uses_nctaid_x {
                    used_no_fine_grained_md = true;
                    let _ = writeln!(out, "  %dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()");
                    let _ = writeln!(out, "  %g_gep = getelementptr inbounds i8, ptr addrspace(4) %dp, i32 12");
                    let _ = writeln!(out, "  %grid_sz = load i32, ptr addrspace(4) %g_gep, align 4, !invariant.load !0");
                    let _ = writeln!(out, "  %nctaid = lshr i32 %grid_sz, 6");
                }
                let mut base_args = String::new();
                for (idx, p) in kernel.params.iter().enumerate() {
                    if idx > 0 {
                        base_args.push_str(", ");
                    }
                    if p.is_global_ptr {
                        let _ = write!(base_args, "ptr addrspace(1) %arg_{}", p.name);
                    } else if p.size > p.ty.byte_size() {
                        let _ = write!(base_args, "ptr addrspace(4) %arg_{}", p.name);
                    } else {
                        let _ = write!(base_args, "{} %arg_{}", p.ty.llvm_ty(), p.name);
                    }
                }
                let sep = if base_args.is_empty() { "" } else { ", " };
                let ncta_arg = if k_flags.uses_nctaid_x { ", i32 %nctaid" } else { "" };
                let _ = writeln!(out, "  call void {body_sym}({base_args}{sep}i32 %cta, i32 %lane{ncta_arg})");
                let _ = writeln!(out, "  call void {body_sym}({base_args}{sep}i32 %cta, i32 %tid1{ncta_arg})");
                let _ = writeln!(out, "  ret void");
                let _ = writeln!(out, "}}");
                let _ = writeln!(out);
                finalize_attr(
                    &mut out,
                    fn_start,
                    &placeholder,
                    wg_size,
                    wg_size,
                    true,
                    &tc_body_snapshot,
                    &mut custom_wg_attrs,
                );
            }
        }
    }
    let next_attr_base = 6 + custom_wg_attrs.len();
    let tc_body_idx = if emitted_tc_body {
        let idx = next_attr_base;
        out = out.replace("#__AMDA_TC_BODY_ATTR__", &format!("#{idx}"));
        Some(idx)
    } else {
        None
    };
    let fn_attr_idx = if emitted_funcs.is_empty() {
        None
    } else {
        let idx = next_attr_base + usize::from(tc_body_idx.is_some());
        for f in &emitted_funcs {
            emit_llvm_recursive_func(&mut out, f, target, idx, bf16_abi, &func_sigs);
        }
        Some(idx)
    };
    let mma_fb_attr_idx = if used_mma_kinds.is_empty() {
        None
    } else {
        let idx = next_attr_base + usize::from(tc_body_idx.is_some()) + usize::from(fn_attr_idx.is_some());
        for &kind in &used_mma_kinds {
            emit_mma_fb_helper(&mut out, kind, idx);
        }
        Some(idx)
    };

    let wave_feat = if target == IsaTarget::Gfx1030 {
        "+wavefrontsize32,-wavefrontsize64,-unaligned-access-mode"
    } else if target.native_wave_size() == 32 {
        "+wavefrontsize32,-wavefrontsize64"
    } else {
        "-wavefrontsize32,+wavefrontsize64"
    };

    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"1,1024\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    let _ = writeln!(out, "attributes #1 = {{ nocallback nofree nosync nounwind speculatable willreturn memory(none) }}");
    let _ = writeln!(out, "attributes #2 = {{ convergent nocallback nofree nounwind willreturn }}");
    let _ = writeln!(out, "attributes #3 = {{ nocallback nofree nosync nounwind willreturn }}");
    let _ = writeln!(
        out,
        "attributes #4 = {{ convergent nocallback nofree nosync nounwind willreturn memory(none) }}"
    );
    let _ = writeln!(
        out,
        "attributes #5 = {{ alwaysinline nocallback nofree nosync nounwind speculatable willreturn memory(none) \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" }}",
        target.as_str(),
        wave_feat
    );
    for (pos, spec) in custom_wg_attrs.iter().enumerate() {
        let attr_idx = 6 + pos;
        let mut extras = String::new();
        if spec.no_dispatch_ptr {
            extras.push_str(" \"amdgpu-no-dispatch-ptr\"");
        }
        if spec.no_workitem_y {
            extras.push_str(" \"amdgpu-no-workitem-id-y\"");
        }
        if spec.no_workitem_z {
            extras.push_str(" \"amdgpu-no-workitem-id-z\"");
        }
        let _ = writeln!(
            out,
            "attributes #{attr_idx} = {{ \"amdgpu-flat-work-group-size\"=\"{},{}\"{extras} \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
            spec.min_wg,
            spec.max_wg,
            target.as_str(),
            wave_feat
        );
    }
    if let Some(attr_idx) = tc_body_idx {
        // Never mark coarsened kernel bodies `memory(none)` or `speculatable`: they perform global loads/stores.
        let _ = writeln!(
            out,
            "attributes #{attr_idx} = {{ alwaysinline nounwind willreturn \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" }}",
            target.as_str(),
            wave_feat
        );
    }
    if let Some(attr_idx) = fn_attr_idx {
        // Recursive and outlined device functions must not carry `alwaysinline`.
        let _ = writeln!(
            out,
            "attributes #{attr_idx} = {{ noinline nounwind convergent \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" }}",
            target.as_str(),
            wave_feat
        );
    }
    if let Some(attr_idx) = mma_fb_attr_idx {
        // Shared cold scalar/sub-wave fallback for `mma.sync` (uses convergent `ds.bpermute`).
        let _ = writeln!(
            out,
            "attributes #{attr_idx} = {{ noinline cold convergent nounwind willreturn \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" }}",
            target.as_str(),
            wave_feat
        );
    }
    if used_no_fine_grained_md {
        let _ = writeln!(out, "\n!0 = !{{}}");
    }

    out
}

struct MmaChainState {
    kind: MmaSyncKind,
    dsts: [u32; 4],
    acc0_slot: String,
    acc1_slot: String,
    base_c_slot: String,
}

struct LlvmEmitter<'a> {
    out: &'a mut String,
    kernel: &'a IrKernel,
    target: IsaTarget,
    warp_pack64: bool,
    /// Kernel keeps `.shared` data beyond the LDS limit in VRAM ([`crate::lds_spill`]).
    lds_spill: bool,
    companion: CompanionMode,
    local_vec_n: Option<u32>,
    local_escaped: bool,
    pure_global_generic: bool,
    bf16_abi: Bf16OperandAbi,
    tmp_id: usize,
    bb_id: usize,
    ftz: Option<IrType>,
    ftz_inputs: bool,
    f32_flush: floating::F32Flush,
    /// Registers whose pending flush is applied when their bits are read.
    deferred: Vec<bool>,
    raw_reads: bool,
    block_terminated: bool,
    current_pc: u32,
    current_span_start_pc: Option<u32>,
    used_no_fine_grained_md: bool,
    needs_workgroup_fence_on_barrier: bool,
    reg_spaces: Vec<RegAddrSpace>,
    ptr_origins: Vec<Option<PtrOrigin>>,
    base_ptrs: HashMap<PtrOrigin, (String, String)>,
    func_sigs: &'a HashMap<String, (Vec<IrType>, Vec<IrType>)>,
    /// Entry-block allocas emitted for deferred CDNA Wave64 `mma.sync` K-chains (promoted by mem2reg).
    extra_entry_allocas: String,
    mma_chain_id: usize,
    active_mma_chains: Vec<MmaChainState>,
    block_full_wave: Option<String>,
    block_active_mask: Option<String>,
    entry_hw_lane: Option<String>,
    entry_ptx_lane: Option<String>,
    entry_subwarp_shift64: Option<String>,
    entry_wp_dyn_lds_stride: Option<String>,
    const_true_preds: HashSet<u32>,
    shfl_down_as_bfly_pcs: HashSet<u32>,
    spec_block_dim: Option<[u32; 3]>,
    tc_override: bool,
    lazy_reg_reads: Option<Vec<u32>>,
    func_ret_tys: Option<&'a [IrType]>,
    func_in_count: usize,
}

struct CdnaClusterGeom {
    m_hi: String,
    b_in_bounds: String,
    k_hi: String,
    s_sw: [[String; 2]; 2],
    bs_even: [String; 2],
    bs_odd: [String; 2],
    e_idx: String,
    dl_eff_even: [String; 4],
    dl_eff_odd: [String; 4],
}

type CdnaACacheEntry = ((MmaSyncKind, [u32; 4]), [String; 2]);

#[derive(Default)]
struct CdnaClusterCaches {
    a_cache: Vec<CdnaACacheEntry>,
    b_even_cache: Vec<([u32; 2], [String; 2])>,
    b_odd_cache: Vec<([u32; 2], [String; 2])>,
}

impl CdnaClusterCaches {
    fn invalidate_reg(&mut self, reg: u32) {
        self.a_cache.retain(|((_, k), _)| !k.contains(&reg));
        self.b_even_cache.retain(|(k, _)| !k.contains(&reg));
        self.b_odd_cache.retain(|(k, _)| !k.contains(&reg));
    }

    fn invalidate_regs(&mut self, regs: &[u32]) {
        for &r in regs {
            self.invalidate_reg(r);
        }
    }

    fn invalidate_op_writes(&mut self, op: &IrOp) {
        match op {
            IrOp::MmaSync { dsts, .. } => self.invalidate_regs(dsts),
            IrOp::Call { dsts, .. } => self.invalidate_regs(dsts),
            _ => {
                if let Some(d) = op_dst(op) {
                    self.invalidate_reg(d);
                }
            }
        }
    }
}

enum CdnaClusterChain {
    Single {
        kind: MmaSyncKind,
        dsts: [u32; 4],
        acc_sw0: String,
        acc_sw1: String,
        base_c: [String; 4],
    },
    Paired {
        kind: MmaSyncKind,
        dsts0: [u32; 4],
        dsts1: [u32; 4],
        acc_sw0: String,
        acc_sw1: String,
        base_c0: [String; 4],
        base_c1: [String; 4],
    },
}

impl CdnaClusterChain {
    fn overlaps_regs(&self, regs: &[u32]) -> bool {
        match self {
            Self::Single { dsts, .. } => dsts.iter().any(|r| regs.contains(r)),
            Self::Paired { dsts0, dsts1, .. } => {
                dsts0.iter().chain(dsts1.iter()).any(|r| regs.contains(r))
            }
        }
    }

    fn touches_op(&self, op: &IrOp) -> bool {
        match self {
            Self::Single { dsts, .. } => {
                op_reads_any_reg(op, dsts) || dsts.iter().any(|&r| op_writes_reg(op, r))
            }
            Self::Paired { dsts0, dsts1, .. } => {
                op_reads_any_reg(op, dsts0)
                    || op_reads_any_reg(op, dsts1)
                    || dsts0.iter().any(|&r| op_writes_reg(op, r))
                    || dsts1.iter().any(|&r| op_writes_reg(op, r))
            }
        }
    }
}

impl<'a> LlvmEmitter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        out: &'a mut String,
        kernel: &'a IrKernel,
        target: IsaTarget,
        companion: CompanionMode,
        local_vec_n: Option<u32>,
        local_escaped: bool,
        pure_global_generic: bool,
        bf16_abi: Bf16OperandAbi,
        needs_workgroup_fence_on_barrier: bool,
        reg_spaces: Vec<RegAddrSpace>,
        ptr_origins: Vec<Option<PtrOrigin>>,
        base_ptrs: HashMap<PtrOrigin, (String, String)>,
        func_sigs: &'a HashMap<String, (Vec<IrType>, Vec<IrType>)>,
        func_ret_tys: Option<&'a [IrType]>,
        func_in_count: usize,
    ) -> Self {
        Self {
            out,
            kernel,
            target,
            warp_pack64: companion == CompanionMode::WarpPack64,
            lds_spill: crate::lds_spill::is_lds_spill_kernel(kernel),
            companion,
            local_vec_n,
            local_escaped,
            pure_global_generic,
            bf16_abi,
            tmp_id: 0,
            bb_id: 0,
            ftz: None,
            ftz_inputs: false,
            f32_flush: floating::f32_flush(kernel, target),
            deferred: floating::deferred_flushes(kernel, target),
            raw_reads: false,
            block_terminated: false,
            current_pc: 0,
            current_span_start_pc: None,
            used_no_fine_grained_md: false,
            needs_workgroup_fence_on_barrier,
            reg_spaces,
            ptr_origins,
            base_ptrs,
            func_sigs,
            extra_entry_allocas: String::new(),
            mma_chain_id: 0,
            active_mma_chains: Vec::new(),
            block_full_wave: None,
            block_active_mask: None,
            entry_hw_lane: None,
            entry_ptx_lane: None,
            entry_subwarp_shift64: None,
            entry_wp_dyn_lds_stride: None,
            const_true_preds: HashSet::new(),
            shfl_down_as_bfly_pcs: HashSet::new(),
            spec_block_dim: None,
            tc_override: false,
            lazy_reg_reads: None,
            func_ret_tys,
            func_in_count,
        }
    }

    fn effective_wave_mode(&self) -> WaveMode {
        if self.warp_pack64 {
            WaveMode::EmulatedWave32OnWave64
        } else {
            self.kernel.wave_mode
        }
    }

    fn next_tmp(&mut self) -> String {
        self.tmp_id += 1;
        format!("%t{}", self.tmp_id)
    }

    fn next_bb(&mut self, prefix: &str) -> String {
        self.bb_id += 1;
        format!("{prefix}_{}", self.bb_id)
    }

    fn emit_return_inst(&mut self) {
        if let Some(rets) = self.func_ret_tys {
            match rets {
                [] => {
                    let _ = writeln!(self.out, "  ret void");
                }
                [ty] => {
                    let vreg = self.func_in_count as u32;
                    let (val, vty) = self.load_reg(vreg);
                    let coerced = self.coerce_val(&val, vty, *ty);
                    let _ = writeln!(self.out, "  ret {} {coerced}", ty.llvm_ty());
                }
                many => {
                    let agg_ty = llvm_ret_struct_ty(many);
                    let mut cur = "undef".to_owned();
                    for (i, ty) in many.iter().enumerate() {
                        let vreg = (self.func_in_count + i) as u32;
                        let (val, vty) = self.load_reg(vreg);
                        let coerced = self.coerce_val(&val, vty, *ty);
                        let next = self.next_tmp();
                        let _ = writeln!(
                            self.out,
                            "  {next} = insertvalue {agg_ty} {cur}, {} {coerced}, {i}",
                            ty.llvm_ty()
                        );
                        cur = next;
                    }
                    let _ = writeln!(self.out, "  ret {agg_ty} {cur}");
                }
            }
        } else {
            self.out.push_str(self.return_stmt());
        }
    }

    fn return_stmt(&self) -> &'static str {
        if self.lds_spill {
            crate::lds_spill::RETURN
        } else {
            "  ret void\n"
        }
    }

    fn ensure_open_block(&mut self) {
        if self.block_terminated {
            let lbl = self.next_bb("bb_dead");
            let _ = writeln!(self.out, "{lbl}:");
            self.block_terminated = false;
        }
    }

    fn reg_slot(reg: u32) -> String {
        format!("%reg_slot_{reg}")
    }

    fn reg_ty(&self, reg: u32) -> IrType {
        self.kernel
            .reg_types
            .get(reg as usize)
            .copied()
            .unwrap_or(IrType::U32)
    }

    fn load_reg(&mut self, reg: u32) -> (String, IrType) {
        let rty = self.reg_ty(reg);
        let tmp = self.next_tmp();
        let align = rty.byte_size().max(1);
        let slot = Self::reg_slot(reg);
        let _ = writeln!(
            self.out,
            "  {tmp} = load {}, ptr addrspace(5) {slot}, align {align}",
            rty.llvm_ty()
        );
        if self.deferred[reg as usize] && !self.raw_reads {
            return (self.flush(&tmp, rty), rty);
        }
        (tmp, rty)
    }

    fn store_reg(&mut self, reg: u32, val: &str, val_ty: IrType) {
        let dst_ty = self.reg_ty(reg);
        let flushed;
        let val = if self.ftz == Some(val_ty) && !self.deferred[reg as usize] {
            flushed = self.flush(val, val_ty);
            &flushed
        } else {
            val
        };
        let coerced = self.coerce_val(val, val_ty, dst_ty);
        let align = dst_ty.byte_size().max(1);
        let slot = Self::reg_slot(reg);
        let _ = writeln!(
            self.out,
            "  store {} {coerced}, ptr addrspace(5) {slot}, align {align}",
            dst_ty.llvm_ty()
        );
    }

    fn coerce_val(&mut self, val: &str, from: IrType, to: IrType) -> String {
        if from == to || from.llvm_ty() == to.llvm_ty() {
            return val.to_owned();
        }
        let tmp = self.next_tmp();
        // Float <-> same-width integer bitcasts or sub-32 integer conversion
        match (from, to) {
            (IrType::F32, IrType::U32 | IrType::I32) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast float {val} to i32");
                return tmp;
            }
            (IrType::U32 | IrType::I32, IrType::F32) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast i32 {val} to float");
                return tmp;
            }
            (IrType::F64, IrType::U64 | IrType::I64) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast double {val} to i64");
                return tmp;
            }
            (IrType::U64 | IrType::I64, IrType::F64) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast i64 {val} to double");
                return tmp;
            }
            (IrType::F16, IrType::U16 | IrType::I16) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast half {val} to i16");
                return tmp;
            }
            (IrType::Bf16, IrType::U16 | IrType::I16) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast bfloat {val} to i16");
                return tmp;
            }
            (IrType::U16 | IrType::I16, IrType::F16) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast i16 {val} to half");
                return tmp;
            }
            (IrType::U16 | IrType::I16, IrType::Bf16) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast i16 {val} to bfloat");
                return tmp;
            }
            (IrType::F16 | IrType::Bf16, IrType::U32 | IrType::I32) => {
                let b16 = self.next_tmp();
                let _ = writeln!(self.out, "  {b16} = bitcast {} {val} to i16", from.llvm_ty());
                let _ = writeln!(self.out, "  {tmp} = zext i16 {b16} to i32");
                return tmp;
            }
            (IrType::U32 | IrType::I32, IrType::F16 | IrType::Bf16) => {
                let tr = self.next_tmp();
                let _ = writeln!(self.out, "  {tr} = trunc i32 {val} to i16");
                let _ = writeln!(self.out, "  {tmp} = bitcast i16 {tr} to {}", to.llvm_ty());
                return tmp;
            }
            (IrType::U16 | IrType::I16, IrType::F32) => {
                let h = self.next_tmp();
                let _ = writeln!(self.out, "  {h} = bitcast i16 {val} to half");
                let _ = writeln!(self.out, "  {tmp} = fpext half {h} to float");
                return tmp;
            }
            (IrType::U16 | IrType::I16, IrType::F64) => {
                let h = self.next_tmp();
                let _ = writeln!(self.out, "  {h} = bitcast i16 {val} to half");
                let _ = writeln!(self.out, "  {tmp} = fpext half {h} to double");
                return tmp;
            }
            (IrType::F32, IrType::U16 | IrType::I16) => {
                let h = self.next_tmp();
                let _ = writeln!(self.out, "  {h} = fptrunc float {val} to half");
                let _ = writeln!(self.out, "  {tmp} = bitcast half {h} to i16");
                return tmp;
            }
            (IrType::F64, IrType::U16 | IrType::I16) => {
                let h = self.next_tmp();
                let _ = writeln!(self.out, "  {h} = fptrunc double {val} to half");
                let _ = writeln!(self.out, "  {tmp} = bitcast half {h} to i16");
                return tmp;
            }
            (IrType::F16, IrType::Bf16) | (IrType::Bf16, IrType::F16) => {
                let flt = self.next_tmp();
                let _ = writeln!(self.out, "  {flt} = fpext {} {val} to float", from.llvm_ty());
                let _ = writeln!(self.out, "  {tmp} = fptrunc float {flt} to {}", to.llvm_ty());
                return tmp;
            }
            _ => {}
        }

        if from == IrType::Pred && !to.is_float_ty() {
            let _ = writeln!(self.out, "  {tmp} = zext i1 {val} to {}", to.llvm_ty());
            return tmp;
        }
        if !from.is_float_ty() && to == IrType::Pred {
            let _ = writeln!(self.out, "  {tmp} = trunc {} {val} to i1", from.llvm_ty());
            return tmp;
        }
        if !from.is_float_ty() && !to.is_float_ty() {
            let fb = from.byte_size();
            let tb = to.byte_size();
            if fb < tb {
                let op = if from.is_signed_int_ty() { "sext" } else { "zext" };
                let _ = writeln!(
                    self.out,
                    "  {tmp} = {op} {} {val} to {}",
                    from.llvm_ty(),
                    to.llvm_ty()
                );
            } else {
                let _ = writeln!(
                    self.out,
                    "  {tmp} = trunc {} {val} to {}",
                    from.llvm_ty(),
                    to.llvm_ty()
                );
            }
            return tmp;
        }
        if from.is_float_ty() && to.is_float_ty() {
            let op = if from.byte_size() < to.byte_size() {
                "fpext"
            } else {
                "fptrunc"
            };
            let _ = writeln!(
                self.out,
                "  {tmp} = {op} {} {val} to {}",
                from.llvm_ty(),
                to.llvm_ty()
            );
            return tmp;
        }

        let _ = writeln!(
            self.out,
            "  ; fallback coerce {} -> {}",
            from.llvm_ty(),
            to.llvm_ty()
        );
        zero_literal(to)
    }

    fn eval_operand(&mut self, op: &IrOperand, expected_ty: IrType) -> String {
        let v = self.eval_operand_raw(op, expected_ty);
        if self.ftz_inputs && self.ftz == Some(expected_ty) {
            self.flush(&v, expected_ty)
        } else {
            v
        }
    }

    fn eval_operand_raw(&mut self, op: &IrOperand, expected_ty: IrType) -> String {
        match op {
            IrOperand::Reg(r) => {
                let (v, ty) = self.load_reg(*r);
                self.coerce_val(&v, ty, expected_ty)
            }
            IrOperand::ImmU64(v) => match expected_ty {
                IrType::F16 => {
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = fptrunc float {} to half",
                        format_llvm_f32(*v as f32)
                    );
                    tmp
                }
                IrType::Bf16 => {
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = fptrunc float {} to bfloat",
                        format_llvm_f32(*v as f32)
                    );
                    tmp
                }
                IrType::F32 => format_llvm_f32(*v as f32),
                IrType::F64 => format_llvm_f64(*v as f64),
                IrType::Pred => if (*v & 1) != 0 { "true" } else { "false" }.to_owned(),
                IrType::U8 | IrType::I8 => (*v as u8 as i8).to_string(),
                IrType::U16 | IrType::I16 => (*v as u16 as i16).to_string(),
                IrType::U32 | IrType::I32 => (*v as u32 as i32).to_string(),
                IrType::U64 | IrType::I64 => (*v as i64).to_string(),
            },
            IrOperand::ImmI64(v) => match expected_ty {
                IrType::F16 => {
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = fptrunc float {} to half",
                        format_llvm_f32(*v as f32)
                    );
                    tmp
                }
                IrType::Bf16 => {
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {tmp} = fptrunc float {} to bfloat",
                        format_llvm_f32(*v as f32)
                    );
                    tmp
                }
                IrType::F32 => format_llvm_f32(*v as f32),
                IrType::F64 => format_llvm_f64(*v as f64),
                IrType::Pred => if *v != 0 { "true" } else { "false" }.to_owned(),
                IrType::U8 | IrType::I8 => (*v as i8).to_string(),
                IrType::U16 | IrType::I16 => (*v as i16).to_string(),
                IrType::U32 | IrType::I32 => (*v as i32).to_string(),
                IrType::U64 | IrType::I64 => v.to_string(),
            },
            IrOperand::ImmF64(f) => {
                let raw = match expected_ty {
                    IrType::F16 => {
                        let tmp = self.next_tmp();
                        let _ = writeln!(self.out, "  {tmp} = fptrunc float {} to half", format_llvm_f32(*f as f32));
                        return tmp;
                    }
                    IrType::Bf16 => {
                        let tmp = self.next_tmp();
                        let _ = writeln!(self.out, "  {tmp} = fptrunc float {} to bfloat", format_llvm_f32(*f as f32));
                        return tmp;
                    }
                    IrType::F32 => format_llvm_f32(*f as f32),
                    IrType::F64 => format_llvm_f64(*f),
                    IrType::U8 | IrType::I8 => (*f as i8).to_string(),
                    IrType::U16 | IrType::I16 => (*f as i16).to_string(),
                    IrType::U32 | IrType::I32 => {
                        let bits = (*f as f32).to_bits() as i32;
                        bits.to_string()
                    }
                    IrType::U64 | IrType::I64 => (f.to_bits() as i64).to_string(),
                    IrType::Pred => if *f != 0.0 { "true" } else { "false" }.to_owned(),
                };
                raw
            }
            IrOperand::Special(sp) => {
                let mut val_i32 = self.emit_special(*sp);
                if *sp == SpecialReg::LaneId
                    && self.effective_wave_mode() == WaveMode::EmulatedWave32OnWave64
                {
                    let masked = self.next_tmp();
                    let _ = writeln!(self.out, "  {masked} = and i32 {val_i32}, 31");
                    val_i32 = masked;
                }
                self.coerce_val(&val_i32, IrType::U32, expected_ty)
            }
            IrOperand::Param(idx) => {
                if let Some(p) = self.kernel.params.get(*idx as usize) {
                    if p.is_global_ptr {
                        let tmp = self.next_tmp();
                        let _ = writeln!(
                            self.out,
                            "  {tmp} = ptrtoint ptr addrspace(1) %arg_{} to i64",
                            p.name
                        );
                        self.coerce_val(&tmp, IrType::U64, expected_ty)
                    } else if p.size > p.ty.byte_size() {
                        let tmp = self.next_tmp();
                        let _ = writeln!(
                            self.out,
                            "  {tmp} = ptrtoint ptr addrspace(4) %arg_{} to i64",
                            p.name
                        );
                        self.coerce_val(&tmp, IrType::U64, expected_ty)
                    } else {
                        self.coerce_val(&format!("%arg_{}", p.name), p.ty, expected_ty)
                    }
                } else {
                    zero_literal(expected_ty)
                }
            }
            IrOperand::SharedOffset(off) | IrOperand::LocalOffset(off) => {
                self.coerce_val(&off.to_string(), IrType::U32, expected_ty)
            }
            IrOperand::GlobalSymbol(idx) => {
                let sym = self
                    .kernel
                    .global_vars
                    .get(*idx as usize)
                    .map(|g| sanitize_llvm_ident(&g.name))
                    .unwrap_or_else(|| format!("__amda_missing_global_{idx}"));
                let tmp = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {tmp} = ptrtoint ptr addrspace(1) @{sym} to i64"
                );
                self.coerce_val(&tmp, IrType::U64, expected_ty)
            }
        }
    }

    fn reset_bb_caches(&mut self) {
        self.block_full_wave = None;
        self.block_active_mask = None;
    }

    fn get_or_emit_hw_lane(&mut self) -> String {
        if self.func_ret_tys.is_none() {
            if let Some(v) = &self.entry_hw_lane {
                return v.clone();
            }
            let name = "%__amda_hw_lane".to_owned();
            if self.target.native_wave_size() == 32 {
                let _ = writeln!(
                    self.extra_entry_allocas,
                    "  {name} = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)"
                );
            } else {
                let _ = writeln!(
                    self.extra_entry_allocas,
                    "  %__amda_hw_lane_lo = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)"
                );
                let _ = writeln!(
                    self.extra_entry_allocas,
                    "  {name} = call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 %__amda_hw_lane_lo)"
                );
            }
            self.entry_hw_lane = Some(name.clone());
            return name;
        }
        let tmp = self.next_tmp();
        if self.target.native_wave_size() == 32 {
            let _ = writeln!(
                self.out,
                "  {tmp} = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)"
            );
        } else {
            let lo = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {lo} = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)"
            );
            let _ = writeln!(
                self.out,
                "  {tmp} = call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 {lo})"
            );
        }
        tmp
    }

    fn get_or_emit_ptx_lane(&mut self) -> String {
        if self.func_ret_tys.is_none() {
            if let Some(v) = &self.entry_ptx_lane {
                return v.clone();
            }
            let hw = self.get_or_emit_hw_lane();
            let name = "%__amda_ptx_lane".to_owned();
            let _ = writeln!(self.extra_entry_allocas, "  {name} = and i32 {hw}, 31");
            self.entry_ptx_lane = Some(name.clone());
            return name;
        }
        let hw = self.get_or_emit_hw_lane();
        let tmp = self.next_tmp();
        let _ = writeln!(self.out, "  {tmp} = and i32 {hw}, 31");
        tmp
    }

    fn get_or_emit_subwarp_shift64(&mut self) -> String {
        if self.func_ret_tys.is_none() {
            if let Some(v) = &self.entry_subwarp_shift64 {
                return v.clone();
            }
            let hw = self.get_or_emit_hw_lane();
            let name = "%__amda_sw_sh64".to_owned();
            let _ = writeln!(self.extra_entry_allocas, "  %__amda_sw_sh32 = and i32 {hw}, 32");
            let _ = writeln!(
                self.extra_entry_allocas,
                "  {name} = zext i32 %__amda_sw_sh32 to i64"
            );
            self.entry_subwarp_shift64 = Some(name.clone());
            return name;
        }
        let hw = self.get_or_emit_hw_lane();
        let sh = self.next_tmp();
        let sh64 = self.next_tmp();
        let _ = writeln!(self.out, "  {sh} = and i32 {hw}, 32");
        let _ = writeln!(self.out, "  {sh64} = zext i32 {sh} to i64");
        sh64
    }

    fn get_or_emit_wp_dyn_lds_stride(&mut self) -> String {
        if let Some(v) = &self.entry_wp_dyn_lds_stride {
            return v.clone();
        }
        self.used_no_fine_grained_md = true;
        let name = "%__amda_wp_lds_stride".to_owned();
        let _ = writeln!(
            self.extra_entry_allocas,
            "  %__amda_wp_dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()"
        );
        let _ = writeln!(
            self.extra_entry_allocas,
            "  %__amda_wp_lds_gep = getelementptr inbounds i8, ptr addrspace(4) %__amda_wp_dp, i32 28"
        );
        let _ = writeln!(
            self.extra_entry_allocas,
            "  %__amda_wp_lds_tot = load i32, ptr addrspace(4) %__amda_wp_lds_gep, align 4, !invariant.load !0"
        );
        let _ = writeln!(
            self.extra_entry_allocas,
            "  {name} = lshr i32 %__amda_wp_lds_tot, 1"
        );
        self.entry_wp_dyn_lds_stride = Some(name.clone());
        name
    }

    fn get_or_emit_block_active_mask(&mut self) -> String {
        if let Some(v) = &self.block_active_mask {
            return v.clone();
        }
        let wave32 = self.kernel.metadata.wavefront_size == 32;
        let a32 = if wave32 {
            let tmp = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {tmp} = call i32 @llvm.amdgcn.ballot.i32(i1 true)"
            );
            tmp
        } else {
            let active64 = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {active64} = call i64 @llvm.amdgcn.ballot.i64(i1 true)"
            );
            let shifted = if self.effective_wave_mode() == WaveMode::EmulatedWave32OnWave64 {
                let sh64 = self.get_or_emit_subwarp_shift64();
                let s = self.next_tmp();
                let _ = writeln!(self.out, "  {s} = lshr i64 {active64}, {sh64}");
                s
            } else {
                active64
            };
            let t = self.next_tmp();
            let _ = writeln!(self.out, "  {t} = trunc i64 {shifted} to i32");
            t
        };
        self.block_active_mask = Some(a32.clone());
        a32
    }

    fn emit_barrier_llvm(&mut self) {
        if self.needs_workgroup_fence_on_barrier {
            let _ = writeln!(self.out, "  fence syncscope(\"workgroup\") release");
            let _ = writeln!(self.out, "  call void @llvm.amdgcn.s.barrier()");
            let _ = writeln!(self.out, "  fence syncscope(\"workgroup\") acquire");
        } else {
            // Drain all in-flight LDS writes (`ds_write_*`) before `s_barrier` so peer
            // wavefronts never read stale shared memory in multi-warp reductions, while
            // keeping `singlethread` IR fences so `SIMemoryLegalizer` never emits global
            // `buffer_inv` on epilogue-only global-store kernels.
            let wait_ds = if self.target.is_gfx12_family() {
                "s_wait_dscnt 0"
            } else {
                "s_waitcnt lgkmcnt(0)"
            };
            let _ = writeln!(self.out, "  fence syncscope(\"singlethread\") seq_cst");
            let _ = writeln!(
                self.out,
                "  call void asm sideeffect \"{wait_ds}\", \"~{{memory}}\"()"
            );
            let _ = writeln!(self.out, "  call void @llvm.amdgcn.s.barrier()");
            let _ = writeln!(
                self.out,
                "  call void asm sideeffect \"\", \"~{{memory}}\"()"
            );
            let _ = writeln!(self.out, "  fence syncscope(\"singlethread\") seq_cst");
        }
    }

    fn emit_special(&mut self, sp: SpecialReg) -> String {
        if self.tc_override {
            return match sp {
                SpecialReg::TidX => "%__amda_tc_tid".to_owned(),
                SpecialReg::TidY | SpecialReg::TidZ => "0".to_owned(),
                SpecialReg::CtaIdX => "%__amda_tc_cta".to_owned(),
                SpecialReg::CtaIdY | SpecialReg::CtaIdZ => "0".to_owned(),
                SpecialReg::NtidX => "128".to_owned(),
                SpecialReg::NtidY | SpecialReg::NtidZ => "1".to_owned(),
                SpecialReg::NctaIdX => "%__amda_tc_nctaid".to_owned(),
                SpecialReg::NctaIdY | SpecialReg::NctaIdZ => "1".to_owned(),
                SpecialReg::LaneId => self.get_or_emit_hw_lane(),
            };
        }
        if let Some([bx, by, bz]) = self.spec_block_dim {
            match sp {
                SpecialReg::NtidX => return bx.to_string(),
                SpecialReg::NtidY => return by.to_string(),
                SpecialReg::NtidZ => return bz.to_string(),
                SpecialReg::TidY if by == 1 => return "0".to_owned(),
                SpecialReg::TidZ if bz == 1 => return "0".to_owned(),
                SpecialReg::NctaIdX | SpecialReg::NctaIdY | SpecialReg::NctaIdZ => {
                    let (grid_off, dim) = match sp {
                        SpecialReg::NctaIdX => (12, bx),
                        SpecialReg::NctaIdY => (16, by),
                        _ => (20, bz),
                    };
                    let dp = self.next_tmp();
                    let g_gep = self.next_tmp();
                    let grid_sz = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {dp} = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {g_gep} = getelementptr inbounds i8, ptr addrspace(4) {dp}, i32 {grid_off}"
                    );
                    self.used_no_fine_grained_md = true;
                    let _ = writeln!(
                        self.out,
                        "  {grid_sz} = load i32, ptr addrspace(4) {g_gep}, align 4, !invariant.load !0"
                    );
                    if dim <= 1 {
                        return grid_sz;
                    }
                    let tmp = self.next_tmp();
                    if dim.is_power_of_two() {
                        let _ = writeln!(
                            self.out,
                            "  {tmp} = lshr i32 {grid_sz}, {}",
                            dim.trailing_zeros()
                        );
                    } else {
                        let _ = writeln!(self.out, "  {tmp} = udiv i32 {grid_sz}, {dim}");
                    }
                    return tmp;
                }
                _ => {}
            }
        }
        if self.warp_pack64 {
            match sp {
                SpecialReg::TidX => {
                    let hw = self.next_tmp();
                    let tmp = self.next_tmp();
                    let _ = writeln!(self.out, "  {hw} = call i32 @llvm.amdgcn.workitem.id.x()");
                    let _ = writeln!(self.out, "  {tmp} = and i32 {hw}, 31");
                    return tmp;
                }
                SpecialReg::NtidX => return "32".to_owned(),
                SpecialReg::CtaIdX => {
                    let hw_wg = self.next_tmp();
                    let hw_tid = self.next_tmp();
                    let wg2 = self.next_tmp();
                    let half = self.next_tmp();
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {hw_wg} = call i32 @llvm.amdgcn.workgroup.id.x()"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {hw_tid} = call i32 @llvm.amdgcn.workitem.id.x()"
                    );
                    let _ = writeln!(self.out, "  {wg2} = shl i32 {hw_wg}, 1");
                    let _ = writeln!(self.out, "  {half} = lshr i32 {hw_tid}, 5");
                    let _ = writeln!(self.out, "  {tmp} = or i32 {wg2}, {half}");
                    return tmp;
                }
                SpecialReg::NctaIdX => {
                    let dp = self.next_tmp();
                    let g_gep = self.next_tmp();
                    let grid_sz = self.next_tmp();
                    let tmp = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {dp} = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {g_gep} = getelementptr inbounds i8, ptr addrspace(4) {dp}, i32 12"
                    );
                    self.used_no_fine_grained_md = true;
                    let _ = writeln!(
                        self.out,
                        "  {grid_sz} = load i32, ptr addrspace(4) {g_gep}, align 4, !invariant.load !0"
                    );
                    let _ = writeln!(self.out, "  {tmp} = lshr i32 {grid_sz}, 5");
                    return tmp;
                }
                _ => {}
            }
        }
        let tmp = self.next_tmp();
        match sp {
            SpecialReg::TidX => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workitem.id.x()");
            }
            SpecialReg::TidY => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workitem.id.y()");
            }
            SpecialReg::TidZ => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workitem.id.z()");
            }
            SpecialReg::CtaIdX => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workgroup.id.x()");
            }
            SpecialReg::CtaIdY => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workgroup.id.y()");
            }
            SpecialReg::CtaIdZ => {
                let _ = writeln!(self.out, "  {tmp} = call i32 @llvm.amdgcn.workgroup.id.z()");
            }
            SpecialReg::NtidX | SpecialReg::NtidY | SpecialReg::NtidZ => {
                let byte_off = match sp {
                    SpecialReg::NtidX => 4,
                    SpecialReg::NtidY => 6,
                    _ => 8,
                };
                let dp = self.next_tmp();
                let gep = self.next_tmp();
                let w16 = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {dp} = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()"
                );
                let _ = writeln!(
                    self.out,
                    "  {gep} = getelementptr inbounds i8, ptr addrspace(4) {dp}, i32 {byte_off}"
                );
                self.used_no_fine_grained_md = true;
                let _ = writeln!(
                    self.out,
                    "  {w16} = load i16, ptr addrspace(4) {gep}, align 2, !invariant.load !0"
                );
                let _ = writeln!(self.out, "  {tmp} = zext i16 {w16} to i32");
            }
            SpecialReg::NctaIdX | SpecialReg::NctaIdY | SpecialReg::NctaIdZ => {
                let (grid_off, wg_off) = match sp {
                    SpecialReg::NctaIdX => (12, 4),
                    SpecialReg::NctaIdY => (16, 6),
                    _ => (20, 8),
                };
                let dp = self.next_tmp();
                let g_gep = self.next_tmp();
                let grid_sz = self.next_tmp();
                let w_gep = self.next_tmp();
                let w16 = self.next_tmp();
                let wg_sz = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {dp} = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()"
                );
                let _ = writeln!(
                    self.out,
                    "  {g_gep} = getelementptr inbounds i8, ptr addrspace(4) {dp}, i32 {grid_off}"
                );
                self.used_no_fine_grained_md = true;
                let _ = writeln!(
                    self.out,
                    "  {grid_sz} = load i32, ptr addrspace(4) {g_gep}, align 4, !invariant.load !0"
                );
                let _ = writeln!(
                    self.out,
                    "  {w_gep} = getelementptr inbounds i8, ptr addrspace(4) {dp}, i32 {wg_off}"
                );
                let _ = writeln!(
                    self.out,
                    "  {w16} = load i16, ptr addrspace(4) {w_gep}, align 2, !invariant.load !0"
                );
                let _ = writeln!(self.out, "  {wg_sz} = zext i16 {w16} to i32");
                let _ = writeln!(self.out, "  {tmp} = udiv i32 {grid_sz}, {wg_sz}");
            }
            SpecialReg::LaneId => {
                return self.get_or_emit_hw_lane();
            }
        }
        tmp
    }

    fn emit_inst(&mut self, inst: &IrInst) {
        // Labels open a new block unconditionally
        if let IrOp::Label(lbl) = &inst.op {
            self.flush_all_mma_chains();
            self.reset_bb_caches();
            let clean = sanitize_llvm_ident(lbl);
            if !self.block_terminated {
                let _ = writeln!(self.out, "  br label %{clean}");
            }
            let _ = writeln!(self.out, "{clean}:");
            self.block_terminated = false;
            return;
        }

        self.ensure_open_block();

        // Branch handles its own predicate directly via `br i1`
        if let IrOp::Branch(lbl) = &inst.op {
            self.flush_all_mma_chains();
            self.reset_bb_caches();
            let clean = sanitize_llvm_ident(lbl);
            if let Some(pg) = inst.pred {
                let (p_val, p_ty) = self.load_reg(pg.reg);
                let cond = self.coerce_val(&p_val, p_ty, IrType::Pred);
                let cont = self.next_bb("bb_cont");
                if pg.negated {
                    let _ = writeln!(
                        self.out,
                        "  br i1 {cond}, label %{cont}, label %{clean}"
                    );
                } else {
                    let _ = writeln!(
                        self.out,
                        "  br i1 {cond}, label %{clean}, label %{cont}"
                    );
                }
                let _ = writeln!(self.out, "{cont}:");
                self.block_terminated = false;
            } else {
                let _ = writeln!(self.out, "  br label %{clean}");
                self.block_terminated = true;
            }
            return;
        }

        if inst.pred.is_some() {
            self.flush_all_mma_chains();
            self.reset_bb_caches();
        } else if !matches!(inst.op, IrOp::MmaSync { .. }) {
            if matches!(
                inst.op,
                IrOp::Barrier | IrOp::MemBar | IrOp::Return | IrOp::Call { .. }
            ) {
                self.flush_all_mma_chains();
                self.reset_bb_caches();
            } else {
                self.flush_mma_chains_touching_op(&inst.op);
            }
        }

        self.emit_predicated(inst.pred, |this| this.emit_op(&inst.op));
    }

    fn emit_predicated(&mut self, pred: Option<IrPredGuard>, f: impl FnOnce(&mut Self)) {
        // Predicated non-branch instruction: emit conditional then/merge blocks
        let merge_lbl = if let Some(pg) = pred {
            let (p_val, p_ty) = self.load_reg(pg.reg);
            let cond = self.coerce_val(&p_val, p_ty, IrType::Pred);
            let then_lbl = self.next_bb("bb_pred_then");
            let merge = self.next_bb("bb_pred_merge");
            if pg.negated {
                let _ = writeln!(
                    self.out,
                    "  br i1 {cond}, label %{merge}, label %{then_lbl}"
                );
            } else {
                let _ = writeln!(
                    self.out,
                    "  br i1 {cond}, label %{then_lbl}, label %{merge}"
                );
            }
            let _ = writeln!(self.out, "{then_lbl}:");
            Some(merge)
        } else {
            None
        };

        f(self);

        if let Some(merge) = merge_lbl {
            if !self.block_terminated {
                let _ = writeln!(self.out, "  br label %{merge}");
            }
            let _ = writeln!(self.out, "{merge}:");
            self.block_terminated = false;
        }
    }

    // Keep the two memory operations in separate blocks. Selecting a
    // pointer would reintroduce a flat scratch access on targets with tagged local pointers.
    fn resolved_mem_space(&self, space: AddressSpace, base: &IrOperand) -> AddressSpace {
        if space != AddressSpace::Generic {
            return space;
        }
        if self.pure_global_generic {
            return AddressSpace::Global;
        }
        let is_known_global = match base {
            IrOperand::GlobalSymbol(_) => true,
            IrOperand::Param(p) => self
                .kernel
                .params
                .get(*p as usize)
                .is_some_and(|pm| pm.is_global_ptr),
            IrOperand::Reg(r) => {
                self.reg_spaces.get(*r as usize).copied() == Some(RegAddrSpace::Global)
            }
            _ => false,
        };
        if is_known_global {
            AddressSpace::Global
        } else {
            AddressSpace::Generic
        }
    }

    fn emit_memory(
        &mut self,
        space: AddressSpace,
        base: &IrOperand,
        offset: i64,
        access: impl Fn(&mut Self, String, &str),
    ) {
        let eff_space = self.resolved_mem_space(space, base);
        if eff_space != AddressSpace::Generic || self.kernel.private_bytes == 0 || !self.local_escaped
        {
            let (ptr, ty) = self.emit_addr_ptr(eff_space, base, offset);
            access(self, ptr, ty);
            return;
        }

        let addr = self.eval_operand(base, IrType::U64);
        let eff_addr = if offset != 0 {
            let t = self.next_tmp();
            let _ = writeln!(self.out, "  {t} = add i64 {addr}, {offset}");
            t
        } else {
            addr
        };
        let local = self.next_tmp();
        let private_bb = self.next_bb("private");
        let global_bb = self.next_bb("global");
        let done = self.next_bb("mem_done");
        let _ = writeln!(
            self.out,
            "  {local} = icmp uge i64 {eff_addr}, {LOCAL_APERTURE_MIN}"
        );
        let _ = writeln!(
            self.out,
            "  br i1 {local}, label %{private_bb}, label %{global_bb}"
        );
        for (label, segment) in [
            (private_bb, AddressSpace::Private),
            (global_bb, AddressSpace::Global),
        ] {
            let _ = writeln!(self.out, "{label}:");
            // Private addressing truncates to the frame offset.
            let (ptr, ty) = self.emit_addr_ptr(segment, base, offset);
            access(self, ptr, ty);
            let _ = writeln!(self.out, "  br label %{done}");
        }
        let _ = writeln!(self.out, "{done}:");
    }

    fn emit_op(&mut self, op: &IrOp) {
        let raw_reads = self.raw_reads;
        self.raw_reads |= floating::passes_deferred(op, &self.deferred);
        self.emit_op_body(op);
        self.raw_reads = raw_reads;
    }

    fn emit_op_body(&mut self, op: &IrOp) {
        match op {
            IrOp::Label(_) | IrOp::Branch(_) => {}
            IrOp::LoadParam {
                dst,
                ty,
                param_idx,
                offset,
            } => {
                if let Some(param) = self.kernel.params.get(*param_idx as usize) {
                    if *offset == 0 && param.size <= param.ty.byte_size() {
                        if param.is_global_ptr {
                            let tmp = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {tmp} = ptrtoint ptr addrspace(1) %arg_{} to i64",
                                param.name
                            );
                            let coerced = self.coerce_val(&tmp, IrType::U64, *ty);
                            self.store_reg(*dst, &coerced, *ty);
                        } else {
                            let arg_name = format!("%arg_{}", param.name);
                            let coerced = self.coerce_val(&arg_name, param.ty, *ty);
                            self.store_reg(*dst, &coerced, *ty);
                        }
                    } else if param.size > param.ty.byte_size() {
                        let gep = self.next_tmp();
                        let loaded = self.next_tmp();
                        let lt = ty.llvm_ty();
                        let _ = writeln!(
                            self.out,
                            "  {gep} = getelementptr inbounds i8, ptr addrspace(4) %arg_{}, i32 {offset}",
                            param.name
                        );
                        let _ = writeln!(
                            self.out,
                            "  {loaded} = load {lt}, ptr addrspace(4) {gep}, align 1"
                        );
                        self.store_reg(*dst, &loaded, *ty);
                    } else {
                        let gep = self.next_tmp();
                        let loaded = self.next_tmp();
                        let lt = ty.llvm_ty();
                        let _ = writeln!(
                            self.out,
                            "  {gep} = getelementptr i8, ptr addrspace(5) %param_slot_{param_idx}, i32 {offset}"
                        );
                        let _ = writeln!(
                            self.out,
                            "  {loaded} = load {lt}, ptr addrspace(5) {gep}, align 1"
                        );
                        self.store_reg(*dst, &loaded, *ty);
                    }
                }
            }
            IrOp::CvtaToGlobal { dst, src } | IrOp::CvtaToShared { dst, src } => {
                let val = self.eval_operand(src, IrType::U64);
                self.store_reg(*dst, &val, IrType::U64);
            }
            IrOp::Mov { dst, ty, src } => {
                let val = self.eval_operand(src, *ty);
                self.store_reg(*dst, &val, *ty);
            }
            IrOp::Cvt {
                dst,
                dst_ty,
                src_ty,
                src,
            } => {
                let s = self.eval_operand(src, *src_ty);
                let res = self.emit_cvt(*dst_ty, *src_ty, &s);
                self.store_reg(*dst, &res, *dst_ty);
            }
            IrOp::Neg { dst, ty, src } => {
                let s = self.eval_operand(src, *ty);
                let tmp = self.next_tmp();
                if ty.is_float_ty() {
                    let _ = writeln!(self.out, "  {tmp} = fneg {} {s}", ty.llvm_ty());
                } else {
                    let _ = writeln!(self.out, "  {tmp} = sub {} 0, {s}", ty.llvm_ty());
                }
                self.store_reg(*dst, &tmp, *ty);
            }
            IrOp::Abs { dst, ty, src } => {
                let s = self.eval_operand(src, *ty);
                let tmp = self.next_tmp();
                match ty {
                    IrType::F16 => {
                        let _ = writeln!(self.out, "  {tmp} = call half @llvm.fabs.f16(half {s})");
                    }
                    IrType::Bf16 => {
                        let bi = self.next_tmp();
                        let masked = self.next_tmp();
                        let _ = writeln!(self.out, "  {bi} = bitcast bfloat {s} to i16");
                        let _ = writeln!(self.out, "  {masked} = and i16 {bi}, 32767");
                        let _ = writeln!(self.out, "  {tmp} = bitcast i16 {masked} to bfloat");
                    }
                    IrType::F32 => {
                        let _ = writeln!(self.out, "  {tmp} = call float @llvm.fabs.f32(float {s})");
                    }
                    IrType::F64 => {
                        let _ = writeln!(self.out, "  {tmp} = call double @llvm.fabs.f64(double {s})");
                    }
                    _ => {
                        let neg = self.next_tmp();
                        let cond = self.next_tmp();
                        let lt = ty.llvm_ty();
                        let _ = writeln!(self.out, "  {neg} = sub {lt} 0, {s}");
                        let _ = writeln!(self.out, "  {cond} = icmp slt {lt} {s}, 0");
                        let _ = writeln!(
                            self.out,
                            "  {tmp} = select i1 {cond}, {lt} {neg}, {lt} {s}"
                        );
                    }
                }
                self.store_reg(*dst, &tmp, *ty);
            }
            IrOp::Bin {
                op,
                dst,
                ty,
                lhs,
                rhs,
            } => {
                if *op == BinOp::MulWide {
                    let l_in = self.eval_operand(lhs, *ty);
                    let r_in = self.eval_operand(rhs, *ty);
                    let src_llvm = ty.llvm_ty();
                    let (dst_ty, ext_op) = mul_wide_dst_spec(*ty);
                    let dst_llvm = dst_ty.llvm_ty();
                    let lw = self.next_tmp();
                    let rw = self.next_tmp();
                    let res = self.next_tmp();
                    let _ = writeln!(self.out, "  {lw} = {ext_op} {src_llvm} {l_in} to {dst_llvm}");
                    let _ = writeln!(self.out, "  {rw} = {ext_op} {src_llvm} {r_in} to {dst_llvm}");
                    let _ = writeln!(self.out, "  {res} = mul {dst_llvm} {lw}, {rw}");
                    self.store_reg(*dst, &res, dst_ty);
                    return;
                }

                let l = self.eval_operand(lhs, *ty);
                let r = self.eval_operand(rhs, *ty);
                let lt = ty.llvm_ty();
                let res = self.next_tmp();
                if matches!(op, BinOp::Min | BinOp::Max) {
                    let is_min = *op == BinOp::Min;
                    match ty {
                        IrType::F16 => {
                            let intr = if is_min { "@llvm.minnum.f16" } else { "@llvm.maxnum.f16" };
                            let _ = writeln!(self.out, "  {res} = call half {intr}(half {l}, half {r})");
                        }
                        IrType::Bf16 => {
                            let intr = if is_min { "@llvm.minnum.f32" } else { "@llvm.maxnum.f32" };
                            let lf = self.next_tmp();
                            let rf = self.next_tmp();
                            let mf = self.next_tmp();
                            let _ = writeln!(self.out, "  {lf} = fpext bfloat {l} to float");
                            let _ = writeln!(self.out, "  {rf} = fpext bfloat {r} to float");
                            let _ = writeln!(self.out, "  {mf} = call float {intr}(float {lf}, float {rf})");
                            let _ = writeln!(self.out, "  {res} = fptrunc float {mf} to bfloat");
                        }
                        IrType::F32 => {
                            let intr = if is_min { "@llvm.minnum.f32" } else { "@llvm.maxnum.f32" };
                            let _ = writeln!(self.out, "  {res} = call float {intr}(float {l}, float {r})");
                        }
                        IrType::F64 => {
                            let intr = if is_min { "@llvm.minnum.f64" } else { "@llvm.maxnum.f64" };
                            let _ = writeln!(self.out, "  {res} = call double {intr}(double {l}, double {r})");
                        }
                        IrType::I64 | IrType::U64 => {
                            let pred = match (is_min, ty.is_signed_int_ty()) {
                                (true, true) => "slt",
                                (true, false) => "ult",
                                (false, true) => "sgt",
                                (false, false) => "ugt",
                            };
                            let cmp = self.next_tmp();
                            let _ = writeln!(self.out, "  {cmp} = icmp {pred} i64 {l}, {r}");
                            let _ = writeln!(self.out, "  {res} = select i1 {cmp}, i64 {l}, i64 {r}");
                        }
                        _ => {
                            let intr = match (is_min, ty.is_signed_int_ty()) {
                                (true, true) => "@llvm.smin.i32",
                                (true, false) => "@llvm.umin.i32",
                                (false, true) => "@llvm.smax.i32",
                                (false, false) => "@llvm.umax.i32",
                            };
                            let l32 = self.coerce_val(&l, *ty, IrType::U32);
                            let r32 = self.coerce_val(&r, *ty, IrType::U32);
                            let r_i32 = self.next_tmp();
                            let _ = writeln!(self.out, "  {r_i32} = call i32 {intr}(i32 {l32}, i32 {r32})");
                            self.store_reg(*dst, &r_i32, IrType::U32);
                            return;
                        }
                    }
                    self.store_reg(*dst, &res, *ty);
                    return;
                }
                if !ty.is_float_ty() && matches!(op, BinOp::Shl | BinOp::Shr) {
                    let bw = ty.byte_size() * 8;
                    let max_sh = bw - 1;
                    let oob = self.next_tmp();
                    let clamped_amt = self.next_tmp();
                    let _ = writeln!(self.out, "  {oob} = icmp uge {lt} {r}, {bw}");
                    let _ = writeln!(
                        self.out,
                        "  {clamped_amt} = select i1 {oob}, {lt} {max_sh}, {lt} {r}"
                    );
                    if *op == BinOp::Shr && ty.is_signed_int_ty() {
                        let _ = writeln!(self.out, "  {res} = ashr {lt} {l}, {clamped_amt}");
                    } else {
                        let raw_sh = self.next_tmp();
                        let sh_op = if *op == BinOp::Shl { "shl" } else { "lshr" };
                        let _ = writeln!(self.out, "  {raw_sh} = {sh_op} {lt} {l}, {clamped_amt}");
                        let _ = writeln!(self.out, "  {res} = select i1 {oob}, {lt} 0, {lt} {raw_sh}");
                    }
                    self.store_reg(*dst, &res, *ty);
                    return;
                }
                let instr = match (op, ty.is_float_ty(), ty.is_signed_int_ty()) {
                    (BinOp::Add, true, _) => "fadd",
                    (BinOp::Add, false, _) => "add",
                    (BinOp::Sub, true, _) => "fsub",
                    (BinOp::Sub, false, _) => "sub",
                    (BinOp::Mul, true, _) => "fmul",
                    (BinOp::Mul, false, _) => "mul",
                    (BinOp::Div, true, _) => "fdiv",
                    (BinOp::Div, false, true) => "sdiv",
                    (BinOp::Div, false, false) => "udiv",
                    (BinOp::Rem, true, _) => "frem",
                    (BinOp::Rem, false, true) => "srem",
                    (BinOp::Rem, false, false) => "urem",
                    (BinOp::Shl, false, _) => "shl",
                    (BinOp::Shr, false, true) => "ashr",
                    (BinOp::Shr, false, false) => "lshr",
                    (BinOp::And, false, _) => "and",
                    (BinOp::Or, false, _) => "or",
                    (BinOp::Xor, false, _) => "xor",
                    _ => "add",
                };
                if *op == BinOp::Div && *ty == IrType::F32 {
                    let _ = writeln!(self.out, "  {res} = fdiv arcp afn float {l}, {r}");
                } else {
                    let _ = writeln!(self.out, "  {res} = {instr} {lt} {l}, {r}");
                }
                self.store_reg(*dst, &res, *ty);
            }
            IrOp::UnaryMath { op, dst, ty, src } => {
                let is_f16 = *ty == IrType::F16;
                let is_bf16 = *ty == IrType::Bf16;
                let use_f64 = *ty == IrType::F64;
                let s = if use_f64 {
                    self.eval_operand(src, IrType::F64)
                } else if is_f16 || is_bf16 {
                    let s16 = self.eval_operand(src, *ty);
                    let sf = self.next_tmp();
                    let _ = writeln!(self.out, "  {sf} = fpext {} {s16} to float", ty.llvm_ty());
                    sf
                } else {
                    self.eval_operand(src, IrType::F32)
                };
                let res = self.next_tmp();
                let out_ty = if use_f64 { IrType::F64 } else { IrType::F32 };
                match (op, use_f64) {
                    (UnaryMathOp::Rcp, false) => {
                        let _ = writeln!(self.out, "  {res} = fdiv arcp afn float 1.0, {s}");
                    }
                    (UnaryMathOp::Rcp, true) => {
                        let _ = writeln!(self.out, "  {res} = fdiv double 1.0, {s}");
                    }
                    (UnaryMathOp::Sqrt, false) => {
                        let _ = writeln!(self.out, "  {res} = call afn float @llvm.sqrt.f32(float {s})");
                    }
                    (UnaryMathOp::Sqrt, true) => {
                        let _ = writeln!(self.out, "  {res} = call double @llvm.sqrt.f64(double {s})");
                    }
                    (UnaryMathOp::Rsqrt, false) => {
                        let _ = writeln!(self.out, "  {res} = call afn float @__amda_rsqrt_f32(float {s})");
                    }
                    (UnaryMathOp::Rsqrt, true) => {
                        let sq = self.next_tmp();
                        let _ = writeln!(self.out, "  {sq} = call double @llvm.sqrt.f64(double {s})");
                        let _ = writeln!(self.out, "  {res} = fdiv double 1.0, {sq}");
                    }
                    (UnaryMathOp::Ex2, _) => {
                        let sf = if use_f64 {
                            let t = self.next_tmp();
                            let _ = writeln!(self.out, "  {t} = fptrunc double {s} to float");
                            t
                        } else {
                            s
                        };
                        let _ = writeln!(self.out, "  {res} = call afn float @llvm.exp2.f32(float {sf})");
                    }
                    (UnaryMathOp::Lg2, _) => {
                        let sf = if use_f64 {
                            let t = self.next_tmp();
                            let _ = writeln!(self.out, "  {t} = fptrunc double {s} to float");
                            t
                        } else {
                            s
                        };
                        let _ = writeln!(self.out, "  {res} = call afn float @llvm.log2.f32(float {sf})");
                    }
                    (UnaryMathOp::Sin, _) => {
                        let _ = writeln!(self.out, "  {res} = call afn float @llvm.sin.f32(float {s})");
                    }
                    (UnaryMathOp::Cos, _) => {
                        let _ = writeln!(self.out, "  {res} = call afn float @llvm.cos.f32(float {s})");
                    }
                    (UnaryMathOp::Tanh, _) => {
                        let _ = writeln!(self.out, "  {res} = call float @__amda_tanh_f32(float {s})");
                    }
                }
                if is_f16 || is_bf16 {
                    let h = self.next_tmp();
                    let _ = writeln!(self.out, "  {h} = fptrunc float {res} to {}", ty.llvm_ty());
                    self.store_reg(*dst, &h, *ty);
                } else if matches!(
                    op,
                    UnaryMathOp::Ex2
                        | UnaryMathOp::Lg2
                        | UnaryMathOp::Sin
                        | UnaryMathOp::Cos
                        | UnaryMathOp::Tanh
                ) {
                    self.store_reg(*dst, &res, IrType::F32);
                } else {
                    self.store_reg(*dst, &res, out_ty);
                }
            }
            IrOp::Bfe {
                dst,
                signed,
                src,
                pos,
                len,
            } => {
                let dst_reg_ty = self
                    .kernel
                    .reg_types
                    .get(*dst as usize)
                    .copied()
                    .unwrap_or(IrType::U32);
                let is_64 = dst_reg_ty.byte_size() == 8;
                let (val_ty, out_ty, lt, bw, max_bit): (IrType, IrType, &str, u32, u32) = if is_64
                {
                    (
                        IrType::U64,
                        if *signed { IrType::I64 } else { IrType::U64 },
                        "i64",
                        64,
                        63,
                    )
                } else {
                    (
                        IrType::U32,
                        if *signed { IrType::I32 } else { IrType::U32 },
                        "i32",
                        32,
                        31,
                    )
                };
                let s = self.eval_operand(src, val_ty);
                if let (Some(raw_p), Some(raw_l)) =
                    (const_u32_operand(pos), const_u32_operand(len))
                {
                    let cp = raw_p & 0xff;
                    let cl = raw_l & 0xff;
                    let shr_op = if *signed { "ashr" } else { "lshr" };
                    let res_val = if cl == 0 {
                        "0".to_owned()
                    } else if cp >= bw {
                        if *signed {
                            let sgn = self.next_tmp();
                            let _ = writeln!(self.out, "  {sgn} = ashr {lt} {s}, {max_bit}");
                            sgn
                        } else {
                            "0".to_owned()
                        }
                    } else if cp + cl >= bw {
                        if cp == 0 {
                            s
                        } else {
                            let r = self.next_tmp();
                            let _ = writeln!(self.out, "  {r} = {shr_op} {lt} {s}, {cp}");
                            r
                        }
                    } else {
                        let shl_amt = bw - (cp + cl);
                        let shr_amt = bw - cl;
                        let pre = self.next_tmp();
                        let r = self.next_tmp();
                        let _ = writeln!(self.out, "  {pre} = shl {lt} {s}, {shl_amt}");
                        let _ = writeln!(self.out, "  {r} = {shr_op} {lt} {pre}, {shr_amt}");
                        r
                    };
                    self.store_reg(*dst, &res_val, out_ty);
                    return;
                }
                let p_raw32 = self.eval_operand(pos, IrType::U32);
                let l_raw32 = self.eval_operand(len, IrType::U32);
                let p32 = self.next_tmp();
                let l32 = self.next_tmp();
                let _ = writeln!(self.out, "  {p32} = and i32 {p_raw32}, 255");
                let _ = writeln!(self.out, "  {l32} = and i32 {l_raw32}, 255");
                let (p, l) = if is_64 {
                    let p64 = self.next_tmp();
                    let l64 = self.next_tmp();
                    let _ = writeln!(self.out, "  {p64} = zext i32 {p32} to i64");
                    let _ = writeln!(self.out, "  {l64} = zext i32 {l32} to i64");
                    (p64, l64)
                } else {
                    (p32, l32)
                };
                let p_gt = self.next_tmp();
                let p_clamped = self.next_tmp();
                let rem_bits = self.next_tmp();
                let l_lt_rem = self.next_tmp();
                let eff_len_raw = self.next_tmp();
                let eff_is_zero = self.next_tmp();
                let eff_len = self.next_tmp();
                let sum = self.next_tmp();
                let shl_amt = self.next_tmp();
                let pre = self.next_tmp();
                let shr_amt = self.next_tmp();
                let shifted = self.next_tmp();
                let pos_oob = self.next_tmp();
                let oob_val = if *signed {
                    let sgn = self.next_tmp();
                    let _ = writeln!(self.out, "  {sgn} = ashr {lt} {s}, {max_bit}");
                    sgn
                } else {
                    "0".to_owned()
                };
                let after_pos = self.next_tmp();
                let len_zero = self.next_tmp();
                let res = self.next_tmp();
                let _ = writeln!(self.out, "  {p_gt} = icmp ugt {lt} {p}, {max_bit}");
                let _ = writeln!(
                    self.out,
                    "  {p_clamped} = select i1 {p_gt}, {lt} {max_bit}, {lt} {p}"
                );
                let _ = writeln!(self.out, "  {rem_bits} = sub {lt} {bw}, {p_clamped}");
                let _ = writeln!(self.out, "  {l_lt_rem} = icmp ult {lt} {l}, {rem_bits}");
                let _ = writeln!(
                    self.out,
                    "  {eff_len_raw} = select i1 {l_lt_rem}, {lt} {l}, {lt} {rem_bits}"
                );
                let _ = writeln!(self.out, "  {eff_is_zero} = icmp eq {lt} {eff_len_raw}, 0");
                let _ = writeln!(
                    self.out,
                    "  {eff_len} = select i1 {eff_is_zero}, {lt} 1, {lt} {eff_len_raw}"
                );
                let _ = writeln!(self.out, "  {sum} = add {lt} {p_clamped}, {eff_len}");
                let _ = writeln!(self.out, "  {shl_amt} = sub {lt} {bw}, {sum}");
                let _ = writeln!(self.out, "  {pre} = shl {lt} {s}, {shl_amt}");
                let _ = writeln!(self.out, "  {shr_amt} = sub {lt} {bw}, {eff_len}");
                let shr_op = if *signed { "ashr" } else { "lshr" };
                let _ = writeln!(self.out, "  {shifted} = {shr_op} {lt} {pre}, {shr_amt}");
                let _ = writeln!(self.out, "  {pos_oob} = icmp uge {lt} {p}, {bw}");
                let _ = writeln!(
                    self.out,
                    "  {after_pos} = select i1 {pos_oob}, {lt} {oob_val}, {lt} {shifted}"
                );
                let _ = writeln!(self.out, "  {len_zero} = icmp eq {lt} {l}, 0");
                let _ = writeln!(
                    self.out,
                    "  {res} = select i1 {len_zero}, {lt} 0, {lt} {after_pos}"
                );
                self.store_reg(*dst, &res, out_ty);
            }
            IrOp::Bfi {
                dst,
                insert,
                base,
                pos,
                len,
            } => {
                let dst_reg_ty = self
                    .kernel
                    .reg_types
                    .get(*dst as usize)
                    .copied()
                    .unwrap_or(IrType::U32);
                let is_64 = dst_reg_ty.byte_size() == 8;
                let (val_ty, lt, bw, max_bit): (IrType, &str, u32, u32) = if is_64 {
                    (IrType::U64, "i64", 64, 63)
                } else {
                    (IrType::U32, "i32", 32, 31)
                };
                let ins = self.eval_operand(insert, val_ty);
                let b = self.eval_operand(base, val_ty);
                if let (Some(raw_p), Some(raw_l)) =
                    (const_u32_operand(pos), const_u32_operand(len))
                {
                    let cp = raw_p & 0xff;
                    let cl = raw_l & 0xff;
                    let res_val = if cl == 0 || cp >= bw {
                        b
                    } else if cp == 0 && cl >= bw {
                        ins
                    } else {
                        let eff_l = cl.min(bw - cp);
                        let field_mask: u64 = if eff_l >= 64 {
                            u64::MAX
                        } else {
                            (1u64 << eff_l) - 1
                        };
                        let pos_mask: u64 = field_mask << cp;
                        let keep_lit: i64 = if is_64 {
                            (!pos_mask) as i64
                        } else {
                            ((!pos_mask as u32) as i32) as i64
                        };
                        let field_lit: i64 = if is_64 {
                            field_mask as i64
                        } else {
                            ((field_mask as u32) as i32) as i64
                        };
                        let b_clr = self.next_tmp();
                        let ins_m = self.next_tmp();
                        let _ = writeln!(self.out, "  {b_clr} = and {lt} {b}, {keep_lit}");
                        let _ = writeln!(self.out, "  {ins_m} = and {lt} {ins}, {field_lit}");
                        let ins_s = if cp == 0 {
                            ins_m
                        } else {
                            let s = self.next_tmp();
                            let _ = writeln!(self.out, "  {s} = shl {lt} {ins_m}, {cp}");
                            s
                        };
                        let r = self.next_tmp();
                        let _ = writeln!(self.out, "  {r} = or {lt} {b_clr}, {ins_s}");
                        r
                    };
                    self.store_reg(*dst, &res_val, val_ty);
                    return;
                }
                let p_raw32 = self.eval_operand(pos, IrType::U32);
                let l_raw32 = self.eval_operand(len, IrType::U32);
                let p32 = self.next_tmp();
                let l32 = self.next_tmp();
                let _ = writeln!(self.out, "  {p32} = and i32 {p_raw32}, 255");
                let _ = writeln!(self.out, "  {l32} = and i32 {l_raw32}, 255");
                let (p, l) = if is_64 {
                    let p64 = self.next_tmp();
                    let l64 = self.next_tmp();
                    let _ = writeln!(self.out, "  {p64} = zext i32 {p32} to i64");
                    let _ = writeln!(self.out, "  {l64} = zext i32 {l32} to i64");
                    (p64, l64)
                } else {
                    (p32, l32)
                };
                let p_gt = self.next_tmp();
                let p_safe = self.next_tmp();
                let rem = self.next_tmp();
                let l_lt_rem = self.next_tmp();
                let eff_raw = self.next_tmp();
                let eff_z = self.next_tmp();
                let eff_len = self.next_tmp();
                let shr_unmask = self.next_tmp();
                let len_mask = self.next_tmp();
                let pos_mask = self.next_tmp();
                let not_mask = self.next_tmp();
                let b_clr = self.next_tmp();
                let ins_masked = self.next_tmp();
                let ins_sh = self.next_tmp();
                let inserted = self.next_tmp();
                let pos_oob = self.next_tmp();
                let len_zero = self.next_tmp();
                let noop = self.next_tmp();
                let res = self.next_tmp();
                let _ = writeln!(self.out, "  {p_gt} = icmp ugt {lt} {p}, {max_bit}");
                let _ = writeln!(
                    self.out,
                    "  {p_safe} = select i1 {p_gt}, {lt} {max_bit}, {lt} {p}"
                );
                let _ = writeln!(self.out, "  {rem} = sub {lt} {bw}, {p_safe}");
                let _ = writeln!(self.out, "  {l_lt_rem} = icmp ult {lt} {l}, {rem}");
                let _ = writeln!(
                    self.out,
                    "  {eff_raw} = select i1 {l_lt_rem}, {lt} {l}, {lt} {rem}"
                );
                let _ = writeln!(self.out, "  {eff_z} = icmp eq {lt} {eff_raw}, 0");
                let _ = writeln!(
                    self.out,
                    "  {eff_len} = select i1 {eff_z}, {lt} 1, {lt} {eff_raw}"
                );
                let _ = writeln!(self.out, "  {shr_unmask} = sub {lt} {bw}, {eff_len}");
                let _ = writeln!(self.out, "  {len_mask} = lshr {lt} -1, {shr_unmask}");
                let _ = writeln!(self.out, "  {pos_mask} = shl {lt} {len_mask}, {p_safe}");
                let _ = writeln!(self.out, "  {not_mask} = xor {lt} {pos_mask}, -1");
                let _ = writeln!(self.out, "  {b_clr} = and {lt} {b}, {not_mask}");
                let _ = writeln!(self.out, "  {ins_masked} = and {lt} {ins}, {len_mask}");
                let _ = writeln!(self.out, "  {ins_sh} = shl {lt} {ins_masked}, {p_safe}");
                let _ = writeln!(self.out, "  {inserted} = or {lt} {b_clr}, {ins_sh}");
                let _ = writeln!(self.out, "  {pos_oob} = icmp uge {lt} {p}, {bw}");
                let _ = writeln!(self.out, "  {len_zero} = icmp eq {lt} {l}, 0");
                let _ = writeln!(self.out, "  {noop} = or i1 {pos_oob}, {len_zero}");
                let _ = writeln!(
                    self.out,
                    "  {res} = select i1 {noop}, {lt} {b}, {lt} {inserted}"
                );
                self.store_reg(*dst, &res, val_ty);
            }
            IrOp::Prmt { dst, a, b, sel } => {
                let va = self.eval_operand(a, IrType::U32);
                let vb = self.eval_operand(b, IrType::U32);
                let res = self.next_tmp();
                if let Some(amd_perm) = try_ptx_prmt_to_amd_perm(sel) {
                    let _ = writeln!(
                        self.out,
                        "  {res} = call i32 @llvm.amdgcn.perm(i32 {vb}, i32 {va}, i32 {})",
                        amd_perm as i32
                    );
                } else {
                    let vs = self.eval_operand(sel, IrType::U32);
                    let _ = writeln!(
                        self.out,
                        "  {res} = call i32 @__amda_prmt_b32(i32 {va}, i32 {vb}, i32 {vs})"
                    );
                }
                self.store_reg(*dst, &res, IrType::U32);
            }
            IrOp::Dp4a {
                dst,
                a_signed,
                b_signed,
                a,
                b,
                c,
            } => {
                let va = self.eval_operand(a, IrType::U32);
                let vb = self.eval_operand(b, IrType::U32);
                let vc = self.eval_operand(c, IrType::I32);
                let res = self.next_tmp();
                // Map `dp4a` onto the hardware 4x8-bit dot-product instructions (non-saturating,
                // matching CUDA's modulo-2^32 accumulate); fall back to the scalar helper otherwise.
                match dot4_lowering(self.target, *a_signed, *b_signed) {
                    Dot4Lowering::Sdot4 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call i32 @llvm.amdgcn.sdot4(i32 {va}, i32 {vb}, i32 {vc}, i1 false)"
                        );
                    }
                    Dot4Lowering::Udot4 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call i32 @llvm.amdgcn.udot4(i32 {va}, i32 {vb}, i32 {vc}, i1 false)"
                        );
                    }
                    Dot4Lowering::Sudot4 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call i32 @llvm.amdgcn.sudot4(i1 {a_signed}, i32 {va}, i1 {b_signed}, i32 {vb}, i32 {vc}, i1 false)"
                        );
                    }
                    Dot4Lowering::Emulate => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call i32 @__amda_dp4a(i32 {va}, i32 {vb}, i32 {vc}, i1 {a_signed}, i1 {b_signed})"
                        );
                    }
                }
                self.store_reg(*dst, &res, IrType::I32);
            }
            IrOp::Mad { dst, ty, a, b, c } => {
                let va = self.eval_operand(a, *ty);
                let vb = self.eval_operand(b, *ty);
                let vc = self.eval_operand(c, *ty);
                let res = self.next_tmp();
                match ty {
                    IrType::F16 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call half @llvm.fma.f16(half {va}, half {vb}, half {vc})"
                        );
                    }
                    IrType::Bf16 => {
                        let af = self.next_tmp();
                        let bf = self.next_tmp();
                        let cf = self.next_tmp();
                        let rf = self.next_tmp();
                        let _ = writeln!(self.out, "  {af} = fpext bfloat {va} to float");
                        let _ = writeln!(self.out, "  {bf} = fpext bfloat {vb} to float");
                        let _ = writeln!(self.out, "  {cf} = fpext bfloat {vc} to float");
                        let _ = writeln!(
                            self.out,
                            "  {rf} = call float @llvm.fma.f32(float {af}, float {bf}, float {cf})"
                        );
                        let _ = writeln!(self.out, "  {res} = fptrunc float {rf} to bfloat");
                    }
                    IrType::F32 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call float @llvm.fma.f32(float {va}, float {vb}, float {vc})"
                        );
                    }
                    IrType::F64 => {
                        let _ = writeln!(
                            self.out,
                            "  {res} = call double @llvm.fma.f64(double {va}, double {vb}, double {vc})"
                        );
                    }
                    _ => {
                        let lt = ty.llvm_ty();
                        let prod = self.next_tmp();
                        let _ = writeln!(self.out, "  {prod} = mul {lt} {va}, {vb}");
                        let _ = writeln!(self.out, "  {res} = add {lt} {prod}, {vc}");
                    }
                }
                self.store_reg(*dst, &res, *ty);
            }
            IrOp::Setp {
                cmp,
                dst,
                ty,
                lhs,
                rhs,
            } => {
                let l = self.eval_operand(lhs, *ty);
                let r = self.eval_operand(rhs, *ty);
                let lt = ty.llvm_ty();
                let res = self.next_tmp();
                if ty.is_float_ty() {
                    let pred = match cmp {
                        CmpOp::Eq => "oeq",
                        CmpOp::Ne => "one",
                        CmpOp::Lt => "olt",
                        CmpOp::Le => "ole",
                        CmpOp::Gt => "ogt",
                        CmpOp::Ge => "oge",
                    };
                    let _ = writeln!(self.out, "  {res} = fcmp {pred} {lt} {l}, {r}");
                } else {
                    let signed = ty.is_signed_int_ty();
                    let pred = match (cmp, signed) {
                        (CmpOp::Eq, _) => "eq",
                        (CmpOp::Ne, _) => "ne",
                        (CmpOp::Lt, true) => "slt",
                        (CmpOp::Lt, false) => "ult",
                        (CmpOp::Le, true) => "sle",
                        (CmpOp::Le, false) => "ule",
                        (CmpOp::Gt, true) => "sgt",
                        (CmpOp::Gt, false) => "ugt",
                        (CmpOp::Ge, true) => "sge",
                        (CmpOp::Ge, false) => "uge",
                    };
                    let _ = writeln!(self.out, "  {res} = icmp {pred} {lt} {l}, {r}");
                }
                self.store_reg(*dst, &res, IrType::Pred);
            }
            IrOp::Selp {
                dst,
                ty,
                a,
                b,
                pred,
            } => {
                let va = self.eval_operand(a, *ty);
                let vb = self.eval_operand(b, *ty);
                let (p_val, p_ty) = self.load_reg(*pred);
                let cond = self.coerce_val(&p_val, p_ty, IrType::Pred);
                let lt = ty.llvm_ty();
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = select i1 {cond}, {lt} {va}, {lt} {vb}"
                );
                self.store_reg(*dst, &res, *ty);
            }
            IrOp::Load {
                dst,
                ty,
                space,
                base,
                offset,
            } => {
                if *space == AddressSpace::Private {
                    if let Some(n) = self.local_vec_n {
                        self.emit_local_vec_load(*dst, *ty, base, *offset, n);
                        return;
                    }
                }
                self.emit_memory(*space, base, *offset, |this, ptr_val, ptr_ty_str| {
                    let lt = ty.llvm_ty();
                    let eff_space = this.resolved_mem_space(*space, base);
                    let unaligned_param_load = eff_space == AddressSpace::Constant
                        || matches!(
                            base,
                            IrOperand::Param(pidx)
                                if this
                                    .kernel
                                    .params
                                    .get(*pidx as usize)
                                    .is_some_and(|p| !p.is_global_ptr)
                        )
                        || (eff_space == AddressSpace::Generic
                            && this
                                .kernel
                                .params
                                .iter()
                                .any(|p| !p.is_global_ptr && p.size >= 256));
                    let align = if unaligned_param_load {
                        1
                    } else {
                        ty.byte_size().max(1)
                    };
                    let inv_md = if eff_space == AddressSpace::Global
                        && this.kernel.nc_load_pcs.binary_search(&this.current_pc).is_ok()
                    {
                        this.used_no_fine_grained_md = true;
                        ", !invariant.load !0"
                    } else {
                        ""
                    };
                    let res = this.next_tmp();
                    let _ = writeln!(
                        this.out,
                        "  {res} = load {lt}, {ptr_ty_str} {ptr_val}, align {align}{inv_md}"
                    );
                    this.store_reg(*dst, &res, *ty);
                });
            }
            IrOp::Store {
                ty,
                space,
                base,
                offset,
                src,
            } => {
                if *space == AddressSpace::Private {
                    if let Some(n) = self.local_vec_n {
                        self.emit_local_vec_store(*ty, base, *offset, src, n);
                        return;
                    }
                }
                self.emit_memory(*space, base, *offset, |this, ptr_val, ptr_ty_str| {
                    let is_zero_imm = matches!(src, IrOperand::ImmU64(0) | IrOperand::ImmI64(0));
                    if *space == AddressSpace::Private
                        && this.kernel.private_bytes > 0
                        && this.kernel.private_bytes <= 128
                        && ty.byte_size() >= 4
                        && is_zero_imm
                    {
                        let nbytes = ty.byte_size();
                        for b in 0..nbytes {
                            if b == 0 {
                                let _ = writeln!(
                                    this.out,
                                    "  store i8 0, {ptr_ty_str} {ptr_val}, align 1"
                                );
                            } else {
                                let bp = this.next_tmp();
                                let _ = writeln!(
                                    this.out,
                                    "  {bp} = getelementptr i8, {ptr_ty_str} {ptr_val}, i32 {b}"
                                );
                                let _ = writeln!(
                                    this.out,
                                    "  store i8 0, {ptr_ty_str} {bp}, align 1"
                                );
                            }
                        }
                    } else {
                        let val = this.eval_operand(src, *ty);
                        let lt = ty.llvm_ty();
                        let align = ty.byte_size().max(1);
                        let _ = writeln!(
                            this.out,
                            "  store {lt} {val}, {ptr_ty_str} {ptr_val}, align {align}"
                        );
                    }
                });
            }
            IrOp::Barrier => {
                self.emit_barrier_llvm();
            }
            IrOp::MemBar => {
                let mode = self
                    .kernel
                    .atomic_modes
                    .binary_search_by_key(&self.current_pc, |&(pc, _)| pc)
                    .ok()
                    .map(|idx| self.kernel.atomic_modes[idx].1);
                match mode.map(|m| m & 0x3) {
                    Some(ATOMIC_SCOPE_SINGLETHREAD) => {
                        let _ = writeln!(self.out, "  fence syncscope(\"singlethread\") seq_cst");
                    }
                    Some(ATOMIC_SCOPE_WORKGROUP) => {
                        let _ = writeln!(self.out, "  fence syncscope(\"workgroup\") acq_rel");
                    }
                    _ => {
                        let _ = writeln!(self.out, "  fence syncscope(\"agent\") seq_cst");
                    }
                }
            }
            IrOp::Atomic {
                op,
                dst,
                ty,
                space,
                base,
                offset,
                val,
                cmp,
            } => {
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let lt = ty.llvm_ty();
                let v = self.eval_operand(val, *ty);
                let res = self.next_tmp();
                let mode = self
                    .kernel
                    .atomic_modes
                    .binary_search_by_key(&self.current_pc, |&(pc, _)| pc)
                    .ok()
                    .map(|idx| self.kernel.atomic_modes[idx].1);
                let (scope, ord) = match mode {
                    Some(m) => (m & 0x3, (m >> 2) & 0x3),
                    None if *space == AddressSpace::Shared => {
                        (ATOMIC_SCOPE_WORKGROUP, ATOMIC_ORD_ACQ_REL)
                    }
                    None => (ATOMIC_SCOPE_SYSTEM, ATOMIC_ORD_ACQ_REL),
                };
                let syncscope = match scope {
                    ATOMIC_SCOPE_WORKGROUP => "syncscope(\"workgroup\") ",
                    ATOMIC_SCOPE_AGENT => "syncscope(\"agent\") ",
                    _ => "",
                };
                let ordering = match ord {
                    ATOMIC_ORD_MONOTONIC => "monotonic",
                    ATOMIC_ORD_ACQUIRE => "acquire",
                    ATOMIC_ORD_RELEASE => "release",
                    _ => "acq_rel",
                };
                if *space == AddressSpace::Shared {
                    // Lanes of a warp communicate through shared atomics without a barrier (one
                    // lane clears a slot, all add to it, one reads the sum). A convergent marker
                    // stops LLVM from duplicating this block for the two sides of a branch, which
                    // would run the whole sequence for one side before the other. It claims no
                    // access to visible memory, so it does not hold up other loads and stores.
                    self.out.push_str(
                        "  call void asm sideeffect \"\", \"\"() convergent nocallback nofree nounwind \
                         willreturn memory(inaccessiblemem: readwrite)\n",
                    );
                }
                if *op == AtomicOp::Cas {
                    let cval = cmp
                        .as_ref()
                        .map(|c| self.eval_operand(c, *ty))
                        .unwrap_or_else(|| zero_literal(*ty));
                    let fail_ordering = if matches!(ordering, "release" | "acq_rel") {
                        "monotonic"
                    } else {
                        ordering
                    };
                    let pair = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {pair} = cmpxchg {ptr_ty_str} {ptr_val}, {lt} {cval}, {lt} {v} {syncscope}{ordering} {fail_ordering}"
                    );
                    let _ = writeln!(self.out, "  {res} = extractvalue {{ {lt}, i1 }} {pair}, 0");
                } else {
                    let rmw = match (op, ty.is_float_ty(), ty.is_signed_int_ty()) {
                        (AtomicOp::Add, true, _) => "fadd",
                        (AtomicOp::Add, false, _) => "add",
                        (AtomicOp::Inc, false, _) => "uinc_wrap",
                        (AtomicOp::Dec, false, _) => "udec_wrap",
                        (AtomicOp::Min, false, true) => "min",
                        (AtomicOp::Min, false, false) => "umin",
                        (AtomicOp::Max, false, true) => "max",
                        (AtomicOp::Max, false, false) => "umax",
                        (AtomicOp::And, false, _) => "and",
                        (AtomicOp::Or, false, _) => "or",
                        (AtomicOp::Xor, false, _) => "xor",
                        (AtomicOp::Exch, _, _) => "xchg",
                        _ => "add",
                    };
                    let fast_fp_enabled =
                        std::env::var("AMDA_DISABLE_FAST_FP_ATOMICS").as_deref() != Ok("1");
                    let cdna_fast_fp = *op == AtomicOp::Add
                        && matches!(ty, IrType::F64 | IrType::F32 | IrType::F16 | IrType::Bf16)
                        && *space == AddressSpace::Global
                        && scope <= ATOMIC_SCOPE_AGENT
                        && ord == ATOMIC_ORD_MONOTONIC
                        && matches!(
                            self.target,
                            IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950
                        )
                        && fast_fp_enabled;
                    let shared_fast_f32_atomic = *op == AtomicOp::Add
                        && *ty == IrType::F32
                        && *space == AddressSpace::Shared
                        && fast_fp_enabled;
                    let md_suffix = if cdna_fast_fp {
                        self.used_no_fine_grained_md = true;
                        ", !amdgpu.no.fine.grained.memory !0"
                    } else if shared_fast_f32_atomic {
                        self.used_no_fine_grained_md = true;
                        ", !amdgpu.ignore.denormal.mode !0"
                    } else {
                        ""
                    };
                    let _ = writeln!(
                        self.out,
                        "  {res} = atomicrmw {rmw} {ptr_ty_str} {ptr_val}, {lt} {v} {syncscope}{ordering}{md_suffix}"
                    );
                }
                if let Some(d) = dst {
                    self.store_reg(*d, &res, *ty);
                }
            }
            IrOp::WarpShuffle {
                dst,
                mode,
                src,
                lane_delta,
                width,
            } => {
                let val = self.eval_operand(src, IrType::U32);
                let eff_w = (*width).clamp(1, 32);
                if std::env::var("AMDA_DISABLE_FAST_SHFL").as_deref() != Ok("1")
                    && eff_w.is_power_of_two()
                {
                    if let Some(d) = const_u32_operand(lane_delta) {
                        let eff_mode = if *mode == ShuffleMode::Down
                            && eff_w == 32
                            && self.shfl_down_as_bfly_pcs.contains(&self.current_pc)
                        {
                            ShuffleMode::Bfly
                        } else {
                            *mode
                        };
                        match eff_mode {
                            ShuffleMode::Bfly if d < eff_w => {
                                if d == 0 {
                                    self.store_reg(*dst, &val, IrType::U32);
                                    return;
                                }
                                let res = self.next_tmp();
                                if let Some(dpp_ctrl) = match d {
                                    1 => Some(177i32), // quad_perm:[1,0,3,2]
                                    2 => Some(78i32),  // quad_perm:[2,3,0,1]
                                    8 => Some(296i32), // row_ror:8
                                    _ => None,
                                } {
                                    let _ = writeln!(
                                        self.out,
                                        "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 {dpp_ctrl}, i32 15, i32 15, i1 false)"
                                    );
                                } else {
                                    let swiz = (((d & 31) << 10) | 31) as i32;
                                    let _ = writeln!(
                                        self.out,
                                        "  {res} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 {swiz})"
                                    );
                                }
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Idx => {
                                let k = d & (eff_w - 1);
                                let and_mask = 31 & !(eff_w - 1);
                                let swiz = ((k << 5) | and_mask) as i32;
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 {swiz})"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Down if d == 0 => {
                                self.store_reg(*dst, &val, IrType::U32);
                                return;
                            }
                            ShuffleMode::Down if eff_w == 2 && d == 1 => {
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 245, i32 15, i32 15, i1 false)"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Down if eff_w == 4 && (1..=3).contains(&d) => {
                                let ctrl = [249i32, 238, 231][(d - 1) as usize];
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 {ctrl}, i32 15, i32 15, i1 false)"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Down if eff_w == 16 && (1..=15).contains(&d) => {
                                let ctrl = 0x100 + d as i32;
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 {ctrl}, i32 15, i32 15, i1 false)"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Down
                                if eff_w == 32
                                    && d == 1
                                    && matches!(
                                        self.target,
                                        IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950
                                    ) =>
                            {
                                let dpp = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {dpp} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 304, i32 15, i32 15, i1 false)"
                                );
                                let ptx_lane = self.get_or_emit_ptx_lane();
                                let clamped = self.next_tmp();
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {clamped} = icmp eq i32 {ptx_lane}, 31"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = select i1 {clamped}, i32 {val}, i32 {dpp}"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Down if eff_w == 32 && (1..=15).contains(&d) => {
                                let r1 = self.next_tmp();
                                let s16 = self.next_tmp();
                                let res = self.next_tmp();
                                let ctrl1 = 256 + d as i32;
                                let ctrl2 = 272 + (16 - d as i32);
                                let _ = writeln!(
                                    self.out,
                                    "  {r1} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 {ctrl1}, i32 15, i32 15, i1 false)"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {s16} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 16415)"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {r1}, i32 {s16}, i32 {ctrl2}, i32 5, i32 15, i1 false)"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Down if d == 16 && eff_w == 32 => {
                                let v_lane = self.get_or_emit_ptx_lane();
                                let ok = self.next_tmp();
                                let swz = self.next_tmp();
                                let res = self.next_tmp();
                                let swiz_imm: i32 = (16 << 10) | 31;
                                let _ = writeln!(self.out, "  {ok} = icmp ult i32 {v_lane}, 16");
                                let _ = writeln!(
                                    self.out,
                                    "  {swz} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 {swiz_imm})"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = select i1 {ok}, i32 {swz}, i32 {val}"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Up if d == 0 => {
                                self.store_reg(*dst, &val, IrType::U32);
                                return;
                            }
                            ShuffleMode::Up if eff_w == 2 && d == 1 => {
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 160, i32 15, i32 15, i1 false)"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Up if eff_w == 4 && (1..=3).contains(&d) => {
                                let ctrl = [144i32, 68, 36][(d - 1) as usize];
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 {ctrl}, i32 15, i32 15, i1 false)"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Up if eff_w == 16 && (1..=15).contains(&d) => {
                                let ctrl = 0x110 + d as i32;
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 {ctrl}, i32 15, i32 15, i1 false)"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Up
                                if eff_w == 32
                                    && d == 1
                                    && matches!(
                                        self.target,
                                        IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950
                                    ) =>
                            {
                                let dpp = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {dpp} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 312, i32 15, i32 15, i1 false)"
                                );
                                let ptx_lane = self.get_or_emit_ptx_lane();
                                let clamped = self.next_tmp();
                                let res = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {clamped} = icmp eq i32 {ptx_lane}, 0"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = select i1 {clamped}, i32 {val}, i32 {dpp}"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Up if eff_w == 32 && (1..=15).contains(&d) => {
                                let r1 = self.next_tmp();
                                let s16 = self.next_tmp();
                                let res = self.next_tmp();
                                let ctrl1 = 272 + d as i32;
                                let ctrl2 = 256 + (16 - d as i32);
                                let _ = writeln!(
                                    self.out,
                                    "  {r1} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {val}, i32 {val}, i32 {ctrl1}, i32 15, i32 15, i1 false)"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {s16} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 16415)"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = call i32 @llvm.amdgcn.update.dpp.i32(i32 {r1}, i32 {s16}, i32 {ctrl2}, i32 10, i32 15, i1 false)"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            ShuffleMode::Up if d == 16 && eff_w == 32 => {
                                let v_lane = self.get_or_emit_ptx_lane();
                                let ok = self.next_tmp();
                                let swz = self.next_tmp();
                                let res = self.next_tmp();
                                let swiz_imm: i32 = (16 << 10) | 31;
                                let _ = writeln!(self.out, "  {ok} = icmp uge i32 {v_lane}, 16");
                                let _ = writeln!(
                                    self.out,
                                    "  {swz} = call i32 @llvm.amdgcn.ds.swizzle(i32 {val}, i32 {swiz_imm})"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "  {res} = select i1 {ok}, i32 {swz}, i32 {val}"
                                );
                                self.store_reg(*dst, &res, IrType::U32);
                                return;
                            }
                            _ => {}
                        }
                    }
                }
                let delta = self.eval_operand(lane_delta, IrType::U32);
                let emit_target_lane = |em: &mut Self, base_lane: &str| -> String {
                    let (seg_base, seg_lane) = if eff_w < 32 && eff_w.is_power_of_two() {
                        let sb = em.next_tmp();
                        let sl = em.next_tmp();
                        let seg_mask = -(eff_w as i32);
                        let lane_mask = (eff_w - 1) as i32;
                        let _ = writeln!(em.out, "  {sb} = and i32 {base_lane}, {seg_mask}");
                        let _ = writeln!(em.out, "  {sl} = and i32 {base_lane}, {lane_mask}");
                        (Some(sb), sl)
                    } else {
                        (None, base_lane.to_owned())
                    };
                    let seg_chosen = match mode {
                        ShuffleMode::Down => {
                            let t = em.next_tmp();
                            let ok = em.next_tmp();
                            let c = em.next_tmp();
                            let _ = writeln!(em.out, "  {t} = add i32 {seg_lane}, {delta}");
                            let _ = writeln!(em.out, "  {ok} = icmp ult i32 {t}, {eff_w}");
                            let _ = writeln!(em.out, "  {c} = select i1 {ok}, i32 {t}, i32 {seg_lane}");
                            c
                        }
                        ShuffleMode::Up => {
                            let t = em.next_tmp();
                            let ok = em.next_tmp();
                            let c = em.next_tmp();
                            let _ = writeln!(em.out, "  {t} = sub i32 {seg_lane}, {delta}");
                            let _ = writeln!(em.out, "  {ok} = icmp uge i32 {seg_lane}, {delta}");
                            let _ = writeln!(em.out, "  {c} = select i1 {ok}, i32 {t}, i32 {seg_lane}");
                            c
                        }
                        ShuffleMode::Bfly => {
                            let t = em.next_tmp();
                            let _ = writeln!(em.out, "  {t} = xor i32 {seg_lane}, {delta}");
                            if eff_w < 32 {
                                let ok = em.next_tmp();
                                let c = em.next_tmp();
                                let _ = writeln!(em.out, "  {ok} = icmp ult i32 {t}, {eff_w}");
                                let _ = writeln!(em.out, "  {c} = select i1 {ok}, i32 {t}, i32 {seg_lane}");
                                c
                            } else {
                                t
                            }
                        }
                        ShuffleMode::Idx => {
                            if eff_w <= 32 && eff_w.is_power_of_two() {
                                let m = em.next_tmp();
                                let _ = writeln!(em.out, "  {m} = and i32 {delta}, {}", eff_w - 1);
                                m
                            } else {
                                delta.clone()
                            }
                        }
                    };
                    if let Some(sb) = seg_base {
                        let full = em.next_tmp();
                        let _ = writeln!(em.out, "  {full} = or i32 {sb}, {seg_chosen}");
                        full
                    } else {
                        seg_chosen
                    }
                };
                let lane_addr = if self.effective_wave_mode() == WaveMode::EmulatedWave32OnWave64 {
                    let hw_lane = self.get_or_emit_hw_lane();
                    let sub_base = self.next_tmp();
                    let v_lane = self.get_or_emit_ptx_lane();
                    let _ = writeln!(self.out, "  {sub_base} = and i32 {hw_lane}, -32");
                    let chosen = emit_target_lane(self, &v_lane);
                    let phys = self.next_tmp();
                    let addr = self.next_tmp();
                    let _ = writeln!(self.out, "  {phys} = or i32 {sub_base}, {chosen}");
                    let _ = writeln!(self.out, "  {addr} = shl i32 {phys}, 2");
                    addr
                } else {
                    let hw_lane = self.get_or_emit_hw_lane();
                    let chosen = emit_target_lane(self, &hw_lane);
                    let addr = self.next_tmp();
                    let _ = writeln!(self.out, "  {addr} = shl i32 {chosen}, 2");
                    addr
                };
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = call i32 @llvm.amdgcn.ds.bpermute(i32 {lane_addr}, i32 {val})"
                );
                self.store_reg(*dst, &res, IrType::U32);
            }
            IrOp::WarpVote {
                mode,
                dst,
                pred,
                negated,
            } => {
                if matches!(mode, VoteMode::Ballot)
                    && !*negated
                    && self.const_true_preds.contains(pred)
                {
                    let active32 = self.get_or_emit_block_active_mask();
                    self.store_reg(*dst, &active32, IrType::U32);
                    return;
                }
                let (pv, pty) = self.load_reg(*pred);
                let b_raw = self.coerce_val(&pv, pty, IrType::Pred);
                let b_val = if *negated {
                    let inv = self.next_tmp();
                    let _ = writeln!(self.out, "  {inv} = xor i1 {b_raw}, true");
                    inv
                } else {
                    b_raw
                };
                let wave32 = self.kernel.metadata.wavefront_size == 32;
                let ballot32 = if wave32 {
                    let b32 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {b32} = call i32 @llvm.amdgcn.ballot.i32(i1 {b_val})"
                    );
                    b32
                } else {
                    let mask64 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {mask64} = call i64 @llvm.amdgcn.ballot.i64(i1 {b_val})"
                    );
                    if self.effective_wave_mode() == WaveMode::EmulatedWave32OnWave64 {
                        let sh64 = self.get_or_emit_subwarp_shift64();
                        let sft = self.next_tmp();
                        let t32 = self.next_tmp();
                        let _ = writeln!(self.out, "  {sft} = lshr i64 {mask64}, {sh64}");
                        let _ = writeln!(self.out, "  {t32} = trunc i64 {sft} to i32");
                        t32
                    } else {
                        let t32 = self.next_tmp();
                        let _ = writeln!(self.out, "  {t32} = trunc i64 {mask64} to i32");
                        t32
                    }
                };
                match mode {
                    VoteMode::Ballot => self.store_reg(*dst, &ballot32, IrType::U32),
                    VoteMode::Any => {
                        let any = self.next_tmp();
                        let _ = writeln!(self.out, "  {any} = icmp ne i32 {ballot32}, 0");
                        self.store_reg(*dst, &any, IrType::Pred);
                    }
                    VoteMode::All => {
                        let active32 = self.get_or_emit_block_active_mask();
                        let all = self.next_tmp();
                        let _ = writeln!(self.out, "  {all} = icmp eq i32 {ballot32}, {active32}");
                        self.store_reg(*dst, &all, IrType::Pred);
                    }
                }
            }
            IrOp::MmaSync {
                kind,
                dsts,
                a,
                b,
                c,
            } => self.emit_mma_sync_llvm(*kind, *dsts, *a, *b, *c),
            IrOp::CvtFp8x2 { op, dst, a, b } => {
                self.emit_cvt_fp8x2_llvm(*op, *dst, a, b.as_ref());
            }
            IrOp::Call {
                dsts,
                func_name,
                args,
            } => {
                let sym = format!("@__amda_fn_{}", sanitize_llvm_ident(func_name));
                let (sig_params, sig_rets) = self
                    .func_sigs
                    .get(func_name)
                    .map(|(p, r)| (p.as_slice(), r.as_slice()))
                    .unwrap_or((&[], &[]));
                let mut formatted_args = Vec::with_capacity(args.len());
                for (i, a) in args.iter().enumerate() {
                    let aty = sig_params.get(i).copied().unwrap_or(IrType::U32);
                    let val = self.eval_operand(a, aty);
                    formatted_args.push(format!("{} {val}", aty.llvm_ty()));
                }
                let args_str = formatted_args.join(", ");
                match sig_rets {
                    [] => {
                        let _ = writeln!(self.out, "  call void {sym}({args_str})");
                    }
                    [rty] => {
                        let tmp = self.next_tmp();
                        let _ =
                            writeln!(self.out, "  {tmp} = call {} {sym}({args_str})", rty.llvm_ty());
                        if let Some(&dst) = dsts.first() {
                            self.store_reg(dst, &tmp, *rty);
                        }
                    }
                    many => {
                        let agg_ty = llvm_ret_struct_ty(many);
                        let tmp = self.next_tmp();
                        let _ = writeln!(self.out, "  {tmp} = call {agg_ty} {sym}({args_str})");
                        for (i, &rty) in many.iter().enumerate() {
                            if let Some(&dst) = dsts.get(i) {
                                let elem = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "  {elem} = extractvalue {agg_ty} {tmp}, {i}"
                                );
                                self.store_reg(dst, &elem, rty);
                            }
                        }
                    }
                }
            }
            IrOp::Return => {
                self.emit_return_inst();
                self.block_terminated = true;
            }
        }
    }

    fn emit_cvt_fp8x2_llvm(
        &mut self,
        op: Fp8x2CvtOp,
        dst: u32,
        a: &IrOperand,
        b: Option<&IrOperand>,
    ) {
        match op {
            Fp8x2CvtOp::F32x2ToE4m3x2
            | Fp8x2CvtOp::F32x2ToE5m2x2
            | Fp8x2CvtOp::F32x2ToE3m2x2
            | Fp8x2CvtOp::F32x2ToE2m3x2 => {
                let helper = match op {
                    Fp8x2CvtOp::F32x2ToE5m2x2 => "@__amda_f32_to_e5m2",
                    Fp8x2CvtOp::F32x2ToE3m2x2 => "@__amda_f32_to_e3m2",
                    Fp8x2CvtOp::F32x2ToE2m3x2 => "@__amda_f32_to_e2m3",
                    _ => "@__amda_f32_to_e4m3",
                };
                let af = self.eval_operand(a, IrType::F32);
                let bf = self.eval_operand(
                    b.expect("packed f32x2->subbyte requires second source"),
                    IrType::F32,
                );
                let hi8 = self.next_tmp();
                let lo8 = self.next_tmp();
                let hi32 = self.next_tmp();
                let lo32 = self.next_tmp();
                let hish = self.next_tmp();
                let packed = self.next_tmp();
                let _ = writeln!(self.out, "  {hi8} = call i8 {helper}(float {af})");
                let _ = writeln!(self.out, "  {lo8} = call i8 {helper}(float {bf})");
                let _ = writeln!(self.out, "  {hi32} = zext i8 {hi8} to i32");
                let _ = writeln!(self.out, "  {lo32} = zext i8 {lo8} to i32");
                let _ = writeln!(self.out, "  {hish} = shl i32 {hi32}, 8");
                let _ = writeln!(self.out, "  {packed} = or i32 {hish}, {lo32}");
                self.store_reg(dst, &packed, IrType::U32);
            }
            Fp8x2CvtOp::F32x2ToE2m1x2 => {
                let af = self.eval_operand(a, IrType::F32);
                let bf = self.eval_operand(
                    b.expect("packed f32x2->e2m1x2 requires second source"),
                    IrType::F32,
                );
                let hi4 = self.next_tmp();
                let lo4 = self.next_tmp();
                let hi32 = self.next_tmp();
                let lo32 = self.next_tmp();
                let hish = self.next_tmp();
                let packed = self.next_tmp();
                let _ = writeln!(self.out, "  {hi4} = call i8 @__amda_f32_to_e2m1(float {af})");
                let _ = writeln!(self.out, "  {lo4} = call i8 @__amda_f32_to_e2m1(float {bf})");
                let _ = writeln!(self.out, "  {hi32} = zext i8 {hi4} to i32");
                let _ = writeln!(self.out, "  {lo32} = zext i8 {lo4} to i32");
                let _ = writeln!(self.out, "  {hish} = shl i32 {hi32}, 4");
                let _ = writeln!(self.out, "  {packed} = or i32 {hish}, {lo32}");
                self.store_reg(dst, &packed, IrType::U32);
            }
            Fp8x2CvtOp::F32x2ToUe8m0x2RpSat
            | Fp8x2CvtOp::F32x2ToUe8m0x2Rp
            | Fp8x2CvtOp::F32x2ToUe8m0x2RzSat
            | Fp8x2CvtOp::F32x2ToUe8m0x2Rz => {
                let rp_lit = if matches!(
                    op,
                    Fp8x2CvtOp::F32x2ToUe8m0x2RpSat | Fp8x2CvtOp::F32x2ToUe8m0x2Rp
                ) {
                    "true"
                } else {
                    "false"
                };
                let sat_lit = if matches!(
                    op,
                    Fp8x2CvtOp::F32x2ToUe8m0x2RpSat | Fp8x2CvtOp::F32x2ToUe8m0x2RzSat
                ) {
                    "true"
                } else {
                    "false"
                };
                let af = self.eval_operand(a, IrType::F32);
                let bf = self.eval_operand(
                    b.expect("packed f32x2->ue8m0x2 requires second source"),
                    IrType::F32,
                );
                let hi8 = self.next_tmp();
                let lo8 = self.next_tmp();
                let hi32 = self.next_tmp();
                let lo32 = self.next_tmp();
                let hish = self.next_tmp();
                let packed = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {hi8} = call i8 @__amda_f32_to_ue8m0(float {af}, i1 {rp_lit}, i1 {sat_lit})"
                );
                let _ = writeln!(
                    self.out,
                    "  {lo8} = call i8 @__amda_f32_to_ue8m0(float {bf}, i1 {rp_lit}, i1 {sat_lit})"
                );
                let _ = writeln!(self.out, "  {hi32} = zext i8 {hi8} to i32");
                let _ = writeln!(self.out, "  {lo32} = zext i8 {lo8} to i32");
                let _ = writeln!(self.out, "  {hish} = shl i32 {hi32}, 8");
                let _ = writeln!(self.out, "  {packed} = or i32 {hish}, {lo32}");
                self.store_reg(dst, &packed, IrType::U32);
            }
            Fp8x2CvtOp::E4m3x2ToF16x2
            | Fp8x2CvtOp::E5m2x2ToF16x2
            | Fp8x2CvtOp::E3m2x2ToF16x2
            | Fp8x2CvtOp::E2m3x2ToF16x2 => {
                let helper = match op {
                    Fp8x2CvtOp::E5m2x2ToF16x2 => "@__amda_e5m2_to_f16",
                    Fp8x2CvtOp::E3m2x2ToF16x2 => "@__amda_e3m2_to_f16",
                    Fp8x2CvtOp::E2m3x2ToF16x2 => "@__amda_e2m3_to_f16",
                    _ => "@__amda_e4m3_to_f16",
                };
                let src16 = self.eval_operand(a, IrType::U16);
                let hi_sh = self.next_tmp();
                let hi8 = self.next_tmp();
                let lo8 = self.next_tmp();
                let hi_h = self.next_tmp();
                let lo_h = self.next_tmp();
                let hi_i = self.next_tmp();
                let lo_i = self.next_tmp();
                let hi32 = self.next_tmp();
                let lo32 = self.next_tmp();
                let hi32s = self.next_tmp();
                let packed = self.next_tmp();
                let _ = writeln!(self.out, "  {hi_sh} = lshr i16 {src16}, 8");
                let _ = writeln!(self.out, "  {hi8} = trunc i16 {hi_sh} to i8");
                let _ = writeln!(self.out, "  {lo8} = trunc i16 {src16} to i8");
                let _ = writeln!(self.out, "  {hi_h} = call half {helper}(i8 {hi8})");
                let _ = writeln!(self.out, "  {lo_h} = call half {helper}(i8 {lo8})");
                let _ = writeln!(self.out, "  {hi_i} = bitcast half {hi_h} to i16");
                let _ = writeln!(self.out, "  {lo_i} = bitcast half {lo_h} to i16");
                let _ = writeln!(self.out, "  {hi32} = zext i16 {hi_i} to i32");
                let _ = writeln!(self.out, "  {lo32} = zext i16 {lo_i} to i32");
                let _ = writeln!(self.out, "  {hi32s} = shl i32 {hi32}, 16");
                let _ = writeln!(self.out, "  {packed} = or i32 {hi32s}, {lo32}");
                self.store_reg(dst, &packed, IrType::U32);
            }
            Fp8x2CvtOp::E2m1x2ToF16x2 | Fp8x2CvtOp::E2m1x2ToF16x2Relu => {
                let relu_lit = if op == Fp8x2CvtOp::E2m1x2ToF16x2Relu {
                    "true"
                } else {
                    "false"
                };
                let src8 = self.eval_operand(a, IrType::U8);
                let hi4 = self.next_tmp();
                let lo4 = self.next_tmp();
                let hi_h = self.next_tmp();
                let lo_h = self.next_tmp();
                let hi_i = self.next_tmp();
                let lo_i = self.next_tmp();
                let hi32 = self.next_tmp();
                let lo32 = self.next_tmp();
                let hi32s = self.next_tmp();
                let packed = self.next_tmp();
                let _ = writeln!(self.out, "  {hi4} = lshr i8 {src8}, 4");
                let _ = writeln!(self.out, "  {lo4} = and i8 {src8}, 15");
                let _ = writeln!(
                    self.out,
                    "  {hi_h} = call half @__amda_e2m1_to_f16(i8 {hi4}, i1 {relu_lit})"
                );
                let _ = writeln!(
                    self.out,
                    "  {lo_h} = call half @__amda_e2m1_to_f16(i8 {lo4}, i1 {relu_lit})"
                );
                let _ = writeln!(self.out, "  {hi_i} = bitcast half {hi_h} to i16");
                let _ = writeln!(self.out, "  {lo_i} = bitcast half {lo_h} to i16");
                let _ = writeln!(self.out, "  {hi32} = zext i16 {hi_i} to i32");
                let _ = writeln!(self.out, "  {lo32} = zext i16 {lo_i} to i32");
                let _ = writeln!(self.out, "  {hi32s} = shl i32 {hi32}, 16");
                let _ = writeln!(self.out, "  {packed} = or i32 {hi32s}, {lo32}");
                self.store_reg(dst, &packed, IrType::U32);
            }
            Fp8x2CvtOp::Ue8m0x2ToBf16x2 => {
                let src16 = self.eval_operand(a, IrType::U16);
                let hi_sh = self.next_tmp();
                let hi8 = self.next_tmp();
                let lo8 = self.next_tmp();
                let hi_i = self.next_tmp();
                let lo_i = self.next_tmp();
                let hi32 = self.next_tmp();
                let lo32 = self.next_tmp();
                let hi32s = self.next_tmp();
                let packed = self.next_tmp();
                let _ = writeln!(self.out, "  {hi_sh} = lshr i16 {src16}, 8");
                let _ = writeln!(self.out, "  {hi8} = trunc i16 {hi_sh} to i8");
                let _ = writeln!(self.out, "  {lo8} = trunc i16 {src16} to i8");
                let _ = writeln!(
                    self.out,
                    "  {hi_i} = call i16 @__amda_ue8m0_to_bf16(i8 {hi8})"
                );
                let _ = writeln!(
                    self.out,
                    "  {lo_i} = call i16 @__amda_ue8m0_to_bf16(i8 {lo8})"
                );
                let _ = writeln!(self.out, "  {hi32} = zext i16 {hi_i} to i32");
                let _ = writeln!(self.out, "  {lo32} = zext i16 {lo_i} to i32");
                let _ = writeln!(self.out, "  {hi32s} = shl i32 {hi32}, 16");
                let _ = writeln!(self.out, "  {packed} = or i32 {hi32s}, {lo32}");
                self.store_reg(dst, &packed, IrType::U32);
            }
        }
    }

    fn emit_bpermute_lane(&mut self, lane_expr: &str, src_i32: &str) -> String {
        let addr = self.next_tmp();
        let res = self.next_tmp();
        let _ = writeln!(self.out, "  {addr} = shl i32 {lane_expr}, 2");
        let _ = writeln!(
            self.out,
            "  {res} = call i32 @llvm.amdgcn.ds.bpermute(i32 {addr}, i32 {src_i32})"
        );
        res
    }

    fn emit_i32_vec_from_words(&mut self, words: &[String]) -> String {
        let n = words.len();
        let mut vec = "undef".to_owned();
        for (i, w) in words.iter().enumerate() {
            let nxt = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {nxt} = insertelement <{n} x i32> {vec}, i32 {w}, i32 {i}"
            );
            vec = nxt;
        }
        vec
    }

    fn emit_sel_from_4(&mut self, idx: &str, vals: &[String; 4]) -> String {
        let b0 = self.next_tmp();
        let b1 = self.next_tmp();
        let lo = self.next_tmp();
        let hi = self.next_tmp();
        let out = self.next_tmp();
        let _ = writeln!(self.out, "  {b0} = trunc i32 {idx} to i1");
        let _ = writeln!(self.out, "  {b1} = icmp uge i32 {idx}, 2");
        let _ = writeln!(self.out, "  {lo} = select i1 {b0}, i32 {}, i32 {}", vals[1], vals[0]);
        let _ = writeln!(self.out, "  {hi} = select i1 {b0}, i32 {}, i32 {}", vals[3], vals[2]);
        let _ = writeln!(self.out, "  {out} = select i1 {b1}, i32 {hi}, i32 {lo}");
        out
    }

    fn emit_sel_from_8(&mut self, idx: &str, vals: &[String; 8]) -> String {
        let idx2 = self.next_tmp();
        let _ = writeln!(self.out, "  {idx2} = and i32 {idx}, 3");
        let lo = self.emit_sel_from_4(&idx2, &[vals[0].clone(), vals[1].clone(), vals[2].clone(), vals[3].clone()]);
        let hi = self.emit_sel_from_4(&idx2, &[vals[4].clone(), vals[5].clone(), vals[6].clone(), vals[7].clone()]);
        let b2 = self.next_tmp();
        let out = self.next_tmp();
        let _ = writeln!(self.out, "  {b2} = icmp uge i32 {idx}, 4");
        let _ = writeln!(self.out, "  {out} = select i1 {b2}, i32 {hi}, i32 {lo}");
        out
    }

    fn emit_mma_fb_call(
        &mut self,
        kind: MmaSyncKind,
        hw_lane: &str,
        a_vals: &[String],
        b_vals: &[String],
        c_vals: &[String],
    ) -> [String; 4] {
        let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
        let acc_llvm = if is_s8 { "i32" } else { "float" };
        let ret_ty = format!("{{ {acc_llvm}, {acc_llvm}, {acc_llvm}, {acc_llvm} }}");
        let sym = format!("@__amda_mma_fb_{}", kind.fb_suffix());
        let call_ret = self.next_tmp();
        let _ = writeln!(
            self.out,
            "  {call_ret} = call fastcc {ret_ty} {sym}(i32 {hw_lane}, i32 {}, i32 {}, i32 {}, i32 {}, i32 {}, i32 {}, {acc_llvm} {}, {acc_llvm} {}, {acc_llvm} {}, {acc_llvm} {})",
            a_vals[0], a_vals[1], a_vals[2], a_vals[3], b_vals[0], b_vals[1],
            c_vals[0], c_vals[1], c_vals[2], c_vals[3]
        );
        core::array::from_fn(|k| {
            let e = self.next_tmp();
            let _ = writeln!(self.out, "  {e} = extractvalue {ret_ty} {call_ret}, {k}");
            e
        })
    }

    fn emit_mma_cdna_mfma_step(
        &mut self,
        kind: MmaSyncKind,
        hw_lane: &str,
        a_vals: &[String],
        b_vals: &[String],
        acc_in: [&str; 2],
        scale_fp8: bool,
    ) -> [String; 2] {
        let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
        let acc_llvm = if is_s8 { "i32" } else { "float" };
        let l16 = self.next_tmp();
        let lg = self.next_tmp();
        let g_a = self.next_tmp();
        let m_hi = self.next_tmp();
        let b_in_bounds = self.next_tmp();
        let ga4 = self.next_tmp();
        let lg_bit0 = self.next_tmp();
        let t0 = self.next_tmp();
        let k_hi = self.next_tmp();
        let base_src = self.next_tmp();
        let b_sw_off = self.next_tmp();
        let bs0 = self.next_tmp();
        let bs1 = self.next_tmp();
        let _ = writeln!(self.out, "  {l16} = and i32 {hw_lane}, 15");
        let _ = writeln!(self.out, "  {lg} = lshr i32 {hw_lane}, 4");
        let _ = writeln!(self.out, "  {g_a} = and i32 {l16}, 7");
        let _ = writeln!(self.out, "  {m_hi} = icmp uge i32 {l16}, 8");
        let _ = writeln!(self.out, "  {b_in_bounds} = icmp ult i32 {l16}, 8");
        let _ = writeln!(self.out, "  {ga4} = shl i32 {g_a}, 2");
        let _ = writeln!(self.out, "  {lg_bit0} = and i32 {lg}, 1");
        let _ = writeln!(self.out, "  {t0} = shl i32 {lg_bit0}, 1");
        let _ = writeln!(self.out, "  {k_hi} = icmp uge i32 {lg}, 2");
        let _ = writeln!(self.out, "  {base_src} = add i32 {ga4}, {t0}");
        // Merge sw=0 (l16 < 8) and sw=1 (l16 >= 8) B-operand bpermutes (8 -> 4 ds_bpermutes).
        let _ = writeln!(self.out, "  {b_sw_off} = select i1 {m_hi}, i32 32, i32 0");
        let _ = writeln!(self.out, "  {bs0} = or i32 {base_src}, {b_sw_off}");
        let _ = writeln!(self.out, "  {bs1} = or i32 {bs0}, 1");
        let mut b_words_shared = Vec::with_capacity(2);
        for bs_lane in [&bs0, &bs1] {
            let bp_b0 = self.emit_bpermute_lane(bs_lane, &b_vals[0]);
            let bp_b1 = self.emit_bpermute_lane(bs_lane, &b_vals[1]);
            let sel_b = self.next_tmp();
            let _ = writeln!(self.out, "  {sel_b} = select i1 {k_hi}, i32 {bp_b1}, i32 {bp_b0}");
            b_words_shared.push(sel_b);
        }

        let elem_16 = match self.bf16_abi {
            Bf16OperandAbi::Bfloat => "bfloat",
            Bf16OperandAbi::I16 => "i16",
        };
        let mut sw_res = [String::new(), String::new()];
        for sw in 0..2u32 {
            let sw_off = sw * 32;
            let b_mask = if sw == 0 { &b_in_bounds } else { &m_hi };
            let s0 = self.next_tmp();
            let s1 = self.next_tmp();
            let _ = writeln!(self.out, "  {s0} = or i32 {base_src}, {sw_off}");
            let _ = writeln!(self.out, "  {s1} = or i32 {s0}, 1");
            let mut a_words = Vec::with_capacity(2);
            for s_lane in [&s0, &s1] {
                let bp_a0 = self.emit_bpermute_lane(s_lane, &a_vals[0]);
                let bp_a1 = self.emit_bpermute_lane(s_lane, &a_vals[1]);
                let bp_a2 = self.emit_bpermute_lane(s_lane, &a_vals[2]);
                let bp_a3 = self.emit_bpermute_lane(s_lane, &a_vals[3]);
                let sel_lo = self.next_tmp();
                let sel_hi = self.next_tmp();
                let aw = self.next_tmp();
                let _ = writeln!(self.out, "  {sel_lo} = select i1 {k_hi}, i32 {bp_a2}, i32 {bp_a0}");
                let _ = writeln!(self.out, "  {sel_hi} = select i1 {k_hi}, i32 {bp_a3}, i32 {bp_a1}");
                let _ = writeln!(self.out, "  {aw} = select i1 {m_hi}, i32 {sel_hi}, i32 {sel_lo}");
                a_words.push(aw);
            }
            let b_words: Vec<String> = b_words_shared
                .iter()
                .map(|sb| {
                    let bw = self.next_tmp();
                    let _ = writeln!(self.out, "  {bw} = select i1 {b_mask}, i32 {sb}, i32 0");
                    bw
                })
                .collect();
            let a_v2 = self.emit_i32_vec_from_words(&a_words);
            let b_v2 = self.emit_i32_vec_from_words(&b_words);
            let acc_cur = acc_in[sw as usize];
            let res_vec = self.next_tmp();
            match kind {
                MmaSyncKind::F32F16M16N8K16 => {
                    let a_h = self.next_tmp();
                    let b_h = self.next_tmp();
                    let _ = writeln!(self.out, "  {a_h} = bitcast <2 x i32> {a_v2} to <4 x half>");
                    let _ = writeln!(self.out, "  {b_h} = bitcast <2 x i32> {b_v2} to <4 x half>");
                    let _ = writeln!(
                        self.out,
                        "  {res_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> {a_h}, <4 x half> {b_h}, <4 x float> {acc_cur}, i32 0, i32 0, i32 0)"
                    );
                }
                MmaSyncKind::F32Bf16M16N8K16 => {
                    let a_bf = self.next_tmp();
                    let b_bf = self.next_tmp();
                    let _ = writeln!(self.out, "  {a_bf} = bitcast <2 x i32> {a_v2} to <4 x {elem_16}>");
                    let _ = writeln!(self.out, "  {b_bf} = bitcast <2 x i32> {b_v2} to <4 x {elem_16}>");
                    let _ = writeln!(
                        self.out,
                        "  {res_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x {elem_16}> {a_bf}, <4 x {elem_16}> {b_bf}, <4 x float> {acc_cur}, i32 0, i32 0, i32 0)"
                    );
                }
                MmaSyncKind::S32S8M16N8K32 => {
                    let a_64 = self.next_tmp();
                    let b_64 = self.next_tmp();
                    let _ = writeln!(self.out, "  {a_64} = bitcast <2 x i32> {a_v2} to i64");
                    let _ = writeln!(self.out, "  {b_64} = bitcast <2 x i32> {b_v2} to i64");
                    let _ = writeln!(
                        self.out,
                        "  {res_vec} = call <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64 {a_64}, i64 {b_64}, <4 x i32> {acc_cur}, i32 0, i32 0, i32 0)"
                    );
                }
                MmaSyncKind::F32E4m3E4m3M16N8K32
                | MmaSyncKind::F32E4m3E5m2M16N8K32
                | MmaSyncKind::F32E5m2E4m3M16N8K32
                | MmaSyncKind::F32E5m2E5m2M16N8K32 => {
                    let (a_is_e5m2, b_is_e5m2) = kind.fp8_operand_pair().expect("fp8 pair");
                    let a_fmt = if a_is_e5m2 { "bf8" } else { "fp8" };
                    let b_fmt = if b_is_e5m2 { "bf8" } else { "fp8" };
                    let a_raw = self.next_tmp();
                    let b_raw = self.next_tmp();
                    let _ = writeln!(self.out, "  {a_raw} = bitcast <2 x i32> {a_v2} to i64");
                    let _ = writeln!(self.out, "  {b_raw} = bitcast <2 x i32> {b_v2} to i64");
                    if self.target == IsaTarget::Gfx942 {
                        let a_san = self.next_tmp();
                        let b_san = self.next_tmp();
                        let _ = writeln!(
                            self.out,
                            "  {a_san} = call i64 @__amda_fp8_sanitize_negzero_i64(i64 {a_raw})"
                        );
                        let _ = writeln!(
                            self.out,
                            "  {b_san} = call i64 @__amda_fp8_sanitize_negzero_i64(i64 {b_raw})"
                        );
                        if scale_fp8 {
                            let raw_vec = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {raw_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.{a_fmt}.{b_fmt}(i64 {a_san}, i64 {b_san}, <4 x float> {acc_cur}, i32 0, i32 0, i32 0)"
                            );
                            let _ = writeln!(
                                self.out,
                                "  {res_vec} = fmul <4 x float> {raw_vec}, <float 4.0, float 4.0, float 4.0, float 4.0>"
                            );
                        } else {
                            let _ = writeln!(
                                self.out,
                                "  {res_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.{a_fmt}.{b_fmt}(i64 {a_san}, i64 {b_san}, <4 x float> {acc_cur}, i32 0, i32 0, i32 0)"
                            );
                        }
                    } else {
                        let _ = writeln!(
                            self.out,
                            "  {res_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.{a_fmt}.{b_fmt}(i64 {a_raw}, i64 {b_raw}, <4 x float> {acc_cur}, i32 0, i32 0, i32 0)"
                        );
                    }
                }
            }
            let _ = acc_llvm;
            sw_res[sw as usize] = res_vec;
        }
        sw_res
    }

    fn emit_mma_cdna_scatter(
        &mut self,
        kind: MmaSyncKind,
        hw_lane: &str,
        sw_res: &[String; 2],
        c_vals: &[String; 4],
    ) -> [String; 4] {
        let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
        let acc_llvm = if is_s8 { "i32" } else { "float" };
        let ptx_lane = self.next_tmp();
        let g = self.next_tmp();
        let t = self.next_tmp();
        let l16 = self.next_tmp();
        let m_hi = self.next_tmp();
        let lg0 = self.next_tmp();
        let lg2 = self.next_tmp();
        let e_idx = self.next_tmp();
        let c0 = self.next_tmp();
        let c1 = self.next_tmp();
        let row0_base = self.next_tmp();
        let row1_base = self.next_tmp();
        let lane_d0 = self.next_tmp();
        let lane_d1 = self.next_tmp();
        let lane_d2 = self.next_tmp();
        let lane_d3 = self.next_tmp();
        let _ = writeln!(self.out, "  {ptx_lane} = and i32 {hw_lane}, 31");
        let _ = writeln!(self.out, "  {g} = lshr i32 {ptx_lane}, 2");
        let _ = writeln!(self.out, "  {t} = and i32 {ptx_lane}, 3");
        let _ = writeln!(self.out, "  {l16} = and i32 {hw_lane}, 15");
        let _ = writeln!(self.out, "  {m_hi} = icmp uge i32 {l16}, 8");
        let _ = writeln!(self.out, "  {lg0} = lshr i32 {g}, 2");
        let _ = writeln!(self.out, "  {lg2} = add i32 {lg0}, 2");
        let _ = writeln!(self.out, "  {e_idx} = and i32 {g}, 3");
        let _ = writeln!(self.out, "  {c0} = shl i32 {t}, 1");
        let _ = writeln!(self.out, "  {c1} = or i32 {c0}, 1");
        let _ = writeln!(self.out, "  {row0_base} = shl i32 {lg0}, 4");
        let _ = writeln!(self.out, "  {row1_base} = shl i32 {lg2}, 4");
        let _ = writeln!(self.out, "  {lane_d0} = or i32 {row0_base}, {c0}");
        let _ = writeln!(self.out, "  {lane_d1} = or i32 {row0_base}, {c1}");
        let _ = writeln!(self.out, "  {lane_d2} = or i32 {row1_base}, {c0}");
        let _ = writeln!(self.out, "  {lane_d3} = or i32 {row1_base}, {c1}");
        let d_lanes = [lane_d0, lane_d1, lane_d2, lane_d3];

        let mut sw_res_i32: [Vec<String>; 2] = [Vec::new(), Vec::new()];
        for sw in 0..2usize {
            let mut res_i32 = Vec::with_capacity(4);
            for e in 0..4u32 {
                let ext = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {ext} = extractelement <4 x {acc_llvm}> {}, i32 {e}",
                    sw_res[sw]
                );
                if is_s8 {
                    res_i32.push(ext);
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast float {ext} to i32");
                    res_i32.push(bc);
                }
            }
            sw_res_i32[sw] = res_i32;
        }
        // Merge subwarp 0 (cols 0..7) and subwarp 1 (cols 8..15) so a single 16-bpermute gather serves both.
        let mut res_merged = Vec::with_capacity(4);
        for (s1, s0) in sw_res_i32[1].iter().zip(&sw_res_i32[0]) {
            let m_e = self.next_tmp();
            let _ = writeln!(self.out, "  {m_e} = select i1 {m_hi}, i32 {s1}, i32 {s0}");
            res_merged.push(m_e);
        }
        let is_sw1 = self.next_tmp();
        let sw_col_off = self.next_tmp();
        let _ = writeln!(self.out, "  {is_sw1} = icmp uge i32 {hw_lane}, 32");
        let _ = writeln!(self.out, "  {sw_col_off} = select i1 {is_sw1}, i32 8, i32 0");
        let mut merged = Vec::with_capacity(4);
        for (k, dl) in d_lanes.iter().enumerate() {
            let dl_eff = self.next_tmp();
            let _ = writeln!(self.out, "  {dl_eff} = or i32 {dl}, {sw_col_off}");
            let mut cands = [String::new(), String::new(), String::new(), String::new()];
            for e in 0..4usize {
                cands[e] = self.emit_bpermute_lane(&dl_eff, &res_merged[e]);
            }
            let picked = self.emit_sel_from_4(&e_idx, &cands);
            let val_acc = if is_s8 {
                picked
            } else {
                let bc = self.next_tmp();
                let _ = writeln!(self.out, "  {bc} = bitcast i32 {picked} to float");
                bc
            };
            let added = self.next_tmp();
            let add_op = if is_s8 { "add" } else { "fadd" };
            let _ = writeln!(self.out, "  {added} = {add_op} {acc_llvm} {val_acc}, {}", c_vals[k]);
            merged.push(added);
        }
        [
            merged[0].clone(),
            merged[1].clone(),
            merged[2].clone(),
            merged[3].clone(),
        ]
    }

    fn get_or_emit_block_full_wave(&mut self) -> String {
        if let Some(full) = &self.block_full_wave {
            return full.clone();
        }
        let m64 = self.next_tmp();
        let ok = self.next_tmp();
        let _ = writeln!(self.out, "  {m64} = call i64 @llvm.amdgcn.ballot.i64(i1 true)");
        let _ = writeln!(self.out, "  {ok} = icmp eq i64 {m64}, -1");
        self.block_full_wave = Some(ok.clone());
        ok
    }

    fn flush_mma_chain_state(&mut self, chain: MmaChainState) {
        if self.block_terminated {
            return;
        }
        self.ensure_open_block();
        let full_wave = self
            .block_full_wave
            .clone()
            .unwrap_or_else(|| self.get_or_emit_block_full_wave());
        let is_s8 = chain.kind == MmaSyncKind::S32S8M16N8K32;
        let acc_ir_ty = if is_s8 { IrType::I32 } else { IrType::F32 };
        let acc_llvm = acc_ir_ty.llvm_ty();
        let hw_lbl = self.next_bb("mma_scatter_hw");
        let done_lbl = self.next_bb("mma_scatter_done");
        let _ = writeln!(
            self.out,
            "  br i1 {full_wave}, label %{hw_lbl}, label %{done_lbl}\n\n{hw_lbl}:"
        );
        let hw_lane = self.emit_special(SpecialReg::LaneId);
        let mut acc0 = self.next_tmp();
        let mut acc1 = self.next_tmp();
        let base_c_vec = self.next_tmp();
        let _ = writeln!(
            self.out,
            "  {acc0} = load <4 x {acc_llvm}>, ptr addrspace(5) {}, align 16",
            chain.acc0_slot
        );
        let _ = writeln!(
            self.out,
            "  {acc1} = load <4 x {acc_llvm}>, ptr addrspace(5) {}, align 16",
            chain.acc1_slot
        );
        let _ = writeln!(
            self.out,
            "  {base_c_vec} = load <4 x {acc_llvm}>, ptr addrspace(5) {}, align 16",
            chain.base_c_slot
        );
        if self.target == IsaTarget::Gfx942 && chain.kind.is_fp8() {
            let s0 = self.next_tmp();
            let s1 = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {s0} = fmul <4 x float> {acc0}, <float 4.0, float 4.0, float 4.0, float 4.0>"
            );
            let _ = writeln!(
                self.out,
                "  {s1} = fmul <4 x float> {acc1}, <float 4.0, float 4.0, float 4.0, float 4.0>"
            );
            acc0 = s0;
            acc1 = s1;
        }
        let c_vals: [String; 4] = core::array::from_fn(|k| {
            let v = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {v} = extractelement <4 x {acc_llvm}> {base_c_vec}, i32 {k}"
            );
            v
        });
        let scattered = self.emit_mma_cdna_scatter(chain.kind, &hw_lane, &[acc0, acc1], &c_vals);
        for (k, val) in scattered.iter().enumerate() {
            self.store_reg(chain.dsts[k], val, acc_ir_ty);
        }
        let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{done_lbl}:");
        self.block_terminated = false;
    }

    fn flush_all_mma_chains(&mut self) {
        if self.active_mma_chains.is_empty() {
            return;
        }
        let chains = std::mem::take(&mut self.active_mma_chains);
        for chain in chains {
            self.flush_mma_chain_state(chain);
        }
    }

    fn flush_mma_chains_overlapping(&mut self, regs: &[u32]) {
        if self.active_mma_chains.is_empty() {
            return;
        }
        let mut to_flush = Vec::new();
        let mut i = 0;
        while i < self.active_mma_chains.len() {
            if self.active_mma_chains[i]
                .dsts
                .iter()
                .any(|r| regs.contains(r))
            {
                to_flush.push(self.active_mma_chains.swap_remove(i));
            } else {
                i += 1;
            }
        }
        for chain in to_flush {
            self.flush_mma_chain_state(chain);
        }
    }

    fn flush_mma_chains_touching_op(&mut self, op: &IrOp) {
        if self.active_mma_chains.is_empty() {
            return;
        }
        let mut to_flush = Vec::new();
        let mut i = 0;
        while i < self.active_mma_chains.len() {
            let dsts = self.active_mma_chains[i].dsts;
            if op_reads_any_reg(op, &dsts) || dsts.iter().any(|&r| op_writes_reg(op, r)) {
                to_flush.push(self.active_mma_chains.swap_remove(i));
            } else {
                i += 1;
            }
        }
        for chain in to_flush {
            self.flush_mma_chain_state(chain);
        }
    }

    fn flush_mma_chains_touching_custom(&mut self, op: &LlvmCustomOp) {
        if self.active_mma_chains.is_empty() {
            return;
        }
        let mut to_flush = Vec::new();
        let mut i = 0;
        while i < self.active_mma_chains.len() {
            let dsts = self.active_mma_chains[i].dsts;
            if custom_op_touches_any_reg(op, &dsts) {
                to_flush.push(self.active_mma_chains.swap_remove(i));
            } else {
                i += 1;
            }
        }
        for chain in to_flush {
            self.flush_mma_chain_state(chain);
        }
    }

    fn regs_dead_in_bb(&self, start_pc: usize, regs: &[u32; 4]) -> bool {
        let mut written = [false; 4];
        let mut pc = start_pc;
        let limit = (start_pc + 256).min(self.kernel.insts.len());
        while pc < limit {
            let inst = &self.kernel.insts[pc];
            if inst.pred.is_some() {
                return false;
            }
            if let Ok(idx) = self
                .kernel
                .llvm_spans
                .binary_search_by_key(&(pc as u32), |s| s.start_pc)
            {
                let span = &self.kernel.llvm_spans[idx];
                if custom_op_touches_any_reg(&span.op, regs) {
                    return false;
                }
                pc = (span.end_pc as usize) + 1;
                continue;
            }
            if matches!(
                inst.op,
                IrOp::Label(_)
                    | IrOp::Branch(_)
                    | IrOp::Barrier
                    | IrOp::MemBar
                    | IrOp::Return
                    | IrOp::Call { .. }
            ) {
                return false;
            }
            if op_reads_any_reg(&inst.op, regs) {
                return false;
            }
            for (k, &r) in regs.iter().enumerate() {
                if op_writes_reg(&inst.op, r) {
                    written[k] = true;
                }
            }
            if written.iter().all(|&w| w) {
                return true;
            }
            pc += 1;
        }
        false
    }

    fn ensure_reg_reads(&mut self, span_by_start: &HashMap<u32, &LlvmSpan>) -> &[u32] {
        if self.lazy_reg_reads.is_none() {
            self.lazy_reg_reads = Some(count_reg_reads_in_kernel(self.kernel, span_by_start));
        }
        self.lazy_reg_reads.as_deref().unwrap_or(&[])
    }

    fn reg_killed_in_bb_unbounded(
        &self,
        start_pc: usize,
        reg: u32,
        span_by_start: &HashMap<u32, &LlvmSpan>,
    ) -> bool {
        let probe = [reg, reg, reg, reg];
        let mut pc = start_pc;
        while pc < self.kernel.insts.len() {
            if let Some(span) = span_by_start.get(&(pc as u32)) {
                let span_end = span.end_pc as usize;
                let has_pred = (pc..=span_end)
                    .any(|idx| self.kernel.insts.get(idx).and_then(|i| i.pred).is_some());
                if has_pred || custom_op_touches_any_reg(&span.op, &probe) {
                    return false;
                }
                pc = span_end + 1;
                continue;
            }
            let inst = &self.kernel.insts[pc];
            if inst.pred.is_some() {
                return false;
            }
            if matches!(
                inst.op,
                IrOp::Label(_) | IrOp::Branch(_) | IrOp::Return | IrOp::Call { .. }
            ) {
                return false;
            }
            if op_reads_any_reg(&inst.op, &probe) {
                return false;
            }
            if op_writes_reg(&inst.op, reg) {
                return true;
            }
            pc += 1;
        }
        false
    }

    fn cluster_regs_dead_after(
        &mut self,
        after_pc: usize,
        regs: &[u32; 4],
        span_by_start: &HashMap<u32, &LlvmSpan>,
    ) -> bool {
        let _ = self.ensure_reg_reads(span_by_start);
        let reads = self.lazy_reg_reads.as_deref().unwrap_or(&[]);
        for &r in regs {
            let single_consumer = reads.get(r as usize).copied() == Some(1);
            if !single_consumer && !self.reg_killed_in_bb_unbounded(after_pc, r, span_by_start) {
                return false;
            }
        }
        true
    }

    fn emit_cdna_cluster_geom(&mut self) -> CdnaClusterGeom {
        let hw_lane = self.emit_special(SpecialReg::LaneId);
        let ptx_lane = self.next_tmp();
        let g = self.next_tmp();
        let t = self.next_tmp();
        let l16 = self.next_tmp();
        let lg = self.next_tmp();
        let g_a = self.next_tmp();
        let m_hi = self.next_tmp();
        let b_in_bounds = self.next_tmp();
        let ga4 = self.next_tmp();
        let lg_bit0 = self.next_tmp();
        let t0 = self.next_tmp();
        let k_hi = self.next_tmp();
        let base_src = self.next_tmp();
        let s_sw0_1 = self.next_tmp();
        let s_sw1_0 = self.next_tmp();
        let s_sw1_1 = self.next_tmp();
        let b_sw_off_even = self.next_tmp();
        let bs_even_0 = self.next_tmp();
        let bs_even_1 = self.next_tmp();
        let b_sw_off_odd = self.next_tmp();
        let bs_odd_0 = self.next_tmp();
        let bs_odd_1 = self.next_tmp();
        let is_sw1 = self.next_tmp();
        let sw_col_off_even = self.next_tmp();
        let sw_col_off_odd = self.next_tmp();
        let lg0 = self.next_tmp();
        let lg2 = self.next_tmp();
        let e_idx = self.next_tmp();
        let c0 = self.next_tmp();
        let c1 = self.next_tmp();
        let row0_base = self.next_tmp();
        let row1_base = self.next_tmp();
        let lane_d0 = self.next_tmp();
        let lane_d1 = self.next_tmp();
        let lane_d2 = self.next_tmp();
        let lane_d3 = self.next_tmp();

        let _ = writeln!(self.out, "  {ptx_lane} = and i32 {hw_lane}, 31");
        let _ = writeln!(self.out, "  {g} = lshr i32 {ptx_lane}, 2");
        let _ = writeln!(self.out, "  {t} = and i32 {ptx_lane}, 3");
        let _ = writeln!(self.out, "  {l16} = and i32 {hw_lane}, 15");
        let _ = writeln!(self.out, "  {lg} = lshr i32 {hw_lane}, 4");
        let _ = writeln!(self.out, "  {g_a} = and i32 {l16}, 7");
        let _ = writeln!(self.out, "  {m_hi} = icmp uge i32 {l16}, 8");
        let _ = writeln!(self.out, "  {b_in_bounds} = icmp ult i32 {l16}, 8");
        let _ = writeln!(self.out, "  {ga4} = shl i32 {g_a}, 2");
        let _ = writeln!(self.out, "  {lg_bit0} = and i32 {lg}, 1");
        let _ = writeln!(self.out, "  {t0} = shl i32 {lg_bit0}, 1");
        let _ = writeln!(self.out, "  {k_hi} = icmp uge i32 {lg}, 2");
        let _ = writeln!(self.out, "  {base_src} = add i32 {ga4}, {t0}");
        let _ = writeln!(self.out, "  {s_sw0_1} = or i32 {base_src}, 1");
        let _ = writeln!(self.out, "  {s_sw1_0} = or i32 {base_src}, 32");
        let _ = writeln!(self.out, "  {s_sw1_1} = or i32 {s_sw1_0}, 1");
        let _ = writeln!(self.out, "  {b_sw_off_even} = select i1 {m_hi}, i32 32, i32 0");
        let _ = writeln!(self.out, "  {bs_even_0} = or i32 {base_src}, {b_sw_off_even}");
        let _ = writeln!(self.out, "  {bs_even_1} = or i32 {bs_even_0}, 1");
        let _ = writeln!(self.out, "  {b_sw_off_odd} = select i1 {m_hi}, i32 0, i32 32");
        let _ = writeln!(self.out, "  {bs_odd_0} = or i32 {base_src}, {b_sw_off_odd}");
        let _ = writeln!(self.out, "  {bs_odd_1} = or i32 {bs_odd_0}, 1");
        let _ = writeln!(self.out, "  {is_sw1} = icmp uge i32 {hw_lane}, 32");
        let _ = writeln!(self.out, "  {sw_col_off_even} = select i1 {is_sw1}, i32 8, i32 0");
        let _ = writeln!(self.out, "  {sw_col_off_odd} = select i1 {is_sw1}, i32 0, i32 8");
        let _ = writeln!(self.out, "  {lg0} = lshr i32 {g}, 2");
        let _ = writeln!(self.out, "  {lg2} = add i32 {lg0}, 2");
        let _ = writeln!(self.out, "  {e_idx} = and i32 {g}, 3");
        let _ = writeln!(self.out, "  {c0} = shl i32 {t}, 1");
        let _ = writeln!(self.out, "  {c1} = or i32 {c0}, 1");
        let _ = writeln!(self.out, "  {row0_base} = shl i32 {lg0}, 4");
        let _ = writeln!(self.out, "  {row1_base} = shl i32 {lg2}, 4");
        let _ = writeln!(self.out, "  {lane_d0} = or i32 {row0_base}, {c0}");
        let _ = writeln!(self.out, "  {lane_d1} = or i32 {row0_base}, {c1}");
        let _ = writeln!(self.out, "  {lane_d2} = or i32 {row1_base}, {c0}");
        let _ = writeln!(self.out, "  {lane_d3} = or i32 {row1_base}, {c1}");

        let d_lanes = [lane_d0, lane_d1, lane_d2, lane_d3];
        let dl_eff_even: [String; 4] = core::array::from_fn(|k| {
            let dl_e = self.next_tmp();
            let _ = writeln!(self.out, "  {dl_e} = or i32 {}, {sw_col_off_even}", d_lanes[k]);
            dl_e
        });
        let dl_eff_odd: [String; 4] = core::array::from_fn(|k| {
            let dl_o = self.next_tmp();
            let _ = writeln!(self.out, "  {dl_o} = or i32 {}, {sw_col_off_odd}", d_lanes[k]);
            dl_o
        });

        CdnaClusterGeom {
            m_hi,
            b_in_bounds,
            k_hi,
            s_sw: [[base_src, s_sw0_1], [s_sw1_0, s_sw1_1]],
            bs_even: [bs_even_0, bs_even_1],
            bs_odd: [bs_odd_0, bs_odd_1],
            e_idx,
            dl_eff_even,
            dl_eff_odd,
        }
    }

    fn emit_cdna_mfma_operand_cast(&mut self, kind: MmaSyncKind, v2_i32: &str) -> String {
        let elem_16 = match self.bf16_abi {
            Bf16OperandAbi::Bfloat => "bfloat",
            Bf16OperandAbi::I16 => "i16",
        };
        match kind {
            MmaSyncKind::F32F16M16N8K16 => {
                let h = self.next_tmp();
                let _ = writeln!(self.out, "  {h} = bitcast <2 x i32> {v2_i32} to <4 x half>");
                h
            }
            MmaSyncKind::F32Bf16M16N8K16 => {
                let bf = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {bf} = bitcast <2 x i32> {v2_i32} to <4 x {elem_16}>"
                );
                bf
            }
            MmaSyncKind::S32S8M16N8K32 => {
                let i64v = self.next_tmp();
                let _ = writeln!(self.out, "  {i64v} = bitcast <2 x i32> {v2_i32} to i64");
                i64v
            }
            MmaSyncKind::F32E4m3E4m3M16N8K32
            | MmaSyncKind::F32E4m3E5m2M16N8K32
            | MmaSyncKind::F32E5m2E4m3M16N8K32
            | MmaSyncKind::F32E5m2E5m2M16N8K32 => {
                let raw = self.next_tmp();
                let _ = writeln!(self.out, "  {raw} = bitcast <2 x i32> {v2_i32} to i64");
                if self.target == IsaTarget::Gfx942 {
                    let san = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {san} = call i64 @__amda_fp8_sanitize_negzero_i64(i64 {raw})"
                    );
                    san
                } else {
                    raw
                }
            }
        }
    }

    fn emit_cdna_mfma_intrinsic(
        &mut self,
        kind: MmaSyncKind,
        a_op: &str,
        b_v2_i32: &str,
        acc_cur: &str,
    ) -> String {
        let elem_16 = match self.bf16_abi {
            Bf16OperandAbi::Bfloat => "bfloat",
            Bf16OperandAbi::I16 => "i16",
        };
        let b_op = self.emit_cdna_mfma_operand_cast(kind, b_v2_i32);
        let res_vec = self.next_tmp();
        match kind {
            MmaSyncKind::F32F16M16N8K16 => {
                let _ = writeln!(
                    self.out,
                    "  {res_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> {a_op}, <4 x half> {b_op}, <4 x float> {acc_cur}, i32 0, i32 0, i32 0)"
                );
            }
            MmaSyncKind::F32Bf16M16N8K16 => {
                let _ = writeln!(
                    self.out,
                    "  {res_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x {elem_16}> {a_op}, <4 x {elem_16}> {b_op}, <4 x float> {acc_cur}, i32 0, i32 0, i32 0)"
                );
            }
            MmaSyncKind::S32S8M16N8K32 => {
                let _ = writeln!(
                    self.out,
                    "  {res_vec} = call <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64 {a_op}, i64 {b_op}, <4 x i32> {acc_cur}, i32 0, i32 0, i32 0)"
                );
            }
            MmaSyncKind::F32E4m3E4m3M16N8K32
            | MmaSyncKind::F32E4m3E5m2M16N8K32
            | MmaSyncKind::F32E5m2E4m3M16N8K32
            | MmaSyncKind::F32E5m2E5m2M16N8K32 => {
                let (a_is_e5m2, b_is_e5m2) = kind.fp8_operand_pair().expect("fp8 pair");
                let a_fmt = if a_is_e5m2 { "bf8" } else { "fp8" };
                let b_fmt = if b_is_e5m2 { "bf8" } else { "fp8" };
                let _ = writeln!(
                    self.out,
                    "  {res_vec} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.{a_fmt}.{b_fmt}(i64 {a_op}, i64 {b_op}, <4 x float> {acc_cur}, i32 0, i32 0, i32 0)"
                );
            }
        }
        res_vec
    }

    fn emit_cdna_cluster_a_ops(
        &mut self,
        kind: MmaSyncKind,
        a: [u32; 4],
        geom: &CdnaClusterGeom,
        caches: &mut CdnaClusterCaches,
    ) -> [String; 2] {
        if let Some((_, ops)) = caches.a_cache.iter().find(|((k, regs), _)| *k == kind && *regs == a)
        {
            return ops.clone();
        }
        let mut a_vals = [String::new(), String::new(), String::new(), String::new()];
        for (i, &ar) in a.iter().enumerate() {
            let (v, t) = self.load_reg(ar);
            a_vals[i] = self.coerce_val(&v, t, IrType::U32);
        }
        let mut out = [String::new(), String::new()];
        for (sw, out_sw) in out.iter_mut().enumerate() {
            let mut a_words = Vec::with_capacity(2);
            for s_lane in &geom.s_sw[sw] {
                let bp_a0 = self.emit_bpermute_lane(s_lane, &a_vals[0]);
                let bp_a1 = self.emit_bpermute_lane(s_lane, &a_vals[1]);
                let bp_a2 = self.emit_bpermute_lane(s_lane, &a_vals[2]);
                let bp_a3 = self.emit_bpermute_lane(s_lane, &a_vals[3]);
                let sel_lo = self.next_tmp();
                let sel_hi = self.next_tmp();
                let aw = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {sel_lo} = select i1 {}, i32 {bp_a2}, i32 {bp_a0}",
                    geom.k_hi
                );
                let _ = writeln!(
                    self.out,
                    "  {sel_hi} = select i1 {}, i32 {bp_a3}, i32 {bp_a1}",
                    geom.k_hi
                );
                let _ = writeln!(
                    self.out,
                    "  {aw} = select i1 {}, i32 {sel_hi}, i32 {sel_lo}",
                    geom.m_hi
                );
                a_words.push(aw);
            }
            let a_v2 = self.emit_i32_vec_from_words(&a_words);
            *out_sw = self.emit_cdna_mfma_operand_cast(kind, &a_v2);
        }
        caches.a_cache.push(((kind, a), out.clone()));
        out
    }

    fn emit_cdna_cluster_b_words(
        &mut self,
        b: [u32; 2],
        odd: bool,
        geom: &CdnaClusterGeom,
        caches: &mut CdnaClusterCaches,
    ) -> [String; 2] {
        let table = if odd {
            &caches.b_odd_cache
        } else {
            &caches.b_even_cache
        };
        if let Some((_, words)) = table.iter().find(|(regs, _)| *regs == b) {
            return words.clone();
        }
        let (v0, t0) = self.load_reg(b[0]);
        let b0 = self.coerce_val(&v0, t0, IrType::U32);
        let (v1, t1) = self.load_reg(b[1]);
        let b1 = self.coerce_val(&v1, t1, IrType::U32);
        let bs_lanes = if odd { &geom.bs_odd } else { &geom.bs_even };
        let words: [String; 2] = core::array::from_fn(|i| {
            let bp0 = self.emit_bpermute_lane(&bs_lanes[i], &b0);
            let bp1 = self.emit_bpermute_lane(&bs_lanes[i], &b1);
            let sel = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {sel} = select i1 {}, i32 {bp1}, i32 {bp0}",
                geom.k_hi
            );
            sel
        });
        if odd {
            caches.b_odd_cache.push((b, words.clone()));
        } else {
            caches.b_even_cache.push((b, words.clone()));
        }
        words
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_cdna_paired_mfma_step(
        &mut self,
        kind: MmaSyncKind,
        a: [u32; 4],
        b0: [u32; 2],
        b1: [u32; 2],
        acc_in: [&str; 2],
        geom: &CdnaClusterGeom,
        caches: &mut CdnaClusterCaches,
    ) -> [String; 2] {
        let a_ops = self.emit_cdna_cluster_a_ops(kind, a, geom, caches);
        let b0_even = self.emit_cdna_cluster_b_words(b0, false, geom, caches);
        let b1_odd = self.emit_cdna_cluster_b_words(b1, true, geom, caches);
        let b_sw0_words: Vec<String> = (0..2)
            .map(|i| {
                let w = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {w} = select i1 {}, i32 {}, i32 {}",
                    geom.m_hi, b1_odd[i], b0_even[i]
                );
                w
            })
            .collect();
        let b_sw1_words: Vec<String> = (0..2)
            .map(|i| {
                let w = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {w} = select i1 {}, i32 {}, i32 {}",
                    geom.m_hi, b0_even[i], b1_odd[i]
                );
                w
            })
            .collect();
        let b_sw0_v2 = self.emit_i32_vec_from_words(&b_sw0_words);
        let b_sw1_v2 = self.emit_i32_vec_from_words(&b_sw1_words);
        let r0 = self.emit_cdna_mfma_intrinsic(kind, &a_ops[0], &b_sw0_v2, acc_in[0]);
        let r1 = self.emit_cdna_mfma_intrinsic(kind, &a_ops[1], &b_sw1_v2, acc_in[1]);
        [r0, r1]
    }

    fn emit_cdna_single_mfma_step(
        &mut self,
        kind: MmaSyncKind,
        a: [u32; 4],
        b: [u32; 2],
        acc_in: [&str; 2],
        geom: &CdnaClusterGeom,
        caches: &mut CdnaClusterCaches,
    ) -> [String; 2] {
        let a_ops = self.emit_cdna_cluster_a_ops(kind, a, geom, caches);
        let b_even = self.emit_cdna_cluster_b_words(b, false, geom, caches);
        let b_sw0_words: Vec<String> = (0..2)
            .map(|i| {
                let w = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {w} = select i1 {}, i32 {}, i32 0",
                    geom.b_in_bounds, b_even[i]
                );
                w
            })
            .collect();
        let b_sw1_words: Vec<String> = (0..2)
            .map(|i| {
                let w = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {w} = select i1 {}, i32 {}, i32 0",
                    geom.m_hi, b_even[i]
                );
                w
            })
            .collect();
        let b_sw0_v2 = self.emit_i32_vec_from_words(&b_sw0_words);
        let b_sw1_v2 = self.emit_i32_vec_from_words(&b_sw1_words);
        let r0 = self.emit_cdna_mfma_intrinsic(kind, &a_ops[0], &b_sw0_v2, acc_in[0]);
        let r1 = self.emit_cdna_mfma_intrinsic(kind, &a_ops[1], &b_sw1_v2, acc_in[1]);
        [r0, r1]
    }

    fn emit_cdna_cluster_scatter_one(
        &mut self,
        is_s8: bool,
        res_merged: &[String; 4],
        dl_effs: &[String; 4],
        e_idx: &str,
        base_c: &[String; 4],
        dsts: [u32; 4],
    ) {
        let acc_ir_ty = if is_s8 { IrType::I32 } else { IrType::F32 };
        let acc_llvm = acc_ir_ty.llvm_ty();
        let add_op = if is_s8 { "add" } else { "fadd" };
        for k in 0..4usize {
            let mut cands = [String::new(), String::new(), String::new(), String::new()];
            for e in 0..4usize {
                cands[e] = self.emit_bpermute_lane(&dl_effs[k], &res_merged[e]);
            }
            let picked = self.emit_sel_from_4(e_idx, &cands);
            let val_acc = if is_s8 {
                picked
            } else {
                let bc = self.next_tmp();
                let _ = writeln!(self.out, "  {bc} = bitcast i32 {picked} to float");
                bc
            };
            let added = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {added} = {add_op} {acc_llvm} {val_acc}, {}",
                base_c[k]
            );
            self.store_reg(dsts[k], &added, acc_ir_ty);
        }
    }

    fn extract_cdna_acc_i32_words(
        &mut self,
        kind: MmaSyncKind,
        mut acc_sw0: String,
        mut acc_sw1: String,
    ) -> [[String; 4]; 2] {
        let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
        let acc_llvm = if is_s8 { "i32" } else { "float" };
        if self.target == IsaTarget::Gfx942 && kind.is_fp8() {
            let s0 = self.next_tmp();
            let s1 = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {s0} = fmul <4 x float> {acc_sw0}, <float 4.0, float 4.0, float 4.0, float 4.0>"
            );
            let _ = writeln!(
                self.out,
                "  {s1} = fmul <4 x float> {acc_sw1}, <float 4.0, float 4.0, float 4.0, float 4.0>"
            );
            acc_sw0 = s0;
            acc_sw1 = s1;
        }
        let vecs = [acc_sw0, acc_sw1];
        core::array::from_fn(|sw| {
            core::array::from_fn(|e| {
                let ext = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {ext} = extractelement <4 x {acc_llvm}> {}, i32 {e}",
                    vecs[sw]
                );
                if is_s8 {
                    ext
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast float {ext} to i32");
                    bc
                }
            })
        })
    }

    fn flush_cdna_cluster_chain(&mut self, chain: CdnaClusterChain, geom: &CdnaClusterGeom) {
        match chain {
            CdnaClusterChain::Single {
                kind,
                dsts,
                acc_sw0,
                acc_sw1,
                base_c,
            } => {
                let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
                let sw_i32 = self.extract_cdna_acc_i32_words(kind, acc_sw0, acc_sw1);
                let merged: [String; 4] = core::array::from_fn(|e| {
                    let m_e = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {m_e} = select i1 {}, i32 {}, i32 {}",
                        geom.m_hi, sw_i32[1][e], sw_i32[0][e]
                    );
                    m_e
                });
                self.emit_cdna_cluster_scatter_one(
                    is_s8,
                    &merged,
                    &geom.dl_eff_even,
                    &geom.e_idx,
                    &base_c,
                    dsts,
                );
            }
            CdnaClusterChain::Paired {
                kind,
                dsts0,
                dsts1,
                acc_sw0,
                acc_sw1,
                base_c0,
                base_c1,
            } => {
                let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
                let sw_i32 = self.extract_cdna_acc_i32_words(kind, acc_sw0, acc_sw1);
                let merged0: [String; 4] = core::array::from_fn(|e| {
                    let m_e = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {m_e} = select i1 {}, i32 {}, i32 {}",
                        geom.m_hi, sw_i32[1][e], sw_i32[0][e]
                    );
                    m_e
                });
                let merged1: [String; 4] = core::array::from_fn(|e| {
                    let m_e = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {m_e} = select i1 {}, i32 {}, i32 {}",
                        geom.m_hi, sw_i32[0][e], sw_i32[1][e]
                    );
                    m_e
                });
                self.emit_cdna_cluster_scatter_one(
                    is_s8,
                    &merged0,
                    &geom.dl_eff_even,
                    &geom.e_idx,
                    &base_c0,
                    dsts0,
                );
                self.emit_cdna_cluster_scatter_one(
                    is_s8,
                    &merged1,
                    &geom.dl_eff_odd,
                    &geom.e_idx,
                    &base_c1,
                    dsts1,
                );
            }
        }
    }

    fn flush_cluster_chains_overlapping(
        &mut self,
        chains: &mut Vec<CdnaClusterChain>,
        regs: &[u32],
        skip_idx: Option<usize>,
        geom: &CdnaClusterGeom,
    ) {
        let mut i = 0usize;
        let mut skipped_seen = false;
        while i < chains.len() {
            let is_skipped = !skipped_seen && skip_idx == Some(i);
            if is_skipped {
                skipped_seen = true;
                i += 1;
                continue;
            }
            if chains[i].overlaps_regs(regs) {
                let ch = chains.remove(i);
                self.flush_cdna_cluster_chain(ch, geom);
            } else {
                i += 1;
            }
        }
    }

    fn emit_mma_cluster_cdna(
        &mut self,
        start_pc: usize,
        end_pc: usize,
        span_by_start: &HashMap<u32, &LlvmSpan>,
    ) {
        let allow_k_chain = true;
        let max_cluster_chains: usize = 16;
        self.ensure_open_block();
        self.flush_all_mma_chains();

        let full_wave = self.get_or_emit_block_full_wave();
        let hw_lbl = self.next_bb("mma_cluster_hw");
        let fb_lbl = self.next_bb("mma_cluster_fb");
        let done_lbl = self.next_bb("mma_cluster_done");
        let _ = writeln!(
            self.out,
            "  br i1 {full_wave}, label %{hw_lbl}, label %{fb_lbl}\n\n{hw_lbl}:"
        );

        let geom = self.emit_cdna_cluster_geom();
        let mut caches = CdnaClusterCaches::default();
        let mut chains: Vec<CdnaClusterChain> = Vec::new();
        let hw_supported = |target: IsaTarget, kind: MmaSyncKind| -> bool {
            !kind.is_fp8() || matches!(target, IsaTarget::Gfx942 | IsaTarget::Gfx950)
        };
        let dsts_distinct_4 = |d: [u32; 4]| -> bool {
            (0..4).all(|i| ((i + 1)..4).all(|j| d[i] != d[j]))
        };
        let dsts_distinct_8 = |d0: [u32; 4], d1: [u32; 4]| -> bool {
            dsts_distinct_4(d0) && dsts_distinct_4(d1) && !d0.iter().any(|r| d1.contains(r))
        };

        let mut idx = start_pc;
        while idx < end_pc {
            self.current_pc = idx as u32;
            let op = &self.kernel.insts[idx].op;
            let IrOp::MmaSync {
                kind: k0,
                dsts: d0,
                a: a0,
                b: b0,
                c: c0,
            } = *op
            else {
                // Flush any active chains read or written by this non-MMA instruction.
                let mut i = 0usize;
                while i < chains.len() {
                    if chains[i].touches_op(op) {
                        let ch = chains.remove(i);
                        self.flush_cdna_cluster_chain(ch, &geom);
                    } else {
                        i += 1;
                    }
                }
                self.emit_op(op);
                caches.invalidate_op_writes(op);
                idx += 1;
                continue;
            };

            // Check if we can pair `idx` with a subsequent `MmaSync` sharing `(k0, a0)`,
            // optionally hoisting pure register/non-store prep ops in `idx + 1 .. pair_pc`
            // that neither touch `d0` nor overwrite `a0, b0, c0`.
            let pair_cand = if hw_supported(self.target, k0)
                && dsts_distinct_4(d0)
                && !a0.iter().chain(b0.iter()).any(|r| d0.contains(r))
            {
                let mut scan = idx + 1;
                let mut hoist_ok = true;
                while scan < end_pc {
                    let mid = &self.kernel.insts[scan].op;
                    if matches!(mid, IrOp::MmaSync { .. }) {
                        break;
                    }
                    if matches!(mid, IrOp::Store { .. } | IrOp::Atomic { .. })
                        || op_reads_any_reg(mid, &d0)
                        || d0
                            .iter()
                            .chain(a0.iter())
                            .chain(b0.iter())
                            .chain(c0.iter())
                            .any(|&r| op_writes_reg(mid, r))
                    {
                        hoist_ok = false;
                        break;
                    }
                    scan += 1;
                }
                if hoist_ok && scan < end_pc {
                    if let IrOp::MmaSync {
                        kind: k1,
                        dsts: d1,
                        a: a1,
                        b: b1,
                        c: c1,
                    } = self.kernel.insts[scan].op
                    {
                        let ab_disjoint = !a0
                            .iter()
                            .chain(b0.iter())
                            .chain(b1.iter())
                            .any(|r| d0.contains(r) || d1.contains(r));
                        let c1_no_d0 = !c1.iter().any(|r| d0.contains(r));
                        if k1 == k0
                            && a1 == a0
                            && dsts_distinct_8(d0, d1)
                            && ab_disjoint
                            && c1_no_d0
                        {
                            Some((scan, d1, b1, c1))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((pair_pc, d1, b1, c1)) = pair_cand {
                // Hoist independent prep ops `idx + 1 .. pair_pc` first.
                for mid_pc in (idx + 1)..pair_pc {
                    self.current_pc = mid_pc as u32;
                    let mid_op = &self.kernel.insts[mid_pc].op;
                    let mut i = 0usize;
                    while i < chains.len() {
                        if chains[i].touches_op(mid_op) {
                            let ch = chains.remove(i);
                            self.flush_cdna_cluster_chain(ch, &geom);
                        } else {
                            i += 1;
                        }
                    }
                    self.emit_op(mid_op);
                    caches.invalidate_op_writes(mid_op);
                }
                self.current_pc = pair_pc as u32;

                // Check if `(op0, op1)` continues an existing `CdnaClusterChain::Paired`.
                let ab_touches_prev_c = a0
                    .iter()
                    .chain(b0.iter())
                    .chain(b1.iter())
                    .any(|r| c0.contains(r) || c1.contains(r));
                let mut cont_pos = None;
                if !ab_touches_prev_c {
                    let cand_pos = chains.iter().position(|ch| {
                        matches!(
                            ch,
                            CdnaClusterChain::Paired {
                                kind,
                                dsts0,
                                dsts1,
                                ..
                            } if *kind == k0 && *dsts0 == c0 && *dsts1 == c1
                        )
                    });
                    if let Some(p) = cand_pos {
                        let d0_ok = c0 == d0
                            || (!d0.iter().any(|r| c0.contains(r) || c1.contains(r))
                                && self.cluster_regs_dead_after(
                                    pair_pc + 1,
                                    &c0,
                                    span_by_start,
                                ));
                        let d1_ok = c1 == d1
                            || (!d1.iter().any(|r| c0.contains(r) || c1.contains(r))
                                && self.cluster_regs_dead_after(
                                    pair_pc + 1,
                                    &c1,
                                    span_by_start,
                                ));
                        if d0_ok && d1_ok {
                            cont_pos = Some(p);
                        }
                    }
                }

                if let Some(p) = cont_pos {
                    let mut check_regs = Vec::with_capacity(16);
                    check_regs.extend_from_slice(&d0);
                    check_regs.extend_from_slice(&d1);
                    check_regs.extend_from_slice(&a0);
                    check_regs.extend_from_slice(&b0);
                    check_regs.extend_from_slice(&b1);
                    self.flush_cluster_chains_overlapping(&mut chains, &check_regs, Some(p), &geom);
                    let pos = chains
                        .iter()
                        .position(|ch| {
                            matches!(
                                ch,
                                CdnaClusterChain::Paired {
                                    kind,
                                    dsts0,
                                    dsts1,
                                    ..
                                } if *kind == k0 && *dsts0 == c0 && *dsts1 == c1
                            )
                        })
                        .expect("paired chain preserved");
                    let (prev_sw0, prev_sw1) = match &chains[pos] {
                        CdnaClusterChain::Paired {
                            acc_sw0, acc_sw1, ..
                        } => (acc_sw0.clone(), acc_sw1.clone()),
                        CdnaClusterChain::Single { .. } => unreachable!(),
                    };
                    let nxt = self.emit_cdna_paired_mfma_step(
                        k0,
                        a0,
                        b0,
                        b1,
                        [&prev_sw0, &prev_sw1],
                        &geom,
                        &mut caches,
                    );
                    if let CdnaClusterChain::Paired {
                        dsts0,
                        dsts1,
                        acc_sw0,
                        acc_sw1,
                        ..
                    } = &mut chains[pos]
                    {
                        *dsts0 = d0;
                        *dsts1 = d1;
                        *acc_sw0 = nxt[0].clone();
                        *acc_sw1 = nxt[1].clone();
                    }
                    caches.invalidate_regs(&d0);
                    caches.invalidate_regs(&d1);
                    idx = pair_pc + 1;
                    continue;
                }

                // Start a fresh paired chain.
                let mut touched = Vec::with_capacity(24);
                touched.extend_from_slice(&d0);
                touched.extend_from_slice(&d1);
                touched.extend_from_slice(&a0);
                touched.extend_from_slice(&b0);
                touched.extend_from_slice(&b1);
                touched.extend_from_slice(&c0);
                touched.extend_from_slice(&c1);
                self.flush_cluster_chains_overlapping(&mut chains, &touched, None, &geom);
                if chains.len() >= max_cluster_chains {
                    let evicted = chains.remove(0);
                    self.flush_cdna_cluster_chain(evicted, &geom);
                }
                let is_s8 = k0 == MmaSyncKind::S32S8M16N8K32;
                let acc_ir_ty = if is_s8 { IrType::I32 } else { IrType::F32 };
                let base_c0: [String; 4] = core::array::from_fn(|i| {
                    let (v, t) = self.load_reg(c0[i]);
                    self.coerce_val(&v, t, acc_ir_ty)
                });
                let base_c1: [String; 4] = core::array::from_fn(|i| {
                    let (v, t) = self.load_reg(c1[i]);
                    self.coerce_val(&v, t, acc_ir_ty)
                });
                let nxt = self.emit_cdna_paired_mfma_step(
                    k0,
                    a0,
                    b0,
                    b1,
                    ["zeroinitializer", "zeroinitializer"],
                    &geom,
                    &mut caches,
                );
                caches.invalidate_regs(&d0);
                caches.invalidate_regs(&d1);
                if allow_k_chain {
                    chains.push(CdnaClusterChain::Paired {
                        kind: k0,
                        dsts0: d0,
                        dsts1: d1,
                        acc_sw0: nxt[0].clone(),
                        acc_sw1: nxt[1].clone(),
                        base_c0,
                        base_c1,
                    });
                } else {
                    self.flush_cdna_cluster_chain(
                        CdnaClusterChain::Paired {
                            kind: k0,
                            dsts0: d0,
                            dsts1: d1,
                            acc_sw0: nxt[0].clone(),
                            acc_sw1: nxt[1].clone(),
                            base_c0,
                            base_c1,
                        },
                        &geom,
                    );
                }
                idx = pair_pc + 1;
                continue;
            }

            // Single (unpaired) MmaSync inside the cluster.
            let is_s8 = k0 == MmaSyncKind::S32S8M16N8K32;
            let acc_ir_ty = if is_s8 { IrType::I32 } else { IrType::F32 };
            let ab_overlap = a0.iter().chain(b0.iter()).any(|r| d0.contains(r));
            if !hw_supported(self.target, k0) {
                let mut touched = Vec::with_capacity(14);
                touched.extend_from_slice(&d0);
                touched.extend_from_slice(&a0);
                touched.extend_from_slice(&b0);
                touched.extend_from_slice(&c0);
                self.flush_cluster_chains_overlapping(&mut chains, &touched, None, &geom);
                let hw_lane = self.emit_special(SpecialReg::LaneId);
                let a_vals: Vec<String> = a0
                    .iter()
                    .map(|&r| {
                        let (v, t) = self.load_reg(r);
                        self.coerce_val(&v, t, IrType::U32)
                    })
                    .collect();
                let b_vals: Vec<String> = b0
                    .iter()
                    .map(|&r| {
                        let (v, t) = self.load_reg(r);
                        self.coerce_val(&v, t, IrType::U32)
                    })
                    .collect();
                let c_vals: Vec<String> = c0
                    .iter()
                    .map(|&r| {
                        let (v, t) = self.load_reg(r);
                        self.coerce_val(&v, t, acc_ir_ty)
                    })
                    .collect();
                let fb_res = self.emit_mma_fb_call(k0, &hw_lane, &a_vals, &b_vals, &c_vals);
                for (i, val) in fb_res.iter().enumerate() {
                    self.store_reg(d0[i], val, acc_ir_ty);
                }
                caches.invalidate_regs(&d0);
                idx += 1;
                continue;
            }

            if dsts_distinct_4(d0) && !ab_overlap {
                let ab_touches_c = a0.iter().chain(b0.iter()).any(|r| c0.contains(r));
                let mut cont_pos = None;
                if !ab_touches_c {
                    let cand_pos = chains.iter().position(|ch| {
                        matches!(
                            ch,
                            CdnaClusterChain::Single { kind, dsts, .. }
                                if *kind == k0 && *dsts == c0
                        )
                    });
                    if let Some(p) = cand_pos {
                        let d_ok = c0 == d0
                            || (!d0.iter().any(|r| c0.contains(r))
                                && self.cluster_regs_dead_after(idx + 1, &c0, span_by_start));
                        if d_ok {
                            cont_pos = Some(p);
                        }
                    }
                }

                if let Some(p) = cont_pos {
                    let mut check_regs = Vec::with_capacity(10);
                    check_regs.extend_from_slice(&d0);
                    check_regs.extend_from_slice(&a0);
                    check_regs.extend_from_slice(&b0);
                    self.flush_cluster_chains_overlapping(&mut chains, &check_regs, Some(p), &geom);
                    let pos = chains
                        .iter()
                        .position(|ch| {
                            matches!(
                                ch,
                                CdnaClusterChain::Single { kind, dsts, .. }
                                    if *kind == k0 && *dsts == c0
                            )
                        })
                        .expect("single chain preserved");
                    let (prev_sw0, prev_sw1) = match &chains[pos] {
                        CdnaClusterChain::Single {
                            acc_sw0, acc_sw1, ..
                        } => (acc_sw0.clone(), acc_sw1.clone()),
                        CdnaClusterChain::Paired { .. } => unreachable!(),
                    };
                    let nxt = self.emit_cdna_single_mfma_step(
                        k0,
                        a0,
                        b0,
                        [&prev_sw0, &prev_sw1],
                        &geom,
                        &mut caches,
                    );
                    if let CdnaClusterChain::Single {
                        dsts,
                        acc_sw0,
                        acc_sw1,
                        ..
                    } = &mut chains[pos]
                    {
                        *dsts = d0;
                        *acc_sw0 = nxt[0].clone();
                        *acc_sw1 = nxt[1].clone();
                    }
                    caches.invalidate_regs(&d0);
                    idx += 1;
                    continue;
                }

                let mut touched = Vec::with_capacity(14);
                touched.extend_from_slice(&d0);
                touched.extend_from_slice(&a0);
                touched.extend_from_slice(&b0);
                touched.extend_from_slice(&c0);
                self.flush_cluster_chains_overlapping(&mut chains, &touched, None, &geom);
                if chains.len() >= max_cluster_chains {
                    let evicted = chains.remove(0);
                    self.flush_cdna_cluster_chain(evicted, &geom);
                }
                let base_c: [String; 4] = core::array::from_fn(|i| {
                    let (v, t) = self.load_reg(c0[i]);
                    self.coerce_val(&v, t, acc_ir_ty)
                });
                let nxt = self.emit_cdna_single_mfma_step(
                    k0,
                    a0,
                    b0,
                    ["zeroinitializer", "zeroinitializer"],
                    &geom,
                    &mut caches,
                );
                caches.invalidate_regs(&d0);
                if allow_k_chain {
                    chains.push(CdnaClusterChain::Single {
                        kind: k0,
                        dsts: d0,
                        acc_sw0: nxt[0].clone(),
                        acc_sw1: nxt[1].clone(),
                        base_c,
                    });
                } else {
                    self.flush_cdna_cluster_chain(
                        CdnaClusterChain::Single {
                            kind: k0,
                            dsts: d0,
                            acc_sw0: nxt[0].clone(),
                            acc_sw1: nxt[1].clone(),
                            base_c,
                        },
                        &geom,
                    );
                }
                idx += 1;
                continue;
            }

            // Aliasing `dsts` (`d0` overlaps `a0`/`b0` or has duplicate reg IDs): flush and scatter immediately.
            let mut touched = Vec::with_capacity(14);
            touched.extend_from_slice(&d0);
            touched.extend_from_slice(&a0);
            touched.extend_from_slice(&b0);
            touched.extend_from_slice(&c0);
            self.flush_cluster_chains_overlapping(&mut chains, &touched, None, &geom);
            let base_c: [String; 4] = core::array::from_fn(|i| {
                let (v, t) = self.load_reg(c0[i]);
                self.coerce_val(&v, t, acc_ir_ty)
            });
            let nxt = self.emit_cdna_single_mfma_step(
                k0,
                a0,
                b0,
                ["zeroinitializer", "zeroinitializer"],
                &geom,
                &mut caches,
            );
            self.flush_cdna_cluster_chain(
                CdnaClusterChain::Single {
                    kind: k0,
                    dsts: d0,
                    acc_sw0: nxt[0].clone(),
                    acc_sw1: nxt[1].clone(),
                    base_c,
                },
                &geom,
            );
            caches.invalidate_regs(&d0);
            idx += 1;
        }

        for ch in chains {
            self.flush_cdna_cluster_chain(ch, &geom);
        }
        let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{fb_lbl}:");
        self.block_terminated = false;

        // Cold partial-wave (<64 active lanes) fallback block: straight-line sequential semantics.
        let fb_lane = self.emit_special(SpecialReg::LaneId);
        for fb_pc in start_pc..end_pc {
            self.current_pc = fb_pc as u32;
            let op = &self.kernel.insts[fb_pc].op;
            if let IrOp::MmaSync {
                kind,
                dsts,
                a,
                b,
                c,
            } = *op
            {
                let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
                let acc_ir_ty = if is_s8 { IrType::I32 } else { IrType::F32 };
                let a_vals: Vec<String> = a
                    .iter()
                    .map(|&r| {
                        let (v, t) = self.load_reg(r);
                        self.coerce_val(&v, t, IrType::U32)
                    })
                    .collect();
                let b_vals: Vec<String> = b
                    .iter()
                    .map(|&r| {
                        let (v, t) = self.load_reg(r);
                        self.coerce_val(&v, t, IrType::U32)
                    })
                    .collect();
                let c_vals: Vec<String> = c
                    .iter()
                    .map(|&r| {
                        let (v, t) = self.load_reg(r);
                        self.coerce_val(&v, t, acc_ir_ty)
                    })
                    .collect();
                let fb_res = self.emit_mma_fb_call(kind, &fb_lane, &a_vals, &b_vals, &c_vals);
                for (i, val) in fb_res.iter().enumerate() {
                    self.store_reg(dsts[i], val, acc_ir_ty);
                }
            } else {
                self.emit_op(op);
            }
        }
        if !self.block_terminated {
            let _ = writeln!(self.out, "  br label %{done_lbl}");
        }
        let _ = writeln!(self.out, "\n{done_lbl}:");
        self.block_terminated = false;
    }

    fn can_mma_chain_continue(&self, start_pc: usize, dsts: [u32; 4], kind: MmaSyncKind) -> bool {
        let mut pc = start_pc + 1;
        let limit = (start_pc + 256).min(self.kernel.insts.len());
        while pc < limit {
            let inst = &self.kernel.insts[pc];
            if inst.pred.is_some() {
                return false;
            }
            if let Ok(idx) = self
                .kernel
                .llvm_spans
                .binary_search_by_key(&(pc as u32), |s| s.start_pc)
            {
                let span = &self.kernel.llvm_spans[idx];
                if custom_op_touches_any_reg(&span.op, &dsts) {
                    return false;
                }
                pc = (span.end_pc as usize) + 1;
                continue;
            }
            match &inst.op {
                IrOp::Label(_)
                | IrOp::Branch(_)
                | IrOp::Barrier
                | IrOp::MemBar
                | IrOp::Return
                | IrOp::Call { .. } => return false,
                IrOp::MmaSync {
                    kind: k2,
                    dsts: d2,
                    a: a2,
                    b: b2,
                    c: c2,
                } => {
                    let ab_hits = a2.iter().chain(b2.iter()).any(|r| dsts.contains(r));
                    if *k2 == kind && *d2 == dsts && *c2 == dsts && !ab_hits {
                        return true;
                    }
                    if *k2 == kind
                        && *c2 == dsts
                        && !ab_hits
                        && !d2.iter().any(|r| dsts.contains(r))
                        && self.regs_dead_in_bb(pc + 1, &dsts)
                    {
                        return true;
                    }
                    if d2.iter().chain(a2.iter()).chain(b2.iter()).chain(c2.iter()).any(|r| dsts.contains(r)) {
                        return false;
                    }
                }
                other => {
                    if op_reads_any_reg(other, &dsts) || dsts.iter().any(|&r| op_writes_reg(other, r)) {
                        return false;
                    }
                }
            }
            pc += 1;
        }
        false
    }

    fn emit_mma_sync_llvm(
        &mut self,
        kind: MmaSyncKind,
        dsts: [u32; 4],
        a: [u32; 4],
        b: [u32; 2],
        c: [u32; 4],
    ) {
        let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
        let is_bf16 = kind == MmaSyncKind::F32Bf16M16N8K16;
        let wave32 = self.target.native_wave_size() == 32;
        let hw_supported =
            !kind.is_fp8() || matches!(self.target, IsaTarget::Gfx942 | IsaTarget::Gfx950);
        let acc_ir_ty = if is_s8 { IrType::I32 } else { IrType::F32 };
        let acc_llvm = acc_ir_ty.llvm_ty();

        // CDNA Wave64 K-chain accumulator threading: keep <4 x float>/<4 x i32> in native MFMA
        // register layout across chained `mma.sync` ops and run the 16-bpermute scatter once.
        let cur_inst_pred = self
            .kernel
            .insts
            .get(self.current_pc as usize)
            .and_then(|i| i.pred);
        let dsts_distinct = (0..4).all(|i| ((i + 1)..4).all(|j| dsts[i] != dsts[j]));
        let ab_overlap_dsts = a.iter().chain(b.iter()).any(|r| dsts.contains(r));
        const MAX_ACTIVE_MMA_CHAINS: usize = 4;
        if hw_supported
            && !wave32
            && !self.lds_spill
            && cur_inst_pred.is_none()
            && dsts_distinct
            && !ab_overlap_dsts
        {
            // Check if continuing an existing active chain (in-place or dead-source SSA move).
            let cont_idx = self.active_mma_chains.iter().position(|ch| {
                ch.kind == kind
                    && ch.dsts == c
                    && (c == dsts
                        || (!dsts.iter().any(|r| ch.dsts.contains(r))
                            && self.regs_dead_in_bb(self.current_pc as usize + 1, &c)))
            });
            if let Some(_idx) = cont_idx {
                if c != dsts {
                    self.flush_mma_chains_overlapping(&dsts);
                }
                // Re-locate after potential flush.
                let idx = self
                    .active_mma_chains
                    .iter()
                    .position(|ch| ch.kind == kind && ch.dsts == c)
                    .expect("active chain must remain after disjoint flush");
                let acc0_slot = self.active_mma_chains[idx].acc0_slot.clone();
                let acc1_slot = self.active_mma_chains[idx].acc1_slot.clone();
                let mut a_vals = Vec::with_capacity(4);
                for &ar in &a {
                    let (v, t) = self.load_reg(ar);
                    a_vals.push(self.coerce_val(&v, t, IrType::U32));
                }
                let mut b_vals = Vec::with_capacity(2);
                for &br in &b {
                    let (v, t) = self.load_reg(br);
                    b_vals.push(self.coerce_val(&v, t, IrType::U32));
                }
                let full_wave = self.get_or_emit_block_full_wave();
                let hw_lane = self.emit_special(SpecialReg::LaneId);
                let hw_lbl = self.next_bb("mma_hw");
                let fb_lbl = self.next_bb("mma_fb");
                let done_lbl = self.next_bb("mma_done");
                let _ = writeln!(
                    self.out,
                    "  br i1 {full_wave}, label %{hw_lbl}, label %{fb_lbl}\n\n{hw_lbl}:"
                );
                let prev0 = self.next_tmp();
                let prev1 = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {prev0} = load <4 x {acc_llvm}>, ptr addrspace(5) {acc0_slot}, align 16"
                );
                let _ = writeln!(
                    self.out,
                    "  {prev1} = load <4 x {acc_llvm}>, ptr addrspace(5) {acc1_slot}, align 16"
                );
                let nxt = self.emit_mma_cdna_mfma_step(
                    kind,
                    &hw_lane,
                    &a_vals,
                    &b_vals,
                    [&prev0, &prev1],
                    false,
                );
                let _ = writeln!(
                    self.out,
                    "  store <4 x {acc_llvm}> {}, ptr addrspace(5) {acc0_slot}, align 16",
                    nxt[0]
                );
                let _ = writeln!(
                    self.out,
                    "  store <4 x {acc_llvm}> {}, ptr addrspace(5) {acc1_slot}, align 16",
                    nxt[1]
                );
                let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{fb_lbl}:");
                let mut c_vals_fb = Vec::with_capacity(4);
                for &cr in &c {
                    let (v, t) = self.load_reg(cr);
                    c_vals_fb.push(self.coerce_val(&v, t, acc_ir_ty));
                }
                let fb_res = self.emit_mma_fb_call(kind, &hw_lane, &a_vals, &b_vals, &c_vals_fb);
                for (k, val) in fb_res.iter().enumerate() {
                    self.store_reg(dsts[k], val, acc_ir_ty);
                }
                let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{done_lbl}:");
                self.block_terminated = false;
                if c != dsts {
                    self.active_mma_chains[idx].dsts = dsts;
                }
                return;
            }

            // Not continuing an existing chain: flush any overlapping chains first.
            let mut touched = Vec::with_capacity(14);
            touched.extend_from_slice(&dsts);
            touched.extend_from_slice(&a);
            touched.extend_from_slice(&b);
            touched.extend_from_slice(&c);
            self.flush_mma_chains_overlapping(&touched);

            if self.active_mma_chains.len() < MAX_ACTIVE_MMA_CHAINS
                && (c == dsts || !c.iter().any(|r| dsts.contains(r)))
                && self.can_mma_chain_continue(self.current_pc as usize, dsts, kind)
            {
                let mut a_vals = Vec::with_capacity(4);
                for &ar in &a {
                    let (v, t) = self.load_reg(ar);
                    a_vals.push(self.coerce_val(&v, t, IrType::U32));
                }
                let mut b_vals = Vec::with_capacity(2);
                for &br in &b {
                    let (v, t) = self.load_reg(br);
                    b_vals.push(self.coerce_val(&v, t, IrType::U32));
                }
                let mut c_vals = Vec::with_capacity(4);
                for &cr in &c {
                    let (v, t) = self.load_reg(cr);
                    c_vals.push(self.coerce_val(&v, t, acc_ir_ty));
                }
                self.mma_chain_id += 1;
                let cid = self.mma_chain_id;
                let acc0_slot = format!("%__amda_mma_acc0_{cid}");
                let acc1_slot = format!("%__amda_mma_acc1_{cid}");
                let base_c_slot = format!("%__amda_mma_c_{cid}");
                let _ = writeln!(
                    self.extra_entry_allocas,
                    "  {acc0_slot} = alloca <4 x {acc_llvm}>, align 16, addrspace(5)"
                );
                let _ = writeln!(
                    self.extra_entry_allocas,
                    "  {acc1_slot} = alloca <4 x {acc_llvm}>, align 16, addrspace(5)"
                );
                let _ = writeln!(
                    self.extra_entry_allocas,
                    "  {base_c_slot} = alloca <4 x {acc_llvm}>, align 16, addrspace(5)"
                );
                let mut c_vec = "undef".to_owned();
                for (k, cv) in c_vals.iter().enumerate() {
                    let nxt = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {nxt} = insertelement <4 x {acc_llvm}> {c_vec}, {acc_llvm} {cv}, i32 {k}"
                    );
                    c_vec = nxt;
                }
                let _ = writeln!(
                    self.out,
                    "  store <4 x {acc_llvm}> {c_vec}, ptr addrspace(5) {base_c_slot}, align 16"
                );
                let full_wave = self.get_or_emit_block_full_wave();
                let hw_lane = self.emit_special(SpecialReg::LaneId);
                let hw_lbl = self.next_bb("mma_hw");
                let fb_lbl = self.next_bb("mma_fb");
                let done_lbl = self.next_bb("mma_done");
                let _ = writeln!(
                    self.out,
                    "  br i1 {full_wave}, label %{hw_lbl}, label %{fb_lbl}\n\n{hw_lbl}:"
                );
                let nxt = self.emit_mma_cdna_mfma_step(
                    kind,
                    &hw_lane,
                    &a_vals,
                    &b_vals,
                    ["zeroinitializer", "zeroinitializer"],
                    false,
                );
                let _ = writeln!(
                    self.out,
                    "  store <4 x {acc_llvm}> {}, ptr addrspace(5) {acc0_slot}, align 16",
                    nxt[0]
                );
                let _ = writeln!(
                    self.out,
                    "  store <4 x {acc_llvm}> {}, ptr addrspace(5) {acc1_slot}, align 16",
                    nxt[1]
                );
                let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{fb_lbl}:");
                let fb_res = self.emit_mma_fb_call(kind, &hw_lane, &a_vals, &b_vals, &c_vals);
                for (k, val) in fb_res.iter().enumerate() {
                    self.store_reg(dsts[k], val, acc_ir_ty);
                }
                let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{done_lbl}:");
                self.block_terminated = false;
                self.active_mma_chains.push(MmaChainState {
                    kind,
                    dsts,
                    acc0_slot,
                    acc1_slot,
                    base_c_slot,
                });
                return;
            }
        } else if !self.active_mma_chains.is_empty() {
            let mut touched = Vec::with_capacity(14);
            touched.extend_from_slice(&dsts);
            touched.extend_from_slice(&a);
            touched.extend_from_slice(&b);
            touched.extend_from_slice(&c);
            self.flush_mma_chains_overlapping(&touched);
        }

        let mut a_vals = Vec::with_capacity(4);
        for &ar in &a {
            let (v, t) = self.load_reg(ar);
            a_vals.push(self.coerce_val(&v, t, IrType::U32));
        }
        let mut b_vals = Vec::with_capacity(2);
        for &br in &b {
            let (v, t) = self.load_reg(br);
            b_vals.push(self.coerce_val(&v, t, IrType::U32));
        }
        let mut c_vals = Vec::with_capacity(4);
        for &cr in &c {
            let (v, t) = self.load_reg(cr);
            c_vals.push(self.coerce_val(&v, t, acc_ir_ty));
        }

        let hw_lane = self.emit_special(SpecialReg::LaneId);
        let hw_lbl = self.next_bb("mma_hw");
        let fb_lbl = self.next_bb("mma_fb");
        let done_lbl = self.next_bb("mma_done");

        let full_wave = if !hw_supported {
            "false".to_owned()
        } else if wave32 {
            let m32 = self.next_tmp();
            let ok = self.next_tmp();
            let _ = writeln!(self.out, "  {m32} = call i32 @llvm.amdgcn.ballot.i32(i1 true)");
            let _ = writeln!(self.out, "  {ok} = icmp eq i32 {m32}, -1");
            ok
        } else {
            let m64 = self.next_tmp();
            let ok = self.next_tmp();
            let _ = writeln!(self.out, "  {m64} = call i64 @llvm.amdgcn.ballot.i64(i1 true)");
            let _ = writeln!(self.out, "  {ok} = icmp eq i64 {m64}, -1");
            ok
        };
        let _ = writeln!(
            self.out,
            "  br i1 {full_wave}, label %{hw_lbl}, label %{fb_lbl}\n\n{hw_lbl}:"
        );

        let ptx_lane = self.next_tmp();
        let g = self.next_tmp();
        let t = self.next_tmp();
        let l16 = self.next_tmp();
        let lg = self.next_tmp();
        let g_a = self.next_tmp();
        let m_hi = self.next_tmp();
        let b_in_bounds = self.next_tmp();
        let _ = writeln!(self.out, "  {ptx_lane} = and i32 {hw_lane}, 31");
        let _ = writeln!(self.out, "  {g} = lshr i32 {ptx_lane}, 2");
        let _ = writeln!(self.out, "  {t} = and i32 {ptx_lane}, 3");
        let _ = writeln!(self.out, "  {l16} = and i32 {hw_lane}, 15");
        let _ = writeln!(self.out, "  {lg} = lshr i32 {hw_lane}, 4");
        let _ = writeln!(self.out, "  {g_a} = and i32 {l16}, 7");
        let _ = writeln!(self.out, "  {m_hi} = icmp uge i32 {l16}, 8");
        let _ = writeln!(self.out, "  {b_in_bounds} = icmp ult i32 {l16}, 8");

        let hw_res: [String; 4] = if !hw_supported {
            [
                c_vals[0].clone(),
                c_vals[1].clone(),
                c_vals[2].clone(),
                c_vals[3].clone(),
            ]
        } else if !wave32 {
            let sw_res = self.emit_mma_cdna_mfma_step(
                kind,
                &hw_lane,
                &a_vals,
                &b_vals,
                ["zeroinitializer", "zeroinitializer"],
                true,
            );
            let c_arr: [String; 4] = [
                c_vals[0].clone(),
                c_vals[1].clone(),
                c_vals[2].clone(),
                c_vals[3].clone(),
            ];
            self.emit_mma_cdna_scatter(kind, &hw_lane, &sw_res, &c_arr)
        } else if self.target.is_gfx11_family() {
            // RDNA3 (`gfx1100..gfx1151`, Wave32)
            let ga4 = self.next_tmp();
            let _ = writeln!(self.out, "  {ga4} = shl i32 {g_a}, 2");
            let mut a_words = vec![String::new(); 8];
            let mut b_words = vec![String::new(); 8];
            for kt in 0..4usize {
                let s_lane = self.next_tmp();
                let _ = writeln!(self.out, "  {s_lane} = or i32 {ga4}, {kt}");
                let bp_a0 = self.emit_bpermute_lane(&s_lane, &a_vals[0]);
                let bp_a1 = self.emit_bpermute_lane(&s_lane, &a_vals[1]);
                let bp_a2 = self.emit_bpermute_lane(&s_lane, &a_vals[2]);
                let bp_a3 = self.emit_bpermute_lane(&s_lane, &a_vals[3]);
                let aw0 = self.next_tmp();
                let aw4 = self.next_tmp();
                let _ = writeln!(self.out, "  {aw0} = select i1 {m_hi}, i32 {bp_a1}, i32 {bp_a0}");
                let _ = writeln!(self.out, "  {aw4} = select i1 {m_hi}, i32 {bp_a3}, i32 {bp_a2}");
                a_words[kt] = aw0;
                a_words[4 + kt] = aw4;

                let bp_b0 = self.emit_bpermute_lane(&s_lane, &b_vals[0]);
                let bp_b1 = self.emit_bpermute_lane(&s_lane, &b_vals[1]);
                let bw0 = self.next_tmp();
                let bw4 = self.next_tmp();
                let _ = writeln!(self.out, "  {bw0} = select i1 {b_in_bounds}, i32 {bp_b0}, i32 0");
                let _ = writeln!(self.out, "  {bw4} = select i1 {b_in_bounds}, i32 {bp_b1}, i32 0");
                b_words[kt] = bw0;
                b_words[4 + kt] = bw4;
            }
            let elem_16 = match self.bf16_abi {
                Bf16OperandAbi::Bfloat => "bfloat",
                Bf16OperandAbi::I16 => "i16",
            };
            let wmma_res = self.next_tmp();
            match kind {
                MmaSyncKind::F32F16M16N8K16 => {
                    let a_v8 = self.emit_i32_vec_from_words(&a_words);
                    let b_v8 = self.emit_i32_vec_from_words(&b_words);
                    let a_h = self.next_tmp();
                    let b_h = self.next_tmp();
                    let _ = writeln!(self.out, "  {a_h} = bitcast <8 x i32> {a_v8} to <16 x half>");
                    let _ = writeln!(self.out, "  {b_h} = bitcast <8 x i32> {b_v8} to <16 x half>");
                    let _ = writeln!(
                        self.out,
                        "  {wmma_res} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<16 x half> {a_h}, <16 x half> {b_h}, <8 x float> zeroinitializer)"
                    );
                }
                MmaSyncKind::F32Bf16M16N8K16 => {
                    let a_v8 = self.emit_i32_vec_from_words(&a_words);
                    let b_v8 = self.emit_i32_vec_from_words(&b_words);
                    let a_bf = self.next_tmp();
                    let b_bf = self.next_tmp();
                    let _ = writeln!(self.out, "  {a_bf} = bitcast <8 x i32> {a_v8} to <16 x {elem_16}>");
                    let _ = writeln!(self.out, "  {b_bf} = bitcast <8 x i32> {b_v8} to <16 x {elem_16}>");
                    let _ = writeln!(
                        self.out,
                        "  {wmma_res} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<16 x {elem_16}> {a_bf}, <16 x {elem_16}> {b_bf}, <8 x float> zeroinitializer)"
                    );
                }
                MmaSyncKind::S32S8M16N8K32 => {
                    let a_lo = self.emit_i32_vec_from_words(&a_words[0..4]);
                    let b_lo = self.emit_i32_vec_from_words(&b_words[0..4]);
                    let a_hi = self.emit_i32_vec_from_words(&a_words[4..8]);
                    let b_hi = self.emit_i32_vec_from_words(&b_words[4..8]);
                    let acc0 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {acc0} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 true, <4 x i32> {a_lo}, i1 true, <4 x i32> {b_lo}, <8 x i32> zeroinitializer, i1 false)"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {wmma_res} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 true, <4 x i32> {a_hi}, i1 true, <4 x i32> {b_hi}, <8 x i32> {acc0}, i1 false)"
                    );
                }
                MmaSyncKind::F32E4m3E4m3M16N8K32
                | MmaSyncKind::F32E4m3E5m2M16N8K32
                | MmaSyncKind::F32E5m2E4m3M16N8K32
                | MmaSyncKind::F32E5m2E5m2M16N8K32 => unreachable!("guarded by hw_supported"),
            }
            let mut elems_i32 = Vec::with_capacity(8);
            for e in 0..8u32 {
                let ext = self.next_tmp();
                let _ = writeln!(self.out, "  {ext} = extractelement <8 x {acc_llvm}> {wmma_res}, i32 {e}");
                if is_s8 {
                    elems_i32.push(ext);
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast float {ext} to i32");
                    elems_i32.push(bc);
                }
            }
            let g_lsb = self.next_tmp();
            let g_half = self.next_tmp();
            let g_lg16 = self.next_tmp();
            let c0 = self.next_tmp();
            let c1 = self.next_tmp();
            let lc0 = self.next_tmp();
            let lc1 = self.next_tmp();
            let _ = writeln!(self.out, "  {g_lsb} = and i32 {g}, 1");
            let _ = writeln!(self.out, "  {g_half} = lshr i32 {g}, 1");
            let _ = writeln!(self.out, "  {g_lg16} = shl i32 {g_lsb}, 4");
            let _ = writeln!(self.out, "  {c0} = shl i32 {t}, 1");
            let _ = writeln!(self.out, "  {c1} = or i32 {c0}, 1");
            let _ = writeln!(self.out, "  {lc0} = or i32 {g_lg16}, {c0}");
            let _ = writeln!(self.out, "  {lc1} = or i32 {g_lg16}, {c1}");

            let mut out_d = Vec::with_capacity(4);
            for (k, (src_l, base_e)) in [(&lc0, 0usize), (&lc1, 0), (&lc0, 4), (&lc1, 4)]
                .into_iter()
                .enumerate()
            {
                let mut cands = [String::new(), String::new(), String::new(), String::new()];
                for e in 0..4usize {
                    cands[e] = self.emit_bpermute_lane(src_l, &elems_i32[base_e + e]);
                }
                let picked = self.emit_sel_from_4(&g_half, &cands);
                let val_acc = if is_s8 {
                    picked
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast i32 {picked} to float");
                    bc
                };
                let added = self.next_tmp();
                let add_op = if is_s8 { "add" } else { "fadd" };
                let _ = writeln!(self.out, "  {added} = {add_op} {acc_llvm} {val_acc}, {}", c_vals[k]);
                out_d.push(added);
            }
            [
                out_d[0].clone(),
                out_d[1].clone(),
                out_d[2].clone(),
                out_d[3].clone(),
            ]
        } else {
            // RDNA4 (`gfx1200..gfx1201`, Wave32)
            let ga4 = self.next_tmp();
            let lg_nz = self.next_tmp();
            let _ = writeln!(self.out, "  {ga4} = shl i32 {g_a}, 2");
            let _ = writeln!(self.out, "  {lg_nz} = icmp ne i32 {lg}, 0");
            let elem_16 = match self.bf16_abi {
                Bf16OperandAbi::Bfloat => "bfloat",
                Bf16OperandAbi::I16 => "i16",
            };
            let wmma_res = self.next_tmp();
            match kind {
                MmaSyncKind::F32F16M16N8K16 | MmaSyncKind::F32Bf16M16N8K16 => {
                    let mut a_words = Vec::with_capacity(4);
                    let mut b_words = Vec::with_capacity(4);
                    for kt in 0..4usize {
                        let s_lane = self.next_tmp();
                        let _ = writeln!(self.out, "  {s_lane} = or i32 {ga4}, {kt}");
                        let bp_a0 = self.emit_bpermute_lane(&s_lane, &a_vals[0]);
                        let bp_a1 = self.emit_bpermute_lane(&s_lane, &a_vals[1]);
                        let bp_a2 = self.emit_bpermute_lane(&s_lane, &a_vals[2]);
                        let bp_a3 = self.emit_bpermute_lane(&s_lane, &a_vals[3]);
                        let aw_lo = self.next_tmp();
                        let aw_hi = self.next_tmp();
                        let aw = self.next_tmp();
                        let _ = writeln!(self.out, "  {aw_lo} = select i1 {m_hi}, i32 {bp_a1}, i32 {bp_a0}");
                        let _ = writeln!(self.out, "  {aw_hi} = select i1 {m_hi}, i32 {bp_a3}, i32 {bp_a2}");
                        let _ = writeln!(self.out, "  {aw} = select i1 {lg_nz}, i32 {aw_hi}, i32 {aw_lo}");
                        a_words.push(aw);

                        let bp_b0 = self.emit_bpermute_lane(&s_lane, &b_vals[0]);
                        let bp_b1 = self.emit_bpermute_lane(&s_lane, &b_vals[1]);
                        let bw_k = self.next_tmp();
                        let bw = self.next_tmp();
                        let _ = writeln!(self.out, "  {bw_k} = select i1 {lg_nz}, i32 {bp_b1}, i32 {bp_b0}");
                        let _ = writeln!(self.out, "  {bw} = select i1 {b_in_bounds}, i32 {bw_k}, i32 0");
                        b_words.push(bw);
                    }
                    let a_v4 = self.emit_i32_vec_from_words(&a_words);
                    let b_v4 = self.emit_i32_vec_from_words(&b_words);
                    if is_bf16 {
                        let a_bf = self.next_tmp();
                        let b_bf = self.next_tmp();
                        let _ = writeln!(self.out, "  {a_bf} = bitcast <4 x i32> {a_v4} to <8 x {elem_16}>");
                        let _ = writeln!(self.out, "  {b_bf} = bitcast <4 x i32> {b_v4} to <8 x {elem_16}>");
                        let _ = writeln!(
                            self.out,
                            "  {wmma_res} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<8 x {elem_16}> {a_bf}, <8 x {elem_16}> {b_bf}, <8 x float> zeroinitializer)"
                        );
                    } else {
                        let a_h = self.next_tmp();
                        let b_h = self.next_tmp();
                        let _ = writeln!(self.out, "  {a_h} = bitcast <4 x i32> {a_v4} to <8 x half>");
                        let _ = writeln!(self.out, "  {b_h} = bitcast <4 x i32> {b_v4} to <8 x half>");
                        let _ = writeln!(
                            self.out,
                            "  {wmma_res} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<8 x half> {a_h}, <8 x half> {b_h}, <8 x float> zeroinitializer)"
                        );
                    }
                }
                MmaSyncKind::S32S8M16N8K32 => {
                    let lg2 = self.next_tmp();
                    let _ = writeln!(self.out, "  {lg2} = shl i32 {lg}, 1");
                    let mut acc = "zeroinitializer".to_owned();
                    for half_k in 0..2usize {
                        let mut aw = Vec::with_capacity(2);
                        let mut bw = Vec::with_capacity(2);
                        let a_pair = (&a_vals[half_k * 2], &a_vals[half_k * 2 + 1]);
                        let b_src = &b_vals[half_k];
                        for w in 0..2u32 {
                            let t_sub = self.next_tmp();
                            let s_lane = self.next_tmp();
                            let _ = writeln!(self.out, "  {t_sub} = or i32 {lg2}, {w}");
                            let _ = writeln!(self.out, "  {s_lane} = or i32 {ga4}, {t_sub}");
                            let bp_0 = self.emit_bpermute_lane(&s_lane, a_pair.0);
                            let bp_1 = self.emit_bpermute_lane(&s_lane, a_pair.1);
                            let sel_a = self.next_tmp();
                            let _ = writeln!(self.out, "  {sel_a} = select i1 {m_hi}, i32 {bp_1}, i32 {bp_0}");
                            aw.push(sel_a);

                            let bp_b = self.emit_bpermute_lane(&s_lane, b_src);
                            let sel_b = self.next_tmp();
                            let _ = writeln!(self.out, "  {sel_b} = select i1 {b_in_bounds}, i32 {bp_b}, i32 0");
                            bw.push(sel_b);
                        }
                        let a_v2 = self.emit_i32_vec_from_words(&aw);
                        let b_v2 = self.emit_i32_vec_from_words(&bw);
                        let step_res = if half_k == 1 {
                            wmma_res.clone()
                        } else {
                            self.next_tmp()
                        };
                        let _ = writeln!(
                            self.out,
                            "  {step_res} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 true, <2 x i32> {a_v2}, i1 true, <2 x i32> {b_v2}, <8 x i32> {acc}, i1 false)"
                        );
                        acc = step_res;
                    }
                }
                MmaSyncKind::F32E4m3E4m3M16N8K32
                | MmaSyncKind::F32E4m3E5m2M16N8K32
                | MmaSyncKind::F32E5m2E4m3M16N8K32
                | MmaSyncKind::F32E5m2E5m2M16N8K32 => unreachable!("guarded by hw_supported"),
            }
            let mut elems_i32 = Vec::with_capacity(8);
            for e in 0..8u32 {
                let ext = self.next_tmp();
                let _ = writeln!(self.out, "  {ext} = extractelement <8 x {acc_llvm}> {wmma_res}, i32 {e}");
                if is_s8 {
                    elems_i32.push(ext);
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast float {ext} to i32");
                    elems_i32.push(bc);
                }
            }
            let c0 = self.next_tmp();
            let c1 = self.next_tmp();
            let c0_hi = self.next_tmp();
            let c1_hi = self.next_tmp();
            let _ = writeln!(self.out, "  {c0} = shl i32 {t}, 1");
            let _ = writeln!(self.out, "  {c1} = or i32 {c0}, 1");
            let _ = writeln!(self.out, "  {c0_hi} = or i32 {c0}, 16");
            let _ = writeln!(self.out, "  {c1_hi} = or i32 {c1}, 16");

            let mut out_d = Vec::with_capacity(4);
            for (k, src_l) in [&c0, &c1, &c0_hi, &c1_hi].into_iter().enumerate() {
                let mut cands = [
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                ];
                for e in 0..8usize {
                    cands[e] = self.emit_bpermute_lane(src_l, &elems_i32[e]);
                }
                let picked = self.emit_sel_from_8(&g, &cands);
                let val_acc = if is_s8 {
                    picked
                } else {
                    let bc = self.next_tmp();
                    let _ = writeln!(self.out, "  {bc} = bitcast i32 {picked} to float");
                    bc
                };
                let added = self.next_tmp();
                let add_op = if is_s8 { "add" } else { "fadd" };
                let _ = writeln!(self.out, "  {added} = {add_op} {acc_llvm} {val_acc}, {}", c_vals[k]);
                out_d.push(added);
            }
            [
                out_d[0].clone(),
                out_d[1].clone(),
                out_d[2].clone(),
                out_d[3].clone(),
            ]
        };

        let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{fb_lbl}:");
        let fb_res = self.emit_mma_fb_call(kind, &hw_lane, &a_vals, &b_vals, &c_vals);
        let _ = writeln!(self.out, "  br label %{done_lbl}\n\n{done_lbl}:");
        let mut phis = Vec::with_capacity(4);
        for k in 0..4usize {
            let phi = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {phi} = phi {acc_llvm} [ {}, %{hw_lbl} ], [ {}, %{fb_lbl} ]",
                hw_res[k], fb_res[k]
            );
            phis.push(phi);
        }
        for (k, phi) in phis.iter().enumerate() {
            self.store_reg(dsts[k], phi, acc_ir_ty);
        }
    }

    fn emit_addr_ptr(
        &mut self,
        space: AddressSpace,
        base: &IrOperand,
        offset: i64,
    ) -> (String, &'static str) {
        if space == AddressSpace::Shared {
            let base32 = self.eval_operand(base, IrType::U32);
            let mut off32 = if offset != 0 {
                let t = self.next_tmp();
                let _ = writeln!(self.out, "  {t} = add i32 {base32}, {offset}");
                t
            } else {
                base32
            };
            let lds_sym = if self.warp_pack64 {
                let stride = warp_pack64_subwarp_lds_stride(self.kernel);
                if stride > 0 {
                    let hw_tid = self.next_tmp();
                    let half = self.next_tmp();
                    let sub_off = self.next_tmp();
                    let shifted = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {hw_tid} = call i32 @llvm.amdgcn.workitem.id.x()"
                    );
                    let _ = writeln!(self.out, "  {half} = lshr i32 {hw_tid}, 5");
                    if self.kernel.shared_bytes == 0 {
                        let dyn_stride = self.get_or_emit_wp_dyn_lds_stride();
                        let _ = writeln!(
                            self.out,
                            "  {sub_off} = mul i32 {half}, {dyn_stride}"
                        );
                    } else {
                        let _ = writeln!(
                            self.out,
                            "  {sub_off} = mul nuw nsw i32 {half}, {stride}"
                        );
                    }
                    let _ = writeln!(self.out, "  {shifted} = add i32 {off32}, {sub_off}");
                    off32 = shifted;
                }
                format!("@__amda_lds_{}{WARP_PACK64_SUFFIX}", self.kernel.name)
            } else {
                format!("@__amda_lds_{}{}", self.kernel.name, self.companion.suffix())
            };
            if self.lds_spill {
                let tmps = std::array::from_fn(|_| self.next_tmp());
                let ptr = self.next_tmp();
                crate::lds_spill::emit_addr(self.out, &lds_sym, &off32, &ptr, &tmps);
                return (ptr, "ptr");
            }
            let ptr = self.next_tmp();
            // Non-`inbounds` GEP preserves addrspace(3) provenance without assuming fixed bounds
            // when `.extern .shared` accesses follow static LDS or sit on a 0-byte symbol.
            let _ = writeln!(
                self.out,
                "  {ptr} = getelementptr i8, ptr addrspace(3) {lds_sym}, i32 {off32}"
            );
            (ptr, "ptr addrspace(3)")
        } else if let IrOperand::GlobalSymbol(idx) = base {
            let sym = self
                .kernel
                .global_vars
                .get(*idx as usize)
                .map(|g| sanitize_llvm_ident(&g.name))
                .unwrap_or_else(|| format!("__amda_missing_global_{idx}"));
            let ptr = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {ptr} = getelementptr i8, ptr addrspace(1) @{sym}, i64 {offset}"
            );
            (ptr, "ptr addrspace(1)")
        } else if space == AddressSpace::Constant && !self.kernel.const_data.is_empty() {
            let base64 = self.eval_operand(base, IrType::U64);
            let off64 = if offset != 0 {
                let t = self.next_tmp();
                let _ = writeln!(self.out, "  {t} = add i64 {base64}, {offset}");
                t
            } else {
                base64
            };
            let ptr = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {ptr} = getelementptr i8, ptr addrspace(4) @__amda_const_{}, i64 {off64}",
                self.kernel.name
            );
            (ptr, "ptr addrspace(4)")
        } else if space == AddressSpace::Private && self.kernel.private_bytes > 0 {
            let base32 = self.eval_operand(base, IrType::U32);
            let off32 = if offset != 0 {
                let t = self.next_tmp();
                let _ = writeln!(self.out, "  {t} = add i32 {base32}, {offset}");
                t
            } else {
                base32
            };
            let ptr = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {ptr} = getelementptr i8, ptr addrspace(5) %__amda_local, i32 {off32}"
            );
            (ptr, "ptr addrspace(5)")
        } else {
            let space = self.resolved_mem_space(space, base);
            let base64 = self.eval_operand(base, IrType::U64);
            let ptr = self.next_tmp();
            let ptr_ty = match space {
                AddressSpace::Global => "ptr addrspace(1)",
                AddressSpace::Constant => "ptr addrspace(4)",
                AddressSpace::Private => "ptr addrspace(5)",
                _ => "ptr",
            };
            if space == AddressSpace::Global {
                let origin = match base {
                    IrOperand::Param(p) => self
                        .kernel
                        .params
                        .get(*p as usize)
                        .filter(|param| param.is_global_ptr)
                        .map(|_| PtrOrigin::Param(*p)),
                    IrOperand::Reg(r) => self.ptr_origins.get(*r as usize).copied().flatten(),
                    _ => None,
                };
                if let Some(orig) = origin {
                    if let Some((base_i64, base_ptr)) = self.base_ptrs.get(&orig).cloned() {
                        let addr64 = if offset != 0 {
                            let t = self.next_tmp();
                            let _ = writeln!(self.out, "  {t} = add i64 {base64}, {offset}");
                            t
                        } else {
                            base64
                        };
                        let off = self.next_tmp();
                        let _ = writeln!(self.out, "  {off} = sub i64 {addr64}, {base_i64}");
                        let _ = writeln!(
                            self.out,
                            "  {ptr} = getelementptr i8, ptr addrspace(1) {base_ptr}, i64 {off}"
                        );
                        return (ptr, ptr_ty);
                    }
                }
            }
            if offset != 0 {
                // Emit GEP over a single base `inttoptr` so LLVM CSEs the base cast,
                // vectorizes adjacent accesses, and folds offsets into `global_* offset:N`.
                let base_ptr = self.next_tmp();
                let _ = writeln!(self.out, "  {base_ptr} = inttoptr i64 {base64} to {ptr_ty}");
                let _ = writeln!(
                    self.out,
                    "  {ptr} = getelementptr i8, {ptr_ty} {base_ptr}, i64 {offset}"
                );
            } else {
                let _ = writeln!(self.out, "  {ptr} = inttoptr i64 {base64} to {ptr_ty}");
            }
            (ptr, ptr_ty)
        }
    }

    fn emit_local_vec_load(
        &mut self,
        dst: u32,
        ty: IrType,
        base: &IrOperand,
        offset: i64,
        n: u32,
    ) {
        let base32 = self.eval_operand(base, IrType::U32);
        let off32 = if offset != 0 {
            let t = self.next_tmp();
            let _ = writeln!(self.out, "  {t} = add i32 {base32}, {offset}");
            t
        } else {
            base32
        };
        let vec_val = self.next_tmp();
        let _ = writeln!(
            self.out,
            "  {vec_val} = load <{n} x i8>, ptr addrspace(5) %__amda_local, align 16"
        );
        let nbytes = ty.byte_size();
        let int_ty = match nbytes {
            1 => "i8",
            2 => "i16",
            4 => "i32",
            _ => "i64",
        };
        let mask = n - 1;
        let mut acc = String::new();
        for b in 0..nbytes {
            let idx_raw = if b == 0 {
                off32.clone()
            } else {
                let t = self.next_tmp();
                let _ = writeln!(self.out, "  {t} = add i32 {off32}, {b}");
                t
            };
            let idx = self.next_tmp();
            let _ = writeln!(self.out, "  {idx} = and i32 {idx_raw}, {mask}");
            let byte_v = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {byte_v} = extractelement <{n} x i8> {vec_val}, i32 {idx}"
            );
            if nbytes == 1 {
                acc = byte_v;
            } else if b == 0 {
                let ext = self.next_tmp();
                let _ = writeln!(self.out, "  {ext} = zext i8 {byte_v} to {int_ty}");
                acc = ext;
            } else {
                let ext = self.next_tmp();
                let sh = self.next_tmp();
                let comb = self.next_tmp();
                let _ = writeln!(self.out, "  {ext} = zext i8 {byte_v} to {int_ty}");
                let _ = writeln!(self.out, "  {sh} = shl {int_ty} {ext}, {}", b * 8);
                let _ = writeln!(self.out, "  {comb} = or {int_ty} {acc}, {sh}");
                acc = comb;
            }
        }
        let res = if ty == IrType::Pred {
            let tr = self.next_tmp();
            let _ = writeln!(self.out, "  {tr} = trunc i8 {acc} to i1");
            tr
        } else if ty.is_float_ty() {
            let bc = self.next_tmp();
            let _ = writeln!(self.out, "  {bc} = bitcast {int_ty} {acc} to {}", ty.llvm_ty());
            bc
        } else {
            acc
        };
        self.store_reg(dst, &res, ty);
    }

    fn emit_local_vec_store(
        &mut self,
        ty: IrType,
        base: &IrOperand,
        offset: i64,
        src: &IrOperand,
        n: u32,
    ) {
        let val = self.eval_operand(src, ty);
        let nbytes = ty.byte_size();
        let int_ty = match nbytes {
            1 => "i8",
            2 => "i16",
            4 => "i32",
            _ => "i64",
        };
        let int_val = if ty == IrType::Pred {
            let zx = self.next_tmp();
            let _ = writeln!(self.out, "  {zx} = zext i1 {val} to i8");
            zx
        } else if ty.is_float_ty() {
            let bc = self.next_tmp();
            let _ = writeln!(self.out, "  {bc} = bitcast {} {val} to {int_ty}", ty.llvm_ty());
            bc
        } else {
            val
        };
        let base32 = self.eval_operand(base, IrType::U32);
        let off32 = if offset != 0 {
            let t = self.next_tmp();
            let _ = writeln!(self.out, "  {t} = add i32 {base32}, {offset}");
            t
        } else {
            base32
        };
        let mut cur_vec = self.next_tmp();
        let _ = writeln!(
            self.out,
            "  {cur_vec} = load <{n} x i8>, ptr addrspace(5) %__amda_local, align 16"
        );
        let mask = n - 1;
        for b in 0..nbytes {
            let byte_v = if nbytes == 1 {
                int_val.clone()
            } else if b == 0 {
                let tr = self.next_tmp();
                let _ = writeln!(self.out, "  {tr} = trunc {int_ty} {int_val} to i8");
                tr
            } else {
                let sh = self.next_tmp();
                let tr = self.next_tmp();
                let _ = writeln!(self.out, "  {sh} = lshr {int_ty} {int_val}, {}", b * 8);
                let _ = writeln!(self.out, "  {tr} = trunc {int_ty} {sh} to i8");
                tr
            };
            let idx_raw = if b == 0 {
                off32.clone()
            } else {
                let t = self.next_tmp();
                let _ = writeln!(self.out, "  {t} = add i32 {off32}, {b}");
                t
            };
            let idx = self.next_tmp();
            let _ = writeln!(self.out, "  {idx} = and i32 {idx_raw}, {mask}");
            let next_vec = self.next_tmp();
            let _ = writeln!(
                self.out,
                "  {next_vec} = insertelement <{n} x i8> {cur_vec}, i8 {byte_v}, i32 {idx}"
            );
            cur_vec = next_vec;
        }
        let _ = writeln!(
            self.out,
            "  store <{n} x i8> {cur_vec}, ptr addrspace(5) %__amda_local, align 16"
        );
    }

    fn emit_cvt(&mut self, dst_ty: IrType, src_ty: IrType, val: &str) -> String {
        if dst_ty == src_ty {
            return val.to_owned();
        }
        let st = src_ty.llvm_ty();
        let dt = dst_ty.llvm_ty();
        if st == dt {
            return val.to_owned();
        }
        let res = self.next_tmp();
        if !src_ty.is_float_ty() && dst_ty.is_float_ty() {
            let op = if src_ty.is_signed_int_ty() {
                "sitofp"
            } else {
                "uitofp"
            };
            let _ = writeln!(self.out, "  {res} = {op} {st} {val} to {dt}");
            return res;
        }
        if src_ty.is_float_ty() && !dst_ty.is_float_ty() && dst_ty != IrType::Pred {
            let (flt_val, flt_ll, flt_sfx) = match src_ty {
                IrType::F64 => (val.to_owned(), "double", "f64"),
                IrType::F32 => (val.to_owned(), "float", "f32"),
                IrType::F16 | IrType::Bf16 => {
                    let ext = self.next_tmp();
                    let _ = writeln!(self.out, "  {ext} = fpext {st} {val} to float");
                    (ext, "float", "f32")
                }
                _ => unreachable!(),
            };
            // On gfx1030 LLVM 23 legalizes fptosi.sat.i16.f32 as med3.i32
            // with +32768 as its lower bound. Clamp before narrowing instead.
            if dst_ty == IrType::I16 && flt_ll == "float" {
                let below = self.next_tmp();
                let low = self.next_tmp();
                let above = self.next_tmp();
                let bounded = self.next_tmp();
                let wide = self.next_tmp();
                let _ = writeln!(self.out, "  {below} = fcmp olt float {flt_val}, -32768.0");
                let _ = writeln!(self.out, "  {low} = select i1 {below}, float -32768.0, float {flt_val}");
                let _ = writeln!(self.out, "  {above} = fcmp ogt float {low}, 32767.0");
                let _ = writeln!(self.out, "  {bounded} = select i1 {above}, float 32767.0, float {low}");
                // Unordered inputs reach the saturating conversion and become zero.
                let _ = writeln!(self.out, "  {wide} = call i32 @llvm.fptosi.sat.i32.f32(float {bounded})");
                let _ = writeln!(self.out, "  {res} = trunc i32 {wide} to i16");
                return res;
            }
            let intr = if dst_ty.is_signed_int_ty() {
                "llvm.fptosi.sat"
            } else {
                "llvm.fptoui.sat"
            };
            let _ = writeln!(
                self.out,
                "  {res} = call {dt} @{intr}.{dt}.{flt_sfx}({flt_ll} {flt_val})"
            );
            // PTX cvt Integer Notes: wide conversions use the top bit for NaN.
            if src_ty == IrType::F64 || dst_ty.byte_size() == 8 {
                let nan = self.next_tmp();
                let fixed = self.next_tmp();
                let msb = 1u64 << (dst_ty.byte_size() * 8 - 1);
                let _ = writeln!(self.out, "  {nan} = fcmp uno {flt_ll} {flt_val}, {flt_val}");
                let _ = writeln!(
                    self.out,
                    "  {fixed} = select i1 {nan}, {dt} {msb}, {dt} {res}"
                );
                return fixed;
            }
            return res;
        }
        if src_ty.is_float_ty() && dst_ty.is_float_ty() {
            if src_ty == IrType::F32 && dst_ty == IrType::Bf16 {
                let _ = writeln!(
                    self.out,
                    "  {res} = call bfloat @__amda_f32_to_bf16_rn(float {val})"
                );
                return res;
            }
            if matches!((src_ty, dst_ty), (IrType::F16, IrType::Bf16) | (IrType::Bf16, IrType::F16)) {
                let flt = self.next_tmp();
                let _ = writeln!(self.out, "  {flt} = fpext {st} {val} to float");
                let _ = writeln!(self.out, "  {res} = fptrunc float {flt} to {dt}");
                return res;
            }
            let op = if src_ty.byte_size() < dst_ty.byte_size() {
                "fpext"
            } else {
                "fptrunc"
            };
            let _ = writeln!(self.out, "  {res} = {op} {st} {val} to {dt}");
            return res;
        }
        self.coerce_val(val, src_ty, dst_ty)
    }

    fn emit_custom_op(&mut self, custom: &LlvmCustomOp) {
        match custom {
            LlvmCustomOp::Floating {
                mode,
                ftz,
                precise,
                propagate_nan,
                op,
                round_int,
                sat,
            } => {
                // These flush subnormal inputs themselves or leave them unspecified.
                self.raw_reads = *ftz || floating::leaves_subnormals_open(custom);
                if *ftz {
                    self.begin_ftz(*mode, op, *round_int, *propagate_nan);
                }
                if *precise {
                    self.precise_f32(op);
                } else if *propagate_nan {
                    self.nan_min_max(op);
                } else {
                    self.floating(*mode, op, *round_int, *sat);
                }
                self.ftz = None;
                self.raw_reads = false;
            }
            LlvmCustomOp::Clz { dst, src, is_64 } => {
                let ty = if *is_64 { IrType::U64 } else { IrType::U32 };
                let lt = ty.llvm_ty();
                let s = self.eval_operand(src, ty);
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = call {lt} @llvm.ctlz.{lt}({lt} {s}, i1 false)"
                );
                self.store_reg(*dst, &res, ty);
            }
            LlvmCustomOp::Popc { dst, src, is_64 } => {
                let ty = if *is_64 { IrType::U64 } else { IrType::U32 };
                let lt = ty.llvm_ty();
                let s = self.eval_operand(src, ty);
                let res = self.next_tmp();
                let _ = writeln!(self.out, "  {res} = call {lt} @llvm.ctpop.{lt}({lt} {s})");
                self.store_reg(*dst, &res, ty);
            }
            LlvmCustomOp::Brev { dst, src, is_64 } => {
                let ty = if *is_64 { IrType::U64 } else { IrType::U32 };
                let lt = ty.llvm_ty();
                let s = self.eval_operand(src, ty);
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = call {lt} @llvm.bitreverse.{lt}({lt} {s})"
                );
                self.store_reg(*dst, &res, ty);
            }
            LlvmCustomOp::F16x2 {
                op,
                sat,
                dst,
                a,
                b,
                c,
            } => {
                let ai = self.eval_operand(a, IrType::U32);
                let av = self.next_tmp();
                let _ = writeln!(self.out, "  {av} = bitcast i32 {ai} to <2 x half>");
                let bv = b.as_ref().map(|bop| {
                    let bi = self.eval_operand(bop, IrType::U32);
                    let t = self.next_tmp();
                    let _ = writeln!(self.out, "  {t} = bitcast i32 {bi} to <2 x half>");
                    t
                });
                let cv = c.as_ref().map(|cop| {
                    let ci = self.eval_operand(cop, IrType::U32);
                    let t = self.next_tmp();
                    let _ = writeln!(self.out, "  {t} = bitcast i32 {ci} to <2 x half>");
                    t
                });
                let mut rv = self.next_tmp();
                match op {
                    F16x2Op::Neg => {
                        let _ = writeln!(self.out, "  {rv} = fneg <2 x half> {av}");
                    }
                    F16x2Op::Abs => {
                        let _ = writeln!(
                            self.out,
                            "  {rv} = call <2 x half> @llvm.fabs.v2f16(<2 x half> {av})"
                        );
                    }
                    F16x2Op::Add => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(self.out, "  {rv} = fadd <2 x half> {av}, {b_str}");
                    }
                    F16x2Op::Sub => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(self.out, "  {rv} = fsub <2 x half> {av}, {b_str}");
                    }
                    F16x2Op::Mul => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(self.out, "  {rv} = fmul <2 x half> {av}, {b_str}");
                    }
                    F16x2Op::Min => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(
                            self.out,
                            "  {rv} = call <2 x half> @llvm.minnum.v2f16(<2 x half> {av}, <2 x half> {b_str})"
                        );
                    }
                    F16x2Op::Max => {
                        let b_str = bv.as_deref().unwrap();
                        let _ = writeln!(
                            self.out,
                            "  {rv} = call <2 x half> @llvm.maxnum.v2f16(<2 x half> {av}, <2 x half> {b_str})"
                        );
                    }
                    F16x2Op::Fma => {
                        let b_str = bv.as_deref().unwrap();
                        let c_str = cv.as_deref().unwrap();
                        let _ = writeln!(
                            self.out,
                            "  {rv} = call <2 x half> @llvm.fma.v2f16(<2 x half> {av}, <2 x half> {b_str}, <2 x half> {c_str})"
                        );
                    }
                }
                if *sat {
                    let lo = self.next_tmp();
                    let hi = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {lo} = call <2 x half> @llvm.maxnum.v2f16(<2 x half> {rv}, <2 x half> <half 0.0, half 0.0>)"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {hi} = call <2 x half> @llvm.minnum.v2f16(<2 x half> {lo}, <2 x half> <half 1.0, half 1.0>)"
                    );
                    rv = hi;
                }
                let out_i32 = self.next_tmp();
                let _ = writeln!(self.out, "  {out_i32} = bitcast <2 x half> {rv} to i32");
                self.store_reg(*dst, &out_i32, IrType::U32);
            }
            LlvmCustomOp::CvtRound {
                dst,
                dst_ty,
                src_ty,
                src,
                round_int,
                sat,
                satfinite,
            } => {
                let mut cur_val = self.eval_operand(src, *src_ty);
                let mut cur_ty = *src_ty;
                if cur_ty.is_float_ty() {
                    if let Some(rm) = round_int {
                        let work_ty = if cur_ty == IrType::F64 {
                            IrType::F64
                        } else {
                            IrType::F32
                        };
                        let w_val = self.emit_cvt(work_ty, cur_ty, &cur_val);
                        let wt = work_ty.llvm_ty();
                        let intr = match (rm, work_ty == IrType::F64) {
                            (FloatRoundIntMode::Rni, false) => "@llvm.rint.f32",
                            (FloatRoundIntMode::Rni, true) => "@llvm.rint.f64",
                            (FloatRoundIntMode::Rzi, false) => "@llvm.trunc.f32",
                            (FloatRoundIntMode::Rzi, true) => "@llvm.trunc.f64",
                            (FloatRoundIntMode::Rmi, false) => "@llvm.floor.f32",
                            (FloatRoundIntMode::Rmi, true) => "@llvm.floor.f64",
                            (FloatRoundIntMode::Rpi, false) => "@llvm.ceil.f32",
                            (FloatRoundIntMode::Rpi, true) => "@llvm.ceil.f64",
                        };
                        let rnd = self.next_tmp();
                        let _ = writeln!(self.out, "  {rnd} = call {wt} {intr}({wt} {w_val})");
                        cur_val = rnd;
                        cur_ty = work_ty;
                    }
                }
                if (*sat || *satfinite) && dst_ty.is_float_ty() {
                    let f32_v = self.emit_cvt(IrType::F32, cur_ty, &cur_val);
                    let (lo, hi) = if *satfinite {
                        match dst_ty {
                            IrType::F16 => (-65504.0_f32, 65504.0_f32),
                            IrType::Bf16 => (-3.389_531_3e38_f32, 3.389_531_3e38_f32),
                            _ => (-f32::MAX, f32::MAX),
                        }
                    } else {
                        (0.0_f32, 1.0_f32)
                    };
                    let c0 = self.next_tmp();
                    let c1 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {c0} = call float @llvm.maxnum.f32(float {f32_v}, float {})",
                        format_llvm_f32(lo)
                    );
                    let _ = writeln!(
                        self.out,
                        "  {c1} = call float @llvm.minnum.f32(float {c0}, float {})",
                        format_llvm_f32(hi)
                    );
                    cur_val = c1;
                    cur_ty = IrType::F32;
                } else if *sat && !dst_ty.is_float_ty() && !cur_ty.is_float_ty() {
                    let (lo_lim, hi_lim): (Option<i64>, Option<u64>) = match dst_ty {
                        IrType::I8 => (Some(-128), Some(127)),
                        IrType::U8 => (Some(0), Some(255)),
                        IrType::I16 => (Some(-32768), Some(32767)),
                        IrType::U16 => (Some(0), Some(65535)),
                        IrType::I32 => (Some(i64::from(i32::MIN)), Some(i32::MAX as u64)),
                        IrType::U32 => (Some(0), Some(u64::from(u32::MAX))),
                        _ => (None, None),
                    };
                    if let (Some(lo_v), Some(hi_v)) = (lo_lim, hi_lim) {
                        let wide_ty = if cur_ty.is_signed_int_ty() {
                            IrType::I64
                        } else {
                            IrType::U64
                        };
                        let wv = self.emit_cvt(wide_ty, cur_ty, &cur_val);
                        if wide_ty == IrType::I64 {
                            let c0 = self.next_tmp();
                            let p0 = self.next_tmp();
                            let _ = writeln!(self.out, "  {p0} = icmp sgt i64 {wv}, {lo_v}");
                            let _ = writeln!(
                                self.out,
                                "  {c0} = select i1 {p0}, i64 {wv}, i64 {lo_v}"
                            );
                            cur_val = if hi_v <= i64::MAX as u64 {
                                let p1 = self.next_tmp();
                                let c1 = self.next_tmp();
                                let hv = hi_v as i64;
                                let _ = writeln!(self.out, "  {p1} = icmp slt i64 {c0}, {hv}");
                                let _ = writeln!(
                                    self.out,
                                    "  {c1} = select i1 {p1}, i64 {c0}, i64 {hv}"
                                );
                                c1
                            } else {
                                c0
                            };
                        } else {
                            let p1 = self.next_tmp();
                            let c1 = self.next_tmp();
                            let _ = writeln!(self.out, "  {p1} = icmp ult i64 {wv}, {hi_v}");
                            let _ = writeln!(
                                self.out,
                                "  {c1} = select i1 {p1}, i64 {wv}, i64 {hi_v}"
                            );
                            cur_val = c1;
                        }
                        cur_ty = wide_ty;
                    }
                }
                let conv = self.emit_cvt(*dst_ty, cur_ty, &cur_val);
                self.store_reg(*dst, &conv, *dst_ty);
            }
            LlvmCustomOp::ReadCycleCounter { dst, .. } => {
                let c64 = self.next_tmp();
                let _ = writeln!(self.out, "  {c64} = call i64 @llvm.readcyclecounter()");
                self.store_reg(*dst, &c64, IrType::U64);
            }
            LlvmCustomOp::VolatileLoad {
                dst,
                ty,
                space,
                base,
                offset,
            } => {
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let lt = ty.llvm_ty();
                let align = ty.byte_size().max(1);
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = load volatile {lt}, {ptr_ty_str} {ptr_val}, align {align}"
                );
                self.store_reg(*dst, &res, *ty);
            }
            LlvmCustomOp::VolatileStore {
                ty,
                space,
                base,
                offset,
                src,
            } => {
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let val = self.eval_operand(src, *ty);
                let lt = ty.llvm_ty();
                let align = ty.byte_size().max(1);
                let _ = writeln!(
                    self.out,
                    "  store volatile {lt} {val}, {ptr_ty_str} {ptr_val}, align {align}"
                );
            }
            LlvmCustomOp::VolatileVecLoad {
                dsts,
                ty,
                space,
                base,
                offset,
            } => {
                let n = dsts.len();
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let lt = ty.llvm_ty();
                let align = (ty.byte_size() * (n as u32)).clamp(1, 16);
                let vec_tmp = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {vec_tmp} = load volatile <{n} x {lt}>, {ptr_ty_str} {ptr_val}, align {align}"
                );
                let _ = writeln!(self.out, "  fence syncscope(\"agent\") acquire");
                for (i, &dst) in dsts.iter().enumerate() {
                    let elem = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {elem} = extractelement <{n} x {lt}> {vec_tmp}, i32 {i}"
                    );
                    self.store_reg(dst, &elem, *ty);
                }
            }
            LlvmCustomOp::VolatileVecStore {
                ty,
                space,
                base,
                offset,
                srcs,
            } => {
                let n = srcs.len();
                let lt = ty.llvm_ty();
                let align = (ty.byte_size() * (n as u32)).clamp(1, 16);
                let mut vec_val = "undef".to_owned();
                for (i, src) in srcs.iter().enumerate() {
                    let sval = self.eval_operand(src, *ty);
                    let next_vec = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {next_vec} = insertelement <{n} x {lt}> {vec_val}, {lt} {sval}, i32 {i}"
                    );
                    vec_val = next_vec;
                }
                let (ptr_val, ptr_ty_str) = self.emit_addr_ptr(*space, base, *offset);
                let _ = writeln!(self.out, "  fence syncscope(\"agent\") release");
                let _ = writeln!(
                    self.out,
                    "  store volatile <{n} x {lt}> {vec_val}, {ptr_ty_str} {ptr_val}, align {align}"
                );
            }
            LlvmCustomOp::VecLoad {
                dsts,
                ty,
                space,
                base,
                offset,
            } => {
                let n = dsts.len();
                let lt = ty.llvm_ty();
                let span_pc = self.current_span_start_pc;
                self.emit_memory(*space, base, *offset, |this, ptr_val, ptr_ty_str| {
                    let eff_space = this.resolved_mem_space(*space, base);
                    let unaligned_param_load = eff_space == AddressSpace::Constant
                        || matches!(
                            base,
                            IrOperand::Param(pidx)
                                if this
                                    .kernel
                                    .params
                                    .get(*pidx as usize)
                                    .is_some_and(|p| !p.is_global_ptr)
                        )
                        || (eff_space == AddressSpace::Generic
                            && this
                                .kernel
                                .params
                                .iter()
                                .any(|p| !p.is_global_ptr && p.size >= 256));
                    let vec_bytes = ty.byte_size() * (n as u32);
                    let align = if unaligned_param_load {
                        1
                    } else if offset.unsigned_abs().is_multiple_of(u64::from(vec_bytes)) {
                        vec_bytes.clamp(1, 16)
                    } else {
                        ty.byte_size().max(1)
                    };
                    let inv_md = if eff_space == AddressSpace::Global
                        && span_pc
                            .is_some_and(|pc| this.kernel.nc_load_pcs.binary_search(&pc).is_ok())
                    {
                        this.used_no_fine_grained_md = true;
                        ", !invariant.load !0"
                    } else {
                        ""
                    };
                    let vec_tmp = this.next_tmp();
                    let _ = writeln!(
                        this.out,
                        "  {vec_tmp} = load <{n} x {lt}>, {ptr_ty_str} {ptr_val}, align {align}{inv_md}"
                    );
                    for (i, &dst) in dsts.iter().enumerate() {
                        let elem = this.next_tmp();
                        let _ = writeln!(
                            this.out,
                            "  {elem} = extractelement <{n} x {lt}> {vec_tmp}, i32 {i}"
                        );
                        this.store_reg(dst, &elem, *ty);
                    }
                });
            }
            LlvmCustomOp::VecStore {
                ty,
                space,
                base,
                offset,
                srcs,
            } => {
                let n = srcs.len();
                let lt = ty.llvm_ty();
                let mut vec_val = "undef".to_owned();
                for (i, src) in srcs.iter().enumerate() {
                    let sval = self.eval_operand(src, *ty);
                    let next_vec = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {next_vec} = insertelement <{n} x {lt}> {vec_val}, {lt} {sval}, i32 {i}"
                    );
                    vec_val = next_vec;
                }
                self.emit_memory(*space, base, *offset, |this, ptr_val, ptr_ty_str| {
                    let eff_space = this.resolved_mem_space(*space, base);
                    let unaligned_param_load = eff_space == AddressSpace::Constant
                        || matches!(
                            base,
                            IrOperand::Param(pidx)
                                if this
                                    .kernel
                                    .params
                                    .get(*pidx as usize)
                                    .is_some_and(|p| !p.is_global_ptr)
                        )
                        || (eff_space == AddressSpace::Generic
                            && this
                                .kernel
                                .params
                                .iter()
                                .any(|p| !p.is_global_ptr && p.size >= 256));
                    let vec_bytes = ty.byte_size() * (n as u32);
                    let align = if unaligned_param_load {
                        1
                    } else if offset.unsigned_abs().is_multiple_of(u64::from(vec_bytes)) {
                        vec_bytes.clamp(1, 16)
                    } else {
                        ty.byte_size().max(1)
                    };
                    let _ = writeln!(
                        this.out,
                        "  store <{n} x {lt}> {vec_val}, {ptr_ty_str} {ptr_val}, align {align}"
                    );
                });
            }
            LlvmCustomOp::CvtBf16x2FromF32 { dst, hi, lo } => {
                let hi_val = self.eval_operand(hi, IrType::F32);
                let lo_val = self.eval_operand(lo, IrType::F32);
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = call i32 @__amda_f32x2_to_bf16x2_rn(float {hi_val}, float {lo_val})"
                );
                self.store_reg(*dst, &res, IrType::U32);
            }
            LlvmCustomOp::Cttz { dst, src, is_64 } => {
                let ty = if *is_64 { IrType::U64 } else { IrType::U32 };
                let lt = ty.llvm_ty();
                let s = self.eval_operand(src, ty);
                let res = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {res} = call {lt} @llvm.cttz.{lt}({lt} {s}, i1 false)"
                );
                self.store_reg(*dst, &res, ty);
            }
            LlvmCustomOp::BarRed {
                dst,
                pred_reg,
                op,
                slot_off,
            } => {
                let (pv, pty) = self.load_reg(*pred_reg);
                let b_val = self.coerce_val(&pv, pty, IrType::Pred);
                if self.warp_pack64 {
                    self.reset_bb_caches();
                    self.emit_barrier_llvm();
                    self.reset_bb_caches();
                    let mask64 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {mask64} = call i64 @llvm.amdgcn.ballot.i64(i1 {b_val})"
                    );
                    let sh64 = self.get_or_emit_subwarp_shift64();
                    let sft = self.next_tmp();
                    let b32 = self.next_tmp();
                    let _ = writeln!(self.out, "  {sft} = lshr i64 {mask64}, {sh64}");
                    let _ = writeln!(self.out, "  {b32} = trunc i64 {sft} to i32");
                    match op {
                        BarRedOp::Or => {
                            let res = self.next_tmp();
                            let _ = writeln!(self.out, "  {res} = icmp ne i32 {b32}, 0");
                            self.store_reg(*dst, &res, IrType::Pred);
                        }
                        BarRedOp::And => {
                            let active32 = self.get_or_emit_block_active_mask();
                            let res = self.next_tmp();
                            let _ = writeln!(self.out, "  {res} = icmp eq i32 {b32}, {active32}");
                            self.store_reg(*dst, &res, IrType::Pred);
                        }
                        BarRedOp::Popc => {
                            let res = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {res} = call i32 @llvm.ctpop.i32(i32 {b32})"
                            );
                            self.store_reg(*dst, &res, IrType::U32);
                        }
                    }
                    return;
                }
                let wave32 = self.kernel.metadata.wavefront_size == 32;
                let (w_contrib, is_leader) = if wave32 {
                    let mask32 = self.next_tmp();
                    let active32 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {mask32} = call i32 @llvm.amdgcn.ballot.i32(i1 {b_val})"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {active32} = call i32 @llvm.amdgcn.ballot.i32(i1 true)"
                    );
                    let contrib = match op {
                        BarRedOp::Or => {
                            let c1 = self.next_tmp();
                            let c = self.next_tmp();
                            let _ = writeln!(self.out, "  {c1} = icmp ne i32 {mask32}, 0");
                            let _ = writeln!(self.out, "  {c} = zext i1 {c1} to i32");
                            c
                        }
                        BarRedOp::And => {
                            let c1 = self.next_tmp();
                            let c = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {c1} = icmp eq i32 {mask32}, {active32}"
                            );
                            let _ = writeln!(self.out, "  {c} = zext i1 {c1} to i32");
                            c
                        }
                        BarRedOp::Popc => {
                            let c = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {c} = call i32 @llvm.ctpop.i32(i32 {mask32})"
                            );
                            c
                        }
                    };
                    let hw_lane = self.get_or_emit_hw_lane();
                    let leader = self.next_tmp();
                    let is_ldr = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {leader} = call i32 @llvm.cttz.i32(i32 {active32}, i1 false)"
                    );
                    let _ = writeln!(self.out, "  {is_ldr} = icmp eq i32 {hw_lane}, {leader}");
                    (contrib, is_ldr)
                } else {
                    let mask64 = self.next_tmp();
                    let active64 = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {mask64} = call i64 @llvm.amdgcn.ballot.i64(i1 {b_val})"
                    );
                    let _ = writeln!(
                        self.out,
                        "  {active64} = call i64 @llvm.amdgcn.ballot.i64(i1 true)"
                    );
                    let contrib = match op {
                        BarRedOp::Or => {
                            let c1 = self.next_tmp();
                            let c = self.next_tmp();
                            let _ = writeln!(self.out, "  {c1} = icmp ne i64 {mask64}, 0");
                            let _ = writeln!(self.out, "  {c} = zext i1 {c1} to i32");
                            c
                        }
                        BarRedOp::And => {
                            let c1 = self.next_tmp();
                            let c = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {c1} = icmp eq i64 {mask64}, {active64}"
                            );
                            let _ = writeln!(self.out, "  {c} = zext i1 {c1} to i32");
                            c
                        }
                        BarRedOp::Popc => {
                            let c64 = self.next_tmp();
                            let c = self.next_tmp();
                            let _ = writeln!(
                                self.out,
                                "  {c64} = call i64 @llvm.ctpop.i64(i64 {mask64})"
                            );
                            let _ = writeln!(self.out, "  {c} = trunc i64 {c64} to i32");
                            c
                        }
                    };
                    let hw_lane = self.get_or_emit_hw_lane();
                    let leader64 = self.next_tmp();
                    let leader32 = self.next_tmp();
                    let is_ldr = self.next_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {leader64} = call i64 @llvm.cttz.i64(i64 {active64}, i1 false)"
                    );
                    let _ = writeln!(self.out, "  {leader32} = trunc i64 {leader64} to i32");
                    let _ = writeln!(self.out, "  {is_ldr} = icmp eq i32 {hw_lane}, {leader32}");
                    (contrib, is_ldr)
                };
                self.reset_bb_caches();
                // 1. Ensure prior bar.red reads finish before thread 0 resets the slot.
                self.emit_barrier_llvm();
                let (slot_ptr, slot_ptr_ty) =
                    self.emit_addr_ptr(AddressSpace::Shared, &IrOperand::ImmU64(*slot_off as u64), 0);
                let tx = self.emit_special(SpecialReg::TidX);
                let ty = self.emit_special(SpecialReg::TidY);
                let tz = self.emit_special(SpecialReg::TidZ);
                let txy = self.next_tmp();
                let txyz = self.next_tmp();
                let is_t0 = self.next_tmp();
                let init_bb = self.next_bb("bar_red_init");
                let after_init_bb = self.next_bb("bar_red_after_init");
                let _ = writeln!(self.out, "  {txy} = or i32 {tx}, {ty}");
                let _ = writeln!(self.out, "  {txyz} = or i32 {txy}, {tz}");
                let _ = writeln!(self.out, "  {is_t0} = icmp eq i32 {txyz}, 0");
                let _ = writeln!(
                    self.out,
                    "  br i1 {is_t0}, label %{init_bb}, label %{after_init_bb}"
                );
                let _ = writeln!(self.out, "{init_bb}:");
                let init_val = if *op == BarRedOp::And { 1 } else { 0 };
                let _ = writeln!(
                    self.out,
                    "  store i32 {init_val}, {slot_ptr_ty} {slot_ptr}, align 4"
                );
                let _ = writeln!(self.out, "  br label %{after_init_bb}");
                let _ = writeln!(self.out, "{after_init_bb}:");
                // 2. Ensure slot initialization completes before wave leaders accumulate.
                self.emit_barrier_llvm();
                let atom_bb = self.next_bb("bar_red_atom");
                let after_atom_bb = self.next_bb("bar_red_after_atom");
                let _ = writeln!(
                    self.out,
                    "  br i1 {is_leader}, label %{atom_bb}, label %{after_atom_bb}"
                );
                let _ = writeln!(self.out, "{atom_bb}:");
                let rmw = match op {
                    BarRedOp::Or => "or",
                    BarRedOp::And => "and",
                    BarRedOp::Popc => "add",
                };
                let old = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {old} = atomicrmw {rmw} {slot_ptr_ty} {slot_ptr}, i32 {w_contrib} syncscope(\"workgroup\") monotonic"
                );
                let _ = writeln!(self.out, "  br label %{after_atom_bb}");
                let _ = writeln!(self.out, "{after_atom_bb}:");
                // 3. Ensure all wave leaders finish before every thread reads the reduced slot.
                self.emit_barrier_llvm();
                let reduced = self.next_tmp();
                let _ = writeln!(
                    self.out,
                    "  {reduced} = load i32, {slot_ptr_ty} {slot_ptr}, align 4"
                );
                self.reset_bb_caches();
                match op {
                    BarRedOp::Popc => self.store_reg(*dst, &reduced, IrType::U32),
                    BarRedOp::Or | BarRedOp::And => {
                        let as_pred = self.next_tmp();
                        let _ = writeln!(self.out, "  {as_pred} = icmp ne i32 {reduced}, 0");
                        self.store_reg(*dst, &as_pred, IrType::Pred);
                    }
                }
            }
            LlvmCustomOp::IsSpaceP { dst, src, space } => {
                let s64 = self.eval_operand(src, IrType::U64);
                let flat_ptr = self.next_tmp();
                let _ = writeln!(self.out, "  {flat_ptr} = inttoptr i64 {s64} to ptr");
                let res = match space {
                    AddressSpace::Shared => {
                        let r = self.next_tmp();
                        let _ = writeln!(
                            self.out,
                            "  {r} = call i1 @llvm.amdgcn.is.shared(ptr {flat_ptr})"
                        );
                        r
                    }
                    AddressSpace::Private => {
                        let r = self.next_tmp();
                        let _ = writeln!(
                            self.out,
                            "  {r} = call i1 @llvm.amdgcn.is.private(ptr {flat_ptr})"
                        );
                        r
                    }
                    _ => {
                        let is_sh = self.next_tmp();
                        let is_pr = self.next_tmp();
                        let sh_or_pr = self.next_tmp();
                        let not_sp = self.next_tmp();
                        let non_null = self.next_tmp();
                        let r = self.next_tmp();
                        let _ = writeln!(
                            self.out,
                            "  {is_sh} = call i1 @llvm.amdgcn.is.shared(ptr {flat_ptr})"
                        );
                        let _ = writeln!(
                            self.out,
                            "  {is_pr} = call i1 @llvm.amdgcn.is.private(ptr {flat_ptr})"
                        );
                        let _ = writeln!(self.out, "  {sh_or_pr} = or i1 {is_sh}, {is_pr}");
                        let _ = writeln!(self.out, "  {not_sp} = xor i1 {sh_or_pr}, true");
                        let _ = writeln!(self.out, "  {non_null} = icmp ne i64 {s64}, 0");
                        let _ = writeln!(self.out, "  {r} = and i1 {not_sp}, {non_null}");
                        r
                    }
                };
                self.store_reg(*dst, &res, IrType::Pred);
            }
        }
    }
}

impl IrType {
    pub(crate) const fn is_float_ty(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32 | Self::F64)
    }
}

fn zero_literal(ty: IrType) -> String {
    match ty {
        IrType::F16 | IrType::Bf16 | IrType::F32 | IrType::F64 => "0.0".to_owned(),
        IrType::Pred => "false".to_owned(),
        _ => "0".to_owned(),
    }
}

fn format_llvm_f32(v: f32) -> String {
    let bits64 = f64::from(v).to_bits();
    format!("0x{bits64:016X}")
}

fn format_llvm_f64(v: f64) -> String {
    format!("0x{:016X}", v.to_bits())
}

fn emit_mma_fb_math_body(
    out: &mut String,
    tmp: &mut usize,
    kind: MmaSyncKind,
    hw_lane: &str,
    a_vals: [&str; 4],
    b_vals: [&str; 2],
    c_vals: [&str; 4],
) -> [String; 4] {
    let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
    let is_bf16 = kind == MmaSyncKind::F32Bf16M16N8K16;
    let next = |tmp: &mut usize| -> String {
        *tmp += 1;
        format!("%t{}", *tmp)
    };
    let emit_bperm = |out: &mut String, tmp: &mut usize, lane: &str, src: &str| -> String {
        let addr = next(tmp);
        let res = next(tmp);
        let _ = writeln!(out, "  {addr} = shl i32 {lane}, 2");
        let _ = writeln!(
            out,
            "  {res} = call i32 @llvm.amdgcn.ds.bpermute(i32 {addr}, i32 {src})"
        );
        res
    };
    let emit_unpack2 = |out: &mut String, tmp: &mut usize, packed: &str| -> (String, String) {
        if is_bf16 {
            let lo16 = next(tmp);
            let lo_sh = next(tmp);
            let lo_f = next(tmp);
            let hi_sh = next(tmp);
            let hi_f = next(tmp);
            let _ = writeln!(out, "  {lo16} = and i32 {packed}, 65535");
            let _ = writeln!(out, "  {lo_sh} = shl i32 {lo16}, 16");
            let _ = writeln!(out, "  {lo_f} = bitcast i32 {lo_sh} to float");
            let _ = writeln!(out, "  {hi_sh} = and i32 {packed}, -65536");
            let _ = writeln!(out, "  {hi_f} = bitcast i32 {hi_sh} to float");
            (lo_f, hi_f)
        } else {
            let lo16 = next(tmp);
            let lo_h = next(tmp);
            let lo_f = next(tmp);
            let hi_u = next(tmp);
            let hi16 = next(tmp);
            let hi_h = next(tmp);
            let hi_f = next(tmp);
            let _ = writeln!(out, "  {lo16} = trunc i32 {packed} to i16");
            let _ = writeln!(out, "  {lo_h} = bitcast i16 {lo16} to half");
            let _ = writeln!(out, "  {lo_f} = fpext half {lo_h} to float");
            let _ = writeln!(out, "  {hi_u} = lshr i32 {packed}, 16");
            let _ = writeln!(out, "  {hi16} = trunc i32 {hi_u} to i16");
            let _ = writeln!(out, "  {hi_h} = bitcast i16 {hi16} to half");
            let _ = writeln!(out, "  {hi_f} = fpext half {hi_h} to float");
            (lo_f, hi_f)
        }
    };

    let fb_ptx = next(tmp);
    let fb_g = next(tmp);
    let fb_t = next(tmp);
    let fb_wb = next(tmp);
    let fb_ga4 = next(tmp);
    let fb_a0 = next(tmp);
    let fb_ce = next(tmp);
    let fb_co = next(tmp);
    let fb_be4 = next(tmp);
    let fb_bo4 = next(tmp);
    let fb_be0 = next(tmp);
    let fb_bo0 = next(tmp);
    let _ = writeln!(out, "  {fb_ptx} = and i32 {hw_lane}, 31");
    let _ = writeln!(out, "  {fb_g} = lshr i32 {fb_ptx}, 2");
    let _ = writeln!(out, "  {fb_t} = and i32 {fb_ptx}, 3");
    let _ = writeln!(out, "  {fb_wb} = and i32 {hw_lane}, 32");
    let _ = writeln!(out, "  {fb_ga4} = shl i32 {fb_g}, 2");
    let _ = writeln!(out, "  {fb_a0} = or i32 {fb_wb}, {fb_ga4}");
    let _ = writeln!(out, "  {fb_ce} = shl i32 {fb_t}, 1");
    let _ = writeln!(out, "  {fb_co} = or i32 {fb_ce}, 1");
    let _ = writeln!(out, "  {fb_be4} = shl i32 {fb_ce}, 2");
    let _ = writeln!(out, "  {fb_bo4} = shl i32 {fb_co}, 2");
    let _ = writeln!(out, "  {fb_be0} = or i32 {fb_wb}, {fb_be4}");
    let _ = writeln!(out, "  {fb_bo0} = or i32 {fb_wb}, {fb_bo4}");

    let mut acc = [
        c_vals[0].to_owned(),
        c_vals[1].to_owned(),
        c_vals[2].to_owned(),
        c_vals[3].to_owned(),
    ];
    for kh in 0..2usize {
        let a_lo = a_vals[kh * 2];
        let a_hi = a_vals[kh * 2 + 1];
        let b_reg = b_vals[kh];
        for kt in 0..4u32 {
            let la = next(tmp);
            let lbe = next(tmp);
            let lbo = next(tmp);
            let _ = writeln!(out, "  {la} = or i32 {fb_a0}, {kt}");
            let _ = writeln!(out, "  {lbe} = or i32 {fb_be0}, {kt}");
            let _ = writeln!(out, "  {lbo} = or i32 {fb_bo0}, {kt}");
            let av0 = emit_bperm(out, tmp, &la, a_lo);
            let av1 = emit_bperm(out, tmp, &la, a_hi);
            let bve = emit_bperm(out, tmp, &lbe, b_reg);
            let bvo = emit_bperm(out, tmp, &lbo, b_reg);
            if is_s8 {
                let n0 = next(tmp);
                let n1 = next(tmp);
                let n2 = next(tmp);
                let n3 = next(tmp);
                let _ = writeln!(
                    out,
                    "  {n0} = call i32 @llvm.amdgcn.sdot4(i32 {av0}, i32 {bve}, i32 {}, i1 false)",
                    acc[0]
                );
                let _ = writeln!(
                    out,
                    "  {n1} = call i32 @llvm.amdgcn.sdot4(i32 {av0}, i32 {bvo}, i32 {}, i1 false)",
                    acc[1]
                );
                let _ = writeln!(
                    out,
                    "  {n2} = call i32 @llvm.amdgcn.sdot4(i32 {av1}, i32 {bve}, i32 {}, i1 false)",
                    acc[2]
                );
                let _ = writeln!(
                    out,
                    "  {n3} = call i32 @llvm.amdgcn.sdot4(i32 {av1}, i32 {bvo}, i32 {}, i1 false)",
                    acc[3]
                );
                acc = [n0, n1, n2, n3];
            } else if let Some((a_e5m2, b_e5m2)) = kind.fp8_operand_pair() {
                let a_hlp = if a_e5m2 {
                    "@__amda_e5m2_to_f16"
                } else {
                    "@__amda_e4m3_to_f16"
                };
                let b_hlp = if b_e5m2 {
                    "@__amda_e5m2_to_f16"
                } else {
                    "@__amda_e4m3_to_f16"
                };
                let decode4 =
                    |out: &mut String, tmp: &mut usize, word: &str, hlp: &str| -> [String; 4] {
                        core::array::from_fn(|byte_idx| {
                            let sh = if byte_idx == 0 {
                                word.to_owned()
                            } else {
                                let s = next(tmp);
                                let _ = writeln!(out, "  {s} = lshr i32 {word}, {}", byte_idx * 8);
                                s
                            };
                            let b8 = next(tmp);
                            let h = next(tmp);
                            let f = next(tmp);
                            let _ = writeln!(out, "  {b8} = trunc i32 {sh} to i8");
                            let _ = writeln!(out, "  {h} = call half {hlp}(i8 {b8})");
                            let _ = writeln!(out, "  {f} = fpext half {h} to float");
                            f
                        })
                    };
                let a0s = decode4(out, tmp, &av0, a_hlp);
                let a1s = decode4(out, tmp, &av1, a_hlp);
                let bes = decode4(out, tmp, &bve, b_hlp);
                let bos = decode4(out, tmp, &bvo, b_hlp);
                let fma4 = |out: &mut String,
                            tmp: &mut usize,
                            af: &[String; 4],
                            bf: &[String; 4],
                            init: &str|
                 -> String {
                    let mut cur = init.to_owned();
                    for idx in 0..4usize {
                        let m = next(tmp);
                        let _ = writeln!(
                            out,
                            "  {m} = call float @llvm.fma.f32(float {}, float {}, float {cur})",
                            af[idx], bf[idx]
                        );
                        cur = m;
                    }
                    cur
                };
                let n0 = fma4(out, tmp, &a0s, &bes, &acc[0]);
                let n1 = fma4(out, tmp, &a0s, &bos, &acc[1]);
                let n2 = fma4(out, tmp, &a1s, &bes, &acc[2]);
                let n3 = fma4(out, tmp, &a1s, &bos, &acc[3]);
                acc = [n0, n1, n2, n3];
            } else {
                let (a0f0, a0f1) = emit_unpack2(out, tmp, &av0);
                let (a1f0, a1f1) = emit_unpack2(out, tmp, &av1);
                let (bef0, bef1) = emit_unpack2(out, tmp, &bve);
                let (bof0, bof1) = emit_unpack2(out, tmp, &bvo);
                let fma2 = |out: &mut String,
                            tmp: &mut usize,
                            af0: &str,
                            af1: &str,
                            bf0: &str,
                            bf1: &str,
                            cur: &str| {
                    let m0 = next(tmp);
                    let m1 = next(tmp);
                    let _ = writeln!(
                        out,
                        "  {m0} = call float @llvm.fma.f32(float {af0}, float {bf0}, float {cur})"
                    );
                    let _ = writeln!(
                        out,
                        "  {m1} = call float @llvm.fma.f32(float {af1}, float {bf1}, float {m0})"
                    );
                    m1
                };
                let n0 = fma2(out, tmp, &a0f0, &a0f1, &bef0, &bef1, &acc[0]);
                let n1 = fma2(out, tmp, &a0f0, &a0f1, &bof0, &bof1, &acc[1]);
                let n2 = fma2(out, tmp, &a1f0, &a1f1, &bef0, &bef1, &acc[2]);
                let n3 = fma2(out, tmp, &a1f0, &a1f1, &bof0, &bof1, &acc[3]);
                acc = [n0, n1, n2, n3];
            }
        }
    }
    acc
}

fn emit_mma_fb_helper(out: &mut String, kind: MmaSyncKind, attr_idx: usize) {
    let is_s8 = kind == MmaSyncKind::S32S8M16N8K32;
    let acc_llvm = if is_s8 { "i32" } else { "float" };
    let ret_ty = format!("{{ {acc_llvm}, {acc_llvm}, {acc_llvm}, {acc_llvm} }}");
    let sym = format!("@__amda_mma_fb_{}", kind.fb_suffix());
    let mut tmp = 0usize;
    let _ = writeln!(
        out,
        "define internal fastcc {ret_ty} {sym}(i32 %hw_lane, i32 %a0, i32 %a1, i32 %a2, i32 %a3, i32 %b0, i32 %b1, {acc_llvm} %c0, {acc_llvm} %c1, {acc_llvm} %c2, {acc_llvm} %c3) #{attr_idx} {{"
    );
    let _ = writeln!(out, "entry:");
    let acc = emit_mma_fb_math_body(
        out,
        &mut tmp,
        kind,
        "%hw_lane",
        ["%a0", "%a1", "%a2", "%a3"],
        ["%b0", "%b1"],
        ["%c0", "%c1", "%c2", "%c3"],
    );
    let next = |tmp: &mut usize| -> String {
        *tmp += 1;
        format!("%t{}", *tmp)
    };
    let r0 = next(&mut tmp);
    let r1 = next(&mut tmp);
    let r2 = next(&mut tmp);
    let r3 = next(&mut tmp);
    let _ = writeln!(out, "  {r0} = insertvalue {ret_ty} undef, {acc_llvm} {}, 0", acc[0]);
    let _ = writeln!(out, "  {r1} = insertvalue {ret_ty} {r0}, {acc_llvm} {}, 1", acc[1]);
    let _ = writeln!(out, "  {r2} = insertvalue {ret_ty} {r1}, {acc_llvm} {}, 2", acc[2]);
    let _ = writeln!(out, "  {r3} = insertvalue {ret_ty} {r2}, {acc_llvm} {}, 3", acc[3]);
    let _ = writeln!(out, "  ret {ret_ty} {r3}");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);
}

fn emit_llvm_math_helpers(out: &mut String) {
    let _ = writeln!(out, "define internal float @__amda_rsqrt_f32(float %x) #5 {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %s = call afn float @llvm.sqrt.f32(float %x)");
    let _ = writeln!(out, "  %r = fdiv arcp afn float 1.0, %s");
    let _ = writeln!(out, "  ret float %r");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    out.push_str(
        "define internal half @__amda_e4m3_to_f16(i8 %b) #5 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %sb = and i16 %u, 128\n\
         \x20 %sign = shl i16 %sb, 8\n\
         \x20 %abs7 = and i16 %u, 127\n\
         \x20 %e4 = lshr i16 %abs7, 3\n\
         \x20 %m3 = and i16 %abs7, 7\n\
         \x20 %m64 = zext i16 %m3 to i64\n\
         \x20 %sh = shl i64 %m64, 3\n\
         \x20 %tbl = lshr i64 2531622362363467776, %sh\n\
         \x20 %thi = trunc i64 %tbl to i16\n\
         \x20 %thi8 = and i16 %thi, 255\n\
         \x20 %sub_mag = shl i16 %thi8, 8\n\
         \x20 %a7s = shl i16 %abs7, 7\n\
         \x20 %norm_mag = add i16 %a7s, 8192\n\
         \x20 %is_nan = icmp eq i16 %abs7, 127\n\
         \x20 %is_sub = icmp eq i16 %e4, 0\n\
         \x20 %m1 = select i1 %is_nan, i16 32256, i16 %norm_mag\n\
         \x20 %mag = select i1 %is_sub, i16 %sub_mag, i16 %m1\n\
         \x20 %bits = or i16 %sign, %mag\n\
         \x20 %h = bitcast i16 %bits to half\n\
         \x20 ret half %h\n\
         }\n\n\
         define internal half @__amda_e5m2_to_f16(i8 %b) #5 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %bits = shl i16 %u, 8\n\
         \x20 %h = bitcast i16 %bits to half\n\
         \x20 ret half %h\n\
         }\n\n\
         define internal i64 @__amda_fp8_sanitize_negzero_i64(i64 %x) #5 {\n\
         entry:\n\
         \x20 %t = and i64 %x, 9187201950435737471\n\
         \x20 %s = add i64 %t, 9187201950435737471\n\
         \x20 %m = or i64 %s, 9187201950435737471\n\
         \x20 %out = and i64 %x, %m\n\
         \x20 ret i64 %out\n\
         }\n\n",
    );
    let _ = write!(
        out,
        "define internal i8 @__amda_f32_to_e4m3(float %v) #5 {{\n\
         entry:\n\
         \x20 %u = bitcast float %v to i32\n\
         \x20 %s32 = lshr i32 %u, 24\n\
         \x20 %s8 = trunc i32 %s32 to i8\n\
         \x20 %sign8 = and i8 %s8, -128\n\
         \x20 %mag = and i32 %u, 2147483647\n\
         \x20 %is_nan = icmp ugt i32 %mag, {f32_nan}\n\
         \x20 %is_sat = icmp uge i32 %mag, {e4_max}\n\
         \x20 %is_norm = icmp uge i32 %mag, {e4_nmin}\n\
         \x20 %nm = sub i32 %mag, {e4_bias}\n\
         \x20 %nls = lshr i32 %nm, 20\n\
         \x20 %nlsb = and i32 %nls, 1\n\
         \x20 %nadd0 = add i32 %nm, 524287\n\
         \x20 %nadd1 = add i32 %nadd0, %nlsb\n\
         \x20 %nres32 = lshr i32 %nadd1, 20\n\
         \x20 %nres = trunc i32 %nres32 to i8\n\
         \x20 %sub_ok = icmp uge i32 %mag, {e4_smin}\n\
         \x20 %exp = lshr i32 %mag, 23\n\
         \x20 %sh_raw = sub i32 141, %exp\n\
         \x20 %sh = select i1 %sub_ok, i32 %sh_raw, i32 21\n\
         \x20 %m_raw = and i32 %mag, 8388607\n\
         \x20 %mant24 = or i32 %m_raw, 8388608\n\
         \x20 %shm1 = sub i32 %sh, 1\n\
         \x20 %pow = shl i32 1, %shm1\n\
         \x20 %half = sub i32 %pow, 1\n\
         \x20 %shifted = lshr i32 %mant24, %sh\n\
         \x20 %slsb = and i32 %shifted, 1\n\
         \x20 %sadd0 = add i32 %mant24, %half\n\
         \x20 %sadd1 = add i32 %sadd0, %slsb\n\
         \x20 %sres32 = lshr i32 %sadd1, %sh\n\
         \x20 %sres_raw = trunc i32 %sres32 to i8\n\
         \x20 %sres = select i1 %sub_ok, i8 %sres_raw, i8 0\n\
         \x20 %b0 = select i1 %is_norm, i8 %nres, i8 %sres\n\
         \x20 %b1 = select i1 %is_sat, i8 126, i8 %b0\n\
         \x20 %b2 = select i1 %is_nan, i8 127, i8 %b1\n\
         \x20 %res = or i8 %sign8, %b2\n\
         \x20 ret i8 %res\n\
         }}\n\n\
         define internal i8 @__amda_f32_to_e5m2(float %v) #5 {{\n\
         entry:\n\
         \x20 %u = bitcast float %v to i32\n\
         \x20 %s32 = lshr i32 %u, 24\n\
         \x20 %s8 = trunc i32 %s32 to i8\n\
         \x20 %sign8 = and i8 %s8, -128\n\
         \x20 %mag = and i32 %u, 2147483647\n\
         \x20 %is_nan = icmp ugt i32 %mag, {f32_nan}\n\
         \x20 %is_sat = icmp uge i32 %mag, {e5_max}\n\
         \x20 %is_norm = icmp uge i32 %mag, {e5_nmin}\n\
         \x20 %nm = sub i32 %mag, {e5_bias}\n\
         \x20 %nls = lshr i32 %nm, 21\n\
         \x20 %nlsb = and i32 %nls, 1\n\
         \x20 %nadd0 = add i32 %nm, 1048575\n\
         \x20 %nadd1 = add i32 %nadd0, %nlsb\n\
         \x20 %nres32 = lshr i32 %nadd1, 21\n\
         \x20 %nres = trunc i32 %nres32 to i8\n\
         \x20 %sub_ok = icmp uge i32 %mag, {e5_smin}\n\
         \x20 %exp = lshr i32 %mag, 23\n\
         \x20 %sh_raw = sub i32 134, %exp\n\
         \x20 %sh = select i1 %sub_ok, i32 %sh_raw, i32 22\n\
         \x20 %m_raw = and i32 %mag, 8388607\n\
         \x20 %mant24 = or i32 %m_raw, 8388608\n\
         \x20 %shm1 = sub i32 %sh, 1\n\
         \x20 %pow = shl i32 1, %shm1\n\
         \x20 %half = sub i32 %pow, 1\n\
         \x20 %shifted = lshr i32 %mant24, %sh\n\
         \x20 %slsb = and i32 %shifted, 1\n\
         \x20 %sadd0 = add i32 %mant24, %half\n\
         \x20 %sadd1 = add i32 %sadd0, %slsb\n\
         \x20 %sres32 = lshr i32 %sadd1, %sh\n\
         \x20 %sres_raw = trunc i32 %sres32 to i8\n\
         \x20 %sres = select i1 %sub_ok, i8 %sres_raw, i8 0\n\
         \x20 %b0 = select i1 %is_norm, i8 %nres, i8 %sres\n\
         \x20 %b1 = select i1 %is_sat, i8 123, i8 %b0\n\
         \x20 %b2 = select i1 %is_nan, i8 127, i8 %b1\n\
         \x20 %res = or i8 %sign8, %b2\n\
         \x20 ret i8 %res\n\
         }}\n\n",
        f32_nan = 0x7F80_0000u32,
        e4_max = 0x43E0_0000u32,
        e4_nmin = 0x3C80_0000u32,
        e4_bias = 0x3C00_0000u32,
        e4_smin = 0x3A00_0000u32,
        e5_max = 0x4760_0000u32,
        e5_nmin = 0x3880_0000u32,
        e5_bias = 0x3800_0000u32,
        e5_smin = 0x3600_0000u32,
    );

    out.push_str(
        "define internal i8 @__amda_f32_to_e2m1(float %v) #5 {\n\
         entry:\n\
         \x20 %u = bitcast float %v to i32\n\
         \x20 %s32 = lshr i32 %u, 28\n\
         \x20 %s8 = trunc i32 %s32 to i8\n\
         \x20 %sign4 = and i8 %s8, 8\n\
         \x20 %mag = and i32 %u, 2147483647\n\
         \x20 %is_nan = icmp ugt i32 %mag, 2139095040\n\
         \x20 %c1 = icmp ugt i32 %mag, 1048576000\n\
         \x20 %c2 = icmp uge i32 %mag, 1061158912\n\
         \x20 %c3 = icmp ugt i32 %mag, 1067450368\n\
         \x20 %c4 = icmp uge i32 %mag, 1071644672\n\
         \x20 %c5 = icmp ugt i32 %mag, 1075838976\n\
         \x20 %c6 = icmp uge i32 %mag, 1080033280\n\
         \x20 %c7 = icmp ugt i32 %mag, 1084227584\n\
         \x20 %z1 = zext i1 %c1 to i8\n\
         \x20 %z2 = zext i1 %c2 to i8\n\
         \x20 %z3 = zext i1 %c3 to i8\n\
         \x20 %z4 = zext i1 %c4 to i8\n\
         \x20 %z5 = zext i1 %c5 to i8\n\
         \x20 %z6 = zext i1 %c6 to i8\n\
         \x20 %z7 = zext i1 %c7 to i8\n\
         \x20 %s12 = add i8 %z1, %z2\n\
         \x20 %s34 = add i8 %z3, %z4\n\
         \x20 %s56 = add i8 %z5, %z6\n\
         \x20 %s14 = add i8 %s12, %s34\n\
         \x20 %s57 = add i8 %s56, %z7\n\
         \x20 %m3 = add i8 %s14, %s57\n\
         \x20 %raw4 = or i8 %sign4, %m3\n\
         \x20 %res = select i1 %is_nan, i8 0, i8 %raw4\n\
         \x20 ret i8 %res\n\
         }\n\n\
         define internal half @__amda_e2m1_to_f16(i8 %b, i1 %relu) #5 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %sb = and i16 %u, 8\n\
         \x20 %is_neg = icmp ne i16 %sb, 0\n\
         \x20 %clamp = and i1 %relu, %is_neg\n\
         \x20 %sign = shl i16 %sb, 12\n\
         \x20 %m3 = and i16 %u, 7\n\
         \x20 %m64 = zext i16 %m3 to i64\n\
         \x20 %sh = shl i64 %m64, 3\n\
         \x20 %tbl = lshr i64 5063244559876192256, %sh\n\
         \x20 %thi = trunc i64 %tbl to i16\n\
         \x20 %thi8 = and i16 %thi, 255\n\
         \x20 %mag = shl i16 %thi8, 8\n\
         \x20 %raw = or i16 %sign, %mag\n\
         \x20 %bits = select i1 %clamp, i16 0, i16 %raw\n\
         \x20 %h = bitcast i16 %bits to half\n\
         \x20 ret half %h\n\
         }\n\n\
         define internal i8 @__amda_f32_to_e3m2(float %v) #5 {\n\
         entry:\n\
         \x20 %u = bitcast float %v to i32\n\
         \x20 %s32 = lshr i32 %u, 26\n\
         \x20 %s8 = trunc i32 %s32 to i8\n\
         \x20 %sign6 = and i8 %s8, 32\n\
         \x20 %mag = and i32 %u, 2147483647\n\
         \x20 %is_nan = icmp ugt i32 %mag, 2139095040\n\
         \x20 %is_sat = icmp uge i32 %mag, 1105199104\n\
         \x20 %is_norm = icmp uge i32 %mag, 1048576000\n\
         \x20 %nm = sub i32 %mag, 1040187392\n\
         \x20 %nls = lshr i32 %nm, 21\n\
         \x20 %nlsb = and i32 %nls, 1\n\
         \x20 %nadd0 = add i32 %nm, 1048575\n\
         \x20 %nadd1 = add i32 %nadd0, %nlsb\n\
         \x20 %nres32 = lshr i32 %nadd1, 21\n\
         \x20 %nclamp = icmp ugt i32 %nres32, 31\n\
         \x20 %ncapped = select i1 %nclamp, i32 31, i32 %nres32\n\
         \x20 %nres = trunc i32 %ncapped to i8\n\
         \x20 %sub_ok = icmp ugt i32 %mag, 1023410176\n\
         \x20 %exp = lshr i32 %mag, 23\n\
         \x20 %sh_raw = sub i32 147, %exp\n\
         \x20 %sh = select i1 %sub_ok, i32 %sh_raw, i32 22\n\
         \x20 %m_raw = and i32 %mag, 8388607\n\
         \x20 %mant24 = or i32 %m_raw, 8388608\n\
         \x20 %shm1 = sub i32 %sh, 1\n\
         \x20 %pow = shl i32 1, %shm1\n\
         \x20 %half = sub i32 %pow, 1\n\
         \x20 %shifted = lshr i32 %mant24, %sh\n\
         \x20 %slsb = and i32 %shifted, 1\n\
         \x20 %sadd0 = add i32 %mant24, %half\n\
         \x20 %sadd1 = add i32 %sadd0, %slsb\n\
         \x20 %sres32 = lshr i32 %sadd1, %sh\n\
         \x20 %sres_raw = trunc i32 %sres32 to i8\n\
         \x20 %sres = select i1 %sub_ok, i8 %sres_raw, i8 0\n\
         \x20 %b0 = select i1 %is_norm, i8 %nres, i8 %sres\n\
         \x20 %b1 = select i1 %is_sat, i8 31, i8 %b0\n\
         \x20 %raw6 = or i8 %sign6, %b1\n\
         \x20 %res = select i1 %is_nan, i8 0, i8 %raw6\n\
         \x20 ret i8 %res\n\
         }\n\n\
         define internal half @__amda_e3m2_to_f16(i8 %b) #5 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %sb = and i16 %u, 32\n\
         \x20 %sign = shl i16 %sb, 10\n\
         \x20 %abs5 = and i16 %u, 31\n\
         \x20 %e3 = lshr i16 %abs5, 2\n\
         \x20 %m2 = and i16 %abs5, 3\n\
         \x20 %m64 = zext i16 %m2 to i64\n\
         \x20 %sh = shl i64 %m64, 3\n\
         \x20 %tbl = lshr i64 842017792, %sh\n\
         \x20 %thi = trunc i64 %tbl to i16\n\
         \x20 %thi8 = and i16 %thi, 255\n\
         \x20 %sub_mag = shl i16 %thi8, 8\n\
         \x20 %a5s = shl i16 %abs5, 8\n\
         \x20 %norm_mag = add i16 %a5s, 12288\n\
         \x20 %is_sub = icmp eq i16 %e3, 0\n\
         \x20 %mag = select i1 %is_sub, i16 %sub_mag, i16 %norm_mag\n\
         \x20 %bits = or i16 %sign, %mag\n\
         \x20 %h = bitcast i16 %bits to half\n\
         \x20 ret half %h\n\
         }\n\n\
         define internal i8 @__amda_f32_to_e2m3(float %v) #5 {\n\
         entry:\n\
         \x20 %u = bitcast float %v to i32\n\
         \x20 %s32 = lshr i32 %u, 26\n\
         \x20 %s8 = trunc i32 %s32 to i8\n\
         \x20 %sign6 = and i8 %s8, 32\n\
         \x20 %mag = and i32 %u, 2147483647\n\
         \x20 %is_nan = icmp ugt i32 %mag, 2139095040\n\
         \x20 %is_sat = icmp uge i32 %mag, 1089470464\n\
         \x20 %is_norm = icmp uge i32 %mag, 1065353216\n\
         \x20 %nm = sub i32 %mag, 1056964608\n\
         \x20 %nls = lshr i32 %nm, 20\n\
         \x20 %nlsb = and i32 %nls, 1\n\
         \x20 %nadd0 = add i32 %nm, 524287\n\
         \x20 %nadd1 = add i32 %nadd0, %nlsb\n\
         \x20 %nres32 = lshr i32 %nadd1, 20\n\
         \x20 %nclamp = icmp ugt i32 %nres32, 31\n\
         \x20 %ncapped = select i1 %nclamp, i32 31, i32 %nres32\n\
         \x20 %nres = trunc i32 %ncapped to i8\n\
         \x20 %sub_ok = icmp ugt i32 %mag, 1031798784\n\
         \x20 %exp = lshr i32 %mag, 23\n\
         \x20 %sh_raw = sub i32 149, %exp\n\
         \x20 %sh = select i1 %sub_ok, i32 %sh_raw, i32 21\n\
         \x20 %m_raw = and i32 %mag, 8388607\n\
         \x20 %mant24 = or i32 %m_raw, 8388608\n\
         \x20 %shm1 = sub i32 %sh, 1\n\
         \x20 %pow = shl i32 1, %shm1\n\
         \x20 %half = sub i32 %pow, 1\n\
         \x20 %shifted = lshr i32 %mant24, %sh\n\
         \x20 %slsb = and i32 %shifted, 1\n\
         \x20 %sadd0 = add i32 %mant24, %half\n\
         \x20 %sadd1 = add i32 %sadd0, %slsb\n\
         \x20 %sres32 = lshr i32 %sadd1, %sh\n\
         \x20 %sres_raw = trunc i32 %sres32 to i8\n\
         \x20 %sres = select i1 %sub_ok, i8 %sres_raw, i8 0\n\
         \x20 %b0 = select i1 %is_norm, i8 %nres, i8 %sres\n\
         \x20 %b1 = select i1 %is_sat, i8 31, i8 %b0\n\
         \x20 %raw6 = or i8 %sign6, %b1\n\
         \x20 %res = select i1 %is_nan, i8 0, i8 %raw6\n\
         \x20 ret i8 %res\n\
         }\n\n\
         define internal half @__amda_e2m3_to_f16(i8 %b) #5 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %sb = and i16 %u, 32\n\
         \x20 %sign = shl i16 %sb, 10\n\
         \x20 %abs5 = and i16 %u, 31\n\
         \x20 %e2 = lshr i16 %abs5, 3\n\
         \x20 %m3 = and i16 %abs5, 7\n\
         \x20 %m64 = zext i16 %m3 to i64\n\
         \x20 %sh = shl i64 %m64, 3\n\
         \x20 %tbl = lshr i64 4267786759029354496, %sh\n\
         \x20 %thi = trunc i64 %tbl to i16\n\
         \x20 %thi8 = and i16 %thi, 255\n\
         \x20 %sub_mag = shl i16 %thi8, 8\n\
         \x20 %a5s = shl i16 %abs5, 7\n\
         \x20 %norm_mag = add i16 %a5s, 14336\n\
         \x20 %is_sub = icmp eq i16 %e2, 0\n\
         \x20 %mag = select i1 %is_sub, i16 %sub_mag, i16 %norm_mag\n\
         \x20 %bits = or i16 %sign, %mag\n\
         \x20 %h = bitcast i16 %bits to half\n\
         \x20 ret half %h\n\
         }\n\n\
         define internal i8 @__amda_f32_to_ue8m0(float %v, i1 %rp, i1 %sat) #5 {\n\
         entry:\n\
         \x20 %u = bitcast float %v to i32\n\
         \x20 %mag = and i32 %u, 2147483647\n\
         \x20 %is_zero = icmp eq i32 %mag, 0\n\
         \x20 %not_zero = icmp ne i32 %mag, 0\n\
         \x20 %is_neg = icmp slt i32 %u, 0\n\
         \x20 %neg_nz = and i1 %is_neg, %not_zero\n\
         \x20 %is_nan = icmp ugt i32 %mag, 2139095040\n\
         \x20 %bad_nan = or i1 %is_nan, %neg_nz\n\
         \x20 %is_inf = icmp eq i32 %mag, 2139095040\n\
         \x20 %exp = lshr i32 %mag, 23\n\
         \x20 %mant = and i32 %mag, 8388607\n\
         \x20 %has_m = icmp ne i32 %mant, 0\n\
         \x20 %round_up = and i1 %rp, %has_m\n\
         \x20 %inc = zext i1 %round_up to i32\n\
         \x20 %exp_rounded = add i32 %exp, %inc\n\
         \x20 %is_sub = icmp eq i32 %exp, 0\n\
         \x20 %sub_gt_min = icmp ugt i32 %mag, 4194304\n\
         \x20 %sub_up = and i1 %rp, %sub_gt_min\n\
         \x20 %sub_code = select i1 %sub_up, i32 1, i32 0\n\
         \x20 %raw_code = select i1 %is_sub, i32 %sub_code, i32 %exp_rounded\n\
         \x20 %ovf = icmp uge i32 %raw_code, 255\n\
         \x20 %ovf_val = select i1 %sat, i32 254, i32 255\n\
         \x20 %c0 = select i1 %ovf, i32 %ovf_val, i32 %raw_code\n\
         \x20 %inf_val = select i1 %sat, i32 254, i32 255\n\
         \x20 %c1 = select i1 %is_inf, i32 %inf_val, i32 %c0\n\
         \x20 %c2 = select i1 %is_zero, i32 0, i32 %c1\n\
         \x20 %c3 = select i1 %bad_nan, i32 255, i32 %c2\n\
         \x20 %res = trunc i32 %c3 to i8\n\
         \x20 ret i8 %res\n\
         }\n\n\
         define internal i16 @__amda_ue8m0_to_bf16(i8 %b) #5 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %is_zero = icmp eq i16 %u, 0\n\
         \x20 %is_nan = icmp eq i16 %u, 255\n\
         \x20 %norm = shl i16 %u, 7\n\
         \x20 %c0 = select i1 %is_zero, i16 64, i16 %norm\n\
         \x20 %res = select i1 %is_nan, i16 32704, i16 %c0\n\
         \x20 ret i16 %res\n\
         }\n\n",
    );

    let log2_e = format_llvm_f32(std::f32::consts::LOG2_E);
    let two = format_llvm_f32(2.0);
    let twenty = format_llvm_f32(20.0);
    let neg_one = format_llvm_f32(-1.0);
    let _ = writeln!(out, "define internal float @__amda_tanh_f32(float %x) #5 {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %abs_x = call float @llvm.fabs.f32(float %x)");
    let _ = writeln!(out, "  %sat = fcmp oge float %abs_x, {twenty}");
    let _ = writeln!(out, "  %is_neg = fcmp olt float %x, 0.0");
    let _ = writeln!(out, "  %sat_val = select i1 %is_neg, float {neg_one}, float 1.0");
    let _ = writeln!(out, "  %two = fmul float %x, {two}");
    let _ = writeln!(out, "  %k = fmul float %two, {log2_e}");
    let _ = writeln!(out, "  %e = call float @llvm.exp2.f32(float %k)");
    let _ = writeln!(out, "  %num = fsub float %e, 1.0");
    let _ = writeln!(out, "  %den = fadd float %e, 1.0");
    let _ = writeln!(out, "  %raw = fdiv float %num, %den");
    let _ = writeln!(out, "  %r = select i1 %sat, float %sat_val, float %raw");
    let _ = writeln!(out, "  ret float %r");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    let _ = writeln!(out, "define internal i32 @__amda_prmt_b32(i32 %a, i32 %b, i32 %sel) #5 {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %a64 = zext i32 %a to i64");
    let _ = writeln!(out, "  %b64 = zext i32 %b to i64");
    let _ = writeln!(out, "  %bhi = shl i64 %b64, 32");
    let _ = writeln!(out, "  %ab = or i64 %a64, %bhi");
    for lane in 0..4 {
        let shift = lane * 4;
        let _ = writeln!(out, "  %shs{lane} = lshr i32 %sel, {shift}");
        let _ = writeln!(out, "  %nib{lane} = and i32 %shs{lane}, 15");
        let _ = writeln!(out, "  %idx{lane} = and i32 %nib{lane}, 7");
        let _ = writeln!(out, "  %bs{lane} = shl i32 %idx{lane}, 3");
        let _ = writeln!(out, "  %bs64_{lane} = zext i32 %bs{lane} to i64");
        let _ = writeln!(out, "  %ex{lane} = lshr i64 %ab, %bs64_{lane}");
        let _ = writeln!(out, "  %ex32_{lane} = trunc i64 %ex{lane} to i32");
        let _ = writeln!(out, "  %raw{lane} = and i32 %ex32_{lane}, 255");
        let _ = writeln!(out, "  %b8_{lane} = trunc i32 %raw{lane} to i8");
        let _ = writeln!(out, "  %sxt{lane} = sext i8 %b8_{lane} to i32");
        let _ = writeln!(out, "  %sar{lane} = ashr i32 %sxt{lane}, 7");
        let _ = writeln!(out, "  %sgnfill{lane} = and i32 %sar{lane}, 255");
        let _ = writeln!(out, "  %sflag{lane} = and i32 %nib{lane}, 8");
        let _ = writeln!(out, "  %iss{lane} = icmp ne i32 %sflag{lane}, 0");
        let _ = writeln!(out, "  %pick{lane} = select i1 %iss{lane}, i32 %sgnfill{lane}, i32 %raw{lane}");
        let osh = lane * 8;
        let _ = writeln!(out, "  %part{lane} = shl i32 %pick{lane}, {osh}");
    }
    let _ = writeln!(out, "  %p01 = or i32 %part0, %part1");
    let _ = writeln!(out, "  %p23 = or i32 %part2, %part3");
    let _ = writeln!(out, "  %out = or i32 %p01, %p23");
    let _ = writeln!(out, "  ret i32 %out");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    let _ = writeln!(
        out,
        "define internal i32 @__amda_dp4a(i32 %a, i32 %b, i32 %c, i1 %a_sgn, i1 %b_sgn) #5 {{"
    );
    let _ = writeln!(out, "entry:");
    let mut acc = "%c".to_owned();
    for lane in 0..4 {
        let sh = lane * 8;
        let _ = writeln!(out, "  %sa{lane} = lshr i32 %a, {sh}");
        let _ = writeln!(out, "  %ba{lane} = trunc i32 %sa{lane} to i8");
        let _ = writeln!(out, "  %asxt{lane} = sext i8 %ba{lane} to i32");
        let _ = writeln!(out, "  %azxt{lane} = zext i8 %ba{lane} to i32");
        let _ = writeln!(out, "  %va{lane} = select i1 %a_sgn, i32 %asxt{lane}, i32 %azxt{lane}");

        let _ = writeln!(out, "  %sb{lane} = lshr i32 %b, {sh}");
        let _ = writeln!(out, "  %bb{lane} = trunc i32 %sb{lane} to i8");
        let _ = writeln!(out, "  %bsxt{lane} = sext i8 %bb{lane} to i32");
        let _ = writeln!(out, "  %bzxt{lane} = zext i8 %bb{lane} to i32");
        let _ = writeln!(out, "  %vb{lane} = select i1 %b_sgn, i32 %bsxt{lane}, i32 %bzxt{lane}");

        let _ = writeln!(out, "  %prod{lane} = mul i32 %va{lane}, %vb{lane}");
        let next_acc = format!("%acc{lane}");
        let _ = writeln!(out, "  {next_acc} = add i32 {acc}, %prod{lane}");
        acc = next_acc;
    }
    let _ = writeln!(out, "  ret i32 {acc}");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    // Bit-exact IEEE-754 RNE FP32 -> BF16 (quietens NaNs, ties to even, preserves sign/+Inf/-Inf).
    out.push_str(
        "define internal bfloat @__amda_f32_to_bf16_rn(float %x) #5 {\n\
         entry:\n\
         \x20 %u = bitcast float %x to i32\n\
         \x20 %abs = and i32 %u, 2147483647\n\
         \x20 %is_nan = icmp ugt i32 %abs, 2139095040\n\
         \x20 %qnan = or i32 %u, 4194304\n\
         \x20 %lsb_sh = lshr i32 %u, 16\n\
         \x20 %lsb = and i32 %lsb_sh, 1\n\
         \x20 %bias = add i32 32767, %lsb\n\
         \x20 %rnd = add i32 %u, %bias\n\
         \x20 %sel = select i1 %is_nan, i32 %qnan, i32 %rnd\n\
         \x20 %hi = lshr i32 %sel, 16\n\
         \x20 %bf16_i16 = trunc i32 %hi to i16\n\
         \x20 %res = bitcast i16 %bf16_i16 to bfloat\n\
         \x20 ret bfloat %res\n\
         }\n\n\
         define internal i32 @__amda_f32x2_to_bf16x2_rn(float %hi, float %lo) #5 {\n\
         entry:\n\
         \x20 %uh = bitcast float %hi to i32\n\
         \x20 %ah = and i32 %uh, 2147483647\n\
         \x20 %nh = icmp ugt i32 %ah, 2139095040\n\
         \x20 %qh = or i32 %uh, 4194304\n\
         \x20 %lh_sh = lshr i32 %uh, 16\n\
         \x20 %lh = and i32 %lh_sh, 1\n\
         \x20 %bh = add i32 32767, %lh\n\
         \x20 %rh = add i32 %uh, %bh\n\
         \x20 %sh = select i1 %nh, i32 %qh, i32 %rh\n\
         \x20 %ul = bitcast float %lo to i32\n\
         \x20 %al = and i32 %ul, 2147483647\n\
         \x20 %nl = icmp ugt i32 %al, 2139095040\n\
         \x20 %ql = or i32 %ul, 4194304\n\
         \x20 %ll_sh = lshr i32 %ul, 16\n\
         \x20 %ll = and i32 %ll_sh, 1\n\
         \x20 %bl = add i32 32767, %ll\n\
         \x20 %rl = add i32 %ul, %bl\n\
         \x20 %sl = select i1 %nl, i32 %ql, i32 %rl\n\
         \x20 %packed = call i32 @llvm.amdgcn.perm(i32 %sh, i32 %sl, i32 117834498)\n\
         \x20 ret i32 %packed\n\
         }\n\n",
    );
}

/// How `dp4a` is lowered for a given target and operand signedness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dot4Lowering {
    /// `v_dot4(c)_i32_i8` via `llvm.amdgcn.sdot4` (both operands signed).
    Sdot4,
    /// `v_dot4_u32_u8` via `llvm.amdgcn.udot4` (both operands unsigned).
    Udot4,
    /// `v_dot4_i32_iu8` via `llvm.amdgcn.sudot4` (RDNA3/4, any signedness mix).
    Sudot4,
    /// Scalar shift/extend/multiply helper.
    Emulate,
}

fn dot4_lowering(target: IsaTarget, a_signed: bool, b_signed: bool) -> Dot4Lowering {
    if std::env::var("AMDA_DISABLE_HW_DOT4").as_deref() == Ok("1") {
        return Dot4Lowering::Emulate;
    }
    match target {
        IsaTarget::Gfx1100
        | IsaTarget::Gfx1101
        | IsaTarget::Gfx1102
        | IsaTarget::Gfx1103
        | IsaTarget::Gfx1150
        | IsaTarget::Gfx1151
        | IsaTarget::Gfx1200
        | IsaTarget::Gfx1201 => Dot4Lowering::Sudot4,
        IsaTarget::Gfx908
        | IsaTarget::Gfx90a
        | IsaTarget::Gfx942
        | IsaTarget::Gfx950
        | IsaTarget::Gfx1030 => {
            match (a_signed, b_signed) {
                (true, true) => Dot4Lowering::Sdot4,
                (false, false) => Dot4Lowering::Udot4,
                _ => Dot4Lowering::Emulate,
            }
        }
    }
}

const fn const_u32_operand(op: &IrOperand) -> Option<u32> {
    match op {
        IrOperand::ImmU64(v) => Some(*v as u32),
        IrOperand::ImmI64(v) => Some(*v as u32),
        _ => None,
    }
}

/// Converts a constant PTX `prmt.b32` 16-bit selector into an AMDGPU `v_perm_b32` 32-bit selector
/// when every nibble is either a direct byte select (`0..=7`) or odd-byte sign-fill (`9, 11, 13, 15`).
fn try_ptx_prmt_to_amd_perm(sel: &IrOperand) -> Option<u32> {
    if std::env::var("AMDA_DISABLE_HW_PERM").as_deref() == Ok("1") {
        return None;
    }
    let ptx_sel = const_u32_operand(sel)?;
    let mut out = 0u32;
    for i in 0..4 {
        let nib = (ptx_sel >> (i * 4)) & 0x0f;
        let perm_byte = if nib < 8 {
            nib
        } else if (nib & 1) == 1 {
            // `v_perm_b32` codes 8..=11 sign-extend bit 7 of bytes 1, 3, 5, 7 respectively.
            0x08 + ((nib - 8) >> 1)
        } else {
            return None;
        };
        out |= perm_byte << (i * 8);
    }
    Some(out)
}

/// Identifies 64-bit global pointer parameters on `kernel` that are provably never stored to,
/// mutated via atomics, or escaped in memory.
pub fn detect_readonly_global_ptr_params(kernel: &IrKernel) -> Vec<bool> {
    let n_params = kernel.params.len();
    if n_params == 0
        || !kernel.params.iter().any(|p| p.is_global_ptr)
        || kernel.insts.iter().any(|i| matches!(i.op, IrOp::Call { .. }))
    {
        return vec![false; n_params];
    }
    if n_params <= 63 {
        const UNKNOWN_BIT: u64 = 1u64 << 63;
        enum RegOriginTable {
            Flat(Vec<u64>),
            Sparse(HashMap<u32, u64>),
        }
        impl RegOriginTable {
            fn get(&self, reg: u32) -> u64 {
                match self {
                    Self::Flat(v) => v.get(reg as usize).copied().unwrap_or(0),
                    Self::Sparse(m) => m.get(&reg).copied().unwrap_or(0),
                }
            }
            fn or_insert(&mut self, reg: u32, bits: u64) -> bool {
                match self {
                    Self::Flat(v) => {
                        let slot = &mut v[reg as usize];
                        let next = *slot | bits;
                        let diff = next != *slot;
                        *slot = next;
                        diff
                    }
                    Self::Sparse(m) => {
                        let slot = m.entry(reg).or_insert(0);
                        let next = *slot | bits;
                        let diff = next != *slot;
                        *slot = next;
                        diff
                    }
                }
            }
        }
        let mut max_reg = 0u32;
        for inst in &kernel.insts {
            let dst = match &inst.op {
                IrOp::LoadParam { dst, .. }
                | IrOp::Mov { dst, .. }
                | IrOp::CvtaToGlobal { dst, .. }
                | IrOp::Cvt { dst, .. }
                | IrOp::UnaryMath { dst, .. }
                | IrOp::Bin { dst, .. }
                | IrOp::Mad { dst, .. }
                | IrOp::Selp { dst, .. } => *dst,
                IrOp::Load { dst, ty, .. } if ty.byte_size() >= 8 => *dst,
                _ => continue,
            };
            max_reg = max_reg.max(dst);
        }
        let mut origins = if max_reg < 65_536 {
            RegOriginTable::Flat(vec![0u64; max_reg as usize + 1])
        } else {
            RegOriginTable::Sparse(HashMap::new())
        };
        let op_mask = |op: &IrOperand, table: &RegOriginTable| -> u64 {
            match op {
                IrOperand::Param(idx) if (*idx as usize) < n_params => 1u64 << *idx,
                IrOperand::Reg(r) => table.get(*r),
                _ => 0,
            }
        };

        for _ in 0..4 {
            let mut changed = false;
            for inst in &kernel.insts {
                let (dst, merged) = match &inst.op {
                    IrOp::LoadParam { dst, param_idx, .. } => {
                        let bit = if (*param_idx as usize) < n_params {
                            1u64 << *param_idx
                        } else {
                            0
                        };
                        (*dst, bit)
                    }
                    IrOp::Mov { dst, src, .. }
                    | IrOp::CvtaToGlobal { dst, src }
                    | IrOp::Cvt { dst, src, .. }
                    | IrOp::UnaryMath { dst, src, .. } => (*dst, op_mask(src, &origins)),
                    IrOp::Bin { dst, lhs, rhs, .. } => {
                        (*dst, op_mask(lhs, &origins) | op_mask(rhs, &origins))
                    }
                    IrOp::Mad { dst, a, b, c, .. } => (
                        *dst,
                        op_mask(a, &origins) | op_mask(b, &origins) | op_mask(c, &origins),
                    ),
                    IrOp::Selp { dst, a, b, .. } => {
                        (*dst, op_mask(a, &origins) | op_mask(b, &origins))
                    }
                    IrOp::Load { dst, ty, .. } if ty.byte_size() >= 8 => (*dst, UNKNOWN_BIT),
                    _ => continue,
                };
                if merged != 0 && origins.or_insert(dst, merged) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut written_mask = 0u64;
        for inst in &kernel.insts {
            let base = match &inst.op {
                IrOp::Store {
                    space: AddressSpace::Global | AddressSpace::Generic,
                    base,
                    ..
                }
                | IrOp::Atomic {
                    space: AddressSpace::Global | AddressSpace::Generic,
                    base,
                    ..
                } => base,
                _ => continue,
            };
            let src_mask = op_mask(base, &origins);
            if src_mask == 0 || (src_mask & UNKNOWN_BIT) != 0 {
                return vec![false; n_params];
            }
            written_mask |= src_mask;
        }

        return (0..n_params)
            .map(|i| kernel.params[i].is_global_ptr && (written_mask & (1u64 << i)) == 0)
            .collect();
    }

    const UNKNOWN_ORIGIN: u32 = u32::MAX;
    let mut origins: HashMap<u32, HashSet<u32>> = HashMap::new();
    let op_origins = |op: &IrOperand, map: &HashMap<u32, HashSet<u32>>| -> HashSet<u32> {
        let mut s = HashSet::new();
        match op {
            IrOperand::Param(idx) => {
                s.insert(*idx);
            }
            IrOperand::Reg(r) => {
                if let Some(existing) = map.get(r) {
                    s.extend(existing.iter().copied());
                }
            }
            _ => {}
        }
        s
    };

    for _ in 0..4 {
        let mut changed = false;
        for inst in &kernel.insts {
            let (dst, merged) = match &inst.op {
                IrOp::LoadParam { dst, param_idx, .. } => {
                    let mut s = HashSet::new();
                    s.insert(*param_idx);
                    (*dst, s)
                }
                IrOp::Mov { dst, src, .. }
                | IrOp::CvtaToGlobal { dst, src }
                | IrOp::Cvt { dst, src, .. }
                | IrOp::UnaryMath { dst, src, .. } => (*dst, op_origins(src, &origins)),
                IrOp::Bin { dst, lhs, rhs, .. } => {
                    let mut s = op_origins(lhs, &origins);
                    s.extend(op_origins(rhs, &origins));
                    (*dst, s)
                }
                IrOp::Mad { dst, a, b, c, .. } => {
                    let mut s = op_origins(a, &origins);
                    s.extend(op_origins(b, &origins));
                    s.extend(op_origins(c, &origins));
                    (*dst, s)
                }
                IrOp::Selp { dst, a, b, .. } => {
                    let mut s = op_origins(a, &origins);
                    s.extend(op_origins(b, &origins));
                    (*dst, s)
                }
                IrOp::Load { dst, ty, .. } if ty.byte_size() >= 8 => {
                    let mut s = HashSet::new();
                    s.insert(UNKNOWN_ORIGIN);
                    (*dst, s)
                }
                _ => continue,
            };
            if !merged.is_empty() {
                let entry = origins.entry(dst).or_default();
                let prev_len = entry.len();
                entry.extend(merged);
                if entry.len() != prev_len {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut written = vec![false; n_params];
    for inst in &kernel.insts {
        let base = match &inst.op {
            IrOp::Store {
                space: AddressSpace::Global | AddressSpace::Generic,
                base,
                ..
            }
            | IrOp::Atomic {
                space: AddressSpace::Global | AddressSpace::Generic,
                base,
                ..
            } => base,
            _ => continue,
        };
        let src_set = op_origins(base, &origins);
        if src_set.is_empty() || src_set.contains(&UNKNOWN_ORIGIN) {
            return vec![false; n_params];
        }
        for idx in src_set {
            if let Some(slot) = written.get_mut(idx as usize) {
                *slot = true;
            }
        }
    }

    kernel
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| p.is_global_ptr && !written[i])
        .collect()
}

fn llvm_ret_struct_ty(tys: &[IrType]) -> String {
    let inner: Vec<&str> = tys.iter().map(|t| t.llvm_ty()).collect();
    format!("{{ {} }}", inner.join(", "))
}

fn emit_llvm_recursive_func(
    out: &mut String,
    func: &IrFunc,
    target: IsaTarget,
    attr_idx: usize,
    bf16_abi: Bf16OperandAbi,
    func_sigs: &HashMap<String, (Vec<IrType>, Vec<IrType>)>,
) {
    let ret_ty = match func.ret_tys.as_slice() {
        [] => "void".to_owned(),
        [ty] => ty.llvm_ty().to_owned(),
        many => llvm_ret_struct_ty(many),
    };
    let sym = format!("@__amda_fn_{}", sanitize_llvm_ident(&func.name));
    let _ = write!(out, "define internal {ret_ty} {sym}(");
    for (idx, ty) in func.params.iter().enumerate() {
        if idx > 0 {
            let _ = write!(out, ", ");
        }
        let _ = write!(out, "{} %arg_p{idx}", ty.llvm_ty());
    }
    let _ = writeln!(out, ") #{attr_idx} {{");
    let _ = writeln!(out, "entry:");
    if func.private_bytes > 0 {
        let _ = writeln!(
            out,
            "  %__amda_local = alloca [{} x i8], align 16, addrspace(5)",
            func.private_bytes
        );
    }
    let slots_at = out.len();
    for (idx, ty) in func.params.iter().enumerate() {
        let align = ty.byte_size().max(1);
        let _ = writeln!(
            out,
            "  store {} %arg_p{idx}, ptr addrspace(5) %reg_slot_{idx}, align {align}",
            ty.llvm_ty()
        );
    }

    let func_uses_warp = func.name.starts_with("__amda_noinline_mma_")
        || func
            .insts
            .iter()
            .any(|i| matches!(i.op, IrOp::WarpShuffle { .. } | IrOp::WarpVote { .. }));
    let synth_kernel = IrKernel {
        name: func.name.clone(),
        params: Vec::new(),
        reg_types: func.reg_types.clone(),
        shared_bytes: func.shared_bytes,
        private_bytes: func.private_bytes,
        wave_mode: if target.is_rdna() {
            WaveMode::NativeWave32
        } else if func_uses_warp {
            WaveMode::EmulatedWave32OnWave64
        } else {
            WaveMode::NativeWave64
        },
        insts: func.insts.clone(),
        metadata: KernelMetadata {
            name: func.name.clone(),
            symbol: format!("{}.kd", func.name),
            kernarg_segment_size: 0,
            group_segment_fixed_size: func.shared_bytes,
            private_segment_fixed_size: func.private_bytes,
            wavefront_size: target.native_wave_size(),
            max_flat_workgroup_size: 1024,
            args: Vec::new(),
        },
        const_data: func.const_data.clone(),
        global_vars: func.global_vars.clone(),
        funcs: Vec::new(),
        llvm_spans: Vec::new(),
        vec4_global_pcs: Vec::new(),
        atomic_modes: Vec::new(),
        nc_load_pcs: Vec::new(),
        signature: Default::default(),
    };
    let mut emitter = LlvmEmitter::new(
        out,
        &synth_kernel,
        target,
        CompanionMode::Primary,
        None,
        true,
        false,
        bf16_abi,
        false,
        vec![RegAddrSpace::Mixed; func.reg_types.len()],
        vec![None; func.reg_types.len()],
        HashMap::new(),
        func_sigs,
        Some(&func.ret_tys),
        func.params.len(),
    );
    for (pc, inst) in func.insts.iter().enumerate() {
        emitter.current_pc = pc as u32;
        emitter.emit_inst(inst);
    }
    if !emitter.block_terminated {
        emitter.emit_return_inst();
    }
    let slots = declare_reg_slots(&func.reg_types, &out[slots_at..]);
    out.insert_str(slots_at, &slots);
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);
}

#[allow(clippy::too_many_arguments)]
fn emit_llvm_kernel_with_attr_token(
    out: &mut String,
    kernel: &IrKernel,
    target: IsaTarget,
    attr_token: &str,
    companion: CompanionMode,
    bf16_abi: Bf16OperandAbi,
    func_sigs: &HashMap<String, (Vec<IrType>, Vec<IrType>)>,
    spec_block_dim: Option<[u32; 3]>,
    tc_has_nctaid_x: bool,
) -> bool {
    let warp_pack64 = companion == CompanionMode::WarpPack64;
    let is_tc_body = companion == CompanionMode::TcBody;
    let suffix = companion.suffix();
    let subwarp_stride = warp_pack64_subwarp_lds_stride(kernel);
    let lds_spill = crate::lds_spill::is_lds_spill_kernel(kernel);
    if !is_tc_body && subwarp_stride > 0 {
        if warp_pack64 {
            if kernel.shared_bytes == 0 {
                let _ = writeln!(
                    out,
                    "@__amda_lds_{}{WARP_PACK64_SUFFIX} = external hidden addrspace(3) global [0 x i8], align 16",
                    kernel.name
                );
            } else {
                let _ = writeln!(
                    out,
                    "@__amda_lds_{}{WARP_PACK64_SUFFIX} = internal addrspace(3) global [{} x i8] undef, align 16",
                    kernel.name,
                    subwarp_stride * 2
                );
            }
        } else if lds_spill {
            let _ = writeln!(
                out,
                "@__amda_lds_{} = internal addrspace(3) global [{} x i8] undef, align 16",
                kernel.name,
                crate::lds_spill::LDS_SPILL_GROUP_BYTES
            );
        } else if kernel.shared_bytes == 0 {
            let _ = writeln!(
                out,
                "@__amda_lds_{}{suffix} = external hidden addrspace(3) global [0 x i8], align 16",
                kernel.name
            );
        } else {
            let max_hw_lds = if target == IsaTarget::Gfx950 {
                163_840u32
            } else {
                crate::lds_spill::LDS_SPILL_GROUP_BYTES
            };
            let _ = writeln!(
                out,
                "@__amda_lds_{}{suffix} = internal addrspace(3) global [{} x i8] undef, align 16",
                kernel.name,
                kernel.shared_bytes.min(max_hw_lds)
            );
        }
    }

    if companion == CompanionMode::Primary && !kernel.const_data.is_empty() {
        let _ = write!(
            out,
            "@__amda_const_{} = internal addrspace(4) constant [{} x i8] [",
            kernel.name,
            kernel.const_data.len()
        );
        for (idx, b) in kernel.const_data.iter().enumerate() {
            if idx > 0 {
                let _ = write!(out, ", ");
            }
            let _ = write!(out, "i8 {b}");
        }
        let _ = writeln!(out, "], align 16");
    }

    let mut readonly_params = detect_readonly_global_ptr_params(kernel);
    if lds_spill {
        // The slab is written by the claim and release code, which is not part of the IR.
        if let Some(slab) = readonly_params.last_mut() {
            *slab = false;
        }
    }
    let emitted_name = if suffix.is_empty() {
        kernel.name.clone()
    } else {
        format!("{}{suffix}", kernel.name)
    };
    if is_tc_body {
        let _ = write!(
            out,
            "define internal void @__amda_tc_body_{}(",
            sanitize_llvm_ident(&kernel.name)
        );
    } else {
        let _ = write!(out, "define amdgpu_kernel void @{emitted_name}(");
    }
    for (idx, p) in kernel.params.iter().enumerate() {
        if idx > 0 {
            let _ = write!(out, ", ");
        }
        if p.is_global_ptr {
            if readonly_params.get(idx).copied().unwrap_or(false) {
                let _ = write!(out, "ptr addrspace(1) readonly %arg_{}", p.name);
            } else {
                let _ = write!(out, "ptr addrspace(1) %arg_{}", p.name);
            }
        } else if p.size > p.ty.byte_size() {
            if is_tc_body {
                let _ = write!(out, "ptr addrspace(4) %arg_{}", p.name);
            } else {
                let align = p.align.max(1);
                let _ = write!(
                    out,
                    "ptr addrspace(4) byref([{} x i8]) align {align} %arg_{}",
                    p.size, p.name
                );
            }
        } else {
            let _ = write!(out, "{} %arg_{}", p.ty.llvm_ty(), p.name);
        }
    }
    if is_tc_body {
        let sep = if kernel.params.is_empty() { "" } else { ", " };
        let _ = write!(out, "{sep}i32 %__amda_tc_cta, i32 %__amda_tc_tid");
        if tc_has_nctaid_x {
            let _ = write!(out, ", i32 %__amda_tc_nctaid");
        }
    }
    // Without the attribute LLVM keeps IEEE denormals. That suits kernels that
    // mix .ftz with unmarked operations: each marked operation flushes itself.
    let denormals = if floating::f32_flush(kernel, target) == floating::F32Flush::Kernel {
        crate::llvm_toolchain::FLUSH_F32_DENORMALS_ATTR
    } else {
        ""
    };
    let _ = writeln!(out, ") #{attr_token} {denormals}{{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(
        out,
        "  ; wave_mode = {:?}, kernarg_bytes = {}, shared_bytes = {}, private_bytes = {}",
        kernel.wave_mode, kernel.metadata.kernarg_segment_size, kernel.shared_bytes, kernel.private_bytes
    );

    let local_vec_n = local_ssa_vector_bytes(kernel);
    if let Some(n) = local_vec_n {
        let _ = writeln!(
            out,
            "  %__amda_local = alloca <{n} x i8>, align 16, addrspace(5)"
        );
        let _ = writeln!(
            out,
            "  store <{n} x i8> zeroinitializer, ptr addrspace(5) %__amda_local, align 16"
        );
    } else if kernel.private_bytes > 0 {
        let _ = writeln!(
            out,
            "  %__amda_local = alloca [{} x i8], align 16, addrspace(5)",
            kernel.private_bytes
        );
    }

    // Spill any scalar/pointer parameter accessed at a non-zero byte offset into `addrspace(5)`
    // (`byref([N x i8])` aggregate parameters are already `ptr addrspace(4)` in kernarg space).
    let mut needs_param_slot = vec![false; kernel.params.len()];
    for inst in &kernel.insts {
        if let IrOp::LoadParam {
            param_idx, offset, ..
        } = &inst.op
        {
            if *offset > 0 {
                if let Some(p) = kernel.params.get(*param_idx as usize) {
                    if p.size <= p.ty.byte_size() {
                        needs_param_slot[*param_idx as usize] = true;
                    }
                }
            }
        }
    }
    for (idx, p) in kernel.params.iter().enumerate() {
        if !needs_param_slot[idx] {
            continue;
        }
        if p.is_global_ptr {
            let _ = writeln!(
                out,
                "  %param_slot_{idx} = alloca i64, align 8, addrspace(5)"
            );
            let _ = writeln!(
                out,
                "  %param_i64_{idx} = ptrtoint ptr addrspace(1) %arg_{} to i64",
                p.name
            );
            let _ = writeln!(
                out,
                "  store i64 %param_i64_{idx}, ptr addrspace(5) %param_slot_{idx}, align 8"
            );
        } else {
            let lt = p.ty.llvm_ty();
            let align = p.ty.byte_size().max(1);
            let _ = writeln!(
                out,
                "  %param_slot_{idx} = alloca {lt}, align {align}, addrspace(5)"
            );
            let _ = writeln!(
                out,
                "  store {lt} %arg_{}, ptr addrspace(5) %param_slot_{idx}, align {align}",
                p.name
            );
        }
    }

    // The register slots are declared here once the body shows which of them need a zero init.
    let slots_at = out.len();

    if lds_spill {
        crate::lds_spill::emit_prologue(out, &format!("@__amda_lds_{}", kernel.name));
    }

    // Conservative single-param / byref-field global pointer provenance & barrier fence analysis.
    let local_escaped = has_escaped_local_ptr(kernel);
    let pure_global_generic = kernel_has_pure_global_generic(kernel, local_escaped);
    let reg_spaces = detect_reg_addr_spaces(kernel, local_escaped, pure_global_generic);
    let ptr_origins = detect_single_param_global_origins(kernel);
    // Spilled `.shared` data is VRAM, so a barrier has to order it like global memory.
    let needs_workgroup_fence_on_barrier =
        lds_spill || kernel_needs_workgroup_fence_on_barrier(kernel);
    let mut used_origins: Vec<PtrOrigin> = Vec::new();
    let mut record_origin_base = |base: &IrOperand| {
        let orig_opt = match base {
            IrOperand::Param(p) => kernel
                .params
                .get(*p as usize)
                .filter(|param| param.is_global_ptr)
                .map(|_| PtrOrigin::Param(*p)),
            IrOperand::Reg(r) => ptr_origins.get(*r as usize).copied().flatten(),
            _ => None,
        };
        if let Some(orig) = orig_opt {
            if !used_origins.contains(&orig) {
                used_origins.push(orig);
            }
        }
    };
    for inst in &kernel.insts {
        if let IrOp::Load {
            space: AddressSpace::Global | AddressSpace::Generic,
            base,
            ..
        }
        | IrOp::Store {
            space: AddressSpace::Global | AddressSpace::Generic,
            base,
            ..
        }
        | IrOp::Atomic {
            space: AddressSpace::Global | AddressSpace::Generic,
            base,
            ..
        } = &inst.op
        {
            record_origin_base(base);
        }
    }
    for span in &kernel.llvm_spans {
        if let LlvmCustomOp::VecLoad {
            space: AddressSpace::Global | AddressSpace::Generic,
            base,
            ..
        }
        | LlvmCustomOp::VecStore {
            space: AddressSpace::Global | AddressSpace::Generic,
            base,
            ..
        }
        | LlvmCustomOp::VolatileLoad {
            space: AddressSpace::Global | AddressSpace::Generic,
            base,
            ..
        }
        | LlvmCustomOp::VolatileStore {
            space: AddressSpace::Global | AddressSpace::Generic,
            base,
            ..
        }
        | LlvmCustomOp::VolatileVecLoad {
            space: AddressSpace::Global | AddressSpace::Generic,
            base,
            ..
        }
        | LlvmCustomOp::VolatileVecStore {
            space: AddressSpace::Global | AddressSpace::Generic,
            base,
            ..
        } = &span.op
        {
            record_origin_base(base);
        }
    }
    used_origins.sort_unstable();
    let mut base_ptrs: HashMap<PtrOrigin, (String, String)> = HashMap::new();
    let mut hoisted_invariant_md = false;
    for orig in used_origins {
        match orig {
            PtrOrigin::Param(pidx) => {
                if let Some(p) = kernel.params.get(pidx as usize) {
                    let i64_name = format!("%__amda_base_i64_{pidx}");
                    let ptr_name = format!("%arg_{}", p.name);
                    let _ = writeln!(
                        out,
                        "  {i64_name} = ptrtoint ptr addrspace(1) {ptr_name} to i64"
                    );
                    base_ptrs.insert(orig, (i64_name, ptr_name));
                }
            }
            PtrOrigin::ByrefField(pidx, off) => {
                if let Some(p) = kernel.params.get(pidx as usize) {
                    if !p.is_global_ptr && p.size > p.ty.byte_size() && off.saturating_add(8) <= p.size
                    {
                        let field_align = if p.align >= 8 && off.is_multiple_of(8) {
                            8
                        } else if p.align >= 4 && off.is_multiple_of(4) {
                            4
                        } else {
                            1
                        };
                        let gep_name = format!("%__amda_bf_gep_{pidx}_{off}");
                        let ptr_name = format!("%__amda_bf_ptr_{pidx}_{off}");
                        let i64_name = format!("%__amda_bf_i64_{pidx}_{off}");
                        let _ = writeln!(
                            out,
                            "  {gep_name} = getelementptr inbounds i8, ptr addrspace(4) %arg_{}, i32 {off}",
                            p.name
                        );
                        let _ = writeln!(
                            out,
                            "  {ptr_name} = load ptr addrspace(1), ptr addrspace(4) {gep_name}, align {field_align}, !invariant.load !0"
                        );
                        let _ = writeln!(
                            out,
                            "  {i64_name} = ptrtoint ptr addrspace(1) {ptr_name} to i64"
                        );
                        hoisted_invariant_md = true;
                        base_ptrs.insert(orig, (i64_name, ptr_name));
                    }
                }
            }
        }
    }

    let span_by_start: HashMap<u32, &LlvmSpan> =
        kernel.llvm_spans.iter().map(|s| (s.start_pc, s)).collect();
    let mut emitter = LlvmEmitter::new(
        out,
        kernel,
        target,
        companion,
        local_vec_n,
        local_escaped,
        pure_global_generic,
        bf16_abi,
        needs_workgroup_fence_on_barrier,
        reg_spaces,
        ptr_origins,
        base_ptrs,
        func_sigs,
        None,
        0,
    );
    emitter.const_true_preds = detect_const_true_preds(kernel);
    emitter.shfl_down_as_bfly_pcs = detect_shfl_down_reduction_pcs(kernel);
    emitter.spec_block_dim = if is_tc_body { None } else { spec_block_dim };
    emitter.tc_override = is_tc_body;
    let mut pc = 0usize;
    while pc < kernel.insts.len() {
        if let Some(span) = span_by_start.get(&(pc as u32)) {
            emitter.ensure_open_block();
            let pred = kernel.insts.get(pc).and_then(|i| i.pred).filter(|pg| {
                (pc..=span.end_pc as usize)
                    .all(|idx| kernel.insts.get(idx).and_then(|i| i.pred) == Some(*pg))
            });
            if pred.is_some() {
                emitter.flush_all_mma_chains();
                emitter.reset_bb_caches();
            } else {
                emitter.flush_mma_chains_touching_custom(&span.op);
            }
            emitter.emit_predicated(pred, |e| {
                e.current_span_start_pc = Some(span.start_pc);
                e.emit_custom_op(&span.op);
                e.current_span_start_pc = None;
            });
            pc = (span.end_pc as usize) + 1;
        } else if let Some(pg) = kernel.insts[pc].pred {
            if matches!(
                kernel.insts[pc].op,
                IrOp::Label(_) | IrOp::Branch(_) | IrOp::Barrier | IrOp::Return
            ) {
                emitter.current_pc = pc as u32;
                emitter.emit_inst(&kernel.insts[pc]);
                pc += 1;
            } else {
                // Coalesce consecutive non-branch/label/barrier/return instructions sharing `pg`
                // into a single conditional block until `pg.reg` is mutated or a span mismatches.
                let mut end = pc;
                while end < kernel.insts.len() {
                    if let Some(span) = span_by_start.get(&(end as u32)) {
                        let span_end = span.end_pc as usize;
                        let all_same = (end..=span_end)
                            .all(|idx| kernel.insts.get(idx).and_then(|i| i.pred) == Some(pg));
                        if !all_same {
                            break;
                        }
                        let mutates_pred = custom_op_writes_reg(&span.op, pg.reg);
                        end = span_end + 1;
                        if mutates_pred {
                            break;
                        }
                    } else {
                        let inst = &kernel.insts[end];
                        if inst.pred != Some(pg)
                            || matches!(
                                inst.op,
                                IrOp::Label(_) | IrOp::Branch(_) | IrOp::Barrier | IrOp::Return
                            )
                        {
                            break;
                        }
                        let mutates_pred = op_writes_reg(&inst.op, pg.reg);
                        end += 1;
                        if mutates_pred {
                            break;
                        }
                    }
                }
                emitter.ensure_open_block();
                emitter.flush_all_mma_chains();
                emitter.reset_bb_caches();
                emitter.emit_predicated(Some(pg), |e| {
                    let mut idx = pc;
                    while idx < end {
                        if let Some(span) = span_by_start.get(&(idx as u32)) {
                            e.current_span_start_pc = Some(span.start_pc);
                            e.emit_custom_op(&span.op);
                            e.current_span_start_pc = None;
                            idx = (span.end_pc as usize) + 1;
                        } else {
                            e.current_pc = idx as u32;
                            e.emit_op(&kernel.insts[idx].op);
                            idx += 1;
                        }
                    }
                });
                pc = end;
            }
        } else if let Some(cluster_end) =
            find_cdna_mma_cluster_end(kernel, target, &span_by_start, pc)
        {
            emitter.emit_mma_cluster_cdna(pc, cluster_end, &span_by_start);
            pc = cluster_end;
        } else {
            emitter.current_pc = pc as u32;
            emitter.emit_inst(&kernel.insts[pc]);
            pc += 1;
        }
    }
    emitter.flush_all_mma_chains();
    if !emitter.block_terminated {
        let ret = emitter.return_stmt();
        emitter.out.push_str(ret);
    }
    if lds_spill {
        crate::lds_spill::emit_epilogue(emitter.out);
    }

    let used_md = emitter.used_no_fine_grained_md || hoisted_invariant_md;
    let extra_allocas = emitter.extra_entry_allocas;
    let slots = declare_reg_slots(&kernel.reg_types, &out[slots_at..]);
    if extra_allocas.is_empty() {
        out.insert_str(slots_at, &slots);
    } else {
        let mut combined = String::with_capacity(slots.len() + extra_allocas.len());
        combined.push_str(&slots);
        combined.push_str(&extra_allocas);
        out.insert_str(slots_at, &combined);
    }
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);
    used_md
}

fn detect_const_true_preds(kernel: &IrKernel) -> HashSet<u32> {
    let mut write_counts = vec![0u32; kernel.reg_types.len()];
    let mut candidate = vec![false; kernel.reg_types.len()];
    for inst in &kernel.insts {
        if let Some(d) = op_dst(&inst.op) {
            if let Some(c) = write_counts.get_mut(d as usize) {
                *c = c.saturating_add(1);
            }
            if inst.pred.is_none() {
                if let IrOp::Mov {
                    dst,
                    ty: IrType::Pred,
                    src: IrOperand::ImmU64(v),
                } = inst.op
                {
                    if v != 0 && (dst as usize) < candidate.len() {
                        candidate[dst as usize] = true;
                    }
                }
            }
        }
    }
    candidate
        .into_iter()
        .enumerate()
        .filter_map(|(r, is_cand)| (is_cand && write_counts[r] == 1).then_some(r as u32))
        .collect()
}

fn is_associative_warp_reduce_op(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Add | BinOp::Mul | BinOp::Min | BinOp::Max | BinOp::And | BinOp::Or | BinOp::Xor
    )
}

fn detect_shfl_down_reduction_pcs(kernel: &IrKernel) -> HashSet<u32> {
    let mut out = HashSet::new();
    let n = kernel.insts.len();
    if n < 10 || kernel.reg_types.is_empty() {
        return out;
    }
    let span_by_start: HashMap<u32, &LlvmSpan> =
        kernel.llvm_spans.iter().map(|s| (s.start_pc, s)).collect();
    let mut read_pcs: Vec<Vec<usize>> = vec![Vec::new(); kernel.reg_types.len()];
    let mut write_counts: Vec<u32> = vec![0; kernel.reg_types.len()];
    let mut lane_regs: HashSet<u32> = HashSet::new();
    let mut lane_zero_preds: HashMap<u32, bool> = HashMap::new(); // reg -> true if `lane == 0`, false if `lane != 0`
    let mut label_pcs: HashMap<&str, usize> = HashMap::new();

    for (pc, inst) in kernel.insts.iter().enumerate() {
        if let IrOp::Label(lbl) = &inst.op {
            label_pcs.insert(lbl.as_str(), pc);
        }
        if let Some(pg) = inst.pred {
            if let Some(v) = read_pcs.get_mut(pg.reg as usize) {
                v.push(pc);
            }
        }
        let mut record_r = |op: &IrOperand| {
            if let IrOperand::Reg(r) = op {
                if let Some(v) = read_pcs.get_mut(*r as usize) {
                    v.push(pc);
                }
            }
        };
        match &inst.op {
            IrOp::Load { base, .. }
            | IrOp::CvtaToGlobal { src: base, .. }
            | IrOp::CvtaToShared { src: base, .. }
            | IrOp::Mov { src: base, .. }
            | IrOp::Cvt { src: base, .. }
            | IrOp::Neg { src: base, .. }
            | IrOp::Abs { src: base, .. }
            | IrOp::UnaryMath { src: base, .. } => record_r(base),
            IrOp::Store { base, src, .. }
            | IrOp::Bin {
                lhs: base,
                rhs: src,
                ..
            }
            | IrOp::Setp {
                lhs: base,
                rhs: src,
                ..
            }
            | IrOp::WarpShuffle {
                src: base,
                lane_delta: src,
                ..
            } => {
                record_r(base);
                record_r(src);
            }
            IrOp::Selp { a, b, pred, .. } => {
                record_r(a);
                record_r(b);
                if let Some(v) = read_pcs.get_mut(*pred as usize) {
                    v.push(pc);
                }
            }
            IrOp::Mad { a, b, c, .. }
            | IrOp::Prmt { a, b, sel: c, .. }
            | IrOp::Dp4a { a, b, c, .. }
            | IrOp::Bfe {
                src: a,
                pos: b,
                len: c,
                ..
            } => {
                record_r(a);
                record_r(b);
                record_r(c);
            }
            IrOp::Bfi {
                insert,
                base,
                pos,
                len,
                ..
            } => {
                record_r(insert);
                record_r(base);
                record_r(pos);
                record_r(len);
            }
            IrOp::Atomic {
                base, val, cmp, ..
            } => {
                record_r(base);
                record_r(val);
                if let Some(c) = cmp {
                    record_r(c);
                }
            }
            IrOp::WarpVote { pred, .. } => {
                if let Some(v) = read_pcs.get_mut(*pred as usize) {
                    v.push(pc);
                }
            }
            IrOp::MmaSync { a, b, c, .. } => {
                for r in a.iter().chain(b.iter()).chain(c.iter()) {
                    if let Some(v) = read_pcs.get_mut(*r as usize) {
                        v.push(pc);
                    }
                }
            }
            IrOp::CvtFp8x2 { a, b, .. } => {
                record_r(a);
                if let Some(x) = b {
                    record_r(x);
                }
            }
            IrOp::Call { args, .. } => {
                for a in args {
                    record_r(a);
                }
            }
            IrOp::LoadParam { .. }
            | IrOp::Label(_)
            | IrOp::Branch(_)
            | IrOp::Barrier
            | IrOp::MemBar
            | IrOp::Return => {}
        }
        if let Some(d) = op_dst(&inst.op) {
            if let Some(c) = write_counts.get_mut(d as usize) {
                *c = c.saturating_add(1);
            }
        }
        if inst.pred.is_none() {
            match &inst.op {
                IrOp::Mov {
                    dst,
                    src: IrOperand::Special(SpecialReg::TidX | SpecialReg::LaneId),
                    ..
                } => {
                    lane_regs.insert(*dst);
                }
                IrOp::Bin {
                    op: BinOp::And,
                    dst,
                    lhs,
                    rhs: IrOperand::ImmU64(31),
                    ..
                } => {
                    let is_lane = matches!(
                        lhs,
                        IrOperand::Special(SpecialReg::TidX | SpecialReg::LaneId)
                    ) || matches!(lhs, IrOperand::Reg(r) if lane_regs.contains(r));
                    if is_lane {
                        lane_regs.insert(*dst);
                    }
                }
                IrOp::Setp {
                    cmp,
                    dst,
                    lhs,
                    rhs: IrOperand::ImmU64(0),
                    ..
                } if matches!(cmp, CmpOp::Eq | CmpOp::Ne) => {
                    let is_lane = matches!(
                        lhs,
                        IrOperand::Special(SpecialReg::TidX | SpecialReg::LaneId)
                    ) || matches!(lhs, IrOperand::Reg(r) if lane_regs.contains(r));
                    if is_lane {
                        lane_zero_preds.insert(*dst, *cmp == CmpOp::Eq);
                    }
                }
                _ => {}
            }
        }
    }

    // Track single-entry forward-skip lane-0 guard regions `[body_start..body_end)`.
    let mut branch_targets: Vec<usize> = Vec::new();
    for inst in &kernel.insts {
        if let IrOp::Branch(lbl) = &inst.op {
            if let Some(&t) = label_pcs.get(lbl.as_str()) {
                branch_targets.push(t);
            }
        }
    }
    let mut lane0_ranges: Vec<(usize, usize)> = Vec::new();
    for (pc, inst) in kernel.insts.iter().enumerate() {
        let (Some(pg), IrOp::Branch(lbl)) = (inst.pred, &inst.op) else {
            continue;
        };
        let Some(&is_eq_zero) = lane_zero_preds.get(&pg.reg) else {
            continue;
        };
        if write_counts.get(pg.reg as usize).copied() != Some(1) {
            continue;
        }
        let skips_nonzero = is_eq_zero == pg.negated;
        if !skips_nonzero {
            continue;
        }
        let Some(&end_pc) = label_pcs.get(lbl.as_str()) else {
            continue;
        };
        if end_pc > pc + 1 && !branch_targets.iter().any(|&t| t > pc && t < end_pc) {
            lane0_ranges.push((pc + 1, end_pc));
        }
    }

    let is_lane0_consumer = |use_pc: usize| -> bool {
        if let Some(pg) = kernel.insts[use_pc].pred {
            if let Some(&is_eq_zero) = lane_zero_preds.get(&pg.reg) {
                if write_counts.get(pg.reg as usize).copied() == Some(1)
                    && is_eq_zero != pg.negated
                {
                    return true;
                }
            }
        }
        lane0_ranges
            .iter()
            .any(|&(start, end)| use_pc >= start && use_pc < end)
    };

    let follow_single_use_movs = |mut reg: u32, start_pc: usize, limit_pred: Option<IrPredGuard>| -> (u32, usize) {
        let mut cur_pc = start_pc;
        for _ in 0..4 {
            let Some(uses) = read_pcs.get(reg as usize) else {
                break;
            };
            if uses.len() != 1 {
                break;
            }
            let use_pc = uses[0];
            if use_pc <= cur_pc || use_pc >= n {
                break;
            }
            let inst = &kernel.insts[use_pc];
            if inst.pred != limit_pred {
                break;
            }
            let IrOp::Mov {
                dst,
                src: IrOperand::Reg(sr),
                ..
            } = inst.op
            else {
                break;
            };
            if sr != reg {
                break;
            }
            reg = dst;
            cur_pc = use_pc;
        }
        (reg, cur_pc)
    };

    const STAGES: [u64; 5] = [16, 8, 4, 2, 1];
    let mut pc = 0usize;
    while pc < n {
        let IrOp::WarpShuffle {
            dst: shfl0_dst,
            mode: ShuffleMode::Down,
            src: IrOperand::Reg(acc0),
            lane_delta: IrOperand::ImmU64(16),
            width: 32,
        } = kernel.insts[pc].op
        else {
            pc += 1;
            continue;
        };
        let chain_pred = kernel.insts[pc].pred;
        let mut shfl_pcs = [0u32; 5];
        let mut expected_acc = acc0;
        let mut cur_shfl_pc = pc;
        let mut cur_shfl_dst = shfl0_dst;
        let mut reduce_op: Option<BinOp> = None;
        let mut matched = true;

        for (stage_idx, &delta) in STAGES.iter().enumerate() {
            if stage_idx > 0 {
                // Find the next instruction in the straight-line block starting at cur_shfl_pc + 1.
                let mut found = None;
                let mut scan = cur_shfl_pc + 1;
                while scan < n && scan <= cur_shfl_pc + 4 {
                    let si = &kernel.insts[scan];
                    if si.pred != chain_pred
                        || matches!(
                            si.op,
                            IrOp::Label(_)
                                | IrOp::Branch(_)
                                | IrOp::Barrier
                                | IrOp::Return
                                | IrOp::Call { .. }
                        )
                    {
                        break;
                    }
                    if let IrOp::WarpShuffle {
                        dst,
                        mode: ShuffleMode::Down,
                        src: IrOperand::Reg(sr),
                        lane_delta: IrOperand::ImmU64(d),
                        width: 32,
                    } = si.op
                    {
                        if d == delta && sr == expected_acc {
                            found = Some((scan, dst));
                        }
                        break;
                    }
                    scan += 1;
                }
                let Some((sp, sd)) = found else {
                    matched = false;
                    break;
                };
                cur_shfl_pc = sp;
                cur_shfl_dst = sd;
            }
            shfl_pcs[stage_idx] = cur_shfl_pc as u32;

            let (s_reg, s_pc) = follow_single_use_movs(cur_shfl_dst, cur_shfl_pc, chain_pred);
            let Some(s_uses) = read_pcs.get(s_reg as usize) else {
                matched = false;
                break;
            };
            if s_uses.len() != 1 {
                matched = false;
                break;
            }
            let comb_pc = s_uses[0];
            if comb_pc <= s_pc || comb_pc >= n || comb_pc > cur_shfl_pc + 6 {
                matched = false;
                break;
            }
            // Ensure straight-line segment with no control flow or barriers.
            let seg_clean = ((cur_shfl_pc + 1)..comb_pc).all(|k| {
                !matches!(
                    kernel.insts[k].op,
                    IrOp::Label(_)
                        | IrOp::Branch(_)
                        | IrOp::Barrier
                        | IrOp::Return
                        | IrOp::Call { .. }
                )
            });
            if !seg_clean || kernel.insts[comb_pc].pred != chain_pred {
                matched = false;
                break;
            }
            let comb_op = if let Some(sp) = span_by_start.get(&(comb_pc as u32)) {
                match &sp.op {
                    LlvmCustomOp::Floating { op, .. } => op.as_ref(),
                    _ => {
                        matched = false;
                        break;
                    }
                }
            } else {
                &kernel.insts[comb_pc].op
            };
            let IrOp::Bin {
                op: bop,
                dst: next_acc,
                lhs: IrOperand::Reg(lr),
                rhs: IrOperand::Reg(rr),
                ..
            } = *comb_op
            else {
                matched = false;
                break;
            };
            if !is_associative_warp_reduce_op(bop) {
                matched = false;
                break;
            }
            let valid_pair =
                (lr == expected_acc && rr == s_reg) || (rr == expected_acc && lr == s_reg);
            if !valid_pair {
                matched = false;
                break;
            }
            if let Some(prev_op) = reduce_op {
                if prev_op != bop {
                    matched = false;
                    break;
                }
            } else {
                reduce_op = Some(bop);
            }
            if stage_idx < 4 {
                // Intermediate accumulator may only feed the next shfl and combine.
                let acc_uses = &read_pcs[next_acc as usize];
                if acc_uses.len() != 2 || write_counts.get(next_acc as usize).copied() != Some(1) {
                    matched = false;
                    break;
                }
                expected_acc = next_acc;
                cur_shfl_pc = comb_pc;
            } else {
                // Final accumulator must be consumed ONLY by lane-0 broadcast or lane-0 guards.
                let (final_reg, _) = follow_single_use_movs(next_acc, comb_pc, chain_pred);
                let final_uses = &read_pcs[final_reg as usize];
                let ok_bcast = final_uses.len() == 1
                    && matches!(
                        kernel.insts[final_uses[0]].op,
                        IrOp::WarpShuffle {
                            mode: ShuffleMode::Idx,
                            src: IrOperand::Reg(sr),
                            lane_delta: IrOperand::ImmU64(0),
                            width: 32,
                            ..
                        } if sr == final_reg
                    );
                let ok_lane0 =
                    !final_uses.is_empty() && final_uses.iter().all(|&upc| is_lane0_consumer(upc));
                if !(ok_bcast || ok_lane0) {
                    matched = false;
                    break;
                }
                cur_shfl_pc = comb_pc;
            }
        }

        if matched {
            out.extend(shfl_pcs);
            pc = cur_shfl_pc + 1;
        } else {
            pc += 1;
        }
    }
    out
}

/// Emits the `addrspace(5)` allocas for the virtual IR registers accessed in `body` (promoted to
/// SSA by LLVM mem2reg), with a zero init for every slot that could be read before it is written.
///
/// An init in the entry block turns a block-local slot into a multi-block one. mem2reg then scans
/// that block from its start for each slot, which is quadratic in the 180k temporaries of an
/// expanded `mma.sync` kernel and took minutes per PyTorch FlashAttention kernel.
fn declare_reg_slots(reg_types: &[IrType], body: &str) -> String {
    #[derive(Clone, Copy)]
    enum Slot {
        Unused,
        /// Stored in the entry block before any terminator/label, dominating all blocks.
        EntryDefined,
        /// All accesses so far are in this block and the first one is a store.
        Local(usize),
        Init,
    }
    let mut slots = vec![Slot::Unused; reg_types.len()];
    let mut block = 0usize;
    let mut in_entry = true;
    for line in body.lines() {
        if !line.starts_with(' ') && line.ends_with(':') {
            block += 1;
            in_entry = false;
            continue;
        }
        if in_entry
            && (line.starts_with("  br ")
                || line.starts_with("  ret ")
                || line.starts_with("  unreachable"))
        {
            in_entry = false;
            continue;
        }
        let Some((head, tail)) = line.split_once("%reg_slot_") else {
            continue;
        };
        let digits = tail.bytes().take_while(u8::is_ascii_digit).count();
        let Some(slot) = tail[..digits]
            .parse()
            .ok()
            .and_then(|i: usize| slots.get_mut(i))
        else {
            continue;
        };
        *slot = match *slot {
            Slot::Unused if head.starts_with("  store ") => {
                if in_entry {
                    Slot::EntryDefined
                } else {
                    Slot::Local(block)
                }
            }
            Slot::EntryDefined => Slot::EntryDefined,
            Slot::Local(b) if b == block => Slot::Local(b),
            _ => Slot::Init,
        };
    }

    let mut decls = String::new();
    for (idx, (&ty, slot)) in reg_types.iter().zip(slots).enumerate() {
        if matches!(slot, Slot::Unused) {
            continue;
        }
        let align = ty.byte_size().max(1);
        let lt = ty.llvm_ty();
        let name = LlvmEmitter::reg_slot(idx as u32);
        let _ = writeln!(decls, "  {name} = alloca {lt}, align {align}, addrspace(5)");
        if matches!(slot, Slot::Init) {
            let z = zero_literal(ty);
            let _ = writeln!(
                decls,
                "  store {lt} {z}, ptr addrspace(5) {name}, align {align}"
            );
        }
    }
    decls
}

fn kernel_has_pure_global_generic(kernel: &IrKernel, local_escaped: bool) -> bool {
    if local_escaped
        || kernel.shared_bytes != 0
        || !kernel.const_data.is_empty()
        || !kernel.funcs.is_empty()
    {
        return false;
    }
    let non_global = |sp: AddressSpace| matches!(sp, AddressSpace::Shared | AddressSpace::Constant);
    for inst in &kernel.insts {
        match &inst.op {
            IrOp::Load { space, .. }
            | IrOp::Store { space, .. }
            | IrOp::Atomic { space, .. }
                if non_global(*space) =>
            {
                return false;
            }
            IrOp::CvtaToShared { .. } => return false,
            _ => {}
        }
    }
    for span in &kernel.llvm_spans {
        match &span.op {
            LlvmCustomOp::VolatileLoad { space, .. }
            | LlvmCustomOp::VolatileStore { space, .. }
            | LlvmCustomOp::VolatileVecLoad { space, .. }
            | LlvmCustomOp::VolatileVecStore { space, .. }
            | LlvmCustomOp::VecLoad { space, .. }
            | LlvmCustomOp::VecStore { space, .. }
                if non_global(*space) =>
            {
                return false;
            }
            LlvmCustomOp::IsSpaceP { .. } => return false,
            _ => {}
        }
    }
    if kernel.private_bytes > 0 {
        let mut local_tainted = vec![false; kernel.reg_types.len()];
        let is_tainted = |op: &IrOperand, lt: &[bool]| -> bool {
            matches!(op, IrOperand::LocalOffset(_))
                || matches!(op, IrOperand::Reg(r) if lt.get(*r as usize).copied().unwrap_or(false))
        };
        let mark = |dst: u32, lt: &mut [bool], changed: &mut bool| {
            if let Some(slot) = lt.get_mut(dst as usize) {
                if !*slot {
                    *slot = true;
                    *changed = true;
                }
            }
        };
        let mut changed = true;
        while changed {
            changed = false;
            for inst in &kernel.insts {
                match &inst.op {
                    IrOp::CvtaToGlobal { src, .. } if is_tainted(src, &local_tainted) => {
                        return false;
                    }
                    IrOp::Mov { dst, src, .. }
                    | IrOp::Cvt { dst, src, .. }
                    | IrOp::Neg { dst, src, .. }
                    | IrOp::Abs { dst, src, .. }
                    | IrOp::UnaryMath { dst, src, .. } => {
                        if is_tainted(src, &local_tainted) {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::Bin { dst, lhs, rhs, .. } | IrOp::Setp { dst, lhs, rhs, .. } => {
                        if is_tainted(lhs, &local_tainted) || is_tainted(rhs, &local_tainted) {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::Mad { dst, a, b, c, .. } => {
                        if is_tainted(a, &local_tainted)
                            || is_tainted(b, &local_tainted)
                            || is_tainted(c, &local_tainted)
                        {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::Selp { dst, a, b, .. } => {
                        if is_tainted(a, &local_tainted) || is_tainted(b, &local_tainted) {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::Bfe {
                        dst, src, pos, len, ..
                    } => {
                        if is_tainted(src, &local_tainted)
                            || is_tainted(pos, &local_tainted)
                            || is_tainted(len, &local_tainted)
                        {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::Bfi {
                        dst,
                        insert,
                        base,
                        pos,
                        len,
                    } => {
                        if is_tainted(insert, &local_tainted)
                            || is_tainted(base, &local_tainted)
                            || is_tainted(pos, &local_tainted)
                            || is_tainted(len, &local_tainted)
                        {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::Prmt { dst, a, b, sel } => {
                        if is_tainted(a, &local_tainted)
                            || is_tainted(b, &local_tainted)
                            || is_tainted(sel, &local_tainted)
                        {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::Dp4a { dst, a, b, c, .. } => {
                        if is_tainted(a, &local_tainted)
                            || is_tainted(b, &local_tainted)
                            || is_tainted(c, &local_tainted)
                        {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::WarpShuffle {
                        dst,
                        src,
                        lane_delta,
                        ..
                    } => {
                        if is_tainted(src, &local_tainted)
                            || is_tainted(lane_delta, &local_tainted)
                        {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::CvtFp8x2 { dst, a, b, .. } => {
                        if is_tainted(a, &local_tainted)
                            || b.as_ref().is_some_and(|op| is_tainted(op, &local_tainted))
                        {
                            mark(*dst, &mut local_tainted, &mut changed);
                        }
                    }
                    IrOp::Load { space, base, .. }
                        if *space != AddressSpace::Private && is_tainted(base, &local_tainted) =>
                    {
                        return false;
                    }
                    IrOp::Store {
                        space, base, src, ..
                    } if is_tainted(src, &local_tainted)
                        || (*space != AddressSpace::Private && is_tainted(base, &local_tainted)) =>
                    {
                        return false;
                    }
                    IrOp::Atomic {
                        space,
                        base,
                        val,
                        cmp,
                        ..
                    } if is_tainted(val, &local_tainted)
                        || cmp.as_ref().is_some_and(|op| is_tainted(op, &local_tainted))
                        || (*space != AddressSpace::Private && is_tainted(base, &local_tainted)) =>
                    {
                        return false;
                    }
                    IrOp::Call { args, .. }
                        if args.iter().any(|op| is_tainted(op, &local_tainted)) =>
                    {
                        return false;
                    }
                    _ => {}
                }
            }
        }
        for span in &kernel.llvm_spans {
            match &span.op {
                LlvmCustomOp::VolatileLoad { space, base, .. }
                | LlvmCustomOp::VolatileVecLoad { space, base, .. }
                | LlvmCustomOp::VecLoad { space, base, .. }
                    if *space != AddressSpace::Private && is_tainted(base, &local_tainted) =>
                {
                    return false;
                }
                LlvmCustomOp::VolatileStore {
                    space, base, src, ..
                } if is_tainted(src, &local_tainted)
                    || (*space != AddressSpace::Private && is_tainted(base, &local_tainted)) =>
                {
                    return false;
                }
                LlvmCustomOp::VolatileVecStore {
                    space, base, srcs, ..
                }
                | LlvmCustomOp::VecStore {
                    space, base, srcs, ..
                } if srcs.iter().any(|op| is_tainted(op, &local_tainted))
                    || (*space != AddressSpace::Private && is_tainted(base, &local_tainted)) =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }
    true
}

fn kernel_needs_workgroup_fence_on_barrier(kernel: &IrKernel) -> bool {
    let n = kernel.insts.len();
    let mut is_gstore = vec![false; n];
    let mut is_gload = vec![false; n];
    let mut is_barrier = vec![false; n];
    let mut any_store = false;
    let mut any_load = false;
    let mut any_barrier = false;

    for (pc, inst) in kernel.insts.iter().enumerate() {
        match &inst.op {
            IrOp::Store {
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            } => {
                is_gstore[pc] = true;
                any_store = true;
            }
            IrOp::Load {
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            } => {
                is_gload[pc] = true;
                any_load = true;
            }
            IrOp::Atomic {
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            } => return true,
            IrOp::MemBar => {
                let scope = kernel
                    .atomic_modes
                    .binary_search_by_key(&(pc as u32), |&(p, _)| p)
                    .ok()
                    .map(|idx| kernel.atomic_modes[idx].1 & 0x3);
                if scope != Some(ATOMIC_SCOPE_SINGLETHREAD) {
                    return true;
                }
            }
            IrOp::Barrier => {
                is_barrier[pc] = true;
                any_barrier = true;
            }
            IrOp::Call { .. } if !kernel.funcs.is_empty() => return true,
            _ => {}
        }
    }
    for span in &kernel.llvm_spans {
        if matches!(
            &span.op,
            LlvmCustomOp::VolatileStore {
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            } | LlvmCustomOp::VolatileVecStore {
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            } | LlvmCustomOp::VolatileLoad {
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            } | LlvmCustomOp::VolatileVecLoad {
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            }
        ) {
            return true;
        }
    }
    if !(any_barrier && any_store && any_load) {
        return false;
    }

    // Check CFG reachability for any path: global_store ->* barrier ->* global_load.
    // Kernels whose only global store is in the post-loop epilogue (e.g. FlashAttention-2's `O`)
    // never satisfy this and only need a singlethread compiler fence around `s_barrier`.
    let mut label_pc: HashMap<&str, usize> = HashMap::new();
    for (pc, inst) in kernel.insts.iter().enumerate() {
        if let IrOp::Label(lbl) = &inst.op {
            label_pc.insert(lbl.as_str(), pc);
        }
    }
    let push_succs = |pc: usize, work: &mut Vec<usize>, seen: &mut [bool]| {
        let inst = &kernel.insts[pc];
        match &inst.op {
            IrOp::Return if inst.pred.is_none() => {}
            IrOp::Branch(lbl) => {
                if let Some(&tpc) = label_pc.get(lbl.as_str()) {
                    if !seen[tpc] {
                        seen[tpc] = true;
                        work.push(tpc);
                    }
                }
                if inst.pred.is_some() && pc + 1 < n && !seen[pc + 1] {
                    seen[pc + 1] = true;
                    work.push(pc + 1);
                }
            }
            _ => {
                if pc + 1 < n && !seen[pc + 1] {
                    seen[pc + 1] = true;
                    work.push(pc + 1);
                }
            }
        }
    };

    let mut after_store = vec![false; n];
    let mut work = Vec::new();
    for (pc, &s) in is_gstore.iter().enumerate() {
        if s && !after_store[pc] {
            after_store[pc] = true;
            work.push(pc);
        }
    }
    while let Some(pc) = work.pop() {
        push_succs(pc, &mut work, &mut after_store);
    }

    let mut after_bar = vec![false; n];
    for (pc, &b) in is_barrier.iter().enumerate() {
        if b && after_store[pc] && !after_bar[pc] {
            after_bar[pc] = true;
            work.push(pc);
        }
    }
    if work.is_empty() {
        return false;
    }
    while let Some(pc) = work.pop() {
        if is_gload[pc] {
            return true;
        }
        push_succs(pc, &mut work, &mut after_bar);
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PtrOrigin {
    Param(u32),
    ByrefField(u32, u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegAddrSpace {
    Unknown,
    Global,
    Shared,
    Private,
    Constant,
    Mixed,
}

impl RegAddrSpace {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, x) | (x, Self::Unknown) => x,
            (a, b) if a == b => a,
            _ => Self::Mixed,
        }
    }
}

/// Per-register address-space lattice proving which `AddressSpace::Generic` bases hold
/// global VRAM addresses even in kernels that also touch `.shared` or `.const`.
fn detect_reg_addr_spaces(
    kernel: &IrKernel,
    local_escaped: bool,
    pure_global_generic: bool,
) -> Vec<RegAddrSpace> {
    let n_regs = kernel.reg_types.len();
    let mut state = vec![RegAddrSpace::Unknown; n_regs];
    let op_space = |op: &IrOperand, st: &[RegAddrSpace]| -> RegAddrSpace {
        match op {
            IrOperand::Param(p) => kernel.params.get(*p as usize).map_or(
                RegAddrSpace::Unknown,
                |pm| {
                    if pm.is_global_ptr {
                        RegAddrSpace::Global
                    } else if pm.size > pm.ty.byte_size() {
                        RegAddrSpace::Constant
                    } else {
                        RegAddrSpace::Unknown
                    }
                },
            ),
            IrOperand::GlobalSymbol(_) => RegAddrSpace::Global,
            IrOperand::SharedOffset(_) => RegAddrSpace::Shared,
            IrOperand::LocalOffset(_) => RegAddrSpace::Private,
            IrOperand::Reg(r) => st.get(*r as usize).copied().unwrap_or(RegAddrSpace::Unknown),
            _ => RegAddrSpace::Unknown,
        }
    };

    for _ in 0..8 {
        let mut changed = false;
        let mut update = |dst: u32, next: RegAddrSpace, st: &mut [RegAddrSpace]| {
            if let Some(slot) = st.get_mut(dst as usize) {
                let merged = slot.join(next);
                if merged != *slot {
                    *slot = merged;
                    changed = true;
                }
            }
        };
        for inst in &kernel.insts {
            match &inst.op {
                IrOp::LoadParam {
                    dst,
                    param_idx,
                    offset,
                    ty,
                } => {
                    let next = match kernel.params.get(*param_idx as usize) {
                        Some(p) if *offset == 0 && p.is_global_ptr => RegAddrSpace::Global,
                        Some(p)
                            if !p.is_global_ptr
                                && p.size > p.ty.byte_size()
                                && ty.byte_size() == 8
                                && offset.saturating_add(8) <= p.size =>
                        {
                            RegAddrSpace::Global
                        }
                        _ => RegAddrSpace::Unknown,
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::CvtaToGlobal { dst, .. } => update(*dst, RegAddrSpace::Global, &mut state),
                IrOp::CvtaToShared { dst, .. } => update(*dst, RegAddrSpace::Shared, &mut state),
                IrOp::Mov { dst, src, .. } => update(*dst, op_space(src, &state), &mut state),
                IrOp::Cvt {
                    dst, src_ty, src, ..
                } => {
                    let next = if src_ty.byte_size() < 8 {
                        RegAddrSpace::Unknown
                    } else {
                        op_space(src, &state)
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Bin {
                    op: BinOp::Add,
                    dst,
                    rhs: IrOperand::ImmU64(LOCAL_TAG),
                    ..
                } => {
                    let _ = local_escaped;
                    update(*dst, RegAddrSpace::Private, &mut state);
                }
                IrOp::Bin {
                    op: BinOp::Add,
                    dst,
                    ty: IrType::U64 | IrType::I64,
                    lhs,
                    rhs,
                } => {
                    let ls = op_space(lhs, &state);
                    let rs = op_space(rhs, &state);
                    let next = match (ls, rs) {
                        (RegAddrSpace::Unknown, x) | (x, RegAddrSpace::Unknown) => x,
                        _ => RegAddrSpace::Mixed,
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Bin {
                    op: BinOp::Sub,
                    dst,
                    ty: IrType::U64 | IrType::I64,
                    lhs,
                    rhs,
                } => {
                    let ls = op_space(lhs, &state);
                    let rs = op_space(rhs, &state);
                    let next = match (ls, rs) {
                        (x, RegAddrSpace::Unknown) => x,
                        _ => RegAddrSpace::Mixed,
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Bin { dst, lhs, rhs, .. } => {
                    let next = if op_space(lhs, &state) == RegAddrSpace::Unknown
                        && op_space(rhs, &state) == RegAddrSpace::Unknown
                    {
                        RegAddrSpace::Unknown
                    } else {
                        RegAddrSpace::Mixed
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Mad { dst, a, b, c, .. } => {
                    let next = if op_space(a, &state) == RegAddrSpace::Unknown
                        && op_space(b, &state) == RegAddrSpace::Unknown
                        && op_space(c, &state) == RegAddrSpace::Unknown
                    {
                        RegAddrSpace::Unknown
                    } else {
                        RegAddrSpace::Mixed
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Selp { dst, a, b, .. } => {
                    let next = op_space(a, &state).join(op_space(b, &state));
                    update(*dst, next, &mut state);
                }
                IrOp::Load { dst, ty, .. } => {
                    let next = if ty.byte_size() < 8 {
                        RegAddrSpace::Unknown
                    } else if pure_global_generic {
                        RegAddrSpace::Global
                    } else {
                        RegAddrSpace::Mixed
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Neg { dst, .. }
                | IrOp::Abs { dst, .. }
                | IrOp::Setp { dst, .. }
                | IrOp::UnaryMath { dst, .. }
                | IrOp::Bfe { dst, .. }
                | IrOp::Bfi { dst, .. }
                | IrOp::Prmt { dst, .. }
                | IrOp::Dp4a { dst, .. }
                | IrOp::WarpShuffle { dst, .. }
                | IrOp::WarpVote { dst, .. }
                | IrOp::CvtFp8x2 { dst, .. } => {
                    update(*dst, RegAddrSpace::Unknown, &mut state);
                }
                IrOp::Atomic { dst: Some(d), .. } => {
                    update(*d, RegAddrSpace::Mixed, &mut state);
                }
                IrOp::MmaSync { dsts, .. } => {
                    for &d in dsts {
                        update(d, RegAddrSpace::Mixed, &mut state);
                    }
                }
                IrOp::Call { dsts, .. } => {
                    for &d in dsts {
                        update(d, RegAddrSpace::Mixed, &mut state);
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
    state
}

fn detect_single_param_global_origins(kernel: &IrKernel) -> Vec<Option<PtrOrigin>> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Origin {
        Unknown,
        Known(PtrOrigin),
        Mixed,
    }
    impl Origin {
        fn join(self, other: Self) -> Self {
            match (self, other) {
                (Self::Unknown, x) | (x, Self::Unknown) => x,
                (Self::Known(a), Self::Known(b)) if a == b => Self::Known(a),
                _ => Self::Mixed,
            }
        }
    }

    let n_regs = kernel.reg_types.len();
    let mut state = vec![Origin::Unknown; n_regs];
    let op_origin = |op: &IrOperand, st: &[Origin]| -> Origin {
        match op {
            IrOperand::Param(p) => kernel
                .params
                .get(*p as usize)
                .filter(|param| param.is_global_ptr)
                .map(|_| Origin::Known(PtrOrigin::Param(*p)))
                .unwrap_or(Origin::Unknown),
            IrOperand::Reg(r) => st.get(*r as usize).copied().unwrap_or(Origin::Unknown),
            _ => Origin::Unknown,
        }
    };

    for _ in 0..8 {
        let mut changed = false;
        let mut update = |dst: u32, next: Origin, st: &mut [Origin]| {
            if let Some(slot) = st.get_mut(dst as usize) {
                let merged = slot.join(next);
                if merged != *slot {
                    *slot = merged;
                    changed = true;
                }
            }
        };
        for inst in &kernel.insts {
            match &inst.op {
                IrOp::LoadParam {
                    dst,
                    param_idx,
                    offset,
                    ty,
                } => {
                    let next = match kernel.params.get(*param_idx as usize) {
                        Some(p) if *offset == 0 && p.is_global_ptr => {
                            Origin::Known(PtrOrigin::Param(*param_idx))
                        }
                        Some(p)
                            if !p.is_global_ptr
                                && p.size > p.ty.byte_size()
                                && ty.byte_size() == 8
                                && offset.saturating_add(8) <= p.size =>
                        {
                            Origin::Known(PtrOrigin::ByrefField(*param_idx, *offset))
                        }
                        _ => Origin::Unknown,
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Mov { dst, src, .. } | IrOp::CvtaToGlobal { dst, src } => {
                    let next = op_origin(src, &state);
                    update(*dst, next, &mut state);
                }
                IrOp::Cvt {
                    dst, src_ty, src, ..
                } => {
                    let next = if src_ty.byte_size() < 8 {
                        Origin::Unknown
                    } else {
                        op_origin(src, &state)
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Bin {
                    op: BinOp::Add,
                    dst,
                    ty: IrType::U64 | IrType::I64,
                    lhs,
                    rhs,
                } => {
                    let lo = op_origin(lhs, &state);
                    let ro = op_origin(rhs, &state);
                    let next = match (lo, ro) {
                        (Origin::Known(p), Origin::Unknown)
                        | (Origin::Unknown, Origin::Known(p)) => Origin::Known(p),
                        (Origin::Unknown, Origin::Unknown) => Origin::Unknown,
                        _ => Origin::Mixed,
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Bin {
                    op: BinOp::Sub,
                    dst,
                    ty: IrType::U64 | IrType::I64,
                    lhs,
                    rhs,
                } => {
                    let lo = op_origin(lhs, &state);
                    let ro = op_origin(rhs, &state);
                    let next = match (lo, ro) {
                        (Origin::Known(p), Origin::Unknown) => Origin::Known(p),
                        (Origin::Unknown, Origin::Unknown) => Origin::Unknown,
                        _ => Origin::Mixed,
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Bin { dst, lhs, rhs, .. } => {
                    let next = if op_origin(lhs, &state) == Origin::Unknown
                        && op_origin(rhs, &state) == Origin::Unknown
                    {
                        Origin::Unknown
                    } else {
                        Origin::Mixed
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Mad { dst, a, b, c, .. } => {
                    let next = if op_origin(a, &state) == Origin::Unknown
                        && op_origin(b, &state) == Origin::Unknown
                        && op_origin(c, &state) == Origin::Unknown
                    {
                        Origin::Unknown
                    } else {
                        Origin::Mixed
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::Selp { dst, a, b, .. } => {
                    let next = op_origin(a, &state).join(op_origin(b, &state));
                    update(*dst, next, &mut state);
                }
                IrOp::Load { dst, ty, .. } => {
                    let next = if ty.byte_size() < 8 {
                        Origin::Unknown
                    } else {
                        Origin::Mixed
                    };
                    update(*dst, next, &mut state);
                }
                IrOp::CvtaToShared { dst, .. } => {
                    update(*dst, Origin::Mixed, &mut state);
                }
                IrOp::Neg { dst, .. }
                | IrOp::Abs { dst, .. }
                | IrOp::Setp { dst, .. }
                | IrOp::UnaryMath { dst, .. }
                | IrOp::Bfe { dst, .. }
                | IrOp::Bfi { dst, .. }
                | IrOp::Prmt { dst, .. }
                | IrOp::Dp4a { dst, .. }
                | IrOp::WarpShuffle { dst, .. }
                | IrOp::WarpVote { dst, .. }
                | IrOp::CvtFp8x2 { dst, .. } => {
                    update(*dst, Origin::Unknown, &mut state);
                }
                IrOp::Atomic { dst: Some(d), .. } => {
                    update(*d, Origin::Mixed, &mut state);
                }
                IrOp::MmaSync { dsts, .. } => {
                    for &d in dsts {
                        update(d, Origin::Mixed, &mut state);
                    }
                }
                IrOp::Call { dsts, .. } => {
                    for &d in dsts {
                        update(d, Origin::Mixed, &mut state);
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }

    state
        .into_iter()
        .map(|o| match o {
            Origin::Known(p) => Some(p),
            Origin::Unknown | Origin::Mixed => None,
        })
        .collect()
}

/// Post-lowering pass that merges 2 or 4 strictly consecutive contiguous scalar `Load` / `Store`
/// instructions into `LlvmCustomOp::VecLoad` / `VecStore` spans without mutating `insts`
/// (preserving Tier 0 and `ggml_fingerprint` instruction streams verbatim).
#[allow(clippy::too_many_arguments)]
fn coalesce_adjacent_vec_spans(
    insts: &[IrInst],
    params: &[IrParam],
    reg_types: &[IrType],
    llvm_spans: &mut Vec<LlvmSpan>,
    nc_load_pcs: &[u32],
    private_bytes: u32,
    shared_bytes: u32,
    has_const_data: bool,
    has_funcs: bool,
    local_escaped: bool,
) {
    if insts.len() < 2 {
        return;
    }
    let has_large_byref = params.iter().any(|p| !p.is_global_ptr && p.size >= 256);
    let mut covered = vec![false; insts.len()];
    for sp in llvm_spans.iter() {
        let end = (sp.end_pc as usize + 1).min(insts.len());
        for slot in &mut covered[(sp.start_pc as usize).min(insts.len())..end] {
            *slot = true;
        }
    }

    // Build a temporary IrKernel view for address-space resolution on Generic bases.
    let synth_spaces = if has_large_byref {
        let pure_glob = !local_escaped
            && shared_bytes == 0
            && !has_const_data
            && !has_funcs
            && private_bytes == 0;
        let tmp_k = IrKernel {
            name: String::new(),
            params: params.to_vec(),
            reg_types: reg_types.to_vec(),
            shared_bytes,
            private_bytes,
            wave_mode: WaveMode::NativeWave64,
            insts: insts.to_vec(),
            metadata: KernelMetadata {
                name: String::new(),
                symbol: String::new(),
                kernarg_segment_size: 0,
                group_segment_fixed_size: 0,
                private_segment_fixed_size: 0,
                wavefront_size: 64,
                max_flat_workgroup_size: 1024,
                args: Vec::new(),
            },
            const_data: Vec::new(),
            global_vars: Vec::new(),
            funcs: Vec::new(),
            llvm_spans: Vec::new(),
            vec4_global_pcs: Vec::new(),
            atomic_modes: Vec::new(),
            nc_load_pcs: Vec::new(),
            signature: Default::default(),
        };
        Some(detect_reg_addr_spaces(&tmp_k, local_escaped, pure_glob))
    } else {
        None
    };

    let base_ok_for_space = |space: AddressSpace, base: &IrOperand| -> bool {
        if !matches!(
            space,
            AddressSpace::Global | AddressSpace::Shared | AddressSpace::Generic
        ) {
            return false;
        }
        if !matches!(base, IrOperand::Reg(_) | IrOperand::Param(_)) {
            return false;
        }
        if space == AddressSpace::Generic && has_large_byref {
            match (base, &synth_spaces) {
                (IrOperand::Param(p), _) => params.get(*p as usize).is_some_and(|pm| pm.is_global_ptr),
                (IrOperand::Reg(r), Some(sp)) => {
                    sp.get(*r as usize).copied() == Some(RegAddrSpace::Global)
                }
                _ => false,
            }
        } else {
            true
        }
    };

    let mut added = Vec::new();
    let mut pc = 0usize;
    while pc + 1 < insts.len() {
        if covered[pc] {
            pc += 1;
            continue;
        }
        let mut matched_len = 0usize;
        for k in [4usize, 2usize] {
            if pc + k > insts.len() || covered[pc..pc + k].iter().any(|&c| c) {
                continue;
            }
            match &insts[pc].op {
                IrOp::Load {
                    dst: d0,
                    ty,
                    space,
                    base,
                    offset: off0,
                } => {
                    let elem_bytes = ty.byte_size();
                    if *ty == IrType::Pred
                        || elem_bytes == 0
                        || elem_bytes.saturating_mul(k as u32) > 16
                        || !base_ok_for_space(*space, base)
                    {
                        continue;
                    }
                    let pred = insts[pc].pred;
                    let base_reg = match base {
                        IrOperand::Reg(r) => Some(*r),
                        _ => None,
                    };
                    let nc0 = nc_load_pcs.binary_search(&(pc as u32)).is_ok();
                    let mut dsts = vec![*d0];
                    let mut ok = base_reg != Some(*d0);
                    for i in 1..k {
                        if !ok {
                            break;
                        }
                        let cur = &insts[pc + i];
                        if cur.pred != pred {
                            ok = false;
                            break;
                        }
                        let IrOp::Load {
                            dst: di,
                            ty: ti,
                            space: si,
                            base: bi,
                            offset: oi,
                        } = &cur.op
                        else {
                            ok = false;
                            break;
                        };
                        let expected_off = off0.checked_add((i as i64) * i64::from(elem_bytes));
                        let nci = nc_load_pcs.binary_search(&((pc + i) as u32)).is_ok();
                        if *ti != *ty
                            || *si != *space
                            || bi != base
                            || Some(*oi) != expected_off
                            || nci != nc0
                            || base_reg == Some(*di)
                            || dsts.contains(di)
                        {
                            ok = false;
                            break;
                        }
                        dsts.push(*di);
                    }
                    if ok {
                        added.push(LlvmSpan {
                            start_pc: pc as u32,
                            end_pc: (pc + k - 1) as u32,
                            op: LlvmCustomOp::VecLoad {
                                dsts,
                                ty: *ty,
                                space: *space,
                                base: base.clone(),
                                offset: *off0,
                            },
                        });
                        matched_len = k;
                        break;
                    }
                }
                IrOp::Store {
                    ty,
                    space,
                    base,
                    offset: off0,
                    src: s0,
                } => {
                    let elem_bytes = ty.byte_size();
                    if *ty == IrType::Pred
                        || elem_bytes == 0
                        || elem_bytes.saturating_mul(k as u32) > 16
                        || !base_ok_for_space(*space, base)
                    {
                        continue;
                    }
                    let pred = insts[pc].pred;
                    let mut srcs = vec![s0.clone()];
                    let mut ok = true;
                    for i in 1..k {
                        let cur = &insts[pc + i];
                        if cur.pred != pred {
                            ok = false;
                            break;
                        }
                        let IrOp::Store {
                            ty: ti,
                            space: si,
                            base: bi,
                            offset: oi,
                            src: si_val,
                        } = &cur.op
                        else {
                            ok = false;
                            break;
                        };
                        let expected_off = off0.checked_add((i as i64) * i64::from(elem_bytes));
                        if *ti != *ty || *si != *space || bi != base || Some(*oi) != expected_off {
                            ok = false;
                            break;
                        }
                        srcs.push(si_val.clone());
                    }
                    if ok {
                        added.push(LlvmSpan {
                            start_pc: pc as u32,
                            end_pc: (pc + k - 1) as u32,
                            op: LlvmCustomOp::VecStore {
                                ty: *ty,
                                space: *space,
                                base: base.clone(),
                                offset: *off0,
                                srcs,
                            },
                        });
                        matched_len = k;
                        break;
                    }
                }
                _ => {}
            }
        }
        if matched_len > 0 {
            pc += matched_len;
        } else {
            pc += 1;
        }
    }

    if !added.is_empty() {
        llvm_spans.extend(added);
        llvm_spans.sort_by_key(|s| s.start_pc);
    }
}

/// The register written by `op`, except for the four outputs of `MmaSync`.
fn op_dst(op: &IrOp) -> Option<u32> {
    match op {
        IrOp::Load { dst, .. }
        | IrOp::LoadParam { dst, .. }
        | IrOp::CvtaToGlobal { dst, .. }
        | IrOp::CvtaToShared { dst, .. }
        | IrOp::Mov { dst, .. }
        | IrOp::Cvt { dst, .. }
        | IrOp::Neg { dst, .. }
        | IrOp::Abs { dst, .. }
        | IrOp::Bin { dst, .. }
        | IrOp::Mad { dst, .. }
        | IrOp::Setp { dst, .. }
        | IrOp::Selp { dst, .. }
        | IrOp::UnaryMath { dst, .. }
        | IrOp::Bfe { dst, .. }
        | IrOp::Bfi { dst, .. }
        | IrOp::Prmt { dst, .. }
        | IrOp::Dp4a { dst, .. }
        | IrOp::WarpShuffle { dst, .. }
        | IrOp::WarpVote { dst, .. }
        | IrOp::CvtFp8x2 { dst, .. } => Some(*dst),
        IrOp::Atomic { dst, .. } => *dst,
        IrOp::MmaSync { .. }
        | IrOp::Call { .. }
        | IrOp::Store { .. }
        | IrOp::Label(_)
        | IrOp::Branch(_)
        | IrOp::Barrier
        | IrOp::MemBar
        | IrOp::Return => None,
    }
}

fn op_writes_reg(op: &IrOp, reg: u32) -> bool {
    match op {
        IrOp::MmaSync { dsts, .. } => dsts.contains(&reg),
        IrOp::Call { dsts, .. } => dsts.contains(&reg),
        _ => op_dst(op) == Some(reg),
    }
}

fn find_cdna_mma_cluster_end(
    kernel: &IrKernel,
    target: IsaTarget,
    span_by_start: &HashMap<u32, &LlvmSpan>,
    start_pc: usize,
) -> Option<usize> {
    if target.native_wave_size() != 64 || crate::lds_spill::is_lds_spill_kernel(kernel) {
        return None;
    }
    let start_inst = kernel.insts.get(start_pc)?;
    if start_inst.pred.is_some() || span_by_start.contains_key(&(start_pc as u32)) {
        return None;
    }
    let IrOp::MmaSync { kind: k0, .. } = start_inst.op else {
        return None;
    };
    if k0.is_fp8() && !matches!(target, IsaTarget::Gfx942 | IsaTarget::Gfx950) {
        return None;
    }
    let mut pc = start_pc;
    let mut hw_mma_count = 0usize;
    let mut last_hw_mma_pc = start_pc;
    while pc < kernel.insts.len() {
        let inst = &kernel.insts[pc];
        if inst.pred.is_some() || span_by_start.contains_key(&(pc as u32)) {
            break;
        }
        if matches!(
            inst.op,
            IrOp::Label(_)
                | IrOp::Branch(_)
                | IrOp::Barrier
                | IrOp::MemBar
                | IrOp::Return
                | IrOp::Call { .. }
        ) {
            break;
        }
        if kernel.private_bytes > 0
            && matches!(
                inst.op,
                IrOp::Load {
                    space: AddressSpace::Generic,
                    ..
                } | IrOp::Store {
                    space: AddressSpace::Generic,
                    ..
                } | IrOp::Atomic {
                    space: AddressSpace::Generic,
                    ..
                }
            )
        {
            break;
        }
        if let IrOp::MmaSync { kind, .. } = inst.op {
            if !kind.is_fp8() || matches!(target, IsaTarget::Gfx942 | IsaTarget::Gfx950) {
                hw_mma_count += 1;
                last_hw_mma_pc = pc;
            }
        }
        pc += 1;
    }
    (hw_mma_count >= 2).then_some(last_hw_mma_pc + 1)
}

fn add_operand_read(reads: &mut [u32], op: &IrOperand) {
    if let IrOperand::Reg(r) = op {
        if let Some(slot) = reads.get_mut(*r as usize) {
            *slot = slot.saturating_add(1);
        }
    }
}

fn add_reg_read(reads: &mut [u32], r: u32, amount: u32) {
    if let Some(slot) = reads.get_mut(r as usize) {
        *slot = slot.saturating_add(amount);
    }
}

fn add_op_reads(reads: &mut [u32], op: &IrOp) {
    match op {
        IrOp::LoadParam { .. }
        | IrOp::Label(_)
        | IrOp::Branch(_)
        | IrOp::Barrier
        | IrOp::MemBar
        | IrOp::Return => {}
        IrOp::Load { base, .. } => add_operand_read(reads, base),
        IrOp::Store { base, src, .. } => {
            add_operand_read(reads, base);
            add_operand_read(reads, src);
        }
        IrOp::CvtaToGlobal { src, .. }
        | IrOp::CvtaToShared { src, .. }
        | IrOp::Mov { src, .. }
        | IrOp::Cvt { src, .. }
        | IrOp::Neg { src, .. }
        | IrOp::Abs { src, .. }
        | IrOp::UnaryMath { src, .. } => add_operand_read(reads, src),
        IrOp::Bin { lhs, rhs, .. } | IrOp::Setp { lhs, rhs, .. } => {
            add_operand_read(reads, lhs);
            add_operand_read(reads, rhs);
        }
        IrOp::Mad { a, b, c, .. } => {
            add_operand_read(reads, a);
            add_operand_read(reads, b);
            add_operand_read(reads, c);
        }
        IrOp::Selp { a, b, pred, .. } => {
            add_reg_read(reads, *pred, 1);
            add_operand_read(reads, a);
            add_operand_read(reads, b);
        }
        IrOp::Bfe { src, pos, len, .. } => {
            add_operand_read(reads, src);
            add_operand_read(reads, pos);
            add_operand_read(reads, len);
        }
        IrOp::Bfi {
            insert,
            base,
            pos,
            len,
            ..
        } => {
            add_operand_read(reads, insert);
            add_operand_read(reads, base);
            add_operand_read(reads, pos);
            add_operand_read(reads, len);
        }
        IrOp::Prmt { a, b, sel, .. } => {
            add_operand_read(reads, a);
            add_operand_read(reads, b);
            add_operand_read(reads, sel);
        }
        IrOp::Dp4a { a, b, c, .. } => {
            add_operand_read(reads, a);
            add_operand_read(reads, b);
            add_operand_read(reads, c);
        }
        IrOp::Atomic { base, val, cmp, .. } => {
            add_operand_read(reads, base);
            add_operand_read(reads, val);
            if let Some(c) = cmp {
                add_operand_read(reads, c);
            }
        }
        IrOp::WarpShuffle {
            src, lane_delta, ..
        } => {
            add_operand_read(reads, src);
            add_operand_read(reads, lane_delta);
        }
        IrOp::WarpVote { pred, .. } => add_reg_read(reads, *pred, 1),
        IrOp::MmaSync { a, b, c, .. } => {
            for &r in a.iter().chain(b.iter()).chain(c.iter()) {
                add_reg_read(reads, r, 1);
            }
        }
        IrOp::CvtFp8x2 { a, b, .. } => {
            add_operand_read(reads, a);
            if let Some(x) = b {
                add_operand_read(reads, x);
            }
        }
        IrOp::Call { args, .. } => {
            for x in args {
                add_operand_read(reads, x);
            }
        }
    }
}

fn count_reg_reads_in_kernel(
    kernel: &IrKernel,
    span_by_start: &HashMap<u32, &LlvmSpan>,
) -> Vec<u32> {
    let mut reads = vec![0u32; kernel.reg_types.len()];
    let mut pc = 0usize;
    while pc < kernel.insts.len() {
        if let Some(span) = span_by_start.get(&(pc as u32)) {
            let span_end = span.end_pc as usize;
            for idx in pc..=span_end {
                if let Some(pg) = kernel.insts.get(idx).and_then(|i| i.pred) {
                    add_reg_read(&mut reads, pg.reg, 2);
                }
            }
            match &span.op {
                LlvmCustomOp::Floating { op, .. } => {
                    add_op_reads(&mut reads, op);
                    if let Some(d) = op_dst(op) {
                        add_reg_read(&mut reads, d, 2);
                    }
                }
                LlvmCustomOp::Clz { dst, src, .. }
                | LlvmCustomOp::Popc { dst, src, .. }
                | LlvmCustomOp::Brev { dst, src, .. }
                | LlvmCustomOp::CvtRound { dst, src, .. } => {
                    add_reg_read(&mut reads, *dst, 2);
                    if let IrOperand::Reg(r) = src {
                        add_reg_read(&mut reads, *r, 2);
                    }
                }
                LlvmCustomOp::F16x2 { dst, a, b, c, .. } => {
                    add_reg_read(&mut reads, *dst, 2);
                    for op in [Some(a), b.as_ref(), c.as_ref()].into_iter().flatten() {
                        if let IrOperand::Reg(r) = op {
                            add_reg_read(&mut reads, *r, 2);
                        }
                    }
                }
                LlvmCustomOp::ReadCycleCounter { dst, .. } => add_reg_read(&mut reads, *dst, 2),
                LlvmCustomOp::VolatileLoad { dst, base, .. } => {
                    add_reg_read(&mut reads, *dst, 2);
                    if let IrOperand::Reg(r) = base {
                        add_reg_read(&mut reads, *r, 2);
                    }
                }
                LlvmCustomOp::VolatileStore { base, src, .. } => {
                    for op in [base, src] {
                        if let IrOperand::Reg(r) = op {
                            add_reg_read(&mut reads, *r, 2);
                        }
                    }
                }
                LlvmCustomOp::VolatileVecLoad { dsts, base, .. }
                | LlvmCustomOp::VecLoad { dsts, base, .. } => {
                    for &d in dsts {
                        add_reg_read(&mut reads, d, 2);
                    }
                    if let IrOperand::Reg(r) = base {
                        add_reg_read(&mut reads, *r, 2);
                    }
                }
                LlvmCustomOp::VolatileVecStore { base, srcs, .. }
                | LlvmCustomOp::VecStore { base, srcs, .. } => {
                    if let IrOperand::Reg(r) = base {
                        add_reg_read(&mut reads, *r, 2);
                    }
                    for x in srcs {
                        if let IrOperand::Reg(r) = x {
                            add_reg_read(&mut reads, *r, 2);
                        }
                    }
                }
                LlvmCustomOp::IsSpaceP { dst, src, .. } => {
                    add_reg_read(&mut reads, *dst, 2);
                    if let IrOperand::Reg(r) = src {
                        add_reg_read(&mut reads, *r, 2);
                    }
                }
                LlvmCustomOp::CvtBf16x2FromF32 { dst, hi, lo } => {
                    add_reg_read(&mut reads, *dst, 2);
                    for op in [hi, lo] {
                        if let IrOperand::Reg(r) = op {
                            add_reg_read(&mut reads, *r, 2);
                        }
                    }
                }
                LlvmCustomOp::Cttz { dst, src, .. } => {
                    add_reg_read(&mut reads, *dst, 2);
                    if let IrOperand::Reg(r) = src {
                        add_reg_read(&mut reads, *r, 2);
                    }
                }
                LlvmCustomOp::BarRed { dst, pred_reg, .. } => {
                    add_reg_read(&mut reads, *dst, 2);
                    add_reg_read(&mut reads, *pred_reg, 2);
                }
            }
            pc = span_end + 1;
        } else {
            let inst = &kernel.insts[pc];
            if let Some(pg) = inst.pred {
                add_reg_read(&mut reads, pg.reg, 1);
            }
            add_op_reads(&mut reads, &inst.op);
            pc += 1;
        }
    }
    reads
}

fn operand_reads_any_reg(op: &IrOperand, regs: &[u32; 4]) -> bool {
    matches!(op, IrOperand::Reg(r) if regs.contains(r))
}

fn op_reads_any_reg(op: &IrOp, regs: &[u32; 4]) -> bool {
    match op {
        IrOp::LoadParam { .. }
        | IrOp::Label(_)
        | IrOp::Branch(_)
        | IrOp::Barrier
        | IrOp::MemBar
        | IrOp::Return => false,
        IrOp::Load { base, .. } => operand_reads_any_reg(base, regs),
        IrOp::Store { base, src, .. } => {
            operand_reads_any_reg(base, regs) || operand_reads_any_reg(src, regs)
        }
        IrOp::CvtaToGlobal { src, .. }
        | IrOp::CvtaToShared { src, .. }
        | IrOp::Mov { src, .. }
        | IrOp::Cvt { src, .. }
        | IrOp::Neg { src, .. }
        | IrOp::Abs { src, .. }
        | IrOp::UnaryMath { src, .. } => operand_reads_any_reg(src, regs),
        IrOp::Bin { lhs, rhs, .. } | IrOp::Setp { lhs, rhs, .. } => {
            operand_reads_any_reg(lhs, regs) || operand_reads_any_reg(rhs, regs)
        }
        IrOp::Mad { a, b, c, .. } => {
            operand_reads_any_reg(a, regs)
                || operand_reads_any_reg(b, regs)
                || operand_reads_any_reg(c, regs)
        }
        IrOp::Selp { a, b, pred, .. } => {
            regs.contains(pred)
                || operand_reads_any_reg(a, regs)
                || operand_reads_any_reg(b, regs)
        }
        IrOp::Bfe { src, pos, len, .. } => {
            operand_reads_any_reg(src, regs)
                || operand_reads_any_reg(pos, regs)
                || operand_reads_any_reg(len, regs)
        }
        IrOp::Bfi {
            insert,
            base,
            pos,
            len,
            ..
        } => {
            operand_reads_any_reg(insert, regs)
                || operand_reads_any_reg(base, regs)
                || operand_reads_any_reg(pos, regs)
                || operand_reads_any_reg(len, regs)
        }
        IrOp::Prmt { a, b, sel, .. } => {
            operand_reads_any_reg(a, regs)
                || operand_reads_any_reg(b, regs)
                || operand_reads_any_reg(sel, regs)
        }
        IrOp::Dp4a { a, b, c, .. } => {
            operand_reads_any_reg(a, regs)
                || operand_reads_any_reg(b, regs)
                || operand_reads_any_reg(c, regs)
        }
        IrOp::Atomic { base, val, cmp, .. } => {
            operand_reads_any_reg(base, regs)
                || operand_reads_any_reg(val, regs)
                || cmp.as_ref().is_some_and(|c| operand_reads_any_reg(c, regs))
        }
        IrOp::WarpShuffle {
            src, lane_delta, ..
        } => operand_reads_any_reg(src, regs) || operand_reads_any_reg(lane_delta, regs),
        IrOp::WarpVote { pred, .. } => regs.contains(pred),
        IrOp::MmaSync { a, b, c, .. } => a
            .iter()
            .chain(b.iter())
            .chain(c.iter())
            .any(|r| regs.contains(r)),
        IrOp::CvtFp8x2 { a, b, .. } => {
            operand_reads_any_reg(a, regs)
                || b.as_ref().is_some_and(|x| operand_reads_any_reg(x, regs))
        }
        IrOp::Call { args, .. } => args.iter().any(|x| operand_reads_any_reg(x, regs)),
    }
}

fn custom_op_touches_any_reg(op: &LlvmCustomOp, regs: &[u32; 4]) -> bool {
    match op {
        LlvmCustomOp::Floating { op, .. } => {
            op_reads_any_reg(op, regs) || regs.iter().any(|&r| op_writes_reg(op, r))
        }
        LlvmCustomOp::Clz { dst, src, .. }
        | LlvmCustomOp::Popc { dst, src, .. }
        | LlvmCustomOp::Brev { dst, src, .. }
        | LlvmCustomOp::CvtRound { dst, src, .. } => {
            regs.contains(dst) || operand_reads_any_reg(src, regs)
        }
        LlvmCustomOp::F16x2 { dst, a, b, c, .. } => {
            regs.contains(dst)
                || operand_reads_any_reg(a, regs)
                || b.as_ref().is_some_and(|x| operand_reads_any_reg(x, regs))
                || c.as_ref().is_some_and(|x| operand_reads_any_reg(x, regs))
        }
        LlvmCustomOp::ReadCycleCounter { dst, .. } => regs.contains(dst),
        LlvmCustomOp::VolatileLoad { dst, base, .. } => {
            regs.contains(dst) || operand_reads_any_reg(base, regs)
        }
        LlvmCustomOp::VolatileStore { base, src, .. } => {
            operand_reads_any_reg(base, regs) || operand_reads_any_reg(src, regs)
        }
        LlvmCustomOp::VolatileVecLoad { dsts, base, .. }
        | LlvmCustomOp::VecLoad { dsts, base, .. } => {
            dsts.iter().any(|r| regs.contains(r)) || operand_reads_any_reg(base, regs)
        }
        LlvmCustomOp::VolatileVecStore { base, srcs, .. }
        | LlvmCustomOp::VecStore { base, srcs, .. } => {
            operand_reads_any_reg(base, regs) || srcs.iter().any(|x| operand_reads_any_reg(x, regs))
        }
        LlvmCustomOp::IsSpaceP { dst, src, .. } => {
            regs.contains(dst) || operand_reads_any_reg(src, regs)
        }
        LlvmCustomOp::CvtBf16x2FromF32 { dst, hi, lo } => {
            regs.contains(dst)
                || operand_reads_any_reg(hi, regs)
                || operand_reads_any_reg(lo, regs)
        }
        LlvmCustomOp::Cttz { dst, src, .. } => {
            regs.contains(dst) || operand_reads_any_reg(src, regs)
        }
        LlvmCustomOp::BarRed { dst, pred_reg, .. } => {
            regs.contains(dst) || regs.contains(pred_reg)
        }
    }
}

fn custom_op_writes_reg(op: &LlvmCustomOp, reg: u32) -> bool {
    match op {
        LlvmCustomOp::Floating { op, .. } => op_writes_reg(op, reg),
        LlvmCustomOp::VolatileLoad { dst, .. }
        | LlvmCustomOp::CvtRound { dst, .. }
        | LlvmCustomOp::Clz { dst, .. }
        | LlvmCustomOp::Popc { dst, .. }
        | LlvmCustomOp::Brev { dst, .. }
        | LlvmCustomOp::IsSpaceP { dst, .. }
        | LlvmCustomOp::CvtBf16x2FromF32 { dst, .. }
        | LlvmCustomOp::Cttz { dst, .. }
        | LlvmCustomOp::BarRed { dst, .. } => *dst == reg,
        LlvmCustomOp::VolatileVecLoad { dsts, .. } | LlvmCustomOp::VecLoad { dsts, .. } => {
            dsts.contains(&reg)
        }
        LlvmCustomOp::VolatileStore { .. }
        | LlvmCustomOp::VolatileVecStore { .. }
        | LlvmCustomOp::VecStore { .. } => false,
        _ => true,
    }
}

/// Validates emitted LLVM IR for structural & SSA invariants:
/// - `amdgcn-amd-amdhsa` triple and `amdgpu_kernel` definitions
/// - `addrspace(5)` on all `alloca` instructions
/// - Basic block terminators with no unreachable instructions between terminator and next label
/// - Every branch target label defined within the same function
/// - Unique SSA `%name =` definitions per function
pub fn validate_llvm_ir(llvm_ir: &str) -> Result<(), String> {
    if !llvm_ir.contains("target triple = \"amdgcn-amd-amdhsa\"") {
        return Err("missing target triple amdgcn-amd-amdhsa".to_owned());
    }

    let mut in_fn = false;
    let mut fn_name = String::new();
    let mut fn_count = 0usize;
    let mut defined_labels: HashSet<String> = HashSet::new();
    let mut used_labels: Vec<String> = Vec::new();
    let mut defined_ssa: HashSet<String> = HashSet::new();
    let mut need_terminator = false;
    let mut expect_label = false;

    for (line_no, raw) in llvm_ir.lines().enumerate() {
        let line = raw.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("define ") {
            let is_internal = line.starts_with("define internal ");
            if !is_internal && !line.contains("amdgpu_kernel") {
                return Err(format!("line {}: kernel missing amdgpu_kernel calling conv", line_no + 1));
            }
            in_fn = true;
            if !is_internal {
                fn_count += 1;
            }
            fn_name = line.to_owned();
            defined_labels.clear();
            used_labels.clear();
            defined_ssa.clear();
            need_terminator = false;
            expect_label = true;
            continue;
        }
        if !in_fn {
            continue;
        }
        if line == "}" {
            if need_terminator {
                return Err(format!("function '{fn_name}' ends without basic block terminator"));
            }
            for target_lbl in &used_labels {
                if !defined_labels.contains(target_lbl) {
                    return Err(format!(
                        "function '{fn_name}' branches to undefined label '%{target_lbl}'"
                    ));
                }
            }
            in_fn = false;
            continue;
        }

        if line.ends_with(':') {
            if need_terminator {
                return Err(format!(
                    "line {}: label '{line}' follows non-terminated basic block",
                    line_no + 1
                ));
            }
            let lbl = line.trim_end_matches(':').to_owned();
            if !defined_labels.insert(lbl.clone()) {
                return Err(format!(
                    "line {}: duplicate label '{lbl}' in {fn_name}",
                    line_no + 1
                ));
            }
            need_terminator = false;
            expect_label = false;
            continue;
        }

        if expect_label {
            return Err(format!(
                "line {}: instruction after terminator without basic block label: {line}",
                line_no + 1
            ));
        }

        if line.contains(" = alloca ") && !line.contains("addrspace(5)") {
            return Err(format!(
                "line {}: alloca missing addrspace(5): {line}",
                line_no + 1
            ));
        }

        if let Some(eq_pos) = line.find(" = ") {
            let lhs = line[..eq_pos].trim();
            if lhs.starts_with('%') && !defined_ssa.insert(lhs.to_owned()) {
                return Err(format!(
                    "line {}: duplicate SSA definition '{lhs}' in {fn_name}",
                    line_no + 1
                ));
            }
        }

        if let Some(rest) = line.strip_prefix("br label %") {
            let target: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
                .collect();
            used_labels.push(target);
            need_terminator = false;
            expect_label = true;
            continue;
        }
        if line.starts_with("br i1 ") {
            for part in line.split(',') {
                let trimmed = part.trim();
                if let Some(rest) = trimmed.strip_prefix("label %") {
                    let lbl: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
                        .collect();
                    used_labels.push(lbl);
                }
            }
            need_terminator = false;
            expect_label = true;
            continue;
        }
        if line.starts_with("switch ") {
            for part in line.split("label %").skip(1) {
                let lbl: String = part
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
                    .collect();
                if !lbl.is_empty() {
                    used_labels.push(lbl);
                }
            }
            need_terminator = false;
            expect_label = true;
            continue;
        }
        if line.starts_with("ret ") || line == "unreachable" {
            need_terminator = false;
            expect_label = true;
            continue;
        }

        need_terminator = true;
    }

    if fn_count == 0 {
        return Err("LLVM IR contained no amdgpu_kernel definitions".to_owned());
    }
    if in_fn {
        return Err("unclosed LLVM function body".to_owned());
    }
    Ok(())
}

fn sanitize_llvm_ident(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

// ============================================================================
// Binary Serialization for `.amda.ir` HSACO Section
// ============================================================================

impl IrModule {
    /// Serializes this [`IrModule`] into a compact deterministic byte stream.
    pub fn to_bytes(&self) -> Vec<u8> {
        let has_v7_ext = self.kernels.iter().any(|k| !k.nc_load_pcs.is_empty());
        let has_v6_ext = has_v7_ext
            || self
                .kernels
                .iter()
                .any(|k| !k.global_vars.is_empty() || !k.funcs.is_empty());
        let mut w = BinWriter::default();
        w.bytes(if has_v7_ext {
            &IR_BINARY_MAGIC_V7
        } else if has_v6_ext {
            &IR_BINARY_MAGIC_V6
        } else {
            &IR_BINARY_MAGIC
        });
        w.str(self.target.as_str());
        w.u32(self.kernels.len() as u32);
        for k in &self.kernels {
            write_kernel(&mut w, k, has_v6_ext, has_v7_ext);
        }
        w.buf
    }

    /// Deserializes an [`IrModule`] previously produced by [`IrModule::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CompileError> {
        let mut r = BinReader::new(bytes);
        let magic = r.exact(8)?;
        let has_v7_ext = magic == IR_BINARY_MAGIC_V7;
        let has_v6_ext = has_v7_ext || magic == IR_BINARY_MAGIC_V6;
        let has_atomic_modes = has_v6_ext || magic == IR_BINARY_MAGIC;
        let has_vec4_hints = has_atomic_modes || magic == b"AMDAIR04";
        if !has_vec4_hints && magic != b"AMDAIR03" {
            return Err(CompileError::InvalidIrPayload(
                "invalid AMDA IR binary magic".to_owned(),
            ));
        }
        let target_str = r.str()?;
        let target = IsaTarget::from_str(&target_str)
            .map_err(|_| CompileError::InvalidIrPayload(format!("unknown ISA '{target_str}'")))?;
        let k_count = r.u32()? as usize;
        let mut kernels = Vec::with_capacity(k_count.min(256));
        for _ in 0..k_count {
            kernels.push(read_kernel(
                &mut r,
                target,
                has_vec4_hints,
                has_atomic_modes,
                has_v6_ext,
                has_v7_ext,
            )?);
        }
        Ok(Self { target, kernels })
    }
}

fn write_global_vars(w: &mut BinWriter, global_vars: &[IrGlobalVar]) {
    w.u32(global_vars.len() as u32);
    for gv in global_vars {
        w.str(&gv.name);
        w.u32(gv.align);
        w.u32(gv.size);
        w.u8(u8::from(gv.is_managed));
        w.u32(gv.init_bytes.len() as u32);
        w.bytes(&gv.init_bytes);
    }
}

fn read_global_vars(r: &mut BinReader<'_>) -> Result<Vec<IrGlobalVar>, CompileError> {
    let count = r.u32()? as usize;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let name = r.str()?;
        let align = r.u32()?;
        let size = r.u32()?;
        let is_managed = r.u8()? != 0;
        let init_len = r.u32()? as usize;
        let init_bytes = r.exact(init_len)?.to_vec();
        out.push(IrGlobalVar {
            name,
            align,
            size,
            init_bytes,
            is_managed,
        });
    }
    Ok(out)
}

fn write_kernel(w: &mut BinWriter, k: &IrKernel, has_v6_ext: bool, has_v7_ext: bool) {
    w.str(&k.name);
    w.u32(k.shared_bytes);
    w.u32(k.private_bytes);
    w.u8(k.wave_mode as u8);
    w.u32(k.metadata.max_flat_workgroup_size);

    w.u32(k.params.len() as u32);
    for p in &k.params {
        w.str(&p.name);
        w.u8(p.ty as u8);
        w.u32(p.offset);
        w.u32(p.size);
        w.u32(p.align);
        w.u8(u8::from(p.is_global_ptr));
    }

    w.u32(k.reg_types.len() as u32);
    for rt in &k.reg_types {
        w.u8(*rt as u8);
    }

    w.u32(k.insts.len() as u32);
    for inst in &k.insts {
        match inst.pred {
            Some(pg) => {
                w.u8(1);
                w.u32(pg.reg);
                w.u8(u8::from(pg.negated));
            }
            None => w.u8(0),
        }
        write_op(w, &inst.op);
    }

    w.u32(k.const_data.len() as u32);
    w.bytes(&k.const_data);

    w.u32(k.llvm_spans.len() as u32);
    for sp in &k.llvm_spans {
        w.u32(sp.start_pc);
        w.u32(sp.end_pc);
        write_custom_op(w, &sp.op);
    }

    w.u32(k.vec4_global_pcs.len() as u32);
    for &pc in &k.vec4_global_pcs {
        w.u32(pc);
    }

    w.u32(k.atomic_modes.len() as u32);
    for &(pc, mode) in &k.atomic_modes {
        w.u32(pc);
        w.u8(mode);
    }

    if has_v6_ext {
        write_global_vars(w, &k.global_vars);
        w.u32(k.funcs.len() as u32);
        for f in &k.funcs {
            w.str(&f.name);
            w.u32(f.params.len() as u32);
            for t in &f.params {
                w.u8(*t as u8);
            }
            w.u32(f.ret_tys.len() as u32);
            for t in &f.ret_tys {
                w.u8(*t as u8);
            }
            w.u32(f.reg_types.len() as u32);
            for t in &f.reg_types {
                w.u8(*t as u8);
            }
            w.u32(f.shared_bytes);
            w.u32(f.private_bytes);
            w.u32(f.insts.len() as u32);
            for inst in &f.insts {
                match inst.pred {
                    Some(pg) => {
                        w.u8(1);
                        w.u32(pg.reg);
                        w.u8(u8::from(pg.negated));
                    }
                    None => w.u8(0),
                }
                write_op(w, &inst.op);
            }
            write_global_vars(w, &f.global_vars);
            w.u32(f.const_data.len() as u32);
            w.bytes(&f.const_data);
        }
    }
    if has_v7_ext {
        w.u32(k.nc_load_pcs.len() as u32);
        for &pc in &k.nc_load_pcs {
            w.u32(pc);
        }
    }
}

fn read_kernel(
    r: &mut BinReader<'_>,
    target: IsaTarget,
    has_vec4_hints: bool,
    has_atomic_modes: bool,
    has_v6_ext: bool,
    has_v7_ext: bool,
) -> Result<IrKernel, CompileError> {
    let name = r.str()?;
    let shared_bytes = r.u32()?;
    let private_bytes = r.u32()?;
    let wave_mode = WaveMode::from_tag(r.u8()?)?;
    let max_flat_workgroup_size = r.u32()?;

    let p_count = r.u32()? as usize;
    let mut params = Vec::with_capacity(p_count.min(256));
    let mut arg_metas = Vec::with_capacity(p_count.min(256));
    let mut max_end = 0u32;

    for _ in 0..p_count {
        let pname = r.str()?;
        let ty = IrType::from_tag(r.u8()?)?;
        let offset = r.u32()?;
        let size = r.u32()?;
        let align = r.u32()?;
        let is_global_ptr = r.u8()? != 0;
        max_end = max_end.max(offset.saturating_add(size));
        arg_metas.push(KernelArgMetadata {
            name: pname.clone(),
            offset,
            size,
            value_kind: if is_global_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        });
        params.push(IrParam {
            name: pname,
            ty,
            offset,
            size,
            align,
            is_global_ptr,
        });
    }

    let r_count = r.u32()? as usize;
    let mut reg_types = Vec::with_capacity(r_count.min(4096));
    for _ in 0..r_count {
        reg_types.push(IrType::from_tag(r.u8()?)?);
    }

    let i_count = r.u32()? as usize;
    let mut insts = Vec::with_capacity(i_count.min(65536));
    for _ in 0..i_count {
        let pred = if r.u8()? != 0 {
            let reg = r.u32()?;
            let negated = r.u8()? != 0;
            Some(IrPredGuard { reg, negated })
        } else {
            None
        };
        let op = read_op(r)?;
        insts.push(IrInst { pred, op });
    }

    let const_len = r.u32()? as usize;
    let const_data = r.exact(const_len)?.to_vec();

    let span_count = r.u32()? as usize;
    let mut llvm_spans = Vec::with_capacity(span_count.min(16384));
    for _ in 0..span_count {
        let start_pc = r.u32()?;
        let end_pc = r.u32()?;
        let op = read_custom_op(r)?;
        llvm_spans.push(LlvmSpan {
            start_pc,
            end_pc,
            op,
        });
    }

    // IR03 has no trailing vectorization hints. Keep scalar operations intact.
    let vec4_count = if has_vec4_hints { r.u32()? as usize } else { 0 };
    let mut vec4_global_pcs = Vec::with_capacity(vec4_count.min(16384));
    for _ in 0..vec4_count {
        vec4_global_pcs.push(r.u32()?);
    }

    let atomic_count = if has_atomic_modes { r.u32()? as usize } else { 0 };
    let mut atomic_modes = Vec::with_capacity(atomic_count.min(16384));
    for _ in 0..atomic_count {
        let pc = r.u32()?;
        let mode = r.u8()?;
        atomic_modes.push((pc, mode));
    }

    let (global_vars, funcs) = if has_v6_ext {
        let gvars = read_global_vars(r)?;
        let fn_count = r.u32()? as usize;
        let mut fns = Vec::with_capacity(fn_count.min(4096));
        for _ in 0..fn_count {
            let fname = r.str()?;
            let pc = r.u32()? as usize;
            let mut fparams = Vec::with_capacity(pc.min(256));
            for _ in 0..pc {
                fparams.push(IrType::from_tag(r.u8()?)?);
            }
            let rc = r.u32()? as usize;
            let mut fret_tys = Vec::with_capacity(rc.min(256));
            for _ in 0..rc {
                fret_tys.push(IrType::from_tag(r.u8()?)?);
            }
            let r_cnt = r.u32()? as usize;
            let mut fregs = Vec::with_capacity(r_cnt.min(4096));
            for _ in 0..r_cnt {
                fregs.push(IrType::from_tag(r.u8()?)?);
            }
            let fshared = r.u32()?;
            let fpriv = r.u32()?;
            let fi_cnt = r.u32()? as usize;
            let mut finsts = Vec::with_capacity(fi_cnt.min(65536));
            for _ in 0..fi_cnt {
                let pred = if r.u8()? != 0 {
                    let reg = r.u32()?;
                    let negated = r.u8()? != 0;
                    Some(IrPredGuard { reg, negated })
                } else {
                    None
                };
                let op = read_op(r)?;
                finsts.push(IrInst { pred, op });
            }
            let fgvars = read_global_vars(r)?;
            let fc_len = r.u32()? as usize;
            let fconst = r.exact(fc_len)?.to_vec();
            fns.push(IrFunc {
                name: fname,
                params: fparams,
                ret_tys: fret_tys,
                reg_types: fregs,
                shared_bytes: fshared,
                private_bytes: fpriv,
                insts: finsts,
                global_vars: fgvars,
                const_data: fconst,
            });
        }
        (gvars, fns)
    } else {
        (Vec::new(), Vec::new())
    };

    let nc_load_pcs = if has_v7_ext {
        let nc_count = r.u32()? as usize;
        let mut out = Vec::with_capacity(nc_count.min(16384));
        for _ in 0..nc_count {
            out.push(r.u32()?);
        }
        out
    } else {
        Vec::new()
    };

    let metadata = KernelMetadata {
        name: name.clone(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: align_up_u32(max_end, 8),
        group_segment_fixed_size: shared_bytes,
        private_segment_fixed_size: private_bytes,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size,
        args: arg_metas,
    };

    Ok(IrKernel {
        name,
        params,
        reg_types,
        shared_bytes,
        private_bytes,
        wave_mode,
        insts,
        metadata,
        const_data,
        global_vars,
        funcs,
        llvm_spans,
        vec4_global_pcs,
        atomic_modes,
        nc_load_pcs,
        signature: Default::default(),
    })
}

fn write_custom_op(w: &mut BinWriter, op: &LlvmCustomOp) {
    match op {
        LlvmCustomOp::Floating {
            mode,
            ftz,
            precise,
            propagate_nan,
            op,
            round_int,
            sat,
        } => {
            w.u8(11);
            w.u8(*mode | (u8::from(*ftz) << 2) | (u8::from(*sat) << 3)
                | (u8::from(*precise) << 4) | (u8::from(*propagate_nan) << 5));
            w.u8(round_int.map_or(0, |m| m as u8));
            write_op(w, op);
        }
        LlvmCustomOp::Clz { dst, src, is_64 } => {
            w.u8(1);
            w.u32(*dst);
            write_operand(w, src);
            w.u8(u8::from(*is_64));
        }
        LlvmCustomOp::Popc { dst, src, is_64 } => {
            w.u8(2);
            w.u32(*dst);
            write_operand(w, src);
            w.u8(u8::from(*is_64));
        }
        LlvmCustomOp::Brev { dst, src, is_64 } => {
            w.u8(3);
            w.u32(*dst);
            write_operand(w, src);
            w.u8(u8::from(*is_64));
        }
        LlvmCustomOp::F16x2 {
            op,
            sat,
            dst,
            a,
            b,
            c,
        } => {
            w.u8(4);
            w.u8(*op as u8);
            w.u8(u8::from(*sat));
            w.u32(*dst);
            write_operand(w, a);
            match b {
                Some(v) => {
                    w.u8(1);
                    write_operand(w, v);
                }
                None => w.u8(0),
            }
            match c {
                Some(v) => {
                    w.u8(1);
                    write_operand(w, v);
                }
                None => w.u8(0),
            }
        }
        LlvmCustomOp::CvtRound {
            dst,
            dst_ty,
            src_ty,
            src,
            round_int,
            sat,
            satfinite,
        } => {
            w.u8(5);
            w.u32(*dst);
            w.u8(*dst_ty as u8);
            w.u8(*src_ty as u8);
            write_operand(w, src);
            w.u8(round_int.map_or(0, |m| m as u8));
            w.u8(u8::from(*sat) | (u8::from(*satfinite) << 1));
        }
        LlvmCustomOp::ReadCycleCounter { dst, is_64 } => {
            w.u8(6);
            w.u32(*dst);
            w.u8(u8::from(*is_64));
        }
        LlvmCustomOp::VolatileLoad {
            dst,
            ty,
            space,
            base,
            offset,
        } => {
            w.u8(7);
            w.u32(*dst);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
        }
        LlvmCustomOp::VolatileStore {
            ty,
            space,
            base,
            offset,
            src,
        } => {
            w.u8(8);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
            write_operand(w, src);
        }
        LlvmCustomOp::VolatileVecLoad {
            dsts,
            ty,
            space,
            base,
            offset,
        } => {
            w.u8(9);
            w.u32(dsts.len() as u32);
            for &dst in dsts {
                w.u32(dst);
            }
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
        }
        LlvmCustomOp::VolatileVecStore {
            ty,
            space,
            base,
            offset,
            srcs,
        } => {
            w.u8(10);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
            w.u32(srcs.len() as u32);
            for src in srcs {
                write_operand(w, src);
            }
        }
        LlvmCustomOp::VecLoad {
            dsts,
            ty,
            space,
            base,
            offset,
        } => {
            w.u8(13);
            w.u32(dsts.len() as u32);
            for &dst in dsts {
                w.u32(dst);
            }
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
        }
        LlvmCustomOp::VecStore {
            ty,
            space,
            base,
            offset,
            srcs,
        } => {
            w.u8(14);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
            w.u32(srcs.len() as u32);
            for src in srcs {
                write_operand(w, src);
            }
        }
        LlvmCustomOp::IsSpaceP { dst, src, space } => {
            w.u8(12);
            w.u32(*dst);
            write_operand(w, src);
            w.u8(*space as u8);
        }
        LlvmCustomOp::CvtBf16x2FromF32 { dst, hi, lo } => {
            w.u8(15);
            w.u32(*dst);
            write_operand(w, hi);
            write_operand(w, lo);
        }
        LlvmCustomOp::Cttz { dst, src, is_64 } => {
            w.u8(16);
            w.u32(*dst);
            write_operand(w, src);
            w.u8(u8::from(*is_64));
        }
        LlvmCustomOp::BarRed {
            dst,
            pred_reg,
            op,
            slot_off,
        } => {
            w.u8(17);
            w.u32(*dst);
            w.u32(*pred_reg);
            w.u8(*op as u8);
            w.u32(*slot_off);
        }
    }
}

fn read_custom_op(r: &mut BinReader<'_>) -> Result<LlvmCustomOp, CompileError> {
    match r.u8()? {
        11 => {
            let flags = r.u8()?;
            let round_int = match r.u8()? {
                0 => None,
                mode => Some(FloatRoundIntMode::from_tag(mode)?),
            };
            Ok(LlvmCustomOp::Floating {
                mode: flags & 3,
                ftz: flags & 4 != 0,
                precise: flags & 16 != 0,
                propagate_nan: flags & 32 != 0,
                sat: flags & 8 != 0,
                round_int,
                op: Box::new(read_op(r)?),
            })
        }
        1 => Ok(LlvmCustomOp::Clz {
            dst: r.u32()?,
            src: read_operand(r)?,
            is_64: r.u8()? != 0,
        }),
        2 => Ok(LlvmCustomOp::Popc {
            dst: r.u32()?,
            src: read_operand(r)?,
            is_64: r.u8()? != 0,
        }),
        3 => Ok(LlvmCustomOp::Brev {
            dst: r.u32()?,
            src: read_operand(r)?,
            is_64: r.u8()? != 0,
        }),
        4 => {
            let op = F16x2Op::from_tag(r.u8()?)?;
            let sat = r.u8()? != 0;
            let dst = r.u32()?;
            let a = read_operand(r)?;
            let b = if r.u8()? != 0 {
                Some(read_operand(r)?)
            } else {
                None
            };
            let c = if r.u8()? != 0 {
                Some(read_operand(r)?)
            } else {
                None
            };
            Ok(LlvmCustomOp::F16x2 {
                op,
                sat,
                dst,
                a,
                b,
                c,
            })
        }
        5 => {
            let dst = r.u32()?;
            let dst_ty = IrType::from_tag(r.u8()?)?;
            let src_ty = IrType::from_tag(r.u8()?)?;
            let src = read_operand(r)?;
            let rm_tag = r.u8()?;
            let round_int = if rm_tag == 0 {
                None
            } else {
                Some(FloatRoundIntMode::from_tag(rm_tag)?)
            };
            let flags = r.u8()?;
            let sat = (flags & 1) != 0;
            let satfinite = (flags & 2) != 0;
            Ok(LlvmCustomOp::CvtRound {
                dst,
                dst_ty,
                src_ty,
                src,
                round_int,
                sat,
                satfinite,
            })
        }
        6 => Ok(LlvmCustomOp::ReadCycleCounter {
            dst: r.u32()?,
            is_64: r.u8()? != 0,
        }),
        7 => Ok(LlvmCustomOp::VolatileLoad {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            space: AddressSpace::from_tag(r.u8()?)?,
            base: read_operand(r)?,
            offset: r.i64()?,
        }),
        8 => Ok(LlvmCustomOp::VolatileStore {
            ty: IrType::from_tag(r.u8()?)?,
            space: AddressSpace::from_tag(r.u8()?)?,
            base: read_operand(r)?,
            offset: r.i64()?,
            src: read_operand(r)?,
        }),
        9 => {
            let count = r.u32()? as usize;
            let mut dsts = Vec::with_capacity(count.min(16));
            for _ in 0..count {
                dsts.push(r.u32()?);
            }
            Ok(LlvmCustomOp::VolatileVecLoad {
                dsts,
                ty: IrType::from_tag(r.u8()?)?,
                space: AddressSpace::from_tag(r.u8()?)?,
                base: read_operand(r)?,
                offset: r.i64()?,
            })
        }
        10 => {
            let ty = IrType::from_tag(r.u8()?)?;
            let space = AddressSpace::from_tag(r.u8()?)?;
            let base = read_operand(r)?;
            let offset = r.i64()?;
            let count = r.u32()? as usize;
            let mut srcs = Vec::with_capacity(count.min(16));
            for _ in 0..count {
                srcs.push(read_operand(r)?);
            }
            Ok(LlvmCustomOp::VolatileVecStore {
                ty,
                space,
                base,
                offset,
                srcs,
            })
        }
        13 => {
            let count = r.u32()? as usize;
            let mut dsts = Vec::with_capacity(count.min(16));
            for _ in 0..count {
                dsts.push(r.u32()?);
            }
            Ok(LlvmCustomOp::VecLoad {
                dsts,
                ty: IrType::from_tag(r.u8()?)?,
                space: AddressSpace::from_tag(r.u8()?)?,
                base: read_operand(r)?,
                offset: r.i64()?,
            })
        }
        14 => {
            let ty = IrType::from_tag(r.u8()?)?;
            let space = AddressSpace::from_tag(r.u8()?)?;
            let base = read_operand(r)?;
            let offset = r.i64()?;
            let count = r.u32()? as usize;
            let mut srcs = Vec::with_capacity(count.min(16));
            for _ in 0..count {
                srcs.push(read_operand(r)?);
            }
            Ok(LlvmCustomOp::VecStore {
                ty,
                space,
                base,
                offset,
                srcs,
            })
        }
        12 => Ok(LlvmCustomOp::IsSpaceP {
            dst: r.u32()?,
            src: read_operand(r)?,
            space: AddressSpace::from_tag(r.u8()?)?,
        }),
        15 => Ok(LlvmCustomOp::CvtBf16x2FromF32 {
            dst: r.u32()?,
            hi: read_operand(r)?,
            lo: read_operand(r)?,
        }),
        16 => Ok(LlvmCustomOp::Cttz {
            dst: r.u32()?,
            src: read_operand(r)?,
            is_64: r.u8()? != 0,
        }),
        17 => Ok(LlvmCustomOp::BarRed {
            dst: r.u32()?,
            pred_reg: r.u32()?,
            op: BarRedOp::from_tag(r.u8()?)?,
            slot_off: r.u32()?,
        }),
        t => Err(CompileError::InvalidIrPayload(format!(
            "unknown LlvmCustomOp tag {t}"
        ))),
    }
}

fn write_op(w: &mut BinWriter, op: &IrOp) {
    match op {
        IrOp::LoadParam {
            dst,
            ty,
            param_idx,
            offset,
        } => {
            w.u8(1);
            w.u32(*dst);
            w.u8(*ty as u8);
            w.u32(*param_idx);
            w.u32(*offset);
        }
        IrOp::Load {
            dst,
            ty,
            space,
            base,
            offset,
        } => {
            w.u8(2);
            w.u32(*dst);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
        }
        IrOp::Store {
            ty,
            space,
            base,
            offset,
            src,
        } => {
            w.u8(3);
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
            write_operand(w, src);
        }
        IrOp::CvtaToGlobal { dst, src } => {
            w.u8(4);
            w.u32(*dst);
            write_operand(w, src);
        }
        IrOp::CvtaToShared { dst, src } => {
            w.u8(5);
            w.u32(*dst);
            write_operand(w, src);
        }
        IrOp::Mov { dst, ty, src } => {
            w.u8(6);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, src);
        }
        IrOp::Cvt {
            dst,
            dst_ty,
            src_ty,
            src,
        } => {
            w.u8(7);
            w.u32(*dst);
            w.u8(*dst_ty as u8);
            w.u8(*src_ty as u8);
            write_operand(w, src);
        }
        IrOp::Neg { dst, ty, src } => {
            w.u8(8);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, src);
        }
        IrOp::Abs { dst, ty, src } => {
            w.u8(9);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, src);
        }
        IrOp::Bin {
            op,
            dst,
            ty,
            lhs,
            rhs,
        } => {
            w.u8(10);
            w.u8(*op as u8);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, lhs);
            write_operand(w, rhs);
        }
        IrOp::Mad { dst, ty, a, b, c } => {
            w.u8(11);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, a);
            write_operand(w, b);
            write_operand(w, c);
        }
        IrOp::Setp {
            cmp,
            dst,
            ty,
            lhs,
            rhs,
        } => {
            w.u8(12);
            w.u8(*cmp as u8);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, lhs);
            write_operand(w, rhs);
        }
        IrOp::Selp {
            dst,
            ty,
            a,
            b,
            pred,
        } => {
            w.u8(13);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, a);
            write_operand(w, b);
            w.u32(*pred);
        }
        IrOp::Label(s) => {
            w.u8(14);
            w.str(s);
        }
        IrOp::Branch(s) => {
            w.u8(15);
            w.str(s);
        }
        IrOp::Barrier => w.u8(16),
        IrOp::WarpShuffle {
            dst,
            mode,
            src,
            lane_delta,
            width,
        } => {
            w.u8(17);
            w.u32(*dst);
            w.u8(*mode as u8);
            write_operand(w, src);
            write_operand(w, lane_delta);
            w.u32(*width);
        }
        IrOp::Return => w.u8(18),
        IrOp::MemBar => w.u8(19),
        IrOp::UnaryMath { op, dst, ty, src } => {
            w.u8(20);
            w.u8(*op as u8);
            w.u32(*dst);
            w.u8(*ty as u8);
            write_operand(w, src);
        }
        IrOp::Bfe {
            dst,
            signed,
            src,
            pos,
            len,
        } => {
            w.u8(21);
            w.u32(*dst);
            w.u8(u8::from(*signed));
            write_operand(w, src);
            write_operand(w, pos);
            write_operand(w, len);
        }
        IrOp::Bfi {
            dst,
            insert,
            base,
            pos,
            len,
        } => {
            w.u8(22);
            w.u32(*dst);
            write_operand(w, insert);
            write_operand(w, base);
            write_operand(w, pos);
            write_operand(w, len);
        }
        IrOp::Prmt { dst, a, b, sel } => {
            w.u8(23);
            w.u32(*dst);
            write_operand(w, a);
            write_operand(w, b);
            write_operand(w, sel);
        }
        IrOp::Dp4a {
            dst,
            a_signed,
            b_signed,
            a,
            b,
            c,
        } => {
            w.u8(24);
            w.u32(*dst);
            w.u8(u8::from(*a_signed));
            w.u8(u8::from(*b_signed));
            write_operand(w, a);
            write_operand(w, b);
            write_operand(w, c);
        }
        IrOp::Atomic {
            op,
            dst,
            ty,
            space,
            base,
            offset,
            val,
            cmp,
        } => {
            w.u8(25);
            w.u8(*op as u8);
            match dst {
                Some(d) => {
                    w.u8(1);
                    w.u32(*d);
                }
                None => w.u8(0),
            }
            w.u8(*ty as u8);
            w.u8(*space as u8);
            write_operand(w, base);
            w.i64(*offset);
            write_operand(w, val);
            match cmp {
                Some(c) => {
                    w.u8(1);
                    write_operand(w, c);
                }
                None => w.u8(0),
            }
        }
        IrOp::WarpVote {
            mode,
            dst,
            pred,
            negated,
        } => {
            w.u8(26);
            w.u8(*mode as u8);
            w.u32(*dst);
            w.u32(*pred);
            w.u8(u8::from(*negated));
        }
        IrOp::MmaSync {
            kind,
            dsts,
            a,
            b,
            c,
        } => {
            w.u8(27);
            w.u8(*kind as u8);
            for &r in dsts.iter().chain(a.iter()).chain(b.iter()).chain(c.iter()) {
                w.u32(r);
            }
        }
        IrOp::CvtFp8x2 { op, dst, a, b } => {
            w.u8(28);
            w.u8(*op as u8);
            w.u32(*dst);
            write_operand(w, a);
            w.u8(u8::from(b.is_some()));
            if let Some(op_b) = b {
                write_operand(w, op_b);
            }
        }
        IrOp::Call {
            dsts,
            func_name,
            args,
        } => {
            w.u8(29);
            w.u32(dsts.len() as u32);
            for &d in dsts {
                w.u32(d);
            }
            w.str(func_name);
            w.u32(args.len() as u32);
            for a in args {
                write_operand(w, a);
            }
        }
    }
}

fn read_op(r: &mut BinReader<'_>) -> Result<IrOp, CompileError> {
    let tag = r.u8()?;
    match tag {
        1 => Ok(IrOp::LoadParam {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            param_idx: r.u32()?,
            offset: r.u32()?,
        }),
        2 => Ok(IrOp::Load {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            space: AddressSpace::from_tag(r.u8()?)?,
            base: read_operand(r)?,
            offset: r.i64()?,
        }),
        3 => Ok(IrOp::Store {
            ty: IrType::from_tag(r.u8()?)?,
            space: AddressSpace::from_tag(r.u8()?)?,
            base: read_operand(r)?,
            offset: r.i64()?,
            src: read_operand(r)?,
        }),
        4 => Ok(IrOp::CvtaToGlobal {
            dst: r.u32()?,
            src: read_operand(r)?,
        }),
        5 => Ok(IrOp::CvtaToShared {
            dst: r.u32()?,
            src: read_operand(r)?,
        }),
        6 => Ok(IrOp::Mov {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        7 => Ok(IrOp::Cvt {
            dst: r.u32()?,
            dst_ty: IrType::from_tag(r.u8()?)?,
            src_ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        8 => Ok(IrOp::Neg {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        9 => Ok(IrOp::Abs {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        10 => Ok(IrOp::Bin {
            op: BinOp::from_tag(r.u8()?)?,
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            lhs: read_operand(r)?,
            rhs: read_operand(r)?,
        }),
        11 => Ok(IrOp::Mad {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            a: read_operand(r)?,
            b: read_operand(r)?,
            c: read_operand(r)?,
        }),
        12 => Ok(IrOp::Setp {
            cmp: CmpOp::from_tag(r.u8()?)?,
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            lhs: read_operand(r)?,
            rhs: read_operand(r)?,
        }),
        13 => Ok(IrOp::Selp {
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            a: read_operand(r)?,
            b: read_operand(r)?,
            pred: r.u32()?,
        }),
        14 => Ok(IrOp::Label(r.str()?)),
        15 => Ok(IrOp::Branch(r.str()?)),
        16 => Ok(IrOp::Barrier),
        17 => Ok(IrOp::WarpShuffle {
            dst: r.u32()?,
            mode: ShuffleMode::from_tag(r.u8()?)?,
            src: read_operand(r)?,
            lane_delta: read_operand(r)?,
            width: r.u32()?,
        }),
        18 => Ok(IrOp::Return),
        19 => Ok(IrOp::MemBar),
        20 => Ok(IrOp::UnaryMath {
            op: UnaryMathOp::from_tag(r.u8()?)?,
            dst: r.u32()?,
            ty: IrType::from_tag(r.u8()?)?,
            src: read_operand(r)?,
        }),
        21 => Ok(IrOp::Bfe {
            dst: r.u32()?,
            signed: r.u8()? != 0,
            src: read_operand(r)?,
            pos: read_operand(r)?,
            len: read_operand(r)?,
        }),
        22 => Ok(IrOp::Bfi {
            dst: r.u32()?,
            insert: read_operand(r)?,
            base: read_operand(r)?,
            pos: read_operand(r)?,
            len: read_operand(r)?,
        }),
        23 => Ok(IrOp::Prmt {
            dst: r.u32()?,
            a: read_operand(r)?,
            b: read_operand(r)?,
            sel: read_operand(r)?,
        }),
        24 => Ok(IrOp::Dp4a {
            dst: r.u32()?,
            a_signed: r.u8()? != 0,
            b_signed: r.u8()? != 0,
            a: read_operand(r)?,
            b: read_operand(r)?,
            c: read_operand(r)?,
        }),
        25 => {
            let op = AtomicOp::from_tag(r.u8()?)?;
            let dst = if r.u8()? != 0 { Some(r.u32()?) } else { None };
            let ty = IrType::from_tag(r.u8()?)?;
            let space = AddressSpace::from_tag(r.u8()?)?;
            let base = read_operand(r)?;
            let offset = r.i64()?;
            let val = read_operand(r)?;
            let cmp = if r.u8()? != 0 {
                Some(read_operand(r)?)
            } else {
                None
            };
            Ok(IrOp::Atomic {
                op,
                dst,
                ty,
                space,
                base,
                offset,
                val,
                cmp,
            })
        }
        26 => Ok(IrOp::WarpVote {
            mode: VoteMode::from_tag(r.u8()?)?,
            dst: r.u32()?,
            pred: r.u32()?,
            negated: r.u8()? != 0,
        }),
        27 => Ok(IrOp::MmaSync {
            kind: MmaSyncKind::from_tag(r.u8()?)?,
            dsts: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
            a: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
            b: [r.u32()?, r.u32()?],
            c: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
        }),
        28 => {
            let op = Fp8x2CvtOp::from_tag(r.u8()?)?;
            let dst = r.u32()?;
            let a = read_operand(r)?;
            let b = if r.u8()? != 0 {
                Some(read_operand(r)?)
            } else {
                None
            };
            Ok(IrOp::CvtFp8x2 { op, dst, a, b })
        }
        29 => {
            let dlen = r.u32()? as usize;
            let mut dsts = Vec::with_capacity(dlen.min(256));
            for _ in 0..dlen {
                dsts.push(r.u32()?);
            }
            let func_name = r.str()?;
            let alen = r.u32()? as usize;
            let mut args = Vec::with_capacity(alen.min(256));
            for _ in 0..alen {
                args.push(read_operand(r)?);
            }
            Ok(IrOp::Call {
                dsts,
                func_name,
                args,
            })
        }
        _ => Err(CompileError::InvalidIrPayload(format!(
            "unknown IrOp tag {tag}"
        ))),
    }
}

fn write_operand(w: &mut BinWriter, op: &IrOperand) {
    match op {
        IrOperand::Reg(r) => {
            w.u8(1);
            w.u32(*r);
        }
        IrOperand::ImmU64(v) => {
            w.u8(2);
            w.u64(*v);
        }
        IrOperand::ImmI64(v) => {
            w.u8(3);
            w.i64(*v);
        }
        IrOperand::ImmF64(v) => {
            w.u8(4);
            w.u64(v.to_bits());
        }
        IrOperand::Special(s) => {
            w.u8(5);
            w.u8(*s as u8);
        }
        IrOperand::Param(idx) => {
            w.u8(6);
            w.u32(*idx);
        }
        IrOperand::SharedOffset(off) => {
            w.u8(7);
            w.u32(*off);
        }
        IrOperand::LocalOffset(off) => {
            w.u8(8);
            w.u32(*off);
        }
        IrOperand::GlobalSymbol(idx) => {
            w.u8(9);
            w.u32(*idx);
        }
    }
}

fn read_operand(r: &mut BinReader<'_>) -> Result<IrOperand, CompileError> {
    match r.u8()? {
        1 => Ok(IrOperand::Reg(r.u32()?)),
        2 => Ok(IrOperand::ImmU64(r.u64()?)),
        3 => Ok(IrOperand::ImmI64(r.i64()?)),
        4 => Ok(IrOperand::ImmF64(f64::from_bits(r.u64()?))),
        5 => Ok(IrOperand::Special(SpecialReg::from_tag(r.u8()?)?)),
        6 => Ok(IrOperand::Param(r.u32()?)),
        7 => Ok(IrOperand::SharedOffset(r.u32()?)),
        8 => Ok(IrOperand::LocalOffset(r.u32()?)),
        9 => Ok(IrOperand::GlobalSymbol(r.u32()?)),
        t => Err(CompileError::InvalidIrPayload(format!(
            "unknown IrOperand tag {t}"
        ))),
    }
}

#[derive(Default)]
struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn exact(&mut self, len: usize) -> Result<&'a [u8], CompileError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| CompileError::InvalidIrPayload("offset overflow".to_owned()))?;
        if end > self.data.len() {
            return Err(CompileError::InvalidIrPayload(
                "unexpected end of IR payload".to_owned(),
            ));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, CompileError> {
        Ok(self.exact(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, CompileError> {
        let b = self.exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, CompileError> {
        let b = self.exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn i64(&mut self) -> Result<i64, CompileError> {
        let b = self.exact(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn str(&mut self) -> Result<String, CompileError> {
        let len = self.u32()? as usize;
        let bytes = self.exact(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|_| CompileError::InvalidIrPayload("invalid UTF-8 string in IR".to_owned()))
    }
}

#[cfg(test)]
mod track1_hecbench_tests {
    use super::*;
    use crate::ptx::parse_ptx;

    fn lower_and_emit(ptx: &str, target: IsaTarget) -> (IrModule, String) {
        let _llvm_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let parsed = parse_ptx(ptx).expect("parse_ptx");
        let ir = lower_ptx_to_ir(&parsed, target).expect("lower_ptx_to_ir");
        let llvm = emit_llvm_ir(&ir, target);
        validate_llvm_ir(&llvm).unwrap_or_else(|e| panic!("invalid LLVM IR: {e}\n{llvm}"));
        (ir, llvm)
    }

    /// Block-local slots must stay single-block allocas: an entry-block init made mem2reg
    /// quadratic and PyTorch FlashAttention kernels took minutes to compile.
    #[test]
    fn only_slots_read_before_a_block_local_write_get_a_zero_init() {
        let (ir, llvm) = lower_and_emit(
            r#"
.version 7.8
.target sm_80
.address_size 64
.visible .entry slots(.param .u64 p) {
    .reg .b64 %rd<2>;
    .reg .b32 %local, %carried, %early, %unused;
    .reg .pred %p;
    ld.param.u64 %rd0, [p];
    mov.u32 %carried, 0;
LOOP:
    ld.global.u32 %local, [%rd0];
    add.u32 %carried, %carried, %local;
    add.u32 %early, %early, 1;
    setp.lt.u32 %p, %carried, 100;
    @%p bra LOOP;
    st.global.u32 [%rd0], %carried;
    ret;
}
"#,
            IsaTarget::Gfx1030,
        );
        let k = &ir.kernels[0];
        let local = k.insts.iter().find_map(|i| match i.op {
            IrOp::Load { dst, .. } => Some(dst),
            _ => None,
        });
        let local = local.expect("global load");
        let first = |pat: String| llvm.find(&pat);
        let slot = |reg: u32| first(format!("  %reg_slot_{reg} = alloca i32"));
        let init = |reg: u32| {
            first(format!(
                "  %reg_slot_{reg} = alloca i32, align 4, addrspace(5)\n  store i32 0, ptr addrspace(5) %reg_slot_{reg},"
            ))
        };
        assert!(slot(local).is_some() && init(local).is_none(), "{llvm}");
        let b32: Vec<u32> = (0..k.reg_types.len() as u32)
            .filter(|&r| r != local && slot(r).is_some())
            .collect();
        // %carried is defined in entry before any branch/label, so only %early needs a zero init.
        // %unused has no slot.
        assert_eq!(b32.iter().filter(|&&r| init(r).is_some()).count(), 1, "{llvm}");
        assert_eq!(b32.len(), 2, "{llvm}");
    }

    #[test]
    fn signed_saturation_and_subword_pack_expand_before_codegen() {
        let ptx = r#".version 8.0
.target sm_80
.address_size 64
.entry sat() {
.reg .b32 %r<4>;
mov.u32 %r0, %tid.x;
add.sat.s32 %r1, %r0, 2147483647;
sub.sat.s32 %r2, %r1, %r0;
cvt.pack.sat.s8.s32.b32 %r0, %r1, %r2, %r0;
cvt.pack.sat.u16.s32 %r3, %r1, %r2;
ret;
}"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx1030);
        assert!(llvm.matches("ashr i32").count() >= 4);
        assert!(llvm.contains("shl i32"));
        assert!(ir.kernels[0].llvm_spans.is_empty());
        crate::compile_tier0_native(&ir, IsaTarget::Gfx1030).unwrap();
    }

    #[test]
    fn bn_local_ptr_inlined_func_propagates_private_space_and_tags_all_targets() {
        let ptx = r#"
.version 7.0
.target sm_80
.address_size 64

.func write_local(.param .b64 ptr_p) {
    .reg .u64 %rd<2>;
    ld.param.u64 %rd0, [ptr_p];
    st.u32 [%rd0], 42;
    ret;
}

.visible .entry bn_test(.param .u64 out_ptr) {
    .local .align 4 .b8 buf[16];
    .reg .u64 %rd<6>;
    .reg .u32 %r<2>;
    mov.u64 %rd0, buf;
    cvta.local.u64 %rd1, %rd0;
    call write_local, (%rd1);
    ld.local.u32 %r0, [buf];
    ld.param.u64 %rd2, [out_ptr];
    cvta.to.global.u64 %rd3, %rd2;
    st.global.u32 [%rd3], %r0;
    cvta.to.local.u64 %rd4, %rd1;
    st.local.u32 [%rd4+4], %r0;
    ld.global.u64 %rd5, [%rd3];
    st.u32 [%rd5], %r0;
    ret;
}
"#;
        let (_ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        // `cvta.local` / `cvta.to.local` must tag/untag with LOCAL_TAG and guard with LOCAL_APERTURE_MIN on gfx942
        assert!(
            llvm.contains(&(LOCAL_TAG as i64).to_string())
                && llvm.contains(&LOCAL_APERTURE_MIN.to_string()),
            "expected LOCAL_TAG and LOCAL_APERTURE_MIN on gfx942:\n{llvm}"
        );
        // Runtime generic pointer must emit tagged private/global branch on gfx942
        assert!(llvm.contains("icmp uge i64"), "expected runtime LOCAL_TAG branch:\n{llvm}");
        assert!(llvm.contains("ptr addrspace(5)"), "expected addrspace(5) access:\n{llvm}");
    }

    #[test]
    fn vec_load_store_and_pure_global_generic_promotion() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64

.visible .entry vec_elem_like(
    .param .align 8 .b8 arr[24]
) {
    .reg .u64 %rd<4>;
    .reg .u32 %r<8>;
    .reg .u16 %h<8>;
    ld.param.u64 %rd0, [arr];
    ld.param.u64 %rd1, [arr+8];
    ld.param.u64 %rd2, [arr+16];
    ld.v4.u32 {%r0, %r1, %r2, %r3}, [%rd0];
    st.v4.u32 [%rd1], {%r0, %r1, %r2, %r3};
    ld.v4.u16 {%h0, %h1, %h2, %h3}, [%rd0+16];
    st.v4.u16 [%rd2+8], {%h0, %h1, %h2, %h3};
    ld.u32 %r4, [%rd0+32];
    ld.u32 %r5, [%rd0+36];
    st.u32 [%rd1+32], %r4;
    st.u32 [%rd1+36], %r5;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert!(
            llvm.contains("load <4 x i32>, ptr addrspace(1)"),
            "expected non-volatile global <4 x i32> vector load:\n{llvm}"
        );
        assert!(
            llvm.contains("align 16"),
            "expected 16-byte alignment on <4 x i32>:\n{llvm}"
        );
        assert!(
            llvm.contains("store <4 x i32>") && llvm.contains("ptr addrspace(1)"),
            "expected non-volatile global <4 x i32> vector store:\n{llvm}"
        );
        assert!(
            llvm.contains("load <4 x i16>, ptr addrspace(1)") && llvm.contains("align 8"),
            "expected non-volatile global <4 x i16> align 8 vector load:\n{llvm}"
        );
        assert!(
            llvm.contains("store <4 x i16>") && llvm.contains("align 8"),
            "expected non-volatile global <4 x i16> align 8 vector store:\n{llvm}"
        );
        assert!(
            !llvm.contains("load volatile <4 x"),
            "VecLoad must not emit volatile:\n{llvm}"
        );
        assert!(
            !llvm.contains("store volatile <4 x"),
            "VecStore must not emit volatile:\n{llvm}"
        );
        assert!(
            !llvm.contains("fence syncscope(\"agent\")"),
            "VecLoad/VecStore must not emit agent fences:\n{llvm}"
        );
        assert!(
            llvm.contains("getelementptr i8, ptr addrspace(1)"),
            "expected GEP over inttoptr for constant byte offset:\n{llvm}"
        );
        let bytes = ir.to_bytes();
        let rt = IrModule::from_bytes(&bytes).expect("VecLoad/VecStore IR round-trip");
        assert_eq!(rt.kernels[0].llvm_spans, ir.kernels[0].llvm_spans);
        assert!(
            kernel_has_pure_global_generic(&ir.kernels[0], false),
            "expected pure global generic eligibility"
        );
        let ptx_sh = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry with_shared(.param .u64 out_p) {
    .shared .align 4 .b8 smem[64];
    .reg .u64 %rd<2>;
    .reg .u32 %r<2>;
    ld.param.u64 %rd0, [out_p];
    ld.u32 %r0, [%rd0];
    st.shared.u32 [smem], %r0;
    ld.shared.u32 %r1, [smem];
    st.u32 [%rd0], %r1;
    ret;
}
"#;
        let (ir_sh, _) = lower_and_emit(ptx_sh, IsaTarget::Gfx942);
        assert!(
            !kernel_has_pure_global_generic(&ir_sh.kernels[0], false),
            "kernel with .shared must not promote generic -> global"
        );
    }

    #[test]
    fn pure_global_generic_allows_nonescaped_local_and_rejects_escaped_or_generic_local() {
        let ptx_nonescaped = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry nonescaped_local(.param .u64 in_p, .param .u64 out_p) {
    .local .align 4 .b8 tmp[16];
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    ld.param.u64 %rd0, [in_p];
    ld.param.u64 %rd1, [out_p];
    mov.u64 %rd2, tmp;
    add.u64 %rd2, %rd2, 4;
    ld.u32 %r0, [%rd0];
    st.local.u32 [%rd2], %r0;
    ld.local.u32 %r1, [%rd2];
    st.u32 [%rd1], %r1;
    ret;
}
"#;
        let (ir_ok, llvm_ok) = lower_and_emit(ptx_nonescaped, IsaTarget::Gfx942);
        assert!(ir_ok.kernels[0].private_bytes > 0);
        assert!(
            kernel_has_pure_global_generic(&ir_ok.kernels[0], false),
            "non-escaped .local should allow pure-global generic promotion"
        );
        assert!(
            llvm_ok.contains("addrspace(1)") && llvm_ok.contains("addrspace(5)"),
            "expected addrspace(1) for generic and addrspace(5) for .local:\n{llvm_ok}"
        );

        let ptx_escaped = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry escaped_local(.param .u64 out_p) {
    .local .align 4 .b8 tmp[16];
    .reg .u64 %rd<3>;
    .reg .u32 %r<2>;
    ld.param.u64 %rd0, [out_p];
    cvta.local.u64 %rd1, tmp;
    ld.u32 %r0, [%rd1];
    st.u32 [%rd0], %r0;
    ret;
}
"#;
        let (ir_esc, _) = lower_and_emit(ptx_escaped, IsaTarget::Gfx942);
        assert!(has_escaped_local_ptr(&ir_esc.kernels[0]));
        assert!(
            !kernel_has_pure_global_generic(&ir_esc.kernels[0], true),
            "cvta.local must reject pure-global generic promotion"
        );

        // Local offset passed to an untyped generic `ld` (no `.local` modifier) must be rejected.
        let mut fake_generic_local = ir_ok.kernels[0].clone();
        let mut changed_one = false;
        for inst in &mut fake_generic_local.insts {
            if let IrOp::Load { space, .. } = &mut inst.op {
                if *space == AddressSpace::Private {
                    *space = AddressSpace::Generic;
                    changed_one = true;
                }
            }
        }
        assert!(changed_one);
        assert!(
            !kernel_has_pure_global_generic(&fake_generic_local, false),
            "tainted local pointer used in generic load must reject promotion"
        );
    }

    #[test]
    fn f16_and_bf16_scalar_ops_and_b16_unary_math_emit_valid_ir() {
        let ptx = r#"
.version 7.0
.target sm_80
.address_size 64

.visible .entry fp16_bf16_k(.param .u64 out_p) {
    .reg .b16 %h<8>;
    .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [out_p];
    cvta.to.global.u64 %rd1, %rd0;
    ld.global.b16 %h0, [%rd1];
    ld.global.b16 %h1, [%rd1+2];
    ld.global.b16 %h2, [%rd1+4];
    fma.rn.f16 %h3, %h0, %h1, %h2;
    abs.f16 %h3, %h3;
    min.f16 %h3, %h3, %h0;
    max.f16 %h3, %h3, %h1;
    ex2.approx.f16 %h4, %h3;
    lg2.approx.f16 %h4, %h4;
    rcp.approx.f16 %h4, %h4;
    fma.rn.bf16 %h5, %h0, %h1, %h2;
    abs.bf16 %h5, %h5;
    min.bf16 %h5, %h5, %h0;
    max.bf16 %h5, %h5, %h1;
    st.global.b16 [%rd1+6], %h4;
    st.global.b16 [%rd1+8], %h5;
    ret;
}
"#;
        let (_ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert!(llvm.contains("@llvm.fma.f16"), "missing @llvm.fma.f16:\n{llvm}");
        assert!(llvm.contains("@llvm.fabs.f16"), "missing @llvm.fabs.f16:\n{llvm}");
        assert!(llvm.contains("@llvm.minnum.f16"), "missing @llvm.minnum.f16:\n{llvm}");
        assert!(llvm.contains("@llvm.maxnum.f16"), "missing @llvm.maxnum.f16:\n{llvm}");
        assert!(llvm.contains("fpext bfloat"), "missing bf16 fpext:\n{llvm}");
        assert!(llvm.contains("fptrunc float"), "missing fptrunc:\n{llvm}");
        assert!(!llvm.contains("; fallback coerce"), "unexpected fallback coerce:\n{llvm}");
    }

    #[test]
    fn activemask_match_sync_and_testp_lower_and_validate() {
        let ptx = r#"
.version 7.0
.target sm_80
.address_size 64

.visible .entry warp_and_testp(.param .u64 out_p, .param .f32 xf, .param .f64 xd) {
    .reg .u32 %r<8>;
    .reg .u64 %rd<4>;
    .reg .f32 %f0;
    .reg .f64 %d0;
    .reg .pred %p<14>;
    ld.param.u64 %rd0, [out_p];
    cvta.to.global.u64 %rd1, %rd0;
    ld.param.f32 %f0, [xf];
    ld.param.f64 %d0, [xd];
    activemask.b32 %r0;
    match.any.sync.b32 %r1, %r0, 0xffffffff;
    match.any.sync.b64 %r2, %rd1, 0xffffffff;
    match.all.sync.b32 %r3|%p0, %r0, 0xffffffff;
    match.all.sync.b64 _|%p1, %rd1, 0xffffffff;
    testp.finite.f32 %p2, %f0;
    testp.infinite.f32 %p3, %f0;
    testp.number.f32 %p4, %f0;
    testp.notanumber.f32 %p5, %f0;
    testp.normal.f32 %p6, %f0;
    testp.subnormal.f32 %p7, %f0;
    testp.finite.f64 %p8, %d0;
    testp.infinite.f64 %p9, %d0;
    testp.number.f64 %p10, %d0;
    testp.notanumber.f64 %p11, %d0;
    testp.normal.f64 %p12, %d0;
    testp.subnormal.f64 %p13, %d0;
    add.u32 %r4, %r1, %r2;
    add.u32 %r4, %r4, %r3;
    selp.u32 %r5, 1, 0, %p1;
    add.u32 %r4, %r4, %r5;
    st.global.u32 [%rd1], %r4;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert_eq!(ir.kernels[0].wave_mode, WaveMode::EmulatedWave32OnWave64);
        assert!(llvm.contains("@llvm.amdgcn.ds.bpermute"), "missing bpermute:\n{llvm}");
        assert!(llvm.contains("@llvm.amdgcn.ballot.i64"), "missing ballot.i64:\n{llvm}");
        assert!(llvm.contains("@llvm.ctlz.i32"), "missing ctlz.i32:\n{llvm}");
        assert!(llvm.contains("@llvm.bitreverse.i32"), "missing bitreverse.i32:\n{llvm}");
        // AMDAIR05 serialization roundtrip
        let roundtrip = IrModule::from_bytes(&ir.to_bytes()).expect("IR roundtrip");
        assert_eq!(roundtrip.kernels[0].insts.len(), ir.kernels[0].insts.len());
    }

    #[test]
    fn cdna_mma_sync_m16n8k16_merges_subwarps_into_single_output_gather() {
        let _llvm_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        if !crate::cache::tier1_has_external_llvm() {
            return;
        }
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry mma_f16_k(.param .u64 out_ptr) {
    .reg .u64 %rd<2>;
    .reg .b32 %r<6>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, 1;
    mov.u32 %r1, 2;
    mov.u32 %r2, 3;
    mov.u32 %r3, 4;
    mov.u32 %r4, 5;
    mov.u32 %r5, 6;
    mov.f32 %f0, 0.0;
    mov.f32 %f1, 0.0;
    mov.f32 %f2, 0.0;
    mov.f32 %f3, 0.0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f4,%f5,%f6,%f7}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f0,%f1,%f2,%f3};
    st.global.f32 [%rd0], %f4;
    ret;
}
"#;
        let (_ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        let hw_part = llvm.split("mma_fb").next().unwrap_or(&llvm);
        let bpermute_calls = hw_part.matches("call i32 @llvm.amdgcn.ds.bpermute(").count();
        assert!(
            hw_part.contains("@llvm.amdgcn.mfma.f32.16x16x16f16"),
            "missing MFMA intrinsic:\n{hw_part}"
        );
        assert!(
            bpermute_calls <= 40,
            "expected <= 40 ds.bpermute calls in CDNA m16n8k16 HW path (down from 56), got {bpermute_calls}"
        );
    }

    #[test]
    fn tier1_codegen_perf_invariants() {
        let lds_only_ptx = r#"
.version 7.0
.target sm_80
.address_size 64

.visible .entry lds_only_k(.param .u64 out_p) {
    .shared .align 4 .b8 smem[64];
    .local .align 4 .b8 cnt[16];
    .reg .u64 %rd<4>;
    .reg .u32 %r<8>;
    .reg .f32 %f<8>;
    .reg .pred %p<2>;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %nctaid.x;
    st.local.u64 [cnt], 0;
    st.local.u32 [cnt+8], 0;
    st.shared.u32 [smem], %r0;
    atom.shared.add.f32 %f0, [smem+4], 1.0;
    bar.warp.sync 0xffffffff;
    bar.sync 0;
    setp.lt.u32 %p0, %r0, 16;
    @%p0 add.u32 %r3, %r1, %r2;
    @%p0 add.u32 %r4, %r3, 1;
    @%p0 add.u32 %r5, %r4, 2;
    div.rn.f32 %f1, %f0, 3.0;
    rcp.approx.f32 %f2, %f1;
    sqrt.approx.f32 %f3, %f2;
    ex2.approx.f32 %f4, %f3;
    lg2.approx.f32 %f5, %f4;
    sin.approx.f32 %f6, %f5;
    cos.approx.f32 %f7, %f6;
    ld.param.u64 %rd0, [out_p];
    cvta.to.global.u64 %rd1, %rd0;
    st.global.f32 [%rd1], %f7;
    ret;
}
"#;
        let (_ir, llvm) = lower_and_emit(lds_only_ptx, IsaTarget::Gfx942);
        // bar.warp must NOT emit agent seq_cst
        assert!(!llvm.contains("fence syncscope(\"agent\") seq_cst"), "bar.warp emitted agent fence:\n{llvm}");
        assert!(llvm.contains("fence syncscope(\"singlethread\") seq_cst"), "expected singlethread fence:\n{llvm}");
        // LDS-only barrier (no global load) uses singlethread fences
        assert!(!llvm.contains("fence syncscope(\"workgroup\") release"), "LDS-only barrier emitted workgroup release:\n{llvm}");
        // Shared addrspace(3) uses non-inbounds GEP, no ptrtoint/inttoptr
        assert!(llvm.contains("getelementptr i8, ptr addrspace(3) @__amda_lds_"), "expected shared GEP:\n{llvm}");
        assert!(!llvm.contains("to ptr addrspace(3)"), "unexpected shared inttoptr:\n{llvm}");
        // Global single-param GEP provenance
        assert!(llvm.contains("%__amda_base_i64_0 = ptrtoint ptr addrspace(1) %arg_out_p to i64"), "expected base_i64:\n{llvm}");
        assert!(llvm.contains("getelementptr i8, ptr addrspace(1) %arg_out_p, i64"), "expected global GEP:\n{llvm}");
        // Shared F32 atomic add gets !amdgpu.ignore.denormal.mode !0
        assert!(llvm.contains("!amdgpu.ignore.denormal.mode !0"), "expected ignore.denormal.mode:\n{llvm}");
        // Predicate coalescing: 3 consecutive `@%p0` instructions -> 1 diamond block per emitted fn
        let base_fn = llvm
            .split_once("define amdgpu_kernel void @lds_only_k(")
            .expect("base fn")
            .1
            .split_once("\n}\n")
            .expect("base fn end")
            .0;
        assert_eq!(
            base_fn.matches("\nbb_pred_then_").count(),
            1,
            "expected 1 coalesced pred block:\n{base_fn}"
        );
        // dispatch.ptr() loads get !invariant.load !0
        assert!(llvm.contains("!invariant.load !0"), "expected !invariant.load !0:\n{llvm}");
        // Fast-math flags on F32 math
        assert!(llvm.contains("fdiv arcp afn float"), "expected fdiv arcp afn:\n{llvm}");
        assert!(llvm.contains("call afn float @llvm.sqrt.f32"), "expected afn sqrt:\n{llvm}");
        assert!(llvm.contains("call afn float @llvm.exp2.f32"), "expected afn exp2:\n{llvm}");
        assert!(llvm.contains("call afn float @llvm.log2.f32"), "expected afn log2:\n{llvm}");
        assert!(llvm.contains("call afn float @llvm.sin.f32"), "expected afn sin:\n{llvm}");
        assert!(llvm.contains("call afn float @llvm.cos.f32"), "expected afn cos:\n{llvm}");
        // Small <= 32B .local array without generic addressing promotes to `<16 x i8>` SSA vector
        assert!(
            llvm.contains("%__amda_local = alloca <16 x i8>, align 16, addrspace(5)")
                && llvm.contains("insertelement <16 x i8>"),
            "expected `<16 x i8>` SSA vector promotion for small .local array:\n{llvm}"
        );
        // Helpers use #5 with alwaysinline and target-cpu/target-features
        assert!(llvm.contains("define internal float @__amda_rsqrt_f32(float %x) #5"), "expected helper attr #5:\n{llvm}");
        assert!(llvm.contains("attributes #5 = { alwaysinline"), "expected alwaysinline on #5:\n{llvm}");
        assert!(llvm.contains("\"target-cpu\"=\"gfx942\""), "expected target-cpu on #5:\n{llvm}");

        // Global load + global store + barrier MUST retain workgroup release/acquire fences
        let rw_bar_ptx = r#"
.version 7.0
.target sm_80
.address_size 64

.visible .entry rw_bar_k(.param .u64 p) {
    .reg .u64 %rd<3>;
    .reg .u32 %r0;
    ld.param.u64 %rd0, [p];
    cvta.to.global.u64 %rd1, %rd0;
    ld.global.u32 %r0, [%rd1];
    bar.sync 0;
    st.global.u32 [%rd1+4], %r0;
    membar.cta;
    ret;
}
"#;
        let (_ir2, llvm2) = lower_and_emit(rw_bar_ptx, IsaTarget::Gfx942);
        assert!(llvm2.contains("fence syncscope(\"workgroup\") release"), "expected workgroup release:\n{llvm2}");
        assert!(llvm2.contains("fence syncscope(\"workgroup\") acquire"), "expected workgroup acquire:\n{llvm2}");
        assert!(llvm2.contains("fence syncscope(\"workgroup\") acq_rel"), "expected membar.cta acq_rel:\n{llvm2}");
    }

    #[test]
    fn warp_sz_constant_and_underscore_sinks_in_shfl_and_vote_lower_cleanly() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64

.visible .entry aa_levmar_k(.param .u64 out_p) {
    .reg .pred %p<4>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [out_p];
    cvta.to.global.u64 %rd1, %rd0;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, WARP_SZ;
    mov.s32 %r2, WARP_SZ-1;
    rem.u32 %r3, %r0, %r1;
    and.b32 %r4, %r0, %r2;
    shfl.sync.bfly.b32 _|%p1, %r3, 1, 0x1f, 0xffffffff;
    shfl.sync.down.b32 _, %r4, 1, 0x1f, 0xffffffff;
    vote.sync.ballot.b32 _, %p1, 0xffffffff;
    vote.sync.any.pred _, %p1, 0xffffffff;
    selp.u32 %r5, %r1, 0, %p1;
    add.u32 %r6, %r5, %r4;
    st.global.u32 [%rd1], %r6;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert_eq!(ir.kernels.len(), 1);
        assert!(
            ir.kernels[0].insts.iter().any(|i| matches!(
                i.op,
                IrOp::Mov {
                    src: IrOperand::ImmU64(32),
                    ..
                }
            )),
            "expected WARP_SZ -> ImmU64(32)"
        );
        assert!(
            ir.kernels[0].insts.iter().any(|i| matches!(
                i.op,
                IrOp::Mov {
                    src: IrOperand::ImmI64(31),
                    ..
                }
            )),
            "expected WARP_SZ-1 -> ImmI64(31)"
        );
        validate_llvm_ir(&llvm).expect("WARP_SZ + sink shfl/vote LLVM IR must validate");
    }

    #[test]
    fn wide_bit_controls_use_low_byte_and_native_round_precedes_cvt() {
        let ptx = r#".version 8.0
.target sm_80
.address_size 64
.entry fields() {
.reg .b64 %d<2>;
.reg .b32 %r;
.reg .f32 %f;
bfe.s64 %d0, %d1, 303, 291;
bfi.b64 %d1, %d0, %d1, 4, 294;
cvt.rni.s32.f32 %r, %f;
ret;
}"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx1030);
        assert!(llvm
            .lines()
            .any(|l| l.contains("ashr i64") && l.ends_with(", 47")));
        crate::compile_tier0_native(&ir, IsaTarget::Gfx1030).unwrap();
        let (ir, _) = lower_and_emit(
            &ptx.replace("bfe.s64 %d0, %d1, 303, 291;", ""),
            IsaTarget::Gfx1030,
        );
        let asm = crate::compile_tier0_native(&ir, IsaTarget::Gfx1030)
            .unwrap()
            .full_disasm;
        assert!(asm.find("v_rndne_f32").unwrap() < asm.find("v_cvt_i32_f32").unwrap());
    }

    #[test]
    fn predicated_rounding_wide_nan_and_fp8_subnormals() {
        let ptx = r#".version 8.0
.target sm_90
.address_size 64
.entry convert() {
.reg .pred %p;
.reg .f32 %f;
.reg .b16 %h;
.reg .b32 %r;
.reg .b64 %d;
@%p cvt.rmi.u64.f32 %d, %f;
cvt.rni.s16.f32 %h, %f;
cvt.rn.f16x2.e4m3x2 %r, %h;
ret;
}"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx1030);
        assert!(llvm.contains("call float @llvm.floor.f32"));
        assert!(llvm.contains("call i64 @llvm.fptoui.sat.i64.f32"));
        assert!(llvm.contains("i64 9223372036854775808"));
        assert!(!llvm.contains("call i16 @llvm.fptosi.sat.i16.f32"));
        assert!(llvm.contains("float -32768.0"));
        assert!(llvm.contains("float 32767.0"));
        assert!(llvm.contains("call i32 @llvm.fptosi.sat.i32.f32"));
        let table = u64::from_le_bytes([0, 0x18, 0x1c, 0x1e, 0x20, 0x21, 0x22, 0x23]);
        assert!(llvm.contains(&format!("lshr i64 {table},")));
        // FP8 pairs already require LLVM on main. The scalar subset must
        // still compile directly without a toolchain.
        assert!(crate::compile_tier0_native(&ir, IsaTarget::Gfx1030).is_err());
        let scalar = ptx.replace("cvt.rn.f16x2.e4m3x2 %r, %h;", "");
        let (ir, _) = lower_and_emit(&scalar, IsaTarget::Gfx1030);
        crate::compile_tier0_native(&ir, IsaTarget::Gfx1030).unwrap();
        let invalid = parse_ptx(&ptx.replace("rmi.u64", "rm.u64")).unwrap();
        assert!(lower_ptx_to_ir(&invalid, IsaTarget::Gfx1030).is_err());
    }

    #[test]
    fn saturating_fptosi_fptoui_and_signed_offset_local_aperture_guard() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64

.visible .entry bn_sat_local_k(.param .u64 out_p, .param .f32 big_neg) {
    .local .align 4 .b8 scratch[16];
    .reg .u64 %rd<6>;
    .reg .u32 %r<4>;
    .reg .s32 %s<2>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [out_p];
    ld.param.f32 %f0, [big_neg];
    cvt.rzi.s32.f32 %s0, %f0;
    cvt.rzi.u32.f32 %r0, %f0;
    mov.u64 %rd1, scratch;
    cvta.local.u64 %rd2, %rd1;
    add.s64 %rd3, %rd2, -16;
    st.u32 [%rd3+16], %r0;
    cvta.to.local.u64 %rd4, %rd3;
    ld.local.u32 %r1, [%rd4+16];
    cvta.to.global.u64 %rd5, %rd0;
    add.s32 %s1, %s0, %r1;
    st.global.s32 [%rd5], %s1;
    ret;
}
"#;
        let (_ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert!(
            llvm.contains("call i32 @llvm.fptosi.sat.i32.f32(float "),
            "expected saturating @llvm.fptosi.sat.i32.f32:\n{llvm}"
        );
        assert!(
            llvm.contains("call i32 @llvm.fptoui.sat.i32.f32(float "),
            "expected saturating @llvm.fptoui.sat.i32.f32:\n{llvm}"
        );
        assert!(
            !llvm.contains(" = fptosi ") && !llvm.contains(" = fptoui "),
            "must not emit raw poison-producing fptosi/fptoui:\n{llvm}"
        );
        assert!(
            llvm.contains("icmp uge i64 %t") && llvm.contains(&LOCAL_APERTURE_MIN.to_string()),
            "expected LOCAL_APERTURE_MIN guard on effective address:\n{llvm}"
        );
        validate_llvm_ir(&llvm).expect("bn saturating cvt + local aperture IR must validate");
    }

    #[test]
    fn sequential_inline_ptx_calls_reuse_local_frame_and_emit_wg256_companion() {
        let mut body = String::from(
            r#"
.version 8.0
.target sm_80
.address_size 64

.func (.param .f64 rv) leaf_helper(.param .f64 x) {
    .local .align 8 .b8 leaf_buf[16];
    .reg .f64 %fd<3>;
    ld.param.f64 %fd0, [x];
    st.local.f64 [leaf_buf], %fd0;
    ld.local.f64 %fd1, [leaf_buf];
    st.param.f64 [rv], %fd1;
    ret;
}

.func (.param .f64 rv) trig_slowpath(.param .f64 x) {
    .local .align 8 .b8 slow_buf[40];
    .reg .f64 %fd<4>;
    ld.param.f64 %fd0, [x];
    st.local.f64 [slow_buf], %fd0;
    {
        .param .f64 p0;
        .param .f64 r0;
        st.param.f64 [p0], %fd0;
        call.uni (r0), leaf_helper, (p0);
        ld.param.f64 %fd1, [r0];
    }
    ld.local.f64 %fd2, [slow_buf];
    add.f64 %fd3, %fd1, %fd2;
    st.param.f64 [rv], %fd3;
    ret;
}

.visible .entry heavy_fft_like(.param .u64 ptr) {
    .shared .align 8 .b8 smem[128];
    .reg .u64 %rd<3>;
    .reg .u32 %r<2>;
    .reg .f64 %fd<220>;
    ld.param.u64 %rd0, [ptr];
    cvta.to.global.u64 %rd1, %rd0;
    mov.u32 %r0, %tid.x;
    ld.global.f64 %fd0, [%rd1];
"#,
        );
        for idx in 0..20usize {
            let next = idx + 1;
            let _ = writeln!(
                body,
                "    {{ .param .f64 a; .param .f64 b; st.param.f64 [a], %fd{idx}; call.uni (b), trig_slowpath, (a); ld.param.f64 %fd{next}, [b]; }}"
            );
        }
        for idx in 21..210usize {
            let prev = idx - 1;
            let _ = writeln!(body, "    add.f64 %fd{idx}, %fd{prev}, %fd0;");
        }
        body.push_str(
            "    st.shared.f64 [smem], %fd209;\n    bar.sync 0;\n    ld.shared.f64 %fd210, [smem];\n    st.global.f64 [%rd1], %fd210;\n    ret;\n}\n",
        );

        let (ir, llvm) = lower_and_emit(&body, IsaTarget::Gfx942);
        let k = &ir.kernels[0];
        // trig_slowpath (48B aligned) + nested leaf_helper (16B aligned) = 64B high-water mark,
        // reused across all 20 sequential calls (instead of 20 * 64 = 1280B).
        assert_eq!(
            k.private_bytes, 64,
            "sequential inline_ptx_call frames must reuse .local offsets while stacking nested calls"
        );
        assert!(is_wg256_companion_eligible(k, IsaTarget::Gfx942));
        assert!(
            llvm.contains(&format!(
                "define amdgpu_kernel void @heavy_fft_like{WG256_SUFFIX}("
            )),
            "expected __amda_wg256 companion kernel:\n{llvm}"
        );
        assert!(
            llvm.contains(&format!(
                "@__amda_lds_heavy_fft_like{WG256_SUFFIX} = internal addrspace(3) global [128 x i8]"
            )),
            "expected dedicated LDS symbol for __amda_wg256 companion:\n{llvm}"
        );
        assert!(
            llvm.contains("\"amdgpu-flat-work-group-size\"=\"1,256\""),
            "expected 1,256 flat-work-group-size attribute:\n{llvm}"
        );
        validate_llvm_ir(&llvm).expect("__amda_wg256 companion LLVM IR must validate");
    }

    #[test]
    fn ptx_managed_global_emits_writable_addrspace1_and_roundtrips() {
        let src = r#"
.version 7.8
.target sm_80
.address_size 64

.visible .global .attribute(.managed) .align 4 .u32 g_counter = 7;
.global .align 8 .attribute(.managed) .u64 g_ptr;
.global .attribute(.managed, .unified(0, 1)) .u32 g_uni[4];
.global .attribute(.unified(0, 1)) .u32 g_non_managed = 3;

.visible .entry bump_managed(.param .u64 out_ptr) {
    .reg .b64 %rd<2>;
    .reg .u32 %r<2>;
    ld.param.u64 %rd0, [out_ptr];
    ld.global.u32 %r0, [g_counter];
    add.u32 %r1, %r0, 1;
    st.global.u32 [g_counter], %r1;
    cvta.to.global.u64 %rd1, %rd0;
    st.global.u32 [%rd1], %r1;
    ret;
}
"#;
        let parsed = crate::ptx::parse_ptx(src).expect("parse managed PTX");
        let managed: Vec<&str> = parsed
            .const_decls
            .iter()
            .filter(|d| d.is_managed)
            .map(|d| d.name.as_str())
            .collect();
        assert_eq!(managed, vec!["g_counter", "g_ptr", "g_uni"]);
        assert!(parsed
            .const_decls
            .iter()
            .any(|d| d.name == "g_non_managed" && !d.is_managed));

        let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("lower managed PTX");
        let k = &ir.kernels[0];
        assert_eq!(k.global_vars.len(), 3);
        assert!(k.global_vars[0].is_managed);
        assert_eq!(k.global_vars[0].init_bytes, 7u32.to_le_bytes().to_vec());

        // AMDAIR06 serialization round-trip
        let bytes = ir.to_bytes();
        assert_eq!(&bytes[..8], b"AMDAIR06");
        let decoded = IrModule::from_bytes(&bytes).expect("decode AMDAIR06");
        assert_eq!(decoded, ir);

        // Tier-1 LLVM IR emits writable addrspace(1) globals (not constant addrspace(4))
        let llvm = emit_llvm_ir(&ir, IsaTarget::Gfx942);
        assert!(
            llvm.contains("@g_counter = addrspace(1) global [4 x i8] [i8 7, i8 0, i8 0, i8 0], align 4"),
            "missing writable managed global definition:\n{llvm}"
        );
        assert!(
            llvm.contains("@g_ptr = addrspace(1) global [8 x i8] zeroinitializer, align 8"),
            "missing zero-init managed global:\n{llvm}"
        );
        assert!(
            llvm.contains("getelementptr i8, ptr addrspace(1) @g_counter, i64 0"),
            "expected addrspace(1) GEP against managed global:\n{llvm}"
        );
        validate_llvm_ir(&llvm).expect("managed global LLVM IR must validate");

        // Tier 0 rejects managed globals cleanly instead of emitting bogus offsets.
        let tier0_err = crate::backend::amdgpu_isa::compile_tier0_native(&ir, IsaTarget::Gfx942)
            .expect_err("Tier 0 must reject managed globals cleanly");
        assert!(
            tier0_err.to_string().contains("Tier 1"),
            "unexpected Tier 0 error: {tier0_err}"
        );
    }

    #[test]
    fn ptx_recursive_and_mutually_recursive_funcs_lower_without_stack_overflow() {
        let src = r#"
.version 7.8
.target sm_80
.address_size 64

.func (.reg .u32 %r_out) fact(.reg .u32 %r_n) {
    .reg .pred %p0;
    .reg .u32 %r_m1, %r_sub;
    setp.le.u32 %p0, %r_n, 1;
    @%p0 bra L_BASE;
    sub.u32 %r_m1, %r_n, 1;
    call.uni (%r_sub), fact, (%r_m1);
    mul.lo.u32 %r_out, %r_n, %r_sub;
    ret;
L_BASE:
    mov.u32 %r_out, 1;
    ret;
}

.func (.reg .u32 %r_e) is_even(.reg .u32 %r_n) {
    .reg .pred %p0;
    .reg .u32 %r_m1;
    setp.eq.u32 %p0, %r_n, 0;
    @%p0 bra E_ZERO;
    sub.u32 %r_m1, %r_n, 1;
    call.uni (%r_e), is_odd, (%r_m1);
    ret;
E_ZERO:
    mov.u32 %r_e, 1;
    ret;
}

.func (.reg .u32 %r_o) is_odd(.reg .u32 %r_n) {
    .reg .pred %p0;
    .reg .u32 %r_m1;
    setp.eq.u32 %p0, %r_n, 0;
    @%p0 bra O_ZERO;
    sub.u32 %r_m1, %r_n, 1;
    call.uni (%r_o), is_even, (%r_m1);
    ret;
O_ZERO:
    mov.u32 %r_o, 0;
    ret;
}

.visible .entry rec_entry(.param .u64 out_ptr, .param .u32 n) {
    .reg .b64 %rd<2>;
    .reg .u32 %r<4>;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r0, [n];
    call.uni (%r1), fact, (%r0);
    call.uni (%r2), is_even, (%r0);
    add.u32 %r3, %r1, %r2;
    cvta.to.global.u64 %rd1, %rd0;
    st.global.u32 [%rd1], %r3;
    ret;
}
"#;
        let parsed = crate::ptx::parse_ptx(src).expect("parse recursive PTX");
        let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("lower recursive PTX");
        let k = &ir.kernels[0];
        let fn_names: Vec<&str> = k.funcs.iter().map(|f| f.name.as_str()).collect();
        assert!(fn_names.contains(&"fact"), "missing fact in {fn_names:?}");
        assert!(fn_names.contains(&"is_even"), "missing is_even in {fn_names:?}");
        assert!(fn_names.contains(&"is_odd"), "missing is_odd in {fn_names:?}");

        // AMDAIR06 round-trip preserves recursive functions and `IrOp::Call`.
        let bytes = ir.to_bytes();
        assert_eq!(&bytes[..8], b"AMDAIR06");
        let decoded = IrModule::from_bytes(&bytes).expect("decode AMDAIR06 recursive IR");
        assert_eq!(decoded, ir);

        // Tier-1 LLVM IR emits `noinline` device functions and `call` instructions.
        let llvm = emit_llvm_ir(&ir, IsaTarget::Gfx942);
        assert!(
            llvm.contains("define internal i32 @__amda_fn_fact(i32 %arg_p0)"),
            "missing LLVM def for fact:\n{llvm}"
        );
        assert!(
            llvm.contains("define internal i32 @__amda_fn_is_even(i32 %arg_p0)"),
            "missing LLVM def for is_even:\n{llvm}"
        );
        assert!(
            llvm.contains("define internal i32 @__amda_fn_is_odd(i32 %arg_p0)"),
            "missing LLVM def for is_odd:\n{llvm}"
        );
        assert!(
            llvm.contains("noinline nounwind"),
            "recursive functions must carry noinline:\n{llvm}"
        );
        assert!(
            llvm.contains("call i32 @__amda_fn_fact("),
            "missing call to fact:\n{llvm}"
        );
        validate_llvm_ir(&llvm).expect("recursive .func LLVM IR must validate");

        // Tier 0 returns a clear error instead of panicking or overflowing.
        let tier0_err = crate::backend::amdgpu_isa::compile_tier0_native(&ir, IsaTarget::Gfx942)
            .expect_err("Tier 0 must reject recursive .func calls cleanly");
        assert!(
            tier0_err.to_string().contains("recursive"),
            "unexpected Tier 0 error: {tier0_err}"
        );
    }

    #[test]
    fn unescaped_local_promotes_to_vgpr_vec_even_with_generic_global_load() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry ent_like(.param .u64 out_p, .param .u64 in_p) {
    .local .align 4 .b8 count[16];
    .reg .u64 %rd<6>;
    .reg .u32 %r<4>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [out_p];
    ld.param.u64 %rd1, [in_p];
    mov.u32 %r0, %tid.x;
    and.b32 %r1, %r0, 15;
    mul.wide.u32 %rd2, %r1, 1;
    add.u64 %rd3, %rd1, %rd2;
    ld.u8 %r2, [%rd3];
    mov.u64 %rd4, count;
    add.u64 %rd5, %rd4, %rd2;
    st.local.u8 [%rd5], %r2;
    ld.local.u8 %r3, [%rd5];
    cvt.rn.f32.u32 %f0, %r3;
    st.f32 [%rd0], %f0;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        let k = &ir.kernels[0];
        assert_eq!(local_ssa_vector_bytes(k), Some(16));
        assert!(!has_escaped_local_ptr(k));
        assert!(
            llvm.contains("%__amda_local = alloca <16 x i8>, align 16, addrspace(5)"),
            "expected <16 x i8> VGPR-promotable local alloca:\n{llvm}"
        );
        assert!(
            !llvm.contains(&LOCAL_APERTURE_MIN.to_string()),
            "unescaped .local must not emit LOCAL_APERTURE_MIN diamond:\n{llvm}"
        );
        validate_llvm_ir(&llvm).expect("unescaped local LLVM IR must validate");
    }

    #[test]
    fn fp64_heavy_kernel_triggers_wg256_companion_by_vgpr_slots() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry fft_fp64_like(.param .u64 ptr) {
    .reg .f64 %fd<100>;
    .reg .u64 %rd<4>;
    ld.param.u64 %rd0, [ptr];
    ld.global.f64 %fd0, [%rd0];
    add.f64 %fd1, %fd0, %fd0;
    st.global.f64 [%rd0], %fd1;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        let k = &ir.kernels[0];
        assert!(
            k.reg_types.len() < 192,
            "test assumes < 192 logical regs (got {})",
            k.reg_types.len()
        );
        assert!(
            is_wg256_companion_eligible(k, IsaTarget::Gfx942),
            "FP64-heavy kernel should trigger __amda_wg256 by 32-bit VGPR slots"
        );
        assert!(
            llvm.contains(&format!("define amdgpu_kernel void @fft_fp64_like{WG256_SUFFIX}(")),
            "expected __amda_wg256 companion kernel:\n{llvm}"
        );
        validate_llvm_ir(&llvm).expect("FP64 __amda_wg256 LLVM IR must validate");
    }

    #[test]
    fn issue230_ptx90_v8_struct_retval_fp8_sp_dp2a_isspacep_and_entry_isolation() {
        let ptx = r#"
.version 9.0
.target sm_120
.address_size 64
.extern .func cudaGraphSetConditional (.param .b64 h, .param .b32 v);

.func (.param .align 16 .b8 func_retval0[64]) make_tile(.param .align 16 .b8 arg0[32]) {
    .reg .f32 %f<5>;
    .reg .b64 %rd<3>;
    ld.param.v2.b64 {%rd1, %rd2}, [arg0+0];
    mov.f32 %f1, 0f3F800000;
    mov.f32 %f2, 0f40000000;
    mov.f32 %f3, 0f40400000;
    mov.f32 %f4, 0f40800000;
    st.param.v2.b64 [func_retval0+0], {%rd1, %rd2};
    st.param.v4.f32 [func_retval0+16], {%f1, %f2, %f3, %f4};
    ret;
}

.visible .entry canary_portable_ops(.param .u64 p_in, .param .u64 p_out) {
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .f32 %f<16>;
    .reg .b64 %rd<10>;
    .local .align 16 .b8 lbuf[32];
    .shared .align 16 .b8 sbuf[128];

    setmaxnreg.inc.sync.aligned.u32 128;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];

    // Vectorized v8 global load + store (CUDA 13 ATen vectorized_elementwise_kernel<8>)
    ld.global.v8.u32 {%r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7}, [%rd1];
    st.global.v8.u32 [%rd2], {%r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7};

    // Struct .param argument & 64-byte struct retval vector access
    {
        .param .align 16 .b8 call_arg[32];
        .param .align 16 .b8 retval0[64];
        st.param.v2.b64 [call_arg+0], {%rd1, %rd2};
        call.uni (retval0), make_tile, (call_arg);
        ld.param.v4.f32 {%f0, %f1, %f2, %f3}, [retval0+16];
        ld.param.v2.b64 {%rd3, _}, [retval0+0];
    }

    // cudaGraphSetConditional extern runtime hook
    {
        .param .b64 gh;
        .param .b32 gv;
        st.param.b64 [gh], %rd3;
        st.param.b32 [gv], %r0;
        call.uni cudaGraphSetConditional, (gh, gv);
    }

    // isspacep, dp2a, stmatrix, cp.reduce.async.bulk, 1-CTA cluster rank & barrier
    mov.u64 %rd4, lbuf;
    isspacep.local %p1, %rd4;
    isspacep.global %p2, %rd2;
    dp2a.lo.u32.u32 %r8, %r0, %r1, %r2;
    dp2a.hi.s32.u32 %r9, %r3, %r4, %r8;
    mov.u32 %r10, sbuf;
    stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%r10], {%r0, %r1, %r2, %r3};
    cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%rd2], [%r10], 16;
    mov.u32 %r11, %cluster_ctarank;
    mov.u32 %r12, %cluster_nctarank;
    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;

    // FP8 m16n8k32 + 2:4 sparse INT8 m16n8k64
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
        {%f4, %f5, %f6, %f7},
        {%r0, %r1, %r2, %r3},
        {%r4, %r5},
        {%f0, %f1, %f2, %f3};
    mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.satfinite.s32.s8.s8.s32
        {%r16, %r17, %r18, %r19},
        {%r0, %r1, %r2, %r3},
        {%r4, %r5, %r6, %r7},
        {%r8, %r9, %r11, %r12},
        %r1, 0x0;
    mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32
        {%f8, %f9, %f10, %f11},
        {%r0, %r1, %r2, %r3},
        {%r4, %r5, %r6, %r7},
        {%f4, %f5, %f6, %f7},
        %r1, 0x0;
    mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32
        {%f12, %f13, %f14, %f15},
        {%r0, %r1, %r2, %r3},
        {%r4, %r5, %r6, %r7},
        {%f8, %f9, %f10, %f11},
        %r1, 0x0;
    mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32
        {%f4, %f5, %f6, %f7},
        {%r0, %r1, %r2, %r3},
        {%r4, %r5, %r6, %r7},
        {%f12, %f13, %f14, %f15},
        %r1, 0x0;

    @%p1 st.global.s32 [%rd2+32], %r16;
    @%p2 st.global.f32 [%rd2+36], %f4;
    ret;
}

.visible .entry hw_gated_multimem(.param .u64 mc_ptr) {
    .reg .u64 %rd<2>;
    .reg .u32 %r<2>;
    ld.param.u64 %rd0, [mc_ptr];
    multimem.ld_reduce.relaxed.sys.global.add.u32 %r0, [%rd0];
    ret;
}

.visible .entry hw_gated_two_cta_cluster(.param .u64 out_ptr)
.cluster_dim 2, 1, 1
{
    .reg .u64 %rd<2>;
    .reg .u32 %r<2>;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %cluster_ctarank;
    st.global.u32 [%rd0], %r0;
    ret;
}
"#;
        let parsed = crate::parse_ptx(ptx).expect("parse PTX 9.0 mixed module");
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1030,
        ] {
            let (ir, gated) = lower_ptx_to_ir_partitioned(&parsed, target)
                .unwrap_or_else(|e| panic!("lower failed on {target:?}: {e}"));
            assert_eq!(ir.kernels.len(), 1, "expected 1 runnable kernel on {target:?}");
            assert_eq!(ir.kernels[0].name, "canary_portable_ops");
            assert_eq!(
                gated.len(),
                2,
                "expected 2 SM90+/multi-CTA gated entries on {target:?}: {gated:?}"
            );
            let llvm = emit_llvm_ir(&ir, target);
            validate_llvm_ir(&llvm)
                .unwrap_or_else(|e| panic!("LLVM IR validation failed on {target:?}: {e}\n{llvm}"));
        }

        // Zero-entry C++20 global stub module selects Tier0Fast even on RDNA2/RDNA4.
        let stub_ptx = ".version 9.0\n.target sm_120\n.address_size 64\n.visible .global .align 1 .b8 cpo_stub[1];\n";
        let stub_mod = crate::parse_ptx(stub_ptx).expect("parse 0-entry stub");
        for target in [IsaTarget::Gfx1030, IsaTarget::Gfx1201] {
            let ir = lower_ptx_to_ir(&stub_mod, target).expect("lower 0-entry stub");
            assert!(ir.kernels.is_empty());
            assert_eq!(
                crate::select_tier(&ir, crate::TierPolicy::Auto, 1, false, 1),
                crate::CompileTier::Tier0Fast
            );
        }

        // >1024-char C++ mangled CUTLASS `.param` name compacts to `%arg___p0` so LLVM `opt`
        // never trips `NonGlobalValueMaxNameSize` truncation (`redefinition of argument`).
        let long_sym = format!("_ZN7cutlass6Kernel{}E", "X".repeat(1600));
        let long_param = format!("{long_sym}_param_0");
        let long_ptx = format!(
            ".version 9.0\n.target sm_120\n.address_size 64\n\
             .visible .entry {long_sym}(.param .align 8 .b8 {long_param}[64]) {{\n\
                 .reg .u32 %r<2>;\n\
                 ld.param.u32 %r0, [{long_param}+0];\n\
                 ret;\n\
             }}\n"
        );
        let long_mod = crate::parse_ptx(&long_ptx).expect("parse >1024-char param PTX");
        let long_ir = lower_ptx_to_ir(&long_mod, IsaTarget::Gfx942).expect("lower >1024-char param");
        assert_eq!(long_ir.kernels[0].params[0].name, "__p0");
        let long_llvm = emit_llvm_ir(&long_ir, IsaTarget::Gfx942);
        assert!(long_llvm.contains("%arg___p0)"));
        validate_llvm_ir(&long_llvm).expect("validate >1024-char param LLVM IR");

        // PyTorch `_foreach_*` / `multi_tensor_apply_kernel` 25,768-byte `TensorListMetadata`
        // `byref` `.param` stays zero-copy in `addrspace(4)` (`0` scratch bytes, `< 500` lines IR,
        // `< 2s` Tier-1 `llc` compile) across `mov`, `SymbolOffset`, `mad.lo.s64` + `ld.param`,
        // and `cvta.param.u64` + generic `ld.u64`.
        let foreach_ptx = "\
.version 8.5\n\
.target sm_89\n\
.address_size 64\n\
.visible .entry foreach_multi_tensor(\n\
    .param .align 8 .b8 meta[25768],\n\
    .param .f32 scale\n\
) {\n\
    .reg .u32 %r<4>;\n\
    .reg .u64 %rd<8>;\n\
    .reg .f32 %f<4>;\n\
    mov.u32 %r0, %tid.x;\n\
    cvt.u64.u32 %rd0, %r0;\n\
    mov.u64 %rd1, meta;\n\
    mad.lo.s64 %rd2, %rd0, 8, %rd1;\n\
    ld.param.u64 %rd3, [%rd2];\n\
    mov.u64 %rd4, meta+25600;\n\
    cvta.param.u64 %rd5, %rd4;\n\
    add.s64 %rd6, %rd0, %rd5;\n\
    ld.u8 %r1, [%rd6];\n\
    cvta.to.global.u64 %rd7, %rd3;\n\
    ld.global.f32 %f0, [%rd7];\n\
    ld.param.f32 %f1, [scale];\n\
    mul.f32 %f2, %f0, %f1;\n\
    st.global.f32 [%rd7], %f2;\n\
    ret;\n\
}\n";
        let foreach_mod = crate::parse_ptx(foreach_ptx).expect("parse foreach PTX");
        let foreach_ir =
            lower_ptx_to_ir(&foreach_mod, IsaTarget::Gfx942).expect("lower foreach PTX");
        assert_eq!(
            foreach_ir.kernels[0].private_bytes, 0,
            "25.7 KiB byref struct .param must not allocate .local scratch"
        );
        assert_eq!(
            crate::select_tier(&foreach_ir, crate::TierPolicy::Auto, 1, false, 32),
            crate::CompileTier::Tier1Optimizing
        );
        let foreach_llvm = emit_llvm_ir(&foreach_ir, IsaTarget::Gfx942);
        let line_count = foreach_llvm.lines().count();
        assert!(
            line_count < 1500,
            "expected compact zero-copy LLVM IR (< 1500 lines vs ~81k spilled), got {line_count} lines"
        );
        validate_llvm_ir(&foreach_llvm).expect("validate foreach LLVM IR");
        if crate::cache::tier1_has_external_llvm() {
            let t0 = std::time::Instant::now();
            let hsaco = crate::llvm_toolchain::compile_llvm_ir_to_hsaco(
                &foreach_llvm,
                IsaTarget::Gfx942,
            )
            .expect("compile foreach LLVM IR to HSACO");
            let dt = t0.elapsed();
            assert!(
                dt.as_secs_f64() < 5.0,
                "expected sub-second llc compile on 25.7 KiB byref .param, took {dt:?}"
            );
            let parsed_elf = amda_elf::parse_hsaco(&hsaco).expect("parse foreach HSACO");
            for km in &parsed_elf.kernels {
                assert_eq!(
                    km.private_segment_fixed_size, 0,
                    "kernel {} spilled {} scratch bytes",
                    km.name, km.private_segment_fixed_size
                );
            }
        }
    }

    #[test]
    fn bf16x2_arith_setp_and_atomic_add_emit_float_ops_and_avoid_int32_mul() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry triton_bf16x2_k(.param .u64 out_p, .param .u32 a_p, .param .u32 b_p) {
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out_p];
    ld.param.u32 %r1, [a_p];
    ld.param.u32 %r2, [b_p];
    cvta.to.global.u64 %rd2, %rd1;
    mul.rn.bf16x2 %r3, %r1, %r2;
    add.rn.bf16x2 %r4, %r3, %r1;
    fma.rn.bf16x2 %r5, %r4, %r2, %r1;
    setp.lt.bf16x2 %p1|%p2, %r1, %r2;
    selp.b32 %r6, %r5, %r4, %p1;
    red.global.add.noftz.bf16x2 [%rd2], %r6;
    st.global.u32 [%rd2+4], %r5;
    ret;
}
"#;
        let parsed = crate::ptx::parse_ptx(ptx).expect("parse bf16x2 PTX");
        let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("lower bf16x2 PTX");
        let llvm = emit_llvm_ir(&ir, IsaTarget::Gfx942);
        let kernel_body = llvm
            .split("define amdgpu_kernel")
            .nth(1)
            .expect("kernel body");
        assert!(
            !kernel_body.contains(" = mul i32 "),
            "bf16x2 mul must not lower to integer mul i32:\n{kernel_body}"
        );
        assert!(
            !kernel_body.contains("atomicrmw add "),
            "bf16x2 atomic add must not lower to integer atomicrmw add:\n{kernel_body}"
        );
        assert!(
            kernel_body.contains("fmul float")
                && kernel_body.contains("call bfloat @__amda_f32_to_bf16_rn("),
            "expected float BF16 arithmetic and fast RNE rounding:\n{kernel_body}"
        );
        assert!(
            kernel_body.contains("atomicrmw fadd") && kernel_body.contains("bfloat"),
            "expected bfloat atomicrmw fadd:\n{kernel_body}"
        );
        validate_llvm_ir(&llvm).expect("validate bf16x2 LLVM IR");
        if crate::cache::tier1_has_external_llvm() {
            let hsaco = crate::llvm_toolchain::compile_llvm_ir_to_hsaco(&llvm, IsaTarget::Gfx942)
                .expect("compile bf16x2 LLVM IR to gfx942 HSACO");
            assert!(!hsaco.is_empty());
        }
    }

    #[test]
    fn lds_only_multiwarp_barrier_drains_ds_writes_before_s_barrier_without_buffer_inv() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry triton_ce_bwd_lds_reduce(.param .u64 out_p, .param .u32 label_v) {
    .shared .align 4 .b8 smem[32];
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<3>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd1, [out_p];
    ld.param.u32 %r1, [label_v];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r2, %tid.x;
    setp.eq.u32 %p1, %r2, %r1;
    @%p1 mov.u32 %r3, smem;
    @%p1 st.shared.f32 [%r3], 0fBF800000;
    bar.sync 0;
    mov.u32 %r4, smem;
    ld.shared.f32 %f1, [%r4];
    setp.eq.u32 %p2, %r2, 0;
    @%p2 st.global.f32 [%rd2], %f1;
    ret;
}
"#;
        let parsed = crate::ptx::parse_ptx(ptx).expect("parse LDS reduce PTX");
        for (target, expected_wait) in [
            (IsaTarget::Gfx942, "s_waitcnt lgkmcnt(0)"),
            (IsaTarget::Gfx1201, "s_wait_dscnt 0"),
        ] {
            let ir = lower_ptx_to_ir(&parsed, target).expect("lower LDS reduce PTX");
            let llvm = emit_llvm_ir(&ir, target);
            assert!(
                llvm.contains("fence syncscope(\"singlethread\") seq_cst")
                    && llvm.contains(expected_wait),
                "expected singlethread fence + {expected_wait} before s.barrier on {target}:\n{llvm}"
            );
            assert!(
                !llvm.contains("fence syncscope(\"workgroup\") acquire"),
                "epilogue-only global-store kernel must not emit workgroup acquire fence on {target}"
            );
            validate_llvm_ir(&llvm).expect("validate LDS reduce LLVM IR");
            if crate::cache::tier1_has_external_llvm() {
                let hsaco = crate::llvm_toolchain::compile_llvm_ir_to_hsaco(&llvm, target)
                    .expect("compile LDS reduce HSACO");
                if let Ok(Some(disasm)) =
                    crate::llvm_toolchain::disassemble_hsaco_with_objdump(&hsaco, target)
                {
                    let wait_pos = disasm.find(expected_wait).unwrap_or_else(|| {
                        panic!("missing '{expected_wait}' in {target} disassembly:\n{disasm}")
                    });
                    let bar_pos = disasm.find("s_barrier").unwrap_or_else(|| {
                        panic!("missing 's_barrier' in {target} disassembly:\n{disasm}")
                    });
                    assert!(
                        wait_pos < bar_pos,
                        "expected {expected_wait} before s_barrier on {target}:\n{disasm}"
                    );
                    assert!(
                        !disasm.contains("buffer_inv"),
                        "unexpected buffer_inv in {target} disassembly:\n{disasm}"
                    );
                }
            }
        }
    }

    #[test]
    fn m14p1_per_register_addrspace_promotes_generic_in_shared_kernel() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry mixed_lds_reduce(.param .u64 in_p, .param .u64 out_p) {
    .shared .align 4 .b8 smem[64];
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [in_p];
    ld.param.u64 %rd1, [out_p];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    ld.f32 %f0, [%rd3];
    st.shared.f32 [smem], %f0;
    ld.shared.f32 %f1, [smem];
    st.f32 [%rd1], %f1;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert!(
            !kernel_has_pure_global_generic(&ir.kernels[0], false),
            "whole-kernel flag stays false when .shared is used"
        );
        assert!(
            llvm.contains("load float, ptr addrspace(1)") && llvm.contains("align 4"),
            "expected generic global load promoted to addrspace(1) align 4:\n{llvm}"
        );
        assert!(
            llvm.contains("store float") && llvm.contains("ptr addrspace(1)"),
            "expected generic global store promoted to addrspace(1):\n{llvm}"
        );
        assert!(
            llvm.contains("ptr addrspace(3)"),
            "expected .shared access to remain addrspace(3):\n{llvm}"
        );
        let body = llvm
            .split("define amdgpu_kernel")
            .nth(1)
            .expect("primary kernel")
            .split("\n}\n")
            .next()
            .expect("body end");
        assert!(
            !body
                .lines()
                .any(|l| (l.contains("load float, ptr ") || l.contains("store float "))
                    && l.contains(", ptr %")),
            "unexpected flat generic load/store:\n{body}"
        );
        assert!(
            !body.contains("inttoptr i64"),
            "expected Param GEP provenance to eliminate inttoptr:\n{body}"
        );
        validate_llvm_ir(&llvm).expect("validate mixed LDS LLVM IR");
    }

    #[test]
    fn m14p1_byref_field_provenance_and_no_align1_poison() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry elem_with_large_byref(
    .param .align 8 .b8 arr[24],
    .param .align 8 .b8 meta[320]
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [arr];
    ld.param.u64 %rd1, [arr+8];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 16;
    add.u64 %rd3, %rd0, %rd2;
    ld.f32 %f0, [%rd3];
    add.u64 %rd4, %rd1, %rd2;
    st.f32 [%rd4], %f0;
    ret;
}
"#;
        let (_ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert!(
            llvm.contains("load ptr addrspace(1), ptr addrspace(4) %__amda_bf_gep_0_0, align 8, !invariant.load !0"),
            "expected hoisted invariant byref pointer field 0:\n{llvm}"
        );
        assert!(
            llvm.contains("load ptr addrspace(1), ptr addrspace(4) %__amda_bf_gep_0_8, align 8, !invariant.load !0"),
            "expected hoisted invariant byref pointer field 8:\n{llvm}"
        );
        assert!(
            llvm.contains("getelementptr i8, ptr addrspace(1) %__amda_bf_ptr_0_0"),
            "expected GEP provenance from hoisted byref field 0:\n{llvm}"
        );
        assert!(
            llvm.contains("load float, ptr addrspace(1)") && !llvm.contains("load float, ptr addrspace(1) ")
                || llvm.contains("load float, ptr addrspace(1) %"),
            "expected promoted addrspace(1) float load:\n{llvm}"
        );
        let body = llvm
            .split("define amdgpu_kernel")
            .nth(1)
            .expect("primary kernel")
            .split("\n}\n")
            .next()
            .expect("body end");
        assert!(
            !body.lines().any(|l| l.contains("ptr addrspace(1)")
                && (l.trim_end().ends_with("align 1") || l.contains("align 1,"))),
            "large byref param must not poison promoted global loads with align 1:\n{body}"
        );
        assert!(
            !body.contains("inttoptr i64"),
            "expected byref field provenance to avoid inttoptr:\n{body}"
        );
        validate_llvm_ir(&llvm).expect("validate byref provenance LLVM IR");
    }

    #[test]
    fn m14p1_nc_loads_emit_invariant_metadata_and_roundtrip_v7() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry nc_test(.param .u64 in_p, .param .u64 out_p) {
    .reg .u64 %rd<4>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [in_p];
    ld.param.u64 %rd1, [out_p];
    ld.global.nc.f32 %f0, [%rd0];
    ld.global.f32 %f1, [%rd0+4];
    ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd0+16];
    add.f32 %f6, %f0, %f1;
    st.global.f32 [%rd1], %f6;
    st.global.v4.f32 [%rd1+16], {%f2, %f3, %f4, %f5};
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert_eq!(ir.kernels[0].nc_load_pcs.len(), 2);
        assert!(
            llvm.contains("load float, ptr addrspace(1)")
                && llvm.contains("align 4, !invariant.load !0"),
            "expected scalar ld.global.nc to emit !invariant.load !0:\n{llvm}"
        );
        assert!(
            llvm.contains("load <4 x float>, ptr addrspace(1)")
                && llvm.contains("align 16, !invariant.load !0"),
            "expected vec4 ld.global.nc to emit !invariant.load !0:\n{llvm}"
        );
        assert!(
            llvm.lines()
                .any(|l| l.contains("load float, ptr addrspace(1)") && !l.contains("!invariant.load")),
            "non-.nc load must not emit !invariant.load:\n{llvm}"
        );
        let bytes = ir.to_bytes();
        assert_eq!(&bytes[..8], &IR_BINARY_MAGIC_V7);
        let rt = IrModule::from_bytes(&bytes).expect("v7 roundtrip");
        assert_eq!(rt.kernels[0].nc_load_pcs, ir.kernels[0].nc_load_pcs);
        validate_llvm_ir(&llvm).expect("validate nc LLVM IR");
    }

    #[test]
    fn m14p1_adjacent_scalar_load_store_coalescer() {
        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry coal_test(.param .u64 in_p, .param .u64 out_p) {
    .reg .u64 %rd<4>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd0, [in_p];
    ld.param.u64 %rd1, [out_p];
    ld.global.f32 %f0, [%rd0];
    ld.global.f32 %f1, [%rd0+4];
    ld.global.f32 %f2, [%rd0+8];
    ld.global.f32 %f3, [%rd0+12];
    st.global.f32 [%rd1], %f0;
    st.global.f32 [%rd1+4], %f1;
    st.global.f32 [%rd1+8], %f2;
    st.global.f32 [%rd1+12], %f3;
    // Non-contiguous must stay scalar:
    ld.global.f32 %f4, [%rd0+32];
    ld.global.f32 %f5, [%rd0+40];
    st.global.f32 [%rd1+32], %f4;
    st.global.f32 [%rd1+40], %f5;
    ret;
}
"#;
        let (_ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert!(
            llvm.contains("load <4 x float>, ptr addrspace(1)") && llvm.contains("align 16"),
            "expected 4x contiguous loads coalesced into <4 x float>:\n{llvm}"
        );
        assert!(
            llvm.contains("store <4 x float>") && llvm.contains("align 16"),
            "expected 4x contiguous stores coalesced into <4 x float>:\n{llvm}"
        );
        let primary_body = llvm
            .split("define amdgpu_kernel")
            .nth(1)
            .expect("primary kernel")
            .split("\n}\n")
            .next()
            .expect("body end");
        assert_eq!(
            primary_body
                .lines()
                .filter(|l| l.contains("load float, ptr addrspace(1)"))
                .count(),
            2,
            "expected non-contiguous pair to stay scalar in primary kernel:\n{primary_body}"
        );
        validate_llvm_ir(&llvm).expect("validate coalesced LLVM IR");
    }

    #[test]
    fn m14p1_fast_bf16_abs_and_packed_rne_helpers() {
        fn ref_f32_to_bf16_rn(x: f32) -> u16 {
            let u = x.to_bits();
            let abs = u & 0x7fff_ffff;
            if abs > 0x7f80_0000 {
                return ((u | 0x0040_0000) >> 16) as u16;
            }
            let lsb = (u >> 16) & 1;
            let rnd = u.wrapping_add(0x7fff + lsb);
            (rnd >> 16) as u16
        }
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0x0000_0000)), 0x0000);
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0x8000_0000)), 0x8000);
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0x7f80_0000)), 0x7f80);
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0xff80_0000)), 0xff80);
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0x7f80_0001)), 0x7fc0);
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0x7fc0_0000)), 0x7fc0);
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0x3f80_8000)), 0x3f80); // tie to even
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0x3f81_8000)), 0x3f82); // tie to odd -> up
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0x7f7f_ffff)), 0x7f80); // overflow -> +inf
        assert_eq!(ref_f32_to_bf16_rn(f32::from_bits(0xff7f_ffff)), 0xff80); // overflow -> -inf

        let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry bf16_fast(.param .u64 out_p, .param .f32 a, .param .f32 b) {
    .reg .u64 %rd<2>;
    .reg .f32 %f<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<4>;
    ld.param.u64 %rd0, [out_p];
    ld.param.f32 %f0, [a];
    ld.param.f32 %f1, [b];
    cvt.rn.bf16.f32 %h0, %f0;
    abs.bf16 %h1, %h0;
    cvt.rn.bf16x2.f32 %r0, %f0, %f1;
    st.global.u16 [%rd0], %h1;
    st.global.u32 [%rd0+4], %r0;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        assert!(
            llvm.contains("call bfloat @__amda_f32_to_bf16_rn("),
            "expected fast bf16 scalar cvt helper:\n{llvm}"
        );
        assert!(
            llvm.contains("call i32 @__amda_f32x2_to_bf16x2_rn("),
            "expected fast packed bf16x2 cvt helper:\n{llvm}"
        );
        assert!(
            llvm.contains("llvm.amdgcn.perm(i32 %sh, i32 %sl, i32 117834498)"),
            "expected single v_perm_b32 pack in bf16x2 helper:\n{llvm}"
        );
        assert!(
            llvm.contains("and i16 ") && llvm.contains(", 32767"),
            "expected bitmask abs.bf16 without fpext/fptrunc:\n{llvm}"
        );
        let bytes = ir.to_bytes();
        let rt = IrModule::from_bytes(&bytes).expect("CvtBf16x2FromF32 roundtrip");
        assert_eq!(rt.kernels[0].llvm_spans, ir.kernels[0].llvm_spans);
        validate_llvm_ir(&llvm).expect("validate bf16 fast LLVM IR");
    }

    #[test]
    fn m14p2_shfl_down_reduction_rewrites_to_dpp_swizzle_zero_bpermute() {
        let ptx = r#"
.version 8.5
.target sm_80
.address_size 64

.visible .entry warp_sum_bcast(.param .u64 out_p, .param .u64 in_p) {
    .reg .f32 %f<12>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [out_p];
    ld.param.u64 %rd1, [in_p];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    shfl.sync.down.b32 %f1, %f0, 16, 31, 0xffffffff;
    add.f32 %f2, %f0, %f1;
    shfl.sync.down.b32 %f3, %f2, 8, 31, 0xffffffff;
    add.f32 %f4, %f2, %f3;
    shfl.sync.down.b32 %f5, %f4, 4, 31, 0xffffffff;
    add.f32 %f6, %f4, %f5;
    shfl.sync.down.b32 %f7, %f6, 2, 31, 0xffffffff;
    add.f32 %f8, %f6, %f7;
    shfl.sync.down.b32 %f9, %f8, 1, 31, 0xffffffff;
    add.f32 %f10, %f8, %f9;
    shfl.sync.idx.b32 %f11, %f10, 0, 31, 0xffffffff;
    st.global.f32 [%rd0], %f11;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        let pcs = detect_shfl_down_reduction_pcs(&ir.kernels[0]);
        assert_eq!(pcs.len(), 5, "expected all 5 shfl.down stages detected: {pcs:?}");
        let primary = llvm
            .split("define amdgpu_kernel void @warp_sum_bcast__amda_wp64")
            .next()
            .unwrap();
        assert!(
            !primary.contains("call i32 @llvm.amdgcn.ds.bpermute("),
            "5-stage shfl.down reduction should emit 0 ds_bpermute:\n{primary}"
        );
        assert!(
            primary.contains("@llvm.amdgcn.update.dpp.i32("),
            "expected DPP butterfly ops for d=8,2,1:\n{primary}"
        );
        assert!(
            primary.contains("@llvm.amdgcn.ds.swizzle("),
            "expected ds.swizzle for d=16,4 and idx(0):\n{primary}"
        );
        validate_llvm_ir(&llvm).expect("validate warp_sum_bcast LLVM IR");

        // Lane-0 predicated store consumer also qualifies.
        let ptx_lane0 = r#"
.version 8.5
.target sm_80
.address_size 64

.visible .entry warp_sum_lane0(.param .u64 out_p, .param .f32 x) {
    .reg .pred %p<2>;
    .reg .f32 %f<12>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd0, [out_p];
    ld.param.f32 %f0, [x];
    mov.u32 %r0, %tid.x;
    shfl.sync.down.b32 %f1, %f0, 16, 31, 0xffffffff;
    add.f32 %f2, %f0, %f1;
    shfl.sync.down.b32 %f3, %f2, 8, 31, 0xffffffff;
    add.f32 %f4, %f2, %f3;
    shfl.sync.down.b32 %f5, %f4, 4, 31, 0xffffffff;
    add.f32 %f6, %f4, %f5;
    shfl.sync.down.b32 %f7, %f6, 2, 31, 0xffffffff;
    add.f32 %f8, %f6, %f7;
    shfl.sync.down.b32 %f9, %f8, 1, 31, 0xffffffff;
    add.f32 %f10, %f8, %f9;
    setp.eq.u32 %p0, %r0, 0;
    @%p0 st.global.f32 [%rd0], %f10;
    ret;
}
"#;
        let (ir_l0, llvm_l0) = lower_and_emit(ptx_lane0, IsaTarget::Gfx942);
        assert_eq!(detect_shfl_down_reduction_pcs(&ir_l0.kernels[0]).len(), 5);
        assert!(
            !llvm_l0
                .split("define amdgpu_kernel void @warp_sum_lane0__amda_wp64")
                .next()
                .unwrap()
                .contains("call i32 @llvm.amdgcn.ds.bpermute(")
        );
        validate_llvm_ir(&llvm_l0).expect("validate warp_sum_lane0 LLVM IR");
    }

    #[test]
    fn m14p2_standalone_shfl_down_up_dpp_and_const_pred_fold() {
        let ptx = r#"
.version 8.5
.target sm_80
.address_size 64

.visible .entry shfl_dpp_k(.param .u64 out_p, .param .u32 v) {
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd0, [out_p];
    ld.param.u32 %r0, [v];
    shfl.sync.down.b32 %r1|%p0, %r0, 1, 31, 0xffffffff;
    shfl.sync.down.b32 %r2, %r0, 4, 31, 0xffffffff;
    shfl.sync.up.b32 %r3|%p1, %r0, 1, 0, 0xffffffff;
    shfl.sync.up.b32 %r4, %r0, 2, 0, 0xffffffff;
    shfl.sync.down.b32 %r5, %r0, 3, 0x101f, 0xffffffff;
    shfl.sync.bfly.b32 %r6|%p2, %r0, 1, 31, 0xffffffff;
    selp.u32 %r7, 1, 0, %p0;
    selp.u32 %r8, 1, 0, %p1;
    selp.u32 %r9, 1, 0, %p2;
    add.u32 %r10, %r1, %r2;
    add.u32 %r10, %r10, %r3;
    add.u32 %r10, %r10, %r4;
    add.u32 %r10, %r10, %r5;
    add.u32 %r10, %r10, %r6;
    add.u32 %r10, %r10, %r7;
    add.u32 %r10, %r10, %r8;
    add.u32 %r10, %r10, %r9;
    st.global.u32 [%rd0], %r10;
    ret;
}
"#;
        // CDNA (gfx942): uses wave_shl:1 (304) and wave_shr:1 (312) + 0 ds_bpermute.
        let (ir_cdna, llvm_cdna) = lower_and_emit(ptx, IsaTarget::Gfx942);
        let p_cdna = llvm_cdna
            .split("define amdgpu_kernel void @shfl_dpp_k__amda_wp64")
            .next()
            .unwrap();
        assert!(!p_cdna.contains("call i32 @llvm.amdgcn.ds.bpermute("), "{p_cdna}");
        assert!(p_cdna.contains("i32 304, i32 15, i32 15, i1 false"), "{p_cdna}");
        assert!(p_cdna.contains("i32 312, i32 15, i32 15, i1 false"), "{p_cdna}");
        assert!(p_cdna.contains("i32 260, i32 15, i32 15, i1 false"), "{p_cdna}");
        assert!(p_cdna.contains("i32 284, i32 5, i32 15, i1 false"), "{p_cdna}");
        assert!(p_cdna.contains("i32 274, i32 15, i32 15, i1 false"), "{p_cdna}");
        assert!(p_cdna.contains("i32 270, i32 10, i32 15, i1 false"), "{p_cdna}");
        // segmask=16 (eff_w=16), d=3 -> row_shl:3 (0x103 = 259).
        assert!(p_cdna.contains("i32 259, i32 15, i32 15, i1 false"), "{p_cdna}");
        // Verify constant-folded shfl predicates eliminated runtime segmask shift/xor.
        assert!(
            !ir_cdna.kernels[0].insts.iter().any(|i| matches!(
                i.op,
                IrOp::Bin {
                    op: BinOp::Shr,
                    rhs: IrOperand::ImmU64(8),
                    ..
                }
            )),
            "immediate shfl predicate should fold segmask shift at compile time"
        );
        validate_llvm_ir(&llvm_cdna).expect("validate gfx942 shfl_dpp_k");

        // RDNA (gfx1100): MUST NOT emit wave_shl (304) or wave_shr (312); uses 3-op row_shl/shr+swizzle.
        let (_, llvm_rdna) = lower_and_emit(ptx, IsaTarget::Gfx1100);
        assert!(!llvm_rdna.contains("call i32 @llvm.amdgcn.ds.bpermute("), "{llvm_rdna}");
        assert!(!llvm_rdna.contains("i32 304, i32 15"), "wave_shl forbidden on RDNA:\n{llvm_rdna}");
        assert!(!llvm_rdna.contains("i32 312, i32 15"), "wave_shr forbidden on RDNA:\n{llvm_rdna}");
        assert!(llvm_rdna.contains("i32 257, i32 15, i32 15, i1 false"), "{llvm_rdna}");
        assert!(llvm_rdna.contains("i32 287, i32 5, i32 15, i1 false"), "{llvm_rdna}");
        validate_llvm_ir(&llvm_rdna).expect("validate gfx1100 shfl_dpp_k");
    }

    #[test]
    fn m14p2_hoisted_lane_cached_ballot_cttz_elect_and_wave_bar_red() {
        let ptx = r#"
.version 8.5
.target sm_80
.address_size 64

.visible .entry warp_meta_k(.param .u64 out_p, .param .u32 x) {
    .reg .pred %p<6>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd0, [out_p];
    ld.param.u32 %r0, [x];
    mov.u32 %r1, %laneid;
    setp.gt.u32 %p0, %r0, %r1;
    vote.sync.all.pred %p1, %p0, 0xffffffff;
    vote.sync.all.pred %p2, %p0, 0xffffffff;
    elect.sync %r2|%p3, 0xffffffff;
    bar.red.popc.u32 %r3, 0, %p0;
    bar.red.or.pred %p4, 0, %p1;
    selp.u32 %r4, 1, 0, %p2;
    selp.u32 %r5, 1, 0, %p3;
    selp.u32 %r6, 1, 0, %p4;
    add.u32 %r7, %r2, %r3;
    add.u32 %r7, %r7, %r4;
    add.u32 %r7, %r7, %r5;
    add.u32 %r7, %r7, %r6;
    st.global.u32 [%rd0], %r7;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx, IsaTarget::Gfx942);
        let (primary, wp64) = llvm
            .split_once("define amdgpu_kernel void @warp_meta_k__amda_wp64")
            .expect("expected wp64 companion for bar.red kernel");
        // Entry-hoisted lane ID emitted exactly once in primary.
        assert_eq!(
            primary.matches("%__amda_hw_lane = call i32 @llvm.amdgcn.mbcnt.hi").count(),
            1,
            "expected single entry-hoisted hw_lane:\n{primary}"
        );
        // BB-cached ballot(true) shared across both vote.all and elect.sync before bar.red.
        assert!(
            primary.contains("@llvm.cttz.i32("),
            "expected cttz.i32 for elect.sync:\n{primary}"
        );
        assert!(
            primary.contains("@llvm.cttz.i64("),
            "expected cttz.i64 wave leader for bar.red:\n{primary}"
        );
        assert!(
            primary.contains("@llvm.ctpop.i64("),
            "expected wave-reduced ctpop.i64 in bar.red.popc:\n{primary}"
        );
        // Wait: wp64 bar.red emits 0 LDS atomics and only 1 barrier per bar.red!
        assert!(
            !wp64.contains("atomicrmw "),
            "wp64 bar.red must use zero LDS atomics:\n{wp64}"
        );
        assert!(
            wp64.contains("@llvm.ctpop.i32("),
            "wp64 bar.red.popc must use ctpop.i32 on subwarp ballot:\n{wp64}"
        );
        // Verify IR roundtrip preserves Cttz (tag 16) and BarRed (tag 17).
        let bytes = ir.to_bytes();
        let rt = IrModule::from_bytes(&bytes).expect("Cttz/BarRed roundtrip");
        assert_eq!(rt.kernels[0].llvm_spans, ir.kernels[0].llvm_spans);
        validate_llvm_ir(&llvm).expect("validate warp_meta_k LLVM IR");
    }

    #[test]
    fn m14p2_warp_pack64_mixed_lds_global_and_dyn_shared() {
        let ptx_dyn = r#"
.version 8.5
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 dyn_smem[];

.visible .entry wp64_dyn_mixed(.param .u64 out_p, .param .u64 in_p) {
    .reg .f32 %f<4>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd0, [out_p];
    ld.param.u64 %rd1, [in_p];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.f32 %f0, [%rd3];
    mul.lo.u32 %r1, %r0, 4;
    mov.u32 %r2, dyn_smem;
    add.u32 %r2, %r2, %r1;
    st.shared.f32 [%r2], %f0;
    bar.sync 0;
    ld.shared.f32 %f1, [%r2];
    add.u64 %rd4, %rd0, %rd2;
    st.f32 [%rd4], %f1;
    ret;
}
"#;
        let (ir, llvm) = lower_and_emit(ptx_dyn, IsaTarget::Gfx942);
        assert!(
            is_wave64_warp_pack_eligible(&ir.kernels[0], IsaTarget::Gfx942),
            "mixed proven-global + dynamic .extern .shared kernel must be wp64-eligible"
        );
        assert!(
            llvm.contains("@__amda_lds_wp64_dyn_mixed__amda_wp64 = external hidden addrspace(3) global [0 x i8], align 16"),
            "expected dynamic external hidden LDS symbol for wp64:\n{llvm}"
        );
        assert!(
            llvm.contains("getelementptr inbounds i8, ptr addrspace(4) %__amda_wp_dp, i32 28"),
            "expected dynamic group_segment_size load at dispatch_ptr+28:\n{llvm}"
        );
        assert!(
            llvm.contains("%__amda_wp_lds_stride = lshr i32 %__amda_wp_lds_tot, 1"),
            "expected half-LDS dynamic stride shift:\n{llvm}"
        );
        validate_llvm_ir(&llvm).expect("validate wp64_dyn_mixed LLVM IR");
    }

    #[test]
    fn m14p3_blockdim_specialization_folds_ntid_nctaid_and_attrs() {
        let ptx = r#"
.version 8.5
.target sm_80
.address_size 64

.visible .entry bd_spec_k(.param .u64 out_p, .param .u32 n) {
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [out_p];
    ld.param.u32 %r0, [n];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %tid.y;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %nctaid.x;
    add.u32 %r5, %r1, %r2;
    add.u32 %r5, %r5, %r3;
    add.u32 %r5, %r5, %r4;
    setp.lt.u32 %p0, %r1, %r0;
    @%p0 st.global.u32 [%rd0], %r5;
    ret;
}
"#;
        let parsed = parse_ptx(ptx).expect("parse bd_spec_k");
        let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("lower bd_spec_k");
        assert!(kernel_benefits_from_blockdim_spec(
            &ir.kernels[0],
            IsaTarget::Gfx942,
            [128, 1, 1]
        ));
        let llvm = emit_llvm_ir_with_options(
            &ir,
            IsaTarget::Gfx942,
            LlvmEmitOptions {
                block_dim: Some([128, 1, 1]),
            },
        );
        assert!(
            llvm.contains("\"amdgpu-flat-work-group-size\"=\"128,128\""),
            "expected exact 128,128 wg attr:\n{llvm}"
        );
        assert!(
            llvm.contains("\"amdgpu-no-workitem-id-y\"")
                && llvm.contains("\"amdgpu-no-workitem-id-z\""),
            "expected no-workitem-id-y/z attrs:\n{llvm}"
        );
        assert!(
            llvm.contains("lshr i32 ") && llvm.contains(", 7"),
            "expected power-of-2 lshr by 7 for nctaid.x with bx=128:\n{llvm}"
        );
        assert!(
            !llvm.contains("udiv i32 "),
            "expected zero runtime udiv for nctaid.x:\n{llvm}"
        );
        assert!(
            !llvm.contains("call i32 @llvm.amdgcn.workitem.id.y()"),
            "expected tid.y folded to 0 when by=1:\n{llvm}"
        );
        assert!(
            !llvm.contains("__amda_wg256") && !llvm.contains("__amda_wp64"),
            "unexpected wg256/wp64 companions under block_dim=[128,1,1]:\n{llvm}"
        );
        validate_llvm_ir(&llvm).expect("validate bd_spec_k LLVM IR");

        // No dispatch_ptr / no workitem_y / no workitem_z when kernel only uses tid.x.
        let ptx_no_dp = r#"
.version 8.5
.target sm_80
.address_size 64
.visible .entry pure_tidx(.param .u64 out_p) {
    .reg .b32 %r<2>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [out_p];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd1, %r0, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %r0;
    ret;
}
"#;
        let parsed_ndp = parse_ptx(ptx_no_dp).expect("parse pure_tidx");
        let ir_ndp = lower_ptx_to_ir(&parsed_ndp, IsaTarget::Gfx942).expect("lower pure_tidx");
        let llvm_ndp = emit_llvm_ir_with_options(
            &ir_ndp,
            IsaTarget::Gfx942,
            LlvmEmitOptions {
                block_dim: Some([64, 1, 1]),
            },
        );
        assert!(
            llvm_ndp.contains("\"amdgpu-no-dispatch-ptr\""),
            "expected amdgpu-no-dispatch-ptr when dispatch.ptr unused:\n{llvm_ndp}"
        );
        validate_llvm_ir(&llvm_ndp).expect("validate pure_tidx LLVM IR");
    }

    #[test]
    fn m14p3_tc2_and_tc4_coarsen_companions_and_eligibility() {
        let ptx = r#"
.version 8.5
.target sm_80
.address_size 64

.visible .entry elem_bf16(.param .u64 out_p, .param .u64 in_p, .param .u32 n) {
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .f32 %f<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd0, [out_p];
    ld.param.u64 %rd1, [in_p];
    ld.param.u32 %r0, [n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra $L_END;
    mul.wide.u32 %rd2, %r4, 2;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.u16 %h0, [%rd3];
    cvt.f32.bf16 %f0, %h0;
    add.f32 %f1, %f0, 0f3f800000;
    cvt.rn.bf16.f32 %h1, %f1;
    add.u64 %rd4, %rd0, %rd2;
    st.global.u16 [%rd4], %h1;
$L_END:
    ret;
}
"#;
        let parsed = parse_ptx(ptx).expect("parse elem_bf16");
        let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("lower elem_bf16");
        assert!(is_tc_coarsen_eligible(&ir.kernels[0], IsaTarget::Gfx942));
        assert!(!is_tc_coarsen_eligible(&ir.kernels[0], IsaTarget::Gfx1100));

        let llvm = emit_llvm_ir_with_options(
            &ir,
            IsaTarget::Gfx942,
            LlvmEmitOptions {
                block_dim: Some([128, 1, 1]),
            },
        );
        assert!(
            llvm.contains("define internal void @__amda_tc_body_elem_bf16("),
            "expected shared tc_body helper:\n{llvm}"
        );
        assert!(
            llvm.contains("define amdgpu_kernel void @elem_bf16__amda_tc2("),
            "expected __amda_tc2 companion:\n{llvm}"
        );
        assert!(
            llvm.contains("define amdgpu_kernel void @elem_bf16__amda_tc4("),
            "expected __amda_tc4 companion:\n{llvm}"
        );
        assert!(
            llvm.contains("or i32 %lane, 64"),
            "expected coalesced half-CTA lane mapping in tc2/tc4:\n{llvm}"
        );
        assert!(
            !llvm.contains("shl i32 %lane, 1"),
            "unexpected stride-2 lane mapping in tc2/tc4:\n{llvm}"
        );
        assert!(
            llvm.contains("\"amdgpu-flat-work-group-size\"=\"256,256\""),
            "expected 256,256 wg attr for tc4:\n{llvm}"
        );
        let tc_body_attr_line = llvm
            .lines()
            .find(|l| l.contains("alwaysinline nounwind willreturn"))
            .expect("expected tc_body attribute line");
        assert!(
            !tc_body_attr_line.contains("memory(none)")
                && !tc_body_attr_line.contains("speculatable"),
            "tc_body must not be memory(none)/speculatable: {tc_body_attr_line}"
        );
        validate_llvm_ir(&llvm).expect("validate elem_bf16 tc2/tc4 LLVM IR");
    }

    #[test]
    fn m14p3_dominance_accurate_declare_reg_slots_skips_entry_zero_init() {
        let reg_types = vec![IrType::U32, IrType::U32, IrType::U32];
        let body = "  store i32 42, ptr addrspace(5) %reg_slot_0, align 4
  br i1 %cond, label %then, label %else
then:
  %a = load i32, ptr addrspace(5) %reg_slot_0, align 4
  store i32 7, ptr addrspace(5) %reg_slot_1, align 4
  %b = load i32, ptr addrspace(5) %reg_slot_2, align 4
  br label %done
else:
  %c = load i32, ptr addrspace(5) %reg_slot_0, align 4
  %d = load i32, ptr addrspace(5) %reg_slot_1, align 4
  br label %done
done:
  ret void
";
        let decls = declare_reg_slots(&reg_types, body);
        // reg_slot_0 is stored in entry before `br`: NO zero-init store.
        assert!(
            !decls.contains("store i32 0, ptr addrspace(5) %reg_slot_0"),
            "entry-defined slot must skip zero-init:\n{decls}"
        );
        // reg_slot_1 is stored in `then` and read in `else`: MUST zero-init.
        assert!(
            decls.contains("store i32 0, ptr addrspace(5) %reg_slot_1"),
            "non-entry cross-block slot must zero-init:\n{decls}"
        );
        // reg_slot_2 is read before any store: MUST zero-init.
        assert!(
            decls.contains("store i32 0, ptr addrspace(5) %reg_slot_2"),
            "read-before-write slot must zero-init:\n{decls}"
        );
    }
}
