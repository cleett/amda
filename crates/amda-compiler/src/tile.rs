//! AMDA Tile IR: CDNA Matrix-Core (MFMA) GEMM kernel generation.
//!
//! Emits hand-scheduled LLVM AMDGPU IR for 64x64x32 double-buffered workgroup tiles that drive
//! the CDNA `v_mfma_f32_16x16x16{f16,bf16_1k}` matrix instructions:
//!
//! * `amda_tile_gemm_{f16,bf16}` — 17-argument ABI matching the PTX `amda_gemm_*` cuBLAS kernels:
//!   `(A, B, C, m, n, k, lda, ldb, ldc, sa, sb, sc, ta, tb, alpha, beta, out_is_f32)`.
//! * `amda_tile_gemm_lt_{a}_{b}` — 21-argument `cublasLt` ABI matching `amda_gemm_lt_*`: appends
//!   `(out_kind, bias_ptr, a_scale_ptr, b_scale_ptr, flags)` and decodes NVIDIA/OCP `e4m3fn`
//!   (bias 7) and `e5m2` (bias 15) bit-exactly into `half` during the double-buffered global
//!   prefetch so FP8 GEMMs execute at hardware `v_mfma_f32_16x16x16f16` Matrix-Core throughput
//!   while preserving exact NVIDIA FP8 exponent range and fused bias / ReLU / GELU epilogues.
//!
//! Launch geometry: `block = (256, 1, 1)`, `grid = (ceil(m / 64), ceil(n / 64), batch)`.
//!
//! Lane mapping for `16x16x16` MFMA on Wave64 (AMD CDNA ISA, matrix instruction layout):
//! * A operand: lane `l` holds `A[i = l % 16][k = 4 * (l / 16) + e]`, `e = 0..3`
//! * B operand: lane `l` holds `B[k = 4 * (l / 16) + e][j = l % 16]`
//! * C/D accumulator: lane `l` holds `D[i = 4 * (l / 16) + e][j = l % 16]`
//!
//! Each of the four waves owns a 32x32 quadrant (2x2 MFMA sub-tiles). Operand slabs of K = 32 are
//! staged in double-buffered LDS with K contiguous (`[2][64][36]` 16-bit elements, padded rows) so
//! every fragment is a single 8-byte `ds_read_b64`; the next slab's global loads are issued before
//! the current slab's eight MFMAs and only one workgroup barrier is needed per slab.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the Tile GEMM module.
pub const TILE_GEMM_MODULE_SENTINEL: &str = "; AMDA_TILE_GEMM_MODULE";
/// FP16 MFMA tile GEMM kernel name.
pub const TILE_GEMM_F16: &str = "amda_tile_gemm_f16";
/// BF16 MFMA tile GEMM kernel name (gfx90a / gfx942).
pub const TILE_GEMM_BF16: &str = "amda_tile_gemm_bf16";

/// Returns `true` when `data` (optionally NUL terminated) is a Tile GEMM module request.
pub fn is_tile_gemm_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(TILE_GEMM_MODULE_SENTINEL.as_bytes())
}

/// Returns `true` if `target` has CDNA matrix cores usable by the FP16 tile kernel.
pub const fn tile_mfma_supported(target: IsaTarget) -> bool {
    matches!(target, IsaTarget::Gfx908 | IsaTarget::Gfx90a | IsaTarget::Gfx942)
}

/// Returns `true` if `target` supports the `16x16x16bf16_1k` MFMA used by the BF16 tile kernel.
pub const fn tile_bf16_mfma_supported(target: IsaTarget) -> bool {
    matches!(target, IsaTarget::Gfx90a | IsaTarget::Gfx942)
}

/// LLVM spelling of the BF16 MFMA operand vector (changed across LLVM releases).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bf16OperandAbi {
    /// `<4 x i16>` operands (LLVM 17 through at least 22).
    I16,
    /// `<4 x bfloat>` operands (fallback spelling).
    Bfloat,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GlobalElem {
    F16,
    Bf16,
    E4m3,
    E5m2,
}

impl GlobalElem {
    const fn suffix(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::E4m3 => "e4m3",
            Self::E5m2 => "e5m2",
        }
    }

    const fn global_ty(self) -> &'static str {
        match self {
            Self::F16 => "half",
            Self::Bf16 => "i16",
            Self::E4m3 | Self::E5m2 => "i8",
        }
    }

    const fn global_align(self) -> u32 {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::E4m3 | Self::E5m2 => 1,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MfmaKind {
    F16,
    Bf16(Bf16OperandAbi),
}

impl MfmaKind {
    const fn lds_ty(self) -> &'static str {
        match self {
            Self::F16 => "half",
            Self::Bf16(_) => "i16",
        }
    }

    const fn lds_zero(self) -> &'static str {
        match self {
            Self::F16 => "0xH0000",
            Self::Bf16(_) => "0",
        }
    }
}

#[derive(Clone, Copy)]
struct TileKernelSpec {
    name: &'static str,
    a_elem: GlobalElem,
    b_elem: GlobalElem,
    mfma: MfmaKind,
    is_lt: bool,
}

const LT_TILE_PAIRS: [(&str, GlobalElem, GlobalElem); 5] = [
    ("amda_tile_gemm_lt_f16_f16", GlobalElem::F16, GlobalElem::F16),
    ("amda_tile_gemm_lt_e4m3_e4m3", GlobalElem::E4m3, GlobalElem::E4m3),
    ("amda_tile_gemm_lt_e4m3_e5m2", GlobalElem::E4m3, GlobalElem::E5m2),
    ("amda_tile_gemm_lt_e5m2_e4m3", GlobalElem::E5m2, GlobalElem::E4m3),
    ("amda_tile_gemm_lt_e5m2_e5m2", GlobalElem::E5m2, GlobalElem::E5m2),
];

const TILE_LT_BF16: &str = "amda_tile_gemm_lt_bf16_bf16";

/// Returns the `amda_tile_gemm_lt_{a}_{b}` symbol name for operand suffixes `(a, b)`.
pub fn tile_lt_kernel_name(a_suffix: &str, b_suffix: &str) -> String {
    format!("amda_tile_gemm_lt_{a_suffix}_{b_suffix}")
}

/// Kernel argument layout shared with the 17-arg PTX cuBLAS GEMM kernels.
pub fn tile_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 17] = [
        ("A_ptr", 0, 8, true),
        ("B_ptr", 8, 8, true),
        ("C_ptr", 16, 8, true),
        ("m", 24, 4, false),
        ("n", 28, 4, false),
        ("k", 32, 4, false),
        ("lda", 36, 4, false),
        ("ldb", 40, 4, false),
        ("ldc", 44, 4, false),
        ("stride_a", 48, 8, false),
        ("stride_b", 56, 8, false),
        ("stride_c", 64, 8, false),
        ("trans_a", 72, 4, false),
        ("trans_b", 76, 4, false),
        ("alpha", 80, 4, false),
        ("beta", 84, 4, false),
        ("out_is_f32", 88, 4, false),
    ];
    build_arg_metas(&ARGS)
}

/// Kernel argument layout shared with the 21-arg `cublasLt` GEMM kernels (`bias_ptr` 8-aligned at 96).
pub fn tile_lt_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 21] = [
        ("A_ptr", 0, 8, true),
        ("B_ptr", 8, 8, true),
        ("C_ptr", 16, 8, true),
        ("m", 24, 4, false),
        ("n", 28, 4, false),
        ("k", 32, 4, false),
        ("lda", 36, 4, false),
        ("ldb", 40, 4, false),
        ("ldc", 44, 4, false),
        ("stride_a", 48, 8, false),
        ("stride_b", 56, 8, false),
        ("stride_c", 64, 8, false),
        ("trans_a", 72, 4, false),
        ("trans_b", 76, 4, false),
        ("alpha", 80, 4, false),
        ("beta", 84, 4, false),
        ("out_kind", 88, 4, false),
        ("bias_ptr", 96, 8, true),
        ("a_scale_ptr", 104, 8, true),
        ("b_scale_ptr", 112, 8, true),
        ("flags", 120, 4, false),
    ];
    build_arg_metas(&ARGS)
}

fn build_arg_metas(spec: &[(&str, u32, u32, bool)]) -> Vec<KernelArgMetadata> {
    spec.iter()
        .map(|&(name, offset, size, ptr)| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        })
        .collect()
}

/// Bytes of the kernarg segment for the 17-arg tile kernels (92 bytes rounded to 8).
pub const TILE_GEMM_KERNARG_BYTES: u32 = 96;
/// Bytes of the kernarg segment for the 21-arg `cublasLt` tile kernels (124 bytes rounded to 8).
pub const TILE_LT_GEMM_KERNARG_BYTES: u32 = 128;
/// K depth staged per LDS buffer (two MFMA K-steps).
const TILE_BK: u32 = 32;
/// Padded LDS row length in 16-bit elements (K = 32 plus 4 elements of bank-spreading padding).
const TILE_LDS_ROW: u32 = 36;
/// Elements per LDS buffer per operand (64 rows).
const TILE_LDS_BUF_ELEMS: u32 = 64 * TILE_LDS_ROW;
/// LDS bytes per workgroup: two operands x two (double-buffered) `[64][36]` 16-bit tiles.
pub const TILE_GEMM_LDS_BYTES: u32 = 2 * 2 * TILE_LDS_BUF_ELEMS * 2;

/// Baseline metadata for a 17-arg tile kernel (descriptor-derived fields are patched after linking).
pub fn tile_gemm_kernel_metadata(name: &str) -> KernelMetadata {
    KernelMetadata {
        name: name.to_owned(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: TILE_GEMM_KERNARG_BYTES,
        group_segment_fixed_size: TILE_GEMM_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: 64,
        max_flat_workgroup_size: 256,
        args: tile_gemm_kernel_args(),
    }
}

/// Baseline metadata for a 21-arg `cublasLt` tile kernel.
pub fn tile_lt_gemm_kernel_metadata(name: &str) -> KernelMetadata {
    KernelMetadata {
        name: name.to_owned(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: TILE_LT_GEMM_KERNARG_BYTES,
        group_segment_fixed_size: TILE_GEMM_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: 64,
        max_flat_workgroup_size: 256,
        args: tile_lt_gemm_kernel_args(),
    }
}

/// Ordered metadata list for every kernel emitted by [`emit_tile_gemm_module_llvm_ir`].
pub fn tile_module_kernel_metadata_list(bf16: Option<Bf16OperandAbi>) -> Vec<KernelMetadata> {
    let mut out = vec![tile_gemm_kernel_metadata(TILE_GEMM_F16)];
    if bf16.is_some() {
        out.push(tile_gemm_kernel_metadata(TILE_GEMM_BF16));
    }
    for &(name, _, _) in &LT_TILE_PAIRS {
        out.push(tile_lt_gemm_kernel_metadata(name));
    }
    if bf16.is_some() {
        out.push(tile_lt_gemm_kernel_metadata(TILE_LT_BF16));
    }
    out
}

const TILE_DATALAYOUT: &str = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9";

/// Emits the Tile GEMM LLVM module for `target`, or `None` on targets without MFMA.
///
/// `bf16` selects whether (and with which operand spelling) the BF16 kernels are included.
pub fn emit_tile_gemm_module_llvm_ir(
    target: IsaTarget,
    bf16: Option<Bf16OperandAbi>,
) -> Option<String> {
    if !tile_mfma_supported(target) {
        return None;
    }
    let bf16 = bf16.filter(|_| tile_bf16_mfma_supported(target));
    let mut out = String::with_capacity(256 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_tile_gemm'");
    let _ = writeln!(out, "target datalayout = \"{TILE_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare float @llvm.fma.f32(float, float, float) #1\n\
         declare float @llvm.fabs.f32(float) #1\n\
         declare float @llvm.exp2.f32(float) #1\n\
         declare float @llvm.maxnum.f32(float, float) #1\n\
         declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
    );
    match bf16 {
        Some(Bf16OperandAbi::I16) => out.push_str(
            "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16>, <4 x i16>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
        ),
        Some(Bf16OperandAbi::Bfloat) => out.push_str(
            "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x bfloat>, <4 x bfloat>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
        ),
        None => {}
    }
    out.push('\n');
    emit_tile_helpers(&mut out);

    emit_tile_kernel(
        &mut out,
        TileKernelSpec {
            name: TILE_GEMM_F16,
            a_elem: GlobalElem::F16,
            b_elem: GlobalElem::F16,
            mfma: MfmaKind::F16,
            is_lt: false,
        },
    );
    if let Some(abi) = bf16 {
        emit_tile_kernel(
            &mut out,
            TileKernelSpec {
                name: TILE_GEMM_BF16,
                a_elem: GlobalElem::Bf16,
                b_elem: GlobalElem::Bf16,
                mfma: MfmaKind::Bf16(abi),
                is_lt: false,
            },
        );
    }
    for &(name, a_elem, b_elem) in &LT_TILE_PAIRS {
        emit_tile_kernel(
            &mut out,
            TileKernelSpec {
                name,
                a_elem,
                b_elem,
                mfma: MfmaKind::F16,
                is_lt: true,
            },
        );
    }
    if let Some(abi) = bf16 {
        emit_tile_kernel(
            &mut out,
            TileKernelSpec {
                name: TILE_LT_BF16,
                a_elem: GlobalElem::Bf16,
                b_elem: GlobalElem::Bf16,
                mfma: MfmaKind::Bf16(abi),
                is_lt: true,
            },
        );
    }

    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"-wavefrontsize32,+wavefrontsize64\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str()
    );
    out.push_str("attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    out.push_str("attributes #2 = { convergent nocallback nofree nounwind willreturn }\n");
    out.push_str("attributes #3 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n");
    out.push_str("attributes #4 = { alwaysinline nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    Some(out)
}

/// Branchless bit-exact FP8 (`e4m3fn` / `e5m2`) -> `half` decoders, `bf16` RNE conversions, and
/// overflow-free tanh-GELU helper (`alwaysinline`).
fn emit_tile_helpers(out: &mut String) {
    out.push_str(
        "define internal half @__amda_e4m3_to_f16(i8 %b) #4 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %sb = and i16 %u, 128\n\
         \x20 %sign = shl i16 %sb, 8\n\
         \x20 %abs7 = and i16 %u, 127\n\
         \x20 %e4 = lshr i16 %abs7, 3\n\
         \x20 %m3 = and i16 %abs7, 7\n\
         \x20 %m64 = zext i16 %m3 to i64\n\
         \x20 %sh = shl i64 %m64, 3\n\
         \x20 %tbl = lshr i64 2531622854572480512, %sh\n\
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
         define internal half @__amda_e5m2_to_f16(i8 %b) #4 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %bits = shl i16 %u, 8\n\
         \x20 %h = bitcast i16 %bits to half\n\
         \x20 ret half %h\n\
         }\n\n\
         define internal float @__amda_bf16_to_f32(i16 %h) #4 {\n\
         entry:\n\
         \x20 %z = zext i16 %h to i32\n\
         \x20 %s = shl i32 %z, 16\n\
         \x20 %f = bitcast i32 %s to float\n\
         \x20 ret float %f\n\
         }\n\n\
         define internal i16 @__amda_f32_to_bf16(float %v) #4 {\n\
         entry:\n\
         \x20 %b = bitcast float %v to i32\n\
         \x20 %la = lshr i32 %b, 16\n\
         \x20 %lsb = and i32 %la, 1\n\
         \x20 %ra = add i32 %b, 32767\n\
         \x20 %r = add i32 %ra, %lsb\n\
         \x20 %nan = fcmp uno float %v, 0.0\n\
         \x20 %q = select i1 %nan, i32 2143289344, i32 %r\n\
         \x20 %s = lshr i32 %q, 16\n\
         \x20 %t = trunc i32 %s to i16\n\
         \x20 ret i16 %t\n\
         }\n\n\
         define internal float @__amda_gelu_tanh(float %x) #4 {\n\
         entry:\n\
         \x20 %x2 = fmul float %x, %x\n\
         \x20 %x3 = fmul float %x2, %x\n\
         \x20 %inner = call float @llvm.fma.f32(float %x3, float 0x3FA6E4E260000000, float %x)\n\
         \x20 %y = fmul float %inner, 0x3FE9884540000000\n\
         \x20 %ay = call float @llvm.fabs.f32(float %y)\n\
         \x20 %n2 = fmul float %ay, 0xC007154760000000\n\
         \x20 %e = call float @llvm.exp2.f32(float %n2)\n\
         \x20 %num = fsub float 1.0, %e\n\
         \x20 %den = fadd float 1.0, %e\n\
         \x20 %ta = fdiv float %num, %den\n\
         \x20 %neg = fcmp olt float %y, 0.0\n\
         \x20 %nta = fneg float %ta\n\
         \x20 %th = select i1 %neg, float %nta, float %ta\n\
         \x20 %p1 = fadd float 1.0, %th\n\
         \x20 %hx = fmul float %x, 0.5\n\
         \x20 %res = fmul float %hx, %p1\n\
         \x20 ret float %res\n\
         }\n\n",
    );
}

fn emit_decode_to_lds_elem(out: &mut String, dst: &str, raw: &str, elem: GlobalElem) {
    match elem {
        GlobalElem::F16 | GlobalElem::Bf16 => {
            let _ = writeln!(out, "  {dst} = bitcast {gt} {raw} to {gt}", gt = elem.global_ty());
        }
        GlobalElem::E4m3 => {
            let _ = writeln!(out, "  {dst} = call half @__amda_e4m3_to_f16(i8 {raw})");
        }
        GlobalElem::E5m2 => {
            let _ = writeln!(out, "  {dst} = call half @__amda_e5m2_to_f16(i8 {raw})");
        }
    }
}

fn emit_tile_kernel(out: &mut String, spec: TileKernelSpec) {
    let name = spec.name;
    let st = spec.mfma.lds_ty();
    let zero = spec.mfma.lds_zero();
    let _ = writeln!(
        out,
        "@{name}.lds_a = internal addrspace(3) global [{lds} x {st}] undef, align 16\n\
         @{name}.lds_b = internal addrspace(3) global [{lds} x {st}] undef, align 16\n",
        lds = 2 * TILE_LDS_BUF_ELEMS
    );
    if spec.is_lt {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
             i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
             i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_kind, ptr addrspace(1) %bias_ptr, \
             ptr addrspace(1) %a_scale_ptr, ptr addrspace(1) %b_scale_ptr, i32 %flags) #0 {{"
        );
    } else {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
             i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
             i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_f32) #0 {{"
        );
    }
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %row_base = shl i32 %bx, 6\n\
         \x20 %col_base = shl i32 %by, 6\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %a_off = mul i64 %bz64, %sa\n\
         \x20 %b_off = mul i64 %bz64, %sb\n\
         \x20 %c_off = mul i64 %bz64, %sc\n\
         \x20 %ta_nz = icmp ne i32 %ta, 0\n\
         \x20 %tb_nz = icmp ne i32 %tb, 0\n\
         \x20 %lda64 = zext i32 %lda to i64\n\
         \x20 %ldb64 = zext i32 %ldb to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %tid_d4 = lshr i32 %tid, 2\n\
         \x20 %tid_m4 = and i32 %tid, 3\n\
         \x20 %kq_c = shl i32 %tid_m4, 3\n\
         \x20 %tid_m64 = and i32 %tid, 63\n\
         \x20 %tid_d64 = lshr i32 %tid, 6\n\
         \x20 %kq_s = shl i32 %tid_d64, 3\n\
         \x20 %a_row = select i1 %ta_nz, i32 %tid_d4, i32 %tid_m64\n\
         \x20 %a_kq = select i1 %ta_nz, i32 %kq_c, i32 %kq_s\n\
         \x20 %b_col = select i1 %tb_nz, i32 %tid_m64, i32 %tid_d4\n\
         \x20 %b_kq = select i1 %tb_nz, i32 %kq_s, i32 %kq_c\n\
         \x20 %a_row_g = add i32 %row_base, %a_row\n\
         \x20 %a_row_ok = icmp ult i32 %a_row_g, %m\n\
         \x20 %a_row_g64 = zext i32 %a_row_g to i64\n\
         \x20 %a_row_ld = mul i64 %a_row_g64, %lda64\n\
         \x20 %b_col_g = add i32 %col_base, %b_col\n\
         \x20 %b_col_ok = icmp ult i32 %b_col_g, %n\n\
         \x20 %b_col_g64 = zext i32 %b_col_g to i64\n\
         \x20 %b_col_ld = mul i64 %b_col_g64, %ldb64\n\
         \x20 %a_st_row = mul i32 %a_row, {rs}\n\
         \x20 %a_st_idx = add i32 %a_st_row, %a_kq\n\
         \x20 %b_st_row = mul i32 %b_col, {rs}\n\
         \x20 %b_st_idx = add i32 %b_st_row, %b_kq\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl i32 %lg, 2\n\
         \x20 %w_and1 = and i32 %wave, 1\n\
         \x20 %wm = shl i32 %w_and1, 5\n\
         \x20 %w_shr1 = lshr i32 %wave, 1\n\
         \x20 %wn = shl i32 %w_shr1, 5\n",
        rs = TILE_LDS_ROW
    );
    for (tag, base, off) in [("a0", "%wm", 0), ("a1", "%wm", 16), ("b0", "%wn", 0), ("b1", "%wn", 16)] {
        let _ = write!(
            out,
            "  %{tag}_r0 = add i32 {base}, %l16\n  %{tag}_r = add i32 %{tag}_r0, {off}\n  \
             %{tag}_rs = mul i32 %{tag}_r, {rs}\n  %{tag}_idx = add i32 %{tag}_rs, %lk\n",
            rs = TILE_LDS_ROW
        );
    }

    if spec.is_lt {
        out.push_str(
            "  %as_i = ptrtoint ptr addrspace(1) %a_scale_ptr to i64\n\
             \x20 %as_nz = icmp ne i64 %as_i, 0\n\
             \x20 br i1 %as_nz, label %as_ld, label %bs_chk\n\
             as_ld:\n\
             \x20 %as_v = load float, ptr addrspace(1) %a_scale_ptr, align 4\n\
             \x20 %al_a = fmul float %alpha_in, %as_v\n\
             \x20 br label %bs_chk\n\
             bs_chk:\n\
             \x20 %al1 = phi float [ %alpha_in, %entry ], [ %al_a, %as_ld ]\n\
             \x20 %bs_i = ptrtoint ptr addrspace(1) %b_scale_ptr to i64\n\
             \x20 %bs_nz = icmp ne i64 %bs_i, 0\n\
             \x20 br i1 %bs_nz, label %bs_ld, label %k_chk\n\
             bs_ld:\n\
             \x20 %bs_v = load float, ptr addrspace(1) %b_scale_ptr, align 4\n\
             \x20 %al_b = fmul float %al1, %bs_v\n\
             \x20 br label %k_chk\n\
             k_chk:\n\
             \x20 %alpha = phi float [ %al1, %bs_chk ], [ %al_b, %bs_ld ]\n",
        );
    } else {
        out.push_str("  br label %k_chk\n\nk_chk:\n  %alpha = fadd float %alpha_in, 0.0\n");
    }
    // Guard k == 0 so callers passing null A / B with k == 0 skip staging and go straight to beta*C.
    out.push_str("  %k_zero = icmp eq i32 %k, 0\n  br i1 %k_zero, label %epi, label %pro\n\npro:\n");

    let emit_stage = |out: &mut String, pfx: &str, kbase: &str| {
        for (op, elem, base, off, kq, line_ok, line_ld, gidx, tr) in [
            ("a", spec.a_elem, "%A", "%a_off", "%a_kq", "%a_row_ok", "%a_row_ld", "%a_row_g64", "%ta_nz"),
            ("b", spec.b_elem, "%B", "%b_off", "%b_kq", "%b_col_ok", "%b_col_ld", "%b_col_g64", "%tb_nz"),
        ] {
            let ld = if op == "a" { "%lda64" } else { "%ldb64" };
            let gt = elem.global_ty();
            let ga = elem.global_align();
            for e in 0..8 {
                let v = format!("{pfx}{op}{e}");
                let _ = write!(
                    out,
                    "  %{v}_kl = add i32 {kq}, {e}\n  %{v}_k = add i32 {kbase}, %{v}_kl\n  \
                     %{v}_kok = icmp ult i32 %{v}_k, %k\n  %{v}_ok = and i1 {line_ok}, %{v}_kok\n  \
                     %{v}_k64 = zext i32 %{v}_k to i64\n  %{v}_ic = add i64 {line_ld}, %{v}_k64\n  \
                     %{v}_ks = mul i64 %{v}_k64, {ld}\n  %{v}_is = add i64 %{v}_ks, {gidx}\n"
                );
                if op == "a" {
                    let _ = writeln!(out, "  %{v}_i0 = select i1 {tr}, i64 %{v}_ic, i64 %{v}_is");
                } else {
                    let _ = writeln!(out, "  %{v}_i0 = select i1 {tr}, i64 %{v}_is, i64 %{v}_ic");
                }
                let _ = write!(
                    out,
                    "  %{v}_i1 = add i64 %{v}_i0, {off}\n  %{v}_i = select i1 %{v}_ok, i64 %{v}_i1, i64 {off}\n  \
                     %{v}_p = getelementptr inbounds {gt}, ptr addrspace(1) {base}, i64 %{v}_i\n  \
                     %{v}_ld = load {gt}, ptr addrspace(1) %{v}_p, align {ga}\n"
                );
                let dec = format!("%{v}_dec");
                emit_decode_to_lds_elem(out, &dec, &format!("%{v}_ld"), elem);
                let _ = writeln!(out, "  %{v}_val = select i1 %{v}_ok, {st} {dec}, {st} {zero}");
            }
            for half in 0..2 {
                let h = format!("{pfx}{op}h{half}");
                let _ = writeln!(
                    out,
                    "  %{h}_v0 = insertelement <4 x {st}> poison, {st} %{pfx}{op}{}_val, i32 0",
                    4 * half
                );
                for lane in 1..4 {
                    let _ = writeln!(
                        out,
                        "  %{h}_v{lane} = insertelement <4 x {st}> %{h}_v{}, {st} %{pfx}{op}{}_val, i32 {lane}",
                        lane - 1,
                        4 * half + lane
                    );
                }
            }
        }
    };
    let emit_lds_store = |out: &mut String, pfx: &str, buf_off: &str| {
        for op in ["a", "b"] {
            for half in 0..2 {
                let h = format!("{pfx}{op}h{half}");
                let _ = write!(
                    out,
                    "  %{h}_si0 = add i32 %{op}_st_idx, {buf_off}\n  %{h}_si = add i32 %{h}_si0, {}\n  \
                     %{h}_sp = getelementptr inbounds {st}, ptr addrspace(3) @{name}.lds_{op}, i32 %{h}_si\n  \
                     store <4 x {st}> %{h}_v3, ptr addrspace(3) %{h}_sp, align 8\n",
                    4 * half
                );
            }
        }
    };
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";

    emit_stage(out, "p", "0");
    emit_lds_store(out, "p", "0");
    out.push_str(barrier);
    out.push_str("  br label %kloop\n\nkloop:\n  %k0 = phi i32 [ 0, %pro ], [ %k0n, %kbody ]\n");
    out.push_str("  %buf = phi i32 [ 0, %pro ], [ %bufn, %kbody ]\n");
    for acc in ["00", "01", "10", "11"] {
        let _ = writeln!(
            out,
            "  %acc{acc} = phi <4 x float> [ zeroinitializer, %pro ], [ %n{acc}, %kbody ]"
        );
    }
    out.push_str("  %kdone = icmp uge i32 %k0, %k\n  br i1 %kdone, label %epi, label %kbody\n\nkbody:\n");
    let _ = writeln!(out, "  %k0n = add i32 %k0, {TILE_BK}");
    emit_stage(out, "n", "%k0n");
    let _ = writeln!(out, "  %buf_off = mul i32 %buf, {TILE_LDS_BUF_ELEMS}");

    let (intr, opty) = match spec.mfma {
        MfmaKind::F16 => ("llvm.amdgcn.mfma.f32.16x16x16f16", "<4 x half>"),
        MfmaKind::Bf16(Bf16OperandAbi::I16) => ("llvm.amdgcn.mfma.f32.16x16x16bf16.1k", "<4 x i16>"),
        MfmaKind::Bf16(Bf16OperandAbi::Bfloat) => {
            ("llvm.amdgcn.mfma.f32.16x16x16bf16.1k", "<4 x bfloat>")
        }
    };
    let bfloat = matches!(spec.mfma, MfmaKind::Bf16(Bf16OperandAbi::Bfloat));
    let mut cur = ["%acc00", "%acc01", "%acc10", "%acc11"].map(str::to_owned);
    for ks in [0u32, 16] {
        for (tag, lds) in [("a0", "a"), ("a1", "a"), ("b0", "b"), ("b1", "b")] {
            let f = format!("{tag}k{ks}");
            let _ = write!(
                out,
                "  %{f}_i0 = add i32 %{tag}_idx, %buf_off\n  %{f}_i = add i32 %{f}_i0, {ks}\n  \
                 %{f}_fp = getelementptr inbounds {st}, ptr addrspace(3) @{name}.lds_{lds}, i32 %{f}_i\n  \
                 %{f}_f = load <4 x {st}>, ptr addrspace(3) %{f}_fp, align 8\n"
            );
            if bfloat {
                let _ = writeln!(out, "  %{f}_fb = bitcast <4 x i16> %{f}_f to <4 x bfloat>");
            }
        }
        let frag = |tag: &str| {
            if bfloat {
                format!("%{tag}k{ks}_fb")
            } else {
                format!("%{tag}k{ks}_f")
            }
        };
        for (slot, (acc, a, b)) in [("00", "a0", "b0"), ("01", "a0", "b1"), ("10", "a1", "b0"), ("11", "a1", "b1")]
            .into_iter()
            .enumerate()
        {
            let dst = if ks == 16 { format!("%n{acc}") } else { format!("%m{acc}") };
            let _ = writeln!(
                out,
                "  {dst} = call <4 x float> @{intr}({opty} {}, {opty} {}, <4 x float> {}, i32 0, i32 0, i32 0)",
                frag(a),
                frag(b),
                cur[slot]
            );
            cur[slot] = dst;
        }
    }
    out.push_str("  %bufn = xor i32 %buf, 1\n");
    let _ = writeln!(out, "  %nbuf_off = mul i32 %bufn, {TILE_LDS_BUF_ELEMS}");
    emit_lds_store(out, "n", "%nbuf_off");
    out.push_str(barrier);
    out.push_str("  br label %kloop\n\nepi:\n");
    for acc in ["00", "01", "10", "11"] {
        let _ = writeln!(
            out,
            "  %f{acc} = phi <4 x float> [ zeroinitializer, %k_chk ], [ %acc{acc}, %kloop ]"
        );
    }
    out.push_str(
        "  %beta_nz = fcmp une float %beta, 0.0\n\
         \x20 %row_w = add i32 %row_base, %wm\n\
         \x20 %col_w = add i32 %col_base, %wn\n\
         \x20 %lg4 = shl i32 %lg, 2\n",
    );
    if spec.is_lt {
        out.push_str(
            "  %of32 = icmp eq i32 %out_kind, 1\n\
             \x20 %obf16 = icmp eq i32 %out_kind, 2\n\
             \x20 %fl_bi = and i32 %flags, 16\n\
             \x20 %bp_i = ptrtoint ptr addrspace(1) %bias_ptr to i64\n\
             \x20 %bp_nz = icmp ne i64 %bp_i, 0\n\
             \x20 %fl_bi_nz = icmp ne i32 %fl_bi, 0\n\
             \x20 %has_bias = and i1 %fl_bi_nz, %bp_nz\n\
             \x20 %bty_s = lshr i32 %flags, 5\n\
             \x20 %bty = and i32 %bty_s, 3\n\
             \x20 %bi_f16 = icmp eq i32 %bty, 1\n\
             \x20 %bi_bf16 = icmp eq i32 %bty, 2\n\
             \x20 %fl_bc = and i32 %flags, 128\n\
             \x20 %bi_col = icmp ne i32 %fl_bc, 0\n\
             \x20 %act = and i32 %flags, 15\n\
             \x20 %is_relu = icmp eq i32 %act, 1\n\
             \x20 %is_gelu = icmp eq i32 %act, 2\n",
        );
    } else {
        let is_bf16 = matches!(spec.mfma, MfmaKind::Bf16(_));
        let _ = writeln!(
            out,
            "  %of32 = icmp ne i32 %out_f32, 0\n  %obf16 = icmp eq i32 %out_f32, {}",
            if is_bf16 { "0" } else { "2" }
        );
    }

    let mut first = true;
    let mut prev_next = String::new();
    for (acc, tm, tn) in [("00", 0, 0), ("01", 0, 16), ("10", 16, 0), ("11", 16, 16)] {
        for e in 0..4 {
            let t = format!("{acc}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_next}:");
            }
            first = false;
            emit_epilogue_elem(out, &t, acc, e, tm + e, tn, spec.is_lt);
            prev_next = format!("nx{t}");
        }
    }
    let _ = writeln!(out, "{prev_next}:\n  ret void\n}}\n");
}

fn emit_epilogue_elem(
    out: &mut String,
    t: &str,
    acc: &str,
    e: u32,
    roff: u32,
    tn: u32,
    is_lt: bool,
) {
    let _ = write!(
        out,
        "  %r{t}a = add i32 %row_w, {roff}\n  %r{t} = add i32 %r{t}a, %lg4\n  \
         %c{t}a = add i32 %col_w, {tn}\n  %c{t} = add i32 %c{t}a, %l16\n  \
         %rok{t} = icmp ult i32 %r{t}, %m\n  %cok{t} = icmp ult i32 %c{t}, %n\n  \
         %ok{t} = and i1 %rok{t}, %cok{t}\n  br i1 %ok{t}, label %st{t}, label %nx{t}\n\
         st{t}:\n  %v{t}r = extractelement <4 x float> %f{acc}, i32 {e}\n  \
         %v{t}0 = fmul float %v{t}r, %alpha\n  %r{t}64 = zext i32 %r{t} to i64\n  \
         %c{t}64 = zext i32 %c{t} to i64\n  %ci{t}a = mul i64 %c{t}64, %ldc64\n  \
         %ci{t}b = add i64 %ci{t}a, %r{t}64\n  %ci{t} = add i64 %ci{t}b, %c_off\n  \
         br i1 %beta_nz, label %bl{t}, label %ba{t}\n"
    );
    let _ = write!(
        out,
        "bl{t}:\n  br i1 %of32, label %blf{t}, label %bl16_{t}\n\
         blf{t}:\n  %pbf{t} = getelementptr inbounds float, ptr addrspace(1) %C, i64 %ci{t}\n  \
         %obf{t} = load float, ptr addrspace(1) %pbf{t}, align 4\n  br label %bm{t}\n\
         bl16_{t}:\n  br i1 %obf16, label %blb{t}, label %blh{t}\n\
         blh{t}:\n  %pbh{t} = getelementptr inbounds half, ptr addrspace(1) %C, i64 %ci{t}\n  \
         %obh{t} = load half, ptr addrspace(1) %pbh{t}, align 2\n  \
         %obhf{t} = fpext half %obh{t} to float\n  br label %bm{t}\n\
         blb{t}:\n  %pbb{t} = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %ci{t}\n  \
         %obb{t} = load i16, ptr addrspace(1) %pbb{t}, align 2\n  \
         %obbf{t} = call float @__amda_bf16_to_f32(i16 %obb{t})\n  br label %bm{t}\n\
         bm{t}:\n  %oldc{t} = phi float [ %obf{t}, %blf{t} ], [ %obhf{t}, %blh{t} ], [ %obbf{t}, %blb{t} ]\n  \
         %vb{t} = call float @llvm.fma.f32(float %beta, float %oldc{t}, float %v{t}0)\n  br label %ba{t}\n\
         ba{t}:\n  %v{t}1 = phi float [ %v{t}0, %st{t} ], [ %vb{t}, %bm{t} ]\n"
    );
    let val_reg = if is_lt {
        let _ = write!(
            out,
            "  br i1 %has_bias, label %bi{t}, label %ac{t}\n\
             bi{t}:\n  %bix{t} = select i1 %bi_col, i32 %c{t}, i32 %r{t}\n  \
             %bix64_{t} = zext i32 %bix{t} to i64\n  \
             br i1 %bi_f16, label %bih{t}, label %bi2_{t}\n\
             bih{t}:\n  %bp_h{t} = getelementptr inbounds half, ptr addrspace(1) %bias_ptr, i64 %bix64_{t}\n  \
             %bv_h{t} = load half, ptr addrspace(1) %bp_h{t}, align 2\n  \
             %bv_hf{t} = fpext half %bv_h{t} to float\n  br label %bim{t}\n\
             bi2_{t}:\n  br i1 %bi_bf16, label %bib{t}, label %bif{t}\n\
             bib{t}:\n  %bp_b{t} = getelementptr inbounds i16, ptr addrspace(1) %bias_ptr, i64 %bix64_{t}\n  \
             %bv_b{t} = load i16, ptr addrspace(1) %bp_b{t}, align 2\n  \
             %bv_bf{t} = call float @__amda_bf16_to_f32(i16 %bv_b{t})\n  br label %bim{t}\n\
             bif{t}:\n  %bp_f{t} = getelementptr inbounds float, ptr addrspace(1) %bias_ptr, i64 %bix64_{t}\n  \
             %bv_f{t} = load float, ptr addrspace(1) %bp_f{t}, align 4\n  br label %bim{t}\n\
             bim{t}:\n  %bval{t} = phi float [ %bv_hf{t}, %bih{t} ], [ %bv_bf{t}, %bib{t} ], [ %bv_f{t}, %bif{t} ]\n  \
             %vbi{t} = fadd float %v{t}1, %bval{t}\n  br label %ac{t}\n\
             ac{t}:\n  %v{t}2 = phi float [ %v{t}1, %ba{t} ], [ %vbi{t}, %bim{t} ]\n  \
             %vr{t} = call float @llvm.maxnum.f32(float %v{t}2, float 0.0)\n  \
             %v{t}3 = select i1 %is_relu, float %vr{t}, float %v{t}2\n  \
             br i1 %is_gelu, label %ge{t}, label %wr{t}\n\
             ge{t}:\n  %vg{t} = call float @__amda_gelu_tanh(float %v{t}3)\n  br label %wr{t}\n\
             wr{t}:\n  %v{t}f = phi float [ %v{t}3, %ac{t} ], [ %vg{t}, %ge{t} ]\n"
        );
        format!("%v{t}f")
    } else {
        format!("%v{t}1")
    };
    let _ = write!(
        out,
        "  br i1 %of32, label %sf{t}, label %s16_{t}\n\
         sf{t}:\n  %pf{t} = getelementptr inbounds float, ptr addrspace(1) %C, i64 %ci{t}\n  \
         store float {val_reg}, ptr addrspace(1) %pf{t}, align 4\n  br label %nx{t}\n\
         s16_{t}:\n  br i1 %obf16, label %sb{t}, label %sh{t}\n\
         sh{t}:\n  %ph{t} = getelementptr inbounds half, ptr addrspace(1) %C, i64 %ci{t}\n  \
         %hh{t} = fptrunc float {val_reg} to half\n  \
         store half %hh{t}, ptr addrspace(1) %ph{t}, align 2\n  br label %nx{t}\n\
         sb{t}:\n  %pb{t} = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %ci{t}\n  \
         %hb{t} = call i16 @__amda_f32_to_bf16(float {val_reg})\n  \
         store i16 %hb{t}, ptr addrspace(1) %pb{t}, align 2\n  br label %nx{t}\n"
    );
    let _ = GlobalElem::F16.suffix();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::validate_llvm_ir;

    #[test]
    fn tile_module_request_detection_handles_whitespace_and_nul() {
        assert!(is_tile_gemm_module_request(b"; AMDA_TILE_GEMM_MODULE\0"));
        assert!(is_tile_gemm_module_request(b"  \n; AMDA_TILE_GEMM_MODULE v4"));
        assert!(!is_tile_gemm_module_request(b".version 7.8"));
        assert!(!is_tile_gemm_module_request(b""));
    }

    #[test]
    fn tile_module_emits_mfma_and_fp8_lt_kernels_only_on_cdna() {
        assert!(emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx1100, None).is_none());
        let ir = emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx942, Some(Bf16OperandAbi::I16))
            .expect("gfx942 module");
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16"));
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16bf16.1k"));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMM_F16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMM_BF16}(")));
        assert!(ir.contains("define amdgpu_kernel void @amda_tile_gemm_lt_e4m3_e4m3("));
        assert!(ir.contains("define amdgpu_kernel void @amda_tile_gemm_lt_bf16_bf16("));
        validate_llvm_ir(&ir).expect("tile module validates");

        let ir908 = emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx908, Some(Bf16OperandAbi::I16))
            .expect("gfx908 module");
        assert!(!ir908.contains(TILE_GEMM_BF16));
        assert!(!ir908.contains("amda_tile_gemm_lt_bf16_bf16"));
        assert!(ir908.contains("amda_tile_gemm_lt_e4m3_e5m2"));
        validate_llvm_ir(&ir908).expect("gfx908 tile module validates");

        let irb = emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx90a, Some(Bf16OperandAbi::Bfloat))
            .expect("gfx90a module");
        assert!(irb.contains("<4 x bfloat>"));
        validate_llvm_ir(&irb).expect("bfloat tile module validates");
    }

    #[test]
    fn tile_kernel_args_match_ptx_and_lt_gemm_abis() {
        let args = tile_gemm_kernel_args();
        let offsets: Vec<u32> = args.iter().map(|a| a.offset).collect();
        assert_eq!(
            offsets,
            vec![0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84, 88]
        );
        let lt_args = tile_lt_gemm_kernel_args();
        let lt_offsets: Vec<u32> = lt_args.iter().map(|a| a.offset).collect();
        assert_eq!(
            lt_offsets,
            vec![
                0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84, 88, 96, 104, 112, 120
            ]
        );
        let meta = tile_gemm_kernel_metadata(TILE_GEMM_F16);
        assert_eq!(meta.kernarg_segment_size, 96);
        assert_eq!(meta.group_segment_fixed_size, 18432);
        assert_eq!(meta.symbol, "amda_tile_gemm_f16.kd");
        assert_eq!(tile_lt_kernel_name("e4m3", "e5m2"), "amda_tile_gemm_lt_e4m3_e5m2");
    }
}
