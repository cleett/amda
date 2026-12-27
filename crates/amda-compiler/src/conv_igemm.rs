//! Native CDNA3/CDNA4 MFMA Zero-Workspace Implicit GEMM for 2D Convolution.
//!
//! Emits LLVM AMDGPU IR for `gfx942` and `gfx950` packaged into `core_builtin.amda-aot`
//! under [`CONV_IGEMM_AOT_TAG`] (and loadable via the `; AMDA_CONV_IGEMM_MODULE` sentinel):
//!
//! * `amda_conv_igemm_f16_mfma` — `64×64` tile, `BK = 32`, `v_mfma_f32_16x16x16_f16`, 16 KiB LDS
//! * `amda_conv_igemm_bf16_mfma` — `64×64` tile, `BK = 32`, `v_mfma_f32_16x16x16_bf16`, 16 KiB LDS
//! * `amda_conv_igemm_f16_mfma_128x64` — `128×64` tile, `BK = 32`, `v_mfma_f32_16x16x16_f16`, 24 KiB LDS
//! * `amda_conv_igemm_bf16_mfma_128x64` — `128×64` tile, `BK = 32`, `v_mfma_f32_16x16x16_bf16`, 24 KiB LDS
//! * `amda_conv_igemm_f32_mfma` — `64×64` tile, `BK = 16`, `v_mfma_f32_16x16x4_f32`, 16 KiB LDS
//!
//! All five kernels share a single 144-byte kernarg ABI supporting:
//! * Both **NHWC** (`flags & 1 != 0`) and **NCHW** (`flags & 1 == 0`) dense layouts
//! * Arbitrary group counts via `grid.z = G`
//! * Double-buffered XOR-swizzled LDS (zero padding, 1 barrier per K-slab)
//! * Host-precomputed magic-mul division for `(n, oh, ow)` and `(r, s, c)` (zero hardware `udiv`)
//! * Fused register epilogue: `y = relu?(acc + scale * z + bias)` with `f32`/`f16`/`bf16` bias

use crate::tile::Bf16OperandAbi;
use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the native MFMA conv iGEMM module.
pub const CONV_IGEMM_MODULE_SENTINEL: &str = "; AMDA_CONV_IGEMM_MODULE";
/// AOT bundle / cache key tag for [`emit_conv_igemm_module_llvm_ir`].
pub const CONV_IGEMM_AOT_TAG: &[u8] = b"; AMDA_CONV_IGEMM_MODULE v2";

/// Kernel name: FP16 `64×64×32` MFMA implicit GEMM.
pub const CONV_IGEMM_F16_MFMA: &str = "amda_conv_igemm_f16_mfma";
/// Kernel name: BF16 `64×64×32` MFMA implicit GEMM.
pub const CONV_IGEMM_BF16_MFMA: &str = "amda_conv_igemm_bf16_mfma";
/// Kernel name: FP16 `128×64×32` MFMA implicit GEMM.
pub const CONV_IGEMM_F16_MFMA_128X64: &str = "amda_conv_igemm_f16_mfma_128x64";
/// Kernel name: BF16 `128×64×32` MFMA implicit GEMM.
pub const CONV_IGEMM_BF16_MFMA_128X64: &str = "amda_conv_igemm_bf16_mfma_128x64";
/// Kernel name: FP32 `64×64×16` MFMA implicit GEMM.
pub const CONV_IGEMM_F32_MFMA: &str = "amda_conv_igemm_f32_mfma";

/// Threads per workgroup for all conv iGEMM kernels (4 Wave64s).
pub const CONV_IGEMM_BLOCK_THREADS: u32 = 256;
/// Shared kernarg size (5 pointers + 27 u32/i32/f32 scalars = 148 B).
pub const CONV_IGEMM_KERNARG_BYTES: u32 = 148;
/// Number of kernels exported by the conv iGEMM module.
pub const CONV_IGEMM_KERNEL_COUNT: usize = 5;

const DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-",
    "p7:160:256:256:32-p8:128:128-p9:192:256:256:32-i64:64-v16:16-v24:32-",
    "v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-",
    "n32:64-S32-A5-G1-ni:7:8:9"
);

/// Returns `true` when `data` (optionally NUL-terminated) requests the conv iGEMM module.
pub fn is_conv_igemm_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(CONV_IGEMM_MODULE_SENTINEL.as_bytes())
}

/// Returns `true` for CDNA3/CDNA4 targets supported by the native MFMA conv iGEMM bundle.
pub const fn conv_igemm_supported(target: IsaTarget) -> bool {
    matches!(target, IsaTarget::Gfx942 | IsaTarget::Gfx950)
}

fn buf_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 8,
        value_kind: ValueKind::GlobalBuffer,
    }
}

fn byval_arg(name: &str, offset: u32, size: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size,
        value_kind: ValueKind::ByValue,
    }
}

/// Shared 144-byte kernel argument metadata for all five conv iGEMM kernels.
pub fn conv_igemm_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        buf_arg("X", 0),
        buf_arg("W", 8),
        buf_arg("Y", 16),
        buf_arg("Z", 24),
        buf_arg("Bias", 32),
        byval_arg("N", 40, 4),
        byval_arg("C_g", 44, 4),
        byval_arg("K_g", 48, 4),
        byval_arg("H", 52, 4),
        byval_arg("W_in", 56, 4),
        byval_arg("R", 60, 4),
        byval_arg("S", 64, 4),
        byval_arg("OH", 68, 4),
        byval_arg("OW", 72, 4),
        byval_arg("sh", 76, 4),
        byval_arg("sw", 80, 4),
        byval_arg("dh", 84, 4),
        byval_arg("dw", 88, 4),
        byval_arg("ph", 92, 4),
        byval_arg("pw", 96, 4),
        byval_arg("flags", 100, 4),
        byval_arg("scale", 104, 4),
        byval_arg("bias_str", 108, 4),
        byval_arg("m_sp", 112, 4),
        byval_arg("s_sp", 116, 4),
        byval_arg("m_ow", 120, 4),
        byval_arg("s_ow", 124, 4),
        byval_arg("m_c", 128, 4),
        byval_arg("s_c", 132, 4),
        byval_arg("m_s", 136, 4),
        byval_arg("s_s", 140, 4),
        byval_arg("G", 144, 4),
    ]
}

/// Metadata entries for all five kernels emitted by [`emit_conv_igemm_module_llvm_ir`].
pub fn conv_igemm_module_kernel_metadata_list() -> Vec<KernelMetadata> {
    let args = conv_igemm_kernel_args();
    let mk = |name: &str, lds_bytes: u32| KernelMetadata {
        name: name.to_owned(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: CONV_IGEMM_KERNARG_BYTES,
        group_segment_fixed_size: lds_bytes,
        private_segment_fixed_size: 0,
        wavefront_size: 64,
        max_flat_workgroup_size: CONV_IGEMM_BLOCK_THREADS,
        args: args.clone(),
    };
    vec![
        mk(CONV_IGEMM_F16_MFMA, 16 * 1024),
        mk(CONV_IGEMM_BF16_MFMA, 16 * 1024),
        mk(CONV_IGEMM_F16_MFMA_128X64, 24 * 1024),
        mk(CONV_IGEMM_BF16_MFMA_128X64, 24 * 1024),
        mk(CONV_IGEMM_F32_MFMA, 16 * 1024),
    ]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ElemKind {
    F16,
    Bf16,
    F32,
}

impl ElemKind {
    fn is_f32(self) -> bool {
        self == Self::F32
    }
    fn llvm_elem_ty(self) -> &'static str {
        match self {
            Self::F16 => "half",
            Self::Bf16 => "i16",
            Self::F32 => "float",
        }
    }
    fn zero_lit(self) -> &'static str {
        match self {
            Self::F16 => "0xH0000",
            Self::Bf16 => "0",
            Self::F32 => "0.0",
        }
    }
}

/// Emits the complete CDNA3/4 MFMA implicit GEMM LLVM IR module for `target`.
pub fn emit_conv_igemm_module_llvm_ir(
    target: IsaTarget,
    bf16_abi: Bf16OperandAbi,
) -> Option<String> {
    if !conv_igemm_supported(target) {
        return None;
    }
    let bf_elem = match bf16_abi {
        Bf16OperandAbi::I16 => "i16",
        Bf16OperandAbi::Bfloat => "bfloat",
    };
    let mut out = String::with_capacity(96 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_conv_igemm'");
    let _ = writeln!(out, "target datalayout = \"{DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");
    let _ = write!(
        out,
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
         declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x {bf_elem}>, <4 x {bf_elem}>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
         declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float, float, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\n"
    );

    emit_fast_div_helper(&mut out);
    emit_decode_bias_helper(&mut out);

    emit_conv_igemm_kernel(&mut out, CONV_IGEMM_F16_MFMA, ElemKind::F16, bf16_abi, 64, 64, 32);
    emit_conv_igemm_kernel(&mut out, CONV_IGEMM_BF16_MFMA, ElemKind::Bf16, bf16_abi, 64, 64, 32);
    emit_conv_igemm_kernel(
        &mut out,
        CONV_IGEMM_F16_MFMA_128X64,
        ElemKind::F16,
        bf16_abi,
        128,
        64,
        32,
    );
    emit_conv_igemm_kernel(
        &mut out,
        CONV_IGEMM_BF16_MFMA_128X64,
        ElemKind::Bf16,
        bf16_abi,
        128,
        64,
        32,
    );
    emit_conv_igemm_kernel(&mut out, CONV_IGEMM_F32_MFMA, ElemKind::F32, bf16_abi, 64, 64, 16);

    out.push_str(
        "attributes #0 = { nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" }\n\
         attributes #1 = { nounwind readnone speculatable willreturn }\n\
         attributes #2 = { convergent nounwind }\n\
         attributes #3 = { convergent nounwind readnone willreturn }\n\
         attributes #4 = { alwaysinline nounwind readnone willreturn }\n\
         attributes #5 = { alwaysinline nounwind readonly willreturn }\n",
    );
    Some(out)
}

fn emit_fast_div_helper(out: &mut String) {
    out.push_str(
        "define internal i32 @fast_div(i32 %x, i32 %mul, i32 %shift) #4 {\n\
         \x20 %is_z = icmp eq i32 %mul, 0\n\
         \x20 %x64 = zext i32 %x to i64\n\
         \x20 %m64 = zext i32 %mul to i64\n\
         \x20 %p = mul nuw i64 %x64, %m64\n\
         \x20 %hi64 = lshr i64 %p, 32\n\
         \x20 %hi = trunc i64 %hi64 to i32\n\
         \x20 %q0 = lshr i32 %hi, %shift\n\
         \x20 %q = select i1 %is_z, i32 %x, i32 %q0\n\
         \x20 ret i32 %q\n\
         }\n\n",
    );
}

fn emit_decode_bias_helper(out: &mut String) {
    out.push_str(
        "define internal float @load_bias(ptr addrspace(1) %bias, i32 %idx, i32 %flags) #5 {\n\
         \x20 %is_f32_b = and i32 %flags, 4\n\
         \x20 %is_f32 = icmp ne i32 %is_f32_b, 0\n\
         \x20 %idx64 = zext i32 %idx to i64\n\
         \x20 br i1 %is_f32, label %b_f32, label %b_16\n\
         b_f32:\n\
         \x20 %pf = getelementptr inbounds float, ptr addrspace(1) %bias, i64 %idx64\n\
         \x20 %vf = load float, ptr addrspace(1) %pf, align 4\n\
         \x20 ret float %vf\n\
         b_16:\n\
         \x20 %is_bf_b = and i32 %flags, 8\n\
         \x20 %is_bf = icmp ne i32 %is_bf_b, 0\n\
         \x20 %ph = getelementptr inbounds i16, ptr addrspace(1) %bias, i64 %idx64\n\
         \x20 %vh = load i16, ptr addrspace(1) %ph, align 2\n\
         \x20 br i1 %is_bf, label %b_bf16, label %b_f16\n\
         b_bf16:\n\
         \x20 %bu = zext i16 %vh to i32\n\
         \x20 %bs = shl i32 %bu, 16\n\
         \x20 %bv = bitcast i32 %bs to float\n\
         \x20 ret float %bv\n\
         b_f16:\n\
         \x20 %hv = bitcast i16 %vh to half\n\
         \x20 %fv = fpext half %hv to float\n\
         \x20 ret float %fv\n\
         }\n\n",
    );
}

/// Emits a zero-workspace double-buffered MFMA implicit GEMM kernel.
///
/// Tile geometry:
/// * `64×64×32` (f16/bf16): 4 Wave64s (`2×2` of `32×32`), 4 `<4 x float>` accs/wave, 16 KiB LDS
/// * `128×64×32` (f16/bf16): 4 Wave64s (`2×2` of `64×32`), 8 `<4 x float>` accs/wave, 24 KiB LDS
/// * `64×64×16` (f32): 4 Wave64s (`2×2` of `32×32`), 4 `<4 x float>` accs/wave, 16 KiB LDS
fn emit_conv_igemm_kernel(
    out: &mut String,
    name: &str,
    elem: ElemKind,
    bf16_abi: Bf16OperandAbi,
    bm: u32,
    bn: u32,
    bk: u32,
) {
    let ety = elem.llvm_elem_ty();
    let ezero = elem.zero_lit();
    let ealign = if elem.is_f32() { 4 } else { 2 };
    let lds_a_elems = 2 * bm * bk;
    let lds_b_elems = 2 * bn * bk;
    let lds_a_slab = bm * bk;
    let lds_b_slab = bn * bk;
    let wm_tiles = bm / 64; // 1 for BM=64 (wave owns 32), 2 for BM=128 (wave owns 64)
    let m_per_wave = 2 * wm_tiles; // number of 16-row MFMA tiles per wave along M
    let n_per_wave = 2u32; // BN=64 -> 2 waves along N -> 32 cols/wave -> 2 16-col MFMA tiles
    let k_steps = if elem.is_f32() { bk / 4 } else { bk / 16 };
    let a_row_groups = bm / 64; // 1 for BM=64, 2 for BM=128
    let elems_per_row_thread = bk / 4; // 8 for BK=32, 4 for BK=16
    let barrier = "  fence syncscope(\"workgroup\") release\n\
                   \x20 call void @llvm.amdgcn.s.barrier()\n\
                   \x20 fence syncscope(\"workgroup\") acquire\n";

    let _ = write!(
        out,
        "@{name}.lds_a = internal addrspace(3) global [{lds_a_elems} x {ety}] undef, align 16\n\
         @{name}.lds_b = internal addrspace(3) global [{lds_b_elems} x {ety}] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) noalias readonly %X,\n\
         \x20 ptr addrspace(1) noalias readonly %W,\n\
         \x20 ptr addrspace(1) noalias %Y,\n\
         \x20 ptr addrspace(1) readonly %Z,\n\
         \x20 ptr addrspace(1) readonly %Bias,\n\
         \x20 i32 %N, i32 %C_g, i32 %K_g,\n\
         \x20 i32 %H, i32 %W_in, i32 %R, i32 %S,\n\
         \x20 i32 %OH, i32 %OW,\n\
         \x20 i32 %sh, i32 %sw, i32 %dh, i32 %dw, i32 %ph, i32 %pw,\n\
         \x20 i32 %flags, float %scale, i32 %bias_str,\n\
         \x20 i32 %m_sp, i32 %s_sp, i32 %m_ow, i32 %s_ow,\n\
         \x20 i32 %m_c, i32 %s_c, i32 %m_s, i32 %s_s, i32 %G\n\
         ) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %g = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %spatial = mul i32 %OH, %OW\n\
         \x20 %M = mul i32 %N, %spatial\n\
         \x20 %RS = mul i32 %R, %S\n\
         \x20 %CRS = mul i32 %C_g, %RS\n\
         \x20 %HW = mul i32 %H, %W_in\n\
         \x20 %C_tot = mul i32 %C_g, %G\n\
         \x20 %K_tot = mul i32 %K_g, %G\n\
         \x20 %g_cg = mul i32 %g, %C_g\n\
         \x20 %g_kg = mul i32 %g, %K_g\n\
         \x20 %tile_m = mul i32 %bx, {bm}\n\
         \x20 %tile_n = mul i32 %by, {bn}\n\
         \x20 %nhwc_b = and i32 %flags, 1\n\
         \x20 %is_nhwc = icmp ne i32 %nhwc_b, 0\n\
         \x20 %relu_b = and i32 %flags, 2\n\
         \x20 %is_relu = icmp ne i32 %relu_b, 0\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %ll = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %wm_bit = and i32 %wave, 1\n\
         \x20 %wm = mul i32 %wm_bit, {}\n\
         \x20 %wn_bit = lshr i32 %wave, 1\n\
         \x20 %wn = mul i32 %wn_bit, 32\n\
         \x20 %ld_row = lshr i32 %tid, 2\n\
         \x20 %ld_kq = and i32 %tid, 3\n\
         \x20 %ld_k0 = mul i32 %ld_kq, {elems_per_row_thread}\n\
         \x20 %g_kg_crs = mul i32 %g_kg, %CRS\n\
         \x20 %b_ln = add i32 %tile_n, %ld_row\n\
         \x20 %b_rok = icmp ult i32 %b_ln, %K_g\n\
         \x20 %b_wrow0 = mul i32 %b_ln, %CRS\n\
         \x20 %b_wrow = add i32 %g_kg_crs, %b_wrow0\n\
         \x20 %b_wrow64 = zext i32 %b_wrow to i64\n\
         \x20 %C_tot64 = zext i32 %C_tot to i64\n\
         \x20 %K_tot64 = zext i32 %K_tot to i64\n\
         \x20 %H64 = zext i32 %H to i64\n\
         \x20 %W_in64 = zext i32 %W_in to i64\n\
         \x20 %HW64 = zext i32 %HW to i64\n\
         \x20 %sp64 = zext i32 %spatial to i64\n\
         \x20 %g_cg64 = zext i32 %g_cg to i64\n\
         \x20 %g_kg64 = zext i32 %g_kg to i64\n",
        32 * wm_tiles
    );

    // Precompute loop-invariant (n, ih0, iw0) for each A-tile row owned by this thread.
    for rg in 0..a_row_groups {
        let _ = write!(
            out,
            "  %am_l{rg} = add i32 %ld_row, {}\n\
             \x20 %am_g{rg} = add i32 %tile_m, %am_l{rg}\n\
             \x20 %am_ok{rg} = icmp ult i32 %am_g{rg}, %M\n\
             \x20 %an{rg} = call i32 @fast_div(i32 %am_g{rg}, i32 %m_sp, i32 %s_sp)\n\
             \x20 %an_sp{rg} = mul i32 %an{rg}, %spatial\n\
             \x20 %ao{rg} = sub i32 %am_g{rg}, %an_sp{rg}\n\
             \x20 %aoh{rg} = call i32 @fast_div(i32 %ao{rg}, i32 %m_ow, i32 %s_ow)\n\
             \x20 %aoh_ow{rg} = mul i32 %aoh{rg}, %OW\n\
             \x20 %aow{rg} = sub i32 %ao{rg}, %aoh_ow{rg}\n\
             \x20 %aih0_t{rg} = mul i32 %aoh{rg}, %sh\n\
             \x20 %aih0_{rg} = sub i32 %aih0_t{rg}, %ph\n\
             \x20 %aiw0_t{rg} = mul i32 %aow{rg}, %sw\n\
             \x20 %aiw0_{rg} = sub i32 %aiw0_t{rg}, %pw\n\
             \x20 %an64_{rg} = zext i32 %an{rg} to i64\n\
             \x20 %an_ct{rg} = mul i64 %an64_{rg}, %C_tot64\n\
             \x20 %an_hw_ct{rg} = mul i64 %an_ct{rg}, %HW64\n",
            rg * 64
        );
    }

    // Helper: emit a tile load from global X/W into LDS slab at `%buf_a_off` / `%buf_b_off`.
    let emit_tile_load = |out: &mut String, tag: &str, kt_sym: &str, buf_sym: &str| {
        let mut prev_blk = format!("{tag}_start");
        let _ = write!(
            out,
            "  br label %{tag}_start\n\
             {tag}_start:\n\
             \x20 %{tag}_ao = mul i32 {buf_sym}, {lds_a_slab}\n\
             \x20 %{tag}_bo = mul i32 {buf_sym}, {lds_b_slab}\n\
             \x20 %{tag}_la = getelementptr inbounds {ety}, ptr addrspace(3) @{name}.lds_a, i32 %{tag}_ao\n\
             \x20 %{tag}_lb = getelementptr inbounds {ety}, ptr addrspace(3) @{name}.lds_b, i32 %{tag}_bo\n"
        );
        // Load A tile rows.
        for rg in 0..a_row_groups {
            let swz_mask = if elem.is_f32() { 15 } else { 7 };
            let swz_shift = if elem.is_f32() { 0 } else { 2 };
            let _ = write!(
                out,
                "  %{tag}_as{rg}_0 = and i32 %am_l{rg}, {swz_mask}\n\
                 \x20 %{tag}_as{rg} = shl i32 %{tag}_as{rg}_0, {swz_shift}\n\
                 \x20 %{tag}_ar{rg} = mul i32 %am_l{rg}, {bk}\n"
            );
            for e in 0..elems_per_row_thread {
                let p = format!("{tag}_a{rg}_{e}");
                let _ = write!(
                    out,
                    "  %{p}_k0 = add i32 %ld_k0, {e}\n\
                     \x20 %{p}_gk = add i32 {kt_sym}, %{p}_k0\n\
                     \x20 %{p}_kok = icmp ult i32 %{p}_gk, %CRS\n\
                     \x20 %{p}_do = and i1 %am_ok{rg}, %{p}_kok\n\
                     \x20 br i1 %{p}_do, label %{p}_dm, label %{p}_st\n\
                     {p}_dm:\n\
                     \x20 %{p}_d = select i1 %is_nhwc, i32 %C_g, i32 %RS\n\
                     \x20 %{p}_q = call i32 @fast_div(i32 %{p}_gk, i32 %m_c, i32 %s_c)\n\
                     \x20 %{p}_qd = mul i32 %{p}_q, %{p}_d\n\
                     \x20 %{p}_rem = sub i32 %{p}_gk, %{p}_qd\n\
                     \x20 %{p}_rs = select i1 %is_nhwc, i32 %{p}_q, i32 %{p}_rem\n\
                     \x20 %{p}_c = select i1 %is_nhwc, i32 %{p}_rem, i32 %{p}_q\n\
                     \x20 %{p}_r = call i32 @fast_div(i32 %{p}_rs, i32 %m_s, i32 %s_s)\n\
                     \x20 %{p}_rS = mul i32 %{p}_r, %S\n\
                     \x20 %{p}_s = sub i32 %{p}_rs, %{p}_rS\n\
                     \x20 %{p}_rdh = mul i32 %{p}_r, %dh\n\
                     \x20 %{p}_ih = add i32 %aih0_{rg}, %{p}_rdh\n\
                     \x20 %{p}_sdw = mul i32 %{p}_s, %dw\n\
                     \x20 %{p}_iw = add i32 %aiw0_{rg}, %{p}_sdw\n\
                     \x20 %{p}_hok = icmp ult i32 %{p}_ih, %H\n\
                     \x20 %{p}_wok = icmp ult i32 %{p}_iw, %W_in\n\
                     \x20 %{p}_in = and i1 %{p}_hok, %{p}_wok\n\
                     \x20 br i1 %{p}_in, label %{p}_ld, label %{p}_st\n\
                     {p}_ld:\n\
                     \x20 %{p}_ih64 = zext i32 %{p}_ih to i64\n\
                     \x20 %{p}_iw64 = zext i32 %{p}_iw to i64\n\
                     \x20 %{p}_c64 = zext i32 %{p}_c to i64\n\
                     \x20 %{p}_cg_c = add i64 %g_cg64, %{p}_c64\n\
                     \x20 %{p}_ihw = mul i64 %{p}_ih64, %W_in64\n\
                     \x20 %{p}_pix = add i64 %{p}_ihw, %{p}_iw64\n\
                     \x20 %{p}_nh0 = add i64 %an_hw_ct{rg}, 0\n\
                     \x20 %{p}_nh_p = mul i64 %{p}_pix, %C_tot64\n\
                     \x20 %{p}_nh1 = add i64 %{p}_nh0, %{p}_nh_p\n\
                     \x20 %{p}_nhi = add i64 %{p}_nh1, %{p}_cg_c\n\
                     \x20 %{p}_nc0 = add i64 %an_ct{rg}, %{p}_cg_c\n\
                     \x20 %{p}_nc1 = mul i64 %{p}_nc0, %HW64\n\
                     \x20 %{p}_nci = add i64 %{p}_nc1, %{p}_pix\n\
                     \x20 %{p}_xi = select i1 %is_nhwc, i64 %{p}_nhi, i64 %{p}_nci\n\
                     \x20 %{p}_xp = getelementptr inbounds {ety}, ptr addrspace(1) %X, i64 %{p}_xi\n\
                     \x20 %{p}_lv = load {ety}, ptr addrspace(1) %{p}_xp, align {ealign}\n\
                     \x20 br label %{p}_st\n\
                     {p}_st:\n\
                     \x20 %{p}_v = phi {ety} [ {ezero}, %{prev_blk} ], [ {ezero}, %{p}_dm ], [ %{p}_lv, %{p}_ld ]\n\
                     \x20 %{p}_cs = xor i32 %{p}_k0, %{tag}_as{rg}\n\
                     \x20 %{p}_si = add i32 %{tag}_ar{rg}, %{p}_cs\n\
                     \x20 %{p}_sp = getelementptr inbounds {ety}, ptr addrspace(3) %{tag}_la, i32 %{p}_si\n\
                     \x20 store {ety} %{p}_v, ptr addrspace(3) %{p}_sp, align {ealign}\n\
                     \x20 br label %{p}_end\n\
                     {p}_end:\n"
                );
                prev_blk = format!("{p}_end");
            }
        }
        // Load B tile (always row-major [K_g, CRS]!).
        let swz_mask = if elem.is_f32() { 15 } else { 7 };
        let swz_shift = if elem.is_f32() { 0 } else { 2 };
        let _ = write!(
            out,
            "  %{tag}_bs_0 = and i32 %ld_row, {swz_mask}\n\
             \x20 %{tag}_bs = shl i32 %{tag}_bs_0, {swz_shift}\n\
             \x20 %{tag}_br = mul i32 %ld_row, {bk}\n"
        );
        for e in 0..elems_per_row_thread {
            let p = format!("{tag}_b{e}");
            let _ = write!(
                out,
                "  %{p}_k0 = add i32 %ld_k0, {e}\n\
                 \x20 %{p}_gk = add i32 {kt_sym}, %{p}_k0\n\
                 \x20 %{p}_kok = icmp ult i32 %{p}_gk, %CRS\n\
                 \x20 %{p}_in = and i1 %b_rok, %{p}_kok\n\
                 \x20 br i1 %{p}_in, label %{p}_ld, label %{p}_st\n\
                 {p}_ld:\n\
                 \x20 %{p}_gk64 = zext i32 %{p}_gk to i64\n\
                 \x20 %{p}_wi = add i64 %b_wrow64, %{p}_gk64\n\
                 \x20 %{p}_wp = getelementptr inbounds {ety}, ptr addrspace(1) %W, i64 %{p}_wi\n\
                 \x20 %{p}_lv = load {ety}, ptr addrspace(1) %{p}_wp, align {ealign}\n\
                 \x20 br label %{p}_st\n\
                 {p}_st:\n\
                 \x20 %{p}_v = phi {ety} [ {ezero}, %{prev_blk} ], [ %{p}_lv, %{p}_ld ]\n\
                 \x20 %{p}_cs = xor i32 %{p}_k0, %{tag}_bs\n\
                 \x20 %{p}_si = add i32 %{tag}_br, %{p}_cs\n\
                 \x20 %{p}_sp = getelementptr inbounds {ety}, ptr addrspace(3) %{tag}_lb, i32 %{p}_si\n\
                 \x20 store {ety} %{p}_v, ptr addrspace(3) %{p}_sp, align {ealign}\n\
                 \x20 br label %{p}_end\n\
                 {p}_end:\n"
            );
            prev_blk = format!("{p}_end");
        }
    };

    // Check CRS > 0 and run prologue load into buffer 0.
    out.push_str(
        "  %has_k = icmp ugt i32 %CRS, 0\n\
         \x20 br i1 %has_k, label %pro, label %epi_zero\n\n\
         pro:\n",
    );
    emit_tile_load(out, "pr", "0", "0");
    out.push_str("  br label %pro_done\npro_done:\n");
    out.push_str(barrier);
    out.push_str("  br label %kloop\n\n");

    // Zero accumulators branch for degenerate CRS == 0.
    out.push_str("epi_zero:\n  br label %epi\n\n");

    // Double-buffered main K loop header.
    out.push_str(
        "kloop:\n\
         \x20 %kt = phi i32 [ 0, %pro_done ], [ %kt_n, %kloop_next ]\n\
         \x20 %buf = phi i32 [ 0, %pro_done ], [ %buf_n, %kloop_next ]\n",
    );
    for mi in 0..m_per_wave {
        for ni in 0..n_per_wave {
            let _ = writeln!(
                out,
                "  %acc_{mi}_{ni} = phi <4 x float> [ zeroinitializer, %pro_done ], [ %accn_{mi}_{ni}, %kloop_next ]"
            );
        }
    }
    let _ = write!(
        out,
        "  %kt_n = add i32 %kt, {bk}\n\
         \x20 %has_nxt = icmp ult i32 %kt_n, %CRS\n\
         \x20 %buf_n = xor i32 %buf, 1\n\
         \x20 br i1 %has_nxt, label %pf_nxt, label %comp_start\n\n\
         pf_nxt:\n"
    );
    emit_tile_load(out, "pf", "%kt_n", "%buf_n");
    out.push_str("  br label %comp_start\n\ncomp_start:\n");

    // Compute MFMAs over BK from LDS buffer `%buf`.
    let _ = write!(
        out,
        "  %c_ao = mul i32 %buf, {lds_a_slab}\n\
         \x20 %c_bo = mul i32 %buf, {lds_b_slab}\n\
         \x20 %c_la = getelementptr inbounds {ety}, ptr addrspace(3) @{name}.lds_a, i32 %c_ao\n\
         \x20 %c_lb = getelementptr inbounds {ety}, ptr addrspace(3) @{name}.lds_b, i32 %c_bo\n"
    );
    for mi in 0..m_per_wave {
        let _ = write!(
            out,
            "  %ar0_{mi} = add i32 %wm, {}\n\
             \x20 %ar_{mi} = add i32 %ar0_{mi}, %ll\n\
             \x20 %arb_{mi} = mul i32 %ar_{mi}, {bk}\n",
            mi * 16
        );
    }
    for ni in 0..n_per_wave {
        let _ = write!(
            out,
            "  %br0_{ni} = add i32 %wn, {}\n\
             \x20 %br_{ni} = add i32 %br0_{ni}, %ll\n\
             \x20 %brb_{ni} = mul i32 %br_{ni}, {bk}\n",
            ni * 16
        );
    }

    let mut cur_acc: Vec<Vec<String>> = (0..m_per_wave)
        .map(|mi| {
            (0..n_per_wave)
                .map(|ni| format!("%acc_{mi}_{ni}"))
                .collect()
        })
        .collect();
    for ks in 0..k_steps {
        if elem.is_f32() {
            let _ = writeln!(out, "  %ck_{ks} = add i32 %lg, {}", ks * 4);
            for mi in 0..m_per_wave {
                let _ = write!(
                    out,
                    "  %asw_{mi}_{ks} = and i32 %ar_{mi}, 15\n\
                     \x20 %ac_{mi}_{ks} = xor i32 %ck_{ks}, %asw_{mi}_{ks}\n\
                     \x20 %ai_{mi}_{ks} = add i32 %arb_{mi}, %ac_{mi}_{ks}\n\
                     \x20 %ap_{mi}_{ks} = getelementptr inbounds float, ptr addrspace(3) %c_la, i32 %ai_{mi}_{ks}\n\
                     \x20 %af_{mi}_{ks} = load float, ptr addrspace(3) %ap_{mi}_{ks}, align 4\n"
                );
            }
            for ni in 0..n_per_wave {
                let _ = write!(
                    out,
                    "  %bsw_{ni}_{ks} = and i32 %br_{ni}, 15\n\
                     \x20 %bc_{ni}_{ks} = xor i32 %ck_{ks}, %bsw_{ni}_{ks}\n\
                     \x20 %bi_{ni}_{ks} = add i32 %brb_{ni}, %bc_{ni}_{ks}\n\
                     \x20 %bp_{ni}_{ks} = getelementptr inbounds float, ptr addrspace(3) %c_lb, i32 %bi_{ni}_{ks}\n\
                     \x20 %bf_{ni}_{ks} = load float, ptr addrspace(3) %bp_{ni}_{ks}, align 4\n"
                );
            }
            for (mi, cur_row) in cur_acc.iter_mut().enumerate().take(m_per_wave as usize) {
                for (ni, cur_slot) in cur_row.iter_mut().enumerate().take(n_per_wave as usize) {
                    let dst = if ks + 1 == k_steps {
                        format!("%accn_{mi}_{ni}")
                    } else {
                        format!("%cm_{ks}_{mi}_{ni}")
                    };
                    let _ = writeln!(
                        out,
                        "  {dst} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float %af_{mi}_{ks}, float %bf_{ni}_{ks}, <4 x float> {cur_slot}, i32 0, i32 0, i32 0)"
                    );
                    *cur_slot = dst;
                }
            }
        } else {
            let bf_ty = match bf16_abi {
                Bf16OperandAbi::I16 => "i16",
                Bf16OperandAbi::Bfloat => "bfloat",
            };
            let _ = write!(
                out,
                "  %ck0_{ks} = shl i32 %lg, 2\n\
                 \x20 %ck_{ks} = add i32 %ck0_{ks}, {}\n",
                ks * 16
            );
            for mi in 0..m_per_wave {
                let _ = write!(
                    out,
                    "  %asw0_{mi}_{ks} = and i32 %ar_{mi}, 7\n\
                     \x20 %asw_{mi}_{ks} = shl i32 %asw0_{mi}_{ks}, 2\n\
                     \x20 %ac_{mi}_{ks} = xor i32 %ck_{ks}, %asw_{mi}_{ks}\n\
                     \x20 %ai_{mi}_{ks} = add i32 %arb_{mi}, %ac_{mi}_{ks}\n\
                     \x20 %ap_{mi}_{ks} = getelementptr inbounds {ety}, ptr addrspace(3) %c_la, i32 %ai_{mi}_{ks}\n\
                     \x20 %af_{mi}_{ks} = load <4 x {ety}>, ptr addrspace(3) %ap_{mi}_{ks}, align 8\n"
                );
            }
            for ni in 0..n_per_wave {
                let _ = write!(
                    out,
                    "  %bsw0_{ni}_{ks} = and i32 %br_{ni}, 7\n\
                     \x20 %bsw_{ni}_{ks} = shl i32 %bsw0_{ni}_{ks}, 2\n\
                     \x20 %bc_{ni}_{ks} = xor i32 %ck_{ks}, %bsw_{ni}_{ks}\n\
                     \x20 %bi_{ni}_{ks} = add i32 %brb_{ni}, %bc_{ni}_{ks}\n\
                     \x20 %bp_{ni}_{ks} = getelementptr inbounds {ety}, ptr addrspace(3) %c_lb, i32 %bi_{ni}_{ks}\n\
                     \x20 %bf_{ni}_{ks} = load <4 x {ety}>, ptr addrspace(3) %bp_{ni}_{ks}, align 8\n"
                );
            }
            for (mi, cur_row) in cur_acc.iter_mut().enumerate().take(m_per_wave as usize) {
                for (ni, cur_slot) in cur_row.iter_mut().enumerate().take(n_per_wave as usize) {
                    let dst = if ks + 1 == k_steps {
                        format!("%accn_{mi}_{ni}")
                    } else {
                        format!("%cm_{ks}_{mi}_{ni}")
                    };
                    if elem == ElemKind::F16 {
                        let _ = writeln!(
                            out,
                            "  {dst} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %af_{mi}_{ks}, <4 x half> %bf_{ni}_{ks}, <4 x float> {cur_slot}, i32 0, i32 0, i32 0)"
                        );
                    } else {
                        let a_op = if bf_ty == "bfloat" {
                            let _ = writeln!(
                                out,
                                "  %ab_{mi}_{ni}_{ks} = bitcast <4 x i16> %af_{mi}_{ks} to <4 x bfloat>"
                            );
                            format!("%ab_{mi}_{ni}_{ks}")
                        } else {
                            format!("%af_{mi}_{ks}")
                        };
                        let b_op = if bf_ty == "bfloat" {
                            let _ = writeln!(
                                out,
                                "  %bb_{mi}_{ni}_{ks} = bitcast <4 x i16> %bf_{ni}_{ks} to <4 x bfloat>"
                            );
                            format!("%bb_{mi}_{ni}_{ks}")
                        } else {
                            format!("%bf_{ni}_{ks}")
                        };
                        let _ = writeln!(
                            out,
                            "  {dst} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x {bf_ty}> {a_op}, <4 x {bf_ty}> {b_op}, <4 x float> {cur_slot}, i32 0, i32 0, i32 0)"
                        );
                    }
                    *cur_slot = dst;
                }
            }
        }
    }

    out.push_str("  br i1 %has_nxt, label %kloop_next, label %epi\n\nkloop_next:\n");
    out.push_str(barrier);
    out.push_str("  br label %kloop\n\n");

    // -----------------------------------------------------------------------
    // Epilogue: fused z*scale + bias + relu + store (both NHWC and NCHW)
    // -----------------------------------------------------------------------
    out.push_str("epi:\n");
    for mi in 0..m_per_wave {
        for ni in 0..n_per_wave {
            let _ = writeln!(
                out,
                "  %ef_{mi}_{ni} = phi <4 x float> [ zeroinitializer, %epi_zero ], [ %accn_{mi}_{ni}, %comp_start ]"
            );
        }
    }
    out.push_str(
        "  %has_z0 = icmp ne ptr addrspace(1) %Z, null\n\
         \x20 %sc_nz = fcmp one float %scale, 0.0\n\
         \x20 %use_z = and i1 %has_z0, %sc_nz\n\
         \x20 %use_bias = icmp ne ptr addrspace(1) %Bias, null\n\
         \x20 %lg4 = shl i32 %lg, 2\n\
         \x20 %em_w = add i32 %tile_m, %wm\n\
         \x20 %en_w = add i32 %tile_n, %wn\n\
         \x20 br label %eb_0\n\n",
    );

    for ni in 0..n_per_wave {
        let nxt_n = if ni + 1 < n_per_wave {
            format!("eb_{}", ni + 1)
        } else {
            "exit".to_owned()
        };
        let _ = write!(
            out,
            "eb_{ni}:\n\
             \x20 %ek_loc{ni} = add i32 %en_w, {}\n\
             \x20 %ek_ll{ni} = add i32 %ek_loc{ni}, %ll\n\
             \x20 %ek_ok{ni} = icmp ult i32 %ek_ll{ni}, %K_g\n\
             \x20 br i1 %ek_ok{ni}, label %eb_{ni}_b, label %{nxt_n}\n\
             eb_{ni}_b:\n\
             \x20 %ek_g{ni} = add i32 %g_kg, %ek_ll{ni}\n\
             \x20 %ek_g64_{ni} = zext i32 %ek_g{ni} to i64\n\
             \x20 br i1 %use_bias, label %eb_{ni}_bl, label %eb_{ni}_m0\n\
             eb_{ni}_bl:\n\
             \x20 %b_idx{ni} = mul i32 %ek_g{ni}, %bias_str\n\
             \x20 %b_val{ni} = call float @load_bias(ptr addrspace(1) %Bias, i32 %b_idx{ni}, i32 %flags)\n\
             \x20 br label %eb_{ni}_m0\n\
             eb_{ni}_m0:\n\
             \x20 %bv{ni} = phi float [ 0.0, %eb_{ni}_b ], [ %b_val{ni}, %eb_{ni}_bl ]\n",
            ni * 16
        );
        for mi in 0..m_per_wave {
            let m_blk = format!("eb_{ni}_m{mi}");
            let m_next = if mi + 1 < m_per_wave {
                format!("eb_{ni}_m{}_s", mi + 1)
            } else {
                nxt_n.clone()
            };
            if mi > 0 {
                let _ = writeln!(out, "{m_blk}_s:");
            }
            for i in 0..4u32 {
                let lbl = format!("es_{ni}_{mi}_{i}");
                let nxt_lbl = if i + 1 < 4 {
                    format!("es_{ni}_{mi}_{}", i + 1)
                } else {
                    m_next.clone()
                };
                let _ = write!(
                    out,
                    "  br label %{lbl}\n\
                     {lbl}:\n\
                     \x20 %{lbl}_m0 = add i32 %em_w, %lg4\n\
                     \x20 %{lbl}_m = add i32 %{lbl}_m0, {}\n\
                     \x20 %{lbl}_ok = icmp ult i32 %{lbl}_m, %M\n\
                     \x20 br i1 %{lbl}_ok, label %{lbl}_go, label %{nxt_lbl}\n\
                     {lbl}_go:\n\
                     \x20 %{lbl}_m64 = zext i32 %{lbl}_m to i64\n\
                     \x20 %{lbl}_nh0 = mul i64 %{lbl}_m64, %K_tot64\n\
                     \x20 %{lbl}_nhi = add i64 %{lbl}_nh0, %ek_g64_{ni}\n\
                     \x20 %{lbl}_no = call i32 @fast_div(i32 %{lbl}_m, i32 %m_sp, i32 %s_sp)\n\
                     \x20 %{lbl}_nosp = mul i32 %{lbl}_no, %spatial\n\
                     \x20 %{lbl}_po = sub i32 %{lbl}_m, %{lbl}_nosp\n\
                     \x20 %{lbl}_no64 = zext i32 %{lbl}_no to i64\n\
                     \x20 %{lbl}_po64 = zext i32 %{lbl}_po to i64\n\
                     \x20 %{lbl}_nc0 = mul i64 %{lbl}_no64, %K_tot64\n\
                     \x20 %{lbl}_nc1 = add i64 %{lbl}_nc0, %ek_g64_{ni}\n\
                     \x20 %{lbl}_nc2 = mul i64 %{lbl}_nc1, %sp64\n\
                     \x20 %{lbl}_nci = add i64 %{lbl}_nc2, %{lbl}_po64\n\
                     \x20 %{lbl}_oi = select i1 %is_nhwc, i64 %{lbl}_nhi, i64 %{lbl}_nci\n\
                     \x20 %{lbl}_v0 = extractelement <4 x float> %ef_{mi}_{ni}, i32 {i}\n\
                     \x20 br i1 %use_z, label %{lbl}_zl, label %{lbl}_ep\n\
                     {lbl}_zl:\n\
                     \x20 %{lbl}_zp = getelementptr inbounds {ety}, ptr addrspace(1) %Z, i64 %{lbl}_oi\n\
                     \x20 %{lbl}_zraw = load {ety}, ptr addrspace(1) %{lbl}_zp, align {ealign}\n",
                    mi * 16 + i
                );
                match elem {
                    ElemKind::F32 => {
                        let _ = writeln!(out, "  %{lbl}_zf = fmul float %{lbl}_zraw, %scale");
                    }
                    ElemKind::F16 => {
                        let _ = write!(
                            out,
                            "  %{lbl}_z0 = fpext half %{lbl}_zraw to float\n\
                             \x20 %{lbl}_zf = fmul float %{lbl}_z0, %scale\n"
                        );
                    }
                    ElemKind::Bf16 => {
                        let _ = write!(
                            out,
                            "  %{lbl}_z0 = zext i16 %{lbl}_zraw to i32\n\
                             \x20 %{lbl}_z1 = shl i32 %{lbl}_z0, 16\n\
                             \x20 %{lbl}_z2 = bitcast i32 %{lbl}_z1 to float\n\
                             \x20 %{lbl}_zf = fmul float %{lbl}_z2, %scale\n"
                        );
                    }
                }
                let _ = write!(
                    out,
                    "  %{lbl}_vz = fadd float %{lbl}_v0, %{lbl}_zf\n\
                     \x20 br label %{lbl}_ep\n\
                     {lbl}_ep:\n\
                     \x20 %{lbl}_v1 = phi float [ %{lbl}_v0, %{lbl}_go ], [ %{lbl}_vz, %{lbl}_zl ]\n\
                     \x20 %{lbl}_v2 = fadd float %{lbl}_v1, %bv{ni}\n\
                     \x20 %{lbl}_neg = fcmp olt float %{lbl}_v2, 0.0\n\
                     \x20 %{lbl}_do_r = and i1 %is_relu, %{lbl}_neg\n\
                     \x20 %{lbl}_v3 = select i1 %{lbl}_do_r, float 0.0, float %{lbl}_v2\n\
                     \x20 %{lbl}_yp = getelementptr inbounds {ety}, ptr addrspace(1) %Y, i64 %{lbl}_oi\n"
                );
                match elem {
                    ElemKind::F32 => {
                        let _ = writeln!(
                            out,
                            "  store float %{lbl}_v3, ptr addrspace(1) %{lbl}_yp, align 4"
                        );
                    }
                    ElemKind::F16 => {
                        let _ = write!(
                            out,
                            "  %{lbl}_out = fptrunc float %{lbl}_v3 to half\n\
                             \x20 store half %{lbl}_out, ptr addrspace(1) %{lbl}_yp, align 2\n"
                        );
                    }
                    ElemKind::Bf16 => {
                        // Round-to-nearest-even FP32 -> BF16 (canonical qNaN for NaN inputs).
                        let _ = write!(
                            out,
                            "  %{lbl}_bu = bitcast float %{lbl}_v3 to i32\n\
                             \x20 %{lbl}_abs = and i32 %{lbl}_bu, 2147483647\n\
                             \x20 %{lbl}_nan = icmp ugt i32 %{lbl}_abs, 2139095040\n\
                             \x20 %{lbl}_lsb0 = lshr i32 %{lbl}_bu, 16\n\
                             \x20 %{lbl}_lsb = and i32 %{lbl}_lsb0, 1\n\
                             \x20 %{lbl}_bias = add i32 32767, %{lbl}_lsb\n\
                             \x20 %{lbl}_rnd = add i32 %{lbl}_bu, %{lbl}_bias\n\
                             \x20 %{lbl}_shr = lshr i32 %{lbl}_rnd, 16\n\
                             \x20 %{lbl}_bt = trunc i32 %{lbl}_shr to i16\n\
                             \x20 %{lbl}_out = select i1 %{lbl}_nan, i16 32704, i16 %{lbl}_bt\n\
                             \x20 store i16 %{lbl}_out, ptr addrspace(1) %{lbl}_yp, align 2\n"
                        );
                    }
                }
                let _ = writeln!(out, "  br label %{nxt_lbl}");
            }
        }
        out.push('\n');
    }

    out.push_str("exit:\n  ret void\n}\n\n");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_valid_ir_for_cdna3_and_cdna4() {
        for target in [IsaTarget::Gfx942, IsaTarget::Gfx950] {
            for abi in [Bf16OperandAbi::I16, Bf16OperandAbi::Bfloat] {
                let ir = emit_conv_igemm_module_llvm_ir(target, abi).unwrap();
                for name in [
                    CONV_IGEMM_F16_MFMA,
                    CONV_IGEMM_BF16_MFMA,
                    CONV_IGEMM_F16_MFMA_128X64,
                    CONV_IGEMM_BF16_MFMA_128X64,
                    CONV_IGEMM_F32_MFMA,
                ] {
                    assert!(ir.contains(&format!("@{name}(")), "missing {name}");
                }
                assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16"));
                assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16bf16.1k"));
                assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x4f32"));
            }
        }
        assert!(emit_conv_igemm_module_llvm_ir(IsaTarget::Gfx1030, Bf16OperandAbi::I16).is_none());
        assert!(emit_conv_igemm_module_llvm_ir(IsaTarget::Gfx1100, Bf16OperandAbi::I16).is_none());
        assert!(emit_conv_igemm_module_llvm_ir(IsaTarget::Gfx1200, Bf16OperandAbi::I16).is_none());
        assert_eq!(
            conv_igemm_module_kernel_metadata_list().len(),
            CONV_IGEMM_KERNEL_COUNT
        );
        assert!(is_conv_igemm_module_request(b"; AMDA_CONV_IGEMM_MODULE v2\0"));
        assert!(!is_conv_igemm_module_request(b"; AMDA_F32_MFMA_MODULE v1\0"));
    }

    #[test]
    fn conv_igemm_module_assembles_no_swappc_no_spill() {
        let _llvm_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        if !crate::cache::tier1_has_external_llvm() {
            return;
        }
        let ir = emit_conv_igemm_module_llvm_ir(IsaTarget::Gfx942, Bf16OperandAbi::I16)
            .expect("gfx942 conv_igemm IR");
        let hsaco = crate::llvm_toolchain::compile_llvm_ir_to_hsaco(&ir, IsaTarget::Gfx942)
            .expect("compile conv_igemm HSACO");
        let parsed = amda_elf::parse_hsaco(&hsaco).expect("parse conv_igemm HSACO");
        assert_eq!(parsed.isa, IsaTarget::Gfx942);
        assert_eq!(parsed.kernel_descriptors.len(), CONV_IGEMM_KERNEL_COUNT);
        for (idx, kd) in parsed.kernel_descriptors.iter().enumerate() {
            assert_eq!(
                kd.private_segment_fixed_size, 0,
                "conv_igemm kernel {idx} spilled to scratch!"
            );
        }
        let dis = crate::llvm_toolchain::disassemble_hsaco_with_objdump(&hsaco, IsaTarget::Gfx942)
            .expect("llvm-objdump")
            .expect("disassembly text");
        assert!(
            !dis.contains("s_swappc_b64"),
            "conv_igemm must not emit indirect s_swappc_b64 calls!"
        );
        assert!(
            !dis.contains("gotpcrel"),
            "conv_igemm must not emit GOT relocations!"
        );
        assert!(dis.contains("v_mfma_f32_16x16x16_f16"), "missing f16 MFMA");
        assert!(
            dis.contains("v_mfma_f32_16x16x16_bf16") || dis.contains("v_mfma_f32_16x16x16bf16"),
            "missing bf16 MFMA"
        );
        assert!(dis.contains("v_mfma_f32_16x16x4_f32"), "missing f32 MFMA");
    }
}
