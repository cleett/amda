//! Standalone lazily-JIT-compiled NCHW-fast CDNA3/CDNA4 2D convolution module
//! (`; AMDA_CONV_NCHW_FAST_MODULE v1`, **`+0 B` `core_builtin.amda-aot` growth**).
//!
//! Compiles on demand via Tier-1 LLVM (`opt + llc + ld.lld`) and caches on disk in
//! [`crate::ArtifactCache`], exporting `5` kernels sharing the exact 148-byte
//! [`crate::conv_igemm::conv_igemm_kernel_args`] ABI:
//!
//! * `amda_conv_nchw_direct_3x3_splitc_f32` — zero-workspace 256-thread Split-C direct `3×3`
//!   `stride=1, dilation=1, pad=1` FP32 conv (4 Wave64s split `C_g`, eliminating `im2col` workspace)
//! * `amda_conv_nchw_igemm_f16_128x32` — spatial-coalesced `128×32×32` NCHW MFMA iGEMM (`20 KiB` LDS)
//! * `amda_conv_nchw_igemm_bf16_128x32` — spatial-coalesced `128×32×32` NCHW MFMA iGEMM (`20 KiB` LDS)
//! * `amda_conv_nchw_igemm_f16_64x64` — spatial-coalesced `64×64×32` NCHW MFMA iGEMM (`16 KiB` LDS)
//! * `amda_conv_nchw_igemm_bf16_64x64` — spatial-coalesced `64×64×32` NCHW MFMA iGEMM (`16 KiB` LDS)
//!
//! For the MFMA iGEMM kernels, lanes `0..63` map along contiguous spatial `m` (stride-1 `ow` loads)
//! while `(c, r, s)` is wave-uniform across the 64 lanes, turning uncoalesced 2-byte NCHW loads
//! into coalesced 128B cache-line loads and hoisting all magic-divides out of the lane vector.

use crate::conv_igemm::{
    conv_igemm_kernel_args, conv_igemm_supported, CONV_IGEMM_BLOCK_THREADS,
    CONV_IGEMM_KERNARG_BYTES,
};
use crate::tile::Bf16OperandAbi;
use amda_elf::{IsaTarget, KernelMetadata};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the NCHW-fast conv module.
pub const CONV_NCHW_FAST_MODULE_SENTINEL: &str = "; AMDA_CONV_NCHW_FAST_MODULE";
/// Versioned cache key tag for [`crate::ArtifactCache`] (NOT baked into `core_builtin.amda-aot`).
pub const CONV_NCHW_FAST_CACHE_TAG: &[u8] = b"; AMDA_CONV_NCHW_FAST_MODULE v2";

/// Kernel name: zero-workspace Split-C direct `3×3` NCHW FP32 conv.
pub const CONV_NCHW_DIRECT_3X3_SPLITC_F32: &str = "amda_conv_nchw_direct_3x3_splitc_f32";
/// Kernel name: spatial-coalesced FP16 `128×32×32` NCHW MFMA iGEMM.
pub const CONV_NCHW_IGEMM_F16_128X32: &str = "amda_conv_nchw_igemm_f16_128x32";
/// Kernel name: spatial-coalesced BF16 `128×32×32` NCHW MFMA iGEMM.
pub const CONV_NCHW_IGEMM_BF16_128X32: &str = "amda_conv_nchw_igemm_bf16_128x32";
/// Kernel name: spatial-coalesced FP16 `64×64×32` NCHW MFMA iGEMM.
pub const CONV_NCHW_IGEMM_F16_64X64: &str = "amda_conv_nchw_igemm_f16_64x64";
/// Kernel name: spatial-coalesced BF16 `64×64×32` NCHW MFMA iGEMM.
pub const CONV_NCHW_IGEMM_BF16_64X64: &str = "amda_conv_nchw_igemm_bf16_64x64";

/// Number of kernels exported by the NCHW-fast conv module.
pub const CONV_NCHW_FAST_KERNEL_COUNT: usize = 5;

const DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-",
    "p7:160:256:256:32-p8:128:128-p9:192:256:256:32-i64:64-v16:16-v24:32-",
    "v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-",
    "n32:64-S32-A5-G1-ni:7:8:9"
);

/// Returns `true` when `data` (optionally NUL-terminated) requests the NCHW-fast conv module.
pub fn is_conv_nchw_fast_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(CONV_NCHW_FAST_MODULE_SENTINEL.as_bytes())
}

/// Metadata entries for all five kernels emitted by [`emit_conv_nchw_fast_module_llvm_ir`].
pub fn conv_nchw_fast_module_kernel_metadata_list() -> Vec<KernelMetadata> {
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
        mk(CONV_NCHW_DIRECT_3X3_SPLITC_F32, 5_696),
        mk(CONV_NCHW_IGEMM_F16_128X32, 20 * 1024),
        mk(CONV_NCHW_IGEMM_BF16_128X32, 20 * 1024),
        mk(CONV_NCHW_IGEMM_F16_64X64, 16 * 1024),
        mk(CONV_NCHW_IGEMM_BF16_64X64, 16 * 1024),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ElemKind {
    F16,
    Bf16,
}

impl ElemKind {
    const fn ir_ty(self) -> &'static str {
        match self {
            Self::F16 => "half",
            Self::Bf16 => "i16",
        }
    }

    const fn zero_lit(self) -> &'static str {
        match self {
            Self::F16 => "0xH0000",
            Self::Bf16 => "0",
        }
    }
}

/// Emits complete LLVM AMDGPU IR for all 5 NCHW-fast conv kernels targeting CDNA3/CDNA4.
pub fn emit_conv_nchw_fast_module_llvm_ir(
    target: IsaTarget,
    bf16_abi: Bf16OperandAbi,
) -> Option<String> {
    if !conv_igemm_supported(target) {
        return None;
    }
    let bf16_ty = match bf16_abi {
        Bf16OperandAbi::I16 => "i16",
        Bf16OperandAbi::Bfloat => "bfloat",
    };
    let mut out = String::with_capacity(128 * 1024);
    let _ = write!(
        out,
        "target datalayout = \"{DATALAYOUT}\"\n\
         target triple = \"amdgcn-amd-amdhsa\"\n\n\
         declare i32 @llvm.amdgcn.workitem.id.x() nounwind readnone\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() nounwind readnone\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() nounwind readnone\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() nounwind readnone\n\
         declare void @llvm.amdgcn.s.barrier() nounwind convergent\n\
         declare void @llvm.amdgcn.wave.barrier() nounwind convergent\n\
         declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) nounwind readnone\n\
         declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x {bf16_ty}>, <4 x {bf16_ty}>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) nounwind readnone\n\n\
         define internal i32 @fast_div(i32 %x, i32 %mul, i32 %shift) alwaysinline nounwind readnone {{\n\
         \x20 %is_one = icmp eq i32 %mul, 0\n\
         \x20 br i1 %is_one, label %ret_x, label %do_mul\n\
         ret_x:\n\
         \x20 ret i32 %x\n\
         do_mul:\n\
         \x20 %x64 = zext i32 %x to i64\n\
         \x20 %m64 = zext i32 %mul to i64\n\
         \x20 %prod = mul i64 %x64, %m64\n\
         \x20 %sh64 = zext i32 %shift to i64\n\
         \x20 %tot = add i64 %sh64, 32\n\
         \x20 %q64 = lshr i64 %prod, %tot\n\
         \x20 %q = trunc i64 %q64 to i32\n\
         \x20 ret i32 %q\n\
         }}\n\n\
         define internal float @load_bias(ptr addrspace(1) %bias, i32 %idx, i32 %flags) alwaysinline nounwind readonly {{\n\
         \x20 %i64 = zext i32 %idx to i64\n\
         \x20 %is_f32 = and i32 %flags, 4\n\
         \x20 %b_f32 = icmp ne i32 %is_f32, 0\n\
         \x20 br i1 %b_f32, label %lf32, label %chk_bf16\n\
         lf32:\n\
         \x20 %pf = getelementptr inbounds float, ptr addrspace(1) %bias, i64 %i64\n\
         \x20 %vf = load float, ptr addrspace(1) %pf, align 4\n\
         \x20 ret float %vf\n\
         chk_bf16:\n\
         \x20 %is_bf = and i32 %flags, 8\n\
         \x20 %b_bf = icmp ne i32 %is_bf, 0\n\
         \x20 br i1 %b_bf, label %lbf16, label %lf16\n\
         lbf16:\n\
         \x20 %pb = getelementptr inbounds i16, ptr addrspace(1) %bias, i64 %i64\n\
         \x20 %vb = load i16, ptr addrspace(1) %pb, align 2\n\
         \x20 %vbu = zext i16 %vb to i32\n\
         \x20 %vbs = shl i32 %vbu, 16\n\
         \x20 %vbf = bitcast i32 %vbs to float\n\
         \x20 ret float %vbf\n\
         lf16:\n\
         \x20 %ph = getelementptr inbounds half, ptr addrspace(1) %bias, i64 %i64\n\
         \x20 %vh = load half, ptr addrspace(1) %ph, align 2\n\
         \x20 %vhf = fpext half %vh to float\n\
         \x20 ret float %vhf\n\
         }}\n\n"
    );

    emit_splitc_direct_3x3_f32(&mut out);
    emit_nchw_igemm_kernel(&mut out, CONV_NCHW_IGEMM_F16_128X32, ElemKind::F16, 128, 32, bf16_abi);
    emit_nchw_igemm_kernel(&mut out, CONV_NCHW_IGEMM_BF16_128X32, ElemKind::Bf16, 128, 32, bf16_abi);
    emit_nchw_igemm_kernel(&mut out, CONV_NCHW_IGEMM_F16_64X64, ElemKind::F16, 64, 64, bf16_abi);
    emit_nchw_igemm_kernel(&mut out, CONV_NCHW_IGEMM_BF16_64X64, ElemKind::Bf16, 64, 64, bf16_abi);
    out.push_str("attributes #0 = { nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" }\n");
    Some(out)
}

fn emit_abi_params() -> &'static str {
    "ptr addrspace(1) %X, ptr addrspace(1) %W, ptr addrspace(1) %Y, ptr addrspace(1) %Z, ptr addrspace(1) %Bias, \
     i32 %N, i32 %C_g, i32 %K_g, i32 %H, i32 %W_in, i32 %R, i32 %S, i32 %OH, i32 %OW, \
     i32 %sh, i32 %sw, i32 %dh, i32 %dw, i32 %ph, i32 %pw, \
     i32 %flags, i32 %scale_bits, i32 %bias_str, \
     i32 %m_sp, i32 %s_sp, i32 %m_ow, i32 %s_ow, i32 %m_c, i32 %s_c, i32 %m_s, i32 %s_s, i32 %G"
}

/// Zero-workspace 256-thread Split-C NCHW `3×3` `stride=1, dilation=1, pad=1` FP32 direct conv.
///
/// Grid: `[H.div_ceil(8) * W.div_ceil(8), K_g.div_ceil(4), N * G]`, Block: `[256, 1, 1]`.
/// ABI mapping: `m_sp/s_sp = magic_div_u32(G)`, `m_c/s_c = magic_div_u32(W.div_ceil(8))`.
fn emit_splitc_direct_3x3_f32(out: &mut String) {
    let name = CONV_NCHW_DIRECT_3X3_SPLITC_F32;
    let params = emit_abi_params();
    let _ = write!(
        out,
        "@{name}.lds_tile = internal addrspace(3) global [4 x [100 x float]] undef, align 16\n\
         @{name}.lds_red = internal addrspace(3) global [4 x [4 x [64 x float]]] undef, align 16\n\n\
         define amdgpu_kernel void @{name}({params}) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bid_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %bid_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bid_z = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %ly = lshr i32 %lane, 3\n\
         \x20 %lx = and i32 %lane, 7\n\
         \x20 %n_idx = call i32 @fast_div(i32 %bid_z, i32 %m_sp, i32 %s_sp)\n\
         \x20 %n_g = mul i32 %n_idx, %G\n\
         \x20 %g_idx = sub i32 %bid_z, %n_g\n\
         \x20 %w_p7 = add i32 %W_in, 7\n\
         \x20 %w_tiles = lshr i32 %w_p7, 3\n\
         \x20 %ty = call i32 @fast_div(i32 %bid_x, i32 %m_c, i32 %s_c)\n\
         \x20 %ty_wt = mul i32 %ty, %w_tiles\n\
         \x20 %tx = sub i32 %bid_x, %ty_wt\n\
         \x20 %oh0 = shl i32 %ty, 3\n\
         \x20 %ow0 = shl i32 %tx, 3\n\
         \x20 %k_base = shl i32 %bid_y, 2\n\
         \x20 %C_tot = mul i32 %C_g, %G\n\
         \x20 %K_tot = mul i32 %K_g, %G\n\
         \x20 %HW = mul i32 %H, %W_in\n\
         \x20 %HW64 = zext i32 %HW to i64\n\
         \x20 %W_in64 = zext i32 %W_in to i64\n\
         \x20 %n_ct = mul i32 %n_idx, %C_tot\n\
         \x20 %g_cg = mul i32 %g_idx, %C_g\n\
         \x20 %nc_base = add i32 %n_ct, %g_cg\n\
         \x20 %g_kg = mul i32 %g_idx, %K_g\n\
         \x20 %k_g0 = add i32 %g_kg, %k_base\n\
         \x20 %Cg64 = zext i32 %C_g to i64\n\
         \x20 %C9 = mul i64 %Cg64, 9\n\
         \x20 %p0_m = mul i32 %lane, 205\n\
         \x20 %dy0 = lshr i32 %p0_m, 11\n\
         \x20 %dy0_10 = mul i32 %dy0, 10\n\
         \x20 %dx0 = sub i32 %lane, %dy0_10\n\
         \x20 %ih0_a = add i32 %oh0, %dy0\n\
         \x20 %ih0 = sub i32 %ih0_a, 1\n\
         \x20 %iw0_a = add i32 %ow0, %dx0\n\
         \x20 %iw0 = sub i32 %iw0_a, 1\n\
         \x20 %h0_ok = icmp ult i32 %ih0, %H\n\
         \x20 %w0_ok = icmp ult i32 %iw0, %W_in\n\
         \x20 %in0 = and i1 %h0_ok, %w0_ok\n\
         \x20 %ih0_64 = zext i32 %ih0 to i64\n\
         \x20 %iw0_64 = zext i32 %iw0 to i64\n\
         \x20 %ihw0 = mul i64 %ih0_64, %W_in64\n\
         \x20 %pix0 = add i64 %ihw0, %iw0_64\n\
         \x20 %p1 = add i32 %lane, 64\n\
         \x20 %p1_ok = icmp ult i32 %p1, 100\n\
         \x20 %p1_m = mul i32 %p1, 205\n\
         \x20 %dy1 = lshr i32 %p1_m, 11\n\
         \x20 %dy1_10 = mul i32 %dy1, 10\n\
         \x20 %dx1 = sub i32 %p1, %dy1_10\n\
         \x20 %ih1_a = add i32 %oh0, %dy1\n\
         \x20 %ih1 = sub i32 %ih1_a, 1\n\
         \x20 %iw1_a = add i32 %ow0, %dx1\n\
         \x20 %iw1 = sub i32 %iw1_a, 1\n\
         \x20 %h1_ok = icmp ult i32 %ih1, %H\n\
         \x20 %w1_ok = icmp ult i32 %iw1, %W_in\n\
         \x20 %in1_hw = and i1 %h1_ok, %w1_ok\n\
         \x20 %in1 = and i1 %p1_ok, %in1_hw\n\
         \x20 %ih1_64 = zext i32 %ih1 to i64\n\
         \x20 %iw1_64 = zext i32 %iw1 to i64\n\
         \x20 %ihw1 = mul i64 %ih1_64, %W_in64\n\
         \x20 %pix1 = add i64 %ihw1, %iw1_64\n\
         \x20 %has_c = icmp ult i32 %wave, %C_g\n\
         \x20 br i1 %has_c, label %cloop, label %reduce_store\n\n\
         cloop:\n\
         \x20 %c = phi i32 [ %wave, %entry ], [ %c_next, %c_tail ]\n\
         \x20 %acc0 = phi float [ 0.0, %entry ], [ %acc0_n, %c_tail ]\n\
         \x20 %acc1 = phi float [ 0.0, %entry ], [ %acc1_n, %c_tail ]\n\
         \x20 %acc2 = phi float [ 0.0, %entry ], [ %acc2_n, %c_tail ]\n\
         \x20 %acc3 = phi float [ 0.0, %entry ], [ %acc3_n, %c_tail ]\n\
         \x20 %x_ch = add i32 %nc_base, %c\n\
         \x20 %x_ch64 = zext i32 %x_ch to i64\n\
         \x20 %x_base64 = mul i64 %x_ch64, %HW64\n\
         \x20 br i1 %in0, label %ld0, label %st0\n\
         ld0:\n\
         \x20 %xi0 = add i64 %x_base64, %pix0\n\
         \x20 %xp0 = getelementptr inbounds float, ptr addrspace(1) %X, i64 %xi0\n\
         \x20 %xv0 = load float, ptr addrspace(1) %xp0, align 4\n\
         \x20 br label %st0\n\
         st0:\n\
         \x20 %v0 = phi float [ 0.0, %cloop ], [ %xv0, %ld0 ]\n\
         \x20 %lp0 = getelementptr inbounds [4 x [100 x float]], ptr addrspace(3) @{name}.lds_tile, i32 0, i32 %wave, i32 %lane\n\
         \x20 store float %v0, ptr addrspace(3) %lp0, align 4\n\
         \x20 br i1 %p1_ok, label %chk1, label %comp\n\
         chk1:\n\
         \x20 br i1 %in1, label %ld1, label %st1\n\
         ld1:\n\
         \x20 %xi1 = add i64 %x_base64, %pix1\n\
         \x20 %xp1 = getelementptr inbounds float, ptr addrspace(1) %X, i64 %xi1\n\
         \x20 %xv1 = load float, ptr addrspace(1) %xp1, align 4\n\
         \x20 br label %st1\n\
         st1:\n\
         \x20 %v1 = phi float [ 0.0, %chk1 ], [ %xv1, %ld1 ]\n\
         \x20 %lp1 = getelementptr inbounds [4 x [100 x float]], ptr addrspace(3) @{name}.lds_tile, i32 0, i32 %wave, i32 %p1\n\
         \x20 store float %v1, ptr addrspace(3) %lp1, align 4\n\
         \x20 br label %comp\n\
         comp:\n\
         \x20 call void @llvm.amdgcn.wave.barrier()\n"
    );

    // Each lane reads its 3×3 neighborhood exclusively from its own wave's LDS slice (no cross-wave barrier needed).
    for r in 0..3u32 {
        for s in 0..3u32 {
            let idx = r * 3 + s;
            let _ = write!(
                out,
                "  %ry_{idx} = add i32 %ly, {r}\n\
                 \x20 %ry10_{idx} = mul i32 %ry_{idx}, 10\n\
                 \x20 %rx_{idx} = add i32 %lx, {s}\n\
                 \x20 %lidx_{idx} = add i32 %ry10_{idx}, %rx_{idx}\n\
                 \x20 %ltp_{idx} = getelementptr inbounds [4 x [100 x float]], ptr addrspace(3) @{name}.lds_tile, i32 0, i32 %wave, i32 %lidx_{idx}\n\
                 \x20 %tx_{idx} = load float, ptr addrspace(3) %ltp_{idx}, align 4\n"
            );
        }
    }
    out.push_str(
        "  %c64 = zext i32 %c to i64\n\
         \x20 %c9 = mul i64 %c64, 9\n\
         \x20 br label %wk_0\n\n",
    );
    for kk in 0..4u32 {
        let nxt = if kk + 1 < 4 {
            format!("wk_{}", kk + 1)
        } else {
            "c_tail".to_owned()
        };
        let join = format!("wk_{kk}_join");
        let _ = write!(
            out,
            "wk_{kk}:\n\
             \x20 %kl_{kk} = add i32 %k_base, {kk}\n\
             \x20 %kok_{kk} = icmp ult i32 %kl_{kk}, %K_g\n\
             \x20 br i1 %kok_{kk}, label %wk_{kk}_go, label %{join}\n\
             wk_{kk}_go:\n\
             \x20 %kg_{kk} = add i32 %k_g0, {kk}\n\
             \x20 %kg64_{kk} = zext i32 %kg_{kk} to i64\n\
             \x20 %wk0_{kk} = mul i64 %kg64_{kk}, %C9\n\
             \x20 %wb_{kk} = add i64 %wk0_{kk}, %c9\n"
        );
        let mut prev = format!("%acc{kk}");
        for p in 0..9u32 {
            let nxt_acc = format!("%am_{kk}_{p}");
            let _ = write!(
                out,
                "  %wi_{kk}_{p} = add i64 %wb_{kk}, {p}\n\
                 \x20 %wp_{kk}_{p} = getelementptr inbounds float, ptr addrspace(1) %W, i64 %wi_{kk}_{p}\n\
                 \x20 %wv_{kk}_{p} = load float, ptr addrspace(1) %wp_{kk}_{p}, align 4\n\
                 \x20 %wm_{kk}_{p} = fmul float %wv_{kk}_{p}, %tx_{p}\n\
                 \x20 {nxt_acc} = fadd float {prev}, %wm_{kk}_{p}\n"
            );
            prev = nxt_acc;
        }
        let _ = write!(
            out,
            "  br label %{join}\n\
             {join}:\n\
             \x20 %acc{kk}_n = phi float [ %acc{kk}, %wk_{kk} ], [ %am_{kk}_8, %wk_{kk}_go ]\n\
             \x20 br label %{nxt}\n"
        );
    }
    out.push_str(
        "c_tail:\n\
         \x20 call void @llvm.amdgcn.wave.barrier()\n\
         \x20 %c_next = add i32 %c, 4\n\
         \x20 %c_more = icmp ult i32 %c_next, %C_g\n\
         \x20 br i1 %c_more, label %cloop, label %reduce_store\n\n\
         reduce_store:\n\
         \x20 %ra0 = phi float [ 0.0, %entry ], [ %acc0_n, %c_tail ]\n\
         \x20 %ra1 = phi float [ 0.0, %entry ], [ %acc1_n, %c_tail ]\n\
         \x20 %ra2 = phi float [ 0.0, %entry ], [ %acc2_n, %c_tail ]\n\
         \x20 %ra3 = phi float [ 0.0, %entry ], [ %acc3_n, %c_tail ]\n",
    );
    for kk in 0..4u32 {
        let _ = write!(
            out,
            "  %rp_{kk} = getelementptr inbounds [4 x [4 x [64 x float]]], ptr addrspace(3) @{name}.lds_red, i32 0, i32 %wave, i32 {kk}, i32 %lane\n\
             \x20 store float %ra{kk}, ptr addrspace(3) %rp_{kk}, align 4\n"
        );
    }
    out.push_str(
        "  call void @llvm.amdgcn.s.barrier()\n\
         \x20 %is_w0 = icmp eq i32 %wave, 0\n\
         \x20 br i1 %is_w0, label %epi, label %exit\n\n\
         epi:\n\
         \x20 %oh = add i32 %oh0, %ly\n\
         \x20 %ow = add i32 %ow0, %lx\n\
         \x20 %oh_ok = icmp ult i32 %oh, %H\n\
         \x20 %ow_ok = icmp ult i32 %ow, %W_in\n\
         \x20 %hw_ok = and i1 %oh_ok, %ow_ok\n\
         \x20 br i1 %hw_ok, label %epi_go, label %exit\n\n\
         epi_go:\n\
         \x20 %scale = bitcast i32 %scale_bits to float\n\
         \x20 %has_z0 = icmp ne ptr addrspace(1) %Z, null\n\
         \x20 %sc_nz = fcmp one float %scale, 0.0\n\
         \x20 %use_z = and i1 %has_z0, %sc_nz\n\
         \x20 %use_bias = icmp ne ptr addrspace(1) %Bias, null\n\
         \x20 %rb = and i32 %flags, 2\n\
         \x20 %is_relu = icmp ne i32 %rb, 0\n\
         \x20 %oh64 = zext i32 %oh to i64\n\
         \x20 %ow64 = zext i32 %ow to i64\n\
         \x20 %opix_a = mul i64 %oh64, %W_in64\n\
         \x20 %opix = add i64 %opix_a, %ow64\n\
         \x20 %n_kt = mul i32 %n_idx, %K_tot\n\
         \x20 br label %ek_0\n\n",
    );
    for kk in 0..4u32 {
        let nxt = if kk + 1 < 4 {
            format!("ek_{}", kk + 1)
        } else {
            "exit".to_owned()
        };
        let _ = write!(
            out,
            "ek_{kk}:\n\
             \x20 %ekl_{kk} = add i32 %k_base, {kk}\n\
             \x20 %ekok_{kk} = icmp ult i32 %ekl_{kk}, %K_g\n\
             \x20 br i1 %ekok_{kk}, label %ek_{kk}_sum, label %{nxt}\n\
             ek_{kk}_sum:\n\
             \x20 %s0p_{kk} = getelementptr inbounds [4 x [4 x [64 x float]]], ptr addrspace(3) @{name}.lds_red, i32 0, i32 0, i32 {kk}, i32 %lane\n\
             \x20 %s1p_{kk} = getelementptr inbounds [4 x [4 x [64 x float]]], ptr addrspace(3) @{name}.lds_red, i32 0, i32 1, i32 {kk}, i32 %lane\n\
             \x20 %s2p_{kk} = getelementptr inbounds [4 x [4 x [64 x float]]], ptr addrspace(3) @{name}.lds_red, i32 0, i32 2, i32 {kk}, i32 %lane\n\
             \x20 %s3p_{kk} = getelementptr inbounds [4 x [4 x [64 x float]]], ptr addrspace(3) @{name}.lds_red, i32 0, i32 3, i32 {kk}, i32 %lane\n\
             \x20 %sv0_{kk} = load float, ptr addrspace(3) %s0p_{kk}, align 4\n\
             \x20 %sv1_{kk} = load float, ptr addrspace(3) %s1p_{kk}, align 4\n\
             \x20 %sv2_{kk} = load float, ptr addrspace(3) %s2p_{kk}, align 4\n\
             \x20 %sv3_{kk} = load float, ptr addrspace(3) %s3p_{kk}, align 4\n\
             \x20 %sa01_{kk} = fadd float %sv0_{kk}, %sv1_{kk}\n\
             \x20 %sa23_{kk} = fadd float %sv2_{kk}, %sv3_{kk}\n\
             \x20 %sum_{kk} = fadd float %sa01_{kk}, %sa23_{kk}\n\
             \x20 %ekg_{kk} = add i32 %k_g0, {kk}\n\
             \x20 %okc_{kk} = add i32 %n_kt, %ekg_{kk}\n\
             \x20 %okc64_{kk} = zext i32 %okc_{kk} to i64\n\
             \x20 %och_{kk} = mul i64 %okc64_{kk}, %HW64\n\
             \x20 %oi_{kk} = add i64 %och_{kk}, %opix\n\
             \x20 br i1 %use_z, label %ek_{kk}_z, label %ek_{kk}_b\n\
             ek_{kk}_z:\n\
             \x20 %zp_{kk} = getelementptr inbounds float, ptr addrspace(1) %Z, i64 %oi_{kk}\n\
             \x20 %zv_{kk} = load float, ptr addrspace(1) %zp_{kk}, align 4\n\
             \x20 %zs_{kk} = fmul float %zv_{kk}, %scale\n\
             \x20 %vz_{kk} = fadd float %sum_{kk}, %zs_{kk}\n\
             \x20 br label %ek_{kk}_b\n\
             ek_{kk}_b:\n\
             \x20 %v1_{kk} = phi float [ %sum_{kk}, %ek_{kk}_sum ], [ %vz_{kk}, %ek_{kk}_z ]\n\
             \x20 br i1 %use_bias, label %ek_{kk}_bl, label %ek_{kk}_st\n\
             ek_{kk}_bl:\n\
             \x20 %bi_{kk} = mul i32 %ekg_{kk}, %bias_str\n\
             \x20 %bv_{kk} = call float @load_bias(ptr addrspace(1) %Bias, i32 %bi_{kk}, i32 %flags)\n\
             \x20 %vb_{kk} = fadd float %v1_{kk}, %bv_{kk}\n\
             \x20 br label %ek_{kk}_st\n\
             ek_{kk}_st:\n\
             \x20 %v2_{kk} = phi float [ %v1_{kk}, %ek_{kk}_b ], [ %vb_{kk}, %ek_{kk}_bl ]\n\
             \x20 %neg_{kk} = fcmp olt float %v2_{kk}, 0.0\n\
             \x20 %dor_{kk} = and i1 %is_relu, %neg_{kk}\n\
             \x20 %v3_{kk} = select i1 %dor_{kk}, float 0.0, float %v2_{kk}\n\
             \x20 %yp_{kk} = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %oi_{kk}\n\
             \x20 store float %v3_{kk}, ptr addrspace(1) %yp_{kk}, align 4\n\
             \x20 br label %{nxt}\n\n"
        );
    }
    out.push_str(
        "exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

/// Spatial-coalesced NCHW `128×32×32` or `64×64×32` double-buffered MFMA iGEMM (`f16` / `bf16`).
fn emit_nchw_igemm_kernel(
    out: &mut String,
    name: &str,
    elem: ElemKind,
    tile_m: u32,
    tile_n: u32,
    bf16_abi: Bf16OperandAbi,
) {
    debug_assert!((tile_m == 128 && tile_n == 32) || (tile_m == 64 && tile_n == 64));
    let bk = 32u32;
    let k_steps = 2u32;
    let ety = elem.ir_ty();
    let ezero = elem.zero_lit();
    let a_row_groups = tile_m / 64; // 2 for 128x32, 1 for 64x64
    let m_per_wave = 2u32;
    let n_per_wave = 2u32;
    let lds_a_slab = tile_m * bk;
    let lds_b_slab = tile_n * bk;
    let lds_a_total = 2 * lds_a_slab;
    let lds_b_total = 2 * lds_b_slab;
    let params = emit_abi_params();
    let is_128x32 = tile_m == 128;

    let _ = write!(
        out,
        "@{name}.lds_a = internal addrspace(3) global [{lds_a_total} x {ety}] undef, align 16\n\
         @{name}.lds_b = internal addrspace(3) global [{lds_b_total} x {ety}] undef, align 16\n\n\
         define amdgpu_kernel void @{name}({params}) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bid_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %bid_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bid_z = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %ll = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n"
    );
    if is_128x32 {
        out.push_str(
            "  %wm = shl i32 %wave, 5\n\
             \x20 %wn = add i32 0, 0\n",
        );
    } else {
        out.push_str(
            "  %wrow = lshr i32 %wave, 1\n\
             \x20 %wcol = and i32 %wave, 1\n\
             \x20 %wm = shl i32 %wrow, 5\n\
             \x20 %wn = shl i32 %wcol, 5\n",
        );
    }
    let _ = write!(
        out,
        "  %scale = bitcast i32 %scale_bits to float\n\
         \x20 %relu_bit = and i32 %flags, 2\n\
         \x20 %is_relu = icmp ne i32 %relu_bit, 0\n\
         \x20 %spatial = mul i32 %OH, %OW\n\
         \x20 %M = mul i32 %N, %spatial\n\
         \x20 %RS = mul i32 %R, %S\n\
         \x20 %CRS = mul i32 %C_g, %RS\n\
         \x20 %HW = mul i32 %H, %W_in\n\
         \x20 %C_tot = mul i32 %C_g, %G\n\
         \x20 %K_tot = mul i32 %K_g, %G\n\
         \x20 %g_cg = mul i32 %bid_z, %C_g\n\
         \x20 %g_kg = mul i32 %bid_z, %K_g\n\
         \x20 %tile_m = mul i32 %bid_x, {tile_m}\n\
         \x20 %tile_n = mul i32 %bid_y, {tile_n}\n\
         \x20 %C_tot64 = zext i32 %C_tot to i64\n\
         \x20 %K_tot64 = zext i32 %K_tot to i64\n\
         \x20 %W_in64 = zext i32 %W_in to i64\n\
         \x20 %HW64 = zext i32 %HW to i64\n\
         \x20 %sp64 = zext i32 %spatial to i64\n\
         \x20 %g_cg64 = zext i32 %g_cg to i64\n\
         \x20 %g_kg64 = zext i32 %g_kg to i64\n\
         \x20 %k_wave0 = shl i32 %wave, 3\n"
    );

    // Prologue: precompute spatial (n, ih0, iw0) ONCE per lane (adjacent lanes -> adjacent ow!).
    for mg in 0..a_row_groups {
        let _ = write!(
            out,
            "  %am_l{mg} = add i32 %lane, {}\n\
             \x20 %am_g{mg} = add i32 %tile_m, %am_l{mg}\n\
             \x20 %am_ok{mg} = icmp ult i32 %am_g{mg}, %M\n\
             \x20 %an{mg} = call i32 @fast_div(i32 %am_g{mg}, i32 %m_sp, i32 %s_sp)\n\
             \x20 %an_sp{mg} = mul i32 %an{mg}, %spatial\n\
             \x20 %ao{mg} = sub i32 %am_g{mg}, %an_sp{mg}\n\
             \x20 %aoh{mg} = call i32 @fast_div(i32 %ao{mg}, i32 %m_ow, i32 %s_ow)\n\
             \x20 %aoh_ow{mg} = mul i32 %aoh{mg}, %OW\n\
             \x20 %aow{mg} = sub i32 %ao{mg}, %aoh_ow{mg}\n\
             \x20 %aih0_t{mg} = mul i32 %aoh{mg}, %sh\n\
             \x20 %aih0_{mg} = sub i32 %aih0_t{mg}, %ph\n\
             \x20 %aiw0_t{mg} = mul i32 %aow{mg}, %sw\n\
             \x20 %aiw0_{mg} = sub i32 %aiw0_t{mg}, %pw\n\
             \x20 %an64_{mg} = zext i32 %an{mg} to i64\n\
             \x20 %an_ct{mg} = mul i64 %an64_{mg}, %C_tot64\n\
             \x20 %an_hw_ct{mg} = mul i64 %an_ct{mg}, %HW64\n\
             \x20 %am_row{mg} = mul i32 %am_l{mg}, {bk}\n\
             \x20 %am_sw0_{mg} = and i32 %am_l{mg}, 7\n\
             \x20 %am_sw_{mg} = shl i32 %am_sw0_{mg}, 2\n",
            mg * 64
        );
    }

    // B-tile thread mapping:
    //   128x32: 32 rows x 32 cols = 1024 elems / 256 thr = 1 chunk of <4 x ety> per thread
    //   64x64:  64 rows x 32 cols = 2048 elems / 256 thr = 2 chunks of <4 x ety> per thread
    let b_chunks = if is_128x32 { 1u32 } else { 2u32 };
    if is_128x32 {
        out.push_str(
            "  %b_lrow = lshr i32 %tid, 3\n\
             \x20 %b_k0_0 = and i32 %tid, 7\n\
             \x20 %b_k0 = shl i32 %b_k0_0, 2\n",
        );
    } else {
        out.push_str(
            "  %b_lrow = lshr i32 %tid, 2\n\
             \x20 %b_k0_0 = and i32 %tid, 3\n\
             \x20 %b_k0 = shl i32 %b_k0_0, 3\n",
        );
    }
    let _ = write!(
        out,
        "  %g_kg_crs = mul i32 %g_kg, %CRS\n\
         \x20 %b_ln = add i32 %tile_n, %b_lrow\n\
         \x20 %b_rok = icmp ult i32 %b_ln, %K_g\n\
         \x20 %b_wrow0 = mul i32 %b_ln, %CRS\n\
         \x20 %b_wrow = add i32 %g_kg_crs, %b_wrow0\n\
         \x20 %b_wrow64 = zext i32 %b_wrow to i64\n\
         \x20 %b_row = mul i32 %b_lrow, {bk}\n\
         \x20 %b_sw0 = and i32 %b_lrow, 7\n\
         \x20 %b_sw = shl i32 %b_sw0, 2\n"
    );

    let emit_tile_gld = |out: &mut String, tag: &str, kt_sym: &str| {
        let _ = write!(
            out,
            "  br label %{tag}_gld_s\n\
             {tag}_gld_s:\n"
        );
        // Spatial-coalesced A-tile global loads into SSA regs (zero LDS stores yet!).
        let mut prev_blk = format!("{tag}_gld_s");
        for e in 0..8u32 {
            let ep = format!("{tag}_ke{e}");
            let _ = write!(
                out,
                "  %{ep}_kl = add i32 %k_wave0, {e}\n\
                 \x20 %{ep}_gk = add i32 {kt_sym}, %{ep}_kl\n\
                 \x20 %{ep}_kok = icmp ult i32 %{ep}_gk, %CRS\n\
                 \x20 %{ep}_c = call i32 @fast_div(i32 %{ep}_gk, i32 %m_c, i32 %s_c)\n\
                 \x20 %{ep}_crs = mul i32 %{ep}_c, %RS\n\
                 \x20 %{ep}_rs = sub i32 %{ep}_gk, %{ep}_crs\n\
                 \x20 %{ep}_r = call i32 @fast_div(i32 %{ep}_rs, i32 %m_s, i32 %s_s)\n\
                 \x20 %{ep}_rS = mul i32 %{ep}_r, %S\n\
                 \x20 %{ep}_s = sub i32 %{ep}_rs, %{ep}_rS\n\
                 \x20 %{ep}_rdh = mul i32 %{ep}_r, %dh\n\
                 \x20 %{ep}_sdw = mul i32 %{ep}_s, %dw\n\
                 \x20 %{ep}_c64 = zext i32 %{ep}_c to i64\n\
                 \x20 %{ep}_cgc = add i64 %g_cg64, %{ep}_c64\n\
                 \x20 %{ep}_chw = mul i64 %{ep}_cgc, %HW64\n"
            );
            for mg in 0..a_row_groups {
                let p = format!("{ep}_m{mg}");
                let _ = write!(
                    out,
                    "  %{p}_ih = add i32 %aih0_{mg}, %{ep}_rdh\n\
                     \x20 %{p}_iw = add i32 %aiw0_{mg}, %{ep}_sdw\n\
                     \x20 %{p}_hok = icmp ult i32 %{p}_ih, %H\n\
                     \x20 %{p}_wok = icmp ult i32 %{p}_iw, %W_in\n\
                     \x20 %{p}_hw = and i1 %{p}_hok, %{p}_wok\n\
                     \x20 %{p}_mk = and i1 %am_ok{mg}, %{ep}_kok\n\
                     \x20 %{p}_do = and i1 %{p}_mk, %{p}_hw\n\
                     \x20 br i1 %{p}_do, label %{p}_ld, label %{p}_jn\n\
                     {p}_ld:\n\
                     \x20 %{p}_ih64 = zext i32 %{p}_ih to i64\n\
                     \x20 %{p}_iw64 = zext i32 %{p}_iw to i64\n\
                     \x20 %{p}_ihw = mul i64 %{p}_ih64, %W_in64\n\
                     \x20 %{p}_pix = add i64 %{p}_ihw, %{p}_iw64\n\
                     \x20 %{p}_b0 = add i64 %an_hw_ct{mg}, %{ep}_chw\n\
                     \x20 %{p}_xi = add i64 %{p}_b0, %{p}_pix\n\
                     \x20 %{p}_xp = getelementptr inbounds {ety}, ptr addrspace(1) %X, i64 %{p}_xi\n\
                     \x20 %{p}_lv = load {ety}, ptr addrspace(1) %{p}_xp, align 2\n\
                     \x20 br label %{p}_jn\n\
                     {p}_jn:\n\
                     \x20 %{tag}_av_{e}_{mg} = phi {ety} [ {ezero}, %{prev_blk} ], [ %{p}_lv, %{p}_ld ]\n"
                );
                prev_blk = format!("{p}_jn");
            }
        }
        // Vectorized B-tile global loads into `<4 x ety>` SSA values (zero LDS stores yet!).
        for ch in 0..b_chunks {
            let bp = format!("{tag}_bc{ch}");
            let _ = write!(
                out,
                "  %{bp}_k0 = add i32 %b_k0, {}\n\
                 \x20 %{bp}_gk0 = add i32 {kt_sym}, %{bp}_k0\n\
                 \x20 %{bp}_gk4 = add i32 %{bp}_gk0, 4\n\
                 \x20 %{bp}_in4 = icmp ule i32 %{bp}_gk4, %CRS\n\
                 \x20 %{bp}_gok4 = and i1 %b_rok, %{bp}_in4\n\
                 \x20 %{bp}_gk0_64 = zext i32 %{bp}_gk0 to i64\n\
                 \x20 %{bp}_wi0 = add i64 %b_wrow64, %{bp}_gk0_64\n\
                 \x20 %{bp}_al = and i64 %{bp}_wi0, 3\n\
                 \x20 %{bp}_al0 = icmp eq i64 %{bp}_al, 0\n\
                 \x20 %{bp}_fast = and i1 %{bp}_gok4, %{bp}_al0\n\
                 \x20 br i1 %{bp}_fast, label %{bp}_vf, label %{bp}_tail\n\
                 {bp}_vf:\n\
                 \x20 %{bp}_wp = getelementptr inbounds {ety}, ptr addrspace(1) %W, i64 %{bp}_wi0\n\
                 \x20 %{bp}_wv = load <4 x {ety}>, ptr addrspace(1) %{bp}_wp, align 8\n\
                 \x20 br label %{bp}_end\n\
                 {bp}_tail:\n",
                ch * 4
            );
            let mut tb_prev = format!("{bp}_tail");
            for j in 0..4u32 {
                let jp = format!("{bp}_t{j}");
                let _ = write!(
                    out,
                    "  %{jp}_gk = add i32 %{bp}_gk0, {j}\n\
                     \x20 %{jp}_ok0 = icmp ult i32 %{jp}_gk, %CRS\n\
                     \x20 %{jp}_ok = and i1 %b_rok, %{jp}_ok0\n\
                     \x20 br i1 %{jp}_ok, label %{jp}_ld, label %{jp}_jn\n\
                     {jp}_ld:\n\
                     \x20 %{jp}_wi = add i64 %{bp}_wi0, {j}\n\
                     \x20 %{jp}_wp = getelementptr inbounds {ety}, ptr addrspace(1) %W, i64 %{jp}_wi\n\
                     \x20 %{jp}_lv = load {ety}, ptr addrspace(1) %{jp}_wp, align 2\n\
                     \x20 br label %{jp}_jn\n\
                     {jp}_jn:\n\
                     \x20 %{jp}_v = phi {ety} [ {ezero}, %{tb_prev} ], [ %{jp}_lv, %{jp}_ld ]\n"
                );
                tb_prev = format!("{jp}_jn");
            }
            let _ = write!(
                out,
                "  %{bp}_tv0 = insertelement <4 x {ety}> zeroinitializer, {ety} %{bp}_t0_v, i32 0\n\
                 \x20 %{bp}_tv1 = insertelement <4 x {ety}> %{bp}_tv0, {ety} %{bp}_t1_v, i32 1\n\
                 \x20 %{bp}_tv2 = insertelement <4 x {ety}> %{bp}_tv1, {ety} %{bp}_t2_v, i32 2\n\
                 \x20 %{bp}_tv3 = insertelement <4 x {ety}> %{bp}_tv2, {ety} %{bp}_t3_v, i32 3\n\
                 \x20 br label %{bp}_tail_done\n\
                 {bp}_tail_done:\n\
                 \x20 br label %{bp}_end\n\
                 {bp}_end:\n\
                 \x20 %{tag}_bv_{ch} = phi <4 x {ety}> [ %{bp}_wv, %{bp}_vf ], [ %{bp}_tv3, %{bp}_tail_done ]\n"
            );
        }
    };
    let emit_tile_dsw = |out: &mut String, tag: &str, pfx: &str, buf_sym: &str| {
        let _ = write!(
            out,
            "  %{tag}_ao = mul i32 {buf_sym}, {lds_a_slab}\n\
             \x20 %{tag}_bo = mul i32 {buf_sym}, {lds_b_slab}\n\
             \x20 %{tag}_la = getelementptr inbounds {ety}, ptr addrspace(3) @{name}.lds_a, i32 %{tag}_ao\n\
             \x20 %{tag}_lb = getelementptr inbounds {ety}, ptr addrspace(3) @{name}.lds_b, i32 %{tag}_bo\n"
        );
        // Pack 4 contiguous A values into `<4 x ety>` and emit vectorized `ds_write_b64` (`align 8`).
        for mg in 0..a_row_groups {
            for q in 0..2u32 {
                let e0 = q * 4;
                let qp = format!("{tag}_ad_{mg}_{q}");
                let _ = write!(
                    out,
                    "  %{qp}_v0 = insertelement <4 x {ety}> zeroinitializer, {ety} %{pfx}_av_{e0}_{mg}, i32 0\n\
                     \x20 %{qp}_v1 = insertelement <4 x {ety}> %{qp}_v0, {ety} %{pfx}_av_{}_{mg}, i32 1\n\
                     \x20 %{qp}_v2 = insertelement <4 x {ety}> %{qp}_v1, {ety} %{pfx}_av_{}_{mg}, i32 2\n\
                     \x20 %{qp}_v3 = insertelement <4 x {ety}> %{qp}_v2, {ety} %{pfx}_av_{}_{mg}, i32 3\n\
                     \x20 %{qp}_kl = add i32 %k_wave0, {e0}\n\
                     \x20 %{qp}_cs = xor i32 %{qp}_kl, %am_sw_{mg}\n\
                     \x20 %{qp}_si = add i32 %am_row{mg}, %{qp}_cs\n\
                     \x20 %{qp}_sp = getelementptr inbounds {ety}, ptr addrspace(3) %{tag}_la, i32 %{qp}_si\n\
                     \x20 store <4 x {ety}> %{qp}_v3, ptr addrspace(3) %{qp}_sp, align 8\n",
                    e0 + 1,
                    e0 + 2,
                    e0 + 3
                );
            }
        }
        // Vectorized B-tile `ds_write_b64` (`align 8`).
        for ch in 0..b_chunks {
            let bp = format!("{tag}_bd_{ch}");
            let _ = write!(
                out,
                "  %{bp}_k0 = add i32 %b_k0, {}\n\
                 \x20 %{bp}_cs = xor i32 %{bp}_k0, %b_sw\n\
                 \x20 %{bp}_si = add i32 %b_row, %{bp}_cs\n\
                 \x20 %{bp}_sp = getelementptr inbounds {ety}, ptr addrspace(3) %{tag}_lb, i32 %{bp}_si\n\
                 \x20 store <4 x {ety}> %{pfx}_bv_{ch}, ptr addrspace(3) %{bp}_sp, align 8\n",
                ch * 4
            );
        }
    };

    out.push_str(
        "  %has_k = icmp ugt i32 %CRS, 0\n\
         \x20 br i1 %has_k, label %pro, label %epi_zero\n\n\
         pro:\n",
    );
    emit_tile_gld(out, "pr", "0");
    out.push_str("  br label %pro_dsw\npro_dsw:\n");
    emit_tile_dsw(out, "prd", "pr", "0");
    out.push_str(
        "  br label %pro_done\n\
         pro_done:\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 br label %kloop\n\n\
         epi_zero:\n\
         \x20 br label %epi\n\n\
         kloop:\n\
         \x20 %kt = phi i32 [ 0, %pro_done ], [ %kt_n, %pf_dsw ]\n\
         \x20 %buf = phi i32 [ 0, %pro_done ], [ %buf_n, %pf_dsw ]\n",
    );
    for mi in 0..m_per_wave {
        for ni in 0..n_per_wave {
            let _ = writeln!(
                out,
                "  %acc_{mi}_{ni} = phi <4 x float> [ zeroinitializer, %pro_done ], [ %accn_{mi}_{ni}, %pf_dsw ]"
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
    emit_tile_gld(out, "pf", "%kt_n");
    out.push_str("  br label %comp_start\n\ncomp_start:\n");
    let last_pf_pred = format!("pf_bc{}_end", b_chunks - 1);
    for e in 0..8u32 {
        for mg in 0..a_row_groups {
            let _ = writeln!(
                out,
                "  %pfa_av_{e}_{mg} = phi {ety} [ undef, %kloop ], [ %pf_av_{e}_{mg}, %{last_pf_pred} ]"
            );
        }
    }
    for ch in 0..b_chunks {
        let _ = writeln!(
            out,
            "  %pfa_bv_{ch} = phi <4 x {ety}> [ undef, %kloop ], [ %pf_bv_{ch}, %{last_pf_pred} ]"
        );
    }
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
    let bf_ty = match bf16_abi {
        Bf16OperandAbi::I16 => "i16",
        Bf16OperandAbi::Bfloat => "bfloat",
    };
    let mut cur_acc: Vec<Vec<String>> = (0..m_per_wave)
        .map(|mi| (0..n_per_wave).map(|ni| format!("%acc_{mi}_{ni}")).collect())
        .collect();
    for ks in 0..k_steps {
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
    out.push_str(
        "  br i1 %has_nxt, label %pf_dsw, label %epi\n\n\
         pf_dsw:\n",
    );
    emit_tile_dsw(out, "pfd", "pfa", "%buf_n");
    out.push_str(
        "  call void @llvm.amdgcn.s.barrier()\n\
         \x20 br label %kloop\n\n\
         epi:\n",
    );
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
                     \x20 %{lbl}_no = call i32 @fast_div(i32 %{lbl}_m, i32 %m_sp, i32 %s_sp)\n\
                     \x20 %{lbl}_nosp = mul i32 %{lbl}_no, %spatial\n\
                     \x20 %{lbl}_po = sub i32 %{lbl}_m, %{lbl}_nosp\n\
                     \x20 %{lbl}_no64 = zext i32 %{lbl}_no to i64\n\
                     \x20 %{lbl}_po64 = zext i32 %{lbl}_po to i64\n\
                     \x20 %{lbl}_nc0 = mul i64 %{lbl}_no64, %K_tot64\n\
                     \x20 %{lbl}_nc1 = add i64 %{lbl}_nc0, %ek_g64_{ni}\n\
                     \x20 %{lbl}_nc2 = mul i64 %{lbl}_nc1, %sp64\n\
                     \x20 %{lbl}_oi = add i64 %{lbl}_nc2, %{lbl}_po64\n\
                     \x20 %{lbl}_v0 = extractelement <4 x float> %ef_{mi}_{ni}, i32 {i}\n\
                     \x20 br i1 %use_z, label %{lbl}_zl, label %{lbl}_ep\n\
                     {lbl}_zl:\n\
                     \x20 %{lbl}_zp = getelementptr inbounds {ety}, ptr addrspace(1) %Z, i64 %{lbl}_oi\n\
                     \x20 %{lbl}_zraw = load {ety}, ptr addrspace(1) %{lbl}_zp, align 2\n",
                    mi * 16 + i
                );
                match elem {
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
                    ElemKind::F16 => {
                        let _ = write!(
                            out,
                            "  %{lbl}_out = fptrunc float %{lbl}_v3 to half\n\
                             \x20 store half %{lbl}_out, ptr addrspace(1) %{lbl}_yp, align 2\n"
                        );
                    }
                    ElemKind::Bf16 => {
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
    out.push_str(
        "exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_valid_ir_and_metadata_for_cdna3_and_cdna4() {
        assert!(is_conv_nchw_fast_module_request(
            b"; AMDA_CONV_NCHW_FAST_MODULE v2\0"
        ));
        assert!(is_conv_nchw_fast_module_request(
            b"  \n; AMDA_CONV_NCHW_FAST_MODULE v1"
        ));
        assert!(!is_conv_nchw_fast_module_request(
            b"; AMDA_CONV_IGEMM_MODULE v2\0"
        ));
        let metas = conv_nchw_fast_module_kernel_metadata_list();
        assert_eq!(metas.len(), CONV_NCHW_FAST_KERNEL_COUNT);
        for m in &metas {
            assert_eq!(m.kernarg_segment_size, CONV_IGEMM_KERNARG_BYTES);
            assert_eq!(m.max_flat_workgroup_size, CONV_IGEMM_BLOCK_THREADS);
            assert!(m.group_segment_fixed_size <= 65_536);
        }
        for target in [IsaTarget::Gfx942, IsaTarget::Gfx950] {
            for abi in [Bf16OperandAbi::I16, Bf16OperandAbi::Bfloat] {
                let ir = emit_conv_nchw_fast_module_llvm_ir(target, abi).unwrap();
                for name in [
                    CONV_NCHW_DIRECT_3X3_SPLITC_F32,
                    CONV_NCHW_IGEMM_F16_128X32,
                    CONV_NCHW_IGEMM_BF16_128X32,
                    CONV_NCHW_IGEMM_F16_64X64,
                    CONV_NCHW_IGEMM_BF16_64X64,
                ] {
                    assert!(ir.contains(&format!("@{name}(")), "missing {name}");
                }
                assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16"));
                assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16bf16.1k"));
                assert!(ir.contains("@llvm.amdgcn.s.barrier()"));
                assert!(ir.contains("@llvm.amdgcn.wave.barrier()"));
                assert!(ir.contains("attributes #0 = { nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" }"));
            }
        }
        assert!(emit_conv_nchw_fast_module_llvm_ir(IsaTarget::Gfx1200, Bf16OperandAbi::I16).is_none());
    }

    #[test]
    fn conv_nchw_fast_module_assembles_zero_spill_if_llvm_present() {
        let _llvm_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        if !crate::cache::tier1_has_external_llvm() {
            return;
        }
        let ir = emit_conv_nchw_fast_module_llvm_ir(IsaTarget::Gfx942, Bf16OperandAbi::I16)
            .expect("gfx942 conv_nchw_fast IR");
        let hsaco = crate::llvm_toolchain::compile_llvm_ir_to_hsaco(&ir, IsaTarget::Gfx942)
            .expect("compile conv_nchw_fast HSACO");
        let parsed = amda_elf::parse_hsaco(&hsaco).expect("parse conv_nchw_fast HSACO");
        assert_eq!(parsed.isa, IsaTarget::Gfx942);
        assert_eq!(parsed.kernel_descriptors.len(), CONV_NCHW_FAST_KERNEL_COUNT);
        for (idx, kd) in parsed.kernel_descriptors.iter().enumerate() {
            assert_eq!(
                kd.private_segment_fixed_size, 0,
                "conv_nchw_fast kernel {idx} spilled to scratch!"
            );
        }
    }
}
