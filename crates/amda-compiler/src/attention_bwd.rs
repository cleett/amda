//! On-demand Tier-1 AMDGPU FlashAttention-2 backward LLVM IR module (`+0 KiB` AOT growth).
//!
//! Emits a three-kernel backward pipeline (`amda_fa2_bwd_prep`, `amda_fa2_bwd_main`,
//! `amda_fa2_bwd_post`) compiled on first training step into `~/.cache/amda` without touching
//! `core_builtin.amda-aot` (`docs/M13_PLAN.md` §2.1, Issue #237):
//!
//! * [`FA2_BWD_PREP_KERNEL_NAME`] (`256` threads/WG = `8` rows × `32` `d`-lanes, `0 B` LDS):
//!   Computes exact `D[row] = sum_{d=0..head_dim-1} float(dO[row, d]) * float(O[row, d])` via
//!   vectorized `<8 x half>` / `<8 x i16>` global bursts + `ds_bpermute` butterfly reduction and
//!   zeroes `dq_accum` (`f32`).
//! * [`FA2_BWD_MAIN_KERNEL_NAME`] (`256` threads/WG = `8` `k_cols` × `32` `d`-lanes, `24,896 B <= 32 KiB` LDS):
//!   Partitions `(kv_tile, h_kv, batch)` so each 32-lane subgroup keeps `K_j, V_j` (`<= 8` floats/lane)
//!   and accumulates `dK_j, dV_j` in FP32 VGPRs with **zero atomics** across all GQA query heads
//!   sharing `h_kv` (`0` VGPR scratch spills across CDNA3/4 and RDNA2/3/4). Stages `Br = 8` `Q` and
//!   `dO` tiles in bank-conflict-free LDS, skips masked causal / sliding-window tiles in `O(1)`,
//!   applies exact `softcap` `sech^2` derivative, pre-reduces `dS @ K_tile` across the 8 `k_cols` in
//!   LDS (`8×` fewer global atomics), and accumulates into `dq_accum` via hardware `atomicrmw fadd`
//!   (`!amdgpu.no.fine.grained.memory`).
//! * [`FA2_BWD_POST_KERNEL_NAME`] (`256` threads/WG = `8` rows × `32` `d`-lanes, `0 B` LDS):
//!   Converts `dq_accum` (`f32`, or `null` = `0.0f` for stream-ordered `zero_tensors` zeroing) into
//!   arbitrary strided `dQ` (`FP16`, `BF16`, or `FP32`) using `<8 x half>` / `<8 x i16>` stores on
//!   aligned tiles.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the on-demand Tier-1 FA2 backward module.
pub const FLASH_ATTN_BWD_MODULE_SENTINEL: &str = "; AMDA_FA2_BWD_MODULE v1";
/// Prefix matched by [`is_flash_attn_bwd_module_request`].
pub const FA2_BWD_MODULE_PREFIX: &str = "; AMDA_FA2_BWD_MODULE";
/// Alternate long-form prefix accepted by [`is_flash_attn_bwd_module_request`].
pub const FLASH_ATTN_BWD_ALT_PREFIX: &str = "; AMDA_FLASH_ATTN_BWD_MODULE";
/// Versioned `~/.cache/amda` key tag for [`emit_flash_attn_bwd_llvm_ir`].
pub const FA2_BWD_CACHE_TAG: &[u8] = b"; AMDA_FA2_BWD_MODULE v1";

/// Kernel 1: `D = rowsum(dO * O)` + `dq_accum = 0` (`256` threads, `0 B` LDS).
pub const FA2_BWD_PREP_KERNEL_NAME: &str = "amda_fa2_bwd_prep";
/// Kernel 2: Tiled recomputation + register `dK, dV` + `atomicrmw fadd` `dq_accum` (`256` threads, `<= 32 KiB` LDS).
pub const FA2_BWD_MAIN_KERNEL_NAME: &str = "amda_fa2_bwd_main";
/// Kernel 3: `dq_accum` (`f32`) -> strided `dQ` (`f16` / `bf16`) conversion (`256` threads, `0 B` LDS).
pub const FA2_BWD_POST_KERNEL_NAME: &str = "amda_fa2_bwd_post";

/// Threads per workgroup for all three FA2 backward kernels (`8` subgroups × `32` `d`-lanes).
pub const FA2_BWD_BLOCK_THREADS: u32 = 256;
/// Query rows staged per inner LDS tile (`Br = 8`).
pub const FA2_BWD_BR: u32 = 8;
/// Key/Value columns owned in registers per workgroup (`Bc = 8`).
pub const FA2_BWD_BC: u32 = 8;
/// Static LDS bytes used by [`FA2_BWD_MAIN_KERNEL_NAME`] (`3 × 8 KiB + 256 B + 32 B + 32 B = 24,896 B <= 32 KiB`).
pub const FA2_BWD_MAIN_LDS_BYTES: u32 = 8192 + 8192 + 8192 + 256 + 32 + 32;
/// Unpadded kernarg bytes for [`FA2_BWD_PREP_KERNEL_NAME`] (`11 × 8 + 6 × 4 = 112 B`).
pub const FA2_BWD_PREP_KERNARG_BYTES: u32 = 112;
/// Unpadded kernarg bytes for [`FA2_BWD_MAIN_KERNEL_NAME`] (`29 × 8 + 13 × 4 = 284 B`).
pub const FA2_BWD_MAIN_KERNARG_BYTES: u32 = 284;
/// Unpadded kernarg bytes for [`FA2_BWD_POST_KERNEL_NAME`] (`6 × 8 + 5 × 4 = 68 B`).
pub const FA2_BWD_POST_KERNARG_BYTES: u32 = 68;
/// Number of kernels exported by [`emit_flash_attn_bwd_llvm_ir`].
pub const FA2_BWD_KERNEL_COUNT: usize = 3;

const ATTN_BWD_DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-",
    "p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-",
    "v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-",
    "n32:64-S32-A5-G1-ni:7:8:9"
);

/// Returns `true` when `data` (optionally NUL-terminated) requests the Tier-1 FA2 backward module.
pub fn is_flash_attn_bwd_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(FA2_BWD_MODULE_PREFIX.as_bytes())
        || trimmed.starts_with(FLASH_ATTN_BWD_ALT_PREFIX.as_bytes())
}

fn ptr_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 8,
        value_kind: ValueKind::GlobalBuffer,
    }
}

fn val_arg(name: &str, offset: u32, size: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size,
        value_kind: ValueKind::ByValue,
    }
}

/// Kernel argument layout for [`FA2_BWD_PREP_KERNEL_NAME`] (`112 B`).
pub fn flash_attn_bwd_prep_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        ptr_arg("dout_ptr", 0),
        ptr_arg("out_ptr", 8),
        ptr_arg("d_ptr", 16),
        ptr_arg("dq_accum_ptr", 24),
        ptr_arg("cu_seqlens_q_ptr", 32),
        val_arg("do_s0", 40, 8),
        val_arg("do_s1", 48, 8),
        val_arg("do_s2", 56, 8),
        val_arg("o_s0", 64, 8),
        val_arg("o_s1", 72, 8),
        val_arg("o_s2", 80, 8),
        val_arg("batch_offset", 88, 4),
        val_arg("total_q", 92, 4),
        val_arg("seqlen_q_const", 96, 4),
        val_arg("num_heads_q", 100, 4),
        val_arg("head_dim", 104, 4),
        val_arg("dtype", 108, 4),
    ]
}

/// Kernel argument layout for [`FA2_BWD_MAIN_KERNEL_NAME`] (`284 B`).
pub fn flash_attn_bwd_main_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        ptr_arg("dout_ptr", 0),
        ptr_arg("q_ptr", 8),
        ptr_arg("k_ptr", 16),
        ptr_arg("v_ptr", 24),
        ptr_arg("lse_ptr", 32),
        ptr_arg("d_ptr", 40),
        ptr_arg("dq_accum_ptr", 48),
        ptr_arg("dk_ptr", 56),
        ptr_arg("dv_ptr", 64),
        ptr_arg("cu_seqlens_q_ptr", 72),
        ptr_arg("cu_seqlens_k_ptr", 80),
        val_arg("do_s0", 88, 8),
        val_arg("do_s1", 96, 8),
        val_arg("do_s2", 104, 8),
        val_arg("q_s0", 112, 8),
        val_arg("q_s1", 120, 8),
        val_arg("q_s2", 128, 8),
        val_arg("k_s0", 136, 8),
        val_arg("k_s1", 144, 8),
        val_arg("k_s2", 152, 8),
        val_arg("v_s0", 160, 8),
        val_arg("v_s1", 168, 8),
        val_arg("v_s2", 176, 8),
        val_arg("dk_s0", 184, 8),
        val_arg("dk_s1", 192, 8),
        val_arg("dk_s2", 200, 8),
        val_arg("dv_s0", 208, 8),
        val_arg("dv_s1", 216, 8),
        val_arg("dv_s2", 224, 8),
        val_arg("batch_offset", 232, 4),
        val_arg("total_q", 236, 4),
        val_arg("seqlen_q_const", 240, 4),
        val_arg("seqlen_k_const", 244, 4),
        val_arg("num_heads_q", 248, 4),
        val_arg("num_heads_kv", 252, 4),
        val_arg("head_dim", 256, 4),
        val_arg("softmax_scale", 260, 4),
        val_arg("is_causal", 264, 4),
        val_arg("window_left", 268, 4),
        val_arg("window_right", 272, 4),
        val_arg("softcap", 276, 4),
        val_arg("dtype", 280, 4),
    ]
}

/// Kernel argument layout for [`FA2_BWD_POST_KERNEL_NAME`] (`68 B`).
pub fn flash_attn_bwd_post_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        ptr_arg("dq_ptr", 0),
        ptr_arg("dq_accum_ptr", 8),
        ptr_arg("cu_seqlens_q_ptr", 16),
        val_arg("dq_s0", 24, 8),
        val_arg("dq_s1", 32, 8),
        val_arg("dq_s2", 40, 8),
        val_arg("batch_offset", 48, 4),
        val_arg("seqlen_q_const", 52, 4),
        val_arg("num_heads_q", 56, 4),
        val_arg("head_dim", 60, 4),
        val_arg("dtype", 64, 4),
    ]
}

/// Metadata list for all three kernels emitted by [`emit_flash_attn_bwd_llvm_ir`].
pub fn flash_attn_bwd_module_kernel_metadata_list(target: IsaTarget) -> Vec<KernelMetadata> {
    let wf = target.native_wave_size();
    vec![
        KernelMetadata {
            name: FA2_BWD_PREP_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_BWD_PREP_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_BWD_PREP_KERNARG_BYTES,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_bwd_prep_kernel_args(),
        },
        KernelMetadata {
            name: FA2_BWD_MAIN_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_BWD_MAIN_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_BWD_MAIN_KERNARG_BYTES,
            group_segment_fixed_size: FA2_BWD_MAIN_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_bwd_main_kernel_args(),
        },
        KernelMetadata {
            name: FA2_BWD_POST_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_BWD_POST_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_BWD_POST_KERNARG_BYTES,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_bwd_post_kernel_args(),
        },
    ]
}

fn llvm_f32_hex(bits: u32) -> String {
    format!("0x{:016X}", f64::from(f32::from_bits(bits)).to_bits())
}

/// Emits the complete AMDGPU LLVM IR module for FlashAttention-2 backward on `target`.
pub fn emit_flash_attn_bwd_llvm_ir(target: IsaTarget) -> String {
    let wave_size = target.native_wave_size();
    let wave_mask = wave_size - 1;
    let wave_features = if wave_size == 64 {
        "-wavefrontsize32,+wavefrontsize64"
    } else {
        "+wavefrontsize32,-wavefrontsize64"
    };
    let log2_e = llvm_f32_hex(0x3FB8_AA3B);

    let mut out = String::with_capacity(96 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_fa2_bwd'");
    let _ = writeln!(out, "target datalayout = \"{ATTN_BWD_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");

    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #2\n\
         declare void @llvm.amdgcn.s.barrier() #3\n\
         declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #4\n\
         declare float @llvm.fma.f32(float, float, float) #2\n\
         declare float @llvm.exp2.f32(float) #2\n\
         declare float @llvm.fabs.f32(float) #2\n\
         declare i32 @llvm.umin.i32(i32, i32) #2\n\
         declare i32 @llvm.smax.i32(i32, i32) #2\n\
         declare i32 @llvm.smin.i32(i32, i32) #2\n\n",
    );

    emit_bwd_helpers(&mut out, &log2_e);
    emit_bwd_prep_kernel(&mut out, wave_mask);
    emit_bwd_main_kernel(&mut out, wave_mask, &log2_e);
    emit_bwd_post_kernel(&mut out);

    let cpu = target.as_str();
    let _ = writeln!(
        out,
        "attributes #0 = {{ nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}"
    );
    let _ = writeln!(
        out,
        "attributes #1 = {{ nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" \"amdgpu-waves-per-eu\"=\"1,4\" \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}"
    );
    out.push_str(
        "attributes #2 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n\
         attributes #3 = { convergent nocallback nofree nounwind willreturn }\n\
         attributes #4 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n\
         attributes #5 = { alwaysinline nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n\
         attributes #6 = { alwaysinline nofree nosync nounwind willreturn }\n\
         attributes #7 = { alwaysinline convergent nocallback nofree nosync nounwind willreturn memory(none) }\n\
         !0 = !{}\n\
         !1 = distinct !{!1, !2}\n\
         !2 = !{!\"llvm.loop.unroll.disable\"}\n",
    );
    out
}

fn emit_bwd_helpers(out: &mut String, log2_e: &str) {
    let twenty = llvm_f32_hex(0x41A0_0000);
    let neg_one = llvm_f32_hex(0xBF80_0000);
    let two = llvm_f32_hex(0x4000_0000);

    let _ = write!(
        out,
        "define internal float @__amda_bf16_to_f32(i16 %h) #5 {{\n\
         entry:\n\
         \x20 %z = zext i16 %h to i32\n\
         \x20 %s = shl i32 %z, 16\n\
         \x20 %f = bitcast i32 %s to float\n\
         \x20 ret float %f\n\
         }}\n\n\
         define internal i16 @__amda_f32_to_bf16(float %v) #5 {{\n\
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
         }}\n\n\
         define internal float @__amda_u16_to_f32(i16 %raw, i1 %is_f16) #5 {{\n\
         entry:\n\
         \x20 %hf = bitcast i16 %raw to half\n\
         \x20 %ff16 = fpext half %hf to float\n\
         \x20 %fbf16 = call float @__amda_bf16_to_f32(i16 %raw)\n\
         \x20 %res = select i1 %is_f16, float %ff16, float %fbf16\n\
         \x20 ret float %res\n\
         }}\n\n\
         define internal i16 @__amda_f32_to_u16(float %v, i1 %is_f16) #5 {{\n\
         entry:\n\
         \x20 %hf = fptrunc float %v to half\n\
         \x20 %rf16 = bitcast half %hf to i16\n\
         \x20 %rbf16 = call i16 @__amda_f32_to_bf16(float %v)\n\
         \x20 %res = select i1 %is_f16, i16 %rf16, i16 %rbf16\n\
         \x20 ret i16 %res\n\
         }}\n\n\
         define internal float @__amda_tanh_f32(float %x) #5 {{\n\
         entry:\n\
         \x20 %abs_x = call float @llvm.fabs.f32(float %x)\n\
         \x20 %sat = fcmp oge float %abs_x, {twenty}\n\
         \x20 %is_neg = fcmp olt float %x, 0.0\n\
         \x20 %sat_val = select i1 %is_neg, float {neg_one}, float 1.0\n\
         \x20 %two = fmul float %x, {two}\n\
         \x20 %k = fmul float %two, {log2_e}\n\
         \x20 %e = call float @llvm.exp2.f32(float %k)\n\
         \x20 %num = fsub float %e, 1.0\n\
         \x20 %den = fadd float %e, 1.0\n\
         \x20 %raw = fdiv float %num, %den\n\
         \x20 %r = select i1 %sat, float %sat_val, float %raw\n\
         \x20 ret float %r\n\
         }}\n\n\
         define internal float @__amda_bperm_sum32(float %v, i32 %a16, i32 %a8, i32 %a4, i32 %a2, i32 %a1) #7 {{\n\
         entry:\n\
         \x20 %i0 = bitcast float %v to i32\n\
         \x20 %p16 = call i32 @llvm.amdgcn.ds.bpermute(i32 %a16, i32 %i0)\n\
         \x20 %f16 = bitcast i32 %p16 to float\n\
         \x20 %s16 = fadd float %v, %f16\n\
         \x20 %i16 = bitcast float %s16 to i32\n\
         \x20 %p8 = call i32 @llvm.amdgcn.ds.bpermute(i32 %a8, i32 %i16)\n\
         \x20 %f8 = bitcast i32 %p8 to float\n\
         \x20 %s8 = fadd float %s16, %f8\n\
         \x20 %i8 = bitcast float %s8 to i32\n\
         \x20 %p4 = call i32 @llvm.amdgcn.ds.bpermute(i32 %a4, i32 %i8)\n\
         \x20 %f4 = bitcast i32 %p4 to float\n\
         \x20 %s4 = fadd float %s8, %f4\n\
         \x20 %i4 = bitcast float %s4 to i32\n\
         \x20 %p2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %a2, i32 %i4)\n\
         \x20 %f2 = bitcast i32 %p2 to float\n\
         \x20 %s2 = fadd float %s4, %f2\n\
         \x20 %i2 = bitcast float %s2 to i32\n\
         \x20 %p1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %a1, i32 %i2)\n\
         \x20 %f1 = bitcast i32 %p1 to float\n\
         \x20 %s1 = fadd float %s2, %f1\n\
         \x20 ret float %s1\n\
         }}\n\n"
    );

    // Vectorized `<8 x half>` / `<8 x i16>` global load helper with scalar tail fallback.
    out.push_str(
        "define internal <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %base, i64 %row_base, i32 %d_base, i32 %head_dim, i1 %row_valid, i1 %is_f16) #6 {\n\
         entry:\n\
         \x20 %d_in = icmp ult i32 %d_base, %head_dim\n\
         \x20 %go = and i1 %row_valid, %d_in\n\
         \x20 br i1 %go, label %active, label %ret_zero\n\n\
         ret_zero:\n\
         \x20 ret <8 x float> zeroinitializer\n\n\
         active:\n\
         \x20 %db64 = zext i32 %d_base to i64\n\
         \x20 %eoff = add i64 %row_base, %db64\n\
         \x20 %ptr = getelementptr inbounds i16, ptr addrspace(1) %base, i64 %eoff\n\
         \x20 %dend = add nuw i32 %d_base, 8\n\
         \x20 %full8 = icmp ule i32 %dend, %head_dim\n\
         \x20 %addr = ptrtoint ptr addrspace(1) %ptr to i64\n\
         \x20 %mis = and i64 %addr, 15\n\
         \x20 %al16 = icmp eq i64 %mis, 0\n\
         \x20 %can_vec = and i1 %full8, %al16\n\
         \x20 br i1 %can_vec, label %vec8, label %tail0\n\n\
         vec8:\n\
         \x20 br i1 %is_f16, label %vec8_f16, label %vec8_bf16\n\n\
         vec8_f16:\n\
         \x20 %vh = load <8 x half>, ptr addrspace(1) %ptr, align 16\n\
         \x20 %vfh = fpext <8 x half> %vh to <8 x float>\n\
         \x20 ret <8 x float> %vfh\n\n\
         vec8_bf16:\n\
         \x20 %vi = load <8 x i16>, ptr addrspace(1) %ptr, align 16\n\
         \x20 %vz = zext <8 x i16> %vi to <8 x i32>\n\
         \x20 %vs = shl <8 x i32> %vz, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %vfb = bitcast <8 x i32> %vs to <8 x float>\n\
         \x20 ret <8 x float> %vfb\n\n",
    );
    for s in 0..8u32 {
        let prev_vec = if s == 0 {
            "zeroinitializer".to_owned()
        } else {
            format!("%vt_{}", s - 1)
        };
        let next_lbl = if s == 7 {
            "tail_done".to_owned()
        } else {
            format!("tail{}", s + 1)
        };
        let _ = write!(
            out,
            "tail{s}:\n\
             \x20 %ds_{s} = add nuw i32 %d_base, {s}\n\
             \x20 %ok_{s} = icmp ult i32 %ds_{s}, %head_dim\n\
             \x20 br i1 %ok_{s}, label %ld_{s}, label % join_{s}\n\n\
             ld_{s}:\n\
             \x20 %p_{s} = getelementptr inbounds i16, ptr addrspace(1) %ptr, i64 {s}\n\
             \x20 %r_{s} = load i16, ptr addrspace(1) %p_{s}, align 2\n\
             \x20 %f_{s} = call float @__amda_u16_to_f32(i16 %r_{s}, i1 %is_f16)\n\
             \x20 br label %join_{s}\n\n\
             join_{s}:\n\
             \x20 %v_{s} = phi float [ %f_{s}, %ld_{s} ], [ 0.0, %tail{s} ]\n\
             \x20 %vt_{s} = insertelement <8 x float> {prev_vec}, float %v_{s}, i32 {s}\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }
    // Fix stray space in `% join_{s}`? Let's make sure there is no space!
    let fixed = out.replace("label % join_", "label %join_");
    out.clear();
    out.push_str(&fixed);
    out.push_str(
        "tail_done:\n\
         \x20 ret <8 x float> %vt_7\n\
         }\n\n",
    );

    // Vectorized `<8 x half>` / `<8 x i16>` global store helper with scalar tail fallback.
    out.push_str(
        "define internal void @__amda_store_vec8_or_tail(ptr addrspace(1) %base, i64 %row_base, i32 %d_base, i32 %head_dim, <8 x float> %vals, i1 %is_f16) #6 {\n\
         entry:\n\
         \x20 %d_in = icmp ult i32 %d_base, %head_dim\n\
         \x20 br i1 %d_in, label %active, label %done\n\n\
         active:\n\
         \x20 %db64 = zext i32 %d_base to i64\n\
         \x20 %eoff = add i64 %row_base, %db64\n\
         \x20 %ptr = getelementptr inbounds i16, ptr addrspace(1) %base, i64 %eoff\n\
         \x20 %dend = add nuw i32 %d_base, 8\n\
         \x20 %full8 = icmp ule i32 %dend, %head_dim\n\
         \x20 %addr = ptrtoint ptr addrspace(1) %ptr to i64\n\
         \x20 %mis = and i64 %addr, 15\n\
         \x20 %al16 = icmp eq i64 %mis, 0\n\
         \x20 %can_vec = and i1 %full8, %al16\n\
         \x20 br i1 %can_vec, label %vec8, label %st_tail0\n\n\
         vec8:\n\
         \x20 br i1 %is_f16, label %vec8_f16, label %vec8_bf16\n\n\
         vec8_f16:\n\
         \x20 %vh = fptrunc <8 x float> %vals to <8 x half>\n\
         \x20 store <8 x half> %vh, ptr addrspace(1) %ptr, align 16\n\
         \x20 ret void\n\n\
         vec8_bf16:\n",
    );
    for s in 0..8u32 {
        let prev = if s == 0 {
            "undef".to_owned()
        } else {
            format!("%vb_{}", s - 1)
        };
        let _ = write!(
            out,
            "  %ef_{s} = extractelement <8 x float> %vals, i32 {s}\n\
             \x20 %eb_{s} = call i16 @__amda_f32_to_bf16(float %ef_{s})\n\
             \x20 %vb_{s} = insertelement <8 x i16> {prev}, i16 %eb_{s}, i32 {s}\n"
        );
    }
    out.push_str(
        "  store <8 x i16> %vb_7, ptr addrspace(1) %ptr, align 16\n\
         \x20 ret void\n\n",
    );
    for s in 0..8u32 {
        let next_lbl = if s == 7 {
            "done".to_owned()
        } else {
            format!("st_tail{}", s + 1)
        };
        let _ = write!(
            out,
            "st_tail{s}:\n\
             \x20 %sds_{s} = add nuw i32 %d_base, {s}\n\
             \x20 %sok_{s} = icmp ult i32 %sds_{s}, %head_dim\n\
             \x20 br i1 %sok_{s}, label %do_st_{s}, label %{next_lbl}\n\n\
             do_st_{s}:\n\
             \x20 %sv_{s} = extractelement <8 x float> %vals, i32 {s}\n\
             \x20 %su_{s} = call i16 @__amda_f32_to_u16(float %sv_{s}, i1 %is_f16)\n\
             \x20 %sp_{s} = getelementptr inbounds i16, ptr addrspace(1) %ptr, i64 {s}\n\
             \x20 store i16 %su_{s}, ptr addrspace(1) %sp_{s}, align 2\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }
    out.push_str(
        "done:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

fn emit_bwd_prep_kernel(out: &mut String, wave_mask: u32) {
    let _ = write!(
        out,
        "define amdgpu_kernel void @{FA2_BWD_PREP_KERNEL_NAME}(\n\
         \x20 ptr addrspace(1) %dout_ptr,\n\
         \x20 ptr addrspace(1) %out_ptr,\n\
         \x20 ptr addrspace(1) %d_ptr,\n\
         \x20 ptr addrspace(1) %dq_accum_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_q_ptr,\n\
         \x20 i64 %do_s0, i64 %do_s1, i64 %do_s2,\n\
         \x20 i64 %o_s0, i64 %o_s1, i64 %o_s2,\n\
         \x20 i32 %batch_offset, i32 %total_q, i32 %seqlen_q_const,\n\
         \x20 i32 %num_heads_q, i32 %head_dim, i32 %dtype) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wgx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wgz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wgz, %batch_offset\n\
         \x20 %sub = lshr i32 %tid, 5\n\
         \x20 %dlane = and i32 %tid, 31\n\
         \x20 %dbase = shl nuw i32 %dlane, 3\n\
         \x20 %sq_base = shl i32 %wgx, 3\n\
         \x20 %sq = add i32 %sq_base, %sub\n\
         \x20 %is_f16 = icmp eq i32 %dtype, 0\n\
         \x20 %wlane = and i32 %tid, {wave_mask}\n\
         \x20 %wl16 = xor i32 %wlane, 16\n\
         \x20 %a16 = shl nuw i32 %wl16, 2\n\
         \x20 %wl8 = xor i32 %wlane, 8\n\
         \x20 %a8 = shl nuw i32 %wl8, 2\n\
         \x20 %wl4 = xor i32 %wlane, 4\n\
         \x20 %a4 = shl nuw i32 %wl4, 2\n\
         \x20 %wl2 = xor i32 %wlane, 2\n\
         \x20 %a2 = shl nuw i32 %wl2, 2\n\
         \x20 %wl1 = xor i32 %wlane, 1\n\
         \x20 %a1 = shl nuw i32 %wl1, 2\n\
         \x20 %cuq_i = ptrtoint ptr addrspace(1) %cu_seqlens_q_ptr to i64\n\
         \x20 %is_varlen = icmp ne i64 %cuq_i, 0\n\
         \x20 br i1 %is_varlen, label %varlen_q, label %bshd_q\n\n\
         varlen_q:\n\
         \x20 %b64_v = zext i32 %b to i64\n\
         \x20 %cuq_p0 = getelementptr inbounds i32, ptr addrspace(1) %cu_seqlens_q_ptr, i64 %b64_v\n\
         \x20 %q_start = load i32, ptr addrspace(1) %cuq_p0, align 4\n\
         \x20 %cuq_p1 = getelementptr inbounds i32, ptr addrspace(1) %cuq_p0, i64 1\n\
         \x20 %q_end = load i32, ptr addrspace(1) %cuq_p1, align 4\n\
         \x20 %sq_len_v = sub i32 %q_end, %q_start\n\
         \x20 %rv_v = icmp ult i32 %sq, %sq_len_v\n\
         \x20 %qg_v32 = add i32 %q_start, %sq\n\
         \x20 %qg_v = zext i32 %qg_v32 to i64\n\
         \x20 %hq64_v = zext i32 %hq to i64\n\
         \x20 %nhq64_v = zext i32 %num_heads_q to i64\n\
         \x20 %hd64_v = zext i32 %head_dim to i64\n\
         \x20 %tq64_v = zext i32 %total_q to i64\n\
         \x20 %do_rb_v1 = mul i64 %qg_v, %do_s1\n\
         \x20 %do_rb_v2 = mul i64 %hq64_v, %do_s2\n\
         \x20 %do_rb_v = add i64 %do_rb_v1, %do_rb_v2\n\
         \x20 %o_rb_v1 = mul i64 %qg_v, %o_s1\n\
         \x20 %o_rb_v2 = mul i64 %hq64_v, %o_s2\n\
         \x20 %o_rb_v = add i64 %o_rb_v1, %o_rb_v2\n\
         \x20 %d_idx_v1 = mul i64 %hq64_v, %tq64_v\n\
         \x20 %d_idx_v = add i64 %d_idx_v1, %qg_v\n\
         \x20 %dqa_v1 = mul i64 %qg_v, %nhq64_v\n\
         \x20 %dqa_v2 = add i64 %dqa_v1, %hq64_v\n\
         \x20 %dqa_v = mul i64 %dqa_v2, %hd64_v\n\
         \x20 br label %row_resolved\n\n\
         bshd_q:\n\
         \x20 %rv_b = icmp ult i32 %sq, %seqlen_q_const\n\
         \x20 %b64_b = zext i32 %b to i64\n\
         \x20 %sq64_b = zext i32 %sq to i64\n\
         \x20 %hq64_b = zext i32 %hq to i64\n\
         \x20 %sqc64_b = zext i32 %seqlen_q_const to i64\n\
         \x20 %nhq64_b = zext i32 %num_heads_q to i64\n\
         \x20 %hd64_b = zext i32 %head_dim to i64\n\
         \x20 %do_b0 = mul i64 %b64_b, %do_s0\n\
         \x20 %do_b1 = mul i64 %sq64_b, %do_s1\n\
         \x20 %do_b2 = mul i64 %hq64_b, %do_s2\n\
         \x20 %do_b01 = add i64 %do_b0, %do_b1\n\
         \x20 %do_rb_b = add i64 %do_b01, %do_b2\n\
         \x20 %o_b0 = mul i64 %b64_b, %o_s0\n\
         \x20 %o_b1 = mul i64 %sq64_b, %o_s1\n\
         \x20 %o_b2 = mul i64 %hq64_b, %o_s2\n\
         \x20 %o_b01 = add i64 %o_b0, %o_b1\n\
         \x20 %o_rb_b = add i64 %o_b01, %o_b2\n\
         \x20 %d_b0 = mul i64 %b64_b, %nhq64_b\n\
         \x20 %d_b1 = add i64 %d_b0, %hq64_b\n\
         \x20 %d_b2 = mul i64 %d_b1, %sqc64_b\n\
         \x20 %d_idx_b = add i64 %d_b2, %sq64_b\n\
         \x20 %dqa_b0 = mul i64 %b64_b, %sqc64_b\n\
         \x20 %dqa_b1 = add i64 %dqa_b0, %sq64_b\n\
         \x20 %dqa_b2 = mul i64 %dqa_b1, %nhq64_b\n\
         \x20 %dqa_b3 = add i64 %dqa_b2, %hq64_b\n\
         \x20 %dqa_b = mul i64 %dqa_b3, %hd64_b\n\
         \x20 br label %row_resolved\n\n\
         row_resolved:\n\
         \x20 %row_valid = phi i1 [ %rv_v, %varlen_q ], [ %rv_b, %bshd_q ]\n\
         \x20 %do_rb = phi i64 [ %do_rb_v, %varlen_q ], [ %do_rb_b, %bshd_q ]\n\
         \x20 %o_rb = phi i64 [ %o_rb_v, %varlen_q ], [ %o_rb_b, %bshd_q ]\n\
         \x20 %d_idx = phi i64 [ %d_idx_v, %varlen_q ], [ %d_idx_b, %bshd_q ]\n\
         \x20 %dqa_rb = phi i64 [ %dqa_v, %varlen_q ], [ %dqa_b, %bshd_q ]\n\
         \x20 %v_do = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %dout_ptr, i64 %do_rb, i32 %dbase, i32 %head_dim, i1 %row_valid, i1 %is_f16)\n\
         \x20 %v_o = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %out_ptr, i64 %o_rb, i32 %dbase, i32 %head_dim, i1 %row_valid, i1 %is_f16)\n"
    );

    for s in 0..8u32 {
        let acc_prev = if s == 0 {
            "0.0".to_owned()
        } else {
            format!("%acc_{}", s - 1)
        };
        let _ = write!(
            out,
            "  %do_{s} = extractelement <8 x float> %v_do, i32 {s}\n\
             \x20 %oo_{s} = extractelement <8 x float> %v_o, i32 {s}\n\
             \x20 %acc_{s} = call float @llvm.fma.f32(float %do_{s}, float %oo_{s}, float {acc_prev})\n"
        );
    }

    // Convergent 32-lane butterfly reduction across all wavefront lanes before conditionally storing D and zeroing dq_accum.
    out.push_str(
        "  %row_sum = call float @__amda_bperm_sum32(float %acc_7, i32 %a16, i32 %a8, i32 %a4, i32 %a2, i32 %a1)\n\
         \x20 br i1 %row_valid, label %write_out, label %exit\n\n\
         write_out:\n\
         \x20 %is_l0 = icmp eq i32 %dlane, 0\n\
         \x20 br i1 %is_l0, label %st_d, label %zero_dqa\n\n\
         st_d:\n\
         \x20 %dp = getelementptr inbounds float, ptr addrspace(1) %d_ptr, i64 %d_idx\n\
         \x20 store float %row_sum, ptr addrspace(1) %dp, align 4\n\
         \x20 br label %zero_dqa\n\n\
         zero_dqa:\n",
    );

    for s in 0..8u32 {
        let next_lbl = if s == 7 {
            "exit".to_owned()
        } else {
            format!("zd_{}", s + 1)
        };
        if s > 0 {
            let _ = writeln!(out, "zd_{s}:");
        }
        let _ = write!(
            out,
            "  %zds_{s} = add nuw i32 %dbase, {s}\n\
             \x20 %zok_{s} = icmp ult i32 %zds_{s}, %head_dim\n\
             \x20 br i1 %zok_{s}, label %do_zd_{s}, label %{next_lbl}\n\n\
             do_zd_{s}:\n\
             \x20 %zd64_{s} = zext i32 %zds_{s} to i64\n\
             \x20 %zoff_{s} = add i64 %dqa_rb, %zd64_{s}\n\
             \x20 %zp_{s} = getelementptr inbounds float, ptr addrspace(1) %dq_accum_ptr, i64 %zoff_{s}\n\
             \x20 store float 0.0, ptr addrspace(1) %zp_{s}, align 4\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }
    out.push_str(
        "exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

fn emit_bwd_main_kernel(out: &mut String, wave_mask: u32, log2_e: &str) {
    let neg_128 = llvm_f32_hex(0xC300_0000);
    let name = FA2_BWD_MAIN_KERNEL_NAME;
    let barrier = "  fence syncscope(\"workgroup\") release\n\
                   \x20 call void @llvm.amdgcn.s.barrier()\n\
                   \x20 fence syncscope(\"workgroup\") acquire\n";

    let _ = write!(
        out,
        "@{name}.lds_k = internal addrspace(3) global [2048 x float] undef, align 16\n\
         @{name}.lds_q = internal addrspace(3) global [2048 x float] undef, align 16\n\
         @{name}.lds_do = internal addrspace(3) global [2048 x float] undef, align 16\n\
         @{name}.lds_ds = internal addrspace(3) global [64 x float] undef, align 16\n\
         @{name}.lds_lse = internal addrspace(3) global [8 x float] undef, align 16\n\
         @{name}.lds_d = internal addrspace(3) global [8 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) %dout_ptr,\n\
         \x20 ptr addrspace(1) %q_ptr,\n\
         \x20 ptr addrspace(1) %k_ptr,\n\
         \x20 ptr addrspace(1) %v_ptr,\n\
         \x20 ptr addrspace(1) %lse_ptr,\n\
         \x20 ptr addrspace(1) %d_ptr,\n\
         \x20 ptr addrspace(1) %dq_accum_ptr,\n\
         \x20 ptr addrspace(1) %dk_ptr,\n\
         \x20 ptr addrspace(1) %dv_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_q_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_k_ptr,\n\
         \x20 i64 %do_s0, i64 %do_s1, i64 %do_s2,\n\
         \x20 i64 %q_s0, i64 %q_s1, i64 %q_s2,\n\
         \x20 i64 %k_s0, i64 %k_s1, i64 %k_s2,\n\
         \x20 i64 %v_s0, i64 %v_s1, i64 %v_s2,\n\
         \x20 i64 %dk_s0, i64 %dk_s1, i64 %dk_s2,\n\
         \x20 i64 %dv_s0, i64 %dv_s1, i64 %dv_s2,\n\
         \x20 i32 %batch_offset, i32 %total_q, i32 %seqlen_q_const, i32 %seqlen_k_const,\n\
         \x20 i32 %num_heads_q, i32 %num_heads_kv, i32 %head_dim,\n\
         \x20 float %softmax_scale, i32 %is_causal, i32 %window_left, i32 %window_right,\n\
         \x20 float %softcap, i32 %dtype) #1 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wgx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hkv = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wgz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wgz, %batch_offset\n\
         \x20 %sub = lshr i32 %tid, 5\n\
         \x20 %dlane = and i32 %tid, 31\n\
         \x20 %dbase = shl nuw i32 %dlane, 3\n\
         \x20 %k_tile_start = shl i32 %wgx, 3\n\
         \x20 %k_col = add i32 %k_tile_start, %sub\n\
         \x20 %is_f16 = icmp eq i32 %dtype, 0\n\
         \x20 %b64 = zext i32 %b to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %cuq_i = ptrtoint ptr addrspace(1) %cu_seqlens_q_ptr to i64\n\
         \x20 %is_vq = icmp ne i64 %cuq_i, 0\n\
         \x20 br i1 %is_vq, label %ld_cuq, label %const_q\n\n\
         ld_cuq:\n\
         \x20 %cuq_p0 = getelementptr inbounds i32, ptr addrspace(1) %cu_seqlens_q_ptr, i64 %b64\n\
         \x20 %qs_v = load i32, ptr addrspace(1) %cuq_p0, align 4\n\
         \x20 %cuq_p1 = getelementptr inbounds i32, ptr addrspace(1) %cuq_p0, i64 1\n\
         \x20 %qe_v = load i32, ptr addrspace(1) %cuq_p1, align 4\n\
         \x20 %sql_v = sub i32 %qe_v, %qs_v\n\
         \x20 br label %q_bounds\n\n\
         const_q:\n\
         \x20 br label %q_bounds\n\n\
         q_bounds:\n\
         \x20 %q_start = phi i32 [ %qs_v, %ld_cuq ], [ 0, %const_q ]\n\
         \x20 %seqlen_q_b = phi i32 [ %sql_v, %ld_cuq ], [ %seqlen_q_const, %const_q ]\n\
         \x20 %cuk_i = ptrtoint ptr addrspace(1) %cu_seqlens_k_ptr to i64\n\
         \x20 %is_vk = icmp ne i64 %cuk_i, 0\n\
         \x20 br i1 %is_vk, label %ld_cuk, label %const_k\n\n\
         ld_cuk:\n\
         \x20 %cuk_p0 = getelementptr inbounds i32, ptr addrspace(1) %cu_seqlens_k_ptr, i64 %b64\n\
         \x20 %ks_v = load i32, ptr addrspace(1) %cuk_p0, align 4\n\
         \x20 %cuk_p1 = getelementptr inbounds i32, ptr addrspace(1) %cuk_p0, i64 1\n\
         \x20 %ke_v = load i32, ptr addrspace(1) %cuk_p1, align 4\n\
         \x20 %skl_v = sub i32 %ke_v, %ks_v\n\
         \x20 br label %k_bounds\n\n\
         const_k:\n\
         \x20 br label %k_bounds\n\n\
         k_bounds:\n\
         \x20 %k_start = phi i32 [ %ks_v, %ld_cuk ], [ 0, %const_k ]\n\
         \x20 %seqlen_k_b = phi i32 [ %skl_v, %ld_cuk ], [ %seqlen_k_const, %const_k ]\n\
         \x20 %tile_oob = icmp uge i32 %k_tile_start, %seqlen_k_b\n\
         \x20 br i1 %tile_oob, label %exit, label %load_kv\n\n\
         load_kv:\n\
         \x20 %wlane = and i32 %tid, {wave_mask}\n\
         \x20 %wl16 = xor i32 %wlane, 16\n\
         \x20 %a16 = shl nuw i32 %wl16, 2\n\
         \x20 %wl8 = xor i32 %wlane, 8\n\
         \x20 %a8 = shl nuw i32 %wl8, 2\n\
         \x20 %wl4 = xor i32 %wlane, 4\n\
         \x20 %a4 = shl nuw i32 %wl4, 2\n\
         \x20 %wl2 = xor i32 %wlane, 2\n\
         \x20 %a2 = shl nuw i32 %wl2, 2\n\
         \x20 %wl1 = xor i32 %wlane, 1\n\
         \x20 %a1 = shl nuw i32 %wl1, 2\n\
         \x20 %k_valid = icmp ult i32 %k_col, %seqlen_k_b\n\
         \x20 %kg32 = add i32 %k_start, %k_col\n\
         \x20 %kg64 = zext i32 %kg32 to i64\n\
         \x20 %kc64 = zext i32 %k_col to i64\n\
         \x20 %k_v1 = mul i64 %kg64, %k_s1\n\
         \x20 %k_h = mul i64 %hkv64, %k_s2\n\
         \x20 %k_rb_vk = add i64 %k_v1, %k_h\n\
         \x20 %k_b0 = mul i64 %b64, %k_s0\n\
         \x20 %k_b1 = mul i64 %kc64, %k_s1\n\
         \x20 %k_b01 = add i64 %k_b0, %k_b1\n\
         \x20 %k_rb_4d = add i64 %k_b01, %k_h\n\
         \x20 %k_rb = select i1 %is_vk, i64 %k_rb_vk, i64 %k_rb_4d\n\
         \x20 %v_v1 = mul i64 %kg64, %v_s1\n\
         \x20 %v_h = mul i64 %hkv64, %v_s2\n\
         \x20 %v_rb_vk = add i64 %v_v1, %v_h\n\
         \x20 %v_b0 = mul i64 %b64, %v_s0\n\
         \x20 %v_b1 = mul i64 %kc64, %v_s1\n\
         \x20 %v_b01 = add i64 %v_b0, %v_b1\n\
         \x20 %v_rb_4d = add i64 %v_b01, %v_h\n\
         \x20 %v_rb = select i1 %is_vk, i64 %v_rb_vk, i64 %v_rb_4d\n\
         \x20 %vk_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %k_ptr, i64 %k_rb, i32 %dbase, i32 %head_dim, i1 %k_valid, i1 %is_f16)\n\
         \x20 %vv_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %v_ptr, i64 %v_rb, i32 %dbase, i32 %head_dim, i1 %k_valid, i1 %is_f16)\n\
         \x20 %sub256 = shl nuw i32 %sub, 8\n"
    );

    // Extract k_0..k_7, v_0..v_7 and stage lds_k[sub * 256 + s * 32 + dlane] (bank-conflict-free).
    for s in 0..8u32 {
        let s32 = s * 32;
        let _ = write!(
            out,
            "  %k_{s} = extractelement <8 x float> %vk_vec, i32 {s}\n\
             \x20 %v_{s} = extractelement <8 x float> %vv_vec, i32 {s}\n\
             \x20 %lk_o1_{s} = add nuw i32 %sub256, {s32}\n\
             \x20 %lk_idx_{s} = add nuw i32 %lk_o1_{s}, %dlane\n\
             \x20 %lk_p_{s} = getelementptr inbounds [2048 x float], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %lk_idx_{s}\n\
             \x20 store float %k_{s}, ptr addrspace(3) %lk_p_{s}, align 4\n"
        );
    }
    out.push_str(barrier);

    // Compute uniform query range [q_min, q_max] for this KV tile [j_min, j_max].
    let _ = write!(
        out,
        "  %sq_zero = icmp eq i32 %seqlen_q_b, 0\n\
         \x20 br i1 %sq_zero, label %store_dk_dv_zero, label %calc_q_window\n\n\
         calc_q_window:\n\
         \x20 %kt_end_cand = add i32 %k_tile_start, 8\n\
         \x20 %kt_end = call i32 @llvm.umin.i32(i32 %kt_end_cand, i32 %seqlen_k_b)\n\
         \x20 %j_max = sub i32 %kt_end, 1\n\
         \x20 %delta_sk_sq = sub i32 %seqlen_k_b, %seqlen_q_b\n\
         \x20 %caus_nz = icmp ne i32 %is_causal, 0\n\
         \x20 %eff_wr = select i1 %caus_nz, i32 0, i32 %window_right\n\
         \x20 %wr_ge0 = icmp sge i32 %eff_wr, 0\n\
         \x20 %qm_t1 = sub i32 %k_tile_start, %delta_sk_sq\n\
         \x20 %qm_t2 = sub i32 %qm_t1, %eff_wr\n\
         \x20 %qm_clamped = call i32 @llvm.smax.i32(i32 %qm_t2, i32 0)\n\
         \x20 %q_min = select i1 %wr_ge0, i32 %qm_clamped, i32 0\n\
         \x20 %sq_m1 = sub i32 %seqlen_q_b, 1\n\
         \x20 %wl_ge0 = icmp sge i32 %window_left, 0\n\
         \x20 %qx_t1 = sub i32 %j_max, %delta_sk_sq\n\
         \x20 %qx_t2 = add i32 %qx_t1, %window_left\n\
         \x20 %qx_clamped = call i32 @llvm.smin.i32(i32 %qx_t2, i32 %sq_m1)\n\
         \x20 %q_max = select i1 %wl_ge0, i32 %qx_clamped, i32 %sq_m1\n\
         \x20 %sk_m1 = sub i32 %seqlen_k_b, 1\n\
         \x20 %has_scap = fcmp ogt float %softcap, 0.0\n\
         \x20 %gqa_ratio = udiv i32 %num_heads_q, %num_heads_kv\n\
         \x20 %hq_start = mul i32 %hkv, %gqa_ratio\n\
         \x20 %hq_end = add i32 %hq_start, %gqa_ratio\n\
         \x20 %q_nonempty = icmp sle i32 %q_min, %q_max\n\
         \x20 br i1 %q_nonempty, label %hq_loop, label %store_dk_dv_zero\n\n\
         hq_loop:\n\
         \x20 %hq = phi i32 [ %hq_start, %calc_q_window ], [ %hq_next, %hq_latch ]\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dk_h_{s} = phi float [ 0.0, %calc_q_window ], [ %dk_ql_{s}, %hq_latch ]\n\
             \x20 %dv_h_{s} = phi float [ 0.0, %calc_q_window ], [ %dv_ql_{s}, %hq_latch ]"
        );
    }
    let _ = write!(
        out,
        "  %hq64 = zext i32 %hq to i64\n\
         \x20 %nhq64 = zext i32 %num_heads_q to i64\n\
         \x20 %hd64 = zext i32 %head_dim to i64\n\
         \x20 %tq64 = zext i32 %total_q to i64\n\
         \x20 %sqc64 = zext i32 %seqlen_q_const to i64\n\
         \x20 br label %qt_loop\n\n\
         qt_loop:\n\
         \x20 %q_tile_base = phi i32 [ %q_min, %hq_loop ], [ %qt_next, %qt_latch ]\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dk_qt_{s} = phi float [ %dk_h_{s}, %hq_loop ], [ %dk_rdone_{s}, %qt_latch ]\n\
             \x20 %dv_qt_{s} = phi float [ %dv_h_{s}, %hq_loop ], [ %dv_rdone_{s}, %qt_latch ]"
        );
    }

    // Step 4a: Cooperative load of Br = 8 query rows (`q_row = q_tile_base + sub`) into LDS.
    let _ = write!(
        out,
        "  %q_row_ld = add i32 %q_tile_base, %sub\n\
         \x20 %q_ld_ok = icmp sle i32 %q_row_ld, %q_max\n\
         \x20 %qg_ld32 = add i32 %q_start, %q_row_ld\n\
         \x20 %qg_ld64 = zext i32 %qg_ld32 to i64\n\
         \x20 %qr_ld64 = zext i32 %q_row_ld to i64\n\
         \x20 %q_v1 = mul i64 %qg_ld64, %q_s1\n\
         \x20 %q_vh = mul i64 %hq64, %q_s2\n\
         \x20 %q_rb_vq = add i64 %q_v1, %q_vh\n\
         \x20 %q_b0 = mul i64 %b64, %q_s0\n\
         \x20 %q_b1 = mul i64 %qr_ld64, %q_s1\n\
         \x20 %q_b01 = add i64 %q_b0, %q_b1\n\
         \x20 %q_rb_4d = add i64 %q_b01, %q_vh\n\
         \x20 %q_rb = select i1 %is_vq, i64 %q_rb_vq, i64 %q_rb_4d\n\
         \x20 %do_v1 = mul i64 %qg_ld64, %do_s1\n\
         \x20 %do_vh = mul i64 %hq64, %do_s2\n\
         \x20 %do_rb_vq = add i64 %do_v1, %do_vh\n\
         \x20 %do_b0 = mul i64 %b64, %do_s0\n\
         \x20 %do_b1 = mul i64 %qr_ld64, %do_s1\n\
         \x20 %do_b01 = add i64 %do_b0, %do_b1\n\
         \x20 %do_rb_4d = add i64 %do_b01, %do_vh\n\
         \x20 %do_rb = select i1 %is_vq, i64 %do_rb_vq, i64 %do_rb_4d\n\
         \x20 %lse_v1 = mul i64 %hq64, %tq64\n\
         \x20 %lse_idx_vq = add i64 %lse_v1, %qg_ld64\n\
         \x20 %lse_b0 = mul i64 %b64, %nhq64\n\
         \x20 %lse_b1 = add i64 %lse_b0, %hq64\n\
         \x20 %lse_b2 = mul i64 %lse_b1, %sqc64\n\
         \x20 %lse_idx_4d = add i64 %lse_b2, %qr_ld64\n\
         \x20 %lse_idx = select i1 %is_vq, i64 %lse_idx_vq, i64 %lse_idx_4d\n\
         \x20 %vq_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %q_ptr, i64 %q_rb, i32 %dbase, i32 %head_dim, i1 %q_ld_ok, i1 %is_f16)\n\
         \x20 %vdo_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %dout_ptr, i64 %do_rb, i32 %dbase, i32 %head_dim, i1 %q_ld_ok, i1 %is_f16)\n"
    );

    for s in 0..8u32 {
        let s32 = s * 32;
        let _ = write!(
            out,
            "  %qf_{s} = extractelement <8 x float> %vq_vec, i32 {s}\n\
             \x20 %dof_{s} = extractelement <8 x float> %vdo_vec, i32 {s}\n\
             \x20 %lq_o1_{s} = add nuw i32 %sub256, {s32}\n\
             \x20 %lq_idx_{s} = add nuw i32 %lq_o1_{s}, %dlane\n\
             \x20 %lq_p_{s} = getelementptr inbounds [2048 x float], ptr addrspace(3) @{name}.lds_q, i32 0, i32 %lq_idx_{s}\n\
             \x20 store float %qf_{s}, ptr addrspace(3) %lq_p_{s}, align 4\n\
             \x20 %ldo_p_{s} = getelementptr inbounds [2048 x float], ptr addrspace(3) @{name}.lds_do, i32 0, i32 %lq_idx_{s}\n\
             \x20 store float %dof_{s}, ptr addrspace(3) %ldo_p_{s}, align 4\n"
        );
    }

    let _ = write!(
        out,
        "  %is_l0 = icmp eq i32 %dlane, 0\n\
         \x20 br i1 %is_l0, label %chk_ld_lse, label %ld_tile_sync\n\n\
         chk_ld_lse:\n\
         \x20 br i1 %q_ld_ok, label %do_ld_lse, label %zero_ld_lse\n\n\
         do_ld_lse:\n\
         \x20 %lse_gp = getelementptr inbounds float, ptr addrspace(1) %lse_ptr, i64 %lse_idx\n\
         \x20 %lse_gv = load float, ptr addrspace(1) %lse_gp, align 4\n\
         \x20 %d_gp = getelementptr inbounds float, ptr addrspace(1) %d_ptr, i64 %lse_idx\n\
         \x20 %d_gv = load float, ptr addrspace(1) %d_gp, align 4\n\
         \x20 br label %st_lds_lse\n\n\
         zero_ld_lse:\n\
         \x20 br label %st_lds_lse\n\n\
         st_lds_lse:\n\
         \x20 %lse_sv = phi float [ %lse_gv, %do_ld_lse ], [ 0.0, %zero_ld_lse ]\n\
         \x20 %d_sv = phi float [ %d_gv, %do_ld_lse ], [ 0.0, %zero_ld_lse ]\n\
         \x20 %llse_p = getelementptr inbounds [8 x float], ptr addrspace(3) @{name}.lds_lse, i32 0, i32 %sub\n\
         \x20 store float %lse_sv, ptr addrspace(3) %llse_p, align 4\n\
         \x20 %ld_p = getelementptr inbounds [8 x float], ptr addrspace(3) @{name}.lds_d, i32 0, i32 %sub\n\
         \x20 store float %d_sv, ptr addrspace(3) %ld_p, align 4\n\
         \x20 br label %ld_tile_sync\n\n\
         ld_tile_sync:\n\
         {barrier}\
         \x20 br label %r_loop\n\n\
         r_loop:\n\
         \x20 %r = phi i32 [ 0, %ld_tile_sync ], [ %r_next, %r_latch ]\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dk_r_{s} = phi float [ %dk_qt_{s}, %ld_tile_sync ], [ %dk_rn_{s}, %r_latch ]\n\
             \x20 %dv_r_{s} = phi float [ %dv_qt_{s}, %ld_tile_sync ], [ %dv_rn_{s}, %r_latch ]"
        );
    }

    // Step 4b: For query row `r` in 0..8, read Q_r and dO_r from LDS, compute dot_qk & dot_dov.
    out.push_str("  %r256 = shl nuw i32 %r, 8\n");
    for s in 0..8u32 {
        let s32 = s * 32;
        let qk_prev = if s == 0 {
            "0.0".to_owned()
        } else {
            format!("%qk_p_{}", s - 1)
        };
        let dov_prev = if s == 0 {
            "0.0".to_owned()
        } else {
            format!("%dov_p_{}", s - 1)
        };
        let _ = write!(
            out,
            "  %ro1_{s} = add nuw i32 %r256, {s32}\n\
             \x20 %ridx_{s} = add nuw i32 %ro1_{s}, %dlane\n\
             \x20 %rq_p_{s} = getelementptr inbounds [2048 x float], ptr addrspace(3) @{name}.lds_q, i32 0, i32 %ridx_{s}\n\
             \x20 %rq_{s} = load float, ptr addrspace(3) %rq_p_{s}, align 4\n\
             \x20 %rdo_p_{s} = getelementptr inbounds [2048 x float], ptr addrspace(3) @{name}.lds_do, i32 0, i32 %ridx_{s}\n\
             \x20 %rdo_{s} = load float, ptr addrspace(3) %rdo_p_{s}, align 4\n\
             \x20 %qk_p_{s} = call float @llvm.fma.f32(float %rq_{s}, float %k_{s}, float {qk_prev})\n\
             \x20 %dov_p_{s} = call float @llvm.fma.f32(float %rdo_{s}, float %v_{s}, float {dov_prev})\n"
        );
    }

    let _ = write!(
        out,
        "  %dot_qk = call float @__amda_bperm_sum32(float %qk_p_7, i32 %a16, i32 %a8, i32 %a4, i32 %a2, i32 %a1)\n\
         \x20 %dot_dov = call float @__amda_bperm_sum32(float %dov_p_7, i32 %a16, i32 %a8, i32 %a4, i32 %a2, i32 %a1)\n\
         \x20 %i_row = add i32 %q_tile_base, %r\n\
         \x20 %i_ok = icmp sle i32 %i_row, %q_max\n\
         \x20 %center = add i32 %i_row, %delta_sk_sq\n\
         \x20 %cmin_raw = sub i32 %center, %window_left\n\
         \x20 %cmin_cl = call i32 @llvm.smax.i32(i32 %cmin_raw, i32 0)\n\
         \x20 %cmin = select i1 %wl_ge0, i32 %cmin_cl, i32 0\n\
         \x20 %cmax_raw = add i32 %center, %eff_wr\n\
         \x20 %cmax_cl = call i32 @llvm.smin.i32(i32 %cmax_raw, i32 %sk_m1)\n\
         \x20 %cmax = select i1 %wr_ge0, i32 %cmax_cl, i32 %sk_m1\n\
         \x20 %ge_cmin = icmp sge i32 %k_col, %cmin\n\
         \x20 %le_cmax = icmp sle i32 %k_col, %cmax\n\
         \x20 %in_win = and i1 %ge_cmin, %le_cmax\n\
         \x20 %ki_ok = and i1 %k_valid, %i_ok\n\
         \x20 %valid_ij = and i1 %ki_ok, %in_win\n\
         \x20 %rlse_p = getelementptr inbounds [8 x float], ptr addrspace(3) @{name}.lds_lse, i32 0, i32 %r\n\
         \x20 %lse_r = load float, ptr addrspace(3) %rlse_p, align 4\n\
         \x20 %rd_p = getelementptr inbounds [8 x float], ptr addrspace(3) @{name}.lds_d, i32 0, i32 %r\n\
         \x20 %d_r = load float, ptr addrspace(3) %rd_p, align 4\n\
         \x20 %u_ij = fmul float %dot_qk, %softmax_scale\n\
         \x20 br i1 %has_scap, label %apply_scap, label %no_scap\n\n\
         apply_scap:\n\
         \x20 %sc_arg = fdiv float %u_ij, %softcap\n\
         \x20 %t_ij = call float @__amda_tanh_f32(float %sc_arg)\n\
         \x20 %s_cap = fmul float %t_ij, %softcap\n\
         \x20 %t2 = fmul float %t_ij, %t_ij\n\
         \x20 %sech2 = fsub float 1.0, %t2\n\
         \x20 %dsc_cap = fmul float %sech2, %softmax_scale\n\
         \x20 br label %score_done\n\n\
         no_scap:\n\
         \x20 br label %score_done\n\n\
         score_done:\n\
         \x20 %s_ij = phi float [ %s_cap, %apply_scap ], [ %u_ij, %no_scap ]\n\
         \x20 %d_score = phi float [ %dsc_cap, %apply_scap ], [ %softmax_scale, %no_scap ]\n\
         \x20 %lse_safe = select i1 %valid_ij, float %lse_r, float 0.0\n\
         \x20 %d_safe = select i1 %valid_ij, float %d_r, float 0.0\n\
         \x20 %diff_raw = fsub float %s_ij, %lse_safe\n\
         \x20 %diff_safe = select i1 %valid_ij, float %diff_raw, float {neg_128}\n\
         \x20 %diff_lg2 = fmul float %diff_safe, {log2_e}\n\
         \x20 %p_exp = call float @llvm.exp2.f32(float %diff_lg2)\n\
         \x20 %p_ij = select i1 %valid_ij, float %p_exp, float 0.0\n\
         \x20 %dp_m_d = fsub float %dot_dov, %d_safe\n\
         \x20 %ds_t1 = fmul float %p_ij, %dp_m_d\n\
         \x20 %ds_raw = fmul float %ds_t1, %d_score\n\
         \x20 %ds_ij = select i1 %valid_ij, float %ds_raw, float 0.0\n"
    );

    for s in 0..8u32 {
        let _ = write!(
            out,
            "  %dv_rn_{s} = call float @llvm.fma.f32(float %p_ij, float %rdo_{s}, float %dv_r_{s})\n\
             \x20 %dk_rn_{s} = call float @llvm.fma.f32(float %ds_ij, float %rq_{s}, float %dk_r_{s})\n"
        );
    }

    let _ = write!(
        out,
        "  br i1 %is_l0, label %st_ds_lds, label %r_latch\n\n\
         st_ds_lds:\n\
         \x20 %r8 = shl nuw i32 %r, 3\n\
         \x20 %ds_idx = add nuw i32 %r8, %sub\n\
         \x20 %lds_ds_p = getelementptr inbounds [64 x float], ptr addrspace(3) @{name}.lds_ds, i32 0, i32 %ds_idx\n\
         \x20 store float %ds_ij, ptr addrspace(3) %lds_ds_p, align 4\n\
         \x20 br label %r_latch\n\n\
         r_latch:\n\
         \x20 %r_next = add nuw i32 %r, 1\n\
         \x20 %r_more = icmp ult i32 %r_next, 8\n\
         \x20 br i1 %r_more, label %r_loop, label %r_done, !llvm.loop !1\n\n\
         r_done:\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dk_rdone_{s} = phi float [ %dk_rn_{s}, %r_latch ]\n\
             \x20 %dv_rdone_{s} = phi float [ %dv_rn_{s}, %r_latch ]"
        );
    }

    // Step 4c: Barrier, then thread `(sub, dlane)` owns query row `q_row_ld = q_tile_base + sub`
    // and reduces `sum_{c=0..7} lds_ds[sub, c] * lds_k[c, s*32 + dlane]` -> 1 atomicrmw fadd per (q_row, d)!
    let _ = write!(
        out,
        "{barrier}\
         \x20 br i1 %q_ld_ok, label %dq_acc_row, label %qt_sync\n\n\
         dq_acc_row:\n\
         \x20 %sub8 = shl nuw i32 %sub, 3\n"
    );
    for c in 0..8u32 {
        let _ = write!(
            out,
            "  %dsi_{c} = add nuw i32 %sub8, {c}\n\
             \x20 %dsp_{c} = getelementptr inbounds [64 x float], ptr addrspace(3) @{name}.lds_ds, i32 0, i32 %dsi_{c}\n\
             \x20 %dsv_{c} = load float, ptr addrspace(3) %dsp_{c}, align 4\n"
        );
    }
    let _ = write!(
        out,
        "  %dqa_vq1 = mul i64 %qg_ld64, %nhq64\n\
         \x20 %dqa_vq2 = add i64 %dqa_vq1, %hq64\n\
         \x20 %dqa_rb_vq = mul i64 %dqa_vq2, %hd64\n\
         \x20 %dqa_4d0 = mul i64 %b64, %sqc64\n\
         \x20 %dqa_4d1 = add i64 %dqa_4d0, %qr_ld64\n\
         \x20 %dqa_4d2 = mul i64 %dqa_4d1, %nhq64\n\
         \x20 %dqa_4d3 = add i64 %dqa_4d2, %hq64\n\
         \x20 %dqa_rb_4d = mul i64 %dqa_4d3, %hd64\n\
         \x20 %dqa_rb = select i1 %is_vq, i64 %dqa_rb_vq, i64 %dqa_rb_4d\n\
         \x20 br label %dq_s0\n\n"
    );

    for s in 0..8u32 {
        let s32 = s * 32;
        let next_lbl = if s == 7 {
            "qt_sync".to_owned()
        } else {
            format!("dq_s{}", s + 1)
        };
        let _ = write!(
            out,
            "dq_s{s}:\n\
             \x20 %dq_d_{s} = add nuw i32 %dbase, {s}\n\
             \x20 %dq_ok_{s} = icmp ult i32 %dq_d_{s}, %head_dim\n\
             \x20 br i1 %dq_ok_{s}, label %do_dq_{s}, label %{next_lbl}\n\n\
             do_dq_{s}:\n"
        );
        for c in 0..8u32 {
            let base_c = c * 256 + s32;
            let prev = if c == 0 {
                "0.0".to_owned()
            } else {
                format!("%dq_sum_{s}_{}", c - 1)
            };
            let _ = write!(
                out,
                "  %kci_{s}_{c} = add nuw i32 %dlane, {base_c}\n\
                 \x20 %kcp_{s}_{c} = getelementptr inbounds [2048 x float], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %kci_{s}_{c}\n\
                 \x20 %kcv_{s}_{c} = load float, ptr addrspace(3) %kcp_{s}_{c}, align 4\n\
                 \x20 %dq_sum_{s}_{c} = call float @llvm.fma.f32(float %dsv_{c}, float %kcv_{s}_{c}, float {prev})\n"
            );
        }
        let _ = write!(
            out,
            "  %dq_d64_{s} = zext i32 %dq_d_{s} to i64\n\
             \x20 %dq_off_{s} = add i64 %dqa_rb, %dq_d64_{s}\n\
             \x20 %dq_gp_{s} = getelementptr inbounds float, ptr addrspace(1) %dq_accum_ptr, i64 %dq_off_{s}\n\
             \x20 %dq_old_{s} = atomicrmw fadd ptr addrspace(1) %dq_gp_{s}, float %dq_sum_{s}_7 syncscope(\"agent\") monotonic, align 4, !amdgpu.no.fine.grained.memory !0\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }

    let _ = write!(
        out,
        "qt_sync:\n\
         {barrier}\
         \x20 br label %qt_latch\n\n\
         qt_latch:\n\
         \x20 %qt_next = add i32 %q_tile_base, 8\n\
         \x20 %qt_more = icmp sle i32 %qt_next, %q_max\n\
         \x20 br i1 %qt_more, label %qt_loop, label %hq_latch\n\n\
         hq_latch:\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dk_ql_{s} = phi float [ %dk_rdone_{s}, %qt_latch ]\n\
             \x20 %dv_ql_{s} = phi float [ %dv_rdone_{s}, %qt_latch ]"
        );
    }
    let _ = write!(
        out,
        "  %hq_next = add nuw i32 %hq, 1\n\
         \x20 %hq_more = icmp ult i32 %hq_next, %hq_end\n\
         \x20 br i1 %hq_more, label %hq_loop, label %store_dk_dv_done\n\n\
         store_dk_dv_zero:\n\
         \x20 br label %store_dk_dv\n\n\
         store_dk_dv_done:\n\
         \x20 br label %store_dk_dv\n\n\
         store_dk_dv:\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dk_fin_{s} = phi float [ 0.0, %store_dk_dv_zero ], [ %dk_ql_{s}, %store_dk_dv_done ]\n\
             \x20 %dv_fin_{s} = phi float [ 0.0, %store_dk_dv_zero ], [ %dv_ql_{s}, %store_dk_dv_done ]"
        );
    }
    out.push_str("  br i1 %k_valid, label %do_store_dk_dv, label %exit\n\n");
    out.push_str(
        "do_store_dk_dv:\n\
         \x20 %dk_v1 = mul i64 %kg64, %dk_s1\n\
         \x20 %dk_vh = mul i64 %hkv64, %dk_s2\n\
         \x20 %dk_rb_vk = add i64 %dk_v1, %dk_vh\n\
         \x20 %dk_b0 = mul i64 %b64, %dk_s0\n\
         \x20 %dk_b1 = mul i64 %kc64, %dk_s1\n\
         \x20 %dk_b01 = add i64 %dk_b0, %dk_b1\n\
         \x20 %dk_rb_4d = add i64 %dk_b01, %dk_vh\n\
         \x20 %dk_rb = select i1 %is_vk, i64 %dk_rb_vk, i64 %dk_rb_4d\n\
         \x20 %dv_v1 = mul i64 %kg64, %dv_s1\n\
         \x20 %dv_vh = mul i64 %hkv64, %dv_s2\n\
         \x20 %dv_rb_vk = add i64 %dv_v1, %dv_vh\n\
         \x20 %dv_b0 = mul i64 %b64, %dv_s0\n\
         \x20 %dv_b1 = mul i64 %kc64, %dv_s1\n\
         \x20 %dv_b01 = add i64 %dv_b0, %dv_b1\n\
         \x20 %dv_rb_4d = add i64 %dv_b01, %dv_vh\n\
         \x20 %dv_rb = select i1 %is_vk, i64 %dv_rb_vk, i64 %dv_rb_4d\n",
    );
    for s in 0..8u32 {
        let prev_dk = if s == 0 {
            "undef".to_owned()
        } else {
            format!("%vdk_{}", s - 1)
        };
        let prev_dv = if s == 0 {
            "undef".to_owned()
        } else {
            format!("%vdv_{}", s - 1)
        };
        let _ = write!(
            out,
            "  %vdk_{s} = insertelement <8 x float> {prev_dk}, float %dk_fin_{s}, i32 {s}\n\
             \x20 %vdv_{s} = insertelement <8 x float> {prev_dv}, float %dv_fin_{s}, i32 {s}\n"
        );
    }
    out.push_str(
        "  call void @__amda_store_vec8_or_tail(ptr addrspace(1) %dk_ptr, i64 %dk_rb, i32 %dbase, i32 %head_dim, <8 x float> %vdk_7, i1 %is_f16)\n\
         \x20 call void @__amda_store_vec8_or_tail(ptr addrspace(1) %dv_ptr, i64 %dv_rb, i32 %dbase, i32 %head_dim, <8 x float> %vdv_7, i1 %is_f16)\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

fn emit_bwd_post_kernel(out: &mut String) {
    let _ = write!(
        out,
        "define amdgpu_kernel void @{FA2_BWD_POST_KERNEL_NAME}(\n\
         \x20 ptr addrspace(1) %dq_ptr,\n\
         \x20 ptr addrspace(1) %dq_accum_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_q_ptr,\n\
         \x20 i64 %dq_s0, i64 %dq_s1, i64 %dq_s2,\n\
         \x20 i32 %batch_offset, i32 %seqlen_q_const, i32 %num_heads_q,\n\
         \x20 i32 %head_dim, i32 %dtype) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wgx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wgz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wgz, %batch_offset\n\
         \x20 %sub = lshr i32 %tid, 5\n\
         \x20 %dlane = and i32 %tid, 31\n\
         \x20 %dbase = shl nuw i32 %dlane, 3\n\
         \x20 %sq_base = shl i32 %wgx, 3\n\
         \x20 %sq = add i32 %sq_base, %sub\n\
         \x20 %cuq_i = ptrtoint ptr addrspace(1) %cu_seqlens_q_ptr to i64\n\
         \x20 %is_varlen = icmp ne i64 %cuq_i, 0\n\
         \x20 br i1 %is_varlen, label %varlen_q, label %bshd_q\n\n\
         varlen_q:\n\
         \x20 %b64_v = zext i32 %b to i64\n\
         \x20 %cuq_p0 = getelementptr inbounds i32, ptr addrspace(1) %cu_seqlens_q_ptr, i64 %b64_v\n\
         \x20 %q_start = load i32, ptr addrspace(1) %cuq_p0, align 4\n\
         \x20 %cuq_p1 = getelementptr inbounds i32, ptr addrspace(1) %cuq_p0, i64 1\n\
         \x20 %q_end = load i32, ptr addrspace(1) %cuq_p1, align 4\n\
         \x20 %sq_len_v = sub i32 %q_end, %q_start\n\
         \x20 %rv_v = icmp ult i32 %sq, %sq_len_v\n\
         \x20 br i1 %rv_v, label %varlen_ok, label %exit\n\n\
         varlen_ok:\n\
         \x20 %qg_v32 = add i32 %q_start, %sq\n\
         \x20 %qg_v = zext i32 %qg_v32 to i64\n\
         \x20 %hq64_v = zext i32 %hq to i64\n\
         \x20 %nhq64_v = zext i32 %num_heads_q to i64\n\
         \x20 %hd64_v = zext i32 %head_dim to i64\n\
         \x20 %dq_v1 = mul i64 %qg_v, %dq_s1\n\
         \x20 %dq_v2 = mul i64 %hq64_v, %dq_s2\n\
         \x20 %dq_rb_v = add i64 %dq_v1, %dq_v2\n\
         \x20 %dqa_v1 = mul i64 %qg_v, %nhq64_v\n\
         \x20 %dqa_v2 = add i64 %dqa_v1, %hq64_v\n\
         \x20 %dqa_v = mul i64 %dqa_v2, %hd64_v\n\
         \x20 br label %convert\n\n\
         bshd_q:\n\
         \x20 %rv_b = icmp ult i32 %sq, %seqlen_q_const\n\
         \x20 br i1 %rv_b, label %bshd_ok, label %exit\n\n\
         bshd_ok:\n\
         \x20 %b64_b = zext i32 %b to i64\n\
         \x20 %sq64_b = zext i32 %sq to i64\n\
         \x20 %hq64_b = zext i32 %hq to i64\n\
         \x20 %sqc64_b = zext i32 %seqlen_q_const to i64\n\
         \x20 %nhq64_b = zext i32 %num_heads_q to i64\n\
         \x20 %hd64_b = zext i32 %head_dim to i64\n\
         \x20 %dq_b0 = mul i64 %b64_b, %dq_s0\n\
         \x20 %dq_b1 = mul i64 %sq64_b, %dq_s1\n\
         \x20 %dq_b2 = mul i64 %hq64_b, %dq_s2\n\
         \x20 %dq_b01 = add i64 %dq_b0, %dq_b1\n\
         \x20 %dq_rb_b = add i64 %dq_b01, %dq_b2\n\
         \x20 %dqa_b0 = mul i64 %b64_b, %sqc64_b\n\
         \x20 %dqa_b1 = add i64 %dqa_b0, %sq64_b\n\
         \x20 %dqa_b2 = mul i64 %dqa_b1, %nhq64_b\n\
         \x20 %dqa_b3 = add i64 %dqa_b2, %hq64_b\n\
         \x20 %dqa_b = mul i64 %dqa_b3, %hd64_b\n\
         \x20 br label %convert\n\n\
         convert:\n\
         \x20 %dq_rb = phi i64 [ %dq_rb_v, %varlen_ok ], [ %dq_rb_b, %bshd_ok ]\n\
         \x20 %dqa_rb = phi i64 [ %dqa_v, %varlen_ok ], [ %dqa_b, %bshd_ok ]\n\
         \x20 %d_in = icmp ult i32 %dbase, %head_dim\n\
         \x20 br i1 %d_in, label %load_src, label %exit\n\n\
         load_src:\n\
         \x20 %acc_i = ptrtoint ptr addrspace(1) %dq_accum_ptr to i64\n\
         \x20 %has_src = icmp ne i64 %acc_i, 0\n\
         \x20 br i1 %has_src, label %rd_s0, label %src_zero\n\n\
         src_zero:\n\
         \x20 br label %store_dst\n\n"
    );

    for s in 0..8u32 {
        let prev = if s == 0 {
            "zeroinitializer".to_owned()
        } else {
            format!("%sv_{}", s - 1)
        };
        let next_lbl = if s == 7 {
            "src_loaded".to_owned()
        } else {
            format!("rd_s{}", s + 1)
        };
        let _ = write!(
            out,
            "rd_s{s}:\n\
             \x20 %rds_{s} = add nuw i32 %dbase, {s}\n\
             \x20 %rok_{s} = icmp ult i32 %rds_{s}, %head_dim\n\
             \x20 br i1 %rok_{s}, label %do_rd_{s}, label %jrd_{s}\n\n\
             do_rd_{s}:\n\
             \x20 %rd64_{s} = zext i32 %rds_{s} to i64\n\
             \x20 %roff_{s} = add i64 %dqa_rb, %rd64_{s}\n\
             \x20 %rp_{s} = getelementptr inbounds float, ptr addrspace(1) %dq_accum_ptr, i64 %roff_{s}\n\
             \x20 %rf_{s} = load float, ptr addrspace(1) %rp_{s}, align 4\n\
             \x20 br label %jrd_{s}\n\n\
             jrd_{s}:\n\
             \x20 %rvf_{s} = phi float [ %rf_{s}, %do_rd_{s} ], [ 0.0, %rd_s{s} ]\n\
             \x20 %sv_{s} = insertelement <8 x float> {prev}, float %rvf_{s}, i32 {s}\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }

    out.push_str(
        "src_loaded:\n\
         \x20 br label %store_dst\n\n\
         store_dst:\n\
         \x20 %vals = phi <8 x float> [ zeroinitializer, %src_zero ], [ %sv_7, %src_loaded ]\n\
         \x20 %is_f32 = icmp eq i32 %dtype, 2\n\
         \x20 br i1 %is_f32, label %st_f32_0, label %st_f16_bf16\n\n\
         st_f16_bf16:\n\
         \x20 %is_f16 = icmp eq i32 %dtype, 0\n\
         \x20 call void @__amda_store_vec8_or_tail(ptr addrspace(1) %dq_ptr, i64 %dq_rb, i32 %dbase, i32 %head_dim, <8 x float> %vals, i1 %is_f16)\n\
         \x20 br label %exit\n\n",
    );

    for s in 0..8u32 {
        let next_lbl = if s == 7 {
            "exit".to_owned()
        } else {
            format!("st_f32_{}", s + 1)
        };
        let _ = write!(
            out,
            "st_f32_{s}:\n\
             \x20 %fds_{s} = add nuw i32 %dbase, {s}\n\
             \x20 %fok_{s} = icmp ult i32 %fds_{s}, %head_dim\n\
             \x20 br i1 %fok_{s}, label %do_stf32_{s}, label %{next_lbl}\n\n\
             do_stf32_{s}:\n\
             \x20 %fv_{s} = extractelement <8 x float> %vals, i32 {s}\n\
             \x20 %fd64_{s} = zext i32 %fds_{s} to i64\n\
             \x20 %foff_{s} = add i64 %dq_rb, %fd64_{s}\n\
             \x20 %fp_{s} = getelementptr inbounds float, ptr addrspace(1) %dq_ptr, i64 %foff_{s}\n\
             \x20 store float %fv_{s}, ptr addrspace(1) %fp_{s}, align 4\n\
             \x20 br label %{next_lbl}\n\n"
        );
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
    use crate::{
        aot_bundle_summary, compile_llvm_ir_to_hsaco, disassemble_hsaco_with_objdump, Compiler,
        LlvmToolchain,
    };
    use amda_elf::parse_hsaco;

    #[test]
    fn sentinel_detection_does_not_collide_with_forward_flash_attn_module() {
        assert!(is_flash_attn_bwd_module_request(
            FLASH_ATTN_BWD_MODULE_SENTINEL.as_bytes()
        ));
        assert!(is_flash_attn_bwd_module_request(
            b"  ; AMDA_FA2_BWD_MODULE v1\0"
        ));
        assert!(is_flash_attn_bwd_module_request(
            b"; AMDA_FLASH_ATTN_BWD_MODULE v1\0"
        ));
        assert!(!crate::is_flash_attn_module_request(
            FLASH_ATTN_BWD_MODULE_SENTINEL.as_bytes()
        ));
        assert!(!is_flash_attn_bwd_module_request(
            b"; AMDA_FLASH_ATTN_MODULE v19\0"
        ));
    }

    #[test]
    fn emitted_ir_contains_required_intrinsics_and_vector_bursts() {
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1030,
        ] {
            let ir = emit_flash_attn_bwd_llvm_ir(target);
            assert!(ir.contains("@llvm.amdgcn.ds.bpermute("));
            assert!(ir.contains("load <8 x half>, ptr addrspace(1)"));
            assert!(ir.contains("load <8 x i16>, ptr addrspace(1)"));
            assert!(ir.contains("store <8 x half>"));
            assert!(ir.contains("store <8 x i16>"));
            assert!(ir.contains(
                "atomicrmw fadd ptr addrspace(1)"
            ));
            assert!(ir.contains("!amdgpu.no.fine.grained.memory !0"));
        }
    }

    #[test]
    fn attention_bwd_hsaco_compiles_with_zero_spills_and_bounded_lds_across_all_isas() {
        let _guard = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tools = LlvmToolchain::discover();
        assert!(
            tools.has_codegen_tools(),
            "external LLVM (llc + ld.lld) required for HSACO verification"
        );

        let targets = [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1030,
        ];

        for target in targets {
            let ir = emit_flash_attn_bwd_llvm_ir(target);
            let hsaco = compile_llvm_ir_to_hsaco(&ir, target)
                .unwrap_or_else(|e| panic!("failed to compile FA2 backward IR on {target}: {e}"));
            let parsed = parse_hsaco(&hsaco)
                .unwrap_or_else(|e| panic!("failed to parse FA2 backward HSACO on {target}: {e}"));
            assert_eq!(parsed.isa, target);
            assert_eq!(parsed.kernels.len(), FA2_BWD_KERNEL_COUNT);

            for kd in &parsed.kernels {
                assert_eq!(
                    kd.private_segment_fixed_size, 0,
                    "expected 0 scratch spills on {target} kernel '{}', got {} bytes",
                    kd.name, kd.private_segment_fixed_size
                );
                assert!(
                    kd.group_segment_fixed_size <= 32_768,
                    "expected <= 32 KiB LDS on {target} kernel '{}', got {} bytes",
                    kd.name,
                    kd.group_segment_fixed_size
                );
            }
            for desc in &parsed.kernel_descriptors {
                assert_eq!(
                    desc.private_segment_fixed_size, 0,
                    "expected 0 descriptor scratch spills on {target}, got {} bytes",
                    desc.private_segment_fixed_size
                );
                assert!(
                    desc.group_segment_fixed_size <= 32_768,
                    "expected <= 32 KiB descriptor LDS on {target}, got {} bytes",
                    desc.group_segment_fixed_size
                );
            }

            if tools.objdump.is_some() {
                let disasm = disassemble_hsaco_with_objdump(&hsaco, target)
                    .unwrap_or_else(|e| panic!("llvm-objdump disassembly failed on {target}: {e}"))
                    .expect("llvm-objdump output present");
                assert!(disasm.contains(FA2_BWD_PREP_KERNEL_NAME));
                assert!(disasm.contains(FA2_BWD_MAIN_KERNEL_NAME));
                assert!(disasm.contains(FA2_BWD_POST_KERNEL_NAME));
            }
        }
    }

    #[test]
    fn compiler_module_sentinel_caches_on_disk_with_zero_aot_bloat() {
        let _guard = crate::llvm_toolchain::read_external_llvm_env_lock();
        if !crate::tier1_has_external_llvm() {
            return;
        }
        let summary = aot_bundle_summary();
        let tmp_cache = std::env::temp_dir().join(format!(
            "amda_fa2_bwd_cache_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_cache);
        let compiler = Compiler::with_cache_dir(Some(tmp_cache.clone()));

        let req = b"; AMDA_FA2_BWD_MODULE v1\0";
        let art1 = compiler
            .compile_module_artifact(req, IsaTarget::Gfx942)
            .expect("cold Tier-1 compile of FA2 backward module");
        assert!(!art1.cache_hit, "must compile on demand (zero embedded AOT entry)");
        let img = parse_hsaco(&art1.hsaco).expect("valid HSACO");
        assert_eq!(img.kernels.len(), FA2_BWD_KERNEL_COUNT);

        let art2 = compiler
            .compile_module_artifact(req, IsaTarget::Gfx942)
            .expect("warm cache hit of FA2 backward module");
        assert!(art2.cache_hit, "second load must hit disk/memory cache");
        assert_eq!(aot_bundle_summary().embedded_bytes, summary.embedded_bytes);

        let _ = std::fs::remove_dir_all(&tmp_cache);
    }
}
