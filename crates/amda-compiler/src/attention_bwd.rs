//! On-demand Tier-1 AMDGPU FlashAttention-2 backward LLVM IR module (`+0 KiB` AOT growth).
//!
//! Emits a zero-atomic six-kernel backward module (`; AMDA_FA2_BWD_MODULE v2`) compiled on first
//! training step into `~/.cache/amda` without touching `core_builtin.amda-aot`
//! (`docs/M13_PLAN.md` §2.1, Issue #237):
//!
//! * [`FA2_BWD_PREP_KERNEL_NAME`] (`256` threads/WG = `8` rows × `32` `d`-lanes, `0 B` LDS):
//!   Computes exact `D[row] = sum_{d=0..head_dim-1} float(dO[row, d]) * float(O[row, d])` via
//!   vectorized `<8 x half>` / `<8 x i16>` global bursts + `ds_bpermute` butterfly reduction.
//! * [`FA2_BWD_DKV_D128_KERNEL_NAME`] (`256` threads/WG = `16` `k_cols` × `16` `d`-lanes,
//!   `Br = 16, Bc = 16`, `18,560 B` padded bank-conflict-free LDS) & [`FA2_BWD_MAIN_KERNEL_NAME`]
//!   (`256` threads/WG = `8` `k_cols` × `32` `d`-lanes, `Br = 8, Bc = 8`, `16,448 B` LDS):
//!   Partition `(kv_tile, h_kv, batch)` so each subgroup keeps `K_j, V_j` (`8` floats/lane) and
//!   accumulates `dK_j, dV_j` purely in FP32 VGPRs with **zero atomics** and only `2` barriers per
//!   query tile (`0` VGPR scratch spills across CDNA3/4 and RDNA2/3/4).
//! * [`FA2_BWD_DQ_D128_KERNEL_NAME`] (`256` threads/WG = `16` `q_rows` × `16` `d`-lanes,
//!   `Br = 16, Bc = 16`, `18,432 B` padded bank-conflict-free LDS) & [`FA2_BWD_DQ_KERNEL_NAME`]
//!   (`256` threads/WG = `8` `q_rows` × `32` `d`-lanes, `Br = 8, Bc = 8`, `16,384 B` LDS):
//!   Partition `(q_tile, h_q, batch)` across all GQA query heads, keeping `Q_i, dO_i, LSE_i, D_i`
//!   in VGPRs, staging `K, V` tiles in LDS (`2` barriers/tile), accumulating `dQ_i` purely in FP32
//!   VGPRs with **zero atomics** and **zero `dq_accum` scratch memory**, and writing strided `dQ`
//!   directly via vectorized `<8 x half>` / `<8 x i16>` bursts.
//! * [`FA2_BWD_POST_KERNEL_NAME`] (`256` threads/WG = `8` rows × `32` `d`-lanes, `0 B` LDS):
//!   Stream-ordered strided zero-fill / conversion helper for `zero_tensors` and empty-sequence
//!   boundary shapes.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the on-demand Tier-1 FA2 training module.
pub const FLASH_ATTN_BWD_MODULE_SENTINEL: &str = "; AMDA_FA2_BWD_MODULE v11";
/// Prefix matched by [`is_flash_attn_bwd_module_request`].
pub const FA2_BWD_MODULE_PREFIX: &str = "; AMDA_FA2_BWD_MODULE";
/// Alternate long-form prefix accepted by [`is_flash_attn_bwd_module_request`].
pub const FLASH_ATTN_BWD_ALT_PREFIX: &str = "; AMDA_FLASH_ATTN_BWD_MODULE";
/// Versioned `~/.cache/amda` key tag for [`emit_flash_attn_bwd_llvm_ir`].
pub const FA2_BWD_CACHE_TAG: &[u8] = b"; AMDA_FA2_BWD_MODULE v11";

fn lds_only_barrier(target: IsaTarget) -> &'static str {
    // FA2 training kernels synchronize exclusively through LDS (never cross-wave global memory),
    // so emit singlethread compiler fences + LDS waitcnt instead of workgroup fences that flush L1.
    if target.is_gfx12_family() {
        "  fence syncscope(\"singlethread\") seq_cst\n\
         \x20 call void asm sideeffect \"s_wait_dscnt 0\", \"~{memory}\"()\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 call void asm sideeffect \"\", \"~{memory}\"()\n\
         \x20 fence syncscope(\"singlethread\") seq_cst\n"
    } else {
        "  fence syncscope(\"singlethread\") seq_cst\n\
         \x20 call void asm sideeffect \"s_waitcnt lgkmcnt(0)\", \"~{memory}\"()\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 call void asm sideeffect \"\", \"~{memory}\"()\n\
         \x20 fence syncscope(\"singlethread\") seq_cst\n"
    }
}

/// Kernel 1: `D = rowsum(dO * O)` (`256` threads, `0 B` LDS).
pub const FA2_BWD_PREP_KERNEL_NAME: &str = "amda_fa2_bwd_prep";
/// Kernel 2: `16 × 16` zero-atomic `dK, dV` kernel for `head_dim <= 128` (`256` threads, `17,024 B` LDS).
pub const FA2_BWD_DKV_D128_KERNEL_NAME: &str = "amda_fa2_bwd_dkv_d128";
/// Kernel 3: `8 × 8` zero-atomic `dK, dV` kernel for `128 < head_dim <= 256` (`256` threads, `16,704 B` LDS).
pub const FA2_BWD_MAIN_KERNEL_NAME: &str = "amda_fa2_bwd_main";
/// Kernel 4: `16 × 16` zero-atomic `dQ` kernel for `head_dim <= 128` (`256` threads, `16,896 B` LDS).
pub const FA2_BWD_DQ_D128_KERNEL_NAME: &str = "amda_fa2_bwd_dq_d128";
/// Kernel 5: `8 × 8` zero-atomic `dQ` kernel for `128 < head_dim <= 256` (`256` threads, `16,640 B` LDS).
pub const FA2_BWD_DQ_KERNEL_NAME: &str = "amda_fa2_bwd_dq";
/// Kernel 6: Strided zero-fill / `f32` -> `f16`/`bf16` helper (`256` threads, `0 B` LDS).
pub const FA2_BWD_POST_KERNEL_NAME: &str = "amda_fa2_bwd_post";
/// Kernel 7: `16 × 16` vectorized tiled training forward + `softmax_lse` for `head_dim <= 128` (`16,896 B` LDS).
pub const FA2_FWD_TRAIN_D128_KERNEL_NAME: &str = "amda_fa2_fwd_train_d128";
/// Kernel 8: `8 × 8` vectorized tiled training forward + `softmax_lse` for `128 < head_dim <= 256` (`16,640 B` LDS).
pub const FA2_FWD_TRAIN_D256_KERNEL_NAME: &str = "amda_fa2_fwd_train_d256";
/// Kernel 9: Deterministic FP32 GQA `dK, dV` reduction across `num_heads_q / num_heads_kv` (`256` threads, `0 B` LDS).
pub const FA2_BWD_GQA_REDUCE_KERNEL_NAME: &str = "amda_fa2_bwd_gqa_reduce";
/// BF16-specialized CDNA MFMA `dK, dV` kernel for `head_dim <= 128`.
pub const FA2_BWD_DKV_D128_BF16_KERNEL_NAME: &str = "amda_fa2_bwd_dkv_d128_bf16";
/// BF16-specialized CDNA MFMA `dK, dV` kernel for `128 < head_dim <= 256`.
pub const FA2_BWD_MAIN_BF16_KERNEL_NAME: &str = "amda_fa2_bwd_main_bf16";
/// BF16-specialized CDNA MFMA `dQ` kernel for `head_dim <= 128`.
pub const FA2_BWD_DQ_D128_BF16_KERNEL_NAME: &str = "amda_fa2_bwd_dq_d128_bf16";
/// BF16-specialized CDNA MFMA `dQ` kernel for `128 < head_dim <= 256`.
pub const FA2_BWD_DQ_BF16_KERNEL_NAME: &str = "amda_fa2_bwd_dq_bf16";
/// BF16-specialized CDNA MFMA training forward kernel for `head_dim <= 128`.
pub const FA2_FWD_TRAIN_D128_BF16_KERNEL_NAME: &str = "amda_fa2_fwd_train_d128_bf16";
/// BF16-specialized CDNA MFMA training forward kernel for `128 < head_dim <= 256`.
pub const FA2_FWD_TRAIN_D256_BF16_KERNEL_NAME: &str = "amda_fa2_fwd_train_d256_bf16";

/// Threads per workgroup for all FA2 backward kernels.
pub const FA2_BWD_BLOCK_THREADS: u32 = 256;
/// Query rows per tile for `128 < head_dim <= 256` (`Br = 8`).
pub const FA2_BWD_BR: u32 = 8;
/// Key/Value columns per tile for `128 < head_dim <= 256` (`Bc = 8`).
pub const FA2_BWD_BC: u32 = 8;
/// Query/Key tile dimension for `head_dim <= 128` (`Br = Bc = 16`, `100%` ALU lane occupancy).
pub const FA2_BWD_TILE_D128: u32 = 16;
/// Hardware Matrix-Core (`v_mfma_f32_16x16x16{f16,bf16}`) outer tile size on CDNA2/3/4 (`4` Wave64s × `16` = `64`).
pub const FA2_CDNA_MFMA_TILE: u32 = 64;
/// Static LDS bytes used by [`FA2_BWD_DKV_D128_KERNEL_NAME`] on VALU targets (`2 × (16 × 33 × 16) + 64 + 64 = 17,024 B`).
pub const FA2_BWD_DKV_D128_LDS_BYTES: u32 = 8448 + 8448 + 64 + 64;
/// Static LDS bytes used by [`FA2_BWD_MAIN_KERNEL_NAME`] on VALU targets (`2 × (8 × 65 × 16) + 32 + 32 = 16,704 B`).
pub const FA2_BWD_MAIN_LDS_BYTES: u32 = 8320 + 8320 + 32 + 32;
/// Static LDS bytes used by [`FA2_BWD_DQ_D128_KERNEL_NAME`] on VALU targets (`2 × (16 × 33 × 16) = 16,896 B`).
pub const FA2_BWD_DQ_D128_LDS_BYTES: u32 = 8448 + 8448;
/// Static LDS bytes used by [`FA2_BWD_DQ_KERNEL_NAME`] on VALU targets (`2 × (8 × 65 × 16) = 16,640 B`).
pub const FA2_BWD_DQ_LDS_BYTES: u32 = 8320 + 8320;
/// Static LDS bytes used by [`FA2_BWD_DKV_D128_KERNEL_NAME`] on CDNA MFMA targets (`2 × (16 × 136 × 2) + 128 = 8,832 B`).
pub const FA2_CDNA_DKV_D128_LDS_BYTES: u32 = 4352 + 4352 + 64 + 64;
/// Static LDS bytes used by [`FA2_BWD_MAIN_KERNEL_NAME`] on CDNA MFMA targets (`2 × (16 × 264 × 2) + 128 = 17,024 B`).
pub const FA2_CDNA_DKV_D256_LDS_BYTES: u32 = 8448 + 8448 + 64 + 64;
/// Static LDS bytes used by [`FA2_BWD_DQ_D128_KERNEL_NAME`] on CDNA MFMA targets (`3 × 4,096 B = 12,288 B`).
pub const FA2_CDNA_DQ_D128_LDS_BYTES: u32 = 12_288;
/// Static LDS bytes used by [`FA2_BWD_DQ_KERNEL_NAME`] on CDNA MFMA targets (`3 × 8,192 B = 24,576 B`).
pub const FA2_CDNA_DQ_D256_LDS_BYTES: u32 = 24_576;
/// Static LDS bytes used by [`FA2_FWD_TRAIN_D128_KERNEL_NAME`] on CDNA MFMA targets (`Bc=32`: `2 × 8,192 B = 16,384 B`).
pub const FA2_CDNA_FWD_D128_LDS_BYTES: u32 = 16_384;
/// Static LDS bytes used by [`FA2_FWD_TRAIN_D256_KERNEL_NAME`] on CDNA MFMA targets (`Bc=32`: shared `K`/`V^T` buffer = `16,384 B`).
pub const FA2_CDNA_FWD_D256_LDS_BYTES: u32 = 16_384;

/// Returns `true` when `target` supports `64`-row/col CDNA `v_mfma_f32_16x16x16{f16,bf16}` FA2 training kernels.
pub const fn fa2_cdna_mfma64_supported(target: IsaTarget) -> bool {
    matches!(
        target,
        IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950
    )
}
/// Unpadded kernarg bytes for [`FA2_BWD_PREP_KERNEL_NAME`] (`11 × 8 + 6 × 4 = 112 B`).
pub const FA2_BWD_PREP_KERNARG_BYTES: u32 = 112;
/// Unpadded kernarg bytes for [`FA2_BWD_MAIN_KERNEL_NAME`] & [`FA2_BWD_DKV_D128_KERNEL_NAME`] (`29 × 8 + 13 × 4 = 284 B`).
pub const FA2_BWD_MAIN_KERNARG_BYTES: u32 = 284;
/// Unpadded kernarg bytes for [`FA2_BWD_DQ_KERNEL_NAME`] & [`FA2_BWD_DQ_D128_KERNEL_NAME`] (`24 × 8 + 13 × 4 = 244 B`).
pub const FA2_BWD_DQ_KERNARG_BYTES: u32 = 244;
/// Unpadded kernarg bytes for [`FA2_BWD_POST_KERNEL_NAME`] (`6 × 8 + 5 × 4 = 68 B`).
pub const FA2_BWD_POST_KERNARG_BYTES: u32 = 68;
/// Unpadded kernarg bytes for [`FA2_FWD_TRAIN_D128_KERNEL_NAME`] & [`FA2_FWD_TRAIN_D256_KERNEL_NAME`] (`19 × 8 + 13 × 4 = 204 B`).
pub const FA2_FWD_TRAIN_KERNARG_BYTES: u32 = 204;
/// Unpadded kernarg bytes for [`FA2_BWD_GQA_REDUCE_KERNEL_NAME`] (`10 × 8 + 6 × 4 = 104 B`).
pub const FA2_BWD_GQA_REDUCE_KERNARG_BYTES: u32 = 104;
/// Number of kernels exported by [`emit_flash_attn_bwd_llvm_ir`] on non-CDNA targets.
pub const FA2_BWD_KERNEL_COUNT: usize = 9;
/// Number of kernels exported by [`emit_flash_attn_bwd_llvm_ir`] on CDNA MFMA targets (9 + 6 BF16-specialized).
pub const FA2_BWD_CDNA_KERNEL_COUNT: usize = FA2_BWD_KERNEL_COUNT + 6;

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

/// Kernel argument layout for [`FA2_BWD_MAIN_KERNEL_NAME`] & [`FA2_BWD_DKV_D128_KERNEL_NAME`] (`284 B`).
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

/// Kernel argument layout for [`FA2_BWD_DQ_KERNEL_NAME`] & [`FA2_BWD_DQ_D128_KERNEL_NAME`] (`244 B`).
pub fn flash_attn_bwd_dq_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        ptr_arg("dout_ptr", 0),
        ptr_arg("q_ptr", 8),
        ptr_arg("k_ptr", 16),
        ptr_arg("v_ptr", 24),
        ptr_arg("lse_ptr", 32),
        ptr_arg("d_ptr", 40),
        ptr_arg("dq_ptr", 48),
        ptr_arg("cu_seqlens_q_ptr", 56),
        ptr_arg("cu_seqlens_k_ptr", 64),
        val_arg("do_s0", 72, 8),
        val_arg("do_s1", 80, 8),
        val_arg("do_s2", 88, 8),
        val_arg("q_s0", 96, 8),
        val_arg("q_s1", 104, 8),
        val_arg("q_s2", 112, 8),
        val_arg("k_s0", 120, 8),
        val_arg("k_s1", 128, 8),
        val_arg("k_s2", 136, 8),
        val_arg("v_s0", 144, 8),
        val_arg("v_s1", 152, 8),
        val_arg("v_s2", 160, 8),
        val_arg("dq_s0", 168, 8),
        val_arg("dq_s1", 176, 8),
        val_arg("dq_s2", 184, 8),
        val_arg("batch_offset", 192, 4),
        val_arg("total_q", 196, 4),
        val_arg("seqlen_q_const", 200, 4),
        val_arg("seqlen_k_const", 204, 4),
        val_arg("num_heads_q", 208, 4),
        val_arg("num_heads_kv", 212, 4),
        val_arg("head_dim", 216, 4),
        val_arg("softmax_scale", 220, 4),
        val_arg("is_causal", 224, 4),
        val_arg("window_left", 228, 4),
        val_arg("window_right", 232, 4),
        val_arg("softcap", 236, 4),
        val_arg("dtype", 240, 4),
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

/// Metadata list for all nine kernels emitted by [`emit_flash_attn_bwd_llvm_ir`].
pub fn flash_attn_bwd_module_kernel_metadata_list(target: IsaTarget) -> Vec<KernelMetadata> {
    let wf = target.native_wave_size();
    let cdna = fa2_cdna_mfma64_supported(target);
    let (dkv128_lds, dkv256_lds, dq128_lds, dq256_lds, fwd128_lds, fwd256_lds) = if cdna {
        (
            FA2_CDNA_DKV_D128_LDS_BYTES,
            FA2_CDNA_DKV_D256_LDS_BYTES,
            FA2_CDNA_DQ_D128_LDS_BYTES,
            FA2_CDNA_DQ_D256_LDS_BYTES,
            FA2_CDNA_FWD_D128_LDS_BYTES,
            FA2_CDNA_FWD_D256_LDS_BYTES,
        )
    } else {
        (
            FA2_BWD_DKV_D128_LDS_BYTES,
            FA2_BWD_MAIN_LDS_BYTES,
            FA2_BWD_DQ_D128_LDS_BYTES,
            FA2_BWD_DQ_LDS_BYTES,
            FA2_BWD_DQ_D128_LDS_BYTES,
            FA2_BWD_DQ_LDS_BYTES,
        )
    };
    let mut list = vec![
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
            name: FA2_BWD_DKV_D128_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_BWD_DKV_D128_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_BWD_MAIN_KERNARG_BYTES,
            group_segment_fixed_size: dkv128_lds,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_bwd_main_kernel_args(),
        },
        KernelMetadata {
            name: FA2_BWD_MAIN_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_BWD_MAIN_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_BWD_MAIN_KERNARG_BYTES,
            group_segment_fixed_size: dkv256_lds,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_bwd_main_kernel_args(),
        },
        KernelMetadata {
            name: FA2_BWD_DQ_D128_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_BWD_DQ_D128_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_BWD_DQ_KERNARG_BYTES,
            group_segment_fixed_size: dq128_lds,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_bwd_dq_kernel_args(),
        },
        KernelMetadata {
            name: FA2_BWD_DQ_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_BWD_DQ_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_BWD_DQ_KERNARG_BYTES,
            group_segment_fixed_size: dq256_lds,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_bwd_dq_kernel_args(),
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
        KernelMetadata {
            name: FA2_FWD_TRAIN_D128_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_FWD_TRAIN_D128_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_FWD_TRAIN_KERNARG_BYTES,
            group_segment_fixed_size: fwd128_lds,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_fwd_train_kernel_args(),
        },
        KernelMetadata {
            name: FA2_FWD_TRAIN_D256_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_FWD_TRAIN_D256_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_FWD_TRAIN_KERNARG_BYTES,
            group_segment_fixed_size: fwd256_lds,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_fwd_train_kernel_args(),
        },
        KernelMetadata {
            name: FA2_BWD_GQA_REDUCE_KERNEL_NAME.to_owned(),
            symbol: format!("{FA2_BWD_GQA_REDUCE_KERNEL_NAME}.kd"),
            kernarg_segment_size: FA2_BWD_GQA_REDUCE_KERNARG_BYTES,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
            args: flash_attn_bwd_gqa_reduce_kernel_args(),
        },
    ];
    if cdna {
        list.extend([
            KernelMetadata {
                name: FA2_BWD_DKV_D128_BF16_KERNEL_NAME.to_owned(),
                symbol: format!("{FA2_BWD_DKV_D128_BF16_KERNEL_NAME}.kd"),
                kernarg_segment_size: FA2_BWD_MAIN_KERNARG_BYTES,
                group_segment_fixed_size: dkv128_lds,
                private_segment_fixed_size: 0,
                wavefront_size: wf,
                max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
                args: flash_attn_bwd_main_kernel_args(),
            },
            KernelMetadata {
                name: FA2_BWD_MAIN_BF16_KERNEL_NAME.to_owned(),
                symbol: format!("{FA2_BWD_MAIN_BF16_KERNEL_NAME}.kd"),
                kernarg_segment_size: FA2_BWD_MAIN_KERNARG_BYTES,
                group_segment_fixed_size: dkv256_lds,
                private_segment_fixed_size: 0,
                wavefront_size: wf,
                max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
                args: flash_attn_bwd_main_kernel_args(),
            },
            KernelMetadata {
                name: FA2_BWD_DQ_D128_BF16_KERNEL_NAME.to_owned(),
                symbol: format!("{FA2_BWD_DQ_D128_BF16_KERNEL_NAME}.kd"),
                kernarg_segment_size: FA2_BWD_DQ_KERNARG_BYTES,
                group_segment_fixed_size: dq128_lds,
                private_segment_fixed_size: 0,
                wavefront_size: wf,
                max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
                args: flash_attn_bwd_dq_kernel_args(),
            },
            KernelMetadata {
                name: FA2_BWD_DQ_BF16_KERNEL_NAME.to_owned(),
                symbol: format!("{FA2_BWD_DQ_BF16_KERNEL_NAME}.kd"),
                kernarg_segment_size: FA2_BWD_DQ_KERNARG_BYTES,
                group_segment_fixed_size: dq256_lds,
                private_segment_fixed_size: 0,
                wavefront_size: wf,
                max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
                args: flash_attn_bwd_dq_kernel_args(),
            },
            KernelMetadata {
                name: FA2_FWD_TRAIN_D128_BF16_KERNEL_NAME.to_owned(),
                symbol: format!("{FA2_FWD_TRAIN_D128_BF16_KERNEL_NAME}.kd"),
                kernarg_segment_size: FA2_FWD_TRAIN_KERNARG_BYTES,
                group_segment_fixed_size: fwd128_lds,
                private_segment_fixed_size: 0,
                wavefront_size: wf,
                max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
                args: flash_attn_fwd_train_kernel_args(),
            },
            KernelMetadata {
                name: FA2_FWD_TRAIN_D256_BF16_KERNEL_NAME.to_owned(),
                symbol: format!("{FA2_FWD_TRAIN_D256_BF16_KERNEL_NAME}.kd"),
                kernarg_segment_size: FA2_FWD_TRAIN_KERNARG_BYTES,
                group_segment_fixed_size: fwd256_lds,
                private_segment_fixed_size: 0,
                wavefront_size: wf,
                max_flat_workgroup_size: FA2_BWD_BLOCK_THREADS,
                args: flash_attn_fwd_train_kernel_args(),
            },
        ]);
    }
    list
}

/// Kernel argument layout for [`FA2_BWD_GQA_REDUCE_KERNEL_NAME`] (`104 B`).
pub fn flash_attn_bwd_gqa_reduce_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        ptr_arg("gqa_ws_ptr", 0),
        ptr_arg("dk_ptr", 8),
        ptr_arg("dv_ptr", 16),
        ptr_arg("cu_seqlens_k_ptr", 24),
        val_arg("dk_s0", 32, 8),
        val_arg("dk_s1", 40, 8),
        val_arg("dk_s2", 48, 8),
        val_arg("dv_s0", 56, 8),
        val_arg("dv_s1", 64, 8),
        val_arg("dv_s2", 72, 8),
        val_arg("batch_offset", 80, 4),
        val_arg("seqlen_k_const", 84, 4),
        val_arg("num_heads_q", 88, 4),
        val_arg("num_heads_kv", 92, 4),
        val_arg("head_dim", 96, 4),
        val_arg("dtype", 100, 4),
    ]
}

/// Kernel argument layout for [`FA2_FWD_TRAIN_D128_KERNEL_NAME`] & [`FA2_FWD_TRAIN_D256_KERNEL_NAME`] (`204 B`).
pub fn flash_attn_fwd_train_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        ptr_arg("q_ptr", 0),
        ptr_arg("k_ptr", 8),
        ptr_arg("v_ptr", 16),
        ptr_arg("out_ptr", 24),
        ptr_arg("lse_ptr", 32),
        ptr_arg("cu_seqlens_q_ptr", 40),
        ptr_arg("cu_seqlens_k_ptr", 48),
        val_arg("q_s0", 56, 8),
        val_arg("q_s1", 64, 8),
        val_arg("q_s2", 72, 8),
        val_arg("k_s0", 80, 8),
        val_arg("k_s1", 88, 8),
        val_arg("k_s2", 96, 8),
        val_arg("v_s0", 104, 8),
        val_arg("v_s1", 112, 8),
        val_arg("v_s2", 120, 8),
        val_arg("o_s0", 128, 8),
        val_arg("o_s1", 136, 8),
        val_arg("o_s2", 144, 8),
        val_arg("batch_offset", 152, 4),
        val_arg("total_q", 156, 4),
        val_arg("seqlen_q_const", 160, 4),
        val_arg("seqlen_k_const", 164, 4),
        val_arg("num_heads_q", 168, 4),
        val_arg("num_heads_kv", 172, 4),
        val_arg("head_dim", 176, 4),
        val_arg("softmax_scale", 180, 4),
        val_arg("is_causal", 184, 4),
        val_arg("window_left", 188, 4),
        val_arg("window_right", 192, 4),
        val_arg("softcap", 196, 4),
        val_arg("dtype", 200, 4),
    ]
}

fn llvm_f32_hex(bits: u32) -> String {
    format!("0x{:016X}", f64::from(f32::from_bits(bits)).to_bits())
}

/// Emits the complete AMDGPU LLVM IR module for FlashAttention-2 backward on `target`.
pub fn emit_flash_attn_bwd_llvm_ir(target: IsaTarget) -> String {
    emit_flash_attn_bwd_llvm_ir_with_bf16(target, crate::tile::Bf16OperandAbi::I16)
}

/// Emits the complete AMDGPU LLVM IR module for FlashAttention-2 training forward & backward on
/// `target`, selecting `bf16_abi` (`<4 x i16>` on LLVM 18 or `<4 x bfloat>` on LLVM 20+) for
/// CDNA `v_mfma_f32_16x16x16_bf16` matrix-core kernels.
pub fn emit_flash_attn_bwd_llvm_ir_with_bf16(
    target: IsaTarget,
    bf16_abi: crate::tile::Bf16OperandAbi,
) -> String {
    let wave_size = target.native_wave_size();
    let wave_features = if wave_size == 64 {
        "-wavefrontsize32,+wavefrontsize64"
    } else {
        "+wavefrontsize32,-wavefrontsize64"
    };
    let use_cdna_mfma = fa2_cdna_mfma64_supported(target);
    let log2_e = llvm_f32_hex(0x3FB8_AA3B);

    let mut out = String::with_capacity(224 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_fa2_bwd_v5'");
    let _ = writeln!(out, "target datalayout = \"{ATTN_BWD_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");

    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #2\n\
         declare void @llvm.amdgcn.s.barrier() #3\n\
         declare i32 @llvm.amdgcn.update.dpp.i32(i32, i32, i32 immarg, i32 immarg, i32 immarg, i1 immarg) #4\n\
         declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #4\n\
         declare float @llvm.fma.f32(float, float, float) #2\n\
         declare float @llvm.exp2.f32(float) #2\n\
         declare float @llvm.log2.f32(float) #2\n\
         declare float @llvm.maxnum.f32(float, float) #2\n\
         declare float @llvm.fabs.f32(float) #2\n\
         declare i32 @llvm.umin.i32(i32, i32) #2\n\
         declare i32 @llvm.smax.i32(i32, i32) #2\n\
         declare i32 @llvm.smin.i32(i32, i32) #2\n",
    );
    if use_cdna_mfma {
        let bf16_vec_ty = match bf16_abi {
            crate::tile::Bf16OperandAbi::I16 => "<4 x i16>",
            crate::tile::Bf16OperandAbi::Bfloat => "<4 x bfloat>",
        };
        let _ = write!(
            out,
            "declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #4\n\
             declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #4\n\
             declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k({bf16_vec_ty}, {bf16_vec_ty}, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #4\n"
        );
    }
    out.push('\n');

    emit_bwd_helpers(&mut out, target, &log2_e);
    if use_cdna_mfma {
        emit_cdna_mfma_helpers(&mut out);
    }
    emit_bwd_prep_kernel(&mut out);
    let barrier = lds_only_barrier(target);
    if use_cdna_mfma {
        let mfma_cfg = |name, n_dt, fixed_dtype, fn_attr| CdnaMfmaEmitCfg {
            name,
            log2_e: &log2_e,
            n_dt,
            bf16_abi,
            barrier,
            fixed_dtype,
            fn_attr,
        };
        emit_bwd_dkv_cdna_mfma_kernel(&mut out, mfma_cfg(FA2_BWD_DKV_D128_KERNEL_NAME, 8, None, "#1"));
        emit_bwd_dkv_cdna_mfma_kernel(&mut out, mfma_cfg(FA2_BWD_MAIN_KERNEL_NAME, 16, None, "#1"));
        emit_bwd_dq_cdna_mfma_kernel(&mut out, mfma_cfg(FA2_BWD_DQ_D128_KERNEL_NAME, 8, None, "#1"));
        emit_bwd_dq_cdna_mfma_kernel(&mut out, mfma_cfg(FA2_BWD_DQ_KERNEL_NAME, 16, None, "#1"));
        emit_bwd_dkv_cdna_mfma_kernel(
            &mut out,
            mfma_cfg(FA2_BWD_DKV_D128_BF16_KERNEL_NAME, 8, Some(false), "#8"),
        );
        emit_bwd_dkv_cdna_mfma_kernel(
            &mut out,
            mfma_cfg(FA2_BWD_MAIN_BF16_KERNEL_NAME, 16, Some(false), "#1"),
        );
        emit_bwd_dq_cdna_mfma_kernel(
            &mut out,
            mfma_cfg(FA2_BWD_DQ_D128_BF16_KERNEL_NAME, 8, Some(false), "#1"),
        );
        emit_bwd_dq_cdna_mfma_kernel(
            &mut out,
            mfma_cfg(FA2_BWD_DQ_BF16_KERNEL_NAME, 16, Some(false), "#1"),
        );
    } else {
        emit_bwd_dkv_kernel(
            &mut out,
            FA2_BWD_DKV_D128_KERNEL_NAME,
            &log2_e,
            FA2_BWD_TILE_D128,
            barrier,
        );
        emit_bwd_dkv_kernel(&mut out, FA2_BWD_MAIN_KERNEL_NAME, &log2_e, FA2_BWD_BC, barrier);
        emit_bwd_dq_kernel(
            &mut out,
            FA2_BWD_DQ_D128_KERNEL_NAME,
            &log2_e,
            FA2_BWD_TILE_D128,
            barrier,
        );
        emit_bwd_dq_kernel(&mut out, FA2_BWD_DQ_KERNEL_NAME, &log2_e, FA2_BWD_BR, barrier);
    }
    emit_bwd_post_kernel(&mut out);
    if use_cdna_mfma {
        let mfma_cfg = |name, n_dt, fixed_dtype, fn_attr| CdnaMfmaEmitCfg {
            name,
            log2_e: &log2_e,
            n_dt,
            bf16_abi,
            barrier,
            fixed_dtype,
            fn_attr,
        };
        emit_fa2_fwd_train_cdna_mfma_kernel(
            &mut out,
            mfma_cfg(FA2_FWD_TRAIN_D128_KERNEL_NAME, 8, None, "#1"),
        );
        emit_fa2_fwd_train_cdna_mfma_kernel(
            &mut out,
            mfma_cfg(FA2_FWD_TRAIN_D256_KERNEL_NAME, 16, None, "#1"),
        );
        emit_fa2_fwd_train_cdna_mfma_kernel(
            &mut out,
            mfma_cfg(FA2_FWD_TRAIN_D128_BF16_KERNEL_NAME, 8, Some(false), "#1"),
        );
        emit_fa2_fwd_train_cdna_mfma_kernel(
            &mut out,
            mfma_cfg(FA2_FWD_TRAIN_D256_BF16_KERNEL_NAME, 16, Some(false), "#8"),
        );
    } else {
        emit_fa2_fwd_train_kernel(
            &mut out,
            FA2_FWD_TRAIN_D128_KERNEL_NAME,
            &log2_e,
            FA2_BWD_TILE_D128,
            barrier,
        );
        emit_fa2_fwd_train_kernel(&mut out, FA2_FWD_TRAIN_D256_KERNEL_NAME, &log2_e, FA2_BWD_BR, barrier);
    }
    emit_bwd_gqa_reduce_kernel(&mut out);

    let cpu = target.as_str();
    let unroll_cnt = if target.is_rdna() { 2 } else { 4 };
    let _ = writeln!(
        out,
        "attributes #0 = {{ nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}"
    );
    let _ = writeln!(
        out,
        "attributes #1 = {{ nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" \"amdgpu-waves-per-eu\"=\"1,4\" \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}"
    );
    if use_cdna_mfma {
        let _ = writeln!(
            out,
            "attributes #8 = {{ nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" \"amdgpu-waves-per-eu\"=\"2,4\" \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}"
        );
    }
    let _ = writeln!(
        out,
        "attributes #2 = {{ nocallback nofree nosync nounwind speculatable willreturn memory(none) }}\n\
         attributes #3 = {{ convergent nocallback nofree nounwind willreturn }}\n\
         attributes #4 = {{ convergent nocallback nofree nosync nounwind willreturn memory(none) }}\n\
         attributes #5 = {{ alwaysinline nocallback nofree nosync nounwind speculatable willreturn memory(none) \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" }}\n\
         attributes #6 = {{ alwaysinline nofree nosync nounwind willreturn \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" }}\n\
         attributes #7 = {{ alwaysinline convergent nocallback nofree nosync nounwind willreturn memory(none) \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" }}\n\
         !1 = distinct !{{!1, !2}}\n\
         !2 = !{{!\"llvm.loop.unroll.count\", i32 {unroll_cnt}}}"
    );
    out
}

fn emit_bwd_helpers(out: &mut String, target: IsaTarget, log2_e: &str) {
    let twenty = llvm_f32_hex(0x41A0_0000);
    let neg_one = llvm_f32_hex(0xBF80_0000);
    let two = llvm_f32_hex(0x4000_0000);
    let (step8_op, step4_op) = if target.is_rdna() {
        (
            "call i32 @llvm.amdgcn.ds.swizzle(i32 %i16, i32 8223)",
            "call i32 @llvm.amdgcn.ds.swizzle(i32 %i8, i32 4127)",
        )
    } else {
        (
            "call i32 @llvm.amdgcn.update.dpp.i32(i32 %i16, i32 %i16, i32 296, i32 15, i32 15, i1 true)",
            "call i32 @llvm.amdgcn.update.dpp.i32(i32 %i8, i32 %i8, i32 292, i32 15, i32 15, i1 true)",
        )
    };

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
         define internal float @__amda_bperm_sum16(float %v) #7 {{\n\
         entry:\n\
         \x20 %i16 = bitcast float %v to i32\n\
         \x20 %p8 = {step8_op}\n\
         \x20 %f8 = bitcast i32 %p8 to float\n\
         \x20 %s8 = fadd float %v, %f8\n\
         \x20 %i8 = bitcast float %s8 to i32\n\
         \x20 %p4 = {step4_op}\n\
         \x20 %f4 = bitcast i32 %p4 to float\n\
         \x20 %s4 = fadd float %s8, %f4\n\
         \x20 %i4 = bitcast float %s4 to i32\n\
         \x20 %p2 = call i32 @llvm.amdgcn.update.dpp.i32(i32 %i4, i32 %i4, i32 78, i32 15, i32 15, i1 true)\n\
         \x20 %f2 = bitcast i32 %p2 to float\n\
         \x20 %s2 = fadd float %s4, %f2\n\
         \x20 %i2 = bitcast float %s2 to i32\n\
         \x20 %p1 = call i32 @llvm.amdgcn.update.dpp.i32(i32 %i2, i32 %i2, i32 177, i32 15, i32 15, i1 true)\n\
         \x20 %f1 = bitcast i32 %p1 to float\n\
         \x20 %s1 = fadd float %s2, %f1\n\
         \x20 ret float %s1\n\
         }}\n\n\
         define internal float @__amda_bperm_sum32(float %v) #7 {{\n\
         entry:\n\
         \x20 %i0 = bitcast float %v to i32\n\
         \x20 %p16 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 16415)\n\
         \x20 %f16 = bitcast i32 %p16 to float\n\
         \x20 %s16 = fadd float %v, %f16\n\
         \x20 %s1 = call float @__amda_bperm_sum16(float %s16)\n\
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
             \x20 br i1 %ok_{s}, label %ld_{s}, label %join_{s}\n\n\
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

fn emit_bwd_prep_kernel(out: &mut String) {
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
         \x20 %tq64_v = zext i32 %total_q to i64\n\
         \x20 %do_rb_v1 = mul i64 %qg_v, %do_s1\n\
         \x20 %do_rb_v2 = mul i64 %hq64_v, %do_s2\n\
         \x20 %do_rb_v = add i64 %do_rb_v1, %do_rb_v2\n\
         \x20 %o_rb_v1 = mul i64 %qg_v, %o_s1\n\
         \x20 %o_rb_v2 = mul i64 %hq64_v, %o_s2\n\
         \x20 %o_rb_v = add i64 %o_rb_v1, %o_rb_v2\n\
         \x20 %d_idx_v1 = mul i64 %hq64_v, %tq64_v\n\
         \x20 %d_idx_v = add i64 %d_idx_v1, %qg_v\n\
         \x20 br label %row_resolved\n\n\
         bshd_q:\n\
         \x20 %rv_b = icmp ult i32 %sq, %seqlen_q_const\n\
         \x20 %b64_b = zext i32 %b to i64\n\
         \x20 %sq64_b = zext i32 %sq to i64\n\
         \x20 %hq64_b = zext i32 %hq to i64\n\
         \x20 %sqc64_b = zext i32 %seqlen_q_const to i64\n\
         \x20 %nhq64_b = zext i32 %num_heads_q to i64\n\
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
         \x20 br label %row_resolved\n\n\
         row_resolved:\n\
         \x20 %row_valid = phi i1 [ %rv_v, %varlen_q ], [ %rv_b, %bshd_q ]\n\
         \x20 %do_rb = phi i64 [ %do_rb_v, %varlen_q ], [ %do_rb_b, %bshd_q ]\n\
         \x20 %o_rb = phi i64 [ %o_rb_v, %varlen_q ], [ %o_rb_b, %bshd_q ]\n\
         \x20 %d_idx = phi i64 [ %d_idx_v, %varlen_q ], [ %d_idx_b, %bshd_q ]\n\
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

    out.push_str(
        "  %row_sum = call float @__amda_bperm_sum32(float %acc_7)\n\
         \x20 %is_l0 = icmp eq i32 %dlane, 0\n\
         \x20 %do_write = and i1 %row_valid, %is_l0\n\
         \x20 br i1 %do_write, label %st_d, label %exit\n\n\
         st_d:\n\
         \x20 %dp = getelementptr inbounds float, ptr addrspace(1) %d_ptr, i64 %d_idx\n\
         \x20 store float %row_sum, ptr addrspace(1) %dp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

/// Emits a zero-atomic `dK, dV` kernel for `tile_n = 16` (`head_dim <= 128`, `16` subgroups × `16`
/// `d`-lanes, padded `33 x <4 x float>` LDS stride) or `tile_n = 8` (`head_dim <= 256`, `8`
/// subgroups × `32` `d`-lanes, padded `65 x <4 x float>` LDS stride), with optional GQA-parallel
/// `(kv_tile, h_q, batch)` split into `dq_accum_ptr` when non-null.
fn emit_bwd_dkv_kernel(out: &mut String, name: &str, log2_e: &str, tile_n: u32, barrier: &str) {
    let dlanes = FA2_BWD_BLOCK_THREADS / tile_n;
    let dlane_shift = if tile_n == 16 { 4u32 } else { 5u32 };
    let dlane_mask = dlanes - 1;
    let tile_shift = if tile_n == 16 { 4u32 } else { 3u32 };
    let lds_v4_stride = if tile_n == 16 { 33u32 } else { 65u32 };
    let lds_v4_elems = tile_n * lds_v4_stride;
    let bperm_fn = if dlanes == 16 {
        "@__amda_bperm_sum16"
    } else {
        "@__amda_bperm_sum32"
    };
    let neg_128 = llvm_f32_hex(0xC300_0000);

    let _ = write!(
        out,
        "@{name}.lds_q = internal addrspace(3) global [{lds_v4_elems} x <4 x float>] undef, align 16\n\
         @{name}.lds_do = internal addrspace(3) global [{lds_v4_elems} x <4 x float>] undef, align 16\n\
         @{name}.lds_lse = internal addrspace(3) global [{tile_n} x float] undef, align 16\n\
         @{name}.lds_d = internal addrspace(3) global [{tile_n} x float] undef, align 16\n\n\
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
         \x20 %wgy = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wgz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wgz, %batch_offset\n\
         \x20 %sub = lshr i32 %tid, {dlane_shift}\n\
         \x20 %dlane = and i32 %tid, {dlane_mask}\n\
         \x20 %dbase = shl nuw i32 %dlane, 3\n\
         \x20 %k_tile_start = shl i32 %wgx, {tile_shift}\n\
         \x20 %k_col = add i32 %k_tile_start, %sub\n\
         \x20 %is_f16 = icmp eq i32 %dtype, 0\n\
         \x20 %gqa_ws_i = ptrtoint ptr addrspace(1) %dq_accum_ptr to i64\n\
         \x20 %is_gqa_split = icmp ne i64 %gqa_ws_i, 0\n\
         \x20 %gqa_ratio = udiv i32 %num_heads_q, %num_heads_kv\n\
         \x20 %hkv_sp = udiv i32 %wgy, %gqa_ratio\n\
         \x20 %hkv = select i1 %is_gqa_split, i32 %hkv_sp, i32 %wgy\n\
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
         \x20 %sub_stride = mul nuw i32 %sub, {lds_v4_stride}\n\
         \x20 %dl_hi = add nuw i32 %dlane, {dlanes}\n\
         \x20 %lq_idx_lo = add nuw i32 %sub_stride, %dlane\n\
         \x20 %lq_idx_hi = add nuw i32 %sub_stride, %dl_hi\n"
    );

    for s in 0..8u32 {
        let _ = write!(
            out,
            "  %k_{s} = extractelement <8 x float> %vk_vec, i32 {s}\n\
             \x20 %v_{s} = extractelement <8 x float> %vv_vec, i32 {s}\n"
        );
    }

    let _ = write!(
        out,
        "  %sq_zero = icmp eq i32 %seqlen_q_b, 0\n\
         \x20 br i1 %sq_zero, label %store_dk_dv_zero, label %calc_q_window\n\n\
         calc_q_window:\n\
         \x20 %kt_end_cand = add i32 %k_tile_start, {tile_n}\n\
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
         \x20 %hq_st_ns = mul i32 %hkv, %gqa_ratio\n\
         \x20 %hq_en_ns = add i32 %hq_st_ns, %gqa_ratio\n\
         \x20 %hq_en_sp = add nuw i32 %wgy, 1\n\
         \x20 %hq_start = select i1 %is_gqa_split, i32 %wgy, i32 %hq_st_ns\n\
         \x20 %hq_end = select i1 %is_gqa_split, i32 %hq_en_sp, i32 %hq_en_ns\n\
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
         \x20 %vdo_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %dout_ptr, i64 %do_rb, i32 %dbase, i32 %head_dim, i1 %q_ld_ok, i1 %is_f16)\n\
         \x20 %vq_lo = shufflevector <8 x float> %vq_vec, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
         \x20 %vq_hi = shufflevector <8 x float> %vq_vec, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %vdo_lo = shufflevector <8 x float> %vdo_vec, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
         \x20 %vdo_hi = shufflevector <8 x float> %vdo_vec, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %lq_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_q, i32 0, i32 %lq_idx_lo\n\
         \x20 %lq_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_q, i32 0, i32 %lq_idx_hi\n\
         \x20 store <4 x float> %vq_lo, ptr addrspace(3) %lq_p_lo, align 16\n\
         \x20 store <4 x float> %vq_hi, ptr addrspace(3) %lq_p_hi, align 16\n\
         \x20 %ldo_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_do, i32 0, i32 %lq_idx_lo\n\
         \x20 %ldo_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_do, i32 0, i32 %lq_idx_hi\n\
         \x20 store <4 x float> %vdo_lo, ptr addrspace(3) %ldo_p_lo, align 16\n\
         \x20 store <4 x float> %vdo_hi, ptr addrspace(3) %ldo_p_hi, align 16\n\
         \x20 %is_l0 = icmp eq i32 %dlane, 0\n\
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
         \x20 %llse_p = getelementptr inbounds [{tile_n} x float], ptr addrspace(3) @{name}.lds_lse, i32 0, i32 %sub\n\
         \x20 store float %lse_sv, ptr addrspace(3) %llse_p, align 4\n\
         \x20 %ld_p = getelementptr inbounds [{tile_n} x float], ptr addrspace(3) @{name}.lds_d, i32 0, i32 %sub\n\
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

    let _ = write!(
        out,
        "  %r_stride = mul nuw i32 %r, {lds_v4_stride}\n\
         \x20 %ridx_lo = add nuw i32 %r_stride, %dlane\n\
         \x20 %ridx_hi = add nuw i32 %r_stride, %dl_hi\n\
         \x20 %rq_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_q, i32 0, i32 %ridx_lo\n\
         \x20 %rq_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_q, i32 0, i32 %ridx_hi\n\
         \x20 %rq_lo = load <4 x float>, ptr addrspace(3) %rq_p_lo, align 16\n\
         \x20 %rq_hi = load <4 x float>, ptr addrspace(3) %rq_p_hi, align 16\n\
         \x20 %rdo_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_do, i32 0, i32 %ridx_lo\n\
         \x20 %rdo_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_do, i32 0, i32 %ridx_hi\n\
         \x20 %rdo_lo = load <4 x float>, ptr addrspace(3) %rdo_p_lo, align 16\n\
         \x20 %rdo_hi = load <4 x float>, ptr addrspace(3) %rdo_p_hi, align 16\n"
    );
    for s in 0..8u32 {
        let (vec_tag, lane) = if s < 4 { ("lo", s) } else { ("hi", s - 4) };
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
            "  %rq_{s} = extractelement <4 x float> %rq_{vec_tag}, i32 {lane}\n\
             \x20 %rdo_{s} = extractelement <4 x float> %rdo_{vec_tag}, i32 {lane}\n\
             \x20 %qk_p_{s} = call float @llvm.fma.f32(float %rq_{s}, float %k_{s}, float {qk_prev})\n\
             \x20 %dov_p_{s} = call float @llvm.fma.f32(float %rdo_{s}, float %v_{s}, float {dov_prev})\n"
        );
    }

    let _ = write!(
        out,
        "  %dot_qk = call float {bperm_fn}(float %qk_p_7)\n\
         \x20 %dot_dov = call float {bperm_fn}(float %dov_p_7)\n\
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
         \x20 %rlse_p = getelementptr inbounds [{tile_n} x float], ptr addrspace(3) @{name}.lds_lse, i32 0, i32 %r\n\
         \x20 %lse_r = load float, ptr addrspace(3) %rlse_p, align 4\n\
         \x20 %rd_p = getelementptr inbounds [{tile_n} x float], ptr addrspace(3) @{name}.lds_d, i32 0, i32 %r\n\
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
        "  br label %r_latch\n\n\
         r_latch:\n\
         \x20 %r_next = add nuw i32 %r, 1\n\
         \x20 %r_more = icmp ult i32 %r_next, {tile_n}\n\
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

    let _ = write!(
        out,
        "{barrier}\
         \x20 br label %qt_latch\n\n\
         qt_latch:\n\
         \x20 %qt_next = add i32 %q_tile_base, {tile_n}\n\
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
    out.push_str("  br i1 %k_valid, label %do_store_dk_dv, label %exit\n\n\
                  do_store_dk_dv:\n");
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
        "  br i1 %is_gqa_split, label %chk_gqa_ws, label %store_direct_dk_dv\n\n\
         chk_gqa_ws:\n\
         \x20 %d_in_gqa = icmp ult i32 %dbase, %head_dim\n\
         \x20 br i1 %d_in_gqa, label %do_store_gqa_ws, label %exit\n\n\
         do_store_gqa_ws:\n\
         \x20 %skc64_g = zext i32 %seqlen_k_const to i64\n\
         \x20 %kt_4d_0 = mul i64 %b64, %skc64_g\n\
         \x20 %kt_4d = add i64 %kt_4d_0, %kc64\n\
         \x20 %ktok = select i1 %is_vk, i64 %kg64, i64 %kt_4d\n\
         \x20 %hd_p7 = add nuw i32 %head_dim, 7\n\
         \x20 %nvec8 = lshr i32 %hd_p7, 3\n\
         \x20 %nvec8_64 = zext i32 %nvec8 to i64\n\
         \x20 %nvec4_64 = shl nuw i64 %nvec8_64, 1\n\
         \x20 %stride_hq_v4 = shl nuw i64 %nvec8_64, 2\n\
         \x20 %nhq64_g = zext i32 %num_heads_q to i64\n\
         \x20 %wgy64 = zext i32 %wgy to i64\n\
         \x20 %dl2 = shl nuw i32 %dlane, 1\n\
         \x20 %dl2_64 = zext i32 %dl2 to i64\n\
         \x20 %kt_nhq = mul i64 %ktok, %nhq64_g\n\
         \x20 %slot_g = add i64 %kt_nhq, %wgy64\n\
         \x20 %base_v4 = mul i64 %slot_g, %stride_hq_v4\n\
         \x20 %off_dk_lo = add i64 %base_v4, %dl2_64\n\
         \x20 %off_dk_hi = add i64 %off_dk_lo, 1\n\
         \x20 %off_dv_lo = add i64 %off_dk_lo, %nvec4_64\n\
         \x20 %off_dv_hi = add i64 %off_dv_lo, 1\n\
         \x20 %vdk_lo4 = shufflevector <8 x float> %vdk_7, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
         \x20 %vdk_hi4 = shufflevector <8 x float> %vdk_7, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %vdv_lo4 = shufflevector <8 x float> %vdv_7, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
         \x20 %vdv_hi4 = shufflevector <8 x float> %vdv_7, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %p_dk_lo = getelementptr inbounds <4 x float>, ptr addrspace(1) %dq_accum_ptr, i64 %off_dk_lo\n\
         \x20 %p_dk_hi = getelementptr inbounds <4 x float>, ptr addrspace(1) %dq_accum_ptr, i64 %off_dk_hi\n\
         \x20 %p_dv_lo = getelementptr inbounds <4 x float>, ptr addrspace(1) %dq_accum_ptr, i64 %off_dv_lo\n\
         \x20 %p_dv_hi = getelementptr inbounds <4 x float>, ptr addrspace(1) %dq_accum_ptr, i64 %off_dv_hi\n\
         \x20 store <4 x float> %vdk_lo4, ptr addrspace(1) %p_dk_lo, align 16\n\
         \x20 store <4 x float> %vdk_hi4, ptr addrspace(1) %p_dk_hi, align 16\n\
         \x20 store <4 x float> %vdv_lo4, ptr addrspace(1) %p_dv_lo, align 16\n\
         \x20 store <4 x float> %vdv_hi4, ptr addrspace(1) %p_dv_hi, align 16\n\
         \x20 br label %exit\n\n\
         store_direct_dk_dv:\n\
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
         \x20 %dv_rb = select i1 %is_vk, i64 %dv_rb_vk, i64 %dv_rb_4d\n\
         \x20 call void @__amda_store_vec8_or_tail(ptr addrspace(1) %dk_ptr, i64 %dk_rb, i32 %dbase, i32 %head_dim, <8 x float> %vdk_7, i1 %is_f16)\n\
         \x20 call void @__amda_store_vec8_or_tail(ptr addrspace(1) %dv_ptr, i64 %dv_rb, i32 %dbase, i32 %head_dim, <8 x float> %vdv_7, i1 %is_f16)\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

/// Emits a zero-atomic `dQ` kernel partitioned over `(q_tile, h_q, batch)` for `tile_n = 16`
/// (`head_dim <= 128`) or `tile_n = 8` (`head_dim <= 256`).
fn emit_bwd_dq_kernel(out: &mut String, name: &str, log2_e: &str, tile_n: u32, barrier: &str) {
    let dlanes = FA2_BWD_BLOCK_THREADS / tile_n;
    let dlane_shift = if tile_n == 16 { 4u32 } else { 5u32 };
    let dlane_mask = dlanes - 1;
    let tile_shift = if tile_n == 16 { 4u32 } else { 3u32 };
    let tile_n_m1 = tile_n - 1;
    let lds_v4_stride = if tile_n == 16 { 33u32 } else { 65u32 };
    let lds_v4_elems = tile_n * lds_v4_stride;
    let bperm_fn = if dlanes == 16 {
        "@__amda_bperm_sum16"
    } else {
        "@__amda_bperm_sum32"
    };
    let neg_128 = llvm_f32_hex(0xC300_0000);

    let _ = write!(
        out,
        "@{name}.lds_k = internal addrspace(3) global [{lds_v4_elems} x <4 x float>] undef, align 16\n\
         @{name}.lds_v = internal addrspace(3) global [{lds_v4_elems} x <4 x float>] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) %dout_ptr,\n\
         \x20 ptr addrspace(1) %q_ptr,\n\
         \x20 ptr addrspace(1) %k_ptr,\n\
         \x20 ptr addrspace(1) %v_ptr,\n\
         \x20 ptr addrspace(1) %lse_ptr,\n\
         \x20 ptr addrspace(1) %d_ptr,\n\
         \x20 ptr addrspace(1) %dq_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_q_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_k_ptr,\n\
         \x20 i64 %do_s0, i64 %do_s1, i64 %do_s2,\n\
         \x20 i64 %q_s0, i64 %q_s1, i64 %q_s2,\n\
         \x20 i64 %k_s0, i64 %k_s1, i64 %k_s2,\n\
         \x20 i64 %v_s0, i64 %v_s1, i64 %v_s2,\n\
         \x20 i64 %dq_s0, i64 %dq_s1, i64 %dq_s2,\n\
         \x20 i32 %batch_offset, i32 %total_q, i32 %seqlen_q_const, i32 %seqlen_k_const,\n\
         \x20 i32 %num_heads_q, i32 %num_heads_kv, i32 %head_dim,\n\
         \x20 float %softmax_scale, i32 %is_causal, i32 %window_left, i32 %window_right,\n\
         \x20 float %softcap, i32 %dtype) #1 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wgx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wgz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wgz, %batch_offset\n\
         \x20 %sub = lshr i32 %tid, {dlane_shift}\n\
         \x20 %dlane = and i32 %tid, {dlane_mask}\n\
         \x20 %dbase = shl nuw i32 %dlane, 3\n\
         \x20 %raw_q_tile = shl i32 %wgx, {tile_shift}\n\
         \x20 %is_f16 = icmp eq i32 %dtype, 0\n\
         \x20 %b64 = zext i32 %b to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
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
         \x20 %tile_oob = icmp uge i32 %raw_q_tile, %seqlen_q_b\n\
         \x20 br i1 %tile_oob, label %exit, label %k_resolve\n\n\
         k_resolve:\n\
         \x20 %sq_pad = add i32 %seqlen_q_b, {tile_n_m1}\n\
         \x20 %act_tiles = lshr i32 %sq_pad, {tile_shift}\n\
         \x20 %at_m1 = sub i32 %act_tiles, 1\n\
         \x20 %wgx_rev = sub i32 %at_m1, %wgx\n\
         \x20 %caus_nz = icmp ne i32 %is_causal, 0\n\
         \x20 %wgx_eff = select i1 %caus_nz, i32 %wgx_rev, i32 %wgx\n\
         \x20 %q_tile_start = shl i32 %wgx_eff, {tile_shift}\n\
         \x20 %q_row = add i32 %q_tile_start, %sub\n\
         \x20 %q_valid = icmp ult i32 %q_row, %seqlen_q_b\n\
         \x20 %qg32 = add i32 %q_start, %q_row\n\
         \x20 %qg64 = zext i32 %qg32 to i64\n\
         \x20 %qr64 = zext i32 %q_row to i64\n\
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
         \x20 %sk_zero = icmp eq i32 %seqlen_k_b, 0\n\
         \x20 br i1 %sk_zero, label %store_dq_zero, label %calc_k_window\n\n\
         calc_k_window:\n\
         \x20 %qt_end_cand = add i32 %q_tile_start, {tile_n}\n\
         \x20 %qt_end = call i32 @llvm.umin.i32(i32 %qt_end_cand, i32 %seqlen_q_b)\n\
         \x20 %i_max = sub i32 %qt_end, 1\n\
         \x20 %delta_sk_sq = sub i32 %seqlen_k_b, %seqlen_q_b\n\
         \x20 %eff_wr = select i1 %caus_nz, i32 0, i32 %window_right\n\
         \x20 %wl_ge0 = icmp sge i32 %window_left, 0\n\
         \x20 %km_t1 = add i32 %q_tile_start, %delta_sk_sq\n\
         \x20 %km_t2 = sub i32 %km_t1, %window_left\n\
         \x20 %km_clamped = call i32 @llvm.smax.i32(i32 %km_t2, i32 0)\n\
         \x20 %k_min = select i1 %wl_ge0, i32 %km_clamped, i32 0\n\
         \x20 %sk_m1 = sub i32 %seqlen_k_b, 1\n\
         \x20 %wr_ge0 = icmp sge i32 %eff_wr, 0\n\
         \x20 %kx_t1 = add i32 %i_max, %delta_sk_sq\n\
         \x20 %kx_t2 = add i32 %kx_t1, %eff_wr\n\
         \x20 %kx_clamped = call i32 @llvm.smin.i32(i32 %kx_t2, i32 %sk_m1)\n\
         \x20 %k_max = select i1 %wr_ge0, i32 %kx_clamped, i32 %sk_m1\n\
         \x20 %k_nonempty = icmp sle i32 %k_min, %k_max\n\
         \x20 br i1 %k_nonempty, label %load_q_regs, label %store_dq_zero\n\n\
         load_q_regs:\n\
         \x20 %center_i = add i32 %q_row, %delta_sk_sq\n\
         \x20 %cmin_raw = sub i32 %center_i, %window_left\n\
         \x20 %cmin_cl = call i32 @llvm.smax.i32(i32 %cmin_raw, i32 0)\n\
         \x20 %c_min = select i1 %wl_ge0, i32 %cmin_cl, i32 0\n\
         \x20 %cmax_raw = add i32 %center_i, %eff_wr\n\
         \x20 %cmax_cl = call i32 @llvm.smin.i32(i32 %cmax_raw, i32 %sk_m1)\n\
         \x20 %c_max = select i1 %wr_ge0, i32 %cmax_cl, i32 %sk_m1\n\
         \x20 %has_scap = fcmp ogt float %softcap, 0.0\n\
         \x20 %gqa_ratio = udiv i32 %num_heads_q, %num_heads_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_ratio\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %nhq64 = zext i32 %num_heads_q to i64\n\
         \x20 %tq64 = zext i32 %total_q to i64\n\
         \x20 %sqc64 = zext i32 %seqlen_q_const to i64\n\
         \x20 %q_v1 = mul i64 %qg64, %q_s1\n\
         \x20 %q_vh = mul i64 %hq64, %q_s2\n\
         \x20 %q_rb_vq = add i64 %q_v1, %q_vh\n\
         \x20 %q_b0 = mul i64 %b64, %q_s0\n\
         \x20 %q_b1 = mul i64 %qr64, %q_s1\n\
         \x20 %q_b01 = add i64 %q_b0, %q_b1\n\
         \x20 %q_rb_4d = add i64 %q_b01, %q_vh\n\
         \x20 %q_rb = select i1 %is_vq, i64 %q_rb_vq, i64 %q_rb_4d\n\
         \x20 %do_v1 = mul i64 %qg64, %do_s1\n\
         \x20 %do_vh = mul i64 %hq64, %do_s2\n\
         \x20 %do_rb_vq = add i64 %do_v1, %do_vh\n\
         \x20 %do_b0 = mul i64 %b64, %do_s0\n\
         \x20 %do_b1 = mul i64 %qr64, %do_s1\n\
         \x20 %do_b01 = add i64 %do_b0, %do_b1\n\
         \x20 %do_rb_4d = add i64 %do_b01, %do_vh\n\
         \x20 %do_rb = select i1 %is_vq, i64 %do_rb_vq, i64 %do_rb_4d\n\
         \x20 %lse_v1 = mul i64 %hq64, %tq64\n\
         \x20 %lse_idx_vq = add i64 %lse_v1, %qg64\n\
         \x20 %lse_b0 = mul i64 %b64, %nhq64\n\
         \x20 %lse_b1 = add i64 %lse_b0, %hq64\n\
         \x20 %lse_b2 = mul i64 %lse_b1, %sqc64\n\
         \x20 %lse_idx_4d = add i64 %lse_b2, %qr64\n\
         \x20 %lse_idx = select i1 %is_vq, i64 %lse_idx_vq, i64 %lse_idx_4d\n\
         \x20 %vq_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %q_ptr, i64 %q_rb, i32 %dbase, i32 %head_dim, i1 %q_valid, i1 %is_f16)\n\
         \x20 %vdo_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %dout_ptr, i64 %do_rb, i32 %dbase, i32 %head_dim, i1 %q_valid, i1 %is_f16)\n\
         \x20 %sub_stride = mul nuw i32 %sub, {lds_v4_stride}\n\
         \x20 %dl_hi = add nuw i32 %dlane, {dlanes}\n\
         \x20 %lk_idx_lo = add nuw i32 %sub_stride, %dlane\n\
         \x20 %lk_idx_hi = add nuw i32 %sub_stride, %dl_hi\n"
    );

    for s in 0..8u32 {
        let _ = write!(
            out,
            "  %q_{s} = extractelement <8 x float> %vq_vec, i32 {s}\n\
             \x20 %do_{s} = extractelement <8 x float> %vdo_vec, i32 {s}\n"
        );
    }

    let _ = write!(
        out,
        "  br i1 %q_valid, label %do_ld_lsed, label %zero_ld_lsed\n\n\
         do_ld_lsed:\n\
         \x20 %lse_gp = getelementptr inbounds float, ptr addrspace(1) %lse_ptr, i64 %lse_idx\n\
         \x20 %lse_gv = load float, ptr addrspace(1) %lse_gp, align 4\n\
         \x20 %d_gp = getelementptr inbounds float, ptr addrspace(1) %d_ptr, i64 %lse_idx\n\
         \x20 %d_gv = load float, ptr addrspace(1) %d_gp, align 4\n\
         \x20 br label %lsed_ready\n\n\
         zero_ld_lsed:\n\
         \x20 br label %lsed_ready\n\n\
         lsed_ready:\n\
         \x20 %lse_i = phi float [ %lse_gv, %do_ld_lsed ], [ 0.0, %zero_ld_lsed ]\n\
         \x20 %d_i = phi float [ %d_gv, %do_ld_lsed ], [ 0.0, %zero_ld_lsed ]\n\
         \x20 br label %kt_loop\n\n\
         kt_loop:\n\
         \x20 %k_tile_base = phi i32 [ %k_min, %lsed_ready ], [ %kt_next, %kt_latch ]\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dq_kt_{s} = phi float [ 0.0, %lsed_ready ], [ %dq_cdone_{s}, %kt_latch ]"
        );
    }

    let _ = write!(
        out,
        "  %k_col_ld = add i32 %k_tile_base, %sub\n\
         \x20 %k_ld_ok = icmp sle i32 %k_col_ld, %k_max\n\
         \x20 %kg_ld32 = add i32 %k_start, %k_col_ld\n\
         \x20 %kg_ld64 = zext i32 %kg_ld32 to i64\n\
         \x20 %kc_ld64 = zext i32 %k_col_ld to i64\n\
         \x20 %k_v1 = mul i64 %kg_ld64, %k_s1\n\
         \x20 %k_vh = mul i64 %hkv64, %k_s2\n\
         \x20 %k_rb_vk = add i64 %k_v1, %k_vh\n\
         \x20 %k_b0 = mul i64 %b64, %k_s0\n\
         \x20 %k_b1 = mul i64 %kc_ld64, %k_s1\n\
         \x20 %k_b01 = add i64 %k_b0, %k_b1\n\
         \x20 %k_rb_4d = add i64 %k_b01, %k_vh\n\
         \x20 %k_rb = select i1 %is_vk, i64 %k_rb_vk, i64 %k_rb_4d\n\
         \x20 %v_v1 = mul i64 %kg_ld64, %v_s1\n\
         \x20 %v_vh = mul i64 %hkv64, %v_s2\n\
         \x20 %v_rb_vk = add i64 %v_v1, %v_vh\n\
         \x20 %v_b0 = mul i64 %b64, %v_s0\n\
         \x20 %v_b1 = mul i64 %kc_ld64, %v_s1\n\
         \x20 %v_b01 = add i64 %v_b0, %v_b1\n\
         \x20 %v_rb_4d = add i64 %v_b01, %v_vh\n\
         \x20 %v_rb = select i1 %is_vk, i64 %v_rb_vk, i64 %v_rb_4d\n\
         \x20 %vk_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %k_ptr, i64 %k_rb, i32 %dbase, i32 %head_dim, i1 %k_ld_ok, i1 %is_f16)\n\
         \x20 %vv_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %v_ptr, i64 %v_rb, i32 %dbase, i32 %head_dim, i1 %k_ld_ok, i1 %is_f16)\n\
         \x20 %vk_lo = shufflevector <8 x float> %vk_vec, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
         \x20 %vk_hi = shufflevector <8 x float> %vk_vec, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %vv_lo = shufflevector <8 x float> %vv_vec, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
         \x20 %vv_hi = shufflevector <8 x float> %vv_vec, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %lk_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %lk_idx_lo\n\
         \x20 %lk_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %lk_idx_hi\n\
         \x20 store <4 x float> %vk_lo, ptr addrspace(3) %lk_p_lo, align 16\n\
         \x20 store <4 x float> %vk_hi, ptr addrspace(3) %lk_p_hi, align 16\n\
         \x20 %lv_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_v, i32 0, i32 %lk_idx_lo\n\
         \x20 %lv_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_v, i32 0, i32 %lk_idx_hi\n\
         \x20 store <4 x float> %vv_lo, ptr addrspace(3) %lv_p_lo, align 16\n\
         \x20 store <4 x float> %vv_hi, ptr addrspace(3) %lv_p_hi, align 16\n\
         {barrier}\
         \x20 br label %c_loop\n\n\
         c_loop:\n\
         \x20 %c = phi i32 [ 0, %kt_loop ], [ %c_next, %c_latch ]\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dq_c_{s} = phi float [ %dq_kt_{s}, %kt_loop ], [ %dq_cn_{s}, %c_latch ]"
        );
    }

    let _ = write!(
        out,
        "  %c_stride = mul nuw i32 %c, {lds_v4_stride}\n\
         \x20 %cidx_lo = add nuw i32 %c_stride, %dlane\n\
         \x20 %cidx_hi = add nuw i32 %c_stride, %dl_hi\n\
         \x20 %rk_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %cidx_lo\n\
         \x20 %rk_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %cidx_hi\n\
         \x20 %rk_lo = load <4 x float>, ptr addrspace(3) %rk_p_lo, align 16\n\
         \x20 %rk_hi = load <4 x float>, ptr addrspace(3) %rk_p_hi, align 16\n\
         \x20 %rv_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_v, i32 0, i32 %cidx_lo\n\
         \x20 %rv_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_v, i32 0, i32 %cidx_hi\n\
         \x20 %rv_lo = load <4 x float>, ptr addrspace(3) %rv_p_lo, align 16\n\
         \x20 %rv_hi = load <4 x float>, ptr addrspace(3) %rv_p_hi, align 16\n"
    );
    for s in 0..8u32 {
        let (vec_tag, lane) = if s < 4 { ("lo", s) } else { ("hi", s - 4) };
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
            "  %rk_{s} = extractelement <4 x float> %rk_{vec_tag}, i32 {lane}\n\
             \x20 %rv_{s} = extractelement <4 x float> %rv_{vec_tag}, i32 {lane}\n\
             \x20 %qk_p_{s} = call float @llvm.fma.f32(float %q_{s}, float %rk_{s}, float {qk_prev})\n\
             \x20 %dov_p_{s} = call float @llvm.fma.f32(float %do_{s}, float %rv_{s}, float {dov_prev})\n"
        );
    }

    let _ = write!(
        out,
        "  %dot_qk = call float {bperm_fn}(float %qk_p_7)\n\
         \x20 %dot_dov = call float {bperm_fn}(float %dov_p_7)\n\
         \x20 %j_col = add i32 %k_tile_base, %c\n\
         \x20 %j_ok = icmp sle i32 %j_col, %k_max\n\
         \x20 %ge_cmin = icmp sge i32 %j_col, %c_min\n\
         \x20 %le_cmax = icmp sle i32 %j_col, %c_max\n\
         \x20 %in_win = and i1 %ge_cmin, %le_cmax\n\
         \x20 %qj_ok = and i1 %q_valid, %j_ok\n\
         \x20 %valid_ij = and i1 %qj_ok, %in_win\n\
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
         \x20 %lse_safe = select i1 %valid_ij, float %lse_i, float 0.0\n\
         \x20 %d_safe = select i1 %valid_ij, float %d_i, float 0.0\n\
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
        let _ = writeln!(
            out,
            "  %dq_cn_{s} = call float @llvm.fma.f32(float %ds_ij, float %rk_{s}, float %dq_c_{s})"
        );
    }

    let _ = write!(
        out,
        "  br label %c_latch\n\n\
         c_latch:\n\
         \x20 %c_next = add nuw i32 %c, 1\n\
         \x20 %c_more = icmp ult i32 %c_next, {tile_n}\n\
         \x20 br i1 %c_more, label %c_loop, label %c_done, !llvm.loop !1\n\n\
         c_done:\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(out, "  %dq_cdone_{s} = phi float [ %dq_cn_{s}, %c_latch ]");
    }

    let _ = write!(
        out,
        "{barrier}\
         \x20 br label %kt_latch\n\n\
         kt_latch:\n\
         \x20 %kt_next = add i32 %k_tile_base, {tile_n}\n\
         \x20 %kt_more = icmp sle i32 %kt_next, %k_max\n\
         \x20 br i1 %kt_more, label %kt_loop, label %store_dq_done\n\n\
         store_dq_zero:\n\
         \x20 br label %store_dq\n\n\
         store_dq_done:\n\
         \x20 br label %store_dq\n\n\
         store_dq:\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dq_fin_{s} = phi float [ 0.0, %store_dq_zero ], [ %dq_cdone_{s}, %store_dq_done ]"
        );
    }
    out.push_str(
        "  br i1 %q_valid, label %do_store_dq, label %exit\n\n\
         do_store_dq:\n\
         \x20 %dq_v1 = mul i64 %qg64, %dq_s1\n\
         \x20 %dq_vh = mul i64 %hq64, %dq_s2\n\
         \x20 %dq_rb_vq = add i64 %dq_v1, %dq_vh\n\
         \x20 %dq_b0 = mul i64 %b64, %dq_s0\n\
         \x20 %dq_b1 = mul i64 %qr64, %dq_s1\n\
         \x20 %dq_b01 = add i64 %dq_b0, %dq_b1\n\
         \x20 %dq_rb_4d = add i64 %dq_b01, %dq_vh\n\
         \x20 %dq_rb = select i1 %is_vq, i64 %dq_rb_vq, i64 %dq_rb_4d\n",
    );
    for s in 0..8u32 {
        let prev_dq = if s == 0 {
            "undef".to_owned()
        } else {
            format!("%vdq_{}", s - 1)
        };
        let _ = writeln!(
            out,
            "  %vdq_{s} = insertelement <8 x float> {prev_dq}, float %dq_fin_{s}, i32 {s}"
        );
    }
    out.push_str(
        "  call void @__amda_store_vec8_or_tail(ptr addrspace(1) %dq_ptr, i64 %dq_rb, i32 %dbase, i32 %head_dim, <8 x float> %vdq_7, i1 %is_f16)\n\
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

fn emit_fa2_fwd_train_kernel(
    out: &mut String,
    name: &str,
    log2_e: &str,
    tile_n: u32,
    barrier: &str,
) {
    let dlanes = FA2_BWD_BLOCK_THREADS / tile_n;
    let dlane_shift = if tile_n == 16 { 4u32 } else { 5u32 };
    let dlane_mask = dlanes - 1;
    let tile_shift = if tile_n == 16 { 4u32 } else { 3u32 };
    let tile_n_m1 = tile_n - 1;
    let lds_v4_stride = if tile_n == 16 { 33u32 } else { 65u32 };
    let lds_v4_elems = tile_n * lds_v4_stride;
    let bperm_fn = if dlanes == 16 {
        "@__amda_bperm_sum16"
    } else {
        "@__amda_bperm_sum32"
    };
    let neg_init = llvm_f32_hex(0xF19D_F47C);
    let neg_128 = llvm_f32_hex(0xC300_0000);
    let pos_inf = llvm_f32_hex(0x7F80_0000);
    let ln_2 = llvm_f32_hex(0x3F31_7218);

    let _ = write!(
        out,
        "@{name}.lds_k = internal addrspace(3) global [{lds_v4_elems} x <4 x float>] undef, align 16\n\
         @{name}.lds_v = internal addrspace(3) global [{lds_v4_elems} x <4 x float>] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) %q_ptr,\n\
         \x20 ptr addrspace(1) %k_ptr,\n\
         \x20 ptr addrspace(1) %v_ptr,\n\
         \x20 ptr addrspace(1) %out_ptr,\n\
         \x20 ptr addrspace(1) %lse_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_q_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_k_ptr,\n\
         \x20 i64 %q_s0, i64 %q_s1, i64 %q_s2,\n\
         \x20 i64 %k_s0, i64 %k_s1, i64 %k_s2,\n\
         \x20 i64 %v_s0, i64 %v_s1, i64 %v_s2,\n\
         \x20 i64 %o_s0, i64 %o_s1, i64 %o_s2,\n\
         \x20 i32 %batch_offset, i32 %total_q, i32 %seqlen_q_const, i32 %seqlen_k_const,\n\
         \x20 i32 %num_heads_q, i32 %num_heads_kv, i32 %head_dim,\n\
         \x20 float %softmax_scale, i32 %is_causal, i32 %window_left, i32 %window_right,\n\
         \x20 float %softcap, i32 %dtype) #1 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wgx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wgz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wgz, %batch_offset\n\
         \x20 %sub = lshr i32 %tid, {dlane_shift}\n\
         \x20 %dlane = and i32 %tid, {dlane_mask}\n\
         \x20 %dbase = shl nuw i32 %dlane, 3\n\
         \x20 %raw_q_tile = shl i32 %wgx, {tile_shift}\n\
         \x20 %is_f16 = icmp eq i32 %dtype, 0\n\
         \x20 %b64 = zext i32 %b to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %nhq64 = zext i32 %num_heads_q to i64\n\
         \x20 %tq64 = zext i32 %total_q to i64\n\
         \x20 %sqc64 = zext i32 %seqlen_q_const to i64\n\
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
         \x20 %tile_oob = icmp uge i32 %raw_q_tile, %seqlen_q_b\n\
         \x20 br i1 %tile_oob, label %exit, label %k_resolve\n\n\
         k_resolve:\n\
         \x20 %sq_pad = add i32 %seqlen_q_b, {tile_n_m1}\n\
         \x20 %act_tiles = lshr i32 %sq_pad, {tile_shift}\n\
         \x20 %at_m1 = sub i32 %act_tiles, 1\n\
         \x20 %wgx_rev = sub i32 %at_m1, %wgx\n\
         \x20 %caus_nz = icmp ne i32 %is_causal, 0\n\
         \x20 %wgx_eff = select i1 %caus_nz, i32 %wgx_rev, i32 %wgx\n\
         \x20 %q_tile_start = shl i32 %wgx_eff, {tile_shift}\n\
         \x20 %q_row = add i32 %q_tile_start, %sub\n\
         \x20 %q_valid = icmp ult i32 %q_row, %seqlen_q_b\n\
         \x20 %qg32 = add i32 %q_start, %q_row\n\
         \x20 %qg64 = zext i32 %qg32 to i64\n\
         \x20 %qr64 = zext i32 %q_row to i64\n\
         \x20 %lse_v1 = mul i64 %hq64, %tq64\n\
         \x20 %lse_idx_vq = add i64 %lse_v1, %qg64\n\
         \x20 %lse_b0 = mul i64 %b64, %nhq64\n\
         \x20 %lse_b1 = add i64 %lse_b0, %hq64\n\
         \x20 %lse_b2 = mul i64 %lse_b1, %sqc64\n\
         \x20 %lse_idx_4d = add i64 %lse_b2, %qr64\n\
         \x20 %lse_idx = select i1 %is_vq, i64 %lse_idx_vq, i64 %lse_idx_4d\n\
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
         \x20 %sk_zero = icmp eq i32 %seqlen_k_b, 0\n\
         \x20 br i1 %sk_zero, label %store_out_zero, label %calc_k_window\n\n\
         calc_k_window:\n\
         \x20 %qt_end_cand = add i32 %q_tile_start, {tile_n}\n\
         \x20 %qt_end = call i32 @llvm.umin.i32(i32 %qt_end_cand, i32 %seqlen_q_b)\n\
         \x20 %i_max = sub i32 %qt_end, 1\n\
         \x20 %delta_sk_sq = sub i32 %seqlen_k_b, %seqlen_q_b\n\
         \x20 %eff_wr = select i1 %caus_nz, i32 0, i32 %window_right\n\
         \x20 %wl_ge0 = icmp sge i32 %window_left, 0\n\
         \x20 %km_t1 = add i32 %q_tile_start, %delta_sk_sq\n\
         \x20 %km_t2 = sub i32 %km_t1, %window_left\n\
         \x20 %km_clamped = call i32 @llvm.smax.i32(i32 %km_t2, i32 0)\n\
         \x20 %k_min = select i1 %wl_ge0, i32 %km_clamped, i32 0\n\
         \x20 %sk_m1 = sub i32 %seqlen_k_b, 1\n\
         \x20 %wr_ge0 = icmp sge i32 %eff_wr, 0\n\
         \x20 %kx_t1 = add i32 %i_max, %delta_sk_sq\n\
         \x20 %kx_t2 = add i32 %kx_t1, %eff_wr\n\
         \x20 %kx_clamped = call i32 @llvm.smin.i32(i32 %kx_t2, i32 %sk_m1)\n\
         \x20 %k_max = select i1 %wr_ge0, i32 %kx_clamped, i32 %sk_m1\n\
         \x20 %k_nonempty = icmp sle i32 %k_min, %k_max\n\
         \x20 br i1 %k_nonempty, label %load_q_regs, label %store_out_zero\n\n\
         load_q_regs:\n\
         \x20 %center_i = add i32 %q_row, %delta_sk_sq\n\
         \x20 %cmin_raw = sub i32 %center_i, %window_left\n\
         \x20 %cmin_cl = call i32 @llvm.smax.i32(i32 %cmin_raw, i32 0)\n\
         \x20 %c_min = select i1 %wl_ge0, i32 %cmin_cl, i32 0\n\
         \x20 %cmax_raw = add i32 %center_i, %eff_wr\n\
         \x20 %cmax_cl = call i32 @llvm.smin.i32(i32 %cmax_raw, i32 %sk_m1)\n\
         \x20 %c_max = select i1 %wr_ge0, i32 %cmax_cl, i32 %sk_m1\n\
         \x20 %has_scap = fcmp ogt float %softcap, 0.0\n\
         \x20 %gqa_ratio = udiv i32 %num_heads_q, %num_heads_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_ratio\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %q_v1 = mul i64 %qg64, %q_s1\n\
         \x20 %q_vh = mul i64 %hq64, %q_s2\n\
         \x20 %q_rb_vq = add i64 %q_v1, %q_vh\n\
         \x20 %q_b0 = mul i64 %b64, %q_s0\n\
         \x20 %q_b1 = mul i64 %qr64, %q_s1\n\
         \x20 %q_b01 = add i64 %q_b0, %q_b1\n\
         \x20 %q_rb_4d = add i64 %q_b01, %q_vh\n\
         \x20 %q_rb = select i1 %is_vq, i64 %q_rb_vq, i64 %q_rb_4d\n\
         \x20 %vq_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %q_ptr, i64 %q_rb, i32 %dbase, i32 %head_dim, i1 %q_valid, i1 %is_f16)\n\
         \x20 %sub_stride = mul nuw i32 %sub, {lds_v4_stride}\n\
         \x20 %dl_hi = add nuw i32 %dlane, {dlanes}\n\
         \x20 %lk_idx_lo = add nuw i32 %sub_stride, %dlane\n\
         \x20 %lk_idx_hi = add nuw i32 %sub_stride, %dl_hi\n"
    );

    for s in 0..8u32 {
        let _ = writeln!(out, "  %q_{s} = extractelement <8 x float> %vq_vec, i32 {s}");
    }

    let _ = write!(
        out,
        "  br label %kt_loop\n\n\
         kt_loop:\n\
         \x20 %k_tile_base = phi i32 [ %k_min, %load_q_regs ], [ %kt_next, %kt_latch ]\n\
         \x20 %m_kt = phi float [ {neg_init}, %load_q_regs ], [ %m_cdone, %kt_latch ]\n\
         \x20 %l_kt = phi float [ 0.0, %load_q_regs ], [ %l_cdone, %kt_latch ]\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %o_kt_{s} = phi float [ 0.0, %load_q_regs ], [ %o_cdone_{s}, %kt_latch ]"
        );
    }

    let _ = write!(
        out,
        "  %k_col_ld = add i32 %k_tile_base, %sub\n\
         \x20 %k_ld_ok = icmp sle i32 %k_col_ld, %k_max\n\
         \x20 %kg_ld32 = add i32 %k_start, %k_col_ld\n\
         \x20 %kg_ld64 = zext i32 %kg_ld32 to i64\n\
         \x20 %kc_ld64 = zext i32 %k_col_ld to i64\n\
         \x20 %k_v1 = mul i64 %kg_ld64, %k_s1\n\
         \x20 %k_vh = mul i64 %hkv64, %k_s2\n\
         \x20 %k_rb_vk = add i64 %k_v1, %k_vh\n\
         \x20 %k_b0 = mul i64 %b64, %k_s0\n\
         \x20 %k_b1 = mul i64 %kc_ld64, %k_s1\n\
         \x20 %k_b01 = add i64 %k_b0, %k_b1\n\
         \x20 %k_rb_4d = add i64 %k_b01, %k_vh\n\
         \x20 %k_rb = select i1 %is_vk, i64 %k_rb_vk, i64 %k_rb_4d\n\
         \x20 %v_v1 = mul i64 %kg_ld64, %v_s1\n\
         \x20 %v_vh = mul i64 %hkv64, %v_s2\n\
         \x20 %v_rb_vk = add i64 %v_v1, %v_vh\n\
         \x20 %v_b0 = mul i64 %b64, %v_s0\n\
         \x20 %v_b1 = mul i64 %kc_ld64, %v_s1\n\
         \x20 %v_b01 = add i64 %v_b0, %v_b1\n\
         \x20 %v_rb_4d = add i64 %v_b01, %v_vh\n\
         \x20 %v_rb = select i1 %is_vk, i64 %v_rb_vk, i64 %v_rb_4d\n\
         \x20 %vk_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %k_ptr, i64 %k_rb, i32 %dbase, i32 %head_dim, i1 %k_ld_ok, i1 %is_f16)\n\
         \x20 %vv_vec = call <8 x float> @__amda_load_vec8_or_tail(ptr addrspace(1) %v_ptr, i64 %v_rb, i32 %dbase, i32 %head_dim, i1 %k_ld_ok, i1 %is_f16)\n\
         \x20 %vk_lo = shufflevector <8 x float> %vk_vec, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
         \x20 %vk_hi = shufflevector <8 x float> %vk_vec, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %vv_lo = shufflevector <8 x float> %vv_vec, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
         \x20 %vv_hi = shufflevector <8 x float> %vv_vec, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %lk_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %lk_idx_lo\n\
         \x20 %lk_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %lk_idx_hi\n\
         \x20 store <4 x float> %vk_lo, ptr addrspace(3) %lk_p_lo, align 16\n\
         \x20 store <4 x float> %vk_hi, ptr addrspace(3) %lk_p_hi, align 16\n\
         \x20 %lv_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_v, i32 0, i32 %lk_idx_lo\n\
         \x20 %lv_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_v, i32 0, i32 %lk_idx_hi\n\
         \x20 store <4 x float> %vv_lo, ptr addrspace(3) %lv_p_lo, align 16\n\
         \x20 store <4 x float> %vv_hi, ptr addrspace(3) %lv_p_hi, align 16\n\
         {barrier}\
         \x20 br label %c_loop\n\n\
         c_loop:\n\
         \x20 %c = phi i32 [ 0, %kt_loop ], [ %c_next, %c_latch ]\n\
         \x20 %m_c = phi float [ %m_kt, %kt_loop ], [ %m_cn, %c_latch ]\n\
         \x20 %l_c = phi float [ %l_kt, %kt_loop ], [ %l_cn, %c_latch ]\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %o_c_{s} = phi float [ %o_kt_{s}, %kt_loop ], [ %o_cn_{s}, %c_latch ]"
        );
    }

    let _ = write!(
        out,
        "  %c_stride = mul nuw i32 %c, {lds_v4_stride}\n\
         \x20 %cidx_lo = add nuw i32 %c_stride, %dlane\n\
         \x20 %cidx_hi = add nuw i32 %c_stride, %dl_hi\n\
         \x20 %rk_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %cidx_lo\n\
         \x20 %rk_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_k, i32 0, i32 %cidx_hi\n\
         \x20 %rk_lo = load <4 x float>, ptr addrspace(3) %rk_p_lo, align 16\n\
         \x20 %rk_hi = load <4 x float>, ptr addrspace(3) %rk_p_hi, align 16\n\
         \x20 %rv_p_lo = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_v, i32 0, i32 %cidx_lo\n\
         \x20 %rv_p_hi = getelementptr inbounds [{lds_v4_elems} x <4 x float>], ptr addrspace(3) @{name}.lds_v, i32 0, i32 %cidx_hi\n\
         \x20 %rv_lo = load <4 x float>, ptr addrspace(3) %rv_p_lo, align 16\n\
         \x20 %rv_hi = load <4 x float>, ptr addrspace(3) %rv_p_hi, align 16\n"
    );
    for s in 0..8u32 {
        let (vec_tag, lane) = if s < 4 { ("lo", s) } else { ("hi", s - 4) };
        let qk_prev = if s == 0 {
            "0.0".to_owned()
        } else {
            format!("%qk_p_{}", s - 1)
        };
        let _ = write!(
            out,
            "  %rk_{s} = extractelement <4 x float> %rk_{vec_tag}, i32 {lane}\n\
             \x20 %rv_{s} = extractelement <4 x float> %rv_{vec_tag}, i32 {lane}\n\
             \x20 %qk_p_{s} = call float @llvm.fma.f32(float %q_{s}, float %rk_{s}, float {qk_prev})\n"
        );
    }

    let _ = write!(
        out,
        "  %dot_qk = call float {bperm_fn}(float %qk_p_7)\n\
         \x20 %j_col = add i32 %k_tile_base, %c\n\
         \x20 %j_ok = icmp sle i32 %j_col, %k_max\n\
         \x20 %ge_cmin = icmp sge i32 %j_col, %c_min\n\
         \x20 %le_cmax = icmp sle i32 %j_col, %c_max\n\
         \x20 %in_win = and i1 %ge_cmin, %le_cmax\n\
         \x20 %qj_ok = and i1 %q_valid, %j_ok\n\
         \x20 %valid_ij = and i1 %qj_ok, %in_win\n\
         \x20 %u_ij = fmul float %dot_qk, %softmax_scale\n\
         \x20 br i1 %has_scap, label %apply_scap, label %no_scap\n\n\
         apply_scap:\n\
         \x20 %sc_arg = fdiv float %u_ij, %softcap\n\
         \x20 %t_ij = call float @__amda_tanh_f32(float %sc_arg)\n\
         \x20 %s_cap = fmul float %t_ij, %softcap\n\
         \x20 br label %score_done\n\n\
         no_scap:\n\
         \x20 br label %score_done\n\n\
         score_done:\n\
         \x20 %s_ij = phi float [ %s_cap, %apply_scap ], [ %u_ij, %no_scap ]\n\
         \x20 %m_cand = call float @llvm.maxnum.f32(float %m_c, float %s_ij)\n\
         \x20 %m_cn = select i1 %valid_ij, float %m_cand, float %m_c\n\
         \x20 %mdiff_raw = fsub float %m_c, %m_cn\n\
         \x20 %mdiff_safe = select i1 %valid_ij, float %mdiff_raw, float 0.0\n\
         \x20 %mdiff_lg2 = fmul float %mdiff_safe, {log2_e}\n\
         \x20 %alpha_exp = call float @llvm.exp2.f32(float %mdiff_lg2)\n\
         \x20 %alpha = select i1 %valid_ij, float %alpha_exp, float 1.0\n\
         \x20 %sdiff_raw = fsub float %s_ij, %m_cn\n\
         \x20 %sdiff_safe = select i1 %valid_ij, float %sdiff_raw, float {neg_128}\n\
         \x20 %sdiff_lg2 = fmul float %sdiff_safe, {log2_e}\n\
         \x20 %p_exp = call float @llvm.exp2.f32(float %sdiff_lg2)\n\
         \x20 %p_ij = select i1 %valid_ij, float %p_exp, float 0.0\n\
         \x20 %l_scaled = fmul float %l_c, %alpha\n\
         \x20 %l_cn = fadd float %l_scaled, %p_ij\n"
    );

    for s in 0..8u32 {
        let _ = write!(
            out,
            "  %o_sc_{s} = fmul float %o_c_{s}, %alpha\n\
             \x20 %o_cn_{s} = call float @llvm.fma.f32(float %p_ij, float %rv_{s}, float %o_sc_{s})\n"
        );
    }

    let _ = write!(
        out,
        "  br label %c_latch\n\n\
         c_latch:\n\
         \x20 %c_next = add nuw i32 %c, 1\n\
         \x20 %c_more = icmp ult i32 %c_next, {tile_n}\n\
         \x20 br i1 %c_more, label %c_loop, label %c_done, !llvm.loop !1\n\n\
         c_done:\n\
         \x20 %m_cdone = phi float [ %m_cn, %c_latch ]\n\
         \x20 %l_cdone = phi float [ %l_cn, %c_latch ]\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(out, "  %o_cdone_{s} = phi float [ %o_cn_{s}, %c_latch ]");
    }

    let _ = write!(
        out,
        "{barrier}\
         \x20 br label %kt_latch\n\n\
         kt_latch:\n\
         \x20 %kt_next = add i32 %k_tile_base, {tile_n}\n\
         \x20 %kt_more = icmp sle i32 %kt_next, %k_max\n\
         \x20 br i1 %kt_more, label %kt_loop, label %store_out_done\n\n\
         store_out_zero:\n\
         \x20 br label %store_out\n\n\
         store_out_done:\n\
         \x20 br label %store_out\n\n\
         store_out:\n\
         \x20 %m_fin = phi float [ {neg_init}, %store_out_zero ], [ %m_cdone, %store_out_done ]\n\
         \x20 %l_fin = phi float [ 0.0, %store_out_zero ], [ %l_cdone, %store_out_done ]\n"
    );
    for s in 0..8u32 {
        let _ = writeln!(
            out,
            "  %o_raw_{s} = phi float [ 0.0, %store_out_zero ], [ %o_cdone_{s}, %store_out_done ]"
        );
    }

    out.push_str(
        "  br i1 %q_valid, label %do_store_out, label %exit\n\n\
         do_store_out:\n\
         \x20 %has_l = fcmp ogt float %l_fin, 0.0\n\
         \x20 %l_safe = select i1 %has_l, float %l_fin, float 1.0\n\
         \x20 %inv_l_raw = fdiv float 1.0, %l_safe\n\
         \x20 %inv_l = select i1 %has_l, float %inv_l_raw, float 0.0\n\
         \x20 %o_v1 = mul i64 %qg64, %o_s1\n\
         \x20 %o_vh = mul i64 %hq64, %o_s2\n\
         \x20 %o_rb_vq = add i64 %o_v1, %o_vh\n\
         \x20 %o_b0 = mul i64 %b64, %o_s0\n\
         \x20 %o_b1 = mul i64 %qr64, %o_s1\n\
         \x20 %o_b01 = add i64 %o_b0, %o_b1\n\
         \x20 %o_rb_4d = add i64 %o_b01, %o_vh\n\
         \x20 %o_rb = select i1 %is_vq, i64 %o_rb_vq, i64 %o_rb_4d\n",
    );
    for s in 0..8u32 {
        let prev_o = if s == 0 {
            "undef".to_owned()
        } else {
            format!("%vo_{}", s - 1)
        };
        let _ = write!(
            out,
            "  %on_{s} = fmul float %o_raw_{s}, %inv_l\n\
             \x20 %vo_{s} = insertelement <8 x float> {prev_o}, float %on_{s}, i32 {s}\n"
        );
    }
    let _ = write!(
        out,
        "  call void @__amda_store_vec8_or_tail(ptr addrspace(1) %out_ptr, i64 %o_rb, i32 %dbase, i32 %head_dim, <8 x float> %vo_7, i1 %is_f16)\n\
         \x20 %lse_pi = ptrtoint ptr addrspace(1) %lse_ptr to i64\n\
         \x20 %has_lse = icmp ne i64 %lse_pi, 0\n\
         \x20 %is_l0 = icmp eq i32 %dlane, 0\n\
         \x20 %do_lse = and i1 %has_lse, %is_l0\n\
         \x20 br i1 %do_lse, label %st_lse, label %exit\n\n\
         st_lse:\n\
         \x20 %lg2_l = call float @llvm.log2.f32(float %l_safe)\n\
         \x20 %lse_calc = call float @llvm.fma.f32(float %lg2_l, float {ln_2}, float %m_fin)\n\
         \x20 %lse_out = select i1 %has_l, float %lse_calc, float {pos_inf}\n\
         \x20 %lse_gp = getelementptr inbounds float, ptr addrspace(1) %lse_ptr, i64 %lse_idx\n\
         \x20 store float %lse_out, ptr addrspace(1) %lse_gp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_cdna_mfma_helpers(out: &mut String) {
    out.push_str(
        "define internal float @__amda_wave64_lg_max4(float %v, i32 %bperm32_addr) #7 {\n\
         entry:\n\
         \x20 %i0 = bitcast float %v to i32\n\
         \x20 %p16 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 16415)\n\
         \x20 %f16 = bitcast i32 %p16 to float\n\
         \x20 %m16 = call float @llvm.maxnum.f32(float %v, float %f16)\n\
         \x20 %i16 = bitcast float %m16 to i32\n\
         \x20 %p32 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bperm32_addr, i32 %i16)\n\
         \x20 %f32 = bitcast i32 %p32 to float\n\
         \x20 %m32 = call float @llvm.maxnum.f32(float %m16, float %f32)\n\
         \x20 ret float %m32\n\
         }\n\n\
         define internal float @__amda_wave64_lg_sum4(float %v, i32 %bperm32_addr) #7 {\n\
         entry:\n\
         \x20 %i0 = bitcast float %v to i32\n\
         \x20 %p16 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 16415)\n\
         \x20 %f16 = bitcast i32 %p16 to float\n\
         \x20 %s16 = fadd float %v, %f16\n\
         \x20 %i16 = bitcast float %s16 to i32\n\
         \x20 %p32 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bperm32_addr, i32 %i16)\n\
         \x20 %f32 = bitcast i32 %p32 to float\n\
         \x20 %s32 = fadd float %s16, %f32\n\
         \x20 ret float %s32\n\
         }\n\n\
         define internal <4 x i16> @__amda_pack4_f32_to_f16(float %v0, float %v1, float %v2, float %v3) #5 {\n\
         entry:\n\
         \x20 %q0 = insertelement <4 x float> poison, float %v0, i32 0\n\
         \x20 %q1 = insertelement <4 x float> %q0, float %v1, i32 1\n\
         \x20 %q2 = insertelement <4 x float> %q1, float %v2, i32 2\n\
         \x20 %q3 = insertelement <4 x float> %q2, float %v3, i32 3\n\
         \x20 %h = fptrunc <4 x float> %q3 to <4 x half>\n\
         \x20 %u = bitcast <4 x half> %h to <4 x i16>\n\
         \x20 ret <4 x i16> %u\n\
         }\n\n\
         define internal <4 x i16> @__amda_pack4_f32_to_bf16(float %v0, float %v1, float %v2, float %v3) #5 {\n\
         entry:\n\
         \x20 %u0 = call i16 @__amda_f32_to_bf16(float %v0)\n\
         \x20 %u1 = call i16 @__amda_f32_to_bf16(float %v1)\n\
         \x20 %u2 = call i16 @__amda_f32_to_bf16(float %v2)\n\
         \x20 %u3 = call i16 @__amda_f32_to_bf16(float %v3)\n\
         \x20 %p0 = insertelement <4 x i16> poison, i16 %u0, i32 0\n\
         \x20 %p1 = insertelement <4 x i16> %p0, i16 %u1, i32 1\n\
         \x20 %p2 = insertelement <4 x i16> %p1, i16 %u2, i32 2\n\
         \x20 %p3 = insertelement <4 x i16> %p2, i16 %u3, i32 3\n\
         \x20 ret <4 x i16> %p3\n\
         }\n\n\
         define internal <8 x i16> @__amda_load_raw8_u16(ptr addrspace(1) %base, i64 %row_base, i32 %d_base, i32 %head_dim, i1 %row_valid) #6 {\n\
         entry:\n\
         \x20 %d_in = icmp ult i32 %d_base, %head_dim\n\
         \x20 %go = and i1 %row_valid, %d_in\n\
         \x20 br i1 %go, label %active, label %ret_zero\n\n\
         ret_zero:\n\
         \x20 ret <8 x i16> zeroinitializer\n\n\
         active:\n\
         \x20 %db64 = zext i32 %d_base to i64\n\
         \x20 %eoff = add i64 %row_base, %db64\n\
         \x20 %ptr = getelementptr inbounds i16, ptr addrspace(1) %base, i64 %eoff\n\
         \x20 %rem = sub nuw i32 %head_dim, %d_base\n\
         \x20 %full8 = icmp uge i32 %rem, 8\n\
         \x20 %addr = ptrtoint ptr addrspace(1) %ptr to i64\n\
         \x20 %mis = and i64 %addr, 15\n\
         \x20 %al16 = icmp eq i64 %mis, 0\n\
         \x20 %can_vec = and i1 %full8, %al16\n\
         \x20 br i1 %can_vec, label %vec8, label %tail\n\n\
         vec8:\n\
         \x20 %vr = load <8 x i16>, ptr addrspace(1) %ptr, align 16\n\
         \x20 ret <8 x i16> %vr\n\n\
         tail:\n\
         \x20 %max_off = sub nuw i32 %rem, 1\n",
    );
    for s in 0..8u32 {
        let prev_vec = if s == 0 {
            "zeroinitializer".to_owned()
        } else {
            format!("%rt_{}", s - 1)
        };
        let _ = write!(
            out,
            "  %cl_{s} = call i32 @llvm.umin.i32(i32 {s}, i32 %max_off)\n\
             \x20 %cl64_{s} = zext i32 %cl_{s} to i64\n\
             \x20 %p_{s} = getelementptr inbounds i16, ptr addrspace(1) %ptr, i64 %cl64_{s}\n\
             \x20 %r_{s} = load i16, ptr addrspace(1) %p_{s}, align 2\n\
             \x20 %df_{s} = sub i32 {s}, %rem\n\
             \x20 %mk32_{s} = ashr i32 %df_{s}, 31\n\
             \x20 %mk16_{s} = trunc i32 %mk32_{s} to i16\n\
             \x20 %v_{s} = and i16 %r_{s}, %mk16_{s}\n\
             \x20 %rt_{s} = insertelement <8 x i16> {prev_vec}, i16 %v_{s}, i32 {s}\n"
        );
    }
    out.push_str(
        "  ret <8 x i16> %rt_7\n\
         }\n\n\
         define internal <4 x i16> @__amda_load_frag4_u16(ptr addrspace(1) %base, i64 %row_base, i32 %d_base, i32 %head_dim, i1 %row_valid) #6 {\n\
         entry:\n\
         \x20 %d_in = icmp ult i32 %d_base, %head_dim\n\
         \x20 %go = and i1 %row_valid, %d_in\n\
         \x20 br i1 %go, label %active, label %ret_zero\n\n\
         ret_zero:\n\
         \x20 ret <4 x i16> zeroinitializer\n\n\
         active:\n\
         \x20 %db64 = zext i32 %d_base to i64\n\
         \x20 %eoff = add i64 %row_base, %db64\n\
         \x20 %ptr = getelementptr inbounds i16, ptr addrspace(1) %base, i64 %eoff\n\
         \x20 %rem = sub nuw i32 %head_dim, %d_base\n\
         \x20 %full4 = icmp uge i32 %rem, 4\n\
         \x20 %addr = ptrtoint ptr addrspace(1) %ptr to i64\n\
         \x20 %mis = and i64 %addr, 7\n\
         \x20 %al8 = icmp eq i64 %mis, 0\n\
         \x20 %can_vec = and i1 %full4, %al8\n\
         \x20 br i1 %can_vec, label %vec4, label %tail\n\n\
         vec4:\n\
         \x20 %vr = load <4 x i16>, ptr addrspace(1) %ptr, align 8\n\
         \x20 ret <4 x i16> %vr\n\n\
         tail:\n\
         \x20 %max_off = sub nuw i32 %rem, 1\n",
    );
    for s in 0..4u32 {
        let prev_vec = if s == 0 {
            "zeroinitializer".to_owned()
        } else {
            format!("%ft_{}", s - 1)
        };
        let _ = write!(
            out,
            "  %cl_{s} = call i32 @llvm.umin.i32(i32 {s}, i32 %max_off)\n\
             \x20 %cl64_{s} = zext i32 %cl_{s} to i64\n\
             \x20 %p_{s} = getelementptr inbounds i16, ptr addrspace(1) %ptr, i64 %cl64_{s}\n\
             \x20 %r_{s} = load i16, ptr addrspace(1) %p_{s}, align 2\n\
             \x20 %df_{s} = sub i32 {s}, %rem\n\
             \x20 %mk32_{s} = ashr i32 %df_{s}, 31\n\
             \x20 %mk16_{s} = trunc i32 %mk32_{s} to i16\n\
             \x20 %v_{s} = and i16 %r_{s}, %mk16_{s}\n\
             \x20 %ft_{s} = insertelement <4 x i16> {prev_vec}, i16 %v_{s}, i32 {s}\n"
        );
    }
    out.push_str(
        "  ret <4 x i16> %ft_3\n\
         }\n\n\
         define internal void @__amda_store_frag4_or_tail(ptr addrspace(1) %base, i64 %row_base, i32 %d_base, i32 %head_dim, <4 x float> %vals, i1 %is_f16) #6 {\n\
         entry:\n\
         \x20 %d_in = icmp ult i32 %d_base, %head_dim\n\
         \x20 br i1 %d_in, label %active, label %done\n\n\
         active:\n\
         \x20 %db64 = zext i32 %d_base to i64\n\
         \x20 %eoff = add i64 %row_base, %db64\n\
         \x20 %ptr = getelementptr inbounds i16, ptr addrspace(1) %base, i64 %eoff\n\
         \x20 %dend = add nuw i32 %d_base, 4\n\
         \x20 %full4 = icmp ule i32 %dend, %head_dim\n\
         \x20 %addr = ptrtoint ptr addrspace(1) %ptr to i64\n\
         \x20 %mis = and i64 %addr, 7\n\
         \x20 %al8 = icmp eq i64 %mis, 0\n\
         \x20 %can_vec = and i1 %full4, %al8\n\
         \x20 br i1 %can_vec, label %vec4, label %st_tail0\n\n\
         vec4:\n\
         \x20 br i1 %is_f16, label %vec4_f16, label %vec4_bf16\n\n\
         vec4_f16:\n\
         \x20 %vh = fptrunc <4 x float> %vals to <4 x half>\n\
         \x20 store <4 x half> %vh, ptr addrspace(1) %ptr, align 8\n\
         \x20 ret void\n\n\
         vec4_bf16:\n",
    );
    for s in 0..4u32 {
        let prev = if s == 0 {
            "poison".to_owned()
        } else {
            format!("%vb_{}", s - 1)
        };
        let _ = write!(
            out,
            "  %ef_{s} = extractelement <4 x float> %vals, i32 {s}\n\
             \x20 %eb_{s} = call i16 @__amda_f32_to_bf16(float %ef_{s})\n\
             \x20 %vb_{s} = insertelement <4 x i16> {prev}, i16 %eb_{s}, i32 {s}\n"
        );
    }
    out.push_str(
        "  store <4 x i16> %vb_3, ptr addrspace(1) %ptr, align 8\n\
         \x20 ret void\n\n",
    );
    for s in 0..4u32 {
        let next_lbl = if s == 3 {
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
             \x20 %sv_{s} = extractelement <4 x float> %vals, i32 {s}\n\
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

/// Zero-padding, 0-way-bank-conflict XOR-swizzled row-major `lds_row[rows][d_max]` write (`2 x ds_write_b64`).
/// Mapping for `(r, c16, half4)`:
///   `swz_c16 = c16 ^ (r & 7)`
///   `swz_sub4 = (half4 ^ ((c16 >> 3) & 1) ^ ((r >> 3) & 1)) << 2`
fn emit_lds_row_write_u16x8(
    out: &mut String,
    lds: (&str, u32, u32),
    raw8_val: &str,
    row_base_sym: &str,
    flip_sym: &str,
    pass: u32,
    tag: &str,
) {
    let (lds_sym, lds_elems, _d_max) = lds;
    let pass_off = pass * 128;
    let _ = write!(
        out,
        "  %{tag}_lo = shufflevector <8 x i16> {raw8_val}, <8 x i16> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
         \x20 %{tag}_hi = shufflevector <8 x i16> {raw8_val}, <8 x i16> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %{tag}_sl = shl nuw i32 {flip_sym}, 2\n\
         \x20 %{tag}_sh = xor i32 %{tag}_sl, 4\n\
         \x20 %{tag}_b0 = add nuw i32 {row_base_sym}, {pass_off}\n\
         \x20 %{tag}_il = add nuw i32 %{tag}_b0, %{tag}_sl\n\
         \x20 %{tag}_ih = add nuw i32 %{tag}_b0, %{tag}_sh\n\
         \x20 %{tag}_pl = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_sym}, i32 0, i32 %{tag}_il\n\
         \x20 %{tag}_ph = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_sym}, i32 0, i32 %{tag}_ih\n\
         \x20 store <4 x i16> %{tag}_lo, ptr addrspace(3) %{tag}_pl, align 8\n\
         \x20 store <4 x i16> %{tag}_hi, ptr addrspace(3) %{tag}_ph, align 8\n"
    );
}

/// Zero-padding, 0-way-bank-conflict XOR-swizzled row-major `lds_row[rows][d_max]` read (`ds_read_b64`).
fn emit_lds_row_read_u16x4(
    out: &mut String,
    dst: &str,
    lds: (&str, u32, u32),
    row_base_sym: &str,
    tile: (u32, u32),
    lane_syms: (&str, &str, &str),
    tag: &str,
) {
    let (lds_sym, lds_elems, d_max) = lds;
    let (row_off, dt) = tile;
    let (l16_m7_sym, lg_sym, l16_b3_sym) = lane_syms;
    let c16_base = dt * 2;
    let c16_b3 = (dt >> 2) & 1;
    let r_off_elems = row_off * d_max;
    let _ = write!(
        out,
        "  %{tag}_lgh = lshr i32 {lg_sym}, 1\n\
         \x20 %{tag}_c16 = add nuw i32 %{tag}_lgh, {c16_base}\n\
         \x20 %{tag}_sc = xor i32 %{tag}_c16, {l16_m7_sym}\n\
         \x20 %{tag}_co = shl nuw i32 %{tag}_sc, 3\n\
         \x20 %{tag}_lgl = and i32 {lg_sym}, 1\n\
         \x20 %{tag}_f0 = xor i32 %{tag}_lgl, {l16_b3_sym}\n\
         \x20 %{tag}_f1 = xor i32 %{tag}_f0, {c16_b3}\n\
         \x20 %{tag}_s4 = shl nuw i32 %{tag}_f1, 2\n\
         \x20 %{tag}_o0 = or i32 %{tag}_co, %{tag}_s4\n\
         \x20 %{tag}_o1 = add nuw i32 {row_base_sym}, %{tag}_o0\n\
         \x20 %{tag}_idx = add nuw i32 %{tag}_o1, {r_off_elems}\n\
         \x20 %{tag}_p = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_sym}, i32 0, i32 %{tag}_idx\n\
         \x20 {dst} = load <4 x i16>, ptr addrspace(3) %{tag}_p, align 8\n"
    );
}

/// Zero-padding, 0-way-bank-conflict transposed `lds_t32[d_max][32]` write (`8 x i16` from `Bc = 32` rows).
/// Mapping: `swz_c8 = (r >> 2) ^ (d & 7) ^ ((d >> 3) & 1)`, `idx = d * 32 + (swz_c8 << 2) + (r & 3)`.
fn emit_lds_t32_write_u16x8(
    out: &mut String,
    lds: (&str, u32),
    raw8_val: &str,
    ld_col_sym: &str,
    c8_xor_sym: &str,
    r_lo_sym: &str,
    tag: &str,
) {
    let (lds_sym, lds_elems) = lds;
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %{tag}_v{e} = extractelement <8 x i16> {raw8_val}, i32 {e}\n\
             \x20 %{tag}_d{e} = add nuw i32 {ld_col_sym}, {e}\n\
             \x20 %{tag}_db{e} = shl nuw i32 %{tag}_d{e}, 5\n\
             \x20 %{tag}_sc{e} = xor i32 {c8_xor_sym}, {e}\n\
             \x20 %{tag}_so{e} = shl nuw i32 %{tag}_sc{e}, 2\n\
             \x20 %{tag}_t{e} = or i32 %{tag}_db{e}, %{tag}_so{e}\n\
             \x20 %{tag}_i{e} = or i32 %{tag}_t{e}, {r_lo_sym}\n\
             \x20 %{tag}_p{e} = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_sym}, i32 0, i32 %{tag}_i{e}\n\
             \x20 store i16 %{tag}_v{e}, ptr addrspace(3) %{tag}_p{e}, align 2\n"
        );
    }
}

/// Zero-padding, 0-way-bank-conflict transposed `lds_t16[d_max][16]` write (`8 x i16` from `16` rows).
/// Mapping: `swz_c8 = (r >> 2) ^ ((d >> 2) & 3)`, `idx = d * 16 + (swz_c8 << 2) + (r & 3)`.
fn emit_lds_t16_write_u16x8(
    out: &mut String,
    lds: (&str, u32),
    raw8_val: &str,
    ld_col_sym: &str,
    c8_syms: (&str, &str),
    r_lo_sym: &str,
    tag: &str,
) {
    let (lds_sym, lds_elems) = lds;
    let (c8_lo_sym, c8_hi_sym) = c8_syms;
    for e in 0..8u32 {
        let c8_sym = if e < 4 { c8_lo_sym } else { c8_hi_sym };
        let _ = write!(
            out,
            "  %{tag}_v{e} = extractelement <8 x i16> {raw8_val}, i32 {e}\n\
             \x20 %{tag}_d{e} = add nuw i32 {ld_col_sym}, {e}\n\
             \x20 %{tag}_db{e} = shl nuw i32 %{tag}_d{e}, 4\n\
             \x20 %{tag}_t{e} = or i32 %{tag}_db{e}, {c8_sym}\n\
             \x20 %{tag}_i{e} = or i32 %{tag}_t{e}, {r_lo_sym}\n\
             \x20 %{tag}_p{e} = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_sym}, i32 0, i32 %{tag}_i{e}\n\
             \x20 store i16 %{tag}_v{e}, ptr addrspace(3) %{tag}_p{e}, align 2\n"
        );
    }
}

/// Zero-conflict transposed `lds_t{16,32}` read (`ds_read_b64`) using a loop-invariant `%base`.
fn emit_lds_t_read_u16x4(
    out: &mut String,
    dst: &str,
    lds: (&str, u32),
    base_sym: &str,
    dt_stride: u32,
    dt: u32,
    tag: &str,
) {
    let (lds_sym, lds_elems) = lds;
    let dt_off = dt * dt_stride;
    let _ = write!(
        out,
        "  %{tag}_i = add nuw i32 {base_sym}, {dt_off}\n\
         \x20 %{tag}_p = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_sym}, i32 0, i32 %{tag}_i\n\
         \x20 {dst} = load <4 x i16>, ptr addrspace(3) %{tag}_p, align 8\n"
    );
}

/// Emits an inline fast-path vs cold-fallback cooperative global `<8 x i16>` loader block.
/// Each entry in `loads` is `(out_phi_name, base_ptr, row_base_sym, col_sym, row_ok_sym)`.
fn emit_fast_or_slow_raw8_loads(
    out: &mut String,
    fast_cond: &str,
    head_dim_sym: &str,
    loads: &[(&str, &str, &str, &str, &str)],
    tag: &str,
) {
    let _ = write!(
        out,
        "  br i1 {fast_cond}, label %{tag}_fast, label %{tag}_slow\n\n\
         {tag}_fast:\n"
    );
    // Emit predicated <8 x i16> fast loads sequentially without the 24-BB scalar tail.
    let mut prev_lbl = format!("{tag}_fast");
    for (idx, &(_, base_ptr, row_base, col_sym, row_ok)) in loads.iter().enumerate() {
        let do_lbl = format!("{tag}_fdo_{idx}");
        let j_lbl = format!("{tag}_fj_{idx}");
        let _ = write!(
            out,
            "  br i1 {row_ok}, label %{do_lbl}, label %{j_lbl}\n\n\
             {do_lbl}:\n\
             \x20 %{tag}_c64_{idx} = zext i32 {col_sym} to i64\n\
             \x20 %{tag}_eo_{idx} = add i64 {row_base}, %{tag}_c64_{idx}\n\
             \x20 %{tag}_gp_{idx} = getelementptr inbounds i16, ptr addrspace(1) {base_ptr}, i64 %{tag}_eo_{idx}\n\
             \x20 %{tag}_fv_{idx} = load <8 x i16>, ptr addrspace(1) %{tag}_gp_{idx}, align 16\n\
             \x20 br label %{j_lbl}\n\n\
             {j_lbl}:\n\
             \x20 %{tag}_fp_{idx} = phi <8 x i16> [ zeroinitializer, %{prev_lbl} ], [ %{tag}_fv_{idx}, %{do_lbl} ]\n"
        );
        prev_lbl = j_lbl;
    }
    let _ = write!(out, "  br label %{tag}_join\n\n{tag}_slow:\n");
    for (idx, &(_, base_ptr, row_base, col_sym, row_ok)) in loads.iter().enumerate() {
        let _ = writeln!(
            out,
            "  %{tag}_sv_{idx} = call <8 x i16> @__amda_load_raw8_u16(ptr addrspace(1) {base_ptr}, i64 {row_base}, i32 {col_sym}, i32 {head_dim_sym}, i1 {row_ok})"
        );
    }
    let _ = write!(out, "  br label %{tag}_join\n\n{tag}_join:\n");
    for (idx, &(out_name, _, _, _, _)) in loads.iter().enumerate() {
        let _ = writeln!(
            out,
            "  {out_name} = phi <8 x i16> [ %{tag}_fp_{idx}, %{prev_lbl} ], [ %{tag}_sv_{idx}, %{tag}_slow ]"
        );
    }
}

fn emit_lds_col4_gather_u16(
    out: &mut String,
    dst: &str,
    lds: (&str, u32, u32),
    base_var: &str,
    dt: u32,
    tag: &str,
) {
    let (lds_sym, lds_elems, lds_stride) = lds;
    let dt_off = dt * 16;
    for e in 0..4u32 {
        let imm = e * lds_stride + dt_off;
        let prev = if e == 0 {
            "poison".to_owned()
        } else {
            format!("%{tag}_pk_{}", e - 1)
        };
        let tgt = if e == 3 {
            dst.to_owned()
        } else {
            format!("%{tag}_pk_{e}")
        };
        let _ = write!(
            out,
            "  %{tag}_ci_{e} = add nuw i32 {base_var}, {imm}\n\
             \x20 %{tag}_cp_{e} = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_sym}, i32 0, i32 %{tag}_ci_{e}\n\
             \x20 %{tag}_cv_{e} = load i16, ptr addrspace(3) %{tag}_cp_{e}, align 2\n\
             \x20 {tgt} = insertelement <4 x i16> {prev}, i16 %{tag}_cv_{e}, i32 {e}\n"
        );
    }
}

fn emit_mfma_16x16x16_call(
    out: &mut String,
    dst: &str,
    operands: (&str, &str, &str),
    is_f16_path: bool,
    bf16_abi: crate::tile::Bf16OperandAbi,
    tag: &str,
) {
    let (src0_u16, src1_u16, acc) = operands;
    if is_f16_path {
        let _ = write!(
            out,
            "  %{tag}_a = bitcast <4 x i16> {src0_u16} to <4 x half>\n\
             \x20 %{tag}_b = bitcast <4 x i16> {src1_u16} to <4 x half>\n\
             \x20 {dst} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %{tag}_a, <4 x half> %{tag}_b, <4 x float> {acc}, i32 0, i32 0, i32 0)\n"
        );
    } else {
        match bf16_abi {
            crate::tile::Bf16OperandAbi::I16 => {
                let _ = writeln!(
                    out,
                    "  {dst} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16> {src0_u16}, <4 x i16> {src1_u16}, <4 x float> {acc}, i32 0, i32 0, i32 0)"
                );
            }
            crate::tile::Bf16OperandAbi::Bfloat => {
                let _ = write!(
                    out,
                    "  %{tag}_a = bitcast <4 x i16> {src0_u16} to <4 x bfloat>\n\
                     \x20 %{tag}_b = bitcast <4 x i16> {src1_u16} to <4 x bfloat>\n\
                     \x20 {dst} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x bfloat> %{tag}_a, <4 x bfloat> %{tag}_b, <4 x float> {acc}, i32 0, i32 0, i32 0)\n"
                );
            }
        }
    }
}

/// Emits a CDNA2/3/4 `Br = 64` (`4` Wave64s × `16` query rows), `Bc = 32` Hardware Matrix-Core
/// (`v_mfma_f32_16x16x16{f16,bf16}`) FlashAttention-2 training forward (`+ softmax_lse`) kernel
/// with zero-padding 0-way-bank-conflict XOR-swizzled `lds_k[32][d_max]` and transposed
/// `lds_v_t[d_max][32]` (`ds_read_b64`, 0 `ds_read_u16`), aligned fast-path loads, hoisted
/// softcap branching, and format-specific `P` packing.
fn is_f16_llvm_expr(fixed_dtype: Option<bool>) -> &'static str {
    match fixed_dtype {
        None => "icmp eq i32 %dtype, 0",
        Some(true) => "icmp eq i32 0, 0",
        Some(false) => "icmp eq i32 1, 0",
    }
}

#[derive(Clone, Copy)]
struct CdnaMfmaEmitCfg<'a> {
    name: &'a str,
    log2_e: &'a str,
    n_dt: u32,
    bf16_abi: crate::tile::Bf16OperandAbi,
    barrier: &'a str,
    fixed_dtype: Option<bool>,
    fn_attr: &'a str,
}

fn emit_fa2_fwd_train_cdna_mfma_kernel(out: &mut String, cfg: CdnaMfmaEmitCfg<'_>) {
    let CdnaMfmaEmitCfg {
        name,
        log2_e,
        n_dt,
        bf16_abi,
        barrier,
        fixed_dtype,
        fn_attr,
    } = cfg;
    let d_max = n_dt * 16;
    let lds_k_elems = 32 * d_max;
    let lds_vt_elems = d_max * 32;
    let share_kv_lds = n_dt == 16;
    let ld_passes = n_dt / 8;
    let neg_init = llvm_f32_hex(0xF19D_F47C);
    let neg_128 = llvm_f32_hex(0xC300_0000);
    let pos_inf = llvm_f32_hex(0x7F80_0000);
    let ln_2 = llvm_f32_hex(0x3F31_7218);
    let lds_k_sym = if share_kv_lds {
        format!("{name}.lds_kv")
    } else {
        format!("{name}.lds_k")
    };
    let lds_vt_sym = if share_kv_lds {
        format!("{name}.lds_kv")
    } else {
        format!("{name}.lds_vt")
    };
    let is_f16_expr = is_f16_llvm_expr(fixed_dtype);

    if share_kv_lds {
        let _ = writeln!(
            out,
            "@{lds_k_sym} = internal addrspace(3) global [{lds_k_elems} x i16] undef, align 16\n"
        );
    } else {
        let _ = writeln!(
            out,
            "@{lds_k_sym} = internal addrspace(3) global [{lds_k_elems} x i16] undef, align 16\n\
             @{lds_vt_sym} = internal addrspace(3) global [{lds_vt_elems} x i16] undef, align 16\n"
        );
    }
    let _ = write!(
        out,
        "define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) %q_ptr,\n\
         \x20 ptr addrspace(1) %k_ptr,\n\
         \x20 ptr addrspace(1) %v_ptr,\n\
         \x20 ptr addrspace(1) %out_ptr,\n\
         \x20 ptr addrspace(1) %lse_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_q_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_k_ptr,\n\
         \x20 i64 %q_s0, i64 %q_s1, i64 %q_s2,\n\
         \x20 i64 %k_s0, i64 %k_s1, i64 %k_s2,\n\
         \x20 i64 %v_s0, i64 %v_s1, i64 %v_s2,\n\
         \x20 i64 %o_s0, i64 %o_s1, i64 %o_s2,\n\
         \x20 i32 %batch_offset, i32 %total_q, i32 %seqlen_q_const, i32 %seqlen_k_const,\n\
         \x20 i32 %num_heads_q, i32 %num_heads_kv, i32 %head_dim,\n\
         \x20 float %softmax_scale, i32 %is_causal, i32 %window_left, i32 %window_right,\n\
         \x20 float %softcap, i32 %dtype) {fn_attr} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wgy = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_tile = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wgy, %batch_offset\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl nuw i32 %lg, 2\n\
         \x20 %l16_m7 = and i32 %l16, 7\n\
         \x20 %l16_s3 = lshr i32 %l16, 3\n\
         \x20 %l16_b3 = and i32 %l16_s3, 1\n\
         \x20 %lane_x32 = xor i32 %lane, 32\n\
         \x20 %bperm32_addr = shl nuw i32 %lane_x32, 2\n\
         \x20 %ld_row = lshr i32 %tid, 4\n\
         \x20 %ld_c16 = and i32 %tid, 15\n\
         \x20 %ld_col0 = shl nuw i32 %ld_c16, 3\n\
         \x20 %ld_rm7 = and i32 %ld_row, 7\n\
         \x20 %ld_sc16 = xor i32 %ld_c16, %ld_rm7\n\
         \x20 %ld_sco = shl nuw i32 %ld_sc16, 3\n\
         \x20 %ld_rbase = mul nuw i32 %ld_row, {d_max}\n\
         \x20 %ld_lds_k0 = add nuw i32 %ld_rbase, %ld_sco\n\
         \x20 %ld_lds_k1 = add nuw i32 %ld_lds_k0, {}\n\
         \x20 %ld_cb3 = lshr i32 %ld_c16, 3\n\
         \x20 %ld_rb3 = lshr i32 %ld_row, 3\n\
         \x20 %ld_fx = xor i32 %ld_cb3, %ld_rb3\n\
         \x20 %ld_flip = and i32 %ld_fx, 1\n\
         \x20 %ld_c8_0 = lshr i32 %ld_row, 2\n\
         \x20 %ld_c16_b0 = and i32 %ld_c16, 1\n\
         \x20 %ld_c8x_0 = xor i32 %ld_c8_0, %ld_c16_b0\n\
         \x20 %ld_c8x_1 = xor i32 %ld_c8x_0, 4\n\
         \x20 %ld_rlo = and i32 %ld_row, 3\n\
         \x20 %lds_row_l16 = mul nuw i32 %l16, {d_max}\n\
         \x20 %vt_l16_r = shl nuw i32 %l16, 5\n\
         \x20 %vt_lx = xor i32 %l16_m7, %l16_b3\n\
         \x20 %vt_c8_0 = xor i32 %lg, %vt_lx\n\
         \x20 %vt_c8_1 = xor i32 %vt_c8_0, 4\n\
         \x20 %vt_co_0 = shl nuw i32 %vt_c8_0, 2\n\
         \x20 %vt_co_1 = shl nuw i32 %vt_c8_1, 2\n\
         \x20 %vt_base_0 = add nuw i32 %vt_l16_r, %vt_co_0\n\
         \x20 %vt_base_1 = add nuw i32 %vt_l16_r, %vt_co_1\n\
         \x20 %raw_q_tile = shl i32 %wg_tile, 6\n\
         \x20 %is_f16 = {is_f16_expr}\n\
         \x20 %b64 = zext i32 %b to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %nhq64 = zext i32 %num_heads_q to i64\n\
         \x20 %tq64 = zext i32 %total_q to i64\n\
         \x20 %sqc64 = zext i32 %seqlen_q_const to i64\n\
         \x20 %hd_full = icmp eq i32 %head_dim, {d_max}\n\
         \x20 %kp_i = ptrtoint ptr addrspace(1) %k_ptr to i64\n\
         \x20 %vp_i = ptrtoint ptr addrspace(1) %v_ptr to i64\n\
         \x20 %kvp_or = or i64 %kp_i, %vp_i\n\
         \x20 %kvp_al = and i64 %kvp_or, 15\n\
         \x20 %kvp_ok = icmp eq i64 %kvp_al, 0\n\
         \x20 %ks_or0 = or i64 %k_s0, %k_s1\n\
         \x20 %ks_or1 = or i64 %ks_or0, %k_s2\n\
         \x20 %vs_or0 = or i64 %v_s0, %v_s1\n\
         \x20 %vs_or1 = or i64 %vs_or0, %v_s2\n\
         \x20 %kvs_or = or i64 %ks_or1, %vs_or1\n\
         \x20 %kvs_al = and i64 %kvs_or, 7\n\
         \x20 %kvs_ok = icmp eq i64 %kvs_al, 0\n\
         \x20 %fkv_0 = and i1 %hd_full, %kvp_ok\n\
         \x20 %fast_kv = and i1 %fkv_0, %kvs_ok\n\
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
         \x20 %tile_oob = icmp uge i32 %raw_q_tile, %seqlen_q_b\n\
         \x20 br i1 %tile_oob, label %exit, label %k_resolve\n\n\
         k_resolve:\n\
         \x20 %sq_pad = add i32 %seqlen_q_b, 63\n\
         \x20 %act_tiles = lshr i32 %sq_pad, 6\n\
         \x20 %half_tiles = lshr i32 %act_tiles, 1\n\
         \x20 %in_first = icmp ult i32 %wg_tile, %half_tiles\n\
         \x20 %at_m1 = sub i32 %act_tiles, 1\n\
         \x20 %rev_first = sub i32 %at_m1, %wg_tile\n\
         \x20 %rev_second = sub i32 %wg_tile, %half_tiles\n\
         \x20 %tile_lpt = select i1 %in_first, i32 %rev_first, i32 %rev_second\n\
         \x20 %caus_nz = icmp ne i32 %is_causal, 0\n\
         \x20 %wgx_eff = select i1 %caus_nz, i32 %tile_lpt, i32 %wg_tile\n\
         \x20 %q_tile_start = shl i32 %wgx_eff, 6\n\
         \x20 %wave_q_off = shl nuw i32 %wave, 4\n\
         \x20 %q_wave_base = add i32 %q_tile_start, %wave_q_off\n\
         \x20 %q_row = add i32 %q_wave_base, %l16\n\
         \x20 %q_valid = icmp ult i32 %q_row, %seqlen_q_b\n\
         \x20 %qg32 = add i32 %q_start, %q_row\n\
         \x20 %qg64 = zext i32 %qg32 to i64\n\
         \x20 %qr64 = zext i32 %q_row to i64\n\
         \x20 %lse_v1 = mul i64 %hq64, %tq64\n\
         \x20 %lse_idx_vq = add i64 %lse_v1, %qg64\n\
         \x20 %lse_b0 = mul i64 %b64, %nhq64\n\
         \x20 %lse_b1 = add i64 %lse_b0, %hq64\n\
         \x20 %lse_b2 = mul i64 %lse_b1, %sqc64\n\
         \x20 %lse_idx_4d = add i64 %lse_b2, %qr64\n\
         \x20 %lse_idx = select i1 %is_vq, i64 %lse_idx_vq, i64 %lse_idx_4d\n\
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
         \x20 %sk_zero = icmp eq i32 %seqlen_k_b, 0\n\
         \x20 br i1 %sk_zero, label %store_out_zero, label %calc_k_window\n\n\
         calc_k_window:\n\
         \x20 %qt_end_cand = add i32 %q_tile_start, 64\n\
         \x20 %qt_end = call i32 @llvm.umin.i32(i32 %qt_end_cand, i32 %seqlen_q_b)\n\
         \x20 %i_max = sub i32 %qt_end, 1\n\
         \x20 %delta_sk_sq = sub i32 %seqlen_k_b, %seqlen_q_b\n\
         \x20 %eff_wr = select i1 %caus_nz, i32 0, i32 %window_right\n\
         \x20 %wl_ge0 = icmp sge i32 %window_left, 0\n\
         \x20 %km_t1 = add i32 %q_tile_start, %delta_sk_sq\n\
         \x20 %km_t2 = sub i32 %km_t1, %window_left\n\
         \x20 %km_clamped = call i32 @llvm.smax.i32(i32 %km_t2, i32 0)\n\
         \x20 %k_min = select i1 %wl_ge0, i32 %km_clamped, i32 0\n\
         \x20 %sk_m1 = sub i32 %seqlen_k_b, 1\n\
         \x20 %wr_ge0 = icmp sge i32 %eff_wr, 0\n\
         \x20 %kx_t1 = add i32 %i_max, %delta_sk_sq\n\
         \x20 %kx_t2 = add i32 %kx_t1, %eff_wr\n\
         \x20 %kx_clamped = call i32 @llvm.smin.i32(i32 %kx_t2, i32 %sk_m1)\n\
         \x20 %k_max = select i1 %wr_ge0, i32 %kx_clamped, i32 %sk_m1\n\
         \x20 %k_nonempty = icmp sle i32 %k_min, %k_max\n\
         \x20 br i1 %k_nonempty, label %load_q_regs, label %store_out_zero\n\n\
         load_q_regs:\n\
         \x20 %center_i = add i32 %q_row, %delta_sk_sq\n\
         \x20 %cmin_raw = sub i32 %center_i, %window_left\n\
         \x20 %cmin_cl = call i32 @llvm.smax.i32(i32 %cmin_raw, i32 0)\n\
         \x20 %c_min = select i1 %wl_ge0, i32 %cmin_cl, i32 0\n\
         \x20 %cmax_raw = add i32 %center_i, %eff_wr\n\
         \x20 %cmax_cl = call i32 @llvm.smin.i32(i32 %cmax_raw, i32 %sk_m1)\n\
         \x20 %c_max = select i1 %wr_ge0, i32 %cmax_cl, i32 %sk_m1\n\
         \x20 %q_wave_hi = add i32 %q_wave_base, 15\n\
         \x20 %w_qok = icmp ult i32 %q_wave_hi, %seqlen_q_b\n\
         \x20 %w_ctr_hi = add i32 %q_wave_hi, %delta_sk_sq\n\
         \x20 %w_cmn_r = sub i32 %w_ctr_hi, %window_left\n\
         \x20 %w_cmn_c = call i32 @llvm.smax.i32(i32 %w_cmn_r, i32 0)\n\
         \x20 %w_cmin = select i1 %wl_ge0, i32 %w_cmn_c, i32 0\n\
         \x20 %w_ctr_lo = add i32 %q_wave_base, %delta_sk_sq\n\
         \x20 %w_cmx_r = add i32 %w_ctr_lo, %eff_wr\n\
         \x20 %w_cmx_c = call i32 @llvm.smin.i32(i32 %w_cmx_r, i32 %sk_m1)\n\
         \x20 %w_cmax = select i1 %wr_ge0, i32 %w_cmx_c, i32 %sk_m1\n\
         \x20 %has_scap = fcmp ogt float %softcap, 0.0\n\
         \x20 %no_scap = fcmp ole float %softcap, 0.0\n\
         \x20 %w_fast_en = and i1 %w_qok, %no_scap\n\
         \x20 %scale_lg2 = fmul float %softmax_scale, {log2_e}\n\
         \x20 %gqa_ratio = udiv i32 %num_heads_q, %num_heads_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_ratio\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %q_v1 = mul i64 %qg64, %q_s1\n\
         \x20 %q_vh = mul i64 %hq64, %q_s2\n\
         \x20 %q_rb_vq = add i64 %q_v1, %q_vh\n\
         \x20 %q_b0 = mul i64 %b64, %q_s0\n\
         \x20 %q_b1 = mul i64 %qr64, %q_s1\n\
         \x20 %q_b01 = add i64 %q_b0, %q_b1\n\
         \x20 %q_rb_4d = add i64 %q_b01, %q_vh\n\
         \x20 %q_rb = select i1 %is_vq, i64 %q_rb_vq, i64 %q_rb_4d\n\
         \x20 %k_vh = mul i64 %hkv64, %k_s2\n\
         \x20 %v_vh = mul i64 %hkv64, %v_s2\n\
         \x20 %k_b0h = mul i64 %b64, %k_s0\n\
         \x20 %v_b0h = mul i64 %b64, %v_s0\n\
         \x20 %k_b0 = add i64 %k_b0h, %k_vh\n\
         \x20 %v_b0 = add i64 %v_b0h, %v_vh\n",
        16 * d_max,
    );

    for dt in 0..n_dt {
        let dt_off = dt * 16;
        let _ = write!(
            out,
            "  %qd_{dt} = add nuw i32 %lk, {dt_off}\n\
             \x20 %qf_{dt} = call <4 x i16> @__amda_load_frag4_u16(ptr addrspace(1) %q_ptr, i64 %q_rb, i32 %qd_{dt}, i32 %head_dim, i1 %q_valid)\n"
        );
    }
    for p in 0..ld_passes {
        let col_off = p * 128;
        let _ = writeln!(out, "  %ldc_{p} = add nuw i32 %ld_col0, {col_off}");
    }

    let _ = write!(
        out,
        "  br label %kt_loop\n\n\
         kt_loop:\n\
         \x20 %k_tile_base = phi i32 [ %k_min, %load_q_regs ], [ %kt_next, %kt_latch ]\n\
         \x20 %m_prev = phi float [ {neg_init}, %load_q_regs ], [ %m_new, %kt_latch ]\n\
         \x20 %l_prev = phi float [ 0.0, %load_q_regs ], [ %l_new, %kt_latch ]\n"
    );
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %oa_{dt} = phi <4 x float> [ zeroinitializer, %load_q_regs ], [ %oa_nxt_{dt}, %kt_latch ]"
        );
    }

    // Cooperatively stage 32 rows of K into lds_k[32][d_max] and V into lds_vt[d_max][32].
    for h in 0..2u32 {
        let h_off = h * 16;
        let _ = write!(
            out,
            "  %k_col_ld{h} = add i32 %k_tile_base, %ld_row\n\
             \x20 %k_col_h{h} = add i32 %k_col_ld{h}, {h_off}\n\
             \x20 %k_ok_{h} = icmp sle i32 %k_col_h{h}, %k_max\n\
             \x20 %kg_h{h} = add i32 %k_start, %k_col_h{h}\n\
             \x20 %kg64_{h} = zext i32 %kg_h{h} to i64\n\
             \x20 %kc64_{h} = zext i32 %k_col_h{h} to i64\n\
             \x20 %k_v1_{h} = mul i64 %kg64_{h}, %k_s1\n\
             \x20 %k_rvk_{h} = add i64 %k_v1_{h}, %k_vh\n\
             \x20 %k_b1_{h} = mul i64 %kc64_{h}, %k_s1\n\
             \x20 %k_r4d_{h} = add i64 %k_b0, %k_b1_{h}\n\
             \x20 %k_rb_{h} = select i1 %is_vk, i64 %k_rvk_{h}, i64 %k_r4d_{h}\n\
             \x20 %v_v1_{h} = mul i64 %kg64_{h}, %v_s1\n\
             \x20 %v_rvk_{h} = add i64 %v_v1_{h}, %v_vh\n\
             \x20 %v_b1_{h} = mul i64 %kc64_{h}, %v_s1\n\
             \x20 %v_r4d_{h} = add i64 %v_b0, %v_b1_{h}\n\
             \x20 %v_rb_{h} = select i1 %is_vk, i64 %v_rvk_{h}, i64 %v_r4d_{h}\n"
        );
    }
    if share_kv_lds {
        // d=256: reuse a single 16 KiB @lds_kv buffer for K and V^T; load V before Q@K so HBM
        // latency overlaps behind all 32 Q@K MFMAs at 2 WGs/CU (cutting LDS from 32 KiB to 16 KiB).
        let mut k_load_names: Vec<(String, &'static str, String, String, String)> = Vec::new();
        let mut v_load_names: Vec<(String, &'static str, String, String, String)> = Vec::new();
        for h in 0..2u32 {
            for p in 0..ld_passes {
                k_load_names.push((
                    format!("%kr8_{h}_{p}"),
                    "%k_ptr",
                    format!("%k_rb_{h}"),
                    format!("%ldc_{p}"),
                    format!("%k_ok_{h}"),
                ));
                v_load_names.push((
                    format!("%vr8_{h}_{p}"),
                    "%v_ptr",
                    format!("%v_rb_{h}"),
                    format!("%ldc_{p}"),
                    format!("%k_ok_{h}"),
                ));
            }
        }
        let k_refs: Vec<(&str, &str, &str, &str, &str)> = k_load_names
            .iter()
            .map(|(a, b, c, d, e)| (a.as_str(), *b, c.as_str(), d.as_str(), e.as_str()))
            .collect();
        let v_refs: Vec<(&str, &str, &str, &str, &str)> = v_load_names
            .iter()
            .map(|(a, b, c, d, e)| (a.as_str(), *b, c.as_str(), d.as_str(), e.as_str()))
            .collect();
        emit_fast_or_slow_raw8_loads(out, "%fast_kv", "%head_dim", &k_refs, "fkl");
        for h in 0..2u32 {
            for p in 0..ld_passes {
                emit_lds_row_write_u16x8(
                    out,
                    (&lds_k_sym, lds_k_elems, d_max),
                    &format!("%kr8_{h}_{p}"),
                    &format!("%ld_lds_k{h}"),
                    "%ld_flip",
                    p,
                    &format!("kw_{h}_{p}"),
                );
            }
        }
        out.push_str(barrier);
        emit_fast_or_slow_raw8_loads(out, "%fast_kv", "%head_dim", &v_refs, "fvl");
    } else {
        let mut load_names: Vec<(String, &'static str, String, String, String)> = Vec::new();
        for h in 0..2u32 {
            for p in 0..ld_passes {
                load_names.push((
                    format!("%kr8_{h}_{p}"),
                    "%k_ptr",
                    format!("%k_rb_{h}"),
                    format!("%ldc_{p}"),
                    format!("%k_ok_{h}"),
                ));
                load_names.push((
                    format!("%vr8_{h}_{p}"),
                    "%v_ptr",
                    format!("%v_rb_{h}"),
                    format!("%ldc_{p}"),
                    format!("%k_ok_{h}"),
                ));
            }
        }
        let load_refs: Vec<(&str, &str, &str, &str, &str)> = load_names
            .iter()
            .map(|(a, b, c, d, e)| (a.as_str(), *b, c.as_str(), d.as_str(), e.as_str()))
            .collect();
        emit_fast_or_slow_raw8_loads(out, "%fast_kv", "%head_dim", &load_refs, "fkvl");
        for h in 0..2u32 {
            for p in 0..ld_passes {
                emit_lds_row_write_u16x8(
                    out,
                    (&lds_k_sym, lds_k_elems, d_max),
                    &format!("%kr8_{h}_{p}"),
                    &format!("%ld_lds_k{h}"),
                    "%ld_flip",
                    p,
                    &format!("kw_{h}_{p}"),
                );
                emit_lds_t32_write_u16x8(
                    out,
                    (&lds_vt_sym, lds_vt_elems),
                    &format!("%vr8_{h}_{p}"),
                    &format!("%ldc_{p}"),
                    &format!("%ld_c8x_{h}"),
                    "%ld_rlo",
                    &format!("vw_{h}_{p}"),
                );
            }
        }
        out.push_str(barrier);
    }

    // Step 1: S0[q_off, 0..15] and S1[q_off, 16..31] using 0-conflict ds_read_b64.
    out.push_str("  br i1 %is_f16, label %qk_f16, label %qk_bf16\n\n");
    for (is_f16_path, lbl, sfx) in [(true, "qk_f16", "h"), (false, "qk_bf16", "b")] {
        let _ = writeln!(out, "{lbl}:");
        for dt in 0..n_dt {
            let s0_in = if dt == 0 {
                "zeroinitializer".to_owned()
            } else {
                format!("%s0_{sfx}_{}", dt - 1)
            };
            let s1_in = if dt == 0 {
                "zeroinitializer".to_owned()
            } else {
                format!("%s1_{sfx}_{}", dt - 1)
            };
            emit_lds_row_read_u16x4(
                out,
                &format!("%kf0_{sfx}_{dt}"),
                (&lds_k_sym, lds_k_elems, d_max),
                "%lds_row_l16",
                (0, dt),
                ("%l16_m7", "%lg", "%l16_b3"),
                &format!("kr0_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%s0_{sfx}_{dt}"),
                (&format!("%kf0_{sfx}_{dt}"), &format!("%qf_{dt}"), &s0_in),
                is_f16_path,
                bf16_abi,
                &format!("qk0_{sfx}_{dt}"),
            );
            emit_lds_row_read_u16x4(
                out,
                &format!("%kf1_{sfx}_{dt}"),
                (&lds_k_sym, lds_k_elems, d_max),
                "%lds_row_l16",
                (16, dt),
                ("%l16_m7", "%lg", "%l16_b3"),
                &format!("kr1_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%s1_{sfx}_{dt}"),
                (&format!("%kf1_{sfx}_{dt}"), &format!("%qf_{dt}"), &s1_in),
                is_f16_path,
                bf16_abi,
                &format!("qk1_{sfx}_{dt}"),
            );
        }
        out.push_str("  br label %qk_done\n\n");
    }
    let last_dt = n_dt - 1;
    let _ = write!(
        out,
        "qk_done:\n\
         \x20 %s0_raw_vec = phi <4 x float> [ %s0_h_{last_dt}, %qk_f16 ], [ %s0_b_{last_dt}, %qk_bf16 ]\n\
         \x20 %s1_raw_vec = phi <4 x float> [ %s1_h_{last_dt}, %qk_f16 ], [ %s1_b_{last_dt}, %qk_bf16 ]\n"
    );
    if share_kv_lds {
        // Barrier #2: all waves have finished reading K from @lds_kv before overwriting with V^T.
        out.push_str(barrier);
        for h in 0..2u32 {
            for p in 0..ld_passes {
                emit_lds_t32_write_u16x8(
                    out,
                    (&lds_vt_sym, lds_vt_elems),
                    &format!("%vr8_{h}_{p}"),
                    &format!("%ldc_{p}"),
                    &format!("%ld_c8x_{h}"),
                    "%ld_rlo",
                    &format!("vw_{h}_{p}"),
                );
            }
        }
    }

    // Step 2: Online softmax with wave-uniform unmasked interior fast-path (log2_e FMA).
    for e in 0..8u32 {
        let (sv, lane_e) = if e < 4 {
            ("%s0_raw_vec", e)
        } else {
            ("%s1_raw_vec", e - 4)
        };
        let _ = writeln!(out, "  %sr_{e} = extractelement <4 x float> {sv}, i32 {lane_e}");
    }
    out.push_str(
        "  %kt_hi_f = add i32 %k_tile_base, 31\n\
         \x20 %u0_f = icmp sge i32 %k_tile_base, %w_cmin\n\
         \x20 %u1_f = icmp sle i32 %kt_hi_f, %w_cmax\n\
         \x20 %u2_f = icmp sle i32 %kt_hi_f, %k_max\n\
         \x20 %u01_f = and i1 %u0_f, %u1_f\n\
         \x20 %u012_f = and i1 %u01_f, %u2_f\n\
         \x20 %is_unmasked_f = and i1 %w_fast_en, %u012_f\n\
         \x20 br i1 %is_unmasked_f, label %sm_fast, label %sm_masked\n\n\
         sm_fast:\n\
         \x20 %fml01 = call float @llvm.maxnum.f32(float %sr_0, float %sr_1)\n\
         \x20 %fml23 = call float @llvm.maxnum.f32(float %sr_2, float %sr_3)\n\
         \x20 %fml45 = call float @llvm.maxnum.f32(float %sr_4, float %sr_5)\n\
         \x20 %fml67 = call float @llvm.maxnum.f32(float %sr_6, float %sr_7)\n\
         \x20 %fml03 = call float @llvm.maxnum.f32(float %fml01, float %fml23)\n\
         \x20 %fml47 = call float @llvm.maxnum.f32(float %fml45, float %fml67)\n\
         \x20 %m_loc_f = call float @llvm.maxnum.f32(float %fml03, float %fml47)\n\
         \x20 %m_tile_raw = call float @__amda_wave64_lg_max4(float %m_loc_f, i32 %bperm32_addr)\n\
         \x20 %m_tile_f = fmul float %m_tile_raw, %softmax_scale\n\
         \x20 %m_new_f = call float @llvm.maxnum.f32(float %m_prev, float %m_tile_f)\n",
    );
    let _ = write!(
        out,
        "  %mdiff_rf = fsub float %m_prev, %m_new_f\n\
         \x20 %mdiff_cf = call float @llvm.maxnum.f32(float %mdiff_rf, float {neg_128})\n\
         \x20 %mdiff_lf = fmul float %mdiff_cf, {log2_e}\n\
         \x20 %alpha_f = call float @llvm.exp2.f32(float %mdiff_lf)\n\
         \x20 %m_lg2_f = fmul float %m_new_f, {log2_e}\n\
         \x20 %neg_m_lg2_f = fneg float %m_lg2_f\n"
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %pe_f_{e} = call float @llvm.fma.f32(float %sr_{e}, float %scale_lg2, float %neg_m_lg2_f)\n\
             \x20 %p_f_{e} = call float @llvm.exp2.f32(float %pe_f_{e})\n"
        );
    }
    out.push_str("  br label %sm_done\n\nsm_masked:\n");
    for e in 0..8u32 {
        let (lane_e, col_base) = if e < 4 { (e, 0) } else { (e - 4, 16) };
        let _ = write!(
            out,
            "  %lke_{e} = add nuw i32 %lk, {}\n\
             \x20 %jcol_{e} = add i32 %k_tile_base, %lke_{e}\n\
             \x20 %jok_{e} = icmp sle i32 %jcol_{e}, %k_max\n\
             \x20 %ge_cm_{e} = icmp sge i32 %jcol_{e}, %c_min\n\
             \x20 %le_cm_{e} = icmp sle i32 %jcol_{e}, %c_max\n\
             \x20 %in_w_{e} = and i1 %ge_cm_{e}, %le_cm_{e}\n\
             \x20 %qj_ok_{e} = and i1 %q_valid, %jok_{e}\n\
             \x20 %val_{e} = and i1 %qj_ok_{e}, %in_w_{e}\n\
             \x20 %u_{e} = fmul float %sr_{e}, %softmax_scale\n",
            col_base + lane_e
        );
    }
    out.push_str("  br i1 %has_scap, label %scap_all, label %noscap_all\n\nscap_all:\n");
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %sca_{e} = fdiv float %u_{e}, %softcap\n\
             \x20 %sct_{e} = call float @__amda_tanh_f32(float %sca_{e})\n\
             \x20 %scc_{e} = fmul float %sct_{e}, %softcap\n"
        );
    }
    out.push_str("  br label %scores_ready\n\nnoscap_all:\n  br label %scores_ready\n\nscores_ready:\n");
    for e in 0..8u32 {
        let _ = writeln!(out, "  %sij_{e} = phi float [ %scc_{e}, %scap_all ], [ %u_{e}, %noscap_all ]");
    }
    for e in 0..8u32 {
        let _ = writeln!(out, "  %sm_{e} = select i1 %val_{e}, float %sij_{e}, float {neg_init}");
    }
    let _ = write!(
        out,
        "  %ml01 = call float @llvm.maxnum.f32(float %sm_0, float %sm_1)\n\
         \x20 %ml23 = call float @llvm.maxnum.f32(float %sm_2, float %sm_3)\n\
         \x20 %ml45 = call float @llvm.maxnum.f32(float %sm_4, float %sm_5)\n\
         \x20 %ml67 = call float @llvm.maxnum.f32(float %sm_6, float %sm_7)\n\
         \x20 %ml03 = call float @llvm.maxnum.f32(float %ml01, float %ml23)\n\
         \x20 %ml47 = call float @llvm.maxnum.f32(float %ml45, float %ml67)\n\
         \x20 %m_loc = call float @llvm.maxnum.f32(float %ml03, float %ml47)\n\
         \x20 %m_tile = call float @__amda_wave64_lg_max4(float %m_loc, i32 %bperm32_addr)\n\
         \x20 %m_new_m = call float @llvm.maxnum.f32(float %m_prev, float %m_tile)\n\
         \x20 %mdiff_raw = fsub float %m_prev, %m_new_m\n\
         \x20 %mdiff_cl = call float @llvm.maxnum.f32(float %mdiff_raw, float {neg_128})\n\
         \x20 %mdiff_lg2 = fmul float %mdiff_cl, {log2_e}\n\
         \x20 %alpha_m = call float @llvm.exp2.f32(float %mdiff_lg2)\n"
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %sd_raw_{e} = fsub float %sij_{e}, %m_new_m\n\
             \x20 %sd_cl_{e} = call float @llvm.maxnum.f32(float %sd_raw_{e}, float {neg_128})\n\
             \x20 %sd_safe_{e} = select i1 %val_{e}, float %sd_cl_{e}, float {neg_128}\n\
             \x20 %sd_lg2_{e} = fmul float %sd_safe_{e}, {log2_e}\n\
             \x20 %p_exp_{e} = call float @llvm.exp2.f32(float %sd_lg2_{e})\n\
             \x20 %p_m_{e} = select i1 %val_{e}, float %p_exp_{e}, float 0.0\n"
        );
    }
    out.push_str(
        "  br label %sm_done\n\nsm_done:\n\
         \x20 %m_new = phi float [ %m_new_f, %sm_fast ], [ %m_new_m, %scores_ready ]\n\
         \x20 %alpha = phi float [ %alpha_f, %sm_fast ], [ %alpha_m, %scores_ready ]\n",
    );
    for e in 0..8u32 {
        let _ = writeln!(
            out,
            "  %p_{e} = phi float [ %p_f_{e}, %sm_fast ], [ %p_m_{e}, %scores_ready ]"
        );
    }
    out.push_str(
        "  %av0 = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %alpha_v4 = shufflevector <4 x float> %av0, <4 x float> poison, <4 x i32> zeroinitializer\n",
    );
    out.push_str(
        "  %ps01 = fadd float %p_0, %p_1\n\
         \x20 %ps23 = fadd float %p_2, %p_3\n\
         \x20 %ps45 = fadd float %p_4, %p_5\n\
         \x20 %ps67 = fadd float %p_6, %p_7\n\
         \x20 %ps03 = fadd float %ps01, %ps23\n\
         \x20 %ps47 = fadd float %ps45, %ps67\n\
         \x20 %p_sum8 = fadd float %ps03, %ps47\n\
         \x20 %p_row_sum = call float @__amda_wave64_lg_sum4(float %p_sum8, i32 %bperm32_addr)\n\
         \x20 %l_scaled = fmul float %l_prev, %alpha\n\
         \x20 %l_new = fadd float %l_scaled, %p_row_sum\n",
    );
    // Step 3: O += P0 @ V0 + P1 @ V1 using format-specific packing and sequential 0-conflict
    // ds_read_b64 from lds_vt so only one V^T fragment is live at a time (0 spills on d=256).
    // Scale oa_dt inside the dt loop so 64 extra scaled accumulators are not live across %is_f16.
    if share_kv_lds {
        // Barrier #3: all waves see V^T written into shared @lds_kv before P@V.
        out.push_str(barrier);
    }
    out.push_str("  br i1 %is_f16, label %pv_f16, label %pv_bf16\n\n");
    for (is_f16_path, lbl, sfx, pack_fn) in [
        (true, "pv_f16", "h", "@__amda_pack4_f32_to_f16"),
        (false, "pv_bf16", "b", "@__amda_pack4_f32_to_bf16"),
    ] {
        let _ = write!(
            out,
            "{lbl}:\n\
             \x20 %p0_f_{sfx} = call <4 x i16> {pack_fn}(float %p_0, float %p_1, float %p_2, float %p_3)\n\
             \x20 %p1_f_{sfx} = call <4 x i16> {pack_fn}(float %p_4, float %p_5, float %p_6, float %p_7)\n"
        );
        for dt in 0..n_dt {
            let vf0 = format!("%vt0_{sfx}_{dt}");
            let vf1 = format!("%vt1_{sfx}_{dt}");
            let _ = writeln!(out, "  %oa_sc_{sfx}_{dt} = fmul <4 x float> %oa_{dt}, %alpha_v4");
            emit_lds_t_read_u16x4(
                out,
                &vf0,
                (&lds_vt_sym, lds_vt_elems),
                "%vt_base_0",
                512,
                dt,
                &format!("vtr0_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%oa_mid_{sfx}_{dt}"),
                (&vf0, &format!("%p0_f_{sfx}"), &format!("%oa_sc_{sfx}_{dt}")),
                is_f16_path,
                bf16_abi,
                &format!("pv0_{sfx}_{dt}"),
            );
            emit_lds_t_read_u16x4(
                out,
                &vf1,
                (&lds_vt_sym, lds_vt_elems),
                "%vt_base_1",
                512,
                dt,
                &format!("vtr1_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%oa_{sfx}_{dt}"),
                (&vf1, &format!("%p1_f_{sfx}"), &format!("%oa_mid_{sfx}_{dt}")),
                is_f16_path,
                bf16_abi,
                &format!("pv1_{sfx}_{dt}"),
            );
        }
        out.push_str("  br label %pv_done\n\n");
    }
    out.push_str("pv_done:\n");
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %oa_nxt_{dt} = phi <4 x float> [ %oa_h_{dt}, %pv_f16 ], [ %oa_b_{dt}, %pv_bf16 ]"
        );
    }
    let _ = write!(
        out,
        "{barrier}\
         \x20 br label %kt_latch\n\n\
         kt_latch:\n\
         \x20 %kt_next = add i32 %k_tile_base, 32\n\
         \x20 %kt_more = icmp sle i32 %kt_next, %k_max\n\
         \x20 br i1 %kt_more, label %kt_loop, label %store_out_done\n\n\
         store_out_zero:\n\
         \x20 br label %store_out\n\n\
         store_out_done:\n\
         \x20 br label %store_out\n\n\
         store_out:\n\
         \x20 %m_fin = phi float [ {neg_init}, %store_out_zero ], [ %m_new, %store_out_done ]\n\
         \x20 %l_fin = phi float [ 0.0, %store_out_zero ], [ %l_new, %store_out_done ]\n"
    );
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %o_fin_{dt} = phi <4 x float> [ zeroinitializer, %store_out_zero ], [ %oa_nxt_{dt}, %store_out_done ]"
        );
    }

    out.push_str(
        "  br i1 %q_valid, label %do_store_out, label %exit\n\n\
         do_store_out:\n\
         \x20 %has_l = fcmp ogt float %l_fin, 0.0\n\
         \x20 %l_safe = select i1 %has_l, float %l_fin, float 1.0\n\
         \x20 %inv_l_raw = fdiv float 1.0, %l_safe\n\
         \x20 %inv_l = select i1 %has_l, float %inv_l_raw, float 0.0\n\
         \x20 %iv0 = insertelement <4 x float> poison, float %inv_l, i32 0\n\
         \x20 %inv_l_v4 = shufflevector <4 x float> %iv0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %o_v1 = mul i64 %qg64, %o_s1\n\
         \x20 %o_vh = mul i64 %hq64, %o_s2\n\
         \x20 %o_rb_vq = add i64 %o_v1, %o_vh\n\
         \x20 %o_b0 = mul i64 %b64, %o_s0\n\
         \x20 %o_b1 = mul i64 %qr64, %o_s1\n\
         \x20 %o_b01 = add i64 %o_b0, %o_b1\n\
         \x20 %o_rb_4d = add i64 %o_b01, %o_vh\n\
         \x20 %o_rb = select i1 %is_vq, i64 %o_rb_vq, i64 %o_rb_4d\n",
    );
    for dt in 0..n_dt {
        let dt_off = dt * 16;
        let _ = write!(
            out,
            "  %od_{dt} = add nuw i32 %lk, {dt_off}\n\
             \x20 %on_{dt} = fmul <4 x float> %o_fin_{dt}, %inv_l_v4\n\
             \x20 call void @__amda_store_frag4_or_tail(ptr addrspace(1) %out_ptr, i64 %o_rb, i32 %od_{dt}, i32 %head_dim, <4 x float> %on_{dt}, i1 %is_f16)\n"
        );
    }
    let _ = write!(
        out,
        "  %lse_pi = ptrtoint ptr addrspace(1) %lse_ptr to i64\n\
         \x20 %has_lse = icmp ne i64 %lse_pi, 0\n\
         \x20 %is_lg0 = icmp eq i32 %lg, 0\n\
         \x20 %do_lse = and i1 %has_lse, %is_lg0\n\
         \x20 br i1 %do_lse, label %st_lse, label %exit\n\n\
         st_lse:\n\
         \x20 %lg2_l = call float @llvm.log2.f32(float %l_safe)\n\
         \x20 %lse_calc = call float @llvm.fma.f32(float %lg2_l, float {ln_2}, float %m_fin)\n\
         \x20 %lse_out = select i1 %has_l, float %lse_calc, float {pos_inf}\n\
         \x20 %lse_gp = getelementptr inbounds float, ptr addrspace(1) %lse_ptr, i64 %lse_idx\n\
         \x20 store float %lse_out, ptr addrspace(1) %lse_gp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

/// Emits a CDNA2/3/4 `Br = 64` (`4` Wave64s × `16` query rows), `Bc = 16` Hardware Matrix-Core
/// (`v_mfma_f32_16x16x16{f16,bf16}`) zero-atomic `dQ` kernel with zero-padding 0-way-bank-conflict
/// `lds_k`, `lds_v`, and transposed `lds_k_t` (`ds_read_b64`, 0 `ds_read_u16`).
fn emit_bwd_dq_cdna_mfma_kernel(out: &mut String, cfg: CdnaMfmaEmitCfg<'_>) {
    let CdnaMfmaEmitCfg {
        name,
        log2_e,
        n_dt,
        bf16_abi,
        barrier,
        fixed_dtype,
        fn_attr,
    } = cfg;
    let d_max = n_dt * 16;
    let lds_elems = 16 * d_max;
    let ld_passes = n_dt / 8;
    let neg_128 = llvm_f32_hex(0xC300_0000);
    let lds_k_sym = format!("{name}.lds_k");
    let lds_v_sym = format!("{name}.lds_v");
    let lds_kt_sym = format!("{name}.lds_kt");
    let is_f16_expr = is_f16_llvm_expr(fixed_dtype);

    let _ = write!(
        out,
        "@{lds_k_sym} = internal addrspace(3) global [{lds_elems} x i16] undef, align 16\n\
         @{lds_v_sym} = internal addrspace(3) global [{lds_elems} x i16] undef, align 16\n\
         @{lds_kt_sym} = internal addrspace(3) global [{lds_elems} x i16] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) %dout_ptr,\n\
         \x20 ptr addrspace(1) %q_ptr,\n\
         \x20 ptr addrspace(1) %k_ptr,\n\
         \x20 ptr addrspace(1) %v_ptr,\n\
         \x20 ptr addrspace(1) %lse_ptr,\n\
         \x20 ptr addrspace(1) %d_ptr,\n\
         \x20 ptr addrspace(1) %dq_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_q_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_k_ptr,\n\
         \x20 i64 %do_s0, i64 %do_s1, i64 %do_s2,\n\
         \x20 i64 %q_s0, i64 %q_s1, i64 %q_s2,\n\
         \x20 i64 %k_s0, i64 %k_s1, i64 %k_s2,\n\
         \x20 i64 %v_s0, i64 %v_s1, i64 %v_s2,\n\
         \x20 i64 %dq_s0, i64 %dq_s1, i64 %dq_s2,\n\
         \x20 i32 %batch_offset, i32 %total_q, i32 %seqlen_q_const, i32 %seqlen_k_const,\n\
         \x20 i32 %num_heads_q, i32 %num_heads_kv, i32 %head_dim,\n\
         \x20 float %softmax_scale, i32 %is_causal, i32 %window_left, i32 %window_right,\n\
         \x20 float %softcap, i32 %dtype) {fn_attr} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wgy = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_tile = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wgy, %batch_offset\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl nuw i32 %lg, 2\n\
         \x20 %l16_m7 = and i32 %l16, 7\n\
         \x20 %l16_s3 = lshr i32 %l16, 3\n\
         \x20 %l16_b3 = and i32 %l16_s3, 1\n\
         \x20 %ld_row = lshr i32 %tid, 4\n\
         \x20 %ld_c16 = and i32 %tid, 15\n\
         \x20 %ld_col0 = shl nuw i32 %ld_c16, 3\n\
         \x20 %ld_rm7 = and i32 %ld_row, 7\n\
         \x20 %ld_sc16 = xor i32 %ld_c16, %ld_rm7\n\
         \x20 %ld_sco = shl nuw i32 %ld_sc16, 3\n\
         \x20 %ld_rbase = mul nuw i32 %ld_row, {d_max}\n\
         \x20 %ld_lds_base0 = add nuw i32 %ld_rbase, %ld_sco\n\
         \x20 %ld_cb3 = lshr i32 %ld_c16, 3\n\
         \x20 %ld_rb3 = lshr i32 %ld_row, 3\n\
         \x20 %ld_fx = xor i32 %ld_cb3, %ld_rb3\n\
         \x20 %ld_flip = and i32 %ld_fx, 1\n\
         \x20 %ld_c8 = lshr i32 %ld_row, 2\n\
         \x20 %ld_d2_0 = shl nuw i32 %ld_c16, 1\n\
         \x20 %ld_d2_lo = and i32 %ld_d2_0, 3\n\
         \x20 %ld_d2_hi = xor i32 %ld_d2_lo, 1\n\
         \x20 %ld_c8_lox = xor i32 %ld_c8, %ld_d2_lo\n\
         \x20 %ld_c8_hix = xor i32 %ld_c8, %ld_d2_hi\n\
         \x20 %ld_c8_lo = shl nuw i32 %ld_c8_lox, 2\n\
         \x20 %ld_c8_hi = shl nuw i32 %ld_c8_hix, 2\n\
         \x20 %ld_rlo = and i32 %ld_row, 3\n\
         \x20 %lds_row_l16 = mul nuw i32 %l16, {d_max}\n\
         \x20 %t16_l16_r = shl nuw i32 %l16, 4\n\
         \x20 %t16_d2 = lshr i32 %l16, 2\n\
         \x20 %t16_c8x = xor i32 %lg, %t16_d2\n\
         \x20 %t16_c8o = shl nuw i32 %t16_c8x, 2\n\
         \x20 %t16_base = add nuw i32 %t16_l16_r, %t16_c8o\n\
         \x20 %raw_q_tile = shl i32 %wg_tile, 6\n\
         \x20 %is_f16 = {is_f16_expr}\n\
         \x20 %b64 = zext i32 %b to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hd_full = icmp eq i32 %head_dim, {d_max}\n\
         \x20 %kp_i = ptrtoint ptr addrspace(1) %k_ptr to i64\n\
         \x20 %vp_i = ptrtoint ptr addrspace(1) %v_ptr to i64\n\
         \x20 %kvp_or = or i64 %kp_i, %vp_i\n\
         \x20 %kvp_al = and i64 %kvp_or, 15\n\
         \x20 %kvp_ok = icmp eq i64 %kvp_al, 0\n\
         \x20 %ks_or0 = or i64 %k_s0, %k_s1\n\
         \x20 %ks_or1 = or i64 %ks_or0, %k_s2\n\
         \x20 %vs_or0 = or i64 %v_s0, %v_s1\n\
         \x20 %vs_or1 = or i64 %vs_or0, %v_s2\n\
         \x20 %kvs_or = or i64 %ks_or1, %vs_or1\n\
         \x20 %kvs_al = and i64 %kvs_or, 7\n\
         \x20 %kvs_ok = icmp eq i64 %kvs_al, 0\n\
         \x20 %fkv_0 = and i1 %hd_full, %kvp_ok\n\
         \x20 %fast_kv = and i1 %fkv_0, %kvs_ok\n\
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
         \x20 %tile_oob = icmp uge i32 %raw_q_tile, %seqlen_q_b\n\
         \x20 br i1 %tile_oob, label %exit, label %k_resolve\n\n\
         k_resolve:\n\
         \x20 %sq_pad = add i32 %seqlen_q_b, 63\n\
         \x20 %act_tiles = lshr i32 %sq_pad, 6\n\
         \x20 %half_tiles = lshr i32 %act_tiles, 1\n\
         \x20 %in_first = icmp ult i32 %wg_tile, %half_tiles\n\
         \x20 %at_m1 = sub i32 %act_tiles, 1\n\
         \x20 %rev_first = sub i32 %at_m1, %wg_tile\n\
         \x20 %rev_second = sub i32 %wg_tile, %half_tiles\n\
         \x20 %tile_lpt = select i1 %in_first, i32 %rev_first, i32 %rev_second\n\
         \x20 %caus_nz = icmp ne i32 %is_causal, 0\n\
         \x20 %wgx_eff = select i1 %caus_nz, i32 %tile_lpt, i32 %wg_tile\n\
         \x20 %q_tile_start = shl i32 %wgx_eff, 6\n\
         \x20 %wave_q_off = shl nuw i32 %wave, 4\n\
         \x20 %q_wave_base = add i32 %q_tile_start, %wave_q_off\n\
         \x20 %q_row = add i32 %q_wave_base, %l16\n\
         \x20 %q_valid = icmp ult i32 %q_row, %seqlen_q_b\n\
         \x20 %qg32 = add i32 %q_start, %q_row\n\
         \x20 %qg64 = zext i32 %qg32 to i64\n\
         \x20 %qr64 = zext i32 %q_row to i64\n\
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
         \x20 %sk_zero = icmp eq i32 %seqlen_k_b, 0\n\
         \x20 br i1 %sk_zero, label %store_dq_zero, label %calc_k_window\n\n\
         calc_k_window:\n\
         \x20 %qt_end_cand = add i32 %q_tile_start, 64\n\
         \x20 %qt_end = call i32 @llvm.umin.i32(i32 %qt_end_cand, i32 %seqlen_q_b)\n\
         \x20 %i_max = sub i32 %qt_end, 1\n\
         \x20 %delta_sk_sq = sub i32 %seqlen_k_b, %seqlen_q_b\n\
         \x20 %eff_wr = select i1 %caus_nz, i32 0, i32 %window_right\n\
         \x20 %wl_ge0 = icmp sge i32 %window_left, 0\n\
         \x20 %km_t1 = add i32 %q_tile_start, %delta_sk_sq\n\
         \x20 %km_t2 = sub i32 %km_t1, %window_left\n\
         \x20 %km_clamped = call i32 @llvm.smax.i32(i32 %km_t2, i32 0)\n\
         \x20 %k_min = select i1 %wl_ge0, i32 %km_clamped, i32 0\n\
         \x20 %sk_m1 = sub i32 %seqlen_k_b, 1\n\
         \x20 %wr_ge0 = icmp sge i32 %eff_wr, 0\n\
         \x20 %kx_t1 = add i32 %i_max, %delta_sk_sq\n\
         \x20 %kx_t2 = add i32 %kx_t1, %eff_wr\n\
         \x20 %kx_clamped = call i32 @llvm.smin.i32(i32 %kx_t2, i32 %sk_m1)\n\
         \x20 %k_max = select i1 %wr_ge0, i32 %kx_clamped, i32 %sk_m1\n\
         \x20 %k_nonempty = icmp sle i32 %k_min, %k_max\n\
         \x20 br i1 %k_nonempty, label %load_q_regs, label %store_dq_zero\n\n\
         load_q_regs:\n\
         \x20 %center_i = add i32 %q_row, %delta_sk_sq\n\
         \x20 %cmin_raw = sub i32 %center_i, %window_left\n\
         \x20 %cmin_cl = call i32 @llvm.smax.i32(i32 %cmin_raw, i32 0)\n\
         \x20 %c_min = select i1 %wl_ge0, i32 %cmin_cl, i32 0\n\
         \x20 %cmax_raw = add i32 %center_i, %eff_wr\n\
         \x20 %cmax_cl = call i32 @llvm.smin.i32(i32 %cmax_raw, i32 %sk_m1)\n\
         \x20 %c_max = select i1 %wr_ge0, i32 %cmax_cl, i32 %sk_m1\n\
         \x20 %q_wave_hi = add i32 %q_wave_base, 15\n\
         \x20 %w_qok = icmp ult i32 %q_wave_hi, %seqlen_q_b\n\
         \x20 %w_ctr_hi = add i32 %q_wave_hi, %delta_sk_sq\n\
         \x20 %w_cmn_r = sub i32 %w_ctr_hi, %window_left\n\
         \x20 %w_cmn_c = call i32 @llvm.smax.i32(i32 %w_cmn_r, i32 0)\n\
         \x20 %w_cmin = select i1 %wl_ge0, i32 %w_cmn_c, i32 0\n\
         \x20 %w_ctr_lo = add i32 %q_wave_base, %delta_sk_sq\n\
         \x20 %w_cmx_r = add i32 %w_ctr_lo, %eff_wr\n\
         \x20 %w_cmx_c = call i32 @llvm.smin.i32(i32 %w_cmx_r, i32 %sk_m1)\n\
         \x20 %w_cmax = select i1 %wr_ge0, i32 %w_cmx_c, i32 %sk_m1\n\
         \x20 %has_scap = fcmp ogt float %softcap, 0.0\n\
         \x20 %no_scap = fcmp ole float %softcap, 0.0\n\
         \x20 %w_fast_en = and i1 %w_qok, %no_scap\n\
         \x20 %scale_lg2 = fmul float %softmax_scale, {log2_e}\n\
         \x20 %gqa_ratio = udiv i32 %num_heads_q, %num_heads_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_ratio\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %nhq64 = zext i32 %num_heads_q to i64\n\
         \x20 %tq64 = zext i32 %total_q to i64\n\
         \x20 %sqc64 = zext i32 %seqlen_q_const to i64\n\
         \x20 %q_v1 = mul i64 %qg64, %q_s1\n\
         \x20 %q_vh = mul i64 %hq64, %q_s2\n\
         \x20 %q_rb_vq = add i64 %q_v1, %q_vh\n\
         \x20 %q_b0 = mul i64 %b64, %q_s0\n\
         \x20 %q_b1 = mul i64 %qr64, %q_s1\n\
         \x20 %q_b01 = add i64 %q_b0, %q_b1\n\
         \x20 %q_rb_4d = add i64 %q_b01, %q_vh\n\
         \x20 %q_rb = select i1 %is_vq, i64 %q_rb_vq, i64 %q_rb_4d\n\
         \x20 %do_v1 = mul i64 %qg64, %do_s1\n\
         \x20 %do_vh = mul i64 %hq64, %do_s2\n\
         \x20 %do_rb_vq = add i64 %do_v1, %do_vh\n\
         \x20 %do_b0 = mul i64 %b64, %do_s0\n\
         \x20 %do_b1 = mul i64 %qr64, %do_s1\n\
         \x20 %do_b01 = add i64 %do_b0, %do_b1\n\
         \x20 %do_rb_4d = add i64 %do_b01, %do_vh\n\
         \x20 %do_rb = select i1 %is_vq, i64 %do_rb_vq, i64 %do_rb_4d\n\
         \x20 %k_vh = mul i64 %hkv64, %k_s2\n\
         \x20 %v_vh = mul i64 %hkv64, %v_s2\n\
         \x20 %k_b0h = mul i64 %b64, %k_s0\n\
         \x20 %v_b0h = mul i64 %b64, %v_s0\n\
         \x20 %k_b0 = add i64 %k_b0h, %k_vh\n\
         \x20 %v_b0 = add i64 %v_b0h, %v_vh\n\
         \x20 %lse_v1 = mul i64 %hq64, %tq64\n\
         \x20 %lse_idx_vq = add i64 %lse_v1, %qg64\n\
         \x20 %lse_b0 = mul i64 %b64, %nhq64\n\
         \x20 %lse_b1 = add i64 %lse_b0, %hq64\n\
         \x20 %lse_b2 = mul i64 %lse_b1, %sqc64\n\
         \x20 %lse_idx_4d = add i64 %lse_b2, %qr64\n\
         \x20 %lse_idx = select i1 %is_vq, i64 %lse_idx_vq, i64 %lse_idx_4d\n"
    );

    for dt in 0..n_dt {
        let dt_off = dt * 16;
        let _ = write!(
            out,
            "  %qd_{dt} = add nuw i32 %lk, {dt_off}\n\
             \x20 %qf_{dt} = call <4 x i16> @__amda_load_frag4_u16(ptr addrspace(1) %q_ptr, i64 %q_rb, i32 %qd_{dt}, i32 %head_dim, i1 %q_valid)\n\
             \x20 %dof_{dt} = call <4 x i16> @__amda_load_frag4_u16(ptr addrspace(1) %dout_ptr, i64 %do_rb, i32 %qd_{dt}, i32 %head_dim, i1 %q_valid)\n"
        );
    }
    for p in 0..ld_passes {
        let col_off = p * 128;
        let _ = writeln!(out, "  %ldc_{p} = add nuw i32 %ld_col0, {col_off}");
    }

    let _ = write!(
        out,
        "  br i1 %q_valid, label %do_ld_lsed, label %zero_ld_lsed\n\n\
         do_ld_lsed:\n\
         \x20 %lse_gp = getelementptr inbounds float, ptr addrspace(1) %lse_ptr, i64 %lse_idx\n\
         \x20 %lse_gv = load float, ptr addrspace(1) %lse_gp, align 4\n\
         \x20 %d_gp = getelementptr inbounds float, ptr addrspace(1) %d_ptr, i64 %lse_idx\n\
         \x20 %d_gv = load float, ptr addrspace(1) %d_gp, align 4\n\
         \x20 br label %lsed_ready\n\n\
         zero_ld_lsed:\n\
         \x20 br label %lsed_ready\n\n\
         lsed_ready:\n\
         \x20 %lse_i = phi float [ %lse_gv, %do_ld_lsed ], [ 0.0, %zero_ld_lsed ]\n\
         \x20 %d_i = phi float [ %d_gv, %do_ld_lsed ], [ 0.0, %zero_ld_lsed ]\n\
         \x20 %lse_lg2_i = fmul float %lse_i, {log2_e}\n\
         \x20 %neg_lse_lg2 = fneg float %lse_lg2_i\n\
         \x20 br label %kt_loop\n\n\
         kt_loop:\n\
         \x20 %k_tile_base = phi i32 [ %k_min, %lsed_ready ], [ %kt_next, %kt_latch ]\n"
    );
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %dqa_{dt} = phi <4 x float> [ zeroinitializer, %lsed_ready ], [ %dqa_nxt_{dt}, %kt_latch ]"
        );
    }

    out.push_str(
        "  %k_col_ld = add i32 %k_tile_base, %ld_row\n\
         \x20 %k_ld_ok = icmp sle i32 %k_col_ld, %k_max\n\
         \x20 %kg_ld32 = add i32 %k_start, %k_col_ld\n\
         \x20 %kg_ld64 = zext i32 %kg_ld32 to i64\n\
         \x20 %kc_ld64 = zext i32 %k_col_ld to i64\n\
         \x20 %k_v1 = mul i64 %kg_ld64, %k_s1\n\
         \x20 %k_rb_vk = add i64 %k_v1, %k_vh\n\
         \x20 %k_b1 = mul i64 %kc_ld64, %k_s1\n\
         \x20 %k_rb_4d = add i64 %k_b0, %k_b1\n\
         \x20 %k_rb = select i1 %is_vk, i64 %k_rb_vk, i64 %k_rb_4d\n\
         \x20 %v_v1 = mul i64 %kg_ld64, %v_s1\n\
         \x20 %v_rb_vk = add i64 %v_v1, %v_vh\n\
         \x20 %v_b1 = mul i64 %kc_ld64, %v_s1\n\
         \x20 %v_rb_4d = add i64 %v_b0, %v_b1\n\
         \x20 %v_rb = select i1 %is_vk, i64 %v_rb_vk, i64 %v_rb_4d\n",
    );
    let mut load_names: Vec<(String, &'static str, &'static str, String, &'static str)> = Vec::new();
    for p in 0..ld_passes {
        load_names.push((format!("%kr8_{p}"), "%k_ptr", "%k_rb", format!("%ldc_{p}"), "%k_ld_ok"));
        load_names.push((format!("%vr8_{p}"), "%v_ptr", "%v_rb", format!("%ldc_{p}"), "%k_ld_ok"));
    }
    let load_refs: Vec<(&str, &str, &str, &str, &str)> = load_names
        .iter()
        .map(|(a, b, c, d, e)| (a.as_str(), *b, *c, d.as_str(), *e))
        .collect();
    emit_fast_or_slow_raw8_loads(out, "%fast_kv", "%head_dim", &load_refs, "dkvl");
    for p in 0..ld_passes {
        emit_lds_row_write_u16x8(
            out,
            (&lds_k_sym, lds_elems, d_max),
            &format!("%kr8_{p}"),
            "%ld_lds_base0",
            "%ld_flip",
            p,
            &format!("dkw_{p}"),
        );
        emit_lds_row_write_u16x8(
            out,
            (&lds_v_sym, lds_elems, d_max),
            &format!("%vr8_{p}"),
            "%ld_lds_base0",
            "%ld_flip",
            p,
            &format!("dvw_{p}"),
        );
        emit_lds_t16_write_u16x8(
            out,
            (&lds_kt_sym, lds_elems),
            &format!("%kr8_{p}"),
            &format!("%ldc_{p}"),
            ("%ld_c8_lo", "%ld_c8_hi"),
            "%ld_rlo",
            &format!("dktw_{p}"),
        );
    }
    out.push_str(barrier);

    // Steps 1 & 2: S[q_off = l16, c = lk + 0..3] and dP[q_off = l16, c = lk + 0..3] via ds_read_b64.
    out.push_str("  br i1 %is_f16, label %sdp_f16, label %sdp_bf16\n\n");
    for (is_f16_path, lbl, sfx) in [(true, "sdp_f16", "h"), (false, "sdp_bf16", "b")] {
        let _ = writeln!(out, "{lbl}:");
        for dt in 0..n_dt {
            let s_in = if dt == 0 {
                "zeroinitializer".to_owned()
            } else {
                format!("%s_{sfx}_{}", dt - 1)
            };
            let dp_in = if dt == 0 {
                "zeroinitializer".to_owned()
            } else {
                format!("%dp_{sfx}_{}", dt - 1)
            };
            emit_lds_row_read_u16x4(
                out,
                &format!("%kf_{sfx}_{dt}"),
                (&lds_k_sym, lds_elems, d_max),
                "%lds_row_l16",
                (0, dt),
                ("%l16_m7", "%lg", "%l16_b3"),
                &format!("dqkr_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%s_{sfx}_{dt}"),
                (&format!("%kf_{sfx}_{dt}"), &format!("%qf_{dt}"), &s_in),
                is_f16_path,
                bf16_abi,
                &format!("sm_{sfx}_{dt}"),
            );
            emit_lds_row_read_u16x4(
                out,
                &format!("%vf_{sfx}_{dt}"),
                (&lds_v_sym, lds_elems, d_max),
                "%lds_row_l16",
                (0, dt),
                ("%l16_m7", "%lg", "%l16_b3"),
                &format!("dqvr_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%dp_{sfx}_{dt}"),
                (&format!("%vf_{sfx}_{dt}"), &format!("%dof_{dt}"), &dp_in),
                is_f16_path,
                bf16_abi,
                &format!("dpm_{sfx}_{dt}"),
            );
        }
        out.push_str("  br label %sdp_done\n\n");
    }
    let last_dt = n_dt - 1;
    let _ = write!(
        out,
        "sdp_done:\n\
         \x20 %s_vec = phi <4 x float> [ %s_h_{last_dt}, %sdp_f16 ], [ %s_b_{last_dt}, %sdp_bf16 ]\n\
         \x20 %dp_vec = phi <4 x float> [ %dp_h_{last_dt}, %sdp_f16 ], [ %dp_b_{last_dt}, %sdp_bf16 ]\n"
    );

    // Step 3: unscaled dS with wave-uniform unmasked interior fast-path (pre-scaled log2_e FMA).
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %sr_{e} = extractelement <4 x float> %s_vec, i32 {e}\n\
             \x20 %dpr_{e} = extractelement <4 x float> %dp_vec, i32 {e}\n"
        );
    }
    out.push_str(
        "  %kt_hi_dq = add i32 %k_tile_base, 15\n\
         \x20 %u0_dq = icmp sge i32 %k_tile_base, %w_cmin\n\
         \x20 %u1_dq = icmp sle i32 %kt_hi_dq, %w_cmax\n\
         \x20 %u2_dq = icmp sle i32 %kt_hi_dq, %k_max\n\
         \x20 %u01_dq = and i1 %u0_dq, %u1_dq\n\
         \x20 %u012_dq = and i1 %u01_dq, %u2_dq\n\
         \x20 %is_unmasked_dq = and i1 %w_fast_en, %u012_dq\n\
         \x20 br i1 %is_unmasked_dq, label %dq_sm_fast, label %dq_sm_masked\n\n\
         dq_sm_fast:\n",
    );
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %dq_ef_{e} = call float @llvm.fma.f32(float %sr_{e}, float %scale_lg2, float %neg_lse_lg2)\n\
             \x20 %dq_pf_{e} = call float @llvm.exp2.f32(float %dq_ef_{e})\n\
             \x20 %dq_dmf_{e} = fsub float %dpr_{e}, %d_i\n\
             \x20 %ds_f_{e} = fmul float %dq_pf_{e}, %dq_dmf_{e}\n"
        );
    }
    out.push_str("  br label %dq_ds_done\n\ndq_sm_masked:\n");
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %lke_{e} = add nuw i32 %lk, {e}\n\
             \x20 %jcol_{e} = add i32 %k_tile_base, %lke_{e}\n\
             \x20 %jok_{e} = icmp sle i32 %jcol_{e}, %k_max\n\
             \x20 %ge_cm_{e} = icmp sge i32 %jcol_{e}, %c_min\n\
             \x20 %le_cm_{e} = icmp sle i32 %jcol_{e}, %c_max\n\
             \x20 %in_w_{e} = and i1 %ge_cm_{e}, %le_cm_{e}\n\
             \x20 %qj_ok_{e} = and i1 %q_valid, %jok_{e}\n\
             \x20 %val_{e} = and i1 %qj_ok_{e}, %in_w_{e}\n\
             \x20 %u_{e} = fmul float %sr_{e}, %softmax_scale\n"
        );
    }
    out.push_str("  br i1 %has_scap, label %dq_scap_all, label %dq_noscap_all\n\ndq_scap_all:\n");
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %sca_{e} = fdiv float %u_{e}, %softcap\n\
             \x20 %sct_{e} = call float @__amda_tanh_f32(float %sca_{e})\n\
             \x20 %scc_{e} = fmul float %sct_{e}, %softcap\n\
             \x20 %sct2_{e} = fmul float %sct_{e}, %sct_{e}\n\
             \x20 %sch2_{e} = fsub float 1.0, %sct2_{e}\n"
        );
    }
    out.push_str("  br label %ds_ready\n\ndq_noscap_all:\n  br label %ds_ready\n\nds_ready:\n");
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %sij_{e} = phi float [ %scc_{e}, %dq_scap_all ], [ %u_{e}, %dq_noscap_all ]\n\
             \x20 %sech2_{e} = phi float [ %sch2_{e}, %dq_scap_all ], [ 1.0, %dq_noscap_all ]\n"
        );
    }
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %lse_sf_{e} = select i1 %val_{e}, float %lse_i, float 0.0\n\
             \x20 %d_sf_{e} = select i1 %val_{e}, float %d_i, float 0.0\n\
             \x20 %df_raw_{e} = fsub float %sij_{e}, %lse_sf_{e}\n\
             \x20 %df_cl_{e} = call float @llvm.maxnum.f32(float %df_raw_{e}, float {neg_128})\n\
             \x20 %df_sf_{e} = select i1 %val_{e}, float %df_cl_{e}, float {neg_128}\n\
             \x20 %df_lg2_{e} = fmul float %df_sf_{e}, {log2_e}\n\
             \x20 %p_exp_{e} = call float @llvm.exp2.f32(float %df_lg2_{e})\n\
             \x20 %p_{e} = select i1 %val_{e}, float %p_exp_{e}, float 0.0\n\
             \x20 %dp_md_{e} = fsub float %dpr_{e}, %d_sf_{e}\n\
             \x20 %ds_t1_{e} = fmul float %p_{e}, %dp_md_{e}\n\
             \x20 %ds_raw_{e} = fmul float %ds_t1_{e}, %sech2_{e}\n\
             \x20 %ds_m_{e} = select i1 %val_{e}, float %ds_raw_{e}, float 0.0\n"
        );
    }
    out.push_str("  br label %dq_ds_done\n\ndq_ds_done:\n");
    for e in 0..4u32 {
        let _ = writeln!(
            out,
            "  %ds_{e} = phi float [ %ds_f_{e}, %dq_sm_fast ], [ %ds_m_{e}, %ds_ready ]"
        );
    }

    // Step 4: dQ += mfma(K^T, dS) using format-specific pack and 0-conflict ds_read_b64 from lds_kt.
    out.push_str("  br i1 %is_f16, label %dq_f16, label %dq_bf16\n\n");
    for (is_f16_path, lbl, sfx, pack_fn) in [
        (true, "dq_f16", "h", "@__amda_pack4_f32_to_f16"),
        (false, "dq_bf16", "b", "@__amda_pack4_f32_to_bf16"),
    ] {
        let _ = write!(
            out,
            "{lbl}:\n\
             \x20 %ds_f_{sfx} = call <4 x i16> {pack_fn}(float %ds_0, float %ds_1, float %ds_2, float %ds_3)\n"
        );
        for dt in 0..n_dt {
            let ktf = format!("%kt_{sfx}_{dt}");
            emit_lds_t_read_u16x4(
                out,
                &ktf,
                (&lds_kt_sym, lds_elems),
                "%t16_base",
                256,
                dt,
                &format!("ktr_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%dqa_{sfx}_{dt}"),
                (&ktf, &format!("%ds_f_{sfx}"), &format!("%dqa_{dt}")),
                is_f16_path,
                bf16_abi,
                &format!("dqm_{sfx}_{dt}"),
            );
        }
        out.push_str("  br label %dq_done\n\n");
    }
    out.push_str("dq_done:\n");
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %dqa_nxt_{dt} = phi <4 x float> [ %dqa_h_{dt}, %dq_f16 ], [ %dqa_b_{dt}, %dq_bf16 ]"
        );
    }

    let _ = write!(
        out,
        "{barrier}\
         \x20 br label %kt_latch\n\n\
         kt_latch:\n\
         \x20 %kt_next = add i32 %k_tile_base, 16\n\
         \x20 %kt_more = icmp sle i32 %kt_next, %k_max\n\
         \x20 br i1 %kt_more, label %kt_loop, label %store_dq_done\n\n\
         store_dq_zero:\n\
         \x20 br label %store_dq\n\n\
         store_dq_done:\n\
         \x20 br label %store_dq\n\n\
         store_dq:\n"
    );
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %dq_fin_{dt} = phi <4 x float> [ zeroinitializer, %store_dq_zero ], [ %dqa_nxt_{dt}, %store_dq_done ]"
        );
    }
    out.push_str(
        "  br i1 %q_valid, label %do_store_dq, label %exit\n\n\
         do_store_dq:\n\
         \x20 %sc0 = insertelement <4 x float> poison, float %softmax_scale, i32 0\n\
         \x20 %scale_v4 = shufflevector <4 x float> %sc0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %dq_v1 = mul i64 %qg64, %dq_s1\n\
         \x20 %dq_vh = mul i64 %hq64, %dq_s2\n\
         \x20 %dq_rb_vq = add i64 %dq_v1, %dq_vh\n\
         \x20 %dq_b0 = mul i64 %b64, %dq_s0\n\
         \x20 %dq_b1 = mul i64 %qr64, %dq_s1\n\
         \x20 %dq_b01 = add i64 %dq_b0, %dq_b1\n\
         \x20 %dq_rb_4d = add i64 %dq_b01, %dq_vh\n\
         \x20 %dq_rb = select i1 %is_vq, i64 %dq_rb_vq, i64 %dq_rb_4d\n",
    );
    for dt in 0..n_dt {
        let dt_off = dt * 16;
        let _ = write!(
            out,
            "  %dqd_{dt} = add nuw i32 %lk, {dt_off}\n\
             \x20 %dqs_{dt} = fmul <4 x float> %dq_fin_{dt}, %scale_v4\n\
             \x20 call void @__amda_store_frag4_or_tail(ptr addrspace(1) %dq_ptr, i64 %dq_rb, i32 %dqd_{dt}, i32 %head_dim, <4 x float> %dqs_{dt}, i1 %is_f16)\n"
        );
    }
    out.push_str(
        "  br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

/// Emits a CDNA2/3/4 `Bc = 64` (`4` Wave64s × `16` key/value cols), `Br = 16` Hardware Matrix-Core
/// (`v_mfma_f32_16x16x16{f16,bf16}`) zero-atomic `dK, dV` kernel using the compact 2-buffer padded
/// LDS layout (`8.8/17.0 KiB`, 3–4 WGs/CU) with aligned fast-path loads, hoisted base offsets,
/// single hoisted softcap branch, and format-specific `P^T`/`dS^T` packing.
fn emit_bwd_dkv_cdna_mfma_kernel(out: &mut String, cfg: CdnaMfmaEmitCfg<'_>) {
    let CdnaMfmaEmitCfg {
        name,
        log2_e,
        n_dt,
        bf16_abi,
        barrier,
        fixed_dtype,
        fn_attr,
    } = cfg;
    let d_max = n_dt * 16;
    let lds_stride = d_max + 8;
    let lds_elems = 16 * lds_stride;
    let ld_passes = n_dt / 8;
    let neg_128 = llvm_f32_hex(0xC300_0000);
    let lds_q_sym = format!("{name}.lds_q");
    let lds_do_sym = format!("{name}.lds_do");
    let lds_lse_sym = format!("{name}.lds_lse");
    let lds_d_sym = format!("{name}.lds_d");
    let is_f16_expr = is_f16_llvm_expr(fixed_dtype);

    let _ = write!(
        out,
        "@{lds_q_sym} = internal addrspace(3) global [{lds_elems} x i16] undef, align 16\n\
         @{lds_do_sym} = internal addrspace(3) global [{lds_elems} x i16] undef, align 16\n\
         @{lds_lse_sym} = internal addrspace(3) global [16 x float] undef, align 16\n\
         @{lds_d_sym} = internal addrspace(3) global [16 x float] undef, align 16\n\n\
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
         \x20 float %softcap, i32 %dtype) {fn_attr} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wgy = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_yb = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_tile = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wg_yb, %batch_offset\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl nuw i32 %lg, 2\n\
         \x20 %ld_row = lshr i32 %tid, 4\n\
         \x20 %ld_c16 = and i32 %tid, 15\n\
         \x20 %ld_col0 = shl nuw i32 %ld_c16, 3\n\
         \x20 %ld_lds_r = mul nuw i32 %ld_row, {lds_stride}\n\
         \x20 %ld_lds_base0 = add nuw i32 %ld_lds_r, %ld_col0\n\
         \x20 %lds_r_l16 = mul nuw i32 %l16, {lds_stride}\n\
         \x20 %lds_row_lk = add nuw i32 %lds_r_l16, %lk\n\
         \x20 %lds_c_lk = mul nuw i32 %lk, {lds_stride}\n\
         \x20 %lds_lk_l16 = add nuw i32 %lds_c_lk, %l16\n\
         \x20 %raw_k_tile = shl i32 %wg_tile, 6\n\
         \x20 %is_f16 = {is_f16_expr}\n\
         \x20 %gqa_ws_i = ptrtoint ptr addrspace(1) %dq_accum_ptr to i64\n\
         \x20 %is_gqa_split = icmp ne i64 %gqa_ws_i, 0\n\
         \x20 %gqa_ratio = udiv i32 %num_heads_q, %num_heads_kv\n\
         \x20 %hkv_sp = udiv i32 %wgy, %gqa_ratio\n\
         \x20 %hkv = select i1 %is_gqa_split, i32 %hkv_sp, i32 %wgy\n\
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
         \x20 %tile_oob = icmp uge i32 %raw_k_tile, %seqlen_k_b\n\
         \x20 br i1 %tile_oob, label %exit, label %load_kv\n\n\
         load_kv:\n\
         \x20 %sk_pad = add i32 %seqlen_k_b, 63\n\
         \x20 %act_ktiles = lshr i32 %sk_pad, 6\n\
         \x20 %half_ktiles = lshr i32 %act_ktiles, 1\n\
         \x20 %k_in_first = icmp ult i32 %wg_tile, %half_ktiles\n\
         \x20 %akt_m1 = sub i32 %act_ktiles, 1\n\
         \x20 %k_off2 = sub i32 %wg_tile, %half_ktiles\n\
         \x20 %k_rev2 = sub i32 %akt_m1, %k_off2\n\
         \x20 %k_tile_lpt = select i1 %k_in_first, i32 %wg_tile, i32 %k_rev2\n\
         \x20 %caus_nz_k = icmp ne i32 %is_causal, 0\n\
         \x20 %kwgx_eff = select i1 %caus_nz_k, i32 %k_tile_lpt, i32 %wg_tile\n\
         \x20 %k_tile_start = shl i32 %kwgx_eff, 6\n\
         \x20 %wave_k_off = shl nuw i32 %wave, 4\n\
         \x20 %k_wave_base = add i32 %k_tile_start, %wave_k_off\n\
         \x20 %k_col = add i32 %k_wave_base, %l16\n\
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
         \x20 %v_rb = select i1 %is_vk, i64 %v_rb_vk, i64 %v_rb_4d\n"
    );

    for dt in 0..n_dt {
        let dt_off = dt * 16;
        let _ = write!(
            out,
            "  %kd_{dt} = add nuw i32 %lk, {dt_off}\n\
             \x20 %kf_{dt} = call <4 x i16> @__amda_load_frag4_u16(ptr addrspace(1) %k_ptr, i64 %k_rb, i32 %kd_{dt}, i32 %head_dim, i1 %k_valid)\n\
             \x20 %vf_{dt} = call <4 x i16> @__amda_load_frag4_u16(ptr addrspace(1) %v_ptr, i64 %v_rb, i32 %kd_{dt}, i32 %head_dim, i1 %k_valid)\n"
        );
    }

    out.push_str(
        "  %sq_zero = icmp eq i32 %seqlen_q_b, 0\n\
         \x20 br i1 %sq_zero, label %store_dk_dv_zero, label %calc_q_window\n\n\
         calc_q_window:\n\
         \x20 %kt_end_cand = add i32 %k_tile_start, 64\n\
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
         \x20 %hq_st_ns = mul i32 %hkv, %gqa_ratio\n\
         \x20 %hq_en_ns = add i32 %hq_st_ns, %gqa_ratio\n\
         \x20 %hq_en_sp = add nuw i32 %wgy, 1\n\
         \x20 %hq_start = select i1 %is_gqa_split, i32 %wgy, i32 %hq_st_ns\n\
         \x20 %hq_end = select i1 %is_gqa_split, i32 %hq_en_sp, i32 %hq_en_ns\n\
         \x20 %q_nonempty = icmp sle i32 %q_min, %q_max\n\
         \x20 br i1 %q_nonempty, label %hq_loop, label %store_dk_dv_zero\n\n\
         hq_loop:\n\
         \x20 %hq = phi i32 [ %hq_start, %calc_q_window ], [ %hq_next, %hq_latch ]\n",
    );
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %dk_h_{dt} = phi <4 x float> [ zeroinitializer, %calc_q_window ], [ %dk_ql_{dt}, %hq_latch ]\n\
             \x20 %dv_h_{dt} = phi <4 x float> [ zeroinitializer, %calc_q_window ], [ %dv_ql_{dt}, %hq_latch ]"
        );
    }
    out.push_str(
        "  %hq64 = zext i32 %hq to i64\n\
         \x20 %nhq64 = zext i32 %num_heads_q to i64\n\
         \x20 %tq64 = zext i32 %total_q to i64\n\
         \x20 %sqc64 = zext i32 %seqlen_q_const to i64\n\
         \x20 br label %qt_loop\n\n\
         qt_loop:\n\
         \x20 %q_tile_base = phi i32 [ %q_min, %hq_loop ], [ %qt_next, %qt_latch ]\n",
    );
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %dk_qt_{dt} = phi <4 x float> [ %dk_h_{dt}, %hq_loop ], [ %dk_nxt_{dt}, %qt_latch ]\n\
             \x20 %dv_qt_{dt} = phi <4 x float> [ %dv_h_{dt}, %hq_loop ], [ %dv_nxt_{dt}, %qt_latch ]"
        );
    }

    // Cooperatively stage 16 rows of Q and dO (256 threads) + 16 scalars of LSE and D (tid < 16).
    out.push_str(
        "  %q_row_ld = add i32 %q_tile_base, %ld_row\n\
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
         \x20 %do_rb = select i1 %is_vq, i64 %do_rb_vq, i64 %do_rb_4d\n",
    );
    for p in 0..ld_passes {
        let col_off = p * 128;
        let _ = write!(
            out,
            "  %ldc_{p} = add nuw i32 %ld_col0, {col_off}\n\
             \x20 %ldli_{p} = add nuw i32 %ld_lds_base0, {col_off}\n\
             \x20 %qr8_{p} = call <8 x i16> @__amda_load_raw8_u16(ptr addrspace(1) %q_ptr, i64 %q_rb, i32 %ldc_{p}, i32 %head_dim, i1 %q_ld_ok)\n\
             \x20 %dor8_{p} = call <8 x i16> @__amda_load_raw8_u16(ptr addrspace(1) %dout_ptr, i64 %do_rb, i32 %ldc_{p}, i32 %head_dim, i1 %q_ld_ok)\n\
             \x20 %lqp_{p} = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_q_sym}, i32 0, i32 %ldli_{p}\n\
             \x20 %ldop_{p} = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_do_sym}, i32 0, i32 %ldli_{p}\n\
             \x20 store <8 x i16> %qr8_{p}, ptr addrspace(3) %lqp_{p}, align 16\n\
             \x20 store <8 x i16> %dor8_{p}, ptr addrspace(3) %ldop_{p}, align 16\n"
        );
    }
    let _ = write!(
        out,
        "  %is_t16 = icmp ult i32 %tid, 16\n\
         \x20 br i1 %is_t16, label %chk_ld_lse, label %ld_tile_sync\n\n\
         chk_ld_lse:\n\
         \x20 %qls_row = add i32 %q_tile_base, %tid\n\
         \x20 %qls_ok = icmp sle i32 %qls_row, %q_max\n\
         \x20 br i1 %qls_ok, label %do_ld_lse, label %zero_ld_lse\n\n\
         do_ld_lse:\n\
         \x20 %qls_g32 = add i32 %q_start, %qls_row\n\
         \x20 %qls_g64 = zext i32 %qls_g32 to i64\n\
         \x20 %qls_r64 = zext i32 %qls_row to i64\n\
         \x20 %lse_v1 = mul i64 %hq64, %tq64\n\
         \x20 %lse_idx_vq = add i64 %lse_v1, %qls_g64\n\
         \x20 %lse_b0 = mul i64 %b64, %nhq64\n\
         \x20 %lse_b1 = add i64 %lse_b0, %hq64\n\
         \x20 %lse_b2 = mul i64 %lse_b1, %sqc64\n\
         \x20 %lse_idx_4d = add i64 %lse_b2, %qls_r64\n\
         \x20 %lse_idx = select i1 %is_vq, i64 %lse_idx_vq, i64 %lse_idx_4d\n\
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
         \x20 %llse_p = getelementptr inbounds [16 x float], ptr addrspace(3) @{lds_lse_sym}, i32 0, i32 %tid\n\
         \x20 store float %lse_sv, ptr addrspace(3) %llse_p, align 4\n\
         \x20 %ld_p = getelementptr inbounds [16 x float], ptr addrspace(3) @{lds_d_sym}, i32 0, i32 %tid\n\
         \x20 store float %d_sv, ptr addrspace(3) %ld_p, align 4\n\
         \x20 br label %ld_tile_sync\n\n\
         ld_tile_sync:\n\
         {barrier}"
    );

    // Steps 1 & 2: S[r = lk + 0..3, k_off = l16] = mfma(Q[r = l16, d], K[k_off = l16, d]),
    //              dP[r = lk + 0..3, k_off = l16] = mfma(dO[r = l16, d], V[k_off = l16, d])
    out.push_str("  br i1 %is_f16, label %sdp_f16, label %sdp_bf16\n\n");
    for (is_f16_path, lbl, sfx) in [(true, "sdp_f16", "h"), (false, "sdp_bf16", "b")] {
        let _ = writeln!(out, "{lbl}:");
        for dt in 0..n_dt {
            let dt_off = dt * 16;
            let s_in = if dt == 0 {
                "zeroinitializer".to_owned()
            } else {
                format!("%s_{sfx}_{}", dt - 1)
            };
            let dp_in = if dt == 0 {
                "zeroinitializer".to_owned()
            } else {
                format!("%dp_{sfx}_{}", dt - 1)
            };
            let _ = write!(
                out,
                "  %qi_{sfx}_{dt} = add nuw i32 %lds_row_lk, {dt_off}\n\
                 \x20 %qp_{sfx}_{dt} = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_q_sym}, i32 0, i32 %qi_{sfx}_{dt}\n\
                 \x20 %qf_{sfx}_{dt} = load <4 x i16>, ptr addrspace(3) %qp_{sfx}_{dt}, align 8\n\
                 \x20 %dop_{sfx}_{dt} = getelementptr inbounds [{lds_elems} x i16], ptr addrspace(3) @{lds_do_sym}, i32 0, i32 %qi_{sfx}_{dt}\n\
                 \x20 %dof_{sfx}_{dt} = load <4 x i16>, ptr addrspace(3) %dop_{sfx}_{dt}, align 8\n"
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%s_{sfx}_{dt}"),
                (&format!("%qf_{sfx}_{dt}"), &format!("%kf_{dt}"), &s_in),
                is_f16_path,
                bf16_abi,
                &format!("sm_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%dp_{sfx}_{dt}"),
                (&format!("%dof_{sfx}_{dt}"), &format!("%vf_{dt}"), &dp_in),
                is_f16_path,
                bf16_abi,
                &format!("dpm_{sfx}_{dt}"),
            );
        }
        out.push_str("  br label %sdp_done\n\n");
    }
    let last_dt = n_dt - 1;
    let _ = write!(
        out,
        "sdp_done:\n\
         \x20 %s_vec = phi <4 x float> [ %s_h_{last_dt}, %sdp_f16 ], [ %s_b_{last_dt}, %sdp_bf16 ]\n\
         \x20 %dp_vec = phi <4 x float> [ %dp_h_{last_dt}, %sdp_f16 ], [ %dp_b_{last_dt}, %sdp_bf16 ]\n\
         \x20 %rlse_p = getelementptr inbounds [16 x float], ptr addrspace(3) @{lds_lse_sym}, i32 0, i32 %lk\n\
         \x20 %lse_v4 = load <4 x float>, ptr addrspace(3) %rlse_p, align 16\n\
         \x20 %rd_p = getelementptr inbounds [16 x float], ptr addrspace(3) @{lds_d_sym}, i32 0, i32 %lk\n\
         \x20 %d_v4 = load <4 x float>, ptr addrspace(3) %rd_p, align 16\n"
    );

    // Step 3: P^T and dS_unscaled^T.
    // Generic FP16/BF16 fallback uses per-element softcap branches (v6 layout) to keep readlanes low;
    // dtype-specialized kernels use a single hoisted softcap branch.
    if fixed_dtype.is_none() {
        out.push_str("  br label %pds_e0\n\n");
        for e in 0..4u32 {
            let next_lbl = if e == 3 {
                "pds_ready".to_owned()
            } else {
                format!("pds_e{}", e + 1)
            };
            let _ = write!(
                out,
                "pds_e{e}:\n\
                 \x20 %sr_{e} = extractelement <4 x float> %s_vec, i32 {e}\n\
                 \x20 %dpr_{e} = extractelement <4 x float> %dp_vec, i32 {e}\n\
                 \x20 %lse_{e} = extractelement <4 x float> %lse_v4, i32 {e}\n\
                 \x20 %dr_{e} = extractelement <4 x float> %d_v4, i32 {e}\n\
                 \x20 %lke_{e} = add nuw i32 %lk, {e}\n\
                 \x20 %irow_{e} = add i32 %q_tile_base, %lke_{e}\n\
                 \x20 %iok_{e} = icmp sle i32 %irow_{e}, %q_max\n\
                 \x20 %ctr_{e} = add i32 %irow_{e}, %delta_sk_sq\n\
                 \x20 %cmn_r_{e} = sub i32 %ctr_{e}, %window_left\n\
                 \x20 %cmn_c_{e} = call i32 @llvm.smax.i32(i32 %cmn_r_{e}, i32 0)\n\
                 \x20 %cmn_{e} = select i1 %wl_ge0, i32 %cmn_c_{e}, i32 0\n\
                 \x20 %cmx_r_{e} = add i32 %ctr_{e}, %eff_wr\n\
                 \x20 %cmx_c_{e} = call i32 @llvm.smin.i32(i32 %cmx_r_{e}, i32 %sk_m1)\n\
                 \x20 %cmx_{e} = select i1 %wr_ge0, i32 %cmx_c_{e}, i32 %sk_m1\n\
                 \x20 %ge_cm_{e} = icmp sge i32 %k_col, %cmn_{e}\n\
                 \x20 %le_cm_{e} = icmp sle i32 %k_col, %cmx_{e}\n\
                 \x20 %in_w_{e} = and i1 %ge_cm_{e}, %le_cm_{e}\n\
                 \x20 %ki_ok_{e} = and i1 %k_valid, %iok_{e}\n\
                 \x20 %val_{e} = and i1 %ki_ok_{e}, %in_w_{e}\n\
                 \x20 %u_{e} = fmul float %sr_{e}, %softmax_scale\n\
                 \x20 br i1 %has_scap, label %scap_{e}, label %noscap_{e}\n\n\
                 scap_{e}:\n\
                 \x20 %sca_{e} = fdiv float %u_{e}, %softcap\n\
                 \x20 %sct_{e} = call float @__amda_tanh_f32(float %sca_{e})\n\
                 \x20 %scc_{e} = fmul float %sct_{e}, %softcap\n\
                 \x20 %sct2_{e} = fmul float %sct_{e}, %sct_{e}\n\
                 \x20 %sch2_{e} = fsub float 1.0, %sct2_{e}\n\
                 \x20 br label %scj_{e}\n\n\
                 noscap_{e}:\n\
                 \x20 br label %scj_{e}\n\n\
                 scj_{e}:\n\
                 \x20 %sij_{e} = phi float [ %scc_{e}, %scap_{e} ], [ %u_{e}, %noscap_{e} ]\n\
                 \x20 %sech2_{e} = phi float [ %sch2_{e}, %scap_{e} ], [ 1.0, %noscap_{e} ]\n\
                 \x20 %lse_sf_{e} = select i1 %val_{e}, float %lse_{e}, float 0.0\n\
                 \x20 %d_sf_{e} = select i1 %val_{e}, float %dr_{e}, float 0.0\n\
                 \x20 %df_raw_{e} = fsub float %sij_{e}, %lse_sf_{e}\n\
                 \x20 %df_cl_{e} = call float @llvm.maxnum.f32(float %df_raw_{e}, float {neg_128})\n\
                 \x20 %df_sf_{e} = select i1 %val_{e}, float %df_cl_{e}, float {neg_128}\n\
                 \x20 %df_lg2_{e} = fmul float %df_sf_{e}, {log2_e}\n\
                 \x20 %p_exp_{e} = call float @llvm.exp2.f32(float %df_lg2_{e})\n\
                 \x20 %p_{e} = select i1 %val_{e}, float %p_exp_{e}, float 0.0\n\
                 \x20 %dp_md_{e} = fsub float %dpr_{e}, %d_sf_{e}\n\
                 \x20 %ds_t1_{e} = fmul float %p_{e}, %dp_md_{e}\n\
                 \x20 %ds_raw_{e} = fmul float %ds_t1_{e}, %sech2_{e}\n\
                 \x20 %ds_{e} = select i1 %val_{e}, float %ds_raw_{e}, float 0.0\n\
                 \x20 br label %{next_lbl}\n\n"
            );
        }
        out.push_str("pds_ready:\n");
    } else {
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %sr_{e} = extractelement <4 x float> %s_vec, i32 {e}\n\
                 \x20 %u_{e} = fmul float %sr_{e}, %softmax_scale\n"
            );
        }
        out.push_str("  br i1 %has_scap, label %dkv_scap_all, label %dkv_noscap_all\n\ndkv_scap_all:\n");
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %sca_{e} = fdiv float %u_{e}, %softcap\n\
                 \x20 %sct_{e} = call float @__amda_tanh_f32(float %sca_{e})\n\
                 \x20 %scc_{e} = fmul float %sct_{e}, %softcap\n\
                 \x20 %sct2_{e} = fmul float %sct_{e}, %sct_{e}\n\
                 \x20 %sch2_{e} = fsub float 1.0, %sct2_{e}\n"
            );
        }
        out.push_str("  br label %pds_ready\n\ndkv_noscap_all:\n  br label %pds_ready\n\npds_ready:\n");
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %sij_{e} = phi float [ %scc_{e}, %dkv_scap_all ], [ %u_{e}, %dkv_noscap_all ]\n\
                 \x20 %sech2_{e} = phi float [ %sch2_{e}, %dkv_scap_all ], [ 1.0, %dkv_noscap_all ]\n"
            );
        }
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %dpr_{e} = extractelement <4 x float> %dp_vec, i32 {e}\n\
                 \x20 %lse_{e} = extractelement <4 x float> %lse_v4, i32 {e}\n\
                 \x20 %dr_{e} = extractelement <4 x float> %d_v4, i32 {e}\n\
                 \x20 %lke_{e} = add nuw i32 %lk, {e}\n\
                 \x20 %irow_{e} = add i32 %q_tile_base, %lke_{e}\n\
                 \x20 %iok_{e} = icmp sle i32 %irow_{e}, %q_max\n\
                 \x20 %ctr_{e} = add i32 %irow_{e}, %delta_sk_sq\n\
                 \x20 %cmn_r_{e} = sub i32 %ctr_{e}, %window_left\n\
                 \x20 %cmn_c_{e} = call i32 @llvm.smax.i32(i32 %cmn_r_{e}, i32 0)\n\
                 \x20 %cmn_{e} = select i1 %wl_ge0, i32 %cmn_c_{e}, i32 0\n\
                 \x20 %cmx_r_{e} = add i32 %ctr_{e}, %eff_wr\n\
                 \x20 %cmx_c_{e} = call i32 @llvm.smin.i32(i32 %cmx_r_{e}, i32 %sk_m1)\n\
                 \x20 %cmx_{e} = select i1 %wr_ge0, i32 %cmx_c_{e}, i32 %sk_m1\n\
                 \x20 %ge_cm_{e} = icmp sge i32 %k_col, %cmn_{e}\n\
                 \x20 %le_cm_{e} = icmp sle i32 %k_col, %cmx_{e}\n\
                 \x20 %in_w_{e} = and i1 %ge_cm_{e}, %le_cm_{e}\n\
                 \x20 %ki_ok_{e} = and i1 %k_valid, %iok_{e}\n\
                 \x20 %val_{e} = and i1 %ki_ok_{e}, %in_w_{e}\n\
                 \x20 %lse_sf_{e} = select i1 %val_{e}, float %lse_{e}, float 0.0\n\
                 \x20 %d_sf_{e} = select i1 %val_{e}, float %dr_{e}, float 0.0\n\
                 \x20 %df_raw_{e} = fsub float %sij_{e}, %lse_sf_{e}\n\
                 \x20 %df_cl_{e} = call float @llvm.maxnum.f32(float %df_raw_{e}, float {neg_128})\n\
                 \x20 %df_sf_{e} = select i1 %val_{e}, float %df_cl_{e}, float {neg_128}\n\
                 \x20 %df_lg2_{e} = fmul float %df_sf_{e}, {log2_e}\n\
                 \x20 %p_exp_{e} = call float @llvm.exp2.f32(float %df_lg2_{e})\n\
                 \x20 %p_{e} = select i1 %val_{e}, float %p_exp_{e}, float 0.0\n\
                 \x20 %dp_md_{e} = fsub float %dpr_{e}, %d_sf_{e}\n\
                 \x20 %ds_t1_{e} = fmul float %p_{e}, %dp_md_{e}\n\
                 \x20 %ds_raw_{e} = fmul float %ds_t1_{e}, %sech2_{e}\n\
                 \x20 %ds_{e} = select i1 %val_{e}, float %ds_raw_{e}, float 0.0\n"
            );
        }
    }

    // Step 4: dV and dK_unscaled via format-specific packing and 2-buffer padded LDS col gathers.
    out.push_str("  br i1 %is_f16, label %dkv_f16, label %dkv_bf16\n\n");
    for (is_f16_path, lbl, sfx, pack_fn) in [
        (true, "dkv_f16", "f16", "@__amda_pack4_f32_to_f16"),
        (false, "dkv_bf16", "bf16", "@__amda_pack4_f32_to_bf16"),
    ] {
        let _ = write!(
            out,
            "{lbl}:\n\
             \x20 %pt_f_{sfx} = call <4 x i16> {pack_fn}(float %p_0, float %p_1, float %p_2, float %p_3)\n\
             \x20 %dst_f_{sfx} = call <4 x i16> {pack_fn}(float %ds_0, float %ds_1, float %ds_2, float %ds_3)\n"
        );
        for dt in 0..n_dt {
            let dotf = format!("%dot_{sfx}_{dt}");
            let qtf = format!("%qt_{sfx}_{dt}");
            emit_lds_col4_gather_u16(
                out,
                &dotf,
                (&lds_do_sym, lds_elems, lds_stride),
                "%lds_lk_l16",
                dt,
                &format!("dog_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%dv_{sfx}_{dt}"),
                (&dotf, &format!("%pt_f_{sfx}"), &format!("%dv_qt_{dt}")),
                is_f16_path,
                bf16_abi,
                &format!("dvm_{sfx}_{dt}"),
            );
            emit_lds_col4_gather_u16(
                out,
                &qtf,
                (&lds_q_sym, lds_elems, lds_stride),
                "%lds_lk_l16",
                dt,
                &format!("qg_{sfx}_{dt}"),
            );
            emit_mfma_16x16x16_call(
                out,
                &format!("%dk_{sfx}_{dt}"),
                (&qtf, &format!("%dst_f_{sfx}"), &format!("%dk_qt_{dt}")),
                is_f16_path,
                bf16_abi,
                &format!("dkm_{sfx}_{dt}"),
            );
        }
        out.push_str("  br label %dkv_done\n\n");
    }
    out.push_str("dkv_done:\n");
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %dk_nxt_{dt} = phi <4 x float> [ %dk_f16_{dt}, %dkv_f16 ], [ %dk_bf16_{dt}, %dkv_bf16 ]\n\
             \x20 %dv_nxt_{dt} = phi <4 x float> [ %dv_f16_{dt}, %dkv_f16 ], [ %dv_bf16_{dt}, %dkv_bf16 ]"
        );
    }

    let _ = write!(
        out,
        "{barrier}\
         \x20 br label %qt_latch\n\n\
         qt_latch:\n\
         \x20 %qt_next = add i32 %q_tile_base, 16\n\
         \x20 %qt_more = icmp sle i32 %qt_next, %q_max\n\
         \x20 br i1 %qt_more, label %qt_loop, label %hq_latch\n\n\
         hq_latch:\n"
    );
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %dk_ql_{dt} = phi <4 x float> [ %dk_nxt_{dt}, %qt_latch ]\n\
             \x20 %dv_ql_{dt} = phi <4 x float> [ %dv_nxt_{dt}, %qt_latch ]"
        );
    }
    out.push_str(
        "  %hq_next = add nuw i32 %hq, 1\n\
         \x20 %hq_more = icmp ult i32 %hq_next, %hq_end\n\
         \x20 br i1 %hq_more, label %hq_loop, label %store_dk_dv_done\n\n\
         store_dk_dv_zero:\n\
         \x20 br label %store_dk_dv\n\n\
         store_dk_dv_done:\n\
         \x20 br label %store_dk_dv\n\n\
         store_dk_dv:\n",
    );
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %dk_raw_{dt} = phi <4 x float> [ zeroinitializer, %store_dk_dv_zero ], [ %dk_ql_{dt}, %store_dk_dv_done ]\n\
             \x20 %dv_fin_{dt} = phi <4 x float> [ zeroinitializer, %store_dk_dv_zero ], [ %dv_ql_{dt}, %store_dk_dv_done ]"
        );
    }

    out.push_str(
        "  br i1 %k_valid, label %do_store_dk_dv, label %exit\n\n\
         do_store_dk_dv:\n\
         \x20 %sc0 = insertelement <4 x float> poison, float %softmax_scale, i32 0\n\
         \x20 %scale_v4 = shufflevector <4 x float> %sc0, <4 x float> poison, <4 x i32> zeroinitializer\n",
    );
    for dt in 0..n_dt {
        let _ = writeln!(
            out,
            "  %dk_fin_{dt} = fmul <4 x float> %dk_raw_{dt}, %scale_v4"
        );
    }
    out.push_str(
        "  br i1 %is_gqa_split, label %store_gqa_ws, label %store_direct_dk_dv\n\n\
         store_gqa_ws:\n\
         \x20 %skc64_g = zext i32 %seqlen_k_const to i64\n\
         \x20 %kt_4d_0 = mul i64 %b64, %skc64_g\n\
         \x20 %kt_4d = add i64 %kt_4d_0, %kc64\n\
         \x20 %ktok = select i1 %is_vk, i64 %kg64, i64 %kt_4d\n\
         \x20 %hd_p7 = add nuw i32 %head_dim, 7\n\
         \x20 %nvec8 = lshr i32 %hd_p7, 3\n\
         \x20 %nvec4 = shl nuw i32 %nvec8, 1\n\
         \x20 %nvec8_64 = zext i32 %nvec8 to i64\n\
         \x20 %nvec4_64 = shl nuw i64 %nvec8_64, 1\n\
         \x20 %stride_hq_v4 = shl nuw i64 %nvec8_64, 2\n\
         \x20 %nhq64_g = zext i32 %num_heads_q to i64\n\
         \x20 %wgy64 = zext i32 %wgy to i64\n\
         \x20 %kt_nhq = mul i64 %ktok, %nhq64_g\n\
         \x20 %slot_g = add i64 %kt_nhq, %wgy64\n\
         \x20 %base_v4 = mul i64 %slot_g, %stride_hq_v4\n\
         \x20 br label %gqa_st_0\n\n",
    );
    for dt in 0..n_dt {
        let dt_v4 = dt * 4;
        let next_lbl = if dt + 1 == n_dt {
            "exit".to_owned()
        } else {
            format!("gqa_st_{}", dt + 1)
        };
        let _ = write!(
            out,
            "gqa_st_{dt}:\n\
             \x20 %gv4_{dt} = add nuw i32 %lg, {dt_v4}\n\
             \x20 %gok_{dt} = icmp ult i32 %gv4_{dt}, %nvec4\n\
             \x20 br i1 %gok_{dt}, label %do_gst_{dt}, label %{next_lbl}\n\n\
             do_gst_{dt}:\n\
             \x20 %gv4_64_{dt} = zext i32 %gv4_{dt} to i64\n\
             \x20 %goff_dk_{dt} = add i64 %base_v4, %gv4_64_{dt}\n\
             \x20 %goff_dv_{dt} = add i64 %goff_dk_{dt}, %nvec4_64\n\
             \x20 %gp_dk_{dt} = getelementptr inbounds <4 x float>, ptr addrspace(1) %dq_accum_ptr, i64 %goff_dk_{dt}\n\
             \x20 %gp_dv_{dt} = getelementptr inbounds <4 x float>, ptr addrspace(1) %dq_accum_ptr, i64 %goff_dv_{dt}\n\
             \x20 store <4 x float> %dk_fin_{dt}, ptr addrspace(1) %gp_dk_{dt}, align 16\n\
             \x20 store <4 x float> %dv_fin_{dt}, ptr addrspace(1) %gp_dv_{dt}, align 16\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }

    out.push_str(
        "store_direct_dk_dv:\n\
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
    for dt in 0..n_dt {
        let dt_off = dt * 16;
        let _ = write!(
            out,
            "  %dkd_{dt} = add nuw i32 %lk, {dt_off}\n\
             \x20 call void @__amda_store_frag4_or_tail(ptr addrspace(1) %dk_ptr, i64 %dk_rb, i32 %dkd_{dt}, i32 %head_dim, <4 x float> %dk_fin_{dt}, i1 %is_f16)\n\
             \x20 call void @__amda_store_frag4_or_tail(ptr addrspace(1) %dv_ptr, i64 %dv_rb, i32 %dkd_{dt}, i32 %head_dim, <4 x float> %dv_fin_{dt}, i1 %is_f16)\n"
        );
    }
    out.push_str(
        "  br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

fn emit_bwd_gqa_reduce_kernel(out: &mut String) {
    let _ = write!(
        out,
        "define amdgpu_kernel void @{FA2_BWD_GQA_REDUCE_KERNEL_NAME}(\n\
         \x20 ptr addrspace(1) %gqa_ws_ptr,\n\
         \x20 ptr addrspace(1) %dk_ptr,\n\
         \x20 ptr addrspace(1) %dv_ptr,\n\
         \x20 ptr addrspace(1) %cu_seqlens_k_ptr,\n\
         \x20 i64 %dk_s0, i64 %dk_s1, i64 %dk_s2,\n\
         \x20 i64 %dv_s0, i64 %dv_s1, i64 %dv_s2,\n\
         \x20 i32 %batch_offset, i32 %seqlen_k_const,\n\
         \x20 i32 %num_heads_q, i32 %num_heads_kv,\n\
         \x20 i32 %head_dim, i32 %dtype) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wgx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hkv = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wgz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %b = add i32 %wgz, %batch_offset\n\
         \x20 %sub = lshr i32 %tid, 5\n\
         \x20 %dlane = and i32 %tid, 31\n\
         \x20 %dbase = shl nuw i32 %dlane, 3\n\
         \x20 %sk_base = shl i32 %wgx, 3\n\
         \x20 %k_col = add i32 %sk_base, %sub\n\
         \x20 %is_f16 = icmp eq i32 %dtype, 0\n\
         \x20 %b64 = zext i32 %b to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %cuk_i = ptrtoint ptr addrspace(1) %cu_seqlens_k_ptr to i64\n\
         \x20 %is_vk = icmp ne i64 %cuk_i, 0\n\
         \x20 br i1 %is_vk, label %varlen_k, label %bshd_k\n\n\
         varlen_k:\n\
         \x20 %cuk_p0 = getelementptr inbounds i32, ptr addrspace(1) %cu_seqlens_k_ptr, i64 %b64\n\
         \x20 %k_start = load i32, ptr addrspace(1) %cuk_p0, align 4\n\
         \x20 %cuk_p1 = getelementptr inbounds i32, ptr addrspace(1) %cuk_p0, i64 1\n\
         \x20 %k_end = load i32, ptr addrspace(1) %cuk_p1, align 4\n\
         \x20 %sk_len_v = sub i32 %k_end, %k_start\n\
         \x20 %rv_v = icmp ult i32 %k_col, %sk_len_v\n\
         \x20 %kg_v32 = add i32 %k_start, %k_col\n\
         \x20 %kg_v = zext i32 %kg_v32 to i64\n\
         \x20 %dk_v1 = mul i64 %kg_v, %dk_s1\n\
         \x20 %dk_v2 = mul i64 %hkv64, %dk_s2\n\
         \x20 %dk_rb_v = add i64 %dk_v1, %dk_v2\n\
         \x20 %dv_v1 = mul i64 %kg_v, %dv_s1\n\
         \x20 %dv_v2 = mul i64 %hkv64, %dv_s2\n\
         \x20 %dv_rb_v = add i64 %dv_v1, %dv_v2\n\
         \x20 br label %row_resolved\n\n\
         bshd_k:\n\
         \x20 %rv_b = icmp ult i32 %k_col, %seqlen_k_const\n\
         \x20 %kc64_b = zext i32 %k_col to i64\n\
         \x20 %skc64_b = zext i32 %seqlen_k_const to i64\n\
         \x20 %dk_b0 = mul i64 %b64, %dk_s0\n\
         \x20 %dk_b1 = mul i64 %kc64_b, %dk_s1\n\
         \x20 %dk_b2 = mul i64 %hkv64, %dk_s2\n\
         \x20 %dk_b01 = add i64 %dk_b0, %dk_b1\n\
         \x20 %dk_rb_b = add i64 %dk_b01, %dk_b2\n\
         \x20 %dv_b0 = mul i64 %b64, %dv_s0\n\
         \x20 %dv_b1 = mul i64 %kc64_b, %dv_s1\n\
         \x20 %dv_b2 = mul i64 %hkv64, %dv_s2\n\
         \x20 %dv_b01 = add i64 %dv_b0, %dv_b1\n\
         \x20 %dv_rb_b = add i64 %dv_b01, %dv_b2\n\
         \x20 %kt_b0 = mul i64 %b64, %skc64_b\n\
         \x20 %kt_b = add i64 %kt_b0, %kc64_b\n\
         \x20 br label %row_resolved\n\n\
         row_resolved:\n\
         \x20 %row_valid = phi i1 [ %rv_v, %varlen_k ], [ %rv_b, %bshd_k ]\n\
         \x20 %dk_rb = phi i64 [ %dk_rb_v, %varlen_k ], [ %dk_rb_b, %bshd_k ]\n\
         \x20 %dv_rb = phi i64 [ %dv_rb_v, %varlen_k ], [ %dv_rb_b, %bshd_k ]\n\
         \x20 %ktok = phi i64 [ %kg_v, %varlen_k ], [ %kt_b, %bshd_k ]\n\
         \x20 %d_in = icmp ult i32 %dbase, %head_dim\n\
         \x20 %active = and i1 %row_valid, %d_in\n\
         \x20 br i1 %active, label %reduce_init, label %exit\n\n\
         reduce_init:\n\
         \x20 %hd_p7 = add nuw i32 %head_dim, 7\n\
         \x20 %nvec8 = lshr i32 %hd_p7, 3\n\
         \x20 %nvec8_64 = zext i32 %nvec8 to i64\n\
         \x20 %nvec4_64 = shl nuw i64 %nvec8_64, 1\n\
         \x20 %stride_hq_v4 = shl nuw i64 %nvec8_64, 2\n\
         \x20 %nhq64 = zext i32 %num_heads_q to i64\n\
         \x20 %dl2 = shl nuw i32 %dlane, 1\n\
         \x20 %dl2_64 = zext i32 %dl2 to i64\n\
         \x20 %gqa_ratio = udiv i32 %num_heads_q, %num_heads_kv\n\
         \x20 %hq_start = mul i32 %hkv, %gqa_ratio\n\
         \x20 %hq_end = add i32 %hq_start, %gqa_ratio\n\
         \x20 %kt_nhq = mul i64 %ktok, %nhq64\n\
         \x20 br label %hq_loop\n\n\
         hq_loop:\n\
         \x20 %hq = phi i32 [ %hq_start, %reduce_init ], [ %hq_next, %hq_loop ]\n\
         \x20 %acc_dk_lo = phi <4 x float> [ zeroinitializer, %reduce_init ], [ %nxt_dk_lo, %hq_loop ]\n\
         \x20 %acc_dk_hi = phi <4 x float> [ zeroinitializer, %reduce_init ], [ %nxt_dk_hi, %hq_loop ]\n\
         \x20 %acc_dv_lo = phi <4 x float> [ zeroinitializer, %reduce_init ], [ %nxt_dv_lo, %hq_loop ]\n\
         \x20 %acc_dv_hi = phi <4 x float> [ zeroinitializer, %reduce_init ], [ %nxt_dv_hi, %hq_loop ]\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %slot = add i64 %kt_nhq, %hq64\n\
         \x20 %base_v4 = mul i64 %slot, %stride_hq_v4\n\
         \x20 %off_dk_lo = add i64 %base_v4, %dl2_64\n\
         \x20 %off_dk_hi = add i64 %off_dk_lo, 1\n\
         \x20 %off_dv_lo = add i64 %off_dk_lo, %nvec4_64\n\
         \x20 %off_dv_hi = add i64 %off_dv_lo, 1\n\
         \x20 %p_dk_lo = getelementptr inbounds <4 x float>, ptr addrspace(1) %gqa_ws_ptr, i64 %off_dk_lo\n\
         \x20 %p_dk_hi = getelementptr inbounds <4 x float>, ptr addrspace(1) %gqa_ws_ptr, i64 %off_dk_hi\n\
         \x20 %p_dv_lo = getelementptr inbounds <4 x float>, ptr addrspace(1) %gqa_ws_ptr, i64 %off_dv_lo\n\
         \x20 %p_dv_hi = getelementptr inbounds <4 x float>, ptr addrspace(1) %gqa_ws_ptr, i64 %off_dv_hi\n\
         \x20 %ld_dk_lo = load <4 x float>, ptr addrspace(1) %p_dk_lo, align 16\n\
         \x20 %ld_dk_hi = load <4 x float>, ptr addrspace(1) %p_dk_hi, align 16\n\
         \x20 %ld_dv_lo = load <4 x float>, ptr addrspace(1) %p_dv_lo, align 16\n\
         \x20 %ld_dv_hi = load <4 x float>, ptr addrspace(1) %p_dv_hi, align 16\n\
         \x20 %nxt_dk_lo = fadd <4 x float> %acc_dk_lo, %ld_dk_lo\n\
         \x20 %nxt_dk_hi = fadd <4 x float> %acc_dk_hi, %ld_dk_hi\n\
         \x20 %nxt_dv_lo = fadd <4 x float> %acc_dv_lo, %ld_dv_lo\n\
         \x20 %nxt_dv_hi = fadd <4 x float> %acc_dv_hi, %ld_dv_hi\n\
         \x20 %hq_next = add nuw i32 %hq, 1\n\
         \x20 %hq_more = icmp ult i32 %hq_next, %hq_end\n\
         \x20 br i1 %hq_more, label %hq_loop, label %store_reduced\n\n\
         store_reduced:\n\
         \x20 %vdk = shufflevector <4 x float> %nxt_dk_lo, <4 x float> %nxt_dk_hi, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n\
         \x20 %vdv = shufflevector <4 x float> %nxt_dv_lo, <4 x float> %nxt_dv_hi, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n\
         \x20 call void @__amda_store_vec8_or_tail(ptr addrspace(1) %dk_ptr, i64 %dk_rb, i32 %dbase, i32 %head_dim, <8 x float> %vdk, i1 %is_f16)\n\
         \x20 call void @__amda_store_vec8_or_tail(ptr addrspace(1) %dv_ptr, i64 %dv_rb, i32 %dbase, i32 %head_dim, <8 x float> %vdv, i1 %is_f16)\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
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
            b"  ; AMDA_FA2_BWD_MODULE v9\0"
        ));
        assert!(is_flash_attn_bwd_module_request(
            b"; AMDA_FLASH_ATTN_BWD_MODULE v4\0"
        ));
        assert!(!crate::is_flash_attn_module_request(
            FLASH_ATTN_BWD_MODULE_SENTINEL.as_bytes()
        ));
        assert!(!is_flash_attn_bwd_module_request(
            b"; AMDA_FLASH_ATTN_MODULE v19\0"
        ));
    }

    #[test]
    fn emitted_ir_is_zero_atomic_and_contains_vector_bursts() {
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1030,
        ] {
            let ir = emit_flash_attn_bwd_llvm_ir(target);
            assert!(ir.contains("@llvm.amdgcn.update.dpp.i32("));
            assert!(ir.contains("@llvm.amdgcn.ds.swizzle("));
            assert!(ir.contains("@__amda_bperm_sum16("));
            assert!(ir.contains("@__amda_bperm_sum32("));
            if fa2_cdna_mfma64_supported(target) {
                assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16("));
                assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16bf16.1k("));
            } else {
                assert!(ir.contains("load <4 x float>, ptr addrspace(3)"));
            }
            assert!(ir.contains("load <8 x half>, ptr addrspace(1)"));
            assert!(ir.contains("load <8 x i16>, ptr addrspace(1)"));
            assert!(ir.contains("store <8 x half>"));
            assert!(ir.contains("store <8 x i16>"));
            assert!(
                !ir.contains("atomicrmw"),
                "v5 two-pass FA2 backward IR must contain zero global or LDS atomics"
            );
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
            let mut last_err = None;
            let mut hsaco_opt = None;
            for abi in [
                crate::tile::Bf16OperandAbi::I16,
                crate::tile::Bf16OperandAbi::Bfloat,
            ] {
                let ir = emit_flash_attn_bwd_llvm_ir_with_bf16(target, abi);
                match compile_llvm_ir_to_hsaco(&ir, target) {
                    Ok(h) => {
                        hsaco_opt = Some(h);
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                        if !fa2_cdna_mfma64_supported(target) {
                            break;
                        }
                    }
                }
            }
            let hsaco = hsaco_opt.unwrap_or_else(|| {
                panic!(
                    "failed to compile FA2 backward IR on {target}: {}",
                    last_err.expect("compile error recorded")
                )
            });
            let parsed = parse_hsaco(&hsaco)
                .unwrap_or_else(|e| panic!("failed to parse FA2 backward HSACO on {target}: {e}"));
            assert_eq!(parsed.isa, target);
            let expected_count = flash_attn_bwd_module_kernel_metadata_list(target).len();
            assert_eq!(parsed.kernels.len(), expected_count);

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
            if target == IsaTarget::Gfx942 {
                let mut d256_seen = 0usize;
                for (kd, desc) in parsed.kernels.iter().zip(parsed.kernel_descriptors.iter()) {
                    if matches!(
                        kd.name.as_str(),
                        FA2_FWD_TRAIN_D256_KERNEL_NAME | FA2_FWD_TRAIN_D256_BF16_KERNEL_NAME
                    ) {
                        let total_regs = ((desc.compute_pgm_rsrc1 & 0x3f) + 1) * 8;
                        assert_eq!(desc.group_segment_fixed_size, 16_384);
                        assert_eq!(desc.private_segment_fixed_size, 0);
                        if kd.name == FA2_FWD_TRAIN_D256_BF16_KERNEL_NAME {
                            assert!(
                                total_regs <= 256,
                                "expected <= 256 total VGPR+AGPR for 2 WGs/CU on {target} {}, got {total_regs}",
                                kd.name
                            );
                        }
                        d256_seen += 1;
                    }
                }
                assert_eq!(d256_seen, 2);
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
                for kname in [
                    FA2_BWD_PREP_KERNEL_NAME,
                    FA2_BWD_DKV_D128_KERNEL_NAME,
                    FA2_BWD_MAIN_KERNEL_NAME,
                    FA2_BWD_DQ_D128_KERNEL_NAME,
                    FA2_BWD_DQ_KERNEL_NAME,
                    FA2_BWD_POST_KERNEL_NAME,
                    FA2_FWD_TRAIN_D128_KERNEL_NAME,
                    FA2_FWD_TRAIN_D256_KERNEL_NAME,
                    FA2_BWD_GQA_REDUCE_KERNEL_NAME,
                ] {
                    assert!(disasm.contains(kname), "missing {kname} in {target} HSACO");
                }
                assert!(
                    !disasm.contains("atomic_add"),
                    "unexpected atomic_add in {target} FA2 backward disassembly"
                );
                if fa2_cdna_mfma64_supported(target) {
                    assert!(
                        disasm.contains("v_mfma_f32_16x16x16"),
                        "expected hardware Matrix-Core v_mfma_f32_16x16x16 in {target} disassembly"
                    );
                    if target == IsaTarget::Gfx942 {
                        for kname in [
                            FA2_FWD_TRAIN_D128_KERNEL_NAME,
                            FA2_FWD_TRAIN_D256_KERNEL_NAME,
                            FA2_BWD_DQ_D128_KERNEL_NAME,
                            FA2_BWD_DQ_KERNEL_NAME,
                            FA2_FWD_TRAIN_D128_BF16_KERNEL_NAME,
                            FA2_FWD_TRAIN_D256_BF16_KERNEL_NAME,
                            FA2_BWD_DQ_D128_BF16_KERNEL_NAME,
                            FA2_BWD_DQ_BF16_KERNEL_NAME,
                        ] {
                            let hdr = format!("<{kname}>:");
                            let start = disasm
                                .find(&hdr)
                                .unwrap_or_else(|| panic!("missing header {hdr} in {target}"));
                            let tail = &disasm[start + hdr.len()..];
                            let end = tail
                                .find(">:\n")
                                .map(|i| start + hdr.len() + i)
                                .unwrap_or(disasm.len());
                            let kbody = &disasm[start..end];
                            assert!(
                                !kbody.contains("ds_read_u16"),
                                "expected zero scalar ds_read_u16 in gfx942 kernel {kname}"
                            );
                        }
                        for kname in [
                            FA2_BWD_DKV_D128_BF16_KERNEL_NAME,
                            FA2_FWD_TRAIN_D256_BF16_KERNEL_NAME,
                        ] {
                            let hdr = format!("<{kname}>:");
                            let start = disasm
                                .find(&hdr)
                                .unwrap_or_else(|| panic!("missing header {hdr} in {target}"));
                            let tail = &disasm[start + hdr.len()..];
                            let end = tail
                                .find(">:\n")
                                .map(|i| start + hdr.len() + i)
                                .unwrap_or(disasm.len());
                            let kbody = &disasm[start..end];
                            assert!(
                                !kbody.contains("scratch_load") && !kbody.contains("scratch_store"),
                                "unexpected scratch spill in gfx942 kernel {kname}"
                            );
                            if kname == FA2_BWD_DKV_D128_BF16_KERNEL_NAME {
                                // Ensure zero SGPR readlane spills inside the hot qt_loop (between s_barriers).
                                let kl: Vec<&str> = kbody.lines().collect();
                                let bars: Vec<usize> = kl
                                    .iter()
                                    .enumerate()
                                    .filter_map(|(i, l)| l.contains("s_barrier").then_some(i))
                                    .collect();
                                assert!(
                                    bars.len() >= 2,
                                    "expected >= 2 s_barriers in {kname}, got {}",
                                    bars.len()
                                );
                                let loop_rl = kl[bars[0]..=bars[bars.len() - 1]]
                                    .iter()
                                    .filter(|l| l.contains("v_readlane_b32"))
                                    .count();
                                assert_eq!(
                                    loop_rl, 0,
                                    "expected 0 v_readlane_b32 inside {kname} qt_loop, got {loop_rl}"
                                );
                                let mut max_v = 0u32;
                                let bytes = kbody.as_bytes();
                                let mut i = 0usize;
                                while i < bytes.len() {
                                    if bytes[i] == b'v'
                                        && (i == 0
                                            || !bytes[i - 1].is_ascii_alphanumeric()
                                                && bytes[i - 1] != b'_')
                                    {
                                        if i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                                            let mut j = i + 1;
                                            let mut val = 0u32;
                                            while j < bytes.len() && bytes[j].is_ascii_digit() {
                                                val = val * 10 + u32::from(bytes[j] - b'0');
                                                j += 1;
                                            }
                                            if j >= bytes.len() || !bytes[j].is_ascii_alphanumeric()
                                            {
                                                max_v = max_v.max(val);
                                            }
                                            i = j;
                                            continue;
                                        }
                                        if i + 1 < bytes.len() && bytes[i + 1] == b'[' {
                                            let mut j = i + 2;
                                            while j < bytes.len() && bytes[j] != b']' {
                                                if bytes[j].is_ascii_digit() {
                                                    let mut val = 0u32;
                                                    while j < bytes.len()
                                                        && bytes[j].is_ascii_digit()
                                                    {
                                                        val =
                                                            val * 10 + u32::from(bytes[j] - b'0');
                                                        j += 1;
                                                    }
                                                    max_v = max_v.max(val);
                                                } else {
                                                    j += 1;
                                                }
                                            }
                                            i = j;
                                            continue;
                                        }
                                    }
                                    i += 1;
                                }
                                assert!(
                                    max_v < 180,
                                    "expected VGPR count <= 180 in {kname}, got max v{max_v}"
                                );
                            }
                        }
                    }
                    for kd in &parsed.kernels {
                        if kd.name == FA2_BWD_DKV_D128_KERNEL_NAME {
                            assert_eq!(kd.group_segment_fixed_size, FA2_CDNA_DKV_D128_LDS_BYTES);
                        } else if kd.name == FA2_BWD_MAIN_KERNEL_NAME {
                            assert_eq!(kd.group_segment_fixed_size, FA2_CDNA_DKV_D256_LDS_BYTES);
                        }
                    }
                }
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

        let req = b"; AMDA_FA2_BWD_MODULE v9\0";
        let art1 = compiler
            .compile_module_artifact(req, IsaTarget::Gfx942)
            .expect("cold Tier-1 compile of FA2 backward module");
        assert!(!art1.cache_hit, "must compile on demand (zero embedded AOT entry)");
        let img = parse_hsaco(&art1.hsaco).expect("valid HSACO");
        assert_eq!(img.kernels.len(), FA2_BWD_CDNA_KERNEL_COUNT);

        let art2 = compiler
            .compile_module_artifact(req, IsaTarget::Gfx942)
            .expect("warm cache hit of FA2 backward module");
        assert!(art2.cache_hit, "second load must hit disk/memory cache");
        assert_eq!(aot_bundle_summary().embedded_bytes, summary.embedded_bytes);

        let _ = std::fs::remove_dir_all(&tmp_cache);
    }

    #[test]
    fn fa2_training_uses_lds_only_barrier_without_workgroup_fence() {
        let ir = emit_flash_attn_bwd_llvm_ir(IsaTarget::Gfx942);
        assert!(
            ir.contains("s_waitcnt lgkmcnt(0)") && ir.contains("@llvm.amdgcn.s.barrier()"),
            "expected LDS waitcnt + s.barrier on gfx942"
        );
        assert!(
            !ir.contains("fence syncscope(\"workgroup\")"),
            "FA2 training kernels must not emit global-L1-flushing workgroup fences"
        );
        let ir12 = emit_flash_attn_bwd_llvm_ir(IsaTarget::Gfx1201);
        assert!(
            ir12.contains("s_wait_dscnt 0") && !ir12.contains("fence syncscope(\"workgroup\")"),
            "expected s_wait_dscnt 0 without workgroup fences on gfx1201"
        );
    }

    #[test]
    fn fa2_lpt_bijection_covers_every_tile_once() {
        for act_tiles in 1u32..=32 {
            let half = act_tiles / 2;
            let mut fwd_seen = vec![false; act_tiles as usize];
            let mut dkv_seen = vec![false; act_tiles as usize];
            for wg_tile in 0..act_tiles {
                let fwd_tile = if wg_tile < half {
                    act_tiles - 1 - wg_tile
                } else {
                    wg_tile - half
                };
                let dkv_tile = if wg_tile < half {
                    wg_tile
                } else {
                    act_tiles - 1 - (wg_tile - half)
                };
                assert!(!fwd_seen[fwd_tile as usize], "dup fwd {fwd_tile} for N={act_tiles}");
                assert!(!dkv_seen[dkv_tile as usize], "dup dkv {dkv_tile} for N={act_tiles}");
                fwd_seen[fwd_tile as usize] = true;
                dkv_seen[dkv_tile as usize] = true;
            }
            assert!(fwd_seen.into_iter().all(|v| v));
            assert!(dkv_seen.into_iter().all(|v| v));
        }
    }

    #[test]
    fn cdna_lds_swizzle_bijections_and_zero_bank_conflicts() {
        for d_max in [128usize, 256] {
            let n_dt = d_max / 16;
            let encode = |r: usize, d: usize| -> u16 { (((r & 0xFF) << 8) | (d & 0xFF)) as u16 };

            // 1. Row-major lds_row[32][d_max] (2 x ds_write_b64 -> ds_read_b64).
            let mut lds_row = vec![0xDEADu16; 32 * d_max];
            let ld_passes = d_max / 128;
            for r in 0..32usize {
                for p in 0..ld_passes {
                    for ld_c16 in 0..16usize {
                        let swz_c16 = (ld_c16 ^ (r & 7)) + p * 16;
                        let flip = ((ld_c16 >> 3) ^ (r >> 3)) & 1;
                        let base = r * d_max + (swz_c16 << 3);
                        let d0 = p * 128 + ld_c16 * 8;
                        for j in 0..4usize {
                            lds_row[base + (flip << 2) + j] = encode(r, d0 + j);
                            lds_row[base + ((flip ^ 1) << 2) + j] = encode(r, d0 + 4 + j);
                        }
                    }
                }
            }
            for row_off in [0usize, 16] {
                for dt in 0..n_dt {
                    for lg in 0..4usize {
                        let mut slots = [false; 16];
                        for l16 in 0..16usize {
                            let c16 = dt * 2 + (lg >> 1);
                            let swz_c16 = c16 ^ (l16 & 7);
                            let sub4 = ((lg & 1) ^ ((c16 >> 3) & 1) ^ ((l16 >> 3) & 1)) << 2;
                            let idx = (row_off + l16) * d_max + (swz_c16 << 3) + sub4;
                            let slot8b = ((idx * 2) % 128) / 8;
                            assert!(!slots[slot8b], "lds_row bank conflict d={d_max} dt={dt} lg={lg} l16={l16}");
                            slots[slot8b] = true;
                            for j in 0..4usize {
                                assert_eq!(
                                    lds_row[idx + j],
                                    encode(row_off + l16, dt * 16 + lg * 4 + j)
                                );
                            }
                        }
                    }
                }
            }

            // 2. Transposed lds_t32[d_max][32].
            let mut lds_t32 = vec![0xDEADu16; d_max * 32];
            for r in 0..32usize {
                for p in 0..ld_passes {
                    for ld_c16 in 0..16usize {
                        let c8 = r >> 2;
                        let r_lo = r & 3;
                        let c8x = c8 ^ (ld_c16 & 1);
                        let d0 = p * 128 + ld_c16 * 8;
                        for e in 0..8usize {
                            let idx = ((d0 + e) << 5) + ((c8x ^ e) << 2) + r_lo;
                            lds_t32[idx] = encode(r, d0 + e);
                        }
                    }
                }
            }
            for half in 0..2usize {
                for dt in 0..n_dt {
                    for lg in 0..4usize {
                        let mut slots = [false; 16];
                        for l16 in 0..16usize {
                            let c8 = half * 4 + lg;
                            let swz_c8 = c8 ^ (l16 & 7) ^ ((l16 >> 3) & 1);
                            let idx = (l16 << 5) + (swz_c8 << 2) + dt * 512;
                            let slot8b = ((idx * 2) % 128) / 8;
                            assert!(!slots[slot8b], "lds_t32 bank conflict d={d_max} half={half} dt={dt} lg={lg} l16={l16}");
                            slots[slot8b] = true;
                            for j in 0..4usize {
                                assert_eq!(
                                    lds_t32[idx + j],
                                    encode(half * 16 + lg * 4 + j, dt * 16 + l16)
                                );
                            }
                        }
                    }
                }
            }

            // 3. Transposed lds_t16[d_max][16].
            let mut lds_t16 = vec![0xDEADu16; d_max * 16];
            for r in 0..16usize {
                for p in 0..ld_passes {
                    for ld_c16 in 0..16usize {
                        let c8 = r >> 2;
                        let r_lo = r & 3;
                        let d2_lo = (ld_c16 << 1) & 3;
                        let d2_hi = d2_lo ^ 1;
                        let d0 = p * 128 + ld_c16 * 8;
                        for e in 0..8usize {
                            let swz_c8 = c8 ^ if e < 4 { d2_lo } else { d2_hi };
                            let idx = ((d0 + e) << 4) + (swz_c8 << 2) + r_lo;
                            lds_t16[idx] = encode(r, d0 + e);
                        }
                    }
                }
            }
            for dt in 0..n_dt {
                for lg in 0..4usize {
                    let mut slots = [false; 16];
                    for l16 in 0..16usize {
                        let swz_c8 = lg ^ (l16 >> 2);
                        let idx = (l16 << 4) + (swz_c8 << 2) + dt * 256;
                        let slot8b = ((idx * 2) % 128) / 8;
                        assert!(!slots[slot8b], "lds_t16 bank conflict d={d_max} dt={dt} lg={lg} l16={l16}");
                        slots[slot8b] = true;
                        for j in 0..4usize {
                            assert_eq!(lds_t16[idx + j], encode(lg * 4 + j, dt * 16 + l16));
                        }
                    }
                }
            }
        }
    }
}
