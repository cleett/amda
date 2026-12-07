//! AMDA FlashAttention-2 IR: CDNA Matrix-Core (MFMA) Prefill & Wave64 Split-KV GQA Decode.
//!
//! Emits hand-scheduled LLVM AMDGPU IR for Grouped-Query Scaled Dot-Product Attention (`Q, K, V -> O`,
//! contiguous `[batch, heads, seq, head_dim]` FP16 tensors with FP32 online-softmax accumulators):
//!
//! * `amda_flash_attn_mfma_f16` — `block = (128, 1, 1)` (2 Wave64s = `BR = 32` query rows/workgroup,
//!   `BC = 16` KV rows/step, `head_dim <= 128`). Computes `S^T = K @ Q^T` via
//!   `v_mfma_f32_16x16x16f16` so `S[i = l16][j = 4*lg + e]` lands directly in the exact MFMA
//!   A-operand lane layout required by `O += P @ V`, keeping `Q` and `O` in registers across the
//!   entire KV sequence with zero `P` LDS traffic and causal tile early-exit.
//! * `amda_flash_attn_decode_f16` — `block = (256, 1, 1)` (16 parallel 16-lane KV groups splitting
//!   `seq_kv` 16-ways inside one workgroup with `<8 x half>` `global_load_dwordx4` HBM bursts,
//!   `ds_swizzle_b32` 16-lane dot-product reductions, and single-barrier LDS log-sum-exp combine)
//!   for short-query / single-token GQA decode (`seq_q <= 4`).

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the CDNA FlashAttention module.
pub const FLASH_ATTN_MODULE_SENTINEL: &str = "; AMDA_FLASH_ATTN_MODULE";
/// CDNA MFMA prefill FlashAttention-2 kernel name (`grid = (ceil(seq_q / 32), num_heads_q, batch)`).
pub const FLASH_ATTN_MFMA_F16: &str = "amda_flash_attn_mfma_f16";
/// CDNA Wave64 split-KV decode FlashAttention-2 kernel name (`grid = (seq_q, num_heads_q, batch)`).
pub const FLASH_ATTN_DECODE_F16: &str = "amda_flash_attn_decode_f16";
/// Query rows processed per workgroup by [`FLASH_ATTN_MFMA_F16`].
pub const FLASH_ATTN_MFMA_BR: u32 = 32;
/// Threads per workgroup for [`FLASH_ATTN_MFMA_F16`].
pub const FLASH_ATTN_MFMA_THREADS: u32 = 128;
/// Threads per workgroup for [`FLASH_ATTN_DECODE_F16`].
pub const FLASH_ATTN_DECODE_THREADS: u32 = 256;
/// Kernarg bytes for all 12-argument FlashAttention kernels.
pub const FLASH_ATTN_KERNARG_BYTES: u32 = 64;
/// LDS bytes for CDNA [`FLASH_ATTN_MFMA_F16`]:
/// `lds_k` (`[2112 x half]` = 4224 B) + `lds_vt` (`[2560 x half]` = 5120 B) +
/// `lds_red_m` (`[64 x float]` = 256 B) + `lds_red_l` (`[64 x float]` = 256 B) +
/// `lds_alpha` (`[32 x float]` = 128 B) = 9,984 B.
pub const FLASH_ATTN_MFMA_LDS_BYTES: u32 = 4224 + 5120 + 256 + 256 + 128;
/// LDS bytes for RDNA3/3.5/4 Wave32 WMMA [`FLASH_ATTN_MFMA_F16`]:
/// `lds_q` (`[4224 x half]` = 8448 B) + `lds_k` (`[2112 x half]` = 4224 B) +
/// `lds_vt` (`[2560 x half]` = 5120 B) = 17,792 B.
pub const FLASH_ATTN_WMMA_LDS_BYTES: u32 = 8448 + 4224 + 5120;
/// LDS bytes for [`FLASH_ATTN_DECODE_F16`]:
/// `lds_m` (`[16 x float]` = 64 B) + `lds_l` (`[16 x float]` = 64 B) +
/// `lds_o` (`[2048 x float]` = 8192 B) = 8,320 B.
pub const FLASH_ATTN_DECODE_LDS_BYTES: u32 = 64 + 64 + 8192;

/// Returns `true` when `data` (optionally NUL terminated) is a FlashAttention module request.
pub fn is_flash_attn_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(FLASH_ATTN_MODULE_SENTINEL.as_bytes())
}

/// Shared 12-argument ABI for CDNA and PTX FlashAttention kernels.
pub fn flash_attn_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 12] = [
        ("Q_ptr", 0, 8, true),
        ("K_ptr", 8, 8, true),
        ("V_ptr", 16, 8, true),
        ("O_ptr", 24, 8, true),
        ("num_heads_q", 32, 4, false),
        ("num_heads_kv", 36, 4, false),
        ("seq_q", 40, 4, false),
        ("seq_kv", 44, 4, false),
        ("head_dim", 48, 4, false),
        ("scale", 52, 4, false),
        ("causal", 56, 4, false),
        ("q_offset", 60, 4, false),
    ];
    ARGS.iter()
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

/// Ordered metadata list for kernels emitted by [`emit_flash_attn_module_llvm_ir`] on Wave64 CDNA.
pub fn flash_attn_module_kernel_metadata_list() -> Vec<KernelMetadata> {
    flash_attn_module_kernel_metadata_list_for_target(IsaTarget::Gfx942)
}

/// Ordered metadata list for kernels emitted by [`emit_flash_attn_module_llvm_ir`] on `target`.
pub fn flash_attn_module_kernel_metadata_list_for_target(target: IsaTarget) -> Vec<KernelMetadata> {
    let wf = target.native_wave_size();
    let prefill_lds = if crate::tile::tile_wmma_supported(target) {
        FLASH_ATTN_WMMA_LDS_BYTES
    } else {
        FLASH_ATTN_MFMA_LDS_BYTES
    };
    vec![
        KernelMetadata {
            name: FLASH_ATTN_MFMA_F16.to_owned(),
            symbol: format!("{FLASH_ATTN_MFMA_F16}.kd"),
            kernarg_segment_size: FLASH_ATTN_KERNARG_BYTES,
            group_segment_fixed_size: prefill_lds,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FLASH_ATTN_MFMA_THREADS,
            args: flash_attn_kernel_args(),
        },
        KernelMetadata {
            name: FLASH_ATTN_DECODE_F16.to_owned(),
            symbol: format!("{FLASH_ATTN_DECODE_F16}.kd"),
            kernarg_segment_size: FLASH_ATTN_KERNARG_BYTES,
            group_segment_fixed_size: FLASH_ATTN_DECODE_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FLASH_ATTN_DECODE_THREADS,
            args: flash_attn_kernel_args(),
        },
    ]
}

const ATTN_DATALAYOUT: &str = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9";

/// Emits the Matrix-Core FlashAttention-2 LLVM module (`MFMA` on CDNA, `WMMA` on RDNA3/3.5/4,
/// plus split-KV decode), or `None` on targets without matrix cores (`gfx1030`).
pub fn emit_flash_attn_module_llvm_ir(target: IsaTarget) -> Option<String> {
    let is_cdna = crate::tile::tile_mfma_supported(target);
    let is_wmma = crate::tile::tile_wmma_supported(target);
    if !is_cdna && !is_wmma {
        return None;
    }
    let is_gfx12 = target.is_gfx12_family();
    let mut out = String::with_capacity(256 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_flash_attn'");
    let _ = writeln!(out, "target datalayout = \"{ATTN_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #2\n\
         declare void @llvm.amdgcn.s.barrier() #3\n\
         declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #4\n\
         declare float @llvm.fma.f32(float, float, float) #2\n\
         declare float @llvm.exp2.f32(float) #2\n\
         declare float @llvm.maxnum.f32(float, float) #2\n\
         declare i32 @llvm.umin.i32(i32, i32) #2\n",
    );
    if is_cdna {
        out.push_str(
            "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #4\n\n",
        );
        emit_mfma_prefill_kernel(&mut out);
    } else if is_gfx12 {
        out.push_str(
            "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<8 x half>, <8 x half>, <8 x float>) #4\n\n",
        );
        emit_wmma_prefill_kernel(&mut out, true);
    } else {
        out.push_str(
            "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<16 x half>, <16 x half>, <8 x float>) #4\n\n",
        );
        emit_wmma_prefill_kernel(&mut out, false);
    }
    emit_split_decode_kernel(&mut out);

    let wave_features = if is_cdna {
        "-wavefrontsize32,+wavefrontsize64"
    } else {
        "+wavefrontsize32,-wavefrontsize64"
    };
    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"128,128\" \"target-cpu\"=\"{}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str()
    );
    let _ = writeln!(
        out,
        "attributes #1 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str()
    );
    out.push_str("attributes #2 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    out.push_str("attributes #3 = { convergent nocallback nofree nounwind willreturn }\n");
    out.push_str("attributes #4 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n");
    Some(out)
}

fn emit_mfma_prefill_kernel(out: &mut String) {
    let name = FLASH_ATTN_MFMA_F16;
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_k = internal addrspace(3) global [2112 x half] undef, align 16\n\
         @{name}.lds_vt = internal addrspace(3) global [2560 x half] undef, align 16\n\
         @{name}.lds_red_m = internal addrspace(3) global [64 x float] undef, align 16\n\
         @{name}.lds_red_l = internal addrspace(3) global [64 x float] undef, align 16\n\
         @{name}.lds_alpha = internal addrspace(3) global [32 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) %Q, ptr addrspace(1) %K, ptr addrspace(1) %V, \
         ptr addrspace(1) %O, i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
         i32 %causal, i32 %q_offset) #0 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sq_zero = icmp eq i32 %seq_q, 0\n\
         \x20 br i1 %sq_zero, label %exit, label %init\n\ninit:\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl i32 %lg, 2\n\
         \x20 %qb_blk = shl i32 %bx, 5\n\
         \x20 %w16 = shl i32 %wave, 4\n\
         \x20 %qb_wave = add i32 %qb_blk, %w16\n\
         \x20 %q_pos = add i32 %qb_wave, %l16\n\
         \x20 %q_valid = icmp ult i32 %q_pos, %seq_q\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %nhkv64 = zext i32 %nh_kv to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %skv64 = zext i32 %seq_kv to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %q_bh0 = mul i64 %bz64, %nhq64\n\
         \x20 %q_bh1 = add i64 %q_bh0, %hq64\n\
         \x20 %q_bh2 = mul i64 %q_bh1, %sq64\n\
         \x20 %q_bh_base = mul i64 %q_bh2, %d64\n\
         \x20 %kv_bh0 = mul i64 %bz64, %nhkv64\n\
         \x20 %kv_bh1 = add i64 %kv_bh0, %hkv64\n\
         \x20 %kv_bh2 = mul i64 %kv_bh1, %skv64\n\
         \x20 %kv_bh_base = mul i64 %kv_bh2, %d64\n\
         \x20 %q_pos64 = zext i32 %q_pos to i64\n\
         \x20 %q_row_off0 = mul i64 %q_pos64, %d64\n\
         \x20 %q_row_base = add i64 %q_bh_base, %q_row_off0\n",
    );
    // Preload Q[q_pos][0..d] into 8 `<4 x half>` fragments `%qf0..%qf7`.
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        for e in 0..4u32 {
            let tag = format!("ql{dt}_{e}");
            let _ = write!(
                out,
                "  %{tag}_d0 = add i32 %lk, {}\n  \
                 %{tag}_dok = icmp ult i32 %{tag}_d0, %d\n  \
                 %{tag}_ok = and i1 %q_valid, %{tag}_dok\n  \
                 %{tag}_d64 = zext i32 %{tag}_d0 to i64\n  \
                 %{tag}_i0 = add i64 %q_row_base, %{tag}_d64\n  \
                 %{tag}_i = select i1 %{tag}_ok, i64 %{tag}_i0, i64 %q_bh_base\n  \
                 %{tag}_p = getelementptr inbounds half, ptr addrspace(1) %Q, i64 %{tag}_i\n  \
                 %{tag}_ld = load half, ptr addrspace(1) %{tag}_p, align 2\n  \
                 %{tag}_v = select i1 %{tag}_ok, half %{tag}_ld, half 0xH0000\n",
                d_sub + e
            );
            if e == 0 {
                let _ = writeln!(out, "  %qfv{dt}_0 = insertelement <4 x half> poison, half %{tag}_v, i32 0");
            } else {
                let prev = e - 1;
                let dst = if e == 3 {
                    format!("%qf{dt}")
                } else {
                    format!("%qfv{dt}_{e}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x half> %qfv{dt}_{prev}, half %{tag}_v, i32 {e}"
                );
            }
        }
    }

    // Cooperative K/V loader indices (`tid` in 0..127 -> `kvr0 = tid >> 4` in 0..7, `dcol8 = (tid & 15) << 3`).
    out.push_str(
        "  %kvr0 = lshr i32 %tid, 4\n\
         \x20 %tid_m16 = and i32 %tid, 15\n\
         \x20 %dcol8 = shl i32 %tid_m16, 3\n\
         \x20 %dcol8_64 = zext i32 %dcol8 to i64\n\
         \x20 %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
         \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
         \x20 %kv_por = or i64 %k_pi, %v_pi\n\
         \x20 %kv_pm = and i64 %kv_por, 15\n\
         \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
         \x20 %d_is128 = icmp eq i32 %d, 128\n\
         \x20 %kv_vec_cfg = and i1 %kv_pok, %d_is128\n\
         \x20 %is_causal = icmp ne i32 %causal, 0\n\
         \x20 %q_bmax_r = add i32 %qb_blk, 31\n\
         \x20 %sq_m1 = sub i32 %seq_q, 1\n\
         \x20 %q_bmax = call i32 @llvm.umin.i32(i32 %q_bmax_r, i32 %sq_m1)\n\
         \x20 %clim0 = add i32 %q_bmax, %q_offset\n\
         \x20 %clim1 = add i32 %clim0, 1\n\
         \x20 %clim = call i32 @llvm.umin.i32(i32 %seq_kv, i32 %clim1)\n\
         \x20 %kv_lim = select i1 %is_causal, i32 %clim, i32 %seq_kv\n\
         \x20 %w32 = shl i32 %wave, 5\n\
         \x20 %lg_lt2 = icmp ult i32 %lg, 2\n\
         \x20 %lg_eq0 = icmp eq i32 %lg, 0\n\
         \x20 %lg_eq2 = icmp eq i32 %lg, 2\n\
         \x20 %rm_w0 = add i32 %w32, %l16\n\
         \x20 %rm_w2 = add i32 %rm_w0, 16\n\
         \x20 %rm_oth_off = select i1 %lg_lt2, i32 16, i32 0\n\
         \x20 %rm_rd_idx = add i32 %rm_w0, %rm_oth_off\n\
         \x20 %al_wr_idx = add i32 %w16, %l16\n\
         \x20 %al_rd_idx = add i32 %w16, %lk\n\
         \x20 %q_caus_max = add i32 %q_pos, %q_offset\n\
         \x20 br label %kv_loop\n\nkv_loop:\n\
         \x20 %kv0 = phi i32 [ 0, %init ], [ %kv0n, %kv_end ]\n\
         \x20 %m_cur = phi float [ 0xC620000000000000, %init ], [ %m_new, %kv_end ]\n\
         \x20 %l_cur = phi float [ 0.0, %init ], [ %l_new, %kv_end ]\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %oa{dt} = phi <4 x float> [ zeroinitializer, %init ], [ %on{dt}, %kv_end ]"
        );
    }
    out.push_str(
        "  %kv_done = icmp uge i32 %kv0, %kv_lim\n\
         \x20 br i1 %kv_done, label %epi, label %kv_stage\n\nkv_stage:\n",
    );

    // Stage 16 KV rows (2 chunks `c = 0, 1` of 8 rows) into `@lds_k` and transposed `@lds_vt`.
    for c in 0..2u32 {
        let roff = c * 8;
        let tag = format!("st{c}");
        let _ = write!(
            out,
            "  %{tag}_lr = add i32 %kvr0, {roff}\n  \
             %{tag}_gr = add i32 %kv0, %{tag}_lr\n  \
             %{tag}_rok = icmp ult i32 %{tag}_gr, %seq_kv\n  \
             %{tag}_gr64 = zext i32 %{tag}_gr to i64\n  \
             %{tag}_rld = mul i64 %{tag}_gr64, %d64\n  \
             %{tag}_rbase = add i64 %kv_bh_base, %{tag}_rld\n  \
             %{tag}_vok = and i1 %kv_vec_cfg, %{tag}_rok\n  \
             br i1 %{tag}_vok, label %{tag}_vec, label %{tag}_scl\n\
             {tag}_vec:\n  %{tag}_vi = add i64 %{tag}_rbase, %dcol8_64\n  \
             %{tag}_kp = getelementptr inbounds half, ptr addrspace(1) %K, i64 %{tag}_vi\n  \
             %{tag}_vp = getelementptr inbounds half, ptr addrspace(1) %V, i64 %{tag}_vi\n  \
             %{tag}_kv8 = load <8 x half>, ptr addrspace(1) %{tag}_kp, align 16\n  \
             %{tag}_vv8 = load <8 x half>, ptr addrspace(1) %{tag}_vp, align 16\n  \
             %{tag}_kvh0 = shufflevector <8 x half> %{tag}_kv8, <8 x half> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  \
             %{tag}_kvh1 = shufflevector <8 x half> %{tag}_kv8, <8 x half> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n  \
             br label %{tag}_mrg\n\
             {tag}_scl:\n"
        );
        for e in 0..8u32 {
            let et = format!("{tag}_e{e}");
            let _ = write!(
                out,
                "  %{et}_d = add i32 %dcol8, {e}\n  \
                 %{et}_dok = icmp ult i32 %{et}_d, %d\n  \
                 %{et}_ok = and i1 %{tag}_rok, %{et}_dok\n  \
                 %{et}_d64 = zext i32 %{et}_d to i64\n  \
                 %{et}_i0 = add i64 %{tag}_rbase, %{et}_d64\n  \
                 %{et}_i = select i1 %{et}_ok, i64 %{et}_i0, i64 %kv_bh_base\n  \
                 %{et}_kp = getelementptr inbounds half, ptr addrspace(1) %K, i64 %{et}_i\n  \
                 %{et}_vp = getelementptr inbounds half, ptr addrspace(1) %V, i64 %{et}_i\n  \
                 %{et}_kl = load half, ptr addrspace(1) %{et}_kp, align 2\n  \
                 %{et}_vl = load half, ptr addrspace(1) %{et}_vp, align 2\n  \
                 %{et}_kv = select i1 %{et}_ok, half %{et}_kl, half 0xH0000\n  \
                 %{et}_vv = select i1 %{et}_ok, half %{et}_vl, half 0xH0000\n"
            );
        }
        for half in 0..2u32 {
            let _ = writeln!(
                out,
                "  %{tag}_sk{half}_0 = insertelement <4 x half> poison, half %{tag}_e{}_kv, i32 0",
                4 * half
            );
            for lane in 1..4u32 {
                let prev_l = lane - 1;
                let dst = if lane == 3 {
                    format!("%{tag}_ksh{half}")
                } else {
                    format!("%{tag}_sk{half}_{lane}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x half> %{tag}_sk{half}_{prev_l}, half %{tag}_e{}_kv, i32 {lane}",
                    4 * half + lane
                );
            }
        }
        out.push_str(&format!("  %{tag}_sv0 = insertelement <8 x half> poison, half %{tag}_e0_vv, i32 0\n"));
        for e in 1..8u32 {
            let prev_e = e - 1;
            let dst = if e == 7 {
                format!("%{tag}_sv8")
            } else {
                format!("%{tag}_sv{e}")
            };
            let _ = writeln!(
                out,
                "  {dst} = insertelement <8 x half> %{tag}_sv{prev_e}, half %{tag}_e{e}_vv, i32 {e}"
            );
        }
        let _ = write!(
            out,
            "  br label %{tag}_mrg\n\
             {tag}_mrg:\n  %{tag}_kh0 = phi <4 x half> [ %{tag}_kvh0, %{tag}_vec ], [ %{tag}_ksh0, %{tag}_scl ]\n  \
             %{tag}_kh1 = phi <4 x half> [ %{tag}_kvh1, %{tag}_vec ], [ %{tag}_ksh1, %{tag}_scl ]\n  \
             %{tag}_v8 = phi <8 x half> [ %{tag}_vv8, %{tag}_vec ], [ %{tag}_sv8, %{tag}_scl ]\n  \
             %{tag}_ksr = mul i32 %{tag}_lr, 132\n  \
             %{tag}_ksi0 = add i32 %{tag}_ksr, %dcol8\n  \
             %{tag}_ksi1 = add i32 %{tag}_ksi0, 4\n  \
             %{tag}_ksp0 = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %{tag}_ksi0\n  \
             %{tag}_ksp1 = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %{tag}_ksi1\n  \
             store <4 x half> %{tag}_kh0, ptr addrspace(3) %{tag}_ksp0, align 8\n  \
             store <4 x half> %{tag}_kh1, ptr addrspace(3) %{tag}_ksp1, align 8\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{tag}_ve{e} = extractelement <8 x half> %{tag}_v8, i32 {e}\n  \
                 %{tag}_vd{e} = add i32 %dcol8, {e}\n  \
                 %{tag}_vdr{e} = mul i32 %{tag}_vd{e}, 20\n  \
                 %{tag}_vti{e} = add i32 %{tag}_vdr{e}, %{tag}_lr\n  \
                 %{tag}_vtp{e} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %{tag}_vti{e}\n  \
                 store half %{tag}_ve{e}, ptr addrspace(3) %{tag}_vtp{e}, align 2\n"
            );
        }
    }
    out.push_str(barrier);

    // Step A: S^T = K @ Q^T via 8 MFMAs across head_dim <= 128.
    out.push_str("  %kr_base = mul i32 %l16, 132\n  %kr_idx0 = add i32 %kr_base, %lk\n");
    let mut st_cur = "zeroinitializer".to_owned();
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %ki{dt} = add i32 %kr_idx0, {d_sub}\n  \
             %kp{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %ki{dt}\n  \
             %kf{dt} = load <4 x half>, ptr addrspace(3) %kp{dt}, align 8\n  \
             %st{dt} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %kf{dt}, <4 x half> %qf{dt}, <4 x float> {st_cur}, i32 0, i32 0, i32 0)\n"
        );
        st_cur = format!("%st{dt}");
    }

    // Step B: Scale, mask, and online softmax across the 4 `lg` lanes sharing `q_pos = qb_wave + l16`.
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %kvp{e}_0 = add i32 %kv0, %lk\n  \
             %kvp{e} = add i32 %kvp{e}_0, {e}\n  \
             %kvi{e} = icmp ult i32 %kvp{e}, %seq_kv\n  \
             %cle{e} = icmp ule i32 %kvp{e}, %q_caus_max\n  \
             %cok{e} = select i1 %is_causal, i1 %cle{e}, i1 true\n  \
             %vq{e} = and i1 %q_valid, %kvi{e}\n  \
             %val{e} = and i1 %vq{e}, %cok{e}\n  \
             %sr{e} = extractelement <4 x float> %st7, i32 {e}\n  \
             %ss{e} = fmul float %sr{e}, %scale\n  \
             %s{e} = select i1 %val{e}, float %ss{e}, float 0xC620000000000000\n"
        );
    }
    let _ = write!(
        out,
        "  %m01 = call float @llvm.maxnum.f32(float %s0, float %s1)\n  \
         %m23 = call float @llvm.maxnum.f32(float %s2, float %s3)\n  \
         %mloc = call float @llvm.maxnum.f32(float %m01, float %m23)\n  \
         %mloc_i = bitcast float %mloc to i32\n  \
         %msw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %mloc_i, i32 16415)\n  \
         %msw = bitcast i32 %msw_i to float\n  \
         %mhalf = call float @llvm.maxnum.f32(float %mloc, float %msw)\n  \
         br i1 %lg_eq0, label %mw0, label %mw_chk2\n\
         mw0:\n  %mwp0 = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_m, i32 %rm_w0\n  \
         store float %mhalf, ptr addrspace(3) %mwp0, align 4\n  br label %mw_sync\n\
         mw_chk2:\n  br i1 %lg_eq2, label %mw2, label %mw_sync\n\
         mw2:\n  %mwp2 = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_m, i32 %rm_w2\n  \
         store float %mhalf, ptr addrspace(3) %mwp2, align 4\n  br label %mw_sync\n\
         mw_sync:\n"
    );
    out.push_str(barrier);
    let _ = write!(
        out,
        "  %mrp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_m, i32 %rm_rd_idx\n  \
         %moth = load float, ptr addrspace(3) %mrp, align 4\n  \
         %mtile = call float @llvm.maxnum.f32(float %mhalf, float %moth)\n  \
         %m_new = call float @llvm.maxnum.f32(float %m_cur, float %mtile)\n  \
         %mdiff = fsub float %m_cur, %m_new\n  \
         %mdiff2 = fmul float %mdiff, 0x3FF7154760000000\n  \
         %alpha_row = call float @llvm.exp2.f32(float %mdiff2)\n"
    );
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %sd{e} = fsub float %s{e}, %m_new\n  \
             %sd2_{e} = fmul float %sd{e}, 0x3FF7154760000000\n  \
             %pe_r{e} = call float @llvm.exp2.f32(float %sd2_{e})\n  \
             %p{e} = select i1 %val{e}, float %pe_r{e}, float 0.0\n  \
             %ph{e} = fptrunc float %p{e} to half\n"
        );
        if e == 0 {
            out.push_str("  %pfv0 = insertelement <4 x half> poison, half %ph0, i32 0\n");
        } else {
            let prev = e - 1;
            let dst = if e == 3 { "%pfrag".to_owned() } else { format!("%pfv{e}") };
            let _ = writeln!(out, "  {dst} = insertelement <4 x half> %pfv{prev}, half %ph{e}, i32 {e}");
        }
    }
    let _ = write!(
        out,
        "  %l01 = fadd float %p0, %p1\n  \
         %l23 = fadd float %p2, %p3\n  \
         %lloc = fadd float %l01, %l23\n  \
         %lloc_i = bitcast float %lloc to i32\n  \
         %lsw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %lloc_i, i32 16415)\n  \
         %lsw = bitcast i32 %lsw_i to float\n  \
         %lhalf = fadd float %lloc, %lsw\n  \
         br i1 %lg_eq0, label %lw0, label %lw_chk2\n\
         lw0:\n  %lwp0 = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_l, i32 %rm_w0\n  \
         store float %lhalf, ptr addrspace(3) %lwp0, align 4\n  \
         %awp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_alpha, i32 %al_wr_idx\n  \
         store float %alpha_row, ptr addrspace(3) %awp, align 4\n  br label %lw_sync\n\
         lw_chk2:\n  br i1 %lg_eq2, label %lw2, label %lw_sync\n\
         lw2:\n  %lwp2 = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_l, i32 %rm_w2\n  \
         store float %lhalf, ptr addrspace(3) %lwp2, align 4\n  br label %lw_sync\n\
         lw_sync:\n"
    );
    out.push_str(barrier);
    let _ = write!(
        out,
        "  %lrp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_l, i32 %rm_rd_idx\n  \
         %loth = load float, ptr addrspace(3) %lrp, align 4\n  \
         %ltile = fadd float %lhalf, %loth\n  \
         %l_new = call float @llvm.fma.f32(float %l_cur, float %alpha_row, float %ltile)\n  \
         %arp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_alpha, i32 %al_rd_idx\n  \
         %avec = load <4 x float>, ptr addrspace(3) %arp, align 16\n"
    );

    // Step C: Rescale O accumulators by `%avec` (`alpha[4*lg + 0..3]`) and accumulate `P @ V`.
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %os{dt} = fmul <4 x float> %oa{dt}, %avec\n  \
             %vd{dt} = add i32 %l16, {d_sub}\n  \
             %vr{dt} = mul i32 %vd{dt}, 20\n  \
             %vi{dt} = add i32 %vr{dt}, %lk\n  \
             %vp{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %vi{dt}\n  \
             %vf{dt} = load <4 x half>, ptr addrspace(3) %vp{dt}, align 8\n  \
             %on{dt} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %pfrag, <4 x half> %vf{dt}, <4 x float> %os{dt}, i32 0, i32 0, i32 0)\n"
        );
    }
    out.push_str(barrier);
    out.push_str("  %kv0n = add i32 %kv0, 16\n  br label %kv_end\nkv_end:\n  br label %kv_loop\n\nepi:\n");
    let _ = write!(
        out,
        "  %l_pos = fcmp ogt float %l_cur, 0.0\n  \
         %inv_r = fdiv float 1.0, %l_cur\n  \
         %inv_row = select i1 %l_pos, float %inv_r, float 0.0\n  \
         br i1 %lg_eq0, label %iw0, label %iw_sync\n\
         iw0:\n  %iwp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_alpha, i32 %al_wr_idx\n  \
         store float %inv_row, ptr addrspace(3) %iwp, align 4\n  br label %iw_sync\n\
         iw_sync:\n"
    );
    out.push_str(barrier);
    let _ = write!(
        out,
        "  %irp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_alpha, i32 %al_rd_idx\n  \
         %ivec = load <4 x float>, ptr addrspace(3) %irp, align 16\n"
    );
    for dt in 0..8u32 {
        let _ = writeln!(out, "  %ofn{dt} = fmul <4 x float> %oa{dt}, %ivec");
    }
    let mut prev_lbl = String::new();
    let mut first = true;
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        for e in 0..4u32 {
            let t = format!("o{dt}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_lbl}:");
            }
            first = false;
            let nxt = format!("onx{dt}_{e}");
            let _ = write!(
                out,
                "  %{t}_r0 = add i32 %qb_wave, %lk\n  \
                 %{t}_r = add i32 %{t}_r0, {e}\n  \
                 %{t}_c = add i32 %l16, {d_sub}\n  \
                 %{t}_rok = icmp ult i32 %{t}_r, %seq_q\n  \
                 %{t}_cok = icmp ult i32 %{t}_c, %d\n  \
                 %{t}_ok = and i1 %{t}_rok, %{t}_cok\n  \
                 br i1 %{t}_ok, label %ost{t}, label %{nxt}\n\
                 ost{t}:\n  %{t}_vf = extractelement <4 x float> %ofn{dt}, i32 {e}\n  \
                 %{t}_vh = fptrunc float %{t}_vf to half\n  \
                 %{t}_r64 = zext i32 %{t}_r to i64\n  \
                 %{t}_c64 = zext i32 %{t}_c to i64\n  \
                 %{t}_ro = mul i64 %{t}_r64, %d64\n  \
                 %{t}_i0 = add i64 %q_bh_base, %{t}_ro\n  \
                 %{t}_i = add i64 %{t}_i0, %{t}_c64\n  \
                 %{t}_p = getelementptr inbounds half, ptr addrspace(1) %O, i64 %{t}_i\n  \
                 store half %{t}_vh, ptr addrspace(1) %{t}_p, align 2\n  \
                 br label %{nxt}\n"
            );
            prev_lbl = nxt;
        }
    }
    let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
}

/// Emits RDNA3 / RDNA3.5 (`is_gfx12 = false`) and RDNA4 (`is_gfx12 = true`) Wave32 `WMMA`
/// FlashAttention-2 prefill (`block = 128` = 4 Wave32s, `BR = 32` query rows, `BC = 16` KV rows).
fn emit_wmma_prefill_kernel(out: &mut String, is_gfx12: bool) {
    let name = FLASH_ATTN_MFMA_F16;
    let frag_lanes = if is_gfx12 { 8u32 } else { 16u32 };
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_q = internal addrspace(3) global [4224 x half] undef, align 16\n\
         @{name}.lds_k = internal addrspace(3) global [2112 x half] undef, align 16\n\
         @{name}.lds_vt = internal addrspace(3) global [2560 x half] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) %Q, ptr addrspace(1) %K, ptr addrspace(1) %V, \
         ptr addrspace(1) %O, i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
         i32 %causal, i32 %q_offset) #0 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sq_zero = icmp eq i32 %seq_q, 0\n\
         \x20 br i1 %sq_zero, label %exit, label %init\n\ninit:\n\
         \x20 %wave = lshr i32 %tid, 5\n\
         \x20 %lane = and i32 %tid, 31\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lh = lshr i32 %lane, 4\n\
         \x20 %q_half = and i32 %wave, 1\n\
         \x20 %d_half = lshr i32 %wave, 1\n\
         \x20 %qb_blk = shl i32 %bx, 5\n\
         \x20 %qh16 = shl i32 %q_half, 4\n\
         \x20 %dh64 = shl i32 %d_half, 6\n\
         \x20 %qb_wave = add i32 %qb_blk, %qh16\n\
         \x20 %q_pos = add i32 %qb_wave, %l16\n\
         \x20 %q_valid = icmp ult i32 %q_pos, %seq_q\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %nhkv64 = zext i32 %nh_kv to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %skv64 = zext i32 %seq_kv to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %q_bh0 = mul i64 %bz64, %nhq64\n\
         \x20 %q_bh1 = add i64 %q_bh0, %hq64\n\
         \x20 %q_bh2 = mul i64 %q_bh1, %sq64\n\
         \x20 %q_bh_base = mul i64 %q_bh2, %d64\n\
         \x20 %kv_bh0 = mul i64 %bz64, %nhkv64\n\
         \x20 %kv_bh1 = add i64 %kv_bh0, %hkv64\n\
         \x20 %kv_bh2 = mul i64 %kv_bh1, %skv64\n\
         \x20 %kv_bh_base = mul i64 %kv_bh2, %d64\n\
         \x20 %kvr0 = lshr i32 %tid, 4\n\
         \x20 %tid_m16 = and i32 %tid, 15\n\
         \x20 %dcol8 = shl i32 %tid_m16, 3\n\
         \x20 %dcol8_64 = zext i32 %dcol8 to i64\n\
         \x20 %q_pi = ptrtoint ptr addrspace(1) %Q to i64\n\
         \x20 %q_pm = and i64 %q_pi, 15\n\
         \x20 %q_pok = icmp eq i64 %q_pm, 0\n\
         \x20 %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
         \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
         \x20 %kv_por = or i64 %k_pi, %v_pi\n\
         \x20 %kv_pm = and i64 %kv_por, 15\n\
         \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
         \x20 %d_is128 = icmp eq i32 %d, 128\n\
         \x20 %q_vec_cfg = and i1 %q_pok, %d_is128\n\
         \x20 %kv_vec_cfg = and i1 %kv_pok, %d_is128\n",
    );
    if is_gfx12 {
        out.push_str("  %lk = shl i32 %lh, 3\n  %lrow_off = shl i32 %lh, 3\n");
    } else {
        out.push_str("  %lk = add i32 0, 0\n  %lrow_off = add i32 %lh, 0\n");
    }

    // Cooperatively stage 32 Q rows (`qc = 0..4` chunks of 8 rows) into `@lds_q`.
    for qc in 0..4u32 {
        let roff = qc * 8;
        let tag = format!("qst{qc}");
        let _ = write!(
            out,
            "  %{tag}_lr = add i32 %kvr0, {roff}\n  \
             %{tag}_gr = add i32 %qb_blk, %{tag}_lr\n  \
             %{tag}_rok = icmp ult i32 %{tag}_gr, %seq_q\n  \
             %{tag}_gr64 = zext i32 %{tag}_gr to i64\n  \
             %{tag}_rld = mul i64 %{tag}_gr64, %d64\n  \
             %{tag}_rbase = add i64 %q_bh_base, %{tag}_rld\n  \
             %{tag}_vok = and i1 %q_vec_cfg, %{tag}_rok\n  \
             br i1 %{tag}_vok, label %{tag}_vec, label %{tag}_scl\n\
             {tag}_vec:\n  %{tag}_vi = add i64 %{tag}_rbase, %dcol8_64\n  \
             %{tag}_qp = getelementptr inbounds half, ptr addrspace(1) %Q, i64 %{tag}_vi\n  \
             %{tag}_qv8 = load <8 x half>, ptr addrspace(1) %{tag}_qp, align 16\n  \
             %{tag}_qvh0 = shufflevector <8 x half> %{tag}_qv8, <8 x half> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  \
             %{tag}_qvh1 = shufflevector <8 x half> %{tag}_qv8, <8 x half> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n  \
             br label %{tag}_mrg\n\
             {tag}_scl:\n"
        );
        for e in 0..8u32 {
            let et = format!("{tag}_e{e}");
            let _ = write!(
                out,
                "  %{et}_d = add i32 %dcol8, {e}\n  \
                 %{et}_dok = icmp ult i32 %{et}_d, %d\n  \
                 %{et}_ok = and i1 %{tag}_rok, %{et}_dok\n  \
                 %{et}_d64 = zext i32 %{et}_d to i64\n  \
                 %{et}_i0 = add i64 %{tag}_rbase, %{et}_d64\n  \
                 %{et}_i = select i1 %{et}_ok, i64 %{et}_i0, i64 %q_bh_base\n  \
                 %{et}_qp = getelementptr inbounds half, ptr addrspace(1) %Q, i64 %{et}_i\n  \
                 %{et}_ql = load half, ptr addrspace(1) %{et}_qp, align 2\n  \
                 %{et}_qv = select i1 %{et}_ok, half %{et}_ql, half 0xH0000\n"
            );
        }
        for half in 0..2u32 {
            let _ = writeln!(
                out,
                "  %{tag}_sq{half}_0 = insertelement <4 x half> poison, half %{tag}_e{}_qv, i32 0",
                4 * half
            );
            for lane in 1..4u32 {
                let prev_l = lane - 1;
                let dst = if lane == 3 {
                    format!("%{tag}_qsh{half}")
                } else {
                    format!("%{tag}_sq{half}_{lane}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x half> %{tag}_sq{half}_{prev_l}, half %{tag}_e{}_qv, i32 {lane}",
                    4 * half + lane
                );
            }
        }
        let _ = write!(
            out,
            "  br label %{tag}_mrg\n\
             {tag}_mrg:\n  %{tag}_qh0 = phi <4 x half> [ %{tag}_qvh0, %{tag}_vec ], [ %{tag}_qsh0, %{tag}_scl ]\n  \
             %{tag}_qh1 = phi <4 x half> [ %{tag}_qvh1, %{tag}_vec ], [ %{tag}_qsh1, %{tag}_scl ]\n  \
             %{tag}_qsr = mul i32 %{tag}_lr, 132\n  \
             %{tag}_qsi0 = add i32 %{tag}_qsr, %dcol8\n  \
             %{tag}_qsi1 = add i32 %{tag}_qsi0, 4\n  \
             %{tag}_qsp0 = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_q, i32 %{tag}_qsi0\n  \
             %{tag}_qsp1 = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_q, i32 %{tag}_qsi1\n  \
             store <4 x half> %{tag}_qh0, ptr addrspace(3) %{tag}_qsp0, align 8\n  \
             store <4 x half> %{tag}_qh1, ptr addrspace(3) %{tag}_qsp1, align 8\n"
        );
    }
    out.push_str(barrier);

    out.push_str(
        "  %is_causal = icmp ne i32 %causal, 0\n\
         \x20 %q_bmax_r = add i32 %qb_blk, 31\n\
         \x20 %sq_m1 = sub i32 %seq_q, 1\n\
         \x20 %q_bmax = call i32 @llvm.umin.i32(i32 %q_bmax_r, i32 %sq_m1)\n\
         \x20 %clim0 = add i32 %q_bmax, %q_offset\n\
         \x20 %clim1 = add i32 %clim0, 1\n\
         \x20 %clim = call i32 @llvm.umin.i32(i32 %seq_kv, i32 %clim1)\n\
         \x20 %kv_lim = select i1 %is_causal, i32 %clim, i32 %seq_kv\n\
         \x20 %q_lds_r = add i32 %qh16, %l16\n\
         \x20 %qr_base = mul i32 %q_lds_r, 132\n\
         \x20 %qr_idx0 = add i32 %qr_base, %lk\n\
         \x20 %kr_base = mul i32 %l16, 132\n\
         \x20 %kr_idx0 = add i32 %kr_base, %lk\n\
         \x20 %q_caus_max = add i32 %q_pos, %q_offset\n\
         \x20 %lh_z = icmp eq i32 %lh, 0\n\
         \x20 br label %q_done\nq_done:\n\
         \x20 br label %kv_loop\n\nkv_loop:\n\
         \x20 %kv0 = phi i32 [ 0, %q_done ], [ %kv0n, %kv_end ]\n\
         \x20 %m_cur = phi float [ 0xC620000000000000, %q_done ], [ %m_new, %kv_end ]\n\
         \x20 %l_cur = phi float [ 0.0, %q_done ], [ %l_new, %kv_end ]\n",
    );
    for dt in 0..4u32 {
        let _ = writeln!(
            out,
            "  %oa{dt} = phi <8 x float> [ zeroinitializer, %q_done ], [ %on{dt}, %kv_end ]"
        );
    }
    out.push_str(
        "  %kv_done = icmp uge i32 %kv0, %kv_lim\n\
         \x20 br i1 %kv_done, label %epi, label %kv_stage\n\nkv_stage:\n",
    );

    // Stage 16 KV rows (`c = 0, 1` of 8 rows) into `@lds_k` and transposed `@lds_vt`.
    for c in 0..2u32 {
        let roff = c * 8;
        let tag = format!("st{c}");
        let _ = write!(
            out,
            "  %{tag}_lr = add i32 %kvr0, {roff}\n  \
             %{tag}_gr = add i32 %kv0, %{tag}_lr\n  \
             %{tag}_rok = icmp ult i32 %{tag}_gr, %seq_kv\n  \
             %{tag}_gr64 = zext i32 %{tag}_gr to i64\n  \
             %{tag}_rld = mul i64 %{tag}_gr64, %d64\n  \
             %{tag}_rbase = add i64 %kv_bh_base, %{tag}_rld\n  \
             %{tag}_vok = and i1 %kv_vec_cfg, %{tag}_rok\n  \
             br i1 %{tag}_vok, label %{tag}_vec, label %{tag}_scl\n\
             {tag}_vec:\n  %{tag}_vi = add i64 %{tag}_rbase, %dcol8_64\n  \
             %{tag}_kp = getelementptr inbounds half, ptr addrspace(1) %K, i64 %{tag}_vi\n  \
             %{tag}_vp = getelementptr inbounds half, ptr addrspace(1) %V, i64 %{tag}_vi\n  \
             %{tag}_kv8 = load <8 x half>, ptr addrspace(1) %{tag}_kp, align 16\n  \
             %{tag}_vv8 = load <8 x half>, ptr addrspace(1) %{tag}_vp, align 16\n  \
             %{tag}_kvh0 = shufflevector <8 x half> %{tag}_kv8, <8 x half> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  \
             %{tag}_kvh1 = shufflevector <8 x half> %{tag}_kv8, <8 x half> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n  \
             br label %{tag}_mrg\n\
             {tag}_scl:\n"
        );
        for e in 0..8u32 {
            let et = format!("{tag}_e{e}");
            let _ = write!(
                out,
                "  %{et}_d = add i32 %dcol8, {e}\n  \
                 %{et}_dok = icmp ult i32 %{et}_d, %d\n  \
                 %{et}_ok = and i1 %{tag}_rok, %{et}_dok\n  \
                 %{et}_d64 = zext i32 %{et}_d to i64\n  \
                 %{et}_i0 = add i64 %{tag}_rbase, %{et}_d64\n  \
                 %{et}_i = select i1 %{et}_ok, i64 %{et}_i0, i64 %kv_bh_base\n  \
                 %{et}_kp = getelementptr inbounds half, ptr addrspace(1) %K, i64 %{et}_i\n  \
                 %{et}_vp = getelementptr inbounds half, ptr addrspace(1) %V, i64 %{et}_i\n  \
                 %{et}_kl = load half, ptr addrspace(1) %{et}_kp, align 2\n  \
                 %{et}_vl = load half, ptr addrspace(1) %{et}_vp, align 2\n  \
                 %{et}_kv = select i1 %{et}_ok, half %{et}_kl, half 0xH0000\n  \
                 %{et}_vv = select i1 %{et}_ok, half %{et}_vl, half 0xH0000\n"
            );
        }
        for half in 0..2u32 {
            let _ = writeln!(
                out,
                "  %{tag}_sk{half}_0 = insertelement <4 x half> poison, half %{tag}_e{}_kv, i32 0",
                4 * half
            );
            for lane in 1..4u32 {
                let prev_l = lane - 1;
                let dst = if lane == 3 {
                    format!("%{tag}_ksh{half}")
                } else {
                    format!("%{tag}_sk{half}_{lane}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x half> %{tag}_sk{half}_{prev_l}, half %{tag}_e{}_kv, i32 {lane}",
                    4 * half + lane
                );
            }
        }
        out.push_str(&format!("  %{tag}_sv0 = insertelement <8 x half> poison, half %{tag}_e0_vv, i32 0\n"));
        for e in 1..8u32 {
            let prev_e = e - 1;
            let dst = if e == 7 {
                format!("%{tag}_sv8")
            } else {
                format!("%{tag}_sv{e}")
            };
            let _ = writeln!(
                out,
                "  {dst} = insertelement <8 x half> %{tag}_sv{prev_e}, half %{tag}_e{e}_vv, i32 {e}"
            );
        }
        let _ = write!(
            out,
            "  br label %{tag}_mrg\n\
             {tag}_mrg:\n  %{tag}_kh0 = phi <4 x half> [ %{tag}_kvh0, %{tag}_vec ], [ %{tag}_ksh0, %{tag}_scl ]\n  \
             %{tag}_kh1 = phi <4 x half> [ %{tag}_kvh1, %{tag}_vec ], [ %{tag}_ksh1, %{tag}_scl ]\n  \
             %{tag}_v8 = phi <8 x half> [ %{tag}_vv8, %{tag}_vec ], [ %{tag}_sv8, %{tag}_scl ]\n  \
             %{tag}_ksr = mul i32 %{tag}_lr, 132\n  \
             %{tag}_ksi0 = add i32 %{tag}_ksr, %dcol8\n  \
             %{tag}_ksi1 = add i32 %{tag}_ksi0, 4\n  \
             %{tag}_ksp0 = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %{tag}_ksi0\n  \
             %{tag}_ksp1 = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %{tag}_ksi1\n  \
             store <4 x half> %{tag}_kh0, ptr addrspace(3) %{tag}_ksp0, align 8\n  \
             store <4 x half> %{tag}_kh1, ptr addrspace(3) %{tag}_ksp1, align 8\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{tag}_ve{e} = extractelement <8 x half> %{tag}_v8, i32 {e}\n  \
                 %{tag}_vd{e} = add i32 %dcol8, {e}\n  \
                 %{tag}_vdr{e} = mul i32 %{tag}_vd{e}, 20\n  \
                 %{tag}_vti{e} = add i32 %{tag}_vdr{e}, %{tag}_lr\n  \
                 %{tag}_vtp{e} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %{tag}_vti{e}\n  \
                 store half %{tag}_ve{e}, ptr addrspace(3) %{tag}_vtp{e}, align 2\n"
            );
        }
    }
    out.push_str(barrier);

    // Step A: S^T = K @ Q^T via 8 WMMAs across head_dim <= 128.
    let mut st_cur = "zeroinitializer".to_owned();
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %ki{dt} = add i32 %kr_idx0, {d_sub}\n  \
             %kp{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %ki{dt}\n  \
             %kf{dt} = load <{frag_lanes} x half>, ptr addrspace(3) %kp{dt}, align 8\n  \
             %qi{dt} = add i32 %qr_idx0, {d_sub}\n  \
             %qp{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_q, i32 %qi{dt}\n  \
             %qf{dt} = load <{frag_lanes} x half>, ptr addrspace(3) %qp{dt}, align 8\n  \
             %st{dt} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<{frag_lanes} x half> %kf{dt}, <{frag_lanes} x half> %qf{dt}, <8 x float> {st_cur})\n"
        );
        st_cur = format!("%st{dt}");
    }

    // Step B: Online softmax across the 16 KV scores for query row `q_pos = qb_wave + l16`.
    for e in 0..8u32 {
        let kv_elem_off = if is_gfx12 { e } else { 2 * e };
        let _ = write!(
            out,
            "  %kvp{e}_0 = add i32 %kv0, %lrow_off\n  \
             %kvp{e} = add i32 %kvp{e}_0, {kv_elem_off}\n  \
             %kvi{e} = icmp ult i32 %kvp{e}, %seq_kv\n  \
             %cle{e} = icmp ule i32 %kvp{e}, %q_caus_max\n  \
             %cok{e} = select i1 %is_causal, i1 %cle{e}, i1 true\n  \
             %vq{e} = and i1 %q_valid, %kvi{e}\n  \
             %val{e} = and i1 %vq{e}, %cok{e}\n  \
             %sr{e} = extractelement <8 x float> %st7, i32 {e}\n  \
             %ss{e} = fmul float %sr{e}, %scale\n  \
             %s{e} = select i1 %val{e}, float %ss{e}, float 0xC620000000000000\n"
        );
    }
    out.push_str(
        "  %m01 = call float @llvm.maxnum.f32(float %s0, float %s1)\n\
         \x20 %m23 = call float @llvm.maxnum.f32(float %s2, float %s3)\n\
         \x20 %m45 = call float @llvm.maxnum.f32(float %s4, float %s5)\n\
         \x20 %m67 = call float @llvm.maxnum.f32(float %s6, float %s7)\n\
         \x20 %m03 = call float @llvm.maxnum.f32(float %m01, float %m23)\n\
         \x20 %m47 = call float @llvm.maxnum.f32(float %m45, float %m67)\n\
         \x20 %mloc = call float @llvm.maxnum.f32(float %m03, float %m47)\n\
         \x20 %mloc_i = bitcast float %mloc to i32\n\
         \x20 %msw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %mloc_i, i32 16415)\n\
         \x20 %msw = bitcast i32 %msw_i to float\n\
         \x20 %mtile = call float @llvm.maxnum.f32(float %mloc, float %msw)\n\
         \x20 %m_new = call float @llvm.maxnum.f32(float %m_cur, float %mtile)\n\
         \x20 %mdiff = fsub float %m_cur, %m_new\n\
         \x20 %mdiff2 = fmul float %mdiff, 0x3FF7154760000000\n\
         \x20 %alpha_row = call float @llvm.exp2.f32(float %mdiff2)\n",
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %sd{e} = fsub float %s{e}, %m_new\n  \
             %sd2_{e} = fmul float %sd{e}, 0x3FF7154760000000\n  \
             %pe_r{e} = call float @llvm.exp2.f32(float %sd2_{e})\n  \
             %p{e} = select i1 %val{e}, float %pe_r{e}, float 0.0\n  \
             %ph{e} = fptrunc float %p{e} to half\n"
        );
        if e == 0 {
            out.push_str("  %pfv0 = insertelement <8 x half> poison, half %ph0, i32 0\n");
        } else {
            let prev = e - 1;
            let dst = if e == 7 {
                "%pself8".to_owned()
            } else {
                format!("%pfv{e}")
            };
            let _ = writeln!(
                out,
                "  {dst} = insertelement <8 x half> %pfv{prev}, half %ph{e}, i32 {e}"
            );
        }
    }
    if is_gfx12 {
        let _ =
            writeln!(out, "  %pfrag = bitcast <8 x half> %pself8 to <8 x half>");
    } else {
        out.push_str("  %psi4 = bitcast <8 x half> %pself8 to <4 x i32>\n");
        for w in 0..4u32 {
            let _ = write!(
                out,
                "  %psi_{w} = extractelement <4 x i32> %psi4, i32 {w}\n  \
                 %psw_{w} = call i32 @llvm.amdgcn.ds.swizzle(i32 %psi_{w}, i32 16415)\n"
            );
            if w == 0 {
                out.push_str("  %pswv0 = insertelement <4 x i32> poison, i32 %psw_0, i32 0\n");
            } else {
                let prev = w - 1;
                let dst = if w == 3 {
                    "%pswiz4".to_owned()
                } else {
                    format!("%pswv{w}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x i32> %pswv{prev}, i32 %psw_{w}, i32 {w}"
                );
            }
        }
        out.push_str(
            "  %pswiz8 = bitcast <4 x i32> %pswiz4 to <8 x half>\n\
             \x20 %peven8 = select i1 %lh_z, <8 x half> %pself8, <8 x half> %pswiz8\n\
             \x20 %podd8 = select i1 %lh_z, <8 x half> %pswiz8, <8 x half> %pself8\n\
             \x20 %pfrag = shufflevector <8 x half> %peven8, <8 x half> %podd8, <16 x i32> <i32 0, i32 8, i32 1, i32 9, i32 2, i32 10, i32 3, i32 11, i32 4, i32 12, i32 5, i32 13, i32 6, i32 14, i32 7, i32 15>\n",
        );
    }
    out.push_str(
        "  %l01 = fadd float %p0, %p1\n\
         \x20 %l23 = fadd float %p2, %p3\n\
         \x20 %l45 = fadd float %p4, %p5\n\
         \x20 %l67 = fadd float %p6, %p7\n\
         \x20 %l03 = fadd float %l01, %l23\n\
         \x20 %l47 = fadd float %l45, %l67\n\
         \x20 %lloc = fadd float %l03, %l47\n\
         \x20 %lloc_i = bitcast float %lloc to i32\n\
         \x20 %lsw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %lloc_i, i32 16415)\n\
         \x20 %lsw = bitcast i32 %lsw_i to float\n\
         \x20 %ltile = fadd float %lloc, %lsw\n\
         \x20 %l_new = call float @llvm.fma.f32(float %l_cur, float %alpha_row, float %ltile)\n",
    );
    out.push_str("  %av0 = insertelement <8 x float> poison, float %alpha_row, i32 0\n");
    for e in 1..8u32 {
        let prev = e - 1;
        let dst = if e == 7 {
            "%avec".to_owned()
        } else {
            format!("%av{e}")
        };
        let _ = writeln!(
            out,
            "  {dst} = insertelement <8 x float> %av{prev}, float %alpha_row, i32 {e}"
        );
    }

    // Step C: O^T[d, q] = alpha_row * O^T[d, q] + V^T[d, kv] @ P^T[kv, q] for this wave's 4 `dt` slices.
    for dt in 0..4u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %os{dt} = fmul <8 x float> %oa{dt}, %avec\n  \
             %vd0_{dt} = add i32 %dh64, {d_sub}\n  \
             %vd{dt} = add i32 %vd0_{dt}, %l16\n  \
             %vr{dt} = mul i32 %vd{dt}, 20\n  \
             %vi{dt} = add i32 %vr{dt}, %lk\n  \
             %vp{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %vi{dt}\n  \
             %vf{dt} = load <{frag_lanes} x half>, ptr addrspace(3) %vp{dt}, align 8\n  \
             %on{dt} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<{frag_lanes} x half> %vf{dt}, <{frag_lanes} x half> %pfrag, <8 x float> %os{dt})\n"
        );
    }
    out.push_str(barrier);
    out.push_str("  %kv0n = add i32 %kv0, 16\n  br label %kv_end\nkv_end:\n  br label %kv_loop\n\nepi:\n");
    out.push_str(
        "  %l_pos = fcmp ogt float %l_cur, 0.0\n\
         \x20 %inv_r = fdiv float 1.0, %l_cur\n\
         \x20 %inv_row = select i1 %l_pos, float %inv_r, float 0.0\n\
         \x20 %iv0 = insertelement <8 x float> poison, float %inv_row, i32 0\n",
    );
    for e in 1..8u32 {
        let prev = e - 1;
        let dst = if e == 7 {
            "%ivec".to_owned()
        } else {
            format!("%iv{e}")
        };
        let _ = writeln!(
            out,
            "  {dst} = insertelement <8 x float> %iv{prev}, float %inv_row, i32 {e}"
        );
    }
    for dt in 0..4u32 {
        let _ = writeln!(out, "  %ofn{dt} = fmul <8 x float> %oa{dt}, %ivec");
    }
    out.push_str("  %qp64 = zext i32 %q_pos to i64\n  %qro = mul i64 %qp64, %d64\n  %orow_base = add i64 %q_bh_base, %qro\n");
    let mut prev_lbl = String::new();
    let mut first = true;
    for dt in 0..4u32 {
        let d_sub = dt * 16;
        for e in 0..8u32 {
            let t = format!("o{dt}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_lbl}:");
            }
            first = false;
            let nxt = format!("onx{dt}_{e}");
            let d_elem_off = if is_gfx12 { d_sub + e } else { d_sub + 2 * e };
            let _ = write!(
                out,
                "  %{t}_c0 = add i32 %dh64, %lrow_off\n  \
                 %{t}_c = add i32 %{t}_c0, {d_elem_off}\n  \
                 %{t}_cok = icmp ult i32 %{t}_c, %d\n  \
                 %{t}_ok = and i1 %q_valid, %{t}_cok\n  \
                 br i1 %{t}_ok, label %ost{t}, label %{nxt}\n\
                 ost{t}:\n  %{t}_vf = extractelement <8 x float> %ofn{dt}, i32 {e}\n  \
                 %{t}_vh = fptrunc float %{t}_vf to half\n  \
                 %{t}_c64 = zext i32 %{t}_c to i64\n  \
                 %{t}_i = add i64 %orow_base, %{t}_c64\n  \
                 %{t}_p = getelementptr inbounds half, ptr addrspace(1) %O, i64 %{t}_i\n  \
                 store half %{t}_vh, ptr addrspace(1) %{t}_p, align 2\n  \
                 br label %{nxt}\n"
            );
            prev_lbl = nxt;
        }
    }
    let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
}

fn emit_split_decode_kernel(out: &mut String) {
    let name = FLASH_ATTN_DECODE_F16;
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_m = internal addrspace(3) global [16 x float] undef, align 16\n\
         @{name}.lds_l = internal addrspace(3) global [16 x float] undef, align 16\n\
         @{name}.lds_o = internal addrspace(3) global [2048 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) %Q, ptr addrspace(1) %K, ptr addrspace(1) %V, \
         ptr addrspace(1) %O, i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
         i32 %causal, i32 %q_offset) #1 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %q_pos = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %q_oob = icmp uge i32 %q_pos, %seq_q\n\
         \x20 br i1 %q_oob, label %exit, label %init\n\ninit:\n\
         \x20 %grp = lshr i32 %tid, 4\n\
         \x20 %dlane = and i32 %tid, 15\n\
         \x20 %dbase = shl i32 %dlane, 3\n\
         \x20 %dbase64 = zext i32 %dbase to i64\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %nhkv64 = zext i32 %nh_kv to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %skv64 = zext i32 %seq_kv to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %q_bh0 = mul i64 %bz64, %nhq64\n\
         \x20 %q_bh1 = add i64 %q_bh0, %hq64\n\
         \x20 %q_bh2 = mul i64 %q_bh1, %sq64\n\
         \x20 %q_bh_base = mul i64 %q_bh2, %d64\n\
         \x20 %kv_bh0 = mul i64 %bz64, %nhkv64\n\
         \x20 %kv_bh1 = add i64 %kv_bh0, %hkv64\n\
         \x20 %kv_bh2 = mul i64 %kv_bh1, %skv64\n\
         \x20 %kv_bh_base = mul i64 %kv_bh2, %d64\n\
         \x20 %qp64 = zext i32 %q_pos to i64\n\
         \x20 %qro = mul i64 %qp64, %d64\n\
         \x20 %qr_base = add i64 %q_bh_base, %qro\n",
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %qd{e} = add i32 %dbase, {e}\n  \
             %qdok{e} = icmp ult i32 %qd{e}, %d\n  \
             %qd64_{e} = zext i32 %qd{e} to i64\n  \
             %qi0_{e} = add i64 %qr_base, %qd64_{e}\n  \
             %qi_{e} = select i1 %qdok{e}, i64 %qi0_{e}, i64 %q_bh_base\n  \
             %qp_{e} = getelementptr inbounds half, ptr addrspace(1) %Q, i64 %qi_{e}\n  \
             %ql_{e} = load half, ptr addrspace(1) %qp_{e}, align 2\n  \
             %qhf_{e} = fpext half %ql_{e} to float\n  \
             %qf_{e} = select i1 %qdok{e}, float %qhf_{e}, float 0.0\n"
        );
    }
    out.push_str(
        "  %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
         \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
         \x20 %kv_por = or i64 %k_pi, %v_pi\n\
         \x20 %kv_pm = and i64 %kv_por, 15\n\
         \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
         \x20 %d_is128 = icmp eq i32 %d, 128\n\
         \x20 %vec_cfg = and i1 %kv_pok, %d_is128\n\
         \x20 %is_causal = icmp ne i32 %causal, 0\n\
         \x20 %clim0 = add i32 %q_pos, %q_offset\n\
         \x20 %clim1 = add i32 %clim0, 1\n\
         \x20 %clim = call i32 @llvm.umin.i32(i32 %seq_kv, i32 %clim1)\n\
         \x20 %kv_lim = select i1 %is_causal, i32 %clim, i32 %seq_kv\n\
         \x20 br label %kv_loop\n\nkv_loop:\n\
         \x20 %kv = phi i32 [ %grp, %init ], [ %kvn, %kv_mrg ]\n\
         \x20 %mg = phi float [ 0xC620000000000000, %init ], [ %mg_n, %kv_mrg ]\n\
         \x20 %lg = phi float [ 0.0, %init ], [ %lg_n, %kv_mrg ]\n",
    );
    for e in 0..8u32 {
        let _ = writeln!(out, "  %og{e} = phi float [ 0.0, %init ], [ %og_n{e}, %kv_mrg ]");
    }
    out.push_str(
        "  %kv_cont = icmp ult i32 %kv, %kv_lim\n\
         \x20 br i1 %kv_cont, label %kv_body, label %lds_red\n\nkv_body:\n\
         \x20 %kv64 = zext i32 %kv to i64\n\
         \x20 %kvro = mul i64 %kv64, %d64\n\
         \x20 %kvr_base = add i64 %kv_bh_base, %kvro\n\
         \x20 br i1 %vec_cfg, label %kv_vec, label %kv_scl\n\nkv_vec:\n\
         \x20 %kvi_v = add i64 %kvr_base, %dbase64\n\
         \x20 %kp_v = getelementptr inbounds half, ptr addrspace(1) %K, i64 %kvi_v\n\
         \x20 %vp_v = getelementptr inbounds half, ptr addrspace(1) %V, i64 %kvi_v\n\
         \x20 %kv8 = load <8 x half>, ptr addrspace(1) %kp_v, align 16\n\
         \x20 %vv8 = load <8 x half>, ptr addrspace(1) %vp_v, align 16\n",
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %kve{e} = extractelement <8 x half> %kv8, i32 {e}\n  \
             %kf_v{e} = fpext half %kve{e} to float\n  \
             %vve{e} = extractelement <8 x half> %vv8, i32 {e}\n  \
             %vf_v{e} = fpext half %vve{e} to float\n"
        );
    }
    out.push_str("  br label %kv_dot\n\nkv_scl:\n");
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %ksi0_{e} = add i64 %kvr_base, %qd64_{e}\n  \
             %ksi_{e} = select i1 %qdok{e}, i64 %ksi0_{e}, i64 %kv_bh_base\n  \
             %ksp_{e} = getelementptr inbounds half, ptr addrspace(1) %K, i64 %ksi_{e}\n  \
             %vsp_{e} = getelementptr inbounds half, ptr addrspace(1) %V, i64 %ksi_{e}\n  \
             %ksl_{e} = load half, ptr addrspace(1) %ksp_{e}, align 2\n  \
             %vsl_{e} = load half, ptr addrspace(1) %vsp_{e}, align 2\n  \
             %ksf0_{e} = fpext half %ksl_{e} to float\n  \
             %vsf0_{e} = fpext half %vsl_{e} to float\n  \
             %kf_s{e} = select i1 %qdok{e}, float %ksf0_{e}, float 0.0\n  \
             %vf_s{e} = select i1 %qdok{e}, float %vsf0_{e}, float 0.0\n"
        );
    }
    out.push_str("  br label %kv_dot\n\nkv_dot:\n");
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %kf{e} = phi float [ %kf_v{e}, %kv_vec ], [ %kf_s{e}, %kv_scl ]\n  \
             %vf{e} = phi float [ %vf_v{e}, %kv_vec ], [ %vf_s{e}, %kv_scl ]\n"
        );
    }
    let mut dcur = "0.0".to_owned();
    for e in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dp{e} = call float @llvm.fma.f32(float %qf_{e}, float %kf{e}, float {dcur})"
        );
        dcur = format!("%dp{e}");
    }
    let mut rcur = dcur;
    for (step, mask) in [(8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %dri_{step} = bitcast float {rcur} to i32\n  \
             %dsw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %dri_{step}, i32 {mask})\n  \
             %drf_{step} = bitcast i32 %dsw_{step} to float\n  \
             %drs_{step} = fadd float {rcur}, %drf_{step}\n"
        );
        rcur = format!("%drs_{step}");
    }
    let _ = write!(
        out,
        "  %score = fmul float {rcur}, %scale\n  \
         %mg_n = call float @llvm.maxnum.f32(float %mg, float %score)\n  \
         %mdiff = fsub float %mg, %mg_n\n  \
         %mdiff2 = fmul float %mdiff, 0x3FF7154760000000\n  \
         %alpha = call float @llvm.exp2.f32(float %mdiff2)\n  \
         %sdiff = fsub float %score, %mg_n\n  \
         %sdiff2 = fmul float %sdiff, 0x3FF7154760000000\n  \
         %p = call float @llvm.exp2.f32(float %sdiff2)\n  \
         %lg_n = call float @llvm.fma.f32(float %lg, float %alpha, float %p)\n"
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %os{e} = fmul float %og{e}, %alpha\n  \
             %og_n{e} = call float @llvm.fma.f32(float %p, float %vf{e}, float %os{e})\n"
        );
    }
    out.push_str(
        "  %kvn = add i32 %kv, 16\n  br label %kv_mrg\nkv_mrg:\n  br label %kv_loop\n\nlds_red:\n\
         \x20 %g128 = shl i32 %grp, 7\n\
         \x20 %oi_base = add i32 %g128, %dbase\n",
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %loi{e} = add i32 %oi_base, {e}\n  \
             %lop{e} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_o, i32 %loi{e}\n  \
             store float %og{e}, ptr addrspace(3) %lop{e}, align 4\n"
        );
    }
    let _ = write!(
        out,
        "  %dl_z = icmp eq i32 %dlane, 0\n  \
         br i1 %dl_z, label %ml_wr, label %ml_sync\n\
         ml_wr:\n  %mp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_m, i32 %grp\n  \
         %lp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_l, i32 %grp\n  \
         store float %mg, ptr addrspace(3) %mp, align 4\n  \
         store float %lg, ptr addrspace(3) %lp, align 4\n  \
         br label %ml_sync\n\
         ml_sync:\n"
    );
    out.push_str(barrier);
    let _ = write!(
        out,
        "  %is_g0 = icmp eq i32 %grp, 0\n  \
         br i1 %is_g0, label %comb, label %exit\n\ncomb:\n"
    );
    let mut m_acc = "0xC620000000000000".to_owned();
    for g in 0..16u32 {
        let _ = write!(
            out,
            "  %cmp{g} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_m, i32 {g}\n  \
             %cmv{g} = load float, ptr addrspace(3) %cmp{g}, align 4\n  \
             %clp{g} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_l, i32 {g}\n  \
             %clv{g} = load float, ptr addrspace(3) %clp{g}, align 4\n  \
             %cmm{g} = call float @llvm.maxnum.f32(float {m_acc}, float %cmv{g})\n"
        );
        m_acc = format!("%cmm{g}");
    }
    let mut l_tot = "0.0".to_owned();
    let mut o_tot: [String; 8] = core::array::from_fn(|_| "0.0".to_owned());
    for g in 0..16u32 {
        let g_off = g * 128;
        let _ = write!(
            out,
            "  %lpos{g} = fcmp ogt float %clv{g}, 0.0\n  \
             %wdf{g} = fsub float %cmv{g}, %cmm15\n  \
             %wdf2_{g} = fmul float %wdf{g}, 0x3FF7154760000000\n  \
             %we{g} = call float @llvm.exp2.f32(float %wdf2_{g})\n  \
             %wg{g} = select i1 %lpos{g}, float %we{g}, float 0.0\n  \
             %lt{g} = call float @llvm.fma.f32(float %clv{g}, float %wg{g}, float {l_tot})\n"
        );
        l_tot = format!("%lt{g}");
        for (e, ot) in o_tot.iter_mut().enumerate() {
            let _ = write!(
                out,
                "  %coi{g}_{e} = add i32 %dbase, {}\n  \
                 %cop{g}_{e} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_o, i32 %coi{g}_{e}\n  \
                 %cov{g}_{e} = load float, ptr addrspace(3) %cop{g}_{e}, align 4\n  \
                 %cot{g}_{e} = call float @llvm.fma.f32(float %cov{g}_{e}, float %wg{g}, float {ot})\n",
                g_off + (e as u32)
            );
            *ot = format!("%cot{g}_{e}");
        }
    }
    out.push_str(
        "  %lt_pos = fcmp ogt float %lt15, 0.0\n\
         \x20 %inv_r = fdiv float 1.0, %lt15\n\
         \x20 %inv_l = select i1 %lt_pos, float %inv_r, float 0.0\n",
    );
    let mut prev_lbl = "comb".to_owned();
    for (e, ot) in o_tot.iter().enumerate() {
        if e > 0 {
            let _ = writeln!(out, "{prev_lbl}:");
        }
        let nxt = if e == 7 { "exit".to_owned() } else { format!("cnx{e}") };
        let _ = write!(
            out,
            "  br i1 %qdok{e}, label %cst{e}, label %{nxt}\n\
             cst{e}:\n  %cfv{e} = fmul float {ot}, %inv_l\n  \
             %cfh{e} = fptrunc float %cfv{e} to half\n  \
             %co_p{e} = getelementptr inbounds half, ptr addrspace(1) %O, i64 %qi0_{e}\n  \
             store half %cfh{e}, ptr addrspace(1) %co_p{e}, align 2\n  \
             br label %{nxt}\n"
        );
        prev_lbl = nxt;
    }
    out.push_str("exit:\n  ret void\n}\n\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::validate_llvm_ir;

    #[test]
    fn flash_attn_module_emits_valid_cdna_and_rdna_wmma_llvm_ir() {
        assert!(emit_flash_attn_module_llvm_ir(IsaTarget::Gfx1030).is_none());
        let ir = emit_flash_attn_module_llvm_ir(IsaTarget::Gfx942).expect("gfx942 flash attn");
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_MFMA_F16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_DECODE_F16}(")));
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16"));
        validate_llvm_ir(&ir).expect("flash attn LLVM IR validates");

        let metas = flash_attn_module_kernel_metadata_list();
        assert_eq!(metas.len(), 2);
        assert_eq!(metas[0].kernarg_segment_size, 64);
        assert_eq!(metas[0].group_segment_fixed_size, FLASH_ATTN_MFMA_LDS_BYTES);
        assert_eq!(metas[1].group_segment_fixed_size, FLASH_ATTN_DECODE_LDS_BYTES);

        for target in [IsaTarget::Gfx1100, IsaTarget::Gfx1151, IsaTarget::Gfx1201] {
            let w_ir = emit_flash_attn_module_llvm_ir(target).expect("rdna flash attn");
            assert!(w_ir.contains("@llvm.amdgcn.wmma.f32.16x16x16.f16"));
            assert!(w_ir.contains("+wavefrontsize32,-wavefrontsize64"));
            validate_llvm_ir(&w_ir).expect("rdna flash attn LLVM IR validates");
            let w_metas = flash_attn_module_kernel_metadata_list_for_target(target);
            assert_eq!(w_metas[0].wavefront_size, 32);
            assert_eq!(w_metas[0].group_segment_fixed_size, FLASH_ATTN_WMMA_LDS_BYTES);
        }
    }
}
