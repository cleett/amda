//! FlashAttention-2 backward C-ABI operator entry points (`docs/M13_PLAN.md` §2, Issue #237):
//!
//! - [`amdaWheelFlashAttnBwd`] (`48` arguments — arbitrary strided 4D `BSHD` & `BHSD` PyTorch `SDPA`,
//!   `FP16` & `BF16`, `1 <= head_dim <= 256`, `GQA`, bottom-right `causal`, sliding window, `softcap`)
//! - [`amdaWheelFlashAttnVarlenBwd`] (`45` arguments — ragged packed `cu_seqlens_q` / `cu_seqlens_k`
//!   variable-length training backward with stream-ordered `zero_tensors` support)
//!
//! Hardware `/dev/kfd` dispatches load the on-demand Tier-1 AMDGPU LLVM IR module
//! (`; AMDA_FA2_BWD_MODULE v2`, cached in `~/.cache/amda` with `+0 KiB` `core_builtin.amda-aot`
//! growth), falling back seamlessly to [`FA2_BWD_PTX`] on `MockBackend` or when external `llc` is
//! disabled (`AMDA_DISABLE_EXTERNAL_LLVM=1`).

use crate::wheel_ops::{AMDA_WHEEL_DTYPE_BF16, AMDA_WHEEL_DTYPE_F16};
use crate::{
    blas_try, resolve_cuda_api, resolve_dyn_symbol, resolve_extended_cuda_api, CUcontext,
    CUdeviceptr, CUfunction, CUmodule, CUstream, CublasStatusT, CudaDispatchTable, CudaStreamT,
    CUDA_SUCCESS,
};
use core::ffi::{c_float, c_int, c_longlong, c_void};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const FA2_BWD_TIER1_MODULE_REQ: &str = "; AMDA_FA2_BWD_MODULE v10\0";

#[inline]
fn fa2_launch_grid(is_cdna_mfma64: bool, n_tiles: u32, heads: u32, batch_chunk: u32) -> (u32, u32, u32) {
    if is_cdna_mfma64 {
        (heads, batch_chunk, n_tiles)
    } else {
        (n_tiles, heads, batch_chunk)
    }
}
const MAX_GQA_SPLIT_WS_BYTES: usize = 256 * 1024 * 1024;
const MAX_GRID_Z_U32: u32 = 65_535;
const FA2_BWD_BR: u32 = 8;
const FA2_BWD_BC: u32 = 8;
const FA2_BWD_TILE_D128: u32 = 16;
const FA2_CDNA_MFMA_TILE: u32 = 64;
const FA2_BWD_BLOCK_THREADS: u32 = 256;
const FA2_BWD_INTERNAL_DTYPE_F32: u32 = 2;

#[inline]
fn valid_fa_bwd_dtype(dt: c_int) -> bool {
    matches!(dt, AMDA_WHEEL_DTYPE_F16 | AMDA_WHEEL_DTYPE_BF16)
}

/// Compact multi-warp tiled PTX backward module (`<= 16.5 KiB` LDS, zero atomics, zero backward
/// divergent branches) so it executes deterministically on `MockBackend` AND compiles natively
/// through pure-Rust Tier-0 AMDGPU ISA codegen (`AMDA_DISABLE_EXTERNAL_LLVM=1`) across all ISAs.
const FA2_BWD_PTX: &str = concat!(
    r#"
    .version 7.8
    .target sm_80
    .address_size 64

    // =========================================================================
    // Kernel 1: amda_fa2_bwd_prep (256 threads = 8 rows x 32 d-lanes, 0 B LDS)
    // Computes D[row] = sum_d(float(dO[row, d]) * float(O[row, d])) and zeroes dq_accum.
    // =========================================================================
    .visible .entry amda_fa2_bwd_prep(
        .param .u64 dout_ptr,
        .param .u64 out_ptr,
        .param .u64 d_ptr,
        .param .u64 dq_accum_ptr,
        .param .u64 cu_seqlens_q_ptr,
        .param .u64 do_s0,
        .param .u64 do_s1,
        .param .u64 do_s2,
        .param .u64 o_s0,
        .param .u64 o_s1,
        .param .u64 o_s2,
        .param .u32 batch_offset,
        .param .u32 total_q,
        .param .u32 seqlen_q_const,
        .param .u32 num_heads_q,
        .param .u32 head_dim,
        .param .u32 dtype
    )
    {
        .reg .pred %p<9>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<24>;

        ld.param.u64 %rd1, [dout_ptr];
        ld.param.u64 %rd2, [out_ptr];
        ld.param.u64 %rd3, [d_ptr];
        ld.param.u64 %rd4, [dq_accum_ptr];
        ld.param.u64 %rd5, [cu_seqlens_q_ptr];
        ld.param.u64 %rd6, [do_s0];
        ld.param.u64 %rd7, [do_s1];
        ld.param.u64 %rd8, [do_s2];
        ld.param.u64 %rd9, [o_s0];
        ld.param.u64 %rd10, [o_s1];
        ld.param.u64 %rd11, [o_s2];
        ld.param.u32 %r1, [batch_offset];
        ld.param.u32 %r2, [total_q];
        ld.param.u32 %r3, [seqlen_q_const];
        ld.param.u32 %r4, [num_heads_q];
        ld.param.u32 %r5, [head_dim];
        ld.param.u32 %r6, [dtype];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        setp.ne.u64 %p8, %rd4, 0;
        @%p8 cvta.to.global.u64 %rd4, %rd4;

        mov.u32 %r7, %tid.x;
        shr.u32 %r8, %r7, 5;          // sub (0..7)
        and.b32 %r9, %r7, 31;         // dlane (0..31)
        mov.u32 %r10, %ctaid.x;
        shl.b32 %r10, %r10, 3;
        add.u32 %r10, %r10, %r8;      // sq
        mov.u32 %r11, %ctaid.y;       // hq
        mov.u32 %r12, %ctaid.z;
        add.u32 %r12, %r12, %r1;      // b

        setp.eq.u32 %p1, %r6, 0;      // is_f16
        setp.ne.u64 %p2, %rd5, 0;     // is_varlen
        @!%p2 bra $L_PREP_4D;

        cvta.to.global.u64 %rd12, %rd5;
        mul.wide.u32 %rd13, %r12, 4;
        add.u64 %rd12, %rd12, %rd13;
        ld.global.u32 %r13, [%rd12];
        ld.global.u32 %r14, [%rd12+4];
        sub.u32 %r15, %r14, %r13;
        setp.lt.u32 %p3, %r10, %r15;
        add.u32 %r16, %r13, %r10;
        cvt.u64.u32 %rd14, %r16;      // q_global
        cvt.u64.u32 %rd15, %r11;      // hq
        mul.lo.u64 %rd16, %rd14, %rd7;
        mul.lo.u64 %rd17, %rd15, %rd8;
        add.u64 %rd16, %rd16, %rd17;  // do_rb
        mul.lo.u64 %rd17, %rd14, %rd10;
        mul.lo.u64 %rd18, %rd15, %rd11;
        add.u64 %rd17, %rd17, %rd18;  // o_rb
        mul.wide.u32 %rd18, %r11, %r2;
        add.u64 %rd18, %rd18, %rd14;  // d_idx
        cvt.u64.u32 %rd19, %r4;
        cvt.u64.u32 %rd20, %r5;
        mul.lo.u64 %rd19, %rd14, %rd19;
        add.u64 %rd19, %rd19, %rd15;
        mul.lo.u64 %rd19, %rd19, %rd20; // dqa_rb
        bra $L_PREP_ACC;

    $L_PREP_4D:
        setp.lt.u32 %p3, %r10, %r3;
        cvt.u64.u32 %rd12, %r12;      // b
        cvt.u64.u32 %rd14, %r10;      // sq
        cvt.u64.u32 %rd15, %r11;      // hq
        mul.lo.u64 %rd16, %rd12, %rd6;
        mul.lo.u64 %rd20, %rd14, %rd7;
        add.u64 %rd16, %rd16, %rd20;
        mul.lo.u64 %rd20, %rd15, %rd8;
        add.u64 %rd16, %rd16, %rd20;  // do_rb

        mul.lo.u64 %rd17, %rd12, %rd9;
        mul.lo.u64 %rd20, %rd14, %rd10;
        add.u64 %rd17, %rd17, %rd20;
        mul.lo.u64 %rd20, %rd15, %rd11;
        add.u64 %rd17, %rd17, %rd20;  // o_rb

        mul.lo.u32 %r13, %r12, %r4;
        add.u32 %r13, %r13, %r11;
        mul.wide.u32 %rd18, %r13, %r3;
        add.u64 %rd18, %rd18, %rd14;  // d_idx

        cvt.u64.u32 %rd20, %r3;
        cvt.u64.u32 %rd21, %r4;
        cvt.u64.u32 %rd22, %r5;
        mul.lo.u64 %rd19, %rd12, %rd20;
        add.u64 %rd19, %rd19, %rd14;
        mul.lo.u64 %rd19, %rd19, %rd21;
        add.u64 %rd19, %rd19, %rd15;
        mul.lo.u64 %rd19, %rd19, %rd22; // dqa_rb

    $L_PREP_ACC:
        mov.f32 %f1, 0f00000000;
        mov.u32 %r17, 0;
    $L_PREP_S_LP:
        setp.ge.u32 %p4, %r17, 8;
        @%p4 bra $L_PREP_RED;
        mad.lo.u32 %r18, %r17, 32, %r9;
        setp.lt.u32 %p5, %r18, %r5;
        and.pred %p6, %p3, %p5;
        @!%p6 bra $L_PREP_S_NEXT;

        cvt.u64.u32 %rd20, %r18;
        add.u64 %rd21, %rd16, %rd20;
        shl.b64 %rd21, %rd21, 1;
        add.u64 %rd21, %rd1, %rd21;

        add.u64 %rd22, %rd17, %rd20;
        shl.b64 %rd22, %rd22, 1;
        add.u64 %rd22, %rd2, %rd22;

        @!%p1 bra $L_PREP_BF16;
        ld.global.f16 %h0, [%rd21];
        ld.global.f16 %h1, [%rd22];
        cvt.f32.f16 %f2, %h0;
        cvt.f32.f16 %f3, %h1;
        bra $L_PREP_FMA;
    $L_PREP_BF16:
        ld.global.bf16 %h0, [%rd21];
        ld.global.bf16 %h1, [%rd22];
        cvt.f32.bf16 %f2, %h0;
        cvt.f32.bf16 %f3, %h1;
    $L_PREP_FMA:
        fma.rn.f32 %f1, %f2, %f3, %f1;

        @!%p8 bra $L_PREP_S_NEXT;
        add.u64 %rd23, %rd19, %rd20;
        shl.b64 %rd23, %rd23, 2;
        add.u64 %rd23, %rd4, %rd23;
        st.global.f32 [%rd23], 0f00000000;

    $L_PREP_S_NEXT:
        add.u32 %r17, %r17, 1;
        bra $L_PREP_S_LP;

    $L_PREP_RED:
        mov.b32 %r19, %f1;
        shfl.sync.bfly.b32 %r20, %r19, 16, 31, 0xffffffff;
        mov.b32 %f4, %r20;
        add.f32 %f1, %f1, %f4;
        mov.b32 %r19, %f1;
        shfl.sync.bfly.b32 %r20, %r19, 8, 31, 0xffffffff;
        mov.b32 %f4, %r20;
        add.f32 %f1, %f1, %f4;
        mov.b32 %r19, %f1;
        shfl.sync.bfly.b32 %r20, %r19, 4, 31, 0xffffffff;
        mov.b32 %f4, %r20;
        add.f32 %f1, %f1, %f4;
        mov.b32 %r19, %f1;
        shfl.sync.bfly.b32 %r20, %r19, 2, 31, 0xffffffff;
        mov.b32 %f4, %r20;
        add.f32 %f1, %f1, %f4;
        mov.b32 %r19, %f1;
        shfl.sync.bfly.b32 %r20, %r19, 1, 31, 0xffffffff;
        mov.b32 %f4, %r20;
        add.f32 %f1, %f1, %f4;

        setp.eq.u32 %p5, %r9, 0;
        and.pred %p6, %p3, %p5;
        @!%p6 bra $L_PREP_EXIT;
        shl.b64 %rd20, %rd18, 2;
        add.u64 %rd20, %rd3, %rd20;
        st.global.f32 [%rd20], %f1;

    $L_PREP_EXIT:
        ret;
    }

    // =========================================================================
    // Kernel 2: amda_fa2_bwd_main (256 threads = 8 k_cols x 32 d-lanes, 16,448 B LDS)
    // Accumulates dK and dV in FP32 registers across all GQA query heads (zero atomics,
    // zero backward divergent branches).
    // =========================================================================
    .visible .entry amda_fa2_bwd_main(
        .param .u64 dout_ptr,
        .param .u64 q_ptr,
        .param .u64 k_ptr,
        .param .u64 v_ptr,
        .param .u64 lse_ptr,
        .param .u64 d_ptr,
        .param .u64 dq_accum_ptr,
        .param .u64 dk_ptr,
        .param .u64 dv_ptr,
        .param .u64 cu_seqlens_q_ptr,
        .param .u64 cu_seqlens_k_ptr,
        .param .u64 do_s0,
        .param .u64 do_s1,
        .param .u64 do_s2,
        .param .u64 q_s0,
        .param .u64 q_s1,
        .param .u64 q_s2,
        .param .u64 k_s0,
        .param .u64 k_s1,
        .param .u64 k_s2,
        .param .u64 v_s0,
        .param .u64 v_s1,
        .param .u64 v_s2,
        .param .u64 dk_s0,
        .param .u64 dk_s1,
        .param .u64 dk_s2,
        .param .u64 dv_s0,
        .param .u64 dv_s1,
        .param .u64 dv_s2,
        .param .u32 batch_offset,
        .param .u32 total_q,
        .param .u32 seqlen_q_const,
        .param .u32 seqlen_k_const,
        .param .u32 num_heads_q,
        .param .u32 num_heads_kv,
        .param .u32 head_dim,
        .param .f32 softmax_scale,
        .param .u32 is_causal,
        .param .s32 window_left,
        .param .s32 window_right,
        .param .f32 softcap,
        .param .u32 dtype
    )
    {
        .shared .align 16 .b8 s_bwd_q[8192];
        .shared .align 16 .b8 s_bwd_do[8192];
        .shared .align 16 .b8 s_bwd_lse[32];
        .shared .align 16 .b8 s_bwd_d[32];

        .reg .pred %p<12>;
        .reg .b16 %h<4>;
        .reg .f32 %fk<8>;
        .reg .f32 %fv<8>;
        .reg .f32 %fdk<8>;
        .reg .f32 %fdv<8>;
        .reg .f32 %fq<8>;
        .reg .f32 %fdo<8>;
        .reg .f32 %f<18>;
        .reg .s32 %s<18>;
        .reg .b32 %r<32>;
        .reg .b64 %rd<22>;

        ld.param.u32 %r1, [batch_offset];
        ld.param.u32 %r2, [total_q];
        ld.param.u32 %r3, [seqlen_q_const];
        ld.param.u32 %r4, [seqlen_k_const];
        ld.param.u32 %r5, [num_heads_q];
        ld.param.u32 %r6, [num_heads_kv];
        ld.param.u32 %r7, [head_dim];
        ld.param.u32 %r8, [dtype];

        mov.u32 %r9, %tid.x;
        shr.u32 %r10, %r9, 5;         // sub (0..7)
        and.b32 %r11, %r9, 31;        // dlane (0..31)
        mov.u32 %r12, %ctaid.x;
        shl.b32 %r12, %r12, 3;        // k_tile_start
        add.u32 %r13, %r12, %r10;     // k_col
        mov.u32 %r14, %ctaid.y;       // hkv
        mov.u32 %r15, %ctaid.z;
        add.u32 %r15, %r15, %r1;      // b

        setp.eq.u32 %p1, %r8, 0;      // is_f16

        // Resolve (q_start = %r16, seqlen_q_b = %r17)
        ld.param.u64 %rd1, [cu_seqlens_q_ptr];
        setp.ne.u64 %p2, %rd1, 0;     // is_vq
        mov.u32 %r16, 0;
        mov.u32 %r17, %r3;
        @!%p2 bra $L_BM_Q_OK;
        cvta.to.global.u64 %rd2, %rd1;
        mul.wide.u32 %rd3, %r15, 4;
        add.u64 %rd2, %rd2, %rd3;
        ld.global.u32 %r16, [%rd2];
        ld.global.u32 %r18, [%rd2+4];
        sub.u32 %r17, %r18, %r16;
    $L_BM_Q_OK:

        // Resolve (k_start = %r18, seqlen_k_b = %r19)
        ld.param.u64 %rd1, [cu_seqlens_k_ptr];
        setp.ne.u64 %p3, %rd1, 0;     // is_vk
        mov.u32 %r18, 0;
        mov.u32 %r19, %r4;
        @!%p3 bra $L_BM_K_OK;
        cvta.to.global.u64 %rd2, %rd1;
        mul.wide.u32 %rd3, %r15, 4;
        add.u64 %rd2, %rd2, %rd3;
        ld.global.u32 %r18, [%rd2];
        ld.global.u32 %r20, [%rd2+4];
        sub.u32 %r19, %r20, %r18;
    $L_BM_K_OK:

        setp.ge.u32 %p4, %r12, %r19;
        @%p4 bra $L_BM_EXIT;

        setp.lt.u32 %p4, %r13, %r19;  // k_valid (%p4)

        // Load K and V once into %fk0..7, %fv0..7
        ld.param.u64 %rd1, [k_ptr];
        ld.param.u64 %rd2, [v_ptr];
        ld.param.u64 %rd3, [k_s0];
        ld.param.u64 %rd4, [k_s1];
        ld.param.u64 %rd5, [k_s2];
        ld.param.u64 %rd6, [v_s0];
        ld.param.u64 %rd7, [v_s1];
        ld.param.u64 %rd8, [v_s2];
        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;

        cvt.u64.u32 %rd9, %r14;       // hkv
        @!%p3 bra $L_BM_KV_4D;
        add.u32 %r20, %r18, %r13;
        cvt.u64.u32 %rd10, %r20;      // k_global
        mul.lo.u64 %rd11, %rd10, %rd4;
        mul.lo.u64 %rd12, %rd9, %rd5;
        add.u64 %rd11, %rd11, %rd12;  // k_rb
        mul.lo.u64 %rd12, %rd10, %rd7;
        mul.lo.u64 %rd13, %rd9, %rd8;
        add.u64 %rd12, %rd12, %rd13;  // v_rb
        bra $L_BM_KV_INIT;
    $L_BM_KV_4D:
        cvt.u64.u32 %rd10, %r15;      // b
        cvt.u64.u32 %rd13, %r13;      // k_col
        mul.lo.u64 %rd11, %rd10, %rd3;
        mul.lo.u64 %rd14, %rd13, %rd4;
        add.u64 %rd11, %rd11, %rd14;
        mul.lo.u64 %rd14, %rd9, %rd5;
        add.u64 %rd11, %rd11, %rd14;  // k_rb
        mul.lo.u64 %rd12, %rd10, %rd6;
        mul.lo.u64 %rd14, %rd13, %rd7;
        add.u64 %rd12, %rd12, %rd14;
        mul.lo.u64 %rd14, %rd9, %rd8;
        add.u64 %rd12, %rd12, %rd14;  // v_rb

    $L_BM_KV_INIT:
        mov.f32 %fk0, 0f00000000; mov.f32 %fv0, 0f00000000;
        mov.f32 %fk1, 0f00000000; mov.f32 %fv1, 0f00000000;
        mov.f32 %fk2, 0f00000000; mov.f32 %fv2, 0f00000000;
        mov.f32 %fk3, 0f00000000; mov.f32 %fv3, 0f00000000;
        mov.f32 %fk4, 0f00000000; mov.f32 %fv4, 0f00000000;
        mov.f32 %fk5, 0f00000000; mov.f32 %fv5, 0f00000000;
        mov.f32 %fk6, 0f00000000; mov.f32 %fv6, 0f00000000;
        mov.f32 %fk7, 0f00000000; mov.f32 %fv7, 0f00000000;

        mov.f32 %fdk0, 0f00000000; mov.f32 %fdv0, 0f00000000;
        mov.f32 %fdk1, 0f00000000; mov.f32 %fdv1, 0f00000000;
        mov.f32 %fdk2, 0f00000000; mov.f32 %fdv2, 0f00000000;
        mov.f32 %fdk3, 0f00000000; mov.f32 %fdv3, 0f00000000;
        mov.f32 %fdk4, 0f00000000; mov.f32 %fdv4, 0f00000000;
        mov.f32 %fdk5, 0f00000000; mov.f32 %fdv5, 0f00000000;
        mov.f32 %fdk6, 0f00000000; mov.f32 %fdv6, 0f00000000;
        mov.f32 %fdk7, 0f00000000; mov.f32 %fdv7, 0f00000000;

        mov.u32 %r22, 0;
    $L_BM_LD_KV_LP:
        setp.ge.u32 %p5, %r22, 8;
        @%p5 bra $L_BM_LD_KV_DONE;
        mad.lo.u32 %r20, %r22, 32, %r11;
        setp.lt.u32 %p6, %r20, %r7;
        and.pred %p6, %p4, %p6;
        @!%p6 bra $L_BM_LD_KV_NEXT;
        cvt.u64.u32 %rd13, %r20;
        add.u64 %rd14, %rd11, %rd13;
        shl.b64 %rd14, %rd14, 1;
        add.u64 %rd14, %rd1, %rd14;
        add.u64 %rd15, %rd12, %rd13;
        shl.b64 %rd15, %rd15, 1;
        add.u64 %rd15, %rd2, %rd15;
        @!%p1 bra $L_BM_KV_BF16;
        ld.global.f16 %h0, [%rd14];
        ld.global.f16 %h1, [%rd15];
        cvt.f32.f16 %f1, %h0;
        cvt.f32.f16 %f2, %h1;
        bra $L_BM_PUT_KV;
    $L_BM_KV_BF16:
        ld.global.bf16 %h0, [%rd14];
        ld.global.bf16 %h1, [%rd15];
        cvt.f32.bf16 %f1, %h0;
        cvt.f32.bf16 %f2, %h1;
    $L_BM_PUT_KV:
        setp.eq.u32 %p7, %r22, 0; @%p7 mov.f32 %fk0, %f1; @%p7 mov.f32 %fv0, %f2;
        setp.eq.u32 %p7, %r22, 1; @%p7 mov.f32 %fk1, %f1; @%p7 mov.f32 %fv1, %f2;
        setp.eq.u32 %p7, %r22, 2; @%p7 mov.f32 %fk2, %f1; @%p7 mov.f32 %fv2, %f2;
        setp.eq.u32 %p7, %r22, 3; @%p7 mov.f32 %fk3, %f1; @%p7 mov.f32 %fv3, %f2;
        setp.eq.u32 %p7, %r22, 4; @%p7 mov.f32 %fk4, %f1; @%p7 mov.f32 %fv4, %f2;
        setp.eq.u32 %p7, %r22, 5; @%p7 mov.f32 %fk5, %f1; @%p7 mov.f32 %fv5, %f2;
        setp.eq.u32 %p7, %r22, 6; @%p7 mov.f32 %fk6, %f1; @%p7 mov.f32 %fv6, %f2;
        setp.eq.u32 %p7, %r22, 7; @%p7 mov.f32 %fk7, %f1; @%p7 mov.f32 %fv7, %f2;
    $L_BM_LD_KV_NEXT:
        add.u32 %r22, %r22, 1;
        bra $L_BM_LD_KV_LP;

    $L_BM_LD_KV_DONE:
        setp.eq.u32 %p5, %r17, 0;
        @%p5 bra $L_BM_STORE_DKDV;

        // Compute uniform [q_min = %s5, q_max = %s6]
        ld.param.u32 %r20, [is_causal];
        ld.param.s32 %s1, [window_left];
        ld.param.s32 %s2, [window_right];
        ld.param.f32 %f16, [softmax_scale];
        ld.param.f32 %f17, [softcap];

        setp.ne.u32 %p5, %r20, 0;
        selp.s32 %s3, 0, %s2, %p5;    // eff_wr (%s3)

        mov.b32 %s4, %r19;            // seqlen_k_b
        mov.b32 %s7, %r17;            // seqlen_q_b
        sub.s32 %s8, %s4, %s7;        // delta_sk_sq (%s8)

        mov.b32 %s9, %r12;            // j_min = k_tile_start
        add.u32 %r20, %r12, 8;
        min.u32 %r20, %r20, %r19;
        sub.u32 %r20, %r20, 1;
        mov.b32 %s10, %r20;           // j_max

        mov.s32 %s5, 0;
        setp.ge.s32 %p5, %s3, 0;
        @!%p5 bra $L_BM_QMIN_OK;
        sub.s32 %s11, %s9, %s8;
        sub.s32 %s11, %s11, %s3;
        max.s32 %s5, %s11, 0;
    $L_BM_QMIN_OK:

        sub.s32 %s6, %s7, 1;
        setp.ge.s32 %p5, %s1, 0;
        @!%p5 bra $L_BM_QMAX_OK;
        sub.s32 %s11, %s10, %s8;
        add.s32 %s11, %s11, %s1;
        min.s32 %s6, %s11, %s6;
    $L_BM_QMAX_OK:

        setp.gt.s32 %p5, %s5, %s6;
        @%p5 bra $L_BM_STORE_DKDV;

        sub.s32 %s11, %s4, 1;         // sk_m1 (%s11)
        mov.b32 %s12, %r13;           // k_col as s32 (%s12)

        ld.param.u64 %rd1, [dout_ptr];
        ld.param.u64 %rd2, [q_ptr];
        ld.param.u64 %rd3, [lse_ptr];
        ld.param.u64 %rd4, [d_ptr];
        ld.param.u64 %rd6, [do_s0];
        ld.param.u64 %rd7, [do_s1];
        ld.param.u64 %rd8, [do_s2];
        ld.param.u64 %rd9, [q_s0];
        ld.param.u64 %rd10, [q_s1];
        ld.param.u64 %rd11, [q_s2];
        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;

        div.u32 %r21, %r5, %r6;       // gqa_ratio
        mul.lo.u32 %r23, %r14, %r21;  // hq (dedicated uniform counter)
        add.u32 %r24, %r23, %r21;     // hq_end

    $L_BM_HQ_LOOP:
        setp.ge.u32 %p5, %r23, %r24;
        @%p5 bra $L_BM_STORE_DKDV;

        mov.s32 %s13, %s5;            // q_tile_base = q_min
    $L_BM_QT_LOOP:
        setp.gt.s32 %p5, %s13, %s6;
        @%p5 bra $L_BM_HQ_NEXT;

        // Cooperative load Br = 8 query rows (`q_row = q_tile_base + sub`)
        mov.b32 %s14, %r10;
        add.s32 %s14, %s13, %s14;
        setp.le.s32 %p6, %s14, %s6;
        mov.b32 %r25, %s14;

        cvt.u64.u32 %rd12, %r23;      // hq
        @!%p2 bra $L_BM_QLD_4D;
        add.u32 %r26, %r16, %r25;
        cvt.u64.u32 %rd13, %r26;      // q_global
        mul.lo.u64 %rd14, %rd13, %rd10;
        mul.lo.u64 %rd15, %rd12, %rd11;
        add.u64 %rd14, %rd14, %rd15;  // q_rb
        mul.lo.u64 %rd15, %rd13, %rd7;
        mul.lo.u64 %rd16, %rd12, %rd8;
        add.u64 %rd15, %rd15, %rd16;  // do_rb
        mul.wide.u32 %rd16, %r23, %r2;
        add.u64 %rd16, %rd16, %rd13;  // lse_idx
        bra $L_BM_QLD_DO;

    $L_BM_QLD_4D:
        cvt.u64.u32 %rd13, %r15;      // b
        cvt.u64.u32 %rd18, %r25;      // q_row
        mul.lo.u64 %rd14, %rd13, %rd9;
        mul.lo.u64 %rd19, %rd18, %rd10;
        add.u64 %rd14, %rd14, %rd19;
        mul.lo.u64 %rd19, %rd12, %rd11;
        add.u64 %rd14, %rd14, %rd19;  // q_rb

        mul.lo.u64 %rd15, %rd13, %rd6;
        mul.lo.u64 %rd19, %rd18, %rd7;
        add.u64 %rd15, %rd15, %rd19;
        mul.lo.u64 %rd19, %rd12, %rd8;
        add.u64 %rd15, %rd15, %rd19;  // do_rb

        mul.lo.u32 %r26, %r15, %r5;
        add.u32 %r26, %r26, %r23;
        mul.wide.u32 %rd16, %r26, %r3;
        add.u64 %rd16, %rd16, %rd18;  // lse_idx

    $L_BM_QLD_DO:
        shl.b32 %r26, %r10, 10;
        shl.b32 %r28, %r11, 2;
        add.u32 %r26, %r26, %r28;

        mov.u32 %r27, 0;
    $L_BM_QLD_S_LP:
        setp.ge.u32 %p7, %r27, 8;
        @%p7 bra $L_BM_QLD_LSE;
        mad.lo.u32 %r28, %r27, 32, %r11;
        setp.lt.u32 %p8, %r28, %r7;
        and.pred %p8, %p6, %p8;
        mov.f32 %f1, 0f00000000;
        mov.f32 %f2, 0f00000000;
        @!%p8 bra $L_BM_QLD_ST;
        cvt.u64.u32 %rd19, %r28;
        add.u64 %rd20, %rd14, %rd19;
        shl.b64 %rd20, %rd20, 1;
        add.u64 %rd20, %rd2, %rd20;
        add.u64 %rd21, %rd15, %rd19;
        shl.b64 %rd21, %rd21, 1;
        add.u64 %rd21, %rd1, %rd21;
        @!%p1 bra $L_BM_QLD_BF16;
        ld.global.f16 %h0, [%rd20];
        ld.global.f16 %h1, [%rd21];
        cvt.f32.f16 %f1, %h0;
        cvt.f32.f16 %f2, %h1;
        bra $L_BM_QLD_ST;
    $L_BM_QLD_BF16:
        ld.global.bf16 %h0, [%rd20];
        ld.global.bf16 %h1, [%rd21];
        cvt.f32.bf16 %f1, %h0;
        cvt.f32.bf16 %f2, %h1;
    $L_BM_QLD_ST:
        shl.b32 %r29, %r27, 7;
        add.u32 %r29, %r26, %r29;
        mov.u32 %r30, s_bwd_q;
        add.u32 %r30, %r30, %r29;
        st.shared.f32 [%r30], %f1;
        mov.u32 %r30, s_bwd_do;
        add.u32 %r30, %r30, %r29;
        st.shared.f32 [%r30], %f2;
        add.u32 %r27, %r27, 1;
        bra $L_BM_QLD_S_LP;

    $L_BM_QLD_LSE:
        setp.eq.u32 %p8, %r11, 0;
        @!%p8 bra $L_BM_QLD_SYNC;
        mov.f32 %f1, 0f00000000;
        mov.f32 %f2, 0f00000000;
        @!%p6 bra $L_BM_ST_LSED;
        shl.b64 %rd19, %rd16, 2;
        add.u64 %rd20, %rd3, %rd19;
        ld.global.f32 %f1, [%rd20];
        add.u64 %rd20, %rd4, %rd19;
        ld.global.f32 %f2, [%rd20];
    $L_BM_ST_LSED:
        shl.b32 %r28, %r10, 2;
        mov.u32 %r29, s_bwd_lse;
        add.u32 %r29, %r29, %r28;
        st.shared.f32 [%r29], %f1;
        mov.u32 %r29, s_bwd_d;
        add.u32 %r29, %r29, %r28;
        st.shared.f32 [%r29], %f2;

    $L_BM_QLD_SYNC:
        bar.sync 0;

        mov.u32 %r27, 0;
    $L_BM_R_LP:
        setp.ge.u32 %p7, %r27, 8;
        @%p7 bra $L_BM_R_DONE;

        shl.b32 %r28, %r27, 10;
        shl.b32 %r29, %r11, 2;
        add.u32 %r28, %r28, %r29;
        mov.u32 %r29, s_bwd_q;
        add.u32 %r29, %r29, %r28;
        ld.shared.f32 %fq0, [%r29];
        ld.shared.f32 %fq1, [%r29+128];
        ld.shared.f32 %fq2, [%r29+256];
        ld.shared.f32 %fq3, [%r29+384];
        ld.shared.f32 %fq4, [%r29+512];
        ld.shared.f32 %fq5, [%r29+640];
        ld.shared.f32 %fq6, [%r29+768];
        ld.shared.f32 %fq7, [%r29+896];

        mov.u32 %r29, s_bwd_do;
        add.u32 %r29, %r29, %r28;
        ld.shared.f32 %fdo0, [%r29];
        ld.shared.f32 %fdo1, [%r29+128];
        ld.shared.f32 %fdo2, [%r29+256];
        ld.shared.f32 %fdo3, [%r29+384];
        ld.shared.f32 %fdo4, [%r29+512];
        ld.shared.f32 %fdo5, [%r29+640];
        ld.shared.f32 %fdo6, [%r29+768];
        ld.shared.f32 %fdo7, [%r29+896];

        mul.f32 %f1, %fq0, %fk0;
        fma.rn.f32 %f1, %fq1, %fk1, %f1;
        fma.rn.f32 %f1, %fq2, %fk2, %f1;
        fma.rn.f32 %f1, %fq3, %fk3, %f1;
        fma.rn.f32 %f1, %fq4, %fk4, %f1;
        fma.rn.f32 %f1, %fq5, %fk5, %f1;
        fma.rn.f32 %f1, %fq6, %fk6, %f1;
        fma.rn.f32 %f1, %fq7, %fk7, %f1;

        mul.f32 %f2, %fdo0, %fv0;
        fma.rn.f32 %f2, %fdo1, %fv1, %f2;
        fma.rn.f32 %f2, %fdo2, %fv2, %f2;
        fma.rn.f32 %f2, %fdo3, %fv3, %f2;
        fma.rn.f32 %f2, %fdo4, %fv4, %f2;
        fma.rn.f32 %f2, %fdo5, %fv5, %f2;
        fma.rn.f32 %f2, %fdo6, %fv6, %f2;
        fma.rn.f32 %f2, %fdo7, %fv7, %f2;

        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 16, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;
        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 8, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;
        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 4, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;
        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 2, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;
        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 1, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;

        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 16, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;
        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 8, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;
        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 4, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;
        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 2, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;
        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 1, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;

        mov.b32 %s15, %r27;
        add.s32 %s15, %s13, %s15;
        setp.le.s32 %p8, %s15, %s6;
        and.pred %p8, %p4, %p8;
        add.s32 %s16, %s15, %s8;
        mov.s32 %s17, 0;
        setp.ge.s32 %p9, %s1, 0;
        @!%p9 bra $L_BM_CMIN_OK;
        sub.s32 %s17, %s16, %s1;
        max.s32 %s17, %s17, 0;
    $L_BM_CMIN_OK:
        setp.ge.s32 %p9, %s12, %s17;
        and.pred %p8, %p8, %p9;

        mov.s32 %s17, %s11;
        setp.ge.s32 %p9, %s3, 0;
        @!%p9 bra $L_BM_CMAX_OK;
        add.s32 %s16, %s16, %s3;
        min.s32 %s17, %s16, %s11;
    $L_BM_CMAX_OK:
        setp.le.s32 %p9, %s12, %s17;
        and.pred %p8, %p8, %p9;

        shl.b32 %r28, %r27, 2;
        mov.u32 %r29, s_bwd_lse;
        add.u32 %r29, %r29, %r28;
        ld.shared.f32 %f3, [%r29];
        mov.u32 %r29, s_bwd_d;
        add.u32 %r29, %r29, %r28;
        ld.shared.f32 %f4, [%r29];

        mul.f32 %f5, %f1, %f16;
        mov.f32 %f6, %f16;
        setp.gt.f32 %p9, %f17, 0f00000000;
        @!%p9 bra $L_BM_SCAP_DONE;
        div.rn.f32 %f7, %f5, %f17;
        tanh.approx.f32 %f7, %f7;
        mul.f32 %f5, %f7, %f17;
        mul.f32 %f8, %f7, %f7;
        sub.f32 %f8, 0f3F800000, %f8;
        mul.f32 %f6, %f8, %f16;
    $L_BM_SCAP_DONE:

        // Select finite lse_r (0.0f) before subtraction when !valid_ij so (+inf) never produces NaN
        selp.f32 %f9, %f3, 0f00000000, %p8;
        sub.f32 %f7, %f5, %f9;
        selp.f32 %f7, %f7, 0fC3000000, %p8;
        mul.f32 %f7, %f7, 0f3FB8AA3B;
        ex2.approx.f32 %f7, %f7;
        selp.f32 %f7, %f7, 0f00000000, %p8;

        selp.f32 %f10, %f4, 0f00000000, %p8;
        sub.f32 %f8, %f2, %f10;
        mul.f32 %f8, %f7, %f8;
        mul.f32 %f8, %f8, %f6;
        selp.f32 %f8, %f8, 0f00000000, %p8;

        fma.rn.f32 %fdv0, %f7, %fdo0, %fdv0;
        fma.rn.f32 %fdv1, %f7, %fdo1, %fdv1;
        fma.rn.f32 %fdv2, %f7, %fdo2, %fdv2;
        fma.rn.f32 %fdv3, %f7, %fdo3, %fdv3;
        fma.rn.f32 %fdv4, %f7, %fdo4, %fdv4;
        fma.rn.f32 %fdv5, %f7, %fdo5, %fdv5;
        fma.rn.f32 %fdv6, %f7, %fdo6, %fdv6;
        fma.rn.f32 %fdv7, %f7, %fdo7, %fdv7;

        fma.rn.f32 %fdk0, %f8, %fq0, %fdk0;
        fma.rn.f32 %fdk1, %f8, %fq1, %fdk1;
        fma.rn.f32 %fdk2, %f8, %fq2, %fdk2;
        fma.rn.f32 %fdk3, %f8, %fq3, %fdk3;
        fma.rn.f32 %fdk4, %f8, %fq4, %fdk4;
        fma.rn.f32 %fdk5, %f8, %fq5, %fdk5;
        fma.rn.f32 %fdk6, %f8, %fq6, %fdk6;
        fma.rn.f32 %fdk7, %f8, %fq7, %fdk7;

        add.u32 %r27, %r27, 1;
        bra $L_BM_R_LP;

    $L_BM_R_DONE:
        bar.sync 0;
        add.s32 %s13, %s13, 8;
        bra $L_BM_QT_LOOP;

    $L_BM_HQ_NEXT:
        add.u32 %r23, %r23, 1;
        bra $L_BM_HQ_LOOP;

    $L_BM_STORE_DKDV:
        @!%p4 bra $L_BM_EXIT;

        ld.param.u64 %rd1, [dk_ptr];
        ld.param.u64 %rd2, [dv_ptr];
        ld.param.u64 %rd3, [dk_s0];
        ld.param.u64 %rd4, [dk_s1];
        ld.param.u64 %rd5, [dk_s2];
        ld.param.u64 %rd6, [dv_s0];
        ld.param.u64 %rd7, [dv_s1];
        ld.param.u64 %rd8, [dv_s2];
        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;

        cvt.u64.u32 %rd9, %r14;       // hkv
        @!%p3 bra $L_BM_ST_4D;
        add.u32 %r20, %r18, %r13;
        cvt.u64.u32 %rd10, %r20;      // k_global
        mul.lo.u64 %rd11, %rd10, %rd4;
        mul.lo.u64 %rd12, %rd9, %rd5;
        add.u64 %rd11, %rd11, %rd12;  // dk_rb
        mul.lo.u64 %rd12, %rd10, %rd7;
        mul.lo.u64 %rd13, %rd9, %rd8;
        add.u64 %rd12, %rd12, %rd13;  // dv_rb
        bra $L_BM_ST_LP_INIT;

    $L_BM_ST_4D:
        cvt.u64.u32 %rd10, %r15;      // b
        cvt.u64.u32 %rd13, %r13;      // k_col
        mul.lo.u64 %rd11, %rd10, %rd3;
        mul.lo.u64 %rd14, %rd13, %rd4;
        add.u64 %rd11, %rd11, %rd14;
        mul.lo.u64 %rd14, %rd9, %rd5;
        add.u64 %rd11, %rd11, %rd14;  // dk_rb
        mul.lo.u64 %rd12, %rd10, %rd6;
        mul.lo.u64 %rd14, %rd13, %rd7;
        add.u64 %rd12, %rd12, %rd14;
        mul.lo.u64 %rd14, %rd9, %rd8;
        add.u64 %rd12, %rd12, %rd14;  // dv_rb

    $L_BM_ST_LP_INIT:
        mov.u32 %r22, 0;
    $L_BM_ST_S_LP:
        setp.ge.u32 %p11, %r22, 8;
        @%p11 bra $L_BM_EXIT;
        mad.lo.u32 %r20, %r22, 32, %r11;
        setp.ge.u32 %p6, %r20, %r7;
        @%p6 bra $L_BM_ST_S_NEXT;

        mov.f32 %f1, %fdk0; mov.f32 %f2, %fdv0;
        setp.eq.u32 %p8, %r22, 1; @%p8 mov.f32 %f1, %fdk1; @%p8 mov.f32 %f2, %fdv1;
        setp.eq.u32 %p8, %r22, 2; @%p8 mov.f32 %f1, %fdk2; @%p8 mov.f32 %f2, %fdv2;
        setp.eq.u32 %p8, %r22, 3; @%p8 mov.f32 %f1, %fdk3; @%p8 mov.f32 %f2, %fdv3;
        setp.eq.u32 %p8, %r22, 4; @%p8 mov.f32 %f1, %fdk4; @%p8 mov.f32 %f2, %fdv4;
        setp.eq.u32 %p8, %r22, 5; @%p8 mov.f32 %f1, %fdk5; @%p8 mov.f32 %f2, %fdv5;
        setp.eq.u32 %p8, %r22, 6; @%p8 mov.f32 %f1, %fdk6; @%p8 mov.f32 %f2, %fdv6;
        setp.eq.u32 %p8, %r22, 7; @%p8 mov.f32 %f1, %fdk7; @%p8 mov.f32 %f2, %fdv7;

        cvt.u64.u32 %rd13, %r20;
        add.u64 %rd14, %rd11, %rd13;
        shl.b64 %rd14, %rd14, 1;
        add.u64 %rd14, %rd1, %rd14;
        add.u64 %rd15, %rd12, %rd13;
        shl.b64 %rd15, %rd15, 1;
        add.u64 %rd15, %rd2, %rd15;

        @!%p1 bra $L_BM_ST_BF16;
        cvt.rn.f16.f32 %h0, %f1;
        cvt.rn.f16.f32 %h1, %f2;
        st.global.f16 [%rd14], %h0;
        st.global.f16 [%rd15], %h1;
        bra $L_BM_ST_S_NEXT;
    $L_BM_ST_BF16:
        cvt.rn.bf16.f32 %h0, %f1;
        cvt.rn.bf16.f32 %h1, %f2;
        st.global.bf16 [%rd14], %h0;
        st.global.bf16 [%rd15], %h1;

    $L_BM_ST_S_NEXT:
        add.u32 %r22, %r22, 1;
        bra $L_BM_ST_S_LP;

    $L_BM_EXIT:
        ret;
    }

    // =========================================================================
    // Kernel 2b (PTX Tier-0 / MockBackend zero-atomic dQ pass):
    // amda_fa2_bwd_dq_ptx (256 threads = 8 q_rows x 32 d-lanes, 16,384 B LDS)
    // Accumulates dQ directly in FP32 registers and writes strided dQ with zero atomics
    // and zero backward divergent branches.
    // =========================================================================
    .visible .entry amda_fa2_bwd_dq_ptx(
        .param .u64 dout_ptr,
        .param .u64 q_ptr,
        .param .u64 k_ptr,
        .param .u64 v_ptr,
        .param .u64 lse_ptr,
        .param .u64 d_ptr,
        .param .u64 dq_ptr,
        .param .u64 cu_seqlens_q_ptr,
        .param .u64 cu_seqlens_k_ptr,
        .param .u64 do_s0,
        .param .u64 do_s1,
        .param .u64 do_s2,
        .param .u64 q_s0,
        .param .u64 q_s1,
        .param .u64 q_s2,
        .param .u64 k_s0,
        .param .u64 k_s1,
        .param .u64 k_s2,
        .param .u64 v_s0,
        .param .u64 v_s1,
        .param .u64 v_s2,
        .param .u64 dq_s0,
        .param .u64 dq_s1,
        .param .u64 dq_s2,
        .param .u32 batch_offset,
        .param .u32 total_q,
        .param .u32 seqlen_q_const,
        .param .u32 seqlen_k_const,
        .param .u32 num_heads_q,
        .param .u32 num_heads_kv,
        .param .u32 head_dim,
        .param .f32 softmax_scale,
        .param .u32 is_causal,
        .param .s32 window_left,
        .param .s32 window_right,
        .param .f32 softcap,
        .param .u32 dtype
    )
    {
        .shared .align 16 .b8 s_dq_k[8192];
        .shared .align 16 .b8 s_dq_v[8192];

        .reg .pred %p<12>;
        .reg .b16 %h<4>;
        .reg .f32 %fq<8>;
        .reg .f32 %fdo<8>;
        .reg .f32 %fdq<8>;
        .reg .f32 %fk<8>;
        .reg .f32 %fv<8>;
        .reg .f32 %f<18>;
        .reg .s32 %s<18>;
        .reg .b32 %r<32>;
        .reg .b64 %rd<22>;

        ld.param.u32 %r1, [batch_offset];
        ld.param.u32 %r2, [total_q];
        ld.param.u32 %r3, [seqlen_q_const];
        ld.param.u32 %r4, [seqlen_k_const];
        ld.param.u32 %r5, [num_heads_q];
        ld.param.u32 %r6, [num_heads_kv];
        ld.param.u32 %r7, [head_dim];
        ld.param.u32 %r8, [dtype];

        mov.u32 %r9, %tid.x;
        shr.u32 %r10, %r9, 5;         // sub (0..7)
        and.b32 %r11, %r9, 31;        // dlane (0..31)
        mov.u32 %r12, %ctaid.x;
        shl.b32 %r12, %r12, 3;        // q_tile_start
        add.u32 %r13, %r12, %r10;     // q_row
        mov.u32 %r14, %ctaid.y;       // hq
        mov.u32 %r15, %ctaid.z;
        add.u32 %r15, %r15, %r1;      // b

        setp.eq.u32 %p1, %r8, 0;      // is_f16

        // Resolve (q_start = %r16, seqlen_q_b = %r17)
        ld.param.u64 %rd1, [cu_seqlens_q_ptr];
        setp.ne.u64 %p2, %rd1, 0;     // is_vq
        mov.u32 %r16, 0;
        mov.u32 %r17, %r3;
        @!%p2 bra $L_DQ_Q_OK;
        cvta.to.global.u64 %rd2, %rd1;
        mul.wide.u32 %rd3, %r15, 4;
        add.u64 %rd2, %rd2, %rd3;
        ld.global.u32 %r16, [%rd2];
        ld.global.u32 %r18, [%rd2+4];
        sub.u32 %r17, %r18, %r16;
    $L_DQ_Q_OK:

        setp.ge.u32 %p4, %r12, %r17;
        @%p4 bra $L_DQ_EXIT;
        setp.lt.u32 %p4, %r13, %r17;  // q_valid (%p4)

        // Resolve (k_start = %r18, seqlen_k_b = %r19)
        ld.param.u64 %rd1, [cu_seqlens_k_ptr];
        setp.ne.u64 %p3, %rd1, 0;     // is_vk
        mov.u32 %r18, 0;
        mov.u32 %r19, %r4;
        @!%p3 bra $L_DQ_K_OK;
        cvta.to.global.u64 %rd2, %rd1;
        mul.wide.u32 %rd3, %r15, 4;
        add.u64 %rd2, %rd2, %rd3;
        ld.global.u32 %r18, [%rd2];
        ld.global.u32 %r20, [%rd2+4];
        sub.u32 %r19, %r20, %r18;
    $L_DQ_K_OK:

        // Load Q_i, dO_i, LSE_i (%f14), D_i (%f15) once into registers
        ld.param.u64 %rd1, [dout_ptr];
        ld.param.u64 %rd2, [q_ptr];
        ld.param.u64 %rd3, [lse_ptr];
        ld.param.u64 %rd4, [d_ptr];
        ld.param.u64 %rd5, [do_s0];
        ld.param.u64 %rd6, [do_s1];
        ld.param.u64 %rd7, [do_s2];
        ld.param.u64 %rd8, [q_s0];
        ld.param.u64 %rd9, [q_s1];
        ld.param.u64 %rd10, [q_s2];
        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;

        cvt.u64.u32 %rd11, %r14;      // hq
        @!%p2 bra $L_DQ_QLD_4D;
        add.u32 %r20, %r16, %r13;
        cvt.u64.u32 %rd12, %r20;      // q_global
        mul.lo.u64 %rd13, %rd12, %rd9;
        mul.lo.u64 %rd14, %rd11, %rd10;
        add.u64 %rd13, %rd13, %rd14;  // q_rb
        mul.lo.u64 %rd14, %rd12, %rd6;
        mul.lo.u64 %rd15, %rd11, %rd7;
        add.u64 %rd14, %rd14, %rd15;  // do_rb
        mul.wide.u32 %rd15, %r14, %r2;
        add.u64 %rd15, %rd15, %rd12;  // lse_idx
        bra $L_DQ_QLD_REGS;

    $L_DQ_QLD_4D:
        cvt.u64.u32 %rd12, %r15;      // b
        cvt.u64.u32 %rd16, %r13;      // q_row
        mul.lo.u64 %rd13, %rd12, %rd8;
        mul.lo.u64 %rd17, %rd16, %rd9;
        add.u64 %rd13, %rd13, %rd17;
        mul.lo.u64 %rd17, %rd11, %rd10;
        add.u64 %rd13, %rd13, %rd17;  // q_rb

        mul.lo.u64 %rd14, %rd12, %rd5;
        mul.lo.u64 %rd17, %rd16, %rd6;
        add.u64 %rd14, %rd14, %rd17;
        mul.lo.u64 %rd17, %rd11, %rd7;
        add.u64 %rd14, %rd14, %rd17;  // do_rb

        mul.lo.u32 %r20, %r15, %r5;
        add.u32 %r20, %r20, %r14;
        mul.wide.u32 %rd15, %r20, %r3;
        add.u64 %rd15, %rd15, %rd16;  // lse_idx

    $L_DQ_QLD_REGS:
        mov.f32 %fq0, 0f00000000; mov.f32 %fdo0, 0f00000000;
        mov.f32 %fq1, 0f00000000; mov.f32 %fdo1, 0f00000000;
        mov.f32 %fq2, 0f00000000; mov.f32 %fdo2, 0f00000000;
        mov.f32 %fq3, 0f00000000; mov.f32 %fdo3, 0f00000000;
        mov.f32 %fq4, 0f00000000; mov.f32 %fdo4, 0f00000000;
        mov.f32 %fq5, 0f00000000; mov.f32 %fdo5, 0f00000000;
        mov.f32 %fq6, 0f00000000; mov.f32 %fdo6, 0f00000000;
        mov.f32 %fq7, 0f00000000; mov.f32 %fdo7, 0f00000000;

        mov.f32 %fdq0, 0f00000000; mov.f32 %fdq1, 0f00000000;
        mov.f32 %fdq2, 0f00000000; mov.f32 %fdq3, 0f00000000;
        mov.f32 %fdq4, 0f00000000; mov.f32 %fdq5, 0f00000000;
        mov.f32 %fdq6, 0f00000000; mov.f32 %fdq7, 0f00000000;

        mov.f32 %f14, 0f00000000;
        mov.f32 %f15, 0f00000000;
        @!%p4 bra $L_DQ_SKIP_LSED;
        shl.b64 %rd16, %rd15, 2;
        add.u64 %rd17, %rd3, %rd16;
        ld.global.f32 %f14, [%rd17];
        add.u64 %rd17, %rd4, %rd16;
        ld.global.f32 %f15, [%rd17];
    $L_DQ_SKIP_LSED:

        mov.u32 %r22, 0;
    $L_DQ_LD_Q_LP:
        setp.ge.u32 %p5, %r22, 8;
        @%p5 bra $L_DQ_LD_Q_DONE;
        mad.lo.u32 %r20, %r22, 32, %r11;
        setp.lt.u32 %p6, %r20, %r7;
        and.pred %p6, %p4, %p6;
        @!%p6 bra $L_DQ_LD_Q_NEXT;
        cvt.u64.u32 %rd16, %r20;
        add.u64 %rd17, %rd13, %rd16;
        shl.b64 %rd17, %rd17, 1;
        add.u64 %rd17, %rd2, %rd17;
        add.u64 %rd18, %rd14, %rd16;
        shl.b64 %rd18, %rd18, 1;
        add.u64 %rd18, %rd1, %rd18;
        @!%p1 bra $L_DQ_Q_BF16;
        ld.global.f16 %h0, [%rd17];
        ld.global.f16 %h1, [%rd18];
        cvt.f32.f16 %f1, %h0;
        cvt.f32.f16 %f2, %h1;
        bra $L_DQ_PUT_Q;
    $L_DQ_Q_BF16:
        ld.global.bf16 %h0, [%rd17];
        ld.global.bf16 %h1, [%rd18];
        cvt.f32.bf16 %f1, %h0;
        cvt.f32.bf16 %f2, %h1;
    $L_DQ_PUT_Q:
        setp.eq.u32 %p7, %r22, 0; @%p7 mov.f32 %fq0, %f1; @%p7 mov.f32 %fdo0, %f2;
        setp.eq.u32 %p7, %r22, 1; @%p7 mov.f32 %fq1, %f1; @%p7 mov.f32 %fdo1, %f2;
        setp.eq.u32 %p7, %r22, 2; @%p7 mov.f32 %fq2, %f1; @%p7 mov.f32 %fdo2, %f2;
        setp.eq.u32 %p7, %r22, 3; @%p7 mov.f32 %fq3, %f1; @%p7 mov.f32 %fdo3, %f2;
        setp.eq.u32 %p7, %r22, 4; @%p7 mov.f32 %fq4, %f1; @%p7 mov.f32 %fdo4, %f2;
        setp.eq.u32 %p7, %r22, 5; @%p7 mov.f32 %fq5, %f1; @%p7 mov.f32 %fdo5, %f2;
        setp.eq.u32 %p7, %r22, 6; @%p7 mov.f32 %fq6, %f1; @%p7 mov.f32 %fdo6, %f2;
        setp.eq.u32 %p7, %r22, 7; @%p7 mov.f32 %fq7, %f1; @%p7 mov.f32 %fdo7, %f2;
    $L_DQ_LD_Q_NEXT:
        add.u32 %r22, %r22, 1;
        bra $L_DQ_LD_Q_LP;

    $L_DQ_LD_Q_DONE:
        setp.eq.u32 %p5, %r19, 0;
        @%p5 bra $L_DQ_STORE;

        // Compute uniform KV column range [k_min = %s5, k_max = %s6] for query tile [i_min, i_max]
        ld.param.u32 %r20, [is_causal];
        ld.param.s32 %s1, [window_left];
        ld.param.s32 %s2, [window_right];
        ld.param.f32 %f16, [softmax_scale];
        ld.param.f32 %f17, [softcap];

        setp.ne.u32 %p5, %r20, 0;
        selp.s32 %s3, 0, %s2, %p5;    // eff_wr (%s3)

        mov.b32 %s4, %r19;            // seqlen_k_b
        mov.b32 %s7, %r17;            // seqlen_q_b
        sub.s32 %s8, %s4, %s7;        // delta_sk_sq (%s8)

        mov.b32 %s9, %r12;            // i_min = q_tile_start
        add.u32 %r20, %r12, 8;
        min.u32 %r20, %r20, %r17;
        sub.u32 %r20, %r20, 1;
        mov.b32 %s10, %r20;           // i_max

        mov.s32 %s5, 0;
        setp.ge.s32 %p5, %s1, 0;
        @!%p5 bra $L_DQ_KMIN_OK;
        add.s32 %s11, %s9, %s8;
        sub.s32 %s11, %s11, %s1;
        max.s32 %s5, %s11, 0;
    $L_DQ_KMIN_OK:

        sub.s32 %s6, %s4, 1;
        setp.ge.s32 %p5, %s3, 0;
        @!%p5 bra $L_DQ_KMAX_OK;
        add.s32 %s11, %s10, %s8;
        add.s32 %s11, %s11, %s3;
        min.s32 %s6, %s11, %s6;
    $L_DQ_KMAX_OK:

        setp.gt.s32 %p5, %s5, %s6;
        @%p5 bra $L_DQ_STORE;

        // Per-thread row's [c_min = %s9, c_max = %s10]
        mov.b32 %s11, %r13;
        add.s32 %s11, %s11, %s8;      // center_i
        mov.s32 %s9, 0;
        setp.ge.s32 %p5, %s1, 0;
        @!%p5 bra $L_DQ_RCMIN_OK;
        sub.s32 %s9, %s11, %s1;
        max.s32 %s9, %s9, 0;
    $L_DQ_RCMIN_OK:
        sub.s32 %s10, %s4, 1;
        setp.ge.s32 %p5, %s3, 0;
        @!%p5 bra $L_DQ_RCMAX_OK;
        add.s32 %s12, %s11, %s3;
        min.s32 %s10, %s12, %s10;
    $L_DQ_RCMAX_OK:

        div.u32 %r20, %r5, %r6;
        div.u32 %r21, %r14, %r20;     // hkv (%r21)

        ld.param.u64 %rd1, [k_ptr];
        ld.param.u64 %rd2, [v_ptr];
        ld.param.u64 %rd5, [k_s0];
        ld.param.u64 %rd6, [k_s1];
        ld.param.u64 %rd7, [k_s2];
        ld.param.u64 %rd8, [v_s0];
        ld.param.u64 %rd9, [v_s1];
        ld.param.u64 %rd10, [v_s2];
        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvt.u64.u32 %rd11, %r21;      // hkv u64

        mov.s32 %s13, %s5;            // k_tile_base = k_min
    $L_DQ_KT_LOOP:
        setp.gt.s32 %p5, %s13, %s6;
        @%p5 bra $L_DQ_STORE;

        // Cooperative load Bc = 8 K & V rows (`k_col = k_tile_base + sub`)
        mov.b32 %s14, %r10;
        add.s32 %s14, %s13, %s14;
        setp.le.s32 %p6, %s14, %s6;
        mov.b32 %r25, %s14;

        @!%p3 bra $L_DQ_KVLD_4D;
        add.u32 %r26, %r18, %r25;
        cvt.u64.u32 %rd12, %r26;
        mul.lo.u64 %rd13, %rd12, %rd6;
        mul.lo.u64 %rd14, %rd11, %rd7;
        add.u64 %rd13, %rd13, %rd14;  // k_rb
        mul.lo.u64 %rd14, %rd12, %rd9;
        mul.lo.u64 %rd15, %rd11, %rd10;
        add.u64 %rd14, %rd14, %rd15;  // v_rb
        bra $L_DQ_KVLD_DO;

    $L_DQ_KVLD_4D:
        cvt.u64.u32 %rd12, %r15;      // b
        cvt.u64.u32 %rd15, %r25;      // k_col
        mul.lo.u64 %rd13, %rd12, %rd5;
        mul.lo.u64 %rd16, %rd15, %rd6;
        add.u64 %rd13, %rd13, %rd16;
        mul.lo.u64 %rd16, %rd11, %rd7;
        add.u64 %rd13, %rd13, %rd16;  // k_rb

        mul.lo.u64 %rd14, %rd12, %rd8;
        mul.lo.u64 %rd16, %rd15, %rd9;
        add.u64 %rd14, %rd14, %rd16;
        mul.lo.u64 %rd16, %rd11, %rd10;
        add.u64 %rd14, %rd14, %rd16;  // v_rb

    $L_DQ_KVLD_DO:
        shl.b32 %r26, %r10, 10;
        shl.b32 %r28, %r11, 2;
        add.u32 %r26, %r26, %r28;

        mov.u32 %r27, 0;
    $L_DQ_KVLD_S_LP:
        setp.ge.u32 %p7, %r27, 8;
        @%p7 bra $L_DQ_KVLD_SYNC;
        mad.lo.u32 %r28, %r27, 32, %r11;
        setp.lt.u32 %p8, %r28, %r7;
        and.pred %p8, %p6, %p8;
        mov.f32 %f1, 0f00000000;
        mov.f32 %f2, 0f00000000;
        @!%p8 bra $L_DQ_KVLD_ST;
        cvt.u64.u32 %rd16, %r28;
        add.u64 %rd17, %rd13, %rd16;
        shl.b64 %rd17, %rd17, 1;
        add.u64 %rd17, %rd1, %rd17;
        add.u64 %rd18, %rd14, %rd16;
        shl.b64 %rd18, %rd18, 1;
        add.u64 %rd18, %rd2, %rd18;
        @!%p1 bra $L_DQ_KV_BF16;
        ld.global.f16 %h0, [%rd17];
        ld.global.f16 %h1, [%rd18];
        cvt.f32.f16 %f1, %h0;
        cvt.f32.f16 %f2, %h1;
        bra $L_DQ_KVLD_ST;
    $L_DQ_KV_BF16:
        ld.global.bf16 %h0, [%rd17];
        ld.global.bf16 %h1, [%rd18];
        cvt.f32.bf16 %f1, %h0;
        cvt.f32.bf16 %f2, %h1;
    $L_DQ_KVLD_ST:
        shl.b32 %r29, %r27, 7;
        add.u32 %r29, %r26, %r29;
        mov.u32 %r30, s_dq_k;
        add.u32 %r30, %r30, %r29;
        st.shared.f32 [%r30], %f1;
        mov.u32 %r30, s_dq_v;
        add.u32 %r30, %r30, %r29;
        st.shared.f32 [%r30], %f2;
        add.u32 %r27, %r27, 1;
        bra $L_DQ_KVLD_S_LP;

    $L_DQ_KVLD_SYNC:
        bar.sync 0;

        mov.u32 %r27, 0;
    $L_DQ_C_LP:
        setp.ge.u32 %p7, %r27, 8;
        @%p7 bra $L_DQ_C_DONE;

        shl.b32 %r28, %r27, 10;
        shl.b32 %r29, %r11, 2;
        add.u32 %r28, %r28, %r29;
        mov.u32 %r29, s_dq_k;
        add.u32 %r29, %r29, %r28;
        ld.shared.f32 %fk0, [%r29];
        ld.shared.f32 %fk1, [%r29+128];
        ld.shared.f32 %fk2, [%r29+256];
        ld.shared.f32 %fk3, [%r29+384];
        ld.shared.f32 %fk4, [%r29+512];
        ld.shared.f32 %fk5, [%r29+640];
        ld.shared.f32 %fk6, [%r29+768];
        ld.shared.f32 %fk7, [%r29+896];

        mov.u32 %r29, s_dq_v;
        add.u32 %r29, %r29, %r28;
        ld.shared.f32 %fv0, [%r29];
        ld.shared.f32 %fv1, [%r29+128];
        ld.shared.f32 %fv2, [%r29+256];
        ld.shared.f32 %fv3, [%r29+384];
        ld.shared.f32 %fv4, [%r29+512];
        ld.shared.f32 %fv5, [%r29+640];
        ld.shared.f32 %fv6, [%r29+768];
        ld.shared.f32 %fv7, [%r29+896];

        mul.f32 %f1, %fq0, %fk0;
        fma.rn.f32 %f1, %fq1, %fk1, %f1;
        fma.rn.f32 %f1, %fq2, %fk2, %f1;
        fma.rn.f32 %f1, %fq3, %fk3, %f1;
        fma.rn.f32 %f1, %fq4, %fk4, %f1;
        fma.rn.f32 %f1, %fq5, %fk5, %f1;
        fma.rn.f32 %f1, %fq6, %fk6, %f1;
        fma.rn.f32 %f1, %fq7, %fk7, %f1;

        mul.f32 %f2, %fdo0, %fv0;
        fma.rn.f32 %f2, %fdo1, %fv1, %f2;
        fma.rn.f32 %f2, %fdo2, %fv2, %f2;
        fma.rn.f32 %f2, %fdo3, %fv3, %f2;
        fma.rn.f32 %f2, %fdo4, %fv4, %f2;
        fma.rn.f32 %f2, %fdo5, %fv5, %f2;
        fma.rn.f32 %f2, %fdo6, %fv6, %f2;
        fma.rn.f32 %f2, %fdo7, %fv7, %f2;

        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 16, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;
        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 8, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;
        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 4, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;
        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 2, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;
        mov.b32 %r28, %f1;
        shfl.sync.bfly.b32 %r29, %r28, 1, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f1, %f1, %f3;

        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 16, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;
        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 8, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;
        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 4, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;
        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 2, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;
        mov.b32 %r28, %f2;
        shfl.sync.bfly.b32 %r29, %r28, 1, 31, 0xffffffff;
        mov.b32 %f3, %r29; add.f32 %f2, %f2, %f3;

        mov.b32 %s15, %r27;
        add.s32 %s15, %s13, %s15;     // j_col
        setp.le.s32 %p8, %s15, %s6;
        and.pred %p8, %p4, %p8;
        setp.ge.s32 %p9, %s15, %s9;
        and.pred %p8, %p8, %p9;
        setp.le.s32 %p9, %s15, %s10;
        and.pred %p8, %p8, %p9;       // valid_ij (%p8)

        mul.f32 %f5, %f1, %f16;
        mov.f32 %f6, %f16;
        setp.gt.f32 %p9, %f17, 0f00000000;
        @!%p9 bra $L_DQ_SCAP_DONE;
        div.rn.f32 %f7, %f5, %f17;
        tanh.approx.f32 %f7, %f7;
        mul.f32 %f5, %f7, %f17;
        mul.f32 %f8, %f7, %f7;
        sub.f32 %f8, 0f3F800000, %f8;
        mul.f32 %f6, %f8, %f16;
    $L_DQ_SCAP_DONE:

        selp.f32 %f9, %f14, 0f00000000, %p8;
        sub.f32 %f7, %f5, %f9;
        selp.f32 %f7, %f7, 0fC3000000, %p8;
        mul.f32 %f7, %f7, 0f3FB8AA3B;
        ex2.approx.f32 %f7, %f7;
        selp.f32 %f7, %f7, 0f00000000, %p8;

        selp.f32 %f10, %f15, 0f00000000, %p8;
        sub.f32 %f8, %f2, %f10;
        mul.f32 %f8, %f7, %f8;
        mul.f32 %f8, %f8, %f6;
        selp.f32 %f8, %f8, 0f00000000, %p8;

        fma.rn.f32 %fdq0, %f8, %fk0, %fdq0;
        fma.rn.f32 %fdq1, %f8, %fk1, %fdq1;
        fma.rn.f32 %fdq2, %f8, %fk2, %fdq2;
        fma.rn.f32 %fdq3, %f8, %fk3, %fdq3;
        fma.rn.f32 %fdq4, %f8, %fk4, %fdq4;
        fma.rn.f32 %fdq5, %f8, %fk5, %fdq5;
        fma.rn.f32 %fdq6, %f8, %fk6, %fdq6;
        fma.rn.f32 %fdq7, %f8, %fk7, %fdq7;

        add.u32 %r27, %r27, 1;
        bra $L_DQ_C_LP;

    $L_DQ_C_DONE:
        bar.sync 0;
        add.s32 %s13, %s13, 8;
        bra $L_DQ_KT_LOOP;

    $L_DQ_STORE:
        @!%p4 bra $L_DQ_EXIT;

        ld.param.u64 %rd1, [dq_ptr];
        ld.param.u64 %rd3, [dq_s0];
        ld.param.u64 %rd4, [dq_s1];
        ld.param.u64 %rd5, [dq_s2];
        cvta.to.global.u64 %rd1, %rd1;

        cvt.u64.u32 %rd9, %r14;       // hq
        @!%p2 bra $L_DQ_ST_4D;
        add.u32 %r20, %r16, %r13;
        cvt.u64.u32 %rd10, %r20;      // q_global
        mul.lo.u64 %rd11, %rd10, %rd4;
        mul.lo.u64 %rd12, %rd9, %rd5;
        add.u64 %rd11, %rd11, %rd12;  // dq_rb
        bra $L_DQ_ST_LP_INIT;

    $L_DQ_ST_4D:
        cvt.u64.u32 %rd10, %r15;      // b
        cvt.u64.u32 %rd13, %r13;      // q_row
        mul.lo.u64 %rd11, %rd10, %rd3;
        mul.lo.u64 %rd14, %rd13, %rd4;
        add.u64 %rd11, %rd11, %rd14;
        mul.lo.u64 %rd14, %rd9, %rd5;
        add.u64 %rd11, %rd11, %rd14;  // dq_rb

    $L_DQ_ST_LP_INIT:
        mov.u32 %r22, 0;
    $L_DQ_ST_S_LP:
        setp.ge.u32 %p11, %r22, 8;
        @%p11 bra $L_DQ_EXIT;
        mad.lo.u32 %r20, %r22, 32, %r11;
        setp.ge.u32 %p6, %r20, %r7;
        @%p6 bra $L_DQ_ST_S_NEXT;

        mov.f32 %f1, %fdq0;
        setp.eq.u32 %p8, %r22, 1; @%p8 mov.f32 %f1, %fdq1;
        setp.eq.u32 %p8, %r22, 2; @%p8 mov.f32 %f1, %fdq2;
        setp.eq.u32 %p8, %r22, 3; @%p8 mov.f32 %f1, %fdq3;
        setp.eq.u32 %p8, %r22, 4; @%p8 mov.f32 %f1, %fdq4;
        setp.eq.u32 %p8, %r22, 5; @%p8 mov.f32 %f1, %fdq5;
        setp.eq.u32 %p8, %r22, 6; @%p8 mov.f32 %f1, %fdq6;
        setp.eq.u32 %p8, %r22, 7; @%p8 mov.f32 %f1, %fdq7;

        cvt.u64.u32 %rd13, %r20;
        add.u64 %rd14, %rd11, %rd13;
        shl.b64 %rd14, %rd14, 1;
        add.u64 %rd14, %rd1, %rd14;

        @!%p1 bra $L_DQ_ST_BF16;
        cvt.rn.f16.f32 %h0, %f1;
        st.global.f16 [%rd14], %h0;
        bra $L_DQ_ST_S_NEXT;
    $L_DQ_ST_BF16:
        cvt.rn.bf16.f32 %h0, %f1;
        st.global.bf16 [%rd14], %h0;

    $L_DQ_ST_S_NEXT:
        add.u32 %r22, %r22, 1;
        bra $L_DQ_ST_S_LP;

    $L_DQ_EXIT:
        ret;
    }

    // =========================================================================
    // Kernel 3: amda_fa2_bwd_post (256 threads = 8 rows x 32 d-lanes, 0 B LDS)
    // Converts dq_accum (f32, or null = 0.0f) into strided dQ (f16 / bf16 / f32).
    // =========================================================================
    .visible .entry amda_fa2_bwd_post(
        .param .u64 dq_ptr,
        .param .u64 dq_accum_ptr,
        .param .u64 cu_seqlens_q_ptr,
        .param .u64 dq_s0,
        .param .u64 dq_s1,
        .param .u64 dq_s2,
        .param .u32 batch_offset,
        .param .u32 seqlen_q_const,
        .param .u32 num_heads_q,
        .param .u32 head_dim,
        .param .u32 dtype
    )
    {
        .reg .pred %p<9>;
        .reg .b16 %h<2>;
        .reg .f32 %f<4>;
        .reg .b32 %r<18>;
        .reg .b64 %rd<18>;

        ld.param.u64 %rd1, [dq_ptr];
        ld.param.u64 %rd2, [dq_accum_ptr];
        ld.param.u64 %rd3, [cu_seqlens_q_ptr];
        ld.param.u64 %rd4, [dq_s0];
        ld.param.u64 %rd5, [dq_s1];
        ld.param.u64 %rd6, [dq_s2];
        ld.param.u32 %r1, [batch_offset];
        ld.param.u32 %r2, [seqlen_q_const];
        ld.param.u32 %r3, [num_heads_q];
        ld.param.u32 %r4, [head_dim];
        ld.param.u32 %r5, [dtype];

        cvta.to.global.u64 %rd1, %rd1;
        setp.ne.u64 %p1, %rd2, 0;
        @%p1 cvta.to.global.u64 %rd2, %rd2;

        mov.u32 %r6, %tid.x;
        shr.u32 %r7, %r6, 5;          // sub (0..7)
        and.b32 %r8, %r6, 31;         // dlane (0..31)
        mov.u32 %r9, %ctaid.x;
        shl.b32 %r9, %r9, 3;
        add.u32 %r9, %r9, %r7;        // sq
        mov.u32 %r10, %ctaid.y;       // hq
        mov.u32 %r11, %ctaid.z;
        add.u32 %r11, %r11, %r1;      // b

        setp.eq.u32 %p2, %r5, 0;      // is_f16
        setp.eq.u32 %p3, %r5, 2;      // is_f32
        setp.ne.u64 %p4, %rd3, 0;     // is_varlen
        @!%p4 bra $L_POST_4D;

        cvta.to.global.u64 %rd7, %rd3;
        mul.wide.u32 %rd8, %r11, 4;
        add.u64 %rd7, %rd7, %rd8;
        ld.global.u32 %r12, [%rd7];
        ld.global.u32 %r13, [%rd7+4];
        sub.u32 %r14, %r13, %r12;
        setp.lt.u32 %p5, %r9, %r14;
        add.u32 %r15, %r12, %r9;
        cvt.u64.u32 %rd9, %r15;       // q_global
        cvt.u64.u32 %rd10, %r10;      // hq
        mul.lo.u64 %rd11, %rd9, %rd5;
        mul.lo.u64 %rd12, %rd10, %rd6;
        add.u64 %rd11, %rd11, %rd12;  // dq_rb
        cvt.u64.u32 %rd13, %r3;
        cvt.u64.u32 %rd14, %r4;
        mul.lo.u64 %rd12, %rd9, %rd13;
        add.u64 %rd12, %rd12, %rd10;
        mul.lo.u64 %rd12, %rd12, %rd14; // dqa_rb
        bra $L_POST_CVT;

    $L_POST_4D:
        setp.lt.u32 %p5, %r9, %r2;
        cvt.u64.u32 %rd7, %r11;       // b
        cvt.u64.u32 %rd9, %r9;        // sq
        cvt.u64.u32 %rd10, %r10;      // hq
        mul.lo.u64 %rd11, %rd7, %rd4;
        mul.lo.u64 %rd13, %rd9, %rd5;
        add.u64 %rd11, %rd11, %rd13;
        mul.lo.u64 %rd13, %rd10, %rd6;
        add.u64 %rd11, %rd11, %rd13;  // dq_rb

        cvt.u64.u32 %rd13, %r2;
        cvt.u64.u32 %rd14, %r3;
        cvt.u64.u32 %rd15, %r4;
        mul.lo.u64 %rd12, %rd7, %rd13;
        add.u64 %rd12, %rd12, %rd9;
        mul.lo.u64 %rd12, %rd12, %rd14;
        add.u64 %rd12, %rd12, %rd10;
        mul.lo.u64 %rd12, %rd12, %rd15; // dqa_rb

    $L_POST_CVT:
        mov.u32 %r16, 0;
    $L_POST_S_LP:
        setp.ge.u32 %p6, %r16, 8;
        @%p6 bra $L_POST_EXIT;
        mad.lo.u32 %r17, %r16, 32, %r8;
        setp.lt.u32 %p7, %r17, %r4;
        and.pred %p7, %p5, %p7;
        @!%p7 bra $L_POST_S_NEXT;

        cvt.u64.u32 %rd13, %r17;
        mov.f32 %f1, 0f00000000;
        @!%p1 bra $L_POST_ST;
        add.u64 %rd14, %rd12, %rd13;
        shl.b64 %rd14, %rd14, 2;
        add.u64 %rd14, %rd2, %rd14;
        ld.global.f32 %f1, [%rd14];

    $L_POST_ST:
        add.u64 %rd15, %rd11, %rd13;
        @%p3 bra $L_POST_ST_F32;
        shl.b64 %rd15, %rd15, 1;
        add.u64 %rd15, %rd1, %rd15;
        @!%p2 bra $L_POST_ST_BF16;
        cvt.rn.f16.f32 %h0, %f1;
        st.global.f16 [%rd15], %h0;
        bra $L_POST_S_NEXT;
    $L_POST_ST_BF16:
        cvt.rn.bf16.f32 %h0, %f1;
        st.global.bf16 [%rd15], %h0;
        bra $L_POST_S_NEXT;
    $L_POST_ST_F32:
        shl.b64 %rd15, %rd15, 2;
        add.u64 %rd15, %rd1, %rd15;
        st.global.f32 [%rd15], %f1;

    $L_POST_S_NEXT:
        add.u32 %r16, %r16, 1;
        bra $L_POST_S_LP;

    $L_POST_EXIT:
        ret;
    }
"#,
    "\0"
);

#[cfg(test)]
pub(crate) fn fa2_bwd_ptx_source() -> &'static str {
    FA2_BWD_PTX.trim_end_matches('\0')
}

#[derive(Clone, Copy)]
struct Fa2BwdModule {
    _module: usize,
    is_cdna_mfma64: bool,
    fn_prep: usize,
    fn_dkv_d128: usize,
    fn_main: usize,
    fn_dq_d128: usize,
    fn_dq: usize,
    fn_post: usize,
    fn_fwd_d128: usize,
    fn_fwd_d256: usize,
    fn_gqa_reduce: usize,
    fn_dkv_d128_bf16: usize,
    fn_main_bf16: usize,
    fn_dq_d128_bf16: usize,
    fn_dq_bf16: usize,
    fn_fwd_d128_bf16: usize,
    fn_fwd_d256_bf16: usize,
}

impl Fa2BwdModule {
    #[inline]
    fn select_fwd(&self, head_dim: u32, dtype: u32) -> (usize, u32) {
        let is_bf16 = dtype == AMDA_WHEEL_DTYPE_BF16 as u32;
        let tile_d128 = if self.is_cdna_mfma64 {
            FA2_CDNA_MFMA_TILE
        } else {
            FA2_BWD_TILE_D128
        };
        let tile_d256 = if self.is_cdna_mfma64 {
            FA2_CDNA_MFMA_TILE
        } else {
            FA2_BWD_BR
        };
        if head_dim <= 128 && self.fn_fwd_d128 != 0 {
            let f = if is_bf16 && self.fn_fwd_d128_bf16 != 0 {
                self.fn_fwd_d128_bf16
            } else {
                self.fn_fwd_d128
            };
            (f, tile_d128)
        } else {
            let f = if is_bf16 && self.fn_fwd_d256_bf16 != 0 {
                self.fn_fwd_d256_bf16
            } else {
                self.fn_fwd_d256
            };
            (f, tile_d256)
        }
    }

    #[inline]
    fn select_dkv(&self, head_dim: u32, dtype: u32) -> (usize, u32) {
        let is_bf16 = dtype == AMDA_WHEEL_DTYPE_BF16 as u32;
        let tile_d128 = if self.is_cdna_mfma64 {
            FA2_CDNA_MFMA_TILE
        } else {
            FA2_BWD_TILE_D128
        };
        let tile_d256 = if self.is_cdna_mfma64 {
            FA2_CDNA_MFMA_TILE
        } else {
            FA2_BWD_BC
        };
        if head_dim <= 128 && self.fn_dkv_d128 != 0 {
            let f = if is_bf16 && self.fn_dkv_d128_bf16 != 0 {
                self.fn_dkv_d128_bf16
            } else {
                self.fn_dkv_d128
            };
            (f, tile_d128)
        } else {
            let f = if is_bf16 && self.fn_main_bf16 != 0 {
                self.fn_main_bf16
            } else {
                self.fn_main
            };
            (f, tile_d256)
        }
    }

    #[inline]
    fn select_dq(&self, head_dim: u32, dtype: u32) -> (usize, u32) {
        let is_bf16 = dtype == AMDA_WHEEL_DTYPE_BF16 as u32;
        let tile_d128 = if self.is_cdna_mfma64 {
            FA2_CDNA_MFMA_TILE
        } else {
            FA2_BWD_TILE_D128
        };
        let tile_d256 = if self.is_cdna_mfma64 {
            FA2_CDNA_MFMA_TILE
        } else {
            FA2_BWD_BR
        };
        if head_dim <= 128 && self.fn_dq_d128 != 0 {
            let f = if is_bf16 && self.fn_dq_d128_bf16 != 0 {
                self.fn_dq_d128_bf16
            } else {
                self.fn_dq_d128
            };
            (f, tile_d128)
        } else {
            let f = if is_bf16 && self.fn_dq_bf16 != 0 {
                self.fn_dq_bf16
            } else {
                self.fn_dq
            };
            (f, tile_d256)
        }
    }
}

#[derive(Default)]
struct Fa2BwdScratch {
    d_ptr: CUdeviceptr,
    d_bytes: usize,
    gqa_ws_ptr: CUdeviceptr,
    gqa_ws_bytes: usize,
}

type ScratchKey = (usize, usize, usize);

static NEXT_SCRATCH_TLS_ID: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static SCRATCH_TLS_ID: usize = NEXT_SCRATCH_TLS_ID.fetch_add(1, Ordering::Relaxed);
}

fn current_scratch_tls_id() -> usize {
    SCRATCH_TLS_ID.with(|id| *id)
}

static FA2_BWD_MOD: OnceLock<Mutex<HashMap<usize, Fa2BwdModule>>> = OnceLock::new();
static FA2_BWD_SCRATCH: OnceLock<Mutex<HashMap<ScratchKey, Fa2BwdScratch>>> = OnceLock::new();

fn query_is_hardware_backend() -> bool {
    let compute = || {
        type IsHwFn = extern "C" fn(*mut c_int) -> c_int;
        let sym: Option<IsHwFn> = unsafe { resolve_dyn_symbol(c"amda_is_hardware_backend") };
        #[cfg(test)]
        let sym = sym.or(Some(amda_cuda::amda_is_hardware_backend));
        let Some(f) = sym else {
            return false;
        };
        let mut is_hw: c_int = 0;
        f(&mut is_hw) == CUDA_SUCCESS && is_hw != 0
    };
    #[cfg(test)]
    {
        compute()
    }
    #[cfg(not(test))]
    {
        static IS_HW: OnceLock<bool> = OnceLock::new();
        *IS_HW.get_or_init(compute)
    }
}

fn fa2_bwd_force_ptx_env() -> bool {
    #[cfg(test)]
    {
        std::env::var("AMDA_FA2_BWD_FORCE_PTX").as_deref() == Ok("1")
    }
    #[cfg(not(test))]
    {
        static FORCE: OnceLock<bool> = OnceLock::new();
        *FORCE.get_or_init(|| std::env::var("AMDA_FA2_BWD_FORCE_PTX").as_deref() == Ok("1"))
    }
}

fn current_ctx_key(api: &CudaDispatchTable) -> usize {
    let mut cur_ctx: CUcontext = core::ptr::null_mut();
    let _ = (api.cu_ctx_get_current)(&mut cur_ctx);
    cur_ctx as usize
}

fn load_fa2_bwd_module(api: &CudaDispatchTable) -> Result<Fa2BwdModule, CublasStatusT> {
    let ctx_key = current_ctx_key(api);
    let lock = FA2_BWD_MOD.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if let Some(m) = guard.get(&ctx_key) {
        return Ok(*m);
    }

    let force_ptx = fa2_bwd_force_ptx_env();
    let mut module: CUmodule = core::ptr::null_mut();
    let loaded_tier1 = !force_ptx
        && query_is_hardware_backend()
        && (api.cu_module_load_data)(&mut module, FA2_BWD_TIER1_MODULE_REQ.as_ptr().cast())
            == CUDA_SUCCESS
        && !module.is_null();
    if !loaded_tier1
        && (api.cu_module_load_data)(&mut module, FA2_BWD_PTX.as_ptr().cast()) != CUDA_SUCCESS
    {
        return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
    }

    let get = |cname: &core::ffi::CStr| -> Result<usize, CublasStatusT> {
        let mut f: CUfunction = core::ptr::null_mut();
        if (api.cu_module_get_function)(&mut f, module, cname.as_ptr()) != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR);
        }
        Ok(f as usize)
    };
    let res = (|| -> Result<Fa2BwdModule, CublasStatusT> {
        let is_cdna_mfma64 = loaded_tier1
            && matches!(
                crate::detect_device_isa_tag(resolve_extended_cuda_api(), false).0,
                "gfx90a" | "gfx942" | "gfx950"
            );
        Ok(Fa2BwdModule {
            _module: module as usize,
            is_cdna_mfma64,
            fn_prep: get(c"amda_fa2_bwd_prep")?,
            fn_dkv_d128: if loaded_tier1 {
                get(c"amda_fa2_bwd_dkv_d128")?
            } else {
                0
            },
            fn_main: get(c"amda_fa2_bwd_main")?,
            fn_dq_d128: if loaded_tier1 {
                get(c"amda_fa2_bwd_dq_d128")?
            } else {
                0
            },
            fn_dq: if loaded_tier1 {
                get(c"amda_fa2_bwd_dq")?
            } else {
                get(c"amda_fa2_bwd_dq_ptx")?
            },
            fn_post: get(c"amda_fa2_bwd_post")?,
            fn_fwd_d128: if loaded_tier1 {
                get(c"amda_fa2_fwd_train_d128")?
            } else {
                0
            },
            fn_fwd_d256: if loaded_tier1 {
                get(c"amda_fa2_fwd_train_d256")?
            } else {
                0
            },
            fn_gqa_reduce: if loaded_tier1 {
                get(c"amda_fa2_bwd_gqa_reduce")?
            } else {
                0
            },
            fn_dkv_d128_bf16: if is_cdna_mfma64 {
                get(c"amda_fa2_bwd_dkv_d128_bf16")?
            } else {
                0
            },
            fn_main_bf16: if is_cdna_mfma64 {
                get(c"amda_fa2_bwd_main_bf16")?
            } else {
                0
            },
            fn_dq_d128_bf16: if is_cdna_mfma64 {
                get(c"amda_fa2_bwd_dq_d128_bf16")?
            } else {
                0
            },
            fn_dq_bf16: if is_cdna_mfma64 {
                get(c"amda_fa2_bwd_dq_bf16")?
            } else {
                0
            },
            fn_fwd_d128_bf16: if is_cdna_mfma64 {
                get(c"amda_fa2_fwd_train_d128_bf16")?
            } else {
                0
            },
            fn_fwd_d256_bf16: if is_cdna_mfma64 {
                get(c"amda_fa2_fwd_train_d256_bf16")?
            } else {
                0
            },
        })
    })();
    match res {
        Ok(m) => {
            guard.insert(ctx_key, m);
            Ok(m)
        }
        Err(e) => {
            let _ = (api.cu_module_unload)(module);
            Err(e)
        }
    }
}

fn ensure_fa2_bwd_scratch(
    api: &CudaDispatchTable,
    need_d_bytes: usize,
    need_gqa_ws_bytes: usize,
    stream: CudaStreamT,
) -> Result<(CUdeviceptr, CUdeviceptr), CublasStatusT> {
    let key: ScratchKey = (
        current_ctx_key(api),
        stream as usize,
        current_scratch_tls_id(),
    );
    let lock = FA2_BWD_SCRATCH.get_or_init(|| Mutex::new(HashMap::new()));

    {
        let guard = match lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(entry) = guard.get(&key) {
            let d_ok = need_d_bytes == 0 || (entry.d_ptr != 0 && entry.d_bytes >= need_d_bytes);
            let gqa_ok = need_gqa_ws_bytes == 0
                || (entry.gqa_ws_ptr != 0 && entry.gqa_ws_bytes >= need_gqa_ws_bytes);
            if d_ok && gqa_ok {
                return Ok((
                    entry.d_ptr,
                    if need_gqa_ws_bytes > 0 {
                        entry.gqa_ws_ptr
                    } else {
                        0
                    },
                ));
            }
        }
    }

    let ext = resolve_extended_cuda_api();
    let alloc = ext
        .cu_mem_alloc
        .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
    let free = ext
        .cu_mem_free
        .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;

    let sync_if_not_capturing = || {
        let mut cap: c_int = 0;
        let capturing = ext
            .cu_stream_is_capturing
            .is_some_and(|f| f(stream as CUstream, &mut cap) == CUDA_SUCCESS && cap != 0);
        if let (false, Some(sync_fn)) = (capturing, ext.cu_stream_synchronize) {
            let _ = sync_fn(stream as CUstream);
        }
    };

    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let entry = guard.entry(key).or_default();

    if need_d_bytes > 0 && (entry.d_ptr == 0 || entry.d_bytes < need_d_bytes) {
        let alloc_bytes = need_d_bytes.max(65_536).next_multiple_of(65_536);
        let mut new_ptr: CUdeviceptr = 0;
        if alloc(&mut new_ptr, alloc_bytes) != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_ALLOC_FAILED);
        }
        let old = entry.d_ptr;
        entry.d_ptr = new_ptr;
        entry.d_bytes = alloc_bytes;
        if old != 0 {
            sync_if_not_capturing();
            let _ = free(old);
        }
    }

    if need_gqa_ws_bytes > 0
        && (entry.gqa_ws_ptr == 0 || entry.gqa_ws_bytes < need_gqa_ws_bytes)
    {
        let alloc_bytes = need_gqa_ws_bytes.max(65_536).next_multiple_of(65_536);
        let mut new_ptr: CUdeviceptr = 0;
        if alloc(&mut new_ptr, alloc_bytes) != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_ALLOC_FAILED);
        }
        let old = entry.gqa_ws_ptr;
        entry.gqa_ws_ptr = new_ptr;
        entry.gqa_ws_bytes = alloc_bytes;
        if old != 0 {
            sync_if_not_capturing();
            let _ = free(old);
        }
    }

    Ok((
        entry.d_ptr,
        if need_gqa_ws_bytes > 0 {
            entry.gqa_ws_ptr
        } else {
            0
        },
    ))
}

fn compute_gqa_split_ws_bytes(
    fn_gqa_reduce: usize,
    total_k_tokens: usize,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
) -> usize {
    if fn_gqa_reduce == 0 || num_heads_q <= num_heads_kv || total_k_tokens == 0 {
        return 0;
    }
    let hd_pad = (head_dim as usize).div_ceil(8) * 8;
    let Some(bytes) = total_k_tokens
        .checked_mul(num_heads_q as usize)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_mul(hd_pad))
        .and_then(|v| v.checked_mul(4))
    else {
        return 0;
    };
    if bytes <= MAX_GQA_SPLIT_WS_BYTES {
        bytes
    } else {
        0
    }
}

/// Dispatches strided 4D or packed-varlen training FlashAttention-2 forward (`+ softmax_lse`)
/// through the zero-AOT-bloat Tier-1 vectorized tiled module (`; AMDA_FA2_BWD_MODULE v3`) when
/// running on `/dev/kfd` hardware. Returns `None` on `MockBackend` or when external `llc` is
/// disabled so callers fall back seamlessly to `amda_wheel_fa2_unified`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_tier1_fa2_train_fwd(
    api: &CudaDispatchTable,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    out: CUdeviceptr,
    lse: CUdeviceptr,
    cu_seqlens_q: CUdeviceptr,
    cu_seqlens_k: CUdeviceptr,
    q_s0: u64,
    q_s1: u64,
    q_s2: u64,
    k_s0: u64,
    k_s1: u64,
    k_s2: u64,
    v_s0: u64,
    v_s1: u64,
    v_s2: u64,
    o_s0: u64,
    o_s1: u64,
    o_s2: u64,
    batch_size: u32,
    total_q: u32,
    seqlen_q_const: u32,
    seqlen_k_const: u32,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
    softmax_scale: f32,
    is_causal: u32,
    window_left: i32,
    window_right: i32,
    softcap: f32,
    dtype: u32,
    max_seqlen_q: u32,
    stream: CudaStreamT,
) -> Option<Result<(), CublasStatusT>> {
    if !query_is_hardware_backend() || fa2_bwd_force_ptx_env() {
        return None;
    }
    let m = load_fa2_bwd_module(api).ok()?;
    let (func, tile_br) = m.select_fwd(head_dim, dtype);
    if func == 0 {
        return None;
    }
    if batch_size == 0 || max_seqlen_q == 0 || num_heads_q == 0 {
        return Some(Ok(()));
    }
    let gx = max_seqlen_q.div_ceil(tile_br);
    let mut d_q = q;
    let mut d_k = k;
    let mut d_v = v;
    let mut d_o = out;
    let mut d_lse = lse;
    let mut d_cuq = cu_seqlens_q;
    let mut d_cuk = cu_seqlens_k;
    let mut qs0 = q_s0;
    let mut qs1 = q_s1;
    let mut qs2 = q_s2;
    let mut ks0 = k_s0;
    let mut ks1 = k_s1;
    let mut ks2 = k_s2;
    let mut vs0 = v_s0;
    let mut vs1 = v_s1;
    let mut vs2 = v_s2;
    let mut os0 = o_s0;
    let mut os1 = o_s1;
    let mut os2 = o_s2;
    let mut tq = total_q;
    let mut sqc = seqlen_q_const;
    let mut skc = seqlen_k_const;
    let mut nhq = num_heads_q;
    let mut nhkv = num_heads_kv;
    let mut hd = head_dim;
    let mut sc = softmax_scale;
    let mut caus = is_causal;
    let mut wl = window_left;
    let mut wr = window_right;
    let mut scap = softcap;
    let mut dt = dtype;

    let mut done = 0u32;
    while done < batch_size {
        let chunk = (batch_size - done).min(MAX_GRID_Z_U32);
        let mut boff = done;
        let mut params: [*mut c_void; 32] = [
            (&mut d_q as *mut CUdeviceptr).cast(),
            (&mut d_k as *mut CUdeviceptr).cast(),
            (&mut d_v as *mut CUdeviceptr).cast(),
            (&mut d_o as *mut CUdeviceptr).cast(),
            (&mut d_lse as *mut CUdeviceptr).cast(),
            (&mut d_cuq as *mut CUdeviceptr).cast(),
            (&mut d_cuk as *mut CUdeviceptr).cast(),
            (&mut qs0 as *mut u64).cast(),
            (&mut qs1 as *mut u64).cast(),
            (&mut qs2 as *mut u64).cast(),
            (&mut ks0 as *mut u64).cast(),
            (&mut ks1 as *mut u64).cast(),
            (&mut ks2 as *mut u64).cast(),
            (&mut vs0 as *mut u64).cast(),
            (&mut vs1 as *mut u64).cast(),
            (&mut vs2 as *mut u64).cast(),
            (&mut os0 as *mut u64).cast(),
            (&mut os1 as *mut u64).cast(),
            (&mut os2 as *mut u64).cast(),
            (&mut boff as *mut u32).cast(),
            (&mut tq as *mut u32).cast(),
            (&mut sqc as *mut u32).cast(),
            (&mut skc as *mut u32).cast(),
            (&mut nhq as *mut u32).cast(),
            (&mut nhkv as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut sc as *mut f32).cast(),
            (&mut caus as *mut u32).cast(),
            (&mut wl as *mut i32).cast(),
            (&mut wr as *mut i32).cast(),
            (&mut scap as *mut f32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let (gx_l, gy_l, gz_l) = fa2_launch_grid(m.is_cdna_mfma64, gx, num_heads_q, chunk);
        let rc = (api.cu_launch_kernel)(
            func as CUfunction,
            gx_l,
            gy_l,
            gz_l,
            FA2_BWD_BLOCK_THREADS,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc != CUDA_SUCCESS {
            return Some(Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED));
        }
        done += chunk;
    }
    Some(Ok(()))
}

#[allow(clippy::too_many_arguments)]
fn launch_bwd_prep_chunked(
    api: &CudaDispatchTable,
    func: usize,
    dout: CUdeviceptr,
    out: CUdeviceptr,
    d_buf: CUdeviceptr,
    dq_accum: CUdeviceptr,
    cu_seqlens_q: CUdeviceptr,
    do_s0: u64,
    do_s1: u64,
    do_s2: u64,
    o_s0: u64,
    o_s1: u64,
    o_s2: u64,
    batch_size: u32,
    total_q: u32,
    seqlen_q_const: u32,
    num_heads_q: u32,
    head_dim: u32,
    dtype: u32,
    max_seqlen_q: u32,
    stream: CudaStreamT,
) -> Result<(), CublasStatusT> {
    if batch_size == 0 || max_seqlen_q == 0 || num_heads_q == 0 {
        return Ok(());
    }
    let gx = max_seqlen_q.div_ceil(FA2_BWD_BR);
    let mut d_do = dout;
    let mut d_o = out;
    let mut d_d = d_buf;
    let mut d_dqa = dq_accum;
    let mut d_cuq = cu_seqlens_q;
    let mut dos0 = do_s0;
    let mut dos1 = do_s1;
    let mut dos2 = do_s2;
    let mut os0 = o_s0;
    let mut os1 = o_s1;
    let mut os2 = o_s2;
    let mut tq = total_q;
    let mut sqc = seqlen_q_const;
    let mut nhq = num_heads_q;
    let mut hd = head_dim;
    let mut dt = dtype;

    let mut done = 0u32;
    while done < batch_size {
        let chunk = (batch_size - done).min(MAX_GRID_Z_U32);
        let mut boff = done;
        let mut params: [*mut c_void; 17] = [
            (&mut d_do as *mut CUdeviceptr).cast(),
            (&mut d_o as *mut CUdeviceptr).cast(),
            (&mut d_d as *mut CUdeviceptr).cast(),
            (&mut d_dqa as *mut CUdeviceptr).cast(),
            (&mut d_cuq as *mut CUdeviceptr).cast(),
            (&mut dos0 as *mut u64).cast(),
            (&mut dos1 as *mut u64).cast(),
            (&mut dos2 as *mut u64).cast(),
            (&mut os0 as *mut u64).cast(),
            (&mut os1 as *mut u64).cast(),
            (&mut os2 as *mut u64).cast(),
            (&mut boff as *mut u32).cast(),
            (&mut tq as *mut u32).cast(),
            (&mut sqc as *mut u32).cast(),
            (&mut nhq as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            func as CUfunction,
            gx,
            num_heads_q,
            chunk,
            FA2_BWD_BLOCK_THREADS,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
        }
        done += chunk;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_bwd_main_chunked(
    api: &CudaDispatchTable,
    func: usize,
    dout: CUdeviceptr,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    lse: CUdeviceptr,
    d_buf: CUdeviceptr,
    dq_accum: CUdeviceptr,
    dk: CUdeviceptr,
    dv: CUdeviceptr,
    cu_seqlens_q: CUdeviceptr,
    cu_seqlens_k: CUdeviceptr,
    do_s0: u64,
    do_s1: u64,
    do_s2: u64,
    q_s0: u64,
    q_s1: u64,
    q_s2: u64,
    k_s0: u64,
    k_s1: u64,
    k_s2: u64,
    v_s0: u64,
    v_s1: u64,
    v_s2: u64,
    dk_s0: u64,
    dk_s1: u64,
    dk_s2: u64,
    dv_s0: u64,
    dv_s1: u64,
    dv_s2: u64,
    batch_size: u32,
    total_q: u32,
    seqlen_q_const: u32,
    seqlen_k_const: u32,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
    softmax_scale: f32,
    is_causal: u32,
    window_left: i32,
    window_right: i32,
    softcap: f32,
    dtype: u32,
    max_seqlen_k: u32,
    tile_bc: u32,
    is_cdna_mfma64: bool,
    stream: CudaStreamT,
) -> Result<(), CublasStatusT> {
    if batch_size == 0 || max_seqlen_k == 0 || num_heads_kv == 0 {
        return Ok(());
    }
    let gx = max_seqlen_k.div_ceil(tile_bc);
    let mut d_do = dout;
    let mut d_q = q;
    let mut d_k = k;
    let mut d_v = v;
    let mut d_lse = lse;
    let mut d_d = d_buf;
    let mut d_dqa = dq_accum;
    let mut d_dk = dk;
    let mut d_dv = dv;
    let mut d_cuq = cu_seqlens_q;
    let mut d_cuk = cu_seqlens_k;
    let mut dos0 = do_s0;
    let mut dos1 = do_s1;
    let mut dos2 = do_s2;
    let mut qs0 = q_s0;
    let mut qs1 = q_s1;
    let mut qs2 = q_s2;
    let mut ks0 = k_s0;
    let mut ks1 = k_s1;
    let mut ks2 = k_s2;
    let mut vs0 = v_s0;
    let mut vs1 = v_s1;
    let mut vs2 = v_s2;
    let mut dks0 = dk_s0;
    let mut dks1 = dk_s1;
    let mut dks2 = dk_s2;
    let mut dvs0 = dv_s0;
    let mut dvs1 = dv_s1;
    let mut dvs2 = dv_s2;
    let mut tq = total_q;
    let mut sqc = seqlen_q_const;
    let mut skc = seqlen_k_const;
    let mut nhq = num_heads_q;
    let mut nhkv = num_heads_kv;
    let mut hd = head_dim;
    let mut sc = softmax_scale;
    let mut caus = is_causal;
    let mut wl = window_left;
    let mut wr = window_right;
    let mut scap = softcap;
    let mut dt = dtype;

    let mut done = 0u32;
    while done < batch_size {
        let chunk = (batch_size - done).min(MAX_GRID_Z_U32);
        let mut boff = done;
        let mut params: [*mut c_void; 42] = [
            (&mut d_do as *mut CUdeviceptr).cast(),
            (&mut d_q as *mut CUdeviceptr).cast(),
            (&mut d_k as *mut CUdeviceptr).cast(),
            (&mut d_v as *mut CUdeviceptr).cast(),
            (&mut d_lse as *mut CUdeviceptr).cast(),
            (&mut d_d as *mut CUdeviceptr).cast(),
            (&mut d_dqa as *mut CUdeviceptr).cast(),
            (&mut d_dk as *mut CUdeviceptr).cast(),
            (&mut d_dv as *mut CUdeviceptr).cast(),
            (&mut d_cuq as *mut CUdeviceptr).cast(),
            (&mut d_cuk as *mut CUdeviceptr).cast(),
            (&mut dos0 as *mut u64).cast(),
            (&mut dos1 as *mut u64).cast(),
            (&mut dos2 as *mut u64).cast(),
            (&mut qs0 as *mut u64).cast(),
            (&mut qs1 as *mut u64).cast(),
            (&mut qs2 as *mut u64).cast(),
            (&mut ks0 as *mut u64).cast(),
            (&mut ks1 as *mut u64).cast(),
            (&mut ks2 as *mut u64).cast(),
            (&mut vs0 as *mut u64).cast(),
            (&mut vs1 as *mut u64).cast(),
            (&mut vs2 as *mut u64).cast(),
            (&mut dks0 as *mut u64).cast(),
            (&mut dks1 as *mut u64).cast(),
            (&mut dks2 as *mut u64).cast(),
            (&mut dvs0 as *mut u64).cast(),
            (&mut dvs1 as *mut u64).cast(),
            (&mut dvs2 as *mut u64).cast(),
            (&mut boff as *mut u32).cast(),
            (&mut tq as *mut u32).cast(),
            (&mut sqc as *mut u32).cast(),
            (&mut skc as *mut u32).cast(),
            (&mut nhq as *mut u32).cast(),
            (&mut nhkv as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut sc as *mut f32).cast(),
            (&mut caus as *mut u32).cast(),
            (&mut wl as *mut i32).cast(),
            (&mut wr as *mut i32).cast(),
            (&mut scap as *mut f32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let gy = if dq_accum != 0 {
            num_heads_q
        } else {
            num_heads_kv
        };
        let (gx_l, gy_l, gz_l) = fa2_launch_grid(is_cdna_mfma64, gx, gy, chunk);
        let rc = (api.cu_launch_kernel)(
            func as CUfunction,
            gx_l,
            gy_l,
            gz_l,
            FA2_BWD_BLOCK_THREADS,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
        }
        done += chunk;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_bwd_gqa_reduce_chunked(
    api: &CudaDispatchTable,
    func: usize,
    gqa_ws_ptr: CUdeviceptr,
    dk: CUdeviceptr,
    dv: CUdeviceptr,
    cu_seqlens_k: CUdeviceptr,
    dk_s0: u64,
    dk_s1: u64,
    dk_s2: u64,
    dv_s0: u64,
    dv_s1: u64,
    dv_s2: u64,
    batch_size: u32,
    seqlen_k_const: u32,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
    dtype: u32,
    max_seqlen_k: u32,
    stream: CudaStreamT,
) -> Result<(), CublasStatusT> {
    if batch_size == 0 || max_seqlen_k == 0 || num_heads_kv == 0 || head_dim == 0 {
        return Ok(());
    }
    let gx = max_seqlen_k.div_ceil(FA2_BWD_BR);
    let mut d_ws = gqa_ws_ptr;
    let mut d_dk = dk;
    let mut d_dv = dv;
    let mut d_cuk = cu_seqlens_k;
    let mut dks0 = dk_s0;
    let mut dks1 = dk_s1;
    let mut dks2 = dk_s2;
    let mut dvs0 = dv_s0;
    let mut dvs1 = dv_s1;
    let mut dvs2 = dv_s2;
    let mut skc = seqlen_k_const;
    let mut nhq = num_heads_q;
    let mut nhkv = num_heads_kv;
    let mut hd = head_dim;
    let mut dt = dtype;

    let mut done = 0u32;
    while done < batch_size {
        let chunk = (batch_size - done).min(MAX_GRID_Z_U32);
        let mut boff = done;
        let mut params: [*mut c_void; 16] = [
            (&mut d_ws as *mut CUdeviceptr).cast(),
            (&mut d_dk as *mut CUdeviceptr).cast(),
            (&mut d_dv as *mut CUdeviceptr).cast(),
            (&mut d_cuk as *mut CUdeviceptr).cast(),
            (&mut dks0 as *mut u64).cast(),
            (&mut dks1 as *mut u64).cast(),
            (&mut dks2 as *mut u64).cast(),
            (&mut dvs0 as *mut u64).cast(),
            (&mut dvs1 as *mut u64).cast(),
            (&mut dvs2 as *mut u64).cast(),
            (&mut boff as *mut u32).cast(),
            (&mut skc as *mut u32).cast(),
            (&mut nhq as *mut u32).cast(),
            (&mut nhkv as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            func as CUfunction,
            gx,
            num_heads_kv,
            chunk,
            FA2_BWD_BLOCK_THREADS,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
        }
        done += chunk;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_bwd_dq_chunked(
    api: &CudaDispatchTable,
    func: usize,
    dout: CUdeviceptr,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    lse: CUdeviceptr,
    d_buf: CUdeviceptr,
    dq: CUdeviceptr,
    cu_seqlens_q: CUdeviceptr,
    cu_seqlens_k: CUdeviceptr,
    do_s0: u64,
    do_s1: u64,
    do_s2: u64,
    q_s0: u64,
    q_s1: u64,
    q_s2: u64,
    k_s0: u64,
    k_s1: u64,
    k_s2: u64,
    v_s0: u64,
    v_s1: u64,
    v_s2: u64,
    dq_s0: u64,
    dq_s1: u64,
    dq_s2: u64,
    batch_size: u32,
    total_q: u32,
    seqlen_q_const: u32,
    seqlen_k_const: u32,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
    softmax_scale: f32,
    is_causal: u32,
    window_left: i32,
    window_right: i32,
    softcap: f32,
    dtype: u32,
    max_seqlen_q: u32,
    tile_br: u32,
    is_cdna_mfma64: bool,
    stream: CudaStreamT,
) -> Result<(), CublasStatusT> {
    if batch_size == 0 || max_seqlen_q == 0 || num_heads_q == 0 {
        return Ok(());
    }
    let gx = max_seqlen_q.div_ceil(tile_br);
    let mut d_do = dout;
    let mut d_q = q;
    let mut d_k = k;
    let mut d_v = v;
    let mut d_lse = lse;
    let mut d_d = d_buf;
    let mut d_dq = dq;
    let mut d_cuq = cu_seqlens_q;
    let mut d_cuk = cu_seqlens_k;
    let mut dos0 = do_s0;
    let mut dos1 = do_s1;
    let mut dos2 = do_s2;
    let mut qs0 = q_s0;
    let mut qs1 = q_s1;
    let mut qs2 = q_s2;
    let mut ks0 = k_s0;
    let mut ks1 = k_s1;
    let mut ks2 = k_s2;
    let mut vs0 = v_s0;
    let mut vs1 = v_s1;
    let mut vs2 = v_s2;
    let mut dqs0 = dq_s0;
    let mut dqs1 = dq_s1;
    let mut dqs2 = dq_s2;
    let mut tq = total_q;
    let mut sqc = seqlen_q_const;
    let mut skc = seqlen_k_const;
    let mut nhq = num_heads_q;
    let mut nhkv = num_heads_kv;
    let mut hd = head_dim;
    let mut sc = softmax_scale;
    let mut caus = is_causal;
    let mut wl = window_left;
    let mut wr = window_right;
    let mut scap = softcap;
    let mut dt = dtype;

    let mut done = 0u32;
    while done < batch_size {
        let chunk = (batch_size - done).min(MAX_GRID_Z_U32);
        let mut boff = done;
        let mut params: [*mut c_void; 37] = [
            (&mut d_do as *mut CUdeviceptr).cast(),
            (&mut d_q as *mut CUdeviceptr).cast(),
            (&mut d_k as *mut CUdeviceptr).cast(),
            (&mut d_v as *mut CUdeviceptr).cast(),
            (&mut d_lse as *mut CUdeviceptr).cast(),
            (&mut d_d as *mut CUdeviceptr).cast(),
            (&mut d_dq as *mut CUdeviceptr).cast(),
            (&mut d_cuq as *mut CUdeviceptr).cast(),
            (&mut d_cuk as *mut CUdeviceptr).cast(),
            (&mut dos0 as *mut u64).cast(),
            (&mut dos1 as *mut u64).cast(),
            (&mut dos2 as *mut u64).cast(),
            (&mut qs0 as *mut u64).cast(),
            (&mut qs1 as *mut u64).cast(),
            (&mut qs2 as *mut u64).cast(),
            (&mut ks0 as *mut u64).cast(),
            (&mut ks1 as *mut u64).cast(),
            (&mut ks2 as *mut u64).cast(),
            (&mut vs0 as *mut u64).cast(),
            (&mut vs1 as *mut u64).cast(),
            (&mut vs2 as *mut u64).cast(),
            (&mut dqs0 as *mut u64).cast(),
            (&mut dqs1 as *mut u64).cast(),
            (&mut dqs2 as *mut u64).cast(),
            (&mut boff as *mut u32).cast(),
            (&mut tq as *mut u32).cast(),
            (&mut sqc as *mut u32).cast(),
            (&mut skc as *mut u32).cast(),
            (&mut nhq as *mut u32).cast(),
            (&mut nhkv as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut sc as *mut f32).cast(),
            (&mut caus as *mut u32).cast(),
            (&mut wl as *mut i32).cast(),
            (&mut wr as *mut i32).cast(),
            (&mut scap as *mut f32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let (gx_l, gy_l, gz_l) = fa2_launch_grid(is_cdna_mfma64, gx, num_heads_q, chunk);
        let rc = (api.cu_launch_kernel)(
            func as CUfunction,
            gx_l,
            gy_l,
            gz_l,
            FA2_BWD_BLOCK_THREADS,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
        }
        done += chunk;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_bwd_post_chunked(
    api: &CudaDispatchTable,
    func: usize,
    dst: CUdeviceptr,
    src_f32: CUdeviceptr,
    cu_seqlens: CUdeviceptr,
    s0: u64,
    s1: u64,
    s2: u64,
    batch_size: u32,
    seqlen_const: u32,
    num_heads: u32,
    head_dim: u32,
    dtype: u32,
    max_seqlen: u32,
    stream: CudaStreamT,
) -> Result<(), CublasStatusT> {
    if batch_size == 0 || max_seqlen == 0 || num_heads == 0 || head_dim == 0 {
        return Ok(());
    }
    let gx = max_seqlen.div_ceil(FA2_BWD_BR);
    let mut d_dst = dst;
    let mut d_src = src_f32;
    let mut d_cu = cu_seqlens;
    let mut st0 = s0;
    let mut st1 = s1;
    let mut st2 = s2;
    let mut sqc = seqlen_const;
    let mut nh = num_heads;
    let mut hd = head_dim;
    let mut dt = dtype;

    let mut done = 0u32;
    while done < batch_size {
        let chunk = (batch_size - done).min(MAX_GRID_Z_U32);
        let mut boff = done;
        let mut params: [*mut c_void; 11] = [
            (&mut d_dst as *mut CUdeviceptr).cast(),
            (&mut d_src as *mut CUdeviceptr).cast(),
            (&mut d_cu as *mut CUdeviceptr).cast(),
            (&mut st0 as *mut u64).cast(),
            (&mut st1 as *mut u64).cast(),
            (&mut st2 as *mut u64).cast(),
            (&mut boff as *mut u32).cast(),
            (&mut sqc as *mut u32).cast(),
            (&mut nh as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            func as CUfunction,
            gx,
            num_heads,
            chunk,
            FA2_BWD_BLOCK_THREADS,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
        }
        done += chunk;
    }
    Ok(())
}

/// Strided 4D (`BSHD` `flash-attn` & zero-copy `BHSD` PyTorch `SDPA`) FlashAttention-2 backward
/// (`48` C-ABI parameters: `11` pointers + `6` shape `c_int`s + `24` `c_longlong` strides +
/// `softmax_scale` + `3` mask `c_int`s + `softcap` + `dtype` + `stream`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaWheelFlashAttnBwd(
    dout: *const c_void,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *const c_void,
    softmax_lse: *const c_float,
    dq: *mut c_void,
    dk: *mut c_void,
    dv: *mut c_void,
    softmax_d: *mut c_float,
    dq_accum: *mut c_float,
    batch_size: c_int,
    seqlen_q: c_int,
    seqlen_k: c_int,
    num_heads_q: c_int,
    num_heads_kv: c_int,
    head_dim: c_int,
    do_stride_b: c_longlong,
    do_stride_s: c_longlong,
    do_stride_h: c_longlong,
    q_stride_b: c_longlong,
    q_stride_s: c_longlong,
    q_stride_h: c_longlong,
    k_stride_b: c_longlong,
    k_stride_s: c_longlong,
    k_stride_h: c_longlong,
    v_stride_b: c_longlong,
    v_stride_s: c_longlong,
    v_stride_h: c_longlong,
    o_stride_b: c_longlong,
    o_stride_s: c_longlong,
    o_stride_h: c_longlong,
    dq_stride_b: c_longlong,
    dq_stride_s: c_longlong,
    dq_stride_h: c_longlong,
    dk_stride_b: c_longlong,
    dk_stride_s: c_longlong,
    dk_stride_h: c_longlong,
    dv_stride_b: c_longlong,
    dv_stride_s: c_longlong,
    dv_stride_h: c_longlong,
    softmax_scale: c_float,
    is_causal: c_int,
    window_left: c_int,
    window_right: c_int,
    softcap: c_float,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        let strides_nonneg = [
            do_stride_b,
            do_stride_s,
            do_stride_h,
            q_stride_b,
            q_stride_s,
            q_stride_h,
            k_stride_b,
            k_stride_s,
            k_stride_h,
            v_stride_b,
            v_stride_s,
            v_stride_h,
            o_stride_b,
            o_stride_s,
            o_stride_h,
            dq_stride_b,
            dq_stride_s,
            dq_stride_h,
            dk_stride_b,
            dk_stride_s,
            dk_stride_h,
            dv_stride_b,
            dv_stride_s,
            dv_stride_h,
        ]
        .into_iter()
        .all(|s| s >= 0);

        if batch_size < 0
            || seqlen_q < 0
            || seqlen_k < 0
            || num_heads_q <= 0
            || num_heads_kv <= 0
            || (num_heads_q % num_heads_kv) != 0
            || head_dim <= 0
            || head_dim > 256
            || !strides_nonneg
            || !valid_fa_bwd_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if batch_size == 0 || (seqlen_q == 0 && seqlen_k == 0) {
            return Ok(());
        }

        let api = resolve_cuda_api()?;
        let m = load_fa2_bwd_module(api)?;
        let b_u32 = batch_size as u32;
        let sq_u32 = seqlen_q as u32;
        let sk_u32 = seqlen_k as u32;
        let nhq_u32 = num_heads_q as u32;
        let nhkv_u32 = num_heads_kv as u32;
        let hd_u32 = head_dim as u32;
        let dt_u32 = dtype as u32;
        let _ = dq_accum;

        if sq_u32 == 0 {
            if dk.is_null() || dv.is_null() {
                return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
            }
            launch_bwd_post_chunked(
                api,
                m.fn_post,
                dk as CUdeviceptr,
                0,
                0,
                dk_stride_b as u64,
                dk_stride_s as u64,
                dk_stride_h as u64,
                b_u32,
                sk_u32,
                nhkv_u32,
                hd_u32,
                dt_u32,
                sk_u32,
                stream,
            )?;
            return launch_bwd_post_chunked(
                api,
                m.fn_post,
                dv as CUdeviceptr,
                0,
                0,
                dv_stride_b as u64,
                dv_stride_s as u64,
                dv_stride_h as u64,
                b_u32,
                sk_u32,
                nhkv_u32,
                hd_u32,
                dt_u32,
                sk_u32,
                stream,
            );
        }

        if sk_u32 == 0 {
            if dq.is_null() {
                return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
            }
            if !softmax_d.is_null() {
                launch_bwd_post_chunked(
                    api,
                    m.fn_post,
                    softmax_d as CUdeviceptr,
                    0,
                    0,
                    (nhq_u32 as u64) * (sq_u32 as u64),
                    1,
                    sq_u32 as u64,
                    b_u32,
                    sq_u32,
                    nhq_u32,
                    1,
                    FA2_BWD_INTERNAL_DTYPE_F32,
                    sq_u32,
                    stream,
                )?;
            }
            return launch_bwd_post_chunked(
                api,
                m.fn_post,
                dq as CUdeviceptr,
                0,
                0,
                dq_stride_b as u64,
                dq_stride_s as u64,
                dq_stride_h as u64,
                b_u32,
                sq_u32,
                nhq_u32,
                hd_u32,
                dt_u32,
                sq_u32,
                stream,
            );
        }

        if dout.is_null()
            || q.is_null()
            || k.is_null()
            || v.is_null()
            || out.is_null()
            || softmax_lse.is_null()
            || dq.is_null()
            || dk.is_null()
            || dv.is_null()
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let d_elems = (b_u32 as usize)
            .checked_mul(nhq_u32 as usize)
            .and_then(|v| v.checked_mul(sq_u32 as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        let need_d_bytes = if softmax_d.is_null() {
            d_elems
                .checked_mul(4)
                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?
        } else {
            0
        };
        let total_k_tokens = (b_u32 as usize)
            .checked_mul(sk_u32 as usize)
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        let need_gqa_ws_bytes = compute_gqa_split_ws_bytes(
            m.fn_gqa_reduce,
            total_k_tokens,
            nhq_u32,
            nhkv_u32,
            hd_u32,
        );
        let (scratch_d, gqa_ws_ptr) =
            ensure_fa2_bwd_scratch(api, need_d_bytes, need_gqa_ws_bytes, stream)?;
        let d_buf_ptr = if softmax_d.is_null() {
            scratch_d
        } else {
            softmax_d as CUdeviceptr
        };
        let (fn_dkv, tile_bc) = m.select_dkv(hd_u32, dt_u32);
        let (fn_dq, tile_br) = m.select_dq(hd_u32, dt_u32);

        launch_bwd_prep_chunked(
            api,
            m.fn_prep,
            dout as CUdeviceptr,
            out as CUdeviceptr,
            d_buf_ptr,
            0,
            0,
            do_stride_b as u64,
            do_stride_s as u64,
            do_stride_h as u64,
            o_stride_b as u64,
            o_stride_s as u64,
            o_stride_h as u64,
            b_u32,
            0,
            sq_u32,
            nhq_u32,
            hd_u32,
            dt_u32,
            sq_u32,
            stream,
        )?;

        launch_bwd_main_chunked(
            api,
            fn_dkv,
            dout as CUdeviceptr,
            q as CUdeviceptr,
            k as CUdeviceptr,
            v as CUdeviceptr,
            softmax_lse as CUdeviceptr,
            d_buf_ptr,
            gqa_ws_ptr,
            dk as CUdeviceptr,
            dv as CUdeviceptr,
            0,
            0,
            do_stride_b as u64,
            do_stride_s as u64,
            do_stride_h as u64,
            q_stride_b as u64,
            q_stride_s as u64,
            q_stride_h as u64,
            k_stride_b as u64,
            k_stride_s as u64,
            k_stride_h as u64,
            v_stride_b as u64,
            v_stride_s as u64,
            v_stride_h as u64,
            dk_stride_b as u64,
            dk_stride_s as u64,
            dk_stride_h as u64,
            dv_stride_b as u64,
            dv_stride_s as u64,
            dv_stride_h as u64,
            b_u32,
            0,
            sq_u32,
            sk_u32,
            nhq_u32,
            nhkv_u32,
            hd_u32,
            softmax_scale,
            u32::from(is_causal != 0),
            window_left,
            window_right,
            softcap,
            dt_u32,
            sk_u32,
            tile_bc,
            m.is_cdna_mfma64,
            stream,
        )?;

        if gqa_ws_ptr != 0 {
            launch_bwd_gqa_reduce_chunked(
                api,
                m.fn_gqa_reduce,
                gqa_ws_ptr,
                dk as CUdeviceptr,
                dv as CUdeviceptr,
                0,
                dk_stride_b as u64,
                dk_stride_s as u64,
                dk_stride_h as u64,
                dv_stride_b as u64,
                dv_stride_s as u64,
                dv_stride_h as u64,
                b_u32,
                sk_u32,
                nhq_u32,
                nhkv_u32,
                hd_u32,
                dt_u32,
                sk_u32,
                stream,
            )?;
        }

        launch_bwd_dq_chunked(
            api,
            fn_dq,
            dout as CUdeviceptr,
            q as CUdeviceptr,
            k as CUdeviceptr,
            v as CUdeviceptr,
            softmax_lse as CUdeviceptr,
            d_buf_ptr,
            dq as CUdeviceptr,
            0,
            0,
            do_stride_b as u64,
            do_stride_s as u64,
            do_stride_h as u64,
            q_stride_b as u64,
            q_stride_s as u64,
            q_stride_h as u64,
            k_stride_b as u64,
            k_stride_s as u64,
            k_stride_h as u64,
            v_stride_b as u64,
            v_stride_s as u64,
            v_stride_h as u64,
            dq_stride_b as u64,
            dq_stride_s as u64,
            dq_stride_h as u64,
            b_u32,
            0,
            sq_u32,
            sk_u32,
            nhq_u32,
            nhkv_u32,
            hd_u32,
            softmax_scale,
            u32::from(is_causal != 0),
            window_left,
            window_right,
            softcap,
            dt_u32,
            sq_u32,
            tile_br,
            m.is_cdna_mfma64,
            stream,
        )
    })
}

/// Ragged packed variable-length FlashAttention-2 backward (`flash_attn_2_cuda.varlen_bwd`,
/// `45` C-ABI parameters: `13` pointers + `8` shape `c_int`s + `16` `c_longlong` strides +
/// `softmax_scale` + `4` flag/window `c_int`s + `softcap` + `dtype` + `stream`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaWheelFlashAttnVarlenBwd(
    dout: *const c_void,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *const c_void,
    softmax_lse: *const c_float,
    dq: *mut c_void,
    dk: *mut c_void,
    dv: *mut c_void,
    cu_seqlens_q: *const c_int,
    cu_seqlens_k: *const c_int,
    softmax_d: *mut c_float,
    dq_accum: *mut c_float,
    batch_size: c_int,
    total_q: c_int,
    total_k: c_int,
    max_seqlen_q: c_int,
    max_seqlen_k: c_int,
    num_heads_q: c_int,
    num_heads_kv: c_int,
    head_dim: c_int,
    do_stride_t: c_longlong,
    do_stride_h: c_longlong,
    q_stride_t: c_longlong,
    q_stride_h: c_longlong,
    k_stride_t: c_longlong,
    k_stride_h: c_longlong,
    v_stride_t: c_longlong,
    v_stride_h: c_longlong,
    o_stride_t: c_longlong,
    o_stride_h: c_longlong,
    dq_stride_t: c_longlong,
    dq_stride_h: c_longlong,
    dk_stride_t: c_longlong,
    dk_stride_h: c_longlong,
    dv_stride_t: c_longlong,
    dv_stride_h: c_longlong,
    softmax_scale: c_float,
    zero_tensors: c_int,
    is_causal: c_int,
    window_left: c_int,
    window_right: c_int,
    softcap: c_float,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        let strides_nonneg = [
            do_stride_t,
            do_stride_h,
            q_stride_t,
            q_stride_h,
            k_stride_t,
            k_stride_h,
            v_stride_t,
            v_stride_h,
            o_stride_t,
            o_stride_h,
            dq_stride_t,
            dq_stride_h,
            dk_stride_t,
            dk_stride_h,
            dv_stride_t,
            dv_stride_h,
        ]
        .into_iter()
        .all(|s| s >= 0);

        if batch_size < 0
            || total_q < 0
            || total_k < 0
            || max_seqlen_q < 0
            || max_seqlen_k < 0
            || num_heads_q <= 0
            || num_heads_kv <= 0
            || (num_heads_q % num_heads_kv) != 0
            || head_dim <= 0
            || head_dim > 256
            || !strides_nonneg
            || !valid_fa_bwd_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let b_u32 = batch_size as u32;
        let tq_u32 = total_q as u32;
        let tk_u32 = total_k as u32;
        let msq_u32 = max_seqlen_q as u32;
        let msk_u32 = max_seqlen_k as u32;
        let nhq_u32 = num_heads_q as u32;
        let nhkv_u32 = num_heads_kv as u32;
        let hd_u32 = head_dim as u32;
        let dt_u32 = dtype as u32;
        let zero_all = zero_tensors != 0;

        if b_u32 == 0 && !zero_all {
            return Ok(());
        }

        let api = resolve_cuda_api()?;
        let m = load_fa2_bwd_module(api)?;
        let _ = dq_accum;

        if zero_all {
            if tk_u32 > 0 {
                if dk.is_null() || dv.is_null() {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
                launch_bwd_post_chunked(
                    api,
                    m.fn_post,
                    dk as CUdeviceptr,
                    0,
                    0,
                    0,
                    dk_stride_t as u64,
                    dk_stride_h as u64,
                    1,
                    tk_u32,
                    nhkv_u32,
                    hd_u32,
                    dt_u32,
                    tk_u32,
                    stream,
                )?;
                launch_bwd_post_chunked(
                    api,
                    m.fn_post,
                    dv as CUdeviceptr,
                    0,
                    0,
                    0,
                    dv_stride_t as u64,
                    dv_stride_h as u64,
                    1,
                    tk_u32,
                    nhkv_u32,
                    hd_u32,
                    dt_u32,
                    tk_u32,
                    stream,
                )?;
            }
            if tq_u32 > 0 && !softmax_d.is_null() {
                launch_bwd_post_chunked(
                    api,
                    m.fn_post,
                    softmax_d as CUdeviceptr,
                    0,
                    0,
                    0,
                    1,
                    tq_u32 as u64,
                    1,
                    tq_u32,
                    nhq_u32,
                    1,
                    FA2_BWD_INTERNAL_DTYPE_F32,
                    tq_u32,
                    stream,
                )?;
            }
            if tq_u32 > 0 {
                if dq.is_null() {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
                launch_bwd_post_chunked(
                    api,
                    m.fn_post,
                    dq as CUdeviceptr,
                    0,
                    0,
                    0,
                    dq_stride_t as u64,
                    dq_stride_h as u64,
                    1,
                    tq_u32,
                    nhq_u32,
                    hd_u32,
                    dt_u32,
                    tq_u32,
                    stream,
                )?;
            }
        }

        if b_u32 == 0 || tq_u32 == 0 || msq_u32 == 0 {
            if !zero_all && b_u32 > 0 && tk_u32 > 0 && msk_u32 > 0 && !cu_seqlens_k.is_null() {
                if dk.is_null() || dv.is_null() {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
                launch_bwd_post_chunked(
                    api,
                    m.fn_post,
                    dk as CUdeviceptr,
                    0,
                    cu_seqlens_k as CUdeviceptr,
                    0,
                    dk_stride_t as u64,
                    dk_stride_h as u64,
                    b_u32,
                    msk_u32,
                    nhkv_u32,
                    hd_u32,
                    dt_u32,
                    msk_u32,
                    stream,
                )?;
                launch_bwd_post_chunked(
                    api,
                    m.fn_post,
                    dv as CUdeviceptr,
                    0,
                    cu_seqlens_k as CUdeviceptr,
                    0,
                    dv_stride_t as u64,
                    dv_stride_h as u64,
                    b_u32,
                    msk_u32,
                    nhkv_u32,
                    hd_u32,
                    dt_u32,
                    msk_u32,
                    stream,
                )?;
            }
            return Ok(());
        }

        if tk_u32 == 0 || msk_u32 == 0 {
            if dq.is_null() || (!zero_all && cu_seqlens_q.is_null()) {
                return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
            }
            if zero_all {
                return Ok(());
            }
            return launch_bwd_post_chunked(
                api,
                m.fn_post,
                dq as CUdeviceptr,
                0,
                cu_seqlens_q as CUdeviceptr,
                0,
                dq_stride_t as u64,
                dq_stride_h as u64,
                b_u32,
                msq_u32,
                nhq_u32,
                hd_u32,
                dt_u32,
                msq_u32,
                stream,
            );
        }

        if dout.is_null()
            || q.is_null()
            || k.is_null()
            || v.is_null()
            || out.is_null()
            || softmax_lse.is_null()
            || dq.is_null()
            || dk.is_null()
            || dv.is_null()
            || cu_seqlens_q.is_null()
            || cu_seqlens_k.is_null()
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let d_elems = (nhq_u32 as usize)
            .checked_mul(tq_u32 as usize)
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        let need_d_bytes = if softmax_d.is_null() {
            d_elems
                .checked_mul(4)
                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?
        } else {
            0
        };
        let need_gqa_ws_bytes = compute_gqa_split_ws_bytes(
            m.fn_gqa_reduce,
            tk_u32 as usize,
            nhq_u32,
            nhkv_u32,
            hd_u32,
        );
        let (scratch_d, gqa_ws_ptr) =
            ensure_fa2_bwd_scratch(api, need_d_bytes, need_gqa_ws_bytes, stream)?;
        let d_buf_ptr = if softmax_d.is_null() {
            scratch_d
        } else {
            softmax_d as CUdeviceptr
        };
        let (fn_dkv, tile_bc) = m.select_dkv(hd_u32, dt_u32);
        let (fn_dq, tile_br) = m.select_dq(hd_u32, dt_u32);

        launch_bwd_prep_chunked(
            api,
            m.fn_prep,
            dout as CUdeviceptr,
            out as CUdeviceptr,
            d_buf_ptr,
            0,
            cu_seqlens_q as CUdeviceptr,
            0,
            do_stride_t as u64,
            do_stride_h as u64,
            0,
            o_stride_t as u64,
            o_stride_h as u64,
            b_u32,
            tq_u32,
            msq_u32,
            nhq_u32,
            hd_u32,
            dt_u32,
            msq_u32,
            stream,
        )?;

        launch_bwd_main_chunked(
            api,
            fn_dkv,
            dout as CUdeviceptr,
            q as CUdeviceptr,
            k as CUdeviceptr,
            v as CUdeviceptr,
            softmax_lse as CUdeviceptr,
            d_buf_ptr,
            gqa_ws_ptr,
            dk as CUdeviceptr,
            dv as CUdeviceptr,
            cu_seqlens_q as CUdeviceptr,
            cu_seqlens_k as CUdeviceptr,
            0,
            do_stride_t as u64,
            do_stride_h as u64,
            0,
            q_stride_t as u64,
            q_stride_h as u64,
            0,
            k_stride_t as u64,
            k_stride_h as u64,
            0,
            v_stride_t as u64,
            v_stride_h as u64,
            0,
            dk_stride_t as u64,
            dk_stride_h as u64,
            0,
            dv_stride_t as u64,
            dv_stride_h as u64,
            b_u32,
            tq_u32,
            msq_u32,
            msk_u32,
            nhq_u32,
            nhkv_u32,
            hd_u32,
            softmax_scale,
            u32::from(is_causal != 0),
            window_left,
            window_right,
            softcap,
            dt_u32,
            msk_u32,
            tile_bc,
            m.is_cdna_mfma64,
            stream,
        )?;

        if gqa_ws_ptr != 0 {
            launch_bwd_gqa_reduce_chunked(
                api,
                m.fn_gqa_reduce,
                gqa_ws_ptr,
                dk as CUdeviceptr,
                dv as CUdeviceptr,
                cu_seqlens_k as CUdeviceptr,
                0,
                dk_stride_t as u64,
                dk_stride_h as u64,
                0,
                dv_stride_t as u64,
                dv_stride_h as u64,
                b_u32,
                msk_u32,
                nhq_u32,
                nhkv_u32,
                hd_u32,
                dt_u32,
                msk_u32,
                stream,
            )?;
        }

        launch_bwd_dq_chunked(
            api,
            fn_dq,
            dout as CUdeviceptr,
            q as CUdeviceptr,
            k as CUdeviceptr,
            v as CUdeviceptr,
            softmax_lse as CUdeviceptr,
            d_buf_ptr,
            dq as CUdeviceptr,
            cu_seqlens_q as CUdeviceptr,
            cu_seqlens_k as CUdeviceptr,
            0,
            do_stride_t as u64,
            do_stride_h as u64,
            0,
            q_stride_t as u64,
            q_stride_h as u64,
            0,
            k_stride_t as u64,
            k_stride_h as u64,
            0,
            v_stride_t as u64,
            v_stride_h as u64,
            0,
            dq_stride_t as u64,
            dq_stride_h as u64,
            b_u32,
            tq_u32,
            msq_u32,
            msk_u32,
            nhq_u32,
            nhkv_u32,
            hd_u32,
            softmax_scale,
            u32::from(is_causal != 0),
            window_left,
            window_right,
            softcap,
            dt_u32,
            msq_u32,
            tile_br,
            m.is_cdna_mfma64,
            stream,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wheel_ops::{amdaWheelFlashAttnFwd, amdaWheelFlashAttnVarlenFwd};
    use amda_compiler::{Compiler, TierPolicy};
    use amda_cuda::{cudaFree, cudaMalloc, cudaMemcpy, CudaErrorT, CudaMemcpyKind};
    use amda_elf::{parse_hsaco, IsaTarget};

    fn f32_to_f16_bits(val: f32) -> u16 {
        let b = val.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32;
        let mant = b & 0x007F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let m = mant | 0x0080_0000;
            let shift = (14 - new_exp) as u32;
            let half_bit = 1u32 << (shift - 1);
            let odd = (m >> shift) & 1;
            let rem = m & ((1u32 << shift) - 1);
            let rounded = (m >> shift) + u32::from(rem > half_bit || (rem == half_bit && odd == 1));
            return sign | (rounded as u16);
        }
        let odd = (mant >> 13) & 1;
        let rem = mant & 0x1FFF;
        let mut h = ((new_exp as u32) << 10) | (mant >> 13);
        if rem > 0x1000 || (rem == 0x1000 && odd == 1) {
            h += 1;
        }
        sign | (h as u16)
    }

    fn f16_bits_to_f64(bits: u16) -> f64 {
        f64::from(crate::f16_bits_to_f32(bits))
    }

    fn f32_to_bf16_bits(val: f32) -> u16 {
        if val.is_nan() {
            return 0x7FC0;
        }
        let b = val.to_bits();
        let lsb = (b >> 16) & 1;
        ((b.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    }

    fn bf16_bits_to_f64(bits: u16) -> f64 {
        f64::from(f32::from_bits(u32::from(bits) << 16))
    }

    fn encode_elem(v: f32, dtype: c_int) -> u16 {
        if dtype == AMDA_WHEEL_DTYPE_F16 {
            f32_to_f16_bits(v)
        } else {
            f32_to_bf16_bits(v)
        }
    }

    fn decode_elem(bits: u16, dtype: c_int) -> f64 {
        if dtype == AMDA_WHEEL_DTYPE_F16 {
            f16_bits_to_f64(bits)
        } else {
            bf16_bits_to_f64(bits)
        }
    }

    fn upload_bytes(bytes: &[u8]) -> *mut c_void {
        let mut d: *mut c_void = core::ptr::null_mut();
        assert_eq!(
            cudaMalloc(&mut d, bytes.len().max(16)),
            CudaErrorT::CudaSuccess
        );
        if !bytes.is_empty() {
            assert_eq!(
                cudaMemcpy(
                    d,
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    CudaMemcpyKind::HostToDevice
                ),
                CudaErrorT::CudaSuccess
            );
        }
        d
    }

    fn upload_u16(slice: &[u16]) -> *mut c_void {
        let bytes =
            unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * 2) };
        upload_bytes(bytes)
    }

    fn upload_i32(slice: &[i32]) -> *mut c_void {
        let bytes =
            unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * 4) };
        upload_bytes(bytes)
    }

    fn download_u16(ptr: *const c_void, len: usize) -> Vec<u16> {
        let mut out = vec![0u16; len];
        assert_eq!(
            cudaMemcpy(
                out.as_mut_ptr().cast(),
                ptr,
                len * 2,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        out
    }

    fn download_f32(ptr: *const c_void, len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        assert_eq!(
            cudaMemcpy(
                out.as_mut_ptr().cast(),
                ptr,
                len * 4,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        out
    }

    /// Exact FP64 analytical forward loss `L = sum(O * dO)` and gradients `(dQ, dK, dV, D)` for one batch sequence.
    #[allow(clippy::too_many_arguments)]
    fn fp64_reference_seq(
        q: &[f64],   // [sq, nhq, d]
        k: &[f64],   // [sk, nhkv, d]
        v: &[f64],   // [sk, nhkv, d]
        do_: &[f64], // [sq, nhq, d]
        sq: usize,
        sk: usize,
        nhq: usize,
        nhkv: usize,
        d: usize,
        scale: f64,
        is_causal: bool,
        window_left: i32,
        window_right: i32,
        softcap: f64,
    ) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let group = nhq / nhkv;
        let eff_wr = if is_causal { 0 } else { window_right };
        let mut loss = 0.0f64;
        let mut dq = vec![0.0f64; sq * nhq * d];
        let mut dk = vec![0.0f64; sk * nhkv * d];
        let mut dv = vec![0.0f64; sk * nhkv * d];
        let mut d_vec = vec![0.0f64; nhq * sq];

        for hq in 0..nhq {
            let hkv = hq / group;
            for qi in 0..sq {
                let center = (qi as i32) + (sk as i32) - (sq as i32);
                let cmin = if window_left >= 0 {
                    (center - window_left).max(0)
                } else {
                    0
                };
                let cmax = if eff_wr >= 0 {
                    (center + eff_wr).min((sk as i32) - 1)
                } else {
                    (sk as i32) - 1
                };
                if sk == 0 || cmin > cmax {
                    continue;
                }
                let j_lo = cmin as usize;
                let j_hi = cmax as usize;

                let mut scores = Vec::with_capacity(j_hi - j_lo + 1);
                let mut dscores = Vec::with_capacity(j_hi - j_lo + 1);
                let mut m_max = f64::NEG_INFINITY;
                for kj in j_lo..=j_hi {
                    let mut dot = 0.0f64;
                    for di in 0..d {
                        dot += q[(qi * nhq + hq) * d + di] * k[(kj * nhkv + hkv) * d + di];
                    }
                    let u = dot * scale;
                    let (s, ds_draw) = if softcap > 0.0 {
                        let t = (u / softcap).tanh();
                        (softcap * t, (1.0 - t * t) * scale)
                    } else {
                        (u, scale)
                    };
                    m_max = m_max.max(s);
                    scores.push(s);
                    dscores.push(ds_draw);
                }
                let exps: Vec<f64> = scores.iter().map(|&s| (s - m_max).exp()).collect();
                let sum_exp: f64 = exps.iter().sum();
                let probs: Vec<f64> = exps.iter().map(|&e| e / sum_exp).collect();

                let mut o_row = vec![0.0f64; d];
                for (idx, kj) in (j_lo..=j_hi).enumerate() {
                    let p = probs[idx];
                    for di in 0..d {
                        o_row[di] += p * v[(kj * nhkv + hkv) * d + di];
                    }
                }
                let mut di_sum = 0.0f64;
                for di in 0..d {
                    let dov = do_[(qi * nhq + hq) * d + di];
                    loss += o_row[di] * dov;
                    di_sum += o_row[di] * dov;
                }
                d_vec[hq * sq + qi] = di_sum;

                for (idx, kj) in (j_lo..=j_hi).enumerate() {
                    let p = probs[idx];
                    let mut dp = 0.0f64;
                    for di in 0..d {
                        let dov = do_[(qi * nhq + hq) * d + di];
                        dv[(kj * nhkv + hkv) * d + di] += p * dov;
                        dp += dov * v[(kj * nhkv + hkv) * d + di];
                    }
                    let ds = p * (dp - di_sum) * dscores[idx];
                    for di in 0..d {
                        dq[(qi * nhq + hq) * d + di] += ds * k[(kj * nhkv + hkv) * d + di];
                        dk[(kj * nhkv + hkv) * d + di] += ds * q[(qi * nhq + hq) * d + di];
                    }
                }
            }
        }
        (loss, dq, dk, dv, d_vec)
    }

    fn assert_grad_close(label: &str, got: &[f64], want: &[f64], atol: f64, rtol: f64) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mut dot = 0.0f64;
        let mut ng = 0.0f64;
        let mut nw = 0.0f64;
        for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g.is_finite(), "{label}[{idx}] non-finite: {g}");
            let tol = atol + rtol * w.abs();
            assert!(
                (g - w).abs() <= tol,
                "{label}[{idx}] mismatch: got {g:.6}, want {w:.6} (diff {:.6} > tol {tol:.6})",
                (g - w).abs()
            );
            dot += g * w;
            ng += g * g;
            nw += w * w;
        }
        if ng > 1e-12 && nw > 1e-12 {
            let cos = dot / (ng.sqrt() * nw.sqrt());
            assert!(
                cos > 0.998,
                "{label}: cosine similarity {cos:.6} below 0.998"
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_4d_bwd_case(
        label: &str,
        b: usize,
        sq: usize,
        sk: usize,
        nhq: usize,
        nhkv: usize,
        d: usize,
        is_causal: bool,
        window_left: i32,
        window_right: i32,
        softcap: f32,
        dtype: c_int,
        bhsd_layout: bool,
        use_cached_scratch: bool,
        check_finite_diff: bool,
    ) {
        let scale = 1.0f32 / (d as f32).sqrt();
        let nq = b * sq * nhq * d;
        let nk = b * sk * nhkv * d;

        let make_val = |seed: usize, i: usize| -> f32 {
            (((i.wrapping_mul(seed).wrapping_add(seed * 3)) % 29) as f32 - 14.0) * 0.0625
        };

        let mut q_bshd_u16 = vec![0u16; nq];
        let mut do_bshd_u16 = vec![0u16; nq];
        let mut k_bshd_u16 = vec![0u16; nk];
        let mut v_bshd_u16 = vec![0u16; nk];
        for i in 0..nq {
            q_bshd_u16[i] = encode_elem(make_val(13, i), dtype);
            do_bshd_u16[i] = encode_elem(make_val(17, i), dtype);
        }
        for i in 0..nk {
            k_bshd_u16[i] = encode_elem(make_val(7, i), dtype);
            v_bshd_u16[i] = encode_elem(make_val(11, i), dtype);
        }

        let (q_sb, q_ss, q_sh) = if bhsd_layout {
            (
                (nhq * sq * d) as c_longlong,
                d as c_longlong,
                (sq * d) as c_longlong,
            )
        } else {
            (
                (sq * nhq * d) as c_longlong,
                (nhq * d) as c_longlong,
                d as c_longlong,
            )
        };
        let (k_sb, k_ss, k_sh) = if bhsd_layout {
            (
                (nhkv * sk * d) as c_longlong,
                d as c_longlong,
                (sk * d) as c_longlong,
            )
        } else {
            (
                (sk * nhkv * d) as c_longlong,
                (nhkv * d) as c_longlong,
                d as c_longlong,
            )
        };

        let pack_4d = |src_bshd: &[u16], s_len: usize, nh: usize, sb: i64, ss: i64, sh: i64| {
            let mut buf = vec![0u16; b * s_len * nh * d];
            for bi in 0..b {
                for si in 0..s_len {
                    for hi in 0..nh {
                        let dst_base =
                            (bi as i64 * sb + si as i64 * ss + hi as i64 * sh) as usize;
                        let src_base = ((bi * s_len + si) * nh + hi) * d;
                        buf[dst_base..dst_base + d]
                            .copy_from_slice(&src_bshd[src_base..src_base + d]);
                    }
                }
            }
            buf
        };
        let unpack_4d = |src_mem: &[u16], s_len: usize, nh: usize, sb: i64, ss: i64, sh: i64| {
            let mut out = vec![0.0f64; b * s_len * nh * d];
            for bi in 0..b {
                for si in 0..s_len {
                    for hi in 0..nh {
                        let src_base =
                            (bi as i64 * sb + si as i64 * ss + hi as i64 * sh) as usize;
                        let dst_base = ((bi * s_len + si) * nh + hi) * d;
                        for di in 0..d {
                            out[dst_base + di] = decode_elem(src_mem[src_base + di], dtype);
                        }
                    }
                }
            }
            out
        };

        let h_q_mem = pack_4d(&q_bshd_u16, sq, nhq, q_sb, q_ss, q_sh);
        let h_do_mem = pack_4d(&do_bshd_u16, sq, nhq, q_sb, q_ss, q_sh);
        let h_k_mem = pack_4d(&k_bshd_u16, sk, nhkv, k_sb, k_ss, k_sh);
        let h_v_mem = pack_4d(&v_bshd_u16, sk, nhkv, k_sb, k_ss, k_sh);

        let d_q = upload_u16(&h_q_mem);
        let d_do = upload_u16(&h_do_mem);
        let d_k = upload_u16(&h_k_mem);
        let d_v = upload_u16(&h_v_mem);
        let d_o = upload_bytes(&vec![0u8; nq * 2]);
        let d_lse = upload_bytes(&vec![0u8; b * nhq * sq * 4]);
        let d_dq = upload_bytes(&vec![0xFFu8; nq * 2]);
        let d_dk = upload_bytes(&vec![0xFFu8; nk * 2]);
        let d_dv = upload_bytes(&vec![0xFFu8; nk * 2]);
        let d_sd = if use_cached_scratch {
            core::ptr::null_mut()
        } else {
            upload_bytes(&vec![0u8; b * nhq * sq * 4])
        };
        let d_dqa = if use_cached_scratch {
            core::ptr::null_mut()
        } else {
            upload_bytes(&vec![0u8; nq * 4])
        };

        assert_eq!(
            amdaWheelFlashAttnFwd(
                d_q,
                d_k,
                d_v,
                d_o,
                d_lse.cast(),
                core::ptr::null(),
                b as c_int,
                sq as c_int,
                sk as c_int,
                nhq as c_int,
                nhkv as c_int,
                d as c_int,
                q_sb,
                q_ss,
                q_sh,
                k_sb,
                k_ss,
                k_sh,
                k_sb,
                k_ss,
                k_sh,
                q_sb,
                q_ss,
                q_sh,
                0,
                scale,
                c_int::from(is_causal),
                window_left,
                window_right,
                softcap,
                dtype,
                core::ptr::null_mut(),
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS,
            "{label}: forward failed"
        );

        assert_eq!(
            amdaWheelFlashAttnBwd(
                d_do,
                d_q,
                d_k,
                d_v,
                d_o,
                d_lse.cast(),
                d_dq,
                d_dk,
                d_dv,
                d_sd.cast(),
                d_dqa.cast(),
                b as c_int,
                sq as c_int,
                sk as c_int,
                nhq as c_int,
                nhkv as c_int,
                d as c_int,
                q_sb,
                q_ss,
                q_sh,
                q_sb,
                q_ss,
                q_sh,
                k_sb,
                k_ss,
                k_sh,
                k_sb,
                k_ss,
                k_sh,
                q_sb,
                q_ss,
                q_sh,
                q_sb,
                q_ss,
                q_sh,
                k_sb,
                k_ss,
                k_sh,
                k_sb,
                k_ss,
                k_sh,
                scale,
                c_int::from(is_causal),
                window_left,
                window_right,
                softcap,
                dtype,
                core::ptr::null_mut(),
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS,
            "{label}: backward failed"
        );

        let got_dq = unpack_4d(&download_u16(d_dq, nq), sq, nhq, q_sb, q_ss, q_sh);
        let got_dk = unpack_4d(&download_u16(d_dk, nk), sk, nhkv, k_sb, k_ss, k_sh);
        let got_dv = unpack_4d(&download_u16(d_dv, nk), sk, nhkv, k_sb, k_ss, k_sh);
        let got_sd = if !d_sd.is_null() {
            Some(download_f32(d_sd, b * nhq * sq))
        } else {
            None
        };

        for p in [d_q, d_do, d_k, d_v, d_o, d_lse, d_dq, d_dk, d_dv, d_sd, d_dqa] {
            if !p.is_null() {
                let _ = cudaFree(p);
            }
        }

        let q_f64: Vec<f64> = q_bshd_u16.iter().map(|&x| decode_elem(x, dtype)).collect();
        let k_f64: Vec<f64> = k_bshd_u16.iter().map(|&x| decode_elem(x, dtype)).collect();
        let v_f64: Vec<f64> = v_bshd_u16.iter().map(|&x| decode_elem(x, dtype)).collect();
        let do_f64: Vec<f64> = do_bshd_u16.iter().map(|&x| decode_elem(x, dtype)).collect();

        let mut want_dq = Vec::with_capacity(nq);
        let mut want_dk = Vec::with_capacity(nk);
        let mut want_dv = Vec::with_capacity(nk);
        let mut want_d = Vec::with_capacity(b * nhq * sq);
        for bi in 0..b {
            let (_, dq_b, dk_b, dv_b, d_b) = fp64_reference_seq(
                &q_f64[bi * sq * nhq * d..(bi + 1) * sq * nhq * d],
                &k_f64[bi * sk * nhkv * d..(bi + 1) * sk * nhkv * d],
                &v_f64[bi * sk * nhkv * d..(bi + 1) * sk * nhkv * d],
                &do_f64[bi * sq * nhq * d..(bi + 1) * sq * nhq * d],
                sq,
                sk,
                nhq,
                nhkv,
                d,
                f64::from(scale),
                is_causal,
                window_left,
                window_right,
                f64::from(softcap),
            );
            want_dq.extend_from_slice(&dq_b);
            want_dk.extend_from_slice(&dk_b);
            want_dv.extend_from_slice(&dv_b);
            want_d.extend_from_slice(&d_b);
        }

        let (atol, rtol) = if dtype == AMDA_WHEEL_DTYPE_F16 {
            (4e-3, 1.5e-2)
        } else {
            (2.5e-2, 4e-2)
        };
        assert_grad_close(&format!("{label}:dQ"), &got_dq, &want_dq, atol, rtol);
        assert_grad_close(&format!("{label}:dK"), &got_dk, &want_dk, atol, rtol);
        assert_grad_close(&format!("{label}:dV"), &got_dv, &want_dv, atol, rtol);

        if let Some(sd) = got_sd {
            let sd_f64: Vec<f64> = sd.into_iter().map(f64::from).collect();
            assert_grad_close(&format!("{label}:D"), &sd_f64, &want_d, atol, rtol);
        }

        if check_finite_diff {
            let eps = 1e-4f64;
            let eval_loss = |qp: &[f64], kp: &[f64], vp: &[f64]| -> f64 {
                let mut total = 0.0;
                for bi in 0..b {
                    let (l, _, _, _, _) = fp64_reference_seq(
                        &qp[bi * sq * nhq * d..(bi + 1) * sq * nhq * d],
                        &kp[bi * sk * nhkv * d..(bi + 1) * sk * nhkv * d],
                        &vp[bi * sk * nhkv * d..(bi + 1) * sk * nhkv * d],
                        &do_f64[bi * sq * nhq * d..(bi + 1) * sq * nhq * d],
                        sq,
                        sk,
                        nhq,
                        nhkv,
                        d,
                        f64::from(scale),
                        is_causal,
                        window_left,
                        window_right,
                        f64::from(softcap),
                    );
                    total += l;
                }
                total
            };

            let step_q = (nq / 16).max(1);
            for idx in (0..nq).step_by(step_q) {
                let mut qp = q_f64.clone();
                qp[idx] = q_f64[idx] + eps;
                let lp = eval_loss(&qp, &k_f64, &v_f64);
                qp[idx] = q_f64[idx] - eps;
                let lm = eval_loss(&qp, &k_f64, &v_f64);
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (got_dq[idx] - num).abs() <= atol + rtol * num.abs(),
                    "{label}: finite-diff dQ[{idx}] got {:.6} vs fd {:.6}",
                    got_dq[idx],
                    num
                );
            }
            let step_k = (nk / 16).max(1);
            for idx in (0..nk).step_by(step_k) {
                let mut kp = k_f64.clone();
                kp[idx] = k_f64[idx] + eps;
                let lp = eval_loss(&q_f64, &kp, &v_f64);
                kp[idx] = k_f64[idx] - eps;
                let lm = eval_loss(&q_f64, &kp, &v_f64);
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (got_dk[idx] - num).abs() <= atol + rtol * num.abs(),
                    "{label}: finite-diff dK[{idx}] got {:.6} vs fd {:.6}",
                    got_dk[idx],
                    num
                );

                let mut vp = v_f64.clone();
                vp[idx] = v_f64[idx] + eps;
                let lpv = eval_loss(&q_f64, &k_f64, &vp);
                vp[idx] = v_f64[idx] - eps;
                let lmv = eval_loss(&q_f64, &k_f64, &vp);
                let num_v = (lpv - lmv) / (2.0 * eps);
                assert!(
                    (got_dv[idx] - num_v).abs() <= atol + rtol * num_v.abs(),
                    "{label}: finite-diff dV[{idx}] got {:.6} vs fd {:.6}",
                    got_dv[idx],
                    num_v
                );
            }
        }
    }

    #[test]
    fn fa2_bwd_fp16_and_bf16_d64_d128_d256_causal_and_noncausal() {
        let _guard = crate::tests::BLAS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        run_4d_bwd_case(
            "f16_d64_causal",
            2,
            11,
            11,
            4,
            4,
            64,
            true,
            -1,
            -1,
            0.0,
            AMDA_WHEEL_DTYPE_F16,
            false,
            false,
            true,
        );
        run_4d_bwd_case(
            "f16_d128_full_scratch",
            1,
            10,
            10,
            4,
            2,
            128,
            false,
            -1,
            -1,
            0.0,
            AMDA_WHEEL_DTYPE_F16,
            false,
            true,
            true,
        );
        run_4d_bwd_case(
            "bf16_d128_causal_gqa8x2",
            1,
            12,
            12,
            8,
            2,
            128,
            true,
            -1,
            -1,
            0.0,
            AMDA_WHEEL_DTYPE_BF16,
            false,
            true,
            false,
        );
        run_4d_bwd_case(
            "f16_d256_causal_gqa4x2",
            1,
            9,
            9,
            4,
            2,
            256,
            true,
            -1,
            -1,
            0.0,
            AMDA_WHEEL_DTYPE_F16,
            false,
            true,
            true,
        );
        run_4d_bwd_case(
            "bf16_d256_full_gqa4x2",
            1,
            9,
            9,
            4,
            2,
            256,
            false,
            -1,
            -1,
            0.0,
            AMDA_WHEEL_DTYPE_BF16,
            false,
            false,
            false,
        );
    }

    #[test]
    fn fa2_bwd_rectangular_window_softcap_masked_dim_and_bhsd_sdpa_strides() {
        let _guard = crate::tests::BLAS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        run_4d_bwd_case(
            "rect_sq7_sk13_win_softcap",
            2,
            7,
            13,
            4,
            2,
            64,
            true,
            3,
            -1,
            15.0,
            AMDA_WHEEL_DTYPE_F16,
            false,
            false,
            true,
        );
        run_4d_bwd_case(
            "rect_sq13_sk5_empty_rows",
            1,
            13,
            5,
            4,
            2,
            72,
            true,
            -1,
            -1,
            0.0,
            AMDA_WHEEL_DTYPE_F16,
            false,
            true,
            true,
        );
        run_4d_bwd_case(
            "bhsd_sdpa_window_softcap_gqa8x2",
            2,
            10,
            12,
            8,
            2,
            128,
            false,
            2,
            1,
            20.0,
            AMDA_WHEEL_DTYPE_F16,
            true,
            true,
            true,
        );
    }

    #[test]
    fn fa2_varlen_bwd_ragged_gqa_softcap_and_zero_tensors() {
        let _guard = crate::tests::BLAS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cu_q: [i32; 4] = [0, 5, 14, 18];
        let cu_k: [i32; 4] = [0, 7, 13, 21];
        let (b, tq, tk, msq, msk) = (3usize, 20usize, 23usize, 9usize, 8usize);
        let (nhq, nhkv, d) = (4usize, 2usize, 128usize);
        let scale = 1.0f32 / (d as f32).sqrt();
        let softcap = 12.0f32;
        let wl = 4i32;

        for &dtype in &[AMDA_WHEEL_DTYPE_F16, AMDA_WHEEL_DTYPE_BF16] {
            let h_q: Vec<u16> = (0..tq * nhq * d)
                .map(|i| encode_elem((((i * 13 + 5) % 23) as f32 - 11.0) * 0.0625, dtype))
                .collect();
            let h_do: Vec<u16> = (0..tq * nhq * d)
                .map(|i| encode_elem((((i * 19 + 7) % 29) as f32 - 14.0) * 0.0625, dtype))
                .collect();
            let h_k: Vec<u16> = (0..tk * nhkv * d)
                .map(|i| encode_elem((((i * 7 + 3) % 19) as f32 - 9.0) * 0.0625, dtype))
                .collect();
            let h_v: Vec<u16> = (0..tk * nhkv * d)
                .map(|i| encode_elem((((i * 11 + 1) % 17) as f32 - 8.0) * 0.0625, dtype))
                .collect();

            let d_q = upload_u16(&h_q);
            let d_do = upload_u16(&h_do);
            let d_k = upload_u16(&h_k);
            let d_v = upload_u16(&h_v);
            let d_o = upload_bytes(&vec![0u8; h_q.len() * 2]);
            let d_lse = upload_bytes(&vec![0u8; nhq * tq * 4]);
            let d_cuq = upload_i32(&cu_q);
            let d_cuk = upload_i32(&cu_k);

            let sentinel = encode_elem(1.0, dtype);
            let d_dq = upload_u16(&vec![sentinel; tq * nhq * d]);
            let d_dk = upload_u16(&vec![sentinel; tk * nhkv * d]);
            let d_dv = upload_u16(&vec![sentinel; tk * nhkv * d]);

            assert_eq!(
                amdaWheelFlashAttnVarlenFwd(
                    d_q,
                    d_k,
                    d_v,
                    d_o,
                    d_lse.cast(),
                    d_cuq.cast(),
                    d_cuk.cast(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    b as c_int,
                    tq as c_int,
                    msq as c_int,
                    nhq as c_int,
                    nhkv as c_int,
                    d as c_int,
                    1,
                    0,
                    (nhq * d) as c_longlong,
                    d as c_longlong,
                    0,
                    (nhkv * d) as c_longlong,
                    d as c_longlong,
                    0,
                    (nhkv * d) as c_longlong,
                    d as c_longlong,
                    (nhq * d) as c_longlong,
                    d as c_longlong,
                    0,
                    scale,
                    1,
                    wl,
                    -1,
                    softcap,
                    dtype,
                    core::ptr::null_mut(),
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );

            assert_eq!(
                amdaWheelFlashAttnVarlenBwd(
                    d_do,
                    d_q,
                    d_k,
                    d_v,
                    d_o,
                    d_lse.cast(),
                    d_dq,
                    d_dk,
                    d_dv,
                    d_cuq.cast(),
                    d_cuk.cast(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    b as c_int,
                    tq as c_int,
                    tk as c_int,
                    msq as c_int,
                    msk as c_int,
                    nhq as c_int,
                    nhkv as c_int,
                    d as c_int,
                    (nhq * d) as c_longlong,
                    d as c_longlong,
                    (nhq * d) as c_longlong,
                    d as c_longlong,
                    (nhkv * d) as c_longlong,
                    d as c_longlong,
                    (nhkv * d) as c_longlong,
                    d as c_longlong,
                    (nhq * d) as c_longlong,
                    d as c_longlong,
                    (nhq * d) as c_longlong,
                    d as c_longlong,
                    (nhkv * d) as c_longlong,
                    d as c_longlong,
                    (nhkv * d) as c_longlong,
                    d as c_longlong,
                    scale,
                    1,
                    1,
                    wl,
                    -1,
                    softcap,
                    dtype,
                    core::ptr::null_mut(),
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );

            let got_dq: Vec<f64> = download_u16(d_dq, tq * nhq * d)
                .into_iter()
                .map(|x| decode_elem(x, dtype))
                .collect();
            let got_dk: Vec<f64> = download_u16(d_dk, tk * nhkv * d)
                .into_iter()
                .map(|x| decode_elem(x, dtype))
                .collect();
            let got_dv: Vec<f64> = download_u16(d_dv, tk * nhkv * d)
                .into_iter()
                .map(|x| decode_elem(x, dtype))
                .collect();

            for p in [d_q, d_do, d_k, d_v, d_o, d_lse, d_cuq, d_cuk, d_dq, d_dk, d_dv] {
                let _ = cudaFree(p);
            }

            let q_f64: Vec<f64> = h_q.iter().map(|&x| decode_elem(x, dtype)).collect();
            let do_f64: Vec<f64> = h_do.iter().map(|&x| decode_elem(x, dtype)).collect();
            let k_f64: Vec<f64> = h_k.iter().map(|&x| decode_elem(x, dtype)).collect();
            let v_f64: Vec<f64> = h_v.iter().map(|&x| decode_elem(x, dtype)).collect();

            let (atol, rtol) = if dtype == AMDA_WHEEL_DTYPE_F16 {
                (4e-3, 1.5e-2)
            } else {
                (2.5e-2, 4e-2)
            };

            for bi in 0..b {
                let qs = cu_q[bi] as usize;
                let qe = cu_q[bi + 1] as usize;
                let ks = cu_k[bi] as usize;
                let ke = cu_k[bi + 1] as usize;
                let (_, w_dq, w_dk, w_dv, _) = fp64_reference_seq(
                    &q_f64[qs * nhq * d..qe * nhq * d],
                    &k_f64[ks * nhkv * d..ke * nhkv * d],
                    &v_f64[ks * nhkv * d..ke * nhkv * d],
                    &do_f64[qs * nhq * d..qe * nhq * d],
                    qe - qs,
                    ke - ks,
                    nhq,
                    nhkv,
                    d,
                    f64::from(scale),
                    true,
                    wl,
                    -1,
                    f64::from(softcap),
                );
                assert_grad_close(
                    &format!("varlen_dt{dtype}_b{bi}:dQ"),
                    &got_dq[qs * nhq * d..qe * nhq * d],
                    &w_dq,
                    atol,
                    rtol,
                );
                assert_grad_close(
                    &format!("varlen_dt{dtype}_b{bi}:dK"),
                    &got_dk[ks * nhkv * d..ke * nhkv * d],
                    &w_dk,
                    atol,
                    rtol,
                );
                assert_grad_close(
                    &format!("varlen_dt{dtype}_b{bi}:dV"),
                    &got_dv[ks * nhkv * d..ke * nhkv * d],
                    &w_dv,
                    atol,
                    rtol,
                );
            }

            assert!(
                got_dq[18 * nhq * d..].iter().all(|&v| v == 0.0),
                "varlen zero_tensors failed to zero padded dQ tail"
            );
            assert!(
                got_dk[21 * nhkv * d..].iter().all(|&v| v == 0.0),
                "varlen zero_tensors failed to zero padded dK tail"
            );
            assert!(
                got_dv[21 * nhkv * d..].iter().all(|&v| v == 0.0),
                "varlen zero_tensors failed to zero padded dV tail"
            );
        }
    }

    #[test]
    fn fa2_launch_grid_swaps_axes_only_on_cdna_mfma64() {
        assert_eq!(fa2_launch_grid(true, 16, 16, 2), (16, 2, 16));
        assert_eq!(fa2_launch_grid(true, 8, 2, 4), (2, 4, 8));
        assert_eq!(fa2_launch_grid(false, 16, 16, 2), (16, 16, 2));
        assert_eq!(fa2_launch_grid(false, 8, 2, 4), (8, 2, 4));
    }

    #[test]
    fn fa2_bwd_ptx_fallback_compiles_via_pure_rust_tier0_across_isas() {
        let compiler = Compiler::with_cache_dir(None);
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1030,
        ] {
            let art = compiler
                .compile_ptx_with_policy(fa2_bwd_ptx_source(), target, TierPolicy::ForceTier0)
                .unwrap_or_else(|e| {
                    panic!("Tier-0 native codegen failed for FA2_BWD_PTX on {target}: {e}")
                });
            let parsed = parse_hsaco(&art.hsaco).expect("valid Tier-0 HSACO");
            assert_eq!(parsed.isa, target);
            assert_eq!(parsed.kernels.len(), 4);
            for kd in &parsed.kernels {
                assert_eq!(kd.private_segment_fixed_size, 0);
                assert!(kd.group_segment_fixed_size <= 32_768);
            }
        }
    }
}
