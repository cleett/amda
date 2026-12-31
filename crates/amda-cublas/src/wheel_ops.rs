//! Clean-room GPU C-ABI operator entry points for the 3 open-source PyPI wheels that strip `+PTX`
//! solely to stay under PyPI's 100 MB wheel cap (`docs/M11_PLAN.md` §5, Issue #163):
//!
//! 1. **`flash-attn`** (`flash_attn_2_cuda*.so`):
//!    - [`amdaWheelFlashAttnFwd`] (`fwd`)
//!    - [`amdaWheelFlashAttnVarlenFwd`] (`varlen_fwd`)
//!    - [`amdaWheelFlashAttnKvcacheFwd`] (`fwd_kvcache`)
//! 2. **`vllm._C`** (`vllm/_C*.so` / `torch.ops._C`):
//!    - [`amdaVllmRmsNorm`] (`rms_norm`)
//!    - [`amdaVllmFusedAddRmsNorm`] (`fused_add_rms_norm`)
//!    - [`amdaVllmRotaryEmbedding`] (`rotary_embedding`)
//!    - [`amdaVllmSiluAndMul`] (`silu_and_mul`)
//!    - [`amdaVllmReshapeAndCacheFlash`] (`reshape_and_cache_flash`)
//! 3. **`bitsandbytes`** (`libbitsandbytes_cuda*.so`):
//!    - [`amdaBnbDequantizeBlockwise`] (`dequantize_blockwise` / `dequantize_4bit` NF4, FP4, & 8-bit)
//!    - [`amdaBnbIgemmLt`] (`igemmlt` via hardware `dp4a.s32.s32` INT8 GEMM)
//!    - [`amdaBnbGetColRowStats`] & [`amdaBnbDequantMmInt32Fp16`] (`cget_col_row_stats` / `cdequant_mm_int32_fp16`)
//!    - Plus direct `bitsandbytes` `ctypes` C-ABI symbol aliases (`cdequantize_blockwise_*`, `cget_col_row_stats`, `cdequant_mm_int32_fp16`).
//!
//! All dispatches enqueue directly onto the caller's `CUstream` without host synchronization or
//! workspace allocations, preserving `torch.cuda.CUDAGraph` capture and replay compatibility.

use crate::aten_blas::{launch_int8_dp4a_kernel, Int8GemmScalars};
use crate::{
    blas_try, resolve_cuda_api, CUcontext, CUdeviceptr, CUfunction, CUmodule, CUstream,
    CudaDispatchTable, CudaStreamT, CublasOperationT, CublasStatusT, CUDA_SUCCESS,
};
use core::ffi::{c_float, c_int, c_longlong, c_void};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Element data type selector shared across `amdaVllm*`, `amdaWheelFlashAttn*`, and `amdaBnb*`.
pub const AMDA_WHEEL_DTYPE_F16: c_int = 0;
pub const AMDA_WHEEL_DTYPE_BF16: c_int = 1;
pub const AMDA_WHEEL_DTYPE_F32: c_int = 2;
pub const AMDA_WHEEL_DTYPE_FP8_E4M3: c_int = 3;

/// Quantization codebook mode for [`amdaBnbDequantizeBlockwise`].
pub const AMDA_BNB_QUANT_8BIT: c_int = 0;
pub const AMDA_BNB_QUANT_NF4: c_int = 1;
pub const AMDA_BNB_QUANT_FP4: c_int = 2;

/// Scale tensor broadcast mode for [`amda_wheel_scaled_mm_fp8`].
pub const AMDA_FP8_SCALE_TENSOR: c_int = 0;
pub const AMDA_FP8_SCALE_ROW_OR_COL: c_int = 1;
pub const AMDA_FP8_SCALE_BATCH: c_int = 2;

const MAX_MOE_ALIGN_EXPERTS: c_int = 512;

const MAX_GRID_Z_U32: u32 = 65_535;

#[inline]
fn valid_float_dtype(dt: c_int) -> bool {
    matches!(
        dt,
        AMDA_WHEEL_DTYPE_F16 | AMDA_WHEEL_DTYPE_BF16 | AMDA_WHEEL_DTYPE_F32
    )
}

#[inline]
fn valid_fa_dtype(dt: c_int) -> bool {
    matches!(dt, AMDA_WHEEL_DTYPE_F16 | AMDA_WHEEL_DTYPE_BF16)
}

/// Multi-entry PTX module implementing GPU-stream kernels for `vllm._C`, `flash-attn`, and `bitsandbytes`.
const WHEEL_SHIM_KERNELS_PTX: &str = concat!(
    r#"
    .version 7.8
    .target sm_80
    .address_size 64

    // =========================================================================
    // 1. vllm._C: rms_norm (1 block of 256 threads per token row)
    // =========================================================================
    .visible .entry amda_wheel_rms_norm(
        .param .u64 out_ptr,
        .param .u64 in_ptr,
        .param .u64 w_ptr,
        .param .u32 hidden_size,
        .param .u64 in_row_stride,
        .param .u64 out_row_stride,
        .param .f32 eps,
        .param .u32 dtype
    )
    {
        .shared .align 4 .b8 s_rms[1024];
        .reg .pred %p<8>;
        .reg .b16 %h<4>;
        .reg .f32 %f<12>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<20>;

        ld.param.u64 %rd1, [out_ptr];
        ld.param.u64 %rd2, [in_ptr];
        ld.param.u64 %rd3, [w_ptr];
        ld.param.u32 %r1, [hidden_size];
        ld.param.u64 %rd4, [in_row_stride];
        ld.param.u64 %rd5, [out_row_stride];
        ld.param.f32 %f1, [eps];
        ld.param.u32 %r2, [dtype];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;

        mov.u32 %r3, %ctaid.x;
        mov.u32 %r4, %tid.x;
        cvt.u64.u32 %rd6, %r3;
        mul.lo.u64 %rd7, %rd6, %rd4;
        mul.lo.u64 %rd8, %rd6, %rd5;

        setp.eq.u32 %p1, %r2, 0;
        setp.eq.u32 %p2, %r2, 1;

        mov.f32 %f2, 0f00000000;
        mov.u32 %r5, %r4;

    $L_RMS_ACC:
        setp.ge.u32 %p3, %r5, %r1;
        @%p3 bra $L_RMS_RED;
        cvt.u64.u32 %rd9, %r5;
        add.u64 %rd10, %rd7, %rd9;
        @%p1 bra $L_RMS_LD_F16;
        @%p2 bra $L_RMS_LD_BF16;
        shl.b64 %rd11, %rd10, 2;
        add.u64 %rd11, %rd2, %rd11;
        ld.global.f32 %f3, [%rd11];
        bra $L_RMS_LD_DONE;
    $L_RMS_LD_F16:
        shl.b64 %rd11, %rd10, 1;
        add.u64 %rd11, %rd2, %rd11;
        ld.global.f16 %h0, [%rd11];
        cvt.f32.f16 %f3, %h0;
        bra $L_RMS_LD_DONE;
    $L_RMS_LD_BF16:
        shl.b64 %rd11, %rd10, 1;
        add.u64 %rd11, %rd2, %rd11;
        ld.global.bf16 %h0, [%rd11];
        cvt.f32.bf16 %f3, %h0;
    $L_RMS_LD_DONE:
        fma.rn.f32 %f2, %f3, %f3, %f2;
        add.u32 %r5, %r5, 256;
        bra $L_RMS_ACC;

    $L_RMS_RED:
        mov.u32 %r6, s_rms;
        shl.b32 %r7, %r4, 2;
        add.u32 %r8, %r6, %r7;
        st.shared.f32 [%r8], %f2;
        bar.sync 0;

        mov.u32 %r9, 128;
    $L_RMS_TREE:
        setp.eq.u32 %p4, %r9, 0;
        @%p4 bra $L_RMS_INV;
        setp.lt.u32 %p5, %r4, %r9;
        @!%p5 bra $L_RMS_SYNC;
        shl.b32 %r10, %r9, 2;
        add.u32 %r10, %r8, %r10;
        ld.shared.f32 %f4, [%r8];
        ld.shared.f32 %f5, [%r10];
        add.f32 %f4, %f4, %f5;
        st.shared.f32 [%r8], %f4;
    $L_RMS_SYNC:
        bar.sync 0;
        shr.u32 %r9, %r9, 1;
        bra $L_RMS_TREE;

    $L_RMS_INV:
        setp.eq.u32 %p5, %r4, 0;
        @!%p5 bra $L_RMS_BCAST;
        ld.shared.f32 %f4, [%r6];
        cvt.rn.f32.u32 %f5, %r1;
        div.rn.f32 %f4, %f4, %f5;
        add.f32 %f4, %f4, %f1;
        rsqrt.approx.f32 %f4, %f4;
        st.shared.f32 [%r6], %f4;
    $L_RMS_BCAST:
        bar.sync 0;
        ld.shared.f32 %f6, [%r6];

        mov.u32 %r5, %r4;
    $L_RMS_OUT:
        setp.ge.u32 %p3, %r5, %r1;
        @%p3 bra $L_RMS_EXIT;
        cvt.u64.u32 %rd9, %r5;
        add.u64 %rd10, %rd7, %rd9;
        add.u64 %rd12, %rd8, %rd9;
        @%p1 bra $L_RMS_OUT_F16;
        @%p2 bra $L_RMS_OUT_BF16;
        shl.b64 %rd11, %rd10, 2;
        add.u64 %rd11, %rd2, %rd11;
        ld.global.f32 %f3, [%rd11];
        shl.b64 %rd13, %rd9, 2;
        add.u64 %rd13, %rd3, %rd13;
        ld.global.f32 %f7, [%rd13];
        mul.f32 %f8, %f3, %f6;
        mul.f32 %f8, %f8, %f7;
        shl.b64 %rd14, %rd12, 2;
        add.u64 %rd14, %rd1, %rd14;
        st.global.f32 [%rd14], %f8;
        bra $L_RMS_NEXT;
    $L_RMS_OUT_F16:
        shl.b64 %rd11, %rd10, 1;
        add.u64 %rd11, %rd2, %rd11;
        ld.global.f16 %h0, [%rd11];
        cvt.f32.f16 %f3, %h0;
        shl.b64 %rd13, %rd9, 1;
        add.u64 %rd13, %rd3, %rd13;
        ld.global.f16 %h1, [%rd13];
        cvt.f32.f16 %f7, %h1;
        mul.f32 %f8, %f3, %f6;
        mul.f32 %f8, %f8, %f7;
        cvt.rn.f16.f32 %h2, %f8;
        shl.b64 %rd14, %rd12, 1;
        add.u64 %rd14, %rd1, %rd14;
        st.global.f16 [%rd14], %h2;
        bra $L_RMS_NEXT;
    $L_RMS_OUT_BF16:
        shl.b64 %rd11, %rd10, 1;
        add.u64 %rd11, %rd2, %rd11;
        ld.global.bf16 %h0, [%rd11];
        cvt.f32.bf16 %f3, %h0;
        shl.b64 %rd13, %rd9, 1;
        add.u64 %rd13, %rd3, %rd13;
        ld.global.bf16 %h1, [%rd13];
        cvt.f32.bf16 %f7, %h1;
        mul.f32 %f8, %f3, %f6;
        mul.f32 %f8, %f8, %f7;
        cvt.rn.bf16.f32 %h2, %f8;
        shl.b64 %rd14, %rd12, 1;
        add.u64 %rd14, %rd1, %rd14;
        st.global.bf16 [%rd14], %h2;
    $L_RMS_NEXT:
        add.u32 %r5, %r5, 256;
        bra $L_RMS_OUT;

    $L_RMS_EXIT:
        ret;
    }

    // =========================================================================
    // 2. vllm._C: fused_add_rms_norm (in-place residual += input; input = norm(residual) * w)
    // =========================================================================
    .visible .entry amda_wheel_fused_add_rms_norm(
        .param .u64 in_ptr,
        .param .u64 res_ptr,
        .param .u64 w_ptr,
        .param .u32 hidden_size,
        .param .u64 in_row_stride,
        .param .u64 res_row_stride,
        .param .f32 eps,
        .param .u32 dtype
    )
    {
        .shared .align 4 .b8 s_arms[1024];
        .reg .pred %p<8>;
        .reg .b16 %h<4>;
        .reg .f32 %f<12>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<20>;

        ld.param.u64 %rd1, [in_ptr];
        ld.param.u64 %rd2, [res_ptr];
        ld.param.u64 %rd3, [w_ptr];
        ld.param.u32 %r1, [hidden_size];
        ld.param.u64 %rd4, [in_row_stride];
        ld.param.u64 %rd5, [res_row_stride];
        ld.param.f32 %f1, [eps];
        ld.param.u32 %r2, [dtype];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;

        mov.u32 %r3, %ctaid.x;
        mov.u32 %r4, %tid.x;
        cvt.u64.u32 %rd6, %r3;
        mul.lo.u64 %rd7, %rd6, %rd4;
        mul.lo.u64 %rd8, %rd6, %rd5;

        setp.eq.u32 %p1, %r2, 0;
        setp.eq.u32 %p2, %r2, 1;

        mov.f32 %f2, 0f00000000;
        mov.u32 %r5, %r4;

    $L_ARMS_ACC:
        setp.ge.u32 %p3, %r5, %r1;
        @%p3 bra $L_ARMS_RED;
        cvt.u64.u32 %rd9, %r5;
        add.u64 %rd10, %rd7, %rd9;
        add.u64 %rd12, %rd8, %rd9;
        @%p1 bra $L_ARMS_LD_F16;
        @%p2 bra $L_ARMS_LD_BF16;
        shl.b64 %rd11, %rd10, 2;
        add.u64 %rd11, %rd1, %rd11;
        ld.global.f32 %f3, [%rd11];
        shl.b64 %rd14, %rd12, 2;
        add.u64 %rd14, %rd2, %rd14;
        ld.global.f32 %f4, [%rd14];
        add.f32 %f5, %f3, %f4;
        st.global.f32 [%rd14], %f5;
        bra $L_ARMS_LD_DONE;
    $L_ARMS_LD_F16:
        shl.b64 %rd11, %rd10, 1;
        add.u64 %rd11, %rd1, %rd11;
        ld.global.f16 %h0, [%rd11];
        cvt.f32.f16 %f3, %h0;
        shl.b64 %rd14, %rd12, 1;
        add.u64 %rd14, %rd2, %rd14;
        ld.global.f16 %h1, [%rd14];
        cvt.f32.f16 %f4, %h1;
        add.f32 %f5, %f3, %f4;
        cvt.rn.f16.f32 %h2, %f5;
        st.global.f16 [%rd14], %h2;
        cvt.f32.f16 %f5, %h2;
        bra $L_ARMS_LD_DONE;
    $L_ARMS_LD_BF16:
        shl.b64 %rd11, %rd10, 1;
        add.u64 %rd11, %rd1, %rd11;
        ld.global.bf16 %h0, [%rd11];
        cvt.f32.bf16 %f3, %h0;
        shl.b64 %rd14, %rd12, 1;
        add.u64 %rd14, %rd2, %rd14;
        ld.global.bf16 %h1, [%rd14];
        cvt.f32.bf16 %f4, %h1;
        add.f32 %f5, %f3, %f4;
        cvt.rn.bf16.f32 %h2, %f5;
        st.global.bf16 [%rd14], %h2;
        cvt.f32.bf16 %f5, %h2;
    $L_ARMS_LD_DONE:
        fma.rn.f32 %f2, %f5, %f5, %f2;
        add.u32 %r5, %r5, 256;
        bra $L_ARMS_ACC;

    $L_ARMS_RED:
        mov.u32 %r6, s_arms;
        shl.b32 %r7, %r4, 2;
        add.u32 %r8, %r6, %r7;
        st.shared.f32 [%r8], %f2;
        bar.sync 0;

        mov.u32 %r9, 128;
    $L_ARMS_TREE:
        setp.eq.u32 %p4, %r9, 0;
        @%p4 bra $L_ARMS_INV;
        setp.lt.u32 %p5, %r4, %r9;
        @!%p5 bra $L_ARMS_SYNC;
        shl.b32 %r10, %r9, 2;
        add.u32 %r10, %r8, %r10;
        ld.shared.f32 %f4, [%r8];
        ld.shared.f32 %f5, [%r10];
        add.f32 %f4, %f4, %f5;
        st.shared.f32 [%r8], %f4;
    $L_ARMS_SYNC:
        bar.sync 0;
        shr.u32 %r9, %r9, 1;
        bra $L_ARMS_TREE;

    $L_ARMS_INV:
        setp.eq.u32 %p5, %r4, 0;
        @!%p5 bra $L_ARMS_BCAST;
        ld.shared.f32 %f4, [%r6];
        cvt.rn.f32.u32 %f5, %r1;
        div.rn.f32 %f4, %f4, %f5;
        add.f32 %f4, %f4, %f1;
        rsqrt.approx.f32 %f4, %f4;
        st.shared.f32 [%r6], %f4;
    $L_ARMS_BCAST:
        bar.sync 0;
        ld.shared.f32 %f6, [%r6];

        mov.u32 %r5, %r4;
    $L_ARMS_OUT:
        setp.ge.u32 %p3, %r5, %r1;
        @%p3 bra $L_ARMS_EXIT;
        cvt.u64.u32 %rd9, %r5;
        add.u64 %rd10, %rd7, %rd9;
        add.u64 %rd12, %rd8, %rd9;
        @%p1 bra $L_ARMS_OUT_F16;
        @%p2 bra $L_ARMS_OUT_BF16;
        shl.b64 %rd14, %rd12, 2;
        add.u64 %rd14, %rd2, %rd14;
        ld.global.f32 %f3, [%rd14];
        shl.b64 %rd13, %rd9, 2;
        add.u64 %rd13, %rd3, %rd13;
        ld.global.f32 %f7, [%rd13];
        mul.f32 %f8, %f3, %f6;
        mul.f32 %f8, %f8, %f7;
        shl.b64 %rd11, %rd10, 2;
        add.u64 %rd11, %rd1, %rd11;
        st.global.f32 [%rd11], %f8;
        bra $L_ARMS_NEXT;
    $L_ARMS_OUT_F16:
        shl.b64 %rd14, %rd12, 1;
        add.u64 %rd14, %rd2, %rd14;
        ld.global.f16 %h0, [%rd14];
        cvt.f32.f16 %f3, %h0;
        shl.b64 %rd13, %rd9, 1;
        add.u64 %rd13, %rd3, %rd13;
        ld.global.f16 %h1, [%rd13];
        cvt.f32.f16 %f7, %h1;
        mul.f32 %f8, %f3, %f6;
        mul.f32 %f8, %f8, %f7;
        cvt.rn.f16.f32 %h2, %f8;
        shl.b64 %rd11, %rd10, 1;
        add.u64 %rd11, %rd1, %rd11;
        st.global.f16 [%rd11], %h2;
        bra $L_ARMS_NEXT;
    $L_ARMS_OUT_BF16:
        shl.b64 %rd14, %rd12, 1;
        add.u64 %rd14, %rd2, %rd14;
        ld.global.bf16 %h0, [%rd14];
        cvt.f32.bf16 %f3, %h0;
        shl.b64 %rd13, %rd9, 1;
        add.u64 %rd13, %rd3, %rd13;
        ld.global.bf16 %h1, [%rd13];
        cvt.f32.bf16 %f7, %h1;
        mul.f32 %f8, %f3, %f6;
        mul.f32 %f8, %f8, %f7;
        cvt.rn.bf16.f32 %h2, %f8;
        shl.b64 %rd11, %rd10, 1;
        add.u64 %rd11, %rd1, %rd11;
        st.global.bf16 [%rd11], %h2;
    $L_ARMS_NEXT:
        add.u32 %r5, %r5, 256;
        bra $L_ARMS_OUT;

    $L_ARMS_EXIT:
        ret;
    }

    // =========================================================================
    // 3. vllm._C: rotary_embedding (in-place NeoX or GPT-J RoPE, arbitrary Q/K strides)
    // =========================================================================
    .visible .entry amda_wheel_rotary_embedding(
        .param .u64 pos_ptr,
        .param .u64 q_ptr,
        .param .u64 k_ptr,
        .param .u64 cache_ptr,
        .param .u32 num_heads,
        .param .u32 num_kv_heads,
        .param .u32 embed_dim,
        .param .u32 rot_dim,
        .param .u64 q_tok_stride,
        .param .u64 q_head_stride,
        .param .u64 k_tok_stride,
        .param .u64 k_head_stride,
        .param .u32 max_pos,
        .param .u32 is_neox,
        .param .u32 pos_is_i64,
        .param .u32 dtype,
        .param .u32 cache_dtype
    )
    {
        .reg .pred %p<12>;
        .reg .b16 %h<6>;
        .reg .f32 %f<12>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [pos_ptr];
        ld.param.u64 %rd2, [q_ptr];
        ld.param.u64 %rd3, [k_ptr];
        ld.param.u64 %rd4, [cache_ptr];
        ld.param.u32 %r1, [num_heads];
        ld.param.u32 %r2, [num_kv_heads];
        ld.param.u32 %r3, [embed_dim];
        ld.param.u32 %r4, [rot_dim];
        ld.param.u64 %rd5, [q_tok_stride];
        ld.param.u64 %rd6, [q_head_stride];
        ld.param.u64 %rd7, [k_tok_stride];
        ld.param.u64 %rd8, [k_head_stride];
        ld.param.u32 %r5, [max_pos];
        ld.param.u32 %r6, [is_neox];
        ld.param.u32 %r7, [pos_is_i64];
        ld.param.u32 %r8, [dtype];
        ld.param.u32 %r9, [cache_dtype];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        setp.ne.u64 %p1, %rd3, 0;
        @%p1 cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;

        mov.u32 %r10, %ctaid.x;
        mov.u32 %r11, %tid.x;
        cvt.u64.u32 %rd9, %r10;

        setp.ne.u32 %p2, %r7, 0;
        @!%p2 bra $L_ROPE_POS32;
        shl.b64 %rd10, %rd9, 3;
        add.u64 %rd10, %rd1, %rd10;
        ld.global.u64 %rd11, [%rd10];
        cvt.u32.u64 %r12, %rd11;
        bra $L_ROPE_POS_DONE;
    $L_ROPE_POS32:
        shl.b64 %rd10, %rd9, 2;
        add.u64 %rd10, %rd1, %rd10;
        ld.global.u32 %r12, [%rd10];
    $L_ROPE_POS_DONE:
        setp.ge.u32 %p3, %r12, %r5;
        @!%p3 bra $L_ROPE_POS_OK;
        sub.u32 %r12, %r5, 1;
    $L_ROPE_POS_OK:
        mul.wide.u32 %rd12, %r12, %r4;

        add.u32 %r13, %r1, %r2;
        mul.lo.u32 %r14, %r13, %r3;

        setp.ne.u32 %p4, %r6, 0;
        setp.eq.u32 %p5, %r8, 0;
        setp.eq.u32 %p6, %r8, 1;
        setp.eq.u32 %p7, %r9, 0;
        setp.eq.u32 %p8, %r9, 1;

        mov.u32 %r15, %r11;
    $L_ROPE_LOOP:
        setp.ge.u32 %p9, %r15, %r14;
        @%p9 bra $L_ROPE_EXIT;

        div.u32 %r16, %r15, %r3;
        rem.u32 %r17, %r15, %r3;

        // Load cos and sin from cache_ptr[pos * rot_dim + pair_i / (pair_i + embed_dim)]
        cvt.u64.u32 %rd13, %r17;
        add.u64 %rd14, %rd12, %rd13;
        add.u32 %r18, %r17, %r3;
        cvt.u64.u32 %rd15, %r18;
        add.u64 %rd15, %rd12, %rd15;

        @%p7 bra $L_ROPE_CACHE_F16;
        @%p8 bra $L_ROPE_CACHE_BF16;
        shl.b64 %rd16, %rd14, 2;
        add.u64 %rd16, %rd4, %rd16;
        ld.global.f32 %f1, [%rd16];
        shl.b64 %rd17, %rd15, 2;
        add.u64 %rd17, %rd4, %rd17;
        ld.global.f32 %f2, [%rd17];
        bra $L_ROPE_CACHE_DONE;
    $L_ROPE_CACHE_F16:
        shl.b64 %rd16, %rd14, 1;
        add.u64 %rd16, %rd4, %rd16;
        ld.global.f16 %h0, [%rd16];
        cvt.f32.f16 %f1, %h0;
        shl.b64 %rd17, %rd15, 1;
        add.u64 %rd17, %rd4, %rd17;
        ld.global.f16 %h1, [%rd17];
        cvt.f32.f16 %f2, %h1;
        bra $L_ROPE_CACHE_DONE;
    $L_ROPE_CACHE_BF16:
        shl.b64 %rd16, %rd14, 1;
        add.u64 %rd16, %rd4, %rd16;
        ld.global.bf16 %h0, [%rd16];
        cvt.f32.bf16 %f1, %h0;
        shl.b64 %rd17, %rd15, 1;
        add.u64 %rd17, %rd4, %rd17;
        ld.global.bf16 %h1, [%rd17];
        cvt.f32.bf16 %f2, %h1;
    $L_ROPE_CACHE_DONE:

        // Compute base pointer and element offset for Q or K head
        setp.lt.u32 %p10, %r16, %r1;
        @!%p10 bra $L_ROPE_IS_K;
        cvt.u64.u32 %rd18, %r16;
        mul.lo.u64 %rd19, %rd9, %rd5;
        mul.lo.u64 %rd20, %rd18, %rd6;
        add.u64 %rd19, %rd19, %rd20;
        mov.u64 %rd21, %rd2;
        bra $L_ROPE_PAIR_OFF;
    $L_ROPE_IS_K:
        @!%p1 bra $L_ROPE_NEXT;
        sub.u32 %r19, %r16, %r1;
        cvt.u64.u32 %rd18, %r19;
        mul.lo.u64 %rd19, %rd9, %rd7;
        mul.lo.u64 %rd20, %rd18, %rd8;
        add.u64 %rd19, %rd19, %rd20;
        mov.u64 %rd21, %rd3;

    $L_ROPE_PAIR_OFF:
        @!%p4 bra $L_ROPE_GPTJ;
        mov.u32 %r20, %r17;
        add.u32 %r21, %r17, %r3;
        bra $L_ROPE_RW;
    $L_ROPE_GPTJ:
        shl.b32 %r20, %r17, 1;
        add.u32 %r21, %r20, 1;

    $L_ROPE_RW:
        cvt.u64.u32 %rd22, %r20;
        cvt.u64.u32 %rd23, %r21;
        add.u64 %rd22, %rd19, %rd22;
        add.u64 %rd23, %rd19, %rd23;

        @%p5 bra $L_ROPE_RW_F16;
        @%p6 bra $L_ROPE_RW_BF16;
        shl.b64 %rd24, %rd22, 2;
        add.u64 %rd24, %rd21, %rd24;
        shl.b64 %rd25, %rd23, 2;
        add.u64 %rd25, %rd21, %rd25;
        ld.global.f32 %f3, [%rd24];
        ld.global.f32 %f4, [%rd25];
        mul.f32 %f5, %f3, %f1;
        mul.f32 %f6, %f4, %f2;
        sub.f32 %f5, %f5, %f6;
        mul.f32 %f7, %f4, %f1;
        fma.rn.f32 %f7, %f3, %f2, %f7;
        st.global.f32 [%rd24], %f5;
        st.global.f32 [%rd25], %f7;
        bra $L_ROPE_NEXT;
    $L_ROPE_RW_F16:
        shl.b64 %rd24, %rd22, 1;
        add.u64 %rd24, %rd21, %rd24;
        shl.b64 %rd25, %rd23, 1;
        add.u64 %rd25, %rd21, %rd25;
        ld.global.f16 %h2, [%rd24];
        ld.global.f16 %h3, [%rd25];
        cvt.f32.f16 %f3, %h2;
        cvt.f32.f16 %f4, %h3;
        mul.f32 %f5, %f3, %f1;
        mul.f32 %f6, %f4, %f2;
        sub.f32 %f5, %f5, %f6;
        mul.f32 %f7, %f4, %f1;
        fma.rn.f32 %f7, %f3, %f2, %f7;
        cvt.rn.f16.f32 %h4, %f5;
        cvt.rn.f16.f32 %h5, %f7;
        st.global.f16 [%rd24], %h4;
        st.global.f16 [%rd25], %h5;
        bra $L_ROPE_NEXT;
    $L_ROPE_RW_BF16:
        shl.b64 %rd24, %rd22, 1;
        add.u64 %rd24, %rd21, %rd24;
        shl.b64 %rd25, %rd23, 1;
        add.u64 %rd25, %rd21, %rd25;
        ld.global.bf16 %h2, [%rd24];
        ld.global.bf16 %h3, [%rd25];
        cvt.f32.bf16 %f3, %h2;
        cvt.f32.bf16 %f4, %h3;
        mul.f32 %f5, %f3, %f1;
        mul.f32 %f6, %f4, %f2;
        sub.f32 %f5, %f5, %f6;
        mul.f32 %f7, %f4, %f1;
        fma.rn.f32 %f7, %f3, %f2, %f7;
        cvt.rn.bf16.f32 %h4, %f5;
        cvt.rn.bf16.f32 %h5, %f7;
        st.global.bf16 [%rd24], %h4;
        st.global.bf16 [%rd25], %h5;

    $L_ROPE_NEXT:
        add.u32 %r15, %r15, 256;
        bra $L_ROPE_LOOP;

    $L_ROPE_EXIT:
        ret;
    }

    // =========================================================================
    // 4. vllm._C: silu_and_mul (out[t, j] = silu(in[t, j]) * in[t, d + j])
    // =========================================================================
    .visible .entry amda_wheel_silu_and_mul(
        .param .u64 out_ptr,
        .param .u64 in_ptr,
        .param .u32 num_tokens,
        .param .u32 d,
        .param .u64 in_row_stride,
        .param .u64 out_row_stride,
        .param .u32 dtype
    )
    {
        .reg .pred %p<5>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<10>;
        .reg .b64 %rd<16>;

        ld.param.u64 %rd1, [out_ptr];
        ld.param.u64 %rd2, [in_ptr];
        ld.param.u32 %r1, [num_tokens];
        ld.param.u32 %r2, [d];
        ld.param.u64 %rd3, [in_row_stride];
        ld.param.u64 %rd4, [out_row_stride];
        ld.param.u32 %r3, [dtype];

        mov.u32 %r4, %ctaid.x;
        mov.u32 %r5, %tid.x;
        mad.lo.u32 %r6, %r4, 256, %r5;
        mul.lo.u32 %r7, %r1, %r2;
        setp.ge.u32 %p1, %r6, %r7;
        @%p1 bra $L_SILU_EXIT;

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;

        div.u32 %r8, %r6, %r2;
        rem.u32 %r9, %r6, %r2;
        cvt.u64.u32 %rd5, %r8;
        cvt.u64.u32 %rd6, %r9;
        cvt.u64.u32 %rd7, %r2;

        mul.lo.u64 %rd8, %rd5, %rd3;
        add.u64 %rd9, %rd8, %rd6;
        add.u64 %rd10, %rd9, %rd7;
        mul.lo.u64 %rd11, %rd5, %rd4;
        add.u64 %rd11, %rd11, %rd6;

        setp.eq.u32 %p2, %r3, 0;
        setp.eq.u32 %p3, %r3, 1;
        @%p2 bra $L_SILU_F16;
        @%p3 bra $L_SILU_BF16;

        shl.b64 %rd12, %rd9, 2;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f32 %f1, [%rd12];
        shl.b64 %rd13, %rd10, 2;
        add.u64 %rd13, %rd2, %rd13;
        ld.global.f32 %f2, [%rd13];
        neg.f32 %f3, %f1;
        mul.f32 %f3, %f3, 0f3FB8AA3B;
        ex2.approx.f32 %f3, %f3;
        add.f32 %f3, %f3, 0f3F800000;
        div.rn.f32 %f4, %f1, %f3;
        mul.f32 %f5, %f4, %f2;
        shl.b64 %rd14, %rd11, 2;
        add.u64 %rd14, %rd1, %rd14;
        st.global.f32 [%rd14], %f5;
        bra $L_SILU_EXIT;

    $L_SILU_F16:
        shl.b64 %rd12, %rd9, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f16 %h0, [%rd12];
        cvt.f32.f16 %f1, %h0;
        shl.b64 %rd13, %rd10, 1;
        add.u64 %rd13, %rd2, %rd13;
        ld.global.f16 %h1, [%rd13];
        cvt.f32.f16 %f2, %h1;
        neg.f32 %f3, %f1;
        mul.f32 %f3, %f3, 0f3FB8AA3B;
        ex2.approx.f32 %f3, %f3;
        add.f32 %f3, %f3, 0f3F800000;
        div.rn.f32 %f4, %f1, %f3;
        mul.f32 %f5, %f4, %f2;
        cvt.rn.f16.f32 %h2, %f5;
        shl.b64 %rd14, %rd11, 1;
        add.u64 %rd14, %rd1, %rd14;
        st.global.f16 [%rd14], %h2;
        bra $L_SILU_EXIT;

    $L_SILU_BF16:
        shl.b64 %rd12, %rd9, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.bf16 %h0, [%rd12];
        cvt.f32.bf16 %f1, %h0;
        shl.b64 %rd13, %rd10, 1;
        add.u64 %rd13, %rd2, %rd13;
        ld.global.bf16 %h1, [%rd13];
        cvt.f32.bf16 %f2, %h1;
        neg.f32 %f3, %f1;
        mul.f32 %f3, %f3, 0f3FB8AA3B;
        ex2.approx.f32 %f3, %f3;
        add.f32 %f3, %f3, 0f3F800000;
        div.rn.f32 %f4, %f1, %f3;
        mul.f32 %f5, %f4, %f2;
        cvt.rn.bf16.f32 %h2, %f5;
        shl.b64 %rd14, %rd11, 1;
        add.u64 %rd14, %rd1, %rd14;
        st.global.bf16 [%rd14], %h2;

    $L_SILU_EXIT:
        ret;
    }

    // =========================================================================
    // 5. vllm._C: reshape_and_cache_flash (strided QKV view -> paged KV cache, F16/BF16/F32/FP8)
    // =========================================================================
    .visible .entry amda_wheel_reshape_and_cache_flash(
        .param .u64 k_ptr,
        .param .u64 v_ptr,
        .param .u64 kc_ptr,
        .param .u64 vc_ptr,
        .param .u64 slot_ptr,
        .param .u64 k_scale_ptr,
        .param .u64 v_scale_ptr,
        .param .u32 num_kv_heads,
        .param .u32 head_size,
        .param .u32 num_blocks,
        .param .u32 block_size,
        .param .u64 k_tok_stride,
        .param .u64 k_head_stride,
        .param .u64 v_tok_stride,
        .param .u64 v_head_stride,
        .param .u64 kc_blk_stride,
        .param .u64 kc_pos_stride,
        .param .u64 kc_head_stride,
        .param .u32 slot_is_i64,
        .param .u32 src_dtype,
        .param .u32 cache_dtype
    )
    {
        .reg .pred %p<12>;
        .reg .b16 %h<4>;
        .reg .f32 %f<10>;
        .reg .s32 %s<4>;
        .reg .s64 %sd<4>;
        .reg .b32 %r<26>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [k_ptr];
        ld.param.u64 %rd2, [v_ptr];
        ld.param.u64 %rd3, [kc_ptr];
        ld.param.u64 %rd4, [vc_ptr];
        ld.param.u64 %rd5, [slot_ptr];
        ld.param.u64 %rd6, [k_scale_ptr];
        ld.param.u64 %rd7, [v_scale_ptr];
        ld.param.u32 %r1, [num_kv_heads];
        ld.param.u32 %r2, [head_size];
        ld.param.u32 %r3, [num_blocks];
        ld.param.u32 %r4, [block_size];
        ld.param.u64 %rd8, [k_tok_stride];
        ld.param.u64 %rd9, [k_head_stride];
        ld.param.u64 %rd10, [v_tok_stride];
        ld.param.u64 %rd11, [v_head_stride];
        ld.param.u64 %rd12, [kc_blk_stride];
        ld.param.u64 %rd13, [kc_pos_stride];
        ld.param.u64 %rd14, [kc_head_stride];
        ld.param.u32 %r5, [slot_is_i64];
        ld.param.u32 %r6, [src_dtype];
        ld.param.u32 %r7, [cache_dtype];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;
        cvta.to.global.u64 %rd5, %rd5;

        mov.u32 %r8, %ctaid.x;
        mov.u32 %r9, %tid.x;
        cvt.u64.u32 %rd15, %r8;

        setp.ne.u32 %p1, %r5, 0;
        @!%p1 bra $L_RCF_SLOT32;
        shl.b64 %rd16, %rd15, 3;
        add.u64 %rd16, %rd5, %rd16;
        ld.global.s64 %sd1, [%rd16];
        setp.lt.s64 %p2, %sd1, 0;
        @%p2 bra $L_RCF_EXIT;
        cvt.u32.u64 %r10, %sd1;
        bra $L_RCF_SLOT_OK;
    $L_RCF_SLOT32:
        shl.b64 %rd16, %rd15, 2;
        add.u64 %rd16, %rd5, %rd16;
        ld.global.s32 %s1, [%rd16];
        setp.lt.s32 %p2, %s1, 0;
        @%p2 bra $L_RCF_EXIT;
        mov.b32 %r10, %s1;
    $L_RCF_SLOT_OK:
        div.u32 %r11, %r10, %r4;
        rem.u32 %r12, %r10, %r4;
        setp.ge.u32 %p2, %r11, %r3;
        @%p2 bra $L_RCF_EXIT;

        mov.f32 %f1, 0f3F800000;
        mov.f32 %f2, 0f3F800000;
        setp.ne.u64 %p3, %rd6, 0;
        @!%p3 bra $L_RCF_VS;
        cvta.to.global.u64 %rd17, %rd6;
        ld.global.f32 %f3, [%rd17];
        div.rn.f32 %f1, 0f3F800000, %f3;
    $L_RCF_VS:
        setp.ne.u64 %p3, %rd7, 0;
        @!%p3 bra $L_RCF_SCALES_DONE;
        cvta.to.global.u64 %rd17, %rd7;
        ld.global.f32 %f3, [%rd17];
        div.rn.f32 %f2, 0f3F800000, %f3;
    $L_RCF_SCALES_DONE:

        cvt.u64.u32 %rd16, %r11;
        cvt.u64.u32 %rd17, %r12;
        mul.lo.u64 %rd16, %rd16, %rd12;
        mul.lo.u64 %rd17, %rd17, %rd13;
        add.u64 %rd18, %rd16, %rd17;

        mul.lo.u32 %r13, %r1, %r2;
        setp.eq.u32 %p4, %r6, 0;
        setp.eq.u32 %p5, %r6, 1;
        setp.eq.u32 %p6, %r7, 0;
        setp.eq.u32 %p7, %r7, 1;
        setp.eq.u32 %p8, %r7, 2;

        mov.u32 %r14, %r9;
    $L_RCF_LOOP:
        setp.ge.u32 %p9, %r14, %r13;
        @%p9 bra $L_RCF_EXIT;

        div.u32 %r15, %r14, %r2;
        rem.u32 %r16, %r14, %r2;
        cvt.u64.u32 %rd19, %r15;
        cvt.u64.u32 %rd20, %r16;

        mul.lo.u64 %rd21, %rd15, %rd8;
        mul.lo.u64 %rd22, %rd19, %rd9;
        add.u64 %rd21, %rd21, %rd22;
        add.u64 %rd21, %rd21, %rd20;

        mul.lo.u64 %rd22, %rd15, %rd10;
        mul.lo.u64 %rd23, %rd19, %rd11;
        add.u64 %rd22, %rd22, %rd23;
        add.u64 %rd22, %rd22, %rd20;

        @%p4 bra $L_RCF_LD_F16;
        @%p5 bra $L_RCF_LD_BF16;
        shl.b64 %rd23, %rd21, 2;
        add.u64 %rd23, %rd1, %rd23;
        ld.global.f32 %f4, [%rd23];
        shl.b64 %rd24, %rd22, 2;
        add.u64 %rd24, %rd2, %rd24;
        ld.global.f32 %f5, [%rd24];
        bra $L_RCF_ST;
    $L_RCF_LD_F16:
        shl.b64 %rd23, %rd21, 1;
        add.u64 %rd23, %rd1, %rd23;
        ld.global.f16 %h0, [%rd23];
        cvt.f32.f16 %f4, %h0;
        shl.b64 %rd24, %rd22, 1;
        add.u64 %rd24, %rd2, %rd24;
        ld.global.f16 %h1, [%rd24];
        cvt.f32.f16 %f5, %h1;
        bra $L_RCF_ST;
    $L_RCF_LD_BF16:
        shl.b64 %rd23, %rd21, 1;
        add.u64 %rd23, %rd1, %rd23;
        ld.global.bf16 %h0, [%rd23];
        cvt.f32.bf16 %f4, %h0;
        shl.b64 %rd24, %rd22, 1;
        add.u64 %rd24, %rd2, %rd24;
        ld.global.bf16 %h1, [%rd24];
        cvt.f32.bf16 %f5, %h1;

    $L_RCF_ST:
        mul.lo.u64 %rd23, %rd19, %rd14;
        add.u64 %rd23, %rd18, %rd23;
        add.u64 %rd23, %rd23, %rd20;

        @%p6 bra $L_RCF_ST_F16;
        @%p7 bra $L_RCF_ST_BF16;
        @%p8 bra $L_RCF_ST_F32;

        // OCP FP8 E4M3 (`S1E4M3`, bias 7, max finite 448.0 = 0x7E)
        mul.f32 %f6, %f4, %f1;
        mov.b32 %r17, %f6;
        shr.u32 %r18, %r17, 24;
        and.b32 %r18, %r18, 128;
        abs.f32 %f7, %f6;
        setp.ge.f32 %p10, %f7, 0f43E00000;
        @%p10 mov.u32 %r19, 126;
        @%p10 bra $L_RCF_K_FP8_DONE;
        setp.lt.f32 %p11, %f7, 0f3C800000;
        @!%p11 bra $L_RCF_K_FP8_NORM;
        mul.f32 %f8, %f7, 0f44000000;
        cvt.rni.u32.f32 %r19, %f8;
        min.u32 %r19, %r19, 8;
        bra $L_RCF_K_FP8_DONE;
    $L_RCF_K_FP8_NORM:
        mov.b32 %r20, %f7;
        shr.u32 %r21, %r20, 20;
        and.b32 %r21, %r21, 1;
        add.u32 %r20, %r20, 524287;
        add.u32 %r20, %r20, %r21;
        shr.u32 %r22, %r20, 23;
        and.b32 %r22, %r22, 255;
        sub.u32 %r22, %r22, 120;
        shr.u32 %r23, %r20, 20;
        and.b32 %r23, %r23, 7;
        shl.b32 %r22, %r22, 3;
        or.b32 %r19, %r22, %r23;
        min.u32 %r19, %r19, 126;
    $L_RCF_K_FP8_DONE:
        or.b32 %r19, %r18, %r19;
        add.u64 %rd24, %rd3, %rd23;
        st.global.u8 [%rd24], %r19;

        mul.f32 %f6, %f5, %f2;
        mov.b32 %r17, %f6;
        shr.u32 %r18, %r17, 24;
        and.b32 %r18, %r18, 128;
        abs.f32 %f7, %f6;
        setp.ge.f32 %p10, %f7, 0f43E00000;
        @%p10 mov.u32 %r19, 126;
        @%p10 bra $L_RCF_V_FP8_DONE;
        setp.lt.f32 %p11, %f7, 0f3C800000;
        @!%p11 bra $L_RCF_V_FP8_NORM;
        mul.f32 %f8, %f7, 0f44000000;
        cvt.rni.u32.f32 %r19, %f8;
        min.u32 %r19, %r19, 8;
        bra $L_RCF_V_FP8_DONE;
    $L_RCF_V_FP8_NORM:
        mov.b32 %r20, %f7;
        shr.u32 %r21, %r20, 20;
        and.b32 %r21, %r21, 1;
        add.u32 %r20, %r20, 524287;
        add.u32 %r20, %r20, %r21;
        shr.u32 %r22, %r20, 23;
        and.b32 %r22, %r22, 255;
        sub.u32 %r22, %r22, 120;
        shr.u32 %r23, %r20, 20;
        and.b32 %r23, %r23, 7;
        shl.b32 %r22, %r22, 3;
        or.b32 %r19, %r22, %r23;
        min.u32 %r19, %r19, 126;
    $L_RCF_V_FP8_DONE:
        or.b32 %r19, %r18, %r19;
        add.u64 %rd25, %rd4, %rd23;
        st.global.u8 [%rd25], %r19;
        bra $L_RCF_NEXT;

    $L_RCF_ST_F16:
        cvt.rn.f16.f32 %h2, %f4;
        cvt.rn.f16.f32 %h3, %f5;
        shl.b64 %rd24, %rd23, 1;
        add.u64 %rd25, %rd4, %rd24;
        add.u64 %rd24, %rd3, %rd24;
        st.global.f16 [%rd24], %h2;
        st.global.f16 [%rd25], %h3;
        bra $L_RCF_NEXT;
    $L_RCF_ST_BF16:
        cvt.rn.bf16.f32 %h2, %f4;
        cvt.rn.bf16.f32 %h3, %f5;
        shl.b64 %rd24, %rd23, 1;
        add.u64 %rd25, %rd4, %rd24;
        add.u64 %rd24, %rd3, %rd24;
        st.global.bf16 [%rd24], %h2;
        st.global.bf16 [%rd25], %h3;
        bra $L_RCF_NEXT;
    $L_RCF_ST_F32:
        shl.b64 %rd24, %rd23, 2;
        add.u64 %rd25, %rd4, %rd24;
        add.u64 %rd24, %rd3, %rd24;
        st.global.f32 [%rd24], %f4;
        st.global.f32 [%rd25], %f5;

    $L_RCF_NEXT:
        add.u32 %r14, %r14, 256;
        bra $L_RCF_LOOP;

    $L_RCF_EXIT:
        ret;
    }

    // =========================================================================
    // 6a. flash-attn: KV-cache append kernel for `fwd_kvcache` when k_new/v_new != null
    // =========================================================================
    .visible .entry amda_wheel_fa2_kv_append(
        .param .u64 kc_ptr,
        .param .u64 vc_ptr,
        .param .u64 kn_ptr,
        .param .u64 vn_ptr,
        .param .u64 seqlens_k_ptr,
        .param .u64 cache_batch_idx_ptr,
        .param .u64 block_table_ptr,
        .param .u32 batch_offset,
        .param .u32 seqlen_new,
        .param .u32 seqlens_k_const,
        .param .u32 seqlen_k_cache,
        .param .u32 num_heads_kv,
        .param .u32 head_dim,
        .param .u32 page_block_size,
        .param .u32 max_blocks_per_seq,
        .param .u64 kc_s0,
        .param .u64 kc_s1,
        .param .u64 kc_s2,
        .param .u64 vc_s0,
        .param .u64 vc_s1,
        .param .u64 vc_s2,
        .param .u64 kn_sb,
        .param .u64 kn_ss,
        .param .u64 kn_sh,
        .param .u64 vn_sb,
        .param .u64 vn_ss,
        .param .u64 vn_sh,
        .param .u32 dtype
    )
    {
        .reg .pred %p<8>;
        .reg .b16 %h<4>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [kc_ptr];
        ld.param.u64 %rd2, [vc_ptr];
        ld.param.u64 %rd3, [kn_ptr];
        ld.param.u64 %rd4, [vn_ptr];
        ld.param.u64 %rd5, [seqlens_k_ptr];
        ld.param.u64 %rd6, [cache_batch_idx_ptr];
        ld.param.u64 %rd7, [block_table_ptr];
        ld.param.u32 %r1, [batch_offset];
        ld.param.u32 %r2, [seqlen_new];
        ld.param.u32 %r3, [seqlens_k_const];
        ld.param.u32 %r4, [seqlen_k_cache];
        ld.param.u32 %r5, [num_heads_kv];
        ld.param.u32 %r6, [head_dim];
        ld.param.u32 %r7, [page_block_size];
        ld.param.u32 %r8, [max_blocks_per_seq];
        ld.param.u64 %rd8, [kc_s0];
        ld.param.u64 %rd9, [kc_s1];
        ld.param.u64 %rd10, [kc_s2];
        ld.param.u64 %rd11, [vc_s0];
        ld.param.u64 %rd12, [vc_s1];
        ld.param.u64 %rd13, [vc_s2];
        ld.param.u64 %rd14, [kn_sb];
        ld.param.u64 %rd15, [kn_ss];
        ld.param.u64 %rd16, [kn_sh];
        ld.param.u64 %rd17, [vn_sb];
        ld.param.u64 %rd18, [vn_ss];
        ld.param.u64 %rd19, [vn_sh];
        ld.param.u32 %r9, [dtype];

        mov.u32 %r10, %ctaid.x;
        setp.ge.u32 %p1, %r10, %r2;
        @%p1 bra $L_KVA_EXIT;

        mov.u32 %r11, %ctaid.y;
        mov.u32 %r12, %ctaid.z;
        add.u32 %r12, %r12, %r1;
        mov.u32 %r13, %tid.x;

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;

        mov.u32 %r14, %r3;
        setp.ne.u64 %p2, %rd5, 0;
        @!%p2 bra $L_KVA_SK_OK;
        cvta.to.global.u64 %rd20, %rd5;
        mul.wide.u32 %rd21, %r12, 4;
        add.u64 %rd20, %rd20, %rd21;
        ld.global.u32 %r14, [%rd20];
    $L_KVA_SK_OK:
        add.u32 %r15, %r14, %r10;

        setp.ne.u64 %p3, %rd7, 0;
        @%p3 bra $L_KVA_PAGED;

        setp.ge.u32 %p1, %r15, %r4;
        @%p1 bra $L_KVA_EXIT;
        mov.u32 %r16, %r12;
        setp.ne.u64 %p4, %rd6, 0;
        @!%p4 bra $L_KVA_CB_OK;
        cvta.to.global.u64 %rd20, %rd6;
        mul.wide.u32 %rd21, %r12, 4;
        add.u64 %rd20, %rd20, %rd21;
        ld.global.u32 %r16, [%rd20];
    $L_KVA_CB_OK:
        cvt.u64.u32 %rd20, %r16;
        cvt.u64.u32 %rd21, %r15;
        cvt.u64.u32 %rd22, %r11;
        mul.lo.u64 %rd23, %rd20, %rd8;
        mul.lo.u64 %rd24, %rd21, %rd9;
        add.u64 %rd23, %rd23, %rd24;
        mul.lo.u64 %rd24, %rd22, %rd10;
        add.u64 %rd23, %rd23, %rd24;

        mul.lo.u64 %rd24, %rd20, %rd11;
        mul.lo.u64 %rd25, %rd21, %rd12;
        add.u64 %rd24, %rd24, %rd25;
        mul.lo.u64 %rd25, %rd22, %rd13;
        add.u64 %rd24, %rd24, %rd25;
        bra $L_KVA_COPY;

    $L_KVA_PAGED:
        div.u32 %r16, %r15, %r7;
        rem.u32 %r17, %r15, %r7;
        setp.ge.u32 %p1, %r16, %r8;
        @%p1 bra $L_KVA_EXIT;
        mul.lo.u32 %r18, %r12, %r8;
        add.u32 %r18, %r18, %r16;
        cvta.to.global.u64 %rd20, %rd7;
        mul.wide.u32 %rd21, %r18, 4;
        add.u64 %rd20, %rd20, %rd21;
        ld.global.u32 %r19, [%rd20];
        cvt.u64.u32 %rd20, %r19;
        cvt.u64.u32 %rd21, %r17;
        cvt.u64.u32 %rd22, %r11;
        mul.lo.u64 %rd23, %rd20, %rd8;
        mul.lo.u64 %rd24, %rd21, %rd9;
        add.u64 %rd23, %rd23, %rd24;
        mul.lo.u64 %rd24, %rd22, %rd10;
        add.u64 %rd23, %rd23, %rd24;

        mul.lo.u64 %rd24, %rd20, %rd11;
        mul.lo.u64 %rd25, %rd21, %rd12;
        add.u64 %rd24, %rd24, %rd25;
        mul.lo.u64 %rd25, %rd22, %rd13;
        add.u64 %rd24, %rd24, %rd25;

    $L_KVA_COPY:
        cvt.u64.u32 %rd20, %r12;
        cvt.u64.u32 %rd21, %r10;
        cvt.u64.u32 %rd22, %r11;
        mul.lo.u64 %rd25, %rd20, %rd14;
        mul.lo.u64 %rd15, %rd21, %rd15;
        add.u64 %rd25, %rd25, %rd15;
        mul.lo.u64 %rd16, %rd22, %rd16;
        add.u64 %rd15, %rd25, %rd16;

        mul.lo.u64 %rd25, %rd20, %rd17;
        mul.lo.u64 %rd18, %rd21, %rd18;
        add.u64 %rd25, %rd25, %rd18;
        mul.lo.u64 %rd19, %rd22, %rd19;
        add.u64 %rd16, %rd25, %rd19;

        mov.u32 %r20, %r13;
    $L_KVA_DLOOP:
        setp.ge.u32 %p5, %r20, %r6;
        @%p5 bra $L_KVA_EXIT;
        cvt.u64.u32 %rd20, %r20;
        add.u64 %rd21, %rd15, %rd20;
        shl.b64 %rd21, %rd21, 1;
        add.u64 %rd21, %rd3, %rd21;
        ld.global.u16 %h0, [%rd21];

        add.u64 %rd22, %rd16, %rd20;
        shl.b64 %rd22, %rd22, 1;
        add.u64 %rd22, %rd4, %rd22;
        ld.global.u16 %h1, [%rd22];

        add.u64 %rd21, %rd23, %rd20;
        shl.b64 %rd21, %rd21, 1;
        add.u64 %rd21, %rd1, %rd21;
        st.global.u16 [%rd21], %h0;

        add.u64 %rd22, %rd24, %rd20;
        shl.b64 %rd22, %rd22, 1;
        add.u64 %rd22, %rd2, %rd22;
        st.global.u16 [%rd22], %h1;

        add.u32 %r20, %r20, 64;
        bra $L_KVA_DLOOP;

    $L_KVA_EXIT:
        ret;
    }

    // =========================================================================
    // 6b. flash-attn: Unified GPU FlashAttention-2 (BSHD `fwd`, `varlen_fwd`, & `fwd_kvcache`)
    //     Grid: (max_seqlen_q, num_heads_q, batch_chunk), Block: (64, 1, 1)
    // =========================================================================
    .visible .entry amda_wheel_fa2_unified(
        .param .u64 q_ptr,
        .param .u64 k_ptr,
        .param .u64 v_ptr,
        .param .u64 out_ptr,
        .param .u64 lse_ptr,
        .param .u64 cu_seqlens_q_ptr,
        .param .u64 cu_seqlens_k_ptr,
        .param .u64 seqused_k_ptr,
        .param .u64 leftpad_k_ptr,
        .param .u64 cache_batch_idx_ptr,
        .param .u64 block_table_ptr,
        .param .u64 alibi_ptr,
        .param .u32 batch_offset,
        .param .u32 total_q,
        .param .u32 seqlen_q_const,
        .param .u32 seqlen_k_const,
        .param .u32 seqlen_new_add,
        .param .u32 num_heads_q,
        .param .u32 num_heads_kv,
        .param .u32 head_dim,
        .param .u32 page_block_size,
        .param .u32 max_blocks_per_seq,
        .param .u64 q_s0,
        .param .u64 q_s1,
        .param .u64 q_s2,
        .param .u64 k_s0,
        .param .u64 k_s1,
        .param .u64 k_s2,
        .param .u64 v_s0,
        .param .u64 v_s1,
        .param .u64 v_s2,
        .param .u64 o_s0,
        .param .u64 o_s1,
        .param .u64 o_s2,
        .param .u32 alibi_batch_stride,
        .param .f32 softmax_scale,
        .param .u32 is_causal,
        .param .s32 window_left,
        .param .s32 window_right,
        .param .f32 softcap,
        .param .u32 dtype
    )
    {
        .shared .align 4 .b8 s_fa_q[1024];
        .shared .align 4 .b8 s_fa_acc[1024];
        .shared .align 4 .b8 s_fa_red[256];
        .reg .pred %p<16>;
        .reg .b16 %h<6>;
        .reg .f32 %f<20>;
        .reg .s32 %s<14>;
        .reg .b32 %r<36>;
        .reg .b64 %rd<36>;

        ld.param.u64 %rd1, [q_ptr];
        ld.param.u64 %rd2, [k_ptr];
        ld.param.u64 %rd3, [v_ptr];
        ld.param.u64 %rd4, [out_ptr];
        ld.param.u64 %rd5, [lse_ptr];
        ld.param.u64 %rd6, [cu_seqlens_q_ptr];
        ld.param.u64 %rd7, [cu_seqlens_k_ptr];
        ld.param.u64 %rd8, [seqused_k_ptr];
        ld.param.u64 %rd9, [leftpad_k_ptr];
        ld.param.u64 %rd10, [cache_batch_idx_ptr];
        ld.param.u64 %rd11, [block_table_ptr];
        ld.param.u64 %rd12, [alibi_ptr];
        ld.param.u32 %r1, [batch_offset];
        ld.param.u32 %r2, [total_q];
        ld.param.u32 %r3, [seqlen_q_const];
        ld.param.u32 %r4, [seqlen_k_const];
        ld.param.u32 %r5, [seqlen_new_add];
        ld.param.u32 %r6, [num_heads_q];
        ld.param.u32 %r7, [num_heads_kv];
        ld.param.u32 %r8, [head_dim];
        ld.param.u32 %r9, [page_block_size];
        ld.param.u32 %r10, [max_blocks_per_seq];
        ld.param.u64 %rd13, [q_s0];
        ld.param.u64 %rd14, [q_s1];
        ld.param.u64 %rd15, [q_s2];
        ld.param.u64 %rd16, [k_s0];
        ld.param.u64 %rd17, [k_s1];
        ld.param.u64 %rd18, [k_s2];
        ld.param.u64 %rd19, [v_s0];
        ld.param.u64 %rd20, [v_s1];
        ld.param.u64 %rd21, [v_s2];
        ld.param.u64 %rd22, [o_s0];
        ld.param.u64 %rd23, [o_s1];
        ld.param.u64 %rd24, [o_s2];
        ld.param.u32 %r11, [alibi_batch_stride];
        ld.param.f32 %f1, [softmax_scale];
        ld.param.u32 %r12, [is_causal];
        ld.param.s32 %s1, [window_left];
        ld.param.s32 %s2, [window_right];
        ld.param.f32 %f2, [softcap];
        ld.param.u32 %r13, [dtype];

        mov.u32 %r14, %ctaid.x; // q_local
        mov.u32 %r15, %ctaid.y; // head_q
        mov.u32 %r16, %ctaid.z;
        add.u32 %r16, %r16, %r1; // batch_b
        mov.u32 %r17, %tid.x;

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;
        setp.ne.u64 %p1, %rd5, 0;
        @%p1 cvta.to.global.u64 %rd5, %rd5;

        setp.eq.u32 %p2, %r13, 0; // true = FP16, false = BF16

        // Resolve Q sequence bounds, Q/O row offsets, and LSE linear index
        setp.ne.u64 %p3, %rd6, 0;
        @!%p3 bra $L_FA_BSHD_Q;
        cvta.to.global.u64 %rd25, %rd6;
        mul.wide.u32 %rd26, %r16, 4;
        add.u64 %rd25, %rd25, %rd26;
        ld.global.u32 %r18, [%rd25];     // q_start
        ld.global.u32 %r19, [%rd25+4];   // q_end
        sub.u32 %r20, %r19, %r18;        // seqlen_q_b
        setp.ge.u32 %p4, %r14, %r20;
        @%p4 bra $L_FA_EXIT;
        add.u32 %r21, %r18, %r14;        // q_global
        cvt.u64.u32 %rd25, %r21;
        cvt.u64.u32 %rd26, %r15;
        mul.lo.u64 %rd27, %rd25, %rd14;
        mul.lo.u64 %rd28, %rd26, %rd15;
        add.u64 %rd27, %rd27, %rd28;     // q_row_elem
        mul.lo.u64 %rd28, %rd25, %rd23;
        mul.lo.u64 %rd29, %rd26, %rd24;
        add.u64 %rd28, %rd28, %rd29;     // o_row_elem
        mul.wide.u32 %rd29, %r15, %r2;
        add.u64 %rd29, %rd29, %rd25;     // lse_idx = head_q * total_q + q_global
        bra $L_FA_K_BOUNDS;

    $L_FA_BSHD_Q:
        mov.u32 %r20, %r3;
        setp.ge.u32 %p4, %r14, %r20;
        @%p4 bra $L_FA_EXIT;
        cvt.u64.u32 %rd25, %r16;
        cvt.u64.u32 %rd26, %r14;
        cvt.u64.u32 %rd30, %r15;
        mul.lo.u64 %rd27, %rd25, %rd13;
        mul.lo.u64 %rd31, %rd26, %rd14;
        add.u64 %rd27, %rd27, %rd31;
        mul.lo.u64 %rd31, %rd30, %rd15;
        add.u64 %rd27, %rd27, %rd31;     // q_row_elem

        mul.lo.u64 %rd28, %rd25, %rd22;
        mul.lo.u64 %rd31, %rd26, %rd23;
        add.u64 %rd28, %rd28, %rd31;
        mul.lo.u64 %rd31, %rd30, %rd24;
        add.u64 %rd28, %rd28, %rd31;     // o_row_elem

        mul.lo.u32 %r21, %r16, %r6;
        add.u32 %r21, %r21, %r15;
        mul.wide.u32 %rd29, %r21, %r20;
        add.u64 %rd29, %rd29, %rd26;     // lse_idx = (b * Hq + h) * Sq + q_local

    $L_FA_K_BOUNDS:
        mov.u32 %r22, %r16; // cache_b
        setp.ne.u64 %p4, %rd10, 0;
        @!%p4 bra $L_FA_CB_OK;
        cvta.to.global.u64 %rd30, %rd10;
        mul.wide.u32 %rd31, %r16, 4;
        add.u64 %rd30, %rd30, %rd31;
        ld.global.u32 %r22, [%rd30];
    $L_FA_CB_OK:
        mov.s32 %s3, 0; // leftpad_b
        setp.ne.u64 %p4, %rd9, 0;
        @!%p4 bra $L_FA_LP_OK;
        cvta.to.global.u64 %rd30, %rd9;
        mul.wide.u32 %rd31, %r16, 4;
        add.u64 %rd30, %rd30, %rd31;
        ld.global.s32 %s3, [%rd30];
    $L_FA_LP_OK:
        mov.u32 %r23, 0; // k_start
        mov.u32 %r24, %r4; // seqlen_k_b
        setp.ne.u64 %p4, %rd7, 0;
        @!%p4 bra $L_FA_CHK_SEQUSED;
        cvta.to.global.u64 %rd30, %rd7;
        mul.wide.u32 %rd31, %r16, 4;
        add.u64 %rd30, %rd30, %rd31;
        ld.global.u32 %r23, [%rd30];
        ld.global.u32 %r25, [%rd30+4];
        sub.u32 %r24, %r25, %r23;
    $L_FA_CHK_SEQUSED:
        setp.ne.u64 %p5, %rd8, 0;
        @!%p5 bra $L_FA_SK_DONE;
        cvta.to.global.u64 %rd30, %rd8;
        mul.wide.u32 %rd31, %r16, 4;
        add.u64 %rd30, %rd30, %rd31;
        ld.global.u32 %r24, [%rd30];
        add.u32 %r24, %r24, %r5;
    $L_FA_SK_DONE:

        // Stage Q[0..head_dim] in shared memory and zero s_fa_acc[0..head_dim]
        mov.u32 %r25, s_fa_q;
        mov.u32 %r26, s_fa_acc;
        mov.u32 %r27, %r17;
    $L_FA_LOAD_Q:
        setp.ge.u32 %p5, %r27, %r8;
        @%p5 bra $L_FA_LOAD_Q_DONE;
        cvt.u64.u32 %rd30, %r27;
        add.u64 %rd31, %rd27, %rd30;
        shl.b64 %rd31, %rd31, 1;
        add.u64 %rd31, %rd1, %rd31;
        @!%p2 bra $L_FA_Q_BF16;
        ld.global.f16 %h0, [%rd31];
        cvt.f32.f16 %f3, %h0;
        bra $L_FA_Q_ST;
    $L_FA_Q_BF16:
        ld.global.bf16 %h0, [%rd31];
        cvt.f32.bf16 %f3, %h0;
    $L_FA_Q_ST:
        shl.b32 %r28, %r27, 2;
        add.u32 %r29, %r25, %r28;
        st.shared.f32 [%r29], %f3;
        add.u32 %r29, %r26, %r28;
        st.shared.f32 [%r29], 0f00000000;
        add.u32 %r27, %r27, 64;
        bra $L_FA_LOAD_Q;
    $L_FA_LOAD_Q_DONE:
        bar.sync 0;

        // Compute effective KV column window [col_min = %s6, col_max = %s7], center = %s5
        mov.b32 %s4, %r24; // seqlen_k_b as s32
        mov.b32 %s8, %r20; // seqlen_q_b as s32
        mov.b32 %s9, %r14; // q_local as s32
        sub.s32 %s5, %s4, %s8;
        add.s32 %s5, %s9, %s5; // center = q_local + seqlen_k_b - seqlen_q_b

        setp.ne.u32 %p6, %r12, 0;
        selp.s32 %s10, 0, %s2, %p6; // eff_wr

        mov.s32 %s6, 0;
        setp.ge.s32 %p6, %s1, 0;
        @!%p6 bra $L_FA_WL_DONE;
        sub.s32 %s6, %s5, %s1;
    $L_FA_WL_DONE:
        max.s32 %s6, %s6, %s3;
        max.s32 %s6, %s6, 0;

        sub.s32 %s7, %s4, 1;
        setp.ge.s32 %p6, %s10, 0;
        @!%p6 bra $L_FA_WR_DONE;
        add.s32 %s11, %s5, %s10;
        min.s32 %s7, %s7, %s11;
    $L_FA_WR_DONE:

        setp.gt.s32 %p7, %s6, %s7;
        @%p7 bra $L_FA_EMPTY;

        // GQA KV head & optional ALiBi slope
        div.u32 %r28, %r6, %r7;
        div.u32 %r29, %r15, %r28; // head_kv

        mov.f32 %f4, 0f00000000;
        setp.ne.u64 %p8, %rd12, 0;
        @!%p8 bra $L_FA_ALIBI_OK;
        cvta.to.global.u64 %rd30, %rd12;
        mul.lo.u32 %r30, %r16, %r11;
        add.u32 %r30, %r30, %r15;
        mul.wide.u32 %rd31, %r30, 4;
        add.u64 %rd30, %rd30, %rd31;
        ld.global.f32 %f4, [%rd30];
    $L_FA_ALIBI_OK:

        setp.ne.u64 %p9, %rd11, 0; // paged block_table active
        setp.gt.f32 %p10, %f2, 0f00000000; // softcap active
        mov.u32 %r30, s_fa_red;
        shl.b32 %r31, %r17, 2;
        add.u32 %r31, %r30, %r31;

        mov.f32 %f5, 0fFF800000; // m_prev = -inf
        mov.f32 %f6, 0f00000000; // l_prev = 0.0
        mov.s32 %s12, %s6;       // col

    $L_FA_COL_LOOP:
        setp.gt.s32 %p7, %s12, %s7;
        @%p7 bra $L_FA_FINALIZE;

        mov.b32 %r32, %s12;
        @%p9 bra $L_FA_COL_PAGED;
        @%p4 bra $L_FA_COL_VARLEN_K;

        // Contiguous BSHD / KV cache
        cvt.u64.u32 %rd30, %r22;
        cvt.u64.u32 %rd31, %r32;
        cvt.u64.u32 %rd32, %r29;
        mul.lo.u64 %rd33, %rd30, %rd16;
        mul.lo.u64 %rd34, %rd31, %rd17;
        add.u64 %rd33, %rd33, %rd34;
        mul.lo.u64 %rd34, %rd32, %rd18;
        add.u64 %rd33, %rd33, %rd34; // k_row_elem

        mul.lo.u64 %rd34, %rd30, %rd19;
        mul.lo.u64 %rd35, %rd31, %rd20;
        add.u64 %rd34, %rd34, %rd35;
        mul.lo.u64 %rd35, %rd32, %rd21;
        add.u64 %rd34, %rd34, %rd35; // v_row_elem
        bra $L_FA_DOT;

    $L_FA_COL_VARLEN_K:
        add.u32 %r33, %r23, %r32;
        cvt.u64.u32 %rd31, %r33;
        cvt.u64.u32 %rd32, %r29;
        mul.lo.u64 %rd33, %rd31, %rd17;
        mul.lo.u64 %rd35, %rd32, %rd18;
        add.u64 %rd33, %rd33, %rd35;
        mul.lo.u64 %rd34, %rd31, %rd20;
        mul.lo.u64 %rd35, %rd32, %rd21;
        add.u64 %rd34, %rd34, %rd35;
        bra $L_FA_DOT;

    $L_FA_COL_PAGED:
        div.u32 %r33, %r32, %r9;
        rem.u32 %r34, %r32, %r9;
        mul.lo.u32 %r35, %r16, %r10;
        add.u32 %r35, %r35, %r33;
        cvta.to.global.u64 %rd30, %rd11;
        mul.wide.u32 %rd31, %r35, 4;
        add.u64 %rd30, %rd30, %rd31;
        ld.global.u32 %r35, [%rd30];
        cvt.u64.u32 %rd30, %r35;
        cvt.u64.u32 %rd31, %r34;
        cvt.u64.u32 %rd32, %r29;
        mul.lo.u64 %rd33, %rd30, %rd16;
        mul.lo.u64 %rd35, %rd31, %rd17;
        add.u64 %rd33, %rd33, %rd35;
        mul.lo.u64 %rd35, %rd32, %rd18;
        add.u64 %rd33, %rd33, %rd35;

        mul.lo.u64 %rd34, %rd30, %rd19;
        mul.lo.u64 %rd35, %rd31, %rd20;
        add.u64 %rd34, %rd34, %rd35;
        mul.lo.u64 %rd35, %rd32, %rd21;
        add.u64 %rd34, %rd34, %rd35;

    $L_FA_DOT:
        mov.f32 %f7, 0f00000000;
        mov.u32 %r27, %r17;
    $L_FA_DOT_LOOP:
        setp.ge.u32 %p11, %r27, %r8;
        @%p11 bra $L_FA_DOT_RED;
        shl.b32 %r33, %r27, 2;
        add.u32 %r33, %r25, %r33;
        ld.shared.f32 %f8, [%r33];
        cvt.u64.u32 %rd30, %r27;
        add.u64 %rd31, %rd33, %rd30;
        shl.b64 %rd31, %rd31, 1;
        add.u64 %rd31, %rd2, %rd31;
        @!%p2 bra $L_FA_K_BF16;
        ld.global.f16 %h1, [%rd31];
        cvt.f32.f16 %f9, %h1;
        bra $L_FA_K_FMA;
    $L_FA_K_BF16:
        ld.global.bf16 %h1, [%rd31];
        cvt.f32.bf16 %f9, %h1;
    $L_FA_K_FMA:
        fma.rn.f32 %f7, %f8, %f9, %f7;
        add.u32 %r27, %r27, 64;
        bra $L_FA_DOT_LOOP;

    $L_FA_DOT_RED:
        st.shared.f32 [%r31], %f7;
        bar.sync 0;
        mov.u32 %r33, 32;
    $L_FA_RED_TREE:
        setp.eq.u32 %p11, %r33, 0;
        @%p11 bra $L_FA_SCORE;
        setp.lt.u32 %p12, %r17, %r33;
        @!%p12 bra $L_FA_RED_SYNC;
        shl.b32 %r34, %r33, 2;
        add.u32 %r34, %r31, %r34;
        ld.shared.f32 %f8, [%r31];
        ld.shared.f32 %f9, [%r34];
        add.f32 %f8, %f8, %f9;
        st.shared.f32 [%r31], %f8;
    $L_FA_RED_SYNC:
        bar.sync 0;
        shr.u32 %r33, %r33, 1;
        bra $L_FA_RED_TREE;

    $L_FA_SCORE:
        ld.shared.f32 %f10, [%r30];
        mul.f32 %f10, %f10, %f1;
        @!%p10 bra $L_FA_CHK_ALIBI;
        div.rn.f32 %f11, %f10, %f2;
        tanh.approx.f32 %f11, %f11;
        mul.f32 %f10, %f11, %f2;
    $L_FA_CHK_ALIBI:
        @!%p8 bra $L_FA_SOFTMAX_UPD;
        sub.s32 %s13, %s12, %s5;
        cvt.rn.f32.s32 %f11, %s13;
        fma.rn.f32 %f10, %f4, %f11, %f10;

    $L_FA_SOFTMAX_UPD:
        max.f32 %f12, %f5, %f10; // m_new
        setp.eq.f32 %p13, %f5, 0fFF800000;
        @%p13 mov.f32 %f13, 0f00000000;
        @%p13 bra $L_FA_P_CALC;
        sub.f32 %f13, %f5, %f12;
        mul.f32 %f13, %f13, 0f3FB8AA3B;
        ex2.approx.f32 %f13, %f13; // alpha = exp(m_prev - m_new)
    $L_FA_P_CALC:
        sub.f32 %f14, %f10, %f12;
        mul.f32 %f14, %f14, 0f3FB8AA3B;
        ex2.approx.f32 %f14, %f14; // p = exp(score - m_new)
        fma.rn.f32 %f6, %f6, %f13, %f14; // l_prev = l_prev * alpha + p
        mov.f32 %f5, %f12;

        mov.u32 %r27, %r17;
    $L_FA_V_ACC:
        setp.ge.u32 %p11, %r27, %r8;
        @%p11 bra $L_FA_COL_NEXT;
        shl.b32 %r33, %r27, 2;
        add.u32 %r33, %r26, %r33;
        ld.shared.f32 %f15, [%r33];
        cvt.u64.u32 %rd30, %r27;
        add.u64 %rd31, %rd34, %rd30;
        shl.b64 %rd31, %rd31, 1;
        add.u64 %rd31, %rd3, %rd31;
        @!%p2 bra $L_FA_V_BF16;
        ld.global.f16 %h2, [%rd31];
        cvt.f32.f16 %f16, %h2;
        bra $L_FA_V_FMA;
    $L_FA_V_BF16:
        ld.global.bf16 %h2, [%rd31];
        cvt.f32.bf16 %f16, %h2;
    $L_FA_V_FMA:
        mul.f32 %f15, %f15, %f13;
        fma.rn.f32 %f15, %f14, %f16, %f15;
        st.shared.f32 [%r33], %f15;
        add.u32 %r27, %r27, 64;
        bra $L_FA_V_ACC;

    $L_FA_COL_NEXT:
        bar.sync 0;
        add.s32 %s12, %s12, 1;
        bra $L_FA_COL_LOOP;

    $L_FA_EMPTY:
        mov.u32 %r27, %r17;
    $L_FA_ZERO_OUT:
        setp.ge.u32 %p11, %r27, %r8;
        @%p11 bra $L_FA_EMPTY_LSE;
        cvt.u64.u32 %rd30, %r27;
        add.u64 %rd31, %rd28, %rd30;
        shl.b64 %rd31, %rd31, 1;
        add.u64 %rd31, %rd4, %rd31;
        mov.u16 %h3, 0;
        st.global.u16 [%rd31], %h3;
        add.u32 %r27, %r27, 64;
        bra $L_FA_ZERO_OUT;
    $L_FA_EMPTY_LSE:
        @!%p1 bra $L_FA_EXIT;
        setp.eq.u32 %p12, %r17, 0;
        @!%p12 bra $L_FA_EXIT;
        shl.b64 %rd30, %rd29, 2;
        add.u64 %rd30, %rd5, %rd30;
        st.global.f32 [%rd30], 0f7F800000;
        bra $L_FA_EXIT;

    $L_FA_FINALIZE:
        div.rn.f32 %f17, 0f3F800000, %f6;
        mov.u32 %r27, %r17;
    $L_FA_STORE_OUT:
        setp.ge.u32 %p11, %r27, %r8;
        @%p11 bra $L_FA_STORE_LSE;
        shl.b32 %r33, %r27, 2;
        add.u32 %r33, %r26, %r33;
        ld.shared.f32 %f15, [%r33];
        mul.f32 %f15, %f15, %f17;
        cvt.u64.u32 %rd30, %r27;
        add.u64 %rd31, %rd28, %rd30;
        shl.b64 %rd31, %rd31, 1;
        add.u64 %rd31, %rd4, %rd31;
        @!%p2 bra $L_FA_OUT_BF16;
        cvt.rn.f16.f32 %h3, %f15;
        st.global.f16 [%rd31], %h3;
        bra $L_FA_OUT_NEXT;
    $L_FA_OUT_BF16:
        cvt.rn.bf16.f32 %h3, %f15;
        st.global.bf16 [%rd31], %h3;
    $L_FA_OUT_NEXT:
        add.u32 %r27, %r27, 64;
        bra $L_FA_STORE_OUT;

    $L_FA_STORE_LSE:
        @!%p1 bra $L_FA_EXIT;
        setp.eq.u32 %p12, %r17, 0;
        @!%p12 bra $L_FA_EXIT;
        lg2.approx.f32 %f18, %f6;
        fma.rn.f32 %f18, %f18, 0f3F317218, %f5;
        shl.b64 %rd30, %rd29, 2;
        add.u64 %rd30, %rd5, %rd30;
        st.global.f32 [%rd30], %f18;

    $L_FA_EXIT:
        ret;
    }

    // =========================================================================
    // 7. bitsandbytes: blockwise dequantization (8-bit codebook, 4-bit NF4, 4-bit FP4)
    // =========================================================================
    .visible .entry amda_wheel_bnb_dequant(
        .param .u64 code_ptr,
        .param .u64 a_ptr,
        .param .u64 absmax_ptr,
        .param .u64 out_ptr,
        .param .u32 blocksize,
        .param .u32 n,
        .param .u32 quant_mode,
        .param .u32 out_dtype
    )
    {
        .reg .pred %p<12>;
        .reg .b16 %h<2>;
        .reg .f32 %f<8>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<16>;

        ld.param.u64 %rd1, [code_ptr];
        ld.param.u64 %rd2, [a_ptr];
        ld.param.u64 %rd3, [absmax_ptr];
        ld.param.u64 %rd4, [out_ptr];
        ld.param.u32 %r1, [blocksize];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [quant_mode];
        ld.param.u32 %r4, [out_dtype];

        mov.u32 %r5, %ctaid.x;
        mov.u32 %r6, %tid.x;
        mad.lo.u32 %r7, %r5, 256, %r6;
        setp.ge.u32 %p1, %r7, %r2;
        @%p1 bra $L_BNB_EXIT;

        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;
        setp.ne.u64 %p2, %rd1, 0;
        @%p2 cvta.to.global.u64 %rd1, %rd1;

        div.u32 %r8, %r7, %r1;
        mul.wide.u32 %rd5, %r8, 4;
        add.u64 %rd5, %rd3, %rd5;
        ld.global.f32 %f1, [%rd5]; // absmax[block]

        setp.eq.u32 %p3, %r3, 0;
        @!%p3 bra $L_BNB_4BIT;

        // 8-bit dynamic codebook
        cvt.u64.u32 %rd6, %r7;
        add.u64 %rd7, %rd2, %rd6;
        ld.global.u8 %r9, [%rd7];
        mul.wide.u32 %rd8, %r9, 4;
        add.u64 %rd8, %rd1, %rd8;
        ld.global.f32 %f2, [%rd8];
        bra $L_BNB_SCALE;

    $L_BNB_4BIT:
        shr.u32 %r9, %r7, 1;
        cvt.u64.u32 %rd6, %r9;
        add.u64 %rd7, %rd2, %rd6;
        ld.global.u8 %r10, [%rd7];
        and.b32 %r11, %r7, 1;
        setp.eq.u32 %p4, %r11, 0;
        shr.u32 %r12, %r10, 4;
        and.b32 %r13, %r10, 15;
        selp.u32 %r9, %r12, %r13, %p4; // 4-bit nibble 0..15

        @!%p2 bra $L_BNB_BUILTIN_LUT;
        mul.wide.u32 %rd8, %r9, 4;
        add.u64 %rd8, %rd1, %rd8;
        ld.global.f32 %f2, [%rd8];
        bra $L_BNB_SCALE;

    $L_BNB_BUILTIN_LUT:
        setp.eq.u32 %p5, %r3, 1;
        @!%p5 bra $L_BNB_FP4_LUT;

        // Exact 16-level QLoRA NF4 quantile table
        mov.f32 %f2, 0f3F800000;
        setp.eq.u32 %p6, %r9, 0;  @%p6 mov.f32 %f2, 0fBF800000;
        setp.eq.u32 %p6, %r9, 1;  @%p6 mov.f32 %f2, 0fBF3239B1;
        setp.eq.u32 %p6, %r9, 2;  @%p6 mov.f32 %f2, 0fBF066B30;
        setp.eq.u32 %p6, %r9, 3;  @%p6 mov.f32 %f2, 0fBECA32A0;
        setp.eq.u32 %p6, %r9, 4;  @%p6 mov.f32 %f2, 0fBE91A24D;
        setp.eq.u32 %p6, %r9, 5;  @%p6 mov.f32 %f2, 0fBE3D353F;
        setp.eq.u32 %p6, %r9, 6;  @%p6 mov.f32 %f2, 0fBDBA7871;
        setp.eq.u32 %p6, %r9, 7;  @%p6 mov.f32 %f2, 0f00000000;
        setp.eq.u32 %p6, %r9, 8;  @%p6 mov.f32 %f2, 0f3DA2FAFF;
        setp.eq.u32 %p6, %r9, 9;  @%p6 mov.f32 %f2, 0f3E24CAE3;
        setp.eq.u32 %p6, %r9, 10; @%p6 mov.f32 %f2, 0f3E7C04DD;
        setp.eq.u32 %p6, %r9, 11; @%p6 mov.f32 %f2, 0f3EAD033A;
        setp.eq.u32 %p6, %r9, 12; @%p6 mov.f32 %f2, 0f3EE1A4B8;
        setp.eq.u32 %p6, %r9, 13; @%p6 mov.f32 %f2, 0f3F1007AB;
        setp.eq.u32 %p6, %r9, 14; @%p6 mov.f32 %f2, 0f3F3913B3;
        bra $L_BNB_SCALE;

    $L_BNB_FP4_LUT:
        // Normalized 16-level E2M1 FP4 table (`s:1 | e:2 | m:1`, divided by 12.0)
        and.b32 %r14, %r9, 7;
        mov.f32 %f2, 0f3F800000;
        setp.eq.u32 %p6, %r14, 0; @%p6 mov.f32 %f2, 0f00000000;
        setp.eq.u32 %p6, %r14, 1; @%p6 mov.f32 %f2, 0f3BAAAAAB;
        setp.eq.u32 %p6, %r14, 2; @%p6 mov.f32 %f2, 0f3E2AAAAB;
        setp.eq.u32 %p6, %r14, 3; @%p6 mov.f32 %f2, 0f3E800000;
        setp.eq.u32 %p6, %r14, 4; @%p6 mov.f32 %f2, 0f3EAAAAAB;
        setp.eq.u32 %p6, %r14, 5; @%p6 mov.f32 %f2, 0f3F000000;
        setp.eq.u32 %p6, %r14, 6; @%p6 mov.f32 %f2, 0f3F2AAAAB;
        and.b32 %r15, %r9, 8;
        setp.ne.u32 %p7, %r15, 0;
        @%p7 neg.f32 %f2, %f2;

    $L_BNB_SCALE:
        mul.f32 %f3, %f2, %f1;
        cvt.u64.u32 %rd9, %r7;
        setp.eq.u32 %p8, %r4, 0;
        setp.eq.u32 %p9, %r4, 1;
        @%p8 bra $L_BNB_ST_F16;
        @%p9 bra $L_BNB_ST_BF16;
        shl.b64 %rd10, %rd9, 2;
        add.u64 %rd10, %rd4, %rd10;
        st.global.f32 [%rd10], %f3;
        bra $L_BNB_EXIT;
    $L_BNB_ST_F16:
        cvt.rn.f16.f32 %h0, %f3;
        shl.b64 %rd10, %rd9, 1;
        add.u64 %rd10, %rd4, %rd10;
        st.global.f16 [%rd10], %h0;
        bra $L_BNB_EXIT;
    $L_BNB_ST_BF16:
        cvt.rn.bf16.f32 %h0, %f3;
        shl.b64 %rd10, %rd9, 1;
        add.u64 %rd10, %rd4, %rd10;
        st.global.bf16 [%rd10], %h0;

    $L_BNB_EXIT:
        ret;
    }

    // =========================================================================
    // 8. bitsandbytes: row/col absmax stats & int32->fp16/bf16/fp32 dequantize
    // =========================================================================
    .visible .entry amda_wheel_bnb_row_stats(
        .param .u64 a_ptr,
        .param .u64 row_stats_ptr,
        .param .u64 nnz_rows_ptr,
        .param .f32 threshold,
        .param .u32 rows,
        .param .u32 cols,
        .param .u32 dtype
    )
    {
        .reg .pred %p<10>;
        .reg .b16 %h<2>;
        .reg .f32 %f<8>;
        .reg .b32 %r<12>;
        .reg .b64 %rd<12>;

        ld.param.u64 %rd1, [a_ptr];
        ld.param.u64 %rd2, [row_stats_ptr];
        ld.param.u64 %rd3, [nnz_rows_ptr];
        ld.param.f32 %f1, [threshold];
        ld.param.u32 %r1, [rows];
        ld.param.u32 %r2, [cols];
        ld.param.u32 %r3, [dtype];

        mov.u32 %r4, %ctaid.x;
        mov.u32 %r5, %tid.x;
        mad.lo.u32 %r6, %r4, 256, %r5;
        setp.ge.u32 %p1, %r6, %r1;
        @%p1 bra $L_BRS_EXIT;

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        setp.ne.u64 %p2, %rd3, 0;
        @%p2 cvta.to.global.u64 %rd3, %rd3;
        setp.gt.f32 %p3, %f1, 0f00000000;
        and.pred %p3, %p2, %p3;
        setp.eq.u32 %p4, %r3, 0;
        setp.eq.u32 %p5, %r3, 1;

        mul.wide.u32 %rd4, %r6, %r2;
        mov.f32 %f2, 0f00000000;
        mov.u32 %r7, 0;
        mov.u32 %r8, 0;

    $L_BRS_LOOP:
        setp.ge.u32 %p6, %r8, %r2;
        @%p6 bra $L_BRS_DONE;
        cvt.u64.u32 %rd5, %r8;
        add.u64 %rd5, %rd4, %rd5;
        @%p4 bra $L_BRS_F16;
        @%p5 bra $L_BRS_BF16;
        shl.b64 %rd6, %rd5, 2;
        add.u64 %rd6, %rd1, %rd6;
        ld.global.f32 %f3, [%rd6];
        bra $L_BRS_VAL;
    $L_BRS_F16:
        shl.b64 %rd6, %rd5, 1;
        add.u64 %rd6, %rd1, %rd6;
        ld.global.f16 %h0, [%rd6];
        cvt.f32.f16 %f3, %h0;
        bra $L_BRS_VAL;
    $L_BRS_BF16:
        shl.b64 %rd6, %rd5, 1;
        add.u64 %rd6, %rd1, %rd6;
        ld.global.bf16 %h0, [%rd6];
        cvt.f32.bf16 %f3, %h0;
    $L_BRS_VAL:
        abs.f32 %f3, %f3;
        @!%p3 bra $L_BRS_MAX;
        setp.gt.f32 %p7, %f3, %f1;
        @!%p7 bra $L_BRS_MAX;
        add.u32 %r7, %r7, 1;
        bra $L_BRS_NEXT;
    $L_BRS_MAX:
        max.f32 %f2, %f2, %f3;
    $L_BRS_NEXT:
        add.u32 %r8, %r8, 1;
        bra $L_BRS_LOOP;

    $L_BRS_DONE:
        mul.wide.u32 %rd7, %r6, 4;
        add.u64 %rd8, %rd2, %rd7;
        st.global.f32 [%rd8], %f2;
        @!%p2 bra $L_BRS_EXIT;
        add.u64 %rd9, %rd3, %rd7;
        st.global.u32 [%rd9], %r7;

    $L_BRS_EXIT:
        ret;
    }

    .visible .entry amda_wheel_bnb_col_stats(
        .param .u64 a_ptr,
        .param .u64 col_stats_ptr,
        .param .f32 threshold,
        .param .u32 use_threshold,
        .param .u32 rows,
        .param .u32 cols,
        .param .u32 dtype
    )
    {
        .reg .pred %p<10>;
        .reg .b16 %h<2>;
        .reg .f32 %f<8>;
        .reg .b32 %r<10>;
        .reg .b64 %rd<10>;

        ld.param.u64 %rd1, [a_ptr];
        ld.param.u64 %rd2, [col_stats_ptr];
        ld.param.f32 %f1, [threshold];
        ld.param.u32 %r1, [use_threshold];
        ld.param.u32 %r2, [rows];
        ld.param.u32 %r3, [cols];
        ld.param.u32 %r4, [dtype];

        mov.u32 %r5, %ctaid.x;
        mov.u32 %r6, %tid.x;
        mad.lo.u32 %r7, %r5, 256, %r6;
        setp.ge.u32 %p1, %r7, %r3;
        @%p1 bra $L_BCS_EXIT;

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        setp.ne.u32 %p2, %r1, 0;
        setp.gt.f32 %p3, %f1, 0f00000000;
        and.pred %p3, %p2, %p3;
        setp.eq.u32 %p4, %r4, 0;
        setp.eq.u32 %p5, %r4, 1;

        cvt.u64.u32 %rd3, %r7;
        mov.f32 %f2, 0f00000000;
        mov.u32 %r8, 0;

    $L_BCS_LOOP:
        setp.ge.u32 %p6, %r8, %r2;
        @%p6 bra $L_BCS_DONE;
        mul.wide.u32 %rd4, %r8, %r3;
        add.u64 %rd4, %rd4, %rd3;
        @%p4 bra $L_BCS_F16;
        @%p5 bra $L_BCS_BF16;
        shl.b64 %rd5, %rd4, 2;
        add.u64 %rd5, %rd1, %rd5;
        ld.global.f32 %f3, [%rd5];
        bra $L_BCS_VAL;
    $L_BCS_F16:
        shl.b64 %rd5, %rd4, 1;
        add.u64 %rd5, %rd1, %rd5;
        ld.global.f16 %h0, [%rd5];
        cvt.f32.f16 %f3, %h0;
        bra $L_BCS_VAL;
    $L_BCS_BF16:
        shl.b64 %rd5, %rd4, 1;
        add.u64 %rd5, %rd1, %rd5;
        ld.global.bf16 %h0, [%rd5];
        cvt.f32.bf16 %f3, %h0;
    $L_BCS_VAL:
        abs.f32 %f3, %f3;
        @!%p3 bra $L_BCS_MAX;
        setp.gt.f32 %p7, %f3, %f1;
        @%p7 bra $L_BCS_NEXT;
    $L_BCS_MAX:
        max.f32 %f2, %f2, %f3;
    $L_BCS_NEXT:
        add.u32 %r8, %r8, 1;
        bra $L_BCS_LOOP;

    $L_BCS_DONE:
        shl.b64 %rd6, %rd3, 2;
        add.u64 %rd6, %rd2, %rd6;
        st.global.f32 [%rd6], %f2;

    $L_BCS_EXIT:
        ret;
    }

    .visible .entry amda_wheel_bnb_dequant_mm(
        .param .u64 c_i32_ptr,
        .param .u64 row_stats_ptr,
        .param .u64 col_stats_ptr,
        .param .u64 out_ptr,
        .param .u64 bias_ptr,
        .param .u32 rows,
        .param .u32 cols,
        .param .u32 out_dtype
    )
    {
        .reg .pred %p<6>;
        .reg .b16 %h<2>;
        .reg .s32 %s<2>;
        .reg .f32 %f<8>;
        .reg .b32 %r<10>;
        .reg .b64 %rd<12>;

        ld.param.u64 %rd1, [c_i32_ptr];
        ld.param.u64 %rd2, [row_stats_ptr];
        ld.param.u64 %rd3, [col_stats_ptr];
        ld.param.u64 %rd4, [out_ptr];
        ld.param.u64 %rd5, [bias_ptr];
        ld.param.u32 %r1, [rows];
        ld.param.u32 %r2, [cols];
        ld.param.u32 %r3, [out_dtype];

        mov.u32 %r4, %ctaid.x;
        mov.u32 %r5, %tid.x;
        mad.lo.u32 %r6, %r4, 256, %r5;
        mul.lo.u32 %r7, %r1, %r2;
        setp.ge.u32 %p1, %r6, %r7;
        @%p1 bra $L_BDM_EXIT;

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;
        setp.ne.u64 %p2, %rd5, 0;
        @%p2 cvta.to.global.u64 %rd5, %rd5;

        div.u32 %r8, %r6, %r2;
        rem.u32 %r9, %r6, %r2;

        mul.wide.u32 %rd6, %r6, 4;
        add.u64 %rd7, %rd1, %rd6;
        ld.global.s32 %s0, [%rd7];
        cvt.rn.f32.s32 %f1, %s0;

        mul.wide.u32 %rd7, %r8, 4;
        add.u64 %rd7, %rd2, %rd7;
        ld.global.f32 %f2, [%rd7];

        mul.wide.u32 %rd8, %r9, 4;
        add.u64 %rd8, %rd3, %rd8;
        ld.global.f32 %f3, [%rd8];

        // 1.0 / (127.0 * 127.0) = 6.2000124e-5 = 0f38820408
        mul.f32 %f4, %f1, %f2;
        mul.f32 %f4, %f4, %f3;
        mul.f32 %f4, %f4, 0f38820408;

        setp.eq.u32 %p3, %r3, 0;
        setp.eq.u32 %p4, %r3, 1;
        @!%p2 bra $L_BDM_ST;
        @%p3 bra $L_BDM_BIAS_F16;
        @%p4 bra $L_BDM_BIAS_BF16;
        mul.wide.u32 %rd9, %r9, 4;
        add.u64 %rd9, %rd5, %rd9;
        ld.global.f32 %f5, [%rd9];
        add.f32 %f4, %f4, %f5;
        bra $L_BDM_ST;
    $L_BDM_BIAS_F16:
        mul.wide.u32 %rd9, %r9, 2;
        add.u64 %rd9, %rd5, %rd9;
        ld.global.f16 %h0, [%rd9];
        cvt.f32.f16 %f5, %h0;
        add.f32 %f4, %f4, %f5;
        bra $L_BDM_ST;
    $L_BDM_BIAS_BF16:
        mul.wide.u32 %rd9, %r9, 2;
        add.u64 %rd9, %rd5, %rd9;
        ld.global.bf16 %h0, [%rd9];
        cvt.f32.bf16 %f5, %h0;
        add.f32 %f4, %f4, %f5;

    $L_BDM_ST:
        @%p3 bra $L_BDM_ST_F16;
        @%p4 bra $L_BDM_ST_BF16;
        add.u64 %rd10, %rd4, %rd6;
        st.global.f32 [%rd10], %f4;
        bra $L_BDM_EXIT;
    $L_BDM_ST_F16:
        cvt.rn.f16.f32 %h0, %f4;
        mul.wide.u32 %rd10, %r6, 2;
        add.u64 %rd10, %rd4, %rd10;
        st.global.f16 [%rd10], %h0;
        bra $L_BDM_EXIT;
    $L_BDM_ST_BF16:
        cvt.rn.bf16.f32 %h0, %f4;
        mul.wide.u32 %rd10, %r6, 2;
        add.u64 %rd10, %rd4, %rd10;
        st.global.bf16 [%rd10], %h0;

    $L_BDM_EXIT:
        ret;
    }

    // =========================================================================
    // 9. vllm._C / sgl_kernel: gelu_and_mul & gelu_tanh_and_mul
    // =========================================================================
    .visible .entry amda_wk_gelu_and_mul(
        .param .u64 out_ptr,
        .param .u64 in_ptr,
        .param .u32 num_tokens,
        .param .u32 d,
        .param .u64 in_row_stride,
        .param .u64 out_row_stride,
        .param .u32 use_tanh,
        .param .u32 dtype
    )
    {
        .reg .pred %p<6>;
        .reg .b16 %h<4>;
        .reg .f32 %f<12>;
        .reg .b32 %r<12>;
        .reg .b64 %rd<16>;

        ld.param.u64 %rd1, [out_ptr];
        ld.param.u64 %rd2, [in_ptr];
        ld.param.u32 %r1, [num_tokens];
        ld.param.u32 %r2, [d];
        ld.param.u64 %rd3, [in_row_stride];
        ld.param.u64 %rd4, [out_row_stride];
        ld.param.u32 %r3, [use_tanh];
        ld.param.u32 %r4, [dtype];

        mov.u32 %r5, %ctaid.x;
        mov.u32 %r6, %tid.x;
        mad.lo.u32 %r7, %r5, 256, %r6;
        mul.lo.u32 %r8, %r1, %r2;
        setp.ge.u32 %p1, %r7, %r8;
        @%p1 bra $L_GELU_EXIT;

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;

        div.u32 %r9, %r7, %r2;
        rem.u32 %r10, %r7, %r2;
        cvt.u64.u32 %rd5, %r9;
        cvt.u64.u32 %rd6, %r10;
        cvt.u64.u32 %rd7, %r2;

        mul.lo.u64 %rd8, %rd5, %rd3;
        add.u64 %rd9, %rd8, %rd6;
        add.u64 %rd10, %rd9, %rd7;
        mul.lo.u64 %rd11, %rd5, %rd4;
        add.u64 %rd11, %rd11, %rd6;

        setp.eq.u32 %p2, %r4, 0;
        setp.eq.u32 %p3, %r4, 1;
        @%p2 bra $L_GELU_LD_F16;
        @%p3 bra $L_GELU_LD_BF16;

        shl.b64 %rd12, %rd9, 2;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f32 %f1, [%rd12];
        shl.b64 %rd13, %rd10, 2;
        add.u64 %rd13, %rd2, %rd13;
        ld.global.f32 %f2, [%rd13];
        bra $L_GELU_COMP;

    $L_GELU_LD_F16:
        shl.b64 %rd12, %rd9, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f16 %h0, [%rd12];
        cvt.f32.f16 %f1, %h0;
        shl.b64 %rd13, %rd10, 1;
        add.u64 %rd13, %rd2, %rd13;
        ld.global.f16 %h1, [%rd13];
        cvt.f32.f16 %f2, %h1;
        bra $L_GELU_COMP;

    $L_GELU_LD_BF16:
        shl.b64 %rd12, %rd9, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.bf16 %h0, [%rd12];
        cvt.f32.bf16 %f1, %h0;
        shl.b64 %rd13, %rd10, 1;
        add.u64 %rd13, %rd2, %rd13;
        ld.global.bf16 %h1, [%rd13];
        cvt.f32.bf16 %f2, %h1;

    $L_GELU_COMP:
        setp.ne.u32 %p4, %r3, 0;
        @%p4 bra $L_GELU_TANH;

        // Exact erf GeLU: 0.5 * x * (1 + erf(x * 0.70710678))
        mul.f32 %f3, %f1, 0f3F3504F3;
        abs.f32 %f4, %f3;
        min.f32 %f4, %f4, 0f41100000;
        fma.rn.f32 %f5, %f4, 0f3EA7BA05, 0f3F800000;
        div.rn.f32 %f5, 0f3F800000, %f5;
        mov.f32 %f6, 0f3F87DC22;
        fma.rn.f32 %f6, %f6, %f5, 0fBFBA00E3;
        fma.rn.f32 %f6, %f6, %f5, 0f3FB5F0E3;
        fma.rn.f32 %f6, %f6, %f5, 0fBE91A98E;
        fma.rn.f32 %f6, %f6, %f5, 0f3E827906;
        mul.f32 %f6, %f6, %f5;
        mul.f32 %f7, %f4, %f4;
        mul.f32 %f7, %f7, 0fBFB8AA3B;
        ex2.approx.f32 %f7, %f7;
        mul.f32 %f8, %f6, %f7;
        sub.f32 %f8, 0f3F800000, %f8;
        setp.lt.f32 %p5, %f3, 0f00000000;
        @%p5 neg.f32 %f8, %f8;
        add.f32 %f8, %f8, 0f3F800000;
        mul.f32 %f9, %f1, 0f3F000000;
        mul.f32 %f9, %f9, %f8;
        bra $L_GELU_ST;

    $L_GELU_TANH:
        // Tanh GeLU: x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 * x^3)))
        mul.f32 %f3, %f1, %f1;
        mul.f32 %f3, %f3, %f1;
        fma.rn.f32 %f4, %f3, 0f3D372713, %f1;
        mul.f32 %f4, %f4, 0fC013574A;
        min.f32 %f4, %f4, 0f42B00000;
        ex2.approx.f32 %f5, %f4;
        add.f32 %f5, %f5, 0f3F800000;
        div.rn.f32 %f9, %f1, %f5;

    $L_GELU_ST:
        mul.f32 %f10, %f9, %f2;
        @%p2 bra $L_GELU_ST_F16;
        @%p3 bra $L_GELU_ST_BF16;
        shl.b64 %rd14, %rd11, 2;
        add.u64 %rd14, %rd1, %rd14;
        st.global.f32 [%rd14], %f10;
        bra $L_GELU_EXIT;
    $L_GELU_ST_F16:
        cvt.rn.f16.f32 %h2, %f10;
        shl.b64 %rd14, %rd11, 1;
        add.u64 %rd14, %rd1, %rd14;
        st.global.f16 [%rd14], %h2;
        bra $L_GELU_EXIT;
    $L_GELU_ST_BF16:
        cvt.rn.bf16.f32 %h2, %f10;
        shl.b64 %rd14, %rd11, 1;
        add.u64 %rd14, %rd1, %rd14;
        st.global.bf16 [%rd14], %h2;

    $L_GELU_EXIT:
        ret;
    }

    // =========================================================================
    // 10. vllm._C / sgl_kernel: MoE topk_softmax (1 block of 64 threads per token)
    // =========================================================================
    .visible .entry amda_wk_topk_softmax(
        .param .u64 weights_ptr,
        .param .u64 indices_ptr,
        .param .u64 gating_ptr,
        .param .u32 num_experts,
        .param .u32 topk,
        .param .u32 renormalize,
        .param .u32 dtype
    )
    {
        .shared .align 4 .b8 s_tk[640];
        .reg .pred %p<12>;
        .reg .b16 %h<2>;
        .reg .f32 %f<16>;
        .reg .b32 %r<26>;
        .reg .b64 %rd<14>;

        ld.param.u64 %rd1, [weights_ptr];
        ld.param.u64 %rd2, [indices_ptr];
        ld.param.u64 %rd3, [gating_ptr];
        ld.param.u32 %r1, [num_experts];
        ld.param.u32 %r2, [topk];
        ld.param.u32 %r3, [renormalize];
        ld.param.u32 %r4, [dtype];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;

        mov.u32 %r5, %ctaid.x;
        mov.u32 %r6, %tid.x;
        mul.wide.u32 %rd4, %r5, %r1;
        mul.wide.u32 %rd5, %r5, %r2;

        setp.eq.u32 %p1, %r4, 0;
        setp.eq.u32 %p2, %r4, 1;

        mov.u32 %r7, s_tk;
        shl.b32 %r8, %r6, 2;
        add.u32 %r9, %r7, %r8;       // &s_val[tid]
        add.u32 %r10, %r9, 256;      // &s_idx[tid]

        // Single-pass Wave64 register fast path for num_experts <= 256 (1 global load pass).
        setp.le.u32 %p10, %r1, 256;
        @!%p10 bra $L_TK_SLOW;

        mov.f32 %f12, 0fFF800000;
        mov.f32 %f13, 0fFF800000;
        mov.f32 %f14, 0fFF800000;
        mov.f32 %f15, 0fFF800000;
        mov.u32 %r25, 0;             // 4-bit valid/unselected slot mask

        // Load slot 0: idx = tid
        setp.lt.u32 %p3, %r6, %r1;
        @!%p3 bra $L_TKF_L1;
        or.b32 %r25, %r25, 1;
        cvt.u64.u32 %rd6, %r6;
        add.u64 %rd6, %rd4, %rd6;
        @%p1 bra $L_TKF_L0_F16;
        @%p2 bra $L_TKF_L0_BF16;
        shl.b64 %rd7, %rd6, 2;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f32 %f12, [%rd7];
        bra $L_TKF_L1;
    $L_TKF_L0_F16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f16 %h0, [%rd7];
        cvt.f32.f16 %f12, %h0;
        bra $L_TKF_L1;
    $L_TKF_L0_BF16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.bf16 %h0, [%rd7];
        cvt.f32.bf16 %f12, %h0;

    $L_TKF_L1:
        add.u32 %r11, %r6, 64;
        setp.lt.u32 %p3, %r11, %r1;
        @!%p3 bra $L_TKF_L2;
        or.b32 %r25, %r25, 2;
        cvt.u64.u32 %rd6, %r11;
        add.u64 %rd6, %rd4, %rd6;
        @%p1 bra $L_TKF_L1_F16;
        @%p2 bra $L_TKF_L1_BF16;
        shl.b64 %rd7, %rd6, 2;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f32 %f13, [%rd7];
        bra $L_TKF_L2;
    $L_TKF_L1_F16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f16 %h0, [%rd7];
        cvt.f32.f16 %f13, %h0;
        bra $L_TKF_L2;
    $L_TKF_L1_BF16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.bf16 %h0, [%rd7];
        cvt.f32.bf16 %f13, %h0;

    $L_TKF_L2:
        add.u32 %r11, %r6, 128;
        setp.lt.u32 %p3, %r11, %r1;
        @!%p3 bra $L_TKF_L3;
        or.b32 %r25, %r25, 4;
        cvt.u64.u32 %rd6, %r11;
        add.u64 %rd6, %rd4, %rd6;
        @%p1 bra $L_TKF_L2_F16;
        @%p2 bra $L_TKF_L2_BF16;
        shl.b64 %rd7, %rd6, 2;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f32 %f14, [%rd7];
        bra $L_TKF_L3;
    $L_TKF_L2_F16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f16 %h0, [%rd7];
        cvt.f32.f16 %f14, %h0;
        bra $L_TKF_L3;
    $L_TKF_L2_BF16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.bf16 %h0, [%rd7];
        cvt.f32.bf16 %f14, %h0;

    $L_TKF_L3:
        add.u32 %r11, %r6, 192;
        setp.lt.u32 %p3, %r11, %r1;
        @!%p3 bra $L_TKF_MAX;
        or.b32 %r25, %r25, 8;
        cvt.u64.u32 %rd6, %r11;
        add.u64 %rd6, %rd4, %rd6;
        @%p1 bra $L_TKF_L3_F16;
        @%p2 bra $L_TKF_L3_BF16;
        shl.b64 %rd7, %rd6, 2;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f32 %f15, [%rd7];
        bra $L_TKF_MAX;
    $L_TKF_L3_F16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f16 %h0, [%rd7];
        cvt.f32.f16 %f15, %h0;
        bra $L_TKF_MAX;
    $L_TKF_L3_BF16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.bf16 %h0, [%rd7];
        cvt.f32.bf16 %f15, %h0;

    $L_TKF_MAX:
        // Row max via 8x8 LDS reduction (2 barriers instead of 7).
        max.f32 %f1, %f12, %f13;
        max.f32 %f2, %f14, %f15;
        max.f32 %f1, %f1, %f2;
        st.shared.f32 [%r9], %f1;
        bar.sync 0;

        setp.lt.u32 %p3, %r6, 8;
        @!%p3 bra $L_TKF_MAX_S2;
        ld.shared.f32 %f1, [%r9];
        ld.shared.f32 %f2, [%r9 + 32];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 64];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 96];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 128];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 160];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 192];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 224];
        max.f32 %f1, %f1, %f2;
        st.shared.f32 [%r9], %f1;
    $L_TKF_MAX_S2:
        bar.sync 0;
        setp.eq.u32 %p3, %r6, 0;
        @!%p3 bra $L_TKF_SUM;
        ld.shared.f32 %f1, [%r7];
        ld.shared.f32 %f2, [%r7 + 4];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 8];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 12];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 16];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 20];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 24];
        max.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 28];
        max.f32 %f1, %f1, %f2;
        st.shared.f32 [%r7 + 512], %f1; // broadcast row_max

    $L_TKF_SUM:
        bar.sync 0;
        ld.shared.f32 %f4, [%r7 + 512]; // row_max
        mov.f32 %f1, 0f00000000;
        and.b32 %r12, %r25, 1;
        setp.ne.u32 %p3, %r12, 0;
        @!%p3 bra $L_TKF_S1;
        sub.f32 %f2, %f12, %f4;
        mul.f32 %f2, %f2, 0f3FB8AA3B;
        ex2.approx.f32 %f2, %f2;
        add.f32 %f1, %f1, %f2;
    $L_TKF_S1:
        and.b32 %r12, %r25, 2;
        setp.ne.u32 %p3, %r12, 0;
        @!%p3 bra $L_TKF_S2;
        sub.f32 %f2, %f13, %f4;
        mul.f32 %f2, %f2, 0f3FB8AA3B;
        ex2.approx.f32 %f2, %f2;
        add.f32 %f1, %f1, %f2;
    $L_TKF_S2:
        and.b32 %r12, %r25, 4;
        setp.ne.u32 %p3, %r12, 0;
        @!%p3 bra $L_TKF_S3;
        sub.f32 %f2, %f14, %f4;
        mul.f32 %f2, %f2, 0f3FB8AA3B;
        ex2.approx.f32 %f2, %f2;
        add.f32 %f1, %f1, %f2;
    $L_TKF_S3:
        and.b32 %r12, %r25, 8;
        setp.ne.u32 %p3, %r12, 0;
        @!%p3 bra $L_TKF_SUM_R1;
        sub.f32 %f2, %f15, %f4;
        mul.f32 %f2, %f2, 0f3FB8AA3B;
        ex2.approx.f32 %f2, %f2;
        add.f32 %f1, %f1, %f2;

    $L_TKF_SUM_R1:
        st.shared.f32 [%r9], %f1;
        bar.sync 0;
        setp.lt.u32 %p3, %r6, 8;
        @!%p3 bra $L_TKF_SUM_R2;
        ld.shared.f32 %f1, [%r9];
        ld.shared.f32 %f2, [%r9 + 32];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 64];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 96];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 128];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 160];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 192];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r9 + 224];
        add.f32 %f1, %f1, %f2;
        st.shared.f32 [%r9], %f1;
    $L_TKF_SUM_R2:
        bar.sync 0;
        setp.eq.u32 %p3, %r6, 0;
        @!%p3 bra $L_TKF_SEL_INIT;
        ld.shared.f32 %f1, [%r7];
        ld.shared.f32 %f2, [%r7 + 4];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 8];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 12];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 16];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 20];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 24];
        add.f32 %f1, %f1, %f2;
        ld.shared.f32 %f2, [%r7 + 28];
        add.f32 %f1, %f1, %f2;
        div.rn.f32 %f5, 0f3F800000, %f1;
        st.shared.f32 [%r7 + 516], %f5; // broadcast inv_sum_exp

    $L_TKF_SEL_INIT:
        bar.sync 0;
        ld.shared.f32 %f5, [%r7 + 516];
        mov.f32 %f6, 0f00000000;         // topk_sum (thread 0)
        mov.u32 %r14, 0;                 // k = 0..topk

    $L_TKF_K_LOOP:
        setp.ge.u32 %p3, %r14, %r2;
        @%p3 bra $L_TK_RENORM;

        // Local best across thread's 4 register slots in ascending index order.
        mov.f32 %f1, 0fFF800000;
        mov.u32 %r15, 4294967295;
        and.b32 %r12, %r25, 1;
        setp.ne.u32 %p4, %r12, 0;
        @!%p4 bra $L_TKF_C1;
        mov.f32 %f1, %f12;
        mov.u32 %r15, %r6;
    $L_TKF_C1:
        and.b32 %r12, %r25, 2;
        setp.ne.u32 %p4, %r12, 0;
        @!%p4 bra $L_TKF_C2;
        setp.eq.u32 %p5, %r15, 4294967295;
        @%p5 bra $L_TKF_C1_TAKE;
        setp.gt.f32 %p5, %f13, %f1;
        @!%p5 bra $L_TKF_C2;
    $L_TKF_C1_TAKE:
        mov.f32 %f1, %f13;
        add.u32 %r15, %r6, 64;
    $L_TKF_C2:
        and.b32 %r12, %r25, 4;
        setp.ne.u32 %p4, %r12, 0;
        @!%p4 bra $L_TKF_C3;
        setp.eq.u32 %p5, %r15, 4294967295;
        @%p5 bra $L_TKF_C2_TAKE;
        setp.gt.f32 %p5, %f14, %f1;
        @!%p5 bra $L_TKF_C3;
    $L_TKF_C2_TAKE:
        mov.f32 %f1, %f14;
        add.u32 %r15, %r6, 128;
    $L_TKF_C3:
        and.b32 %r12, %r25, 8;
        setp.ne.u32 %p4, %r12, 0;
        @!%p4 bra $L_TKF_ARG_ST;
        setp.eq.u32 %p5, %r15, 4294967295;
        @%p5 bra $L_TKF_C3_TAKE;
        setp.gt.f32 %p5, %f15, %f1;
        @!%p5 bra $L_TKF_ARG_ST;
    $L_TKF_C3_TAKE:
        mov.f32 %f1, %f15;
        add.u32 %r15, %r6, 192;

    $L_TKF_ARG_ST:
        st.shared.f32 [%r9], %f1;
        st.shared.u32 [%r10], %r15;
        bar.sync 0;

        // 8x8 LDS argmax reduction with exact smallest-index tie breaking.
        setp.lt.u32 %p4, %r6, 8;
        @!%p4 bra $L_TKF_ARG_S2;
        mov.u32 %r12, 1;
    $L_TKF_AR1_LP:
        setp.ge.u32 %p5, %r12, 8;
        @%p5 bra $L_TKF_AR1_DONE;
        shl.b32 %r13, %r12, 5;       // stride = s * 8 * 4 bytes
        add.u32 %r16, %r9, %r13;
        add.u32 %r17, %r10, %r13;
        ld.shared.u32 %r18, [%r17];
        setp.eq.u32 %p6, %r18, 4294967295;
        @%p6 bra $L_TKF_AR1_NEXT;
        ld.shared.f32 %f2, [%r16];
        setp.eq.u32 %p7, %r15, 4294967295;
        @%p7 bra $L_TKF_AR1_TAKE;
        setp.gt.f32 %p7, %f2, %f1;
        @%p7 bra $L_TKF_AR1_TAKE;
        setp.eq.f32 %p7, %f2, %f1;
        setp.lt.u32 %p8, %r18, %r15;
        and.pred %p7, %p7, %p8;
        @!%p7 bra $L_TKF_AR1_NEXT;
    $L_TKF_AR1_TAKE:
        mov.f32 %f1, %f2;
        mov.u32 %r15, %r18;
    $L_TKF_AR1_NEXT:
        add.u32 %r12, %r12, 1;
        bra $L_TKF_AR1_LP;
    $L_TKF_AR1_DONE:
        st.shared.f32 [%r9], %f1;
        st.shared.u32 [%r10], %r15;

    $L_TKF_ARG_S2:
        bar.sync 0;
        setp.eq.u32 %p4, %r6, 0;
        @!%p4 bra $L_TKF_MARK;
        mov.u32 %r12, 1;
    $L_TKF_AR2_LP:
        setp.ge.u32 %p5, %r12, 8;
        @%p5 bra $L_TKF_AR2_WRITE;
        shl.b32 %r13, %r12, 2;
        add.u32 %r16, %r7, %r13;
        add.u32 %r17, %r16, 256;
        ld.shared.u32 %r18, [%r17];
        setp.eq.u32 %p6, %r18, 4294967295;
        @%p6 bra $L_TKF_AR2_NEXT;
        ld.shared.f32 %f2, [%r16];
        setp.eq.u32 %p7, %r15, 4294967295;
        @%p7 bra $L_TKF_AR2_TAKE;
        setp.gt.f32 %p7, %f2, %f1;
        @%p7 bra $L_TKF_AR2_TAKE;
        setp.eq.f32 %p7, %f2, %f1;
        setp.lt.u32 %p8, %r18, %r15;
        and.pred %p7, %p7, %p8;
        @!%p7 bra $L_TKF_AR2_NEXT;
    $L_TKF_AR2_TAKE:
        mov.f32 %f1, %f2;
        mov.u32 %r15, %r18;
    $L_TKF_AR2_NEXT:
        add.u32 %r12, %r12, 1;
        bra $L_TKF_AR2_LP;

    $L_TKF_AR2_WRITE:
        st.shared.u32 [%r7 + 520], %r15; // broadcast winning expert index
        sub.f32 %f7, %f1, %f4;
        mul.f32 %f7, %f7, 0f3FB8AA3B;
        ex2.approx.f32 %f7, %f7;
        mul.f32 %f7, %f7, %f5;
        add.f32 %f6, %f6, %f7;

        cvt.u64.u32 %rd8, %r14;
        add.u64 %rd8, %rd5, %rd8;
        shl.b64 %rd8, %rd8, 2;
        add.u64 %rd9, %rd2, %rd8;
        st.global.u32 [%rd9], %r15;
        add.u64 %rd10, %rd1, %rd8;
        st.global.f32 [%rd10], %f7;

    $L_TKF_MARK:
        bar.sync 0;
        ld.shared.u32 %r11, [%r7 + 520];
        and.b32 %r12, %r11, 63;
        setp.eq.u32 %p4, %r12, %r6;
        setp.ne.u32 %p5, %r11, 4294967295;
        and.pred %p4, %p4, %p5;
        @!%p4 bra $L_TKF_K_NEXT;
        shr.u32 %r12, %r11, 6;
        shl.b32 %r13, 1, %r12;
        not.b32 %r13, %r13;
        and.b32 %r25, %r25, %r13;
    $L_TKF_K_NEXT:
        add.u32 %r14, %r14, 1;
        bra $L_TKF_K_LOOP;

    $L_TK_SLOW:
        setp.lt.u32 %p3, %r6, 32;
        @!%p3 bra $L_TK_CLR_DONE;
        add.u32 %r11, %r9, 512;
        st.shared.u32 [%r11], 0;
    $L_TK_CLR_DONE:

        // Pass 1: find row max logit
        mov.f32 %f1, 0fFF800000;
        mov.u32 %r11, %r6;
    $L_TK_MAX_LP:
        setp.ge.u32 %p3, %r11, %r1;
        @%p3 bra $L_TK_MAX_RED;
        cvt.u64.u32 %rd6, %r11;
        add.u64 %rd6, %rd4, %rd6;
        @%p1 bra $L_TK_M_F16;
        @%p2 bra $L_TK_M_BF16;
        shl.b64 %rd7, %rd6, 2;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f32 %f2, [%rd7];
        bra $L_TK_M_GOT;
    $L_TK_M_F16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f16 %h0, [%rd7];
        cvt.f32.f16 %f2, %h0;
        bra $L_TK_M_GOT;
    $L_TK_M_BF16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.bf16 %h0, [%rd7];
        cvt.f32.bf16 %f2, %h0;
    $L_TK_M_GOT:
        max.f32 %f1, %f1, %f2;
        add.u32 %r11, %r11, 64;
        bra $L_TK_MAX_LP;

    $L_TK_MAX_RED:
        st.shared.f32 [%r9], %f1;
        bar.sync 0;
        mov.u32 %r12, 32;
    $L_TK_MAX_TREE:
        setp.eq.u32 %p3, %r12, 0;
        @%p3 bra $L_TK_SUM_INIT;
        setp.lt.u32 %p4, %r6, %r12;
        @!%p4 bra $L_TK_MAX_SYNC;
        shl.b32 %r13, %r12, 2;
        add.u32 %r13, %r9, %r13;
        ld.shared.f32 %f2, [%r9];
        ld.shared.f32 %f3, [%r13];
        max.f32 %f2, %f2, %f3;
        st.shared.f32 [%r9], %f2;
    $L_TK_MAX_SYNC:
        bar.sync 0;
        shr.u32 %r12, %r12, 1;
        bra $L_TK_MAX_TREE;

    $L_TK_SUM_INIT:
        ld.shared.f32 %f4, [%r7]; // row_max
        mov.f32 %f1, 0f00000000;
        mov.u32 %r11, %r6;
    $L_TK_SUM_LP:
        setp.ge.u32 %p3, %r11, %r1;
        @%p3 bra $L_TK_SUM_RED;
        cvt.u64.u32 %rd6, %r11;
        add.u64 %rd6, %rd4, %rd6;
        @%p1 bra $L_TK_S_F16;
        @%p2 bra $L_TK_S_BF16;
        shl.b64 %rd7, %rd6, 2;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f32 %f2, [%rd7];
        bra $L_TK_S_GOT;
    $L_TK_S_F16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f16 %h0, [%rd7];
        cvt.f32.f16 %f2, %h0;
        bra $L_TK_S_GOT;
    $L_TK_S_BF16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.bf16 %h0, [%rd7];
        cvt.f32.bf16 %f2, %h0;
    $L_TK_S_GOT:
        sub.f32 %f2, %f2, %f4;
        mul.f32 %f2, %f2, 0f3FB8AA3B;
        ex2.approx.f32 %f2, %f2;
        add.f32 %f1, %f1, %f2;
        add.u32 %r11, %r11, 64;
        bra $L_TK_SUM_LP;

    $L_TK_SUM_RED:
        st.shared.f32 [%r9], %f1;
        bar.sync 0;
        mov.u32 %r12, 32;
    $L_TK_SUM_TREE:
        setp.eq.u32 %p3, %r12, 0;
        @%p3 bra $L_TK_SEL_START;
        setp.lt.u32 %p4, %r6, %r12;
        @!%p4 bra $L_TK_SUM_SYNC;
        shl.b32 %r13, %r12, 2;
        add.u32 %r13, %r9, %r13;
        ld.shared.f32 %f2, [%r9];
        ld.shared.f32 %f3, [%r13];
        add.f32 %f2, %f2, %f3;
        st.shared.f32 [%r9], %f2;
    $L_TK_SUM_SYNC:
        bar.sync 0;
        shr.u32 %r12, %r12, 1;
        bra $L_TK_SUM_TREE;

    $L_TK_SEL_START:
        ld.shared.f32 %f5, [%r7];
        div.rn.f32 %f5, 0f3F800000, %f5; // inv_sum_exp
        mov.f32 %f6, 0f00000000;         // topk_sum (thread 0)
        mov.u32 %r14, 0;                 // k = 0..topk

    $L_TK_K_LOOP:
        setp.ge.u32 %p3, %r14, %r2;
        @%p3 bra $L_TK_RENORM;

        mov.f32 %f1, 0fFF800000;
        mov.u32 %r15, 4294967295;
        mov.u32 %r11, %r6;

    $L_TK_SCAN:
        setp.ge.u32 %p4, %r11, %r1;
        @%p4 bra $L_TK_ARGMAX_RED;

        setp.lt.u32 %p5, %r11, 1024;
        @!%p5 bra $L_TK_CHK_GLOBAL;
        shr.u32 %r16, %r11, 5;
        shl.b32 %r16, %r16, 2;
        add.u32 %r16, %r7, %r16;
        add.u32 %r16, %r16, 512;
        ld.shared.u32 %r17, [%r16];
        and.b32 %r18, %r11, 31;
        shl.b32 %r19, 1, %r18;
        and.b32 %r17, %r17, %r19;
        setp.ne.u32 %p6, %r17, 0;
        @%p6 bra $L_TK_SCAN_NEXT;
        bra $L_TK_LOAD_CAND;

    $L_TK_CHK_GLOBAL:
        mov.u32 %r16, 0;
    $L_TK_CHK_GL_LP:
        setp.ge.u32 %p6, %r16, %r14;
        @%p6 bra $L_TK_LOAD_CAND;
        cvt.u64.u32 %rd8, %r16;
        add.u64 %rd8, %rd5, %rd8;
        shl.b64 %rd8, %rd8, 2;
        add.u64 %rd8, %rd2, %rd8;
        ld.global.u32 %r17, [%rd8];
        setp.eq.u32 %p7, %r17, %r11;
        @%p7 bra $L_TK_SCAN_NEXT;
        add.u32 %r16, %r16, 1;
        bra $L_TK_CHK_GL_LP;

    $L_TK_LOAD_CAND:
        cvt.u64.u32 %rd6, %r11;
        add.u64 %rd6, %rd4, %rd6;
        @%p1 bra $L_TK_C_F16;
        @%p2 bra $L_TK_C_BF16;
        shl.b64 %rd7, %rd6, 2;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f32 %f2, [%rd7];
        bra $L_TK_CMP_CAND;
    $L_TK_C_F16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.f16 %h0, [%rd7];
        cvt.f32.f16 %f2, %h0;
        bra $L_TK_CMP_CAND;
    $L_TK_C_BF16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd7, %rd3, %rd7;
        ld.global.bf16 %h0, [%rd7];
        cvt.f32.bf16 %f2, %h0;

    $L_TK_CMP_CAND:
        setp.eq.u32 %p8, %r15, 4294967295;
        @%p8 bra $L_TK_TAKE_CAND;
        setp.gt.f32 %p8, %f2, %f1;
        @%p8 bra $L_TK_TAKE_CAND;
        setp.eq.f32 %p8, %f2, %f1;
        setp.lt.u32 %p9, %r11, %r15;
        and.pred %p8, %p8, %p9;
        @!%p8 bra $L_TK_SCAN_NEXT;
    $L_TK_TAKE_CAND:
        mov.f32 %f1, %f2;
        mov.u32 %r15, %r11;

    $L_TK_SCAN_NEXT:
        add.u32 %r11, %r11, 64;
        bra $L_TK_SCAN;

    $L_TK_ARGMAX_RED:
        st.shared.f32 [%r9], %f1;
        st.shared.u32 [%r10], %r15;
        bar.sync 0;

        mov.u32 %r12, 32;
    $L_TK_ARG_TREE:
        setp.eq.u32 %p4, %r12, 0;
        @%p4 bra $L_TK_WRITE_K;
        setp.lt.u32 %p5, %r6, %r12;
        @!%p5 bra $L_TK_ARG_SYNC;
        shl.b32 %r13, %r12, 2;
        add.u32 %r16, %r9, %r13;
        add.u32 %r17, %r10, %r13;
        ld.shared.u32 %r18, [%r17]; // ir
        setp.eq.u32 %p6, %r18, 4294967295;
        @%p6 bra $L_TK_ARG_SYNC;
        ld.shared.u32 %r19, [%r10]; // il
        ld.shared.f32 %f2, [%r9];   // vl
        ld.shared.f32 %f3, [%r16];  // vr
        setp.eq.u32 %p7, %r19, 4294967295;
        @%p7 bra $L_TK_ARG_TAKE_R;
        setp.gt.f32 %p7, %f3, %f2;
        @%p7 bra $L_TK_ARG_TAKE_R;
        setp.eq.f32 %p7, %f3, %f2;
        setp.lt.u32 %p8, %r18, %r19;
        and.pred %p7, %p7, %p8;
        @!%p7 bra $L_TK_ARG_SYNC;
    $L_TK_ARG_TAKE_R:
        st.shared.f32 [%r9], %f3;
        st.shared.u32 [%r10], %r18;
    $L_TK_ARG_SYNC:
        bar.sync 0;
        shr.u32 %r12, %r12, 1;
        bra $L_TK_ARG_TREE;

    $L_TK_WRITE_K:
        setp.eq.u32 %p4, %r6, 0;
        @!%p4 bra $L_TK_K_SYNC;
        add.u32 %r20, %r7, 256;
        ld.shared.u32 %r21, [%r20]; // winner expert
        ld.shared.f32 %f7, [%r7];   // winner logit
        setp.ge.u32 %p5, %r21, 1024;
        @%p5 bra $L_TK_SKIP_BIT;
        shr.u32 %r22, %r21, 5;
        shl.b32 %r22, %r22, 2;
        add.u32 %r22, %r7, %r22;
        add.u32 %r22, %r22, 512;
        ld.shared.u32 %r23, [%r22];
        and.b32 %r24, %r21, 31;
        shl.b32 %r25, 1, %r24;
        or.b32 %r23, %r23, %r25;
        st.shared.u32 [%r22], %r23;
    $L_TK_SKIP_BIT:
        sub.f32 %f7, %f7, %f4;
        mul.f32 %f7, %f7, 0f3FB8AA3B;
        ex2.approx.f32 %f7, %f7;
        mul.f32 %f7, %f7, %f5;
        add.f32 %f6, %f6, %f7;

        cvt.u64.u32 %rd8, %r14;
        add.u64 %rd8, %rd5, %rd8;
        shl.b64 %rd8, %rd8, 2;
        add.u64 %rd9, %rd2, %rd8;
        st.global.u32 [%rd9], %r21;
        add.u64 %rd10, %rd1, %rd8;
        st.global.f32 [%rd10], %f7;

    $L_TK_K_SYNC:
        bar.sync 0;
        add.u32 %r14, %r14, 1;
        bra $L_TK_K_LOOP;

    $L_TK_RENORM:
        setp.ne.u32 %p4, %r3, 0;
        setp.eq.u32 %p5, %r6, 0;
        and.pred %p4, %p4, %p5;
        setp.gt.f32 %p6, %f6, 0f00000000;
        and.pred %p4, %p4, %p6;
        @!%p4 bra $L_TK_EXIT;

        div.rn.f32 %f8, 0f3F800000, %f6;
        mov.u32 %r14, 0;
    $L_TK_RN_LP:
        setp.ge.u32 %p7, %r14, %r2;
        @%p7 bra $L_TK_EXIT;
        cvt.u64.u32 %rd8, %r14;
        add.u64 %rd8, %rd5, %rd8;
        shl.b64 %rd8, %rd8, 2;
        add.u64 %rd10, %rd1, %rd8;
        ld.global.f32 %f9, [%rd10];
        mul.f32 %f9, %f9, %f8;
        st.global.f32 [%rd10], %f9;
        add.u32 %r14, %r14, 1;
        bra $L_TK_RN_LP;

    $L_TK_EXIT:
        ret;
    }

    // =========================================================================
    // 11. vllm._C: moe_align_block_size (parallel 256-thread LDS-atomic CTA)
    // =========================================================================
    .visible .entry amda_wk_moe_align_block_size(
        .param .u64 topk_ids_ptr,
        .param .u64 sorted_ids_ptr,
        .param .u64 expert_ids_ptr,
        .param .u64 post_pad_ptr,
        .param .u32 num_experts,
        .param .u32 block_size,
        .param .u32 numel,
        .param .u32 max_padded
    )
    {
        .shared .align 4 .b8 s_moe[4104];
        .reg .pred %p<6>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<8>;

        ld.param.u64 %rd1, [topk_ids_ptr];
        ld.param.u64 %rd2, [sorted_ids_ptr];
        ld.param.u64 %rd3, [expert_ids_ptr];
        ld.param.u64 %rd4, [post_pad_ptr];
        ld.param.u32 %r1, [num_experts];
        ld.param.u32 %r2, [block_size];
        ld.param.u32 %r3, [numel];
        ld.param.u32 %r4, [max_padded];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;

        mov.u32 %r5, %tid.x;
        mov.u32 %r6, s_moe;
        mov.u32 %r7, 1;

        // 1a. Zero shared per-expert histogram s_cnt[0..num_experts]
        mov.u32 %r8, %r5;
    $L_MOE_ZERO_LP:
        setp.ge.u32 %p1, %r8, %r1;
        @%p1 bra $L_MOE_PAD_START;
        shl.b32 %r10, %r8, 2;
        add.u32 %r10, %r6, %r10;
        st.shared.u32 [%r10], 0;
        add.u32 %r8, %r8, 256;
        bra $L_MOE_ZERO_LP;

        // 1b. Pre-fill sorted_token_ids[0..max_padded] with `numel` sentinel
    $L_MOE_PAD_START:
        mov.u32 %r8, %r5;
    $L_MOE_PAD_LP:
        setp.ge.u32 %p1, %r8, %r4;
        @%p1 bra $L_MOE_INIT_SYNC;
        mul.wide.u32 %rd5, %r8, 4;
        add.u64 %rd5, %rd2, %rd5;
        st.global.u32 [%rd5], %r3;
        add.u32 %r8, %r8, 256;
        bra $L_MOE_PAD_LP;

    $L_MOE_INIT_SYNC:
        bar.sync 0;

        // 2. Coalesced parallel per-expert histogram via LDS atomics
        mov.u32 %r8, %r5;
    $L_MOE_HIST_LP:
        setp.ge.u32 %p1, %r8, %r3;
        @%p1 bra $L_MOE_CNT_SYNC;
        mul.wide.u32 %rd5, %r8, 4;
        add.u64 %rd5, %rd1, %rd5;
        ld.global.u32 %r9, [%rd5];
        // Unsigned comparison skips negative (-1) masked expert IDs.
        setp.lt.u32 %p2, %r9, %r1;
        @%p2 shl.b32 %r10, %r9, 2;
        @%p2 add.u32 %r10, %r6, %r10;
        @%p2 atom.shared.add.u32 %r11, [%r10], %r7;
        add.u32 %r8, %r8, 256;
        bra $L_MOE_HIST_LP;

    $L_MOE_CNT_SYNC:
        bar.sync 0;

        // 3. Thread 0 computes block-aligned cumulative expert offsets + total post-pad count
        setp.eq.u32 %p1, %r5, 0;
        @!%p1 bra $L_MOE_PFX_SYNC;
        mov.u32 %r8, 0;
        mov.u32 %r9, 0; // acc
        sub.u32 %r12, %r2, 1;
        and.b32 %r13, %r2, %r12;
        setp.eq.u32 %p3, %r13, 0; // block_size is power of 2
        not.b32 %r14, %r12;
    $L_MOE_PFX_LP:
        setp.ge.u32 %p2, %r8, %r1;
        @%p2 bra $L_MOE_PFX_END;
        shl.b32 %r10, %r8, 2;
        add.u32 %r15, %r6, %r10;
        ld.shared.u32 %r16, [%r15];
        add.u32 %r17, %r15, 2048;
        st.shared.u32 [%r17], %r9;
        add.u32 %r16, %r16, %r12;
        @%p3 and.b32 %r16, %r16, %r14;
        @!%p3 div.u32 %r16, %r16, %r2;
        @!%p3 mul.lo.u32 %r16, %r16, %r2;
        add.u32 %r9, %r9, %r16;
        add.u32 %r8, %r8, 1;
        bra $L_MOE_PFX_LP;
    $L_MOE_PFX_END:
        shl.b32 %r10, %r1, 2;
        add.u32 %r17, %r6, %r10;
        add.u32 %r17, %r17, 2048;
        st.shared.u32 [%r17], %r9;
        st.global.u32 [%rd4], %r9;

    $L_MOE_PFX_SYNC:
        bar.sync 0;

        // 4. Parallel per-expert block-ID assignment (reads s_off[e] and s_off[e+1])
        mov.u32 %r8, %r5;
    $L_MOE_EXP_LP:
        setp.ge.u32 %p1, %r8, %r1;
        @%p1 bra $L_MOE_EXP_SYNC;
        shl.b32 %r10, %r8, 2;
        add.u32 %r17, %r6, %r10;
        add.u32 %r17, %r17, 2048;
        ld.shared.u32 %r18, [%r17];     // start
        ld.shared.u32 %r19, [%r17+4];   // end
        setp.ge.u32 %p2, %r18, %r19;
        @%p2 bra $L_MOE_EXP_NEXT;
        div.u32 %r20, %r18, %r2;
        div.u32 %r21, %r19, %r2;
    $L_MOE_BLK_LP:
        setp.ge.u32 %p3, %r20, %r21;
        @%p3 bra $L_MOE_EXP_NEXT;
        mul.wide.u32 %rd5, %r20, 4;
        add.u64 %rd5, %rd3, %rd5;
        st.global.u32 [%rd5], %r8;
        add.u32 %r20, %r20, 1;
        bra $L_MOE_BLK_LP;
    $L_MOE_EXP_NEXT:
        add.u32 %r8, %r8, 256;
        bra $L_MOE_EXP_LP;

        // Must sync before Pass 2 mutates s_off[e] with shared atomics.
    $L_MOE_EXP_SYNC:
        bar.sync 0;

        // 5. Coalesced parallel token-index scatter via LDS atomics on s_off[e]
        mov.u32 %r8, %r5;
    $L_MOE_SCAT_LP:
        setp.ge.u32 %p1, %r8, %r3;
        @%p1 bra $L_MOE_EXIT;
        mul.wide.u32 %rd5, %r8, 4;
        add.u64 %rd5, %rd1, %rd5;
        ld.global.u32 %r9, [%rd5];
        setp.lt.u32 %p2, %r9, %r1;
        @!%p2 bra $L_MOE_SCAT_NEXT;
        shl.b32 %r10, %r9, 2;
        add.u32 %r10, %r6, %r10;
        add.u32 %r10, %r10, 2048;
        atom.shared.add.u32 %r11, [%r10], %r7;
        setp.lt.u32 %p3, %r11, %r4;
        @%p3 mul.wide.u32 %rd6, %r11, 4;
        @%p3 add.u64 %rd6, %rd2, %rd6;
        @%p3 st.global.u32 [%rd6], %r8;
    $L_MOE_SCAT_NEXT:
        add.u32 %r8, %r8, 256;
        bra $L_MOE_SCAT_LP;

    $L_MOE_EXIT:
        ret;
    }

    // =========================================================================
    // 12. vllm._C / sgl_kernel: per-token & per-token-group dynamic OCP FP8 E4M3 quantize
    // =========================================================================
    .visible .entry amda_wk_group_quant_fp8(
        .param .u64 out_fp8_ptr,
        .param .u64 scales_ptr,
        .param .u64 in_ptr,
        .param .u64 scale_ub_ptr,
        .param .u32 groups_per_tok,
        .param .u32 group_size,
        .param .u64 in_row_stride,
        .param .u64 out_row_stride,
        .param .u64 scale_stride_tok,
        .param .u64 scale_stride_grp,
        .param .f32 eps,
        .param .u32 dtype
    )
    {
        .shared .align 4 .b8 s_gq[512];
        .reg .pred %p<12>;
        .reg .b16 %h<2>;
        .reg .f32 %f<10>;
        .reg .b32 %r<24>;
        .reg .b64 %rd<18>;

        ld.param.u64 %rd1, [out_fp8_ptr];
        ld.param.u64 %rd2, [scales_ptr];
        ld.param.u64 %rd3, [in_ptr];
        ld.param.u64 %rd4, [scale_ub_ptr];
        ld.param.u32 %r1, [groups_per_tok];
        ld.param.u32 %r2, [group_size];
        ld.param.u64 %rd5, [in_row_stride];
        ld.param.u64 %rd6, [out_row_stride];
        ld.param.u64 %rd7, [scale_stride_tok];
        ld.param.u64 %rd8, [scale_stride_grp];
        ld.param.f32 %f1, [eps];
        ld.param.u32 %r3, [dtype];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;

        mov.u32 %r4, %ctaid.x;
        mov.u32 %r5, %tid.x;
        div.u32 %r6, %r4, %r1; // tok
        rem.u32 %r7, %r4, %r1; // grp

        cvt.u64.u32 %rd9, %r6;
        cvt.u64.u32 %rd10, %r7;
        mul.wide.u32 %rd11, %r7, %r2;
        mul.lo.u64 %rd12, %rd9, %rd5;
        add.u64 %rd12, %rd12, %rd11; // in_base
        mul.lo.u64 %rd13, %rd9, %rd6;
        add.u64 %rd13, %rd13, %rd11; // out_base

        and.b32 %r21, %r3, 255;
        and.b32 %r22, %r3, 256;
        and.b32 %r23, %r3, 512;
        setp.eq.u32 %p1, %r21, 0;
        setp.eq.u32 %p2, %r21, 1;
        setp.ne.u32 %p9, %r22, 0;
        setp.ne.u32 %p10, %r23, 0;

        mov.f32 %f2, 0f00000000;
        mov.u32 %r8, %r5;
    $L_GQ_MAX_LP:
        setp.ge.u32 %p3, %r8, %r2;
        @%p3 bra $L_GQ_RED;
        cvt.u64.u32 %rd14, %r8;
        add.u64 %rd14, %rd12, %rd14;
        @%p1 bra $L_GQ_M_F16;
        @%p2 bra $L_GQ_M_BF16;
        shl.b64 %rd15, %rd14, 2;
        add.u64 %rd15, %rd3, %rd15;
        ld.global.f32 %f3, [%rd15];
        bra $L_GQ_M_GOT;
    $L_GQ_M_F16:
        shl.b64 %rd15, %rd14, 1;
        add.u64 %rd15, %rd3, %rd15;
        ld.global.f16 %h0, [%rd15];
        cvt.f32.f16 %f3, %h0;
        bra $L_GQ_M_GOT;
    $L_GQ_M_BF16:
        shl.b64 %rd15, %rd14, 1;
        add.u64 %rd15, %rd3, %rd15;
        ld.global.bf16 %h0, [%rd15];
        cvt.f32.bf16 %f3, %h0;
    $L_GQ_M_GOT:
        abs.f32 %f3, %f3;
        max.f32 %f2, %f2, %f3;
        add.u32 %r8, %r8, 128;
        bra $L_GQ_MAX_LP;

    $L_GQ_RED:
        mov.u32 %r9, s_gq;
        shl.b32 %r10, %r5, 2;
        add.u32 %r11, %r9, %r10;
        st.shared.f32 [%r11], %f2;
        bar.sync 0;

        mov.u32 %r12, 64;
    $L_GQ_TREE:
        setp.eq.u32 %p3, %r12, 0;
        @%p3 bra $L_GQ_SCALE;
        setp.lt.u32 %p4, %r5, %r12;
        @!%p4 bra $L_GQ_SYNC;
        shl.b32 %r13, %r12, 2;
        add.u32 %r13, %r11, %r13;
        ld.shared.f32 %f3, [%r11];
        ld.shared.f32 %f4, [%r13];
        max.f32 %f3, %f3, %f4;
        st.shared.f32 [%r11], %f3;
    $L_GQ_SYNC:
        bar.sync 0;
        shr.u32 %r12, %r12, 1;
        bra $L_GQ_TREE;

    $L_GQ_SCALE:
        setp.eq.u32 %p4, %r5, 0;
        @!%p4 bra $L_GQ_BCAST;
        ld.shared.f32 %f3, [%r9];
        setp.eq.u64 %p5, %rd4, 0;
        @%p5 bra $L_GQ_NO_UB;
        cvta.to.global.u64 %rd16, %rd4;
        ld.global.f32 %f4, [%rd16];
        setp.gt.f32 %p6, %f4, 0f00000000;
        @%p6 min.f32 %f3, %f3, %f4;
    $L_GQ_NO_UB:
        max.f32 %f3, %f3, %f1;
        // scale = amax / {448.0 (OCP E4M3FN), 240.0 (FNUZ), 224.0 (FNUZ-224)}
        mov.f32 %f9, 0f43E00000;
        @%p9 mov.f32 %f9, 0f43700000;
        @%p10 mov.f32 %f9, 0f43600000;
        div.rn.f32 %f4, %f3, %f9;
        mul.lo.u64 %rd16, %rd9, %rd7;
        mul.lo.u64 %rd17, %rd10, %rd8;
        add.u64 %rd16, %rd16, %rd17;
        shl.b64 %rd16, %rd16, 2;
        add.u64 %rd16, %rd2, %rd16;
        st.global.f32 [%rd16], %f4;

        mov.f32 %f5, 0f00000000;
        setp.gt.f32 %p6, %f4, 0f00000000;
        @%p6 div.rn.f32 %f5, 0f3F800000, %f4;
        st.shared.f32 [%r9], %f5;

    $L_GQ_BCAST:
        bar.sync 0;
        ld.shared.f32 %f5, [%r9]; // inv_scale

        mov.u32 %r8, %r5;
    $L_GQ_QUANT_LP:
        setp.ge.u32 %p3, %r8, %r2;
        @%p3 bra $L_GQ_EXIT;
        cvt.u64.u32 %rd14, %r8;
        add.u64 %rd15, %rd12, %rd14;
        @%p1 bra $L_GQ_Q_F16;
        @%p2 bra $L_GQ_Q_BF16;
        shl.b64 %rd16, %rd15, 2;
        add.u64 %rd16, %rd3, %rd16;
        ld.global.f32 %f6, [%rd16];
        bra $L_GQ_ENC;
    $L_GQ_Q_F16:
        shl.b64 %rd16, %rd15, 1;
        add.u64 %rd16, %rd3, %rd16;
        ld.global.f16 %h0, [%rd16];
        cvt.f32.f16 %f6, %h0;
        bra $L_GQ_ENC;
    $L_GQ_Q_BF16:
        shl.b64 %rd16, %rd15, 1;
        add.u64 %rd16, %rd3, %rd16;
        ld.global.bf16 %h0, [%rd16];
        cvt.f32.bf16 %f6, %h0;

    $L_GQ_ENC:
        mul.f32 %f6, %f6, %f5;
        mov.b32 %r14, %f6;
        shr.u32 %r15, %r14, 24;
        and.b32 %r15, %r15, 128;
        abs.f32 %f7, %f6;
        @%p9 bra $L_GQ_ENC_FNUZ;
        setp.ge.f32 %p7, %f7, 0f43E00000;
        @%p7 mov.u32 %r16, 126;
        @%p7 bra $L_GQ_ENC_DONE;
        setp.lt.f32 %p8, %f7, 0f3C800000;
        @!%p8 bra $L_GQ_ENC_NORM;
        mul.f32 %f8, %f7, 0f44000000;
        cvt.rni.u32.f32 %r16, %f8;
        min.u32 %r16, %r16, 8;
        bra $L_GQ_ENC_DONE;
    $L_GQ_ENC_NORM:
        mov.b32 %r17, %f7;
        shr.u32 %r18, %r17, 20;
        and.b32 %r18, %r18, 1;
        add.u32 %r17, %r17, 524287;
        add.u32 %r17, %r17, %r18;
        shr.u32 %r19, %r17, 23;
        and.b32 %r19, %r19, 255;
        sub.u32 %r19, %r19, 120;
        shr.u32 %r20, %r17, 20;
        and.b32 %r20, %r20, 7;
        shl.b32 %r19, %r19, 3;
        or.b32 %r16, %r19, %r20;
        min.u32 %r16, %r16, 126;
        bra $L_GQ_ENC_DONE;
    $L_GQ_ENC_FNUZ:
        setp.ge.f32 %p7, %f7, 0f43700000;
        @%p7 mov.u32 %r16, 127;
        @%p7 bra $L_GQ_ENC_FNUZ_DONE;
        setp.lt.f32 %p8, %f7, 0f3C000000;
        @!%p8 bra $L_GQ_ENC_FNUZ_NORM;
        mul.f32 %f8, %f7, 0f44800000;
        cvt.rni.u32.f32 %r16, %f8;
        min.u32 %r16, %r16, 8;
        bra $L_GQ_ENC_FNUZ_DONE;
    $L_GQ_ENC_FNUZ_NORM:
        mov.b32 %r17, %f7;
        shr.u32 %r18, %r17, 20;
        and.b32 %r18, %r18, 1;
        add.u32 %r17, %r17, 524287;
        add.u32 %r17, %r17, %r18;
        shr.u32 %r19, %r17, 23;
        and.b32 %r19, %r19, 255;
        sub.u32 %r19, %r19, 119;
        shr.u32 %r20, %r17, 20;
        and.b32 %r20, %r20, 7;
        shl.b32 %r19, %r19, 3;
        or.b32 %r16, %r19, %r20;
        min.u32 %r16, %r16, 127;
    $L_GQ_ENC_FNUZ_DONE:
        // float8_e4m3fnuz uses 0x80 as NaN, never -0.0; clear sign bit when magnitude == 0.
        setp.eq.u32 %p11, %r16, 0;
        @%p11 mov.u32 %r15, 0;
    $L_GQ_ENC_DONE:
        or.b32 %r16, %r15, %r16;
        add.u64 %rd17, %rd13, %rd14;
        add.u64 %rd17, %rd1, %rd17;
        st.global.u8 [%rd17], %r16;

        add.u32 %r8, %r8, 128;
        bra $L_GQ_QUANT_LP;

    $L_GQ_EXIT:
        ret;
    }

    // =========================================================================
    // 13. vllm._C.cutlass_scaled_mm / sgl_kernel.bmm_fp8: strided/batched OCP FP8 E4M3 GEMM
    // =========================================================================
    .visible .entry amda_wk_scaled_mm_fp8(
        .param .u64 out_ptr,
        .param .u64 a_ptr,
        .param .u64 b_ptr,
        .param .u64 scale_a_ptr,
        .param .u64 scale_b_ptr,
        .param .u64 bias_ptr,
        .param .u32 batch_offset,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u64 a_sb,
        .param .u64 a_sm,
        .param .u64 a_sk,
        .param .u64 b_sb,
        .param .u64 b_sk,
        .param .u64 b_sn,
        .param .u64 o_sb,
        .param .u64 o_sm,
        .param .u32 sa_mode,
        .param .u32 sb_mode,
        .param .u32 bias_dtype,
        .param .u32 out_dtype
    )
    {
        .reg .pred %p<8>;
        .reg .b16 %h<2>;
        .reg .f32 %f<10>;
        .reg .b32 %r<24>;
        .reg .b64 %rd<22>;

        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        mov.u32 %r3, %ctaid.x;
        mov.u32 %r4, %tid.x;
        mad.lo.u32 %r5, %r3, 16, %r4; // col
        mov.u32 %r3, %ctaid.y;
        mov.u32 %r4, %tid.y;
        mad.lo.u32 %r6, %r3, 16, %r4; // row

        setp.ge.u32 %p1, %r6, %r1;
        @%p1 bra $L_FP8MM_EXIT;
        setp.ge.u32 %p1, %r5, %r2;
        @%p1 bra $L_FP8MM_EXIT;

        ld.param.u32 %r7, [batch_offset];
        mov.u32 %r8, %ctaid.z;
        add.u32 %r8, %r8, %r7; // batch idx

        ld.param.u64 %rd1, [out_ptr];
        ld.param.u64 %rd2, [a_ptr];
        ld.param.u64 %rd3, [b_ptr];
        ld.param.u64 %rd4, [scale_a_ptr];
        ld.param.u64 %rd5, [scale_b_ptr];
        ld.param.u64 %rd6, [bias_ptr];
        ld.param.u32 %r9, [k];
        ld.param.u64 %rd7, [a_sb];
        ld.param.u64 %rd8, [a_sm];
        ld.param.u64 %rd9, [a_sk];
        ld.param.u64 %rd10, [b_sb];
        ld.param.u64 %rd11, [b_sk];
        ld.param.u64 %rd12, [b_sn];
        ld.param.u64 %rd13, [o_sb];
        ld.param.u64 %rd14, [o_sm];

        cvta.to.global.u64 %rd1, %rd1;
        cvt.u64.u32 %rd15, %r8; // batch
        cvt.u64.u32 %rd16, %r6; // row
        cvt.u64.u32 %rd17, %r5; // col

        mov.f32 %f1, 0f00000000;
        setp.eq.u32 %p1, %r9, 0;
        @%p1 bra $L_FP8MM_POST;

        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;

        mul.lo.u64 %rd18, %rd15, %rd7;
        mul.lo.u64 %rd19, %rd16, %rd8;
        add.u64 %rd18, %rd18, %rd19;
        add.u64 %rd18, %rd2, %rd18; // &A[b, row, 0]

        mul.lo.u64 %rd19, %rd15, %rd10;
        mul.lo.u64 %rd20, %rd17, %rd12;
        add.u64 %rd19, %rd19, %rd20;
        add.u64 %rd19, %rd3, %rd19; // &B[b, 0, col]

        mov.u32 %r10, 0;
    $L_FP8MM_K_LP:
        setp.ge.u32 %p1, %r10, %r9;
        @%p1 bra $L_FP8MM_POST;

        ld.global.u8 %r11, [%rd18];
        ld.global.u8 %r12, [%rd19];

        // Decode A byte (%r11) -> %f2
        and.b32 %r13, %r11, 128;
        shl.b32 %r14, %r13, 24;
        shr.u32 %r15, %r11, 3;
        and.b32 %r15, %r15, 15;
        and.b32 %r16, %r11, 7;
        setp.eq.u32 %p2, %r15, 0;
        @!%p2 bra $L_FP8MM_A_NORM;
        cvt.rn.f32.u32 %f2, %r16;
        mul.f32 %f2, %f2, 0f3B000000;
        setp.ne.u32 %p3, %r13, 0;
        @%p3 neg.f32 %f2, %f2;
        bra $L_FP8MM_DEC_B;
    $L_FP8MM_A_NORM:
        setp.eq.u32 %p2, %r15, 15;
        setp.eq.u32 %p3, %r16, 7;
        and.pred %p2, %p2, %p3;
        @%p2 mov.f32 %f2, 0f7FC00000;
        @%p2 bra $L_FP8MM_DEC_B;
        add.u32 %r15, %r15, 120;
        shl.b32 %r15, %r15, 23;
        shl.b32 %r16, %r16, 20;
        or.b32 %r14, %r14, %r15;
        or.b32 %r14, %r14, %r16;
        mov.b32 %f2, %r14;

    $L_FP8MM_DEC_B:
        // Decode B byte (%r12) -> %f3
        and.b32 %r13, %r12, 128;
        shl.b32 %r14, %r13, 24;
        shr.u32 %r15, %r12, 3;
        and.b32 %r15, %r15, 15;
        and.b32 %r16, %r12, 7;
        setp.eq.u32 %p2, %r15, 0;
        @!%p2 bra $L_FP8MM_B_NORM;
        cvt.rn.f32.u32 %f3, %r16;
        mul.f32 %f3, %f3, 0f3B000000;
        setp.ne.u32 %p3, %r13, 0;
        @%p3 neg.f32 %f3, %f3;
        bra $L_FP8MM_FMA;
    $L_FP8MM_B_NORM:
        setp.eq.u32 %p2, %r15, 15;
        setp.eq.u32 %p3, %r16, 7;
        and.pred %p2, %p2, %p3;
        @%p2 mov.f32 %f3, 0f7FC00000;
        @%p2 bra $L_FP8MM_FMA;
        add.u32 %r15, %r15, 120;
        shl.b32 %r15, %r15, 23;
        shl.b32 %r16, %r16, 20;
        or.b32 %r14, %r14, %r15;
        or.b32 %r14, %r14, %r16;
        mov.b32 %f3, %r14;

    $L_FP8MM_FMA:
        fma.rn.f32 %f1, %f2, %f3, %f1;
        add.u64 %rd18, %rd18, %rd9;
        add.u64 %rd19, %rd19, %rd11;
        add.u32 %r10, %r10, 1;
        bra $L_FP8MM_K_LP;

    $L_FP8MM_POST:
        ld.param.u32 %r17, [sa_mode];
        ld.param.u32 %r18, [sb_mode];
        ld.param.u32 %r19, [bias_dtype];
        ld.param.u32 %r20, [out_dtype];

        mov.f32 %f4, 0f3F800000;
        setp.eq.u64 %p1, %rd4, 0;
        @%p1 bra $L_FP8MM_SB;
        cvta.to.global.u64 %rd4, %rd4;
        mov.u32 %r21, 0;
        setp.eq.u32 %p2, %r17, 1;
        mad.lo.u32 %r22, %r8, %r1, %r6;
        @%p2 mov.u32 %r21, %r22;
        setp.eq.u32 %p2, %r17, 2;
        @%p2 mov.u32 %r21, %r8;
        mul.wide.u32 %rd20, %r21, 4;
        add.u64 %rd20, %rd4, %rd20;
        ld.global.f32 %f4, [%rd20];

    $L_FP8MM_SB:
        mov.f32 %f5, 0f3F800000;
        setp.eq.u64 %p1, %rd5, 0;
        @%p1 bra $L_FP8MM_APPLY_SC;
        cvta.to.global.u64 %rd5, %rd5;
        mov.u32 %r21, 0;
        setp.eq.u32 %p2, %r18, 1;
        mad.lo.u32 %r22, %r8, %r2, %r5;
        @%p2 mov.u32 %r21, %r22;
        setp.eq.u32 %p2, %r18, 2;
        @%p2 mov.u32 %r21, %r8;
        mul.wide.u32 %rd20, %r21, 4;
        add.u64 %rd20, %rd5, %rd20;
        ld.global.f32 %f5, [%rd20];

    $L_FP8MM_APPLY_SC:
        mul.f32 %f1, %f1, %f4;
        mul.f32 %f1, %f1, %f5;

        setp.eq.u64 %p1, %rd6, 0;
        @%p1 bra $L_FP8MM_STORE;
        cvta.to.global.u64 %rd6, %rd6;
        setp.eq.u32 %p2, %r19, 0;
        setp.eq.u32 %p3, %r19, 1;
        @%p2 bra $L_FP8MM_BIAS_F16;
        @%p3 bra $L_FP8MM_BIAS_BF16;
        shl.b64 %rd20, %rd17, 2;
        add.u64 %rd20, %rd6, %rd20;
        ld.global.f32 %f6, [%rd20];
        add.f32 %f1, %f1, %f6;
        bra $L_FP8MM_STORE;
    $L_FP8MM_BIAS_F16:
        shl.b64 %rd20, %rd17, 1;
        add.u64 %rd20, %rd6, %rd20;
        ld.global.f16 %h0, [%rd20];
        cvt.f32.f16 %f6, %h0;
        add.f32 %f1, %f1, %f6;
        bra $L_FP8MM_STORE;
    $L_FP8MM_BIAS_BF16:
        shl.b64 %rd20, %rd17, 1;
        add.u64 %rd20, %rd6, %rd20;
        ld.global.bf16 %h0, [%rd20];
        cvt.f32.bf16 %f6, %h0;
        add.f32 %f1, %f1, %f6;

    $L_FP8MM_STORE:
        mul.lo.u64 %rd20, %rd15, %rd13;
        mul.lo.u64 %rd21, %rd16, %rd14;
        add.u64 %rd20, %rd20, %rd21;
        add.u64 %rd20, %rd20, %rd17;

        setp.eq.u32 %p4, %r20, 0;
        setp.eq.u32 %p5, %r20, 1;
        @%p4 bra $L_FP8MM_ST_F16;
        @%p5 bra $L_FP8MM_ST_BF16;
        shl.b64 %rd20, %rd20, 2;
        add.u64 %rd20, %rd1, %rd20;
        st.global.f32 [%rd20], %f1;
        bra $L_FP8MM_EXIT;
    $L_FP8MM_ST_F16:
        cvt.rn.f16.f32 %h0, %f1;
        shl.b64 %rd20, %rd20, 1;
        add.u64 %rd20, %rd1, %rd20;
        st.global.f16 [%rd20], %h0;
        bra $L_FP8MM_EXIT;
    $L_FP8MM_ST_BF16:
        cvt.rn.bf16.f32 %h0, %f1;
        shl.b64 %rd20, %rd20, 1;
        add.u64 %rd20, %rd1, %rd20;
        st.global.bf16 [%rd20], %h0;

    $L_FP8MM_EXIT:
        ret;
    }
"#,
    "\0"
);

#[cfg(test)]
pub(crate) fn wheel_shim_kernels_ptx_source() -> &'static str {
    WHEEL_SHIM_KERNELS_PTX.trim_end_matches('\0')
}

#[derive(Clone, Copy)]
struct WheelOpsModule {
    _module: usize,
    fn_rms_norm: usize,
    fn_fused_add_rms_norm: usize,
    fn_rotary_embedding: usize,
    fn_silu_and_mul: usize,
    fn_reshape_and_cache_flash: usize,
    fn_fa2_kv_append: usize,
    fn_fa2_unified: usize,
    fn_bnb_dequant: usize,
    fn_bnb_row_stats: usize,
    fn_bnb_col_stats: usize,
    fn_bnb_dequant_mm: usize,
    fn_gelu_and_mul: usize,
    fn_topk_softmax: usize,
    fn_moe_align_block_size: usize,
    fn_group_quant_fp8: usize,
    fn_scaled_mm_fp8: usize,
}

static WHEEL_OPS_MOD: OnceLock<Mutex<HashMap<usize, WheelOpsModule>>> = OnceLock::new();

fn load_wheel_ops_module(api: &CudaDispatchTable) -> Result<WheelOpsModule, CublasStatusT> {
    let mut cur_ctx: CUcontext = core::ptr::null_mut();
    let _ = (api.cu_ctx_get_current)(&mut cur_ctx);
    let ctx_key = cur_ctx as usize;
    let lock = WHEEL_OPS_MOD.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if let Some(m) = guard.get(&ctx_key) {
        return Ok(*m);
    }
    let mut module: CUmodule = core::ptr::null_mut();
    if (api.cu_module_load_data)(&mut module, WHEEL_SHIM_KERNELS_PTX.as_ptr().cast())
        != CUDA_SUCCESS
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
    let build = || -> Result<WheelOpsModule, CublasStatusT> {
        Ok(WheelOpsModule {
            _module: module as usize,
            fn_rms_norm: get(c"amda_wheel_rms_norm")?,
            fn_fused_add_rms_norm: get(c"amda_wheel_fused_add_rms_norm")?,
            fn_rotary_embedding: get(c"amda_wheel_rotary_embedding")?,
            fn_silu_and_mul: get(c"amda_wheel_silu_and_mul")?,
            fn_reshape_and_cache_flash: get(c"amda_wheel_reshape_and_cache_flash")?,
            fn_fa2_kv_append: get(c"amda_wheel_fa2_kv_append")?,
            fn_fa2_unified: get(c"amda_wheel_fa2_unified")?,
            fn_bnb_dequant: get(c"amda_wheel_bnb_dequant")?,
            fn_bnb_row_stats: get(c"amda_wheel_bnb_row_stats")?,
            fn_bnb_col_stats: get(c"amda_wheel_bnb_col_stats")?,
            fn_bnb_dequant_mm: get(c"amda_wheel_bnb_dequant_mm")?,
            fn_gelu_and_mul: get(c"amda_wk_gelu_and_mul")?,
            fn_topk_softmax: get(c"amda_wk_topk_softmax")?,
            fn_moe_align_block_size: get(c"amda_wk_moe_align_block_size")?,
            fn_group_quant_fp8: get(c"amda_wk_group_quant_fp8")?,
            fn_scaled_mm_fp8: get(c"amda_wk_scaled_mm_fp8")?,
        })
    };
    match build() {
        Ok(loaded) => {
            guard.insert(ctx_key, loaded);
            Ok(loaded)
        }
        Err(err) => {
            let _ = (api.cu_module_unload)(module);
            Err(err)
        }
    }
}

// ============================================================================
// 1. vllm._C C-ABI Operator Entry Points
// ============================================================================

/// Out-of-place RMSNorm (`out[t, i] = (input[t, i] * rsqrt(mean(input[t]^2) + eps)) * weight[i]`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaVllmRmsNorm(
    out: *mut c_void,
    input: *const c_void,
    weight: *const c_void,
    num_tokens: c_int,
    hidden_size: c_int,
    in_row_stride: c_longlong,
    out_row_stride: c_longlong,
    epsilon: c_float,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if num_tokens < 0
            || hidden_size <= 0
            || in_row_stride < i64::from(hidden_size)
            || out_row_stride < i64::from(hidden_size)
            || !valid_float_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if out.is_null() || input.is_null() || weight.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_out = out as CUdeviceptr;
        let mut d_in = input as CUdeviceptr;
        let mut d_w = weight as CUdeviceptr;
        let mut hs = hidden_size as u32;
        let mut irs = in_row_stride as u64;
        let mut ors = out_row_stride as u64;
        let mut eps = epsilon;
        let mut dt = dtype as u32;
        let mut params: [*mut c_void; 8] = [
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut d_in as *mut CUdeviceptr).cast(),
            (&mut d_w as *mut CUdeviceptr).cast(),
            (&mut hs as *mut u32).cast(),
            (&mut irs as *mut u64).cast(),
            (&mut ors as *mut u64).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_rms_norm as CUfunction,
            num_tokens as u32,
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// In-place fused residual add + RMSNorm (`residual += input; input = rms_norm(residual, weight, eps)`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaVllmFusedAddRmsNorm(
    input: *mut c_void,
    residual: *mut c_void,
    weight: *const c_void,
    num_tokens: c_int,
    hidden_size: c_int,
    in_row_stride: c_longlong,
    res_row_stride: c_longlong,
    epsilon: c_float,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if num_tokens < 0
            || hidden_size <= 0
            || in_row_stride < i64::from(hidden_size)
            || res_row_stride < i64::from(hidden_size)
            || !valid_float_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if input.is_null() || residual.is_null() || weight.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_in = input as CUdeviceptr;
        let mut d_res = residual as CUdeviceptr;
        let mut d_w = weight as CUdeviceptr;
        let mut hs = hidden_size as u32;
        let mut irs = in_row_stride as u64;
        let mut rrs = res_row_stride as u64;
        let mut eps = epsilon;
        let mut dt = dtype as u32;
        let mut params: [*mut c_void; 8] = [
            (&mut d_in as *mut CUdeviceptr).cast(),
            (&mut d_res as *mut CUdeviceptr).cast(),
            (&mut d_w as *mut CUdeviceptr).cast(),
            (&mut hs as *mut u32).cast(),
            (&mut irs as *mut u64).cast(),
            (&mut rrs as *mut u64).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_fused_add_rms_norm as CUfunction,
            num_tokens as u32,
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// In-place NeoX / GPT-J rotary positional embedding over arbitrary strided `query` and optional `key`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaVllmRotaryEmbedding(
    positions: *const c_void,
    query: *mut c_void,
    key: *mut c_void,
    cos_sin_cache: *const c_void,
    num_tokens: c_int,
    num_heads: c_int,
    num_kv_heads: c_int,
    head_size: c_int,
    rot_dim: c_int,
    q_token_stride: c_longlong,
    q_head_stride: c_longlong,
    k_token_stride: c_longlong,
    k_head_stride: c_longlong,
    max_positions: c_int,
    is_neox: c_int,
    pos_is_i64: c_int,
    dtype: c_int,
    cache_dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if num_tokens < 0
            || num_heads <= 0
            || num_kv_heads < 0
            || head_size <= 0
            || rot_dim <= 0
            || (rot_dim & 1) != 0
            || rot_dim > head_size
            || max_positions <= 0
            || q_token_stride < 0
            || q_head_stride < 0
            || k_token_stride < 0
            || k_head_stride < 0
            || !valid_float_dtype(dtype)
            || !valid_float_dtype(cache_dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if positions.is_null()
            || query.is_null()
            || cos_sin_cache.is_null()
            || (num_kv_heads > 0 && key.is_null())
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_pos = positions as CUdeviceptr;
        let mut d_q = query as CUdeviceptr;
        let mut d_k = if key.is_null() { 0 } else { key as CUdeviceptr };
        let mut d_cache = cos_sin_cache as CUdeviceptr;
        let mut nh = num_heads as u32;
        let mut nh_kv = if key.is_null() { 0 } else { num_kv_heads as u32 };
        let mut ed = (rot_dim / 2) as u32;
        let mut rd = rot_dim as u32;
        let mut qts = q_token_stride as u64;
        let mut qhs = q_head_stride as u64;
        let mut kts = k_token_stride as u64;
        let mut khs = k_head_stride as u64;
        let mut mp = max_positions as u32;
        let mut neox = u32::from(is_neox != 0);
        let mut pi64 = u32::from(pos_is_i64 != 0);
        let mut dt = dtype as u32;
        let mut cdt = cache_dtype as u32;
        let mut params: [*mut c_void; 17] = [
            (&mut d_pos as *mut CUdeviceptr).cast(),
            (&mut d_q as *mut CUdeviceptr).cast(),
            (&mut d_k as *mut CUdeviceptr).cast(),
            (&mut d_cache as *mut CUdeviceptr).cast(),
            (&mut nh as *mut u32).cast(),
            (&mut nh_kv as *mut u32).cast(),
            (&mut ed as *mut u32).cast(),
            (&mut rd as *mut u32).cast(),
            (&mut qts as *mut u64).cast(),
            (&mut qhs as *mut u64).cast(),
            (&mut kts as *mut u64).cast(),
            (&mut khs as *mut u64).cast(),
            (&mut mp as *mut u32).cast(),
            (&mut neox as *mut u32).cast(),
            (&mut pi64 as *mut u32).cast(),
            (&mut dt as *mut u32).cast(),
            (&mut cdt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_rotary_embedding as CUfunction,
            num_tokens as u32,
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// SwiGLU activation (`out[t, j] = silu(input[t, j]) * input[t, d + j]`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaVllmSiluAndMul(
    out: *mut c_void,
    input: *const c_void,
    num_tokens: c_int,
    d: c_int,
    in_row_stride: c_longlong,
    out_row_stride: c_longlong,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if num_tokens < 0
            || d <= 0
            || in_row_stride < i64::from(d).saturating_mul(2)
            || out_row_stride < i64::from(d)
            || !valid_float_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if out.is_null() || input.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let total = (num_tokens as u64)
            .checked_mul(d as u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_out = out as CUdeviceptr;
        let mut d_in = input as CUdeviceptr;
        let mut nt = num_tokens as u32;
        let mut dim = d as u32;
        let mut irs = in_row_stride as u64;
        let mut ors = out_row_stride as u64;
        let mut dt = dtype as u32;
        let mut params: [*mut c_void; 7] = [
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut d_in as *mut CUdeviceptr).cast(),
            (&mut nt as *mut u32).cast(),
            (&mut dim as *mut u32).cast(),
            (&mut irs as *mut u64).cast(),
            (&mut ors as *mut u64).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_silu_and_mul as CUfunction,
            total.div_ceil(256),
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// Scatters `key` and `value` token heads into a paged KV cache via `slot_mapping` (skipping `-1`
/// CUDA-graph padding slots and supporting `auto` FP16/BF16/FP32 or scaled `fp8_e4m3` KV caches).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaVllmReshapeAndCacheFlash(
    key: *const c_void,
    value: *const c_void,
    key_cache: *mut c_void,
    value_cache: *mut c_void,
    slot_mapping: *const c_void,
    k_scale_ptr: *const c_float,
    v_scale_ptr: *const c_float,
    num_tokens: c_int,
    num_kv_heads: c_int,
    head_size: c_int,
    num_blocks: c_int,
    block_size: c_int,
    k_token_stride: c_longlong,
    k_head_stride: c_longlong,
    v_token_stride: c_longlong,
    v_head_stride: c_longlong,
    kc_block_stride: c_longlong,
    kc_pos_stride: c_longlong,
    kc_head_stride: c_longlong,
    slot_is_i64: c_int,
    src_dtype: c_int,
    cache_dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        let valid_cache_dt =
            valid_float_dtype(cache_dtype) || cache_dtype == AMDA_WHEEL_DTYPE_FP8_E4M3;
        if num_tokens < 0
            || num_kv_heads <= 0
            || head_size <= 0
            || num_blocks <= 0
            || block_size <= 0
            || k_token_stride < 0
            || k_head_stride < 0
            || v_token_stride < 0
            || v_head_stride < 0
            || kc_block_stride <= 0
            || kc_pos_stride <= 0
            || kc_head_stride <= 0
            || !valid_float_dtype(src_dtype)
            || !valid_cache_dt
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if key.is_null()
            || value.is_null()
            || key_cache.is_null()
            || value_cache.is_null()
            || slot_mapping.is_null()
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_k = key as CUdeviceptr;
        let mut d_v = value as CUdeviceptr;
        let mut d_kc = key_cache as CUdeviceptr;
        let mut d_vc = value_cache as CUdeviceptr;
        let mut d_slot = slot_mapping as CUdeviceptr;
        let mut d_ks = if k_scale_ptr.is_null() {
            0
        } else {
            k_scale_ptr as CUdeviceptr
        };
        let mut d_vs = if v_scale_ptr.is_null() {
            0
        } else {
            v_scale_ptr as CUdeviceptr
        };
        let mut nh_kv = num_kv_heads as u32;
        let mut hs = head_size as u32;
        let mut nb = num_blocks as u32;
        let mut bs = block_size as u32;
        let mut kts = k_token_stride as u64;
        let mut khs = k_head_stride as u64;
        let mut vts = v_token_stride as u64;
        let mut vhs = v_head_stride as u64;
        let mut kcbs = kc_block_stride as u64;
        let mut kcps = kc_pos_stride as u64;
        let mut kchs = kc_head_stride as u64;
        let mut si64 = u32::from(slot_is_i64 != 0);
        let mut sdt = src_dtype as u32;
        let mut cdt = cache_dtype as u32;
        let mut params: [*mut c_void; 21] = [
            (&mut d_k as *mut CUdeviceptr).cast(),
            (&mut d_v as *mut CUdeviceptr).cast(),
            (&mut d_kc as *mut CUdeviceptr).cast(),
            (&mut d_vc as *mut CUdeviceptr).cast(),
            (&mut d_slot as *mut CUdeviceptr).cast(),
            (&mut d_ks as *mut CUdeviceptr).cast(),
            (&mut d_vs as *mut CUdeviceptr).cast(),
            (&mut nh_kv as *mut u32).cast(),
            (&mut hs as *mut u32).cast(),
            (&mut nb as *mut u32).cast(),
            (&mut bs as *mut u32).cast(),
            (&mut kts as *mut u64).cast(),
            (&mut khs as *mut u64).cast(),
            (&mut vts as *mut u64).cast(),
            (&mut vhs as *mut u64).cast(),
            (&mut kcbs as *mut u64).cast(),
            (&mut kcps as *mut u64).cast(),
            (&mut kchs as *mut u64).cast(),
            (&mut si64 as *mut u32).cast(),
            (&mut sdt as *mut u32).cast(),
            (&mut cdt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_reshape_and_cache_flash as CUfunction,
            num_tokens as u32,
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

// ============================================================================
// 2. flash-attn (`flash_attn_2_cuda`) C-ABI Operator Entry Points
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn launch_fa2_unified_chunked(
    api: &CudaDispatchTable,
    func: usize,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    out: CUdeviceptr,
    lse: CUdeviceptr,
    cu_seqlens_q: CUdeviceptr,
    cu_seqlens_k: CUdeviceptr,
    seqused_k: CUdeviceptr,
    leftpad_k: CUdeviceptr,
    cache_batch_idx: CUdeviceptr,
    block_table: CUdeviceptr,
    alibi_slopes: CUdeviceptr,
    batch_size: u32,
    total_q: u32,
    seqlen_q_const: u32,
    seqlen_k_const: u32,
    seqlen_new_add: u32,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
    page_block_size: u32,
    max_blocks_per_seq: u32,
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
    alibi_batch_stride: u32,
    softmax_scale: f32,
    is_causal: u32,
    window_left: i32,
    window_right: i32,
    softcap: f32,
    dtype: u32,
    gx: u32,
    stream: CudaStreamT,
) -> Result<(), CublasStatusT> {
    if batch_size == 0 || gx == 0 {
        return Ok(());
    }
    let mut d_q = q;
    let mut d_k = k;
    let mut d_v = v;
    let mut d_o = out;
    let mut d_lse = lse;
    let mut d_cuq = cu_seqlens_q;
    let mut d_cuk = cu_seqlens_k;
    let mut d_su = seqused_k;
    let mut d_lp = leftpad_k;
    let mut d_cbi = cache_batch_idx;
    let mut d_bt = block_table;
    let mut d_al = alibi_slopes;
    let mut tq = total_q;
    let mut sqc = seqlen_q_const;
    let mut skc = seqlen_k_const;
    let mut sna = seqlen_new_add;
    let mut nhq = num_heads_q;
    let mut nhkv = num_heads_kv;
    let mut hd = head_dim;
    let mut pbs = page_block_size;
    let mut mbps = max_blocks_per_seq;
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
    let mut abs = alibi_batch_stride;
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
        let mut params: [*mut c_void; 41] = [
            (&mut d_q as *mut CUdeviceptr).cast(),
            (&mut d_k as *mut CUdeviceptr).cast(),
            (&mut d_v as *mut CUdeviceptr).cast(),
            (&mut d_o as *mut CUdeviceptr).cast(),
            (&mut d_lse as *mut CUdeviceptr).cast(),
            (&mut d_cuq as *mut CUdeviceptr).cast(),
            (&mut d_cuk as *mut CUdeviceptr).cast(),
            (&mut d_su as *mut CUdeviceptr).cast(),
            (&mut d_lp as *mut CUdeviceptr).cast(),
            (&mut d_cbi as *mut CUdeviceptr).cast(),
            (&mut d_bt as *mut CUdeviceptr).cast(),
            (&mut d_al as *mut CUdeviceptr).cast(),
            (&mut boff as *mut u32).cast(),
            (&mut tq as *mut u32).cast(),
            (&mut sqc as *mut u32).cast(),
            (&mut skc as *mut u32).cast(),
            (&mut sna as *mut u32).cast(),
            (&mut nhq as *mut u32).cast(),
            (&mut nhkv as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut pbs as *mut u32).cast(),
            (&mut mbps as *mut u32).cast(),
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
            (&mut abs as *mut u32).cast(),
            (&mut sc as *mut f32).cast(),
            (&mut caus as *mut u32).cast(),
            (&mut wl as *mut i32).cast(),
            (&mut wr as *mut i32).cast(),
            (&mut scap as *mut f32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            func as CUfunction,
            gx,
            num_heads_q,
            chunk,
            64,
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

/// Strided BSHD FlashAttention-2 forward (`flash_attn_2_cuda.fwd`, `D <= 256`, FP16/BF16,
/// GQA, bottom-right causal + sliding window, softcap, ALiBi, and `softmax_lse`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaWheelFlashAttnFwd(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    softmax_lse: *mut c_float,
    alibi_slopes: *const c_float,
    batch_size: c_int,
    seqlen_q: c_int,
    seqlen_k: c_int,
    num_heads_q: c_int,
    num_heads_kv: c_int,
    head_dim: c_int,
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
    alibi_batch_stride: c_int,
    softmax_scale: c_float,
    is_causal: c_int,
    window_left: c_int,
    window_right: c_int,
    softcap: c_float,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if batch_size < 0
            || seqlen_q < 0
            || seqlen_k < 0
            || num_heads_q <= 0
            || num_heads_kv <= 0
            || (num_heads_q % num_heads_kv) != 0
            || head_dim <= 0
            || head_dim > 256
            || alibi_batch_stride < 0
            || !valid_fa_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if batch_size == 0 || seqlen_q == 0 {
            return Ok(());
        }
        if q.is_null() || out.is_null() || (seqlen_k > 0 && (k.is_null() || v.is_null())) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        if alibi_slopes.is_null() {
            if let Some(res) = crate::fa2_bwd::try_launch_tier1_fa2_train_fwd(
                api,
                q as CUdeviceptr,
                k as CUdeviceptr,
                v as CUdeviceptr,
                out as CUdeviceptr,
                if softmax_lse.is_null() {
                    0
                } else {
                    softmax_lse as CUdeviceptr
                },
                0,
                0,
                q_stride_b as u64,
                q_stride_s as u64,
                q_stride_h as u64,
                k_stride_b as u64,
                k_stride_s as u64,
                k_stride_h as u64,
                v_stride_b as u64,
                v_stride_s as u64,
                v_stride_h as u64,
                o_stride_b as u64,
                o_stride_s as u64,
                o_stride_h as u64,
                batch_size as u32,
                0,
                seqlen_q as u32,
                seqlen_k as u32,
                num_heads_q as u32,
                num_heads_kv as u32,
                head_dim as u32,
                softmax_scale,
                u32::from(is_causal != 0),
                window_left,
                window_right,
                softcap,
                dtype as u32,
                seqlen_q as u32,
                stream,
            ) {
                return res;
            }
        }
        let m = load_wheel_ops_module(api)?;
        launch_fa2_unified_chunked(
            api,
            m.fn_fa2_unified,
            q as CUdeviceptr,
            k as CUdeviceptr,
            v as CUdeviceptr,
            out as CUdeviceptr,
            if softmax_lse.is_null() {
                0
            } else {
                softmax_lse as CUdeviceptr
            },
            0,
            0,
            0,
            0,
            0,
            0,
            if alibi_slopes.is_null() {
                0
            } else {
                alibi_slopes as CUdeviceptr
            },
            batch_size as u32,
            0,
            seqlen_q as u32,
            seqlen_k as u32,
            0,
            num_heads_q as u32,
            num_heads_kv as u32,
            head_dim as u32,
            1,
            0,
            q_stride_b as u64,
            q_stride_s as u64,
            q_stride_h as u64,
            k_stride_b as u64,
            k_stride_s as u64,
            k_stride_h as u64,
            v_stride_b as u64,
            v_stride_s as u64,
            v_stride_h as u64,
            o_stride_b as u64,
            o_stride_s as u64,
            o_stride_h as u64,
            alibi_batch_stride as u32,
            softmax_scale,
            u32::from(is_causal != 0),
            window_left,
            window_right,
            softcap,
            dtype as u32,
            seqlen_q as u32,
            stream,
        )
    })
}

/// Ragged / paged variable-length FlashAttention-2 forward (`flash_attn_2_cuda.varlen_fwd`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaWheelFlashAttnVarlenFwd(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    softmax_lse: *mut c_float,
    cu_seqlens_q: *const c_int,
    cu_seqlens_k: *const c_int,
    seqused_k: *const c_int,
    leftpad_k: *const c_int,
    block_table: *const c_int,
    alibi_slopes: *const c_float,
    batch_size: c_int,
    total_q: c_int,
    max_seqlen_q: c_int,
    num_heads_q: c_int,
    num_heads_kv: c_int,
    head_dim: c_int,
    page_block_size: c_int,
    max_blocks_per_seq: c_int,
    q_stride_t: c_longlong,
    q_stride_h: c_longlong,
    k_s0: c_longlong,
    k_s1: c_longlong,
    k_s2: c_longlong,
    v_s0: c_longlong,
    v_s1: c_longlong,
    v_s2: c_longlong,
    o_stride_t: c_longlong,
    o_stride_h: c_longlong,
    alibi_batch_stride: c_int,
    softmax_scale: c_float,
    is_causal: c_int,
    window_left: c_int,
    window_right: c_int,
    softcap: c_float,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if batch_size < 0
            || total_q < 0
            || max_seqlen_q < 0
            || num_heads_q <= 0
            || num_heads_kv <= 0
            || (num_heads_q % num_heads_kv) != 0
            || head_dim <= 0
            || head_dim > 256
            || alibi_batch_stride < 0
            || (!block_table.is_null() && (page_block_size <= 0 || max_blocks_per_seq <= 0))
            || !valid_fa_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if batch_size == 0 || total_q == 0 || max_seqlen_q == 0 {
            return Ok(());
        }
        if q.is_null()
            || k.is_null()
            || v.is_null()
            || out.is_null()
            || cu_seqlens_q.is_null()
            || (cu_seqlens_k.is_null() && seqused_k.is_null())
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        if !cu_seqlens_k.is_null()
            && seqused_k.is_null()
            && leftpad_k.is_null()
            && block_table.is_null()
            && alibi_slopes.is_null()
        {
            if let Some(res) = crate::fa2_bwd::try_launch_tier1_fa2_train_fwd(
                api,
                q as CUdeviceptr,
                k as CUdeviceptr,
                v as CUdeviceptr,
                out as CUdeviceptr,
                if softmax_lse.is_null() {
                    0
                } else {
                    softmax_lse as CUdeviceptr
                },
                cu_seqlens_q as CUdeviceptr,
                cu_seqlens_k as CUdeviceptr,
                0,
                q_stride_t as u64,
                q_stride_h as u64,
                k_s0 as u64,
                k_s1 as u64,
                k_s2 as u64,
                v_s0 as u64,
                v_s1 as u64,
                v_s2 as u64,
                0,
                o_stride_t as u64,
                o_stride_h as u64,
                batch_size as u32,
                total_q as u32,
                max_seqlen_q as u32,
                0,
                num_heads_q as u32,
                num_heads_kv as u32,
                head_dim as u32,
                softmax_scale,
                u32::from(is_causal != 0),
                window_left,
                window_right,
                softcap,
                dtype as u32,
                max_seqlen_q as u32,
                stream,
            ) {
                return res;
            }
        }
        let m = load_wheel_ops_module(api)?;
        launch_fa2_unified_chunked(
            api,
            m.fn_fa2_unified,
            q as CUdeviceptr,
            k as CUdeviceptr,
            v as CUdeviceptr,
            out as CUdeviceptr,
            if softmax_lse.is_null() {
                0
            } else {
                softmax_lse as CUdeviceptr
            },
            cu_seqlens_q as CUdeviceptr,
            if cu_seqlens_k.is_null() {
                0
            } else {
                cu_seqlens_k as CUdeviceptr
            },
            if seqused_k.is_null() {
                0
            } else {
                seqused_k as CUdeviceptr
            },
            if leftpad_k.is_null() {
                0
            } else {
                leftpad_k as CUdeviceptr
            },
            0,
            if block_table.is_null() {
                0
            } else {
                block_table as CUdeviceptr
            },
            if alibi_slopes.is_null() {
                0
            } else {
                alibi_slopes as CUdeviceptr
            },
            batch_size as u32,
            total_q as u32,
            max_seqlen_q as u32,
            0,
            0,
            num_heads_q as u32,
            num_heads_kv as u32,
            head_dim as u32,
            page_block_size.max(1) as u32,
            max_blocks_per_seq.max(0) as u32,
            0,
            q_stride_t as u64,
            q_stride_h as u64,
            k_s0 as u64,
            k_s1 as u64,
            k_s2 as u64,
            v_s0 as u64,
            v_s1 as u64,
            v_s2 as u64,
            0,
            o_stride_t as u64,
            o_stride_h as u64,
            alibi_batch_stride as u32,
            softmax_scale,
            u32::from(is_causal != 0),
            window_left,
            window_right,
            softcap,
            dtype as u32,
            max_seqlen_q as u32,
            stream,
        )
    })
}

/// KV-cached decode / chunked-prefill FlashAttention-2 (`flash_attn_2_cuda.fwd_kvcache`),
/// optionally appending `k_new`/`v_new` into contiguous or paged `kcache`/`vcache` first.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaWheelFlashAttnKvcacheFwd(
    q: *const c_void,
    kcache: *mut c_void,
    vcache: *mut c_void,
    k_new: *const c_void,
    v_new: *const c_void,
    seqlens_k: *const c_int,
    cache_batch_idx: *const c_int,
    cache_leftpad: *const c_int,
    block_table: *const c_int,
    alibi_slopes: *const c_float,
    out: *mut c_void,
    softmax_lse: *mut c_float,
    batch_size: c_int,
    seqlen_q: c_int,
    seqlen_k_cache: c_int,
    seqlen_new: c_int,
    seqlens_k_const: c_int,
    num_heads_q: c_int,
    num_heads_kv: c_int,
    head_dim: c_int,
    page_block_size: c_int,
    max_blocks_per_seq: c_int,
    q_stride_b: c_longlong,
    q_stride_s: c_longlong,
    q_stride_h: c_longlong,
    kc_s0: c_longlong,
    kc_s1: c_longlong,
    kc_s2: c_longlong,
    vc_s0: c_longlong,
    vc_s1: c_longlong,
    vc_s2: c_longlong,
    kn_stride_b: c_longlong,
    kn_stride_s: c_longlong,
    kn_stride_h: c_longlong,
    vn_stride_b: c_longlong,
    vn_stride_s: c_longlong,
    vn_stride_h: c_longlong,
    o_stride_b: c_longlong,
    o_stride_s: c_longlong,
    o_stride_h: c_longlong,
    alibi_batch_stride: c_int,
    softmax_scale: c_float,
    is_causal: c_int,
    window_left: c_int,
    window_right: c_int,
    softcap: c_float,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        let has_new = !k_new.is_null() || !v_new.is_null();
        if batch_size < 0
            || seqlen_q < 0
            || seqlen_k_cache < 0
            || seqlen_new < 0
            || seqlens_k_const < 0
            || num_heads_q <= 0
            || num_heads_kv <= 0
            || (num_heads_q % num_heads_kv) != 0
            || head_dim <= 0
            || head_dim > 256
            || alibi_batch_stride < 0
            || (has_new && (k_new.is_null() || v_new.is_null()))
            || (!block_table.is_null() && (page_block_size <= 0 || max_blocks_per_seq <= 0))
            || !valid_fa_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if batch_size == 0 || seqlen_q == 0 {
            return Ok(());
        }
        if q.is_null() || kcache.is_null() || vcache.is_null() || out.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;

        let snew_u32 = if has_new { seqlen_new as u32 } else { 0 };
        if has_new && snew_u32 > 0 {
            let mut d_kc = kcache as CUdeviceptr;
            let mut d_vc = vcache as CUdeviceptr;
            let mut d_kn = k_new as CUdeviceptr;
            let mut d_vn = v_new as CUdeviceptr;
            let mut d_sk = if seqlens_k.is_null() {
                0
            } else {
                seqlens_k as CUdeviceptr
            };
            let mut d_cbi = if cache_batch_idx.is_null() {
                0
            } else {
                cache_batch_idx as CUdeviceptr
            };
            let mut d_bt = if block_table.is_null() {
                0
            } else {
                block_table as CUdeviceptr
            };
            let mut sn = snew_u32;
            let mut skc = seqlens_k_const as u32;
            let mut skmax = seqlen_k_cache as u32;
            let mut nhkv = num_heads_kv as u32;
            let mut hd = head_dim as u32;
            let mut pbs = page_block_size.max(1) as u32;
            let mut mbps = max_blocks_per_seq.max(0) as u32;
            let mut kcs0 = kc_s0 as u64;
            let mut kcs1 = kc_s1 as u64;
            let mut kcs2 = kc_s2 as u64;
            let mut vcs0 = vc_s0 as u64;
            let mut vcs1 = vc_s1 as u64;
            let mut vcs2 = vc_s2 as u64;
            let mut knsb = kn_stride_b as u64;
            let mut knss = kn_stride_s as u64;
            let mut knsh = kn_stride_h as u64;
            let mut vnsb = vn_stride_b as u64;
            let mut vnss = vn_stride_s as u64;
            let mut vnsh = vn_stride_h as u64;
            let mut dt = dtype as u32;
            let mut done = 0u32;
            let b_u32 = batch_size as u32;
            while done < b_u32 {
                let chunk = (b_u32 - done).min(MAX_GRID_Z_U32);
                let mut boff = done;
                let mut params: [*mut c_void; 28] = [
                    (&mut d_kc as *mut CUdeviceptr).cast(),
                    (&mut d_vc as *mut CUdeviceptr).cast(),
                    (&mut d_kn as *mut CUdeviceptr).cast(),
                    (&mut d_vn as *mut CUdeviceptr).cast(),
                    (&mut d_sk as *mut CUdeviceptr).cast(),
                    (&mut d_cbi as *mut CUdeviceptr).cast(),
                    (&mut d_bt as *mut CUdeviceptr).cast(),
                    (&mut boff as *mut u32).cast(),
                    (&mut sn as *mut u32).cast(),
                    (&mut skc as *mut u32).cast(),
                    (&mut skmax as *mut u32).cast(),
                    (&mut nhkv as *mut u32).cast(),
                    (&mut hd as *mut u32).cast(),
                    (&mut pbs as *mut u32).cast(),
                    (&mut mbps as *mut u32).cast(),
                    (&mut kcs0 as *mut u64).cast(),
                    (&mut kcs1 as *mut u64).cast(),
                    (&mut kcs2 as *mut u64).cast(),
                    (&mut vcs0 as *mut u64).cast(),
                    (&mut vcs1 as *mut u64).cast(),
                    (&mut vcs2 as *mut u64).cast(),
                    (&mut knsb as *mut u64).cast(),
                    (&mut knss as *mut u64).cast(),
                    (&mut knsh as *mut u64).cast(),
                    (&mut vnsb as *mut u64).cast(),
                    (&mut vnss as *mut u64).cast(),
                    (&mut vnsh as *mut u64).cast(),
                    (&mut dt as *mut u32).cast(),
                ];
                let rc = (api.cu_launch_kernel)(
                    m.fn_fa2_kv_append as CUfunction,
                    snew_u32,
                    num_heads_kv as u32,
                    chunk,
                    64,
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
        }

        let effective_const_sk = if seqlens_k.is_null() {
            (seqlens_k_const as u32).saturating_add(snew_u32)
        } else {
            seqlen_k_cache as u32
        };

        launch_fa2_unified_chunked(
            api,
            m.fn_fa2_unified,
            q as CUdeviceptr,
            kcache as CUdeviceptr,
            vcache as CUdeviceptr,
            out as CUdeviceptr,
            if softmax_lse.is_null() {
                0
            } else {
                softmax_lse as CUdeviceptr
            },
            0,
            0,
            if seqlens_k.is_null() {
                0
            } else {
                seqlens_k as CUdeviceptr
            },
            if cache_leftpad.is_null() {
                0
            } else {
                cache_leftpad as CUdeviceptr
            },
            if cache_batch_idx.is_null() {
                0
            } else {
                cache_batch_idx as CUdeviceptr
            },
            if block_table.is_null() {
                0
            } else {
                block_table as CUdeviceptr
            },
            if alibi_slopes.is_null() {
                0
            } else {
                alibi_slopes as CUdeviceptr
            },
            batch_size as u32,
            0,
            seqlen_q as u32,
            effective_const_sk,
            snew_u32,
            num_heads_q as u32,
            num_heads_kv as u32,
            head_dim as u32,
            page_block_size.max(1) as u32,
            max_blocks_per_seq.max(0) as u32,
            q_stride_b as u64,
            q_stride_s as u64,
            q_stride_h as u64,
            kc_s0 as u64,
            kc_s1 as u64,
            kc_s2 as u64,
            vc_s0 as u64,
            vc_s1 as u64,
            vc_s2 as u64,
            o_stride_b as u64,
            o_stride_s as u64,
            o_stride_h as u64,
            alibi_batch_stride as u32,
            softmax_scale,
            u32::from(is_causal != 0),
            window_left,
            window_right,
            softcap,
            dtype as u32,
            seqlen_q as u32,
            stream,
        )
    })
}

// ============================================================================
// 3. bitsandbytes (`libbitsandbytes_cuda*.so`) C-ABI Operator Entry Points
// ============================================================================

/// Blockwise dequantization for 8-bit dynamic codebooks (`AMDA_BNB_QUANT_8BIT`),
/// 4-bit NormalFloat (`AMDA_BNB_QUANT_NF4`), and 4-bit E2M1 (`AMDA_BNB_QUANT_FP4`)
/// into `FP16`, `BF16`, or `FP32` output tensors.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbDequantizeBlockwise(
    code: *const c_float,
    a: *const u8,
    absmax: *const c_float,
    out: *mut c_void,
    blocksize: c_int,
    n: c_int,
    quant_mode: c_int,
    out_dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        let valid_q = matches!(
            quant_mode,
            AMDA_BNB_QUANT_8BIT | AMDA_BNB_QUANT_NF4 | AMDA_BNB_QUANT_FP4
        );
        if blocksize <= 0 || n < 0 || !valid_q || !valid_float_dtype(out_dtype) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n == 0 {
            return Ok(());
        }
        if a.is_null()
            || absmax.is_null()
            || out.is_null()
            || (quant_mode == AMDA_BNB_QUANT_8BIT && code.is_null())
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_code = if code.is_null() {
            0
        } else {
            code as CUdeviceptr
        };
        let mut d_a = a as CUdeviceptr;
        let mut d_abs = absmax as CUdeviceptr;
        let mut d_out = out as CUdeviceptr;
        let mut bs = blocksize as u32;
        let mut len = n as u32;
        let mut qm = quant_mode as u32;
        let mut odt = out_dtype as u32;
        let mut params: [*mut c_void; 8] = [
            (&mut d_code as *mut CUdeviceptr).cast(),
            (&mut d_a as *mut CUdeviceptr).cast(),
            (&mut d_abs as *mut CUdeviceptr).cast(),
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut bs as *mut u32).cast(),
            (&mut len as *mut u32).cast(),
            (&mut qm as *mut u32).cast(),
            (&mut odt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_bnb_dequant as CUfunction,
            len.div_ceil(256),
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// Row-major `LLM.int8()` GEMM (`C[m, n] = alpha * A[m, k] @ B[n, k]^T`, `int8 × int8 -> int32`)
/// backed directly by AMDA's shared-memory tiled `dp4a.s32.s32` INT8 kernel on `stream`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbIgemmLt(
    m: c_int,
    n: c_int,
    k: c_int,
    a: *const i8,
    b: *const i8,
    c: *mut i32,
    lda: c_int,
    ldb: c_int,
    ldc: c_int,
    alpha: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        if c.is_null() || (k > 0 && (a.is_null() || b.is_null() || lda < k || ldb < k)) || ldc < n
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        // Row-major C[m, n] = A[m, k] @ B[n, k]^T <=> Column-major C_col[n, m] = B_col[k, n]^T @ A_col[k, m]
        launch_int8_dp4a_kernel(
            stream,
            CublasOperationT::CUBLAS_OP_T,
            CublasOperationT::CUBLAS_OP_N,
            n,
            m,
            k,
            Int8GemmScalars::I32 { alpha, beta: 0 },
            b as CUdeviceptr,
            ldb,
            0,
            a as CUdeviceptr,
            lda,
            0,
            c as CUdeviceptr,
            ldc,
            0,
            1,
            false,
        )
    })
}

/// Computes per-row and per-column absolute-maximum statistics (with optional `LLM.int8()`
/// outlier threshold exclusion and per-row outlier counts) on `stream`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbGetColRowStats(
    a: *const c_void,
    row_stats: *mut c_float,
    col_stats: *mut c_float,
    nnz_block_ptr: *mut c_int,
    threshold: c_float,
    rows: c_int,
    cols: c_int,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if rows < 0 || cols < 0 || !valid_float_dtype(dtype) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        if a.is_null() || (row_stats.is_null() && col_stats.is_null()) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_a = a as CUdeviceptr;
        let mut r_u32 = rows as u32;
        let mut c_u32 = cols as u32;
        let mut th = threshold;
        let mut dt = dtype as u32;

        if !row_stats.is_null() {
            let mut d_rs = row_stats as CUdeviceptr;
            let mut d_nnz = if nnz_block_ptr.is_null() {
                0
            } else {
                nnz_block_ptr as CUdeviceptr
            };
            let mut params: [*mut c_void; 7] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_rs as *mut CUdeviceptr).cast(),
                (&mut d_nnz as *mut CUdeviceptr).cast(),
                (&mut th as *mut f32).cast(),
                (&mut r_u32 as *mut u32).cast(),
                (&mut c_u32 as *mut u32).cast(),
                (&mut dt as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                m.fn_bnb_row_stats as CUfunction,
                r_u32.div_ceil(256),
                1,
                1,
                256,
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
        }

        if !col_stats.is_null() {
            let mut d_cs = col_stats as CUdeviceptr;
            let mut use_th = u32::from(!nnz_block_ptr.is_null() && threshold > 0.0);
            let mut params: [*mut c_void; 7] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_cs as *mut CUdeviceptr).cast(),
                (&mut th as *mut f32).cast(),
                (&mut use_th as *mut u32).cast(),
                (&mut r_u32 as *mut u32).cast(),
                (&mut c_u32 as *mut u32).cast(),
                (&mut dt as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                m.fn_bnb_col_stats as CUfunction,
                c_u32.div_ceil(256),
                1,
                1,
                256,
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
        }
        Ok(())
    })
}

/// Dequantizes `int32` GEMM outputs (`C_i32[rows, cols]`) using outer-product `row_stats` and
/// `col_stats` (`1 / 127^2`) plus optional `bias` into `FP16`, `BF16`, or `FP32`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbDequantMmInt32Fp16(
    c_i32: *const i32,
    row_stats: *const c_float,
    col_stats: *const c_float,
    out: *mut c_void,
    bias: *const c_void,
    num_rows: c_int,
    num_cols: c_int,
    out_dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if num_rows < 0 || num_cols < 0 || !valid_float_dtype(out_dtype) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if num_rows == 0 || num_cols == 0 {
            return Ok(());
        }
        if c_i32.is_null() || row_stats.is_null() || col_stats.is_null() || out.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let total = (num_rows as u64)
            .checked_mul(num_cols as u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_c = c_i32 as CUdeviceptr;
        let mut d_rs = row_stats as CUdeviceptr;
        let mut d_cs = col_stats as CUdeviceptr;
        let mut d_out = out as CUdeviceptr;
        let mut d_bias = if bias.is_null() {
            0
        } else {
            bias as CUdeviceptr
        };
        let mut r_u32 = num_rows as u32;
        let mut c_u32 = num_cols as u32;
        let mut odt = out_dtype as u32;
        let mut params: [*mut c_void; 8] = [
            (&mut d_c as *mut CUdeviceptr).cast(),
            (&mut d_rs as *mut CUdeviceptr).cast(),
            (&mut d_cs as *mut CUdeviceptr).cast(),
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut d_bias as *mut CUdeviceptr).cast(),
            (&mut r_u32 as *mut u32).cast(),
            (&mut c_u32 as *mut u32).cast(),
            (&mut odt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_bnb_dequant_mm as CUfunction,
            total.div_ceil(256),
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

// Direct `bitsandbytes` `ctypes` C-ABI entry points (`cdequantize_blockwise_*`, `cget_col_row_stats`,
// `cdequant_mm_int32_fp16`) so `bitsandbytes.cextension.lib` can bind straight to `libamda_cublas`.

macro_rules! bnb_dequant_c_alias {
    ($fn_name:ident, $quant_mode:expr, $out_dtype:expr) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            code: *const c_float,
            a: *const u8,
            absmax: *const c_float,
            out: *mut c_void,
            blocksize: c_int,
            n: c_int,
            stream: CudaStreamT,
        ) {
            let _ = amdaBnbDequantizeBlockwise(
                code,
                a,
                absmax,
                out,
                blocksize,
                n,
                $quant_mode,
                $out_dtype,
                stream,
            );
        }
    };
}

bnb_dequant_c_alias!(
    cdequantize_blockwise_fp16,
    AMDA_BNB_QUANT_8BIT,
    AMDA_WHEEL_DTYPE_F16
);
bnb_dequant_c_alias!(
    cdequantize_blockwise_fp16_nf4,
    AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_F16
);
bnb_dequant_c_alias!(
    cdequantize_blockwise_fp16_fp4,
    AMDA_BNB_QUANT_FP4,
    AMDA_WHEEL_DTYPE_F16
);
bnb_dequant_c_alias!(
    cdequantize_blockwise_bf16,
    AMDA_BNB_QUANT_8BIT,
    AMDA_WHEEL_DTYPE_BF16
);
bnb_dequant_c_alias!(
    cdequantize_blockwise_bf16_nf4,
    AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_BF16
);
bnb_dequant_c_alias!(
    cdequantize_blockwise_bf16_fp4,
    AMDA_BNB_QUANT_FP4,
    AMDA_WHEEL_DTYPE_BF16
);
bnb_dequant_c_alias!(
    cdequantize_blockwise_fp32,
    AMDA_BNB_QUANT_8BIT,
    AMDA_WHEEL_DTYPE_F32
);
bnb_dequant_c_alias!(
    cdequantize_blockwise_fp32_nf4,
    AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_F32
);
bnb_dequant_c_alias!(
    cdequantize_blockwise_fp32_fp4,
    AMDA_BNB_QUANT_FP4,
    AMDA_WHEEL_DTYPE_F32
);

#[no_mangle]
pub extern "C" fn cget_col_row_stats(
    a: *const c_void,
    row_stats: *mut c_float,
    col_stats: *mut c_float,
    nnz_block_ptr: *mut c_int,
    threshold: c_float,
    rows: c_int,
    cols: c_int,
    stream: CudaStreamT,
) {
    let _ = amdaBnbGetColRowStats(
        a,
        row_stats,
        col_stats,
        nnz_block_ptr,
        threshold,
        rows,
        cols,
        AMDA_WHEEL_DTYPE_F16,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn cdequant_mm_int32_fp16(
    c_i32: *const i32,
    row_stats: *const c_float,
    col_stats: *const c_float,
    out: *mut c_void,
    _new_row_stats: *mut c_float,
    _new_col_stats: *mut c_float,
    bias: *const c_void,
    num_rows: c_int,
    num_cols: c_int,
    stream: CudaStreamT,
) {
    let _ = amdaBnbDequantMmInt32Fp16(
        c_i32,
        row_stats,
        col_stats,
        out,
        bias,
        num_rows,
        num_cols,
        AMDA_WHEEL_DTYPE_F16,
        stream,
    );
}

// ============================================================================
// 4. M12 Day-0 `sgl_kernel` & `vllm._C` MoE / FP8 / Gated-GeLU Entry Points
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn launch_gelu_and_mul_impl(
    out: *mut c_void,
    input: *const c_void,
    num_tokens: c_int,
    d: c_int,
    in_row_stride: c_longlong,
    out_row_stride: c_longlong,
    use_tanh: u32,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if num_tokens < 0
            || d <= 0
            || in_row_stride < i64::from(d).saturating_mul(2)
            || out_row_stride < i64::from(d)
            || !valid_float_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if out.is_null() || input.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let total = (num_tokens as u64)
            .checked_mul(d as u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_out = out as CUdeviceptr;
        let mut d_in = input as CUdeviceptr;
        let mut nt = num_tokens as u32;
        let mut dim = d as u32;
        let mut irs = in_row_stride as u64;
        let mut ors = out_row_stride as u64;
        let mut tanh_flag = use_tanh;
        let mut dt = dtype as u32;
        let mut params: [*mut c_void; 8] = [
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut d_in as *mut CUdeviceptr).cast(),
            (&mut nt as *mut u32).cast(),
            (&mut dim as *mut u32).cast(),
            (&mut irs as *mut u64).cast(),
            (&mut ors as *mut u64).cast(),
            (&mut tanh_flag as *mut u32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_gelu_and_mul as CUfunction,
            total.div_ceil(256),
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// Exact-`erf` GeGLU activation (`out[t, j] = gelu(input[t, j]) * input[t, d + j]`).
///
/// # Safety
/// `out` and `input` must be valid device pointers for `[num_tokens, d]` and `[num_tokens, 2*d]`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn amda_wheel_gelu_and_mul(
    out: *mut c_void,
    input: *const c_void,
    num_tokens: c_int,
    d: c_int,
    in_row_stride: c_longlong,
    out_row_stride: c_longlong,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    launch_gelu_and_mul_impl(
        out,
        input,
        num_tokens,
        d,
        in_row_stride,
        out_row_stride,
        0,
        dtype,
        stream,
    )
}

/// Tanh-approximation GeGLU activation (`out[t, j] = gelu_tanh(input[t, j]) * input[t, d + j]`).
///
/// # Safety
/// `out` and `input` must be valid device pointers for `[num_tokens, d]` and `[num_tokens, 2*d]`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn amda_wheel_gelu_tanh_and_mul(
    out: *mut c_void,
    input: *const c_void,
    num_tokens: c_int,
    d: c_int,
    in_row_stride: c_longlong,
    out_row_stride: c_longlong,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    launch_gelu_and_mul_impl(
        out,
        input,
        num_tokens,
        d,
        in_row_stride,
        out_row_stride,
        1,
        dtype,
        stream,
    )
}

/// MoE router top-`k` softmax (`vllm._C.topk_softmax` & `sgl_kernel.topk_softmax`).
///
/// Computes full softmax over `num_experts` per token (`f32`/`f16`/`bf16`), selects the `topk`
/// highest-probability experts (`topk_weights: [num_tokens, topk] f32`, `topk_indices: [num_tokens, topk] i32`),
/// and optionally renormalizes the selected weights to sum to `1.0` when `renormalize != 0`.
///
/// # Safety
/// `topk_weights`, `topk_indices`, and `gating_output` must be valid device pointers on `stream`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn amda_wheel_topk_softmax(
    topk_weights: *mut c_float,
    topk_indices: *mut i32,
    gating_output: *const c_void,
    num_tokens: c_int,
    num_experts: c_int,
    topk: c_int,
    renormalize: c_int,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if num_tokens < 0
            || num_experts <= 0
            || topk <= 0
            || topk > num_experts
            || !valid_float_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if topk_weights.is_null() || topk_indices.is_null() || gating_output.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_w = topk_weights as CUdeviceptr;
        let mut d_idx = topk_indices as CUdeviceptr;
        let mut d_gate = gating_output as CUdeviceptr;
        let mut ne = num_experts as u32;
        let mut tk = topk as u32;
        let mut renorm = u32::from(renormalize != 0);
        let mut dt = dtype as u32;
        let mut params: [*mut c_void; 7] = [
            (&mut d_w as *mut CUdeviceptr).cast(),
            (&mut d_idx as *mut CUdeviceptr).cast(),
            (&mut d_gate as *mut CUdeviceptr).cast(),
            (&mut ne as *mut u32).cast(),
            (&mut tk as *mut u32).cast(),
            (&mut renorm as *mut u32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_topk_softmax as CUfunction,
            num_tokens as u32,
            1,
            1,
            64,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// MoE token-to-expert block aligner (`vllm._C.moe_align_block_size`).
///
/// Groups flattened `topk_ids[0..numel]` by expert (`0..num_experts`), pads each non-empty expert
/// bucket up to a multiple of `block_size` using `numel` as the padding sentinel in
/// `sorted_token_ids_out[0..max_num_tokens_padded]`, writes per-block expert IDs to `expert_ids_out`,
/// and writes total padded token count to `*num_tokens_post_pad_out`.
///
/// # Safety
/// All non-empty pointers must reference valid device buffers accessible on `stream`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn amda_wheel_moe_align_block_size(
    topk_ids: *const i32,
    num_experts: c_int,
    block_size: c_int,
    sorted_token_ids_out: *mut i32,
    expert_ids_out: *mut i32,
    num_tokens_post_pad_out: *mut i32,
    numel: c_int,
    max_num_tokens_padded: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if num_experts <= 0
            || num_experts > MAX_MOE_ALIGN_EXPERTS
            || block_size <= 0
            || numel < 0
            || max_num_tokens_padded < numel
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if sorted_token_ids_out.is_null()
            || expert_ids_out.is_null()
            || num_tokens_post_pad_out.is_null()
            || (numel > 0 && topk_ids.is_null())
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_topk = if topk_ids.is_null() {
            0
        } else {
            topk_ids as CUdeviceptr
        };
        let mut d_sorted = sorted_token_ids_out as CUdeviceptr;
        let mut d_exp = expert_ids_out as CUdeviceptr;
        let mut d_post = num_tokens_post_pad_out as CUdeviceptr;
        let mut ne = num_experts as u32;
        let mut bs = block_size as u32;
        let mut nel = numel as u32;
        let mut maxp = max_num_tokens_padded as u32;
        let mut params: [*mut c_void; 8] = [
            (&mut d_topk as *mut CUdeviceptr).cast(),
            (&mut d_sorted as *mut CUdeviceptr).cast(),
            (&mut d_exp as *mut CUdeviceptr).cast(),
            (&mut d_post as *mut CUdeviceptr).cast(),
            (&mut ne as *mut u32).cast(),
            (&mut bs as *mut u32).cast(),
            (&mut nel as *mut u32).cast(),
            (&mut maxp as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_moe_align_block_size as CUfunction,
            1,
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// Dynamic per-token-group (`group_size`, e.g. `128`) OCP FP8 E4M3 quantizer (`max_val = 448.0`)
/// supporting both row-major and DeepGEMM column-major `scales_out` strides on `stream`.
///
/// # Safety
/// `out_fp8`, `scales_out`, `input`, and optional `scale_ub` must be valid device pointers.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn amda_wheel_per_token_group_quant_fp8(
    out_fp8: *mut u8,
    scales_out: *mut c_float,
    input: *const c_void,
    scale_ub: *const c_float,
    num_tokens: c_int,
    hidden_size: c_int,
    group_size: c_int,
    in_row_stride: c_longlong,
    scale_stride_tok: c_longlong,
    scale_stride_grp: c_longlong,
    eps: c_float,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        let src_dt = dtype & 0xFF;
        if num_tokens < 0
            || hidden_size <= 0
            || group_size <= 0
            || (hidden_size % group_size) != 0
            || in_row_stride < i64::from(hidden_size)
            || scale_stride_tok < 0
            || scale_stride_grp < 0
            || !eps.is_finite()
            || eps < 0.0
            || (dtype & !0x3FF) != 0
            || !valid_float_dtype(src_dt)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if out_fp8.is_null() || scales_out.is_null() || input.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let groups_per_tok = (hidden_size / group_size) as u32;
        let total_groups = (num_tokens as u64)
            .checked_mul(u64::from(groups_per_tok))
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        let api = resolve_cuda_api()?;
        let m = load_wheel_ops_module(api)?;
        let mut d_out = out_fp8 as CUdeviceptr;
        let mut d_sc = scales_out as CUdeviceptr;
        let mut d_in = input as CUdeviceptr;
        let mut d_ub = if scale_ub.is_null() {
            0
        } else {
            scale_ub as CUdeviceptr
        };
        let mut gpt = groups_per_tok;
        let mut gs = group_size as u32;
        let mut irs = in_row_stride as u64;
        let mut ors = hidden_size as u64;
        let mut sst = scale_stride_tok as u64;
        let mut ssg = scale_stride_grp as u64;
        let mut eps_v = eps;
        let mut dt = dtype as u32;
        let mut params: [*mut c_void; 12] = [
            (&mut d_out as *mut CUdeviceptr).cast(),
            (&mut d_sc as *mut CUdeviceptr).cast(),
            (&mut d_in as *mut CUdeviceptr).cast(),
            (&mut d_ub as *mut CUdeviceptr).cast(),
            (&mut gpt as *mut u32).cast(),
            (&mut gs as *mut u32).cast(),
            (&mut irs as *mut u64).cast(),
            (&mut ors as *mut u64).cast(),
            (&mut sst as *mut u64).cast(),
            (&mut ssg as *mut u64).cast(),
            (&mut eps_v as *mut f32).cast(),
            (&mut dt as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            m.fn_group_quant_fp8 as CUfunction,
            total_groups,
            1,
            1,
            128,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// Dynamic per-token (or tensor-wise when `num_tokens == 1`) OCP FP8 E4M3 quantizer (`max_val = 448.0`).
///
/// # Safety
/// `out_fp8`, `scales_out`, `input`, and optional `scale_ub` must be valid device pointers.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn amda_wheel_per_token_quant_fp8(
    out_fp8: *mut u8,
    scales_out: *mut c_float,
    input: *const c_void,
    scale_ub: *const c_float,
    num_tokens: c_int,
    hidden_size: c_int,
    in_row_stride: c_longlong,
    eps: c_float,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    unsafe {
        amda_wheel_per_token_group_quant_fp8(
            out_fp8,
            scales_out,
            input,
            scale_ub,
            num_tokens,
            hidden_size,
            hidden_size,
            in_row_stride,
            1,
            1,
            eps,
            dtype,
            stream,
        )
    }
}

/// Scaled OCP FP8 E4M3 matrix multiplication (`vllm._C.cutlass_scaled_mm` / `sgl_kernel.bmm_fp8`).
///
/// Computes `out[b, m, n] = (sum_k decode_e4m3(A[b, m, k]) * decode_e4m3(B[b, k, n])) * scale_a * scale_b + bias[n]`
/// in exact `f32` accumulation across scalar (`AMDA_FP8_SCALE_TENSOR`), per-token / per-channel
/// (`AMDA_FP8_SCALE_ROW_OR_COL`), or per-batch (`AMDA_FP8_SCALE_BATCH`) scales into `f16`/`bf16`/`f32`
/// directly on `stream` with zero workspace allocations (`torch.cuda.CUDAGraph` safe).
///
/// # Safety
/// All non-null device pointers must reference valid GPU allocations accessible on `stream`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn amda_wheel_scaled_mm_fp8(
    out: *mut c_void,
    a_fp8: *const u8,
    b_fp8: *const u8,
    scale_a: *const c_float,
    scale_b: *const c_float,
    bias: *const c_void,
    batch_count: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    a_stride_b: c_longlong,
    a_stride_m: c_longlong,
    a_stride_k: c_longlong,
    b_stride_b: c_longlong,
    b_stride_k: c_longlong,
    b_stride_n: c_longlong,
    out_stride_b: c_longlong,
    out_stride_m: c_longlong,
    scale_a_mode: c_int,
    scale_b_mode: c_int,
    bias_dtype: c_int,
    out_dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        let valid_scale_mode = |sm: c_int| {
            matches!(
                sm,
                AMDA_FP8_SCALE_TENSOR | AMDA_FP8_SCALE_ROW_OR_COL | AMDA_FP8_SCALE_BATCH
            )
        };
        if batch_count < 0
            || m < 0
            || n < 0
            || k < 0
            || a_stride_b < 0
            || a_stride_m < 0
            || a_stride_k < 0
            || b_stride_b < 0
            || b_stride_k < 0
            || b_stride_n < 0
            || out_stride_b < 0
            || out_stride_m < 0
            || !valid_scale_mode(scale_a_mode)
            || !valid_scale_mode(scale_b_mode)
            || !valid_float_dtype(out_dtype)
            || (!bias.is_null() && !valid_float_dtype(bias_dtype))
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if batch_count == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        if out.is_null() || (k > 0 && (a_fp8.is_null() || b_fp8.is_null())) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let api = resolve_cuda_api()?;
        let mod_handles = load_wheel_ops_module(api)?;

        let mut d_out = out as CUdeviceptr;
        let mut d_a = if a_fp8.is_null() {
            0
        } else {
            a_fp8 as CUdeviceptr
        };
        let mut d_b = if b_fp8.is_null() {
            0
        } else {
            b_fp8 as CUdeviceptr
        };
        let mut d_sa = if scale_a.is_null() {
            0
        } else {
            scale_a as CUdeviceptr
        };
        let mut d_sb = if scale_b.is_null() {
            0
        } else {
            scale_b as CUdeviceptr
        };
        let mut d_bias = if bias.is_null() {
            0
        } else {
            bias as CUdeviceptr
        };
        let mut m_u32 = m as u32;
        let mut n_u32 = n as u32;
        let mut k_u32 = k as u32;
        let mut asb = a_stride_b as u64;
        let mut asm_v = a_stride_m as u64;
        let mut ask = a_stride_k as u64;
        let mut bsb = b_stride_b as u64;
        let mut bsk = b_stride_k as u64;
        let mut bsn = b_stride_n as u64;
        let mut osb = out_stride_b as u64;
        let mut osm = out_stride_m as u64;
        let mut sam = scale_a_mode as u32;
        let mut sbm = scale_b_mode as u32;
        let mut bdt = if bias.is_null() {
            out_dtype as u32
        } else {
            bias_dtype as u32
        };
        let mut odt = out_dtype as u32;

        let gx = n_u32.div_ceil(16);
        let gy = m_u32.div_ceil(16);
        let total_b = batch_count as u32;
        let mut done = 0u32;
        while done < total_b {
            let chunk = (total_b - done).min(MAX_GRID_Z_U32);
            let mut boff = done;
            let mut params: [*mut c_void; 22] = [
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_sa as *mut CUdeviceptr).cast(),
                (&mut d_sb as *mut CUdeviceptr).cast(),
                (&mut d_bias as *mut CUdeviceptr).cast(),
                (&mut boff as *mut u32).cast(),
                (&mut m_u32 as *mut u32).cast(),
                (&mut n_u32 as *mut u32).cast(),
                (&mut k_u32 as *mut u32).cast(),
                (&mut asb as *mut u64).cast(),
                (&mut asm_v as *mut u64).cast(),
                (&mut ask as *mut u64).cast(),
                (&mut bsb as *mut u64).cast(),
                (&mut bsk as *mut u64).cast(),
                (&mut bsn as *mut u64).cast(),
                (&mut osb as *mut u64).cast(),
                (&mut osm as *mut u64).cast(),
                (&mut sam as *mut u32).cast(),
                (&mut sbm as *mut u32).cast(),
                (&mut bdt as *mut u32).cast(),
                (&mut odt as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                mod_handles.fn_scaled_mm_fp8 as CUfunction,
                gx,
                gy,
                chunk,
                16,
                16,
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
    })
}
