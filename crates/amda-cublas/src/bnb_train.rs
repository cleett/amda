//! Clean-room GPU C-ABI operator entry points for `bitsandbytes` QLoRA training (`docs/M13_PLAN.md` §3, Issue #238):
//!
//! 1. **Blockwise Quantization (`NF4`, `8-bit dynamic codebook` for `nested=True` `absmax` double-quant, & `FP4`)**:
//!    - [`amdaBnbQuantizeBlockwise`] & upstream 6-arg `cquantize_blockwise_{fp32,fp16,bf16}{,_nf4,_fp4}`
//!    - [`amdaBnbDequantizeBlockwiseI64`] & upstream 7-arg `cdequantize_blockwise_{fp32,bf16,fp16}{,_fp4,_nf4}_i64`
//! 2. **Fused `AdamW8bit` / `PagedAdamW8bit` (`blocksize = 256`) & `< 4096`-elem 32-bit `AdamW` fallback**:
//!    - [`amdaBnbAdamW8bitBlockwise`] & upstream 19-arg `cadam_8bit_blockwise_grad_{fp32,fp16,bf16}`
//!    - [`amdaBnbAdamW32bit`] & upstream 18-arg `cadam32bit_grad_{fp32,fp16,bf16}`
//! 3. **`PagedAdamW8bit` SVM `USERPTR` Managed Memory & `Linear4bit` Forward (`M >= 1`, flat + nested double-quant)**:
//!    - [`cget_managed_ptr`], [`cprefetch`], [`cfill_fp32`], [`cfill_uint8`]
//!    - [`cgemm_4bit_inference_naive_bf16`], [`cgemm_4bit_inference_naive_fp16`], [`cgemm_4bit_inference_naive_fp32`]
//!    - [`cgemm_4bit_bf16`], [`cgemm_4bit_fp16`], [`cgemm_4bit_fp32`]

use crate::wheel_ops::{
    amdaBnbDequantizeBlockwise, AMDA_BNB_QUANT_8BIT, AMDA_BNB_QUANT_FP4, AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_BF16, AMDA_WHEEL_DTYPE_F16, AMDA_WHEEL_DTYPE_F32,
};
use crate::{
    blas_try, cublasCreate_v2, cublasGemmEx, cublasSetStream_v2, resolve_cuda_api,
    resolve_dyn_symbol, resolve_extended_cuda_api, CUcontext, CUdeviceptr, CUfunction, CUmodule,
    CUstream, CudaDataTypeT, CudaDispatchTable, CudaStreamT, CublasComputeTypeT, CublasGemmAlgoT,
    CublasHandleT, CublasOperationT, CublasStatusT, CUDA_SUCCESS,
};
use core::ffi::{c_float, c_int, c_uint, c_void};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, OnceLock};

const MAX_GRID_X_BLOCKS: u64 = 1_048_576;
const MAX_GRID_Y_U32: u32 = 65_535;
const MAX_SCRATCH_DEQUANT_BYTES: usize = 256 * 1024 * 1024;
const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: c_int = 2;
const CU_MEMORYTYPE_DEVICE: c_int = 2;
const CU_MEMORYTYPE_UNIFIED: c_int = 4;

#[inline]
fn valid_bnb_dtype(dt: c_int) -> bool {
    matches!(
        dt,
        AMDA_WHEEL_DTYPE_F16 | AMDA_WHEEL_DTYPE_BF16 | AMDA_WHEEL_DTYPE_F32
    )
}

#[inline]
fn valid_bnb_quant_mode(qm: c_int) -> bool {
    matches!(
        qm,
        AMDA_BNB_QUANT_8BIT | AMDA_BNB_QUANT_NF4 | AMDA_BNB_QUANT_FP4
    )
}

#[inline]
fn elem_byte_size(dt: c_int) -> usize {
    if dt == AMDA_WHEEL_DTYPE_F32 {
        4
    } else {
        2
    }
}

#[inline]
fn to_cuda_data_type(dt: c_int) -> CudaDataTypeT {
    match dt {
        AMDA_WHEEL_DTYPE_F16 => CudaDataTypeT::CUDA_R_16F,
        AMDA_WHEEL_DTYPE_BF16 => CudaDataTypeT::CUDA_R_16BF,
        _ => CudaDataTypeT::CUDA_R_32F,
    }
}

struct BnbCudaMemApi {
    cu_mem_alloc_managed: Option<extern "C" fn(*mut CUdeviceptr, usize, c_uint) -> c_int>,
    cu_mem_prefetch_async: Option<extern "C" fn(CUdeviceptr, usize, c_int, CUstream) -> c_int>,
    cu_pointer_get_attribute: Option<extern "C" fn(*mut c_void, c_int, CUdeviceptr) -> c_int>,
}

static BNB_CUDA_MEM_API: OnceLock<BnbCudaMemApi> = OnceLock::new();

fn resolve_bnb_cuda_mem_api() -> &'static BnbCudaMemApi {
    BNB_CUDA_MEM_API.get_or_init(|| unsafe {
        #[cfg(test)]
        {
            extern "C" fn wrap_alloc_managed(
                dptr: *mut CUdeviceptr,
                bytes: usize,
                flags: c_uint,
            ) -> c_int {
                amda_cuda::cuMemAllocManaged(dptr, bytes, flags) as c_int
            }
            extern "C" fn wrap_prefetch_async(
                dptr: CUdeviceptr,
                count: usize,
                dev: c_int,
                stream: CUstream,
            ) -> c_int {
                amda_cuda::cuMemPrefetchAsync(dptr, count, dev, stream) as c_int
            }
            extern "C" fn wrap_ptr_get_attr(
                data: *mut c_void,
                attr: c_int,
                ptr: CUdeviceptr,
            ) -> c_int {
                amda_cuda::cuPointerGetAttribute(data, attr, ptr) as c_int
            }
            BnbCudaMemApi {
                cu_mem_alloc_managed: resolve_dyn_symbol(c"cuMemAllocManaged")
                    .or(Some(wrap_alloc_managed)),
                cu_mem_prefetch_async: resolve_dyn_symbol(c"cuMemPrefetchAsync")
                    .or(Some(wrap_prefetch_async)),
                cu_pointer_get_attribute: resolve_dyn_symbol(c"cuPointerGetAttribute")
                    .or(Some(wrap_ptr_get_attr)),
            }
        }
        #[cfg(not(test))]
        BnbCudaMemApi {
            cu_mem_alloc_managed: resolve_dyn_symbol(c"cuMemAllocManaged"),
            cu_mem_prefetch_async: resolve_dyn_symbol(c"cuMemPrefetchAsync"),
            cu_pointer_get_attribute: resolve_dyn_symbol(c"cuPointerGetAttribute"),
        }
    })
}

/// Classifies an optional `absmax_offset` pointer into `(device_ptr_or_0, host_scalar_val)`
/// so both 0-D GPU `torch.Tensor` pointers (zero host sync, `CUDAGraph` safe) and 0-D CPU
/// `torch.Tensor` / host `&f32` pointers work seamlessly.
fn resolve_absmax_offset_arg(absmax_offset: *const c_float) -> (CUdeviceptr, f32) {
    if absmax_offset.is_null() {
        return (0, 0.0);
    }
    let raw = absmax_offset as CUdeviceptr;
    if let Some(get_attr) = resolve_bnb_cuda_mem_api().cu_pointer_get_attribute {
        let mut mem_type: c_int = 0;
        let rc = get_attr(
            (&mut mem_type as *mut c_int).cast(),
            CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
            raw,
        );
        if rc == CUDA_SUCCESS
            && (mem_type == CU_MEMORYTYPE_DEVICE || mem_type == CU_MEMORYTYPE_UNIFIED)
        {
            return (raw, 0.0);
        }
    }
    let host_val = unsafe { *absmax_offset };
    (0, host_val)
}

const BNB_TRAIN_KERNELS_PTX: &str = concat!(
    r#"
    .version 7.8
    .target sm_80
    .address_size 64

    // =========================================================================
    // 1. Blockwise Quantization (8-bit dynamic codebook, 4-bit NF4, 4-bit FP4)
    //    1 CTA of 256 threads per quantization block (`blocksize` elements).
    // =========================================================================
    .visible .entry amda_bnb_quant_blockwise(
        .param .u64 code_ptr,
        .param .u64 a_ptr,
        .param .u64 absmax_ptr,
        .param .u64 out_ptr,
        .param .u64 block_offset,
        .param .u64 n,
        .param .u32 blocksize,
        .param .u32 quant_mode,
        .param .u32 in_dtype
    )
    {
        .shared .align 4 .b8 s_qbuf[2048];
        .reg .pred %p<16>;
        .reg .b16 %h<4>;
        .reg .f32 %f<16>;
        .reg .b32 %r<32>;
        .reg .b64 %rd<24>;

        ld.param.u64 %rd1, [code_ptr];
        ld.param.u64 %rd2, [a_ptr];
        ld.param.u64 %rd3, [absmax_ptr];
        ld.param.u64 %rd4, [out_ptr];
        ld.param.u64 %rd5, [block_offset];
        ld.param.u64 %rd6, [n];
        ld.param.u32 %r1, [blocksize];
        ld.param.u32 %r2, [quant_mode];
        ld.param.u32 %r3, [in_dtype];

        mov.u32 %r4, %ctaid.x;
        mov.u32 %r5, %tid.x;
        cvt.u64.u32 %rd7, %r4;
        add.u64 %rd7, %rd7, %rd5; // block_id
        cvt.u64.u32 %rd8, %r1;
        mul.lo.u64 %rd9, %rd7, %rd8; // block_start
        setp.ge.u64 %p1, %rd9, %rd6;
        @%p1 bra $L_BQ_EXIT;

        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;
        setp.ne.u64 %p2, %rd1, 0;
        @%p2 cvta.to.global.u64 %rd1, %rd1;

        sub.u64 %rd10, %rd6, %rd9;
        min.u64 %rd10, %rd10, %rd8;
        cvt.u32.u64 %r6, %rd10; // valid_elems in this block

        mov.u32 %r7, s_qbuf;
        add.u32 %r8, %r7, 1024; // s_code base
        shl.b32 %r9, %r5, 2;

        // Preload 256-entry dynamic codebook into shared memory for 8-bit mode
        setp.eq.u32 %p3, %r2, 0;
        @!%p3 bra $L_BQ_SKIP_CODE_LD;
        mul.wide.u32 %rd11, %r5, 4;
        add.u64 %rd11, %rd1, %rd11;
        ld.global.f32 %f1, [%rd11];
        add.u32 %r10, %r8, %r9;
        st.shared.f32 [%r10], %f1;
    $L_BQ_SKIP_CODE_LD:

        setp.eq.u32 %p4, %r3, 0;
        setp.eq.u32 %p5, %r3, 1;

        // Step 1: Per-block absmax reduction
        mov.f32 %f2, 0f00000000;
        mov.u32 %r11, %r5;
    $L_BQ_AMAX_LP:
        setp.ge.u32 %p6, %r11, %r6;
        @%p6 bra $L_BQ_AMAX_RED;
        cvt.u64.u32 %rd11, %r11;
        add.u64 %rd11, %rd9, %rd11;
        @%p4 bra $L_BQ_LD1_F16;
        @%p5 bra $L_BQ_LD1_BF16;
        shl.b64 %rd12, %rd11, 2;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f32 %f3, [%rd12];
        bra $L_BQ_LD1_DONE;
    $L_BQ_LD1_F16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f16 %h0, [%rd12];
        cvt.f32.f16 %f3, %h0;
        bra $L_BQ_LD1_DONE;
    $L_BQ_LD1_BF16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.bf16 %h0, [%rd12];
        cvt.f32.bf16 %f3, %h0;
    $L_BQ_LD1_DONE:
        abs.f32 %f3, %f3;
        max.f32 %f2, %f2, %f3;
        add.u32 %r11, %r11, 256;
        bra $L_BQ_AMAX_LP;

    $L_BQ_AMAX_RED:
        add.u32 %r10, %r7, %r9;
        st.shared.f32 [%r10], %f2;
        bar.sync 0;

        mov.u32 %r12, 128;
    $L_BQ_TREE:
        setp.eq.u32 %p6, %r12, 0;
        @%p6 bra $L_BQ_TREE_DONE;
        setp.lt.u32 %p7, %r5, %r12;
        @!%p7 bra $L_BQ_TREE_SYNC;
        shl.b32 %r13, %r12, 2;
        add.u32 %r13, %r10, %r13;
        ld.shared.f32 %f3, [%r10];
        ld.shared.f32 %f4, [%r13];
        max.f32 %f3, %f3, %f4;
        st.shared.f32 [%r10], %f3;
    $L_BQ_TREE_SYNC:
        bar.sync 0;
        shr.u32 %r12, %r12, 1;
        bra $L_BQ_TREE;

    $L_BQ_TREE_DONE:
        ld.shared.f32 %f5, [%r7]; // amax
        setp.eq.u32 %p7, %r5, 0;
        @!%p7 bra $L_BQ_AFTER_AMAX_ST;
        shl.b64 %rd13, %rd7, 2;
        add.u64 %rd13, %rd3, %rd13;
        st.global.f32 [%rd13], %f5;
    $L_BQ_AFTER_AMAX_ST:
        setp.gt.f32 %p8, %f5, 0f00000000;
        @!%p3 bra $L_BQ_4BIT;

        // Step 2A: 8-bit dynamic codebook binary search quantization
        ld.shared.f32 %f6, [%r8];        // s_code[0]
        ld.shared.f32 %f7, [%r8 + 1020]; // s_code[255]
        mov.u32 %r11, %r5;
    $L_BQ_8B_LP:
        setp.ge.u32 %p6, %r11, %r6;
        @%p6 bra $L_BQ_EXIT;
        cvt.u64.u32 %rd11, %r11;
        add.u64 %rd11, %rd9, %rd11;
        @%p4 bra $L_BQ_8B_F16;
        @%p5 bra $L_BQ_8B_BF16;
        shl.b64 %rd12, %rd11, 2;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f32 %f3, [%rd12];
        bra $L_BQ_8B_NORM;
    $L_BQ_8B_F16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f16 %h0, [%rd12];
        cvt.f32.f16 %f3, %h0;
        bra $L_BQ_8B_NORM;
    $L_BQ_8B_BF16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.bf16 %h0, [%rd12];
        cvt.f32.bf16 %f3, %h0;
    $L_BQ_8B_NORM:
        mov.f32 %f8, 0f00000000;
        @%p8 div.rn.f32 %f8, %f3, %f5;

        setp.le.f32 %p9, %f8, %f6;
        @%p9 mov.u32 %r14, 0;
        @%p9 bra $L_BQ_8B_ST;
        setp.ge.f32 %p9, %f8, %f7;
        @%p9 mov.u32 %r14, 255;
        @%p9 bra $L_BQ_8B_ST;

        mov.u32 %r15, 0;
        mov.u32 %r16, 255;
    $L_BQ_8B_BS:
        sub.u32 %r17, %r16, %r15;
        setp.le.u32 %p10, %r17, 1;
        @%p10 bra $L_BQ_8B_BS_DONE;
        add.u32 %r18, %r15, %r16;
        shr.u32 %r18, %r18, 1;
        shl.b32 %r19, %r18, 2;
        add.u32 %r19, %r8, %r19;
        ld.shared.f32 %f9, [%r19];
        setp.le.f32 %p10, %f9, %f8;
        selp.u32 %r15, %r18, %r15, %p10;
        selp.u32 %r16, %r16, %r18, %p10;
        bra $L_BQ_8B_BS;
    $L_BQ_8B_BS_DONE:
        shl.b32 %r19, %r15, 2;
        add.u32 %r19, %r8, %r19;
        ld.shared.f32 %f9, [%r19];
        ld.shared.f32 %f10, [%r19 + 4];
        sub.f32 %f11, %f8, %f9;
        sub.f32 %f12, %f10, %f8;
        setp.lt.f32 %p10, %f12, %f11;
        selp.u32 %r14, %r16, %r15, %p10;

    $L_BQ_8B_ST:
        add.u64 %rd14, %rd4, %rd11;
        st.global.u8 [%rd14], %r14;
        add.u32 %r11, %r11, 256;
        bra $L_BQ_8B_LP;

        // Step 2B: 4-bit NF4 / FP4 nibble-pair quantization (even=high nibble, odd=low nibble)
    $L_BQ_4BIT:
        setp.eq.u32 %p9, %r2, 1; // true => NF4, false => FP4
        add.u32 %r20, %r6, 1;
        shr.u32 %r20, %r20, 1; // num_pairs
        shr.u64 %rd15, %rd9, 1; // out_byte_base
        mov.u32 %r11, %r5;

    $L_BQ_4B_LP:
        setp.ge.u32 %p6, %r11, %r20;
        @%p6 bra $L_BQ_EXIT;
        shl.b32 %r21, %r11, 1; // e0
        cvt.u64.u32 %rd11, %r21;
        add.u64 %rd11, %rd9, %rd11;

        @%p4 bra $L_BQ_E0_F16;
        @%p5 bra $L_BQ_E0_BF16;
        shl.b64 %rd12, %rd11, 2;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f32 %f3, [%rd12];
        bra $L_BQ_E0_Q;
    $L_BQ_E0_F16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f16 %h0, [%rd12];
        cvt.f32.f16 %f3, %h0;
        bra $L_BQ_E0_Q;
    $L_BQ_E0_BF16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.bf16 %h0, [%rd12];
        cvt.f32.bf16 %f3, %h0;
    $L_BQ_E0_Q:
        mov.f32 %f8, 0f00000000;
        @%p8 div.rn.f32 %f8, %f3, %f5;
        @!%p9 bra $L_BQ_E0_FP4;

        mov.u32 %r22, 0;
        setp.gt.f32 %p10, %f8, 0fBF591CD8; @%p10 mov.u32 %r22, 1;
        setp.gt.f32 %p10, %f8, 0fBF1C5270; @%p10 mov.u32 %r22, 2;
        setp.gt.f32 %p10, %f8, 0fBEEB8480; @%p10 mov.u32 %r22, 3;
        setp.gt.f32 %p10, %f8, 0fBEADEA76; @%p10 mov.u32 %r22, 4;
        setp.gt.f32 %p10, %f8, 0fBE703CEC; @%p10 mov.u32 %r22, 5;
        setp.gt.f32 %p10, %f8, 0fBE0D38BC; @%p10 mov.u32 %r22, 6;
        setp.gt.f32 %p10, %f8, 0fBD3A7871; @%p10 mov.u32 %r22, 7;
        setp.gt.f32 %p10, %f8, 0f3D22FAFF; @%p10 mov.u32 %r22, 8;
        setp.gt.f32 %p10, %f8, 0f3DF64862; @%p10 mov.u32 %r22, 9;
        setp.gt.f32 %p10, %f8, 0f3E5067E0; @%p10 mov.u32 %r22, 10;
        setp.gt.f32 %p10, %f8, 0f3E9582D4; @%p10 mov.u32 %r22, 11;
        setp.gt.f32 %p10, %f8, 0f3EC753F9; @%p10 mov.u32 %r22, 12;
        setp.gt.f32 %p10, %f8, 0f3F006D04; @%p10 mov.u32 %r22, 13;
        setp.gt.f32 %p10, %f8, 0f3F248DAF; @%p10 mov.u32 %r22, 14;
        setp.gt.f32 %p10, %f8, 0f3F5C89DA; @%p10 mov.u32 %r22, 15;
        bra $L_BQ_E1_CHK;

    $L_BQ_E0_FP4:
        abs.f32 %f9, %f8;
        mov.u32 %r22, 0;
        setp.gt.f32 %p10, %f9, 0f3B2AAAAB; @%p10 mov.u32 %r22, 1;
        setp.gt.f32 %p10, %f9, 0f3DB00000; @%p10 mov.u32 %r22, 2;
        setp.gt.f32 %p10, %f9, 0f3E555556; @%p10 mov.u32 %r22, 3;
        setp.gt.f32 %p10, %f9, 0f3E955556; @%p10 mov.u32 %r22, 4;
        setp.gt.f32 %p10, %f9, 0f3ED55556; @%p10 mov.u32 %r22, 5;
        setp.gt.f32 %p10, %f9, 0f3F155556; @%p10 mov.u32 %r22, 6;
        setp.gt.f32 %p10, %f9, 0f3F555556; @%p10 mov.u32 %r22, 7;
        setp.lt.f32 %p11, %f8, 0f00000000;
        setp.ne.u32 %p12, %r22, 0;
        and.pred %p11, %p11, %p12;
        @%p11 or.b32 %r22, %r22, 8;

    $L_BQ_E1_CHK:
        mov.u32 %r23, 0;
        add.u32 %r24, %r21, 1;
        setp.ge.u32 %p10, %r24, %r6;
        @%p10 bra $L_BQ_4B_PACK;
        add.u64 %rd11, %rd11, 1;

        @%p4 bra $L_BQ_E1_F16;
        @%p5 bra $L_BQ_E1_BF16;
        shl.b64 %rd12, %rd11, 2;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f32 %f3, [%rd12];
        bra $L_BQ_E1_Q;
    $L_BQ_E1_F16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.f16 %h0, [%rd12];
        cvt.f32.f16 %f3, %h0;
        bra $L_BQ_E1_Q;
    $L_BQ_E1_BF16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd2, %rd12;
        ld.global.bf16 %h0, [%rd12];
        cvt.f32.bf16 %f3, %h0;
    $L_BQ_E1_Q:
        mov.f32 %f8, 0f00000000;
        @%p8 div.rn.f32 %f8, %f3, %f5;
        @!%p9 bra $L_BQ_E1_FP4;

        mov.u32 %r23, 0;
        setp.gt.f32 %p10, %f8, 0fBF591CD8; @%p10 mov.u32 %r23, 1;
        setp.gt.f32 %p10, %f8, 0fBF1C5270; @%p10 mov.u32 %r23, 2;
        setp.gt.f32 %p10, %f8, 0fBEEB8480; @%p10 mov.u32 %r23, 3;
        setp.gt.f32 %p10, %f8, 0fBEADEA76; @%p10 mov.u32 %r23, 4;
        setp.gt.f32 %p10, %f8, 0fBE703CEC; @%p10 mov.u32 %r23, 5;
        setp.gt.f32 %p10, %f8, 0fBE0D38BC; @%p10 mov.u32 %r23, 6;
        setp.gt.f32 %p10, %f8, 0fBD3A7871; @%p10 mov.u32 %r23, 7;
        setp.gt.f32 %p10, %f8, 0f3D22FAFF; @%p10 mov.u32 %r23, 8;
        setp.gt.f32 %p10, %f8, 0f3DF64862; @%p10 mov.u32 %r23, 9;
        setp.gt.f32 %p10, %f8, 0f3E5067E0; @%p10 mov.u32 %r23, 10;
        setp.gt.f32 %p10, %f8, 0f3E9582D4; @%p10 mov.u32 %r23, 11;
        setp.gt.f32 %p10, %f8, 0f3EC753F9; @%p10 mov.u32 %r23, 12;
        setp.gt.f32 %p10, %f8, 0f3F006D04; @%p10 mov.u32 %r23, 13;
        setp.gt.f32 %p10, %f8, 0f3F248DAF; @%p10 mov.u32 %r23, 14;
        setp.gt.f32 %p10, %f8, 0f3F5C89DA; @%p10 mov.u32 %r23, 15;
        bra $L_BQ_4B_PACK;

    $L_BQ_E1_FP4:
        abs.f32 %f9, %f8;
        mov.u32 %r23, 0;
        setp.gt.f32 %p10, %f9, 0f3B2AAAAB; @%p10 mov.u32 %r23, 1;
        setp.gt.f32 %p10, %f9, 0f3DB00000; @%p10 mov.u32 %r23, 2;
        setp.gt.f32 %p10, %f9, 0f3E555556; @%p10 mov.u32 %r23, 3;
        setp.gt.f32 %p10, %f9, 0f3E955556; @%p10 mov.u32 %r23, 4;
        setp.gt.f32 %p10, %f9, 0f3ED55556; @%p10 mov.u32 %r23, 5;
        setp.gt.f32 %p10, %f9, 0f3F155556; @%p10 mov.u32 %r23, 6;
        setp.gt.f32 %p10, %f9, 0f3F555556; @%p10 mov.u32 %r23, 7;
        setp.lt.f32 %p11, %f8, 0f00000000;
        setp.ne.u32 %p12, %r23, 0;
        and.pred %p11, %p11, %p12;
        @%p11 or.b32 %r23, %r23, 8;

    $L_BQ_4B_PACK:
        shl.b32 %r25, %r22, 4;
        or.b32 %r25, %r25, %r23;
        cvt.u64.u32 %rd16, %r11;
        add.u64 %rd16, %rd15, %rd16;
        add.u64 %rd16, %rd4, %rd16;
        st.global.u8 [%rd16], %r25;
        add.u32 %r11, %r11, 256;
        bra $L_BQ_4B_LP;

    $L_BQ_EXIT:
        ret;
    }

    // =========================================================================
    // 2. Fused Blockwise 8-bit AdamW (`blocksize = 256`, 1 CTA of 256 threads per block)
    // =========================================================================
    .visible .entry amda_bnb_adamw_8bit_blockwise(
        .param .u64 p_ptr,
        .param .u64 g_ptr,
        .param .u64 state1_ptr,
        .param .u64 state2_ptr,
        .param .u64 qmap1_ptr,
        .param .u64 qmap2_ptr,
        .param .u64 absmax1_ptr,
        .param .u64 absmax2_ptr,
        .param .f32 beta1,
        .param .f32 beta2,
        .param .f32 eps,
        .param .f32 lr,
        .param .f32 weight_decay,
        .param .f32 gnorm_scale,
        .param .f32 bc1,
        .param .f32 bc2,
        .param .u32 skip_zeros,
        .param .u32 n,
        .param .u32 dtype,
        .param .u32 block_offset
    )
    {
        .shared .align 4 .b8 s_adam[4096];
        .reg .pred %p<14>;
        .reg .b16 %h<4>;
        .reg .f32 %f<28>;
        .reg .b32 %r<28>;
        .reg .b64 %rd<20>;

        ld.param.u64 %rd1, [p_ptr];
        ld.param.u64 %rd2, [g_ptr];
        ld.param.u64 %rd3, [state1_ptr];
        ld.param.u64 %rd4, [state2_ptr];
        ld.param.u64 %rd5, [qmap1_ptr];
        ld.param.u64 %rd6, [qmap2_ptr];
        ld.param.u64 %rd7, [absmax1_ptr];
        ld.param.u64 %rd8, [absmax2_ptr];
        ld.param.f32 %f1, [beta1];
        ld.param.f32 %f2, [beta2];
        ld.param.f32 %f3, [eps];
        ld.param.f32 %f4, [lr];
        ld.param.f32 %f5, [weight_decay];
        ld.param.f32 %f6, [gnorm_scale];
        ld.param.f32 %f7, [bc1];
        ld.param.f32 %f8, [bc2];
        ld.param.u32 %r1, [skip_zeros];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [dtype];
        ld.param.u32 %r4, [block_offset];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;
        cvta.to.global.u64 %rd5, %rd5;
        cvta.to.global.u64 %rd6, %rd6;
        cvta.to.global.u64 %rd7, %rd7;
        cvta.to.global.u64 %rd8, %rd8;

        mov.u32 %r5, %ctaid.x;
        add.u32 %r5, %r5, %r4; // block_id
        mov.u32 %r6, %tid.x;
        mad.lo.u32 %r7, %r5, 256, %r6; // idx

        mov.u32 %r8, s_adam;        // s_qmap1 [0..1024)
        add.u32 %r9, %r8, 1024;     // s_qmap2 [1024..2048)
        add.u32 %r10, %r8, 2048;    // s_red1  [2048..3072)
        add.u32 %r11, %r8, 3072;    // s_red2  [3072..4096)
        shl.b32 %r12, %r6, 2;

        // Preload qmap1 and qmap2 into shared memory
        mul.wide.u32 %rd9, %r6, 4;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f32 %f9, [%rd10];
        add.u32 %r13, %r8, %r12;
        st.shared.f32 [%r13], %f9;

        add.u64 %rd10, %rd6, %rd9;
        ld.global.f32 %f10, [%rd10];
        add.u32 %r13, %r9, %r12;
        st.shared.f32 [%r13], %f10;
        bar.sync 0;

        mov.f32 %f11, 0f00000000; // m
        mov.f32 %f12, 0f00000000; // v
        setp.lt.u32 %p1, %r7, %r2;
        @!%p1 bra $L_AD8_REDUCE;

        mul.wide.u32 %rd11, %r5, 4;
        add.u64 %rd12, %rd7, %rd11;
        ld.global.f32 %f13, [%rd12]; // old_amax1
        add.u64 %rd12, %rd8, %rd11;
        ld.global.f32 %f14, [%rd12]; // old_amax2

        cvt.u64.u32 %rd13, %r7;
        add.u64 %rd14, %rd3, %rd13;
        ld.global.u8 %r14, [%rd14];
        shl.b32 %r14, %r14, 2;
        add.u32 %r14, %r8, %r14;
        ld.shared.f32 %f15, [%r14];
        mul.f32 %f11, %f15, %f13; // m = qmap1[state1[idx]] * old_amax1

        add.u64 %rd14, %rd4, %rd13;
        ld.global.u8 %r14, [%rd14];
        shl.b32 %r14, %r14, 2;
        add.u32 %r14, %r9, %r14;
        ld.shared.f32 %f15, [%r14];
        mul.f32 %f12, %f15, %f14; // v = qmap2[state2[idx]] * old_amax2

        setp.eq.u32 %p2, %r3, 0;
        setp.eq.u32 %p3, %r3, 1;
        @%p2 bra $L_AD8_LD_F16;
        @%p3 bra $L_AD8_LD_BF16;
        shl.b64 %rd15, %rd13, 2;
        add.u64 %rd16, %rd2, %rd15;
        ld.global.f32 %f16, [%rd16];
        add.u64 %rd17, %rd1, %rd15;
        ld.global.f32 %f17, [%rd17];
        bra $L_AD8_UPD;
    $L_AD8_LD_F16:
        shl.b64 %rd15, %rd13, 1;
        add.u64 %rd16, %rd2, %rd15;
        ld.global.f16 %h0, [%rd16];
        cvt.f32.f16 %f16, %h0;
        add.u64 %rd17, %rd1, %rd15;
        ld.global.f16 %h1, [%rd17];
        cvt.f32.f16 %f17, %h1;
        bra $L_AD8_UPD;
    $L_AD8_LD_BF16:
        shl.b64 %rd15, %rd13, 1;
        add.u64 %rd16, %rd2, %rd15;
        ld.global.bf16 %h0, [%rd16];
        cvt.f32.bf16 %f16, %h0;
        add.u64 %rd17, %rd1, %rd15;
        ld.global.bf16 %h1, [%rd17];
        cvt.f32.bf16 %f17, %h1;

    $L_AD8_UPD:
        mul.f32 %f16, %f16, %f6; // g_val = g * gnorm_scale
        setp.ne.u32 %p4, %r1, 0;
        setp.eq.f32 %p5, %f16, 0f00000000;
        and.pred %p4, %p4, %p5;
        @%p4 bra $L_AD8_REDUCE;

        sub.f32 %f18, 0f3F800000, %f1;
        mul.f32 %f11, %f11, %f1;
        fma.rn.f32 %f11, %f18, %f16, %f11; // m = beta1 * m + (1 - beta1) * g_val

        sub.f32 %f19, 0f3F800000, %f2;
        mul.f32 %f20, %f16, %f16;
        mul.f32 %f12, %f12, %f2;
        fma.rn.f32 %f12, %f19, %f20, %f12; // v = beta2 * v + (1 - beta2) * g_val^2

        setp.gt.f32 %p6, %f5, 0f00000000;
        @!%p6 bra $L_AD8_STEP;
        mul.f32 %f21, %f4, %f5;
        sub.f32 %f21, 0f3F800000, %f21;
        mul.f32 %f17, %f17, %f21; // decoupled AdamW weight decay

    $L_AD8_STEP:
        div.rn.f32 %f22, %f11, %f7; // m_hat = m / bc1
        max.f32 %f23, %f12, 0f00000000;
        div.rn.f32 %f23, %f23, %f8; // v_hat = v / bc2
        sqrt.rn.f32 %f23, %f23;
        add.f32 %f23, %f23, %f3;    // sqrt(v_hat) + eps
        div.rn.f32 %f22, %f22, %f23;
        neg.f32 %f24, %f4;
        fma.rn.f32 %f17, %f24, %f22, %f17; // p_val -= lr * (m_hat / (sqrt(v_hat) + eps))

        @%p2 bra $L_AD8_ST_F16;
        @%p3 bra $L_AD8_ST_BF16;
        st.global.f32 [%rd17], %f17;
        bra $L_AD8_REDUCE;
    $L_AD8_ST_F16:
        cvt.rn.f16.f32 %h2, %f17;
        st.global.f16 [%rd17], %h2;
        bra $L_AD8_REDUCE;
    $L_AD8_ST_BF16:
        cvt.rn.bf16.f32 %h2, %f17;
        st.global.bf16 [%rd17], %h2;

    $L_AD8_REDUCE:
        abs.f32 %f25, %f11;
        max.f32 %f26, %f12, 0f00000000;
        add.u32 %r15, %r10, %r12;
        add.u32 %r16, %r11, %r12;
        st.shared.f32 [%r15], %f25;
        st.shared.f32 [%r16], %f26;
        bar.sync 0;

        mov.u32 %r17, 128;
    $L_AD8_TREE:
        setp.eq.u32 %p7, %r17, 0;
        @%p7 bra $L_AD8_TREE_DONE;
        setp.lt.u32 %p8, %r6, %r17;
        @!%p8 bra $L_AD8_TREE_SYNC;
        shl.b32 %r18, %r17, 2;
        add.u32 %r19, %r15, %r18;
        ld.shared.f32 %f18, [%r15];
        ld.shared.f32 %f19, [%r19];
        max.f32 %f18, %f18, %f19;
        st.shared.f32 [%r15], %f18;

        add.u32 %r19, %r16, %r18;
        ld.shared.f32 %f18, [%r16];
        ld.shared.f32 %f19, [%r19];
        max.f32 %f18, %f18, %f19;
        st.shared.f32 [%r16], %f18;
    $L_AD8_TREE_SYNC:
        bar.sync 0;
        shr.u32 %r17, %r17, 1;
        bra $L_AD8_TREE;

    $L_AD8_TREE_DONE:
        ld.shared.f32 %f25, [%r10]; // new_amax1
        ld.shared.f32 %f26, [%r11]; // new_amax2
        setp.eq.u32 %p8, %r6, 0;
        @!%p8 bra $L_AD8_QUANT;
        mul.wide.u32 %rd11, %r5, 4;
        add.u64 %rd12, %rd7, %rd11;
        st.global.f32 [%rd12], %f25;
        add.u64 %rd12, %rd8, %rd11;
        st.global.f32 [%rd12], %f26;

    $L_AD8_QUANT:
        @!%p1 bra $L_AD8_EXIT;

        // Quantize m / new_amax1 against s_qmap1[0..256]
        mov.f32 %f18, 0f00000000;
        setp.gt.f32 %p9, %f25, 0f00000000;
        @%p9 div.rn.f32 %f18, %f11, %f25;
        ld.shared.f32 %f19, [%r8];
        ld.shared.f32 %f20, [%r8 + 1020];
        setp.le.f32 %p10, %f18, %f19;
        @%p10 mov.u32 %r20, 0;
        @%p10 bra $L_AD8_Q1_ST;
        setp.ge.f32 %p10, %f18, %f20;
        @%p10 mov.u32 %r20, 255;
        @%p10 bra $L_AD8_Q1_ST;
        mov.u32 %r21, 0;
        mov.u32 %r22, 255;
    $L_AD8_Q1_BS:
        sub.u32 %r23, %r22, %r21;
        setp.le.u32 %p10, %r23, 1;
        @%p10 bra $L_AD8_Q1_DONE;
        add.u32 %r24, %r21, %r22;
        shr.u32 %r24, %r24, 1;
        shl.b32 %r25, %r24, 2;
        add.u32 %r25, %r8, %r25;
        ld.shared.f32 %f21, [%r25];
        setp.le.f32 %p10, %f21, %f18;
        selp.u32 %r21, %r24, %r21, %p10;
        selp.u32 %r22, %r22, %r24, %p10;
        bra $L_AD8_Q1_BS;
    $L_AD8_Q1_DONE:
        shl.b32 %r25, %r21, 2;
        add.u32 %r25, %r8, %r25;
        ld.shared.f32 %f21, [%r25];
        ld.shared.f32 %f22, [%r25 + 4];
        sub.f32 %f23, %f18, %f21;
        sub.f32 %f24, %f22, %f18;
        setp.lt.f32 %p10, %f24, %f23;
        selp.u32 %r20, %r22, %r21, %p10;
    $L_AD8_Q1_ST:
        cvt.u64.u32 %rd13, %r7;
        add.u64 %rd14, %rd3, %rd13;
        st.global.u8 [%rd14], %r20;

        // Quantize v / new_amax2 against s_qmap2[0..256]
        mov.f32 %f18, 0f00000000;
        setp.gt.f32 %p9, %f26, 0f00000000;
        @%p9 div.rn.f32 %f18, %f12, %f26;
        ld.shared.f32 %f19, [%r9];
        ld.shared.f32 %f20, [%r9 + 1020];
        setp.le.f32 %p10, %f18, %f19;
        @%p10 mov.u32 %r20, 0;
        @%p10 bra $L_AD8_Q2_ST;
        setp.ge.f32 %p10, %f18, %f20;
        @%p10 mov.u32 %r20, 255;
        @%p10 bra $L_AD8_Q2_ST;
        mov.u32 %r21, 0;
        mov.u32 %r22, 255;
    $L_AD8_Q2_BS:
        sub.u32 %r23, %r22, %r21;
        setp.le.u32 %p10, %r23, 1;
        @%p10 bra $L_AD8_Q2_DONE;
        add.u32 %r24, %r21, %r22;
        shr.u32 %r24, %r24, 1;
        shl.b32 %r25, %r24, 2;
        add.u32 %r25, %r9, %r25;
        ld.shared.f32 %f21, [%r25];
        setp.le.f32 %p10, %f21, %f18;
        selp.u32 %r21, %r24, %r21, %p10;
        selp.u32 %r22, %r22, %r24, %p10;
        bra $L_AD8_Q2_BS;
    $L_AD8_Q2_DONE:
        shl.b32 %r25, %r21, 2;
        add.u32 %r25, %r9, %r25;
        ld.shared.f32 %f21, [%r25];
        ld.shared.f32 %f22, [%r25 + 4];
        sub.f32 %f23, %f18, %f21;
        sub.f32 %f24, %f22, %f18;
        setp.lt.f32 %p10, %f24, %f23;
        selp.u32 %r20, %r22, %r21, %p10;
    $L_AD8_Q2_ST:
        add.u64 %rd14, %rd4, %rd13;
        st.global.u8 [%rd14], %r20;

    $L_AD8_EXIT:
        ret;
    }

    // =========================================================================
    // 3. Fused 32-bit State AdamW (`cadam32bit_grad_*` for `numel < 4096` params)
    // =========================================================================
    .visible .entry amda_bnb_adamw_32bit(
        .param .u64 g_ptr,
        .param .u64 p_ptr,
        .param .u64 state1_ptr,
        .param .u64 state2_ptr,
        .param .u64 unorm_ptr,
        .param .f32 max_unorm,
        .param .f32 param_norm,
        .param .f32 beta1,
        .param .f32 beta2,
        .param .f32 eps,
        .param .f32 weight_decay,
        .param .f32 lr,
        .param .f32 gnorm_scale,
        .param .f32 bc1,
        .param .f32 bc2,
        .param .u32 skip_zeros,
        .param .u32 n,
        .param .u32 dtype,
        .param .u32 block_offset
    )
    {
        .reg .pred %p<10>;
        .reg .b16 %h<4>;
        .reg .f32 %f<24>;
        .reg .b32 %r<10>;
        .reg .b64 %rd<16>;

        ld.param.u64 %rd1, [g_ptr];
        ld.param.u64 %rd2, [p_ptr];
        ld.param.u64 %rd3, [state1_ptr];
        ld.param.u64 %rd4, [state2_ptr];
        ld.param.u64 %rd5, [unorm_ptr];
        ld.param.f32 %f1, [max_unorm];
        ld.param.f32 %f2, [param_norm];
        ld.param.f32 %f3, [beta1];
        ld.param.f32 %f4, [beta2];
        ld.param.f32 %f5, [eps];
        ld.param.f32 %f6, [weight_decay];
        ld.param.f32 %f7, [lr];
        ld.param.f32 %f8, [gnorm_scale];
        ld.param.f32 %f9, [bc1];
        ld.param.f32 %f10, [bc2];
        ld.param.u32 %r1, [skip_zeros];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [dtype];
        ld.param.u32 %r4, [block_offset];

        mov.u32 %r5, %ctaid.x;
        add.u32 %r5, %r5, %r4;
        mov.u32 %r6, %tid.x;
        mad.lo.u32 %r7, %r5, 256, %r6;
        setp.ge.u32 %p1, %r7, %r2;
        @%p1 bra $L_AD32_EXIT;

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd4, %rd4;

        cvt.u64.u32 %rd6, %r7;
        setp.eq.u32 %p2, %r3, 0;
        setp.eq.u32 %p3, %r3, 1;
        @%p2 bra $L_AD32_LD_F16;
        @%p3 bra $L_AD32_LD_BF16;
        shl.b64 %rd7, %rd6, 2;
        add.u64 %rd8, %rd1, %rd7;
        ld.global.f32 %f11, [%rd8];
        add.u64 %rd9, %rd2, %rd7;
        ld.global.f32 %f12, [%rd9];
        bra $L_AD32_UPD;
    $L_AD32_LD_F16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd8, %rd1, %rd7;
        ld.global.f16 %h0, [%rd8];
        cvt.f32.f16 %f11, %h0;
        add.u64 %rd9, %rd2, %rd7;
        ld.global.f16 %h1, [%rd9];
        cvt.f32.f16 %f12, %h1;
        bra $L_AD32_UPD;
    $L_AD32_LD_BF16:
        shl.b64 %rd7, %rd6, 1;
        add.u64 %rd8, %rd1, %rd7;
        ld.global.bf16 %h0, [%rd8];
        cvt.f32.bf16 %f11, %h0;
        add.u64 %rd9, %rd2, %rd7;
        ld.global.bf16 %h1, [%rd9];
        cvt.f32.bf16 %f12, %h1;

    $L_AD32_UPD:
        mul.f32 %f11, %f11, %f8; // g_val
        setp.ne.u32 %p4, %r1, 0;
        setp.eq.f32 %p5, %f11, 0f00000000;
        and.pred %p4, %p4, %p5;
        @%p4 bra $L_AD32_EXIT;

        shl.b64 %rd10, %rd6, 2;
        add.u64 %rd11, %rd3, %rd10;
        add.u64 %rd12, %rd4, %rd10;
        ld.global.f32 %f13, [%rd11];
        ld.global.f32 %f14, [%rd12];

        sub.f32 %f15, 0f3F800000, %f3;
        mul.f32 %f13, %f13, %f3;
        fma.rn.f32 %f13, %f15, %f11, %f13;
        st.global.f32 [%rd11], %f13;

        sub.f32 %f16, 0f3F800000, %f4;
        mul.f32 %f17, %f11, %f11;
        mul.f32 %f14, %f14, %f4;
        fma.rn.f32 %f14, %f16, %f17, %f14;
        st.global.f32 [%rd12], %f14;

        div.rn.f32 %f18, %f13, %f9;
        max.f32 %f19, %f14, 0f00000000;
        div.rn.f32 %f19, %f19, %f10;
        sqrt.rn.f32 %f19, %f19;
        add.f32 %f19, %f19, %f5;
        div.rn.f32 %f18, %f18, %f19; // upd

        setp.ne.u64 %p6, %rd5, 0;
        setp.gt.f32 %p7, %f1, 0f00000000;
        and.pred %p6, %p6, %p7;
        @!%p6 bra $L_AD32_WD;
        cvta.to.global.u64 %rd5, %rd5;
        ld.global.f32 %f20, [%rd5];
        setp.gt.f32 %p7, %f20, 0f00000000;
        @!%p7 bra $L_AD32_WD;
        sqrt.rn.f32 %f20, %f20;
        mul.f32 %f21, %f1, %f2;
        setp.gt.f32 %p7, %f20, %f21;
        setp.gt.f32 %p8, %f21, 0f00000000;
        and.pred %p7, %p7, %p8;
        @!%p7 bra $L_AD32_WD;
        div.rn.f32 %f21, %f21, %f20;
        mul.f32 %f18, %f18, %f21;

    $L_AD32_WD:
        setp.gt.f32 %p6, %f6, 0f00000000;
        @!%p6 bra $L_AD32_STEP;
        mul.f32 %f20, %f7, %f6;
        sub.f32 %f20, 0f3F800000, %f20;
        mul.f32 %f12, %f12, %f20;

    $L_AD32_STEP:
        neg.f32 %f22, %f7;
        fma.rn.f32 %f12, %f22, %f18, %f12;

        @%p2 bra $L_AD32_ST_F16;
        @%p3 bra $L_AD32_ST_BF16;
        st.global.f32 [%rd9], %f12;
        bra $L_AD32_EXIT;
    $L_AD32_ST_F16:
        cvt.rn.f16.f32 %h2, %f12;
        st.global.f16 [%rd9], %h2;
        bra $L_AD32_EXIT;
    $L_AD32_ST_BF16:
        cvt.rn.bf16.f32 %h2, %f12;
        st.global.bf16 [%rd9], %h2;

    $L_AD32_EXIT:
        ret;
    }

    // =========================================================================
    // 4. GPU Fill Kernels (`cfill_fp32` & `cfill_uint8` for PagedAdamW8bit)
    // =========================================================================
    .visible .entry amda_bnb_fill_f32(
        .param .u64 out_ptr,
        .param .u64 elem_offset,
        .param .u64 n,
        .param .f32 val
    )
    {
        .reg .pred %p<2>;
        .reg .f32 %f<2>;
        .reg .b32 %r<4>;
        .reg .b64 %rd<6>;

        ld.param.u64 %rd1, [out_ptr];
        ld.param.u64 %rd2, [elem_offset];
        ld.param.u64 %rd3, [n];
        ld.param.f32 %f1, [val];

        mov.u32 %r1, %ctaid.x;
        mov.u32 %r2, %tid.x;
        mad.lo.u32 %r3, %r1, 256, %r2;
        cvt.u64.u32 %rd4, %r3;
        add.u64 %rd4, %rd4, %rd2;
        setp.ge.u64 %p1, %rd4, %rd3;
        @%p1 bra $L_FF32_EXIT;

        cvta.to.global.u64 %rd1, %rd1;
        shl.b64 %rd5, %rd4, 2;
        add.u64 %rd5, %rd1, %rd5;
        st.global.f32 [%rd5], %f1;

    $L_FF32_EXIT:
        ret;
    }

    .visible .entry amda_bnb_fill_u8(
        .param .u64 out_ptr,
        .param .u64 elem_offset,
        .param .u64 n,
        .param .u32 val
    )
    {
        .reg .pred %p<2>;
        .reg .b32 %r<5>;
        .reg .b64 %rd<6>;

        ld.param.u64 %rd1, [out_ptr];
        ld.param.u64 %rd2, [elem_offset];
        ld.param.u64 %rd3, [n];
        ld.param.u32 %r4, [val];

        mov.u32 %r1, %ctaid.x;
        mov.u32 %r2, %tid.x;
        mad.lo.u32 %r3, %r1, 256, %r2;
        cvt.u64.u32 %rd4, %r3;
        add.u64 %rd4, %rd4, %rd2;
        setp.ge.u64 %p1, %rd4, %rd3;
        @%p1 bra $L_FU8_EXIT;

        cvta.to.global.u64 %rd1, %rd1;
        add.u64 %rd5, %rd1, %rd4;
        st.global.u8 [%rd5], %r4;

    $L_FU8_EXIT:
        ret;
    }

    // =========================================================================
    // 5. Warp-Reduced 4-bit Inference GEMV (`cgemm_4bit_inference_naive_*`)
    //    Block: (32, 8, 1) -> 8 rows of B[m, ldb] per CTA, 32 lanes along K.
    // =========================================================================
    .visible .entry amda_bnb_gemv_4bit_naive(
        .param .u64 a_ptr,
        .param .u64 b_ptr,
        .param .u64 absmax_ptr,
        .param .u64 code_ptr,
        .param .u64 out_ptr,
        .param .u32 m,
        .param .u32 k,
        .param .u32 a_stride,
        .param .u32 ldb,
        .param .u32 out_stride,
        .param .u32 blocksize,
        .param .u32 dtype,
        .param .u32 batch_offset
    )
    {
        .shared .align 4 .b8 s_gv[1088]; // [0..64): s_lut[16], [64..1088): s_acc[8*32]
        .reg .pred %p<10>;
        .reg .b16 %h<4>;
        .reg .f32 %f<10>;
        .reg .b32 %r<28>;
        .reg .b64 %rd<20>;

        ld.param.u64 %rd1, [a_ptr];
        ld.param.u64 %rd2, [b_ptr];
        ld.param.u64 %rd3, [absmax_ptr];
        ld.param.u64 %rd4, [code_ptr];
        ld.param.u64 %rd5, [out_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [k];
        ld.param.u32 %r3, [a_stride];
        ld.param.u32 %r4, [ldb];
        ld.param.u32 %r5, [out_stride];
        ld.param.u32 %r6, [blocksize];
        ld.param.u32 %r7, [dtype];
        ld.param.u32 %r8, [batch_offset];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd3, %rd3;
        cvta.to.global.u64 %rd5, %rd5;
        setp.ne.u64 %p1, %rd4, 0;
        @%p1 cvta.to.global.u64 %rd4, %rd4;

        mov.u32 %r9, %tid.x;  // lane 0..31
        mov.u32 %r10, %tid.y; // warp 0..7
        mad.lo.u32 %r11, %r10, 32, %r9; // flat_tid 0..255
        mov.u32 %r12, s_gv;

        // First 16 threads populate s_lut[0..16]
        setp.lt.u32 %p2, %r11, 16;
        @!%p2 bra $L_GV_LUT_SYNC;
        @!%p1 bra $L_GV_LUT_NF4;
        mul.wide.u32 %rd6, %r11, 4;
        add.u64 %rd6, %rd4, %rd6;
        ld.global.f32 %f1, [%rd6];
        bra $L_GV_LUT_ST;
    $L_GV_LUT_NF4:
        mov.f32 %f1, 0f3F800000;
        setp.eq.u32 %p3, %r11, 0;  @%p3 mov.f32 %f1, 0fBF800000;
        setp.eq.u32 %p3, %r11, 1;  @%p3 mov.f32 %f1, 0fBF3239B1;
        setp.eq.u32 %p3, %r11, 2;  @%p3 mov.f32 %f1, 0fBF066B30;
        setp.eq.u32 %p3, %r11, 3;  @%p3 mov.f32 %f1, 0fBECA32A0;
        setp.eq.u32 %p3, %r11, 4;  @%p3 mov.f32 %f1, 0fBE91A24D;
        setp.eq.u32 %p3, %r11, 5;  @%p3 mov.f32 %f1, 0fBE3D353F;
        setp.eq.u32 %p3, %r11, 6;  @%p3 mov.f32 %f1, 0fBDBA7871;
        setp.eq.u32 %p3, %r11, 7;  @%p3 mov.f32 %f1, 0f00000000;
        setp.eq.u32 %p3, %r11, 8;  @%p3 mov.f32 %f1, 0f3DA2FAFF;
        setp.eq.u32 %p3, %r11, 9;  @%p3 mov.f32 %f1, 0f3E24CAE3;
        setp.eq.u32 %p3, %r11, 10; @%p3 mov.f32 %f1, 0f3E7C04DD;
        setp.eq.u32 %p3, %r11, 11; @%p3 mov.f32 %f1, 0f3EAD033A;
        setp.eq.u32 %p3, %r11, 12; @%p3 mov.f32 %f1, 0f3EE1A4B8;
        setp.eq.u32 %p3, %r11, 13; @%p3 mov.f32 %f1, 0f3F1007AB;
        setp.eq.u32 %p3, %r11, 14; @%p3 mov.f32 %f1, 0f3F3913B3;
    $L_GV_LUT_ST:
        shl.b32 %r13, %r11, 2;
        add.u32 %r13, %r12, %r13;
        st.shared.f32 [%r13], %f1;
    $L_GV_LUT_SYNC:
        bar.sync 0;

        mov.u32 %r14, %ctaid.x;
        mad.lo.u32 %r14, %r14, 8, %r10; // row_b
        mov.u32 %r15, %ctaid.y;
        add.u32 %r15, %r15, %r8; // batch_idx

        setp.eq.u32 %p4, %r7, 0;
        setp.eq.u32 %p5, %r7, 1;
        setp.lt.u32 %p6, %r14, %r1;
        mov.f32 %f2, 0f00000000;
        @!%p6 bra $L_GV_RED;

        mul.wide.u32 %rd7, %r15, %r3; // a_row_base = batch_idx * a_stride
        mul.wide.u32 %rd8, %r14, %r4; // b_row_byte_base = row_b * ldb
        cvt.u64.u32 %rd9, %r6;        // u64(blocksize)
        mov.u32 %r16, %r9;

    $L_GV_K_LP:
        setp.ge.u32 %p7, %r16, %r2;
        @%p7 bra $L_GV_RED;
        cvt.u64.u32 %rd10, %r16;
        add.u64 %rd11, %rd7, %rd10;
        @%p4 bra $L_GV_A_F16;
        @%p5 bra $L_GV_A_BF16;
        shl.b64 %rd12, %rd11, 2;
        add.u64 %rd12, %rd1, %rd12;
        ld.global.f32 %f3, [%rd12];
        bra $L_GV_B_LD;
    $L_GV_A_F16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd1, %rd12;
        ld.global.f16 %h0, [%rd12];
        cvt.f32.f16 %f3, %h0;
        bra $L_GV_B_LD;
    $L_GV_A_BF16:
        shl.b64 %rd12, %rd11, 1;
        add.u64 %rd12, %rd1, %rd12;
        ld.global.bf16 %h0, [%rd12];
        cvt.f32.bf16 %f3, %h0;

    $L_GV_B_LD:
        shr.u32 %r17, %r16, 1;
        cvt.u64.u32 %rd13, %r17;
        add.u64 %rd13, %rd8, %rd13; // byte_off
        add.u64 %rd14, %rd2, %rd13;
        ld.global.u8 %r18, [%rd14];
        and.b32 %r19, %r16, 1;
        setp.eq.u32 %p8, %r19, 0;
        shr.u32 %r20, %r18, 4;
        and.b32 %r21, %r18, 15;
        selp.u32 %r20, %r20, %r21, %p8;
        shl.b32 %r20, %r20, 2;
        add.u32 %r20, %r12, %r20;
        ld.shared.f32 %f4, [%r20]; // code[nibble]

        shl.b64 %rd15, %rd13, 1;
        cvt.u64.u32 %rd16, %r19;
        add.u64 %rd15, %rd15, %rd16; // elem_idx
        div.u64 %rd15, %rd15, %rd9;  // blk_idx
        shl.b64 %rd15, %rd15, 2;
        add.u64 %rd15, %rd3, %rd15;
        ld.global.f32 %f5, [%rd15];
        mul.f32 %f4, %f4, %f5;
        fma.rn.f32 %f2, %f3, %f4, %f2;

        add.u32 %r16, %r16, 32;
        bra $L_GV_K_LP;

    $L_GV_RED:
        add.u32 %r22, %r12, 64; // s_acc base
        shl.b32 %r23, %r11, 2;
        add.u32 %r23, %r22, %r23;
        st.shared.f32 [%r23], %f2;
        bar.sync 0;

        mov.u32 %r24, 16;
    $L_GV_TREE:
        setp.eq.u32 %p7, %r24, 0;
        @%p7 bra $L_GV_STORE;
        setp.lt.u32 %p8, %r9, %r24;
        @!%p8 bra $L_GV_SYNC;
        shl.b32 %r25, %r24, 2;
        add.u32 %r25, %r23, %r25;
        ld.shared.f32 %f3, [%r23];
        ld.shared.f32 %f4, [%r25];
        add.f32 %f3, %f3, %f4;
        st.shared.f32 [%r23], %f3;
    $L_GV_SYNC:
        bar.sync 0;
        shr.u32 %r24, %r24, 1;
        bra $L_GV_TREE;

    $L_GV_STORE:
        @!%p6 bra $L_GV_EXIT;
        setp.eq.u32 %p8, %r9, 0;
        @!%p8 bra $L_GV_EXIT;
        ld.shared.f32 %f2, [%r23];
        mul.wide.u32 %rd17, %r15, %r5;
        cvt.u64.u32 %rd18, %r14;
        add.u64 %rd17, %rd17, %rd18;
        @%p4 bra $L_GV_ST_F16;
        @%p5 bra $L_GV_ST_BF16;
        shl.b64 %rd17, %rd17, 2;
        add.u64 %rd17, %rd5, %rd17;
        st.global.f32 [%rd17], %f2;
        bra $L_GV_EXIT;
    $L_GV_ST_F16:
        cvt.rn.f16.f32 %h1, %f2;
        shl.b64 %rd17, %rd17, 1;
        add.u64 %rd17, %rd5, %rd17;
        st.global.f16 [%rd17], %h1;
        bra $L_GV_EXIT;
    $L_GV_ST_BF16:
        cvt.rn.bf16.f32 %h1, %f2;
        shl.b64 %rd17, %rd17, 1;
        add.u64 %rd17, %rd5, %rd17;
        st.global.bf16 [%rd17], %h1;

    $L_GV_EXIT:
        ret;
    }

    // =========================================================================
    // 6. Fused Tiled 4-bit GEMM (`cgemm_4bit_*`, flat + nested double-quant)
    //    Block: (16, 16, 1), Tile: 16x16x32 in 5 KiB shared memory, zero workspace.
    // =========================================================================
    .visible .entry amda_bnb_gemm_4bit(
        .param .u64 a_ptr,
        .param .u64 b_ptr,
        .param .u64 absmax_ptr,
        .param .u64 absmax_8bit_ptr,
        .param .u64 absmax_code_ptr,
        .param .u64 absmax_offset_ptr,
        .param .u64 out_ptr,
        .param .u64 bias_ptr,
        .param .f32 host_offset,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 blocksize,
        .param .u32 quant_type,
        .param .u32 dtype,
        .param .u32 m_tile_offset
    )
    {
        // [0..1024): s_acode[256], [1024..3072): s_a[16*32], [3072..5120): s_b[16*32]
        .shared .align 4 .b8 s_g4[5120];
        .reg .pred %p<16>;
        .reg .b16 %h<4>;
        .reg .f32 %f<14>;
        .reg .b32 %r<36>;
        .reg .b64 %rd<24>;

        ld.param.u64 %rd1, [a_ptr];
        ld.param.u64 %rd2, [b_ptr];
        ld.param.u64 %rd3, [absmax_ptr];
        ld.param.u64 %rd4, [absmax_8bit_ptr];
        ld.param.u64 %rd5, [absmax_code_ptr];
        ld.param.u64 %rd6, [absmax_offset_ptr];
        ld.param.u64 %rd7, [out_ptr];
        ld.param.u64 %rd8, [bias_ptr];
        ld.param.f32 %f1, [host_offset];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [blocksize];
        ld.param.u32 %r5, [quant_type];
        ld.param.u32 %r6, [dtype];
        ld.param.u32 %r7, [m_tile_offset];

        cvta.to.global.u64 %rd7, %rd7;
        setp.ne.u32 %p1, %r3, 0;
        @%p1 cvta.to.global.u64 %rd1, %rd1;
        @%p1 cvta.to.global.u64 %rd2, %rd2;
        @%p1 cvta.to.global.u64 %rd3, %rd3;
        setp.ne.u64 %p2, %rd4, 0;
        @%p2 cvta.to.global.u64 %rd4, %rd4;
        @%p2 cvta.to.global.u64 %rd5, %rd5;
        setp.ne.u64 %p3, %rd6, 0;
        @%p3 cvta.to.global.u64 %rd6, %rd6;
        @%p3 ld.global.f32 %f1, [%rd6];
        setp.ne.u64 %p4, %rd8, 0;
        @%p4 cvta.to.global.u64 %rd8, %rd8;

        mov.u32 %r8, %tid.x;  // tx 0..15 (col in tile)
        mov.u32 %r9, %tid.y;  // ty 0..15 (row in tile)
        mad.lo.u32 %r10, %r9, 16, %r8; // flat_tid 0..255

        mov.u32 %r11, s_g4;      // s_acode
        add.u32 %r12, %r11, 1024; // s_a
        add.u32 %r13, %r11, 3072; // s_b

        @!%p2 bra $L_G4_AFTER_CODE;
        mul.wide.u32 %rd9, %r10, 4;
        add.u64 %rd9, %rd5, %rd9;
        ld.global.f32 %f2, [%rd9];
        shl.b32 %r14, %r10, 2;
        add.u32 %r14, %r11, %r14;
        st.shared.f32 [%r14], %f2;
        bar.sync 0;
    $L_G4_AFTER_CODE:

        mov.u32 %r15, %ctaid.x;
        shl.b32 %r15, %r15, 4; // n_tile_base
        mov.u32 %r16, %ctaid.y;
        add.u32 %r16, %r16, %r7;
        shl.b32 %r16, %r16, 4; // m_tile_base

        add.u32 %r17, %r16, %r9; // row
        add.u32 %r18, %r15, %r8; // col
        setp.eq.u32 %p5, %r6, 0; // f16
        setp.eq.u32 %p6, %r6, 1; // bf16
        setp.eq.u32 %p7, %r5, 1; // quant_type == 1 => FP4, else NF4
        cvt.u64.u32 %rd10, %r4;  // u64(blocksize)

        mov.f32 %f3, 0f00000000; // acc
        mov.u32 %r19, 0;         // k_base

    $L_G4_K_TILE:
        setp.ge.u32 %p8, %r19, %r3;
        @%p8 bra $L_G4_EPILOGUE;

        // Cooperative load of s_a[16, 32] & s_b[16, 32] (2 elements per thread)
        mov.u32 %r20, %r10;
    $L_G4_LOAD_LP:
        setp.ge.u32 %p9, %r20, 512;
        @%p9 bra $L_G4_LOAD_DONE;
        shr.u32 %r21, %r20, 5;  // tile_r 0..15
        and.b32 %r22, %r20, 31; // tile_c 0..31
        add.u32 %r23, %r16, %r21; // g_r
        add.u32 %r24, %r19, %r22; // g_k

        // Load A[g_r, g_k]
        mov.f32 %f4, 0f00000000;
        setp.lt.u32 %p10, %r23, %r1;
        setp.lt.u32 %p11, %r24, %r3;
        and.pred %p10, %p10, %p11;
        @!%p10 bra $L_G4_ST_SA;
        mul.wide.u32 %rd11, %r23, %r3;
        cvt.u64.u32 %rd12, %r24;
        add.u64 %rd11, %rd11, %rd12;
        @%p5 bra $L_G4_A_F16;
        @%p6 bra $L_G4_A_BF16;
        shl.b64 %rd11, %rd11, 2;
        add.u64 %rd11, %rd1, %rd11;
        ld.global.f32 %f4, [%rd11];
        bra $L_G4_ST_SA;
    $L_G4_A_F16:
        shl.b64 %rd11, %rd11, 1;
        add.u64 %rd11, %rd1, %rd11;
        ld.global.f16 %h0, [%rd11];
        cvt.f32.f16 %f4, %h0;
        bra $L_G4_ST_SA;
    $L_G4_A_BF16:
        shl.b64 %rd11, %rd11, 1;
        add.u64 %rd11, %rd1, %rd11;
        ld.global.bf16 %h0, [%rd11];
        cvt.f32.bf16 %f4, %h0;
    $L_G4_ST_SA:
        shl.b32 %r25, %r20, 2;
        add.u32 %r26, %r12, %r25;
        st.shared.f32 [%r26], %f4;

        // Load & dequantize B[g_n, g_k]
        add.u32 %r23, %r15, %r21; // g_n
        mov.f32 %f5, 0f00000000;
        setp.lt.u32 %p10, %r23, %r2;
        and.pred %p10, %p10, %p11;
        @!%p10 bra $L_G4_ST_SB;
        mul.wide.u32 %rd11, %r23, %r3;
        cvt.u64.u32 %rd12, %r24;
        add.u64 %rd11, %rd11, %rd12; // w_idx
        shr.u64 %rd13, %rd11, 1;
        add.u64 %rd13, %rd2, %rd13;
        ld.global.u8 %r27, [%rd13];
        cvt.u32.u64 %r28, %rd11;
        and.b32 %r28, %r28, 1;
        setp.eq.u32 %p12, %r28, 0;
        shr.u32 %r29, %r27, 4;
        and.b32 %r30, %r27, 15;
        selp.u32 %r29, %r29, %r30, %p12; // nibble

        @%p7 bra $L_G4_FP4_LUT;
        mov.f32 %f6, 0f3F800000;
        setp.eq.u32 %p12, %r29, 0;  @%p12 mov.f32 %f6, 0fBF800000;
        setp.eq.u32 %p12, %r29, 1;  @%p12 mov.f32 %f6, 0fBF3239B1;
        setp.eq.u32 %p12, %r29, 2;  @%p12 mov.f32 %f6, 0fBF066B30;
        setp.eq.u32 %p12, %r29, 3;  @%p12 mov.f32 %f6, 0fBECA32A0;
        setp.eq.u32 %p12, %r29, 4;  @%p12 mov.f32 %f6, 0fBE91A24D;
        setp.eq.u32 %p12, %r29, 5;  @%p12 mov.f32 %f6, 0fBE3D353F;
        setp.eq.u32 %p12, %r29, 6;  @%p12 mov.f32 %f6, 0fBDBA7871;
        setp.eq.u32 %p12, %r29, 7;  @%p12 mov.f32 %f6, 0f00000000;
        setp.eq.u32 %p12, %r29, 8;  @%p12 mov.f32 %f6, 0f3DA2FAFF;
        setp.eq.u32 %p12, %r29, 9;  @%p12 mov.f32 %f6, 0f3E24CAE3;
        setp.eq.u32 %p12, %r29, 10; @%p12 mov.f32 %f6, 0f3E7C04DD;
        setp.eq.u32 %p12, %r29, 11; @%p12 mov.f32 %f6, 0f3EAD033A;
        setp.eq.u32 %p12, %r29, 12; @%p12 mov.f32 %f6, 0f3EE1A4B8;
        setp.eq.u32 %p12, %r29, 13; @%p12 mov.f32 %f6, 0f3F1007AB;
        setp.eq.u32 %p12, %r29, 14; @%p12 mov.f32 %f6, 0f3F3913B3;
        bra $L_G4_SCALE;
    $L_G4_FP4_LUT:
        and.b32 %r30, %r29, 7;
        mov.f32 %f6, 0f3F800000;
        setp.eq.u32 %p12, %r30, 0; @%p12 mov.f32 %f6, 0f00000000;
        setp.eq.u32 %p12, %r30, 1; @%p12 mov.f32 %f6, 0f3BAAAAAB;
        setp.eq.u32 %p12, %r30, 2; @%p12 mov.f32 %f6, 0f3E2AAAAB;
        setp.eq.u32 %p12, %r30, 3; @%p12 mov.f32 %f6, 0f3E800000;
        setp.eq.u32 %p12, %r30, 4; @%p12 mov.f32 %f6, 0f3EAAAAAB;
        setp.eq.u32 %p12, %r30, 5; @%p12 mov.f32 %f6, 0f3F000000;
        setp.eq.u32 %p12, %r30, 6; @%p12 mov.f32 %f6, 0f3F2AAAAB;
        and.b32 %r31, %r29, 8;
        setp.ne.u32 %p12, %r31, 0;
        @%p12 neg.f32 %f6, %f6;

    $L_G4_SCALE:
        div.u64 %rd14, %rd11, %rd10; // blk = w_idx / blocksize
        @%p2 bra $L_G4_NESTED_SC;
        shl.b64 %rd15, %rd14, 2;
        add.u64 %rd15, %rd3, %rd15;
        ld.global.f32 %f7, [%rd15];
        bra $L_G4_MUL_SC;
    $L_G4_NESTED_SC:
        add.u64 %rd15, %rd4, %rd14;
        ld.global.u8 %r31, [%rd15];
        shl.b32 %r31, %r31, 2;
        add.u32 %r31, %r11, %r31;
        ld.shared.f32 %f8, [%r31]; // absmax_code[q8]
        shr.u64 %rd16, %rd14, 8;   // blk / 256
        shl.b64 %rd16, %rd16, 2;
        add.u64 %rd16, %rd3, %rd16;
        ld.global.f32 %f9, [%rd16]; // outer absmax
        fma.rn.f32 %f7, %f8, %f9, %f1;
    $L_G4_MUL_SC:
        mul.f32 %f5, %f6, %f7;

    $L_G4_ST_SB:
        add.u32 %r26, %r13, %r25;
        st.shared.f32 [%r26], %f5;
        add.u32 %r20, %r20, 256;
        bra $L_G4_LOAD_LP;

    $L_G4_LOAD_DONE:
        bar.sync 0;

        shl.b32 %r32, %r9, 7;
        add.u32 %r32, %r12, %r32; // &s_a[ty * 32]
        shl.b32 %r33, %r8, 7;
        add.u32 %r33, %r13, %r33; // &s_b[tx * 32]
        mov.u32 %r34, 0;
    $L_G4_DOT_LP:
        setp.ge.u32 %p9, %r34, 128;
        @%p9 bra $L_G4_DOT_DONE;
        add.u32 %r25, %r32, %r34;
        add.u32 %r26, %r33, %r34;
        ld.shared.f32 %f4, [%r25];
        ld.shared.f32 %f5, [%r26];
        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r34, %r34, 4;
        bra $L_G4_DOT_LP;
    $L_G4_DOT_DONE:
        bar.sync 0;
        add.u32 %r19, %r19, 32;
        bra $L_G4_K_TILE;

    $L_G4_EPILOGUE:
        setp.lt.u32 %p10, %r17, %r1;
        setp.lt.u32 %p11, %r18, %r2;
        and.pred %p10, %p10, %p11;
        @!%p10 bra $L_G4_EXIT;

        @!%p4 bra $L_G4_STORE;
        cvt.u64.u32 %rd17, %r18;
        @%p5 bra $L_G4_BIAS_F16;
        @%p6 bra $L_G4_BIAS_BF16;
        shl.b64 %rd17, %rd17, 2;
        add.u64 %rd17, %rd8, %rd17;
        ld.global.f32 %f10, [%rd17];
        add.f32 %f3, %f3, %f10;
        bra $L_G4_STORE;
    $L_G4_BIAS_F16:
        shl.b64 %rd17, %rd17, 1;
        add.u64 %rd17, %rd8, %rd17;
        ld.global.f16 %h0, [%rd17];
        cvt.f32.f16 %f10, %h0;
        add.f32 %f3, %f3, %f10;
        bra $L_G4_STORE;
    $L_G4_BIAS_BF16:
        shl.b64 %rd17, %rd17, 1;
        add.u64 %rd17, %rd8, %rd17;
        ld.global.bf16 %h0, [%rd17];
        cvt.f32.bf16 %f10, %h0;
        add.f32 %f3, %f3, %f10;

    $L_G4_STORE:
        mul.wide.u32 %rd18, %r17, %r2;
        cvt.u64.u32 %rd19, %r18;
        add.u64 %rd18, %rd18, %rd19;
        @%p5 bra $L_G4_ST_F16;
        @%p6 bra $L_G4_ST_BF16;
        shl.b64 %rd18, %rd18, 2;
        add.u64 %rd18, %rd7, %rd18;
        st.global.f32 [%rd18], %f3;
        bra $L_G4_EXIT;
    $L_G4_ST_F16:
        cvt.rn.f16.f32 %h1, %f3;
        shl.b64 %rd18, %rd18, 1;
        add.u64 %rd18, %rd7, %rd18;
        st.global.f16 [%rd18], %h1;
        bra $L_G4_EXIT;
    $L_G4_ST_BF16:
        cvt.rn.bf16.f32 %h1, %f3;
        shl.b64 %rd18, %rd18, 1;
        add.u64 %rd18, %rd7, %rd18;
        st.global.bf16 [%rd18], %h1;

    $L_G4_EXIT:
        ret;
    }

    // =========================================================================
    // 7. Fused Flat/Nested 4-bit Dequantize + Bias Add for Matrix-Core `cublasGemmEx`
    // =========================================================================
    .visible .entry amda_bnb_dequant_4bit_nested(
        .param .u64 b_ptr,
        .param .u64 absmax_ptr,
        .param .u64 absmax_8bit_ptr,
        .param .u64 absmax_code_ptr,
        .param .u64 absmax_offset_ptr,
        .param .u64 out_ptr,
        .param .f32 host_offset,
        .param .u64 elem_offset,
        .param .u64 total_elems,
        .param .u32 blocksize,
        .param .u32 quant_type,
        .param .u32 out_dtype
    )
    {
        .shared .align 4 .b8 s_ndcode[1024];
        .reg .pred %p<12>;
        .reg .b16 %h<2>;
        .reg .f32 %f<10>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<18>;

        ld.param.u64 %rd1, [b_ptr];
        ld.param.u64 %rd2, [absmax_ptr];
        ld.param.u64 %rd3, [absmax_8bit_ptr];
        ld.param.u64 %rd4, [absmax_code_ptr];
        ld.param.u64 %rd5, [absmax_offset_ptr];
        ld.param.u64 %rd6, [out_ptr];
        ld.param.f32 %f1, [host_offset];
        ld.param.u64 %rd7, [elem_offset];
        ld.param.u64 %rd8, [total_elems];
        ld.param.u32 %r1, [blocksize];
        ld.param.u32 %r2, [quant_type];
        ld.param.u32 %r3, [out_dtype];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvta.to.global.u64 %rd6, %rd6;
        setp.ne.u64 %p1, %rd3, 0;
        @%p1 cvta.to.global.u64 %rd3, %rd3;
        @%p1 cvta.to.global.u64 %rd4, %rd4;
        setp.ne.u64 %p2, %rd5, 0;
        @%p2 cvta.to.global.u64 %rd5, %rd5;
        @%p2 ld.global.f32 %f1, [%rd5];

        mov.u32 %r4, %tid.x;
        mov.u32 %r5, s_ndcode;
        @!%p1 bra $L_ND_AFTER_CODE;
        mul.wide.u32 %rd9, %r4, 4;
        add.u64 %rd9, %rd4, %rd9;
        ld.global.f32 %f2, [%rd9];
        shl.b32 %r6, %r4, 2;
        add.u32 %r6, %r5, %r6;
        st.shared.f32 [%r6], %f2;
        bar.sync 0;
    $L_ND_AFTER_CODE:

        mov.u32 %r6, %ctaid.x;
        mad.lo.u32 %r7, %r6, 256, %r4;
        cvt.u64.u32 %rd10, %r7;
        add.u64 %rd10, %rd10, %rd7; // w_idx
        setp.ge.u64 %p3, %rd10, %rd8;
        @%p3 bra $L_ND_EXIT;

        shr.u64 %rd11, %rd10, 1;
        add.u64 %rd11, %rd1, %rd11;
        ld.global.u8 %r8, [%rd11];
        cvt.u32.u64 %r9, %rd10;
        and.b32 %r9, %r9, 1;
        setp.eq.u32 %p4, %r9, 0;
        shr.u32 %r10, %r8, 4;
        and.b32 %r11, %r8, 15;
        selp.u32 %r10, %r10, %r11, %p4;

        setp.eq.u32 %p5, %r2, 1;
        @%p5 bra $L_ND_FP4;
        mov.f32 %f3, 0f3F800000;
        setp.eq.u32 %p6, %r10, 0;  @%p6 mov.f32 %f3, 0fBF800000;
        setp.eq.u32 %p6, %r10, 1;  @%p6 mov.f32 %f3, 0fBF3239B1;
        setp.eq.u32 %p6, %r10, 2;  @%p6 mov.f32 %f3, 0fBF066B30;
        setp.eq.u32 %p6, %r10, 3;  @%p6 mov.f32 %f3, 0fBECA32A0;
        setp.eq.u32 %p6, %r10, 4;  @%p6 mov.f32 %f3, 0fBE91A24D;
        setp.eq.u32 %p6, %r10, 5;  @%p6 mov.f32 %f3, 0fBE3D353F;
        setp.eq.u32 %p6, %r10, 6;  @%p6 mov.f32 %f3, 0fBDBA7871;
        setp.eq.u32 %p6, %r10, 7;  @%p6 mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p6, %r10, 8;  @%p6 mov.f32 %f3, 0f3DA2FAFF;
        setp.eq.u32 %p6, %r10, 9;  @%p6 mov.f32 %f3, 0f3E24CAE3;
        setp.eq.u32 %p6, %r10, 10; @%p6 mov.f32 %f3, 0f3E7C04DD;
        setp.eq.u32 %p6, %r10, 11; @%p6 mov.f32 %f3, 0f3EAD033A;
        setp.eq.u32 %p6, %r10, 12; @%p6 mov.f32 %f3, 0f3EE1A4B8;
        setp.eq.u32 %p6, %r10, 13; @%p6 mov.f32 %f3, 0f3F1007AB;
        setp.eq.u32 %p6, %r10, 14; @%p6 mov.f32 %f3, 0f3F3913B3;
        bra $L_ND_SC;
    $L_ND_FP4:
        and.b32 %r11, %r10, 7;
        mov.f32 %f3, 0f3F800000;
        setp.eq.u32 %p6, %r11, 0; @%p6 mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p6, %r11, 1; @%p6 mov.f32 %f3, 0f3BAAAAAB;
        setp.eq.u32 %p6, %r11, 2; @%p6 mov.f32 %f3, 0f3E2AAAAB;
        setp.eq.u32 %p6, %r11, 3; @%p6 mov.f32 %f3, 0f3E800000;
        setp.eq.u32 %p6, %r11, 4; @%p6 mov.f32 %f3, 0f3EAAAAAB;
        setp.eq.u32 %p6, %r11, 5; @%p6 mov.f32 %f3, 0f3F000000;
        setp.eq.u32 %p6, %r11, 6; @%p6 mov.f32 %f3, 0f3F2AAAAB;
        and.b32 %r12, %r10, 8;
        setp.ne.u32 %p6, %r12, 0;
        @%p6 neg.f32 %f3, %f3;

    $L_ND_SC:
        cvt.u64.u32 %rd12, %r1;
        div.u64 %rd13, %rd10, %rd12;
        @%p1 bra $L_ND_NESTED;
        shl.b64 %rd14, %rd13, 2;
        add.u64 %rd14, %rd2, %rd14;
        ld.global.f32 %f4, [%rd14];
        bra $L_ND_ST;
    $L_ND_NESTED:
        add.u64 %rd14, %rd3, %rd13;
        ld.global.u8 %r12, [%rd14];
        shl.b32 %r12, %r12, 2;
        add.u32 %r12, %r5, %r12;
        ld.shared.f32 %f5, [%r12];
        shr.u64 %rd15, %rd13, 8;
        shl.b64 %rd15, %rd15, 2;
        add.u64 %rd15, %rd2, %rd15;
        ld.global.f32 %f6, [%rd15];
        fma.rn.f32 %f4, %f5, %f6, %f1;

    $L_ND_ST:
        mul.f32 %f3, %f3, %f4;
        setp.eq.u32 %p7, %r3, 0;
        setp.eq.u32 %p8, %r3, 1;
        @%p7 bra $L_ND_ST_F16;
        @%p8 bra $L_ND_ST_BF16;
        shl.b64 %rd16, %rd10, 2;
        add.u64 %rd16, %rd6, %rd16;
        st.global.f32 [%rd16], %f3;
        bra $L_ND_EXIT;
    $L_ND_ST_F16:
        cvt.rn.f16.f32 %h0, %f3;
        shl.b64 %rd16, %rd10, 1;
        add.u64 %rd16, %rd6, %rd16;
        st.global.f16 [%rd16], %h0;
        bra $L_ND_EXIT;
    $L_ND_ST_BF16:
        cvt.rn.bf16.f32 %h0, %f3;
        shl.b64 %rd16, %rd10, 1;
        add.u64 %rd16, %rd6, %rd16;
        st.global.bf16 [%rd16], %h0;

    $L_ND_EXIT:
        ret;
    }

    .visible .entry amda_bnb_bias_add(
        .param .u64 out_ptr,
        .param .u64 bias_ptr,
        .param .u64 elem_offset,
        .param .u64 total_elems,
        .param .u32 cols,
        .param .u32 dtype
    )
    {
        .reg .pred %p<6>;
        .reg .b16 %h<4>;
        .reg .f32 %f<4>;
        .reg .b32 %r<8>;
        .reg .b64 %rd<12>;

        ld.param.u64 %rd1, [out_ptr];
        ld.param.u64 %rd2, [bias_ptr];
        ld.param.u64 %rd3, [elem_offset];
        ld.param.u64 %rd4, [total_elems];
        ld.param.u32 %r1, [cols];
        ld.param.u32 %r2, [dtype];

        mov.u32 %r3, %ctaid.x;
        mov.u32 %r4, %tid.x;
        mad.lo.u32 %r5, %r3, 256, %r4;
        cvt.u64.u32 %rd5, %r5;
        add.u64 %rd5, %rd5, %rd3;
        setp.ge.u64 %p1, %rd5, %rd4;
        @%p1 bra $L_BA_EXIT;

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd2, %rd2;
        cvt.u64.u32 %rd6, %r1;
        rem.u64 %rd7, %rd5, %rd6; // col

        setp.eq.u32 %p2, %r2, 0;
        setp.eq.u32 %p3, %r2, 1;
        @%p2 bra $L_BA_F16;
        @%p3 bra $L_BA_BF16;
        shl.b64 %rd8, %rd5, 2;
        add.u64 %rd8, %rd1, %rd8;
        ld.global.f32 %f1, [%rd8];
        shl.b64 %rd9, %rd7, 2;
        add.u64 %rd9, %rd2, %rd9;
        ld.global.f32 %f2, [%rd9];
        add.f32 %f1, %f1, %f2;
        st.global.f32 [%rd8], %f1;
        bra $L_BA_EXIT;
    $L_BA_F16:
        shl.b64 %rd8, %rd5, 1;
        add.u64 %rd8, %rd1, %rd8;
        ld.global.f16 %h0, [%rd8];
        cvt.f32.f16 %f1, %h0;
        shl.b64 %rd9, %rd7, 1;
        add.u64 %rd9, %rd2, %rd9;
        ld.global.f16 %h1, [%rd9];
        cvt.f32.f16 %f2, %h1;
        add.f32 %f1, %f1, %f2;
        cvt.rn.f16.f32 %h2, %f1;
        st.global.f16 [%rd8], %h2;
        bra $L_BA_EXIT;
    $L_BA_BF16:
        shl.b64 %rd8, %rd5, 1;
        add.u64 %rd8, %rd1, %rd8;
        ld.global.bf16 %h0, [%rd8];
        cvt.f32.bf16 %f1, %h0;
        shl.b64 %rd9, %rd7, 1;
        add.u64 %rd9, %rd2, %rd9;
        ld.global.bf16 %h1, [%rd9];
        cvt.f32.bf16 %f2, %h1;
        add.f32 %f1, %f1, %f2;
        cvt.rn.bf16.f32 %h2, %f1;
        st.global.bf16 [%rd8], %h2;

    $L_BA_EXIT:
        ret;
    }
"#,
    "\0"
);

#[cfg(test)]
pub(crate) fn bnb_train_kernels_ptx_source() -> &'static str {
    BNB_TRAIN_KERNELS_PTX.trim_end_matches('\0')
}

#[derive(Clone, Copy)]
struct BnbTrainModule {
    _module: usize,
    fn_quant_blockwise: usize,
    fn_adamw_8bit: usize,
    fn_adamw_32bit: usize,
    fn_fill_f32: usize,
    fn_fill_u8: usize,
    fn_gemv_4bit_naive: usize,
    fn_gemm_4bit: usize,
    fn_dequant_4bit_nested: usize,
    fn_bias_add: usize,
}

static BNB_TRAIN_MOD: OnceLock<Mutex<HashMap<usize, BnbTrainModule>>> = OnceLock::new();

fn ensure_active_ctx(api: &CudaDispatchTable) -> usize {
    let mut cur_ctx: CUcontext = core::ptr::null_mut();
    let _ = (api.cu_ctx_get_current)(&mut cur_ctx);
    if cur_ctx.is_null() {
        let _ = (api.cuda_set_device)(0);
        let _ = (api.cu_ctx_get_current)(&mut cur_ctx);
    }
    cur_ctx as usize
}

fn load_bnb_train_module(api: &CudaDispatchTable) -> Result<BnbTrainModule, CublasStatusT> {
    let ctx_key = ensure_active_ctx(api);
    let lock = BNB_TRAIN_MOD.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if let Some(m) = guard.get(&ctx_key) {
        return Ok(*m);
    }
    let mut module: CUmodule = core::ptr::null_mut();
    if (api.cu_module_load_data)(&mut module, BNB_TRAIN_KERNELS_PTX.as_ptr().cast())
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
    let build = || -> Result<BnbTrainModule, CublasStatusT> {
        Ok(BnbTrainModule {
            _module: module as usize,
            fn_quant_blockwise: get(c"amda_bnb_quant_blockwise")?,
            fn_adamw_8bit: get(c"amda_bnb_adamw_8bit_blockwise")?,
            fn_adamw_32bit: get(c"amda_bnb_adamw_32bit")?,
            fn_fill_f32: get(c"amda_bnb_fill_f32")?,
            fn_fill_u8: get(c"amda_bnb_fill_u8")?,
            fn_gemv_4bit_naive: get(c"amda_bnb_gemv_4bit_naive")?,
            fn_gemm_4bit: get(c"amda_bnb_gemm_4bit")?,
            fn_dequant_4bit_nested: get(c"amda_bnb_dequant_4bit_nested")?,
            fn_bias_add: get(c"amda_bnb_bias_add")?,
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
// 1. Blockwise Quantization (`NF4`, `8-bit dynamic code`, `FP4`) & `_i64` Dequantize
// ============================================================================

/// Blockwise quantization into 8-bit dynamic codebooks (`AMDA_BNB_QUANT_8BIT`, e.g. `nested=True`
/// `absmax` statistics compression), 4-bit NormalFloat (`AMDA_BNB_QUANT_NF4`), or 4-bit E2M1
/// (`AMDA_BNB_QUANT_FP4`) from `FP16`, `BF16`, or `FP32` inputs on `stream`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbQuantizeBlockwise(
    code: *const c_float,
    a: *const c_void,
    absmax: *mut c_float,
    out: *mut u8,
    blocksize: c_int,
    n: i64,
    quant_mode: c_int,
    in_dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if blocksize <= 0
            || n < 0
            || !valid_bnb_quant_mode(quant_mode)
            || !valid_bnb_dtype(in_dtype)
            || (quant_mode != AMDA_BNB_QUANT_8BIT && (blocksize & 1) != 0)
        {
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
        let m = load_bnb_train_module(api)?;

        let mut d_code = if code.is_null() {
            0
        } else {
            code as CUdeviceptr
        };
        let mut d_a = a as CUdeviceptr;
        let mut d_abs = absmax as CUdeviceptr;
        let mut d_out = out as CUdeviceptr;
        let mut n_u64 = n as u64;
        let mut bs = blocksize as u32;
        let mut qm = quant_mode as u32;
        let mut idt = in_dtype as u32;

        let total_blocks = n_u64.div_ceil(u64::from(bs));
        let mut done_blocks = 0u64;
        while done_blocks < total_blocks {
            let chunk = (total_blocks - done_blocks).min(MAX_GRID_X_BLOCKS) as u32;
            let mut boff = done_blocks;
            let mut params: [*mut c_void; 9] = [
                (&mut d_code as *mut CUdeviceptr).cast(),
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_abs as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut boff as *mut u64).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut bs as *mut u32).cast(),
                (&mut qm as *mut u32).cast(),
                (&mut idt as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                m.fn_quant_blockwise as CUfunction,
                chunk,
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
            done_blocks += u64::from(chunk);
        }
        Ok(())
    })
}

/// 64-bit element-count blockwise dequantization supporting tensors exceeding `i32::MAX` elements.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbDequantizeBlockwiseI64(
    code: *const c_float,
    a: *const u8,
    absmax: *const c_float,
    out: *mut c_void,
    blocksize: c_int,
    n: i64,
    quant_mode: c_int,
    out_dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    if blocksize <= 0
        || n < 0
        || !valid_bnb_quant_mode(quant_mode)
        || !valid_bnb_dtype(out_dtype)
    {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    if n == 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    if a.is_null()
        || absmax.is_null()
        || out.is_null()
        || (quant_mode == AMDA_BNB_QUANT_8BIT && code.is_null())
    {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    let step_align = i64::from(blocksize).saturating_mul(2).max(2);
    let max_chunk_blocks = ((i64::from(c_int::MAX) / 2) / step_align).max(1);
    let max_chunk_elems = max_chunk_blocks * step_align;
    let out_elem_sz = elem_byte_size(out_dtype);

    let mut offset = 0i64;
    while offset < n {
        let chunk = (n - offset).min(max_chunk_elems);
        let a_off = if quant_mode == AMDA_BNB_QUANT_8BIT {
            offset as usize
        } else {
            (offset / 2) as usize
        };
        let abs_off = (offset / i64::from(blocksize)) as usize;
        let out_off = (offset as usize).saturating_mul(out_elem_sz);
        let status = unsafe {
            amdaBnbDequantizeBlockwise(
                code,
                a.add(a_off),
                absmax.add(abs_off),
                (out as *mut u8).add(out_off).cast(),
                blocksize,
                chunk as c_int,
                quant_mode,
                out_dtype,
                stream,
            )
        };
        if status != CublasStatusT::CUBLAS_STATUS_SUCCESS {
            return status;
        }
        offset += chunk;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

macro_rules! bnb_quant_c_alias {
    ($fn_name:ident, $fn_i64_name:ident, $quant_mode:expr, $in_dtype:expr) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            code: *const c_float,
            a: *const c_void,
            absmax: *mut c_float,
            out: *mut u8,
            blocksize: c_int,
            n: i64,
        ) {
            let _ = amdaBnbQuantizeBlockwise(
                code,
                a,
                absmax,
                out,
                blocksize,
                n,
                $quant_mode,
                $in_dtype,
                core::ptr::null_mut(),
            );
        }

        #[no_mangle]
        pub extern "C" fn $fn_i64_name(
            code: *const c_float,
            a: *const c_void,
            absmax: *mut c_float,
            out: *mut u8,
            blocksize: c_int,
            n: i64,
        ) {
            let _ = amdaBnbQuantizeBlockwise(
                code,
                a,
                absmax,
                out,
                blocksize,
                n,
                $quant_mode,
                $in_dtype,
                core::ptr::null_mut(),
            );
        }
    };
}

bnb_quant_c_alias!(
    cquantize_blockwise_fp32,
    cquantize_blockwise_fp32_i64,
    AMDA_BNB_QUANT_8BIT,
    AMDA_WHEEL_DTYPE_F32
);
bnb_quant_c_alias!(
    cquantize_blockwise_fp16,
    cquantize_blockwise_fp16_i64,
    AMDA_BNB_QUANT_8BIT,
    AMDA_WHEEL_DTYPE_F16
);
bnb_quant_c_alias!(
    cquantize_blockwise_bf16,
    cquantize_blockwise_bf16_i64,
    AMDA_BNB_QUANT_8BIT,
    AMDA_WHEEL_DTYPE_BF16
);
bnb_quant_c_alias!(
    cquantize_blockwise_fp32_nf4,
    cquantize_blockwise_fp32_nf4_i64,
    AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_F32
);
bnb_quant_c_alias!(
    cquantize_blockwise_fp16_nf4,
    cquantize_blockwise_fp16_nf4_i64,
    AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_F16
);
bnb_quant_c_alias!(
    cquantize_blockwise_bf16_nf4,
    cquantize_blockwise_bf16_nf4_i64,
    AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_BF16
);
bnb_quant_c_alias!(
    cquantize_blockwise_fp32_fp4,
    cquantize_blockwise_fp32_fp4_i64,
    AMDA_BNB_QUANT_FP4,
    AMDA_WHEEL_DTYPE_F32
);
bnb_quant_c_alias!(
    cquantize_blockwise_fp16_fp4,
    cquantize_blockwise_fp16_fp4_i64,
    AMDA_BNB_QUANT_FP4,
    AMDA_WHEEL_DTYPE_F16
);
bnb_quant_c_alias!(
    cquantize_blockwise_bf16_fp4,
    cquantize_blockwise_bf16_fp4_i64,
    AMDA_BNB_QUANT_FP4,
    AMDA_WHEEL_DTYPE_BF16
);

macro_rules! bnb_dequant_i64_c_alias {
    ($fn_name:ident, $quant_mode:expr, $out_dtype:expr) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            code: *const c_float,
            a: *const u8,
            absmax: *const c_float,
            out: *mut c_void,
            blocksize: c_int,
            n: i64,
            stream: CudaStreamT,
        ) {
            let _ = amdaBnbDequantizeBlockwiseI64(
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

bnb_dequant_i64_c_alias!(
    cdequantize_blockwise_fp32_i64,
    AMDA_BNB_QUANT_8BIT,
    AMDA_WHEEL_DTYPE_F32
);
bnb_dequant_i64_c_alias!(
    cdequantize_blockwise_fp32_fp4_i64,
    AMDA_BNB_QUANT_FP4,
    AMDA_WHEEL_DTYPE_F32
);
bnb_dequant_i64_c_alias!(
    cdequantize_blockwise_fp32_nf4_i64,
    AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_F32
);
bnb_dequant_i64_c_alias!(
    cdequantize_blockwise_bf16_i64,
    AMDA_BNB_QUANT_8BIT,
    AMDA_WHEEL_DTYPE_BF16
);
bnb_dequant_i64_c_alias!(
    cdequantize_blockwise_bf16_fp4_i64,
    AMDA_BNB_QUANT_FP4,
    AMDA_WHEEL_DTYPE_BF16
);
bnb_dequant_i64_c_alias!(
    cdequantize_blockwise_bf16_nf4_i64,
    AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_BF16
);
bnb_dequant_i64_c_alias!(
    cdequantize_blockwise_fp16_i64,
    AMDA_BNB_QUANT_8BIT,
    AMDA_WHEEL_DTYPE_F16
);
bnb_dequant_i64_c_alias!(
    cdequantize_blockwise_fp16_fp4_i64,
    AMDA_BNB_QUANT_FP4,
    AMDA_WHEEL_DTYPE_F16
);
bnb_dequant_i64_c_alias!(
    cdequantize_blockwise_fp16_nf4_i64,
    AMDA_BNB_QUANT_NF4,
    AMDA_WHEEL_DTYPE_F16
);

// ============================================================================
// 2. Fused `AdamW8bit` / `PagedAdamW8bit` (`blocksize = 256`) & 32-bit `AdamW`
// ============================================================================

#[inline]
fn compute_bias_corrections(beta1: f32, beta2: f32, step: c_int) -> (f32, f32) {
    let s = step.max(1);
    let bc1 = (1.0 - f64::from(beta1).powi(s)).max(1e-12) as f32;
    let bc2 = (1.0 - f64::from(beta2).powi(s)).max(1e-12) as f32;
    (bc1, bc2)
}

/// Fused blockwise 8-bit decoupled AdamW step (`blocksize = 256` per `absmax1`/`absmax2` block)
/// against caller-supplied 256-entry dynamic quantile maps (`qmap1`, `qmap2`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbAdamW8bitBlockwise(
    p: *mut c_void,
    g: *const c_void,
    state1: *mut u8,
    state2: *mut u8,
    beta1: c_float,
    beta2: c_float,
    _beta3: c_float,
    _alpha: c_float,
    eps: c_float,
    step: c_int,
    lr: c_float,
    qmap1: *const c_float,
    qmap2: *const c_float,
    absmax1: *mut c_float,
    absmax2: *mut c_float,
    weight_decay: c_float,
    gnorm_scale: c_float,
    skip_zeros: c_int,
    n: c_int,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if n < 0 || step < 1 || !valid_bnb_dtype(dtype) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n == 0 {
            return Ok(());
        }
        if p.is_null()
            || g.is_null()
            || state1.is_null()
            || state2.is_null()
            || qmap1.is_null()
            || qmap2.is_null()
            || absmax1.is_null()
            || absmax2.is_null()
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let api = resolve_cuda_api()?;
        let m = load_bnb_train_module(api)?;
        let (mut bc1, mut bc2) = compute_bias_corrections(beta1, beta2, step);

        let mut d_p = p as CUdeviceptr;
        let mut d_g = g as CUdeviceptr;
        let mut d_s1 = state1 as CUdeviceptr;
        let mut d_s2 = state2 as CUdeviceptr;
        let mut d_qm1 = qmap1 as CUdeviceptr;
        let mut d_qm2 = qmap2 as CUdeviceptr;
        let mut d_am1 = absmax1 as CUdeviceptr;
        let mut d_am2 = absmax2 as CUdeviceptr;
        let mut b1 = beta1;
        let mut b2 = beta2;
        let mut eps_v = eps;
        let mut lr_v = lr;
        let mut wd = weight_decay;
        let mut gns = gnorm_scale;
        let mut sz = u32::from(skip_zeros != 0);
        let mut n_u32 = n as u32;
        let mut dt = dtype as u32;

        let total_blocks = n_u32.div_ceil(256);
        let mut done = 0u32;
        let max_chunk = MAX_GRID_X_BLOCKS as u32;
        while done < total_blocks {
            let chunk = (total_blocks - done).min(max_chunk);
            let mut boff = done;
            let mut params: [*mut c_void; 20] = [
                (&mut d_p as *mut CUdeviceptr).cast(),
                (&mut d_g as *mut CUdeviceptr).cast(),
                (&mut d_s1 as *mut CUdeviceptr).cast(),
                (&mut d_s2 as *mut CUdeviceptr).cast(),
                (&mut d_qm1 as *mut CUdeviceptr).cast(),
                (&mut d_qm2 as *mut CUdeviceptr).cast(),
                (&mut d_am1 as *mut CUdeviceptr).cast(),
                (&mut d_am2 as *mut CUdeviceptr).cast(),
                (&mut b1 as *mut f32).cast(),
                (&mut b2 as *mut f32).cast(),
                (&mut eps_v as *mut f32).cast(),
                (&mut lr_v as *mut f32).cast(),
                (&mut wd as *mut f32).cast(),
                (&mut gns as *mut f32).cast(),
                (&mut bc1 as *mut f32).cast(),
                (&mut bc2 as *mut f32).cast(),
                (&mut sz as *mut u32).cast(),
                (&mut n_u32 as *mut u32).cast(),
                (&mut dt as *mut u32).cast(),
                (&mut boff as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                m.fn_adamw_8bit as CUfunction,
                chunk,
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
            done += chunk;
        }
        Ok(())
    })
}

macro_rules! bnb_adam8bit_c_alias {
    ($fn_name:ident, $opt_alias:ident, $dtype:expr) => {
        #[allow(clippy::too_many_arguments)]
        #[no_mangle]
        pub extern "C" fn $fn_name(
            p: *mut c_void,
            g: *const c_void,
            state1: *mut u8,
            state2: *mut u8,
            beta1: c_float,
            beta2: c_float,
            beta3: c_float,
            alpha: c_float,
            eps: c_float,
            step: c_int,
            lr: c_float,
            qmap1: *const c_float,
            qmap2: *const c_float,
            absmax1: *mut c_float,
            absmax2: *mut c_float,
            weight_decay: c_float,
            gnorm_scale: c_float,
            skip_zeros: bool,
            n: c_int,
        ) {
            let _ = amdaBnbAdamW8bitBlockwise(
                p,
                g,
                state1,
                state2,
                beta1,
                beta2,
                beta3,
                alpha,
                eps,
                step,
                lr,
                qmap1,
                qmap2,
                absmax1,
                absmax2,
                weight_decay,
                gnorm_scale,
                c_int::from(skip_zeros),
                n,
                $dtype,
                core::ptr::null_mut(),
            );
        }

        #[allow(clippy::too_many_arguments)]
        #[no_mangle]
        pub extern "C" fn $opt_alias(
            p: *mut c_void,
            g: *const c_void,
            state1: *mut u8,
            state2: *mut u8,
            beta1: c_float,
            beta2: c_float,
            beta3: c_float,
            alpha: c_float,
            eps: c_float,
            step: c_int,
            lr: c_float,
            qmap1: *const c_float,
            qmap2: *const c_float,
            absmax1: *mut c_float,
            absmax2: *mut c_float,
            weight_decay: c_float,
            gnorm_scale: c_float,
            skip_zeros: bool,
            n: c_int,
        ) {
            $fn_name(
                p,
                g,
                state1,
                state2,
                beta1,
                beta2,
                beta3,
                alpha,
                eps,
                step,
                lr,
                qmap1,
                qmap2,
                absmax1,
                absmax2,
                weight_decay,
                gnorm_scale,
                skip_zeros,
                n,
            );
        }
    };
}

bnb_adam8bit_c_alias!(
    cadam_8bit_blockwise_grad_fp32,
    coptimizer8bit_blockwise_grad_fp32,
    AMDA_WHEEL_DTYPE_F32
);
bnb_adam8bit_c_alias!(
    cadam_8bit_blockwise_grad_fp16,
    coptimizer8bit_blockwise_grad_fp16,
    AMDA_WHEEL_DTYPE_F16
);
bnb_adam8bit_c_alias!(
    cadam_8bit_blockwise_grad_bf16,
    coptimizer8bit_blockwise_grad_bf16,
    AMDA_WHEEL_DTYPE_BF16
);

/// Fused 32-bit state decoupled AdamW step used by `bitsandbytes` `AdamW8bit` / `PagedAdamW8bit`
/// for 1D RMSNorm/LayerNorm/bias parameters below `min_8bit_size = 4096`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbAdamW32bit(
    g: *const c_void,
    p: *mut c_void,
    state1: *mut c_float,
    state2: *mut c_float,
    unorm_vec: *mut c_float,
    max_unorm: c_float,
    param_norm: c_float,
    beta1: c_float,
    beta2: c_float,
    _beta3: c_float,
    _alpha: c_float,
    eps: c_float,
    weight_decay: c_float,
    step: c_int,
    lr: c_float,
    gnorm_scale: c_float,
    skip_zeros: c_int,
    n: c_int,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if n < 0 || step < 1 || !valid_bnb_dtype(dtype) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n == 0 {
            return Ok(());
        }
        if g.is_null() || p.is_null() || state1.is_null() || state2.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let api = resolve_cuda_api()?;
        let m = load_bnb_train_module(api)?;
        let (mut bc1, mut bc2) = compute_bias_corrections(beta1, beta2, step);

        let mut d_g = g as CUdeviceptr;
        let mut d_p = p as CUdeviceptr;
        let mut d_s1 = state1 as CUdeviceptr;
        let mut d_s2 = state2 as CUdeviceptr;
        let mut d_un = if unorm_vec.is_null() {
            0
        } else {
            unorm_vec as CUdeviceptr
        };
        let mut mu = max_unorm;
        let mut pn = param_norm;
        let mut b1 = beta1;
        let mut b2 = beta2;
        let mut eps_v = eps;
        let mut wd = weight_decay;
        let mut lr_v = lr;
        let mut gns = gnorm_scale;
        let mut sz = u32::from(skip_zeros != 0);
        let mut n_u32 = n as u32;
        let mut dt = dtype as u32;

        let total_blocks = n_u32.div_ceil(256);
        let mut done = 0u32;
        let max_chunk = MAX_GRID_X_BLOCKS as u32;
        while done < total_blocks {
            let chunk = (total_blocks - done).min(max_chunk);
            let mut boff = done;
            let mut params: [*mut c_void; 19] = [
                (&mut d_g as *mut CUdeviceptr).cast(),
                (&mut d_p as *mut CUdeviceptr).cast(),
                (&mut d_s1 as *mut CUdeviceptr).cast(),
                (&mut d_s2 as *mut CUdeviceptr).cast(),
                (&mut d_un as *mut CUdeviceptr).cast(),
                (&mut mu as *mut f32).cast(),
                (&mut pn as *mut f32).cast(),
                (&mut b1 as *mut f32).cast(),
                (&mut b2 as *mut f32).cast(),
                (&mut eps_v as *mut f32).cast(),
                (&mut wd as *mut f32).cast(),
                (&mut lr_v as *mut f32).cast(),
                (&mut gns as *mut f32).cast(),
                (&mut bc1 as *mut f32).cast(),
                (&mut bc2 as *mut f32).cast(),
                (&mut sz as *mut u32).cast(),
                (&mut n_u32 as *mut u32).cast(),
                (&mut dt as *mut u32).cast(),
                (&mut boff as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                m.fn_adamw_32bit as CUfunction,
                chunk,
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
            done += chunk;
        }
        Ok(())
    })
}

macro_rules! bnb_adam32bit_c_alias {
    ($fn_name:ident, $dtype:expr) => {
        #[allow(clippy::too_many_arguments)]
        #[no_mangle]
        pub extern "C" fn $fn_name(
            g: *const c_void,
            p: *mut c_void,
            state1: *mut c_float,
            state2: *mut c_float,
            unorm_vec: *mut c_float,
            max_unorm: c_float,
            param_norm: c_float,
            beta1: c_float,
            beta2: c_float,
            beta3: c_float,
            alpha: c_float,
            eps: c_float,
            weight_decay: c_float,
            step: c_int,
            lr: c_float,
            gnorm_scale: c_float,
            skip_zeros: bool,
            n: c_int,
        ) {
            let _ = amdaBnbAdamW32bit(
                g,
                p,
                state1,
                state2,
                unorm_vec,
                max_unorm,
                param_norm,
                beta1,
                beta2,
                beta3,
                alpha,
                eps,
                weight_decay,
                step,
                lr,
                gnorm_scale,
                c_int::from(skip_zeros),
                n,
                $dtype,
                core::ptr::null_mut(),
            );
        }
    };
}

bnb_adam32bit_c_alias!(cadam32bit_grad_fp32, AMDA_WHEEL_DTYPE_F32);
bnb_adam32bit_c_alias!(cadam32bit_grad_fp16, AMDA_WHEEL_DTYPE_F16);
bnb_adam32bit_c_alias!(cadam32bit_grad_bf16, AMDA_WHEEL_DTYPE_BF16);

// ============================================================================
// 3. `PagedAdamW8bit` Managed Memory (`USERPTR` 1:1 SVM) & GPU Fill Helpers
// ============================================================================

/// Allocates 1:1 SVM `USERPTR` managed memory (`cuMemAllocManaged`) accessible from both CPU and GPU.
#[no_mangle]
pub extern "C" fn cget_managed_ptr(bytes: usize) -> *mut c_void {
    catch_unwind(AssertUnwindSafe(|| {
        let Ok(api) = resolve_cuda_api() else {
            return core::ptr::null_mut();
        };
        let _ = ensure_active_ctx(api);
        let Some(alloc_managed) = resolve_bnb_cuda_mem_api().cu_mem_alloc_managed else {
            return core::ptr::null_mut();
        };
        let mut dptr: CUdeviceptr = 0;
        if alloc_managed(&mut dptr, bytes.max(16), 1) == CUDA_SUCCESS {
            dptr as *mut c_void
        } else {
            core::ptr::null_mut()
        }
    }))
    .unwrap_or(core::ptr::null_mut())
}

/// Prefetches managed memory onto `device` (`-1` for host CPU or GPU ordinal) via `cuMemPrefetchAsync`.
#[no_mangle]
pub extern "C" fn cprefetch(ptr: *mut c_void, bytes: usize, device: c_int) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || bytes == 0 {
            return;
        }
        if let Ok(api) = resolve_cuda_api() {
            let _ = ensure_active_ctx(api);
        }
        if let Some(prefetch_fn) = resolve_bnb_cuda_mem_api().cu_mem_prefetch_async {
            let _ = prefetch_fn(ptr as CUdeviceptr, bytes, device, core::ptr::null_mut());
        }
    }));
}

/// Fills `n` `f32` elements at `a` with `val` on the default GPU stream (`bitsandbytes.functional.fill`).
#[no_mangle]
pub extern "C" fn cfill_fp32(a: *mut c_float, _b: *mut c_float, val: c_float, n: i64) {
    let _ = blas_try(|| {
        if a.is_null() || n <= 0 {
            return Ok(());
        }
        let api = resolve_cuda_api()?;
        let m = load_bnb_train_module(api)?;
        let mut d_a = a as CUdeviceptr;
        let mut n_u64 = n as u64;
        let mut v = val;
        let total_blocks = n_u64.div_ceil(256);
        let mut done_blocks = 0u64;
        while done_blocks < total_blocks {
            let chunk = (total_blocks - done_blocks).min(MAX_GRID_X_BLOCKS) as u32;
            let mut elem_off = done_blocks * 256;
            let mut params: [*mut c_void; 4] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut elem_off as *mut u64).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut v as *mut f32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                m.fn_fill_f32 as CUfunction,
                chunk,
                1,
                1,
                256,
                1,
                1,
                0,
                core::ptr::null_mut(),
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != CUDA_SUCCESS {
                return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
            }
            done_blocks += u64::from(chunk);
        }
        Ok(())
    });
}

/// Fills `n` `u8` elements at `a` with `val` on the default GPU stream (`bitsandbytes.functional.fill`).
#[no_mangle]
pub extern "C" fn cfill_uint8(a: *mut u8, _b: *mut u8, val: u8, n: i64) {
    let _ = blas_try(|| {
        if a.is_null() || n <= 0 {
            return Ok(());
        }
        let api = resolve_cuda_api()?;
        let m = load_bnb_train_module(api)?;
        let mut d_a = a as CUdeviceptr;
        let mut n_u64 = n as u64;
        let mut v = u32::from(val);
        let total_blocks = n_u64.div_ceil(256);
        let mut done_blocks = 0u64;
        while done_blocks < total_blocks {
            let chunk = (total_blocks - done_blocks).min(MAX_GRID_X_BLOCKS) as u32;
            let mut elem_off = done_blocks * 256;
            let mut params: [*mut c_void; 4] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut elem_off as *mut u64).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut v as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                m.fn_fill_u8 as CUfunction,
                chunk,
                1,
                1,
                256,
                1,
                1,
                0,
                core::ptr::null_mut(),
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != CUDA_SUCCESS {
                return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
            }
            done_blocks += u64::from(chunk);
        }
        Ok(())
    });
}

// ============================================================================
// 4. `Linear4bit` GEMV (`cgemm_4bit_inference_naive_*`) & GEMM (`cgemm_4bit_*`)
// ============================================================================

/// Clean-room GPU 4-bit inference GEMV/GEMM (`out[n, m] = A[n, k] @ dequant(B[m, ldb], code, absmax)^T`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbGemm4bitInferenceNaive(
    m: c_int,
    n: c_int,
    k: c_int,
    a: *const c_void,
    b: *const u8,
    absmax: *const c_float,
    code: *const c_float,
    out: *mut c_void,
    lda: c_int,
    ldb: c_int,
    ldc: c_int,
    blocksize: c_int,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if m < 0 || n < 0 || k < 0 || blocksize <= 0 || !valid_bnb_dtype(dtype) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        if out.is_null() || (k > 0 && (a.is_null() || b.is_null() || absmax.is_null() || ldb <= 0))
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let api = resolve_cuda_api()?;
        let mod_handles = load_bnb_train_module(api)?;

        let mut d_a = if a.is_null() { 0 } else { a as CUdeviceptr };
        let mut d_b = if b.is_null() { 0 } else { b as CUdeviceptr };
        let mut d_abs = if absmax.is_null() {
            0
        } else {
            absmax as CUdeviceptr
        };
        let mut d_code = if code.is_null() {
            0
        } else {
            code as CUdeviceptr
        };
        let mut d_out = out as CUdeviceptr;
        let mut m_u32 = m as u32;
        let mut k_u32 = k as u32;
        // Upstream `bitsandbytes` `gemv_4bit` / Unsloth `fast_gemv` passes `lda = m` when `n == 1`.
        let mut a_stride = if n > 1 && lda >= k {
            lda as u32
        } else {
            k.max(0) as u32
        };
        let mut ldb_u32 = ldb.max(1) as u32;
        let mut out_stride = ldc.max(m) as u32;
        let mut bs = blocksize as u32;
        let mut dt = dtype as u32;

        let gx = m_u32.div_ceil(8);
        let total_batch = n as u32;
        let mut done = 0u32;
        while done < total_batch {
            let chunk = (total_batch - done).min(MAX_GRID_Y_U32);
            let mut boff = done;
            let mut params: [*mut c_void; 13] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_abs as *mut CUdeviceptr).cast(),
                (&mut d_code as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut m_u32 as *mut u32).cast(),
                (&mut k_u32 as *mut u32).cast(),
                (&mut a_stride as *mut u32).cast(),
                (&mut ldb_u32 as *mut u32).cast(),
                (&mut out_stride as *mut u32).cast(),
                (&mut bs as *mut u32).cast(),
                (&mut dt as *mut u32).cast(),
                (&mut boff as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                mod_handles.fn_gemv_4bit_naive as CUfunction,
                gx,
                chunk,
                1,
                32,
                8,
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

macro_rules! bnb_gemm_4bit_naive_c_alias {
    ($fn_name:ident, $dtype:expr) => {
        #[allow(clippy::too_many_arguments)]
        #[no_mangle]
        pub extern "C" fn $fn_name(
            m: c_int,
            n: c_int,
            k: c_int,
            a: *const c_void,
            b: *const u8,
            absmax: *const c_float,
            code: *const c_float,
            out: *mut c_void,
            lda: c_int,
            ldb: c_int,
            ldc: c_int,
            blocksize: c_int,
            stream: CudaStreamT,
        ) {
            let _ = amdaBnbGemm4bitInferenceNaive(
                m, n, k, a, b, absmax, code, out, lda, ldb, ldc, blocksize, $dtype, stream,
            );
        }
    };
}

bnb_gemm_4bit_naive_c_alias!(cgemm_4bit_inference_naive_bf16, AMDA_WHEEL_DTYPE_BF16);
bnb_gemm_4bit_naive_c_alias!(cgemm_4bit_inference_naive_fp16, AMDA_WHEEL_DTYPE_F16);
bnb_gemm_4bit_naive_c_alias!(cgemm_4bit_inference_naive_fp32, AMDA_WHEEL_DTYPE_F32);

struct BnbGemmScratchEntry {
    handle: usize,
    scratch_ptr: CUdeviceptr,
    scratch_cap: usize,
}

static BNB_GEMM_SCRATCH: OnceLock<Mutex<HashMap<(usize, usize), BnbGemmScratchEntry>>> =
    OnceLock::new();

fn is_stream_capturing(stream: CudaStreamT) -> bool {
    if let Some(check) = resolve_extended_cuda_api().cu_stream_is_capturing {
        let mut status: c_int = 0;
        if check(stream as CUstream, &mut status) == CUDA_SUCCESS && status != 0 {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn try_launch_matrix_core_4bit_gemm(
    api: &CudaDispatchTable,
    mod_handles: &BnbTrainModule,
    a: *const c_void,
    b: *const u8,
    absmax: *const c_float,
    absmax_8bit: *const u8,
    absmax_code: *const c_float,
    d_abs_off: CUdeviceptr,
    host_off: f32,
    out: *mut c_void,
    bias: *const c_void,
    m: c_int,
    n: c_int,
    k: c_int,
    blocksize: c_int,
    quant_type: c_int,
    dtype: c_int,
    stream: CudaStreamT,
) -> Option<Result<(), CublasStatusT>> {
    if m < 32 || n < 16 || k < 16 || is_stream_capturing(stream) {
        return None;
    }
    let total_w = (n as u64).checked_mul(k as u64)?;
    let needed_bytes = (total_w as usize).checked_mul(elem_byte_size(dtype))?;
    if needed_bytes == 0 || needed_bytes > MAX_SCRATCH_DEQUANT_BYTES {
        return None;
    }
    let ext = resolve_extended_cuda_api();
    let (Some(alloc_fn), Some(free_fn)) = (ext.cu_mem_alloc, ext.cu_mem_free) else {
        return None;
    };

    let ctx_key = ensure_active_ctx(api);
    let key = (ctx_key, stream as usize);
    let lock = BNB_GEMM_SCRATCH.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };

    // Bound cached stream scratch entries to prevent unbounded VRAM growth across transient streams.
    if !guard.contains_key(&key) && guard.len() >= 4 {
        if let Some(evict_key) = guard.keys().next().copied() {
            if let Some(evicted) = guard.remove(&evict_key) {
                if evicted.scratch_ptr != 0 {
                    let _ = free_fn(evicted.scratch_ptr);
                }
                if evicted.handle != 0 {
                    let _ = crate::cublasDestroy_v2(evicted.handle as CublasHandleT);
                }
            }
        }
    }

    let entry = guard.entry(key).or_insert(BnbGemmScratchEntry {
        handle: 0,
        scratch_ptr: 0,
        scratch_cap: 0,
    });
    if entry.handle == 0 {
        let mut h: CublasHandleT = core::ptr::null_mut();
        if cublasCreate_v2(&mut h) != CublasStatusT::CUBLAS_STATUS_SUCCESS {
            return None;
        }
        entry.handle = h as usize;
    }
    if entry.scratch_cap < needed_bytes {
        if entry.scratch_ptr != 0 {
            let _ = free_fn(entry.scratch_ptr);
            entry.scratch_ptr = 0;
            entry.scratch_cap = 0;
        }
        let mut new_ptr: CUdeviceptr = 0;
        if alloc_fn(&mut new_ptr, needed_bytes) != CUDA_SUCCESS || new_ptr == 0 {
            return None;
        }
        entry.scratch_ptr = new_ptr;
        entry.scratch_cap = needed_bytes;
    }

    let handle = entry.handle as CublasHandleT;
    let scratch_b = entry.scratch_ptr;

    // 1. Fused flat/nested 4-bit dequantize of B[n, k] into `scratch_b` on `stream`
    let mut d_b = b as CUdeviceptr;
    let mut d_abs = absmax as CUdeviceptr;
    let mut d_abs8 = if absmax_8bit.is_null() {
        0
    } else {
        absmax_8bit as CUdeviceptr
    };
    let mut d_acode = if absmax_code.is_null() {
        0
    } else {
        absmax_code as CUdeviceptr
    };
    let mut d_aoff = d_abs_off;
    let mut d_sc = scratch_b;
    let mut h_off = host_off;
    let mut tot_u64 = total_w;
    let mut bs_u32 = blocksize as u32;
    let mut qt_u32 = quant_type as u32;
    let mut dt_u32 = dtype as u32;

    let total_blocks = tot_u64.div_ceil(256);
    let mut done_blocks = 0u64;
    while done_blocks < total_blocks {
        let chunk = (total_blocks - done_blocks).min(MAX_GRID_X_BLOCKS) as u32;
        let mut eoff = done_blocks * 256;
        let mut params: [*mut c_void; 12] = [
            (&mut d_b as *mut CUdeviceptr).cast(),
            (&mut d_abs as *mut CUdeviceptr).cast(),
            (&mut d_abs8 as *mut CUdeviceptr).cast(),
            (&mut d_acode as *mut CUdeviceptr).cast(),
            (&mut d_aoff as *mut CUdeviceptr).cast(),
            (&mut d_sc as *mut CUdeviceptr).cast(),
            (&mut h_off as *mut f32).cast(),
            (&mut eoff as *mut u64).cast(),
            (&mut tot_u64 as *mut u64).cast(),
            (&mut bs_u32 as *mut u32).cast(),
            (&mut qt_u32 as *mut u32).cast(),
            (&mut dt_u32 as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            mod_handles.fn_dequant_4bit_nested as CUfunction,
            chunk,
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
            return Some(Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED));
        }
        done_blocks += u64::from(chunk);
    }

    // 2. Row-major Out[m, n] = A[m, k] @ W[n, k]^T <=> Col-major Out_col[n, m] = W_col[k, n]^T @ A_col[k, m]
    let _ = cublasSetStream_v2(handle, stream);
    let cuda_dt = to_cuda_data_type(dtype);
    let alpha = 1.0f32;
    let beta = 0.0f32;
    let gemm_status = cublasGemmEx(
        handle,
        CublasOperationT::CUBLAS_OP_T,
        CublasOperationT::CUBLAS_OP_N,
        n,
        m,
        k,
        (&alpha as *const f32).cast(),
        scratch_b as *const c_void,
        cuda_dt,
        k,
        a,
        cuda_dt,
        k,
        (&beta as *const f32).cast(),
        out,
        cuda_dt,
        n,
        CublasComputeTypeT::CUBLAS_COMPUTE_32F,
        CublasGemmAlgoT::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    drop(guard);
    if gemm_status != CublasStatusT::CUBLAS_STATUS_SUCCESS {
        return Some(Err(gemm_status));
    }

    // 3. Optional bias epilogue `Out[r, c] += bias[c]`
    if !bias.is_null() {
        let total_out = (m as u64) * (n as u64);
        let mut d_out = out as CUdeviceptr;
        let mut d_bias = bias as CUdeviceptr;
        let mut tot_o = total_out;
        let mut cols = n as u32;
        let out_blocks = total_out.div_ceil(256);
        let mut done_o = 0u64;
        while done_o < out_blocks {
            let chunk = (out_blocks - done_o).min(MAX_GRID_X_BLOCKS) as u32;
            let mut eoff = done_o * 256;
            let mut params: [*mut c_void; 6] = [
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut d_bias as *mut CUdeviceptr).cast(),
                (&mut eoff as *mut u64).cast(),
                (&mut tot_o as *mut u64).cast(),
                (&mut cols as *mut u32).cast(),
                (&mut dt_u32 as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                mod_handles.fn_bias_add as CUfunction,
                chunk,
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
                return Some(Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED));
            }
            done_o += u64::from(chunk);
        }
    }

    Some(Ok(()))
}

/// Clean-room 4-bit `Linear4bit` GEMM (`Out[m, n] = A[m, k] @ dequant(B[n, k])^T + bias[n]`,
/// `quant_type == 1 => FP4, 2 => NF4`), supporting both flat `absmax` and nested double-quantized
/// `absmax_8bit + absmax_code + absmax_offset` across all `m >= 1` on `stream`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaBnbGemm4bit(
    a: *const c_void,
    b: *const u8,
    absmax: *const c_float,
    absmax_8bit: *const u8,
    absmax_code: *const c_float,
    absmax_offset: *const c_float,
    out: *mut c_void,
    bias: *const c_void,
    m: c_int,
    n: c_int,
    k: c_int,
    blocksize: c_int,
    quant_type: c_int,
    dtype: c_int,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if m < 0
            || n < 0
            || k < 0
            || blocksize <= 0
            || !matches!(quant_type, 1 | 2)
            || !valid_bnb_dtype(dtype)
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        if out.is_null()
            || (k > 0
                && (a.is_null()
                    || b.is_null()
                    || absmax.is_null()
                    || (!absmax_8bit.is_null() && absmax_code.is_null())))
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let api = resolve_cuda_api()?;
        let mod_handles = load_bnb_train_module(api)?;
        let (d_abs_off, host_off) = if absmax_8bit.is_null() {
            (0, 0.0)
        } else {
            resolve_absmax_offset_arg(absmax_offset)
        };

        if k > 0 {
            if let Some(res) = try_launch_matrix_core_4bit_gemm(
                api,
                &mod_handles,
                a,
                b,
                absmax,
                absmax_8bit,
                absmax_code,
                d_abs_off,
                host_off,
                out,
                bias,
                m,
                n,
                k,
                blocksize,
                quant_type,
                dtype,
                stream,
            ) {
                return res;
            }
        }

        let mut d_a = if a.is_null() { 0 } else { a as CUdeviceptr };
        let mut d_b = if b.is_null() { 0 } else { b as CUdeviceptr };
        let mut d_abs = if absmax.is_null() {
            0
        } else {
            absmax as CUdeviceptr
        };
        let mut d_abs8 = if absmax_8bit.is_null() {
            0
        } else {
            absmax_8bit as CUdeviceptr
        };
        let mut d_acode = if absmax_code.is_null() {
            0
        } else {
            absmax_code as CUdeviceptr
        };
        let mut d_aoff = d_abs_off;
        let mut d_out = out as CUdeviceptr;
        let mut d_bias = if bias.is_null() {
            0
        } else {
            bias as CUdeviceptr
        };
        let mut h_off = host_off;
        let mut m_u32 = m as u32;
        let mut n_u32 = n as u32;
        let mut k_u32 = k as u32;
        let mut bs_u32 = blocksize as u32;
        let mut qt_u32 = quant_type as u32;
        let mut dt_u32 = dtype as u32;

        let gx = n_u32.div_ceil(16);
        let total_m_tiles = m_u32.div_ceil(16);
        let mut done_m = 0u32;
        while done_m < total_m_tiles {
            let chunk_y = (total_m_tiles - done_m).min(MAX_GRID_Y_U32);
            let mut m_toff = done_m;
            let mut params: [*mut c_void; 16] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_abs as *mut CUdeviceptr).cast(),
                (&mut d_abs8 as *mut CUdeviceptr).cast(),
                (&mut d_acode as *mut CUdeviceptr).cast(),
                (&mut d_aoff as *mut CUdeviceptr).cast(),
                (&mut d_out as *mut CUdeviceptr).cast(),
                (&mut d_bias as *mut CUdeviceptr).cast(),
                (&mut h_off as *mut f32).cast(),
                (&mut m_u32 as *mut u32).cast(),
                (&mut n_u32 as *mut u32).cast(),
                (&mut k_u32 as *mut u32).cast(),
                (&mut bs_u32 as *mut u32).cast(),
                (&mut qt_u32 as *mut u32).cast(),
                (&mut dt_u32 as *mut u32).cast(),
                (&mut m_toff as *mut u32).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                mod_handles.fn_gemm_4bit as CUfunction,
                gx,
                chunk_y,
                1,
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
            done_m += chunk_y;
        }
        Ok(())
    })
}

macro_rules! bnb_gemm_4bit_c_alias {
    ($fn_name:ident, $dtype:expr) => {
        #[allow(clippy::too_many_arguments)]
        #[no_mangle]
        pub extern "C" fn $fn_name(
            a: *const c_void,
            b: *const u8,
            absmax: *const c_float,
            absmax_8bit: *const u8,
            absmax_code: *const c_float,
            absmax_offset: *const c_float,
            out: *mut c_void,
            bias: *const c_void,
            m: c_int,
            n: c_int,
            k: c_int,
            blocksize: c_int,
            quant_type: c_int,
            stream: CudaStreamT,
        ) {
            let _ = amdaBnbGemm4bit(
                a,
                b,
                absmax,
                absmax_8bit,
                absmax_code,
                absmax_offset,
                out,
                bias,
                m,
                n,
                k,
                blocksize,
                quant_type,
                $dtype,
                stream,
            );
        }
    };
}

bnb_gemm_4bit_c_alias!(cgemm_4bit_bf16, AMDA_WHEEL_DTYPE_BF16);
bnb_gemm_4bit_c_alias!(cgemm_4bit_fp16, AMDA_WHEEL_DTYPE_F16);
bnb_gemm_4bit_c_alias!(cgemm_4bit_fp32, AMDA_WHEEL_DTYPE_F32);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wheel_ops::{
        cdequantize_blockwise_bf16_nf4, cdequantize_blockwise_fp16_nf4,
        cdequantize_blockwise_fp32_fp4, cdequantize_blockwise_fp32_nf4,
    };
    use amda_compiler::{
        emit_llvm_ir, lower_ptx_to_ir, parse_ptx, validate_llvm_ir, Compiler, TierPolicy,
    };
    use amda_cuda::{
        cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, cudaSetDevice, CudaErrorT,
        CudaMemcpyKind,
    };
    use amda_elf::IsaTarget;

    use crate::tests::BLAS_TEST_LOCK as BNB_TEST_LOCK;

    const NF4_LUT: [f32; 16] = [
        f32::from_bits(0xBF80_0000),
        f32::from_bits(0xBF32_39B1),
        f32::from_bits(0xBF06_6B30),
        f32::from_bits(0xBECA_32A0),
        f32::from_bits(0xBE91_A24D),
        f32::from_bits(0xBE3D_353F),
        f32::from_bits(0xBDBA_7871),
        0.0,
        f32::from_bits(0x3DA2_FAFF),
        f32::from_bits(0x3E24_CAE3),
        f32::from_bits(0x3E7C_04DD),
        f32::from_bits(0x3EAD_033A),
        f32::from_bits(0x3EE1_A4B8),
        f32::from_bits(0x3F10_07AB),
        f32::from_bits(0x3F39_13B3),
        f32::from_bits(0x3F80_0000),
    ];

    const FP4_LUT: [f32; 16] = [
        0.0,
        f32::from_bits(0x3BAA_AAAB),
        f32::from_bits(0x3E2A_AAAB),
        f32::from_bits(0x3E80_0000),
        f32::from_bits(0x3EAA_AAAB),
        f32::from_bits(0x3F00_0000),
        f32::from_bits(0x3F2A_AAAB),
        1.0,
        -0.0,
        -f32::from_bits(0x3BAA_AAAB),
        -f32::from_bits(0x3E2A_AAAB),
        -f32::from_bits(0x3E80_0000),
        -f32::from_bits(0x3EAA_AAAB),
        -f32::from_bits(0x3F00_0000),
        -f32::from_bits(0x3F2A_AAAB),
        -1.0,
    ];

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return 0x7FC0;
        }
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    }

    fn bf16_bits_to_f32(b: u16) -> f32 {
        f32::from_bits(u32::from(b) << 16)
    }

    fn f32_to_f16_bits(val: f32) -> u16 {
        let b = val.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32;
        let frac = b & 0x007F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | u16::from(frac != 0);
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let m = frac | 0x0080_0000;
            let shift = (14 - new_exp) as u32;
            let round = 1u32 << (shift - 1);
            let sticky = (m & (round - 1)) != 0;
            let mut sub = m >> shift;
            if (m & round) != 0 && (sticky || (sub & 1) != 0) {
                sub += 1;
            }
            return sign | (sub as u16);
        }
        let round = 0x1000u32;
        let sticky = (frac & 0x0FFF) != 0;
        let mut h_frac = frac >> 13;
        let mut h_exp = new_exp as u32;
        if (frac & round) != 0 && (sticky || (h_frac & 1) != 0) {
            h_frac += 1;
            if h_frac == 0x0400 {
                h_frac = 0;
                h_exp += 1;
                if h_exp >= 31 {
                    return sign | 0x7C00;
                }
            }
        }
        sign | ((h_exp as u16) << 10) | (h_frac as u16)
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = (u32::from(h & 0x8000)) << 16;
        let exp = u32::from((h >> 10) & 0x1F);
        let frac = u32::from(h & 0x03FF);
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let v = (frac as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }

    /// Clean-room 256-entry dynamic exponent codebook matching `bitsandbytes.functional.create_dynamic_map`.
    fn create_dynamic_map(signed: bool) -> [f32; 256] {
        let mut vals = Vec::with_capacity(256);
        vals.push(0.0f32);
        let non_sign_bits: u32 = if signed { 7 } else { 8 };
        let max_exp: u32 = 7;
        for i in 0..max_exp {
            let m_bits = non_sign_bits - 1 - i;
            let count = 1usize << m_bits;
            let scale = 10.0f64.powi(-(i as i32));
            for j in 0..count {
                let frac = if count == 1 {
                    1.0
                } else {
                    0.1 + 0.9 * (j as f64) / ((count - 1) as f64)
                };
                let v = (frac * scale) as f32;
                vals.push(v);
                if signed {
                    vals.push(-v);
                }
            }
        }
        let smallest = 10.0f64.powi(-(max_exp as i32)) as f32;
        if signed {
            vals.push(-smallest);
        } else {
            vals.push(smallest);
        }
        assert_eq!(vals.len(), 256);
        vals.sort_by(|a, b| a.total_cmp(b));
        let mut out = [0.0f32; 256];
        out.copy_from_slice(&vals);
        out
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

    fn upload_slice<T: Copy>(slice: &[T]) -> *mut c_void {
        let byte_len = core::mem::size_of_val(slice);
        let bytes = unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) };
        upload_bytes(bytes)
    }

    fn download_vec<T: Copy + Default>(d: *const c_void, len: usize) -> Vec<T> {
        let mut out = vec![T::default(); len];
        let byte_len = core::mem::size_of_val(out.as_slice());
        if byte_len > 0 {
            assert_eq!(
                cudaMemcpy(
                    out.as_mut_ptr().cast(),
                    d,
                    byte_len,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
        }
        out
    }

    fn cosine_similarity_f64(a: &[f64], b: &[f64]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    #[test]
    fn bnb_train_ptx_dry_compiles_across_all_5_isa_targets() {
        let ptx = bnb_train_kernels_ptx_source();
        let compiler = Compiler::with_cache_dir(None);
        let module = parse_ptx(ptx).expect("BNB_TRAIN_KERNELS_PTX must parse");
        assert_eq!(module.kernels.len(), 9);
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1030,
        ] {
            let ir = lower_ptx_to_ir(&module, target)
                .unwrap_or_else(|e| panic!("lower_ptx_to_ir failed on {target:?}: {e}"));
            let llvm = emit_llvm_ir(&ir, target);
            validate_llvm_ir(&llvm)
                .unwrap_or_else(|e| panic!("validate_llvm_ir failed on {target:?}: {e}"));
            let art0 = compiler
                .compile_ptx_with_policy(ptx, target, TierPolicy::ForceTier0)
                .unwrap_or_else(|e| panic!("ForceTier0 failed on {target:?}: {e}"));
            let parsed0 = amda_elf::parse_hsaco(&art0.hsaco).expect("valid Tier-0 HSACO");
            for k in &module.kernels {
                assert!(
                    parsed0.kernels.iter().any(|ek| ek.name == k.name),
                    "missing Tier-0 kernel {} on {target:?}",
                    k.name
                );
            }
            let art1 = compiler
                .compile_ptx_with_policy(ptx, target, TierPolicy::ForceTier1)
                .unwrap_or_else(|e| panic!("ForceTier1 failed on {target:?}: {e}"));
            let parsed1 = amda_elf::parse_hsaco(&art1.hsaco).expect("valid Tier-1 HSACO");
            for k in &module.kernels {
                assert!(
                    parsed1.kernels.iter().any(|ek| ek.name == k.name),
                    "missing Tier-1 kernel {} on {target:?}",
                    k.name
                );
            }
        }
    }

    #[test]
    fn bnb_train_nf4_fp4_and_nested_double_quant_roundtrip_all_dtypes_and_blocksizes() {
        let _guard = BNB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        // 1. Exact 16-level NF4 & FP4 codebook roundtrip (including all-zero block + odd trailing element)
        {
            let mut exact_vals = Vec::with_capacity(33);
            for &v in &NF4_LUT {
                exact_vals.push(v * 2.5);
            }
            exact_vals.extend(core::iter::repeat_n(0.0f32, 16)); // block with absmax == 0.0 -> nibble 7
            exact_vals.push(-0.525_073_05 * 1.5); // odd trailing 33rd element (high nibble=2, low nibble=0)

            let n = exact_vals.len();
            let bs = 16;
            let n_blocks = n.div_ceil(bs);
            let packed_len = n.div_ceil(2);
            let d_in = upload_slice(&exact_vals);
            let d_abs = upload_slice(&vec![0.0f32; n_blocks]);
            let d_q = upload_slice(&vec![0xFFu8; packed_len]);
            let d_out = upload_slice(&vec![0.0f32; n]);

            cquantize_blockwise_fp32_nf4(
                core::ptr::null(),
                d_in,
                d_abs.cast(),
                d_q.cast(),
                bs as c_int,
                n as i64,
            );
            let got_q: Vec<u8> = download_vec(d_q, packed_len);
            for (pair, &got_byte) in got_q.iter().enumerate().take(8) {
                let want_byte = ((2 * pair as u8) << 4) | (2 * pair as u8 + 1);
                assert_eq!(got_byte, want_byte, "NF4 nibble pair {pair}");
            }
            // Zero block maps every element to NF4 index 7 -> (7 << 4) | 7 = 0x77
            for (blk_pair, &byte) in got_q[8..16].iter().enumerate() {
                assert_eq!(byte, 0x77, "zero block pair {}", blk_pair + 8);
            }
            // Trailing odd element (1-elem block: norm == -1.0 -> index 0 in high nibble, 0 in low nibble)
            assert_eq!(got_q[16], 0x00);

            cdequantize_blockwise_fp32_nf4_i64(
                core::ptr::null(),
                d_q.cast(),
                d_abs.cast(),
                d_out,
                bs as c_int,
                n as i64,
                core::ptr::null_mut(),
            );
            let got_deq: Vec<f32> = download_vec(d_out, n);
            for i in 0..n {
                assert!(
                    (got_deq[i] - exact_vals[i]).abs() < 1e-5,
                    "NF4 exact roundtrip[{i}]: got {} vs {}",
                    got_deq[i],
                    exact_vals[i]
                );
            }

            // Also verify FP4 exact roundtrip + zero block -> 0x00
            let mut fp4_vals = Vec::with_capacity(32);
            for (idx, &v) in FP4_LUT.iter().enumerate() {
                fp4_vals.push(if idx == 8 { 0.0 } else { v * 3.0 });
            }
            fp4_vals.extend(core::iter::repeat_n(0.0f32, 16));
            let d_fp4_in = upload_slice(&fp4_vals);
            cquantize_blockwise_fp32_fp4(
                core::ptr::null(),
                d_fp4_in,
                d_abs.cast(),
                d_q.cast(),
                16,
                32,
            );
            let got_fp4_q: Vec<u8> = download_vec(d_q, 16);
            for &byte in &got_fp4_q[8..16] {
                assert_eq!(byte, 0x00, "FP4 zero block must map to nibble 0");
            }
            cdequantize_blockwise_fp32_fp4(
                core::ptr::null(),
                d_q.cast(),
                d_abs.cast(),
                d_out,
                16,
                32,
                core::ptr::null_mut(),
            );
            let got_fp4_deq: Vec<f32> = download_vec(d_out, 32);
            for i in 0..32 {
                assert!(
                    (got_fp4_deq[i] - fp4_vals[i]).abs() < 1e-5,
                    "FP4 exact roundtrip[{i}]: got {} vs {}",
                    got_fp4_deq[i],
                    fp4_vals[i]
                );
            }

            for p in [d_in, d_fp4_in, d_abs, d_q, d_out] {
                let _ = cudaFree(p);
            }
        }

        // 2. Full `NF4` + `nested=True` 8-bit `absmax` double-quantization roundtrip across
        //    `blocksize in {64, 128, 256}` and all 3 dtypes (`FP16`, `BF16`, `FP32`)!
        let dyn_code = create_dynamic_map(true);
        let d_code8 = upload_slice(&dyn_code);
        let n = 16_384usize;
        let src_f32: Vec<f32> = (0..n)
            .map(|i| {
                let u1 = (((i * 7919 + 104_729) % 65_536) as f32 + 0.5) / 65_536.0;
                let u2 = (((i * 6151 + 32_749) % 65_536) as f32 + 0.5) / 65_536.0;
                let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                let group_scale = 0.35 + 0.15 * ((i / 64) % 7) as f32;
                z * group_scale
            })
            .collect();
        let src_f16: Vec<u16> = src_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let src_bf16: Vec<u16> = src_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();

        for blocksize in [64usize, 128, 256] {
            let num_blocks = n / blocksize;
            let outer_bs = 256usize;
            let num_outer = num_blocks.div_ceil(outer_bs);

            for dtype in [
                AMDA_WHEEL_DTYPE_F16,
                AMDA_WHEEL_DTYPE_BF16,
                AMDA_WHEEL_DTYPE_F32,
            ] {
                let d_in = match dtype {
                    AMDA_WHEEL_DTYPE_F16 => upload_slice(&src_f16),
                    AMDA_WHEEL_DTYPE_BF16 => upload_slice(&src_bf16),
                    _ => upload_slice(&src_f32),
                };
                let d_abs = upload_slice(&vec![0.0f32; num_blocks]);
                let d_q4 = upload_slice(&vec![0u8; n / 2]);

                match dtype {
                    AMDA_WHEEL_DTYPE_F16 => cquantize_blockwise_fp16_nf4(
                        core::ptr::null(),
                        d_in,
                        d_abs.cast(),
                        d_q4.cast(),
                        blocksize as c_int,
                        n as i64,
                    ),
                    AMDA_WHEEL_DTYPE_BF16 => cquantize_blockwise_bf16_nf4(
                        core::ptr::null(),
                        d_in,
                        d_abs.cast(),
                        d_q4.cast(),
                        blocksize as c_int,
                        n as i64,
                    ),
                    _ => cquantize_blockwise_fp32_nf4(
                        core::ptr::null(),
                        d_in,
                        d_abs.cast(),
                        d_q4.cast(),
                        blocksize as c_int,
                        n as i64,
                    ),
                }

                // `nested=True`: subtract mean `offset`, quantize centered `absmax` to 8-bit dynamic codebook,
                // then dequantize `absmax_hat = dequant_8bit(q_absmax, state2) + offset` and dequantize NF4!
                let mut h_abs: Vec<f32> = download_vec(d_abs, num_blocks);
                let offset = h_abs.iter().map(|&x| f64::from(x)).sum::<f64>() as f32
                    / (num_blocks as f32);
                for x in &mut h_abs {
                    *x -= offset;
                }
                let d_abs_centered = upload_slice(&h_abs);
                let d_abs_q8 = upload_slice(&vec![0u8; num_blocks]);
                let d_abs2 = upload_slice(&vec![0.0f32; num_outer]);
                cquantize_blockwise_fp32(
                    d_code8.cast(),
                    d_abs_centered,
                    d_abs2.cast(),
                    d_abs_q8.cast(),
                    outer_bs as c_int,
                    num_blocks as i64,
                );

                let d_abs_rec = upload_slice(&vec![0.0f32; num_blocks]);
                cdequantize_blockwise_fp32_i64(
                    d_code8.cast(),
                    d_abs_q8.cast(),
                    d_abs2.cast(),
                    d_abs_rec,
                    outer_bs as c_int,
                    num_blocks as i64,
                    core::ptr::null_mut(),
                );
                let mut h_abs_rec: Vec<f32> = download_vec(d_abs_rec, num_blocks);
                for x in &mut h_abs_rec {
                    *x += offset;
                }
                let d_abs_final = upload_slice(&h_abs_rec);

                let recon_f32: Vec<f32> = match dtype {
                    AMDA_WHEEL_DTYPE_F16 => {
                        let d_out = upload_slice(&vec![0u16; n]);
                        cdequantize_blockwise_fp16_nf4(
                            core::ptr::null(),
                            d_q4.cast(),
                            d_abs_final.cast(),
                            d_out,
                            blocksize as c_int,
                            n as c_int,
                            core::ptr::null_mut(),
                        );
                        let raw: Vec<u16> = download_vec(d_out, n);
                        let _ = cudaFree(d_out);
                        raw.into_iter().map(f16_bits_to_f32).collect()
                    }
                    AMDA_WHEEL_DTYPE_BF16 => {
                        let d_out = upload_slice(&vec![0u16; n]);
                        cdequantize_blockwise_bf16_nf4(
                            core::ptr::null(),
                            d_q4.cast(),
                            d_abs_final.cast(),
                            d_out,
                            blocksize as c_int,
                            n as c_int,
                            core::ptr::null_mut(),
                        );
                        let raw: Vec<u16> = download_vec(d_out, n);
                        let _ = cudaFree(d_out);
                        raw.into_iter().map(bf16_bits_to_f32).collect()
                    }
                    _ => {
                        let d_out = upload_slice(&vec![0.0f32; n]);
                        cdequantize_blockwise_fp32_nf4(
                            core::ptr::null(),
                            d_q4.cast(),
                            d_abs_final.cast(),
                            d_out,
                            blocksize as c_int,
                            n as c_int,
                            core::ptr::null_mut(),
                        );
                        let raw: Vec<f32> = download_vec(d_out, n);
                        let _ = cudaFree(d_out);
                        raw
                    }
                };

                let cos = cosine_similarity_f64(
                    &src_f32.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                    &recon_f32.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                );
                assert!(
                    cos > 0.990,
                    "NF4 nested double-quant cosine similarity too low for dtype={dtype}, bs={blocksize}: {cos}"
                );

                for p in [
                    d_in,
                    d_abs,
                    d_q4,
                    d_abs_centered,
                    d_abs_q8,
                    d_abs2,
                    d_abs_rec,
                    d_abs_final,
                ] {
                    let _ = cudaFree(p);
                }
            }
        }
        let _ = cudaFree(d_code8);
    }

    #[test]
    fn bnb_train_adamw_8bit_and_paged_adamw_8bit_20_step_convergence_vs_fp64() {
        let _guard = BNB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let qmap1 = create_dynamic_map(true);
        let qmap2 = create_dynamic_map(false);
        let zero_idx1 = qmap1
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(i, _)| i as u8)
            .unwrap_or(128);
        let d_qm1 = upload_slice(&qmap1);
        let d_qm2 = upload_slice(&qmap2);

        let n = 4123usize; // > 4096, non-multiple of 256 to exercise partial final block
        let n_blocks = n.div_ceil(256);
        let (beta1, beta2, eps, lr, wd, gnorm_scale) =
            (0.9f32, 0.999f32, 1e-8f32, 2e-2f32, 0.05f32, 0.75f32);

        let init_p: Vec<f32> = (0..n)
            .map(|i| (((i * 31 + 17) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let target: Vec<f64> = (0..n)
            .map(|i| (((i * 19 + 7) % 89) as f64 - 44.0) * 0.015)
            .collect();

        // Test all 3 parameter/grad dtypes (`BF16`, `FP16`, `FP32`) plus `PagedAdamW8bit` managed states!
        for (dtype, paged) in [
            (AMDA_WHEEL_DTYPE_BF16, true),
            (AMDA_WHEEL_DTYPE_F16, false),
            (AMDA_WHEEL_DTYPE_F32, true),
        ] {
            let mut ref_p: Vec<f64> = match dtype {
                AMDA_WHEEL_DTYPE_BF16 => init_p
                    .iter()
                    .map(|&v| f64::from(bf16_bits_to_f32(f32_to_bf16_bits(v))))
                    .collect(),
                AMDA_WHEEL_DTYPE_F16 => init_p
                    .iter()
                    .map(|&v| f64::from(f16_bits_to_f32(f32_to_f16_bits(v))))
                    .collect(),
                _ => init_p.iter().map(|&v| f64::from(v)).collect(),
            };
            let mut ref_m = vec![0.0f64; n];
            let mut ref_v = vec![0.0f64; n];

            let d_p = match dtype {
                AMDA_WHEEL_DTYPE_BF16 => upload_slice(
                    &init_p
                        .iter()
                        .map(|&v| f32_to_bf16_bits(v))
                        .collect::<Vec<_>>(),
                ),
                AMDA_WHEEL_DTYPE_F16 => upload_slice(
                    &init_p
                        .iter()
                        .map(|&v| f32_to_f16_bits(v))
                        .collect::<Vec<_>>(),
                ),
                _ => upload_slice(&init_p),
            };

            let (d_s1, d_s2, d_am1, d_am2) = if paged {
                let s1 = cget_managed_ptr(n);
                let s2 = cget_managed_ptr(n);
                let am1 = cget_managed_ptr(n_blocks * 4);
                let am2 = cget_managed_ptr(n_blocks * 4);
                assert!(!s1.is_null() && !s2.is_null() && !am1.is_null() && !am2.is_null());
                cfill_uint8(s1.cast(), core::ptr::null_mut(), zero_idx1, n as i64);
                cfill_uint8(s2.cast(), core::ptr::null_mut(), 0, n as i64);
                cfill_fp32(am1.cast(), core::ptr::null_mut(), 0.0, n_blocks as i64);
                cfill_fp32(am2.cast(), core::ptr::null_mut(), 0.0, n_blocks as i64);
                cprefetch(s1, n, 0);
                cprefetch(s2, n, 0);
                assert_eq!(cudaDeviceSynchronize(), CudaErrorT::CudaSuccess);
                // Confirm 1:1 SVM CPU readability of GPU-filled managed state
                assert_eq!(unsafe { *(s1 as *const u8) }, zero_idx1);
                (s1, s2, am1, am2)
            } else {
                (
                    upload_slice(&vec![zero_idx1; n]),
                    upload_slice(&vec![0u8; n]),
                    upload_slice(&vec![0.0f32; n_blocks]),
                    upload_slice(&vec![0.0f32; n_blocks]),
                )
            };

            for step in 1..=20 {
                // Quadratic objective L(p) = 0.5 * sum_i c_i * (p_i - target_i)^2 (with periodic zero grads for skip_zeros)
                let cur_gpu_p: Vec<f32> = match dtype {
                    AMDA_WHEEL_DTYPE_BF16 => download_vec::<u16>(d_p, n)
                        .into_iter()
                        .map(bf16_bits_to_f32)
                        .collect(),
                    AMDA_WHEEL_DTYPE_F16 => download_vec::<u16>(d_p, n)
                        .into_iter()
                        .map(f16_bits_to_f32)
                        .collect(),
                    _ => download_vec::<f32>(d_p, n),
                };

                let mut grad_gpu_f32 = vec![0.0f32; n];
                for i in 0..n {
                    let c_i = 0.5 + ((i % 7) as f64) * 0.25;
                    let is_zero_slot = (i % 64 == 0) && (step % 3 == 0);
                    let g_ref = if is_zero_slot {
                        0.0
                    } else {
                        c_i * (ref_p[i] - target[i])
                    };
                    grad_gpu_f32[i] = if is_zero_slot {
                        0.0
                    } else {
                        (c_i * (f64::from(cur_gpu_p[i]) - target[i])) as f32
                    };

                    // Exact FP64 decoupled AdamW reference step (matching quantized input grad when step==1, continuous FP64 trajectory)
                    let g_scaled = g_ref * f64::from(gnorm_scale);
                    if !is_zero_slot {
                        ref_m[i] =
                            f64::from(beta1) * ref_m[i] + (1.0 - f64::from(beta1)) * g_scaled;
                        ref_v[i] = f64::from(beta2) * ref_v[i]
                            + (1.0 - f64::from(beta2)) * g_scaled * g_scaled;
                        let bc1 = 1.0 - f64::from(beta1).powi(step);
                        let bc2 = 1.0 - f64::from(beta2).powi(step);
                        ref_p[i] *= 1.0 - f64::from(lr) * f64::from(wd);
                        let m_hat = ref_m[i] / bc1;
                        let v_hat = ref_v[i] / bc2;
                        ref_p[i] -= f64::from(lr) * (m_hat / (v_hat.sqrt() + f64::from(eps)));
                    }
                }

                let d_g = match dtype {
                    AMDA_WHEEL_DTYPE_BF16 => upload_slice(
                        &grad_gpu_f32
                            .iter()
                            .map(|&v| f32_to_bf16_bits(v))
                            .collect::<Vec<_>>(),
                    ),
                    AMDA_WHEEL_DTYPE_F16 => upload_slice(
                        &grad_gpu_f32
                            .iter()
                            .map(|&v| f32_to_f16_bits(v))
                            .collect::<Vec<_>>(),
                    ),
                    _ => upload_slice(&grad_gpu_f32),
                };

                match dtype {
                    AMDA_WHEEL_DTYPE_BF16 => cadam_8bit_blockwise_grad_bf16(
                        d_p,
                        d_g,
                        d_s1.cast(),
                        d_s2.cast(),
                        beta1,
                        beta2,
                        0.0,
                        0.0,
                        eps,
                        step,
                        lr,
                        d_qm1.cast(),
                        d_qm2.cast(),
                        d_am1.cast(),
                        d_am2.cast(),
                        wd,
                        gnorm_scale,
                        true,
                        n as c_int,
                    ),
                    AMDA_WHEEL_DTYPE_F16 => cadam_8bit_blockwise_grad_fp16(
                        d_p,
                        d_g,
                        d_s1.cast(),
                        d_s2.cast(),
                        beta1,
                        beta2,
                        0.0,
                        0.0,
                        eps,
                        step,
                        lr,
                        d_qm1.cast(),
                        d_qm2.cast(),
                        d_am1.cast(),
                        d_am2.cast(),
                        wd,
                        gnorm_scale,
                        true,
                        n as c_int,
                    ),
                    _ => cadam_8bit_blockwise_grad_fp32(
                        d_p,
                        d_g,
                        d_s1.cast(),
                        d_s2.cast(),
                        beta1,
                        beta2,
                        0.0,
                        0.0,
                        eps,
                        step,
                        lr,
                        d_qm1.cast(),
                        d_qm2.cast(),
                        d_am1.cast(),
                        d_am2.cast(),
                        wd,
                        gnorm_scale,
                        true,
                        n as c_int,
                    ),
                }
                let _ = cudaFree(d_g);
            }

            if paged {
                cprefetch(d_s1, n, -1); // prefetch back to CPU host (-1)
            }
            assert_eq!(cudaDeviceSynchronize(), CudaErrorT::CudaSuccess);

            let final_gpu: Vec<f64> = match dtype {
                AMDA_WHEEL_DTYPE_BF16 => download_vec::<u16>(d_p, n)
                    .into_iter()
                    .map(|b| f64::from(bf16_bits_to_f32(b)))
                    .collect(),
                AMDA_WHEEL_DTYPE_F16 => download_vec::<u16>(d_p, n)
                    .into_iter()
                    .map(|b| f64::from(f16_bits_to_f32(b)))
                    .collect(),
                _ => download_vec::<f32>(d_p, n)
                    .into_iter()
                    .map(f64::from)
                    .collect(),
            };
            let cos = cosine_similarity_f64(&final_gpu, &ref_p);
            assert!(
                cos > 0.999,
                "20-step AdamW8bit (dtype={dtype}, paged={paged}) cosine_similarity={cos} <= 0.999"
            );

            for ptr in [d_p, d_s1, d_s2, d_am1, d_am2] {
                let _ = cudaFree(ptr);
            }
        }

        let _ = cudaFree(d_qm1);
        let _ = cudaFree(d_qm2);
    }

    #[test]
    fn bnb_train_adam32bit_sub_4096_param_step_parity() {
        let _guard = BNB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let n = 1536usize; // < 4096 (`min_8bit_size`) RMSNorm / LayerNorm / bias vector
        let (beta1, beta2, eps, lr, wd, gnorm_scale) =
            (0.9f32, 0.995f32, 1e-8f32, 1.5e-2f32, 0.01f32, 1.0f32);

        let init_bf16: Vec<u16> = (0..n)
            .map(|i| f32_to_bf16_bits(1.0 + (((i * 13) % 41) as f32 - 20.0) * 0.02))
            .collect();
        let mut ref_p: Vec<f64> = init_bf16
            .iter()
            .map(|&b| f64::from(bf16_bits_to_f32(b)))
            .collect();
        let mut ref_m = vec![0.0f64; n];
        let mut ref_v = vec![0.0f64; n];

        let d_p = upload_slice(&init_bf16);
        let d_s1 = upload_slice(&vec![0.0f32; n]);
        let d_s2 = upload_slice(&vec![0.0f32; n]);

        for step in 1..=20 {
            let grad_bf16: Vec<u16> = (0..n)
                .map(|i| {
                    let g = (((i * 29 + step as usize * 7) % 53) as f32 - 26.0) * 0.01;
                    f32_to_bf16_bits(g)
                })
                .collect();
            for i in 0..n {
                let g = f64::from(bf16_bits_to_f32(grad_bf16[i])) * f64::from(gnorm_scale);
                ref_m[i] = f64::from(beta1) * ref_m[i] + (1.0 - f64::from(beta1)) * g;
                ref_v[i] = f64::from(beta2) * ref_v[i] + (1.0 - f64::from(beta2)) * g * g;
                let bc1 = 1.0 - f64::from(beta1).powi(step);
                let bc2 = 1.0 - f64::from(beta2).powi(step);
                ref_p[i] *= 1.0 - f64::from(lr) * f64::from(wd);
                ref_p[i] -=
                    f64::from(lr) * ((ref_m[i] / bc1) / ((ref_v[i] / bc2).sqrt() + f64::from(eps)));
                // Match BF16 parameter storage rounding after each step
                ref_p[i] = f64::from(bf16_bits_to_f32(f32_to_bf16_bits(ref_p[i] as f32)));
            }

            let d_g = upload_slice(&grad_bf16);
            // Note: in `cadam32bit_grad_*`, `g` is arg 0 and `p` is arg 1!
            cadam32bit_grad_bf16(
                d_g,
                d_p,
                d_s1.cast(),
                d_s2.cast(),
                core::ptr::null_mut(),
                0.0,
                0.0,
                beta1,
                beta2,
                0.0,
                0.0,
                eps,
                wd,
                step,
                lr,
                gnorm_scale,
                false,
                n as c_int,
            );
            let _ = cudaFree(d_g);
        }

        let got_p: Vec<f64> = download_vec::<u16>(d_p, n)
            .into_iter()
            .map(|b| f64::from(bf16_bits_to_f32(b)))
            .collect();
        let cos = cosine_similarity_f64(&got_p, &ref_p);
        assert!(cos > 0.99999, "cadam32bit_grad_bf16 cosine={cos}");
        for i in 0..n {
            assert!(
                (got_p[i] - ref_p[i]).abs() < 2e-2,
                "cadam32bit_grad_bf16[{i}]: got {} vs {}",
                got_p[i],
                ref_p[i]
            );
        }

        for ptr in [d_p, d_s1, d_s2] {
            let _ = cudaFree(ptr);
        }
    }

    #[test]
    fn bnb_train_gemm_4bit_flat_nested_and_inference_naive_match_cpu_reference() {
        let _guard = BNB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let dyn_code = create_dynamic_map(true);
        let d_code8 = upload_slice(&dyn_code);
        let d_nf4_lut = upload_slice(&NF4_LUT);

        // Test both M=5 (direct zero-workspace fused tiled PTX kernel) and M=35 (Matrix-Core `cublasGemmEx` path)
        let n = 37usize;
        let k = 128usize;
        let blocksize = 64usize;
        let num_blocks = (n * k) / blocksize; // 74 blocks
        let num_outer = num_blocks.div_ceil(256); // 1 outer block

        let w_src_bf16: Vec<u16> = (0..n * k)
            .map(|i| f32_to_bf16_bits((((i * 43 + 11) % 97) as f32 - 48.0) * 0.03))
            .collect();
        let bias_bf16: Vec<u16> = (0..n)
            .map(|c| f32_to_bf16_bits((c as f32 - 18.0) * 0.05))
            .collect();

        let d_w_src = upload_slice(&w_src_bf16);
        let d_w_q4 = upload_slice(&vec![0u8; (n * k) / 2]);
        let d_abs_flat = upload_slice(&vec![0.0f32; num_blocks]);
        cquantize_blockwise_bf16_nf4(
            core::ptr::null(),
            d_w_src,
            d_abs_flat.cast(),
            d_w_q4.cast(),
            blocksize as c_int,
            (n * k) as i64,
        );

        // Ground-truth dequantized weights for flat NF4
        let d_w_deq_flat = upload_slice(&vec![0u16; n * k]);
        cdequantize_blockwise_bf16_nf4(
            core::ptr::null(),
            d_w_q4.cast(),
            d_abs_flat.cast(),
            d_w_deq_flat,
            blocksize as c_int,
            (n * k) as c_int,
            core::ptr::null_mut(),
        );
        let w_flat_ref: Vec<f32> = download_vec::<u16>(d_w_deq_flat, n * k)
            .into_iter()
            .map(bf16_bits_to_f32)
            .collect();

        // Build `nested=True` double-quantized `absmax_8bit + absmax_code + absmax_offset`
        let mut h_abs: Vec<f32> = download_vec(d_abs_flat, num_blocks);
        let offset_val =
            h_abs.iter().map(|&v| f64::from(v)).sum::<f64>() as f32 / (num_blocks as f32);
        for v in &mut h_abs {
            *v -= offset_val;
        }
        let d_abs_centered = upload_slice(&h_abs);
        let d_abs_8bit = upload_slice(&vec![0u8; num_blocks]);
        let d_abs_outer = upload_slice(&vec![0.0f32; num_outer]);
        let d_offset_gpu = upload_slice(&[offset_val]);
        cquantize_blockwise_fp32(
            d_code8.cast(),
            d_abs_centered,
            d_abs_outer.cast(),
            d_abs_8bit.cast(),
            256,
            num_blocks as i64,
        );

        // Ground-truth dequantized weights for nested double-quant NF4
        let h_abs_8bit: Vec<u8> = download_vec(d_abs_8bit, num_blocks);
        let h_abs_outer: Vec<f32> = download_vec(d_abs_outer, num_outer);
        let h_w_q4: Vec<u8> = download_vec(d_w_q4, (n * k) / 2);
        let mut w_nested_ref = vec![0.0f32; n * k];
        for idx in 0..n * k {
            let byte = h_w_q4[idx >> 1];
            let nib = if (idx & 1) == 0 {
                (byte >> 4) & 0xF
            } else {
                byte & 0xF
            } as usize;
            let blk = idx / blocksize;
            let sc = dyn_code[h_abs_8bit[blk] as usize] * h_abs_outer[blk / 256] + offset_val;
            w_nested_ref[idx] = NF4_LUT[nib] * sc;
        }

        let d_bias = upload_slice(&bias_bf16);

        for m in [1usize, 5, 35] {
            let a_bf16: Vec<u16> = (0..m * k)
                .map(|i| f32_to_bf16_bits((((i * 17 + 5) % 61) as f32 - 30.0) * 0.04))
                .collect();
            let d_a = upload_slice(&a_bf16);
            let d_out_flat = upload_slice(&vec![0u16; m * n]);
            let d_out_nested = upload_slice(&vec![0u16; m * n]);

            // 1. Flat `cgemm_4bit_bf16` (`quant_type = 2 => NF4`)
            cgemm_4bit_bf16(
                d_a,
                d_w_q4.cast(),
                d_abs_flat.cast(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                d_out_flat,
                d_bias,
                m as c_int,
                n as c_int,
                k as c_int,
                blocksize as c_int,
                2,
                core::ptr::null_mut(),
            );
            let got_flat: Vec<f32> = download_vec::<u16>(d_out_flat, m * n)
                .into_iter()
                .map(bf16_bits_to_f32)
                .collect();

            // 2. Nested double-quant `cgemm_4bit_bf16` (testing GPU 0-D tensor `d_offset_gpu` for m!=5 and host `&offset_val` for m==5!)
            let offset_ptr: *const c_float = if m == 5 {
                &offset_val as *const f32
            } else {
                d_offset_gpu.cast()
            };
            cgemm_4bit_bf16(
                d_a,
                d_w_q4.cast(),
                d_abs_outer.cast(),
                d_abs_8bit.cast(),
                d_code8.cast(),
                offset_ptr,
                d_out_nested,
                d_bias,
                m as c_int,
                n as c_int,
                k as c_int,
                blocksize as c_int,
                2,
                core::ptr::null_mut(),
            );
            let got_nested: Vec<f32> = download_vec::<u16>(d_out_nested, m * n)
                .into_iter()
                .map(bf16_bits_to_f32)
                .collect();

            for r in 0..m {
                for c in 0..n {
                    let b_val = bf16_bits_to_f32(bias_bf16[c]);
                    let mut want_flat = b_val;
                    let mut want_nested = b_val;
                    for p in 0..k {
                        let a_val = bf16_bits_to_f32(a_bf16[r * k + p]);
                        want_flat += a_val * w_flat_ref[c * k + p];
                        want_nested += a_val * w_nested_ref[c * k + p];
                    }
                    let tol_f = want_flat.abs() * 0.02 + 5e-2;
                    assert!(
                        (got_flat[r * n + c] - want_flat).abs() <= tol_f,
                        "cgemm_4bit_bf16 flat (m={m})[{r},{c}]: got {} vs {want_flat}",
                        got_flat[r * n + c]
                    );
                    let tol_n = want_nested.abs() * 0.02 + 5e-2;
                    assert!(
                        (got_nested[r * n + c] - want_nested).abs() <= tol_n,
                        "cgemm_4bit_bf16 nested (m={m})[{r},{c}]: got {} vs {want_nested}",
                        got_nested[r * n + c]
                    );
                }
            }

            // 3. When m == 1, also test `cgemm_4bit_inference_naive_bf16` (upstream gemv_4bit convention:
            //    `m_arg = out_features = n`, `n_arg = batch = 1`, `k_arg = k`, `lda = n`, `ldb = k / 2`, `ldc = n`)
            if m == 1 {
                let d_out_naive = upload_slice(&vec![0u16; n]);
                cgemm_4bit_inference_naive_bf16(
                    n as c_int,
                    1,
                    k as c_int,
                    d_a,
                    d_w_q4.cast(),
                    d_abs_flat.cast(),
                    d_nf4_lut.cast(),
                    d_out_naive,
                    n as c_int,
                    (k / 2) as c_int,
                    n as c_int,
                    blocksize as c_int,
                    core::ptr::null_mut(),
                );
                let got_naive: Vec<f32> = download_vec::<u16>(d_out_naive, n)
                    .into_iter()
                    .map(bf16_bits_to_f32)
                    .collect();
                for c in 0..n {
                    let mut want = 0.0f32;
                    for p in 0..k {
                        want += bf16_bits_to_f32(a_bf16[p]) * w_flat_ref[c * k + p];
                    }
                    let tol = want.abs() * 0.02 + 5e-2;
                    assert!(
                        (got_naive[c] - want).abs() <= tol,
                        "cgemm_4bit_inference_naive_bf16[{c}]: got {} vs {want}",
                        got_naive[c]
                    );
                }
                let _ = cudaFree(d_out_naive);
            }

            let _ = cudaFree(d_a);
            let _ = cudaFree(d_out_flat);
            let _ = cudaFree(d_out_nested);
        }

        // Also verify FP4 (`quant_type == 1`) + FP32 / FP16 `cgemm_4bit_{fp32,fp16}` without bias
        {
            let w_fp4_src: Vec<f32> = (0..n * k)
                .map(|i| (((i * 23 + 3) % 71) as f32 - 35.0) * 0.04)
                .collect();
            let a_fp32: Vec<f32> = (0..3 * k)
                .map(|i| (((i * 19 + 9) % 47) as f32 - 23.0) * 0.05)
                .collect();
            let a_fp16: Vec<u16> = a_fp32.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let d_wf = upload_slice(&w_fp4_src);
            let d_wq_fp4 = upload_slice(&vec![0u8; (n * k) / 2]);
            let d_abs_fp4 = upload_slice(&vec![0.0f32; num_blocks]);
            cquantize_blockwise_fp32_fp4(
                core::ptr::null(),
                d_wf,
                d_abs_fp4.cast(),
                d_wq_fp4.cast(),
                blocksize as c_int,
                (n * k) as i64,
            );
            let d_wdeq_fp4 = upload_slice(&vec![0.0f32; n * k]);
            cdequantize_blockwise_fp32_fp4_i64(
                core::ptr::null(),
                d_wq_fp4.cast(),
                d_abs_fp4.cast(),
                d_wdeq_fp4,
                blocksize as c_int,
                (n * k) as i64,
                core::ptr::null_mut(),
            );
            let w_fp4_ref: Vec<f32> = download_vec(d_wdeq_fp4, n * k);

            let d_af32 = upload_slice(&a_fp32);
            let d_af16 = upload_slice(&a_fp16);
            let d_of32 = upload_slice(&vec![0.0f32; 3 * n]);
            let d_of16 = upload_slice(&vec![0u16; 3 * n]);
            cgemm_4bit_fp32(
                d_af32,
                d_wq_fp4.cast(),
                d_abs_fp4.cast(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                d_of32,
                core::ptr::null(),
                3,
                n as c_int,
                k as c_int,
                blocksize as c_int,
                1, // FP4
                core::ptr::null_mut(),
            );
            cgemm_4bit_fp16(
                d_af16,
                d_wq_fp4.cast(),
                d_abs_fp4.cast(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                d_of16,
                core::ptr::null(),
                3,
                n as c_int,
                k as c_int,
                blocksize as c_int,
                1, // FP4
                core::ptr::null_mut(),
            );
            let got_f32: Vec<f32> = download_vec(d_of32, 3 * n);
            let got_f16: Vec<f32> = download_vec::<u16>(d_of16, 3 * n)
                .into_iter()
                .map(f16_bits_to_f32)
                .collect();
            for r in 0..3 {
                for c in 0..n {
                    let mut want32 = 0.0f32;
                    let mut want16 = 0.0f32;
                    for p in 0..k {
                        want32 += a_fp32[r * k + p] * w_fp4_ref[c * k + p];
                        want16 += f16_bits_to_f32(a_fp16[r * k + p]) * w_fp4_ref[c * k + p];
                    }
                    assert!((got_f32[r * n + c] - want32).abs() < 1e-4);
                    assert!((got_f16[r * n + c] - want16).abs() < want16.abs() * 0.01 + 2e-2);
                }
            }
            for ptr in [
                d_wf, d_wq_fp4, d_abs_fp4, d_wdeq_fp4, d_af32, d_af16, d_of32, d_of16,
            ] {
                let _ = cudaFree(ptr);
            }
        }

        for p in [
            d_code8,
            d_nf4_lut,
            d_w_src,
            d_w_q4,
            d_abs_flat,
            d_w_deq_flat,
            d_abs_centered,
            d_abs_8bit,
            d_abs_outer,
            d_offset_gpu,
            d_bias,
        ] {
            let _ = cudaFree(p);
        }
    }
}
