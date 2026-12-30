//! ATen Level-1/2/3 BLAS, FP8 rowwise post-scaling, `cublasLt` v13 extensions,
//! and complete audited link-safe `libcublas.so.{12,13}` / `libcublasLt.so.{12,13}` exports.

use crate::kernels::EXTRA_BLAS_KERNELS_PTX;
use crate::{
    blas_try, classify_batched_pointer_arrays, resolve_cuda_api, resolve_extended_cuda_api,
    BatchedPtrArrayLocation, CUcontext, CUdeviceptr, CUfunction, CUmodule, CUstream,
    CudaDataTypeT, CudaDispatchTable, CudaStreamT, CublasComputeTypeT, CublasGemmAlgoT,
    CublasHandleT, CublasLtMatmulAlgoT, CublasLtMatmulDescT, CublasLtMatrixLayoutT,
    CublasOperationT, CublasStatusT, ScalarContext, CUDA_SUCCESS,
};
use core::ffi::{c_double, c_float, c_int, c_longlong, c_uint, c_void};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const MAX_GRID_Z: c_int = 65_535;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub struct CuComplex {
    pub x: c_float,
    pub y: c_float,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub struct CuDoubleComplex {
    pub x: c_double,
    pub y: c_double,
}

#[inline]
fn i64_to_c_int(v: i64) -> Result<c_int, CublasStatusT> {
    c_int::try_from(v).map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)
}

#[inline]
fn valid_complex_op(op: CublasOperationT) -> bool {
    matches!(
        op,
        CublasOperationT::CUBLAS_OP_N
            | CublasOperationT::CUBLAS_OP_T
            | CublasOperationT::CUBLAS_OP_C
    )
}

#[inline]
fn valid_int8_op(op: CublasOperationT) -> bool {
    matches!(
        op,
        CublasOperationT::CUBLAS_OP_N | CublasOperationT::CUBLAS_OP_T
    )
}

/// Group-B extended BLAS PTX module:
/// - `amda_gemm_c32`: FP32 complex (`CuComplex`) strided-batched & GPU-indirect batched GEMM.
/// - `amda_gemm_f64_batched_indirect`: FP64 GPU-indirect pointer-array batched GEMM (`curlcurl`).
/// - `amda_gemm_z64_batched_indirect`: FP64 complex GPU-indirect pointer-array batched GEMM.
/// - `amda_gemm_i8_dp4a`: 32x32x32 shared-memory tiled `dp4a.s32.s32` INT8xINT8 -> INT32/FP32
///   strided-batched & GPU-indirect batched GEMM (`blas-zgemm` Ozaki-II 2M/4M).
const ATEN_GROUP_B_KERNELS_PTX: &str = concat!(
    r#"
    .version 7.8
    .target sm_80
    .address_size 64

    .visible .entry amda_gemm_c32(
        .param .u64 A_ptr,
        .param .u64 B_ptr,
        .param .u64 C_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha_r,
        .param .f32 alpha_i,
        .param .f32 beta_r,
        .param .f32 beta_i,
        .param .u32 indirect
    )
    {
        .reg .pred %p<10>;
        .reg .f32 %f<18>;
        .reg .b32 %r<24>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha_r];
        ld.param.f32 %f2, [alpha_i];
        ld.param.f32 %f3, [beta_r];
        ld.param.f32 %f4, [beta_i];
        ld.param.u32 %r22, [indirect];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_C_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_C_EXIT;

        cvt.u64.u32 %rd15, %r16;
        setp.ne.u32 %p9, %r22, 0;
        @%p9 bra $L_C_IND;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;
        mul.lo.u64 %rd16, %rd15, %rd12;
        shl.b64 %rd16, %rd16, 3;
        add.u64 %rd4, %rd4, %rd16;
        mul.lo.u64 %rd17, %rd15, %rd13;
        shl.b64 %rd17, %rd17, 3;
        add.u64 %rd5, %rd5, %rd17;
        mul.lo.u64 %rd18, %rd15, %rd14;
        shl.b64 %rd18, %rd18, 3;
        add.u64 %rd6, %rd6, %rd18;
        bra $L_C_PTRS_OK;

    $L_C_IND:
        shl.b64 %rd16, %rd15, 3;
        cvta.to.global.u64 %rd17, %rd3;
        add.u64 %rd17, %rd17, %rd16;
        ld.global.u64 %rd18, [%rd17];
        cvta.to.global.u64 %rd6, %rd18;
        mov.u64 %rd4, 0;
        mov.u64 %rd5, 0;
        setp.eq.u32 %p6, %r3, 0;
        @%p6 bra $L_C_PTRS_OK;
        cvta.to.global.u64 %rd17, %rd1;
        add.u64 %rd17, %rd17, %rd16;
        ld.global.u64 %rd18, [%rd17];
        cvta.to.global.u64 %rd4, %rd18;
        cvta.to.global.u64 %rd17, %rd2;
        add.u64 %rd17, %rd17, %rd16;
        ld.global.u64 %rd18, [%rd17];
        cvta.to.global.u64 %rd5, %rd18;

    $L_C_PTRS_OK:
        cvt.u64.u32 %rd19, %r14;
        cvt.u64.u32 %rd20, %r15;
        mul.wide.u32 %rd21, %r14, %r4;
        mul.wide.u32 %rd22, %r15, %r5;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        setp.eq.u32 %p4, %r10, 2;
        setp.eq.u32 %p5, %r11, 2;

        mov.f32 %f5, 0f00000000;
        mov.f32 %f6, 0f00000000;
        mov.u32 %r20, 0;

    $L_C_LOOP:
        setp.ge.u32 %p6, %r20, %r3;
        @%p6 bra $L_C_AFTER;

        cvt.u64.u32 %rd23, %r20;
        mul.wide.u32 %rd24, %r20, %r4;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd25, %rd21, %rd23;
        selp.u64 %rd26, %rd25, %rd24, %p2;
        shl.b64 %rd7, %rd26, 3;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f32 %f7, [%rd8];
        ld.global.f32 %f8, [%rd8+4];
        @%p4 neg.f32 %f8, %f8;

        add.u64 %rd24, %rd22, %rd23;
        mul.wide.u32 %rd25, %r20, %r5;
        add.u64 %rd25, %rd25, %rd20;
        selp.u64 %rd27, %rd25, %rd24, %p3;
        shl.b64 %rd9, %rd27, 3;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f32 %f9, [%rd10];
        ld.global.f32 %f10, [%rd10+4];
        @%p5 neg.f32 %f10, %f10;

        fma.rn.f32 %f5, %f7, %f9, %f5;
        neg.f32 %f11, %f8;
        fma.rn.f32 %f5, %f11, %f10, %f5;
        fma.rn.f32 %f6, %f7, %f10, %f6;
        fma.rn.f32 %f6, %f8, %f9, %f6;

        add.u32 %r20, %r20, 1;
        bra $L_C_LOOP;

    $L_C_AFTER:
        mul.f32 %f12, %f1, %f5;
        neg.f32 %f11, %f2;
        fma.rn.f32 %f12, %f11, %f6, %f12;
        mul.f32 %f13, %f1, %f6;
        fma.rn.f32 %f13, %f2, %f5, %f13;

        mul.wide.u32 %rd24, %r15, %r6;
        add.u64 %rd24, %rd24, %rd19;
        shl.b64 %rd7, %rd24, 3;
        add.u64 %rd11, %rd6, %rd7;

        setp.eq.f32 %p7, %f3, 0f00000000;
        setp.eq.f32 %p8, %f4, 0f00000000;
        and.pred %p7, %p7, %p8;
        @%p7 bra $L_C_STORE;
        ld.global.f32 %f14, [%rd11];
        ld.global.f32 %f15, [%rd11+4];
        fma.rn.f32 %f12, %f3, %f14, %f12;
        neg.f32 %f11, %f4;
        fma.rn.f32 %f12, %f11, %f15, %f12;
        fma.rn.f32 %f13, %f3, %f15, %f13;
        fma.rn.f32 %f13, %f4, %f14, %f13;

    $L_C_STORE:
        st.global.f32 [%rd11], %f12;
        st.global.f32 [%rd11+4], %f13;

    $L_C_EXIT:
        ret;
    }

    .visible .entry amda_gemm_f64_batched_indirect(
        .param .u64 A_array,
        .param .u64 B_array,
        .param .u64 C_array,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f64 alpha,
        .param .f64 beta
    )
    {
        .reg .pred %p<6>;
        .reg .f64 %fd<8>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_array];
        ld.param.u64 %rd2, [B_array];
        ld.param.u64 %rd3, [C_array];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f64 %fd1, [alpha];
        ld.param.f64 %fd2, [beta];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_DI_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_DI_EXIT;

        cvt.u64.u32 %rd18, %r14;
        cvt.u64.u32 %rd19, %r15;
        mul.wide.u32 %rd12, %r16, 8;

        cvta.to.global.u64 %rd13, %rd3;
        add.u64 %rd13, %rd13, %rd12;
        ld.global.u64 %rd14, [%rd13];
        cvta.to.global.u64 %rd6, %rd14;

        mov.f64 %fd3, 0d0000000000000000;
        setp.eq.u32 %p4, %r3, 0;
        @%p4 bra $L_DI_AFTER;

        cvta.to.global.u64 %rd15, %rd1;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd16, [%rd15];
        cvta.to.global.u64 %rd4, %rd16;

        cvta.to.global.u64 %rd15, %rd2;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd17, [%rd15];
        cvta.to.global.u64 %rd5, %rd17;

        mul.wide.u32 %rd20, %r14, %r4;
        mul.wide.u32 %rd21, %r15, %r5;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        mov.u32 %r20, 0;

    $L_DI_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_DI_AFTER;

        cvt.u64.u32 %rd22, %r20;
        mul.wide.u32 %rd23, %r20, %r4;
        add.u64 %rd23, %rd23, %rd18;
        add.u64 %rd24, %rd20, %rd22;
        selp.u64 %rd25, %rd24, %rd23, %p2;
        shl.b64 %rd7, %rd25, 3;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f64 %fd4, [%rd8];

        add.u64 %rd23, %rd21, %rd22;
        mul.wide.u32 %rd24, %r20, %r5;
        add.u64 %rd24, %rd24, %rd19;
        selp.u64 %rd25, %rd24, %rd23, %p3;
        shl.b64 %rd9, %rd25, 3;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f64 %fd5, [%rd10];

        fma.rn.f64 %fd3, %fd4, %fd5, %fd3;
        add.u32 %r20, %r20, 1;
        bra $L_DI_LOOP;

    $L_DI_AFTER:
        mul.f64 %fd6, %fd3, %fd1;
        mul.wide.u32 %rd23, %r15, %r6;
        add.u64 %rd23, %rd23, %rd18;
        shl.b64 %rd7, %rd23, 3;
        add.u64 %rd11, %rd6, %rd7;

        setp.eq.f64 %p5, %fd2, 0d0000000000000000;
        @%p5 bra $L_DI_STORE;
        ld.global.f64 %fd7, [%rd11];
        fma.rn.f64 %fd6, %fd2, %fd7, %fd6;

    $L_DI_STORE:
        st.global.f64 [%rd11], %fd6;

    $L_DI_EXIT:
        ret;
    }

    .visible .entry amda_gemm_z64_batched_indirect(
        .param .u64 A_array,
        .param .u64 B_array,
        .param .u64 C_array,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f64 alpha_r,
        .param .f64 alpha_i,
        .param .f64 beta_r,
        .param .f64 beta_i
    )
    {
        .reg .pred %p<9>;
        .reg .f64 %fd<18>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_array];
        ld.param.u64 %rd2, [B_array];
        ld.param.u64 %rd3, [C_array];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f64 %fd1, [alpha_r];
        ld.param.f64 %fd2, [alpha_i];
        ld.param.f64 %fd3, [beta_r];
        ld.param.f64 %fd4, [beta_i];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_ZI_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_ZI_EXIT;

        cvt.u64.u32 %rd18, %r14;
        cvt.u64.u32 %rd19, %r15;
        mul.wide.u32 %rd12, %r16, 8;

        cvta.to.global.u64 %rd13, %rd3;
        add.u64 %rd13, %rd13, %rd12;
        ld.global.u64 %rd14, [%rd13];
        cvta.to.global.u64 %rd6, %rd14;

        mov.f64 %fd5, 0d0000000000000000;
        mov.f64 %fd6, 0d0000000000000000;
        setp.eq.u32 %p6, %r3, 0;
        @%p6 bra $L_ZI_AFTER;

        cvta.to.global.u64 %rd15, %rd1;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd16, [%rd15];
        cvta.to.global.u64 %rd4, %rd16;

        cvta.to.global.u64 %rd15, %rd2;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd17, [%rd15];
        cvta.to.global.u64 %rd5, %rd17;

        mul.wide.u32 %rd20, %r14, %r4;
        mul.wide.u32 %rd21, %r15, %r5;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        setp.eq.u32 %p4, %r10, 2;
        setp.eq.u32 %p5, %r11, 2;
        mov.u32 %r20, 0;

    $L_ZI_LOOP:
        setp.ge.u32 %p6, %r20, %r3;
        @%p6 bra $L_ZI_AFTER;

        cvt.u64.u32 %rd22, %r20;
        mul.wide.u32 %rd23, %r20, %r4;
        add.u64 %rd23, %rd23, %rd18;
        add.u64 %rd24, %rd20, %rd22;
        selp.u64 %rd25, %rd24, %rd23, %p2;
        shl.b64 %rd7, %rd25, 4;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f64 %fd7, [%rd8];
        ld.global.f64 %fd8, [%rd8+8];
        @%p4 neg.f64 %fd8, %fd8;

        add.u64 %rd23, %rd21, %rd22;
        mul.wide.u32 %rd24, %r20, %r5;
        add.u64 %rd24, %rd24, %rd19;
        selp.u64 %rd25, %rd24, %rd23, %p3;
        shl.b64 %rd9, %rd25, 4;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f64 %fd9, [%rd10];
        ld.global.f64 %fd10, [%rd10+8];
        @%p5 neg.f64 %fd10, %fd10;

        fma.rn.f64 %fd5, %fd7, %fd9, %fd5;
        neg.f64 %fd11, %fd8;
        fma.rn.f64 %fd5, %fd11, %fd10, %fd5;
        fma.rn.f64 %fd6, %fd7, %fd10, %fd6;
        fma.rn.f64 %fd6, %fd8, %fd9, %fd6;

        add.u32 %r20, %r20, 1;
        bra $L_ZI_LOOP;

    $L_ZI_AFTER:
        mul.f64 %fd12, %fd1, %fd5;
        neg.f64 %fd11, %fd2;
        fma.rn.f64 %fd12, %fd11, %fd6, %fd12;
        mul.f64 %fd13, %fd1, %fd6;
        fma.rn.f64 %fd13, %fd2, %fd5, %fd13;

        mul.wide.u32 %rd23, %r15, %r6;
        add.u64 %rd23, %rd23, %rd18;
        shl.b64 %rd7, %rd23, 4;
        add.u64 %rd11, %rd6, %rd7;

        setp.eq.f64 %p7, %fd3, 0d0000000000000000;
        setp.eq.f64 %p8, %fd4, 0d0000000000000000;
        and.pred %p7, %p7, %p8;
        @%p7 bra $L_ZI_STORE;
        ld.global.f64 %fd14, [%rd11];
        ld.global.f64 %fd15, [%rd11+8];
        fma.rn.f64 %fd12, %fd3, %fd14, %fd12;
        neg.f64 %fd11, %fd4;
        fma.rn.f64 %fd12, %fd11, %fd15, %fd12;
        fma.rn.f64 %fd13, %fd3, %fd15, %fd13;
        fma.rn.f64 %fd13, %fd4, %fd14, %fd13;

    $L_ZI_STORE:
        st.global.f64 [%rd11], %fd12;
        st.global.f64 [%rd11+8], %fd13;

    $L_ZI_EXIT:
        ret;
    }

    .visible .entry amda_gemm_i8_dp4a(
        .param .u64 A_ptr,
        .param .u64 B_ptr,
        .param .u64 C_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .s32 alpha_i32,
        .param .s32 beta_i32,
        .param .f32 alpha_f32,
        .param .f32 beta_f32,
        .param .u32 out_is_f32,
        .param .u32 indirect
    )
    {
        .shared .align 4 .b8 amda_i8_As[1152];
        .shared .align 4 .b8 amda_i8_Bs[1152];
        .reg .pred %p<12>;
        .reg .s32 %s<10>;
        .reg .f32 %f<8>;
        .reg .b32 %r<48>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.s32 %s0, [alpha_i32];
        ld.param.s32 %s1, [beta_i32];
        ld.param.f32 %f1, [alpha_f32];
        ld.param.f32 %f2, [beta_f32];
        ld.param.u32 %r22, [out_is_f32];
        ld.param.u32 %r23, [indirect];

        cvt.u64.u32 %rd8, %r4;
        cvt.u64.u32 %rd9, %r5;

        mov.u32 %r14, %ctaid.z;
        cvt.u64.u32 %rd7, %r14;
        setp.ne.u32 %p1, %r23, 0;
        @%p1 bra $L_I8_IND;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;
        mul.lo.u64 %rd15, %rd7, %rd12;
        add.u64 %rd4, %rd4, %rd15;
        mul.lo.u64 %rd16, %rd7, %rd13;
        add.u64 %rd5, %rd5, %rd16;
        mul.lo.u64 %rd17, %rd7, %rd14;
        shl.b64 %rd17, %rd17, 2;
        add.u64 %rd6, %rd6, %rd17;
        bra $L_I8_PTRS_OK;

    $L_I8_IND:
        shl.b64 %rd15, %rd7, 3;
        cvta.to.global.u64 %rd16, %rd3;
        add.u64 %rd16, %rd16, %rd15;
        ld.global.u64 %rd17, [%rd16];
        cvta.to.global.u64 %rd6, %rd17;
        mov.u64 %rd4, 0;
        mov.u64 %rd5, 0;
        setp.eq.u32 %p1, %r3, 0;
        @%p1 bra $L_I8_PTRS_OK;
        cvta.to.global.u64 %rd16, %rd1;
        add.u64 %rd16, %rd16, %rd15;
        ld.global.u64 %rd17, [%rd16];
        cvta.to.global.u64 %rd4, %rd17;
        cvta.to.global.u64 %rd16, %rd2;
        add.u64 %rd16, %rd16, %rd15;
        ld.global.u64 %rd17, [%rd16];
        cvta.to.global.u64 %rd5, %rd17;

    $L_I8_PTRS_OK:
        mov.u32 %r12, %ctaid.x;
        shl.b32 %r12, %r12, 5;
        mov.u32 %r13, %ctaid.y;
        shl.b32 %r13, %r13, 5;
        mov.u32 %r15, %tid.x;
        and.b32 %r16, %r15, 15;
        shr.u32 %r17, %r15, 4;

        and.b32 %r7, %r15, 7;
        shr.u32 %r8, %r15, 3;
        shl.b32 %r9, %r7, 2;

        mov.u32 %r18, amda_i8_As;
        mov.u32 %r19, amda_i8_Bs;
        mad.lo.u32 %r24, %r8, 9, %r7;
        shl.b32 %r24, %r24, 2;
        add.u32 %r25, %r24, %r19;
        add.u32 %r24, %r24, %r18;

        mad.lo.u32 %r32, %r16, 36, %r18;
        mad.lo.u32 %r33, %r17, 36, %r19;

        add.u32 %r26, %r12, %r8;
        add.u32 %r27, %r13, %r8;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        setp.lt.u32 %p4, %r26, %r1;
        setp.lt.u32 %p5, %r27, %r2;
        setp.ne.u32 %p8, %r22, 0;
        setp.eq.s32 %p9, %s1, 0;
        setp.eq.f32 %p10, %f2, 0f00000000;

        mov.s32 %s2, 0;
        mov.s32 %s3, 0;
        mov.s32 %s4, 0;
        mov.s32 %s5, 0;

        mov.u32 %r20, 0;
    $L_I8_KT:
        setp.ge.u32 %p1, %r20, %r3;
        @%p1 bra $L_I8_EPI;

        add.u32 %r28, %r20, %r9;

        mov.u32 %r29, 0;
        @!%p4 bra $L_I8_ST_A;
        setp.ge.u32 %p6, %r28, %r3;
        @%p6 bra $L_I8_ST_A;

        @!%p2 bra $L_I8_A_OPN;

        mul.wide.u32 %rd20, %r26, %r4;
        cvt.u64.u32 %rd21, %r28;
        add.u64 %rd20, %rd20, %rd21;
        add.u64 %rd20, %rd4, %rd20;
        add.u32 %r30, %r28, 4;
        setp.le.u32 %p6, %r30, %r3;
        and.b64 %rd22, %rd20, 3;
        setp.eq.u64 %p7, %rd22, 0;
        and.pred %p6, %p6, %p7;
        @!%p6 bra $L_I8_A_OPT_B;
        ld.global.u32 %r29, [%rd20];
        bra $L_I8_ST_A;

    $L_I8_A_OPT_B:
        ld.global.u8 %r29, [%rd20];
        add.u32 %r30, %r28, 1;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_A;
        ld.global.u8 %r31, [%rd20+1];
        shl.b32 %r31, %r31, 8;
        or.b32 %r29, %r29, %r31;
        add.u32 %r30, %r28, 2;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_A;
        ld.global.u8 %r31, [%rd20+2];
        shl.b32 %r31, %r31, 16;
        or.b32 %r29, %r29, %r31;
        add.u32 %r30, %r28, 3;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_A;
        ld.global.u8 %r31, [%rd20+3];
        shl.b32 %r31, %r31, 24;
        or.b32 %r29, %r29, %r31;
        bra $L_I8_ST_A;

    $L_I8_A_OPN:
        mul.wide.u32 %rd20, %r28, %r4;
        cvt.u64.u32 %rd21, %r26;
        add.u64 %rd20, %rd20, %rd21;
        add.u64 %rd20, %rd4, %rd20;
        ld.global.u8 %r29, [%rd20];
        add.u32 %r30, %r28, 1;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_A;
        add.u64 %rd20, %rd20, %rd8;
        ld.global.u8 %r31, [%rd20];
        shl.b32 %r31, %r31, 8;
        or.b32 %r29, %r29, %r31;
        add.u32 %r30, %r28, 2;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_A;
        add.u64 %rd20, %rd20, %rd8;
        ld.global.u8 %r31, [%rd20];
        shl.b32 %r31, %r31, 16;
        or.b32 %r29, %r29, %r31;
        add.u32 %r30, %r28, 3;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_A;
        add.u64 %rd20, %rd20, %rd8;
        ld.global.u8 %r31, [%rd20];
        shl.b32 %r31, %r31, 24;
        or.b32 %r29, %r29, %r31;

    $L_I8_ST_A:
        st.shared.u32 [%r24], %r29;

        mov.u32 %r29, 0;
        @!%p5 bra $L_I8_ST_B;
        setp.ge.u32 %p6, %r28, %r3;
        @%p6 bra $L_I8_ST_B;

        @%p3 bra $L_I8_B_OPT;

        mul.wide.u32 %rd20, %r27, %r5;
        cvt.u64.u32 %rd21, %r28;
        add.u64 %rd20, %rd20, %rd21;
        add.u64 %rd20, %rd5, %rd20;
        add.u32 %r30, %r28, 4;
        setp.le.u32 %p6, %r30, %r3;
        and.b64 %rd22, %rd20, 3;
        setp.eq.u64 %p7, %rd22, 0;
        and.pred %p6, %p6, %p7;
        @!%p6 bra $L_I8_B_OPN_B;
        ld.global.u32 %r29, [%rd20];
        bra $L_I8_ST_B;

    $L_I8_B_OPN_B:
        ld.global.u8 %r29, [%rd20];
        add.u32 %r30, %r28, 1;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_B;
        ld.global.u8 %r31, [%rd20+1];
        shl.b32 %r31, %r31, 8;
        or.b32 %r29, %r29, %r31;
        add.u32 %r30, %r28, 2;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_B;
        ld.global.u8 %r31, [%rd20+2];
        shl.b32 %r31, %r31, 16;
        or.b32 %r29, %r29, %r31;
        add.u32 %r30, %r28, 3;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_B;
        ld.global.u8 %r31, [%rd20+3];
        shl.b32 %r31, %r31, 24;
        or.b32 %r29, %r29, %r31;
        bra $L_I8_ST_B;

    $L_I8_B_OPT:
        mul.wide.u32 %rd20, %r28, %r5;
        cvt.u64.u32 %rd21, %r27;
        add.u64 %rd20, %rd20, %rd21;
        add.u64 %rd20, %rd5, %rd20;
        ld.global.u8 %r29, [%rd20];
        add.u32 %r30, %r28, 1;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_B;
        add.u64 %rd20, %rd20, %rd9;
        ld.global.u8 %r31, [%rd20];
        shl.b32 %r31, %r31, 8;
        or.b32 %r29, %r29, %r31;
        add.u32 %r30, %r28, 2;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_B;
        add.u64 %rd20, %rd20, %rd9;
        ld.global.u8 %r31, [%rd20];
        shl.b32 %r31, %r31, 16;
        or.b32 %r29, %r29, %r31;
        add.u32 %r30, %r28, 3;
        setp.lt.u32 %p6, %r30, %r3;
        @!%p6 bra $L_I8_ST_B;
        add.u64 %rd20, %rd20, %rd9;
        ld.global.u8 %r31, [%rd20];
        shl.b32 %r31, %r31, 24;
        or.b32 %r29, %r29, %r31;

    $L_I8_ST_B:
        st.shared.u32 [%r25], %r29;
        bar.sync 0;

        ld.shared.u32 %r34, [%r32+0];
        ld.shared.u32 %r35, [%r32+576];
        ld.shared.u32 %r36, [%r33+0];
        ld.shared.u32 %r37, [%r33+576];
        dp4a.s32.s32 %s2, %r34, %r36, %s2;
        dp4a.s32.s32 %s3, %r34, %r37, %s3;
        dp4a.s32.s32 %s4, %r35, %r36, %s4;
        dp4a.s32.s32 %s5, %r35, %r37, %s5;

        ld.shared.u32 %r34, [%r32+4];
        ld.shared.u32 %r35, [%r32+580];
        ld.shared.u32 %r36, [%r33+4];
        ld.shared.u32 %r37, [%r33+580];
        dp4a.s32.s32 %s2, %r34, %r36, %s2;
        dp4a.s32.s32 %s3, %r34, %r37, %s3;
        dp4a.s32.s32 %s4, %r35, %r36, %s4;
        dp4a.s32.s32 %s5, %r35, %r37, %s5;

        ld.shared.u32 %r34, [%r32+8];
        ld.shared.u32 %r35, [%r32+584];
        ld.shared.u32 %r36, [%r33+8];
        ld.shared.u32 %r37, [%r33+584];
        dp4a.s32.s32 %s2, %r34, %r36, %s2;
        dp4a.s32.s32 %s3, %r34, %r37, %s3;
        dp4a.s32.s32 %s4, %r35, %r36, %s4;
        dp4a.s32.s32 %s5, %r35, %r37, %s5;

        ld.shared.u32 %r34, [%r32+12];
        ld.shared.u32 %r35, [%r32+588];
        ld.shared.u32 %r36, [%r33+12];
        ld.shared.u32 %r37, [%r33+588];
        dp4a.s32.s32 %s2, %r34, %r36, %s2;
        dp4a.s32.s32 %s3, %r34, %r37, %s3;
        dp4a.s32.s32 %s4, %r35, %r36, %s4;
        dp4a.s32.s32 %s5, %r35, %r37, %s5;

        ld.shared.u32 %r34, [%r32+16];
        ld.shared.u32 %r35, [%r32+592];
        ld.shared.u32 %r36, [%r33+16];
        ld.shared.u32 %r37, [%r33+592];
        dp4a.s32.s32 %s2, %r34, %r36, %s2;
        dp4a.s32.s32 %s3, %r34, %r37, %s3;
        dp4a.s32.s32 %s4, %r35, %r36, %s4;
        dp4a.s32.s32 %s5, %r35, %r37, %s5;

        ld.shared.u32 %r34, [%r32+20];
        ld.shared.u32 %r35, [%r32+596];
        ld.shared.u32 %r36, [%r33+20];
        ld.shared.u32 %r37, [%r33+596];
        dp4a.s32.s32 %s2, %r34, %r36, %s2;
        dp4a.s32.s32 %s3, %r34, %r37, %s3;
        dp4a.s32.s32 %s4, %r35, %r36, %s4;
        dp4a.s32.s32 %s5, %r35, %r37, %s5;

        ld.shared.u32 %r34, [%r32+24];
        ld.shared.u32 %r35, [%r32+600];
        ld.shared.u32 %r36, [%r33+24];
        ld.shared.u32 %r37, [%r33+600];
        dp4a.s32.s32 %s2, %r34, %r36, %s2;
        dp4a.s32.s32 %s3, %r34, %r37, %s3;
        dp4a.s32.s32 %s4, %r35, %r36, %s4;
        dp4a.s32.s32 %s5, %r35, %r37, %s5;

        ld.shared.u32 %r34, [%r32+28];
        ld.shared.u32 %r35, [%r32+604];
        ld.shared.u32 %r36, [%r33+28];
        ld.shared.u32 %r37, [%r33+604];
        dp4a.s32.s32 %s2, %r34, %r36, %s2;
        dp4a.s32.s32 %s3, %r34, %r37, %s3;
        dp4a.s32.s32 %s4, %r35, %r36, %s4;
        dp4a.s32.s32 %s5, %r35, %r37, %s5;

        bar.sync 0;
        add.u32 %r20, %r20, 32;
        bra $L_I8_KT;

    $L_I8_EPI:
        add.u32 %r40, %r12, %r16;
        add.u32 %r41, %r13, %r17;
        setp.lt.u32 %p6, %r40, %r1;
        @%p6 setp.lt.u32 %p6, %r41, %r2;
        @!%p6 bra $L_I8_SK00;
        mul.wide.u32 %rd20, %r41, %r6;
        cvt.u64.u32 %rd21, %r40;
        add.u64 %rd20, %rd20, %rd21;
        shl.b64 %rd20, %rd20, 2;
        add.u64 %rd20, %rd6, %rd20;
        @%p8 bra $L_I8_F00;
        mul.lo.s32 %s6, %s2, %s0;
        @%p9 bra $L_I8_SI00;
        ld.global.s32 %s7, [%rd20];
        mad.lo.s32 %s6, %s1, %s7, %s6;
    $L_I8_SI00:
        st.global.s32 [%rd20], %s6;
        bra $L_I8_SK00;
    $L_I8_F00:
        cvt.rn.f32.s32 %f3, %s2;
        mul.f32 %f4, %f3, %f1;
        @%p10 bra $L_I8_SF00;
        ld.global.f32 %f5, [%rd20];
        fma.rn.f32 %f4, %f2, %f5, %f4;
    $L_I8_SF00:
        st.global.f32 [%rd20], %f4;
    $L_I8_SK00:

        add.u32 %r42, %r41, 16;
        setp.lt.u32 %p6, %r40, %r1;
        @%p6 setp.lt.u32 %p6, %r42, %r2;
        @!%p6 bra $L_I8_SK01;
        mul.wide.u32 %rd20, %r42, %r6;
        cvt.u64.u32 %rd21, %r40;
        add.u64 %rd20, %rd20, %rd21;
        shl.b64 %rd20, %rd20, 2;
        add.u64 %rd20, %rd6, %rd20;
        @%p8 bra $L_I8_F01;
        mul.lo.s32 %s6, %s3, %s0;
        @%p9 bra $L_I8_SI01;
        ld.global.s32 %s7, [%rd20];
        mad.lo.s32 %s6, %s1, %s7, %s6;
    $L_I8_SI01:
        st.global.s32 [%rd20], %s6;
        bra $L_I8_SK01;
    $L_I8_F01:
        cvt.rn.f32.s32 %f3, %s3;
        mul.f32 %f4, %f3, %f1;
        @%p10 bra $L_I8_SF01;
        ld.global.f32 %f5, [%rd20];
        fma.rn.f32 %f4, %f2, %f5, %f4;
    $L_I8_SF01:
        st.global.f32 [%rd20], %f4;
    $L_I8_SK01:

        add.u32 %r43, %r40, 16;
        setp.lt.u32 %p6, %r43, %r1;
        @%p6 setp.lt.u32 %p6, %r41, %r2;
        @!%p6 bra $L_I8_SK10;
        mul.wide.u32 %rd20, %r41, %r6;
        cvt.u64.u32 %rd21, %r43;
        add.u64 %rd20, %rd20, %rd21;
        shl.b64 %rd20, %rd20, 2;
        add.u64 %rd20, %rd6, %rd20;
        @%p8 bra $L_I8_F10;
        mul.lo.s32 %s6, %s4, %s0;
        @%p9 bra $L_I8_SI10;
        ld.global.s32 %s7, [%rd20];
        mad.lo.s32 %s6, %s1, %s7, %s6;
    $L_I8_SI10:
        st.global.s32 [%rd20], %s6;
        bra $L_I8_SK10;
    $L_I8_F10:
        cvt.rn.f32.s32 %f3, %s4;
        mul.f32 %f4, %f3, %f1;
        @%p10 bra $L_I8_SF10;
        ld.global.f32 %f5, [%rd20];
        fma.rn.f32 %f4, %f2, %f5, %f4;
    $L_I8_SF10:
        st.global.f32 [%rd20], %f4;
    $L_I8_SK10:

        setp.lt.u32 %p6, %r43, %r1;
        @%p6 setp.lt.u32 %p6, %r42, %r2;
        @!%p6 bra $L_I8_SK11;
        mul.wide.u32 %rd20, %r42, %r6;
        cvt.u64.u32 %rd21, %r43;
        add.u64 %rd20, %rd20, %rd21;
        shl.b64 %rd20, %rd20, 2;
        add.u64 %rd20, %rd6, %rd20;
        @%p8 bra $L_I8_F11;
        mul.lo.s32 %s6, %s5, %s0;
        @%p9 bra $L_I8_SI11;
        ld.global.s32 %s7, [%rd20];
        mad.lo.s32 %s6, %s1, %s7, %s6;
    $L_I8_SI11:
        st.global.s32 [%rd20], %s6;
        bra $L_I8_SK11;
    $L_I8_F11:
        cvt.rn.f32.s32 %f3, %s5;
        mul.f32 %f4, %f3, %f1;
        @%p10 bra $L_I8_SF11;
        ld.global.f32 %f5, [%rd20];
        fma.rn.f32 %f4, %f2, %f5, %f4;
    $L_I8_SF11:
        st.global.f32 [%rd20], %f4;
    $L_I8_SK11:
        ret;
    }
"#,
    "\0"
);

#[cfg(test)]
pub(crate) fn aten_group_b_kernels_ptx_source() -> &'static str {
    ATEN_GROUP_B_KERNELS_PTX.trim_end_matches('\0')
}

#[derive(Clone, Copy)]
struct AtenGroupBModule {
    _module: usize,
    fn_gemm_c32: usize,
    fn_gemm_f64_indirect: usize,
    fn_gemm_z64_indirect: usize,
    fn_gemm_i8_dp4a: usize,
}

static ATEN_GROUP_B_MOD: OnceLock<Mutex<HashMap<usize, AtenGroupBModule>>> = OnceLock::new();

fn load_aten_group_b_module(api: &CudaDispatchTable) -> Result<AtenGroupBModule, CublasStatusT> {
    let mut cur_ctx: CUcontext = core::ptr::null_mut();
    let _ = (api.cu_ctx_get_current)(&mut cur_ctx);
    let ctx_key = cur_ctx as usize;
    let lock = ATEN_GROUP_B_MOD.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = lock.lock().expect("aten group b mod lock");
    if let Some(m) = guard.get(&ctx_key) {
        return Ok(*m);
    }
    let mut module: CUmodule = core::ptr::null_mut();
    if (api.cu_module_load_data)(&mut module, ATEN_GROUP_B_KERNELS_PTX.as_ptr().cast())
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
    let loaded = match (
        get(c"amda_gemm_c32"),
        get(c"amda_gemm_f64_batched_indirect"),
        get(c"amda_gemm_z64_batched_indirect"),
        get(c"amda_gemm_i8_dp4a"),
    ) {
        (Ok(fn_gemm_c32), Ok(fn_gemm_f64_indirect), Ok(fn_gemm_z64_indirect), Ok(fn_gemm_i8_dp4a)) => {
            AtenGroupBModule {
                _module: module as usize,
                fn_gemm_c32,
                fn_gemm_f64_indirect,
                fn_gemm_z64_indirect,
                fn_gemm_i8_dp4a,
            }
        }
        (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            let _ = (api.cu_module_unload)(module);
            return Err(e);
        }
    };
    guard.insert(ctx_key, loaded);
    Ok(loaded)
}

#[derive(Clone, Copy)]
struct ExtraBlasModule {
    fn_reduce_f32: usize,
    _module: usize,
    fn_gemm_f64: usize,
    fn_gemm_z64: usize,
    fn_axpy_f32: usize,
    fn_scal_f32: usize,
    fn_copy_f32: usize,
    fn_lt_rowwise_scale: usize,
}

static EXTRA_BLAS_MOD: OnceLock<Mutex<HashMap<usize, ExtraBlasModule>>> = OnceLock::new();

fn load_extra_blas_module(
    api: &CudaDispatchTable,
) -> Result<ExtraBlasModule, CublasStatusT> {
    let mut cur_ctx: CUcontext = core::ptr::null_mut();
    let _ = (api.cu_ctx_get_current)(&mut cur_ctx);
    let ctx_key = cur_ctx as usize;
    let lock = EXTRA_BLAS_MOD.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = lock.lock().expect("extra blas mod lock");
    if let Some(m) = guard.get(&ctx_key) {
        return Ok(*m);
    }
    let mut module: CUmodule = core::ptr::null_mut();
    if (api.cu_module_load_data)(&mut module, EXTRA_BLAS_KERNELS_PTX.as_ptr().cast())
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
    let loaded = ExtraBlasModule {
        _module: module as usize,
        fn_reduce_f32: get(c"amda_reduce_f32")?,
        fn_gemm_f64: get(c"amda_gemm_f64")?,
        fn_gemm_z64: get(c"amda_gemm_z64")?,
        fn_axpy_f32: get(c"amda_axpy_f32")?,
        fn_scal_f32: get(c"amda_scal_f32")?,
        fn_copy_f32: get(c"amda_copy_f32")?,
        fn_lt_rowwise_scale: get(c"amda_lt_rowwise_scale")?,
    };
    guard.insert(ctx_key, loaded);
    Ok(loaded)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_lt_rowwise_scale(
    stream: CudaStreamT,
    d_ptr: *mut c_void,
    m: u32,
    n: u32,
    ldc: u32,
    stride_c: u64,
    a_scale_ptr: u64,
    b_scale_ptr: u64,
    a_vec: u32,
    b_vec: u32,
    out_kind: u32,
    bias_ptr: u64,
    flags: u32,
) -> Result<(), CublasStatusT> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let api = resolve_cuda_api()?;
    let fn_rs = load_extra_blas_module(api)?.fn_lt_rowwise_scale;
    let mut d = d_ptr as u64;
    let mut m_v = m;
    let mut n_v = n;
    let mut ldc_v = ldc;
    let mut sc_v = stride_c;
    let mut sa_v = a_scale_ptr;
    let mut sb_v = b_scale_ptr;
    let mut av_v = a_vec;
    let mut bv_v = b_vec;
    let mut ok_v = out_kind;
    let mut bp_v = bias_ptr;
    let mut fl_v = flags;
    let mut params: [*mut c_void; 12] = [
        (&mut d as *mut u64).cast(),
        (&mut m_v as *mut u32).cast(),
        (&mut n_v as *mut u32).cast(),
        (&mut ldc_v as *mut u32).cast(),
        (&mut sc_v as *mut u64).cast(),
        (&mut sa_v as *mut u64).cast(),
        (&mut sb_v as *mut u64).cast(),
        (&mut av_v as *mut u32).cast(),
        (&mut bv_v as *mut u32).cast(),
        (&mut ok_v as *mut u32).cast(),
        (&mut bp_v as *mut u64).cast(),
        (&mut fl_v as *mut u32).cast(),
    ];
    let rc = (api.cu_launch_kernel)(
        fn_rs as CUfunction,
        m.div_ceil(16),
        n.div_ceil(16),
        1,
        16,
        16,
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
}

fn start_and_step_bytes(n: c_int, inc: c_int, elem_bytes: u64) -> (u64, u64) {
    let start = if inc > 0 || n <= 1 {
        0
    } else {
        ((n - 1) as u64).saturating_mul(((-i64::from(inc)) as u64).saturating_mul(elem_bytes))
    };
    let step = (i64::from(inc) * (elem_bytes as i64)) as u64;
    (start, step)
}

// ============================================================================
// Missing `libcublasLt.so.13` exports (vLLM / PyTorch CUDA 13)
// ============================================================================

#[no_mangle]
pub extern "C" fn cublasLtGetVersion() -> usize {
    130_500
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasLtMatmulAlgoInit(
    lightHandle: *mut c_void,
    _computeType: c_int,
    _scaleType: c_int,
    _Atype: c_int,
    _Btype: c_int,
    _Ctype: c_int,
    _Dtype: c_int,
    algoId: c_int,
    algo: *mut CublasLtMatmulAlgoT,
) -> CublasStatusT {
    blas_try(|| {
        if lightHandle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if algo.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        unsafe {
            *algo = CublasLtMatmulAlgoT {
                data: [algoId.max(1) as u64, 0, 0, 0, 0, 0, 0, 0],
            };
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasLtMatmulAlgoCheck(
    lightHandle: *mut c_void,
    operationDesc: CublasLtMatmulDescT,
    Adesc: CublasLtMatrixLayoutT,
    Bdesc: CublasLtMatrixLayoutT,
    Cdesc: CublasLtMatrixLayoutT,
    Ddesc: CublasLtMatrixLayoutT,
    algo: *const CublasLtMatmulAlgoT,
    result: *mut crate::CublasLtMatmulHeuristicResultT,
) -> CublasStatusT {
    blas_try(|| {
        if lightHandle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if operationDesc.is_null()
            || Adesc.is_null()
            || Bdesc.is_null()
            || Cdesc.is_null()
            || Ddesc.is_null()
            || algo.is_null()
            || result.is_null()
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        unsafe {
            *result = crate::CublasLtMatmulHeuristicResultT {
                algo: *algo,
                workspaceSize: 0,
                state: CublasStatusT::CUBLAS_STATUS_SUCCESS,
                wavesCount: 1.0,
                reserved: [0; 4],
            };
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoConfigSetAttribute(
    algo: *mut CublasLtMatmulAlgoT,
    _attr: c_int,
    buf: *const c_void,
    _sizeInBytes: usize,
) -> CublasStatusT {
    if algo.is_null() || buf.is_null() {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoConfigGetAttribute(
    algo: *const CublasLtMatmulAlgoT,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatusT {
    if algo.is_null() {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    let val: u32 = match attr {
        0 => 1,
        1 => 256,
        _ => 0,
    };
    if !sizeWritten.is_null() {
        unsafe {
            *sizeWritten = 4;
        }
    }
    if !buf.is_null() && sizeInBytes >= 4 {
        unsafe {
            *(buf as *mut u32) = val;
        }
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoCapGetAttribute(
    algo: *const CublasLtMatmulAlgoT,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatusT {
    if algo.is_null() {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    // Standard CUDA 12 `cublasLtMatmulAlgoCapAttributes_t`: attr 13 (NUMERICAL_IMPL_FLAGS) is u64.
    if attr == 13 {
        if !sizeWritten.is_null() {
            unsafe {
                *sizeWritten = 8;
            }
        }
        if !buf.is_null() {
            if sizeInBytes < 8 {
                return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
            }
            unsafe {
                *(buf as *mut u64) = u64::MAX;
            }
        }
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    let val: u32 = match attr {
        0 => 1,      // SPLITK_SUPPORT
        1 => 0xF,    // REDUCTION_SCHEME_MASK
        2 => 1,      // CTA_SWIZZLING_SUPPORT
        3 => 1,      // STRIDED_BATCH_SUPPORT
        4 => 1,      // OUT_OF_PLACE_RESULT_SUPPORT
        5 => 0,      // UPLO_SUPPORT
        6 => 1,      // TILE_IDS
        7 => 0,      // CUSTOM_OPTION_MAX
        8 => 0,      // CUSTOM_MEMORY_ORDER
        9 => 3,      // POINTER_MODE_MASK
        10 => 0xFFFF, // EPILOGUE_MASK
        11 => 0,     // STAGES_IDS
        12 => 0,     // LD_NEGATIVE
        14..=17 => 16, // MIN_ALIGNMENT_{A,B,C,D}_BYTES
        _ => 0,
    };
    let write_bytes = if !buf.is_null() && sizeInBytes >= 8 { 8 } else { 4 };
    if !sizeWritten.is_null() {
        unsafe {
            *sizeWritten = write_bytes;
        }
    }
    if !buf.is_null() {
        if sizeInBytes < 4 {
            return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
        }
        unsafe {
            if write_bytes == 8 {
                *(buf as *mut u64) = u64::from(val);
            } else {
                *(buf as *mut u32) = val;
            }
        }
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasLtMatmulAlgoGetIds(
    lightHandle: CublasHandleT,
    _computeType: c_int,
    _scaleType: c_int,
    _Atype: c_int,
    _Btype: c_int,
    _Ctype: c_int,
    _Dtype: c_int,
    requestedAlgoCount: c_int,
    algoIdsArray: *mut c_int,
    returnAlgoCount: *mut c_int,
) -> CublasStatusT {
    if lightHandle.is_null() || returnAlgoCount.is_null() || requestedAlgoCount < 0 {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    if requestedAlgoCount == 0 || algoIdsArray.is_null() {
        unsafe {
            *returnAlgoCount = 0;
        }
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    unsafe {
        *algoIdsArray = 1;
        *returnAlgoCount = 1;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

// ============================================================================
// Missing ATen Level-1/2/3 Real BLAS & Runtime Helpers
// ============================================================================

#[no_mangle]
pub extern "C" fn cublasSetSmCountTarget(
    handle: CublasHandleT,
    _smCountTarget: c_int,
) -> CublasStatusT {
    if handle.is_null() {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasSgemmEx(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_float,
    A: *const c_void,
    Atype: CudaDataTypeT,
    lda: c_int,
    B: *const c_void,
    Btype: CudaDataTypeT,
    ldb: c_int,
    beta: *const c_float,
    C: *mut c_void,
    Ctype: CudaDataTypeT,
    ldc: c_int,
) -> CublasStatusT {
    crate::cublasGemmEx(
        handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha.cast(),
        A,
        Atype,
        lda,
        B,
        Btype,
        ldb,
        beta.cast(),
        C,
        Ctype,
        ldc,
        crate::CublasComputeTypeT::CUBLAS_COMPUTE_32F,
        crate::CublasGemmAlgoT::CUBLAS_GEMM_DEFAULT,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemm_v2(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_double,
    A: *const c_double,
    lda: c_int,
    B: *const c_double,
    ldb: c_int,
    beta: *const c_double,
    C: *mut c_double,
    ldc: c_int,
) -> CublasStatusT {
    cublasDgemmStridedBatched(
        handle, transa, transb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemmStridedBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_double,
    A: *const c_double,
    lda: c_int,
    strideA: c_longlong,
    B: *const c_double,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const c_double,
    C: *mut c_double,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null()
            || beta.is_null()
            || !valid_complex_op(transa)
            || !valid_complex_op(transb)
            || m < 0
            || n < 0
            || k < 0
            || lda <= 0
            || ldb <= 0
            || ldc <= 0
            || batchCount < 0
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if m == 0 || n == 0 || batchCount == 0 {
            return Ok(());
        }
        if C.is_null() || (k > 0 && (A.is_null() || B.is_null())) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_dgemm = load_extra_blas_module(api)?.fn_gemm_f64;
        let base_a = A as CUdeviceptr;
        let base_b = B as CUdeviceptr;
        let base_c = C as CUdeviceptr;
        let mut m_v = m as u32;
        let mut n_v = n as u32;
        let mut k_v = k as u32;
        let mut lda_v = lda as u32;
        let mut ldb_v = ldb as u32;
        let mut ldc_v = ldc as u32;
        let mut sa_v = strideA as u64;
        let mut sb_v = strideB as u64;
        let mut sc_v = strideC as u64;
        let mut ta_v = u32::from(!matches!(transa, CublasOperationT::CUBLAS_OP_N));
        let mut tb_v = u32::from(!matches!(transb, CublasOperationT::CUBLAS_OP_N));
        let [mut alpha_v, mut beta_v] = scalars.read([alpha, beta])?;
        let mut done: c_int = 0;
        while done < batchCount {
            let chunk = (batchCount - done).min(MAX_GRID_Z);
            let mut d_a = base_a
                .wrapping_add(((done as i64).wrapping_mul(strideA).wrapping_mul(8)) as u64);
            let mut d_b = base_b
                .wrapping_add(((done as i64).wrapping_mul(strideB).wrapping_mul(8)) as u64);
            let mut d_c = base_c
                .wrapping_add(((done as i64).wrapping_mul(strideC).wrapping_mul(8)) as u64);
            let mut params: [*mut c_void; 16] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_c as *mut CUdeviceptr).cast(),
                (&mut m_v as *mut u32).cast(),
                (&mut n_v as *mut u32).cast(),
                (&mut k_v as *mut u32).cast(),
                (&mut lda_v as *mut u32).cast(),
                (&mut ldb_v as *mut u32).cast(),
                (&mut ldc_v as *mut u32).cast(),
                (&mut sa_v as *mut u64).cast(),
                (&mut sb_v as *mut u64).cast(),
                (&mut sc_v as *mut u64).cast(),
                (&mut ta_v as *mut u32).cast(),
                (&mut tb_v as *mut u32).cast(),
                (&mut alpha_v as *mut f64).cast(),
                (&mut beta_v as *mut f64).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                fn_dgemm as CUfunction,
                m_v.div_ceil(16),
                n_v.div_ceil(16),
                chunk as u32,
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

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemmBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_double,
    Aarray: *const *const c_double,
    lda: c_int,
    Barray: *const *const c_double,
    ldb: c_int,
    beta: *const c_double,
    Carray: *const *mut c_double,
    ldc: c_int,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null()
            || beta.is_null()
            || !valid_complex_op(transa)
            || !valid_complex_op(transb)
            || m < 0
            || n < 0
            || k < 0
            || lda <= 0
            || ldb <= 0
            || ldc <= 0
            || batchCount < 0
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let [mut alpha_v, mut beta_v] = scalars.read([alpha, beta])?;
        if m == 0 || n == 0 || batchCount == 0 {
            return Ok(());
        }
        match classify_batched_pointer_arrays(
            Aarray.cast(),
            Barray.cast(),
            Carray.cast(),
            k,
            batchCount,
        )? {
            BatchedPtrArrayLocation::Device => {
                let api = resolve_cuda_api()?;
                let fn_ind = load_aten_group_b_module(api)?.fn_gemm_f64_indirect;
                let base_a = Aarray as CUdeviceptr;
                let base_b = Barray as CUdeviceptr;
                let base_c = Carray as CUdeviceptr;
                let mut m_v = m as u32;
                let mut n_v = n as u32;
                let mut k_v = k as u32;
                let mut lda_v = lda as u32;
                let mut ldb_v = ldb as u32;
                let mut ldc_v = ldc as u32;
                let mut ta_v = u32::from(!matches!(transa, CublasOperationT::CUBLAS_OP_N));
                let mut tb_v = u32::from(!matches!(transb, CublasOperationT::CUBLAS_OP_N));
                let mut done: c_int = 0;
                while done < batchCount {
                    let chunk = (batchCount - done).min(MAX_GRID_Z);
                    let off = (done as u64) * 8;
                    let mut d_a = base_a.wrapping_add(off);
                    let mut d_b = base_b.wrapping_add(off);
                    let mut d_c = base_c.wrapping_add(off);
                    let mut params: [*mut c_void; 13] = [
                        (&mut d_a as *mut CUdeviceptr).cast(),
                        (&mut d_b as *mut CUdeviceptr).cast(),
                        (&mut d_c as *mut CUdeviceptr).cast(),
                        (&mut m_v as *mut u32).cast(),
                        (&mut n_v as *mut u32).cast(),
                        (&mut k_v as *mut u32).cast(),
                        (&mut lda_v as *mut u32).cast(),
                        (&mut ldb_v as *mut u32).cast(),
                        (&mut ldc_v as *mut u32).cast(),
                        (&mut ta_v as *mut u32).cast(),
                        (&mut tb_v as *mut u32).cast(),
                        (&mut alpha_v as *mut f64).cast(),
                        (&mut beta_v as *mut f64).cast(),
                    ];
                    let rc = (api.cu_launch_kernel)(
                        fn_ind as CUfunction,
                        m_v.div_ceil(16),
                        n_v.div_ceil(16),
                        chunk as u32,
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
            }
            BatchedPtrArrayLocation::Host {
                a_ptrs,
                b_ptrs,
                c_ptrs,
            } => {
                for i in 0..(batchCount as usize) {
                    let rc = cublasDgemm_v2(
                        handle,
                        transa,
                        transb,
                        m,
                        n,
                        k,
                        alpha,
                        a_ptrs[i].cast(),
                        lda,
                        b_ptrs[i].cast(),
                        ldb,
                        beta,
                        c_ptrs[i].cast(),
                        ldc,
                    );
                    if rc != CublasStatusT::CUBLAS_STATUS_SUCCESS {
                        return Err(rc);
                    }
                }
                Ok(())
            }
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemmBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_double,
    Aarray: *const *const c_double,
    lda: i64,
    Barray: *const *const c_double,
    ldb: i64,
    beta: *const c_double,
    Carray: *const *mut c_double,
    ldc: i64,
    batchCount: i64,
) -> CublasStatusT {
    let (Ok(m32), Ok(n32), Ok(k32), Ok(lda32), Ok(ldb32), Ok(ldc32), Ok(b32)) = (
        c_int::try_from(m),
        c_int::try_from(n),
        c_int::try_from(k),
        c_int::try_from(lda),
        c_int::try_from(ldb),
        c_int::try_from(ldc),
        c_int::try_from(batchCount),
    ) else {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    };
    cublasDgemmBatched(
        handle, transa, transb, m32, n32, k32, alpha, Aarray, lda32, Barray, ldb32, beta, Carray,
        ldc32, b32,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasZgemm_v2(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const CuDoubleComplex,
    A: *const CuDoubleComplex,
    lda: c_int,
    B: *const CuDoubleComplex,
    ldb: c_int,
    beta: *const CuDoubleComplex,
    C: *mut CuDoubleComplex,
    ldc: c_int,
) -> CublasStatusT {
    cublasZgemmStridedBatched(
        handle, transa, transb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasZgemmStridedBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const CuDoubleComplex,
    A: *const CuDoubleComplex,
    lda: c_int,
    strideA: c_longlong,
    B: *const CuDoubleComplex,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const CuDoubleComplex,
    C: *mut CuDoubleComplex,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null()
            || beta.is_null()
            || !valid_complex_op(transa)
            || !valid_complex_op(transb)
            || m < 0
            || n < 0
            || k < 0
            || lda <= 0
            || ldb <= 0
            || ldc <= 0
            || batchCount < 0
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if m == 0 || n == 0 || batchCount == 0 {
            return Ok(());
        }
        if C.is_null() || (k > 0 && (A.is_null() || B.is_null())) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_zgemm = load_extra_blas_module(api)?.fn_gemm_z64;
        let base_a = A as CUdeviceptr;
        let base_b = B as CUdeviceptr;
        let base_c = C as CUdeviceptr;
        let mut m_v = m as u32;
        let mut n_v = n as u32;
        let mut k_v = k as u32;
        let mut lda_v = lda as u32;
        let mut ldb_v = ldb as u32;
        let mut ldc_v = ldc as u32;
        let mut sa_v = strideA as u64;
        let mut sb_v = strideB as u64;
        let mut sc_v = strideC as u64;
        let mut ta_v = transa as u32;
        let mut tb_v = transb as u32;
        let [a_val, b_val] = scalars.read([alpha, beta])?;
        let mut ar_v = a_val.x;
        let mut ai_v = a_val.y;
        let mut br_v = b_val.x;
        let mut bi_v = b_val.y;
        let mut done: c_int = 0;
        while done < batchCount {
            let chunk = (batchCount - done).min(MAX_GRID_Z);
            let mut d_a = base_a
                .wrapping_add(((done as i64).wrapping_mul(strideA).wrapping_mul(16)) as u64);
            let mut d_b = base_b
                .wrapping_add(((done as i64).wrapping_mul(strideB).wrapping_mul(16)) as u64);
            let mut d_c = base_c
                .wrapping_add(((done as i64).wrapping_mul(strideC).wrapping_mul(16)) as u64);
            let mut params: [*mut c_void; 18] = [
                (&mut d_a as *mut CUdeviceptr).cast(),
                (&mut d_b as *mut CUdeviceptr).cast(),
                (&mut d_c as *mut CUdeviceptr).cast(),
                (&mut m_v as *mut u32).cast(),
                (&mut n_v as *mut u32).cast(),
                (&mut k_v as *mut u32).cast(),
                (&mut lda_v as *mut u32).cast(),
                (&mut ldb_v as *mut u32).cast(),
                (&mut ldc_v as *mut u32).cast(),
                (&mut sa_v as *mut u64).cast(),
                (&mut sb_v as *mut u64).cast(),
                (&mut sc_v as *mut u64).cast(),
                (&mut ta_v as *mut u32).cast(),
                (&mut tb_v as *mut u32).cast(),
                (&mut ar_v as *mut f64).cast(),
                (&mut ai_v as *mut f64).cast(),
                (&mut br_v as *mut f64).cast(),
                (&mut bi_v as *mut f64).cast(),
            ];
            let rc = (api.cu_launch_kernel)(
                fn_zgemm as CUfunction,
                m_v.div_ceil(16),
                n_v.div_ceil(16),
                chunk as u32,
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

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasZgemmBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const CuDoubleComplex,
    Aarray: *const *const CuDoubleComplex,
    lda: c_int,
    Barray: *const *const CuDoubleComplex,
    ldb: c_int,
    beta: *const CuDoubleComplex,
    Carray: *const *mut CuDoubleComplex,
    ldc: c_int,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null()
            || beta.is_null()
            || !valid_complex_op(transa)
            || !valid_complex_op(transb)
            || m < 0
            || n < 0
            || k < 0
            || lda <= 0
            || ldb <= 0
            || ldc <= 0
            || batchCount < 0
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let [a_val, b_val] = scalars.read([alpha, beta])?;
        if m == 0 || n == 0 || batchCount == 0 {
            return Ok(());
        }
        match classify_batched_pointer_arrays(
            Aarray.cast(),
            Barray.cast(),
            Carray.cast(),
            k,
            batchCount,
        )? {
            BatchedPtrArrayLocation::Device => {
                let api = resolve_cuda_api()?;
                let fn_ind = load_aten_group_b_module(api)?.fn_gemm_z64_indirect;
                let base_a = Aarray as CUdeviceptr;
                let base_b = Barray as CUdeviceptr;
                let base_c = Carray as CUdeviceptr;
                let mut m_v = m as u32;
                let mut n_v = n as u32;
                let mut k_v = k as u32;
                let mut lda_v = lda as u32;
                let mut ldb_v = ldb as u32;
                let mut ldc_v = ldc as u32;
                let mut ta_v = transa as u32;
                let mut tb_v = transb as u32;
                let mut ar_v = a_val.x;
                let mut ai_v = a_val.y;
                let mut br_v = b_val.x;
                let mut bi_v = b_val.y;
                let mut done: c_int = 0;
                while done < batchCount {
                    let chunk = (batchCount - done).min(MAX_GRID_Z);
                    let off = (done as u64) * 8;
                    let mut d_a = base_a.wrapping_add(off);
                    let mut d_b = base_b.wrapping_add(off);
                    let mut d_c = base_c.wrapping_add(off);
                    let mut params: [*mut c_void; 15] = [
                        (&mut d_a as *mut CUdeviceptr).cast(),
                        (&mut d_b as *mut CUdeviceptr).cast(),
                        (&mut d_c as *mut CUdeviceptr).cast(),
                        (&mut m_v as *mut u32).cast(),
                        (&mut n_v as *mut u32).cast(),
                        (&mut k_v as *mut u32).cast(),
                        (&mut lda_v as *mut u32).cast(),
                        (&mut ldb_v as *mut u32).cast(),
                        (&mut ldc_v as *mut u32).cast(),
                        (&mut ta_v as *mut u32).cast(),
                        (&mut tb_v as *mut u32).cast(),
                        (&mut ar_v as *mut f64).cast(),
                        (&mut ai_v as *mut f64).cast(),
                        (&mut br_v as *mut f64).cast(),
                        (&mut bi_v as *mut f64).cast(),
                    ];
                    let rc = (api.cu_launch_kernel)(
                        fn_ind as CUfunction,
                        m_v.div_ceil(16),
                        n_v.div_ceil(16),
                        chunk as u32,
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
            }
            BatchedPtrArrayLocation::Host {
                a_ptrs,
                b_ptrs,
                c_ptrs,
            } => {
                for i in 0..(batchCount as usize) {
                    let rc = cublasZgemm_v2(
                        handle,
                        transa,
                        transb,
                        m,
                        n,
                        k,
                        alpha,
                        a_ptrs[i].cast(),
                        lda,
                        b_ptrs[i].cast(),
                        ldb,
                        beta,
                        c_ptrs[i].cast(),
                        ldc,
                    );
                    if rc != CublasStatusT::CUBLAS_STATUS_SUCCESS {
                        return Err(rc);
                    }
                }
                Ok(())
            }
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasCgemm_v2(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const CuComplex,
    A: *const CuComplex,
    lda: c_int,
    B: *const CuComplex,
    ldb: c_int,
    beta: *const CuComplex,
    C: *mut CuComplex,
    ldc: c_int,
) -> CublasStatusT {
    cublasCgemmStridedBatched(
        handle, transa, transb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_cgemm_kernel(
    stream: CudaStreamT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    a_val: CuComplex,
    a_ptr: CUdeviceptr,
    lda: c_int,
    stride_a: c_longlong,
    b_ptr: CUdeviceptr,
    ldb: c_int,
    stride_b: c_longlong,
    b_val: CuComplex,
    c_ptr: CUdeviceptr,
    ldc: c_int,
    stride_c: c_longlong,
    batch_count: c_int,
    indirect: bool,
) -> Result<(), CublasStatusT> {
    let api = resolve_cuda_api()?;
    let fn_cgemm = load_aten_group_b_module(api)?.fn_gemm_c32;
    let mut m_v = m as u32;
    let mut n_v = n as u32;
    let mut k_v = k as u32;
    let mut lda_v = lda as u32;
    let mut ldb_v = ldb as u32;
    let mut ldc_v = ldc as u32;
    let mut sa_v = stride_a as u64;
    let mut sb_v = stride_b as u64;
    let mut sc_v = stride_c as u64;
    let mut ta_v = transa as u32;
    let mut tb_v = transb as u32;
    let mut ar_v = a_val.x;
    let mut ai_v = a_val.y;
    let mut br_v = b_val.x;
    let mut bi_v = b_val.y;
    let mut ind_v = u32::from(indirect);
    let mut done: c_int = 0;
    while done < batch_count {
        let chunk = (batch_count - done).min(MAX_GRID_Z);
        let (mut d_a, mut d_b, mut d_c) = if indirect {
            let off = (done as u64) * 8;
            (
                a_ptr.wrapping_add(off),
                b_ptr.wrapping_add(off),
                c_ptr.wrapping_add(off),
            )
        } else {
            (
                a_ptr.wrapping_add(((done as i64).wrapping_mul(stride_a).wrapping_mul(8)) as u64),
                b_ptr.wrapping_add(((done as i64).wrapping_mul(stride_b).wrapping_mul(8)) as u64),
                c_ptr.wrapping_add(((done as i64).wrapping_mul(stride_c).wrapping_mul(8)) as u64),
            )
        };
        let mut params: [*mut c_void; 19] = [
            (&mut d_a as *mut CUdeviceptr).cast(),
            (&mut d_b as *mut CUdeviceptr).cast(),
            (&mut d_c as *mut CUdeviceptr).cast(),
            (&mut m_v as *mut u32).cast(),
            (&mut n_v as *mut u32).cast(),
            (&mut k_v as *mut u32).cast(),
            (&mut lda_v as *mut u32).cast(),
            (&mut ldb_v as *mut u32).cast(),
            (&mut ldc_v as *mut u32).cast(),
            (&mut sa_v as *mut u64).cast(),
            (&mut sb_v as *mut u64).cast(),
            (&mut sc_v as *mut u64).cast(),
            (&mut ta_v as *mut u32).cast(),
            (&mut tb_v as *mut u32).cast(),
            (&mut ar_v as *mut f32).cast(),
            (&mut ai_v as *mut f32).cast(),
            (&mut br_v as *mut f32).cast(),
            (&mut bi_v as *mut f32).cast(),
            (&mut ind_v as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_cgemm as CUfunction,
            m_v.div_ceil(16),
            n_v.div_ceil(16),
            chunk as u32,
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
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasCgemmStridedBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const CuComplex,
    A: *const CuComplex,
    lda: c_int,
    strideA: c_longlong,
    B: *const CuComplex,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const CuComplex,
    C: *mut CuComplex,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null()
            || beta.is_null()
            || !valid_complex_op(transa)
            || !valid_complex_op(transb)
            || m < 0
            || n < 0
            || k < 0
            || lda <= 0
            || ldb <= 0
            || ldc <= 0
            || batchCount < 0
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let [a_val, b_val] = scalars.read([alpha, beta])?;
        if m == 0 || n == 0 || batchCount == 0 {
            return Ok(());
        }
        let min_lda = if matches!(transa, CublasOperationT::CUBLAS_OP_N) {
            m
        } else {
            k
        }
        .max(1);
        let min_ldb = if matches!(transb, CublasOperationT::CUBLAS_OP_N) {
            k
        } else {
            n
        }
        .max(1);
        if ldc < m.max(1) || (k > 0 && (lda < min_lda || ldb < min_ldb)) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if C.is_null() || (k > 0 && (A.is_null() || B.is_null())) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        launch_cgemm_kernel(
            stream,
            transa,
            transb,
            m,
            n,
            k,
            a_val,
            A as CUdeviceptr,
            lda,
            strideA,
            B as CUdeviceptr,
            ldb,
            strideB,
            b_val,
            C as CUdeviceptr,
            ldc,
            strideC,
            batchCount,
            false,
        )
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasCgemmBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const CuComplex,
    Aarray: *const *const CuComplex,
    lda: c_int,
    Barray: *const *const CuComplex,
    ldb: c_int,
    beta: *const CuComplex,
    Carray: *const *mut CuComplex,
    ldc: c_int,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null()
            || beta.is_null()
            || !valid_complex_op(transa)
            || !valid_complex_op(transb)
            || m < 0
            || n < 0
            || k < 0
            || lda <= 0
            || ldb <= 0
            || ldc <= 0
            || batchCount < 0
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let [a_val, b_val] = scalars.read([alpha, beta])?;
        if m == 0 || n == 0 || batchCount == 0 {
            return Ok(());
        }
        let min_lda = if matches!(transa, CublasOperationT::CUBLAS_OP_N) {
            m
        } else {
            k
        }
        .max(1);
        let min_ldb = if matches!(transb, CublasOperationT::CUBLAS_OP_N) {
            k
        } else {
            n
        }
        .max(1);
        if ldc < m.max(1) || (k > 0 && (lda < min_lda || ldb < min_ldb)) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        match classify_batched_pointer_arrays(
            Aarray.cast(),
            Barray.cast(),
            Carray.cast(),
            k,
            batchCount,
        )? {
            BatchedPtrArrayLocation::Device => launch_cgemm_kernel(
                stream,
                transa,
                transb,
                m,
                n,
                k,
                a_val,
                Aarray as CUdeviceptr,
                lda,
                0,
                Barray as CUdeviceptr,
                ldb,
                0,
                b_val,
                Carray as CUdeviceptr,
                ldc,
                0,
                batchCount,
                true,
            ),
            BatchedPtrArrayLocation::Host {
                a_ptrs,
                b_ptrs,
                c_ptrs,
            } => {
                for i in 0..(batchCount as usize) {
                    if c_ptrs[i].is_null() || (k > 0 && (a_ptrs[i].is_null() || b_ptrs[i].is_null()))
                    {
                        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                    }
                    launch_cgemm_kernel(
                        stream,
                        transa,
                        transb,
                        m,
                        n,
                        k,
                        a_val,
                        a_ptrs[i] as CUdeviceptr,
                        lda,
                        0,
                        b_ptrs[i] as CUdeviceptr,
                        ldb,
                        0,
                        b_val,
                        c_ptrs[i] as CUdeviceptr,
                        ldc,
                        0,
                        1,
                        false,
                    )?;
                }
                Ok(())
            }
        }
    })
}

// ============================================================================
// Tiled `dp4a.s32.s32` INT8 GEMM (`CUDA_R_8I -> CUDA_R_32I` / `CUDA_R_32F`)
// ============================================================================

#[derive(Clone, Copy)]
pub(crate) enum Int8GemmScalars {
    I32 { alpha: i32, beta: i32 },
    F32 { alpha: f32, beta: f32 },
}

#[allow(clippy::too_many_arguments)]
fn validate_int8_gemm_dims(
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    lda: c_int,
    ldb: c_int,
    ldc: c_int,
    batch_count: c_int,
) -> Result<bool, CublasStatusT> {
    if !valid_int8_op(transa)
        || !valid_int8_op(transb)
        || m < 0
        || n < 0
        || k < 0
        || lda <= 0
        || ldb <= 0
        || ldc <= 0
        || batch_count < 0
    {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    if m == 0 || n == 0 || batch_count == 0 {
        return Ok(false);
    }
    let min_lda = if matches!(transa, CublasOperationT::CUBLAS_OP_N) {
        m
    } else {
        k
    }
    .max(1);
    let min_ldb = if matches!(transb, CublasOperationT::CUBLAS_OP_N) {
        k
    } else {
        n
    }
    .max(1);
    if ldc < m.max(1) || (k > 0 && (lda < min_lda || ldb < min_ldb)) {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_int8_dp4a_kernel(
    stream: CudaStreamT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    scalars: Int8GemmScalars,
    a_ptr: CUdeviceptr,
    lda: c_int,
    stride_a: c_longlong,
    b_ptr: CUdeviceptr,
    ldb: c_int,
    stride_b: c_longlong,
    c_ptr: CUdeviceptr,
    ldc: c_int,
    stride_c: c_longlong,
    batch_count: c_int,
    indirect: bool,
) -> Result<(), CublasStatusT> {
    let api = resolve_cuda_api()?;
    let fn_i8 = load_aten_group_b_module(api)?.fn_gemm_i8_dp4a;
    let mut m_v = m as u32;
    let mut n_v = n as u32;
    let mut k_v = k as u32;
    let mut lda_v = lda as u32;
    let mut ldb_v = ldb as u32;
    let mut ldc_v = ldc as u32;
    let mut sa_v = stride_a as u64;
    let mut sb_v = stride_b as u64;
    let mut sc_v = stride_c as u64;
    let mut ta_v = u32::from(!matches!(transa, CublasOperationT::CUBLAS_OP_N));
    let mut tb_v = u32::from(!matches!(transb, CublasOperationT::CUBLAS_OP_N));
    let (mut ai_v, mut bi_v, mut af_v, mut bf_v, mut out_f32_v) = match scalars {
        Int8GemmScalars::I32 { alpha, beta } => (alpha, beta, 0.0f32, 0.0f32, 0u32),
        Int8GemmScalars::F32 { alpha, beta } => (0i32, 0i32, alpha, beta, 1u32),
    };
    let mut ind_v = u32::from(indirect);
    let gx = m_v.div_ceil(32);
    let gy = n_v.div_ceil(32);
    let mut done: c_int = 0;
    while done < batch_count {
        let chunk = (batch_count - done).min(MAX_GRID_Z);
        let (mut d_a, mut d_b, mut d_c) = if indirect {
            let off = (done as u64) * 8;
            (
                a_ptr.wrapping_add(off),
                b_ptr.wrapping_add(off),
                c_ptr.wrapping_add(off),
            )
        } else {
            (
                a_ptr.wrapping_add(((done as i64).wrapping_mul(stride_a)) as u64),
                b_ptr.wrapping_add(((done as i64).wrapping_mul(stride_b)) as u64),
                c_ptr.wrapping_add(((done as i64).wrapping_mul(stride_c).wrapping_mul(4)) as u64),
            )
        };
        let mut params: [*mut c_void; 20] = [
            (&mut d_a as *mut CUdeviceptr).cast(),
            (&mut d_b as *mut CUdeviceptr).cast(),
            (&mut d_c as *mut CUdeviceptr).cast(),
            (&mut m_v as *mut u32).cast(),
            (&mut n_v as *mut u32).cast(),
            (&mut k_v as *mut u32).cast(),
            (&mut lda_v as *mut u32).cast(),
            (&mut ldb_v as *mut u32).cast(),
            (&mut ldc_v as *mut u32).cast(),
            (&mut sa_v as *mut u64).cast(),
            (&mut sb_v as *mut u64).cast(),
            (&mut sc_v as *mut u64).cast(),
            (&mut ta_v as *mut u32).cast(),
            (&mut tb_v as *mut u32).cast(),
            (&mut ai_v as *mut i32).cast(),
            (&mut bi_v as *mut i32).cast(),
            (&mut af_v as *mut f32).cast(),
            (&mut bf_v as *mut f32).cast(),
            (&mut out_f32_v as *mut u32).cast(),
            (&mut ind_v as *mut u32).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_i8 as CUfunction,
            gx,
            gy,
            chunk as u32,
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
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_strided_batched_i8(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    a: *const c_void,
    lda: c_int,
    stride_a: c_longlong,
    b: *const c_void,
    ldb: c_int,
    stride_b: c_longlong,
    beta: *const c_void,
    c: *mut c_void,
    ldc: c_int,
    stride_c: c_longlong,
    batch_count: c_int,
    out_is_f32: bool,
) -> Result<(), CublasStatusT> {
    let sctx = ScalarContext::for_handle(handle)?;
    if alpha.is_null() || beta.is_null() {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    let scalars = if out_is_f32 {
        let [av, bv] = sctx.read([alpha.cast::<f32>(), beta.cast::<f32>()])?;
        Int8GemmScalars::F32 {
            alpha: av,
            beta: bv,
        }
    } else {
        let [av, bv] = sctx.read([alpha.cast::<i32>(), beta.cast::<i32>()])?;
        Int8GemmScalars::I32 {
            alpha: av,
            beta: bv,
        }
    };
    if !validate_int8_gemm_dims(transa, transb, m, n, k, lda, ldb, ldc, batch_count)? {
        return Ok(());
    }
    if c.is_null() || (k > 0 && (a.is_null() || b.is_null())) {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    launch_int8_dp4a_kernel(
        sctx.stream,
        transa,
        transb,
        m,
        n,
        k,
        scalars,
        a as CUdeviceptr,
        lda,
        stride_a,
        b as CUdeviceptr,
        ldb,
        stride_b,
        c as CUdeviceptr,
        ldc,
        stride_c,
        batch_count,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_batched_i8(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    a_array: *const *const c_void,
    lda: c_int,
    b_array: *const *const c_void,
    ldb: c_int,
    beta: *const c_void,
    c_array: *const *mut c_void,
    ldc: c_int,
    batch_count: c_int,
    out_is_f32: bool,
) -> Result<(), CublasStatusT> {
    let sctx = ScalarContext::for_handle(handle)?;
    if alpha.is_null() || beta.is_null() {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    let scalars = if out_is_f32 {
        let [av, bv] = sctx.read([alpha.cast::<f32>(), beta.cast::<f32>()])?;
        Int8GemmScalars::F32 {
            alpha: av,
            beta: bv,
        }
    } else {
        let [av, bv] = sctx.read([alpha.cast::<i32>(), beta.cast::<i32>()])?;
        Int8GemmScalars::I32 {
            alpha: av,
            beta: bv,
        }
    };
    if !validate_int8_gemm_dims(transa, transb, m, n, k, lda, ldb, ldc, batch_count)? {
        return Ok(());
    }
    match classify_batched_pointer_arrays(a_array, b_array, c_array, k, batch_count)? {
        BatchedPtrArrayLocation::Device => launch_int8_dp4a_kernel(
            sctx.stream,
            transa,
            transb,
            m,
            n,
            k,
            scalars,
            a_array as CUdeviceptr,
            lda,
            0,
            b_array as CUdeviceptr,
            ldb,
            0,
            c_array as CUdeviceptr,
            ldc,
            0,
            batch_count,
            true,
        ),
        BatchedPtrArrayLocation::Host {
            a_ptrs,
            b_ptrs,
            c_ptrs,
        } => {
            for i in 0..(batch_count as usize) {
                if c_ptrs[i].is_null() || (k > 0 && (a_ptrs[i].is_null() || b_ptrs[i].is_null())) {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
                launch_int8_dp4a_kernel(
                    sctx.stream,
                    transa,
                    transb,
                    m,
                    n,
                    k,
                    scalars,
                    a_ptrs[i] as CUdeviceptr,
                    lda,
                    0,
                    b_ptrs[i] as CUdeviceptr,
                    ldb,
                    0,
                    c_ptrs[i] as CUdeviceptr,
                    ldc,
                    0,
                    1,
                    false,
                )?;
            }
            Ok(())
        }
    }
}

// ============================================================================
// Complete ILP64 `_64` cuBLAS GEMM Family (Single, Batched, StridedBatched)
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasSgemm_v2_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_float,
    A: *const c_float,
    lda: i64,
    B: *const c_float,
    ldb: i64,
    beta: *const c_float,
    C: *mut c_float,
    ldc: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
        );
        let rc = crate::cublasSgemm_v2(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, B, ldb32, beta, C, ldc32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemm_v2_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_double,
    A: *const c_double,
    lda: i64,
    B: *const c_double,
    ldb: i64,
    beta: *const c_double,
    C: *mut c_double,
    ldc: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
        );
        let rc = cublasDgemm_v2(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, B, ldb32, beta, C, ldc32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasCgemm_v2_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const CuComplex,
    A: *const CuComplex,
    lda: i64,
    B: *const CuComplex,
    ldb: i64,
    beta: *const CuComplex,
    C: *mut CuComplex,
    ldc: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
        );
        let rc = cublasCgemm_v2(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, B, ldb32, beta, C, ldc32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasZgemm_v2_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const CuDoubleComplex,
    A: *const CuDoubleComplex,
    lda: i64,
    B: *const CuDoubleComplex,
    ldb: i64,
    beta: *const CuDoubleComplex,
    C: *mut CuDoubleComplex,
    ldc: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
        );
        let rc = cublasZgemm_v2(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, B, ldb32, beta, C, ldc32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasHgemm_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_void,
    A: *const c_void,
    lda: i64,
    B: *const c_void,
    ldb: i64,
    beta: *const c_void,
    C: *mut c_void,
    ldc: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
        );
        let rc = crate::cublasHgemm(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, B, ldb32, beta, C, ldc32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasGemmEx_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_void,
    A: *const c_void,
    Atype: CudaDataTypeT,
    lda: i64,
    B: *const c_void,
    Btype: CudaDataTypeT,
    ldb: i64,
    beta: *const c_void,
    C: *mut c_void,
    Ctype: CudaDataTypeT,
    ldc: i64,
    computeType: CublasComputeTypeT,
    algo: CublasGemmAlgoT,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
        );
        let rc = crate::cublasGemmEx(
            handle,
            transa,
            transb,
            m32,
            n32,
            k32,
            alpha,
            A,
            Atype,
            lda32,
            B,
            Btype,
            ldb32,
            beta,
            C,
            Ctype,
            ldc32,
            computeType,
            algo,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasSgemmBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_float,
    Aarray: *const *const c_float,
    lda: i64,
    Barray: *const *const c_float,
    ldb: i64,
    beta: *const c_float,
    Carray: *const *mut c_float,
    ldc: i64,
    batchCount: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = crate::cublasSgemmBatched(
            handle, transa, transb, m32, n32, k32, alpha, Aarray, lda32, Barray, ldb32, beta,
            Carray, ldc32, b32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasCgemmBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const CuComplex,
    Aarray: *const *const CuComplex,
    lda: i64,
    Barray: *const *const CuComplex,
    ldb: i64,
    beta: *const CuComplex,
    Carray: *const *mut CuComplex,
    ldc: i64,
    batchCount: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = cublasCgemmBatched(
            handle, transa, transb, m32, n32, k32, alpha, Aarray, lda32, Barray, ldb32, beta,
            Carray, ldc32, b32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasZgemmBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const CuDoubleComplex,
    Aarray: *const *const CuDoubleComplex,
    lda: i64,
    Barray: *const *const CuDoubleComplex,
    ldb: i64,
    beta: *const CuDoubleComplex,
    Carray: *const *mut CuDoubleComplex,
    ldc: i64,
    batchCount: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = cublasZgemmBatched(
            handle, transa, transb, m32, n32, k32, alpha, Aarray, lda32, Barray, ldb32, beta,
            Carray, ldc32, b32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasHgemmBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_void,
    Aarray: *const *const c_void,
    lda: i64,
    Barray: *const *const c_void,
    ldb: i64,
    beta: *const c_void,
    Carray: *const *mut c_void,
    ldc: i64,
    batchCount: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = crate::cublasHgemmBatched(
            handle, transa, transb, m32, n32, k32, alpha, Aarray, lda32, Barray, ldb32, beta,
            Carray, ldc32, b32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasGemmBatchedEx_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_void,
    Aarray: *const *const c_void,
    Atype: CudaDataTypeT,
    lda: i64,
    Barray: *const *const c_void,
    Btype: CudaDataTypeT,
    ldb: i64,
    beta: *const c_void,
    Carray: *const *mut c_void,
    Ctype: CudaDataTypeT,
    ldc: i64,
    batchCount: i64,
    computeType: CublasComputeTypeT,
    algo: CublasGemmAlgoT,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = crate::cublasGemmBatchedEx(
            handle,
            transa,
            transb,
            m32,
            n32,
            k32,
            alpha,
            Aarray,
            Atype,
            lda32,
            Barray,
            Btype,
            ldb32,
            beta,
            Carray,
            Ctype,
            ldc32,
            b32,
            computeType,
            algo,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasSgemmStridedBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_float,
    A: *const c_float,
    lda: i64,
    strideA: c_longlong,
    B: *const c_float,
    ldb: i64,
    strideB: c_longlong,
    beta: *const c_float,
    C: *mut c_float,
    ldc: i64,
    strideC: c_longlong,
    batchCount: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = crate::cublasSgemmStridedBatched(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, strideA, B, ldb32, strideB,
            beta, C, ldc32, strideC, b32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemmStridedBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_double,
    A: *const c_double,
    lda: i64,
    strideA: c_longlong,
    B: *const c_double,
    ldb: i64,
    strideB: c_longlong,
    beta: *const c_double,
    C: *mut c_double,
    ldc: i64,
    strideC: c_longlong,
    batchCount: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = cublasDgemmStridedBatched(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, strideA, B, ldb32, strideB,
            beta, C, ldc32, strideC, b32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasCgemmStridedBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const CuComplex,
    A: *const CuComplex,
    lda: i64,
    strideA: c_longlong,
    B: *const CuComplex,
    ldb: i64,
    strideB: c_longlong,
    beta: *const CuComplex,
    C: *mut CuComplex,
    ldc: i64,
    strideC: c_longlong,
    batchCount: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = cublasCgemmStridedBatched(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, strideA, B, ldb32, strideB,
            beta, C, ldc32, strideC, b32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasZgemmStridedBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const CuDoubleComplex,
    A: *const CuDoubleComplex,
    lda: i64,
    strideA: c_longlong,
    B: *const CuDoubleComplex,
    ldb: i64,
    strideB: c_longlong,
    beta: *const CuDoubleComplex,
    C: *mut CuDoubleComplex,
    ldc: i64,
    strideC: c_longlong,
    batchCount: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = cublasZgemmStridedBatched(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, strideA, B, ldb32, strideB,
            beta, C, ldc32, strideC, b32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasHgemmStridedBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_void,
    A: *const c_void,
    lda: i64,
    strideA: c_longlong,
    B: *const c_void,
    ldb: i64,
    strideB: c_longlong,
    beta: *const c_void,
    C: *mut c_void,
    ldc: i64,
    strideC: c_longlong,
    batchCount: i64,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = crate::cublasHgemmStridedBatched(
            handle, transa, transb, m32, n32, k32, alpha, A, lda32, strideA, B, ldb32, strideB,
            beta, C, ldc32, strideC, b32,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasGemmStridedBatchedEx_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_void,
    A: *const c_void,
    Atype: CudaDataTypeT,
    lda: i64,
    strideA: c_longlong,
    B: *const c_void,
    Btype: CudaDataTypeT,
    ldb: i64,
    strideB: c_longlong,
    beta: *const c_void,
    C: *mut c_void,
    Ctype: CudaDataTypeT,
    ldc: i64,
    strideC: c_longlong,
    batchCount: i64,
    computeType: CublasComputeTypeT,
    algo: CublasGemmAlgoT,
) -> CublasStatusT {
    blas_try(|| {
        let (m32, n32, k32, lda32, ldb32, ldc32, b32) = (
            i64_to_c_int(m)?,
            i64_to_c_int(n)?,
            i64_to_c_int(k)?,
            i64_to_c_int(lda)?,
            i64_to_c_int(ldb)?,
            i64_to_c_int(ldc)?,
            i64_to_c_int(batchCount)?,
        );
        let rc = crate::cublasGemmStridedBatchedEx(
            handle,
            transa,
            transb,
            m32,
            n32,
            k32,
            alpha,
            A,
            Atype,
            lda32,
            strideA,
            B,
            Btype,
            ldb32,
            strideB,
            beta,
            C,
            Ctype,
            ldc32,
            strideC,
            b32,
            computeType,
            algo,
        );
        if rc == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemv_v2(
    handle: CublasHandleT,
    trans: CublasOperationT,
    m: c_int,
    n: c_int,
    alpha: *const c_double,
    A: *const c_double,
    lda: c_int,
    x: *const c_double,
    incx: c_int,
    beta: *const c_double,
    y: *mut c_double,
    incy: c_int,
) -> CublasStatusT {
    if incx == 1 && incy == 1 {
        let (out_len, in_len) = if matches!(trans, CublasOperationT::CUBLAS_OP_N) {
            (m, n)
        } else {
            (n, m)
        };
        return cublasDgemm_v2(
            handle,
            trans,
            CublasOperationT::CUBLAS_OP_N,
            out_len,
            1,
            in_len,
            alpha,
            A,
            lda,
            x,
            in_len.max(1),
            beta,
            y,
            out_len.max(1),
        );
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cublasSaxpy_v2(
    handle: CublasHandleT,
    n: c_int,
    alpha: *const c_float,
    x: *const c_float,
    incx: c_int,
    y: *mut c_float,
    incy: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            return Ok(());
        }
        if x.is_null() || y.is_null() || incx == 0 || incy == 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_axpy = load_extra_blas_module(api)?.fn_axpy_f32;
        let (sx, dx) = start_and_step_bytes(n, incx, 4);
        let (sy, dy) = start_and_step_bytes(n, incy, 4);
        let mut n_v = n as u32;
        let [mut a_v] = scalars.read([alpha])?;
        let mut xp = x as u64;
        let mut sx_v = sx;
        let mut dx_v = dx;
        let mut yp = y as u64;
        let mut sy_v = sy;
        let mut dy_v = dy;
        let mut params: [*mut c_void; 8] = [
            (&mut n_v as *mut u32).cast(),
            (&mut a_v as *mut f32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut sx_v as *mut u64).cast(),
            (&mut dx_v as *mut u64).cast(),
            (&mut yp as *mut u64).cast(),
            (&mut sy_v as *mut u64).cast(),
            (&mut dy_v as *mut u64).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_axpy as CUfunction,
            n_v.div_ceil(256),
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

#[no_mangle]
pub extern "C" fn cublasSscal_v2(
    handle: CublasHandleT,
    n: c_int,
    alpha: *const c_float,
    x: *mut c_float,
    incx: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            return Ok(());
        }
        if x.is_null() || incx == 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_scal = load_extra_blas_module(api)?.fn_scal_f32;
        let (sx, dx) = start_and_step_bytes(n, incx, 4);
        let mut n_v = n as u32;
        let [mut a_v] = scalars.read([alpha])?;
        let mut xp = x as u64;
        let mut sx_v = sx;
        let mut dx_v = dx;
        let mut params: [*mut c_void; 5] = [
            (&mut n_v as *mut u32).cast(),
            (&mut a_v as *mut f32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut sx_v as *mut u64).cast(),
            (&mut dx_v as *mut u64).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_scal as CUfunction,
            n_v.div_ceil(256),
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

#[no_mangle]
pub extern "C" fn cublasScopy_v2(
    handle: CublasHandleT,
    n: c_int,
    x: *const c_float,
    incx: c_int,
    y: *mut c_float,
    incy: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if n <= 0 {
            return Ok(());
        }
        if x.is_null() || y.is_null() || incx == 0 || incy == 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_copy = load_extra_blas_module(api)?.fn_copy_f32;
        let (sx, dx) = start_and_step_bytes(n, incx, 4);
        let (sy, dy) = start_and_step_bytes(n, incy, 4);
        let mut n_v = n as u32;
        let mut xp = x as u64;
        let mut sx_v = sx;
        let mut dx_v = dx;
        let mut yp = y as u64;
        let mut sy_v = sy;
        let mut dy_v = dy;
        let mut params: [*mut c_void; 7] = [
            (&mut n_v as *mut u32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut sx_v as *mut u64).cast(),
            (&mut dx_v as *mut u64).cast(),
            (&mut yp as *mut u64).cast(),
            (&mut sy_v as *mut u64).cast(),
            (&mut dy_v as *mut u64).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_copy as CUfunction,
            n_v.div_ceil(256),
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

#[repr(u32)]
enum Reduction {
    Dot = 0,
    Norm = 1,
    Asum = 2,
}

fn device_reduction(
    stream: CudaStreamT,
    op: Reduction,
    n: c_int,
    (x, incx): (*const f32, c_int),
    (y, incy): (*const f32, c_int),
    result: *mut f32,
) -> Result<(), CublasStatusT> {
    crate::scalar_memory_type(result.cast())?;
    if n > 0 && (x.is_null() || y.is_null() || incx == 0 || incy == 0) {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    let api = resolve_cuda_api()?;
    let kernel = load_extra_blas_module(api)?.fn_reduce_f32;
    let (sx, dx) = start_and_step_bytes(n, incx, 4);
    let (sy, dy) = start_and_step_bytes(n, incy, 4);
    let mut args = [x as u64 + sx, dx, y as u64 + sy, dy, result as u64];
    let mut count = n.max(0) as u32;
    let mut kind = op as u32;
    let [xp, xs, yp, ys, out] = args.each_mut().map(|v| std::ptr::from_mut(v).cast());
    let mut params = [
        xp,
        xs,
        yp,
        ys,
        out,
        std::ptr::from_mut(&mut count).cast(),
        std::ptr::from_mut(&mut kind).cast(),
    ];
    let rc = (api.cu_launch_kernel)(
        kernel as CUfunction,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        stream,
        params.as_mut_ptr(),
        core::ptr::null_mut(),
    );
    if rc != CUDA_SUCCESS {
        return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
    }
    Ok(())
}

fn read_strided_f32_vec(
    ptr: *const c_float,
    n: c_int,
    inc: c_int,
) -> Result<Vec<f32>, CublasStatusT> {
    if n <= 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() || inc == 0 {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    let ext = resolve_extended_cuda_api();
    let dtoh = ext
        .cu_memcpy_dtoh
        .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED)?;
    let abs_inc = inc.unsigned_abs() as usize;
    let span = ((n as usize - 1) * abs_inc) + 1;
    let mut raw = vec![0.0f32; span];
    if dtoh(raw.as_mut_ptr().cast(), ptr as CUdeviceptr, span * 4) != CUDA_SUCCESS {
        return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
    }
    if inc == 1 {
        return Ok(raw);
    }
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..(n as usize) {
        let idx = if inc > 0 {
            i * abs_inc
        } else {
            (n as usize - 1 - i) * abs_inc
        };
        out.push(raw[idx]);
    }
    Ok(out)
}

#[no_mangle]
pub extern "C" fn cublasSdot_v2(
    handle: CublasHandleT,
    n: c_int,
    x: *const c_float,
    incx: c_int,
    y: *const c_float,
    incy: c_int,
    result: *mut c_float,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        if scalars.device {
            return device_reduction(
                scalars.stream,
                Reduction::Dot,
                n,
                (x, incx),
                (y, incy),
                result,
            );
        }
        if result.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            unsafe {
                *result = 0.0;
            }
            return Ok(());
        }
        let vx = read_strided_f32_vec(x, n, incx)?;
        let vy = read_strided_f32_vec(y, n, incy)?;
        let sum: f64 = vx
            .iter()
            .zip(vy.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        unsafe {
            *result = sum as f32;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasSnrm2_v2(
    handle: CublasHandleT,
    n: c_int,
    x: *const c_float,
    incx: c_int,
    result: *mut c_float,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        if scalars.device {
            return device_reduction(
                scalars.stream,
                Reduction::Norm,
                n,
                (x, incx),
                (x, incx),
                result,
            );
        }
        if result.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            unsafe {
                *result = 0.0;
            }
            return Ok(());
        }
        let vx = read_strided_f32_vec(x, n, incx)?;
        let ss: f64 = vx.iter().map(|&a| f64::from(a) * f64::from(a)).sum();
        unsafe {
            *result = ss.sqrt() as f32;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasSasum_v2(
    handle: CublasHandleT,
    n: c_int,
    x: *const c_float,
    incx: c_int,
    result: *mut c_float,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        if scalars.device {
            return device_reduction(
                scalars.stream,
                Reduction::Asum,
                n,
                (x, incx),
                (x, incx),
                result,
            );
        }
        if result.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            unsafe {
                *result = 0.0;
            }
            return Ok(());
        }
        let vx = read_strided_f32_vec(x, n, incx)?;
        let sum: f64 = vx.iter().map(|&a| f64::from(a).abs()).sum();
        unsafe {
            *result = sum as f32;
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasSetVectorAsync(
    n: c_int,
    elemSize: c_int,
    from: *const c_void,
    incx: c_int,
    to: *mut c_void,
    incy: c_int,
    _stream: CudaStreamT,
) -> CublasStatusT {
    if n <= 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    if incx == 1 && incy == 1 && elemSize > 0 && !from.is_null() && !to.is_null() {
        let Some(htod) = resolve_extended_cuda_api().cu_memcpy_htod else {
            return CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED;
        };
        if htod(to as CUdeviceptr, from, (n as usize) * (elemSize as usize)) == CUDA_SUCCESS {
            return CublasStatusT::CUBLAS_STATUS_SUCCESS;
        }
        return CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasGetVectorAsync(
    n: c_int,
    elemSize: c_int,
    from: *const c_void,
    incx: c_int,
    to: *mut c_void,
    incy: c_int,
    _stream: CudaStreamT,
) -> CublasStatusT {
    if n <= 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    if incx == 1 && incy == 1 && elemSize > 0 && !from.is_null() && !to.is_null() {
        let Some(dtoh) = resolve_extended_cuda_api().cu_memcpy_dtoh else {
            return CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED;
        };
        if dtoh(to, from as CUdeviceptr, (n as usize) * (elemSize as usize)) == CUDA_SUCCESS {
            return CublasStatusT::CUBLAS_STATUS_SUCCESS;
        }
        return CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasSetMatrixAsync(
    rows: c_int,
    cols: c_int,
    elemSize: c_int,
    A: *const c_void,
    lda: c_int,
    B: *mut c_void,
    ldb: c_int,
    _stream: CudaStreamT,
) -> CublasStatusT {
    if rows <= 0 || cols <= 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    if lda == rows && ldb == rows && elemSize > 0 && !A.is_null() && !B.is_null() {
        let Some(htod) = resolve_extended_cuda_api().cu_memcpy_htod else {
            return CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED;
        };
        let bytes = (rows as usize) * (cols as usize) * (elemSize as usize);
        if htod(B as CUdeviceptr, A, bytes) == CUDA_SUCCESS {
            return CublasStatusT::CUBLAS_STATUS_SUCCESS;
        }
        return CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasGetMatrixAsync(
    rows: c_int,
    cols: c_int,
    elemSize: c_int,
    A: *const c_void,
    lda: c_int,
    B: *mut c_void,
    ldb: c_int,
    _stream: CudaStreamT,
) -> CublasStatusT {
    if rows <= 0 || cols <= 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    if lda == rows && ldb == rows && elemSize > 0 && !A.is_null() && !B.is_null() {
        let Some(dtoh) = resolve_extended_cuda_api().cu_memcpy_dtoh else {
            return CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED;
        };
        let bytes = (rows as usize) * (cols as usize) * (elemSize as usize);
        if dtoh(B, A as CUdeviceptr, bytes) == CUDA_SUCCESS {
            return CublasStatusT::CUBLAS_STATUS_SUCCESS;
        }
        return CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

// ============================================================================
// Clean-room `cublasXt` multi-GPU / host-staging C-ABI (`libcublas` & `libnvblas`)
// ============================================================================

pub type CublasXtHandleT = *mut c_void;

struct CublasXtState {
    inner_handle: usize,
    devices: Vec<c_int>,
    block_dim: c_int,
    cpu_ratio: f32,
    pinning_mode: c_uint,
}

static XT_HANDLES: OnceLock<Mutex<(usize, HashMap<usize, CublasXtState>)>> = OnceLock::new();

fn xt_registry() -> &'static Mutex<(usize, HashMap<usize, CublasXtState>)> {
    XT_HANDLES.get_or_init(|| Mutex::new((0x7001, HashMap::new())))
}

#[no_mangle]
pub extern "C" fn cublasXtCreate(handle: *mut CublasXtHandleT) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut inner: CublasHandleT = core::ptr::null_mut();
        let st = crate::cublasCreate_v2(&mut inner);
        if st != CublasStatusT::CUBLAS_STATUS_SUCCESS {
            return Err(st);
        }
        let mut reg = xt_registry().lock().unwrap_or_else(|e| e.into_inner());
        let id = reg.0;
        reg.0 = reg.0.wrapping_add(1).max(0x7001);
        reg.1.insert(
            id,
            CublasXtState {
                inner_handle: inner as usize,
                devices: vec![0],
                block_dim: 2048,
                cpu_ratio: 0.0,
                pinning_mode: 0,
            },
        );
        unsafe {
            *handle = id as CublasXtHandleT;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasXtDestroy(handle: CublasXtHandleT) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let state = {
            let mut reg = xt_registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.1.remove(&(handle as usize))
        };
        let Some(st) = state else {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        };
        let _ = crate::cublasDestroy_v2(st.inner_handle as CublasHandleT);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasXtMaxBoards(nbGpuBoards: *mut c_int) -> CublasStatusT {
    if nbGpuBoards.is_null() {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    unsafe {
        *nbGpuBoards = 8;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasXtGetNumBoards(
    nbDevices: c_int,
    deviceId: *mut c_int,
    nbBoards: *mut c_int,
) -> CublasStatusT {
    if nbDevices <= 0 || deviceId.is_null() || nbBoards.is_null() {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    unsafe {
        *nbBoards = nbDevices;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasXtDeviceSelect(
    handle: CublasXtHandleT,
    nbDevices: c_int,
    deviceId: *mut c_int,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if nbDevices <= 0 || deviceId.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let devs = unsafe { core::slice::from_raw_parts(deviceId, nbDevices as usize) }.to_vec();
        if devs.iter().any(|&d| d < 0) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut reg = xt_registry().lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = reg.1.get_mut(&(handle as usize)) else {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        };
        st.devices = devs;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasXtSetBlockDim(handle: CublasXtHandleT, blockDim: c_int) -> CublasStatusT {
    if handle.is_null() {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if blockDim <= 0 {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    let mut reg = xt_registry().lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = reg.1.get_mut(&(handle as usize)) else {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    };
    st.block_dim = blockDim;
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasXtGetBlockDim(
    handle: CublasXtHandleT,
    blockDim: *mut c_int,
) -> CublasStatusT {
    if handle.is_null() {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if blockDim.is_null() {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    let reg = xt_registry().lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = reg.1.get(&(handle as usize)) else {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    };
    unsafe {
        *blockDim = st.block_dim;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasXtSetCpuRoutine(
    handle: CublasXtHandleT,
    _blasOp: c_int,
    _type_: c_int,
    _blasFun: *mut c_void,
) -> CublasStatusT {
    if handle.is_null() {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let reg = xt_registry().lock().unwrap_or_else(|e| e.into_inner());
    if !reg.1.contains_key(&(handle as usize)) {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasXtSetCpuRatio(
    handle: CublasXtHandleT,
    _blasOp: c_int,
    _type_: c_int,
    ratio: f32,
) -> CublasStatusT {
    if handle.is_null() {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if !(0.0..=1.0).contains(&ratio) {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    let mut reg = xt_registry().lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = reg.1.get_mut(&(handle as usize)) else {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    };
    st.cpu_ratio = ratio;
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasXtSetPinningMemMode(
    handle: CublasXtHandleT,
    mode: c_uint,
) -> CublasStatusT {
    if handle.is_null() {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let mut reg = xt_registry().lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = reg.1.get_mut(&(handle as usize)) else {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    };
    st.pinning_mode = mode;
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn run_xt_gemm_staged<T: Copy>(
    handle: CublasXtHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: usize,
    n: usize,
    k: usize,
    alpha: *const T,
    a_host: *const T,
    lda: usize,
    b_host: *const T,
    ldb: usize,
    beta: *const T,
    c_host: *mut T,
    ldc: usize,
    gemm_fn: extern "C" fn(
        CublasHandleT,
        CublasOperationT,
        CublasOperationT,
        c_int,
        c_int,
        c_int,
        *const T,
        *const T,
        c_int,
        *const T,
        c_int,
        *const T,
        *mut T,
        c_int,
    ) -> CublasStatusT,
) -> CublasStatusT {
    let (inner, dev) = {
        let reg = xt_registry().lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = reg.1.get(&(handle as usize)) else {
            return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (
            st.inner_handle as CublasHandleT,
            st.devices.first().copied().unwrap_or(0),
        )
    };
    if alpha.is_null() || beta.is_null() || a_host.is_null() || b_host.is_null() || c_host.is_null()
    {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    if m == 0 || n == 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    let Ok(m_i) = c_int::try_from(m) else {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    };
    let Ok(n_i) = c_int::try_from(n) else {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    };
    let Ok(k_i) = c_int::try_from(k) else {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    };
    let Ok(lda_i) = c_int::try_from(lda) else {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    };
    let Ok(ldb_i) = c_int::try_from(ldb) else {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    };
    let Ok(ldc_i) = c_int::try_from(ldc) else {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    };
    if let Ok(cuda) = resolve_cuda_api() {
        let _ = (cuda.cuda_set_device)(dev);
    }
    let ext = resolve_extended_cuda_api();
    let (Some(alloc), Some(free), Some(htod), Some(dtoh)) = (
        ext.cu_mem_alloc,
        ext.cu_mem_free,
        ext.cu_memcpy_htod,
        ext.cu_memcpy_dtoh,
    ) else {
        return gemm_fn(
            inner, transa, transb, m_i, n_i, k_i, alpha, a_host, lda_i, b_host, ldb_i, beta,
            c_host, ldc_i,
        );
    };
    let cols_a = if transa == CublasOperationT::CUBLAS_OP_N { k } else { m };
    let cols_b = if transb == CublasOperationT::CUBLAS_OP_N { n } else { k };
    let elem = core::mem::size_of::<T>();
    let bytes_a = lda.saturating_mul(cols_a.max(1)).saturating_mul(elem).max(elem);
    let bytes_b = ldb.saturating_mul(cols_b.max(1)).saturating_mul(elem).max(elem);
    let bytes_c = ldc.saturating_mul(n.max(1)).saturating_mul(elem).max(elem);
    let (mut d_a, mut d_b, mut d_c) = (0u64, 0u64, 0u64);
    if alloc(&mut d_a, bytes_a) != CUDA_SUCCESS {
        return CublasStatusT::CUBLAS_STATUS_ALLOC_FAILED;
    }
    if alloc(&mut d_b, bytes_b) != CUDA_SUCCESS {
        let _ = free(d_a);
        return CublasStatusT::CUBLAS_STATUS_ALLOC_FAILED;
    }
    if alloc(&mut d_c, bytes_c) != CUDA_SUCCESS {
        let _ = free(d_b);
        let _ = free(d_a);
        return CublasStatusT::CUBLAS_STATUS_ALLOC_FAILED;
    }
    let copy_in_ok = (k == 0
        || (htod(d_a, a_host.cast(), bytes_a) == CUDA_SUCCESS
            && htod(d_b, b_host.cast(), bytes_b) == CUDA_SUCCESS))
        && htod(d_c, c_host.cast(), bytes_c) == CUDA_SUCCESS;
    let status = if copy_in_ok {
        let st = gemm_fn(
            inner,
            transa,
            transb,
            m_i,
            n_i,
            k_i,
            alpha,
            d_a as *const T,
            lda_i,
            d_b as *const T,
            ldb_i,
            beta,
            d_c as *mut T,
            ldc_i,
        );
        if st == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            if dtoh(c_host.cast(), d_c, bytes_c) == CUDA_SUCCESS {
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            } else {
                CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED
            }
        } else {
            st
        }
    } else {
        // Fallback if caller passed device pointers directly to cublasXt*gemm.
        gemm_fn(
            inner, transa, transb, m_i, n_i, k_i, alpha, a_host, lda_i, b_host, ldb_i, beta,
            c_host, ldc_i,
        )
    };
    let _ = free(d_c);
    let _ = free(d_b);
    let _ = free(d_a);
    status
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasXtSgemm(
    handle: CublasXtHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: usize,
    n: usize,
    k: usize,
    alpha: *const c_float,
    A: *const c_float,
    lda: usize,
    B: *const c_float,
    ldb: usize,
    beta: *const c_float,
    C: *mut c_float,
    ldc: usize,
) -> CublasStatusT {
    blas_try(|| {
        let st = run_xt_gemm_staged(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha,
            A,
            lda,
            B,
            ldb,
            beta,
            C,
            ldc,
            crate::cublasSgemm_v2,
        );
        if st == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(st)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasXtDgemm(
    handle: CublasXtHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: usize,
    n: usize,
    k: usize,
    alpha: *const c_double,
    A: *const c_double,
    lda: usize,
    B: *const c_double,
    ldb: usize,
    beta: *const c_double,
    C: *mut c_double,
    ldc: usize,
) -> CublasStatusT {
    blas_try(|| {
        let st = run_xt_gemm_staged(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha,
            A,
            lda,
            B,
            ldb,
            beta,
            C,
            ldc,
            cublasDgemm_v2,
        );
        if st == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(st)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasXtCgemm(
    handle: CublasXtHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: usize,
    n: usize,
    k: usize,
    alpha: *const CuComplex,
    A: *const CuComplex,
    lda: usize,
    B: *const CuComplex,
    ldb: usize,
    beta: *const CuComplex,
    C: *mut CuComplex,
    ldc: usize,
) -> CublasStatusT {
    blas_try(|| {
        let st = run_xt_gemm_staged(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha,
            A,
            lda,
            B,
            ldb,
            beta,
            C,
            ldc,
            cublasCgemm_v2,
        );
        if st == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(st)
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasXtZgemm(
    handle: CublasXtHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: usize,
    n: usize,
    k: usize,
    alpha: *const CuDoubleComplex,
    A: *const CuDoubleComplex,
    lda: usize,
    B: *const CuDoubleComplex,
    ldb: usize,
    beta: *const CuDoubleComplex,
    C: *mut CuDoubleComplex,
    ldc: usize,
) -> CublasStatusT {
    blas_try(|| {
        let st = run_xt_gemm_staged(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha,
            A,
            lda,
            B,
            ldb,
            beta,
            C,
            ldc,
            cublasZgemm_v2,
        );
        if st == CublasStatusT::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(st)
        }
    })
}

// Remaining audited complex / double / solver / legacy / cublasXt BLAS exports (ELF closure)
macro_rules! cublas_not_supported {
    ($($name:ident),* $(,)?) => {
        $(
            #[no_mangle]
            pub extern "C" fn $name() -> CublasStatusT {
                CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
            }
        )*
    };
}

cublas_not_supported!(
    cublasCaxpy_v2,
    cublasCcopy_v2,
    cublasCdotc_v2,
    cublasCdotu_v2,
    cublasCgelsBatched,
    cublasCgemv_v2,
    cublasCgeqrfBatched,
    cublasCgerc_v2,
    cublasCgeru_v2,
    cublasCgetrfBatched,
    cublasCgetrsBatched,
    cublasChemm_v2,
    cublasChemv_v2,
    cublasCher2_v2,
    cublasCher2k_v2,
    cublasCher_v2,
    cublasCherk_v2,
    cublasCrot_v2,
    cublasCrotg_v2,
    cublasCscal_v2,
    cublasCsrot_v2,
    cublasCsscal_v2,
    cublasCswap_v2,
    cublasCsymm_v2,
    cublasCsymv_v2,
    cublasCsyr2_v2,
    cublasCsyr2k_v2,
    cublasCsyr_v2,
    cublasCsyrk_v2,
    cublasCtrmm_v2,
    cublasCtrmv_v2,
    cublasCtrsmBatched,
    cublasCtrsm_v2,
    cublasCtrsv_v2,
    cublasDasum_v2,
    cublasDaxpy_v2,
    cublasDcopy_v2,
    cublasDdot_v2,
    cublasDgelsBatched,
    cublasDgeqrfBatched,
    cublasDger_v2,
    cublasDgetrfBatched,
    cublasDgetrsBatched,
    cublasDnrm2_v2,
    cublasDotEx,
    cublasDrot_v2,
    cublasDrotg_v2,
    cublasDrotm_v2,
    cublasDrotmg_v2,
    cublasDscal_v2,
    cublasDswap_v2,
    cublasDsymm_v2,
    cublasDsymv_v2,
    cublasDsyr2_v2,
    cublasDsyr2k_v2,
    cublasDsyr_v2,
    cublasDsyrk_v2,
    cublasDtrmm_v2,
    cublasDtrmv_v2,
    cublasDtrsmBatched,
    cublasDtrsm_v2,
    cublasDtrsv_v2,
    cublasDzasum_v2,
    cublasDznrm2_v2,
    cublasIcamax_v2,
    cublasIcamin_v2,
    cublasIdamax_v2,
    cublasIdamin_v2,
    cublasIsamax_v2,
    cublasIsamin_v2,
    cublasIzamax_v2,
    cublasIzamin_v2,
    cublasScasum_v2,
    cublasScnrm2_v2,
    cublasSgelsBatched,
    cublasSgeqrfBatched,
    cublasSger_v2,
    cublasSgetrfBatched,
    cublasSgetrsBatched,
    cublasSrot_v2,
    cublasSrotg_v2,
    cublasSrotm_v2,
    cublasSrotmg_v2,
    cublasSswap_v2,
    cublasSsymm_v2,
    cublasSsymv_v2,
    cublasSsyr2_v2,
    cublasSsyr2k_v2,
    cublasSsyr_v2,
    cublasSsyrk_v2,
    cublasStrmm_v2,
    cublasStrmv_v2,
    cublasStrsm_v2,
    cublasStrsv_v2,
    cublasZaxpy_v2,
    cublasZcopy_v2,
    cublasZdotc_v2,
    cublasZdotu_v2,
    cublasZdrot_v2,
    cublasZdscal_v2,
    cublasZgelsBatched,
    cublasZgemv_v2,
    cublasZgeqrfBatched,
    cublasZgerc_v2,
    cublasZgeru_v2,
    cublasZgetrfBatched,
    cublasZgetrsBatched,
    cublasZhemm_v2,
    cublasZhemv_v2,
    cublasZher2_v2,
    cublasZher2k_v2,
    cublasZher_v2,
    cublasZherk_v2,
    cublasZrot_v2,
    cublasZrotg_v2,
    cublasZscal_v2,
    cublasZswap_v2,
    cublasZsymm_v2,
    cublasZsymv_v2,
    cublasZsyr2_v2,
    cublasZsyr2k_v2,
    cublasZsyr_v2,
    cublasZsyrk_v2,
    cublasZtrmm_v2,
    cublasZtrmv_v2,
    cublasZtrsmBatched,
    cublasZtrsm_v2,
    cublasZtrsv_v2,
    cublasXtChemm,
    cublasXtCher2k,
    cublasXtCherk,
    cublasXtCherkx,
    cublasXtCsymm,
    cublasXtCsyr2k,
    cublasXtCsyrk,
    cublasXtCsyrkx,
    cublasXtCtrmm,
    cublasXtCtrsm,
    cublasXtDsymm,
    cublasXtDsyr2k,
    cublasXtDsyrk,
    cublasXtDsyrkx,
    cublasXtDtrmm,
    cublasXtDtrsm,
    cublasXtSsymm,
    cublasXtSsyr2k,
    cublasXtSsyrk,
    cublasXtSsyrkx,
    cublasXtStrmm,
    cublasXtStrsm,
    cublasXtZhemm,
    cublasXtZher2k,
    cublasXtZherk,
    cublasXtZherkx,
    cublasXtZsymm,
    cublasXtZsyr2k,
    cublasXtZsyrk,
    cublasXtZsyrkx,
    cublasXtZtrmm,
    cublasXtZtrsm,
    cublasLtGroupedMatrixLayoutCreate,
);
