/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room OCP MXFP4 (`E2M1`) storage types and conversion helpers (`cuda_fp4.h`).
 */
#ifndef AMDA_STD_CUDA_FP4_H
#define AMDA_STD_CUDA_FP4_H

#include <stdint.h>
#include "vector_types.h"
#include "vector_functions.h"
#include "amda_cuda_device.h"
#include "cuda_fp16.h"

typedef uint8_t  __nv_fp4_storage_t;
typedef uint8_t  __nv_fp4x2_storage_t;
typedef uint16_t __nv_fp4x4_storage_t;

typedef enum __nv_fp4_interpretation_t {
    __NV_E2M1 = 0
} __nv_fp4_interpretation_t;

#ifndef AMDA_CUDA_ROUND_MODE_DEFINED
#define AMDA_CUDA_ROUND_MODE_DEFINED
typedef enum cudaRoundMode {
    cudaRoundNearest = 0,
    cudaRoundZero = 1,
    cudaRoundPosInf = 2,
    cudaRoundNegInf = 3
} cudaRoundMode;
#endif

#ifdef __cplusplus

__host__ __device__ __forceinline__ __nv_fp4_storage_t __nv_cvt_float_to_fp4(
    const float x,
    const __nv_fp4_interpretation_t fp4_interpretation,
    const cudaRoundMode rounding = cudaRoundNearest
) {
    (void)fp4_interpretation;
    (void)rounding;
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &x, 4);
    const uint8_t sign = (uint8_t)((bits >> 28) & 0x8u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return 0u; /* NaN -> 0 (E2M1 has no NaN encoding) */
    }
    if (abs_bits == 0x7F800000u) {
        return (uint8_t)(sign | 0x7u); /* Inf saturates to +/-6.0 */
    }
    float ax = 0.0f;
    __builtin_memcpy(&ax, &abs_bits, 4);
    /* OCP E2M1 representable magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0},
       round-to-nearest-even at midpoints. */
    uint8_t code = 0u;
    if (ax <= 0.25f) {
        code = 0u;
    } else if (ax < 0.75f) {
        code = 1u;
    } else if (ax <= 1.25f) {
        code = 2u;
    } else if (ax < 1.75f) {
        code = 3u;
    } else if (ax <= 2.5f) {
        code = 4u;
    } else if (ax < 3.5f) {
        code = 5u;
    } else if (ax <= 5.0f) {
        code = 6u;
    } else {
        code = 7u;
    }
    return (uint8_t)(sign | code);
}

__host__ __device__ __forceinline__ float __nv_cvt_fp4_to_float(
    const __nv_fp4_storage_t v,
    const __nv_fp4_interpretation_t fp4_interpretation = __NV_E2M1
) {
    (void)fp4_interpretation;
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kLut[v & 0x7u];
    return (v & 0x8u) ? -mag : mag;
}

__host__ __device__ __forceinline__ __half2_raw __nv_cvt_fp4x2_to_halfraw2(
    const __nv_fp4x2_storage_t x,
    const __nv_fp4_interpretation_t fp4_interpretation = __NV_E2M1
) {
    __half2_raw r;
    r.x = __amda_f32_to_f16_bits(__nv_cvt_fp4_to_float((__nv_fp4_storage_t)(x & 0x0Fu), fp4_interpretation));
    r.y = __amda_f32_to_f16_bits(__nv_cvt_fp4_to_float((__nv_fp4_storage_t)((x >> 4u) & 0x0Fu), fp4_interpretation));
    return r;
}

struct __nv_fp4_e2m1 {
    __nv_fp4_storage_t __x;

    __host__ __device__ __forceinline__ __nv_fp4_e2m1() : __x(0u) {}
    __host__ __device__ __forceinline__ explicit __nv_fp4_e2m1(const float f)
        : __x(__nv_cvt_float_to_fp4(f, __NV_E2M1, cudaRoundNearest)) {}
    __host__ __device__ __forceinline__ explicit __nv_fp4_e2m1(const double d)
        : __x(__nv_cvt_float_to_fp4((float)d, __NV_E2M1, cudaRoundNearest)) {}
    __host__ __device__ __forceinline__ operator float() const {
        return __nv_cvt_fp4_to_float(__x, __NV_E2M1);
    }
};

struct __nv_fp4x2_e2m1 {
    __nv_fp4x2_storage_t __x;

    __host__ __device__ __forceinline__ __nv_fp4x2_e2m1() : __x(0u) {}
    __host__ __device__ __forceinline__ explicit __nv_fp4x2_e2m1(const float2 f)
        : __x((__nv_fp4x2_storage_t)(
              __nv_cvt_float_to_fp4(f.x, __NV_E2M1, cudaRoundNearest) |
              (__nv_cvt_float_to_fp4(f.y, __NV_E2M1, cudaRoundNearest) << 4u))) {}
    __host__ __device__ __forceinline__ explicit operator float2() const {
        return make_float2(
            __nv_cvt_fp4_to_float((__nv_fp4_storage_t)(__x & 0x0Fu), __NV_E2M1),
            __nv_cvt_fp4_to_float((__nv_fp4_storage_t)((__x >> 4u) & 0x0Fu), __NV_E2M1)
        );
    }
};

struct __nv_fp4x4_e2m1 {
    __nv_fp4x4_storage_t __x;

    __host__ __device__ __forceinline__ __nv_fp4x4_e2m1() : __x(0u) {}
    __host__ __device__ __forceinline__ explicit __nv_fp4x4_e2m1(const float4 f)
        : __x((__nv_fp4x4_storage_t)(
              (__nv_fp4x4_storage_t)__nv_cvt_float_to_fp4(f.x, __NV_E2M1, cudaRoundNearest) |
              ((__nv_fp4x4_storage_t)__nv_cvt_float_to_fp4(f.y, __NV_E2M1, cudaRoundNearest) << 4u) |
              ((__nv_fp4x4_storage_t)__nv_cvt_float_to_fp4(f.z, __NV_E2M1, cudaRoundNearest) << 8u) |
              ((__nv_fp4x4_storage_t)__nv_cvt_float_to_fp4(f.w, __NV_E2M1, cudaRoundNearest) << 12u))) {}
    __host__ __device__ __forceinline__ explicit operator float4() const {
        return make_float4(
            __nv_cvt_fp4_to_float((__nv_fp4_storage_t)(__x & 0x0Fu), __NV_E2M1),
            __nv_cvt_fp4_to_float((__nv_fp4_storage_t)((__x >> 4u) & 0x0Fu), __NV_E2M1),
            __nv_cvt_fp4_to_float((__nv_fp4_storage_t)((__x >> 8u) & 0x0Fu), __NV_E2M1),
            __nv_cvt_fp4_to_float((__nv_fp4_storage_t)((__x >> 12u) & 0x0Fu), __NV_E2M1)
        );
    }
};

#endif /* __cplusplus */

#endif /* AMDA_STD_CUDA_FP4_H */
