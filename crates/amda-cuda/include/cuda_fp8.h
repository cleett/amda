/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room OCP FP8 (`E4M3` & `E5M2`) storage types and conversion helpers (`cuda_fp8.h`).
 */
#ifndef AMDA_STD_CUDA_FP8_H
#define AMDA_STD_CUDA_FP8_H

#include "cuda_fp16.h"
#include "cuda_bf16.h"

typedef uint8_t  __nv_fp8_storage_t;
typedef uint16_t __nv_fp8x2_storage_t;
typedef uint32_t __nv_fp8x4_storage_t;

typedef enum __nv_fp8_interpretation_t {
    __NV_E4M3 = 0,
    __NV_E5M2 = 1
} __nv_fp8_interpretation_t;

typedef enum __nv_saturation_t {
    __NV_NOSAT = 0,
    __NV_SATFINITE = 1
} __nv_saturation_t;

#ifdef __cplusplus

__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(
    const float x,
    const __nv_saturation_t saturate,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &x, 4);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;

    if (fp8_interpretation == __NV_E4M3) {
        if (abs_bits > 0x7F800000u) return (uint8_t)(sign | 0x7Fu); /* NaN */
        if (abs_bits == 0x7F800000u) {
            return (saturate == __NV_SATFINITE) ? (uint8_t)(sign | 0x7Eu) : (uint8_t)(sign | 0x7Fu);
        }
        float ax = 0.0f;
        __builtin_memcpy(&ax, &abs_bits, 4);
        if (ax >= 448.0f) {
            return (saturate == __NV_SATFINITE) ? (uint8_t)(sign | 0x7Eu) : (uint8_t)(sign | 0x7Fu);
        }
        if (ax < 0.015625f) { /* < 2^-6: subnormal in E4M3 */
            uint32_t sub = (uint32_t)(ax * 512.0f + 0.5f);
            if (sub > 8u) sub = 8u;
            return (uint8_t)(sign | (uint8_t)sub);
        }
        uint32_t lsb = (abs_bits >> 20) & 1u;
        uint32_t rounded = abs_bits + 0x7FFFFu + lsb;
        int32_t exp = (int32_t)((rounded >> 23) & 0xFFu) - 127 + 7;
        uint32_t mant = (rounded >> 20) & 0x7u;
        if (exp >= 15 && mant >= 7u) {
            return (saturate == __NV_SATFINITE) ? (uint8_t)(sign | 0x7Eu) : (uint8_t)(sign | 0x7Fu);
        }
        if (exp > 15) {
            return (saturate == __NV_SATFINITE) ? (uint8_t)(sign | 0x7Eu) : (uint8_t)(sign | 0x7Fu);
        }
        uint8_t mag = (uint8_t)(((uint32_t)exp << 3) | mant);
        return (uint8_t)(sign | mag);
    } else {
        /* __NV_E5M2 (bias 15, max finite 57344.0 = 0x7B, Inf = 0x7C) */
        if (abs_bits > 0x7F800000u) return (uint8_t)(sign | 0x7Fu);
        if (abs_bits == 0x7F800000u) {
            return (saturate == __NV_SATFINITE) ? (uint8_t)(sign | 0x7Bu) : (uint8_t)(sign | 0x7Cu);
        }
        float ax = 0.0f;
        __builtin_memcpy(&ax, &abs_bits, 4);
        if (ax > 57344.0f) {
            return (saturate == __NV_SATFINITE) ? (uint8_t)(sign | 0x7Bu) : (uint8_t)(sign | 0x7Cu);
        }
        uint16_t f16 = __amda_f32_to_f16_bits(x);
        uint16_t f16_abs = f16 & 0x7FFFu;
        uint16_t lsb = (f16_abs >> 8) & 1u;
        uint16_t rounded = (uint16_t)(f16_abs + 0x7Fu + lsb);
        uint8_t mag = (uint8_t)(rounded >> 8);
        if (mag >= 0x7Cu) {
            mag = (saturate == __NV_SATFINITE) ? 0x7Bu : 0x7Cu;
        }
        return (uint8_t)(sign | mag);
    }
}

__host__ __device__ __forceinline__ __half_raw __nv_cvt_fp8_to_halfraw(
    const __nv_fp8_storage_t x,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    uint16_t sign = (uint16_t)(x & 0x80u) << 8;
    if (fp8_interpretation == __NV_E5M2) {
        uint16_t mag = (uint16_t)(x & 0x7Fu) << 8;
        return __half_raw{(unsigned short)(sign | mag)};
    }
    uint32_t exp = (x >> 3) & 0x0Fu;
    uint32_t mant = x & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __half_raw{sign};
        float v = ((float)mant) * (1.0f / 512.0f);
        if (sign) v = -v;
        return __half_raw{__amda_f32_to_f16_bits(v)};
    }
    if (exp == 15u && mant == 7u) {
        return __half_raw{(unsigned short)(sign | 0x7E00u)};
    }
    uint16_t f16_exp = (uint16_t)((exp + 8u) << 10);
    uint16_t f16_mant = (uint16_t)(mant << 7);
    return __half_raw{(unsigned short)(sign | f16_exp | f16_mant)};
}

__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_halfraw_to_fp8(
    const __half_raw x,
    const __nv_saturation_t saturate,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    return __nv_cvt_float_to_fp8(__amda_f16_bits_to_f32(x.x), saturate, fp8_interpretation);
}

__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_bfloat16raw_to_fp8(
    const __nv_bfloat16_raw x,
    const __nv_saturation_t saturate,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    return __nv_cvt_float_to_fp8(__amda_bf16_bits_to_f32(x.x), saturate, fp8_interpretation);
}

__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_double_to_fp8(
    const double x,
    const __nv_saturation_t saturate,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    return __nv_cvt_float_to_fp8((float)x, saturate, fp8_interpretation);
}

__host__ __device__ __forceinline__ __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(
    const float2 x,
    const __nv_saturation_t saturate,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    __nv_fp8_storage_t lo = __nv_cvt_float_to_fp8(x.x, saturate, fp8_interpretation);
    __nv_fp8_storage_t hi = __nv_cvt_float_to_fp8(x.y, saturate, fp8_interpretation);
    return (__nv_fp8x2_storage_t)((uint16_t)lo | ((uint16_t)hi << 8));
}

__host__ __device__ __forceinline__ __nv_fp8x2_storage_t __nv_cvt_halfraw2_to_fp8x2(
    const __half2_raw x,
    const __nv_saturation_t saturate,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    __nv_fp8_storage_t lo = __nv_cvt_halfraw_to_fp8(__half_raw{x.x}, saturate, fp8_interpretation);
    __nv_fp8_storage_t hi = __nv_cvt_halfraw_to_fp8(__half_raw{x.y}, saturate, fp8_interpretation);
    return (__nv_fp8x2_storage_t)((uint16_t)lo | ((uint16_t)hi << 8));
}

__host__ __device__ __forceinline__ __nv_fp8x2_storage_t __nv_cvt_bfloat16raw2_to_fp8x2(
    const __nv_bfloat162_raw x,
    const __nv_saturation_t saturate,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    __nv_fp8_storage_t lo = __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{x.x}, saturate, fp8_interpretation);
    __nv_fp8_storage_t hi = __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{x.y}, saturate, fp8_interpretation);
    return (__nv_fp8x2_storage_t)((uint16_t)lo | ((uint16_t)hi << 8));
}

__host__ __device__ __forceinline__ __nv_fp8x2_storage_t __nv_cvt_double2_to_fp8x2(
    const double2 x,
    const __nv_saturation_t saturate,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    __nv_fp8_storage_t lo = __nv_cvt_double_to_fp8(x.x, saturate, fp8_interpretation);
    __nv_fp8_storage_t hi = __nv_cvt_double_to_fp8(x.y, saturate, fp8_interpretation);
    return (__nv_fp8x2_storage_t)((uint16_t)lo | ((uint16_t)hi << 8));
}

__host__ __device__ __forceinline__ __half2_raw __nv_cvt_fp8x2_to_halfraw2(
    const __nv_fp8x2_storage_t x,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    __half_raw lo = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(x & 0xFFu), fp8_interpretation);
    __half_raw hi = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((x >> 8) & 0xFFu), fp8_interpretation);
    return __half2_raw{lo.x, hi.x};
}

struct __attribute__((aligned(1))) __nv_fp8_e4m3 {
    __nv_fp8_storage_t __x;
    __host__ __device__ __nv_fp8_e4m3() = default;
    __host__ __device__ explicit __nv_fp8_e4m3(float f)
        : __x(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3)) {}
    __host__ __device__ explicit __nv_fp8_e4m3(double d)
        : __x(__nv_cvt_float_to_fp8((float)d, __NV_SATFINITE, __NV_E4M3)) {}
    __host__ __device__ explicit __nv_fp8_e4m3(__half h)
        : __x(__nv_cvt_float_to_fp8(__half2float(h), __NV_SATFINITE, __NV_E4M3)) {}
    __host__ __device__ explicit __nv_fp8_e4m3(__nv_bfloat16 b)
        : __x(__nv_cvt_float_to_fp8(__bfloat162float(b), __NV_SATFINITE, __NV_E4M3)) {}
    __host__ __device__ explicit operator float() const {
        return __amda_f16_bits_to_f32(__nv_cvt_fp8_to_halfraw(__x, __NV_E4M3).x);
    }
    __host__ __device__ explicit operator __half() const {
        return __half(__nv_cvt_fp8_to_halfraw(__x, __NV_E4M3));
    }
    __host__ __device__ explicit operator __nv_bfloat16() const {
        return __float2bfloat16((float)(*this));
    }
};

struct __attribute__((aligned(1))) __nv_fp8_e5m2 {
    __nv_fp8_storage_t __x;
    __host__ __device__ __nv_fp8_e5m2() = default;
    __host__ __device__ explicit __nv_fp8_e5m2(float f)
        : __x(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E5M2)) {}
    __host__ __device__ explicit __nv_fp8_e5m2(double d)
        : __x(__nv_cvt_float_to_fp8((float)d, __NV_SATFINITE, __NV_E5M2)) {}
    __host__ __device__ explicit __nv_fp8_e5m2(__half h)
        : __x(__nv_cvt_float_to_fp8(__half2float(h), __NV_SATFINITE, __NV_E5M2)) {}
    __host__ __device__ explicit __nv_fp8_e5m2(__nv_bfloat16 b)
        : __x(__nv_cvt_float_to_fp8(__bfloat162float(b), __NV_SATFINITE, __NV_E5M2)) {}
    __host__ __device__ explicit operator float() const {
        return __amda_f16_bits_to_f32(__nv_cvt_fp8_to_halfraw(__x, __NV_E5M2).x);
    }
    __host__ __device__ explicit operator __half() const {
        return __half(__nv_cvt_fp8_to_halfraw(__x, __NV_E5M2));
    }
    __host__ __device__ explicit operator __nv_bfloat16() const {
        return __float2bfloat16((float)(*this));
    }
};

struct __attribute__((aligned(2))) __nv_fp8x2_e4m3 { __nv_fp8x2_storage_t __x; };
struct __attribute__((aligned(4))) __nv_fp8x4_e4m3 { __nv_fp8x4_storage_t __x; };
struct __attribute__((aligned(2))) __nv_fp8x2_e5m2 { __nv_fp8x2_storage_t __x; };
struct __attribute__((aligned(4))) __nv_fp8x4_e5m2 { __nv_fp8x4_storage_t __x; };

__host__ __device__ __forceinline__ __nv_bfloat16_raw __nv_cvt_e8m0_to_bf16raw(const uint8_t x) {
    unsigned short bits;
    if (x == 0u) {
        bits = 0x0040u; /* 2^-127 BF16 subnormal */
    } else if (x == 0xFFu) {
        bits = 0x7FC0u; /* BF16 qNaN */
    } else {
        bits = (unsigned short)((unsigned short)x << 7u);
    }
    __nv_bfloat16_raw r;
    r.x = bits;
    return r;
}

__host__ __device__ __forceinline__ __nv_bfloat16_raw __nv_cvt_fp8_to_bf16raw(
    const __nv_fp8_storage_t x,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    const float f = __amda_f16_bits_to_f32(__nv_cvt_fp8_to_halfraw(x, fp8_interpretation).x);
    __nv_bfloat16_raw r;
    r.x = __amda_f32_to_bf16_bits(f);
    return r;
}

__host__ __device__ __forceinline__ __nv_bfloat162_raw __nv_cvt_fp8x2_to_bf162raw(
    const __nv_fp8x2_storage_t x,
    const __nv_fp8_interpretation_t fp8_interpretation
) {
    const __nv_bfloat16_raw lo = __nv_cvt_fp8_to_bf16raw((__nv_fp8_storage_t)(x & 0xFFu), fp8_interpretation);
    const __nv_bfloat16_raw hi = __nv_cvt_fp8_to_bf16raw((__nv_fp8_storage_t)((x >> 8u) & 0xFFu), fp8_interpretation);
    return __nv_bfloat162_raw{lo.x, hi.x};
}

#endif /* __cplusplus */

#endif /* AMDA_STD_CUDA_FP8_H */
