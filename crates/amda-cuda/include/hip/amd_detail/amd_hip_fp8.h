/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room HIP FP8 (OCP E4M3/E5M2 & CDNA3 FNUZ E4M3_FNUZ/E5M2_FNUZ) storage types
 * and conversion helpers matching TileLang `tl_templates/hip/hip_fp8.h`.
 */
#ifndef AMDA_HIP_AMD_FP8_H
#define AMDA_HIP_AMD_FP8_H

#pragma once

#include "../../cuda_fp8.h"
#include "../hip_bf16.h"

typedef uint8_t  __hip_fp8_storage_t;
typedef uint16_t __hip_fp8x2_storage_t;
typedef uint32_t __hip_fp8x4_storage_t;

typedef enum __hip_fp8_interpretation_t {
    __HIP_E4M3 = 0,
    __HIP_E5M2 = 1,
    __HIP_E4M3_FNUZ = 2,
    __HIP_E5M2_FNUZ = 3
} __hip_fp8_interpretation_t;

typedef enum __hip_saturation_t {
    __HIP_NOSAT = 0,
    __HIP_SATFINITE = 1
} __hip_saturation_t;

#ifdef __cplusplus

__host__ __device__ __forceinline__ __hip_fp8_storage_t __amda_cvt_f32_to_fnuz(
    float x,
    int exp_bits,
    int mant_bits,
    int bias,
    float max_finite,
    __hip_saturation_t sat
) {
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &x, 4);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    /* FNUZ encodes NaN as 0x80 and has no negative zero or infinity. */
    if (abs_bits > 0x7F800000u) {
        return 0x80u;
    }
    if (abs_bits == 0u) {
        return 0x00u;
    }
    if (abs_bits == 0x7F800000u) {
        return (sat == __HIP_SATFINITE) ? (uint8_t)(sign | 0x7Fu) : 0x80u;
    }
    float ax = 0.0f;
    __builtin_memcpy(&ax, &abs_bits, 4);
    if (ax >= max_finite) {
        return (sat == __HIP_SATFINITE) ? (uint8_t)(sign | 0x7Fu) : 0x80u;
    }
    int min_exp = 1 - bias;
    int32_t f_exp = (int32_t)((abs_bits >> 23) & 0xFFu) - 127;
    if (f_exp < min_exp) {
        float scale = 1.0f;
        int sh = bias + mant_bits - 1;
        for (int i = 0; i < sh; ++i) {
            scale *= 2.0f;
        }
        uint32_t sub = (uint32_t)(ax * scale + 0.5f);
        uint32_t sub_max = (1u << mant_bits);
        if (sub > sub_max) {
            sub = sub_max;
        }
        return (sub == 0u) ? 0x00u : (uint8_t)(sign | (uint8_t)sub);
    }
    int mant_shift = 23 - mant_bits;
    uint32_t lsb = (abs_bits >> mant_shift) & 1u;
    uint32_t round_add = (1u << (mant_shift - 1)) - 1u + lsb;
    uint32_t rounded = abs_bits + round_add;
    int32_t exp = (int32_t)((rounded >> 23) & 0xFFu) - 127 + bias;
    uint32_t mant = (rounded >> mant_shift) & ((1u << mant_bits) - 1u);
    int max_exp = (1 << exp_bits) - 1;
    if (exp > max_exp) {
        return (sat == __HIP_SATFINITE) ? (uint8_t)(sign | 0x7Fu) : 0x80u;
    }
    uint8_t mag = (uint8_t)(((uint32_t)exp << mant_bits) | mant);
    return (mag == 0u) ? 0x00u : (uint8_t)(sign | mag);
}

__host__ __device__ __forceinline__ float __amda_cvt_fnuz_to_f32(
    __hip_fp8_storage_t v,
    int mant_bits,
    int bias
) {
    if (v == 0x80u) {
        unsigned int nan_bits = 0x7FC00000u;
        float r = 0.0f;
        __builtin_memcpy(&r, &nan_bits, 4);
        return r;
    }
    if (v == 0x00u) {
        return 0.0f;
    }
    uint32_t sign = (uint32_t)(v & 0x80u) << 24;
    uint32_t exp = (uint32_t)((v >> mant_bits) & ((1u << (7 - mant_bits)) - 1u));
    uint32_t mant = (uint32_t)(v & ((1u << mant_bits) - 1u));
    if (exp == 0u) {
        float scale = 1.0f;
        int sh = bias + mant_bits - 1;
        for (int i = 0; i < sh; ++i) {
            scale *= 0.5f;
        }
        float mag = (float)mant * scale;
        return sign ? -mag : mag;
    }
    uint32_t f_exp = (exp + (uint32_t)(127 - bias)) << 23;
    uint32_t f_mant = mant << (23 - mant_bits);
    uint32_t bits = sign | f_exp | f_mant;
    float out = 0.0f;
    __builtin_memcpy(&out, &bits, 4);
    return out;
}

__host__ __device__ __forceinline__ __hip_fp8_storage_t __hip_cvt_float_to_fp8(
    const float x,
    const __hip_saturation_t saturate,
    const __hip_fp8_interpretation_t fp8_interpretation
) {
    if (fp8_interpretation == __HIP_E4M3_FNUZ) {
        return __amda_cvt_f32_to_fnuz(x, 4, 3, 8, 240.0f, saturate);
    }
    if (fp8_interpretation == __HIP_E5M2_FNUZ) {
        return __amda_cvt_f32_to_fnuz(x, 5, 2, 16, 57344.0f, saturate);
    }
    __nv_saturation_t ns = (saturate == __HIP_SATFINITE) ? __NV_SATFINITE : __NV_NOSAT;
    __nv_fp8_interpretation_t ni = (fp8_interpretation == __HIP_E5M2) ? __NV_E5M2 : __NV_E4M3;
    return __nv_cvt_float_to_fp8(x, ns, ni);
}

__host__ __device__ __forceinline__ float __hip_cvt_fp8_to_float(
    const __hip_fp8_storage_t x,
    const __hip_fp8_interpretation_t fp8_interpretation
) {
    if (fp8_interpretation == __HIP_E4M3_FNUZ) {
        return __amda_cvt_fnuz_to_f32(x, 3, 8);
    }
    if (fp8_interpretation == __HIP_E5M2_FNUZ) {
        return __amda_cvt_fnuz_to_f32(x, 2, 16);
    }
    __nv_fp8_interpretation_t ni = (fp8_interpretation == __HIP_E5M2) ? __NV_E5M2 : __NV_E4M3;
    __half_raw hr = __nv_cvt_fp8_to_halfraw(x, ni);
    return __amda_f16_bits_to_f32(hr.x);
}

#define AMDA_DEFINE_HIP_FP8_TYPES(NAME, PACK2, PACK4, INTERP)                                  \
    struct __attribute__((aligned(1))) NAME {                                                  \
        __hip_fp8_storage_t __x;                                                               \
        __host__ __device__ NAME() = default;                                                  \
        __host__ __device__ explicit NAME(float f)                                             \
            : __x(__hip_cvt_float_to_fp8(f, __HIP_SATFINITE, INTERP)) {}                       \
        __host__ __device__ explicit NAME(double d)                                            \
            : __x(__hip_cvt_float_to_fp8((float)d, __HIP_SATFINITE, INTERP)) {}                \
        __host__ __device__ explicit NAME(_Float16 h)                                          \
            : __x(__hip_cvt_float_to_fp8((float)h, __HIP_SATFINITE, INTERP)) {}                \
        __host__ __device__ explicit NAME(__half h)                                            \
            : __x(__hip_cvt_float_to_fp8(__half2float(h), __HIP_SATFINITE, INTERP)) {}         \
        __host__ __device__ explicit NAME(hip_bfloat16 b)                                      \
            : __x(__hip_cvt_float_to_fp8((float)b, __HIP_SATFINITE, INTERP)) {}                \
        __host__ __device__ operator float() const {                                           \
            return __hip_cvt_fp8_to_float(__x, INTERP);                                        \
        }                                                                                      \
    };                                                                                         \
    struct __attribute__((aligned(2))) PACK2 {                                                 \
        __hip_fp8x2_storage_t __x;                                                             \
        __host__ __device__ PACK2() = default;                                                 \
        __host__ __device__ explicit PACK2(float2 f)                                           \
            : __x((__hip_fp8x2_storage_t)(                                                     \
                  ((unsigned int)__hip_cvt_float_to_fp8(f.y, __HIP_SATFINITE, INTERP) << 8) |  \
                  (unsigned int)__hip_cvt_float_to_fp8(f.x, __HIP_SATFINITE, INTERP))) {}      \
    };                                                                                         \
    struct __attribute__((aligned(4))) PACK4 {                                                 \
        __hip_fp8x4_storage_t __x;                                                             \
        __host__ __device__ PACK4() = default;                                                 \
        __host__ __device__ explicit PACK4(float4 f)                                           \
            : __x(((unsigned int)__hip_cvt_float_to_fp8(f.w, __HIP_SATFINITE, INTERP) << 24) | \
                  ((unsigned int)__hip_cvt_float_to_fp8(f.z, __HIP_SATFINITE, INTERP) << 16) | \
                  ((unsigned int)__hip_cvt_float_to_fp8(f.y, __HIP_SATFINITE, INTERP) << 8) |  \
                  (unsigned int)__hip_cvt_float_to_fp8(f.x, __HIP_SATFINITE, INTERP)) {}       \
    };

AMDA_DEFINE_HIP_FP8_TYPES(__hip_fp8_e4m3, __hip_fp8x2_e4m3, __hip_fp8x4_e4m3, __HIP_E4M3)
AMDA_DEFINE_HIP_FP8_TYPES(__hip_fp8_e4m3_fnuz, __hip_fp8x2_e4m3_fnuz, __hip_fp8x4_e4m3_fnuz, __HIP_E4M3_FNUZ)
AMDA_DEFINE_HIP_FP8_TYPES(__hip_fp8_e5m2, __hip_fp8x2_e5m2, __hip_fp8x4_e5m2, __HIP_E5M2)
AMDA_DEFINE_HIP_FP8_TYPES(__hip_fp8_e5m2_fnuz, __hip_fp8x2_e5m2_fnuz, __hip_fp8x4_e5m2_fnuz, __HIP_E5M2_FNUZ)

#undef AMDA_DEFINE_HIP_FP8_TYPES

struct __attribute__((aligned(4))) __hip_fp8x4_e8m0_fnuz {
    __hip_fp8x4_storage_t __x;
    __host__ __device__ __hip_fp8x4_e8m0_fnuz() = default;
    __host__ __device__ explicit __hip_fp8x4_e8m0_fnuz(__hip_fp8x4_storage_t raw) : __x(raw) {}
};

#endif /* __cplusplus */

#endif /* AMDA_HIP_AMD_FP8_H */
