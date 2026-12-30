/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room HIP bfloat16 compatibility header (`hip_bfloat16`, `__hip_bfloat16`).
 * Kept as a distinct struct from `__nv_bfloat16` so TileLang `tl_templates/hip/common.h`
 * can declare `__habs(hip_bfloat16)` without colliding with `cuda_bf16.h`'s `__habs(__nv_bfloat16)`.
 */
#ifndef AMDA_HIP_BF16_H
#define AMDA_HIP_BF16_H

#pragma once

#include "../cuda_bf16.h"

#ifdef __cplusplus

struct __attribute__((aligned(2))) hip_bfloat16 {
    unsigned short data;

    __host__ __device__ hip_bfloat16() = default;
    __host__ __device__ constexpr explicit hip_bfloat16(unsigned short raw_bits, bool)
        : data(raw_bits) {}
    __host__ __device__ __forceinline__ hip_bfloat16(float f)
        : data(__amda_f32_to_bf16_bits(f)) {}
    __host__ __device__ __forceinline__ hip_bfloat16(double d)
        : data(__amda_f32_to_bf16_bits((float)d)) {}
    __host__ __device__ __forceinline__ hip_bfloat16(int v)
        : data(__amda_f32_to_bf16_bits((float)v)) {}
    __host__ __device__ __forceinline__ hip_bfloat16(_Float16 h)
        : data(__amda_f32_to_bf16_bits((float)h)) {}
    __host__ __device__ __forceinline__ hip_bfloat16(__half h)
        : data(__amda_f32_to_bf16_bits(__half2float(h))) {}
    __host__ __device__ __forceinline__ hip_bfloat16(const __nv_bfloat16 &b)
        : data(b.__x) {}

    __host__ __device__ __forceinline__ operator float() const {
        return __amda_bf16_bits_to_f32(data);
    }
    __host__ __device__ __forceinline__ explicit operator _Float16() const {
        return static_cast<_Float16>(__amda_bf16_bits_to_f32(data));
    }
    __host__ __device__ __forceinline__ operator __nv_bfloat16() const {
        return __nv_bfloat16(__nv_bfloat16_raw{data});
    }
};

struct __attribute__((aligned(4))) __hip_bfloat162 {
    hip_bfloat16 x;
    hip_bfloat16 y;
    __host__ __device__ __hip_bfloat162() = default;
    __host__ __device__ constexpr __hip_bfloat162(hip_bfloat16 a, hip_bfloat16 b) : x(a), y(b) {}
};

typedef __nv_bfloat16 __hip_bfloat16;

__host__ __device__ __forceinline__ hip_bfloat16 operator+(hip_bfloat16 a, hip_bfloat16 b) {
    return hip_bfloat16((float)a + (float)b);
}
__host__ __device__ __forceinline__ hip_bfloat16 operator-(hip_bfloat16 a, hip_bfloat16 b) {
    return hip_bfloat16((float)a - (float)b);
}
__host__ __device__ __forceinline__ hip_bfloat16 operator*(hip_bfloat16 a, hip_bfloat16 b) {
    return hip_bfloat16((float)a * (float)b);
}
__host__ __device__ __forceinline__ hip_bfloat16 operator/(hip_bfloat16 a, hip_bfloat16 b) {
    return hip_bfloat16((float)a / (float)b);
}
__host__ __device__ __forceinline__ hip_bfloat16 operator-(hip_bfloat16 a) {
    return hip_bfloat16((unsigned short)(a.data ^ 0x8000u), true);
}
__host__ __device__ __forceinline__ hip_bfloat16 &operator+=(hip_bfloat16 &a, const hip_bfloat16 &b) {
    a = hip_bfloat16((float)a + (float)b);
    return a;
}
__host__ __device__ __forceinline__ hip_bfloat16 &operator-=(hip_bfloat16 &a, const hip_bfloat16 &b) {
    a = hip_bfloat16((float)a - (float)b);
    return a;
}
__host__ __device__ __forceinline__ hip_bfloat16 &operator*=(hip_bfloat16 &a, const hip_bfloat16 &b) {
    a = hip_bfloat16((float)a * (float)b);
    return a;
}
__host__ __device__ __forceinline__ hip_bfloat16 &operator/=(hip_bfloat16 &a, const hip_bfloat16 &b) {
    a = hip_bfloat16((float)a / (float)b);
    return a;
}
__host__ __device__ __forceinline__ bool operator==(hip_bfloat16 a, hip_bfloat16 b) {
    return (float)a == (float)b;
}
__host__ __device__ __forceinline__ bool operator!=(hip_bfloat16 a, hip_bfloat16 b) {
    return (float)a != (float)b;
}
__host__ __device__ __forceinline__ bool operator<(hip_bfloat16 a, hip_bfloat16 b) {
    return (float)a < (float)b;
}
__host__ __device__ __forceinline__ bool operator<=(hip_bfloat16 a, hip_bfloat16 b) {
    return (float)a <= (float)b;
}
__host__ __device__ __forceinline__ bool operator>(hip_bfloat16 a, hip_bfloat16 b) {
    return (float)a > (float)b;
}
__host__ __device__ __forceinline__ bool operator>=(hip_bfloat16 a, hip_bfloat16 b) {
    return (float)a >= (float)b;
}

#endif /* __cplusplus */

#endif /* AMDA_HIP_BF16_H */
