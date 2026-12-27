/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room bfloat16 (`__nv_bfloat16`, `__nv_bfloat162`) arithmetic,
 * round-to-nearest-even conversions, and C++ operators (`cuda_bf16.h`).
 */
#ifndef AMDA_STD_CUDA_BF16_H
#define AMDA_STD_CUDA_BF16_H

#include "amda_cuda_device.h"

struct __attribute__((aligned(2))) __nv_bfloat16_raw {
    unsigned short x;
};
struct __attribute__((aligned(4))) __nv_bfloat162_raw {
    unsigned short x;
    unsigned short y;
};

#ifdef __cplusplus

__host__ __device__ __forceinline__ unsigned short __amda_f32_to_bf16_bits(float v) {
    uint32_t b = 0;
    __builtin_memcpy(&b, &v, 4);
    if (((b >> 23) & 0xFFu) == 0xFFu && (b & 0x7FFFFFu) != 0u) {
        return (unsigned short)((b >> 16) | 0x0040u);
    }
    uint32_t lsb = (b >> 16) & 1u;
    uint32_t rounded = b + 0x7FFFu + lsb;
    return (unsigned short)(rounded >> 16);
}

__host__ __device__ __forceinline__ float __amda_bf16_bits_to_f32(unsigned short raw) {
    uint32_t b = ((uint32_t)raw) << 16;
    float out = 0.0f;
    __builtin_memcpy(&out, &b, 4);
    return out;
}

struct __attribute__((aligned(2))) __nv_bfloat16 {
    unsigned short __x;
    __host__ __device__ __nv_bfloat16() = default;
    __host__ __device__ constexpr __nv_bfloat16(const __nv_bfloat16_raw &r) : __x(r.x) {}
    __host__ __device__ __forceinline__ __nv_bfloat16(float f) : __x(__amda_f32_to_bf16_bits(f)) {}
    __host__ __device__ __forceinline__ __nv_bfloat16(double d) : __x(__amda_f32_to_bf16_bits((float)d)) {}
    __host__ __device__ __forceinline__ operator float() const {
        return __amda_bf16_bits_to_f32(__x);
    }
    __host__ __device__ constexpr operator __nv_bfloat16_raw() const {
        return __nv_bfloat16_raw{__x};
    }
};
typedef __nv_bfloat16 nv_bfloat16;

struct __attribute__((aligned(4))) __nv_bfloat162 {
    __nv_bfloat16 x;
    __nv_bfloat16 y;
    __host__ __device__ __nv_bfloat162() = default;
    __host__ __device__ constexpr __nv_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) : x(a), y(b) {}
    __host__ __device__ constexpr __nv_bfloat162(const __nv_bfloat162_raw &r)
        : x(__nv_bfloat16_raw{r.x}), y(__nv_bfloat16_raw{r.y}) {}
    __host__ __device__ constexpr operator __nv_bfloat162_raw() const {
        return __nv_bfloat162_raw{x.__x, y.__x};
    }
};
typedef __nv_bfloat162 nv_bfloat162;

__host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16(float v) { return __nv_bfloat16(v); }
__host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float v) { return __nv_bfloat16(v); }
__host__ __device__ __forceinline__ float __bfloat162float(__nv_bfloat16 b) { return __amda_bf16_bits_to_f32(b.__x); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ushort_as_bfloat16(unsigned short u) { return __nv_bfloat16(__nv_bfloat16_raw{u}); }
__host__ __device__ __forceinline__ unsigned short __bfloat16_as_ushort(__nv_bfloat16 b) { return b.__x; }
__host__ __device__ __forceinline__ short __bfloat16_as_short(__nv_bfloat16 b) { return (short)b.__x; }
__host__ __device__ __forceinline__ __nv_bfloat16 __short_as_bfloat16(short s) { return __nv_bfloat16(__nv_bfloat16_raw{(unsigned short)s}); }

__host__ __device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return __nv_bfloat162(__float2bfloat16(a), __float2bfloat16(b));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __float22bfloat162_rn(float2 a) {
    return __floats2bfloat162_rn(a.x, a.y);
}
__host__ __device__ __forceinline__ __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16 a) {
    return __nv_bfloat162(a, a);
}
__host__ __device__ __forceinline__ __nv_bfloat162 __float2bfloat162_rn(float a) {
    __nv_bfloat16 b = __float2bfloat16(a);
    return __nv_bfloat162(b, b);
}
__host__ __device__ __forceinline__ __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __nv_bfloat162(a, b);
}
__host__ __device__ __forceinline__ __nv_bfloat162 make_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __nv_bfloat162(a, b);
}
__host__ __device__ __forceinline__ float __low2float(__nv_bfloat162 a) { return __bfloat162float(a.x); }
__host__ __device__ __forceinline__ float __high2float(__nv_bfloat162 a) { return __bfloat162float(a.y); }
__host__ __device__ __forceinline__ __nv_bfloat16 __low2bfloat16(__nv_bfloat162 a) { return a.x; }
__host__ __device__ __forceinline__ __nv_bfloat16 __high2bfloat16(__nv_bfloat162 a) { return a.y; }
__host__ __device__ __forceinline__ float2 __bfloat1622float2(__nv_bfloat162 a) {
    return make_float2(__bfloat162float(a.x), __bfloat162float(a.y));
}

__host__ __device__ __forceinline__ __nv_bfloat16 __hadd(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16(__bfloat162float(a) + __bfloat162float(b));
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hsub(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16(__bfloat162float(a) - __bfloat162float(b));
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hmul(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16(__bfloat162float(a) * __bfloat162float(b));
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hdiv(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16(__bfloat162float(a) / __bfloat162float(b));
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hneg(__nv_bfloat16 a) {
    return __nv_bfloat16(__nv_bfloat16_raw{(unsigned short)(a.__x ^ 0x8000u)});
}
__host__ __device__ __forceinline__ __nv_bfloat16 __habs(__nv_bfloat16 a) {
    return __nv_bfloat16(__nv_bfloat16_raw{(unsigned short)(a.__x & 0x7FFFu)});
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hfma(__nv_bfloat16 a, __nv_bfloat16 b, __nv_bfloat16 c) {
    return __float2bfloat16(__builtin_fmaf(__bfloat162float(a), __bfloat162float(b), __bfloat162float(c)));
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hmax(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16(__builtin_fmaxf(__bfloat162float(a), __bfloat162float(b)));
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hmin(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16(__builtin_fminf(__bfloat162float(a), __bfloat162float(b)));
}

__host__ __device__ __forceinline__ __nv_bfloat162 __hadd2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hadd(a.x, b.x), __hadd(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hsub2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hsub(a.x, b.x), __hsub(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hmul(a.x, b.x), __hmul(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __h2div(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hdiv(a.x, b.x), __hdiv(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hfma2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162 c) {
    return __nv_bfloat162(__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y));
}

#ifndef __CUDA_NO_BFLOAT16_OPERATORS__
__host__ __device__ __forceinline__ __nv_bfloat16 operator+(__nv_bfloat16 a, __nv_bfloat16 b) { return __hadd(a, b); }
__host__ __device__ __forceinline__ __nv_bfloat16 operator-(__nv_bfloat16 a, __nv_bfloat16 b) { return __hsub(a, b); }
__host__ __device__ __forceinline__ __nv_bfloat16 operator*(__nv_bfloat16 a, __nv_bfloat16 b) { return __hmul(a, b); }
__host__ __device__ __forceinline__ __nv_bfloat16 operator/(__nv_bfloat16 a, __nv_bfloat16 b) { return __hdiv(a, b); }
__host__ __device__ __forceinline__ __nv_bfloat16 operator-(__nv_bfloat16 a) { return __hneg(a); }
__host__ __device__ __forceinline__ __nv_bfloat16 &operator+=(__nv_bfloat16 &a, const __nv_bfloat16 &b) { a = __hadd(a, b); return a; }
__host__ __device__ __forceinline__ __nv_bfloat16 &operator-=(__nv_bfloat16 &a, const __nv_bfloat16 &b) { a = __hsub(a, b); return a; }
__host__ __device__ __forceinline__ __nv_bfloat16 &operator*=(__nv_bfloat16 &a, const __nv_bfloat16 &b) { a = __hmul(a, b); return a; }
__host__ __device__ __forceinline__ __nv_bfloat16 &operator/=(__nv_bfloat16 &a, const __nv_bfloat16 &b) { a = __hdiv(a, b); return a; }
__host__ __device__ __forceinline__ bool operator==(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) == __bfloat162float(b); }
__host__ __device__ __forceinline__ bool operator!=(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) != __bfloat162float(b); }
__host__ __device__ __forceinline__ bool operator<(__nv_bfloat16 a, __nv_bfloat16 b)  { return __bfloat162float(a) <  __bfloat162float(b); }
__host__ __device__ __forceinline__ bool operator<=(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) <= __bfloat162float(b); }
__host__ __device__ __forceinline__ bool operator>(__nv_bfloat16 a, __nv_bfloat16 b)  { return __bfloat162float(a) >  __bfloat162float(b); }
__host__ __device__ __forceinline__ bool operator>=(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) >= __bfloat162float(b); }

__host__ __device__ __forceinline__ __nv_bfloat162 operator+(__nv_bfloat162 a, __nv_bfloat162 b) { return __hadd2(a, b); }
__host__ __device__ __forceinline__ __nv_bfloat162 operator-(__nv_bfloat162 a, __nv_bfloat162 b) { return __hsub2(a, b); }
__host__ __device__ __forceinline__ __nv_bfloat162 operator*(__nv_bfloat162 a, __nv_bfloat162 b) { return __hmul2(a, b); }
__host__ __device__ __forceinline__ __nv_bfloat162 operator/(__nv_bfloat162 a, __nv_bfloat162 b) { return __h2div(a, b); }
#endif /* __CUDA_NO_BFLOAT16_OPERATORS__ */

#endif /* __cplusplus */

#endif /* AMDA_STD_CUDA_BF16_H */
