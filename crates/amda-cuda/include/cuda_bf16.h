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

__host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rd(float v) {
    unsigned short b = __amda_f32_to_bf16_bits(v);
    if (v != v) return __nv_bfloat16(__nv_bfloat16_raw{b});
    float r = __amda_bf16_bits_to_f32(b);
    if (r > v) {
        if ((b & 0x7FFFu) == 0u) return __nv_bfloat16(__nv_bfloat16_raw{0x8001u});
        b = (unsigned short)((b & 0x8000u) ? (b + 1u) : (b - 1u));
    }
    return __nv_bfloat16(__nv_bfloat16_raw{b});
}
__host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16_ru(float v) {
    unsigned short b = __amda_f32_to_bf16_bits(v);
    if (v != v) return __nv_bfloat16(__nv_bfloat16_raw{b});
    float r = __amda_bf16_bits_to_f32(b);
    if (r < v) {
        if ((b & 0x7FFFu) == 0u) return __nv_bfloat16(__nv_bfloat16_raw{0x0001u});
        b = (unsigned short)((b & 0x8000u) ? (b - 1u) : (b + 1u));
    }
    return __nv_bfloat16(__nv_bfloat16_raw{b});
}
__host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rz(float v) {
    unsigned short b = __amda_f32_to_bf16_bits(v);
    if (v != v) return __nv_bfloat16(__nv_bfloat16_raw{b});
    float r = __amda_bf16_bits_to_f32(b);
    if (((v >= 0.0f && r > v) || (v < 0.0f && r < v)) && (b & 0x7FFFu) != 0u) {
        b = (unsigned short)(b - 1u);
    }
    return __nv_bfloat16(__nv_bfloat16_raw{b});
}
__host__ __device__ __forceinline__ __nv_bfloat16 __double2bfloat16(double d) { return __float2bfloat16((float)d); }

__host__ __device__ __forceinline__ int __bfloat162int_rn(__nv_bfloat16 b) { return (int)__builtin_rintf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ int __bfloat162int_rz(__nv_bfloat16 b) { return (int)__builtin_truncf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ int __bfloat162int_rd(__nv_bfloat16 b) { return (int)__builtin_floorf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ int __bfloat162int_ru(__nv_bfloat16 b) { return (int)__builtin_ceilf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ unsigned int __bfloat162uint_rn(__nv_bfloat16 b) { return (unsigned int)__builtin_rintf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ unsigned int __bfloat162uint_rz(__nv_bfloat16 b) { return (unsigned int)__builtin_truncf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ unsigned int __bfloat162uint_rd(__nv_bfloat16 b) { return (unsigned int)__builtin_floorf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ unsigned int __bfloat162uint_ru(__nv_bfloat16 b) { return (unsigned int)__builtin_ceilf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ short __bfloat162short_rn(__nv_bfloat16 b) { return (short)__bfloat162int_rn(b); }
__host__ __device__ __forceinline__ short __bfloat162short_rz(__nv_bfloat16 b) { return (short)__bfloat162int_rz(b); }
__host__ __device__ __forceinline__ short __bfloat162short_rd(__nv_bfloat16 b) { return (short)__bfloat162int_rd(b); }
__host__ __device__ __forceinline__ short __bfloat162short_ru(__nv_bfloat16 b) { return (short)__bfloat162int_ru(b); }
__host__ __device__ __forceinline__ unsigned short __bfloat162ushort_rn(__nv_bfloat16 b) { return (unsigned short)__bfloat162uint_rn(b); }
__host__ __device__ __forceinline__ unsigned short __bfloat162ushort_rz(__nv_bfloat16 b) { return (unsigned short)__bfloat162uint_rz(b); }
__host__ __device__ __forceinline__ unsigned short __bfloat162ushort_rd(__nv_bfloat16 b) { return (unsigned short)__bfloat162uint_rd(b); }
__host__ __device__ __forceinline__ unsigned short __bfloat162ushort_ru(__nv_bfloat16 b) { return (unsigned short)__bfloat162uint_ru(b); }
__host__ __device__ __forceinline__ long long __bfloat162ll_rn(__nv_bfloat16 b) { return (long long)__builtin_rintf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ long long __bfloat162ll_rz(__nv_bfloat16 b) { return (long long)__builtin_truncf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ long long __bfloat162ll_rd(__nv_bfloat16 b) { return (long long)__builtin_floorf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ long long __bfloat162ll_ru(__nv_bfloat16 b) { return (long long)__builtin_ceilf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ unsigned long long __bfloat162ull_rn(__nv_bfloat16 b) { return (unsigned long long)__builtin_rintf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ unsigned long long __bfloat162ull_rz(__nv_bfloat16 b) { return (unsigned long long)__builtin_truncf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ unsigned long long __bfloat162ull_rd(__nv_bfloat16 b) { return (unsigned long long)__builtin_floorf(__bfloat162float(b)); }
__host__ __device__ __forceinline__ unsigned long long __bfloat162ull_ru(__nv_bfloat16 b) { return (unsigned long long)__builtin_ceilf(__bfloat162float(b)); }

__host__ __device__ __forceinline__ __nv_bfloat16 __int2bfloat16_rn(int n) { return __float2bfloat16_rn((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __int2bfloat16_rz(int n) { return __float2bfloat16_rz((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __int2bfloat16_rd(int n) { return __float2bfloat16_rd((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __int2bfloat16_ru(int n) { return __float2bfloat16_ru((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __uint2bfloat16_rn(unsigned int n) { return __float2bfloat16_rn((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __uint2bfloat16_rz(unsigned int n) { return __float2bfloat16_rz((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __uint2bfloat16_rd(unsigned int n) { return __float2bfloat16_rd((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __uint2bfloat16_ru(unsigned int n) { return __float2bfloat16_ru((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __short2bfloat16_rn(short n) { return __float2bfloat16_rn((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __short2bfloat16_rz(short n) { return __float2bfloat16_rz((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __short2bfloat16_rd(short n) { return __float2bfloat16_rd((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __short2bfloat16_ru(short n) { return __float2bfloat16_ru((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ushort2bfloat16_rn(unsigned short n) { return __float2bfloat16_rn((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ushort2bfloat16_rz(unsigned short n) { return __float2bfloat16_rz((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ushort2bfloat16_rd(unsigned short n) { return __float2bfloat16_rd((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ushort2bfloat16_ru(unsigned short n) { return __float2bfloat16_ru((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ll2bfloat16_rn(long long n) { return __float2bfloat16_rn((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ll2bfloat16_rz(long long n) { return __float2bfloat16_rz((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ll2bfloat16_rd(long long n) { return __float2bfloat16_rd((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ll2bfloat16_ru(long long n) { return __float2bfloat16_ru((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ull2bfloat16_rn(unsigned long long n) { return __float2bfloat16_rn((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ull2bfloat16_rz(unsigned long long n) { return __float2bfloat16_rz((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ull2bfloat16_rd(unsigned long long n) { return __float2bfloat16_rd((float)n); }
__host__ __device__ __forceinline__ __nv_bfloat16 __ull2bfloat16_ru(unsigned long long n) { return __float2bfloat16_ru((float)n); }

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
__host__ __device__ __forceinline__ __nv_bfloat16 __hadd_rn(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __hadd(a, b);
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hsub(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16(__bfloat162float(a) - __bfloat162float(b));
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hsub_rn(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __hsub(a, b);
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hmul(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16(__bfloat162float(a) * __bfloat162float(b));
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hmul_rn(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __hmul(a, b);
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

__host__ __device__ __forceinline__ bool __heq(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) == __bfloat162float(b); }
__host__ __device__ __forceinline__ bool __hne(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) != __bfloat162float(b); }
__host__ __device__ __forceinline__ bool __hlt(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) <  __bfloat162float(b); }
__host__ __device__ __forceinline__ bool __hle(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) <= __bfloat162float(b); }
__host__ __device__ __forceinline__ bool __hgt(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) >  __bfloat162float(b); }
__host__ __device__ __forceinline__ bool __hge(__nv_bfloat16 a, __nv_bfloat16 b) { return __bfloat162float(a) >= __bfloat162float(b); }
__host__ __device__ __forceinline__ bool __hisnan(__nv_bfloat16 a) {
    return ((a.__x & 0x7F80u) == 0x7F80u) && ((a.__x & 0x007Fu) != 0u);
}
__host__ __device__ __forceinline__ int __hisinf(__nv_bfloat16 a) {
    if ((a.__x & 0x7FFFu) != 0x7F80u) return 0;
    return (a.__x & 0x8000u) ? -1 : 1;
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hmax_nan(__nv_bfloat16 a, __nv_bfloat16 b) {
    if (__hisnan(a)) return a;
    if (__hisnan(b)) return b;
    return __hmax(a, b);
}
__host__ __device__ __forceinline__ __nv_bfloat16 __hmin_nan(__nv_bfloat16 a, __nv_bfloat16 b) {
    if (__hisnan(a)) return a;
    if (__hisnan(b)) return b;
    return __hmin(a, b);
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hmax2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hmax(a.x, b.x), __hmax(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hmin2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hmin(a.x, b.x), __hmin(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hmax2_nan(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hmin2_nan(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y));
}

__host__ __device__ __forceinline__ __nv_bfloat162 __hadd2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hadd(a.x, b.x), __hadd(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hadd2_rn(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __hadd2(a, b);
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hsub2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hsub(a.x, b.x), __hsub(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hsub2_rn(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __hsub2(a, b);
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hmul(a.x, b.x), __hmul(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hmul2_rn(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __hmul2(a, b);
}
__host__ __device__ __forceinline__ __nv_bfloat162 __h2div(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __nv_bfloat162(__hdiv(a.x, b.x), __hdiv(a.y, b.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hfma2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162 c) {
    return __nv_bfloat162(__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __hneg2(__nv_bfloat162 a) {
    return __nv_bfloat162(__hneg(a.x), __hneg(a.y));
}
__host__ __device__ __forceinline__ __nv_bfloat162 __habs2(__nv_bfloat162 a) {
    return __nv_bfloat162(__habs(a.x), __habs(a.y));
}

#if AMDA_ON_DEVICE
__device__ __forceinline__ __nv_bfloat16 hrsqrt(__nv_bfloat16 x) { return __float2bfloat16(rsqrtf(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hsqrt(__nv_bfloat16 x)  { return __float2bfloat16(sqrtf(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hrcp(__nv_bfloat16 x)   { return __float2bfloat16(1.0f / __bfloat162float(x)); }
__device__ __forceinline__ __nv_bfloat16 hexp(__nv_bfloat16 x)   { return __float2bfloat16(__expf(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hexp2(__nv_bfloat16 x)  { return __float2bfloat16(exp2f(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hexp10(__nv_bfloat16 x) { return __float2bfloat16(exp2f(__bfloat162float(x) * 3.321928094887362f)); }
__device__ __forceinline__ __nv_bfloat16 hlog(__nv_bfloat16 x)   { return __float2bfloat16(__logf(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hlog2(__nv_bfloat16 x)  { return __float2bfloat16(__log2f(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hlog10(__nv_bfloat16 x) { return __float2bfloat16(log10f(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hsin(__nv_bfloat16 x)   { return __float2bfloat16(__sinf(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hcos(__nv_bfloat16 x)   { return __float2bfloat16(__cosf(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hceil(__nv_bfloat16 x)  { return __float2bfloat16(ceilf(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hfloor(__nv_bfloat16 x) { return __float2bfloat16(floorf(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 htrunc(__nv_bfloat16 x) { return __float2bfloat16(truncf(__bfloat162float(x))); }
__device__ __forceinline__ __nv_bfloat16 hrint(__nv_bfloat16 x)  { return __float2bfloat16(rintf(__bfloat162float(x))); }

__device__ __forceinline__ __nv_bfloat162 h2rsqrt(__nv_bfloat162 a) { return __nv_bfloat162(hrsqrt(a.x), hrsqrt(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2sqrt(__nv_bfloat162 a)  { return __nv_bfloat162(hsqrt(a.x), hsqrt(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2rcp(__nv_bfloat162 a)   { return __nv_bfloat162(hrcp(a.x), hrcp(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2exp(__nv_bfloat162 a)   { return __nv_bfloat162(hexp(a.x), hexp(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2exp2(__nv_bfloat162 a)  { return __nv_bfloat162(hexp2(a.x), hexp2(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2exp10(__nv_bfloat162 a) { return __nv_bfloat162(hexp10(a.x), hexp10(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2log(__nv_bfloat162 a)   { return __nv_bfloat162(hlog(a.x), hlog(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2log2(__nv_bfloat162 a)  { return __nv_bfloat162(hlog2(a.x), hlog2(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2log10(__nv_bfloat162 a) { return __nv_bfloat162(hlog10(a.x), hlog10(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2sin(__nv_bfloat162 a)   { return __nv_bfloat162(hsin(a.x), hsin(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2cos(__nv_bfloat162 a)   { return __nv_bfloat162(hcos(a.x), hcos(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2ceil(__nv_bfloat162 a)  { return __nv_bfloat162(hceil(a.x), hceil(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2floor(__nv_bfloat162 a) { return __nv_bfloat162(hfloor(a.x), hfloor(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2trunc(__nv_bfloat162 a) { return __nv_bfloat162(htrunc(a.x), htrunc(a.y)); }
__device__ __forceinline__ __nv_bfloat162 h2rint(__nv_bfloat162 a)  { return __nv_bfloat162(hrint(a.x), hrint(a.y)); }
#elif defined(__CUDACC__) || defined(__HIP__)
__device__ __nv_bfloat16 hrsqrt(__nv_bfloat16 x);
__device__ __nv_bfloat16 hsqrt(__nv_bfloat16 x);
__device__ __nv_bfloat16 hrcp(__nv_bfloat16 x);
__device__ __nv_bfloat16 hexp(__nv_bfloat16 x);
__device__ __nv_bfloat16 hexp2(__nv_bfloat16 x);
__device__ __nv_bfloat16 hexp10(__nv_bfloat16 x);
__device__ __nv_bfloat16 hlog(__nv_bfloat16 x);
__device__ __nv_bfloat16 hlog2(__nv_bfloat16 x);
__device__ __nv_bfloat16 hlog10(__nv_bfloat16 x);
__device__ __nv_bfloat16 hsin(__nv_bfloat16 x);
__device__ __nv_bfloat16 hcos(__nv_bfloat16 x);
__device__ __nv_bfloat16 hceil(__nv_bfloat16 x);
__device__ __nv_bfloat16 hfloor(__nv_bfloat16 x);
__device__ __nv_bfloat16 htrunc(__nv_bfloat16 x);
__device__ __nv_bfloat16 hrint(__nv_bfloat16 x);
__device__ __nv_bfloat162 h2rsqrt(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2sqrt(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2rcp(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2exp(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2exp2(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2exp10(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2log(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2log2(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2log10(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2sin(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2cos(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2ceil(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2floor(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2trunc(__nv_bfloat162 a);
__device__ __nv_bfloat162 h2rint(__nv_bfloat162 a);
#endif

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
