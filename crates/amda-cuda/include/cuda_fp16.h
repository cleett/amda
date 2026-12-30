/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room IEEE-754 binary16 (`__half`, `__half2`) arithmetic, conversions,
 * and C++ operators (`cuda_fp16.h`).
 */
#ifndef AMDA_STD_CUDA_FP16_H
#define AMDA_STD_CUDA_FP16_H

#include "amda_cuda_device.h"

#ifdef __cplusplus

__host__ __device__ __forceinline__ __half __ushort_as_half(unsigned short u) {
    return __half(__half_raw{u});
}
__host__ __device__ __forceinline__ unsigned short __half_as_ushort(__half h) {
    return h.__x;
}
__host__ __device__ __forceinline__ short __half_as_short(__half h) {
    return (short)h.__x;
}
__host__ __device__ __forceinline__ __half __short_as_half(short s) {
    return __half(__half_raw{(unsigned short)s});
}

__host__ __device__ __forceinline__ __half __float2half_rd(float v) {
    unsigned short h = __amda_f32_to_f16_bits(v);
    if (v != v) return __half(__half_raw{h});
    float r = __amda_f16_bits_to_f32(h);
    if (r > v) {
        if ((h & 0x7FFFu) == 0u) return __half(__half_raw{0x8001u});
        h = (unsigned short)((h & 0x8000u) ? (h + 1u) : (h - 1u));
    }
    return __half(__half_raw{h});
}
__host__ __device__ __forceinline__ __half __float2half_ru(float v) {
    unsigned short h = __amda_f32_to_f16_bits(v);
    if (v != v) return __half(__half_raw{h});
    float r = __amda_f16_bits_to_f32(h);
    if (r < v) {
        if ((h & 0x7FFFu) == 0u) return __half(__half_raw{0x0001u});
        h = (unsigned short)((h & 0x8000u) ? (h - 1u) : (h + 1u));
    }
    return __half(__half_raw{h});
}
__host__ __device__ __forceinline__ __half __float2half_rz(float v) {
    unsigned short h = __amda_f32_to_f16_bits(v);
    if (v != v) return __half(__half_raw{h});
    float r = __amda_f16_bits_to_f32(h);
    if (((v >= 0.0f && r > v) || (v < 0.0f && r < v)) && (h & 0x7FFFu) != 0u) {
        h = (unsigned short)(h - 1u);
    }
    return __half(__half_raw{h});
}
__host__ __device__ __forceinline__ __half __double2half(double d) { return __float2half((float)d); }

__host__ __device__ __forceinline__ int __half2int_rn(__half h) { return (int)__builtin_rintf(__half2float(h)); }
__host__ __device__ __forceinline__ int __half2int_rz(__half h) { return (int)__builtin_truncf(__half2float(h)); }
__host__ __device__ __forceinline__ int __half2int_rd(__half h) { return (int)__builtin_floorf(__half2float(h)); }
__host__ __device__ __forceinline__ int __half2int_ru(__half h) { return (int)__builtin_ceilf(__half2float(h)); }
__host__ __device__ __forceinline__ unsigned int __half2uint_rn(__half h) { return (unsigned int)__builtin_rintf(__half2float(h)); }
__host__ __device__ __forceinline__ unsigned int __half2uint_rz(__half h) { return (unsigned int)__builtin_truncf(__half2float(h)); }
__host__ __device__ __forceinline__ unsigned int __half2uint_rd(__half h) { return (unsigned int)__builtin_floorf(__half2float(h)); }
__host__ __device__ __forceinline__ unsigned int __half2uint_ru(__half h) { return (unsigned int)__builtin_ceilf(__half2float(h)); }
__host__ __device__ __forceinline__ short __half2short_rn(__half h) { return (short)__half2int_rn(h); }
__host__ __device__ __forceinline__ short __half2short_rz(__half h) { return (short)__half2int_rz(h); }
__host__ __device__ __forceinline__ short __half2short_rd(__half h) { return (short)__half2int_rd(h); }
__host__ __device__ __forceinline__ short __half2short_ru(__half h) { return (short)__half2int_ru(h); }
__host__ __device__ __forceinline__ unsigned short __half2ushort_rn(__half h) { return (unsigned short)__half2uint_rn(h); }
__host__ __device__ __forceinline__ unsigned short __half2ushort_rz(__half h) { return (unsigned short)__half2uint_rz(h); }
__host__ __device__ __forceinline__ unsigned short __half2ushort_rd(__half h) { return (unsigned short)__half2uint_rd(h); }
__host__ __device__ __forceinline__ unsigned short __half2ushort_ru(__half h) { return (unsigned short)__half2uint_ru(h); }
__host__ __device__ __forceinline__ long long __half2ll_rn(__half h) { return (long long)__builtin_rintf(__half2float(h)); }
__host__ __device__ __forceinline__ long long __half2ll_rz(__half h) { return (long long)__builtin_truncf(__half2float(h)); }
__host__ __device__ __forceinline__ long long __half2ll_rd(__half h) { return (long long)__builtin_floorf(__half2float(h)); }
__host__ __device__ __forceinline__ long long __half2ll_ru(__half h) { return (long long)__builtin_ceilf(__half2float(h)); }
__host__ __device__ __forceinline__ unsigned long long __half2ull_rn(__half h) { return (unsigned long long)__builtin_rintf(__half2float(h)); }
__host__ __device__ __forceinline__ unsigned long long __half2ull_rz(__half h) { return (unsigned long long)__builtin_truncf(__half2float(h)); }
__host__ __device__ __forceinline__ unsigned long long __half2ull_rd(__half h) { return (unsigned long long)__builtin_floorf(__half2float(h)); }
__host__ __device__ __forceinline__ unsigned long long __half2ull_ru(__half h) { return (unsigned long long)__builtin_ceilf(__half2float(h)); }

__host__ __device__ __forceinline__ __half __int2half_rn(int n) { return __float2half_rn((float)n); }
__host__ __device__ __forceinline__ __half __int2half_rz(int n) { return __float2half_rz((float)n); }
__host__ __device__ __forceinline__ __half __int2half_rd(int n) { return __float2half_rd((float)n); }
__host__ __device__ __forceinline__ __half __int2half_ru(int n) { return __float2half_ru((float)n); }
__host__ __device__ __forceinline__ __half __uint2half_rn(unsigned int n) { return __float2half_rn((float)n); }
__host__ __device__ __forceinline__ __half __uint2half_rz(unsigned int n) { return __float2half_rz((float)n); }
__host__ __device__ __forceinline__ __half __uint2half_rd(unsigned int n) { return __float2half_rd((float)n); }
__host__ __device__ __forceinline__ __half __uint2half_ru(unsigned int n) { return __float2half_ru((float)n); }
__host__ __device__ __forceinline__ __half __short2half_rn(short n) { return __float2half_rn((float)n); }
__host__ __device__ __forceinline__ __half __short2half_rz(short n) { return __float2half_rz((float)n); }
__host__ __device__ __forceinline__ __half __short2half_rd(short n) { return __float2half_rd((float)n); }
__host__ __device__ __forceinline__ __half __short2half_ru(short n) { return __float2half_ru((float)n); }
__host__ __device__ __forceinline__ __half __ushort2half_rn(unsigned short n) { return __float2half_rn((float)n); }
__host__ __device__ __forceinline__ __half __ushort2half_rz(unsigned short n) { return __float2half_rz((float)n); }
__host__ __device__ __forceinline__ __half __ushort2half_rd(unsigned short n) { return __float2half_rd((float)n); }
__host__ __device__ __forceinline__ __half __ushort2half_ru(unsigned short n) { return __float2half_ru((float)n); }
__host__ __device__ __forceinline__ __half __ll2half_rn(long long n) { return __float2half_rn((float)n); }
__host__ __device__ __forceinline__ __half __ll2half_rz(long long n) { return __float2half_rz((float)n); }
__host__ __device__ __forceinline__ __half __ll2half_rd(long long n) { return __float2half_rd((float)n); }
__host__ __device__ __forceinline__ __half __ll2half_ru(long long n) { return __float2half_ru((float)n); }
__host__ __device__ __forceinline__ __half __ull2half_rn(unsigned long long n) { return __float2half_rn((float)n); }
__host__ __device__ __forceinline__ __half __ull2half_rz(unsigned long long n) { return __float2half_rz((float)n); }
__host__ __device__ __forceinline__ __half __ull2half_rd(unsigned long long n) { return __float2half_rd((float)n); }
__host__ __device__ __forceinline__ __half __ull2half_ru(unsigned long long n) { return __float2half_ru((float)n); }

__host__ __device__ __forceinline__ __half2 __floats2half2_rn(float a, float b) {
    return __half2(__float2half(a), __float2half(b));
}
__host__ __device__ __forceinline__ __half2 __float22half2_rn(float2 a) {
    return __floats2half2_rn(a.x, a.y);
}
__host__ __device__ __forceinline__ __half __low2half(__half2 a) { return a.x; }
__host__ __device__ __forceinline__ __half __high2half(__half2 a) { return a.y; }
__host__ __device__ __forceinline__ __half2 make_half2(__half a, __half b) { return __half2(a, b); }

__host__ __device__ __forceinline__ __half __hadd(__half a, __half b) {
    return __float2half(__half2float(a) + __half2float(b));
}
__host__ __device__ __forceinline__ __half __hadd_rn(__half a, __half b) {
    return __hadd(a, b);
}
__host__ __device__ __forceinline__ __half __hsub(__half a, __half b) {
    return __float2half(__half2float(a) - __half2float(b));
}
__host__ __device__ __forceinline__ __half __hsub_rn(__half a, __half b) {
    return __hsub(a, b);
}
__host__ __device__ __forceinline__ __half __hmul(__half a, __half b) {
    return __float2half(__half2float(a) * __half2float(b));
}
__host__ __device__ __forceinline__ __half __hmul_rn(__half a, __half b) {
    return __hmul(a, b);
}
__host__ __device__ __forceinline__ __half __hdiv(__half a, __half b) {
    return __float2half(__half2float(a) / __half2float(b));
}
__host__ __device__ __forceinline__ __half __hneg(__half a) {
    return __half(__half_raw{(unsigned short)(a.__x ^ 0x8000u)});
}
__host__ __device__ __forceinline__ __half __habs(__half a) {
    return __half(__half_raw{(unsigned short)(a.__x & 0x7FFFu)});
}
__host__ __device__ __forceinline__ __half __hfma(__half a, __half b, __half c) {
    return __float2half(__builtin_fmaf(__half2float(a), __half2float(b), __half2float(c)));
}
__host__ __device__ __forceinline__ __half __hmax(__half a, __half b) {
    return __float2half(__builtin_fmaxf(__half2float(a), __half2float(b)));
}
__host__ __device__ __forceinline__ __half __hmin(__half a, __half b) {
    return __float2half(__builtin_fminf(__half2float(a), __half2float(b)));
}

__host__ __device__ __forceinline__ bool __heq(__half a, __half b) { return __half2float(a) == __half2float(b); }
__host__ __device__ __forceinline__ bool __hne(__half a, __half b) { return __half2float(a) != __half2float(b); }
__host__ __device__ __forceinline__ bool __hlt(__half a, __half b) { return __half2float(a) <  __half2float(b); }
__host__ __device__ __forceinline__ bool __hle(__half a, __half b) { return __half2float(a) <= __half2float(b); }
__host__ __device__ __forceinline__ bool __hgt(__half a, __half b) { return __half2float(a) >  __half2float(b); }
__host__ __device__ __forceinline__ bool __hge(__half a, __half b) { return __half2float(a) >= __half2float(b); }
__host__ __device__ __forceinline__ bool __hisnan(__half a) {
    return ((a.__x & 0x7C00u) == 0x7C00u) && ((a.__x & 0x03FFu) != 0u);
}
__host__ __device__ __forceinline__ int __hisinf(__half a) {
    if ((a.__x & 0x7FFFu) != 0x7C00u) return 0;
    return (a.__x & 0x8000u) ? -1 : 1;
}
__host__ __device__ __forceinline__ __half __hmax_nan(__half a, __half b) {
    if (__hisnan(a)) return a;
    if (__hisnan(b)) return b;
    return __hmax(a, b);
}
__host__ __device__ __forceinline__ __half __hmin_nan(__half a, __half b) {
    if (__hisnan(a)) return a;
    if (__hisnan(b)) return b;
    return __hmin(a, b);
}
__host__ __device__ __forceinline__ __half2 __hmax2(__half2 a, __half2 b) {
    return __half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
}
__host__ __device__ __forceinline__ __half2 __hmin2(__half2 a, __half2 b) {
    return __half2(__hmin(a.x, b.x), __hmin(a.y, b.y));
}
__host__ __device__ __forceinline__ __half2 __hmax2_nan(__half2 a, __half2 b) {
    return __half2(__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y));
}
__host__ __device__ __forceinline__ __half2 __hmin2_nan(__half2 a, __half2 b) {
    return __half2(__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y));
}

__host__ __device__ __forceinline__ __half2 __hadd2(__half2 a, __half2 b) {
    return __half2(__hadd(a.x, b.x), __hadd(a.y, b.y));
}
__host__ __device__ __forceinline__ __half2 __hadd2_rn(__half2 a, __half2 b) {
    return __hadd2(a, b);
}
__host__ __device__ __forceinline__ __half2 __hsub2(__half2 a, __half2 b) {
    return __half2(__hsub(a.x, b.x), __hsub(a.y, b.y));
}
__host__ __device__ __forceinline__ __half2 __hsub2_rn(__half2 a, __half2 b) {
    return __hsub2(a, b);
}
__host__ __device__ __forceinline__ __half2 __hmul2(__half2 a, __half2 b) {
    return __half2(__hmul(a.x, b.x), __hmul(a.y, b.y));
}
__host__ __device__ __forceinline__ __half2 __hmul2_rn(__half2 a, __half2 b) {
    return __hmul2(a, b);
}
__host__ __device__ __forceinline__ __half2 __h2div(__half2 a, __half2 b) {
    return __half2(__hdiv(a.x, b.x), __hdiv(a.y, b.y));
}
__host__ __device__ __forceinline__ __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
    return __half2(__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y));
}
__host__ __device__ __forceinline__ __half2 __hneg2(__half2 a) {
    return __half2(__hneg(a.x), __hneg(a.y));
}
__host__ __device__ __forceinline__ __half2 __habs2(__half2 a) {
    return __half2(__habs(a.x), __habs(a.y));
}

#if AMDA_ON_DEVICE
__device__ __forceinline__ __half hrsqrt(__half x) { return __float2half(rsqrtf(__half2float(x))); }
__device__ __forceinline__ __half hsqrt(__half x)  { return __float2half(sqrtf(__half2float(x))); }
__device__ __forceinline__ __half hrcp(__half x)   { return __float2half(1.0f / __half2float(x)); }
__device__ __forceinline__ __half hexp(__half x)   { return __float2half(__expf(__half2float(x))); }
__device__ __forceinline__ __half hexp2(__half x)  { return __float2half(exp2f(__half2float(x))); }
__device__ __forceinline__ __half hexp10(__half x) { return __float2half(exp2f(__half2float(x) * 3.321928094887362f)); }
__device__ __forceinline__ __half hlog(__half x)   { return __float2half(__logf(__half2float(x))); }
__device__ __forceinline__ __half hlog2(__half x)  { return __float2half(__log2f(__half2float(x))); }
__device__ __forceinline__ __half hlog10(__half x) { return __float2half(log10f(__half2float(x))); }
__device__ __forceinline__ __half hsin(__half x)   { return __float2half(__sinf(__half2float(x))); }
__device__ __forceinline__ __half hcos(__half x)   { return __float2half(__cosf(__half2float(x))); }
__device__ __forceinline__ __half hceil(__half x)  { return __float2half(ceilf(__half2float(x))); }
__device__ __forceinline__ __half hfloor(__half x) { return __float2half(floorf(__half2float(x))); }
__device__ __forceinline__ __half htrunc(__half x) { return __float2half(truncf(__half2float(x))); }
__device__ __forceinline__ __half hrint(__half x)  { return __float2half(rintf(__half2float(x))); }

__device__ __forceinline__ __half2 h2rsqrt(__half2 a) { return __half2(hrsqrt(a.x), hrsqrt(a.y)); }
__device__ __forceinline__ __half2 h2sqrt(__half2 a)  { return __half2(hsqrt(a.x), hsqrt(a.y)); }
__device__ __forceinline__ __half2 h2rcp(__half2 a)   { return __half2(hrcp(a.x), hrcp(a.y)); }
__device__ __forceinline__ __half2 h2exp(__half2 a)   { return __half2(hexp(a.x), hexp(a.y)); }
__device__ __forceinline__ __half2 h2exp2(__half2 a)  { return __half2(hexp2(a.x), hexp2(a.y)); }
__device__ __forceinline__ __half2 h2exp10(__half2 a) { return __half2(hexp10(a.x), hexp10(a.y)); }
__device__ __forceinline__ __half2 h2log(__half2 a)   { return __half2(hlog(a.x), hlog(a.y)); }
__device__ __forceinline__ __half2 h2log2(__half2 a)  { return __half2(hlog2(a.x), hlog2(a.y)); }
__device__ __forceinline__ __half2 h2log10(__half2 a) { return __half2(hlog10(a.x), hlog10(a.y)); }
__device__ __forceinline__ __half2 h2sin(__half2 a)   { return __half2(hsin(a.x), hsin(a.y)); }
__device__ __forceinline__ __half2 h2cos(__half2 a)   { return __half2(hcos(a.x), hcos(a.y)); }
__device__ __forceinline__ __half2 h2ceil(__half2 a)  { return __half2(hceil(a.x), hceil(a.y)); }
__device__ __forceinline__ __half2 h2floor(__half2 a) { return __half2(hfloor(a.x), hfloor(a.y)); }
__device__ __forceinline__ __half2 h2trunc(__half2 a) { return __half2(htrunc(a.x), htrunc(a.y)); }
__device__ __forceinline__ __half2 h2rint(__half2 a)  { return __half2(hrint(a.x), hrint(a.y)); }
#elif defined(__CUDACC__) || defined(__HIP__)
__device__ __half hrsqrt(__half x);
__device__ __half hsqrt(__half x);
__device__ __half hrcp(__half x);
__device__ __half hexp(__half x);
__device__ __half hexp2(__half x);
__device__ __half hexp10(__half x);
__device__ __half hlog(__half x);
__device__ __half hlog2(__half x);
__device__ __half hlog10(__half x);
__device__ __half hsin(__half x);
__device__ __half hcos(__half x);
__device__ __half hceil(__half x);
__device__ __half hfloor(__half x);
__device__ __half htrunc(__half x);
__device__ __half hrint(__half x);
__device__ __half2 h2rsqrt(__half2 a);
__device__ __half2 h2sqrt(__half2 a);
__device__ __half2 h2rcp(__half2 a);
__device__ __half2 h2exp(__half2 a);
__device__ __half2 h2exp2(__half2 a);
__device__ __half2 h2exp10(__half2 a);
__device__ __half2 h2log(__half2 a);
__device__ __half2 h2log2(__half2 a);
__device__ __half2 h2log10(__half2 a);
__device__ __half2 h2sin(__half2 a);
__device__ __half2 h2cos(__half2 a);
__device__ __half2 h2ceil(__half2 a);
__device__ __half2 h2floor(__half2 a);
__device__ __half2 h2trunc(__half2 a);
__device__ __half2 h2rint(__half2 a);
#endif

#ifndef __CUDA_NO_HALF_OPERATORS__
__host__ __device__ __forceinline__ __half operator+(__half a, __half b) { return __hadd(a, b); }
__host__ __device__ __forceinline__ __half operator-(__half a, __half b) { return __hsub(a, b); }
__host__ __device__ __forceinline__ __half operator*(__half a, __half b) { return __hmul(a, b); }
__host__ __device__ __forceinline__ __half operator/(__half a, __half b) { return __hdiv(a, b); }
__host__ __device__ __forceinline__ __half operator-(__half a) { return __hneg(a); }
__host__ __device__ __forceinline__ __half &operator+=(__half &a, const __half &b) { a = __hadd(a, b); return a; }
__host__ __device__ __forceinline__ __half &operator-=(__half &a, const __half &b) { a = __hsub(a, b); return a; }
__host__ __device__ __forceinline__ __half &operator*=(__half &a, const __half &b) { a = __hmul(a, b); return a; }
__host__ __device__ __forceinline__ __half &operator/=(__half &a, const __half &b) { a = __hdiv(a, b); return a; }
__host__ __device__ __forceinline__ bool operator==(__half a, __half b) { return __heq(a, b); }
__host__ __device__ __forceinline__ bool operator!=(__half a, __half b) { return __hne(a, b); }
__host__ __device__ __forceinline__ bool operator<(__half a, __half b)  { return __hlt(a, b); }
__host__ __device__ __forceinline__ bool operator<=(__half a, __half b) { return __hle(a, b); }
__host__ __device__ __forceinline__ bool operator>(__half a, __half b)  { return __hgt(a, b); }
__host__ __device__ __forceinline__ bool operator>=(__half a, __half b) { return __hge(a, b); }
#endif /* __CUDA_NO_HALF_OPERATORS__ */

#ifndef __CUDA_NO_HALF2_OPERATORS__
__host__ __device__ __forceinline__ __half2 operator+(__half2 a, __half2 b) { return __hadd2(a, b); }
__host__ __device__ __forceinline__ __half2 operator-(__half2 a, __half2 b) { return __hsub2(a, b); }
__host__ __device__ __forceinline__ __half2 operator*(__half2 a, __half2 b) { return __hmul2(a, b); }
__host__ __device__ __forceinline__ __half2 operator/(__half2 a, __half2 b) { return __h2div(a, b); }
__host__ __device__ __forceinline__ __half2 operator-(__half2 a) { return __hneg2(a); }
__host__ __device__ __forceinline__ __half2 &operator+=(__half2 &a, const __half2 &b) { a = __hadd2(a, b); return a; }
__host__ __device__ __forceinline__ __half2 &operator-=(__half2 &a, const __half2 &b) { a = __hsub2(a, b); return a; }
__host__ __device__ __forceinline__ __half2 &operator*=(__half2 &a, const __half2 &b) { a = __hmul2(a, b); return a; }
__host__ __device__ __forceinline__ __half2 &operator/=(__half2 &a, const __half2 &b) { a = __h2div(a, b); return a; }
__host__ __device__ __forceinline__ bool operator==(__half2 a, __half2 b) { return __heq(a.x, b.x) && __heq(a.y, b.y); }
__host__ __device__ __forceinline__ bool operator!=(__half2 a, __half2 b) { return !(__heq(a.x, b.x) && __heq(a.y, b.y)); }
#endif /* __CUDA_NO_HALF2_OPERATORS__ */

#endif /* __cplusplus */

#endif /* AMDA_STD_CUDA_FP16_H */
