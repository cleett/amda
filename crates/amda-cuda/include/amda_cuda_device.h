/*
 * Copyright 2026 AMDA Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Clean-room CUDA/AMDGPU device & host C++ header for compiling `.cu` sources
 * directly via upstream Clang (`-x cuda -nocudainc -nocudalib` and
 * `-x hip -nogpuinc -nogpulib --offload-device-only`) with zero `nvcc` and
 * zero NVIDIA CUDA Toolkit headers.
 */

#ifndef AMDA_CUDA_DEVICE_H
#define AMDA_CUDA_DEVICE_H

#if defined(__cplusplus) && defined(__has_include)
#if __has_include(<stdlib.h>)
/* Satisfies Clang 20-23 + GCC 13 `cuda_wrappers/new` referencing `::malloc`/`::free`. */
#include <stdlib.h>
#endif
#if __has_include(<limits.h>)
#include <limits.h>
#endif
#endif

#ifdef __cplusplus
using size_t = decltype(sizeof(0));
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || (defined(__AMDGCN__) && !defined(__HIP__)) || defined(__NVPTX__)
#define AMDA_ON_DEVICE 1
#else
#define AMDA_ON_DEVICE 0
#endif

#if defined(__cplusplus) && defined(__has_include)
/* Provide host math/string declarations in CUDA/HIP host and device passes (matching nvcc
   and `<stdlib.h>` above) so host calls like `log2(double)` and `memset(...)` parsed during
   device passes never resolve solely to `__device__` overloads. */
#if __has_include(<cmath>)
#include <cmath>
#elif __has_include(<math.h>)
#include <math.h>
#endif
#if __has_include(<string.h>)
#include <string.h>
#endif
#endif

#if defined(__CUDACC__) || defined(__NVPTX__)
/* Advertise CUDA 12.6 (not 12.8) so CUTLASS/TileLang enable `<cuda_fp8.h>` without requesting `<cuda_fp4.h>`. */
#ifndef __CUDACC_VER_MAJOR__
#define __CUDACC_VER_MAJOR__ 12
#endif
#ifndef __CUDACC_VER_MINOR__
#define __CUDACC_VER_MINOR__ 6
#endif
#ifndef __CUDACC_VER_BUILD__
#define __CUDACC_VER_BUILD__ 85
#endif
#endif

#if defined(__CUDACC__) || defined(__HIP__) || AMDA_ON_DEVICE
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __constant__
#define __constant__ __attribute__((constant))
#endif
#ifndef __managed__
#define __managed__ __attribute__((managed))
#endif
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
#ifndef __launch_bounds__
#if AMDA_ON_DEVICE && defined(__AMDGCN__)
#define __AMDA_LB_1(maxT) __attribute__((amdgpu_flat_work_group_size(1, (maxT))))
#define __AMDA_LB_2(maxT, minB) __attribute__((amdgpu_flat_work_group_size(1, (maxT))))
#define __AMDA_LB_3(maxT, minB, maxB) __attribute__((amdgpu_flat_work_group_size(1, (maxT))))
#define __AMDA_LB_SEL(_1, _2, _3, NAME, ...) NAME
#define __launch_bounds__(...) __AMDA_LB_SEL(__VA_ARGS__, __AMDA_LB_3, __AMDA_LB_2, __AMDA_LB_1)(__VA_ARGS__)
#else
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#endif
#endif
#else
#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __managed__
#define __managed__
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#endif

#ifndef __forceinline__
#define __forceinline__ __inline__ __attribute__((always_inline))
#endif

#include "amda_cuda.h"

#if defined(__HIP__) && defined(__cplusplus)
extern "C" {
unsigned int __hipPushCallConfiguration(
    dim3 gridDim,
    dim3 blockDim,
    size_t sharedMem = 0,
    cudaStream_t stream = 0
);
cudaError_t __hipPopCallConfiguration(
    dim3 *gridDim,
    dim3 *blockDim,
    size_t *sharedMem,
    cudaStream_t *stream
);
cudaError_t hipLaunchKernel(
    const void *func,
    dim3 gridDim,
    dim3 blockDim,
    void **args,
    size_t sharedMem = 0,
    cudaStream_t stream = 0
);
}
#endif

/* Standard vector types */
struct                              char1   { signed char x; };
struct __attribute__((aligned(2)))  char2   { signed char x, y; };
struct                              char3   { signed char x, y, z; };
struct __attribute__((aligned(4)))  char4   { signed char x, y, z, w; };
struct                              uchar1  { unsigned char x; };
struct __attribute__((aligned(2)))  uchar2  { unsigned char x, y; };
struct                              uchar3  { unsigned char x, y, z; };
struct __attribute__((aligned(4)))  uchar4  { unsigned char x, y, z, w; };
struct                              short1  { short x; };
struct __attribute__((aligned(4)))  short2  { short x, y; };
struct                              short3  { short x, y, z; };
struct __attribute__((aligned(8)))  short4  { short x, y, z, w; };
struct                              ushort1 { unsigned short x; };
struct __attribute__((aligned(4)))  ushort2 { unsigned short x, y; };
struct                              ushort3 { unsigned short x, y, z; };
struct __attribute__((aligned(8)))  ushort4 { unsigned short x, y, z, w; };
struct                              int1    { int x; };
struct __attribute__((aligned(8)))  int2    { int x, y; };
struct                              int3    { int x, y, z; };
struct __attribute__((aligned(16))) int4    { int x, y, z, w; };
struct                              uint1   { unsigned int x; };
struct __attribute__((aligned(8)))  uint2   { unsigned int x, y; };
struct                              uint3   { unsigned int x, y, z; };
struct __attribute__((aligned(16))) uint4   { unsigned int x, y, z, w; };
struct                              long1   { long x; };
struct __attribute__((aligned(2 * sizeof(long)))) long2  { long x, y; };
struct                              long3   { long x, y, z; };
struct __attribute__((aligned(4 * sizeof(long)))) long4  { long x, y, z, w; };
struct                              ulong1  { unsigned long x; };
struct __attribute__((aligned(2 * sizeof(unsigned long)))) ulong2 { unsigned long x, y; };
struct                              ulong3  { unsigned long x, y, z; };
struct __attribute__((aligned(16))) ulong4  { unsigned long x, y, z, w; };
struct                              longlong1  { long long x; };
struct __attribute__((aligned(16))) longlong2  { long long x, y; };
struct                              longlong3  { long long x, y, z; };
struct __attribute__((aligned(16))) longlong4  { long long x, y, z, w; };
struct                              ulonglong1 { unsigned long long x; };
struct __attribute__((aligned(16))) ulonglong2 { unsigned long long x, y; };
struct                              ulonglong3 { unsigned long long x, y, z; };
struct __attribute__((aligned(16))) ulonglong4 { unsigned long long x, y, z, w; };
struct                              float1  { float x; };
struct __attribute__((aligned(8)))  float2  { float x, y; };
struct                              float3  { float x, y, z; };
struct __attribute__((aligned(16))) float4  { float x, y, z, w; };
struct                              double1 { double x; };
struct __attribute__((aligned(16))) double2 { double x, y; };
struct                              double3 { double x, y, z; };
struct __attribute__((aligned(16))) double4 { double x, y, z, w; };

__host__ __device__ __forceinline__ char2 make_char2(signed char x, signed char y) { char2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ char4 make_char4(signed char x, signed char y, signed char z, signed char w) { char4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ uchar2 make_uchar2(unsigned char x, unsigned char y) { uchar2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w) { uchar4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ short2 make_short2(short x, short y) { short2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ short4 make_short4(short x, short y, short z, short w) { short4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ ushort2 make_ushort2(unsigned short x, unsigned short y) { ushort2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ ushort4 make_ushort4(unsigned short x, unsigned short y, unsigned short z, unsigned short w) { ushort4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ float2 make_float2(float x, float y) { float2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ float3 make_float3(float x, float y, float z) { float3 r = {x, y, z}; return r; }
__host__ __device__ __forceinline__ float4 make_float4(float x, float y, float z, float w) { float4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ double2 make_double2(double x, double y) { double2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ double4 make_double4(double x, double y, double z, double w) { double4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ int2 make_int2(int x, int y) { int2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ int3 make_int3(int x, int y, int z) { int3 r = {x, y, z}; return r; }
__host__ __device__ __forceinline__ int4 make_int4(int x, int y, int z, int w) { int4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ uint2 make_uint2(unsigned int x, unsigned int y) { uint2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { uint3 r = {x, y, z}; return r; }
__host__ __device__ __forceinline__ uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { uint4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ ulong2 make_ulong2(unsigned long x, unsigned long y) { ulong2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ ulong4 make_ulong4(unsigned long x, unsigned long y, unsigned long z, unsigned long w) { ulong4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ longlong2 make_longlong2(long long x, long long y) { longlong2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ ulonglong2 make_ulonglong2(unsigned long long x, unsigned long long y) { ulonglong2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ ulonglong4 make_ulonglong4(unsigned long long x, unsigned long long y, unsigned long long z, unsigned long long w) { ulonglong4 r = {x, y, z, w}; return r; }

/* Clean-room IEEE 754 binary16 (`__half` / `half`) */
struct __attribute__((aligned(2))) __half_raw {
    unsigned short x;
};
struct __attribute__((aligned(4))) __half2_raw {
    unsigned short x;
    unsigned short y;
};

__host__ __device__ __forceinline__ unsigned short __amda_f32_to_f16_bits(float v) {
#if defined(__AMDGCN__)
    _Float16 h = (_Float16)v;
    unsigned short out = 0;
    __builtin_memcpy(&out, &h, 2);
    return out;
#else
    uint32_t b = 0;
    __builtin_memcpy(&b, &v, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    uint32_t exp8 = (b >> 23) & 0xFFu;
    uint32_t m = b & 0x7FFFFFu;
    if (exp8 == 0xFFu) {
        return (unsigned short)(s | 0x7C00u | (m ? 0x0200u : 0u));
    }
    int32_t e = (int32_t)exp8 - 127 + 15;
    if (e <= 0) {
        if (e < -10) return (unsigned short)s;
        uint32_t m_full = m | 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t rem_mask = half_bit - 1u;
        uint32_t odd = (m_full >> shift) & 1u;
        uint32_t rounded = (m_full + half_bit - 1u + (((m_full & rem_mask) != 0u || odd != 0u) ? 1u : 0u)) >> shift;
        return (unsigned short)(s | rounded);
    }
    if (e >= 31) return (unsigned short)(s | 0x7C00u);
    uint32_t odd = (m >> 13) & 1u;
    uint32_t rounded = m + 0x0FFFu + odd;
    if (rounded >= 0x800000u) {
        rounded = 0u;
        e += 1;
        if (e >= 31) return (unsigned short)(s | 0x7C00u);
    }
    return (unsigned short)(s | ((uint32_t)e << 10) | (rounded >> 13));
#endif
}

__host__ __device__ __forceinline__ float __amda_f16_bits_to_f32(unsigned short raw) {
#if defined(__AMDGCN__)
    _Float16 h;
    __builtin_memcpy(&h, &raw, 2);
    return (float)h;
#else
    uint32_t s = (uint32_t)(raw & 0x8000u) << 16;
    uint32_t e = (raw >> 10) & 0x1Fu;
    uint32_t m = raw & 0x3FFu;
    uint32_t b = 0;
    if (e == 0) {
        if (m == 0) {
            b = s;
        } else {
            uint32_t exp_adj = 113u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                exp_adj -= 1u;
            }
            m &= 0x3FFu;
            b = s | (exp_adj << 23) | (m << 13);
        }
    } else if (e == 31) {
        b = s | 0x7F800000u | (m << 13);
    } else {
        b = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    __builtin_memcpy(&out, &b, 4);
    return out;
#endif
}

struct __attribute__((aligned(2))) __half {
    unsigned short __x;
    __host__ __device__ __half() = default;
    __host__ __device__ constexpr __half(const __half_raw &hr) : __x(hr.x) {}
    __host__ __device__ __forceinline__ __half(float f) : __x(__amda_f32_to_f16_bits(f)) {}
    __host__ __device__ __forceinline__ __half(double d) : __x(__amda_f32_to_f16_bits((float)d)) {}
    __host__ __device__ __forceinline__ __half(short v) : __x(__amda_f32_to_f16_bits((float)v)) {}
    __host__ __device__ __forceinline__ __half(unsigned short v) : __x(__amda_f32_to_f16_bits((float)v)) {}
    __host__ __device__ __forceinline__ __half(int v) : __x(__amda_f32_to_f16_bits((float)v)) {}
    __host__ __device__ __forceinline__ __half(unsigned int v) : __x(__amda_f32_to_f16_bits((float)v)) {}
    __host__ __device__ __forceinline__ __half(long v) : __x(__amda_f32_to_f16_bits((float)v)) {}
    __host__ __device__ __forceinline__ __half(unsigned long v) : __x(__amda_f32_to_f16_bits((float)v)) {}
    __host__ __device__ __forceinline__ __half(long long v) : __x(__amda_f32_to_f16_bits((float)v)) {}
    __host__ __device__ __forceinline__ __half(unsigned long long v) : __x(__amda_f32_to_f16_bits((float)v)) {}
    __host__ __device__ __forceinline__ operator float() const {
        return __amda_f16_bits_to_f32(__x);
    }
    __host__ __device__ constexpr operator __half_raw() const {
        return __half_raw{__x};
    }
};
typedef __half half;

__host__ __device__ __forceinline__ __half __float2half(float v) {
    return __half(v);
}
__host__ __device__ __forceinline__ __half __float2half_rn(float v) {
    return __half(v);
}

__host__ __device__ __forceinline__ float __half2float(__half h) {
    return __amda_f16_bits_to_f32(h.__x);
}

struct __attribute__((aligned(4))) __half2 {
    __half x, y;
    __host__ __device__ __half2() = default;
    __host__ __device__ constexpr __half2(__half a, __half b) : x(a), y(b) {}
    __host__ __device__ constexpr __half2(const __half2_raw &h2r)
        : x(__half_raw{h2r.x}), y(__half_raw{h2r.y}) {}
    __host__ __device__ constexpr operator __half2_raw() const {
        return __half2_raw{x.__x, y.__x};
    }
};
typedef __half2 half2;

__host__ __device__ __forceinline__ __half2 __halves2half2(__half a, __half b) {
    return __half2(a, b);
}
__host__ __device__ __forceinline__ __half2 __half2half2(__half a) {
    return __half2(a, a);
}
__host__ __device__ __forceinline__ __half2 __highs2half2(__half2 a, __half2 b) {
    return __half2(a.y, b.y);
}
__host__ __device__ __forceinline__ __half2 __lows2half2(__half2 a, __half2 b) {
    return __half2(a.x, b.x);
}
__host__ __device__ __forceinline__ __half2 __hgt2_mask(__half2 a, __half2 b) {
    return __half2(
        __half_raw{(unsigned short)((__half2float(a.x) > __half2float(b.x)) ? 0xFFFFu : 0u)},
        __half_raw{(unsigned short)((__half2float(a.y) > __half2float(b.y)) ? 0xFFFFu : 0u)}
    );
}
__host__ __device__ __forceinline__ __half2 __float2half2_rn(float a) {
    __half h = __float2half(a);
    return __half2(h, h);
}
__host__ __device__ __forceinline__ float __low2float(__half2 a) {
    return __half2float(a.x);
}
__host__ __device__ __forceinline__ float __high2float(__half2 a) {
    return __half2float(a.y);
}
__host__ __device__ __forceinline__ float2 __half22float2(__half2 a) {
    return make_float2(__half2float(a.x), __half2float(a.y));
}

#if AMDA_ON_DEVICE

#if defined(__AMDGCN__)

typedef const uint8_t __attribute__((address_space(4))) *__amda_const_as4_ptr;
typedef const uint16_t __attribute__((address_space(4))) *__amda_u16_as4_ptr;
typedef const uint32_t __attribute__((address_space(4))) *__amda_u32_as4_ptr;

__device__ __forceinline__ __amda_const_as4_ptr __amda_dispatch_ptr() {
    /* Read HSA AQL dispatch packet pointer directly from AMDGPU hardware SGPR s[0:1]
       only when referenced; using __builtin_amdgcn_dispatch_ptr() enables s[0:1] in `.kd`
       without appending any hidden implicit kernarg bytes! */
    return (__amda_const_as4_ptr)__builtin_amdgcn_dispatch_ptr();
}

struct __amda_thread_idx_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workitem_id_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workitem_id_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workitem_id_z(); } } z;
};
struct __amda_block_idx_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workgroup_id_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workgroup_id_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workgroup_id_z(); } } z;
};
struct __amda_block_dim_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 4)); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 6)); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 8)); } } z;
};
struct __amda_grid_dim_t {
    struct __x {
        __device__ __forceinline__ operator unsigned int() const {
            unsigned int bx = (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 4));
            unsigned int gx = *((__amda_u32_as4_ptr)(__amda_dispatch_ptr() + 12));
            return bx ? (gx / bx) : 0u;
        }
    } x;
    struct __y {
        __device__ __forceinline__ operator unsigned int() const {
            unsigned int by = (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 6));
            unsigned int gy = *((__amda_u32_as4_ptr)(__amda_dispatch_ptr() + 16));
            return by ? (gy / by) : 0u;
        }
    } y;
    struct __z {
        __device__ __forceinline__ operator unsigned int() const {
            unsigned int bz = (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 8));
            unsigned int gz = *((__amda_u32_as4_ptr)(__amda_dispatch_ptr() + 20));
            return bz ? (gz / bz) : 0u;
        }
    } z;
};

#if defined(__WAVE32__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32)
static constexpr int warpSize = 32;
#else
static constexpr int warpSize = 64;
#endif

__device__ __forceinline__ unsigned int __amda_lane_id() {
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    return __builtin_amdgcn_mbcnt_lo(~0u, 0u);
#else
    return __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
#endif
}

__device__ __forceinline__ void __syncthreads() {
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    __builtin_amdgcn_s_barrier();
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}
__device__ __forceinline__ void __syncwarp(unsigned int = 0xffffffffu) {
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}
__device__ __forceinline__ void __threadfence() {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
__device__ __forceinline__ void __threadfence_block() {
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
}
__device__ __forceinline__ void __threadfence_system() {
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
}

/* Warp shuffles supporting width <= 64 natively on Wave64 CDNA and width <= 32 on Wave32 RDNA.
   Use a single `unsigned long long` mask parameter so `int`, `unsigned int`, and 64-bit masks
   convert unambiguously in C++ overload resolution across all payload widths. */
__device__ __forceinline__ int __amda_shfl_b32_raw(int var, int src_lane) {
    return __builtin_amdgcn_ds_bpermute(src_lane << 2, var);
}
__device__ __forceinline__ int __shfl_xor_sync(unsigned long long, int var, int lane_mask, int width = 32) {
    int lid = (int)__amda_lane_id();
    int seg = lid & ~(width - 1);
    int dst = seg | ((lid & (width - 1)) ^ lane_mask);
    return __amda_shfl_b32_raw(var, dst);
}
__device__ __forceinline__ unsigned int __shfl_xor_sync(unsigned long long m, unsigned int var, int lane_mask, int width = 32) {
    return (unsigned int)__shfl_xor_sync(m, (int)var, lane_mask, width);
}
__device__ __forceinline__ unsigned long long __shfl_xor_sync(unsigned long long m, unsigned long long var, int lane_mask, int width = 32) {
    unsigned int lo = __shfl_xor_sync(m, (unsigned int)var, lane_mask, width);
    unsigned int hi = __shfl_xor_sync(m, (unsigned int)(var >> 32), lane_mask, width);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ __forceinline__ long long __shfl_xor_sync(unsigned long long m, long long var, int lane_mask, int width = 32) {
    return (long long)__shfl_xor_sync(m, (unsigned long long)var, lane_mask, width);
}
__device__ __forceinline__ long __shfl_xor_sync(unsigned long long m, long var, int lane_mask, int width = 32) {
    if (sizeof(long) == 8) return (long)__shfl_xor_sync(m, (unsigned long long)var, lane_mask, width);
    return (long)__shfl_xor_sync(m, (int)var, lane_mask, width);
}
__device__ __forceinline__ unsigned long __shfl_xor_sync(unsigned long long m, unsigned long var, int lane_mask, int width = 32) {
    if (sizeof(unsigned long) == 8) return (unsigned long)__shfl_xor_sync(m, (unsigned long long)var, lane_mask, width);
    return (unsigned long)__shfl_xor_sync(m, (unsigned int)var, lane_mask, width);
}
__device__ __forceinline__ float __shfl_xor_sync(unsigned long long m, float var, int lane_mask, int width = 32) {
    int iv = 0;
    __builtin_memcpy(&iv, &var, 4);
    int ir = __shfl_xor_sync(m, iv, lane_mask, width);
    float fr = 0.0f;
    __builtin_memcpy(&fr, &ir, 4);
    return fr;
}
__device__ __forceinline__ double __shfl_xor_sync(unsigned long long m, double var, int lane_mask, int width = 32) {
    unsigned long long iv = 0;
    __builtin_memcpy(&iv, &var, 8);
    unsigned long long ir = __shfl_xor_sync(m, iv, lane_mask, width);
    double dr = 0.0;
    __builtin_memcpy(&dr, &ir, 8);
    return dr;
}

__device__ __forceinline__ int __shfl_down_sync(unsigned long long, int var, unsigned int delta, int width = 32) {
    int lid = (int)__amda_lane_id();
    int seg = lid & ~(width - 1);
    int in_seg = lid & (width - 1);
    int cand = in_seg + (int)delta;
    int dst = seg | (cand < width ? cand : in_seg);
    return __amda_shfl_b32_raw(var, dst);
}
__device__ __forceinline__ unsigned int __shfl_down_sync(unsigned long long m, unsigned int var, unsigned int delta, int width = 32) {
    return (unsigned int)__shfl_down_sync(m, (int)var, delta, width);
}
__device__ __forceinline__ unsigned long long __shfl_down_sync(unsigned long long m, unsigned long long var, unsigned int delta, int width = 32) {
    unsigned int lo = __shfl_down_sync(m, (unsigned int)var, delta, width);
    unsigned int hi = __shfl_down_sync(m, (unsigned int)(var >> 32), delta, width);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ __forceinline__ long long __shfl_down_sync(unsigned long long m, long long var, unsigned int delta, int width = 32) {
    return (long long)__shfl_down_sync(m, (unsigned long long)var, delta, width);
}
__device__ __forceinline__ long __shfl_down_sync(unsigned long long m, long var, unsigned int delta, int width = 32) {
    if (sizeof(long) == 8) return (long)__shfl_down_sync(m, (unsigned long long)var, delta, width);
    return (long)__shfl_down_sync(m, (int)var, delta, width);
}
__device__ __forceinline__ unsigned long __shfl_down_sync(unsigned long long m, unsigned long var, unsigned int delta, int width = 32) {
    if (sizeof(unsigned long) == 8) return (unsigned long)__shfl_down_sync(m, (unsigned long long)var, delta, width);
    return (unsigned long)__shfl_down_sync(m, (unsigned int)var, delta, width);
}
__device__ __forceinline__ float __shfl_down_sync(unsigned long long m, float var, unsigned int delta, int width = 32) {
    int iv = 0;
    __builtin_memcpy(&iv, &var, 4);
    int ir = __shfl_down_sync(m, iv, delta, width);
    float fr = 0.0f;
    __builtin_memcpy(&fr, &ir, 4);
    return fr;
}
__device__ __forceinline__ double __shfl_down_sync(unsigned long long m, double var, unsigned int delta, int width = 32) {
    unsigned long long iv = 0;
    __builtin_memcpy(&iv, &var, 8);
    unsigned long long ir = __shfl_down_sync(m, iv, delta, width);
    double dr = 0.0;
    __builtin_memcpy(&dr, &ir, 8);
    return dr;
}

__device__ __forceinline__ int __shfl_up_sync(unsigned long long, int var, unsigned int delta, int width = 32) {
    int lid = (int)__amda_lane_id();
    int seg = lid & ~(width - 1);
    int in_seg = lid & (width - 1);
    int cand = in_seg - (int)delta;
    int dst = seg | (cand >= 0 ? cand : in_seg);
    return __amda_shfl_b32_raw(var, dst);
}
__device__ __forceinline__ unsigned int __shfl_up_sync(unsigned long long m, unsigned int var, unsigned int delta, int width = 32) {
    return (unsigned int)__shfl_up_sync(m, (int)var, delta, width);
}
__device__ __forceinline__ unsigned long long __shfl_up_sync(unsigned long long m, unsigned long long var, unsigned int delta, int width = 32) {
    unsigned int lo = __shfl_up_sync(m, (unsigned int)var, delta, width);
    unsigned int hi = __shfl_up_sync(m, (unsigned int)(var >> 32), delta, width);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ __forceinline__ long long __shfl_up_sync(unsigned long long m, long long var, unsigned int delta, int width = 32) {
    return (long long)__shfl_up_sync(m, (unsigned long long)var, delta, width);
}
__device__ __forceinline__ long __shfl_up_sync(unsigned long long m, long var, unsigned int delta, int width = 32) {
    if (sizeof(long) == 8) return (long)__shfl_up_sync(m, (unsigned long long)var, delta, width);
    return (long)__shfl_up_sync(m, (int)var, delta, width);
}
__device__ __forceinline__ unsigned long __shfl_up_sync(unsigned long long m, unsigned long var, unsigned int delta, int width = 32) {
    if (sizeof(unsigned long) == 8) return (unsigned long)__shfl_up_sync(m, (unsigned long long)var, delta, width);
    return (unsigned long)__shfl_up_sync(m, (unsigned int)var, delta, width);
}
__device__ __forceinline__ float __shfl_up_sync(unsigned long long m, float var, unsigned int delta, int width = 32) {
    int iv = 0;
    __builtin_memcpy(&iv, &var, 4);
    int ir = __shfl_up_sync(m, iv, delta, width);
    float fr = 0.0f;
    __builtin_memcpy(&fr, &ir, 4);
    return fr;
}
__device__ __forceinline__ double __shfl_up_sync(unsigned long long m, double var, unsigned int delta, int width = 32) {
    unsigned long long iv = 0;
    __builtin_memcpy(&iv, &var, 8);
    unsigned long long ir = __shfl_up_sync(m, iv, delta, width);
    double dr = 0.0;
    __builtin_memcpy(&dr, &ir, 8);
    return dr;
}

__device__ __forceinline__ int __shfl_sync(unsigned long long, int var, int src_lane, int width = 32) {
    int lid = (int)__amda_lane_id();
    int seg = lid & ~(width - 1);
    int dst = seg | (src_lane & (width - 1));
    return __amda_shfl_b32_raw(var, dst);
}
__device__ __forceinline__ unsigned int __shfl_sync(unsigned long long m, unsigned int var, int src_lane, int width = 32) {
    return (unsigned int)__shfl_sync(m, (int)var, src_lane, width);
}
__device__ __forceinline__ unsigned long long __shfl_sync(unsigned long long m, unsigned long long var, int src_lane, int width = 32) {
    unsigned int lo = __shfl_sync(m, (unsigned int)var, src_lane, width);
    unsigned int hi = __shfl_sync(m, (unsigned int)(var >> 32), src_lane, width);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ __forceinline__ long long __shfl_sync(unsigned long long m, long long var, int src_lane, int width = 32) {
    return (long long)__shfl_sync(m, (unsigned long long)var, src_lane, width);
}
__device__ __forceinline__ long __shfl_sync(unsigned long long m, long var, int src_lane, int width = 32) {
    if (sizeof(long) == 8) return (long)__shfl_sync(m, (unsigned long long)var, src_lane, width);
    return (long)__shfl_sync(m, (int)var, src_lane, width);
}
__device__ __forceinline__ unsigned long __shfl_sync(unsigned long long m, unsigned long var, int src_lane, int width = 32) {
    if (sizeof(unsigned long) == 8) return (unsigned long)__shfl_sync(m, (unsigned long long)var, src_lane, width);
    return (unsigned long)__shfl_sync(m, (unsigned int)var, src_lane, width);
}
__device__ __forceinline__ float __shfl_sync(unsigned long long m, float var, int src_lane, int width = 32) {
    int iv = 0;
    __builtin_memcpy(&iv, &var, 4);
    int ir = __shfl_sync(m, iv, src_lane, width);
    float fr = 0.0f;
    __builtin_memcpy(&fr, &ir, 4);
    return fr;
}
__device__ __forceinline__ double __shfl_sync(unsigned long long m, double var, int src_lane, int width = 32) {
    unsigned long long iv = 0;
    __builtin_memcpy(&iv, &var, 8);
    unsigned long long ir = __shfl_sync(m, iv, src_lane, width);
    double dr = 0.0;
    __builtin_memcpy(&dr, &ir, 8);
    return dr;
}

/* Warp vote & match intrinsics on AMDGPU (Wave32 vs Wave64). */
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
__device__ __forceinline__ unsigned int __activemask() {
    return __builtin_amdgcn_ballot_w32(1);
}
__device__ __forceinline__ unsigned int __ballot_sync(unsigned long long mask, int pred) {
    return __builtin_amdgcn_ballot_w32(pred != 0) & (unsigned int)mask;
}
__device__ __forceinline__ int __all_sync(unsigned long long mask, int pred) {
    unsigned int active = __activemask() & (unsigned int)mask;
    return (__ballot_sync(mask, pred) & active) == active;
}
__device__ __forceinline__ int __any_sync(unsigned long long mask, int pred) {
    return __ballot_sync(mask, pred) != 0u;
}
template <typename T>
__device__ __forceinline__ unsigned int __match_any_sync(unsigned long long mask, T value) {
    unsigned int active = __activemask() & (unsigned int)mask;
    unsigned int matched = 0u;
    unsigned int pending = active;
    while (pending) {
        int leader = __builtin_ctz(pending);
        T leader_val = __shfl_sync(active, value, leader, 32);
        unsigned int m = __builtin_amdgcn_ballot_w32(value == leader_val) & pending;
        if (value == leader_val) matched = m;
        pending &= ~m;
    }
    return matched;
}
#else
__device__ __forceinline__ unsigned long long __activemask() {
    return __builtin_amdgcn_ballot_w64(1);
}
__device__ __forceinline__ unsigned long long __ballot_sync(unsigned long long mask, int pred) {
    return __builtin_amdgcn_ballot_w64(pred != 0) & mask;
}
__device__ __forceinline__ int __all_sync(unsigned long long mask, int pred) {
    unsigned long long active = __activemask() & mask;
    return (__ballot_sync(mask, pred) & active) == active;
}
__device__ __forceinline__ int __any_sync(unsigned long long mask, int pred) {
    return __ballot_sync(mask, pred) != 0ull;
}
template <typename T>
__device__ __forceinline__ unsigned long long __match_any_sync(unsigned long long mask, T value) {
    unsigned long long active = __activemask() & mask;
    unsigned long long matched = 0ull;
    unsigned long long pending = active;
    while (pending) {
        int leader = __builtin_ctzll(pending);
        T leader_val = __shfl_sync(active, value, leader, 64);
        unsigned long long m = __builtin_amdgcn_ballot_w64(value == leader_val) & pending;
        if (value == leader_val) matched = m;
        pending &= ~m;
    }
    return matched;
}
#endif

__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1030__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return c + ((int)(signed char)(a) * (int)(signed char)(b))
             + ((int)(signed char)(a >> 8) * (int)(signed char)(b >> 8))
             + ((int)(signed char)(a >> 16) * (int)(signed char)(b >> 16))
             + ((int)(signed char)(a >> 24) * (int)(signed char)(b >> 24));
#endif
}

#else /* __NVPTX__ */

struct __amda_thread_idx_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_tid_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_tid_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_tid_z(); } } z;
};
struct __amda_block_idx_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ctaid_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ctaid_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ctaid_z(); } } z;
};
struct __amda_block_dim_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ntid_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ntid_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ntid_z(); } } z;
};
struct __amda_grid_dim_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_nctaid_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_nctaid_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_nctaid_z(); } } z;
};
static constexpr int warpSize = 32;

/* __syncthreads() is already a Clang builtin in -x cuda (__NVPTX__) mode */
__device__ __forceinline__ void __syncwarp(unsigned int = 0xffffffffu) {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}
__device__ __forceinline__ void __threadfence() { __nvvm_membar_gl(); }
__device__ __forceinline__ void __threadfence_block() { __nvvm_membar_cta(); }
__device__ __forceinline__ void __threadfence_system() { __nvvm_membar_sys(); }

__device__ __forceinline__ int __shfl_xor_sync(unsigned long long mask, int var, int lane_mask, int width = 32) {
    int ret;
    unsigned int m32 = (unsigned int)mask;
    int c = ((32 - width) << 8) | 0x1f;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, %3, %4;" : "=r"(ret) : "r"(var), "r"(lane_mask), "r"(c), "r"(m32));
    return ret;
}
__device__ __forceinline__ unsigned int __shfl_xor_sync(unsigned long long m, unsigned int var, int lane_mask, int width = 32) {
    return (unsigned int)__shfl_xor_sync(m, (int)var, lane_mask, width);
}
__device__ __forceinline__ unsigned long long __shfl_xor_sync(unsigned long long m, unsigned long long var, int lane_mask, int width = 32) {
    unsigned int lo = __shfl_xor_sync(m, (unsigned int)var, lane_mask, width);
    unsigned int hi = __shfl_xor_sync(m, (unsigned int)(var >> 32), lane_mask, width);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ __forceinline__ long long __shfl_xor_sync(unsigned long long m, long long var, int lane_mask, int width = 32) {
    return (long long)__shfl_xor_sync(m, (unsigned long long)var, lane_mask, width);
}
__device__ __forceinline__ long __shfl_xor_sync(unsigned long long m, long var, int lane_mask, int width = 32) {
    if (sizeof(long) == 8) return (long)__shfl_xor_sync(m, (unsigned long long)var, lane_mask, width);
    return (long)__shfl_xor_sync(m, (int)var, lane_mask, width);
}
__device__ __forceinline__ unsigned long __shfl_xor_sync(unsigned long long m, unsigned long var, int lane_mask, int width = 32) {
    if (sizeof(unsigned long) == 8) return (unsigned long)__shfl_xor_sync(m, (unsigned long long)var, lane_mask, width);
    return (unsigned long)__shfl_xor_sync(m, (unsigned int)var, lane_mask, width);
}
__device__ __forceinline__ float __shfl_xor_sync(unsigned long long mask, float var, int lane_mask, int width = 32) {
    float ret;
    unsigned int m32 = (unsigned int)mask;
    int c = ((32 - width) << 8) | 0x1f;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, %3, %4;" : "=f"(ret) : "f"(var), "r"(lane_mask), "r"(c), "r"(m32));
    return ret;
}
__device__ __forceinline__ double __shfl_xor_sync(unsigned long long m, double var, int lane_mask, int width = 32) {
    unsigned long long iv = 0;
    __builtin_memcpy(&iv, &var, 8);
    unsigned long long ir = __shfl_xor_sync(m, iv, lane_mask, width);
    double dr = 0.0;
    __builtin_memcpy(&dr, &ir, 8);
    return dr;
}

__device__ __forceinline__ int __shfl_down_sync(unsigned long long mask, int var, unsigned int delta, int width = 32) {
    int ret;
    unsigned int m32 = (unsigned int)mask;
    int c = ((32 - width) << 8) | (width - 1);
    asm volatile("shfl.sync.down.b32 %0, %1, %2, %3, %4;" : "=r"(ret) : "r"(var), "r"(delta), "r"(c), "r"(m32));
    return ret;
}
__device__ __forceinline__ unsigned int __shfl_down_sync(unsigned long long m, unsigned int var, unsigned int delta, int width = 32) {
    return (unsigned int)__shfl_down_sync(m, (int)var, delta, width);
}
__device__ __forceinline__ unsigned long long __shfl_down_sync(unsigned long long m, unsigned long long var, unsigned int delta, int width = 32) {
    unsigned int lo = __shfl_down_sync(m, (unsigned int)var, delta, width);
    unsigned int hi = __shfl_down_sync(m, (unsigned int)(var >> 32), delta, width);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ __forceinline__ long long __shfl_down_sync(unsigned long long m, long long var, unsigned int delta, int width = 32) {
    return (long long)__shfl_down_sync(m, (unsigned long long)var, delta, width);
}
__device__ __forceinline__ long __shfl_down_sync(unsigned long long m, long var, unsigned int delta, int width = 32) {
    if (sizeof(long) == 8) return (long)__shfl_down_sync(m, (unsigned long long)var, delta, width);
    return (long)__shfl_down_sync(m, (int)var, delta, width);
}
__device__ __forceinline__ unsigned long __shfl_down_sync(unsigned long long m, unsigned long var, unsigned int delta, int width = 32) {
    if (sizeof(unsigned long) == 8) return (unsigned long)__shfl_down_sync(m, (unsigned long long)var, delta, width);
    return (unsigned long)__shfl_down_sync(m, (unsigned int)var, delta, width);
}
__device__ __forceinline__ float __shfl_down_sync(unsigned long long mask, float var, unsigned int delta, int width = 32) {
    float ret;
    unsigned int m32 = (unsigned int)mask;
    int c = ((32 - width) << 8) | (width - 1);
    asm volatile("shfl.sync.down.b32 %0, %1, %2, %3, %4;" : "=f"(ret) : "f"(var), "r"(delta), "r"(c), "r"(m32));
    return ret;
}
__device__ __forceinline__ double __shfl_down_sync(unsigned long long m, double var, unsigned int delta, int width = 32) {
    unsigned long long iv = 0;
    __builtin_memcpy(&iv, &var, 8);
    unsigned long long ir = __shfl_down_sync(m, iv, delta, width);
    double dr = 0.0;
    __builtin_memcpy(&dr, &ir, 8);
    return dr;
}

__device__ __forceinline__ int __shfl_up_sync(unsigned long long mask, int var, unsigned int delta, int width = 32) {
    int ret;
    unsigned int m32 = (unsigned int)mask;
    int c = ((32 - width) << 8);
    asm volatile("shfl.sync.up.b32 %0, %1, %2, %3, %4;" : "=r"(ret) : "r"(var), "r"(delta), "r"(c), "r"(m32));
    return ret;
}
__device__ __forceinline__ unsigned int __shfl_up_sync(unsigned long long m, unsigned int var, unsigned int delta, int width = 32) {
    return (unsigned int)__shfl_up_sync(m, (int)var, delta, width);
}
__device__ __forceinline__ unsigned long long __shfl_up_sync(unsigned long long m, unsigned long long var, unsigned int delta, int width = 32) {
    unsigned int lo = __shfl_up_sync(m, (unsigned int)var, delta, width);
    unsigned int hi = __shfl_up_sync(m, (unsigned int)(var >> 32), delta, width);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ __forceinline__ long long __shfl_up_sync(unsigned long long m, long long var, unsigned int delta, int width = 32) {
    return (long long)__shfl_up_sync(m, (unsigned long long)var, delta, width);
}
__device__ __forceinline__ long __shfl_up_sync(unsigned long long m, long var, unsigned int delta, int width = 32) {
    if (sizeof(long) == 8) return (long)__shfl_up_sync(m, (unsigned long long)var, delta, width);
    return (long)__shfl_up_sync(m, (int)var, delta, width);
}
__device__ __forceinline__ unsigned long __shfl_up_sync(unsigned long long m, unsigned long var, unsigned int delta, int width = 32) {
    if (sizeof(unsigned long) == 8) return (unsigned long)__shfl_up_sync(m, (unsigned long long)var, delta, width);
    return (unsigned long)__shfl_up_sync(m, (unsigned int)var, delta, width);
}
__device__ __forceinline__ float __shfl_up_sync(unsigned long long mask, float var, unsigned int delta, int width = 32) {
    float ret;
    unsigned int m32 = (unsigned int)mask;
    int c = ((32 - width) << 8);
    asm volatile("shfl.sync.up.b32 %0, %1, %2, %3, %4;" : "=f"(ret) : "f"(var), "r"(delta), "r"(c), "r"(m32));
    return ret;
}
__device__ __forceinline__ double __shfl_up_sync(unsigned long long m, double var, unsigned int delta, int width = 32) {
    unsigned long long iv = 0;
    __builtin_memcpy(&iv, &var, 8);
    unsigned long long ir = __shfl_up_sync(m, iv, delta, width);
    double dr = 0.0;
    __builtin_memcpy(&dr, &ir, 8);
    return dr;
}

__device__ __forceinline__ int __shfl_sync(unsigned long long mask, int var, int src_lane, int width = 32) {
    int ret;
    unsigned int m32 = (unsigned int)mask;
    int c = ((32 - width) << 8) | (width - 1);
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, %3, %4;" : "=r"(ret) : "r"(var), "r"(src_lane), "r"(c), "r"(m32));
    return ret;
}
__device__ __forceinline__ unsigned int __shfl_sync(unsigned long long m, unsigned int var, int src_lane, int width = 32) {
    return (unsigned int)__shfl_sync(m, (int)var, src_lane, width);
}
__device__ __forceinline__ unsigned long long __shfl_sync(unsigned long long m, unsigned long long var, int src_lane, int width = 32) {
    unsigned int lo = __shfl_sync(m, (unsigned int)var, src_lane, width);
    unsigned int hi = __shfl_sync(m, (unsigned int)(var >> 32), src_lane, width);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ __forceinline__ long long __shfl_sync(unsigned long long m, long long var, int src_lane, int width = 32) {
    return (long long)__shfl_sync(m, (unsigned long long)var, src_lane, width);
}
__device__ __forceinline__ long __shfl_sync(unsigned long long m, long var, int src_lane, int width = 32) {
    if (sizeof(long) == 8) return (long)__shfl_sync(m, (unsigned long long)var, src_lane, width);
    return (long)__shfl_sync(m, (int)var, src_lane, width);
}
__device__ __forceinline__ unsigned long __shfl_sync(unsigned long long m, unsigned long var, int src_lane, int width = 32) {
    if (sizeof(unsigned long) == 8) return (unsigned long)__shfl_sync(m, (unsigned long long)var, src_lane, width);
    return (unsigned long)__shfl_sync(m, (unsigned int)var, src_lane, width);
}
__device__ __forceinline__ float __shfl_sync(unsigned long long mask, float var, int src_lane, int width = 32) {
    float ret;
    unsigned int m32 = (unsigned int)mask;
    int c = ((32 - width) << 8) | (width - 1);
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, %3, %4;" : "=f"(ret) : "f"(var), "r"(src_lane), "r"(c), "r"(m32));
    return ret;
}
__device__ __forceinline__ double __shfl_sync(unsigned long long m, double var, int src_lane, int width = 32) {
    unsigned long long iv = 0;
    __builtin_memcpy(&iv, &var, 8);
    unsigned long long ir = __shfl_sync(m, iv, src_lane, width);
    double dr = 0.0;
    __builtin_memcpy(&dr, &ir, 8);
    return dr;
}

/* Warp vote & match intrinsics on NVPTX (`sm_70+` supports `match.any.sync`). */
__device__ __forceinline__ unsigned int __activemask() {
    unsigned int ret;
    asm volatile("activemask.b32 %0;" : "=r"(ret));
    return ret;
}
__device__ __forceinline__ unsigned int __ballot_sync(unsigned long long mask, int pred) {
    unsigned int ret;
    unsigned int m32 = (unsigned int)mask;
    asm volatile(
        "{ .reg .pred %%p; setp.ne.s32 %%p, %1, 0; vote.sync.ballot.b32 %0, %%p, %2; }"
        : "=r"(ret) : "r"(pred), "r"(m32)
    );
    return ret;
}
__device__ __forceinline__ int __all_sync(unsigned long long mask, int pred) {
    unsigned int ret;
    unsigned int m32 = (unsigned int)mask;
    asm volatile(
        "{ .reg .pred %%p, %%q; setp.ne.s32 %%p, %1, 0; vote.sync.all.pred %%q, %%p, %2; selp.s32 %0, 1, 0, %%q; }"
        : "=r"(ret) : "r"(pred), "r"(m32)
    );
    return (int)ret;
}
__device__ __forceinline__ int __any_sync(unsigned long long mask, int pred) {
    unsigned int ret;
    unsigned int m32 = (unsigned int)mask;
    asm volatile(
        "{ .reg .pred %%p, %%q; setp.ne.s32 %%p, %1, 0; vote.sync.any.pred %%q, %%p, %2; selp.s32 %0, 1, 0, %%q; }"
        : "=r"(ret) : "r"(pred), "r"(m32)
    );
    return (int)ret;
}
__device__ __forceinline__ unsigned int __match_any_sync(unsigned long long mask, int value) {
    unsigned int ret;
    unsigned int m32 = (unsigned int)mask;
    asm volatile("match.any.sync.b32 %0, %1, %2;" : "=r"(ret) : "r"(value), "r"(m32));
    return ret;
}
__device__ __forceinline__ unsigned int __match_any_sync(unsigned long long mask, unsigned int value) {
    unsigned int ret;
    unsigned int m32 = (unsigned int)mask;
    asm volatile("match.any.sync.b32 %0, %1, %2;" : "=r"(ret) : "r"(value), "r"(m32));
    return ret;
}
__device__ __forceinline__ unsigned int __match_any_sync(unsigned long long mask, long long value) {
    unsigned int ret;
    unsigned int m32 = (unsigned int)mask;
    asm volatile("match.any.sync.b64 %0, %1, %2;" : "=r"(ret) : "l"(value), "r"(m32));
    return ret;
}
__device__ __forceinline__ unsigned int __match_any_sync(unsigned long long mask, unsigned long long value) {
    unsigned int ret;
    unsigned int m32 = (unsigned int)mask;
    asm volatile("match.any.sync.b64 %0, %1, %2;" : "=r"(ret) : "l"(value), "r"(m32));
    return ret;
}
__device__ __forceinline__ unsigned int __match_any_sync(unsigned long long mask, unsigned long value) {
    if (sizeof(unsigned long) == 8) return __match_any_sync(mask, (unsigned long long)value);
    return __match_any_sync(mask, (unsigned int)value);
}
__device__ __forceinline__ unsigned int __match_any_sync(unsigned long long mask, long value) {
    if (sizeof(long) == 8) return __match_any_sync(mask, (long long)value);
    return __match_any_sync(mask, (int)value);
}

__device__ __forceinline__ int __dp4a(int a, int b, int c) {
    int ret;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(ret) : "r"(a), "r"(b), "r"(c));
    return ret;
}

#endif /* __AMDGCN__ / __NVPTX__ */

static constexpr __amda_thread_idx_t threadIdx {};
static constexpr __amda_block_idx_t  blockIdx  {};
static constexpr __amda_block_dim_t  blockDim  {};
static constexpr __amda_grid_dim_t   gridDim   {};

/* Device memory, math & bit-manipulation intrinsics (zero libm / libcall dependency) */
__device__ __forceinline__ void *memcpy(void *dst, const void *src, size_t n) {
    return __builtin_memcpy(dst, src, n);
}
__device__ __forceinline__ void *memset(void *dst, int c, size_t n) {
    return __builtin_memset(dst, c, n);
}
__device__ __forceinline__ int __popc(unsigned int x) { return __builtin_popcount(x); }
__device__ __forceinline__ int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
__device__ __forceinline__ int __ffs(int x) { return x ? (__builtin_ctz((unsigned int)x) + 1) : 0; }
__device__ __forceinline__ int __ffsll(long long x) { return x ? (__builtin_ctzll((unsigned long long)x) + 1) : 0; }
__device__ __forceinline__ int __clz(int x) { return x ? __builtin_clz((unsigned int)x) : 32; }
__device__ __forceinline__ int __clzll(long long x) { return x ? __builtin_clzll((unsigned long long)x) : 64; }
__device__ __forceinline__ unsigned int __brev(unsigned int x) { return __builtin_bitreverse32(x); }
__device__ __forceinline__ unsigned long long __brevll(unsigned long long x) { return __builtin_bitreverse64(x); }
__device__ __forceinline__ unsigned int __byte_perm(unsigned int x, unsigned int y, unsigned int s) {
    unsigned int r = 0u;
    for (int i = 0; i < 4; ++i) {
        unsigned int sel = (s >> (i * 4)) & 0x7u;
        unsigned int byte = (sel < 4u)
            ? ((x >> (sel * 8u)) & 0xFFu)
            : ((y >> ((sel - 4u) * 8u)) & 0xFFu);
        r |= byte << (i * 8);
    }
    return r;
}
__device__ __forceinline__ unsigned int __umulhi(unsigned int a, unsigned int b) {
    return (unsigned int)(((unsigned long long)a * (unsigned long long)b) >> 32);
}
__device__ __forceinline__ int __mulhi(int a, int b) {
    return (int)(((long long)a * (long long)b) >> 32);
}
__device__ __forceinline__ unsigned long long __umul64hi(unsigned long long a, unsigned long long b) {
    return (unsigned long long)(((__uint128_t)a * (__uint128_t)b) >> 64);
}
__device__ __forceinline__ long long __mul64hi(long long a, long long b) {
    return (long long)(((__int128_t)a * (__int128_t)b) >> 64);
}
__device__ __forceinline__ unsigned int __reduce_add_sync(unsigned int mask, unsigned int val) {
    for (int d = 16; d > 0; d >>= 1) val += __shfl_xor_sync(mask, val, d, 32);
    return val;
}
__device__ __forceinline__ int __reduce_add_sync(unsigned int mask, int val) {
    return (int)__reduce_add_sync(mask, (unsigned int)val);
}
__device__ __forceinline__ unsigned int __reduce_min_sync(unsigned int mask, unsigned int val) {
    for (int d = 16; d > 0; d >>= 1) {
        unsigned int o = __shfl_xor_sync(mask, val, d, 32);
        val = (o < val) ? o : val;
    }
    return val;
}
__device__ __forceinline__ int __reduce_min_sync(unsigned int mask, int val) {
    for (int d = 16; d > 0; d >>= 1) {
        int o = __shfl_xor_sync(mask, val, d, 32);
        val = (o < val) ? o : val;
    }
    return val;
}
__device__ __forceinline__ unsigned int __reduce_max_sync(unsigned int mask, unsigned int val) {
    for (int d = 16; d > 0; d >>= 1) {
        unsigned int o = __shfl_xor_sync(mask, val, d, 32);
        val = (o > val) ? o : val;
    }
    return val;
}
__device__ __forceinline__ int __reduce_max_sync(unsigned int mask, int val) {
    for (int d = 16; d > 0; d >>= 1) {
        int o = __shfl_xor_sync(mask, val, d, 32);
        val = (o > val) ? o : val;
    }
    return val;
}
__device__ __forceinline__ unsigned int __reduce_and_sync(unsigned int mask, unsigned int val) {
    for (int d = 16; d > 0; d >>= 1) val &= __shfl_xor_sync(mask, val, d, 32);
    return val;
}
__device__ __forceinline__ unsigned int __reduce_or_sync(unsigned int mask, unsigned int val) {
    for (int d = 16; d > 0; d >>= 1) val |= __shfl_xor_sync(mask, val, d, 32);
    return val;
}
__device__ __forceinline__ unsigned int __reduce_xor_sync(unsigned int mask, unsigned int val) {
    for (int d = 16; d > 0; d >>= 1) val ^= __shfl_xor_sync(mask, val, d, 32);
    return val;
}
__device__ __forceinline__ float __fdiv_rn(float a, float b) { return a / b; }
__device__ __forceinline__ float __fdividef(float a, float b) { return a / b; }
__device__ __forceinline__ float __fadd_rn(float a, float b) { return a + b; }
__device__ __forceinline__ float __fsub_rn(float a, float b) { return a - b; }
__device__ __forceinline__ int __isnanf(float x) { return (x != x) ? 1 : 0; }
__device__ __forceinline__ int __mul24(int a, int b) { return a * b; }
__device__ __forceinline__ unsigned int __umul24(unsigned int a, unsigned int b) { return a * b; }
__device__ __forceinline__ unsigned int __funnelshift_r(unsigned int lo, unsigned int hi, unsigned int shift) {
    unsigned int s = shift & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
}
__device__ __forceinline__ unsigned int __funnelshift_rc(unsigned int lo, unsigned int hi, unsigned int shift) {
    unsigned int s = (shift >= 32u) ? 32u : shift;
    return (s == 0u) ? lo : ((s == 32u) ? hi : ((lo >> s) | (hi << (32u - s))));
}
__device__ __forceinline__ unsigned int __funnelshift_l(unsigned int lo, unsigned int hi, unsigned int shift) {
    unsigned int s = shift & 31u;
    return (s == 0u) ? hi : ((hi << s) | (lo >> (32u - s)));
}
__device__ __forceinline__ unsigned int __funnelshift_lc(unsigned int lo, unsigned int hi, unsigned int shift) {
    unsigned int s = (shift >= 32u) ? 32u : shift;
    return (s == 0u) ? hi : ((s == 32u) ? lo : ((hi << s) | (lo >> (32u - s))));
}
__device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    unsigned int r = 0u;
    for (int k = 0; k < 32; k += 8) {
        if (((a >> k) & 0xFFu) != ((b >> k) & 0xFFu)) {
            r |= (0xFFu << k);
        }
    }
    return r;
}
__device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b) {
    unsigned int r = 0u;
    for (int k = 0; k < 32; k += 8) {
        unsigned int d = (((a >> k) & 0xFFu) - ((b >> k) & 0xFFu)) & 0xFFu;
        r |= (d << k);
    }
    return r;
}
__device__ __forceinline__ unsigned int __vadd4(unsigned int a, unsigned int b) {
    unsigned int r = 0u;
    for (int k = 0; k < 32; k += 8) {
        unsigned int d = (((a >> k) & 0xFFu) + ((b >> k) & 0xFFu)) & 0xFFu;
        r |= (d << k);
    }
    return r;
}
__device__ __forceinline__ void cudaGridDependencySynchronize() {}
__device__ __forceinline__ void cudaTriggerProgrammaticLaunchCompletion() {}
__device__ __forceinline__ float __fmul_rn(float a, float b) { return a * b; }
__device__ __forceinline__ float __fmaf_rn(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__device__ __forceinline__ float __frcp_rn(float x) { return 1.0f / x; }
__device__ __forceinline__ float __frsqrt_rn(float x) { return 1.0f / __builtin_sqrtf(x); }
__device__ __forceinline__ float __fsqrt_rn(float x) { return __builtin_sqrtf(x); }
__device__ __forceinline__ float __saturatef(float x) {
    if (x != x || x <= 0.0f) return 0.0f;
    return x >= 1.0f ? 1.0f : x;
}
__device__ __forceinline__ int __float2int_rn(float x) { return (int)__builtin_rintf(x); }
__device__ __forceinline__ int __float2int_rz(float x) { return (int)__builtin_truncf(x); }
__device__ __forceinline__ int __float2int_rd(float x) { return (int)__builtin_floorf(x); }
__device__ __forceinline__ int __float2int_ru(float x) { return (int)__builtin_ceilf(x); }
__device__ __forceinline__ unsigned int __float2uint_rn(float x) { return (unsigned int)__builtin_rintf(x); }
__device__ __forceinline__ unsigned int __float2uint_rz(float x) { return (unsigned int)__builtin_truncf(x); }
__device__ __forceinline__ unsigned int __float2uint_rd(float x) { return (unsigned int)__builtin_floorf(x); }
__device__ __forceinline__ unsigned int __float2uint_ru(float x) { return (unsigned int)__builtin_ceilf(x); }
__device__ __forceinline__ float __int2float_rn(int x) { return (float)x; }
__device__ __forceinline__ float __uint2float_rn(unsigned int x) { return (float)x; }
__device__ __forceinline__ size_t __cvta_generic_to_shared(const void *ptr) {
#if defined(__NVPTX__)
    unsigned long long ret;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(ret) : "l"(ptr));
    return (size_t)ret;
#else
    return reinterpret_cast<size_t>(ptr);
#endif
}
__device__ __forceinline__ void *__cvta_shared_to_generic(size_t ptr) {
#if defined(__NVPTX__)
    void *ret;
    asm("cvta.shared.u64 %0, %1;" : "=l"(ret) : "l"(ptr));
    return ret;
#else
    return reinterpret_cast<void *>(ptr);
#endif
}
__device__ __forceinline__ size_t __cvta_generic_to_global(const void *ptr) {
#if defined(__NVPTX__)
    unsigned long long ret;
    asm("cvta.to.global.u64 %0, %1;" : "=l"(ret) : "l"(ptr));
    return (size_t)ret;
#else
    return reinterpret_cast<size_t>(ptr);
#endif
}
__device__ __forceinline__ void *__cvta_global_to_generic(size_t ptr) {
#if defined(__NVPTX__)
    void *ret;
    asm("cvta.global.u64 %0, %1;" : "=l"(ret) : "l"(ptr));
    return ret;
#else
    return reinterpret_cast<void *>(ptr);
#endif
}
__device__ __forceinline__ void __nanosleep(unsigned int ns) {
#if defined(__AMDGCN__)
    if (ns) __builtin_amdgcn_s_sleep(1);
#elif defined(__NVPTX__)
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
    (void)ns;
#endif
}
__device__ __forceinline__ void __trap() {
#if defined(__NVPTX__)
    asm volatile("trap;");
#else
    __builtin_trap();
#endif
}
#ifdef __cplusplus
extern "C" __device__ __forceinline__ __attribute__((__noreturn__)) void __assert_fail(
    const char *, const char *, unsigned int, const char *
) noexcept {
    __trap();
    __builtin_unreachable();
}
#endif
__device__ __forceinline__ double __longlong_as_double(long long x) {
    double r = 0.0;
    __builtin_memcpy(&r, &x, 8);
    return r;
}
__device__ __forceinline__ long long __double_as_longlong(double x) {
    long long r = 0;
    __builtin_memcpy(&r, &x, 8);
    return r;
}
__device__ __forceinline__ int __float_as_int(float x) {
    int r = 0;
    __builtin_memcpy(&r, &x, 4);
    return r;
}
__device__ __forceinline__ float __int_as_float(int x) {
    float r = 0.0f;
    __builtin_memcpy(&r, &x, 4);
    return r;
}
__device__ __forceinline__ unsigned int __float_as_uint(float x) {
    unsigned int r = 0;
    __builtin_memcpy(&r, &x, 4);
    return r;
}
__device__ __forceinline__ float __uint_as_float(unsigned int x) {
    float r = 0.0f;
    __builtin_memcpy(&r, &x, 4);
    return r;
}
template <typename T>
__device__ __forceinline__ T __ldg(const T *ptr) {
    return *ptr;
}
__device__ __forceinline__ int __shfl_down(int var, unsigned int delta, int width = 32) {
    return __shfl_down_sync(0xffffffffull, var, delta, width);
}
__device__ __forceinline__ float __shfl_down(float var, unsigned int delta, int width = 32) {
    return __shfl_down_sync(0xffffffffull, var, delta, width);
}
__device__ __forceinline__ double __shfl_down(double var, unsigned int delta, int width = 32) {
    return __shfl_down_sync(0xffffffffull, var, delta, width);
}

/* Single-precision fast math: emit inline PTX on NVPTX so `-nocudalib` never generates
   unresolved `flog` / `fpow` / `fsin` / `fcos` libcalls. */
__device__ __forceinline__ float __log2f(float x) {
#if defined(__NVPTX__)
    float ret;
    asm("lg2.approx.f32 %0, %1;" : "=f"(ret) : "f"(x));
    return ret;
#else
    return __builtin_log2f(x);
#endif
}
__device__ __forceinline__ float __exp2f_amda(float x) {
#if defined(__NVPTX__)
    float ret;
    asm("ex2.approx.f32 %0, %1;" : "=f"(ret) : "f"(x));
    return ret;
#else
    return __builtin_exp2f(x);
#endif
}
__device__ __forceinline__ float __sinf(float x) {
#if defined(__NVPTX__)
    float ret;
    asm("sin.approx.f32 %0, %1;" : "=f"(ret) : "f"(x));
    return ret;
#else
    return __builtin_sinf(x);
#endif
}
__device__ __forceinline__ float __cosf(float x) {
#if defined(__NVPTX__)
    float ret;
    asm("cos.approx.f32 %0, %1;" : "=f"(ret) : "f"(x));
    return ret;
#else
    return __builtin_cosf(x);
#endif
}
__device__ __forceinline__ float __logf(float x)     { return __log2f(x) * 0.6931471805599453f; }
__device__ __forceinline__ float __expf(float x)     { return __exp2f_amda(x * 1.4426950408889634f); }
__device__ __forceinline__ float expf(float x)       { return __expf(x); }
__device__ __forceinline__ float exp2f(float x)      { return __exp2f_amda(x); }
__device__ __forceinline__ float logf(float x)       { return __logf(x); }
__device__ __forceinline__ float log2f(float x)      { return __log2f(x); }
__device__ __forceinline__ float cosf(float x)       { return __cosf(x); }
__device__ __forceinline__ float sinf(float x)       { return __sinf(x); }
__device__ __forceinline__ float log1pf(float x) {
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    return x * (__logf(u) / (u - 1.0f));
}
__device__ __forceinline__ float floorf(float x)     { return __builtin_floorf(x); }
__device__ __forceinline__ float ceilf(float x)      { return __builtin_ceilf(x); }
__device__ __forceinline__ float rintf(float x)      { return __builtin_rintf(x); }
__device__ __forceinline__ float roundf(float x)     { return __builtin_roundf(x); }
__device__ __forceinline__ float sqrtf(float x)      { return __builtin_sqrtf(x); }
__device__ __forceinline__ float rsqrtf(float x)     { return 1.0f / __builtin_sqrtf(x); }
__device__ __forceinline__ float fabsf(float x)      { return __builtin_fabsf(x); }
__device__ __forceinline__ float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__device__ __forceinline__ float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ __forceinline__ float fminf(float a, float b) { return __builtin_fminf(a, b); }
__device__ __forceinline__ float powf(float a, float b) {
    if (b == 0.0f) return 1.0f;
    if (a == 0.0f) return b > 0.0f ? 0.0f : __uint_as_float(0x7f800000u);
    float abs_a = fabsf(a);
    float mag = __exp2f_amda(b * __log2f(abs_a));
    if (a < 0.0f) {
        float rb = rintf(b);
        if (rb == b) {
            long long ib = (long long)rb;
            if ((ib & 1LL) != 0LL) return -mag;
        }
    }
    return mag;
}

/* Double-precision self-contained math helpers (zero libm calls on AMDGPU `-nogpulib` & NVPTX `-nocudalib`) */
__device__ __forceinline__ double fabs(double x)     { return __builtin_fabs(x); }
__device__ __forceinline__ double sqrt(double x)     { return __builtin_sqrt(x); }
__device__ __forceinline__ double rsqrt(double x)    { return 1.0 / __builtin_sqrt(x); }
__device__ __forceinline__ double floor(double x)    { return __builtin_floor(x); }
__device__ __forceinline__ double ceil(double x)     { return __builtin_ceil(x); }
__device__ __forceinline__ double rint(double x)     { return __builtin_rint(x); }
__device__ __forceinline__ double round(double x)    { return __builtin_round(x); }
__device__ __forceinline__ double fma(double a, double b, double c) { return __builtin_fma(a, b, c); }
__device__ __forceinline__ double fmax(double a, double b) { return __builtin_fmax(a, b); }
__device__ __forceinline__ double fmin(double a, double b) { return __builtin_fmin(a, b); }
__device__ __forceinline__ bool isfinite(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}
__device__ __forceinline__ bool isfinite(double x) {
    return (((unsigned long long)__double_as_longlong(x)) & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}
__device__ __forceinline__ bool isnan(float x) {
    unsigned int b = __float_as_uint(x);
    return (b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u;
}
__device__ __forceinline__ bool isnan(double x) {
    unsigned long long b = (unsigned long long)__double_as_longlong(x);
    return (b & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (b & 0x000fffffffffffffull) != 0ull;
}
__device__ __forceinline__ bool isinf(float x) {
    return (__float_as_uint(x) & 0x7fffffffu) == 0x7f800000u;
}
__device__ __forceinline__ bool isinf(double x) {
    return (((unsigned long long)__double_as_longlong(x)) & 0x7fffffffffffffffull) == 0x7ff0000000000000ull;
}
__device__ __forceinline__ double ldexp(double x, int exp) {
#if defined(__AMDGCN__)
    return __builtin_amdgcn_ldexp(x, exp);
#else
    if (x == 0.0 || !isfinite(x)) return x;
    while (exp > 1023) { x *= __longlong_as_double(0x7fe0000000000000LL); exp -= 1023; }
    while (exp < -1022) { x *= __longlong_as_double(0x0010000000000000LL); exp += 1022; }
    double scale = __longlong_as_double(((long long)(exp + 1023)) << 52);
    return x * scale;
#endif
}
__device__ __forceinline__ float ldexpf(float x, int exp) {
    return (float)ldexp((double)x, exp);
}
__device__ __forceinline__ double __amda_sin_poly(double r) {
    double r2 = r * r;
    double p = 1.58969099521155e-10;
    p = fma(p, r2, -2.5050760253406863e-8);
    p = fma(p, r2,  2.7557313707070068e-6);
    p = fma(p, r2, -1.984126982985795e-4);
    p = fma(p, r2,  8.333333333322489e-3);
    p = fma(p, r2, -1.666666666666663e-1);
    return fma(r * r2, p, r);
}
__device__ __forceinline__ double __amda_cos_poly(double r) {
    double r2 = r * r;
    double p = -1.1359647557788195e-11;
    p = fma(p, r2,  2.087572321298175e-9);
    p = fma(p, r2, -2.7557314351390663e-7);
    p = fma(p, r2,  2.480158728947673e-5);
    p = fma(p, r2, -1.388888888887411e-3);
    p = fma(p, r2,  4.1666666666666602e-2);
    p = fma(p, r2, -0.5);
    return fma(r2, p, 1.0);
}
__device__ __forceinline__ void __amda_sincos_red(double x, double &r, long long &q) {
    constexpr double inv_pio2 = 0.63661977236758138243;
    constexpr double pio2_hi  = 1.57079632673412561417;
    constexpr double pio2_mid = 6.07710050630396597660e-11;
    constexpr double pio2_lo  = 2.02226624879595063154e-21;
    double qd = rint(x * inv_pio2);
    q = (long long)qd;
    r = fma(-qd, pio2_hi, x);
    r = fma(-qd, pio2_mid, r);
    r = fma(-qd, pio2_lo, r);
}
__device__ __forceinline__ double sin(double x) {
    if (!isfinite(x)) return __longlong_as_double(0x7ff8000000000000LL);
    double r; long long q;
    __amda_sincos_red(x, r, q);
    switch (q & 3LL) {
        case 0: return  __amda_sin_poly(r);
        case 1: return  __amda_cos_poly(r);
        case 2: return -__amda_sin_poly(r);
        default: return -__amda_cos_poly(r);
    }
}
__device__ __forceinline__ double cos(double x) {
    if (!isfinite(x)) return __longlong_as_double(0x7ff8000000000000LL);
    double r; long long q;
    __amda_sincos_red(x, r, q);
    switch (q & 3LL) {
        case 0: return  __amda_cos_poly(r);
        case 1: return -__amda_sin_poly(r);
        case 2: return -__amda_cos_poly(r);
        default: return  __amda_sin_poly(r);
    }
}
__device__ __forceinline__ double exp(double x) {
    if (x > 709.782712893384) return __longlong_as_double(0x7ff0000000000000LL);
    if (x < -745.1332191019412) return 0.0;
    constexpr double inv_ln2 = 1.44269504088896340736;
    constexpr double ln2_hi  = 0.69314718036912381649;
    constexpr double ln2_lo  = 1.90821492927058770002e-10;
    double kd = rint(x * inv_ln2);
    int k = (int)kd;
    double r = fma(-kd, ln2_lo, fma(-kd, ln2_hi, x));
    double p = 2.08767569878681e-9;
    p = fma(p, r, 2.480158728947673e-7);
    p = fma(p, r, 2.755731922398589e-5);
    p = fma(p, r, 1.984126984126984e-4);
    p = fma(p, r, 1.388888888888889e-3);
    p = fma(p, r, 8.333333333333333e-3);
    p = fma(p, r, 4.166666666666666e-2);
    p = fma(p, r, 1.6666666666666666e-1);
    p = fma(p, r, 0.5);
    double ex = fma(r * r, p, 1.0 + r);
    return ldexp(ex, k);
}
__device__ __forceinline__ double exp2(double x) {
    return exp(x * 0.69314718055994530942);
}
__device__ __forceinline__ double log(double x) {
    if (x == 0.0) return __longlong_as_double(0xfff0000000000000LL);
    if (x < 0.0 || !isfinite(x)) return x < 0.0 ? __longlong_as_double(0x7ff8000000000000LL) : x;
    unsigned long long bits = (unsigned long long)__double_as_longlong(x);
    int e = (int)((bits >> 52) & 0x7ffull) - 1023;
    if (e == -1023) {
        x = ldexp(x, 52);
        bits = (unsigned long long)__double_as_longlong(x);
        e = (int)((bits >> 52) & 0x7ffull) - 1023 - 52;
    }
    double m = __longlong_as_double((long long)((bits & 0x000fffffffffffffull) | 0x3ff0000000000000ull));
    if (m > 1.4142135623730950488) { m *= 0.5; e += 1; }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double p = 1.0 / 15.0;
    p = fma(p, t2, 1.0 / 13.0);
    p = fma(p, t2, 1.0 / 11.0);
    p = fma(p, t2, 1.0 / 9.0);
    p = fma(p, t2, 1.0 / 7.0);
    p = fma(p, t2, 1.0 / 5.0);
    p = fma(p, t2, 1.0 / 3.0);
    p = fma(p, t2, 1.0);
    return fma((double)e, 0.69314718055994530942, 2.0 * t * p);
}
__device__ __forceinline__ double log2(double x) {
    return log(x) * 1.44269504088896340736;
}
__device__ __forceinline__ double pow(double a, double b) {
    if (b == 0.0) return 1.0;
    if (a == 0.0) return b > 0.0 ? 0.0 : __longlong_as_double(0x7ff0000000000000LL);
    double mag = exp(b * log(fabs(a)));
    if (a < 0.0) {
        double rb = rint(b);
        if (rb == b && (((long long)rb) & 1LL) != 0LL) return -mag;
    }
    return mag;
}
__device__ __forceinline__ int min(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned int min(int a, unsigned int b) {
    return (a < 0) ? (unsigned int)a : (((unsigned int)a < b) ? (unsigned int)a : b);
}
__device__ __forceinline__ unsigned int min(unsigned int a, int b) {
    return (b < 0) ? (unsigned int)b : ((a < (unsigned int)b) ? a : (unsigned int)b);
}
__device__ __forceinline__ long min(long a, long b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned long min(unsigned long a, unsigned long b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned long min(long a, unsigned long b) {
    return (a < 0) ? (unsigned long)a : (((unsigned long)a < b) ? (unsigned long)a : b);
}
__device__ __forceinline__ unsigned long min(unsigned long a, long b) {
    return (b < 0) ? (unsigned long)b : ((a < (unsigned long)b) ? a : (unsigned long)b);
}
__device__ __forceinline__ long long min(long long a, long long b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned long long min(long long a, unsigned long long b) {
    return (a < 0) ? (unsigned long long)a : (((unsigned long long)a < b) ? (unsigned long long)a : b);
}
__device__ __forceinline__ unsigned long long min(unsigned long long a, long long b) {
    return (b < 0) ? (unsigned long long)b : ((a < (unsigned long long)b) ? a : (unsigned long long)b);
}
__device__ __forceinline__ float min(float a, float b) { return __builtin_fminf(a, b); }
__device__ __forceinline__ double min(double a, double b) { return __builtin_fmin(a, b); }
__device__ __forceinline__ int max(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
__device__ __forceinline__ unsigned int max(int a, unsigned int b) {
    return (a < 0) ? b : (((unsigned int)a > b) ? (unsigned int)a : b);
}
__device__ __forceinline__ unsigned int max(unsigned int a, int b) {
    return (b < 0) ? a : ((a > (unsigned int)b) ? a : (unsigned int)b);
}
__device__ __forceinline__ long max(long a, long b) { return a > b ? a : b; }
__device__ __forceinline__ unsigned long max(unsigned long a, unsigned long b) { return a > b ? a : b; }
__device__ __forceinline__ unsigned long max(long a, unsigned long b) {
    return (a < 0) ? b : (((unsigned long)a > b) ? (unsigned long)a : b);
}
__device__ __forceinline__ unsigned long max(unsigned long a, long b) {
    return (b < 0) ? a : ((a > (unsigned long)b) ? a : (unsigned long)b);
}
__device__ __forceinline__ long long max(long long a, long long b) { return a > b ? a : b; }
__device__ __forceinline__ unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
__device__ __forceinline__ unsigned long long max(long long a, unsigned long long b) {
    return (a < 0) ? b : (((unsigned long long)a > b) ? (unsigned long long)a : b);
}
__device__ __forceinline__ unsigned long long max(unsigned long long a, long long b) {
    return (b < 0) ? a : ((a > (unsigned long long)b) ? a : (unsigned long long)b);
}
__device__ __forceinline__ float max(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ __forceinline__ double max(double a, double b) { return __builtin_fmax(a, b); }
__device__ __forceinline__ float tanhf(float x) {
    float cx = x > 20.0f ? 20.0f : (x < -20.0f ? -20.0f : x);
    float e2 = __expf(2.0f * cx);
    return (e2 - 1.0f) / (e2 + 1.0f);
}

template <typename... Args>
__device__ __forceinline__ int printf(const char *, Args...) {
    return 0;
}

__device__ __forceinline__ bool signbit(float x) {
    return (__float_as_uint(x) & 0x80000000u) != 0u;
}
__device__ __forceinline__ bool signbit(double x) {
    return (((unsigned long long)__double_as_longlong(x)) & 0x8000000000000000ull) != 0ull;
}
__device__ __forceinline__ float truncf(float x) { return __builtin_truncf(x); }
__device__ __forceinline__ double trunc(double x) { return __builtin_trunc(x); }
__device__ __forceinline__ float nearbyintf(float x) { return __builtin_rintf(x); }
__device__ __forceinline__ double nearbyint(double x) { return __builtin_rint(x); }
__device__ __forceinline__ float copysignf(float x, float y) { return __builtin_copysignf(x, y); }
__device__ __forceinline__ double copysign(double x, double y) { return __builtin_copysign(x, y); }
__device__ __forceinline__ float fmodf(float x, float y) {
    float q = __builtin_truncf(x / y);
    return x - q * y;
}
__device__ __forceinline__ double fmod(double x, double y) {
    double q = __builtin_trunc(x / y);
    return x - q * y;
}
__device__ __forceinline__ float tanf(float x) { return __sinf(x) / __cosf(x); }
__device__ __forceinline__ double tan(double x) { return sin(x) / cos(x); }
__device__ __forceinline__ float __amda_sinh_cos_safe_expf(float x) {
    float cx = x > 80.0f ? 80.0f : (x < -80.0f ? -80.0f : x);
    return __expf(cx);
}
__device__ __forceinline__ float sinhf(float x) {
    float e = __amda_sinh_cos_safe_expf(x);
    return 0.5f * (e - 1.0f / e);
}
__device__ __forceinline__ float coshf(float x) {
    float e = __amda_sinh_cos_safe_expf(x);
    return 0.5f * (e + 1.0f / e);
}
__device__ __forceinline__ double sinh(double x) {
    double ep = exp(x);
    double em = exp(-x);
    return 0.5 * (ep - em);
}
__device__ __forceinline__ double cosh(double x) {
    double ep = exp(x);
    double em = exp(-x);
    return 0.5 * (ep + em);
}
__device__ __forceinline__ double tanh(double x) {
    double cx = x > 20.0 ? 20.0 : (x < -20.0 ? -20.0 : x);
    double e2 = exp(2.0 * cx);
    return (e2 - 1.0) / (e2 + 1.0);
}
__device__ __forceinline__ float expm1f(float x) { return __expf(x) - 1.0f; }
__device__ __forceinline__ double expm1(double x) { return exp(x) - 1.0; }
__device__ __forceinline__ float log10f(float x) { return __log2f(x) * 0.3010299956639812f; }
__device__ __forceinline__ double log10(double x) { return log(x) * 0.43429448190325182765; }
__device__ __forceinline__ double log1p(double x) {
    double u = 1.0 + x;
    if (u == 1.0) return x;
    return x * (log(u) / (u - 1.0));
}
__device__ __forceinline__ float hypotf(float x, float y) { return sqrtf(fmaf(x, x, y * y)); }
__device__ __forceinline__ double hypot(double x, double y) { return sqrt(fma(x, x, y * y)); }
__device__ __forceinline__ float cbrtf(float x) {
    float ax = fabsf(x);
    if (ax == 0.0f) return x;
    return copysignf(__exp2f_amda(__log2f(ax) * (1.0f / 3.0f)), x);
}
__device__ __forceinline__ double cbrt(double x) {
    double ax = fabs(x);
    if (ax == 0.0) return x;
    return copysign(exp(log(ax) * (1.0 / 3.0)), x);
}
__device__ __forceinline__ double atan(double x_in) {
    double ax = fabs(x_in);
    bool gt1 = ax > 1.0;
    double z = gt1 ? (1.0 / ax) : ax;
    bool gt_mid = z > 0.41421356237309503;
    double u = gt_mid ? ((z - 1.0) / (z + 1.0)) : z;
    double u2 = u * u;
    double q = __longlong_as_double(0x3FA47AE147AE147BLL);
    q = fma(q, u2, __longlong_as_double(0xBFA642C8590B2164ULL));
    q = fma(q, u2, __longlong_as_double(0x3FA8618618618618LL));
    q = fma(q, u2, __longlong_as_double(0xBFAAF286BCA1AF28ULL));
    q = fma(q, u2, __longlong_as_double(0x3FAE1E1E1E1E1E1ELL));
    q = fma(q, u2, __longlong_as_double(0xBFB1111111111111ULL));
    q = fma(q, u2, __longlong_as_double(0x3FB3B13B13B13B14LL));
    q = fma(q, u2, __longlong_as_double(0xBFB745D1745D1746ULL));
    q = fma(q, u2, __longlong_as_double(0x3FBC71C71C71C71CLL));
    q = fma(q, u2, __longlong_as_double(0xBFC2492492492492ULL));
    q = fma(q, u2, __longlong_as_double(0x3FC999999999999ALL));
    q = fma(q, u2, __longlong_as_double(0xBFD5555555555555ULL));
    double base = fma(u * u2, q, u);
    double a0 = gt_mid ? (base + __longlong_as_double(0x3FE921FB54442D18LL)) : base;
    double mag = gt1 ? (__longlong_as_double(0x3FF921FB54442D18LL) - a0) : a0;
    return copysign(mag, x_in);
}
__device__ __forceinline__ double atan2(double y, double x) {
    if (x > 0.0) return atan(y / x);
    if (x < 0.0) {
        double a = atan(y / x);
        double pi_s = (y >= 0.0)
            ? __longlong_as_double(0x400921FB54442D18LL)
            : __longlong_as_double(0xC00921FB54442D18ULL);
        return a + pi_s;
    }
    if (y > 0.0) return __longlong_as_double(0x3FF921FB54442D18LL);
    if (y < 0.0) return __longlong_as_double(0xBFF921FB54442D18ULL);
    return 0.0;
}
__device__ __forceinline__ float atanf(float x) { return (float)atan((double)x); }
__device__ __forceinline__ float atan2f(float y, float x) { return (float)atan2((double)y, (double)x); }
__device__ __forceinline__ float asinf(float x) {
    return atan2f(x, sqrtf(fmaxf(0.0f, 1.0f - x * x)));
}
__device__ __forceinline__ float acosf(float x) {
    return atan2f(sqrtf(fmaxf(0.0f, 1.0f - x * x)), x);
}
__device__ __forceinline__ double asin(double x) {
    return atan2(x, sqrt(fmax(0.0, 1.0 - x * x)));
}
__device__ __forceinline__ double acos(double x) {
    return atan2(sqrt(fmax(0.0, 1.0 - x * x)), x);
}
__device__ __forceinline__ float asinhf(float x) {
    float ax = fabsf(x);
    return copysignf(__log2f(ax + sqrtf(fmaf(ax, ax, 1.0f))) * 0.6931471805599453f, x);
}
__device__ __forceinline__ float acoshf(float x) {
    return __log2f(x + sqrtf(fmaf(x, x, -1.0f))) * 0.6931471805599453f;
}
__device__ __forceinline__ float atanhf(float x) {
    return __log2f((1.0f + x) / (1.0f - x)) * 0.34657359027997264f;
}
__device__ __forceinline__ double asinh(double x) {
    double ax = fabs(x);
    return copysign(log(ax + sqrt(fma(ax, ax, 1.0))), x);
}
__device__ __forceinline__ double acosh(double x) {
    return log(x + sqrt(fma(x, x, -1.0)));
}
__device__ __forceinline__ double atanh(double x) {
    return 0.5 * log((1.0 + x) / (1.0 - x));
}
__device__ __forceinline__ double erf(double x_in) {
    double ax = fabs(x_in);
    if (ax <= 1.25) {
        double x2 = ax * ax;
        double s = __longlong_as_double(0x3C5377C2110F2083LL);
        s = fma(s, x2, __longlong_as_double(0xBC97271CBE5863ECULL));
        s = fma(s, x2, __longlong_as_double(0x3CDA173A167FBA4DLL));
        s = fma(s, x2, __longlong_as_double(0xBD1BC6250FB14231ULL));
        s = fma(s, x2, __longlong_as_double(0x3D5BD577E658D020LL));
        s = fma(s, x2, __longlong_as_double(0xBD9A289EE7E40F74ULL));
        s = fma(s, x2, __longlong_as_double(0x3DD6F448E13E85E1LL));
        s = fma(s, x2, __longlong_as_double(0xBE12B67310AA9F3AULL));
        s = fma(s, x2, __longlong_as_double(0x3E4C2E3054870B38LL));
        s = fma(s, x2, __longlong_as_double(0xBE83777C55568CCDULL));
        s = fma(s, x2, __longlong_as_double(0x3EB87A00187A0018LL));
        s = fma(s, x2, __longlong_as_double(0xBEEBBD779334EF0BULL));
        s = fma(s, x2, __longlong_as_double(0x3F1C01C01C01C01CLL));
        s = fma(s, x2, __longlong_as_double(0xBF48D3018D3018D3ULL));
        s = fma(s, x2, __longlong_as_double(0x3F72F684BDA12F68LL));
        s = fma(s, x2, __longlong_as_double(0xBF98618618618618ULL));
        s = fma(s, x2, __longlong_as_double(0x3FB999999999999ALL));
        s = fma(s, x2, __longlong_as_double(0xBFD5555555555555ULL));
        s = fma(s, x2, 1.0);
        return copysign((ax * __longlong_as_double(0x3FF20DD750429B6DLL)) * s, x_in);
    }
    double t = 1.0 / fma(0.3275911, ax, 1.0);
    double p = fma(1.061405429, t, -1.453152027);
    p = fma(p, t, 1.421413741);
    p = fma(p, t, -0.284496736);
    p = fma(p, t, 0.254829592);
    double mag = 1.0 - (p * t) * exp(-(ax * ax));
    return copysign(mag, x_in);
}
__device__ __forceinline__ double erfc(double x) { return 1.0 - erf(x); }
__device__ __forceinline__ float erff(float x) { return (float)erf((double)x); }
__device__ __forceinline__ float erfcf(float x) { return (float)(1.0 - erf((double)x)); }

/* Device atomics */
__device__ __forceinline__ int atomicAdd(int *address, int val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicAdd(unsigned int *address, unsigned int val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned long long atomicAdd(unsigned long long *address, unsigned long long val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ long long atomicAdd(long long *address, long long val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned long atomicAdd(unsigned long *address, unsigned long val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ int atomicSub(int *address, int val) {
    return __atomic_fetch_sub(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicSub(unsigned int *address, unsigned int val) {
    return __atomic_fetch_sub(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ float atomicAdd(float *address, float val) {
#if defined(__NVPTX__)
    float ret;
    asm volatile("atom.global.add.f32 %0, [%1], %2;" : "=f"(ret) : "l"(address), "f"(val) : "memory");
    return ret;
#else
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
#endif
}
__device__ __forceinline__ double atomicAdd(double *address, double val) {
#if defined(__NVPTX__)
    double ret;
    asm volatile("atom.global.add.f64 %0, [%1], %2;" : "=d"(ret) : "l"(address), "d"(val) : "memory");
    return ret;
#else
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
#endif
}
__device__ __forceinline__ int atomicMax(int *address, int val) {
    int old = *address, assumed;
    do {
        assumed = old;
        if (assumed >= val) break;
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ unsigned int atomicMax(unsigned int *address, unsigned int val) {
    unsigned int old = *address, assumed;
    do {
        assumed = old;
        if (assumed >= val) break;
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ long long atomicMax(long long *address, long long val) {
    long long old = *address, assumed;
    do {
        assumed = old;
        if (assumed >= val) break;
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ unsigned long long atomicMax(unsigned long long *address, unsigned long long val) {
    unsigned long long old = *address, assumed;
    do {
        assumed = old;
        if (assumed >= val) break;
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ float atomicMax(float *address, float val) {
    int *as_i = reinterpret_cast<int *>(address);
    int old = *as_i, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = __sync_val_compare_and_swap(as_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}
__device__ __forceinline__ int atomicMin(int *address, int val) {
    int old = *address, assumed;
    do {
        assumed = old;
        if (assumed <= val) break;
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ unsigned int atomicMin(unsigned int *address, unsigned int val) {
    unsigned int old = *address, assumed;
    do {
        assumed = old;
        if (assumed <= val) break;
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ long long atomicMin(long long *address, long long val) {
    long long old = *address, assumed;
    do {
        assumed = old;
        if (assumed <= val) break;
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ unsigned long long atomicMin(unsigned long long *address, unsigned long long val) {
    unsigned long long old = *address, assumed;
    do {
        assumed = old;
        if (assumed <= val) break;
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ float atomicMin(float *address, float val) {
    int *as_i = reinterpret_cast<int *>(address);
    int old = *as_i, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) <= val) break;
        old = __sync_val_compare_and_swap(as_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}
__device__ __forceinline__ int atomicOr(int *address, int val) {
    return __atomic_fetch_or(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicOr(unsigned int *address, unsigned int val) {
    return __atomic_fetch_or(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned long long atomicOr(unsigned long long *address, unsigned long long val) {
    return __atomic_fetch_or(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ int atomicAnd(int *address, int val) {
    return __atomic_fetch_and(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicAnd(unsigned int *address, unsigned int val) {
    return __atomic_fetch_and(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned long long atomicAnd(unsigned long long *address, unsigned long long val) {
    return __atomic_fetch_and(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ int atomicXor(int *address, int val) {
    return __atomic_fetch_xor(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicXor(unsigned int *address, unsigned int val) {
    return __atomic_fetch_xor(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned long long atomicXor(unsigned long long *address, unsigned long long val) {
    return __atomic_fetch_xor(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ int atomicExch(int *address, int val) {
    return __atomic_exchange_n(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicExch(unsigned int *address, unsigned int val) {
    return __atomic_exchange_n(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned long long atomicExch(unsigned long long *address, unsigned long long val) {
    return __atomic_exchange_n(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ float atomicExch(float *address, float val) {
    int old = __atomic_exchange_n(reinterpret_cast<int *>(address), __float_as_int(val), __ATOMIC_RELAXED);
    return __int_as_float(old);
}
__device__ __forceinline__ int atomicCAS(int *address, int compare, int val) {
    return __sync_val_compare_and_swap(address, compare, val);
}
__device__ __forceinline__ unsigned int atomicCAS(unsigned int *address, unsigned int compare, unsigned int val) {
    return __sync_val_compare_and_swap(address, compare, val);
}
__device__ __forceinline__ unsigned long long atomicCAS(unsigned long long *address, unsigned long long compare, unsigned long long val) {
    return __sync_val_compare_and_swap(address, compare, val);
}
__device__ __forceinline__ unsigned int atomicInc(unsigned int *address, unsigned int val) {
    unsigned int old = *address, assumed;
    do {
        assumed = old;
        unsigned int next = (assumed >= val) ? 0u : (assumed + 1u);
        old = __sync_val_compare_and_swap(address, assumed, next);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ unsigned int atomicDec(unsigned int *address, unsigned int val) {
    unsigned int old = *address, assumed;
    do {
        assumed = old;
        unsigned int next = (assumed == 0u || assumed > val) ? val : (assumed - 1u);
        old = __sync_val_compare_and_swap(address, assumed, next);
    } while (assumed != old);
    return old;
}

#elif defined(__CUDACC__) || defined(__HIP__)
/* Host-pass declarations so Clang's `--cuda-host-only` pass can parse `__device__` functions
   that call warp/bit/atomic intrinsics (e.g. `atomicAggregate`, `blas-zgemm`). */
__device__ unsigned long long __activemask(void);
__device__ unsigned long long __ballot_sync(unsigned long long mask, int pred);
__device__ int __all_sync(unsigned long long mask, int pred);
__device__ int __any_sync(unsigned long long mask, int pred);
template <typename T>
__device__ unsigned long long __match_any_sync(unsigned long long mask, T value);

__device__ int __shfl_sync(unsigned long long mask, int var, int src_lane, int width = 32);
__device__ unsigned int __shfl_sync(unsigned long long mask, unsigned int var, int src_lane, int width = 32);
__device__ long __shfl_sync(unsigned long long mask, long var, int src_lane, int width = 32);
__device__ unsigned long __shfl_sync(unsigned long long mask, unsigned long var, int src_lane, int width = 32);
__device__ long long __shfl_sync(unsigned long long mask, long long var, int src_lane, int width = 32);
__device__ unsigned long long __shfl_sync(unsigned long long mask, unsigned long long var, int src_lane, int width = 32);
__device__ float __shfl_sync(unsigned long long mask, float var, int src_lane, int width = 32);
__device__ double __shfl_sync(unsigned long long mask, double var, int src_lane, int width = 32);

__device__ int __shfl_xor_sync(unsigned long long mask, int var, int lane_mask, int width = 32);
__device__ unsigned int __shfl_xor_sync(unsigned long long mask, unsigned int var, int lane_mask, int width = 32);
__device__ long __shfl_xor_sync(unsigned long long mask, long var, int lane_mask, int width = 32);
__device__ unsigned long __shfl_xor_sync(unsigned long long mask, unsigned long var, int lane_mask, int width = 32);
__device__ long long __shfl_xor_sync(unsigned long long mask, long long var, int lane_mask, int width = 32);
__device__ unsigned long long __shfl_xor_sync(unsigned long long mask, unsigned long long var, int lane_mask, int width = 32);
__device__ float __shfl_xor_sync(unsigned long long mask, float var, int lane_mask, int width = 32);
__device__ double __shfl_xor_sync(unsigned long long mask, double var, int lane_mask, int width = 32);

__device__ int __shfl_down_sync(unsigned long long mask, int var, unsigned int delta, int width = 32);
__device__ unsigned int __shfl_down_sync(unsigned long long mask, unsigned int var, unsigned int delta, int width = 32);
__device__ long __shfl_down_sync(unsigned long long mask, long var, unsigned int delta, int width = 32);
__device__ unsigned long __shfl_down_sync(unsigned long long mask, unsigned long var, unsigned int delta, int width = 32);
__device__ long long __shfl_down_sync(unsigned long long mask, long long var, unsigned int delta, int width = 32);
__device__ unsigned long long __shfl_down_sync(unsigned long long mask, unsigned long long var, unsigned int delta, int width = 32);
__device__ float __shfl_down_sync(unsigned long long mask, float var, unsigned int delta, int width = 32);
__device__ double __shfl_down_sync(unsigned long long mask, double var, unsigned int delta, int width = 32);

__device__ int __shfl_up_sync(unsigned long long mask, int var, unsigned int delta, int width = 32);
__device__ unsigned int __shfl_up_sync(unsigned long long mask, unsigned int var, unsigned int delta, int width = 32);
__device__ long __shfl_up_sync(unsigned long long mask, long var, unsigned int delta, int width = 32);
__device__ unsigned long __shfl_up_sync(unsigned long long mask, unsigned long var, unsigned int delta, int width = 32);
__device__ long long __shfl_up_sync(unsigned long long mask, long long var, unsigned int delta, int width = 32);
__device__ unsigned long long __shfl_up_sync(unsigned long long mask, unsigned long long var, unsigned int delta, int width = 32);
__device__ float __shfl_up_sync(unsigned long long mask, float var, unsigned int delta, int width = 32);
__device__ double __shfl_up_sync(unsigned long long mask, double var, unsigned int delta, int width = 32);

struct __amda_host_dim_stub { unsigned int x, y, z; };
__device__ extern const __amda_host_dim_stub threadIdx;
__device__ extern const __amda_host_dim_stub blockIdx;
__device__ extern const __amda_host_dim_stub blockDim;
__device__ extern const __amda_host_dim_stub gridDim;

#if defined(__HIP__) && !(defined(__WAVE32__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32))
static constexpr int warpSize = 64;
#else
static constexpr int warpSize = 32;
#endif

template <typename... Args>
__device__ int printf(const char *, Args...);

__device__ void __syncthreads();
__device__ void __syncwarp(unsigned int = 0xffffffffu);
__device__ void __threadfence();
__device__ void __threadfence_block();
__device__ void __threadfence_system();
__device__ int __float_as_int(float x);
__device__ float __int_as_float(int x);
__device__ unsigned int __float_as_uint(float x);
__device__ float __uint_as_float(unsigned int x);
__device__ long long __double_as_longlong(double x);
__device__ double __longlong_as_double(long long x);
__device__ int min(int a, int b);
__device__ unsigned int min(unsigned int a, unsigned int b);
__device__ unsigned int min(int a, unsigned int b);
__device__ unsigned int min(unsigned int a, int b);
__device__ long min(long a, long b);
__device__ unsigned long min(unsigned long a, unsigned long b);
__device__ unsigned long min(long a, unsigned long b);
__device__ unsigned long min(unsigned long a, long b);
__device__ long long min(long long a, long long b);
__device__ unsigned long long min(unsigned long long a, unsigned long long b);
__device__ unsigned long long min(long long a, unsigned long long b);
__device__ unsigned long long min(unsigned long long a, long long b);
__device__ float min(float a, float b);
__device__ double min(double a, double b);
__device__ int max(int a, int b);
__device__ unsigned int max(unsigned int a, unsigned int b);
__device__ unsigned int max(int a, unsigned int b);
__device__ unsigned int max(unsigned int a, int b);
__device__ long max(long a, long b);
__device__ unsigned long max(unsigned long a, unsigned long b);
__device__ unsigned long max(long a, unsigned long b);
__device__ unsigned long max(unsigned long a, long b);
__device__ long long max(long long a, long long b);
__device__ unsigned long long max(unsigned long long a, unsigned long long b);
__device__ unsigned long long max(long long a, unsigned long long b);
__device__ unsigned long long max(unsigned long long a, long long b);
__device__ float max(float a, float b);
__device__ double max(double a, double b);
__device__ float __expf(float x);
__device__ float __logf(float x);
__device__ float __log2f(float x);
__device__ float __sinf(float x);
__device__ float __cosf(float x);
__device__ float expf(float x);
__device__ float exp2f(float x);
__device__ float expm1f(float x);
__device__ float logf(float x);
__device__ float log2f(float x);
__device__ float log1pf(float x);
__device__ float log10f(float x);
__device__ float sinf(float x);
__device__ float cosf(float x);
__device__ float tanf(float x);
__device__ float sinhf(float x);
__device__ float coshf(float x);
__device__ float tanhf(float x);
__device__ float atanf(float x);
__device__ float atan2f(float y, float x);
__device__ float asinf(float x);
__device__ float acosf(float x);
__device__ float asinhf(float x);
__device__ float acoshf(float x);
__device__ float atanhf(float x);
__device__ float erff(float x);
__device__ float erfcf(float x);
__device__ float powf(float a, float b);
__device__ float sqrtf(float x);
__device__ float rsqrtf(float x);
__device__ float fabsf(float x);
__device__ float fmaf(float a, float b, float c);
__device__ float fmaxf(float a, float b);
__device__ float fminf(float a, float b);
__device__ float floorf(float x);
__device__ float ceilf(float x);
__device__ float truncf(float x);
__device__ float roundf(float x);
__device__ float rintf(float x);
__device__ float nearbyintf(float x);
__device__ float fmodf(float x, float y);
__device__ float hypotf(float x, float y);
__device__ float cbrtf(float x);
__device__ float copysignf(float x, float y);
__device__ bool signbit(float x);
__device__ bool isfinite(float x);
__device__ double exp(double x);
__device__ double exp2(double x);
__device__ double expm1(double x);
__device__ double log(double x);
__device__ double log2(double x);
__device__ double log1p(double x);
__device__ double log10(double x);
__device__ double sin(double x);
__device__ double cos(double x);
__device__ double tan(double x);
__device__ double sinh(double x);
__device__ double cosh(double x);
__device__ double tanh(double x);
__device__ double atan(double x);
__device__ double atan2(double y, double x);
__device__ double asin(double x);
__device__ double acos(double x);
__device__ double asinh(double x);
__device__ double acosh(double x);
__device__ double atanh(double x);
__device__ double erf(double x);
__device__ double erfc(double x);
__device__ double pow(double a, double b);
__device__ double sqrt(double x);
__device__ double rsqrt(double x);
__device__ double fabs(double x);
__device__ double fma(double a, double b, double c);
__device__ double fmax(double a, double b);
__device__ double fmin(double a, double b);
__device__ double floor(double x);
__device__ double ceil(double x);
__device__ double trunc(double x);
__device__ double round(double x);
__device__ double rint(double x);
__device__ double nearbyint(double x);
__device__ double fmod(double x, double y);
__device__ double hypot(double x, double y);
__device__ double cbrt(double x);
__device__ double copysign(double x, double y);
__device__ bool signbit(double x);
__device__ bool isfinite(double x);
__device__ bool isnan(float x);
__device__ bool isnan(double x);
__device__ bool isinf(float x);
__device__ bool isinf(double x);

__device__ void *memcpy(void *dst, const void *src, size_t n);
__device__ void *memset(void *dst, int c, size_t n);
__device__ int __ffs(int x);
__device__ int __ffsll(long long x);
__device__ int __clz(int x);
__device__ int __clzll(long long x);
__device__ unsigned int __brev(unsigned int x);
__device__ unsigned long long __brevll(unsigned long long x);
__device__ unsigned int __byte_perm(unsigned int x, unsigned int y, unsigned int s);
__device__ int __popc(unsigned int x);
__device__ int __popcll(unsigned long long x);
__device__ unsigned int __umulhi(unsigned int a, unsigned int b);
__device__ int __mulhi(int a, int b);
__device__ unsigned long long __umul64hi(unsigned long long a, unsigned long long b);
__device__ long long __mul64hi(long long a, long long b);
__device__ unsigned int __reduce_add_sync(unsigned int mask, unsigned int val);
__device__ int __reduce_add_sync(unsigned int mask, int val);
__device__ unsigned int __reduce_min_sync(unsigned int mask, unsigned int val);
__device__ int __reduce_min_sync(unsigned int mask, int val);
__device__ unsigned int __reduce_max_sync(unsigned int mask, unsigned int val);
__device__ int __reduce_max_sync(unsigned int mask, int val);
__device__ unsigned int __reduce_and_sync(unsigned int mask, unsigned int val);
__device__ unsigned int __reduce_or_sync(unsigned int mask, unsigned int val);
__device__ unsigned int __reduce_xor_sync(unsigned int mask, unsigned int val);
__device__ float __fadd_rn(float a, float b);
__device__ float __fsub_rn(float a, float b);
__device__ int __isnanf(float x);
__device__ int __mul24(int a, int b);
__device__ unsigned int __umul24(unsigned int a, unsigned int b);
__device__ unsigned int __funnelshift_r(unsigned int lo, unsigned int hi, unsigned int shift);
__device__ unsigned int __funnelshift_rc(unsigned int lo, unsigned int hi, unsigned int shift);
__device__ unsigned int __funnelshift_l(unsigned int lo, unsigned int hi, unsigned int shift);
__device__ unsigned int __funnelshift_lc(unsigned int lo, unsigned int hi, unsigned int shift);
__device__ unsigned int __vcmpne4(unsigned int a, unsigned int b);
__device__ unsigned int __vsub4(unsigned int a, unsigned int b);
__device__ unsigned int __vadd4(unsigned int a, unsigned int b);
__device__ void cudaGridDependencySynchronize();
__device__ void cudaTriggerProgrammaticLaunchCompletion();
__device__ float __fmul_rn(float a, float b);
__device__ float __fmaf_rn(float a, float b, float c);
__device__ float __frcp_rn(float x);
__device__ float __frsqrt_rn(float x);
__device__ float __fsqrt_rn(float x);
__device__ float __saturatef(float x);
__device__ int __float2int_rn(float x);
__device__ int __float2int_rz(float x);
__device__ int __float2int_rd(float x);
__device__ int __float2int_ru(float x);
__device__ unsigned int __float2uint_rn(float x);
__device__ unsigned int __float2uint_rz(float x);
__device__ unsigned int __float2uint_rd(float x);
__device__ unsigned int __float2uint_ru(float x);
__device__ float __int2float_rn(int x);
__device__ float __uint2float_rn(unsigned int x);
__device__ size_t __cvta_generic_to_shared(const void *ptr);
__device__ void *__cvta_shared_to_generic(size_t ptr);
__device__ size_t __cvta_generic_to_global(const void *ptr);
__device__ void *__cvta_global_to_generic(size_t ptr);
__device__ void __nanosleep(unsigned int ns);
__device__ void __trap();
__device__ int atomicAdd(int *address, int val);
__device__ unsigned int atomicAdd(unsigned int *address, unsigned int val);
__device__ long long atomicAdd(long long *address, long long val);
__device__ unsigned long atomicAdd(unsigned long *address, unsigned long val);
__device__ unsigned long long atomicAdd(unsigned long long *address, unsigned long long val);
__device__ float atomicAdd(float *address, float val);
__device__ double atomicAdd(double *address, double val);
__device__ int atomicSub(int *address, int val);
__device__ unsigned int atomicSub(unsigned int *address, unsigned int val);
__device__ int atomicMax(int *address, int val);
__device__ unsigned int atomicMax(unsigned int *address, unsigned int val);
__device__ long long atomicMax(long long *address, long long val);
__device__ unsigned long long atomicMax(unsigned long long *address, unsigned long long val);
__device__ float atomicMax(float *address, float val);
__device__ int atomicMin(int *address, int val);
__device__ unsigned int atomicMin(unsigned int *address, unsigned int val);
__device__ long long atomicMin(long long *address, long long val);
__device__ unsigned long long atomicMin(unsigned long long *address, unsigned long long val);
__device__ float atomicMin(float *address, float val);
__device__ int atomicOr(int *address, int val);
__device__ unsigned int atomicOr(unsigned int *address, unsigned int val);
__device__ unsigned long long atomicOr(unsigned long long *address, unsigned long long val);
__device__ int atomicAnd(int *address, int val);
__device__ unsigned int atomicAnd(unsigned int *address, unsigned int val);
__device__ unsigned long long atomicAnd(unsigned long long *address, unsigned long long val);
__device__ int atomicXor(int *address, int val);
__device__ unsigned int atomicXor(unsigned int *address, unsigned int val);
__device__ unsigned long long atomicXor(unsigned long long *address, unsigned long long val);
__device__ int atomicExch(int *address, int val);
__device__ unsigned int atomicExch(unsigned int *address, unsigned int val);
__device__ unsigned long long atomicExch(unsigned long long *address, unsigned long long val);
__device__ float atomicExch(float *address, float val);
__device__ int atomicCAS(int *address, int compare, int val);
__device__ unsigned int atomicCAS(unsigned int *address, unsigned int compare, unsigned int val);
__device__ unsigned long long atomicCAS(unsigned long long *address, unsigned long long compare, unsigned long long val);
__device__ unsigned int atomicInc(unsigned int *address, unsigned int val);
__device__ unsigned int atomicDec(unsigned int *address, unsigned int val);
#ifdef __cplusplus
extern "C" __device__ __attribute__((__noreturn__)) void __assert_fail(
    const char *, const char *, unsigned int, const char *
) noexcept;
#endif

#endif /* AMDA_ON_DEVICE */

#ifndef HUGE_VALF
#define HUGE_VALF (__builtin_huge_valf())
#endif
#ifndef HUGE_VAL
#define HUGE_VAL (__builtin_huge_val())
#endif

#endif /* AMDA_CUDA_DEVICE_H */
