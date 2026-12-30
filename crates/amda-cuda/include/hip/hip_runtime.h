/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room HIP runtime compatibility header backed by AMDA's `libamda_cuda`
 * driver/runtime and upstream Clang AMDGPU intrinsics (zero `/opt/rocm`).
 */
#ifndef AMDA_HIP_RUNTIME_H
#define AMDA_HIP_RUNTIME_H

#pragma once

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#ifndef __HIP_PLATFORM_HCC__
#define __HIP_PLATFORM_HCC__ 1
#endif

#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
#ifndef __noinline__
#define __noinline__ __attribute__((noinline))
#endif

#include "../amda_cuda_device.h"
#include "../cuda_runtime.h"

/* HIP memory scopes matching Clang/LLVM AMDGPU `__MEMORY_SCOPE_*` builtins */
#ifndef __HIP_MEMORY_SCOPE_SINGLETHREAD
#ifdef __MEMORY_SCOPE_DEVICE
#define __HIP_MEMORY_SCOPE_SINGLETHREAD __MEMORY_SCOPE_SINGLE
#define __HIP_MEMORY_SCOPE_WAVEFRONT    __MEMORY_SCOPE_WVFRNT
#define __HIP_MEMORY_SCOPE_WORKGROUP    __MEMORY_SCOPE_WRKGRP
#define __HIP_MEMORY_SCOPE_AGENT        __MEMORY_SCOPE_DEVICE
#define __HIP_MEMORY_SCOPE_SYSTEM       __MEMORY_SCOPE_SYSTEM
#else
#define __HIP_MEMORY_SCOPE_SINGLETHREAD 1
#define __HIP_MEMORY_SCOPE_WAVEFRONT    2
#define __HIP_MEMORY_SCOPE_WORKGROUP    3
#define __HIP_MEMORY_SCOPE_AGENT        4
#define __HIP_MEMORY_SCOPE_SYSTEM       5
#endif
#endif

/* Host/runtime API typedefs & CUDA bridge */
typedef cudaError_t hipError_t;
typedef cudaStream_t hipStream_t;
typedef cudaEvent_t hipEvent_t;
typedef cudaMemcpyKind hipMemcpyKind;
typedef cudaFuncAttribute hipFuncAttribute;
typedef cudaDeviceAttr hipDeviceAttribute_t;

static constexpr hipError_t hipSuccess = cudaSuccess;
static constexpr hipStream_t hipStreamDefault = (hipStream_t)0;
static constexpr hipMemcpyKind hipMemcpyHostToHost = cudaMemcpyHostToHost;
static constexpr hipMemcpyKind hipMemcpyHostToDevice = cudaMemcpyHostToDevice;
static constexpr hipMemcpyKind hipMemcpyDeviceToHost = cudaMemcpyDeviceToHost;
static constexpr hipMemcpyKind hipMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;
static constexpr hipMemcpyKind hipMemcpyDefault = cudaMemcpyDefault;

static constexpr hipFuncAttribute hipFuncAttributeMaxDynamicSharedMemorySize =
    cudaFuncAttributeMaxDynamicSharedMemorySize;
static constexpr hipFuncAttribute hipFuncAttributePreferredSharedMemoryCarveout =
    cudaFuncAttributePreferredSharedMemoryCarveout;

static constexpr hipDeviceAttribute_t hipDeviceAttributeMaxSharedMemoryPerBlock =
    cudaDevAttrMaxSharedMemoryPerBlock;
static constexpr hipDeviceAttribute_t hipDeviceAttributeMaxSharedMemoryPerBlockOptin =
    (hipDeviceAttribute_t)97; /* CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN */
static constexpr hipDeviceAttribute_t hipDeviceAttributeMaxSharedMemoryPerMultiprocessor =
    cudaDevAttrMaxSharedMemoryPerMultiprocessor;
static constexpr hipDeviceAttribute_t hipDeviceAttributeWarpSize =
    cudaDevAttrWarpSize;
static constexpr hipDeviceAttribute_t hipDeviceAttributeMultiprocessorCount =
    cudaDevAttrMultiProcessorCount;

#ifdef __cplusplus
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__has_builtin) && !__has_builtin(__builtin_amdgcn_wavefrontsize)
#if defined(__AMDGCN_WAVEFRONT_SIZE__)
__device__ __host__ __forceinline__ int __builtin_amdgcn_wavefrontsize(void) {
    return __AMDGCN_WAVEFRONT_SIZE__;
}
#else
__device__ __host__ __forceinline__ int __builtin_amdgcn_wavefrontsize(void) {
    return 64;
}
#endif
#endif

#if !AMDA_ON_DEVICE
#include <cstdio>
static inline const char *hipGetErrorName(hipError_t err) { return cudaGetErrorName(err); }
static inline const char *hipGetErrorString(hipError_t err) { return cudaGetErrorString(err); }
static inline hipError_t hipGetLastError(void) { return cudaGetLastError(); }
static inline hipError_t hipPeekAtLastError(void) { return cudaPeekAtLastError(); }
static inline hipError_t hipGetDevice(int *dev) { return cudaGetDevice(dev); }
static inline hipError_t hipSetDevice(int dev) { return cudaSetDevice(dev); }
static inline hipError_t hipDeviceSynchronize(void) { return cudaDeviceSynchronize(); }
static inline hipError_t hipStreamSynchronize(hipStream_t s) { return cudaStreamSynchronize(s); }
static inline hipError_t hipDeviceGetAttribute(int *val, hipDeviceAttribute_t attr, int dev) {
    return cudaDeviceGetAttribute(val, attr, dev);
}
static inline hipError_t hipFuncSetAttribute(const void *fn, hipFuncAttribute attr, int val) {
    return cudaFuncSetAttribute(fn, attr, val);
}
static inline hipError_t hipMalloc(void **ptr, size_t size) { return cudaMalloc(ptr, size); }
static inline hipError_t hipFree(void *ptr) { return cudaFree(ptr); }
static inline hipError_t hipMemcpy(void *dst, const void *src, size_t size, hipMemcpyKind kind) {
    return cudaMemcpy(dst, src, size, kind);
}
static inline hipError_t hipMemcpyAsync(void *dst, const void *src, size_t size, hipMemcpyKind kind, hipStream_t s) {
    return cudaMemcpyAsync(dst, src, size, kind, s);
}
static inline hipError_t hipMemset(void *dst, int val, size_t size) {
    return cudaMemset(dst, val, size);
}
static inline hipError_t hipMemsetAsync(void *dst, int val, size_t size, hipStream_t s) {
    return cudaMemsetAsync(dst, val, size, s);
}
#endif /* !AMDA_ON_DEVICE */

#define hipLaunchKernelGGL(kernel, blocks, threads, smem, stream, ...) \
    kernel<<<(blocks), (threads), (smem), (stream)>>>(__VA_ARGS__)

#if AMDA_ON_DEVICE

template <typename... Args>
__device__ __forceinline__ int printf(const char *, Args...) {
    return 0;
}

__device__ __forceinline__ void __threadfence_system() {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

__device__ __forceinline__ double __hiloint2double(int hi, int lo) {
    unsigned long long bits =
        ((unsigned long long)(unsigned int)hi << 32) | (unsigned long long)(unsigned int)lo;
    return __longlong_as_double((long long)bits);
}
__device__ __forceinline__ int __double2hiint(double x) {
    return (int)(((unsigned long long)__double_as_longlong(x)) >> 32);
}
__device__ __forceinline__ int __double2loint(double x) {
    return (int)((unsigned long long)__double_as_longlong(x));
}

__device__ __forceinline__ bool signbit(float x) {
    return (__float_as_uint(x) & 0x80000000u) != 0u;
}
__device__ __forceinline__ bool signbit(double x) {
    return (((unsigned long long)__double_as_longlong(x)) & 0x8000000000000000ull) != 0ull;
}
__device__ __forceinline__ float truncf(float x) { return __builtin_truncf(x); }
__device__ __forceinline__ double trunc(double x) { return __builtin_trunc(x); }
__device__ __forceinline__ float fmodf(float x, float y) {
    float q = __builtin_truncf(x / y);
    return x - q * y;
}
__device__ __forceinline__ float __amda_sinh_cos_safe_exp(float x) {
    float cx = x > 80.0f ? 80.0f : (x < -80.0f ? -80.0f : x);
    return __expf(cx);
}
__device__ __forceinline__ float sinhf(float x) {
    float e = __amda_sinh_cos_safe_exp(x);
    return 0.5f * (e - 1.0f / e);
}
__device__ __forceinline__ float coshf(float x) {
    float e = __amda_sinh_cos_safe_exp(x);
    return 0.5f * (e + 1.0f / e);
}
__device__ __forceinline__ float tanf(float x) {
    return __sinf(x) / __cosf(x);
}

/* Clean-room inline OCML math helpers referenced by TileLang `tl_templates/hip/common.h`. */
extern "C++" __device__ __forceinline__ _Float16 __ocml_sqrt_f16(_Float16 x) {
    return static_cast<_Float16>(__builtin_sqrtf(static_cast<float>(x)));
}
extern "C++" __device__ __forceinline__ _Float16 __ocml_pown_f16(_Float16 x, int n) {
    if (n == 0) {
        return static_cast<_Float16>(1.0f);
    }
    bool neg = n < 0;
    unsigned int exp_u = neg ? (0u - static_cast<unsigned int>(n)) : static_cast<unsigned int>(n);
    float base = static_cast<float>(x);
    float acc = 1.0f;
    while (exp_u != 0u) {
        if ((exp_u & 1u) != 0u) {
            acc *= base;
        }
        base *= base;
        exp_u >>= 1;
    }
    return static_cast<_Float16>(neg ? (1.0f / acc) : acc);
}

/* Note: `__hip_atomic_{load,store,exchange,fetch_add,compare_exchange_strong}` are native
   Clang builtins under `-x hip` and must NOT be redeclared here. */

/* Additional integer & float atomics used by TileLang `tl_templates/hip/atomic.h` */
__device__ __forceinline__ long long atomicAdd(long long *address, long long val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned long atomicAdd(unsigned long *address, unsigned long val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ float atomicMax(float *address, float val) {
    int *as_i = reinterpret_cast<int *>(address);
    int old = *as_i;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) {
            break;
        }
        old = __sync_val_compare_and_swap(as_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}
__device__ __forceinline__ int atomicMin(int *address, int val) {
    return __atomic_fetch_min(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicMin(unsigned int *address, unsigned int val) {
    return __atomic_fetch_min(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ long long atomicMin(long long *address, long long val) {
    long long old = *address;
    long long assumed;
    do {
        assumed = old;
        if (assumed <= val) {
            break;
        }
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ unsigned long long atomicMin(unsigned long long *address, unsigned long long val) {
    unsigned long long old = *address;
    unsigned long long assumed;
    do {
        assumed = old;
        if (assumed <= val) {
            break;
        }
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ float atomicMin(float *address, float val) {
    int *as_i = reinterpret_cast<int *>(address);
    int old = *as_i;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) <= val) {
            break;
        }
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
__device__ __forceinline__ int atomicXor(int *address, int val) {
    return __atomic_fetch_xor(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicXor(unsigned int *address, unsigned int val) {
    return __atomic_fetch_xor(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ int atomicExch(int *address, int val) {
    return __atomic_exchange_n(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicExch(unsigned int *address, unsigned int val) {
    return __atomic_exchange_n(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ float atomicExch(float *address, float val) {
    int old = __atomic_exchange_n(reinterpret_cast<int *>(address), __float_as_int(val), __ATOMIC_RELAXED);
    return __int_as_float(old);
}

#elif defined(__HIP__) || defined(__CUDACC__)
/* Host-pass declarations so Clang `--offload-host-only` parses device template bodies cleanly. */
__device__ void __threadfence_system();
__device__ double __hiloint2double(int hi, int lo);
__device__ int __double2hiint(double x);
__device__ int __double2loint(double x);
__device__ bool signbit(float x);
__device__ bool signbit(double x);
__device__ float truncf(float x);
__device__ double trunc(double x);
__device__ float fmodf(float x, float y);
__device__ float sinhf(float x);
__device__ float coshf(float x);
__device__ float tanf(float x);
__device__ _Float16 __ocml_sqrt_f16(_Float16 x);
__device__ _Float16 __ocml_pown_f16(_Float16 x, int n);
__device__ int atomicAdd(int *address, int val);
__device__ unsigned int atomicAdd(unsigned int *address, unsigned int val);
__device__ long long atomicAdd(long long *address, long long val);
__device__ unsigned long atomicAdd(unsigned long *address, unsigned long val);
__device__ unsigned long long atomicAdd(unsigned long long *address, unsigned long long val);
__device__ float atomicAdd(float *address, float val);
__device__ double atomicAdd(double *address, double val);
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
__device__ int atomicXor(int *address, int val);
__device__ unsigned int atomicXor(unsigned int *address, unsigned int val);
__device__ int atomicExch(int *address, int val);
__device__ unsigned int atomicExch(unsigned int *address, unsigned int val);
__device__ float atomicExch(float *address, float val);
__device__ int atomicCAS(int *address, int compare, int val);
__device__ unsigned int atomicCAS(unsigned int *address, unsigned int compare, unsigned int val);
__device__ unsigned long long atomicCAS(unsigned long long *address, unsigned long long compare, unsigned long long val);
__device__ int __float_as_int(float x);
__device__ float __int_as_float(int x);
__device__ unsigned int __float_as_uint(float x);
__device__ float __uint_as_float(unsigned int x);
__device__ long long __double_as_longlong(double x);
__device__ double __longlong_as_double(long long x);
__device__ float roundf(float x);
__device__ double round(double x);
__device__ float fabsf(float x);
__device__ float fminf(float a, float b);
__device__ float fmaxf(float a, float b);
__device__ float sqrtf(float x);
__device__ float rsqrtf(float x);
__device__ float expf(float x);
__device__ float exp2f(float x);
__device__ float logf(float x);
__device__ float log2f(float x);
__device__ float sinf(float x);
__device__ float cosf(float x);
__device__ float tanhf(float x);
__device__ float powf(float a, float b);
__device__ float floorf(float x);
__device__ float ceilf(float x);
__device__ float rintf(float x);
__device__ void __syncthreads();
__device__ void __threadfence();
__device__ void __threadfence_block();
#endif /* AMDA_ON_DEVICE */
#endif /* __cplusplus */

#endif /* AMDA_HIP_RUNTIME_H */
