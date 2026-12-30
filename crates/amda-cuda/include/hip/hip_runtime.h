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

#if (defined(__clang_major__) && __clang_major__ < 19) || \
    (AMDA_ON_DEVICE && defined(__has_builtin) && !__has_builtin(__builtin_amdgcn_wavefrontsize))
#if defined(__AMDGCN_WAVEFRONT_SIZE__)
__device__ __forceinline__ constexpr int __builtin_amdgcn_wavefrontsize(void) {
    return __AMDGCN_WAVEFRONT_SIZE__;
}
#else
__device__ __forceinline__ constexpr int __builtin_amdgcn_wavefrontsize(void) {
    return warpSize;
}
#endif
#endif

#include <cstdio>
static inline const char *hipGetErrorName(hipError_t err) { return cudaGetErrorName(err); }
static inline const char *hipGetErrorString(hipError_t err) { return cudaGetErrorString(err); }
static inline hipError_t hipGetLastError(void) { return cudaGetLastError(); }
static inline hipError_t hipPeekAtLastError(void) { return cudaPeekAtLastError(); }
static inline hipError_t hipGetDeviceCount(int *count) { return cudaGetDeviceCount(count); }
static inline hipError_t hipGetDevice(int *dev) { return cudaGetDevice(dev); }
static inline hipError_t hipSetDevice(int dev) { return cudaSetDevice(dev); }
static inline hipError_t hipDeviceSynchronize(void) { return cudaDeviceSynchronize(); }
static inline hipError_t hipStreamCreate(hipStream_t *s) { return cudaStreamCreate(s); }
static inline hipError_t hipStreamDestroy(hipStream_t s) { return cudaStreamDestroy(s); }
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

#define hipLaunchKernelGGL(kernel, blocks, threads, smem, stream, ...) \
    kernel<<<(blocks), (threads), (smem), (stream)>>>(__VA_ARGS__)

#if AMDA_ON_DEVICE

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

/* Device atomics (`atomicAdd`/`Sub`/`Max`/`Min`/`Or`/`And`/`Xor`/`Exch`/`CAS`/`Inc`/`Dec`)
   are provided by `../amda_cuda_device.h`, included above. */

#elif defined(__HIP__) || defined(__CUDACC__)
/* Host-pass declarations so Clang `--offload-host-only` parses device template bodies cleanly. */
__device__ double __hiloint2double(int hi, int lo);
__device__ int __double2hiint(double x);
__device__ int __double2loint(double x);
__device__ _Float16 __ocml_sqrt_f16(_Float16 x);
__device__ _Float16 __ocml_pown_f16(_Float16 x, int n);
#endif /* AMDA_ON_DEVICE */
#endif /* __cplusplus */

#endif /* AMDA_HIP_RUNTIME_H */
