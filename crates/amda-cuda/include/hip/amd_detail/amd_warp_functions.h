/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room AMDGPU warp shuffle & ballot intrinsics (`amd_warp_functions.h`).
 * Uses upstream Clang `__builtin_amdgcn_ds_bpermute`, `__builtin_amdgcn_mbcnt_*`,
 * and `__builtin_amdgcn_ballot_*` with zero ROCm dependency.
 */
#ifndef AMDA_HIP_AMD_WARP_FUNCTIONS_H
#define AMDA_HIP_AMD_WARP_FUNCTIONS_H

#pragma once

#include "../hip_runtime.h"
#include "../hip_bf16.h"
#include "../hip_fp16.h"

#ifdef __cplusplus
#if AMDA_ON_DEVICE && defined(__AMDGCN__)

__device__ __forceinline__ unsigned int __lane_id() {
    return __amda_lane_id();
}

__device__ __forceinline__ int __shfl(int var, int src_lane, int width = warpSize) {
    return __shfl_sync(0xffffffffffffffffull, var, src_lane, width);
}
__device__ __forceinline__ unsigned int __shfl(unsigned int var, int src_lane, int width = warpSize) {
    return __shfl_sync(0xffffffffffffffffull, var, src_lane, width);
}
__device__ __forceinline__ long __shfl(long var, int src_lane, int width = warpSize) {
    return __shfl_sync(0xffffffffffffffffull, var, src_lane, width);
}
__device__ __forceinline__ unsigned long __shfl(unsigned long var, int src_lane, int width = warpSize) {
    return __shfl_sync(0xffffffffffffffffull, var, src_lane, width);
}
__device__ __forceinline__ long long __shfl(long long var, int src_lane, int width = warpSize) {
    return __shfl_sync(0xffffffffffffffffull, var, src_lane, width);
}
__device__ __forceinline__ unsigned long long __shfl(unsigned long long var, int src_lane, int width = warpSize) {
    return __shfl_sync(0xffffffffffffffffull, var, src_lane, width);
}
__device__ __forceinline__ float __shfl(float var, int src_lane, int width = warpSize) {
    return __shfl_sync(0xffffffffffffffffull, var, src_lane, width);
}
__device__ __forceinline__ double __shfl(double var, int src_lane, int width = warpSize) {
    return __shfl_sync(0xffffffffffffffffull, var, src_lane, width);
}

__device__ __forceinline__ int __shfl_xor(int var, int lane_mask, int width = warpSize) {
    return __shfl_xor_sync(0xffffffffffffffffull, var, lane_mask, width);
}
__device__ __forceinline__ unsigned int __shfl_xor(unsigned int var, int lane_mask, int width = warpSize) {
    return __shfl_xor_sync(0xffffffffffffffffull, var, lane_mask, width);
}
__device__ __forceinline__ long __shfl_xor(long var, int lane_mask, int width = warpSize) {
    return __shfl_xor_sync(0xffffffffffffffffull, var, lane_mask, width);
}
__device__ __forceinline__ unsigned long __shfl_xor(unsigned long var, int lane_mask, int width = warpSize) {
    return __shfl_xor_sync(0xffffffffffffffffull, var, lane_mask, width);
}
__device__ __forceinline__ long long __shfl_xor(long long var, int lane_mask, int width = warpSize) {
    return __shfl_xor_sync(0xffffffffffffffffull, var, lane_mask, width);
}
__device__ __forceinline__ unsigned long long __shfl_xor(unsigned long long var, int lane_mask, int width = warpSize) {
    return __shfl_xor_sync(0xffffffffffffffffull, var, lane_mask, width);
}
__device__ __forceinline__ float __shfl_xor(float var, int lane_mask, int width = warpSize) {
    return __shfl_xor_sync(0xffffffffffffffffull, var, lane_mask, width);
}
__device__ __forceinline__ double __shfl_xor(double var, int lane_mask, int width = warpSize) {
    return __shfl_xor_sync(0xffffffffffffffffull, var, lane_mask, width);
}

/* Note: `__shfl_down` for `(int|float|double, unsigned int, int)` is already in `amda_cuda_device.h`. */
__device__ __forceinline__ unsigned int __shfl_down(unsigned int var, unsigned int delta, int width = warpSize) {
    return __shfl_down_sync(0xffffffffffffffffull, var, delta, width);
}
__device__ __forceinline__ long __shfl_down(long var, unsigned int delta, int width = warpSize) {
    return __shfl_down_sync(0xffffffffffffffffull, var, delta, width);
}
__device__ __forceinline__ unsigned long __shfl_down(unsigned long var, unsigned int delta, int width = warpSize) {
    return __shfl_down_sync(0xffffffffffffffffull, var, delta, width);
}
__device__ __forceinline__ long long __shfl_down(long long var, unsigned int delta, int width = warpSize) {
    return __shfl_down_sync(0xffffffffffffffffull, var, delta, width);
}
__device__ __forceinline__ unsigned long long __shfl_down(unsigned long long var, unsigned int delta, int width = warpSize) {
    return __shfl_down_sync(0xffffffffffffffffull, var, delta, width);
}

__device__ __forceinline__ int __shfl_up(int var, unsigned int delta, int width = warpSize) {
    int lid = (int)__amda_lane_id();
    int seg = lid & ~(width - 1);
    int in_seg = lid & (width - 1);
    int cand = in_seg - (int)delta;
    int dst = seg | (cand >= 0 ? cand : in_seg);
    return __amda_shfl_b32_raw(var, dst);
}
__device__ __forceinline__ unsigned int __shfl_up(unsigned int var, unsigned int delta, int width = warpSize) {
    return (unsigned int)__shfl_up((int)var, delta, width);
}
__device__ __forceinline__ unsigned long long __shfl_up(unsigned long long var, unsigned int delta, int width = warpSize) {
    unsigned int lo = __shfl_up((unsigned int)var, delta, width);
    unsigned int hi = __shfl_up((unsigned int)(var >> 32), delta, width);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}
__device__ __forceinline__ long long __shfl_up(long long var, unsigned int delta, int width = warpSize) {
    return (long long)__shfl_up((unsigned long long)var, delta, width);
}
__device__ __forceinline__ long __shfl_up(long var, unsigned int delta, int width = warpSize) {
    if (sizeof(long) == 8) return (long)__shfl_up((unsigned long long)var, delta, width);
    return (long)__shfl_up((int)var, delta, width);
}
__device__ __forceinline__ unsigned long __shfl_up(unsigned long var, unsigned int delta, int width = warpSize) {
    if (sizeof(unsigned long) == 8) return (unsigned long)__shfl_up((unsigned long long)var, delta, width);
    return (unsigned long)__shfl_up((unsigned int)var, delta, width);
}
__device__ __forceinline__ float __shfl_up(float var, unsigned int delta, int width = warpSize) {
    int iv = 0;
    __builtin_memcpy(&iv, &var, 4);
    int ir = __shfl_up(iv, delta, width);
    float fr = 0.0f;
    __builtin_memcpy(&fr, &ir, 4);
    return fr;
}
__device__ __forceinline__ double __shfl_up(double var, unsigned int delta, int width = warpSize) {
    unsigned long long iv = 0;
    __builtin_memcpy(&iv, &var, 8);
    unsigned long long ir = __shfl_up(iv, delta, width);
    double dr = 0.0;
    __builtin_memcpy(&dr, &ir, 8);
    return dr;
}

__device__ __forceinline__ unsigned long long __ballot(int pred) {
    return (unsigned long long)__ballot_sync(0xffffffffffffffffull, pred);
}
__device__ __forceinline__ int __any(int pred) {
    return __any_sync(0xffffffffffffffffull, pred);
}
__device__ __forceinline__ int __all(int pred) {
    return __all_sync(0xffffffffffffffffull, pred);
}

#elif defined(__HIP__) || defined(__CUDACC__)
/* Host-pass declarations so Clang `--offload-host-only` parses device template bodies cleanly. */
__device__ unsigned int __lane_id();
__device__ int __shfl(int var, int src_lane, int width = 64);
__device__ unsigned int __shfl(unsigned int var, int src_lane, int width = 64);
__device__ long __shfl(long var, int src_lane, int width = 64);
__device__ unsigned long __shfl(unsigned long var, int src_lane, int width = 64);
__device__ long long __shfl(long long var, int src_lane, int width = 64);
__device__ unsigned long long __shfl(unsigned long long var, int src_lane, int width = 64);
__device__ float __shfl(float var, int src_lane, int width = 64);
__device__ double __shfl(double var, int src_lane, int width = 64);
__device__ int __shfl_xor(int var, int lane_mask, int width = 64);
__device__ unsigned int __shfl_xor(unsigned int var, int lane_mask, int width = 64);
__device__ long __shfl_xor(long var, int lane_mask, int width = 64);
__device__ unsigned long __shfl_xor(unsigned long var, int lane_mask, int width = 64);
__device__ long long __shfl_xor(long long var, int lane_mask, int width = 64);
__device__ unsigned long long __shfl_xor(unsigned long long var, int lane_mask, int width = 64);
__device__ float __shfl_xor(float var, int lane_mask, int width = 64);
__device__ double __shfl_xor(double var, int lane_mask, int width = 64);
__device__ int __shfl_down(int var, unsigned int delta, int width = 64);
__device__ unsigned int __shfl_down(unsigned int var, unsigned int delta, int width = 64);
__device__ long __shfl_down(long var, unsigned int delta, int width = 64);
__device__ unsigned long __shfl_down(unsigned long var, unsigned int delta, int width = 64);
__device__ long long __shfl_down(long long var, unsigned int delta, int width = 64);
__device__ unsigned long long __shfl_down(unsigned long long var, unsigned int delta, int width = 64);
__device__ float __shfl_down(float var, unsigned int delta, int width = 64);
__device__ double __shfl_down(double var, unsigned int delta, int width = 64);
__device__ int __shfl_up(int var, unsigned int delta, int width = 64);
__device__ unsigned int __shfl_up(unsigned int var, unsigned int delta, int width = 64);
__device__ long __shfl_up(long var, unsigned int delta, int width = 64);
__device__ unsigned long __shfl_up(unsigned long var, unsigned int delta, int width = 64);
__device__ long long __shfl_up(long long var, unsigned int delta, int width = 64);
__device__ unsigned long long __shfl_up(unsigned long long var, unsigned int delta, int width = 64);
__device__ float __shfl_up(float var, unsigned int delta, int width = 64);
__device__ double __shfl_up(double var, unsigned int delta, int width = 64);
__device__ unsigned long long __ballot(int pred);
__device__ int __any(int pred);
__device__ int __all(int pred);
#endif
#endif /* __cplusplus */

#endif /* AMDA_HIP_AMD_WARP_FUNCTIONS_H */
