/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room HIP FP16 compatibility header bridging `cuda_fp16.h` and Clang `_Float16`.
 */
#ifndef AMDA_HIP_FP16_H
#define AMDA_HIP_FP16_H

#pragma once

#include "../cuda_fp16.h"

#ifdef __cplusplus
typedef _Float16 __hip_fp16x2 __attribute__((ext_vector_type(2)));

__host__ __device__ __forceinline__ __half2 __half2half2(__half a) {
    return __half2(a, a);
}
__host__ __device__ __forceinline__ __half2 __float2half2_rn_hip(float a) {
    return __float2half2_rn(a);
}

#if AMDA_ON_DEVICE
__device__ __forceinline__ __half hexp(__half x) {
    return __float2half(__expf(__half2float(x)));
}
__device__ __forceinline__ __half hlog(__half x) {
    return __float2half(__logf(__half2float(x)));
}
__device__ __forceinline__ __half hsqrt(__half x) {
    return __float2half(sqrtf(__half2float(x)));
}
#endif
#endif /* __cplusplus */

#endif /* AMDA_HIP_FP16_H */
