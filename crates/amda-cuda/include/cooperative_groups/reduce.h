/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room CUDA Cooperative Groups reduction helpers (`cooperative_groups/reduce.h`).
 */
#ifndef AMDA_STD_COOPERATIVE_GROUPS_REDUCE_H
#define AMDA_STD_COOPERATIVE_GROUPS_REDUCE_H

#include "../cooperative_groups.h"

#ifdef __cplusplus

namespace cooperative_groups {

template <typename T>
struct plus {
    __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};

template <typename T>
struct less {
    __device__ __forceinline__ T operator()(T a, T b) const { return a < b ? a : b; }
};

template <typename T>
struct greater {
    __device__ __forceinline__ T operator()(T a, T b) const { return a > b ? a : b; }
};

template <typename T>
struct bit_and {
    __device__ __forceinline__ T operator()(T a, T b) const { return a & b; }
};

template <typename T>
struct bit_or {
    __device__ __forceinline__ T operator()(T a, T b) const { return a | b; }
};

template <typename T>
struct bit_xor {
    __device__ __forceinline__ T operator()(T a, T b) const { return a ^ b; }
};

template <unsigned int Size, typename ParentT, typename T, typename Op>
__device__ __forceinline__ T reduce(const thread_block_tile<Size, ParentT> &g, T val, Op op) {
    for (unsigned int mask = Size >> 1u; mask > 0u; mask >>= 1u) {
        val = op(val, g.shfl_xor(val, (int)mask));
    }
    return val;
}

} /* namespace cooperative_groups */

#endif /* __cplusplus */

#endif /* AMDA_STD_COOPERATIVE_GROUPS_REDUCE_H */
