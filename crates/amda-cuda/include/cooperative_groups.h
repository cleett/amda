/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room CUDA Cooperative Groups (`cooperative_groups.h`).
 */
#ifndef AMDA_STD_COOPERATIVE_GROUPS_H
#define AMDA_STD_COOPERATIVE_GROUPS_H

#include "amda_cuda_device.h"

#ifdef __cplusplus

namespace cooperative_groups {

class thread_group {
public:
    __device__ __forceinline__ void sync() const {
#if AMDA_ON_DEVICE
        __syncthreads();
#endif
    }
    __device__ __forceinline__ unsigned int size() const {
#if AMDA_ON_DEVICE
        return blockDim.x * blockDim.y * blockDim.z;
#else
        return 1u;
#endif
    }
    __device__ __forceinline__ unsigned int num_threads() const { return size(); }
    __device__ __forceinline__ unsigned int thread_rank() const {
#if AMDA_ON_DEVICE
        return (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
#else
        return 0u;
#endif
    }
    __device__ __forceinline__ bool is_valid() const { return true; }
};

class thread_block : public thread_group {
public:
    __device__ __forceinline__ dim3 group_index() const {
#if AMDA_ON_DEVICE
        return dim3(blockIdx.x, blockIdx.y, blockIdx.z);
#else
        return dim3(0, 0, 0);
#endif
    }
    __device__ __forceinline__ dim3 thread_index() const {
#if AMDA_ON_DEVICE
        return dim3(threadIdx.x, threadIdx.y, threadIdx.z);
#else
        return dim3(0, 0, 0);
#endif
    }
    __device__ __forceinline__ dim3 dim_threads() const {
#if AMDA_ON_DEVICE
        return dim3(blockDim.x, blockDim.y, blockDim.z);
#else
        return dim3(1, 1, 1);
#endif
    }
};

template <unsigned int Size, typename ParentT = thread_block>
class thread_block_tile {
    unsigned int _parent_rank;
    unsigned int _parent_size;
public:
    __device__ __forceinline__ thread_block_tile(unsigned int r = 0, unsigned int s = Size)
        : _parent_rank(r), _parent_size(s) {}
    __device__ __forceinline__ void sync() const {
#if AMDA_ON_DEVICE
        __syncwarp(0xffffffffu);
#endif
    }
    __device__ __forceinline__ constexpr unsigned int size() const { return Size; }
    __device__ __forceinline__ constexpr unsigned int num_threads() const { return Size; }
    __device__ __forceinline__ unsigned int thread_rank() const { return _parent_rank & (Size - 1u); }
    __device__ __forceinline__ unsigned int meta_group_rank() const { return _parent_rank / Size; }
    __device__ __forceinline__ unsigned int meta_group_size() const { return (_parent_size + Size - 1u) / Size; }

    template <typename T>
    __device__ __forceinline__ T shfl(T var, int srcLane) const {
#if AMDA_ON_DEVICE
        return __shfl_sync(0xffffffffffffffffull, var, srcLane, (int)Size);
#else
        (void)srcLane;
        return var;
#endif
    }
    template <typename T>
    __device__ __forceinline__ T shfl_down(T var, unsigned int delta) const {
#if AMDA_ON_DEVICE
        return __shfl_down_sync(0xffffffffffffffffull, var, delta, (int)Size);
#else
        (void)delta;
        return var;
#endif
    }
    template <typename T>
    __device__ __forceinline__ T shfl_xor(T var, int laneMask) const {
#if AMDA_ON_DEVICE
        return __shfl_xor_sync(0xffffffffffffffffull, var, laneMask, (int)Size);
#else
        (void)laneMask;
        return var;
#endif
    }
    __device__ __forceinline__ int any(int pred) const {
#if AMDA_ON_DEVICE
        int acc = pred != 0;
        for (unsigned int d = Size >> 1; d > 0; d >>= 1) {
            acc |= __shfl_xor_sync(0xffffffffffffffffull, acc, (int)d, (int)Size);
        }
        return acc;
#else
        return pred != 0;
#endif
    }
    __device__ __forceinline__ int all(int pred) const {
#if AMDA_ON_DEVICE
        int acc = pred != 0;
        for (unsigned int d = Size >> 1; d > 0; d >>= 1) {
            acc &= __shfl_xor_sync(0xffffffffffffffffull, acc, (int)d, (int)Size);
        }
        return acc;
#else
        return pred != 0;
#endif
    }
};

class grid_group : public thread_group {
public:
    __device__ __forceinline__ void sync() const {
#if AMDA_ON_DEVICE
        __syncthreads();
#endif
    }
    __device__ __forceinline__ unsigned long long size() const {
#if AMDA_ON_DEVICE
        return (unsigned long long)(gridDim.x * blockDim.x) *
               (unsigned long long)(gridDim.y * blockDim.y) *
               (unsigned long long)(gridDim.z * blockDim.z);
#else
        return 1ull;
#endif
    }
    __device__ __forceinline__ unsigned long long thread_rank() const {
#if AMDA_ON_DEVICE
        unsigned long long block_threads =
            (unsigned long long)blockDim.x * blockDim.y * blockDim.z;
        unsigned long long block_id =
            (unsigned long long)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        unsigned long long tid =
            (unsigned long long)(threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
        return block_id * block_threads + tid;
#else
        return 0ull;
#endif
    }
    __device__ __forceinline__ unsigned long long num_threads() const { return size(); }
    __device__ __forceinline__ unsigned long long block_rank() const {
#if AMDA_ON_DEVICE
        return (unsigned long long)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
#else
        return 0ull;
#endif
    }
    __device__ __forceinline__ unsigned long long num_blocks() const {
#if AMDA_ON_DEVICE
        return (unsigned long long)gridDim.x * gridDim.y * gridDim.z;
#else
        return 1ull;
#endif
    }
    __device__ __forceinline__ dim3 dim_blocks() const {
#if AMDA_ON_DEVICE
        return dim3(gridDim.x, gridDim.y, gridDim.z);
#else
        return dim3(1, 1, 1);
#endif
    }
    __device__ __forceinline__ dim3 block_index() const {
#if AMDA_ON_DEVICE
        return dim3(blockIdx.x, blockIdx.y, blockIdx.z);
#else
        return dim3(0, 0, 0);
#endif
    }
};

__device__ __forceinline__ thread_block this_thread_block() {
    return thread_block{};
}

__device__ __forceinline__ grid_group this_grid() {
    return grid_group{};
}

template <unsigned int Size, typename ParentT>
__device__ __forceinline__ thread_block_tile<Size, ParentT> tiled_partition(const ParentT &g) {
    return thread_block_tile<Size, ParentT>(g.thread_rank(), g.size());
}

template <typename Group>
__device__ __forceinline__ void synchronize(const Group &g) {
    g.sync();
}

template <typename Group>
__device__ __forceinline__ void wait(const Group &g) {
    g.sync();
}

template <unsigned int Prior, typename Group>
__device__ __forceinline__ void wait_prior(const Group &g) {
    (void)Prior;
    g.sync();
}

} /* namespace cooperative_groups */

#endif /* __cplusplus */

#endif /* AMDA_STD_COOPERATIVE_GROUPS_H */
