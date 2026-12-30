/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room minimal CUB block/warp primitives (`cub/cub.cuh`).
 */
#ifndef AMDA_STD_CUB_CUH
#define AMDA_STD_CUB_CUH

#include <stdint.h>
#include "../amda_cuda_device.h"
#include "../cuda_runtime.h"

#ifdef __cplusplus

namespace cub {

enum BlockLoadAlgorithm {
    BLOCK_LOAD_DIRECT = 0,
    BLOCK_LOAD_VECTORIZE = 1,
    BLOCK_LOAD_TRANSPOSE = 2,
    BLOCK_LOAD_WARP_TRANSPOSE = 3,
    BLOCK_LOAD_STRIPED = 4
};

enum BlockStoreAlgorithm {
    BLOCK_STORE_DIRECT = 0,
    BLOCK_STORE_VECTORIZE = 1,
    BLOCK_STORE_TRANSPOSE = 2,
    BLOCK_STORE_WARP_TRANSPOSE = 3,
    BLOCK_STORE_STRIPED = 4
};

enum BlockScanAlgorithm {
    BLOCK_SCAN_RAKING = 0,
    BLOCK_SCAN_RAKING_MEMOIZE = 1,
    BLOCK_SCAN_WARP_SCANS = 2
};

enum BlockReduceAlgorithm {
    BLOCK_REDUCE_RAKING = 0,
    BLOCK_REDUCE_WARP_REDUCTIONS = 1
};

template <
    typename T,
    int BLOCK_DIM_X,
    int ITEMS_PER_THREAD,
    BlockLoadAlgorithm ALGORITHM = BLOCK_LOAD_DIRECT,
    int BLOCK_DIM_Y = 1,
    int BLOCK_DIM_Z = 1
>
class BlockLoad {
public:
    struct TempStorage {
        T data[BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z * ITEMS_PER_THREAD];
    };

private:
    TempStorage &_temp;

public:
    __device__ __forceinline__ explicit BlockLoad(TempStorage &temp_storage)
        : _temp(temp_storage) {}

    __device__ __forceinline__ void Load(const T *block_src, T (&items)[ITEMS_PER_THREAD]) {
        (void)_temp;
#if AMDA_ON_DEVICE
        const int tid = (threadIdx.z * BLOCK_DIM_Y + threadIdx.y) * BLOCK_DIM_X + threadIdx.x;
        const int base = tid * ITEMS_PER_THREAD;
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            items[i] = block_src[base + i];
        }
#else
        (void)block_src;
        (void)items;
#endif
    }

    __device__ __forceinline__ void Load(
        const T *block_src,
        T (&items)[ITEMS_PER_THREAD],
        int valid_items,
        T oob_default = T{}
    ) {
        (void)_temp;
#if AMDA_ON_DEVICE
        const int tid = (threadIdx.z * BLOCK_DIM_Y + threadIdx.y) * BLOCK_DIM_X + threadIdx.x;
        const int base = tid * ITEMS_PER_THREAD;
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            const int idx = base + i;
            items[i] = (idx < valid_items) ? block_src[idx] : oob_default;
        }
#else
        (void)block_src;
        (void)items;
        (void)valid_items;
        (void)oob_default;
#endif
    }
};

template <
    typename T,
    int BLOCK_DIM_X,
    int ITEMS_PER_THREAD,
    BlockStoreAlgorithm ALGORITHM = BLOCK_STORE_DIRECT,
    int BLOCK_DIM_Y = 1,
    int BLOCK_DIM_Z = 1
>
class BlockStore {
public:
    struct TempStorage {
        T data[BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z * ITEMS_PER_THREAD];
    };

private:
    TempStorage &_temp;

public:
    __device__ __forceinline__ explicit BlockStore(TempStorage &temp_storage)
        : _temp(temp_storage) {}

    __device__ __forceinline__ void Store(T *block_dst, const T (&items)[ITEMS_PER_THREAD]) {
        (void)_temp;
#if AMDA_ON_DEVICE
        const int tid = (threadIdx.z * BLOCK_DIM_Y + threadIdx.y) * BLOCK_DIM_X + threadIdx.x;
        const int base = tid * ITEMS_PER_THREAD;
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            block_dst[base + i] = items[i];
        }
#else
        (void)block_dst;
        (void)items;
#endif
    }

    __device__ __forceinline__ void Store(
        T *block_dst,
        const T (&items)[ITEMS_PER_THREAD],
        int valid_items
    ) {
        (void)_temp;
#if AMDA_ON_DEVICE
        const int tid = (threadIdx.z * BLOCK_DIM_Y + threadIdx.y) * BLOCK_DIM_X + threadIdx.x;
        const int base = tid * ITEMS_PER_THREAD;
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            const int idx = base + i;
            if (idx < valid_items) {
                block_dst[idx] = items[i];
            }
        }
#else
        (void)block_dst;
        (void)items;
        (void)valid_items;
#endif
    }
};

template <
    typename T,
    int BLOCK_DIM_X,
    BlockScanAlgorithm ALGORITHM = BLOCK_SCAN_RAKING,
    int BLOCK_DIM_Y = 1,
    int BLOCK_DIM_Z = 1
>
class BlockScan {
    static constexpr int kBlockThreads = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;

public:
    struct TempStorage {
        T data[kBlockThreads];
    };

private:
    TempStorage &_temp;

public:
    __device__ __forceinline__ explicit BlockScan(TempStorage &temp_storage)
        : _temp(temp_storage) {}

    template <typename ScanOp>
    __device__ __forceinline__ void InclusiveScan(T input, T &output, ScanOp scan_op) {
#if AMDA_ON_DEVICE
        const int tid = (threadIdx.z * BLOCK_DIM_Y + threadIdx.y) * BLOCK_DIM_X + threadIdx.x;
        _temp.data[tid] = input;
        __syncthreads();
        for (int offset = 1; offset < kBlockThreads; offset <<= 1) {
            T val = _temp.data[tid];
            if (tid >= offset) {
                val = scan_op(_temp.data[tid - offset], val);
            }
            __syncthreads();
            _temp.data[tid] = val;
            __syncthreads();
        }
        output = _temp.data[tid];
#else
        (void)scan_op;
        output = input;
#endif
    }

    template <typename ScanOp>
    __device__ __forceinline__ void InclusiveScan(
        T input,
        T &output,
        ScanOp scan_op,
        T &block_aggregate
    ) {
        InclusiveScan(input, output, scan_op);
#if AMDA_ON_DEVICE
        block_aggregate = _temp.data[kBlockThreads - 1];
#else
        block_aggregate = output;
#endif
    }

    __device__ __forceinline__ void InclusiveSum(T input, T &output) {
        struct SumOp {
            __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
        };
        InclusiveScan(input, output, SumOp{});
    }

    __device__ __forceinline__ void InclusiveSum(T input, T &output, T &block_aggregate) {
        struct SumOp {
            __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
        };
        InclusiveScan(input, output, SumOp{}, block_aggregate);
    }

    template <typename ScanOp>
    __device__ __forceinline__ void ExclusiveScan(T input, T &output, T initial_value, ScanOp scan_op) {
        T inc = input;
        InclusiveScan(input, inc, scan_op);
#if AMDA_ON_DEVICE
        const int tid = (threadIdx.z * BLOCK_DIM_Y + threadIdx.y) * BLOCK_DIM_X + threadIdx.x;
        output = (tid == 0) ? initial_value : scan_op(initial_value, _temp.data[tid - 1]);
#else
        (void)inc;
        output = initial_value;
#endif
    }

    __device__ __forceinline__ void ExclusiveSum(T input, T &output) {
        T inc = input;
        InclusiveSum(input, inc);
#if AMDA_ON_DEVICE
        const int tid = (threadIdx.z * BLOCK_DIM_Y + threadIdx.y) * BLOCK_DIM_X + threadIdx.x;
        output = (tid == 0) ? T{} : _temp.data[tid - 1];
#else
        (void)inc;
        output = T{};
#endif
    }

    __device__ __forceinline__ void ExclusiveSum(T input, T &output, T &block_aggregate) {
        ExclusiveSum(input, output);
#if AMDA_ON_DEVICE
        block_aggregate = _temp.data[kBlockThreads - 1];
#else
        block_aggregate = input;
#endif
    }
};

template <
    typename T,
    int BLOCK_DIM_X,
    BlockReduceAlgorithm ALGORITHM = BLOCK_REDUCE_RAKING,
    int BLOCK_DIM_Y = 1,
    int BLOCK_DIM_Z = 1
>
class BlockReduce {
    static constexpr int kBlockThreads = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;

public:
    struct TempStorage {
        T data[kBlockThreads];
    };

private:
    TempStorage &_temp;

public:
    __device__ __forceinline__ explicit BlockReduce(TempStorage &temp_storage)
        : _temp(temp_storage) {}

    template <typename ReductionOp>
    __device__ __forceinline__ T Reduce(T input, ReductionOp op, int valid_items = kBlockThreads) {
#if AMDA_ON_DEVICE
        const int tid = (threadIdx.z * BLOCK_DIM_Y + threadIdx.y) * BLOCK_DIM_X + threadIdx.x;
        if (tid < valid_items) {
            _temp.data[tid] = input;
        }
        __syncthreads();
        for (int stride = kBlockThreads >> 1; stride > 0; stride >>= 1) {
            if (tid < stride && tid + stride < valid_items) {
                _temp.data[tid] = op(_temp.data[tid], _temp.data[tid + stride]);
            }
            __syncthreads();
        }
        return _temp.data[0];
#else
        (void)op;
        (void)valid_items;
        return input;
#endif
    }

    __device__ __forceinline__ T Sum(T input, int valid_items = kBlockThreads) {
        struct SumOp {
            __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
        };
        return Reduce(input, SumOp{}, valid_items);
    }
};

template <typename T, int LOGICAL_WARP_THREADS = 32>
class WarpReduce {
public:
    struct TempStorage {
        T unused;
    };

    __device__ __forceinline__ explicit WarpReduce(TempStorage &temp_storage) {
        (void)temp_storage;
    }

    template <typename ReductionOp>
    __device__ __forceinline__ T Reduce(T input, ReductionOp op) {
#if AMDA_ON_DEVICE
        T acc = input;
        for (int delta = LOGICAL_WARP_THREADS >> 1; delta > 0; delta >>= 1) {
            acc = op(acc, __shfl_down_sync(0xffffffffffffffffull, acc, (unsigned int)delta, LOGICAL_WARP_THREADS));
        }
        return acc;
#else
        (void)op;
        return input;
#endif
    }

    __device__ __forceinline__ T Sum(T input) {
        struct SumOp {
            __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
        };
        return Reduce(input, SumOp{});
    }
};

namespace detail {

template <typename T>
__device__ __forceinline__ void swap_val(T &a, T &b) {
    T tmp = a;
    a = b;
    b = tmp;
}

template <typename KeyT, typename ValT>
__device__ __forceinline__ bool key_less(const KeyT &a, const KeyT &b, bool descending) {
    return descending ? (a > b) : (a < b);
}

template <typename KeyT, typename ValT>
__device__ __forceinline__ void sift_down(
    KeyT *keys,
    ValT *vals,
    int64_t root,
    int64_t end,
    bool descending
) {
    while (true) {
        int64_t child = root * 2 + 1;
        if (child >= end) {
            break;
        }
        if (child + 1 < end && key_less<KeyT, ValT>(keys[child], keys[child + 1], descending)) {
            ++child;
        }
        if (!key_less<KeyT, ValT>(keys[root], keys[child], descending)) {
            break;
        }
        swap_val(keys[root], keys[child]);
        swap_val(vals[root], vals[child]);
        root = child;
    }
}

template <typename KeyT, typename ValT>
__device__ __forceinline__ void heapsort_pairs(
    KeyT *keys,
    ValT *vals,
    int64_t n,
    bool descending
) {
    if (n <= 1) {
        return;
    }
    for (int64_t start = (n - 2) / 2; start >= 0; --start) {
        sift_down(keys, vals, start, n, descending);
        if (start == 0) {
            break;
        }
    }
    for (int64_t end = n - 1; end > 0; --end) {
        swap_val(keys[0], keys[end]);
        swap_val(vals[0], vals[end]);
        sift_down(keys, vals, 0, end, descending);
    }
}

#ifdef __CUDACC__
template <typename InputIt, typename OutT>
__global__ void device_reduce_sum_kernel(InputIt d_in, OutT *d_out, int64_t n) {
    using ReduceT = BlockReduce<OutT, 256>;
    __shared__ typename ReduceT::TempStorage temp;
    OutT acc = OutT{};
    for (int64_t i = (int64_t)threadIdx.x; i < n; i += 256) {
        acc += static_cast<OutT>(d_in[i]);
    }
    OutT total = ReduceT(temp).Sum(acc);
    if (threadIdx.x == 0) {
        *d_out = total;
    }
}

template <typename InputIt, typename OutT>
__global__ void device_scan_inclusive_sum_kernel(InputIt d_in, OutT *d_out, int64_t n) {
    using ScanT = BlockScan<OutT, 256>;
    __shared__ typename ScanT::TempStorage temp;
    __shared__ OutT slab_total;
    OutT running = OutT{};
    for (int64_t base = 0; base < n; base += 256) {
        const int64_t idx = base + (int64_t)threadIdx.x;
        const OutT val = (idx < n) ? static_cast<OutT>(d_in[idx]) : OutT{};
        OutT inc = OutT{};
        ScanT(temp).InclusiveSum(val, inc);
        if (idx < n) {
            d_out[idx] = running + inc;
        }
        if (threadIdx.x == 255) {
            slab_total = inc;
        }
        __syncthreads();
        running += slab_total;
        __syncthreads();
    }
}

template <typename KeyT, typename ValT>
__global__ void device_sort_pairs_kernel(
    const KeyT *d_keys_in,
    KeyT *d_keys_out,
    const ValT *d_vals_in,
    ValT *d_vals_out,
    int64_t n,
    bool descending
) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || n <= 0) {
        return;
    }
    if (d_keys_out != d_keys_in) {
        for (int64_t i = 0; i < n; ++i) {
            d_keys_out[i] = d_keys_in[i];
        }
    }
    if (d_vals_out != d_vals_in) {
        for (int64_t i = 0; i < n; ++i) {
            d_vals_out[i] = d_vals_in[i];
        }
    }
    heapsort_pairs(d_keys_out, d_vals_out, n, descending);
}

template <typename KeyT, typename ValT, typename OffsetIt>
__global__ void device_segmented_sort_pairs_kernel(
    const KeyT *d_keys_in,
    KeyT *d_keys_out,
    const ValT *d_vals_in,
    ValT *d_vals_out,
    int64_t num_segments,
    OffsetIt d_begin_offsets,
    OffsetIt d_end_offsets,
    bool descending
) {
    const int64_t seg = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (seg >= num_segments) {
        return;
    }
    const int64_t begin = (int64_t)d_begin_offsets[seg];
    const int64_t end = (int64_t)d_end_offsets[seg];
    const int64_t n = end - begin;
    if (n <= 0) {
        return;
    }
    KeyT *ko = d_keys_out + begin;
    ValT *vo = d_vals_out + begin;
    const KeyT *ki = d_keys_in + begin;
    const ValT *vi = d_vals_in + begin;
    if (ko != ki) {
        for (int64_t i = 0; i < n; ++i) {
            ko[i] = ki[i];
        }
    }
    if (vo != vi) {
        for (int64_t i = 0; i < n; ++i) {
            vo[i] = vi[i];
        }
    }
    heapsort_pairs(ko, vo, n, descending);
}
#endif /* __CUDACC__ */

} /* namespace detail */

struct DeviceReduce {
    template <typename InputIt, typename OutT>
    static inline cudaError_t Sum(
        void *d_temp_storage,
        size_t &temp_storage_bytes,
        InputIt d_in,
        OutT *d_out,
        int64_t num_items,
        cudaStream_t stream = 0
    ) {
        if (d_temp_storage == nullptr) {
            temp_storage_bytes = 256;
            return cudaSuccess;
        }
        if (num_items <= 0) {
            return cudaSuccess;
        }
#ifdef __CUDACC__
        detail::device_reduce_sum_kernel<<<1, 256, 0, stream>>>(d_in, d_out, num_items);
        return cudaGetLastError();
#else
        (void)d_in;
        (void)d_out;
        (void)stream;
        return cudaErrorNotSupported;
#endif
    }
};

struct DeviceScan {
    template <typename InputIt, typename OutT>
    static inline cudaError_t InclusiveSum(
        void *d_temp_storage,
        size_t &temp_storage_bytes,
        InputIt d_in,
        OutT *d_out,
        int64_t num_items,
        cudaStream_t stream = 0
    ) {
        if (d_temp_storage == nullptr) {
            temp_storage_bytes = 256;
            return cudaSuccess;
        }
        if (num_items <= 0) {
            return cudaSuccess;
        }
#ifdef __CUDACC__
        detail::device_scan_inclusive_sum_kernel<<<1, 256, 0, stream>>>(d_in, d_out, num_items);
        return cudaGetLastError();
#else
        (void)d_in;
        (void)d_out;
        (void)stream;
        return cudaErrorNotSupported;
#endif
    }
};

struct DeviceRadixSort {
    template <typename KeyT, typename ValT>
    static inline cudaError_t SortPairs(
        void *d_temp_storage,
        size_t &temp_storage_bytes,
        const KeyT *d_keys_in,
        KeyT *d_keys_out,
        const ValT *d_vals_in,
        ValT *d_vals_out,
        int64_t num_items,
        int begin_bit = 0,
        int end_bit = (int)(sizeof(KeyT) * 8),
        cudaStream_t stream = 0
    ) {
        (void)begin_bit;
        (void)end_bit;
        if (d_temp_storage == nullptr) {
            temp_storage_bytes = 256;
            return cudaSuccess;
        }
        if (num_items <= 0) {
            return cudaSuccess;
        }
#ifdef __CUDACC__
        detail::device_sort_pairs_kernel<<<1, 1, 0, stream>>>(
            d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_items, false
        );
        return cudaGetLastError();
#else
        (void)d_keys_in;
        (void)d_keys_out;
        (void)d_vals_in;
        (void)d_vals_out;
        (void)stream;
        return cudaErrorNotSupported;
#endif
    }

    template <typename KeyT, typename ValT>
    static inline cudaError_t SortPairsDescending(
        void *d_temp_storage,
        size_t &temp_storage_bytes,
        const KeyT *d_keys_in,
        KeyT *d_keys_out,
        const ValT *d_vals_in,
        ValT *d_vals_out,
        int64_t num_items,
        int begin_bit = 0,
        int end_bit = (int)(sizeof(KeyT) * 8),
        cudaStream_t stream = 0
    ) {
        (void)begin_bit;
        (void)end_bit;
        if (d_temp_storage == nullptr) {
            temp_storage_bytes = 256;
            return cudaSuccess;
        }
        if (num_items <= 0) {
            return cudaSuccess;
        }
#ifdef __CUDACC__
        detail::device_sort_pairs_kernel<<<1, 1, 0, stream>>>(
            d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_items, true
        );
        return cudaGetLastError();
#else
        (void)d_keys_in;
        (void)d_keys_out;
        (void)d_vals_in;
        (void)d_vals_out;
        (void)stream;
        return cudaErrorNotSupported;
#endif
    }
};

struct DeviceSegmentedRadixSort {
    template <typename KeyT, typename ValT, typename OffsetIt>
    static inline cudaError_t SortPairs(
        void *d_temp_storage,
        size_t &temp_storage_bytes,
        const KeyT *d_keys_in,
        KeyT *d_keys_out,
        const ValT *d_vals_in,
        ValT *d_vals_out,
        int64_t num_items,
        int64_t num_segments,
        OffsetIt d_begin_offsets,
        OffsetIt d_end_offsets,
        int begin_bit = 0,
        int end_bit = (int)(sizeof(KeyT) * 8),
        cudaStream_t stream = 0
    ) {
        (void)begin_bit;
        (void)end_bit;
        if (d_temp_storage == nullptr) {
            temp_storage_bytes = 256;
            return cudaSuccess;
        }
        if (num_items <= 0 || num_segments <= 0) {
            return cudaSuccess;
        }
#ifdef __CUDACC__
        const unsigned int blocks = (unsigned int)((num_segments + 63) / 64);
        detail::device_segmented_sort_pairs_kernel<<<blocks, 64, 0, stream>>>(
            d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_segments,
            d_begin_offsets, d_end_offsets, false
        );
        return cudaGetLastError();
#else
        (void)d_keys_in;
        (void)d_keys_out;
        (void)d_vals_in;
        (void)d_vals_out;
        (void)d_begin_offsets;
        (void)d_end_offsets;
        (void)stream;
        return cudaErrorNotSupported;
#endif
    }

    template <typename KeyT, typename ValT, typename OffsetIt>
    static inline cudaError_t SortPairsDescending(
        void *d_temp_storage,
        size_t &temp_storage_bytes,
        const KeyT *d_keys_in,
        KeyT *d_keys_out,
        const ValT *d_vals_in,
        ValT *d_vals_out,
        int64_t num_items,
        int64_t num_segments,
        OffsetIt d_begin_offsets,
        OffsetIt d_end_offsets,
        int begin_bit = 0,
        int end_bit = (int)(sizeof(KeyT) * 8),
        cudaStream_t stream = 0
    ) {
        (void)begin_bit;
        (void)end_bit;
        if (d_temp_storage == nullptr) {
            temp_storage_bytes = 256;
            return cudaSuccess;
        }
        if (num_items <= 0 || num_segments <= 0) {
            return cudaSuccess;
        }
#ifdef __CUDACC__
        const unsigned int blocks = (unsigned int)((num_segments + 63) / 64);
        detail::device_segmented_sort_pairs_kernel<<<blocks, 64, 0, stream>>>(
            d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_segments,
            d_begin_offsets, d_end_offsets, true
        );
        return cudaGetLastError();
#else
        (void)d_keys_in;
        (void)d_keys_out;
        (void)d_vals_in;
        (void)d_vals_out;
        (void)d_begin_offsets;
        (void)d_end_offsets;
        (void)stream;
        return cudaErrorNotSupported;
#endif
    }
};

struct DeviceSegmentedSort {
    template <typename KeyT, typename ValT, typename OffsetIt>
    static inline cudaError_t SortPairs(
        void *d_temp_storage,
        size_t &temp_storage_bytes,
        const KeyT *d_keys_in,
        KeyT *d_keys_out,
        const ValT *d_vals_in,
        ValT *d_vals_out,
        int64_t num_items,
        int64_t num_segments,
        OffsetIt d_begin_offsets,
        OffsetIt d_end_offsets,
        cudaStream_t stream = 0
    ) {
        return DeviceSegmentedRadixSort::SortPairs(
            d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, d_vals_in, d_vals_out,
            num_items, num_segments, d_begin_offsets, d_end_offsets,
            0, (int)(sizeof(KeyT) * 8), stream
        );
    }

    template <typename KeyT, typename ValT, typename OffsetIt>
    static inline cudaError_t SortPairsDescending(
        void *d_temp_storage,
        size_t &temp_storage_bytes,
        const KeyT *d_keys_in,
        KeyT *d_keys_out,
        const ValT *d_vals_in,
        ValT *d_vals_out,
        int64_t num_items,
        int64_t num_segments,
        OffsetIt d_begin_offsets,
        OffsetIt d_end_offsets,
        cudaStream_t stream = 0
    ) {
        return DeviceSegmentedRadixSort::SortPairsDescending(
            d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, d_vals_in, d_vals_out,
            num_items, num_segments, d_begin_offsets, d_end_offsets,
            0, (int)(sizeof(KeyT) * 8), stream
        );
    }
};

} /* namespace cub */

#endif /* __cplusplus */

#endif /* AMDA_STD_CUB_CUH */
