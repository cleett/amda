/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room `nvcuda::wmma` warp matrix multiply-accumulate C++17 definitions (`mma.h`)
 * compatible with upstream Clang device (AMDGPU Wave32/Wave64 & NVPTX) and host passes.
 */
#ifndef AMDA_STD_MMA_H
#define AMDA_STD_MMA_H

#include "cuda_fp16.h"
#include "cuda_bf16.h"

#ifdef __cplusplus

namespace nvcuda {
namespace wmma {

struct row_major {};
struct col_major {};

struct matrix_a {};
struct matrix_b {};
struct accumulator {};

enum layout_t {
    mem_row_major = 0,
    mem_col_major = 1
};

namespace detail {

template <typename Use, int M, int N, int K>
struct frag_dims;

template <int M, int N, int K>
struct frag_dims<matrix_a, M, N, K> {
    static constexpr int rows = M;
    static constexpr int cols = K;
};

template <int M, int N, int K>
struct frag_dims<matrix_b, M, N, K> {
    static constexpr int rows = K;
    static constexpr int cols = N;
};

template <int M, int N, int K>
struct frag_dims<accumulator, M, N, K> {
    static constexpr int rows = M;
    static constexpr int cols = N;
};

template <typename T>
__host__ __device__ __forceinline__ float to_f32(T v) {
    return (float)v;
}

template <typename T>
__host__ __device__ __forceinline__ T from_f32(float v) {
    return (T)v;
}

__device__ __forceinline__ int subwarp_lane() {
#if AMDA_ON_DEVICE
    return (int)(threadIdx.x & 31u);
#else
    return 0;
#endif
}

} /* namespace detail */

template <typename Use, int m, int n, int k, typename T, typename Layout = void>
class fragment {
public:
    static constexpr int tile_rows = detail::frag_dims<Use, m, n, k>::rows;
    static constexpr int tile_cols = detail::frag_dims<Use, m, n, k>::cols;
    static constexpr int total_elements = tile_rows * tile_cols;
    static constexpr int num_elements = (total_elements + 31) / 32;
    static constexpr int num_storage_elements = num_elements;

    using element_type = T;
    T x[num_elements];
};

template <typename Use, int m, int n, int k, typename T, typename Layout, typename V>
__device__ __forceinline__ void fill_fragment(fragment<Use, m, n, k, T, Layout> &f, V v) {
    T val = (T)v;
    for (int i = 0; i < fragment<Use, m, n, k, T, Layout>::num_elements; ++i) {
        f.x[i] = val;
    }
}

template <int m, int n, int k, typename T>
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_a, m, n, k, T, row_major> &f,
    const T *p,
    unsigned ldm
) {
    int lane = detail::subwarp_lane();
    for (int i = 0; i < fragment<matrix_a, m, n, k, T, row_major>::num_elements; ++i) {
        int idx = i * 32 + lane;
        if (idx < m * k) {
            int r = idx / k;
            int c = idx % k;
            f.x[i] = p[(unsigned)r * ldm + (unsigned)c];
        }
    }
}

template <int m, int n, int k, typename T>
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_a, m, n, k, T, col_major> &f,
    const T *p,
    unsigned ldm
) {
    int lane = detail::subwarp_lane();
    for (int i = 0; i < fragment<matrix_a, m, n, k, T, col_major>::num_elements; ++i) {
        int idx = i * 32 + lane;
        if (idx < m * k) {
            int r = idx / k;
            int c = idx % k;
            f.x[i] = p[(unsigned)c * ldm + (unsigned)r];
        }
    }
}

template <int m, int n, int k, typename T>
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_b, m, n, k, T, row_major> &f,
    const T *p,
    unsigned ldm
) {
    int lane = detail::subwarp_lane();
    for (int i = 0; i < fragment<matrix_b, m, n, k, T, row_major>::num_elements; ++i) {
        int idx = i * 32 + lane;
        if (idx < k * n) {
            int r = idx / n;
            int c = idx % n;
            f.x[i] = p[(unsigned)r * ldm + (unsigned)c];
        }
    }
}

template <int m, int n, int k, typename T>
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_b, m, n, k, T, col_major> &f,
    const T *p,
    unsigned ldm
) {
    int lane = detail::subwarp_lane();
    for (int i = 0; i < fragment<matrix_b, m, n, k, T, col_major>::num_elements; ++i) {
        int idx = i * 32 + lane;
        if (idx < k * n) {
            int r = idx / n;
            int c = idx % n;
            f.x[i] = p[(unsigned)c * ldm + (unsigned)r];
        }
    }
}

template <int m, int n, int k, typename T>
__device__ __forceinline__ void load_matrix_sync(
    fragment<accumulator, m, n, k, T, void> &f,
    const T *p,
    unsigned ldm,
    layout_t layout
) {
    int lane = detail::subwarp_lane();
    for (int i = 0; i < fragment<accumulator, m, n, k, T, void>::num_elements; ++i) {
        int idx = i * 32 + lane;
        if (idx < m * n) {
            int r = idx / n;
            int c = idx % n;
            f.x[i] = (layout == mem_row_major)
                ? p[(unsigned)r * ldm + (unsigned)c]
                : p[(unsigned)c * ldm + (unsigned)r];
        }
    }
}

template <int m, int n, int k, typename T>
__device__ __forceinline__ void store_matrix_sync(
    T *p,
    const fragment<accumulator, m, n, k, T, void> &f,
    unsigned ldm,
    layout_t layout
) {
    int lane = detail::subwarp_lane();
    for (int i = 0; i < fragment<accumulator, m, n, k, T, void>::num_elements; ++i) {
        int idx = i * 32 + lane;
        if (idx < m * n) {
            int r = idx / n;
            int c = idx % n;
            if (layout == mem_row_major) {
                p[(unsigned)r * ldm + (unsigned)c] = f.x[i];
            } else {
                p[(unsigned)c * ldm + (unsigned)r] = f.x[i];
            }
        }
    }
}

template <int m, int n, int k, typename TA, typename TB, typename TC, typename TD, typename LayoutA, typename LayoutB>
__device__ __forceinline__ void mma_sync(
    fragment<accumulator, m, n, k, TD, void> &d,
    const fragment<matrix_a, m, n, k, TA, LayoutA> &a,
    const fragment<matrix_b, m, n, k, TB, LayoutB> &b,
    const fragment<accumulator, m, n, k, TC, void> &c,
    bool satf = false
) {
    (void)satf;
#if AMDA_ON_DEVICE
    constexpr int NA = fragment<matrix_a, m, n, k, TA, LayoutA>::num_elements;
    constexpr int NB = fragment<matrix_b, m, n, k, TB, LayoutB>::num_elements;
    constexpr int ND = fragment<accumulator, m, n, k, TD, void>::num_elements;
    int lane = detail::subwarp_lane();
    float acc[ND];
    for (int i = 0; i < ND; ++i) {
        acc[i] = detail::to_f32(c.x[i]);
    }
    #pragma nounroll
    for (int p = 0; p < k; ++p) {
        float my_a[ND];
        float my_b[ND];
        for (int i = 0; i < ND; ++i) {
            my_a[i] = 0.0f;
            my_b[i] = 0.0f;
        }
        #pragma nounroll
        for (int sa = 0; sa < NA; ++sa) {
            float offered_a = detail::to_f32(a.x[sa]);
            #pragma nounroll
            for (int i = 0; i < ND; ++i) {
                int d_idx = i * 32 + lane;
                int d_row = (d_idx < m * n) ? (d_idx / n) : 0;
                int a_flat = d_row * k + p;
                float got = __shfl_sync(0xffffffffull, offered_a, a_flat & 31, 32);
                if ((a_flat >> 5) == sa && d_idx < m * n) {
                    my_a[i] = got;
                }
            }
        }
        #pragma nounroll
        for (int sb = 0; sb < NB; ++sb) {
            float offered_b = detail::to_f32(b.x[sb]);
            #pragma nounroll
            for (int i = 0; i < ND; ++i) {
                int d_idx = i * 32 + lane;
                int d_col = (d_idx < m * n) ? (d_idx % n) : 0;
                int b_flat = p * n + d_col;
                float got = __shfl_sync(0xffffffffull, offered_b, b_flat & 31, 32);
                if ((b_flat >> 5) == sb && d_idx < m * n) {
                    my_b[i] = got;
                }
            }
        }
        for (int i = 0; i < ND; ++i) {
            acc[i] = __builtin_fmaf(my_a[i], my_b[i], acc[i]);
        }
    }
    for (int i = 0; i < ND; ++i) {
        d.x[i] = detail::from_f32<TD>(acc[i]);
    }
#else
    (void)a;
    (void)b;
    for (int i = 0; i < fragment<accumulator, m, n, k, TD, void>::num_elements; ++i) {
        d.x[i] = (TD)c.x[i];
    }
#endif
}

} /* namespace wmma */
} /* namespace nvcuda */

#endif /* __cplusplus */

#endif /* AMDA_STD_MMA_H */
