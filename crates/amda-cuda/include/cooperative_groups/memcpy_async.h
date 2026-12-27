/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room CUDA Cooperative Groups `memcpy_async` (`cooperative_groups/memcpy_async.h`).
 */
#ifndef AMDA_STD_CG_MEMCPY_ASYNC_H
#define AMDA_STD_CG_MEMCPY_ASYNC_H

#include "../cooperative_groups.h"

#ifdef __cplusplus

namespace cooperative_groups {

template <typename Group>
__device__ __forceinline__ void memcpy_async(
    const Group &group,
    void *dst,
    const void *src,
    size_t bytes
) {
    unsigned int rank = group.thread_rank();
    unsigned int nthreads = group.size();
    if ((((uintptr_t)dst | (uintptr_t)src | bytes) & 3u) == 0u) {
        uint32_t *d32 = static_cast<uint32_t *>(dst);
        const uint32_t *s32 = static_cast<const uint32_t *>(src);
        size_t n32 = bytes >> 2;
        for (size_t i = rank; i < n32; i += nthreads) {
            d32[i] = s32[i];
        }
    } else {
        uint8_t *d8 = static_cast<uint8_t *>(dst);
        const uint8_t *s8 = static_cast<const uint8_t *>(src);
        for (size_t i = rank; i < bytes; i += nthreads) {
            d8[i] = s8[i];
        }
    }
}

template <typename Group, typename T>
__device__ __forceinline__ void memcpy_async(
    const Group &group,
    T *dst,
    size_t dst_count,
    const T *src,
    size_t src_count
) {
    size_t count = dst_count < src_count ? dst_count : src_count;
    memcpy_async(group, static_cast<void *>(dst), static_cast<const void *>(src), count * sizeof(T));
}

} /* namespace cooperative_groups */

#endif /* __cplusplus */

#endif /* AMDA_STD_CG_MEMCPY_ASYNC_H */
