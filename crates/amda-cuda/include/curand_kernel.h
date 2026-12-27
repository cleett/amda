/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room device RNG (`curand_kernel.h`) providing XORWOW and Philox4x32-10
 * pseudorandom generators (`curand_init`, `curand`, `curand_uniform`, `curand_normal`).
 */
#ifndef AMDA_STD_CURAND_KERNEL_H
#define AMDA_STD_CURAND_KERNEL_H

#include "amda_cuda_device.h"

#ifdef __cplusplus

struct curandStateXORWOW {
    unsigned int d;
    unsigned int v[5];
    int boxmuller_flag;
    float boxmuller_extra;
};
typedef curandStateXORWOW curandStateXORWOW_t;
typedef curandStateXORWOW curandState_t;
typedef curandStateXORWOW curandState;

struct curandStatePhilox4_32_10 {
    uint4 ctr;
    uint4 output;
    uint2 key;
    unsigned int STATE;
    int boxmuller_flag;
    float boxmuller_extra;
};
typedef curandStatePhilox4_32_10 curandStatePhilox4_32_10_t;

__host__ __device__ __forceinline__ unsigned int __amda_curand_step(curandStateXORWOW_t *state) {
    unsigned int t = state->v[0] ^ (state->v[0] >> 2u);
    state->v[0] = state->v[1];
    state->v[1] = state->v[2];
    state->v[2] = state->v[3];
    state->v[3] = state->v[4];
    state->v[4] = (state->v[4] ^ (state->v[4] << 4u)) ^ (t ^ (t << 1u));
    state->d += 362437u;
    return state->d + state->v[4];
}

__host__ __device__ __forceinline__ uint4 __amda_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr unsigned int M0 = 0xD2511F53u;
    constexpr unsigned int M1 = 0xCD9E8D57u;
    constexpr unsigned int W0 = 0x9E3779B9u;
    constexpr unsigned int W1 = 0xBB67AE85u;
    for (int round = 0; round < 10; ++round) {
        unsigned long long p0 = (unsigned long long)M0 * (unsigned long long)ctr.x;
        unsigned long long p1 = (unsigned long long)M1 * (unsigned long long)ctr.z;
        unsigned int hi0 = (unsigned int)(p0 >> 32);
        unsigned int lo0 = (unsigned int)p0;
        unsigned int hi1 = (unsigned int)(p1 >> 32);
        unsigned int lo1 = (unsigned int)p1;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

__host__ __device__ __forceinline__ void __amda_philox_advance(curandStatePhilox4_32_10_t *s) {
    if (++s->ctr.x == 0u) {
        if (++s->ctr.y == 0u) {
            if (++s->ctr.z == 0u) {
                ++s->ctr.w;
            }
        }
    }
}

__host__ __device__ __forceinline__ void curand_init(
    unsigned long long seed,
    unsigned long long subsequence,
    unsigned long long offset,
    curandStateXORWOW_t *state
) {
    unsigned int s0 = (unsigned int)seed ^ 0xA5A5A5A5u;
    unsigned int s1 = (unsigned int)(seed >> 32) ^ 0x5A5A5A5Au;
    unsigned int sub0 = (unsigned int)subsequence;
    unsigned int sub1 = (unsigned int)(subsequence >> 32);
    state->d = 6615241u + sub0;
    state->v[0] = 123456789u ^ s0;
    state->v[1] = 362436069u ^ s1;
    state->v[2] = 521288629u + sub0;
    state->v[3] = 88675123u + sub1;
    state->v[4] = (5783321u ^ s0) | 1u;
    state->boxmuller_flag = 0;
    state->boxmuller_extra = 0.0f;
    for (unsigned int i = 0; i < (unsigned int)(offset & 15ull) + 4u; ++i) {
        (void)__amda_curand_step(state);
    }
}

__host__ __device__ __forceinline__ void curand_init(
    unsigned long long seed,
    unsigned long long subsequence,
    unsigned long long offset,
    curandStatePhilox4_32_10_t *state
) {
    state->key = make_uint2((unsigned int)seed, (unsigned int)(seed >> 32));
    unsigned long long quad_off = offset >> 2;
    state->ctr = make_uint4(
        (unsigned int)quad_off,
        (unsigned int)(quad_off >> 32),
        (unsigned int)subsequence,
        (unsigned int)(subsequence >> 32)
    );
    state->output = __amda_philox4x32_10(state->ctr, state->key);
    state->STATE = (unsigned int)(offset & 3ull);
    state->boxmuller_flag = 0;
    state->boxmuller_extra = 0.0f;
}

__host__ __device__ __forceinline__ unsigned int curand(curandStateXORWOW_t *state) {
    return __amda_curand_step(state);
}

__host__ __device__ __forceinline__ uint4 curand4(curandStatePhilox4_32_10_t *state) {
    uint4 out = __amda_philox4x32_10(state->ctr, state->key);
    __amda_philox_advance(state);
    state->output = __amda_philox4x32_10(state->ctr, state->key);
    state->STATE = 0u;
    return out;
}

__host__ __device__ __forceinline__ unsigned int curand(curandStatePhilox4_32_10_t *state) {
    unsigned int r = 0u;
    switch (state->STATE) {
        case 0u: r = state->output.x; state->STATE = 1u; break;
        case 1u: r = state->output.y; state->STATE = 2u; break;
        case 2u: r = state->output.z; state->STATE = 3u; break;
        default:
            r = state->output.w;
            __amda_philox_advance(state);
            state->output = __amda_philox4x32_10(state->ctr, state->key);
            state->STATE = 0u;
            break;
    }
    return r;
}

__host__ __device__ __forceinline__ float __amda_u32_to_uniform(unsigned int x) {
    return ((float)(x >> 8) + 1.0f) * (1.0f / 16777216.0f);
}

__host__ __device__ __forceinline__ float curand_uniform(curandStateXORWOW_t *state) {
    return __amda_u32_to_uniform(curand(state));
}

__host__ __device__ __forceinline__ float curand_uniform(curandStatePhilox4_32_10_t *state) {
    return __amda_u32_to_uniform(curand(state));
}

__host__ __device__ __forceinline__ float4 curand_uniform4(curandStatePhilox4_32_10_t *state) {
    uint4 v = curand4(state);
    return make_float4(
        __amda_u32_to_uniform(v.x),
        __amda_u32_to_uniform(v.y),
        __amda_u32_to_uniform(v.z),
        __amda_u32_to_uniform(v.w)
    );
}

__host__ __device__ __forceinline__ float curand_normal(curandStateXORWOW_t *state) {
    if (state->boxmuller_flag) {
        state->boxmuller_flag = 0;
        return state->boxmuller_extra;
    }
    float u1 = curand_uniform(state);
    float u2 = curand_uniform(state);
#if AMDA_ON_DEVICE
    float r = sqrtf(-2.0f * __logf(u1));
    float theta = 6.283185307179586f * u2;
    state->boxmuller_extra = r * __sinf(theta);
    state->boxmuller_flag = 1;
    return r * __cosf(theta);
#else
    float r = __builtin_sqrtf(-2.0f * __builtin_logf(u1));
    float theta = 6.283185307179586f * u2;
    state->boxmuller_extra = r * __builtin_sinf(theta);
    state->boxmuller_flag = 1;
    return r * __builtin_cosf(theta);
#endif
}

__host__ __device__ __forceinline__ float curand_normal(curandStatePhilox4_32_10_t *state) {
    if (state->boxmuller_flag) {
        state->boxmuller_flag = 0;
        return state->boxmuller_extra;
    }
    float u1 = curand_uniform(state);
    float u2 = curand_uniform(state);
#if AMDA_ON_DEVICE
    float r = sqrtf(-2.0f * __logf(u1));
    float theta = 6.283185307179586f * u2;
    state->boxmuller_extra = r * __sinf(theta);
    state->boxmuller_flag = 1;
    return r * __cosf(theta);
#else
    float r = __builtin_sqrtf(-2.0f * __builtin_logf(u1));
    float theta = 6.283185307179586f * u2;
    state->boxmuller_extra = r * __builtin_sinf(theta);
    state->boxmuller_flag = 1;
    return r * __builtin_cosf(theta);
#endif
}

#endif /* __cplusplus */

#endif /* AMDA_STD_CURAND_KERNEL_H */
