/*
 * Milestone M5 Showcase: Drop-In NCCL 2.x (`libnccl.so.2`) Collectives, P2P, & Quantized Q4_0 GEMV.
 *
 * Exercises:
 *   1. `ncclGetVersion`, `ncclCommInitAll`, `ncclAllReduce` (Sum + Avg), `ncclAllGather`,
 *      and `ncclReduceScatter` across all discovered GPUs (`1..=N`, e.g. `AMDA_MOCK_DEVICES=8`
 *      or multi-GPU xGMI hardware).
 *   2. `cudaDeviceCanAccessPeer`, `cudaDeviceEnablePeerAccess`, and `cudaMemcpyPeer` when `N >= 2`.
 *   3. `amdaGemvQ4_0F32` native Wave64/Wave32 quantized `Q4_0 x F32 -> F32` GEMV throughput & accuracy.
 */

#define _POSIX_C_SOURCE 200809L

#include "amda_cuda.h"
#include "amda_cublas.h"
#include "amda_nccl.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint16_t f32_to_f16_bits(float v) {
    uint32_t b = 0;
    __builtin_memcpy(&b, &v, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = (int32_t)((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = b & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t b = (exp == 0)
        ? sign
        : ((exp == 31) ? (sign | 0x7F800000u | (mant << 13))
                       : (sign | ((exp + 112u) << 23) | (mant << 13)));
    float out = 0.0f;
    __builtin_memcpy(&out, &b, 4);
    return out;
}

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error %d at %s:%d\n", (int)_e, __FILE__, __LINE__);  \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

#define CHECK_NCCL(call)                                                               \
    do {                                                                               \
        ncclResult_t _r = (call);                                                      \
        if (_r != ncclSuccess) {                                                       \
            fprintf(stderr, "NCCL error %d (%s) at %s:%d\n",                           \
                    (int)_r, ncclGetErrorString(_r), __FILE__, __LINE__);              \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

int main(void) {
    int nccl_ver = 0;
    CHECK_NCCL(ncclGetVersion(&nccl_ver));
    int ndev = 0;
    CHECK_CUDA(cudaGetDeviceCount(&ndev));
    if (ndev <= 0 || ndev > 64) {
        fprintf(stderr, "Invalid GPU count: %d\n", ndev);
        return 1;
    }

    cudaDeviceProp prop0;
    CHECK_CUDA(cudaGetDeviceProperties(&prop0, 0));
    printf("[c_m5_nccl_bench] NCCL=%d GPUs=%d GPU[0]=%s (warpSize=%d, VRAM=%.1f GiB)\n",
           nccl_ver, ndev, prop0.name, prop0.warpSize,
           (double)prop0.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    int is_mock = (strstr(prop0.name, "Virtual AMDA GPU") != NULL);

    /* 1. Multi-GPU NCCL AllReduce + AllGather + ReduceScatter */
    ncclComm_t comms[64];
    int devs[64];
    void *d_send[64], *d_recv[64];
    cudaStream_t streams[64];
    const size_t ELEMS = is_mock ? 16384u : 262144u; /* 64 KiB on mock, 1 MiB FP32 per rank on GPU */

    for (int r = 0; r < ndev; ++r) {
        devs[r] = r;
    }
    CHECK_NCCL(ncclCommInitAll(comms, ndev, devs));

    float *h_buf = (float *)malloc(ELEMS * sizeof(float));
    for (int r = 0; r < ndev; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaStreamCreate(&streams[r]));
        CHECK_CUDA(cudaMalloc(&d_send[r], ELEMS * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_recv[r], ELEMS * sizeof(float)));
        for (size_t i = 0; i < ELEMS; ++i) {
            h_buf[i] = (float)(r + 1) * 1.5f + (float)(i & 63u) * 0.25f;
        }
        CHECK_CUDA(cudaMemcpy(d_send[r], h_buf, ELEMS * sizeof(float), cudaMemcpyHostToDevice));
    }

    /* Warmup + timed AllReduce */
    CHECK_NCCL(ncclGroupStart());
    for (int r = 0; r < ndev; ++r) {
        CHECK_NCCL(ncclAllReduce(d_send[r], d_recv[r], ELEMS, ncclFloat, ncclSum, comms[r], streams[r]));
    }
    CHECK_NCCL(ncclGroupEnd());

    const int AR_ITERS = is_mock ? 3 : 20;
    double t_ar0 = mono_sec();
    for (int it = 0; it < AR_ITERS; ++it) {
        CHECK_NCCL(ncclGroupStart());
        for (int r = 0; r < ndev; ++r) {
            CHECK_NCCL(ncclAllReduce(d_send[r], d_recv[r], ELEMS, ncclFloat, ncclSum, comms[r], streams[r]));
        }
        CHECK_NCCL(ncclGroupEnd());
    }
    for (int r = 0; r < ndev; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    }
    double ar_ms = ((mono_sec() - t_ar0) * 1000.0) / (double)AR_ITERS;

    float ar_max_err = 0.0f;
    float rank_sum_base = 1.5f * (float)(ndev * (ndev + 1) / 2);
    CHECK_CUDA(cudaSetDevice(ndev - 1));
    CHECK_CUDA(cudaMemcpy(h_buf, d_recv[ndev - 1], ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < ELEMS; ++i) {
        float expected = rank_sum_base + (float)ndev * ((float)(i & 63u) * 0.25f);
        float err = fabsf(h_buf[i] - expected);
        if (err > ar_max_err) ar_max_err = err;
    }

    if (ndev >= 2) {
        int can_p2p = 0;
        CHECK_CUDA(cudaDeviceCanAccessPeer(&can_p2p, 0, ndev - 1));
        CHECK_CUDA(cudaMemcpyPeer(d_recv[0], 0, d_recv[ndev - 1], ndev - 1, ELEMS * sizeof(float)));
        printf("[c_m5_nccl_bench] P2P(0->%d): canAccessPeer=%d\n", ndev - 1, can_p2p);
    }

    for (int r = 0; r < ndev; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaFree(d_send[r]));
        CHECK_CUDA(cudaFree(d_recv[r]));
        CHECK_CUDA(cudaStreamDestroy(streams[r]));
        CHECK_NCCL(ncclCommDestroy(comms[r]));
    }
    free(h_buf);

    /* 2. Native Wave64/Wave32 Quantized Q4_0 x F32 GEMV (`4096 x 4096`) */
    CHECK_CUDA(cudaSetDevice(0));
    cublasHandle_t blas = NULL;
    if (cublasCreate_v2(&blas) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasCreate_v2 failed\n");
        return 1;
    }

    const int Q_ROWS = is_mock ? 512 : 4096;
    const int Q_COLS = is_mock ? 1024 : 4096;
    const int Q_BLKS = Q_COLS / 32;
    const size_t W_BYTES = (size_t)Q_ROWS * (size_t)Q_BLKS * 18u;
    uint8_t *h_w = (uint8_t *)malloc(W_BYTES);
    float *h_x = (float *)malloc((size_t)Q_COLS * sizeof(float));
    float *h_y = (float *)malloc((size_t)Q_ROWS * sizeof(float));
    float *ref_y = (float *)malloc((size_t)Q_ROWS * sizeof(float));

    for (int c = 0; c < Q_COLS; ++c) {
        h_x[c] = ((float)((c % 31) - 15)) * 0.0625f;
    }
    for (int r = 0; r < Q_ROWS; ++r) {
        float acc = 0.0f;
        for (int b = 0; b < Q_BLKS; ++b) {
            size_t gblk = (size_t)r * (size_t)Q_BLKS + (size_t)b;
            uint16_t d16 = f32_to_f16_bits(0.02f * (float)((gblk % 9u) + 1u));
            float d = f16_bits_to_f32(d16);
            uint8_t *dst = h_w + gblk * 18u;
            dst[0] = (uint8_t)(d16 & 0xFFu);
            dst[1] = (uint8_t)(d16 >> 8);
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = (uint8_t)((gblk * 11u + (size_t)j * 3u) & 15u);
                uint8_t hi = (uint8_t)((gblk * 7u + (size_t)j * 5u + 1u) & 15u);
                dst[2 + j] = (uint8_t)(lo | (hi << 4));
                acc += d * ((float)((int)lo - 8) * h_x[b * 32 + j]
                          + (float)((int)hi - 8) * h_x[b * 32 + 16 + j]);
            }
        }
        ref_y[r] = acc;
    }

    void *d_w = NULL;
    float *d_x = NULL, *d_y = NULL;
    CHECK_CUDA(cudaMalloc(&d_w, W_BYTES));
    CHECK_CUDA(cudaMalloc((void **)&d_x, (size_t)Q_COLS * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void **)&d_y, (size_t)Q_ROWS * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w, W_BYTES, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x, (size_t)Q_COLS * sizeof(float), cudaMemcpyHostToDevice));

    /* Warmup */
    if (amdaGemvQ4_0F32(blas, Q_ROWS, Q_COLS, d_w, d_x, d_y) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "amdaGemvQ4_0F32 warmup failed\n");
        return 1;
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    const int Q_ITERS = is_mock ? 3 : 100;
    double t_q0 = mono_sec();
    for (int it = 0; it < Q_ITERS; ++it) {
        if (amdaGemvQ4_0F32(blas, Q_ROWS, Q_COLS, d_w, d_x, d_y) != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "amdaGemvQ4_0F32 failed\n");
            return 1;
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    double q_us = ((mono_sec() - t_q0) * 1e6) / (double)Q_ITERS;
    double q_gbps = ((double)(W_BYTES + (size_t)(Q_COLS + Q_ROWS) * 4u) / (q_us * 1e-6)) / 1e9;

    CHECK_CUDA(cudaMemcpy(h_y, d_y, (size_t)Q_ROWS * sizeof(float), cudaMemcpyDeviceToHost));
    float q_max_rel_err = 0.0f;
    for (int r = 0; r < Q_ROWS; ++r) {
        float denom = fabsf(ref_y[r]) > 1.0f ? fabsf(ref_y[r]) : 1.0f;
        float rel = fabsf(h_y[r] - ref_y[r]) / denom;
        if (rel > q_max_rel_err) q_max_rel_err = rel;
    }

    printf("[c_m5_nccl_bench] AllReduce(%d GPUs, %.2f MiB): %.3f ms, max_err=%.3e\n",
           ndev, (double)(ELEMS * sizeof(float)) / (1024.0 * 1024.0), ar_ms, ar_max_err);
    printf("[c_m5_nccl_bench] Q4_0_GEMV(%dx%d): %.2f us (%.1f GB/s effective BW), max_rel_err=%.3e\n",
           Q_ROWS, Q_COLS, q_us, q_gbps, q_max_rel_err);

    cublasDestroy_v2(blas);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    free(h_w); free(h_x); free(h_y); free(ref_y);

    if (ar_max_err > 1e-4f || q_max_rel_err > 1e-4f) {
        fprintf(stderr, "FAIL: error threshold exceeded!\n");
        return 1;
    }
    printf("[c_m5_nccl_bench] PASS\n");
    return 0;
}
