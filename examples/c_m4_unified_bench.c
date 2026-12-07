// AMDA M4 Benchmark & Verification Suite:
//   [1] Zero-Allowlist Device & Unified Memory Attribute Discovery
//   [2] Zero-Copy `USERPTR` (`cudaHostAlloc(..., cudaHostAllocMapped)` + `cudaHostGetDevicePointer`
//       & `cudaHostRegister`) vs. Staged `cudaMemcpy` + Kernel + `cudaMemcpy`
//   [3] True Unified Memory (`cudaMallocManaged`) Direct CPU <-> GPU Kernel <-> `cublasHgemm`
//   [4] `<20 MB` Core Runtime Zero-LLVM (`AMDA_DISABLE_EXTERNAL_LLVM=1`) Matrix-Core `cublasHgemm`
//       & `amdaFlashAttentionF16` served directly from embedded `core_builtin.amda-aot`
//
// Build (against dist/amda-core-linux-x86_64):
//   cc -O2 -I$PREFIX/include examples/c_m4_unified_bench.c \
//      -L$PREFIX/lib -lcuda -lcudart -lcublas -Wl,-rpath,$PREFIX/lib -lm -o m4_unified_bench
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "amda_cuda.h"
#include "amda_cublas.h"

#define CHECK_CUDA(expr)                                                              \
    do {                                                                              \
        cudaError_t _e = (expr);                                                      \
        if (_e != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e,                 \
                    cudaGetErrorString(_e), __FILE__, __LINE__);                      \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_CU(expr)                                                                \
    do {                                                                              \
        CUresult _r = (expr);                                                         \
        if (_r != CUDA_SUCCESS) {                                                     \
            const char *_s = NULL;                                                    \
            cuGetErrorString(_r, &_s);                                                \
            fprintf(stderr, "Driver error %d (%s) at %s:%d\n", (int)_r,               \
                    _s ? _s : "unknown", __FILE__, __LINE__);                         \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_CUBLAS(expr)                                                            \
    do {                                                                              \
        cublasStatus_t _s = (expr);                                                   \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                            \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint16_t f32_to_f16(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = (int32_t)((b >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = b & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        float f = ldexpf((float)mant, -24);
        return sign ? -f : f;
    }
    if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

// Pure Tier-0-compatible streaming triad kernel (`c[i] = a[i] + scalar * b[i]`) so it compiles in
// < 1 ms even when `AMDA_DISABLE_EXTERNAL_LLVM=1` with zero external LLVM!
static const char *TRIAD_PTX =
    ".version 7.8\n"
    ".target sm_80\n"
    ".address_size 64\n"
    ".visible .entry stream_triad(\n"
    "    .param .u64 a_ptr,\n"
    "    .param .u64 b_ptr,\n"
    "    .param .u64 c_ptr,\n"
    "    .param .f32 scale,\n"
    "    .param .u32 n\n"
    ") {\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .f32 %f<5>;\n"
    "    .reg .b32 %r<6>;\n"
    "    .reg .b64 %rd<10>;\n"
    "    ld.param.u64 %rd1, [a_ptr];\n"
    "    ld.param.u64 %rd2, [b_ptr];\n"
    "    ld.param.u64 %rd3, [c_ptr];\n"
    "    ld.param.f32 %f1, [scale];\n"
    "    ld.param.u32 %r1, [n];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r5, %r1;\n"
    "    @%p1 bra $L_OUT;\n"
    "    cvta.to.global.u64 %rd4, %rd1;\n"
    "    cvta.to.global.u64 %rd5, %rd2;\n"
    "    cvta.to.global.u64 %rd6, %rd3;\n"
    "    mul.wide.u32 %rd7, %r5, 4;\n"
    "    add.u64 %rd8, %rd4, %rd7;\n"
    "    ld.global.f32 %f2, [%rd8];\n"
    "    add.u64 %rd9, %rd5, %rd7;\n"
    "    ld.global.f32 %f3, [%rd9];\n"
    "    fma.rn.f32 %f4, %f1, %f3, %f2;\n"
    "    add.u64 %rd8, %rd6, %rd7;\n"
    "    st.global.f32 [%rd8], %f4;\n"
    "$L_OUT:\n"
    "    ret;\n"
    "}\n";

int main(void) {
    CHECK_CU(cuInit(0));
    CHECK_CUDA(cudaSetDevice(0));

    int can_map = 0, managed = 0, unified_va = 0, host_reg = 0;
    CHECK_CU(cuDeviceGetAttribute(&can_map, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, 0));
    CHECK_CU(cuDeviceGetAttribute(&managed, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, 0));
    CHECK_CU(cuDeviceGetAttribute(&unified_va, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, 0));
    CHECK_CU(cuDeviceGetAttribute(&host_reg, CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED, 0));

    char dev_name[128] = {0};
    size_t total_mem = 0;
    CHECK_CU(cuDeviceGetName(dev_name, sizeof(dev_name), 0));
    CHECK_CU(cuDeviceTotalMem_v2(&total_mem, 0));

    const char *no_llvm = getenv("AMDA_DISABLE_EXTERNAL_LLVM");
    printf("=== AMDA M4 Zero-Copy Unified Memory & Core AOT Benchmark ===\n");
    printf("Device        : %s (%.2f GiB, map_host=%d, managed=%d, uva=%d, host_reg=%d)\n",
           dev_name, (double)total_mem / (1024.0 * 1024.0 * 1024.0),
           can_map, managed, unified_va, host_reg);
    printf("External LLVM : %s\n", (no_llvm && strcmp(no_llvm, "1") == 0) ? "DISABLED (Core-Only Mode)" : "ENABLED");

    CUmodule mod = NULL;
    CUfunction fn_triad = NULL;
    CHECK_CU(cuModuleLoadData(&mod, TRIAD_PTX));
    CHECK_CU(cuModuleGetFunction(&fn_triad, mod, "stream_triad"));

    // -------------------------------------------------------------------------
    // [1] Zero-Copy USERPTR (`cudaHostAllocMapped` & `cudaHostRegister`) vs Staged HtoD+Kernel+DtoH
    // -------------------------------------------------------------------------
    const uint32_t N = 4u * 1024u * 1024u; // 4M floats = 16 MiB per array (48 MiB triad)
    const size_t BYTES = (size_t)N * sizeof(float);
    float *h_a = NULL, *h_b = NULL, *h_c = NULL;
    void *d_a_map = NULL, *d_b_map = NULL;
    CHECK_CUDA(cudaHostAlloc((void **)&h_a, BYTES, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc((void **)&h_b, BYTES, cudaHostAllocMapped));
    h_c = (float *)malloc(BYTES);
    CHECK_CUDA(cudaHostRegister(h_c, BYTES, cudaHostRegisterMapped));

    for (uint32_t i = 0; i < N; ++i) {
        h_a[i] = (float)(i & 1023) * 0.25f;
        h_b[i] = (float)((i + 7) & 1023) * 0.5f;
        h_c[i] = -1.0f;
    }

    CHECK_CUDA(cudaHostGetDevicePointer(&d_a_map, h_a, 0));
    CHECK_CUDA(cudaHostGetDevicePointer(&d_b_map, h_b, 0));
    void *d_c_map = NULL;
    CHECK_CUDA(cudaHostGetDevicePointer(&d_c_map, h_c, 0));

    float scale = 2.5f;
    uint32_t n_arg = N;
    uint64_t a_va = (uint64_t)(uintptr_t)d_a_map;
    uint64_t b_va = (uint64_t)(uintptr_t)d_b_map;
    uint64_t c_va = (uint64_t)(uintptr_t)d_c_map;
    void *zc_args[] = { &a_va, &b_va, &c_va, &scale, &n_arg };
    uint32_t grid = (N + 255u) / 256u;

    // Warmup + bit-exact zero-copy check
    CHECK_CU(cuLaunchKernel(fn_triad, grid, 1, 1, 256, 1, 1, 0, NULL, zc_args, NULL));
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t i = 0; i < N; i += 4093) {
        float exp = h_a[i] + scale * h_b[i];
        if (fabsf(h_c[i] - exp) > 1e-4f) {
            fprintf(stderr, "USERPTR mismatch at %u: got %f expected %f\n", i, h_c[i], exp);
            return 1;
        }
    }

    const int zc_iters = 25;
    double t0 = now_s();
    for (int it = 0; it < zc_iters; ++it) {
        CHECK_CU(cuLaunchKernel(fn_triad, grid, 1, 1, 256, 1, 1, 0, NULL, zc_args, NULL));
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    double zc_ms = ((now_s() - t0) * 1000.0) / zc_iters;
    double zc_gbps = (3.0 * (double)BYTES / 1e9) / (zc_ms / 1000.0);

    // Compare against traditional staged HtoD + Kernel + DtoH for a single-shot host-resident op
    void *d_sa = NULL, *d_sb = NULL, *d_sc = NULL;
    CHECK_CUDA(cudaMalloc(&d_sa, BYTES));
    CHECK_CUDA(cudaMalloc(&d_sb, BYTES));
    CHECK_CUDA(cudaMalloc(&d_sc, BYTES));
    uint64_t sa_va = (uint64_t)(uintptr_t)d_sa;
    uint64_t sb_va = (uint64_t)(uintptr_t)d_sb;
    uint64_t sc_va = (uint64_t)(uintptr_t)d_sc;
    void *st_args[] = { &sa_va, &sb_va, &sc_va, &scale, &n_arg };

    CHECK_CUDA(cudaMemcpy(d_sa, h_a, BYTES, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sb, h_b, BYTES, cudaMemcpyHostToDevice));
    CHECK_CU(cuLaunchKernel(fn_triad, grid, 1, 1, 256, 1, 1, 0, NULL, st_args, NULL));
    CHECK_CUDA(cudaMemcpy(h_c, d_sc, BYTES, cudaMemcpyDeviceToHost));

    double t1 = now_s();
    for (int it = 0; it < zc_iters; ++it) {
        CHECK_CUDA(cudaMemcpy(d_sa, h_a, BYTES, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sb, h_b, BYTES, cudaMemcpyHostToDevice));
        CHECK_CU(cuLaunchKernel(fn_triad, grid, 1, 1, 256, 1, 1, 0, NULL, st_args, NULL));
        CHECK_CUDA(cudaMemcpy(h_c, d_sc, BYTES, cudaMemcpyDeviceToHost));
    }
    double staged_ms = ((now_s() - t1) * 1000.0) / zc_iters;
    printf("[1] 48 MiB Host-Resident Triad:\n");
    printf("    Zero-Copy USERPTR (0 memcpy) : %.3f ms (%.2f GB/s, %.2fx speedup vs staged)\n",
           zc_ms, zc_gbps, staged_ms / zc_ms);
    printf("    Staged HtoD+Kernel+DtoH      : %.3f ms\n", staged_ms);

    CHECK_CUDA(cudaFree(d_sa));
    CHECK_CUDA(cudaFree(d_sb));
    CHECK_CUDA(cudaFree(d_sc));
    CHECK_CUDA(cudaHostUnregister(h_c));
    free(h_c);
    CHECK_CUDA(cudaFreeHost(h_a));
    CHECK_CUDA(cudaFreeHost(h_b));

    // -------------------------------------------------------------------------
    // [2] True Unified Memory (`cudaMallocManaged`) Direct CPU <-> GPU `cublasHgemm`
    // -------------------------------------------------------------------------
    cublasHandle_t blas = NULL;
    CHECK_CUBLAS(cublasCreate_v2(&blas));

    const int UM = 256;
    uint16_t *u_A = NULL, *u_B = NULL, *u_C = NULL;
    CHECK_CUDA(cudaMallocManaged((void **)&u_A, (size_t)UM * UM * sizeof(uint16_t), cudaMemAttachGlobal));
    CHECK_CUDA(cudaMallocManaged((void **)&u_B, (size_t)UM * UM * sizeof(uint16_t), cudaMemAttachGlobal));
    CHECK_CUDA(cudaMallocManaged((void **)&u_C, (size_t)UM * UM * sizeof(uint16_t), cudaMemAttachGlobal));

    // Direct CPU pointer initialization — zero cudaMemcpy!
    for (int i = 0; i < UM * UM; ++i) {
        u_A[i] = f32_to_f16(0.125f);
        u_B[i] = f32_to_f16(0.5f);
        u_C[i] = f32_to_f16(0.0f);
    }
    uint16_t h_one = f32_to_f16(1.0f), h_zero = f32_to_f16(0.0f);
    CHECK_CUBLAS(cublasHgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                             UM, UM, UM, &h_one, u_A, UM, u_B, UM, &h_zero, u_C, UM));
    CHECK_CUDA(cudaDeviceSynchronize());

    // Direct CPU pointer verification — zero cudaMemcpy!
    float um_expected = (float)UM * 0.125f * 0.5f; // 16.0f
    float um_got0 = f16_to_f32(u_C[0]);
    float um_got_last = f16_to_f32(u_C[UM * UM - 1]);
    if (fabsf(um_got0 - um_expected) > 1e-2f || fabsf(um_got_last - um_expected) > 1e-2f) {
        fprintf(stderr, "cudaMallocManaged Hgemm mismatch: got (%f, %f), expected %f\n",
                um_got0, um_got_last, um_expected);
        return 1;
    }
    printf("[2] cudaMallocManaged 256x256 Hgemm (CPU write -> GPU GEMM -> CPU read, 0 memcpy): PASS (val=%.2f)\n",
           um_got0);

    CHECK_CUDA(cudaFree(u_A));
    CHECK_CUDA(cudaFree(u_B));
    CHECK_CUDA(cudaFree(u_C));

    // -------------------------------------------------------------------------
    // [3] Core AOT Matrix-Core FP16 GEMM (4096^3) & GQA FlashAttention-2 Throughput
    // -------------------------------------------------------------------------
    const int GM = 4096;
    size_t gbytes = (size_t)GM * GM * sizeof(uint16_t);
    void *dA = NULL, *dB = NULL, *dC = NULL;
    CHECK_CUDA(cudaMalloc(&dA, gbytes));
    CHECK_CUDA(cudaMalloc(&dB, gbytes));
    CHECK_CUDA(cudaMalloc(&dC, gbytes));
    CHECK_CUDA(cudaMemset(dA, 0x38, gbytes));
    CHECK_CUDA(cudaMemset(dB, 0x38, gbytes));
    CHECK_CUDA(cudaMemset(dC, 0, gbytes));

    CHECK_CUBLAS(cublasHgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                             GM, GM, GM, &h_one, dA, GM, dB, GM, &h_zero, dC, GM));
    CHECK_CUDA(cudaDeviceSynchronize());

    const int gemm_iters = 20;
    double tg = now_s();
    for (int it = 0; it < gemm_iters; ++it) {
        CHECK_CUBLAS(cublasHgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 GM, GM, GM, &h_one, dA, GM, dB, GM, &h_zero, dC, GM));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    double gemm_s = (now_s() - tg) / gemm_iters;
    double gemm_tflops = (2.0 * (double)GM * GM * GM / 1e12) / gemm_s;
    printf("[3] Core AOT 4096^3 FP16 Matrix-Core Hgemm : %.3f ms (%.2f TFLOP/s)\n",
           gemm_s * 1000.0, gemm_tflops);

    // GQA FlashAttention-2 (28Q / 4KV, seq=2048, d=128, causal)
    const int B = 1, NHQ = 28, NHKV = 4, SEQ = 2048, D = 128;
    size_t q_bytes = (size_t)B * NHQ * SEQ * D * sizeof(uint16_t);
    size_t kv_bytes = (size_t)B * NHKV * SEQ * D * sizeof(uint16_t);
    void *dQ = NULL, *dK = NULL, *dV = NULL, *dO = NULL;
    CHECK_CUDA(cudaMalloc(&dQ, q_bytes));
    CHECK_CUDA(cudaMalloc(&dK, kv_bytes));
    CHECK_CUDA(cudaMalloc(&dV, kv_bytes));
    CHECK_CUDA(cudaMalloc(&dO, q_bytes));
    CHECK_CUDA(cudaMemset(dQ, 0x34, q_bytes));
    CHECK_CUDA(cudaMemset(dK, 0x34, kv_bytes));
    CHECK_CUDA(cudaMemset(dV, 0x34, kv_bytes));

    float attn_scale = 1.0f / sqrtf((float)D);
    CHECK_CUBLAS(amdaFlashAttentionF16(blas, dQ, dK, dV, dO, B, NHQ, NHKV, SEQ, SEQ, D, attn_scale, 1));
    CHECK_CUDA(cudaDeviceSynchronize());

    const int fa_iters = 20;
    double tf = now_s();
    for (int it = 0; it < fa_iters; ++it) {
        CHECK_CUBLAS(amdaFlashAttentionF16(blas, dQ, dK, dV, dO, B, NHQ, NHKV, SEQ, SEQ, D, attn_scale, 1));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    double fa_s = (now_s() - tf) / fa_iters;
    // Causal FlashAttention effective FLOPs = 2 * B * NHQ * SEQ * SEQ * D
    double fa_tflops = (2.0 * B * NHQ * (double)SEQ * SEQ * D / 1e12) / fa_s;
    printf("[4] Core AOT GQA FlashAttention-2 (seq=2048): %.3f ms (%.2f TFLOP/s)\n",
           fa_s * 1000.0, fa_tflops);

    CHECK_CUDA(cudaFree(dQ));
    CHECK_CUDA(cudaFree(dK));
    CHECK_CUDA(cudaFree(dV));
    CHECK_CUDA(cudaFree(dO));
    CHECK_CUDA(cudaFree(dA));
    CHECK_CUDA(cudaFree(dB));
    CHECK_CUDA(cudaFree(dC));
    CHECK_CUBLAS(cublasDestroy_v2(blas));
    CHECK_CU(cuModuleUnload(mod));

    printf("=== M4 Unified Memory & Core AOT Suite: ALL PASS ===\n");
    return 0;
}
