// AMDA M3a microbenchmark: cuBLAS GEMM / GEMV throughput, eager launch latency, and
// device-to-device copy bandwidth through the drop-in CUDA + cuBLAS shims.
//
// Build (Linux):
//   cc -O2 -Icrates/amda-cuda/include -Icrates/amda-cublas/include examples/c_m3a_bench.c \
//      -Ltarget/release -lamda_cublas -lamda_cuda -Wl,-rpath,$PWD/target/release -lm -o m3a_bench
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

static const char *TOUCH_PTX =
    ".version 7.0\n.target sm_70\n.address_size 64\n"
    ".visible .entry touch(.param .u64 p)\n{\n"
    "  .reg .b32 %r<2>;\n  .reg .b64 %rd<3>;\n"
    "  ld.param.u64 %rd1, [p];\n  cvta.to.global.u64 %rd2, %rd1;\n"
    "  mov.u32 %r1, %tid.x;\n  st.global.u32 [%rd2], %r1;\n  ret;\n}\n";

// Benchmarks llama.cpp-style OP_T x OP_N FP16 GEMM (FP32 output) and verifies a sample.
static void bench_gemm(cublasHandle_t h, int m, int n, int k, int iters) {
    size_t a_elems = (size_t)k * m, b_elems = (size_t)k * n, c_elems = (size_t)m * n;
    uint16_t *ha = (uint16_t *)malloc(a_elems * 2), *hb = (uint16_t *)malloc(b_elems * 2);
    for (size_t i = 0; i < a_elems; i++) ha[i] = f32_to_f16((float)((i * 7) % 13) * 0.0625f - 0.375f);
    for (size_t i = 0; i < b_elems; i++) hb[i] = f32_to_f16((float)((i * 5) % 11) * 0.125f - 0.625f);
    void *da, *db, *dc;
    CHECK_CUDA(cudaMalloc(&da, a_elems * 2));
    CHECK_CUDA(cudaMalloc(&db, b_elems * 2));
    CHECK_CUDA(cudaMalloc(&dc, c_elems * 4));
    CHECK_CUDA(cudaMemcpy(da, ha, a_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(db, hb, b_elems * 2, cudaMemcpyHostToDevice));
    float alpha = 1.0f, beta = 0.0f;
    // Warm-up (includes JIT / module load).
    CHECK_CUBLAS(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, da, CUDA_R_16F, k,
                              db, CUDA_R_16F, k, &beta, dc, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT));
    CHECK_CUDA(cudaDeviceSynchronize());
    double t0 = now_s();
    for (int i = 0; i < iters; i++) {
        CHECK_CUBLAS(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, da, CUDA_R_16F, k,
                                  db, CUDA_R_16F, k, &beta, dc, CUDA_R_32F, m,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    double dt = (now_s() - t0) / iters;
    double tflops = 2.0 * m * n * (double)k / dt / 1e12;

    // Verify a handful of outputs against a CPU dot product.
    float *hc = (float *)malloc(c_elems * 4);
    CHECK_CUDA(cudaMemcpy(hc, dc, c_elems * 4, cudaMemcpyDeviceToHost));
    double max_rel = 0.0;
    for (int s = 0; s < 16; s++) {
        int row = (int)(((long)s * 7919) % m), col = (int)(((long)s * 104729) % n);
        double ref = 0.0;
        for (int p = 0; p < k; p++)
            ref += (double)f16_to_f32(ha[(size_t)row * k + p]) * f16_to_f32(hb[(size_t)col * k + p]);
        double got = hc[(size_t)col * m + row];
        double rel = fabs(got - ref) / (1.0 + fabs(ref));
        if (rel > max_rel) max_rel = rel;
    }
    printf("  GEMM f16->f32 T,N m=%-5d n=%-5d k=%-5d : %9.3f ms  %8.2f TFLOP/s  max_rel_err=%.2e %s\n",
           m, n, k, dt * 1e3, tflops, max_rel, max_rel < 1e-2 ? "OK" : "MISMATCH");
    free(ha);
    free(hb);
    free(hc);
    CHECK_CUDA(cudaFree(da));
    CHECK_CUDA(cudaFree(db));
    CHECK_CUDA(cudaFree(dc));
}

int main(int argc, char **argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 20;
    if (iters < 1) iters = 1;
    CHECK_CUDA(cudaSetDevice(0));
    cublasHandle_t h;
    CHECK_CUBLAS(cublasCreate(&h));

    printf("AMDA M3a microbenchmarks (iters=%d)\n", iters);

    // 1. Eager launch latency (async submit + one final sync) vs per-launch synchronize.
    {
        CUmodule mod;
        CUfunction fn;
        void *buf;
        CHECK_CUDA(cudaMalloc(&buf, 256));
        if (cuModuleLoadData(&mod, TOUCH_PTX) != CUDA_SUCCESS ||
            cuModuleGetFunction(&fn, mod, "touch") != CUDA_SUCCESS) {
            fprintf(stderr, "touch module load failed\n");
            return 1;
        }
        void *args[] = {&buf};
        int launches = 2000;
        cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, NULL, args, NULL);
        CHECK_CUDA(cudaDeviceSynchronize());
        double t0 = now_s();
        for (int i = 0; i < launches; i++) cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, NULL, args, NULL);
        CHECK_CUDA(cudaDeviceSynchronize());
        double async_us = (now_s() - t0) / launches * 1e6;
        t0 = now_s();
        for (int i = 0; i < 200; i++) {
            cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, NULL, args, NULL);
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        double sync_us = (now_s() - t0) / 200 * 1e6;
        printf("[1] Launch: async eager %.2f us/launch (%d launches) | launch+sync %.2f us\n",
               async_us, launches, sync_us);
        CHECK_CUDA(cudaFree(buf));
    }

    // 2. Device-to-device copy bandwidth.
    {
        size_t bytes = (size_t)256 << 20;
        void *src, *dst;
        CHECK_CUDA(cudaMalloc(&src, bytes));
        CHECK_CUDA(cudaMalloc(&dst, bytes));
        CHECK_CUDA(cudaMemset(src, 0x5A, bytes));
        CHECK_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        int reps = 10;
        double t0 = now_s();
        for (int i = 0; i < reps; i++) CHECK_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        double dt = (now_s() - t0) / reps;
        unsigned char probe[64];
        CHECK_CUDA(cudaMemcpy(probe, (char *)dst + bytes - 64, 64, cudaMemcpyDeviceToHost));
        int ok = 1;
        for (int i = 0; i < 64; i++) ok &= probe[i] == 0x5A;
        printf("[2] DtoD 256 MiB: %.3f ms  %.1f GB/s (read+write %.1f GB/s) %s\n", dt * 1e3,
               bytes / dt / 1e9, 2.0 * bytes / dt / 1e9, ok ? "OK" : "MISMATCH");
        CHECK_CUDA(cudaFree(src));
        CHECK_CUDA(cudaFree(dst));
    }

    // 3. GEMM / GEMV throughput.
    printf("[3] cuBLAS GEMM (llama.cpp layout: A=weights^T, B=activations)\n");
    bench_gemm(h, 3584, 1, 3584, iters);
    bench_gemm(h, 3584, 5, 3584, iters);
    bench_gemm(h, 3584, 128, 3584, iters);
    bench_gemm(h, 18944, 128, 3584, iters);
    bench_gemm(h, 2048, 2048, 2048, iters);
    bench_gemm(h, 4096, 4096, 4096, iters > 5 ? 5 : iters);

    // 4. cuBLASLt FP8 (E4M3 -> F16 + A/B scales + fused GELU_BIAS).
    {
        printf("[4] cuBLASLt FP8 E4M3 -> F16 + scales + GELU_BIAS\n");
        cublasLtHandle_t lt;
        CHECK_CUBLAS(cublasLtCreate(&lt));
        const int shapes[2][3] = {{18944, 128, 3584}, {4096, 4096, 4096}};
        // Exact E4M3 byte table for {-1.5, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5}
        const uint8_t codes[8] = {0xBC, 0xB8, 0xB0, 0x00, 0x28, 0x30, 0x38, 0x3C};
        const float vals[8] = {-1.5f, -1.0f, -0.5f, 0.0f, 0.25f, 0.5f, 1.0f, 1.5f};
        for (int si = 0; si < 2; si++) {
            int m = shapes[si][0], n = shapes[si][1], k = shapes[si][2];
            int reps = (m == 4096 && iters > 5) ? 5 : iters;
            size_t a_elems = (size_t)k * m, b_elems = (size_t)k * n, d_elems = (size_t)m * n;
            uint8_t *ha = (uint8_t *)malloc(a_elems), *hb = (uint8_t *)malloc(b_elems);
            uint16_t *hbias = (uint16_t *)malloc((size_t)m * 2);
            for (size_t i = 0; i < a_elems; i++) ha[i] = codes[(i * 7 + 1) & 7];
            for (size_t i = 0; i < b_elems; i++) hb[i] = codes[(i * 5 + 3) & 7];
            for (int r = 0; r < m; r++) hbias[r] = f32_to_f16((float)(r % 5) * 0.25f - 0.5f);
            float a_scale = 0.25f, b_scale = 0.25f, alpha = 1.0f, beta = 0.0f;
            void *da, *db, *dd, *dbias, *das, *dbs;
            CHECK_CUDA(cudaMalloc(&da, a_elems));
            CHECK_CUDA(cudaMalloc(&db, b_elems));
            CHECK_CUDA(cudaMalloc(&dd, d_elems * 2));
            CHECK_CUDA(cudaMalloc(&dbias, (size_t)m * 2));
            CHECK_CUDA(cudaMalloc(&das, 4));
            CHECK_CUDA(cudaMalloc(&dbs, 4));
            CHECK_CUDA(cudaMemcpy(da, ha, a_elems, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(db, hb, b_elems, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dbias, hbias, (size_t)m * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(das, &a_scale, 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dbs, &b_scale, 4, cudaMemcpyHostToDevice));

            cublasLtMatmulDesc_t desc;
            CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            int op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N, ep = CUBLASLT_EPILOGUE_GELU_BIAS;
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, 4));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, 4));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, 4));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dbias, 8));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &das, 8));
            CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dbs, 8));

            cublasLtMatrixLayout_t la, lb, lc, ld;
            CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, k, m, k));
            CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, k, n, k));
            CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, m, n, m));
            CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&ld, CUDA_R_16F, m, n, m));

            CHECK_CUBLAS(cublasLtMatmul(lt, desc, &alpha, da, la, db, lb, &beta, dd, lc, dd, ld,
                                        NULL, NULL, 0, NULL));
            CHECK_CUDA(cudaDeviceSynchronize());
            double t0 = now_s();
            for (int i = 0; i < reps; i++) {
                CHECK_CUBLAS(cublasLtMatmul(lt, desc, &alpha, da, la, db, lb, &beta, dd, lc, dd, ld,
                                            NULL, NULL, 0, NULL));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            double dt = (now_s() - t0) / reps;
            double tflops = 2.0 * m * n * (double)k / dt / 1e12;

            uint16_t *hd = (uint16_t *)malloc(d_elems * 2);
            CHECK_CUDA(cudaMemcpy(hd, dd, d_elems * 2, cudaMemcpyDeviceToHost));
            double max_rel = 0.0;
            for (int s = 0; s < 16; s++) {
                int row = (int)(((long)s * 7919) % m), col = (int)(((long)s * 104729) % n);
                double acc = 0.0;
                for (int p = 0; p < k; p++) {
                    float va = vals[(((size_t)row * k + p) * 7 + 1) & 7];
                    float vb = vals[(((size_t)col * k + p) * 5 + 3) & 7];
                    acc += (double)va * vb;
                }
                double x = alpha * a_scale * b_scale * acc + f16_to_f32(hbias[row]);
                double ref = 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
                double got = f16_to_f32(hd[(size_t)col * m + row]);
                double rel = fabs(got - ref) / (1.0 + fabs(ref));
                if (rel > max_rel) max_rel = rel;
            }
            printf("  Lt FP8 E4M3->F16 + GELU_BIAS m=%-5d n=%-5d k=%-5d : %9.3f ms  %8.2f TFLOP/s  max_rel_err=%.2e %s\n",
                   m, n, k, dt * 1e3, tflops, max_rel, max_rel < 2e-2 ? "OK" : "MISMATCH");

            free(ha);
            free(hb);
            free(hbias);
            free(hd);
            cublasLtMatrixLayoutDestroy(la);
            cublasLtMatrixLayoutDestroy(lb);
            cublasLtMatrixLayoutDestroy(lc);
            cublasLtMatrixLayoutDestroy(ld);
            cublasLtMatmulDescDestroy(desc);
            CHECK_CUDA(cudaFree(da));
            CHECK_CUDA(cudaFree(db));
            CHECK_CUDA(cudaFree(dd));
            CHECK_CUDA(cudaFree(dbias));
            CHECK_CUDA(cudaFree(das));
            CHECK_CUDA(cudaFree(dbs));
        }
        cublasLtDestroy(lt);
    }

    CHECK_CUBLAS(cublasDestroy(h));
    return 0;
}
