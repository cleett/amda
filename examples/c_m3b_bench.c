// AMDA M3b microbenchmark:
//   [1] Batched single-doorbell CUDA Graph replay latency (100-node graph + in-graph GPU DtoD)
//   [2] Native Wave64 vectorized GEMV + vectorized 64x64 / 128x128 MFMA FP16 GEMM throughput
//   [3] Tiled GQA FlashAttention-2 (`amdaFlashAttentionF16`, Qwen2.5-7B 28Q/4KV d=128) prefill & decode
//   [4] Automatic CUDA Graph GEMM + Bias + ReLU fusion (`cublasHgemm` + custom PTX epilogue)
//
// Build (Linux):
//   cc -O2 -Icrates/amda-cuda/include -Icrates/amda-cublas/include examples/c_m3b_bench.c \
//      -Ltarget/release -lamda_cublas -lamda_cuda -Wl,-rpath,$PWD/target/release -lm -o m3b_bench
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
    ".version 7.8\n.target sm_80\n.address_size 64\n"
    ".visible .entry touch(.param .u64 p)\n{\n"
    "  .reg .b32 %r<2>;\n  .reg .b64 %rd<3>;\n"
    "  ld.param.u64 %rd1, [p];\n  cvta.to.global.u64 %rd2, %rd1;\n"
    "  mov.u32 %r1, %tid.x;\n  st.global.u32 [%rd2], %r1;\n  ret;\n}\n";

static const char *BIAS_RELU_F16_PTX =
    ".version 7.8\n.target sm_80\n.address_size 64\n"
    ".visible .entry bias_relu_f16(\n"
    "  .param .u64 in_ptr,\n"
    "  .param .u64 bias_ptr,\n"
    "  .param .u64 out_ptr,\n"
    "  .param .u32 rows,\n"
    "  .param .u32 cols\n"
    ") {\n"
    "  .reg .pred %p<3>;\n"
    "  .reg .b16 %h<4>;\n"
    "  .reg .f32 %f<5>;\n"
    "  .reg .b32 %r<16>;\n"
    "  .reg .b64 %rd<16>;\n"
    "  mov.u32 %r10, %ctaid.x;\n  mov.u32 %r11, %ntid.x;\n  mov.u32 %r12, %tid.x;\n"
    "  mad.lo.u32 %r1, %r10, %r11, %r12;\n"
    "  mov.u32 %r10, %ctaid.y;\n  mov.u32 %r11, %ntid.y;\n  mov.u32 %r12, %tid.y;\n"
    "  mad.lo.u32 %r2, %r10, %r11, %r12;\n"
    "  ld.param.u32 %r3, [rows];\n  ld.param.u32 %r4, [cols];\n"
    "  setp.ge.u32 %p1, %r1, %r3;\n  @%p1 bra $L_END;\n"
    "  setp.ge.u32 %p1, %r2, %r4;\n  @%p1 bra $L_END;\n"
    "  ld.param.u64 %rd1, [in_ptr];\n  ld.param.u64 %rd2, [bias_ptr];\n  ld.param.u64 %rd3, [out_ptr];\n"
    "  cvta.to.global.u64 %rd1, %rd1;\n  cvta.to.global.u64 %rd2, %rd2;\n  cvta.to.global.u64 %rd3, %rd3;\n"
    "  mul.wide.u32 %rd4, %r2, %r3;\n  cvt.u64.u32 %rd5, %r1;\n"
    "  add.u64 %rd4, %rd4, %rd5;\n  shl.b64 %rd4, %rd4, 1;\n"
    "  add.u64 %rd6, %rd1, %rd4;\n  ld.global.f16 %h1, [%rd6];\n  cvt.f32.f16 %f1, %h1;\n"
    "  shl.b64 %rd7, %rd5, 1;\n  add.u64 %rd7, %rd2, %rd7;\n"
    "  ld.global.f16 %h2, [%rd7];\n  cvt.f32.f16 %f2, %h2;\n"
    "  add.f32 %f3, %f1, %f2;\n  max.f32 %f4, %f3, 0f00000000;\n"
    "  cvt.rn.f16.f32 %h3, %f4;\n  add.u64 %rd8, %rd3, %rd4;\n  st.global.f16 [%rd8], %h3;\n"
    "$L_END:\n  ret;\n}\n";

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
    double gbs = ((double)(a_elems + b_elems) * 2.0 + (double)c_elems * 4.0) / dt / 1e9;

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
    printf("  GEMM/GEMV f16->f32 T,N m=%-5d n=%-5d k=%-5d : %8.3f ms  %7.2f TFLOP/s  %7.1f GB/s  err=%.2e %s\n",
           m, n, k, dt * 1e3, tflops, gbs, max_rel, max_rel < 1e-2 ? "OK" : "MISMATCH");
    free(ha);
    free(hb);
    free(hc);
    CHECK_CUDA(cudaFree(da));
    CHECK_CUDA(cudaFree(db));
    CHECK_CUDA(cudaFree(dc));
}

static void bench_flash_attn(cublasHandle_t h, int nh_q, int nh_kv, int sq, int skv, int d,
                             int causal, int iters) {
    size_t q_elems = (size_t)nh_q * sq * d;
    size_t kv_elems = (size_t)nh_kv * skv * d;
    uint16_t *hq = (uint16_t *)malloc(q_elems * 2);
    uint16_t *hk = (uint16_t *)malloc(kv_elems * 2);
    uint16_t *hv = (uint16_t *)malloc(kv_elems * 2);
    for (size_t i = 0; i < q_elems; i++) hq[i] = f32_to_f16((float)((int)((i * 13 + 5) % 29) - 14) * 0.0625f);
    for (size_t i = 0; i < kv_elems; i++) hk[i] = f32_to_f16((float)((int)((i * 17 + 3) % 31) - 15) * 0.0625f);
    for (size_t i = 0; i < kv_elems; i++) hv[i] = f32_to_f16((float)((int)((i * 7 + 11) % 23) - 11) * 0.0625f);

    void *dq, *dk, *dv, *do_ptr;
    CHECK_CUDA(cudaMalloc(&dq, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&dk, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&dv, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&do_ptr, q_elems * 2));
    CHECK_CUDA(cudaMemcpy(dq, hq, q_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dk, hk, kv_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dv, hv, kv_elems * 2, cudaMemcpyHostToDevice));

    float scale = 1.0f / sqrtf((float)d);
    CHECK_CUBLAS(amdaFlashAttentionF16(h, dq, dk, dv, do_ptr, 1, nh_q, nh_kv, sq, skv, d, scale, causal));
    CHECK_CUDA(cudaDeviceSynchronize());

    double t0 = now_s();
    for (int i = 0; i < iters; i++) {
        CHECK_CUBLAS(amdaFlashAttentionF16(h, dq, dk, dv, do_ptr, 1, nh_q, nh_kv, sq, skv, d, scale, causal));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    double dt = (now_s() - t0) / iters;

    // Effective FLOPs: 4 * nh_q * d * active_pairs (where causal prefill sq == skv has ~0.5 * sq * skv pairs).
    double pairs = (causal && sq == skv) ? (0.5 * (double)sq * ((double)skv + 1.0)) : ((double)sq * (double)skv);
    double tflops = 4.0 * (double)nh_q * (double)d * pairs / dt / 1e12;
    double gbs = ((double)q_elems * 4.0 + (double)kv_elems * 4.0) / dt / 1e9;

    // Spot-check sample (head 7, last query row) against CPU FP64 online softmax.
    uint16_t *ho = (uint16_t *)malloc(q_elems * 2);
    CHECK_CUDA(cudaMemcpy(ho, do_ptr, q_elems * 2, cudaMemcpyDeviceToHost));
    int hq_chk = nh_q > 7 ? 7 : 0;
    int hkv_chk = hq_chk / (nh_q / nh_kv);
    int qi = sq - 1;
    int q_off = (causal && skv > sq) ? (skv - sq) : 0;
    int kv_lim = causal ? (qi + q_off + 1 < skv ? qi + q_off + 1 : skv) : skv;
    double *scores = (double *)malloc((size_t)kv_lim * sizeof(double));
    double m_max = -1e300;
    for (int kv = 0; kv < kv_lim; kv++) {
        double dot = 0.0;
        for (int di = 0; di < d; di++) {
            dot += (double)f16_to_f32(hq[((size_t)hq_chk * sq + qi) * d + di]) *
                   (double)f16_to_f32(hk[((size_t)hkv_chk * skv + kv) * d + di]);
        }
        scores[kv] = dot * (double)scale;
        if (scores[kv] > m_max) m_max = scores[kv];
    }
    double denom = 0.0;
    for (int kv = 0; kv < kv_lim; kv++) {
        scores[kv] = exp(scores[kv] - m_max);
        denom += scores[kv];
    }
    double max_err = 0.0;
    for (int di = 0; di < d; di++) {
        double acc = 0.0;
        for (int kv = 0; kv < kv_lim; kv++) {
            acc += (scores[kv] / denom) * (double)f16_to_f32(hv[((size_t)hkv_chk * skv + kv) * d + di]);
        }
        double got = (double)f16_to_f32(ho[((size_t)hq_chk * sq + qi) * d + di]);
        double err = fabs(got - acc);
        if (err > max_err) max_err = err;
    }
    printf("  FlashAttn GQA %d/%d d=%d sq=%-4d skv=%-4d causal=%d : %8.3f ms  %7.2f TFLOP/s  %7.1f GB/s  err=%.2e %s\n",
           nh_q, nh_kv, d, sq, skv, causal, dt * 1e3, tflops, gbs, max_err,
           max_err < 5e-3 ? "OK" : "MISMATCH");

    free(scores);
    free(hq);
    free(hk);
    free(hv);
    free(ho);
    CHECK_CUDA(cudaFree(dq));
    CHECK_CUDA(cudaFree(dk));
    CHECK_CUDA(cudaFree(dv));
    CHECK_CUDA(cudaFree(do_ptr));
}

int main(int argc, char **argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 20;
    if (iters < 1) iters = 1;
    CHECK_CUDA(cudaSetDevice(0));
    cublasHandle_t h;
    CHECK_CUBLAS(cublasCreate(&h));

    printf("AMDA M3b microbenchmarks (iters=%d)\n", iters);

    // 1. Batched single-doorbell CUDA Graph replay latency (100 kernels + in-graph GPU DtoD).
    {
        CUmodule mod;
        CUfunction fn;
        void *buf_a, *buf_b;
        CHECK_CUDA(cudaMalloc(&buf_a, 4096));
        CHECK_CUDA(cudaMalloc(&buf_b, 4096));
        if (cuModuleLoadData(&mod, TOUCH_PTX) != CUDA_SUCCESS ||
            cuModuleGetFunction(&fn, mod, "touch") != CUDA_SUCCESS) {
            fprintf(stderr, "touch module load failed\n");
            return 1;
        }
        cudaStream_t s;
        CHECK_CUDA(cudaStreamCreate(&s));
        void *args[] = {&buf_a};
        cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, s, args, NULL);
        CHECK_CUDA(cudaStreamSynchronize(s));

        int nodes = 100;
        cudaGraph_t graph;
        cudaGraphExec_t gexec;
        CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < nodes - 1; i++) {
            cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, s, args, NULL);
        }
        CHECK_CUDA(cudaMemcpyAsync(buf_b, buf_a, 4096, cudaMemcpyDeviceToDevice, s));
        CHECK_CUDA(cudaStreamEndCapture(s, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&gexec, graph, 0));

        CHECK_CUDA(cudaGraphLaunch(gexec, s));
        CHECK_CUDA(cudaStreamSynchronize(s));

        int reps = 200;
        double t0 = now_s();
        for (int r = 0; r < reps; r++) {
            CHECK_CUDA(cudaGraphLaunch(gexec, s));
        }
        CHECK_CUDA(cudaStreamSynchronize(s));
        double graph_us = (now_s() - t0) / reps * 1e6;
        printf("[1] Batched CUDA Graph (%d nodes incl. DtoD): %.2f us/graph  (%.0f ns/node)\n",
               nodes, graph_us, graph_us * 1e3 / nodes);

        CHECK_CUDA(cudaGraphExecDestroy(gexec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(s));
        CHECK_CUDA(cudaFree(buf_a));
        CHECK_CUDA(cudaFree(buf_b));
    }

    // 2. Native Wave64 GEMV + Vectorized 64x64 / 128x128 MFMA GEMM.
    printf("[2] cuBLAS Wave64 GEMV & Vectorized 64x64 / 128x128 MFMA GEMM\n");
    bench_gemm(h, 3584, 1, 3584, iters * 4);
    bench_gemm(h, 3584, 5, 3584, iters * 4);
    bench_gemm(h, 3584, 128, 3584, iters);
    bench_gemm(h, 18944, 128, 3584, iters);
    bench_gemm(h, 18944, 512, 3584, iters);
    bench_gemm(h, 2048, 2048, 2048, iters);
    bench_gemm(h, 4096, 4096, 4096, iters > 10 ? 10 : iters);

    // 3. Tiled GQA FlashAttention-2 (Qwen2.5-7B head config: 28 Q heads, 4 KV heads, d=128).
    printf("[3] amdaFlashAttentionF16 (Qwen2.5-7B GQA: nh_q=28, nh_kv=4, d=128)\n");
    bench_flash_attn(h, 28, 4, 512, 512, 128, 1, iters);
    bench_flash_attn(h, 28, 4, 2048, 2048, 128, 1, iters > 10 ? 10 : iters);
    bench_flash_attn(h, 28, 4, 1, 2048, 128, 1, iters * 4);

    // 4. Automatic CUDA Graph GEMM + Bias + ReLU fusion (`cublasHgemm` + PTX `bias_relu_f16`).
    {
        printf("[4] Automatic CUDA Graph Fusion: cublasHgemm + PTX Bias+ReLU -> Matrix-Core Lt\n");
        CUmodule mod;
        CUfunction fn_epi;
        if (cuModuleLoadData(&mod, BIAS_RELU_F16_PTX) != CUDA_SUCCESS ||
            cuModuleGetFunction(&fn_epi, mod, "bias_relu_f16") != CUDA_SUCCESS) {
            fprintf(stderr, "bias_relu_f16 module load failed\n");
            return 1;
        }
        int m = 2048, n = 2048, k = 2048;
        size_t a_elems = (size_t)k * m, b_elems = (size_t)k * n, c_elems = (size_t)m * n;
        uint16_t *ha = (uint16_t *)malloc(a_elems * 2);
        uint16_t *hb = (uint16_t *)malloc(b_elems * 2);
        uint16_t *hbias = (uint16_t *)malloc((size_t)m * 2);
        for (size_t i = 0; i < a_elems; i++) ha[i] = f32_to_f16((float)((int)((i * 7) % 13) - 6) * 0.0625f);
        for (size_t i = 0; i < b_elems; i++) hb[i] = f32_to_f16((float)((int)((i * 5) % 11) - 5) * 0.125f);
        for (int r = 0; r < m; r++) hbias[r] = f32_to_f16((float)(r % 7 - 3) * 0.25f);

        void *da, *db, *dtmp, *dbias, *dout;
        CHECK_CUDA(cudaMalloc(&da, a_elems * 2));
        CHECK_CUDA(cudaMalloc(&db, b_elems * 2));
        CHECK_CUDA(cudaMalloc(&dtmp, c_elems * 2));
        CHECK_CUDA(cudaMalloc(&dbias, (size_t)m * 2));
        CHECK_CUDA(cudaMalloc(&dout, c_elems * 2));
        CHECK_CUDA(cudaMemcpy(da, ha, a_elems * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb, b_elems * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dbias, hbias, (size_t)m * 2, cudaMemcpyHostToDevice));

        cudaStream_t s;
        CHECK_CUDA(cudaStreamCreate(&s));
        CHECK_CUBLAS(cublasSetStream(h, s));
        uint16_t alpha_h = f32_to_f16(1.0f), beta_h = f32_to_f16(0.0f);
        uint32_t um = (uint32_t)m, un = (uint32_t)n;
        void *epi_args[] = {&dtmp, &dbias, &dout, &um, &un};

        // Prime cuBLAS module loading outside stream capture.
        CHECK_CUBLAS(cublasHgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha_h, da, k, db, k,
                                 &beta_h, dtmp, m));
        CHECK_CUDA(cudaStreamSynchronize(s));

        cudaGraph_t graph;
        cudaGraphExec_t gexec;
        CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        CHECK_CUBLAS(cublasHgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha_h, da, k, db, k,
                                 &beta_h, dtmp, m));
        cuLaunchKernel(fn_epi, (unsigned)((m + 15) / 16), (unsigned)((n + 15) / 16), 1, 16, 16, 1,
                       0, s, epi_args, NULL);
        CHECK_CUDA(cudaStreamEndCapture(s, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&gexec, graph, 0));

        CHECK_CUDA(cudaGraphLaunch(gexec, s));
        CHECK_CUDA(cudaStreamSynchronize(s));
        double t0 = now_s();
        for (int i = 0; i < iters; i++) CHECK_CUDA(cudaGraphLaunch(gexec, s));
        CHECK_CUDA(cudaStreamSynchronize(s));
        double dt = (now_s() - t0) / iters;
        double tflops = 2.0 * m * n * (double)k / dt / 1e12;

        uint16_t *hd = (uint16_t *)malloc(c_elems * 2);
        CHECK_CUDA(cudaMemcpy(hd, dout, c_elems * 2, cudaMemcpyDeviceToHost));
        double max_rel = 0.0;
        for (int q = 0; q < 16; q++) {
            int row = (int)(((long)q * 7919) % m), col = (int)(((long)q * 104729) % n);
            double acc = 0.0;
            for (int p = 0; p < k; p++)
                acc += (double)f16_to_f32(ha[(size_t)row * k + p]) * f16_to_f32(hb[(size_t)col * k + p]);
            double ref = acc + f16_to_f32(hbias[row]);
            if (ref < 0.0) ref = 0.0;
            double got = f16_to_f32(hd[(size_t)col * m + row]);
            double rel = fabs(got - ref) / (1.0 + fabs(ref));
            if (rel > max_rel) max_rel = rel;
        }
        printf("  Fused Graph 2048^3 Hgemm + Bias + ReLU : %8.3f ms  %7.2f TFLOP/s  err=%.2e %s\n",
               dt * 1e3, tflops, max_rel, max_rel < 1e-2 ? "OK" : "MISMATCH");

        free(ha);
        free(hb);
        free(hbias);
        free(hd);
        CHECK_CUDA(cudaGraphExecDestroy(gexec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(s));
        CHECK_CUDA(cudaFree(da));
        CHECK_CUDA(cudaFree(db));
        CHECK_CUDA(cudaFree(dtmp));
        CHECK_CUDA(cudaFree(dbias));
        CHECK_CUDA(cudaFree(dout));
    }

    CHECK_CUBLAS(cublasDestroy(h));
    return 0;
}
