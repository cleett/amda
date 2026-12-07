// Milestone M5 Showcase: Zero-`nvcc` Upstream Clang `.cu` C++17 Kernel Execution on AMDA.
//
// Compiles cleanly with ONLY upstream `clang++` (`amda cc examples/c_m5_clang_kernel.cu -o /tmp/m5_cu`)
// — zero `nvcc`, zero proprietary NVIDIA CUDA SDK headers, and direct AMDGPU HSACO codegen (`--mode=amdgpu`)
// or portable hybrid multi-SKU fatbin (`--mode=hybrid`).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

template <typename T, int UNROLL>
__global__ void fused_silu_fma_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gate,
    const T* __restrict__ bias,
    T* __restrict__ out,
    uint32_t n)
{
    uint32_t base = (blockIdx.x * blockDim.x + threadIdx.x) * UNROLL;
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        uint32_t idx = base + (uint32_t)u;
        if (idx < n) {
            float xv = (float)x[idx] + (float)bias[idx & 255u];
            float silu = xv / (1.0f + expf(-xv));
            out[idx] = (T)(silu * (float)gate[idx]);
        }
    }
}

__global__ void int8_dp4a_dot_kernel(
    const int32_t* __restrict__ packed_a,
    const int32_t* __restrict__ packed_b,
    int32_t* __restrict__ row_sums,
    uint32_t packed_k)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const int32_t* a_row = packed_a + (size_t)row * packed_k;
    int32_t acc = 0;
    for (uint32_t i = tid; i < packed_k; i += blockDim.x) {
        acc = __dp4a(a_row[i], packed_b[i], acc);
    }
    // Intra-subwarp 32-lane butterfly reduction (portable across Wave32 RDNA & Wave64 CDNA)
    for (int offset = 16; offset >= 1; offset >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset, 32);
    }
    __shared__ int32_t warp_partials[32];
    uint32_t subwarp = tid >> 5;
    uint32_t lane32 = tid & 31u;
    if (lane32 == 0) {
        warp_partials[subwarp] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t total = 0;
        uint32_t num_subwarps = (blockDim.x + 31u) >> 5;
        for (uint32_t w = 0; w < num_subwarps; ++w) {
            total += warp_partials[w];
        }
        row_sums[row] = total;
    }
}

static void check_cuda(cudaError_t err, const char* step) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %d (%s)\n", step, (int)err, cudaGetErrorString(err));
        exit(1);
    }
}

int main(void) {
    int dev_count = 0;
    check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    cudaDeviceProp prop;
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    printf("[c_m5_clang_kernel] Device 0: %s (warpSize=%d, SMs=%d)\n",
           prop.name, prop.warpSize, prop.multiProcessorCount);

    // 1. C++17 Template <<<grid, block>>> Fused SiLU*Gate Kernel
    const uint32_t N = 65536;
    float *h_x = (float*)malloc(N * sizeof(float));
    float *h_g = (float*)malloc(N * sizeof(float));
    float *h_b = (float*)malloc(256 * sizeof(float));
    float *h_out = (float*)malloc(N * sizeof(float));
    for (uint32_t i = 0; i < N; ++i) {
        h_x[i] = ((float)((int)(i % 97) - 48)) * 0.05f;
        h_g[i] = ((float)((int)(i % 53) - 26)) * 0.1f;
    }
    for (uint32_t i = 0; i < 256; ++i) {
        h_b[i] = ((float)i - 128.0f) * 0.002f;
    }

    float *d_x = NULL, *d_g = NULL, *d_b = NULL, *d_out = NULL;
    check_cuda(cudaMalloc((void**)&d_x, N * sizeof(float)), "malloc d_x");
    check_cuda(cudaMalloc((void**)&d_g, N * sizeof(float)), "malloc d_g");
    check_cuda(cudaMalloc((void**)&d_b, 256 * sizeof(float)), "malloc d_b");
    check_cuda(cudaMalloc((void**)&d_out, N * sizeof(float)), "malloc d_out");

    check_cuda(cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    check_cuda(cudaMemcpy(d_g, h_g, N * sizeof(float), cudaMemcpyHostToDevice), "H2D g");
    check_cuda(cudaMemcpy(d_b, h_b, 256 * sizeof(float), cudaMemcpyHostToDevice), "H2D b");

    dim3 block(256);
    dim3 grid((N / 4 + block.x - 1) / block.x);
    fused_silu_fma_kernel<float, 4><<<grid, block>>>(d_x, d_g, d_b, d_out, N);
    check_cuda(cudaDeviceSynchronize(), "sync fused_silu_fma_kernel");
    check_cuda(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost), "D2H out");

    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
        float xv = h_x[i] + h_b[i & 255u];
        float ref = (xv / (1.0f + expf(-xv))) * h_g[i];
        float err = fabsf(h_out[i] - ref);
        if (err > max_err) max_err = err;
    }

    // 2. INT8 __dp4a + __shfl_xor_sync + Shared-Memory Reduction Kernel
    const uint32_t ROWS = 64;
    const uint32_t PACKED_K = 256; // 1024 int8 elements per row
    int32_t *h_pa = (int32_t*)malloc(ROWS * PACKED_K * sizeof(int32_t));
    int32_t *h_pb = (int32_t*)malloc(PACKED_K * sizeof(int32_t));
    int32_t *h_sums = (int32_t*)malloc(ROWS * sizeof(int32_t));
    int8_t* ba = (int8_t*)h_pa;
    int8_t* bb = (int8_t*)h_pb;
    for (uint32_t i = 0; i < ROWS * PACKED_K * 4; ++i) {
        ba[i] = (int8_t)((int)(i % 15) - 7);
    }
    for (uint32_t i = 0; i < PACKED_K * 4; ++i) {
        bb[i] = (int8_t)((int)(i % 9) - 4);
    }

    int32_t *d_pa = NULL, *d_pb = NULL, *d_sums = NULL;
    check_cuda(cudaMalloc((void**)&d_pa, ROWS * PACKED_K * sizeof(int32_t)), "malloc d_pa");
    check_cuda(cudaMalloc((void**)&d_pb, PACKED_K * sizeof(int32_t)), "malloc d_pb");
    check_cuda(cudaMalloc((void**)&d_sums, ROWS * sizeof(int32_t)), "malloc d_sums");
    check_cuda(cudaMemcpy(d_pa, h_pa, ROWS * PACKED_K * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D pa");
    check_cuda(cudaMemcpy(d_pb, h_pb, PACKED_K * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D pb");

    int8_dp4a_dot_kernel<<<ROWS, 128>>>(d_pa, d_pb, d_sums, PACKED_K);
    check_cuda(cudaDeviceSynchronize(), "sync int8_dp4a_dot_kernel");
    check_cuda(cudaMemcpy(h_sums, d_sums, ROWS * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H sums");

    uint32_t dp4a_mismatches = 0;
    for (uint32_t r = 0; r < ROWS; ++r) {
        int32_t ref_sum = 0;
        for (uint32_t k = 0; k < PACKED_K * 4; ++k) {
            ref_sum += (int32_t)ba[r * PACKED_K * 4 + k] * (int32_t)bb[k];
        }
        if (h_sums[r] != ref_sum) {
            dp4a_mismatches++;
        }
    }

    printf("[c_m5_clang_kernel] silu_max_err=%.3e dp4a_mismatches=%u\n", max_err, dp4a_mismatches);
    if (max_err > 1e-5f || dp4a_mismatches != 0) {
        fprintf(stderr, "FAIL: verification mismatch!\n");
        return 1;
    }
    printf("[c_m5_clang_kernel] PASS (zero-nvcc Clang C++17 <<<grid, block>>> execution verified!)\n");

    cudaFree(d_x); cudaFree(d_g); cudaFree(d_b); cudaFree(d_out);
    cudaFree(d_pa); cudaFree(d_pb); cudaFree(d_sums);
    free(h_x); free(h_g); free(h_b); free(h_out);
    free(h_pa); free(h_pb); free(h_sums);
    return 0;
}
