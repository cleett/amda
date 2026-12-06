# AMDA

A CUDA-compatible, AMD-native GPU computing stack built from scratch in pure Rust (`std`-only, zero external crate dependencies).

AMDA bridges existing CUDA applications, `nvcc` fatbins, and cuBLAS/NVML workloads onto AMD RDNA (`gfx10xx`/`11xx`/`12xx`) and CDNA (`gfx9xx`) GPUs via a direct Linux `/dev/kfd` + HSA AQL runtime, an in-process Virtual AMD GPU (`MockBackend`), and a **tiered JIT + cross-kernel fusion compiler pipeline**:
- **Tier 0 (Zero-LLVM Native Fast Path)**: Fixed-point divergence analysis (`Uniform` -> SGPR, `Divergent` -> VGPR), linear-scan register allocation, and direct AMDGPU binary ISA emission (`GFX9/10/11/12` + 64-byte `amdhsa_kernel_descriptor_t`) in `~54–134 µs` cold (`251x–468x` faster than LLVM `opt+llc+ld.lld` on CDNA3).
- **Tier 1 (Optimizing Promotion & Cross-Kernel Fusion Path)**: Automatic promotion of hot/fusible kernels, multi-stage elementwise chains, and `GEMM + Bias/ReLU` epilogues (**120.6 TFLOP/s** fused graph) into SSA AMDGPU LLVM IR (`amdgcn-amd-amdhsa`) with optional external `opt`/`llc`/`ld.lld` upgrade, **`2.69 µs/node`** single-doorbell batched AQL graph dispatch (including in-graph GPU `DtoD`/`Memset`), `1.97x` fused elementwise speedup, hardware `KFD_IOC_QUEUE_TYPE_SDMA` DMA copies (`21.95 GB/s` H2D), vectorized `128×128` double-buffered CDNA Matrix-Core (MFMA) cuBLAS (**196.9 TFLOP/s** FP16 — **5.5×** over M3a) & FP8 (`E4M3`/`E5M2`) `cublasLt` GEMMs (**87.1 TFLOP/s** FP8+`GELU_BIAS`), native Wave64 FP16/BF16 GEMV (**3.12 TB/s** sustained HBM3 bandwidth), tiled GQA FlashAttention-2 (`amdaFlashAttentionF16`, **91.0 TFLOP/s** prefill + `64 µs` split-KV decode), `sm_80` `cp.async`/`ldmatrix`/`mma.sync` legalization, hardware `dp4a`/`v_perm_b32`/`v_bfe`/DPP/`ds_swizzle_b32`, a **1.73–1.79 TB/s** compute device-to-device copy, and **unmodified upstream `llama.cpp` GGUF inference** (`Qwen2.5-7B-Instruct Q4_0` at **2,392 tok/s** `pp128` [**120.2% of stock ROCm 7.2 `hipBLAS`**] / **4,389 tok/s** `pp512` / **147.7 tok/s** `tg128`, and `Qwen2.5-0.5B-Instruct Q4_0` at **7,427 tok/s** `pp128` [**102.5% of stock ROCm 7.2 `hipBLAS`**] / **12,058 tok/s** `pp512` / **241.7 tok/s** `tg128`, with CUDA Graphs + FlashAttention + VMM) verified live on **AMD Instinct MI300X & MI325X (`gfx942`)** silicon via `/dev/kfd` (zero `/opt/rocm` userspace libraries).

## Documentation

- [docs/ROADMAP.md](docs/ROADMAP.md) — Focused TCO & zero-ROCm execution roadmap (Milestones M0–M5, non-goals, and quantitative exit gates).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 5-layer stack architecture, Tiered JIT, Cross-Kernel Fusion, and crate graph.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Reproducible Tier 0 vs Tier 1 JIT, AQL Graph, Fusion, cuBLAS, and GGML Q4_0 benchmark methodology and numbers.
- [docs/COMPARISON.md](docs/COMPARISON.md) — Competitive analysis vs. ROCm/HIP, ZLUDA, SCALE, and BarraCUDA/Booth.
- [docs/HARDWARE_TESTING.md](docs/HARDWARE_TESTING.md) — AMD GPU buying/rental guide and local LLM capability matrix.

## Workspace Layout

- [`crates/amda-elf`](crates/amda-elf) — AMDGPU HSACO ELF64 parser/builder, 64-byte `AmdhsaKernelDescriptor` (`.rodata`), and MessagePack `PT_NOTE` (`amdhsa.kernels`) codec.
- [`crates/amda-compiler`](crates/amda-compiler) — Fatbin unpacker (uncompressed & pure-Rust LZ4, RFC 1951/1950/1952 DEFLATE/Zlib/Gzip, and RFC 8878 Zstd), PTX lexer/parser (`sm_61`–`sm_80`, `bf16`, `f16x2`, `.v2`/`.v4`, `.func` inlining, `.local`/`.const`/`.shared`, aggregate `byref` params, warp `shfl.sync`/`vote.sync`, `dp4a`, `prmt`, 32/64-bit `bfe`/`bfi`, `atom`), AMDA IR lowering & cross-kernel IR fusion pass (`fusion.rs`), Tier 0 native AMDGPU ISA backend + binary verifier, Tier 1 LLVM IR emitter, and fast-hydrating SHA-256 HSACO artifact cache.
- [`crates/amda-hal`](crates/amda-hal) — `DeviceBackend` trait (with hardware/backend `signal_timestamps_ns` and non-blocking `submit_dma_copy`), 64-byte HSA AQL packet codecs & lock-free ring buffer, hardware `KFD_IOC_QUEUE_TYPE_SDMA` packet encoder & staging DMA rings, full Linux `/dev/kfd` + DRM render node backend (hardware scratch backing `AMDKFD_IOC_SET_SCRATCH_BACKING_VA`, multi-GPU coherent signals, and interrupt-driven `AMDKFD_IOC_WAIT_EVENTS`), and the Virtual AMD GPU (`MockBackend`) supporting Wave32 & Wave64 targets.
- [`crates/amda-runtime`](crates/amda-runtime) — Slab VRAM allocator, VMM reservation & mapping registry, async memory pools & static graph activation lifetime aliasing, on-demand single-kernel JIT for multi-template PTX fatbins, streams, stream capture & graph exec updates, module symbol globals, live Tier 0 -> Tier 1 code-object hot-swap, `AMDA_TRACE=1` structured tracer, automatic graph-level fusion, and Dual-Backend Differential Oracle (`diff.rs`).
- [`crates/amda-cuda`](crates/amda-cuda) — Drop-in CUDA 12 Driver (`cu*`, `cuGetProcAddress_v2`, VMM `cuMemAddressReserve`/`cuMemMap`) and Runtime (`cuda*`, GNU `.symver` `@@libcudart.so.12`, `1032`-byte LP64 `cudaDeviceProp`, `__cudaRegisterFatBinary` / `__cudaRegisterVar`, stream capture, `cudaGraphInstantiate` / `cudaGraphGetNodes` / `cudaGraphExecUpdate`, `cudaMallocAsync`/`cudaFreeAsync`, `cudaMemcpy2D`, symbol globals, pinned host memory, events, occupancy) `cdylib` + `rlib` with [amda_cuda.h](crates/amda-cuda/include/amda_cuda.h).
- [`crates/amda-cublas`](crates/amda-cublas) — Drop-in cuBLAS & cuBLASLt C ABI (`@@libcublas.so.12` / `@@libcublasLt.so.12`, `cublasCreate_v2`, `cublasSgemm_v2`, `cublasHgemm`, `cublasGemmEx`, strided & pointer-array batched GEMMs, `cublasStrsmBatched`, `cublasLtMatmul`, and `amdaFlashAttentionF16`) backed by CDNA Matrix-Core MFMA / Wave64 GEMV / FlashAttention-2 & portable GPU PTX kernels over C ABI / `CudaDispatchTable` + [amda_cublas.h](crates/amda-cublas/include/amda_cublas.h).
- [`crates/amda-nvml`](crates/amda-nvml) — Drop-in NVML telemetry C ABI (`nvmlInit_v2`, `nvmlDeviceGetName`, `nvmlDeviceGetMemoryInfo`, `nvmlDeviceGetUUID`, `nvmlDeviceGetTemperature`, `nvmlDeviceGetUtilizationRates`, `nvmlDeviceGetPciInfo_v2` / `nvmlDeviceGetPciInfo_v3`) matching KFD `drm_render_minor` topology and real sysfs `PCI_SLOT_NAME` BDFs + [amda_nvml.h](crates/amda-nvml/include/amda_nvml.h).
- [`crates/amda-cli`](crates/amda-cli) — CLI utility (`info`, `compile`, `demo`, `diff`, `bench`).
- [`scripts/install_dropin_shims.sh`](scripts/install_dropin_shims.sh) — Packages `libcuda.so.1`, `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libnvidia-ml.so.1` (and macOS `.dylib` equivalents).
- [`examples/c_vector_add.c`](examples/c_vector_add.c), [`examples/c_nvcc_abi.c`](examples/c_nvcc_abi.c), [`examples/c_llama_mvp.c`](examples/c_llama_mvp.c), [`examples/c_m3a_bench.c`](examples/c_m3a_bench.c), [`examples/c_m3b_bench.c`](examples/c_m3b_bench.c) — Standalone C examples linking AMDA shared libraries directly (`c_m3a_bench.c` & `c_m3b_bench.c` measure batched AQL graphs, DtoD bandwidth, Wave64 GEMV, `128×128` MFMA & FP8 `cublasLt` TFLOP/s, GQA FlashAttention-2, and automatic GEMM+epilogue graph fusion).

## Quickstart

Run the full workspace test suite, Clippy lints, and Linux cross-compile check (zero external crates, zero warnings):

```bash
RUSTFLAGS="-D warnings" cargo test --workspace
RUSTFLAGS="-D warnings" cargo check --workspace --target x86_64-unknown-linux-gnu
cargo clippy --workspace --all-targets -- -D warnings
```

Explore CLI commands (with optional `AMDA_TRACE=1` or `AMDA_MOCK_ARCH=gfx942`):

```bash
cargo run -p amda-cli -- info
AMDA_TRACE=1 cargo run -p amda-cli -- demo
cargo run -p amda-cli -- diff --lhs gfx1100 --rhs gfx942
cargo run --release -p amda-cli -- bench --iters 50 --target gfx1100
cargo run -p amda-cli -- compile path/to/kernel.ptx --target gfx1100 --tier 0 --emit asm
```

Build drop-in C shared libraries and run the Mini-LLM C99 example (`cudaMallocHost` + `cublasSgemm_v2` + nvcc PTX `row_softmax` + `nvml`):

```bash
cargo build -p amda-cuda -p amda-cublas -p amda-nvml
./scripts/install_dropin_shims.sh target/debug dist/lib
clang -std=c99 -Wall -Wextra -Werror \
  -Icrates/amda-cuda/include -Icrates/amda-cublas/include -Icrates/amda-nvml/include \
  examples/c_llama_mvp.c -Ldist/lib -lamda_cuda -lamda_cublas -lamda_nvml -lm \
  -Wl,-rpath,$(pwd)/dist/lib -o /tmp/amda_c_llama_mvp && /tmp/amda_c_llama_mvp
```

## License & Contributing

AMDA's open-core crates are licensed under the [Apache License, Version 2.0](LICENSE) (see also [NOTICE](NOTICE)). Please review [CONTRIBUTING.md](CONTRIBUTING.md) for our clean-room policy, contributor certification / CLA notice, and pre-PR verification checks.

### Trademarks & Non-Affiliation

AMDA is an independent open-source project and is not affiliated with, sponsored by, or endorsed by NVIDIA Corporation or Advanced Micro Devices, Inc. `CUDA`, `cuBLAS`, `NVML`, and `nvcc` are trademarks or registered trademarks of NVIDIA Corporation; `AMD`, `Radeon`, `Instinct`, and `ROCm` are trademarks or registered trademarks of Advanced Micro Devices, Inc. All product names and trademarks remain the property of their respective owners and are used solely to describe runtime compatibility and hardware targets.
