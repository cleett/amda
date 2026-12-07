# AMDA Architecture Specification

AMDA is a CUDA-compatible, AMD-native GPU computing stack built from scratch in pure Rust (`std`-only, zero external crate dependencies). Its goal is twofold: deliver zero-ROCm UX, sub-millisecond dispatch, and zero-allowlist AMD SKU coverage today, while establishing a compilation and execution foundation designed to beat CUDA in TCO / tokens-per-dollar on high-VRAM and high-bandwidth AMD silicon (see [ROADMAP.md](ROADMAP.md)).

---

## 1. The 5-Layer Stack

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 5: CUDA / cuBLAS / cuBLASLt / NVML C ABI Shims (5.79 MiB Core Dist)  │
│  • libamda_cuda (crates/amda-cuda): 1032B LP64 cudaDeviceProp, zero-copy   │
│    USERPTR/Managed memory, stream capture, VMM, pools & nvcc fatbin ABI    │
│  • libamda_cublas (crates/amda-cublas): 128x128 MFMA/WMMA GEMM (224 TF/s), │
│    Wave64/Wave32 GEMV (3.1 TB/s), FP8 cublasLt & GQA FlashAttention-2      │
│  • libamda_nvml (crates/amda-nvml): KFD drm_render_minor & PCI BDF NVML    │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 4: Tiered JIT Compiler, AOT Bundles & Fusion (crates/amda-compiler)  │
│  • Fatbin unpacker (LZ4, DEFLATE/Zlib/Gzip, Zstd) & PTX parser/lowerer     │
│  • Embedded + external LZ4 .amda-aot multi-SKU HSACO bundles (aot.rs)      │
│  • Cross-Kernel & GEMM+Epilogue IR Fusion (fusion.rs) + MFMA/WMMA Tile/FA2 │
│  • Tier 0 (zero-LLVM): divergence + SGPR/VGPR regalloc -> GFX9/10/11/12 ISA│
│  • Tier 1 (Optimizing): AMDGPU SSA LLVM IR + optional Sidecar/host LLVM    │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 3: AMDGPU HSACO Binary & Metadata Layer (crates/amda-elf)            │
│  • ELF64 ET_DYN / EM_AMDGPU (224) builder & parser (.text, .rodata, .note) │
│  • 64-byte amdhsa_kernel_descriptor_t + MsgPack amdhsa.kernels codec       │
│  • Embedded .amda.ir section for portable JIT & virtual execution          │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 2: AMD-Native Core Execution Runtime (crates/amda-runtime)           │
│  • Slab VRAM allocator, VMM address/mapping registry, async memory pools   │
│  • Static graph activation lifetime aliasing & on-demand per-kernel JIT    │
│  • Batched single-doorbell AQL graphs (2.69 us/node) & in-graph GPU memops │
│  • Live Tier 0 -> Tier 1 code-object hot-swap & AMDA_TRACE=1 telemetry     │
│  • Auto-fusing ExecutionGraph (elementwise chains + GEMM+Bias/ReLU)        │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Direct Hardware Abstraction Layer (crates/amda-hal)               │
│  • 4096-pkt 64B HSA AQL rings (submit_aql_packets) & hardware SDMA rings   │
│  • Lock-free user-space AQL ring, KFD scratch backing & KfdGpuVaAllocator  │
│  • Live Linux /dev/kfd + DRM renderD*: 1:1 SVM USERPTR zero-copy, signals, │
│    interrupt-driven AMDKFD_IOC_WAIT_EVENTS & hardware signal timestamps    │
│  • Cross-platform Virtual AMD GPU (MockBackend) for RDNA2/3/3.5/4 & CDNA1–4│
└────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
               AMD GPUs (RDNA2/3/3.5/4 Wave32 & CDNA1/2/3/4 Wave64)
```

---

## 2. Core Differentiators & Design Pillars

1. **Cross-Boundary IR Fusion (`amda-compiler/src/fusion.rs` + `ExecutionGraph`)**
   - Flows forward register provenance through elementwise PTX kernels, pairs producer stores and consumer loads sharing an intermediate global buffer (`find_fusible_buffer_params`), merges parameter layouts (`pack_fused_kernargs`), bridges the value in an SSA register (`v_bridge`) guarded by `v_prod_wrote`, and compiles a single AQL dispatch packet — eliminating intermediate VRAM/HBM round-trips automatically inside `ExecutionGraph::instantiate_with_compiler` (including graphs captured via `cudaStreamBeginCapture` / `EndCapture`).
2. **Tiered JIT Compilation, Live Code-Object Hot-Swap, & Fast HSACO Cache Hydration**
   - **Tier 0 (`Tier0Fast`)**: Pure-Rust fixed-point divergence analysis (`Uniform` -> SGPR, `Divergent` -> VGPR), linear-scan register allocation, and direct AMDGPU binary ISA emission (`GFX9/10/11/12` `.text` + `.rodata` descriptor) without invoking LLVM.
   - **Tier 1 (`Tier1Optimizing`)**: Escalates hot kernels (`AMDA_PROMOTE_THRESHOLD`), large kernels, CDNA Wave64 warp-emulation kernels, and fused graph pipelines to SSA AMDGPU LLVM IR (`amdgcn-amd-amdhsa`), optionally invoking external `llc`/`ld.lld` when present on host (`AMDA_DISABLE_EXTERNAL_LLVM=1` overrides).
   - **Live Tier 0 -> Tier 1 Hot-Swap & Fast Cache Hydration**: Warm SHA-256 disk cache hits hydrate pre-built HSACO artifacts directly without re-parsing or re-lowering PTX, and hot kernels promoted at runtime seamlessly swap their loaded backend `CodeObjectId` / `KernelHandle` onto live streams while keeping prior dispatches safe.
3. **Hermetic Linux `/dev/kfd` + Interrupt-Driven AQL Execution (`amda-hal/src/kfd.rs`)**
   - Bypasses the multi-layer ROCm stack by opening `/dev/kfd` + `/dev/dri/renderD*` directly, allocating unified SVM GPUVM apertures (`KfdGpuVaAllocator`), patching `amdhsa_kernel_descriptor_t` entry offsets for loaded HSACOs, and ringing hardware AQL queue doorbells.
   - Maps coherent 64-byte `HsaSignalStruct` buffers and a lazy 32 KiB `KFD_SIGNAL_EVENT_LIMIT` event page across all GPUs (`AMDKFD_IOC_MAP_MEMORY_TO_GPU`), pairs a short user-space atomic spin with interrupt-driven `AMDKFD_IOC_WAIT_EVENTS` (48-byte Linux UAPI `KfdEventData` slices bounded by `AMDA_WATCHDOG_MS`), and reads 100 MHz GPU `start_ts`/`end_ts` realtime counters via `signal_timestamps_ns`.
4. **Built-In Correctness & Differential Oracle (`amda-runtime/src/diff.rs` + `amda diff`)**
   - Runs identical PTX modules & host fixtures across Wave32 RDNA (`gfx1100`), APU (`gfx1103`), and Wave64 CDNA (`gfx942`) virtual GPUs (or live hardware vs. `MockBackend`) and validates against CPU reference tolerances down to FP rounding noise.

---

## 3. Crate Dependency Graph

```text
amda-cublas (standalone C ABI; resolves host CUDA via dlsym / CudaDispatchTable)
     ▲
     │
amda-cli ──► amda-cuda ──► amda-runtime ──► amda-hal ──► amda-compiler ──► amda-elf
                                                ▲                            ▲
                                                └────── amda-nvml ───────────┘
```

- **`amda-elf`**: ELF64 `EM_AMDGPU` HSACO reader/writer, 64-byte `AmdhsaKernelDescriptor` (`.rodata`), MsgPack `.note` codec.
- **`amda-compiler`**: Uncompressed + LZ4/DEFLATE/Zstd fatbin unpacker, PTX parser/lowerer, Wave32-on-Wave64 legalization, cross-kernel IR fusion pass, CDNA MFMA + RDNA3/3.5/4 WMMA Tile & FlashAttention-2 emitters, LZ4 `.amda-aot` embedded/external HSACO bundle codec (`aot.rs`), Tier 0 native `GFX9/10/11/12` ISA emitter (including GFX12 96-bit `VFLAT`), Tier 1 LLVM IR emitter + optional Sidecar discovery, and fast-hydrating SHA-256 HSACO cache.
- **`amda-hal`**: `DeviceBackend` trait (including `register_userptr` zero-copy aliasing and `signal_timestamps_ns`), 64-byte AQL packet codecs/ring, complete Linux `/dev/kfd` backend (1:1 SVM `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR`, unified APU GTT discovery, multi-GPU coherent signals, and interrupt-driven `AMDKFD_IOC_WAIT_EVENTS`), and `MockBackend` supporting cooperative warp shuffle/vote/barrier simulation.
- **`amda-runtime`**: Caching slab allocator, zero-copy `USERPTR` registry, VMM reservation & mapping registry, async memory pools, streams, stream capture & graph exec updates, symbol globals, live Tier 0 -> Tier 1 code-object hot-swap, auto-fusing `ExecutionGraph`, differential oracle, `AMDA_TRACE=1`.
- **`amda-cuda`**: `libamda_cuda` Driver + Runtime + `nvcc` fatbin/variable registration C ABI (CUDA 12 `1032`-byte LP64 `cudaDeviceProp`, zero-copy `cudaHostAlloc` / `cudaHostRegister` / `cudaMallocManaged` + Driver `cuMemHost*`, stream capture, VMM `cuMemAddressReserve`/`cuMemMap`, `cudaMallocAsync`/`cudaFreeAsync`, `cudaMemcpy2D`, symbol globals).
- **`amda-cublas`**: `libamda_cublas` / `libcublasLt` BLAS C ABI (`cublasSgemm`, `cublasHgemm`, `cublasGemmEx`, strided & pointer-array batched GEMMs, `cublasLtMatmul`, and `amdaFlashAttentionF16`) backed by CDNA MFMA & RDNA3/3.5/4 WMMA Matrix-Core / FlashAttention-2 & portable PTX kernels — binding to host CUDA solely via `dlsym` or `register_cuda_dispatch`.
- **`amda-nvml`**: `libamda_nvml` NVML telemetry C ABI using pure sysfs KFD `drm_render_minor` topology (`discover_kfd_topology_devices`, never acquiring a `/dev/kfd` DRM VM) and real `PCI_SLOT_NAME` BDF resolution.
- **`amda-cli`**: CLI tool (`info`, `compile`, `bundle`, `demo`, `diff`, `bench`).

---

## 4. Milestone Status & Roadmap

- **M0 — Foundation & Stage 0 Toolchain Validation (Complete)**: Pure-Rust 8-crate stack, HSACO ELF64/MsgPack codec, LZ4 fatbin codec, Tier 0 native AMDGPU ISA + verifier, Tier 1 SSA LLVM IR + Stage 0 `opt`/`llc`/`ld.lld` verification, cross-kernel IR fusion (`fusion.rs`) + auto-fusing `ExecutionGraph`, `amda diff` & `amda bench`, and C99 Mini-LLM MVP (`examples/c_llama_mvp.c`).
- **M1 — Stage 1 Physical Silicon Bringup (Complete on Live MI325X `gfx942`)**: Exact multi-XCC CWSR/debugger/control-stack sizing (`compute_kfd_queue_sizes_from_props`), `nodes/<N>/gpu_id` + `mem_banks` 256 GiB HBM3E discovery, `KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE` AQL rings for CDNA3 `CPF`/`UTCL2` packet fetch, process-singleton `SharedKfdBackend`, interrupt-driven `AMDKFD_IOC_WAIT_EVENTS`, sysfs-decoupled NVML, and full Stage 1 + 26/26 live `/dev/kfd` integration verification (`4.77 µs` pre-baked AQL graph launch, `1.97x` fused elementwise GPU speedup, zero `amdgpu` page faults).
- **M2 — Binary Drop-In Parity, Hardware SDMA Engine, & `llama.cpp` GGUF Bringup (Complete on Live MI325X `gfx942`)**: Exact `1032`-byte LP64 `cudaDeviceProp`, GNU ELF `.symver` (`@@libcudart.so.12`, `@@libcublas.so.12`, `@@libcublasLt.so.12`), stream capture & CUDA 12 `cudaGraphInstantiate` / `cudaGraphExecUpdate`, static activation lifetime aliasing, Driver VMM (`cuMemAddressReserve`/`cuMemMap`), `cublasStrsmBatched` + `cublasLtMatmul`, hardware `KFD_IOC_QUEUE_TYPE_SDMA` DMA rings (`21.95 GB/s` H2D, `57.60 GB/s` zero-CPU-bounce D2D), KFD queue scratch backing (`AMDKFD_IOC_SET_SCRATCH_BACKING_VA`), pure-Rust LZ4/DEFLATE/Zlib/Gzip/Zstd fatbin unpacking, and **152/152** `ggml-cuda` fatbins verified running unmodified upstream `llama.cpp` (`Qwen2.5-7B-Instruct Q4_0` at **110.8 tok/s** and `Qwen2.5-0.5B-Instruct Q4_0` at **186.6 tok/s** with 100% greedy CPU parity).
- **M3a — Matrix-Core GEMM, FP8 `cublasLt`, `sm_80` Legalization, & Stock ROCm Baseline (Complete on Live MI300X/MI325X `gfx942`)**: Double-buffered CDNA MFMA Tile GEMM & FP8 (`E4M3`/`E5M2`) `cublasLt` module with scales and fused `BIAS`/`RELU`/`GELU` epilogues (**35.7 TFLOP/s** FP16, **36.2 TFLOP/s** FP8+`GELU_BIAS` in [tile.rs](../crates/amda-compiler/src/tile.rs)), LDS-tiled SIMT GEMM + warp-per-row GEMV ([fast_kernels.rs](../crates/amda-cublas/src/fast_kernels.rs)), `sm_80` `cp.async`/`ldmatrix`/`mma.sync` legalization ([legalize_sm80.rs](../crates/amda-compiler/src/ptx/legalize_sm80.rs)), hardware `dp4a` (`v_dot4c_i32_i8` / `v_dot4_u32_u8` / `v_dot4_i32_iu8`), 3+ stage elementwise chain fusion, asynchronous eager dispatch ([launch.rs](../crates/amda-runtime/src/launch.rs)), **1.68–1.79 TB/s** multi-XCD compute `DtoD`, and head-to-head `llama.cpp` benchmarking on MI300X (`Qwen2.5-7B Q4_0` at **987 tok/s** `pp128` / **1,787 tok/s** `pp512` / **146.2 tok/s** `tg128` — **50%** of stock ROCm `hipBLAS` with zero `/opt/rocm`).
- **M3b — `128×128` Vectorized MFMA, Wave64 GEMV, GQA FlashAttention-2, Batched AQL Graphs, & GEMM+Epilogue Fusion (Complete on Live MI300X `gfx942`)**: Vectorized `128×128×32` 4-wave & `64×64×32` MFMA tiles (**196.9 TFLOP/s** FP16, **87.1 TFLOP/s** FP8+`GELU_BIAS`), native Wave64 FP16/BF16 GEMV (**3.12 TB/s** HBM3), `amdaFlashAttentionF16` (**91.0 TFLOP/s** GQA prefill + `64 µs` split-KV decode in [attention.rs](../crates/amda-compiler/src/attention.rs)), single-doorbell `4096`-packet AQL graph dispatch (**`2.69 µs/node`** + in-graph GPU `DtoD`/`Memset`), automatic GEMM+`Bias`/`ReLU` CUDA Graph fusion (**120.6 TFLOP/s**), hardware `v_perm_b32`/`v_bfe`/DPP/`ds_swizzle_b32`, and `llama.cpp` `pp128` prefill **beating stock ROCm 7.2 `hipBLAS`** (**120.2%** on `Qwen2.5-7B Q4_0` at **2,392 tok/s**, **102.5%** on `0.5B` at **7,427 tok/s**) over bare `/dev/kfd`.
- **M4 — Zero-Allowlist Multi-SKU Distribution (`RDNA3/4` & `128 GB Strix Halo`) (Complete)**: Full multi-SKU ISA coverage across CDNA1–4 (`gfx908`/`90a`/`942`/`950`), RDNA2 (`gfx1030`), RDNA3/3.5 (`gfx1100`–`1103`, `gfx1150`, **`gfx1151` 128 GB Strix Halo**), and RDNA4 (`gfx1200`/`1201` including GFX12 96-bit `VFLAT`); RDNA3/3.5/4 Wave32 `WMMA` Matrix-Core Tile GEMM, FP8 `cublasLt`, & GQA FlashAttention-2 with zero spilling; true zero-copy `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` (`cudaHostAlloc`/`cudaHostRegister`/`cudaMallocManaged`, **`70.72 GB/s` / `6.02×` speedup**); and two-layer packaging ([package_release.sh](../scripts/package_release.sh)) delivering a **`5.79 MiB` Core Runtime** (`24` embedded multi-SKU LZ4 AOT HSACO modules = `288` kernels + `amda bundle`, **zero `/opt/rocm`**, **zero `llc`**) verified running `c_m4_unified_bench` (**223.6 TFLOP/s** `4096³` `Hgemm`, **100.1 TFLOP/s** FA2) and unmodified upstream `llama.cpp` (`56354d9`, **2,614.5 tok/s** `pp128` / **4,464.4 tok/s** `pp512` / **152.7 tok/s** `tg128` on `Qwen2.5-7B Q4_0`) with `AMDA_DISABLE_EXTERNAL_LLVM=1`.
- **Next (M5)**: Upstream Clang `.cu`/Tile frontend, Wave64 quantized PTX warp-packing, and 8× MI300X xGMI scaling (`M5`). See [ROADMAP.md](ROADMAP.md) for concrete deliverables and exit gates.
