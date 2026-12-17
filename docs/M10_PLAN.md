# M10 Plan — Unmodified PyTorch, Triton, & vLLM / SGLang Serving on 1× & 8× MI300X

> **Target Hardware:** `1× AMD Instinct MI300X` / `MI325X` & `8× MI300X OAM` (`gfx942`, Wave64, HBM3/HBM3E, 8× xGMI4)  
> **Primary Benchmark Targets:** **Stock ROCm 10.2** (same-GPU ITL/TPS, cold-start image footprint) & **NVIDIA CUDA 13.5** (TCO / tokens-per-dollar)  
> **Distribution Mode:** Zero-recompile Python wheel drop-in (`LD_LIBRARY_PATH` / `amda-run`, zero `/opt/rocm` userspace libraries)

---

## 1. Mission, Scope, & Milestone Split

With **M0–M9** and the **Post-M9 MoE / K-quant / Hybrid-Attention & Packaging** updates (`770d2c3`, `5de8056`) complete on live `1× MI325X`, `1× MI300X`, and `8× MI300X OAM`, AMDA already proves drop-in supremacy on C/C++ CUDA workloads (`llama.cpp`, custom `.cu`/PTX, `cublasLt`, `amda-nccl`). **M10** moves AMDA up the software stack to unmodified **upstream CUDA Python AI frameworks (`PyTorch`, `Triton`, `vLLM`, `SGLang`)** without requiring ROCm wheels or container images.

### Milestone Split: M9.5 vs. M10
- **M9.5 — Consumer / Workstation Multi-SKU Verification *(Community-Driven)***:
  - Live `/dev/kfd` validation and fixes for RDNA2 (`gfx1030`), RDNA3/3.5 APUs & dGPUs (`gfx1102`, `gfx1103`, `gfx1151`), and RDNA4 (`gfx1200`, `gfx1201`) are community-driven via PRs `#3`, `#4`, `#11`, `#13`, `#14` and issues `#1`, `#2`, `#6`, `#7`, `#12`.
  - Under AMDA's protected `main` policy, hardware-specific branches remain in Draft until a real hardware verification report confirms `cargo test --workspace` + live dispatch pass with zero kernel faults.
- **M10 — PyTorch, Triton, & vLLM / SGLang Serving Ecosystem *(Core Engineering Track)***:
  - Focused strictly on datacenter CDNA3 silicon (`1×` and `8× MI300X` / `MI325X` `gfx942`) where cloud testing is directly reproducible.
  - Goal: Run unmodified upstream CUDA 12.8 / 13.x PyTorch + Triton + vLLM/SGLang inference stacks over `/dev/kfd` inside `< 25 MiB` of AMDA drop-in shims (vs. `15–25 GB` ROCm containers), beating Stock ROCm 10.2 on TP=8 low-concurrency ITL (`>= 1.15×`), matching/beating high-batch FP8/BF16 serving throughput, and maintaining zero `dmesg` GPU faults.

### Explicit Non-Goals (M10)
- **No full `cuDNN` CNN/training framework parity**: Scope `libcudnn.so.9` strictly to SDPA / FlashAttention graph ops used by PyTorch/transformers, returning clean unsupported errors for legacy spatial conv plans.
- **No full math rewrites of `cuFFT`, `cuSPARSE`, or `cuSOLVER`**: Provide thin ELF-link-safe shims returning clean status codes only where `libtorch_cuda.so` hard-links DT_NEEDED entries at `import torch` time.
- **No multi-node InfiniBand/RoCE RDMA collectives**: Remains outside the Apache-2.0 Open Core boundary (see [OPEN_CORE.md](OPEN_CORE.md)).
- **No consumer RDNA tuning inside M10 sprints**: Wait for M9.5 hardware reports before optimizing RDNA3/4 serving paths.

---

## 2. Current Codebase Baseline & PyTorch/vLLM Gap Audit

### Verified Post-M9 Baseline (`5de8056` / `770d2c3`)
- **Exported Clean-Room C ABI Surface**:
  - [`crates/amda-cuda`](../crates/amda-cuda): `217` Driver + Runtime functions (`cu*`, `cuda*`, `__cudaRegister*`, CUDA 12/13 symbol versioning, zero-copy `USERPTR`, VMM, streams/events, graphs, P2P peer access).
  - [`crates/amda-cublas`](../crates/amda-cublas): `46` BLAS + `cublasLt` + native FlashAttention/GEMV functions (`834.1 TF/s` BF16, `1,488.5 TF/s` FP8 `4096³`, `264.9 TF/s` GQA FA2, `3.12 TB/s` GEMV).
  - [`crates/amda-nccl`](../crates/amda-nccl): `23` `libnccl.so.2` functions (`18.97 µs` 4 KiB AllReduce, `32.64 µs` 8× fused TP decode, `275.95 GB/s` 128 MiB busbw).
  - [`crates/amda-nvml`](../crates/amda-nvml): KFD sysfs topology + PCI BDF telemetry.
- **Compiler & Packaging**:
  - `42` embedded multi-SKU AOT HSACO modules (`5,984.6 KiB` LZ4) in [`core_builtin.amda-aot`](../crates/amda-compiler/assets/core_builtin.amda-aot).
  - `12.25–13.07 MiB` Core tarball / `7.02 MiB` `.deb` + signed GitHub Pages APT repository ([APT_REPOSITORY.md](APT_REPOSITORY.md)).
  - Verified M9 8× MI300X (`10.133 PF/s` FP8, `729.5 tok/s` 8× DP `Qwen3.8-27B`) and Post-M9 MI300X (`1.09×` `Qwen3.8-27B Q4_0` decode, `BIT_EXACT_MATCH`).

### Exact Gaps Blocking Upstream `PyTorch` → `Triton` → `vLLM` / `SGLang`

| Stage | Subsystem Missing / Incomplete | Why Upstream Framework Fails Today | Target M10 Sprint |
| --- | --- | --- | --- |
| **`ld.so` load (`import torch`)** | `libnvrtc.so.{12,13}`, `libcurand.so.10`, `libcudnn.so.9`, link-safe `libcusparse`/`libcusolver`/`libcufft` | `libtorch_cuda.so` fails `dlopen` on unresolved DT_NEEDED `.so` dependencies when `/opt/rocm` and CUDA libs are absent | M10a / M10b |
| **CUDA 13.5 binaries & runtime glue** | 1008-byte `CudaDeviceProp13`, `__cudaGetKernel`, `__cudaLaunchKernel{,_ptsz}`, `cudaGetDriverEntryPoint*`, `cudaLibrary*` | CUDA 13.5 binaries overwrite stack (`1032B -> 1008B`) or fail symbol lookup against `@libcudart.so.13` | M10a |
| **PyTorch `CUDACachingAllocator`** | `cuMemGetAllocationGranularity`, `cuMemSetAccess`, `cuMemRetainAllocationHandle`, `cudaMemPool*`, DMA-BUF IPC (`cudaIpc*` / `cuIpc*`) | Expandable segments (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) and multiprocess tensor sharing fail | M10a |
| **ATen `cublasLt` & `torch._scaled_mm`** | Row-major / strided-batched `cublasLt` transforms, FP8 per-tensor & per-token scale modes, `SILU` epilogue, ATen L1/L2 BLAS | Transformer Linear/FP8 layers reject unsupported matrix layouts or compute/scale modes | M10b |
| **PyTorch RNG & SDPA** | Clean-room Philox `libcurand.so.10`; SDPA backend routing in `libcudnn.so.9` | Tensor initialization/sampling/attention backend selection fails without `curand` / SDPA | M10b |
| **Triton PTX 8.4–9.x JIT (`torch.compile`)** | Triton-specific `mma.sync` FP8 (`m16n8k32.e4m3`), `wgmma` fallback/legalization, `cvt.rn.satfinite.e4m3x2.f32`, atomics/async barriers, Wave64 warp-pack | Triton compiles Python kernels directly to PTX `sm_80`/`sm_90` and loads via `cuModuleLoadDataEx` / `cuLibraryLoadData` | M10b |
| **Multi-Process `torch.distributed` / vLLM TP=8** | Multi-process `ncclGetUniqueId` / `ncclCommInitRank` over IPC + Unix/TCP rendezvous, `ncclCommInitRankConfig`, `ncclCommRegister`, DMA-BUF peer BO import | Current `amda-nccl` maps peer VRAM within a single OS process; `vLLM` / `torchrun` spawn 1 OS process per GPU | M10c |
| **vLLM / SGLang Serving Kernels & Graph Loop** | `reshape_and_cache`, `paged_attention_v1/v2` (FP16/BF16/FP8 KV), graph capture node completeness, MoE routed GEMV parity | Decode serving throughput & CUDA Graph capture stall if attention/KV or MoE kernels fall back to scalar PTX | M10c |

---

## 3. 4-Sprint Implementation Plan (`M10a` → `M10d`)

### Sprint M10a — CUDA 13.5 ABI, DMA-BUF Cross-Process IPC, `libnvrtc`, & PyTorch Allocator

**Target Crates:** `crates/amda-hal`, `crates/amda-runtime`, `crates/amda-cuda`, `crates/amda-compiler`, new `crates/amda-nvrtc`

1. **Full CUDA 13.5 Runtime & Driver Entry Parity (`crates/amda-cuda`)**:
   - Port the verified versioned `CudaDeviceProp13` (`1008` bytes, `@libcudart.so.13`) alongside preserved `1032`-byte `CudaDeviceProp` (`@@libcudart.so.12`). *(Ensure base symbol compatibility with `rust-lld --no-undefined-version` in `build.rs`.)*
   - Inspect real `libcudart.so.13` signatures/behavior cleanly via public CUDA 13 headers/documentation and implement verified `__cudaGetKernel`, `__cudaLaunchKernel`, `__cudaLaunchKernel_ptsz`, `cudaGetDriverEntryPoint`, `cudaGetDriverEntryPointByVersion`, and runtime `cudaLibrary{LoadData,Unload,GetKernel,GetModule}` wrapping existing `cuLibrary*` APIs.
   - Complete CUDA Graph runtime/driver parity used by PyTorch `torch.cuda.CUDAGraph`: `cudaStreamGetCaptureInfo_v2` / `v3`, `cudaThreadExchangeStreamCaptureMode`, `cudaGraphAddEventRecordNode`, `cudaGraphAddEventWaitNode`, `cudaGraphAddMemcpyNode`, `cudaGraphAddMemsetNode`, and full `cudaMemPool{Create,Destroy,SetAttribute,GetAttribute}`.

2. **KFD Cross-Process DMA-BUF IPC (`crates/amda-hal/src/kfd.rs`, `crates/amda-runtime/src/memory.rs`)**:
   - Implement Linux `AMDKFD_IOC_EXPORT_DMABUF` (handle -> fd) + `AMDKFD_IOC_IMPORT_DMABUF` (fd + gpu_id -> VA + handle) and `AMDKFD_IOC_IPC_EXPORT_HANDLE` / `AMDKFD_IOC_IPC_IMPORT_HANDLE` cleanly against Linux `kfd_ioctl.h` UAPI.
   - Wire into Driver/Runtime IPC APIs (`cuIpcGetMemHandle`, `cuIpcOpenMemHandle`, `cuIpcCloseMemHandle`, `cuIpcGetEventHandle`, `cuIpcOpenEventHandle`, `cudaIpcGetMemHandle`, `cudaIpcOpenMemHandle`, `cudaIpcCloseMemHandle`, `cudaIpcGetEventHandle`, `cudaIpcOpenEventHandle`) and VMM shareable handles (`cuMemExportToShareableHandle`, `cuMemImportFromShareableHandle`).
   - Support Unix domain socket fd passing (`SCM_RIGHTS`) helper in runtime/HAL so shareable DMA-BUF handles traverse sibling processes reliably without `CAP_SYS_PTRACE`.

3. **Expandable-Segment VMM Completion (`crates/amda-cuda/src/driver.rs`, `crates/amda-runtime/src/memory.rs`)**:
   - Implement exact `cuMemGetAllocationGranularity` (minimum + recommended 2 MiB GPUVM PDE alignment matching `GPUVM_PDE_SIZE`), `cuMemSetAccess`, `cuMemGetAccess`, `cuMemRetainAllocationHandle`, and `cuMemUnmap` partial range teardown without tearing down healthy neighboring mappings.
   - Verify PyTorch `expandable_segments:True` reservation/map/unmap sequences with deterministic `MockBackend` + live `/dev/kfd` tests.

4. **Clean-Room `libnvrtc.so.{12,13}` Crate (`crates/amda-nvrtc`)**:
   - Export `nvrtcVersion`, `nvrtcCreateProgram`, `nvrtcDestroyProgram`, `nvrtcCompileProgram`, `nvrtcGetPTXSize`, `nvrtcGetPTX`, `nvrtcGetCUBINSize`, `nvrtcGetCUBIN`, `nvrtcGetProgramLogSize`, `nvrtcGetProgramLog`, `nvrtcAddNameExpression`, `nvrtcGetLoweredName`, and `nvrtcGetErrorString`.
   - Backed by `amda-compiler`'s zero-`nvcc` upstream Clang frontend (`clang.rs`, `--mode=ptx` for `nvrtcGetPTX` or `--mode=amdgpu` ELF for `nvrtcGetCUBIN`), inheriting embedded clean-room device headers ([amda_cuda_device.h](../crates/amda-cuda/include/amda_cuda_device.h)) + SHA-256 caching.

**M10a Verification Gate:**
- `MockBackend` + GitHub Actions CI passes all new IPC/VMM/`CUDAGraph`/`CudaDeviceProp13`/`amda-nvrtc` tests.
- Smoke test `nvrtcCompileProgram` + `cuLibraryLoadData` + cross-process `fork()`/`socketpair` DMA-BUF `cudaIpcOpenMemHandle` roundtrip on single DevCloud MI300X (`delta=0` `dmesg` faults).

---

### Sprint M10b — PyTorch ATen BLAS/FP8, Companion Shims, & Triton PTX Pipeline

**Target Crates:** `crates/amda-cublas`, `crates/amda-compiler`, companion shim crates/packaging scripts (`libcurand.so.10`, `libcudnn.so.9`, link stubs)

1. **`cublasLt` & ATen BLAS Expansion (`crates/amda-cublas/src/lib.rs`)**:
   - Handle row-major (`CUBLASLT_ORDER_ROW`) + column-major descriptor transforms cleanly via transpose swaps (`A @ B = (B^T @ A^T)^T`) instead of rejecting non-col layouts.
   - Support PyTorch `torch._scaled_mm` FP8 modes (`E4M3 × E4M3 -> F16/BF16/F32`, scalar & rowwise/blockwise `A_SCALE_POINTER` / `B_SCALE_POINTER`, `SILU` / `GELU` / `BIAS` epilogues) directly onto AMDA's `8-wave` `.s` `SIA3` microkernels (`cdna3_asm_gemm.rs` / `tile_m8.rs`).
   - Add missing ATen Level 1/2/3 BLAS calls actually invoked by PyTorch eager/serving (`cublasDgemm_v2`, `cublasSaxpy_v2`, `cublasDaxpy_v2`, `cublasSscal_v2`, `cublasSdot_v2`, `cublasSnrm2_v2`, `cublasSgemmBatched`, `cublasCgemm3m` / error-clean complex fallback if needed).

2. **Clean-Room Inference Companion Shims (`< 1 MiB` total footprint)**:
   - **`amda-curand` (`libcurand.so.10`)**: Clean-room `curandCreateGenerator`, `curandSetPseudoRandomGeneratorSeed`, `curandSetStream`, `curandGenerate`, `curandGenerateUniform`, `curandGenerateNormal` powered by deterministic Tier 0/Tier 1 Philox-4x32-10 GPU kernels (no cuRAND source/headers).
   - **`amda-cudnn-sdpa` (`libcudnn.so.9`)**: Minimal clean-room cuDNN frontend/graph descriptor subset routing scaled dot-product attention (`F16`/`BF16`, causal/padding masks) straight to AMDA's `264.9 TF/s` `amdaFlashAttention*` kernels; returns `CUDNN_STATUS_NOT_SUPPORTED` cleanly for unsupported conv plans so PyTorch SDPA falls back deterministically to FlashAttention/math backends.
   - **Link-safe ELF resolution stubs**: Tiny clean-room stubs (`libcusparse.so.12`, `libcusolver.so.11`, `libcufft.so.11`) exporting versioned ABI error-return symbols so unmodified `libtorch_cuda.so` loads with `dlopen` cleanly without `/opt/rocm` or `/usr/local/cuda`.

3. **Triton PTX 8.4–9.x Lowering Hardening (`crates/amda-compiler`)**:
   - Capture real Triton-generated PTX modules (`matmul`, `fused_softmax`, `rms_norm`, `rotary_emb`, `flash_attention`, `fp8_gemm`, `moe_align_block_size`, `fused_moe`) and add regression tests in `crates/amda-compiler/tests/isa_verify.rs`.
   - Harden missing/edge PTX instructions emitted by Triton (`sm_80`–`sm_90a`):
     - `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` & `.e5m2` FP8 matrix core lowering onto `gfx942` `v_mfma_f32_16x16x32_fp8_fp8` (with OCP ↔ FNUZ conversion).
     - `cvt.rn.satfinite.{e4m3x2,e5m2x2}.f32`, `cvt.f16x2.f32`, multi-vector `ld.global.v4.b32` / `st.global.v4.b32`, `cp.async.commit_group`/`wait_group N` exact in-flight tracking, `red.global.add.{f32,f16,bf16}`, `atom.shared.{cas,exch,add}`, `bar.sync`, and `shfl.sync.bfly.b32`.
     - Legalize common Hopper Triton `wgmma` / async proxy barriers gracefully or emit explicit diagnostic escalation when Hopper-exclusive inline PTX cannot execute on `sm_80` targets, encouraging Triton `TRITON_PTX_VERSION` / `sm_80` lowering where needed.
   - Ensure Triton 1-warp kernels (`block=[32,1,1]`) automatically leverage Wave64 `2×32 → 64` warp-packing (`__amda_wp64`) and persist compiled HSACOs cleanly in SHA-256 disk cache so warm `torch.compile` reloads take `< 25 µs`.

**M10b Verification Gate:**
- `LD_LIBRARY_PATH=dist/lib amda-run python3 -c "import torch; ..."` succeeds on unmodified upstream CUDA `PyTorch` wheel with zero `/opt/rocm` and zero NVIDIA libs.
- Upstream PyTorch E2E suite: BF16/FP8 matmul (`torch.matmul`, `torch._scaled_mm`), SDPA attention, `torch.cuda.CUDAGraph` capture/replay, and upstream **Triton** `matmul` + `softmax` + `flash_attn` kernels match CPU FP tolerances cleanly on DevCloud `1× MI300X`.

---

### Sprint M10c — Multi-Process `amda-nccl` & vLLM / SGLang Serving Fusion

**Target Crates:** `crates/amda-nccl`, `crates/amda-hal`, `crates/amda-runtime`, `crates/amda-compiler`

1. **Multi-Process Intra-Node `amda-nccl` (`crates/amda-nccl/src/lib.rs`)**:
   - Upgrade `ncclGetUniqueId` + `ncclCommInitRank` from single-process thread rendezvous to full **cross-process** intra-node rendezvous over abstract Unix domain sockets / loopback TCP keyed by `ncclUniqueId`:
     - Rank `0..nranks-1` exchange `(pid, device_index, bus_id, event_sync_handle)` on communicator init.
     - On every shared buffer allocation (`ncclMemAlloc` / `ncclCommRegister`) and dynamically cached collective buffer pointer exchange, ranks swap **KFD DMA-BUF IPC handles** (`AMDKFD_IOC_EXPORT_DMABUF` / `SCM_RIGHTS` over Unix socket) and map peer HBM/VRAM directly into each rank's GPUVM via `AMDKFD_IOC_IMPORT_DMABUF` + `AMDKFD_IOC_MAP_MEMORY_TO_GPU`!
   - Keep **AMDA's M9 zero-spill xGMI4 One-Shot (`<= 2 MiB`) and Two-Shot (`> 2 MiB`) kernels** ([nccl_xgmi.rs](../crates/amda-compiler/src/nccl_xgmi.rs)) active for multi-process collectives, including cache invalidation cleanly when VMM/IPC pointers change.
   - Add missing NCCL 2.21+ APIs used by PyTorch `ProcessGroupNCCL` & vLLM `pynccl`: `ncclCommInitRankConfig`, `ncclCommSplit`, `ncclCommRegister`, `ncclCommDeregister`, `ncclMemAlloc`, `ncclMemFree`, `ncclCommWindowRegister`, plus non-blocking init (`config.blocking = 0` + `ncclCommGetAsyncError`).

2. **vLLM / SGLang PagedAttention, Graph Capture, & Residual MI300X Gaps**:
   - Intercept/accelerate `vllm._C` PagedAttention (`reshape_and_cache`, `paged_attention_v1/v2` for FP16, BF16, and FP8 E4M3 KV caches) and SGLang FlashInfer/Triton decode patterns into `amdaFlashAttentionPaged` ([attention.rs](../crates/amda-compiler/src/attention.rs)) or native Wave64 kernels where beneficial.
   - Extend `ExecutionGraph` in-graph **4→1 TP decode fusion** (`ncclAllReduce` + `ResidualAdd` + `RMSNorm`, verified at `32.64 µs` vs. Stock ROCm RCCL `196.2 µs` in M9) to PyTorch/vLLM CUDA Graph captured decode loops (`CustomAllReduce` or `pynccl` graph capture).
   - Close remaining MI300X `llama.cpp` gaps from `770d2c3`: optimize `Qwen4-35B-A3B` MoE routed dispatch (`0.81×–0.85× -> >= 1.00×` vs. Stock ROCm 10.2) and `UD-Q4_K_M` `tg128` (`0.93× -> >= 1.00×`) via multi-row Wave64 MMVQ/MMQ batching + kernel occupancy tuning, and verify unmodified CUDA 13.5 prebuilt `llama.cpp` archives load and pass cleanly.

**M10c Verification Gate:**
- `torchrun --nproc_per_node=8` passes `torch.distributed.all_reduce`, `all_gather`, `reduce_scatter` parity & latency checks on `8× MI300X` across independent OS processes (`<= 25 µs` 4 KiB AllReduce, `>= 275 GB/s` 128 MiB busbw).
- Multi-process `vLLM` / `SGLang` serves TP=1 (on `1× MI300X`) and TP=8 (on `8× MI300X`) cleanly with greedy/API parity.

---

### Sprint M10d — 8× MI300X Serving Benchmarks, Burn-In Soak, & Packaging Release

1. **Head-to-Head Serving Benchmarks vs. Stock ROCm 10.2 (`vLLM` + `PyTorch`)**:
   - Benchmark identical model weights (`Qwen3.8-27B` BF16/FP8, `Qwen4-35B-A3B`, `Llama-3.3-70B` FP8 / BF16 TP=8) on `1×` and `8× MI300X OAM`:
     - **Low-concurrency TP=8 ITL (`batch = 1..8`)**: showcase AMDA's sub-20 µs xGMI4 AllReduce + `< 5 µs` single-doorbell AQL graph replay advantage vs. Stock ROCm 10.2 `RCCL` (`180 µs`) + `HIP` graph dispatch.
     - **High-batch prefill & continuous batching TTFT / output tok/s**: measure `vllm bench serve` under Poisson request arrival at batch sizes `1, 8, 32, 128`.
     - **Cold-start container TCO metric**: measure image pull + `import torch` -> first generated token latency (`< 25 MiB` AMDA Core + wheels vs. `15–25 GB` ROCm container).
2. **25-Round Multi-Process Stability & Zero-Fault Soak**:
   - Mixed `PyTorch` + `Triton` + `vLLM` concurrent serving + `c_m8_bench` / `c_m9_nccl_bench` + `llama.cpp` regression suite, confirming **`delta = 0` `dmesg` GPU/KFD faults** and **0 silent numeric mismatches**.
3. **Packaging & Release (`CalVer`)**:
   - Package all shims (`libcuda.so.1`, `libcudart.so.{12,13}`, `libcublas*.so.{12,13}`, `libnccl.so.2`, `libnvrtc.so.{12,13}`, `libcurand.so.10`, `libcudnn.so.9`, `libnvidia-ml.so.1`, link stubs, embedded AOT bundle, `amda` CLI) within `< 25 MiB` compressed tarball & `< 15 MiB` `.deb`, publish signed APT repository update, and record hardware report under `docs/hardware_reports/`.

---

## 4. Quantitative Exit Gates (M10 Complete)

| Gate | Target Metric | Baseline (`Stock ROCm 10.2` / Legacy) | Source / Measurement |
| --- | --- | --- | --- |
| **Unmodified Wheel Loading** | `BAD_LDD=0`, zero `/opt/rocm`, zero NVIDIA `.so`s | `15–25 GB` ROCm install | `ldd` audit + clean `env` `import torch, triton, vllm` |
| **PyTorch Eager + FP8 + Triton** | **100% pass** (BF16/FP8 matmul, SDPA, `CUDAGraph`, Triton matmul/softmax/FA) | Functional parity | Live `1× MI300X` PyTorch/Triton verification suite |
| **Multi-Process `torchrun` (TP=8)** | `4 KiB AllReduce <= 25 µs`; `128 MiB busbw >= 275 GB/s` | ROCm 10.2 `RCCL` `~180 µs` / `269 GB/s` | 8-process `torch.distributed` microbench on `8× MI300X` |
| **`vLLM` TP=8 Low-Concurrency ITL (`bs=1..8`)** | **`>= 1.15×`** faster tokens/s vs. Stock ROCm 10.2 `vLLM` | Stock ROCm 10.2 `vLLM` | `vllm bench throughput` / `serve` on `70B` BF16/FP8 |
| **`vLLM` High-Batch Throughput (`bs=32..128`)** | **`>= 0.98×`** throughput vs. Stock ROCm 10.2 | Stock ROCm 10.2 `vLLM` | Same `8× MI300X` node, identical model & prompt length |
| **M8/M9/Post-M9 Zero Regression** | `0` regression on `llama.cpp`, `c_m8_bench`, `c_m9_nccl_bench`; close `Qwen4-35B-A3B` & `UD-Q4_K_M` to `>= 1.00×` | Verified `M8.8`/`M9`/`770d2c3` baselines | Automated regression harness on MI300X |
| **Runtime Bundle Size & Kernel Hygiene** | **`< 25 MiB`** tarball; **`delta = 0`** `dmesg` GPU/KFD faults | `< 25 MiB` budget | Package build + before/after `dmesg` diff |

---

## 5. Technical Risks & Mitigations

| Risk | Why It Could Stall M10 | Concrete Mitigation |
| --- | --- | --- |
| **Triton emitting Hopper-only `wgmma` / async proxy PTX** | Triton 3.x targets `sm_90a` when querying compute capability `>= 9.0` | Keep `major=8, minor=0` in `cudaGetDeviceProperties` (`sm_80` Ampere profile) so Triton selects well-tested `mma.sync` + `cp.async` + `ldmatrix` pipelines; add explicit PTX error checks for unexpected `sm_90a` ops |
| **Multi-process KFD DMA-BUF IPC permissions / IOMMU mapping** | Some VM/kernel configs restrict cross-process KFD handles vs. bare metal | Support both `AMDKFD_IOC_EXPORT_DMABUF`/`IMPORT_DMABUF` (fd passed via `SCM_RIGHTS`) and KFD IPC handle fallback, verified early in M10a on DevCloud VF + Hot Aisle bare metal |
| **`libtorch_cuda.so` querying undocumented `libcudart.so.13` / `cublasLt` internals** | PyTorch wheels statically/dynamically resolve specific internal symbols per CUDA minor version | Run exact `nm -uD` ELF dependency audit on target PyTorch 2.x CUDA 12.8 & 13.x wheels during M10a Day 1 before writing shims |
| **Regressing working CDNA3 paths (`gfx942`)** | Expanding C ABI surface / PTX lowering could alter existing MI300X AQL/GEMM hot paths | Keep `c_m8_bench`, `c_m9_nccl_bench`, `llama.cpp` parity, and `cargo test --workspace` CI mandatory on every PR; isolate untested RDNA/APU work in M9.5 Draft PRs |
| **Cloud GPU cost burn on 8× MI300X (`~$16–$27/hr`)** | Debugging Python/linker issues directly on 8× nodes wastes budget | Build M10a/M10b on macOS `MockBackend` + single `1× MI300X` DevCloud VM (`~$1.99/hr`), reserving `8× MI300X` strictly for M10c multi-process integration and M10d benchmark sprints |
