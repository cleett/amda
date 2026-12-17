# M10 Plan — Unmodified PyTorch, Triton, & vLLM / SGLang Serving on 1× & 8× MI300X

> **Target Hardware:** `1× AMD Instinct MI300X` / `MI325X` & `8× MI300X OAM` (`gfx942`, Wave64, HBM3/HBM3E, 8× xGMI4)  
> **Primary Benchmark Targets:** **Stock ROCm 10.2** (same-GPU median/p99 ITL `ms/tok`, high-batch throughput, cold-start image footprint) & **NVIDIA CUDA 13.5** (TCO / tokens-per-dollar)  
> **Distribution Mode:** Zero-recompile upstream Python wheels (`amda python-setup` overlay / `--no-deps` + `amda-run`, zero `/opt/rocm` userspace libraries)

---

## 1. Mission, Scope, & Milestone Split

With **M0–M9** and the **Post-M9 MoE / K-quant / Hybrid-Attention & Packaging** updates (`770d2c3`, `5de8056`) complete on live `1× MI325X`, `1× MI300X`, and `8× MI300X OAM`, AMDA already proves drop-in supremacy on C/C++ CUDA workloads (`llama.cpp`, custom `.cu`/PTX, `cublasLt`, `amda-nccl`). **M10** moves AMDA up the software stack to unmodified **upstream CUDA Python AI frameworks (`PyTorch`, `Triton`, `vLLM`, `SGLang`)** without requiring ROCm wheels or multi-gigabyte container images.

### Milestone Split: M9.5 vs. M10
- **M9.5 — Consumer / Workstation Multi-SKU Verification *(Community-Driven)***:
  - Live `/dev/kfd` validation and fixes for RDNA2 (`gfx1030`), RDNA3/3.5 APUs & dGPUs (`gfx1102`, `gfx1103`, `gfx1151`), and RDNA4 (`gfx1200`, `gfx1201`) are community-driven via PRs `#3`, `#4`, `#11`, `#13`, `#14` and issues `#1`, `#2`, `#6`, `#7`, `#12`.
  - Under AMDA's protected `main` policy, hardware-specific branches remain in Draft until a real hardware verification report confirms `cargo test --workspace` + live dispatch pass with zero kernel faults.
- **M10 — PyTorch, Triton, & vLLM / SGLang Serving Ecosystem *(Core Engineering Track)***:
  - Focused strictly on datacenter CDNA3 silicon (`1×` and `8× MI300X` / `MI325X` `gfx942`) where cloud testing is directly reproducible.
  - Goal: Run upstream CUDA 12.8 / 13.x `PyTorch` + `Triton` + `vLLM`/`SGLang` inference stacks over `/dev/kfd` inside `< 25 MiB` of AMDA drop-in shims (`< 15 MiB` `.deb`, vs. `15–25 GB` ROCm containers), beating Stock ROCm 10.2 `vLLM` (with its default `CustomAllReduce` enabled) on TP=8 low-concurrency median ITL (`<= 0.95×` `ms/tok` / `>= 1.05×` decode `tok/s`, and `>= 1.25×` vs. RCCL-only), matching/beating high-batch FP8/BF16 serving throughput (`>= 0.98×`), and maintaining zero `dmesg` GPU faults.

### Explicit Non-Goals (M10)
- **No full `cuDNN` CNN/training framework parity**: Scope `libcudnn.so.9` strictly to SDPA / FlashAttention graph ops used by PyTorch/transformers, returning clean unsupported errors for legacy spatial conv plans.
- **No full math rewrites of `cuFFT`, `cuSPARSE`, `cuSPARSELt`, or `cuSOLVER`**: Provide thin ELF-link-safe shims returning clean status codes only where `libtorch_cuda.so` hard-links `DT_NEEDED` entries at `import torch` time.
- **No multi-node InfiniBand/RoCE RDMA collectives**: Remains outside the Apache-2.0 Open Core boundary (see [OPEN_CORE.md](OPEN_CORE.md)).
- **No consumer RDNA tuning inside M10 sprints**: Wait for M9.5 hardware reports before optimizing RDNA3/4 serving paths.

---

## 2. Current Codebase Baseline & PyTorch/vLLM Gap Audit

### Verified Post-M9 Baseline (`5de8056` / `770d2c3`)
- **Exported Clean-Room C ABI Surface**:
  - [`crates/amda-cuda`](../crates/amda-cuda): `217` committed Driver + Runtime functions (`cu*`, `cuda*`, `__cudaRegister*`, CUDA 12/13 symbol versioning, zero-copy `USERPTR`, base `64 KiB` VMM including `cuMemGetAllocationGranularity`/`cuMemSetAccess`, streams/events, graphs, P2P peer access; versioned `1008`-byte `CudaDeviceProp13` staged in PR `#14`).
  - [`crates/amda-cublas`](../crates/amda-cublas): `46` BLAS + `cublasLt` + native FlashAttention/GEMV functions (`834.1 TF/s` BF16, `1,488.5 TF/s` FP8 `4096³`, `264.9 TF/s` GQA FA2, `3.12 TB/s` GEMV).
  - [`crates/amda-nccl`](../crates/amda-nccl): `23` `libnccl.so.2` functions (`18.97 µs` 4 KiB AllReduce, `32.64 µs` 8× fused TP decode, `275.95 GB/s` 128 MiB single-process busbw).
  - [`crates/amda-nvml`](../crates/amda-nvml): `17` `libnvidia-ml.so.1` functions covering KFD sysfs device count, memory, utilization, temperature, UUID, and PCI BDF telemetry.
- **Compiler & Packaging**:
  - `42` embedded multi-SKU AOT HSACO modules (`5,984.6 KiB` LZ4) in [`core_builtin.amda-aot`](../crates/amda-compiler/assets/core_builtin.amda-aot) + lazy per-kernel PTX compilation and `FATBIN_KIND_PTX` (`kind = 1`) extraction independent of fatbin `arch_code` ([fatbin.rs](../crates/amda-compiler/src/fatbin.rs)).
  - `12.25–13.07 MiB` Core tarball / `7.02 MiB` `.deb` + signed GitHub Pages APT repository ([APT_REPOSITORY.md](APT_REPOSITORY.md)).
  - Verified M9 8× MI300X (`10.133 PF/s` FP8, `729.5 tok/s` 8× DP `Qwen3.8-27B`) and Post-M9 MI300X (`1.09×` `Qwen3.8-27B Q4_0` decode, `BIT_EXACT_MATCH`).

### Exact Gaps Blocking Upstream `PyTorch` → `Triton` → `vLLM` / `SGLang`

| Stage | Subsystem Missing / Incomplete | Why Upstream Framework Fails Today | Target M10 Sprint |
| --- | --- | --- | --- |
| **PyPI preload & `ld.so` closure (`import torch`)** | `torch/__init__.py` `_preload_cuda_deps()` override; `libnvrtc.so.{12,13}`, `libnvrtc-builtins.so`, `libcurand.so.10`, `libcudnn.so.9`, link-safe `libcusparse.so.12`, `libcusparseLt.so.0`, `libcusolver.so.11`, `libcufft.so.11`, `libnvJitLink.so.{12,13}`, `libcufile.so.0`, `libcupti.so.12`, `libnvToolsExt.so.1` | `_preload_cuda_deps()` loads `site-packages/nvidia/*/lib/*.so.*` via `ctypes.CDLL(abs_path, RTLD_GLOBAL)` (bypassing `LD_LIBRARY_PATH`), and `libtorch_cuda.so` fails `dlopen` if any `DT_NEEDED` `.so` is absent | M10a / M10b |
| **Compute capability & `pynvml` discovery** | Report `8.9` (`sm_89` Ada) default + `AMDA_CUDA_ARCH=80\|89\|90`; `nvmlDeviceGetCudaComputeCapability`, `nvmlSystemGetDriverVersion`, `nvmlSystemGetCudaDriverVersion_v2`, `nvmlDeviceGetMinorNumber`, `nvmlDeviceGetP2PStatus`, `nvmlDeviceGetMemoryInfo_v2` | Current hardcoded `8.0` (`sm_80`) blocks PyTorch `torch._scaled_mm`, Triton FP8 `mma.sync`, and vLLM FP8; vLLM `NvmlCudaPlatform` queries `pynvml` before initializing PyTorch CUDA | M10a |
| **CUDA 13.5 binaries & runtime glue** | Merge/build on PR `#14` (`1008`-byte `CudaDeviceProp13`), `__cudaGetKernel`, `__cudaLaunchKernel{,_ptsz}`, `cudaGetDriverEntryPoint*`, `cudaLibrary*` | CUDA 13.5 binaries overwrite stack (`1032B -> 1008B`) or fail symbol lookup against `@libcudart.so.13` | M10a |
| **ATen & C++ extension fatbin PTX coverage** | Day-1 fatbin PTX audit of `libtorch_cuda.so` & `vllm._C`; ATen/CUB `compute_90`/`compute_120` PTX lowering (elementwise, reductions, scan/sort, indexing); fallback for SASS-only C++ extensions | Official PyTorch wheels embed `+PTX` only for the highest `TORCH_CUDA_ARCH_LIST` target (`9.0+PTX` / `12.0+PTX`), and third-party C++ wheels (`vllm._C`, `flash-attn`) may omit PTX entirely unless routed to Triton/PyTorch or built with `+PTX` | M10a / M10b / M10c |
| **PyTorch `CUDACachingAllocator` & IPC** | Extend `cuMemGetAllocationGranularity` (`2 MiB` `GPUVM_PDE_SIZE` recommended) & `cuMemCreate` for POSIX FD handles; add `cuMemGetAccess`, `cuMemRetainAllocationHandle`, partial `cuMemUnmap`, `cudaMemPool*`, mainline KFD DMA-BUF `cudaIpc*` / `cuIpc*` | Expandable segments (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) and multiprocess tensor sharing fail without partial VMM unmap, mempool attributes, and DMA-BUF IPC | M10a |
| **ATen `cublasLt` & `torch._scaled_mm`** | Row-major / strided-batched `cublasLt` transforms, FP8 per-tensor & rowwise/blockwise scale modes, `SILU`/`GELU` epilogues, ATen L1/L2 BLAS | Transformer Linear/FP8 layers reject unsupported matrix layouts or compute/scale modes | M10b |
| **PyTorch RNG & SDPA** | Clean-room Philox `libcurand.so.10`; SDPA backend routing in `libcudnn.so.9` | Tensor initialization/sampling/attention backend selection fails without `curand` / SDPA | M10b |
| **Triton PTX 8.4–9.x JIT (`torch.compile`)** | Triton-specific `mma.sync` FP8 (`m16n8k32.e4m3`), `cvt.rn.satfinite.e4m3x2.f32`, atomics/async barriers, Wave64 warp-pack | Triton compiles Python kernels directly to PTX (`sm_89` when reporting `8.9`) and loads via `cuModuleLoadDataEx` / `cuLibraryLoadData` | M10b |
| **Multi-Process `torch.distributed` / vLLM TP=8** | Multi-process `ncclGetUniqueId` / `ncclCommInitRank` over Unix/TCP rendezvous, `ncclCommInitRankConfig`, `ncclCommRegister`, DMA-BUF peer BO import | Current `amda-nccl` maps peer VRAM within a single OS process; `vLLM` / `torchrun` spawn 1 OS process per GPU | M10c |
| **vLLM V1 `TRITON_ATTN` & Serving Graph Loop** | vLLM V1 `TRITON_ATTN` (`vllm.v1.attention.backends.triton_attn`) + KV cache ops, `vllm._C` custom op routing (`rms_norm`, `rotary_embedding`, `silu_and_mul`), TP decode graph fusion | vLLM V1 defaults on CUDA to CUTLASS SASS extensions (`vllm-flash-attn` / `FlashInfer`); pinning `VLLM_ATTENTION_BACKEND=TRITON_ATTN` routes paged attention cleanly through AMDA's Triton pipeline | M10c |

---

## 3. 4-Sprint Implementation Plan (`M10a` → `M10d`)

> **Dependency Order & Estimated Schedule (`~4.5–6 weeks` total, strictly sequential gates):**  
> `M10a` *(~1–1.5 wks: Wheel Audit, `8.9` Capability/NVML, CUDA 13.5, DMA-BUF IPC, VMM, `libnvrtc`)*  
> `  └─► M10b` *(~1.5–2 wks: `amda python-setup`, Companion Shims, ATen BLAS/FP8, ATen + Triton PTX Lowering)*  
> `        └─► M10c` *(~1.5 wks: Multi-Process DMA-BUF `amda-nccl`, vLLM V1 `TRITON_ATTN`, MoE/K-Quant Parity)*  
> `              └─► M10d` *(~0.5–1 wk: `8× MI300X` Serving Benchmarks vs. Stock ROCm 10.2, 25-Round Soak, Release)*

### Sprint M10a — Wheel Audit, `sm_89` / `amda-nvml`, CUDA 13.5 ABI, DMA-BUF IPC, VMM, & `libnvrtc`

**Target Crates:** `crates/amda-hal`, `crates/amda-runtime`, `crates/amda-cuda`, `crates/amda-nvml`, `crates/amda-compiler`, `crates/amda-cli`, new `crates/amda-nvrtc`

1. **Day-1 Upstream Wheel ELF & Fatbin Audit + `amda python-setup` (`crates/amda-cli`)**:
   - Inspect target upstream PyTorch 2.x (`cu128` / `cu130`), Triton, and `vLLM` Linux wheels via `readelf -d`, `nm -uD`, and AMDA's fatbin scanner:
     - Produce the exact frozen list of `DT_NEEDED` SONAMEs and undefined versioned symbols required by `libtorch_cuda.so`, `libtorch_python.so`, and `vllm._C`.
     - Verify `FATBIN_KIND_PTX` (`kind = 1`) presence and `.version` / `.target` (`compute_90` / `compute_120`) across every fatbin in `libtorch_cuda.so` and `vllm._C`, confirming lazy per-kernel compilation never eagerly compiles `1.5 GB` `libtorch_cuda.so` at `dlopen` time.
   - Implement `amda python-setup [--venv PATH]` (and `pip install --no-deps` helper docs) to replace/symlink `site-packages/nvidia/*/lib/lib*.so*` to AMDA's `/opt/amda/lib` shims so `torch/__init__.py` `_preload_cuda_deps()` (`ctypes.CDLL` by absolute path) loads AMDA instead of bundled NVIDIA libraries.

2. **`sm_89` Capability Profile, `amda-nvml` Platform Parity, & CUDA 13.5 Glue (`crates/amda-cuda`, `crates/amda-nvml`)**:
   - Update reported compute capability from `8.0` to **`8.9` (`sm_89` Ada)** by default across `cudaGetDeviceProperties`, `cuDeviceGetAttribute`, and NVML, with `AMDA_CUDA_ARCH=80|89|90` env override (allowing `90` if a specific PyTorch build gates rowwise `torch._scaled_mm` on `>= 9.0`).
   - Expand `crates/amda-nvml` (`17 -> 23+` exports) with the `pynvml` calls invoked by vLLM `NvmlCudaPlatform` and PyTorch: `nvmlDeviceGetCudaComputeCapability`, `nvmlSystemGetDriverVersion`, `nvmlSystemGetCudaDriverVersion_v2`, `nvmlDeviceGetMinorNumber`, `nvmlDeviceGetP2PStatus`, and `nvmlDeviceGetMemoryInfo_v2`.
   - Build directly on PR `#14`'s versioned `CudaDeviceProp13` (`1008` bytes, `@libcudart.so.13`) alongside `1032`-byte `CudaDeviceProp` (`@@libcudart.so.12`) so CUDA 13 struct work is not duplicated, and implement verified `__cudaGetKernel`, `__cudaLaunchKernel`, `__cudaLaunchKernel_ptsz`, `cudaGetDriverEntryPoint`, `cudaGetDriverEntryPointByVersion`, and `cudaLibrary{LoadData,Unload,GetKernel,GetModule}` against public CUDA 13 headers.
   - Complete CUDA Graph runtime/driver parity used by PyTorch `torch.cuda.CUDAGraph`: `cudaStreamGetCaptureInfo_v2` / `v3`, `cudaThreadExchangeStreamCaptureMode`, `cudaGraphAddEventRecordNode`, `cudaGraphAddEventWaitNode`, `cudaGraphAddMemcpyNode`, `cudaGraphAddMemsetNode`, and `cudaMemPool{Create,Destroy,SetAttribute,GetAttribute}`.

3. **Mainline KFD Cross-Process DMA-BUF IPC (`crates/amda-hal/src/kfd.rs`, `crates/amda-runtime/src/memory.rs`)**:
   - Implement mainline Linux `AMDKFD_IOC_EXPORT_DMABUF` (`0x24`, handle -> `dmabuf_fd`) + `AMDKFD_IOC_IMPORT_DMABUF` (`0x1D`, `dmabuf_fd` + `gpu_id` -> VA + handle) cleanly against upstream `include/uapi/linux/kfd_ioctl.h` *(omitting non-upstream `AMDKFD_IOC_IPC_*` ioctls from legacy out-of-tree `amdgpu-dkms`)*.
   - Wire into Driver/Runtime IPC APIs (`cuIpcGetMemHandle`, `cuIpcOpenMemHandle`, `cuIpcCloseMemHandle`, `cuIpcGetEventHandle`, `cuIpcOpenEventHandle`, `cudaIpc*`) and VMM shareable handles (`cuMemExportToShareableHandle`, `cuMemImportFromShareableHandle`) using Unix domain socket fd passing (`SCM_RIGHTS`) so DMA-BUF fds traverse sibling processes without `CAP_SYS_PTRACE`.

4. **Expandable-Segment VMM Extensions (`crates/amda-cuda/src/driver.rs`, `crates/amda-runtime/src/memory.rs`)**:
   - Extend existing `cuMemGetAllocationGranularity` (keep `64 KiB` minimum, report `2 MiB` `GPUVM_PDE_SIZE` for `CU_MEM_ALLOC_GRANULARITY_RECOMMENDED`) and `cuMemCreate` (`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` `requestedHandleTypes`), and implement missing `cuMemGetAccess`, `cuMemRetainAllocationHandle`, and partial-range `cuMemUnmap` without tearing down neighboring mappings.
   - Verify PyTorch `expandable_segments:True` reservation/map/unmap sequences on `MockBackend` + live `/dev/kfd`.

5. **Clean-Room `libnvrtc.so.{12,13}` Crate (`crates/amda-nvrtc`)**:
   - Export `nvrtcVersion`, `nvrtcCreateProgram`, `nvrtcDestroyProgram`, `nvrtcCompileProgram`, `nvrtcGetPTXSize`, `nvrtcGetPTX`, `nvrtcGetCUBINSize`, `nvrtcGetCUBIN`, `nvrtcGetProgramLogSize`, `nvrtcGetProgramLog`, `nvrtcAddNameExpression`, `nvrtcGetLoweredName`, and `nvrtcGetErrorString` (plus tiny companion `libnvrtc-builtins.so` if required by `DT_NEEDED`), backed by `amda-compiler`'s zero-`nvcc` Clang frontend (`clang.rs`) + SHA-256 disk cache.

**M10a Verification Gate:**
- Day-1 wheel symbol & fatbin PTX audit report committed; `MockBackend` + GitHub Actions CI passes all new IPC/VMM/NVML/`CUDAGraph`/`CudaDeviceProp13`/`amda-nvrtc` tests.
- Smoke test `pynvml` capability query (`8.9`), `nvrtcCompileProgram`, `cuLibraryLoadData`, and cross-process `fork()`/`socketpair` DMA-BUF `cudaIpcOpenMemHandle` roundtrip on single DevCloud MI300X (`delta=0` `dmesg` faults).

---

### Sprint M10b — PyTorch ATen Kernels/BLAS/FP8, Companion Shims, & Triton PTX Pipeline

**Target Crates:** `crates/amda-cublas`, `crates/amda-compiler`, companion shim crates/packaging scripts (`libcurand.so.10`, `libcudnn.so.9`, full ELF link stubs)

1. **`cublasLt` & ATen BLAS Expansion (`crates/amda-cublas/src/lib.rs`)**:
   - Handle row-major (`CUBLASLT_ORDER_ROW`) + column-major descriptor transforms cleanly via transpose swaps (`A @ B = (B^T @ A^T)^T`) instead of rejecting non-col layouts.
   - Support PyTorch `torch._scaled_mm` FP8 modes (`E4M3 × E4M3` & `E4M3 × E5M2 -> F16/BF16/F32`, per-tensor & rowwise/blockwise `A_SCALE_POINTER` / `B_SCALE_POINTER`, `SILU` / `GELU` / `BIAS` epilogues) directly onto AMDA's `8-wave` `.s` `SIA3` microkernels (`cdna3_asm_gemm.rs` / `tile_m8.rs`), verifying both `8.9` and `AMDA_CUDA_ARCH=90` dispatch gates.
   - Add missing ATen Level 1/2/3 BLAS calls invoked by PyTorch eager/serving (`cublasDgemm_v2`, `cublasSaxpy_v2`, `cublasDaxpy_v2`, `cublasSscal_v2`, `cublasSdot_v2`, `cublasSnrm2_v2`, `cublasSgemmBatched`, error-clean complex fallback).

2. **Clean-Room Inference Companion Shims (`< 1 MiB` total footprint)**:
   - **`amda-curand` (`libcurand.so.10`)**: Clean-room `curandCreateGenerator`, `curandSetPseudoRandomGeneratorSeed`, `curandSetStream`, `curandGenerate`, `curandGenerateUniform`, `curandGenerateNormal` powered by deterministic Tier 0/Tier 1 Philox-4x32-10 GPU kernels.
   - **`amda-cudnn-sdpa` (`libcudnn.so.9`)**: Minimal clean-room cuDNN frontend/graph descriptor subset routing scaled dot-product attention (`F16`/`BF16`, causal/padding masks) straight to AMDA's `264.9 TF/s` `amdaFlashAttention*` kernels; returns `CUDNN_STATUS_NOT_SUPPORTED` cleanly for unsupported conv plans so PyTorch SDPA selects FlashAttention/math backends deterministically.
   - **Full link-safe ELF resolution stubs**: Tiny clean-room stubs covering every remaining `DT_NEEDED` library surfaced by M10a's Day-1 audit (`libcusparse.so.12`, `libcusparseLt.so.0`, `libcusolver.so.11`, `libcufft.so.11`, `libnvJitLink.so.{12,13}`, `libcufile.so.0`, `libcupti.so.12`, `libnvToolsExt.so.1`) exporting versioned error-return symbols so unmodified `libtorch_cuda.so` loads cleanly with zero `/opt/rocm` and zero `/usr/local/cuda`.

3. **ATen Native PTX & Triton PTX 8.4–9.x Lowering Hardening (`crates/amda-compiler`)**:
   - **ATen C++ PTX coverage (`libtorch_cuda.so`)**: Extract and test real `compute_90` / `compute_120` ATen PTX kernels (tensor elementwise/broadcast, warp/block reductions, `LayerNorm`/`RMSNorm`, `Embedding`, `index_select`/`scatter`, `topk`/CUB `DeviceRadixSort` & `DeviceScan`), hardening any unimplemented PTX 8.4–8.8 instructions, vector/alignment modifiers, or `.target sm_90` / `sm_120` directives while keeping compilation strictly lazy per launched kernel.
   - **Triton 3.x PTX (`sm_89`) coverage**: Capture real Triton-generated PTX modules (`matmul`, `fused_softmax`, `rms_norm`, `rotary_emb`, `flash_attention`, `fp8_gemm`, `moe_align_block_size`, `fused_moe`) in `crates/amda-compiler/tests/isa_verify.rs` and harden:
     - `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` & `.e5m2` FP8 matrix core lowering onto `gfx942` `v_mfma_f32_16x16x32_fp8_fp8` (with OCP ↔ FNUZ conversion).
     - `cvt.rn.satfinite.{e4m3x2,e5m2x2}.f32`, `cvt.f16x2.f32`, multi-vector `ld.global.v4.b32` / `st.global.v4.b32`, `cp.async.commit_group`/`wait_group N`, `red.global.add.{f32,f16,bf16}`, `atom.shared.{cas,exch,add}`, `bar.sync`, and `shfl.sync.bfly.b32`.
     - Explicit diagnostic errors if unexpected Hopper-only `wgmma` / TMA inline PTX is encountered when `AMDA_CUDA_ARCH=90` is forced.
   - Ensure Triton 1-warp kernels (`block=[32,1,1]`) automatically leverage Wave64 `2×32 → 64` warp-packing (`__amda_wp64`) and persist compiled HSACOs in SHA-256 disk cache (`< 25 µs` warm `torch.compile` reload).

**M10b Verification Gate:**
- After `amda python-setup`, `amda-run python3 -c "import torch; ..."` succeeds on unmodified upstream CUDA `PyTorch` wheel with `BAD_LDD=0` (`0` `/opt/rocm` and `0` NVIDIA `.so`s mapped in `/proc/self/maps`).
- Upstream PyTorch E2E suite: ATen native ops (elementwise, reductions, indexing, sort/topk), BF16/FP8 matmul (`torch.matmul`, `torch._scaled_mm`), SDPA attention, `torch.cuda.CUDAGraph` capture/replay, and upstream **Triton** `matmul` + `softmax` + `flash_attn` + `fp8_gemm` kernels match CPU FP tolerances cleanly on DevCloud `1× MI300X`.

---

### Sprint M10c — Multi-Process `amda-nccl` & vLLM V1 / SGLang Serving Integration

**Target Crates:** `crates/amda-nccl`, `crates/amda-hal`, `crates/amda-runtime`, `crates/amda-compiler`

1. **Multi-Process Intra-Node `amda-nccl` (`crates/amda-nccl/src/lib.rs`)**:
   - Upgrade `ncclGetUniqueId` + `ncclCommInitRank` from single-process thread rendezvous to full **cross-process** intra-node rendezvous over Unix domain sockets / loopback TCP keyed by `ncclUniqueId`:
     - Rank `0..nranks-1` exchange `(pid, device_index, bus_id, event_sync_handle)` on communicator init.
     - On shared buffer allocation (`ncclMemAlloc` / `ncclCommRegister`) and dynamically cached collective pointer exchange, ranks swap **mainline KFD DMA-BUF fds** (`AMDKFD_IOC_EXPORT_DMABUF` + `SCM_RIGHTS`) and map peer HBM directly into each rank's GPUVM via `AMDKFD_IOC_IMPORT_DMABUF` + `AMDKFD_IOC_MAP_MEMORY_TO_GPU`.
   - Keep **AMDA's M9 zero-spill xGMI4 One-Shot (`<= 2 MiB`) and Two-Shot (`> 2 MiB`) kernels** ([nccl_xgmi.rs](../crates/amda-compiler/src/nccl_xgmi.rs)) active across OS processes, invalidating cached peer mappings cleanly when VMM/IPC buffers are freed or unmapped.
   - Add missing NCCL 2.21+ APIs used by PyTorch `ProcessGroupNCCL` & vLLM `pynccl`: `ncclCommInitRankConfig`, `ncclCommSplit`, `ncclCommRegister`, `ncclCommDeregister`, `ncclMemAlloc`, `ncclMemFree`, `ncclCommWindowRegister`, plus non-blocking init (`config.blocking = 0` + `ncclCommGetAsyncError`).

2. **vLLM V1 `TRITON_ATTN`, Custom Op Routing, & Residual MI300X Gaps**:
   - Target **vLLM V1's pure-Triton attention backend (`VLLM_ATTENTION_BACKEND=TRITON_ATTN`, `vllm.v1.attention.backends.triton_attn`)** as the primary vLLM V1 path so paged prefill/decode runs directly through M10b's hardened Triton pipeline instead of SASS-only CUTLASS cubins in `vllm-flash-attn` or `FlashInfer` (with optional fast-path routing to `amdaFlashAttentionPaged` in [attention.rs](../crates/amda-compiler/src/attention.rs) where measured faster).
   - Handle non-attention C++ ops in `vllm._C` (`rms_norm`, `rotary_embedding`, `silu_and_mul`, KV `reshape_and_cache_flash`): execute via embedded PTX where present in the wheel, and configure/provide Triton/PyTorch op fallbacks (or `TORCH_CUDA_ARCH_LIST="8.9+PTX"` wheel build flags) if a prebuilt `vllm._C` binary omits PTX.
   - Extend `ExecutionGraph` in-graph **4→1 TP decode fusion** (`ncclAllReduce` + `ResidualAdd` + `RMSNorm`, verified at `32.64 µs` in M9) and DMA-BUF IPC compatibility with vLLM's `pynccl` / `CustomAllReduce` CUDA Graph capture loops.
   - Close remaining MI300X `llama.cpp` gaps from `770d2c3`: optimize `Qwen4-35B-A3B` MoE routed dispatch (`0.81×–0.85× -> >= 1.00×` vs. Stock ROCm 10.2) and `UD-Q4_K_M` `tg128` (`0.93× -> >= 1.00×`) via multi-row Wave64 MMVQ/MMQ batching + occupancy tuning, and verify unmodified CUDA 13.5 prebuilt `llama.cpp` archives pass cleanly.

**M10c Verification Gate:**
- `torchrun --nproc_per_node=8` passes `torch.distributed.all_reduce`, `all_gather`, `reduce_scatter` parity & latency checks on `8× MI300X` across 8 independent OS processes (`<= 25 µs` 4 KiB AllReduce, `>= 265 GB/s` 128 MiB busbw).
- Multi-process `vLLM` (V1 `TRITON_ATTN`) / `SGLang` serves TP=1 (`1× MI300X`) and TP=8 (`8× MI300X`) cleanly with greedy output & OpenAI-API parity.

---

### Sprint M10d — 8× MI300X Serving Benchmarks, Burn-In Soak, & Packaging Release

1. **Head-to-Head Serving Benchmarks vs. Stock ROCm 10.2 (`vLLM` V1 + `PyTorch`)**:
   - Benchmark identical model weights (`Qwen3.8-27B` BF16/FP8, `Qwen4-35B-A3B`, `Llama-3.3-70B` FP8 / BF16 TP=8) on `1×` and `8× MI300X OAM`:
     - **Low-concurrency TP=8 ITL (`batch = 1..8`)**: measure median & p99 **ITL in `ms/tok`** (plus decode `tok/s`) directly against **Stock ROCm 10.2 `vLLM` with its default `CustomAllReduce` / `QuickReduce` enabled** (not just `~180 µs` RCCL), alongside an explicit RCCL-only (`--disable-custom-all-reduce`) comparison point showcasing AMDA's sub-20 µs xGMI4 AllReduce + `< 5 µs` single-doorbell AQL graph replay.
     - **High-batch prefill & continuous batching TTFT / output `tok/s`**: measure `vllm bench serve` under Poisson request arrival at batch sizes `1, 8, 32, 128`.
     - **Cold-start container TCO metric**: measure clean container pull / environment setup + `import torch` -> first generated token latency (`< 25 MiB` AMDA Core + wheels vs. `15–25 GB` ROCm container).
2. **25-Round Multi-Process Stability & Zero-Fault Soak**:
   - Mixed `PyTorch` + `Triton` + `vLLM` concurrent serving + `c_m8_bench` / `c_m9_nccl_bench` + `llama.cpp` regression suite, confirming **`delta = 0` `dmesg` GPU/KFD faults** and **0 silent numeric mismatches**.
3. **Packaging & Release (`CalVer`)**:
   - Package all shims (`libcuda.so.1`, `libcudart.so.{12,13}`, `libcublas*.so.{12,13}`, `libnccl.so.2`, `libnvrtc.so.{12,13}`, `libcurand.so.10`, `libcudnn.so.9`, `libnvidia-ml.so.1`, audited ELF link stubs, `amda` CLI with `python-setup`, embedded AOT bundle) within **`< 25 MiB` compressed tarball** & **`< 15 MiB` `.deb`**, publish signed APT repository update, and record hardware report under `docs/hardware_reports/`.

---

## 4. Quantitative Exit Gates (M10 Complete)

| Gate | Target Metric | Baseline (`Stock ROCm 10.2` / Reference) | Source / Measurement |
| --- | --- | --- | --- |
| **Wheel & Preload Hygiene** | `BAD_LDD=0`, `0` `/opt/rocm` & `0` NVIDIA `.so`s in `/proc/self/maps` | `15–25 GB` ROCm install / bundled `nvidia-*` `.so`s | `/proc/self/maps` + `ldd` audit on `import torch, triton, vllm` |
| **PyTorch Eager + ATen + FP8 + Triton** | **100% pass** (ATen ops, BF16/FP8 `_scaled_mm`, SDPA, `CUDAGraph`, Triton matmul/softmax/FA/FP8) | CPU / CUDA FP tolerance parity | Live `1× MI300X` PyTorch + Triton verification suite |
| **Triton Warm Disk-Cache Reload** | **`< 25 µs`** warm HSACO cache hit latency | Cold Triton PTX JIT compile | SHA-256 artifact cache benchmark on repeated `torch.compile` load |
| **Multi-Process `torchrun` (TP=8)** | `4 KiB AllReduce <= 25 µs`; `128 MiB busbw >= 265 GB/s` | ROCm 10.2 `RCCL` `~180 µs` / `269 GB/s` (M9 1-proc: `275.95 GB/s`) | 8-process `torch.distributed` microbench on `8× MI300X` |
| **`vLLM` V1 TP=8 Low-Concurrency ITL (`bs=1..8`)** | **`<= 0.95×` median ITL (`ms/tok`)** / **`>= 1.05×` decode `tok/s`** vs. default ROCm `vLLM` (`>= 1.25×` vs. RCCL-only) | Stock ROCm 10.2 `vLLM` (`CustomAllReduce` ON, and `--disable-custom-all-reduce`) | `vllm bench serve` / `throughput` on `70B` BF16/FP8 (`ms/tok` median & p99) |
| **`vLLM` V1 High-Batch Throughput (`bs=32..128`)** | **`>= 0.98×`** output `tok/s` vs. Stock ROCm 10.2 `vLLM` | Stock ROCm 10.2 `vLLM` | Same `8× MI300X` node, identical model, backend config, & prompt length |
| **Cold-Start Footprint & First-Token TCO** | AMDA runtime **`< 25 MiB`** (`>= 10×` smaller shim layer; end-to-end pull -> 1st token recorded) | `15–25 GB` Stock ROCm container | Cold environment setup + time-to-first-token benchmark |
| **M8/M9/Post-M9 Zero Regression** | `0` regression on `llama.cpp`, `c_m8_bench`, `c_m9_nccl_bench`; close `Qwen4-35B-A3B` & `UD-Q4_K_M` to **`>= 1.00×`** | Verified `M8.8`/`M9`/`770d2c3` baselines | Automated regression harness on MI300X |
| **25-Round Multi-Process Burn-In Soak** | **`25/25` rounds pass**, `0` numeric mismatches, **`delta = 0`** `dmesg` GPU/KFD faults | Zero-fault production stability | Concurrent `vLLM` + `PyTorch` + `c_m9_nccl_bench` + `llama.cpp` soak |
| **Package Size Gates** | **`< 25 MiB`** compressed Core tarball; **`< 15 MiB`** `.deb` | Hard release size gates | `package_release.sh` + `package_linux.sh` + signed APT smoke test |

---

## 5. Technical Risks & Mitigations

| Risk | Why It Could Stall M10 | Concrete Mitigation |
| --- | --- | --- |
| **Compute capability vs. FP8 & Hopper `wgmma` gating** | Reporting `8.0` disables PyTorch `_scaled_mm`, Triton FP8 `mma.sync`, and vLLM FP8; reporting `9.0` causes Triton 3.x to emit Hopper `wgmma`/TMA PTX (while some PyTorch builds gate rowwise `_scaled_mm` on `>= 9.0`) | Default to **`8.9` (`sm_89` Ada)** across `amda-cuda` and `amda-nvml` (unlocking FP8 `mma.sync` without `wgmma`), expose `AMDA_CUDA_ARCH=80\|89\|90` override, and emit clear PTX diagnostics if `wgmma` appears under `90` |
| **PyPI `nvidia-*-cu12` preload & SASS-only third-party wheels** | `torch/__init__.py` `_preload_cuda_deps()` loads bundled `nvidia/*/lib/*.so.*` via `ctypes.CDLL` absolute paths (ignoring `LD_LIBRARY_PATH`), and C++ extensions like `vllm._C` / `flash-attn` may ship cubins without PTX | Ship `amda python-setup` to symlink-overlay `site-packages/nvidia/*/lib` onto `/opt/amda/lib` (or `--no-deps` install); pin `VLLM_ATTENTION_BACKEND=TRITON_ATTN` in vLLM V1 and audit `libtorch_cuda.so` + `vllm._C` fatbins for `FATBIN_KIND_PTX` on M10a Day 1 (using Triton/PyTorch op fallbacks or `TORCH_CUDA_ARCH_LIST="8.9+PTX"` builds if an extension omits PTX) |
| **Multi-process KFD DMA-BUF IPC on cloud VFs vs. bare metal** | Some virtualized VF kernels or container seccomp profiles restrict DMA-BUF export/import or large BAR mappings | Use mainline `AMDKFD_IOC_EXPORT_DMABUF` / `IMPORT_DMABUF` with `SCM_RIGHTS` Unix socket fd passing (no out-of-tree `AMDKFD_IOC_IPC_*` dependency) and verify early in M10a on both DevCloud VF and Hot Aisle bare metal (with DRM PRIME fd interop check if needed) |
| **Unresolved `DT_NEEDED` libraries, versioned symbols, or `pynvml` calls** | `libtorch_cuda.so` and `vLLM` `NvmlCudaPlatform` fail at startup if any companion `.so` (`cusparseLt`, `nvJitLink`, `cufile`, `cupti`) or `nvmlDeviceGetCudaComputeCapability` symbol is missing | Run full `readelf -d` + `nm -uD` + `pynvml` call-trace audit on target wheels on M10a Day 1 before writing companion stubs and `amda-nvml` additions |
| **Regressing working CDNA3 paths (`gfx942`)** | Expanding C ABI surface / PTX lowering could alter existing MI300X AQL/GEMM hot paths | Keep `c_m8_bench`, `c_m9_nccl_bench`, `llama.cpp` parity, and `cargo test --workspace` CI mandatory on every PR; isolate untested RDNA/APU work in M9.5 Draft PRs |
| **Cloud GPU cost burn on 8× MI300X (`~$16–$27/hr`)** | Debugging Python/linker/PTX issues directly on 8× nodes wastes budget | Build M10a/M10b on macOS `MockBackend` + single `1× MI300X` DevCloud VM (`~$1.99/hr`), reserving `8× MI300X` strictly for M10c multi-process integration and M10d benchmark sprints |
