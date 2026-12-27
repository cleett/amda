# M12 plan: 0-day model, framework, CUDA/PTX, and AMD silicon support

Scope: Zero-wait ("0-day") execution for newly released AI models and inference engines (`vLLM`, `SGLang`/`FlashInfer`, HuggingFace `Transformers`/`Diffusers` + `Triton`, `llama.cpp`), forward-compatible CUDA `12.8–13.x+` / PTX `8.7–9.x` / Blackwell `sm_100`–`sm_120` lowering and SKU-aware multi-arch fatbin selection ([#33](https://github.com/cleett/amda/issues/33), [#44](https://github.com/cleett/amda/issues/44), [#47](https://github.com/cleett/amda/issues/47)), allowlist-free bringup for unreleased AMD GPUs/APUs and Linux `6.13–7.x+` `/dev/kfd` kernels, and an offline `amda audit` binary verifier + nightly upstream canary CI radar
Invariants preserved: `std`-only Rust (Edition 2021, zero external crates), zero `/opt/rocm` userspace dependencies, zero background daemon processes, `< 20 MiB` standalone core runtime tarball, clean-room Apache-2.0 boundary, and linear `main` history

> **Current status (All 4 M12 tracks landed on `main`; live `1× MI300X` runtime verification pending hardware):**
> - **Track 1 ([#212](https://github.com/cleett/amda/issues/212)) — Done on `main` ([#219](https://github.com/cleett/amda/pull/219), [#221](https://github.com/cleett/amda/pull/221)):** `nvcc` flag/version parity in `amda cc` and `scripts/amda-nvcc`, GCC 14 `__float128` NVPTX guard on Ubuntu 24.04, 18 clean-room standard CUDA wrapper headers materialized into `<venv>/amda_cuda_home/`, and 7 `CUstream`-native `wheel_ops` C-ABI exports covering `sgl_kernel`, `vllm._C`/`_moe_C`, `flash_attn_interface` (`flash-attn` 3), and `xformers`.
> - **Track 2 ([#213](https://github.com/cleett/amda/issues/213)) — Done on `main` ([#218](https://github.com/cleett/amda/pull/218), [#223](https://github.com/cleett/amda/pull/223)):** `HardwareFeatures`-aware default CUDA capability (`sm_61` on `gfx1030` [#44](https://github.com/cleett/amda/issues/44), `sm_80` on RDNA3/3.5, `sm_89` on FP8 matrix-core targets), `ptx_arch_rank_for_target` + multi-arch fatbin fallback, matrix-core `OPTIN` LDS `max(lds, 99 KiB)` backed by transparent `lds_spill` (keeping `gfx1030` strict at `64 KiB`), PTX `8.7–9.x` / Blackwell `e2m1x2` FP4 / `elect.sync` / `redux.sync.f32` / 1D `cp.async.bulk` + `mbarrier` / `m8n8k16`, and `#33` static-`cudart` boundary diagnostics (closed as clean-room `not planned`).
> - **Track 3 ([#214](https://github.com/cleett/amda/issues/214)) — Done on `main` ([#216](https://github.com/cleett/amda/pull/216)):** Allowlist-free `GfxTargetResolution` family synthesis + 100% KFD sysfs geometry, geometry-parameterized `tune_table.rs` fallback, `amda tune --quick`, and forward Linux `6.13–7.x+` `KfdAbiVersion` minor-version negotiation.
> - **Track 4 ([#215](https://github.com/cleett/amda/issues/215)) — Done on `main` ([#217](https://github.com/cleett/amda/pull/217), [#221](https://github.com/cleett/amda/pull/221), [#222](https://github.com/cleett/amda/pull/222)):** Pure-Rust zero-GPU `amda audit` CLI with streaming byte-range fatbin scanning + host `llc -mcpu` capability probing and scheduled `.github/workflows/zero-day-canary.yml` radar.

---

## 1. Problem statement and explicit non-goals

Shipping M10 ([`M10_PLAN.md`](M10_PLAN.md)) and M11 ([`M11_PLAN.md`](M11_PLAN.md)) proved that unmodified CUDA builds of `llama.cpp`, `PyTorch 2.16` (`cu130`), `Triton 3.9`, and `vLLM 0.35` V1 run straight on `/dev/kfd` without `/opt/rocm`. Maintaining **0-day support**—where a newly released model checkpoint, framework wheel, CUDA compiler revision, or AMD GPU works on first boot without waiting for an AMDA point release—requires closing four remaining structural gaps:

1. **Day-0 Python `.cu` JIT extensions and newer stripped-PTX wheels**:
   - New model architectures on HuggingFace (`trust_remote_code=True`), `FlashInfer`, `SGLang`, and custom `torch.utils.cpp_extension.load()` operators frequently JIT-compile `.cu` C++17/20 sources at startup by invoking `$CUDA_HOME/bin/nvcc` against standard CUDA header names (`<cuda_runtime.h>`, `<cuda_fp16.h>`, `<cuda_bf16.h>`, `<cuda_fp8.h>`, `<mma.h>`). While AMDA already ships an upstream-Clang `.cu` frontend ([`clang.rs`](../crates/amda-compiler/src/clang.rs), [`scripts/amda-nvcc`](../scripts/amda-nvcc)), `amda python-setup` does not yet materialize a self-contained `<venv>/amda_cuda_home/` directory or accept all `nvcc` CLI flags emitted by `PyTorch` / `Ninja` / `FlashInfer` (`--version`, `-gencode`, `--expt-relaxed-constexpr`, `--expt-extended-lambda`, `-Xcompiler`, `--threads`, `-MMD/-MF/-MT`).
   - Beyond the 3 SASS-only PyPI wheels shimmed in M11 ([#163](https://github.com/cleett/amda/issues/163): `flash-attn`, 5 `vllm._C` ops, `bitsandbytes`), Day-0 serving stacks pull `sgl_kernel`, newer `vllm._C` MoE and FP8 quantization ops (`topk_softmax`, `moe_align_block_size`, `per_token_quant_fp8`, `per_token_group_quant_fp8`, `cutlass_scaled_mm`), and `flash_attn_3` / `xformers` wheels that also strip `+PTX` to fit PyPI's `100 MB` wheel cap.
   - Upstream `llama.cpp` and custom tensor-core PTX increasingly emit `ldmatrix.sync.aligned.m8n8.x{1,2,4}{.trans}.b16` and Turing `mma.sync.aligned.m8n8k16` (`mmq-few.cu` in [#47](https://github.com/cleett/amda/issues/47)) that benefit from first-class SSA lowering alongside M11's IR-first `IrSignature` matcher ([`ggml_fingerprint.rs`](../crates/amda-compiler/src/ggml_fingerprint.rs)).
2. **Static `sm_89` capability advertisement, rigid fatbin ranking, and PTX `8.7–9.x` drift**:
   - Advertising `8.9` (`sm_89`) unconditionally across every AMD GPU causes multi-arch frameworks (`llama.cpp`, `PyTorch`) to select Ampere/Ada `mma.sync` kernels requiring `> 64 KiB` dynamic LDS even on non-matrix-core RDNA2 GPUs (`gfx1030`, `64 KiB` CU LDS, native `dp4a` `v_dot4_i32_i8`), triggering `INVALID_VALUE` or `> 64 KiB` shared-memory launch failures ([#44](https://github.com/cleett/amda/issues/44)) and `cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize)` aborts ([#47](https://github.com/cleett/amda/issues/47)).
   - [`ptx_arch_rank`](../crates/amda-compiler/src/fatbin.rs) in `fatbin.rs` currently uses a fixed global preference (`80 > 89 > 70 > 61 > ...`) independent of the active device's `HardwareFeatures`, and `unpack_fatbin` returns only the single highest-ranked PTX blob—so if a multi-arch fatbin embeds both `compute_80` and `compute_100` PTX and the `compute_100` entry uses a cluster/TMA instruction, compilation fails instead of falling back to the valid `compute_80` PTX entry in the same fatbin.
   - CUDA `12.8–13.x` (`PTX 8.7–9.x`, Blackwell `sm_100`/`sm_103`/`sm_120`) adds microscaling block-float conversions (`cvt.rn.satfinite.{e2m1x2,e3m2x2,e2m3x2,ue8m0x2}`), warp leader election (`elect.sync`), float warp reduction (`redux.sync.{add,min,max}.f32`), 1D `cp.async.bulk` + `mbarrier`, and new `.L1::evict_*` / `.L2::*B` cache hints.
3. **Hardcoded 13-SKU `gfx_target_version` table in `amda-hal`**:
   - [`decode_gfx_target_version`](../crates/amda-hal/src/kfd.rs) in `kfd.rs` currently matches 13 explicit `(major, minor, step)` integers and returns `Err(HalError::BackendUnavailable("unrecognized KFD gfx_target_version ..."))` for any unenumerated AMD GPU or APU stepping, even though KFD sysfs `properties` already provides exact CU count, SIMD geometry, LDS capacity, wavefront size, XCC count, VRAM/GTT banks, and CWSR sizes at runtime.
4. **Reactive breakage discovery**:
   - Without an offline ELF + fatbin + PTX compatibility auditor (`amda audit`) and a scheduled CI canary against upstream `llama.cpp`, `PyTorch` nightlies, `Triton`, `vLLM`, and `SGLang`, new symbol dependencies or PTX opcodes only surface when a user runs an upgraded binary on GPU hardware.

### Explicit non-goals

- **No raw NVIDIA SASS (`cubin`) disassembly or binary translation**: Preserves clean-room Apache-2.0 compliance and avoids brittle undocumented per-SM machine-code lifters. Stripped-PTX open-source PyPI wheels are handled at their public Python / C-ABI operator boundary (§2.2); arbitrary closed-source SASS-only binaries fail fast with an actionable `[sm_*]` diagnostic in [`fatbin.rs`](../crates/amda-compiler/src/fatbin.rs) and `amda audit` (§5.1).
- **No reverse-engineering of undocumented NVIDIA `cuGetExportTable` UUIDs ([#33](https://github.com/cleett/amda/issues/33))**: Binaries that statically link proprietary `libcudart_static.a` (e.g., prebuilt `CTranslate2` wheels) query private driver internal vtables via opaque UUIDs (`6bd5fb6c-...`). AMDA never clones proprietary undocumented driver tables; §3.4 provides a clean-room `LD_PRELOAD` `libcudart.so` symbol-interposition path (when public `cuda*` symbols remain exported/unstripped), a precise diagnostic naming the static-`cudart` boundary, and static-`cudart` detection in `amda audit`.
- **No background daemons, no `/opt/rocm` userspace libraries, and no external Rust crates**: All compilation deduplication continues to use M11's advisory `flock(2)` + atomic `rename(2)` single-flight cache ([`cache.rs`](../crates/amda-compiler/src/cache.rs)), keeping `amda-core-linux-x86_64.tar.gz` under `20 MiB`.

---

## 2. Track 1: Day-0 AI models and inference engines

Target files:
- [`crates/amda-compiler/src/clang.rs`](../crates/amda-compiler/src/clang.rs) & [`scripts/amda-nvcc`](../scripts/amda-nvcc) (`nvcc` CLI flag translation, `--version` banner, dependency-file `-MMD/-MF/-MT` forwarding, `-Xcompiler`, `--expt-*`, `-gencode` tolerance)
- `crates/amda-cuda/include/` & [`crates/amda-cli/src/main.rs`](../crates/amda-cli/src/main.rs) (`amda python-setup --install-cuda-home` creating `<venv>/amda_cuda_home/` with clean-room standard CUDA wrapper headers and `bin/nvcc -> amda-nvcc`)
- [`crates/amda-cli/src/wheel_shims.rs`](../crates/amda-cli/src/wheel_shims.rs) & [`crates/amda-cublas/src/wheel_ops.rs`](../crates/amda-cublas/src/wheel_ops.rs) (`sgl_kernel`, `vllm._C` MoE/FP8, and `flash_attn_3` / `xformers` clean-room op routing)
- [`crates/amda-compiler/src/ir.rs`](../crates/amda-compiler/src/ir.rs), [`crates/amda-compiler/src/ptx/legalize_sm80.rs`](../crates/amda-compiler/src/ptx/legalize_sm80.rs), & [`crates/amda-compiler/src/ggml_fingerprint.rs`](../crates/amda-compiler/src/ggml_fingerprint.rs) (`IrOp::LdMatrix`, Turing `m8n8k16` MMA lowering, and resilient IR-first custom-op matching for [#47](https://github.com/cleett/amda/issues/47))

```text
Day-0 Model / Engine Launch (vLLM, SGLang, FlashInfer, HF Transformers/Diffusers, llama.cpp)
   │
   ├──► 1. Triton @triton.jit kernels ──────────► overlaid triton ptxas -> amda Tier-1 PTX + single-flight cache
   │
   ├──► 2. Runtime .cu C++ JIT ─────────────────► <venv>/amda_cuda_home/bin/nvcc -> amda-nvcc (Clang 18-23)
   │       (FlashInfer, torch cpp_extension)      + clean-room include/{cuda_runtime.h, cuda_fp16.h, mma.h, ...}
   │
   ├──► 3. Stripped-PTX PyPI wheel ops ─────────► amda_wheel_shims.pth -> libamda_cublas.so CUstream C-ABI
   │       (flash-attn 2/3, vllm._C, sgl_kernel,  (MFMA/WMMA FA2, paged KV, MoE topk/align, FP8 quant + GEMM)
   │        xformers, bitsandbytes)
   │
   └──► 4. Embedded multi-arch fatbin / PTX ────► SKU-aware fatbin selector (Track 2) + IR-first matcher / Tier 0/1
```

### 2.1 Self-contained `amda_cuda_home` for Day-0 Python `.cu` JIT (`FlashInfer` / `cpp_extension`)

1. **`amda python-setup` `CUDA_HOME` provisioning**:
   - Materialize `<venv>/amda_cuda_home/` during `amda python-setup` (enabled by default when `clang++` is available or `--install-cuda-home` is passed; exported automatically when running via `amda-run` or `amda_wheel_shims.pth` if `CUDA_HOME` is unset):
     - `bin/nvcc` → wrapper invoking `amda-nvcc` (`amda cc`), plus `bin/ptxas` and `bin/cuobjdump` stubs satisfied by `amda`.
     - `lib64/` (and `lib/` symlink) → symlinks to AMDA's drop-in `libcuda.so`, `libcudart.so`, `libcublas.so`, `libcublasLt.so`, `libnvrtc.so`, `libcurand.so`, `libcudnn.so`, `libcufft.so`, and `libnccl.so`.
     - `include/` → thin, clean-room Apache-2.0 wrapper headers forwarding standard include paths used by `torch/utils/cpp_extension.py` and `FlashInfer` directly to AMDA's existing headers ([`amda_cuda.h`](../crates/amda-cuda/include/amda_cuda.h), [`amda_cuda_device.h`](../crates/amda-cuda/include/amda_cuda_device.h), `amda_cublas.h`):
       - `cuda.h`, `cuda_runtime.h`, `cuda_runtime_api.h`, `device_launch_parameters.h`, `driver_types.h`, `vector_types.h`, `vector_functions.h`
       - `cuda_fp16.h`, `cuda_bf16.h`, `cuda_fp8.h`, `mma.h`, `cooperative_groups.h`, `cooperative_groups/memcpy_async.h`
       - `nvToolsExt.h`, `nvtx3/nvToolsExt.h`, `cublas_v2.h`, `cublasLt.h`, `curand_kernel.h`
2. **`nvcc` CLI parity in `amda cc` / `amda-nvcc`**:
   - Report a standard version banner on `nvcc --version` / `-V` (`Cuda compilation tools, release 12.8, V12.8.93` so `torch.utils.cpp_extension._check_cuda_version` and `CMake` version probes succeed without warnings).
   - Accept and translate `nvcc` build flags emitted by `Ninja` / `setuptools` / `CMake`:
     - Ignore or translate `-gencode arch=compute_*,code=sm_*`, `-arch=sm_*`, `--expt-relaxed-constexpr`, `--expt-extended-lambda`, `--use_fast_math` (`-ffast-math`), `--threads <N>`, `-Xcudafe ...`, `-Xptxas ...`, `--generate-line-info` (`-gline-tables-only`), `-rdc=true` / `-dlink`.
     - Unpack comma-separated `-Xcompiler -fPIC,-O3,...` arguments cleanly to `clang++`, and pass header dependency generation flags (`-MD`, `-MMD`, `-MF <file>`, `-MT <target>`) straight through so `Ninja` incremental `.cu.o.d` builds succeed.

### 2.2 Expanded clean-room wheel shims (`sgl_kernel`, `vllm._C` MoE/FP8, `flash_attn_3`, `xformers`)

Extend [`wheel_shims.rs`](../crates/amda-cli/src/wheel_shims.rs) and [`wheel_ops.rs`](../crates/amda-cublas/src/wheel_ops.rs) while preserving the `< 100 KiB` host-code budget by routing every shimmed operator onto existing `CUstream`-native AMDA kernels:

| Wheel / namespace | Stripped-PTX operators covered in M12 | Clean-room AMDA execution path |
| :--- | :--- | :--- |
| **`sgl_kernel`** (`SGLang`) | `rmsnorm`, `fused_add_rmsnorm`, `silu_and_mul`, `gelu_and_mul`, `apply_rope_pos_ids_cos_sin_cache`, `topk_softmax`, `bmm_fp8`, `sgl_per_token_group_quant_fp8` | Shared `wheel_ops.rs` RMSNorm, gated activations, RoPE, Wave64/Wave32 MoE `topk_softmax`, dynamic group FP8 quantizer, and batched `cublasLt` FP8 GEMM |
| **`vllm._C` & `_moe_C`** | Existing 5 M11 ops + `gelu_tanh_and_mul`, `gelu_and_mul`, `topk_softmax`, `moe_align_block_size`, `per_token_quant_fp8`, `per_token_group_quant_fp8`, `cutlass_scaled_mm` | `CUstream`-native MoE token-to-expert block aligner, per-token / group (`128`-elem) FP8 quantizers, and scale-epilogue `cublasLt` FP8 matrix-core GEMM |
| **`flash_attn_3` / `xformers`** | `flash_attn_interface.{flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache}`, `xformers.ops.fmha` (`memory_efficient_attention_forward`) | Direct adapter to `amdaFlashAttention` / varlen prefill / paged split-KV decode on the caller's active `CUstream` (CUDA-Graph capture safe) |

### 2.3 First-class `IrOp::LdMatrix`, Turing `m8n8k16`, and Day-0 `llama.cpp` resilience ([#47](https://github.com/cleett/amda/issues/47))

1. **First-class `ldmatrix` and `m8n8k16` lowering**:
   - Promote `ldmatrix.sync.aligned.m8n8.x{1,2,4}{.trans}.shared.b16` to a dedicated `IrOp::LdMatrix` lowered directly to conflict-free workgroup LDS vector reads + lane-to-MFMA/WMMA fragment permutation (`ds_bpermute_b32` / `v_perm_b32`), avoiding scalar byte unpack cascades.
   - Add native legalization for `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32{.satfinite}` (used by `llama.cpp` `mmq-few` and Turing/Ampere INT8 paths) onto `v_mfma_i32_16x16x32_i8` / `v_wmma_i32_16x16x16_iu8` (or `v_dot4_i32_i8` on `dp4a`-only RDNA2).
2. **Dynamic shared memory & new GGUF architecture kernels**:
   - Ensure `mmq-few.cu` short-prompt launches (`#47`) succeed out-of-the-box via Track 2's opt-in dynamic LDS handling (§3.2) and IR-first `IrSignature` fallback so brand-new GGUF hybrid/MoE/FP4 kernels always execute functionally on Day 0 even before dedicated Wave64 AOT specializations are added.

### 2.4 Track 1 acceptance checks

- `amda cc` / `amda-nvcc` passes simulated `torch.utils.cpp_extension` / `Ninja` invocations (`nvcc --version`, `-gencode`, `-Xcompiler -fPIC,-O3`, `--expt-relaxed-constexpr`, `-MMD -MF dep.d`) compiling C++17 `.cu` kernels that `#include <cuda_runtime.h>`, `<cuda_fp16.h>`, `<cuda_bf16.h>`, and `<mma.h>`.
- Unit and integration tests for `sgl_kernel` and `vllm._C` MoE/FP8 `wheel_ops` entry points (`topk_softmax`, `moe_align_block_size`, `per_token_group_quant_fp8`, `cutlass_scaled_mm`) verifying numerical parity and `CUstream` graph-capture safety.
- `isa_verify` zero-spill checks for `ldmatrix` (`x1`, `x2`, `x4`, `.trans`) and `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` across `gfx942`, `gfx950`, `gfx1201`, `gfx1100`, and `gfx1030`.

---

## 3. Track 2: Day-0 CUDA, PTX `8.7–9.x`, and multi-arch fatbin forward-compatibility

Target files:
- [`crates/amda-hal/src/device.rs`](../crates/amda-hal/src/device.rs), [`crates/amda-cuda/src/driver.rs`](../crates/amda-cuda/src/driver.rs), & [`crates/amda-cuda/src/runtime.rs`](../crates/amda-cuda/src/runtime.rs) (SKU-aware default compute capability, opt-in dynamic shared memory limits, forward-tolerant attribute & `cuGetProcAddress_v2` queries)
- [`crates/amda-compiler/src/fatbin.rs`](../crates/amda-compiler/src/fatbin.rs) & [`crates/amda-runtime/src/module.rs`](../crates/amda-runtime/src/module.rs) (`ptx_arch_rank_for_target`, ordered multi-PTX extraction, and automatic fallback to lower-SM PTX entries on unsupported cluster/Blackwell ops)
- [`crates/amda-compiler/src/ptx/lexer.rs`](../crates/amda-compiler/src/ptx/lexer.rs), [`crates/amda-compiler/src/ptx/parser.rs`](../crates/amda-compiler/src/ptx/parser.rs), [`crates/amda-compiler/src/ptx/legalize_sm80.rs`](../crates/amda-compiler/src/ptx/legalize_sm80.rs), & [`crates/amda-compiler/src/ir.rs`](../crates/amda-compiler/src/ir.rs) (PTX `8.7–9.x` / `sm_100`–`sm_120` microscaling `cvt` FP4/FP6/MXFP8, `elect.sync`, `redux.sync.f32`, 1D `cp.async.bulk` + `mbarrier`, forward-tolerant PTX hints)

### 3.1 Hardware-feature-aware CUDA capability and multi-arch fatbin fallback ([#44](https://github.com/cleett/amda/issues/44))

Instead of reporting `sm_89` for every GPU regardless of matrix cores or LDS size, default `(major, minor)` capability and fatbin PTX selection derive directly from `HardwareFeatures` (with `AMDA_CUDA_ARCH=61|70|75|80|86|89|90|100|120` still overriding explicitly):

| Hardware capability profile | Representative AMD targets | Default reported SM | Fatbin PTX preference order | Why this prevents Day-0 failures |
| :--- | :--- | :---: | :--- | :--- |
| **FP8 Matrix-Core** (`mfma` or `wmma` + native/fast FP8) | `gfx942`, `gfx950`, `gfx1200`, `gfx1201` | **`8.9` (`sm_89`)** | `89 > 80 > 86 > 90 > 75 > 70 > 61 > 100+` | Enables Ada FP8 `_scaled_mm` / Triton FP8 `mma.sync` while avoiding Hopper `wgmma` / Blackwell `tcgen05` cluster assumptions when `sm_89`/`sm_80` PTX is present |
| **FP16/BF16 Matrix-Core** (`mfma` or `wmma`, no native FP8) | `gfx908`, `gfx90a`, `gfx1100`–`1103`, `gfx1150`–`1151` | **`8.0` (`sm_80`)** | `80 > 86 > 89 > 75 > 70 > 61 > 90+` | Selects Ampere FP16/BF16/INT8 `mma.sync` + `cp.async` without advertising native Ada FP8 tensor cores |
| **SIMT + `dp4a`, `64 KiB` LDS, no Matrix-Core** | `gfx1030`, `gfx1031`, `gfx1032` (RDNA2, [#44](https://github.com/cleett/amda/issues/44)) | **`6.1` (`sm_61`)** | `61 > 62 > 70 > 75 > 80 > 86 > 89` | Routes `llama.cpp` and multi-arch binaries straight to native `dp4a` (`v_dot4_i32_i8`) kernels fitting `<= 48–64 KiB` LDS instead of `99 KiB` `sm_80`/`sm_89` tensor-core kernels |

Multi-arch fatbin compile fallback in `LoadedModule`:
1. `unpack_fatbin_candidates(bytes, features)` returns all embedded PTX entries sorted by `ptx_arch_rank_for_target(arch, features)`.
2. `LoadedModule` compiles the top-ranked PTX entry by default. If a binary *only* ships a higher PTX entry (e.g., `compute_90a` alongside `compute_80`) and the highest candidate fails PTX parsing/lowering due to a cluster-only (`clusterlaunchcontrol`, multi-CTA `dsmem`) or `tcgen05` instruction, `LoadedModule` automatically retries the next candidate PTX entry in the fatbin and caches the working compilation.

### 3.2 Dynamic shared memory (`MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`) across `64 KiB` and `160 KiB` SKUs ([#44](https://github.com/cleett/amda/issues/44), [#47](https://github.com/cleett/amda/issues/47))

1. **Accurate device attribute reporting**:
   - Report `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 49_152` (`48 KiB` CUDA static default) and `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = features.lds_bytes_per_cu` (`163,840` bytes on `gfx950` CDNA4; `65,536` bytes on `gfx942`, `gfx120x`, `gfx11xx`, `gfx1030`), so frameworks like Triton size stages to physical hardware LDS (`64 KiB` on MI300X, `160 KiB` on MI355X) without spilling.
2. **Non-fatal `cuFuncSetAttribute` / `cudaFuncSetAttribute` above `64 KiB` ([#47](https://github.com/cleett/amda/issues/47))**:
   - Precompiled `sm_80`/`sm_89` binaries (such as `llama.cpp` `mmq-few.cu:1303` in [#47](https://github.com/cleett/amda/issues/47)) sometimes call `cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes)` with `64 KiB < nbytes <= 101_376` (`99 KiB` Ampere/Ada limit) without checking `OPTIN` first, or after caching a compile-time constant.
   - Instead of returning `CUDA_ERROR_INVALID_VALUE` and aborting the process, `cuFuncSetAttribute` accepts `MAX_DYNAMIC_SHARED_SIZE_BYTES` up to `max(features.lds_bytes_per_cu, 101_376)`: when a launch actually requests `dynamic_smem_bytes > features.lds_bytes_per_cu` on a `64 KiB`-LDS GPU, `LoadedModule` transparently compiles/dispatches the global-scratch-backed `lds_spill` variant of that kernel so execution succeeds functionally on Day 0.

### 3.3 PTX `8.7–9.x` and Blackwell (`sm_100` / `sm_103` / `sm_120`) instruction lowering

1. **Forward-tolerant PTX `8.7–9.x` parser**:
   - Accept `.version 8.7` through `.version 9.x` and `.target sm_100`, `sm_100a`, `sm_103`, `sm_120`, `sm_120a` (stripping architecture-accelerated `a`/`f` suffixes).
   - Parse unknown non-semantic cache/eviction/prefetch hints (`.L1::evict_first`, `.L1::evict_last`, `.L1::no_allocate`, `.L2::64B`/`128B`/`256B`) as benign hint modifiers instead of syntax errors, while still failing fast on genuinely semantic unknown opcodes so silent miscompilations are impossible.
2. **Blackwell microscaling (`MXFP8` / `NVFP4` / `FP6`) conversions**:
   - Lower `cvt.rn{.satfinite}.{e2m1x2,e3m2x2,e2m3x2,e4m3x2,e5m2x2}.f32`, reverse widening `cvt.rn.f16x2.{e2m1x2,e3m2x2,e2m3x2}`, and `ue8m0x2` power-of-two block scale conversions:
     - Emit native CDNA4 `f8f6f4` conversion intrinsics on `gfx950` (`MI355X`), and branchless IEEE-754 SWAR bit-manipulation on `gfx942`, `gfx120x`, `gfx11xx`, and `gfx1030`.
3. **Warp leader election, float warp reduction, and single-CTA `cp.async.bulk`**:
   - `elect.sync d|p, membermask`: lower via `@llvm.amdgcn.ballot` + `cttz` first-active-lane election within the logical 32-lane PTX warp (`lane_id & 31` under Wave64 or `2×32` warp-packing).
   - `redux.sync.{add,min,max}.f32` (plus `.NaN` / `.abs` modifiers): complement existing integer `redux.sync` with 5-step butterfly `shfl.down` / DPP Wave32 reduction.
   - Single-CTA 1D `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` and `mbarrier.{init,arrive,expect_tx,try_wait,test_wait}.shared`: lower single-block (`cluster_dim == 1`) bulk tile loads to vectorized cooperative workgroup global-to-LDS copies synchronized at `mbarrier` completion counts; reject multi-CTA distributed-shared-memory (`cluster_dim > 1`) launches cleanly so multi-arch fatbins fall back to `sm_89`/`sm_80` PTX (§3.1).

### 3.4 Forward CUDA Driver/Runtime symbol lookup and clean-room `#33` static-`cudart` boundary

1. **`cuGetProcAddress` / `cuGetProcAddress_v2` forward tolerance**:
   - Strip trailing `_v2`/`_v3`/`_ptsz`/`_ptds` version decorations when resolving newer CUDA 13.x+ runtime queries against ABI-compatible base symbols, and log any unresolved symbol or unrecognized `CUdevice_attribute` once under `AMDA_COMPAT_TRACE=1`.
2. **Static `libcudart_static.a` boundary ([#33](https://github.com/cleett/amda/issues/33))**:
   - Keep `cuGetExportTable` clean-room: when an application queries an undocumented proprietary NVIDIA internal export-table UUID (`6bd5fb6c-...`), log an explicit one-time diagnostic explaining that the binary statically linked `libcudart_static.a` and recommending either dynamic `libcudart.so` linking or `LD_PRELOAD=/opt/amda/lib/libcudart.so.12` (which intercepts non-stripped public `cuda*` runtime symbols before `libcudart_static.a` reaches `cuGetExportTable`).

### 3.5 Track 2 acceptance checks

- Unit tests verifying `gfx1030` reports `6.1` by default and picks `compute_61` PTX out of a `{compute_61, compute_80, compute_89}` fatbin ([#44](https://github.com/cleett/amda/issues/44)), `gfx1100` reports `8.0`, and `gfx942`/`gfx950`/`gfx1201` report `8.9`.
- Multi-arch fatbin fallback test where a `{compute_80, compute_100a}` fatbin contains an unsupported cluster op in `compute_100a` and `LoadedModule` automatically falls back to `compute_80` and executes cleanly.
- `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024)` succeeds on a `64 KiB`-LDS target and runs via `lds_spill` without `CUDA_ERROR_INVALID_VALUE` ([#47](https://github.com/cleett/amda/issues/47)).
- End-to-end Tier-1 PTX + `MockBackend` / `isa_verify` tests for `PTX 8.8`/`9.0` headers, `cvt.rn.satfinite.e2m1x2.f32` / `cvt.rn.f16x2.e2m1x2`, `ue8m0x2`, `elect.sync`, `redux.sync.add.f32`, and 1D `cp.async.bulk` across `gfx942`, `gfx950`, `gfx1201`, and `gfx1030`.

---

## 4. Track 3: Day-0 AMD silicon and Linux kernel bringup (zero GPU allowlists)

Target files:
- [`crates/amda-hal/src/kfd.rs`](../crates/amda-hal/src/kfd.rs) & [`crates/amda-hal/src/device.rs`](../crates/amda-hal/src/device.rs) (replace hardcoded 13-entry `decode_gfx_target_version` error path with family-level synthesis + live KFD sysfs geometry discovery + forward `KfdAbiVersion` minor resilience)
- [`crates/amda-elf/src/elf64.rs`](../crates/amda-elf/src/elf64.rs) & [`crates/amda-compiler/src/backend/amdgpu_isa.rs`](../crates/amda-compiler/src/backend/amdgpu_isa.rs) (runtime `llvm_mcpu` override probe and family-compatible `EF_AMDGPU_MACH` codegen)
- [`crates/amda-cublas/src/tune_table.rs`](../crates/amda-cublas/src/tune_table.rs) & [`crates/amda-compiler/src/aot.rs`](../crates/amda-compiler/src/aot.rs) (geometry-parameterized tile fallback + single-flight first-boot core kernel compilation when `core_builtin.amda-aot` lacks an exact SKU match)
- [`crates/amda-cli/src/main.rs`](../crates/amda-cli/src/main.rs) (`amda doctor` Day-0 synthesized silicon banner and `amda tune --quick` hint)

### 4.1 Allowlist-free `GfxTargetResolution` from KFD sysfs `properties`

```text
KFD node properties (gfx_target_version, simd_count, simd_per_cu, lds_size_in_kb, wave_front_size, num_xcc, cwsr_size)
   │
   ├──► Known exact ver (e.g. 90402, 90500, 120001) ──► Exact IsaTarget + embedded core_builtin.amda-aot fast path
   │
   └──► Unenumerated Day-0 ver (e.g. 90502, 100304, 110502, 120002, 120500)
          ├── 1. Synthesize canonical gfx<maj><min><step> string + map major/minor family -> closest IsaTarget
          ├── 2. Populate 100% of CU count, wave size (32/64), LDS bytes, XCCs, VRAM/GTT, CWSR from KFD sysfs
          ├── 3. Probe host `llc -mtriple=amdgcn-amd-amdhsa -mcpu=<raw_gfx>` once:
          │       • supported by host LLVM -> emit exact native <raw_gfx> ELF64 e_flags
          │       • newer than host LLVM   -> emit family-compatible IsaTarget + log one-time notice
          └── 4. Single-flight compile core math/collective kernels into ~/.cache/amda/ on first launch
```

1. **Family-level ISA synthesis instead of `Err("unrecognized KFD gfx_target_version")`**:
   - Parse `gfx_target_version` into `(major = ver / 10_000, minor = (ver / 100) % 100, step = ver % 100)`.
   - When `ver` is not one of the explicitly enumerated SKUs:
     - `(9, 0, 8)` → `Gfx908` family; `(9, 0, 10..=19)` → `Gfx90a` family; `(9, 4, *)` → `Gfx942` CDNA3 family; `(9, 5..=9, *)` → `Gfx950` CDNA4+ family;
     - `(10, 3, *)` → `Gfx1030` RDNA2 family;
     - `(11, 5, *)` → `Gfx1151` RDNA3.5 APU family; `(11, *, *)` → `Gfx1100` RDNA3 family;
     - `(12, *, *)` → `Gfx1201` RDNA4+ family.
   - Derive every execution-critical hardware parameter directly from KFD sysfs `properties` and `mem_banks` (never from a static per-SKU lookup table): `compute_units = simd_count / simd_per_cu`, `wavefront_size`, `lds_bytes_per_cu = lds_size_in_kb * 1024`, `num_xcc`, `cwsr_size`, `ctl_stack_size`, and unified-memory APU GTT vs discrete HBM/GDDR VRAM capacity.
   - Allow `AMDA_FORCE_GFX_ARCH=gfx...` as an explicit operator override for bringup debugging, while making zero-config boot work automatically.

### 4.2 Geometry-parameterized `tune_table` and first-boot AOT cache population

1. **Geometry-based GEMM / FA2 dispatch fallback ([`tune_table.rs`](../crates/amda-cublas/src/tune_table.rs))**:
   - When no exact `(isa_name, cu_count)` table exists on disk or in embedded defaults, select tile sizes and Split-K / Stream-K factors analytically from `(matrix_core_family, cu_count, lds_bytes_per_cu, num_xcc)` (for example, scaling `Split-K` and `128×64` vs `256×256` thresholds smoothly across `16`-CU APUs, `64`-CU workstation GPUs, and `256+`-CU multi-XCC accelerators, while respecting `lds_bytes_per_cu`).
2. **First-boot single-flight kernel materialization**:
   - If `core_builtin.amda-aot` does not carry prebuilt ELF64 blobs matching the Day-0 SKU's `EF_AMDGPU_MACH` code, `amda-cublas` / `amda-nccl` / `amda-runtime` transparently compile the required family-compatible LLVM-IR / `.s` modules once into `~/.cache/amda/` through M11's `flock` single-flight cache ([`cache.rs`](../crates/amda-compiler/src/cache.rs)). Subsequent launches hit disk cache in microseconds with zero recompilation.
   - `amda doctor` clearly labels synthesized Day-0 targets (`GPU 0: gfx1152 (Day-0 synthesized via gfx1151 RDNA3.5 family, 16 CUs, 64 KiB LDS, Wave32) — run 'amda tune --quick' to persist hardware-timed GEMM tiles`).

### 4.3 Forward Linux `6.13–7.x+` `/dev/kfd` UAPI resilience

Building on M11's Linux `5.15`–`6.12` `kfd_uapi_abi.rs` matrix ([#161](https://github.com/cleett/amda/pull/161)):
- When `AMDKFD_IOC_GET_VERSION` reports `major == 1` and `minor > LATEST_VERIFIED_MINOR` (e.g., Linux `6.14`–`7.x` adding trailing ioctl commands or optional struct extensions), `KfdBackend` continues smoothly using the `>= 1.17` 96-byte `CREATE_QUEUE` ABI (retaining `_IOC_SIZE` `-EINVAL` fallback), probes optional capabilities (`EXPORT_DMABUF`, `SVM`) non-fatally, and surfaces `KFD UAPI: v1.<minor> (forward-compatible >= v1.17 mode)` in `amda doctor`.
- Add newer mainline `kfd_ioctl.h` snapshots to `crates/amda-hal/tests/uapi/` as upstream Linux LTS releases tag.

### 4.4 Track 3 acceptance checks

- Synthetic KFD topology unit tests feeding unseen `gfx_target_version` values (`90502`, `100304`, `110502`, `120002`, `120500`) into `discover_kfd_topology_devices` and `decode_gfx_target_version`: assert `0` hard errors, accurate sysfs-derived `HardwareFeatures`, valid `tune_table` tile selection across `16`, `64`, and `320` CUs, and clean `amda doctor` output.
- Simulated future kernel ABI test (`KfdAbiVersion { major: 1, minor: 25 }`) verifying queue creation, DMA-BUF capability probing, and `amda doctor` forward-mode reporting.

---

## 5. Track 4: Automated 0-day canary radar (`amda audit` CLI and nightly CI)

Target files:
- [`crates/amda-cli/src/main.rs`](../crates/amda-cli/src/main.rs) & `crates/amda-cli/src/audit.rs` (`amda audit` pure-Rust ELF64 `.dynsym` + `.nv_fatbin` + multi-ISA PTX Tier 0/1 offline verifier)
- [`crates/amda-elf/src/elf64.rs`](../crates/amda-elf/src/elf64.rs) (reusable host ELF64 `.dynsym` / `.dynstr` / `DT_NEEDED` reader for `UND` symbol closure auditing)
- `.github/workflows/zero-day-canary.yml` (scheduled nightly + manual `workflow_dispatch` CPU-runner canary testing upstream `llama.cpp`, `PyTorch` nightly + `Triton`, `vLLM`, and `SGLang`)

### 5.1 `amda audit`: zero-GPU offline binary & virtualenv compatibility scanner

Operators and CI jobs need a deterministic command to test whether a brand-new binary, `.so`, directory, or Python `venv` will run on AMDA **without needing physical GPU runners**:

```bash
amda audit /path/to/llama-cli --targets gfx942,gfx950,gfx1201,gfx1100,gfx1030
amda audit /path/to/venv --json -o audit-report.json
```

`amda audit` runs four pure-Rust / host-LLVM checks and exits `0` only when all runnable execution paths are closed:

1. **Dynamic symbol closure (`ELF64 .dynsym` + `DT_NEEDED`)**:
   - Scan every target ELF binary / `.so` for undefined (`SHN_UNDEF`, non-weak) `cu*`, `cuda*`, `cublas*`, `cudnn*`, `cufft*`, `curand*`, `nccl*`, `nvrtc*`, and `nvml*` symbols, verifying each symbol against the exported `.dynsym` table of AMDA's built drop-in shim libraries (`dist/lib/libamda_*.so`).
   - Flag binaries carrying static `libcudart_static.a` signatures (`cuGetExportTable` without `DT_NEEDED: libcudart.so.*`, [#33](https://github.com/cleett/amda/issues/33)) with a dedicated warning and `LD_PRELOAD` remediation hint.
2. **Fatbin & wheel shim inventory**:
   - Scan `.nv_fatbin` / `__nv_relfatbin` streams via `scan_fatbin_stream` ([`fatbin.rs`](../crates/amda-compiler/src/fatbin.rs)): report total fatbins, embedded PTX `compute_*` architectures, SASS-only `sm_*` blobs, and whether SASS-only `.so` files belong to a shimmed PyPI wheel (`flash_attn`, `vllm._C`, `sgl_kernel`, `bitsandbytes`, `xformers`) or an unshimmed closed binary.
3. **Multi-ISA PTX dry-compile & resource check**:
   - For each unique deduplicated PTX module (selected per target SKU using Track 2's `ptx_arch_rank_for_target` + multi-arch fallback), run AMDA's PTX parser → SSA IR → Tier 0 / Tier 1 compilation across every requested `--targets` ISA, recording:
     - Parse / legalization / codegen pass rate (`100%` gate),
     - Static LDS usage vs `lds_bytes_per_cu` and VGPR/AGPR scratch spill count (`private_segment_fixed_size`),
     - Which kernels match native Wave64/Wave32 IR fingerprints vs generic Tier 0/1 PTX.
4. **Structured human + `--json` report**:
   - Emit a concise summary table for interactive users and a machine-diffable JSON schema (`missing_symbols`, `unshimmed_sass_only`, `ptx_compile_errors`, `static_cudart_binaries`, `lds_spill_kernels`, `fingerprinted_kernels`) for CI gates.

### 5.2 Nightly `.github/workflows/zero-day-canary.yml` radar

1. **Zero-GPU GitHub Actions execution (`ubuntu-24.04` CPU runner, scheduled weekly/nightly + `workflow_dispatch`)**:
   - Build AMDA release shims (`cargo build --release --workspace && ./scripts/install_dropin_shims.sh target/release dist/lib`).
   - Audit latest upstream prebuilt artifacts using `amda audit --targets gfx942,gfx950,gfx1201,gfx1100,gfx1030 --json`:
     - Latest upstream `llama.cpp` Ubuntu CUDA `x64` release tarball (`libggml-cuda.so` + `llama-cli`),
     - Latest `PyTorch` CUDA wheel (`libtorch_cuda.so`) + `Triton` wheel,
     - Latest `vLLM` and `SGLang` (`sgl-kernel`) wheels after running `amda python-setup`.
2. **Noise-free automated tracking**:
   - Upload the JSON audit report as a workflow artifact on every run.
   - On any newly missing symbol, unshimmed SASS-only binary, or PTX dry-compile regression (`exit != 0`), automatically open or update a single deduplicated GitHub issue labeled `0-day-radar` containing the exact missing symbol names or PTX instructions—preventing issue spam while giving maintainers a same-day fix list before users encounter the regression.

### 5.3 Track 4 acceptance checks

- `amda audit` passes on AMDA's built `c_*` CUDA test binaries, synthetic multi-arch PTX/SASS-only ELF fixtures, and shimmed vs unshimmed mock `site-packages` layouts, emitting valid `--json` output and non-zero exit codes on injected missing symbols or invalid PTX.
- `.github/workflows/zero-day-canary.yml` lints cleanly and supports manual `workflow_dispatch` runs without GPU secrets.

---

## 6. Rollout order and implementation sequence

| Order | Track | Branch / PR scope | Why this sequence |
| :---: | :--- | :--- | :--- |
| 1 | **Track 3** (Zero-allowlist Day-0 AMD silicon & forward Linux `6.13+` KFD ABI) | `amda-hal`, `amda-elf`, `amda-cublas` (`tune_table.rs`), `amda-cli` (`amda doctor`) | Small, self-contained HAL/tuning blast radius; removes the last hardcoded SKU gate in `kfd.rs` and establishes runtime `HardwareFeatures` synthesis used by Track 2 and Track 4. |
| 2 | **Track 2** (SKU-aware capability, multi-arch fatbin fallback, dynamic LDS tolerance, PTX `8.7–9.x` / Blackwell FP4 / `elect.sync` / `redux.sync.f32` / 1D `cp.async.bulk`) | `amda-compiler` (`fatbin.rs`, `ptx/`, `ir.rs`), `amda-runtime`, `amda-cuda` | Fixes [#44](https://github.com/cleett/amda/issues/44) (`gfx1030` `sm_61` + `64 KiB` LDS) and [#47](https://github.com/cleett/amda/issues/47) (`mmq-few.cu:1303` dynamic shared memory + `m8n8k16`/`ldmatrix`), and ensures Track 4's `amda audit` dry-compiler exercises the SKU-aware fatbin selector and PTX `9.x` opcodes. |
| 3 | **Track 4** (`amda audit` offline ELF/fatbin/PTX verifier & `.github/workflows/zero-day-canary.yml`) | `amda-elf`, `amda-cli` (`audit.rs`), `.github/workflows/zero-day-canary.yml` | Immediately turns `amda audit` into the automated verification harness for Track 1's Python `venv`, `CUDA_HOME`, and wheel-shim additions. |
| 4 | **Track 1** (`amda_cuda_home` / `amda-nvcc` Python `.cu` JIT + `sgl_kernel`, `vllm._C` MoE/FP8, and `flash_attn_3`/`xformers` shims) | `amda-compiler` (`clang.rs`), `scripts/amda-nvcc`, `amda-cuda/include/`, `amda-cli` (`wheel_shims.rs`), `amda-cublas` (`wheel_ops.rs`) | Completes Day-0 out-of-the-box support for `SGLang`, `FlashInfer`, `vLLM` MoE/FP8, and HuggingFace `cpp_extension` JIT, verified end-to-end by `amda audit`. |
