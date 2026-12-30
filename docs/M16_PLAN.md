# M16 Plan: Native AMDA TileLang (`0.1.16+`) & Numba-CUDA (`numba.cuda` / `numba-cuda 0.30+`)

Scope: Enable unmodified upstream PyPI **TileLang `0.1.16+`** (`tvm_ffi` & `cython` backends) and **Numba-CUDA** (both built-in `numba 0.68.1` `numba.cuda` and out-of-tree `numba-cuda 0.30.4`) inside standard CUDA PyTorch venvs to compile natively to AMDGPU Wave64 MFMA / Wave32 WMMA COv5 `.hsaco` binaries and run directly on AMDA's `libcuda.so.1` + `/dev/kfd` AQL rings — with **zero `/opt/rocm`**, **zero `libamdhip64.so`**, **zero `nvcc`**, `torch.version.hip = None`, `torch._inductor.utils.is_rocm() = False`, and **`+0 B` `core_builtin.amda-aot` growth (`11,704,439 B`, `54` entries)**.

Invariants preserved: `std`-only Rust (Edition 2021, zero external crates), `< 20 MiB` Layer 1 core tarball (`17,301,940 B` / `16.50 MiB`), `BAD_LDD=0`, `BAD_MAPS=0` (TileLang's unmodified 22 KB lazy wheel trampoline `site-packages/tilelang/lib/libstub_hip.so` stays completely inert), `DMESG_DELTA=0`, clean-room Apache-2.0 boundary, and linear `main` history.

---

## 1. Problem Statement

Before M16:
- **TileLang `0.1.16`** in a CUDA venv defaulted to `nvcc` PTX targeting `sm_80`/`sm_89`, missing native AMDGPU MFMA/WMMA codegen and failing on CUDA/CUTLASS headers or ROCm-only TVM module loaders (`libstub_hip.so` / `device_api.rocm`).
- **Numba-CUDA** (`numba.cuda` and `numba-cuda 0.30.4`) required `nvvm/lib64/libnvvm.so.4`, `nvvm/libdevice/libdevice.10.bc`, and `libnvJitLink.so.{12,13}` (which was previously a stub), plus `numba-cuda 0.30.4` defaults to `_lto = True` and passes `NVJITLINK_INPUT_LTOIR = 3` and `llvmlite 0.50` quoted intrinsic identifiers.

M16 resolves both ecosystems end-to-end with clean-room Clang HIP headers, an in-process TVM ROCm→CUDA module bridge, a pure-Rust NVVM-IR→AMDGPU COv5 compiler, and working `libnvvm.so.4` / `libnvJitLink.so.{12,13}` shared libraries.

---

## 2. Architecture & Shipped PRs (`#298`–`#308`)

| PR | Merge | Scope |
| --- | --- | --- |
| [`#298`](https://github.com/cleett/amda/pull/298) | `b862e9f` | `amda cc --genco`, `amda_cuda_home/bin/hipcc`, 6 clean-room HIP headers (`hip/hip_runtime.h`, `hip/hip_fp16.h`, `hip/hip_bf16.h`, `hip/amd_detail/amd_warp_functions.h`, `hip/amd_detail/amd_hip_fp8.h`, `rocwmma/rocwmma.hpp`), `HIP_FATBIN_WRAPPER_MAGIC` host bridge forwarding `__hip*` → `__cuda*`. |
| [`#299`](https://github.com/cleett/amda/pull/299) | `7007417` | TileLang `0.1.16+` backend hook in `crates/amda-cli/src/wheel_shims.rs`: `auto`/`cuda` → `hip` target redirection, `amda_cuda_home/bin/hipcc` + SHA-256 `flock` disk cache (`~/.cache/amda/tilelang`), `MakePackedAPI` host-only `hip` → `cuda` rebind, `JITKernel` shared-memory overflow fallback to CUDA/PTX, and `ffi.Module.create.rocm` / `load_from_bytes.{hsaco,hip}` bridge. |
| [`#300`](https://github.com/cleett/amda/pull/300) | `918e324` | Pure-Rust `crates/amda-compiler/src/nvvm_ir.rs` (typed→opaque pointers preserving address spaces, AS 5 `alloca`, `!nvvm.annotations` → `amdgpu_kernel`, NVVM intrinsics, self-contained zero-`libm` pure-IR `@__nv_*` libdevice ops), 13-function `libnvvm.so.4` (`crates/amda-nvrtc/src/nvvm.rs`), and 14-function `libnvJitLink.so.{12,13}` (`crates/amda-compat/src/nvjitlink.rs`). |
| [`#301`](https://github.com/cleett/amda/pull/301) | `bb12f34` | Numba-CUDA fast-path hook for built-in `numba.cuda` and out-of-tree `numba_cuda.numba.cuda`: ensures `CUDA_HOME`, intercepts `CUDACodeLibrary.get_cubin` to compile NVVM IR directly to COv5 `.hsaco` via `amda_compile_nvvm_ir_to_hsaco` (returning raw ELF bytes or `ObjectCode.from_cubin`), and leaves `get_asm_strs()` / inline-PTX fallback intact. |
| [`#302`](https://github.com/cleett/amda/pull/302) | `af4ce7d` | Run-1 live MI300X fixes: `llvm-link` multi-module NVVM IR linking, `ptx_kernel` → `amdgpu_kernel`, 28 cu13 Driver API symbols + `cuArray3DCreate_v2`, HIP/STL/math/cuda-std header parity, `tilelang.carver.arch` / `target` / 2-arg `__launch_bounds__` patches. |
| [`#303`](https://github.com/cleett/amda/pull/303) | `d1d74df` | Run-2 `nvvm_ir.rs` fixes: quoted SSA alloca `.amda_as5` legalization, 4-mode `llvm.nvvm.shfl.sync.i32`, and extern `@__nv_*` preservation for NVPTX PTX output (avoids LLVM 18 NVPTX `fsin` SIGABRT). |
| [`#304`](https://github.com/cleett/amda/pull/304) | `0849e7a` | Run-3 fixes: `device_api.rocm` → `device_api.cuda`, `use_raw_stream` `kDLROCM(10)` → `kDLCUDA(2)`, `wrapper.py` 2-arg `__launch_bounds__`, host `<cstdio>` + device no-op `printf`, `-D__CUDA__=1` on `.cu`, degree-25 `__amda_ld_atan` + 18-term `__amda_ld_erf`. |
| [`#305`](https://github.com/cleett/amda/pull/305) | `fa09f7c` | Run-4 fixes: mapped `__launch_bounds__` → `amdgpu_flat_work_group_size(1, maxT)` on `__AMDGCN__` (eliminated all 90 VGPR spills — **18×–28×** TileLang GEMM speedup!), added `HUGE_VALF`/`HUGE_VAL`, `__shfl_up_sync`, full half/bf16/float device math, `--cubin` + `Hybrid → Ptx` fallback in `clang.rs`, fixed FP64 `ln2_lo`/`pio2_lo` + Taylor terms in `nvvm_ir.rs` (`fp64_max_err` `5.45e-10 → 1.48e-12`), exported `nvrtcGetNumSupportedArchs` & `nvrtcGetSupportedArchs`. |
| [`#306`](https://github.com/cleett/amda/pull/306) | `e10937b` | Run-5 fixes: added `NVJITLINK_INPUT_LTOIR = 3` and `NVJITLINK_INPUT_INDEX = 7` + `.target` detection in `nvjitlink.rs`, removed `_lto` bailout from `_amda_get_cubin`, defined `__CUDACC_VER_*=12.6.85` (enables `<cuda_fp8.h>` without `<cuda_fp4.h>`), added `isnan`/`isinf`, `__cvta_*`, bit/math/rounding/int converters, FP8 raw/vec2 helpers, and `__h{max,min}{2,}{_nan}` for `AMDA_TILELANG_FORCE_CUDA=1`. |
| [`#307`](https://github.com/cleett/amda/pull/307) | `ea6e93f` | Run-6 fixes: unquoted `@"llvm.nvvm.*"` & `@"__nv_*"` in single-module `nvvm_ir.rs` (fixed `numba-cuda 0.30.4` `llvmlite 0.50` quoted intrinsics), copied TVM `source_map["hip"]` → `["cuda"]` in `_amda_rocm_module_create` for TileLang `cython`, added `extern "C" __device__ __assert_fail(...) noexcept` matching glibc for `tl_templates/cuda/debug.h`. |
| [`#308`](https://github.com/cleett/amda/pull/308) | `9f13f6e` | Run-7 fix: exposed `__device__ __forceinline__ constexpr int __builtin_amdgcn_wavefrontsize(void)` on Clang `< 19` (fixing Ubuntu 24.04 Clang 18 `--offload-host-only` pass for `tl_templates/hip/{reduce,scan}.h` in `cython` without colliding with Clang 22 host pass). |

---

## 3. Environment Controls

| Env Var | Default | Effect |
| --- | --- | --- |
| `AMDA_DISABLE_TILELANG_BACKEND=1` | unset (enabled) | Disable TileLang `auto`/`cuda` → `hip` redirection and TVM bridge completely. |
| `AMDA_TILELANG_FORCE_CUDA=1` | unset | Bypass HIP redirection and compile via TileLang's CUDA/PTX path (`sm_80`/`sm_89`). |
| `AMDA_DISABLE_TILELANG_CACHE=1` | unset | Disable SHA-256 disk caching in `<AMDA_CACHE_DIR>/tilelang/`. |
| `AMDA_TRACE_TILELANG_BACKEND=1` | unset | Log target redirects, `ffi.Module.create.rocm` bridging, and disk cache hits/stores. |
| `AMDA_DISABLE_NUMBA_BACKEND=1` | unset (enabled) | Disable Numba-CUDA hooks completely. |
| `AMDA_NUMBA_FORCE_PTX=1` | unset | Bypass native NVVM-IR → COv5 `.hsaco` fast-path and compile via `libnvvm` PTX → `libnvJitLink`. |
| `AMDA_TRACE_NUMBA_BACKEND=1` | unset | Log native COv5 `.hsaco` compiles, inline-PTX fallbacks, and skip reasons. |

---

## 4. Verified `1× MI300X` Exit-Gate Table (Run 8, `9f13f6e`)

Full live telemetry, package versions, and `llvm-readobj --notes` register metadata live in [`gfx942-20261230-9f13f6e.md`](hardware_reports/gfx942-20261230-9f13f6e.md).

| Gate | Target | Run 8 (`9f13f6e`) Result | Status |
| --- | --- | --- | --- |
| `core_builtin.amda-aot` | `11,704,439 B` (`+0 B`) | `11,704,439 B` (`+0 B`, `54` entries) | **PASS** |
| Core tarball size | `< 20 MiB` (`20,971,520 B`) | `17,301,940 B` (`16.50 MiB`) | **PASS** |
| Zero `/opt/rocm` & `libamdhip64.so` | `BAD_LDD=0`, `BAD_MAPS=0` | `M16_BAD_LDD=0`, `bad_maps=0` (all 9 suites; `libstub_hip.so` inert) | **PASS** |
| Kernel fault delta | `DMESG_DELTA=0` | `M16_DMESG_DELTA=0` (`0 -> 0`) | **PASS** |
| TileLang `tvm_ffi` cold (`rocm10.2` vs `AMDA`) | `6/6` vs `6/6` | `6/6` vs `6/6` — FA FP16 **`154.21 TF/s` (`1.48×` ROCm)**, FA BF16 **`70.51 TF/s` (`1.08×` ROCm)**, GEMM BF16 **`356.11 TF/s` (`0.97×`)**, GEMM FP16 **`288.44 TF/s` (`0.87×`)**, `0 B` scratch | **PASS** |
| TileLang `tvm_ffi` warm SHA-256 cache | `2/2` faster compile | `2/2` — `vecadd` `924.3 → 441.6 ms` (`2.09×`), `gemm_f16` `1536.5 → 1042.7 ms` (`1.47×`) | **PASS** |
| TileLang `cython` backend | `3/3` | `3/3` — `vecadd` `0.0541 ms`, `gemm_f16` **`278.22 TF/s`**, `fa_f16` **`154.47 TF/s`** (`cos=1.0`) | **PASS** |
| TileLang `AMDA_TILELANG_FORCE_CUDA=1` | `1/1` | `1/1` — `vecadd` `0.0414 ms` (`max_err=0.0`) | **PASS** |
| Built-in `numba.cuda` (`numba 0.68.1`) | `10/10` HSACO + `5/5` PTX | `10/10` (`cov5=10`, `inl_ptx=1`) + `5/5` — GEMM **`0.2984 ms` (`37.4×` vs PTX)**, `fp64=1.48e-12` | **PASS** |
| Out-of-tree `numba-cuda 0.30.4` | `10/10` HSACO + `5/5` PTX | `10/10` (`cov5=10`, `inl_ptx=1`) + `5/5` — GEMM **`0.2237 ms` (`46.8×` vs PTX)**, `vecadd` `2,866.5 GB/s`, `fp64=1.48e-12` | **PASS** |
| Cached TileLang `.hsaco` scratch spill | `0 B/lane` on all kernels | `.private_segment_fixed_size: 0` on `6/6` cached `.hsaco`s | **PASS** |
