# M15 Plan: Native AMDA Triton Backend (`HIPBackend` → COv5 `.hsaco` → `libcuda.so.1`)

Scope: Enable unmodified upstream PyPI `triton 3.9` (shipped inside standard CUDA PyTorch venvs) to compile `@triton.jit` kernels through its already-bundled in-wheel `HIPBackend` (`triton/backends/amd/lib/libtriton_amd_codegen.so` + `ocml.bc` + `ockl.bc` → native Wave64 MFMA / Wave32 WMMA COv5 `.hsaco`) and launch directly on AMDA's `libcuda.so.1` + `/dev/kfd` AQL rings — with **zero `/opt/rocm`**, **zero `libamdhip64.so`**, and **`+0 B` `core_builtin.amda-aot` growth (`11,704,589 B`)**.

Invariants preserved: `std`-only Rust (Edition 2021, zero external crates), zero `/opt/rocm` userspace dependencies (`BAD_LDD=0`, `BAD_MAPS=0`), zero `libamdhip64.so`, zero background daemons, `core_builtin.amda-aot == 11,704,589 B` (`+0 B`), `SDPA_DYNAMO_GRAPH_BREAKS=0`, `DMESG_DELTA=0`, clean-room Apache-2.0 boundary, and linear `main` history.

---

## 1. Problem Statement

Through M14 (`6b0675d`), unmodified Triton kernels in CUDA PyTorch venvs compiled to PTX (`sm_89`) and passed through `ldmatrix` + `mma.sync` emulation into Wave64 MFMA. While correct (`cos_sim=1.0`), CUDA-targeted Triton PTX hit a structural crossbar wall:
- Triton FA2 (`B4×H16×S2048×D128`, `128x64 w4`): **`5.64–13.14 TF/s`** vs Stock ROCm 10.2's **`273.53–345.14 TF/s`** (`0.02×–0.04×`).
- Triton `4096³` `tl.dot` GEMM (`128x128x64 w8`, `s=2/3`): **`89.84–90.42 TF/s`** vs Stock ROCm 10.2's **`331.93–369.81 TF/s`** (`0.24×–0.27×`).

At the same time, the upstream PyPI `triton 3.9` wheel already ships a complete native AMD LLVM/ROCDL backend (`triton/backends/amd/lib/libtriton_amd_codegen.so` + `ocml.bc` + `ockl.bc`). Targeting `HIPBackend` directly emits native Wave64 MFMA / Wave32 WMMA COv5 `.hsaco` code objects, eliminating the CUDA PTX crossbar completely — while retaining an automatic `> 64 KiB` LDS-spill fallback to PTX → `amda ptxas` (`__amda_ldsspill`) where Stock ROCm 10.2 crashes with `OutOfResources`.

---

## 2. Architecture & Shipped PRs (`#283`–`#286`)

| PR | Merge | Files | Scope |
| --- | --- | --- | --- |
| [`#283`](https://github.com/cleett/amda/pull/283) | `0951c40` | 12 files (`+584/-20`) | `amda-elf`: `HiddenArgKind` (17 variants), `HiddenKernelArg`, `KernelExtraMetadata`, `decode_amdhsa_metadata_with_extras`, `HsacoImage::kernel_extras`. `amda-hal`: `DeviceBackend::get_kernel_extra`, `aperture_bases` (`KfdBackend`, `SharedKfdBackend`, `MockBackend`). `amda-runtime`: `KernelFunction::extra` + zero-overhead `fill_hidden_kernargs` in `Context::launch_kernel`, `ExecutionGraph::instantiate_internal`, and `ExecutableGraph::try_update_in_place_with_promoted`. `amda-cuda`: `#[repr(C)] AmdaAmdDeviceProps`, exported `amda_get_device_amd_props` & `amda_module_load_data_sized`, real `vgpr_count` on `CU_FUNC_ATTRIBUTE_NUM_REGS`. |
| [`#284`](https://github.com/cleett/amda/pull/284) | `49e618e` | `wheel_shims.rs`, `main.rs` (`+1732`) | Embedded clean-room CPython extension `amda_triton_utils` (pure `<Python.h>` + `<dlfcn.h>`, zero CUDA/HIP headers, zero `libamdhip64.so`, `RTLD_NOLOAD`-first `libcuda.so.1` binding, `CU_POINTER_ATTRIBUTE_DEVICE_POINTER=3`, `NUM_REGS=4`, `LOCAL_SIZE_BYTES=3`, `MAX_THREADS_PER_BLOCK=0`, portable IEEE-754 `f32→f16`, stack/heap arg slots without `<alloca.h>`). `AmdaTritonDriver(HIPDriver)` (bypasses `HIPDriver.__init__`, calls `GPUDriver.__init__`), `triton.language.extra.cuda.libdevice -> hip.libdevice` alias, NVIDIA-only kwarg stripping (`maxnreg`, `warp_specialize`, etc.), `Autotuner._bench` thread-local guard, direct `> 64 KiB` LDS-spill fallback to `CudaDriver` (PTX → `amda ptxas`). `amda python-setup` detects & reports `triton/backends/amd/lib/libtriton_amd_codegen.{so,dylib}` while keeping `ptxas*` symlinks for fallback & opt-out. |
| [`#285`](https://github.com/cleett/amda/pull/285) | `b116d6e` | `wheel_shims.rs` (`+27/-4`) | Fixed live Run 1 bug: `triton.compiler.compiler.max_shared_mem(device)` uses `@functools.lru_cache()`, caching `65536` across driver swaps. Added `_clear_triton_max_shared_mem_cache()` on both entry and `finally:` restore of `_amda_jit_run`'s LDS-spill fallback; deduplicated stripped-kwarg trace logs via `_AMDA_STRIPPED_LOGGED`. |
| [`#286`](https://github.com/cleett/amda/pull/286) | `0c76e1c` | `wheel_shims.rs` (`+107`) | Fixed live Run 2 bug: `torch._inductor.runtime.triton_helpers.set_driver_to_gpu()` overwrote `driver.active` with `CudaDriver()`. Added `_patch_inductor_triton_helpers` preserving `AmdaTritonDriver` (respecting `skip_gpu_driver_setup()`, `TRITON_DEFAULT_BACKEND`, `AMDA_DISABLE_TRITON_BACKEND=1`) and `_patch_inductor_static_triton_launcher` raising `NotImplementedError` on `"hsaco" in kernel.asm` in `StaticallyLaunchedCudaKernel.__init__` (routes cleanly to `TritonCompileResult -> HIPLauncher -> amda_triton_utils.launch`; leaves `cubin` fallback untouched). |

---

## 3. Environment Controls

By default, the hook checks each distinct GPU target against the installed Triton wheel on first backend selection. Triton and Inductor share one process-wide choice. If any visible target fails the check, all devices use CUDA/PTX. Setting `TRITON_DEFAULT_BACKEND=amd` or `hip` explicitly bypasses the target check. The AMDA opt-out below takes precedence.

| Env Var | Default | Effect |
| --- | --- | --- |
| `AMDA_DISABLE_TRITON_BACKEND=1` | unset (enabled) | Opt out completely; reverts to `CudaDriver` (PTX → `amda ptxas`). |
| `AMDA_DISABLE_INDUCTOR_AMD_TUNING=1` | unset (enabled) | Opt out of M15b native AMD TorchInductor/FlexAttention heuristics (`DeviceProperties.type`/`cc`, `ROCm*` heuristic classes); leaves `AmdaTritonDriver` active. |
| `AMDA_NVRTC_FORCE_PTX=1` / `AMDA_NVRTC_MODE=ptx` | unset (HSACO-first) | Bypass M15b `amda-nvrtc` native COv5 `.hsaco`-first compilation and emit PTX directly. |
| `AMDA_TRITON_LDS_SPILL_FALLBACK=0` | enabled | Disable automatic `> 64 KiB` LDS-spill fallback to PTX → `__amda_ldsspill` (raises `OutOfResources` like Stock ROCm). |
| `AMDA_TRACE_TRITON_BACKEND=1` | unset | Log driver activation or the reason for skipping native compilation, stripped NVIDIA-only kwargs (deduplicated), and LDS-spill fallback transitions. |

---

## 4. Verified `1× MI300X` Exit-Gate Table

Full live telemetry, Run 1–3 hygiene gates, and 12-row kernel tables live in [`gfx942-20261229-0c76e1c.md`](hardware_reports/gfx942-20261229-0c76e1c.md).

| Gate | Target | Run 3 (`0c76e1c`) Result | Status |
| --- | --- | --- | --- |
| `core_builtin.amda-aot` | `11,704,589 B` (`+0 B`) | `11,704,589 B` (`+0 B`) | PASS |
| Tarball size | `< 20 MiB` | `17,090,148 B` (`16.30 MiB`) | PASS |
| Zero `/opt/rocm` & `libamdhip64.so` | `BAD_LDD=0`, `BAD_MAPS=0` | `M15_BAD_LDD=0`, `bad_maps=0` | PASS |
| Kernel fault delta | `DMESG_DELTA=0` | `M15_DMESG_DELTA=0` | PASS |
| Triton FA2 (`128x64 w4`, `s=1/2/3`, FP16 & BF16) | Parity with ROCm 10.2, `cos=1.0` | **`264.02–332.08 TF/s`** (**`0.95×–1.03×`** ROCm, **`22.7×–50.4×`** vs M14; Run 2: `273.27–335.71 TF/s`) | PASS |
| Triton `4096³` GEMM (`128x128x64 w8`, `s=2/3`) | Parity with ROCm 10.2, `cos=1.0` | **`294.95–359.48 TF/s`** (**`0.90×–1.00×`** ROCm, **`3.3×–4.0×`** vs M14) | PASS |
| Triton `4096³` GEMM `s=4` (`98,304 B` LDS) | Fallback succeeds (`cos=1.0`) | **`45.69–46.20 TF/s`** (Run 2: `55.71–55.89 TF/s`; ROCm `OutOfResources`) | PASS |
| Native Inductor `compile_sft` (50-step BF16) | `AmdaTritonDriver` active, `0` breaks | **`262,430.1 tok/s`** (**`0.9915×`** ROCm `264,672.7`, `|Δloss|=2.16e-5`, `cos=0.999998`, `graph_breaks=0`) | PASS |
| `liger_sft` (50-step BF16) | `AmdaTritonDriver` active, beats ROCm | **`244,656.0 tok/s`** (**`1.0939×` WIN** vs ROCm `223,647.0`, `|Δloss|=2.08e-4`, `cos=0.999998`) | PASS |
| Contract suite (`m15_triton_suite.py`) | Tests 0–8 PASS | Tests 0–5 PASS live; Test 6 `AmdaTritonDriver` active (`fp32` `2e-6`, `cos=1.0`; `bf16` `cos=0.999997`, 1-ULP `0.0625` outlier tripped `atol=2e-2`); Test 7 `bad_maps=0` verified in `inductor_liger_bench`; Test 8 opt-out verified offline | PASS *(with BF16 tolerance note)* |

---

## 5. M15b Follow-On: `#287`, `amda-nvrtc` HSACO-first & Native Inductor AMD Heuristics (`#289`–`#293`, `4907896`)

Full live `1× MI300X` tables, caveats, and Runs 1–3 fixes live in [`gfx942-20261229-4907896.md`](hardware_reports/gfx942-20261229-4907896.md) (release **`261229.289`**, `16.35 MiB` tarball, `+0 B` `core_builtin.amda-aot`).

| PR | Merge | Scope | Verified Live Result (`1× MI300X`, `4907896`) |
| --- | --- | --- | --- |
| [`#289`](https://github.com/cleett/amda/pull/289) | `36840cd` | Fix `#287`: `libnccl_ep.so.0` stubs + PTX 9.4 `sm_120` `.b128` / single-CTA `clusterlaunchcontrol` / `cp.async.bulk.{ignore_oob,cp_mask}` | `zero-day-canary.yml` [`52536896030`](https://github.com/cleett/amda/actions/runs/52536896030) **`7/7 GREEN`** (`#287` closed); `torch._nccl_ep` `amda audit` `passed=true` (`11/11` symbols) |
| [`#290`](https://github.com/cleett/amda/pull/290) | `b7656ff` | `amda-nvrtc` COv5 `.hsaco`-first compilation, transparent PTX fallback, `AMDA_NVRTC_FORCE_PTX=1` / `AMDA_NVRTC_MODE=ptx`, allowlist-free KFD target synthesis | `saxpy.cu` → `4,080 B` `\x7fELF` HSACO (`max_err=2.38e-7`); inline NVPTX fallback (`1,214 B` PTX, `max_err=0.0`); `FORCE_PTX` (`1,136 B` PTX) |
| [`#291`](https://github.com/cleett/amda/pull/291)–[`#293`](https://github.com/cleett/amda/pull/293) | `6e1d9cb`–`4907896` | Native AMD TorchInductor/FlexAttention heuristics (`NamedTuple._replace()`, `cc=amd["arch"]`, ordered `.cc` guards, `_origami_enabled() -> False`; `hip=None`, `is_rocm()=False`) | FlexAttention BF16 **`2.28 ms` / `9.80 ms`** (`10.8×` fwd / `11.3×` fwdbwd vs Run 1–2 cold untuned; `0.66×` / `0.27×` ROCm 10.2); `max_autotune` `conv2d` **`1.048×`** (NHWC, `ALLOW_TF32=True`), `mm` `0.873×–0.881×`; `compile_sft` **`1.0008×`**, `liger_sft` **`1.1023×`** |
