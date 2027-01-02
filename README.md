# AMDA

Run unmodified NVIDIA CUDA binaries on AMD GPUs without ROCm, `nvcc`, or external Rust crates.

## What it is

AMDA is a clean-room GPU runtime and compiler written in `std`-only Rust. Point `LD_LIBRARY_PATH` at it (or wrap a command with `amda-run`) and unmodified CUDA, cuBLAS, cuBLASLt, NCCL, and NVML binaries talk straight to the Linux kernel through `/dev/kfd`, 64-byte HSA AQL queues, and xGMI or PCIe peer mappings.

You don't need a 10 to 25 GB `/opt/rocm` install. The standalone core runtime is `< 20 MiB` as a tarball (`amda-core-linux-x86_64.tar.gz`, `16.35 MiB`) or `~9.4 MiB` as a Debian/Ubuntu `.deb`, with `54` pre-compiled multi-SKU AMDGPU HSACO modules (`11.16 MiB` LZ4 across 7 ISA targets) shipped once under `share/amda/aot/`. Existing `sm_61` through `sm_90` CUDA binaries and upstream wheels (`PyTorch 2.16` `cu130` / `2.17` `cu134`, `Triton 3.9`, `vLLM 0.36` V1, `sgl_kernel 0.3.21`, `llama.cpp`, and custom `.cu`/PTX apps) run without recompilation against drop-in `libcuda.so.1`, `libcudart.so.12`/`.13`, `libcublas.so.12`/`.13`, `libcublasLt.so.12`/`.13`, `libnvblas.so.{11,12,13}`, `libnccl.so.2`, `libnccl_ep.so.0`, `libnvrtc.so.12`/`.13`, `libcurand.so.10`, `libcudnn.so.9`, `libcufft.so.{11,12}`, and `libnvidia-ml.so.1` shims. When you do want to build `.cu` files from source, `amda cc` and [`scripts/amda-nvcc`](scripts/amda-nvcc) compile directly to AMDGPU ELF64 with upstream Clang instead of `nvcc`.

Cold kernel compilation goes through a pure-Rust Tier 0 native ISA JIT in `54–134 µs`, and pre-baked single-doorbell AQL graphs dispatch in roughly `4.8 µs`. Heavy math paths use hand-scheduled CDNA3 `.s` (`SIA3`) GEMMs, INT8-MFMA `MMQ` kernels, whole-layer LLM graph fusion, and direct 8-rank xGMI4 collectives.

## Performance summary

See [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) for the full up-to-date scorecard (including open gaps and cross-SKU comparisons). Numbers below come from back-to-back runs on the same hardware against Stock ROCm (`10.2` / `7.17.26434` for `ggml-hip`, `hipBLASLt`, and `RCCL`; `torch 2.14+rocm7.1` for PyTorch, Triton 3.9, and MIOpen; `torch 2.14+rocm10.1` for `vLLM 0.36.0`). In every row, AMDA is running an unmodified CUDA binary (`sm_61`, `llama.cpp` `b13146` / `b13603` `sm_89`, or upstream `torch 2.16+cu130` / `2.17+cu134` wheels) with no `/opt/rocm` userspace libraries loaded. Production `vllm serve` results live in [`docs/VLLM_BENCHMARKS.md`](docs/VLLM_BENCHMARKS.md) (reproducible via [`scripts/bench_vllm.py`](scripts/bench_vllm.py)); `llama.cpp` benchmarks standardize on `Qwen4-35B-A3B` variants via [`scripts/bench_qwen4.sh`](scripts/bench_qwen4.sh); older `Qwen2.5`/`Qwen3.8` models and prior progression runs live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Workload | Hardware | AMDA | Stock ROCm | Speedup / parity | Report |
| --- | --- | ---: | ---: | ---: | --- |
| 8× `AllReduce` `4 KiB` / `256 KiB` (`f16`) | 8× MI300X OAM | `18.97` / `26.11 µs` | `180.1` / `184.6 µs` | `7.1×–9.5×` faster | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| 8× Fused TP Decode (`4096×512` `f16`) | 8× MI300X OAM | `32.64 µs` (`fused-pipe`) | `196.20 µs` (`hip-graph`) | `6.0×` faster | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| 8× `AllReduce` `128 MiB` (`f32`) | 8× MI300X OAM | `275.95 GB/s` | `269.19 GB/s` | `1.03×` xGMI parity | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| `vLLM 0.36.0` `Muse-Glimmer-1.5-30B` + DFlash-2 `k=15` | 1× MI300X VF | **`133.28 tok/s`** (`22.340 ms/step`) | `111.30 tok/s` (`23.692 ms/step`, `rocm10.1`) | **`+19.8%` WIN** (`-1.35 ms/step`) | [`VLLM_BENCHMARKS`](docs/VLLM_BENCHMARKS.md), [`261231.323`](https://github.com/cleett/amda/releases/tag/261231.323) |
| `vLLM 0.36.0` `Muse-Glimmer-1.5-30B` BF16 Base | 1× MI300X VF | **`67.02 tok/s`** (`14.858 ms/step`) | `63.76 tok/s` (`15.645 ms/step`, `rocm10.1`) | **`+5.1%` WIN** (`-0.79 ms/step`) | [`VLLM_BENCHMARKS`](docs/VLLM_BENCHMARKS.md), [`261231.323`](https://github.com/cleett/amda/releases/tag/261231.323) |
| `vLLM 0.36.0` `Qwen4-35B-A3B-FP8` (pure `amd/` path) | 1× MI300X VF | **`162.41 tok/s`** (`31.54 ms` TTFT) | `144.02 tok/s` (`37.32 ms` TTFT, `rocm10.1`) | **`+12.8%` WIN** (`-5.78 ms` TTFT) | [`VLLM_BENCHMARKS`](docs/VLLM_BENCHMARKS.md), [`261231.323`](https://github.com/cleett/amda/releases/tag/261231.323) |
| PyTorch `SDPA` (`f16`, `b2×h32×s2048` / `b4×h32×s1024`) | 1× MI300X VF | **`240.3`** / **`207.5 TF/s`** | `221.4` / `175.3 TF/s` | **`1.09×`–`1.20×` WIN** | [`ecda250`](docs/hardware_reports/gfx942-20261227-ecda250.md), [`#231`](https://github.com/cleett/amda/pull/231) |
| Triton `RMSNorm` (`4096×4096` `bf16`) | 1× MI300X VF | **`16.5 µs`** | `21.7 µs` | **`1.31×` WIN** | [`ecda250`](docs/hardware_reports/gfx942-20261227-ecda250.md) |
| Triton `FA2` (`B4×H16×S2048×D128`, `128x64 w4`, native M15 `HIPBackend`) | 1× MI300X VF | **`264.0–335.7 TF/s`** (`0.41–0.52 ms`) | `262.0–335.9 TF/s` (`rocm10.2`) | **`0.95×–1.03×` parity** (**`22.7×–50.4×`** vs M14) | [`0c76e1c`](docs/hardware_reports/gfx942-20261229-0c76e1c.md), [`#283`](https://github.com/cleett/amda/pull/283)–[`#286`](https://github.com/cleett/amda/pull/286) |
| Triton `4096³` GEMM (`128x128x64 w8`, native M15 `HIPBackend`) | 1× MI300X VF | **`295.0–363.1 TF/s`** (`45.7–55.9` @ `96 KiB`) | `325.5–372.1 TF/s` (`OOR` @ `96 KiB`) | **`0.90×–1.00×` parity** (**`3.3×–4.0×`** vs M14) | [`0c76e1c`](docs/hardware_reports/gfx942-20261229-0c76e1c.md), [`#283`](https://github.com/cleett/amda/pull/283)–[`#286`](https://github.com/cleett/amda/pull/286) |
| PyTorch `FP8` `_scaled_mm` `8192³` | 1× MI300X VF | **`1,153–1,211 TF/s`** | `1,085–1,120 TF/s` (`rocm7.1`) | **`1.06×–1.08×` WIN** | [`ecda250`](docs/hardware_reports/gfx942-20261227-ecda250.md) |
| `cuDNN` (`11/22` beat MIOpen) | 1× MI300X VF | up to **`3.22×`**, `grp4` **`0.97×`**, `fused_add_relu` **`0.92×`** | MIOpen (`rocm7.1`) | **`11/22` WIN (`up to 3.22×`)** | [`ecda250`](docs/hardware_reports/gfx942-20261227-ecda250.md), [`#231`](https://github.com/cleett/amda/pull/231) |
| M13–M17 Fine-Tuning (`liger_sft` / `compile_sft` / `lora128` / `lora256`) | 1× MI300X VF | **`235.4k`** / **`255.3k`** / **`146.5k–148.0k`** / **`265.9k–268.4k tok/s`** | `218.0k` / `259.8k` / `155.3k` / `292.2k` (`rocm10.2`) | **`1.08×` WIN** / **`0.98×`** / `0.94×–0.95×` / `0.91×` (`cos>=0.999987`, `|Δloss|<=0.000208`) | [`3c023e7`](docs/hardware_reports/gfx942-20261230-3c023e7.md), [`#310`](https://github.com/cleett/amda/pull/310)–[`#314`](https://github.com/cleett/amda/pull/314) |
| Inductor FlexAttention BF16 & `max_autotune` Conv2d (M17) | 1× MI300X VF | **`0.811 ms` fwd / `2.799 ms` fwdbwd**; **`0.208 ms`** conv2d (`186.0 TF/s`) | `1.527 ms` / `2.592 ms`; `0.232 ms` (`rocm10.2`) | **`1.88×` WIN** fwd / **`0.93×`** fwdbwd; **`1.12×` WIN** conv2d (`cos=1.0`) | [`3c023e7`](docs/hardware_reports/gfx942-20261230-3c023e7.md), [`#310`](https://github.com/cleett/amda/pull/310), [`#313`](https://github.com/cleett/amda/pull/313) |
| Skinny / Non-Square GEMMs + `amda tune` Beam (M17) | 1× MI300X VF | `8/8` skinny 32/64 **`1.04×–1.14×`**; `4096×256` f16 **`41.4 µs`**; `4096³` f16 **`254.2 µs`** | `rocm10.2` (`23.7–27.9 µs`, `44.9 µs`, `264.8 µs`) | **`1.04×–1.14×` WIN** skinny; **`1.09×` WIN** `4096×256` f16; **`1.04×` WIN** `4096³` f16 | [`3c023e7`](docs/hardware_reports/gfx942-20261230-3c023e7.md), [`#312`](https://github.com/cleett/amda/pull/312)–[`#314`](https://github.com/cleett/amda/pull/314) |
| TileLang `0.1.16` `FA` / `GEMM` (`tvm_ffi`, M16) | 1× MI300X VF | **`154.2` / `70.5 TF/s`** (FA F16/BF16); **`288.4` / `356.1 TF/s`** (GEMM) | `104.0` / `65.1`; `329.8` / `367.8 TF/s` (`rocm10.2`) | **`1.48×` / `1.08×` WIN** (FA); `0.87×` / `0.97×` (GEMM); **`1.4×–3.0×` faster compile** | [`9f13f6e`](docs/hardware_reports/gfx942-20261230-9f13f6e.md), [`#298`](https://github.com/cleett/amda/pull/298)–[`#308`](https://github.com/cleett/amda/pull/308) |
| Numba-CUDA `0.68.1` / `numba-cuda 0.30.4` (M16) | 1× MI300X VF | **`0.298`** / **`0.224 ms`** (`tiled_gemm_1024` COv5 HSACO) | `11.17` / `10.47 ms` (`FORCE_PTX`) | **`37.4×` / `46.8×` vs PTX** (`10/10` + `10/10`, `fp64=1.48e-12`) | [`9f13f6e`](docs/hardware_reports/gfx942-20261230-9f13f6e.md), [`#300`](https://github.com/cleett/amda/pull/300)–[`#307`](https://github.com/cleett/amda/pull/307) |
| M14 PTX Micro-Bench (`batch=20`) | 1× MI300X VF | **`bf16_softmax` `7.49 µs` (`2.15×`)**; `bf16_add_2.1M` **`1.67×`**, `f32_sum` **`1.24×`** | `rocm10.2` | **`2.15×` WIN** softmax; `cos=1.0`, `0` faults | [`6b0675d`](docs/hardware_reports/gfx942-20261229-6b0675d.md), [`#277`](https://github.com/cleett/amda/pull/277)–[`#281`](https://github.com/cleett/amda/pull/281) |
| `Qwen4-35B-A3B Q8_0` 1-GPU (`pp512` / `tg128`, `b13603` / `b13146`) | MI300X (DO) | **`7,641.4`** / **`138.7`** (`b13603`); **`7,846.8`** / **`137.4`** (`b13146`) | `6,860.8` / `136.2`; `6,666.3` / `137.4` (`ggml-hip`) | **`+11.4%` / `+1.9%`**; **`+17.7%` / `100.0%`**, `0` faults | [`v36`](https://github.com/cleett/amda/pull/138) |
| `Qwen4-35B-A3B UD-Q4_K_M` 1-GPU (`pp512` / `tg128`, `b13603` / `b13146`) | MI300X (DO) | **`7,539.0`** / **`133.8`** (`b13603`); **`7,782.9`** / **`133.3`** (`b13146`) | `6,902.0` / `132.4`; `6,732.5` / `131.9` (`ggml-hip`) | **`+9.2%` / `+1.1%`**; **`+15.6%` / `+1.0%`**, `0` faults | [`v36`](https://github.com/cleett/amda/pull/138) |
| `Qwen4-35B-A3B Q8_0` 8× DP (`444.2B` params) | 8× MI300X OAM | `770.9 tok/s` (`31,339` pp) | n/a (`129.5` 1-GPU) | `0` failures (`25/25` soak) | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| `4096³` BF16 / FP8 GEMM | MI325X | `834.1` / `1,488.5 TF/s` | `828.8` / `1,499.1 TF/s` | `1.01×` / `0.99×` | [`m87`](docs/hardware_reports/gfx942-20261215-m87.md) |
| 8× Node FP8 GEMM (`200` iters) | 8× MI300X OAM | `10.133 PFLOP/s` | n/a | `1.27–1.31 PF/s` per GPU | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| `4096³` FP16 / FP8 GEMM (`gfx950` asm DB-LDS) | MI355X | `1,435.9` / `2,769.6 TF/s` | `1,750.6` / `2,898.1 TF/s` | `0.82×` / `0.96×` (`+21%` / `+53%` vs `#42`) | [`#46`](https://github.com/cleett/amda/pull/46) |
| GQA FlashAttention-2 (`28Q/4KV`) | MI325X / MI300X | `264.9` / `260.7 TF/s` | n/a | `0` accuracy failures | [`BENCHMARKS.md`](docs/BENCHMARKS.md) |

## Tested hardware

AMDA has no GPU allowlists and generates code for datacenter CDNA, consumer RDNA, and unified-memory APUs. Here is what has actually run on silicon: CDNA3 (`gfx942`: MI300X and MI325X) is verified by us on live `/dev/kfd` hardware, and community testers have verified CDNA4 (`gfx950`), RDNA2 (`gfx1030`, `gfx1032`), RDNA3/3.5 (`gfx1100`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151`), and RDNA4 (`gfx1201`) on their own machines.

| GPU family | Targets | Verification status | Results |
| --- | --- | --- | --- |
| 8× AMD Instinct MI300X OAM (`gfx942`, `1.536 TiB` HBM3, `56` xGMI links) | `gfx942` | Live `/dev/kfd` bare metal ([Hot Aisle](https://hotaisle.xyz)) | `10.13 PF/s` FP8, `18.97 µs` 4 KiB AllReduce, `724.6 tok/s` 8× 27B Q4_0 (`delta=0` `dmesg` faults) |
| 1× AMD Instinct MI300X VF (`gfx942`, `192 GiB` HBM3) | `gfx942` | Live `/dev/kfd` cloud VM (AMD DevCloud) | `1.28×` ROCm on 0.5B decode, `1.19×` on 7B prefill, `251.7 TF/s` `1024³` FP16 (`1.07×`); unmodified `PyTorch 2.16`/`2.17` + `Triton 3.9` + `vLLM 0.35` V1 with `SDPA` `1.09×–1.20×`, `Triton` RMSNorm `1.31×`, `cuDNN` `11/22` winning up to `3.22×`, `NN` `2048³`/`4096³` `0.88×`/`0.94×`, FP8 `8192³` `1.06×–1.08×`; M13–M15 fine-tuning `liger_sft` **`1.09×–1.10×`**, `compile_sft` **`0.99×`** (`262.4k` native Inductor), `lora128` `0.96×–0.97×`, `lora256` `0.91×`, `qlora` `0.28×` VRAM (`cos>=0.999987`), Wave64 `bf16_softmax_2048x2048` **`2.15×` WIN** (`7.49 vs 16.07 µs`), `fa2_fwd_train_d256_bf16` **`-12.6%`** (`117.23 µs`), M15 native Triton FA2 **`264.0–335.7 TF/s`** (**`0.95×–1.03×` ROCm**, **`22.7×–50.4×`** vs M14) & `4096³` GEMM **`295.0–363.1 TF/s`** (**`0.90×–1.00×` ROCm**, `s=4` `96 KiB` fallback **`45.7–55.9 TF/s`** where ROCm OORs) ([`m10-1x`](docs/hardware_reports/gfx942-20261217-m10-1x.md), [`ecda250`](docs/hardware_reports/gfx942-20261227-ecda250.md), [`653f700`](docs/hardware_reports/gfx942-20261229-653f700.md), [`6b0675d`](docs/hardware_reports/gfx942-20261229-6b0675d.md), [`0c76e1c`](docs/hardware_reports/gfx942-20261229-0c76e1c.md)) |
| 1× AMD Instinct MI325X (`gfx942`, `256 GiB` HBM3E) | `gfx942` | Live `/dev/kfd` cloud VM (AMD DevCloud) | `834.1 TF/s` `4096³` BF16 (`1.01×` ROCm), `1,488.5 TF/s` FP8, `264.9 TF/s` GQA FA2 |
| 1× AMD Instinct MI355X OAM (`gfx950`, `288 GiB` HBM3E, Dell PowerEdge XE9785L) | `gfx950` | Community-verified on live `/dev/kfd` bare metal | `hardware_report.sh` PASS, all `c_m3a`/`c_m3b`/`c_m8` accuracy gates pass (FP8 `err` `0.00037`/`0.00049`); `4096³` FP16 **`1,435.9 TF/s`** (`0.82×` ROCm 10.2), BF16 **`1,413.3 TF/s`** (`0.82×`), FP8 **`2,769.6 TF/s`** (`0.96×`), GQA FA2 `302.7 TF/s`; PR [`#207`](https://github.com/cleett/amda/pull/207) (`v27` AOT + `#192` `LGKM_CNT` fix) hardware-verified and merged ([`#46`](https://github.com/cleett/amda/pull/46), [`#42`](https://github.com/cleett/amda/pull/42), [`gfx950`](docs/hardware_reports/gfx950-20261219-735b3ad.md)) |
| Ryzen AI Max "Strix Halo" & Radeon 890M APUs (`gfx1151`, `gfx1150`) | `gfx1151`, `gfx1150` | Community-verified on live `/dev/kfd` ([#1](https://github.com/cleett/amda/issues/1), [#115](https://github.com/cleett/amda/pull/115), [`gfx1150`](docs/hardware_reports/gfx1150-20261222-d392387.md)) | `cargo test --workspace` (`247/247` on `gfx1150`, `164/164` on `gfx1151`), `amda bench`, `amda demo`, and 12/12 `cublasSgemm_v2` checks pass with no kernel faults |
| RDNA3 dGPUs and APU (`gfx1100`, `gfx1102`, `gfx1103`: 8× PRO W7900, RX 7600, 780M) | `gfx1100`, `gfx1102`, `gfx1103` | Community-verified on live `/dev/kfd` ([#2](https://github.com/cleett/amda/issues/2), [#111](https://github.com/cleett/amda/pull/111)–[#114](https://github.com/cleett/amda/pull/114), [`gfx1100`](docs/hardware_reports/gfx1100-20261222-617efea.md)) | Workspace tests and `amda bench` pass with no kernel faults across `8× gfx1100`, `gfx1102`, and `gfx1103` |
| RDNA4 (`gfx1201`: RX 9070 XT, Radeon AI PRO R9700) | `gfx1200`, `gfx1201` | Community-verified on live `/dev/kfd` ([#13](https://github.com/cleett/amda/pull/13), [#27](https://github.com/cleett/amda/pull/27), [#104](https://github.com/cleett/amda/pull/104), [#105](https://github.com/cleett/amda/pull/105), [#126](https://github.com/cleett/amda/pull/126), [#133](https://github.com/cleett/amda/pull/133), [#210](https://github.com/cleett/amda/pull/210)) | RX 9070 XT passes `llama-b13146` CUDA 12.8 & 13.5 (`124/124`, closed [#7](https://github.com/cleett/amda/issues/7)); R9700 on a Dell PowerEdge R770 ([`gfx1201`](docs/hardware_reports/gfx1201-20261221-9780160.md)): `hardware_report.sh` PASS, `92.3 TF/s` `4096³` FP16 (`0.61×` ROCm 10.1, pre-`#194`); PR [`#210`](https://github.com/cleett/amda/pull/210) (Wave32 `.s` WMMA GEMMs + 4 R9700 fixes + `v28` AOT, `11.2 -> 18.6 TF/s` on `4096³` F16 under hardware test) merged |
| RDNA2 (`gfx1030`, `gfx1032`: RX 6800 XT, RX 6600, PRO V620) | `gfx1030` | Community-verified on live `/dev/kfd` ([#29](https://github.com/cleett/amda/pull/29), [#59](https://github.com/cleett/amda/pull/59), [#83](https://github.com/cleett/amda/issues/83), [#150](https://github.com/cleett/amda/pull/150), [#198](https://github.com/cleett/amda/pull/198), [report](docs/hardware_reports/gfx1030-20261226-15df3c4.md)) | Full `llama.cpp test-backend-ops` **`23,306 / 23,306`** PASS ([#83](https://github.com/cleett/amda/issues/83), [#150](https://github.com/cleett/amda/pull/150)); `#197` conv regressions fixed ([#199](https://github.com/cleett/amda/pull/199)), `nvdiffrast 0.4.0` video/atomic fixes landed ([#201](https://github.com/cleett/amda/pull/201), [#202](https://github.com/cleett/amda/pull/202)), and Linux 7.3.11 HDP flush PCIe `UnsupReq` AER error fixed ([#229](https://github.com/cleett/amda/pull/229)); PRO V620 `sm_89` LDS limit tracked in [#44](https://github.com/cleett/amda/issues/44) |
| CDNA1/2 and other RDNA3 (`MI100`, `MI250X`, `RX 7800 XT`) | `gfx908`, `gfx90a`, `gfx1101` | Not verified on live hardware (offline only: embedded AOT, `MockBackend`, `isa_verify`) | Offline compilation and `0`-spill `v_wmma` / `v_mfma` ISA checks pass, but live `/dev/kfd` execution is untested (see [hardware guide](docs/HARDWARE_TESTING.md)) |

> If you have a CDNA1/2/4 card, an RDNA2/3/3.5/4 GPU, or a Ryzen APU, hardware test reports and fixes are very welcome. PRO V620 (`gfx1030`) owners can help right now with [#44](https://github.com/cleett/amda/issues/44). Run `./scripts/hardware_report.sh` and open an issue or pull request with what worked or broke. See the [hardware guide](docs/HARDWARE_TESTING.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## What runs end to end

- **M17 perf-closure (`#310`–`#314`, `3c023e7`)** closes Inductor FlexAttention (FWD **`0.811 ms` / `1.88×` ROCm 10.2**, FWD+BWD **`2.799 ms` / `0.93×`** up from `0.27×`, `out/dq/dk/dv cos=1.0`), `max_autotune_conv2d` (**`0.208 ms` / `1.12×`**, `mm_default` raw `mm` `1.01×` in Run 2), skinny/non-square GEMMs via standalone `.s` microkernels (`cdna_skinny_sk.rs`: `8/8` skinny 32/64 **`1.04×–1.14×`**, `4096×256` f16 **`1.09×`** beam, `4096³` f16 **`1.04×`**), and bounded hardware-timed beam search in `amda tune` / `# amda-tune-v1` (`+0 B` AOT at `11,704,439 B`, `16.62 MiB` tarball, `BAD_LDD=0`, `bad_maps=0`, `DMESG_DELTA=0`, `hip=None`, `is_rocm()=False`) ([`3c023e7`](docs/hardware_reports/gfx942-20261230-3c023e7.md)).
- Unmodified upstream PyPI **TileLang `0.1.16`** (`tvm_ffi` cold/warm, `cython`, `AMDA_TILELANG_FORCE_CUDA=1`) and **Numba-CUDA** (`numba 0.68.1` built-in & `numba-cuda 0.30.4` out-of-tree) run end-to-end on `1× MI300X` via M16 (`amda cc --genco` / `bin/hipcc`, clean-room HIP headers, TVM ROCm→CUDA bridge, `nvvm_ir.rs`, `libnvvm.so.4`, `libnvJitLink.so.{12,13}`, `+0 B` AOT at `11,704,439 B`, `BAD_LDD=0`, `BAD_MAPS=0`, `DMESG_DELTA=0`): TileLang FA beats Stock ROCm 10.2 (**`154.21 TF/s` `1.48×` FP16**, **`70.51 TF/s` `1.08×` BF16**), compiles **`1.4×–3.0×` faster** (warm cache up to `2.09×` faster), achieves `0 B/lane` scratch on all 6 cached `.hsaco`s, and passes `cython` (`3/3`) and `FORCE_CUDA=1` (`1/1`); Numba-CUDA passes `10/10` COv5 HSACO + `5/5` `FORCE_PTX` on both stacks (**`37.4×–46.8×` faster** `tiled_gemm_1024`, `fp64_max_err=1.48e-12`) ([`9f13f6e`](docs/hardware_reports/gfx942-20261230-9f13f6e.md)).
- Unmodified upstream PyPI `triton 3.9` (inside standard CUDA PyTorch venvs) compiles `@triton.jit` kernels through its in-wheel `HIPBackend` (`libtriton_amd_codegen.so` → native Wave64 MFMA COv5 `.hsaco`) directly onto AMDA's `libcuda.so.1` + `/dev/kfd` AQL rings via M15/M15b (`AmdaTritonDriver`, native AMD TorchInductor/FlexAttention heuristics without spoofing `torch.version.hip`, `amda-nvrtc` COv5 `.hsaco`-first compilation with PTX fallback, zero `/opt/rocm`, zero `libamdhip64.so`, `BAD_LDD=0`, `BAD_MAPS=0`), reaching **`264.0–335.7 TF/s`** FA2 (**`0.95×–1.03×` ROCm 10.2**, **`22.7×–50.4×`** vs M14) and **`295.0–363.1 TF/s`** `4096³` GEMM (**`0.90×–1.00×` ROCm**), lifting Inductor FlexAttention BF16 **`10.8×` fwd / `11.3×` fwdbwd** over cold untuned (`24.59 → 2.28 ms` / `110.45 → 9.80 ms`), winning `compile_sft` (**`255.5k tok/s`**, **`1.0008×`**) and `liger_sft` (**`238.6k–244.7k tok/s`**, **`1.09×–1.10×` WIN**), and transparently falling back on `> 64 KiB` LDS spills (`s=4` `98,304 B`) where Stock ROCm throws `OutOfResources` ([`0c76e1c`](docs/hardware_reports/gfx942-20261229-0c76e1c.md), [`4907896`](docs/hardware_reports/gfx942-20261229-4907896.md)).
- Unmodified upstream CUDA Python fine-tuning (`torch-2.17.0.dev20261228+cu134`, `PEFT`/`TRL`, `bitsandbytes` double-quant `NF4` QLoRA + `PagedAdamW8bit`, `Liger-Kernel`, and `torch.compile`) runs on `1× MI300X` with zero graph breaks (`sdpa_graph_breaks=0`), beating Stock `ROCm 10.2` on `liger_sft` (`1.09×–1.10×`) and `bf16_softmax_2048x2048` (`2.15×` via standalone Wave64 softmax intercept, zero Python hooks), matching `compile_sft` (`0.99×`) and `lora128` (`0.96×–0.97×`), cutting QLoRA peak VRAM to `0.28×` and `fa2_fwd_train_d256_bf16` latency by `-12.6%` (`16 KiB` LDS), and tightening `|Δloss|` to `0.000022–0.000086` (`grad_cos_sim=0.999987–0.999998`) ([`653f700`](docs/hardware_reports/gfx942-20261229-653f700.md), [`6b0675d`](docs/hardware_reports/gfx942-20261229-6b0675d.md)).
- Unmodified upstream CUDA Python stacks (`torch-2.16.0.dev20261102+cu130`, `triton-3.9.0`, `vllm-0.35.0` V1 `TRITON_ATTN`) run on `1× MI300X` after `amda python-setup`, passing ATen BF16/FP8 `_scaled_mm`, SDPA, `curand`, cross-process `cudaIpc*`, `expandable_segments`, Triton FP8 GEMM & causal FlashAttention-2, and `Qwen2.5-0.5B-Instruct` serving with `51` piecewise + `51` full CUDA graphs (`BAD_MAPS=0`, `DMESG_DELTA=0`; `8× MI300X` `TP=8` benchmarks pending multi-GPU availability).
- Unmodified `llama.cpp` (`sm_61`, `b13146`, and `b13603` `sm_89` CUDA builds) runs `Qwen4-35B-A3B` (`Q8_0` and `UD-Q4_K_M`, full 40-layer coherent GPU generation), historical `Qwen2.5`/`Qwen3.8` checkpoints (`BIT_EXACT_MATCH` on dense 27B), and 8-GPU layer-split `DeepSeek-V4.1-Flash-1214`, up to 32K context (`pp32768`) without OOMs.
- `c_m9_nccl_bench` passes 8-GPU `AllReduce`, `AllGather`, `ReduceScatter`, and fused tensor-parallel decode layer sweeps across `f16`, `bf16`, and `f32` (`SUMMARY: failures=0`).
- `amda-nvcc` compiles multi-kernel C++17 `.cu` builds with relocatable object linking while making zero `/usr/bin/nvcc` calls under `strace`.
- `c_m9_stress` runs 15 rounds of thread churn and 5,000 concurrent 8-GPU collective and graph replays alongside full-node 8× data-parallel LLM benchmarks with zero failures and zero new kernel or KFD faults in `dmesg`.

## How to run it

### Option 1: Install a Linux package

Download a release from [GitHub Releases](https://github.com/cleett/amda/releases) or install from the APT repository.

For Ubuntu 22.04+ and Debian 12+, the APT repository handles future upgrades:

```bash
curl -fsSL https://cleett.github.io/amda/apt/amda.gpg | sudo tee /usr/share/keyrings/amda-archive-keyring.gpg >/dev/null
cat <<'EOF' | sudo tee /etc/apt/sources.list.d/amda.sources >/dev/null
Types: deb
URIs: https://cleett.github.io/amda/apt
Suites: stable
Components: main
Architectures: amd64
Signed-By: /usr/share/keyrings/amda-archive-keyring.gpg
EOF
sudo apt-get update && sudo apt-get install -y amda
```

You can also install a standalone `.deb`, run the installer script on any `x86_64` distro (checks SHA-256), or unpack the tarball manually:

```bash
# Direct .deb on Debian / Ubuntu
curl -LO https://github.com/cleett/amda/releases/download/261229.289/amda_261229.289_amd64.deb
sudo apt install ./amda_261229.289_amd64.deb

# Generic Linux x86_64 installer
curl -fsSL https://raw.githubusercontent.com/cleett/amda/main/scripts/install.sh | bash

# Manual tarball unpack
tar -xzf amda-core-linux-x86_64.tar.gz -C /opt/amda
```

Check your GPUs with `amda doctor`, then run any unmodified CUDA binary through `amda-run` (which sets `LD_LIBRARY_PATH=/opt/amda/lib` and `AMDA_BACKEND=kfd` for that process without altering system library paths):

```bash
# Check GPU topology, negotiated Linux /dev/kfd UAPI version, xGMI links, and AOT status
amda doctor

# Run an unmodified CUDA binary (e.g., llama.cpp built for sm_61 / CUDA 12 / 13.5)
amda-run ./llama-bench -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf -p 512 -n 128 -ngl 99

# Autotune per-SKU GEMM tile tables (100 MHz AQL timestamps) or harvest warm HSACOs into an AOT pack
amda tune --shapes 4096x4096x4096,1024x4096x4096 --dtypes f16,bf16
amda bundle --from-cache ~/.cache/amda -o workload.amda-aot

# Overlay a PyTorch / Triton / vLLM virtualenv onto AMDA shims (zero /opt/rocm or NVIDIA libs loaded)
amda python-setup --venv /path/to/venv
VLLM_ATTENTION_BACKEND=TRITON_ATTN amda-run /path/to/venv/bin/python -c "import torch, vllm; print(torch.cuda.get_device_name(0))"
```

On Linux, when all KFD GPUs belong to the gfx1030 family, the `amda python-setup` hook defaults to `AMDA_CUDA_ARCH=80` and `AMDA_ALLOW_LDS_SPILL=1` at `torch` import so PyTorch can select working attention kernels.
This raises CUDA's opt-in shared memory limit from 64 to 99 KiB per block. Larger FP32 attention kernels and other eligible kernels can spill to VRAM, which may slow them down.
Both defaults apply process-wide even with `AMDA_DISABLE_PYTHON_OP_SHIMS=1`. Setting `AMDA_CUDA_ARCH` yourself skips both defaults (use `61` to keep capability 6.1). Setting only `AMDA_ALLOW_LDS_SPILL` preserves your value and lets the hook select `80`. Empty values count as set.

On dual-socket servers (`2× Xeon` or `2× EPYC`), pin multi-GPU processes to each GPU's local NUMA socket (`numactl --cpunodebind=$NUMA --membind=$NUMA`) to avoid cross-socket launch jitter (`724.6–729.5 tok/s` aggregate across 8× MI300X).

### Option 2: Compile `.cu` files without `nvcc`

You need upstream Clang (`clang++` 18–23) installed:

```bash
# Single binary targeting PTX-free AMDGPU ELF64
amda cc examples/c_m5_clang_kernel.cu -o /tmp/c_m5_clang_kernel
amda-run /tmp/c_m5_clang_kernel

# Or pass amda-nvcc to CMake
cmake -B build -DCMAKE_CUDA_COMPILER="$(which amda-nvcc)"
```

> **Note (`amda cc` Wave64 portability):** On CDNA (`gfx9xx`), `amda cc` compiles natively for Wave64 (`warpSize = 64`). CUDA sources that hardcode 32-bit warp masks (`int mask`, `0xFFFFFFFF`, `__popc`) should use 64-bit masks (`unsigned long long`, `__popcll`) or compile via `nvcc` PTX (which emulates 32-lane warps).

### Option 3: Build and test from source

Source builds run on Linux (against real `/dev/kfd` or `MockBackend`) and on macOS (against the `MockBackend` virtual GPU):

```bash
# Workspace tests, Linux cross-check, and Clippy (0 external crates, 0 warnings)
RUSTFLAGS="-D warnings" cargo test --workspace
RUSTFLAGS="-D warnings" cargo check --workspace --target x86_64-unknown-linux-gnu
cargo clippy --workspace --all-targets -- -D warnings

# Inspect hardware or run MockBackend benchmarks without an AMD GPU
cargo run -p amda-cli -- doctor
AMDA_MOCK_DEVICES=8 AMDA_MOCK_ARCH=gfx942 cargo run -p amda-cli -- doctor
cargo run --release -p amda-cli -- bench --iters 50 --target gfx1100

# Build release libraries and install drop-in symlinks (libcuda.so.1, libcudart.so.12/13, libcublas*, libnccl.so.2, libnvidia-ml.so.1)
cargo build --release --workspace
./scripts/install_dropin_shims.sh target/release dist/lib
```

## Workspace and documentation

The workspace is split across 11 `std`-only crates: [`amda-elf`](crates/amda-elf), [`amda-compiler`](crates/amda-compiler), [`amda-hal`](crates/amda-hal), [`amda-runtime`](crates/amda-runtime), [`amda-cuda`](crates/amda-cuda), [`amda-cublas`](crates/amda-cublas), [`amda-nccl`](crates/amda-nccl), [`amda-nvml`](crates/amda-nvml), [`amda-nvrtc`](crates/amda-nvrtc), [`amda-compat`](crates/amda-compat), and [`amda-cli`](crates/amda-cli).

- [Architecture](docs/ARCHITECTURE.md): 5-layer stack, Tier 0/1 JIT, single-flight cache, IR-first fingerprinting, and KFD AQL rings
- [Roadmap](docs/ROADMAP.md): completed milestones `M0–M9`, Post-M9, `M11`, `M12`, `M14` & `M15` (`1× MI300X`), `M10` & `M13` `1× MI300X` verification (`8×` pending), and community `M9.5` bringup
- [M10 plan](docs/M10_PLAN.md): unmodified PyTorch, Triton, and vLLM serving (`1× MI300X` verified; `8×` pending hardware)
- [M11 plan](docs/M11_PLAN.md): single-flight `flock` cache and workload AOT packs, per-SKU `amda tune` and IR-first fingerprinting, Linux `5.15`–`6.12` `/dev/kfd` UAPI matrix, and clean-room PyPI wheel op shims (`flash-attn`, `vllm._C`, `bitsandbytes`)
- [M12 0-day plan](docs/ZERO_DAY_PLAN.md): Day-0 Python `.cu` JIT (`amda_cuda_home`) and `SGLang`/`vLLM 0.36` MoE/FP8/optional-SASS shims, Green Contexts, `cublasXt`/`libnvblas`, SKU-aware fatbin/PTX `8.7–9.x` & `mma.sp` forward-compatibility, zero-allowlist AMD silicon synthesis, and `7/7 GREEN` `amda audit` canary CI (`583/583` PTX, `0` missing symbols; live `1× MI300X` verified)
- [M13 fine-tuning plan](docs/M13_PLAN.md): Zero-AOT-bloat (`+0 B` AOT, `11,704,589 B`) native FlashAttention-2 backward (`d=128/256`, `varlen`, `GQA`) + zero-graph-break PyTorch `SDPA` / `flash-attn` 2/3 autograd, `bitsandbytes` QLoRA `NF4` double-quant & `AdamW8bit`/`PagedAdamW8bit`, and live `1× MI300X` verification (`8×` pending on `#26`)
- [M14 PTX → Wave64 plan](docs/M14_PLAN.md): 5-phase zero-Python-coupling compiler passes plus Battle-Hardened Ranking follow-ups (`#269`–`#281`, `+0 B` AOT, Run B [`653f700`](docs/hardware_reports/gfx942-20261229-653f700.md) + Run C / Mini Run D [`6b0675d`](docs/hardware_reports/gfx942-20261229-6b0675d.md): `liger_sft 1.09×–1.10×`, `compile_sft 0.99×`, `lora128 0.96×–0.97×`, `lora256 0.91×`, `|Δloss| 10×–333×` tighter, `bf16_softmax_2048x2048 2.15×`, `fa2_fwd_train_d256_bf16 -12.6%` @ `16 KiB` LDS, Triton `4096³` GEMM `90.4 TF/s` / `56.6 TF/s` @ `96 KiB` `__amda_ldsspill`)
- [M15 native AMDA Triton plan](docs/M15_PLAN.md): unmodified PyPI `triton 3.9` `HIPBackend` → COv5 `.hsaco` → `libcuda.so.1` backend (`#283`–`#286`, `+0 B` AOT, [`0c76e1c`](docs/hardware_reports/gfx942-20261229-0c76e1c.md)) plus M15b `amda-nvrtc` HSACO-first, native AMD TorchInductor/FlexAttention heuristics, and `#287` fix (`#289`–`#293`, [`4907896`](docs/hardware_reports/gfx942-20261229-4907896.md))
- [M16 native TileLang & Numba-CUDA plan](docs/M16_PLAN.md): unmodified PyPI `tilelang 0.1.16` (`tvm_ffi`/`cython`/`FORCE_CUDA`) + `numba.cuda` & `numba-cuda 0.30.4` via `amda cc --genco`, `bin/hipcc`, clean-room HIP headers, `nvvm_ir.rs`, `libnvvm.so.4`, and `libnvJitLink.so.{12,13}` (`#298`–`#308`, `+0 B` AOT at `11,704,439 B`, [`9f13f6e`](docs/hardware_reports/gfx942-20261230-9f13f6e.md))
- [Performance scorecard](docs/PERFORMANCE.md): latest verified silicon numbers vs Stock ROCm across PyTorch/Triton/cuDNN, GEMM, `llama.cpp`, and `8×` collectives, plus open gaps
- [Benchmarks](docs/BENCHMARKS.md): reproducible Tier 0/1, AQL graph, `cublasLt`, `MMQ`, `llama.cpp`, and PyTorch/vLLM measurements
- [1× MI300X parity report (`ecda250`)](docs/hardware_reports/gfx942-20261227-ecda250.md): PR `#199` & `#203` GEMM, `cuDNN` vs MIOpen, and PyTorch/Triton/SDPA results
- [M10 1× MI300X report](docs/hardware_reports/gfx942-20261217-m10-1x.md): unmodified PyTorch 2.16, Triton 3.9, and vLLM 0.35.0 V1 verification data
- [M9 8× MI300X report](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md): bare-metal 8-GPU xGMI4 and LLM verification data
- [Comparison](docs/COMPARISON.md) · [Open core](docs/OPEN_CORE.md) · [Hardware guide](docs/HARDWARE_TESTING.md) · [APT repository](docs/APT_REPOSITORY.md)

## Acknowledgments

<a href="https://hotaisle.xyz">
  <img src="https://console.hotaisle.app/favicon.svg" alt="Hot Aisle" width="56" />
</a>

Thanks to [Hot Aisle](https://hotaisle.xyz) ([hotaisle.xyz](https://hotaisle.xyz)) for providing bare-metal 8× AMD Instinct MI300X OAM (`ENC1-CLS01-SVR14`) compute credits to test and benchmark AMDA's xGMI4 collectives, fused tensor-parallel decode graphs, and 8-GPU LLM workloads.

## License and trademarks

Open-core crates are licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) and [CONTRIBUTING.md](CONTRIBUTING.md)).

AMDA is an independent open-source project and is not affiliated with, sponsored by, or endorsed by NVIDIA Corporation or Advanced Micro Devices, Inc. `CUDA`, `cuBLAS`, `NVML`, and `nvcc` are trademarks or registered trademarks of NVIDIA Corporation; `AMD`, `Radeon`, `Instinct`, and `ROCm` are trademarks or registered trademarks of Advanced Micro Devices, Inc.
