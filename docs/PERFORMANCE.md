# AMDA Performance Scorecard

This page is the single up-to-date snapshot of AMDA's verified silicon performance against Stock AMD ROCm (`hipBLASLt`, `MIOpen`, `RCCL`, `ggml-hip`, and `torch+rocm7.1`). Every number below comes from live `/dev/kfd` runs with zero `/opt/rocm` userspace libraries loaded (`BAD_LDD=0`, `BAD_MAPS=0`, `DMESG_DELTA=0`).

For production `vllm serve` serving benchmarks, see [VLLM_BENCHMARKS.md](VLLM_BENCHMARKS.md). For historical milestones and reproducible microbenchmarks (`amda bench`), see [BENCHMARKS.md](BENCHMARKS.md). For raw run logs and methodology, see [docs/hardware_reports/](hardware_reports/README.md).

> **Last updated:** December 31, 2026 (`main` @ `f931f4e`, Release [`261231.323`](https://github.com/cleett/amda/releases/tag/261231.323) / PR [`#323`](https://github.com/cleett/amda/pull/323), incorporating M15 `#283`–`#286`, M15b `#289`–`#293`, M16 TileLang & Numba-CUDA `#298`–`#308`, and M18 / `vLLM 0.36.0` `#323`).

---

## 1. At-a-glance Scorecard

| Category | Flagship Workload | Hardware | AMDA | Stock ROCm | Ratio / Result | Source |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Collectives** | `8× AllReduce` `4 KiB` / `256 KiB` (`f16`) | `8× MI300X` OAM | `18.97` / `26.11 µs` | `180.1` / `184.6 µs` (`RCCL`) | **`9.5×` / `7.1×` faster** | [`m9`](hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| **Fused TP** | `8×` Fused TP Decode (`4096×512` `f16` / `bf16`) | `8× MI300X` OAM | `32.64` / `32.48 µs` | `196.2` / `200.6 µs` (`hip-graph`) | **`6.0×` / `6.2×` faster** | [`m9`](hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| **Collectives BW** | `8× AllReduce` `128 MiB` (`f32`) | `8× MI300X` OAM | `275.95 GB/s` | `269.19 GB/s` (`RCCL`) | **`1.03×` xGMI parity** | [`m9`](hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| **`vLLM 0.36.0` Spec** | `Muse-Glimmer-1.5-30B` + DFlash-2 `k=15` | `1× MI300X` VF | **`133.28 tok/s`** (`22.340 ms/step`) | `111.30 tok/s` (`23.692 ms/step`, `rocm10.1`) | **`+19.75%` WIN** (`-1.352 ms/step`) | [`VLLM_BENCHMARKS`](VLLM_BENCHMARKS.md), [`261231.323`](https://github.com/cleett/amda/releases/tag/261231.323) |
| **`vLLM 0.36.0` BF16** | `Muse-Glimmer-1.5-30B` BF16 Base | `1× MI300X` VF | **`67.02 tok/s`** (`14.858 ms/step`) | `63.76 tok/s` (`15.645 ms/step`, `rocm10.1`) | **`+5.11%` WIN** (`-0.787 ms/step`) | [`VLLM_BENCHMARKS`](VLLM_BENCHMARKS.md), [`261231.323`](https://github.com/cleett/amda/releases/tag/261231.323) |
| **`vLLM 0.36.0` FP8** | `Qwen/Qwen4-35B-A3B-FP8` (pure `amd/` path) | `1× MI300X` VF | **`162.41 tok/s`** (`31.54 ms` TTFT) | `144.02 tok/s` (`37.32 ms` TTFT, `rocm10.1`) | **`+12.77%` WIN** (`-5.78 ms` TTFT) | [`VLLM_BENCHMARKS`](VLLM_BENCHMARKS.md), [`261231.323`](https://github.com/cleett/amda/releases/tag/261231.323) |
| **PyTorch SDPA** | `sdpa_f16` `b2×h32×s2048` / `b4×h32×s1024` | `1× MI300X` VF | `240.3` / `207.5 TF/s` | `221.4` / `175.3 TF/s` (`rocm7.1`) | **`1.10×–1.20×` WIN** | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md), [`#231`](https://github.com/cleett/amda/pull/231) |
| **Triton** | `rmsnorm` `4096×4096` `bf16` | `1× MI300X` VF | `16.5 µs` | `21.7 µs` (`rocm7.1`) | **`1.31×` WIN** | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md) |
| **Triton FA2** | `B4×H16×S2048×D128` `128x64 w4` `s=1/2/3` (M15 `HIPBackend`) | `1× MI300X` VF | **`264.0–335.7 TF/s`** (`0.41–0.52 ms`) | `262.0–335.9 TF/s` (`rocm10.2`) | **`0.95×–1.03×` parity** (**`22.7×–50.4×`** vs M14) | [`0c76e1c`](hardware_reports/gfx942-20261229-0c76e1c.md), [`#283`](https://github.com/cleett/amda/pull/283)–[`#286`](https://github.com/cleett/amda/pull/286) |
| **PyTorch FP8** | `_scaled_mm` `8192³` | `1× MI300X` VF | `1,153–1,211 TF/s` | `1,085–1,120 TF/s` (`rocm7.1`) | **`1.06×–1.08×` WIN** | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md) |
| **M13–M15b Fine-Tuning** | `liger_sft` / `compile_sft` (`50`-step BF16, `torch 2.17+cu134`) | `1× MI300X` VF | **`238.6k–244.7k`** / **`255.5k–262.4k tok/s`** | `216.4k–223.6k` / `255.3k–264.7k tok/s` (`rocm10.2`) | **`1.09×–1.10×` WIN** / **`0.99×–1.00×` WIN** (`cos=0.999998`) | [`4907896`](hardware_reports/gfx942-20261229-4907896.md), [`0c76e1c`](hardware_reports/gfx942-20261229-0c76e1c.md) |
| **M15b Inductor Flex & Conv2d** | `flex_attention` BF16 / `max_autotune` `conv2d` BF16 | `1× MI300X` VF | **`2.28 ms`** (`10.8×` vs cold) / **`0.223 ms`** (`173.3 TF/s`) | `1.51 ms` / `0.234 ms` (`rocm10.2`) | `0.66×` fwd (`0.27×` fwdbwd) / **`1.05×` WIN** (NHWC, `ALLOW_TF32=True`) | [`4907896`](hardware_reports/gfx942-20261229-4907896.md), [`#291`](https://github.com/cleett/amda/pull/291)–[`#293`](https://github.com/cleett/amda/pull/293) |
| **M16 TileLang `0.1.16`** | `FA` FP16/BF16 & `4096³` GEMM (`tvm_ffi`, `cython`, `FORCE_CUDA`) | `1× MI300X` VF | **`154.2` / `70.5 TF/s`** (FA); **`288.4` / `356.1 TF/s`** (GEMM) | `104.0` / `65.1`; `329.8` / `367.8 TF/s` (`rocm10.2`) | **`1.48×` / `1.08×` WIN** (FA); `0.87×` / `0.97×` (GEMM); **`1.4×–3.0×` faster compile** | [`9f13f6e`](hardware_reports/gfx942-20261230-9f13f6e.md), [`#298`](https://github.com/cleett/amda/pull/298)–[`#308`](https://github.com/cleett/amda/pull/308) |
| **M16 Numba-CUDA** | `numba 0.68.1` & `numba-cuda 0.30.4` (`COv5` HSACO vs `FORCE_PTX`) | `1× MI300X` VF | **`0.298`** / **`0.224 ms`** (`tiled_gemm_1024`) | `11.17` / `10.47 ms` (`FORCE_PTX`) | **`37.4×` / `46.8×` vs PTX** (`10/10` + `10/10`, `fp64=1.48e-12`) | [`9f13f6e`](hardware_reports/gfx942-20261230-9f13f6e.md), [`#300`](https://github.com/cleett/amda/pull/300)–[`#307`](https://github.com/cleett/amda/pull/307) |
| **M13/M14 LoRA / QLoRA** | `lora128` / `lora256` / `qlora_nf4_paged_adamw8bit` | `1× MI300X` VF | `146.3k` / `266.6k` / `88.7k tok/s` | `151.6k` / `294.8k` tok/s (`rocm10.2`) | **`0.97×`** / `0.90×` / **`0.28×` VRAM** (`cos>=0.999987`) | [`653f700`](hardware_reports/gfx942-20261229-653f700.md), [`#275`](https://github.com/cleett/amda/pull/275) |
| **M14 PTX Micro-Bench** | `8` batched ops (`batch=20`, `bf16` / `f32` reduce / softmax / norm) | `1× MI300X` VF | **`7.49 µs`** (`bf16_softmax`), `3.36 µs` (`2.1M`), `5.22 TB/s` (`5.77M`) | `rocm10.2` | **`bf16_softmax` `2.15×` WIN**, `2.1M` **`1.67×`**, `f32_sum` **`1.24×`** | [`6b0675d`](hardware_reports/gfx942-20261229-6b0675d.md), [`#277`](https://github.com/cleett/amda/pull/277)–[`#281`](https://github.com/cleett/amda/pull/281) |
| **M15 Triton GEMM** | `tl.dot` `4096³` FP16/BF16 (`s=2/3/4`, native `HIPBackend`) | `1× MI300X` VF | **`295.0–363.1 TF/s`** (**`45.7–55.9`** @ `96 KiB`) | `325.5–372.1 TF/s` (`OOR` @ `96 KiB`) | **`0.90×–1.00×` parity** (**`3.3×–4.0×`** vs M14); `cos=1.0` | [`0c76e1c`](hardware_reports/gfx942-20261229-0c76e1c.md), [`#283`](https://github.com/cleett/amda/pull/283)–[`#286`](https://github.com/cleett/amda/pull/286) |
| **cuDNN** | `11/22` shapes (`conv1x1` / `UNet NHWC` / `LSTM`) | `1× MI300X` VF | up to `3.22×` (`grp4` `0.97×`) | MIOpen (`rocm7.1`) | **`11/22` WIN (up to `3.22×`)** | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md), [`#231`](https://github.com/cleett/amda/pull/231) |
| **LLM (`llama.cpp`)** | `Qwen4-35B-A3B Q8_0` (`pp512` / `tg128`, `b13603`) | `1× MI300X` VF | `7,641.4` / `138.7 tok/s` | `6,860.8` / `136.2 tok/s` (`ggml-hip`) | **`+11.4%` / `+1.9%` WIN** | [`#138`](https://github.com/cleett/amda/pull/138) |
| **LLM 8× DP** | `Qwen4-35B-A3B Q8_0` (`444.2B` params) | `8× MI300X` OAM | `770.9 tok/s` (`31,339` pp) | n/a | `0` failures (`25/25` soak) | [`m9`](hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| **Dense GEMM** | `4096³` BF16 / FP8 | `1× MI325X` | `834.1` / `1,488.5 TF/s` | `828.8` / `1,499.1 TF/s` (`hipBLASLt`) | **`1.01×` / `0.99×`** | [`m87`](hardware_reports/gfx942-20261215-m87.md) |
| **Small GEMM** | `1024³` FP16 (`autotune`) | `1× MI300X` VF | `251.65 TF/s` | `234.83 TF/s` (`hipBLASLt`) | **`1.07×` WIN** | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md) |
| **CDNA4 GEMM** | `4096³` FP16 / FP8 (`gfx950` DB-LDS) | `1× MI355X` OAM | `1,435.9` / `2,769.6 TF/s` | `1,750.6` / `2,898.1 TF/s` (`ROCm 10.2`) | `0.82×` / **`0.96×`** (`#207` merged) | [`#46`](https://github.com/cleett/amda/pull/46), [`#207`](https://github.com/cleett/amda/pull/207) |
| **RDNA4 GEMM** | `4096³` FP16 | `1× R9700` (`gfx1201`) | `92.3 TF/s` *(pre-`#210`)* | `151.7 TF/s` (`ROCm 10.1`) | `0.61×` (`#210` `v28` merged) | [`gfx1201`](hardware_reports/gfx1201-20261221-9780160.md), [`#210`](https://github.com/cleett/amda/pull/210) |
| **Core Package** | `amda-core-linux-x86_64.tar.gz` / `.deb` | Linux `x86_64` | **`16.35 MiB`** tarball (`< 20 MiB`; `261228.243` `.deb`: `9.41 MiB`) | `10–25 GB` (`/opt/rocm`) | `54` HSACOs (`11,704,589 B` / `11.16 MiB` LZ4) | [`261229.289`](https://github.com/cleett/amda/releases/tag/261229.289) |

---

## 2. PyTorch 2.16 + Triton 3.9 vs Stock ROCm 7.1 (`1× MI300X`)

Unmodified `torch 2.16.0.dev20261102+cu130` + `triton 3.9.0` on AMDA (`hip=None`, `BAD_MAPS=0`, `DMESG_DELTA=0`) compared back-to-back against `torch 2.14.0.dev20260804+rocm7.1` (`hip=7.1.52802`) on the same `1× MI300X` VF. Full log tables: [`gfx942-20261227-ecda250.md`](hardware_reports/gfx942-20261227-ecda250.md).

> **Clock note:** Run A (`634181830`, PR `#199`) started at `37.9°C` idle junction; Run B (`634255585`, PR `#203` / `ecda250`) started at `59.2°C` and ran ~6–10% slower on compute-bound GEMMs across **both** AMDA and ROCm.

| Benchmark | Before (`#199`, `634181830`) | After (`#203`, `634255585`) | ROCm 7.1 (`634255585`) | Ratio (`#203` / ROCm) |
| --- | ---: | ---: | ---: | ---: |
| `sdpa_f16_b2_h32_s2048` | `18.5895 ms` (`3.70 TF/s`, `0.02×`) | **`0.2860 ms` (`240.28 TF/s`)** | `0.3104 ms` (`221.39 TF/s`) | **`1.09×` WIN (`65.0×` vs `#199`)** |
| `sdpa_f16_b4_h32_s1024` | `10.0733 ms` (`3.41 TF/s`, `0.02×`) | **`0.1656 ms` (`207.49 TF/s`)** | `0.1960 ms` (`175.27 TF/s`) | **`1.18×` WIN (`60.8×` vs `#199`)** |
| `triton_rmsnorm_4096×4096_bf16` | `0.0180 ms` (`1.19×`) | **`0.0165 ms`** | `0.0217 ms` | **`1.31×` WIN** |
| `scaled_mm_fp8_8192³` | **`0.9083 ms` (`1,210.51 TF/s`, `1.08×`)** | **`0.9536 ms` (`1,152.95 TF/s`)** | `1.0138 ms` (`1,084.56 TF/s`) | **`1.06×` WIN** |
| `scaled_mm_fp8_4096³` | `0.1483 ms` (`926.62 TF/s`, `0.90×`) | `0.1594 ms` (`862.01 TF/s`) | `0.1355 ms` (`1,014.01 TF/s`) | `0.85×` |
| `mm_f16_4096³` / `mm_bf16_4096³` | `483.25` / `495.93 TF/s` (`0.88×` / `0.85×`) | `471.97` / `491.87 TF/s` | `542.96` / `576.53 TF/s` | `0.87×` / `0.85×` |
| `mm_f16_8192³` / `mm_bf16_8192³` | `497.33` / `515.03 TF/s` (`0.86×` / `0.84×`) | `482.70` / `502.24 TF/s` | `564.85` / `593.96 TF/s` | `0.85×` / `0.85×` |
| `mm_f16_4096×14336×4096` / `bf16` | `459.00` / `480.53 TF/s` (`0.75×` / `0.74×`) | `443.68` / `462.01 TF/s` | `590.52` / `626.63 TF/s` | `0.75×` / `0.74×` |
| `mm_f16_2048³` / `mm_bf16_2048³` | `219.84` / `243.32 TF/s` (`0.61×` / `0.66×`) | `237.92` / `246.51 TF/s` | `347.45` / `369.67 TF/s` | `0.68×` / `0.67×` |
| `mm_f16_3584×512×3584` / `bf16` | `206.35` / `214.83 TF/s` (`0.62×` / `0.63×`) | `211.64` / `224.66 TF/s` | `321.20` / `333.28 TF/s` | `0.66×` / `0.67×` |
| `triton_fa2_f16_b2_h16_s2048` | `14.8185 ms` (`2.32 TF/s`, `0.05×`) | `15.8401 ms` (`2.17 TF/s`) | `0.9356 ms` (`36.73 TF/s`) | `0.06×` *(open gap)* |
| `cuda_event_elapsed_check_ms` | `0.0003 ms` *(bug: `#200`)* | **`0.4251 ms`** (`late_query`: **`0.3931 ms`**) | n/a | **FIXED (`#200`)** |
| `cudagraph_20x_add_replay` | `0.0975 ms` | `0.0873 ms` | n/a | — |

Accuracy on `#203`: **`16/16` `mm_acc` PASS** (`NN`/`NT`/`TN`/`TT`, `max_err <= 0.000712` FP16, `<= 0.002573` BF16) and **`5/5` `sdpa_acc` PASS** (`full_f16=0.000147`, `causal_f16=0.000570`, `full_bf16=0.000675`, `causal_bf16=0.003863`, `causal_sq_ne_skv_f16=0.000287`).

### Round-2 Update (`634415628`, PRs `#231` / `#208` / `#205` / `#209`)
- **Triton FA2 (`#208` + `#231`)**: native-LDS `num_stages=1` improved **`12.31 → 5.94 ms` (`2.07×` faster, `0` spills)**; `num_stages=2` improved **`12.82 → 6.58 ms` (`1.95×` faster, `0` spills)**. VRAM-spilled `num_stages=3` (`90 KiB` `.shared`) remains at **`0.09×` ROCm** (`0` scratch spills on `__amda_ldsspill`).
- **PyTorch `SDPA` / `RMSNorm` / `FP8`**: `sdpa_f16` reached **`1.10×–1.20×` ROCm**, `triton_rmsnorm_4096×4096_bf16` **`1.11×–1.34×`**, `scaled_mm_fp8_8192³` **`1.03×` (`1,113.4 TF/s`)**.
- **PyTorch `NN` GEMMs (`#209` + `#231`)**: `mm_f16_2048³` **`0.88×`** (from `0.84×`), `mm_f16_3584×512` **`0.81×`** (from `0.78×`), `mm_f16_4096³` **`0.94×`** (`513.1 TF/s`), `mm_bf16_4096³` **`0.93×`** (`535.0 TF/s`).
- Hard gates on `634415628`: `BAD_LDD=0`, `BAD_MAPS=0`, `DMESG_DELTA=0`, `EXT_ACC_FAILURES=0`, `CUDNN_ACC_FAILURES=0`, `21/21` `mm_acc`/`sdpa_acc` PASS.

---

## 2b. M13 / M14 Fine-Tuning, PTX Micro-Bench & Triton (`1× MI300X`, Run C `7490e11` + Mini Run D `6b0675d` vs Stock ROCm 10.2)

Measured on unmodified `torch 2.17.0.dev20261228+cu134` (`hip=None`, `cuda=13.4`) + `triton 3.9.0` against Stock `ROCm 10.2` (`torch 2.17.0.dev20261228+rocm10.2`, `hip=7.17.26434`) across full-clock Run B (`653f700`, PRs [`#269`](https://github.com/cleett/amda/pull/269)–[`#275`](https://github.com/cleett/amda/pull/275)) and Battle-Hardened Ranking Run C (`7490e11`, `ROCM_SANITY_GEMM_TFLOPS=553.16`, `M14_TAR_BYTES=17063599`) + Mini Run D (`6b0675d`, `ROCM_SANITY_GEMM_TFLOPS=572.49`, `M14_TAR_BYTES=17066780` `16.28 MiB`, PRs [`#277`](https://github.com/cleett/amda/pull/277)–[`#281`](https://github.com/cleett/amda/pull/281)). Both runs preserved `AOT_BYTES=11704589` (`+0 B`), `M14_BAD_LDD=0`, `BAD_MAPS=0`, `SDPA_DYNAMO_GRAPH_BREAKS=0`, `M14_DMESG_DELTA=0`, and `AMDA_TRITON_RC=0`. Full tables: [`gfx942-20261229-6b0675d.md`](hardware_reports/gfx942-20261229-6b0675d.md) (Run B: [`gfx942-20261229-653f700.md`](hardware_reports/gfx942-20261229-653f700.md); M13 Run #21: [`gfx942-20261229-5e09d82.md`](hardware_reports/gfx942-20261229-5e09d82.md)).

| Workload | AMDA (`tok/s`) | Stock ROCm 10.2 (`tok/s`) | Ratio | `\|Δloss\|` (step 50) | `grad_cos_sim` | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `liger_sft` | **`238,789.7`** | `219,801.9` | **`1.0864×` WIN** | **`0.000086`** | **`0.999998`** | `used_liger=true` (Run B: `1.1021×`) |
| `compile_sft` | **`255,829.0`** | `258,249.1` | **`0.9906×`** | **`0.000022`** | **`0.999998`** | `sdpa_graph_breaks=0` |
| `lora128` | **`146,086.5`** | `151,467.1` | **`0.9645×`** | **`0.000040`** | **`0.999987`** | `220.086 ms` GPU total (Run #21: `0.9333×`) |
| `lora128_varlen` | `148,596.1` | — | — | `loss50=7.03486` | — | Packed `cu_seqlens` |
| `lora256` | **`267,035.7`** | `294,983.6` | **`0.9053×`** | **`0.000044`** | **`0.999995`** | `116.581 ms` GPU total (`-1.01 ms` vs Run B) |
| `qlora_nf4_paged_adamw8bit` | `86,346.8` | — | **`0.2789×` VRAM** | **`0.003401`** | — | `522.4 MB` vs `1,872.7 MB` |

- **Batched PTX Micro-Bench (`batch=20`, vs Stock ROCm 10.2):** Mini Run D `bf16_softmax_2048x2048` **`2.15×` WIN** (`7.49 vs 16.07 µs`, **`2,239.4 GB/s`**, `12/12` `F.softmax` hits via zero-Python-hook Wave64 intercept, `0 B` LDS, `F.log_softmax` excluded); Run C `bf16_add_2.10M` **`1.67×`** (`3.36 vs 5.62 µs`), `f32_sum_4096x2048` **`1.24×`** (`7.19 vs 8.88 µs`), `f32_mean_4096x2048` **`1.03×`** (`7.31 vs 7.54 µs`), `bf16_rms_norm_2048x2048` `0.96×` (`7.03 vs 6.75 µs`), `bf16_to_f32_5.77M` `0.91×` (`7.81 vs 7.09 µs`), `f32_to_bf16_5.77M` `0.90×` (`6.53 vs 5.87 µs`, **`5,295.8 GB/s`**), `bf16_add_5.77M` `0.86×` (`6.63 vs 5.73 µs`, **`5,216.0 GB/s`**).
- **Rank 3 Kernel Profile Wins (`#279`, Run C vs Run B):** `amda_fa2_fwd_train_d256_bf16` **`134.21 → 117.23 µs`** (`-12.6%`, `32,768 → 16,384 B` LDS, `0` spills); `silu_backward` / `silu_forward` unlocked `__amda_tc4` (`-10.7%` / `-10.3%` bwd and `-7.4%` / `-8.2%` fwd vs same-run base); `amda_db_gemm_128x112_bf16_nn` `113.71 → 112.99 µs` (`lora128`), `115.63 → 115.02 µs` (`lora256`).
- **Unmodified Triton 3.9 FA2 & `tl.dot` GEMM (`AMDA_TRITON_RC=0`, `0` NaN/Inf, `cos_sim=1.0`):** Run C (`#278` deferred `cp.async` + `amda_sched.rs`) lifted GEMM `4096³` `128x128x64` `s=2/3/4` to **`90.17 / 90.19 / 56.38 TF/s`** FP16 (`+4.4% / +13.1% / +15.2%`) and **`90.42 / 89.84 / 56.61 TF/s`** BF16 (`+4.8% / +12.7% / +15.7%`), running `98,304 B` `__amda_ldsspill` where Stock ROCm hits `OutOfResources`. FA2 `128x64` FP16 `s=1/2/3`: `10.46 / 19.09 / 22.94 ms` (`13.14 / 7.20 / 5.99 TF/s`, `max_abs=0.000244`).

FA2 v10 per-launch timings (Run #21 vs Stock ROCm 10.2):

- `d=128`: `amda_fa2_bwd_dkv_d128_bf16` **`156.53 µs`** + `amda_fa2_bwd_dq_d128_bf16` **`105.44 µs`** = **`261.97 µs`** vs ROCm `bwd_kernel_fuse.kd` **`436.83 µs`** (`1.67×` faster); `amda_fa2_fwd_train_d128_bf16` `85.00 µs` vs `attn_fwd.kd` `79.52 µs`.
- `d=256`: `amda_fa2_bwd_dq_bf16` **`162.00 µs`** vs ROCm `bwd_kernel_dq.kd` **`174.00 µs`** (`1.07×` faster); `amda_fa2_bwd_main_bf16` `244.94 µs` vs `bwd_kernel_dk_dv.kd` `236.12 µs`; `amda_fa2_fwd_train_d256_bf16` `129.54 µs` vs `attn_fwd.kd` `102.23 µs`.

---

## 2c. M15 Native AMDA Triton Backend (`1× MI300X`, `0c76e1c` vs Stock ROCm 10.2)

PRs [`#283`](https://github.com/cleett/amda/pull/283)–[`#286`](https://github.com/cleett/amda/pull/286) route unmodified upstream PyPI `triton 3.9.0` through its in-wheel `HIPBackend` (`libtriton_amd_codegen.so` + `ocml.bc` + `ockl.bc` → native Wave64 MFMA COv5 `.hsaco`) directly onto AMDA's `libcuda.so.1` + `/dev/kfd` AQL rings (`AOT_BYTES=11,704,589 B` `+0 B`, `M15_TAR_BYTES=17,090,148 B` `16.30 MiB`, `M15_BAD_LDD=0`, `bad_maps=0`, `SDPA_DYNAMO_GRAPH_BREAKS=0`, `M15_DMESG_DELTA=0`, `AMDA_TRITON_RC=0`, `M15_SFT_RC=0`). Full tables & Run 1–3 details: [`gfx942-20261229-0c76e1c.md`](hardware_reports/gfx942-20261229-0c76e1c.md).

- **Triton FA2 (`B4×H16×S2048×D128`, `128x64 w4`, `cos_sim=1.0`, `0` NaN/Inf):** Run 3 FP16 `s=1/2/3` **`298.25 / 302.85 / 285.82 TF/s`** vs ROCm `288.93 / 318.33 / 291.48 TF/s` (`1.032× / 0.951× / 0.981×`, **`22.7×–47.7×`** vs M14 Run C); BF16 `s=1/2/3` **`332.08 / 264.02 / 284.02 TF/s`** vs ROCm `330.33 / 262.02 / 285.56 TF/s` (`1.005× / 1.008× / 0.995×`, **`25.8×–50.4×`** vs M14 Run C).
- **Triton `4096³` `tl.dot` GEMM (`128x128x64 w8`, `cos_sim=1.0`, `0` NaN/Inf):** Run 3 FP16 `s=2/3` **`339.96 / 294.95 TF/s`** vs ROCm `338.58 / 327.08 TF/s` (`1.004× / 0.902×`, **`3.3×–3.8×`** vs M14); BF16 `s=2/3` **`359.48 / 315.97 TF/s`** vs ROCm `361.68 / 340.87 TF/s` (`0.994× / 0.927×`, **`3.5×–4.0×`** vs M14). At `s=4` (`98,304 B`), AMDA falls back transparently to PTX → `amda ptxas` (`45.69 / 46.20 TF/s`; Run 2: `55.71 / 55.89 TF/s`) where Stock ROCm 10.2 crashes with `OutOfResources`.
- **Native TorchInductor (`active_driver_after="AmdaTritonDriver"`):** `compile_sft` **`262,430.1 tok/s`** vs ROCm `264,672.7` (**`0.9915×`**, `|Δloss|=2.16e-5`, `grad_cos_sim=0.999998`); `liger_sft` **`244,656.0 tok/s`** vs ROCm `223,647.0` (**`1.0939×` WIN**, `|Δloss|=2.08e-4`, `grad_cos_sim=0.999998`).

### M15b Follow-On: `amda-nvrtc` HSACO-first, Inductor AMD Heuristics & `#287` (`4907896`)

PRs [`#289`](https://github.com/cleett/amda/pull/289)–[`#293`](https://github.com/cleett/amda/pull/293) (`16.35 MiB` tarball, `+0 B` AOT, `M15B_BAD_LDD=0`, `bad_maps=0`, `M15B_DMESG_DELTA=0`, `ROCM_SANITY=541.93 TF/s`). Full tables & caveats: [`gfx942-20261229-4907896.md`](hardware_reports/gfx942-20261229-4907896.md).

- **`#287` & `amda-nvrtc`:** `zero-day-canary.yml` [`52536896030`](https://github.com/cleett/amda/actions/runs/52536896030) **`7/7 GREEN`**; `torch._nccl_ep` `amda audit` `passed=true` (`11/11` symbols). Default `libnvrtc.so.13` `saxpy.cu` emits `4,080 B` `\x7fELF` COv5 HSACO (`max_err=2.38e-7`); inline NVPTX asm falls back cleanly (`1,214 B` PTX, `max_err=0.0`); `AMDA_NVRTC_FORCE_PTX=1` bypasses HSACO (`1,136 B` PTX).
- **Native AMD TorchInductor / FlexAttention (`hip=None`, `is_rocm=False`, `cc="gfx942"`):** FlexAttention BF16 (`B4×H16×S2048×D128`, causal) **`2.2841 ms` (`30.09 TF/s`)** fwd / **`9.8006 ms` (`24.54 TF/s`)** fwdbwd — **`10.8×` / `11.3×`** faster vs Run 1–2 cold untuned (`24.59–24.70 ms` / `110.45–110.58 ms`), `0.660×` / `0.266×` vs ROCm 10.2 (`origami` disabled); `max_autotune` `4096³` BF16 `mm` `0.881×` (`TRITON` `381.10 TF/s`) / `0.873×` (`DEFAULT` `404.76 TF/s`); `max_autotune` `conv2d` BF16 **`0.2230 ms` (`173.31 TF/s`, `1.048×` WIN** vs ROCm `0.2337 ms`, AMDA NHWC `ALLOW_TF32=True` vs ROCm NCHW).
- **50-step BF16 SFT (`AmdaTritonDriver` active):** `compile_sft` **`255,504.3 tok/s`** vs ROCm `255,307.3` (**`1.0008×` WIN**, `|Δloss|=4.42e-5`, `cos=0.999998`); `liger_sft` **`238,565.3 tok/s`** vs ROCm `216,430.8` (**`1.1023×` WIN**, `|Δloss|=2.08e-4`, `cos=0.999998`).

---

## 2d. M16 Native AMDA TileLang `0.1.16` & Numba-CUDA (`1× MI300X`, `9f13f6e` vs Stock ROCm 10.2)

PRs [`#298`](https://github.com/cleett/amda/pull/298)–[`#308`](https://github.com/cleett/amda/pull/308) enable unmodified upstream PyPI `tilelang 0.1.16` and `numba.cuda` / `numba-cuda 0.30.4` inside standard CUDA PyTorch venvs (`AOT_BYTES=11,704,439 B` `+0 B`, `M16_TAR_BYTES=17,301,940 B` `16.50 MiB`, `M16_BAD_LDD=0`, `bad_maps=0`, `M16_DMESG_DELTA=0`, `ROCM_SANITY_GEMM_TFLOPS=572.99`, **9/9 RC=0**). Full tables and `llvm-readobj --notes` register metadata: [`gfx942-20261230-9f13f6e.md`](hardware_reports/gfx942-20261230-9f13f6e.md).

- **TileLang `0.1.16` `tvm_ffi` cold (`6/6` vs ROCm 10.2 `6/6`):** `fa_4x32x2048x128_f16` **`1.7825 ms` / `154.21 TF/s`** (**`1.48×` WIN** vs ROCm `2.6441 ms / 103.96 TF/s`, compile `2,816.7 vs 4,122.3 ms`), `fa_4x32x2048x128_bf16` **`3.8985 ms` / `70.51 TF/s`** (**`1.08×` WIN** vs `4.2207 ms / 65.13 TF/s`), `gemm_4096_bf16` `0.3859 ms / 356.11 TF/s` (`1.033×` time vs `0.3737 ms`), `gemm_4096_f16` `0.4765 ms / 288.44 TF/s` (`1.144×` time vs `0.4167 ms`), `vecadd_16m_f16` `0.0343 ms` (`1.009×`, compile `924.3 vs 2,363.0 ms`), `reduce_4096_f16` `0.0085 ms` (compile `768.4 vs 2,272.2 ms`). All 6 cached `.hsaco`s have `.private_segment_fixed_size: 0`.
- **Warm cache (`2/2`), `cython` (`3/3`), `FORCE_CUDA=1` (`1/1`):** warm compile drops `924.3 → 441.6 ms` (`vecadd`) and `1,536.5 → 1,042.7 ms` (`gemm_f16`); `cython` matches `tvm_ffi` (`gemm_f16` `278.22 TF/s`, `fa_f16` **`154.47 TF/s`**); `FORCE_CUDA=1` passes (`vecadd` `0.0414 ms`, `max_err=0.0`).
- **Numba-CUDA (`numba 0.68.1` & `numba-cuda 0.30.4`):** Both pass **`10/10` COv5 HSACO** (`cov5=10`, `inl_ptx=1` auto-fallback) + **`5/5` `FORCE_PTX`**: `tiled_gemm_1024` **`0.2984 ms` (`37.4×` vs PTX `11.1707 ms`)** built-in and **`0.2237 ms` (`46.8×` vs PTX `10.4739 ms`)** out-of-tree; `numba_vecadd_16m` `710.7` / **`2,866.5 GB/s`**; `math_libdevice_f32_f64` `fp32=1.91e-6`, `fp64=1.48e-12` (zero-`libm` pure-IR).

---

## 2e. M17 Performance-Closure Batch (`1× MI300X`, `3c023e7` Run 3 vs Stock ROCm 10.2)

PRs [`#310`](https://github.com/cleett/amda/pull/310)–[`#314`](https://github.com/cleett/amda/pull/314) (`+0 B` `core_builtin.amda-aot` at `11,704,439 B`, `M17_TAR_BYTES=17,427,557 B` `16.62 MiB`, `M17_BAD_LDD=0`, `bad_maps=0`, `M17_DMESG_DELTA=0`, `ROCM_SANITY_GEMM_TFLOPS=568.51`, `hip=None`, `is_rocm=False`). Full tables and Run 1 → Run 3 progression: [`gfx942-20261230-3c023e7.md`](hardware_reports/gfx942-20261230-3c023e7.md) and [`M17_PLAN.md`](M17_PLAN.md).

- **`G1` FlexAttention BF16 (`flex_hooked=true`, `out/dq/dk/dv cos=1.0`):** FWD **`0.8112 ms` (`84.71 TF/s`, `1.882×` WIN** vs ROCm `1.5265 ms`), FWD+BWD **`2.7988 ms` (`85.93 TF/s`, `0.926×`** vs ROCm `2.5921 ms`, up from `0.27×`).
- **`G2` Inductor `max_autotune` (`cos=1.0`):** `conv2d_bf16` **`0.2078 ms` (`186.02 TF/s`, `1.117×` WIN** vs ROCm `0.2321 ms`); `mm_default_4096` `0.3427 ms` (`0.906×`; Run 2 raw `mm` `0.2205 vs 0.2225 ms` = **`1.009×`**); `mm_triton_4096` `0.3686 ms` (`0.873×`; Run 2 raw Triton `0.2457 vs 0.2312 ms` = `0.941×`).
- **`G3`/`G7` `.s` Skinny/Stream-K GEMMs & Beam Search (`cos=1.0` all 17 f16/bf16):** all 8 skinny 32/64 shapes beat ROCm on beam (**`1.04×–1.14×`**), `4096×256` f16 **`41.36 µs` (`1.086×` WIN)**, `4096³` f16 **`254.24 µs` (`1.042×` WIN)**, `2048³` bf16 **`56.52 µs` (`0.925×`)**, `3584×512` bf16/f16 `0.907× / 0.882×`, `scaled_mm_fp8_4096` default `215.00 µs` (`0.743×`, `bf16_cos=0.999287`), `scaled_mm_fp8_8192` beam `1,149.16 µs` (`957 TF/s`, `0.836×`).
- **`G4` Fine-Tuning (`grad_cos>=0.999987`, `0` breaks, `8192×1×1` `__amda_tc4`):** `liger_sft` **`235.4k tok/s` (`1.080×` WIN)**, `compile_sft` **`255.3k tok/s` (`0.983×`)**, `lora128` `146.5k` (`0.944×`; Run 2 `0.949×`), `lora256` `265.9k` (`0.910×`; Run 2 `0.913×`), `qlora` `0.279×` peak VRAM.
- **`G5` `cuDNN` & `G6` TileLang:** `3to64 f32/f16` **`1.720× / 1.795×`**, `conv3x3_fused_add_relu_f16` **`1.060×`**, `i197_128to4` `89.40 µs` (`0.626×`), `i197_256g8` `103.76 µs` (`0.587×`); TileLang `3/3 PASS` (`tl_fa` **`1.470×`**, `tl_gemm_bf16` `0.927×` [Run 2 `0.964×`], `tl_gemm_f16` `0.883×`).

---

## 3. `cuDNN` vs `MIOpen` (`1× MI300X` & `gfx1030` `#197` Verification)

### `1× MI300X` (`634255585`, PR `#203` / `ecda250`; `ratio = MIOpen_us / AMDA_us`)

| Group | Case | AMDA (`µs`) | MIOpen (`µs`) | Ratio | Status |
| --- | --- | ---: | ---: | ---: | --- |
| **Wins** | `conv1x1_nchw_f32_64` | `12.43` | `37.68` | **`3.03×`** | `3.28×` on Run A (`37.9°C`) |
| **Wins** | `unet_1280_16_nhwc_bf16` | `86.43` | `175.92` | **`2.04×`** | `1.85×` on Run A |
| **Wins** | `conv3x3_nhwc_bf16_64` | `27.03` | `53.03` | **`1.96×`** | `2.53×` on Run A |
| **Wins** | `conv1d_audio_f32` | `19.71` | `38.67` | **`1.96×`** | `2.53×` on Run A |
| **Wins** | `unet_1280_16_nhwc_f16` | `89.68` | `163.03` | **`1.82×`** | `1.64×` on Run A |
| **Wins** | `conv3x3_nhwc_f16_64` | `26.62` | `38.98` | **`1.46×`** | `1.89×` on Run A |
| **Wins** | `lstm_32_4_128_f32` | `474.03` | `683.10` | **`1.44×`** | `1.76×` on Run A |
| **Wins** | `unet_640_32_nhwc_bf16` | `102.61` | `117.26` | **`1.14×`** | `1.15×` on Run A |
| **Wins** | `unet_320_64_nhwc_f16` | `96.64` | `102.71` | **`1.06×`** | Improved from `0.72×` (`#203`) |
| **Near parity** | `unet_1280_16_nchw_f16` | `118.09` | `114.08` | **`0.97×`** | Within 3% |
| **Near parity** | `unet_640_32_nhwc_f16` | `105.31` | `94.43` | `0.90×` | Within 10% |
| **Open gaps** | `i197_3to64_7x7_nhwc_f32` / `f16` | `568.36` / `580.34` | `203.52` / `156.96` | `0.36×` / `0.27×` | Improved after PR [`#205`](https://github.com/cleett/amda/pull/205) / [`#231`](https://github.com/cleett/amda/pull/231) (merged) |
| **Open gaps** | `conv3x3_grp4_nchw_f16` | `134.54` | `27.78` | `0.21×` | **`0.97×`** (`27.98 vs 27.15 µs`) after [`#205`](https://github.com/cleett/amda/pull/205) / [`#231`](https://github.com/cleett/amda/pull/231) |
| **Open gaps** | `i197_128to4_3x3_nchw_f32` | `220.30` | `36.92` | `0.17×` | **`0.43×`** (`2.39×` faster) after [`#205`](https://github.com/cleett/amda/pull/205) / [`#231`](https://github.com/cleett/amda/pull/231) |
| **Open gaps** | `i197_256g8_3x3_nchw_f32` / `f16` | `316.94` / `374.69` | `30.31` / `28.24` | `0.10×` / `0.08×` | `f16` **`0.75×`** (`44.07 vs 33.00 µs`) after [`#205`](https://github.com/cleett/amda/pull/205) / [`#231`](https://github.com/cleett/amda/pull/231) |

Round-2 `cuDNN` summary on `634415628` (`#205` + `#231` merged): **`11/22` shapes beat Stock ROCm MIOpen up to `3.22×`**, and `conv3x3_fused_add_relu_f16` improved from **`0.50× → 0.92×` (`53.20 vs 49.19 µs`, `1.85×` speedup)**. Full 22-shape baseline table is in [`gfx942-20261227-ecda250.md`](hardware_reports/gfx942-20261227-ecda250.md).

### Community `gfx1030` `#197` Verification (RX 6800 XT, `@OSguard`, [`#199#issuecomment-8104733854`](https://github.com/cleett/amda/pull/199#issuecomment-8104733854))

All six regressions reported in Issue `#197` were fixed by PR `#199` (all outputs match CPU):

| Convolution (`PyTorch 2.16 cu130`, median of 3) | Layout | Dtype | `747ddb9` (`ms`) | PR `#199` (`ms`) |
| --- | --- | --- | ---: | ---: |
| `3→64 7×7`, `8×3×224×224` | NHWC | FP32 | `5.49` | **`2.74`** |
| `3→64 7×7`, `8×3×224×224` | NHWC | FP16 | `3.39` | **`2.30`** |
| `3→8 7×7`, `8×3×224×224` | NHWC | FP32 | `4.66` | **`2.07`** |
| `128→4 3×3`, `4×128×64×64` | NCHW | FP32 | `0.74` | **`0.43`** |
| `256→256 3×3`, 8 groups, `8×256×28×28` | NCHW | FP32 | `2.70` | **`2.12`** |
| `256→256 3×3`, 8 groups, `8×256×28×28` | NCHW | FP16 | `2.78` | **`2.04`** |

---

## 4. Dense & FP8 GEMM Across SKUs (`AMDA_DISABLE_EXTERNAL_LLVM=1` where AOT covers SKU)

| GPU (ISA) | Shape | Dtype | AMDA (`TF/s`) | Stock ROCm (`TF/s`) | Ratio | Source |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **MI300X** (`gfx942`) | `1024³` | FP16 (`autotune`) | **`251.65`** | `234.83` (`10.2`) | **`1.07×` WIN** | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md) |
| **MI300X** (`gfx942`) | `4096³` | FP16 / BF16 | `716.06` / `709.36` | `763.70` / `758.87` (`10.2`) | `0.94×` / `0.93×` | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md) |
| **MI300X** (`gfx942`) | `8192³` | FP16 | `746.22` | `819.54` (`10.2`) | `0.91×` | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md) |
| **MI300X** (`gfx942`) | `4096×14336×4096` | FP16 | `782.44` | `828.35` (`10.2`) | `0.94×` | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md) |
| **MI300X** (`gfx942`) | `4096³` | FP8 `E4M3×E4M3` / `E5M2` (`fp8fast`) | `1,269.41` / `1,289.92` | `1,360.67` / `1,362.02` (`10.2`) | `0.93×` / `0.95×` | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md) |
| **MI300X** (`gfx942`) | `2048³` / `3584×512×3584` / `4096×256×4096` | FP16 | `358.17` / `341.55` / `311.01` | `519.01` / `460.51` / `366.96` (`10.2`) | `0.69×` / `0.74×` / `0.85×` | [`ecda250`](hardware_reports/gfx942-20261227-ecda250.md) |
| **MI325X** (`gfx942`) | `4096³` | BF16 / FP16 / FP8 | **`834.1`** / `818.0` / `1,488.5` | `828.8` / `~826` / `1,499.1` (`10.2`) | **`1.01×`** / `0.99×` / `0.99×` | [`m87`](hardware_reports/gfx942-20261215-m87.md) |
| **MI355X** (`gfx950`) | `4096³` | FP16 / BF16 / FP8 | `1,435.9` / `1,413.3` / `2,769.6` | `1,750.6` / `1,733.6` / `2,898.1` (`10.2`) | `0.82×` / `0.82×` / **`0.96×`** | [`#46`](https://github.com/cleett/amda/pull/46) |
| **R9700** (`gfx1201`) | `4096³` | FP16 / BF16 / FP8 | `92.3` / `90.2` / `143.6` | `151.7` / `150.0` / `317.1` (`10.1`) | `0.61×` / `0.60×` / `0.45×` *(pre-`#194`)* | [`gfx1201`](hardware_reports/gfx1201-20261221-9780160.md) |

*(Note: Suite A `TN` `1× MI300X` gains from merged PRs `#209` + `#231` on `634415628`: `4096×256×4096` `0.58× → 0.81×` ROCm (`+40%`), `3584×512×3584` `0.48× → 0.64×` default / `0.88×` autotuned, `1024³` `0.95× → 0.99×`. `gfx950` PR `#207` `v27` AOT and `gfx1201` PR `#210` `v28` AOT — `11.2 → 18.6 TF/s` on R9700 `4096³` F16 under `@hibagus` hardware test — are merged on `main` and pending full multi-shape re-sweeps.)*

---

## 5. `llama.cpp` `Qwen4-35B-A3B` (`v36`, `#138`) & `8× DP`

| Model & Build | Hardware | AMDA `pp512` (`tok/s`) | ROCm `pp512` (`tok/s`) | `pp512` Delta | AMDA `tg128` (`tok/s`) | ROCm `tg128` (`tok/s`) | `tg128` Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q8_0` (`b13603` `sm_89`) | `1× MI300X` | **`7,641.4`** | `6,860.8` | **`+11.4%`** | **`138.7`** | `136.2` | **`+1.9%`** |
| `Q8_0` (`b13146` `sm_89`) | `1× MI300X` | **`7,846.8`** | `6,666.3` | **`+17.7%`** | **`137.4`** | `137.4` | **`100.0%`** |
| `UD-Q4_K_M` (`b13603` `sm_89`) | `1× MI300X` | **`7,539.0`** | `6,902.0` | **`+9.2%`** | **`133.8`** | `132.4` | **`+1.1%`** |
| `UD-Q4_K_M` (`b13146` `sm_89`) | `1× MI300X` | **`7,782.9`** | `6,732.5` | **`+15.6%`** | **`133.3`** | `131.9` | **`+1.0%`** |
| `Q8_0` `8× DP` (`444.2B` params) | `8× MI300X` OAM | `31,338.6` (`pp1024`) | n/a | — | `770.9` (`tg64`) | `129.5` (1-GPU) | `0` faults |

Also verified: `Qwen3.8-27B Q4_0` `8× DP` NUMA-pinned at `724.6–729.5 tok/s` (`99.5%` of Stock ROCm `728.4`, `BIT_EXACT_MATCH`), and RDNA2 `gfx1030` `llama.cpp test-backend-ops` **`23,306 / 23,306`** PASS ([#83](https://github.com/cleett/amda/issues/83), [#150](https://github.com/cleett/amda/pull/150)).

---

## 6. `8× MI300X OAM` Collectives & Fused Tensor-Parallel Decode (`m9`)

Bare-metal Hot Aisle `ENC1-CLS01-SVR14` (`1.536 TiB` HBM3, `56` directed xGMI links, `25/25` soak rounds, `DMESG_DELTA=0`; [`gfx942-20261216-m9-hotaisle.md`](hardware_reports/gfx942-20261216-m9-hotaisle.md)):

| Workload | AMDA (`amda-nccl`) | Stock ROCm 10.2 (`RCCL`) | Ratio |
| --- | ---: | ---: | ---: |
| `AllReduce` `4 KiB` (`f16`, `graph-pipe`) | **`18.97 µs`** | `180.14 µs` (`hip-graph`) | **`9.50×` faster** |
| `AllReduce` `256 KiB` (`f16`, `graph-pipe`) | **`26.11 µs`** | `184.64 µs` (`hip-graph`) | **`7.07×` faster** |
| `AllReduce` `128 MiB` (`f32`, `graph-pipe`) | **`275.95 GB/s`** (`851.18 µs`) | `264.68–269.19 GB/s` | **`1.03×–1.04×` parity** |
| Fused TP Decode (`4096×512` `f16` / `bf16`) | **`32.64` / `32.48 µs`** | `196.20` / `200.60 µs` (`hip-graph`) | **`6.01×` / `6.18×` faster** |
| `8×` Node FP8 GEMM (`200` iters) | **`10.133 PFLOP/s` wall** | n/a | `1.24–1.31 PF/s` per GPU |

---

## 7. Honest Open Gaps & Pending Verification

| Area | Current State | Tracking |
| --- | --- | --- |
| **`triton_fa2` VRAM-spilled `num_stages=3`** (`1× MI300X`) | **CLOSED by M15 (`#283`–`#286`)**: native `HIPBackend` → COv5 `.hsaco` reaches **`264.0–335.7 TF/s`** (**`0.95×–1.03×` ROCm 10.2**, **`22.7×–50.4×`** vs M14, `cos_sim=1.0`); `> 64 KiB` spills (`s=4` `98,304 B` GEMM) fall back transparently to PTX → `__amda_ldsspill` where Stock ROCm hits `OutOfResources`. | [`0c76e1c`](hardware_reports/gfx942-20261229-0c76e1c.md) |
| **`cuDNN` small-`K` / grouped `i197_*`** (`1× MI300X`) | PRs [`#205`](https://github.com/cleett/amda/pull/205) & [`#231`](https://github.com/cleett/amda/pull/231) merged (`11/22` beat MIOpen; `conv3x3_grp4` `0.97×`, `conv3x3_fused_add_relu` `0.92×`). Only `i197_128to4_3x3_nchw_f32` (`0.43×`) and `i197_256g8_3x3_nchw_f16` (`0.75×`) remain below parity. | [`#204`](https://github.com/cleett/amda/issues/204) / [`#197`](https://github.com/cleett/amda/issues/197) |
| **Medium / skinny `MI300X` GEMMs** | Improved in `#209`/`#231` (`TN` `4096×256` `0.81×`, `3584×512` `0.64×`/`0.88×` autotuned, `NN` `2048³` `0.88×`, `4096³` `0.94×`). | Ongoing tuning |
| **CDNA4 `MI355X` (`gfx950`) multi-shape sweep** | PR [`#207`](https://github.com/cleett/amda/pull/207) (`v27` AOT + `#192` `LGKM_CNT` fix) hardware-verified and merged; baseline was `0.82×` FP16/BF16, `0.96×` FP8. | [`#25`](https://github.com/cleett/amda/issues/25) |
| **RDNA4 `R9700` (`gfx1201`) multi-shape sweep** | PR [`#210`](https://github.com/cleett/amda/pull/210) (Wave32 `.s` WMMA GEMMs + 4 `@hibagus` R9700 fixes + `v28` AOT) merged; awaiting full multi-shape community re-sweep. | [`#44`](https://github.com/cleett/amda/issues/44) |
| **`8× MI300X` `vLLM 0.36` V1 `TP=8` & M13 `DDP`/`FSDP2`/`QLoRA`** | Cross-process `amda-nccl` DMA-BUF rendezvous (`M10c`) and `8×` training suite are code-complete; awaiting `8× MI300X` cloud availability. | [`#26`](https://github.com/cleett/amda/issues/26), [`M10_PLAN.md`](M10_PLAN.md) |
| **M13/M14 eager LoRA & M17 FlexAttention/MM closure** | **M17 (`#310`–`#314`, `3c023e7`) closed FlexAttention**: FWD **`0.811 ms` (`1.882×` WIN)**, FWD+BWD **`2.799 ms` (`0.926×`, up from `0.27×`)**, `max_autotune_conv2d` **`1.117×` WIN**, `8/8` skinny 32/64 GEMMs **`1.04×–1.14×`**, `4096×256` f16 **`1.086×`**, `liger_sft` **`1.080×`**, `compile_sft` **`0.983×`**. Residual: `max_autotune` `4096³` `mm` e2e (`0.87×–0.91×`; raw `mm` `1.009×` in Run 2), `lora128` (`0.944×` / `0.949×`), `lora256` (`0.910×` / `0.913×`), `scaled_mm_fp8_4096` (`215.0 µs` default; `sk_db_128x128_fp8` `167.0 µs` raw vs `311.1 µs` e2e), and `4096×256` `bf16` (`61.8 µs` vs `41.4 µs` `f16`). | [`3c023e7`](hardware_reports/gfx942-20261230-3c023e7.md), [`M17_PLAN.md`](M17_PLAN.md) |
