# M17 Plan: Performance-Closure Batch (`G1`–`G7`)

Scope: Close the remaining verified performance gaps against Stock `ROCm 10.2` (`torch 2.17.0.dev20261229+rocm10.2`, `hip 7.17.26434`) on `1× AMD Instinct MI300X VF` (`gfx942`) across TorchInductor FlexAttention & `max_autotune` `mm`/`conv2d` (`G1`/`G2`), skinny/non-square/medium/FP8 GEMMs (`G3`), eager LoRA/SFT training (`G4`), `cuDNN` small-`K`/grouped convs (`G5`), TileLang `0.1.16` GEMM/FA (`G6`), and hardware-timed beam search autotuning backed by `# amda-tune-v1` (`G7`).

Invariants preserved: `std`-only Rust (Edition 2021, zero external crates), **`+0 B` `core_builtin.amda-aot` growth (`11,704,439 B`)**, `< 20 MiB` Layer 1 core tarball (`17,427,557 B` / `16.62 MiB`), `BAD_LDD=0`, `bad_maps=0`, `DMESG_DELTA=0`, zero `/opt/rocm` / `libamdhip64.so` / `libhsa-runtime64.so`, `torch.version.hip = None`, `torch._inductor.utils.is_rocm() = False`, and linear `main` history.

---

## 1. Track Scope & Shipped PRs (`#310`–`#314`)

| PR | Merge | Tracks | Scope |
| --- | --- | --- | --- |
| [`#310`](https://github.com/cleett/amda/pull/310) | `e348ddb` | `G1`, `G2` | TorchInductor `flex_attention` / `flex_decoding` AMD config hooks, `mm_common` `NUM_XCDS=8` PID swizzle, clean-room analytical MM config selector replacing `_origami_enabled`, and `HIPBackend.parse_options` `instruction_sched_variant` probe in `crates/amda-cli/src/wheel_shims.rs`. |
| [`#311`](https://github.com/cleett/amda/pull/311) | `3788e83` | `G4`, `G5`, `G6` | Lowered `tc4_min` to `cus*8.min(4096)` (`2432`), raised `is_tc_coarsen_eligible` SSA cap `512 → 1024`, added `probe_cdna_hip_sched_flags` in `clang.rs`; also trialed `BK=64B` DB `256x160`/`128x96` and relaxed cuDNN `MfmaIgemm` gates (reverted in `#313` after Run 1 showed regressions). |
| [`#312`](https://github.com/cleett/amda/pull/312) | `a1c7147` | `G3`, `G7` | Added standalone `crates/amda-compiler/src/cdna_skinny_sk.rs` (`; AMDA_CDNA_SKINNY_SK_MODULE v1`, 120-byte kernarg ABI): 14 `gfx942` kernels (`32x64`, `32x128`, `128x32`, `64x64` f16/bf16, persistent Stream-K `amda_sk_persist_128x64_{f16,bf16}`, DB `128x128` FP8 w/ 4-op SWAR + scale epilogue) + 2 `gfx950` kernels (`cdna4_pp_256x256_{f16,bf16}`); upgraded `tile_tuner.rs` with bounded hardware-timed beam search (`BeamSearchConfig`, `tile_config_neighbors`, `beam_search_tile_configs`); upgraded `tune_table.rs` with `TunedGemmChoice` (`split_k:<k>` col 17) and POSIX `flock` atomic merge-write; wired multi-module `cmd_tune` (`--beam-width`/`--max-evals`/`--exhaustive`) and `amda-cublas` online dispatch. |
| [`#313`](https://github.com/cleett/amda/pull/313) | `51b57e7` | `G1`, `G3`, `G4`, `G5` | Fixed `flex_attention.py:646` `AttributeError: 'dict' object has no attribute 'num_stages'` via `_AmdaFlexConfig(dict)` + native dataclass/namedtuple preservation + case-insensitive field mapping + positional `args[6]` `kernel_options` handling; reverted `cdna3_bf16_db.rs` to proven `v6` (`BK=128B` `128x112` DB + `256x160` SB), gated `AMDA_CDNA3_DB_128X96` opt-in (`== "1"`), aligned `tile_tuner.rs`/`tune_table.rs` (`Db256x160` `bk=64, lds_stages=1`), prioritized `Db64x64` ahead of `AsmPersistSk128x64` for underfilled non-square TN GEMMs, routed `gfx942` `4096³` FP8 to `Asm256x256`, and reverted PR `#311` `conv.rs` `MfmaIgemm` relaxations. |
| [`#314`](https://github.com/cleett/amda/pull/314) | `3c023e7` | `G3`, `G4`, `G7` | Fixed `launch_tune_candidate` in `crates/amda-cli/src/main.rs` to return an error when `req_sk > 1` exceeds the single-pass workspace instead of silently timing `split_k = 1` and persisting bogus `split_k:4`/`split_k:8` TSV rows; reverted `ASM_SPLITK_WS_BYTES` floor to `64 MiB` and removed CDNA3 `S256x256` FP8 `split_k = 4` forcing; mapped `data_parallel`/`xcd_remap:*` → `Some(1)` in `parse_split_k_grid_policy` so tuned `split_k = 1` rows are honored; raised `is_tc_coarsen_eligible` SSA cap `1024 → 2048` (unlocking `8192x1x1` `elementwise_kernel<128,4>` `__amda_tc4`). |

---

## 2. Live `1× MI300X` Iteration Log (Runs 1 → 3)

| Run | Commit | Cost | Key Findings & Fixes |
| --- | --- | ---: | --- |
| Run 1 | `a1c7147` | `$0.3460` (`626s`) | All 8 skinny 32/64 GEMMs beat ROCm (`1.04–1.12×`). `amda tune` beam search verified `24/24` zero-spill kernels. Caught `flex_attention` `'dict'.num_stages` error, PR `#311` `BK=64B` `128x96`+`256x160` regression (`37.71 ms / 94.99 ms` = `39.7%` of `lora256`, dropping `lora128`/`lora256` to `0.77×`), and PR `#311` `conv.rs` regressions (`i197_128to4` `157.3 µs`, `i197_256g8` `135.1 µs`). |
| Run 2 | `51b57e7` | `$0.3908` (`707s`) | **Huge jump**: FlexAttention FWD **`0.8123 ms` (`1.880×` ROCm)**, FWD+BWD **`0.921×`** (`cos=1.0`), `max_autotune_conv2d` **`1.087×`**, `liger_sft` **`1.051×`**, `compile_sft` **`0.988×`**, `lora128` `0.949×`, `lora256` `0.913×` (`94.99 → 79.24 ms`), `i197_128to4` `157.3 → 89.5 µs`, `i197_256g8` `135.1 → 103.2 µs`. Caught `cmd_tune` `64 MiB` workspace silently falling back to `split_k = 1` while persisting `split_k:4`/`8`, causing `2048³` beam (`85.6 µs`) and `scaled_mm_fp8_4096` (`325.4 µs`) regressions. |
| Run 3 | `3c023e7` | `$0.3847` (`696s`) | **Final M17 baseline**: Zero bogus `split_k:4`/`8` TSV rows; `2048³` beam recovered **`56.52 / 69.88 µs`** (`db_128x112` `43.28 / 42.92 µs` raw = `397–400 TF/s`), `4096x256 f16` beam **`41.36 µs` (`1.086×`)**, all 8 skinny GEMMs **`1.04–1.14×`**, `scaled_mm_fp8_4096` default recovered `325.4 → 215.0 µs`, FlexAttention FWD **`1.882×`** / FWD+BWD **`0.926×`**, `max_autotune_conv2d` **`1.117×`**, `liger_sft` **`1.080×`**, `compile_sft` **`0.983×`**, `8192x1x1` `elementwise_kernel<128,4>` coarsened to `__amda_tc4`, TileLang `3/3 PASS` (`tl_fa` **`1.470×`**). |

Total M17 `1× MI300X` cloud spend across all 3 runs: **`$1.1215`** (`$15.5221 → $16.6436 / $52.00`).

---

## 3. Verified Exit Gates (`3c023e7`, Run 3)

Full tables live in [`gfx942-20261230-3c023e7.md`](hardware_reports/gfx942-20261230-3c023e7.md).

- **Hygiene**: `core_builtin.amda-aot = 11,704,439 B` (`+0 B`), `tar.gz = 17,427,557 B` (`< 20 MiB`), `BAD_LDD = 0`, `bad_maps = 0`, `DMESG_DELTA = 0`, `torch.version.hip = None`, `utils.is_rocm() = False`.
- **`G1` FlexAttention BF16**: FWD **`1.882×`** (`0.8112 vs 1.5265 ms`), FWD+BWD **`0.926×`** (`2.7988 vs 2.5921 ms`, up from `0.27×`), `out/dq/dk/dv cos = 1.0`.
- **`G2` Inductor `max_autotune`**: `conv2d` **`1.117×`** (`0.2078 vs 0.2321 ms`), `mm_default` `0.906×` (raw `mm` `0.2205 vs 0.2225 ms` = **`1.009×`** in Run 2), `mm_triton` `0.873×` (raw `triton_mm` `0.2457 vs 0.2312 ms` = `0.941×` in Run 2), `cos = 1.0`.
- **`G3`/`G7` GEMMs & Beam Autotuner**: `cos = 1.0` on all 17 f16/bf16 shapes; all 8 skinny 32/64 shapes beat ROCm (`1.04–1.14×`); `4096x256 f16` **`1.086×`** beam (`1.027×` default); `4096³ f16` **`1.042×`**; `2048³ bf16` `0.925×` beam / `0.919×` default; `3584x512 bf16/f16` `0.907× / 0.882×`; `scaled_mm_fp8_4096` default `215.0 µs` (`0.743×`), `scaled_mm_fp8_8192` beam `1149.2 µs` (`957 TF/s`, `0.836×`).
- **`G4` Training**: `liger_sft` **`1.080×`**, `compile_sft` **`0.983×`** (`0` graph breaks), `lora128` `0.944×` (Run 2 `0.949×`), `lora256` `0.910×` (Run 2 `0.913×`), `qlora` `0.279×` peak VRAM, `grad_cos_sim >= 0.999987`.
- **`G5` cuDNN Convs**: `3to64 f32/f16` **`1.720× / 1.795×`**, `conv3x3_fused_add_relu_f16` **`1.060×`**, `i197_128to4_3x3_nchw_f32` `0.626×`, `i197_256g8_3x3_nchw_f16` `0.587×`, `cos = 1.0`.
- **`G6` TileLang `0.1.16`**: `3/3 PASS`, `tl_fa` **`1.470×`**, `tl_gemm_bf16` `0.927×` (Run 2 `0.964×`), `tl_gemm_f16` `0.883×`, `bad_maps = 0`.

---

## 4. M17.1 Resolved & Remaining M17.2 Targets

### Resolved in M17.1 (`a2d24e6`, Run 2)

- **`2 MiB` / `64 KiB` GPUVM Huge-Page VA Alignment**: `preferred_vram_va_align` in `crates/amda-hal/src/kfd.rs` eliminated non-2 MiB tensor misalignment (`*_mod2m=0x0`), driving `lora128` **`1.008×` WIN**, `compile_sft` **`1.032×` WIN**, `liger_sft` **`1.133×` WIN**, `lora256` **`0.968×`**, `4096×256 bf16/f16` **`1.041× / 1.077×` WIN**, `2048³ f16` **`0.999×`**, `4096³ bf16/f16` **`0.980× / 1.059×`**, and all 8 skinny 32/64 GEMMs **`1.11–1.30×` WIN**.
- **`amda tune` & Online `AMDA_AUTOTUNE=1` Calibration**: SplitMix64 PRNG inputs (`PATTERN` vs `randn` proved to cause a `23%` boost-clock delta), FP8 `bk=128`, `64 MiB` WS pruning, native output timing, explicit `split_k=1` + WS guard (`ONLINE_AUTOTUNE_PASS rows=6 elapsed_sec=2.97`), zero bogus `split_k` on `4096³`.
- **`__amda_tc4` SSA Cap**: Reverted `4096 → 2048` (keeping `AMDA_TRACE_TC_COARSEN=1`) after Run 1 proved `tc4` regressed `unrolled_elementwise_kernel` (`reg_types=2435`).

### Remaining M17.2 Targets

- **T1 (`max_autotune` & TileLang)**: Remove forced `instruction_sched_variant="local"` default in `wheel_shims.rs`, populate `xcc_count` in `DeviceProperties.create`, fast-path `cuGraphLaunch`, and diff TileLang `f16` HSACO / `clang` flags vs ROCm.
- **T2 (`scaled_mm_fp8_8192`/`4096` & `4096×14336` NN `bf16`)**: Route `8192³` FP8 to `Asm256x256` (`tune_table.rs`/`lib.rs`), interleave 32-op FP8 SWAR inside `mf0` (`cdna3_asm_gemm.rs`), explore `BK=64B` DB `256×256` FP8, and hoist/pre-transpose `4096×14336` NN `bf16` (`0.883×`).
- **T3 (`lora256 → >=1.00×`)**: 4× unrolled `amda_dtod_v4_u32` (`4.9 ms` in `lora256`) + `__amda_wg256` (zero reg doubling) for `> 2048`-reg elementwise kernels.
- **T4 (`cuDNN` `i197_128to4_3x3_nchw_f32` `0.626×` & `i197_256g8_3x3_nchw_f16` `0.587×`)**: 256-thread Split-C zero-workspace NCHW `3×3` `K<=8` `f32` direct conv + spatial-coalesced NCHW A-tile loader for grouped `f16` MFMA iGEMM.

---

## 5. M17.2 Closure Summary (`feat/m17-2-perf-closure`, Run 2 on `635426859`)

All four M17.2 tracks landed at **`+0 B` AOT (`11,704,439 B`)**, `M17_2_TAR_BYTES = 17,486,058 B`, `BAD_LDD = 0`, `bad_maps = 0`, `DMESG_DELTA = 0`, zero `/opt/rocm`, and full numerical parity (`cos = 1.0` on BF16/F16/F32, `cos = 0.999287` / `neg0_nans = 0` on FP8):

- **T1 (`wheel_shims.rs`)**: `flex_attention_bf16` FWD **`1.872×` WIN** (`0.8093 vs 1.5149 ms`), FWD+BWD **`0.925×`** (`2.7942 vs 2.5847 ms`), `max_autotune_conv2d_bf16` **`1.125×` WIN** (`0.2044 vs 0.2300 ms`), `max_autotune_mm_triton_4096` `0.888×` (up from `0.858×` Run 1), `xcc_count=8` propagated.
- **T2 (`cdna3_asm_gemm.rs`, `cdna_skinny_sk.rs`, `tile_tuner.rs`, `tune_table.rs`, `amda-cublas/src/lib.rs`)**: 3-inst OCP-to-FNUZ `-0.0` SWAR + standalone `amda_sk_256x224_swar_*` and `amda_sk_256x256_nn_{f16,bf16}` (`24` zero-spill kernels). `4096×14336×4096` NN bf16 improved `0.880× → 0.906×` (`801.04 vs 725.98 µs`); `scaled_mm_fp8_4096` improved `0.782× → 0.824×` (`199.68 µs`, probe `sk_256x256_fp8` `195.56 µs` = `702.80 TF/s`); `scaled_mm_fp8_8192` improved `0.802× → 0.827×` (`1,143.00 µs`, probe `sk_256x224_fp8` `1,139.84 µs` = `964.62 TF/s`). All 8 skinny `32/64` GEMMs win (`1.086–1.241×`), `4096×256` wins (`1.074–1.079×`), `4096³ f16` wins (`1.056×`).
- **T3 (`launch.rs`, `amdgpu_isa.rs`)**: 4× unrolled `amda_dtod_v4_u32` lifted `lora256` to **`0.979×`** (`286,827.2 vs 292,963.2 tok/s`), while `lora128` (**`1.008×`**), `compile_sft` (**`1.036×`**, `0` breaks), `liger_sft` (**`1.133×`**), and `qlora` (`0.279×` peak VRAM) all stayed green.
- **T4 (`conv_nchw_fast.rs`, `cudnn/{device,conv,tests}.rs`)**: **5/5 `G5` cuDNN benchmarks now beat Stock ROCm 10.2 MIOpen** — `i197_128to4_3x3_nchw_f32` **`1.008×` WIN** (`56.48 vs 56.93 µs`, up from `0.626×`), `i197_256g8_3x3_nchw_f16` **`1.036×` WIN** (`58.96 vs 61.10 µs`, up from `0.587×`), `i197_3to64_7x7_nhwc_f32` **`1.791×` WIN**, `i197_3to64_7x7_nhwc_f16` **`1.869×` WIN**, and `conv3x3_fused_add_relu_f16` **`1.113×` WIN**.

Full numbers live in [`gfx942-20261230-3c023e7.md`](hardware_reports/gfx942-20261230-3c023e7.md) Section 9.
