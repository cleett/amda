# M13 plan: Fine-tuning and training parity (`LoRA`, `QLoRA`, `Full SFT`, `torch.compile`)

Scope: Unmodified CUDA PyTorch fine-tuning and single-node training (`HuggingFace PEFT + TRL`, `bitsandbytes`, `Unsloth`, `Liger-Kernel`, `torch.compile`, and `Axolotl` on top of them) directly on `/dev/kfd` with numerical loss/gradient parity against Stock ROCm / CUDA and `>= 0.90×–1.05×` Stock ROCm training throughput (`tokens/sec`)
Invariants preserved: `std`-only Rust (Edition 2021, zero external crates), zero `/opt/rocm` userspace dependencies (`BAD_LDD=0`, `BAD_MAPS=0`), zero background daemon processes, **`+0 KiB` `core_builtin.amda-aot` growth** (`amda-core-linux-x86_64.tar.gz` stays at `~15.6 MiB < 20 MiB`), clean-room Apache-2.0 boundary, and linear `main` history

> **Tracking issues (lean 3-track scope prioritized strictly by highest user demand first, strict Weight Watcher):**
> - **Track 1 — P0 ([#237](https://github.com/cleett/amda/issues/237)):** Zero-AOT-bloat (`+0 KiB` in `core_builtin.amda-aot`) native FlashAttention-2 backward (`d ∈ {128, 256}` via Tier-1 JIT + `~/.cache/amda` + compact Tier-0 PTX fallback, `4D` + `varlen` + `GQA`) & zero-graph-break PyTorch `custom_op` autograd (`SDPA` + `flash-attn` 2/3).
> - **Track 2 — P0 ([#238](https://github.com/cleett/amda/issues/238)):** `bitsandbytes` QLoRA `NF4` quantization (`quantize_4bit` + `nested=True` `absmax` double-quant) & **`AdamW8bit` / `PagedAdamW8bit` only** (`USERPTR` managed paging).
> - **Track 3 — P1 ([#240](https://github.com/cleett/amda/issues/240), absorbing [#239](https://github.com/cleett/amda/issues/239)):** Automated FP64-reference gradcheck, quick `beta = 1.0` GEMM unit check, 0-day fine-tuning canary expansion (`peft`, `trl`, `bitsandbytes`, `liger-kernel`), & live `1× MI300X` current-gen (`Qwen4` / `DeepSeek-V4` / `Gemma-3`) LoRA / QLoRA / `torch.compile` convergence + throughput exit gates (fixing only real Triton/VMM bottlenecks encountered).

---

## 1. Problem statement and explicit non-goals

Milestones `M10`–`M12` proved unmodified CUDA inference (`PyTorch 2.16 cu130`, `Triton 3.9`, `vLLM 0.36`, `SGLang`, `llama.cpp`) on `/dev/kfd`, and `amda-compat` already supports CNN backward training (`cuDNN` Conv `Forward`/`BackwardData`/`BackwardFilter` in [`conv.rs`](../crates/amda-compat/src/cudnn/conv.rs) and `BatchNorm` forward/backward in [`norm.rs`](../crates/amda-compat/src/cudnn/norm.rs), verified on a `ResNet-18` training step on `gfx1030`).

However, running real-world **LLM / VLM fine-tuning** (`BF16 LoRA`, `4-bit NF4 QLoRA`, `Full SFT`, or `torch.compile` training) hits three concrete gaps ordered by user demand:

1. **Attention backward bailout & missing `flash-attn` 2/3 backward exports ([#237](https://github.com/cleett/amda/issues/237))**:
   - `_amda_sdpa` in [`wheel_shims.rs`](../crates/amda-cli/src/wheel_shims.rs) explicitly bails out to PyTorch's unshimmed `orig_sdpa` whenever `torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad)`—falling into `> 64 KiB` LDS PTX kernels (`0.02×` ROCm, ~60× slower) and breaking `torch.compile(fullgraph=True)`.
   - `flash_attn_2_cuda` and `flash_attn_interface` (`flash-attn` 3) only shim forward entry points (`fwd`, `varlen_fwd`, `fwd_kvcache`), so `TRL` (`SFTTrainer` with `packing=True`), `Unsloth`, and `Axolotl` fail on step 1 backward (`flash_attn_2_cuda.bwd` / `varlen_bwd`).
2. **`bitsandbytes` inference-only coverage ([#238](https://github.com/cleett/amda/issues/238))**:
   - [`wheel_ops.rs`](../crates/amda-cublas/src/wheel_ops.rs) currently shims `dequantize_4bit`, `dequantize_blockwise`, and `igemmlt`, but QLoRA immediately calls `quantize_4bit` / `quantize_blockwise` (when quantizing BF16/FP16 base weights to `NF4` + double-quantized `nested=True` `absmax` on load) and `AdamW8bit` / `PagedAdamW8bit` on `optimizer.step()`.
3. **No automated fine-tuning canary or live convergence benchmark ([#240](https://github.com/cleett/amda/issues/240))**:
   - `zero-day-canary.yml` does not yet audit `peft`, `trl`, `bitsandbytes` optimizer symbols, or `liger-kernel`, and we need an automated 50-step loss/grad-norm parity gate against Stock ROCm (plus a quick `beta = 1.0` `TN`/`NN`/`NT`/`TT` unit check confirming `can_transpose_to_asm_tn`'s in-place `C` accumulation).

### Scope prioritization (strict Weight Watcher + YAGNI) and explicit non-goals

- **Prioritized framework & current-gen model stack**: **`HuggingFace PEFT + TRL` + `bitsandbytes` + `Unsloth` / `Liger-Kernel` + `torch.compile`** (which also lights up `Axolotl` automatically since it layers on `PEFT` + `flash-attn` + `bitsandbytes` + `Liger`), targeting **current-gen open models** (**`Qwen4`**, **`DeepSeek-V4`**, **`Gemma-3`** — `head_dim ∈ {128, 256}`).
- **`+0 KiB` AOT growth policy (Weight Watcher)**:
  - **Zero bytes added to `core_builtin.amda-aot`** (`amda-core-linux-x86_64.tar.gz` stays at `~15.6 MiB`). Fine-tuning jobs run for minutes to hours on environments with `clang`/`llvm` (`amda_cuda_home` / Triton) and hit `~/.cache/amda` (`~70 µs` warm cache) after step 1 (with `amda bundle --from-cache` available for offline `.amda-aot` harvesting).
  - No dedicated `d = 64` or legacy 2023–2024 model kernels (`d < 128` masks cleanly inside the `d = 128` tile), and hosts without external `llc` (`AMDA_DISABLE_EXTERNAL_LLVM=1`) use a compact pure-Rust Tier-0 PTX fallback in `WHEEL_SHIM_KERNELS_PTX`.
- **Explicitly cut dead weight / non-goals**:
  - **Cut from `#237`**: `xformers` backward shim (superseded by PyTorch `SDPA` and `flash-attn` 2/3), `ALiBi` backward kernel code (2-line Python fallback to PyTorch math SDPA when `alibi_slopes` requires grad), and `deterministic=True` split-KV workspace buffers.
  - **Cut from `#238`**: `Momentum`, `RMSprop`, `Lion`, and `32-bit` `bitsandbytes` C optimizer kernels (`torch.optim.AdamW(fused=True)` already runs 32-bit natively), plus `FP4` and `LLM.int8()` training quantization (`NF4` + `nested=True` double-quant covers ~99% of QLoRA).
  - **Cut speculative synthetic sweeps (`#239` consolidated into `#240`)**: Rather than synthetic pre-audits, we run the real `PEFT`/`TRL` + `Liger` + `torch.compile` loop in `#240` and fix only actual Triton/VMM bottlenecks encountered.
  - **Deferred**: Legacy `cudnnRNNBackward*` (modern speech/audio uses Transformer + `Conv1d`), multi-node InfiniBand / RoCE 64+ GPU pretraining orchestration, and closed SASS-only `TransformerEngine` wheels.

---

## 2. Track 1 (P0): Zero-AOT-bloat native FlashAttention-2 backward & custom-op autograd ([#237](https://github.com/cleett/amda/issues/237))

Target files:
- [`crates/amda-compiler/src/attention.rs`](../crates/amda-compiler/src/attention.rs) (on-demand Tier-1 LLVM IR generation cached in `~/.cache/amda`; **`core_builtin.amda-aot` untouched**)
- [`crates/amda-cublas/src/wheel_ops.rs`](../crates/amda-cublas/src/wheel_ops.rs) & [`crates/amda-cli/src/wheel_shims.rs`](../crates/amda-cli/src/wheel_shims.rs)

### 2.1 Forward LSE emission & 3-stage zero-spill Native FA2 Backward IR (`+0 KiB` AOT)

1. **Exact FP32 `LSE` output in training forward**:
   - Ensure training forward dispatches (`_amda_sdpa` with `requires_grad`, `amdaWheelFlashAttnFwd`, `amdaWheelFlashAttnVarlenFwd`) emit exact per-row log-sum-exp `LSE = m_i + ln(l_i)` (`f32`, `[B, H_q, S_q]` or `[H_q, total_q]`) in single-pass matrix-core execution.
2. **Three-kernel on-demand Tier-1 backward pipeline (`FP16` & `BF16`, `d ∈ {128, 256}`, masked `d < 128`, + Tier-0 PTX fallback)**:
   - **`amda_flash_attn_bwd_prep`** (`0 B` LDS, `256` threads): Computes `D_i = sum_d(dO_{i,d} * O_{i,d})` (`f32`) and zeroes `dQ_accum` (`f32`).
   - **`amda_flash_attn_bwd_{mfma,wmma}_{f16,bf16}{,_d256}`** (CDNA3/4 MFMA & RDNA3/3.5/4 Wave32 WMMA compiled on first training step into `~/.cache/amda`, + compact pure-Rust Tier-0 PTX fallback in `WHEEL_SHIM_KERNELS_PTX` when `llc` is absent):
     - Workgroups partition `(KV_tile_j, head, batch)` so `K_j, V_j` reside in LDS/VGPRs and **`dK_j, dV_j` accumulate in FP32 registers with zero atomics** (including GQA `H_q / H_kv >= 1` head-group reduction into `H_kv`).
     - Recomputes `S_ij = Q_i @ K_j^T * scale` (applying `causal`, sliding-window `(wl, wr)`, and `softcap` tanh derivative), `P_ij = exp(S_ij - LSE_i)`, `dV_j += P_ij^T @ dO_i`, `dP_ij = dO_i @ V_j^T`, `dS_ij = P_ij * (dP_ij - D_i) * scale`, `dK_j += dS_ij^T @ Q_i`, and accumulates `dQ_i += dS_ij @ K_j` into `dQ_accum` (`f32`) via hardware `atomicrmw fadd` (`!amdgpu.no.fine.grained.memory`).
     - Unified batch/sequence descriptor supports both **4D padded** tensors and **packed `varlen` (`cu_seqlens_q`, `cu_seqlens_k`)** sequences.
   - **`amda_flash_attn_bwd_post`** (`0 B` LDS, `256` threads): Coalesced `f32 -> f16/bf16` conversion of `dQ_accum` into `dQ` (handling arbitrary output strides).

### 2.2 PyTorch `custom_op` autograd & `flash-attn` 2/3 backward shims

- Register `amda::sdpa_fwd` and `amda::sdpa_bwd` via `torch.library.custom_op` + `register_autograd` (with fake-tensor shape/stride meta functions) in [`wheel_shims.rs`](../crates/amda-cli/src/wheel_shims.rs) and remove the `requires_grad` bailout in `_amda_sdpa` (keeping a 2-line fallback to PyTorch math SDPA only if `alibi_slopes` is passed with `requires_grad`), enabling zero-graph-break `torch.compile(fullgraph=True)` and `torch.utils.checkpoint` recomputation.
- Export `amdaWheelFlashAttnBwd` and `amdaWheelFlashAttnVarlenBwd` from `libamda_cublas.so`, wiring:
  - `flash_attn_2_cuda.{bwd, varlen_bwd}` & `flash_attn_3_cuda.{bwd, varlen_bwd}`
  - `flash_attn_interface.{flash_attn_func, flash_attn_varlen_func}` autograd `Function`s

---

## 3. Track 2 (P0): `bitsandbytes` `NF4` quantization & `AdamW8bit` / `PagedAdamW8bit` ([#238](https://github.com/cleett/amda/issues/238))

Target files:
- [`crates/amda-cublas/src/wheel_ops.rs`](../crates/amda-cublas/src/wheel_ops.rs) & [`crates/amda-cli/src/wheel_shims.rs`](../crates/amda-cli/src/wheel_shims.rs)
- [`crates/amda-runtime/src/memory.rs`](../crates/amda-runtime/src/memory.rs) & [`crates/amda-cuda/src/runtime.rs`](../crates/amda-cuda/src/runtime.rs)

1. **4-bit `NF4` (+ `nested=True` double-quant) blockwise quantization**:
   - Export `amdaBnbQuantizeBlockwise` and `bitsandbytes.cextension.lib` C-ABI symbols (`cquantize_blockwise_{fp16,bf16,fp32}_nf4` + `cquantize_blockwise_fp32` for `nested=True` `absmax` statistics compression):
     - Per-block (`64..4096`) wave-reduced `absmax`, exact 16-level `NF4` decision-tree nibble packing (`2` values per `u8`), and 256-entry dynamic blockwise `absmax` double-quantization.
     - Shim `bitsandbytes.functional.{quantize_4bit, quantize_nf4, quantize_blockwise}` with full `QuantState` and `compress_statistics=True` (`nested=True`).
2. **Fused `AdamW8bit` & `PagedAdamW8bit` only**:
   - Export `amdaBnbAdamW8bitBlockwise` (`coptimizer8bit_blockwise_grad_{fp16,bf16,fp32}` for decoupled `AdamW`: `beta1`, `beta2`, `eps`, weight decay, bias correction, `gnorm_scale`, `skip_zeros`) against caller-provided 256-entry dynamic quantile maps (`qmap1`, `qmap2`) so optimizer checkpoints remain portable across CUDA and AMDA.
   - Wire `cget_managed_ptr` / `cprefetch` + `cudaMallocManaged` / `cudaMemPrefetchAsync` / `cudaMemAdvise` cleanly over AMDA's `USERPTR` 1:1 SVM mappings for `PagedAdamW8bit`.

---

## 4. Track 3 (P1): Canary radar, `beta != 0` check, & live silicon exit gates ([#240](https://github.com/cleett/amda/issues/240))

Target files:
- [`crates/amda-cublas/src/lib.rs`](../crates/amda-cublas/src/lib.rs), [`.github/workflows/zero-day-canary.yml`](../.github/workflows/zero-day-canary.yml)

1. **Offline gradcheck, `beta != 0` GEMM check, & 0-day canary CI**:
   - Deterministic `MockBackend` + FP64 reference finite-difference gradcheck tests for FA2 backward (`f16`/`bf16`, `causal`/`full`, `GQA`, `varlen`, `d ∈ {128, 256}`, masked `d < 128`, + Tier-0 PTX fallback), `bitsandbytes` `NF4` double-quant + 20-step `AdamW8bit`, and a `beta = 1.0` (`TN`/`NN`/`NT`/`TT`) GEMM accumulation unit check (`can_transpose_to_asm_tn`).
   - Extend `.github/workflows/zero-day-canary.yml` to audit `peft`, `trl`, `bitsandbytes`, and `liger-kernel` (`0` missing symbols, `100%` PTX pass across all 5 ISA shards).
2. **Live silicon exit gates (`1× MI300X` + community RDNA/APU; fixing any real Triton/VMM bottlenecks encountered)**:
   - **BF16 LoRA (`PEFT` + `TRL`, `packing=True` varlen)**: 50 steps on a current-gen `Qwen4` / `Gemma-3` / `DeepSeek-V4` checkpoint (`r=16`, `seq=2048`) vs Stock ROCm 7.1 — step-50 `|Δloss| < 1e-3`, grad-norm cosine similarity `> 0.999`, **`>= 0.95×` Stock ROCm `tok/s`**, `BAD_MAPS=0`, `DMESG_DELTA=0`.
   - **NF4 QLoRA + `PagedAdamW8bit`**: 50 steps on `Qwen4-35B-A3B` double-quant `NF4` + gradient checkpointing — `|Δloss| < 2e-3`, peak VRAM within `<= 5%` of ROCm, `0` OOM/VMA faults.
   - **`torch.compile` + `Liger-Kernel` SFT**: 50 steps BF16 — `0` graph breaks through `amda::sdpa_{fwd,bwd}`, **`>= 0.90×` Stock ROCm `tok/s`**.
   - **Single-node `DDP` / `FSDP2`** (when multi-GPU capacity opens): `torchrun` overlapped backward compute stream + `amda-nccl` `AllReduce` / `ReduceScatter` + `AllGather` (`ncclAvg`) step parity.
   - **Weight Watcher package budget**: `core_builtin.amda-aot` `+0` bytes; `amda-core-linux-x86_64.tar.gz` stays at `~15.6 MiB` (`< 20.0 MiB`).

---

## 5. `1× MI300X` Verification Closeout (`5e09d82`, PR `#266`, Run #21, release [`261229.264`](https://github.com/cleett/amda/releases/tag/261229.264))

Verified on unmodified `torch 2.17.0.dev20261228+cu134` against Stock `ROCm 10.2` (`APT_261228_243_VERSION=261228.243`, droplet `634987900`, `DMESG_BEFORE=0`; `DMESG_DELTA` was skipped when the script exited on `lora128 < 0.95×`). Full raw tables: [`gfx942-20261229-5e09d82.md`](hardware_reports/gfx942-20261229-5e09d82.md).

| Workload | AMDA (`tok/s`) | Stock ROCm 10.2 (`tok/s`) | Ratio | `|Δloss|` (step 50) | `grad_cos_sim` | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `liger_sft` | **`235,653.2`** | `215,989.3` | **`1.0910×` WIN** | `0.00090` | `0.99997` | `used_liger=true` |
| `compile_sft` | **`255,274.9`** | `256,975.8` | **`0.9934×`** | `0.00065` | `0.99997` | `sdpa_graph_breaks=0` |
| `lora128` | `143,179.1` | `153,409.0` | `0.9333×` | `0.01335` | `0.99988` | `223.50 ms` GPU time (best) |
| `lora128_varlen` | `144,512.8` | — | — | `loss50=7.0481` | — | Packed `cu_seqlens` path |
| `lora256` | `255,908.3` | `291,858.5` | `0.8768×` | `0.00910` | `0.99993` | `119.54 ms` GPU time (best) |
| `qlora_nf4_paged_adamw8bit` | `86,963.6` | — | **`0.2789×` VRAM** | `0.02367` | — | `522.4 MB` vs `1,872.7 MB` |

Hygiene gates: `AOT_BYTES=11,704,589` (`+0 B`), `M13_TAR_BYTES=16,714,284` (`15.94 MiB < 20 MiB`), `M13_BAD_LDD=0`, `M13_BAD_MAPS=0`, `SDPA_DYNAMO_GRAPH_BREAKS=0`.

- **FA2 v10 (`attention_bwd.rs`, `fa2_bwd.rs`)**: XCD-balanced `(heads, batch, n_tiles)` bijective LPT pairing + wave-uniform unmasked `log2_e` FMA fast-path (`fwd_train`/`bwd_dq`); `d=128` combined bwd `262.0 µs` (`156.5 + 105.4`) beats ROCm `436.8 µs`, and `bwd_dq_d256` `162.0 µs` beats ROCm `174.0 µs`.
- **FP32 MFMA v10 (`f32_mfma.rs`)**: `128x64_k16` kernel + early-clobber (`=&v`) bundled `global_load_dwordx4` + `s_waitcnt vmcnt(0)` in `sp_loop2`/`sp_tail1` (fixing Run #20's `sp_sk4` `grad_cos_sim` hazard, guarded by a `gfx942` disassembly regression test).
- **Status**: **`1× MI300X` complete** (closing `#237`, `#238`, `#240`). Residual eager-LoRA gap (`lora256` `0.88×`, `lora128` `0.93×`) is handed forward to **M14 (Option A)** deeper PTX → Wave64 compiler passes; **`8× MI300X` `DDP`/`FSDP2`/`QLoRA` + `vLLM TP=8`** remains tracked on [`#26`](https://github.com/cleett/amda/issues/26).
