# M13 plan: Fine-tuning and training parity (`LoRA`, `QLoRA`, `Full SFT`, `torch.compile`)

Scope: Unmodified CUDA PyTorch fine-tuning and single-node training (`HuggingFace PEFT + TRL`, `bitsandbytes`, `Unsloth`, `Liger-Kernel`, `torch.compile`, and `Axolotl` on top of them) directly on `/dev/kfd` with numerical loss/gradient parity against Stock ROCm / CUDA and `>= 0.90×–1.05×` Stock ROCm training throughput (`tokens/sec`)
Invariants preserved: `std`-only Rust (Edition 2021, zero external crates), zero `/opt/rocm` userspace dependencies (`BAD_LDD=0`, `BAD_MAPS=0`), zero background daemon processes, **`+0 KiB` `core_builtin.amda-aot` growth** (`amda-core-linux-x86_64.tar.gz` stays at `~15.6 MiB < 20 MiB`), clean-room Apache-2.0 boundary, and linear `main` history

> **Tracking issues (prioritized strictly by highest user demand first, strict Weight Watcher):**
> - **Track 1 — P0 ([#237](https://github.com/cleett/amda/issues/237)):** Zero-AOT-bloat (`+0 KiB` in `core_builtin.amda-aot`) native FlashAttention-2 backward (`d ∈ {128, 256}` via Tier-1 JIT + `~/.cache/amda` + Tier-0 PTX fallback, `4D` + `varlen` + `GQA`) & zero-graph-break PyTorch custom-op autograd (`SDPA`, `flash-attn` 2/3, `xformers`).
> - **Track 2 — P0 ([#238](https://github.com/cleett/amda/issues/238)):** `bitsandbytes` QLoRA 4-bit quantization (`NF4`/`FP4` + double-quant `nested=True`) & fused 8-bit / paged optimizers (`AdamW8bit`, `PagedAdamW8bit`, `Lion8bit`).
> - **Track 3 — P1 ([#239](https://github.com/cleett/amda/issues/239)):** `Unsloth` / `Liger-Kernel` / `TorchInductor` Triton backward codegen audit, `cuBLAS` `beta != 0` (`beta = 1.0`) gradient-accumulation fast-path verification, & 500-step `expandable_segments` VMM churn hardening.
> - **Track 4 — P1 ([#240](https://github.com/cleett/amda/issues/240)):** Automated FP64-reference gradcheck, 0-day fine-tuning canary expansion (`peft`, `trl`, `bitsandbytes`, `liger-kernel`), single-node `DDP`/`FSDP2` verification, & live `1× MI300X` current-gen LoRA/QLoRA convergence + throughput exit gates.

---

## 1. Problem statement and explicit non-goals

Milestones `M10`–`M12` proved unmodified CUDA inference (`PyTorch 2.16 cu130`, `Triton 3.9`, `vLLM 0.36`, `SGLang`, `llama.cpp`) on `/dev/kfd`, and `amda-compat` already supports CNN backward training (`cuDNN` Conv `Forward`/`BackwardData`/`BackwardFilter` in [`conv.rs`](../crates/amda-compat/src/cudnn/conv.rs) and `BatchNorm` forward/backward in [`norm.rs`](../crates/amda-compat/src/cudnn/norm.rs), verified on a `ResNet-18` training step on `gfx1030`).

However, running real-world **LLM / VLM fine-tuning** (`BF16 LoRA`, `4-bit NF4 QLoRA`, `Full SFT`, or `torch.compile` training) hits four concrete gaps ordered by user demand:

1. **Attention backward bailout & missing `flash-attn` / `xformers` backward exports ([#237](https://github.com/cleett/amda/issues/237))**:
   - `_amda_sdpa` in [`wheel_shims.rs`](../crates/amda-cli/src/wheel_shims.rs) explicitly bails out to PyTorch's unshimmed `orig_sdpa` whenever `torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad)`—falling into `> 64 KiB` LDS PTX kernels (`0.02×` ROCm, ~60× slower) and breaking `torch.compile(fullgraph=True)`.
   - `flash_attn_2_cuda`, `flash_attn_interface` (`flash-attn` 3), and `xformers.ops.fmha` only shim forward entry points (`fwd`, `varlen_fwd`, `fwd_kvcache`), so `TRL` (`SFTTrainer` with `packing=True`), `Unsloth`, and `Axolotl` fail on step 1 backward (`flash_attn_2_cuda.bwd` / `varlen_bwd`).
2. **`bitsandbytes` inference-only coverage ([#238](https://github.com/cleett/amda/issues/238))**:
   - [`wheel_ops.rs`](../crates/amda-cublas/src/wheel_ops.rs) currently shims `dequantize_4bit`, `dequantize_blockwise`, and `igemmlt`, but QLoRA immediately calls `quantize_4bit` / `quantize_blockwise` (when quantizing BF16/FP16 base weights to NF4/FP4 + double-quantized `nested=True` `absmax` on load) and `AdamW8bit` / `PagedAdamW8bit` / `Lion8bit` on `optimizer.step()`.
3. **Backward GEMM `beta = 1.0` accumulation, Triton training kernels, and backward VMM churn ([#239](https://github.com/cleett/amda/issues/239))**:
   - Weight-gradient updates (`dW += dY^T @ X`) and microbatch gradient accumulation invoke `cublasGemmEx` / `cublasLtMatmul` across `TN`, `NN`, `NT`, and `TT` with **`beta = 1.0`**; every transposed ASM/Tile route must preserve in-place `C` accumulation without clobbering `C` or falling back to SIMT GEMM.
   - High-demand fine-tuning accelerators (`Unsloth`, `Liger-Kernel`, `TorchInductor`) emit Triton PTX backward kernels (fused linear + cross-entropy, RMSNorm bwd, RoPE bwd, SwiGLU/GeGLU bwd) that rely on zero-spill Wave64 reductions and variable-shape VMM (`expandable_segments:True`) stability across hundreds of steps.
4. **No automated fine-tuning canary or live convergence benchmark ([#240](https://github.com/cleett/amda/issues/240))**:
   - `zero-day-canary.yml` does not yet audit `peft`, `trl`, `bitsandbytes` optimizer symbols, or `liger-kernel`, and we have no automated 50-step loss/grad-norm parity gate against Stock ROCm.

### Scope prioritization (highest demand first, strict Weight Watcher) and explicit non-goals

- **Prioritized framework & current-gen model stack**: **`HuggingFace PEFT + TRL` + `bitsandbytes` + `Unsloth` / `Liger-Kernel` + `torch.compile`** (which also lights up `Axolotl` automatically since it layers on `PEFT` + `flash-attn` + `bitsandbytes` + `Liger`), targeting **current-gen open models** (**`Qwen4`**, **`DeepSeek-V4`**, **`Gemma-3`** — `head_dim ∈ {128, 256}`).
- **`0 KiB` AOT growth policy (Weight Watcher)**:
  - **Zero bytes added to `core_builtin.amda-aot`** (`amda-core-linux-x86_64.tar.gz` stays at `~15.6 MiB`). Unlike stateless inference microservices that cold-boot with `llc=none`, fine-tuning jobs run for minutes to hours on environments with `clang`/`llvm` (`amda_cuda_home` / Triton) and hit `~/.cache/amda` (`~70 µs` warm cache) after step 1 (with `amda bundle --from-cache` available for offline `.amda-aot` harvesting).
  - No dedicated `d = 64` or legacy 2023–2024 model kernels (`d < 128` masks cleanly inside the `d = 128` tile), and hosts without external `llc` (`AMDA_DISABLE_EXTERNAL_LLVM=1`) use a compact pure-Rust Tier-0 PTX fallback in `WHEEL_SHIM_KERNELS_PTX`.
- **Deferred / explicit non-goals**:
  - **Legacy `cuDNN` RNN/LSTM backward (`cudnnRNNBackward*`)**: Deferred—modern speech/audio fine-tuning (`Whisper`, `Qwen-Audio`, `Wav2Vec2`, TTS) uses Transformer + `Conv1d` (already supported by [`conv.rs`](../crates/amda-compat/src/cudnn/conv.rs)).
  - **Multi-node InfiniBand / RoCE 64+ GPU pretraining orchestration** (`Megatron-LM` / proprietary NCCL plugins) and **closed SASS-only `TransformerEngine` wheels**.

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
     - Recomputes `S_ij = Q_i @ K_j^T * scale` (applying `causal`, sliding-window `(wl, wr)`, ALiBi slopes, and `softcap` tanh derivative), `P_ij = exp(S_ij - LSE_i)`, `dV_j += P_ij^T @ dO_i`, `dP_ij = dO_i @ V_j^T`, `dS_ij = P_ij * (dP_ij - D_i) * scale`, `dK_j += dS_ij^T @ Q_i`, and accumulates `dQ_i += dS_ij @ K_j` into `dQ_accum` (`f32`) via hardware `atomicrmw fadd` (`!amdgpu.no.fine.grained.memory`), with optional deterministic split-KV buffer accumulation when `deterministic=True`.
     - Unified batch/sequence descriptor supports both **4D padded** tensors and **packed `varlen` (`cu_seqlens_q`, `cu_seqlens_k`)** sequences.
   - **`amda_flash_attn_bwd_post`** (`0 B` LDS, `256` threads): Coalesced `f32 -> f16/bf16` conversion of `dQ_accum` into `dQ` (handling arbitrary output strides).

### 2.2 PyTorch `custom_op` autograd & wheel backward shims

- Register `amda::sdpa_fwd` and `amda::sdpa_bwd` via `torch.library.custom_op` + `register_autograd` (with fake-tensor shape/stride meta functions) in [`wheel_shims.rs`](../crates/amda-cli/src/wheel_shims.rs) and remove the `requires_grad` bailout in `_amda_sdpa`, enabling zero-graph-break `torch.compile(fullgraph=True)` and `torch.utils.checkpoint` recomputation.
- Export `amdaWheelFlashAttnBwd` and `amdaWheelFlashAttnVarlenBwd` from `libamda_cublas.so`, wiring:
  - `flash_attn_2_cuda.{bwd, varlen_bwd}` & `flash_attn_3_cuda.{bwd, varlen_bwd}`
  - `flash_attn_interface.{flash_attn_func, flash_attn_varlen_func}` autograd `Function`s
  - `xformers.ops.fmha.memory_efficient_attention_backward`

---

## 3. Track 2 (P0): `bitsandbytes` QLoRA quantization & 8-bit / paged optimizers ([#238](https://github.com/cleett/amda/issues/238))

Target files:
- [`crates/amda-cublas/src/wheel_ops.rs`](../crates/amda-cublas/src/wheel_ops.rs) & [`crates/amda-cli/src/wheel_shims.rs`](../crates/amda-cli/src/wheel_shims.rs)
- [`crates/amda-runtime/src/memory.rs`](../crates/amda-runtime/src/memory.rs) & [`crates/amda-cuda/src/runtime.rs`](../crates/amda-cuda/src/runtime.rs)

1. **4-bit (`NF4`/`FP4`) & 8-bit blockwise quantization**:
   - Export `amdaBnbQuantizeBlockwise` and `bitsandbytes.cextension.lib` C-ABI symbols (`cquantize_blockwise_{fp16,bf16,fp32}{,_nf4,_fp4}`):
     - Per-block (`64..4096`) wave-reduced `absmax`, exact 16-level `NF4` / `FP4` decision-tree nibble packing (`2` values per `u8`), and 256-entry dynamic 8-bit codebook quantization.
     - Shim `bitsandbytes.functional.{quantize_4bit, quantize_nf4, quantize_fp4, quantize_blockwise}` with full `QuantState` and `compress_statistics=True` (`nested=True` double quantization).
2. **Fused 8-bit & 32-bit `CUstream` optimizers**:
   - Export `amdaBnbOptimizer8bitBlockwise` and `amdaBnbOptimizer32bit` (`coptimizer8bit_blockwise_grad_*`, `coptimizer32bit_grad_*`) implementing `AdamW`, `Lion`, `Momentum`, and `RMSprop` (`beta1`, `beta2`, `eps`, weight decay, bias correction, `gnorm_scale`, `skip_zeros`) against caller-provided 256-entry dynamic quantile maps (`qmap1`, `qmap2`) so optimizer checkpoints remain portable across CUDA and AMDA.
3. **Managed-memory paging (`PagedAdamW8bit` / `PagedAdamW32bit`)**:
   - Wire `cget_managed_ptr` / `cprefetch` + `cudaMallocManaged` / `cudaMemPrefetchAsync` / `cudaMemAdvise` cleanly over AMDA's `USERPTR` 1:1 SVM mappings.

---

## 4. Track 3 (P1): Triton/Inductor backward, `beta != 0` GEMMs, & VMM hardening ([#239](https://github.com/cleett/amda/issues/239))

Target files:
- [`crates/amda-cublas/src/lib.rs`](../crates/amda-cublas/src/lib.rs), [`crates/amda-compiler/src/ir.rs`](../crates/amda-compiler/src/ir.rs), [`crates/amda-runtime/src/memory.rs`](../crates/amda-runtime/src/memory.rs)

1. **`cuBLAS` `beta != 0` (`beta = 1.0`) gradient-accumulation fast path**:
   - Audit `cublasGemmEx`, `cublasGemmStridedBatchedEx`, and `cublasLtMatmul` across all 4 transpose modes (`TN`, `NN`, `NT`, `TT`) with `beta != 0` (`dW += dY^T @ X`), guaranteeing bit-accurate in-place `C` accumulation on native matrix-core ASM/Tile kernels with zero `C` clobbering or SIMT fallback.
2. **`Unsloth` / `Liger-Kernel` / `TorchInductor` Triton backward PTX audit**:
   - Capture and verify PTX backward kernels (fused linear + cross-entropy, RMSNorm bwd, RoPE bwd, SwiGLU/GeGLU bwd, Inductor fused reductions) in `isa_verify` across `gfx942`, `gfx950`, `gfx1201`, `gfx1100`, and `gfx1030` (`0` register spills, clean `!mmra` / workgroup LDS fences).
3. **500-step variable-length VMM & stream-pool stress**:
   - Exercise activation checkpointing + variable sequence lengths over 500+ steps under both `cudaMallocAsync` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, verifying zero VMA/GPUVM leaks and bounded peak VRAM.

---

## 5. Track 4 (P1): Canary radar, `DDP`/`FSDP2`, & live silicon exit gates ([#240](https://github.com/cleett/amda/issues/240))

1. **Offline gradcheck & 0-day canary CI**:
   - Deterministic `MockBackend` + FP64 reference finite-difference gradcheck tests for FA2 backward (`f16`/`bf16`, `causal`/`full`, `GQA`, `varlen`, `d ∈ {128, 256}`, masked `d < 128`, + Tier-0 PTX fallback), `bitsandbytes` NF4 double-quant + 20-step `AdamW8bit`/`Lion8bit`, and `beta = 1.0` GEMM accumulation across all transpose modes.
   - Extend `.github/workflows/zero-day-canary.yml` to audit `peft`, `trl`, `bitsandbytes`, and `liger-kernel` (`0` missing symbols, `100%` PTX pass across all 5 ISA shards).
2. **Live silicon exit gates (`1× MI300X` + community RDNA/APU; `8× MI300X` `DDP`/`FSDP2` when capacity opens)**:
   - **BF16 LoRA (`PEFT` + `TRL`, `packing=True` varlen)**: 50 steps on a current-gen `Qwen4` / `Gemma-3` / `DeepSeek-V4` checkpoint (`r=16`, `seq=2048`) vs Stock ROCm 7.1 — step-50 `|Δloss| < 1e-3`, grad-norm cosine similarity `> 0.999`, **`>= 0.95×` Stock ROCm `tok/s`**, `BAD_MAPS=0`, `DMESG_DELTA=0`.
   - **NF4 QLoRA + `PagedAdamW8bit`**: 50 steps on `Qwen4-35B-A3B` double-quant NF4 + gradient checkpointing — `|Δloss| < 2e-3`, peak VRAM within `<= 5%` of ROCm, `0` OOM/VMA faults.
   - **`torch.compile` Full SFT**: 50 steps BF16 — `0` graph breaks through `amda::sdpa_{fwd,bwd}`, **`>= 0.90×` Stock ROCm `tok/s`**.
   - **Single-node `DDP` / `FSDP2`**: `torchrun` overlapped backward compute stream + `amda-nccl` `AllReduce` / `ReduceScatter` + `AllGather` (`ncclAvg`) step parity.
   - **Weight Watcher package budget**: `core_builtin.amda-aot` `+0` bytes; `amda-core-linux-x86_64.tar.gz` stays at `~15.6 MiB` (`< 20.0 MiB`).
