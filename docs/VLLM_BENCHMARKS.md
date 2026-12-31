# AMDA `vLLM` Serving Benchmarks

Dedicated benchmark report for unmodified upstream PyPI `vllm serve` (`vLLM 0.36.0`, CUDA Graphs ON) running on AMDA with zero `/opt/rocm` userspace libraries loaded, compared against Stock AMD `ROCm 10.1` on the same GPU.

> **Related docs:** [PERFORMANCE.md](PERFORMANCE.md) (consolidated scorecard) · [BENCHMARKS.md](BENCHMARKS.md) (`amda bench`, kernel, and `llama.cpp` benchmarks) · [scripts/bench_vllm.py](../scripts/bench_vllm.py) (SSE trace harness)

> **Latest verified release:** [`261231.323`](https://github.com/cleett/amda/releases/tag/261231.323) (`main` @ `f931f4e`, PR [`#323`](https://github.com/cleett/amda/pull/323)).

---

## Test Environment & Methodology

| Setting | AMDA (`amda_v36`, Release `261231.323`) | Stock `ROCm 10.1` Baseline |
| --- | --- | --- |
| **GPU** | `1× AMD Instinct MI300X VF` (`gfx942`, `192 GB HBM3`, `304 CUs`, `8 XCDs`) | Same `1× MI300X VF` |
| **vLLM** | Unmodified PyPI `vllm==0.36.0` | `vllm==0.36.0` |
| **PyTorch / Triton** | `torch==2.17.0.dev20261229+cu134` (`cuda=13.4`, `hip=None`), `triton==3.9.0` | `torch==2.14.0+rocm10.1.0` (`hip=7.16.26385`) |
| **ROCm userspace** | `rocm_present=False` (`BAD_LDD=0`, `GPU_FAULTS_DELTA=0`) | `rocm_present=True` |
| **Package / AOT** | `amda-core-linux-x86_64.tar.gz` `17,679,348 B` (`16.86 MiB`), `core_builtin.amda-aot` `11,704,439 B` (`+0 B`) | Stock ROCm install |

Both stacks ran `vllm serve` sequentially via [`scripts/bench_vllm.py`](../scripts/bench_vllm.py) with:
- `--tensor-parallel-size 1 --gpu-memory-utilization 0.85 --max-model-len 8192 --generation-config auto --language-model-only`
- CUDA Graphs ON (`FULL_AND_PIECEWISE`), greedy decoding (`temperature=0.0`, `ignore_eos=True`)
- 2 warmup streaming requests (`max_tokens=64`), median of 3 uncached prefill runs (`~512` and `~2048` tokens), then 1 canonical streaming trace capturing exact per-chunk SSE arrival timestamps.

---

## 1. Headline Decode & Latency Scorecard (`amda_v36` vs `amda_v35` vs Stock `ROCm 10.1`)

| Model | Metric | Stock `ROCm 10.1` | `amda_v35` | **`amda_v36` (`261231.323`)** | vs `ROCm 10.1` |
| --- | --- | ---: | ---: | ---: | --- |
| **`meta-models/Muse-Glimmer-1.5-30B`** + DFlash-2 `k=15` (`384` new toks) | `decode_tok_s` | `111.30` | `110.18` | **`133.28`** | **`+19.75%`** |
| | `steady_tok_s` | `111.97` | `110.85` | **`134.33`** | **`+19.97%`** |
| | `median_inter_step_ms` | `23.692` | `24.329` | **`22.340`** | **`-1.352 ms`** (`-1.989 ms` vs `v35`) |
| | `p95_inter_step_ms` | `24.469` | `24.915` | **`22.861`** | **`-1.608 ms`** |
| | `ttft_ms` | `29.53` | `29.96` | `29.89` | `+0.36 ms` |
| | `peak_vram_gb` | `151.87` | — | `161.23` | `+9.36 GB` |
| **`meta-models/Muse-Glimmer-1.5-30B`** BF16 Base (`256` new toks) | `decode_tok_s` | `63.76` | `67.34` | **`67.02`** | **`+5.11%`** |
| | `steady_tok_s` | `63.93` | `67.61` | **`67.29`** | **`+5.26%`** |
| | `median_inter_step_ms` | `15.645` | `14.764` | **`14.858`** | **`-0.787 ms`** |
| | `p95_inter_step_ms` | `16.056` | `15.244` | **`15.339`** | **`-0.717 ms`** |
| | `ttft_ms` | `26.36` | `30.30` | `30.01` | `+3.65 ms` |
| | `peak_vram_gb` | `172.30` | — | `177.29` | `+4.99 GB` |
| **`Qwen/Qwen4-35B-A3B-FP8`** (pure `amd/` path, `256` new toks) | `decode_tok_s` | `144.02` | `148.42` | **`162.41`** | **`+12.77%`** |
| | `steady_tok_s` | `146.54` | `150.17` | **`165.08`** | **`+12.65%`** |
| | `median_inter_step_ms` | `6.825` | `6.661` | **`6.059`** | **`-0.766 ms`** |
| | `p95_inter_step_ms` | `6.920` | `6.750` | **`6.134`** | **`-0.786 ms`** |
| | `ttft_ms` | `37.32` | `26.85` | **`31.54`** | **`-5.78 ms`** |
| | `peak_vram_gb` | `166.97` | — | `173.78` | `+6.81 GB` |

**DFlash-2 speculative acceptance note:** `amda_v36` completed `384` tokens in `128` drafts / `257` accepted (`3.008 tok/step`), compared to Stock `ROCm 10.1` (`144` drafts / `241` accepted, `2.674 tok/step`). Independently of acceptance rate, raw per-step latency dropped from `24.329 ms` (`v35`) to **`22.340 ms`** (`v36`), which is **`+6.05%` faster** per step than Stock `ROCm 10.1`'s `23.692 ms`.

---

## 2. Prefill & Open Gaps

Median of 3 uncached `max_tokens=1` runs per prompt length:

| Model | Prompt length | AMDA `amda_v36` | Stock `ROCm 10.1` | Ratio (`AMDA / ROCm`) |
| --- | --- | ---: | ---: | ---: |
| `Muse-Glimmer-1.5-30B` + DFlash-2 `k=15` | `~512` (`502` toks) | `82.62 ms` (`6,076.0 tok/s`) | `73.84 ms` (`6,798.5 tok/s`) | `0.89×` |
| | `~2048` (`1968` toks) | `256.18 ms` (`7,682.1 tok/s`) | `210.86 ms` (`9,333.2 tok/s`) | `0.82×` |
| `Muse-Glimmer-1.5-30B` BF16 Base | `~512` (`502` toks) | `82.89 ms` (`6,056.2 tok/s`) | `74.64 ms` (`6,725.6 tok/s`) | `0.90×` |
| | `~2048` (`1968` toks) | `258.82 ms` (`7,603.7 tok/s`) | `210.96 ms` (`9,328.8 tok/s`) | `0.82×` |
| `Qwen/Qwen4-35B-A3B-FP8` | `~512` (`506` toks) | `50.81 ms` (`9,958.7 tok/s`) | `39.97 ms` (`12,659.5 tok/s`) | `0.79×` |
| | `~2048` (`1972` toks) | **`108.08 ms` (`18,245.7 tok/s`)** | `113.10 ms` (`17,435.9 tok/s`) | **`1.05×` WIN** |

Open gaps / tracked follow-ups:
- **Prefill (`512`–`2048`):** BF16 Muse-Glimmer prefill sits at `0.82×–0.90×` and Qwen4-FP8 `512`-token prefill sits at `0.79×` (while Qwen4-FP8 `2048`-token prefill beats ROCm at `1.05×`).
- **Peak VRAM:** `+5.0` to `+9.4 GB` higher than Stock `ROCm 10.1` across the three `vLLM 0.36.0` runs (all comfortably within `192 GB`).
- **Pre-existing `N=1, fp16, K <= 256` GEMV parity bug:** Tracked in [`#322`](https://github.com/cleett/amda/issues/322) (`amda_sk_gemv_tn_k256_f16`); BF16, `N=1` with `K=6656`, and all `N >= 2` FP16 shapes are unaffected.

---

## 3. `N=16` BF16 Graph-Replay Microbench (`amda_sk_gemm_{32x16,64x16}`)

Graph-replay timings (`rep=10`, `15` warmup, `50` timed CUDA-event iterations, `GPU_FAULTS_DELTA=0`) for the 10 Muse-Glimmer `N=16` BF16 linear shapes introduced in [`#323`](https://github.com/cleett/amda/pull/323) (module tag `v9`, `46` `gfx942` kernels, `nt_a` non-temporal A loads when `bn == 16`, coalesced `wtm == 16` LDS epilogue):

| Shape | `M × N × K` | `sk_32x16` | `sk_64x16` | `sk_persist_128x64` | `sk_128x32` |
| --- | --- | ---: | ---: | ---: | ---: |
| `gate_up` | `39936 × 16 × 6656` | **`150.88 us`** (`3.53 TB/s`) | `160.44 us` (`3.32 TB/s`) | `177.41 us` (`3.00 TB/s`) | `234.45 us` (`2.27 TB/s`) |
| `fc_33k` | `6656 × 16 × 33280` | **`120.09 us`** (`3.70 TB/s`) | `121.45 us` (`3.66 TB/s`) | `151.06 us` (`2.94 TB/s`) | `155.16 us` (`2.86 TB/s`) |
| `out_gate` | `4096 × 16 × 6656` | **`17.12 us`** (`3.21 TB/s`) | `17.71 us` (`3.10 TB/s`) | `27.99 us` (`1.96 TB/s`) | `23.43 us` (`2.34 TB/s`) |
| `down` | `6656 × 16 × 19968` | `79.82 us` (`3.34 TB/s`) | `84.45 us` (`3.16 TB/s`) | **`72.36 us`** (`3.69 TB/s`) | `80.80 us` (`3.30 TB/s`) |
| `lm_head_202k` | `202048 × 16 × 6656` | `738.73 us` (`3.65 TB/s`) | **`733.98 us`** (`3.67 TB/s`) | `846.06 us` (`3.19 TB/s`) | `949.73 us` (`2.84 TB/s`) |
| `qkv_target` | `8704 × 16 × 6656` | `39.25 us` (`2.96 TB/s`) | `39.70 us` (`2.93 TB/s`) | **`36.60 us`** (`3.18 TB/s`) | `60.04 us` (`1.94 TB/s`) |
| `qkv_draft` | `6144 × 16 × 6656` | **`24.92 us`** (`3.30 TB/s`) | `25.54 us` (`3.22 TB/s`) | `31.13 us` (`2.64 TB/s`) | `29.44 us` (`2.79 TB/s`) |
| `o_proj` | `6656 × 16 × 6656` | **`28.72 us`** (`3.10 TB/s`) | `29.96 us` (`2.97 TB/s`) | `32.02 us` (`2.78 TB/s`) | `30.28 us` (`2.94 TB/s`) |
| `hidden_proj` | `256 × 16 × 6656` | **`7.04 us`** (`0.52 TB/s`) | `7.90 us` (`0.46 TB/s`) | `100.53 us` (`0.04 TB/s`) | `11.09 us` (`0.33 TB/s`) |
| `kernel_proj` | `32 × 16 × 6656` | **`6.62 us`** (`0.10 TB/s`) | `7.37 us` (`0.09 TB/s`) | `98.83 us` (`0.01 TB/s`) | `14.54 us` (`0.04 TB/s`) |

- **Parity:** `1,408/1,408` checks passed across `sk_32x16` and `sk_64x16`, `SPLITK ∈ {1, 2, 4, 8}`, `bf16` and `f16` (`min_cos=0.9999983`, `max_abs_bf16=0.00781`, `max_abs_f16=0.00193`, `GPU_FAULTS_DELTA=0`).
- **Cache note:** On `down` (`266 MB` A repeated 10× back-to-back vs `256 MB` MI300X L2), `sk_persist_128x64` benefits from partial L2 hits whereas `sk_32x16` uses `nt_a` streaming; during full 52-layer inference (`60 GB >> L2`), weights are cold in L2 on every layer.

---

## 4. Runtime & Routing Verification

- **`Muse-Glimmer-1.5-30B` + DFlash-2:** `kv cache group sizes (64, 64, 64, 64, 16)`, `rocm_present=False`, `GPU_FAULTS_DELTA=0`.
- **`Qwen/Qwen4-35B-A3B-FP8`:** `Initialized AMD PLE embedding`, `QWEN4_EXP_QSA_TRITON`, zero `cudaHostRegister`, zero `qwen4_exp.nvidia`, `rocm_present=False`, `GPU_FAULTS_DELTA=0`.

---

## 5. Reproduction Commands

```bash
# 1. Wire AMDA drop-in shims into a standard PyPI CUDA vLLM venv (torch cu134 + triton 3.9 + vllm 0.36.0).
/path/to/amda/bin/amda python-setup --venv /path/to/venv-vllm-cuda --lib-dir /path/to/amda/lib
export LD_LIBRARY_PATH="/path/to/amda/lib:${LD_LIBRARY_PATH:-}"

# 2. Muse-Glimmer-1.5-30B + DFlash-2 k=15
/path/to/venv-vllm-cuda/bin/python scripts/bench_vllm.py \
  --python /path/to/venv-vllm-cuda/bin/python \
  --vllm-bin /path/to/venv-vllm-cuda/bin/vllm \
  --repo meta-models/Muse-Glimmer-1.5-30B \
  --key muse_glimmer_dflash2 --tag amda_v36 --dtype bf16 \
  --port 8011 --max-tokens 384 --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15}' \
  --extra-arg=--language-model-only \
  --server-log logs/muse_glimmer_dflash2.log \
  --out results/muse_glimmer_dflash2_amda_v36.json \
  --trace-out results/traces/muse_glimmer_dflash2_amda_v36.jsonl

# 3. Muse-Glimmer-1.5-30B BF16 Base
/path/to/venv-vllm-cuda/bin/python scripts/bench_vllm.py \
  --python /path/to/venv-vllm-cuda/bin/python \
  --vllm-bin /path/to/venv-vllm-cuda/bin/vllm \
  --repo meta-models/Muse-Glimmer-1.5-30B \
  --key muse_glimmer_bf16 --tag amda_v36 --dtype bf16 \
  --port 8012 --max-tokens 256 --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --extra-arg=--language-model-only \
  --server-log logs/muse_glimmer_bf16.log \
  --out results/muse_glimmer_bf16_amda_v36.json \
  --trace-out results/traces/muse_glimmer_bf16_amda_v36.jsonl

# 4. Qwen/Qwen4-35B-A3B-FP8 (pure amd/ path)
/path/to/venv-vllm-cuda/bin/python scripts/bench_vllm.py \
  --python /path/to/venv-vllm-cuda/bin/python \
  --vllm-bin /path/to/venv-vllm-cuda/bin/vllm \
  --repo Qwen/Qwen4-35B-A3B-FP8 \
  --key qwen4_fp8 --tag amda_v36 --dtype auto \
  --port 8013 --max-tokens 256 --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --extra-arg=--language-model-only \
  --extra-arg=--tokenizer=/path/to/Qwen4-35B-A3B-FP8/tokenizer-compat \
  --extra-arg=--tokenizer-mode=hf \
  --server-log logs/qwen4_fp8.log \
  --out results/qwen4_fp8_amda_v36.json \
  --trace-out results/traces/qwen4_fp8_amda_v36.jsonl
```
