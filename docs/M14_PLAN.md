# M14 Plan: Deeper PTX → Wave64 Compiler Passes (Option A)

Scope: Zero-Python-coupling AMDGPU compiler passes inside `amda-compiler` (`ir.rs`, `legalize_sm80.rs`, `lds_spill.rs`, `llvm_toolchain.rs`, `cache.rs`) accelerating unmodified CUDA PTX across **both** inference (`vLLM`/`SGLang` decode ops, `Triton`, `llama.cpp`) and training (`LoRA`/`QLoRA`/`Liger`/`torch.compile`).
Invariants preserved: `std`-only Rust (Edition 2021, zero external crates), zero `/opt/rocm` userspace dependencies (`BAD_LDD=0`, `BAD_MAPS=0`), zero background daemons, **`+0 B` `core_builtin.amda-aot` growth (`11,704,589 B`)**, clean-room Apache-2.0 boundary, and linear `main` history.
Explicitly skipped: Retargeting TorchInductor or Triton via Python hooks (fragile across `+cu134` nightlies, zero gain on non-Triton inference).

---

## 1. Empirical Baseline (`1× MI300X` Run #21, `5e09d82` vs Stock ROCm 10.2)

Scaling Run #21 AMDA GPU profiles (`/ 1.5`) to match Stock ROCm 10.2's 20 profiled steps ([`gfx942-20261229-5e09d82.md`](hardware_reports/gfx942-20261229-5e09d82.md)):

| Workload | Category | AMDA (ms) | Stock ROCm 10.2 (ms) | Delta | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `lora128` | **PTX (`at::native::*`)** | **`57.17`** (`38.4%`) | `~40.55` | **`+14–16 ms` (`1.35×–1.41×`)** | `vectorized_elementwise_kernel<4, bf16>`, `converting_copy` (`f32↔bf16`), `reduce_kernel` |
| `lora128` | FA2 (`amda_fa2_*`) | **`14.64`** | `20.65` | **`-6.01 ms` (WIN)** | `d=128` bwd already `1.67×` faster than ROCm |
| `lora128` | GEMM (`cdna3_bf16_db` / `f32_mfma`) | `68.78` | `~55–60` | `+10–15 ms` | Outside PTX→Wave64 scope |
| `lora256` | **PTX (`at::native::*`)** | **`29.35`** (`36.8%`) | `~19.52` | **`+8.4–9.8 ms` (`1.43×`)** | Same `bf16` elementwise / copy / reduction PTX tax |
| `triton_fa2` | `num_stages=1`/`2` (native LDS) | `5.94` / `6.58` | `0.94` | **`6.3×` slower** | `ldmatrix` + `mma.sync` `ds_bpermute` crossbar wall |
| `triton_fa2` | `num_stages=3` (`90 KiB` `.shared`) | `~10.4` | `0.94` | **`0.09×` ROCm** | `lds_spill` flat-pointer `select` + MMA clustering disabled |

---

## 2. Seven Code-Level Blockers

1. **`align 1` blanket poison + `byref` pointer provenance collapse (`ir.rs`)**: Any kernel with a `>= 256 B` `byref` param forces `align 1` on generic loads even after promotion; `detect_single_param_global_origins` and `detect_readonly_global_ptr_params` only track top-level 8-byte `is_global_ptr` params (missing `std::array<char*, N>` inside `byref` structs) and taint scalar arithmetic as `Origin::Mixed`; `kernel_has_pure_global_generic` is an all-or-nothing boolean that leaves generic loads flat whenever `.shared`/`.const` is touched; PTX `.nc` is dropped instead of lowered to `!invariant.load !0`.
2. **`shfl.sync.down` (`d=1,2,4,8`) falls back to `ds_bpermute` + Wave32-emulation tax (`ir.rs`)**: `ShuffleMode::Down`/`Up` only optimize `d ∈ {0, 16}`; `shfl` predicate output emits 11 ops even for immediate clamps; `WarpVote` recomputes `mbcnt`/shift per vote and re-runs `ballot.i64(true)` for `vote.all`; `elect.sync` uses `brev + clz` instead of `cttz`; `bar.red` uses 3 barriers and 1 LDS atomic per thread.
3. **CUDA `vec4 bf16` (64-bit) vs ROCm `vec8 bf16` (128-bit) & scalar `bf16` conversions (`ir.rs`)**: `converting_copy_kernel_cuda<f32↔bf16>` burns `22.7 ms` (`10.2%` of `lora128`). `cvt.rn.bf16{,x2}.f32` emits scalar `fptrunc` instead of branchless RNE SWAR + `v_perm_b32`; `bf16 abs` uses `fpext -> fabs -> fptrunc` instead of `and i16, 32767`.
4. **`WARP_PACK64` rejects mixed-LDS/generic kernels (`ir.rs`)**: Disqualifies `block=[32,1,1]` kernels touching both `.shared` and generic pointers, dynamic `.extern .shared`, or helper functions, leaving them at 50% Wave64 SIMD utilization.
5. **`ldmatrix` + `mma.sync` LDS-crossbar wall (`legalize_sm80.rs`, `ir.rs`)**: `expand_ldmatrix` emits `4–8 ds_bpermute + ld.shared`, followed by 24 more `ds_bpermute`s in `emit_cdna_cluster_a_ops` / `b_words` (`32–40 ds_bpermute` per 2 MFMAs). `find_cdna_mma_cluster_end` aborts on any `LlvmSpan` or loop backedge, scattering accumulators every K-iteration. RDNA3/4 (`gfx11`/`gfx12`) lacks clustering/K-chaining.
6. **`lds_spill` (`> 64 KiB` `.shared`) flattens every LDS access and disables MMA clustering (`lds_spill.rs`, `ir.rs`)**: Emits flat `ptr` `select` on offsets `< 64 KiB`, forces L2 `workgroup` fences per barrier, and bans CDNA MMA clustering.
7. **Missing `blockDim` specialization, runtime `udiv` for `%nctaid`, and `1,1024` bounds (`ir.rs`)**: Emits runtime `udiv` for `%nctaid.{x,y,z}`, compiles without exact launch bounds, and zero-initializes multi-block `declare_reg_slots` even when dominated by a def.

---

## 3. Five-Phase Implementation Plan

### Phase 1: Memory Pipeline, Per-Register Address-Space Inference, & Packed `bf16` *(Highest ROI)*
- **Files**: [`ir.rs`](../crates/amda-compiler/src/ir.rs), [`cache.rs`](../crates/amda-compiler/src/cache.rs)
- Restrict `align 1` strictly to `Constant`, non-pointer param reads, and unresolved `Generic` loads with `>= 256 B` `byref` params.
- Per-register `AddressSpace` lattice (`detect_reg_addr_spaces`) promoting provably-global `Generic` accesses to `addrspace(1)` even inside mixed-`.shared` kernels (`reduce_kernel`, `rms_norm`, `softmax`, `Triton`).
- Extend `detect_single_param_global_origins` to fix scalar-offset `Mixed` tainting and track `byref` struct field pointer provenance `(param_idx, byte_offset)`, hoisting uniform `addrspace(4)` loads in `entry:`.
- Lower PTX `.nc` (`ld.global.nc`) to `!invariant.load !0` via `IrKernel::nc_load_pcs` (`.amda.ir` v7 with backward-compatible v1..v6 reads).
- Post-lowering contiguous scalar Load/Store coalescer (`coalesce_adjacent_vec_spans`) merging `2×`/`4×` adjacent accesses into `LlvmCustomOp::VecLoad`/`VecStore` without modifying `IrKernel::insts`.
- Fast bit-exact `bf16` `abs` (`and i16, 32767`), `@__amda_f32_to_bf16_rn`, and `@__amda_f32x2_to_bf16x2_rn` (single `llvm.amdgcn.perm(..., 0x07060302)` pack).

### Phase 2: DPP / `ds_swizzle` Warp Primitives & Broad `WARP_PACK64`
- **Files**: [`ir.rs`](../crates/amda-compiler/src/ir.rs), [`context.rs`](../crates/amda-runtime/src/context.rs), [`graph.rs`](../crates/amda-runtime/src/graph.rs)
- Rewrite associative 5-stage `shfl.down` reductions (`d=16,8,4,2,1`) to bit-exact DPP + `ds_swizzle` (`0` `ds_bpermute`, `0` `mbcnt`).
- Add `update.dpp` `row_shl`/`row_shr` (`eff_w <= 16`, `d ∈ {1,2,4,8}`) and `wave_shl:1`/`wave_shr:1` (`eff_w == 32`, `d == 1`); constant-fold immediate `shfl` predicate output.
- Hoist Wave32-on-Wave64 state (`hw_lane`, `ptx_lane`, `subwarp_shift`); cache `ballot.i64(true)` per BB; lower `elect.sync` via `cttz`; wave-reduce `bar.red` with `ballot + ctpop`.
- Expand `WARP_PACK64` eligibility to mixed-LDS/global kernels and dynamic `.extern .shared <= 16 KiB`.

### Phase 3: Runtime `blockDim`-Specialized Tier-1 Promotion, `2×` Elementwise Coarsening, & Dominance SSA
- **Files**: [`ir.rs`](../crates/amda-compiler/src/ir.rs), [`cache.rs`](../crates/amda-compiler/src/cache.rs), [`llvm_toolchain.rs`](../crates/amda-compiler/src/llvm_toolchain.rs), [`context.rs`](../crates/amda-runtime/src/context.rs)
- Specialize promoted Tier-1 kernels to observed `(bx, by, bz)` (`"amdgpu-flat-work-group-size"="N,N"`, constant `Ntid`, `s_lshr_b32` for power-of-2 `NctaId`, `"amdgpu-no-workitem-id-y/z"` for 1D).
- Add `__amda_tc2` `2×` thread-coarsening companion for pure 1D `block=128` elementwise PTX so `<4, bf16>` widens to `128-bit` `global_load_dwordx4` / `store`.
- Dominance-accurate `declare_reg_slots` + `"amdgpu-no-dispatch-ptr"` + `llvm_toolchain.rs` vectorizer/occupancy evaluation.

### Phase 4: First-Class `IrOp::LdMatrix` + Loop-Carried CDNA `MFMA` / RDNA `WMMA` Tensor-Core Engine
- **Files**: [`legalize_sm80.rs`](../crates/amda-compiler/src/ptx/legalize_sm80.rs), [`ir.rs`](../crates/amda-compiler/src/ir.rs)
- Keep `ldmatrix.sync.aligned.m8n8.{x1,x2,x4}{.trans}.b16` as `IrOp::LdMatrix` when `keep_hw_mma_sync == true`.
- Direct LDS → MFMA operand loading (`ds_read_b64`, collapsing `20–24 ds_bpermute + 4 ds_read_b32` → `1 ds_bpermute + 1 ds_read_b64`).
- Span-tolerant `find_cdna_mma_cluster_end` + natural single-backedge loop-carried `<4 x float>` MFMA accumulators (scatter once on loop exit); `max_cluster_chains` `16 → 32`.
- CDNA4 (`gfx950`) double-rate `16x16x32` fusion and RDNA3/4 (`gfx11`/`gfx12`) WMMA K-chaining + operand caching.

### Phase 5: Stage-Hoisted `lds_spill` (`> 64 KiB` `.shared`)
- **Files**: [`lds_spill.rs`](../crates/amda-compiler/src/lds_spill.rs), [`ir.rs`](../crates/amda-compiler/src/ir.rs)
- Re-enable CDNA MMA clustering on `lds_spill` kernels.
- Keep constant offsets `< 65520` directly in `addrspace(3)` and hoist loop-invariant stage base checks out of tile loops so stages `< 64 KiB` run natively in LDS.
- Replace cross-CU L2 barrier invalidations inside the exclusive VRAM spill slot with CU-local visibility; honor `160 KiB` LDS on `gfx950`.

---

## 4. Physical Limits & Expected `1× MI300X` Targets

| Workload Class | Run #21 / Round-2 | M14 Target | Hard Physical Limit & Why |
| --- | ---: | ---: | --- |
| PyTorch PTX elementwise / `bf16` copy / reduce | `1.35×–1.43×` slower than ROCm | **`0.95×–1.05×` ROCm** | `~4.2–4.5 TB/s` HBM3 + `< 6 µs` AQL launch |
| M13 Eager LoRA (`lora128` / `lora256`) | `0.933×` / `0.877×` | **`~1.00×–1.03×`** / **`~0.94×–0.97×`** | Remaining `3–6%` on `lora256` is `cdna3_bf16_db` vs `hipBLASLt` |
| M13 `compile_sft` / `liger_sft` | `0.993×` / `1.091×` | **`~1.04×–1.08×`** / **`~1.13×–1.18×` WIN** | Direct Triton/Inductor PTX gains |
| `vLLM`/`SGLang` decode PTX | `~0.75×–0.95×` | **`1.00×–1.15×` WIN** | HBM3 BW + 0-`bpermute` DPP reduces + `WARP_PACK64` |
| `triton_fa2` (`num_stages=1`/`2`, `<= 64 KiB`) | `5.94` / `6.58 ms` (`0.16×`) | **`~1.2–1.8 ms` (`0.55×–0.80×`)** | `~75–85%` ceiling: CUDA `m16n8k16` lane remapping on register-fed `P@V` |
| `triton_fa2` (`num_stages=3`, `90 KiB`) | `~10.4 ms` (`0.09×`) | **`~1.8–2.8 ms` (`0.35×–0.55×`)** | Hard `64 KiB` physical LDS/CU wall on `gfx942` (`160 KiB` on `gfx950`) |

---

## 5. Verification Strategy

- **Local offline gates per phase ($0 cloud spend)**:
  - `RUSTFLAGS="-D warnings" cargo test --workspace`
  - `RUSTFLAGS="-D warnings" cargo check --workspace --target x86_64-unknown-linux-gnu`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `stat -f%z crates/amda-compiler/assets/core_builtin.amda-aot == 11704589` (`+0 B`)
  - Disassembly / IR regression tests pinning exact invariants per phase + `zero-day-canary.yml` (`583/583` PTX across 5 ISA shards).
- **Live `1× MI300X` silicon gates (2 targeted runs total, ~$0.65)**:
  - **Run A (after Phases 1–3)**: `run_m13_x1_verify.sh` (`lora128`, `lora256`, `compile_sft`, `liger_sft`, `qlora`, `grad_cos_sim >= 0.9998`, `BAD_MAPS=0`, `DMESG_DELTA=0`) + PyTorch/`vLLM` PTX decode micro-suite.
  - **Run B (after Phases 4–5)**: `triton_fa2` (`num_stages=1/2/3`) + Triton FP8/BF16 GEMM + full M13 regression check.

---

## 6. Shipped Results (PRs `#269`–`#275`, Run B `653f700`)

All five M14 phases merged cleanly on `main` (`653f700`, **`+0 B` `core_builtin.amda-aot` at `11,704,589 B`**, `16.19 MiB` tarball):

| Phase | PR | Merge | Local Tests / Gate |
| --- | --- | --- | --- |
| Phase 1 (memory provenance, `.nc`, coalescer, fast `bf16`) | [`#269`](https://github.com/cleett/amda/pull/269) | `4166ac0` | `2/2 GREEN` CI, `+0 B` AOT |
| Phase 2 (DPP/`ds_swizzle`, `bar.red`, broad `WARP_PACK64`) | [`#270`](https://github.com/cleett/amda/pull/270) | `3f9cb50` | `2/2 GREEN` CI, `+0 B` AOT |
| Phase 3 (`blockDim` spec, `__amda_tc2`/`tc4`, dominance SSA) | [`#271`](https://github.com/cleett/amda/pull/271)–[`#273`](https://github.com/cleett/amda/pull/273) | `9b1bb7c` | `2/2 GREEN` CI, cached LLVM discovery, coalesced `tc4` default-ON (`g >= 8192`) |
| Phase 4 (`IrOp::LdMatrix`, direct LDS→MFMA/WMMA, loop-carried clustering) | [`#274`](https://github.com/cleett/amda/pull/274) | `bc06464` | `219/219` compiler, `27/27` `isa_verify`, `36/36` hal, `92/92` runtime |
| Phase 5 (re-enabled MMA clustering & staged `lds_spill` fast paths) | [`#275`](https://github.com/cleett/amda/pull/275) | `653f700` | `220/220` compiler, `28/28` `isa_verify` (`0` spills), `36/36` hal, `92/92` runtime |

Full-clock `1× MI300X` Run B ([`gfx942-20261229-653f700.md`](hardware_reports/gfx942-20261229-653f700.md), droplet `635041053`, `545s`, `$0.3013`, `ROCM_SANITY_GEMM_TFLOPS=603.78`, `M14_BAD_LDD=0`, `BAD_MAPS=0`, `M14_DMESG_DELTA=0`, `AMDA_TRITON_RC=0`):

- **Fine-tuning (50-step BF16 vs ROCm 10.2)**: `liger_sft` **`1.1021×`** (`239.3k`), `compile_sft` **`0.9882×`** (`255.7k`), `lora128` **`0.9654×`** (`146.3k`, `220.223 ms`), `lora256` **`0.9044×`** (`266.6k`, `117.592 ms`), `qlora` **`0.2789×` VRAM** (`522.4 / 1,872.7 MB`), `|Δloss|` **`0.000022–0.000086`** (`10×–333×` tighter than Run #21, `grad_cos_sim=0.999987–0.999998`).
- **Batched PTX micro-bench (`batch=20`)**: `5/8` ops match/beat ROCm 10.2 (`bf16_add_2.10M` **`1.69×`**, `bf16_to_f32` **`1.11×`**, `bf16_rms_norm` **`1.04×`**, `f32_sum` **`1.01×`**, `f32_mean` **`0.99×`**, `bf16_add_5.77M` **`5.46 TB/s`** `0.90×`, `f32_to_bf16` `0.87×`, `bf16_softmax` `0.60×`).
- **Unmodified Triton 3.9 (`cos_sim=1.0`, `0` NaN/Inf)**: FA2 `128x64` `s=1/2/3` (`96 KiB` `__amda_ldsspill` verified live in `AMDA_PROFILE=1`: `41` launches, `max_abs=0.000244`) `13.14 / 7.21 / 5.99 TF/s` FP16; GEMM `4096³` `s=2/3/4` **`86.38 / 79.76 / 48.93 TF/s`** FP16 (`96 KiB` `__amda_ldsspill` succeeds where Stock ROCm throws `OutOfResources`).

---

## 7. Battle-Hardened Ranking Follow-Ups (PRs `#277`–`#281`, Run C `7490e11` + Mini Run D `6b0675d`)

All four Battle-Hardened Ranking items plus one live-symbol follow-up merged cleanly on `main` (`6b0675d`, **`+0 B` `core_builtin.amda-aot` at `11,704,589 B`**, **zero Python/framework hooks**, `16.28 MiB` tarball), backing CalVer release **`261229.278`**:

| Rank | PR | Merge | Scope |
| --- | --- | --- | --- |
| Rank 1 | [`#277`](https://github.com/cleett/amda/pull/277) | `8f9424a` | Scoped `Context::record_event` release fence (`FenceScope::None` unless `userptr_count > 0` or env override) + `OnceLock<Duration>` KFD spin cache |
| Rank 2 | [`#278`](https://github.com/cleett/amda/pull/278) | `c229903` | Deferred `cp.async` FIFO store batching (`MAX_DEFERRED_CP_ASYNC_REGS = 32`) + intra-BB CDNA MFMA `.s` scheduler (`amda_sched.rs`, cache salt `v19`) |
| Rank 3 | [`#279`](https://github.com/cleett/amda/pull/279) | `6c9222d` | `__amda_tc4` SSA cap `240 → 512`, `cdna3_bf16_db v6` NN addr fold/interleave, `fa2_fwd_train_d256_bf16 v11` unified `16 KiB` `@lds_kv` (`0` spills, cache salt `v20`) |
| Rank 4 | [`#280`](https://github.com/cleett/amda/pull/280) | `7490e11` | Standalone lazily-compiled Wave64 softmax module (`0 B` LDS, 128-bit single-pass fast path) + zero-Python-hook dynamic intercept |
| Rank 4 fix | [`#281`](https://github.com/cleett/amda/pull/281) | `6b0675d` | Live PyTorch 2.17 Itanium template-param back-ref parsing (`PT0_PKT_`, `PT2_PKT0_`/`PT1_PKT_`) + companion suffix stripping |

Full-clock `1× MI300X` verification ([`gfx942-20261229-6b0675d.md`](hardware_reports/gfx942-20261229-6b0675d.md), Run C droplet `635067928` `573s` `$0.3167` `553.16 TF/s` + Mini Run D droplet `635073137` `350s` `$0.1935` `572.49 TF/s`; both `M14_BAD_LDD=0`, `BAD_MAPS=0`, `SDPA_DYNAMO_GRAPH_BREAKS=0`, `M14_DMESG_DELTA=0`, `AMDA_TRITON_RC=0`):

- **`bf16_softmax_2048x2048` (Mini Run D)**: **`7.49 µs` (`2,239.4 GB/s`)** vs Stock ROCm 10.2 **`16.07 µs` (`1,044.2 GB/s`)** = **`2.15×` WIN** (`2.91×` faster than Run C `21.81 µs`; `12/12` `F.softmax` calls hit live with `0 B` LDS, `bf16 <= 1.94e-3`, `f16 <= 2.42e-4`, `f32 <= 4.17e-7`; `F.log_softmax` excluded).
- **Triton `4096³` `tl.dot` GEMM (Run C)**: FP16 `s=2/3/4` **`90.17 / 90.19 / 56.38 TF/s`** (**`+4.4% / +13.1% / +15.2%`** vs Run B), BF16 `s=2/3/4` **`90.42 / 89.84 / 56.61 TF/s`** (**`+4.8% / +12.7% / +15.7%`** vs Run B; ROCm hits `OutOfResources` at `98,304 B`, `cos_sim=1.0`).
- **Kernel & Fine-Tuning Deltas (Run C)**: `amda_fa2_fwd_train_d256_bf16` **`134.21 → 117.23 µs`** (**`-12.6%`**, `32 KiB → 16 KiB` LDS), `silu_backward`/`silu_forward` unlocked `__amda_tc4` (`-10.7%`/`-10.3%` bwd, `-7.4%`/`-8.2%` fwd vs same-run base), `amda_db_gemm_128x112_bf16_nn` `113.71 → 112.99 µs` (`lora128`) & `115.63 → 115.02 µs` (`lora256`), `liger_sft` **`1.0864×`**, `compile_sft` **`0.9906×`**, `lora128` **`0.9645×`**, `lora256` **`0.9053×`** (`116.58 ms`, `-1.01 ms` vs Run B), `qlora` **`0.2789×` VRAM**.
