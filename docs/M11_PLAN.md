# M11 plan: single-flight cache, per-SKU tile autotuning, and Linux LTS KFD ABI matrix

Scope: Multi-process cold-start scaling (`8×` `torchrun` / `vLLM TP=8`), cross-SKU matrix-core autotuning (`gfx942`, `gfx950`, `gfx1201`, `gfx11xx`, `gfx1030`) with IR-first kernel fingerprinting, and multi-LTS Linux `/dev/kfd` UAPI verification (`5.15` through `6.12`)  
Invariants preserved: `std`-only Rust (Edition 2021, zero external crates), zero `/opt/rocm` userspace dependencies, zero background daemon processes, `< 20 MiB` standalone core runtime tarball (`core_builtin.amda-aot` `< 10 MiB`), and linear `main` history

## 1. Problem statement and explicit non-goals

Running unmodified `llama.cpp`, `PyTorch 2.16`, `Triton 3.9`, and `vLLM 0.35` across `1×`/`8×` Instinct nodes and community CDNA4/RDNA hardware exposed three structural friction points in the current codebase:

1. **Multi-process disk-cache races and `8×` duplicate cold compilation**:
   - `ArtifactCache::put` ([`crates/amda-compiler/src/cache.rs`](../crates/amda-compiler/src/cache.rs)) writes `<hex-key>.hsaco` directly in place with `fs::write(&path, hsaco)` (`O_CREAT | O_WRONLY | O_TRUNC`).
   - `compile_nvrtc_program` ([`crates/amda-nvrtc/src/lib.rs`](../crates/amda-nvrtc/src/lib.rs)) similarly writes `<key>.ptx`, `<key>.bin`, and `<key>.<isa>.hsaco` directly via `fs::write`.
   - When `torchrun` or `vLLM TP=8` spawns 8 worker processes against a shared `AMDA_CACHE_DIR` / `~/.cache/amda`, all 8 ranks concurrently invoke Tier-1 `opt` + `llc` + `ld.lld` (or `clang++`) for the same uncached PTX/NVRTC modules. Worse, a fast rank calling `fs::read(&path)` in `ArtifactCache::get` can observe a truncated half-written `.hsaco` while a sibling rank is mid-write.
2. **Static per-ISA tile heuristics and C++ mangled-symbol maintenance**:
   - [`cdna3_asm_gemm.rs`](../crates/amda-compiler/src/cdna3_asm_gemm.rs), [`cdna4_asm_gemm.rs`](../crates/amda-compiler/src/cdna4_asm_gemm.rs), and [`tile.rs`](../crates/amda-compiler/src/tile.rs) dispatch among 6 fixed tile shapes (`256×256`, `256×224`, `256×128`, `128×128`, `128×64`, `64×64`) using static dimension thresholds. While `gfx942` reaches `1.01×` Stock ROCm 10.2 on `4096³` BF16, MI355X (`gfx950`, `160 KiB` LDS/CU) sits at `0.82×` ROCm 10.2 on `4096³` FP16/BF16 (`1,435.9` vs. `1,750.6 TF/s`, [#46](https://github.com/cleett/amda/pull/46)), and Radeon AI PRO R9700 (`gfx1201`) sits at `0.61×` ROCm 10.1 on `4096³` FP16 (`92.3 TF/s`, [`gfx1201-20261221-9780160.md`](hardware_reports/gfx1201-20261221-9780160.md)).
   - Upstream framework revisions (`llama.cpp` `b13146` → `b13603`, ATen point updates) routinely change Itanium C++ template signatures, trailing stride counts, and compile-time-disabled struct parameters (e.g., `ssm_conv_state_f32<128, 4>`, 23-arg `JPKfE` `k_bin_bcast`, and 10-arg `flash_attn_ext_f16` carrying an unused 56-byte `param_38` `fattn_bias_indexed` argument). Wherever mangled symbol prefixes act as a hard gate ahead of IR inspection, harmless upstream refactors force manual symbol-decoder patches.
3. **Direct `/dev/kfd` ioctl ABI coupling across Linux kernel versions**:
   - Talking straight to `/dev/kfd` in [`crates/amda-hal/src/kfd.rs`](../crates/amda-hal/src/kfd.rs) eliminates `libhsakmt` and `ROCr`, but binds AMDA directly to `include/uapi/linux/kfd_ioctl.h`.
   - `KfdBackend::open_system` already calls `AMDKFD_IOC_GET_VERSION`, yet currently discards `(major_version, minor_version)` without recording the kernel's minor ABI level.
   - Struct-size drift across kernel versions changes the `_IOWR('K', nr, T)` command word itself: before `sdma_engine_id` and `metadata_ring_size` (`pad`) extended `struct kfd_ioctl_create_queue_args` from `88` bytes to `96` bytes (`KFD_IOCTL_MINOR_VERSION` 11), `kfd_ioctl` in `kfd_chardev.c` rejected larger `usize > asize` commands with `-EINVAL`, whereas sending an `88`-byte struct to a `96`-byte kernel left trailing fields uncopied (documented on `KfdIoctlCreateQueueArgs::metadata_ring_size` in [`kfd.rs`](../crates/amda-hal/src/kfd.rs)).

### What M11 explicitly skips

- **No background compilation daemon**: Resident compile servers add Unix/TCP socket lifecycle bugs, stale PID cleanup, rootless container / Slurm UID mismatches, and crash-recovery races. Per-key advisory `flock(2)` locks plus atomic `rename(2)` achieve single-flight cross-process deduplication and automatic kernel lock release on `SIGKILL` with zero daemon processes.
- **No MLIR, Polygeist, or external Rust/C++ crate dependencies**: Pulling MLIR or external crates breaks AMDA's zero-dependency `std`-only build and `< 20 MiB` package footprint. Parameterizing AMDA's existing Rust `.s` (`SIA3` / `CDNA4`) and LLVM-IR (`tile.rs`, `attention.rs`) generators and searching valid configurations with 100 MHz AQL hardware timestamps keeps autotuning self-contained.
- **No out-of-tree `amdgpu-dkms`-only ioctls on default paths**: Default `/dev/kfd` execution targets mainline Linux UAPI (`5.15` through `6.12+`), gating newer ioctl capabilities on `(major_version, minor_version)`.

---

## 2. Track 1: Cross-process single-flight cache and workload AOT packs

Target files:
- [`crates/amda-compiler/src/cache.rs`](../crates/amda-compiler/src/cache.rs) (`ArtifactCache`, atomic disk publish, per-key `flock` single-flight coordinator, ELF header sanity check)
- [`crates/amda-compiler/src/lib.rs`](../crates/amda-compiler/src/lib.rs) (route Tier 0 and Tier 1 cache-miss compilation through `get_or_compile_single_flight`)
- [`crates/amda-nvrtc/src/lib.rs`](../crates/amda-nvrtc/src/lib.rs) (replace direct `fs::write` of `<key>.ptx`, `<key>.bin`, and `<key>.<isa>.hsaco` with the same lock + temp-file + `rename` protocol)
- [`crates/amda-compiler/src/aot.rs`](../crates/amda-compiler/src/aot.rs) & [`crates/amda-cli/src/main.rs`](../crates/amda-cli/src/main.rs) (external workload `.amda-aot` harvesting and `amda doctor` / `amda info` reporting)

### 2.1 Lock-free atomic reads and per-key `flock` single-flight writes

```text
Rank 0..7 miss mem cache ──► open("<dir>/<key>.hsaco") ──► hit & valid \x7fELF? ──► return bytes (0 locks)
                                     │ ENOENT
                                     ▼
                       open("<dir>/locks/<key>.lock", O_CREAT|O_RDWR)
                       flock(lock_fd, LOCK_EX)
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼ (first holder: Rank 0)                ▼ (waiters: Ranks 1..7)
      re-check "<dir>/<key>.hsaco" (ENOENT)    re-check "<dir>/<key>.hsaco" (EXISTS!)
      compile HSACO (Tier 0 / Tier 1 / NVRTC)  read complete ELF64 & record waited_hit
      write "<dir>/.tmp.<key>.<pid>.<tid>"     close(lock_fd) -> 0 subprocess spawns
      fdatasync() + rename() -> "<key>.hsaco"
      close(lock_fd) (wakes next waiter)
```

1. **Lock-free fast path (`ArtifactCache::get` / `probe_cached`)**:
   - Probe the in-process `RwLock<HashMap<[u8; 32], Vec<u8>>>`.
   - Read `<dir>/<hex-key>.hsaco` without taking an `flock`. Because writers never open `<hex-key>.hsaco` with `O_TRUNC` and publish solely via atomic `rename(2)` on the same mount, `fs::read` either returns `NotFound` or reads a complete file inode.
   - Validate minimum ELF64 header integrity (`bytes.len() >= 64 && &bytes[..4] == b"\x7fELF"`) on HSACO cache reads. If a pre-existing file on disk is corrupt (e.g., left over from an older AMDA binary or disk-full event), ignore and overwrite it via the miss path rather than failing `parse_hsaco`.
2. **Single-flight miss path (`get_or_try_init`)**:
   - Declare `extern "C" { fn flock(fd: c_int, operation: c_int) -> c_int; }` on `#[cfg(unix)]` (`LOCK_EX = 2`, `LOCK_NB = 4`, `LOCK_UN = 8`), matching the `std`-only POSIX FFI convention used in `amda-hal` and `amda-nccl`.
   - Open `<dir>/locks/<hex-key>.lock` (`O_CREAT | O_RDWR`, never unlinked while active so concurrent processes always lock the same inode).
   - Acquire `flock(fd, LOCK_EX)` (retrying on `EINTR`). If the underlying filesystem returns `EOPNOTSUPP` or `ENOLCK` (for example, an NFS mount without lockd), fall back to unlocked compilation + atomic `rename` so execution still succeeds, and log a one-time notice under `AMDA_TRACE_CACHE=1`.
   - **Double-checked disk read**: Immediately re-probe `<dir>/<hex-key>.hsaco` while holding `LOCK_EX`. When 8 `TP=8` ranks miss simultaneously, Rank 0 compiles once while Ranks 1–7 wake from `LOCK_EX`, read Rank 0's published `.hsaco` in microseconds, increment `CacheStats::waited_hits`, and spawn zero `llc`/`ld.lld`/`clang++` processes.
3. **Crash-safe atomic publish**:
   - Write output bytes to `<dir>/.tmp.<hex-key>.<pid>.<tid>` (using a monotonic atomic counter alongside `std::process::id()` so multi-threaded streams inside one rank never collide).
   - Call `File::sync_data()` unless `AMDA_CACHE_FSYNC=0`, close the temporary file, and atomically `fs::rename(&tmp_path, &final_path)`.
   - If the compiling process crashes or receives `SIGKILL` before `rename`, the OS closes `lock_fd` and drops `LOCK_EX` automatically; the next waiting rank observes `NotFound` on the double-check and takes over compilation cleanly. Stale `.tmp.*` files older than 1 hour are swept opportunistically when opening the cache directory.
4. **NVRTC multi-artifact publication (`amda-nvrtc`)**:
   - Apply the same `<dir>/locks/<key>.lock` guard in `compile_nvrtc_program`. Publish companion files (`<key>.ptx` + `<key>.bin`, or `<key>.<isa>.hsaco`) via `.tmp.<key>.*` + `fs::rename`, writing the primary lookup marker last so readers never see `.ptx` without `.bin`.

### 2.2 Pre-warmed external `.amda-aot` workload packs

[`aot.rs`](../crates/amda-compiler/src/aot.rs) (`discover_external_bundle_paths` and `lookup_aot_artifact`) already searches `AMDA_AOT_BUNDLE` and `<prefix>/share/amda/aot/*.amda-aot` ahead of the embedded `core_builtin.amda-aot` asset. Track 1 turns this mechanism into a reproducible zero-JIT deployment workflow without bloating `amda-core`:

1. **Embedded core vs. external workload packs**:
   - Keep `core_builtin.amda-aot` restricted to universal math (`tile`, `cdna3_asm_gemm`, `cdna4_asm_gemm`, `attention`), xGMI collectives (`nccl_xgmi`), and core GGML primitives (`mmq`, `q4_gemv`, `hybrid_ops`) so `amda-core-linux-x86_64.tar.gz` stays `< 20 MiB`.
   - Package framework-specific PTX/Triton/NVRTC compilations into optional external packs installed under `/opt/amda/share/amda/aot/` (or `/usr/share/amda/aot/` in `.deb` add-on packages):
     - `amda-aot-llamacpp-<ver>-<isa>.amda-aot`: remaining non-intercepted `ggml-cuda` helper kernels for common `llama.cpp` releases.
     - `amda-aot-vllm-<ver>-<isa>.amda-aot`: ATen + Triton V1 (`TRITON_ATTN`, RMSNorm, rotary, fused MoE) HSACOs harvested from warm `vLLM` runs.
2. **Cache harvesting CLI (`amda bundle --from-cache`)**:
   - Extend `amda bundle` validation and documentation so operators can run a workload once with `AMDA_CACHE_DIR=/tmp/warm_cache`, verify every `.hsaco` ELF target and `.note` descriptor, and emit a deterministic LZ4 `.amda-aot` pack (`amda bundle --from-cache /tmp/warm_cache --targets gfx942 -o amda-aot-vllm-gfx942.amda-aot`) usable on autoscaled nodes with `AMDA_DISABLE_EXTERNAL_LLVM=1`.

### 2.3 Track 1 acceptance checks

- Multi-process torture test spawning `16` concurrent worker processes compiling the same Tier-0/Tier-1 PTX and NVRTC modules into one `AMDA_CACHE_DIR`: assert exactly `1` real compile (`compiles == 1`), `15` `waited_hits`, and `0` corrupt ELF reads across concurrent lock-free reader threads.
- Simulated crash test where the lock holder aborts after creating `.tmp.*` before `rename`: verify waiting processes recover and publish a valid `.hsaco` without deadlocking.
- Zero regressions under `AMDA_DISABLE_EXTERNAL_LLVM=1` when replaying a harvested external `.amda-aot` bundle via `AMDA_AOT_BUNDLE`.

---

## 3. Track 2: Per-SKU tile autotuner and IR-first structural fingerprinting

Target files:
- `crates/amda-compiler/src/tile_tuner.rs` (new `TileConfig` parameter space, static hardware feasibility filter, and tuning record codec)
- [`crates/amda-compiler/src/cdna3_asm_gemm.rs`](../crates/amda-compiler/src/cdna3_asm_gemm.rs), [`crates/amda-compiler/src/cdna4_asm_gemm.rs`](../crates/amda-compiler/src/cdna4_asm_gemm.rs), [`crates/amda-compiler/src/tile.rs`](../crates/amda-compiler/src/tile.rs), [`crates/amda-compiler/src/tile_m8.rs`](../crates/amda-compiler/src/tile_m8.rs), [`crates/amda-compiler/src/attention.rs`](../crates/amda-compiler/src/attention.rs)
- [`crates/amda-cublas/src/lib.rs`](../crates/amda-cublas/src/lib.rs) (shape-bucket selector backed by embedded per-SKU tables + persisted user tuning overrides)
- [`crates/amda-cli/src/main.rs`](../crates/amda-cli/src/main.rs) (`amda tune` CLI benchmark and table exporter)
- [`crates/amda-compiler/src/ggml_fingerprint.rs`](../crates/amda-compiler/src/ggml_fingerprint.rs) & [`crates/amda-runtime/src/graph.rs`](../crates/amda-runtime/src/graph.rs) (IR-first `IrSignature` and dead-parameter-aware `ArgBindingMap`)

### 3.1 Parameterized `TileConfig` space and 100 MHz AQL autotuner

1. **Declarative `TileConfig` axes**:
   - Generalize the existing 6-shape `.s` and LLVM-IR tile emitters over:
     - Macro-tile `(bm, bn, bk)`: `bm ∈ {32, 64, 128, 256}`, `bn ∈ {32, 64, 128, 224, 256}`, `bk ∈ {16, 32, 64}`.
     - Wave layout `(waves_m, waves_n)` (`4` or `8` waves per workgroup; Wave64 `MFMA` on `gfx908`/`90a`/`942`/`950`, Wave32 `WMMA` on `gfx11xx`/`gfx120x`).
     - Software pipeline depth `lds_stages ∈ {1, 2, 3}` and bank-conflict padding `lds_pad_elems ∈ {0, 4, 8}` (allowing `gfx950` to exploit its `163,840`-byte `lds_bytes_per_cu` in [`device.rs`](../crates/amda-hal/src/device.rs) for deeper `BK=64` / 3-stage prefetching alongside [#25](https://github.com/cleett/amda/issues/25), while enforcing `<= 65,536` bytes on `gfx942`, `gfx1201`, `gfx11xx`, and `gfx1030`).
     - Grid scheduling policy: `DataParallel`, `SplitK(1..=16)`, `StreamK`, and `XcdRemap(num_xcc)` tuned to live `HardwareFeatures.compute_units` (`304` CUs on MI300X/MI325X, `256`/`288` CUs on MI355X, `64` CUs on R9700 `gfx1201`, `40` CUs on Strix Halo `gfx1151`).
2. **Compile-time resource pruning**:
   - Reject invalid candidates before GPU launch:
     - `required_lds_bytes(cfg) <= features.lds_bytes_per_cu`.
     - Parsed HSACO `.rodata` `AmdhsaKernelDescriptor` must report `private_segment_fixed_size == 0` (zero VGPR/AGPR scratch spilling).
     - Workgroup thread count `waves_m * waves_n * wave_size <= 1024`.
3. **Hardware-timed search (`amda tune` and opt-in `AMDA_AUTOTUNE=1`)**:
   - Benchmark surviving candidates on live silicon using `DeviceBackend::signal_timestamps_ns` (`100 MHz` CP `start_ts`/`end_ts` in `HsaSignalStruct`):
     - Verify numerical accuracy once per candidate against a reference GEMM/FA2 output (`max_rel_err` gate).
     - Run `3` warmup dispatches followed by `9` timed dispatches, selecting the minimum-median-ns `TileConfig`.
   - Persist winners to `<cache_dir>/tune/<isa>_<cu>cu_v1.tsv` keyed by `(op, dtype_a, dtype_b, dtype_c, trans_a, trans_b, m_bucket, n, k)` using Track 1's atomic rename writer.
   - Commit pre-tuned default tables for verified SKUs (`gfx942`, `gfx950`, `gfx1201`, `gfx1151`, `gfx1102`, `gfx1030`) into `amda-cublas` so default production runs incur zero tuning overhead unless `amda tune` or `AMDA_AUTOTUNE=1` is requested.

### 3.2 IR-first canonical dataflow fingerprinting

To stop chasing harmless upstream C++ template and parameter-list edits across `llama.cpp` and PyTorch/ATen releases, `ggml_fingerprint.rs` and `ExecutionGraph` shift from symbol-gated matching to **IR-first structural matching** (using mangled names only as an `O(1)` candidate filter hint, never as a hard requirement):

```text
PTX .entry ──► lower to SSA IrKernel ──► live-param & dead-arg pass ──► canonical IrSignature
                                                  │                              │
                                      marks 0-use params as          matches op family + extracts
                                      ParamRole::DeadIgnored         provenance-verified ArgBindingMap
                                      (e.g. 56B param_38 bias)                   │
                                                                    ┌────────────┴────────────┐
                                                                    ▼ (ABI + bounds verified) ▼ (ambiguous / live unsupported arg)
                                                            Native Wave64/32 kernel    Standard Tier 0/1 PTX JIT
```

1. **Automatic dead-parameter classification**:
   - Scan `IrKernel` for every `.param` declaration's transitive SSA uses. Parameters with zero `IrOp::LoadParam` instructions—or whose loaded values are dead after constant/DCE folding—are tagged `ParamRole::DeadIgnored` regardless of byte size (`4 B` scalar or `56 B` struct).
   - This generalizes the `b13603` 10-arg `flash_attn_ext_f16` `param_38` fix to all intercepted kernel families: adding a compile-time-disabled trailing struct in upstream CUDA source no longer invalidates native kernel dispatch.
2. **Canonical `IrSignature` and provenance-derived `ArgBindingMap`**:
   - Compute a compact structural fingerprint from the lowered `IrKernel`:
     - Address-space load/store width multiset (`Global` `u32`/`u64`/`u128`, `Shared` `b32`/`b64`/`b128`),
     - Loop induction stride structure and arithmetic op mix (`Rsqrt`, `Exp2`, `Sin`/`Cos`, `Dp4a`, `Mma`, `Fma`),
     - Intra-warp / workgroup reduction topology (`ShflDown` butterfly stages, shared-memory reduction tree).
   - Bind logical argument roles (`src0_ptr`, `src1_ptr`, `dst_ptr`, `ids_ptr`, `ne*`, `nb*`, `eps`, `scale`, `sinks_ptr`, `kv_rows_ptr`) directly from the SSA provenance of global memory base pointers and loop/branch guards, cross-checking byte sizes and `ValueKind` against `KernelArgMetadata`.
3. **Strict fallback invariant**:
   - If a kernel reads a live pointer/scalar role that the native replacement does not implement (for example, a live non-null `kv_rows` sparse QSA gather index buffer when only contiguous KV FA2 is registered, or a live `bias_ptr`), the matcher refuses substitution before dispatch and falls back cleanly to Tier 0/1 PTX execution, logging the exact reason when `AMDA_TRACE_FINGERPRINT=1`.

### 3.3 Track 2 acceptance checks

- Unit tests in `amda-compiler` and `amda-runtime` verifying that synthetic renamings (`_Z12custom_alias...`), reordered template parameters, and injected dead 56-byte struct parameters still resolve the exact same `ArgBindingMap` for `rms_norm`, `mmvq`, `mmq`, `rope`, `topk_moe`, `ssm_conv`, `k_bin_bcast`, and `flash_attn_ext`, while live unsupported parameters cleanly trigger fallback.
- `amda tune --mock` exercises candidate pruning, zero-spill verification, and `.tsv` table persistence in CI; live hardware tuning targets `>= 0.95×` ROCm 10.2 on MI355X (`gfx950`) `4096³` FP16/BF16 (with [#25](https://github.com/cleett/amda/issues/25)) and `>= 0.85×` ROCm on R9700 (`gfx1201`) `4096³` FP16.

---

## 4. Track 3: Multi-LTS-kernel `/dev/kfd` UAPI and hardware verification matrix

Target files:
- [`crates/amda-hal/src/kfd.rs`](../crates/amda-hal/src/kfd.rs) (`KfdAbiVersion`, `AMDKFD_IOC_GET_VERSION` validation, version-aware ioctl sizing & capability gating)
- `crates/amda-hal/tests/kfd_uapi_abi.rs` & `crates/amda-hal/tests/uapi/` (pinned upstream Linux `kfd_ioctl.h` snapshots + automated C/Rust layout and `_IOWR` verifier)
- [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) (every-PR multi-LTS UAPI verification step)
- [`crates/amda-cli/src/main.rs`](../crates/amda-cli/src/main.rs) (`amda doctor` Linux kernel release + KFD ABI `(major, minor)` + capability report)
- [`scripts/hardware_report.sh`](../scripts/hardware_report.sh) & [`docs/HARDWARE_TESTING.md`](HARDWARE_TESTING.md)

### 4.1 Tier 1: Every-PR multi-LTS `kfd_ioctl.h` layout CI (zero GPU cost)

To catch struct padding, field offset, and `_IOC_SIZE` mismatches on every pull request without needing dedicated GPU runners:

1. **Vendored mainline UAPI snapshots (`crates/amda-hal/tests/uapi/`)**:
   - Check in minimal, SPDX-marked (`GPL-2.0 WITH Linux-syscall-note`) upstream `include/uapi/linux/kfd_ioctl.h` headers from five Linux LTS / enterprise kernel baselines:
     - **Linux 5.15 LTS** (`KFD_IOCTL_MAJOR_VERSION = 1, MINOR = 7`; Ubuntu 22.04 GA / RHEL 9 baseline; 88-byte `kfd_ioctl_create_queue_args`)
     - **Linux 6.1 LTS** (`MINOR = 11`; Debian 12 Bookworm; 96-byte `kfd_ioctl_create_queue_args` adding `sdma_engine_id` + `pad`)
     - **Linux 6.6 LTS** (`MINOR = 14`; enterprise LTS baseline; `AMDKFD_IOC_EXPORT_DMABUF` / `IMPORT_DMABUF` mainline)
     - **Linux 6.8** (`MINOR = 14+`; Ubuntu 22.04 HWE / Ubuntu 24.04 GA; `pad` renamed to `metadata_ring_size`)
     - **Linux 6.12 LTS** (`MINOR = 17+`; Debian 13 / current mainline LTS)
2. **C-compiler vs. Rust `#[repr(C)]` cross-check (`kfd_uapi_abi.rs`)**:
   - During `cargo test -p amda-hal` on Linux CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)), invoke host `cc` against each of the 5 vendored `kfd_ioctl.h` snapshots to emit `sizeof`, every field's `offsetof`, and the evaluated `AMDKFD_IOC_*` numeric constants.
   - Assert exact byte-for-byte equality against Rust's `size_of`, `offset_of!`, and `AMDKFD_IOC_*` constants (including explicit assertions for both the legacy `88`-byte `< 1.11` and modern `96`-byte `>= 1.11` `CREATE_QUEUE` encodings).

### 4.2 Tier 2: Runtime `AMDKFD_IOC_GET_VERSION` negotiation in `amda-hal`

1. **Record and enforce `KfdAbiVersion`**:
   - Persist `KfdAbiVersion { major: ver.major_version, minor: ver.minor_version }` on `KfdBackend` during `open_system()` ([`kfd.rs`](../crates/amda-hal/src/kfd.rs)).
   - Reject incompatible future major breaks (`major != 1`) up front with a clear `HalError::KfdError` diagnostic rather than issuing raw ioctls against an unknown major ABI.
2. **Minor-version capability gating**:
   - `minor < 11` (e.g., unpatched Linux 5.15 LTS): dispatch `AMDKFD_IOC_CREATE_QUEUE` using the 88-byte legacy `KfdIoctlCreateQueueArgsV1` command word so `kfd_chardev.c` (`if (usize > asize) return -EINVAL`) does not reject queue creation, and disable SDMA engine pinning (`sdma_engine_id`).
   - `minor >= 11` (Linux 6.1+): dispatch the full 96-byte `KfdIoctlCreateQueueArgs` (`sdma_engine_id` + `metadata_ring_size`).
   - Gate `AMDKFD_IOC_EXPORT_DMABUF` (`0x24`) / `AMDKFD_IOC_IMPORT_DMABUF` (`0x1D`) cross-process IPC and multi-XCC queue sizing fallbacks cleanly on the negotiated minor version + `ENOTTY`/`EINVAL` probe, surfacing actionable status lines in `amda doctor` (`Kernel: 6.8.0-..., KFD UAPI: v1.14, DMA-BUF IPC: supported, SDMA engine select: supported`).

### 4.3 Tier 3: Pre-release live `/dev/kfd` kernel smoke matrix

- Extend [`scripts/hardware_report.sh`](../scripts/hardware_report.sh) to record `uname -r`, negotiated `KFD UAPI v<major>.<minor>`, `/sys/module/amdgpu/version` (distinguishing mainline `amdgpu` from out-of-tree `amdgpu-dkms`), and a compact `/dev/kfd` ABI smoke check (AQL queue create/destroy, SDMA queue create/fallback, VRAM + GTT + `USERPTR` alloc, `WAIT_EVENTS` timeout/wake, and `EXPORT_DMABUF`/`IMPORT_DMABUF` roundtrip).
- Gate CalVer releases on clean `DMESG_DELTA=0` hardware reports across at least two distinct kernel baselines (an older enterprise LTS/GA kernel and a current `6.8`/`6.12` HWE/LTS kernel), plus community SKU reports tracked in [`docs/HARDWARE_TESTING.md`](HARDWARE_TESTING.md).

---

## 5. Rollout order

| Order | Track | Why this sequence |
| :---: | :--- | :--- |
| 1 | **Track 1** (Single-flight cache & AOT packs) | Smallest blast radius (`cache.rs`, `amda-nvrtc`), immediately eliminates `8×` multi-process race conditions, and provides the atomic disk-persistence helper reused by Track 2's tuning tables. |
| 2 | **Track 3** (Multi-LTS `/dev/kfd` UAPI CI & version gating) | Zero-GPU CI guardrails land in `.github/workflows/ci.yml` and `kfd.rs` right away, protecting both datacenter and community RDNA/APU testers across distros. |
| 3 | **Track 2** (IR-first fingerprinting & per-SKU tile autotuner) | Builds on Track 1's atomic cache and unblocks `gfx950` ([#25](https://github.com/cleett/amda/issues/25)), `gfx1201`, and `gfx1030` ([#44](https://github.com/cleett/amda/issues/44)) performance tuning while insulating `ExecutionGraph` from upstream framework symbol churn ([#47](https://github.com/cleett/amda/issues/47), [#143](https://github.com/cleett/amda/issues/143)). |
