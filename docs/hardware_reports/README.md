# Hardware Test Reports

This directory contains structured hardware test reports submitted by contributors for various AMD GPU models.

Each report captures:
- GPU ISA target, VRAM, SIMD/XCC count
- Backend (kfd or mock)
- Commit hash
- System info (OS, kernel, Rust toolchain, LLVM tools)
- `cargo test --workspace` status
- `amda bench` results (all benchmark sections)
- `amda info` output

## Contributing a Hardware Report

If you have access to an AMD GPU that isn't yet covered in this directory, please run:

```bash
./scripts/hardware_report.sh [--iters 50] [--target gfxXXXX]
```

The script will:
1. Auto-detect your GPU from `/dev/kfd` topology (Linux) or use `MockBackend` (macOS)
2. Run the full workspace test suite
3. Run the benchmark suite (`amda bench`)
4. Write a Markdown report to `docs/hardware_reports/<gpu>-<date>-<sha>.md`

Add the generated file to your PR:

```bash
git add docs/hardware_reports/gfx1100-20260101-abc1234.md
git commit -m "hardware: add gfx1100 test report on RX 7900 XTX"
```

## Naming Convention

Files follow the pattern: `<gfx_target>-<YYYYMMDD>-<short_sha>.md`

Examples:
- `gfx1100-20260310-a1b2c3d.md` — RDNA3 (RX 7900 series)
- `gfx942-20260310-a1b2c3d.md` — CDNA3 (MI300X/MI325X)
- `gfx1200-20260310-a1b2c3d.md` — RDNA4 (RX 9000 series)

## Priority GPUs

We're especially interested in reports from:
- **RDNA3 & RDNA3.5**: `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151` (RX 7000 series, Radeon 780M/890M, **128 GB Strix Halo** Radeon 8060S)
- **RDNA4**: `gfx1200`, `gfx1201` (RX 9060 XT, RX 9070 XT)
- **CDNA1–4**: `gfx908`, `gfx90a`, `gfx942`, `gfx950` (Instinct MI100, MI210/MI250X, MI300X/MI325X, MI350X)
- **Consumer & Unified-Memory Systems with `/dev/kfd`**: RX 7600, RX 7800 XT, RX 9060 XT, RX 9070 XT, Ryzen AI Max+ 395 (Strix Halo)

See [HARDWARE_TESTING.md](../HARDWARE_TESTING.md) for hardware recommendations.
