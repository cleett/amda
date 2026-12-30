//! Declarative parameterized Matrix-Core `TileConfig` search space, static hardware resource
//! pruning, zero-spill HSACO verification, and `# amda-tune-v1` persistent TSV table codec.
//!
//! Covers M11 Track 2A (`docs/M11_PLAN.md` §3.1):
//! * Parameterized macro-tile `(bm, bn, bk)`, wave layout `(waves_m, waves_n, wave_size)`,
//!   software pipeline depth `lds_stages ∈ {1, 2, 3}`, bank-conflict padding
//!   `lds_pad_elems ∈ {0, 4, 8}`, and grid scheduling policy (`DataParallel`, `SplitK`,
//!   `StreamK`, `PersistStreamK`, `XcdRemap`).
//! * Compile-time hardware feasibility filtering across CDNA (`gfx908`, `gfx90a`, `gfx942`,
//!   `gfx950` `160 KiB` LDS/CU) and RDNA (`gfx1201`, `gfx1151`, `gfx1100`, `gfx1030`).
//! * `.rodata` `AmdhsaKernelDescriptor` + MsgPack `.note` zero-spill (`private_segment_fixed_size == 0`)
//!   and LDS capacity (`group_segment_fixed_size <= lds_bytes_per_cu`) verification.
//! * Atomic `# amda-tune-v1` TSV serialization shared with `amda-cublas` and `amda tune`.

use crate::cache::write_bytes_atomic;
use crate::error::CompileError;
use crate::tile::{
    tile128_db_lt_kernel_name, tile128_lt_kernel_name, tile_bf16_supported, tile_lt_kernel_name,
    tile_matrix_core_supported, tile_wmma_supported, TileElemType, TileShape, TileSpec,
    TILE128_DB_GEMM_BF16, TILE128_DB_GEMM_F16, TILE128_GEMM_BF16, TILE128_GEMM_F16, TILE_GEMM_BF16,
    TILE_GEMM_F16,
};
use crate::tile_m8::{
    tile256_lt_kernel_name, tile_fp8_native_supported, tile_fp8_wmma_supported,
    tile_persist_sk_128x64_lt_kernel_name, tile_pingpong_supported,
    tile_skinny_128x64_lt_kernel_name, tile_skinny_64x64_lt_kernel_name,
    tile_streamk_lt_kernel_name, TILE256_GEMM_BF16, TILE256_GEMM_F16,
    TILE_PERSIST_SK_128X64_BF16, TILE_PERSIST_SK_128X64_F16, TILE_SKINNY_128X64_BF16,
    TILE_SKINNY_128X64_F16, TILE_SKINNY_64X64_BF16, TILE_SKINNY_64X64_F16,
    TILE_STREAMK_GEMM_BF16, TILE_STREAMK_GEMM_F16,
};
use amda_elf::{parse_hsaco, IsaTarget};
use core::fmt;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Schema magic header line for persistent per-SKU GEMM tuning tables.
pub const TUNE_TSV_HEADER: &str = "# amda-tune-v1";

/// Column header comment written immediately after [`TUNE_TSV_HEADER`].
pub const TUNE_TSV_COLUMNS_COMMENT: &str = "# isa\tcu\tdtype\tta\ttb\tm_bucket\tn\tk\tstrategy\tbm\tbn\tbk\twaves_m\twaves_n\twave_size\tlds_stages\tlds_pad\tgrid_policy\tmedian_ns";

/// Maximum workgroup flat thread count permitted on AMDGPU hardware (`1024`).
pub const MAX_WORKGROUP_THREADS: u32 = 1024;

/// Default single-pass Split-K workspace capacity in bytes (`64 MiB`), matching `ASM_SPLITK_WS_BYTES`.
pub const DEFAULT_SINGLE_PASS_SPLITK_WS_BYTES: usize = 64 * 1024 * 1024;

/// Returns `true` when `sk` slices of `(n_tiles * bm * bn * 4)` bytes fit in the default `64 MiB`
/// single-pass Split-K partial workspace.
pub fn split_k_fits_single_pass_ws(n_tiles: u32, bm: u32, bn: u32, sk: u8) -> bool {
    if sk <= 1 {
        return true;
    }
    if n_tiles == 0 || n_tiles > 4096 {
        return false;
    }
    (n_tiles as usize)
        .checked_mul(bm as usize)
        .and_then(|v| v.checked_mul(bn as usize))
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_mul(sk as usize))
        .is_some_and(|bytes| bytes > 0 && bytes <= DEFAULT_SINGLE_PASS_SPLITK_WS_BYTES)
}

/// Returns the architectural LDS capacity in bytes per CU for `isa`
/// (`163_840` B = `160 KiB` on CDNA4 `gfx950`; `65_536` B = `64 KiB` on all other supported ISAs).
pub const fn isa_lds_bytes_per_cu(isa: IsaTarget) -> u32 {
    match isa {
        IsaTarget::Gfx950 => 163_840,
        IsaTarget::Gfx908
        | IsaTarget::Gfx90a
        | IsaTarget::Gfx942
        | IsaTarget::Gfx1030
        | IsaTarget::Gfx1100
        | IsaTarget::Gfx1101
        | IsaTarget::Gfx1102
        | IsaTarget::Gfx1103
        | IsaTarget::Gfx1150
        | IsaTarget::Gfx1151
        | IsaTarget::Gfx1200
        | IsaTarget::Gfx1201 => 65_536,
    }
}

/// Maps arbitrary decode / ragged-prefill / batch `m` dimensions onto canonical tuning buckets:
/// `{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192, 16384}`
/// and powers of two above `16384`.
pub const fn canonical_m_bucket(m: u32) -> u32 {
    match m {
        0 | 1 => 1,
        2 => 2,
        3..=4 => 4,
        5..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        33..=64 => 64,
        65..=128 => 128,
        129..=256 => 256,
        257..=512 => 512,
        513..=1024 => 1024,
        1025..=1536 => 1536,
        1537..=2048 => 2048,
        2049..=3072 => 3072,
        3073..=4096 => 4096,
        4097..=8192 => 8192,
        8193..=16384 => 16384,
        _ => match m.checked_next_power_of_two() {
            Some(p) => p,
            None => 1 << 31,
        },
    }
}

/// Kernel implementation family selected by a [`TileConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TileStrategyKind {
    Asm256x256,
    Asm256x224,
    Asm256x128,
    Asm128x128,
    Asm128x64,
    Asm64x64,
    Skinny32x64,
    Skinny32x128,
    Skinny128x32,
    Db64x64,
    AsmPersistSk128x64,
    AsmPersistSk256x256,
    Db128x112,
    Db256x160,
    Db128x96,
    Db128x128Fp8,
    Swar256x256Fp8,
    Swar256x224Fp8,
    Cdna4Pp256x256,
    Tile256,
    PersistStreamK,
    Skinny128x64,
    Skinny64x64,
    StreamK,
    Tile128Db,
    Tile128,
    Tile64,
    CustomTileSpec,
}

impl TileStrategyKind {
    /// Complete ordered list of [`TileStrategyKind`] variants.
    pub const ALL: &'static [Self] = &[
        Self::Asm256x256,
        Self::Asm256x224,
        Self::Asm256x128,
        Self::Asm128x128,
        Self::Asm128x64,
        Self::Asm64x64,
        Self::Skinny32x64,
        Self::Skinny32x128,
        Self::Skinny128x32,
        Self::Db64x64,
        Self::AsmPersistSk128x64,
        Self::AsmPersistSk256x256,
        Self::Db128x112,
        Self::Db256x160,
        Self::Db128x96,
        Self::Db128x128Fp8,
        Self::Swar256x256Fp8,
        Self::Swar256x224Fp8,
        Self::Cdna4Pp256x256,
        Self::Tile256,
        Self::PersistStreamK,
        Self::Skinny128x64,
        Self::Skinny64x64,
        Self::StreamK,
        Self::Tile128Db,
        Self::Tile128,
        Self::Tile64,
        Self::CustomTileSpec,
    ];

    /// Canonical wire tag written into `# amda-tune-v1` TSV records.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Asm256x256 => "asm_256x256",
            Self::Asm256x224 => "asm_256x224",
            Self::Asm256x128 => "asm_256x128",
            Self::Asm128x128 => "asm_128x128",
            Self::Asm128x64 => "asm_128x64",
            Self::Asm64x64 => "asm_64x64",
            Self::Skinny32x64 => "sk_32x64",
            Self::Skinny32x128 => "sk_32x128",
            Self::Skinny128x32 => "sk_128x32",
            Self::Db64x64 => "sk_db_64x64",
            Self::AsmPersistSk128x64 => "sk_persist_128x64",
            Self::AsmPersistSk256x256 => "sk_persist_256x256",
            Self::Db128x112 => "db_128x112",
            Self::Db256x160 => "db_256x160",
            Self::Db128x96 => "db_128x96",
            Self::Db128x128Fp8 => "sk_db_128x128_fp8",
            Self::Swar256x256Fp8 => "sk_256x256_fp8",
            Self::Swar256x224Fp8 => "sk_256x224_fp8",
            Self::Cdna4Pp256x256 => "cdna4_pp_256x256",
            Self::Tile256 => "tile256",
            Self::PersistStreamK => "persist_sk",
            Self::Skinny128x64 => "skinny_128x64",
            Self::Skinny64x64 => "skinny_64x64",
            Self::StreamK => "stream_k",
            Self::Tile128Db => "tile128_db",
            Self::Tile128 => "tile128",
            Self::Tile64 => "tile64",
            Self::CustomTileSpec => "custom_tile_spec",
        }
    }

    /// Parses a strategy wire tag (accepting canonical snake_case as well as PascalCase aliases).
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag.trim() {
            "asm_256x256" | "Asm256x256" => Some(Self::Asm256x256),
            "asm_256x224" | "Asm256x224" => Some(Self::Asm256x224),
            "asm_256x128" | "Asm256x128" => Some(Self::Asm256x128),
            "asm_128x128" | "Asm128x128" => Some(Self::Asm128x128),
            "asm_128x64" | "Asm128x64" => Some(Self::Asm128x64),
            "asm_64x64" | "Asm64x64" => Some(Self::Asm64x64),
            "sk_32x64" | "Skinny32x64" => Some(Self::Skinny32x64),
            "sk_32x128" | "Skinny32x128" => Some(Self::Skinny32x128),
            "sk_128x32" | "Skinny128x32" => Some(Self::Skinny128x32),
            "sk_db_64x64" | "Db64x64" => Some(Self::Db64x64),
            "sk_persist_128x64" | "AsmPersistSk128x64" => Some(Self::AsmPersistSk128x64),
            "sk_persist_256x256" | "AsmPersistSk256x256" => Some(Self::AsmPersistSk256x256),
            "db_128x112" | "Db128x112" => Some(Self::Db128x112),
            "db_256x160" | "Db256x160" => Some(Self::Db256x160),
            "db_128x96" | "Db128x96" => Some(Self::Db128x96),
            "sk_db_128x128_fp8" | "Db128x128Fp8" => Some(Self::Db128x128Fp8),
            "sk_256x256_fp8" | "Swar256x256Fp8" => Some(Self::Swar256x256Fp8),
            "sk_256x224_fp8" | "Swar256x224Fp8" => Some(Self::Swar256x224Fp8),
            "cdna4_pp_256x256" | "Cdna4Pp256x256" => Some(Self::Cdna4Pp256x256),
            "tile256" | "Tile256" => Some(Self::Tile256),
            "persist_sk" | "PersistStreamK" => Some(Self::PersistStreamK),
            "skinny_128x64" | "Skinny128x64" => Some(Self::Skinny128x64),
            "skinny_64x64" | "Skinny64x64" => Some(Self::Skinny64x64),
            "stream_k" | "StreamK" => Some(Self::StreamK),
            "tile128_db" | "Tile128Db" => Some(Self::Tile128Db),
            "tile128" | "Tile128" => Some(Self::Tile128),
            "tile64" | "Tile64" => Some(Self::Tile64),
            "custom_tile_spec" | "CustomTileSpec" => Some(Self::CustomTileSpec),
            _ => None,
        }
    }

    /// Returns `true` for hand-scheduled CDNA3/CDNA4 `.s` assembly microkernels.
    pub const fn is_asm(self) -> bool {
        matches!(
            self,
            Self::Asm256x256
                | Self::Asm256x224
                | Self::Asm256x128
                | Self::Asm128x128
                | Self::Asm128x64
                | Self::Asm64x64
                | Self::Skinny32x64
                | Self::Skinny32x128
                | Self::Skinny128x32
                | Self::Db64x64
                | Self::AsmPersistSk128x64
                | Self::AsmPersistSk256x256
                | Self::Db128x112
                | Self::Db256x160
                | Self::Db128x96
                | Self::Db128x128Fp8
                | Self::Swar256x256Fp8
                | Self::Swar256x224Fp8
                | Self::Cdna4Pp256x256
        )
    }

    /// Returns `true` for CDNA3/CDNA4 M8 AGPR ping-pong / Stream-K LLVM-IR tile kernels.
    pub const fn is_cdna_pingpong(self) -> bool {
        matches!(
            self,
            Self::Tile256
                | Self::PersistStreamK
                | Self::Skinny128x64
                | Self::Skinny64x64
                | Self::StreamK
        )
    }
}

impl fmt::Display for TileStrategyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Workgroup grid scheduling and K-reduction policy for a [`TileConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TileGridPolicy {
    /// Standard 2D/3D output-tile data-parallel grid.
    DataParallel,
    /// Fixed Split-K factor (`1..=16`).
    SplitK(u8),
    /// Two-pass zero-fence `128x128` Stream-K decomposition.
    StreamK,
    /// Single-pass persistent `128x64` Stream-K decomposition.
    PersistStreamK,
    /// Multi-XCD L2/MALL spatial tile remapping (`num_xcc`, e.g. `8` on MI300X / MI355X).
    XcdRemap(u8),
}

impl TileGridPolicy {
    /// Formats this grid policy into its compact `# amda-tune-v1` wire representation.
    pub fn format_tag(self) -> String {
        match self {
            Self::DataParallel => "data_parallel".to_owned(),
            Self::SplitK(k) => format!("split_k:{k}"),
            Self::StreamK => "stream_k".to_owned(),
            Self::PersistStreamK => "persist_sk".to_owned(),
            Self::XcdRemap(x) => format!("xcd_remap:{x}"),
        }
    }

    /// Parses a grid policy tag from `# amda-tune-v1` TSV text.
    pub fn from_tag(raw: &str) -> Option<Self> {
        let s = raw.trim();
        match s {
            "data_parallel" => Some(Self::DataParallel),
            "stream_k" => Some(Self::StreamK),
            "persist_sk" => Some(Self::PersistStreamK),
            _ => {
                if let Some(rest) = s.strip_prefix("split_k:") {
                    return rest.parse::<u8>().ok().map(Self::SplitK);
                }
                if let Some(rest) = s.strip_prefix("xcd_remap:") {
                    return rest.parse::<u8>().ok().map(Self::XcdRemap);
                }
                None
            }
        }
    }
}

impl fmt::Display for TileGridPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_tag())
    }
}

/// Element precision combination for GEMM autotuning and persistent table lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TuneDtype {
    F32,
    F16,
    Bf16,
    Fp8E4m3,
    Fp8E4m3E5m2,
    Fp8E5m2E4m3,
    Fp8E5m2,
}

impl TuneDtype {
    /// Canonical wire string in `# amda-tune-v1` TSV files.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Fp8E4m3 => "e4m3_e4m3",
            Self::Fp8E4m3E5m2 => "e4m3_e5m2",
            Self::Fp8E5m2E4m3 => "e5m2_e4m3",
            Self::Fp8E5m2 => "e5m2_e5m2",
        }
    }

    /// Parses CLI (`--dtypes`) or TSV precision tokens.
    pub fn parse(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        match lower.as_str() {
            "f32" | "fp32" => Some(Self::F32),
            "f16" | "fp16" | "half" => Some(Self::F16),
            "bf16" | "bfloat16" => Some(Self::Bf16),
            "fp8" | "e4m3" | "e4m3_e4m3" | "fp8_e4m3" => Some(Self::Fp8E4m3),
            "e4m3_e5m2" => Some(Self::Fp8E4m3E5m2),
            "e5m2_e4m3" => Some(Self::Fp8E5m2E4m3),
            "e5m2" | "e5m2_e5m2" | "fp8_e5m2" => Some(Self::Fp8E5m2),
            _ => None,
        }
    }

    /// Storage size in bytes of an input operand element in global memory.
    pub const fn elem_bytes(self) -> u8 {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Fp8E4m3 | Self::Fp8E4m3E5m2 | Self::Fp8E5m2E4m3 | Self::Fp8E5m2 => 1,
        }
    }

    /// Element byte width staged in LDS for `strategy`.
    ///
    /// `Tile64`, `Tile128`, and `CustomTileSpec` decode FP8 into 16-bit `half` registers during
    /// global prefetch (`2` B/elem in LDS), whereas native FP8 `.s` and M8 kernels stage `1` B/elem.
    pub const fn lds_stage_elem_bytes(self, strategy: TileStrategyKind) -> u8 {
        if self.is_fp8()
            && matches!(
                strategy,
                TileStrategyKind::Tile64
                    | TileStrategyKind::Tile128
                    | TileStrategyKind::CustomTileSpec
            )
        {
            2
        } else {
            self.elem_bytes()
        }
    }

    /// Returns `true` for any 8-bit floating-point variant.
    pub const fn is_fp8(self) -> bool {
        self.elem_bytes() == 1
    }

    /// Returns `true` when `self` is [`TuneDtype::Bf16`].
    pub const fn is_bf16(self) -> bool {
        matches!(self, Self::Bf16)
    }

    /// Compact numeric tag (`0..=6`) shared with `amda-cublas` `AutotuneKey::prec_tag`.
    pub const fn prec_tag(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Bf16 => 2,
            Self::Fp8E4m3 => 3,
            Self::Fp8E4m3E5m2 => 4,
            Self::Fp8E5m2E4m3 => 5,
            Self::Fp8E5m2 => 6,
        }
    }

    /// Converts a compact `amda-cublas` `prec_tag` (`0..=6`) back into [`TuneDtype`].
    pub const fn from_prec_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Bf16),
            3 => Some(Self::Fp8E4m3),
            4 => Some(Self::Fp8E4m3E5m2),
            5 => Some(Self::Fp8E5m2E4m3),
            6 => Some(Self::Fp8E5m2),
            _ => None,
        }
    }

    fn lt_pair_suffixes(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::F32 => None,
            Self::F16 => Some(("f16", "f16")),
            Self::Bf16 => Some(("bf16", "bf16")),
            Self::Fp8E4m3 => Some(("e4m3", "e4m3")),
            Self::Fp8E4m3E5m2 => Some(("e4m3", "e5m2")),
            Self::Fp8E5m2E4m3 => Some(("e5m2", "e4m3")),
            Self::Fp8E5m2 => Some(("e5m2", "e5m2")),
        }
    }
}

impl fmt::Display for TuneDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Declarative parameterized tile configuration spanning `.s` microkernels and Tile IR kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileConfig {
    pub strategy: TileStrategyKind,
    pub strategy_tag: &'static str,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub waves_m: u8,
    pub waves_n: u8,
    pub wave_size: u8,
    pub lds_stages: u8,
    pub lds_pad_elems: u8,
    pub grid_policy: TileGridPolicy,
    pub elem_bytes: u8,
}

impl TileConfig {
    /// Constructs a [`TileConfig`] with `strategy_tag` automatically synchronized to `strategy`.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        strategy: TileStrategyKind,
        bm: u32,
        bn: u32,
        bk: u32,
        waves_m: u8,
        waves_n: u8,
        wave_size: u8,
        lds_stages: u8,
        lds_pad_elems: u8,
        grid_policy: TileGridPolicy,
        elem_bytes: u8,
    ) -> Self {
        Self {
            strategy,
            strategy_tag: strategy.as_str(),
            bm,
            bn,
            bk,
            waves_m,
            waves_n,
            wave_size,
            lds_stages,
            lds_pad_elems,
            grid_policy,
            elem_bytes,
        }
    }

    /// Total waves per workgroup (`waves_m * waves_n`).
    pub const fn waves_per_wg(&self) -> u32 {
        (self.waves_m as u32).saturating_mul(self.waves_n as u32)
    }

    /// Flat workgroup thread count (`waves_m * waves_n * wave_size`).
    pub const fn threads(&self) -> u32 {
        self.waves_per_wg().saturating_mul(self.wave_size as u32)
    }

    /// Total static LDS bytes required per workgroup across `A` and `B` staging buffers.
    pub const fn required_lds_bytes(&self) -> u32 {
        // CDNA3/CDNA4 `.s` microkernels align `bn` up to `step_rows` in LDS.
        let eff_bn = if self.strategy.is_asm() {
            match (self.strategy, self.bn) {
                (_, 224) => 256,
                (TileStrategyKind::Db128x112, 112) => 128,
                (TileStrategyKind::Db256x160, 160) => 256,
                (TileStrategyKind::Db128x96, 96) => 128,
                _ => self.bn,
            }
        } else {
            self.bn
        };
        let eb = if self.elem_bytes == 0 {
            1
        } else {
            self.elem_bytes as u32
        };
        let stages = if self.lds_stages == 0 {
            1
        } else {
            self.lds_stages as u32
        };
        let padded_k = self.bk.saturating_add(self.lds_pad_elems as u32);
        let row_bytes = padded_k.saturating_mul(eb);
        let stage_bytes = self.bm.saturating_add(eff_bn).saturating_mul(row_bytes);
        stage_bytes.saturating_mul(stages)
    }

    /// Converts compatible `64x64x32` or `128x128x32` configurations into a declarative [`TileSpec`].
    pub fn to_tile_spec(
        &self,
        name: impl Into<String>,
        dtype: TuneDtype,
        with_epilogue: bool,
    ) -> Option<TileSpec> {
        let shape = match (self.bm, self.bn, self.bk) {
            (64, 64, 32) => TileShape::Gemm64x64x32,
            (128, 128, 32) => TileShape::Gemm128x128x32,
            _ => return None,
        };
        let (a_elem, b_elem) = match dtype {
            TuneDtype::F32 => return None,
            TuneDtype::F16 => (TileElemType::F16, TileElemType::F16),
            TuneDtype::Bf16 => (TileElemType::Bf16, TileElemType::Bf16),
            TuneDtype::Fp8E4m3 => (TileElemType::Fp8E4m3, TileElemType::Fp8E4m3),
            TuneDtype::Fp8E4m3E5m2 => (TileElemType::Fp8E4m3, TileElemType::Fp8E5m2),
            TuneDtype::Fp8E5m2E4m3 => (TileElemType::Fp8E5m2, TileElemType::Fp8E4m3),
            TuneDtype::Fp8E5m2 => (TileElemType::Fp8E5m2, TileElemType::Fp8E5m2),
        };
        Some(TileSpec::gemm(name, shape, a_elem, b_elem, with_epilogue))
    }

    /// Returns the concrete kernel symbol inside `TILE_GEMM_MODULE` implementing `(self.strategy, dtype)`.
    pub fn kernel_symbol_for_dtype(&self, dtype: TuneDtype) -> Option<String> {
        if dtype == TuneDtype::F32 {
            return None;
        }
        match self.strategy {
            TileStrategyKind::Asm256x256 => Some(format!("amda_asm_gemm_256x256_{}", dtype.as_str())),
            TileStrategyKind::Asm256x224 => Some(format!("amda_asm_gemm_256x224_{}", dtype.as_str())),
            TileStrategyKind::Asm256x128 if !dtype.is_fp8() => {
                Some(format!("amda_asm_gemm_256x128_{}", dtype.as_str()))
            }
            TileStrategyKind::Asm128x128 => Some(format!("amda_asm_gemm_128x128_{}", dtype.as_str())),
            TileStrategyKind::Asm128x64 if !dtype.is_fp8() => {
                Some(format!("amda_asm_gemm_128x64_{}", dtype.as_str()))
            }
            TileStrategyKind::Asm64x64 if !dtype.is_fp8() => {
                Some(format!("amda_asm_gemm_64x64_{}", dtype.as_str()))
            }
            TileStrategyKind::Skinny32x64 if matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) => {
                Some(format!("amda_sk_gemm_32x64_{}", dtype.as_str()))
            }
            TileStrategyKind::Skinny32x128 if matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) => {
                Some(format!("amda_sk_gemm_32x128_{}", dtype.as_str()))
            }
            TileStrategyKind::Skinny128x32 if matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) => {
                Some(format!("amda_sk_gemm_128x32_{}", dtype.as_str()))
            }
            TileStrategyKind::Db64x64 if matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) => {
                Some(format!("amda_sk_gemm_64x64_{}", dtype.as_str()))
            }
            TileStrategyKind::AsmPersistSk128x64
                if matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) =>
            {
                Some(format!("amda_sk_persist_128x64_{}", dtype.as_str()))
            }
            TileStrategyKind::AsmPersistSk256x256 => {
                Some(format!("amda_sk_persist_256x256_{}", dtype.as_str()))
            }
            TileStrategyKind::Db128x112 if matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) => {
                Some(format!("amda_db_gemm_128x112_{}", dtype.as_str()))
            }
            TileStrategyKind::Db256x160 if matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) => {
                Some(format!("amda_db_gemm_256x160_{}", dtype.as_str()))
            }
            TileStrategyKind::Db128x96 if matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) => {
                Some(format!("amda_db_gemm_128x96_{}", dtype.as_str()))
            }
            TileStrategyKind::Db128x128Fp8 if dtype.is_fp8() => {
                Some(format!("amda_sk_db_128x128_{}", dtype.as_str()))
            }
            TileStrategyKind::Swar256x256Fp8 if dtype.is_fp8() => {
                Some(format!("amda_sk_256x256_swar_{}", dtype.as_str()))
            }
            TileStrategyKind::Swar256x224Fp8 if dtype.is_fp8() => {
                Some(format!("amda_sk_256x224_swar_{}", dtype.as_str()))
            }
            TileStrategyKind::Cdna4Pp256x256
                if matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) =>
            {
                Some(format!("amda_sk_cdna4_pp_256x256_{}", dtype.as_str()))
            }
            TileStrategyKind::Tile256 => match dtype {
                TuneDtype::F16 => Some(TILE256_GEMM_F16.to_owned()),
                TuneDtype::Bf16 => Some(TILE256_GEMM_BF16.to_owned()),
                _ => dtype
                    .lt_pair_suffixes()
                    .map(|(a, b)| tile256_lt_kernel_name(a, b)),
            },
            TileStrategyKind::PersistStreamK => match dtype {
                TuneDtype::F16 => Some(TILE_PERSIST_SK_128X64_F16.to_owned()),
                TuneDtype::Bf16 => Some(TILE_PERSIST_SK_128X64_BF16.to_owned()),
                _ => dtype
                    .lt_pair_suffixes()
                    .map(|(a, b)| tile_persist_sk_128x64_lt_kernel_name(a, b)),
            },
            TileStrategyKind::Skinny128x64 => match dtype {
                TuneDtype::F16 => Some(TILE_SKINNY_128X64_F16.to_owned()),
                TuneDtype::Bf16 => Some(TILE_SKINNY_128X64_BF16.to_owned()),
                _ => dtype
                    .lt_pair_suffixes()
                    .map(|(a, b)| tile_skinny_128x64_lt_kernel_name(a, b)),
            },
            TileStrategyKind::Skinny64x64 => match dtype {
                TuneDtype::F16 => Some(TILE_SKINNY_64X64_F16.to_owned()),
                TuneDtype::Bf16 => Some(TILE_SKINNY_64X64_BF16.to_owned()),
                _ => dtype
                    .lt_pair_suffixes()
                    .map(|(a, b)| tile_skinny_64x64_lt_kernel_name(a, b)),
            },
            TileStrategyKind::StreamK => match dtype {
                TuneDtype::F16 => Some(TILE_STREAMK_GEMM_F16.to_owned()),
                TuneDtype::Bf16 => Some(TILE_STREAMK_GEMM_BF16.to_owned()),
                _ => dtype
                    .lt_pair_suffixes()
                    .map(|(a, b)| tile_streamk_lt_kernel_name(a, b)),
            },
            TileStrategyKind::Tile128Db => match dtype {
                TuneDtype::F16 => Some(TILE128_DB_GEMM_F16.to_owned()),
                TuneDtype::Bf16 => Some(TILE128_DB_GEMM_BF16.to_owned()),
                _ => dtype
                    .lt_pair_suffixes()
                    .map(|(a, b)| tile128_db_lt_kernel_name(a, b)),
            },
            TileStrategyKind::Tile128 => match dtype {
                TuneDtype::F16 => Some(TILE128_GEMM_F16.to_owned()),
                TuneDtype::Bf16 => Some(TILE128_GEMM_BF16.to_owned()),
                _ => dtype
                    .lt_pair_suffixes()
                    .map(|(a, b)| tile128_lt_kernel_name(a, b)),
            },
            TileStrategyKind::Tile64 => match dtype {
                TuneDtype::F16 => Some(TILE_GEMM_F16.to_owned()),
                TuneDtype::Bf16 => Some(TILE_GEMM_BF16.to_owned()),
                _ => dtype
                    .lt_pair_suffixes()
                    .map(|(a, b)| tile_lt_kernel_name(a, b)),
            },
            _ => None,
        }
    }
}

/// Static compile-time reason why a [`TileConfig`] was pruned for a given SKU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TilePruneReason {
    InvalidMacroTile { bm: u32, bn: u32, bk: u32 },
    InvalidWaveGrid { waves_m: u8, waves_n: u8 },
    InvalidWaveSize { got: u8, expected: u8 },
    TooManyThreads { threads: u32 },
    InvalidPipelineStages(u8),
    InvalidLdsPadding(u8),
    InvalidGridPolicy(TileGridPolicy),
    LdsExceeded { required: u32, limit: u32 },
    NoMatrixCores(IsaTarget),
    AsmUnsupportedOnIsa(IsaTarget),
    AsmFp8ShapeUnsupported(TileStrategyKind),
    CdnaPingPongUnsupportedOnIsa(IsaTarget),
    Tile128DbUnsupportedOnIsa(IsaTarget),
    Fp8NativeUnsupportedOnIsa(IsaTarget),
}

impl fmt::Display for TilePruneReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMacroTile { bm, bn, bk } => {
                write!(f, "invalid macro-tile ({bm}x{bn}x{bk})")
            }
            Self::InvalidWaveGrid { waves_m, waves_n } => {
                write!(f, "invalid wave grid ({waves_m}x{waves_n})")
            }
            Self::InvalidWaveSize { got, expected } => {
                write!(f, "wave_size {got} incompatible with ISA native wave {expected}")
            }
            Self::TooManyThreads { threads } => {
                write!(f, "workgroup threads {threads} > {MAX_WORKGROUP_THREADS}")
            }
            Self::InvalidPipelineStages(s) => {
                write!(f, "lds_stages {s} outside {{1, 2, 3}}")
            }
            Self::InvalidLdsPadding(p) => {
                write!(f, "lds_pad_elems {p} outside {{0, 4, 8}}")
            }
            Self::InvalidGridPolicy(p) => write!(f, "invalid grid policy {p} for target"),
            Self::LdsExceeded { required, limit } => {
                write!(f, "required LDS {required} B exceeds CU limit {limit} B")
            }
            Self::NoMatrixCores(isa) => {
                write!(f, "{isa} lacks MFMA/WMMA matrix cores")
            }
            Self::AsmUnsupportedOnIsa(isa) => {
                write!(f, "CDNA3/CDNA4 .s microkernels unsupported on {isa}")
            }
            Self::AsmFp8ShapeUnsupported(s) => {
                write!(f, ".s microkernel shape {s} does not emit native FP8")
            }
            Self::CdnaPingPongUnsupportedOnIsa(isa) => {
                write!(f, "CDNA3/CDNA4 M8 AGPR ping-pong kernel unsupported on {isa}")
            }
            Self::Tile128DbUnsupportedOnIsa(isa) => {
                write!(f, "RDNA3/4 32 KiB double-buffered WMMA tile128_db unsupported on {isa}")
            }
            Self::Fp8NativeUnsupportedOnIsa(isa) => {
                write!(f, "native FP8 matrix-core instruction unsupported on {isa}")
            }
        }
    }
}

/// Validates static hardware feasibility of `cfg` on `(isa, cu_count, lds_bytes_per_cu)`
/// before any GPU kernel compilation or dispatch is attempted.
pub fn is_tile_config_feasible(
    cfg: &TileConfig,
    isa: IsaTarget,
    cu_count: u32,
    lds_bytes_per_cu: u32,
) -> Result<(), TilePruneReason> {
    if !tile_matrix_core_supported(isa) {
        return Err(TilePruneReason::NoMatrixCores(isa));
    }
    if !matches!(cfg.bm, 32 | 64 | 128 | 256)
        || !matches!(cfg.bn, 32 | 64 | 96 | 112 | 128 | 160 | 224 | 256)
        || !matches!(cfg.bk, 16 | 32 | 64 | 128)
    {
        return Err(TilePruneReason::InvalidMacroTile {
            bm: cfg.bm,
            bn: cfg.bn,
            bk: cfg.bk,
        });
    }
    if cfg.waves_m == 0 || cfg.waves_n == 0 {
        return Err(TilePruneReason::InvalidWaveGrid {
            waves_m: cfg.waves_m,
            waves_n: cfg.waves_n,
        });
    }
    let expected_wave = isa.native_wave_size() as u8;
    if cfg.wave_size != expected_wave {
        return Err(TilePruneReason::InvalidWaveSize {
            got: cfg.wave_size,
            expected: expected_wave,
        });
    }
    let threads = cfg.threads();
    if threads == 0 || threads > MAX_WORKGROUP_THREADS {
        return Err(TilePruneReason::TooManyThreads { threads });
    }
    if !matches!(cfg.lds_stages, 1..=3) {
        return Err(TilePruneReason::InvalidPipelineStages(cfg.lds_stages));
    }
    if !matches!(cfg.lds_pad_elems, 0 | 4 | 8) {
        return Err(TilePruneReason::InvalidLdsPadding(cfg.lds_pad_elems));
    }
    match cfg.grid_policy {
        TileGridPolicy::DataParallel
        | TileGridPolicy::StreamK
        | TileGridPolicy::PersistStreamK => {}
        TileGridPolicy::SplitK(k) => {
            if k == 0 || k > 16 {
                return Err(TilePruneReason::InvalidGridPolicy(cfg.grid_policy));
            }
        }
        TileGridPolicy::XcdRemap(xcc) => {
            let multi_xcd = matches!(isa, IsaTarget::Gfx942 | IsaTarget::Gfx950);
            if xcc < 2 || !multi_xcd || cu_count < u32::from(xcc) {
                return Err(TilePruneReason::InvalidGridPolicy(cfg.grid_policy));
            }
        }
    }
    if cfg.strategy.is_asm() {
        let isa_ok = match cfg.strategy {
            TileStrategyKind::Cdna4Pp256x256 => isa == IsaTarget::Gfx950 && cfg.elem_bytes == 2,
            TileStrategyKind::AsmPersistSk256x256 => {
                isa == IsaTarget::Gfx942 && matches!(cfg.elem_bytes, 1 | 2)
            }
            TileStrategyKind::Db128x128Fp8
            | TileStrategyKind::Swar256x256Fp8
            | TileStrategyKind::Swar256x224Fp8 => isa == IsaTarget::Gfx942 && cfg.elem_bytes == 1,
            TileStrategyKind::Skinny32x64
            | TileStrategyKind::Skinny32x128
            | TileStrategyKind::Skinny128x32
            | TileStrategyKind::Db64x64
            | TileStrategyKind::AsmPersistSk128x64
            | TileStrategyKind::Db128x112
            | TileStrategyKind::Db256x160
            | TileStrategyKind::Db128x96 => isa == IsaTarget::Gfx942 && cfg.elem_bytes == 2,
            _ => matches!(isa, IsaTarget::Gfx942 | IsaTarget::Gfx950),
        };
        if !isa_ok {
            return Err(TilePruneReason::AsmUnsupportedOnIsa(isa));
        }
        if cfg.elem_bytes == 1
            && !matches!(
                cfg.strategy,
                TileStrategyKind::Asm256x256
                    | TileStrategyKind::Asm256x224
                    | TileStrategyKind::Asm128x128
                    | TileStrategyKind::AsmPersistSk256x256
                    | TileStrategyKind::Db128x128Fp8
                    | TileStrategyKind::Swar256x256Fp8
                    | TileStrategyKind::Swar256x224Fp8
            )
        {
            return Err(TilePruneReason::AsmFp8ShapeUnsupported(cfg.strategy));
        }
    }
    let allow_rdna_skinny_128x64 = cfg.strategy == TileStrategyKind::Skinny128x64
        && tile_wmma_supported(isa)
        && cfg.elem_bytes == 2;
    if cfg.strategy.is_cdna_pingpong() && !tile_pingpong_supported(isa) && !allow_rdna_skinny_128x64
    {
        return Err(TilePruneReason::CdnaPingPongUnsupportedOnIsa(isa));
    }
    if cfg.strategy == TileStrategyKind::Tile128Db
        && (!tile_wmma_supported(isa)
            || (cfg.elem_bytes == 1 && !tile_fp8_wmma_supported(isa)))
    {
        return Err(TilePruneReason::Tile128DbUnsupportedOnIsa(isa));
    }
    if cfg.elem_bytes == 1 && !tile_fp8_native_supported(isa) {
        return Err(TilePruneReason::Fp8NativeUnsupportedOnIsa(isa));
    }
    let req_lds = cfg.required_lds_bytes();
    if req_lds > lds_bytes_per_cu {
        return Err(TilePruneReason::LdsExceeded {
            required: req_lds,
            limit: lds_bytes_per_cu,
        });
    }
    Ok(())
}

/// Enumerates all feasible [`TileConfig`] candidates for `(isa, cu_count, lds_bytes_per_cu, dtype, m, n, k)`,
/// also returning the count of statically pruned candidates `(surviving, pruned_count)`.
pub fn enumerate_candidate_tile_configs_with_stats(
    isa: IsaTarget,
    cu_count: u32,
    lds_bytes_per_cu: u32,
    dtype: TuneDtype,
    m: u32,
    n: u32,
    k: u32,
) -> (Vec<TileConfig>, usize) {
    if dtype == TuneDtype::F32 || (dtype.is_bf16() && !tile_bf16_supported(isa)) {
        return (Vec::new(), 0);
    }

    let mut raw_candidates = Vec::with_capacity(64);
    let cdna_wave = 64u8;
    let rdna_wave = 32u8;
    let active_wave = if isa.is_rdna() { rdna_wave } else { cdna_wave };

    // 1. CDNA3 / CDNA4 `.s` assembly microkernel parameterizations across pipeline depths (1..=3),
    // padding, XCD spatial swizzling, and Split-K.
    let asm_shapes = [
        (TileStrategyKind::Asm256x256, 256u32, 256u32),
        (TileStrategyKind::Asm256x224, 256, 224),
        (TileStrategyKind::Asm256x128, 256, 128),
        (TileStrategyKind::Asm128x128, 128, 128),
        (TileStrategyKind::Asm128x64, 128, 64),
        (TileStrategyKind::Asm64x64, 64, 64),
    ];
    let asm_elem = dtype.lds_stage_elem_bytes(TileStrategyKind::Asm256x256);
    for &(strat, bm, bn) in &asm_shapes {
        let bk = if dtype.is_fp8()
            || (strat == TileStrategyKind::Asm64x64
                && matches!(isa, IsaTarget::Gfx942 | IsaTarget::Gfx950))
        {
            128u32
        } else {
            64u32
        };
        if (bm == 256 && bn >= 224 && (m < 512 || n < 512)) || k < bk {
            continue;
        }
        let n_tiles = m.div_ceil(bm).saturating_mul(n.div_ceil(bn)).max(1);
        let base_grid = if matches!(isa, IsaTarget::Gfx942 | IsaTarget::Gfx950)
            && cu_count >= 64
            && n_tiles >= 64
        {
            TileGridPolicy::XcdRemap(8)
        } else {
            TileGridPolicy::DataParallel
        };
        for stages in [1u8, 2, 3] {
            raw_candidates.push(TileConfig::new(
                strat, bm, bn, bk, 4, 2, active_wave, stages, 0, base_grid, asm_elem,
            ));
            if stages == 2 && matches!(strat, TileStrategyKind::Asm256x256 | TileStrategyKind::Asm256x128) {
                raw_candidates.push(TileConfig::new(
                    strat, bm, bn, bk, 4, 2, active_wave, stages, 8, base_grid, asm_elem,
                ));
            }
        }
        if n_tiles < cu_count.max(1) && k >= bk.saturating_mul(8) {
            let sk = (cu_count.max(1) / n_tiles).clamp(2, 8) as u8;
            if split_k_fits_single_pass_ws(n_tiles, bm, bn, sk) {
                let stages = if lds_bytes_per_cu > 65_536 && strat != TileStrategyKind::Asm128x64 {
                    2
                } else {
                    1
                };
                raw_candidates.push(TileConfig::new(
                    strat,
                    bm,
                    bn,
                    bk,
                    4,
                    2,
                    active_wave,
                    stages,
                    0,
                    TileGridPolicy::SplitK(sk),
                    asm_elem,
                ));
            }
        }
    }

    // 1b. Standalone lazy-JIT CDNA3/CDNA4 skinny/Stream-K/DB/ping-pong `.s` candidates.
    if isa == IsaTarget::Gfx942 && matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) && k >= 64 {
        let cu = cu_count.max(1);
        if m <= 128 {
            let t64 = m.div_ceil(32).saturating_mul(n.div_ceil(64)).max(1);
            let t128 = m.div_ceil(32).saturating_mul(n.div_ceil(128)).max(1);
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Skinny32x64,
                32,
                64,
                64,
                1,
                4,
                cdna_wave,
                2,
                0,
                TileGridPolicy::DataParallel,
                2,
            ));
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Skinny32x128,
                32,
                128,
                64,
                1,
                4,
                cdna_wave,
                2,
                0,
                TileGridPolicy::DataParallel,
                2,
            ));
            if t64 < cu && k >= 256 {
                for sk in [2u8, 4, 8] {
                    if split_k_fits_single_pass_ws(t64, 32, 64, sk) {
                        raw_candidates.push(TileConfig::new(
                            TileStrategyKind::Skinny32x64,
                            32,
                            64,
                            64,
                            1,
                            4,
                            cdna_wave,
                            2,
                            0,
                            TileGridPolicy::SplitK(sk),
                            2,
                        ));
                    }
                }
            }
            if t128 < cu && k >= 256 {
                for sk in [2u8, 4, 8] {
                    if split_k_fits_single_pass_ws(t128, 32, 128, sk) {
                        raw_candidates.push(TileConfig::new(
                            TileStrategyKind::Skinny32x128,
                            32,
                            128,
                            64,
                            1,
                            4,
                            cdna_wave,
                            2,
                            0,
                            TileGridPolicy::SplitK(sk),
                            2,
                        ));
                    }
                }
            }
        }
        if n <= 128 {
            let t = m.div_ceil(128).saturating_mul(n.div_ceil(32)).max(1);
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Skinny128x32,
                128,
                32,
                64,
                4,
                1,
                cdna_wave,
                2,
                0,
                TileGridPolicy::DataParallel,
                2,
            ));
            if t < cu && k >= 256 {
                for sk in [2u8, 4, 8] {
                    if split_k_fits_single_pass_ws(t, 128, 32, sk) {
                        raw_candidates.push(TileConfig::new(
                            TileStrategyKind::Skinny128x32,
                            128,
                            32,
                            64,
                            4,
                            1,
                            cdna_wave,
                            2,
                            0,
                            TileGridPolicy::SplitK(sk),
                            2,
                        ));
                    }
                }
            }
        }
        if m <= 1024 || n <= 1024 {
            let t = m.div_ceil(64).saturating_mul(n.div_ceil(64)).max(1);
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Db64x64,
                64,
                64,
                64,
                2,
                2,
                cdna_wave,
                2,
                0,
                TileGridPolicy::DataParallel,
                2,
            ));
            if t < cu && k >= 256 {
                for sk in [2u8, 4] {
                    if split_k_fits_single_pass_ws(t, 64, 64, sk) {
                        raw_candidates.push(TileConfig::new(
                            TileStrategyKind::Db64x64,
                            64,
                            64,
                            64,
                            2,
                            2,
                            cdna_wave,
                            2,
                            0,
                            TileGridPolicy::SplitK(sk),
                            2,
                        ));
                    }
                }
            }
        }
        let tiles_128x64 = m.div_ceil(128).saturating_mul(n.div_ceil(64));
        if tiles_128x64 <= 1024 && k >= 128 {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::AsmPersistSk128x64,
                128,
                64,
                64,
                4,
                1,
                cdna_wave,
                2,
                0,
                TileGridPolicy::PersistStreamK,
                2,
            ));
        }
        let tiles_256 = m.div_ceil(256).saturating_mul(n.div_ceil(256));
        let k_iters_256 = k.div_ceil(64);
        if m >= 256
            && n >= 256
            && (16..=8192).contains(&tiles_256)
            && k_iters_256 >= 16
            && u64::from(tiles_256) * 100
                < u64::from(tiles_256.div_ceil(cu)) * u64::from(cu) * 88
        {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::AsmPersistSk256x256,
                256,
                256,
                64,
                4,
                2,
                cdna_wave,
                1,
                0,
                TileGridPolicy::PersistStreamK,
                2,
            ));
        }
        if m <= 6144 && n <= 6144 && (m <= 2560 || n <= 2560) {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Db128x112,
                128,
                112,
                64,
                4,
                1,
                cdna_wave,
                2,
                0,
                TileGridPolicy::DataParallel,
                2,
            ));
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Db256x160,
                256,
                160,
                64,
                4,
                2,
                cdna_wave,
                1,
                0,
                TileGridPolicy::DataParallel,
                2,
            ));
        }
    }
    if isa == IsaTarget::Gfx942 && dtype.is_fp8() && k >= 128 {
        raw_candidates.push(TileConfig::new(
            TileStrategyKind::Db128x128Fp8,
            128,
            128,
            128,
            4,
            2,
            cdna_wave,
            2,
            0,
            TileGridPolicy::XcdRemap(8),
            1,
        ));
        if m >= 1024 && n >= 1024 {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Swar256x256Fp8,
                256,
                256,
                128,
                2,
                4,
                cdna_wave,
                1,
                0,
                TileGridPolicy::XcdRemap(8),
                1,
            ));
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Swar256x224Fp8,
                256,
                224,
                128,
                2,
                4,
                cdna_wave,
                1,
                0,
                TileGridPolicy::XcdRemap(8),
                1,
            ));
        }
        let cu = cu_count.max(1);
        let tiles_256 = m.div_ceil(256).saturating_mul(n.div_ceil(256));
        let k_iters_256 = k.div_ceil(128);
        if m >= 256
            && n >= 256
            && (16..=8192).contains(&tiles_256)
            && k_iters_256 >= 16
            && u64::from(tiles_256) * 100
                < u64::from(tiles_256.div_ceil(cu)) * u64::from(cu) * 88
        {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::AsmPersistSk256x256,
                256,
                256,
                128,
                4,
                2,
                cdna_wave,
                1,
                0,
                TileGridPolicy::PersistStreamK,
                1,
            ));
        }
    }
    if isa == IsaTarget::Gfx950
        && matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16)
        && m >= 512
        && n >= 512
        && k >= 64
    {
        raw_candidates.push(TileConfig::new(
            TileStrategyKind::Cdna4Pp256x256,
            256,
            256,
            64,
            4,
            2,
            cdna_wave,
            2,
            0,
            TileGridPolicy::XcdRemap(8),
            2,
        ));
    }

    // 2. M8 CDNA AGPR ping-pong & Stream-K tile kernels.
    let m8_elem = dtype.lds_stage_elem_bytes(TileStrategyKind::Tile256);
    if m >= 256 && n >= 224 && k >= 64 {
        for stages in [1u8, 2] {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Tile256,
                256,
                224,
                64,
                8,
                1,
                active_wave,
                stages,
                0,
                TileGridPolicy::DataParallel,
                m8_elem,
            ));
        }
    }
    if m >= 128 && n >= 64 {
        let tiles_128x64 = m.div_ceil(128).saturating_mul(n.div_ceil(64));
        if tiles_128x64 <= 4096 && k >= 128 {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::PersistStreamK,
                128,
                64,
                32,
                2,
                2,
                active_wave,
                2,
                0,
                TileGridPolicy::PersistStreamK,
                m8_elem,
            ));
        }
        if tile_wmma_supported(isa) && matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Skinny128x64,
                128,
                64,
                32,
                4,
                2,
                active_wave,
                2,
                0,
                TileGridPolicy::DataParallel,
                m8_elem,
            ));
        } else {
            for stages in [2u8, 3] {
                raw_candidates.push(TileConfig::new(
                    TileStrategyKind::Skinny128x64,
                    128,
                    64,
                    32,
                    2,
                    2,
                    active_wave,
                    stages,
                    0,
                    TileGridPolicy::DataParallel,
                    m8_elem,
                ));
            }
        }
    }
    if m >= 64 && n >= 64 {
        for stages in [2u8, 3] {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Skinny64x64,
                64,
                64,
                64,
                2,
                2,
                active_wave,
                stages,
                0,
                TileGridPolicy::DataParallel,
                m8_elem,
            ));
        }
    }
    if m >= 128 && n >= 128 && k >= 128 {
        for stages in [1u8, 2] {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::StreamK,
                128,
                128,
                64,
                2,
                2,
                active_wave,
                stages,
                0,
                TileGridPolicy::StreamK,
                m8_elem,
            ));
        }
    }

    // 3. Cross-SKU MFMA / WMMA `Tile128` (`128x128x32`) and `Tile64` (`64x64x32`) kernels
    // (`256` threads = `2x2` Wave64 on CDNA, `4x2` Wave32 on RDNA).
    let (wm_256t, wn_256t) = if active_wave == 32 { (4u8, 2u8) } else { (2u8, 2u8) };
    let tile_elem = dtype.lds_stage_elem_bytes(TileStrategyKind::Tile128);
    if m >= 128 && n >= 128 {
        if tile_wmma_supported(isa) && matches!(dtype, TuneDtype::F16 | TuneDtype::Bf16) {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Tile128Db,
                128,
                128,
                32,
                wm_256t,
                wn_256t,
                active_wave,
                2,
                0,
                TileGridPolicy::DataParallel,
                tile_elem,
            ));
        } else if tile_fp8_wmma_supported(isa) && dtype.is_fp8() {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Tile128Db,
                128,
                128,
                64,
                wm_256t,
                wn_256t,
                active_wave,
                2,
                0,
                TileGridPolicy::DataParallel,
                1,
            ));
        }
        for stages in [2u8, 3] {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::Tile128,
                128,
                128,
                32,
                wm_256t,
                wn_256t,
                active_wave,
                stages,
                4,
                TileGridPolicy::DataParallel,
                tile_elem,
            ));
        }
    }
    for stages in [2u8, 3] {
        raw_candidates.push(TileConfig::new(
            TileStrategyKind::Tile64,
            64,
            64,
            32,
            wm_256t,
            wn_256t,
            active_wave,
            stages,
            4,
            TileGridPolicy::DataParallel,
            tile_elem,
        ));
    }

    // 4. Declarative `CustomTileSpec` exploration points (including higher-stage / wider-BK
    // variants so hardware LDS & thread limits actively prune impossible points on 64 KiB SKUs).
    for &(bm, bn, bk, wm, wn, stages, pad) in &[
        (32u32, 32u32, 16u32, wm_256t, 1u8, 2u8, 4u8),
        (64, 64, 32, wm_256t, wn_256t, 2, 4),
        (128, 128, 32, wm_256t, wn_256t, 2, 4),
        (128, 128, 64, 4, 2, 2, 4),
        (256, 128, 64, 4, 2, 3, 0),
        (256, 256, 64, 4, 2, 2, 0),
        (256, 256, 64, 4, 2, 3, 0),
    ] {
        if m >= bm && n >= bn {
            raw_candidates.push(TileConfig::new(
                TileStrategyKind::CustomTileSpec,
                bm,
                bn,
                bk,
                wm,
                wn,
                active_wave,
                stages,
                pad,
                TileGridPolicy::DataParallel,
                tile_elem,
            ));
        }
    }

    let mut surviving = Vec::with_capacity(raw_candidates.len());
    let mut pruned = 0usize;
    for cand in raw_candidates {
        if is_tile_config_feasible(&cand, isa, cu_count, lds_bytes_per_cu).is_ok() {
            if !surviving.contains(&cand) {
                surviving.push(cand);
            }
        } else {
            pruned += 1;
        }
    }
    (surviving, pruned)
}

/// Enumerates all hardware-feasible [`TileConfig`] candidates for `(isa, cu_count, lds_bytes_per_cu, dtype, m, n, k)`.
pub fn enumerate_feasible_tile_configs(
    isa: IsaTarget,
    cu_count: u32,
    lds_bytes_per_cu: u32,
    dtype: TuneDtype,
    m: u32,
    n: u32,
    k: u32,
) -> Vec<TileConfig> {
    enumerate_candidate_tile_configs_with_stats(isa, cu_count, lds_bytes_per_cu, dtype, m, n, k).0
}

/// Deterministic analytical latency estimator (in nanoseconds) used by `amda tune --mock`
/// and candidate pre-sorting when physical `/dev/kfd` silicon is not attached.
#[allow(clippy::too_many_arguments)]
pub fn estimate_tile_config_latency_ns(
    cfg: &TileConfig,
    isa: IsaTarget,
    cu_count: u32,
    lds_bytes_per_cu: u32,
    dtype: TuneDtype,
    m: u32,
    n: u32,
    k: u32,
) -> u64 {
    let cu = u64::from(cu_count.max(1));
    let base_tiles = u64::from(m.div_ceil(cfg.bm).max(1))
        .saturating_mul(u64::from(n.div_ceil(cfg.bn).max(1)));
    let split_k = match cfg.grid_policy {
        TileGridPolicy::SplitK(sk) => u64::from(sk.max(1)),
        TileGridPolicy::StreamK => {
            if base_tiles < cu {
                (cu / base_tiles).clamp(1, 8)
            } else {
                1
            }
        }
        TileGridPolicy::PersistStreamK => {
            if matches!(
                cfg.strategy,
                TileStrategyKind::AsmPersistSk128x64 | TileStrategyKind::AsmPersistSk256x256
            ) {
                1
            } else {
                (cu / base_tiles.max(1)).clamp(1, 8)
            }
        }
        TileGridPolicy::DataParallel | TileGridPolicy::XcdRemap(_) => 1,
    };
    let total_wgs = base_tiles.saturating_mul(split_k);
    let req_lds = cfg.required_lds_bytes().max(1);
    let wgs_per_cu_lds = (lds_bytes_per_cu / req_lds).clamp(1, 2);
    let wgs_per_cu = if cfg.threads() > 256 && req_lds > lds_bytes_per_cu / 2 {
        1
    } else {
        u64::from(wgs_per_cu_lds)
    };
    // Effective padded compute work accounting for wave quantization across CUs
    // without penalizing 1-wave kernels when `wgs_per_cu >= 2`.
    let k_padded = u64::from(k.div_ceil(cfg.bk).max(1)).saturating_mul(u64::from(cfg.bk));
    let quantized_tile_ops = if matches!(
        cfg.strategy,
        TileStrategyKind::AsmPersistSk128x64 | TileStrategyKind::AsmPersistSk256x256
    ) {
        base_tiles
            .saturating_mul(u64::from(cfg.bm))
            .saturating_mul(u64::from(cfg.bn))
            .saturating_mul(k_padded)
            .saturating_mul(2)
    } else {
        total_wgs
            .div_ceil(cu)
            .saturating_mul(cu)
            .saturating_mul(u64::from(cfg.bm))
            .saturating_mul(u64::from(cfg.bn))
            .saturating_mul(k_padded.div_ceil(split_k))
            .saturating_mul(2)
    };

    // Per-CU peak FP16/BF16 matrix-core GFLOP/s baseline (doubled for native FP8).
    let base_gflops_per_cu: u64 = match isa {
        IsaTarget::Gfx950 => 6800,
        IsaTarget::Gfx942 => 4200,
        IsaTarget::Gfx90a => 1700,
        IsaTarget::Gfx908 => 1500,
        IsaTarget::Gfx1201 | IsaTarget::Gfx1200 => 2350,
        IsaTarget::Gfx1151 | IsaTarget::Gfx1150 => 1450,
        IsaTarget::Gfx1100 | IsaTarget::Gfx1101 | IsaTarget::Gfx1102 | IsaTarget::Gfx1103 => 1280,
        IsaTarget::Gfx1030 => 320,
    };
    let dtype_mult = if dtype.is_fp8() && tile_fp8_native_supported(isa) {
        2u64
    } else {
        1u64
    };

    // Efficiency factor (permille, 1000 = 100%) reflecting microkernel schedule & tile reuse.
    let mut eff_permille: u64 = match cfg.strategy {
        TileStrategyKind::Asm256x256 => 920,
        TileStrategyKind::Asm256x224 => 935,
        TileStrategyKind::Asm256x128 => 880,
        TileStrategyKind::Asm128x128 => 835,
        TileStrategyKind::Asm128x64 => 800,
        TileStrategyKind::Asm64x64 => 740,
        TileStrategyKind::Skinny32x64 => 815,
        TileStrategyKind::Skinny32x128 => 835,
        TileStrategyKind::Skinny128x32 => 835,
        TileStrategyKind::Db64x64 => 845,
        TileStrategyKind::AsmPersistSk128x64 => 885,
        TileStrategyKind::AsmPersistSk256x256 => 960,
        TileStrategyKind::Db128x112 => 905,
        TileStrategyKind::Db256x160 => 915,
        TileStrategyKind::Db128x96 => 895,
        TileStrategyKind::Db128x128Fp8 => 920,
        TileStrategyKind::Swar256x256Fp8 => 940,
        TileStrategyKind::Swar256x224Fp8 => 950,
        TileStrategyKind::Cdna4Pp256x256 => 955,
        TileStrategyKind::Tile256 => 640,
        TileStrategyKind::PersistStreamK => 610,
        TileStrategyKind::Skinny128x64 => 600,
        TileStrategyKind::Skinny64x64 => 560,
        TileStrategyKind::StreamK => 590,
        TileStrategyKind::Tile128Db => 760,
        TileStrategyKind::Tile128 => 620,
        TileStrategyKind::Tile64 => 480,
        TileStrategyKind::CustomTileSpec => 520,
    };
    // Software pipelining bonus on deep-LDS configs; penalize 2-barrier single-buffered schedules.
    if cfg.lds_stages == 1 {
        eff_permille = eff_permille.saturating_sub(35);
    } else if cfg.lds_stages == 2 {
        eff_permille += 45;
    } else if cfg.lds_stages >= 3 {
        eff_permille += 35;
    }
    if matches!(cfg.grid_policy, TileGridPolicy::XcdRemap(_)) {
        eff_permille += 20;
    }
    if wgs_per_cu >= 2 && total_wgs > cu {
        eff_permille += 15;
    }
    // Penalize severe tile boundary waste when M or N is much smaller than BM or BN.
    if m < cfg.bm {
        eff_permille = eff_permille.saturating_mul(u64::from(m.max(16))) / u64::from(cfg.bm);
    }
    if n < cfg.bn {
        eff_permille = eff_permille.saturating_mul(u64::from(n.max(16))) / u64::from(cfg.bn);
    }
    eff_permille = eff_permille.max(80);

    let peak_gflops = cu
        .saturating_mul(base_gflops_per_cu)
        .saturating_mul(dtype_mult)
        .saturating_mul(eff_permille)
        / 1000;
    let compute_ns = quantized_tile_ops / peak_gflops.max(1);
    let launch_and_reduce_ns = if split_k > 1 { 4_500 } else { 1_800 };
    compute_ns.saturating_add(launch_and_reduce_ns).max(1)
}

/// Parses `hsaco` and verifies that every exported kernel has zero VGPR/AGPR scratch spilling
/// (`private_segment_fixed_size == 0`) and fits within `lds_bytes_per_cu`
/// (`group_segment_fixed_size <= lds_bytes_per_cu`), checking both MsgPack `.note` metadata
/// and `.rodata` 64-byte [`amda_elf::AmdhsaKernelDescriptor`] entries.
pub fn verify_hsaco_zero_spill_with_lds_limit(
    hsaco: &[u8],
    lds_bytes_per_cu: u32,
) -> Result<(), String> {
    let image = parse_hsaco(hsaco).map_err(|e| format!("failed to parse HSACO ELF64: {e}"))?;
    if !image.has_machine_code() {
        return Err("HSACO image contains empty .text (no executable machine code)".to_owned());
    }
    if image.kernels.is_empty() {
        return Err("HSACO image exports 0 kernel metadata entries".to_owned());
    }
    for meta in &image.kernels {
        if meta.private_segment_fixed_size != 0 {
            return Err(format!(
                "kernel '{}' spilled to scratch (metadata private_segment_fixed_size = {} B)",
                meta.name, meta.private_segment_fixed_size
            ));
        }
        if meta.group_segment_fixed_size > lds_bytes_per_cu {
            return Err(format!(
                "kernel '{}' LDS {} B exceeds CU limit {} B",
                meta.name, meta.group_segment_fixed_size, lds_bytes_per_cu
            ));
        }
    }
    for (idx, kd) in image.kernel_descriptors.iter().enumerate() {
        let kname = image
            .kernels
            .get(idx)
            .map_or("<descriptor>", |m| m.name.as_str());
        if kd.private_segment_fixed_size != 0 {
            return Err(format!(
                "kernel '{}' spilled to scratch (.rodata descriptor private_segment_fixed_size = {} B)",
                kname, kd.private_segment_fixed_size
            ));
        }
        if kd.group_segment_fixed_size > lds_bytes_per_cu {
            return Err(format!(
                "kernel '{}' .rodata descriptor LDS {} B exceeds CU limit {} B",
                kname, kd.group_segment_fixed_size, lds_bytes_per_cu
            ));
        }
    }
    Ok(())
}

/// Parses `hsaco` via [`amda_elf::parse_hsaco`] and rejects any kernel whose
/// `private_segment_fixed_size != 0` or `group_segment_fixed_size > isa_lds_bytes_per_cu(image.isa)`.
pub fn verify_hsaco_zero_spill(hsaco: &[u8]) -> Result<(), String> {
    let image = parse_hsaco(hsaco).map_err(|e| format!("failed to parse HSACO ELF64: {e}"))?;
    let lds_limit = isa_lds_bytes_per_cu(image.isa);
    verify_hsaco_zero_spill_with_lds_limit(hsaco, lds_limit)
}

/// Lookup key for persistent `# amda-tune-v1` per-SKU tuning tables.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TuningKey {
    pub isa: String,
    pub cu_count: u32,
    pub dtype: TuneDtype,
    pub trans_a: u32,
    pub trans_b: u32,
    pub m_bucket: u32,
    pub n: u32,
    pub k: u32,
}

impl TuningKey {
    /// Creates a [`TuningKey`], automatically bucketing `m` via [`canonical_m_bucket`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        isa: impl Into<String>,
        cu_count: u32,
        dtype: TuneDtype,
        trans_a: u32,
        trans_b: u32,
        m: u32,
        n: u32,
        k: u32,
    ) -> Self {
        Self {
            isa: isa.into(),
            cu_count,
            dtype,
            trans_a,
            trans_b,
            m_bucket: canonical_m_bucket(m),
            n,
            k,
        }
    }
}

/// Single persisted autotuning winner row in a `# amda-tune-v1` `.tsv` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuningRecord {
    pub key: TuningKey,
    pub config: TileConfig,
    pub median_ns: u64,
}

/// Returns the canonical filename `<isa>_<cu>cu_v1.tsv` for an `(isa, cu_count)` SKU table.
pub fn tuning_table_filename(isa_str: &str, cu_count: u32) -> String {
    format!("{isa_str}_{cu_count}cu_v1.tsv")
}

/// Returns `<cache_dir>/tune/<isa>_<cu>cu_v1.tsv`.
pub fn default_tuning_table_path(cache_dir: &Path, isa_str: &str, cu_count: u32) -> PathBuf {
    cache_dir
        .join("tune")
        .join(tuning_table_filename(isa_str, cu_count))
}

/// Formats `records` deterministically into `# amda-tune-v1` TSV text (sorted by [`TuningKey`]).
pub fn format_tuning_tsv(records: &[TuningRecord]) -> String {
    let mut sorted: Vec<&TuningRecord> = records.iter().collect();
    sorted.sort_by(|a, b| a.key.cmp(&b.key));

    let mut out = String::with_capacity(160 + sorted.len() * 96);
    out.push_str(TUNE_TSV_HEADER);
    out.push('\n');
    out.push_str(TUNE_TSV_COLUMNS_COMMENT);
    out.push('\n');
    for rec in sorted {
        let k = &rec.key;
        let c = &rec.config;
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            k.isa,
            k.cu_count,
            k.dtype.as_str(),
            k.trans_a,
            k.trans_b,
            canonical_m_bucket(k.m_bucket),
            k.n,
            k.k,
            c.strategy.as_str(),
            c.bm,
            c.bn,
            c.bk,
            c.waves_m,
            c.waves_n,
            c.wave_size,
            c.lds_stages,
            c.lds_pad_elems,
            c.grid_policy.format_tag(),
            rec.median_ns,
        );
    }
    out
}

/// Parses a `# amda-tune-v1` TSV document into [`TuningRecord`]s.
pub fn parse_tuning_tsv(contents: &str) -> Result<Vec<TuningRecord>, String> {
    let mut saw_header = false;
    let mut out = Vec::new();

    for (line_idx, raw_line) in contents.lines().enumerate() {
        let line_no = line_idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !saw_header {
            if trimmed == TUNE_TSV_HEADER {
                saw_header = true;
                continue;
            }
            return Err(format!(
                "line {line_no}: expected '{TUNE_TSV_HEADER}' header, found '{trimmed}'"
            ));
        }
        if trimmed.starts_with('#') {
            continue;
        }

        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() != 19 {
            return Err(format!(
                "line {line_no}: expected 19 tab-separated columns, found {}",
                cols.len()
            ));
        }
        let isa = cols[0].trim();
        if isa.is_empty() {
            return Err(format!("line {line_no}: empty isa column"));
        }
        let parse_u32 = |idx: usize, label: &str| -> Result<u32, String> {
            cols[idx]
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("line {line_no}: invalid {label} '{}'", cols[idx]))
        };
        let parse_u8 = |idx: usize, label: &str| -> Result<u8, String> {
            cols[idx]
                .trim()
                .parse::<u8>()
                .map_err(|_| format!("line {line_no}: invalid {label} '{}'", cols[idx]))
        };

        let cu_count = parse_u32(1, "cu")?;
        let dtype = TuneDtype::parse(cols[2])
            .ok_or_else(|| format!("line {line_no}: unknown dtype '{}'", cols[2]))?;
        let trans_a = parse_u32(3, "ta")?;
        let trans_b = parse_u32(4, "tb")?;
        let m_bucket = canonical_m_bucket(parse_u32(5, "m_bucket")?);
        let n = parse_u32(6, "n")?;
        let k = parse_u32(7, "k")?;
        let strategy = TileStrategyKind::from_tag(cols[8])
            .ok_or_else(|| format!("line {line_no}: unknown strategy '{}'", cols[8]))?;
        let bm = parse_u32(9, "bm")?;
        let bn = parse_u32(10, "bn")?;
        let bk = parse_u32(11, "bk")?;
        let waves_m = parse_u8(12, "waves_m")?;
        let waves_n = parse_u8(13, "waves_n")?;
        let wave_size = parse_u8(14, "wave_size")?;
        let lds_stages = parse_u8(15, "lds_stages")?;
        let lds_pad_elems = parse_u8(16, "lds_pad")?;
        let grid_policy = TileGridPolicy::from_tag(cols[17])
            .ok_or_else(|| format!("line {line_no}: invalid grid_policy '{}'", cols[17]))?;
        let median_ns = cols[18]
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("line {line_no}: invalid median_ns '{}'", cols[18]))?;

        let elem_bytes = dtype.lds_stage_elem_bytes(strategy);
        let config = TileConfig::new(
            strategy,
            bm,
            bn,
            bk,
            waves_m,
            waves_n,
            wave_size,
            lds_stages,
            lds_pad_elems,
            grid_policy,
            elem_bytes,
        );
        out.push(TuningRecord {
            key: TuningKey {
                isa: isa.to_owned(),
                cu_count,
                dtype,
                trans_a,
                trans_b,
                m_bucket,
                n,
                k,
            },
            config,
            median_ns,
        });
    }

    if !saw_header {
        return Err(format!("empty tuning TSV: missing '{TUNE_TSV_HEADER}' header"));
    }
    Ok(out)
}

/// Configuration for bounded hardware-timed beam search over [`TileConfig`] candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeamSearchConfig {
    pub beam_width: usize,
    pub max_depth: usize,
    pub max_evals: usize,
}

impl Default for BeamSearchConfig {
    fn default() -> Self {
        Self {
            beam_width: 4,
            max_depth: 2,
            max_evals: 10,
        }
    }
}

/// Output summary returned by [`beam_search_tile_configs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BeamSearchResult {
    pub best_config: TileConfig,
    pub best_median_ns: u64,
    pub evals_used: usize,
}

/// Generates local neighborhood mutations (Split-K grid policy tweaks and XCD remap toggles)
/// around `cfg`, retaining only hardware-feasible configs.
pub fn tile_config_neighbors(
    cfg: &TileConfig,
    isa: IsaTarget,
    cu_count: u32,
    lds_bytes_per_cu: u32,
    m: u32,
    n: u32,
    k: u32,
) -> Vec<TileConfig> {
    let mut out = Vec::new();
    let n_tiles = m.div_ceil(cfg.bm).saturating_mul(n.div_ceil(cfg.bn)).max(1);
    if cfg.strategy.is_asm()
        && !matches!(
            cfg.strategy,
            TileStrategyKind::AsmPersistSk128x64 | TileStrategyKind::AsmPersistSk256x256
        )
        && k >= cfg.bk.saturating_mul(4)
    {
        for sk in [1u8, 2, 4, 8] {
            if sk > 1 && !split_k_fits_single_pass_ws(n_tiles, cfg.bm, cfg.bn, sk) {
                continue;
            }
            let gp = if sk == 1 {
                if matches!(isa, IsaTarget::Gfx942 | IsaTarget::Gfx950)
                    && cu_count >= 64
                    && n_tiles >= 64
                {
                    TileGridPolicy::XcdRemap(8)
                } else {
                    TileGridPolicy::DataParallel
                }
            } else {
                TileGridPolicy::SplitK(sk)
            };
            if gp == cfg.grid_policy {
                continue;
            }
            let mut next = *cfg;
            next.grid_policy = gp;
            if is_tile_config_feasible(&next, isa, cu_count, lds_bytes_per_cu).is_ok()
                && !out.contains(&next)
            {
                out.push(next);
            }
        }
    }
    out
}

/// Runs bounded hardware-timed beam search over `candidates`, pre-ranked by
/// [`estimate_tile_config_latency_ns`], expanding [`tile_config_neighbors`] up to
/// `search_cfg.max_depth` rounds without exceeding `search_cfg.max_evals` calls to `eval_fn`.
#[allow(clippy::too_many_arguments)]
pub fn beam_search_tile_configs<F>(
    candidates: &[TileConfig],
    isa: IsaTarget,
    cu_count: u32,
    lds_bytes_per_cu: u32,
    dtype: TuneDtype,
    m: u32,
    n: u32,
    k: u32,
    search_cfg: BeamSearchConfig,
    mut eval_fn: F,
) -> Option<BeamSearchResult>
where
    F: FnMut(&TileConfig) -> Option<u64>,
{
    if candidates.is_empty() || search_cfg.beam_width == 0 || search_cfg.max_evals == 0 {
        return None;
    }
    let mut ranked: Vec<TileConfig> = candidates.to_vec();
    ranked.sort_by_key(|c| {
        estimate_tile_config_latency_ns(c, isa, cu_count, lds_bytes_per_cu, dtype, m, n, k)
    });
    ranked.dedup();

    let mut visited: Vec<TileConfig> = Vec::with_capacity(search_cfg.max_evals);
    let mut beam: Vec<(TileConfig, u64)> = Vec::new();
    let mut evals_used = 0usize;
    let mut best: Option<(TileConfig, u64)> = None;

    let mut eval_batch = |batch: Vec<TileConfig>,
                          visited: &mut Vec<TileConfig>,
                          evals_used: &mut usize,
                          best: &mut Option<(TileConfig, u64)>|
     -> Vec<(TileConfig, u64)> {
        let mut scored = Vec::new();
        for cfg in batch {
            if *evals_used >= search_cfg.max_evals {
                break;
            }
            if visited.contains(&cfg) {
                continue;
            }
            visited.push(cfg);
            *evals_used += 1;
            if let Some(ns) = eval_fn(&cfg) {
                if best.is_none_or(|(_, b_ns)| ns < b_ns) {
                    *best = Some((cfg, ns));
                }
                scored.push((cfg, ns));
            }
        }
        scored
    };

    let seed_count = search_cfg.beam_width.min(ranked.len());
    for cfg in ranked {
        if beam.len() >= seed_count || evals_used >= search_cfg.max_evals {
            break;
        }
        beam.extend(eval_batch(vec![cfg], &mut visited, &mut evals_used, &mut best));
    }
    beam.sort_by_key(|&(_, ns)| ns);
    beam.truncate(search_cfg.beam_width);

    for _depth in 0..search_cfg.max_depth {
        if evals_used >= search_cfg.max_evals || beam.is_empty() {
            break;
        }
        let mut next_frontier = Vec::new();
        for (parent, _) in &beam {
            for nb in tile_config_neighbors(parent, isa, cu_count, lds_bytes_per_cu, m, n, k) {
                if !visited.contains(&nb) && !next_frontier.contains(&nb) {
                    next_frontier.push(nb);
                }
            }
        }
        if next_frontier.is_empty() {
            break;
        }
        next_frontier.sort_by_key(|c| {
            estimate_tile_config_latency_ns(c, isa, cu_count, lds_bytes_per_cu, dtype, m, n, k)
        });
        let scored = eval_batch(next_frontier, &mut visited, &mut evals_used, &mut best);
        beam.extend(scored);
        beam.sort_by_key(|&(_, ns)| ns);
        beam.truncate(search_cfg.beam_width);
    }

    best.map(|(best_config, best_median_ns)| BeamSearchResult {
        best_config,
        best_median_ns,
        evals_used,
    })
}

/// Atomically writes `records` to `path` via [`crate::cache::write_bytes_atomic`].
pub fn write_tuning_table_atomic(path: &Path, records: &[TuningRecord]) -> Result<(), CompileError> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            CompileError::CacheIo(format!("invalid tuning table output path '{}'", path.display()))
        })?;
    let tsv = format_tuning_tsv(records);
    write_bytes_atomic(dir, file_name, tsv.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_elf::{build_hsaco_with_rodata, AmdhsaKernelDescriptor, KernelMetadata};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn canonical_m_bucket_covers_decode_ragged_prefill_and_large_powers() {
        assert_eq!(canonical_m_bucket(0), 1);
        assert_eq!(canonical_m_bucket(1), 1);
        assert_eq!(canonical_m_bucket(2), 2);
        assert_eq!(canonical_m_bucket(3), 4);
        assert_eq!(canonical_m_bucket(5), 8);
        assert_eq!(canonical_m_bucket(15), 16);
        assert_eq!(canonical_m_bucket(31), 32);
        assert_eq!(canonical_m_bucket(64), 64);
        assert_eq!(canonical_m_bucket(65), 128);
        assert_eq!(canonical_m_bucket(129), 256);
        assert_eq!(canonical_m_bucket(500), 512);
        assert_eq!(canonical_m_bucket(1024), 1024);
        assert_eq!(canonical_m_bucket(1200), 1536);
        assert_eq!(canonical_m_bucket(1536), 1536);
        assert_eq!(canonical_m_bucket(1800), 2048);
        assert_eq!(canonical_m_bucket(2500), 3072);
        assert_eq!(canonical_m_bucket(3584), 4096);
        assert_eq!(canonical_m_bucket(4096), 4096);
        assert_eq!(canonical_m_bucket(8192), 8192);
        assert_eq!(canonical_m_bucket(14336), 16384);
        assert_eq!(canonical_m_bucket(18944), 32768);
        assert_eq!(canonical_m_bucket(u32::MAX), 1 << 31);
    }

    #[test]
    fn feasibility_prunes_lds_threads_wave_size_and_isa_capabilities() {
        // 2-stage 256x256 BK=64 FP16 = 128 KiB (131,072 B): valid on gfx950 (160 KiB), pruned on gfx942 (64 KiB).
        let db_256 = TileConfig::new(
            TileStrategyKind::Asm256x256,
            256,
            256,
            64,
            4,
            2,
            64,
            2,
            0,
            TileGridPolicy::XcdRemap(8),
            2,
        );
        assert_eq!(db_256.required_lds_bytes(), 131_072);
        assert_eq!(
            is_tile_config_feasible(&db_256, IsaTarget::Gfx950, 256, 163_840),
            Ok(())
        );
        assert_eq!(
            is_tile_config_feasible(&db_256, IsaTarget::Gfx942, 304, 65_536),
            Err(TilePruneReason::LdsExceeded {
                required: 131_072,
                limit: 65_536,
            })
        );

        // 3-stage 256x128 BK=64 FP16 = 144 KiB (147,456 B): valid on gfx950 (160 KiB), pruned on gfx942.
        let tb_256x128 = TileConfig::new(
            TileStrategyKind::Asm256x128,
            256,
            128,
            64,
            4,
            2,
            64,
            3,
            0,
            TileGridPolicy::DataParallel,
            2,
        );
        assert_eq!(tb_256x128.required_lds_bytes(), 147_456);
        assert_eq!(
            is_tile_config_feasible(&tb_256x128, IsaTarget::Gfx950, 256, 163_840),
            Ok(())
        );

        // 3-stage 256x256 BK=64 FP16 = 192 KiB (196,608 B): pruned even on gfx950.
        let over_950 = TileConfig::new(
            TileStrategyKind::Asm256x256,
            256,
            256,
            64,
            4,
            2,
            64,
            3,
            0,
            TileGridPolicy::DataParallel,
            2,
        );
        assert!(matches!(
            is_tile_config_feasible(&over_950, IsaTarget::Gfx950, 256, 163_840),
            Err(TilePruneReason::LdsExceeded { .. })
        ));

        // Thread count > 1024 must be rejected.
        let too_wide = TileConfig::new(
            TileStrategyKind::Tile128,
            128,
            128,
            32,
            8,
            4,
            64,
            2,
            4,
            TileGridPolicy::DataParallel,
            2,
        );
        assert_eq!(
            is_tile_config_feasible(&too_wide, IsaTarget::Gfx942, 304, 65_536),
            Err(TilePruneReason::TooManyThreads { threads: 2048 })
        );

        // Wave64 rejected on RDNA4 gfx1201; Wave32 Tile128 accepted on gfx1201.
        assert_eq!(
            is_tile_config_feasible(&db_256, IsaTarget::Gfx1201, 64, 65_536),
            Err(TilePruneReason::InvalidWaveSize {
                got: 64,
                expected: 32,
            })
        );
        let rdna_128 = TileConfig::new(
            TileStrategyKind::Tile128,
            128,
            128,
            32,
            4,
            2,
            32,
            2,
            4,
            TileGridPolicy::DataParallel,
            2,
        );
        assert_eq!(rdna_128.required_lds_bytes(), 36_864);
        assert_eq!(
            is_tile_config_feasible(&rdna_128, IsaTarget::Gfx1201, 64, 65_536),
            Ok(())
        );
        assert_eq!(
            is_tile_config_feasible(&rdna_128, IsaTarget::Gfx1030, 80, 65_536),
            Err(TilePruneReason::NoMatrixCores(IsaTarget::Gfx1030))
        );
    }

    #[test]
    fn enumerate_feasible_configs_differentiates_skus() {
        let (c950, p950) = enumerate_candidate_tile_configs_with_stats(
            IsaTarget::Gfx950,
            256,
            163_840,
            TuneDtype::Bf16,
            4096,
            4096,
            4096,
        );
        let (c942, p942) = enumerate_candidate_tile_configs_with_stats(
            IsaTarget::Gfx942,
            304,
            65_536,
            TuneDtype::Bf16,
            4096,
            4096,
            4096,
        );
        let (c1201, p1201) = enumerate_candidate_tile_configs_with_stats(
            IsaTarget::Gfx1201,
            64,
            65_536,
            TuneDtype::F16,
            4096,
            4096,
            4096,
        );
        let (c1030, p1030) = enumerate_candidate_tile_configs_with_stats(
            IsaTarget::Gfx1030,
            80,
            65_536,
            TuneDtype::F16,
            4096,
            4096,
            4096,
        );

        assert!(c950.len() > c942.len(), "gfx950 160 KiB LDS must admit deeper 2/3-stage configs");
        assert!(p942 > p950, "gfx942 64 KiB LDS must prune >64 KiB multi-stage configs");
        assert!(c950.iter().any(|c| c.required_lds_bytes() == 131_072));
        assert!(c950.iter().any(|c| c.required_lds_bytes() == 147_456));
        assert!(c942.iter().all(|c| c.required_lds_bytes() <= 65_536));
        assert!(!c1201.is_empty());
        assert!(p1201 > 0);
        assert!(c1201.iter().all(|c| c.wave_size == 32 && !c.strategy.is_asm()));
        assert!(c1201
            .iter()
            .any(|c| c.strategy == TileStrategyKind::Tile128Db && c.required_lds_bytes() == 32_768));
        assert!(c1201.iter().any(|c| {
            c.strategy == TileStrategyKind::Skinny128x64
                && c.required_lds_bytes() == 24_576
                && c.kernel_symbol_for_dtype(TuneDtype::F16).as_deref()
                    == Some(TILE_SKINNY_128X64_F16)
        }));
        let (c1201_fp8, _) = enumerate_candidate_tile_configs_with_stats(
            IsaTarget::Gfx1201,
            64,
            65_536,
            TuneDtype::Fp8E4m3,
            4096,
            4096,
            4096,
        );
        assert!(c1201_fp8.iter().any(|c| {
            c.strategy == TileStrategyKind::Tile128Db
                && c.required_lds_bytes() == 32_768
                && c.kernel_symbol_for_dtype(TuneDtype::Fp8E4m3).as_deref()
                    == Some("amda_tile128_db_gemm_lt_e4m3_e4m3")
        }));
        assert!(!c950.iter().any(|c| c.strategy == TileStrategyKind::Tile128Db));
        assert!(!c942.iter().any(|c| c.strategy == TileStrategyKind::Tile128Db));
        assert!(c1030.is_empty());
        assert!(p1030 > 0);
    }

    #[test]
    fn verify_hsaco_zero_spill_accepts_embedded_aot_and_rejects_spill_or_lds_overflow() {
        let comp = crate::Compiler::with_cache_dir(None);
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1151,
            IsaTarget::Gfx1100,
        ] {
            if let Ok(art) = comp.compile_tile_gemm_module(target) {
                verify_hsaco_zero_spill(&art.hsaco)
                    .unwrap_or_else(|e| panic!("{target} embedded tile HSACO must have zero spill: {e}"));
            }
        }

        // Synthetic spilled descriptor (`private_segment_fixed_size = 16`) must be rejected.
        let meta = KernelMetadata {
            name: "spilled_gemm".to_owned(),
            symbol: "spilled_gemm.kd".to_owned(),
            kernarg_segment_size: 96,
            group_segment_fixed_size: 32_768,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: Vec::new(),
        };
        let mut kd = AmdhsaKernelDescriptor::new(IsaTarget::Gfx942, 64, 32, 32_768, 96, 0);
        kd.private_segment_fixed_size = 16;
        let spilled_hsaco = build_hsaco_with_rodata(
            IsaTarget::Gfx942,
            std::slice::from_ref(&meta),
            Some(&kd.to_bytes()),
            &[0x00, 0x00, 0x81, 0xBF, 0x00, 0x00, 0x80, 0xBF],
            None,
        );
        let err = verify_hsaco_zero_spill(&spilled_hsaco).unwrap_err();
        assert!(err.contains("spilled to scratch"));

        // 128 KiB LDS must fail on gfx942 (64 KiB) and pass on gfx950 (160 KiB).
        let kd_128k_942 = AmdhsaKernelDescriptor::new(IsaTarget::Gfx942, 64, 32, 131_072, 96, 0);
        let over_lds_942 = build_hsaco_with_rodata(
            IsaTarget::Gfx942,
            std::slice::from_ref(&meta),
            Some(&kd_128k_942.to_bytes()),
            &[0x00, 0x00, 0x81, 0xBF, 0x00, 0x00, 0x80, 0xBF],
            None,
        );
        assert!(verify_hsaco_zero_spill(&over_lds_942).unwrap_err().contains("exceeds CU limit"));

        let mut meta_950 = meta;
        meta_950.group_segment_fixed_size = 131_072;
        let kd_128k_950 = AmdhsaKernelDescriptor::new(IsaTarget::Gfx950, 64, 32, 131_072, 96, 0);
        let ok_lds_950 = build_hsaco_with_rodata(
            IsaTarget::Gfx950,
            &[meta_950],
            Some(&kd_128k_950.to_bytes()),
            &[0x00, 0x00, 0x81, 0xBF, 0x00, 0x00, 0x80, 0xBF],
            None,
        );
        verify_hsaco_zero_spill(&ok_lds_950).expect("128 KiB LDS fits gfx950 160 KiB/CU");
    }

    #[test]
    fn tuning_tsv_roundtrip_and_atomic_write() {
        let recs = vec![
            TuningRecord {
                key: TuningKey::new("gfx950", 256, TuneDtype::Bf16, 1, 0, 4096, 4096, 4096),
                config: TileConfig::new(
                    TileStrategyKind::Asm256x256,
                    256,
                    256,
                    64,
                    4,
                    2,
                    64,
                    2,
                    0,
                    TileGridPolicy::XcdRemap(8),
                    2,
                ),
                median_ns: 94_250,
            },
            TuningRecord {
                key: TuningKey::new("gfx1201", 64, TuneDtype::F16, 1, 0, 500, 4096, 4096),
                config: TileConfig::new(
                    TileStrategyKind::Tile128,
                    128,
                    128,
                    32,
                    4,
                    2,
                    32,
                    2,
                    4,
                    TileGridPolicy::DataParallel,
                    2,
                ),
                median_ns: 215_000,
            },
        ];

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!(
            "amda_tile_tuner_test_{}_{nanos}",
            std::process::id()
        ));
        let path = default_tuning_table_path(&tmp_dir, "gfx950", 256);
        assert!(path.ends_with("tune/gfx950_256cu_v1.tsv"));

        write_tuning_table_atomic(&path, &recs).expect("atomic TSV write");
        let text = std::fs::read_to_string(&path).expect("read TSV");
        assert!(text.starts_with("# amda-tune-v1\n"));
        let parsed = parse_tuning_tsv(&text).expect("parse TSV");
        assert_eq!(parsed.len(), 2);
        // Sorted deterministically: gfx1201 before gfx950, with m=500 bucketed to 512.
        assert_eq!(parsed[0].key.isa, "gfx1201");
        assert_eq!(parsed[0].key.m_bucket, 512);
        assert_eq!(parsed[0].config, recs[1].config);
        assert_eq!(parsed[1], recs[0]);

        assert!(parse_tuning_tsv("not-a-header\n").is_err());
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn beam_search_respects_budget_discovers_splitk_and_handles_failures() {
        let base = TileConfig::new(
            TileStrategyKind::Db64x64,
            64,
            64,
            64,
            2,
            2,
            64,
            2,
            0,
            TileGridPolicy::DataParallel,
            2,
        );
        let alt = TileConfig::new(
            TileStrategyKind::Skinny32x128,
            32,
            128,
            64,
            1,
            4,
            64,
            2,
            0,
            TileGridPolicy::DataParallel,
            2,
        );
        let res = beam_search_tile_configs(
            &[base, alt],
            IsaTarget::Gfx942,
            304,
            65_536,
            TuneDtype::Bf16,
            32,
            4096,
            4096,
            BeamSearchConfig {
                beam_width: 2,
                max_depth: 1,
                max_evals: 6,
            },
            |cfg| {
                if cfg.strategy == TileStrategyKind::Db64x64 {
                    return None; // Simulate parity/launch failure.
                }
                match cfg.grid_policy {
                    TileGridPolicy::SplitK(4) => Some(12_000),
                    TileGridPolicy::SplitK(2) => Some(18_000),
                    _ => Some(25_000),
                }
            },
        )
        .expect("beam search should find a valid SplitK neighbor");
        assert_eq!(res.best_config.strategy, TileStrategyKind::Skinny32x128);
        assert_eq!(res.best_config.grid_policy, TileGridPolicy::SplitK(4));
        assert_eq!(res.best_median_ns, 12_000);
        assert!(res.evals_used <= 6);
    }

    #[test]
    fn fp8_4096_uses_bk128_prunes_oversized_splitk_and_seeds_asm_256x256() {
        let cands = enumerate_feasible_tile_configs(
            IsaTarget::Gfx942,
            304,
            65_536,
            TuneDtype::Fp8E4m3,
            4096,
            4096,
            4096,
        );
        let asm256 = cands
            .iter()
            .find(|c| {
                c.strategy == TileStrategyKind::Asm256x256
                    && c.grid_policy == TileGridPolicy::XcdRemap(8)
            })
            .expect("expected Asm256x256 XcdRemap(8) candidate for gfx942 e4m3 4096^3");
        assert_eq!(asm256.bk, 128);
        assert_eq!(asm256.required_lds_bytes(), 65_536);

        for c in &cands {
            if matches!(
                c.strategy,
                TileStrategyKind::Asm256x256
                    | TileStrategyKind::Asm128x128
                    | TileStrategyKind::AsmPersistSk256x256
                    | TileStrategyKind::Db128x128Fp8
                    | TileStrategyKind::Swar256x256Fp8
                    | TileStrategyKind::Swar256x224Fp8
            ) {
                assert!(
                    !matches!(c.grid_policy, TileGridPolicy::SplitK(sk) if sk > 1),
                    "unexpected oversized SplitK candidate: {c:?}"
                );
                for nb in tile_config_neighbors(c, IsaTarget::Gfx942, 304, 65_536, 4096, 4096, 4096)
                {
                    assert!(
                        !matches!(nb.grid_policy, TileGridPolicy::SplitK(sk) if sk > 1),
                        "unexpected oversized SplitK neighbor: {nb:?}"
                    );
                }
            }
        }

        let mut seen = Vec::new();
        let res = beam_search_tile_configs(
            &cands,
            IsaTarget::Gfx942,
            304,
            65_536,
            TuneDtype::Fp8E4m3,
            4096,
            4096,
            4096,
            BeamSearchConfig {
                beam_width: 4,
                max_depth: 0,
                max_evals: 4,
            },
            |cfg| {
                seen.push(*cfg);
                Some(200_000)
            },
        )
        .expect("beam search should return winner");
        assert_eq!(res.evals_used, 4);
        assert!(
            seen.iter().any(|c| {
                (matches!(
                    c.strategy,
                    TileStrategyKind::Swar256x256Fp8 | TileStrategyKind::Asm256x256
                ) && c.grid_policy == TileGridPolicy::XcdRemap(8))
                    || (c.strategy == TileStrategyKind::AsmPersistSk256x256
                        && c.grid_policy == TileGridPolicy::PersistStreamK)
            }),
            "expected AsmPersistSk256x256 PersistStreamK or Swar256x256Fp8/Asm256x256 XcdRemap(8) in top-4 initial seeds, got: {seen:?}"
        );
        assert!(
            seen.iter().any(|c| {
                c.strategy == TileStrategyKind::Swar256x224Fp8
                    && c.grid_policy == TileGridPolicy::XcdRemap(8)
            }),
            "expected Swar256x224Fp8 XcdRemap(8) in top-4 initial seeds, got: {seen:?}"
        );
    }

    #[test]
    fn beam_search_backfills_seeds_when_top_ranked_fail() {
        let cands = enumerate_feasible_tile_configs(
            IsaTarget::Gfx942,
            304,
            65_536,
            TuneDtype::F16,
            4096,
            4096,
            4096,
        );
        let mut evaluated = 0usize;
        let res = beam_search_tile_configs(
            &cands,
            IsaTarget::Gfx942,
            304,
            65_536,
            TuneDtype::F16,
            4096,
            4096,
            4096,
            BeamSearchConfig {
                beam_width: 2,
                max_depth: 0,
                max_evals: 6,
            },
            |_| {
                evaluated += 1;
                if evaluated <= 2 {
                    None
                } else {
                    Some(100_000 + evaluated as u64)
                }
            },
        )
        .expect("beam search should backfill past failed seeds");
        assert_eq!(evaluated, 4);
        assert_eq!(res.best_median_ns, 100_003);
    }
}
