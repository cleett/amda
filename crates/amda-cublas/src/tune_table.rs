//! Standalone persistent per-SKU `# amda-tune-v1` tuning table loader, atomic disk writer,
//! and curated default overrides for `libamda_cublas` (`std`-only, zero crate dependencies).

use crate::{
    AutotuneKey, GemmKernelCaps, GemmStrategy, PERSIST_SK_MAX_TILES, SKINNY_128X64_M,
    SKINNY_128X64_N, SKINNY_64X64_MN, TILE128_MN, TILE256_M, TILE256_N,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

pub(crate) const TUNE_TSV_HEADER: &str = "# amda-tune-v1";
pub(crate) const TUNE_TSV_COLUMNS_COMMENT: &str = "# isa\tcu\tdtype\tta\ttb\tm_bucket\tn\tk\tstrategy\tbm\tbn\tbk\twaves_m\twaves_n\twave_size\tlds_stages\tlds_pad\tgrid_policy\tmedian_ns";

static TUNE_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Maps arbitrary decode / ragged-prefill / batch `m` dimensions onto canonical tuning buckets,
/// matching `amda_compiler::tile_tuner::canonical_m_bucket` identically.
pub(crate) const fn canonical_m_bucket(m: u32) -> u32 {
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

/// Architectural compute family used by the Day-0 geometry-parameterized tile selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IsaFamily {
    /// Wave64 CDNA MFMA matrix-core family (`gfx908`, `gfx90a`, `gfx94x`, `gfx95x+`).
    CdnaMfma,
    /// Wave32 RDNA3 / RDNA3.5 / RDNA4+ WMMA matrix-core family (`gfx11xx`, `gfx12xx+`).
    RdnaWmma,
    /// Wave32 RDNA2 SIMT / `dp4a` family without hardware matrix cores (`gfx10xx`).
    RdnaSimt,
}

impl IsaFamily {
    pub(crate) fn from_isa_tag(isa_tag: &str) -> Self {
        let lower = isa_tag.trim().to_ascii_lowercase();
        if lower.starts_with("gfx9") {
            Self::CdnaMfma
        } else if lower.starts_with("gfx10") {
            Self::RdnaSimt
        } else {
            Self::RdnaWmma
        }
    }
}

/// Interns a known AMDGPU ISA identifier (or Day-0 `gfx<major><minor><step>` string) into a
/// canonical `'static` family tag so [`AutotuneKey`] stays `Copy`.
pub(crate) fn intern_isa_tag(raw: &str) -> Option<&'static str> {
    let trimmed = raw
        .trim()
        .split(':')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match trimmed.as_str() {
        "gfx908" | "gfx909" => Some("gfx908"),
        "gfx90a" => Some("gfx90a"),
        "gfx942" => Some("gfx942"),
        "gfx950" => Some("gfx950"),
        "gfx1030" => Some("gfx1030"),
        "gfx1100" => Some("gfx1100"),
        "gfx1101" => Some("gfx1101"),
        "gfx1102" => Some("gfx1102"),
        "gfx1103" => Some("gfx1103"),
        "gfx1150" => Some("gfx1150"),
        "gfx1151" => Some("gfx1151"),
        "gfx1200" => Some("gfx1200"),
        "gfx1201" => Some("gfx1201"),
        s if s.starts_with("gfx90") && s.len() >= 6 => Some("gfx90a"),
        s if (s.starts_with("gfx91")
            || s.starts_with("gfx92")
            || s.starts_with("gfx93")
            || s.starts_with("gfx94"))
            && s.len() >= 6 =>
        {
            Some("gfx942")
        }
        s if s.starts_with("gfx9") && s.len() >= 6 => Some("gfx950"),
        s if s.starts_with("gfx10") && s.len() >= 7 => Some("gfx1030"),
        s if s.starts_with("gfx115") && s.len() >= 7 => Some("gfx1151"),
        s if s.starts_with("gfx11") && s.len() >= 7 => Some("gfx1100"),
        s if (s.starts_with("gfx12")
            || s.starts_with("gfx13")
            || s.starts_with("gfx14")
            || s.starts_with("gfx15"))
            && s.len() >= 7 =>
        {
            Some("gfx1201")
        }
        _ => None,
    }
}

/// Extracts the canonical AMDGPU ISA tag from a `cuDeviceGetName` string (including synthesized
/// Day-0 `gfx<maj><min><step>` device names), falling back to `gfx950` (> 64 KiB LDS/CU) or
/// `gfx942` when the device name does not identify an ISA.
pub(crate) fn parse_isa_tag_from_device_name(name: &str, is_fnuz_fp8: bool) -> &'static str {
    for tag in [
        "gfx950", "gfx942", "gfx90a", "gfx908", "gfx1201", "gfx1200", "gfx1151", "gfx1150",
        "gfx1103", "gfx1102", "gfx1101", "gfx1100", "gfx1030",
    ] {
        if name.contains(tag) {
            return tag;
        }
    }
    // Check any synthesized Day-0 `gfx...` token inside the device name (e.g. `AMD GPU (gfx1152)`).
    for tok in name.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 6
            && (tok.starts_with("gfx") || tok.starts_with("GFX"))
            && tok[3..].chars().all(|c| c.is_ascii_hexdigit())
        {
            if let Some(mapped) = intern_isa_tag(tok) {
                return mapped;
            }
        }
    }
    if name.contains("MI355") || name.contains("MI350") {
        "gfx950"
    } else if name.contains("MI300") || name.contains("MI325") {
        "gfx942"
    } else if name.contains("MI250") || name.contains("MI210") {
        "gfx90a"
    } else if name.contains("MI100") {
        "gfx908"
    } else if name.contains("R9700") || name.contains("9070") {
        "gfx1201"
    } else if name.contains("9060") {
        "gfx1200"
    } else if name.contains("8060S") || name.contains("Strix Halo") {
        "gfx1151"
    } else if name.contains("890M") || name.contains("880M") {
        "gfx1150"
    } else if name.contains("780M") {
        "gfx1103"
    } else if name.contains("7600") {
        "gfx1102"
    } else if name.contains("7800") || name.contains("7700") {
        "gfx1101"
    } else if name.contains("7900") {
        "gfx1100"
    } else if name.contains("6900") || name.contains("6800") {
        "gfx1030"
    } else if !is_fnuz_fp8 {
        "gfx950"
    } else {
        "gfx942"
    }
}

pub(crate) const fn isa_native_wave_size(isa_tag: &str) -> u8 {
    let bytes = isa_tag.as_bytes();
    // "gfx9..." -> CDNA Wave64; "gfx10..." / "gfx11..." / "gfx12..." -> RDNA Wave32.
    if bytes.len() >= 4 && bytes[0] == b'g' && bytes[1] == b'f' && bytes[2] == b'x' && bytes[3] == b'9' {
        64
    } else {
        32
    }
}

pub(crate) const fn prec_tag_to_dtype_str(prec_tag: u8) -> Option<&'static str> {
    match prec_tag {
        0 => Some("f32"),
        1 => Some("f16"),
        2 => Some("bf16"),
        3 => Some("e4m3_e4m3"),
        4 => Some("e4m3_e5m2"),
        5 => Some("e5m2_e4m3"),
        6 => Some("e5m2_e5m2"),
        _ => None,
    }
}

pub(crate) fn dtype_str_to_prec_tag(raw: &str) -> Option<u8> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "f32" | "fp32" => Some(0),
        "f16" | "fp16" | "half" => Some(1),
        "bf16" | "bfloat16" => Some(2),
        "fp8" | "e4m3" | "e4m3_e4m3" | "fp8_e4m3" => Some(3),
        "e4m3_e5m2" => Some(4),
        "e5m2_e4m3" => Some(5),
        "e5m2" | "e5m2_e5m2" | "fp8_e5m2" => Some(6),
        _ => None,
    }
}

/// Combined strategy and optional explicit Split-K factor persisted in `# amda-tune-v1` col 17.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TunedGemmChoice {
    pub strategy: GemmStrategy,
    pub split_k_override: Option<u8>,
}

impl TunedGemmChoice {
    pub(crate) const fn plain(strategy: GemmStrategy) -> Self {
        Self {
            strategy,
            split_k_override: None,
        }
    }

    pub(crate) const fn with_split_k(strategy: GemmStrategy, split_k: u8) -> Self {
        Self {
            strategy,
            split_k_override: if split_k > 1 { Some(split_k) } else { None },
        }
    }
}

pub(crate) const fn strategy_to_tag(strat: GemmStrategy) -> &'static str {
    match strat {
        GemmStrategy::Asm256x256 => "asm_256x256",
        GemmStrategy::Asm256x224 => "asm_256x224",
        GemmStrategy::Asm256x128 => "asm_256x128",
        GemmStrategy::Asm128x128 => "asm_128x128",
        GemmStrategy::Asm128x64 => "asm_128x64",
        GemmStrategy::Asm64x64 => "asm_64x64",
        GemmStrategy::Skinny32x16 => "sk_32x16",
        GemmStrategy::Skinny64x16 => "sk_64x16",
        GemmStrategy::Skinny32x64 => "sk_32x64",
        GemmStrategy::Skinny32x128 => "sk_32x128",
        GemmStrategy::Skinny128x32 => "sk_128x32",
        GemmStrategy::Db64x64 => "sk_db_64x64",
        GemmStrategy::AsmPersistSk128x64 => "sk_persist_128x64",
        GemmStrategy::AsmPersistSk256x256 => "sk_persist_256x256",
        GemmStrategy::Db128x112 => "db_128x112",
        GemmStrategy::Db256x160 => "db_256x160",
        GemmStrategy::Db128x96 => "db_128x96",
        GemmStrategy::Db128x128Fp8 => "sk_db_128x128_fp8",
        GemmStrategy::Swar256x256Fp8 => "sk_256x256_fp8",
        GemmStrategy::Swar256x224Fp8 => "sk_256x224_fp8",
        GemmStrategy::Cdna4Pp256x256 => "cdna4_pp_256x256",
        GemmStrategy::Tile256 => "tile256",
        GemmStrategy::PersistStreamK => "persist_sk",
        GemmStrategy::Skinny128x64 => "skinny_128x64",
        GemmStrategy::Skinny64x64 => "skinny_64x64",
        GemmStrategy::StreamK => "stream_k",
        GemmStrategy::Tile128 => "tile128",
        GemmStrategy::Tile64 => "tile64",
    }
}

pub(crate) fn strategy_from_tag(raw: &str) -> Option<GemmStrategy> {
    match raw.trim() {
        "asm_256x256" | "Asm256x256" => Some(GemmStrategy::Asm256x256),
        "asm_256x224" | "Asm256x224" => Some(GemmStrategy::Asm256x224),
        "asm_256x128" | "Asm256x128" => Some(GemmStrategy::Asm256x128),
        "asm_128x128" | "Asm128x128" => Some(GemmStrategy::Asm128x128),
        "asm_128x64" | "Asm128x64" => Some(GemmStrategy::Asm128x64),
        "asm_64x64" | "Asm64x64" => Some(GemmStrategy::Asm64x64),
        "sk_32x16" | "Skinny32x16" => Some(GemmStrategy::Skinny32x16),
        "sk_64x16" | "Skinny64x16" => Some(GemmStrategy::Skinny64x16),
        "sk_32x64" | "Skinny32x64" => Some(GemmStrategy::Skinny32x64),
        "sk_32x128" | "Skinny32x128" => Some(GemmStrategy::Skinny32x128),
        "sk_128x32" | "Skinny128x32" => Some(GemmStrategy::Skinny128x32),
        "sk_db_64x64" | "Db64x64" => Some(GemmStrategy::Db64x64),
        "sk_persist_128x64" | "AsmPersistSk128x64" => Some(GemmStrategy::AsmPersistSk128x64),
        "sk_persist_256x256" | "AsmPersistSk256x256" => Some(GemmStrategy::AsmPersistSk256x256),
        "db_128x112" | "Db128x112" => Some(GemmStrategy::Db128x112),
        "db_256x160" | "Db256x160" => Some(GemmStrategy::Db256x160),
        "db_128x96" | "Db128x96" => Some(GemmStrategy::Db128x96),
        "sk_db_128x128_fp8" | "Db128x128Fp8" => Some(GemmStrategy::Db128x128Fp8),
        "sk_256x256_fp8" | "Swar256x256Fp8" => Some(GemmStrategy::Swar256x256Fp8),
        "sk_256x224_fp8" | "Swar256x224Fp8" => Some(GemmStrategy::Swar256x224Fp8),
        "cdna4_pp_256x256" | "Cdna4Pp256x256" => Some(GemmStrategy::Cdna4Pp256x256),
        "tile256" | "Tile256" => Some(GemmStrategy::Tile256),
        "persist_sk" | "PersistStreamK" => Some(GemmStrategy::PersistStreamK),
        "skinny_128x64" | "Skinny128x64" => Some(GemmStrategy::Skinny128x64),
        "skinny_64x64" | "Skinny64x64" => Some(GemmStrategy::Skinny64x64),
        "stream_k" | "StreamK" => Some(GemmStrategy::StreamK),
        "tile128_db" | "Tile128Db" | "tile128" | "Tile128" => Some(GemmStrategy::Tile128),
        "tile64" | "Tile64" => Some(GemmStrategy::Tile64),
        _ => None,
    }
}

/// Canonical `(bm, bn, bk, waves_m, waves_n, wave_size, lds_stages, lds_pad, grid_policy)`
/// emitted when `amda-cublas` serializes an online-autotuned [`GemmStrategy`] row.
fn canonical_strategy_geometry(
    isa_tag: &str,
    cu_count: u32,
    m_bucket: u32,
    n: u32,
    strat: GemmStrategy,
) -> (u32, u32, u32, u8, u8, u8, u8, u8, &'static str) {
    let wave = isa_native_wave_size(isa_tag);
    let is_950 = isa_tag == "gfx950";
    let (wm_256t, wn_256t) = if wave == 32 { (4, 2) } else { (2, 2) };
    let xcd_grid = |bm: u32, bn: u32| -> &'static str {
        let tiles = m_bucket.div_ceil(bm).saturating_mul(n.div_ceil(bn));
        if matches!(isa_tag, "gfx942" | "gfx950") && cu_count >= 64 && tiles >= 64 {
            "xcd_remap:8"
        } else {
            "data_parallel"
        }
    };
    match strat {
        GemmStrategy::Asm256x256 => (
            256,
            256,
            64,
            4,
            2,
            wave,
            if is_950 { 2 } else { 1 },
            0,
            xcd_grid(256, 256),
        ),
        GemmStrategy::Asm256x224 => (
            256,
            224,
            64,
            4,
            2,
            wave,
            if is_950 { 2 } else { 1 },
            0,
            xcd_grid(256, 224),
        ),
        GemmStrategy::Asm256x128 => (
            256,
            128,
            64,
            4,
            2,
            wave,
            if is_950 { 2 } else { 1 },
            0,
            xcd_grid(256, 128),
        ),
        GemmStrategy::Asm128x128 => (
            128,
            128,
            64,
            4,
            2,
            wave,
            if is_950 { 2 } else { 1 },
            0,
            xcd_grid(128, 128),
        ),
        GemmStrategy::Asm128x64 => (128, 64, 64, 4, 2, wave, 1, 0, xcd_grid(128, 64)),
        GemmStrategy::Asm64x64 => (
            64,
            64,
            64,
            4,
            2,
            wave,
            if is_950 { 2 } else { 1 },
            0,
            xcd_grid(64, 64),
        ),
        GemmStrategy::Skinny32x16 => (32, 16, 64, 2, 1, wave, 2, 0, xcd_grid(32, 16)),
        GemmStrategy::Skinny64x16 => (64, 16, 64, 2, 1, wave, 2, 0, xcd_grid(64, 16)),
        GemmStrategy::Skinny32x64 => (32, 64, 64, 1, 4, wave, 2, 0, xcd_grid(32, 64)),
        GemmStrategy::Skinny32x128 => (32, 128, 64, 1, 4, wave, 2, 0, xcd_grid(32, 128)),
        GemmStrategy::Skinny128x32 => (128, 32, 64, 4, 1, wave, 2, 0, xcd_grid(128, 32)),
        GemmStrategy::Db64x64 => (64, 64, 64, 2, 2, wave, 2, 0, xcd_grid(64, 64)),
        GemmStrategy::AsmPersistSk128x64 => (128, 64, 64, 4, 1, wave, 2, 0, "persist_sk"),
        GemmStrategy::AsmPersistSk256x256 => (256, 256, 64, 4, 2, wave, 1, 0, "persist_sk"),
        GemmStrategy::Db128x112 => (128, 112, 64, 4, 1, wave, 2, 0, xcd_grid(128, 112)),
        GemmStrategy::Db256x160 => (256, 160, 64, 4, 2, wave, 1, 0, xcd_grid(256, 160)),
        GemmStrategy::Db128x96 => (128, 96, 32, 4, 2, wave, 2, 0, xcd_grid(128, 96)),
        GemmStrategy::Db128x128Fp8 => (128, 128, 128, 4, 2, wave, 2, 0, xcd_grid(128, 128)),
        GemmStrategy::Swar256x256Fp8 => (256, 256, 128, 2, 4, wave, 1, 0, xcd_grid(256, 256)),
        GemmStrategy::Swar256x224Fp8 => (256, 224, 128, 2, 4, wave, 1, 0, xcd_grid(256, 224)),
        GemmStrategy::Cdna4Pp256x256 => (256, 256, 64, 4, 2, wave, 2, 0, xcd_grid(256, 256)),
        GemmStrategy::Tile256 => (256, 224, 64, 8, 1, wave, 1, 0, "data_parallel"),
        GemmStrategy::PersistStreamK => (128, 64, 32, 2, 2, wave, 2, 0, "persist_sk"),
        GemmStrategy::Skinny128x64 => (128, 64, 32, 2, 2, wave, 2, 0, "data_parallel"),
        GemmStrategy::Skinny64x64 => (64, 64, 64, 2, 2, wave, 2, 0, "data_parallel"),
        GemmStrategy::StreamK => (128, 128, 64, 2, 2, wave, 1, 0, "stream_k"),
        GemmStrategy::Tile128 => (128, 128, 32, wm_256t, wn_256t, wave, 2, 4, "data_parallel"),
        GemmStrategy::Tile64 => (64, 64, 32, wm_256t, wn_256t, wave, 2, 4, "data_parallel"),
    }
}

/// Returns `true` when either `AMDA_AUTOTUNE=1` or `AMDA_CUBLAS_AUTOTUNE=1` is set.
pub(crate) fn is_online_autotune_enabled() -> bool {
    #[cfg(test)]
    {
        std::env::var("AMDA_AUTOTUNE").as_deref() == Ok("1")
            || std::env::var("AMDA_CUBLAS_AUTOTUNE").as_deref() == Ok("1")
    }
    #[cfg(not(test))]
    {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("AMDA_AUTOTUNE").as_deref() == Ok("1")
                || std::env::var("AMDA_CUBLAS_AUTOTUNE").as_deref() == Ok("1")
        })
    }
}

/// Resolves the active tuning directory: `AMDA_TUNE_DIR` if non-empty, else `$AMDA_CACHE_DIR/tune`.
pub(crate) fn resolve_tune_dir() -> Option<PathBuf> {
    let compute = || {
        if let Some(dir) = std::env::var_os("AMDA_TUNE_DIR").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(dir));
        }
        std::env::var_os("AMDA_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(|base| PathBuf::from(base).join("tune"))
    };
    #[cfg(test)]
    {
        compute()
    }
    #[cfg(not(test))]
    {
        static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
        DIR.get_or_init(compute).clone()
    }
}

pub(crate) fn tuning_table_filename(isa_tag: &str, cu_count: u32) -> String {
    format!("{isa_tag}_{cu_count}cu_v1.tsv")
}

/// Crash-safe atomic file writer (`.tmp.<name>.<pid>.<seq>` + `sync_data` + `fs::rename`).
pub(crate) fn write_file_atomic(dir: &Path, file_name: &str, bytes: &[u8]) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let pid = std::process::id();
    let seq = TUNE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".tmp.{file_name}.{pid}.{seq}"));
    let final_path = dir.join(file_name);

    let write_res = (|| -> std::io::Result<()> {
        let mut file = fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        if std::env::var("AMDA_CACHE_FSYNC").as_deref() != Ok("0") {
            file.sync_data()?;
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

pub(crate) type CublasTuneRow = (AutotuneKey, TunedGemmChoice, u64);

fn parse_split_k_grid_policy(raw: &str) -> Option<u8> {
    let trimmed = raw.trim();
    if trimmed == "data_parallel" || trimmed.starts_with("xcd_remap:") {
        return Some(1);
    }
    trimmed
        .strip_prefix("split_k:")
        .and_then(|s| s.parse::<u8>().ok())
        .filter(|&k| (2..=16).contains(&k))
}

/// Parses a `# amda-tune-v1` TSV table into `(AutotuneKey, TunedGemmChoice, median_ns)` entries.
pub(crate) fn parse_cublas_tuning_tsv(contents: &str) -> Result<Vec<CublasTuneRow>, String> {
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
                "line {line_no}: expected '{TUNE_TSV_HEADER}', found '{trimmed}'"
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

        let Some(isa_tag) = intern_isa_tag(cols[0]) else {
            // Unknown future ISA row: skip gracefully without failing known SKU records.
            continue;
        };
        let cu_count = cols[1]
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("line {line_no}: invalid cu '{}'", cols[1]))?;
        let Some(prec_tag) = dtype_str_to_prec_tag(cols[2]) else {
            return Err(format!("line {line_no}: unknown dtype '{}'", cols[2]));
        };
        let ta = cols[3]
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("line {line_no}: invalid ta '{}'", cols[3]))?;
        let tb = cols[4]
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("line {line_no}: invalid tb '{}'", cols[4]))?;
        let m_raw = cols[5]
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("line {line_no}: invalid m_bucket '{}'", cols[5]))?;
        let n = cols[6]
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("line {line_no}: invalid n '{}'", cols[6]))?;
        let k = cols[7]
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("line {line_no}: invalid k '{}'", cols[7]))?;

        // Validate integer geometry columns even if `amda-cublas` dispatches via `GemmStrategy`.
        for (col_idx, label) in [
            (9usize, "bm"),
            (10, "bn"),
            (11, "bk"),
            (12, "waves_m"),
            (13, "waves_n"),
            (14, "wave_size"),
            (15, "lds_stages"),
            (16, "lds_pad"),
        ] {
            cols[col_idx]
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("line {line_no}: invalid {label} '{}'", cols[col_idx]))?;
        }
        let median_ns = cols[18]
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("line {line_no}: invalid median_ns '{}'", cols[18]))?;

        if cols[8].trim() == "custom_tile_spec" || cols[8].trim() == "CustomTileSpec" {
            continue;
        }
        let strat = strategy_from_tag(cols[8])
            .ok_or_else(|| format!("line {line_no}: unknown strategy '{}'", cols[8]))?;
        let split_k_override = parse_split_k_grid_policy(cols[17]);

        out.push((
            AutotuneKey {
                isa_tag,
                cu_count,
                prec_tag,
                ta,
                tb,
                m_bucket: canonical_m_bucket(m_raw),
                n,
                k,
            },
            TunedGemmChoice {
                strategy: strat,
                split_k_override,
            },
            median_ns,
        ));
    }

    if !saw_header {
        return Err(format!("empty tuning TSV: missing '{TUNE_TSV_HEADER}'"));
    }
    Ok(out)
}

/// Formats `(AutotuneKey, GemmStrategy, median_ns)` rows into deterministic `# amda-tune-v1` TSV text
/// 100% compatible with `amda_compiler::tile_tuner::parse_tuning_tsv`.
pub(crate) fn format_cublas_tuning_tsv(entries: &[CublasTuneRow]) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = String::with_capacity(160 + sorted.len() * 96);
    out.push_str(TUNE_TSV_HEADER);
    out.push('\n');
    out.push_str(TUNE_TSV_COLUMNS_COMMENT);
    out.push('\n');

    for (key, choice, median_ns) in sorted {
        let Some(dtype_str) = prec_tag_to_dtype_str(key.prec_tag) else {
            continue;
        };
        let m_bkt = canonical_m_bucket(key.m_bucket);
        let (bm, bn, bk, wm, wn, ws, stages, pad, default_grid) =
            canonical_strategy_geometry(key.isa_tag, key.cu_count, m_bkt, key.n, choice.strategy);
        let grid_owned;
        let grid = if let Some(sk) = choice.split_k_override.filter(|&v| v > 1) {
            grid_owned = format!("split_k:{sk}");
            grid_owned.as_str()
        } else {
            default_grid
        };
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            key.isa_tag,
            key.cu_count,
            dtype_str,
            key.ta,
            key.tb,
            m_bkt,
            key.n,
            key.k,
            strategy_to_tag(choice.strategy),
            bm,
            bn,
            bk,
            wm,
            wn,
            ws,
            stages,
            pad,
            grid,
            median_ns,
        );
    }
    out
}

#[cfg(unix)]
struct FlockGuard(std::fs::File);

#[cfg(unix)]
impl FlockGuard {
    fn lock_exclusive(path: &Path) -> Option<Self> {
        extern "C" {
            fn flock(fd: std::os::raw::c_int, operation: std::os::raw::c_int) -> std::os::raw::c_int;
        }
        use std::os::unix::io::AsRawFd;
        const LOCK_EX: std::os::raw::c_int = 2;
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .ok()?;
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
        if rc == 0 {
            Some(Self(file))
        } else {
            None
        }
    }
}

#[cfg(unix)]
impl Drop for FlockGuard {
    fn drop(&mut self) {
        extern "C" {
            fn flock(fd: std::os::raw::c_int, operation: std::os::raw::c_int) -> std::os::raw::c_int;
        }
        use std::os::unix::io::AsRawFd;
        const LOCK_UN: std::os::raw::c_int = 8;
        unsafe {
            let _ = flock(self.0.as_raw_fd(), LOCK_UN);
        }
    }
}

#[derive(Default)]
struct PersistentTuneStore {
    loaded_files: HashSet<(PathBuf, &'static str, u32)>,
    entries: HashMap<AutotuneKey, (TunedGemmChoice, u64)>,
}

static TUNE_STORE: OnceLock<RwLock<PersistentTuneStore>> = OnceLock::new();

fn tune_store() -> &'static RwLock<PersistentTuneStore> {
    TUNE_STORE.get_or_init(|| RwLock::new(PersistentTuneStore::default()))
}

fn ensure_sku_table_loaded(isa_tag: &'static str, cu_count: u32) {
    let Some(dir) = resolve_tune_dir() else {
        return;
    };
    let marker = (dir.clone(), isa_tag, cu_count);
    {
        let guard = tune_store()
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.loaded_files.contains(&marker) {
            return;
        }
    }

    let path = dir.join(tuning_table_filename(isa_tag, cu_count));
    let parsed_rows = fs::read_to_string(&path)
        .ok()
        .and_then(|text| parse_cublas_tuning_tsv(&text).ok());

    let mut guard = tune_store()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.loaded_files.insert(marker) {
        if let Some(rows) = parsed_rows {
            for (k, strat, ns) in rows {
                guard.entries.entry(k).or_insert((strat, ns));
            }
        }
    }
}

/// Looks up a previously measured or disk-persisted choice for `key` (loading
/// `<tune_dir>/<isa>_<cu>cu_v1.tsv` at most once per `(tune_dir, isa_tag, cu_count)`).
pub(crate) fn lookup_persisted_choice(key: AutotuneKey) -> Option<TunedGemmChoice> {
    ensure_sku_table_loaded(key.isa_tag, key.cu_count);
    let guard = tune_store()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.entries.get(&key).map(|&(c, _)| c)
}

/// Records an online-autotuned winner in memory and atomically persists the updated
/// `<tune_dir>/<isa>_<cu>cu_v1.tsv` table under an advisory `flock` when `AMDA_TUNE_DIR` or
/// `AMDA_CACHE_DIR` is set.
pub(crate) fn record_and_persist_choice(
    key: AutotuneKey,
    choice: TunedGemmChoice,
    median_ns: u64,
) {
    ensure_sku_table_loaded(key.isa_tag, key.cu_count);
    let tune_dir = resolve_tune_dir();
    let fname = tuning_table_filename(key.isa_tag, key.cu_count);
    #[cfg(unix)]
    let _lock = tune_dir
        .as_ref()
        .and_then(|dir| FlockGuard::lock_exclusive(&dir.join(format!(".{fname}.lock"))));

    // Merge any newer on-disk entries written by sibling processes before flushing.
    let disk_rows = tune_dir
        .as_ref()
        .and_then(|dir| fs::read_to_string(dir.join(&fname)).ok())
        .and_then(|text| parse_cublas_tuning_tsv(&text).ok());

    let snapshot_for_sku: Option<(PathBuf, Vec<CublasTuneRow>)> = {
        let mut guard = tune_store()
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(rows) = disk_rows {
            for (k, c, ns) in rows {
                guard.entries.entry(k).or_insert((c, ns));
            }
        }
        guard.entries.insert(key, (choice, median_ns));
        tune_dir.map(|dir| {
            let rows: Vec<CublasTuneRow> = guard
                .entries
                .iter()
                .filter(|(k, _)| k.isa_tag == key.isa_tag && k.cu_count == key.cu_count)
                .map(|(&k, &(c, ns))| (k, c, ns))
                .collect();
            (dir, rows)
        })
    };

    if let Some((dir, rows)) = snapshot_for_sku {
        let tsv = format_cublas_tuning_tsv(&rows);
        let _ = write_file_atomic(&dir, &fname, tsv.as_bytes());
    }
}

/// Returns `true` when `strat` is runnable under `caps` for `(m, n, batch)`.
pub(crate) fn strategy_supported_for_call(
    strat: GemmStrategy,
    m: u32,
    n: u32,
    batch: u32,
    caps: GemmKernelCaps,
    include_tile64: bool,
) -> bool {
    let tiles_128x64 = m
        .div_ceil(SKINNY_128X64_M)
        .saturating_mul(n.div_ceil(SKINNY_128X64_N));
    match strat {
        GemmStrategy::Asm256x256 => caps.has_asm_256x256 && m >= 1024 && n >= 1024,
        GemmStrategy::Asm256x224 => caps.has_asm_256 && m >= 1024 && n >= 1024,
        GemmStrategy::Asm256x128 => caps.has_asm_256x128,
        GemmStrategy::Asm128x128 => caps.has_asm_128,
        GemmStrategy::Asm128x64 => caps.has_asm_128x64,
        GemmStrategy::Asm64x64 => caps.has_asm_64x64,
        GemmStrategy::Skinny32x16 => caps.has_sk_32x16,
        GemmStrategy::Skinny64x16 => caps.has_sk_64x16,
        GemmStrategy::Skinny32x64 => caps.has_sk_32x64,
        GemmStrategy::Skinny32x128 => caps.has_sk_32x128,
        GemmStrategy::Skinny128x32 => caps.has_sk_128x32,
        GemmStrategy::Db64x64 => caps.has_sk_db_64x64,
        GemmStrategy::AsmPersistSk128x64 => {
            caps.has_asm_persist_sk_128x64 && batch.max(1) == 1 && tiles_128x64 <= PERSIST_SK_MAX_TILES
        }
        GemmStrategy::AsmPersistSk256x256 => {
            let tiles_256 = m.div_ceil(256).saturating_mul(n.div_ceil(256));
            caps.has_asm_persist_sk_256x256
                && batch.max(1) == 1
                && m >= 256
                && n >= 256
                && (16..=PERSIST_SK_MAX_TILES).contains(&tiles_256)
        }
        GemmStrategy::Db128x112 => caps.has_db_128x112 && batch.max(1) == 1,
        GemmStrategy::Db256x160 => caps.has_db_256x160 && batch.max(1) == 1,
        GemmStrategy::Db128x96 => caps.has_db_128x96 && batch.max(1) == 1,
        GemmStrategy::Db128x128Fp8 => caps.has_sk_db_128x128_fp8,
        GemmStrategy::Swar256x256Fp8 => caps.has_sk_256x256_fp8 && m >= 1024 && n >= 1024,
        GemmStrategy::Swar256x224Fp8 => caps.has_sk_256x224_fp8 && m >= 1024 && n >= 1024,
        GemmStrategy::Cdna4Pp256x256 => caps.has_cdna4_pp_256x256 && m >= 512 && n >= 512,
        GemmStrategy::Tile256 => caps.has_256 && m >= TILE256_M && n >= TILE256_N,
        GemmStrategy::PersistStreamK => {
            caps.has_persist_sk
                && batch.max(1) == 1
                && m >= SKINNY_128X64_M
                && n >= SKINNY_128X64_N
                && tiles_128x64 <= PERSIST_SK_MAX_TILES
        }
        GemmStrategy::Skinny128x64 => {
            caps.has_skinny_128x64 && m >= SKINNY_128X64_M && n >= SKINNY_128X64_N
        }
        GemmStrategy::Skinny64x64 => {
            caps.has_skinny_64x64 && m >= SKINNY_64X64_MN && n >= SKINNY_64X64_MN
        }
        GemmStrategy::StreamK => caps.has_sk && batch.max(1) == 1 && m >= 128 && n >= 128,
        GemmStrategy::Tile128 => caps.has_128 && m >= TILE128_MN && n >= TILE128_MN,
        GemmStrategy::Tile64 => include_tile64,
    }
}

/// Returns `true` when any explicit strategy-forcing environment variable is set so operator
/// debugging flags take precedence over persisted/curated SKU tables.
pub(crate) fn has_explicit_strategy_env_override() -> bool {
    let compute = || {
        std::env::var_os("AMDA_CUBLAS_ASM_SHAPE").is_some()
            || matches!(
                std::env::var("AMDA_CUBLAS_TILE256").as_deref(),
                Ok("0" | "1")
            )
            || matches!(
                std::env::var("AMDA_CUBLAS_STREAMK").as_deref(),
                Ok("0" | "1")
            )
            || matches!(
                std::env::var("AMDA_CUBLAS_PERSIST_SK").as_deref(),
                Ok("0" | "1")
            )
            || matches!(
                std::env::var("AMDA_CUBLAS_TILE128").as_deref(),
                Ok("0" | "1")
            )
    };
    #[cfg(test)]
    {
        compute()
    }
    #[cfg(not(test))]
    {
        static OVERRIDE: OnceLock<bool> = OnceLock::new();
        *OVERRIDE.get_or_init(compute)
    }
}

fn pick_first_supported(
    prefs: &[GemmStrategy],
    m: u32,
    n: u32,
    batch: u32,
    caps: GemmKernelCaps,
    include_tile64: bool,
) -> Option<GemmStrategy> {
    prefs
        .iter()
        .copied()
        .find(|&s| strategy_supported_for_call(s, m, n, batch, caps, include_tile64))
}

/// Embedded curated per-SKU defaults consulted before generic fallback heuristics when no user
/// `.tsv` override exists for `key`.
///
/// Covers:
/// * `gfx942` (304 CU Instinct MI300X / MI325X)
/// * `gfx950` (256 / 288 CU Instinct MI355X `160 KiB` LDS double-buffered `.s` microkernels)
/// * `gfx1201` (64 CU Radeon AI PRO R9700 / RX 9070 XT — avoiding `Tile64` CU underfill on `4096³` & prefill)
/// * `gfx1151` (40 CU Strix Halo)
/// * `gfx1100` (96 CU Radeon RX 7900 XTX)
/// * `gfx1030` (RDNA2 padded-LDS `Tile64`)
pub(crate) fn lookup_curated_sku_strategy(
    key: AutotuneKey,
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    caps: GemmKernelCaps,
    include_tile64: bool,
) -> Option<GemmStrategy> {
    if key.prec_tag == 0 {
        // FP32 uses dedicated FP32 MFMA Split-K or tiled PTX dispatch.
        return None;
    }
    let batch = batch.max(1);
    let tiles_128 = u64::from(m.div_ceil(TILE128_MN))
        * u64::from(n.div_ceil(TILE128_MN))
        * u64::from(batch);

    match key.isa_tag {
        "gfx950" => {
            // CDNA4 MI355X (256 / 288 CUs, 160 KiB LDS/CU): 2-stage 128 KiB Asm256x256 avoids
            // 2nd-wave tail quantization on both 256-CU (256 WGs = 1.00 wave) and 288-CU SKUs
            // (where Asm256x224's 304 WGs spill 16 WGs into a 5.5%-utilized second wave).
            if m >= 3072 && n >= 3072 && m.is_multiple_of(256) && n.is_multiple_of(256) {
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm256x256,
                        GemmStrategy::Tile256,
                        GemmStrategy::Tile128,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            if (1536..=2048).contains(&m) && n >= 4096 && n.is_multiple_of(128) {
                // e.g. 2048x4096 -> 8x32 = 256 WGs = exact 1.00 wave on 256 CUs with 96 KiB DB Asm256x128.
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm256x128,
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Tile256,
                        GemmStrategy::Tile128,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            if (257..=512).contains(&m) && n >= 4096 {
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Asm64x64,
                        GemmStrategy::StreamK,
                        GemmStrategy::Tile128,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            if m <= 256 && n >= 4096 && k >= 1024 {
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm64x64,
                        GemmStrategy::PersistStreamK,
                        GemmStrategy::StreamK,
                        GemmStrategy::Tile128,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            None
        }
        "gfx942" => {
            // CDNA3 MI300X / MI325X (304 CUs, 64 KiB LDS/CU):
            // Large FP8 GEMMs (>= 1024x1024) prefer 256x224/256x256 SWAR (1 wave vs 2-wave 64 KiB-LDS Db128x128Fp8).
            if m >= 1024 && n >= 1024 && key.prec_tag >= 3 {
                let cu = u64::from(key.cu_count.max(304));
                let tiles_256 =
                    u64::from(m.div_ceil(256)).saturating_mul(u64::from(n.div_ceil(256)));
                let tiles_224 =
                    u64::from(m.div_ceil(256)).saturating_mul(u64::from(n.div_ceil(224)));
                let fill_256_pct = tiles_256 * 100 / (tiles_256.div_ceil(cu) * cu);
                let fill_224_pct = tiles_224 * 100 / (tiles_224.div_ceil(cu) * cu);
                let deep_wide =
                    tiles_256 >= 64 && k >= 6144 && (m >= 16384 || n >= 16384 || k >= 16384);
                let persist_ok = batch == 1
                    && (16..=u64::from(PERSIST_SK_MAX_TILES)).contains(&tiles_256)
                    && (tiles_256 > cu || deep_wide)
                    && fill_256_pct < 88
                    && fill_224_pct < 88;
                let prefs: &[GemmStrategy] =
                    if fill_224_pct >= 88 && fill_224_pct >= fill_256_pct {
                        &[
                            GemmStrategy::Swar256x224Fp8,
                            GemmStrategy::Asm256x224,
                            GemmStrategy::Swar256x256Fp8,
                            GemmStrategy::Asm256x256,
                            GemmStrategy::Db128x128Fp8,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Tile256,
                            GemmStrategy::Tile128,
                        ]
                    } else if fill_256_pct >= 88 {
                        &[
                            GemmStrategy::Swar256x256Fp8,
                            GemmStrategy::Asm256x256,
                            GemmStrategy::Swar256x224Fp8,
                            GemmStrategy::Asm256x224,
                            GemmStrategy::Db128x128Fp8,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Tile256,
                            GemmStrategy::Tile128,
                        ]
                    } else if persist_ok {
                        &[
                            GemmStrategy::AsmPersistSk256x256,
                            GemmStrategy::Swar256x224Fp8,
                            GemmStrategy::Asm256x224,
                            GemmStrategy::Swar256x256Fp8,
                            GemmStrategy::Asm256x256,
                            GemmStrategy::Db128x128Fp8,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Tile256,
                            GemmStrategy::Tile128,
                        ]
                    } else if fill_256_pct > fill_224_pct {
                        &[
                            GemmStrategy::Swar256x256Fp8,
                            GemmStrategy::Asm256x256,
                            GemmStrategy::Swar256x224Fp8,
                            GemmStrategy::Asm256x224,
                            GemmStrategy::Db128x128Fp8,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Tile256,
                            GemmStrategy::Tile128,
                        ]
                    } else {
                        &[
                            GemmStrategy::Swar256x224Fp8,
                            GemmStrategy::Asm256x224,
                            GemmStrategy::Swar256x256Fp8,
                            GemmStrategy::Asm256x256,
                            GemmStrategy::Db128x128Fp8,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Tile256,
                            GemmStrategy::Tile128,
                        ]
                    };
                return pick_first_supported(prefs, m, n, batch, caps, include_tile64);
            }
            // 4096x4096 -> 16x19 = 304 WGs = exact 1.00 wave across all 304 CUs with Asm256x224.
            if m == 4096 && n == 4096 {
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm256x224,
                        GemmStrategy::Tile256,
                        GemmStrategy::Tile128,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            if batch == 1 && matches!(key.prec_tag, 1 | 2) && (key.ta == 0 || key.ta == 1) && key.tb == 0 {
                // 2048x2048 (q/o 2048^3, lm_head dX K=4096, down/gate_up K=5632):
                // Route to 8-wave DB Asm128x128 (256 WGs, split_k=1, 1 s_barrier/iter).
                // Reverts the Run #14 Asm256x128 2048^3 regression (63.5/61.1 vs 55.4/57.4 us).
                if m == 2048 && n == 2048 && k >= 1536 {
                    return pick_first_supported(
                        &[
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Asm256x224,
                            GemmStrategy::Asm256x256,
                            GemmStrategy::Tile128,
                        ],
                        m,
                        n,
                        batch,
                        caps,
                        include_tile64,
                    );
                }
                if (m >= 3072 && n >= 1536) || (n >= 3072 && m >= 1536) {
                    let cu = u64::from(key.cu_count.max(304));
                    let t_256x128 = u64::from(m.div_ceil(256)).saturating_mul(u64::from(n.div_ceil(128)));
                    let t_256x224 = u64::from(m.div_ceil(256)).saturating_mul(u64::from(n.div_ceil(224)));
                    // e.g. 5632x2048: Asm256x128 spills 352/304 WGs into 2 serial waves; Asm256x224 is 220 WGs (1 wave).
                    if t_256x128 > cu && t_256x224 <= cu {
                        return pick_first_supported(
                            &[
                                GemmStrategy::Asm256x224,
                                GemmStrategy::Asm256x256,
                                GemmStrategy::Asm128x128,
                                GemmStrategy::Tile128,
                            ],
                            m,
                            n,
                            batch,
                            caps,
                            include_tile64,
                        );
                    }
                    // e.g. 4096x2048: Asm256x128 fills 256/304 WGs in 1 wave.
                    if t_256x128 >= (cu * 3) / 4 && t_256x128 <= cu {
                        return pick_first_supported(
                            &[
                                GemmStrategy::Asm256x128,
                                GemmStrategy::Asm256x224,
                                GemmStrategy::Asm128x128,
                                GemmStrategy::Tile128,
                            ],
                            m,
                            n,
                            batch,
                            caps,
                            include_tile64,
                        );
                    }
                }
            }
            if (257..=512).contains(&m) && n >= 12288 {
                // Prefer Asm256x128 when 1 wave fills >= 93.75% of 304 CUs (e.g. 512x18944 -> 296 WGs),
                // and Asm128x128 for 512x14336 (4x112 = 448 WGs at 2 WGs/CU).
                let t_256x128 = u64::from(m.div_ceil(256))
                    .saturating_mul(u64::from(n.div_ceil(128)))
                    .saturating_mul(u64::from(batch));
                let prefs: &[GemmStrategy] = if t_256x128 >= (u64::from(key.cu_count.max(304)) * 15) / 16 {
                    &[
                        GemmStrategy::Asm256x128,
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Asm64x64,
                        GemmStrategy::Tile128,
                    ]
                } else {
                    &[
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Asm64x64,
                        GemmStrategy::Tile128,
                    ]
                };
                return pick_first_supported(prefs, m, n, batch, caps, include_tile64);
            }
            // Skinny-M / Skinny-N / Small-tile DB microkernels on MI300X (`gfx942`).
            if key.ta == 1 && key.tb == 0 && batch == 1 && matches!(key.prec_tag, 1 | 2) {
                if m <= 32 && n >= 256 {
                    let prefs: &[GemmStrategy] = if n >= 512 {
                        &[
                            GemmStrategy::Skinny32x128,
                            GemmStrategy::Skinny32x64,
                            GemmStrategy::Db64x64,
                            GemmStrategy::Asm64x64,
                            GemmStrategy::Tile128,
                        ]
                    } else {
                        &[
                            GemmStrategy::Skinny32x64,
                            GemmStrategy::Skinny32x128,
                            GemmStrategy::Db64x64,
                            GemmStrategy::Asm64x64,
                        ]
                    };
                    if let Some(s) = pick_first_supported(prefs, m, n, batch, caps, include_tile64) {
                        return Some(s);
                    }
                }
                if n <= 16 && m >= 32 {
                    let prefs: &[GemmStrategy] = &[
                        GemmStrategy::Skinny32x16,
                        GemmStrategy::Skinny64x16,
                        GemmStrategy::Skinny128x32,
                        GemmStrategy::Db64x64,
                        GemmStrategy::Asm64x64,
                    ];
                    if let Some(s) = pick_first_supported(prefs, m, n, batch, caps, include_tile64) {
                        return Some(s);
                    }
                }
                if n <= 32 && m >= 256 {
                    let cu = u64::from(key.cu_count.max(304));
                    let tiles_128x32 = u64::from(m.div_ceil(128));
                    let tail_cliff = tiles_128x32 > cu
                        && tiles_128x32 * 100 < tiles_128x32.div_ceil(cu) * cu * 85;
                    let prefs: &[GemmStrategy] = if m >= 512 && tail_cliff {
                        &[
                            GemmStrategy::AsmPersistSk128x64,
                            GemmStrategy::Skinny128x32,
                            GemmStrategy::Db64x64,
                            GemmStrategy::Asm64x64,
                            GemmStrategy::Tile128,
                        ]
                    } else if m >= 512 {
                        &[
                            GemmStrategy::Skinny128x32,
                            GemmStrategy::Db64x64,
                            GemmStrategy::Asm64x64,
                            GemmStrategy::Tile128,
                        ]
                    } else {
                        &[
                            GemmStrategy::Db64x64,
                            GemmStrategy::Skinny128x32,
                            GemmStrategy::Asm64x64,
                        ]
                    };
                    if let Some(s) = pick_first_supported(prefs, m, n, batch, caps, include_tile64) {
                        return Some(s);
                    }
                }
                if (m <= 64 && n >= 256) || (n <= 64 && m >= 256) {
                    if let Some(s) = pick_first_supported(
                        &[
                            GemmStrategy::Db64x64,
                            GemmStrategy::Asm64x64,
                            GemmStrategy::Asm128x64,
                            GemmStrategy::Tile128,
                        ],
                        m,
                        n,
                        batch,
                        caps,
                        include_tile64,
                    ) {
                        return Some(s);
                    }
                }
                if n > 64 && n <= 512 && m > 8192 && k >= 1024 {
                    let cu = u64::from(key.cu_count.max(304));
                    let t_256x128 =
                        u64::from(m.div_ceil(256)).saturating_mul(u64::from(n.div_ceil(128)));
                    let t128 = u64::from(m.div_ceil(128)).saturating_mul(u64::from(n.div_ceil(128)));
                    let t_128x64 =
                        u64::from(m.div_ceil(128)).saturating_mul(u64::from(n.div_ceil(64)));
                    // On MI300X, AsmPersistSk128x64 degrades severely when the grid exceeds ~2 waves
                    // (e.g. 39936x512 -> 2496 tiles: 1485 us vs 630 us on AsmPersistSk256x256;
                    // 39936x176 -> 936 tiles: 564 us vs 379 us on Asm256x224).
                    let prefs: &[GemmStrategy] = if n >= 256 && m >= 24576 {
                        &[
                            GemmStrategy::AsmPersistSk256x256,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Asm256x224,
                            GemmStrategy::Asm256x128,
                            GemmStrategy::Tile128,
                        ]
                    } else if n >= 256 {
                        &[
                            GemmStrategy::Asm256x128,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Tile128,
                        ]
                    } else {
                        &[
                            GemmStrategy::Asm128x64,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Tile128,
                        ]
                    };
                    let tail_cliff = t_256x128 > cu
                        && t_256x128 * 100 < t_256x128.div_ceil(cu) * cu * 85
                        && !(t128 > cu && t128 <= cu * 2);
                    let mid_single_wave_256x128 = n >= 256
                        && k >= 6144
                        && t_256x128 >= (cu * 13) / 16
                        && t_256x128 < (cu * 15) / 16;
                    if tail_cliff || mid_single_wave_256x128 {
                        let chosen = if tail_cliff && t_128x64 <= cu * 2 {
                            &[
                                GemmStrategy::AsmPersistSk128x64,
                                GemmStrategy::Asm256x128,
                                GemmStrategy::Asm128x128,
                                GemmStrategy::Tile128,
                            ][..]
                        } else {
                            prefs
                        };
                        if let Some(s) =
                            pick_first_supported(chosen, m, n, batch, caps, include_tile64)
                        {
                            return Some(s);
                        }
                    }
                }
                if n > 512 && m >= 6144 && k >= 4096 {
                    let cu = u64::from(key.cu_count.max(304));
                    let t_256x224 =
                        u64::from(m.div_ceil(256)).saturating_mul(u64::from(n.div_ceil(224)));
                    if t_256x224 >= cu * 3 / 4 {
                        if let Some(s) = pick_first_supported(
                            &[
                                GemmStrategy::Asm256x224,
                                GemmStrategy::Asm128x128,
                                GemmStrategy::Asm256x128,
                                GemmStrategy::Tile128,
                            ],
                            m,
                            n,
                            batch,
                            caps,
                            include_tile64,
                        ) {
                            return Some(s);
                        }
                    }
                }
                // Mid-M deep-K BF16 prefill shapes (e.g. M=6656, N=176..512, K=6656..19968):
                // avoid AsmPersistSk128x64 wave-split overhead (N=512 K=19968: 488 -> 397 us,
                // N=176 K=19968: 223 -> 185 us, N=512 K=6656: 140 -> 119 us).
                // For ultra-deep K>=12288 at N>=256 (e.g. 6656x502x19968), AsmPersistSk256x256
                // beats Asm256x128 (360.6 vs 395.4 us).
                if (65..=512).contains(&n) && (4097..=8192).contains(&m) && k >= 4096 {
                    let prefs: &[GemmStrategy] = if n >= 256 && k >= 12288 {
                        &[
                            GemmStrategy::AsmPersistSk256x256,
                            GemmStrategy::Asm256x128,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Asm64x64,
                            GemmStrategy::Tile128,
                        ]
                    } else if n >= 256 {
                        &[
                            GemmStrategy::Asm256x128,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Asm64x64,
                            GemmStrategy::Tile128,
                        ]
                    } else {
                        &[
                            GemmStrategy::Asm128x64,
                            GemmStrategy::Db64x64,
                            GemmStrategy::Asm128x128,
                            GemmStrategy::Tile128,
                        ]
                    };
                    if let Some(s) = pick_first_supported(prefs, m, n, batch, caps, include_tile64) {
                        return Some(s);
                    }
                }
            }
            // Underfilled non-square shapes (3584x512, 4096x256) prefer Db64x64 (2 WGs/CU,
            // validated 1.07x vs ROCm on 4096x256 f16 and 57.7 us vs 70.4 us on 3584x512 bf16)
            // ahead of AsmPersistSk128x64.
            // Deep-K underfilled skinny-N shapes (e.g. M=173 down_proj/qkv/o_proj) spill into
            // a partial Wave-2 at 64x64 and prefer AsmPersistSk128x64 ahead of Db64x64.
            let cu_sk = u64::from(key.cu_count.max(304));
            let tiles_128x64 = u64::from(m.div_ceil(128)).saturating_mul(u64::from(n.div_ceil(64)));
            let tiles_64x64 = u64::from(m.div_ceil(64)).saturating_mul(u64::from(n.div_ceil(64)));
            if key.ta == 1
                && key.tb == 0
                && batch == 1
                && matches!(key.prec_tag, 1 | 2)
                && m >= 256
                && n >= 128
                && k >= 1024
                && ((n <= 512 && m <= 8192) || (m <= 512 && n <= 8192))
                && tiles_128x64 < cu_sk
            {
                let prefer_persist_sk = (128..=256).contains(&n)
                    && (2048..=8192).contains(&m)
                    && k >= 6144
                    && tiles_64x64 > cu_sk
                    && tiles_64x64 < cu_sk * 2;
                let prefs: &[GemmStrategy] = if prefer_persist_sk {
                    &[
                        GemmStrategy::AsmPersistSk128x64,
                        GemmStrategy::Db64x64,
                        GemmStrategy::Asm64x64,
                        GemmStrategy::Asm128x64,
                        GemmStrategy::PersistStreamK,
                        GemmStrategy::StreamK,
                        GemmStrategy::Tile128,
                    ]
                } else {
                    &[
                        GemmStrategy::Db64x64,
                        GemmStrategy::AsmPersistSk128x64,
                        GemmStrategy::Asm64x64,
                        GemmStrategy::Asm128x64,
                        GemmStrategy::PersistStreamK,
                        GemmStrategy::StreamK,
                        GemmStrategy::Tile128,
                    ]
                };
                if let Some(s) = pick_first_supported(prefs, m, n, batch, caps, include_tile64) {
                    return Some(s);
                }
            }
            if key.ta == 1
                && key.tb == 0
                && batch == 1
                && ((((n <= 512 && (256..=8192).contains(&m))
                    || (m <= 512 && (256..=8192).contains(&n)))
                    && tiles_128x64 < u64::from(key.cu_count.max(304)))
                    || ((1024..=2048).contains(&m)
                        && (1024..=2048).contains(&n)
                        && ((m <= 1536 && n <= 1536) || k <= 1536)))
            {
                return pick_first_supported(
                    &[
                        GemmStrategy::Db128x128Fp8,
                        GemmStrategy::Asm64x64,
                        GemmStrategy::Asm128x64,
                        GemmStrategy::PersistStreamK,
                        GemmStrategy::StreamK,
                        GemmStrategy::Tile128,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            None
        }
        "gfx1201" | "gfx1200" => {
            // RDNA4 Radeon AI PRO R9700 / RX 9070 XT (64 CUs / 32 WGPs, Wave32 WGP mode):
            // Prefer native `.s` double-buffered WMMA microkernels (256x128 / 128x128 / 128x64 / 64x64)
            // ahead of LLVM IR fallbacks.
            let cu_goal = u64::from(key.cu_count.max(32)) / 2;
            let tiles_128x64 = u64::from(m.div_ceil(128))
                .saturating_mul(u64::from(n.div_ceil(64)))
                .saturating_mul(u64::from(batch.max(1)));
            if m >= 1024 && n >= 1024 && k >= 128 {
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm256x128,
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Asm128x64,
                        GemmStrategy::Tile256,
                        GemmStrategy::Tile128,
                        GemmStrategy::Skinny128x64,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            if m >= 128 && (64..=512).contains(&n) && k >= 256 && tiles_128x64 >= cu_goal {
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm128x64,
                        GemmStrategy::Asm64x64,
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Skinny128x64,
                        GemmStrategy::Tile128,
                        GemmStrategy::Tile256,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            if m >= 128 && n > 512 && k >= 256 && tiles_128 >= cu_goal {
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Asm256x128,
                        GemmStrategy::Asm128x64,
                        GemmStrategy::Asm64x64,
                        GemmStrategy::Tile128,
                        GemmStrategy::Skinny128x64,
                        GemmStrategy::Tile256,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            if m >= 64 && n >= 64 && k >= 64 {
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm64x64,
                        GemmStrategy::Asm128x64,
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Tile128,
                        GemmStrategy::Tile64,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            None
        }
        "gfx1151" | "gfx1150" => {
            // RDNA3.5 Strix Halo (40 CUs): 40 128x128 tiles already saturate 100% of CUs.
            let cu = u64::from(key.cu_count.max(16));
            if m >= 128 && n >= 128 && k >= 128 && tiles_128 >= cu {
                return pick_first_supported(
                    &[GemmStrategy::Tile128, GemmStrategy::Tile64],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            None
        }
        "gfx1100" | "gfx1101" | "gfx1102" | "gfx1103" => {
            // RDNA3 RX 7900 XTX (96 CUs) & siblings: switch to 128x128 WMMA once >= 1 full wave fills CUs.
            let cu = u64::from(key.cu_count.max(12));
            if m >= 128 && n >= 128 && k >= 128 && tiles_128 >= cu {
                return pick_first_supported(
                    &[GemmStrategy::Tile128, GemmStrategy::Tile64],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            None
        }
        "gfx1030" => pick_first_supported(
            &[GemmStrategy::Tile64],
            m,
            n,
            batch,
            caps,
            include_tile64,
        ),
        _ => None,
    }
}

/// Returns `true` when `(isa_tag, cu_count)` corresponds to one of the hardware-benchmarked
/// baseline SKUs whose uncurated shapes fall through to `select_gemm_strategy`.
pub(crate) fn is_baseline_benchmarked_sku(isa_tag: &str, cu_count: u32) -> bool {
    matches!(
        (isa_tag, cu_count),
        ("gfx942", 304) | ("gfx950", 256 | 288) | ("gfx1201", 64)
    )
}

/// Geometry-parameterized Day-0 GEMM tile/strategy fallback keyed strictly by
/// `(isa_family, cu_count, lds_bytes_per_cu, num_xcc)` and problem shape `(m, n, k, batch)`,
/// enabling unseen `16`-CU APUs, `64`-CU workstation dGPUs, and `256+`-CU multi-XCC datacenter
/// GPUs to select occupancy-balanced small/medium/large tiles without a hardcoded per-SKU table.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_geometry_fallback_strategy(
    isa_family: IsaFamily,
    cu_count: u32,
    lds_bytes_per_cu: u32,
    num_xcc: u32,
    prec_tag: u8,
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    caps: GemmKernelCaps,
    include_tile64: bool,
) -> Option<GemmStrategy> {
    if prec_tag == 0 {
        return None;
    }
    let batch = batch.max(1);
    let cu = u64::from(cu_count.max(1));
    let xccs = u64::from(num_xcc.max(1));
    let has_large_lds = lds_bytes_per_cu >= 131_072; // >= 128 KiB/CU (e.g. 160 KiB CDNA4+)

    let tiles_64 = u64::from(m.div_ceil(SKINNY_64X64_MN))
        .saturating_mul(u64::from(n.div_ceil(SKINNY_64X64_MN)))
        .saturating_mul(u64::from(batch));
    let tiles_128x64 = u64::from(m.div_ceil(SKINNY_128X64_M))
        .saturating_mul(u64::from(n.div_ceil(SKINNY_128X64_N)))
        .saturating_mul(u64::from(batch));
    let tiles_128 = u64::from(m.div_ceil(TILE128_MN))
        .saturating_mul(u64::from(n.div_ceil(TILE128_MN)))
        .saturating_mul(u64::from(batch));
    let tiles_256 = u64::from(m.div_ceil(TILE256_M))
        .saturating_mul(u64::from(n.div_ceil(TILE256_N)))
        .saturating_mul(u64::from(batch));

    if isa_family == IsaFamily::RdnaSimt {
        return pick_first_supported(&[GemmStrategy::Tile64], m, n, batch, caps, include_tile64);
    }

    // Tier A: Small APU / compact GPU (`<= 24` CUs, e.g. 16-CU Day-0 APU).
    // Prioritize filling all CUs with low-VGPR / 2-WG-per-CU `64x64`, `128x64`, or `128x128` tiles
    // before considering heavy `256x224` tiles.
    if cu <= 24 && xccs == 1 {
        if tiles_128 < cu {
            if batch == 1 && k >= 256 {
                return pick_first_supported(
                    &[
                        GemmStrategy::PersistStreamK,
                        GemmStrategy::StreamK,
                        GemmStrategy::Skinny64x64,
                        GemmStrategy::Skinny128x64,
                        GemmStrategy::Tile64,
                        GemmStrategy::Tile128,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            return pick_first_supported(
                &[
                    GemmStrategy::Skinny64x64,
                    GemmStrategy::Tile64,
                    GemmStrategy::Skinny128x64,
                    GemmStrategy::Tile128,
                ],
                m,
                n,
                batch,
                caps,
                include_tile64,
            );
        }
        if n <= 512 && tiles_128x64 >= cu {
            return pick_first_supported(
                &[
                    GemmStrategy::Skinny128x64,
                    GemmStrategy::Tile128,
                    GemmStrategy::Tile64,
                ],
                m,
                n,
                batch,
                caps,
                include_tile64,
            );
        }
        if m >= 2048 && n >= 2048 && k >= 256 && tiles_256 >= 4 * cu {
            return pick_first_supported(
                &[
                    GemmStrategy::Tile128,
                    GemmStrategy::Tile256,
                    GemmStrategy::Tile64,
                ],
                m,
                n,
                batch,
                caps,
                include_tile64,
            );
        }
        return pick_first_supported(
            &[
                GemmStrategy::Tile128,
                GemmStrategy::Skinny128x64,
                GemmStrategy::Tile64,
            ],
            m,
            n,
            batch,
            caps,
            include_tile64,
        );
    }

    // Tier B: Multi-XCC Datacenter GPU (`>= 129` CUs or `>= 4` XCCs, e.g. 256–320+ CUs across 8 XCCs).
    if cu >= 129 || xccs >= 4 {
        let min_full_xccs = cu.max(xccs * 16);
        if m >= 2048 && n >= 2048 && k >= 128 {
            if isa_family == IsaFamily::CdnaMfma && has_large_lds {
                // >= 128 KiB LDS/CU unlocks 2-stage double-buffered Asm256x256 / Asm256x128.
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm256x256,
                        GemmStrategy::Asm256x224,
                        GemmStrategy::Asm256x128,
                        GemmStrategy::Tile256,
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Tile128,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            return pick_first_supported(
                &[
                    GemmStrategy::Asm256x224,
                    GemmStrategy::Asm256x256,
                    GemmStrategy::Tile256,
                    GemmStrategy::Asm128x128,
                    GemmStrategy::Tile128,
                ],
                m,
                n,
                batch,
                caps,
                include_tile64,
            );
        }
        if m >= 256 && tiles_128 >= (min_full_xccs * 3) / 4 {
            if has_large_lds && m >= 1024 && n >= 2048 {
                return pick_first_supported(
                    &[
                        GemmStrategy::Asm256x128,
                        GemmStrategy::Asm128x128,
                        GemmStrategy::Tile256,
                        GemmStrategy::Tile128,
                    ],
                    m,
                    n,
                    batch,
                    caps,
                    include_tile64,
                );
            }
            return pick_first_supported(
                &[
                    GemmStrategy::Asm128x128,
                    GemmStrategy::Asm128x64,
                    GemmStrategy::Tile128,
                    GemmStrategy::Skinny128x64,
                    GemmStrategy::Tile64,
                ],
                m,
                n,
                batch,
                caps,
                include_tile64,
            );
        }
        // Small-M prefill / decode batch on high-CU multi-XCC silicon: spread work across all XCCs
        // via 64x64 tiles or Stream-K / Persistent Stream-K K-splitting.
        if batch == 1 && k >= 512 && tiles_64 < min_full_xccs {
            return pick_first_supported(
                &[
                    GemmStrategy::Asm64x64,
                    GemmStrategy::PersistStreamK,
                    GemmStrategy::StreamK,
                    GemmStrategy::Skinny64x64,
                    GemmStrategy::Tile64,
                    GemmStrategy::Tile128,
                ],
                m,
                n,
                batch,
                caps,
                include_tile64,
            );
        }
        return pick_first_supported(
            &[
                GemmStrategy::Asm64x64,
                GemmStrategy::Asm128x64,
                GemmStrategy::Skinny64x64,
                GemmStrategy::PersistStreamK,
                GemmStrategy::StreamK,
                GemmStrategy::Tile128,
                GemmStrategy::Tile64,
            ],
            m,
            n,
            batch,
            caps,
            include_tile64,
        );
    }

    // Tier C: Workstation / Mid-range dGPU (`25..=128` CUs, e.g. 64-CU Day-0 workstation GPU).
    let half_cu = (cu / 2).max(16);
    if m >= 1024 && n >= 1024 && k >= 128 && tiles_256 >= half_cu / 2 {
        if isa_family == IsaFamily::CdnaMfma {
            let prefs: &[GemmStrategy] = if has_large_lds {
                &[
                    GemmStrategy::Asm256x256,
                    GemmStrategy::Asm256x224,
                    GemmStrategy::Tile256,
                    GemmStrategy::Asm128x128,
                    GemmStrategy::Tile128,
                ]
            } else {
                &[
                    GemmStrategy::Asm256x224,
                    GemmStrategy::Tile256,
                    GemmStrategy::Asm128x128,
                    GemmStrategy::Tile128,
                ]
            };
            return pick_first_supported(prefs, m, n, batch, caps, include_tile64);
        }
        return pick_first_supported(
            &[
                GemmStrategy::Tile256,
                GemmStrategy::Tile128,
                GemmStrategy::Skinny128x64,
                GemmStrategy::Tile64,
            ],
            m,
            n,
            batch,
            caps,
            include_tile64,
        );
    }
    if m >= 128 && (64..=512).contains(&n) && k >= 256 && tiles_128x64 >= half_cu {
        return pick_first_supported(
            &[
                GemmStrategy::Skinny128x64,
                GemmStrategy::Asm128x64,
                GemmStrategy::Tile128,
                GemmStrategy::Tile64,
            ],
            m,
            n,
            batch,
            caps,
            include_tile64,
        );
    }
    if m >= 128 && tiles_128 >= half_cu {
        return pick_first_supported(
            &[
                GemmStrategy::Asm128x128,
                GemmStrategy::Tile128,
                GemmStrategy::Skinny128x64,
                GemmStrategy::Tile64,
            ],
            m,
            n,
            batch,
            caps,
            include_tile64,
        );
    }
    if batch == 1 && k >= 256 && tiles_128 < cu {
        return pick_first_supported(
            &[
                GemmStrategy::PersistStreamK,
                GemmStrategy::StreamK,
                GemmStrategy::Skinny64x64,
                GemmStrategy::Tile64,
                GemmStrategy::Tile128,
            ],
            m,
            n,
            batch,
            caps,
            include_tile64,
        );
    }
    pick_first_supported(
        &[
            GemmStrategy::Skinny64x64,
            GemmStrategy::Tile128,
            GemmStrategy::Tile64,
        ],
        m,
        n,
        batch,
        caps,
        include_tile64,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day0_device_names_normalize_to_closest_isa_family_tag() {
        assert_eq!(
            parse_isa_tag_from_device_name("AMD GPU (gfx1152)", false),
            "gfx1151"
        );
        assert_eq!(
            parse_isa_tag_from_device_name("AMD GPU (gfx1250)", false),
            "gfx1201"
        );
        assert_eq!(
            parse_isa_tag_from_device_name("AMD GPU (gfx960)", false),
            "gfx950"
        );
        assert_eq!(
            parse_isa_tag_from_device_name("AMD GPU (gfx1034)", true),
            "gfx1030"
        );
        assert_eq!(IsaFamily::from_isa_tag("gfx960"), IsaFamily::CdnaMfma);
        assert_eq!(IsaFamily::from_isa_tag("gfx1152"), IsaFamily::RdnaWmma);
        assert_eq!(IsaFamily::from_isa_tag("gfx1034"), IsaFamily::RdnaSimt);
    }

    #[test]
    fn geometry_fallback_scales_across_16cu_apu_64cu_workstation_and_320cu_multi_xcc() {
        let rdna_full_caps = GemmKernelCaps {
            has_256: true,
            has_128: true,
            has_skinny_128x64: true,
            has_skinny_64x64: true,
            has_persist_sk: true,
            has_sk: true,
            ..Default::default()
        };

        // 1. 16-CU Day-0 APU (`RdnaWmma`, 16 CUs, 64 KiB LDS, 1 XCC):
        //    - Small `128x512x4096` (`4` 128x128 tiles < 16 CUs) splits K via PersistStreamK.
        //    - Medium `512x4096x4096` (`128` 128x128 tiles) and `4096^3` select 2-WG/CU `Tile128`
        //      instead of over-committing VGPRs on `Tile256`.
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::RdnaWmma,
                16,
                65_536,
                1,
                1,
                128,
                512,
                4096,
                1,
                rdna_full_caps,
                true,
            ),
            Some(GemmStrategy::PersistStreamK)
        );
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::RdnaWmma,
                16,
                65_536,
                1,
                1,
                512,
                4096,
                4096,
                1,
                rdna_full_caps,
                true,
            ),
            Some(GemmStrategy::Tile128)
        );
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::RdnaWmma,
                16,
                65_536,
                1,
                1,
                4096,
                4096,
                4096,
                1,
                rdna_full_caps,
                true,
            ),
            Some(GemmStrategy::Tile128)
        );

        // 2. 64-CU Day-0 workstation dGPU (`RdnaWmma`, 64 CUs, 64 KiB LDS, 1 XCC):
        //    - Large `4096^3` selects `Tile256`;
        //    - Tall-skinny `4096x256x4096` selects `Skinny128x64`;
        //    - Medium prefill `512x4096x4096` selects `Tile128`;
        //    - Small `128x1024x4096` (`8` 128x128 tiles < 64 CUs) selects `PersistStreamK`.
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::RdnaWmma,
                64,
                65_536,
                1,
                1,
                4096,
                4096,
                4096,
                1,
                rdna_full_caps,
                true,
            ),
            Some(GemmStrategy::Tile256)
        );
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::RdnaWmma,
                64,
                65_536,
                1,
                1,
                4096,
                256,
                4096,
                1,
                rdna_full_caps,
                true,
            ),
            Some(GemmStrategy::Skinny128x64)
        );
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::RdnaWmma,
                64,
                65_536,
                1,
                1,
                512,
                4096,
                4096,
                1,
                rdna_full_caps,
                true,
            ),
            Some(GemmStrategy::Tile128)
        );
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::RdnaWmma,
                64,
                65_536,
                1,
                1,
                128,
                1024,
                4096,
                1,
                rdna_full_caps,
                true,
            ),
            Some(GemmStrategy::PersistStreamK)
        );

        // 3. 320-CU Day-0 multi-XCC CDNA GPU (`CdnaMfma`, 320 CUs, 8 XCCs):
        //    - With `160 KiB` LDS (`163_840` B), `4096^3` selects 2-stage `Asm256x256`;
        //    - With `64 KiB` LDS (`65_536` B), `4096^3` selects single-stage `Asm256x224`;
        //    - FFN prefill `512x14336x4096` (`448` WGs >= 240 threshold) selects `Asm128x128`;
        //    - Short prefill `128x4096x4096` (`128` 64x64 WGs < 320 CUs) selects `Asm64x64` / `PersistStreamK`.
        let cdna_caps = GemmKernelCaps {
            has_asm_256x256: true,
            has_asm_256: true,
            has_asm_256x128: true,
            has_asm_128: true,
            has_asm_128x64: true,
            has_asm_64x64: true,
            has_256: true,
            has_128: true,
            has_persist_sk: true,
            has_sk: true,
            ..Default::default()
        };
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::CdnaMfma,
                320,
                163_840,
                8,
                2,
                4096,
                4096,
                4096,
                1,
                cdna_caps,
                true,
            ),
            Some(GemmStrategy::Asm256x256)
        );
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::CdnaMfma,
                320,
                65_536,
                8,
                2,
                4096,
                4096,
                4096,
                1,
                cdna_caps,
                true,
            ),
            Some(GemmStrategy::Asm256x224)
        );
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::CdnaMfma,
                320,
                163_840,
                8,
                2,
                512,
                14336,
                4096,
                1,
                cdna_caps,
                true,
            ),
            Some(GemmStrategy::Asm128x128)
        );
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::CdnaMfma,
                320,
                163_840,
                8,
                2,
                128,
                4096,
                4096,
                1,
                GemmKernelCaps {
                    has_asm_64x64: false,
                    ..cdna_caps
                },
                true,
            ),
            Some(GemmStrategy::PersistStreamK)
        );

        // 4. Non-matrix-core SIMT (`RdnaSimt`) always selects padded-LDS `Tile64`.
        assert_eq!(
            select_geometry_fallback_strategy(
                IsaFamily::RdnaSimt,
                40,
                65_536,
                1,
                1,
                4096,
                4096,
                4096,
                1,
                rdna_full_caps,
                true,
            ),
            Some(GemmStrategy::Tile64)
        );
    }

    #[test]
    fn gfx942_tail_cliff_shapes_prefer_persist_sk_without_moving_tuned_shapes() {
        let caps = GemmKernelCaps {
            has_asm_256x256: true,
            has_asm_256: true,
            has_asm_256x128: true,
            has_asm_128: true,
            has_asm_128x64: true,
            has_asm_64x64: true,
            has_sk_32x16: true,
            has_sk_64x16: true,
            has_sk_32x64: true,
            has_sk_32x128: true,
            has_sk_128x32: true,
            has_sk_db_64x64: true,
            has_asm_persist_sk_128x64: true,
            has_asm_persist_sk_256x256: true,
            has_256: true,
            has_128: true,
            has_persist_sk: true,
            has_sk: true,
            ..Default::default()
        };
        let pick = |m, n, k| {
            let key = AutotuneKey {
                isa_tag: "gfx942",
                cu_count: 304,
                prec_tag: 2,
                ta: 1,
                tb: 0,
                m_bucket: canonical_m_bucket(m),
                n,
                k,
            };
            lookup_curated_sku_strategy(key, m, n, k, 1, caps, true)
        };
        assert_eq!(pick(39936, 16, 6656), Some(GemmStrategy::Skinny32x16));
        assert_eq!(pick(6656, 16, 19968), Some(GemmStrategy::Skinny32x16));
        assert_eq!(pick(4096, 16, 6656), Some(GemmStrategy::Skinny32x16));
        assert_eq!(pick(32, 16, 6656), Some(GemmStrategy::Skinny32x16));
        assert_eq!(pick(39936, 32, 6656), Some(GemmStrategy::AsmPersistSk128x64));
        // v33 MI300X small-prefill sweep winners (avoiding >2-wave AsmPersistSk128x64 slowdowns).
        assert_eq!(pick(39936, 512, 6656), Some(GemmStrategy::AsmPersistSk256x256));
        assert_eq!(pick(39936, 173, 6656), Some(GemmStrategy::Asm128x64));
        assert_eq!(pick(39936, 176, 6656), Some(GemmStrategy::Asm128x64));
        assert_eq!(pick(39936, 1963, 6656), Some(GemmStrategy::Asm256x224));
        assert_eq!(pick(16384, 512, 6656), Some(GemmStrategy::Asm256x128));
        assert_eq!(pick(6656, 512, 19968), Some(GemmStrategy::AsmPersistSk256x256));
        assert_eq!(pick(6656, 502, 19968), Some(GemmStrategy::AsmPersistSk256x256));
        assert_eq!(pick(6656, 512, 6656), Some(GemmStrategy::Asm256x128));
        assert_eq!(pick(6656, 173, 19968), Some(GemmStrategy::Asm128x64));
        assert_eq!(pick(6656, 176, 6656), Some(GemmStrategy::Asm128x64));
        // Untouched by curated table — fall through to `select_gemm_strategy` (Asm256x128 / Asm128x128).
        assert_eq!(pick(18944, 512, 4096), None);
        assert_eq!(pick(14336, 512, 4096), None);
        assert_eq!(pick(4096, 256, 4096), Some(GemmStrategy::Db64x64));
        assert_eq!(pick(3584, 512, 3584), Some(GemmStrategy::Db64x64));
    }
}
