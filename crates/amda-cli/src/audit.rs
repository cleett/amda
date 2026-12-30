//! Offline zero-GPU binary, `.so`, directory, and Python virtualenv compatibility auditor
//! (`amda audit`, `docs/ZERO_DAY_PLAN.md` §5, Issue #215).

use amda_compiler::{
    compile_tier0_native, emit_llvm_ir, extract_and_link_rdc_ptx_from_nv_fatbin_section,
    fingerprint_ggml_fattn_tile, fingerprint_ggml_mmq, fingerprint_ggml_mmq_few_with_ir,
    fingerprint_ggml_mmvq, fingerprint_ggml_quantize_q8_1, fingerprint_ggml_rms_norm_f32,
    isa_lds_bytes_per_cu, llvm_toolchain::read_external_llvm_env_lock, parse_ptx,
    scan_fatbin_stream, select_tier, tier1_has_external_llvm, unpack_fatbin, validate_llvm_ir,
    CompileTier, Compiler, IrKernel, LlvmToolchain, TierPolicy,
};
use amda_elf::{
    inspect_host_elf64, parse_hsaco, ElfError, HostElfInspection, IsaTarget, EM_AARCH64, EM_X86_64,
    ET_DYN, ET_EXEC,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{Cursor, Read as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

include!(concat!(env!("OUT_DIR"), "/builtin_amda_exports.rs"));

/// Default multi-SKU audit target matrix covering CDNA3, CDNA4, RDNA4, RDNA3, and RDNA2.
pub const DEFAULT_AUDIT_TARGETS: &[IsaTarget] = &[
    IsaTarget::Gfx942,
    IsaTarget::Gfx950,
    IsaTarget::Gfx1201,
    IsaTarget::Gfx1100,
    IsaTarget::Gfx1030,
];

const FATBIN_MAGIC_LE: [u8; 4] = 0xBA55_ED50u32.to_le_bytes();
const FATBIN_KIND_PTX: u16 = 1;
const FATBIN_KIND_ELF: u16 = 2;
const FATBIN_KIND_AMDGPU_ELF: u16 = 0x414D;

const STATIC_CUDART_REMEDIATION: &str =
    "LD_PRELOAD=/opt/amda/lib/libcudart.so.12 (or rebuild with -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared; see #33)";

/// CLI configuration for `amda audit`.
#[derive(Debug, Clone)]
pub struct AuditOptions {
    pub paths: Vec<PathBuf>,
    pub targets: Vec<IsaTarget>,
    pub shim_dir: Option<PathBuf>,
    pub tier0_only: bool,
    pub jobs: Option<usize>,
    pub json: bool,
    pub output_file: Option<PathBuf>,
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self {
            paths: Vec::new(),
            targets: DEFAULT_AUDIT_TARGETS.to_vec(),
            shim_dir: None,
            tier0_only: false,
            jobs: None,
            json: false,
            output_file: None,
        }
    }
}

/// An undefined CUDA-ecosystem symbol not exported by AMDA's drop-in shims.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingSymbolEntry {
    pub symbol: String,
    pub files: Vec<String>,
}

/// A binary importing `cuGetExportTable` without dynamic `DT_NEEDED: libcudart.so*` (#33).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticCudartEntry {
    pub file: String,
    pub remediation: String,
}

/// Aggregated fatbin container inventory across all scanned ELFs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FatbinInventory {
    pub total: usize,
    pub ptx_fatbins: usize,
    pub sass_only_fatbins: usize,
    pub amdgpu_elf_fatbins: usize,
    pub ptx_archs: Vec<String>,
    pub sass_archs: Vec<String>,
}

/// A SASS-only `.so` belonging to one of AMDA's shimmed PyPI wheels (`amda python-setup`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShimmedSassWheelEntry {
    pub file: String,
    pub wheel: String,
    pub fatbins: usize,
    pub sass_archs: Vec<String>,
    pub note: String,
}

/// An unshimmed SASS-only binary lacking portable PTX or native AMDGPU code objects (fatal).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnshimmedSassEntry {
    pub file: String,
    pub fatbins: usize,
    pub sass_archs: Vec<String>,
}

/// A kernel recognized by AMDA's structural `ggml_fingerprint` matcher.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct FingerprintedKernelEntry {
    pub kernel: String,
    pub family: String,
}

/// A kernel exhibiting VGPR/AGPR scratch spill (`private_segment_fixed_size > 0`) or static LDS overflow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LdsSpillEntry {
    pub target: String,
    pub kernel: String,
    pub lds_bytes: u32,
    pub lds_limit_bytes: u32,
    pub private_segment_fixed_size: u32,
}

/// Per-ISA PTX dry-compilation and resource summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerIsaPtxSummary {
    pub target: String,
    pub modules_total: usize,
    pub modules_passed: usize,
    pub kernels_compiled: usize,
    pub zero_spill_kernels: usize,
    pub spilled_kernels: usize,
    pub max_lds_bytes: u32,
    pub lds_limit_bytes: u32,
}

/// A PTX parsing, SSA IR lowering, or Tier 0/1 codegen failure on a target ISA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxCompileErrorEntry {
    pub target: String,
    pub source: String,
    pub error: String,
}

/// Complete structured compatibility audit report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditReport {
    pub files_scanned: usize,
    pub targets: Vec<String>,
    pub tier0_only: bool,
    pub shim_dir: Option<String>,
    pub amda_exported_symbol_count: usize,
    pub cuda_symbols_checked: usize,
    pub cuda_symbols_resolved: usize,
    pub missing_symbols: Vec<MissingSymbolEntry>,
    pub static_cudart_binaries: Vec<StaticCudartEntry>,
    pub fatbins: FatbinInventory,
    pub shimmed_sass_wheels: Vec<ShimmedSassWheelEntry>,
    pub unshimmed_sass_only: Vec<UnshimmedSassEntry>,
    pub ptx_modules_unique: usize,
    pub fingerprinted_kernels: Vec<FingerprintedKernelEntry>,
    pub lds_spill_kernels: Vec<LdsSpillEntry>,
    pub per_isa_ptx: Vec<PerIsaPtxSummary>,
    pub ptx_compile_errors: Vec<PtxCompileErrorEntry>,
}

impl AuditReport {
    /// Returns `true` when all symbol closure, fatbin PTX/shim, and PTX dry-compile gates pass.
    pub fn passed(&self) -> bool {
        self.missing_symbols.is_empty()
            && self.unshimmed_sass_only.is_empty()
            && self.ptx_compile_errors.is_empty()
    }

    /// Formats the report as deterministic RFC 8259 JSON without external crates.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"passed\": {},", self.passed());
        let _ = writeln!(out, "  \"files_scanned\": {},", self.files_scanned);

        out.push_str("  \"targets\": [");
        write_json_str_list_inline(&mut out, &self.targets);
        out.push_str("],\n");

        let _ = writeln!(out, "  \"tier0_only\": {},", self.tier0_only);
        match &self.shim_dir {
            Some(dir) => {
                out.push_str("  \"shim_dir\": ");
                write_json_escaped_str(&mut out, dir);
                out.push_str(",\n");
            }
            None => out.push_str("  \"shim_dir\": null,\n"),
        }
        let _ = writeln!(
            out,
            "  \"amda_exported_symbol_count\": {},",
            self.amda_exported_symbol_count
        );
        let _ = writeln!(
            out,
            "  \"cuda_symbols_checked\": {},",
            self.cuda_symbols_checked
        );
        let _ = writeln!(
            out,
            "  \"cuda_symbols_resolved\": {},",
            self.cuda_symbols_resolved
        );

        // missing_symbols
        if self.missing_symbols.is_empty() {
            out.push_str("  \"missing_symbols\": [],\n");
        } else {
            out.push_str("  \"missing_symbols\": [\n");
            for (idx, item) in self.missing_symbols.iter().enumerate() {
                out.push_str("    {\"symbol\": ");
                write_json_escaped_str(&mut out, &item.symbol);
                out.push_str(", \"files\": [");
                write_json_str_list_inline(&mut out, &item.files);
                out.push_str("]}");
                if idx + 1 < self.missing_symbols.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ],\n");
        }

        // static_cudart_binaries
        if self.static_cudart_binaries.is_empty() {
            out.push_str("  \"static_cudart_binaries\": [],\n");
        } else {
            out.push_str("  \"static_cudart_binaries\": [\n");
            for (idx, item) in self.static_cudart_binaries.iter().enumerate() {
                out.push_str("    {\"file\": ");
                write_json_escaped_str(&mut out, &item.file);
                out.push_str(", \"remediation\": ");
                write_json_escaped_str(&mut out, &item.remediation);
                out.push('}');
                if idx + 1 < self.static_cudart_binaries.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ],\n");
        }

        // fatbins
        out.push_str("  \"fatbins\": {\n");
        let _ = writeln!(out, "    \"total\": {},", self.fatbins.total);
        let _ = writeln!(out, "    \"ptx_fatbins\": {},", self.fatbins.ptx_fatbins);
        let _ = writeln!(
            out,
            "    \"sass_only_fatbins\": {},",
            self.fatbins.sass_only_fatbins
        );
        let _ = writeln!(
            out,
            "    \"amdgpu_elf_fatbins\": {},",
            self.fatbins.amdgpu_elf_fatbins
        );
        out.push_str("    \"ptx_archs\": [");
        write_json_str_list_inline(&mut out, &self.fatbins.ptx_archs);
        out.push_str("],\n");
        out.push_str("    \"sass_archs\": [");
        write_json_str_list_inline(&mut out, &self.fatbins.sass_archs);
        out.push_str("]\n  },\n");

        // shimmed_sass_wheels
        if self.shimmed_sass_wheels.is_empty() {
            out.push_str("  \"shimmed_sass_wheels\": [],\n");
        } else {
            out.push_str("  \"shimmed_sass_wheels\": [\n");
            for (idx, item) in self.shimmed_sass_wheels.iter().enumerate() {
                out.push_str("    {\"file\": ");
                write_json_escaped_str(&mut out, &item.file);
                out.push_str(", \"wheel\": ");
                write_json_escaped_str(&mut out, &item.wheel);
                let _ = write!(out, ", \"fatbins\": {}, \"sass_archs\": [", item.fatbins);
                write_json_str_list_inline(&mut out, &item.sass_archs);
                out.push_str("], \"note\": ");
                write_json_escaped_str(&mut out, &item.note);
                out.push('}');
                if idx + 1 < self.shimmed_sass_wheels.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ],\n");
        }

        // unshimmed_sass_only
        if self.unshimmed_sass_only.is_empty() {
            out.push_str("  \"unshimmed_sass_only\": [],\n");
        } else {
            out.push_str("  \"unshimmed_sass_only\": [\n");
            for (idx, item) in self.unshimmed_sass_only.iter().enumerate() {
                out.push_str("    {\"file\": ");
                write_json_escaped_str(&mut out, &item.file);
                let _ = write!(out, ", \"fatbins\": {}, \"sass_archs\": [", item.fatbins);
                write_json_str_list_inline(&mut out, &item.sass_archs);
                out.push_str("]}");
                if idx + 1 < self.unshimmed_sass_only.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ],\n");
        }

        let _ = writeln!(out, "  \"ptx_modules_unique\": {},", self.ptx_modules_unique);

        // fingerprinted_kernels
        if self.fingerprinted_kernels.is_empty() {
            out.push_str("  \"fingerprinted_kernels\": [],\n");
        } else {
            out.push_str("  \"fingerprinted_kernels\": [\n");
            for (idx, item) in self.fingerprinted_kernels.iter().enumerate() {
                out.push_str("    {\"kernel\": ");
                write_json_escaped_str(&mut out, &item.kernel);
                out.push_str(", \"family\": ");
                write_json_escaped_str(&mut out, &item.family);
                out.push('}');
                if idx + 1 < self.fingerprinted_kernels.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ],\n");
        }

        // lds_spill_kernels
        if self.lds_spill_kernels.is_empty() {
            out.push_str("  \"lds_spill_kernels\": [],\n");
        } else {
            out.push_str("  \"lds_spill_kernels\": [\n");
            for (idx, item) in self.lds_spill_kernels.iter().enumerate() {
                out.push_str("    {\"target\": ");
                write_json_escaped_str(&mut out, &item.target);
                out.push_str(", \"kernel\": ");
                write_json_escaped_str(&mut out, &item.kernel);
                let _ = write!(
                    out,
                    ", \"lds_bytes\": {}, \"lds_limit_bytes\": {}, \"private_segment_fixed_size\": {}}}",
                    item.lds_bytes, item.lds_limit_bytes, item.private_segment_fixed_size
                );
                if idx + 1 < self.lds_spill_kernels.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ],\n");
        }

        // per_isa_ptx
        if self.per_isa_ptx.is_empty() {
            out.push_str("  \"per_isa_ptx\": [],\n");
        } else {
            out.push_str("  \"per_isa_ptx\": [\n");
            for (idx, item) in self.per_isa_ptx.iter().enumerate() {
                out.push_str("    {\"target\": ");
                write_json_escaped_str(&mut out, &item.target);
                let _ = write!(
                    out,
                    ", \"modules_total\": {}, \"modules_passed\": {}, \"kernels_compiled\": {}, \"zero_spill_kernels\": {}, \"spilled_kernels\": {}, \"max_lds_bytes\": {}, \"lds_limit_bytes\": {}}}",
                    item.modules_total,
                    item.modules_passed,
                    item.kernels_compiled,
                    item.zero_spill_kernels,
                    item.spilled_kernels,
                    item.max_lds_bytes,
                    item.lds_limit_bytes
                );
                if idx + 1 < self.per_isa_ptx.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ],\n");
        }

        // ptx_compile_errors
        if self.ptx_compile_errors.is_empty() {
            out.push_str("  \"ptx_compile_errors\": []\n");
        } else {
            out.push_str("  \"ptx_compile_errors\": [\n");
            for (idx, item) in self.ptx_compile_errors.iter().enumerate() {
                out.push_str("    {\"target\": ");
                write_json_escaped_str(&mut out, &item.target);
                out.push_str(", \"source\": ");
                write_json_escaped_str(&mut out, &item.source);
                out.push_str(", \"error\": ");
                write_json_escaped_str(&mut out, &item.error);
                out.push('}');
                if idx + 1 < self.ptx_compile_errors.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ]\n");
        }

        out.push('}');
        out
    }

    /// Formats a clear human-readable compatibility audit report.
    pub fn to_human_string(&self) -> String {
        let mut out = String::with_capacity(1536);
        let status = if self.passed() { "PASS" } else { "FAIL" };
        let _ = writeln!(out, "AMDA Offline 0-Day Compatibility Audit [{status}]");
        out.push_str("===============================================\n");
        let _ = writeln!(out, "Files scanned     : {}", self.files_scanned);
        let _ = writeln!(
            out,
            "Shim exports      : {} symbols (shim_dir={})",
            self.amda_exported_symbol_count,
            self.shim_dir.as_deref().unwrap_or("builtin-manifest")
        );
        let _ = writeln!(
            out,
            "CUDA symbols      : {}/{} resolved ({} missing)",
            self.cuda_symbols_resolved,
            self.cuda_symbols_checked,
            self.missing_symbols.len()
        );
        for m in &self.missing_symbols {
            let _ = writeln!(
                out,
                "  [MISSING] {} (referenced by: {})",
                m.symbol,
                m.files.join(", ")
            );
        }

        if !self.static_cudart_binaries.is_empty() {
            let _ = writeln!(
                out,
                "Static cudart (#33): {} warning(s)",
                self.static_cudart_binaries.len()
            );
            for w in &self.static_cudart_binaries {
                let _ = writeln!(
                    out,
                    "  [WARN #33] {} imports cuGetExportTable without libcudart.so -> hint: {}",
                    w.file, w.remediation
                );
            }
        }

        let ptx_archs = if self.fatbins.ptx_archs.is_empty() {
            "none".to_owned()
        } else {
            self.fatbins.ptx_archs.join(", ")
        };
        let sass_archs = if self.fatbins.sass_archs.is_empty() {
            "none".to_owned()
        } else {
            self.fatbins.sass_archs.join(", ")
        };
        let _ = writeln!(
            out,
            "Fatbins           : {} total ({} PTX [{}], {} SASS-only [{}], {} AMDGPU ELF)",
            self.fatbins.total,
            self.fatbins.ptx_fatbins,
            ptx_archs,
            self.fatbins.sass_only_fatbins,
            sass_archs,
            self.fatbins.amdgpu_elf_fatbins
        );
        if !self.shimmed_sass_wheels.is_empty() {
            let _ = writeln!(
                out,
                "Shimmed wheels    : {} (non-fatal; `amda python-setup` routes via amda_wheel_shims.pth)",
                self.shimmed_sass_wheels.len()
            );
            for s in &self.shimmed_sass_wheels {
                let _ = writeln!(
                    out,
                    "  [SHIMMED] {} ({}, {} fatbin(s) [{}])",
                    s.file,
                    s.wheel,
                    s.fatbins,
                    s.sass_archs.join(", ")
                );
            }
        }
        for u in &self.unshimmed_sass_only {
            let _ = writeln!(
                out,
                "  [UNSHIMMED SASS-ONLY] {} ({} fatbin(s) [{}])",
                u.file,
                u.fatbins,
                u.sass_archs.join(", ")
            );
        }

        let _ = writeln!(
            out,
            "PTX dry-compile   : {} unique module(s), {} IR-fingerprinted kernel(s), mode={}",
            self.ptx_modules_unique,
            self.fingerprinted_kernels.len(),
            if self.tier0_only {
                "tier0-only"
            } else {
                "tier0+tier1"
            }
        );
        for isa in &self.per_isa_ptx {
            let pct = if isa.modules_total == 0 {
                100.0
            } else {
                100.0 * (isa.modules_passed as f64) / (isa.modules_total as f64)
            };
            let _ = writeln!(
                out,
                "  [{:<7}] modules={}/{} ({:.1}%), kernels={}, zero_spill={}/{}, max_lds={}/{} B",
                isa.target,
                isa.modules_passed,
                isa.modules_total,
                pct,
                isa.kernels_compiled,
                isa.zero_spill_kernels,
                isa.kernels_compiled,
                isa.max_lds_bytes,
                isa.lds_limit_bytes
            );
        }
        for err in &self.ptx_compile_errors {
            let _ = writeln!(
                out,
                "  [PTX ERROR {}] {}: {}",
                err.target, err.source, err.error
            );
        }

        out
    }
}

fn write_json_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_str_list_inline(out: &mut String, items: &[String]) {
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write_json_escaped_str(out, item);
    }
}

/// Returns `true` when `sym` belongs to a CUDA Driver, Runtime, cuBLAS, cuDNN, cuFFT,
/// cuRAND, NCCL, NVRTC, NVML, or NVTX C-ABI namespace, without false-positiving on C/POSIX/Python
/// symbols such as `current_*`, `cursor_*`, `custom_*`, `curl_*`, or `curses_*`.
pub fn is_cuda_ecosystem_symbol(sym: &str) -> bool {
    if let Some(rest) = sym.strip_prefix("cu") {
        if rest
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_uppercase() || *b == b'_')
        {
            return true;
        }
    }
    sym.starts_with("cuda")
        || sym.starts_with("__cuda")
        || sym.starts_with("cublas")
        || sym.starts_with("cudnn")
        || sym.starts_with("cufft")
        || sym.starts_with("curand")
        || sym.starts_with("nccl")
        || sym.starts_with("nvrtc")
        || sym.starts_with("nvvm")
        || sym.starts_with("nvJitLink")
        || sym.starts_with("nvml")
        || sym.starts_with("nvtx")
}

/// Classifies whether a SASS-only `.so` path belongs to one of AMDA's shimmed PyPI wheel families
/// (including `vllm`'s `sm_90`/`sm_100` capability-gated optional extensions that fall back to Triton on `sm_89`).
pub fn classify_shimmed_sass_wheel_path(path: &Path) -> Option<&'static str> {
    let norm = path.to_string_lossy().replace('\\', "/");
    if norm.contains("flash_attn") {
        Some("flash_attn")
    } else if norm.contains("vllm/_C") {
        Some("vllm/_C")
    } else if norm.contains("vllm/_moe_C") {
        Some("vllm/_moe_C")
    } else if norm.contains("vllm/_deepselect_C")
        || norm.contains("vllm/_flashkda_C")
        || norm.contains("vllm/_flashmla_C")
        || norm.contains("vllm/_flashmla_extension_C")
        || norm.contains("vllm/vllm_flash_attn/")
        || norm.contains("vllm/third_party/deep_gemm/")
    {
        Some("vllm")
    } else if norm.contains("sgl_kernel") {
        Some("sgl_kernel")
    } else if norm.contains("bitsandbytes") {
        Some("bitsandbytes")
    } else if norm.contains("xformers") {
        Some("xformers")
    } else {
        None
    }
}

fn parse_targets_csv(csv: &str) -> Result<Vec<IsaTarget>, String> {
    let mut out = Vec::new();
    for tok in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let isa = IsaTarget::from_str(tok).map_err(|_| format!("unsupported ISA target '{tok}'"))?;
        if !out.contains(&isa) {
            out.push(isa);
        }
    }
    if out.is_empty() {
        return Err("empty --targets list".to_owned());
    }
    Ok(out)
}

/// Parses CLI arguments for `amda audit`. Returns `Ok(None)` when `--help` / `-h` was printed.
pub fn parse_audit_args(args: &[String]) -> Result<Option<AuditOptions>, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "USAGE: amda audit <path>... [--targets gfx942,gfx950,gfx1201,gfx1100,gfx1030] [--shim-dir <dir>] [--tier0-only] [--jobs <N>] [--json] [-o <report.json>]"
        );
        return Ok(None);
    }

    let mut opts = AuditOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--targets" | "--target" => {
                i += 1;
                let v = args.get(i).ok_or("missing value after --targets")?;
                opts.targets = parse_targets_csv(v)?;
            }
            _ if arg.starts_with("--targets=") => {
                opts.targets = parse_targets_csv(&arg["--targets=".len()..])?;
            }
            _ if arg.starts_with("--target=") => {
                opts.targets = parse_targets_csv(&arg["--target=".len()..])?;
            }
            "--shim-dir" => {
                i += 1;
                let v = args.get(i).ok_or("missing directory after --shim-dir")?;
                opts.shim_dir = Some(PathBuf::from(v));
            }
            _ if arg.starts_with("--shim-dir=") => {
                opts.shim_dir = Some(PathBuf::from(&arg["--shim-dir=".len()..]));
            }
            "--tier0-only" => opts.tier0_only = true,
            "--jobs" | "-j" => {
                i += 1;
                let v = args.get(i).ok_or("missing integer after --jobs")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --jobs value '{v}' (expected integer >= 1)"))?;
                if n == 0 {
                    return Err("--jobs must be >= 1".to_owned());
                }
                opts.jobs = Some(n);
            }
            _ if arg.starts_with("--jobs=") => {
                let v = &arg["--jobs=".len()..];
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --jobs value '{v}' (expected integer >= 1)"))?;
                if n == 0 {
                    return Err("--jobs must be >= 1".to_owned());
                }
                opts.jobs = Some(n);
            }
            "--json" => opts.json = true,
            "-o" | "--output" => {
                i += 1;
                let v = args.get(i).ok_or("missing path after -o")?;
                opts.output_file = Some(PathBuf::from(v));
            }
            _ if arg.starts_with("--output=") => {
                opts.output_file = Some(PathBuf::from(&arg["--output=".len()..]));
            }
            _ if arg.starts_with('-') => {
                return Err(format!("unknown audit option '{arg}'"));
            }
            pos => opts.paths.push(PathBuf::from(pos)),
        }
        i += 1;
    }

    if opts.paths.is_empty() {
        return Err(
            "usage: amda audit <path>... [--targets gfx942,gfx950,gfx1201,gfx1100,gfx1030] [--shim-dir <dir>] [--tier0-only] [--jobs <N>] [--json] [-o <report.json>]"
                .to_owned(),
        );
    }

    Ok(Some(opts))
}

/// Entry point invoked by `amda audit ...`.
pub fn cmd_audit(args: &[String]) -> Result<(), String> {
    let Some(opts) = parse_audit_args(args)? else {
        return Ok(());
    };
    let report = run_audit(&opts)?;
    let json_text = if opts.json || opts.output_file.is_some() {
        Some(report.to_json())
    } else {
        None
    };

    if let (Some(path), Some(payload)) = (&opts.output_file, &json_text) {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create directory '{}': {e}", parent.display()))?;
        }
        fs::write(path, format!("{payload}\n"))
            .map_err(|e| format!("write audit report '{}': {e}", path.display()))?;
    }

    if opts.json {
        if let Some(payload) = &json_text {
            println!("{payload}");
        }
    } else {
        print!("{}", report.to_human_string());
    }

    if report.passed() {
        Ok(())
    } else {
        Err(format!(
            "compatibility audit failed ({} missing symbol(s), {} unshimmed SASS-only binary/binaries, {} PTX compile error(s))",
            report.missing_symbols.len(),
            report.unshimmed_sass_only.len(),
            report.ptx_compile_errors.len()
        ))
    }
}

fn is_shim_candidate_filename(name: &str) -> bool {
    (name.starts_with("libamda_")
        || name.starts_with("libcuda")
        || name.starts_with("libcublas")
        || name.starts_with("libcudnn")
        || name.starts_with("libcufft")
        || name.starts_with("libcurand")
        || name.starts_with("libcusparse")
        || name.starts_with("libcusolver")
        || name.starts_with("libcupti")
        || name.starts_with("libcufile")
        || name.starts_with("libnccl")
        || name.starts_with("libnv"))
        && (name.contains(".so") || name.ends_with(".dylib"))
}

fn dir_has_amda_shims(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.filter_map(Result::ok).any(|e| {
        e.file_name()
            .to_str()
            .is_some_and(|n| n.starts_with("libamda_") && (n.contains(".so") || n.ends_with(".dylib")))
    })
}

fn auto_discover_shim_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            candidates.push(bin_dir.join("../lib"));
            candidates.push(bin_dir.to_path_buf());
        }
    }
    candidates.push(PathBuf::from("dist/lib"));
    candidates.push(PathBuf::from("target/release"));
    for sys in ["/opt/amda/lib", "/usr/local/lib/amda", "/usr/lib/amda"] {
        candidates.push(PathBuf::from(sys));
    }
    for cand in candidates {
        if cand.is_dir() && dir_has_amda_shims(&cand) {
            return Some(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    None
}

fn load_amda_exported_symbols(
    explicit_shim_dir: Option<&Path>,
) -> Result<(Option<PathBuf>, HashSet<String>), String> {
    let mut exports: HashSet<String> = BUILTIN_AMDA_EXPORTS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();

    let resolved_dir = match explicit_shim_dir {
        Some(dir) => {
            if !dir.is_dir() {
                return Err(format!(
                    "--shim-dir '{}' does not exist or is not a directory",
                    dir.display()
                ));
            }
            Some(dir.to_path_buf())
        }
        None => auto_discover_shim_dir(),
    };

    if let Some(ref dir) = resolved_dir {
        let entries =
            fs::read_dir(dir).map_err(|e| format!("read shim dir '{}': {e}", dir.display()))?;
        let mut visited_canon = HashSet::new();
        let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !is_shim_candidate_filename(fname) {
                continue;
            }
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !visited_canon.insert(canon) {
                continue;
            }
            if is_host_elf64_header_on_disk(&path) {
                if let Ok(bytes) = fs::read(&path) {
                    if let Ok(info) = inspect_host_elf64(&bytes) {
                        exports.extend(info.exported_symbols);
                    }
                }
            }
        }
    }

    Ok((resolved_dir, exports))
}

fn is_skipped_dir(path: &Path, parent_is_target: bool) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(name, ".git" | "__pycache__" | ".cache") || (parent_is_target && name == "debug")
}

fn is_host_elf64_header_on_disk(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 20];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    if hdr[0..6] != [0x7F, b'E', b'L', b'F', 2, 1] {
        return false;
    }
    let e_type = u16::from_le_bytes([hdr[16], hdr[17]]);
    let e_machine = u16::from_le_bytes([hdr[18], hdr[19]]);
    matches!(e_type, ET_EXEC | ET_DYN) && matches!(e_machine, EM_X86_64 | EM_AARCH64)
}

fn collect_target_elf_files(roots: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut discovered = Vec::new();
    let mut visited_dirs = HashSet::new();
    let mut visited_files = HashSet::new();

    for root in roots {
        let meta = fs::metadata(root)
            .map_err(|e| format!("audit target '{}' cannot be accessed: {e}", root.display()))?;
        if meta.is_file() {
            let mut f = fs::File::open(root)
                .map_err(|e| format!("open '{}': {e}", root.display()))?;
            let mut magic = [0u8; 6];
            let n = f
                .read(&mut magic)
                .map_err(|e| format!("read '{}': {e}", root.display()))?;
            if n < 6 || magic != [0x7F, b'E', b'L', b'F', 2, 1] {
                return Err(format!(
                    "target file '{}' is not a little-endian ELF64 binary",
                    root.display()
                ));
            }
            let canon = fs::canonicalize(root).unwrap_or_else(|_| root.clone());
            if visited_files.insert(canon) {
                discovered.push(root.clone());
            }
        } else if meta.is_dir() {
            walk_dir_for_elf64(
                root,
                root.file_name().and_then(|s| s.to_str()) == Some("target"),
                &mut visited_dirs,
                &mut visited_files,
                &mut discovered,
            )?;
        }
    }
    Ok(discovered)
}

fn walk_dir_for_elf64(
    dir: &Path,
    is_target_dir: bool,
    visited_dirs: &mut HashSet<PathBuf>,
    visited_files: &mut HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if let Ok(canon_dir) = fs::canonicalize(dir) {
        if !visited_dirs.insert(canon_dir) {
            return Ok(());
        }
    }
    let rd = fs::read_dir(dir).map_err(|e| format!("read directory '{}': {e}", dir.display()))?;
    let mut entries: Vec<PathBuf> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
    entries.sort();

    for path in entries {
        let Ok(meta) = fs::metadata(&path) else {
            // Skip dangling symlinks inside virtualenvs gracefully.
            continue;
        };
        if meta.is_dir() {
            if is_skipped_dir(&path, is_target_dir) {
                continue;
            }
            let child_is_target = path.file_name().and_then(|s| s.to_str()) == Some("target");
            walk_dir_for_elf64(&path, child_is_target, visited_dirs, visited_files, out)?;
        } else if meta.is_file() && is_host_elf64_header_on_disk(&path) {
            let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if visited_files.insert(canon) {
                out.push(path);
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct FileFatbinScan {
    total_fatbins: usize,
    ptx_fatbins: usize,
    sass_only_fatbins: usize,
    amdgpu_elf_fatbins: usize,
    ptx_archs: BTreeSet<u32>,
    sass_archs: BTreeSet<u32>,
    has_relfatbin: bool,
    /// Absolute byte ranges `(start, end)` inside `elf_bytes` for fatbin records carrying PTX.
    ptx_record_ranges: Vec<(usize, usize)>,
    /// Section byte ranges `(off, len)` (used only for small RDC linking).
    section_ranges: Vec<(usize, usize)>,
}

fn parse_ptx_target_arch_code(ptx_src: &str) -> Option<u32> {
    for line in ptx_src.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(".target") {
            let tok = rest
                .trim()
                .trim_end_matches(';')
                .split(',')
                .next()
                .unwrap_or("")
                .trim();
            let digits = tok
                .strip_prefix("compute_")
                .or_else(|| tok.strip_prefix("sm_"))?;
            let end = digits
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(digits.len());
            if end > 0 {
                if let Ok(code) = digits[..end].parse::<u32>() {
                    return Some(code);
                }
            }
        }
    }
    None
}

fn ptx_uses_rdc_extern(ptx_src: &str) -> bool {
    for line in ptx_src.lines() {
        let t = line.trim();
        if let Some(after) = t.strip_prefix(".extern") {
            let rest = after.trim_start();
            // `.extern .shared` is standard intra-kernel dynamic shared memory (`extern __shared__`), not RDC.
            if !rest.starts_with(".shared") {
                return true;
            }
        }
    }
    false
}

const MAX_NON_RELFATBIN_RDC_RECORDS: usize = 8;

fn probe_llc_supports_target(target: IsaTarget) -> bool {
    let Some(llc) = LlvmToolchain::discover().llc else {
        return false;
    };
    let mut child = match Command::new(&llc)
        .args([
            "-march=amdgcn",
            &format!("-mcpu={}", target.as_str()),
            "-filetype=null",
            "-o",
            "/dev/null",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return false,
    };
    // Close stdin immediately so llc compiles an empty module and exits fast.
    drop(child.stdin.take());
    match child.wait_with_output() {
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            out.status.success() && !stderr.contains("is not a recognized processor")
        }
        Err(_) => false,
    }
}

fn scan_elf_fatbins(elf_bytes: &[u8], info: &HostElfInspection) -> FileFatbinScan {
    let mut result = FileFatbinScan::default();
    let mut raw_sections: Vec<(&str, usize, &[u8])> = Vec::new();

    if info.fatbin_sections.is_empty() {
        // Only fall back to full-buffer fatbin stream check if section headers were completely stripped.
        if let Some(e_shnum) = elf_bytes
            .get(60..62)
            .map(|s| u16::from_le_bytes([s[0], s[1]]))
        {
            if e_shnum == 0 && !elf_bytes.is_empty() {
                raw_sections.push(("<stripped>", 0, elf_bytes));
            }
        }
    } else {
        for (name, off, len) in &info.fatbin_sections {
            if let Some(slice) = elf_bytes.get(*off..off.saturating_add(*len)) {
                raw_sections.push((name.as_str(), *off, slice));
                result.section_ranges.push((*off, slice.len()));
            }
        }
    }

    if raw_sections.is_empty() {
        return result;
    }

    result.has_relfatbin = raw_sections
        .iter()
        .any(|(name, _, slice)| *name == "__nv_relfatbin" && !slice.is_empty());

    for &(_sec_name, base_off, slice) in &raw_sections {
        if let Ok(stream_summary) = scan_fatbin_stream(Cursor::new(slice)) {
            for arch in stream_summary.cubin_archs {
                result.sass_archs.insert(arch);
            }
        }

        let mut pos = 0usize;
        while let Some(rel) = slice[pos..].windows(4).position(|w| w == FATBIN_MAGIC_LE) {
            let idx = pos + rel;
            if idx + 16 > slice.len() {
                break;
            }
            let ver = u16::from_le_bytes([slice[idx + 4], slice[idx + 5]]);
            let hsz = usize::from(u16::from_le_bytes([slice[idx + 6], slice[idx + 7]]));
            let fsz_u64 = u64::from_le_bytes([
                slice[idx + 8],
                slice[idx + 9],
                slice[idx + 10],
                slice[idx + 11],
                slice[idx + 12],
                slice[idx + 13],
                slice[idx + 14],
                slice[idx + 15],
            ]);
            if ver != 1 || hsz < 16 || fsz_u64 == 0 || fsz_u64 > 256 * 1024 * 1024 {
                pos = idx + 4;
                continue;
            }
            let fsz = fsz_u64 as usize;
            let Some(end) = idx.checked_add(hsz).and_then(|s| s.checked_add(fsz)) else {
                pos = idx + 4;
                continue;
            };
            if end > slice.len() {
                pos = idx + 4;
                continue;
            }

            let mut valid_entries = 0usize;
            let mut has_ptx = false;
            let mut has_amdgpu = false;
            let mut has_cubin = false;
            let mut ep = idx + hsz;
            while ep + 48 <= end {
                let kind = u16::from_le_bytes([slice[ep], slice[ep + 1]]);
                let ehdr =
                    u32::from_le_bytes([slice[ep + 4], slice[ep + 5], slice[ep + 6], slice[ep + 7]])
                        as usize;
                let padded = u64::from_le_bytes([
                    slice[ep + 8],
                    slice[ep + 9],
                    slice[ep + 10],
                    slice[ep + 11],
                    slice[ep + 12],
                    slice[ep + 13],
                    slice[ep + 14],
                    slice[ep + 15],
                ]) as usize;
                let arch_code = u32::from_le_bytes([
                    slice[ep + 28],
                    slice[ep + 29],
                    slice[ep + 30],
                    slice[ep + 31],
                ]);
                if ehdr < 48 || ep.saturating_add(ehdr).saturating_add(padded) > end {
                    break;
                }
                valid_entries += 1;
                match kind {
                    FATBIN_KIND_PTX => {
                        has_ptx = true;
                        if arch_code > 0 {
                            result.ptx_archs.insert(arch_code);
                        }
                    }
                    FATBIN_KIND_AMDGPU_ELF => {
                        has_amdgpu = true;
                    }
                    FATBIN_KIND_ELF => {
                        has_cubin = true;
                        if arch_code > 0 {
                            result.sass_archs.insert(arch_code);
                        }
                    }
                    _ => {}
                }
                ep += ehdr + padded;
            }

            if valid_entries > 0 {
                result.total_fatbins += 1;
                if has_ptx {
                    result.ptx_fatbins += 1;
                    // Defer PTX decompression until streaming dry-compile waves so peak RSS stays bounded.
                    result
                        .ptx_record_ranges
                        .push((base_off + idx, base_off + end));
                } else if has_amdgpu {
                    result.amdgpu_elf_fatbins += 1;
                } else if has_cubin {
                    result.sass_only_fatbins += 1;
                }
                pos = end;
            } else {
                pos = idx + 4;
            }
        }
    }

    result
}

const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0usize;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    hash
}

fn match_ir_kernel_fingerprint(kernel: &IrKernel) -> Option<&'static str> {
    let name = kernel.name.as_str();
    let meta = &kernel.metadata;
    if fingerprint_ggml_rms_norm_f32(name, meta, Some(kernel)).is_some() {
        Some("ggml_rms_norm_f32")
    } else if fingerprint_ggml_quantize_q8_1(name, meta, Some(kernel)).is_some() {
        Some("ggml_quantize_q8_1")
    } else if fingerprint_ggml_mmvq(name, meta, Some(kernel)).is_some() {
        Some("ggml_mmvq")
    } else if fingerprint_ggml_mmq_few_with_ir(name, meta, Some(kernel)).is_some() {
        Some("ggml_mmq_few")
    } else if fingerprint_ggml_mmq(name, meta, Some(kernel)).is_some() {
        Some("ggml_mmq")
    } else if fingerprint_ggml_fattn_tile(name, meta, Some(kernel)).is_some() {
        Some("ggml_fattn_tile")
    } else {
        None
    }
}

struct DeduplicatedPtxModule {
    fnv_hash: u64,
    first_source: String,
    ptx_src: String,
}

#[derive(Default)]
struct ModuleTargetCompileOutcome {
    passed: bool,
    kernels_compiled: usize,
    zero_spill_kernels: usize,
    spilled_kernels: usize,
    max_lds_bytes: u32,
    fingerprints: Vec<FingerprintedKernelEntry>,
    lds_spills: Vec<LdsSpillEntry>,
    error: Option<PtxCompileErrorEntry>,
}

fn dry_compile_ptx_all_targets(
    module: DeduplicatedPtxModule,
    targets: &[IsaTarget],
    tier0_only: bool,
    target_tier1_ok: &[bool],
) -> Vec<(usize, ModuleTargetCompileOutcome)> {
    let source_label = format!("{} (ptx#{:016x})", module.first_source, module.fnv_hash);

    // Parse PTX text once per deduplicated module instead of once per target.
    let ptx_mod = match parse_ptx(&module.ptx_src) {
        Ok(m) => m,
        Err(e) => {
            let err_msg = format!("PTX parse error: {e}");
            return targets
                .iter()
                .enumerate()
                .map(|(t_idx, &target)| {
                    (
                        t_idx,
                        ModuleTargetCompileOutcome {
                            error: Some(PtxCompileErrorEntry {
                                target: target.as_str().to_owned(),
                                source: source_label.clone(),
                                error: err_msg.clone(),
                            }),
                            ..ModuleTargetCompileOutcome::default()
                        },
                    )
                })
                .collect();
        }
    };

    // Ephemeral cache dropped when this module finishes so compiled HSACOs never accumulate in RAM.
    let compiler = Compiler::with_cache_dir(None);
    let mut results = Vec::with_capacity(targets.len());

    for (t_idx, &target) in targets.iter().enumerate() {
        let lds_limit = isa_lds_bytes_per_cu(target);
        let (ir, _hw_gated) = match amda_compiler::lower_ptx_to_ir_partitioned(&ptx_mod, target) {
            Ok(pair) => pair,
            Err(e) => {
                results.push((
                    t_idx,
                    ModuleTargetCompileOutcome {
                        error: Some(PtxCompileErrorEntry {
                            target: target.as_str().to_owned(),
                            source: source_label.clone(),
                            error: format!("SSA IR lowering error: {e}"),
                        }),
                        ..ModuleTargetCompileOutcome::default()
                    },
                ));
                continue;
            }
        };

        if ir.kernels.is_empty() {
            results.push((
                t_idx,
                ModuleTargetCompileOutcome {
                    passed: true,
                    ..ModuleTargetCompileOutcome::default()
                },
            ));
            continue;
        }

        let mut fingerprints = Vec::new();
        if t_idx == 0 {
            for k in &ir.kernels {
                if let Some(family) = match_ir_kernel_fingerprint(k) {
                    fingerprints.push(FingerprintedKernelEntry {
                        kernel: k.name.clone(),
                        family: family.to_owned(),
                    });
                }
            }
        }

        let natural_tier = select_tier(&ir, TierPolicy::Auto, 0, false, 16);

        let hsaco_res = if tier0_only || !target_tier1_ok[t_idx] {
            if natural_tier == CompileTier::Tier1Optimizing {
                // Skip ForceTier0 entirely on Tier-1-only constructs in low-memory / zero-LLVM mode.
                let llvm = emit_llvm_ir(&ir, target);
                let res = validate_llvm_ir(&llvm);
                drop(llvm);
                match res {
                    Ok(()) => Ok(None),
                    Err(ve) => Err(format!("Tier 1 LLVM IR validation failed: {ve}")),
                }
            } else {
                // Compile directly from the already-lowered `IrModule` instead of re-parsing PTX.
                match compile_tier0_native(&ir, target) {
                    Ok(native) => {
                        if !ir.kernels.is_empty() && native.combined_text.is_empty() {
                            Err("Tier 0 codegen error: empty .text machine code section".to_owned())
                        } else {
                            Ok(None)
                        }
                    }
                    Err(e) => Err(format!("Tier 0 codegen error: {e}")),
                }
            }
        } else {
            if natural_tier == CompileTier::Tier0Fast {
                if let Err(e) = compile_tier0_native(&ir, target) {
                    results.push((
                        t_idx,
                        ModuleTargetCompileOutcome {
                            fingerprints,
                            error: Some(PtxCompileErrorEntry {
                                target: target.as_str().to_owned(),
                                source: source_label.clone(),
                                error: format!("Tier 0 native ISA codegen error: {e}"),
                            }),
                            ..ModuleTargetCompileOutcome::default()
                        },
                    ));
                    continue;
                }
            }
            compiler
                .compile_ptx_with_policy(&module.ptx_src, target, TierPolicy::ForceTier1)
                .map(|art| Some(art.hsaco))
                .map_err(|e| format!("codegen error: {e}"))
        };

        let maybe_hsaco = match hsaco_res {
            Ok(h) => h,
            Err(msg) => {
                results.push((
                    t_idx,
                    ModuleTargetCompileOutcome {
                        fingerprints,
                        error: Some(PtxCompileErrorEntry {
                            target: target.as_str().to_owned(),
                            source: source_label.clone(),
                            error: msg,
                        }),
                        ..ModuleTargetCompileOutcome::default()
                    },
                ));
                continue;
            }
        };

        let mut out = ModuleTargetCompileOutcome {
            passed: true,
            fingerprints,
            ..ModuleTargetCompileOutcome::default()
        };

        if let Some(hsaco_bytes) = maybe_hsaco {
            let parsed = match parse_hsaco(&hsaco_bytes) {
                Ok(img) => img,
                Err(e) => {
                    results.push((
                        t_idx,
                        ModuleTargetCompileOutcome {
                            passed: false,
                            error: Some(PtxCompileErrorEntry {
                                target: target.as_str().to_owned(),
                                source: source_label.clone(),
                                error: format!("invalid emitted HSACO ELF64: {e}"),
                            }),
                            ..ModuleTargetCompileOutcome::default()
                        },
                    ));
                    continue;
                }
            };
            if !parsed.has_machine_code() {
                results.push((
                    t_idx,
                    ModuleTargetCompileOutcome {
                        passed: false,
                        error: Some(PtxCompileErrorEntry {
                            target: target.as_str().to_owned(),
                            source: source_label.clone(),
                            error: "emitted HSACO has empty .text machine code section".to_owned(),
                        }),
                        ..ModuleTargetCompileOutcome::default()
                    },
                ));
                continue;
            }

            for (idx, meta) in parsed.kernels.iter().enumerate() {
                let kd_opt = parsed.kernel_descriptors.get(idx);
                let lds_bytes = kd_opt.map_or(meta.group_segment_fixed_size, |kd| {
                    meta.group_segment_fixed_size
                        .max(kd.group_segment_fixed_size)
                });
                let spill_bytes = kd_opt.map_or(meta.private_segment_fixed_size, |kd| {
                    meta.private_segment_fixed_size
                        .max(kd.private_segment_fixed_size)
                });

                out.kernels_compiled += 1;
                out.max_lds_bytes = out.max_lds_bytes.max(lds_bytes);
                if spill_bytes == 0 && lds_bytes <= lds_limit {
                    out.zero_spill_kernels += 1;
                } else {
                    if spill_bytes > 0 {
                        out.spilled_kernels += 1;
                    }
                    out.lds_spills.push(LdsSpillEntry {
                        target: target.as_str().to_owned(),
                        kernel: meta.name.clone(),
                        lds_bytes,
                        lds_limit_bytes: lds_limit,
                        private_segment_fixed_size: spill_bytes,
                    });
                }
            }
        } else {
            for k in &ir.kernels {
                let lds_bytes = k.shared_bytes;
                let spill_bytes = k.private_bytes;
                out.kernels_compiled += 1;
                out.max_lds_bytes = out.max_lds_bytes.max(lds_bytes);
                if spill_bytes == 0 && lds_bytes <= lds_limit {
                    out.zero_spill_kernels += 1;
                } else {
                    if spill_bytes > 0 {
                        out.spilled_kernels += 1;
                    }
                    out.lds_spills.push(LdsSpillEntry {
                        target: target.as_str().to_owned(),
                        kernel: k.name.clone(),
                        lds_bytes,
                        lds_limit_bytes: lds_limit,
                        private_segment_fixed_size: spill_bytes,
                    });
                }
            }
        }

        results.push((t_idx, out));
    }

    drop(ptx_mod);
    drop(compiler);
    drop(module);
    results
}

#[allow(clippy::too_many_arguments)]
fn drain_and_compile_ptx_batch(
    file_modules: &mut Vec<DeduplicatedPtxModule>,
    targets: &[IsaTarget],
    jobs: Option<usize>,
    tier0_only: bool,
    target_tier1_ok: &[bool],
    per_isa_ptx: &mut [PerIsaPtxSummary],
    fingerprint_set: &mut BTreeSet<FingerprintedKernelEntry>,
    lds_spill_kernels: &mut Vec<LdsSpillEntry>,
    ptx_compile_errors: &mut Vec<PtxCompileErrorEntry>,
) {
    if file_modules.is_empty() {
        return;
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let par = jobs
        .unwrap_or_else(|| avail.clamp(1, 2))
        .clamp(1, 16)
        .min(file_modules.len());

    while !file_modules.is_empty() {
        let wave_len = par.min(file_modules.len());
        let wave: Vec<DeduplicatedPtxModule> = file_modules.drain(..wave_len).collect();

        let wave_outcomes: Vec<Vec<(usize, ModuleTargetCompileOutcome)>> = if wave.len() == 1 {
            wave.into_iter()
                .map(|m| dry_compile_ptx_all_targets(m, targets, tier0_only, target_tier1_ok))
                .collect()
        } else {
            let mut collected = Vec::with_capacity(wave.len());
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(wave.len());
                for m in wave {
                    handles.push(s.spawn(move || {
                        dry_compile_ptx_all_targets(m, targets, tier0_only, target_tier1_ok)
                    }));
                }
                for h in handles {
                    if let Ok(res) = h.join() {
                        collected.push(res);
                    }
                }
            });
            collected
        };

        for per_target in wave_outcomes {
            for (t_idx, outcome) in per_target {
                let slot = &mut per_isa_ptx[t_idx];
                if outcome.passed {
                    slot.modules_passed += 1;
                }
                slot.kernels_compiled += outcome.kernels_compiled;
                slot.zero_spill_kernels += outcome.zero_spill_kernels;
                slot.spilled_kernels += outcome.spilled_kernels;
                slot.max_lds_bytes = slot.max_lds_bytes.max(outcome.max_lds_bytes);
                for fp in outcome.fingerprints {
                    fingerprint_set.insert(fp);
                }
                lds_spill_kernels.extend(outcome.lds_spills);
                if let Some(err) = outcome.error {
                    ptx_compile_errors.push(err);
                }
            }
        }
    }
}

/// Runs the offline 3-stage compatibility audit across `opts.paths` without accessing GPU hardware.
pub fn run_audit(opts: &AuditOptions) -> Result<AuditReport, String> {
    let targets = if opts.targets.is_empty() {
        DEFAULT_AUDIT_TARGETS.to_vec()
    } else {
        opts.targets.clone()
    };

    let (resolved_shim_dir, amda_exports) = load_amda_exported_symbols(opts.shim_dir.as_deref())?;
    let elf_files = collect_target_elf_files(&opts.paths)?;

    let mut checked_cuda_syms: BTreeSet<String> = BTreeSet::new();
    let mut missing_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut static_cudart_binaries = Vec::new();
    let mut shimmed_sass_wheels = Vec::new();
    let mut unshimmed_sass_only = Vec::new();

    let mut total_fatbins = 0usize;
    let mut ptx_fatbins = 0usize;
    let mut sass_only_fatbins = 0usize;
    let mut amdgpu_elf_fatbins = 0usize;
    let mut all_ptx_archs: BTreeSet<u32> = BTreeSet::new();
    let mut all_sass_archs: BTreeSet<u32> = BTreeSet::new();

    let mut seen_ptx_hashes: HashSet<(u64, usize)> = HashSet::new();
    let mut ptx_modules_unique = 0usize;
    let mut files_scanned = 0usize;

    let _llvm_env_guard = read_external_llvm_env_lock();
    let tier1_available = !opts.tier0_only && tier1_has_external_llvm();
    // Probe each requested ISA once so targets newer than host `llc` (e.g. gfx950 on LLVM 18)
    // degrade gracefully to Tier 0 / structural LLVM IR checks instead of aborting `llc`.
    let target_tier1_ok: Vec<bool> = targets
        .iter()
        .map(|&isa| tier1_available && probe_llc_supports_target(isa))
        .collect();

    let mut per_isa_ptx: Vec<PerIsaPtxSummary> = targets
        .iter()
        .map(|&isa| PerIsaPtxSummary {
            target: isa.as_str().to_owned(),
            modules_total: 0,
            modules_passed: 0,
            kernels_compiled: 0,
            zero_spill_kernels: 0,
            spilled_kernels: 0,
            max_lds_bytes: 0,
            lds_limit_bytes: isa_lds_bytes_per_cu(isa),
        })
        .collect();

    let mut fingerprint_set: BTreeSet<FingerprintedKernelEntry> = BTreeSet::new();
    let mut lds_spill_kernels = Vec::new();
    let mut ptx_compile_errors = Vec::new();

    for file_path in &elf_files {
        let bytes = fs::read(file_path)
            .map_err(|e| format!("read ELF file '{}': {e}", file_path.display()))?;
        let info = match inspect_host_elf64(&bytes) {
            Ok(i) => i,
            Err(ElfError::UnsupportedMachine(_) | ElfError::UnsupportedType(_)) => continue,
            Err(e) => {
                return Err(format!("invalid ELF64 '{}': {e}", file_path.display()));
            }
        };
        files_scanned += 1;
        let disp_path = file_path.display().to_string();

        // Check 1: Dynamic CUDA / Math symbol closure & #33 static-cudart detection.
        let has_dynamic_cudart = info
            .dt_needed
            .iter()
            .any(|lib| lib.starts_with("libcudart.so") || lib.contains("/libcudart.so"));
        let mut imports_export_table = false;

        for sym in &info.undefined_symbols {
            if sym == "cuGetExportTable" {
                imports_export_table = true;
            }
            if is_cuda_ecosystem_symbol(sym) {
                checked_cuda_syms.insert(sym.clone());
                if !amda_exports.contains(sym.as_str()) {
                    let list = missing_map.entry(sym.clone()).or_default();
                    if !list.contains(&disp_path) {
                        list.push(disp_path.clone());
                    }
                }
            }
        }

        if imports_export_table && !has_dynamic_cudart {
            static_cudart_binaries.push(StaticCudartEntry {
                file: disp_path.clone(),
                remediation: STATIC_CUDART_REMEDIATION.to_owned(),
            });
        }

        // Check 2: Fatbin & stripped-PTX wheel shim classification (metadata + byte ranges only).
        let fb = scan_elf_fatbins(&bytes, &info);
        // Drop parsed symbol tables immediately before streaming PTX decompression & compile.
        drop(info);

        total_fatbins += fb.total_fatbins;
        ptx_fatbins += fb.ptx_fatbins;
        sass_only_fatbins += fb.sass_only_fatbins;
        amdgpu_elf_fatbins += fb.amdgpu_elf_fatbins;
        all_ptx_archs.extend(&fb.ptx_archs);
        all_sass_archs.extend(&fb.sass_archs);

        let file_sass_archs: Vec<String> =
            fb.sass_archs.iter().map(|a| format!("sm_{a}")).collect();

        if fb.total_fatbins > 0 && fb.ptx_fatbins == 0 && fb.amdgpu_elf_fatbins == 0 {
            if let Some(wheel) = classify_shimmed_sass_wheel_path(file_path) {
                shimmed_sass_wheels.push(ShimmedSassWheelEntry {
                    file: disp_path.clone(),
                    wheel: wheel.to_owned(),
                    fatbins: fb.total_fatbins,
                    sass_archs: file_sass_archs,
                    note: "routed by amda python-setup (amda_wheel_shims.pth)".to_owned(),
                });
            } else {
                unshimmed_sass_only.push(UnshimmedSassEntry {
                    file: disp_path.clone(),
                    fatbins: fb.total_fatbins,
                    sass_archs: file_sass_archs,
                });
            }
        }

        // Check 3 (bounded streaming): only RDC-link explicit `__nv_relfatbin` sections or small
        // (`<= 8` record) PTX sets containing `.extern` declarations. Huge multi-fatbin libraries
        // like `libtorch_cuda.so` (477 records) must never be concatenated into one mega-module.
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2);
        let wave_cap = opts.jobs.unwrap_or_else(|| avail.clamp(1, 2)).clamp(1, 16);

        let small_ptx_rdc = !fb.has_relfatbin
            && fb.ptx_record_ranges.len() > 1
            && fb.ptx_record_ranges.len() <= MAX_NON_RELFATBIN_RDC_RECORDS;
        let try_rdc_link = fb.has_relfatbin || small_ptx_rdc;

        let mut handled_via_rdc = false;
        if try_rdc_link && !fb.ptx_record_ranges.is_empty() && !fb.section_ranges.is_empty() {
            let mut small_unpacked = Vec::new();
            let mut needs_rdc = fb.has_relfatbin;
            if !needs_rdc {
                for &(start, end) in &fb.ptx_record_ranges {
                    if let Some(rec) = bytes.get(start..end) {
                        if let Ok(ptx_text) = unpack_fatbin(rec) {
                            if let Some(code) = parse_ptx_target_arch_code(&ptx_text) {
                                all_ptx_archs.insert(code);
                            }
                            if ptx_uses_rdc_extern(&ptx_text) {
                                needs_rdc = true;
                            }
                            small_unpacked.push(ptx_text);
                        }
                    }
                }
            }
            if needs_rdc {
                let total_cap: usize = fb
                    .section_ranges
                    .iter()
                    .map(|&(_, len)| (len + 7) & !7)
                    .sum();
                let mut combined = Vec::with_capacity(total_cap);
                for &(off, len) in &fb.section_ranges {
                    if let Some(sec) = bytes.get(off..off.saturating_add(len)) {
                        while !combined.len().is_multiple_of(8) {
                            combined.push(0);
                        }
                        combined.extend_from_slice(sec);
                    }
                }
                if let Ok(Some(linked)) =
                    extract_and_link_rdc_ptx_from_nv_fatbin_section(&combined, None)
                {
                    if let Some(code) = parse_ptx_target_arch_code(&linked) {
                        all_ptx_archs.insert(code);
                    }
                    let trimmed = linked.trim();
                    if !trimmed.is_empty() {
                        let h = fnv1a_64(trimmed.as_bytes());
                        if seen_ptx_hashes.insert((h, trimmed.len())) {
                            ptx_modules_unique += 1;
                            let mut batch = vec![DeduplicatedPtxModule {
                                fnv_hash: h,
                                first_source: disp_path.clone(),
                                ptx_src: linked,
                            }];
                            drain_and_compile_ptx_batch(
                                &mut batch,
                                &targets,
                                opts.jobs,
                                opts.tier0_only,
                                &target_tier1_ok,
                                &mut per_isa_ptx,
                                &mut fingerprint_set,
                                &mut lds_spill_kernels,
                                &mut ptx_compile_errors,
                            );
                        }
                    }
                    handled_via_rdc = true;
                }
                drop(combined);
            }
            if !handled_via_rdc && !small_unpacked.is_empty() {
                let mut batch = Vec::new();
                for ptx_blob in small_unpacked {
                    let trimmed = ptx_blob.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let h = fnv1a_64(trimmed.as_bytes());
                    if seen_ptx_hashes.insert((h, trimmed.len())) {
                        ptx_modules_unique += 1;
                        batch.push(DeduplicatedPtxModule {
                            fnv_hash: h,
                            first_source: disp_path.clone(),
                            ptx_src: ptx_blob,
                        });
                    }
                }
                drain_and_compile_ptx_batch(
                    &mut batch,
                    &targets,
                    opts.jobs,
                    opts.tier0_only,
                    &target_tier1_ok,
                    &mut per_isa_ptx,
                    &mut fingerprint_set,
                    &mut lds_spill_kernels,
                    &mut ptx_compile_errors,
                );
                handled_via_rdc = true;
            }
        }

        if !handled_via_rdc {
            let ptx_rec_count = fb.ptx_record_ranges.len();
            if ptx_rec_count >= 10 {
                eprintln!(
                    "[amda audit] scanning {ptx_rec_count} PTX records in {disp_path} ..."
                );
            }
            // Stream PTX decompression & compile in bounded waves of `wave_cap` records so at most
            // `wave_cap` decompressed PTX strings are live in memory at once.
            let mut batch: Vec<DeduplicatedPtxModule> = Vec::with_capacity(wave_cap);
            for &(start, end) in &fb.ptx_record_ranges {
                let Some(rec) = bytes.get(start..end) else {
                    continue;
                };
                let mut candidate_blobs: Vec<String> = Vec::with_capacity(1 + targets.len());
                if let Ok(default_blob) = unpack_fatbin(rec) {
                    candidate_blobs.push(default_blob);
                }
                for &target in &targets {
                    if let Ok(target_blob) =
                        amda_compiler::unpack_fatbin_for_target(rec, target)
                    {
                        candidate_blobs.push(target_blob);
                    }
                }
                for ptx_blob in candidate_blobs {
                    if let Some(code) = parse_ptx_target_arch_code(&ptx_blob) {
                        all_ptx_archs.insert(code);
                    }
                    let trimmed = ptx_blob.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let h = fnv1a_64(trimmed.as_bytes());
                    if seen_ptx_hashes.insert((h, trimmed.len())) {
                        ptx_modules_unique += 1;
                        if ptx_modules_unique.is_multiple_of(50) {
                            eprintln!(
                                "[amda audit] progress: {ptx_modules_unique} unique PTX modules audited"
                            );
                        }
                        batch.push(DeduplicatedPtxModule {
                            fnv_hash: h,
                            first_source: disp_path.clone(),
                            ptx_src: ptx_blob,
                        });
                        if batch.len() >= wave_cap {
                            drain_and_compile_ptx_batch(
                                &mut batch,
                                &targets,
                                opts.jobs,
                                opts.tier0_only,
                                &target_tier1_ok,
                                &mut per_isa_ptx,
                                &mut fingerprint_set,
                                &mut lds_spill_kernels,
                                &mut ptx_compile_errors,
                            );
                        }
                    }
                }
            }
            if !batch.is_empty() {
                drain_and_compile_ptx_batch(
                    &mut batch,
                    &targets,
                    opts.jobs,
                    opts.tier0_only,
                    &target_tier1_ok,
                    &mut per_isa_ptx,
                    &mut fingerprint_set,
                    &mut lds_spill_kernels,
                    &mut ptx_compile_errors,
                );
            }
        }
        drop(bytes);
    }
    drop(_llvm_env_guard);

    for slot in &mut per_isa_ptx {
        slot.modules_total = ptx_modules_unique;
    }

    let missing_symbols: Vec<MissingSymbolEntry> = missing_map
        .into_iter()
        .map(|(symbol, files)| MissingSymbolEntry { symbol, files })
        .collect();
    let cuda_symbols_checked = checked_cuda_syms.len();
    let cuda_symbols_resolved = cuda_symbols_checked.saturating_sub(missing_symbols.len());

    Ok(AuditReport {
        files_scanned,
        targets: targets.iter().map(|t| t.as_str().to_owned()).collect(),
        tier0_only: opts.tier0_only,
        shim_dir: resolved_shim_dir.map(|p| p.display().to_string()),
        amda_exported_symbol_count: amda_exports.len(),
        cuda_symbols_checked,
        cuda_symbols_resolved,
        missing_symbols,
        static_cudart_binaries,
        fatbins: FatbinInventory {
            total: total_fatbins,
            ptx_fatbins,
            sass_only_fatbins,
            amdgpu_elf_fatbins,
            ptx_archs: all_ptx_archs
                .into_iter()
                .map(|a| format!("compute_{a}"))
                .collect(),
            sass_archs: all_sass_archs
                .into_iter()
                .map(|a| format!("sm_{a}"))
                .collect(),
        },
        shimmed_sass_wheels,
        unshimmed_sass_only,
        ptx_modules_unique,
        fingerprinted_kernels: fingerprint_set.into_iter().collect(),
        lds_spill_kernels,
        per_isa_ptx,
        ptx_compile_errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_compiler::build_lz4_ptx_fatbin;
    use amda_elf::{ELF_MAGIC, EM_X86_64, ET_DYN, ET_EXEC, SHN_UNDEF, STB_GLOBAL, STB_WEAK};

    const VALID_AUDIT_PTX: &str = concat!(
        ".version 8.0\n",
        ".target sm_80\n",
        ".address_size 64\n",
        ".visible .entry audit_vadd(\n",
        "    .param .u64 a,\n",
        "    .param .u64 b,\n",
        "    .param .u64 c,\n",
        "    .param .u32 n\n",
        ") {\n",
        "    .reg .pred %p<2>;\n",
        "    .reg .f32 %f<4>;\n",
        "    .reg .b32 %r<6>;\n",
        "    .reg .b64 %rd<10>;\n",
        "    ld.param.u64 %rd1, [a];\n",
        "    ld.param.u64 %rd2, [b];\n",
        "    ld.param.u64 %rd3, [c];\n",
        "    ld.param.u32 %r1, [n];\n",
        "    mov.u32 %r2, %ctaid.x;\n",
        "    mov.u32 %r3, %ntid.x;\n",
        "    mov.u32 %r4, %tid.x;\n",
        "    mad.lo.s32 %r5, %r2, %r3, %r4;\n",
        "    setp.ge.s32 %p1, %r5, %r1;\n",
        "    @%p1 bra $L_DONE;\n",
        "    cvta.to.global.u64 %rd4, %rd1;\n",
        "    cvta.to.global.u64 %rd5, %rd2;\n",
        "    cvta.to.global.u64 %rd6, %rd3;\n",
        "    mul.wide.s32 %rd7, %r5, 4;\n",
        "    add.s64 %rd8, %rd4, %rd7;\n",
        "    add.s64 %rd9, %rd5, %rd7;\n",
        "    ld.global.f32 %f1, [%rd8];\n",
        "    ld.global.f32 %f2, [%rd9];\n",
        "    add.f32 %f3, %f1, %f2;\n",
        "    add.s64 %rd8, %rd6, %rd7;\n",
        "    st.global.f32 [%rd8], %f3;\n",
        "$L_DONE:\n",
        "    ret;\n",
        "}\n"
    );

    #[allow(clippy::type_complexity)]
    fn build_test_host_elf64(
        e_type: u16,
        dt_needed: &[&str],
        undef_syms: &[(&str, u8)],
        exported_syms: &[&str],
        nv_fatbin: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut shstrtab = Vec::new();
        let mut push_sh = |s: &str| -> u32 {
            let idx = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s.as_bytes());
            shstrtab.push(0);
            idx
        };
        let idx_null = push_sh("");
        let idx_dynstr = push_sh(".dynstr");
        let idx_dynsym = push_sh(".dynsym");
        let idx_dynamic = push_sh(".dynamic");
        let idx_fatbin = nv_fatbin.map(|_| push_sh(".nv_fatbin"));
        let idx_shstrtab = push_sh(".shstrtab");

        let mut dynstr = vec![0u8];
        let mut push_ds = |s: &str| -> u32 {
            let idx = dynstr.len() as u32;
            dynstr.extend_from_slice(s.as_bytes());
            dynstr.push(0);
            idx
        };

        let mut dynamic = Vec::new();
        for lib in dt_needed {
            let off = push_ds(lib);
            dynamic.extend_from_slice(&1u64.to_le_bytes()); // DT_NEEDED
            dynamic.extend_from_slice(&(off as u64).to_le_bytes());
        }
        dynamic.extend_from_slice(&0u64.to_le_bytes()); // DT_NULL
        dynamic.extend_from_slice(&0u64.to_le_bytes());

        let mut dynsym = vec![0u8; 24]; // STN_UNDEF
        for &(name, bind) in undef_syms {
            let off = push_ds(name);
            let mut ent = [0u8; 24];
            ent[0..4].copy_from_slice(&off.to_le_bytes());
            ent[4] = (bind << 4) | 2;
            ent[6..8].copy_from_slice(&SHN_UNDEF.to_le_bytes());
            dynsym.extend_from_slice(&ent);
        }
        for &name in exported_syms {
            let off = push_ds(name);
            let mut ent = [0u8; 24];
            ent[0..4].copy_from_slice(&off.to_le_bytes());
            ent[4] = (STB_GLOBAL << 4) | 2;
            ent[6..8].copy_from_slice(&1u16.to_le_bytes());
            ent[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
            ent[16..24].copy_from_slice(&16u64.to_le_bytes());
            dynsym.extend_from_slice(&ent);
        }

        let align8 = |b: &mut Vec<u8>| {
            while !b.len().is_multiple_of(8) {
                b.push(0);
            }
        };

        let mut buf = vec![0u8; 64];
        align8(&mut buf);
        let dynstr_off = buf.len();
        buf.extend_from_slice(&dynstr);

        align8(&mut buf);
        let dynsym_off = buf.len();
        buf.extend_from_slice(&dynsym);

        align8(&mut buf);
        let dynamic_off = buf.len();
        buf.extend_from_slice(&dynamic);

        let fatbin_layout = nv_fatbin.map(|fb| {
            align8(&mut buf);
            let off = buf.len();
            buf.extend_from_slice(fb);
            (off, fb.len())
        });

        align8(&mut buf);
        let shstr_off = buf.len();
        buf.extend_from_slice(&shstrtab);

        align8(&mut buf);
        let shoff = buf.len();
        let num_shdrs = 5 + usize::from(fatbin_layout.is_some());
        let shstrndx = (num_shdrs - 1) as u16;
        buf.resize(shoff + num_shdrs * 64, 0);

        buf[0..4].copy_from_slice(&ELF_MAGIC);
        buf[4] = 2; // ELF64
        buf[5] = 1; // LSB
        buf[6] = 1;
        buf[16..18].copy_from_slice(&e_type.to_le_bytes());
        buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        buf[20..24].copy_from_slice(&1u32.to_le_bytes());
        buf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        buf[52..54].copy_from_slice(&64u16.to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&(num_shdrs as u16).to_le_bytes());
        buf[62..64].copy_from_slice(&shstrndx.to_le_bytes());

        let write_sh = |dst: &mut [u8],
                        name: u32,
                        ty: u32,
                        off: usize,
                        sz: usize,
                        link: u32,
                        entsz: usize| {
            dst[0..4].copy_from_slice(&name.to_le_bytes());
            dst[4..8].copy_from_slice(&ty.to_le_bytes());
            dst[24..32].copy_from_slice(&(off as u64).to_le_bytes());
            dst[32..40].copy_from_slice(&(sz as u64).to_le_bytes());
            dst[40..44].copy_from_slice(&link.to_le_bytes());
            dst[48..56].copy_from_slice(&8u64.to_le_bytes());
            dst[56..64].copy_from_slice(&(entsz as u64).to_le_bytes());
        };

        write_sh(&mut buf[shoff..shoff + 64], idx_null, 0, 0, 0, 0, 0);
        write_sh(
            &mut buf[shoff + 64..shoff + 128],
            idx_dynstr,
            3,
            dynstr_off,
            dynstr.len(),
            0,
            0,
        );
        write_sh(
            &mut buf[shoff + 128..shoff + 192],
            idx_dynsym,
            11,
            dynsym_off,
            dynsym.len(),
            1,
            24,
        );
        write_sh(
            &mut buf[shoff + 192..shoff + 256],
            idx_dynamic,
            6,
            dynamic_off,
            dynamic.len(),
            1,
            16,
        );
        let mut cur = 4usize;
        if let (Some(name_idx), Some((foff, flen))) = (idx_fatbin, fatbin_layout) {
            write_sh(
                &mut buf[shoff + cur * 64..shoff + (cur + 1) * 64],
                name_idx,
                1,
                foff,
                flen,
                0,
                0,
            );
            cur += 1;
        }
        write_sh(
            &mut buf[shoff + cur * 64..shoff + (cur + 1) * 64],
            idx_shstrtab,
            3,
            shstr_off,
            shstrtab.len(),
            0,
            0,
        );

        buf
    }

    fn build_sass_only_fatbin(archs: &[u32]) -> Vec<u8> {
        let mut entries = Vec::new();
        for &arch in archs {
            let payload = [0x7F, b'E', b'L', b'F', 2, 1, 1, 0];
            let mut hdr = [0u8; 64];
            hdr[0..2].copy_from_slice(&2u16.to_le_bytes()); // FATBIN_KIND_ELF (SASS)
            hdr[2..4].copy_from_slice(&0x0101u16.to_le_bytes());
            hdr[4..8].copy_from_slice(&64u32.to_le_bytes());
            hdr[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());
            hdr[16..20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            hdr[28..32].copy_from_slice(&arch.to_le_bytes());
            entries.extend_from_slice(&hdr);
            entries.extend_from_slice(&payload);
        }
        let mut fb = Vec::with_capacity(16 + entries.len());
        fb.extend_from_slice(&FATBIN_MAGIC_LE);
        fb.extend_from_slice(&1u16.to_le_bytes());
        fb.extend_from_slice(&16u16.to_le_bytes());
        fb.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        fb.extend_from_slice(&entries);
        fb
    }

    /// Minimal recursive-descent RFC 8259 JSON syntax validator for test assertions.
    struct JsonValidator<'a> {
        b: &'a [u8],
        pos: usize,
    }

    impl<'a> JsonValidator<'a> {
        fn validate(text: &'a str) -> Result<(), String> {
            let mut v = Self {
                b: text.as_bytes(),
                pos: 0,
            };
            v.skip_ws();
            v.parse_value()?;
            v.skip_ws();
            if v.pos != v.b.len() {
                return Err(format!("trailing bytes at offset {}", v.pos));
            }
            Ok(())
        }

        fn skip_ws(&mut self) {
            while self.pos < self.b.len()
                && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
        }

        fn parse_value(&mut self) -> Result<(), String> {
            self.skip_ws();
            let Some(&ch) = self.b.get(self.pos) else {
                return Err("unexpected EOF".to_owned());
            };
            match ch {
                b'{' => self.parse_object(),
                b'[' => self.parse_array(),
                b'"' => self.parse_string(),
                b't' => self.expect_lit(b"true"),
                b'f' => self.expect_lit(b"false"),
                b'n' => self.expect_lit(b"null"),
                b'-' | b'0'..=b'9' => self.parse_number(),
                other => Err(format!("unexpected byte '{}' at {}", other as char, self.pos)),
            }
        }

        fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
            if self.b.get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(format!("invalid literal at {}", self.pos))
            }
        }

        fn parse_string(&mut self) -> Result<(), String> {
            self.pos += 1; // opening '"'
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                self.pos += 1;
                if c == b'"' {
                    return Ok(());
                }
                if c < 0x20 {
                    return Err("unescaped control character in JSON string".to_owned());
                }
                if c == b'\\' {
                    let Some(&esc) = self.b.get(self.pos) else {
                        return Err("truncated escape".to_owned());
                    };
                    self.pos += 1;
                    if esc == b'u' {
                        for _ in 0..4 {
                            let Some(&h) = self.b.get(self.pos) else {
                                return Err("truncated \\uXXXX".to_owned());
                            };
                            if !h.is_ascii_hexdigit() {
                                return Err("invalid hex in \\uXXXX".to_owned());
                            }
                            self.pos += 1;
                        }
                    } else if !matches!(esc, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't')
                    {
                        return Err(format!("invalid JSON escape \\{}", esc as char));
                    }
                }
            }
            Err("unterminated JSON string".to_owned())
        }

        fn parse_number(&mut self) -> Result<(), String> {
            if self.b.get(self.pos) == Some(&b'-') {
                self.pos += 1;
            }
            let start = self.pos;
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == start {
                return Err("expected digit in JSON number".to_owned());
            }
            if self.b.get(self.pos) == Some(&b'.') {
                self.pos += 1;
                let fstart = self.pos;
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                if self.pos == fstart {
                    return Err("expected fractional digit".to_owned());
                }
            }
            Ok(())
        }

        fn parse_array(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.b.get(self.pos) == Some(&b']') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.parse_value()?;
                self.skip_ws();
                match self.b.get(self.pos) {
                    Some(&b',') => {
                        self.pos += 1;
                    }
                    Some(&b']') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
                }
            }
        }

        fn parse_object(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.b.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.skip_ws();
                if self.b.get(self.pos) != Some(&b'"') {
                    return Err(format!("expected object key string at {}", self.pos));
                }
                self.parse_string()?;
                self.skip_ws();
                if self.b.get(self.pos) != Some(&b':') {
                    return Err(format!("expected ':' at {}", self.pos));
                }
                self.pos += 1;
                self.parse_value()?;
                self.skip_ws();
                match self.b.get(self.pos) {
                    Some(&b',') => {
                        self.pos += 1;
                    }
                    Some(&b'}') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
                }
            }
        }
    }

    #[test]
    fn cuda_prefix_filter_rejects_posix_and_python_false_positives() {
        for valid in [
            "cuInit",
            "cuGetExportTable",
            "cuLaunchKernel",
            "cu_internal_hook",
            "cudaMalloc",
            "cudaNonExistent999",
            "__cudaRegisterFatBinary",
            "cublasSgemm_v2",
            "cublasLtMatmul",
            "cudnnCreate",
            "cufftPlan1d",
            "curandCreateGenerator",
            "ncclAllReduce",
            "nvrtcCompileProgram",
            "nvvmCreateProgram",
            "nvvmCompileProgram",
            "nvJitLinkVersion",
            "nvmlInit_v2",
            "nvtxRangePushA",
            "cuMemPrefetchAsync",
            "cuMemAdvise",
            "cudaMemPrefetchAsync",
            "cudaMemAdvise",
        ] {
            assert!(
                is_cuda_ecosystem_symbol(valid),
                "expected '{valid}' to match CUDA ecosystem prefix"
            );
        }

        for unrelated in [
            "cu",
            "current_time",
            "current_thread",
            "cursor_move",
            "custom_kernel_init",
            "curl_easy_init",
            "curses_version",
            "cuserid",
            "PyObject_Call",
            "malloc",
            "_ZN2at4cuda15getCurrentStreamEv",
        ] {
            assert!(
                !is_cuda_ecosystem_symbol(unrelated),
                "unrelated symbol '{unrelated}' must NOT match CUDA ecosystem prefix"
            );
        }
    }

    #[test]
    fn builtin_export_manifest_includes_core_driver_runtime_blas_nccl_nvml_and_compat_symbols() {
        let set: HashSet<&str> = BUILTIN_AMDA_EXPORTS.iter().copied().collect();
        assert!(
            set.len() >= 1000,
            "expected >= 1000 builtin AMDA exports, got {}",
            set.len()
        );
        for required in [
            "cuInit",
            "cuLaunchKernel",
            "cuGetExportTable",
            "cudaMalloc",
            "cudaFree",
            "__cudaRegisterFatBinary",
            "cublasSgemm_v2",
            "cublasLtMatmul",
            "cudnnCreate",
            "cufftPlan1d",
            "curandCreateGenerator",
            "ncclAllReduce",
            "nvrtcCompileProgram",
            "nvvmCreateProgram",
            "nvvmCompileProgram",
            "nvJitLinkVersion",
            "nvmlInit_v2",
            "nvtxRangePushA",
            "amdaWheelFlashAttnBwd",
            "amdaWheelFlashAttnVarlenBwd",
            "cquantize_blockwise_bf16_nf4",
            "cquantize_blockwise_bf16_nf4_i64",
            "cdequantize_blockwise_bf16_nf4_i64",
            "cadam_8bit_blockwise_grad_bf16",
            "coptimizer8bit_blockwise_grad_bf16",
            "cadam32bit_grad_bf16",
            "cgemm_4bit_bf16",
            "cgemm_4bit_inference_naive_bf16",
            "cget_managed_ptr",
            "cprefetch",
            "cuMemPrefetchAsync",
            "cuMemAdvise",
            "cudaMemPrefetchAsync",
            "cudaMemAdvise",
        ] {
            assert!(set.contains(required), "missing builtin export '{required}'");
        }
    }

    #[test]
    fn audit_passes_resolved_symbols_ignores_non_cuda_warns_static_cudart_and_dry_compiles_multi_isa() {
        let tmp = env::temp_dir().join(format!("amda_audit_pass_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let sp = tmp.join("venv/lib/python3.12/site-packages/vllm");
        let shim_dir = tmp.join("shims");
        fs::create_dir_all(&sp).unwrap();
        fs::create_dir_all(&shim_dir).unwrap();

        // Also verify skipped directories (`.git`, `__pycache__`, `.cache`, `target/debug`) are ignored.
        for skipped in [
            tmp.join("venv/.git"),
            tmp.join("venv/__pycache__"),
            tmp.join("venv/.cache"),
            tmp.join("venv/target/debug"),
        ] {
            fs::create_dir_all(&skipped).unwrap();
            let bad_elf = build_test_host_elf64(
                ET_EXEC,
                &[],
                &[("cudaShouldBeSkippedInIgnoredDir", STB_GLOBAL)],
                &[],
                None,
            );
            fs::write(skipped.join("ignored_bin"), bad_elf).unwrap();
        }

        // Custom shim `.so` exporting an extra symbol to test `--shim-dir` ELF `.dynsym` merging.
        let custom_shim = build_test_host_elf64(
            ET_DYN,
            &["libc.so.6"],
            &[],
            &["cudaCustomShimExtension123"],
            None,
        );
        fs::write(shim_dir.join("libamda_cuda.so"), custom_shim).unwrap();

        // 1. Valid CUDA binary with embedded PTX fatbin, resolved `cudaMalloc` + `cudaCustomShimExtension123`,
        //    non-CUDA `current_time`/`curl_easy_init` symbols (must be ignored), weak missing CUDA symbol
        //    (must be ignored), and `cuGetExportTable` WITHOUT `libcudart.so*` (triggers #33 warning).
        let ptx_fb = build_lz4_ptx_fatbin(VALID_AUDIT_PTX);
        let app_elf = build_test_host_elf64(
            ET_EXEC,
            &["libcuda.so.1", "libcublas.so.12", "libc.so.6"],
            &[
                ("cudaMalloc", STB_GLOBAL),
                ("cublasSgemm_v2", STB_GLOBAL),
                ("cudaCustomShimExtension123", STB_GLOBAL),
                ("cuGetExportTable", STB_GLOBAL),
                ("current_time", STB_GLOBAL),
                ("cursor_position", STB_GLOBAL),
                ("curl_easy_init", STB_GLOBAL),
                ("cudaWeakOptionalHook999", STB_WEAK),
            ],
            &[],
            Some(&ptx_fb),
        );
        let app_path = tmp.join("venv/bin_app");
        fs::write(&app_path, app_elf).unwrap();

        // 2. Shimmed SASS-only PyPI wheel `vllm/_C.abi3.so` -> non-fatal `shimmed_sass_wheels`.
        let sass_fb = build_sass_only_fatbin(&[80, 89, 90]);
        let vllm_so = build_test_host_elf64(
            ET_DYN,
            &["libcudart.so.12"],
            &[("cudaMalloc", STB_GLOBAL)],
            &[],
            Some(&sass_fb),
        );
        fs::write(sp.join("_C.abi3.so"), vllm_so).unwrap();

        let json_out_path = tmp.join("report.json");
        cmd_audit(&[
            tmp.join("venv").to_string_lossy().into_owned(),
            "--targets".to_owned(),
            "gfx942,gfx950,gfx1201,gfx1100,gfx1030".to_owned(),
            "--shim-dir".to_owned(),
            shim_dir.to_string_lossy().into_owned(),
            "--json".to_owned(),
            "-o".to_owned(),
            json_out_path.to_string_lossy().into_owned(),
        ])
        .expect("audit should pass with exit 0");

        let json_str = fs::read_to_string(&json_out_path).expect("read report.json");
        JsonValidator::validate(&json_str).expect("emitted --json report must be valid RFC 8259 JSON");
        assert!(json_str.contains("\"passed\": true"));
        assert!(json_str.contains("\"cuGetExportTable\"") || json_str.contains("LD_PRELOAD=/opt/amda/lib/libcudart.so.12"));
        assert!(json_str.contains("\"wheel\": \"vllm/_C\""));

        let opts = AuditOptions {
            paths: vec![tmp.join("venv")],
            targets: DEFAULT_AUDIT_TARGETS.to_vec(),
            shim_dir: Some(shim_dir),
            tier0_only: false,
            jobs: None,
            json: false,
            output_file: None,
        };
        let report = run_audit(&opts).expect("run_audit");
        assert!(report.passed());
        assert_eq!(report.files_scanned, 2);
        assert!(report.missing_symbols.is_empty());
        assert!(report.unshimmed_sass_only.is_empty());
        assert!(report.ptx_compile_errors.is_empty());
        assert_eq!(report.cuda_symbols_checked, 4); // cudaMalloc, cublasSgemm_v2, cudaCustomShimExtension123, cuGetExportTable
        assert_eq!(report.cuda_symbols_resolved, 4);
        assert_eq!(report.static_cudart_binaries.len(), 1);
        assert!(report.static_cudart_binaries[0]
            .remediation
            .contains("LD_PRELOAD=/opt/amda/lib/libcudart.so.12"));
        assert_eq!(report.shimmed_sass_wheels.len(), 1);
        assert_eq!(report.shimmed_sass_wheels[0].wheel, "vllm/_C");
        assert_eq!(report.fatbins.ptx_fatbins, 1);
        assert_eq!(report.fatbins.sass_only_fatbins, 1);
        assert_eq!(report.fatbins.ptx_archs, vec!["compute_80".to_owned()]);
        assert_eq!(report.per_isa_ptx.len(), 5);
        for isa_stat in &report.per_isa_ptx {
            assert_eq!(isa_stat.modules_total, 1);
            assert_eq!(isa_stat.modules_passed, 1);
            assert!(isa_stat.kernels_compiled >= 1);
            assert_eq!(isa_stat.zero_spill_kernels, isa_stat.kernels_compiled);
            assert_eq!(isa_stat.spilled_kernels, 0);
        }

        let human = report.to_human_string();
        assert!(human.contains("[PASS]"));
        assert!(human.contains("[WARN #33]"));
        assert!(human.contains("[SHIMMED]"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn audit_fails_on_missing_cuda_symbol_and_unshimmed_closed_vendor_sass_so() {
        let tmp = env::temp_dir().join(format!("amda_audit_fail_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Case A: Missing `cudaNonExistent999` symbol -> fail
        let missing_sym_elf = build_test_host_elf64(
            ET_EXEC,
            &["libcudart.so.12"],
            &[
                ("cudaMalloc", STB_GLOBAL),
                ("cudaNonExistent999", STB_GLOBAL),
                ("current_time", STB_GLOBAL),
            ],
            &[],
            None,
        );
        let missing_path = tmp.join("missing_sym_app");
        fs::write(&missing_path, missing_sym_elf).unwrap();

        let rep_missing = run_audit(&AuditOptions {
            paths: vec![missing_path.clone()],
            tier0_only: true,
            ..AuditOptions::default()
        })
        .expect("run_audit on missing symbol binary");
        assert!(!rep_missing.passed());
        assert_eq!(rep_missing.missing_symbols.len(), 1);
        assert_eq!(rep_missing.missing_symbols[0].symbol, "cudaNonExistent999");
        assert!(cmd_audit(&[
            missing_path.to_string_lossy().into_owned(),
            "--tier0-only".to_owned(),
        ])
        .is_err());

        // Case B: Unshimmed `closed_vendor.so` SASS-only -> fail
        let sass_fb = build_sass_only_fatbin(&[80, 90]);
        let closed_elf = build_test_host_elf64(
            ET_DYN,
            &["libcudart.so.12"],
            &[("cudaMalloc", STB_GLOBAL)],
            &[],
            Some(&sass_fb),
        );
        let closed_path = tmp.join("closed_vendor.so");
        fs::write(&closed_path, closed_elf).unwrap();

        let rep_closed = run_audit(&AuditOptions {
            paths: vec![closed_path.clone()],
            tier0_only: true,
            ..AuditOptions::default()
        })
        .expect("run_audit on unshimmed closed_vendor.so");
        assert!(!rep_closed.passed());
        assert!(rep_closed.missing_symbols.is_empty());
        assert_eq!(rep_closed.unshimmed_sass_only.len(), 1);
        assert_eq!(
            rep_closed.unshimmed_sass_only[0].sass_archs,
            vec!["sm_80".to_owned(), "sm_90".to_owned()]
        );
        JsonValidator::validate(&rep_closed.to_json()).expect("valid failure JSON");
        assert!(cmd_audit(&[
            closed_path.to_string_lossy().into_owned(),
            "--tier0-only".to_owned(),
        ])
        .is_err());

        // Case C: Invalid PTX instruction inside embedded fatbin -> fail
        let bad_ptx = ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry broken() {\n    totally_nonexistent_ptx_opcode.u32 %r1, %r2;\n    ret;\n}\n";
        let bad_fb = build_lz4_ptx_fatbin(bad_ptx);
        let bad_ptx_elf = build_test_host_elf64(ET_EXEC, &[], &[], &[], Some(&bad_fb));
        let bad_ptx_path = tmp.join("bad_ptx_app");
        fs::write(&bad_ptx_path, bad_ptx_elf).unwrap();

        let rep_bad_ptx = run_audit(&AuditOptions {
            paths: vec![bad_ptx_path],
            targets: vec![IsaTarget::Gfx942, IsaTarget::Gfx1100],
            tier0_only: true,
            ..AuditOptions::default()
        })
        .expect("run_audit on invalid PTX");
        assert!(!rep_bad_ptx.passed());
        assert_eq!(rep_bad_ptx.ptx_compile_errors.len(), 2);
        JsonValidator::validate(&rep_bad_ptx.to_json()).expect("valid PTX error JSON");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn audit_classifies_all_shimmed_wheels_deduplicates_ptx_and_detects_ggml_ir_fingerprints() {
        for (rel_path, expected_family) in [
            ("site-packages/flash_attn_2_cuda.cpython-312-x86_64-linux-gnu.so", "flash_attn"),
            ("site-packages/vllm/_C.abi3.so", "vllm/_C"),
            ("site-packages/vllm/_moe_C.abi3.so", "vllm/_moe_C"),
            ("site-packages/sgl_kernel/sm90/common_ops.abi3.so", "sgl_kernel"),
            ("site-packages/bitsandbytes/libbitsandbytes_cuda128.so", "bitsandbytes"),
            ("site-packages/xformers/_C_flashattention.so", "xformers"),
        ] {
            assert_eq!(
                classify_shimmed_sass_wheel_path(Path::new(rel_path)),
                Some(expected_family),
                "unexpected wheel classification for {rel_path}"
            );
        }
        assert_eq!(
            classify_shimmed_sass_wheel_path(Path::new("site-packages/closed_vendor.so")),
            None
        );

        let tmp = env::temp_dir().join(format!("amda_audit_fp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // `quantize_q8_1<float>` kernel signature recognized by `fingerprint_ggml_quantize_q8_1`
        let quant_ptx = concat!(
            ".version 8.0\n",
            ".target sm_80\n",
            ".address_size 64\n",
            ".visible .entry _Z13quantize_q8_1IfEvPKT_Pvllii4int3(\n",
            "    .param .u64 p0,\n",
            "    .param .u64 p1,\n",
            "    .param .u64 p2,\n",
            "    .param .u64 p3,\n",
            "    .param .u64 p4,\n",
            "    .param .u64 p5,\n",
            "    .param .u64 p6,\n",
            "    .param .u32 p7,\n",
            "    .param .align 4 .b8 p8[12]\n",
            ") {\n",
            "    .reg .b64 %rd<4>;\n",
            "    .reg .f32 %f<2>;\n",
            "    .reg .b32 %r<2>;\n",
            "    ld.param.u64 %rd1, [p0];\n",
            "    ld.param.u64 %rd2, [p1];\n",
            "    cvta.to.global.u64 %rd1, %rd1;\n",
            "    cvta.to.global.u64 %rd2, %rd2;\n",
            "    ld.global.f32 %f1, [%rd1];\n",
            "    mov.b32 %r1, %f1;\n",
            "    st.global.u32 [%rd2], %r1;\n",
            "    ret;\n",
            "}\n"
        );
        let fb = build_lz4_ptx_fatbin(quant_ptx);
        let elf_a = build_test_host_elf64(ET_DYN, &[], &[], &[], Some(&fb));
        let elf_b = build_test_host_elf64(ET_DYN, &[], &[], &[], Some(&fb));
        fs::write(tmp.join("liba.so"), elf_a).unwrap();
        fs::write(tmp.join("libb.so"), elf_b).unwrap();

        let report = run_audit(&AuditOptions {
            paths: vec![tmp.clone()],
            targets: vec![IsaTarget::Gfx942, IsaTarget::Gfx1201],
            tier0_only: true,
            ..AuditOptions::default()
        })
        .expect("run_audit fingerprint & dedup");

        assert!(report.passed());
        assert_eq!(report.files_scanned, 2);
        assert_eq!(report.fatbins.total, 2);
        assert_eq!(report.ptx_modules_unique, 1, "identical PTX across 2 ELFs must deduplicate");
        assert!(
            report
                .fingerprinted_kernels
                .iter()
                .any(|fp| fp.family == "ggml_quantize_q8_1"),
            "expected ggml_quantize_q8_1 fingerprint match, got {:?}",
            report.fingerprinted_kernels
        );
        JsonValidator::validate(&report.to_json()).expect("valid JSON with fingerprinted_kernels");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn non_relfatbin_many_extern_ptx_records_stream_without_rdc_concat() {
        let tmp = env::temp_dir().join(format!("amda_audit_many_ext_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let mut nv_fatbin = Vec::new();
        for idx in 0..10usize {
            let ptx = format!(
                ".version 8.0\n\
                 .target sm_80\n\
                 .address_size 64\n\
                 .extern .func (.param .u32 res) helper_{idx}(.param .u32 x);\n\
                 .visible .entry k_stream_{idx}(.param .u64 out, .param .u32 n) {{\n\
                     .reg .pred %p<2>;\n\
                     .reg .b32 %r<5>;\n\
                     .reg .b64 %rd<3>;\n\
                     ld.param.u64 %rd1, [out];\n\
                     ld.param.u32 %r1, [n];\n\
                     mov.u32 %r2, %tid.x;\n\
                     setp.ge.u32 %p1, %r2, %r1;\n\
                     @%p1 bra DONE_{idx};\n\
                     mad.wide.u32 %rd2, %r2, 4, %rd1;\n\
                     add.u32 %r3, %r2, {idx};\n\
                     st.global.u32 [%rd2], %r3;\n\
                 DONE_{idx}:\n\
                     ret;\n\
                 }}\n"
            );
            nv_fatbin.extend_from_slice(&build_lz4_ptx_fatbin(&ptx));
            while !nv_fatbin.len().is_multiple_of(8) {
                nv_fatbin.push(0);
            }
        }
        let elf = build_test_host_elf64(ET_DYN, &[], &[], &[], Some(&nv_fatbin));
        let path = tmp.join("libmany_fatbins.so");
        fs::write(&path, elf).unwrap();

        let report = run_audit(&AuditOptions {
            paths: vec![path],
            targets: vec![IsaTarget::Gfx942],
            tier0_only: true,
            jobs: Some(2),
            ..AuditOptions::default()
        })
        .expect("run_audit streaming >8 non-relfatbin PTX records");

        assert!(report.passed(), "unexpected errors: {:?}", report.ptx_compile_errors);
        assert_eq!(report.fatbins.total, 10);
        assert_eq!(report.ptx_modules_unique, 10, "must not concatenate >8 non-relfatbin records");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue230_canary_symbols_vllm_optional_wheels_and_zero_entry_ptx_pass_audit() {
        let builtins: HashSet<&str> = BUILTIN_AMDA_EXPORTS.iter().copied().collect();
        for sym in [
            "cuCtxFromGreenCtx",
            "cuDevResourceGenerateDesc",
            "cuDevSmResourceSplitByCount",
            "cuDeviceGetDevResource",
            "cuGreenCtxCreate",
            "cuGreenCtxDestroy",
            "cuGreenCtxGetDevResource",
            "cuGreenCtxStreamCreate",
            "cublasXtCreate",
            "cublasXtDestroy",
            "cublasXtDeviceSelect",
            "cublasXtSetBlockDim",
            "cublasXtSetCpuRoutine",
            "cublasXtSetCpuRatio",
            "cublasXtSetPinningMemMode",
            "cublasXtSgemm",
            "cublasXtDgemm",
            "cublasXtCgemm",
            "cublasXtZgemm",
            "cublasXtSsymm",
            "cublasXtDsyrk",
            "cublasXtCherkx",
            "cublasXtZtrsm",
        ] {
            assert!(
                builtins.contains(sym),
                "expected #230 symbol '{sym}' in BUILTIN_AMDA_EXPORTS"
            );
        }

        for (rel, expected_wheel) in [
            ("/venv/lib/python3.10/site-packages/vllm/_deepselect_C.abi3.so", "vllm"),
            ("/venv/lib/python3.10/site-packages/vllm/_flashkda_C.abi3.so", "vllm"),
            ("/venv/lib/python3.10/site-packages/vllm/_flashmla_C.abi3.so", "vllm"),
            ("/venv/lib/python3.10/site-packages/vllm/_flashmla_extension_C.abi3.so", "vllm"),
            ("/venv/lib/python3.10/site-packages/vllm/vllm_flash_attn/_vllm_fa3_C.abi3.so", "flash_attn"),
        ] {
            assert_eq!(
                classify_shimmed_sass_wheel_path(Path::new(rel)),
                Some(expected_wheel),
                "expected {rel} to classify as shimmed {expected_wheel}"
            );
        }

        let tmp = env::temp_dir().join(format!("amda_audit_230_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let stub_ptx = ".version 9.0\n.target sm_120\n.address_size 64\n.visible .global .align 1 .b8 cpo[1];\n";
        let mixed_ptx = ".version 9.0\n.target sm_120\n.address_size 64\n\
            .visible .entry barrier_kernel(.param .u64 p) {\n\
                .reg .u64 %rd<2>;\n\
                .reg .u32 %r<2>;\n\
                ld.param.u64 %rd0, [p];\n\
                mov.u32 %r0, %cluster_ctarank;\n\
                st.global.u32 [%rd0], %r0;\n\
                ret;\n\
            }\n\
            .visible .entry multimem_barrier_kernel(.param .u64 p) {\n\
                .reg .u64 %rd<2>;\n\
                .reg .u32 %r<2>;\n\
                ld.param.u64 %rd0, [p];\n\
                multimem.ld_reduce.relaxed.sys.global.add.u32 %r0, [%rd0];\n\
                ret;\n\
            }\n";
        let mut nv_fatbin = build_lz4_ptx_fatbin(stub_ptx);
        while !nv_fatbin.len().is_multiple_of(8) {
            nv_fatbin.push(0);
        }
        nv_fatbin.extend_from_slice(&build_lz4_ptx_fatbin(mixed_ptx));
        let elf = build_test_host_elf64(
            ET_DYN,
            &[],
            &[("cuGreenCtxCreate", 1), ("cublasXtSgemm", 1)],
            &[],
            Some(&nv_fatbin),
        );
        let so_path = tmp.join("libcanary230.so");
        fs::write(&so_path, elf).unwrap();

        let report = run_audit(&AuditOptions {
            paths: vec![so_path],
            targets: vec![
                IsaTarget::Gfx942,
                IsaTarget::Gfx950,
                IsaTarget::Gfx1201,
                IsaTarget::Gfx1100,
                IsaTarget::Gfx1030,
            ],
            ..AuditOptions::default()
        })
        .expect("run_audit #230 canary check");

        assert!(
            report.passed(),
            "expected #230 audit to pass across all 5 ISAs: missing={:?}, ptx_errs={:?}",
            report.missing_symbols,
            report.ptx_compile_errors
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}
