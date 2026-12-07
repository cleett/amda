//! External LLVM/LLD/llvm-objdump discovery and AMDGPU object/disassembly invocation.

use crate::error::CompileError;
use amda_elf::IsaTarget;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Discovered external LLVM binary paths (`clang++`, `opt`, `llc`, `ld.lld`, `llvm-objdump`, `llvm-mc`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlvmToolchain {
    pub clang_cxx: Option<PathBuf>,
    pub opt: Option<PathBuf>,
    pub llc: Option<PathBuf>,
    pub lld: Option<PathBuf>,
    pub objdump: Option<PathBuf>,
    pub llvm_mc: Option<PathBuf>,
}

impl LlvmToolchain {
    /// Probes `AMDA_CLANG`, `AMDA_OPT`, `AMDA_LLC`, `AMDA_LLD`, `AMDA_LLVM_OBJDUMP`, `AMDA_LLVM_MC`,
    /// `AMDA_SIDECAR_DIR`, `<prefix>/sidecar/bin`, `PATH`, and system LLVM directories.
    /// Returns an empty toolchain when `AMDA_DISABLE_EXTERNAL_LLVM=1` is set.
    pub fn discover() -> Self {
        if env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1") {
            return Self::default();
        }
        let llc = find_tool(
            "AMDA_LLC",
            &[
                "llc", "llc-22", "llc-21", "llc-20", "llc-19", "llc-18", "llc-17",
            ],
        );
        let clang_cxx = find_clang_tool(llc.as_deref());
        let opt = find_opt_tool(llc.as_deref());
        Self {
            clang_cxx,
            opt,
            llc,
            lld: find_tool(
                "AMDA_LLD",
                &[
                    "ld.lld",
                    "ld.lld-22",
                    "ld.lld-21",
                    "ld.lld-20",
                    "ld.lld-19",
                    "ld.lld-18",
                    "ld.lld-17",
                ],
            ),
            objdump: find_tool(
                "AMDA_LLVM_OBJDUMP",
                &[
                    "llvm-objdump",
                    "llvm-objdump-22",
                    "llvm-objdump-21",
                    "llvm-objdump-20",
                    "llvm-objdump-19",
                    "llvm-objdump-18",
                    "llvm-objdump-17",
                ],
            ),
            llvm_mc: find_tool(
                "AMDA_LLVM_MC",
                &[
                    "llvm-mc",
                    "llvm-mc-22",
                    "llvm-mc-21",
                    "llvm-mc-20",
                    "llvm-mc-19",
                    "llvm-mc-18",
                    "llvm-mc-17",
                ],
            ),
        }
    }

    /// Returns `true` when both `llc` and `ld.lld` are available to produce native ELF HSACOs.
    pub fn has_codegen_tools(&self) -> bool {
        self.llc.is_some() && self.lld.is_some()
    }

    /// Returns `true` when `clang++`, `llc`, and `ld.lld` are available for `.cu` -> AMDGPU compilation.
    pub fn has_clang_cu_frontend(&self) -> bool {
        self.clang_cxx.is_some() && self.llc.is_some() && self.lld.is_some()
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self, CompileError> {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("amda_{prefix}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&dir)
            .map_err(|e| CompileError::CacheIo(format!("create temp dir: {e}")))?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Compiles `llvm_ir` to an AMDGPU HSACO ELF64 shared object via `llc` + `ld.lld`.
pub fn compile_llvm_ir_to_hsaco(llvm_ir: &str, target: IsaTarget) -> Result<Vec<u8>, CompileError> {
    let tools = LlvmToolchain::discover();
    let llc = tools.llc.ok_or_else(|| {
        CompileError::LoweringError("llc not found in AMDA_LLC or PATH".to_owned())
    })?;
    let lld = tools.lld.ok_or_else(|| {
        CompileError::LoweringError("ld.lld not found in AMDA_LLD or PATH".to_owned())
    })?;

    let tmp = TempDirGuard::create("llc")?;
    let ll_path = tmp.path().join("kernel.ll");
    let opt_bc_path = tmp.path().join("kernel.opt.bc");
    let obj_path = tmp.path().join("kernel.o");
    let hsaco_path = tmp.path().join("kernel.hsaco");

    fs::write(&ll_path, llvm_ir)
        .map_err(|e| CompileError::CacheIo(format!("write temp LLVM IR: {e}")))?;

    let llc_input = if let Some(opt) = tools.opt {
        let opt_out = Command::new(&opt)
            .args(["-O2"])
            .arg(&ll_path)
            .arg("-o")
            .arg(&opt_bc_path)
            .output()
            .map_err(|e| CompileError::LoweringError(format!("failed to execute opt: {e}")))?;
        if !opt_out.status.success() {
            return Err(CompileError::LoweringError(format!(
                "opt failed ({}): {}",
                opt_out.status,
                String::from_utf8_lossy(&opt_out.stderr)
            )));
        }
        opt_bc_path
    } else {
        ll_path
    };

    let mcpu = format!("-mcpu={}", target.as_str());
    let llc_out = Command::new(&llc)
        .args(["-march=amdgcn", &mcpu, "-filetype=obj", "-O2"])
        .arg(&llc_input)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute llc: {e}")))?;
    if !llc_out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "llc failed ({}): {}",
            llc_out.status,
            String::from_utf8_lossy(&llc_out.stderr)
        )));
    }

    let lld_out = Command::new(&lld)
        .args(["-shared"])
        .arg(&obj_path)
        .arg("-o")
        .arg(&hsaco_path)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute ld.lld: {e}")))?;
    if !lld_out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "ld.lld failed ({}): {}",
            lld_out.status,
            String::from_utf8_lossy(&lld_out.stderr)
        )));
    }

    fs::read(&hsaco_path)
        .map_err(|e| CompileError::CacheIo(format!("read linked HSACO: {e}")))
}

/// Disassembles an HSACO binary with `llvm-objdump` if installed on the host.
/// Returns `Ok(None)` when `llvm-objdump` is not present.
pub fn disassemble_hsaco_with_objdump(
    hsaco: &[u8],
    target: IsaTarget,
) -> Result<Option<String>, CompileError> {
    let tools = LlvmToolchain::discover();
    let Some(objdump) = tools.objdump else {
        return Ok(None);
    };

    let tmp = TempDirGuard::create("objdump")?;
    let hsaco_path = tmp.path().join("kernel.hsaco");
    fs::write(&hsaco_path, hsaco)
        .map_err(|e| CompileError::CacheIo(format!("write temp HSACO: {e}")))?;

    let mcpu = format!("--mcpu={}", target.as_str());
    let out = Command::new(&objdump)
        .args(["-d", "--triple=amdgcn-amd-amdhsa", &mcpu])
        .arg(&hsaco_path)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute llvm-objdump: {e}")))?;
    if !out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "llvm-objdump failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    if !text.contains("Disassembly of section .text:")
        || text.contains("<invalid>")
        || text.contains("invalid instruction")
        || text.contains(".long 0x")
        || text.contains("v_illegal")
    {
        return Err(CompileError::LoweringError(format!(
            "llvm-objdump reported invalid or undecodable machine instruction:\n{text}"
        )));
    }
    Ok(Some(text))
}

fn find_clang_tool(llc: Option<&std::path::Path>) -> Option<PathBuf> {
    if let Some(p) = env::var_os("AMDA_CLANG").filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(llc_path) = llc {
        if let Some(fname) = llc_path.file_name().and_then(|s| s.to_str()) {
            if let Some(suffix) = fname.strip_prefix("llc") {
                let sibling_versioned = llc_path.with_file_name(format!("clang++{suffix}"));
                if sibling_versioned.is_file() {
                    return Some(sibling_versioned);
                }
            }
        }
        let sibling_clang = llc_path.with_file_name("clang++");
        if sibling_clang.is_file() {
            return Some(sibling_clang);
        }
    }
    find_tool(
        "AMDA_CLANG",
        &[
            "clang++-22",
            "clang++-21",
            "clang++-20",
            "clang++-19",
            "clang++-18",
            "clang++-17",
            "clang++",
        ],
    )
}

fn find_opt_tool(llc: Option<&std::path::Path>) -> Option<PathBuf> {
    if let Some(p) = env::var_os("AMDA_OPT").filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(llc_path) = llc {
        if let Some(fname) = llc_path.file_name().and_then(|s| s.to_str()) {
            if let Some(suffix) = fname.strip_prefix("llc") {
                let sibling_versioned = llc_path.with_file_name(format!("opt{suffix}"));
                if sibling_versioned.is_file() {
                    return Some(sibling_versioned);
                }
            }
        }
        let sibling_opt = llc_path.with_file_name("opt");
        if sibling_opt.is_file() {
            return Some(sibling_opt);
        }
    }
    find_tool(
        "AMDA_OPT",
        &[
            "opt", "opt-22", "opt-21", "opt-20", "opt-19", "opt-18", "opt-17",
        ],
    )
}

fn find_tool(env_var: &str, candidates: &[&str]) -> Option<PathBuf> {
    if let Some(p) = env::var_os(env_var).filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let mut dirs = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !dirs.iter().any(|d| d == &p) {
            dirs.push(p);
        }
    };

    // 1. Optional Tier 1 LLVM Sidecar (`AMDA_SIDECAR_DIR` or `<prefix>/{sidecar,llvm}/bin`)
    if let Some(sidecar) = env::var_os("AMDA_SIDECAR_DIR").filter(|v| !v.is_empty()) {
        let sp = PathBuf::from(sidecar);
        push_unique(sp.join("bin"));
        push_unique(sp);
    }
    for prefix in discover_amda_install_prefixes() {
        push_unique(prefix.join("sidecar").join("bin"));
        push_unique(prefix.join("llvm").join("bin"));
        push_unique(prefix.join("bin"));
    }

    let sidecar_only = env::var("AMDA_DISABLE_SYSTEM_LLVM").as_deref() == Ok("1");

    // 2. User `PATH`
    if !sidecar_only {
        if let Some(path_env) = env::var_os("PATH") {
            for p in env::split_paths(&path_env) {
                push_unique(p);
            }
        }

        // 3. System / distro / Homebrew LLVM locations
        for fixed in [
            "/opt/rocm/llvm/bin",
            "/usr/lib/llvm-22/bin",
            "/usr/lib/llvm-21/bin",
            "/usr/lib/llvm-20/bin",
            "/usr/lib/llvm-19/bin",
            "/usr/lib/llvm-18/bin",
            "/usr/lib/llvm-17/bin",
            "/opt/homebrew/opt/llvm/bin",
            "/opt/homebrew/opt/lld/bin",
            "/usr/local/opt/llvm/bin",
            "/usr/local/opt/lld/bin",
        ] {
            push_unique(PathBuf::from(fixed));
        }
    }

    for dir in dirs {
        for name in candidates {
            let full = dir.join(name);
            if full.is_file() {
                return Some(full);
            }
        }
    }

    // 4. Pure-Rust toolchain fallback for `ld.lld`: rustup ships an ELF-capable `gcc-ld/ld.lld`
    if env_var == "AMDA_LLD" {
        if let Some(rustup_lld) = find_rustup_lld() {
            return Some(rustup_lld);
        }
    }
    None
}

/// Discovers AMDA distribution prefixes (`<prefix>`) from both `current_exe()` and `/proc/self/maps`
/// (when loaded via `LD_LIBRARY_PATH` / `dlopen` as `libcuda.so.1` or `libcudart.so.12`).
pub fn discover_amda_install_prefixes() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut add_prefix = |p: PathBuf| {
        if !out.iter().any(|existing| existing == &p) {
            out.push(p);
        }
    };

    if let Ok(exe) = env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            add_prefix(bin_dir.to_path_buf());
            if let Some(parent) = bin_dir.parent() {
                add_prefix(parent.to_path_buf());
            }
        }
    }

    if let Ok(maps) = fs::read_to_string("/proc/self/maps") {
        for line in maps.lines() {
            let Some(pos) = line.find('/') else {
                continue;
            };
            let mapped = line[pos..].trim();
            if !(mapped.contains("libamda_")
                || mapped.contains("libcuda.so")
                || mapped.contains("libcudart.so")
                || mapped.contains("libcublas"))
            {
                continue;
            }
            let pb = PathBuf::from(mapped);
            if let Some(lib_dir) = pb.parent() {
                add_prefix(lib_dir.to_path_buf());
                if let Some(parent) = lib_dir.parent() {
                    add_prefix(parent.to_path_buf());
                }
            }
        }
    }
    out
}

fn find_rustup_lld() -> Option<PathBuf> {
    let home = env::var_os("RUSTUP_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".rustup")))?;
    let toolchains = fs::read_dir(home.join("toolchains")).ok()?;
    let mut tc_paths: Vec<PathBuf> = toolchains.flatten().map(|e| e.path()).collect();
    tc_paths.sort();
    // Prefer `stable-*` toolchains first.
    tc_paths.sort_by_key(|p| {
        let is_stable = p
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.starts_with("stable"));
        !is_stable
    });
    for tc in tc_paths {
        let rustlib = tc.join("lib").join("rustlib");
        let Ok(hosts) = fs::read_dir(&rustlib) else {
            continue;
        };
        for host in hosts.flatten() {
            let cand = host.path().join("bin").join("gcc-ld").join("ld.lld");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}
