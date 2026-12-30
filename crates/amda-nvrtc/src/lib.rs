//! Clean-room drop-in NVRTC (`libnvrtc.so.{12,13}`) & `libnvvm.so.4` backed by AMDA's Clang CUDA
//! frontend and pure-Rust NVVM-IR compiler.

#![allow(non_camel_case_types, non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

pub mod nvvm;
pub use nvvm::*;

use amda_compiler::cache::{
    acquire_single_flight_lock, is_plausible_elf64_hsaco, sha256, write_bytes_atomic,
};
use amda_compiler::clang::{compile_cu_to_hsaco, compile_cu_to_ptx};
use amda_compiler::fatbin::build_lz4_ptx_fatbin;
use amda_compiler::ptx::parse_ptx;
use amda_elf::{parse_hsaco, IsaTarget};
use core::ffi::{c_char, c_int, CStr};
use std::collections::HashMap;
use std::env;
use std::ffi::CString;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub type NvrtcProgram = *mut core::ffi::c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum NvrtcResult {
    NVRTC_SUCCESS = 0,
    NVRTC_ERROR_OUT_OF_MEMORY = 1,
    NVRTC_ERROR_PROGRAM_CREATION_FAILURE = 2,
    NVRTC_ERROR_INVALID_INPUT = 3,
    NVRTC_ERROR_INVALID_PROGRAM = 4,
    NVRTC_ERROR_INVALID_OPTION = 5,
    NVRTC_ERROR_COMPILATION = 6,
    NVRTC_ERROR_BUILTIN_OPERATION_FAILURE = 7,
    NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION = 8,
    NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION = 9,
    NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID = 10,
    NVRTC_ERROR_INTERNAL_ERROR = 11,
}

#[derive(Default)]
struct ProgramState {
    src: String,
    name: String,
    headers: Vec<(String, String)>,
    name_expressions: Vec<String>,
    lowered_names: HashMap<String, CString>,
    ptx: Option<String>,
    cubin: Option<Vec<u8>>,
    log: String,
    compiled: bool,
}

static NEXT_PROG_HANDLE: AtomicU64 = AtomicU64::new(0x5001);
static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);
static PROGRAMS: OnceLock<Mutex<HashMap<usize, ProgramState>>> = OnceLock::new();

fn programs() -> &'static Mutex<HashMap<usize, ProgramState>> {
    PROGRAMS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn nvrtc_try<F>(f: F) -> NvrtcResult
where
    F: FnOnce() -> Result<(), NvrtcResult>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => NvrtcResult::NVRTC_SUCCESS,
        Ok(Err(e)) => e,
        Err(_) => NvrtcResult::NVRTC_ERROR_INTERNAL_ERROR,
    }
}

fn nvrtc_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("AMDA_CACHE_DIR").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir).join("nvrtc"));
    }
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("amda/nvrtc"));
    }
    env::var_os("HOME")
        .filter(|s| !s.is_empty())
        .map(|h| PathBuf::from(h).join(".cache/amda/nvrtc"))
}

fn sanitize_options(raw_opts: &[String]) -> (String, String, Vec<String>) {
    let mut cxx_std = "c++17".to_owned();
    let mut opt_level = "O3".to_owned();
    let mut extra = Vec::new();
    let mut i = 0usize;
    while i < raw_opts.len() {
        let opt = &raw_opts[i];
        if let Some(std_val) = opt.strip_prefix("--std=").or_else(|| opt.strip_prefix("-std=")) {
            cxx_std = std_val.to_owned();
        } else if matches!(opt.as_str(), "-O0" | "-O1" | "-O2" | "-O3" | "-Os") {
            opt_level = opt[1..].to_owned();
        } else if opt.starts_with("-I") || opt.starts_with("-D") || opt.starts_with("-U") {
            extra.push(opt.clone());
            if matches!(opt.as_str(), "-I" | "-D" | "-U") {
                if let Some(next) = raw_opts.get(i + 1) {
                    extra.push(next.clone());
                    i += 1;
                }
            }
        } else if matches!(opt.as_str(), "-fmad=true" | "-fmad=false") {
            extra.push(opt.clone());
        } else if opt == "-include" {
            if let Some(next) = raw_opts.get(i + 1) {
                extra.push("-include".to_owned());
                extra.push(next.clone());
                i += 1;
            }
        } else if opt == "--include-path" {
            if let Some(next) = raw_opts.get(i + 1) {
                extra.push(format!("-I{next}"));
                i += 1;
            }
        } else if let Some(inc) = opt.strip_prefix("--include-path=") {
            extra.push(format!("-I{inc}"));
        }
        // Ignore NVIDIA-specific flags like --gpu-architecture=compute_*, -default-device, etc.
        i += 1;
    }
    (cxx_std, opt_level, extra)
}

fn match_lowered_kernel_name(expr: &str, available_kernels: &[String]) -> Option<String> {
    let trimmed = expr.trim();
    if available_kernels.iter().any(|k| k == trimmed) {
        return Some(trimmed.to_owned());
    }
    // Extract base identifier/qualified path before `<` or `(`.
    let base = trimmed
        .split('<')
        .next()
        .unwrap_or(trimmed)
        .split('(')
        .next()
        .unwrap_or(trimmed)
        .trim();
    let ident = base.rsplit("::").next().unwrap_or(base).trim();
    if !ident.is_empty() {
        if let Some(found) = available_kernels.iter().find(|k| k.contains(ident)) {
            return Some(found.clone());
        }
    }
    available_kernels.first().cloned()
}

fn hex_sha256(bytes: &[u8]) -> String {
    let digest = sha256(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

struct CompiledNvrtcOutput {
    ptx: Option<String>,
    cubin: Vec<u8>,
    kernels: Vec<String>,
    log: String,
}

fn parse_gfx_arch_override(raw: &str) -> Option<IsaTarget> {
    let base = raw
        .trim()
        .split(':')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !base.starts_with("gfx") || base.len() < 4 {
        return None;
    }
    if let Ok(exact) = base.parse::<IsaTarget>() {
        return Some(exact);
    }
    if base == "gfx908" || base == "gfx909" {
        Some(IsaTarget::Gfx908)
    } else if base.starts_with("gfx90") {
        Some(IsaTarget::Gfx90a)
    } else if base.starts_with("gfx91")
        || base.starts_with("gfx92")
        || base.starts_with("gfx93")
        || base.starts_with("gfx94")
    {
        Some(IsaTarget::Gfx942)
    } else if base.starts_with("gfx9") {
        Some(IsaTarget::Gfx950)
    } else if base.starts_with("gfx10") {
        Some(IsaTarget::Gfx1030)
    } else if base.starts_with("gfx115") {
        Some(IsaTarget::Gfx1151)
    } else if base.starts_with("gfx11") {
        Some(IsaTarget::Gfx1100)
    } else if base.starts_with("gfx12")
        || base.starts_with("gfx13")
        || base.starts_with("gfx14")
        || base.starts_with("gfx15")
    {
        Some(IsaTarget::Gfx1201)
    } else {
        None
    }
}

fn decode_kfd_gfx_target_version_with_override(
    ver: u32,
    force_arch: Option<&str>,
) -> Option<IsaTarget> {
    let major = ver / 10_000;
    let minor = (ver / 100) % 100;
    let step = ver % 100;
    if !(9..=15).contains(&major) {
        return None;
    }
    let exact = match ver {
        90_008 => Some(IsaTarget::Gfx908),
        90_010 => Some(IsaTarget::Gfx90a),
        90_402 => Some(IsaTarget::Gfx942),
        90_500 => Some(IsaTarget::Gfx950),
        100_300 => Some(IsaTarget::Gfx1030),
        110_000 => Some(IsaTarget::Gfx1100),
        110_001 => Some(IsaTarget::Gfx1101),
        110_002 => Some(IsaTarget::Gfx1102),
        110_003 => Some(IsaTarget::Gfx1103),
        110_500 => Some(IsaTarget::Gfx1150),
        110_501 => Some(IsaTarget::Gfx1151),
        120_000 => Some(IsaTarget::Gfx1200),
        120_001 => Some(IsaTarget::Gfx1201),
        _ => None,
    };
    let mut isa = exact.unwrap_or_else(|| match (major, minor, step) {
        (9, 0, 8) => IsaTarget::Gfx908,
        (9, 0, 10..=19) => IsaTarget::Gfx90a,
        (9, 0, 0..=9) => IsaTarget::Gfx908,
        (9, 0, _) => IsaTarget::Gfx90a,
        (9, 1..=4, _) => IsaTarget::Gfx942,
        (9, _, _) => IsaTarget::Gfx950,
        (10, _, _) => IsaTarget::Gfx1030,
        (11, 5, _) => IsaTarget::Gfx1151,
        (11, _, _) => IsaTarget::Gfx1100,
        (12..=15, _, _) => IsaTarget::Gfx1201,
        _ => unreachable!("major range 9..=15 validated above"),
    });
    if let Some(forced) = force_arch.and_then(parse_gfx_arch_override) {
        isa = forced;
    }
    Some(isa)
}

fn read_kfd_node_vram_bytes(node_dir: &Path, local_mem_size: u64) -> u64 {
    if local_mem_size > 0 {
        return local_mem_size;
    }
    let Ok(banks) = fs::read_dir(node_dir.join("mem_banks")) else {
        return 0;
    };
    let mut vram = 0u64;
    for entry in banks.flatten() {
        let Ok(text) = fs::read_to_string(entry.path().join("properties")) else {
            continue;
        };
        let mut heap_type: Option<u32> = None;
        let mut size_in_bytes = 0u64;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
                continue;
            };
            match k {
                "heap_type" => heap_type = v.parse().ok(),
                "size_in_bytes" => size_in_bytes = v.parse().unwrap_or(0),
                _ => {}
            }
        }
        if matches!(heap_type, Some(1 | 2)) {
            vram = vram.saturating_add(size_in_bytes);
        }
    }
    vram
}

fn resolve_nvrtc_hsaco_target_from(
    env_target: Option<&str>,
    force_arch: Option<&str>,
    kfd_nodes_root: &Path,
) -> IsaTarget {
    if let Some(raw) = env_target.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(isa) = IsaTarget::from_str(raw) {
            return isa;
        }
    }
    let mut primary_isa: Option<IsaTarget> = None;
    let mut aux_isa: Option<IsaTarget> = None;
    if let Ok(entries) = fs::read_dir(kfd_nodes_root) {
        let mut nodes: Vec<(u32, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let id = e.file_name().to_str()?.parse::<u32>().ok()?;
                Some((id, e.path()))
            })
            .collect();
        nodes.sort_by_key(|(id, _)| *id);
        for (_, node_dir) in nodes {
            let Ok(props) = fs::read_to_string(node_dir.join("properties")) else {
                continue;
            };
            let mut simd_count = 0u32;
            let mut simd_per_cu = 0u32;
            let mut render_minor = 0u32;
            let mut gfx_ver = 0u32;
            let mut local_mem_size = 0u64;
            for line in props.lines() {
                let mut parts = line.split_whitespace();
                let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
                    continue;
                };
                match k {
                    "simd_count" => simd_count = v.parse().unwrap_or(0),
                    "simd_per_cu" => simd_per_cu = v.parse().unwrap_or(0),
                    "drm_render_minor" => render_minor = v.parse().unwrap_or(0),
                    "gfx_target_version" => gfx_ver = v.parse().unwrap_or(0),
                    "local_mem_size" => local_mem_size = v.parse().unwrap_or(0),
                    _ => {}
                }
            }
            if simd_count == 0 || render_minor == 0 {
                continue;
            }
            let Some(isa) = decode_kfd_gfx_target_version_with_override(gfx_ver, force_arch) else {
                continue;
            };
            let cus = simd_count / simd_per_cu.max(1);
            let vram_bytes = read_kfd_node_vram_bytes(&node_dir, local_mem_size);
            let is_aux_igpu = cus <= 2 && vram_bytes == 0;
            if is_aux_igpu {
                aux_isa.get_or_insert(isa);
            } else {
                primary_isa = Some(isa);
                break;
            }
        }
    }
    primary_isa
        .or(aux_isa)
        .or_else(|| force_arch.and_then(parse_gfx_arch_override))
        .unwrap_or(IsaTarget::Gfx942)
}

pub(crate) fn resolve_nvrtc_hsaco_target() -> IsaTarget {
    let env_target = env::var("AMDA_TARGET").ok();
    let force_arch = env::var("AMDA_FORCE_GFX_ARCH").ok();
    resolve_nvrtc_hsaco_target_from(
        env_target.as_deref(),
        force_arch.as_deref(),
        Path::new("/sys/class/kfd/kfd/topology/nodes"),
    )
}

fn nvrtc_force_ptx_from(force_ptx: Option<&str>, mode: Option<&str>) -> bool {
    force_ptx.is_some_and(|v| v.trim() == "1")
        || mode.is_some_and(|v| v.trim().eq_ignore_ascii_case("ptx"))
}

fn nvrtc_force_ptx() -> bool {
    let force_ptx = env::var("AMDA_NVRTC_FORCE_PTX").ok();
    let mode = env::var("AMDA_NVRTC_MODE").ok();
    nvrtc_force_ptx_from(force_ptx.as_deref(), mode.as_deref())
}

fn try_load_cached_hsaco(
    dir: &Path,
    key: &str,
    hsaco_target: IsaTarget,
) -> Option<CompiledNvrtcOutput> {
    let hsaco_path = dir.join(format!("{key}.{}.hsaco", hsaco_target.as_str()));
    let bin = fs::read(&hsaco_path).ok()?;
    if !is_plausible_elf64_hsaco(&bin) {
        return None;
    }
    let parsed = parse_hsaco(&bin).ok()?;
    if parsed.isa != hsaco_target {
        return None;
    }
    let kernels = parsed.kernels.into_iter().map(|k| k.name).collect();
    Some(CompiledNvrtcOutput {
        ptx: None,
        cubin: bin,
        kernels,
        log: String::new(),
    })
}

fn try_load_cached_ptx(dir: &Path, key: &str) -> Option<CompiledNvrtcOutput> {
    // Check .bin FIRST and .ptx SECOND (matching the reverse atomic publish order) so a lock-free
    // reader never observes .bin without its already-published .ptx companion.
    let bin_path = dir.join(format!("{key}.bin"));
    let ptx_path = dir.join(format!("{key}.ptx"));
    let cubin = fs::read(&bin_path).ok()?;
    if cubin.is_empty() {
        return None;
    }
    let ptx = fs::read_to_string(&ptx_path).ok()?;
    if ptx.is_empty() {
        return None;
    }
    let kernels = parse_ptx(&ptx)
        .map(|m| m.kernels.into_iter().map(|k| k.name).collect())
        .unwrap_or_default();
    Some(CompiledNvrtcOutput {
        ptx: Some(ptx),
        cubin,
        kernels,
        log: String::new(),
    })
}

fn try_load_cached_nvrtc(
    dir: &Path,
    key: &str,
    hsaco_target: IsaTarget,
    force_ptx: bool,
) -> Option<CompiledNvrtcOutput> {
    if force_ptx {
        return try_load_cached_ptx(dir, key);
    }
    try_load_cached_hsaco(dir, key, hsaco_target).or_else(|| try_load_cached_ptx(dir, key))
}

fn compile_and_cache_hsaco(
    cu_path: &Path,
    hsaco_target: IsaTarget,
    cxx_std: &str,
    opt_level: &str,
    extra: &[String],
    cdir: Option<&Path>,
    key: &str,
) -> Result<CompiledNvrtcOutput, String> {
    let hsaco = compile_cu_to_hsaco(cu_path, hsaco_target, cxx_std, opt_level, extra)
        .map_err(|e| e.to_string())?;
    if !is_plausible_elf64_hsaco(&hsaco) {
        return Err("Clang AMDGPU backend emitted a non-ELF or truncated HSACO".to_owned());
    }
    let parsed = parse_hsaco(&hsaco).map_err(|e| format!("invalid emitted HSACO: {e}"))?;
    let kernels = parsed.kernels.into_iter().map(|k| k.name).collect();
    if let Some(dir) = cdir {
        let hsaco_name = format!("{key}.{}.hsaco", hsaco_target.as_str());
        let _ = write_bytes_atomic(dir, &hsaco_name, &hsaco);
    }
    Ok(CompiledNvrtcOutput {
        ptx: None,
        cubin: hsaco,
        kernels,
        log: String::new(),
    })
}

fn compile_and_cache_ptx(
    cu_path: &Path,
    cxx_std: &str,
    opt_level: &str,
    extra: &[String],
    cdir: Option<&Path>,
    key: &str,
) -> Result<CompiledNvrtcOutput, String> {
    let ptx = compile_cu_to_ptx(cu_path, cxx_std, opt_level, extra).map_err(|e| e.to_string())?;
    let kernels = parse_ptx(&ptx)
        .map(|m| m.kernels.into_iter().map(|k| k.name).collect())
        .unwrap_or_default();
    let cubin = build_lz4_ptx_fatbin(&ptx);
    if let Some(dir) = cdir {
        // Publish <key>.ptx FIRST and <key>.bin SECOND so lock-free readers checking
        // .bin then .ptx never observe .bin without .ptx.
        if write_bytes_atomic(dir, &format!("{key}.ptx"), ptx.as_bytes()).is_ok() {
            let _ = write_bytes_atomic(dir, &format!("{key}.bin"), &cubin);
        }
    }
    Ok(CompiledNvrtcOutput {
        ptx: Some(ptx),
        cubin,
        kernels,
        log: String::new(),
    })
}

fn compile_nvrtc_program(
    src: &str,
    name: &str,
    headers: &[(String, String)],
    name_expressions: &[String],
    raw_opts: &[String],
) -> Result<CompiledNvrtcOutput, String> {
    let mut cache_key_input = Vec::new();
    cache_key_input.extend_from_slice(src.as_bytes());
    cache_key_input.push(0);
    for (hn, hc) in headers {
        cache_key_input.extend_from_slice(hn.as_bytes());
        cache_key_input.push(0);
        cache_key_input.extend_from_slice(hc.as_bytes());
        cache_key_input.push(0);
    }
    for o in raw_opts {
        cache_key_input.extend_from_slice(o.as_bytes());
        cache_key_input.push(0);
    }
    let key = hex_sha256(&cache_key_input);
    let hsaco_target = resolve_nvrtc_hsaco_target();
    let force_ptx = nvrtc_force_ptx();
    let cdir = nvrtc_cache_dir();

    // 1. Lock-free fast path.
    if let Some(dir) = &cdir {
        if let Some(cached) = try_load_cached_nvrtc(dir, &key, hsaco_target, force_ptx) {
            return Ok(cached);
        }
    }

    // 2. Acquire per-key single-flight lock and double-check disk cache.
    let lock_guard = cdir
        .as_deref()
        .and_then(|dir| acquire_single_flight_lock(dir, &key));
    if lock_guard.is_some() {
        if let Some(dir) = &cdir {
            if let Some(cached) = try_load_cached_nvrtc(dir, &key, hsaco_target, force_ptx) {
                return Ok(cached);
            }
        }
    }

    // 3. True miss: prepare temporary directory with headers + .cu source.
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = env::temp_dir().join(format!("amda_nvrtc_{}_{seq}", std::process::id()));
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("failed to create NVRTC temp dir: {e}"))?;

    for (hname, hbody) in headers {
        let rel = hname.trim_start_matches('/');
        let dest = tmp_dir.join(rel);
        if let Some(parent) = dest.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&dest, hbody.as_bytes());
    }

    // Note: explicit `template` instantiation is usually already in user source or `__global__`; keep source pristine.
    let _ = name_expressions;

    let cu_fname = if name.ends_with(".cu") {
        PathBuf::from(name)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("kernel.cu")
            .to_owned()
    } else {
        "kernel.cu".to_owned()
    };
    let cu_path = tmp_dir.join(cu_fname);
    fs::write(&cu_path, src.as_bytes()).map_err(|e| format!("failed writing NVRTC source: {e}"))?;

    let (cxx_std, opt_level, mut extra) = sanitize_options(raw_opts);
    extra.insert(0, format!("-I{}", tmp_dir.display()));

    let res = if force_ptx {
        match compile_and_cache_ptx(&cu_path, &cxx_std, &opt_level, &extra, cdir.as_deref(), &key) {
            Ok(out) => Ok(out),
            Err(ptx_err)
                if ptx_err.contains("nvptx64") || ptx_err.contains("No available targets") =>
            {
                compile_and_cache_hsaco(
                    &cu_path,
                    hsaco_target,
                    &cxx_std,
                    &opt_level,
                    &extra,
                    cdir.as_deref(),
                    &key,
                )
            }
            Err(ptx_err) => Err(ptx_err),
        }
    } else {
        match compile_and_cache_hsaco(
            &cu_path,
            hsaco_target,
            &cxx_std,
            &opt_level,
            &extra,
            cdir.as_deref(),
            &key,
        ) {
            Ok(out) => Ok(out),
            Err(hsaco_err) => match compile_and_cache_ptx(
                &cu_path,
                &cxx_std,
                &opt_level,
                &extra,
                cdir.as_deref(),
                &key,
            ) {
                Ok(mut out) => {
                    out.log = format!("amda-nvrtc: HSACO compile fell back to PTX: {hsaco_err}");
                    Ok(out)
                }
                Err(ptx_err) => Err(format!(
                    "HSACO compile failed:\n{hsaco_err}\nPTX fallback failed:\n{ptx_err}"
                )),
            },
        }
    };

    let _ = fs::remove_dir_all(&tmp_dir);
    drop(lock_guard);
    res
}

const NVRTC_SUPPORTED_ARCHS: &[c_int] = &[
    50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 120,
];

#[no_mangle]
pub extern "C" fn nvrtcGetNumSupportedArchs(numArchs: *mut c_int) -> NvrtcResult {
    nvrtc_try(|| {
        if numArchs.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        unsafe {
            *numArchs = NVRTC_SUPPORTED_ARCHS.len() as c_int;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetSupportedArchs(supportedArchs: *mut c_int) -> NvrtcResult {
    nvrtc_try(|| {
        if supportedArchs.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        unsafe {
            core::ptr::copy_nonoverlapping(
                NVRTC_SUPPORTED_ARCHS.as_ptr(),
                supportedArchs,
                NVRTC_SUPPORTED_ARCHS.len(),
            );
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcVersion(major: *mut c_int, minor: *mut c_int) -> NvrtcResult {
    nvrtc_try(|| {
        if major.is_null() || minor.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        unsafe {
            *major = 12;
            *minor = 8;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcCreateProgram(
    prog: *mut NvrtcProgram,
    src: *const c_char,
    name: *const c_char,
    numHeaders: c_int,
    headers: *const *const c_char,
    includeNames: *const *const c_char,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || src.is_null() || numHeaders < 0 {
            return Err(NvrtcResult::NVRTC_ERROR_PROGRAM_CREATION_FAILURE);
        }
        if numHeaders > 0 && (headers.is_null() || includeNames.is_null()) {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let src_str = unsafe { CStr::from_ptr(src) }
            .to_str()
            .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
            .to_owned();
        let name_str = if name.is_null() {
            "default_program.cu".to_owned()
        } else {
            unsafe { CStr::from_ptr(name) }
                .to_str()
                .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
                .to_owned()
        };

        let mut hdrs = Vec::with_capacity(numHeaders as usize);
        for idx in 0..(numHeaders as usize) {
            let h_ptr = unsafe { *headers.add(idx) };
            let i_ptr = unsafe { *includeNames.add(idx) };
            if h_ptr.is_null() || i_ptr.is_null() {
                return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
            }
            let h_body = unsafe { CStr::from_ptr(h_ptr) }
                .to_str()
                .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
                .to_owned();
            let i_name = unsafe { CStr::from_ptr(i_ptr) }
                .to_str()
                .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
                .to_owned();
            hdrs.push((i_name, h_body));
        }

        let handle = NEXT_PROG_HANDLE.fetch_add(1, Ordering::Relaxed) as usize;
        programs().lock().expect("nvrtc lock").insert(
            handle,
            ProgramState {
                src: src_str,
                name: name_str,
                headers: hdrs,
                ..Default::default()
            },
        );
        unsafe {
            *prog = handle as NvrtcProgram;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcDestroyProgram(prog: *mut NvrtcProgram) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM);
        }
        let handle = unsafe { *prog } as usize;
        if handle == 0 {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM);
        }
        programs()
            .lock()
            .expect("nvrtc lock")
            .remove(&handle)
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        unsafe {
            *prog = core::ptr::null_mut();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcAddNameExpression(
    prog: NvrtcProgram,
    name_expression: *const c_char,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || name_expression.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let expr = unsafe { CStr::from_ptr(name_expression) }
            .to_str()
            .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
            .to_owned();
        let mut map = programs().lock().expect("nvrtc lock");
        let st = map
            .get_mut(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        if st.compiled {
            return Err(NvrtcResult::NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION);
        }
        st.name_expressions.push(expr);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcCompileProgram(
    prog: NvrtcProgram,
    numOptions: c_int,
    options: *const *const c_char,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || numOptions < 0 || (numOptions > 0 && options.is_null()) {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let mut opts = Vec::with_capacity(numOptions as usize);
        for idx in 0..(numOptions as usize) {
            let ptr = unsafe { *options.add(idx) };
            if ptr.is_null() {
                return Err(NvrtcResult::NVRTC_ERROR_INVALID_OPTION);
            }
            let s = unsafe { CStr::from_ptr(ptr) }
                .to_str()
                .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_OPTION)?
                .to_owned();
            opts.push(s);
        }

        let (src, name, headers, name_exprs) = {
            let map = programs().lock().expect("nvrtc lock");
            let st = map
                .get(&(prog as usize))
                .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
            (
                st.src.clone(),
                st.name.clone(),
                st.headers.clone(),
                st.name_expressions.clone(),
            )
        };

        let result = compile_nvrtc_program(&src, &name, &headers, &name_exprs, &opts);
        let mut map = programs().lock().expect("nvrtc lock");
        let st = map
            .get_mut(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        st.compiled = true;
        match result {
            Ok(out) => {
                st.lowered_names.clear();
                for expr in &st.name_expressions {
                    if let Some(lowered) = match_lowered_kernel_name(expr, &out.kernels) {
                        if let Ok(cstr) = CString::new(lowered) {
                            st.lowered_names.insert(expr.clone(), cstr);
                        }
                    }
                }
                st.ptx = out.ptx;
                st.cubin = Some(out.cubin);
                st.log = out.log;
                Ok(())
            }
            Err(err_log) => {
                st.ptx = None;
                st.cubin = None;
                st.log = err_log;
                Err(NvrtcResult::NVRTC_ERROR_COMPILATION)
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetPTXSize(prog: NvrtcProgram, ptxSizeRet: *mut usize) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || ptxSizeRet.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        if let Some(ptx) = st.ptx.as_ref() {
            unsafe {
                *ptxSizeRet = ptx.len() + 1;
            }
            return Ok(());
        }
        if let Some(bin) = st.cubin.as_ref() {
            // AMDGPU-only Clang compiles directly to HSACO ELF64; expose those bytes via
            // nvrtcGetPTX{Size,} as well so callers feeding the buffer to cuModuleLoadData work.
            unsafe {
                *ptxSizeRet = bin.len() + 1;
            }
            return Ok(());
        }
        Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT)
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetPTX(prog: NvrtcProgram, ptx: *mut c_char) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || ptx.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        let payload = if let Some(src_ptx) = st.ptx.as_ref() {
            src_ptx.as_bytes()
        } else if let Some(bin) = st.cubin.as_ref() {
            bin.as_slice()
        } else {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        };
        unsafe {
            core::ptr::copy_nonoverlapping(payload.as_ptr(), ptx as *mut u8, payload.len());
            *ptx.add(payload.len()) = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetCUBINSize(prog: NvrtcProgram, cubinSizeRet: *mut usize) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || cubinSizeRet.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        let Some(bin) = st.cubin.as_ref() else {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        };
        unsafe {
            *cubinSizeRet = bin.len();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetCUBIN(prog: NvrtcProgram, cubin: *mut c_char) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || cubin.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        let Some(bin) = st.cubin.as_ref() else {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        };
        unsafe {
            core::ptr::copy_nonoverlapping(bin.as_ptr(), cubin as *mut u8, bin.len());
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetProgramLogSize(
    prog: NvrtcProgram,
    logSizeRet: *mut usize,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || logSizeRet.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        unsafe {
            *logSizeRet = st.log.len() + 1;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetProgramLog(prog: NvrtcProgram, log: *mut c_char) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || log.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        unsafe {
            core::ptr::copy_nonoverlapping(st.log.as_ptr(), log as *mut u8, st.log.len());
            *log.add(st.log.len()) = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetLoweredName(
    prog: NvrtcProgram,
    name_expression: *const c_char,
    lowered_name: *mut *const c_char,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || name_expression.is_null() || lowered_name.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let expr = unsafe { CStr::from_ptr(name_expression) }
            .to_str()
            .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?;
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        if !st.compiled {
            return Err(NvrtcResult::NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION);
        }
        let cstr = st
            .lowered_names
            .get(expr)
            .ok_or(NvrtcResult::NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID)?;
        unsafe {
            *lowered_name = cstr.as_ptr();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetErrorString(result: NvrtcResult) -> *const c_char {
    let msg: &'static [u8] = match result {
        NvrtcResult::NVRTC_SUCCESS => b"NVRTC_SUCCESS\0",
        NvrtcResult::NVRTC_ERROR_OUT_OF_MEMORY => b"NVRTC_ERROR_OUT_OF_MEMORY\0",
        NvrtcResult::NVRTC_ERROR_PROGRAM_CREATION_FAILURE => {
            b"NVRTC_ERROR_PROGRAM_CREATION_FAILURE\0"
        }
        NvrtcResult::NVRTC_ERROR_INVALID_INPUT => b"NVRTC_ERROR_INVALID_INPUT\0",
        NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM => b"NVRTC_ERROR_INVALID_PROGRAM\0",
        NvrtcResult::NVRTC_ERROR_INVALID_OPTION => b"NVRTC_ERROR_INVALID_OPTION\0",
        NvrtcResult::NVRTC_ERROR_COMPILATION => b"NVRTC_ERROR_COMPILATION\0",
        NvrtcResult::NVRTC_ERROR_BUILTIN_OPERATION_FAILURE => {
            b"NVRTC_ERROR_BUILTIN_OPERATION_FAILURE\0"
        }
        NvrtcResult::NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION => {
            b"NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION\0"
        }
        NvrtcResult::NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION => {
            b"NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION\0"
        }
        NvrtcResult::NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID => {
            b"NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID\0"
        }
        NvrtcResult::NVRTC_ERROR_INTERNAL_ERROR => b"NVRTC_ERROR_INTERNAL_ERROR\0",
    };
    msg.as_ptr() as *const c_char
}

#[cfg(all(target_os = "linux", not(test)))]
include!(concat!(env!("OUT_DIR"), "/symver.rs"));

#[cfg(test)]
mod tests {
    use super::*;
    use amda_compiler::llvm_toolchain::LlvmToolchain;

    #[test]
    fn nvrtc_version_error_and_program_lifecycle() {
        let mut maj = 0;
        let mut min = 0;
        assert_eq!(nvrtcVersion(&mut maj, &mut min), NvrtcResult::NVRTC_SUCCESS);
        assert_eq!((maj, min), (12, 8));

        assert_eq!(
            nvrtcGetNumSupportedArchs(core::ptr::null_mut()),
            NvrtcResult::NVRTC_ERROR_INVALID_INPUT
        );
        assert_eq!(
            nvrtcGetSupportedArchs(core::ptr::null_mut()),
            NvrtcResult::NVRTC_ERROR_INVALID_INPUT
        );
        let mut num_archs = 0;
        assert_eq!(
            nvrtcGetNumSupportedArchs(&mut num_archs),
            NvrtcResult::NVRTC_SUCCESS
        );
        assert_eq!(num_archs, 16);
        let mut archs = vec![0; num_archs as usize];
        assert_eq!(
            nvrtcGetSupportedArchs(archs.as_mut_ptr()),
            NvrtcResult::NVRTC_SUCCESS
        );
        assert!(archs.windows(2).all(|w| w[0] < w[1]));
        for req in [80, 89, 90, 120] {
            assert!(archs.contains(&req), "missing arch {req} in {archs:?}");
        }

        let err_str = unsafe { CStr::from_ptr(nvrtcGetErrorString(NvrtcResult::NVRTC_SUCCESS)) };
        assert_eq!(err_str.to_str().unwrap(), "NVRTC_SUCCESS");

        let src = CString::new(
            "#include \"helper.cuh\"\nextern \"C\" __global__ void saxpy(float a, float* x) { x[0] = add1(a); }\n",
        )
        .unwrap();
        let name = CString::new("saxpy.cu").unwrap();
        let hdr_body = CString::new("__device__ float add1(float v) { return v + 1.0f; }\n").unwrap();
        let hdr_name = CString::new("helper.cuh").unwrap();
        let headers = [hdr_body.as_ptr()];
        let inc_names = [hdr_name.as_ptr()];
        let expr = CString::new("saxpy").unwrap();

        let mut prog: NvrtcProgram = core::ptr::null_mut();
        assert_eq!(
            nvrtcCreateProgram(&mut prog, src.as_ptr(), name.as_ptr(), 1, headers.as_ptr(), inc_names.as_ptr()),
            NvrtcResult::NVRTC_SUCCESS
        );
        assert_eq!(
            nvrtcAddNameExpression(prog, expr.as_ptr()),
            NvrtcResult::NVRTC_SUCCESS
        );

        let mut lowered_before: *const c_char = core::ptr::null();
        assert_eq!(
            nvrtcGetLoweredName(prog, expr.as_ptr(), &mut lowered_before),
            NvrtcResult::NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION
        );

        if LlvmToolchain::discover().has_codegen_tools() {
            let opt = CString::new("--std=c++17").unwrap();
            let opts = [opt.as_ptr()];
            let rc = nvrtcCompileProgram(prog, 1, opts.as_ptr());
            let mut log_sz = 0usize;
            assert_eq!(nvrtcGetProgramLogSize(prog, &mut log_sz), NvrtcResult::NVRTC_SUCCESS);
            let mut log_buf = vec![0u8; log_sz.max(1)];
            assert_eq!(
                nvrtcGetProgramLog(prog, log_buf.as_mut_ptr() as *mut c_char),
                NvrtcResult::NVRTC_SUCCESS
            );
            assert_eq!(
                rc,
                NvrtcResult::NVRTC_SUCCESS,
                "nvrtcCompileProgram log: {}",
                String::from_utf8_lossy(&log_buf)
            );
            let mut cubin_sz = 0usize;
            assert_eq!(nvrtcGetCUBINSize(prog, &mut cubin_sz), NvrtcResult::NVRTC_SUCCESS);
            assert!(cubin_sz > 0);
            let mut ptx_sz = 0usize;
            assert_eq!(nvrtcGetPTXSize(prog, &mut ptx_sz), NvrtcResult::NVRTC_SUCCESS);
            assert!(ptx_sz > 1);
            let mut ptx_buf = vec![0u8; ptx_sz];
            assert_eq!(
                nvrtcGetPTX(prog, ptx_buf.as_mut_ptr() as *mut c_char),
                NvrtcResult::NVRTC_SUCCESS
            );
            assert_eq!(*ptx_buf.last().unwrap(), 0);
            let mut lowered: *const c_char = core::ptr::null();
            assert_eq!(
                nvrtcGetLoweredName(prog, expr.as_ptr(), &mut lowered),
                NvrtcResult::NVRTC_SUCCESS
            );
            let lowered_str = unsafe { CStr::from_ptr(lowered) }.to_str().unwrap();
            assert!(lowered_str.contains("saxpy"));
        } else {
            let rc = nvrtcCompileProgram(prog, 0, core::ptr::null());
            assert_eq!(rc, NvrtcResult::NVRTC_ERROR_COMPILATION);
            let mut log_sz = 0usize;
            assert_eq!(nvrtcGetProgramLogSize(prog, &mut log_sz), NvrtcResult::NVRTC_SUCCESS);
            assert!(log_sz > 1);
        }

        assert_eq!(
            nvrtcAddNameExpression(prog, expr.as_ptr()),
            NvrtcResult::NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION
        );
        assert_eq!(nvrtcDestroyProgram(&mut prog), NvrtcResult::NVRTC_SUCCESS);
        assert!(prog.is_null());
    }

    #[test]
    fn nvrtc_hsaco_fallback_resolves_env_and_kfd_gfx950() {
        let tmp = env::temp_dir().join(format!("amda_nvrtc_kfd_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("0")).unwrap();
        fs::write(
            tmp.join("0/properties"),
            "cpu_cores_count 128\nsimd_count 0\ndrm_render_minor 0\ngfx_target_version 0\n",
        )
        .unwrap();
        fs::create_dir_all(tmp.join("1")).unwrap();
        fs::write(
            tmp.join("1/properties"),
            "simd_count 1024\ndrm_render_minor 128\nnum_xcc 8\ngfx_target_version 90500\n",
        )
        .unwrap();

        assert_eq!(
            resolve_nvrtc_hsaco_target_from(None, None, &tmp),
            IsaTarget::Gfx950
        );
        assert_eq!(
            resolve_nvrtc_hsaco_target_from(Some("gfx1201"), None, &tmp),
            IsaTarget::Gfx1201
        );
        let missing = tmp.join("missing");
        assert_eq!(
            resolve_nvrtc_hsaco_target_from(None, None, &missing),
            IsaTarget::Gfx942
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn nvrtc_allowlist_free_kfd_override_igpu_skip_and_mode_parsing() {
        assert_eq!(
            decode_kfd_gfx_target_version_with_override(90_502, None),
            Some(IsaTarget::Gfx950)
        );
        assert_eq!(
            decode_kfd_gfx_target_version_with_override(110_502, None),
            Some(IsaTarget::Gfx1151)
        );
        assert_eq!(
            decode_kfd_gfx_target_version_with_override(120_002, None),
            Some(IsaTarget::Gfx1201)
        );
        assert_eq!(
            decode_kfd_gfx_target_version_with_override(130_000, None),
            Some(IsaTarget::Gfx1201)
        );
        assert_eq!(
            decode_kfd_gfx_target_version_with_override(80_300, None),
            None
        );
        assert_eq!(
            decode_kfd_gfx_target_version_with_override(90_402, Some("gfx1151:xnack-")),
            Some(IsaTarget::Gfx1151)
        );

        let tmp = env::temp_dir().join(format!("amda_nvrtc_igpu_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        // Node 1: 2-CU zero-VRAM auxiliary display iGPU (gfx1030).
        fs::create_dir_all(tmp.join("1/mem_banks/0")).unwrap();
        fs::write(
            tmp.join("1/properties"),
            "simd_count 4\nsimd_per_cu 2\ndrm_render_minor 128\ngfx_target_version 100306\n",
        )
        .unwrap();
        fs::write(
            tmp.join("1/mem_banks/0/properties"),
            "heap_type 0\nsize_in_bytes 68719476736\n",
        )
        .unwrap();
        // Node 2: discrete compute GPU (gfx1201) with FB_PUBLIC VRAM bank.
        fs::create_dir_all(tmp.join("2/mem_banks/0")).unwrap();
        fs::write(
            tmp.join("2/properties"),
            "simd_count 128\nsimd_per_cu 2\ndrm_render_minor 129\ngfx_target_version 120002\n",
        )
        .unwrap();
        fs::write(
            tmp.join("2/mem_banks/0/properties"),
            "heap_type 1\nsize_in_bytes 17179869184\n",
        )
        .unwrap();

        assert_eq!(
            resolve_nvrtc_hsaco_target_from(None, None, &tmp),
            IsaTarget::Gfx1201
        );
        assert_eq!(
            resolve_nvrtc_hsaco_target_from(None, Some("gfx950"), &tmp),
            IsaTarget::Gfx950
        );
        // Single auxiliary iGPU node remains usable when no primary GPU exists.
        fs::remove_dir_all(tmp.join("2")).unwrap();
        assert_eq!(
            resolve_nvrtc_hsaco_target_from(None, None, &tmp),
            IsaTarget::Gfx1030
        );
        let _ = fs::remove_dir_all(&tmp);

        assert!(!nvrtc_force_ptx_from(None, None));
        assert!(!nvrtc_force_ptx_from(Some("0"), Some("hsaco")));
        assert!(nvrtc_force_ptx_from(Some("1"), None));
        assert!(nvrtc_force_ptx_from(None, Some("PTX")));
    }
}
