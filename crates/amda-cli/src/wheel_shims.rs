//! Clean-room Python `.pth` op-shim generator, `<venv>/amda_cuda_home/` provisioner, and SASS-only
//! PyPI wheel scanner for `amda python-setup` (`docs/M11_PLAN.md` §5, `docs/ZERO_DAY_PLAN.md` §2,
//! Issues #163 & #212).
//!
//! 1. Materializes a self-contained `<venv>/amda_cuda_home/` toolkit directory (`bin/nvcc`,
//!    `bin/ptxas`, clean-room Apache-2.0 `include/{cuda*.h,mma.h,cooperative_groups.h,...}`, and
//!    `lib64/` + `lib/` symlinks to AMDA's drop-in libraries) so `FlashInfer`, `SGLang`, and
//!    `torch.utils.cpp_extension` `.cu` C++17/20 JIT extensions compile out-of-the-box on Day 0.
//! 2. Scans `site-packages` for PyPI inference wheels whose maintainers strip `+PTX` to fit PyPI's
//!    upload cap (`flash-attn` 2 & 3, `vllm._C` / `_moe_C`, `sgl_kernel`, `xformers`, `bitsandbytes`),
//!    and installs an opt-outable (`AMDA_DISABLE_PYTHON_OP_SHIMS=1`) `amda_wheel_shims.py` +
//!    `amda_wheel_shims.pth` hook routing their public ops straight to `libamda_cublas` on `CUstream`.

use amda_compiler::{
    materialize_clean_room_cuda_headers, scan_fatbin_stream, FatbinScanSummary,
    AMDA_NVCC_VERSION_BANNER,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const WHEEL_SHIM_MODULE_FILENAME: &str = "amda_wheel_shims.py";
pub const WHEEL_SHIM_PTH_FILENAME: &str = "amda_wheel_shims.pth";
pub const AMDA_CUDA_HOME_DIRNAME: &str = "amda_cuda_home";
const WHEEL_SHIM_PTH_CONTENTS: &str = "import amda_wheel_shims as _amda_ws; _amda_ws.install()\n";

static SHIM_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Stripped-PTX PyPI wheel family for a native `.so` inside `site-packages`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WheelShimFamily {
    FlashAttn,
    VllmC,
    SglKernel,
    Xformers,
    BitsAndBytes,
}

impl WheelShimFamily {
    pub const fn label(self) -> &'static str {
        match self {
            Self::FlashAttn => "flash-attn",
            Self::VllmC => "vllm._C",
            Self::SglKernel => "sgl_kernel",
            Self::Xformers => "xformers",
            Self::BitsAndBytes => "bitsandbytes",
        }
    }

    pub const fn routed_ops_summary(self) -> &'static str {
        match self {
            Self::FlashAttn => {
                "fwd, bwd, varlen_fwd, varlen_bwd, fwd_kvcache, flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache"
            }
            Self::VllmC => {
                "rms_norm, fused_add_rms_norm, rotary_embedding, silu_and_mul, gelu_and_mul, gelu_tanh_and_mul, reshape_and_cache_flash, topk_softmax, moe_align_block_size, per_token_quant_fp8, per_token_group_quant_fp8, cutlass_scaled_mm"
            }
            Self::SglKernel => {
                "rmsnorm, fused_add_rmsnorm, silu_and_mul, gelu_and_mul, gelu_tanh_and_mul, apply_rope_pos_ids_cos_sin_cache, topk_softmax, sgl_per_token_group_quant_fp8, fp8_scaled_mm, bmm_fp8"
            }
            Self::Xformers => "memory_efficient_attention_forward",
            Self::BitsAndBytes => {
                "igemmlt, quantize_blockwise, dequantize_blockwise (nf4/fp4/int8), quantize_4bit, AdamW8bit, PagedAdamW8bit, get_col_row_stats"
            }
        }
    }
}

/// Fatbin scan result for a single third-party wheel shared object inside `site-packages`.
#[derive(Debug, Clone)]
pub struct DetectedWheelExtension {
    pub family: WheelShimFamily,
    pub path: PathBuf,
    pub scan: FatbinScanSummary,
}

impl DetectedWheelExtension {
    /// Returns `true` when the extension embeds at least one SASS-only (`cubin`) fatbin lacking PTX.
    pub fn has_stripped_ptx(&self) -> bool {
        self.scan.fatbins > 0
            && (self.scan.ptx_entries == 0 || self.scan.cubin_entries > self.scan.ptx_entries)
    }
}

/// Summary returned after scanning `site-packages` and installing (or dry-running) the `.pth` hook.
#[derive(Debug, Clone, Default)]
pub struct WheelShimInstallSummary {
    pub detected: Vec<DetectedWheelExtension>,
    pub stripped_wheels: usize,
    pub hook_installed: bool,
    pub disabled_by_flag_or_env: bool,
}

/// Summary returned after provisioning `<venv>/amda_cuda_home/`.
#[derive(Debug, Clone)]
pub struct CudaHomeInstallSummary {
    pub cuda_home_dir: PathBuf,
    pub headers_installed: usize,
    pub libs_linked: usize,
    pub installed: bool,
}

fn collect_matching_files(
    dir: &Path,
    family: WheelShimFamily,
    pred: fn(&str) -> bool,
    out: &mut Vec<(WheelShimFamily, PathBuf)>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut matched: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(pred)
        })
        .collect();
    matched.sort();
    for p in matched {
        if !out.iter().any(|(_, existing)| existing == &p) {
            out.push((family, p));
        }
    }
}

fn is_flash_attn_top_so(name: &str) -> bool {
    (name.starts_with("flash_attn_2_cuda")
        || name.starts_with("flash_attn_3_cuda")
        || name.starts_with("_flash_attn"))
        && name.contains(".so")
}

fn is_flash_attn_pkg_so(name: &str) -> bool {
    (name.starts_with("flash_attn")
        || name.starts_with("_flash_attn")
        || name.starts_with("_C")
        || name.contains("cuda"))
        && name.contains(".so")
}

fn is_vllm_c_so(name: &str) -> bool {
    (name.starts_with("_C")
        || name.starts_with("_moe_C")
        || name.starts_with("_deepselect_C")
        || name.starts_with("_flashkda_C")
        || name.starts_with("_flashmla_C")
        || name.starts_with("_flashmla_extension_C")
        || name.starts_with("_vllm_fa"))
        && name.contains(".so")
}

fn is_sgl_kernel_so(name: &str) -> bool {
    name.contains(".so")
}

fn is_xformers_so(name: &str) -> bool {
    name.starts_with("_C") && name.contains(".so")
}

fn is_bitsandbytes_cuda_so(name: &str) -> bool {
    name.starts_with("libbitsandbytes_cuda") && name.contains(".so")
}

/// Scans `site_packages_dir` for `flash-attn` (2 & 3), `vllm` (`_C` & `_moe_C`), `sgl_kernel`,
/// `xformers`, and `bitsandbytes` extension `.so` files and inspects their `0xBA55ED50` fatbins.
pub fn detect_wheel_extensions(
    site_packages_dir: &Path,
) -> Result<Vec<DetectedWheelExtension>, String> {
    let mut candidates = Vec::new();
    collect_matching_files(
        site_packages_dir,
        WheelShimFamily::FlashAttn,
        is_flash_attn_top_so,
        &mut candidates,
    );
    for sub in ["flash_attn", "flash_attn_3", "flash_attn_interface"] {
        collect_matching_files(
            &site_packages_dir.join(sub),
            WheelShimFamily::FlashAttn,
            is_flash_attn_pkg_so,
            &mut candidates,
        );
    }
    collect_matching_files(
        &site_packages_dir.join("vllm"),
        WheelShimFamily::VllmC,
        is_vllm_c_so,
        &mut candidates,
    );
    for vllm_sub in ["vllm_flash_attn", "third_party/deep_gemm"] {
        collect_matching_files(
            &site_packages_dir.join("vllm").join(vllm_sub),
            WheelShimFamily::VllmC,
            is_vllm_c_so,
            &mut candidates,
        );
    }

    let sgl_dir = site_packages_dir.join("sgl_kernel");
    collect_matching_files(
        &sgl_dir,
        WheelShimFamily::SglKernel,
        is_sgl_kernel_so,
        &mut candidates,
    );
    if let Ok(entries) = fs::read_dir(&sgl_dir) {
        let mut subdirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();
        for sd in subdirs {
            collect_matching_files(
                &sd,
                WheelShimFamily::SglKernel,
                is_sgl_kernel_so,
                &mut candidates,
            );
        }
    }

    collect_matching_files(
        &site_packages_dir.join("xformers"),
        WheelShimFamily::Xformers,
        is_xformers_so,
        &mut candidates,
    );
    collect_matching_files(
        &site_packages_dir.join("bitsandbytes"),
        WheelShimFamily::BitsAndBytes,
        is_bitsandbytes_cuda_so,
        &mut candidates,
    );

    let mut out = Vec::with_capacity(candidates.len());
    for (family, path) in candidates {
        let file = fs::File::open(&path)
            .map_err(|e| format!("open wheel extension {}: {e}", path.display()))?;
        let scan = scan_fatbin_stream(file)
            .map_err(|e| format!("scan fatbins in {}: {e}", path.display()))?;
        out.push(DetectedWheelExtension { family, path, scan });
    }
    Ok(out)
}

/// Infers the owning `<venv>` prefix from a `site-packages` path such as
/// `<venv>/lib/python3.12/site-packages` or `<venv>/site-packages`.
pub fn infer_venv_root_from_site_packages(site_packages_dir: &Path) -> Option<PathBuf> {
    let sp_name = site_packages_dir.file_name()?.to_str()?;
    if sp_name != "site-packages" && sp_name != "dist-packages" {
        return None;
    }
    let parent1 = site_packages_dir.parent()?;
    let p1_name = parent1.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if p1_name.starts_with("python") {
        let parent2 = parent1.parent()?;
        let p2_name = parent2.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if p2_name == "lib" || p2_name == "lib64" {
            return parent2.parent().map(Path::to_path_buf);
        }
    }
    Some(parent1.to_path_buf())
}

fn write_executable_script(path: &Path, body: &str) -> Result<(), String> {
    write_text_atomic(path, body)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(path, perms)
            .map_err(|e| format!("chmod +x {}: {e}", path.display()))?;
    }
    Ok(())
}

fn replace_symlink(target: &Path, link_path: &Path) -> Result<(), String> {
    if link_path.exists() || fs::symlink_metadata(link_path).is_ok() {
        if link_path.is_dir()
            && !fs::symlink_metadata(link_path)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false)
        {
            fs::remove_dir_all(link_path)
                .map_err(|e| format!("remove dir {}: {e}", link_path.display()))?;
        } else {
            let _ = fs::remove_file(link_path);
        }
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link_path).map_err(|e| {
            format!(
                "symlink {} -> {}: {e}",
                link_path.display(),
                target.display()
            )
        })
    }
    #[cfg(not(unix))]
    {
        let _ = (target, link_path);
        Ok(())
    }
}

fn resolve_first_existing(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    for n in names {
        let cand = dir.join(n);
        if cand.exists() || fs::symlink_metadata(&cand).is_ok() {
            return Some(cand);
        }
    }
    None
}

/// Materializes `<venv>/amda_cuda_home/` containing `bin/nvcc`, `bin/ptxas`, `bin/cuobjdump`,
/// clean-room standard CUDA/cuBLAS/NVTX/cooperative_groups headers in `include/`, and drop-in
/// `.so`/`.dylib` symlinks in `lib64/` + `lib/`.
pub fn install_amda_cuda_home(
    venv_root: &Path,
    amda_lib_dir: &Path,
    amda_bin: Option<&Path>,
    dry_run: bool,
    no_cuda_home: bool,
) -> Result<CudaHomeInstallSummary, String> {
    let cuda_home = venv_root.join(AMDA_CUDA_HOME_DIRNAME);
    let env_disabled = std::env::var("AMDA_DISABLE_CUDA_HOME")
        .ok()
        .is_some_and(|v| v.trim() == "1");
    if no_cuda_home || env_disabled {
        if no_cuda_home && !dry_run && cuda_home.exists() {
            let _ = fs::remove_dir_all(&cuda_home);
        }
        return Ok(CudaHomeInstallSummary {
            cuda_home_dir: cuda_home,
            headers_installed: 0,
            libs_linked: 0,
            installed: false,
        });
    }

    if dry_run {
        return Ok(CudaHomeInstallSummary {
            cuda_home_dir: cuda_home,
            headers_installed: amda_compiler::CLEAN_ROOM_CUDA_HEADERS.len(),
            libs_linked: 0,
            installed: true,
        });
    }

    let bin_dir = cuda_home.join("bin");
    let include_dir = cuda_home.join("include");
    let lib64_dir = cuda_home.join("lib64");
    let stubs_dir = lib64_dir.join("stubs");
    fs::create_dir_all(&bin_dir)
        .map_err(|e| format!("create {}: {e}", bin_dir.display()))?;
    fs::create_dir_all(&stubs_dir)
        .map_err(|e| format!("create {}: {e}", stubs_dir.display()))?;

    materialize_clean_room_cuda_headers(&include_dir)
        .map_err(|e| format!("materialize clean-room CUDA headers: {e}"))?;

    let resolved_amda_lib = fs::canonicalize(amda_lib_dir).unwrap_or_else(|_| amda_lib_dir.to_path_buf());
    let resolved_amda_bin = amda_bin
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()))
        .or_else(|| std::env::current_exe().ok());
    let sibling_amda_nvcc = resolved_amda_bin
        .as_deref()
        .and_then(|p| p.parent())
        .map(|d| d.join("amda-nvcc"))
        .filter(|p| p.is_file());

    let amda_bin_str = resolved_amda_bin
        .as_deref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let amda_nvcc_str = sibling_amda_nvcc
        .as_deref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    let nvcc_script = format!(
        "#!/usr/bin/env bash\n\
         # Auto-generated by `amda python-setup` (Apache-2.0 clean-room nvcc driver).\n\
         set -euo pipefail\n\
         for arg in \"$@\"; do\n\
             if [[ \"${{arg}}\" == \"--version\" || \"${{arg}}\" == \"-V\" ]]; then\n\
                 cat <<'AMDA_VER'\n\
{AMDA_NVCC_VERSION_BANNER}\n\
AMDA_VER\n\
                 exit 0\n\
             fi\n\
         done\n\
         export AMDA_LIB_DIR=\"${{AMDA_LIB_DIR:-{lib_dir}}}\"\n\
         if [[ -n \"{nvcc_bin}\" && -x \"{nvcc_bin}\" ]]; then\n\
             exec \"{nvcc_bin}\" \"$@\"\n\
         elif [[ -n \"{amda_bin}\" && -x \"{amda_bin}\" ]]; then\n\
             exec \"{amda_bin}\" cc \"$@\"\n\
         elif command -v amda-nvcc >/dev/null 2>&1; then\n\
             exec amda-nvcc \"$@\"\n\
         else\n\
             exec amda cc \"$@\"\n\
         fi\n",
        lib_dir = resolved_amda_lib.display(),
        nvcc_bin = amda_nvcc_str,
        amda_bin = amda_bin_str,
    );
    write_executable_script(&bin_dir.join("nvcc"), &nvcc_script)?;

    let ptxas_script = format!(
        "#!/usr/bin/env bash\n\
         # Auto-generated by `amda python-setup` (Apache-2.0 clean-room ptxas driver).\n\
         set -euo pipefail\n\
         if [[ -n \"{amda_bin}\" && -x \"{amda_bin}\" ]]; then\n\
             exec \"{amda_bin}\" ptxas \"$@\"\n\
         else\n\
             exec amda ptxas \"$@\"\n\
         fi\n",
        amda_bin = amda_bin_str,
    );
    write_executable_script(&bin_dir.join("ptxas"), &ptxas_script)?;

    let cuobjdump_script = "#!/usr/bin/env bash\n\
        # Clean-room cuobjdump stub for PyTorch / FlashInfer CUDA_HOME probes.\n\
        if [[ \"${1:-}\" == \"--version\" || \"${1:-}\" == \"-V\" ]]; then\n\
            echo \"cuobjdump: AMDA clean-room toolkit stub, release 12.8, V12.8.93\"\n\
        fi\n\
        exit 0\n";
    write_executable_script(&bin_dir.join("cuobjdump"), cuobjdump_script)?;

    let mut libs_linked = 0usize;
    if let Ok(entries) = fs::read_dir(&resolved_amda_lib) {
        let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
        paths.sort();
        for src in paths {
            let Some(fname) = src.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if (fname.contains(".so") || fname.ends_with(".dylib")) && !src.is_dir() {
                replace_symlink(&src, &lib64_dir.join(fname))?;
                libs_linked += 1;
            }
        }
    }

    // Ensure canonical unversioned linker SONAMEs (`-lcudart`, `-lcuda`, `-lcublas`, `-lcublasLt`, etc.)
    // resolve inside `lib64/` even when `amda_lib_dir` only contains versioned `.so.12`/`.so.13` or `libamda_*`.
    let canonical_links: &[(&str, &[&str])] = &[
        (
            "libcuda.so",
            &["libcuda.so.1", "libamda_cuda.so", "libamda_cuda.dylib"],
        ),
        (
            "libcudart.so",
            &[
                "libcudart.so.12",
                "libcudart.so.13",
                "libamda_cuda.so",
                "libamda_cuda.dylib",
            ],
        ),
        (
            "libcublas.so",
            &[
                "libcublas.so.12",
                "libcublas.so.13",
                "libamda_cublas.so",
                "libamda_cublas.dylib",
            ],
        ),
        (
            "libcublasLt.so",
            &[
                "libcublasLt.so.12",
                "libcublasLt.so.13",
                "libamda_cublas.so",
                "libamda_cublas.dylib",
            ],
        ),
        (
            "libnvblas.so",
            &[
                "libnvblas.so.12",
                "libnvblas.so.13",
                "libcublas.so.12",
                "libamda_cublas.so",
                "libamda_cublas.dylib",
            ],
        ),
        (
            "libnvrtc.so",
            &[
                "libnvrtc.so.12",
                "libnvrtc.so.13",
                "libamda_nvrtc.so",
                "libamda_nvrtc.dylib",
            ],
        ),
        (
            "libnccl.so",
            &["libnccl.so.2", "libamda_nccl.so", "libamda_nccl.dylib"],
        ),
        (
            "libcurand.so",
            &["libcurand.so.10", "libamda_compat.so", "libamda_compat.dylib"],
        ),
        (
            "libcudnn.so",
            &["libcudnn.so.9", "libamda_compat.so", "libamda_compat.dylib"],
        ),
        (
            "libcufft.so",
            &[
                "libcufft.so.11",
                "libcufft.so.12",
                "libamda_compat.so",
                "libamda_compat.dylib",
            ],
        ),
        (
            "libcusparse.so",
            &["libcusparse.so.12", "libamda_compat.so", "libamda_compat.dylib"],
        ),
        (
            "libcusolver.so",
            &[
                "libcusolver.so.11",
                "libcusolver.so.12",
                "libamda_compat.so",
                "libamda_compat.dylib",
            ],
        ),
        (
            "libnvToolsExt.so",
            &["libnvToolsExt.so.1", "libamda_compat.so", "libamda_compat.dylib"],
        ),
    ];
    for &(link_name, fallbacks) in canonical_links {
        let dst = lib64_dir.join(link_name);
        if fs::symlink_metadata(&dst).is_err() {
            if let Some(target) = resolve_first_existing(&resolved_amda_lib, fallbacks) {
                replace_symlink(&target, &dst)?;
                libs_linked += 1;
            }
        }
    }
    if fs::symlink_metadata(lib64_dir.join("libcuda.so")).is_ok() {
        replace_symlink(Path::new("../libcuda.so"), &stubs_dir.join("libcuda.so"))?;
    }
    replace_symlink(Path::new("lib64"), &cuda_home.join("lib"))?;

    write_text_atomic(
        &cuda_home.join("version.json"),
        "{\n  \"cuda\": {\n    \"name\": \"CUDA SDK\",\n    \"version\": \"12.8.93\"\n  }\n}\n",
    )?;

    Ok(CudaHomeInstallSummary {
        cuda_home_dir: cuda_home,
        headers_installed: amda_compiler::CLEAN_ROOM_CUDA_HEADERS.len(),
        libs_linked,
        installed: true,
    })
}

fn escape_python_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

/// Renders the self-contained Apache-2.0 `amda_wheel_shims.py` runtime hook configured with
/// `amda_lib_dir` and optional `amda_cuda_home` (`<venv>/amda_cuda_home`).
pub fn render_wheel_shims_py_with_cuda_home(
    amda_lib_dir: &Path,
    amda_cuda_home: Option<&Path>,
) -> String {
    let escaped_lib = escape_python_str(&amda_lib_dir.to_string_lossy());
    let escaped_cuda_home = amda_cuda_home
        .map(|p| escape_python_str(&p.to_string_lossy()))
        .unwrap_or_default();
    format!(
        "# Auto-generated by `amda python-setup` (Apache-2.0 clean-room PyPI wheel op shims).\n\
         # Set AMDA_DISABLE_PYTHON_OP_SHIMS=1 to bypass op hooks, or AMDA_DISABLE_CUDA_HOME=1 to skip CUDA_HOME.\n\
         DEFAULT_AMDA_LIB_DIR = \"{escaped_lib}\"\n\
         DEFAULT_AMDA_CUDA_HOME = \"{escaped_cuda_home}\"\n\
         {WHEEL_SHIMS_PY_BODY}"
    )
}

/// Renders `amda_wheel_shims.py` with `amda_lib_dir` and auto-relative `amda_cuda_home` discovery.
#[allow(dead_code)]
pub fn render_wheel_shims_py(amda_lib_dir: &Path) -> String {
    render_wheel_shims_py_with_cuda_home(amda_lib_dir, None)
}

fn write_text_atomic(dest: &Path, contents: &str) -> Result<(), String> {
    let parent = dest
        .parent()
        .ok_or_else(|| format!("missing parent directory for {}", dest.display()))?;
    let seq = SHIM_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("amda_shim");
    let tmp = parent.join(format!(".tmp.{fname}.{}.{seq}", std::process::id()));
    fs::write(&tmp, contents.as_bytes())
        .map_err(|e| format!("write temporary file {}: {e}", tmp.display()))?;
    if let Err(e) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "atomic rename {} -> {}: {e}",
            tmp.display(),
            dest.display()
        ));
    }
    Ok(())
}

/// Scans `site_packages_dir` for SASS-only wheel extensions and installs `amda_wheel_shims.py` +
/// `amda_wheel_shims.pth` configured with `amda_cuda_home`.
pub fn install_python_wheel_op_shims_with_cuda_home(
    site_packages_dir: &Path,
    amda_lib_dir: &Path,
    amda_cuda_home: Option<&Path>,
    dry_run: bool,
    no_op_shims: bool,
) -> Result<WheelShimInstallSummary, String> {
    let detected = detect_wheel_extensions(site_packages_dir)?;
    let stripped_wheels = detected
        .iter()
        .filter(|ext| ext.has_stripped_ptx())
        .count();

    let env_disabled = std::env::var("AMDA_DISABLE_PYTHON_OP_SHIMS")
        .ok()
        .is_some_and(|v| v.trim() == "1");
    if no_op_shims || env_disabled {
        if no_op_shims && !dry_run {
            let _ = fs::remove_file(site_packages_dir.join(WHEEL_SHIM_PTH_FILENAME));
            let _ = fs::remove_file(site_packages_dir.join(WHEEL_SHIM_MODULE_FILENAME));
        }
        return Ok(WheelShimInstallSummary {
            detected,
            stripped_wheels,
            hook_installed: false,
            disabled_by_flag_or_env: true,
        });
    }

    if !dry_run {
        let inferred_home = infer_venv_root_from_site_packages(site_packages_dir)
            .map(|root| root.join(AMDA_CUDA_HOME_DIRNAME));
        let effective_home = amda_cuda_home.or(inferred_home.as_deref());
        let py_src = render_wheel_shims_py_with_cuda_home(amda_lib_dir, effective_home);
        write_text_atomic(&site_packages_dir.join(WHEEL_SHIM_MODULE_FILENAME), &py_src)?;
        write_text_atomic(
            &site_packages_dir.join(WHEEL_SHIM_PTH_FILENAME),
            WHEEL_SHIM_PTH_CONTENTS,
        )?;
    }

    Ok(WheelShimInstallSummary {
        detected,
        stripped_wheels,
        hook_installed: true,
        disabled_by_flag_or_env: false,
    })
}

/// Scans `site_packages_dir` for SASS-only wheel extensions and installs `amda_wheel_shims.py` +
/// `amda_wheel_shims.pth` unless `no_op_shims`, `AMDA_DISABLE_PYTHON_OP_SHIMS=1`, or `dry_run` is active.
#[allow(dead_code)]
pub fn install_python_wheel_op_shims(
    site_packages_dir: &Path,
    amda_lib_dir: &Path,
    dry_run: bool,
    no_op_shims: bool,
) -> Result<WheelShimInstallSummary, String> {
    install_python_wheel_op_shims_with_cuda_home(
        site_packages_dir,
        amda_lib_dir,
        None,
        dry_run,
        no_op_shims,
    )
}

const WHEEL_SHIMS_PY_BODY: &str = r#"
import ctypes
import importlib.abc
import importlib.machinery
import importlib.util
import math
import os
import sys
import types

_INSTALLED = False
_AMDA_LIB = None
_CUBLAS_HANDLES = {}

_DTYPE_F16 = 0
_DTYPE_BF16 = 1
_DTYPE_F32 = 2
_DTYPE_FP8_E4M3 = 3

_FP8_SCALE_TENSOR = 0
_FP8_SCALE_ROW_OR_COL = 1
_FP8_SCALE_BATCH = 2

_BNB_8BIT = 0
_BNB_NF4 = 1
_BNB_FP4 = 2


def _trace(msg):
    if os.environ.get("AMDA_TRACE_WHEEL_SHIMS") == "1":
        sys.stderr.write(f"[amda_wheel_shims] {msg}\n")


def _configure_cuda_home():
    if os.environ.get("AMDA_DISABLE_CUDA_HOME") == "1":
        return None
    existing = os.environ.get("CUDA_HOME", "").strip()
    if existing and os.path.isdir(existing):
        return existing

    candidates = []
    if DEFAULT_AMDA_CUDA_HOME:
        candidates.append(DEFAULT_AMDA_CUDA_HOME)
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.normpath(os.path.join(here, "..", "..", "..", "amda_cuda_home")))
    candidates.append(os.path.normpath(os.path.join(here, "..", "amda_cuda_home")))
    candidates.append(os.path.join(here, "amda_cuda_home"))

    for cand in candidates:
        if cand and os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "bin", "nvcc")):
            if not existing:
                os.environ.setdefault("CUDA_HOME", cand)
            else:
                os.environ["CUDA_HOME"] = cand
            os.environ.setdefault("CUDA_PATH", cand)
            _trace(f"configured CUDA_HOME={cand}")
            return cand
    return None


def _configure_signatures(lib):
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cl = ctypes.c_longlong
    cf = ctypes.c_float

    lib.amdaVllmRmsNorm.argtypes = [vp, vp, vp, ci, ci, cl, cl, cf, ci, vp]
    lib.amdaVllmRmsNorm.restype = ci

    lib.amdaVllmFusedAddRmsNorm.argtypes = [vp, vp, vp, ci, ci, cl, cl, cf, ci, vp]
    lib.amdaVllmFusedAddRmsNorm.restype = ci

    lib.amdaVllmRotaryEmbedding.argtypes = [
        vp, vp, vp, vp, ci, ci, ci, ci, ci, cl, cl, cl, cl, ci, ci, ci, ci, ci, vp
    ]
    lib.amdaVllmRotaryEmbedding.restype = ci

    lib.amdaVllmSiluAndMul.argtypes = [vp, vp, ci, ci, cl, cl, ci, vp]
    lib.amdaVllmSiluAndMul.restype = ci

    lib.amda_wheel_gelu_and_mul.argtypes = [vp, vp, ci, ci, cl, cl, ci, vp]
    lib.amda_wheel_gelu_and_mul.restype = ci

    lib.amda_wheel_gelu_tanh_and_mul.argtypes = [vp, vp, ci, ci, cl, cl, ci, vp]
    lib.amda_wheel_gelu_tanh_and_mul.restype = ci

    lib.amda_wheel_topk_softmax.argtypes = [vp, vp, vp, ci, ci, ci, ci, ci, vp]
    lib.amda_wheel_topk_softmax.restype = ci

    lib.amda_wheel_moe_align_block_size.argtypes = [vp, ci, ci, vp, vp, vp, ci, ci, vp]
    lib.amda_wheel_moe_align_block_size.restype = ci

    lib.amda_wheel_per_token_quant_fp8.argtypes = [vp, vp, vp, vp, ci, ci, cl, cf, ci, vp]
    lib.amda_wheel_per_token_quant_fp8.restype = ci

    lib.amda_wheel_per_token_group_quant_fp8.argtypes = [
        vp, vp, vp, vp, ci, ci, ci, cl, cl, cl, cf, ci, vp
    ]
    lib.amda_wheel_per_token_group_quant_fp8.restype = ci

    lib.amda_wheel_scaled_mm_fp8.argtypes = [
        vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci,
        cl, cl, cl, cl, cl, cl, cl, cl,
        ci, ci, ci, ci, vp,
    ]
    lib.amda_wheel_scaled_mm_fp8.restype = ci

    lib.amdaVllmReshapeAndCacheFlash.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cl, cl, cl, cl, cl, cl, cl, ci, ci, ci, vp
    ]
    lib.amdaVllmReshapeAndCacheFlash.restype = ci

    lib.amdaWheelFlashAttnFwd.argtypes = [
        vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci,
        cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl,
        ci, cf, ci, ci, ci, cf, ci, vp,
    ]
    lib.amdaWheelFlashAttnFwd.restype = ci

    lib.amdaWheelFlashAttnVarlenFwd.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, ci,
        cl, cl, cl, cl, cl, cl, cl, cl, cl, cl,
        ci, cf, ci, ci, ci, cf, ci, vp,
    ]
    lib.amdaWheelFlashAttnVarlenFwd.restype = ci

    lib.amdaWheelFlashAttnKvcacheFwd.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, ci, ci, ci,
        cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl,
        ci, cf, ci, ci, ci, cf, ci, vp,
    ]
    lib.amdaWheelFlashAttnKvcacheFwd.restype = ci

    if hasattr(lib, "amdaWheelFlashAttnBwd"):
        lib.amdaWheelFlashAttnBwd.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            ci, ci, ci, ci, ci, ci,
            cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl,
            cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl,
            cf, ci, ci, ci, cf, ci, vp,
        ]
        lib.amdaWheelFlashAttnBwd.restype = ci

    if hasattr(lib, "amdaWheelFlashAttnVarlenBwd"):
        lib.amdaWheelFlashAttnVarlenBwd.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            ci, ci, ci, ci, ci, ci, ci, ci,
            cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl, cl,
            cf, ci, ci, ci, ci, cf, ci, vp,
        ]
        lib.amdaWheelFlashAttnVarlenBwd.restype = ci

    lib.amdaBnbDequantizeBlockwise.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.amdaBnbDequantizeBlockwise.restype = ci

    if hasattr(lib, "amdaBnbQuantizeBlockwise"):
        lib.amdaBnbQuantizeBlockwise.argtypes = [vp, vp, vp, vp, ci, cl, ci, ci, vp]
        lib.amdaBnbQuantizeBlockwise.restype = ci

    if hasattr(lib, "amdaBnbAdamW8bitBlockwise"):
        lib.amdaBnbAdamW8bitBlockwise.argtypes = [
            vp, vp, vp, vp,
            cf, cf, cf, cf, cf, ci, cf,
            vp, vp, vp, vp,
            cf, cf, ci, ci, ci, vp,
        ]
        lib.amdaBnbAdamW8bitBlockwise.restype = ci

    for _dt in ("fp32", "bf16", "fp16"):
        for _qt in ("", "_fp4", "_nf4"):
            _qsym = f"cquantize_blockwise_{_dt}{_qt}"
            if hasattr(lib, _qsym):
                getattr(lib, _qsym).argtypes = [vp, vp, vp, vp, ci, cl]
                getattr(lib, _qsym).restype = None
            _dq64 = f"cdequantize_blockwise_{_dt}{_qt}_i64"
            if hasattr(lib, _dq64):
                getattr(lib, _dq64).argtypes = [vp, vp, vp, vp, ci, cl, vp]
                getattr(lib, _dq64).restype = None
        _asym = f"cadam_8bit_blockwise_grad_{_dt}"
        if hasattr(lib, _asym):
            getattr(lib, _asym).argtypes = [
                vp, vp, vp, vp,
                cf, cf, cf, cf, cf, ci, cf,
                vp, vp, vp, vp,
                cf, cf, ctypes.c_bool, ci,
            ]
            getattr(lib, _asym).restype = None
        _a32sym = f"cadam32bit_grad_{_dt}"
        if hasattr(lib, _a32sym):
            getattr(lib, _a32sym).argtypes = [
                vp, vp, vp, vp, vp,
                cf, cf, cf, cf, cf, cf, cf, cf, ci, cf, cf,
                ctypes.c_bool, ci,
            ]
            getattr(lib, _a32sym).restype = None
        _g4sym = f"cgemm_4bit_{_dt}"
        if hasattr(lib, _g4sym):
            getattr(lib, _g4sym).argtypes = [
                vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp
            ]
            getattr(lib, _g4sym).restype = None
        _gv4sym = f"cgemm_4bit_inference_naive_{_dt}"
        if hasattr(lib, _gv4sym):
            getattr(lib, _gv4sym).argtypes = [
                ci, ci, ci, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp
            ]
            getattr(lib, _gv4sym).restype = None

    if hasattr(lib, "cget_managed_ptr"):
        lib.cget_managed_ptr.argtypes = [ctypes.c_size_t]
        lib.cget_managed_ptr.restype = vp
    if hasattr(lib, "cprefetch"):
        lib.cprefetch.argtypes = [vp, ctypes.c_size_t, ci]
        lib.cprefetch.restype = None
    if hasattr(lib, "cfill_fp32"):
        lib.cfill_fp32.argtypes = [vp, vp, cf, cl]
        lib.cfill_fp32.restype = None
    if hasattr(lib, "cfill_uint8"):
        lib.cfill_uint8.argtypes = [vp, vp, ctypes.c_uint8, cl]
        lib.cfill_uint8.restype = None

    lib.amdaBnbIgemmLt.argtypes = [ci, ci, ci, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.amdaBnbIgemmLt.restype = ci

    lib.amdaBnbGetColRowStats.argtypes = [vp, vp, vp, vp, cf, ci, ci, ci, vp]
    lib.amdaBnbGetColRowStats.restype = ci

    lib.amdaBnbDequantMmInt32Fp16.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.amdaBnbDequantMmInt32Fp16.restype = ci

    lib.cublasCreate_v2.argtypes = [ctypes.POINTER(vp)]
    lib.cublasCreate_v2.restype = ci

    lib.cublasSetStream_v2.argtypes = [vp, vp]
    lib.cublasSetStream_v2.restype = ci

    lib.amdaFlashAttentionF16.argtypes = [
        vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, cf, ci
    ]
    lib.amdaFlashAttentionF16.restype = ci

    lib.amdaFlashAttentionBf16.argtypes = [
        vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, cf, ci
    ]
    lib.amdaFlashAttentionBf16.restype = ci
    return lib


def get_amda_cublas_lib():
    global _AMDA_LIB
    if _AMDA_LIB is not None:
        return _AMDA_LIB

    lib_dirs = []
    env_dir = os.environ.get("AMDA_LIB_DIR", "").strip()
    if env_dir:
        lib_dirs.append(env_dir)
    if DEFAULT_AMDA_LIB_DIR:
        lib_dirs.append(DEFAULT_AMDA_LIB_DIR)

    names = (
        "libamda_cublas.so",
        "libcublas.so.13",
        "libcublas.so.12",
        "libamda_cublas.dylib",
        "libcublas.13.dylib",
        "libcublas.12.dylib",
    )
    candidates = []
    for d in lib_dirs:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                candidates.append(p)
    candidates.extend(names)

    last_err = None
    for cand in candidates:
        try:
            loaded = ctypes.CDLL(cand)
            if hasattr(loaded, "amdaVllmRmsNorm"):
                _AMDA_LIB = _configure_signatures(loaded)
                _trace(f"bound clean-room op shims to {cand}")
                return _AMDA_LIB
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"AMDA wheel op shims could not load libamda_cublas ({last_err})")


def _check_status(rc, op_name):
    if rc != 0:
        raise RuntimeError(f"AMDA clean-room op shim `{op_name}` failed with CublasStatusT={rc}")


def _torch_dtype_code(torch_mod, dtype):
    if dtype == torch_mod.float16:
        return _DTYPE_F16
    if dtype == torch_mod.bfloat16:
        return _DTYPE_BF16
    if dtype == torch_mod.float32:
        return _DTYPE_F32
    raise TypeError(f"AMDA op shim unsupported tensor dtype: {dtype}")


def _fp8_e4m3_torch_dtype(torch_mod):
    return getattr(torch_mod, "float8_e4m3fn", torch_mod.uint8)


def _is_fp8_tensor(torch_mod, t):
    if t is None:
        return False
    if t.dtype == torch_mod.uint8:
        return True
    s = str(t.dtype).lower()
    return ("float8" in s) or ("fp8" in s)


def _ptr(tensor):
    if tensor is None or tensor.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(tensor.data_ptr())


def _stream_ptr(torch_mod, tensor):
    if tensor is not None and getattr(tensor, "is_cuda", False):
        return ctypes.c_void_p(torch_mod.cuda.current_stream(tensor.device).cuda_stream)
    return ctypes.c_void_p(0)


def _ensure_last_dim_contiguous(t):
    if t is None:
        return None
    return t if t.stride(-1) == 1 else t.contiguous()


def _get_cublas_handle(torch_mod, device_idx):
    handle = _CUBLAS_HANDLES.get(device_idx)
    if handle is not None:
        return handle
    lib = get_amda_cublas_lib()
    h = ctypes.c_void_p(0)
    with torch_mod.cuda.device(device_idx):
        rc = lib.cublasCreate_v2(ctypes.byref(h))
    _check_status(rc, "cublasCreate_v2")
    _CUBLAS_HANDLES[device_idx] = h
    return h


_SDPA_CUSTOM_OPS_REGISTERED = False
_SDPA_AUTOGRAD_FN = None


def _alloc_like_bhsd_view(torch_mod, t):
    b, h, s, d = t.shape
    st = t.stride()
    # Preserve BSHD-backed non-overlapping strides (e.g. `q_bshd.transpose(1, 2)`) so downstream
    # `.transpose(1, 2).contiguous()` and LinearBackward propagation elide 3D transpose copies.
    if d <= 1 or (st[3] == 1 and st[1] == d and st[2] >= h * d and st[0] >= s * st[2]):
        return torch_mod.empty_strided((b, h, s, d), st, dtype=t.dtype, device=t.device)
    return torch_mod.empty((b, h, s, d), dtype=t.dtype, device=t.device)


def _sdpa_bhsd_fwd_impl(q, k, v, scale, is_causal):
    import torch
    q = _ensure_last_dim_contiguous(q)
    k = _ensure_last_dim_contiguous(k)
    v = _ensure_last_dim_contiguous(v)
    b, nhq, sq, d = q.shape
    nhkv, skv = k.shape[1], k.shape[2]
    out = _alloc_like_bhsd_view(torch, q)
    lse = torch.empty((b, nhq, sq), dtype=torch.float32, device=q.device)
    dt = _torch_dtype_code(torch, q.dtype)
    rc = get_amda_cublas_lib().amdaWheelFlashAttnFwd(
        _ptr(q), _ptr(k), _ptr(v), _ptr(out), _ptr(lse), ctypes.c_void_p(0),
        int(b), int(sq), int(skv), int(nhq), int(nhkv), int(d),
        int(q.stride(0)), int(q.stride(2)), int(q.stride(1)),
        int(k.stride(0)), int(k.stride(2)), int(k.stride(1)),
        int(v.stride(0)), int(v.stride(2)), int(v.stride(1)),
        int(out.stride(0)), int(out.stride(2)), int(out.stride(1)),
        0, float(scale), 1 if is_causal else 0,
        -1, -1, 0.0, int(dt), _stream_ptr(torch, q),
    )
    _check_status(rc, "amda::sdpa_fwd")
    return out, lse


def _sdpa_bhsd_bwd_impl(dout, q, k, v, out, lse, scale, is_causal):
    import torch
    dout = _ensure_last_dim_contiguous(dout)
    q = _ensure_last_dim_contiguous(q)
    k = _ensure_last_dim_contiguous(k)
    v = _ensure_last_dim_contiguous(v)
    out = _ensure_last_dim_contiguous(out)
    lse_c = lse.contiguous()
    b, nhq, sq, d = q.shape
    nhkv, skv = k.shape[1], k.shape[2]
    dq = _alloc_like_bhsd_view(torch, q)
    dk = _alloc_like_bhsd_view(torch, k)
    dv = _alloc_like_bhsd_view(torch, v)
    softmax_d = torch.empty((b, nhq, sq), dtype=torch.float32, device=q.device)
    dt = _torch_dtype_code(torch, q.dtype)
    rc = get_amda_cublas_lib().amdaWheelFlashAttnBwd(
        _ptr(dout), _ptr(q), _ptr(k), _ptr(v), _ptr(out), _ptr(lse_c),
        _ptr(dq), _ptr(dk), _ptr(dv), _ptr(softmax_d), 0,
        int(b), int(sq), int(skv), int(nhq), int(nhkv), int(d),
        int(dout.stride(0)), int(dout.stride(2)), int(dout.stride(1)),
        int(q.stride(0)), int(q.stride(2)), int(q.stride(1)),
        int(k.stride(0)), int(k.stride(2)), int(k.stride(1)),
        int(v.stride(0)), int(v.stride(2)), int(v.stride(1)),
        int(out.stride(0)), int(out.stride(2)), int(out.stride(1)),
        int(dq.stride(0)), int(dq.stride(2)), int(dq.stride(1)),
        int(dk.stride(0)), int(dk.stride(2)), int(dk.stride(1)),
        int(dv.stride(0)), int(dv.stride(2)), int(dv.stride(1)),
        float(scale), 1 if is_causal else 0, -1, -1, 0.0,
        int(dt), _stream_ptr(torch, q),
    )
    _check_status(rc, "amda::sdpa_bwd")
    return dq, dk, dv


def _ensure_sdpa_autograd_registered(torch_mod):
    global _SDPA_CUSTOM_OPS_REGISTERED, _SDPA_AUTOGRAD_FN
    if _SDPA_CUSTOM_OPS_REGISTERED or _SDPA_AUTOGRAD_FN is not None:
        return

    lib_mod = getattr(torch_mod, "library", None)
    if lib_mod is not None and hasattr(lib_mod, "custom_op") and hasattr(lib_mod, "register_autograd"):
        try:
            Tensor = torch_mod.Tensor

            @lib_mod.custom_op("amda::sdpa_fwd", mutates_args=())
            def _sdpa_fwd_op(
                q: Tensor, k: Tensor, v: Tensor, scale: float, is_causal: bool
            ) -> tuple[Tensor, Tensor]:
                return _sdpa_bhsd_fwd_impl(q, k, v, scale, is_causal)

            @_sdpa_fwd_op.register_fake
            def _(q, k, v, scale, is_causal):
                qc = _ensure_last_dim_contiguous(q)
                b, nhq, sq, _ = qc.shape
                return (
                    _alloc_like_bhsd_view(torch_mod, qc),
                    torch_mod.empty((b, nhq, sq), dtype=torch_mod.float32, device=qc.device),
                )

            @lib_mod.custom_op("amda::sdpa_bwd", mutates_args=())
            def _sdpa_bwd_op(
                dout: Tensor, q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse: Tensor,
                scale: float, is_causal: bool
            ) -> tuple[Tensor, Tensor, Tensor]:
                return _sdpa_bhsd_bwd_impl(dout, q, k, v, out, lse, scale, is_causal)

            @_sdpa_bwd_op.register_fake
            def _(dout, q, k, v, out, lse, scale, is_causal):
                qc = _ensure_last_dim_contiguous(q)
                kc = _ensure_last_dim_contiguous(k)
                vc = _ensure_last_dim_contiguous(v)
                return (
                    _alloc_like_bhsd_view(torch_mod, qc),
                    _alloc_like_bhsd_view(torch_mod, kc),
                    _alloc_like_bhsd_view(torch_mod, vc),
                )

            def _sdpa_setup_ctx(ctx, inputs, output):
                q, k, v, scale, is_causal = inputs
                out, lse = output
                ctx.save_for_backward(q, k, v, out, lse)
                ctx.scale = float(scale)
                ctx.is_causal = bool(is_causal)

            def _sdpa_backward(ctx, grad_out, _grad_lse):
                q, k, v, out, lse = ctx.saved_tensors
                dq, dk, dv = torch_mod.ops.amda.sdpa_bwd(
                    grad_out, q, k, v, out, lse, ctx.scale, ctx.is_causal
                )
                return dq, dk, dv, None, None

            lib_mod.register_autograd(
                "amda::sdpa_fwd", _sdpa_backward, setup_context=_sdpa_setup_ctx
            )
            _SDPA_CUSTOM_OPS_REGISTERED = True
            _trace("registered torch.ops.amda.{sdpa_fwd, sdpa_bwd} custom_op + autograd")
            return
        except Exception as exc:
            _trace(f"torch.library.custom_op unavailable ({exc}); using autograd.Function")

    autograd_mod = getattr(torch_mod, "autograd", None)
    base_fn = getattr(autograd_mod, "Function", None) if autograd_mod is not None else None
    if base_fn is not None:
        class _AmdaSdpaAutogradFn(base_fn):
            @staticmethod
            def forward(ctx, q, k, v, scale, is_causal):
                out, lse = _sdpa_bhsd_fwd_impl(q, k, v, scale, is_causal)
                ctx.save_for_backward(q, k, v, out, lse)
                ctx.scale = float(scale)
                ctx.is_causal = bool(is_causal)
                return out

            @staticmethod
            def backward(ctx, grad_out):
                q, k, v, out, lse = ctx.saved_tensors
                dq, dk, dv = _sdpa_bhsd_bwd_impl(
                    grad_out, q, k, v, out, lse, ctx.scale, ctx.is_causal
                )
                return dq, dk, dv, None, None

        _SDPA_AUTOGRAD_FN = _AmdaSdpaAutogradFn


def _patch_torch_nn_functional(mod):
    if getattr(mod, "__amda_sdpa_shimmed__", False):
        return mod
    orig_sdpa = getattr(mod, "scaled_dot_product_attention", None)
    if orig_sdpa is None:
        return mod

    def _amda_sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
        *args,
        **kwargs,
    ):
        import torch
        if (
            args
            or kwargs
            or attn_mask is not None
            or dropout_p != 0.0
            or not (query.is_cuda and key.is_cuda and value.is_cuda)
            or query.ndim != 4
            or key.ndim != 4
            or value.ndim != 4
            or query.dtype not in (torch.float16, torch.bfloat16)
            or key.dtype != query.dtype
            or value.dtype != query.dtype
        ):
            return orig_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
                *args,
                **kwargs,
            )

        b, nhq, sq, d = query.shape
        bk, nhkv, skv, dk = key.shape
        bv, nhv, sv, dv = value.shape
        if (
            b != bk
            or b != bv
            or nhkv != nhv
            or skv != sv
            or d != dk
            or d != dv
            or b <= 0
            or sq <= 0
            or skv <= 0
            or d <= 0
            or d > 256
            or nhq <= 0
            or nhkv <= 0
            or (nhq % nhkv) != 0
            or (nhq != nhkv and not enable_gqa)
            or (bool(is_causal) and sq != skv)
        ):
            return orig_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )

        sc = float(scale) if scale is not None else (1.0 / math.sqrt(float(d)))
        is_grad = getattr(torch, "is_grad_enabled", lambda: False)() and (
            getattr(query, "requires_grad", False)
            or getattr(key, "requires_grad", False)
            or getattr(value, "requires_grad", False)
        )
        lib = get_amda_cublas_lib()
        if is_grad:
            if not hasattr(lib, "amdaWheelFlashAttnBwd"):
                return orig_sdpa(
                    query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
                )
            _ensure_sdpa_autograd_registered(torch)
            if _SDPA_CUSTOM_OPS_REGISTERED:
                out, _lse = torch.ops.amda.sdpa_fwd(query, key, value, sc, bool(is_causal))
                return out
            if _SDPA_AUTOGRAD_FN is not None:
                return _SDPA_AUTOGRAD_FN.apply(query, key, value, sc, bool(is_causal))
            out, _lse = _sdpa_bhsd_fwd_impl(query, key, value, sc, bool(is_causal))
            return out

        if d > 128:
            out, _lse = _sdpa_bhsd_fwd_impl(query, key, value, sc, bool(is_causal))
            return out

        qc = query.contiguous()
        kc = key.contiguous()
        vc = value.contiguous()
        out = torch.empty_like(qc)
        sc = float(scale) if scale is not None else (1.0 / math.sqrt(d))
        dev_idx = qc.device.index if qc.device.index is not None else torch.cuda.current_device()
        handle = _get_cublas_handle(torch, dev_idx)
        lib.cublasSetStream_v2(handle, _stream_ptr(torch, qc))
        fn = lib.amdaFlashAttentionF16 if qc.dtype == torch.float16 else lib.amdaFlashAttentionBf16
        rc = fn(
            handle,
            _ptr(qc),
            _ptr(kc),
            _ptr(vc),
            _ptr(out),
            int(b),
            int(nhq),
            int(nhkv),
            int(sq),
            int(skv),
            int(d),
            float(sc),
            1 if is_causal else 0,
        )
        if rc == 0:
            return out
        _trace(f"SDPA fast path returned status={rc}; falling back to torch SDPA")
        return orig_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    mod.scaled_dot_product_attention = _amda_sdpa
    mod.__amda_sdpa_shimmed__ = True
    _trace("patched torch.nn.functional.scaled_dot_product_attention")
    return mod


# ============================================================================
# 1. vllm._C (`torch.ops._C`, `torch.ops._moe_C`) & `sgl_kernel` operators
# ============================================================================

def vllm_rms_norm(out, inp, weight, epsilon):
    import torch
    inp = _ensure_last_dim_contiguous(inp)
    weight = weight.contiguous()
    if out.stride(-1) != 1:
        raise ValueError("vllm.rms_norm output tensor must have unit last-dimension stride")
    hidden_size = inp.shape[-1]
    num_tokens = inp.numel() // hidden_size
    in_rs = inp.stride(-2) if inp.ndim >= 2 and num_tokens > 1 else hidden_size
    out_rs = out.stride(-2) if out.ndim >= 2 and num_tokens > 1 else hidden_size
    dt = _torch_dtype_code(torch, inp.dtype)
    rc = get_amda_cublas_lib().amdaVllmRmsNorm(
        _ptr(out), _ptr(inp), _ptr(weight),
        int(num_tokens), int(hidden_size), int(in_rs), int(out_rs),
        float(epsilon), int(dt), _stream_ptr(torch, inp),
    )
    _check_status(rc, "vllm.rms_norm")


def vllm_fused_add_rms_norm(inp, residual, weight, epsilon):
    import torch
    if inp.stride(-1) != 1 or residual.stride(-1) != 1:
        raise ValueError("vllm.fused_add_rms_norm requires unit last-dimension stride for in-place tensors")
    weight = weight.contiguous()
    hidden_size = inp.shape[-1]
    num_tokens = inp.numel() // hidden_size
    in_rs = inp.stride(-2) if inp.ndim >= 2 and num_tokens > 1 else hidden_size
    res_rs = residual.stride(-2) if residual.ndim >= 2 and num_tokens > 1 else hidden_size
    dt = _torch_dtype_code(torch, inp.dtype)
    rc = get_amda_cublas_lib().amdaVllmFusedAddRmsNorm(
        _ptr(inp), _ptr(residual), _ptr(weight),
        int(num_tokens), int(hidden_size), int(in_rs), int(res_rs),
        float(epsilon), int(dt), _stream_ptr(torch, inp),
    )
    _check_status(rc, "vllm.fused_add_rms_norm")


def _rope_strides(t, head_size):
    if t is None:
        return 0, 0, 0
    if t.stride(-1) != 1:
        raise ValueError("rotary_embedding requires unit last-dimension stride")
    if t.ndim == 2:
        num_heads = t.shape[-1] // head_size
        tok_stride = t.stride(0)
        return num_heads, tok_stride, head_size
    if t.ndim == 3:
        return t.shape[1], t.stride(0), t.stride(1)
    flat = t.view(-1, t.shape[-2], t.shape[-1])
    return flat.shape[1], flat.stride(0), flat.stride(1)


def vllm_rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox):
    import torch
    pos_c = positions.contiguous()
    cache_c = cos_sin_cache.contiguous()
    num_tokens = pos_c.numel()
    rot_dim = cache_c.shape[-1]
    max_pos = cache_c.shape[0]
    nh, q_ts, q_hs = _rope_strides(query, int(head_size))
    nh_kv, k_ts, k_hs = _rope_strides(key, int(head_size))
    pos_i64 = 1 if pos_c.dtype == torch.int64 else 0
    dt = _torch_dtype_code(torch, query.dtype)
    cdt = _torch_dtype_code(torch, cache_c.dtype)
    rc = get_amda_cublas_lib().amdaVllmRotaryEmbedding(
        _ptr(pos_c), _ptr(query), _ptr(key), _ptr(cache_c),
        int(num_tokens), int(nh), int(nh_kv), int(head_size), int(rot_dim),
        int(q_ts), int(q_hs), int(k_ts), int(k_hs),
        int(max_pos), 1 if is_neox else 0, pos_i64, int(dt), int(cdt),
        _stream_ptr(torch, query),
    )
    _check_status(rc, "vllm.rotary_embedding")


def _gated_act_and_mul(c_fn, op_label, out, inp):
    import torch
    inp = _ensure_last_dim_contiguous(inp)
    if out.stride(-1) != 1:
        raise ValueError(f"{op_label} output tensor must have unit last-dimension stride")
    d = out.shape[-1]
    num_tokens = out.numel() // d
    in_rs = inp.stride(-2) if inp.ndim >= 2 and num_tokens > 1 else 2 * d
    out_rs = out.stride(-2) if out.ndim >= 2 and num_tokens > 1 else d
    dt = _torch_dtype_code(torch, inp.dtype)
    rc = c_fn(
        _ptr(out), _ptr(inp), int(num_tokens), int(d), int(in_rs), int(out_rs),
        int(dt), _stream_ptr(torch, inp),
    )
    _check_status(rc, op_label)


def vllm_silu_and_mul(out, inp):
    _gated_act_and_mul(get_amda_cublas_lib().amdaVllmSiluAndMul, "vllm.silu_and_mul", out, inp)


def vllm_gelu_and_mul(out, inp):
    _gated_act_and_mul(get_amda_cublas_lib().amda_wheel_gelu_and_mul, "vllm.gelu_and_mul", out, inp)


def vllm_gelu_tanh_and_mul(out, inp):
    _gated_act_and_mul(
        get_amda_cublas_lib().amda_wheel_gelu_tanh_and_mul, "vllm.gelu_tanh_and_mul", out, inp
    )


def vllm_topk_softmax(*args, **kwargs):
    import torch
    # Supports both vLLM 4/5-arg `(topk_weights, topk_indices, token_expert_indices, gating_output, renormalize=False)`
    # and 3/4-arg `(topk_weights, topk_indices, gating_output, renormalize=False)`.
    renormalize = kwargs.get("renormalize", False)
    if len(args) >= 4 and hasattr(args[3], "data_ptr"):
        topk_weights, topk_indices, _tok_exp_idx, gating_output = args[0], args[1], args[2], args[3]
        if len(args) >= 5:
            renormalize = bool(args[4])
    elif len(args) >= 3:
        topk_weights, topk_indices, gating_output = args[0], args[1], args[2]
        if len(args) >= 4:
            renormalize = bool(args[3])
    else:
        topk_weights = kwargs["topk_weights"]
        topk_indices = kwargs["topk_indices"]
        gating_output = kwargs["gating_output"]

    gate_c = gating_output.contiguous()
    num_experts = gate_c.shape[-1]
    num_tokens = gate_c.numel() // num_experts
    topk = topk_weights.shape[-1]
    dt = _torch_dtype_code(torch, gate_c.dtype)

    w_target = topk_weights if (topk_weights.is_contiguous() and topk_weights.dtype == torch.float32) else torch.empty(
        (num_tokens, topk), dtype=torch.float32, device=gate_c.device
    )
    i_target = topk_indices if (topk_indices.is_contiguous() and topk_indices.dtype == torch.int32) else torch.empty(
        (num_tokens, topk), dtype=torch.int32, device=gate_c.device
    )
    rc = get_amda_cublas_lib().amda_wheel_topk_softmax(
        _ptr(w_target), _ptr(i_target), _ptr(gate_c),
        int(num_tokens), int(num_experts), int(topk),
        1 if renormalize else 0, int(dt), _stream_ptr(torch, gate_c),
    )
    _check_status(rc, "topk_softmax")
    if w_target is not topk_weights:
        topk_weights.copy_(w_target)
    if i_target is not topk_indices:
        topk_indices.copy_(i_target)


def vllm_moe_align_block_size(
    topk_ids, num_experts, block_size, sorted_token_ids, experts_ids, num_tokens_post_pad, expert_map=None
):
    import torch
    tids = topk_ids
    if expert_map is not None:
        emap = expert_map.to(torch.int32).contiguous()
        valid = (tids >= 0) & (tids < emap.numel())
        clamped = tids.clamp(0, max(emap.numel() - 1, 0)).to(torch.int64)
        tids = torch.where(valid, emap[clamped], torch.full_like(tids, -1, dtype=torch.int32))
    tids_c = tids.to(torch.int32).contiguous()
    rc = get_amda_cublas_lib().amda_wheel_moe_align_block_size(
        _ptr(tids_c),
        int(num_experts),
        int(block_size),
        _ptr(sorted_token_ids),
        _ptr(experts_ids),
        _ptr(num_tokens_post_pad),
        int(tids_c.numel()),
        int(sorted_token_ids.numel()),
        _stream_ptr(torch, tids_c),
    )
    _check_status(rc, "vllm.moe_align_block_size")


def vllm_dynamic_scaled_fp8_quant(out, inp, scale):
    import torch
    inp_c = inp.contiguous()
    n = inp_c.numel()
    dt = _torch_dtype_code(torch, inp_c.dtype)
    rc = get_amda_cublas_lib().amda_wheel_per_token_quant_fp8(
        _ptr(out), _ptr(scale), _ptr(inp_c), ctypes.c_void_p(0),
        1, int(n), int(n), 1e-10, int(dt), _stream_ptr(torch, inp_c),
    )
    _check_status(rc, "vllm.dynamic_scaled_fp8_quant")


def vllm_dynamic_per_token_scaled_fp8_quant(out, inp, scales, scale_ub=None):
    import torch
    inp = _ensure_last_dim_contiguous(inp)
    hidden = inp.shape[-1]
    num_tokens = inp.numel() // hidden
    in_rs = inp.stride(-2) if inp.ndim >= 2 and num_tokens > 1 else hidden
    ub_c = scale_ub.to(torch.float32).contiguous() if scale_ub is not None and hasattr(scale_ub, "data_ptr") else None
    dt = _torch_dtype_code(torch, inp.dtype)
    rc = get_amda_cublas_lib().amda_wheel_per_token_quant_fp8(
        _ptr(out), _ptr(scales), _ptr(inp), _ptr(ub_c),
        int(num_tokens), int(hidden), int(in_rs), 1e-10, int(dt), _stream_ptr(torch, inp),
    )
    _check_status(rc, "vllm.dynamic_per_token_scaled_fp8_quant")


def vllm_per_token_group_quant_fp8(
    x, group_size=128, eps=1e-10, dtype=None, column_major_scales=False, out_q=None, out_s=None
):
    import torch
    # Support in-place `(input, output_q, output_s, group_size=128, eps=1e-10)` as well as
    # functional `(x, group_size=128, eps=1e-10, dtype=..., column_major_scales=False)`.
    if hasattr(group_size, "data_ptr") and hasattr(eps, "data_ptr"):
        sgl_per_token_group_quant_fp8(x, group_size, eps, int(dtype or 128), 1e-10)
        return group_size, eps

    x_c = _ensure_last_dim_contiguous(x)
    hidden = x_c.shape[-1]
    num_tokens = x_c.numel() // hidden
    gs = int(group_size)
    num_groups = hidden // gs
    fp8_dt = dtype if dtype is not None else _fp8_e4m3_torch_dtype(torch)
    if out_q is None:
        out_q = torch.empty(x_c.shape, dtype=fp8_dt, device=x_c.device)
    if out_s is None:
        if column_major_scales:
            out_s_storage = torch.empty((num_groups, num_tokens), dtype=torch.float32, device=x_c.device)
            out_s = out_s_storage.t()
        else:
            out_s = torch.empty((*x_c.shape[:-1], num_groups), dtype=torch.float32, device=x_c.device)
    sgl_per_token_group_quant_fp8(x_c, out_q, out_s, gs, float(eps))
    return out_q, out_s


def _scale_mode_for(scale_tensor, batch_count, dim_len):
    if scale_tensor is None or scale_tensor.numel() <= 1:
        return _FP8_SCALE_TENSOR
    n = scale_tensor.numel()
    if batch_count > 1 and n == batch_count and dim_len != batch_count:
        return _FP8_SCALE_BATCH
    return _FP8_SCALE_ROW_OR_COL


def _launch_scaled_mm_fp8_2d(out, a, b, scale_a, scale_b, bias=None):
    import torch
    m, k = a.shape
    kb, n = b.shape
    if k != kb:
        raise ValueError(f"scaled_mm_fp8 K mismatch: {a.shape} vs {b.shape}")
    if out.stride(-1) != 1:
        raise ValueError("scaled_mm_fp8 output must have unit last-dimension stride")
    sa_c = scale_a.to(torch.float32).contiguous() if scale_a is not None else None
    sb_c = scale_b.to(torch.float32).contiguous() if scale_b is not None else None
    bias_c = bias.contiguous() if bias is not None else None
    sa_mode = _scale_mode_for(sa_c, 1, m)
    sb_mode = _scale_mode_for(sb_c, 1, n)
    out_dt = _torch_dtype_code(torch, out.dtype)
    bias_dt = _torch_dtype_code(torch, bias_c.dtype) if bias_c is not None else out_dt
    rc = get_amda_cublas_lib().amda_wheel_scaled_mm_fp8(
        _ptr(out), _ptr(a), _ptr(b), _ptr(sa_c), _ptr(sb_c), _ptr(bias_c),
        1, int(m), int(n), int(k),
        int(m * k), int(a.stride(0)), int(a.stride(1)),
        int(k * n), int(b.stride(0)), int(b.stride(1)),
        int(m * n), int(out.stride(0)),
        int(sa_mode), int(sb_mode), int(bias_dt), int(out_dt),
        _stream_ptr(torch, a),
    )
    _check_status(rc, "cutlass_scaled_mm")
    return out


def vllm_cutlass_scaled_mm(*args, **kwargs):
    import torch
    # Supports both `torch.ops._C.cutlass_scaled_mm(out, a, b, a_scales, b_scales, bias=None)`
    # and `vllm._custom_ops.cutlass_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None)`.
    if len(args) >= 5 and hasattr(args[4], "data_ptr") and not _is_fp8_tensor(torch, args[0]):
        out, a, b, scale_a, scale_b = args[0], args[1], args[2], args[3], args[4]
        bias = args[5] if len(args) >= 6 else kwargs.get("bias")
        _launch_scaled_mm_fp8_2d(out, a, b, scale_a, scale_b, bias=bias)
        return None
    a, b, scale_a, scale_b, out_dtype = args[0], args[1], args[2], args[3], args[4]
    bias = args[5] if len(args) >= 6 else kwargs.get("bias")
    out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
    return _launch_scaled_mm_fp8_2d(out, a, b, scale_a, scale_b, bias=bias)


def vllm_reshape_and_cache_flash(
    key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype="auto", k_scale=None, v_scale=None
):
    import torch
    key = _ensure_last_dim_contiguous(key)
    value = _ensure_last_dim_contiguous(value)
    slots = slot_mapping.contiguous()
    num_tokens, num_kv_heads, head_size = key.shape[0], key.shape[1], key.shape[2]
    num_blocks, block_size = key_cache.shape[0], key_cache.shape[1]
    sdt = _torch_dtype_code(torch, key.dtype)
    if isinstance(kv_cache_dtype, str) and kv_cache_dtype.startswith("fp8"):
        cdt = _DTYPE_FP8_E4M3
    elif key_cache.dtype == torch.uint8 or "float8" in str(key_cache.dtype):
        cdt = _DTYPE_FP8_E4M3
    else:
        cdt = _torch_dtype_code(torch, key_cache.dtype)
    ks_t = k_scale.contiguous() if k_scale is not None and hasattr(k_scale, "data_ptr") else None
    vs_t = v_scale.contiguous() if v_scale is not None and hasattr(v_scale, "data_ptr") else None
    slot_i64 = 1 if slots.dtype == torch.int64 else 0
    rc = get_amda_cublas_lib().amdaVllmReshapeAndCacheFlash(
        _ptr(key), _ptr(value), _ptr(key_cache), _ptr(value_cache), _ptr(slots),
        _ptr(ks_t), _ptr(vs_t),
        int(num_tokens), int(num_kv_heads), int(head_size), int(num_blocks), int(block_size),
        int(key.stride(0)), int(key.stride(1)),
        int(value.stride(0)), int(value.stride(1)),
        int(key_cache.stride(0)), int(key_cache.stride(1)), int(key_cache.stride(2)),
        slot_i64, int(sdt), int(cdt), _stream_ptr(torch, key),
    )
    _check_status(rc, "vllm.reshape_and_cache_flash")


# ============================================================================
# 1b. `sgl_kernel` (`SGLang`) clean-room operators
# ============================================================================

def sgl_rmsnorm(inp, weight, eps=1e-6, out=None, enable_pdl=False):
    import torch
    if out is None:
        out = torch.empty_like(inp)
    vllm_rms_norm(out, inp, weight, eps)
    return out


def sgl_fused_add_rmsnorm(inp, residual, weight, eps=1e-6, enable_pdl=False):
    vllm_fused_add_rms_norm(inp, residual, weight, eps)


def _sgl_gated_act(vllm_fn, x, out=None):
    import torch
    if out is not None and x.shape[-1] * 2 == out.shape[-1]:
        # Tolerate `(out, inp)` order if invoked via low-level C-op style.
        vllm_fn(x, out)
        return x
    d = x.shape[-1] // 2
    if out is None:
        out = torch.empty((*x.shape[:-1], d), dtype=x.dtype, device=x.device)
    vllm_fn(out, x)
    return out


def sgl_silu_and_mul(x, out=None):
    return _sgl_gated_act(vllm_silu_and_mul, x, out=out)


def sgl_gelu_and_mul(x, out=None):
    return _sgl_gated_act(vllm_gelu_and_mul, x, out=out)


def sgl_gelu_tanh_and_mul(x, out=None):
    return _sgl_gated_act(vllm_gelu_tanh_and_mul, x, out=out)


def sgl_apply_rope_pos_ids_cos_sin_cache(*args, **kwargs):
    # Supports both `(q, k, cos_sin_cache, pos_ids, interleave=False, ...)` and
    # `(q, k, q_rope, k_rope, cos_sin_cache, pos_ids, interleave=False, ...)`.
    interleave = kwargs.get("interleave", False)
    if len(args) >= 6 and hasattr(args[2], "shape") and args[2].shape == args[0].shape:
        q, k, q_rope, k_rope, cos_sin_cache, pos_ids = args[:6]
        if len(args) >= 7:
            interleave = bool(args[6])
        if q_rope.data_ptr() != q.data_ptr():
            q_rope.copy_(q)
        if k is not None and k_rope is not None and k_rope.data_ptr() != k.data_ptr():
            k_rope.copy_(k)
    else:
        q = args[0] if len(args) > 0 else kwargs["q"]
        k = args[1] if len(args) > 1 else kwargs.get("k")
        cos_sin_cache = args[2] if len(args) > 2 else kwargs["cos_sin_cache"]
        pos_ids = args[3] if len(args) > 3 else kwargs["pos_ids"]
        if len(args) >= 5:
            interleave = bool(args[4])
        q_rope = kwargs.get("q_rope")
        k_rope = kwargs.get("k_rope")
        if q_rope is None:
            q_rope = q
        elif q_rope.data_ptr() != q.data_ptr():
            q_rope.copy_(q)
        if k_rope is None:
            k_rope = k
        elif k is not None and k_rope.data_ptr() != k.data_ptr():
            k_rope.copy_(k)

    head_size = q_rope.shape[-1] if q_rope.ndim >= 3 else cos_sin_cache.shape[-1]
    vllm_rotary_embedding(pos_ids, q_rope, k_rope, int(head_size), cos_sin_cache, not interleave)
    return q_rope, k_rope


def sgl_per_token_group_quant_fp8(
    inp, output_q, output_s, group_size=128, eps=1e-10, fp8_min=-448.0, fp8_max=448.0, scale_ue8m0=False
):
    import torch
    inp_c = _ensure_last_dim_contiguous(inp)
    hidden = inp_c.shape[-1]
    num_tokens = inp_c.numel() // hidden
    in_rs = inp_c.stride(-2) if inp_c.ndim >= 2 and num_tokens > 1 else hidden
    gs = int(group_size)
    num_groups = hidden // gs
    s_view = output_s.view(num_tokens, num_groups) if output_s.ndim != 2 else output_s
    sst = s_view.stride(0) if num_tokens > 1 else num_groups
    ssg = s_view.stride(1) if num_groups > 1 else 1
    dt = _torch_dtype_code(torch, inp_c.dtype)
    rc = get_amda_cublas_lib().amda_wheel_per_token_group_quant_fp8(
        _ptr(output_q), _ptr(s_view), _ptr(inp_c), ctypes.c_void_p(0),
        int(num_tokens), int(hidden), int(gs),
        int(in_rs), int(sst), int(ssg),
        float(eps), int(dt), _stream_ptr(torch, inp_c),
    )
    _check_status(rc, "sgl_kernel.sgl_per_token_group_quant_fp8")
    return output_q, output_s


def sgl_fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
    import torch
    out = torch.empty((mat_a.shape[0], mat_b.shape[1]), dtype=out_dtype, device=mat_a.device)
    return _launch_scaled_mm_fp8_2d(out, mat_a, mat_b, scales_a, scales_b, bias=bias)


def sgl_bmm_fp8(A, B, A_scale, B_scale, dtype, out=None):
    import torch
    if A.ndim == 2 and B.ndim == 2:
        if out is None:
            out = torch.empty((A.shape[0], B.shape[1]), dtype=dtype, device=A.device)
        return _launch_scaled_mm_fp8_2d(out, A, B, A_scale, B_scale)

    batch, m, k = A.shape
    bb, kb, n = B.shape
    if batch != bb or k != kb:
        raise ValueError(f"sgl_kernel.bmm_fp8 shape mismatch: {A.shape} vs {B.shape}")
    if out is None:
        out = torch.empty((batch, m, n), dtype=dtype, device=A.device)
    elif out.stride(-1) != 1:
        raise ValueError("sgl_kernel.bmm_fp8 output must have unit last-dimension stride")

    sa_c = A_scale.to(torch.float32).contiguous() if A_scale is not None else None
    sb_c = B_scale.to(torch.float32).contiguous() if B_scale is not None else None
    sa_mode = _scale_mode_for(sa_c, batch, m)
    sb_mode = _scale_mode_for(sb_c, batch, n)
    out_dt = _torch_dtype_code(torch, out.dtype)
    rc = get_amda_cublas_lib().amda_wheel_scaled_mm_fp8(
        _ptr(out), _ptr(A), _ptr(B), _ptr(sa_c), _ptr(sb_c), ctypes.c_void_p(0),
        int(batch), int(m), int(n), int(k),
        int(A.stride(0)), int(A.stride(1)), int(A.stride(2)),
        int(B.stride(0)), int(B.stride(1)), int(B.stride(2)),
        int(out.stride(0)), int(out.stride(1)),
        int(sa_mode), int(sb_mode), int(out_dt), int(out_dt),
        _stream_ptr(torch, A),
    )
    _check_status(rc, "sgl_kernel.bmm_fp8")
    return out


# ============================================================================
# 2. flash-attn 2/3 (`flash_attn_2_cuda`, `flash_attn_interface`) & `xformers`
# ============================================================================

def _alibi_ptr_and_stride(alibi_slopes):
    if alibi_slopes is None:
        return ctypes.c_void_p(0), 0
    a = alibi_slopes.contiguous()
    b_stride = a.stride(0) if a.ndim >= 2 else 0
    return _ptr(a), int(b_stride)


def flash_attn_fwd(
    q, k, v, out=None, alibi_slopes=None, p_dropout=0.0, softmax_scale=None,
    is_causal=False, window_size_left=-1, window_size_right=-1, softcap=0.0,
    return_softmax=False, gen_=None
):
    import torch
    q = _ensure_last_dim_contiguous(q)
    k = _ensure_last_dim_contiguous(k)
    v = _ensure_last_dim_contiguous(v)
    b, sq, nhq, d = q.shape
    sk = k.shape[1]
    nhkv = k.shape[2]
    if out is None:
        out = torch.empty_like(q)
    elif out.stride(-1) != 1:
        out = out.contiguous()
    if softmax_scale is None or softmax_scale == 0.0:
        softmax_scale = 1.0 / math.sqrt(float(d))
    lse = torch.empty((b, nhq, sq), dtype=torch.float32, device=q.device)
    al_ptr, al_bs = _alibi_ptr_and_stride(alibi_slopes)
    dt = _torch_dtype_code(torch, q.dtype)
    rc = get_amda_cublas_lib().amdaWheelFlashAttnFwd(
        _ptr(q), _ptr(k), _ptr(v), _ptr(out), _ptr(lse), al_ptr,
        int(b), int(sq), int(sk), int(nhq), int(nhkv), int(d),
        int(q.stride(0)), int(q.stride(1)), int(q.stride(2)),
        int(k.stride(0)), int(k.stride(1)), int(k.stride(2)),
        int(v.stride(0)), int(v.stride(1)), int(v.stride(2)),
        int(out.stride(0)), int(out.stride(1)), int(out.stride(2)),
        int(al_bs), float(softmax_scale), 1 if is_causal else 0,
        int(window_size_left), int(window_size_right), float(softcap or 0.0),
        int(dt), _stream_ptr(torch, q),
    )
    _check_status(rc, "flash_attn_2_cuda.fwd")
    s_dmask = torch.empty((0,), dtype=q.dtype, device=q.device)
    rng_state = torch.zeros((2,), dtype=torch.int64, device=q.device)
    return [out, lse, s_dmask, rng_state]


def flash_attn_varlen_fwd(*args, **kwargs):
    import torch
    if len(args) == 19 and not kwargs:
        (
            q, k, v, out, cu_seqlens_q, cu_seqlens_k, seqused_k, alibi_slopes,
            max_seqlen_q, max_seqlen_k, p_dropout, softmax_scale, zero_tensors,
            is_causal, window_size_left, window_size_right, softcap, return_softmax, gen_
        ) = args
        leftpad_k = None
        block_table = None
    else:
        names = [
            "q", "k", "v", "out", "cu_seqlens_q", "cu_seqlens_k", "seqused_k",
            "leftpad_k", "block_table", "alibi_slopes", "max_seqlen_q", "max_seqlen_k",
            "p_dropout", "softmax_scale", "zero_tensors", "is_causal",
            "window_size_left", "window_size_right", "softcap", "return_softmax", "gen_"
        ]
        bound = {
            "out": None, "seqused_k": None, "leftpad_k": None, "block_table": None,
            "alibi_slopes": None, "max_seqlen_q": 0, "max_seqlen_k": 0, "p_dropout": 0.0,
            "softmax_scale": None, "zero_tensors": False, "is_causal": False,
            "window_size_left": -1, "window_size_right": -1, "softcap": 0.0,
            "return_softmax": False, "gen_": None,
        }
        for k_name, val in zip(names, args):
            bound[k_name] = val
        bound.update(kwargs)
        q, k, v, out = bound["q"], bound["k"], bound["v"], bound["out"]
        cu_seqlens_q, cu_seqlens_k = bound["cu_seqlens_q"], bound["cu_seqlens_k"]
        seqused_k, leftpad_k, block_table = bound["seqused_k"], bound["leftpad_k"], bound["block_table"]
        alibi_slopes = bound["alibi_slopes"]
        max_seqlen_q = bound["max_seqlen_q"]
        softmax_scale = bound["softmax_scale"]
        zero_tensors = bound["zero_tensors"]
        is_causal = bound["is_causal"]
        window_size_left, window_size_right = bound["window_size_left"], bound["window_size_right"]
        softcap = bound["softcap"]

    q = _ensure_last_dim_contiguous(q)
    k = _ensure_last_dim_contiguous(k)
    v = _ensure_last_dim_contiguous(v)
    cu_q = cu_seqlens_q.to(torch.int32).contiguous()
    cu_k = cu_seqlens_k.to(torch.int32).contiguous() if cu_seqlens_k is not None else None
    su_k = seqused_k.to(torch.int32).contiguous() if seqused_k is not None else None
    lp_k = leftpad_k.to(torch.int32).contiguous() if leftpad_k is not None else None
    bt = block_table.to(torch.int32).contiguous() if block_table is not None else None

    total_q, nhq, d = q.shape
    b = cu_q.numel() - 1
    if out is None:
        out = torch.zeros_like(q) if zero_tensors else torch.empty_like(q)
    elif zero_tensors:
        out.zero_()
    if softmax_scale is None or softmax_scale == 0.0:
        softmax_scale = 1.0 / math.sqrt(float(d))

    if bt is not None:
        page_bs = k.shape[1]
        nhkv = k.shape[2]
        max_bps = bt.shape[1]
        ks0, ks1, ks2 = k.stride(0), k.stride(1), k.stride(2)
        vs0, vs1, vs2 = v.stride(0), v.stride(1), v.stride(2)
    else:
        page_bs = 1
        nhkv = k.shape[1]
        max_bps = 0
        ks0, ks1, ks2 = 0, k.stride(0), k.stride(1)
        vs0, vs1, vs2 = 0, v.stride(0), v.stride(1)

    lse = torch.empty((nhq, total_q), dtype=torch.float32, device=q.device)
    al_ptr, al_bs = _alibi_ptr_and_stride(alibi_slopes)
    dt = _torch_dtype_code(torch, q.dtype)
    rc = get_amda_cublas_lib().amdaWheelFlashAttnVarlenFwd(
        _ptr(q), _ptr(k), _ptr(v), _ptr(out), _ptr(lse),
        _ptr(cu_q), _ptr(cu_k), _ptr(su_k), _ptr(lp_k), _ptr(bt), al_ptr,
        int(b), int(total_q), int(max_seqlen_q), int(nhq), int(nhkv), int(d),
        int(page_bs), int(max_bps),
        int(q.stride(0)), int(q.stride(1)),
        int(ks0), int(ks1), int(ks2),
        int(vs0), int(vs1), int(vs2),
        int(out.stride(0)), int(out.stride(1)),
        int(al_bs), float(softmax_scale), 1 if is_causal else 0,
        int(window_size_left), int(window_size_right), float(softcap or 0.0),
        int(dt), _stream_ptr(torch, q),
    )
    _check_status(rc, "flash_attn_2_cuda.varlen_fwd")
    s_dmask = torch.empty((0,), dtype=q.dtype, device=q.device)
    rng_state = torch.zeros((2,), dtype=torch.int64, device=q.device)
    return [out, lse, s_dmask, rng_state]


def flash_attn_fwd_kvcache(
    q, kcache, vcache, k=None, v=None, seqlens_k=None, rotary_cos=None, rotary_sin=None,
    cache_batch_idx=None, cache_leftpad=None, block_table=None, alibi_slopes=None,
    out=None, softmax_scale=None, is_causal=False, window_size_left=-1, window_size_right=-1,
    softcap=0.0, is_rotary_interleaved=True, num_splits=0
):
    import torch
    q = _ensure_last_dim_contiguous(q)
    b, sq, nhq, d = q.shape
    if out is None:
        out = torch.empty_like(q)
    if softmax_scale is None or softmax_scale == 0.0:
        softmax_scale = 1.0 / math.sqrt(float(d))

    sk_tensor = None
    sk_const = kcache.shape[1]
    if isinstance(seqlens_k, int):
        sk_const = int(seqlens_k)
    elif seqlens_k is not None:
        sk_tensor = seqlens_k.to(torch.int32).contiguous()

    if rotary_cos is not None and rotary_sin is not None:
        cos_Sin = torch.cat([rotary_cos, rotary_sin], dim=-1).to(q.dtype).contiguous()
        pos_base = sk_tensor.to(torch.int64) if sk_tensor is not None else torch.full(
            (b,), sk_const, dtype=torch.int64, device=q.device
        )
        q_work = q.clone()
        k_work = k.clone() if k is not None else None
        for step in range(sq):
            pos_s = (pos_base + step).contiguous()
            vllm_rotary_embedding(pos_s, q_work[:, step], None, d, cos_Sin, not is_rotary_interleaved)
        if k_work is not None:
            for step in range(k_work.shape[1]):
                pos_s = (pos_base + step).contiguous()
                vllm_rotary_embedding(
                    pos_s, k_work[:, step], None, d, cos_Sin, not is_rotary_interleaved
                )
        q = q_work
        k = k_work

    k_new = _ensure_last_dim_contiguous(k) if k is not None else None
    v_new = _ensure_last_dim_contiguous(v) if v is not None else None
    snew = k_new.shape[1] if k_new is not None else 0

    cbi = cache_batch_idx.to(torch.int32).contiguous() if cache_batch_idx is not None else None
    clp = cache_leftpad.to(torch.int32).contiguous() if cache_leftpad is not None else None
    bt = block_table.to(torch.int32).contiguous() if block_table is not None else None

    page_bs = kcache.shape[1] if bt is not None else 1
    max_bps = bt.shape[1] if bt is not None else 0
    nhkv = kcache.shape[2]
    sk_cache = kcache.shape[1]

    lse = torch.empty((b, nhq, sq), dtype=torch.float32, device=q.device)
    al_ptr, al_bs = _alibi_ptr_and_stride(alibi_slopes)
    dt = _torch_dtype_code(torch, q.dtype)
    kn_sb, kn_ss, kn_sh = (k_new.stride(0), k_new.stride(1), k_new.stride(2)) if k_new is not None else (0, 0, 0)
    vn_sb, vn_ss, vn_sh = (v_new.stride(0), v_new.stride(1), v_new.stride(2)) if v_new is not None else (0, 0, 0)

    rc = get_amda_cublas_lib().amdaWheelFlashAttnKvcacheFwd(
        _ptr(q), _ptr(kcache), _ptr(vcache), _ptr(k_new), _ptr(v_new),
        _ptr(sk_tensor), _ptr(cbi), _ptr(clp), _ptr(bt), al_ptr,
        _ptr(out), _ptr(lse),
        int(b), int(sq), int(sk_cache), int(snew), int(sk_const),
        int(nhq), int(nhkv), int(d), int(page_bs), int(max_bps),
        int(q.stride(0)), int(q.stride(1)), int(q.stride(2)),
        int(kcache.stride(0)), int(kcache.stride(1)), int(kcache.stride(2)),
        int(vcache.stride(0)), int(vcache.stride(1)), int(vcache.stride(2)),
        int(kn_sb), int(kn_ss), int(kn_sh),
        int(vn_sb), int(vn_ss), int(vn_sh),
        int(out.stride(0)), int(out.stride(1)), int(out.stride(2)),
        int(al_bs), float(softmax_scale), 1 if is_causal else 0,
        int(window_size_left), int(window_size_right), float(softcap or 0.0),
        int(dt), _stream_ptr(torch, q),
    )
    _check_status(rc, "flash_attn_2_cuda.fwd_kvcache")
    return [out, lse]


def _alibi_math_bwd_fallback(
    dout, q, k, v, alibi_slopes, softmax_scale, is_causal, wl, wr, softcap
):
    import torch
    b, sq, nhq, d = q.shape
    sk = k.shape[1]
    nhkv = k.shape[2]
    gqa = nhq // nhkv
    with torch.enable_grad():
        qf = q.detach().to(torch.float32).requires_grad_(True)
        kf = k.detach().to(torch.float32).requires_grad_(True)
        vf = v.detach().to(torch.float32).requires_grad_(True)
        ke = kf.repeat_interleave(gqa, dim=2) if gqa > 1 else kf
        ve = vf.repeat_interleave(gqa, dim=2) if gqa > 1 else vf
        scores = torch.einsum("bshd,bthd->bhst", qf, ke) * float(softmax_scale)
        if softcap and softcap > 0.0:
            scores = float(softcap) * torch.tanh(scores / float(softcap))
        q_idx = torch.arange(sq, device=q.device).unsqueeze(1)
        k_idx = torch.arange(sk, device=q.device).unsqueeze(0)
        row_shift = sk - sq
        if alibi_slopes is not None:
            sl = alibi_slopes.to(torch.float32)
            sl_view = sl.view(1, nhq, 1, 1) if sl.ndim == 1 else sl.view(b, nhq, 1, 1)
            scores = scores - sl_view * (q_idx + row_shift - k_idx).abs().to(torch.float32)
        mask = torch.ones((sq, sk), dtype=torch.bool, device=q.device)
        if is_causal:
            mask = mask & (k_idx <= (q_idx + row_shift))
        if wl >= 0:
            mask = mask & (k_idx >= (q_idx + row_shift - wl))
        if wr >= 0:
            mask = mask & (k_idx <= (q_idx + row_shift + wr))
        scores = scores.masked_fill(~mask.view(1, 1, sq, sk), float("-inf"))
        probs = torch.softmax(scores, dim=-1).nan_to_num(0.0)
        out_ref = torch.einsum("bhst,bthd->bshd", probs, ve)
        gq, gk, gv = torch.autograd.grad(out_ref, (qf, kf, vf), dout.to(torch.float32))
        d_sum = (dout.to(torch.float32) * out_ref).sum(dim=-1).permute(0, 2, 1).contiguous()
    return gq.to(q.dtype), gk.to(k.dtype), gv.to(v.dtype), d_sum


def flash_attn_bwd(*args, **kwargs):
    import torch
    names = [
        "dout", "q", "k", "v", "out", "softmax_lse", "dq", "dk", "dv",
        "alibi_slopes", "p_dropout", "softmax_scale", "is_causal",
        "window_size_left", "window_size_right", "softcap", "deterministic",
        "gen_", "rng_state",
    ]
    bound = {
        "dq": None, "dk": None, "dv": None, "alibi_slopes": None, "p_dropout": 0.0,
        "softmax_scale": None, "is_causal": False, "window_size_left": -1,
        "window_size_right": -1, "softcap": 0.0, "deterministic": False,
        "gen_": None, "rng_state": None,
    }
    for k_name, val in zip(names, args):
        bound[k_name] = val
    bound.update(kwargs)
    dout = _ensure_last_dim_contiguous(bound["dout"])
    q = _ensure_last_dim_contiguous(bound["q"])
    k = _ensure_last_dim_contiguous(bound["k"])
    v = _ensure_last_dim_contiguous(bound["v"])
    out = _ensure_last_dim_contiguous(bound["out"])
    lse = bound["softmax_lse"].to(torch.float32).contiguous()
    dq, dk, dv = bound["dq"], bound["dk"], bound["dv"]
    alibi_slopes = bound["alibi_slopes"]
    softmax_scale = bound["softmax_scale"]
    is_causal = bool(bound["is_causal"])
    wl = int(bound["window_size_left"])
    wr = int(bound["window_size_right"])
    softcap = float(bound["softcap"] or 0.0)

    b, sq, nhq, d = q.shape
    sk = k.shape[1]
    nhkv = k.shape[2]
    if softmax_scale is None or softmax_scale == 0.0:
        softmax_scale = 1.0 / math.sqrt(float(d))

    if alibi_slopes is not None:
        gq, gk, gv, d_sum = _alibi_math_bwd_fallback(
            dout, q, k, v, alibi_slopes, softmax_scale, is_causal, wl, wr, softcap
        )
        if dq is not None:
            dq.copy_(gq)
        else:
            dq = gq
        if dk is not None:
            dk.copy_(gk)
        else:
            dk = gk
        if dv is not None:
            dv.copy_(gv)
        else:
            dv = gv
        return [dq, dk, dv, d_sum]

    dq_w = dq if (dq is not None and dq.stride(-1) == 1) else torch.empty_like(q)
    dk_w = dk if (dk is not None and dk.stride(-1) == 1) else torch.empty_like(k)
    dv_w = dv if (dv is not None and dv.stride(-1) == 1) else torch.empty_like(v)
    softmax_d = torch.empty((b, nhq, sq), dtype=torch.float32, device=q.device)
    dt = _torch_dtype_code(torch, q.dtype)
    rc = get_amda_cublas_lib().amdaWheelFlashAttnBwd(
        _ptr(dout), _ptr(q), _ptr(k), _ptr(v), _ptr(out), _ptr(lse),
        _ptr(dq_w), _ptr(dk_w), _ptr(dv_w), _ptr(softmax_d), 0,
        int(b), int(sq), int(sk), int(nhq), int(nhkv), int(d),
        int(dout.stride(0)), int(dout.stride(1)), int(dout.stride(2)),
        int(q.stride(0)), int(q.stride(1)), int(q.stride(2)),
        int(k.stride(0)), int(k.stride(1)), int(k.stride(2)),
        int(v.stride(0)), int(v.stride(1)), int(v.stride(2)),
        int(out.stride(0)), int(out.stride(1)), int(out.stride(2)),
        int(dq_w.stride(0)), int(dq_w.stride(1)), int(dq_w.stride(2)),
        int(dk_w.stride(0)), int(dk_w.stride(1)), int(dk_w.stride(2)),
        int(dv_w.stride(0)), int(dv_w.stride(1)), int(dv_w.stride(2)),
        float(softmax_scale), 1 if is_causal else 0, int(wl), int(wr), float(softcap),
        int(dt), _stream_ptr(torch, q),
    )
    _check_status(rc, "flash_attn_2_cuda.bwd")
    if dq is not None and dq_w is not dq:
        dq.copy_(dq_w)
    else:
        dq = dq_w
    if dk is not None and dk_w is not dk:
        dk.copy_(dk_w)
    else:
        dk = dk_w
    if dv is not None and dv_w is not dv:
        dv.copy_(dv_w)
    else:
        dv = dv_w
    return [dq, dk, dv, softmax_d]


def flash_attn_varlen_bwd(*args, **kwargs):
    import torch
    names = [
        "dout", "q", "k", "v", "out", "softmax_lse", "dq", "dk", "dv",
        "cu_seqlens_q", "cu_seqlens_k", "alibi_slopes", "max_seqlen_q", "max_seqlen_k",
        "p_dropout", "softmax_scale", "zero_tensors", "is_causal",
        "window_size_left", "window_size_right", "softcap", "deterministic",
        "gen_", "rng_state",
    ]
    bound = {
        "dq": None, "dk": None, "dv": None, "alibi_slopes": None, "max_seqlen_q": 0,
        "max_seqlen_k": 0, "p_dropout": 0.0, "softmax_scale": None, "zero_tensors": False,
        "is_causal": False, "window_size_left": -1, "window_size_right": -1,
        "softcap": 0.0, "deterministic": False, "gen_": None, "rng_state": None,
    }
    for k_name, val in zip(names, args):
        bound[k_name] = val
    bound.update(kwargs)
    dout = _ensure_last_dim_contiguous(bound["dout"])
    q = _ensure_last_dim_contiguous(bound["q"])
    k = _ensure_last_dim_contiguous(bound["k"])
    v = _ensure_last_dim_contiguous(bound["v"])
    out = _ensure_last_dim_contiguous(bound["out"])
    lse = bound["softmax_lse"].to(torch.float32).contiguous()
    cu_q = bound["cu_seqlens_q"].to(torch.int32).contiguous()
    cu_k = bound["cu_seqlens_k"].to(torch.int32).contiguous()
    dq, dk, dv = bound["dq"], bound["dk"], bound["dv"]
    max_seqlen_q = int(bound["max_seqlen_q"])
    max_seqlen_k = int(bound["max_seqlen_k"])
    softmax_scale = bound["softmax_scale"]
    zero_tensors = bool(bound["zero_tensors"])
    is_causal = bool(bound["is_causal"])
    wl = int(bound["window_size_left"])
    wr = int(bound["window_size_right"])
    softcap = float(bound["softcap"] or 0.0)

    total_q, nhq, d = q.shape
    total_k, nhkv = k.shape[0], k.shape[1]
    b = cu_q.numel() - 1
    if softmax_scale is None or softmax_scale == 0.0:
        softmax_scale = 1.0 / math.sqrt(float(d))

    if dq is None:
        dq_w = torch.zeros_like(q) if zero_tensors else torch.empty_like(q)
    elif dq.stride(-1) == 1:
        dq_w = dq
        if zero_tensors:
            dq_w.zero_()
    else:
        dq_w = torch.zeros_like(q) if zero_tensors else torch.empty_like(q)

    if dk is None:
        dk_w = torch.zeros_like(k) if zero_tensors else torch.empty_like(k)
    elif dk.stride(-1) == 1:
        dk_w = dk
        if zero_tensors:
            dk_w.zero_()
    else:
        dk_w = torch.zeros_like(k) if zero_tensors else torch.empty_like(k)

    if dv is None:
        dv_w = torch.zeros_like(v) if zero_tensors else torch.empty_like(v)
    elif dv.stride(-1) == 1:
        dv_w = dv
        if zero_tensors:
            dv_w.zero_()
    else:
        dv_w = torch.zeros_like(v) if zero_tensors else torch.empty_like(v)

    softmax_d = torch.empty((nhq, total_q), dtype=torch.float32, device=q.device)
    dt = _torch_dtype_code(torch, q.dtype)
    rc = get_amda_cublas_lib().amdaWheelFlashAttnVarlenBwd(
        _ptr(dout), _ptr(q), _ptr(k), _ptr(v), _ptr(out), _ptr(lse),
        _ptr(dq_w), _ptr(dk_w), _ptr(dv_w), _ptr(cu_q), _ptr(cu_k),
        _ptr(softmax_d), 0,
        int(b), int(total_q), int(total_k), int(max_seqlen_q), int(max_seqlen_k),
        int(nhq), int(nhkv), int(d),
        int(dout.stride(0)), int(dout.stride(1)),
        int(q.stride(0)), int(q.stride(1)),
        int(k.stride(0)), int(k.stride(1)),
        int(v.stride(0)), int(v.stride(1)),
        int(out.stride(0)), int(out.stride(1)),
        int(dq_w.stride(0)), int(dq_w.stride(1)),
        int(dk_w.stride(0)), int(dk_w.stride(1)),
        int(dv_w.stride(0)), int(dv_w.stride(1)),
        float(softmax_scale), 1 if zero_tensors else 0, 1 if is_causal else 0,
        int(wl), int(wr), float(softcap), int(dt), _stream_ptr(torch, q),
    )
    _check_status(rc, "flash_attn_2_cuda.varlen_bwd")
    if dq is not None and dq_w is not dq:
        dq.copy_(dq_w)
    else:
        dq = dq_w
    if dk is not None and dk_w is not dk:
        dk.copy_(dk_w)
    else:
        dk = dk_w
    if dv is not None and dv_w is not dv:
        dv.copy_(dv_w)
    else:
        dv = dv_w
    return [dq, dk, dv, softmax_d]


def fa3_flash_attn_func(
    q, k, v, softmax_scale=None, causal=False, qv=None, q_descale=None, k_descale=None, v_descale=None,
    window_size=(-1, -1), softcap=0.0, num_splits=1, pack_gqa=None, deterministic=False, sm_margin=0,
    return_attn_probs=False, alibi_slopes=None, dropout_p=0.0
):
    import torch
    wl, wr = window_size if window_size is not None else (-1, -1)
    need_grad = getattr(torch, "is_grad_enabled", lambda: False)() and (
        getattr(q, "requires_grad", False)
        or getattr(k, "requires_grad", False)
        or getattr(v, "requires_grad", False)
    )
    autograd_mod = getattr(torch, "autograd", None)
    base_fn = getattr(autograd_mod, "Function", None) if autograd_mod is not None else None
    if need_grad and base_fn is not None:
        class _FaFunc(base_fn):
            @staticmethod
            def forward(ctx, q_t, k_t, v_t):
                out_t, lse_t, _, _ = flash_attn_fwd(
                    q_t, k_t, v_t, alibi_slopes=alibi_slopes, p_dropout=dropout_p,
                    softmax_scale=softmax_scale, is_causal=causal,
                    window_size_left=wl, window_size_right=wr, softcap=softcap,
                )
                ctx.save_for_backward(q_t, k_t, v_t, out_t, lse_t)
                return (out_t, lse_t) if return_attn_probs else out_t

            @staticmethod
            def backward(ctx, *grads):
                grad_out = grads[0]
                q_t, k_t, v_t, out_t, lse_t = ctx.saved_tensors
                dq_t, dk_t, dv_t, _ = flash_attn_bwd(
                    grad_out, q_t, k_t, v_t, out_t, lse_t, None, None, None,
                    alibi_slopes, dropout_p, softmax_scale, causal,
                    wl, wr, softcap, deterministic, None, None,
                )
                return dq_t, dk_t, dv_t

        return _FaFunc.apply(q, k, v)

    out, lse, _, _ = flash_attn_fwd(
        q, k, v, alibi_slopes=alibi_slopes, p_dropout=dropout_p, softmax_scale=softmax_scale,
        is_causal=causal, window_size_left=wl, window_size_right=wr, softcap=softcap,
    )
    return (out, lse) if return_attn_probs else out


def fa3_flash_attn_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0,
    alibi_slopes=None, deterministic=False, return_attn_probs=False, block_table=None,
    leftpad_k=None, seqused_q=None, seqused_k=None, **kwargs
):
    import torch
    wl, wr = window_size if window_size is not None else (-1, -1)
    need_grad = getattr(torch, "is_grad_enabled", lambda: False)() and (
        getattr(q, "requires_grad", False)
        or getattr(k, "requires_grad", False)
        or getattr(v, "requires_grad", False)
    )
    autograd_mod = getattr(torch, "autograd", None)
    base_fn = getattr(autograd_mod, "Function", None) if autograd_mod is not None else None
    if need_grad and base_fn is not None and block_table is None:
        class _FaVarlenFunc(base_fn):
            @staticmethod
            def forward(ctx, q_t, k_t, v_t):
                out_t, lse_t, _, _ = flash_attn_varlen_fwd(
                    q=q_t, k=k_t, v=v_t, out=kwargs.get("out"),
                    cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                    seqused_k=seqused_k, leftpad_k=leftpad_k, block_table=None,
                    alibi_slopes=alibi_slopes, max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
                    p_dropout=dropout_p, softmax_scale=softmax_scale, is_causal=causal,
                    window_size_left=wl, window_size_right=wr, softcap=softcap,
                )
                ctx.save_for_backward(q_t, k_t, v_t, out_t, lse_t)
                return (out_t, lse_t) if return_attn_probs else out_t

            @staticmethod
            def backward(ctx, *grads):
                grad_out = grads[0]
                q_t, k_t, v_t, out_t, lse_t = ctx.saved_tensors
                dq_t, dk_t, dv_t, _ = flash_attn_varlen_bwd(
                    grad_out, q_t, k_t, v_t, out_t, lse_t, None, None, None,
                    cu_seqlens_q, cu_seqlens_k, alibi_slopes,
                    max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale,
                    False, causal, wl, wr, softcap, deterministic, None, None,
                )
                return dq_t, dk_t, dv_t

        return _FaVarlenFunc.apply(q, k, v)

    out, lse, _, _ = flash_attn_varlen_fwd(
        q=q, k=k, v=v, out=kwargs.get("out"),
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        seqused_k=seqused_k, leftpad_k=leftpad_k, block_table=block_table,
        alibi_slopes=alibi_slopes, max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
        p_dropout=dropout_p, softmax_scale=softmax_scale, is_causal=causal,
        window_size_left=wl, window_size_right=wr, softcap=softcap,
    )
    return (out, lse) if return_attn_probs else out


def fa3_flash_attn_with_kvcache(
    q, k_cache, v_cache, k=None, v=None, rotary_cos=None, rotary_sin=None,
    cache_seqlens=None, cache_batch_idx=None, cache_leftpad=None, block_table=None,
    alibi_slopes=None, out=None, softmax_scale=None, causal=False, window_size=(-1, -1),
    softcap=0.0, rotary_interleaved=True, num_splits=0, return_softmax_lse=False, **kwargs
):
    wl, wr = window_size if window_size is not None else (-1, -1)
    out_t, lse = flash_attn_fwd_kvcache(
        q, k_cache, v_cache, k=k, v=v, seqlens_k=cache_seqlens,
        rotary_cos=rotary_cos, rotary_sin=rotary_sin,
        cache_batch_idx=cache_batch_idx, cache_leftpad=cache_leftpad,
        block_table=block_table, alibi_slopes=alibi_slopes, out=out,
        softmax_scale=softmax_scale, is_causal=causal,
        window_size_left=wl, window_size_right=wr, softcap=softcap,
        is_rotary_interleaved=rotary_interleaved, num_splits=num_splits,
    )
    return (out_t, lse) if return_softmax_lse else out_t


def _make_xformers_fmha_forward(orig_fn=None):
    def _amda_memory_efficient_attention_forward(
        query, key, value, attn_bias=None, p=0.0, scale=None, *, op=None
    ):
        import torch
        if (
            p != 0.0
            or not (getattr(query, "is_cuda", False) and getattr(key, "is_cuda", False) and getattr(value, "is_cuda", False))
            or query.dtype not in (torch.float16, torch.bfloat16)
            or key.dtype != query.dtype
            or value.dtype != query.dtype
            or query.shape[-1] != value.shape[-1]
            or query.shape[-1] > 256
        ):
            if orig_fn is not None:
                return orig_fn(query, key, value, attn_bias=attn_bias, p=p, scale=scale, op=op)
            raise NotImplementedError("xformers.ops.fmha fallback unavailable for requested inputs")

        orig_shape = query.shape
        if query.ndim == 3:
            q4 = query.unsqueeze(2)
            k4 = key.unsqueeze(2)
            v4 = value.unsqueeze(2)
        elif query.ndim == 5:
            b0, sq0, g0, h0, d0 = query.shape
            q4 = query.reshape(b0, sq0, g0 * h0, d0)
            k4 = key.reshape(key.shape[0], key.shape[1], key.shape[2] * key.shape[3], key.shape[4])
            v4 = value.reshape(value.shape[0], value.shape[1], value.shape[2] * value.shape[3], value.shape[4])
        else:
            q4, k4, v4 = query, key, value

        is_causal = False
        wl, wr = -1, -1
        if attn_bias is not None:
            bname = type(attn_bias).__name__
            if bname == "LowerTriangularFromBottomRightMask":
                is_causal = True
            elif bname == "LowerTriangularMask" and q4.shape[1] == k4.shape[1]:
                is_causal = True
            elif bname == "LocalAttentionFromBottomRightMask":
                wl = int(getattr(attn_bias, "_window_left", getattr(attn_bias, "window_left", -1)))
                wr = int(getattr(attn_bias, "_window_right", getattr(attn_bias, "window_right", -1)))
            elif hasattr(attn_bias, "q_seqinfo") and hasattr(attn_bias, "k_seqinfo") and q4.shape[0] == 1:
                if "Causal" in bname:
                    is_causal = True
                if hasattr(attn_bias, "_window_size"):
                    ws = getattr(attn_bias, "_window_size", -1)
                    if ws and ws > 0:
                        wl, wr = int(ws - 1), 0
                q_info = attn_bias.q_seqinfo
                k_info = attn_bias.k_seqinfo
                out_v, _, _, _ = flash_attn_varlen_fwd(
                    q=q4.squeeze(0),
                    k=k4.squeeze(0),
                    v=v4.squeeze(0),
                    cu_seqlens_q=q_info.seqstart,
                    cu_seqlens_k=k_info.seqstart,
                    seqused_k=getattr(k_info, "seqlen", None),
                    max_seqlen_q=int(q_info.max_seqlen),
                    max_seqlen_k=int(k_info.max_seqlen),
                    softmax_scale=scale,
                    is_causal=is_causal,
                    window_size_left=wl,
                    window_size_right=wr,
                )
                return out_v.reshape(orig_shape)
            else:
                if orig_fn is not None:
                    return orig_fn(query, key, value, attn_bias=attn_bias, p=p, scale=scale, op=op)
                raise NotImplementedError(f"unsupported xformers attn_bias: {bname}")

        out4, _, _, _ = flash_attn_fwd(
            q4, k4, v4, softmax_scale=scale, is_causal=is_causal,
            window_size_left=wl, window_size_right=wr,
        )
        return out4.reshape(orig_shape)

    return _amda_memory_efficient_attention_forward


# ============================================================================
# 3. bitsandbytes (`bitsandbytes.functional` & `cextension`) clean-room operators
# ============================================================================

def bnb_dequantize_blockwise(
    A, quant_state=None, absmax=None, code=None, out=None, blocksize=4096, nested=False
):
    import torch
    if quant_state is not None:
        if isinstance(quant_state, (list, tuple)):
            absmax, shape, dtype, blocksize, compressed_stats, quant_type, _ = quant_state
            if compressed_stats is not None:
                offset, state2 = compressed_stats
                absmax = bnb_dequantize_blockwise(absmax, quant_state=state2) + offset
            return bnb_dequantize_4bit(
                A, absmax=absmax, out=out, blocksize=blocksize, quant_type=quant_type, shape=shape, dtype=dtype
            )
        if getattr(quant_state, "quant_type", None) in ("nf4", "fp4"):
            return bnb_dequantize_4bit(A, quant_state=quant_state, out=out)
        absmax = quant_state.absmax
        if getattr(quant_state, "nested", False):
            absmax = bnb_dequantize_blockwise(absmax, quant_state=quant_state.state2) + quant_state.offset
        code = quant_state.code
        blocksize = quant_state.blocksize
        out_dtype = getattr(quant_state, "dtype", torch.float32)
        shape = getattr(quant_state, "shape", A.shape)
    else:
        out_dtype = out.dtype if out is not None else torch.float32
        shape = A.shape

    a_c = A.contiguous()
    abs_c = absmax.to(torch.float32).contiguous()
    code_c = code.to(torch.float32).contiguous()
    if out is None:
        out = torch.empty(shape, dtype=out_dtype, device=A.device)
    dt = _torch_dtype_code(torch, out.dtype)
    rc = get_amda_cublas_lib().amdaBnbDequantizeBlockwise(
        _ptr(code_c), _ptr(a_c), _ptr(abs_c), _ptr(out),
        int(blocksize), int(out.numel()), _BNB_8BIT, int(dt), _stream_ptr(torch, a_c),
    )
    _check_status(rc, "bitsandbytes.dequantize_blockwise")
    return out


def bnb_dequantize_4bit(
    A, quant_state=None, absmax=None, out=None, blocksize=64, quant_type="fp4", shape=None, dtype=None
):
    import torch
    code_t = None
    if quant_state is not None:
        if isinstance(quant_state, (list, tuple)):
            return bnb_dequantize_blockwise(A, quant_state=quant_state, out=out)
        absmax = quant_state.absmax
        if getattr(quant_state, "nested", False):
            absmax = bnb_dequantize_blockwise(absmax, quant_state=quant_state.state2) + quant_state.offset
        blocksize = quant_state.blocksize
        quant_type = quant_state.quant_type
        shape = quant_state.shape
        dtype = quant_state.dtype
        if quant_type not in ("nf4", "fp4") and getattr(quant_state, "code", None) is not None:
            code_t = quant_state.code.to(torch.float32).contiguous()

    if dtype is None:
        dtype = out.dtype if out is not None else torch.float16
    a_c = A.contiguous()
    abs_c = absmax.to(torch.float32).contiguous()
    if shape is None:
        shape = (a_c.numel() * 2,)
    if out is None:
        out = torch.empty(shape, dtype=dtype, device=a_c.device)

    qmode = _BNB_NF4 if quant_type == "nf4" else _BNB_FP4
    dt = _torch_dtype_code(torch, out.dtype)
    rc = get_amda_cublas_lib().amdaBnbDequantizeBlockwise(
        _ptr(code_t), _ptr(a_c), _ptr(abs_c), _ptr(out),
        int(blocksize), int(out.numel()), int(qmode), int(dt), _stream_ptr(torch, a_c),
    )
    _check_status(rc, "bitsandbytes.dequantize_4bit")
    return out


def bnb_igemmlt(A, B, SA=None, SB=None, out=None, sout=None, dtype=None):
    import torch
    if dtype is None:
        dtype = torch.int32
    a_2d = A.reshape(-1, A.shape[-1]).contiguous()
    b_2d = B.reshape(-1, B.shape[-1]).contiguous()
    m, k = a_2d.shape
    n, kb = b_2d.shape
    if k != kb:
        raise ValueError(f"bitsandbytes.igemmlt K mismatch: {k} vs {kb}")
    out_shape = (*A.shape[:-1], n)
    if out is None:
        out = torch.empty(out_shape, dtype=torch.int32, device=A.device)
    rc = get_amda_cublas_lib().amdaBnbIgemmLt(
        int(m), int(n), int(k),
        _ptr(a_2d), _ptr(b_2d), _ptr(out),
        int(k), int(k), int(n), 1, _stream_ptr(torch, a_2d),
    )
    _check_status(rc, "bitsandbytes.igemmlt")
    if sout is not None:
        return out, sout
    return out


class _AmdaQuantState:
    def __init__(
        self, absmax, shape=None, code=None, blocksize=None, quant_type=None,
        dtype=None, offset=None, state2=None
    ):
        self.absmax = absmax
        self.shape = shape
        self.code = code
        self.blocksize = blocksize
        self.quant_type = quant_type
        self.dtype = dtype
        self.offset = offset
        self.state2 = state2
        self.nested = state2 is not None


_BNB_DYNAMIC_MAP_CACHE = {}
_BNB_4BIT_CODE_CACHE = {}
_BNB_NF4_LEVELS = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)
_BNB_FP4_LEVELS = (
    0.0, 0.0052083333, 0.16666667, 0.25, 0.33333334, 0.5, 0.6666667, 1.0,
    -0.0, -0.0052083333, -0.16666667, -0.25, -0.33333334, -0.5, -0.6666667, -1.0,
)


def _bnb_create_dynamic_map_vals(signed=True):
    vals = []
    non_sign_bits = 7 if signed else 8
    max_exp = 7
    for i in range(max_exp):
        frac_bits = non_sign_bits - i - 1 if i < max_exp - 1 else non_sign_bits - i - 1
        frac_bits = max(frac_bits, 0)
        n_frac = 1 << frac_bits
        base = 10.0 ** (-(i)) if False else (2.0 ** (-i))
        # Standard dynamic exponent-fraction grid in [0, 1]
        for j in range(n_frac):
            v = (2.0 ** (-(i + 1))) * (1.0 + (j / float(max(n_frac, 1))))
            vals.append(v)
            if signed:
                vals.append(-v)
    vals.append(0.0)
    vals.append(1.0)
    if signed:
        vals.append(-1.0)
    vals = sorted(set(vals))
    while len(vals) < 256:
        vals.append(0.0)
    vals = sorted(vals[:256])
    m = max(abs(x) for x in vals) or 1.0
    return [x / m for x in vals]


def _get_bnb_dynamic_code(torch_mod, device, bnb_func_mod=None):
    key = str(device)
    cached = _BNB_DYNAMIC_MAP_CACHE.get(key)
    if cached is not None:
        return cached
    if bnb_func_mod is not None and hasattr(bnb_func_mod, "create_dynamic_map"):
        code = bnb_func_mod.create_dynamic_map().to(device=device, dtype=torch_mod.float32).contiguous()
    elif hasattr(torch_mod, "tensor"):
        code = torch_mod.tensor(_bnb_create_dynamic_map_vals(True), dtype=torch_mod.float32, device=device).contiguous()
    else:
        code = torch_mod.empty((256,), dtype=torch_mod.float32, device=device)
    _BNB_DYNAMIC_MAP_CACHE[key] = code
    return code


def _get_bnb_4bit_code(torch_mod, device, quant_type):
    key = (str(device), quant_type)
    cached = _BNB_4BIT_CODE_CACHE.get(key)
    if cached is not None:
        return cached
    levels = _BNB_NF4_LEVELS if quant_type == "nf4" else _BNB_FP4_LEVELS
    if hasattr(torch_mod, "tensor"):
        code = torch_mod.tensor(levels, dtype=torch_mod.float32, device=device).contiguous()
    else:
        code = torch_mod.empty((16,), dtype=torch_mod.float32, device=device)
    _BNB_4BIT_CODE_CACHE[key] = code
    return code


def _make_bnb_quant_state(bnb_func_mod, **kw):
    qs_cls = getattr(bnb_func_mod, "QuantState", None) if bnb_func_mod is not None else None
    if qs_cls is not None:
        try:
            return qs_cls(**kw)
        except Exception:
            pass
    return _AmdaQuantState(**kw)


def bnb_quantize_blockwise(A, code=None, absmax=None, out=None, blocksize=4096, nested=False):
    import torch
    bnb_fn = sys.modules.get("bitsandbytes.functional")
    a_c = A.contiguous()
    n = int(a_c.numel())
    blocks = (n + int(blocksize) - 1) // int(blocksize)
    if code is None:
        code_c = _get_bnb_dynamic_code(torch, a_c.device, bnb_fn)
    else:
        code_c = code.to(dtype=torch.float32, device=a_c.device).contiguous()
    if absmax is None:
        absmax = torch.empty((blocks,), dtype=torch.float32, device=a_c.device)
    if out is None:
        out = torch.empty(a_c.shape, dtype=torch.uint8, device=a_c.device)
    dt = _torch_dtype_code(torch, a_c.dtype)
    rc = get_amda_cublas_lib().amdaBnbQuantizeBlockwise(
        _ptr(code_c), _ptr(a_c), _ptr(absmax), _ptr(out),
        int(blocksize), int(n), _BNB_8BIT, int(dt), _stream_ptr(torch, a_c),
    )
    _check_status(rc, "bitsandbytes.quantize_blockwise")
    if nested:
        offset = absmax.mean()
        absmax_shifted = (absmax - offset).contiguous()
        qabsmax, state2 = bnb_quantize_blockwise(absmax_shifted, blocksize=256, nested=False)
        qs = _make_bnb_quant_state(
            bnb_fn, absmax=qabsmax, code=code_c, blocksize=int(blocksize),
            dtype=a_c.dtype, shape=a_c.shape, offset=offset, state2=state2,
        )
    else:
        qs = _make_bnb_quant_state(
            bnb_fn, absmax=absmax, code=code_c, blocksize=int(blocksize),
            dtype=a_c.dtype, shape=a_c.shape,
        )
    return out, qs


def bnb_quantize_4bit(
    A, absmax=None, out=None, blocksize=64, compress_statistics=False,
    quant_type="fp4", quant_storage=None
):
    import torch
    bnb_fn = sys.modules.get("bitsandbytes.functional")
    if blocksize is None:
        blocksize = 64
    if quant_storage is None:
        quant_storage = torch.uint8
    a_c = A.contiguous()
    n = int(a_c.numel())
    blocks = (n + int(blocksize) - 1) // int(blocksize)
    packed_bytes = (n + 1) // 2
    itemsize = getattr(quant_storage, "itemsize", 1)
    if absmax is None:
        absmax = torch.empty((blocks,), dtype=torch.float32, device=a_c.device)
    if out is None:
        out = torch.empty(((packed_bytes + itemsize - 1) // itemsize, 1), dtype=quant_storage, device=a_c.device)
    qmode = _BNB_NF4 if quant_type == "nf4" else _BNB_FP4
    dt = _torch_dtype_code(torch, a_c.dtype)
    rc = get_amda_cublas_lib().amdaBnbQuantizeBlockwise(
        ctypes.c_void_p(0), _ptr(a_c), _ptr(absmax), _ptr(out),
        int(blocksize), int(n), int(qmode), int(dt), _stream_ptr(torch, a_c),
    )
    _check_status(rc, "bitsandbytes.quantize_4bit")
    code_4 = _get_bnb_4bit_code(torch, a_c.device, quant_type)
    if compress_statistics:
        offset = absmax.mean()
        absmax_shifted = (absmax - offset).contiguous()
        qabsmax, state2 = bnb_quantize_blockwise(absmax_shifted, blocksize=256, nested=False)
        qs = _make_bnb_quant_state(
            bnb_fn, absmax=qabsmax, shape=a_c.shape, dtype=a_c.dtype,
            blocksize=int(blocksize), code=code_4, quant_type=quant_type,
            offset=offset, state2=state2,
        )
    else:
        qs = _make_bnb_quant_state(
            bnb_fn, absmax=absmax, shape=a_c.shape, dtype=a_c.dtype,
            blocksize=int(blocksize), code=code_4, quant_type=quant_type,
        )
    return out, qs


def bnb_optimizer_update_8bit_blockwise(
    optimizer_name, g, p, state1, state2, beta1, beta2, beta3, alpha, eps, step, lr,
    qmap1, qmap2, absmax1, absmax2, weight_decay=0.0, gnorm_scale=1.0, skip_zeros=False
):
    import torch
    if optimizer_name != "adam":
        raise NotImplementedError(f"AMDA bitsandbytes 8-bit optimizer supports 'adam' (AdamW8bit/PagedAdamW8bit), got {optimizer_name!r}")
    g_c = g.contiguous()
    dt = _torch_dtype_code(torch, g_c.dtype)
    lib = get_amda_cublas_lib()
    if hasattr(lib, "amdaBnbAdamW8bitBlockwise"):
        rc = lib.amdaBnbAdamW8bitBlockwise(
            _ptr(p), _ptr(g_c), _ptr(state1), _ptr(state2),
            float(beta1), float(beta2), float(beta3), float(alpha), float(eps),
            int(step), float(lr),
            _ptr(qmap1), _ptr(qmap2), _ptr(absmax1), _ptr(absmax2),
            float(weight_decay), float(gnorm_scale), 1 if skip_zeros else 0,
            int(g_c.numel()), int(dt), _stream_ptr(torch, g_c),
        )
        _check_status(rc, "bitsandbytes.optimizer_update_8bit_blockwise")
        return
    fn_name = {
        _DTYPE_F32: "cadam_8bit_blockwise_grad_fp32",
        _DTYPE_F16: "cadam_8bit_blockwise_grad_fp16",
        _DTYPE_BF16: "cadam_8bit_blockwise_grad_bf16",
    }[dt]
    getattr(lib, fn_name)(
        _ptr(p), _ptr(g_c), _ptr(state1), _ptr(state2),
        float(beta1), float(beta2), float(beta3), float(alpha), float(eps),
        int(step), float(lr),
        _ptr(qmap1), _ptr(qmap2), _ptr(absmax1), _ptr(absmax2),
        float(weight_decay), float(gnorm_scale), bool(skip_zeros), int(g_c.numel()),
    )


# ============================================================================
# Post-import patching & synthetic fallback loader
# ============================================================================

def _patch_flash_attn_2_cuda(mod):
    mod.fwd = flash_attn_fwd
    mod.bwd = flash_attn_bwd
    mod.varlen_fwd = flash_attn_varlen_fwd
    mod.varlen_bwd = flash_attn_varlen_bwd
    mod.fwd_kvcache = flash_attn_fwd_kvcache
    mod.__amda_shimmed__ = True
    _trace(f"patched {mod.__name__}.{{fwd, bwd, varlen_fwd, varlen_bwd, fwd_kvcache}}")
    return mod


def _patch_flash_attn_interface(mod):
    mod.flash_attn_func = fa3_flash_attn_func
    mod.flash_attn_varlen_func = fa3_flash_attn_varlen_func
    mod.flash_attn_with_kvcache = fa3_flash_attn_with_kvcache
    mod.__amda_shimmed__ = True
    _trace("patched flash_attn_interface.{flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache}")
    return mod


def _patch_xformers_fmha(mod):
    orig = getattr(mod, "memory_efficient_attention_forward", None)
    shimmed_fwd = _make_xformers_fmha_forward(orig)
    mod.memory_efficient_attention_forward = shimmed_fwd
    mod.__amda_shimmed__ = True
    xops = sys.modules.get("xformers.ops")
    if xops is not None and hasattr(xops, "memory_efficient_attention_forward"):
        xops.memory_efficient_attention_forward = shimmed_fwd
    _trace("patched xformers.ops.fmha.memory_efficient_attention_forward")
    return mod


class _OpPacketWrapper:
    def __init__(self, fn, name):
        self._fn = fn
        self.default = fn
        self.__name__ = name

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


_VLLM_C_OP_TABLE = {
    "rms_norm": vllm_rms_norm,
    "fused_add_rms_norm": vllm_fused_add_rms_norm,
    "rotary_embedding": vllm_rotary_embedding,
    "silu_and_mul": vllm_silu_and_mul,
    "gelu_and_mul": vllm_gelu_and_mul,
    "gelu_tanh_and_mul": vllm_gelu_tanh_and_mul,
    "reshape_and_cache_flash": vllm_reshape_and_cache_flash,
    "topk_softmax": vllm_topk_softmax,
    "moe_align_block_size": vllm_moe_align_block_size,
    "dynamic_scaled_fp8_quant": vllm_dynamic_scaled_fp8_quant,
    "dynamic_per_token_scaled_fp8_quant": vllm_dynamic_per_token_scaled_fp8_quant,
    "per_token_quant_fp8": vllm_dynamic_per_token_scaled_fp8_quant,
    "per_token_group_quant_fp8": vllm_per_token_group_quant_fp8,
    "cutlass_scaled_mm": vllm_cutlass_scaled_mm,
}

_SGL_KERNEL_OP_TABLE = {
    "rmsnorm": sgl_rmsnorm,
    "fused_add_rmsnorm": sgl_fused_add_rmsnorm,
    "silu_and_mul": sgl_silu_and_mul,
    "gelu_and_mul": sgl_gelu_and_mul,
    "gelu_tanh_and_mul": sgl_gelu_tanh_and_mul,
    "apply_rope_pos_ids_cos_sin_cache": sgl_apply_rope_pos_ids_cos_sin_cache,
    "apply_rope_with_cos_sin_cache_inplace": vllm_rotary_embedding,
    "rotary_embedding": vllm_rotary_embedding,
    "topk_softmax": vllm_topk_softmax,
    "sgl_per_token_group_quant_fp8": sgl_per_token_group_quant_fp8,
    "fp8_scaled_mm": sgl_fp8_scaled_mm,
    "bmm_fp8": sgl_bmm_fp8,
}


def _install_vllm_torch_ops(mod=None):
    if mod is not None:
        for op_name, fn in _VLLM_C_OP_TABLE.items():
            try:
                setattr(mod, op_name, fn)
            except Exception:
                pass
        mod.__amda_shimmed__ = True
    try:
        import torch
    except ImportError:
        return mod
    for ns_name in ("_C", "_moe_C"):
        ops_ns = getattr(torch.ops, ns_name, None)
        if ops_ns is None:
            continue
        for op_name, fn in _VLLM_C_OP_TABLE.items():
            try:
                setattr(ops_ns, op_name, _OpPacketWrapper(fn, op_name))
            except Exception:
                pass
    _trace("installed torch.ops.{_C, _moe_C} clean-room op shims")
    return mod


def _patch_vllm_custom_ops(mod):
    _install_vllm_torch_ops()
    for attr, fn in _VLLM_C_OP_TABLE.items():
        setattr(mod, attr, fn)
    mod.__amda_shimmed__ = True
    _trace("patched vllm._custom_ops")
    return mod


def _patch_sgl_kernel(mod):
    for attr, fn in _SGL_KERNEL_OP_TABLE.items():
        setattr(mod, attr, fn)
    try:
        import torch
        ops_ns = getattr(torch.ops, "sgl_kernel", None)
        if ops_ns is not None:
            for op_name, fn in _SGL_KERNEL_OP_TABLE.items():
                try:
                    setattr(ops_ns, op_name, _OpPacketWrapper(fn, op_name))
                except Exception:
                    pass
    except ImportError:
        pass
    mod.__amda_shimmed__ = True
    _trace(f"patched {mod.__name__} clean-room ops")
    return mod


def _patch_bitsandbytes_cext(mod):
    try:
        amda_lib = get_amda_cublas_lib()
    except Exception:
        return mod
    target = getattr(mod, "lib", None)
    if target is not None:
        syms = [
            "cget_col_row_stats",
            "cdequant_mm_int32_fp16",
            "cget_managed_ptr",
            "cprefetch",
            "cfill_fp32",
            "cfill_uint8",
        ]
        for _dt in ("fp16", "bf16", "fp32"):
            for _qt in ("", "_nf4", "_fp4"):
                syms.append(f"cdequantize_blockwise_{_dt}{_qt}")
                syms.append(f"cdequantize_blockwise_{_dt}{_qt}_i64")
                syms.append(f"cquantize_blockwise_{_dt}{_qt}")
            syms.append(f"cadam_8bit_blockwise_grad_{_dt}")
            syms.append(f"cadam32bit_grad_{_dt}")
            syms.append(f"cgemm_4bit_{_dt}")
            syms.append(f"cgemm_4bit_inference_naive_{_dt}")
        for sym in syms:
            if hasattr(amda_lib, sym):
                try:
                    setattr(target, sym, getattr(amda_lib, sym))
                except Exception:
                    pass
    try:
        mod.COMPILED_WITH_CUDA = True
    except Exception:
        pass
    mod.__amda_shimmed__ = True
    _trace("patched bitsandbytes.cextension C-ABI symbols (quant + dequant + AdamW8bit + Paged)")
    return mod


def _patch_bitsandbytes_functional(mod):
    mod.dequantize_blockwise = bnb_dequantize_blockwise
    mod.dequantize_4bit = bnb_dequantize_4bit
    mod.quantize_blockwise = bnb_quantize_blockwise
    mod.quantize_4bit = bnb_quantize_4bit
    mod.quantize_nf4 = lambda A, absmax=None, out=None, blocksize=64, compress_statistics=False, quant_storage=None: bnb_quantize_4bit(
        A, absmax=absmax, out=out, blocksize=blocksize,
        compress_statistics=compress_statistics, quant_type="nf4", quant_storage=quant_storage
    )
    mod.quantize_fp4 = lambda A, absmax=None, out=None, blocksize=64, compress_statistics=False, quant_storage=None: bnb_quantize_4bit(
        A, absmax=absmax, out=out, blocksize=blocksize,
        compress_statistics=compress_statistics, quant_type="fp4", quant_storage=quant_storage
    )
    mod.optimizer_update_8bit_blockwise = bnb_optimizer_update_8bit_blockwise
    mod.igemmlt = bnb_igemmlt
    if hasattr(mod, "dequantize_nf4"):
        mod.dequantize_nf4 = lambda A, quant_state=None, absmax=None, out=None, blocksize=64: bnb_dequantize_4bit(
            A, quant_state=quant_state, absmax=absmax, out=out, blocksize=blocksize, quant_type="nf4"
        )
    if hasattr(mod, "dequantize_fp4"):
        mod.dequantize_fp4 = lambda A, quant_state=None, absmax=None, out=None, blocksize=64: bnb_dequantize_4bit(
            A, quant_state=quant_state, absmax=absmax, out=out, blocksize=blocksize, quant_type="fp4"
        )
    mod.__amda_shimmed__ = True
    _trace("patched bitsandbytes.functional.{quantize_*, dequantize_*, optimizer_update_8bit_blockwise, igemmlt}")
    return mod


def _patch_bitsandbytes_cuda_ops(mod):
    try:
        amda_lib = get_amda_cublas_lib()
    except Exception:
        return mod
    lib_obj = getattr(mod, "lib", None)
    if lib_obj is not None:
        _patch_bitsandbytes_cext(types.SimpleNamespace(lib=lib_obj))
    s8 = getattr(mod, "str2optimizer8bit_blockwise", None)
    if isinstance(s8, dict) and all(
        hasattr(amda_lib, f"cadam_8bit_blockwise_grad_{d}") for d in ("fp32", "fp16", "bf16")
    ):
        s8["adam"] = (
            amda_lib.cadam_8bit_blockwise_grad_fp32,
            amda_lib.cadam_8bit_blockwise_grad_fp16,
            amda_lib.cadam_8bit_blockwise_grad_bf16,
        )
    s32 = getattr(mod, "str2optimizer32bit", None)
    if isinstance(s32, dict) and all(
        hasattr(amda_lib, f"cadam32bit_grad_{d}") for d in ("fp32", "fp16", "bf16")
    ):
        s32["adam"] = (
            amda_lib.cadam32bit_grad_fp32,
            amda_lib.cadam32bit_grad_fp16,
            amda_lib.cadam32bit_grad_bf16,
        )
    # Route M >= 5 QLoRA Linear4bit forward through dequantize_4bit + AMDA's native MFMA/WMMA cuBLAS GEMM
    if hasattr(mod, "_gemm_4bit_use_custom_cuda"):
        mod._gemm_4bit_use_custom_cuda = lambda *a, **kw: False
    mod.__amda_shimmed__ = True
    _trace("patched bitsandbytes.backends.cuda.ops")
    return mod


class _WrappingLoader(importlib.abc.Loader):
    def __init__(self, orig_loader, post_hook, fallback_factory=None):
        self._orig = orig_loader
        self._post = post_hook
        self._fallback = fallback_factory

    def create_module(self, spec):
        if self._orig is not None and hasattr(self._orig, "create_module"):
            try:
                return self._orig.create_module(spec)
            except ImportError:
                if self._fallback is not None:
                    return self._fallback(spec.name)
                raise
        return None

    def exec_module(self, module):
        if self._orig is not None:
            try:
                self._orig.exec_module(module)
            except ImportError:
                if self._fallback is None:
                    raise
        self._post(module)


class _AmdaWheelMetaFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._active = set()

    def find_spec(self, fullname, path, target=None):
        if fullname in self._active:
            return None

        hook = None
        fallback = False
        recover_installed_import_err = False
        if fullname in ("flash_attn_2_cuda", "flash_attn_3_cuda") and os.environ.get("AMDA_DISABLE_FLASH_ATTN_SHIM") != "1":
            hook = _patch_flash_attn_2_cuda
            fallback = True
        elif fullname in ("flash_attn_interface", "flash_attn.flash_attn_interface", "vllm.vllm_flash_attn", "vllm.vllm_flash_attn.flash_attn_interface") and os.environ.get("AMDA_DISABLE_FLASH_ATTN_SHIM") != "1":
            hook = _patch_flash_attn_interface
            fallback = True
        elif fullname in ("vllm._C", "vllm._moe_C", "vllm.vllm_flash_attn._vllm_fa2_C", "vllm.vllm_flash_attn._vllm_fa3_C") and os.environ.get("AMDA_DISABLE_VLLM_C_SHIM") != "1":
            hook = _install_vllm_torch_ops
            fallback = True
        elif fullname == "vllm._custom_ops" and os.environ.get("AMDA_DISABLE_VLLM_C_SHIM") != "1":
            hook = _patch_vllm_custom_ops
        elif fullname in ("sgl_kernel", "sgl_kernel.common_ops") and os.environ.get("AMDA_DISABLE_SGL_KERNEL_SHIM") != "1":
            hook = _patch_sgl_kernel
            fallback = True
        elif fullname == "xformers.ops.fmha" and os.environ.get("AMDA_DISABLE_XFORMERS_SHIM") != "1":
            hook = _patch_xformers_fmha
            recover_installed_import_err = True
        elif fullname == "bitsandbytes.cextension" and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
            hook = _patch_bitsandbytes_cext
        elif fullname == "bitsandbytes.functional" and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
            hook = _patch_bitsandbytes_functional
        elif fullname == "bitsandbytes.backends.cuda.ops" and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
            hook = _patch_bitsandbytes_cuda_ops
        elif fullname == "torch.nn.functional" and os.environ.get("AMDA_DISABLE_SDPA_SHIM") != "1":
            hook = _patch_torch_nn_functional

        if hook is None:
            return None

        self._active.add(fullname)
        try:
            orig_spec = importlib.util.find_spec(fullname)
        except Exception:
            orig_spec = None
        finally:
            self._active.discard(fullname)

        if orig_spec is not None and orig_spec.loader is not None:
            fb = (lambda name: types.ModuleType(name)) if (fallback or recover_installed_import_err) else None
            orig_spec.loader = _WrappingLoader(orig_spec.loader, hook, fb)
            return orig_spec

        if fallback:
            is_pkg = fullname == "sgl_kernel"
            loader = _WrappingLoader(None, hook, lambda name: types.ModuleType(name))
            spec = importlib.machinery.ModuleSpec(fullname, loader, is_package=is_pkg)
            if is_pkg:
                spec.submodule_search_locations = []
            return spec
        return None


def install():
    global _INSTALLED
    if _INSTALLED:
        return False
    if os.environ.get("AMDA_DISABLE_PYTHON_OP_SHIMS") == "1":
        return False
    _INSTALLED = True

    _configure_cuda_home()
    sys.meta_path.insert(0, _AmdaWheelMetaFinder())

    # Also patch any target modules that were already imported prior to `install()`.
    for fa_mod in ("flash_attn_2_cuda", "flash_attn_3_cuda"):
        if fa_mod in sys.modules and os.environ.get("AMDA_DISABLE_FLASH_ATTN_SHIM") != "1":
            _patch_flash_attn_2_cuda(sys.modules[fa_mod])
    for fa_iface in ("flash_attn_interface", "flash_attn.flash_attn_interface"):
        if fa_iface in sys.modules and os.environ.get("AMDA_DISABLE_FLASH_ATTN_SHIM") != "1":
            _patch_flash_attn_interface(sys.modules[fa_iface])
    for vc_mod in ("vllm._C", "vllm._moe_C"):
        if vc_mod in sys.modules and os.environ.get("AMDA_DISABLE_VLLM_C_SHIM") != "1":
            _install_vllm_torch_ops(sys.modules[vc_mod])
    if "vllm._custom_ops" in sys.modules and os.environ.get("AMDA_DISABLE_VLLM_C_SHIM") != "1":
        _patch_vllm_custom_ops(sys.modules["vllm._custom_ops"])
    for sgl_mod in ("sgl_kernel", "sgl_kernel.common_ops"):
        if sgl_mod in sys.modules and os.environ.get("AMDA_DISABLE_SGL_KERNEL_SHIM") != "1":
            _patch_sgl_kernel(sys.modules[sgl_mod])
    if "xformers.ops.fmha" in sys.modules and os.environ.get("AMDA_DISABLE_XFORMERS_SHIM") != "1":
        _patch_xformers_fmha(sys.modules["xformers.ops.fmha"])
    if "bitsandbytes.cextension" in sys.modules and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
        _patch_bitsandbytes_cext(sys.modules["bitsandbytes.cextension"])
    if "bitsandbytes.functional" in sys.modules and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
        _patch_bitsandbytes_functional(sys.modules["bitsandbytes.functional"])
    if "bitsandbytes.backends.cuda.ops" in sys.modules and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
        _patch_bitsandbytes_cuda_ops(sys.modules["bitsandbytes.backends.cuda.ops"])
    if "torch.nn.functional" in sys.modules and os.environ.get("AMDA_DISABLE_SDPA_SHIM") != "1":
        _patch_torch_nn_functional(sys.modules["torch.nn.functional"])
    return True
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn build_synthetic_sass_only_so(archs: &[u32]) -> Vec<u8> {
        let mut out = vec![0x7f, b'E', b'L', b'F', 2, 1, 1, 0];
        out.resize(64, 0);
        let mut entries = Vec::new();
        for &arch in archs {
            let payload = [0x7f, b'E', b'L', b'F', 2, 1, 1, 0];
            entries.extend_from_slice(&2u16.to_le_bytes());
            entries.extend_from_slice(&0x0101u16.to_le_bytes());
            entries.extend_from_slice(&64u32.to_le_bytes());
            entries.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            entries.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            entries.extend_from_slice(&0u32.to_le_bytes());
            entries.extend_from_slice(&0u32.to_le_bytes());
            entries.extend_from_slice(&arch.to_le_bytes());
            entries.extend_from_slice(&[0u8; 32]);
            entries.extend_from_slice(&payload);
        }
        out.extend_from_slice(&0xBA55_ED50u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&entries);
        out
    }

    #[test]
    fn m12_cuda_home_and_sgl_vllm_fa3_xformers_wheel_shims_validate_end_to_end() {
        let tmp = std::env::temp_dir().join(format!("amda_m12_ws_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let venv = tmp.join("venv");
        let sp = venv.join("lib/python3.12/site-packages");
        let amda_lib = tmp.join("amda/lib");
        let amda_bin_dir = tmp.join("amda/bin");
        fs::create_dir_all(sp.join("vllm")).unwrap();
        fs::create_dir_all(sp.join("sgl_kernel/sm90")).unwrap();
        fs::create_dir_all(sp.join("flash_attn_3")).unwrap();
        fs::create_dir_all(sp.join("xformers/ops/fmha")).unwrap();
        fs::create_dir_all(sp.join("bitsandbytes")).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();
        fs::create_dir_all(&amda_bin_dir).unwrap();

        fs::write(amda_lib.join("libamda_cuda.so"), b"amda_cuda").unwrap();
        fs::write(amda_lib.join("libamda_cublas.so"), b"amda_cublas").unwrap();
        fs::write(amda_lib.join("libamda_compat.so"), b"amda_compat").unwrap();
        let fake_amda_bin = amda_bin_dir.join("amda");
        fs::write(&fake_amda_bin, b"#!/bin/sh\nexit 0\n").unwrap();

        // Plant SASS-only extensions across all 5 shimmed PyPI wheel families
        fs::write(
            sp.join("flash_attn_3/flash_attn_3_cuda.abi3.so"),
            build_synthetic_sass_only_so(&[90]),
        )
        .unwrap();
        fs::write(
            sp.join("vllm/_C.abi3.so"),
            build_synthetic_sass_only_so(&[80, 89, 90]),
        )
        .unwrap();
        fs::write(
            sp.join("vllm/_moe_C.abi3.so"),
            build_synthetic_sass_only_so(&[80, 89, 90]),
        )
        .unwrap();
        fs::write(
            sp.join("sgl_kernel/sm90/common_ops.abi3.so"),
            build_synthetic_sass_only_so(&[90]),
        )
        .unwrap();
        fs::write(
            sp.join("xformers/_C_flashattention.so"),
            build_synthetic_sass_only_so(&[80, 90]),
        )
        .unwrap();
        fs::write(
            sp.join("bitsandbytes/libbitsandbytes_cuda128.so"),
            build_synthetic_sass_only_so(&[80, 89]),
        )
        .unwrap();

        // Plant stub Python packages for xformers so `import xformers.ops.fmha` tests post-import patching
        fs::write(sp.join("xformers/__init__.py"), "").unwrap();
        fs::write(sp.join("xformers/ops/__init__.py"), "").unwrap();
        fs::write(
            sp.join("xformers/ops/fmha/__init__.py"),
            "def memory_efficient_attention_forward(*a, **kw):\n    return 'orig_xformers'\n",
        )
        .unwrap();

        assert_eq!(
            infer_venv_root_from_site_packages(&sp),
            Some(venv.clone())
        );

        let detected = detect_wheel_extensions(&sp).expect("detect 5 wheel families");
        assert_eq!(detected.len(), 6);
        assert!(detected.iter().all(|d| d.has_stripped_ptx()));
        for fam in [
            WheelShimFamily::FlashAttn,
            WheelShimFamily::VllmC,
            WheelShimFamily::SglKernel,
            WheelShimFamily::Xformers,
            WheelShimFamily::BitsAndBytes,
        ] {
            assert!(
                detected.iter().any(|d| d.family == fam),
                "missing family {fam:?} in {detected:?}"
            );
        }

        // Materialize `<venv>/amda_cuda_home/`
        let ch_summary =
            install_amda_cuda_home(&venv, &amda_lib, Some(&fake_amda_bin), false, false)
                .expect("install amda_cuda_home");
        assert!(ch_summary.installed);
        let ch = &ch_summary.cuda_home_dir;
        assert!(ch.join("bin/nvcc").is_file());
        assert!(ch.join("bin/ptxas").is_file());
        assert!(ch.join("include/cuda_runtime.h").is_file());
        assert!(ch.join("include/cuda_fp16.h").is_file());
        assert!(ch.join("include/cuda_bf16.h").is_file());
        assert!(ch.join("include/cuda_fp8.h").is_file());
        assert!(ch.join("include/mma.h").is_file());
        assert!(ch.join("include/cooperative_groups.h").is_file());
        assert!(ch.join("include/cooperative_groups/memcpy_async.h").is_file());
        assert!(ch.join("include/nvToolsExt.h").is_file());
        assert!(ch.join("include/nvtx3/nvToolsExt.h").is_file());
        assert!(ch.join("include/curand_kernel.h").is_file());
        assert!(ch.join("lib64").is_dir());
        assert!(fs::symlink_metadata(ch.join("lib")).is_ok());
        assert!(fs::symlink_metadata(ch.join("lib64/libcudart.so")).is_ok());
        assert!(fs::symlink_metadata(ch.join("lib64/libcublas.so")).is_ok());
        assert!(fs::symlink_metadata(ch.join("lib64/stubs/libcuda.so")).is_ok());

        // Verify `bin/nvcc --version` outputs CUDA 12.8 banner and exits 0
        let nvcc_ver = Command::new(ch.join("bin/nvcc"))
            .arg("--version")
            .output()
            .expect("invoke amda_cuda_home/bin/nvcc --version");
        assert!(nvcc_ver.status.success());
        let ver_stdout = String::from_utf8_lossy(&nvcc_ver.stdout);
        assert!(
            ver_stdout.contains("release 12.8, V12.8.93"),
            "unexpected nvcc --version banner: {ver_stdout}"
        );

        let shim_sum =
            install_python_wheel_op_shims_with_cuda_home(&sp, &amda_lib, Some(ch), false, false)
                .expect("install wheel shims");
        assert!(shim_sum.hook_installed);
        let py_file = sp.join(WHEEL_SHIM_MODULE_FILENAME);
        assert!(py_file.is_file());

        // Validate generated Python syntax with `python3 -m py_compile` and test hooks + CUDA_HOME
        if Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            let pyc = Command::new("python3")
                .args(["-m", "py_compile"])
                .arg(&py_file)
                .output()
                .expect("python3 -m py_compile");
            assert!(
                pyc.status.success(),
                "py_compile failed:\n{}",
                String::from_utf8_lossy(&pyc.stderr)
            );

            let hook_chk = Command::new("python3")
                .env("PYTHONPATH", &sp)
                .env_remove("CUDA_HOME")
                .env_remove("AMDA_DISABLE_CUDA_HOME")
                .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
                .args([
                    "-c",
                    "import os, amda_wheel_shims as ws; \
                     assert ws.install() is True; \
                     assert os.environ.get('CUDA_HOME', '').endswith('amda_cuda_home'), os.environ.get('CUDA_HOME'); \
                     import sgl_kernel, flash_attn_interface, vllm._C, vllm._moe_C, xformers.ops.fmha as fmha; \
                     assert callable(sgl_kernel.rmsnorm) and callable(sgl_kernel.topk_softmax) and callable(sgl_kernel.bmm_fp8) and callable(sgl_kernel.sgl_per_token_group_quant_fp8); \
                     assert callable(vllm._C.gelu_and_mul) and callable(vllm._C.moe_align_block_size) and callable(vllm._C.cutlass_scaled_mm); \
                     assert callable(vllm._moe_C.topk_softmax); \
                     assert callable(flash_attn_interface.flash_attn_func) and callable(flash_attn_interface.flash_attn_varlen_func) and callable(flash_attn_interface.flash_attn_with_kvcache); \
                     assert getattr(fmha, '__amda_shimmed__', False) is True and callable(fmha.memory_efficient_attention_forward)",
                ])
                .output()
                .expect("python3 hook & CUDA_HOME check");
            assert!(
                hook_chk.status.success(),
                "python3 hook check failed:\n{}",
                String::from_utf8_lossy(&hook_chk.stderr)
            );

            // Verify AMDA_DISABLE_CUDA_HOME=1 opt-out and runtime invocation of all M12 Python wrappers
            let dispatch_chk = Command::new("python3")
                .env("PYTHONPATH", &sp)
                .env_remove("CUDA_HOME")
                .env("AMDA_DISABLE_CUDA_HOME", "1")
                .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
                .args([
                    "-c",
                    r#"
import os, sys, types, amda_wheel_shims as ws
assert ws.install() is True
assert "CUDA_HOME" not in os.environ

class FakeTensor:
    def __init__(self, shape, dtype="f16", strides=None):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = types.SimpleNamespace(index=0)
        self.is_cuda = True
        self.requires_grad = False
        if strides is None:
            st = [1] * max(self.ndim, 1)
            for i in range(self.ndim - 2, -1, -1):
                st[i] = st[i + 1] * max(self.shape[i + 1], 1)
            self._strides = tuple(st) if self.ndim > 0 else ()
        else:
            self._strides = tuple(strides)
    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n
    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]
    def is_contiguous(self):
        return True
    def contiguous(self):
        return self
    def to(self, dt):
        return FakeTensor(self.shape, dt, self._strides)
    def clone(self):
        return FakeTensor(self.shape, self.dtype, self._strides)
    def copy_(self, other):
        return self
    def zero_(self):
        return self
    def data_ptr(self):
        return 0x1000
    def view(self, *sh):
        return FakeTensor(sh, self.dtype)
    def reshape(self, *sh):
        if len(sh) == 1 and isinstance(sh[0], (tuple, list)):
            sh = sh[0]
        return FakeTensor(sh, self.dtype)
    def squeeze(self, d):
        sh = list(self.shape)
        sh.pop(d)
        return FakeTensor(sh, self.dtype)
    def unsqueeze(self, d):
        sh = list(self.shape)
        sh.insert(d, 1)
        return FakeTensor(sh, self.dtype)
    def t(self):
        return FakeTensor((self.shape[1], self.shape[0]), self.dtype, (1, self.shape[1]))

tmod = types.ModuleType("torch")
tmod.float16 = "f16"
tmod.bfloat16 = "bf16"
tmod.float32 = "f32"
tmod.uint8 = "u8"
tmod.float8_e4m3fn = "fp8_e4m3"
tmod.int32 = "i32"
tmod.int64 = "i64"
tmod.empty = lambda sh, dtype="f16", device=None: FakeTensor(sh if isinstance(sh, (tuple, list)) else (sh,), dtype)
tmod.empty_like = lambda t: FakeTensor(t.shape, t.dtype)
tmod.zeros = lambda sh, dtype="i64", device=None: FakeTensor(sh, dtype)
tmod.zeros_like = lambda t: FakeTensor(t.shape, t.dtype)
tmod.cuda = types.SimpleNamespace(current_stream=lambda dev=None: types.SimpleNamespace(cuda_stream=0x2000))
tmod.ops = types.SimpleNamespace(_C=types.SimpleNamespace(), _moe_C=types.SimpleNamespace(), sgl_kernel=types.SimpleNamespace())
sys.modules["torch"] = tmod

recorded = []
def mk_c(name, expected_nargs):
    def _fn(*args):
        assert len(args) == expected_nargs, f"{name} expected {expected_nargs} args, got {len(args)}"
        recorded.append(name)
        return 0
    return _fn

ws._AMDA_LIB = types.SimpleNamespace(
    amdaVllmRmsNorm=mk_c("rms", 10),
    amdaVllmFusedAddRmsNorm=mk_c("add_rms", 10),
    amdaVllmRotaryEmbedding=mk_c("rope", 19),
    amdaVllmSiluAndMul=mk_c("silu", 8),
    amda_wheel_gelu_and_mul=mk_c("gelu", 8),
    amda_wheel_gelu_tanh_and_mul=mk_c("gelu_tanh", 8),
    amda_wheel_topk_softmax=mk_c("topk", 9),
    amda_wheel_moe_align_block_size=mk_c("moe_align", 9),
    amda_wheel_per_token_quant_fp8=mk_c("pt_fp8", 10),
    amda_wheel_per_token_group_quant_fp8=mk_c("ptg_fp8", 13),
    amda_wheel_scaled_mm_fp8=mk_c("mm_fp8", 23),
    amdaWheelFlashAttnFwd=mk_c("fa_fwd", 32),
    amdaWheelFlashAttnBwd=mk_c("fa_bwd", 48),
    amdaWheelFlashAttnVarlenFwd=mk_c("fa_varlen", 37),
    amdaWheelFlashAttnVarlenBwd=mk_c("fa_varlen_bwd", 45),
    amdaWheelFlashAttnKvcacheFwd=mk_c("fa_kv", 48),
    amdaBnbQuantizeBlockwise=mk_c("bnb_q", 9),
    amdaBnbDequantizeBlockwise=mk_c("bnb_dq", 9),
    amdaBnbAdamW8bitBlockwise=mk_c("bnb_adam8", 21),
)

import sgl_kernel, flash_attn_interface, vllm._C as vc, xformers.ops.fmha as fmha

assert sgl_kernel.rmsnorm(FakeTensor((4, 16)), FakeTensor((16,))).shape == (4, 16)
sgl_kernel.fused_add_rmsnorm(FakeTensor((4, 16)), FakeTensor((4, 16)), FakeTensor((16,)))
assert sgl_kernel.silu_and_mul(FakeTensor((4, 32))).shape == (4, 16)
assert sgl_kernel.gelu_and_mul(FakeTensor((4, 32))).shape == (4, 16)
assert sgl_kernel.gelu_tanh_and_mul(FakeTensor((4, 32))).shape == (4, 16)
sgl_kernel.apply_rope_pos_ids_cos_sin_cache(FakeTensor((4, 2, 8)), FakeTensor((4, 1, 8)), FakeTensor((16, 8)), FakeTensor((4,), "i32"))
sgl_kernel.topk_softmax(FakeTensor((4, 2), "f32"), FakeTensor((4, 2), "i32"), FakeTensor((4, 8), "f32"), True)
q_out, s_out = vc.per_token_group_quant_fp8(FakeTensor((4, 256), "bf16"), 128, column_major_scales=True)
assert q_out.shape == (4, 256) and s_out.shape == (4, 2) and s_out.stride() == (1, 4)
vc.moe_align_block_size(FakeTensor((4, 2), "i32"), 8, 16, FakeTensor((128,), "i32"), FakeTensor((8,), "i32"), FakeTensor((1,), "i32"))
vc.dynamic_scaled_fp8_quant(FakeTensor((4, 16), "fp8_e4m3"), FakeTensor((4, 16)), FakeTensor((1,), "f32"))
vc.dynamic_per_token_scaled_fp8_quant(FakeTensor((4, 16), "fp8_e4m3"), FakeTensor((4, 16)), FakeTensor((4, 1), "f32"))
assert vc.cutlass_scaled_mm(FakeTensor((4, 16), "fp8_e4m3"), FakeTensor((16, 8), "fp8_e4m3", (1, 16)), FakeTensor((4, 1), "f32"), FakeTensor((1, 8), "f32"), "bf16").shape == (4, 8)
assert sgl_kernel.bmm_fp8(FakeTensor((2, 4, 16), "fp8_e4m3"), FakeTensor((2, 16, 8), "fp8_e4m3"), FakeTensor((1,), "f32"), FakeTensor((1,), "f32"), "f16").shape == (2, 4, 8)
assert flash_attn_interface.flash_attn_func(FakeTensor((2, 8, 4, 16)), FakeTensor((2, 8, 2, 16)), FakeTensor((2, 8, 2, 16)), causal=True).shape == (2, 8, 4, 16)
assert flash_attn_interface.flash_attn_varlen_func(FakeTensor((12, 4, 16)), FakeTensor((12, 2, 16)), FakeTensor((12, 2, 16)), FakeTensor((3,), "i32"), FakeTensor((3,), "i32"), 8, 8).shape == (12, 4, 16)
assert flash_attn_interface.flash_attn_with_kvcache(FakeTensor((2, 1, 4, 16)), FakeTensor((2, 16, 2, 16)), FakeTensor((2, 16, 2, 16))).shape == (2, 1, 4, 16)
assert fmha.memory_efficient_attention_forward(FakeTensor((2, 8, 2, 2, 16)), FakeTensor((2, 8, 2, 1, 16)), FakeTensor((2, 8, 2, 1, 16))).shape == (2, 8, 2, 2, 16)
class BlockDiagonalCausalMask:
    def __init__(self):
        self.q_seqinfo = types.SimpleNamespace(seqstart=FakeTensor((3,), "i32"), max_seqlen=8)
        self.k_seqinfo = types.SimpleNamespace(seqstart=FakeTensor((3,), "i32"), max_seqlen=8)
assert fmha.memory_efficient_attention_forward(FakeTensor((1, 12, 4, 16)), FakeTensor((1, 12, 2, 16)), FakeTensor((1, 12, 2, 16)), attn_bias=BlockDiagonalCausalMask()).shape == (1, 12, 4, 16)
assert len(recorded) == 18, recorded

# Verify M13 backward & bitsandbytes training wrappers (`flash_attn_2_cuda.{bwd,varlen_bwd}`, SDPA grad, bnb NF4 + AdamW8bit)
import flash_attn_2_cuda as fa2c
dq, dk, dv, sd = fa2c.bwd(
    FakeTensor((2, 8, 4, 16)), FakeTensor((2, 8, 4, 16)), FakeTensor((2, 8, 2, 16)),
    FakeTensor((2, 8, 2, 16)), FakeTensor((2, 8, 4, 16)), FakeTensor((2, 4, 8), "f32"),
    None, None, None, None, 0.0, None, True, -1, -1, 0.0, False, None, None
)
assert dq.shape == (2, 8, 4, 16) and dk.shape == (2, 8, 2, 16) and dv.shape == (2, 8, 2, 16) and sd.shape == (2, 4, 8)
vdq, vdk, vdv, vsd = fa2c.varlen_bwd(
    FakeTensor((12, 4, 16)), FakeTensor((12, 4, 16)), FakeTensor((12, 2, 16)),
    FakeTensor((12, 2, 16)), FakeTensor((12, 4, 16)), FakeTensor((4, 12), "f32"),
    None, None, None, FakeTensor((3,), "i32"), FakeTensor((3,), "i32"), None,
    8, 8, 0.0, None, True, True, -1, -1, 0.0, False, None, None
)
assert vdq.shape == (12, 4, 16) and vdk.shape == (12, 2, 16) and vsd.shape == (4, 12)

tmod.is_grad_enabled = lambda: True
fn_mod = types.ModuleType("torch.nn.functional")
fn_mod.scaled_dot_product_attention = lambda *a, **kw: "fallback_orig"
ws._patch_torch_nn_functional(fn_mod)
q_grad = FakeTensor((2, 4, 8, 128), "bf16")
q_grad.requires_grad = True
sdpa_out = fn_mod.scaled_dot_product_attention(
    q_grad, FakeTensor((2, 2, 8, 128), "bf16"), FakeTensor((2, 2, 8, 128), "bf16"),
    is_causal=True, enable_gqa=True
)
assert hasattr(sdpa_out, "shape") and sdpa_out.shape == (2, 4, 8, 128)

q4_packed, qs_nf4 = ws.bnb_quantize_4bit(FakeTensor((128, 64), "bf16"), blocksize=64, compress_statistics=False, quant_type="nf4")
assert qs_nf4.quant_type == "nf4" and qs_nf4.blocksize == 64
ws.bnb_optimizer_update_8bit_blockwise(
    "adam", FakeTensor((4096,), "bf16"), FakeTensor((4096,), "bf16"),
    FakeTensor((4096,), "u8"), FakeTensor((4096,), "u8"),
    0.9, 0.999, 0.0, 0.0, 1e-8, 1, 1e-4,
    FakeTensor((256,), "f32"), FakeTensor((256,), "f32"),
    FakeTensor((16,), "f32"), FakeTensor((16,), "f32"),
    weight_decay=0.01
)
assert "fa_bwd" in recorded and "fa_varlen_bwd" in recorded and "bnb_q" in recorded and "bnb_adam8" in recorded, recorded
"#,
                ])
                .output()
                .expect("python3 wrapper dispatch check");
            assert!(
                dispatch_chk.status.success(),
                "python3 wrapper dispatch check failed:\n{}",
                String::from_utf8_lossy(&dispatch_chk.stderr)
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
