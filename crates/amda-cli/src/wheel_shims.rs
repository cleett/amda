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
         prev=\"\"\n\
         host_cc=\"\"\n\
         host_ver_flag=\"\"\n\
         for arg in \"$@\"; do\n\
             if [[ \"${{prev}}\" == \"-ccbin\" ]]; then\n\
                 host_cc=\"${{arg}}\"\n\
             elif [[ \"${{prev}}\" == \"-Xcompiler\" ]]; then\n\
                 if [[ \"${{arg}}\" == \"--version\" || \"${{arg}}\" == *\"-dumpversion\"* || \"${{arg}}\" == *\"-dumpfullversion\"* ]]; then\n\
                     host_ver_flag=\"${{arg}}\"\n\
                 fi\n\
             elif [[ \"${{arg}}\" == \"--version\" || \"${{arg}}\" == \"-V\" ]]; then\n\
                 cat <<'AMDA_VER'\n\
{AMDA_NVCC_VERSION_BANNER}\n\
AMDA_VER\n\
                 exit 0\n\
             fi\n\
             prev=\"${{arg}}\"\n\
         done\n\
         if [[ -n \"${{host_ver_flag}}\" ]]; then\n\
             if [[ -z \"${{host_cc}}\" ]]; then\n\
                 if command -v clang++ >/dev/null 2>&1; then\n\
                     host_cc=\"clang++\"\n\
                 else\n\
                     host_cc=\"c++\"\n\
                 fi\n\
             fi\n\
             read -r -a _amda_ver_args <<< \"${{host_ver_flag}}\"\n\
             exec \"${{host_cc}}\" \"${{_amda_ver_args[@]}}\"\n\
         fi\n\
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

    let hipcc_script = format!(
        "#!/usr/bin/env bash\n\
         # Auto-generated by `amda python-setup` (Apache-2.0 clean-room HIP compiler driver).\n\
         set -euo pipefail\n\
         for arg in \"$@\"; do\n\
             if [[ \"${{arg}}\" == \"--version\" || \"${{arg}}\" == \"-V\" ]]; then\n\
                 echo \"HIP version: 6.4.0-amda (AMDA clean-room Clang HIP driver)\"\n\
                 exit 0\n\
             fi\n\
         done\n\
         export AMDA_LIB_DIR=\"${{AMDA_LIB_DIR:-{lib_dir}}}\"\n\
         if [[ -n \"{amda_bin}\" && -x \"{amda_bin}\" ]]; then\n\
             exec \"{amda_bin}\" cc -x hip --mode amdgpu \"$@\"\n\
         else\n\
             exec amda cc -x hip --mode amdgpu \"$@\"\n\
         fi\n",
        lib_dir = resolved_amda_lib.display(),
        amda_bin = amda_bin_str,
    );
    write_executable_script(&bin_dir.join("hipcc"), &hipcc_script)?;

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
            "libnvvm.so.4",
            &[
                "libnvvm.so.4",
                "libnvvm.so",
                "libamda_nvrtc.so",
                "libamda_nvrtc.dylib",
            ],
        ),
        (
            "libnvvm.so",
            &[
                "libnvvm.so.4",
                "libnvvm.so",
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
    // Materialize clean-room archive stubs so CMake `CUDA::cudadevrt` / `CUDA::cudart_static`
    // link targets succeed even when invoked directly through `/usr/bin/c++`.
    for empty_ar in ["libcudadevrt.a", "libculibos.a"] {
        let p = lib64_dir.join(empty_ar);
        if fs::symlink_metadata(&p).is_err() {
            fs::write(&p, b"!<arch>\n")
                .map_err(|e| format!("write {}: {e}", p.display()))?;
        }
    }
    let cudart_static = lib64_dir.join("libcudart_static.a");
    if fs::symlink_metadata(&cudart_static).is_err() {
        fs::write(&cudart_static, b"INPUT(-lcudart)\n")
            .map_err(|e| format!("write {}: {e}", cudart_static.display()))?;
    }
    replace_symlink(Path::new("lib64"), &cuda_home.join("lib"))?;

    // Provision `<venv>/amda_cuda_home/nvvm/{lib64/libnvvm.so{.4,},libdevice/libdevice.10.bc}`
    // so both `numba.cuda` and `numba-cuda` initialize cleanly with zero NVIDIA toolkit installed.
    let nvvm_lib64 = cuda_home.join("nvvm").join("lib64");
    let nvvm_libdev = cuda_home.join("nvvm").join("libdevice");
    fs::create_dir_all(&nvvm_lib64)
        .map_err(|e| format!("create {}: {e}", nvvm_lib64.display()))?;
    fs::create_dir_all(&nvvm_libdev)
        .map_err(|e| format!("create {}: {e}", nvvm_libdev.display()))?;
    if let Some(nvvm_target) = resolve_first_existing(
        &resolved_amda_lib,
        &[
            "libnvvm.so.4",
            "libnvvm.so",
            "libamda_nvrtc.so",
            "libamda_nvrtc.dylib",
        ],
    ) {
        replace_symlink(&nvvm_target, &nvvm_lib64.join("libnvvm.so.4"))?;
        replace_symlink(&nvvm_target, &nvvm_lib64.join("libnvvm.so"))?;
        libs_linked += 2;
    }
    const CLEAN_ROOM_LIBDEVICE_STUB_BC: &[u8] = &[
        b'B', b'C', 0xC0, 0xDE, 0x35, 0x14, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x62, 0x0C, 0x30,
        0x24, 0x4D, 0x56, 0x95, 0x04, 0x19, 0x45, 0x00, 0x00,
    ];
    fs::write(nvvm_libdev.join("libdevice.10.bc"), CLEAN_ROOM_LIBDEVICE_STUB_BC)
        .map_err(|e| format!("write libdevice.10.bc stub: {e}"))?;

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
from collections import defaultdict
import contextlib
import ctypes
import dataclasses
import functools
import glob
import importlib.abc
import importlib.machinery
import importlib.util
import math
import os
import sys
import threading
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


def _gfx1030_only(backend, nodes="/sys/class/kfd/kfd/topology/nodes"):
    if backend == "mock":
        return os.environ.get("AMDA_MOCK_ARCH", "").strip().lower().startswith("gfx10")
    if os.environ.get("AMDA_FORCE_GFX_ARCH"):
        return False
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return False

    # Check every node, even with visibility masks. KFD node IDs aren't CUDA ordinals.
    found = False
    try:
        for node in os.listdir(nodes):
            with open(os.path.join(nodes, node, "properties"), encoding="utf-8") as f:
                props = dict(line.split(None, 1) for line in f if line.strip())
            if "simd_count" in props and int(props["simd_count"]) == 0:
                continue
            version = int(props["gfx_target_version"])
            if version == 0:
                continue
            # amda-hal resolves all KFD major-10 steppings to IsaTarget::Gfx1030.
            if version // 10000 != 10:
                return False
            found = True
    except (OSError, ValueError, KeyError):
        return False
    return found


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
            if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
                if os.path.isfile(os.path.join(cand, "bin", "hipcc")):
                    os.environ.setdefault("ROCM_PATH", cand)
                    os.environ.setdefault("ROCM_HOME", cand)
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


def _amda_is_cdna3_fnuz():
    if os.environ.get("AMDA_DISABLE_FP8_FNUZ") == "1":
        return False
    amd = _amda_inductor_amd_props(0)
    return isinstance(amd, dict) and str(amd.get("arch", "")).startswith("gfx94")


def _fp8_quant_dtype_flags(torch_mod, out_tensor, fp8_max=None):
    fnuz_dt = getattr(torch_mod, "float8_e4m3fnuz", None)
    if fnuz_dt is not None and out_tensor is not None and out_tensor.dtype == fnuz_dt:
        if fp8_max is not None and float(fp8_max) <= 225.0:
            return 0x300
        return 0x100
    return 0


def _fp8_e4m3_torch_dtype(torch_mod):
    if _amda_is_cdna3_fnuz() and hasattr(torch_mod, "float8_e4m3fnuz"):
        return torch_mod.float8_e4m3fnuz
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

_AMDA_RMS_NORM_KERNEL = None
_AMDA_FUSED_ADD_RMS_NORM_KERNEL = None


def _get_amda_rms_norm_kernel():
    global _AMDA_RMS_NORM_KERNEL
    if _AMDA_RMS_NORM_KERNEL is not None:
        return _AMDA_RMS_NORM_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _amda_rms_norm_kernel(
        out_ptr, inp_ptr, w_ptr, in_rs, out_rs, eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(inp_ptr + row * in_rs + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / H
        y = x * tl.rsqrt(var + eps) * w
        tl.store(out_ptr + row * out_rs + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    _AMDA_RMS_NORM_KERNEL = _amda_rms_norm_kernel
    return _AMDA_RMS_NORM_KERNEL


def _get_amda_fused_add_rms_norm_kernel():
    global _AMDA_FUSED_ADD_RMS_NORM_KERNEL
    if _AMDA_FUSED_ADD_RMS_NORM_KERNEL is not None:
        return _AMDA_FUSED_ADD_RMS_NORM_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _amda_fused_add_rms_norm_kernel(
        inp_ptr, res_ptr, w_ptr, in_rs, res_rs, eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(inp_ptr + row * in_rs + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row * res_rs + offs, mask=mask, other=0.0).to(tl.float32)
        s_out = (x + r).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + row * res_rs + offs, s_out, mask=mask)
        s = s_out.to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(s * s, axis=0) / H
        y = s * tl.rsqrt(var + eps) * w
        tl.store(inp_ptr + row * in_rs + offs, y.to(inp_ptr.dtype.element_ty), mask=mask)

    _AMDA_FUSED_ADD_RMS_NORM_KERNEL = _amda_fused_add_rms_norm_kernel
    return _AMDA_FUSED_ADD_RMS_NORM_KERNEL


def vllm_rms_norm(out, inp, weight, epsilon):
    import torch
    hidden_size = inp.shape[-1]
    if weight is None:
        weight = torch.ones((hidden_size,), dtype=inp.dtype, device=inp.device)
    if weight.ndim >= 2:
        if weight.numel() == hidden_size:
            weight = weight.reshape(hidden_size)
        else:
            gshape = weight.shape[:-1]
            if (
                inp.ndim < weight.ndim
                or out.ndim < weight.ndim
                or inp.shape[:len(gshape)] != gshape
                or out.shape[:len(gshape)] != gshape
            ):
                raise ValueError(
                    f"vllm.rms_norm grouped weight shape {tuple(weight.shape)} does not match "
                    f"inp {tuple(inp.shape)} / out {tuple(out.shape)}"
                )
            if weight.ndim == 2:
                for gi in range(weight.shape[0]):
                    vllm_rms_norm(out[gi], inp[gi], weight[gi], epsilon)
            else:
                import itertools
                for idx in itertools.product(*(range(d) for d in gshape)):
                    vllm_rms_norm(out[idx], inp[idx], weight[idx], epsilon)
            return
    inp = _ensure_last_dim_contiguous(inp)
    weight = weight.contiguous()
    if out.stride(-1) != 1:
        raise ValueError("vllm.rms_norm output tensor must have unit last-dimension stride")
    if inp.ndim >= 3 and not inp.is_contiguous():
        inp = inp.contiguous()
    out_needs_copy = out.ndim >= 3 and not out.is_contiguous()
    out_buf = torch.empty(out.shape, dtype=out.dtype, device=out.device) if out_needs_copy else out
    num_tokens = inp.numel() // hidden_size
    in_rs = inp.stride(-2) if inp.ndim >= 2 and num_tokens > 1 else hidden_size
    out_rs = out_buf.stride(-2) if out_buf.ndim >= 2 and num_tokens > 1 else hidden_size
    if (
        os.environ.get("AMDA_DISABLE_TRITON_RMS_NORM") != "1"
        and getattr(inp, "is_cuda", False)
        and getattr(out_buf, "is_cuda", False)
        and getattr(weight, "is_cuda", False)
        and num_tokens > 0
        and 1 <= hidden_size <= 8192
        and inp.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and out_buf.dtype == inp.dtype
        and weight.dtype in (inp.dtype, torch.float32)
        and weight.ndim == 1
        and weight.stride(0) == 1
    ):
        try:
            block_h = max(64, 1 << (hidden_size - 1).bit_length())
            num_warps = 1 if block_h <= 256 else (2 if block_h <= 1024 else (4 if block_h <= 2048 else 8))
            _get_amda_rms_norm_kernel()[(num_tokens,)](
                out_buf, inp, weight, int(in_rs), int(out_rs), float(epsilon),
                H=int(hidden_size), BLOCK_H=block_h, num_warps=num_warps,
            )
            if out_needs_copy:
                out.copy_(out_buf)
            return
        except Exception:
            pass
    dt = _torch_dtype_code(torch, inp.dtype)
    rc = get_amda_cublas_lib().amdaVllmRmsNorm(
        _ptr(out_buf), _ptr(inp), _ptr(weight),
        int(num_tokens), int(hidden_size), int(in_rs), int(out_rs),
        float(epsilon), int(dt), _stream_ptr(torch, inp),
    )
    _check_status(rc, "vllm.rms_norm")
    if out_needs_copy:
        out.copy_(out_buf)


def vllm_fused_add_rms_norm(inp, residual, weight, epsilon):
    import torch
    if inp.stride(-1) != 1 or residual.stride(-1) != 1:
        raise ValueError("vllm.fused_add_rms_norm requires unit last-dimension stride for in-place tensors")
    weight = weight.contiguous()
    hidden_size = inp.shape[-1]
    num_tokens = inp.numel() // hidden_size
    in_rs = inp.stride(-2) if inp.ndim >= 2 and num_tokens > 1 else hidden_size
    res_rs = residual.stride(-2) if residual.ndim >= 2 and num_tokens > 1 else hidden_size
    if (
        os.environ.get("AMDA_DISABLE_TRITON_RMS_NORM") != "1"
        and getattr(inp, "is_cuda", False)
        and getattr(residual, "is_cuda", False)
        and getattr(weight, "is_cuda", False)
        and num_tokens > 0
        and 1 <= hidden_size <= 8192
        and (inp.ndim <= 2 or inp.is_contiguous())
        and (residual.ndim <= 2 or residual.is_contiguous())
        and inp.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and residual.dtype == inp.dtype
        and weight.dtype in (inp.dtype, torch.float32)
        and weight.numel() == hidden_size
    ):
        try:
            w1d = weight.reshape(hidden_size)
            block_h = max(64, 1 << (hidden_size - 1).bit_length())
            num_warps = 1 if block_h <= 256 else (2 if block_h <= 1024 else (4 if block_h <= 2048 else 8))
            _get_amda_fused_add_rms_norm_kernel()[(num_tokens,)](
                inp, residual, w1d, int(in_rs), int(res_rs), float(epsilon),
                H=int(hidden_size), BLOCK_H=block_h, num_warps=num_warps,
            )
            return
        except Exception:
            pass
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


def vllm_rotary_embedding(
    positions, query, key, head_size, cos_sin_cache, is_neox, rope_dim_offset=0, inverse=False
):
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


_AMDA_TOPK_SOFTMAX_KERNEL = None


def _get_amda_topk_softmax_kernel():
    global _AMDA_TOPK_SOFTMAX_KERNEL
    if _AMDA_TOPK_SOFTMAX_KERNEL is not None:
        return _AMDA_TOPK_SOFTMAX_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _amda_topk_softmax_kernel(
        w_ptr, i_ptr, g_ptr,
        stride_w, stride_i, stride_g,
        E,
        BLOCK_E: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        RENORM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        x = tl.load(g_ptr + pid * stride_g + offs, mask=mask, other=float("-inf")).to(tl.float32)
        x_max = tl.max(x, axis=0)
        exps = tl.where(mask, tl.exp(x - x_max), 0.0)
        inv_sum = 1.0 / tl.sum(exps, axis=0)
        probs = exps * inv_sum
        prob_u32 = probs.to(tl.uint32, bitcast=True).to(tl.uint64)
        inv_idx = ((BLOCK_E - 1) - offs).to(tl.uint64)
        keys = tl.where(
            mask,
            (prob_u32 << 16) | inv_idx,
            tl.zeros([BLOCK_E], dtype=tl.uint64),
        )
        sorted_keys = tl.sort(keys, descending=True)
        k_mask = offs < K
        top_probs = ((sorted_keys >> 16).to(tl.uint32)).to(tl.float32, bitcast=True)
        top_idxs = (BLOCK_E - 1) - (sorted_keys & 0xFFFF).to(tl.int32)
        if RENORM:
            sum_k = tl.sum(tl.where(k_mask, top_probs, 0.0), axis=0)
            scale = tl.where(sum_k > 0.0, 1.0 / sum_k, 0.0)
            top_probs = top_probs * scale
        tl.store(w_ptr + pid * stride_w + offs, top_probs, mask=k_mask)
        tl.store(i_ptr + pid * stride_i + offs, top_idxs.to(i_ptr.dtype.element_ty), mask=k_mask)

    _AMDA_TOPK_SOFTMAX_KERNEL = _amda_topk_softmax_kernel
    return _AMDA_TOPK_SOFTMAX_KERNEL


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
    if (
        gate_c.is_cuda
        and num_tokens > 0
        and 1 <= num_experts <= 512
        and 1 <= topk <= num_experts
        and topk <= 32
        and topk_weights.is_contiguous()
        and topk_weights.dtype == torch.float32
        and topk_indices.is_contiguous()
        and topk_indices.dtype in (torch.int32, torch.int64)
        and os.environ.get("AMDA_DISABLE_TRITON_TOPK_SOFTMAX") != "1"
    ):
        try:
            kernel = _get_amda_topk_softmax_kernel()
            block_e = max(64, 1 << (num_experts - 1).bit_length())
            block_k = max(1, 1 << (topk - 1).bit_length())
            num_warps = 4 if block_e >= 256 else 1
            kernel[(num_tokens,)](
                topk_weights,
                topk_indices,
                gate_c,
                topk_weights.stride(-2) if topk_weights.ndim >= 2 else topk,
                topk_indices.stride(-2) if topk_indices.ndim >= 2 else topk,
                gate_c.stride(-2) if gate_c.ndim >= 2 else num_experts,
                num_experts,
                BLOCK_E=block_e,
                K=topk,
                BLOCK_K=block_k,
                RENORM=bool(renormalize),
                num_warps=num_warps,
            )
            return
        except Exception:
            pass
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


_AMDA_MOE_ALIGN_KERNELS = None


def _get_amda_moe_align_kernels():
    global _AMDA_MOE_ALIGN_KERNELS
    if _AMDA_MOE_ALIGN_KERNELS is not None:
        return _AMDA_MOE_ALIGN_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _amda_moe_align_small_kernel(
        topk_ptr,
        sorted_ptr,
        expert_ptr,
        ntpp_ptr,
        N,
        sorted_len,
        max_blocks,
        E: tl.constexpr,
        BS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        eids = tl.load(topk_ptr + n_offs, mask=n_mask, other=E).to(tl.int32)
        valid = n_mask & (eids >= 0) & (eids < E)
        eids_safe = tl.where(valid, eids, E)

        keys = (eids_safe.to(tl.uint32) << 16) | n_offs.to(tl.uint32)
        sorted_keys = tl.sort(keys)
        s_eid = (sorted_keys >> 16).to(tl.int32)
        s_idx = (sorted_keys & 0xFFFF).to(tl.int32)
        s_valid = s_eid < E

        same_e = (s_eid[:, None] == s_eid[None, :]) & s_valid[:, None] & s_valid[None, :]
        rank_in_e = tl.sum((same_e & (n_offs[None, :] < n_offs[:, None])).to(tl.int32), axis=1)
        cnt_of_e = tl.sum(same_e.to(tl.int32), axis=1)
        is_first = s_valid & (rank_in_e == 0)
        blocks_of_e = tl.where(s_valid, (cnt_of_e + BS - 1) // BS, 0)
        blocks_for_first = tl.where(is_first, blocks_of_e, 0)
        cum_blocks = tl.cumsum(blocks_for_first, axis=0)
        total_blocks = tl.sum(blocks_for_first, axis=0)
        start_block = cum_blocks - blocks_of_e
        dst_pos = start_block * BS + rank_in_e
        total_padded = total_blocks * BS

        fill_offs = tl.arange(0, 256)
        for base in range(0, total_padded, 256):
            f = base + fill_offs
            tl.store(sorted_ptr + f, N, mask=(f < total_padded) & (f < sorted_len))
        tl.debug_barrier()

        tl.store(sorted_ptr + dst_pos, s_idx, mask=s_valid & (dst_pos < sorted_len))

        is_block_head = s_valid & ((rank_in_e % BS) == 0)
        blk_idx = start_block + (rank_in_e // BS)
        tl.store(expert_ptr + blk_idx, s_eid, mask=is_block_head & (blk_idx < max_blocks))
        tl.store(ntpp_ptr, total_padded)

    @triton.jit
    def _amda_moe_align_stage1_kernel(
        topk_ptr,
        cumsum_ptr,
        ntpp_ptr,
        N,
        E: tl.constexpr,
        BS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        counts = tl.zeros([BLOCK_E], dtype=tl.int32)
        n_offs = tl.arange(0, BLOCK_N)
        for base in range(0, N, BLOCK_N):
            idx = base + n_offs
            m = idx < N
            eids = tl.load(topk_ptr + idx, mask=m, other=-1).to(tl.int32)
            valid = m & (eids >= 0) & (eids < E)
            counts += tl.histogram(tl.where(valid, eids, 0), BLOCK_E, mask=valid)

        e_offs = tl.arange(0, BLOCK_E)
        e_mask = e_offs < E
        padded_cnt = tl.where(e_mask, ((counts + BS - 1) // BS) * BS, 0)
        end_off = tl.cumsum(padded_cnt, axis=0)
        start_off = end_off - padded_cnt
        total_padded = tl.sum(padded_cnt, axis=0)

        tl.store(cumsum_ptr + e_offs, start_off, mask=e_mask)
        tl.store(cumsum_ptr + E, total_padded)
        tl.store(ntpp_ptr, total_padded)

    @triton.jit
    def _amda_moe_align_stage2_kernel(
        cumsum_ptr,
        expert_ptr,
        sorted_ptr,
        N,
        sorted_len,
        max_blocks,
        BS: tl.constexpr,
    ):
        e = tl.program_id(0)
        start = tl.load(cumsum_ptr + e)
        end = tl.load(cumsum_ptr + e + 1)
        if end > start:
            n_tok = end - start
            offs = tl.arange(0, 256)
            for base in range(0, n_tok, 256):
                o = base + offs
                pos = start + o
                tl.store(sorted_ptr + pos, N, mask=(o < n_tok) & (pos < sorted_len))
            sb = start // BS
            nb = n_tok // BS
            boffs = tl.arange(0, 64)
            for base in range(0, nb, 64):
                b = base + boffs
                tl.store(expert_ptr + sb + b, e, mask=(b < nb) & (sb + b < max_blocks))

    @triton.jit
    def _amda_moe_align_stage3_kernel(
        topk_ptr,
        cumsum_ptr,
        sorted_ptr,
        N,
        sorted_len,
        E: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        m = offs < N
        eids = tl.load(topk_ptr + offs, mask=m, other=-1).to(tl.int32)
        valid = m & (eids >= 0) & (eids < E)
        pos = tl.atomic_add(cumsum_ptr + eids, 1, mask=valid)
        tl.store(sorted_ptr + pos, offs, mask=valid & (pos < sorted_len))

    _AMDA_MOE_ALIGN_KERNELS = (
        _amda_moe_align_small_kernel,
        _amda_moe_align_stage1_kernel,
        _amda_moe_align_stage2_kernel,
        _amda_moe_align_stage3_kernel,
    )
    return _AMDA_MOE_ALIGN_KERNELS


def vllm_moe_align_block_size(
    topk_ids,
    num_experts,
    block_size,
    sorted_token_ids,
    experts_ids,
    num_tokens_post_pad,
    expert_map=None,
    scatter_idx=None,
):
    import torch
    tids = topk_ids
    if expert_map is not None:
        emap = expert_map.to(torch.int32).contiguous()
        valid = (tids >= 0) & (tids < emap.numel())
        clamped = tids.clamp(0, max(emap.numel() - 1, 0)).to(torch.int64)
        tids = torch.where(valid, emap[clamped], torch.full_like(tids, -1, dtype=torch.int32))
    tids_c = tids.to(torch.int32).contiguous()
    n_total = int(tids_c.numel())
    e_int = int(num_experts)
    bs_int = int(block_size)
    if (
        os.environ.get("AMDA_DISABLE_TRITON_MOE_ALIGN") != "1"
        and scatter_idx is None
        and getattr(tids_c, "is_cuda", False)
        and getattr(sorted_token_ids, "is_cuda", False)
        and getattr(experts_ids, "is_cuda", False)
        and getattr(num_tokens_post_pad, "is_cuda", False)
        and sorted_token_ids.is_contiguous()
        and experts_ids.is_contiguous()
        and sorted_token_ids.dtype == torch.int32
        and experts_ids.dtype == torch.int32
        and num_tokens_post_pad.dtype == torch.int32
        and 1 <= e_int <= 512
        and 1 <= bs_int <= 256
        and n_total > 0
    ):
        try:
            k_small, k_s1, k_s2, k_s3 = _get_amda_moe_align_kernels()
            sorted_len = int(sorted_token_ids.numel())
            max_blocks = int(experts_ids.numel())
            if n_total <= 64:
                bn = max(16, 1 << (n_total - 1).bit_length())
                k_small[(1,)](
                    tids_c, sorted_token_ids, experts_ids, num_tokens_post_pad,
                    n_total, sorted_len, max_blocks,
                    E=e_int, BS=bs_int, BLOCK_N=bn, num_warps=4,
                )
                return
            block_e = max(64, 1 << (e_int - 1).bit_length())
            cumsum_buf = torch.empty((e_int + 1,), dtype=torch.int32, device=tids_c.device)
            k_s1[(1,)](
                tids_c, cumsum_buf, num_tokens_post_pad, n_total,
                E=e_int, BS=bs_int, BLOCK_E=block_e, BLOCK_N=1024, num_warps=4,
            )
            k_s2[(e_int,)](
                cumsum_buf, experts_ids, sorted_token_ids,
                n_total, sorted_len, max_blocks, BS=bs_int, num_warps=1,
            )
            k_s3[((n_total + 255) // 256,)](
                tids_c, cumsum_buf, sorted_token_ids,
                n_total, sorted_len, E=e_int, BLOCK_N=256, num_warps=4,
            )
            return
        except Exception:
            pass
    rc = get_amda_cublas_lib().amda_wheel_moe_align_block_size(
        _ptr(tids_c),
        e_int,
        bs_int,
        _ptr(sorted_token_ids),
        _ptr(experts_ids),
        _ptr(num_tokens_post_pad),
        n_total,
        int(sorted_token_ids.numel()),
        _stream_ptr(torch, tids_c),
    )
    _check_status(rc, "vllm.moe_align_block_size")
    if scatter_idx is not None:
        valid = sorted_token_ids < n_total
        pos = torch.arange(
            sorted_token_ids.numel(), dtype=torch.int32, device=sorted_token_ids.device
        )
        scatter_idx.view(-1).scatter_(0, sorted_token_ids[valid].long(), pos[valid])


_AMDA_SILU_GROUP_QUANT_FP8_KERNELS = None


def _get_amda_silu_and_mul_group_quant_fp8_kernels():
    global _AMDA_SILU_GROUP_QUANT_FP8_KERNELS
    if _AMDA_SILU_GROUP_QUANT_FP8_KERNELS is not None:
        return _AMDA_SILU_GROUP_QUANT_FP8_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _amda_silu_mul_gq_fp8_1wg_kernel(
        out_ptr, s_ptr, inp_ptr, in_rs, out_rs, sst, ssg, eps, fp8_max,
        D: tl.constexpr,
        GS: tl.constexpr,
        NG: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)[:, None]
        c = tl.arange(0, GS)[None, :]
        m = g < NG
        offs = g * GS + c
        base = inp_ptr + row * in_rs
        x0 = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
        x1 = tl.load(base + D + offs, mask=m, other=0.0).to(tl.float32)
        y = (x0 * tl.sigmoid(x0)) * x1
        amax = tl.max(tl.abs(y), axis=1)
        scale = tl.maximum(amax, eps) / fp8_max
        q = tl.clamp(y / scale[:, None], -fp8_max, fp8_max).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * out_rs + offs, q, mask=m)
        g1 = tl.arange(0, BLOCK_G)
        tl.store(s_ptr + row * sst + g1 * ssg, scale, mask=g1 < NG)

    @triton.jit
    def _amda_silu_mul_gq_fp8_2d_kernel(
        out_ptr, s_ptr, inp_ptr, in_rs, out_rs, sst, ssg, eps, fp8_max,
        D: tl.constexpr,
        GS: tl.constexpr,
    ):
        row = tl.program_id(0)
        gid = tl.program_id(1)
        offs = gid * GS + tl.arange(0, GS)
        base = inp_ptr + row * in_rs
        x0 = tl.load(base + offs).to(tl.float32)
        x1 = tl.load(base + D + offs).to(tl.float32)
        y = (x0 * tl.sigmoid(x0)) * x1
        amax = tl.max(tl.abs(y), axis=0)
        scale = tl.maximum(amax, eps) / fp8_max
        q = tl.clamp(y / scale, -fp8_max, fp8_max).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * out_rs + offs, q)
        tl.store(s_ptr + row * sst + gid * ssg, scale)

    _AMDA_SILU_GROUP_QUANT_FP8_KERNELS = (
        _amda_silu_mul_gq_fp8_1wg_kernel,
        _amda_silu_mul_gq_fp8_2d_kernel,
    )
    return _AMDA_SILU_GROUP_QUANT_FP8_KERNELS


def _try_triton_silu_and_mul_group_quant_fp8(output, inp, scales, group_size, eps=1e-10):
    import torch
    if os.environ.get("AMDA_DISABLE_TRITON_SILU_QUANT") == "1":
        return False
    if not (
        getattr(inp, "is_cuda", False)
        and getattr(output, "is_cuda", False)
        and getattr(scales, "is_cuda", False)
    ):
        return False
    fp8_e4m3 = getattr(torch, "float8_e4m3fn", None)
    fp8_fnuz = getattr(torch, "float8_e4m3fnuz", None)
    fp8_dts = tuple(dt for dt in (fp8_e4m3, fp8_fnuz) if dt is not None)
    if (
        not fp8_dts
        or inp.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or output.dtype not in fp8_dts
        or scales.dtype != torch.float32
        or inp.stride(-1) != 1
        or output.stride(-1) != 1
        or not (inp.ndim <= 2 or inp.is_contiguous())
        or not (output.ndim <= 2 or output.is_contiguous())
        or not (scales.ndim == 2 or scales.is_contiguous())
    ):
        return False
    fp8_max = 240.0 if (fp8_fnuz is not None and output.dtype == fp8_fnuz) else 448.0
    last_dim = int(inp.shape[-1])
    gs = int(group_size)
    if last_dim <= 0 or (last_dim % 2) != 0 or gs not in (64, 128, 256):
        return False
    d = last_dim // 2
    if (d % gs) != 0:
        return False
    num_tokens = int(inp.numel()) // last_dim
    num_groups = d // gs
    if num_tokens <= 0 or num_groups <= 0:
        return False
    try:
        in_rs = inp.stride(-2) if inp.ndim >= 2 and num_tokens > 1 else last_dim
        out_rs = output.stride(-2) if output.ndim >= 2 and num_tokens > 1 else d
        s_view = scales.view(num_tokens, num_groups) if scales.ndim != 2 else scales
        sst = s_view.stride(0) if num_tokens > 1 else num_groups
        ssg = s_view.stride(1) if num_groups > 1 else 1
        k_1wg, k_2d = _get_amda_silu_and_mul_group_quant_fp8_kernels()
        if num_groups <= 16:
            block_g = 1 << (num_groups - 1).bit_length()
            num_warps = 2 if block_g <= 4 else 4
            k_1wg[(num_tokens,)](
                output, s_view, inp,
                int(in_rs), int(out_rs), int(sst), int(ssg),
                float(eps), fp8_max,
                D=d, GS=gs, NG=num_groups, BLOCK_G=block_g,
                num_warps=num_warps,
            )
        else:
            k_2d[(num_tokens, num_groups)](
                output, s_view, inp,
                int(in_rs), int(out_rs), int(sst), int(ssg),
                float(eps), fp8_max,
                D=d, GS=gs,
                num_warps=1,
            )
        return True
    except Exception:
        return False


def vllm_silu_and_mul_per_block_quant(*args, **kwargs):
    import torch
    if len(args) >= 3 and hasattr(args[2], "data_ptr"):
        output, inp, scales = args[0], args[1], args[2]
        group_size = int(args[3]) if len(args) >= 4 else int(kwargs.get("group_size", 128))
        d = inp.shape[-1] // 2
        num_tokens = inp.numel() // inp.shape[-1] if inp.shape[-1] > 0 else 0
        if num_tokens == 0:
            return None
        if _try_triton_silu_and_mul_group_quant_fp8(output, inp, scales, group_size, 1e-10):
            return None
        tmp = torch.empty((*inp.shape[:-1], d), dtype=inp.dtype, device=inp.device)
        vllm_silu_and_mul(tmp, inp)
        sgl_per_token_group_quant_fp8(tmp, output, scales, group_size, 1e-10)
        return None
    inp = args[0] if len(args) >= 1 else kwargs["input"]
    group_size = int(args[1]) if len(args) >= 2 else int(kwargs.get("group_size", 128))
    quant_dtype = args[2] if len(args) >= 3 else kwargs.get("quant_dtype")
    if quant_dtype is None:
        quant_dtype = _fp8_e4m3_torch_dtype(torch)
    is_scale_transposed = bool(
        args[4] if len(args) >= 5 else kwargs.get("is_scale_transposed", False)
    )
    num_tokens = inp.shape[0]
    d = inp.shape[-1] // 2
    output = torch.empty((num_tokens, d), device=inp.device, dtype=quant_dtype)
    num_groups = d // group_size
    if is_scale_transposed:
        scales = torch.empty((num_groups, num_tokens), device=inp.device, dtype=torch.float32).t()
    else:
        scales = torch.empty((num_tokens, num_groups), device=inp.device, dtype=torch.float32)
    if num_tokens == 0:
        return output, scales
    if _try_triton_silu_and_mul_group_quant_fp8(output, inp, scales, group_size, 1e-10):
        return output, scales
    tmp = torch.empty((*inp.shape[:-1], d), dtype=inp.dtype, device=inp.device)
    vllm_silu_and_mul(tmp, inp)
    sgl_per_token_group_quant_fp8(tmp, output, scales, group_size, 1e-10)
    return output, scales


_AMDA_MOE_SUM_KERNEL = None


def _get_amda_moe_sum_kernel():
    global _AMDA_MOE_SUM_KERNEL
    if _AMDA_MOE_SUM_KERNEL is not None:
        return _AMDA_MOE_SUM_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _amda_moe_sum_kernel(
        inp_ptr, out_ptr,
        stride_im, stride_ik, stride_om,
        H: tl.constexpr,
        K: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        base = inp_ptr + pid_m * stride_im + offs
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for k in tl.static_range(K):
            acc += tl.load(base + k * stride_ik, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + pid_m * stride_om + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    _AMDA_MOE_SUM_KERNEL = _amda_moe_sum_kernel
    return _AMDA_MOE_SUM_KERNEL


def vllm_moe_sum(inp, out, topk_ids=None, expert_map=None):
    import torch
    if expert_map is not None and topk_ids is not None:
        emap = expert_map.to(torch.int32)
        valid = (topk_ids >= 0) & (topk_ids < emap.numel())
        mapped = torch.where(
            valid,
            emap[topk_ids.clamp(0, max(emap.numel() - 1, 0)).long()],
            torch.full_like(topk_ids, -1, dtype=torch.int32),
        )
        mask = (mapped >= 0).unsqueeze(-1).to(inp.dtype)
        torch.sum(inp * mask, dim=1, out=out)
    else:
        if (
            os.environ.get("AMDA_DISABLE_TRITON_MOE_SUM") != "1"
            and inp.is_cuda
            and out.is_cuda
            and inp.ndim == 3
            and out.ndim == 2
            and inp.shape[0] == out.shape[0]
            and inp.shape[2] == out.shape[1]
            and inp.stride(2) == 1
            and out.stride(1) == 1
            and 1 <= inp.shape[1] <= 32
            and inp.shape[0] > 0
            and inp.shape[2] > 0
            and inp.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            try:
                import triton
                m, k, h = int(inp.shape[0]), int(inp.shape[1]), int(inp.shape[2])
                block_h = 1024 if h >= 1024 else 512
                num_warps = 2 if block_h == 1024 else 1
                _get_amda_moe_sum_kernel()[(m, triton.cdiv(h, block_h))](
                    inp, out,
                    inp.stride(0), inp.stride(1), out.stride(0),
                    H=h, K=k, BLOCK_H=block_h,
                    num_warps=num_warps,
                )
                return
            except Exception:
                pass
        torch.sum(inp, dim=1, out=out)


def vllm_dynamic_scaled_fp8_quant(out, inp, scale):
    import torch
    inp_c = inp.contiguous()
    n = inp_c.numel()
    dt = _torch_dtype_code(torch, inp_c.dtype) | _fp8_quant_dtype_flags(torch, out)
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
    dt = _torch_dtype_code(torch, inp.dtype) | _fp8_quant_dtype_flags(torch, out)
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


def vllm_per_token_group_fp8_quant(
    x,
    x_q,
    x_s,
    group_size=128,
    eps=1e-10,
    fp8_min=-448.0,
    fp8_max=448.0,
    use_ue8m0=False,
    column_major_scales=False,
    tma_aligned_scales=False,
):
    sgl_per_token_group_quant_fp8(
        x, x_q, x_s, int(group_size), float(eps), float(fp8_min), float(fp8_max), bool(use_ue8m0)
    )


_AMDA_QSA_TOPK_KERNEL = None


def _get_amda_qsa_topk_kernel():
    global _AMDA_QSA_TOPK_KERNEL
    if _AMDA_QSA_TOPK_KERNEL is not None:
        return _AMDA_QSA_TOPK_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _amda_qsa_topk_kernel(
        logits_ptr,
        vis_ptr,
        out_ptr,
        stride_l_row,
        stride_out_row,
        W,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid = tl.program_id(0)
        vis = tl.load(vis_ptr + pid).to(tl.int32)
        vis_clamped = tl.minimum(tl.maximum(vis, 0), W)
        out_row_ptr = out_ptr + pid * stride_out_row
        if vis_clamped <= K:
            k_offs = tl.arange(0, BLOCK_K)
            vals = tl.where(k_offs < vis_clamped, k_offs, -1)
            tl.store(out_row_ptr + k_offs, vals, mask=k_offs < K)
            return

        row_ptr = logits_ptr + pid * stride_l_row
        lo = tl.full([], 0, dtype=tl.uint32)
        hi = tl.full([], 0xFFFFFFFF, dtype=tl.uint32)
        sign_bit = tl.full([], 0x80000000, dtype=tl.uint32)
        all_ones = tl.full([], 0xFFFFFFFF, dtype=tl.uint32)
        for _ in tl.static_range(32):
            mid = lo + ((hi - lo) >> 1)
            cnt_gt = tl.zeros([], dtype=tl.int32)
            for off in range(0, W, BLOCK_W):
                cols = off + tl.arange(0, BLOCK_W)
                valid = cols < vis_clamped
                val = tl.load(row_ptr + cols, mask=valid, other=float("-inf")).to(tl.float32)
                val = tl.where(val == val, val, float("-inf"))
                val = tl.where(val == 0.0, 0.0, val)
                u = tl.cast(val, tl.uint32, bitcast=True)
                key = tl.where((u & sign_bit) != 0, u ^ all_ones, u ^ sign_bit)
                cnt_gt += tl.sum((valid & (key > mid)).to(tl.int32), axis=0)
            take_hi = cnt_gt >= K
            lo = tl.where(take_hi, mid + 1, lo)
            hi = tl.where(take_hi, hi, mid)

        thresh = lo
        base_gt = tl.zeros([], dtype=tl.int32)
        for off in range(0, W, BLOCK_W):
            cols = off + tl.arange(0, BLOCK_W)
            valid = cols < vis_clamped
            val = tl.load(row_ptr + cols, mask=valid, other=float("-inf")).to(tl.float32)
            val = tl.where(val == val, val, float("-inf"))
            val = tl.where(val == 0.0, 0.0, val)
            u = tl.cast(val, tl.uint32, bitcast=True)
            key = tl.where((u & sign_bit) != 0, u ^ all_ones, u ^ sign_bit)
            is_gt = valid & (key > thresh)
            rank = base_gt + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
            tl.store(out_row_ptr + rank, cols, mask=is_gt & (rank < K))
            base_gt += tl.sum(is_gt.to(tl.int32), axis=0)

        base_eq = base_gt
        for off in range(0, W, BLOCK_W):
            cols = off + tl.arange(0, BLOCK_W)
            valid = cols < vis_clamped
            val = tl.load(row_ptr + cols, mask=valid, other=float("-inf")).to(tl.float32)
            val = tl.where(val == val, val, float("-inf"))
            val = tl.where(val == 0.0, 0.0, val)
            u = tl.cast(val, tl.uint32, bitcast=True)
            key = tl.where((u & sign_bit) != 0, u ^ all_ones, u ^ sign_bit)
            is_eq = valid & (key == thresh)
            rank = base_eq + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
            tl.store(out_row_ptr + rank, cols, mask=is_eq & (rank < K))
            base_eq += tl.sum(is_eq.to(tl.int32), axis=0)

    _AMDA_QSA_TOPK_KERNEL = _amda_qsa_topk_kernel
    return _AMDA_QSA_TOPK_KERNEL


def vllm_qsa_topk(logits, visible_blocks, block_indices, topk_workspace, block_topk, max_blocks=None):
    import torch
    b = logits.shape[0]
    w = logits.shape[1]
    k = int(block_topk)
    if b == 0 or k == 0:
        return
    if w == 0:
        block_indices.fill_(-1)
        return
    if (
        logits.is_cuda
        and logits.stride(-1) == 1
        and block_indices.stride(-1) == 1
        and os.environ.get("AMDA_DISABLE_TRITON_QSA_TOPK") != "1"
    ):
        try:
            kernel = _get_amda_qsa_topk_kernel()
            block_k = max(64, 1 << (k - 1).bit_length())
            kernel[(b,)](
                logits,
                visible_blocks,
                block_indices,
                logits.stride(0),
                block_indices.stride(0),
                w,
                K=k,
                BLOCK_K=block_k,
                BLOCK_W=1024,
                num_warps=4,
            )
            return
        except Exception:
            pass
    vis = visible_blocks.to(torch.int32).unsqueeze(1)
    cols = torch.arange(w, device=logits.device, dtype=torch.int32).unsqueeze(0)
    safe_logits = logits.float().nan_to_num(nan=-1e30, neginf=-1e30).masked_fill(cols >= vis, float("-inf"))
    k_eff = min(k, w)
    _, idx = torch.topk(safe_logits, k_eff, dim=-1, largest=True, sorted=True)
    slots = torch.arange(k_eff, device=logits.device, dtype=torch.int32).unsqueeze(0)
    out_valid = idx.to(torch.int32).masked_fill(slots >= vis, -1)
    if k_eff == k:
        block_indices.copy_(out_valid)
    else:
        block_indices[:, :k_eff].copy_(out_valid)
        block_indices[:, k_eff:].fill_(-1)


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


_AMDA_GROUP_QUANT_FP8_1WG_KERNEL = None


def _get_amda_group_quant_fp8_1wg_kernel():
    global _AMDA_GROUP_QUANT_FP8_1WG_KERNEL
    if _AMDA_GROUP_QUANT_FP8_1WG_KERNEL is not None:
        return _AMDA_GROUP_QUANT_FP8_1WG_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _amda_group_quant_fp8_1wg_kernel(
        out_ptr, s_ptr, inp_ptr, in_rs, out_rs, sst, ssg, eps, fp8_min, fp8_max,
        NG: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)[:, None]
        c = tl.arange(0, 128)[None, :]
        m = g < NG
        offs = g * 128 + c
        x = tl.load(inp_ptr + row * in_rs + offs, mask=m, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax, eps) / fp8_max
        q = tl.clamp(x / scale[:, None], fp8_min, fp8_max).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * out_rs + offs, q, mask=m)
        g1 = tl.arange(0, BLOCK_G)
        tl.store(s_ptr + row * sst + g1 * ssg, scale, mask=g1 < NG)

    _AMDA_GROUP_QUANT_FP8_1WG_KERNEL = _amda_group_quant_fp8_1wg_kernel
    return _AMDA_GROUP_QUANT_FP8_1WG_KERNEL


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
    fp8_e4m3 = getattr(torch, "float8_e4m3fn", None)
    fp8_fnuz = getattr(torch, "float8_e4m3fnuz", None)
    fp8_dts = tuple(dt for dt in (fp8_e4m3, fp8_fnuz) if dt is not None)
    is_fnuz = bool(fp8_fnuz is not None and output_q.dtype == fp8_fnuz)
    eff_max = min(float(fp8_max), 240.0) if is_fnuz else float(fp8_max)
    eff_min = max(float(fp8_min), -240.0) if is_fnuz else float(fp8_min)
    if (
        os.environ.get("AMDA_DISABLE_TRITON_GROUP_QUANT") != "1"
        and (num_tokens >= 16 or (is_fnuz and num_tokens >= 1 and num_groups >= 16))
        and gs == 128
        and (hidden % 128) == 0
        and 1 <= num_groups <= 64
        and not scale_ue8m0
        and eff_max > 0.0
        and fp8_dts
        and getattr(inp_c, "is_cuda", False)
        and getattr(output_q, "is_cuda", False)
        and getattr(s_view, "is_cuda", False)
        and output_q.stride(-1) == 1
        and (inp_c.ndim <= 2 or inp_c.is_contiguous())
        and (output_q.ndim <= 2 or output_q.is_contiguous())
        and (output_s.ndim == 2 or output_s.is_contiguous())
        and inp_c.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and output_q.dtype in fp8_dts
        and s_view.dtype == torch.float32
    ):
        try:
            out_rs = output_q.stride(-2) if output_q.ndim >= 2 and num_tokens > 1 else hidden
            block_g = 1 << (num_groups - 1).bit_length()
            num_warps = 8 if num_tokens < 16 else (2 if block_g <= 8 else (4 if block_g <= 32 else 8))
            _get_amda_group_quant_fp8_1wg_kernel()[(num_tokens,)](
                output_q, s_view, inp_c,
                int(in_rs), int(out_rs), int(sst), int(ssg),
                float(eps), eff_min, eff_max,
                NG=num_groups, BLOCK_G=block_g, num_warps=num_warps,
            )
            return output_q, output_s
        except Exception:
            pass
    dt = _torch_dtype_code(torch, inp_c.dtype) | _fp8_quant_dtype_flags(torch, output_q, fp8_max=fp8_max)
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
    return_attn_probs=False, alibi_slopes=None, dropout_p=0.0, out=None, return_softmax_lse=False,
    **kwargs
):
    import torch
    wl, wr = window_size if window_size is not None else (-1, -1)
    out_arg = out if out is not None else kwargs.get("out")
    return_lse = bool(return_attn_probs or return_softmax_lse)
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
                    q_t, k_t, v_t, out=out_arg, alibi_slopes=alibi_slopes, p_dropout=dropout_p,
                    softmax_scale=softmax_scale, is_causal=causal,
                    window_size_left=wl, window_size_right=wr, softcap=softcap,
                )
                ctx.save_for_backward(q_t, k_t, v_t, out_t, lse_t)
                return (out_t, lse_t) if return_lse else out_t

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

    out_res, lse, _, _ = flash_attn_fwd(
        q, k, v, out=out_arg, alibi_slopes=alibi_slopes, p_dropout=dropout_p,
        softmax_scale=softmax_scale, is_causal=causal,
        window_size_left=wl, window_size_right=wr, softcap=softcap,
    )
    return (out_res, lse) if return_lse else out_res


def fa3_flash_attn_varlen_func(
    q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None, max_seqlen_k=None,
    dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0,
    alibi_slopes=None, deterministic=False, return_attn_probs=False, block_table=None,
    leftpad_k=None, seqused_q=None, seqused_k=None, out=None, return_softmax_lse=False,
    **kwargs
):
    import torch
    if isinstance(cu_seqlens_q, int) and not isinstance(cu_seqlens_k, int):
        max_seqlen_q, cu_seqlens_q, max_seqlen_k, cu_seqlens_k = (
            cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
        )
    max_seqlen_q = int(max_seqlen_q or 0)
    max_seqlen_k = int(max_seqlen_k or 0)
    out_arg = out if out is not None else kwargs.get("out")
    return_lse = bool(return_attn_probs or return_softmax_lse)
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
                    q=q_t, k=k_t, v=v_t, out=out_arg,
                    cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                    seqused_k=seqused_k, leftpad_k=leftpad_k, block_table=None,
                    alibi_slopes=alibi_slopes, max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
                    p_dropout=dropout_p, softmax_scale=softmax_scale, is_causal=causal,
                    window_size_left=wl, window_size_right=wr, softcap=softcap,
                )
                ctx.save_for_backward(q_t, k_t, v_t, out_t, lse_t)
                return (out_t, lse_t) if return_lse else out_t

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

    out_res, lse, _, _ = flash_attn_varlen_fwd(
        q=q, k=k, v=v, out=out_arg,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        seqused_k=seqused_k, leftpad_k=leftpad_k, block_table=block_table,
        alibi_slopes=alibi_slopes, max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
        p_dropout=dropout_p, softmax_scale=softmax_scale, is_causal=causal,
        window_size_left=wl, window_size_right=wr, softcap=softcap,
    )
    return (out_res, lse) if return_lse else out_res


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
# 4. Native AMDA Triton Backend (in-wheel AMD LLVM -> COv5 HSACO -> libcuda.so.1)
# ============================================================================

_AMDA_TRITON_TEST_UTILS_FACTORY = None
_AMDA_TRITON_DRIVER_INSTANCE = None
_AMDA_TRITON_NATIVE = None
_AMDA_TRITON_SELECTION_LOCK = threading.Lock()
_AMDA_CUDA_FALLBACK_DRIVER = None
_AMDA_TRITON_FALLBACK_LOCK = threading.Lock()
_AMDA_IN_AUTOTUNE = threading.local()
_AMDA_STRIPPED_LOGGED = set()
_AMDA_NVIDIA_ONLY_KWARGS = (
    "maxnreg",
    "warp_specialize",
    "num_consumer_groups",
    "num_buffers_warp_spec",
    "enable_warp_specialization",
    "cluster_dims",
    "tma_barriers",
)

_AMDA_TRITON_UTILS_C_SRC = r"""
#define PY_SSIZE_T_CLEAN
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <Python.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;

enum {
  AMDA_CUDA_SUCCESS = 0,
  AMDA_CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0,
  AMDA_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3,
  AMDA_CU_FUNC_ATTRIBUTE_NUM_REGS = 4,
  AMDA_CU_POINTER_ATTRIBUTE_DEVICE_POINTER = 3,
};

typedef struct {
  int max_shared_mem;
  int max_num_regs;
  int multiprocessor_count;
  int sm_clock_rate;
  int mem_clock_rate;
  int mem_bus_width;
  int warp_size;
  int max_threads_per_sm;
  int cooperative_launch;
  char arch[64];
} AmdaAmdDeviceProps;

typedef struct {
  uint32_t words[20];
} AmdaTDMDescriptor;

typedef struct {
  PyObject_HEAD
  AmdaTDMDescriptor desc;
} PyTDMDescriptorObject;

static PyObject *PyTDMDescriptor_new(PyTypeObject *type, PyObject *args,
                                     PyObject *kw) {
  (void)args;
  (void)kw;
  PyTDMDescriptorObject *self =
      (PyTDMDescriptorObject *)type->tp_alloc(type, 0);
  if (!self) {
    return NULL;
  }
  memset(&self->desc, 0, sizeof(self->desc));
  return (PyObject *)self;
}

static void PyTDMDescriptor_dealloc(PyTDMDescriptorObject *self) {
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyTypeObject PyTDMDescriptorType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "amda_triton_utils.PyTDMDescriptor",
    .tp_basicsize = sizeof(PyTDMDescriptorObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Host-side TDM descriptor stub for AMDA Triton backend",
    .tp_new = PyTDMDescriptor_new,
    .tp_dealloc = (destructor)PyTDMDescriptor_dealloc,
};

typedef enum {
  ARG_CONSTEXPR = 0,
  ARG_KERNEL = 1,
  ARG_TUPLE = 2,
} AmdaArgType;

typedef struct {
  PyObject_HEAD
  PyObject *nested_tuple;
  AmdaArgType type;
} PyKernelArgObject;

static void PyKernelArg_dealloc(PyKernelArgObject *self) {
  Py_XDECREF(self->nested_tuple);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static int PyKernelArg_init(PyKernelArgObject *self, PyObject *args,
                            PyObject *kwds) {
  static char *kwlist[] = {"nested_tuple", "type", NULL};
  PyObject *tup = NULL;
  int type_val = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|i", kwlist, &tup,
                                   &type_val)) {
    return -1;
  }
  Py_XINCREF(tup);
  Py_XSETREF(self->nested_tuple, tup);
  self->type = (AmdaArgType)type_val;
  return 0;
}

static PyTypeObject PyKernelArgType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "amda_triton_utils.PyKernelArg",
    .tp_basicsize = sizeof(PyKernelArgObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Kernel argument annotation for AMDA Triton backend",
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)PyKernelArg_init,
    .tp_dealloc = (destructor)PyKernelArg_dealloc,
};

struct AmdaSymbolTable {
  CUresult (*amda_get_device_amd_props)(int device, AmdaAmdDeviceProps *out);
  CUresult (*amda_module_load_data_sized)(CUmodule *module, const void *image,
                                          size_t image_size);
  CUresult (*cuInit)(unsigned int flags);
  CUresult (*cuCtxGetCurrent)(CUcontext *pctx);
  CUresult (*cuCtxGetDevice)(CUdevice *device);
  CUresult (*cuDeviceGet)(CUdevice *device, int ordinal);
  CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *pctx, CUdevice dev);
  CUresult (*cuCtxSetCurrent)(CUcontext ctx);
  CUresult (*cuGetErrorString)(CUresult error, const char **pStr);
  CUresult (*cuModuleGetFunction)(CUfunction *hfunc, CUmodule hmod,
                                  const char *name);
  CUresult (*cuModuleUnload)(CUmodule hmod);
  CUresult (*cuFuncGetAttribute)(int *pi, int attrib, CUfunction hfunc);
  CUresult (*cuPointerGetAttribute)(void *data, int attribute, CUdeviceptr ptr);
  CUresult (*cuLaunchKernel)(CUfunction f, unsigned int gridDimX,
                             unsigned int gridDimY, unsigned int gridDimZ,
                             unsigned int blockDimX, unsigned int blockDimY,
                             unsigned int blockDimZ,
                             unsigned int sharedMemBytes, CUstream hStream,
                             void **kernelParams, void **extra);
  CUresult (*cuLaunchCooperativeKernel)(
      CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
      unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
      unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
      void **kernelParams);
};

static struct AmdaSymbolTable g_amda;
static PyObject *g_data_ptr_str = NULL;
static PyObject *g_dtype_str = NULL;
static PyObject *g_untyped_storage_str = NULL;
static PyObject *g_size_str = NULL;
static PyObject *g_is_cuda_str = NULL;
static const char *g_amda_configured_path = "/*py_amda_libcuda_path*/";

static void *resolve_sym(void *lib, const char *name) {
  dlerror();
  return dlsym(lib, name);
}

static bool has_amda_props_sym(void *handle) {
  return handle != NULL && resolve_sym(handle, "amda_get_device_amd_props") != NULL;
}

static bool init_amda_symbols(void) {
  void *lib = NULL;
  void *cand = NULL;

  cand = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (has_amda_props_sym(cand)) {
    lib = cand;
  }
  if (lib == NULL && g_amda_configured_path[0] != '\0') {
    cand = dlopen(g_amda_configured_path, RTLD_LAZY | RTLD_NOLOAD);
    if (has_amda_props_sym(cand)) {
      lib = cand;
    }
  }
  if (lib == NULL && g_amda_configured_path[0] != '\0') {
    cand = dlopen(g_amda_configured_path, RTLD_LAZY | RTLD_LOCAL);
    if (has_amda_props_sym(cand)) {
      lib = cand;
    }
  }
  if (lib == NULL) {
    cand = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (has_amda_props_sym(cand)) {
      lib = cand;
    }
  }
  if (lib == NULL && dlsym(RTLD_DEFAULT, "amda_get_device_amd_props") != NULL) {
    lib = RTLD_DEFAULT;
  }
  if (lib == NULL) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "AMDA Triton backend could not locate libcuda.so.1 exporting amda_get_device_amd_props");
    return false;
  }

#define AMDA_LOAD_REQ(sym)                                                     \
  do {                                                                         \
    void *fn_ptr = resolve_sym(lib, #sym);                                     \
    if (fn_ptr == NULL) {                                                      \
      PyErr_Format(PyExc_RuntimeError,                                         \
                   "AMDA Triton backend missing required symbol '%s'", #sym);  \
      return false;                                                            \
    }                                                                          \
    memcpy(&g_amda.sym, &fn_ptr, sizeof(fn_ptr));                              \
  } while (0)

#define AMDA_LOAD_OPT(sym)                                                     \
  do {                                                                         \
    void *fn_ptr = resolve_sym(lib, #sym);                                     \
    memcpy(&g_amda.sym, &fn_ptr, sizeof(fn_ptr));                              \
  } while (0)

  AMDA_LOAD_REQ(amda_get_device_amd_props);
  AMDA_LOAD_REQ(amda_module_load_data_sized);
  AMDA_LOAD_REQ(cuInit);
  AMDA_LOAD_REQ(cuCtxGetCurrent);
  AMDA_LOAD_OPT(cuCtxGetDevice);
  AMDA_LOAD_REQ(cuDeviceGet);
  AMDA_LOAD_REQ(cuDevicePrimaryCtxRetain);
  AMDA_LOAD_REQ(cuCtxSetCurrent);
  AMDA_LOAD_REQ(cuGetErrorString);
  AMDA_LOAD_REQ(cuModuleGetFunction);
  AMDA_LOAD_REQ(cuModuleUnload);
  AMDA_LOAD_REQ(cuFuncGetAttribute);
  AMDA_LOAD_REQ(cuPointerGetAttribute);
  AMDA_LOAD_REQ(cuLaunchKernel);
  AMDA_LOAD_REQ(cuLaunchCooperativeKernel);

#undef AMDA_LOAD_REQ
#undef AMDA_LOAD_OPT
  return true;
}

static bool amda_check(CUresult rc, const char *op) {
  if (rc == AMDA_CUDA_SUCCESS) {
    return true;
  }
  const char *msg = "unknown error";
  const char *err_str = NULL;
  if (g_amda.cuGetErrorString != NULL &&
      g_amda.cuGetErrorString(rc, &err_str) == AMDA_CUDA_SUCCESS &&
      err_str != NULL) {
    msg = err_str;
  }
  PyErr_Format(PyExc_RuntimeError, "Triton Error [AMDA]: %s failed (code=%d): %s",
               op, rc, msg);
  return false;
}

static PyObject *getDeviceProperties(PyObject *self, PyObject *args) {
  (void)self;
  int device_id = 0;
  if (!PyArg_ParseTuple(args, "i", &device_id)) {
    return NULL;
  }
  AmdaAmdDeviceProps props;
  memset(&props, 0, sizeof(props));
  if (!amda_check(g_amda.amda_get_device_amd_props(device_id, &props),
                  "amda_get_device_amd_props")) {
    return NULL;
  }
  props.arch[sizeof(props.arch) - 1] = '\0';
  return Py_BuildValue(
      "{s:i, s:i, s:i, s:i, s:i, s:i, s:s, s:i, s:i, s:i}",
      "max_shared_mem", props.max_shared_mem,
      "max_num_regs", props.max_num_regs,
      "multiprocessor_count", props.multiprocessor_count,
      "sm_clock_rate", props.sm_clock_rate,
      "mem_clock_rate", props.mem_clock_rate,
      "mem_bus_width", props.mem_bus_width,
      "arch", props.arch,
      "warpSize", props.warp_size,
      "max_threads_per_sm", props.max_threads_per_sm,
      "cooperativeLaunch", props.cooperative_launch);
}

static PyObject *loadBinary(PyObject *self, PyObject *args) {
  (void)self;
  const char *name = NULL;
  const char *data = NULL;
  Py_ssize_t data_size = 0;
  int shared = 0;
  int device = 0;
  if (!PyArg_ParseTuple(args, "ss#ii", &name, &data, &data_size, &shared,
                        &device)) {
    return NULL;
  }
  (void)shared;
  if (data_size <= 0) {
    PyErr_SetString(PyExc_ValueError, "HSACO binary image must be non-empty");
    return NULL;
  }

  CUcontext prev_ctx = NULL;
  bool restore_ctx = false;
  CUresult ctx_rc = g_amda.cuCtxGetCurrent(&prev_ctx);
  if (ctx_rc != AMDA_CUDA_SUCCESS || prev_ctx == NULL) {
    if (!amda_check(g_amda.cuInit(0), "cuInit")) {
      return NULL;
    }
    CUdevice dev = 0;
    CUcontext target_ctx = NULL;
    if (!amda_check(g_amda.cuDeviceGet(&dev, device), "cuDeviceGet") ||
        !amda_check(g_amda.cuDevicePrimaryCtxRetain(&target_ctx, dev),
                    "cuDevicePrimaryCtxRetain") ||
        !amda_check(g_amda.cuCtxSetCurrent(target_ctx), "cuCtxSetCurrent")) {
      return NULL;
    }
  } else if (g_amda.cuCtxGetDevice != NULL) {
    CUdevice cur_dev = -1;
    if (g_amda.cuCtxGetDevice(&cur_dev) == AMDA_CUDA_SUCCESS &&
        cur_dev != device) {
      CUdevice dev = 0;
      CUcontext target_ctx = NULL;
      if (!amda_check(g_amda.cuDeviceGet(&dev, device), "cuDeviceGet") ||
          !amda_check(g_amda.cuDevicePrimaryCtxRetain(&target_ctx, dev),
                      "cuDevicePrimaryCtxRetain") ||
          !amda_check(g_amda.cuCtxSetCurrent(target_ctx), "cuCtxSetCurrent")) {
        return NULL;
      }
      restore_ctx = true;
    }
  }

  CUmodule mod = NULL;
  CUfunction fun = NULL;
  if (!amda_check(g_amda.amda_module_load_data_sized(&mod, data,
                                                     (size_t)data_size),
                  "amda_module_load_data_sized")) {
    if (restore_ctx) {
      (void)g_amda.cuCtxSetCurrent(prev_ctx);
    }
    return NULL;
  }
  if (!amda_check(g_amda.cuModuleGetFunction(&fun, mod, name),
                  "cuModuleGetFunction")) {
    (void)g_amda.cuModuleUnload(mod);
    if (restore_ctx) {
      (void)g_amda.cuCtxSetCurrent(prev_ctx);
    }
    return NULL;
  }

  int n_regs = 0;
  int n_spills = 0;
  int n_max_threads = 0;
  (void)g_amda.cuFuncGetAttribute(&n_regs, AMDA_CU_FUNC_ATTRIBUTE_NUM_REGS,
                                  fun);
  (void)g_amda.cuFuncGetAttribute(&n_spills,
                                  AMDA_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fun);
  (void)g_amda.cuFuncGetAttribute(
      &n_max_threads, AMDA_CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fun);
  n_spills /= 4;

  if (restore_ctx) {
    (void)g_amda.cuCtxSetCurrent(prev_ctx);
  }
  return Py_BuildValue("(KKiii)", (unsigned long long)(uintptr_t)mod,
                       (unsigned long long)(uintptr_t)fun, n_regs, n_spills,
                       n_max_threads);
}

static PyObject *unloadModule(PyObject *self, PyObject *args) {
  (void)self;
  unsigned long long mod_val = 0;
  if (!PyArg_ParseTuple(args, "K", &mod_val)) {
    return NULL;
  }
  if (!amda_check(g_amda.cuModuleUnload((CUmodule)(uintptr_t)mod_val),
                  "cuModuleUnload")) {
    return NULL;
  }
  Py_RETURN_NONE;
}

static PyObject *createTDMDescriptor(PyObject *self, PyObject *args) {
  (void)self;
  (void)args;
  PyErr_SetString(
      PyExc_NotImplementedError,
      "TDM descriptors are only used on gfx1250+ and are not yet implemented on AMDA Triton backend");
  return NULL;
}

static uint16_t float32_to_float16_bits(float value) {
  uint32_t bits = 0;
  memcpy(&bits, &value, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  uint32_t exp = (bits >> 23) & 0xFFu;
  uint32_t mant = bits & 0x007FFFFFu;

  if (exp == 0xFFu) {
    if (mant != 0) {
      uint16_t qnan = (uint16_t)((mant >> 13) | 0x0200u);
      return (uint16_t)(sign | 0x7C00u | qnan);
    }
    return (uint16_t)(sign | 0x7C00u);
  }

  int32_t new_exp = (int32_t)exp - 127 + 15;
  if (new_exp >= 31) {
    return (uint16_t)(sign | 0x7C00u);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) {
      return (uint16_t)sign;
    }
    mant |= 0x00800000u;
    uint32_t shift = (uint32_t)(14 - new_exp);
    uint32_t half_mant = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t midpoint = 1u << (shift - 1u);
    if (rem > midpoint || (rem == midpoint && (half_mant & 1u) != 0)) {
      half_mant += 1u;
    }
    return (uint16_t)(sign | half_mant);
  }

  uint32_t half_mant = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0)) {
    half_mant += 1u;
    if (half_mant == 0x0400u) {
      half_mant = 0;
      new_exp += 1;
      if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
      }
    }
  }
  return (uint16_t)(sign | ((uint32_t)new_exp << 10) | half_mant);
}

typedef union {
  CUdeviceptr ptr;
  int8_t i8;
  int16_t i16;
  int32_t i32;
  int64_t i64;
  uint8_t u8;
  uint16_t u16;
  uint32_t u32;
  uint64_t u64;
  AmdaTDMDescriptor tdm;
} AmdaArgSlot;

typedef bool (*ExtractorFunc)(void *ptr, PyObject *obj);

static bool extractPointer(void *ptr, PyObject *obj) {
  CUdeviceptr dev_ptr = 0;
  if (obj == Py_None) {
    memcpy(ptr, &dev_ptr, sizeof(dev_ptr));
    return true;
  }
  if (PyLong_Check(obj)) {
    unsigned long long raw = PyLong_AsUnsignedLongLong(obj);
    if (PyErr_Occurred()) {
      return false;
    }
    dev_ptr = (CUdeviceptr)raw;
    memcpy(ptr, &dev_ptr, sizeof(dev_ptr));
    return true;
  }
  PyObject *ret = PyObject_CallMethodNoArgs(obj, g_data_ptr_str);
  if (!ret) {
    PyErr_SetString(
        PyExc_TypeError,
        "Pointer argument must be either uint64 or have data_ptr method");
    return false;
  }
  if (!PyLong_Check(ret)) {
    Py_DECREF(ret);
    PyErr_SetString(PyExc_TypeError,
                    "data_ptr method of Pointer object must return 64-bit int");
    return false;
  }
  unsigned long long raw = PyLong_AsUnsignedLongLong(ret);
  Py_DECREF(ret);
  if (PyErr_Occurred()) {
    return false;
  }
  dev_ptr = (CUdeviceptr)raw;
  if (dev_ptr != 0) {
    CUdeviceptr checked = 0;
    CUresult rc = g_amda.cuPointerGetAttribute(
        &checked, AMDA_CU_POINTER_ATTRIBUTE_DEVICE_POINTER, dev_ptr);
    if (rc != AMDA_CUDA_SUCCESS) {
      PyErr_Format(PyExc_ValueError,
                   "Pointer argument (0x%llx) cannot be accessed from Triton (cpu tensor?)",
                   (unsigned long long)dev_ptr);
      return false;
    }
    dev_ptr = checked;
  }
  memcpy(ptr, &dev_ptr, sizeof(dev_ptr));
  return true;
}

static bool extractI8(void *ptr, PyObject *obj) {
  int8_t v = (int8_t)PyLong_AsLong(obj);
  memcpy(ptr, &v, sizeof(v));
  return PyErr_Occurred() == NULL;
}

static bool extractI16(void *ptr, PyObject *obj) {
  int16_t v = (int16_t)PyLong_AsLong(obj);
  memcpy(ptr, &v, sizeof(v));
  return PyErr_Occurred() == NULL;
}

static bool extractI32(void *ptr, PyObject *obj) {
  int32_t v = (int32_t)PyLong_AsLong(obj);
  memcpy(ptr, &v, sizeof(v));
  return PyErr_Occurred() == NULL;
}

static bool extractI64(void *ptr, PyObject *obj) {
  int64_t v = (int64_t)PyLong_AsLongLong(obj);
  memcpy(ptr, &v, sizeof(v));
  return PyErr_Occurred() == NULL;
}

static bool extractU8(void *ptr, PyObject *obj) {
  uint8_t v = (uint8_t)PyLong_AsUnsignedLong(obj);
  memcpy(ptr, &v, sizeof(v));
  return PyErr_Occurred() == NULL;
}

static bool extractU16(void *ptr, PyObject *obj) {
  uint16_t v = (uint16_t)PyLong_AsUnsignedLong(obj);
  memcpy(ptr, &v, sizeof(v));
  return PyErr_Occurred() == NULL;
}

static bool extractU32(void *ptr, PyObject *obj) {
  uint32_t v = (uint32_t)PyLong_AsUnsignedLong(obj);
  memcpy(ptr, &v, sizeof(v));
  return PyErr_Occurred() == NULL;
}

static bool extractU64(void *ptr, PyObject *obj) {
  uint64_t v = (uint64_t)PyLong_AsUnsignedLongLong(obj);
  memcpy(ptr, &v, sizeof(v));
  return PyErr_Occurred() == NULL;
}

static bool extractFP16(void *ptr, PyObject *obj) {
  double d = PyFloat_AsDouble(obj);
  if (PyErr_Occurred()) {
    return false;
  }
  uint16_t h = float32_to_float16_bits((float)d);
  memcpy(ptr, &h, sizeof(h));
  return true;
}

static bool extractBF16(void *ptr, PyObject *obj) {
  double d = PyFloat_AsDouble(obj);
  if (PyErr_Occurred()) {
    return false;
  }
  float f = (float)d;
  uint32_t bits = 0;
  memcpy(&bits, &f, sizeof(bits));
  uint16_t bf = (uint16_t)(bits >> 16);
  memcpy(ptr, &bf, sizeof(bf));
  return true;
}

static bool extractFP32(void *ptr, PyObject *obj) {
  double d = PyFloat_AsDouble(obj);
  if (PyErr_Occurred()) {
    return false;
  }
  float f = (float)d;
  memcpy(ptr, &f, sizeof(f));
  return true;
}

static bool extractFP64(void *ptr, PyObject *obj) {
  double d = PyFloat_AsDouble(obj);
  if (PyErr_Occurred()) {
    return false;
  }
  memcpy(ptr, &d, sizeof(d));
  return true;
}

static bool extractTDMDescriptor(void *ptr, PyObject *obj) {
  if (!PyObject_TypeCheck(obj, &PyTDMDescriptorType)) {
    PyErr_Format(PyExc_TypeError,
                 "object must be of type PyTDMDescriptor, got %s",
                 Py_TYPE(obj)->tp_name);
    return false;
  }
  PyTDMDescriptorObject *tdm_obj = (PyTDMDescriptorObject *)obj;
  memcpy(ptr, &tdm_obj->desc, sizeof(tdm_obj->desc));
  return true;
}

typedef struct {
  ExtractorFunc extract;
  const char *name[2];
} AmdaExtractor;

typedef enum {
  EXTRACTOR_UNKNOWN_INDEX = 0,
  EXTRACTOR_POINTER_INDEX = 1,
  EXTRACTOR_INT8_INDEX = 2,
  EXTRACTOR_INT16_INDEX = 3,
  EXTRACTOR_INT32_INDEX = 4,
  EXTRACTOR_INT64_INDEX = 5,
  EXTRACTOR_UINT8_INDEX = 6,
  EXTRACTOR_UINT16_INDEX = 7,
  EXTRACTOR_UINT32_INDEX = 8,
  EXTRACTOR_UINT64_INDEX = 9,
  EXTRACTOR_FP16_INDEX = 10,
  EXTRACTOR_BF16_INDEX = 11,
  EXTRACTOR_FP32_INDEX = 12,
  EXTRACTOR_FP64_INDEX = 13,
  EXTRACTOR_TDMDESC_INDEX = 14,
  EXTRACTOR_TYPE_COUNT
} ExtractorTypeIndex;

static const AmdaExtractor g_extractors[EXTRACTOR_TYPE_COUNT] = {
    [EXTRACTOR_UNKNOWN_INDEX] = {NULL, {NULL, NULL}},
    [EXTRACTOR_POINTER_INDEX] = {extractPointer, {NULL, NULL}},
    [EXTRACTOR_INT8_INDEX] = {extractI8, {"i8", NULL}},
    [EXTRACTOR_INT16_INDEX] = {extractI16, {"i16", NULL}},
    [EXTRACTOR_INT32_INDEX] = {extractI32, {"i1", "i32"}},
    [EXTRACTOR_INT64_INDEX] = {extractI64, {"i64", NULL}},
    [EXTRACTOR_UINT8_INDEX] = {extractU8, {"u8", NULL}},
    [EXTRACTOR_UINT16_INDEX] = {extractU16, {"u16", NULL}},
    [EXTRACTOR_UINT32_INDEX] = {extractU32, {"u1", "u32"}},
    [EXTRACTOR_UINT64_INDEX] = {extractU64, {"u64", NULL}},
    [EXTRACTOR_FP16_INDEX] = {extractFP16, {"fp16", NULL}},
    [EXTRACTOR_BF16_INDEX] = {extractBF16, {"bf16", NULL}},
    [EXTRACTOR_FP32_INDEX] = {extractFP32, {"fp32", "f32"}},
    [EXTRACTOR_FP64_INDEX] = {extractFP64, {"fp64", NULL}},
    [EXTRACTOR_TDMDESC_INDEX] = {extractTDMDescriptor, {"tensordesc", NULL}},
};

static ExtractorTypeIndex getExtractorIndex(PyObject *type_obj) {
  Py_ssize_t type_len = 0;
  const char *type_bytes = PyUnicode_AsUTF8AndSize(type_obj, &type_len);
  if (!type_bytes) {
    return EXTRACTOR_UNKNOWN_INDEX;
  }
  if (type_len < 2) {
    PyErr_Format(PyExc_RuntimeError, "Unexpected data type: %R", type_obj);
    return EXTRACTOR_UNKNOWN_INDEX;
  }
  if (type_bytes[0] == '*') {
    return EXTRACTOR_POINTER_INDEX;
  }
  for (int i = EXTRACTOR_INT8_INDEX; i < EXTRACTOR_TYPE_COUNT; ++i) {
    for (int j = 0; j < 2; ++j) {
      if (g_extractors[i].name[j] != NULL &&
          strcmp(type_bytes, g_extractors[i].name[j]) == 0) {
        return (ExtractorTypeIndex)i;
      }
    }
  }
  PyErr_Format(PyExc_RuntimeError, "Unknown data type: %R", type_obj);
  return EXTRACTOR_UNKNOWN_INDEX;
}

static PyObject *buildSignatureMetadata(PyObject *self, PyObject *args) {
  (void)self;
  PyObject *signature = NULL;
  if (!PyArg_ParseTuple(args, "O", &signature)) {
    return NULL;
  }
  PyObject *fast_sig = PySequence_Fast(
      signature, "Expected kernel_arg_types to be a sequence or iterable");
  if (!fast_sig) {
    return NULL;
  }
  Py_ssize_t sig_len = PySequence_Fast_GET_SIZE(fast_sig);
  PyObject **items = PySequence_Fast_ITEMS(fast_sig);
  PyObject *ret_bytes = PyBytes_FromStringAndSize(NULL, sig_len);
  if (!ret_bytes) {
    Py_DECREF(fast_sig);
    return NULL;
  }
  char *buf = PyBytes_AS_STRING(ret_bytes);
  for (Py_ssize_t i = 0; i < sig_len; ++i) {
    ExtractorTypeIndex idx = getExtractorIndex(items[i]);
    if (idx == EXTRACTOR_UNKNOWN_INDEX) {
      Py_DECREF(fast_sig);
      Py_DECREF(ret_bytes);
      return NULL;
    }
    buf[i] = (char)(uint8_t)idx;
  }
  Py_DECREF(fast_sig);
  return ret_bytes;
}

static bool extractArgs(PyObject **final_list, Py_ssize_t *list_idx,
                        Py_ssize_t max_args, PyObject *kernel_args,
                        PyObject *arg_annotations) {
  PyObject *fast_annotations = PySequence_Fast(
      arg_annotations, "Expected arg_annotations to be a sequence or iterable");
  if (!fast_annotations) {
    return false;
  }
  PyObject *fast_args = PySequence_Fast(
      kernel_args, "Expected kernel_args to be a sequence or iterable");
  if (!fast_args) {
    Py_DECREF(fast_annotations);
    return false;
  }

  Py_ssize_t num_annotations = PySequence_Fast_GET_SIZE(fast_annotations);
  Py_ssize_t num_raw_args = PySequence_Fast_GET_SIZE(fast_args);
  PyObject **annotations = PySequence_Fast_ITEMS(fast_annotations);
  PyObject **raw_args = PySequence_Fast_ITEMS(fast_args);
  bool ok = true;
  Py_ssize_t arg_idx = 0;

  for (Py_ssize_t i = 0; i < num_annotations; ++i) {
    if (!PyObject_TypeCheck(annotations[i], &PyKernelArgType)) {
      PyErr_SetString(PyExc_TypeError,
                      "arg_annotations entries must be PyKernelArg instances");
      ok = false;
      break;
    }
    if (arg_idx >= num_raw_args) {
      PyErr_SetString(PyExc_ValueError,
                      "Not enough kernel arguments for arg_annotations");
      ok = false;
      break;
    }
    PyKernelArgObject *ann = (PyKernelArgObject *)annotations[i];
    switch (ann->type) {
    case ARG_KERNEL:
      if (*list_idx >= max_args) {
        PyErr_SetString(PyExc_ValueError,
                        "Too many flattened kernel arguments for signature");
        ok = false;
      } else {
        final_list[(*list_idx)++] = raw_args[arg_idx++];
      }
      break;
    case ARG_TUPLE:
      if (!extractArgs(final_list, list_idx, max_args, raw_args[arg_idx++],
                       ann->nested_tuple)) {
        ok = false;
      }
      break;
    case ARG_CONSTEXPR:
      arg_idx++;
      break;
    default:
      PyErr_SetString(PyExc_ValueError, "Unknown PyKernelArg type");
      ok = false;
      break;
    }
    if (!ok) {
      break;
    }
  }

  Py_DECREF(fast_annotations);
  Py_DECREF(fast_args);
  return ok;
}

static bool launchHook(PyObject *hook, PyObject *metadata) {
  if (hook != Py_None) {
    PyObject *ret = PyObject_CallOneArg(hook, metadata);
    if (!ret) {
      return false;
    }
    Py_DECREF(ret);
  }
  return true;
}

static PyObject *launchKernel(PyObject *self, PyObject *args) {
  (void)self;
  int launch_cooperative_grid = 0;
  int gridX = 0, gridY = 0, gridZ = 0;
  unsigned long long stream_val = 0;
  unsigned long long fn_val = 0;
  PyObject *global_scratch_obj = NULL;
  PyObject *profile_scratch_obj = NULL;
  int num_warps = 0, num_ctas = 0, shared_memory = 0;
  PyObject *launch_metadata = NULL;
  PyObject *launch_enter_hook = NULL;
  PyObject *launch_exit_hook = NULL;
  int warp_size = 0;
  PyObject *arg_annotations = NULL;
  Py_buffer signature;
  PyObject *kernel_args = NULL;

  if (!PyArg_ParseTuple(args, "piiiKKOO(iii)OOOiOy*O",
                        &launch_cooperative_grid, &gridX, &gridY, &gridZ,
                        &stream_val, &fn_val, &global_scratch_obj,
                        &profile_scratch_obj, &num_warps, &num_ctas,
                        &shared_memory, &launch_metadata, &launch_enter_hook,
                        &launch_exit_hook, &warp_size, &arg_annotations,
                        &signature, &kernel_args)) {
    return NULL;
  }

  PyObject *stack_args[64];
  void *stack_params[64];
  AmdaArgSlot stack_slots[64];
  PyObject **args_heap = NULL;
  void **params_heap = NULL;
  AmdaArgSlot *slots_heap = NULL;
  PyObject *result = NULL;

  if (!launchHook(launch_enter_hook, launch_metadata)) {
    goto cleanup;
  }

  Py_ssize_t num_args = signature.len;
  if (num_args < 0 || num_args > (Py_ssize_t)((SIZE_MAX / sizeof(void *)) - 2)) {
    PyErr_SetString(PyExc_ValueError, "Invalid Triton signature length");
    goto cleanup;
  }
  Py_ssize_t num_params = num_args + 2;

  PyObject **args_data = stack_args;
  void **params = stack_params;
  AmdaArgSlot *slots = stack_slots;
  if (num_params > 64) {
    if (num_args > 0) {
      args_heap = (PyObject **)calloc((size_t)num_args, sizeof(PyObject *));
    }
    params_heap = (void **)calloc((size_t)num_params, sizeof(void *));
    slots_heap = (AmdaArgSlot *)calloc((size_t)num_params, sizeof(AmdaArgSlot));
    if ((num_args > 0 && args_heap == NULL) || params_heap == NULL ||
        slots_heap == NULL) {
      PyErr_NoMemory();
      goto cleanup;
    }
    args_data = args_heap;
    params = params_heap;
    slots = slots_heap;
  }

  Py_ssize_t list_idx = 0;
  if (!extractArgs(args_data, &list_idx, num_args, kernel_args,
                   arg_annotations)) {
    goto cleanup;
  }
  if (list_idx != num_args) {
    PyErr_Format(PyExc_RuntimeError,
                 "Flattened argument count mismatch: got %zd, expected %zd",
                 list_idx, num_args);
    goto cleanup;
  }

  const uint8_t *extractor_data = (const uint8_t *)signature.buf;
  for (Py_ssize_t i = 0; i < num_args; ++i) {
    uint8_t idx = extractor_data[i];
    if (idx >= EXTRACTOR_TYPE_COUNT || g_extractors[idx].extract == NULL) {
      PyErr_Format(PyExc_RuntimeError, "Invalid argument extractor index: %u",
                   (unsigned)idx);
      goto cleanup;
    }
    params[i] = &slots[i];
    if (!g_extractors[idx].extract(params[i], args_data[i])) {
      goto cleanup;
    }
  }

  params[num_args] = &slots[num_args];
  if (!extractPointer(params[num_args], global_scratch_obj)) {
    goto cleanup;
  }
  params[num_args + 1] = &slots[num_args + 1];
  if (!extractPointer(params[num_args + 1], profile_scratch_obj)) {
    goto cleanup;
  }

  if (gridX > 0 && gridY > 0 && gridZ > 0) {
    if (num_ctas > 1) {
      PyErr_SetString(
          PyExc_RuntimeError,
          "num_ctas > 1 cluster launch is not supported on AMDA Triton backend");
      goto cleanup;
    }
    unsigned int block_x = (unsigned int)(warp_size * num_warps);
    CUstream stream = (CUstream)(uintptr_t)stream_val;
    CUfunction fn = (CUfunction)(uintptr_t)fn_val;
    CUresult rc;
    if (launch_cooperative_grid) {
      rc = g_amda.cuLaunchCooperativeKernel(
          fn, (unsigned int)gridX, (unsigned int)gridY, (unsigned int)gridZ,
          block_x, 1, 1, (unsigned int)shared_memory, stream, params);
      if (!amda_check(rc, "cuLaunchCooperativeKernel")) {
        goto cleanup;
      }
    } else {
      rc = g_amda.cuLaunchKernel(
          fn, (unsigned int)gridX, (unsigned int)gridY, (unsigned int)gridZ,
          block_x, 1, 1, (unsigned int)shared_memory, stream, params, NULL);
      if (!amda_check(rc, "cuLaunchKernel")) {
        goto cleanup;
      }
    }
  }

  if (!launchHook(launch_exit_hook, launch_metadata)) {
    goto cleanup;
  }
  Py_INCREF(Py_None);
  result = Py_None;

cleanup:
  free(args_heap);
  free(params_heap);
  free(slots_heap);
  PyBuffer_Release(&signature);
  return result;
}

enum {
  AMDA_FAST_CONSTEXPR = 0,
  AMDA_FAST_PTR = 1,
  AMDA_FAST_BOOL = 2,
  AMDA_FAST_INT = 3,
  AMDA_FAST_FLOAT = 4,
};

enum {
  AMDA_FAST_FLAG_SPEC = 1,
  AMDA_FAST_FLAG_ALIGN = 2,
  AMDA_FAST_FLAG_EXPECT_ALIGN16 = 4,
  AMDA_FAST_FLAG_EXPECT_WITHIN_2GB = 8,
  AMDA_FAST_FLAG_HAS_DEFAULT = 16,
  AMDA_FAST_FLAG_EXPLICIT_ANN = 32,
};

enum {
  AMDA_FAST_ENTRY_BUF_OPS = 1,
};

static bool amda_fast_values_equal(PyObject *a, PyObject *b) {
  if (a == b) {
    return true;
  }
  if (Py_TYPE(a) != Py_TYPE(b)) {
    return false;
  }
  int eq = PyObject_RichCompareBool(a, b, Py_EQ);
  if (eq < 0) {
    PyErr_Clear();
    return false;
  }
  return eq == 1;
}

static PyObject *fastLaunchKernel(PyObject *self, PyObject *args) {
  (void)self;
  PyObject *entries = NULL;
  PyObject *grid_obj = NULL;
  unsigned long long stream_val = 0;
  PyObject *pos_args = NULL;
  PyObject *kwargs = NULL;
  PyObject *tensor_type = NULL;
  PyObject *param_type = NULL;
  int use_buffer_ops = 0;

  if (!PyArg_ParseTuple(args, "OOKOOOOi", &entries, &grid_obj, &stream_val,
                        &pos_args, &kwargs, &tensor_type, &param_type,
                        &use_buffer_ops)) {
    return NULL;
  }
  if (!PyList_CheckExact(entries) || !PyTuple_CheckExact(pos_args) ||
      !PyDict_CheckExact(kwargs)) {
    Py_RETURN_NONE;
  }

  bool grid_is_callable = false;
  long grid_dim[3] = {1, 1, 1};
  if (PyTuple_CheckExact(grid_obj)) {
    Py_ssize_t grid_len = PyTuple_GET_SIZE(grid_obj);
    if (grid_len < 1 || grid_len > 3) {
      Py_RETURN_NONE;
    }
    for (Py_ssize_t gi = 0; gi < grid_len; ++gi) {
      PyObject *gitem = PyTuple_GET_ITEM(grid_obj, gi);
      if (!PyLong_CheckExact(gitem)) {
        Py_RETURN_NONE;
      }
      long gv = PyLong_AsLong(gitem);
      if (gv == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        Py_RETURN_NONE;
      }
      if (gv < 0) {
        Py_RETURN_NONE;
      }
      grid_dim[gi] = gv;
    }
  } else if (PyCallable_Check(grid_obj)) {
    grid_is_callable = true;
  } else {
    Py_RETURN_NONE;
  }

  Py_ssize_t n_pos = PyTuple_GET_SIZE(pos_args);
  Py_ssize_t n_kw = PyDict_Size(kwargs);
  Py_ssize_t n_entries = PyList_GET_SIZE(entries);
  PyTypeObject *t_type =
      (tensor_type != Py_None && PyType_Check(tensor_type))
          ? (PyTypeObject *)tensor_type
          : NULL;
  PyTypeObject *p_type =
      (param_type != Py_None && PyType_Check(param_type))
          ? (PyTypeObject *)param_type
          : NULL;

  void *params[64];
  AmdaArgSlot slots[64];
  PyObject *bound_names[64];
  PyObject *bound_vals[64];

  for (Py_ssize_t ei = 0; ei < n_entries; ++ei) {
    PyObject *entry = PyList_GET_ITEM(entries, ei);
    if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 9) {
      continue;
    }
    PyObject *fn_obj = PyTuple_GET_ITEM(entry, 0);
    PyObject *block_x_obj = PyTuple_GET_ITEM(entry, 1);
    PyObject *shared_obj = PyTuple_GET_ITEM(entry, 2);
    PyObject *sig_obj = PyTuple_GET_ITEM(entry, 3);
    PyObject *specs_obj = PyTuple_GET_ITEM(entry, 4);
    PyObject *opts_obj = PyTuple_GET_ITEM(entry, 5);
    PyObject *kernel_obj = PyTuple_GET_ITEM(entry, 6);
    PyObject *eflags_obj = PyTuple_GET_ITEM(entry, 7);
    PyObject *gchecks_obj = PyTuple_GET_ITEM(entry, 8);

    if (!PyBytes_CheckExact(sig_obj) || !PyTuple_CheckExact(specs_obj) ||
        !PyTuple_CheckExact(opts_obj) || !PyLong_CheckExact(eflags_obj) ||
        !PyTuple_CheckExact(gchecks_obj)) {
      continue;
    }
    long eflags = PyLong_AsLong(eflags_obj);
    if (eflags == -1 && PyErr_Occurred()) {
      PyErr_Clear();
      continue;
    }
    if (((eflags & AMDA_FAST_ENTRY_BUF_OPS) != 0) != (use_buffer_ops != 0)) {
      continue;
    }

    Py_ssize_t sig_len = PyBytes_GET_SIZE(sig_obj);
    if (sig_len < 0 || sig_len > 62) {
      continue;
    }
    const uint8_t *sig_bytes = (const uint8_t *)PyBytes_AS_STRING(sig_obj);
    Py_ssize_t n_specs = PyTuple_GET_SIZE(specs_obj);
    Py_ssize_t n_opts = PyTuple_GET_SIZE(opts_obj);
    Py_ssize_t n_gchecks = PyTuple_GET_SIZE(gchecks_obj);
    if (n_pos > n_specs || n_specs > 64) {
      continue;
    }

    bool ok = true;
    for (Py_ssize_t gi = 0; gi < n_gchecks; ++gi) {
      PyObject *gc = PyTuple_GET_ITEM(gchecks_obj, gi);
      if (!PyTuple_CheckExact(gc) || PyTuple_GET_SIZE(gc) != 3) {
        ok = false;
        break;
      }
      PyObject *gdict = PyTuple_GET_ITEM(gc, 0);
      PyObject *gname = PyTuple_GET_ITEM(gc, 1);
      PyObject *gexp = PyTuple_GET_ITEM(gc, 2);
      if (!PyDict_CheckExact(gdict)) {
        ok = false;
        break;
      }
      PyObject *gcur = PyDict_GetItem(gdict, gname);
      if (gcur == NULL || (gcur != gexp && !amda_fast_values_equal(gcur, gexp))) {
        ok = false;
        break;
      }
    }
    if (!ok) {
      continue;
    }

    Py_ssize_t matched_kw = 0;
    Py_ssize_t karg_idx = 0;

    for (Py_ssize_t i = 0; i < n_specs; ++i) {
      PyObject *spec = PyTuple_GET_ITEM(specs_obj, i);
      if (!PyTuple_CheckExact(spec) || PyTuple_GET_SIZE(spec) != 5) {
        ok = false;
        break;
      }
      PyObject *name_obj = PyTuple_GET_ITEM(spec, 0);
      long kind = PyLong_AsLong(PyTuple_GET_ITEM(spec, 1));
      long flags = PyLong_AsLong(PyTuple_GET_ITEM(spec, 2));
      PyObject *expected_obj = PyTuple_GET_ITEM(spec, 3);
      PyObject *default_obj = PyTuple_GET_ITEM(spec, 4);
      if (PyErr_Occurred()) {
        PyErr_Clear();
        ok = false;
        break;
      }

      PyObject *arg_obj = NULL;
      if (i < n_pos) {
        if (n_kw > 0 && PyDict_GetItem(kwargs, name_obj) != NULL) {
          ok = false;
          break;
        }
        arg_obj = PyTuple_GET_ITEM(pos_args, i);
      } else {
        arg_obj = (n_kw > 0) ? PyDict_GetItem(kwargs, name_obj) : NULL;
        if (arg_obj != NULL) {
          matched_kw++;
        } else if (flags & AMDA_FAST_FLAG_HAS_DEFAULT) {
          arg_obj = default_obj;
        } else {
          ok = false;
          break;
        }
      }

      if (grid_is_callable) {
        bound_names[i] = name_obj;
        bound_vals[i] = arg_obj;
      }

      if (kind == AMDA_FAST_CONSTEXPR) {
        if (!amda_fast_values_equal(arg_obj, expected_obj)) {
          ok = false;
          break;
        }
        continue;
      }
      if (karg_idx >= sig_len) {
        ok = false;
        break;
      }
      uint8_t ext = sig_bytes[karg_idx];

      if (kind == AMDA_FAST_PTR) {
        if (ext != EXTRACTOR_POINTER_INDEX || t_type == NULL ||
            (Py_TYPE(arg_obj) != t_type &&
             (p_type == NULL || Py_TYPE(arg_obj) != p_type))) {
          ok = false;
          break;
        }
        PyObject *dt = PyObject_GetAttr(arg_obj, g_dtype_str);
        if (dt == NULL) {
          PyErr_Clear();
          ok = false;
          break;
        }
        bool dt_match = (dt == expected_obj);
        Py_DECREF(dt);
        if (!dt_match) {
          ok = false;
          break;
        }
        PyObject *dp = PyObject_CallMethodNoArgs(arg_obj, g_data_ptr_str);
        if (dp == NULL) {
          PyErr_Clear();
          ok = false;
          break;
        }
        if (!PyLong_CheckExact(dp)) {
          Py_DECREF(dp);
          ok = false;
          break;
        }
        unsigned long long raw_ptr = PyLong_AsUnsignedLongLong(dp);
        Py_DECREF(dp);
        if (PyErr_Occurred()) {
          PyErr_Clear();
          ok = false;
          break;
        }
        if (flags & AMDA_FAST_FLAG_SPEC) {
          if (flags & AMDA_FAST_FLAG_ALIGN) {
            bool aligned = ((raw_ptr & 15ULL) == 0);
            if (aligned != ((flags & AMDA_FAST_FLAG_EXPECT_ALIGN16) != 0)) {
              ok = false;
              break;
            }
          }
          if (use_buffer_ops) {
            PyObject *stor =
                PyObject_CallMethodNoArgs(arg_obj, g_untyped_storage_str);
            if (stor == NULL) {
              PyErr_Clear();
              ok = false;
              break;
            }
            PyObject *sz_obj = PyObject_CallMethodNoArgs(stor, g_size_str);
            Py_DECREF(stor);
            if (sz_obj == NULL) {
              PyErr_Clear();
              ok = false;
              break;
            }
            if (!PyLong_CheckExact(sz_obj)) {
              Py_DECREF(sz_obj);
              ok = false;
              break;
            }
            unsigned long long sz = PyLong_AsUnsignedLongLong(sz_obj);
            Py_DECREF(sz_obj);
            if (PyErr_Occurred()) {
              PyErr_Clear();
              ok = false;
              break;
            }
            bool within_2gb = (sz <= 2147483647ULL);
            if (within_2gb != ((flags & AMDA_FAST_FLAG_EXPECT_WITHIN_2GB) != 0)) {
              ok = false;
              break;
            }
          }
        }
        CUdeviceptr dev_ptr = (CUdeviceptr)raw_ptr;
        if (dev_ptr != 0) {
          PyObject *is_cuda_obj = PyObject_GetAttr(arg_obj, g_is_cuda_str);
          bool is_cuda_tensor = (is_cuda_obj == Py_True);
          Py_XDECREF(is_cuda_obj);
          if (is_cuda_obj == NULL) {
            PyErr_Clear();
          }
          if (!is_cuda_tensor) {
            CUdeviceptr checked = 0;
            if (g_amda.cuPointerGetAttribute(
                    &checked, AMDA_CU_POINTER_ATTRIBUTE_DEVICE_POINTER,
                    dev_ptr) != AMDA_CUDA_SUCCESS) {
              ok = false;
              break;
            }
            dev_ptr = checked;
          }
        }
        slots[karg_idx].ptr = dev_ptr;
        params[karg_idx] = &slots[karg_idx];
        karg_idx++;
      } else if (kind == AMDA_FAST_BOOL) {
        if (!PyBool_Check(arg_obj)) {
          ok = false;
          break;
        }
        if (ext == EXTRACTOR_UINT32_INDEX) {
          slots[karg_idx].u32 = (arg_obj == Py_True) ? 1u : 0u;
        } else if (ext == EXTRACTOR_INT32_INDEX) {
          slots[karg_idx].i32 = (arg_obj == Py_True) ? 1 : 0;
        } else {
          ok = false;
          break;
        }
        params[karg_idx] = &slots[karg_idx];
        karg_idx++;
      } else if (kind == AMDA_FAST_INT) {
        if (!PyLong_CheckExact(arg_obj)) {
          ok = false;
          break;
        }
        long long v = PyLong_AsLongLong(arg_obj);
        if (v == -1 && PyErr_Occurred()) {
          PyErr_Clear();
          ok = false;
          break;
        }
        if (flags & AMDA_FAST_FLAG_SPEC) {
          if (v == 1) {
            ok = false;
            break;
          }
          if (flags & AMDA_FAST_FLAG_ALIGN) {
            bool div16 = ((v & 15LL) == 0);
            if (div16 != ((flags & AMDA_FAST_FLAG_EXPECT_ALIGN16) != 0)) {
              ok = false;
              break;
            }
          }
        }
        bool fits_i32 = (v >= -2147483648LL && v <= 2147483647LL);
        if ((flags & AMDA_FAST_FLAG_EXPLICIT_ANN) == 0) {
          if (fits_i32 && ext != EXTRACTOR_INT32_INDEX) {
            ok = false;
            break;
          }
          if (!fits_i32 && ext != EXTRACTOR_INT64_INDEX) {
            ok = false;
            break;
          }
        }
        if (ext == EXTRACTOR_INT32_INDEX) {
          if (!fits_i32) {
            ok = false;
            break;
          }
          slots[karg_idx].i32 = (int32_t)v;
        } else if (ext == EXTRACTOR_INT64_INDEX) {
          slots[karg_idx].i64 = (int64_t)v;
        } else if (ext == EXTRACTOR_UINT32_INDEX) {
          if (v < 0 || v > 4294967295LL) {
            ok = false;
            break;
          }
          slots[karg_idx].u32 = (uint32_t)v;
        } else {
          ok = false;
          break;
        }
        params[karg_idx] = &slots[karg_idx];
        karg_idx++;
      } else if (kind == AMDA_FAST_FLOAT) {
        if (!PyFloat_CheckExact(arg_obj)) {
          ok = false;
          break;
        }
        double d = PyFloat_AsDouble(arg_obj);
        if (PyErr_Occurred()) {
          PyErr_Clear();
          ok = false;
          break;
        }
        if (ext == EXTRACTOR_FP32_INDEX) {
          float f = (float)d;
          memcpy(&slots[karg_idx].u32, &f, sizeof(f));
        } else if (ext == EXTRACTOR_FP64_INDEX) {
          memcpy(&slots[karg_idx].u64, &d, sizeof(d));
        } else if (ext == EXTRACTOR_FP16_INDEX) {
          uint16_t h = float32_to_float16_bits((float)d);
          memcpy(&slots[karg_idx].u16, &h, sizeof(h));
        } else if (ext == EXTRACTOR_BF16_INDEX) {
          float f = (float)d;
          uint32_t bits = 0;
          memcpy(&bits, &f, sizeof(bits));
          uint16_t bf = (uint16_t)(bits >> 16);
          memcpy(&slots[karg_idx].u16, &bf, sizeof(bf));
        } else {
          ok = false;
          break;
        }
        params[karg_idx] = &slots[karg_idx];
        karg_idx++;
      } else {
        ok = false;
        break;
      }
    }

    if (!ok || karg_idx != sig_len) {
      continue;
    }

    for (Py_ssize_t oi = 0; oi < n_opts; ++oi) {
      PyObject *pair = PyTuple_GET_ITEM(opts_obj, oi);
      if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2) {
        ok = false;
        break;
      }
      PyObject *ok_obj = PyTuple_GET_ITEM(pair, 0);
      PyObject *ov_obj = PyTuple_GET_ITEM(pair, 1);
      PyObject *got = (n_kw > 0) ? PyDict_GetItem(kwargs, ok_obj) : NULL;
      if (got == NULL || !amda_fast_values_equal(got, ov_obj)) {
        ok = false;
        break;
      }
      matched_kw++;
    }
    if (!ok || matched_kw != n_kw) {
      continue;
    }

    if (grid_is_callable) {
      PyObject *meta = PyDict_New();
      if (meta == NULL) {
        PyErr_Clear();
        Py_RETURN_NONE;
      }
      for (Py_ssize_t i = 0; i < n_specs; ++i) {
        if (PyDict_SetItem(meta, bound_names[i], bound_vals[i]) < 0) {
          PyErr_Clear();
          Py_DECREF(meta);
          Py_RETURN_NONE;
        }
      }
      for (Py_ssize_t oi = 0; oi < n_opts; ++oi) {
        PyObject *pair = PyTuple_GET_ITEM(opts_obj, oi);
        if (PyDict_SetItem(meta, PyTuple_GET_ITEM(pair, 0),
                           PyTuple_GET_ITEM(pair, 1)) < 0) {
          PyErr_Clear();
          Py_DECREF(meta);
          Py_RETURN_NONE;
        }
      }
      PyObject *gres = PyObject_CallOneArg(grid_obj, meta);
      Py_DECREF(meta);
      if (gres == NULL) {
        PyErr_Clear();
        Py_RETURN_NONE;
      }
      Py_ssize_t gl = 0;
      if (PyTuple_Check(gres)) {
        gl = PyTuple_GET_SIZE(gres);
      } else if (PyList_Check(gres)) {
        gl = PyList_GET_SIZE(gres);
      } else {
        Py_DECREF(gres);
        Py_RETURN_NONE;
      }
      if (gl < 1 || gl > 3) {
        Py_DECREF(gres);
        Py_RETURN_NONE;
      }
      grid_dim[0] = 1;
      grid_dim[1] = 1;
      grid_dim[2] = 1;
      for (Py_ssize_t gi = 0; gi < gl; ++gi) {
        PyObject *gitem = PyTuple_Check(gres) ? PyTuple_GET_ITEM(gres, gi)
                                              : PyList_GET_ITEM(gres, gi);
        if (!PyLong_Check(gitem)) {
          Py_DECREF(gres);
          Py_RETURN_NONE;
        }
        long gv = PyLong_AsLong(gitem);
        if ((gv == -1 && PyErr_Occurred()) || gv < 0) {
          PyErr_Clear();
          Py_DECREF(gres);
          Py_RETURN_NONE;
        }
        grid_dim[gi] = gv;
      }
      Py_DECREF(gres);
    }

    unsigned long long fn_val = PyLong_AsUnsignedLongLong(fn_obj);
    unsigned long block_x = PyLong_AsUnsignedLong(block_x_obj);
    unsigned long shared_mem = PyLong_AsUnsignedLong(shared_obj);
    if (PyErr_Occurred()) {
      PyErr_Clear();
      continue;
    }

    slots[sig_len].ptr = 0;
    params[sig_len] = &slots[sig_len];
    slots[sig_len + 1].ptr = 0;
    params[sig_len + 1] = &slots[sig_len + 1];

    if (grid_dim[0] > 0 && grid_dim[1] > 0 && grid_dim[2] > 0) {
      CUresult rc = g_amda.cuLaunchKernel(
          (CUfunction)(uintptr_t)fn_val, (unsigned int)grid_dim[0],
          (unsigned int)grid_dim[1], (unsigned int)grid_dim[2],
          (unsigned int)block_x, 1, 1, (unsigned int)shared_mem,
          (CUstream)(uintptr_t)stream_val, params, NULL);
      if (rc != AMDA_CUDA_SUCCESS) {
        Py_RETURN_NONE;
      }
    }
    Py_INCREF(kernel_obj);
    return kernel_obj;
  }

  Py_RETURN_NONE;
}

static PyMethodDef ModuleMethods[] = {
    {"load_binary", loadBinary, METH_VARARGS,
     "Load COv5 HSACO binary into AMDA CUDA driver"},
    {"unload_module", unloadModule, METH_VARARGS,
     "Unload loaded HSACO module"},
    {"get_device_properties", getDeviceProperties, METH_VARARGS,
     "Query AMD device properties from AMDA libcuda.so.1"},
    {"create_tdm_descriptor", createTDMDescriptor, METH_VARARGS,
     "TDM descriptor stub (not implemented on AMDA)"},
    {"build_signature_metadata", buildSignatureMetadata, METH_VARARGS,
     "Build compact extractor table for Triton launch"},
    {"launch", launchKernel, METH_VARARGS,
     "Launch compiled COv5 HSACO kernel via AMDA CUDA driver"},
    {"fast_launch", fastLaunchKernel, METH_VARARGS,
     "Fast cached eager Triton kernel launcher"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef ModuleDef = {
    PyModuleDef_HEAD_INIT,
    "amda_triton_utils",
    "AMDA clean-room Triton launch driver over libcuda.so.1",
    -1,
    ModuleMethods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit_amda_triton_utils(void) {
  if (!init_amda_symbols()) {
    return NULL;
  }
  if (PyType_Ready(&PyTDMDescriptorType) < 0 ||
      PyType_Ready(&PyKernelArgType) < 0) {
    return NULL;
  }
  g_data_ptr_str = PyUnicode_InternFromString("data_ptr");
  g_dtype_str = PyUnicode_InternFromString("dtype");
  g_untyped_storage_str = PyUnicode_InternFromString("untyped_storage");
  g_size_str = PyUnicode_InternFromString("size");
  g_is_cuda_str = PyUnicode_InternFromString("is_cuda");
  if (g_data_ptr_str == NULL || g_dtype_str == NULL ||
      g_untyped_storage_str == NULL || g_size_str == NULL ||
      g_is_cuda_str == NULL) {
    return NULL;
  }
  PyObject *m = PyModule_Create(&ModuleDef);
  if (m == NULL) {
    return NULL;
  }
  Py_INCREF(&PyTDMDescriptorType);
  if (PyModule_AddObject(m, "PyTDMDescriptor",
                         (PyObject *)&PyTDMDescriptorType) < 0) {
    Py_DECREF(&PyTDMDescriptorType);
    Py_DECREF(m);
    return NULL;
  }
  Py_INCREF(&PyKernelArgType);
  if (PyModule_AddObject(m, "PyKernelArg", (PyObject *)&PyKernelArgType) < 0) {
    Py_DECREF(&PyKernelArgType);
    Py_DECREF(m);
    return NULL;
  }
  if (PyModule_AddIntConstant(m, "ARG_CONSTEXPR", ARG_CONSTEXPR) < 0 ||
      PyModule_AddIntConstant(m, "ARG_KERNEL", ARG_KERNEL) < 0 ||
      PyModule_AddIntConstant(m, "ARG_TUPLE", ARG_TUPLE) < 0) {
    Py_DECREF(m);
    return NULL;
  }
  return m;
}
"""


def _trace_triton(msg):
    if os.environ.get("AMDA_TRACE_TRITON_BACKEND") == "1":
        sys.stderr.write(f"[amda_triton] {msg}\n")


def _escape_c_str(s):
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


_AMDA_LIBCUDA_PATH_CACHE = {}
_AMDA_TRITON_CODEGEN_CACHE = {}


def _find_amda_libcuda_path():
    cache_key = (os.environ.get("AMDA_LIB_DIR", "").strip(), DEFAULT_AMDA_LIB_DIR)
    cached = _AMDA_LIBCUDA_PATH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    candidates = []
    seen = set()

    def _add(path):
        if path and path not in seen and os.path.isfile(path):
            seen.add(path)
            candidates.append(path)

    if os.path.isfile("/proc/self/maps"):
        try:
            with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 6:
                        p = parts[-1]
                        base = os.path.basename(p)
                        if base in ("libcuda.so.1", "libamda_cuda.so", "libamda_cuda.dylib"):
                            _add(p)
        except OSError:
            pass

    for d in cache_key:
        if not d:
            continue
        for name in ("libcuda.so.1", "libamda_cuda.so", "libamda_cuda.dylib"):
            _add(os.path.join(d, name))

    for cand in candidates:
        try:
            mode = getattr(os, "RTLD_LAZY", 1) | getattr(os, "RTLD_LOCAL", 0)
            lib = ctypes.CDLL(cand, mode=mode)
            if hasattr(lib, "amda_get_device_amd_props"):
                _AMDA_LIBCUDA_PATH_CACHE[cache_key] = cand
                return cand
        except OSError:
            continue
    return None


def _find_triton_amd_codegen():
    cached = _AMDA_TRITON_CODEGEN_CACHE.get("path")
    if cached is not None:
        return cached

    lib_name = "libtriton_amd_codegen.dylib" if sys.platform == "darwin" else "libtriton_amd_codegen.so"
    here = os.path.dirname(os.path.abspath(__file__))
    local_cand = os.path.join(here, "triton", "backends", "amd", "lib", lib_name)
    if os.path.isfile(local_cand):
        _AMDA_TRITON_CODEGEN_CACHE["path"] = local_cand
        return local_cand
    try:
        spec = importlib.util.find_spec("triton.backends.amd")
    except Exception:
        spec = None
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            cand = os.path.join(loc, "lib", lib_name)
            if os.path.isfile(cand):
                _AMDA_TRITON_CODEGEN_CACHE["path"] = cand
                return cand
    return None


def _amda_probe_triton_target(arch):
    import subprocess
    from triton._C import libtriton

    # HIPBackend.supports_target only checks "hip". ConvertWarpPipeline checks
    # the architecture even on an empty module. Isolate MLIR's native stderr
    # and load just this wheel's extension, without site hooks or a JIT cache.
    probe = """
import sys
try:
    sys.path.insert(0, sys.argv[1])
    from libtriton import amd, ir
    ctx = ir.context()
    pm = ir.pass_manager(ctx)
    add_pass = amd.passes.ttgpuir.add_warp_pipeline_conversion
    mod = ir.builder(ctx).create_module()
except Exception as exc:
    sys.stderr.write(f"AMDA_PROBE_API_ERROR:{type(exc).__name__}:{exc}\\n")
    sys.exit(2)
add_pass(pm, sys.argv[2])
pm.run(mod, "amda_probe")
"""
    result = subprocess.run(
        [sys.executable, "-ISB", "-c", probe, os.path.dirname(libtriton.__file__), arch],
        env={k: v for k, v in os.environ.items() if not k.startswith(("MLIR_", "TRITON_"))},
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=30,
    )
    if result.returncode == 0:
        return True
    err_text = (result.stderr or "").strip()
    if result.returncode == 2 or "AMDA_PROBE_API_ERROR:" in err_text:
        _trace_triton(
            f"Triton target probe API mismatch for {arch}; keeping native backend ({err_text[:240]})"
        )
        return True
    if err_text:
        _trace_triton(f"Triton target probe rejected {arch}: {err_text[:240]}")
    return False


def _decode_kfd_isa_target(ver):
    ver = int(ver)
    if ver <= 0:
        return ""
    major = ver // 10000
    minor = (ver // 100) % 100
    step = ver % 100
    if major < 9 or major > 15:
        return ""
    exact = {
        90008: "gfx908",
        90010: "gfx90a",
        90402: "gfx942",
        90500: "gfx950",
        100300: "gfx1030",
        110000: "gfx1100",
        110001: "gfx1101",
        110002: "gfx1102",
        110003: "gfx1103",
        110500: "gfx1150",
        110501: "gfx1151",
        120000: "gfx1200",
        120001: "gfx1201",
    }
    if ver in exact:
        return exact[ver]
    if major == 9:
        if minor == 0:
            return "gfx908" if step <= 9 else "gfx90a"
        return "gfx942" if minor <= 4 else "gfx950"
    if major == 10:
        return "gfx1030"
    if major == 11:
        return "gfx1151" if minor == 5 else "gfx1100"
    return "gfx1201"


def _amda_detect_triton_target_arches(
    libcuda=None,
    nodes_glob="/sys/class/kfd/kfd/topology/nodes/*/properties",
):
    if _AMDA_TRITON_TEST_UTILS_FACTORY is not None:
        first = _amda_inductor_amd_props(0)
        if not first:
            return None, "cannot read device 0 properties"
        count = getattr(_AMDA_TRITON_TEST_UTILS_FACTORY(), "get_device_count", lambda: 1)()
        arches = []
        for device in range(count):
            props = first if device == 0 else _amda_inductor_amd_props(device)
            if not props:
                return None, f"cannot read device {device} properties"
            arch = str(props["arch"]).split(":", 1)[0].strip()
            if arch and arch not in arches:
                arches.append(arch)
        return (arches, None) if arches else (None, "cannot determine device arch")

    forced = os.environ.get("AMDA_FORCE_GFX_ARCH", "").strip()
    if forced:
        return [forced.split(":", 1)[0].strip()], None
    if os.environ.get("AMDA_BACKEND", "").strip().lower() == "mock":
        mock_arch = os.environ.get("AMDA_MOCK_ARCH", "gfx942").strip().split(":", 1)[0].strip()
        return [mock_arch or "gfx942"], None

    # Read KFD sysfs topology directly so importing torch._inductor does not open /dev/kfd.
    sysfs_arches = []
    for path in sorted(glob.glob(nodes_glob)):
        try:
            simd_count = 0
            gfx_ver = 0
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 2:
                        continue
                    if parts[0] == "simd_count":
                        simd_count = int(parts[1])
                    elif parts[0] == "gfx_target_version":
                        gfx_ver = int(parts[1])
            if simd_count > 0 and gfx_ver > 0:
                arch = _decode_kfd_isa_target(gfx_ver)
                if arch and arch not in sysfs_arches:
                    sysfs_arches.append(arch)
        except Exception:
            continue
    if sysfs_arches:
        return sysfs_arches, None

    if not libcuda:
        return None, "missing AMDA libcuda"
    first = _amda_inductor_amd_props(0)
    if not first:
        return None, "cannot read device 0 properties"
    mode = getattr(os, "RTLD_LAZY", 1) | getattr(os, "RTLD_LOCAL", 0)
    lib = ctypes.CDLL(libcuda, mode=mode)
    get_count = lib.cuDeviceGetCount
    get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get_count.restype = ctypes.c_int
    n = ctypes.c_int()
    if get_count(ctypes.byref(n)) != 0 or n.value < 1:
        return None, "cannot enumerate AMDA devices"
    arches = []
    for device in range(n.value):
        props = first if device == 0 else _amda_inductor_amd_props(device)
        if not props:
            return None, f"cannot read device {device} properties"
        arch = str(props["arch"]).split(":", 1)[0].strip()
        if arch and arch not in arches:
            arches.append(arch)
    return (arches, None) if arches else (None, "cannot determine device arch")


def _amda_triton_skip_reason():
    if os.environ.get("AMDA_DISABLE_TRITON_BACKEND") == "1":
        return "AMDA_DISABLE_TRITON_BACKEND=1"
    selected = os.environ.get("TRITON_DEFAULT_BACKEND", "").strip().lower()
    if selected and selected not in ("amd", "hip"):
        return f"TRITON_DEFAULT_BACKEND={selected}"
    libcuda = None
    if _AMDA_TRITON_TEST_UTILS_FACTORY is None:
        if not _find_triton_amd_codegen():
            return "missing Triton AMD codegen library"
        libcuda = _find_amda_libcuda_path()
        if not libcuda:
            return "missing AMDA libcuda"
    if selected:
        return None

    arches, err = _amda_detect_triton_target_arches(libcuda=libcuda)
    if err:
        return err
    for arch in arches:
        if not _amda_probe_triton_target(arch):
            return f"Triton AMD target probe failed for {arch}"
    return None


def _amda_native_triton_available():
    global _AMDA_TRITON_NATIVE
    if _AMDA_TRITON_NATIVE and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") == "1":
        return False
    if _AMDA_TRITON_NATIVE is None:
        with _AMDA_TRITON_SELECTION_LOCK:
            if _AMDA_TRITON_NATIVE is None:
                try:
                    reason = _amda_triton_skip_reason()
                except Exception as exc:
                    reason = f"target detection failed ({exc})"
                _AMDA_TRITON_NATIVE = reason is None
                if reason:
                    _trace_triton(f"skipping native AMDA Triton backend: {reason}")
    return _AMDA_TRITON_NATIVE


class AmdaTritonUtils:
    def __new__(cls):
        if not hasattr(cls, "_instance"):
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        if _AMDA_TRITON_TEST_UTILS_FACTORY is not None:
            mod = _AMDA_TRITON_TEST_UTILS_FACTORY()
        else:
            from triton.runtime.build import compile_module_from_src
            libcuda_path = _find_amda_libcuda_path() or ""
            src = _AMDA_TRITON_UTILS_C_SRC.replace(
                "/*py_amda_libcuda_path*/",
                _escape_c_str(libcuda_path),
                1,
            )
            libs = ["dl"] if sys.platform.startswith("linux") else []
            mod = compile_module_from_src(
                src=src,
                name="amda_triton_utils",
                include_dirs=[],
                libraries=libs,
            )
        self.load_binary = mod.load_binary
        self.unload_module = mod.unload_module
        self.get_device_properties = mod.get_device_properties
        self.create_tdm_descriptor = mod.create_tdm_descriptor
        self.launch = mod.launch
        self.fast_launch = getattr(mod, "fast_launch", None)
        self.build_signature_metadata = mod.build_signature_metadata

        import triton.backends.amd.driver as amd_driver
        amd_driver.PyTDMDescriptor = mod.PyTDMDescriptor
        amd_driver.PyKernelArg = mod.PyKernelArg
        amd_driver.ARG_CONSTEXPR = mod.ARG_CONSTEXPR
        amd_driver.ARG_KERNEL = mod.ARG_KERNEL
        amd_driver.ARG_TUPLE = mod.ARG_TUPLE
        self._initialized = True


def _get_or_create_amda_triton_driver():
    global _AMDA_TRITON_DRIVER_INSTANCE
    if _AMDA_TRITON_DRIVER_INSTANCE is not None:
        return _AMDA_TRITON_DRIVER_INSTANCE

    import triton.backends.amd.driver as amd_driver
    from triton.backends.driver import GPUDriver
    hip_driver_cls = amd_driver.HIPDriver

    class AmdaTritonDriver(hip_driver_cls):
        __amda_native_triton__ = True

        def __init__(self):
            GPUDriver.__init__(self)
            self.utils = AmdaTritonUtils()
            self.launcher_cls = amd_driver.HIPLauncher

        @staticmethod
        def is_active():
            return _amda_native_triton_available()

    inst = AmdaTritonDriver()
    _AMDA_TRITON_DRIVER_INSTANCE = inst
    _trace_triton("activated native AMDA Triton driver (in-wheel AMD LLVM -> COv5 HSACO -> libcuda.so.1)")
    return inst


def _patch_triton_runtime_driver(mod):
    if getattr(mod, "__amda_triton_driver_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TRITON_BACKEND") == "1":
        return mod
    orig_create = getattr(mod, "_create_driver", None)
    if orig_create is None:
        return mod

    def _amda_create_driver():
        if _amda_native_triton_available():
            return _get_or_create_amda_triton_driver()
        return orig_create()

    mod._create_driver = _amda_create_driver
    drv_cfg = getattr(mod, "driver", None)
    cur_default = getattr(drv_cfg, "_default", None)
    if cur_default is not None and not getattr(cur_default, "__amda_native_triton__", False):
        if _amda_native_triton_available():
            inst = _get_or_create_amda_triton_driver()
            drv_cfg._default = inst
            drv_cfg.set_active(inst)
    mod.__amda_triton_driver_shimmed__ = True
    _trace_triton("patched triton.runtime.driver")
    return mod


def _patch_triton_amd_compiler(mod):
    if getattr(mod, "__amda_triton_compiler_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TRITON_BACKEND") == "1":
        return mod
    hip_backend = getattr(mod, "HIPBackend", None)
    if hip_backend is None:
        return mod
    orig_get_module_map = getattr(hip_backend, "get_module_map", None)
    if orig_get_module_map is None:
        return mod

    def _amda_get_module_map(self):
        if not _amda_native_triton_available():
            return orig_get_module_map(self)
        mapping = dict(orig_get_module_map(self))
        hip_libdev = mapping.get("triton.language.extra.libdevice")
        if hip_libdev is None:
            from triton.language.extra.hip import libdevice as hip_libdev
            mapping["triton.language.extra.libdevice"] = hip_libdev
        mapping["triton.language.extra.cuda.libdevice"] = hip_libdev
        return mapping

    hip_backend.get_module_map = _amda_get_module_map
    orig_parse_options = getattr(hip_backend, "parse_options", None)
    if callable(orig_parse_options):
        def _amda_parse_options(self, options):
            if not _amda_native_triton_available():
                return orig_parse_options(self, options)
            opts = dict(options) if isinstance(options, dict) else options
            want_sched = os.environ.get("AMDA_TRITON_SCHED_VARIANT", "").strip()
            if (
                not want_sched
                and isinstance(opts, dict)
                and opts.get("num_stages") == 1
                and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1"
            ):
                want_sched = "local"
            if (
                want_sched
                and want_sched != "0"
                and isinstance(opts, dict)
                and "instruction_sched_variant" not in opts
                and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1"
            ):
                try:
                    import inspect
                    sig = inspect.signature(orig_parse_options)
                    accepts = False
                    if "options" in sig.parameters:
                        hip_opts_cls = getattr(mod, "HIPOptions", None)
                        if hip_opts_cls is not None:
                            dc_fields = getattr(hip_opts_cls, "__dataclass_fields__", None)
                            if isinstance(dc_fields, dict) and "instruction_sched_variant" in dc_fields:
                                accepts = True
                    if accepts:
                        cand = dict(opts)
                        cand["instruction_sched_variant"] = want_sched
                        return orig_parse_options(self, cand)
                except Exception:
                    pass
            return orig_parse_options(self, opts)

        hip_backend.parse_options = _amda_parse_options
    if callable(getattr(hip_backend, "get_tensor_specialization", None)):
        try:
            from triton import knobs as _triton_knobs
            _amd_knobs = getattr(_triton_knobs, "amd", None)
        except Exception:
            _amd_knobs = None
        _torch_tensor_cls = [None]
        _MAX_INT32 = 2147483647

        def _amda_get_tensor_spec(arg, **kw):
            ret = "D" if (kw.get("align", False) and (arg.data_ptr() % 16 == 0)) else ""
            if _amd_knobs is not None and _amd_knobs.use_buffer_ops:
                _tcls = _torch_tensor_cls[0]
                if _tcls is None:
                    _tm = sys.modules.get("torch")
                    if _tm is None:
                        try:
                            import torch as _tm
                        except ImportError:
                            _tm = None
                    _tcls = getattr(_tm, "Tensor", None) if _tm is not None else None
                    if _tcls is not None:
                        _torch_tensor_cls[0] = _tcls
                if _tcls is not None and type(arg) is _tcls:
                    if arg.untyped_storage().size() <= _MAX_INT32:
                        ret += "S"
                elif hasattr(arg, "ptr_range"):
                    if arg.ptr_range() <= _MAX_INT32:
                        ret += "S"
                elif _tcls is not None and isinstance(arg, _tcls) and hasattr(arg, "untyped_storage"):
                    if arg.untyped_storage().size() <= _MAX_INT32:
                        ret += "S"
            return ret

        hip_backend.get_tensor_specialization = staticmethod(_amda_get_tensor_spec)
    mod.__amda_triton_compiler_shimmed__ = True
    _trace_triton("patched HIPBackend.get_module_map, parse_options & get_tensor_specialization")
    return mod


def _patch_triton_runtime_autotuner(mod):
    if getattr(mod, "__amda_triton_autotuner_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TRITON_BACKEND") == "1":
        return mod
    autotuner_cls = getattr(mod, "Autotuner", None)
    if autotuner_cls is None:
        return mod
    orig_bench = getattr(autotuner_cls, "_bench", None)
    if orig_bench is None:
        return mod

    def _amda_autotuner_bench(self, *args, config, **meta):
        if not _amda_native_triton_available():
            return orig_bench(self, *args, config=config, **meta)
        depth = getattr(_AMDA_IN_AUTOTUNE, "depth", 0)
        _AMDA_IN_AUTOTUNE.depth = depth + 1
        try:
            return orig_bench(self, *args, config=config, **meta)
        finally:
            _AMDA_IN_AUTOTUNE.depth = depth

    autotuner_cls._bench = _amda_autotuner_bench
    mod.__amda_triton_autotuner_shimmed__ = True
    _trace_triton("patched Autotuner._bench LDS-spill guard")
    return mod


def _get_cuda_fallback_driver():
    global _AMDA_CUDA_FALLBACK_DRIVER
    if _AMDA_CUDA_FALLBACK_DRIVER is None:
        from triton.backends.nvidia.driver import CudaDriver
        _AMDA_CUDA_FALLBACK_DRIVER = CudaDriver()
    return _AMDA_CUDA_FALLBACK_DRIVER


def _clear_triton_max_shared_mem_cache():
    comp_mod = sys.modules.get("triton.compiler.compiler")
    msm = getattr(comp_mod, "max_shared_mem", None) if comp_mod is not None else None
    if msm is not None and hasattr(msm, "cache_clear"):
        msm.cache_clear()


def _patch_triton_runtime_jit(mod):
    if getattr(mod, "__amda_triton_jit_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TRITON_BACKEND") == "1":
        return mod
    jit_cls = getattr(mod, "JITFunction", None)
    if jit_cls is None:
        return mod
    orig_run = getattr(jit_cls, "run", None)
    if orig_run is None:
        return mod

    _FAST_CONSTEXPR = 0
    _FAST_PTR = 1
    _FAST_BOOL = 2
    _FAST_INT = 3
    _FAST_FLOAT = 4
    _FAST_FLAG_SPEC = 1
    _FAST_FLAG_ALIGN = 2
    _FAST_FLAG_EXPECT_ALIGN16 = 4
    _FAST_FLAG_EXPECT_WITHIN_2GB = 8
    _FAST_FLAG_HAS_DEFAULT = 16
    _FAST_FLAG_EXPLICIT_ANN = 32
    _FAST_ENTRY_BUF_OPS = 1
    _MAX_INT32 = 2147483647
    _fast_state = {"drv_mod": None, "knobs_rt": None, "knobs_comp": None, "knobs_amd": None, "tensor_cls": None, "param_cls": None, "disable_fast": os.environ.get("AMDA_DISABLE_TRITON_FAST_LAUNCH") == "1", "out_of_res": None}

    def _get_fast_tensor_classes():
        tcls = _fast_state["tensor_cls"]
        pcls = _fast_state["param_cls"]
        if tcls is None:
            tmod = sys.modules.get("torch")
            if tmod is not None:
                tcls = getattr(tmod, "Tensor", None)
                if tcls is not None:
                    _fast_state["tensor_cls"] = tcls
                    nn_mod = getattr(tmod, "nn", None)
                    pcls = getattr(nn_mod, "Parameter", None) if nn_mod is not None else None
                    _fast_state["param_cls"] = pcls
        return tcls, pcls

    def _build_fast_entry(jit_fn, kernel, args, kwargs, dev, use_buf_ops):
        try:
            kparams = getattr(jit_fn, "params", None)
            if not kparams or len(kparams) > 64 or len(kwargs) > 64:
                return None
            if getattr(jit_fn, "pre_run_hooks", None) or getattr(jit_fn, "debug", None):
                return None
            ugv = getattr(jit_fn, "used_global_vals", None)
            global_checks = []
            if ugv:
                for (gname, _gid), (gval, gdict) in ugv.items():
                    if not isinstance(gname, str) or type(gdict) is not dict:
                        return None
                    global_checks.append((gdict, gname, gval))
            launcher = getattr(kernel, "run", None)
            if launcher is None or getattr(launcher, "launch_cooperative_grid", False):
                return None
            if int(getattr(launcher, "global_scratch_size", 0) or 0) != 0 or int(getattr(launcher, "profile_scratch_size", 0) or 0) != 0:
                return None
            meta = getattr(kernel, "metadata", None)
            if getattr(meta, "tensordesc_meta", None):
                return None
            packed_meta = getattr(kernel, "packed_metadata", None)
            if not isinstance(packed_meta, tuple) or len(packed_meta) != 3:
                return None
            num_warps, num_ctas, shared_mem = packed_meta
            if int(num_ctas) != 1:
                return None
            warp_size = int(getattr(launcher, "warp_size", 64) or 64)
            sig_bytes = getattr(launcher, "kernel_signature", None)
            fn_val = getattr(kernel, "function", None)
            if not isinstance(sig_bytes, bytes) or len(sig_bytes) > 62 or not isinstance(fn_val, int):
                return None
            dc = getattr(jit_fn, "device_caches", None)
            if dc is None or dev not in dc:
                return None
            _kcache, _kkcache, _target, backend, binder = dc[dev]
            bound_args, specialization, _opts = binder(*args, **kwargs)
            if len(bound_args) != len(kparams) or len(specialization) != len(kparams):
                return None
            import inspect as _inspect
            tcls, pcls = _get_fast_tensor_classes()
            specs = []
            param_names = set()
            karg_idx = 0
            sig_len = len(sig_bytes)
            for kp, sp in zip(kparams, specialization):
                pk = getattr(getattr(kp, "_param", None), "kind", None)
                if pk in (_inspect.Parameter.VAR_POSITIONAL, _inspect.Parameter.VAR_KEYWORD):
                    return None
                name = kp.name
                param_names.add(name)
                val = bound_args[name]
                sp_ty, sp_attr = sp
                flags = _FAST_FLAG_HAS_DEFAULT if kp.has_default else 0
                default_val = kp.default if kp.has_default else None
                if sp_ty == "constexpr" or kp.is_constexpr or val is None:
                    specs.append((name, _FAST_CONSTEXPR, flags, val, default_val))
                    continue
                if sp_attr is not None and not isinstance(sp_attr, str):
                    return None
                if not kp.do_not_specialize:
                    flags |= _FAST_FLAG_SPEC
                if not kp.do_not_specialize_on_alignment:
                    flags |= _FAST_FLAG_ALIGN
                if isinstance(sp_attr, str):
                    if "D" in sp_attr:
                        flags |= _FAST_FLAG_EXPECT_ALIGN16
                    if "S" in sp_attr:
                        flags |= _FAST_FLAG_EXPECT_WITHIN_2GB
                if karg_idx >= sig_len:
                    return None
                ext = sig_bytes[karg_idx]
                if tcls is not None and (type(val) is tcls or (pcls is not None and type(val) is pcls)):
                    if ext != 1:
                        return None
                    specs.append((name, _FAST_PTR, flags, val.dtype, default_val))
                    karg_idx += 1
                elif type(val) is bool:
                    if ext not in (4, 8):
                        return None
                    specs.append((name, _FAST_BOOL, flags, None, default_val))
                    karg_idx += 1
                elif type(val) is int:
                    if ext not in (4, 5, 8):
                        return None
                    if kp.annotation_type:
                        flags |= _FAST_FLAG_EXPLICIT_ANN
                    specs.append((name, _FAST_INT, flags, None, default_val))
                    karg_idx += 1
                elif type(val) is float:
                    if ext not in (10, 11, 12, 13):
                        return None
                    specs.append((name, _FAST_FLOAT, flags, None, default_val))
                    karg_idx += 1
                else:
                    return None
            if karg_idx != sig_len:
                return None
            opt_pairs = tuple((k, v) for k, v in kwargs.items() if k not in param_names)
            eflags = _FAST_ENTRY_BUF_OPS if use_buf_ops else 0
            return (int(fn_val), int(warp_size * int(num_warps)), int(shared_mem), sig_bytes, tuple(specs), opt_pairs, kernel, eflags, tuple(global_checks))
        except Exception:
            return None

    def _amda_jit_run(self, *args, grid, warmup, **kwargs):
        if not _amda_native_triton_available():
            return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        driver_mod = _fast_state["drv_mod"]
        if driver_mod is None:
            driver_mod = sys.modules.get("triton.runtime.driver")
            _fast_state["drv_mod"] = driver_mod
        drv_cfg = getattr(driver_mod, "driver", None) if driver_mod is not None else None
        active_drv = getattr(drv_cfg, "active", None) if drv_cfg is not None else None
        is_native_amda = bool(getattr(active_drv, "__amda_native_triton__", False))

        orig_kwargs = kwargs
        if is_native_amda and kwargs:
            strip_keys = getattr(self, "_amda_strip_keys", None)
            if strip_keys is None:
                arg_names = set(getattr(self, "arg_names", ()))
                strip_keys = frozenset(k for k in _AMDA_NVIDIA_ONLY_KWARGS if k not in arg_names)
                try:
                    self._amda_strip_keys = strip_keys
                except Exception:
                    pass
            if strip_keys:
                stripped = [k for k in strip_keys if k in kwargs]
                if stripped:
                    kwargs = {k: v for k, v in kwargs.items() if k not in strip_keys}
                    log_key = (getattr(self, "__name__", None), tuple(stripped))
                    if log_key not in _AMDA_STRIPPED_LOGGED:
                        _AMDA_STRIPPED_LOGGED.add(log_key)
                        _trace_triton(f"stripped NVIDIA-only kwargs {stripped} for {getattr(self, '__name__', self)}")
            auto_max = getattr(self, "_amda_auto_max_stages", None)
            by_warps = getattr(self, "_amda_auto_max_stages_by_warps", None)
            if by_warps is not None:
                nw_key = int(kwargs.get("num_warps") or 4)
                w_max = by_warps.get(nw_key)
                if w_max is not None and (auto_max is None or int(w_max) < int(auto_max)):
                    auto_max = w_max
            if auto_max is not None:
                cur_st = kwargs.get("num_stages")
                if cur_st is not None and int(cur_st) > int(auto_max):
                    if kwargs is orig_kwargs:
                        kwargs = dict(kwargs)
                    kwargs["num_stages"] = int(auto_max)

        fast_launch_fn = None
        fast_dev = None
        use_buf_ops = False
        if (
            is_native_amda
            and not warmup
            and not _fast_state["disable_fast"]
            and (type(grid) is tuple or callable(grid))
            and not getattr(self, "pre_run_hooks", None)
            and not getattr(self, "debug", None)
        ):
            utils_obj = getattr(active_drv, "utils", None)
            fast_launch_fn = getattr(utils_obj, "fast_launch", None)
            if fast_launch_fn is not None:
                k_rt = _fast_state["knobs_rt"]
                if k_rt is None:
                    triton_mod = sys.modules.get("triton")
                    k_root = getattr(triton_mod, "knobs", None) if triton_mod is not None else None
                    if k_root is not None:
                        k_rt = getattr(k_root, "runtime", None)
                        _fast_state["knobs_rt"] = k_rt
                        _fast_state["knobs_comp"] = getattr(k_root, "compilation", None)
                        _fast_state["knobs_amd"] = getattr(k_root, "amd", None)
                k_comp = _fast_state["knobs_comp"]
                k_amd = _fast_state["knobs_amd"]
                eh = k_rt.launch_enter_hook if k_rt is not None else True
                xh = k_rt.launch_exit_hook if k_rt is not None else True
                if (
                    k_rt is not None
                    and not k_rt.debug
                    and not (eh.calls if hasattr(eh, "calls") else eh)
                    and not (xh.calls if hasattr(xh, "calls") else xh)
                    and k_rt.add_stages_inspection_hook is None
                    and (k_comp is None or (not k_comp.instrumentation_mode and not k_comp.fpsan_homomorphic_casts and not k_comp.always_compile))
                ):
                    use_buf_ops = bool(k_amd is not None and k_amd.use_buffer_ops)
                    fast_dev = active_drv.get_current_device()
                    fast_map = getattr(self, "_amda_fast_cache", None)
                    entries = fast_map.get(fast_dev) if fast_map is not None else None
                    if entries:
                        stream_u64 = active_drv.get_current_stream(fast_dev)
                        tcls, pcls = _get_fast_tensor_classes()
                        hit = fast_launch_fn(entries, grid, stream_u64, args, kwargs, tcls, pcls, 1 if use_buf_ops else 0)
                        if hit is not None:
                            return hit
                else:
                    fast_launch_fn = None

        out_of_res = _fast_state["out_of_res"]
        if out_of_res is None:
            from triton.runtime.errors import OutOfResources as out_of_res
            _fast_state["out_of_res"] = out_of_res
        try:
            res = orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        except out_of_res as exc:
            if (
                not is_native_amda
                or "shared memory" not in str(exc).lower()
                or getattr(_AMDA_IN_AUTOTUNE, "depth", 0) > 0
            ):
                raise
            if int(kwargs.get("num_stages") or 1) > 1:
                retry_kw = dict(kwargs)
                retry_kw["num_stages"] = 1
                try:
                    res = orig_run(self, *args, grid=grid, warmup=warmup, **retry_kw)
                    try:
                        self._amda_auto_max_stages = 1
                        self._amda_fast_cache = None
                    except Exception:
                        pass
                    _trace_triton(f"LDS >64 KiB native retry with num_stages=1 succeeded for {getattr(self, '__name__', self)}")
                    return res
                except out_of_res:
                    pass
            if os.environ.get("AMDA_TRITON_LDS_SPILL_FALLBACK", "1") == "0":
                raise
            _trace_triton(f"LDS >64 KiB fallback to PTX->ptxas for {getattr(self, '__name__', self)}: {exc}")
            with _AMDA_TRITON_FALLBACK_LOCK:
                cuda_drv = _get_cuda_fallback_driver()
                orig_caches = self.device_caches
                prev_active = drv_cfg.active
                prev_default = getattr(drv_cfg, "_default", None)
                ptx_caches = getattr(self, "_amda_ptx_device_caches", None)
                if ptx_caches is None:
                    ptx_caches = defaultdict(self.create_binder)
                    self._amda_ptx_device_caches = ptx_caches
                try:
                    drv_cfg.set_active(cuda_drv)
                    drv_cfg._default = cuda_drv
                    _clear_triton_max_shared_mem_cache()
                    self.device_caches = ptx_caches
                    return orig_run(self, *args, grid=grid, warmup=warmup, **orig_kwargs)
                finally:
                    self.device_caches = orig_caches
                    drv_cfg._default = prev_default
                    drv_cfg.set_active(prev_active)
                    _clear_triton_max_shared_mem_cache()

        latched = False
        if (
            is_native_amda
            and getattr(_AMDA_IN_AUTOTUNE, "depth", 0) == 0
            and os.environ.get("AMDA_TRITON_SPILL_STAGE1", "1") != "0"
            and int(kwargs.get("num_stages") or 1) >= 2
        ):
            n_spills = int(getattr(res, "n_spills", 0) or 0)
            n_regs = int(getattr(res, "n_regs", 0) or 0)
            if (n_spills >= 8 or n_regs >= 240) and _amda_is_cdna_amd(_amda_inductor_amd_props(0)):
                latched = True
                nw_key = int(kwargs.get("num_warps") or 4)
                try:
                    by_warps = getattr(self, "_amda_auto_max_stages_by_warps", None)
                    if by_warps is None:
                        by_warps = {}
                        self._amda_auto_max_stages_by_warps = by_warps
                    by_warps[nw_key] = 1
                    self._amda_fast_cache = None
                except Exception:
                    pass
                _trace_triton(
                    f"CDNA reg/spill guard (num_warps={nw_key}, n_spills={n_spills}, n_regs={n_regs}) "
                    f"latched num_stages=1 for {getattr(self, '__name__', self)}"
                )
                retry_kw = dict(kwargs)
                retry_kw["num_stages"] = 1
                try:
                    warm_res = orig_run(self, *args, grid=grid, warmup=True, **retry_kw)
                    if warmup:
                        return warm_res
                except Exception:
                    pass

        if fast_launch_fn is not None and not latched and res is not None and fast_dev is not None:
            fast_map = getattr(self, "_amda_fast_cache", None)
            if fast_map is None:
                fast_map = {}
                try:
                    self._amda_fast_cache = fast_map
                except Exception:
                    fast_map = None
            if fast_map is not None:
                entries = fast_map.setdefault(fast_dev, [])
                if len(entries) < 8:
                    entry = _build_fast_entry(self, res, args, kwargs, fast_dev, use_buf_ops)
                    if entry is not None:
                        entries.append(entry)
        return res

    jit_cls.run = _amda_jit_run
    mod.__amda_triton_jit_shimmed__ = True
    _trace_triton("patched JITFunction.run (NVIDIA kwarg strip + LDS-spill PTX fallback)")
    return mod


def _patch_inductor_triton_helpers(mod):
    if getattr(mod, "__amda_inductor_helpers_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TRITON_BACKEND") == "1":
        return mod
    orig_set_gpu = getattr(mod, "set_driver_to_gpu", None)
    if orig_set_gpu is None:
        return mod

    def _amda_set_driver_to_gpu():
        skip_var = getattr(mod, "_skip_gpu_driver_setup", None)
        if skip_var is not None and skip_var.get():
            return
        if _amda_native_triton_available():
            from triton.runtime.driver import driver
            inst = _get_or_create_amda_triton_driver()
            driver._default = inst
            driver.set_active(inst)
            return
        return orig_set_gpu()

    mod.set_driver_to_gpu = _amda_set_driver_to_gpu
    mod.__amda_inductor_helpers_shimmed__ = True
    _trace_triton("patched torch._inductor.runtime.triton_helpers.set_driver_to_gpu")
    return mod


def _patch_inductor_static_triton_launcher(mod):
    if getattr(mod, "__amda_static_launcher_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TRITON_BACKEND") == "1":
        return mod
    cls = getattr(mod, "StaticallyLaunchedCudaKernel", None)
    if cls is None:
        return mod
    orig_init = getattr(cls, "__init__", None)
    if orig_init is None:
        return mod

    def _amda_static_init(self, kernel):
        asm = getattr(kernel, "asm", None)
        if isinstance(asm, dict) and "hsaco" in asm and _amda_native_triton_available():
            raise NotImplementedError(
                "AMDA native Triton HSACO kernels use AmdaTritonDriver (native wave_size & COv5 scratch ABI)"
            )
        return orig_init(self, kernel)

    cls.__init__ = _amda_static_init
    mod.__amda_static_launcher_shimmed__ = True
    _trace_triton("patched StaticallyLaunchedCudaKernel to skip native HSACO kernels")
    return mod


_AMDA_INDUCTOR_AMD_PROPS_CACHE = {}


class _AmdaAmdDevicePropsCStruct(ctypes.Structure):
    _fields_ = [
        ("max_shared_mem", ctypes.c_int),
        ("max_num_regs", ctypes.c_int),
        ("multiprocessor_count", ctypes.c_int),
        ("sm_clock_rate", ctypes.c_int),
        ("mem_clock_rate", ctypes.c_int),
        ("mem_bus_width", ctypes.c_int),
        ("warp_size", ctypes.c_int),
        ("max_threads_per_sm", ctypes.c_int),
        ("cooperative_launch", ctypes.c_int),
        ("arch", ctypes.c_char * 64),
    ]


def _amda_inductor_amd_tuning_active():
    if os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") == "1":
        return False
    return _amda_native_triton_available()


def _amda_inductor_amd_props(device=0):
    try:
        if isinstance(device, int):
            dev_idx = device
        else:
            idx = getattr(device, "index", None)
            dev_idx = 0 if idx is None else int(idx)
        cached = _AMDA_INDUCTOR_AMD_PROPS_CACHE.get(dev_idx)
        if cached is not None:
            return cached

        raw = None
        if _AMDA_TRITON_TEST_UTILS_FACTORY is not None:
            raw = _AMDA_TRITON_TEST_UTILS_FACTORY().get_device_properties(dev_idx)
        elif _AMDA_TRITON_DRIVER_INSTANCE is not None:
            raw = _AMDA_TRITON_DRIVER_INSTANCE.utils.get_device_properties(dev_idx)
        else:
            libcuda_path = _find_amda_libcuda_path()
            if not libcuda_path:
                return None
            mode = getattr(os, "RTLD_LAZY", 1) | getattr(os, "RTLD_LOCAL", 0)
            lib = ctypes.CDLL(libcuda_path, mode=mode)
            fn = getattr(lib, "amda_get_device_amd_props", None)
            if fn is None:
                return None
            fn.argtypes = [ctypes.c_int, ctypes.POINTER(_AmdaAmdDevicePropsCStruct)]
            fn.restype = ctypes.c_int
            st = _AmdaAmdDevicePropsCStruct()
            if fn(ctypes.c_int(dev_idx), ctypes.byref(st)) != 0:
                return None
            raw = {
                "arch": st.arch.decode("utf-8", errors="ignore").split("\x00", 1)[0],
                "warpSize": int(st.warp_size),
                "max_shared_mem": int(st.max_shared_mem),
                "multiprocessor_count": int(st.multiprocessor_count),
            }

        if not isinstance(raw, dict):
            return None
        arch = str(raw.get("arch", "") or "").split(":", 1)[0].strip()
        ws = raw.get("warpSize")
        if ws is None:
            ws = raw.get("warp_size")
        warp_size = int(ws) if ws else (64 if arch.startswith("gfx9") else 32)
        if not arch:
            return None
        norm = {
            "arch": arch,
            "warp_size": warp_size,
            "max_shared_mem": int(raw.get("max_shared_mem", 0) or 0),
            "multiprocessor_count": int(raw.get("multiprocessor_count", 0) or 0),
        }
        _AMDA_INDUCTOR_AMD_PROPS_CACHE[dev_idx] = norm
        return norm
    except Exception:
        return None


def _amda_xcc_count(amd):
    if not isinstance(amd, dict):
        return None
    arch = str(amd.get("arch", "") or "")
    cu = int(amd.get("multiprocessor_count", 0) or 0)
    if arch.startswith(("gfx94", "gfx95")):
        if cu >= 192:
            return 8
        if cu >= 64:
            return 4
        return 1
    if arch.startswith(("gfx10", "gfx11", "gfx12")):
        return 1
    return None


def _patch_inductor_runtime_hints(mod):
    if getattr(mod, "__amda_inductor_hints_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod
    dp_cls = getattr(mod, "DeviceProperties", None)
    if dp_cls is None:
        return mod
    raw_create = dp_cls.__dict__.get("create")
    orig_fn = raw_create.__func__ if isinstance(raw_create, classmethod) else raw_create
    if not callable(orig_fn):
        return mod
    if hasattr(orig_fn, "cache_clear"):
        orig_fn.cache_clear()

    @functools.cache
    def _cached_create(cls, device):
        props = orig_fn(cls, device)
        if _amda_inductor_amd_tuning_active() and getattr(props, "type", None) == "cuda":
            amd = _amda_inductor_amd_props(device)
            if amd is not None:
                xcc = _amda_xcc_count(amd)
                if dataclasses.is_dataclass(props):
                    kw = {"type": "hip", "cc": amd["arch"], "warp_size": amd["warp_size"]}
                    if xcc is not None and "xcc_count" in getattr(props, "__dataclass_fields__", {}):
                        kw["xcc_count"] = xcc
                    return dataclasses.replace(props, **kw)
                if hasattr(props, "_replace"):
                    kw = {"type": "hip", "cc": amd["arch"], "warp_size": amd["warp_size"]}
                    if xcc is not None and "xcc_count" in getattr(props, "_fields", ()):
                        kw["xcc_count"] = xcc
                    return props._replace(**kw)
                props.type = "hip"
                props.cc = amd["arch"]
                props.warp_size = amd["warp_size"]
                if xcc is not None and hasattr(props, "xcc_count"):
                    props.xcc_count = xcc
        return props

    def _amda_create(cls, device):
        return _cached_create(cls, device)

    _amda_create.cache_clear = _cached_create.cache_clear
    _amda_create.cache_info = _cached_create.cache_info
    dp_cls.create = classmethod(_amda_create)
    mod.__amda_inductor_hints_shimmed__ = True
    _trace_triton("patched torch._inductor.runtime.hints.DeviceProperties.create")
    return mod


def _patch_inductor_utils(mod):
    if getattr(mod, "__amda_inductor_utils_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod

    orig_rocm_gfx_arch = getattr(mod, "rocm_gfx_arch", None)
    if callable(orig_rocm_gfx_arch):
        def _amda_rocm_gfx_arch():
            if _amda_inductor_amd_tuning_active():
                amd = _amda_inductor_amd_props(0)
                if amd and amd.get("arch"):
                    return amd["arch"]
            return orig_rocm_gfx_arch()

        mod.rocm_gfx_arch = _amda_rocm_gfx_arch

    orig_default_kpack = getattr(mod, "get_default_kpack", None)
    if callable(orig_default_kpack):
        def _amda_get_default_kpack(block_k=16):
            if _amda_inductor_amd_tuning_active():
                arch_fn = getattr(mod, "rocm_gfx_arch", None)
                arch = arch_fn() if callable(arch_fn) else ""
                if arch:
                    if arch == "gfx942" and block_k <= 16:
                        return 1
                    kpack_fn = getattr(mod, "kpack_supported", None)
                    if callable(kpack_fn) and kpack_fn() and block_k >= 16:
                        return 2
                    return 1
            return orig_default_kpack(block_k)

        mod.get_default_kpack = _amda_get_default_kpack

    orig_num_stages = getattr(mod, "get_backend_num_stages", None)
    if callable(orig_num_stages):
        if hasattr(orig_num_stages, "cache_clear"):
            orig_num_stages.cache_clear()

        @functools.cache
        def _cached_num_stages():
            if _amda_inductor_amd_tuning_active():
                try:
                    from torch._inductor.runtime.triton_helpers import get_backend_options
                    options = get_backend_options()
                    if isinstance(options, dict):
                        return options.get("num_stages", 2)
                except Exception:
                    pass
                return 2
            return orig_num_stages()

        def _amda_get_backend_num_stages():
            return _cached_num_stages()

        _amda_get_backend_num_stages.cache_clear = _cached_num_stages.cache_clear
        _amda_get_backend_num_stages.cache_info = _cached_num_stages.cache_info
        mod.get_backend_num_stages = _amda_get_backend_num_stages

    orig_rocm_ver = getattr(mod, "_rocm_version_tuple", None)
    if callable(orig_rocm_ver):
        def _amda_rocm_version_tuple(*args, **kwargs):
            try:
                return orig_rocm_ver(*args, **kwargs)
            except Exception:
                return None

        mod._rocm_version_tuple = _amda_rocm_version_tuple

    # Intentionally leave mod.is_rocm untouched (False) and torch.version.hip = None.
    mod.__amda_inductor_utils_shimmed__ = True
    _trace_triton("patched torch._inductor.utils AMD tuning helpers (is_rocm unchanged)")
    return mod


def _amda_is_cdna_amd(amd):
    if not isinstance(amd, dict):
        return False
    arch = str(amd.get("arch", "") or "")
    ws = int(amd.get("warp_size", 0) or 0)
    return arch.startswith("gfx9") and ws == 64


def _amda_flex_default_cfg(kind, head_dim, amd):
    hd = int(head_dim) if head_dim else 128
    is_cdna = _amda_is_cdna_amd(amd)
    if kind == "bwd":
        if is_cdna:
            if hd <= 128:
                return {
                    "BLOCK_M1": 64, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 64,
                    "num_stages": 2, "num_warps": 4,
                    "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": 2,
                }
            return {
                "BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32,
                "num_stages": 1, "num_warps": 4,
                "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": 2,
            }
        return {
            "BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32,
            "num_stages": 1, "num_warps": 4,
        }
    if kind == "decode":
        if is_cdna:
            return {
                "BLOCK_M": 64, "BLOCK_N": 64,
                "num_stages": 2, "num_warps": 4,
                "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": 2,
            }
        return {
            "BLOCK_M": 64, "BLOCK_N": 32,
            "num_stages": 2, "num_warps": 4,
        }
    # Forward default
    if is_cdna:
        bm = 128 if hd <= 128 else 64
        return {
            "BLOCK_M": bm, "BLOCK_N": 64,
            "num_stages": 2, "num_warps": 4,
            "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": 2,
        }
    return {
        "BLOCK_M": 64, "BLOCK_N": 64,
        "num_stages": 2, "num_warps": 4,
    }


class _AmdaFlexConfig(dict):
    """FlexAttention config wrapper supporting both attribute (`.num_stages`) and dict access."""

    def __getattr__(self, name):
        if name in self:
            return self[name]
        up = name.upper()
        if up in self:
            return self[up]
        lo = name.lower()
        if lo in self:
            return self[lo]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name, value):
        self[name] = value

    @property
    def _fields(self):
        return tuple(self.keys())

    def _replace(self, **kwargs):
        merged = dict(self)
        merged.update(kwargs)
        return _AmdaFlexConfig(merged)

    def copy(self):
        return _AmdaFlexConfig(self)


def _amda_map_flex_updates(valid, desired):
    by_lower = {name.lower(): name for name in valid}
    updates = {}
    for k, v in desired.items():
        if k in valid:
            updates[k] = v
        else:
            mapped = by_lower.get(k.lower())
            if mapped is not None:
                updates[mapped] = v
    if "matrix_instr_nonkdim" not in desired:
        if "matrix_instr_nonkdim" in valid:
            updates["matrix_instr_nonkdim"] = 0
        if "kpack" in valid:
            updates["kpack"] = None
    return updates


def _amda_apply_flex_cfg(orig_val, desired):
    if isinstance(orig_val, dict):
        merged = dict(orig_val)
        existing_lower = {ek.lower(): ek for ek in merged if isinstance(ek, str)}
        for k, v in desired.items():
            merged[k] = v
            lk = k.lower()
            if lk in existing_lower and existing_lower[lk] != k:
                merged[existing_lower[lk]] = v
        # Strip MFMA attrs on RDNA if inherited from upstream defaults.
        if "matrix_instr_nonkdim" not in desired:
            merged.pop("matrix_instr_nonkdim", None)
            merged.pop("kpack", None)
        return _AmdaFlexConfig(merged)
    if dataclasses.is_dataclass(orig_val):
        valid = {f.name for f in dataclasses.fields(orig_val)}
        updates = _amda_map_flex_updates(valid, desired)
        if updates:
            return dataclasses.replace(orig_val, **updates)
        return orig_val
    if hasattr(orig_val, "_replace") and hasattr(orig_val, "_fields"):
        valid = set(orig_val._fields)
        updates = _amda_map_flex_updates(valid, desired)
        return orig_val._replace(**updates) if updates else orig_val
    if isinstance(orig_val, tuple):
        # Preserve tuple shape for legacy `(BLOCK_M, BLOCK_N, num_warps, num_stages)` helpers.
        if len(orig_val) == 4 and "BLOCK_M" in desired:
            return (desired["BLOCK_M"], desired["BLOCK_N"], desired["num_warps"], desired["num_stages"])
        if len(orig_val) == 6 and "BLOCK_M1" in desired:
            return (
                desired["BLOCK_M1"], desired["BLOCK_N1"], desired["BLOCK_M2"],
                desired["BLOCK_N2"], desired["num_warps"], desired["num_stages"],
            )
    if orig_val is not None and hasattr(orig_val, "num_stages"):
        try:
            import copy as _copy
            cloned = _copy.copy(orig_val)
            names = set(getattr(cloned, "__dict__", {}).keys()) | set(dir(cloned))
            for k, v in _amda_map_flex_updates(names, desired).items():
                try:
                    setattr(cloned, k, v)
                except (AttributeError, TypeError):
                    pass
            return cloned
        except Exception:
            pass
    return _AmdaFlexConfig(desired)


def _amda_materialize_flex_pool(orig_fn, args, kwargs, kind, amd, is_method=False, self_obj=None):
    proto = None
    try:
        orig_res = orig_fn(self_obj, *args, **kwargs) if is_method else orig_fn(*args, **kwargs)
        orig_list = list(orig_res) if orig_res is not None else []
        if orig_list:
            proto = orig_list[0]
    except Exception:
        proto = None
    hd = _amda_extract_flex_head_dim(args, kwargs)
    pool = _amda_build_flex_config_pool(kind, hd, amd)
    return [_amda_apply_flex_cfg(proto, cfg) for cfg in pool]


def _amda_extract_flex_head_dim(args, kwargs):
    for key in ("head_dim", "query_head_dim", "d_head", "headdim", "BLOCK_HEAD"):
        val = kwargs.get(key)
        if isinstance(val, int) and val > 0:
            return val
    for arg in args:
        if isinstance(arg, int) and 16 <= arg <= 512:
            return arg
        shape = getattr(arg, "shape", None)
        if shape and len(shape) >= 1 and isinstance(shape[-1], int) and 16 <= shape[-1] <= 512:
            return shape[-1]
    return 128


def _amda_build_flex_config_pool(kind, head_dim, amd):
    primary = _amda_flex_default_cfg(kind, head_dim, amd)
    is_cdna = _amda_is_cdna_amd(amd)
    if kind == "bwd":
        if is_cdna:
            shapes = [
                (64, 64, 64, 64, 2, 4, 2),
                (64, 32, 32, 64, 2, 4, 2),
                (128, 64, 64, 128, 2, 8, 2),
                (32, 64, 64, 32, 1, 4, 2),
            ]
            if int(head_dim or 128) > 128:
                shapes = [shapes[3], shapes[0], shapes[1]]
            return [
                {
                    "BLOCK_M1": m1, "BLOCK_N1": n1, "BLOCK_M2": m2, "BLOCK_N2": n2,
                    "num_stages": ns, "num_warps": nw,
                    "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": wpe,
                }
                for (m1, n1, m2, n2, ns, nw, wpe) in shapes
            ]
        return [
            {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32, "num_stages": 1, "num_warps": 4},
            {"BLOCK_M1": 64, "BLOCK_N1": 32, "BLOCK_M2": 32, "BLOCK_N2": 64, "num_stages": 1, "num_warps": 4},
        ]
    if kind == "decode":
        if is_cdna:
            return [
                primary,
                {"BLOCK_M": 32, "BLOCK_N": 64, "num_stages": 2, "num_warps": 4, "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": 2},
                {"BLOCK_M": 128, "BLOCK_N": 64, "num_stages": 2, "num_warps": 4, "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": 2},
            ]
        return [
            primary,
            {"BLOCK_M": 32, "BLOCK_N": 32, "num_stages": 2, "num_warps": 4},
        ]
    if is_cdna:
        return [
            primary,
            {"BLOCK_M": 128, "BLOCK_N": 64, "num_stages": 2, "num_warps": 4, "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": 1},
            {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 2, "num_warps": 4, "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": 2},
            {"BLOCK_M": 128, "BLOCK_N": 128, "num_stages": 2, "num_warps": 8, "matrix_instr_nonkdim": 16, "kpack": 2, "waves_per_eu": 2},
        ]
    return [
        primary,
        {"BLOCK_M": 64, "BLOCK_N": 32, "num_stages": 2, "num_warps": 4},
        {"BLOCK_M": 128, "BLOCK_N": 64, "num_stages": 1, "num_warps": 4},
    ]


def _amda_inject_flex_kernel_options(opts, kind, head_dim, amd):
    out = dict(opts) if isinstance(opts, dict) else {}
    desired = _amda_flex_default_cfg(kind, head_dim, amd)
    for k, v in desired.items():
        if k not in out:
            out[k] = v
    if not _amda_is_cdna_amd(amd):
        out.pop("matrix_instr_nonkdim", None)
        out.pop("kpack", None)
    return out


def _amda_wrap_flex_config_fn(orig_fn, kind):
    def _wrapped(*args, **kwargs):
        res = orig_fn(*args, **kwargs)
        if not _amda_inductor_amd_tuning_active():
            return res
        amd = _amda_inductor_amd_props(0)
        if amd is None:
            return res
        hd = _amda_extract_flex_head_dim(args, kwargs)
        desired = _amda_flex_default_cfg(kind, hd, amd)
        return _amda_apply_flex_cfg(res, desired)

    return _wrapped


def _patch_inductor_flex_common(mod):
    if getattr(mod, "__amda_inductor_flex_common_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod

    for flag_name in ("is_rocm", "_is_rocm", "use_rocm"):
        if callable(getattr(mod, flag_name, None)):
            orig_flag = getattr(mod, flag_name)
            def _make_rocm_fn(orig):
                def _fn(*a, **kw):
                    if _amda_inductor_amd_tuning_active():
                        return True
                    return orig(*a, **kw)
                return _fn
            setattr(mod, flag_name, _make_rocm_fn(orig_flag))

    for arch_name in ("rocm_gfx_arch",):
        if callable(getattr(mod, arch_name, None)):
            orig_arch = getattr(mod, arch_name)
            def _make_arch_fn(orig):
                def _fn(*a, **kw):
                    if _amda_inductor_amd_tuning_active():
                        amd = _amda_inductor_amd_props(0)
                        if amd and amd.get("arch"):
                            return amd["arch"]
                    return orig(*a, **kw)
                return _fn
            setattr(mod, arch_name, _make_arch_fn(orig_arch))

    for attr_name, kind in (
        ("default_flex_config", "fwd"),
        ("_get_default_config_fwd", "fwd"),
        ("get_default_config_fwd", "fwd"),
        ("get_rocm_default_config_fwd", "fwd"),
        ("_get_default_config_bwd", "bwd"),
        ("get_default_config_bwd", "bwd"),
        ("get_rocm_default_config_bwd", "bwd"),
        ("_get_default_config_decode", "decode"),
        ("get_default_config_decode", "decode"),
    ):
        fn = mod.__dict__.get(attr_name)
        if callable(fn):
            setattr(mod, attr_name, _amda_wrap_flex_config_fn(fn, kind))

    mod.__amda_inductor_flex_common_shimmed__ = True
    _trace_triton(f"patched flex common helpers on {getattr(mod, '__name__', mod)}")
    return mod


def _patch_inductor_flex_attention(mod):
    if getattr(mod, "__amda_inductor_flex_attn_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod
    _patch_inductor_flex_common(mod)

    for attr_name, kind in (
        ("_get_flex_attention_fwd_configs", "fwd"),
        ("get_flex_attention_fwd_configs", "fwd"),
        ("_get_flex_attention_bwd_configs", "bwd"),
        ("get_flex_attention_bwd_configs", "bwd"),
    ):
        fn = mod.__dict__.get(attr_name)
        if callable(fn):
            def _make_pool_fn(orig, knd):
                def _wrapped(*args, **kwargs):
                    if not _amda_inductor_amd_tuning_active():
                        return orig(*args, **kwargs)
                    amd = _amda_inductor_amd_props(0)
                    if amd is None:
                        return orig(*args, **kwargs)
                    return _amda_materialize_flex_pool(orig, args, kwargs, knd, amd)
                return _wrapped
            setattr(mod, attr_name, _make_pool_fn(fn, kind))

    for attr_name, kind in (
        ("flex_attention", "fwd"),
        ("_flex_attention_lowering", "fwd"),
        ("flex_attention_backward", "bwd"),
        ("_flex_attention_backward_lowering", "bwd"),
    ):
        fn = mod.__dict__.get(attr_name)
        if callable(fn):
            def _make_kopt_wrap(orig, knd):
                def _wrapped(*args, **kwargs):
                    if _amda_inductor_amd_tuning_active():
                        amd = _amda_inductor_amd_props(0)
                        if amd is not None:
                            hd = _amda_extract_flex_head_dim(args, kwargs)
                            if "kernel_options" in kwargs:
                                existing = kwargs.get("kernel_options")
                                if existing is None or isinstance(existing, dict):
                                    kwargs["kernel_options"] = _amda_inject_flex_kernel_options(existing, knd, hd, amd)
                            elif len(args) >= 7 and isinstance(args[6], dict):
                                args = list(args)
                                args[6] = _amda_inject_flex_kernel_options(args[6], knd, hd, amd)
                                args = tuple(args)
                            elif len(args) < 7:
                                kwargs["kernel_options"] = _amda_inject_flex_kernel_options(None, knd, hd, amd)
                    return orig(*args, **kwargs)
                return _wrapped
            setattr(mod, attr_name, _make_kopt_wrap(fn, kind))

    mod.__amda_inductor_flex_attn_shimmed__ = True
    _trace_triton(f"patched flex_attention AMD configs on {getattr(mod, '__name__', mod)}")
    return mod


def _patch_inductor_flex_decoding(mod):
    if getattr(mod, "__amda_inductor_flex_decode_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod
    _patch_inductor_flex_common(mod)

    for attr_name in ("_get_flex_decode_configs", "get_flex_decode_configs"):
        fn = mod.__dict__.get(attr_name)
        if callable(fn):
            def _make_dec_pool(orig):
                def _wrapped(*args, **kwargs):
                    if not _amda_inductor_amd_tuning_active():
                        return orig(*args, **kwargs)
                    amd = _amda_inductor_amd_props(0)
                    if amd is None:
                        return orig(*args, **kwargs)
                    return _amda_materialize_flex_pool(orig, args, kwargs, "decode", amd)
                return _wrapped
            setattr(mod, attr_name, _make_dec_pool(fn))

    for attr_name in ("flex_decoding", "_flex_decoding_lowering"):
        fn = mod.__dict__.get(attr_name)
        if callable(fn):
            def _make_dec_kopt(orig):
                def _wrapped(*args, **kwargs):
                    if _amda_inductor_amd_tuning_active():
                        amd = _amda_inductor_amd_props(0)
                        if amd is not None:
                            hd = _amda_extract_flex_head_dim(args, kwargs)
                            if "kernel_options" in kwargs:
                                existing = kwargs.get("kernel_options")
                                if existing is None or isinstance(existing, dict):
                                    kwargs["kernel_options"] = _amda_inject_flex_kernel_options(existing, "decode", hd, amd)
                            elif len(args) >= 7 and isinstance(args[6], dict):
                                args = list(args)
                                args[6] = _amda_inject_flex_kernel_options(args[6], "decode", hd, amd)
                                args = tuple(args)
                            elif len(args) < 7:
                                kwargs["kernel_options"] = _amda_inject_flex_kernel_options(None, "decode", hd, amd)
                    return orig(*args, **kwargs)
                return _wrapped
            setattr(mod, attr_name, _make_dec_kopt(fn))

    mod.__amda_inductor_flex_decode_shimmed__ = True
    _trace_triton(f"patched flex_decoding AMD configs on {getattr(mod, '__name__', mod)}")
    return mod


def _amda_num_xcds(amd):
    if not isinstance(amd, dict):
        return 1
    arch = str(amd.get("arch", "") or "")
    cus = int(amd.get("multiprocessor_count", 0) or 0)
    if arch.startswith(("gfx942", "gfx950")) and (cus == 0 or cus >= 128):
        return 8
    return 1


def _patch_inductor_mm_common(mod):
    if getattr(mod, "__amda_inductor_mm_common_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod

    amd = _amda_inductor_amd_props(0)
    xcds = _amda_num_xcds(amd)
    for flag_name in ("use_rocm", "is_rocm", "_is_rocm", "should_use_xcd_swizzle"):
        orig = mod.__dict__.get(flag_name)
        if callable(orig):
            def _make_flag(orig_fn, name):
                def _fn(*a, **kw):
                    if _amda_inductor_amd_tuning_active():
                        cur = _amda_inductor_amd_props(0)
                        if name == "should_use_xcd_swizzle":
                            return _amda_num_xcds(cur) > 1
                        return cur is not None
                    return orig_fn(*a, **kw)
                return _fn
            setattr(mod, flag_name, _make_flag(orig, flag_name))

    if callable(mod.__dict__.get("rocm_gfx_arch")):
        orig_arch = mod.__dict__["rocm_gfx_arch"]
        def _amda_mm_arch(*a, **kw):
            if _amda_inductor_amd_tuning_active():
                cur = _amda_inductor_amd_props(0)
                if cur and cur.get("arch"):
                    return cur["arch"]
            return orig_arch(*a, **kw)
        mod.rocm_gfx_arch = _amda_mm_arch

    for xcd_fn in ("_get_num_xcds", "get_num_xcds"):
        orig_xcd = mod.__dict__.get(xcd_fn)
        if callable(orig_xcd):
            def _make_xcd(orig_fn):
                def _fn(*a, **kw):
                    if _amda_inductor_amd_tuning_active():
                        return _amda_num_xcds(_amda_inductor_amd_props(0))
                    return orig_fn(*a, **kw)
                return _fn
            setattr(mod, xcd_fn, _make_xcd(orig_xcd))

    if hasattr(mod, "NUM_XCDS"):
        mod.NUM_XCDS = xcds

    mod.__amda_inductor_mm_common_shimmed__ = True
    _trace_triton(f"patched {getattr(mod, '__name__', mod)} (NUM_XCDS={xcds})")
    return mod


def _amda_cfg_get(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    kwargs = getattr(cfg, "kwargs", None)
    if isinstance(kwargs, dict) and key in kwargs:
        return kwargs[key]
    return getattr(cfg, key, default)


def _amda_cfg_clone(cfg, updates):
    if isinstance(cfg, dict):
        out = dict(cfg)
        out.update(updates)
        return out
    if dataclasses.is_dataclass(cfg):
        valid = {f.name for f in dataclasses.fields(cfg)}
        return dataclasses.replace(cfg, **{k: v for k, v in updates.items() if k in valid})
    kwargs = getattr(cfg, "kwargs", None)
    if isinstance(kwargs, dict):
        new_kw = dict(kwargs)
        top_updates = {}
        for k, v in updates.items():
            if k in ("num_stages", "num_warps"):
                top_updates[k] = v
            else:
                new_kw[k] = v
        new_kw_applied = False
        try:
            cls = type(cfg)
            ns = cls(
                new_kw,
                num_stages=top_updates.get("num_stages", getattr(cfg, "num_stages", 2)),
                num_warps=top_updates.get("num_warps", getattr(cfg, "num_warps", 4)),
            )
            new_kw_applied = True
            return ns
        except Exception:
            if not new_kw_applied:
                pass
    return types.SimpleNamespace(
        kwargs=dict(updates),
        num_stages=updates.get("num_stages", 2),
        num_warps=updates.get("num_warps", 4),
    )


def _amda_analytical_rocm_mm_configs(configs, amd=None, m=None, n=None, k=None, elem_bytes=2):
    if amd is None:
        amd = _amda_inductor_amd_props(0)
    base_list = list(configs) if configs is not None else []
    if not _amda_is_cdna_amd(amd):
        return base_list

    lds_limit = int(amd.get("max_shared_mem", 0) or 65536)
    cu_count = max(1, int(amd.get("multiprocessor_count", 0) or 304))
    eb = max(1, int(elem_bytes or 2))
    proto = base_list[0] if base_list else None

    def _key_of(c):
        return (
            _amda_cfg_get(c, "BLOCK_M"),
            _amda_cfg_get(c, "BLOCK_N"),
            _amda_cfg_get(c, "BLOCK_K"),
            _amda_cfg_get(c, "GROUP_M", 4),
            _amda_cfg_get(c, "num_stages", 2),
            _amda_cfg_get(c, "num_warps", 4),
            _amda_cfg_get(c, "kpack", 1),
            _amda_cfg_get(c, "waves_per_eu", 0),
            _amda_cfg_get(c, "matrix_instr_nonkdim", 0),
        )

    seen = set()
    enriched = []
    for c in base_list:
        kk = _key_of(c)
        if kk not in seen:
            seen.add(kk)
            enriched.append(c)

    tile_specs = [
        (128, 256, 32, 4),
        (256, 128, 32, 4),
        (256, 256, 64, 8),
        (128, 256, 64, 8),
        (256, 128, 64, 8),
        (128, 128, 64, 4),
        (64, 128, 64, 4),
        (32, 128, 64, 4),
        (64, 64, 64, 4),
    ]
    for bm, bn, bk, nw in tile_specs:
        # Triton AMD software-pipelined `num_stages=2` stages 1 slab `(bm + bn) * bk * eb` in LDS.
        lds_req = (bm + bn) * bk * eb
        if lds_req > lds_limit:
            continue
        kpack_vals = (1, 2) if bk <= 32 else (2, 1)
        for grp in (4, 8, 16):
            for wpe in (0, 2):
                for kp in kpack_vals:
                    updates = {
                        "BLOCK_M": bm,
                        "BLOCK_N": bn,
                        "BLOCK_K": bk,
                        "GROUP_M": grp,
                        "num_stages": 2,
                        "num_warps": nw,
                        "kpack": kp,
                        "waves_per_eu": wpe,
                        "matrix_instr_nonkdim": 16,
                    }
                    cand = _amda_cfg_clone(proto, updates) if proto is not None else dict(updates)
                    kk = _key_of(cand)
                    if kk not in seen:
                        seen.add(kk)
                        enriched.append(cand)

    def _score(c):
        bm = max(1, int(_amda_cfg_get(c, "BLOCK_M", 64) or 64))
        bn = max(1, int(_amda_cfg_get(c, "BLOCK_N", 64) or 64))
        bk = max(1, int(_amda_cfg_get(c, "BLOCK_K", 32) or 32))
        kp = int(_amda_cfg_get(c, "kpack", 1) or 1)
        wpe = int(_amda_cfg_get(c, "waves_per_eu", 0) or 0)
        ai = (bm * bn) / float(bm + bn)
        wave_pen = 0.0
        if isinstance(m, int) and isinstance(n, int) and m > 0 and n > 0:
            tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
            waves = max(1, (tiles + cu_count - 1) // cu_count)
            fill = tiles / float(waves * cu_count)
            wave_pen = (1.0 - fill) * 40.0
            if m < bm:
                wave_pen += 50.0
            if n < bn:
                wave_pen += 50.0
        kp_bonus = 4.0 if (bk == 32 and kp == 1) else (4.0 if (bk >= 64 and kp >= 2) else 0.0)
        wpe_bonus = 0.0
        if bk == 32 and kp == 1 and wpe == 2 and (bm, bn) in ((128, 256), (256, 128)):
            wpe_bonus = 55.0
            grp = int(_amda_cfg_get(c, "GROUP_M", 0) or 0)
            if grp in (16, 4):
                wpe_bonus += 10.0
        return -(ai + kp_bonus + wpe_bonus - wave_pen)

    enriched.sort(key=_score)
    return enriched


def _patch_inductor_choices(mod):
    if getattr(mod, "__amda_inductor_choices_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod
    choices_cls = getattr(mod, "InductorChoices", None)
    orig_get = getattr(choices_cls, "get_config_heuristics", None) if choices_cls is not None else None
    if not callable(orig_get):
        return mod

    def _amda_get_config_heuristics(self, device_type="cuda"):
        if _amda_inductor_amd_tuning_active() and device_type in ("cuda", "hip"):
            rocm_cls = getattr(mod, "ROCmConfigHeuristic", None)
            if rocm_cls is not None:
                return rocm_cls()
        return orig_get(self, device_type)

    choices_cls.get_config_heuristics = _amda_get_config_heuristics

    orig_persist = getattr(choices_cls, "should_use_persistent_reduction", None)
    if callable(orig_persist):
        @staticmethod
        def _amda_should_use_persistent_reduction(features, cooperative_reduction):
            if orig_persist(features, cooperative_reduction):
                return True
            if (
                not _amda_inductor_amd_tuning_active()
                or os.environ.get("AMDA_DISABLE_INDUCTOR_PERSISTENT_8K") == "1"
                or cooperative_reduction
            ):
                return False
            amd = _amda_inductor_amd_props(0)
            if not isinstance(amd, dict) or amd.get("warp_size") != 64:
                return False
            try:
                from torch._inductor import config as inductor_config
                from torch._inductor.runtime.hints import ReductionHint
                from torch._inductor.virtualized import V
                if not inductor_config.triton.persistent_reductions:
                    return False
                if features.get_reduction_hint() != ReductionHint.INNER:
                    return False
                if features.strict_reduction_rblock() is not None:
                    return False
                if len(getattr(features, "node_schedule", ())) > 32:
                    return False
                return bool(V.graph.sizevars.statically_known_leq(features.reduction_numel, 8192))
            except Exception:
                return False
        choices_cls.should_use_persistent_reduction = _amda_should_use_persistent_reduction

    for method_name, kind in (
        ("get_flex_attention_fwd_configs", "fwd"),
        ("get_flex_attention_bwd_configs", "bwd"),
        ("get_flex_decode_configs", "decode"),
    ):
        orig_m = getattr(choices_cls, method_name, None)
        if callable(orig_m):
            def _make_choice_flex(orig, knd):
                def _wrapped(self, *args, **kwargs):
                    if not _amda_inductor_amd_tuning_active():
                        return orig(self, *args, **kwargs)
                    amd = _amda_inductor_amd_props(0)
                    if amd is None:
                        return orig(self, *args, **kwargs)
                    return _amda_materialize_flex_pool(orig, args, kwargs, knd, amd, is_method=True, self_obj=self)
                return _wrapped
            setattr(choices_cls, method_name, _make_choice_flex(orig_m, kind))

    mod.__amda_inductor_choices_shimmed__ = True
    _trace_triton("patched torch._inductor.choices.InductorChoices (heuristics + flex pools)")
    return mod


def _get_inductor_heuristic_registry():
    reg_mod = sys.modules.get("torch._inductor.heuristics.registry")
    if reg_mod is None:
        try:
            reg_mod = importlib.import_module("torch._inductor.heuristics.registry")
        except Exception:
            return None
    return reg_mod


def _patch_inductor_template_triton(mod):
    if getattr(mod, "__amda_inductor_template_triton_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod

    utils_mod = sys.modules.get("torch._inductor.utils")
    if utils_mod is not None:
        if not getattr(utils_mod, "__amda_inductor_utils_shimmed__", False):
            _patch_inductor_utils(utils_mod)
        for attr in ("rocm_gfx_arch", "get_default_kpack", "get_backend_num_stages", "_rocm_version_tuple"):
            fn = getattr(utils_mod, attr, None)
            if fn is not None:
                setattr(mod, attr, fn)

    mod.IS_ROCM = True
    if hasattr(mod, "_origami_enabled"):
        mod._origami_enabled = lambda: False

    # Clean-room analytical config enricher replacing `_origami_enabled` on ROCm MM heuristics.
    for cls_name in (
        "ROCmMMTemplateConfigHeuristic",
        "ROCmAddMMTemplateConfigHeuristic",
        "ROCmScaledMMTemplateConfigHeuristic",
    ):
        cls_obj = getattr(mod, cls_name, None)
        if not isinstance(cls_obj, type):
            continue
        for mname in (
            "get_mm_configs",
            "get_gemm_configs",
            "_get_template_configs",
            "rocm_configs",
            "get_exhaustive_configs",
            "get_default_configs",
        ):
            orig_m = cls_obj.__dict__.get(mname)
            if callable(orig_m):
                def _make_mm_wrap(orig):
                    def _wrapped(self, *args, **kwargs):
                        res = orig(self, *args, **kwargs)
                        if not _amda_inductor_amd_tuning_active():
                            return res
                        m_val = kwargs.get("m")
                        n_val = kwargs.get("n")
                        k_val = kwargs.get("k")
                        if m_val is None and len(args) >= 2 and isinstance(args[0], int) and isinstance(args[1], int):
                            m_val, n_val = args[0], args[1]
                            k_val = args[2] if len(args) >= 3 and isinstance(args[2], int) else None
                        return _amda_analytical_rocm_mm_configs(res, m=m_val, n=n_val, k=k_val)
                    return _wrapped
                setattr(cls_obj, mname, _make_mm_wrap(orig_m))

    reg_mod = _get_inductor_heuristic_registry()
    if reg_mod is not None:
        reg = getattr(reg_mod, "_HEURISTIC_REGISTRY", None)
        cache = getattr(reg_mod, "_HEURISTIC_CACHE", None)
        if isinstance(reg, dict):
            def _reg(tpl_attr, device_type, op_name, cls_name):
                cls = getattr(mod, cls_name, None)
                if cls is None:
                    return
                if tpl_attr == "mm-ah":
                    uid = "mm-ah"
                else:
                    tpl = getattr(mod, tpl_attr, None)
                    uid = getattr(tpl, "uid", None)
                if uid is None:
                    return
                reg[(uid, device_type, op_name)] = cls

            _reg("mm_template", "cuda", None, "ROCmMMTemplateConfigHeuristic")
            _reg("bmm_template", "cuda", None, "ROCmMMTemplateConfigHeuristic")
            _reg("mm_template", "cuda", "addmm", "ROCmAddMMTemplateConfigHeuristic")
            _reg("bmm_template", "cuda", "baddbmm", "ROCmAddMMTemplateConfigHeuristic")
            pers_cls = getattr(mod, "PersistentMMTemplateConfigHeuristic", None)
            rocm_cfg_cls = getattr(mod, "ROCmConfigHeuristic", None)
            if (
                isinstance(pers_cls, type)
                and isinstance(rocm_cfg_cls, type)
                and issubclass(pers_cls, rocm_cfg_cls)
            ):
                _reg("persistent_mm_template", "cuda", None, "PersistentMMTemplateConfigHeuristic")
            _reg("persistent_mm_template", "cuda", "addmm", "ROCmAddMMPersistentTemplateConfigHeuristic")
            _reg("mm-ah", "cuda", None, "ROCmMMAHTemplateConfigHeuristic")
            _reg("mm_template", "cuda", "scaled_mm", "ROCmScaledMMTemplateConfigHeuristic")
            _reg("mm_template", "cuda", "int_mm", "ROCmInt8MMTemplateConfigHeuristic")
            _reg("mm_plus_mm_template", "cuda", None, "ROCmMMPlusMMTemplateConfigHeuristic")
            _reg("triton_grouped_mm_template", "cuda", None, "ROCmGroupedMMTemplateConfigHeuristic")
            _reg("triton_scaled_grouped_mm_template", "cuda", None, "ROCmGroupedMMTemplateConfigHeuristic")
        if hasattr(cache, "clear"):
            cache.clear()

    mod.__amda_inductor_template_triton_shimmed__ = True
    _trace_triton("patched torch._inductor.heuristics.template.triton (ROCm* registered, origami disabled)")
    return mod


def _patch_inductor_codegen_pointwise(mod):
    if getattr(mod, "__amda_inductor_pointwise_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod
    cls = getattr(mod, "ROCmPointwiseHeuristic", None)
    reg_mod = _get_inductor_heuristic_registry()
    if cls is None or reg_mod is None:
        return mod
    reg = getattr(reg_mod, "_HEURISTIC_REGISTRY", None)
    cache = getattr(reg_mod, "_HEURISTIC_CACHE", None)
    if isinstance(reg, dict):
        reg[("pointwise", "hip", None)] = cls
    if hasattr(cache, "clear"):
        cache.clear()
    mod.__amda_inductor_pointwise_shimmed__ = True
    _trace_triton("registered ROCmPointwiseHeuristic for ('pointwise', 'hip', None)")
    return mod


def _patch_inductor_codegen_reduction(mod):
    if getattr(mod, "__amda_inductor_reduction_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod
    cls = getattr(mod, "ROCmReductionHeuristic", None)
    reg_mod = _get_inductor_heuristic_registry()
    if cls is None or reg_mod is None:
        return mod
    reg = getattr(reg_mod, "_HEURISTIC_REGISTRY", None)
    cache = getattr(reg_mod, "_HEURISTIC_CACHE", None)
    if isinstance(reg, dict):
        reg[("reduction", "hip", None)] = cls
    if hasattr(cache, "clear"):
        cache.clear()
    mod.__amda_inductor_reduction_shimmed__ = True
    _trace_triton("registered ROCmReductionHeuristic for ('reduction', 'hip', None)")
    return mod


def _patch_inductor_codegen_triton_utils(mod):
    if getattr(mod, "__amda_inductor_triton_utils_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod
    orig_fn = getattr(mod, "use_uint8_triton_storage_for_cuda_float8_e4m3fn", None)
    if not callable(orig_fn):
        return mod

    def _amda_use_uint8_fp8(*args, **kwargs):
        if _amda_inductor_amd_tuning_active():
            return False
        return orig_fn(*args, **kwargs)

    mod.use_uint8_triton_storage_for_cuda_float8_e4m3fn = _amda_use_uint8_fp8
    mod.__amda_inductor_triton_utils_shimmed__ = True
    _trace_triton("patched torch._inductor.codegen.triton_utils fp8 cc<89 guard")
    return mod


def _patch_inductor_codegen_triton(mod):
    if getattr(mod, "__amda_inductor_codegen_triton_shimmed__", False):
        return mod
    if not _amda_inductor_amd_tuning_active():
        return mod

    tu_mod = sys.modules.get("torch._inductor.codegen.triton_utils")
    if tu_mod is not None:
        if not getattr(tu_mod, "__amda_inductor_triton_utils_shimmed__", False):
            _patch_inductor_codegen_triton_utils(tu_mod)
        tu_fn = getattr(tu_mod, "use_uint8_triton_storage_for_cuda_float8_e4m3fn", None)
        if callable(tu_fn) and hasattr(mod, "use_uint8_triton_storage_for_cuda_float8_e4m3fn"):
            mod.use_uint8_triton_storage_for_cuda_float8_e4m3fn = tu_fn

    patched_any = False
    for obj in list(mod.__dict__.values()):
        if not isinstance(obj, type):
            continue
        orig_fn = obj.__dict__.get("inductor_meta_common")
        if callable(orig_fn):
            def _make_wrapper(fn):
                def _amda_inductor_meta_common(self, *args, **kwargs):
                    meta = fn(self, *args, **kwargs)
                    if _amda_inductor_amd_tuning_active() and isinstance(meta, dict):
                        dev_type = meta.get("device_type")
                        if dev_type is None:
                            dev_type = getattr(self, "device_type", None)
                        if dev_type in (None, "cuda", "hip"):
                            meta["is_hip"] = True
                    return meta

                return _amda_inductor_meta_common

            obj.inductor_meta_common = _make_wrapper(orig_fn)
            patched_any = True

        orig_run_loads = obj.__dict__.get("_run_loads_enabled")
        if callable(orig_run_loads):
            def _make_run_loads_wrapper(fn):
                def _amda_run_loads_enabled(self, *args, **kwargs):
                    if _amda_inductor_amd_tuning_active():
                        return False
                    return fn(self, *args, **kwargs)

                return _amda_run_loads_enabled

            obj._run_loads_enabled = _make_run_loads_wrapper(orig_run_loads)
            patched_any = True

    if patched_any:
        mod.__amda_inductor_codegen_triton_shimmed__ = True
        _trace_triton("patched torch._inductor.codegen.triton inductor_meta_common is_hip=True & _run_loads_enabled guard")
    return mod


# ============================================================================
# Native AMDA TileLang backend hook (tilelang 0.1.16+, zero libamdhip64/libstub_hip)
# ============================================================================

_AMDA_TILELANG_TEST_PROPS = None
_AMDA_TILELANG_HOST_CUDA_TLS = threading.local()
_AMDA_TILELANG_FORCE_CUDA_TLS = threading.local()
_AMDA_TILELANG_BRIDGE_REGISTERED = False


def _trace_tilelang(msg):
    if os.environ.get("AMDA_TRACE_TILELANG_BACKEND") == "1":
        sys.stderr.write(f"[amda_tilelang] {msg}\n")


def _find_amda_cuda_home_dir():
    configured = _configure_cuda_home()
    if configured and os.path.isdir(configured):
        return configured
    candidates = []
    if DEFAULT_AMDA_CUDA_HOME:
        candidates.append(DEFAULT_AMDA_CUDA_HOME)
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.normpath(os.path.join(here, "..", "..", "..", "amda_cuda_home")))
    candidates.append(os.path.normpath(os.path.join(here, "..", "amda_cuda_home")))
    candidates.append(os.path.join(here, "amda_cuda_home"))
    for cand in candidates:
        if cand and os.path.isdir(cand):
            return cand
    return None


def _find_amda_hipcc():
    ch = _find_amda_cuda_home_dir()
    if not ch:
        return None
    hipcc = os.path.join(ch, "bin", "hipcc")
    return hipcc if os.path.isfile(hipcc) else None


def _amda_tilelang_arch_and_warp():
    if _AMDA_TILELANG_TEST_PROPS is not None:
        raw = _AMDA_TILELANG_TEST_PROPS
    else:
        raw = _amda_inductor_amd_props(0)
    if not isinstance(raw, dict):
        return None
    arch = str(raw.get("arch", "") or "").split(":", 1)[0].strip()
    if not arch.startswith("gfx"):
        return None
    ws = raw.get("warp_size", raw.get("warpSize"))
    warp_size = int(ws) if ws else (64 if arch.startswith("gfx9") else 32)
    max_shmem = int(raw.get("max_shared_mem", 0) or 0)
    return (arch, warp_size, max_shmem)


def _amda_native_tilelang_available():
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return False
    if os.environ.get("AMDA_TILELANG_FORCE_CUDA") == "1":
        return False
    if getattr(_AMDA_TILELANG_FORCE_CUDA_TLS, "active", False):
        return False
    return bool(_amda_tilelang_arch_and_warp() is not None and _find_amda_hipcc())


def _tilelang_cache_dir():
    base = os.environ.get("AMDA_CACHE_DIR", "").strip()
    if base:
        return os.path.join(base, "tilelang")
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return os.path.join(xdg, "amda", "tilelang")
    home = os.environ.get("HOME", "").strip()
    if home:
        return os.path.join(home, ".cache", "amda", "tilelang")
    return None


def _make_amda_tilelang_hip_target(arch, warp_size, max_shmem=65536):
    eff_shmem = int(max_shmem) if max_shmem and int(max_shmem) > 0 else 65536
    target_dict = {
        "kind": "hip",
        "mcpu": arch,
        "mtriple": "amdgcn-amd-amdhsa-hcc",
        "thread_warp_size": warp_size,
        "max_shared_memory_per_block": eff_shmem,
        "max_threads_per_block": 1024,
        "max_num_threads": 1024,
    }
    try:
        from tvm.target import Target
        return Target(target_dict)
    except Exception:
        return target_dict


def _tilelang_is_fallback_error(exc):
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "shared memory",
            "exceeds",
            "lds",
            "outofresources",
            "inline ptx",
            "ptx instruction",
            "unsupported ptx",
        )
    )


def _patch_tilelang_contrib_rocm(mod):
    if getattr(mod, "__amda_tilelang_rocm_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    orig_find_rocm = getattr(mod, "find_rocm_path", None)
    orig_find_hipcc = getattr(mod, "find_hipcc", None)
    orig_get_arch = getattr(mod, "get_rocm_arch", None)

    def _amda_find_rocm_path():
        if _amda_native_tilelang_available():
            hipcc = _find_amda_hipcc()
            if hipcc:
                return os.path.dirname(os.path.dirname(hipcc))
        return orig_find_rocm()

    def _amda_find_hipcc():
        if _amda_native_tilelang_available():
            hipcc = _find_amda_hipcc()
            if hipcc:
                return hipcc
        return orig_find_hipcc()

    def _amda_get_rocm_arch(rocm_path=None):
        if _amda_native_tilelang_available():
            info = _amda_tilelang_arch_and_warp()
            if info is not None:
                return info[0]
        return orig_get_arch(rocm_path) if orig_get_arch is not None else "gfx942"

    def _amda_have_matrixcore(compute_version=None):
        if _amda_native_tilelang_available():
            info = _amda_tilelang_arch_and_warp()
            if info is not None:
                arch = info[0]
                return arch.startswith(("gfx9", "gfx11", "gfx12"))
        return orig_have_mc(compute_version) if callable(orig_have_mc) else False

    orig_have_mc = getattr(mod, "have_matrixcore", None)
    if callable(orig_find_rocm):
        mod.find_rocm_path = _amda_find_rocm_path
    if callable(orig_find_hipcc):
        mod.find_hipcc = _amda_find_hipcc
    if callable(orig_get_arch):
        mod.get_rocm_arch = _amda_get_rocm_arch
    if callable(orig_have_mc):
        mod.have_matrixcore = _amda_have_matrixcore
    for reg_mod_name in ("tvm_ffi", "tvm.ffi", "tvm._ffi.registry"):
        rm = sys.modules.get(reg_mod_name)
        rf = getattr(rm, "register_global_func", None) if rm is not None else None
        if callable(rf):
            try:
                rf("tvm_callback_rocm_get_arch", f=_amda_get_rocm_arch, override=True)
            except TypeError:
                try:
                    rf("tvm_callback_rocm_get_arch", _amda_get_rocm_arch, True)
                except Exception:
                    pass
            break
    mod.__amda_tilelang_rocm_shimmed__ = True
    _trace_tilelang("patched tilelang.contrib.rocm")
    return mod


def _patch_tilelang_contrib_hipcc(mod):
    if getattr(mod, "__amda_tilelang_hipcc_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod

    if hasattr(mod, "find_rocm_path"):
        orig_fr = mod.find_rocm_path
        mod.find_rocm_path = lambda: (
            os.path.dirname(os.path.dirname(_find_amda_hipcc()))
            if _amda_native_tilelang_available() and _find_amda_hipcc()
            else orig_fr()
        )
    if hasattr(mod, "find_hipcc"):
        orig_fh = mod.find_hipcc
        mod.find_hipcc = lambda: (
            _find_amda_hipcc()
            if _amda_native_tilelang_available() and _find_amda_hipcc()
            else orig_fh()
        )
    if hasattr(mod, "get_rocm_arch"):
        orig_ga = mod.get_rocm_arch
        mod.get_rocm_arch = lambda rocm_path=None: (
            _amda_tilelang_arch_and_warp()[0]
            if _amda_native_tilelang_available() and _amda_tilelang_arch_and_warp() is not None
            else orig_ga(rocm_path)
        )

    orig_compile_hip = getattr(mod, "compile_hip", None)
    if not callable(orig_compile_hip):
        return mod

    def _amda_compile_hip(code, target_format="hsaco", arch=None, options=None, path_target=None, verbose=False):
        if not _amda_native_tilelang_available():
            return orig_compile_hip(
                code, target_format=target_format, arch=arch, options=options,
                path_target=path_target, verbose=verbose,
            )

        info = _amda_tilelang_arch_and_warp()
        eff_arch = arch or (info[0] if info is not None else "gfx942")
        if isinstance(options, str):
            norm_opts = [options]
        elif options is None:
            norm_opts = []
        else:
            norm_opts = list(options)
        ch = _find_amda_cuda_home_dir()
        if ch:
            inc_flag = "-I" + os.path.join(ch, "include")
            if inc_flag not in norm_opts:
                norm_opts.append(inc_flag)

        use_cache = path_target is None and os.environ.get("AMDA_DISABLE_TILELANG_CACHE") != "1"
        cdir = _tilelang_cache_dir() if use_cache else None
        if cdir:
            import hashlib
            h = hashlib.sha256()
            h.update(eff_arch.encode("utf-8"))
            h.update(b"\0")
            h.update(str(target_format).encode("utf-8"))
            h.update(b"\0")
            for opt in norm_opts:
                h.update(str(opt).encode("utf-8"))
                h.update(b"\0")
            h.update(code.encode("utf-8") if isinstance(code, str) else bytes(code))
            key = h.hexdigest()
            os.makedirs(cdir, exist_ok=True)
            cache_path = os.path.join(cdir, f"{key}.{eff_arch}.hsaco")
            if os.path.isfile(cache_path):
                with open(cache_path, "rb") as f:
                    cached = f.read()
                if cached.startswith(b"\x7fELF"):
                    _trace_tilelang(f"cache hit {key[:12]}.{eff_arch}.hsaco ({len(cached)} B)")
                    return bytearray(cached)

            lock_path = cache_path + ".lock"
            try:
                import fcntl
                lock_fd = open(lock_path, "a+b")
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            except Exception:
                lock_fd = None
            try:
                if os.path.isfile(cache_path):
                    with open(cache_path, "rb") as f:
                        cached = f.read()
                    if cached.startswith(b"\x7fELF"):
                        return bytearray(cached)
                data = orig_compile_hip(
                    code, target_format=target_format, arch=eff_arch, options=norm_opts,
                    path_target=path_target, verbose=verbose,
                )
                raw = bytes(data)
                if raw.startswith(b"\x7fELF"):
                    tmp_path = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
                    with open(tmp_path, "wb") as f:
                        f.write(raw)
                    os.replace(tmp_path, cache_path)
                    _trace_tilelang(f"cache store {key[:12]}.{eff_arch}.hsaco ({len(raw)} B)")
                return data
            finally:
                if lock_fd is not None:
                    try:
                        import fcntl
                        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
                    except Exception:
                        pass
                    lock_fd.close()

        return orig_compile_hip(
            code, target_format=target_format, arch=eff_arch, options=norm_opts,
            path_target=path_target, verbose=verbose,
        )

    mod.compile_hip = _amda_compile_hip
    mod.__amda_tilelang_hipcc_shimmed__ = True
    _trace_tilelang("patched tilelang.contrib.hipcc (AMDA hipcc + SHA-256 cache)")
    return mod


def _patch_tilelang_rocm_target(mod):
    if getattr(mod, "__amda_tilelang_rocm_target_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    orig_avail = getattr(mod, "check_hip_availability", None)
    orig_arch = getattr(mod, "_detect_rocm_arch", None)
    orig_detect = getattr(mod, "_detect_rocm_target", None)

    def _amda_check_hip_availability():
        if _amda_native_tilelang_available():
            return True
        return orig_avail() if callable(orig_avail) else False

    def _amda_detect_rocm_arch():
        if _amda_native_tilelang_available():
            info = _amda_tilelang_arch_and_warp()
            if info is not None:
                return info[0]
        return orig_arch() if callable(orig_arch) else None

    def _amda_detect_rocm_target():
        if _amda_native_tilelang_available():
            info = _amda_tilelang_arch_and_warp()
            if info is not None:
                return _make_amda_tilelang_hip_target(info[0], info[1], info[2])
        return orig_detect() if callable(orig_detect) else None

    mod.check_hip_availability = _amda_check_hip_availability
    mod._detect_rocm_arch = _amda_detect_rocm_arch
    mod._detect_rocm_target = _amda_detect_rocm_target
    reg_fn = getattr(mod, "register_target_detector", None)
    if callable(reg_fn):
        try:
            reg_fn("hip", _amda_detect_rocm_target, override=True)
        except Exception:
            pass
    _register_amda_rocm_to_cuda_module_bridge()
    mod.__amda_tilelang_rocm_target_shimmed__ = True
    _trace_tilelang("patched tilelang.rocm.target")
    return mod


def _patch_tilelang_backend_target(mod):
    if getattr(mod, "__amda_tilelang_backend_target_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    orig_determine = getattr(mod, "determine_target", None)
    if not callable(orig_determine):
        return mod

    def _amda_determine_target(target="auto", *args, **kwargs):
        if _amda_native_tilelang_available():
            is_cuda_kind = False
            if target == "auto" or target == "cuda":
                is_cuda_kind = True
            elif isinstance(target, dict) and target.get("kind") == "cuda":
                is_cuda_kind = True
            else:
                kind = getattr(getattr(target, "kind", None), "name", None)
                if kind == "cuda":
                    is_cuda_kind = True
            if is_cuda_kind:
                info = _amda_tilelang_arch_and_warp()
                if info is not None:
                    hip_target = _make_amda_tilelang_hip_target(info[0], info[1], info[2])
                    _trace_tilelang(f"redirected target={target!r} -> hip ({info[0]}, warp={info[1]})")
                    return orig_determine(hip_target, *args, **kwargs)
        return orig_determine(target, *args, **kwargs)

    mod.determine_target = _amda_determine_target
    _register_amda_rocm_to_cuda_module_bridge()
    mod.__amda_tilelang_backend_target_shimmed__ = True
    _trace_tilelang("patched tilelang.backend.target.determine_target")
    return mod


def _register_amda_rocm_to_cuda_module_bridge():
    global _AMDA_TILELANG_BRIDGE_REGISTERED
    if _AMDA_TILELANG_BRIDGE_REGISTERED:
        return True
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return False
    get_fn = None
    reg_fn = None
    for mod_name in ("tvm_ffi", "tvm.ffi", "tvm._ffi.registry"):
        m = sys.modules.get(mod_name)
        if m is None:
            try:
                m = __import__(mod_name, fromlist=["get_global_func", "register_global_func"])
            except Exception:
                continue
        gf = getattr(m, "get_global_func", None)
        rf = getattr(m, "register_global_func", None)
        if callable(gf) and callable(rf):
            get_fn = gf
            reg_fn = rf
            break
    if get_fn is None or reg_fn is None:
        return False
    try:
        cuda_create = get_fn("ffi.Module.create.cuda")
        cuda_load = get_fn("ffi.Module.load_from_bytes.cuda")
    except Exception:
        return False
    if cuda_create is None or cuda_load is None:
        return False

    def _amda_rocm_module_create(code, fmt, fmap, source):
        fmt_str = str(fmt)
        mapped_fmt = "cubin" if fmt_str == "hsaco" else fmt
        mapped_code = code if code else source
        if isinstance(source, dict) or (hasattr(source, "keys") and hasattr(source, "__getitem__")):
            mapped_source = {str(k): str(source[k]) for k in source.keys()}
            if "hip" in mapped_source and "cuda" not in mapped_source:
                mapped_source["cuda"] = mapped_source["hip"]
            src_keys = sorted(mapped_source.keys())
            cuda_src_len = len(mapped_source.get("cuda", ""))
            _trace_tilelang(
                f"bridging ffi.Module.create.rocm (fmt={fmt_str}) -> cuda ({mapped_fmt}, "
                f"code_len={len(mapped_code) if hasattr(mapped_code, '__len__') else -1}, "
                f"src_keys={src_keys}, cuda_src_len={cuda_src_len})"
            )
        else:
            mapped_source = (
                source
                if source
                else (code if fmt_str != "hsaco" and isinstance(code, str) else source)
            )
            _trace_tilelang(
                f"bridging ffi.Module.create.rocm (fmt={fmt_str}) -> cuda ({mapped_fmt}, "
                f"code_len={len(mapped_code) if hasattr(mapped_code, '__len__') else -1}, "
                f"src_len={len(mapped_source) if hasattr(mapped_source, '__len__') else -1})"
            )
        return cuda_create(mapped_code, mapped_fmt, fmap, mapped_source)

    def _amda_rocm_module_load_bytes(data):
        _trace_tilelang("bridging ffi.Module.load_from_bytes.{hsaco,hip} -> cuda")
        return cuda_load(data)

    try:
        reg_fn("ffi.Module.create.rocm", f=_amda_rocm_module_create, override=True)
        reg_fn("ffi.Module.load_from_bytes.hsaco", f=_amda_rocm_module_load_bytes, override=True)
        reg_fn("ffi.Module.load_from_bytes.hip", f=_amda_rocm_module_load_bytes, override=True)
    except TypeError:
        reg_fn("ffi.Module.create.rocm", _amda_rocm_module_create, True)
        reg_fn("ffi.Module.load_from_bytes.hsaco", _amda_rocm_module_load_bytes, True)
        reg_fn("ffi.Module.load_from_bytes.hip", _amda_rocm_module_load_bytes, True)

    try:
        cuda_dev_api = get_fn("device_api.cuda")
    except Exception:
        cuda_dev_api = None
    if cuda_dev_api is not None:
        try:
            reg_fn("device_api.rocm", f=cuda_dev_api, override=True)
        except TypeError:
            reg_fn("device_api.rocm", cuda_dev_api, True)
        _trace_tilelang("overrode TVM device_api.rocm -> device_api.cuda (zero /opt/rocm)")

    _AMDA_TILELANG_BRIDGE_REGISTERED = True
    _trace_tilelang("registered ROCm->CUDA TVM module bridge (zero libstub_hip/libamdhip64)")
    return True


def _patch_tilelang_rocm_codegen(mod):
    if getattr(mod, "__amda_tilelang_rocm_codegen_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    _register_amda_rocm_to_cuda_module_bridge()
    mod.__amda_tilelang_rocm_codegen_shimmed__ = True
    return mod


def _patch_tilelang_rocm_pipeline(mod):
    if getattr(mod, "__amda_tilelang_rocm_pipeline_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    orig_pipeline = getattr(mod, "ROCMPassPipelineBody", None)
    if not callable(orig_pipeline):
        return mod

    def _amda_rocm_pipeline_body(ir_mod, target):
        _register_amda_rocm_to_cuda_module_bridge()
        prev = getattr(_AMDA_TILELANG_HOST_CUDA_TLS, "active", False)
        _AMDA_TILELANG_HOST_CUDA_TLS.active = _amda_native_tilelang_available()
        try:
            return orig_pipeline(ir_mod, target)
        finally:
            _AMDA_TILELANG_HOST_CUDA_TLS.active = prev

    mod.ROCMPassPipelineBody = _amda_rocm_pipeline_body
    mod.__amda_tilelang_rocm_pipeline_shimmed__ = True
    _trace_tilelang("patched tilelang.rocm.pipeline.ROCMPassPipelineBody")
    return mod


def _rebind_host_primfuncs_to_cuda(ir_mod):
    try:
        from tvm.target import Target
        from tvm import IRModule
    except Exception:
        Target = None
        IRModule = None

    funcs = getattr(ir_mod, "functions", None)
    if not funcs:
        return ir_mod
    updated = {}
    changed = False
    for gvar, fn in funcs.items():
        attrs = getattr(fn, "attrs", None)
        tgt = attrs.get("target") if attrs is not None else None
        kind_name = getattr(getattr(tgt, "kind", None), "name", None)
        host = getattr(tgt, "host", None)
        if kind_name == "hip" and host is not None:
            new_tgt = Target("cuda", host=host) if Target is not None else types.SimpleNamespace(
                kind=types.SimpleNamespace(name="cuda"), host=host
            )
            updated[gvar] = fn.with_attr("target", new_tgt)
            changed = True
            _trace_tilelang(f"rebound host PrimFunc {gvar} target hip -> cuda (kDLCUDA=2)")
        else:
            updated[gvar] = fn
    if not changed:
        return ir_mod
    if IRModule is not None:
        return IRModule(updated, attrs=getattr(ir_mod, "attrs", None))
    return types.SimpleNamespace(functions=updated)


def _patch_tilelang_transform(mod):
    if getattr(mod, "__amda_tilelang_transform_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    orig_make_packed_api = getattr(mod, "MakePackedAPI", None)
    if not callable(orig_make_packed_api):
        return mod

    def _amda_make_packed_api():
        inner_pass = orig_make_packed_api()
        def _run_pass(ir_mod, ctx=None):
            if getattr(_AMDA_TILELANG_HOST_CUDA_TLS, "active", False) and _amda_native_tilelang_available():
                ir_mod = _rebind_host_primfuncs_to_cuda(ir_mod)
            return inner_pass(ir_mod)
        try:
            from tvm.ir.transform import module_pass
            return module_pass(_run_pass, opt_level=0, name="AmdaTileLangMakePackedAPI")
        except Exception:
            return _run_pass

    mod.MakePackedAPI = _amda_make_packed_api
    mod.__amda_tilelang_transform_shimmed__ = True
    _trace_tilelang("patched tilelang.transform.MakePackedAPI (host-only hip -> cuda)")
    return mod


def _patch_tilelang_jit_adapter_libgen(mod):
    if getattr(mod, "__amda_tilelang_libgen_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    if hasattr(mod, "find_rocm_path"):
        orig_fr = mod.find_rocm_path
        mod.find_rocm_path = lambda: (
            os.path.dirname(os.path.dirname(_find_amda_hipcc()))
            if _amda_native_tilelang_available() and _find_amda_hipcc()
            else orig_fr()
        )
    if hasattr(mod, "find_hipcc"):
        orig_fh = mod.find_hipcc
        mod.find_hipcc = lambda: (
            _find_amda_hipcc()
            if _amda_native_tilelang_available() and _find_amda_hipcc()
            else orig_fh()
        )
    if hasattr(mod, "get_rocm_arch"):
        orig_ga = mod.get_rocm_arch
        mod.get_rocm_arch = lambda rocm_path=None: (
            _amda_tilelang_arch_and_warp()[0]
            if _amda_native_tilelang_available() and _amda_tilelang_arch_and_warp() is not None
            else orig_ga(rocm_path)
        )
    lg_cls = getattr(mod, "LibraryGenerator", None)
    orig_compile = getattr(lg_cls, "compile_lib", None) if lg_cls is not None else None
    if callable(orig_compile):
        def _amda_compile_lib(self, timeout=None):
            if _amda_native_tilelang_available():
                kind = getattr(getattr(getattr(self, "target", None), "kind", None), "name", None)
                if kind == "hip":
                    ch = _find_amda_cuda_home_dir()
                    if ch:
                        inc_flag = "-I" + os.path.join(ch, "include")
                        flags = list(self.compile_flags or [])
                        if inc_flag not in flags:
                            flags.append(inc_flag)
                            self.compile_flags = flags
            return orig_compile(self, timeout=timeout)
        lg_cls.compile_lib = _amda_compile_lib
    mod.__amda_tilelang_libgen_shimmed__ = True
    _trace_tilelang("patched tilelang.jit.adapter.libgen")
    return mod


def _patch_tilelang_jit_kernel(mod):
    if getattr(mod, "__amda_tilelang_jit_kernel_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    jk_cls = getattr(mod, "JITKernel", None)
    orig_init = getattr(jk_cls, "__init__", None) if jk_cls is not None else None
    if not callable(orig_init):
        return mod

    def _amda_jit_kernel_init(self, *args, **kwargs):
        if not _amda_native_tilelang_available():
            return orig_init(self, *args, **kwargs)
        req_target = kwargs.get("target", "auto")
        if req_target not in ("auto", "cuda", None):
            return orig_init(self, *args, **kwargs)
        try:
            return orig_init(self, *args, **kwargs)
        except Exception as exc:
            if not _tilelang_is_fallback_error(exc):
                raise
            _trace_tilelang(f"HIP compile fallback to CUDA/PTX due to: {exc}")
            prev = getattr(_AMDA_TILELANG_FORCE_CUDA_TLS, "active", False)
            _AMDA_TILELANG_FORCE_CUDA_TLS.active = True
            try:
                return orig_init(self, *args, **kwargs)
            finally:
                _AMDA_TILELANG_FORCE_CUDA_TLS.active = prev

    jk_cls.__init__ = _amda_jit_kernel_init
    mod.__amda_tilelang_jit_kernel_shimmed__ = True
    _trace_tilelang("patched tilelang.jit.kernel.JITKernel")
    return mod


def _patch_tilelang_env(mod):
    if getattr(mod, "__amda_tilelang_env_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    ch = _find_amda_cuda_home_dir()
    if ch and os.path.isfile(os.path.join(ch, "bin", "hipcc")):
        os.environ.setdefault("ROCM_PATH", ch)
        os.environ.setdefault("ROCM_HOME", ch)
        if hasattr(mod, "ROCM_HOME"):
            mod.ROCM_HOME = ch
        env_obj = getattr(mod, "env", None)
        if env_obj is not None and hasattr(env_obj, "ROCM_HOME"):
            try:
                env_obj.ROCM_HOME = ch
            except Exception:
                pass
    mod.__amda_tilelang_env_shimmed__ = True
    _trace_tilelang(f"patched tilelang.env (ROCM_HOME={ch})")
    return mod


def _make_amda_tvm_rocm_proxy(info):
    arch, warp_size, max_shmem = info
    cuda_dev = None
    try:
        import tvm.runtime as _tvm_rt
        cuda_fn = getattr(_tvm_rt, "cuda", None)
        if callable(cuda_fn):
            cuda_dev = cuda_fn(0)
    except Exception:
        cuda_dev = None
    props = _amda_inductor_amd_props(0) if _AMDA_TILELANG_TEST_PROPS is None else _AMDA_TILELANG_TEST_PROPS
    cu_count = int(props.get("multiprocessor_count", props.get("multi_processor_count", 304)) or 304) if isinstance(props, dict) else 304
    l2_bytes = int(props.get("l2_cache_size_bytes", 0) or 0) if isinstance(props, dict) else 0
    eff_shmem = int(max_shmem) if max_shmem and int(max_shmem) > 0 else 65536
    comp_ver = "9.4" if arch.startswith("gfx94") else ("9.5" if arch.startswith("gfx95") else ("9.0" if arch.startswith("gfx9") else "11.0"))

    _warp = int(warp_size)

    class _AmdaRocmDeviceProxy:
        exist = True
        max_shared_memory_per_block = eff_shmem
        warp_size = _warp
        multi_processor_count = cu_count
        compute_version = comp_ver
        l2_cache_size_bytes = l2_bytes

        def __getattr__(self, name):
            if cuda_dev is not None:
                return getattr(cuda_dev, name)
            raise AttributeError(name)

    return _AmdaRocmDeviceProxy()


def _patch_tilelang_carver_arch(mod):
    if getattr(mod, "__amda_tilelang_carver_arch_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    for cls_name in ("CDNA", "RDNA"):
        cls = getattr(mod, cls_name, None)
        orig_init = getattr(cls, "__init__", None) if cls is not None else None
        if not callable(orig_init):
            continue

        def _make_init(orig):
            def _amda_arch_init(self, *args, **kwargs):
                if not _amda_native_tilelang_available():
                    return orig(self, *args, **kwargs)
                info = _amda_tilelang_arch_and_warp()
                tvm_mod = getattr(mod, "tvm", None)
                tvm_rt = getattr(tvm_mod, "runtime", None) if tvm_mod is not None else None
                if info is None or tvm_rt is None or not hasattr(tvm_rt, "rocm"):
                    return orig(self, *args, **kwargs)
                orig_rocm = tvm_rt.rocm
                proxy = _make_amda_tvm_rocm_proxy(info)
                tvm_rt.rocm = lambda idx=0: proxy
                try:
                    return orig(self, *args, **kwargs)
                finally:
                    tvm_rt.rocm = orig_rocm
            return _amda_arch_init

        cls.__init__ = _make_init(orig_init)
    mod.__amda_tilelang_carver_arch_shimmed__ = True
    _trace_tilelang(f"patched {getattr(mod, '__name__', 'carver.arch')} (avoid tvm.runtime.rocm)")
    return mod


import re as _amda_tl_re
_AMDA_TL_KERNEL_PAT = r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?\w+"


def _amda_match_global_kernel(source, annotation="__global__"):
    for line in source.split("\n"):
        if annotation in line:
            matched = _amda_tl_re.findall(_AMDA_TL_KERNEL_PAT, line)
            if len(matched) >= 1:
                return source.index(matched[0])
    raise ValueError(
        f"No global kernel found in the source code (len={len(source)}, annotation={annotation!r})"
    )


def _amda_match_declare_kernel(source, annotation="__global__"):
    for line in source.split("\n"):
        if annotation in line:
            matched = _amda_tl_re.findall(_AMDA_TL_KERNEL_PAT, line)
            if len(matched) >= 1:
                return source.index(matched[0] + "(")
    raise ValueError(
        f"No global kernel found in the source code (len={len(source)}, annotation={annotation!r})"
    )


def _patch_tilelang_jit_adapter_utils(mod):
    if getattr(mod, "__amda_tilelang_adapter_utils_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    mod.match_global_kernel = _amda_match_global_kernel
    mod.match_declare_kernel = _amda_match_declare_kernel
    mod.__amda_tilelang_adapter_utils_shimmed__ = True
    _trace_tilelang("patched tilelang.jit.adapter.utils (2-arg __launch_bounds__)")
    return mod


def _patch_tilelang_jit_adapter_wrapper(mod):
    if getattr(mod, "__amda_tilelang_adapter_wrapper_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    mod.match_global_kernel = _amda_match_global_kernel
    mod.match_declare_kernel = _amda_match_declare_kernel
    mod.__amda_tilelang_adapter_wrapper_shimmed__ = True
    _trace_tilelang("patched tilelang.jit.adapter.wrapper (2-arg __launch_bounds__)")
    return mod


def _patch_tilelang_jit_adapter_tvm_ffi(mod):
    if getattr(mod, "__amda_tilelang_adapter_tvm_ffi_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") == "1":
        return mod
    orig_use_raw = getattr(mod, "use_raw_stream", None)
    if not callable(orig_use_raw):
        return mod

    def _amda_use_raw_stream(dev, stream):
        if _amda_native_tilelang_available():
            dl_fn = getattr(dev, "dlpack_device_type", None)
            dev_type = dl_fn() if callable(dl_fn) else getattr(dev, "device_type", None)
            if dev_type == 10:
                idx = getattr(dev, "index", getattr(dev, "device_id", 0))
                rt_mod = getattr(mod, "runtime", None)
                dev_fn = getattr(rt_mod, "device", None) if rt_mod is not None else None
                if callable(dev_fn):
                    dev = dev_fn(2, idx)
                    _trace_tilelang(f"remapped use_raw_stream kDLROCM(10) -> kDLCUDA(2) dev={idx}")
        return orig_use_raw(dev, stream)

    mod.use_raw_stream = _amda_use_raw_stream
    mod.__amda_tilelang_adapter_tvm_ffi_shimmed__ = True
    _trace_tilelang("patched tilelang.jit.adapter.tvm_ffi.use_raw_stream")
    return mod


# ============================================================================
# Native AMDA Numba-CUDA fast-path hook (numba.cuda & numba-cuda 0.30+)
# ============================================================================

_AMDA_NUMBA_NVVM_LIB = None
_AMDA_NUMBA_TEST_COMPILER = None


def _trace_numba(msg):
    if os.environ.get("AMDA_TRACE_NUMBA_BACKEND") == "1":
        sys.stderr.write(f"[amda_numba] {msg}\n")


def _find_amda_nvvm_lib():
    global _AMDA_NUMBA_NVVM_LIB
    if _AMDA_NUMBA_NVVM_LIB is not None:
        return _AMDA_NUMBA_NVVM_LIB
    ch = _find_amda_cuda_home_dir()
    dirs = [os.environ.get("AMDA_LIB_DIR", "").strip(), DEFAULT_AMDA_LIB_DIR]
    if ch:
        dirs.append(os.path.join(ch, "nvvm", "lib64"))
        dirs.append(os.path.join(ch, "lib64"))
    names = (
        "libnvvm.so.4",
        "libnvvm.so",
        "libamda_nvrtc.so",
        "libnvvm.4.dylib",
        "libnvvm.dylib",
        "libamda_nvrtc.dylib",
    )
    seen = set()
    for d in dirs:
        if not d:
            continue
        for n in names:
            cand = os.path.join(d, n)
            if cand in seen or not os.path.isfile(cand):
                continue
            seen.add(cand)
            try:
                mode = getattr(os, "RTLD_LAZY", 1) | getattr(os, "RTLD_LOCAL", 0)
                lib = ctypes.CDLL(cand, mode=mode)
                if hasattr(lib, "amda_compile_nvvm_ir_to_hsaco") and hasattr(lib, "amda_free_buffer"):
                    lib.amda_compile_nvvm_ir_to_hsaco.argtypes = [
                        ctypes.POINTER(ctypes.c_char_p),
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.c_int,
                        ctypes.c_char_p,
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.c_char_p,
                        ctypes.c_size_t,
                    ]
                    lib.amda_compile_nvvm_ir_to_hsaco.restype = ctypes.c_int
                    lib.amda_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                    lib.amda_free_buffer.restype = None
                    _AMDA_NUMBA_NVVM_LIB = lib
                    _trace_numba(f"loaded native NVVM-IR->HSACO compiler from {cand}")
                    return lib
            except OSError:
                continue
    return None


def _nvvm_ir_list_has_inline_ptx(ir_strs):
    for ir in ir_strs:
        for line in str(ir).splitlines():
            code = line.split(";", 1)[0]
            if ("call " in code or "invoke " in code) and (
                " asm " in code or "\tasm " in code or " asm(" in code
            ):
                return True
    return False


def _compile_nvvm_irs_to_hsaco(ir_strs, arch=None):
    if _AMDA_NUMBA_TEST_COMPILER is not None:
        return _AMDA_NUMBA_TEST_COMPILER(list(ir_strs), arch)
    lib = _find_amda_nvvm_lib()
    if lib is None:
        raise RuntimeError("AMDA libnvvm with amda_compile_nvvm_ir_to_hsaco not found")
    encoded = [s.encode("utf-8") if isinstance(s, str) else bytes(s) for s in ir_strs]
    n = len(encoded)
    ptrs_t = ctypes.c_char_p * n
    lens_t = ctypes.c_size_t * n
    ptrs = ptrs_t(*encoded)
    lens = lens_t(*[len(b) for b in encoded])
    arch_b = arch.encode("utf-8") if arch else None
    out_ptr = ctypes.c_void_p()
    out_len = ctypes.c_size_t(0)
    err_buf = ctypes.create_string_buffer(2048)
    rc = lib.amda_compile_nvvm_ir_to_hsaco(
        ptrs, lens, ctypes.c_int(n), arch_b,
        ctypes.byref(out_ptr), ctypes.byref(out_len),
        err_buf, ctypes.sizeof(err_buf),
    )
    if rc != 0:
        msg = err_buf.value.decode("utf-8", errors="ignore")
        raise RuntimeError(f"amda_compile_nvvm_ir_to_hsaco failed (rc={rc}): {msg}")
    try:
        raw = ctypes.string_at(out_ptr.value, out_len.value)
    finally:
        lib.amda_free_buffer(out_ptr, out_len.value)
    if not raw.startswith(b"\x7fELF"):
        raise RuntimeError("amda_compile_nvvm_ir_to_hsaco returned non-ELF payload")
    return raw


def _patch_numba_cuda_paths(mod):
    if getattr(mod, "__amda_numba_paths_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_NUMBA_BACKEND") == "1":
        return mod
    _configure_cuda_home()
    orig_get_paths = getattr(mod, "get_cuda_paths", None)
    if callable(orig_get_paths):
        def _amda_get_cuda_paths(*args, **kwargs):
            _configure_cuda_home()
            return orig_get_paths(*args, **kwargs)
        mod.get_cuda_paths = _amda_get_cuda_paths
    mod.__amda_numba_paths_shimmed__ = True
    _trace_numba(f"patched {getattr(mod, '__name__', 'cuda_paths')} to ensure CUDA_HOME")
    return mod


def _patch_numba_cuda_codegen(mod):
    if getattr(mod, "__amda_numba_codegen_shimmed__", False):
        return mod
    if os.environ.get("AMDA_DISABLE_NUMBA_BACKEND") == "1":
        return mod
    lib_cls = getattr(mod, "CUDACodeLibrary", None)
    orig_get_cubin = getattr(lib_cls, "get_cubin", None) if lib_cls is not None else None
    if not callable(orig_get_cubin):
        return mod

    def _amda_get_cubin(self, cc=None):
        if os.environ.get("AMDA_DISABLE_NUMBA_BACKEND") == "1":
            return orig_get_cubin(self, cc=cc)
        if os.environ.get("AMDA_NUMBA_FORCE_PTX") == "1":
            _trace_numba("AMDA_NUMBA_FORCE_PTX=1; using PTX->nvJitLink fallback")
            return orig_get_cubin(self, cc=cc)
        if bool(getattr(self, "_linking_files", None)):
            _trace_numba("_linking_files non-empty; using PTX->nvJitLink fallback")
            return orig_get_cubin(self, cc=cc)
        if bool(getattr(self, "needs_cudadevrt", False)):
            _trace_numba("needs_cudadevrt=True; using PTX->nvJitLink fallback")
            return orig_get_cubin(self, cc=cc)

        ensure_cc = getattr(self, "_ensure_cc", None)
        if callable(ensure_cc):
            eff_cc = ensure_cc(cc)
        elif cc is not None:
            eff_cc = cc
        else:
            dev_mod = getattr(mod, "devices", None)
            try:
                eff_cc = dev_mod.get_context().device.compute_capability if dev_mod else (8, 0)
            except Exception:
                eff_cc = (8, 0)

        cache = getattr(self, "_cubin_cache", None)
        if isinstance(cache, dict):
            cached = cache.get(eff_cc)
            if cached:
                return cached

        irs = list(getattr(self, "llvm_strs", ()) or ())
        if not irs or _nvvm_ir_list_has_inline_ptx(irs):
            if irs:
                _trace_numba("inline PTX detected in NVVM IR; falling back to PTX->nvJitLink")
            return orig_get_cubin(self, cc=cc)

        props = _amda_inductor_amd_props(0) if _AMDA_NUMBA_TEST_COMPILER is None else {"arch": "gfx942"}
        arch = props.get("arch") if isinstance(props, dict) else None
        try:
            hsaco = _compile_nvvm_irs_to_hsaco(irs, arch=arch)
        except Exception as exc:
            _trace_numba(f"native NVVM->HSACO failed, falling back to PTX: {exc}")
            return orig_get_cubin(self, cc=cc)

        driver_mod = getattr(mod, "driver", None)
        obj_code_cls = getattr(driver_mod, "ObjectCode", None) if driver_mod is not None else None
        if obj_code_cls is not None and callable(getattr(obj_code_cls, "from_cubin", None)):
            result = obj_code_cls.from_cubin(hsaco)
        else:
            result = hsaco

        if isinstance(cache, dict):
            cache[eff_cc] = result
        linfo = getattr(self, "_linkerinfo_cache", None)
        if isinstance(linfo, dict):
            linfo[eff_cc] = "amda-native-nvvm-hsaco"
        _trace_numba(f"compiled {len(irs)} NVVM IR module(s) -> COv5 HSACO ({len(hsaco)} B)")
        return result

    lib_cls.get_cubin = _amda_get_cubin
    mod.__amda_numba_codegen_shimmed__ = True
    _trace_numba(f"patched {getattr(mod, '__name__', 'codegen')}.CUDACodeLibrary.get_cubin")
    return mod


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


def vllm_gdn_prefill_conv(
    x,
    weight,
    conv_states,
    query_start_loc,
    cache_indices,
    has_initial_state,
    a,
    b,
    A_log,
    dt_bias,
    q,
    k,
    v,
    g,
    beta,
    num_k_heads,
    head_dim,
    output_g_exp,
    beta_scale,
    null_block_id,
):
    num_tokens = x.size(0)
    H = int(num_k_heads)
    HV = int(A_log.size(0))
    D = int(head_dim)
    num_seqs = int(query_start_loc.size(0)) - 1
    if num_tokens == 0 or num_seqs == 0:
        return
    if (
        os.environ.get("AMDA_DISABLE_GDN_PREFILL_CONV_TRITON") != "1"
        and num_seqs == 1
        and D == 128
        and cache_indices is not None
        and has_initial_state is not None
        and x.size(1) == (2 * H + HV) * D
    ):
        kern = _get_amda_gdn_prefill_conv_kernel()
        block_t = 16 if num_tokens <= 256 else 32
        num_warps = 2 if block_t == 16 else 4
        nbid = -1 if null_block_id is None else int(null_block_id)
        grid = ((num_tokens + block_t - 1) // block_t, 2 * H + HV)
        kern[grid](
            x, weight, conv_states, query_start_loc, cache_indices, has_initial_state,
            a, b, A_log, dt_bias, q, k, v, g, beta,
            x.stride(0),
            conv_states.stride(0), conv_states.stride(1), conv_states.stride(2),
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            num_tokens,
            H=H, HV=HV, D=D,
            OUTPUT_G_EXP=bool(output_g_exp),
            BETA_SCALE=float(beta_scale),
            NULL_BLOCK_ID=nbid,
            BLOCK_T=block_t,
            num_warps=num_warps,
        )
        return

    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import fused_post_conv_prep
    conv_out = causal_conv1d_fn(
        x.transpose(0, 1),
        weight,
        None,
        activation="silu",
        conv_states=conv_states,
        has_initial_state=has_initial_state,
        cache_indices=cache_indices,
        query_start_loc=query_start_loc,
    ).transpose(0, 1)
    q_out, k_out, v_out, g_out, beta_out = fused_post_conv_prep(
        conv_out, a, b, A_log, dt_bias,
        num_k_heads=H, head_k_dim=D, head_v_dim=D,
        apply_l2norm=True, output_g_exp=output_g_exp, beta_scale=beta_scale,
    )
    q.copy_(q_out)
    k.copy_(k_out)
    v.copy_(v_out)
    g.copy_(g_out)
    beta.copy_(beta_out)


def vllm_fused_gdn_decode_post_conv_mtp(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    state_indices,
    cu_seqlens,
    num_accepted_tokens,
    state,
    output_gate,
    norm_weight,
    out=None,
    scale=128**-0.5,
    norm_eps=1e-5,
    output_gate_activation="silu",
    enable_pdl=False,
):
    import torch
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (
        fused_gdn_decode_post_conv_mtp_triton,
    )
    if out is None:
        out = torch.empty_like(output_gate)
    return fused_gdn_decode_post_conv_mtp_triton(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        state,
        output_gate,
        norm_weight,
        out,
        scale,
        norm_eps,
        output_gate_activation,
    )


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
    "silu_and_mul_per_block_quant": vllm_silu_and_mul_per_block_quant,
    "moe_sum": vllm_moe_sum,
    "dynamic_scaled_fp8_quant": vllm_dynamic_scaled_fp8_quant,
    "dynamic_per_token_scaled_fp8_quant": vllm_dynamic_per_token_scaled_fp8_quant,
    "per_token_quant_fp8": vllm_dynamic_per_token_scaled_fp8_quant,
    "per_token_group_quant_fp8": vllm_per_token_group_quant_fp8,
    "per_token_group_fp8_quant": vllm_per_token_group_fp8_quant,
    "cooperative_topk": vllm_qsa_topk,
    "persistent_topk": vllm_qsa_topk,
    "gdn_prefill_conv": vllm_gdn_prefill_conv,
    "fused_gdn_decode_post_conv_mtp": vllm_fused_gdn_decode_post_conv_mtp,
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


def _patch_vllm_flashinfer(mod):
    if getattr(mod, "__amda_flashinfer_patched__", False):
        return mod
    def _always_false(*args, **kwargs):
        return False
    patched = 0
    for attr in dir(mod):
        if attr.startswith("has_flashinfer") and callable(getattr(mod, attr, None)):
            setattr(mod, attr, _always_false)
            patched += 1
    mod.__amda_flashinfer_patched__ = True
    _trace(f"patched vllm.utils.flashinfer ({patched} has_flashinfer* checks -> False)")
    return mod


def _patch_vllm_import_utils(mod):
    if getattr(mod, "__amda_cutedsl_patched__", False):
        return mod
    if callable(getattr(mod, "has_cutedsl", None)):
        mod.has_cutedsl = lambda *args, **kwargs: False
    mod.__amda_cutedsl_patched__ = True
    _trace("patched vllm.utils.import_utils (has_cutedsl -> False)")
    return mod


def _patch_vllm_system_utils(mod):
    if getattr(mod, "__amda_system_utils_shimmed__", False):
        return mod
    orig_find = getattr(mod, "find_loaded_libraries", None)
    if callable(orig_find):
        def _amda_find_loaded_libraries(lib_name):
            paths = orig_find(lib_name)
            if paths or lib_name not in ("libcudart", "libcuda"):
                return paths
            found = {}
            try:
                with open("/proc/self/maps") as f:
                    for line in f:
                        start = line.find("/")
                        if start == -1:
                            continue
                        path = line[start:].strip()
                        if os.path.basename(path).startswith("libamda_cuda."):
                            found[path] = None
            except OSError:
                pass
            if found:
                return list(found)
            fallback = _find_amda_libcuda_path()
            return [fallback] if fallback else []

        mod.find_loaded_libraries = _amda_find_loaded_libraries
    mod.__amda_system_utils_shimmed__ = True
    _trace("patched vllm.utils.system_utils (find_loaded_libraries -> AMDA fallback)")
    return mod


def _patch_vllm_cutedsl_skinny_gemm(mod):
    if getattr(mod, "__amda_cutedsl_patched__", False):
        return mod
    mod._cutedsl_available = False
    mod.__amda_cutedsl_patched__ = True
    _trace("patched vllm skinny_gemm (_cutedsl_available -> False)")
    return mod


def _patch_vllm_topk_topp_triton(mod):
    if getattr(mod, "__amda_topk_topp_amd_patched__", False):
        return mod
    if (
        not _amda_inductor_amd_tuning_active()
        or os.environ.get("AMDA_DISABLE_TOPK_TOPP_AMD_TUNE") == "1"
    ):
        return mod
    amd = _amda_inductor_amd_props(0)
    if not isinstance(amd, dict) or amd.get("warp_size") != 64:
        return mod
    try:
        import triton.language as tl
    except Exception:
        return mod
    mod.BINS = 128
    mod.ROUNDS = 5
    mod.WARPS = 8
    mod.BIN_SCALE = 128 / 16.0
    mod.TAIL_RANGE = tl.constexpr(128 / 32.0)
    mod.GATHER_SCAN = tl.constexpr(True)
    mod.RELAXED_POLL = tl.constexpr(True)
    mod.__amda_topk_topp_amd_patched__ = True
    _trace(f"patched {getattr(mod, '__name__', 'topk_topp_triton')} (Wave64 BINS=128 ROUNDS=5 WARPS=8 GATHER_SCAN=True RELAXED_POLL=True)")
    return mod


_AMDA_GDN_PREFILL_CONV_KERNEL = None
_AMDA_GDN_PREFILL_CONV_MOD_CACHE = {}


def _get_amda_gdn_prefill_conv_kernel():
    global _AMDA_GDN_PREFILL_CONV_KERNEL
    if _AMDA_GDN_PREFILL_CONV_KERNEL is not None:
        return _AMDA_GDN_PREFILL_CONV_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _amda_gdn_prefill_conv_1seq_kernel(
        x_ptr,
        w_ptr,
        cs_ptr,
        qsl_ptr,
        ci_ptr,
        hi_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        stride_x_tok,
        stride_cs_seq,
        stride_cs_dim,
        stride_cs_tok,
        stride_a_tok,
        stride_a_h,
        stride_b_tok,
        stride_b_h,
        L,
        H: tl.constexpr,
        HV: tl.constexpr,
        D: tl.constexpr,
        OUTPUT_G_EXP: tl.constexpr,
        BETA_SCALE: tl.constexpr,
        NULL_BLOCK_ID: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        i_tb = tl.program_id(0)
        i_blk = tl.program_id(1)
        bos = tl.load(qsl_ptr).to(tl.int64)
        eos = tl.load(qsl_ptr + 1).to(tl.int64)
        seq_len = eos - bos
        if seq_len <= 0:
            return
        t_start = i_tb.to(tl.int64) * BLOCK_T
        if t_start >= seq_len:
            return

        offs_d = tl.arange(0, D)
        c_off = i_blk * D + offs_d
        offs_t = tl.arange(0, BLOCK_T)
        t_rel = t_start + offs_t
        mask_t = t_rel < seq_len
        t_abs = bos + t_rel

        w_base = w_ptr + c_off * 4
        w0 = tl.load(w_base + 0).to(tl.float32)
        w1 = tl.load(w_base + 1).to(tl.float32)
        w2 = tl.load(w_base + 2).to(tl.float32)
        w3 = tl.load(w_base + 3).to(tl.float32)

        slot = tl.load(ci_ptr).to(tl.int64)
        if NULL_BLOCK_ID >= 0:
            has_slot = slot != NULL_BLOCK_ID
        else:
            has_slot = tl.full((), True, tl.int1)
        use_init = has_slot & (tl.load(hi_ptr).to(tl.int32) != 0)
        cs_base = cs_ptr + slot * stride_cs_seq + c_off * stride_cs_dim

        # Preload initial state once when i_tb == 0 (safe to update conv_states[slot] in-place afterwards).
        c0 = tl.zeros((D,), dtype=tl.float32)
        c1 = tl.zeros((D,), dtype=tl.float32)
        c2 = tl.zeros((D,), dtype=tl.float32)
        if i_tb == 0:
            if use_init:
                c0 = tl.load(cs_base + 0 * stride_cs_tok).to(tl.float32)
                c1 = tl.load(cs_base + 1 * stride_cs_tok).to(tl.float32)
                c2 = tl.load(cs_base + 2 * stride_cs_tok).to(tl.float32)

        # Tap 3 (oldest: t - 3) -> w0
        src3 = t_rel - 3
        in3_x = mask_t & (src3 >= 0)
        x3 = tl.load(x_ptr + (bos + src3)[:, None] * stride_x_tok + c_off[None, :], mask=in3_x[:, None], other=0.0).to(tl.float32)
        if i_tb == 0:
            if use_init:
                h3 = tl.where(src3[:, None] == -3, c0[None, :], tl.where(src3[:, None] == -2, c1[None, :], tl.where(src3[:, None] == -1, c2[None, :], 0.0)))
                x3 = tl.where(src3[:, None] >= 0, x3, h3)

        # Tap 2 (t - 2) -> w1
        src2 = t_rel - 2
        in2_x = mask_t & (src2 >= 0)
        x2 = tl.load(x_ptr + (bos + src2)[:, None] * stride_x_tok + c_off[None, :], mask=in2_x[:, None], other=0.0).to(tl.float32)
        if i_tb == 0:
            if use_init:
                h2 = tl.where(src2[:, None] == -2, c1[None, :], tl.where(src2[:, None] == -1, c2[None, :], 0.0))
                x2 = tl.where(src2[:, None] >= 0, x2, h2)

        # Tap 1 (t - 1) -> w2
        src1 = t_rel - 1
        in1_x = mask_t & (src1 >= 0)
        x1 = tl.load(x_ptr + (bos + src1)[:, None] * stride_x_tok + c_off[None, :], mask=in1_x[:, None], other=0.0).to(tl.float32)
        if i_tb == 0:
            if use_init:
                h1 = tl.where(src1[:, None] == -1, c2[None, :], 0.0)
                x1 = tl.where(src1[:, None] >= 0, x1, h1)

        # Tap 0 (current: t) -> w3
        x0 = tl.load(x_ptr + t_abs[:, None] * stride_x_tok + c_off[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)

        acc = x3 * w0[None, :] + x2 * w1[None, :] + x1 * w2[None, :] + x0 * w3[None, :]
        y = acc * tl.sigmoid(acc)

        # Update conv_states[slot, c_off, 0..3] solely from i_tb == 0 (no cross-CTA RAW race).
        if i_tb == 0:
            if has_slot:
                # j = 0 -> seq_len - 3
                s0 = seq_len - 3
                v0_x = tl.load(x_ptr + (bos + s0) * stride_x_tok + c_off, mask=(s0 >= 0), other=0.0).to(tl.float32)
                v0 = tl.where(s0 >= 0, v0_x, tl.where(s0 == -2, c1, tl.where(s0 == -1, c2, 0.0)))
                # j = 1 -> seq_len - 2
                s1 = seq_len - 2
                v1_x = tl.load(x_ptr + (bos + s1) * stride_x_tok + c_off, mask=(s1 >= 0), other=0.0).to(tl.float32)
                v1 = tl.where(s1 >= 0, v1_x, tl.where(s1 == -1, c2, 0.0))
                # j = 2 -> seq_len - 1
                s2 = seq_len - 1
                v2 = tl.load(x_ptr + (bos + s2) * stride_x_tok + c_off, mask=(s2 >= 0), other=0.0).to(tl.float32)
                tl.store(cs_base + 0 * stride_cs_tok, v0.to(cs_ptr.dtype.element_ty))
                tl.store(cs_base + 1 * stride_cs_tok, v1.to(cs_ptr.dtype.element_ty))
                tl.store(cs_base + 2 * stride_cs_tok, v2.to(cs_ptr.dtype.element_ty))

        if i_blk < H:
            inv = tl.rsqrt(tl.sum(y * y, axis=1) + 1e-6)
            y_norm = y * inv[:, None]
            tl.store(q_ptr + (t_abs[:, None] * (H * D)) + i_blk * D + offs_d[None, :], y_norm.to(q_ptr.dtype.element_ty), mask=mask_t[:, None])
        elif i_blk < 2 * H:
            i_h = i_blk - H
            inv = tl.rsqrt(tl.sum(y * y, axis=1) + 1e-6)
            y_norm = y * inv[:, None]
            tl.store(k_ptr + (t_abs[:, None] * (H * D)) + i_h * D + offs_d[None, :], y_norm.to(k_ptr.dtype.element_ty), mask=mask_t[:, None])
        else:
            i_hv = i_blk - 2 * H
            tl.store(v_ptr + (t_abs[:, None] * (HV * D)) + i_hv * D + offs_d[None, :], y.to(v_ptr.dtype.element_ty), mask=mask_t[:, None])
            a_v = tl.load(a_ptr + t_abs * stride_a_tok + i_hv * stride_a_h, mask=mask_t, other=0.0).to(tl.float32)
            b_v = tl.load(b_ptr + t_abs * stride_b_tok + i_hv * stride_b_h, mask=mask_t, other=0.0).to(tl.float32)
            A_log_v = tl.load(A_log_ptr + i_hv).to(tl.float32)
            dt_bias_v = tl.load(dt_bias_ptr + i_hv).to(tl.float32)
            xv = a_v + dt_bias_v
            sp = tl.where(xv > 0.0, xv + tl.log(1.0 + tl.exp(-xv)), tl.log(1.0 + tl.exp(xv)))
            sp = tl.where(xv <= 20.0, sp, xv)
            gv = -tl.exp(A_log_v) * sp
            if OUTPUT_G_EXP:
                gv = tl.exp(gv)
            bv = tl.sigmoid(b_v)
            if BETA_SCALE != 1.0:
                bv = bv * BETA_SCALE
            gb_off = t_abs * HV + i_hv
            tl.store(g_ptr + gb_off, gv, mask=mask_t)
            tl.store(beta_ptr + gb_off, bv, mask=mask_t)

    _AMDA_GDN_PREFILL_CONV_KERNEL = _amda_gdn_prefill_conv_1seq_kernel
    return _AMDA_GDN_PREFILL_CONV_KERNEL


_AMDA_SCOPED_ROCM_STATE = threading.local()


def _decode_kfd_gfx_target_version(ver):
    ver = int(ver)
    if ver <= 0:
        return ""
    major = ver // 10000
    minor = (ver // 100) % 100
    step = ver % 100
    if major < 9 or major > 15:
        return ""
    return f"gfx{major}{minor:x}{step:x}"


def _amda_detect_gcn_arch_no_cuda_init(nodes_glob="/sys/class/kfd/kfd/topology/nodes/*/properties"):
    cached = _AMDA_INDUCTOR_AMD_PROPS_CACHE.get(0)
    if isinstance(cached, dict) and cached.get("arch"):
        return str(cached["arch"]).split(":", 1)[0].strip()
    if _AMDA_TRITON_TEST_UTILS_FACTORY is not None:
        raw = _AMDA_TRITON_TEST_UTILS_FACTORY().get_device_properties(0)
        if isinstance(raw, dict) and raw.get("arch"):
            return str(raw["arch"]).split(":", 1)[0].strip()
    if _AMDA_TRITON_DRIVER_INSTANCE is not None:
        raw = _AMDA_TRITON_DRIVER_INSTANCE.utils.get_device_properties(0)
        if isinstance(raw, dict) and raw.get("arch"):
            return str(raw["arch"]).split(":", 1)[0].strip()
    for path in sorted(glob.glob(nodes_glob)):
        try:
            simd_count = 0
            gfx_ver = 0
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 2:
                        continue
                    if parts[0] == "simd_count":
                        simd_count = int(parts[1])
                    elif parts[0] == "gfx_target_version":
                        gfx_ver = int(parts[1])
            if simd_count > 0 and gfx_ver > 0:
                arch = _decode_kfd_gfx_target_version(gfx_ver)
                if arch:
                    return arch
        except Exception:
            continue
    props = _amda_inductor_amd_props(0)
    if isinstance(props, dict) and props.get("arch"):
        return str(props["arch"]).split(":", 1)[0].strip()
    return ""


@contextlib.contextmanager
def _amda_scoped_rocm_route(pkg_name):
    pkgs = getattr(_AMDA_SCOPED_ROCM_STATE, "pkgs", None)
    if pkgs is None:
        pkgs = {}
        _AMDA_SCOPED_ROCM_STATE.pkgs = pkgs
    pkgs[pkg_name] = pkgs.get(pkg_name, 0) + 1
    try:
        yield
    finally:
        cnt = pkgs.get(pkg_name, 0) - 1
        if cnt <= 0:
            pkgs.pop(pkg_name, None)
        else:
            pkgs[pkg_name] = cnt


def _purge_submodules(prefix):
    dot_prefix = prefix + "."
    for key in [k for k in sys.modules if k == prefix or k.startswith(dot_prefix)]:
        sys.modules.pop(key, None)


class _AmdaRocmPlatformLoader(importlib.abc.Loader):
    def __init__(self, orig_loader):
        self._orig = orig_loader

    def create_module(self, spec):
        if self._orig is not None and hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        arch = _amda_detect_gcn_arch_no_cuda_init()
        torch_cuda = None
        orig_gdp = None
        if arch:
            try:
                import torch
                torch_cuda = getattr(torch, "cuda", None)
                orig_gdp = getattr(torch_cuda, "get_device_properties", None)
            except Exception:
                torch_cuda = None
                orig_gdp = None
            if callable(orig_gdp):
                def _amda_no_init_gdp(device=None):
                    if (
                        device is None
                        or device == 0
                        or device == "cuda"
                        or device == "cuda:0"
                        or (getattr(device, "type", None) == "cuda" and getattr(device, "index", None) in (0, None))
                    ):
                        return types.SimpleNamespace(gcnArchName=arch)
                    props = orig_gdp(device)
                    if not hasattr(props, "gcnArchName"):
                        return types.SimpleNamespace(gcnArchName=arch)
                    return props
                torch_cuda.get_device_properties = _amda_no_init_gdp
        try:
            self._orig.exec_module(module)
        finally:
            if torch_cuda is not None and orig_gdp is not None:
                torch_cuda.get_device_properties = orig_gdp
        if arch:
            module._get_gcn_arch = lambda _a=arch: _a
            module.__amda_rocm_platform_bridged__ = True
            _trace(f"bridged vllm.platforms.rocm (_GCN_ARCH={arch}, fork-safe no CUDA init)")


def _amd_pkg_hard_requires_aiter(amd_dir):
    if importlib.util.find_spec("aiter") is not None:
        return False
    import ast
    skip_dirs = {"mono", "specialized_decode", "largestep", "__pycache__"}
    for root, dirs, files in os.walk(amd_dir):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(root, fn)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    src = f.read()
            except OSError:
                continue
            if "aiter" not in src:
                continue
            try:
                tree = ast.parse(src, filename=path)
            except SyntaxError:
                continue
            stack = [(tree, False, False)]
            while stack:
                node, in_try, in_if = stack.pop()
                if isinstance(node, ast.Import):
                    if not in_try and not in_if:
                        for alias in node.names:
                            if alias.name == "aiter" or alias.name.startswith("aiter."):
                                return True
                    continue
                if isinstance(node, ast.ImportFrom):
                    if not in_try and not in_if and node.level == 0:
                        mod = node.module or ""
                        if mod == "aiter" or mod.startswith("aiter."):
                            return True
                    continue
                next_try = in_try or isinstance(node, ast.Try)
                next_if = in_if or isinstance(node, ast.If)
                for child in ast.iter_child_nodes(node):
                    stack.append((child, next_try, next_if))
    return False


class _AmdaVllmVendorModelLoader(importlib.abc.Loader):
    def __init__(self, orig_loader, fullname):
        self._orig = orig_loader
        self._fullname = fullname

    def create_module(self, spec):
        if self._orig is not None and hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        if "vllm.platforms.cuda" in sys.modules:
            _patch_vllm_cuda_platform(sys.modules["vllm.platforms.cuda"])
        base_keys = ("__name__", "__package__", "__path__", "__spec__", "__loader__", "__file__", "__cached__")
        base_snapshot = {k: module.__dict__[k] for k in base_keys if k in module.__dict__}
        try:
            with _amda_scoped_rocm_route(self._fullname):
                self._orig.exec_module(module)
        except (ImportError, ModuleNotFoundError) as exc:
            _purge_submodules(f"{self._fullname}.amd")
            module.__dict__.clear()
            module.__dict__.update(base_snapshot)
            _trace(f"{self._fullname}: amd path unavailable ({exc}); falling back to nvidia")
            self._orig.exec_module(module)
            module.__amda_amd_model_routed__ = False
            return

        failed = [False]
        pkg_name = self._fullname

        def _wrap_lazy_fn(orig_fn, fn_label):
            def _wrapped(*args, **kwargs):
                if failed[0]:
                    return orig_fn(*args, **kwargs)
                try:
                    with _amda_scoped_rocm_route(pkg_name):
                        return orig_fn(*args, **kwargs)
                except (ImportError, ModuleNotFoundError) as exc:
                    _purge_submodules(f"{pkg_name}.amd")
                    failed[0] = True
                    _trace(f"{pkg_name}.{fn_label}: amd path unavailable ({exc}); falling back to nvidia")
                    return orig_fn(*args, **kwargs)
            return _wrapped

        orig_getattr = module.__dict__.get("__getattr__")
        if callable(orig_getattr):
            module.__getattr__ = _wrap_lazy_fn(orig_getattr, "__getattr__")
        orig_plat_mod = module.__dict__.get("platform_module")
        if callable(orig_plat_mod):
            module.platform_module = _wrap_lazy_fn(orig_plat_mod, "platform_module")
        module.__amda_amd_model_routed__ = True
        _trace(f"routed {pkg_name} -> amd path (with automatic nvidia fallback)")


def _patch_vllm_triton_attn(mod):
    if getattr(mod, "__amda_triton_attn_fa2_patched__", False):
        return mod
    impl_cls = getattr(mod, "TritonAttentionImpl", None)
    if impl_cls is None:
        return mod
    orig_forward = getattr(impl_cls, "forward", None)
    if not callable(orig_forward):
        return mod
    attn_type_enum = getattr(mod, "AttentionType", None)
    enc_types = tuple(
        t for t in (
            getattr(attn_type_enum, "ENCODER_ONLY", None),
            getattr(attn_type_enum, "ENCODER", None),
        )
        if t is not None
    )

    def _amda_triton_attn_forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if (
            os.environ.get("AMDA_DISABLE_VLLM_FA2_PREFILL") != "1"
            and attn_metadata is not None
            and output_scale is None
            and output_block_scale is None
            and key is not None
            and value is not None
            and not getattr(self, "_is_per_token_head_quant", False)
            and getattr(getattr(self, "_kv_quant_mode", None), "name", "NONE") == "NONE"
            and getattr(self, "alibi_slopes", None) is None
            and getattr(self, "sinks", None) is None
            and not getattr(self, "logits_soft_cap", None)
            and attn_metadata.causal is True
            and getattr(attn_metadata, "mm_prefix_range_tensor", None) is None
            and getattr(attn_metadata, "rswa_prefix_lens", None) is None
            and getattr(self, "attn_type", None) not in enc_types
        ):
            import torch
            qsl = attn_metadata.query_start_loc
            if (
                qsl is not None
                and qsl.shape[0] == 2
                and query.ndim == 3
                and key.ndim == 3
                and value.ndim == 3
                and output.ndim == 3
                and query.is_cuda
                and key.is_cuda
                and value.is_cuda
                and output.is_cuda
                and query.dtype in (torch.bfloat16, torch.float16)
                and query.dtype == key.dtype == value.dtype == output.dtype
            ):
                num_actual = int(attn_metadata.num_actual_tokens)
                max_q = int(attn_metadata.max_query_len)
                max_k = int(attn_metadata.max_seq_len)
                d = int(query.shape[2])
                nhq = int(query.shape[1])
                nhkv = int(key.shape[1])
                win = getattr(self, "sliding_window", (-1, -1))
                win_ok = (
                    win is None
                    or win == (-1, -1)
                    or (
                        isinstance(win, (tuple, list))
                        and len(win) == 2
                        and int(win[0]) >= max_k - 1
                        and int(win[1]) in (-1, 0)
                    )
                )
                if (
                    max_q >= 16
                    and num_actual == max_q == max_k
                    and d in (64, 128)
                    and nhkv > 0
                    and nhq % nhkv == 0
                    and key.shape[0] >= max_q
                    and value.shape[0] >= max_q
                    and output.shape[0] >= max_q
                    and output.stride(-1) == 1
                    and win_ok
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    q_s = _ensure_last_dim_contiguous(query[:max_q])
                    k_s = _ensure_last_dim_contiguous(key[:max_q])
                    v_s = _ensure_last_dim_contiguous(value[:max_q])
                    o_s = output[:max_q]
                    dt = _torch_dtype_code(torch, q_s.dtype)
                    rc = get_amda_cublas_lib().amdaWheelFlashAttnFwd(
                        _ptr(q_s), _ptr(k_s), _ptr(v_s), _ptr(o_s),
                        ctypes.c_void_p(0), ctypes.c_void_p(0),
                        1, max_q, max_q, nhq, nhkv, d,
                        0, int(q_s.stride(0)), int(q_s.stride(1)),
                        0, int(k_s.stride(0)), int(k_s.stride(1)),
                        0, int(v_s.stride(0)), int(v_s.stride(1)),
                        0, int(o_s.stride(0)), int(o_s.stride(1)),
                        0, float(self.scale), 1,
                        -1, -1, 0.0, int(dt), _stream_ptr(torch, q_s),
                    )
                    _check_status(rc, "amda::vllm_triton_attn_fa2_prefill")
                    return output

        return orig_forward(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )

    impl_cls.forward = _amda_triton_attn_forward
    backend_cls = getattr(mod, "TritonAttentionBackend", None)
    if backend_cls is not None and os.environ.get("AMDA_DISABLE_VLLM_TRITON_HYBRID_BLOCK16") != "1":
        orig_pref = getattr(backend_cls, "get_preferred_block_size", None)
        if callable(orig_pref):
            @classmethod
            def _amda_get_preferred_block_size(cls, default_block_size):
                if os.environ.get("AMDA_DISABLE_VLLM_TRITON_HYBRID_BLOCK16") != "1":
                    try:
                        from vllm.config.vllm import get_current_vllm_config
                        vcfg = get_current_vllm_config()
                        if vcfg is not None and getattr(vcfg, "speculative_config", None) is not None:
                            return 16
                    except Exception:
                        pass
                return orig_pref(default_block_size)
            backend_cls.get_preferred_block_size = _amda_get_preferred_block_size
    mod.__amda_triton_attn_fa2_patched__ = True
    _trace("patched TritonAttentionImpl.forward (uncached pure causal prefill -> amdaWheelFlashAttnFwd)")
    return mod


def _patch_vllm_cuda_platform(mod):
    if (
        not getattr(mod, "__amda_triton_attn_patched__", False)
        and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1"
        and os.environ.get("AMDA_DISABLE_VLLM_TRITON_ATTN") != "1"
    ):
        orig = getattr(mod, "_get_backend_priorities", None)
        if callable(orig):
            def _amda_get_backend_priorities(*args, **kwargs):
                res = list(orig(*args, **kwargs))
                for preferred in ("TRITON_ATTN", "TRITON_MLA"):
                    for i, item in enumerate(res):
                        if getattr(item, "name", None) == preferred:
                            res.insert(0, res.pop(i))
                            break
                return res
            mod._get_backend_priorities = _amda_get_backend_priorities
            mod.__amda_triton_attn_patched__ = True
            _trace("patched vllm.platforms.cuda._get_backend_priorities (TRITON_ATTN/TRITON_MLA first)")

    if (
        not getattr(mod, "__amda_scoped_rocm_patched__", False)
        and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1"
        and os.environ.get("AMDA_DISABLE_VLLM_AMD_MODEL_ROUTE") != "1"
    ):
        base_cls = getattr(mod, "CudaPlatformBase", None)
        if isinstance(base_cls, type):
            def _make_scoped_toggle(attr_name, rocm_val):
                raw = getattr(base_cls, attr_name, None)
                if raw is None:
                    return None
                is_cls_method = isinstance(raw, types.MethodType)
                orig_fn = raw.__func__ if is_cls_method else raw
                if not callable(orig_fn):
                    return None
                def _toggle(target):
                    pkgs = getattr(_AMDA_SCOPED_ROCM_STATE, "pkgs", None)
                    if pkgs:
                        caller = sys._getframe(1).f_globals.get("__name__", "")
                        if caller in pkgs:
                            return rocm_val
                    return orig_fn(target)
                return classmethod(_toggle) if is_cls_method else _toggle
            wrapped_rocm = _make_scoped_toggle("is_rocm", True)
            wrapped_cuda = _make_scoped_toggle("is_cuda", False)
            if wrapped_rocm is not None and wrapped_cuda is not None:
                base_cls.is_rocm = wrapped_rocm
                base_cls.is_cuda = wrapped_cuda
                mod.__amda_scoped_rocm_patched__ = True
                _trace("patched CudaPlatformBase.{is_rocm,is_cuda} (caller-scoped AMD model routing)")

    if (
        not getattr(mod, "__amda_fp8_fnuz_patched__", False)
        and _amda_is_cdna3_fnuz()
    ):
        def _amda_is_fp8_fnuz(cls):
            return True

        def _amda_fp8_dtype(cls):
            import torch
            return torch.float8_e4m3fnuz

        patched_cls = 0
        for cls_name in ("CudaPlatformBase", "CudaPlatform"):
            cls_obj = getattr(mod, cls_name, None)
            if isinstance(cls_obj, type):
                cls_obj.is_fp8_fnuz = classmethod(_amda_is_fp8_fnuz)
                cls_obj.fp8_dtype = classmethod(_amda_fp8_dtype)
                patched_cls += 1
        if patched_cls > 0:
            mod.__amda_fp8_fnuz_patched__ = True
            _trace(f"patched vllm.platforms.cuda ({patched_cls} classes -> CDNA3 float8_e4m3fnuz)")
    return mod


def _patch_vllm_fused_moe(mod):
    if getattr(mod, "__amda_fused_moe_patched__", False):
        return mod
    orig_cfg = getattr(mod, "get_default_config", None)
    if callable(orig_cfg):
        def _amda_get_default_config(*args, **kwargs):
            cfg = orig_cfg(*args, **kwargs)
            if (
                _amda_inductor_amd_tuning_active()
                and isinstance(cfg, dict)
                and "num_stages" in cfg
            ):
                cfg = dict(cfg)
                cfg["num_stages"] = min(int(cfg["num_stages"]), 2)
            return cfg
        mod.get_default_config = _amda_get_default_config
        mod.__amda_fused_moe_patched__ = True
        _trace("patched vllm fused_moe.get_default_config (CDNA/RDNA num_stages <= 2)")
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


def _patch_jax_hardware_utils(mod):
    if getattr(mod, "__amda_jax_hw_patched__", False):
        return mod
    orig_fn = getattr(mod, "has_visible_nvidia_gpu", None)
    if callable(orig_fn):
        def _amda_has_visible_nvidia_gpu():
            if os.environ.get("AMDA_DISABLE_JAX_BACKEND") != "1" and (
                os.path.exists("/dev/kfd") or bool(os.environ.get("AMDA_BACKEND"))
            ):
                return True
            return orig_fn()
        mod.has_visible_nvidia_gpu = _amda_has_visible_nvidia_gpu
        mod.__amda_jax_hw_patched__ = True
        _trace("patched jax._src.hardware_utils.has_visible_nvidia_gpu")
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


class _TorchLoader:
    def __init__(self, loader):
        self._orig = loader

    def __getattr__(self, name):
        return getattr(self._orig, name)

    def exec_module(self, module):
        # Avoid PyTorch's sm50 stubs and expose larger FP32 attention kernels before CUDA init.
        backend = os.environ.get("AMDA_BACKEND", "").lower()
        if "AMDA_CUDA_ARCH" not in os.environ and _gfx1030_only(backend):
            os.environ.setdefault("AMDA_CUDA_ARCH", "80")
            spill = os.environ.setdefault("AMDA_ALLOW_LDS_SPILL", "1")
            _trace(f"torch on gfx1030: AMDA_CUDA_ARCH=80 AMDA_ALLOW_LDS_SPILL={spill}")
        self._orig.exec_module(module)


class _AmdaWheelMetaFinder(importlib.abc.MetaPathFinder):
    def __init__(self, op_shims=True):
        self._active = set()
        self._op_shims = op_shims

    def find_spec(self, fullname, path, target=None):
        if fullname in self._active:
            return None

        hook = None
        fallback = False
        recover_installed_import_err = False
        if fullname == "torch":
            if sys.platform != "linux" or fullname in sys.modules or target is not None:
                return None
        elif not self._op_shims:
            return None
        elif fullname in ("flash_attn_2_cuda", "flash_attn_3_cuda") and os.environ.get("AMDA_DISABLE_FLASH_ATTN_SHIM") != "1":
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
        elif fullname == "vllm.utils.flashinfer" and os.environ.get("AMDA_ALLOW_FLASHINFER") != "1":
            hook = _patch_vllm_flashinfer
        elif fullname == "vllm.utils.import_utils" and os.environ.get("AMDA_ALLOW_CUTEDSL") != "1":
            hook = _patch_vllm_import_utils
        elif fullname == "vllm.utils.system_utils":
            hook = _patch_vllm_system_utils
        elif fullname in ("vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm", "vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm") and os.environ.get("AMDA_ALLOW_CUTEDSL") != "1":
            hook = _patch_vllm_cutedsl_skinny_gemm
        elif fullname == "vllm.platforms.rocm" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
            self._active.add(fullname)
            try:
                orig_spec = importlib.util.find_spec(fullname)
            except Exception:
                orig_spec = None
            finally:
                self._active.discard(fullname)
            if orig_spec is not None and orig_spec.loader is not None:
                orig_spec.loader = _AmdaRocmPlatformLoader(orig_spec.loader)
                return orig_spec
            return None
        elif (
            fullname.startswith("vllm.models.")
            and fullname.count(".") == 2
            and fullname != "vllm.models.common"
            and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1"
            and os.environ.get("AMDA_DISABLE_VLLM_AMD_MODEL_ROUTE") != "1"
            and _amda_detect_gcn_arch_no_cuda_init()
        ):
            self._active.add(fullname)
            try:
                orig_spec = importlib.util.find_spec(fullname)
            except Exception:
                orig_spec = None
            finally:
                self._active.discard(fullname)
            locs = getattr(orig_spec, "submodule_search_locations", None) if orig_spec is not None else None
            amd_dir = None
            has_nv = False
            if locs:
                for base_dir in locs:
                    cand_amd = os.path.join(base_dir, "amd")
                    if amd_dir is None and os.path.isdir(cand_amd):
                        amd_dir = cand_amd
                    if os.path.isdir(os.path.join(base_dir, "nvidia")):
                        has_nv = True
            if (
                orig_spec is not None
                and orig_spec.loader is not None
                and amd_dir is not None
                and has_nv
                and not _amd_pkg_hard_requires_aiter(amd_dir)
            ):
                orig_spec.loader = _AmdaVllmVendorModelLoader(orig_spec.loader, fullname)
                return orig_spec
            return None
        elif fullname == "vllm.v1.sample.ops.topk_topp_triton" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
            hook = _patch_vllm_topk_topp_triton
        elif fullname == "vllm.platforms.cuda":
            hook = _patch_vllm_cuda_platform
        elif fullname == "vllm.v1.attention.backends.triton_attn" and os.environ.get("AMDA_DISABLE_VLLM_FA2_PREFILL") != "1" and os.environ.get("AMDA_DISABLE_FLASH_ATTN_SHIM") != "1":
            hook = _patch_vllm_triton_attn
        elif fullname == "vllm.model_executor.layers.fused_moe.fused_moe" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
            hook = _patch_vllm_fused_moe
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
        elif fullname == "triton.runtime.driver" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
            hook = _patch_triton_runtime_driver
        elif fullname == "triton.backends.amd.compiler" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
            hook = _patch_triton_amd_compiler
        elif fullname == "triton.runtime.autotuner" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
            hook = _patch_triton_runtime_autotuner
        elif fullname == "triton.runtime.jit" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
            hook = _patch_triton_runtime_jit
        elif fullname == "torch._inductor.runtime.triton_helpers" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
            hook = _patch_inductor_triton_helpers
        elif fullname in ("torch._inductor.runtime.static_triton_launcher", "torch._inductor.runtime.static_cuda_launcher") and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
            hook = _patch_inductor_static_triton_launcher
        elif fullname == "torch._inductor.utils" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_utils
        elif fullname == "torch._inductor.runtime.hints" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_runtime_hints
        elif fullname == "torch._inductor.choices" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_choices
        elif fullname == "torch._inductor.heuristics.template.triton" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_template_triton
        elif fullname == "torch._inductor.heuristics.triton_codegen.pointwise" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_codegen_pointwise
        elif fullname == "torch._inductor.heuristics.triton_codegen.reduction" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_codegen_reduction
        elif fullname == "torch._inductor.codegen.triton_utils" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_codegen_triton_utils
        elif fullname == "torch._inductor.codegen.triton" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_codegen_triton
        elif fullname == "torch._inductor.kernel.flex.common" and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_flex_common
        elif fullname in ("torch._inductor.kernel.flex.flex_attention", "torch._inductor.kernel.flex_attention") and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_flex_attention
        elif fullname in ("torch._inductor.kernel.flex.flex_decoding", "torch._inductor.kernel.flex_decoding") and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_flex_decoding
        elif fullname in ("torch._inductor.kernel.mm_common", "torch._inductor.kernel.mm", "torch._inductor.kernel.bmm") and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1" and os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            hook = _patch_inductor_mm_common
        elif fullname == "tilelang.env" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_env
        elif fullname == "tilelang.contrib.rocm" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_contrib_rocm
        elif fullname == "tilelang.contrib.hipcc" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_contrib_hipcc
        elif fullname == "tilelang.rocm.target" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_rocm_target
        elif fullname == "tilelang.backend.target" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_backend_target
        elif fullname == "tilelang.rocm.codegen" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_rocm_codegen
        elif fullname == "tilelang.rocm.pipeline" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_rocm_pipeline
        elif fullname == "tilelang.transform" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_transform
        elif fullname == "tilelang.carver.arch.cdna" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_carver_arch
        elif fullname == "tilelang.carver.arch.rdna" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_carver_arch
        elif fullname == "tilelang.jit.adapter.utils" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_jit_adapter_utils
        elif fullname == "tilelang.jit.adapter.wrapper" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_jit_adapter_wrapper
        elif fullname == "tilelang.jit.adapter.tvm_ffi" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_jit_adapter_tvm_ffi
        elif fullname == "tilelang.jit.adapter.libgen" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_jit_adapter_libgen
        elif fullname == "tilelang.jit.kernel" and os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
            hook = _patch_tilelang_jit_kernel
        elif fullname in ("numba.cuda.codegen", "numba_cuda.numba.cuda.codegen") and os.environ.get("AMDA_DISABLE_NUMBA_BACKEND") != "1":
            hook = _patch_numba_cuda_codegen
        elif fullname in ("numba.cuda.cuda_paths", "numba_cuda.numba.cuda.cuda_paths") and os.environ.get("AMDA_DISABLE_NUMBA_BACKEND") != "1":
            hook = _patch_numba_cuda_paths
        elif fullname == "jax._src.hardware_utils" and os.environ.get("AMDA_DISABLE_JAX_BACKEND") != "1":
            hook = _patch_jax_hardware_utils

        if hook is None and fullname != "torch":
            return None

        self._active.add(fullname)
        try:
            orig_spec = importlib.util.find_spec(fullname)
        except Exception:
            orig_spec = None
        finally:
            self._active.discard(fullname)

        if orig_spec is not None and orig_spec.loader is not None:
            if fullname == "torch":
                orig_spec.loader = _TorchLoader(orig_spec.loader)
                return orig_spec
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
    op_shims = os.environ.get("AMDA_DISABLE_PYTHON_OP_SHIMS") != "1"
    if not op_shims and (sys.platform != "linux" or "torch" in sys.modules):
        return False
    _INSTALLED = True

    sys.meta_path.insert(0, _AmdaWheelMetaFinder(op_shims))
    if not op_shims:
        return False
    _configure_cuda_home()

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
    if "vllm.utils.flashinfer" in sys.modules and os.environ.get("AMDA_ALLOW_FLASHINFER") != "1":
        _patch_vllm_flashinfer(sys.modules["vllm.utils.flashinfer"])
    if "vllm.utils.import_utils" in sys.modules and os.environ.get("AMDA_ALLOW_CUTEDSL") != "1":
        _patch_vllm_import_utils(sys.modules["vllm.utils.import_utils"])
    for sg_mod in ("vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm", "vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm"):
        if sg_mod in sys.modules and os.environ.get("AMDA_ALLOW_CUTEDSL") != "1":
            _patch_vllm_cutedsl_skinny_gemm(sys.modules[sg_mod])
    if "vllm.v1.sample.ops.topk_topp_triton" in sys.modules and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
        _patch_vllm_topk_topp_triton(sys.modules["vllm.v1.sample.ops.topk_topp_triton"])
    if "vllm.platforms.cuda" in sys.modules:
        _patch_vllm_cuda_platform(sys.modules["vllm.platforms.cuda"])
    if "vllm.v1.attention.backends.triton_attn" in sys.modules and os.environ.get("AMDA_DISABLE_VLLM_FA2_PREFILL") != "1" and os.environ.get("AMDA_DISABLE_FLASH_ATTN_SHIM") != "1":
        _patch_vllm_triton_attn(sys.modules["vllm.v1.attention.backends.triton_attn"])
    if "vllm.model_executor.layers.fused_moe.fused_moe" in sys.modules and os.environ.get("AMDA_DISABLE_TRITON_BACKEND") != "1":
        _patch_vllm_fused_moe(sys.modules["vllm.model_executor.layers.fused_moe.fused_moe"])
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
    if os.environ.get("AMDA_DISABLE_TRITON_BACKEND") == "1":
        _amda_native_triton_available()
    else:
        if "triton.runtime.driver" in sys.modules:
            _patch_triton_runtime_driver(sys.modules["triton.runtime.driver"])
        if "triton.backends.amd.compiler" in sys.modules:
            _patch_triton_amd_compiler(sys.modules["triton.backends.amd.compiler"])
        if "triton.runtime.autotuner" in sys.modules:
            _patch_triton_runtime_autotuner(sys.modules["triton.runtime.autotuner"])
        if "triton.runtime.jit" in sys.modules:
            _patch_triton_runtime_jit(sys.modules["triton.runtime.jit"])
        if "torch._inductor.runtime.triton_helpers" in sys.modules:
            _patch_inductor_triton_helpers(sys.modules["torch._inductor.runtime.triton_helpers"])
        for sl_mod in ("torch._inductor.runtime.static_triton_launcher", "torch._inductor.runtime.static_cuda_launcher"):
            if sl_mod in sys.modules:
                _patch_inductor_static_triton_launcher(sys.modules[sl_mod])
        if os.environ.get("AMDA_DISABLE_INDUCTOR_AMD_TUNING") != "1":
            for mod_name, patch_fn in (
                ("torch._inductor.utils", _patch_inductor_utils),
                ("torch._inductor.runtime.hints", _patch_inductor_runtime_hints),
                ("torch._inductor.choices", _patch_inductor_choices),
                ("torch._inductor.heuristics.template.triton", _patch_inductor_template_triton),
                ("torch._inductor.heuristics.triton_codegen.pointwise", _patch_inductor_codegen_pointwise),
                ("torch._inductor.heuristics.triton_codegen.reduction", _patch_inductor_codegen_reduction),
                ("torch._inductor.codegen.triton_utils", _patch_inductor_codegen_triton_utils),
                ("torch._inductor.codegen.triton", _patch_inductor_codegen_triton),
                ("torch._inductor.kernel.flex.common", _patch_inductor_flex_common),
                ("torch._inductor.kernel.flex.flex_attention", _patch_inductor_flex_attention),
                ("torch._inductor.kernel.flex_attention", _patch_inductor_flex_attention),
                ("torch._inductor.kernel.flex.flex_decoding", _patch_inductor_flex_decoding),
                ("torch._inductor.kernel.flex_decoding", _patch_inductor_flex_decoding),
                ("torch._inductor.kernel.mm_common", _patch_inductor_mm_common),
                ("torch._inductor.kernel.mm", _patch_inductor_mm_common),
                ("torch._inductor.kernel.bmm", _patch_inductor_mm_common),
            ):
                if mod_name in sys.modules:
                    patch_fn(sys.modules[mod_name])
    if os.environ.get("AMDA_DISABLE_TILELANG_BACKEND") != "1":
        for mod_name, patch_fn in (
            ("tilelang.env", _patch_tilelang_env),
            ("tilelang.contrib.rocm", _patch_tilelang_contrib_rocm),
            ("tilelang.contrib.hipcc", _patch_tilelang_contrib_hipcc),
            ("tilelang.rocm.target", _patch_tilelang_rocm_target),
            ("tilelang.backend.target", _patch_tilelang_backend_target),
            ("tilelang.rocm.codegen", _patch_tilelang_rocm_codegen),
            ("tilelang.rocm.pipeline", _patch_tilelang_rocm_pipeline),
            ("tilelang.transform", _patch_tilelang_transform),
            ("tilelang.carver.arch.cdna", _patch_tilelang_carver_arch),
            ("tilelang.carver.arch.rdna", _patch_tilelang_carver_arch),
            ("tilelang.jit.adapter.utils", _patch_tilelang_jit_adapter_utils),
            ("tilelang.jit.adapter.wrapper", _patch_tilelang_jit_adapter_wrapper),
            ("tilelang.jit.adapter.tvm_ffi", _patch_tilelang_jit_adapter_tvm_ffi),
            ("tilelang.jit.adapter.libgen", _patch_tilelang_jit_adapter_libgen),
            ("tilelang.jit.kernel", _patch_tilelang_jit_kernel),
        ):
            if mod_name in sys.modules:
                patch_fn(sys.modules[mod_name])
    if os.environ.get("AMDA_DISABLE_NUMBA_BACKEND") != "1":
        for mod_name, patch_fn in (
            ("numba.cuda.cuda_paths", _patch_numba_cuda_paths),
            ("numba_cuda.numba.cuda.cuda_paths", _patch_numba_cuda_paths),
            ("numba.cuda.codegen", _patch_numba_cuda_codegen),
            ("numba_cuda.numba.cuda.codegen", _patch_numba_cuda_codegen),
        ):
            if mod_name in sys.modules:
                patch_fn(sys.modules[mod_name])
    if os.environ.get("AMDA_DISABLE_JAX_BACKEND") != "1" and "jax._src.hardware_utils" in sys.modules:
        _patch_jax_hardware_utils(sys.modules["jax._src.hardware_utils"])
    return True
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn torch_arch_is_selected_only_at_import() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }

        let tmp = std::env::temp_dir().join(format!("amda_torch_arch_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("torch")).unwrap();
        fs::write(
            tmp.join(WHEEL_SHIM_MODULE_FILENAME),
            render_wheel_shims_py(&tmp),
        )
        .unwrap();
        fs::write(
            tmp.join("torch/__init__.py"),
            "import os\narch = os.environ.get('AMDA_CUDA_ARCH')\nspill = os.environ.get('AMDA_ALLOW_LDS_SPILL')\n",
        )
        .unwrap();

        for (setup, arch, spill) in [
            ("topology(100300)", "80", "1"),
            ("topology(100306, 100101)", "80", "1"),
            ("topology(110000)", "None", "None"),
            ("topology(100300, 90402)", "None", "None"),
            ("env['CUDA_VISIBLE_DEVICES'] = '0'\ntopology(100300, 110000)", "None", "None"),
            ("env['CUDA_VISIBLE_DEVICES'] = '-1'\ntopology(100300)", "None", "None"),
            ("env['AMDA_FORCE_GFX_ARCH'] = 'gfx1100'\ntopology(100300)", "None", "None"),
            ("topology(100300, 'bad')", "None", "None"),
            ("topology(100300, None)", "None", "None"),
            ("topology()", "None", "None"),
            ("topology_missing()", "None", "None"),
            ("env['AMDA_CUDA_ARCH'] = '61'", "61", "None"),
            ("env['AMDA_CUDA_ARCH'] = '80'", "80", "None"),
            ("env['AMDA_CUDA_ARCH'] = '89'", "89", "None"),
            ("env['AMDA_CUDA_ARCH'] = ''", "", "None"),
            ("env['AMDA_ALLOW_LDS_SPILL'] = '0'", "80", "0"),
            ("env['AMDA_ALLOW_LDS_SPILL'] = '1'", "80", "1"),
            ("env['AMDA_ALLOW_LDS_SPILL'] = ''", "80", ""),
            ("env['AMDA_CUDA_ARCH'] = '61'\nenv['AMDA_ALLOW_LDS_SPILL'] = '1'", "61", "1"),
            ("env['AMDA_MOCK_ARCH'] = ' GFX1036:xnack- '", "80", "1"),
            ("env['AMDA_MOCK_ARCH'] = 'gfx1100'", "None", "None"),
            ("del env['AMDA_MOCK_ARCH']", "None", "None"),
            ("env['AMDA_DISABLE_PYTHON_OP_SHIMS'] = '1'", "80", "1"),
            ("env['AMDA_DISABLE_SDPA_SHIM'] = '1'", "80", "1"),
            ("sys.platform = 'darwin'", "None", "None"),
            ("import torch", "None", "None"),
            ("skip_import = True", "None", "None"),
        ] {
            let script = format!(
                r#"
import importlib.util, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.getcwd())
import amda_wheel_shims as ws

detect = ws._gfx1030_only
def topology_missing():
    ws._gfx1030_only = lambda backend: detect("kfd", "missing")

def topology(*versions):
    nodes = Path(tempfile.mkdtemp(dir="."))
    for i, version in enumerate((0,) + versions):
        node = nodes / str(i)
        node.mkdir()
        if version is not None:
            (node / "properties").write_text("simd_count %d\ngfx_target_version %s\n" % (i, version))
    ws._gfx1030_only = lambda backend: detect("kfd", nodes)

def settings():
    return env.get("AMDA_CUDA_ARCH"), env.get("AMDA_ALLOW_LDS_SPILL")

sys.platform = "linux"
env = os.environ
skip_import = False
{setup}
before = settings()
op_shims = env.get("AMDA_DISABLE_PYTHON_OP_SHIMS") != "1"
assert ws.install() is op_shims
assert ws.install() is False
if not op_shims:
    assert importlib.util.find_spec("flash_attn_2_cuda") is None
assert importlib.util.find_spec("torch") is not None
assert settings() == before
if not skip_import:
    import torch
    assert str(torch.arch) == sys.argv[1], torch.arch
    assert str(torch.spill) == sys.argv[2], torch.spill
assert list(map(str, settings())) == sys.argv[1:], settings()
assert ws._AMDA_LIB is None
"#
            );
            let out = Command::new("python3")
                .current_dir(&tmp)
                .env_clear()
                .env("PATH", std::env::var_os("PATH").unwrap_or_default())
                .env("AMDA_BACKEND", "mock")
                .env("AMDA_MOCK_ARCH", "gfx1030")
                .env("AMDA_TRACE_WHEEL_SHIMS", "1")
                .args(["-I", "-S", "-c", &script, arch, spill])
                .output()
                .expect("python3 torch import check");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{setup}: {stderr}");
            assert_eq!(
                stderr.matches("AMDA_CUDA_ARCH=80").count(),
                usize::from(arch == "80" && !setup.contains("AMDA_CUDA_ARCH")),
                "{setup}: {stderr}"
            );
        }
        let _ = fs::remove_dir_all(&tmp);
    }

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
        assert!(ch.join("bin/hipcc").is_file());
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
        assert!(ch.join("include/hip/hip_runtime.h").is_file());
        assert!(ch.join("include/hip/hip_fp16.h").is_file());
        assert!(ch.join("include/hip/hip_bf16.h").is_file());
        assert!(ch.join("include/hip/amd_detail/amd_warp_functions.h").is_file());
        assert!(ch.join("include/hip/amd_detail/amd_hip_fp8.h").is_file());
        assert!(ch.join("include/rocwmma/rocwmma.hpp").is_file());
        assert!(ch.join("lib64").is_dir());
        assert!(ch.join("nvvm/libdevice/libdevice.10.bc").is_file());
        assert!(fs::symlink_metadata(ch.join("nvvm/lib64/libnvvm.so.4")).is_ok()
            || fs::symlink_metadata(ch.join("lib64/libnvvm.so.4")).is_ok()
            || !amda_lib.join("libamda_nvrtc.so").is_file());
        assert!(fs::symlink_metadata(ch.join("lib")).is_ok());
        assert!(fs::symlink_metadata(ch.join("lib64/libcudart.so")).is_ok());
        assert!(fs::symlink_metadata(ch.join("lib64/libcublas.so")).is_ok());
        assert!(fs::symlink_metadata(ch.join("lib64/stubs/libcuda.so")).is_ok());

        // Verify `bin/hipcc --version` outputs AMDA clean-room HIP version banner and exits 0
        let hipcc_ver = Command::new(ch.join("bin/hipcc"))
            .arg("--version")
            .output()
            .expect("invoke amda_cuda_home/bin/hipcc --version");
        assert!(hipcc_ver.status.success());
        let hip_stdout = String::from_utf8_lossy(&hipcc_ver.stdout);
        assert!(
            hip_stdout.contains("HIP version: 6.4.0-amda"),
            "unexpected hipcc --version banner: {hip_stdout}"
        );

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

    #[test]
    fn m15_native_triton_driver_hooks_and_c_ext_validate_offline() {
        let tmp = std::env::temp_dir().join(format!("amda_m15_triton_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let sp = tmp.join("site-packages");
        let amda_lib = tmp.join("amda/lib");
        fs::create_dir_all(&sp).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();

        let py_file = sp.join(WHEEL_SHIM_MODULE_FILENAME);
        let py_src = render_wheel_shims_py_with_cuda_home(&amda_lib, None);
        fs::write(&py_file, py_src).unwrap();

        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            let _ = fs::remove_dir_all(&tmp);
            return;
        }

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

        // 1. Verify AMDA_DISABLE_TRITON_BACKEND=1 leaves triton modules untouched.
        let mock_root = tmp.join("mock_triton_sp");
        for rel in [
            "triton/backends/amd",
            "triton/backends/nvidia",
            "triton/compiler",
            "triton/language/extra/hip",
            "triton/runtime",
            "torch/_inductor/runtime",
        ] {
            fs::create_dir_all(mock_root.join(rel)).unwrap();
        }
        fs::write(mock_root.join("triton/__init__.py"), "").unwrap();
        fs::write(mock_root.join("triton/backends/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("triton/backends/driver.py"),
            "class GPUDriver:\n    def __init__(self):\n        self.gpu_init_called = True\n",
        )
        .unwrap();
        fs::write(
            mock_root.join("triton/backends/compiler.py"),
            "class GPUTarget:\n    def __init__(self, backend, arch, warp_size):\n        self.backend = backend\n        self.arch = arch\n        self.warp_size = warp_size\n",
        )
        .unwrap();
        fs::write(mock_root.join("triton/backends/amd/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("triton/backends/amd/driver.py"),
            r#"
from triton.backends.compiler import GPUTarget
from triton.backends.driver import GPUDriver
PyTDMDescriptor = None
PyKernelArg = None
ARG_CONSTEXPR = None
ARG_KERNEL = None
ARG_TUPLE = None
class HIPLauncher:
    pass
class HIPDriver(GPUDriver):
    def __init__(self):
        raise AssertionError("HIPDriver.__init__ must NEVER be called (libamdhip64.so path)")
    def get_current_device(self):
        return 0
    def get_current_target(self):
        props = self.utils.get_device_properties(0)
        return GPUTarget("hip", props["arch"].split(":")[0], props["warpSize"])
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("triton/backends/amd/compiler.py"),
            r#"
class HIPBackend:
    def get_module_map(self):
        from triton.language.extra.hip import libdevice
        return {"triton.language.extra.libdevice": libdevice}
"#,
        )
        .unwrap();
        fs::write(mock_root.join("triton/backends/nvidia/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("triton/backends/nvidia/driver.py"),
            "import types\nclass CudaDriver:\n    def __init__(self):\n        self.kind = 'cuda'\n        self.utils = types.SimpleNamespace(get_device_properties=lambda d: {'max_shared_mem': 101376})\n    @staticmethod\n    def is_active():\n        return True\n    def get_current_target(self):\n        return ('cuda', 89, 32)\n",
        )
        .unwrap();
        fs::write(mock_root.join("triton/compiler/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("triton/compiler/compiler.py"),
            "import functools\nfrom triton.runtime.driver import driver\n@functools.lru_cache()\ndef max_shared_mem(device):\n    return driver.active.utils.get_device_properties(device)['max_shared_mem']\n",
        )
        .unwrap();
        fs::write(mock_root.join("triton/language/__init__.py"), "").unwrap();
        fs::write(mock_root.join("triton/language/extra/__init__.py"), "").unwrap();
        fs::write(mock_root.join("triton/language/extra/hip/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("triton/language/extra/hip/libdevice.py"),
            "TAG = 'hip_libdevice'\n",
        )
        .unwrap();
        fs::write(mock_root.join("triton/runtime/__init__.py"), "").unwrap();
        fs::write(mock_root.join("torch/__init__.py"), "").unwrap();
        fs::write(mock_root.join("torch/_inductor/__init__.py"), "").unwrap();
        fs::write(mock_root.join("torch/_inductor/runtime/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("torch/_inductor/runtime/triton_helpers.py"),
            r#"
from triton.runtime.driver import driver
from triton.backends.nvidia.driver import CudaDriver
def set_driver_to_gpu():
    driver.set_active(CudaDriver())
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/_inductor/runtime/static_triton_launcher.py"),
            r#"
class StaticallyLaunchedCudaKernel:
    def __init__(self, kernel):
        self.ok = True
        self.asm = kernel.asm
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("triton/runtime/errors.py"),
            "class OutOfResources(Exception):\n    def __init__(self, required, limit, name):\n        super().__init__(f'out of resource: {name}, Required: {required}, Hardware limit: {limit}')\n",
        )
        .unwrap();
        fs::write(
            mock_root.join("triton/runtime/driver.py"),
            r#"
def _create_driver():
    from triton.backends.nvidia.driver import CudaDriver
    return CudaDriver()
class DriverConfig:
    def __init__(self):
        self._default = None
        self._active = None
    @property
    def default(self):
        if self._default is None:
            self._default = _create_driver()
        return self._default
    @property
    def active(self):
        if self._active is None:
            self._active = self.default
        return self._active
    def set_active(self, drv):
        self._active = drv
    def reset_active(self):
        self._active = self.default
driver = DriverConfig()
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("triton/runtime/autotuner.py"),
            r#"
from triton.runtime.errors import OutOfResources
class Autotuner:
    def __init__(self, fn):
        self.fn = fn
    def _bench(self, *args, config, **meta):
        try:
            return self.fn.run(*args, grid=(1,), warmup=False, **meta)
        except OutOfResources:
            return [float("inf"), float("inf"), float("inf")]
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("triton/runtime/jit.py"),
            r#"
from collections import defaultdict
from triton.compiler.compiler import max_shared_mem
from triton.runtime.driver import driver
from triton.runtime.errors import OutOfResources
class JITFunction:
    def __init__(self, arg_names, fail_lds=False):
        self.arg_names = list(arg_names)
        self.fail_lds = fail_lds
        self.calls = []
        self.device_caches = defaultdict(self.create_binder)
    def create_binder(self):
        return ("target", driver.active.get_current_target())
    def run(self, *args, grid, warmup, **kwargs):
        self.calls.append((type(driver.active).__name__, dict(kwargs), self.device_caches[0]))
        if self.fail_lds and max_shared_mem(0) < 98304:
            raise OutOfResources(98304, max_shared_mem(0), "shared memory")
        return ("ok", type(driver.active).__name__, dict(kwargs))
"#,
        )
        .unwrap();

        let py_path = format!("{}:{}", sp.display(), mock_root.display());
        let opt_out = Command::new("python3")
            .env("PYTHONPATH", &py_path)
            .env("AMDA_DISABLE_TRITON_BACKEND", "1")
            .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
            .env_remove("TRITON_DEFAULT_BACKEND")
            .args([
                "-c",
                r#"
import amda_wheel_shims as ws
reads = []
ws._AMDA_TRITON_TEST_UTILS_FACTORY = lambda: reads.append(True)
assert ws.install() is True
assert not ws._amda_native_triton_available()
import triton.runtime.driver as td
import triton.backends.amd.compiler as ac
import triton.runtime.jit as tj
import triton.runtime.autotuner as ta
assert not getattr(td, "__amda_triton_driver_shimmed__", False)
assert not getattr(ac, "__amda_triton_compiler_shimmed__", False)
assert not getattr(tj, "__amda_triton_jit_shimmed__", False)
assert not getattr(ta, "__amda_triton_autotuner_shimmed__", False)
import torch._inductor.runtime.triton_helpers as th
import torch._inductor.runtime.static_triton_launcher as stl
assert not getattr(th, "__amda_inductor_helpers_shimmed__", False)
assert not getattr(stl, "__amda_static_launcher_shimmed__", False)
assert type(td.driver.active).__name__ == "CudaDriver"
assert not reads
"#,
            ])
            .output()
            .expect("opt-out check");
        assert!(
            opt_out.status.success(),
            "AMDA_DISABLE_TRITON_BACKEND=1 failed:\n{}",
            String::from_utf8_lossy(&opt_out.stderr)
        );

        // 2. Verify native AMDA Triton driver, libdevice alias, kwarg stripping, autotuner guard, and LDS-spill fallback.
        let check = r#"
import os, sys, types, amda_wheel_shims as ws

arch = os.environ["AMDA_MOCK_ARCH"]
targets = [arch] + sys.argv[1:]
selected = os.environ.get("TRITON_DEFAULT_BACKEND")
reads, probes = [], []
def probe(target):
    probes.append(target)
    return target != "gfx1030"

def _fake_utils():
    reads.append(True)
    class FakeTDM: pass
    class FakeArg:
        def __init__(self, nested_tuple, type=0):
            self.nested_tuple = nested_tuple
            self.type = type
    return types.SimpleNamespace(
        load_binary=lambda *a: (1, 2, 32, 0, 1024),
        unload_module=lambda m: None,
        get_device_count=lambda: len(targets),
        get_device_properties=lambda d: {
            "max_shared_mem": 65536,
            "max_num_regs": 65536,
            "multiprocessor_count": 304,
            "sm_clock_rate": 2100000,
            "mem_clock_rate": 1300000,
            "mem_bus_width": 8192,
            "arch": targets[d] + ":xnack-",
            "warpSize": 64 if targets[d].startswith("gfx9") else 32,
            "max_threads_per_sm": 2048,
            "cooperativeLaunch": 1,
        },
        create_tdm_descriptor=lambda *a: None,
        launch=lambda *a: None,
        build_signature_metadata=lambda s: b"\x01" * len(s),
        PyTDMDescriptor=FakeTDM,
        PyKernelArg=FakeArg,
        ARG_CONSTEXPR=0,
        ARG_KERNEL=1,
        ARG_TUPLE=2,
    )

ws._AMDA_TRITON_TEST_UTILS_FACTORY = _fake_utils
ws._amda_probe_triton_target = probe
assert ws.install() is True

import triton.backends.amd.driver as amd_drv
import triton.backends.amd.compiler as amd_cmp
import triton.runtime.driver as rt_drv
import triton.runtime.jit as rt_jit
import triton.runtime.autotuner as rt_at
from triton.runtime.errors import OutOfResources
from triton.language.extra.hip import libdevice as hip_libdev

assert not reads and not probes
if len(targets) > 1:
    # Inductor may choose its heuristics before Triton creates a driver.
    assert ws._amda_inductor_amd_tuning_active() == ("gfx1030" not in targets)
act = rt_drv.driver.active
if selected == "nvidia" or (not selected and "gfx1030" in targets):
    import torch._inductor.runtime.triton_helpers as th
    import torch._inductor.runtime.static_triton_launcher as stl
    th.set_driver_to_gpu()
    assert type(act).__name__ == type(rt_drv.driver.active).__name__ == "CudaDriver"
    assert ws._AMDA_TRITON_DRIVER_INSTANCE is None
    assert not ws._amda_inductor_amd_tuning_active()
    flex = types.SimpleNamespace(is_rocm=lambda: False)
    ws._patch_inductor_flex_common(flex)
    assert not flex.is_rocm()
    assert stl.StaticallyLaunchedCudaKernel(types.SimpleNamespace(asm={"hsaco": b"elf"})).ok
    assert "triton.language.extra.cuda.libdevice" not in amd_cmp.HIPBackend().get_module_map()
    at = rt_at.Autotuner(rt_jit.JITFunction(["x"]))
    assert at._bench(1, config=None, maxnreg=64) == ("ok", "CudaDriver", {"maxnreg": 64})
    assert not hasattr(ws._AMDA_IN_AUTOTUNE, "depth")
    assert probes == ([] if selected else list(dict.fromkeys(targets))), probes
    sys.exit(0)

assert isinstance(act, amd_drv.HIPDriver), type(act)
assert getattr(act, "__amda_native_triton__", False) is True
assert getattr(act, "gpu_init_called", False) is True
assert amd_drv.ARG_CONSTEXPR == 0 and amd_drv.ARG_KERNEL == 1 and amd_drv.ARG_TUPLE == 2
assert amd_drv.PyKernelArg is not None and amd_drv.PyTDMDescriptor is not None
tgt = act.get_current_target()
assert (tgt.backend, tgt.arch, tgt.warp_size) == ("hip", arch, 64 if arch == "gfx942" else 32)

mm = amd_cmp.HIPBackend().get_module_map()
assert mm["triton.language.extra.libdevice"] is hip_libdev
assert mm["triton.language.extra.cuda.libdevice"] is hip_libdev

# NVIDIA-only kwarg stripped on native path
fn_ok = rt_jit.JITFunction(["x"], fail_lds=False)
res = fn_ok.run(1, grid=(1,), warmup=False, maxnreg=64, warp_specialize=True, num_warps=4)
assert res == ("ok", "AmdaTritonDriver", {"num_warps": 4}), res

# Direct OutOfResources ("shared memory") falls back to CudaDriver, keeps orig_kwargs, and restores driver + caches
fn_spill = rt_jit.JITFunction(["x"], fail_lds=True)
orig_caches = fn_spill.device_caches
res_fb = fn_spill.run(1, grid=(1,), warmup=False, maxnreg=64, num_warps=8)
assert res_fb == ("ok", "CudaDriver", {"maxnreg": 64, "num_warps": 8}), res_fb
assert rt_drv.driver.active is act
assert fn_spill.device_caches is orig_caches
assert orig_caches[0][1].backend == "hip"
assert fn_spill._amda_ptx_device_caches[0][1] == ("cuda", 89, 32)
assert fn_spill.calls[0][1] == {"num_warps": 8}
import triton.compiler.compiler as rt_comp
assert rt_comp.max_shared_mem(0) == 65536

# Autotuner._bench suppresses PTX fallback and restores depth counter
at = rt_at.Autotuner(fn_spill)
assert at._bench(1, config=None, num_warps=8) == [float("inf"), float("inf"), float("inf")]
assert getattr(ws._AMDA_IN_AUTOTUNE, "depth", 0) == 0

# AMDA_TRITON_LDS_SPILL_FALLBACK=0 re-raises OutOfResources
os.environ["AMDA_TRITON_LDS_SPILL_FALLBACK"] = "0"
try:
    fn_spill.run(1, grid=(1,), warmup=False, num_warps=8)
    raise AssertionError("expected OutOfResources")
except OutOfResources:
    pass

# Inductor set_driver_to_gpu preserves AmdaTritonDriver; static launcher skips hsaco and keeps cubin
import torch._inductor.runtime.triton_helpers as ind_th
import torch._inductor.runtime.static_triton_launcher as ind_stl
ind_th.set_driver_to_gpu()
assert rt_drv.driver.active is act
assert rt_drv.driver._default is act
try:
    ind_stl.StaticallyLaunchedCudaKernel(types.SimpleNamespace(asm={"hsaco": b"elf"}))
    raise AssertionError("expected NotImplementedError for hsaco")
except NotImplementedError:
    pass
cubin_k = ind_stl.StaticallyLaunchedCudaKernel(types.SimpleNamespace(asm={"cubin": b"cubin"}))
assert cubin_k.ok is True
assert probes == ([] if selected else list(dict.fromkeys(targets))), probes
"#;
        for (arch, extra, selected) in [
            ("gfx942", vec!["gfx942", "gfx1201"], ""),
            ("gfx1030", vec![], ""),
            ("gfx942", vec!["gfx1030"], ""),
            ("gfx942", vec![], "nvidia"),
            ("gfx1030", vec![], "amd"),
        ] {
            let main_chk = Command::new("python3")
                .env("PYTHONPATH", &py_path)
                .env("AMDA_BACKEND", "mock")
                .env("AMDA_MOCK_ARCH", arch)
                .env("TRITON_DEFAULT_BACKEND", selected)
                .env("AMDA_TRACE_TRITON_BACKEND", "1")
                .env_remove("AMDA_DISABLE_TRITON_BACKEND")
                .env_remove("AMDA_DISABLE_INDUCTOR_AMD_TUNING")
                .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
                .env_remove("AMDA_TRITON_LDS_SPILL_FALLBACK")
                .args(["-c", check])
                .args(&extra)
                .output()
                .expect("native triton hook check");
            let stderr = String::from_utf8_lossy(&main_chk.stderr);
            assert!(
                main_chk.status.success(),
                "triton hook check failed for {arch} {extra:?} {selected}:\n{stderr}"
            );
            if selected.is_empty() && (arch == "gfx1030" || extra.contains(&"gfx1030")) {
                assert_eq!(stderr.matches("target probe failed for gfx1030").count(), 1);
            }
        }

        // 3. Extract _AMDA_TRITON_UTILS_C_SRC and run `cc -fsyntax-only -Wall -Wextra -Werror` when Python.h is present.
        let c_info = Command::new("python3")
            .env("PYTHONPATH", &sp)
            .args([
                "-c",
                r#"
import os, sysconfig, amda_wheel_shims as ws
c_path = os.path.join(os.path.dirname(ws.__file__), "amda_triton_utils.c")
with open(c_path, "w", encoding="utf-8") as f:
    f.write(ws._AMDA_TRITON_UTILS_C_SRC)
scheme = sysconfig.get_default_scheme()
if scheme == "posix_local":
    scheme = "posix_prefix"
inc = sysconfig.get_paths(scheme=scheme)["include"]
print(c_path)
print(inc)
"#,
            ])
            .output()
            .expect("extract C extension source");
        assert!(
            c_info.status.success(),
            "extract C source failed:\n{}",
            String::from_utf8_lossy(&c_info.stderr)
        );
        let c_stdout = String::from_utf8_lossy(&c_info.stdout);
        let mut lines = c_stdout.lines();
        let c_path = lines.next().unwrap();
        let py_inc = lines.next().unwrap();
        let has_py_h = Path::new(py_inc).join("Python.h").is_file();
        let has_cc = Command::new("cc")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        if has_py_h && has_cc {
            let cc_out = Command::new("cc")
                .args([
                    "-x",
                    "c",
                    "-fsyntax-only",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    &format!("-I{py_inc}"),
                    c_path,
                ])
                .output()
                .expect("cc -fsyntax-only");
            assert!(
                cc_out.status.success(),
                "amda_triton_utils.c failed -Wall -Wextra -Werror:\n{}",
                String::from_utf8_lossy(&cc_out.stderr)
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn m15_inductor_amd_heuristics_hooks_validate_offline() {
        let tmp = std::env::temp_dir().join(format!("amda_m15_ind_heur_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let sp = tmp.join("site-packages");
        let amda_lib = tmp.join("amda/lib");
        let mock_root = tmp.join("mock_ind_sp");
        fs::create_dir_all(&sp).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();

        let py_file = sp.join(WHEEL_SHIM_MODULE_FILENAME);
        fs::write(&py_file, render_wheel_shims_py_with_cuda_home(&amda_lib, None)).unwrap();

        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            let _ = fs::remove_dir_all(&tmp);
            return;
        }

        for rel in [
            "torch/_inductor/runtime",
            "torch/_inductor/heuristics/template",
            "torch/_inductor/heuristics/triton_codegen",
            "torch/_inductor/codegen",
            "torch/_inductor/kernel/flex",
        ] {
            fs::create_dir_all(mock_root.join(rel)).unwrap();
        }
        fs::write(mock_root.join("torch/_inductor/kernel/__init__.py"), "").unwrap();
        fs::write(mock_root.join("torch/_inductor/kernel/flex/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("torch/_inductor/kernel/flex/common.py"),
            r#"
import torch
def is_rocm():
    return torch.version.hip is not None
def _get_default_config_fwd(head_dim=128):
    return {"BLOCK_M": 128, "BLOCK_N": 64, "num_stages": 3, "num_warps": 8}
def _get_default_config_bwd(head_dim=128):
    return {"BLOCK_M1": 32, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 32, "num_stages": 2, "num_warps": 8}
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/_inductor/kernel/flex/flex_attention.py"),
            r#"
import torch
def is_rocm():
    return torch.version.hip is not None
def _get_default_config_fwd(head_dim=128):
    return {"BLOCK_M": 128, "BLOCK_N": 64, "num_stages": 3, "num_warps": 8}
def _get_default_config_bwd(head_dim=128):
    return {"BLOCK_M1": 32, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 32, "num_stages": 2, "num_warps": 8}
def get_flex_attention_fwd_configs(head_dim=128):
    return [{"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 2, "num_warps": 4}]
def get_flex_attention_bwd_configs(head_dim=128):
    return [{"BLOCK_M1": 32, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 32, "num_stages": 2, "num_warps": 8}]
def flex_attention(q, k, v, kernel_options=None):
    return dict(kernel_options or {})
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/_inductor/kernel/flex/flex_decoding.py"),
            r#"
import torch
def is_rocm():
    return torch.version.hip is not None
def get_flex_decode_configs(head_dim=128):
    return [{"BLOCK_M": 64, "BLOCK_N": 32, "num_stages": 2, "num_warps": 4}]
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/_inductor/kernel/mm_common.py"),
            r#"
import torch
NUM_XCDS = 1
def use_rocm():
    return torch.version.hip is not None
def should_use_xcd_swizzle():
    return False
def _get_num_xcds():
    return 1
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/__init__.py"),
            "import types\nversion = types.SimpleNamespace(hip=None)\n",
        )
        .unwrap();
        fs::write(mock_root.join("torch/_inductor/__init__.py"), "").unwrap();
        fs::write(mock_root.join("torch/_inductor/runtime/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("torch/_inductor/runtime/triton_helpers.py"),
            "def get_backend_options():\n    return {}\n",
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/_inductor/runtime/hints.py"),
            r#"
import functools, typing
class DeviceProperties(typing.NamedTuple):
    type: str
    index: int | None
    multi_processor_count: int
    cc: int
    warp_size: int | None = None
    @classmethod
    @functools.cache
    def create(cls, device):
        return cls(type=device.type, index=device.index, multi_processor_count=304, cc=90, warp_size=32)
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/_inductor/utils.py"),
            r#"
import functools, torch
def is_rocm():
    return torch.version.hip is not None
def rocm_gfx_arch():
    return ""
def kpack_supported():
    return rocm_gfx_arch() in ("gfx908", "gfx90a", "gfx942")
def mfma_supported():
    return rocm_gfx_arch() in ("gfx908", "gfx90a", "gfx942", "gfx950")
def get_default_kpack(block_k=16):
    if not torch.version.hip:
        return 0
    return 2 if kpack_supported() and block_k >= 16 else 1
@functools.cache
def get_backend_num_stages():
    return 2 if torch.version.hip else 3
def _rocm_version_tuple():
    return tuple(int(x) for x in torch.version.hip.split("."))
"#,
        )
        .unwrap();
        fs::write(mock_root.join("torch/_inductor/heuristics/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("torch/_inductor/heuristics/registry.py"),
            "_HEURISTIC_REGISTRY = {}\n_HEURISTIC_CACHE = {'stale': object()}\n",
        )
        .unwrap();
        fs::write(mock_root.join("torch/_inductor/heuristics/template/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("torch/_inductor/heuristics/template/triton.py"),
            r#"
import types, torch
from torch._inductor.utils import (
    rocm_gfx_arch, get_default_kpack, get_backend_num_stages, _rocm_version_tuple
)
IS_ROCM = torch.version.hip is not None
def _origami_enabled():
    return True
class ROCmConfigHeuristic: pass
class CUDAConfigHeuristic: pass
mm_template = types.SimpleNamespace(uid="mm")
bmm_template = types.SimpleNamespace(uid="bmm")
persistent_mm_template = types.SimpleNamespace(uid="persistent_mm")
mm_plus_mm_template = types.SimpleNamespace(uid="mm_plus_mm")
triton_grouped_mm_template = types.SimpleNamespace(uid="triton_grouped_mm")
triton_scaled_grouped_mm_template = types.SimpleNamespace(uid="triton_scaled_grouped_mm")
class ROCmMMTemplateConfigHeuristic(ROCmConfigHeuristic):
    def get_mm_configs(self, m=4096, n=4096, k=4096):
        return [{"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 16, "num_stages": 2, "num_warps": 4, "kpack": 1, "waves_per_eu": 2, "matrix_instr_nonkdim": 16}]
class ROCmAddMMTemplateConfigHeuristic(ROCmConfigHeuristic): pass
class PersistentMMTemplateConfigHeuristic(ROCmConfigHeuristic): pass
class ROCmAddMMPersistentTemplateConfigHeuristic(ROCmConfigHeuristic): pass
class ROCmMMAHTemplateConfigHeuristic(ROCmConfigHeuristic): pass
class ROCmScaledMMTemplateConfigHeuristic(ROCmConfigHeuristic): pass
class ROCmInt8MMTemplateConfigHeuristic(ROCmConfigHeuristic): pass
class ROCmMMPlusMMTemplateConfigHeuristic(ROCmConfigHeuristic): pass
class ROCmGroupedMMTemplateConfigHeuristic(ROCmConfigHeuristic): pass
class ROCmPersistentTDMTemplateConfigHeuristic(ROCmConfigHeuristic): pass
class ROCmAddMMPersistentTDMTemplateConfigHeuristic(ROCmConfigHeuristic): pass
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/_inductor/choices.py"),
            r#"
import torch
from torch._inductor.heuristics.template.triton import CUDAConfigHeuristic, ROCmConfigHeuristic
class InductorChoices:
    def get_config_heuristics(self, device_type="cuda"):
        if device_type == "cuda":
            return CUDAConfigHeuristic() if torch.version.hip is None else ROCmConfigHeuristic()
        return object()
    @staticmethod
    def should_use_persistent_reduction(features, cooperative_reduction):
        return False
"#,
        )
        .unwrap();
        fs::write(mock_root.join("torch/_inductor/heuristics/triton_codegen/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("torch/_inductor/heuristics/triton_codegen/pointwise.py"),
            "class ROCmPointwiseHeuristic: pass\n",
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/_inductor/heuristics/triton_codegen/reduction.py"),
            "class ROCmReductionHeuristic: pass\n",
        )
        .unwrap();
        fs::write(mock_root.join("torch/_inductor/codegen/__init__.py"), "").unwrap();
        fs::write(
            mock_root.join("torch/_inductor/codegen/triton_utils.py"),
            r#"
from torch._inductor.runtime.hints import DeviceProperties
def use_uint8_triton_storage_for_cuda_float8_e4m3fn(dtype, arg_name=None, *, device=None):
    return DeviceProperties.create(device).cc < 89
"#,
        )
        .unwrap();
        fs::write(
            mock_root.join("torch/_inductor/codegen/triton.py"),
            r#"
from collections import namedtuple
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.codegen.triton_utils import use_uint8_triton_storage_for_cuda_float8_e4m3fn
_Dev = namedtuple("_Dev", ["type", "index"])
class TritonKernel:
    def inductor_meta_common(self):
        return {"device_type": "cuda"}
    def _run_loads_enabled(self):
        return DeviceProperties.create(_Dev("cuda", 0)).cc >= 80
class CPUKernel:
    def inductor_meta_common(self):
        return {"device_type": "cpu"}
"#,
        )
        .unwrap();

        let py_path = format!("{}:{}", sp.display(), mock_root.display());

        // 1. Verify both opt-out env vars leave all Inductor modules untouched.
        for env_key in ["AMDA_DISABLE_INDUCTOR_AMD_TUNING", "AMDA_DISABLE_TRITON_BACKEND"] {
            let opt_out = Command::new("python3")
                .env("PYTHONPATH", &py_path)
                .env(env_key, "1")
                .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
                .env_remove("TRITON_DEFAULT_BACKEND")
                .args([
                    "-c",
                    r#"
import types, amda_wheel_shims as ws
ws._AMDA_TRITON_TEST_UTILS_FACTORY = lambda: types.SimpleNamespace(
    get_device_properties=lambda d: {"arch": "gfx942:sramecc+", "warpSize": 64}
)
assert ws.install() is True
import torch
import torch._inductor.utils as u
import torch._inductor.runtime.hints as h
import torch._inductor.choices as c
import torch._inductor.heuristics.template.triton as tt
import torch._inductor.heuristics.registry as reg
import torch._inductor.heuristics.triton_codegen.pointwise as pw
import torch._inductor.heuristics.triton_codegen.reduction as rd
import torch._inductor.codegen.triton_utils as tu
import torch._inductor.codegen.triton as ct
assert torch.version.hip is None
assert u.is_rocm() is False
assert not getattr(u, "__amda_inductor_utils_shimmed__", False)
assert not getattr(h, "__amda_inductor_hints_shimmed__", False)
assert not getattr(c, "__amda_inductor_choices_shimmed__", False)
assert not getattr(tt, "__amda_inductor_template_triton_shimmed__", False)
assert not getattr(pw, "__amda_inductor_pointwise_shimmed__", False)
assert not getattr(rd, "__amda_inductor_reduction_shimmed__", False)
assert not getattr(tu, "__amda_inductor_triton_utils_shimmed__", False)
assert not getattr(ct, "__amda_inductor_codegen_triton_shimmed__", False)
assert tt.IS_ROCM is False
assert tt._origami_enabled() is True
assert u.rocm_gfx_arch() == ""
assert u.get_backend_num_stages() == 3
assert type(c.InductorChoices().get_config_heuristics("cuda")).__name__ == "CUDAConfigHeuristic"
assert ("pointwise", "hip", None) not in reg._HEURISTIC_REGISTRY
assert "is_hip" not in ct.TritonKernel().inductor_meta_common()
from collections import namedtuple
_Dev = namedtuple("_Dev", ["type", "index"])
assert ct.TritonKernel()._run_loads_enabled() is True
assert tu.use_uint8_triton_storage_for_cuda_float8_e4m3fn("fp8", device=_Dev("cuda", 0)) is False
"#,
                ])
                .output()
                .expect("opt-out check");
            assert!(
                opt_out.status.success(),
                "{env_key}=1 failed:\n{}",
                String::from_utf8_lossy(&opt_out.stderr)
            );
        }

        // 2. Verify all 6 hook groups on CDNA (gfx942, warpSize=64) and RDNA (gfx1201, warpSize=32).
        let active_chk = Command::new("python3")
            .env("PYTHONPATH", &py_path)
            .env_remove("AMDA_DISABLE_INDUCTOR_AMD_TUNING")
            .env_remove("AMDA_DISABLE_TRITON_BACKEND")
            .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
            .env_remove("TRITON_DEFAULT_BACKEND")
            .args([
                "-c",
                r#"
import types, amda_wheel_shims as ws
state = {"arch": "gfx942:sramecc+:xnack-", "warpSize": 64}
ws._amda_probe_triton_target = lambda arch: arch in ("gfx942", "gfx1201")
ws._AMDA_TRITON_TEST_UTILS_FACTORY = lambda: types.SimpleNamespace(
    get_device_properties=lambda d: dict(state)
)
assert ws.install() is True
import torch
import torch._inductor.utils as u
import torch._inductor.runtime.hints as h
import torch._inductor.choices as c
import torch._inductor.heuristics.template.triton as tt
import torch._inductor.heuristics.registry as reg
import torch._inductor.heuristics.triton_codegen.pointwise as pw
import torch._inductor.heuristics.triton_codegen.reduction as rd
import torch._inductor.codegen.triton_utils as tu
import torch._inductor.codegen.triton as ct

# Never spoof torch.version.hip or is_rocm()
assert torch.version.hip is None
assert u.is_rocm() is False

# 1. hints.DeviceProperties.create (CDNA)
from collections import namedtuple
_Dev = namedtuple("_Dev", ["type", "index"])
dp_cuda = h.DeviceProperties.create(_Dev("cuda", 0))
assert (dp_cuda.type, dp_cuda.cc, dp_cuda.warp_size) == ("hip", "gfx942", 64), dp_cuda
dp_cpu = h.DeviceProperties.create(_Dev("cpu", None))
assert (dp_cpu.type, dp_cpu.cc, dp_cpu.warp_size) == ("cpu", 90, 32), dp_cpu
assert callable(h.DeviceProperties.create.cache_clear)
assert callable(h.DeviceProperties.create.cache_info)

# 2. utils
assert u.rocm_gfx_arch() == "gfx942"
assert u.mfma_supported() is True
assert u.kpack_supported() is True
assert u.get_default_kpack(16) == 1
assert u.get_default_kpack(32) == 2
assert u.get_backend_num_stages() == 2
assert u._rocm_version_tuple() is None
assert callable(u.get_backend_num_stages.cache_clear)

# 3. choices
assert isinstance(c.InductorChoices().get_config_heuristics("cuda"), tt.ROCmConfigHeuristic)
assert type(c.InductorChoices().get_config_heuristics("cpu")) is object

# 4. heuristics.template.triton + registry (no TDM classes!)
assert tt.IS_ROCM is True
assert tt._origami_enabled() is False
assert tt.rocm_gfx_arch() == "gfx942"
assert tt.get_default_kpack(32) == 2
assert tt.get_backend_num_stages() == 2
assert tt._rocm_version_tuple() is None
assert reg._HEURISTIC_CACHE == {}
expected = {
    ("mm", "cuda", None): tt.ROCmMMTemplateConfigHeuristic,
    ("bmm", "cuda", None): tt.ROCmMMTemplateConfigHeuristic,
    ("mm", "cuda", "addmm"): tt.ROCmAddMMTemplateConfigHeuristic,
    ("bmm", "cuda", "baddbmm"): tt.ROCmAddMMTemplateConfigHeuristic,
    ("persistent_mm", "cuda", None): tt.PersistentMMTemplateConfigHeuristic,
    ("persistent_mm", "cuda", "addmm"): tt.ROCmAddMMPersistentTemplateConfigHeuristic,
    ("mm-ah", "cuda", None): tt.ROCmMMAHTemplateConfigHeuristic,
    ("mm", "cuda", "scaled_mm"): tt.ROCmScaledMMTemplateConfigHeuristic,
    ("mm", "cuda", "int_mm"): tt.ROCmInt8MMTemplateConfigHeuristic,
    ("mm_plus_mm", "cuda", None): tt.ROCmMMPlusMMTemplateConfigHeuristic,
    ("triton_grouped_mm", "cuda", None): tt.ROCmGroupedMMTemplateConfigHeuristic,
    ("triton_scaled_grouped_mm", "cuda", None): tt.ROCmGroupedMMTemplateConfigHeuristic,
    ("pointwise", "hip", None): pw.ROCmPointwiseHeuristic,
    ("reduction", "hip", None): rd.ROCmReductionHeuristic,
}
for k, cls in expected.items():
    assert reg._HEURISTIC_REGISTRY.get(k) is cls, (k, reg._HEURISTIC_REGISTRY.get(k))
assert all("TDM" not in getattr(v, "__name__", "") for v in reg._HEURISTIC_REGISTRY.values())

# 6. codegen.triton inductor_meta_common, _run_loads_enabled & triton_utils fp8 cc<89 guard
assert ct.TritonKernel().inductor_meta_common()["is_hip"] is True
assert ct.TritonKernel()._run_loads_enabled() is False
assert tu.use_uint8_triton_storage_for_cuda_float8_e4m3fn("fp8", device=_Dev("cuda", 0)) is False
assert ct.use_uint8_triton_storage_for_cuda_float8_e4m3fn("fp8", device=_Dev("cuda", 0)) is False
assert "is_hip" not in ct.CPUKernel().inductor_meta_common()

# Switch to RDNA (gfx1201, warpSize=32)
state["arch"] = "gfx1201"
state["warpSize"] = 32
ws._AMDA_INDUCTOR_AMD_PROPS_CACHE.clear()
h.DeviceProperties.create.cache_clear()
dp_rdna = h.DeviceProperties.create(_Dev("cuda", 0))
assert (dp_rdna.type, dp_rdna.cc, dp_rdna.warp_size) == ("hip", "gfx1201", 32), dp_rdna
assert u.rocm_gfx_arch() == "gfx1201"
assert u.mfma_supported() is False
assert u.kpack_supported() is False
assert u.get_default_kpack(32) == 1
assert torch.version.hip is None
assert u.is_rocm() is False

# 7. M17 flex_attention, flex_decoding, mm_common XCD swizzle & analytical MM selector
ws._AMDA_INDUCTOR_AMD_PROPS_CACHE.clear()
state["arch"] = "gfx942:sramecc+:xnack-"
state["warpSize"] = 64
state["multiprocessor_count"] = 304
import torch._inductor.kernel.flex.common as fc
import torch._inductor.kernel.flex.flex_attention as fa
import torch._inductor.kernel.flex.flex_decoding as fd
import torch._inductor.kernel.mm_common as mmc
assert fc.is_rocm() is True and fa.is_rocm() is True and fd.is_rocm() is True
bwd_cdna = fa._get_default_config_bwd(128)
assert bwd_cdna["BLOCK_M1"] == 64 and bwd_cdna["BLOCK_N1"] == 64 and bwd_cdna["kpack"] == 2 and bwd_cdna["matrix_instr_nonkdim"] == 16 and bwd_cdna["waves_per_eu"] == 2, bwd_cdna
fwd_cdna = fa._get_default_config_fwd(128)
assert fwd_cdna["BLOCK_M"] == 128 and fwd_cdna["BLOCK_N"] == 64 and fwd_cdna["kpack"] == 2, fwd_cdna
kopts_cdna = fa.flex_attention(None, None, None)
assert kopts_cdna["matrix_instr_nonkdim"] == 16 and kopts_cdna["kpack"] == 2, kopts_cdna
kopts_user = fa.flex_attention(None, None, None, kernel_options={"BLOCK_M": 64, "kpack": 1})
assert kopts_user["BLOCK_M"] == 64 and kopts_user["kpack"] == 1 and kopts_user["matrix_instr_nonkdim"] == 16, kopts_user
assert fd.get_flex_decode_configs(128)[0]["matrix_instr_nonkdim"] == 16
assert mmc.NUM_XCDS == 8 and mmc._get_num_xcds() == 8 and mmc.should_use_xcd_swizzle() is True and mmc.use_rocm() is True
mm_cfgs = tt.ROCmMMTemplateConfigHeuristic().get_mm_configs(4096, 4096, 4096)
assert any(
    c.get("BLOCK_M") == 128
    and c.get("BLOCK_N") == 256
    and c.get("BLOCK_K") == 32
    and c.get("GROUP_M") == 16
    and c.get("kpack") == 1
    and c.get("waves_per_eu") == 2
    for c in mm_cfgs[:10]
), mm_cfgs[:10]
assert any(c.get("kpack") == 2 and c.get("BLOCK_M") == 128 and c.get("BLOCK_N") == 256 for c in mm_cfgs), mm_cfgs[:5]
assert any(c.get("BLOCK_M") == 32 and c.get("BLOCK_N") == 128 for c in mm_cfgs), "missing skinny-M tile"
# Verify xcc_count propagation (CDNA 304 CUs -> 8, RDNA 64 CUs -> 1) and default sched unset
assert ws._amda_xcc_count({"arch": "gfx942", "multiprocessor_count": 304}) == 8
assert ws._amda_xcc_count({"arch": "gfx942", "multiprocessor_count": 128}) == 4
assert ws._amda_xcc_count({"arch": "gfx1201", "multiprocessor_count": 64}) == 1
_DpXcc = namedtuple("_DpXcc", ["type", "cc", "warp_size", "xcc_count"])
_FakeH = types.SimpleNamespace(DeviceProperties=type("DP", (), {"create": classmethod(lambda cls, d: _DpXcc("cuda", 90, 32, None))}))
ws._AMDA_INDUCTOR_AMD_PROPS_CACHE.clear()
state["arch"] = "gfx942"
state["warpSize"] = 64
state["multiprocessor_count"] = 304
ws._patch_inductor_runtime_hints(_FakeH)
_dp_xcc = _FakeH.DeviceProperties.create(_Dev("cuda", 0))
assert (_dp_xcc.type, _dp_xcc.cc, _dp_xcc.warp_size, _dp_xcc.xcc_count) == ("hip", "gfx942", 64, 8), _dp_xcc
import dataclasses, os
os.environ.pop("AMDA_TRITON_SCHED_VARIANT", None)
_seen_opts = []
class _FakeHipBackend:
    def get_module_map(self):
        return {"triton.language.extra.libdevice": "libdev"}
    def parse_options(self, options):
        _seen_opts.append(dict(options))
        return options
_fake_hip_mod = types.SimpleNamespace(HIPBackend=_FakeHipBackend, HIPOptions=dataclasses.make_dataclass("HIPOptions", [("instruction_sched_variant", str, "")]))
ws._patch_triton_amd_compiler(_fake_hip_mod)
_FakeHipBackend().parse_options({"num_warps": 4, "num_stages": 2})
assert "instruction_sched_variant" not in _seen_opts[-1], _seen_opts[-1]
_FakeHipBackend().parse_options({"num_warps": 4, "num_stages": 1})
assert _seen_opts[-1].get("instruction_sched_variant") == "local", _seen_opts[-1]
os.environ["AMDA_TRITON_SCHED_VARIANT"] = "local"
_FakeHipBackend().parse_options({"num_warps": 4, "num_stages": 2})
assert _seen_opts[-1].get("instruction_sched_variant") == "local", _seen_opts[-1]
os.environ.pop("AMDA_TRITON_SCHED_VARIANT", None)
# Verify RDNA flex drops MFMA kwargs
ws._AMDA_INDUCTOR_AMD_PROPS_CACHE.clear()
state["arch"] = "gfx1201"
state["warpSize"] = 32
state["multiprocessor_count"] = 64
bwd_rdna = fa._get_default_config_bwd(128)
assert "matrix_instr_nonkdim" not in bwd_rdna and "kpack" not in bwd_rdna and bwd_rdna["BLOCK_M1"] == 32, bwd_rdna
assert mmc._get_num_xcds() == 1 and mmc.should_use_xcd_swizzle() is False
assert torch.version.hip is None and u.is_rocm() is False

# 8. v29: Inductor Wave64 persistent reduction <= 8192, CDNA3 fp8_fnuz, fused_moe num_stages cap
import sys
class _FakeCudaPlat:
    @classmethod
    def is_fp8_fnuz(cls):
        return False
    @classmethod
    def fp8_dtype(cls):
        return "fp8e4m3fn"
torch.float8_e4m3fnuz = "fp8e4m3fnuz"
_fake_plat_mod = types.SimpleNamespace(CudaPlatformBase=_FakeCudaPlat, CudaPlatform=_FakeCudaPlat, _get_backend_priorities=lambda *a, **k: [])
ws._AMDA_INDUCTOR_AMD_PROPS_CACHE.clear()
state["arch"] = "gfx942"
state["warpSize"] = 64
state["multiprocessor_count"] = 304
ws._patch_vllm_cuda_platform(_fake_plat_mod)
assert _FakeCudaPlat.is_fp8_fnuz() is True
assert _FakeCudaPlat.fp8_dtype() == "fp8e4m3fnuz"
assert ws._fp8_e4m3_torch_dtype(torch) == "fp8e4m3fnuz"
assert ws._fp8_quant_dtype_flags(torch, types.SimpleNamespace(dtype="fp8e4m3fnuz")) == 0x100
assert ws._fp8_quant_dtype_flags(torch, types.SimpleNamespace(dtype="fp8e4m3fnuz"), fp8_max=224.0) == 0x300
assert ws._fp8_quant_dtype_flags(torch, types.SimpleNamespace(dtype="fp8e4m3fn")) == 0
_fake_moe_mod = types.SimpleNamespace(get_default_config=lambda *a, **k: {"BLOCK_SIZE_N": 64, "num_stages": 4})
ws._patch_vllm_fused_moe(_fake_moe_mod)
_mcfg = _fake_moe_mod.get_default_config()
assert _mcfg["BLOCK_SIZE_N"] == 64 and _mcfg["num_stages"] == 2, _mcfg
# Persistent reduction hook on Wave64 CDNA3 (<= 8192) vs RDNA4 (warpSize=32)
import torch._inductor.choices as _ch
_fake_rh = types.SimpleNamespace(INNER="INNER", OUTER="OUTER")
_fake_hints = types.SimpleNamespace(ReductionHint=_fake_rh)
_fake_cfg = types.SimpleNamespace(triton=types.SimpleNamespace(persistent_reductions=True))
_fake_virt = types.SimpleNamespace(V=types.SimpleNamespace(graph=types.SimpleNamespace(sizevars=types.SimpleNamespace(statically_known_leq=lambda a, b: a <= b))))
sys.modules["torch._inductor.config"] = _fake_cfg
sys.modules["torch._inductor.virtualized"] = _fake_virt
_orig_rh = getattr(sys.modules["torch._inductor.runtime.hints"], "ReductionHint", None)
sys.modules["torch._inductor.runtime.hints"].ReductionHint = _fake_rh
try:
    _feat_ok = types.SimpleNamespace(reduction_numel=6656, node_schedule=(), get_reduction_hint=lambda: "INNER", strict_reduction_rblock=lambda: None)
    _feat_big = types.SimpleNamespace(reduction_numel=16384, node_schedule=(), get_reduction_hint=lambda: "INNER", strict_reduction_rblock=lambda: None)
    assert _ch.InductorChoices.should_use_persistent_reduction(_feat_ok, False) is True
    assert _ch.InductorChoices().should_use_persistent_reduction(_feat_ok, False) is True
    assert _ch.InductorChoices.should_use_persistent_reduction(_feat_big, False) is False
    # v32: vllm_moe_sum CPU fallback and AMDA_DISABLE_TRITON_MOE_SUM=1 bypass
    class _FakeTensor:
        def __init__(self, data, is_cuda=False):
            self.data = data
            self.is_cuda = is_cuda
            self.ndim = 3 if isinstance(data[0][0], list) else 2
            self.shape = (len(data), len(data[0]), len(data[0][0])) if self.ndim == 3 else (len(data), len(data[0]))
            self.dtype = "bf16"
        def stride(self, dim):
            if self.ndim == 3:
                return (self.shape[1] * self.shape[2], self.shape[2], 1)[dim]
            return (self.shape[1], 1)[dim]
    _sum_calls = []
    _fake_torch = types.SimpleNamespace(
        bfloat16="bf16", float16="f16", float32="f32",
        sum=lambda inp, dim=1, out=None: (
            _sum_calls.append(dim) or [
                out.data[m].__setitem__(h, sum(inp.data[m][k][h] for k in range(inp.shape[1])))
                for m in range(inp.shape[0]) for h in range(inp.shape[2])
            ]
        ),
    )
    _orig_torch = sys.modules.get("torch")
    sys.modules["torch"] = _fake_torch
    try:
        _inp = _FakeTensor([[[1, 2], [3, 4], [5, 6]]], is_cuda=False)
        _out = _FakeTensor([[0, 0]], is_cuda=False)
        ws.vllm_moe_sum(_inp, _out)
        assert _out.data == [[9, 12]] and _sum_calls == [1], (_out.data, _sum_calls)
        _triton_calls = []
        _orig_get_ms = ws._get_amda_moe_sum_kernel
        ws._get_amda_moe_sum_kernel = lambda: (lambda grid: (lambda *a, **k: _triton_calls.append((grid, k))))
        _inp_c = _FakeTensor([[[1, 2], [3, 4]]], is_cuda=True)
        _out_c = _FakeTensor([[0, 0]], is_cuda=True)
        _orig_triton_ms = sys.modules.get("triton")
        sys.modules["triton"] = types.SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)
        os.environ["AMDA_DISABLE_TRITON_MOE_SUM"] = "1"
        try:
            ws.vllm_moe_sum(_inp_c, _out_c)
            assert _out_c.data == [[4, 6]] and not _triton_calls and len(_sum_calls) == 2
        finally:
            os.environ.pop("AMDA_DISABLE_TRITON_MOE_SUM", None)
            ws._get_amda_moe_sum_kernel = _orig_get_ms
            if _orig_triton_ms is None: sys.modules.pop("triton", None)
            else: sys.modules["triton"] = _orig_triton_ms
    finally:
        if _orig_torch is None: sys.modules.pop("torch", None)
        else: sys.modules["torch"] = _orig_torch
    _fake_tl = types.SimpleNamespace(constexpr=lambda x: x)
    _orig_triton = sys.modules.get("triton")
    _orig_tl = sys.modules.get("triton.language")
    sys.modules["triton"] = types.SimpleNamespace(language=_fake_tl)
    sys.modules["triton.language"] = _fake_tl
    try:
        _fake_tt_mod = types.SimpleNamespace(BINS=8192, ROUNDS=4, WARPS=16, BIN_SCALE=512.0, TAIL_RANGE=256.0, GATHER_SCAN=False, RELAXED_POLL=False)
        ws._patch_vllm_topk_topp_triton(_fake_tt_mod)
        assert _fake_tt_mod.BINS == 128 and _fake_tt_mod.ROUNDS == 5 and _fake_tt_mod.WARPS == 8 and _fake_tt_mod.GATHER_SCAN is True and _fake_tt_mod.RELAXED_POLL is True
    finally:
        if _orig_triton is None: sys.modules.pop("triton", None)
        else: sys.modules["triton"] = _orig_triton
        if _orig_tl is None: sys.modules.pop("triton.language", None)
        else: sys.modules["triton.language"] = _orig_tl
    ws._AMDA_INDUCTOR_AMD_PROPS_CACHE.clear()
    state["arch"] = "gfx1201"
    state["warpSize"] = 32
    assert _ch.InductorChoices.should_use_persistent_reduction(_feat_ok, False) is False
    assert ws._amda_is_cdna3_fnuz() is False
finally:
    if _orig_rh is None:
        delattr(sys.modules["torch._inductor.runtime.hints"], "ReductionHint")
    else:
        sys.modules["torch._inductor.runtime.hints"].ReductionHint = _orig_rh
"#,
            ])
            .output()
            .expect("inductor amd heuristics hook check");
        assert!(
            active_chk.status.success(),
            "inductor amd heuristics check failed:\n{}",
            String::from_utf8_lossy(&active_chk.stderr)
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn m16_tilelang_backend_hook_redirects_bridges_and_caches_end_to_end() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("amda_m16_tl_hook_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let venv = tmp.join("venv");
        let sp = venv.join("lib/python3.12/site-packages");
        let amda_lib = tmp.join("amda/lib");
        let cache_dir = tmp.join("cache");
        fs::create_dir_all(&sp).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        fs::write(amda_lib.join("libamda_cuda.so"), b"stub").unwrap();
        fs::create_dir_all(tmp.join("amda/bin")).unwrap();
        let fake_bin = tmp.join("amda/bin/amda");
        fs::write(&fake_bin, b"#!/bin/sh\nexit 0\n").unwrap();

        let ch_sum = install_amda_cuda_home(&venv, &amda_lib, Some(&fake_bin), false, false)
            .expect("install amda_cuda_home");
        install_python_wheel_op_shims_with_cuda_home(
            &sp,
            &amda_lib,
            Some(&ch_sum.cuda_home_dir),
            false,
            false,
        )
        .expect("install wheel shims");

        // Syntax check generated Python module
        let py_file = sp.join(WHEEL_SHIM_MODULE_FILENAME);
        let pyc = Command::new("python3")
            .args(["-m", "py_compile"])
            .arg(&py_file)
            .output()
            .expect("py_compile");
        assert!(
            pyc.status.success(),
            "py_compile failed:\n{}",
            String::from_utf8_lossy(&pyc.stderr)
        );

        let chk = Command::new("python3")
            .env("PYTHONPATH", &sp)
            .env("AMDA_CACHE_DIR", &cache_dir)
            .env_remove("AMDA_DISABLE_TILELANG_BACKEND")
            .env_remove("AMDA_TILELANG_FORCE_CUDA")
            .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
            .args([
                "-c",
                r#"
import os, sys, types

# Fake tvm_ffi registry capturing registered overrides
reg_funcs = {}
def fake_get(name):
    if name == "ffi.Module.create.cuda":
        return lambda code, fmt, fmap, source: ("CUDA_CREATE", fmt, code, source)
    if name == "ffi.Module.load_from_bytes.cuda":
        return lambda data: ("CUDA_LOAD", data)
    if name == "device_api.cuda":
        return "CUDA_DEV_API"
    return reg_funcs.get(name)
def fake_reg(name, f=None, override=False):
    reg_funcs[name] = f
tvm_ffi = types.ModuleType("tvm_ffi")
tvm_ffi.get_global_func = fake_get
tvm_ffi.register_global_func = fake_reg
sys.modules["tvm_ffi"] = tvm_ffi

# Build mock tilelang package tree
def mkmod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m

mkmod("tilelang")
mkmod("tilelang.contrib")
mkmod("tilelang.rocm")
mkmod("tilelang.backend")
mkmod("tilelang.jit")
mkmod("tilelang.jit.adapter")

mkmod("tilelang.contrib.rocm",
      find_rocm_path=lambda: "/opt/rocm",
      find_hipcc=lambda: "/opt/rocm/bin/hipcc",
      get_rocm_arch=lambda p=None: "gfx900",
      have_matrixcore=lambda compute_version=None: False)

compile_calls = []
def orig_compile_hip(code, target_format="hsaco", arch=None, options=None, path_target=None, verbose=False):
    compile_calls.append((arch, target_format, list(options or [])))
    return bytearray(b"\x7fELF_FAKE_HSACO_" + arch.encode())

tl_hipcc = mkmod("tilelang.contrib.hipcc",
      find_rocm_path=lambda: "/opt/rocm",
      find_hipcc=lambda: "/opt/rocm/bin/hipcc",
      get_rocm_arch=lambda p=None: "gfx900",
      compile_hip=orig_compile_hip)

detectors = {}
mkmod("tilelang.backend.target",
      determine_target=lambda target="auto", *a, **kw: target,
      register_target_detector=lambda name, fn, override=False: detectors.__setitem__(name, fn))

mkmod("tilelang.rocm.target",
      check_hip_availability=lambda: False,
      _detect_rocm_arch=lambda: None,
      _detect_rocm_target=lambda: None,
      register_target_detector=lambda name, fn, override=False: detectors.__setitem__(name, fn))

class FakePrimFunc:
    def __init__(self, target):
        self.attrs = {"target": target}
    def with_attr(self, k, v):
        return FakePrimFunc(v)

seen_targets = {}
def orig_make_packed_api():
    def _run(mod):
        for name, fn in mod.functions.items():
            seen_targets[name] = fn.attrs["target"].kind.name
        return mod
    return _run

tl_transform = mkmod("tilelang.transform", MakePackedAPI=orig_make_packed_api)

def orig_pipeline(mod, target):
    return tl_transform.MakePackedAPI()(mod)

mkmod("tilelang.rocm.pipeline", ROCMPassPipelineBody=orig_pipeline)
mkmod("tilelang.rocm.codegen")

class FakeLibGen:
    def __init__(self, target):
        self.target = target
        self.compile_flags = []
    def compile_lib(self, timeout=None):
        return self.compile_flags

mkmod("tilelang.jit.adapter.libgen",
      find_rocm_path=lambda: "/opt/rocm",
      find_hipcc=lambda: "/opt/rocm/bin/hipcc",
      get_rocm_arch=lambda p=None: "gfx900",
      LibraryGenerator=FakeLibGen)

attempts = []
class FakeJITKernel:
    def __init__(self, target="auto"):
        attempts.append((target, bool(getattr(ws._AMDA_TILELANG_FORCE_CUDA_TLS, "active", False))))
        if len(attempts) == 1:
            raise RuntimeError("shared memory exceeds limit")
        self.ok = True

mkmod("tilelang.jit.kernel", JITKernel=FakeJITKernel)
mkmod("tilelang.env", ROCM_HOME="/opt/rocm", env=types.SimpleNamespace(ROCM_HOME="/opt/rocm"))
rocm_calls = []
fake_tvm_rt = types.SimpleNamespace(
    rocm=lambda idx=0: rocm_calls.append(idx),
    cuda=lambda idx=0: types.SimpleNamespace(exist=True, max_shared_memory_per_block=65536),
)
fake_tvm_ns = types.SimpleNamespace(runtime=fake_tvm_rt)
class FakeCDNA:
    def __init__(self, target):
        dev = fake_tvm_ns.runtime.rocm(0)
        self.smem = dev.max_shared_memory_per_block
        self.warp = dev.warp_size
mkmod("tilelang.carver")
mkmod("tilelang.carver.arch")
mkmod("tilelang.carver.arch.cdna", CDNA=FakeCDNA, tvm=fake_tvm_ns)
mkmod(
    "tilelang.jit.adapter.utils",
    match_declare_kernel=lambda s, a="__global__": 0,
    match_global_kernel=lambda s, a="__global__": 0,
)
mkmod(
    "tilelang.jit.adapter.wrapper",
    match_declare_kernel=lambda s, a="__global__": -1,
    match_global_kernel=lambda s, a="__global__": -1,
)
stream_calls = []
mkmod(
    "tilelang.jit.adapter.tvm_ffi",
    runtime=types.SimpleNamespace(device=lambda dt, idx: types.SimpleNamespace(device_type=dt, index=idx)),
    use_raw_stream=lambda dev, st: stream_calls.append((dev.device_type, dev.index, st)),
)

import amda_wheel_shims as ws
ws._AMDA_TILELANG_TEST_PROPS = {"arch": "gfx942", "warp_size": 64, "max_shared_mem": 65536}
assert ws.install() is True

import tilelang.contrib.rocm as cr
import tilelang.contrib.hipcc as ch
import tilelang.rocm.target as rt
import tilelang.backend.target as bt
import tilelang.rocm.pipeline as rp
import tilelang.jit.adapter.libgen as lg
import tilelang.jit.kernel as jk

# 1. Target redirection (auto/cuda -> hip, cpu untouched)
assert cr.find_rocm_path().endswith("amda_cuda_home")
assert cr.find_hipcc().endswith("amda_cuda_home/bin/hipcc")
assert ch.find_hipcc().endswith("amda_cuda_home/bin/hipcc")
assert lg.find_hipcc().endswith("amda_cuda_home/bin/hipcc")
assert cr.get_rocm_arch() == "gfx942"
assert rt.check_hip_availability() is True
assert detectors["hip"]()["kind"] == "hip"
assert bt.determine_target("auto")["kind"] == "hip"
assert bt.determine_target("cuda")["thread_warp_size"] == 64
assert bt.determine_target("cpu") == "cpu"

# 2. Host-only MakePackedAPI hip -> cuda rebind (device stays hip)
host_fn = FakePrimFunc(types.SimpleNamespace(kind=types.SimpleNamespace(name="hip"), host="llvm"))
dev_fn = FakePrimFunc(types.SimpleNamespace(kind=types.SimpleNamespace(name="hip"), host=None))
fake_mod = types.SimpleNamespace(functions={"host_k": host_fn, "dev_k": dev_fn})
rp.ROCMPassPipelineBody(fake_mod, {"kind": "hip"})
assert seen_targets["host_k"] == "cuda", seen_targets
assert seen_targets["dev_k"] == "hip", seen_targets

# 3. TVM module bridge (rocm/hsaco -> cuda/cubin, source_map["hip"] -> ["cuda"] for cython)
assert reg_funcs["ffi.Module.create.rocm"](b"\x7fELF", "hsaco", {}, {}) == ("CUDA_CREATE", "cubin", b"\x7fELF", {})
assert reg_funcs["ffi.Module.create.rocm"](b"ptx", "ptx", {}, {"hip": "__global__ void main_kernel() {}"}) == (
    "CUDA_CREATE",
    "ptx",
    b"ptx",
    {"hip": "__global__ void main_kernel() {}", "cuda": "__global__ void main_kernel() {}"},
)
assert reg_funcs["ffi.Module.create.rocm"]("", "ptx", {}, "__global__ void main_kernel() {}") == (
    "CUDA_CREATE", "ptx", "__global__ void main_kernel() {}", "__global__ void main_kernel() {}"
)
assert reg_funcs["ffi.Module.create.rocm"]("__global__ void hip_k() {}", "hip", {}, "") == (
    "CUDA_CREATE", "hip", "__global__ void hip_k() {}", "__global__ void hip_k() {}"
)
assert reg_funcs["ffi.Module.load_from_bytes.hsaco"](b"\x7fELF") == ("CUDA_LOAD", b"\x7fELF")

# 4. SHA-256 disk cache hit skips second hipcc compile
out1 = ch.compile_hip("__global__ void k(){}", target_format="hsaco")
out2 = ch.compile_hip("__global__ void k(){}", target_format="hsaco")
assert out1 == out2 and out1.startswith(b"\x7fELF")
assert len(compile_calls) == 1, compile_calls
assert any(f.startswith("-I") and f.endswith("amda_cuda_home/include") for f in compile_calls[0][2])

# 5. libgen injects -I<amda_cuda_home>/include for HIP targets
gen = lg.LibraryGenerator(types.SimpleNamespace(kind=types.SimpleNamespace(name="hip")))
flags = gen.compile_lib()
assert any(f.startswith("-I") and f.endswith("amda_cuda_home/include") for f in flags)

# 6. Shared-memory overflow retries once with CUDA fallback TLS active
jk_inst = jk.JITKernel(target="auto")
assert jk_inst.ok is True
assert attempts == [("auto", False), ("auto", True)], attempts

# 6b. Run-2/4 fixes: env ROCM_HOME, have_matrixcore, CDNA proxy, device_api.rocm, wrapper, use_raw_stream
import tilelang.env as tl_env
import tilelang.carver.arch.cdna as tl_cdna
import tilelang.jit.adapter.utils as tl_au
import tilelang.jit.adapter.wrapper as tl_aw
import tilelang.jit.adapter.tvm_ffi as tl_tf
assert tl_env.ROCM_HOME.endswith("amda_cuda_home"), tl_env.ROCM_HOME
assert tl_env.env.ROCM_HOME.endswith("amda_cuda_home")
assert cr.have_matrixcore() is True
assert reg_funcs["tvm_callback_rocm_get_arch"]() == "gfx942"
assert reg_funcs["device_api.rocm"] == "CUDA_DEV_API", reg_funcs
cdna_dev = tl_cdna.CDNA({"kind": "hip"})
assert cdna_dev.smem == 65536 and cdna_dev.warp == 64
assert rocm_calls == [], rocm_calls
src2 = 'extern "C" __global__ void __launch_bounds__(256, 1) main_kernel(float* x) {}'
idx2 = tl_au.match_declare_kernel(src2, "main_kernel(")
assert src2[idx2:].startswith("__global__ void __launch_bounds__(256, 1) main_kernel("), src2[idx2:]
idxg = tl_au.match_global_kernel(src2, "main_kernel(")
assert idxg == idx2
assert tl_aw.match_declare_kernel(src2, "main_kernel(") == idx2
assert tl_aw.match_global_kernel(src2, "main_kernel(") == idx2
tl_tf.use_raw_stream(types.SimpleNamespace(device_type=10, index=0), 42)
assert stream_calls == [(2, 0, 42)], stream_calls

# 7. Opt-out flags cleanly bypass redirection
os.environ["AMDA_TILELANG_FORCE_CUDA"] = "1"
assert bt.determine_target("cuda") == "cuda"
assert bt.determine_target("auto") == "auto"
del os.environ["AMDA_TILELANG_FORCE_CUDA"]
os.environ["AMDA_DISABLE_TILELANG_BACKEND"] = "1"
assert bt.determine_target("cuda") == "cuda"
"#,
            ])
            .output()
            .expect("run tilelang hook test");
        assert!(
            chk.status.success(),
            "tilelang hook check failed:\n{}",
            String::from_utf8_lossy(&chk.stderr)
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn m16_numba_cuda_hook_covers_builtin_and_out_of_tree_stacks_offline() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("amda_m16_numba_hook_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let venv = tmp.join("venv");
        let sp = venv.join("lib/python3.12/site-packages");
        let amda_lib = tmp.join("amda/lib");
        fs::create_dir_all(&sp).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();
        fs::write(amda_lib.join("libamda_cuda.so"), b"stub").unwrap();
        fs::create_dir_all(tmp.join("amda/bin")).unwrap();
        let fake_bin = tmp.join("amda/bin/amda");
        fs::write(&fake_bin, b"#!/bin/sh\nexit 0\n").unwrap();

        let ch_sum = install_amda_cuda_home(&venv, &amda_lib, Some(&fake_bin), false, false)
            .expect("install amda_cuda_home");
        install_python_wheel_op_shims_with_cuda_home(
            &sp,
            &amda_lib,
            Some(&ch_sum.cuda_home_dir),
            false,
            false,
        )
        .expect("install wheel shims");

        let py_file = sp.join(WHEEL_SHIM_MODULE_FILENAME);
        let pyc = Command::new("python3")
            .args(["-m", "py_compile"])
            .arg(&py_file)
            .output()
            .expect("py_compile");
        assert!(
            pyc.status.success(),
            "py_compile failed:\n{}",
            String::from_utf8_lossy(&pyc.stderr)
        );

        let chk = Command::new("python3")
            .env("PYTHONPATH", &sp)
            .env_remove("CUDA_HOME")
            .env_remove("AMDA_DISABLE_NUMBA_BACKEND")
            .env_remove("AMDA_NUMBA_FORCE_PTX")
            .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
            .args([
                "-c",
                r#"
import os, sys, types

def mkmod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m

# Mock built-in numba.cuda (returns raw bytes)
mkmod("numba")
mkmod("numba.cuda")
mkmod("numba.cuda.cuda_paths", get_cuda_paths=lambda: {"cuda_home": os.environ.get("CUDA_HOME")})

builtin_orig_calls = []
class BuiltinCodeLib:
    def __init__(self, irs, linking=(), lto=False):
        self.llvm_strs = list(irs)
        self._linking_files = set(linking)
        self.needs_cudadevrt = False
        self._lto = lto
        self._cubin_cache = {}
        self._linkerinfo_cache = {}
    def get_cubin(self, cc=None):
        builtin_orig_calls.append(cc)
        return b"PTX_FALLBACK_BYTES"
    def get_asm_strs(self, cc=None):
        return [".visible .entry demo() { ret; }"]

mkmod("numba.cuda.codegen",
      CUDACodeLibrary=BuiltinCodeLib,
      devices=types.SimpleNamespace(get_context=lambda: types.SimpleNamespace(device=types.SimpleNamespace(compute_capability=(8, 0)))))

# Mock out-of-tree numba-cuda 0.30+ (returns ObjectCode.from_cubin(hsaco))
mkmod("numba_cuda")
mkmod("numba_cuda.numba")
mkmod("numba_cuda.numba.cuda")
mkmod("numba_cuda.numba.cuda.cuda_paths", get_cuda_paths=lambda: {"cuda_home": os.environ.get("CUDA_HOME")})

class FakeObjCode:
    def __init__(self, raw):
        self.raw = raw
    @classmethod
    def from_cubin(cls, raw):
        return cls(raw)

oot_orig_calls = []
class OutOfTreeCodeLib:
    def __init__(self, irs, linking=(), lto=False):
        self.llvm_strs = list(irs)
        self._linking_files = set(linking)
        self.needs_cudadevrt = False
        self._lto = lto
        self._cubin_cache = {}
        self._linkerinfo_cache = {}
    def _ensure_cc(self, cc):
        return cc or (8, 0)
    def get_cubin(self, cc=None):
        oot_orig_calls.append(cc)
        return FakeObjCode(b"PTX_OOT_FALLBACK")
    def get_asm_strs(self, cc=None):
        return [".visible .entry oot() { ret; }"]

mkmod("numba_cuda.numba.cuda.codegen",
      CUDACodeLibrary=OutOfTreeCodeLib,
      driver=types.SimpleNamespace(ObjectCode=FakeObjCode))

import amda_wheel_shims as ws
compiled = []
def fake_compile(irs, arch):
    compiled.append((len(irs), arch))
    return b"\x7fELF_FAKE_NVVM_HSACO"
ws._AMDA_NUMBA_TEST_COMPILER = fake_compile
assert ws.install() is True

import numba.cuda.cuda_paths as bpaths
import numba.cuda.codegen as bcg
import numba_cuda.numba.cuda.codegen as ocg

# 1. cuda_paths ensures CUDA_HOME points at amda_cuda_home
assert bpaths.get_cuda_paths()["cuda_home"].endswith("amda_cuda_home")

# 2. Built-in numba.cuda returns raw ELF bytes and leaves get_asm_strs untouched
bl = bcg.CUDACodeLibrary(["define void @k() { ret void }"])
assert bl.get_cubin() == b"\x7fELF_FAKE_NVVM_HSACO"
assert bl.get_cubin() == b"\x7fELF_FAKE_NVVM_HSACO"
assert len(compiled) == 1
assert bl.get_asm_strs()[0].startswith(".visible .entry")
assert bl._linkerinfo_cache[(8, 0)] == "amda-native-nvvm-hsaco"

# 3. Out-of-tree numba-cuda 0.30+ (including _lto=True default) wraps ELF bytes in ObjectCode.from_cubin
ol = ocg.CUDACodeLibrary(["define void @k() { ret void }"], lto=True)
obj = ol.get_cubin()
assert isinstance(obj, FakeObjCode) and obj.raw == b"\x7fELF_FAKE_NVVM_HSACO"
assert ol.get_asm_strs()[0].startswith(".visible .entry")

# 4. _linking_files non-empty falls back to orig_get_cubin
bl_link = bcg.CUDACodeLibrary(["define void @k() { ret void }"], linking=["extra.a"])
assert bl_link.get_cubin() == b"PTX_FALLBACK_BYTES"

# 5. Inline PTX falls back to orig_get_cubin
ol_asm = ocg.CUDACodeLibrary(['  %v = call i32 asm "mov.u32 $0, %laneid;", "=r"()'])
assert ol_asm.get_cubin().raw == b"PTX_OOT_FALLBACK"

# 6. Opt-out / FORCE_PTX flags bypass fast path cleanly
os.environ["AMDA_NUMBA_FORCE_PTX"] = "1"
assert bcg.CUDACodeLibrary(["define void @k() { ret void }"]).get_cubin() == b"PTX_FALLBACK_BYTES"
del os.environ["AMDA_NUMBA_FORCE_PTX"]
os.environ["AMDA_DISABLE_NUMBA_BACKEND"] = "1"
assert ocg.CUDACodeLibrary(["define void @k() { ret void }"]).get_cubin().raw == b"PTX_OOT_FALLBACK"
"#,
            ])
            .output()
            .expect("run numba hook test");
        assert!(
            chk.status.success(),
            "numba hook check failed:\n{}",
            String::from_utf8_lossy(&chk.stderr)
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn nvcc_wrapper_forwards_xcompiler_version_to_host_compiler() {
        let tmp = std::env::temp_dir().join(format!("amda_nvcc_xcompiler_ver_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let venv = tmp.join("venv");
        let amda_lib = tmp.join("lib");
        fs::create_dir_all(&venv).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();
        let fake_bin = tmp.join("fake_amda");
        write_executable_script(&fake_bin, "#!/usr/bin/env bash\nexit 0\n").unwrap();
        let fake_cc = tmp.join("fake_host_cc");
        write_executable_script(
            &fake_cc,
            "#!/usr/bin/env bash\necho \"FAKE_HOST_CC:$*\"\n",
        )
        .unwrap();

        let ch = install_amda_cuda_home(&venv, &amda_lib, Some(&fake_bin), false, false)
            .expect("install amda_cuda_home");
        let nvcc = ch.cuda_home_dir.join("bin").join("nvcc");

        let out_ver = std::process::Command::new(&nvcc)
            .args([
                ".c",
                "-ccbin",
                fake_cc.to_str().unwrap(),
                "-Xcompiler",
                "--version",
            ])
            .output()
            .expect("run nvcc -Xcompiler --version");
        assert!(out_ver.status.success());
        let stdout_ver = String::from_utf8_lossy(&out_ver.stdout);
        assert!(
            stdout_ver.contains("FAKE_HOST_CC:--version"),
            "unexpected stdout: {stdout_ver}"
        );
        assert!(
            !stdout_ver.contains(AMDA_NVCC_VERSION_BANNER),
            "should not print nvcc banner for -Xcompiler --version"
        );

        let out_dump = std::process::Command::new(&nvcc)
            .args([
                ".c",
                "-Xcompiler",
                "-dumpfullversion -dumpversion",
                "-ccbin",
                fake_cc.to_str().unwrap(),
            ])
            .output()
            .expect("run nvcc -Xcompiler -dumpfullversion -dumpversion");
        assert!(out_dump.status.success());
        let stdout_dump = String::from_utf8_lossy(&out_dump.stdout);
        assert!(
            stdout_dump.contains("FAKE_HOST_CC:-dumpfullversion -dumpversion"),
            "unexpected stdout: {stdout_dump}"
        );

        let out_nvcc = std::process::Command::new(&nvcc)
            .arg("--version")
            .output()
            .expect("run nvcc --version");
        assert!(out_nvcc.status.success());
        assert!(String::from_utf8_lossy(&out_nvcc.stdout).contains(AMDA_NVCC_VERSION_BANNER));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn jax_hardware_utils_hook_enables_amda_and_respects_opt_out() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("amda_jax_hw_hook_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let venv = tmp.join("venv");
        let sp = venv.join("lib/python3.12/site-packages");
        let amda_lib = tmp.join("amda/lib");
        fs::create_dir_all(&sp).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();
        fs::write(amda_lib.join("libamda_cuda.so"), b"stub").unwrap();
        fs::create_dir_all(tmp.join("amda/bin")).unwrap();
        let fake_bin = tmp.join("amda/bin/amda");
        write_executable_script(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();

        let ch_sum = install_amda_cuda_home(&venv, &amda_lib, Some(&fake_bin), false, false)
            .expect("install amda_cuda_home");
        install_python_wheel_op_shims_with_cuda_home(
            &sp,
            &amda_lib,
            Some(&ch_sum.cuda_home_dir),
            false,
            false,
        )
        .expect("install wheel shims");

        let chk = Command::new("python3")
            .env("PYTHONPATH", &sp)
            .env("AMDA_BACKEND", "kfd")
            .env_remove("AMDA_DISABLE_JAX_BACKEND")
            .args([
                "-c",
                r#"
import os, sys, types
def mkmod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m
mkmod("jax")
mkmod("jax._src")
mkmod("jax._src.hardware_utils", has_visible_nvidia_gpu=lambda: False)
import amda_wheel_shims as ws
assert ws.install() is True
import jax._src.hardware_utils as hw
assert hw.has_visible_nvidia_gpu() is True
os.environ["AMDA_DISABLE_JAX_BACKEND"] = "1"
assert hw.has_visible_nvidia_gpu() is False
"#,
            ])
            .output()
            .expect("run jax hw hook test");
        assert!(
            chk.status.success(),
            "jax hw hook test failed:\n{}",
            String::from_utf8_lossy(&chk.stderr)
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v34_wheel_shim_caches_qsa_and_hybrid_block_size() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("amda_v34_shims_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let venv = tmp.join("venv");
        let sp = venv.join("lib/python3.12/site-packages");
        let amda_lib = tmp.join("amda/lib");
        fs::create_dir_all(&sp).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();
        fs::write(amda_lib.join("libamda_cuda.so"), b"stub").unwrap();
        fs::create_dir_all(tmp.join("amda/bin")).unwrap();
        let fake_bin = tmp.join("amda/bin/amda");
        write_executable_script(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();

        let ch_sum = install_amda_cuda_home(&venv, &amda_lib, Some(&fake_bin), false, false)
            .expect("install amda_cuda_home");
        install_python_wheel_op_shims_with_cuda_home(
            &sp,
            &amda_lib,
            Some(&ch_sum.cuda_home_dir),
            false,
            false,
        )
        .expect("install wheel shims");

        let chk = Command::new("python3")
            .env("PYTHONPATH", &sp)
            .env_remove("AMDA_DISABLE_TRITON_BACKEND")
            .env_remove("AMDA_DISABLE_QSA_CDNA_TUNE")
            .env_remove("AMDA_DISABLE_VLLM_TRITON_HYBRID_BLOCK16")
            .args([
                "-c",
                r#"
import builtins, os, sys, types
import amda_wheel_shims as ws

# 1. Verify _find_amda_libcuda_path / _find_triton_amd_codegen / _amda_native_triton_available caching
ws._AMDA_LIBCUDA_PATH_CACHE.clear()
ws._AMDA_TRITON_CODEGEN_CACHE.clear()
ws._AMDA_TRITON_NATIVE = None
probes = []
orig_hooks = ws._AMDA_TRITON_TEST_UTILS_FACTORY, ws._amda_inductor_amd_props, ws._amda_probe_triton_target
ws._AMDA_TRITON_TEST_UTILS_FACTORY = types.SimpleNamespace
ws._amda_inductor_amd_props = lambda device=0: {"arch": "gfx942"}
ws._amda_probe_triton_target = lambda arch: probes.append(arch) or True
key = (os.environ.get("AMDA_LIB_DIR", "").strip(), ws.DEFAULT_AMDA_LIB_DIR)
ws._AMDA_LIBCUDA_PATH_CACHE[key] = "/fake/libcuda.so.1"
ws._AMDA_TRITON_CODEGEN_CACHE["path"] = "/fake/libtriton_amd_codegen.so"
orig_open = builtins.open
open_calls = []
def spy_open(path, *a, **kw):
    if path == "/proc/self/maps":
        open_calls.append(path)
    return orig_open(path, *a, **kw)
builtins.open = spy_open
try:
    for _ in range(5):
        assert ws._amda_inductor_amd_tuning_active() is True
    assert open_calls == [], f"unexpected /proc/self/maps reads: {open_calls}"
    os.environ["AMDA_DISABLE_TRITON_BACKEND"] = "1"
    assert ws._amda_inductor_amd_tuning_active() is False
    os.environ.pop("AMDA_DISABLE_TRITON_BACKEND", None)
    assert ws._amda_inductor_amd_tuning_active() is True
    assert probes == ["gfx942"]
finally:
    builtins.open = orig_open
    ws._AMDA_TRITON_TEST_UTILS_FACTORY, ws._amda_inductor_amd_props, ws._amda_probe_triton_target = orig_hooks

# 2. Verify general _VLLM_C_OP_TABLE has GDN ops and KFD arch decoding
assert "gdn_prefill_conv" in ws._VLLM_C_OP_TABLE
assert "fused_gdn_decode_post_conv_mtp" in ws._VLLM_C_OP_TABLE
for _getter in (
    "_get_amda_rms_norm_kernel",
    "_get_amda_fused_add_rms_norm_kernel",
    "_get_amda_moe_align_kernels",
    "_get_amda_silu_and_mul_group_quant_fp8_kernels",
    "_get_amda_group_quant_fp8_1wg_kernel",
):
    assert callable(getattr(ws, _getter)), f"missing {_getter}"
assert ws._decode_kfd_gfx_target_version(90402) == "gfx942"
assert ws._decode_kfd_gfx_target_version(90010) == "gfx90a"
assert ws._decode_kfd_gfx_target_version(90500) == "gfx950"
assert ws._decode_kfd_gfx_target_version(120001) == "gfx1201"
assert ws._decode_kfd_gfx_target_version(0) == ""

# Verify ISA-family decoding, fork-safe KFD sysfs discovery, and probe API-drift handling.
import subprocess, tempfile
for _ver, _exp in [
    (90402, "gfx942"),
    (90500, "gfx950"),
    (100300, "gfx1030"),
    (100306, "gfx1030"),
    (110000, "gfx1100"),
    (110501, "gfx1151"),
    (120001, "gfx1201"),
    (120002, "gfx1201"),
    (0, ""),
]:
    assert ws._decode_kfd_isa_target(_ver) == _exp, (_ver, ws._decode_kfd_isa_target(_ver), _exp)

orig_factory = ws._AMDA_TRITON_TEST_UTILS_FACTORY
orig_props = ws._amda_inductor_amd_props
props_calls = []
ws._AMDA_TRITON_TEST_UTILS_FACTORY = None
ws._amda_inductor_amd_props = lambda d=0: props_calls.append(d) or None
try:
    with tempfile.TemporaryDirectory() as td:
        for idx, (simds, ver) in enumerate([(0, 0), (304, 90402)]):
            nd = os.path.join(td, str(idx))
            os.makedirs(nd)
            with open(os.path.join(nd, "properties"), "w", encoding="utf-8") as fh:
                fh.write(f"simd_count {simds}\ngfx_target_version {ver}\n")
        assert ws._amda_detect_triton_target_arches(nodes_glob=os.path.join(td, "*", "properties")) == (["gfx942"], None)
        nd2 = os.path.join(td, "2")
        os.makedirs(nd2)
        with open(os.path.join(nd2, "properties"), "w", encoding="utf-8") as fh:
            fh.write("simd_count 144\ngfx_target_version 100306\n")
        assert ws._amda_detect_triton_target_arches(nodes_glob=os.path.join(td, "*", "properties")) == (["gfx942", "gfx1030"], None)
        os.environ["AMDA_FORCE_GFX_ARCH"] = "gfx1201:xnack-"
        try:
            assert ws._amda_detect_triton_target_arches(nodes_glob=os.path.join(td, "*", "properties")) == (["gfx1201"], None)
        finally:
            os.environ.pop("AMDA_FORCE_GFX_ARCH", None)
    assert props_calls == [], f"sysfs discovery unexpectedly called libcuda props: {props_calls}"
finally:
    ws._AMDA_TRITON_TEST_UTILS_FACTORY = orig_factory
    ws._amda_inductor_amd_props = orig_props

orig_run = subprocess.run
orig_triton_c = sys.modules.get("triton._C")
sys.modules["triton._C"] = types.SimpleNamespace(libtriton=types.SimpleNamespace(__file__="/fake/libtriton.so"))
try:
    subprocess.run = lambda *a, **kw: types.SimpleNamespace(returncode=0, stderr="")
    assert ws._amda_probe_triton_target("gfx942") is True
    subprocess.run = lambda *a, **kw: types.SimpleNamespace(returncode=2, stderr="AMDA_PROBE_API_ERROR:AttributeError:renamed\n")
    assert ws._amda_probe_triton_target("gfx942") is True
    subprocess.run = lambda *a, **kw: types.SimpleNamespace(returncode=1, stderr="error: unsupported target: 'gfx1030'\n")
    assert ws._amda_probe_triton_target("gfx1030") is False
finally:
    subprocess.run = orig_run
    if orig_triton_c is None:
        sys.modules.pop("triton._C", None)
    else:
        sys.modules["triton._C"] = orig_triton_c

# 3. Verify _AmdaRocmPlatformLoader populates _GCN_ARCH without calling torch.cuda.get_device_properties
ws._AMDA_TRITON_TEST_UTILS_FACTORY = lambda: types.SimpleNamespace(
    get_device_properties=lambda idx: {"arch": "gfx942", "warpSize": 64, "max_shared_mem": 65536, "multiprocessor_count": 304}
)
ws._AMDA_INDUCTOR_AMD_PROPS_CACHE.clear()
_gdp_calls = []
_fake_torch_rocm = types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_properties=lambda dev=None: (_gdp_calls.append(dev) or types.SimpleNamespace())))
_orig_torch_m = sys.modules.get("torch")
sys.modules["torch"] = _fake_torch_rocm
try:
    class _FakeRocmOrigLoader:
        def exec_module(self, mod):
            import torch
            mod._GCN_ARCH = torch.cuda.get_device_properties("cuda").gcnArchName
            mod._get_gcn_arch = lambda: mod._GCN_ARCH
    _rocm_mod = types.ModuleType("vllm.platforms.rocm")
    ws._AmdaRocmPlatformLoader(_FakeRocmOrigLoader()).exec_module(_rocm_mod)
    assert _rocm_mod._GCN_ARCH == "gfx942"
    assert _rocm_mod._get_gcn_arch() == "gfx942"
    assert _rocm_mod.__amda_rocm_platform_bridged__ is True
    assert _gdp_calls == [], f"unexpected real get_device_properties calls: {_gdp_calls}"
finally:
    if _orig_torch_m is None:
        sys.modules.pop("torch", None)
    else:
        sys.modules["torch"] = _orig_torch_m

# 4. Verify _AmdaVllmVendorModelLoader routes lazy & eager vllm.models.* to amd with nvidia fallback
class _FakePlatform:
    _enum = "CUDA"
    def is_rocm(self): return self._enum == "ROCM"
    def is_cuda(self): return self._enum == "CUDA"
_fake_cuda_plat_mod = types.SimpleNamespace(CudaPlatformBase=_FakePlatform)
_orig_vplat_cuda = sys.modules.get("vllm.platforms.cuda")
sys.modules["vllm.platforms.cuda"] = _fake_cuda_plat_mod
try:
    ws._patch_vllm_cuda_platform(_fake_cuda_plat_mod)
    _plat = _FakePlatform()
    assert _plat.is_rocm() is False and _plat.is_cuda() is True

    import tempfile
    with tempfile.TemporaryDirectory() as _td:
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_lazy", "amd"))
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_lazy", "nvidia"))
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_lazy_fb", "amd"))
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_lazy_fb", "nvidia"))
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_eager_fb", "amd"))
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_eager_fb", "nvidia"))
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_hard_aiter", "amd", "ops"))
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_hard_aiter", "nvidia"))
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_opt_aiter", "amd", "ops"))
        os.makedirs(os.path.join(_td, "vllm", "models", "fake_opt_aiter", "nvidia"))
        for _root in ("vllm", os.path.join("vllm", "models")):
            open(os.path.join(_td, _root, "__init__.py"), "w").close()
        # (a) lazy package succeeding on amd, verifying transitive submodule sees is_rocm()==False, is_cuda()==True
        open(os.path.join(_td, "vllm/models/fake_lazy/__init__.py"), "w").write(
            "import importlib, sys\n"
            "def __getattr__(name):\n"
            "    plat = sys.modules['vllm.platforms.cuda']._inst\n"
            "    sub = 'amd' if plat.is_rocm() else 'nvidia'\n"
            "    return importlib.import_module(f'.{sub}.model', __name__).CLS\n"
        )
        open(os.path.join(_td, "vllm/models/fake_lazy/amd/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_lazy/amd/model.py"), "w").write(
            "import sys\n"
            "plat = sys.modules['vllm.platforms.cuda']._inst\n"
            "assert plat.is_rocm() is False and plat.is_cuda() is True\n"
            "CLS = 'amd_lazy'\n"
        )
        open(os.path.join(_td, "vllm/models/fake_lazy/nvidia/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_lazy/nvidia/model.py"), "w").write("CLS = 'nvidia_lazy'\n")
        # (b) lazy package falling back to nvidia when amd raises ModuleNotFoundError('aiter')
        open(os.path.join(_td, "vllm/models/fake_lazy_fb/__init__.py"), "w").write(
            "import importlib, sys\n"
            "def __getattr__(name):\n"
            "    plat = sys.modules['vllm.platforms.cuda']._inst\n"
            "    sub = 'amd' if plat.is_rocm() else 'nvidia'\n"
            "    return importlib.import_module(f'.{sub}.model', __name__).CLS\n"
        )
        open(os.path.join(_td, "vllm/models/fake_lazy_fb/amd/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_lazy_fb/amd/model.py"), "w").write("raise ModuleNotFoundError('aiter')\n")
        open(os.path.join(_td, "vllm/models/fake_lazy_fb/nvidia/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_lazy_fb/nvidia/model.py"), "w").write("CLS = 'nvidia_lazy_fb'\n")
        # (c) eager package falling back to nvidia when amd raises ModuleNotFoundError('aiter')
        open(os.path.join(_td, "vllm/models/fake_eager_fb/__init__.py"), "w").write(
            "import sys\n"
            "plat = sys.modules['vllm.platforms.cuda']._inst\n"
            "if plat.is_rocm():\n"
            "    from .amd.model import CLS\n"
            "else:\n"
            "    from .nvidia.model import CLS\n"
        )
        open(os.path.join(_td, "vllm/models/fake_eager_fb/amd/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_eager_fb/amd/model.py"), "w").write("raise ModuleNotFoundError('aiter')\n")
        open(os.path.join(_td, "vllm/models/fake_eager_fb/nvidia/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_eager_fb/nvidia/model.py"), "w").write("CLS = 'nvidia_eager_fb'\n")
        # (d) package with unconditional lazy aiter import inside amd/ops/helper.py stays on nvidia
        open(os.path.join(_td, "vllm/models/fake_hard_aiter/__init__.py"), "w").write(
            "import sys\n"
            "plat = sys.modules['vllm.platforms.cuda']._inst\n"
            "if plat.is_rocm():\n"
            "    from .amd.model import CLS\n"
            "else:\n"
            "    from .nvidia.model import CLS\n"
        )
        open(os.path.join(_td, "vllm/models/fake_hard_aiter/amd/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_hard_aiter/amd/model.py"), "w").write("CLS = 'amd_hard_aiter'\n")
        open(os.path.join(_td, "vllm/models/fake_hard_aiter/amd/ops/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_hard_aiter/amd/ops/helper.py"), "w").write(
            "def run():\n"
            "    from aiter import foo\n"
            "    return foo\n"
        )
        open(os.path.join(_td, "vllm/models/fake_hard_aiter/nvidia/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_hard_aiter/nvidia/model.py"), "w").write("CLS = 'nvidia_hard_aiter'\n")
        # (e) package with if-guarded optional aiter import inside amd/ops/helper.py still routes to amd
        open(os.path.join(_td, "vllm/models/fake_opt_aiter/__init__.py"), "w").write(
            "import sys\n"
            "plat = sys.modules['vllm.platforms.cuda']._inst\n"
            "if plat.is_rocm():\n"
            "    from .amd.model import CLS\n"
            "else:\n"
            "    from .nvidia.model import CLS\n"
        )
        open(os.path.join(_td, "vllm/models/fake_opt_aiter/amd/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_opt_aiter/amd/model.py"), "w").write("CLS = 'amd_opt_aiter'\n")
        open(os.path.join(_td, "vllm/models/fake_opt_aiter/amd/ops/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_opt_aiter/amd/ops/helper.py"), "w").write(
            "def run(flag):\n"
            "    if flag:\n"
            "        from aiter import foo\n"
            "        return foo\n"
        )
        open(os.path.join(_td, "vllm/models/fake_opt_aiter/nvidia/__init__.py"), "w").close()
        open(os.path.join(_td, "vllm/models/fake_opt_aiter/nvidia/model.py"), "w").write("CLS = 'nvidia_opt_aiter'\n")
        _fake_cuda_plat_mod._inst = _plat
        _orig_sys_path = list(sys.path)
        sys.path.insert(0, _td)
        _finder = ws._AmdaWheelMetaFinder()
        sys.meta_path.insert(0, _finder)
        try:
            import vllm.models.fake_lazy as _fl
            assert _fl.Model == "amd_lazy"
            assert _fl.__amda_amd_model_routed__ is True
            assert _plat.is_rocm() is False and _plat.is_cuda() is True
            import vllm.models.fake_lazy_fb as _flf
            assert _flf.Model == "nvidia_lazy_fb"
            assert "vllm.models.fake_lazy_fb.amd.model" not in sys.modules
            import vllm.models.fake_eager_fb as _fef
            assert _fef.CLS == "nvidia_eager_fb"
            assert "vllm.models.fake_eager_fb.amd.model" not in sys.modules
            import vllm.models.fake_hard_aiter as _fha
            assert _fha.CLS == "nvidia_hard_aiter" and not getattr(_fha, "__amda_amd_model_routed__", False)
            import vllm.models.fake_opt_aiter as _foa
            assert _foa.CLS == "amd_opt_aiter" and _foa.__amda_amd_model_routed__ is True
        finally:
            if _finder in sys.meta_path:
                sys.meta_path.remove(_finder)
            sys.path[:] = _orig_sys_path
            for _k in [k for k in sys.modules if k == "vllm" or k.startswith("vllm.models.fake_") or k == "vllm.models"]:
                sys.modules.pop(_k, None)
finally:
    if _orig_vplat_cuda is None:
        sys.modules.pop("vllm.platforms.cuda", None)
    else:
        sys.modules["vllm.platforms.cuda"] = _orig_vplat_cuda

# 5. Verify _amda_jit_run retries native num_stages=1 before PTX fallback & latches on CDNA spills
class _FakeOutOfResources(Exception):
    pass
_fake_errs = types.SimpleNamespace(OutOfResources=_FakeOutOfResources)
_fake_drv_inst = types.SimpleNamespace(__amda_native_triton__=True)
_fake_drv_cfg = types.SimpleNamespace(active=_fake_drv_inst)
_fake_triton_drv = types.SimpleNamespace(driver=_fake_drv_cfg)
class _FakeJIT:
    def __init__(self, fn):
        self._fn = fn
        self.arg_names = ()
    def run(self, *args, grid, warmup, **kwargs):
        return self._fn(self, *args, grid=grid, warmup=warmup, **kwargs)
_fake_jit_mod = types.SimpleNamespace(JITFunction=_FakeJIT)
_orig_mods = {k: sys.modules.get(k) for k in ("triton.runtime.errors", "triton.runtime.driver", "triton.runtime.jit")}
sys.modules["triton.runtime.errors"] = _fake_errs
sys.modules["triton.runtime.driver"] = _fake_triton_drv
sys.modules["triton.runtime.jit"] = _fake_jit_mod
_orig_fb_drv = ws._get_cuda_fallback_driver
_fb_called = []
ws._get_cuda_fallback_driver = lambda: (_fb_called.append(True) or (_ for _ in ()).throw(AssertionError("should not fall back to PTX")))
try:
    ws._patch_triton_runtime_jit(_fake_jit_mod)
    _seen_stages = []
    def _lds_fn(self, *a, grid, warmup, **kw):
        _seen_stages.append(kw.get("num_stages"))
        if kw.get("num_stages", 1) > 1:
            raise _FakeOutOfResources("out of resource: shared memory")
        return types.SimpleNamespace(n_spills=0)
    _j1 = _FakeJIT(_lds_fn)
    _j1.run(grid=(1,), warmup=False, num_stages=2)
    assert _seen_stages == [2, 1] and _j1._amda_auto_max_stages == 1 and not _fb_called
    _j1.run(grid=(1,), warmup=False, num_stages=4)
    assert _seen_stages == [2, 1, 1]

    _spill_stages = []
    def _spill_fn(self, *a, grid, warmup, **kw):
        _spill_stages.append((warmup, kw.get("num_stages")))
        return types.SimpleNamespace(n_spills=16 if kw.get("num_stages", 1) >= 2 else 0)
    _j2 = _FakeJIT(_spill_fn)
    _j2.run(grid=(1,), warmup=False, num_stages=2)
    assert _spill_stages == [(False, 2), (True, 1)] and _j2._amda_auto_max_stages_by_warps == {4: 1}
    _j2.run(grid=(1,), warmup=True, num_stages=2)
    assert _spill_stages == [(False, 2), (True, 1), (True, 1)]
    _j3 = _FakeJIT(_spill_fn)
    _j3.run(grid=(1,), warmup=True, num_stages=2)
    assert _spill_stages[-2:] == [(True, 2), (True, 1)] and _j3._amda_auto_max_stages_by_warps == {4: 1}

    _reg_stages = []
    def _reg_fn(self, *a, grid, warmup, **kw):
        nw = kw.get("num_warps", 1)
        st = kw.get("num_stages", 1)
        _reg_stages.append((warmup, nw, st))
        n_regs = 254 if (nw == 1 and st >= 2) else 188
        return types.SimpleNamespace(n_spills=0, n_regs=n_regs)
    _j4 = _FakeJIT(_reg_fn)
    _j4.run(grid=(1,), warmup=False, num_warps=1, num_stages=2)
    assert _reg_stages == [(False, 1, 2), (True, 1, 1)] and _j4._amda_auto_max_stages_by_warps == {1: 1}
    _j4.run(grid=(1,), warmup=False, num_warps=1, num_stages=2)
    assert _reg_stages == [(False, 1, 2), (True, 1, 1), (False, 1, 1)]
    _j4.run(grid=(1,), warmup=False, num_warps=2, num_stages=2)
    assert _reg_stages == [(False, 1, 2), (True, 1, 1), (False, 1, 1), (False, 2, 2)]
    assert 2 not in _j4._amda_auto_max_stages_by_warps
finally:
    ws._get_cuda_fallback_driver = _orig_fb_drv
    for _k, _v in _orig_mods.items():
        if _v is None: sys.modules.pop(_k, None)
        else: sys.modules[_k] = _v

# 6. Verify TritonAttentionBackend.get_preferred_block_size returns 16 only with speculative_config
_cur_vcfg = [types.SimpleNamespace(speculative_config=None)]
sys.modules["vllm.config.vllm"] = types.SimpleNamespace(get_current_vllm_config=lambda: _cur_vcfg[0])
class _FakeAttnImpl:
    def forward(self, *a, **kw):
        return "orig"
class _FakeAttnBackend:
    @classmethod
    def get_preferred_block_size(cls, default_block_size):
        return default_block_size
_fake_ta = types.SimpleNamespace(TritonAttentionImpl=_FakeAttnImpl, TritonAttentionBackend=_FakeAttnBackend)
ws._patch_vllm_triton_attn(_fake_ta)
assert _FakeAttnBackend.get_preferred_block_size(64) == 64
_cur_vcfg[0] = types.SimpleNamespace(speculative_config=object())
assert _FakeAttnBackend.get_preferred_block_size(64) == 16

# 7. Verify vllm.utils.system_utils.find_loaded_libraries falls back to AMDA for libcudart/libcuda
_orig_find_amda = ws._find_amda_libcuda_path
ws._find_amda_libcuda_path = lambda: "/fake/amda/lib/libamda_cuda.so"
try:
    _fake_su = types.SimpleNamespace(find_loaded_libraries=lambda _name: [])
    ws._patch_vllm_system_utils(_fake_su)
    assert _fake_su.find_loaded_libraries("libcudart") == ["/fake/amda/lib/libamda_cuda.so"]
    assert _fake_su.find_loaded_libraries("libcuda") == ["/fake/amda/lib/libamda_cuda.so"]
    assert _fake_su.find_loaded_libraries("cumem_allocator") == []
finally:
    ws._find_amda_libcuda_path = _orig_find_amda

# 8. Verify _amda_jit_run invokes fast_launch for callable grid & used_global_vals (9-tuple entry)
class _FakeTensor:
    pass
class _FakeParam(_FakeTensor):
    pass
_fake_torch = types.SimpleNamespace(Tensor=_FakeTensor, nn=types.SimpleNamespace(Parameter=_FakeParam))
_fake_knobs = types.SimpleNamespace(
    runtime=types.SimpleNamespace(debug=False, launch_enter_hook=None, launch_exit_hook=None, add_stages_inspection_hook=None),
    compilation=None,
    amd=types.SimpleNamespace(use_buffer_ops=False),
)
_fake_triton = types.SimpleNamespace(knobs=_fake_knobs)
_seen_fast = []
_fake_utils = types.SimpleNamespace(fast_launch=lambda entries, grid, stream, args, kwargs, tcls, pcls, bo: (_seen_fast.append((len(entries), callable(grid), tcls is _FakeTensor, pcls is _FakeParam, bo)) or "FAST_HIT"))
_fake_drv_fl = types.SimpleNamespace(__amda_native_triton__=True, utils=_fake_utils, get_current_device=lambda: 0, get_current_stream=lambda _d: 42)
_saved_m = {k: sys.modules.get(k) for k in ("torch", "triton", "triton.runtime.driver", "triton.runtime.errors", "triton.runtime.jit")}
sys.modules["torch"] = _fake_torch
sys.modules["triton"] = _fake_triton
sys.modules["triton.runtime.driver"] = types.SimpleNamespace(driver=types.SimpleNamespace(active=_fake_drv_fl))
sys.modules["triton.runtime.errors"] = _fake_errs
_fake_jit_mod2 = types.SimpleNamespace(JITFunction=_FakeJIT)
sys.modules["triton.runtime.jit"] = _fake_jit_mod2
try:
    ws._patch_triton_runtime_jit(_fake_jit_mod2)
    _jf = _FakeJIT(lambda self, *a, grid, warmup, **kw: (_ for _ in ()).throw(AssertionError("should hit fast_launch")))
    _jf.used_global_vals = {("_SALT", 1): (123, {"_SALT": 123})}
    _jf._amda_fast_cache = {0: [(1, 64, 0, b"", (), (), "K", 0, (({"_SALT": 123}, "_SALT", 123),))]}
    _ret = _jf.run(grid=lambda meta: (1,), warmup=False)
    assert _ret == "FAST_HIT" and _seen_fast == [(1, True, True, True, 0)]
finally:
    for _k, _v in _saved_m.items():
        if _v is None: sys.modules.pop(_k, None)
        else: sys.modules[_k] = _v
"#,
            ])
            .output()
            .expect("run v34 wheel shim test");
        assert!(
            chk.status.success(),
            "v34 wheel shim test failed:\n{}",
            String::from_utf8_lossy(&chk.stderr)
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}
