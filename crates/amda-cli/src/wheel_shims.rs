//! Clean-room Python `.pth` op-shim generator and SASS-only PyPI wheel scanner for `amda python-setup`
//! (`docs/M11_PLAN.md` §5, Issue #163).
//!
//! Scans `site-packages` for the 3 open-source PyPI inference wheels whose maintainers strip `+PTX`
//! strictly to stay under PyPI's 100 MB upload limit (`flash-attn`, `vllm._C`, `bitsandbytes`),
//! and installs an opt-outable (`AMDA_DISABLE_PYTHON_OP_SHIMS=1`) `amda_wheel_shims.py` +
//! `amda_wheel_shims.pth` hook that routes their ~10 public ops straight to `libamda_cublas`.

use amda_compiler::{scan_fatbin_stream, FatbinScanSummary};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const WHEEL_SHIM_MODULE_FILENAME: &str = "amda_wheel_shims.py";
pub const WHEEL_SHIM_PTH_FILENAME: &str = "amda_wheel_shims.pth";
const WHEEL_SHIM_PTH_CONTENTS: &str = "import amda_wheel_shims as _amda_ws; _amda_ws.install()\n";

static SHIM_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Which of the 3 stripped-PTX PyPI wheel families a native `.so` belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WheelShimFamily {
    FlashAttn,
    VllmC,
    BitsAndBytes,
}

impl WheelShimFamily {
    pub const fn label(self) -> &'static str {
        match self {
            Self::FlashAttn => "flash-attn",
            Self::VllmC => "vllm._C",
            Self::BitsAndBytes => "bitsandbytes",
        }
    }

    pub const fn routed_ops_summary(self) -> &'static str {
        match self {
            Self::FlashAttn => "fwd, varlen_fwd, fwd_kvcache",
            Self::VllmC => {
                "rms_norm, fused_add_rms_norm, rotary_embedding, silu_and_mul, reshape_and_cache_flash"
            }
            Self::BitsAndBytes => "igemmlt, dequantize_blockwise (nf4/fp4/int8), get_col_row_stats",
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
        out.push((family, p));
    }
}

fn is_flash_attn_so(name: &str) -> bool {
    name.starts_with("flash_attn_2_cuda") && name.contains(".so")
}

fn is_vllm_c_so(name: &str) -> bool {
    name.starts_with("_C") && name.contains(".so")
}

fn is_bitsandbytes_cuda_so(name: &str) -> bool {
    name.starts_with("libbitsandbytes_cuda") && name.contains(".so")
}

/// Scans `site_packages_dir` for `flash-attn`, `vllm._C`, and `bitsandbytes` extension `.so` files
/// and inspects their `0xBA55ED50` fatbin PTX vs. SASS `cubin` coverage.
pub fn detect_wheel_extensions(
    site_packages_dir: &Path,
) -> Result<Vec<DetectedWheelExtension>, String> {
    let mut candidates = Vec::new();
    collect_matching_files(
        site_packages_dir,
        WheelShimFamily::FlashAttn,
        is_flash_attn_so,
        &mut candidates,
    );
    collect_matching_files(
        &site_packages_dir.join("flash_attn"),
        WheelShimFamily::FlashAttn,
        is_flash_attn_so,
        &mut candidates,
    );
    collect_matching_files(
        &site_packages_dir.join("vllm"),
        WheelShimFamily::VllmC,
        is_vllm_c_so,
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
/// `amda_lib_dir` as its default `libamda_cublas` lookup directory.
pub fn render_wheel_shims_py(amda_lib_dir: &Path) -> String {
    let escaped_lib = escape_python_str(&amda_lib_dir.to_string_lossy());
    format!(
        "# Auto-generated by `amda python-setup` (Apache-2.0 clean-room PyPI wheel op shims).\n\
         # Set AMDA_DISABLE_PYTHON_OP_SHIMS=1 to bypass all hooks at runtime.\n\
         DEFAULT_AMDA_LIB_DIR = \"{escaped_lib}\"\n\
         {WHEEL_SHIMS_PY_BODY}"
    )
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
/// `amda_wheel_shims.pth` unless `no_op_shims`, `AMDA_DISABLE_PYTHON_OP_SHIMS=1`, or `dry_run` is active.
pub fn install_python_wheel_op_shims(
    site_packages_dir: &Path,
    amda_lib_dir: &Path,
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
        let py_src = render_wheel_shims_py(amda_lib_dir);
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

_BNB_8BIT = 0
_BNB_NF4 = 1
_BNB_FP4 = 2


def _trace(msg):
    if os.environ.get("AMDA_TRACE_WHEEL_SHIMS") == "1":
        sys.stderr.write(f"[amda_wheel_shims] {msg}\n")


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

    lib.amdaBnbDequantizeBlockwise.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.amdaBnbDequantizeBlockwise.restype = ci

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
            or (
                torch.is_grad_enabled()
                and (query.requires_grad or key.requires_grad or value.requires_grad)
            )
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
        # PyTorch SDPA causal uses top-left alignment; amdaFlashAttention* uses bottom-right (q_off = skv - sq).
        # They coincide iff sq == skv.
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
            or d > 128
            or nhq <= 0
            or nhkv <= 0
            or (nhq % nhkv) != 0
            or (nhq != nhkv and not enable_gqa)
            or (is_causal and sq != skv)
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

        lib = get_amda_cublas_lib()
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
# 1. vllm._C (`torch.ops._C`) clean-room operators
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


def vllm_silu_and_mul(out, inp):
    import torch
    inp = _ensure_last_dim_contiguous(inp)
    d = out.shape[-1]
    num_tokens = out.numel() // d
    in_rs = inp.stride(-2) if inp.ndim >= 2 and num_tokens > 1 else 2 * d
    out_rs = out.stride(-2) if out.ndim >= 2 and num_tokens > 1 else d
    dt = _torch_dtype_code(torch, inp.dtype)
    rc = get_amda_cublas_lib().amdaVllmSiluAndMul(
        _ptr(out), _ptr(inp), int(num_tokens), int(d), int(in_rs), int(out_rs),
        int(dt), _stream_ptr(torch, inp),
    )
    _check_status(rc, "vllm.silu_and_mul")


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
# 2. flash-attn (`flash_attn_2_cuda`) clean-room operators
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
    # Support both flash-attn 2.5 (19 args) and 2.6+ (21 args with leftpad_k & block_table).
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
        rot_dim = cos_Sin.shape[-1]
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


# ============================================================================
# Post-import patching & synthetic fallback loader
# ============================================================================

def _patch_flash_attn_2_cuda(mod):
    mod.fwd = flash_attn_fwd
    mod.varlen_fwd = flash_attn_varlen_fwd
    mod.fwd_kvcache = flash_attn_fwd_kvcache
    mod.__amda_shimmed__ = True
    _trace("patched flash_attn_2_cuda.{fwd, varlen_fwd, fwd_kvcache}")
    return mod


class _OpPacketWrapper:
    def __init__(self, fn, name):
        self._fn = fn
        self.default = fn
        self.__name__ = name

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


def _install_vllm_torch_ops():
    try:
        import torch
    except ImportError:
        return
    ops_ns = getattr(torch.ops, "_C", None)
    if ops_ns is None:
        return
    table = {
        "rms_norm": vllm_rms_norm,
        "fused_add_rms_norm": vllm_fused_add_rms_norm,
        "rotary_embedding": vllm_rotary_embedding,
        "silu_and_mul": vllm_silu_and_mul,
        "reshape_and_cache_flash": vllm_reshape_and_cache_flash,
    }
    for op_name, fn in table.items():
        try:
            setattr(ops_ns, op_name, _OpPacketWrapper(fn, op_name))
        except Exception:
            pass
    _trace("installed torch.ops._C clean-room op shims")


def _patch_vllm_custom_ops(mod):
    _install_vllm_torch_ops()
    for attr, fn in (
        ("rms_norm", vllm_rms_norm),
        ("fused_add_rms_norm", vllm_fused_add_rms_norm),
        ("rotary_embedding", vllm_rotary_embedding),
        ("silu_and_mul", vllm_silu_and_mul),
        ("reshape_and_cache_flash", vllm_reshape_and_cache_flash),
    ):
        if hasattr(mod, attr):
            setattr(mod, attr, fn)
    mod.__amda_shimmed__ = True
    _trace("patched vllm._custom_ops")
    return mod


def _patch_bitsandbytes_cext(mod):
    try:
        amda_lib = get_amda_cublas_lib()
    except Exception:
        return mod
    target = getattr(mod, "lib", None)
    if target is not None:
        for sym in (
            "cdequantize_blockwise_fp16",
            "cdequantize_blockwise_fp16_nf4",
            "cdequantize_blockwise_fp16_fp4",
            "cdequantize_blockwise_bf16",
            "cdequantize_blockwise_bf16_nf4",
            "cdequantize_blockwise_bf16_fp4",
            "cdequantize_blockwise_fp32",
            "cdequantize_blockwise_fp32_nf4",
            "cdequantize_blockwise_fp32_fp4",
            "cget_col_row_stats",
            "cdequant_mm_int32_fp16",
        ):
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
    _trace("patched bitsandbytes.cextension C-ABI symbols")
    return mod


def _patch_bitsandbytes_functional(mod):
    mod.dequantize_blockwise = bnb_dequantize_blockwise
    mod.dequantize_4bit = bnb_dequantize_4bit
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
    _trace("patched bitsandbytes.functional.{dequantize_blockwise, dequantize_4bit, igemmlt}")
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
        if fullname == "flash_attn_2_cuda" and os.environ.get("AMDA_DISABLE_FLASH_ATTN_SHIM") != "1":
            hook = _patch_flash_attn_2_cuda
            fallback = True
        elif fullname == "vllm._C" and os.environ.get("AMDA_DISABLE_VLLM_C_SHIM") != "1":
            hook = lambda mod: _install_vllm_torch_ops()
            fallback = True
        elif fullname == "vllm._custom_ops" and os.environ.get("AMDA_DISABLE_VLLM_C_SHIM") != "1":
            hook = _patch_vllm_custom_ops
        elif fullname == "bitsandbytes.cextension" and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
            hook = _patch_bitsandbytes_cext
        elif fullname == "bitsandbytes.functional" and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
            hook = _patch_bitsandbytes_functional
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
            fb = (lambda name: types.ModuleType(name)) if fallback else None
            orig_spec.loader = _WrappingLoader(orig_spec.loader, hook, fb)
            return orig_spec

        if fallback:
            loader = _WrappingLoader(None, hook, lambda name: types.ModuleType(name))
            return importlib.machinery.ModuleSpec(fullname, loader)
        return None


def install():
    global _INSTALLED
    if _INSTALLED:
        return False
    if os.environ.get("AMDA_DISABLE_PYTHON_OP_SHIMS") == "1":
        return False
    _INSTALLED = True

    sys.meta_path.insert(0, _AmdaWheelMetaFinder())

    # Also patch any target modules that were already imported prior to `install()`.
    if "flash_attn_2_cuda" in sys.modules and os.environ.get("AMDA_DISABLE_FLASH_ATTN_SHIM") != "1":
        _patch_flash_attn_2_cuda(sys.modules["flash_attn_2_cuda"])
    if "vllm._C" in sys.modules and os.environ.get("AMDA_DISABLE_VLLM_C_SHIM") != "1":
        _install_vllm_torch_ops()
    if "vllm._custom_ops" in sys.modules and os.environ.get("AMDA_DISABLE_VLLM_C_SHIM") != "1":
        _patch_vllm_custom_ops(sys.modules["vllm._custom_ops"])
    if "bitsandbytes.cextension" in sys.modules and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
        _patch_bitsandbytes_cext(sys.modules["bitsandbytes.cextension"])
    if "bitsandbytes.functional" in sys.modules and os.environ.get("AMDA_DISABLE_BITSANDBYTES_SHIM") != "1":
        _patch_bitsandbytes_functional(sys.modules["bitsandbytes.functional"])
    if "torch.nn.functional" in sys.modules and os.environ.get("AMDA_DISABLE_SDPA_SHIM") != "1":
        _patch_torch_nn_functional(sys.modules["torch.nn.functional"])
    return True
"#;
