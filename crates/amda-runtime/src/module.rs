//! Module loader, kernel descriptor wrapper, and kernarg buffer packing.

use crate::error::RuntimeError;
use amda_compiler::{
    inspect_module_bytes_for_target, parse_ptx, sha256, CompileTier, Compiler, ExtractedInput,
    IrKernel, IrModule, PtxModule, RegAllocSummary, TierPolicy, WARP_PACK64_SUFFIX,
};
use amda_elf::{parse_hsaco, IsaTarget, KernelMetadata};
use amda_hal::{CodeObjectId, DeviceBackend, KernelHandle};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const LAZY_PTX_KERNEL_THRESHOLD: usize = 8;

/// Resolved executable kernel inside a [`LoadedModule`].
#[derive(Debug, Clone)]
pub struct KernelFunction {
    pub name: String,
    pub handle: KernelHandle,
    pub warp_packed_handle: Option<KernelHandle>,
    pub metadata: KernelMetadata,
    pub ir_kernel: Option<Arc<IrKernel>>,
    pub tier: CompileTier,
    pub regalloc: Option<RegAllocSummary>,
}

struct LazyPtxModule {
    ptx_mod: Arc<PtxModule>,
    module_digest: [u8; 32],
    backend: Arc<dyn DeviceBackend>,
    compiler: Arc<Compiler>,
    device: usize,
    isa: IsaTarget,
    policy: TierPolicy,
    compiled_kernels: Mutex<HashMap<String, KernelFunction>>,
    code_objects: Mutex<Vec<CodeObjectId>>,
}

/// Loaded module managing its HSACO code object and resolved kernel entry points.
pub struct LoadedModule {
    pub code_object: CodeObjectId,
    pub tier: CompileTier,
    pub kernels: HashMap<String, KernelFunction>,
    lazy: Option<LazyPtxModule>,
}

impl LoadedModule {
    /// Compiles/validates `data` (HSACO, fatbin, or PTX), loads it onto `device`, and indexes kernels.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        Self::load_eager(backend, compiler, device, isa, data)
    }

    /// Loads `data` onto `device`, using on-demand per-kernel compilation when a PTX/fatbin module
    /// contains more than [`LAZY_PTX_KERNEL_THRESHOLD`] `.entry` kernels (unless `AMDA_EAGER_MODULE_COMPILE=1`).
    pub fn load_shared(
        backend: &Arc<dyn DeviceBackend>,
        compiler: &Arc<Compiler>,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        let eager_forced = std::env::var("AMDA_EAGER_MODULE_COMPILE").as_deref() == Ok("1")
            || amda_compiler::is_tile_gemm_module_request(data)
            || amda_compiler::is_flash_attn_module_request(data)
            || amda_compiler::is_q4_gemv_module_request(data);
        let prefer_native_hsaco = backend
            .devices()
            .get(device)
            .is_none_or(|d| d.backend_name != "mock-virtual-gpu");
        if !eager_forced {
            let extracted = inspect_module_bytes_for_target(data, Some(isa), prefer_native_hsaco)?;
            let maybe_ptx = match &extracted {
                ExtractedInput::RawPtx(s) => Some(*s),
                ExtractedInput::FatbinPtx(s) => Some(s.as_str()),
                ExtractedInput::Hsaco(_) | ExtractedInput::FatbinHsaco(_) => None,
            };
            if let Some(ptx_src) = maybe_ptx {
                if !compiler.has_tier1_aot_or_cached(isa, ptx_src.as_bytes()) {
                    let ptx_mod = parse_ptx(ptx_src)?;
                    if ptx_mod.kernels.len() > LAZY_PTX_KERNEL_THRESHOLD {
                        let module_digest = sha256(ptx_src.as_bytes());
                        let policy = TierPolicy::from_env();
                        let tier = match policy {
                            TierPolicy::ForceTier0 => CompileTier::Tier0Fast,
                            TierPolicy::ForceTier1 | TierPolicy::Auto => CompileTier::Tier1Optimizing,
                        };
                        return Ok(Self {
                            code_object: CodeObjectId(0),
                            tier,
                            kernels: HashMap::new(),
                            lazy: Some(LazyPtxModule {
                                ptx_mod: Arc::new(ptx_mod),
                                module_digest,
                                backend: Arc::clone(backend),
                                compiler: Arc::clone(compiler),
                                device,
                                isa,
                                policy,
                                compiled_kernels: Mutex::new(HashMap::new()),
                                code_objects: Mutex::new(Vec::new()),
                            }),
                        });
                    }
                }
            }
        }
        Self::load_eager(&**backend, compiler, device, isa, data)
    }

    fn load_eager(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        let prefer_native_hsaco = backend
            .devices()
            .get(device)
            .is_none_or(|d| d.backend_name != "mock-virtual-gpu");
        let artifact =
            compiler.compile_module_artifact_with_mode(data, isa, prefer_native_hsaco)?;
        let image = parse_hsaco(&artifact.hsaco)?;
        let ir_mod = image
            .amda_ir_payload
            .as_deref()
            .and_then(|bytes| IrModule::from_bytes(bytes).ok());

        let code_object = backend.load_code_object(device, &artifact.hsaco)?;
        let mut raw_handles = HashMap::with_capacity(image.kernels.len());
        let mut non_wp_metas = Vec::with_capacity(image.kernels.len());
        for meta in image.kernels {
            if meta.name.ends_with(WARP_PACK64_SUFFIX) {
                if let Ok((handle, resolved_meta)) = backend.get_kernel(code_object, &meta.name) {
                    raw_handles.insert(resolved_meta.name, handle);
                }
            } else {
                let (handle, resolved_meta) = backend.get_kernel(code_object, &meta.name)?;
                raw_handles.insert(resolved_meta.name.clone(), handle);
                non_wp_metas.push((handle, resolved_meta));
            }
        }

        let mut kernels = HashMap::with_capacity(non_wp_metas.len());
        for (handle, resolved_meta) in non_wp_metas {
            let wp_name = format!("{}{WARP_PACK64_SUFFIX}", resolved_meta.name);
            let warp_packed_handle = raw_handles.get(&wp_name).copied();
            let ir_kernel = ir_mod.as_ref().and_then(|m| {
                m.kernels
                    .iter()
                    .find(|k| k.name == resolved_meta.name)
                    .cloned()
                    .map(Arc::new)
            });
            let regalloc = artifact
                .regalloc
                .iter()
                .find(|r| r.kernel_name == resolved_meta.name)
                .cloned();
            kernels.insert(
                resolved_meta.name.clone(),
                KernelFunction {
                    name: resolved_meta.name.clone(),
                    handle,
                    warp_packed_handle,
                    metadata: resolved_meta,
                    ir_kernel,
                    tier: artifact.tier,
                    regalloc,
                },
            );
        }

        Ok(Self {
            code_object,
            tier: artifact.tier,
            kernels,
            lazy: None,
        })
    }

    /// Returns `true` when `name` is already materialized in memory (no lazy HSACO load required).
    pub fn is_function_compiled(&self, name: &str) -> bool {
        if self.kernels.contains_key(name) {
            return true;
        }
        self.lazy.as_ref().is_some_and(|l| {
            l.compiled_kernels
                .lock()
                .expect("lazy compiled_kernels lock")
                .contains_key(name)
        })
    }

    /// Looks up a kernel entry point by name (compiling it on demand for large template modules).
    pub fn get_function(&self, name: &str) -> Result<KernelFunction, RuntimeError> {
        if let Some(kf) = self.kernels.get(name) {
            return Ok(kf.clone());
        }
        let Some(lazy) = &self.lazy else {
            return Err(RuntimeError::KernelNotFound(name.to_owned()));
        };
        if let Some(existing) = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock")
            .get(name)
            .cloned()
        {
            return Ok(existing);
        }
        if !lazy.ptx_mod.kernels.iter().any(|k| k.name == name) {
            return Err(RuntimeError::KernelNotFound(name.to_owned()));
        }

        let artifact = lazy.compiler.compile_ptx_single_kernel(
            &lazy.ptx_mod,
            &lazy.module_digest,
            name,
            lazy.isa,
            lazy.policy,
        )?;
        let code_object = lazy.backend.load_code_object(lazy.device, &artifact.hsaco)?;
        let (handle, resolved_meta) = match lazy.backend.get_kernel(code_object, name) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = lazy.backend.unload_code_object(code_object);
                return Err(e.into());
            }
        };
        let ir_kernel = artifact
            .ir
            .kernels
            .iter()
            .find(|k| k.name == resolved_meta.name)
            .cloned()
            .map(Arc::new);
        let regalloc = artifact
            .regalloc
            .iter()
            .find(|r| r.kernel_name == resolved_meta.name)
            .cloned();
        let wp_name = format!("{name}{WARP_PACK64_SUFFIX}");
        let warp_packed_handle = lazy
            .backend
            .get_kernel(code_object, &wp_name)
            .ok()
            .map(|(h, _)| h);
        let kf = KernelFunction {
            name: resolved_meta.name.clone(),
            handle,
            warp_packed_handle,
            metadata: resolved_meta,
            ir_kernel,
            tier: artifact.tier,
            regalloc,
        };

        let mut ck_guard = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock");
        if let Some(raced) = ck_guard.get(name).cloned() {
            drop(ck_guard);
            let _ = lazy.backend.unload_code_object(code_object);
            return Ok(raced);
        }
        ck_guard.insert(name.to_owned(), kf.clone());
        drop(ck_guard);
        lazy.code_objects
            .lock()
            .expect("lazy code_objects lock")
            .push(code_object);
        Ok(kf)
    }

    pub(crate) fn lazy_kernel_count(&self) -> Option<usize> {
        self.lazy.as_ref().map(|l| l.ptx_mod.kernels.len())
    }

    pub(crate) fn drain_lazy_resources(&self) -> (Vec<KernelHandle>, Vec<CodeObjectId>) {
        let Some(lazy) = &self.lazy else {
            return (Vec::new(), Vec::new());
        };
        let handles = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock")
            .drain()
            .map(|(_, kf)| kf.handle)
            .collect();
        let objs = lazy
            .code_objects
            .lock()
            .expect("lazy code_objects lock")
            .drain(..)
            .collect();
        (handles, objs)
    }
}

/// Packs ordered argument byte slices into an AMDGPU `kernarg` segment buffer
/// matching `meta.args` offsets and `meta.kernarg_segment_size`.
pub fn pack_kernargs(meta: &KernelMetadata, arg_slices: &[&[u8]]) -> Result<Vec<u8>, RuntimeError> {
    if arg_slices.len() < meta.args.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "kernel '{}' expects {} arguments, got {}",
            meta.name,
            meta.args.len(),
            arg_slices.len()
        )));
    }

    let mut buf = vec![0u8; meta.kernarg_segment_size as usize];
    for (arg_meta, bytes) in meta.args.iter().zip(arg_slices.iter()) {
        let start = arg_meta.offset as usize;
        let size = arg_meta.size as usize;
        let end = start + size;
        if end > buf.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "kernel '{}' argument '{}' exceeds kernarg segment size",
                meta.name, arg_meta.name
            )));
        }
        let copy_len = bytes.len().min(size);
        buf[start..start + copy_len].copy_from_slice(&bytes[..copy_len]);
    }
    Ok(buf)
}
