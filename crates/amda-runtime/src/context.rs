//! Core AMDA Runtime and Context managing devices, memory, modules, streams, and graphs.

use crate::error::RuntimeError;
use crate::graph::{
    decode_ggml_rms_norm_f32_w64_eager, rms_norm_2d_trace_enabled, rms_norm_w64_grid_eligible,
    CapturedAllocsGuard, ExecutableGraph, ExecutionGraph, PromotedKernelMap,
};
use crate::launch::{
    alloc_kernarg_ring, async_launch_enabled, compute_dtod_min_bytes, KernargRing,
    DTOD_BLOCK_THREADS, DTOD_BYTE_KERNEL_PTX, DTOD_KERNEL_NAME, DTOD_KERNEL_PTX, DTOD_MAX_BLOCKS,
    DTOD_U32_KERNEL_NAME, DTOD_U8_KERNEL_NAME, HTOD_RING_BYTES, KERNARG_RING_BYTES,
    MEMSET_D32_KERNEL_NAME, MEMSET_D8_KERNEL_NAME, memset_d32_blocks,
};
use crate::memory::{MemoryPool, MemoryStats, VmmAccessProt, VmmRegistry, VMM_GRANULARITY};
use crate::module::{
    pack_kernargs, pack_kernargs_into, FattnNativeTable, KernelFunction, LoadedModule,
    MmqNativeTable, MmvqNativeTable,
};
use crate::profile::{
    gpu_profile_enabled, record_kernel_profile_sample, ProfileKey, PROFILE_RING_CAP,
};
#[cfg(test)]
use crate::profile::GpuProfilerState;
use crate::stream::{
    acquire_pooled_signal, release_pooled_signal, Event, RetiredSignal, Stream,
};
use crate::trace::{
    format_hex_preview, profile_enabled, profile_now_us, record_profile_event, trace_enabled,
    trace_log,
};
use amda_compiler::{
    decode_ggml_bf16_gemv_launch, decode_ggml_concat_non_cont_u32_launch,
    decode_ggml_concat_non_cont_u32_t0_launch, decode_ggml_cvt_v4_launch,
    decode_ggml_dequant_f16_launch, decode_ggml_dsv4_hc_post_launch, decode_ggml_dsv4_hc_pre_launch,
    decode_ggml_fattn_combine_ptrs, decode_ggml_fattn_stream_k_fixup_ptrs,
    decode_ggml_fattn_tile_launch, decode_ggml_gdn_launch, decode_ggml_gdn_mma_launch,
    decode_ggml_mm_ids_helper_launch, decode_ggml_mmq_few_launch_for_target,
    decode_ggml_mmq_fixup_ptrs, decode_ggml_mmq_launch_for_target, decode_ggml_mmvq_launch,
    decode_ggml_quantize_mmq_launch, decode_ggml_ssm_conv_state_launch,
    decode_ggml_topk_moe_launch, fingerprint_ggml_quantize_q8_1,
    mmq_matrix_supported, pack_ggml_quantize_q8_1_f32_kernargs, patch_ggml_fattn_dst_ptr,
    promote_threshold_from_env, tile_mfma_supported, tile_wmma_supported, CompileTier, Compiler,
    DecodedGgmlFattnLaunch, IrKernel, IrModule, MmqTileVariant, GGML_QUANTIZE_Q8_1_F32_THREADS,
    TC2_SUFFIX, TC4_SUFFIX, WARP_PACK64_SUFFIX, WG256_SUFFIX,
};
use amda_elf::KernelMetadata;
use amda_hal::{
    encode_aql_header, try_open_kfd_backend, AqlPacketType, CodeObjectId, DeviceBackend,
    DeviceInfo, FenceScope, HalError, KernelDispatchPacket, KernelHandle, MockBackend, QueueId,
    SignalId,
};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const CONTEXT_MEMSET_CHUNK_BYTES: usize = 1024 * 1024;

type SpecializedKernelMap = HashMap<(KernelHandle, [u32; 3]), Arc<PromotedKernel>>;

#[derive(Debug, Clone)]
struct PromotedKernel {
    handle: KernelHandle,
    warp_packed_handle: Option<KernelHandle>,
    warp_packed_lds_bytes: u32,
    wg256_handle: Option<KernelHandle>,
    wg256_meta: Option<KernelMetadata>,
    tc2_handle: Option<KernelHandle>,
    tc2_meta: Option<KernelMetadata>,
    tc4_handle: Option<KernelHandle>,
    tc4_meta: Option<KernelMetadata>,
    metadata: KernelMetadata,
    code_object: CodeObjectId,
}

/// Cumulative tiered JIT compilation, hot-promotion, and Wave64 warp-packing counters for a [`Context`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TierStats {
    pub tier0_compiles: u64,
    pub tier1_compiles: u64,
    pub hot_promotions: u64,
    pub total_launches: u64,
    pub warp_packed_launches: u64,
}

/// Top-level AMDA runtime owning the selected HAL backend and compiler driver.
pub struct Runtime {
    backend: Arc<dyn DeviceBackend>,
    compiler: Arc<Compiler>,
}

impl Runtime {
    /// Initializes the AMDA runtime according to `AMDA_BACKEND` (`auto`, `kfd`, or `mock`).
    pub fn new() -> Result<Self, RuntimeError> {
        let mode = std::env::var("AMDA_BACKEND")
            .unwrap_or_else(|_| "auto".to_owned())
            .to_ascii_lowercase();

        let backend: Arc<dyn DeviceBackend> = match mode.as_str() {
            "kfd" => Arc::from(try_open_kfd_backend()?),
            "mock" => Arc::new(MockBackend::from_env()),
            _ => match try_open_kfd_backend() {
                Ok(b) => Arc::from(b),
                Err(_) => Arc::new(MockBackend::from_env()),
            },
        };

        let is_kfd = backend
            .devices()
            .first()
            .is_some_and(|d| d.backend_name == "kfd");
        let compiler = match std::env::var_os("AMDA_CACHE_DIR") {
            Some(val) if val.is_empty() || val == "0" || val == "off" || val == "none" => {
                Compiler::with_cache_dir(None)
            }
            Some(val) => Compiler::with_cache_dir(Some(std::path::PathBuf::from(val))),
            None if is_kfd
                && std::env::var("AMDA_DISABLE_DISK_CACHE").as_deref() != Ok("1") =>
            {
                let default_dir = std::env::var_os("XDG_CACHE_HOME")
                    .filter(|v| !v.is_empty())
                    .map(|p| std::path::PathBuf::from(p).join("amda"))
                    .or_else(|| {
                        std::env::var_os("HOME")
                            .filter(|v| !v.is_empty())
                            .map(|h| std::path::PathBuf::from(h).join(".cache").join("amda"))
                    });
                Compiler::with_cache_dir(default_dir)
            }
            None => Compiler::new(),
        };

        Ok(Self::with_backend_and_compiler(backend, compiler))
    }

    /// Creates a runtime explicitly backed by `backend`.
    pub fn with_backend(backend: Arc<dyn DeviceBackend>) -> Self {
        Self::with_backend_and_compiler(backend, Compiler::new())
    }

    fn with_backend_and_compiler(backend: Arc<dyn DeviceBackend>, compiler: Compiler) -> Self {
        let devices = backend.devices();
        let compiler = if !devices.is_empty()
            && devices.iter().all(|d| d.backend_name == "mock-virtual-gpu")
        {
            compiler.with_ir_only_fallback()
        } else {
            compiler
        };

        Self {
            backend,
            compiler: Arc::new(compiler),
        }
    }

    /// Returns all discovered GPU devices.
    pub fn devices(&self) -> &[DeviceInfo] {
        self.backend.devices()
    }

    /// Returns a reference to the underlying HAL backend.
    pub fn backend(&self) -> &Arc<dyn DeviceBackend> {
        &self.backend
    }

    /// Returns a reference to the compiler driver.
    pub fn compiler(&self) -> &Arc<Compiler> {
        &self.compiler
    }

    /// Queries whether `device` can directly access peer VRAM on `peer_device`.
    pub fn can_access_peer(&self, device: usize, peer_device: usize) -> Result<bool, RuntimeError> {
        Ok(self.backend.can_access_peer(device, peer_device)?)
    }

    /// Enables direct peer GPUVM access from `device` to `peer_device`.
    pub fn enable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), RuntimeError> {
        Ok(self.backend.enable_peer_access(device, peer_device)?)
    }

    /// Disables direct peer GPUVM access from `device` to `peer_device`.
    pub fn disable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), RuntimeError> {
        Ok(self.backend.disable_peer_access(device, peer_device)?)
    }

    /// Copies `len` bytes from `src` on `src_device` to `dst` on `dst_device`.
    pub fn copy_peer(
        &self,
        dst_device: usize,
        dst: u64,
        src_device: usize,
        src: u64,
        len: usize,
    ) -> Result<(), RuntimeError> {
        let prof_ts = profile_enabled().then(|| (profile_now_us(), Instant::now()));
        self.backend
            .copy_peer(dst_device, dst, src_device, src, len)?;
        if let Some((start_us, t0)) = prof_ts {
            record_profile_event(
                "p2p",
                "cudaMemcpyPeer",
                dst_device,
                start_us,
                t0.elapsed().as_nanos() as f64 / 1_000.0,
                false,
                &format!("src_dev={src_device} dst_dev={dst_device} bytes={len}"),
            );
        }
        Ok(())
    }

    /// Returns `(from_dev, to_dev, link_kind, max_bandwidth_gbps)` interconnect edges discovered by the backend.
    pub fn peer_interconnect_summary(&self) -> Vec<(usize, usize, &'static str, u32)> {
        self.backend.peer_interconnect_summary()
    }

    /// Creates an execution context bound to `device_index`.
    pub fn create_context(&self, device_index: usize) -> Result<Arc<Context>, RuntimeError> {
        let info = self
            .backend
            .devices()
            .get(device_index)
            .cloned()
            .ok_or(amda_hal::HalError::DeviceNotFound(device_index))?;
        // On KFD, pre-allocate the async kernarg ring and a warm signal pool (initializing the KFD
        // signal event page) BEFORE creating the hardware AQL queue so host-side `MAP_FIXED` BO
        // mappings complete before any active queue is registered with `amdkfd`.
        let (initial_ring, initial_signals) = if info.backend_name == "kfd" {
            let ring = alloc_kernarg_ring(&*self.backend, device_index)
                .ok()
                .map(|base| KernargRing::new(base, KERNARG_RING_BYTES));
            let mut sigs = Vec::with_capacity(16);
            for _ in 0..16 {
                match self.backend.create_signal(0) {
                    Ok(sig) => sigs.push(sig),
                    Err(_) => break,
                }
            }
            (ring, sigs)
        } else {
            (None, Vec::new())
        };
        let default_queue = self.backend.create_queue(device_index, 4096)?;
        let memory = Arc::new(MemoryPool::new());
        if info.backend_name == "kfd" {
            let mut warm_ptrs = Vec::with_capacity(10);
            for sz in [
                64 * 1024,
                128 * 1024,
                256 * 1024,
                512 * 1024,
                1024 * 1024,
            ] {
                for _ in 0..2 {
                    if let Ok(p) = memory.alloc(&*self.backend, device_index, sz, 4096) {
                        warm_ptrs.push(p);
                    }
                }
            }
            for p in warm_ptrs {
                let _ = memory.free(&*self.backend, device_index, p);
            }
        }
        let has_external_llvm =
            info.backend_name != "mock-virtual-gpu" && amda_compiler::tier1_has_external_llvm();
        Ok(Arc::new(Context {
            device_index,
            device_info: info,
            backend: Arc::clone(&self.backend),
            compiler: Arc::clone(&self.compiler),
            memory,
            vmm: VmmRegistry::new(),
            default_queue,
            free_queues: Mutex::new(Vec::new()),
            non_blocking_queues: Mutex::new(HashSet::new()),
            dirty_queues: Arc::new(Mutex::new(HashSet::new())),
            graph_aux_channel: Arc::new(Mutex::new(crate::graph::GraphAuxChannel::new(
                device_index,
            ))),
            signal_pool: Arc::new(Mutex::new(initial_signals)),
            retired_signals: Mutex::new(Vec::new()),
            kernel_tiers: Mutex::new(HashMap::new()),
            promoted_kernels: Mutex::new(HashMap::new()),
            has_promoted_kernels: AtomicBool::new(false),
            specialized_kernels: Mutex::new(HashMap::new()),
            has_specialized_kernels: AtomicBool::new(false),
            blockdim_observations: Mutex::new(HashMap::new()),
            has_external_llvm,
            promote_threshold: AtomicU64::new(promote_threshold_from_env()),
            tier_stats: Mutex::new(TierStats::default()),
            total_launches: AtomicU64::new(0),
            warp_packed_launches: AtomicU64::new(0),
            kernarg_ring: Mutex::new(initial_ring),
            internal_module: Mutex::new(None),
            internal_byte_module: Mutex::new(None),
            mmvq_table: Mutex::new(None),
            force_mmvq_fastpath: AtomicBool::new(false),
            mmq_table: Mutex::new(None),
            force_mmq_fastpath: AtomicBool::new(false),
            elided_mmq_fixups: Mutex::new(HashSet::new()),
            elided_fattn_fixups: Mutex::new(HashSet::new()),
            direct_fixups: Default::default(),
            prefill: Default::default(),
            softmax_w64_table: OnceLock::new(),
            lds_spill: Default::default(),
            fattn_table: Mutex::new(None),
            pending_fattn_combines: Mutex::new(HashMap::new()),
            userptr_mappings: Mutex::new(HashMap::new()),
            userptr_count: AtomicUsize::new(0),
            dtoh_staging: Mutex::new(None),
            htod_ring: Mutex::new(None),
            sync_launch: AtomicBool::new(!async_launch_enabled()),
            needs_sys_acquire: AtomicBool::new(false),
            profile_ring: Mutex::new(VecDeque::new()),
            #[cfg(test)]
            test_profiler: Mutex::new(None),
        }))
    }
}

/// Coherent host-mapped staging buffer (native GTT BO or `USERPTR` fallback) for compute-blit transfers.
struct DtohStagingBuf {
    host_ptr: *mut u8,
    layout: Option<std::alloc::Layout>,
    gpu_va: u64,
    size: usize,
    is_gtt_bo: bool,
}

#[cfg(target_os = "linux")]
unsafe fn alloc_isolated_host_pages(bytes: usize) -> Option<(*mut u8, Option<std::alloc::Layout>)> {
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 2;
    const MAP_ANONYMOUS: i32 = 0x20;
    extern "C" {
        fn mmap(
            addr: *mut core::ffi::c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut core::ffi::c_void;
    }
    let ptr = unsafe {
        mmap(
            core::ptr::null_mut(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ptr as isize == -1 || ptr.is_null() {
        None
    } else {
        Some((ptr.cast::<u8>(), None))
    }
}

#[cfg(not(target_os = "linux"))]
unsafe fn alloc_isolated_host_pages(bytes: usize) -> Option<(*mut u8, Option<std::alloc::Layout>)> {
    let layout = std::alloc::Layout::from_size_align(bytes, 4096).ok()?;
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        None
    } else {
        Some((ptr, Some(layout)))
    }
}

unsafe fn free_isolated_host_pages(
    host_ptr: *mut u8,
    size: usize,
    layout: Option<std::alloc::Layout>,
) {
    #[cfg(target_os = "linux")]
    {
        let _ = layout;
        extern "C" {
            fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
        }
        unsafe {
            let _ = munmap(host_ptr.cast::<core::ffi::c_void>(), size);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = size;
        if let Some(l) = layout {
            unsafe { std::alloc::dealloc(host_ptr, l) };
        }
    }
}

// SAFETY: Ownership of `host_ptr`/`layout` is guarded exclusively by `Context::dtoh_staging`.
unsafe impl Send for DtohStagingBuf {}

/// Coherent host-mapped ring buffer (native GTT BO or `USERPTR` fallback) for zero-sync small HtoD.
struct HtodStagingRing {
    host_ptr: *mut u8,
    layout: Option<std::alloc::Layout>,
    gpu_va: u64,
    size: usize,
    is_gtt_bo: bool,
    ring: KernargRing,
}

// SAFETY: Ownership of `host_ptr`/`layout` and `ring` is guarded exclusively by `Context::htod_ring`.
unsafe impl Send for HtodStagingRing {}

const DTOH_COMPUTE_MIN_BYTES: usize = 64 * 1024;
const DTOH_STAGING_BYTES: usize = 8 << 20;
const HTOD_STAGED_MAX_BYTES: usize = 256 * 1024;
const CU_STREAM_NON_BLOCKING: u32 = 0x01;
const MAX_POOLED_QUEUES: usize = 8;

/// Device-bound GPU execution context (analogous to `CUcontext`).
pub struct Context {
    device_index: usize,
    device_info: DeviceInfo,
    backend: Arc<dyn DeviceBackend>,
    compiler: Arc<Compiler>,
    memory: Arc<MemoryPool>,
    vmm: VmmRegistry,
    default_queue: QueueId,
    /// Recycled non-default hardware queues kept alive across transient `create_stream`/`destroy_stream`.
    free_queues: Mutex<Vec<QueueId>>,
    /// Queues created with `CU_STREAM_NON_BLOCKING` (`flags & 0x01 != 0`); skipped by implicit cross-stream flushes.
    non_blocking_queues: Mutex<HashSet<QueueId>>,
    dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
    /// Shared auxiliary AQL queue and 2-slot signal bank for dual-queue fork-join graphs.
    graph_aux_channel: Arc<Mutex<crate::graph::GraphAuxChannel>>,
    signal_pool: Arc<Mutex<Vec<SignalId>>>,
    retired_signals: Mutex<Vec<RetiredSignal>>,
    kernel_tiers: Mutex<HashMap<KernelHandle, (u64, CompileTier)>>,
    promoted_kernels: Mutex<HashMap<KernelHandle, Arc<PromotedKernel>>>,
    has_promoted_kernels: AtomicBool,
    specialized_kernels: Mutex<SpecializedKernelMap>,
    has_specialized_kernels: AtomicBool,
    blockdim_observations: Mutex<HashMap<(KernelHandle, [u32; 3]), u64>>,
    has_external_llvm: bool,
    promote_threshold: AtomicU64,
    tier_stats: Mutex<TierStats>,
    total_launches: AtomicU64,
    warp_packed_launches: AtomicU64,
    /// Lazily allocated VRAM ring backing asynchronous eager-launch kernarg blocks.
    kernarg_ring: Mutex<Option<KernargRing>>,
    /// Lazily compiled internal kernels (vectorized device-to-device copy).
    internal_module: Mutex<Option<Arc<LoadedModule>>>,
    /// Lazily compiled internal byte-granular kernels (`amda_dtod_u8`, `amda_memset_d8`).
    internal_byte_module: Mutex<Option<Arc<LoadedModule>>>,
    /// Lazily loaded native Wave64/Wave32 `ggml` `mmvq` + `qkv3` table (`Some(None)` if unavailable).
    mmvq_table: Mutex<Option<Option<Arc<MmvqNativeTable>>>>,
    /// Enables native `mmvq` interception on custom test backends without mutating process env vars.
    force_mmvq_fastpath: AtomicBool,
    /// Lazily loaded native Matrix-Core `ggml` `mmq` table (`Some(None)` if unavailable).
    mmq_table: Mutex<Option<Option<Arc<MmqNativeTable>>>>,
    /// Enables native `mmq` interception on custom test backends without mutating process env vars.
    force_mmq_fastpath: AtomicBool,
    /// Pending Stream-K fixup kernels `(queue_id, dst_ptr, tmp_fixup_ptr)` already satisfied by native MMQ.
    elided_mmq_fixups: Mutex<HashSet<(QueueId, u64, u64)>>,
    /// Pending Stream-K fixup kernels `(queue_id, dst_ptr, dst_meta_ptr)` already satisfied by native FA2.
    elided_fattn_fixups: Mutex<HashSet<(QueueId, u64, u64)>>,
    /// Lazily loaded native CDNA `ggml` FlashAttention prefill table (`Some(None)` if unavailable).
    fattn_table: Mutex<Option<Option<Arc<FattnNativeTable>>>>,
    direct_fixups: Mutex<HashMap<QueueId, crate::prefill::UniformFixup>>,
    prefill: crate::prefill::Tables,
    /// Lazily loaded Wave64 softmax module for PyTorch contiguous forward softmax interception.
    softmax_w64_table: OnceLock<Option<crate::softmax_w64::SoftmaxW64NativeTable>>,
    /// VRAM backing for launches with more shared memory than LDS.
    pub(crate) lds_spill: Mutex<crate::lds_spill::LdsSpill>,
    /// Deferred split-KV `flash_attn_tile` launches `(queue_id, parts_ptr, meta_ptr)` waiting for `flash_attn_combine_results`.
    pending_fattn_combines: Mutex<HashMap<(QueueId, u64, u64), DecodedGgmlFattnLaunch>>,
    /// Active zero-copy `USERPTR` GPUVM mappings: `gpu_ptr -> (host_addr, size)`.
    userptr_mappings: Mutex<HashMap<u64, (usize, usize)>>,
    /// Lock-free count of active `USERPTR` mappings for event fence scoping.
    userptr_count: AtomicUsize,
    /// Persistent `1 MiB` coherent `USERPTR` staging buffer for compute-blit `DtoH`.
    dtoh_staging: Mutex<Option<DtohStagingBuf>>,
    /// Lazily allocated coherent host ring backing zero-sync async small pageable `HtoD`.
    htod_ring: Mutex<Option<HtodStagingRing>>,
    /// Forces the legacy blocking launch path (`AMDA_SYNC_LAUNCH=1` or [`Context::set_sync_launch`]).
    sync_launch: AtomicBool,
    /// Tracks whether host uploads or code changes require a System-scope AQL acquire fence.
    pub(crate) needs_sys_acquire: AtomicBool,
    /// Lazy ring of in-flight HSA completion signals for `AMDA_PROFILE=1` timestamp readout.
    profile_ring: Mutex<VecDeque<PendingProfileSample>>,
    /// Per-context profiler sink used in unit tests without mutating process env vars.
    #[cfg(test)]
    test_profiler: Mutex<Option<Arc<Mutex<GpuProfilerState>>>>,
}

struct PendingProfileSample {
    sig: SignalId,
    queue_id: QueueId,
    key: ProfileKey,
}

fn disable_warp_pack_env() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("AMDA_DISABLE_WARP_PACK").as_deref() == Ok("1"))
}

fn disable_blockdim_spec_env() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("AMDA_DISABLE_BLOCKDIM_SPEC").as_deref() == Ok("1"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TcCoarsenMode {
    LargeTc4,
    All,
    Disabled,
}

fn tc_coarsen_mode_env() -> TcCoarsenMode {
    static VAL: std::sync::OnceLock<TcCoarsenMode> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        if std::env::var("AMDA_DISABLE_TC_COARSEN").as_deref() == Ok("1") {
            TcCoarsenMode::Disabled
        } else if std::env::var("AMDA_ENABLE_TC_COARSEN").as_deref() == Ok("1") {
            TcCoarsenMode::All
        } else {
            TcCoarsenMode::LargeTc4
        }
    })
}

/// Computes `(factor, grid_dim, block_dim)` for a `1D block=[128,1,1]` `__amda_tc4`/`__amda_tc2`
/// `2×` thread-coarsened launch on Wave64.
pub(crate) fn resolve_tc_coarsen_launch(
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    shared_mem: u32,
    compute_units: u32,
    has_tc2: bool,
    has_tc4: bool,
    allow_small: bool,
) -> Option<(u8, [u32; 3], [u32; 3])> {
    if shared_mem != 0 || block_dim != [128, 1, 1] || grid_dim[1] != 1 || grid_dim[2] != 1 {
        return None;
    }
    let cus = compute_units.max(1);
    let tc4_min = if allow_small {
        cus.saturating_mul(4)
    } else {
        cus.saturating_mul(8).min(4096)
    };
    if has_tc4 && grid_dim[0] >= tc4_min && grid_dim[0].is_multiple_of(4) {
        return Some((4, [grid_dim[0] / 4, 1, 1], [256, 1, 1]));
    }
    if allow_small && has_tc2 && grid_dim[0] >= cus.saturating_mul(2) && grid_dim[0].is_multiple_of(2)
    {
        return Some((2, [grid_dim[0] / 2, 1, 1], [128, 1, 1]));
    }
    None
}

/// Computes `(grid_dim, block_dim, effective_shared_mem)` for a Wave64 `2×32 -> 64-lane`
/// `WARP_PACK64` launch, supporting both static LDS (`shared_mem == 0`, using `wp_lds`) and
/// dynamic `.extern .shared` (`wp_lds == 0 && 0 < shared_mem <= MAX_WARP_PACK64_SHARED_BYTES`).
pub(crate) fn resolve_warp_pack_launch(
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    shared_mem: u32,
    wp_lds: u32,
) -> Option<([u32; 3], [u32; 3], u32)> {
    if block_dim != [32, 1, 1] || grid_dim[0] < 2 || !grid_dim[0].is_multiple_of(2) {
        return None;
    }
    let eff_smem = if shared_mem == 0 {
        wp_lds
    } else if wp_lds == 0 && shared_mem <= amda_compiler::ir::MAX_WARP_PACK64_SHARED_BYTES {
        ((shared_mem + 15) & !15) * 2
    } else {
        return None;
    };
    Some((
        [grid_dim[0] / 2, grid_dim[1], grid_dim[2]],
        [64, 1, 1],
        eff_smem,
    ))
}

fn async_system_fence_env() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var_os("AMDA_ASYNC_SYSTEM_FENCE").is_some_and(|v| v == "1"))
}

fn disable_mmvq_fastpath_env() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("AMDA_DISABLE_MMVQ_FASTPATH").as_deref() == Ok("1"))
}

fn force_mmvq_fastpath_env() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("AMDA_FORCE_MMVQ_FASTPATH").as_deref() == Ok("1"))
}

fn disable_mmq_fastpath_env() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("AMDA_DISABLE_MMQ_FASTPATH").as_deref() == Ok("1"))
}

fn force_mmq_fastpath_env() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("AMDA_FORCE_MMQ_FASTPATH").as_deref() == Ok("1"))
}

fn disable_native_fattn_env() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("AMDA_DISABLE_NATIVE_FATTN").as_deref() == Ok("1"))
}

macro_rules! cached_env_eq_1 {
    ($fn_name:ident, $var:literal) => {
        fn $fn_name() -> bool {
            #[cfg(test)]
            {
                std::env::var($var).as_deref() == Ok("1")
            }
            #[cfg(not(test))]
            {
                static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *VAL.get_or_init(|| std::env::var($var).as_deref() == Ok("1"))
            }
        }
    };
}

cached_env_eq_1!(disable_compute_htod_env, "AMDA_DISABLE_COMPUTE_HTOD");
cached_env_eq_1!(disable_compute_dtoh_env, "AMDA_DISABLE_COMPUTE_DTOH");
cached_env_eq_1!(disable_async_memcpy_env, "AMDA_DISABLE_ASYNC_MEMCPY");
cached_env_eq_1!(disable_concurrent_streams_env, "AMDA_DISABLE_CONCURRENT_STREAMS");
cached_env_eq_1!(force_compute_dtod_env, "AMDA_FORCE_COMPUTE_DTOD");
cached_env_eq_1!(disable_compute_dtod_env, "AMDA_DISABLE_COMPUTE_DTOD");
cached_env_eq_1!(force_compute_memset_env, "AMDA_FORCE_COMPUTE_MEMSET");
cached_env_eq_1!(disable_compute_memset_env, "AMDA_DISABLE_COMPUTE_MEMSET");
cached_env_eq_1!(trace_fattn_env, "AMDA_TRACE_FATTN");
cached_env_eq_1!(disable_hybrid_native_env, "AMDA_DISABLE_HYBRID_NATIVE");
cached_env_eq_1!(disable_rms_norm_2d_env, "AMDA_DISABLE_RMS_NORM_2D");
cached_env_eq_1!(disable_softmax_w64_env, "AMDA_DISABLE_SOFTMAX_W64");
cached_env_eq_1!(trace_softmax_w64_env, "AMDA_TRACE_SOFTMAX_W64");
cached_env_eq_1!(disable_native_quantize_q8_1_env, "AMDA_DISABLE_NATIVE_QUANTIZE_Q8_1");
cached_env_eq_1!(disable_bf16_gemv_env, "AMDA_DISABLE_BF16_GEMV");
cached_env_eq_1!(disable_topk_moe_env, "AMDA_DISABLE_TOPK_MOE");
cached_env_eq_1!(disable_gdn_mma_env, "AMDA_DISABLE_GDN_MMA");
cached_env_eq_1!(disable_dsv4_hc_env, "AMDA_DISABLE_DSV4_HC");
cached_env_eq_1!(disable_concat_transpose_env, "AMDA_DISABLE_CONCAT_TRANSPOSE");
cached_env_eq_1!(disable_quantize_mmq_q8_1_env, "AMDA_DISABLE_QUANTIZE_MMQ_Q8_1");
cached_env_eq_1!(disable_mm_ids_helper_env, "AMDA_DISABLE_MM_IDS_HELPER");
cached_env_eq_1!(disable_ssm_conv_state_env, "AMDA_DISABLE_SSM_CONV_STATE");

impl Context {
    /// Device index this context targets.
    pub fn memory_pool(&self) -> Arc<MemoryPool> {
        Arc::clone(&self.memory)
    }

    pub fn device_index(&self) -> usize {
        self.device_index
    }

    /// Device capabilities and ISA metadata.
    pub fn device_info(&self) -> &DeviceInfo {
        &self.device_info
    }

    /// Underlying HAL backend.
    pub fn backend(&self) -> &Arc<dyn DeviceBackend> {
        &self.backend
    }

    /// Compiler instance associated with this context.
    pub fn compiler(&self) -> &Arc<Compiler> {
        &self.compiler
    }

    /// Default execution stream for this context.
    pub fn default_stream(&self) -> Stream {
        Stream {
            queue_id: self.default_queue,
            flags: 0,
        }
    }

    /// Synchronizes and clears any queues with in-flight async graph AQL dispatches.
    pub fn flush_dirty_queues(&self) -> Result<(), RuntimeError> {
        let pending: Vec<QueueId> = {
            let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
            if dq.is_empty() {
                drop(dq);
                if self.is_gpu_profiling_active() {
                    self.drain_profile_ring_wait_all();
                }
                return Ok(());
            }
            dq.drain().collect()
        };
        for (idx, qid) in pending.iter().copied().enumerate() {
            if let Err(e) = (Stream {
                queue_id: qid,
                flags: 0,
            })
            .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))
            {
                let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
                for &rem in &pending[idx..] {
                    dq.insert(rem);
                }
                return Err(e);
            }
        }
        if self.is_gpu_profiling_active() {
            self.drain_profile_ring_wait_all();
        }
        Ok(())
    }

    /// Synchronizes every dirty queue except `keep`, preserving the implicit cross-stream
    /// ordering that eager launches had when they were fully blocking, and returns whether `keep`
    /// is already present in `dirty_queues`.
    fn flush_dirty_queues_except(&self, keep: QueueId) -> Result<bool, RuntimeError> {
        let keep_dirty: bool;
        let pending: Vec<QueueId> = {
            let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
            if dq.is_empty() {
                return Ok(false);
            }
            keep_dirty = dq.contains(&keep);
            if dq.len() == 1 && keep_dirty {
                return Ok(true);
            }
            let others: Vec<QueueId> = dq.iter().copied().filter(|q| *q != keep).collect();
            for q in &others {
                dq.remove(q);
            }
            others
        };
        for (idx, qid) in pending.iter().copied().enumerate() {
            if let Err(e) = (Stream {
                queue_id: qid,
                flags: 0,
            })
            .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))
            {
                let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
                for &rem in &pending[idx..] {
                    dq.insert(rem);
                }
                return Err(e);
            }
            if self.is_gpu_profiling_active() {
                self.drain_profile_ring_for_queue(qid);
            }
        }
        Ok(keep_dirty)
    }

    /// Synchronizes only conflicting dirty queues for `target`.
    /// `CU_STREAM_NON_BLOCKING` streams never implicitly flush or get flushed by other streams;
    /// explicit ordering uses hardware `BarrierAndPacket`s via `stream_wait_event`.
    /// Lock order: `non_blocking_queues` (dropped before) -> `dirty_queues`.
    fn flush_conflicting_queues_for(&self, target: Stream) -> Result<bool, RuntimeError> {
        if disable_concurrent_streams_env() {
            return self.flush_dirty_queues_except(target.queue_id);
        }
        if (target.flags & CU_STREAM_NON_BLOCKING) != 0 {
            return Ok(self
                .dirty_queues
                .lock()
                .expect("dirty queues lock")
                .contains(&target.queue_id));
        }
        let nb_queues = self
            .non_blocking_queues
            .lock()
            .expect("non_blocking_queues lock")
            .clone();
        let keep_dirty: bool;
        let pending: Vec<QueueId> = {
            let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
            if dq.is_empty() {
                return Ok(false);
            }
            keep_dirty = dq.contains(&target.queue_id);
            let others: Vec<QueueId> = dq
                .iter()
                .copied()
                .filter(|q| *q != target.queue_id && !nb_queues.contains(q))
                .collect();
            if others.is_empty() {
                return Ok(keep_dirty);
            }
            for q in &others {
                dq.remove(q);
            }
            others
        };
        for (idx, qid) in pending.iter().copied().enumerate() {
            if let Err(e) = (Stream {
                queue_id: qid,
                flags: 0,
            })
            .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))
            {
                let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
                for &rem in &pending[idx..] {
                    dq.insert(rem);
                }
                return Err(e);
            }
            if self.is_gpu_profiling_active() {
                self.drain_profile_ring_for_queue(qid);
            }
        }
        Ok(keep_dirty)
    }

    /// Selects blocking (`true`) or asynchronous (`false`, default) eager kernel launches.
    pub fn set_sync_launch(&self, sync: bool) {
        self.sync_launch.store(sync, Ordering::Relaxed);
    }

    /// Forces native `mul_mat_vec_q` interception table loading on custom non-KFD test backends.
    pub fn set_force_mmvq_fastpath(&self, force: bool) {
        self.force_mmvq_fastpath.store(force, Ordering::Relaxed);
    }

    pub(crate) fn mmvq_native_table(&self) -> Option<Arc<MmvqNativeTable>> {
        if disable_mmvq_fastpath_env() {
            return None;
        }
        let enabled = self.device_info.backend_name == "kfd"
            || self.force_mmvq_fastpath.load(Ordering::Relaxed)
            || force_mmvq_fastpath_env();
        if !enabled {
            return None;
        }
        let mut guard = self.mmvq_table.lock().expect("mmvq table lock");
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        if self.device_info.backend_name == "kfd" {
            let _ = self.flush_dirty_queues();
        }
        let loaded = MmvqNativeTable::load(
            &*self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
        )
        .ok()
        .map(Arc::new);
        if loaded.is_some() {
            self.needs_sys_acquire.store(true, Ordering::Release);
        }
        *guard = Some(loaded.clone());
        loaded
    }

    /// Forces native Matrix-Core `mul_mat_q` interception table loading on custom non-KFD test backends.
    /// Returns `Some(99 KiB)` only when an active native fast-path on this device covers `func`
    /// (`mul_mat_q_few` via [`MmqNativeTable`] or `flash_attn_tile`/`flash_attn_ext_f16` via [`FattnNativeTable`]).
    pub fn native_max_dynamic_shared_bytes(&self, func: &KernelFunction) -> Option<usize> {
        if let Some(parsed) = func.mmq_few_symbol {
            let table = self.mmq_native_table()?;
            let variant = if parsed.has_ids {
                MmqTileVariant::FewIdT64x32Sb
            } else {
                MmqTileVariant::FewT64x32Sb
            };
            if table.kernels.contains_key(&(variant, parsed.qtype)) {
                return Some(99 * 1024);
            }
        }
        if let Some(parsed) = func.fattn_tile_symbol {
            let table = self.fattn_native_table()?;
            if table.supports_head_dim(parsed.dkq) {
                return Some(99 * 1024);
            }
        }
        None
    }

    pub fn set_force_mmq_fastpath(&self, force: bool) {
        self.force_mmq_fastpath.store(force, Ordering::Relaxed);
    }

    fn mmq_native_table(&self) -> Option<Arc<MmqNativeTable>> {
        if !mmq_matrix_supported(self.device_info.isa) || disable_mmq_fastpath_env() {
            return None;
        }
        let enabled = self.device_info.backend_name == "kfd"
            || self.force_mmq_fastpath.load(Ordering::Relaxed)
            || force_mmq_fastpath_env();
        if !enabled {
            return None;
        }
        let mut guard = self.mmq_table.lock().expect("mmq table lock");
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        if self.device_info.backend_name == "kfd" {
            let _ = self.flush_dirty_queues();
        }
        let loaded = MmqNativeTable::load(
            &*self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
        )
        .ok()
        .map(Arc::new);
        if loaded.is_some() {
            self.needs_sys_acquire.store(true, Ordering::Release);
        }
        *guard = Some(loaded.clone());
        loaded
    }

    fn fattn_native_table(&self) -> Option<Arc<FattnNativeTable>> {
        let isa = self.device_info.isa;
        if !(tile_mfma_supported(isa)
            || tile_wmma_supported(isa)
            || isa == amda_elf::IsaTarget::Gfx1030)
            || disable_native_fattn_env()
        {
            return None;
        }
        let enabled = self.device_info.backend_name == "kfd"
            || self.force_mmq_fastpath.load(Ordering::Relaxed)
            || force_mmq_fastpath_env();
        if !enabled {
            return None;
        }
        let mut guard = self.fattn_table.lock().expect("fattn table lock");
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        if self.device_info.backend_name == "kfd" {
            let _ = self.flush_dirty_queues();
        }
        let loaded = FattnNativeTable::load(
            &*self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
        )
        .ok()
        .map(Arc::new);
        if loaded.is_some() {
            self.needs_sys_acquire.store(true, Ordering::Release);
        }
        *guard = Some(loaded.clone());
        loaded
    }

    /// Returns the number of queues currently marked dirty with in-flight async graph work.
    pub fn dirty_queue_count(&self) -> usize {
        self.dirty_queues.lock().expect("dirty queues lock").len()
    }

    /// Returns the number of reusable completion signals currently cached in this context's pool.
    pub fn pooled_signal_count(&self) -> usize {
        self.signal_pool.lock().expect("signal pool lock").len()
    }

    /// Attaches `allocs` (from stream-captured `cudaMallocAsync`) to `graph` using an RAII guard
    /// bound to this context's `MemoryPool` and `dirty_queues`.
    pub fn attach_captured_allocs(&self, graph: &mut ExecutionGraph, allocs: Vec<u64>) {
        if allocs.is_empty() {
            return;
        }
        let guard = Arc::new(CapturedAllocsGuard::new(
            Arc::clone(&self.backend),
            Arc::clone(&self.memory),
            Arc::clone(&self.dirty_queues),
            Arc::clone(&self.signal_pool),
            self.device_index,
            allocs,
        ));
        graph.set_captured_allocs(guard);
    }

    /// Allocates `size` bytes of GPU VRAM using the caching slab allocator.
    pub fn alloc(&self, size: usize) -> Result<u64, RuntimeError> {
        if let Some(ptr) = self.memory.try_alloc_cached(size, 256) {
            return Ok(ptr);
        }
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        self.memory.alloc(&*self.backend, self.device_index, size, 256)
    }

    /// Frees a GPU VRAM buffer back into the slab pool (rejecting VMM reserved virtual addresses).
    pub fn free(&self, ptr: u64) -> Result<(), RuntimeError> {
        if ptr == 0 {
            return Ok(());
        }
        if self.vmm.contains_va(ptr) {
            return Err(RuntimeError::InvalidArgument(
                "cannot free a VMM reserved virtual address with cuMemFree; use cuMemAddressFree"
                    .to_owned(),
            ));
        }
        self.flush_dirty_queues()?;
        self.memory.free(&*self.backend, self.device_index, ptr)
    }

    /// Allocates coherent device memory bypassing the slab allocator, optionally mapped on all GPUs.
    pub fn alloc_coherent_vram(&self, size: usize, map_all_gpus: bool) -> Result<u64, RuntimeError> {
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        Ok(self
            .backend
            .alloc_coherent_vram(self.device_index, size, 4096, map_all_gpus)?)
    }

    /// Frees a coherent device memory buffer allocated by [`Self::alloc_coherent_vram`].
    pub fn free_coherent_vram(&self, ptr: u64) -> Result<(), RuntimeError> {
        if ptr == 0 {
            return Ok(());
        }
        self.flush_dirty_queues()?;
        Ok(self.backend.free_vram(self.device_index, ptr)?)
    }

    /// Ensures `[ptr .. ptr + len)` is mapped in all active peer GPUs' page tables.
    pub fn ensure_peer_mapped(&self, ptr: u64, len: usize) -> Result<bool, RuntimeError> {
        Ok(self
            .backend
            .ensure_peer_mapped(self.device_index, ptr, len)?)
    }

    /// Returns `true` when executing on physical `/dev/kfd` hardware.
    pub fn is_hardware_backend(&self) -> bool {
        self.backend.is_hardware_backend()
    }

    /// Returns slab memory pool statistics.
    pub fn memory_stats(&self) -> MemoryStats {
        self.memory.stats()
    }

    #[cfg(unix)]
    pub fn mark_ipc_exported(&self, ptr: u64) {
        if self.device_info.isa == amda_elf::IsaTarget::Gfx1201 {
            if let Some((base, _)) = self.memory.allocation_bounds(ptr) {
                self.memory.mark_ipc_exported(base);
            }
        }
    }

    // The first argument of the internal DtoD kernel is the destination VA.
    // A peer can read the staged input as soon as the next collective starts.
    pub(crate) fn publish_ipc_copy(&self, name: &str, args: &[u8]) -> bool {
        self.device_info.isa == amda_elf::IsaTarget::Gfx1201
            && matches!(
                name,
                DTOD_KERNEL_NAME | DTOD_U32_KERNEL_NAME | DTOD_U8_KERNEL_NAME
            )
            && args.first_chunk::<8>().is_some_and(|dst| {
                self.memory.is_ipc_exported(u64::from_le_bytes(*dst))
            })
    }

    /// Checks whether `ptr` belongs to an active device allocation in this context.
    pub fn contains_device_ptr(&self, ptr: u64) -> Option<(u64, usize)> {
        self.memory.contains_ptr(ptr)
    }

    /// Maps an existing host virtual range `[host_ptr .. host_ptr + size)` directly into GPU
    /// virtual memory (`KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` on `/dev/kfd`) and returns its GPU VA.
    pub fn register_userptr(&self, host_ptr: *mut u8, size: usize) -> Result<u64, RuntimeError> {
        if host_ptr.is_null() || size == 0 {
            return Err(RuntimeError::InvalidArgument(
                "USERPTR host pointer must be non-null and size > 0".to_owned(),
            ));
        }
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        let gpu_ptr = self
            .backend
            .register_userptr(self.device_index, host_ptr, size)?;
        {
            let mut map = self.userptr_mappings.lock().expect("userptr mappings lock");
            map.insert(gpu_ptr, (host_ptr as usize, size));
            self.userptr_count.store(map.len(), Ordering::Release);
        }
        Ok(gpu_ptr)
    }

    /// Unmaps a previously registered `USERPTR` GPU virtual address.
    pub fn unregister_userptr(&self, gpu_ptr: u64) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        let removed = {
            let mut map = self.userptr_mappings.lock().expect("userptr mappings lock");
            let removed = map.remove(&gpu_ptr);
            self.userptr_count.store(map.len(), Ordering::Release);
            removed
        };
        if removed.is_none() {
            return Err(RuntimeError::InvalidArgument(
                "unknown USERPTR mapping".to_owned(),
            ));
        }
        self.backend
            .unregister_userptr(self.device_index, gpu_ptr)?;
        Ok(())
    }

    /// Checks whether `ptr` lies inside a zero-copy `USERPTR` GPUVM mapping in this context,
    /// returning `(gpu_ptr, host_addr, remaining_size)`.
    pub fn contains_userptr(&self, ptr: u64) -> Option<(u64, usize, usize)> {
        let map = self.userptr_mappings.lock().expect("userptr mappings lock");
        for (&gpu_base, &(host_base, size)) in &*map {
            if ptr >= gpu_base && ptr < gpu_base.saturating_add(size as u64) {
                let off = (ptr - gpu_base) as usize;
                return Some((ptr, host_base + off, size - off));
            }
        }
        None
    }

    /// Returns a direct host-accessible pointer for `[gpu_ptr .. gpu_ptr + size)` when coherent.
    pub fn vram_host_ptr(&self, gpu_ptr: u64, size: usize) -> Option<*mut u8> {
        self.backend
            .vram_host_ptr(self.device_index, gpu_ptr, size)
    }

    /// Returns cumulative Tier 0/1 compilation and hot-promotion counters.
    pub fn tier_stats(&self) -> TierStats {
        let mut st = *self.tier_stats.lock().expect("tier stats lock");
        st.total_launches = self.total_launches.load(Ordering::Relaxed);
        st.warp_packed_launches = self.warp_packed_launches.load(Ordering::Relaxed);
        st
    }

    /// Overrides the launch count threshold after which a Tier 0 kernel promotes to Tier 1.
    pub fn set_promote_threshold(&self, threshold: u64) {
        self.promote_threshold
            .store(threshold.max(1), Ordering::Relaxed);
    }

    /// Returns `(launch_count, active_tier)` for `handle`, if tracked.
    pub fn kernel_tier(&self, handle: KernelHandle) -> Option<(u64, CompileTier)> {
        self.kernel_tiers
            .lock()
            .expect("kernel tiers lock")
            .get(&handle)
            .copied()
    }

    /// Returns the currently dispatched [`KernelHandle`] for `func`
    /// (its live Tier 1 handle if hot-promoted, otherwise `func.handle`).
    pub fn active_kernel_handle(&self, func: &KernelFunction) -> KernelHandle {
        self.promoted_kernels
            .lock()
            .expect("promoted kernels lock")
            .get(&func.handle)
            .map(|p| p.handle)
            .unwrap_or(func.handle)
    }

    /// Returns the currently active [`CompileTier`] for `func`.
    pub fn active_kernel_tier(&self, func: &KernelFunction) -> CompileTier {
        if self
            .promoted_kernels
            .lock()
            .expect("promoted kernels lock")
            .contains_key(&func.handle)
        {
            return CompileTier::Tier1Optimizing;
        }
        self.kernel_tiers
            .lock()
            .expect("kernel tiers lock")
            .get(&func.handle)
            .map(|&(_, tier)| tier)
            .unwrap_or(func.tier)
    }

    /// Returns the VMM registry associated with this context.
    pub fn vmm(&self) -> &VmmRegistry {
        &self.vmm
    }

    /// Returns `(base, size)` for a live device allocation or VMM reservation containing `addr`.
    pub fn address_range(&self, addr: u64) -> Option<(u64, usize)> {
        self.vmm
            .reservation_bounds(addr)
            .or_else(|| self.memory.allocation_bounds(addr))
    }

    /// Reserves `size` bytes of contiguous device-backed VMM virtual address space aligned to
    /// `align.max(65536)` so kernels and copies can directly read/write mapped subranges.
    pub fn vmm_address_reserve(&self, size: usize, align: usize) -> Result<u64, RuntimeError> {
        if size == 0 || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(RuntimeError::InvalidArgument(
                "VMM reservation size must be a non-zero multiple of 64 KiB".to_owned(),
            ));
        }
        if align != 0 && !align.is_power_of_two() {
            return Err(RuntimeError::InvalidArgument(
                "VMM reservation alignment must be a power of two".to_owned(),
            ));
        }
        let actual_align = align.max(VMM_GRANULARITY);
        // VA-only reservations may exceed VRAM (PyTorch expandable segments reserve ~1x VRAM
        // rounded up), but cap at 2x VRAM so absurd requests still fail with OOM like CUDA.
        if self.backend.is_hardware_backend()
            && (size as u64) <= self.device_info.vram_bytes.saturating_mul(2)
        {
            match self.backend.reserve_va(self.device_index, size, actual_align) {
                Ok(va) => {
                    if let Err(e) = self.vmm.register_lazy_reservation(va, size) {
                        let _ = self.backend.release_va(self.device_index, va, size);
                        return Err(e);
                    }
                    return Ok(va);
                }
                Err(HalError::UnsupportedOnOs(_)) => {}
                Err(e) => return Err(RuntimeError::Hal(e)),
            }
        }
        if (size as u64) > self.device_info.vram_bytes {
            return Err(RuntimeError::Hal(HalError::OutOfMemory(format!(
                "VMM reservation of {size} bytes exceeds device VRAM ({} bytes)",
                self.device_info.vram_bytes
            ))));
        }
        let va = self
            .memory
            .alloc(&*self.backend, self.device_index, size, actual_align)?;
        if let Err(e) = self.vmm.register_backed_reservation(va, size) {
            let _ = self.memory.free(&*self.backend, self.device_index, va);
            return Err(e);
        }
        Ok(va)
    }

    /// Frees a VMM virtual address reservation and returns its underlying device buffer.
    pub fn vmm_address_free(&self, va: u64, size: usize) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        let res = self.vmm.free_reservation(va, Some(size))?;
        if res.hw_lazy {
            self.backend
                .release_va(self.device_index, va, res.size)
                .map_err(RuntimeError::Hal)?;
        } else if res.pool_backed {
            self.memory.free(&*self.backend, self.device_index, va)?;
        }
        Ok(())
    }

    /// Creates a physical VMM allocation handle on this context's device.
    pub fn vmm_create_physical(&self, size: usize) -> Result<u64, RuntimeError> {
        if size > 0 && size.is_multiple_of(VMM_GRANULARITY) && (size as u64) > self.device_info.vram_bytes {
            return Err(RuntimeError::Hal(HalError::OutOfMemory(format!(
                "VMM physical allocation of {size} bytes exceeds device VRAM ({} bytes)",
                self.device_info.vram_bytes
            ))));
        }
        self.vmm.create_physical(size, self.device_index)
    }

    /// Releases a physical VMM allocation handle.
    pub fn vmm_release_physical(&self, handle: u64) -> Result<(), RuntimeError> {
        self.vmm.release_physical(handle)
    }

    /// Maps `[offset, offset + size)` of `handle` into reserved virtual range `[va, va + size)`,
    /// restoring any previously snapshotted physical handle data via `copy_htod`.
    pub fn vmm_map(
        &self,
        va: u64,
        size: usize,
        offset: usize,
        handle: u64,
    ) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        self.vmm.map(va, size, offset, handle)?;
        if self.vmm.is_lazy_va(va) {
            if let Err(e) = self.backend.alloc_vram_at(self.device_index, va, size) {
                let _ = self.vmm.unmap(va, size);
                return Err(RuntimeError::Hal(e));
            }
            self.vmm.record_lazy_bo(va, size);
        }
        if let Some(shadow_bytes) = self.vmm.read_shadow_slice(handle, offset, size) {
            self.backend
                .copy_htod(self.device_index, va, &shadow_bytes)?;
        }
        Ok(())
    }

    /// Unmaps `[va, va + size)` from the context's VMM registry, snapshotting live GPU data
    /// into each mapped physical handle's `shadow_data` via `copy_dtoh`.
    pub fn vmm_unmap(&self, va: u64, size: usize) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        let segments = self.vmm.unmap_returning_segments(va, size)?;
        for (seg_va, seg_size, handle, seg_offset) in segments {
            if self.vmm.should_shadow_on_unmap(handle, seg_size) {
                let mut snapshot = vec![0u8; seg_size];
                self.backend
                    .copy_dtoh(self.device_index, &mut snapshot, seg_va)?;
                self.vmm.write_shadow_slice(handle, seg_offset, &snapshot);
            }
        }
        if self.vmm.is_lazy_va(va) {
            self.release_lazy_backing(va, size)?;
        }
        Ok(())
    }

    /// Frees fixed-VA VRAM backing `[va, va + size)`, re-backing (and restoring) any surviving
    /// portion of a buffer that only partially overlaps the unmapped range.
    fn release_lazy_backing(&self, va: u64, size: usize) -> Result<(), RuntimeError> {
        let end = va.saturating_add(size as u64);
        for (bo_va, bo_size) in self.vmm.take_lazy_bos_overlapping(va, end) {
            let bo_end = bo_va.saturating_add(bo_size as u64);
            let keep: Vec<(u64, u64)> = [(bo_va, va.max(bo_va)), (end.min(bo_end), bo_end)]
                .into_iter()
                .filter(|(s, e)| e > s)
                .collect();
            let mut saved = Vec::with_capacity(keep.len());
            for &(s, e) in &keep {
                let mut buf = vec![0u8; (e - s) as usize];
                self.backend.copy_dtoh(self.device_index, &mut buf, s)?;
                saved.push((s, buf));
            }
            self.backend
                .free_vram(self.device_index, bo_va)
                .map_err(RuntimeError::Hal)?;
            for (s, buf) in saved {
                self.backend
                    .alloc_vram_at(self.device_index, s, buf.len())
                    .map_err(RuntimeError::Hal)?;
                self.backend.copy_htod(self.device_index, s, &buf)?;
                self.vmm.record_lazy_bo(s, buf.len());
            }
        }
        Ok(())
    }

    /// Sets access permissions across mapped VMM range `[va, va + size)`.
    pub fn vmm_set_access(
        &self,
        va: u64,
        size: usize,
        access: VmmAccessProt,
    ) -> Result<(), RuntimeError> {
        self.vmm.set_access(va, size, access)
    }

    /// Queries access permissions for `va` on `device`.
    pub fn vmm_get_access(&self, va: u64, device: usize) -> Result<VmmAccessProt, RuntimeError> {
        self.vmm.get_access(va, device)
    }

    /// Retains and returns the physical VMM handle backing `va`.
    pub fn vmm_retain_handle(&self, va: u64) -> Result<u64, RuntimeError> {
        self.vmm.retain_handle_at(va)
    }

    /// Exports a POSIX file descriptor (DMA-BUF) backing VMM physical handle `handle`.
    pub fn vmm_export_shareable_fd(&self, handle: u64) -> Result<i32, RuntimeError> {
        let (_dev, size) = self.vmm.physical_properties(handle)?;
        if let Some(mapped_va) = self.vmm.first_mapped_va(handle) {
            let exported = self.backend.export_dmabuf(self.device_index, mapped_va)?;
            return Ok(exported.dmabuf_fd);
        }
        // Allocate temporary physical backing synced with shadow data so unmapped handles can be exported cleanly.
        let backing_va = self.alloc(size)?;
        if let Some(shadow) = self.vmm.read_shadow_slice(handle, 0, size) {
            let _ = self.copy_htod(backing_va, &shadow);
        }
        let exported = self.backend.export_dmabuf(self.device_index, backing_va);
        let _ = self.free(backing_va);
        exported.map(|e| e.dmabuf_fd).map_err(RuntimeError::from)
    }

    /// Imports a POSIX file descriptor (DMA-BUF) as a VMM physical allocation handle.
    pub fn vmm_import_shareable_fd(&self, fd: i32, size: usize) -> Result<u64, RuntimeError> {
        let aligned = size.max(VMM_GRANULARITY).div_ceil(VMM_GRANULARITY) * VMM_GRANULARITY;
        let base_va = self
            .backend
            .import_dmabuf(self.device_index, fd, aligned, VMM_GRANULARITY)?;
        let handle = self.vmm_create_physical(aligned)?;
        let mut bytes = vec![0u8; aligned];
        if self.backend.copy_dtoh(self.device_index, &mut bytes, base_va).is_ok() {
            self.vmm.write_shadow_slice(handle, 0, &bytes);
        }
        let _ = self.backend.close_imported_dmabuf(self.device_index, base_va);
        Ok(handle)
    }

    /// Reserves a VMM virtual address range.
    pub fn vmm_reserve(&self, size: usize, align: usize) -> Result<u64, RuntimeError> {
        let aligned_size = size.max(VMM_GRANULARITY).div_ceil(VMM_GRANULARITY) * VMM_GRANULARITY;
        self.vmm_address_reserve(aligned_size, align)
    }

    /// Frees a VMM virtual address reservation.
    pub fn vmm_free(&self, va: u64) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        let res = self.vmm.free_reservation(va, None)?;
        if res.pool_backed {
            self.memory.free(&*self.backend, self.device_index, va)?;
        }
        Ok(())
    }

    /// Copies bytes from host slice to GPU buffer after synchronizing any dirty graph queues.
    pub fn copy_htod(&self, dst: u64, src: &[u8]) -> Result<(), RuntimeError> {
        self.copy_htod_on_stream(dst, src, None)
    }

    /// Copies bytes from host slice to GPU buffer on `stream`, using compute-blit out of a
    /// `USERPTR` staging buffer for large KFD transfers to bypass SR-IOV SDMA stalls.
    pub fn copy_htod_on_stream(
        &self,
        dst: u64,
        src: &[u8],
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if src.is_empty() {
            return Ok(());
        }
        let prof_ts = profile_enabled().then(|| (profile_now_us(), Instant::now()));
        let mut used_compute = false;
        if self.compute_dtoh_eligible(dst, src.len()) && !disable_compute_htod_env() {
            let mut staging_guard = self.dtoh_staging.lock().expect("dtoh staging lock");
            if let Some(staging) = self.ensure_dtoh_staging(&mut staging_guard) {
                used_compute = true;
                let target_stream = stream.unwrap_or_else(|| self.default_stream());
                let target_q = target_stream.queue_id;
                let _ = self.flush_conflicting_queues_for(target_stream)?;
                let bulk_total = src.len() & !15usize;
                let mut offset = 0usize;
                while offset < bulk_total {
                    let chunk = (bulk_total - offset).min(staging.size) & !15usize;
                    // SAFETY: `staging.host_ptr` and `src` are disjoint valid buffers; queue was
                    // synchronized on previous iteration or `flush_conflicting_queues_for`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src[offset..].as_ptr(),
                            staging.host_ptr,
                            chunk,
                        );
                    }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    self.copy_dtod_compute(dst + offset as u64, staging.gpu_va, chunk, stream)?;
                    Stream {
                        queue_id: target_q,
                        flags: 0,
                    }
                    .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))?;
                    self.dirty_queues
                        .lock()
                        .expect("dirty queues lock")
                        .remove(&target_q);
                    offset += chunk;
                }
                drop(staging_guard);
                if bulk_total < src.len() {
                    self.backend.copy_htod(
                        self.device_index,
                        dst + bulk_total as u64,
                        &src[bulk_total..],
                    )?;
                }
            }
        }
        if !used_compute {
            self.flush_dirty_queues()?;
            self.backend.copy_htod(self.device_index, dst, src)?;
        }
        if trace_enabled() {
            trace_log("runtime", &format!("htod dst={dst} bytes={}", src.len()));
        }
        // Recording an event can mark a clean queue dirty without acquiring
        // host writes. Preserve the upload dependency until kernel dispatch.
        self.needs_sys_acquire.store(true, Ordering::Release);
        if let Some((start_us, t0)) = prof_ts {
            record_profile_event(
                "memcpy",
                "cudaMemcpyHtoD",
                self.device_index,
                start_us,
                t0.elapsed().as_nanos() as f64 / 1_000.0,
                false,
                &format!("bytes={}", src.len()),
            );
        }
        Ok(())
    }

    /// Copies bytes from GPU buffer into host slice after synchronizing any dirty graph queues.
    pub fn copy_dtoh(&self, dst: &mut [u8], src: u64) -> Result<(), RuntimeError> {
        self.copy_dtoh_on_stream(dst, src, None)
    }

    fn compute_dtoh_eligible(&self, src: u64, len: usize) -> bool {
        if self.device_info.backend_name != "kfd"
            || len < DTOH_COMPUTE_MIN_BYTES
            || !src.is_multiple_of(16)
            || disable_compute_dtoh_env()
        {
            return false;
        }
        if let Some((base, size)) = self.memory.contains_ptr(src) {
            return src - base + len as u64 <= size as u64;
        }
        self.vmm.contains_va(src) && self.vmm.contains_va(src + len as u64 - 1)
    }

    fn ensure_dtoh_staging<'a>(
        &self,
        guard: &'a mut Option<DtohStagingBuf>,
    ) -> Option<&'a DtohStagingBuf> {
        if guard.is_none() {
            if let Ok(Some((gpu_va, host_ptr))) = self
                .backend
                .alloc_coherent_host_staging(self.device_index, DTOH_STAGING_BYTES)
            {
                *guard = Some(DtohStagingBuf {
                    host_ptr,
                    layout: None,
                    gpu_va,
                    size: DTOH_STAGING_BYTES,
                    is_gtt_bo: true,
                });
                return guard.as_ref();
            }
            // SAFETY: Allocates dedicated page-aligned host pages isolated from glibc heap
            // arenas on Linux so unrelated `free()`/`madvise()` never evict KFD `USERPTR`s.
            let (host_ptr, layout) = unsafe { alloc_isolated_host_pages(DTOH_STAGING_BYTES) }?;
            match self
                .backend
                .register_userptr(self.device_index, host_ptr, DTOH_STAGING_BYTES)
            {
                Ok(gpu_va) => {
                    *guard = Some(DtohStagingBuf {
                        host_ptr,
                        layout,
                        gpu_va,
                        size: DTOH_STAGING_BYTES,
                        is_gtt_bo: false,
                    });
                }
                Err(_) => {
                    // SAFETY: `host_ptr` was allocated by `alloc_isolated_host_pages`.
                    unsafe { free_isolated_host_pages(host_ptr, DTOH_STAGING_BYTES, layout) };
                    return None;
                }
            }
        }
        guard.as_ref()
    }

    /// Copies bytes from GPU buffer into host slice, using compute-blit into a coherent
    /// `USERPTR` staging buffer for large KFD transfers to bypass SR-IOV SDMA stalls.
    pub fn copy_dtoh_on_stream(
        &self,
        dst: &mut [u8],
        src: u64,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if dst.is_empty() {
            return Ok(());
        }
        let prof_ts = profile_enabled().then(|| (profile_now_us(), Instant::now()));
        let mut used_compute = false;
        if self.compute_dtoh_eligible(src, dst.len()) {
            let mut staging_guard = self.dtoh_staging.lock().expect("dtoh staging lock");
            if let Some(staging) = self.ensure_dtoh_staging(&mut staging_guard) {
                used_compute = true;
                let target_stream = stream.unwrap_or_else(|| self.default_stream());
                let target_q = target_stream.queue_id;
                let _ = self.flush_conflicting_queues_for(target_stream)?;
                let bulk_total = dst.len() & !15usize;
                let mut offset = 0usize;
                while offset < bulk_total {
                    let chunk = (bulk_total - offset).min(staging.size) & !15usize;
                    self.copy_dtod_compute(staging.gpu_va, src + offset as u64, chunk, stream)?;
                    Stream {
                        queue_id: target_q,
                        flags: 0,
                    }
                    .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))?;
                    self.dirty_queues
                        .lock()
                        .expect("dirty queues lock")
                        .remove(&target_q);
                    // SAFETY: Queue wait completed; `staging.host_ptr` and `dst` are disjoint valid buffers.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            staging.host_ptr,
                            dst[offset..].as_mut_ptr(),
                            chunk,
                        );
                    }
                    offset += chunk;
                }
                drop(staging_guard);
                if bulk_total < dst.len() {
                    self.backend.copy_dtoh(
                        self.device_index,
                        &mut dst[bulk_total..],
                        src + bulk_total as u64,
                    )?;
                }
            }
        }
        if !used_compute {
            self.flush_dirty_queues()?;
            self.backend.copy_dtoh(self.device_index, dst, src)?;
        }
        if let Some((start_us, t0)) = prof_ts {
            record_profile_event(
                "memcpy",
                "cudaMemcpyDtoH",
                self.device_index,
                start_us,
                t0.elapsed().as_nanos() as f64 / 1_000.0,
                false,
                &format!("bytes={}", dst.len()),
            );
        }
        Ok(())
    }

    /// Copies `len` bytes between two GPU buffers on the default stream.
    ///
    /// Large aligned non-overlapping copies on real hardware run as an asynchronous vectorized
    /// compute kernel across all compute units (CUDA permits device-to-device copies to return
    /// before completion); everything else synchronizes dirty queues and uses the HAL copy engine.
    pub fn copy_dtod(&self, dst: u64, src: u64, len: usize) -> Result<(), RuntimeError> {
        self.copy_dtod_on_stream(dst, src, len, None)
    }

    /// Copies `len` bytes between two GPU buffers, ordered on `stream` (or the default stream).
    pub fn copy_dtod_on_stream(
        &self,
        dst: u64,
        src: u64,
        len: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if len == 0 || dst == src {
            return Ok(());
        }
        if !disable_async_memcpy_env()
            && !disable_compute_dtod_env()
            && self.device_info.backend_name == "kfd"
            && !self.sync_launch.load(Ordering::Relaxed)
            && !profile_enabled()
            && len >= 1
            && dst.abs_diff(src) >= len as u64
            && self.device_ptr_covered(dst, len)
            && self.device_ptr_covered(src, len)
            && (stream.is_some()
                || len >= compute_dtod_min_bytes()
                || force_compute_dtod_env()
                || !self.dirty_queues.lock().expect("dirty queues lock").is_empty())
        {
            if Self::copy_needs_byte_kernel(dst, src, len) {
                if let Ok(module) = self.internal_byte_module() {
                    return self.launch_internal_copy_with_module(
                        &module, dst, src, len, stream, false,
                    );
                }
            } else {
                return self.launch_internal_copy(dst, src, len, stream, false);
            }
        }
        if self.compute_dtod_eligible(dst, src, len) {
            return self.copy_dtod_compute(dst, src, len, stream);
        }
        self.flush_dirty_queues()?;
        self.backend.copy_dtod(self.device_index, dst, src, len)?;
        Ok(())
    }

    fn device_ptr_covered(&self, ptr: u64, len: usize) -> bool {
        if len == 0 || ptr == 0 {
            return false;
        }
        if let Some((base, size)) = self.memory.contains_ptr(ptr) {
            return ptr - base + len as u64 <= size as u64;
        }
        self.vmm.contains_va(ptr) && self.vmm.contains_va(ptr + len as u64 - 1)
    }

    fn ensure_htod_ring<'a>(
        &self,
        guard: &'a mut Option<HtodStagingRing>,
    ) -> Option<&'a mut HtodStagingRing> {
        if guard.is_none() {
            if let Ok(Some((gpu_va, host_ptr))) = self
                .backend
                .alloc_coherent_host_staging(self.device_index, HTOD_RING_BYTES)
            {
                *guard = Some(HtodStagingRing {
                    host_ptr,
                    layout: None,
                    gpu_va,
                    size: HTOD_RING_BYTES,
                    is_gtt_bo: true,
                    ring: KernargRing::new(gpu_va, HTOD_RING_BYTES),
                });
                return guard.as_mut();
            }
            // SAFETY: Dedicated isolated host pages prevent glibc heap churn from evicting USERPTR.
            let (host_ptr, layout) = unsafe { alloc_isolated_host_pages(HTOD_RING_BYTES) }?;
            match self
                .backend
                .register_userptr(self.device_index, host_ptr, HTOD_RING_BYTES)
            {
                Ok(gpu_va) => {
                    *guard = Some(HtodStagingRing {
                        host_ptr,
                        layout,
                        gpu_va,
                        size: HTOD_RING_BYTES,
                        is_gtt_bo: false,
                        ring: KernargRing::new(gpu_va, HTOD_RING_BYTES),
                    });
                }
                Err(_) => {
                    // SAFETY: `host_ptr` was allocated by `alloc_isolated_host_pages`.
                    unsafe { free_isolated_host_pages(host_ptr, HTOD_RING_BYTES, layout) };
                    return None;
                }
            }
        }
        guard.as_mut()
    }

    fn copy_needs_byte_kernel(dst: u64, src: u64, len: usize) -> bool {
        !len.is_multiple_of(4) || !dst.is_multiple_of(4) || !src.is_multiple_of(4)
    }

    fn launch_internal_copy_with_module(
        &self,
        module: &LoadedModule,
        dst: u64,
        src: u64,
        len: usize,
        stream: Option<Stream>,
        force_sys_release: bool,
    ) -> Result<(), RuntimeError> {
        let (kernel, item_bytes) =
            if dst.is_multiple_of(16) && src.is_multiple_of(16) && len.is_multiple_of(16) {
                (DTOD_KERNEL_NAME, 16usize)
            } else if dst.is_multiple_of(4) && src.is_multiple_of(4) && len.is_multiple_of(4) {
                (DTOD_U32_KERNEL_NAME, 4usize)
            } else {
                (DTOD_U8_KERNEL_NAME, 1usize)
            };
        let func = module.kernels.get(kernel).ok_or_else(|| {
            RuntimeError::InvalidArgument("internal DtoD kernel missing".to_owned())
        })?;
        let items = (len / item_bytes) as u64;
        let blocks = items
            .div_ceil(u64::from(DTOD_BLOCK_THREADS))
            .clamp(1, DTOD_MAX_BLOCKS) as u32;
        let dst_b = dst.to_le_bytes();
        let src_b = src.to_le_bytes();
        let n_b = items.to_le_bytes();
        if !profile_enabled() && !self.sync_launch.load(Ordering::Relaxed) {
            let target_stream = stream.unwrap_or_else(|| self.default_stream());
            let mut ka_buf = [0u8; 64];
            let ka_len = func.metadata.kernarg_segment_size as usize;
            if ka_len <= ka_buf.len() {
                pack_kernargs_into(&func.metadata, &[&dst_b, &src_b, &n_b], &mut ka_buf[..ka_len])?;
                if !func.extra.hidden_args.is_empty() {
                    crate::module::fill_hidden_kernargs(
                        &func.extra,
                        [blocks, 1, 1],
                        [DTOD_BLOCK_THREADS, 1, 1],
                        0,
                        self.backend.aperture_bases(self.device_index),
                        &mut ka_buf[..ka_len],
                    );
                }
                let gpu_prof = self.is_gpu_profiling_active();
                if self.launch_kernel_async(
                    func,
                    func.handle,
                    &func.metadata,
                    [blocks, 1, 1],
                    [DTOD_BLOCK_THREADS, 1, 1],
                    1,
                    0,
                    target_stream,
                    &ka_buf[..ka_len],
                    gpu_prof,
                    force_sys_release,
                )? {
                    return Ok(());
                }
            }
        }
        self.launch_kernel(
            func,
            [blocks, 1, 1],
            [DTOD_BLOCK_THREADS, 1, 1],
            0,
            stream,
            &[&dst_b, &src_b, &n_b],
        )
    }

    fn launch_internal_copy(
        &self,
        dst: u64,
        src: u64,
        len: usize,
        stream: Option<Stream>,
        force_sys_release: bool,
    ) -> Result<(), RuntimeError> {
        let module = if Self::copy_needs_byte_kernel(dst, src, len) {
            self.internal_byte_module()?
        } else {
            self.internal_module()?
        };
        self.launch_internal_copy_with_module(&module, dst, src, len, stream, force_sys_release)
    }

    /// Zero-sync async pinned `DtoH` via compute blit into a registered `USERPTR` host buffer.
    /// Uses `FenceScope::System` release so host reads after stream/event sync observe fresh bytes.
    pub fn copy_dtoh_async_userptr(
        &self,
        dst_userptr_va: u64,
        src_dev: u64,
        len: usize,
        stream: Option<Stream>,
    ) -> Result<bool, RuntimeError> {
        if disable_async_memcpy_env()
            || self.device_info.backend_name != "kfd"
            || self.sync_launch.load(Ordering::Relaxed)
            || profile_enabled()
            || len == 0
            || dst_userptr_va == 0
            || dst_userptr_va.abs_diff(src_dev) < len as u64
            || !self.device_ptr_covered(src_dev, len)
        {
            return Ok(false);
        }
        if Self::copy_needs_byte_kernel(dst_userptr_va, src_dev, len) {
            let Ok(module) = self.internal_byte_module() else {
                return Ok(false);
            };
            self.launch_internal_copy_with_module(
                &module,
                dst_userptr_va,
                src_dev,
                len,
                stream,
                true,
            )?;
        } else {
            self.launch_internal_copy(dst_userptr_va, src_dev, len, stream, true)?;
        }
        Ok(true)
    }

    /// Zero-sync async pinned `HtoD` via compute blit from a registered `USERPTR` host buffer.
    pub fn copy_htod_async_userptr(
        &self,
        dst_dev: u64,
        src_userptr_va: u64,
        len: usize,
        stream: Option<Stream>,
    ) -> Result<bool, RuntimeError> {
        if disable_async_memcpy_env()
            || self.device_info.backend_name != "kfd"
            || self.sync_launch.load(Ordering::Relaxed)
            || profile_enabled()
            || len == 0
            || src_userptr_va == 0
            || src_userptr_va.abs_diff(dst_dev) < len as u64
            || !self.device_ptr_covered(dst_dev, len)
        {
            return Ok(false);
        }
        let module = if Self::copy_needs_byte_kernel(dst_dev, src_userptr_va, len) {
            let Ok(m) = self.internal_byte_module() else {
                return Ok(false);
            };
            m
        } else {
            self.internal_module()?
        };
        std::sync::atomic::fence(Ordering::Release);
        self.needs_sys_acquire.store(true, Ordering::Release);
        self.launch_internal_copy_with_module(
            &module,
            dst_dev,
            src_userptr_va,
            len,
            stream,
            false,
        )?;
        Ok(true)
    }

    /// Zero-sync async pageable small `HtoD` staged into the context's coherent host ring.
    /// Lock order is strictly `internal_module`/`internal_byte_module` (released first), then
    /// `htod_ring` -> `kernarg_ring` -> `dirty_queues`.
    pub fn copy_htod_async_staged(
        &self,
        dst_dev: u64,
        src: &[u8],
        stream: Option<Stream>,
    ) -> Result<bool, RuntimeError> {
        if disable_async_memcpy_env()
            || self.device_info.backend_name != "kfd"
            || self.sync_launch.load(Ordering::Relaxed)
            || profile_enabled()
            || src.is_empty()
            || src.len() > HTOD_STAGED_MAX_BYTES
            || !self.device_ptr_covered(dst_dev, src.len())
        {
            return Ok(false);
        }
        // Load internal copy module BEFORE acquiring `htod_ring` to keep lock ordering flat.
        // `h.ring.reserve` always returns a 64B-aligned `slot_gpu_va`.
        let module = if !src.len().is_multiple_of(4) || !dst_dev.is_multiple_of(4) {
            let Ok(m) = self.internal_byte_module() else {
                return Ok(false);
            };
            m
        } else {
            self.internal_module()?
        };
        let target_q = stream.map_or(self.default_queue, |s| s.queue_id);
        let mut guard = self.htod_ring.lock().expect("htod ring lock");
        let Some(h) = self.ensure_htod_ring(&mut guard) else {
            return Ok(false);
        };
        let Some((slot_gpu_va, _wrapped)) =
            h.ring
                .reserve(&*self.backend, &self.signal_pool, src.len(), target_q)?
        else {
            return Ok(false);
        };
        let off = (slot_gpu_va - h.gpu_va) as usize;
        debug_assert!(off + src.len() <= h.size);
        // SAFETY: `slot_gpu_va` is exclusively reserved by `h.ring.reserve` and disjoint from `src`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), h.host_ptr.add(off), src.len());
        }
        std::sync::atomic::fence(Ordering::Release);
        self.needs_sys_acquire.store(true, Ordering::Release);
        self.launch_internal_copy_with_module(&module, dst_dev, slot_gpu_va, src.len(), stream, false)?;
        Ok(true)
    }

    fn compute_dtod_eligible(&self, dst: u64, src: u64, len: usize) -> bool {
        let forced = force_compute_dtod_env();
        let disabled = disable_compute_dtod_env();
        if disabled || (!forced && self.device_info.backend_name != "kfd") {
            return false;
        }
        if len < compute_dtod_min_bytes() || len < 16 {
            return false;
        }
        if !dst.is_multiple_of(16) || !src.is_multiple_of(16) || dst.abs_diff(src) < len as u64 {
            return false;
        }
        self.device_ptr_covered(dst, len) && self.device_ptr_covered(src, len)
    }

    /// Copies `len` bytes with an internal grid-stride copy kernel.
    ///
    /// `dst` and `src` must be 16-byte aligned and non-overlapping. Any sub-word tail is moved
    /// synchronously by the HAL copy engine before the asynchronous bulk kernel is enqueued.
    pub fn copy_dtod_compute(
        &self,
        dst: u64,
        src: u64,
        len: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if !dst.is_multiple_of(16) || !src.is_multiple_of(16) || dst.abs_diff(src) < len as u64 {
            return Err(RuntimeError::InvalidArgument(
                "compute DtoD requires 16-byte aligned, non-overlapping buffers".to_owned(),
            ));
        }
        // A synchronous tail drains all dirty queues. Use the existing word
        // kernel for the whole transfer when a vector would leave words
        // behind. Tier 0 has no byte memory width, so keep the HAL path
        // for the last one to three bytes.
        let bulk = len & !3usize;
        let (kernel, item_bytes) = if bulk.is_multiple_of(16) {
            (DTOD_KERNEL_NAME, 16)
        } else {
            (DTOD_U32_KERNEL_NAME, 4)
        };
        let tail = len - bulk;
        if tail > 0 {
            self.flush_dirty_queues()?;
            self.backend.copy_dtod(
                self.device_index,
                dst + bulk as u64,
                src + bulk as u64,
                tail,
            )?;
        }
        if bulk == 0 {
            return Ok(());
        }
        let module = self.internal_module()?;
        let func = module.kernels.get(kernel).ok_or_else(|| {
            RuntimeError::InvalidArgument("internal DtoD kernel missing".to_owned())
        })?;
        let items = (bulk / item_bytes) as u64;
        let blocks = items
            .div_ceil(u64::from(DTOD_BLOCK_THREADS))
            .clamp(1, DTOD_MAX_BLOCKS) as u32;
        let dst_b = dst.to_le_bytes();
        let src_b = src.to_le_bytes();
        let n_b = items.to_le_bytes();
        self.launch_kernel(
            func,
            [blocks, 1, 1],
            [DTOD_BLOCK_THREADS, 1, 1],
            0,
            stream,
            &[&dst_b, &src_b, &n_b],
        )
    }

    fn internal_module(&self) -> Result<Arc<LoadedModule>, RuntimeError> {
        let mut guard = self.internal_module.lock().expect("internal module lock");
        if let Some(m) = guard.as_ref() {
            return Ok(Arc::clone(m));
        }
        if self.device_info.backend_name == "kfd" {
            let _ = self.flush_dirty_queues();
        }
        let module = Arc::new(LoadedModule::load(
            &*self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
            DTOD_KERNEL_PTX.as_bytes(),
        )?);
        self.needs_sys_acquire.store(true, Ordering::Release);
        *guard = Some(Arc::clone(&module));
        Ok(module)
    }

    fn internal_byte_module(&self) -> Result<Arc<LoadedModule>, RuntimeError> {
        let mut guard = self
            .internal_byte_module
            .lock()
            .expect("internal byte module lock");
        if let Some(m) = guard.as_ref() {
            return Ok(Arc::clone(m));
        }
        if self.device_info.backend_name == "kfd" {
            let _ = self.flush_dirty_queues();
        }
        let module = Arc::new(LoadedModule::load(
            &*self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
            DTOD_BYTE_KERNEL_PTX.as_bytes(),
        )?);
        self.needs_sys_acquire.store(true, Ordering::Release);
        *guard = Some(Arc::clone(&module));
        Ok(module)
    }

    fn compute_memset_eligible(&self, dst: u64, byte_len: usize) -> bool {
        let forced = force_compute_memset_env();
        let disabled = disable_compute_memset_env();
        if disabled || (!forced && self.device_info.backend_name != "kfd") {
            return false;
        }
        if byte_len == 0 || !dst.is_multiple_of(4) || !byte_len.is_multiple_of(4) {
            return false;
        }
        if let Some((base, size)) = self.memory.contains_ptr(dst) {
            return dst - base + byte_len as u64 <= size as u64;
        }
        self.vmm.contains_va(dst) && self.vmm.contains_va(dst + byte_len as u64 - 1)
    }

    fn memset_d32_compute(
        &self,
        dst: u64,
        value: u32,
        n_words: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if n_words == 0 {
            return Ok(());
        }
        let module = self.internal_module()?;
        let func = module.kernels.get(MEMSET_D32_KERNEL_NAME).ok_or_else(|| {
            RuntimeError::InvalidArgument("internal memset_d32 kernel missing".to_owned())
        })?;
        let n_u64 = n_words as u64;
        let blocks = memset_d32_blocks(dst, n_u64);
        let dst_b = dst.to_le_bytes();
        let val_b = value.to_le_bytes();
        let n_b = n_u64.to_le_bytes();
        self.launch_kernel(
            func,
            [blocks, 1, 1],
            [DTOD_BLOCK_THREADS, 1, 1],
            0,
            stream,
            &[&dst_b, &val_b, &n_b],
        )
    }

    fn memset_d8_compute(
        &self,
        module: &LoadedModule,
        dst: u64,
        value: u8,
        count: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        let func = module.kernels.get(MEMSET_D8_KERNEL_NAME).ok_or_else(|| {
            RuntimeError::InvalidArgument("internal memset_d8 kernel missing".to_owned())
        })?;
        let n_u64 = count as u64;
        let blocks = n_u64
            .div_ceil(u64::from(DTOD_BLOCK_THREADS))
            .clamp(1, DTOD_MAX_BLOCKS) as u32;
        let dst_b = dst.to_le_bytes();
        let val_b = (value as u32).to_le_bytes();
        let n_b = n_u64.to_le_bytes();
        self.launch_kernel(
            func,
            [blocks, 1, 1],
            [DTOD_BLOCK_THREADS, 1, 1],
            0,
            stream,
            &[&dst_b, &val_b, &n_b],
        )
    }

    /// Fills `count` bytes starting at `dst` with `value` asynchronously on `stream` when
    /// eligible on KFD (4B-aligned via `amda_memset_d32`, otherwise via `amda_memset_d8`), or
    /// synchronously via HAL `copy_htod` fallback otherwise.
    pub fn memset_d8_on_stream(
        &self,
        dst: u64,
        value: u8,
        count: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        if count == 0 {
            return Ok(());
        }
        let small_sync_idle = stream.is_none()
            && count <= 4096
            && self
                .dirty_queues
                .lock()
                .expect("dirty queues lock")
                .is_empty();
        if !small_sync_idle && self.compute_memset_eligible(dst, count) {
            let word = u32::from_le_bytes([value; 4]);
            return self.memset_d32_compute(dst, word, count / 4, stream);
        } else if !small_sync_idle
            && !disable_async_memcpy_env()
            && !disable_compute_memset_env()
            && self.device_info.backend_name == "kfd"
            && self.device_ptr_covered(dst, count)
        {
            if let Ok(module) = self.internal_byte_module() {
                return self.memset_d8_compute(&module, dst, value, count, stream);
            }
        }
        self.flush_dirty_queues()?;
        let chunk_len = count.min(CONTEXT_MEMSET_CHUNK_BYTES);
        let buf = vec![value; chunk_len];
        let mut offset = 0usize;
        while offset < count {
            let step = (count - offset).min(CONTEXT_MEMSET_CHUNK_BYTES);
            let addr = dst.checked_add(offset as u64).ok_or_else(|| {
                RuntimeError::InvalidArgument("memset_d8 address overflow".to_owned())
            })?;
            self.backend.copy_htod(self.device_index, addr, &buf[..step])?;
            offset += step;
        }
        Ok(())
    }

    /// Fills `count` bytes starting at `dst` with `value` on the default stream.
    pub fn memset_d8(&self, dst: u64, value: u8, count: usize) -> Result<(), RuntimeError> {
        self.memset_d8_on_stream(dst, value, count, None)
    }

    /// Fills `count` 32-bit words starting at `dst` with `value` asynchronously on `stream`
    /// when 4-byte aligned on KFD, or synchronously via HAL `copy_htod` fallback otherwise.
    pub fn memset_d32_on_stream(
        &self,
        dst: u64,
        value: u32,
        count: usize,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        let total_bytes = count.checked_mul(4).ok_or_else(|| {
            RuntimeError::InvalidArgument("memset_d32 byte size overflow".to_owned())
        })?;
        if total_bytes == 0 {
            return Ok(());
        }
        let small_sync_idle = stream.is_none()
            && total_bytes <= 4096
            && self
                .dirty_queues
                .lock()
                .expect("dirty queues lock")
                .is_empty();
        if !small_sync_idle && self.compute_memset_eligible(dst, total_bytes) {
            return self.memset_d32_compute(dst, value, count, stream);
        }
        self.flush_dirty_queues()?;
        let word = value.to_le_bytes();
        let chunk_words = count.clamp(1, CONTEXT_MEMSET_CHUNK_BYTES / 4);
        let mut buf = Vec::with_capacity(chunk_words * 4);
        for _ in 0..chunk_words {
            buf.extend_from_slice(&word);
        }
        let mut offset = 0usize;
        while offset < total_bytes {
            let step = (total_bytes - offset).min(buf.len());
            let addr = dst.checked_add(offset as u64).ok_or_else(|| {
                RuntimeError::InvalidArgument("memset_d32 address overflow".to_owned())
            })?;
            self.backend.copy_htod(self.device_index, addr, &buf[..step])?;
            offset += step;
        }
        Ok(())
    }

    /// Fills `count` 32-bit words starting at `dst` with `value` on the default stream.
    pub fn memset_d32(&self, dst: u64, value: u32, count: usize) -> Result<(), RuntimeError> {
        self.memset_d32_on_stream(dst, value, count, None)
    }

    /// Compiles and loads a module from HSACO, fatbin, or PTX source bytes.
    pub fn load_module(&self, data: &[u8]) -> Result<LoadedModule, RuntimeError> {
        if (amda_compiler::is_tile_gemm_module_request(data)
            || amda_compiler::is_flash_attn_module_request(data)
            || amda_compiler::is_q4_gemv_module_request(data)
            || amda_compiler::is_f32_mfma_module_request(data)
            || amda_compiler::is_conv_igemm_module_request(data))
            && self.device_info.backend_name != "kfd"
        {
            // Matrix-Core (MFMA/WMMA) modules are native LLVM machine code without an `.amda.ir`
            // payload, so the virtual GPU cannot execute them; callers fall back to portable PTX.
            return Err(RuntimeError::InvalidArgument(
                "Matrix-Core module requires a hardware (KFD) backend".to_owned(),
            ));
        }
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        let t0 = trace_enabled().then(Instant::now);
        let module = LoadedModule::load_shared(
            &self.backend,
            &self.compiler,
            self.device_index,
            self.device_info.isa,
            data,
        )?;
        self.needs_sys_acquire.store(true, Ordering::Release);
        {
            let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
            for kf in module.kernels.values() {
                kt.entry(kf.handle).or_insert((0, kf.tier));
            }
        }
        {
            let mut st = self.tier_stats.lock().expect("tier stats lock");
            match module.tier {
                CompileTier::Tier0Fast => st.tier0_compiles += 1,
                CompileTier::Tier1Optimizing => st.tier1_compiles += 1,
            }
        }
        if let Some(start) = t0 {
            let k_summary = if let Some(lazy_n) = module.lazy_kernel_count() {
                format!("lazy:{lazy_n}")
            } else {
                let k_names: Vec<&str> = module.kernels.keys().map(String::as_str).collect();
                k_names.join(",")
            };
            trace_log(
                "runtime",
                &format!(
                    "load_module dev={} isa={} tier={} input={}B kernels=[{}] dt_us={}",
                    self.device_index,
                    self.device_info.isa,
                    module.tier.as_str(),
                    data.len(),
                    k_summary,
                    start.elapsed().as_micros()
                ),
            );
        }
        Ok(module)
    }

    /// Unloads a previously loaded module from the HAL backend.
    pub fn unload_module(&self, module: LoadedModule) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        let (lazy_handles, lazy_objs) = module.drain_lazy_resources();
        self.unload_lds_spill(
            module.kernels.values().map(|kf| kf.handle).chain(lazy_handles.iter().copied()),
        );
        let promoted_objs: Vec<CodeObjectId> = {
            let mut pk = self.promoted_kernels.lock().expect("promoted kernels lock");
            let mut sk = self
                .specialized_kernels
                .lock()
                .expect("specialized kernels lock");
            let mut obs = self
                .blockdim_observations
                .lock()
                .expect("blockdim observations lock");
            let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
            let mut removed_objs = Vec::new();
            let mut drained_handles: Vec<KernelHandle> =
                module.kernels.values().map(|kf| kf.handle).collect();
            drained_handles.extend(lazy_handles);
            for h in &drained_handles {
                crate::module::set_wg256_companion(&*self.backend, *h, None);
                kt.remove(h);
                if let Some(p) = pk.remove(h) {
                    removed_objs.push(p.code_object);
                }
            }
            sk.retain(|&(h, _), p| {
                if drained_handles.contains(&h) {
                    removed_objs.push(p.code_object);
                    false
                } else {
                    true
                }
            });
            obs.retain(|&(h, _), _| !drained_handles.contains(&h));
            if pk.is_empty() {
                self.has_promoted_kernels.store(false, Ordering::Release);
            }
            if sk.is_empty() {
                self.has_specialized_kernels.store(false, Ordering::Release);
            }
            // Multiple promoted/specialized kernels may share a CodeObjectId:
            // only unload code objects no remaining entry references, and deduplicate.
            let mut unique_objs = Vec::new();
            for obj in removed_objs {
                if !unique_objs.contains(&obj)
                    && !pk.values().any(|other| other.code_object == obj)
                    && !sk.values().any(|other| other.code_object == obj)
                {
                    unique_objs.push(obj);
                }
            }
            unique_objs
        };
        for obj in promoted_objs {
            let _ = self.backend.unload_code_object(obj);
        }
        for obj in lazy_objs {
            let _ = self.backend.unload_code_object(obj);
        }
        if module.code_object.0 != 0 {
            self.backend.unload_code_object(module.code_object)?;
        }
        Ok(())
    }

    /// Creates a new stream backed by a pooled or freshly created AQL queue.
    pub fn create_stream(&self, flags: u32) -> Result<Stream, RuntimeError> {
        let recycled = self.free_queues.lock().expect("free_queues lock").pop();
        let queue_id = match recycled {
            Some(qid) => qid,
            None => {
                if self.device_info.backend_name == "kfd" {
                    self.flush_dirty_queues()?;
                }
                self.backend.create_queue(self.device_index, 4096)?
            }
        };
        {
            let mut nb = self
                .non_blocking_queues
                .lock()
                .expect("non_blocking_queues lock");
            if (flags & CU_STREAM_NON_BLOCKING) != 0 {
                nb.insert(queue_id);
            } else {
                nb.remove(&queue_id);
            }
        }
        Ok(Stream { queue_id, flags })
    }

    /// Destroys a stream after synchronizing any dirty queues, recycling up to `MAX_POOLED_QUEUES`
    /// hardware queues to avoid KFD queue create/destroy thrashing on transient streams.
    pub fn destroy_stream(&self, stream: Stream) -> Result<(), RuntimeError> {
        self.flush_dirty_queues()?;
        self.non_blocking_queues
            .lock()
            .expect("non_blocking_queues lock")
            .remove(&stream.queue_id);
        if stream.queue_id != self.default_queue {
            // A recycled hardware queue must not inherit a split launch.
            self.direct_fixups.lock().expect("direct fixups lock").remove(&stream.queue_id);
            let mut fq = self.free_queues.lock().expect("free_queues lock");
            if fq.len() < MAX_POOLED_QUEUES {
                fq.push(stream.queue_id);
            } else {
                drop(fq);
                self.backend.destroy_queue(stream.queue_id)?;
            }
        }
        Ok(())
    }

    /// Synchronizes all prior work on `stream`.
    pub fn synchronize_stream(&self, stream: Stream) -> Result<(), RuntimeError> {
        stream.synchronize_with_pool(&*self.backend, Some(&self.signal_pool))?;
        self.dirty_queues
            .lock()
            .expect("dirty queues lock")
            .remove(&stream.queue_id);
        if self.is_gpu_profiling_active() {
            self.drain_profile_ring_for_queue(stream.queue_id);
        }
        Ok(())
    }

    /// Synchronizes all work on the context's default stream and any dirty streams.
    pub fn synchronize(&self) -> Result<(), RuntimeError> {
        self.default_stream()
            .synchronize_with_pool(&*self.backend, Some(&self.signal_pool))?;
        self.dirty_queues
            .lock()
            .expect("dirty queues lock")
            .remove(&self.default_queue);
        self.flush_dirty_queues()
    }

    #[inline]
    fn is_gpu_profiling_active(&self) -> bool {
        #[cfg(test)]
        {
            gpu_profile_enabled() || self.test_profiler.lock().is_ok_and(|g| g.is_some())
        }
        #[cfg(not(test))]
        {
            gpu_profile_enabled()
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_profiler(&self, profiler: Option<Arc<Mutex<GpuProfilerState>>>) {
        *self.test_profiler.lock().expect("test profiler lock") = profiler;
    }

    fn make_profile_key(
        func: &KernelFunction,
        active_meta: &KernelMetadata,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        lds_bytes: u32,
    ) -> ProfileKey {
        let effective_name = if !active_meta.name.is_empty() && active_meta.name != func.name {
            active_meta.name.as_str()
        } else {
            func.name.as_str()
        };
        let orig_name = (effective_name != func.name).then_some(func.name.as_str());
        ProfileKey::new(effective_name, orig_name, grid_dim, block_dim, lds_bytes)
    }

    fn record_profile_sample(&self, key: ProfileKey, dur_ns: u64, hw_timed: bool) {
        #[cfg(test)]
        if let Some(sink) = self
            .test_profiler
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(Arc::clone))
        {
            if let Ok(mut st) = sink.lock() {
                st.record(key, dur_ns, hw_timed);
            }
            return;
        }
        record_kernel_profile_sample(key, dur_ns, hw_timed);
    }

    fn retire_profile_sample(&self, sample: PendingProfileSample) {
        let (dur_ns, hw_timed) = match self.backend.signal_timestamps_ns(sample.sig) {
            Ok(Some((start_ns, end_ns))) => (end_ns.saturating_sub(start_ns), true),
            Ok(None) | Err(_) => (0, false),
        };
        release_pooled_signal(&*self.backend, Some(&self.signal_pool), sample.sig);
        self.record_profile_sample(sample.key, dur_ns, hw_timed);
    }

    fn drain_profile_ring_before_acquire(&self) {
        let mut ready = Vec::new();
        let mut overflow = None;
        {
            let Ok(mut ring) = self.profile_ring.lock() else {
                return;
            };
            let mut i = 0;
            while i < ring.len() {
                if self.backend.signal_load(ring[i].sig).is_ok_and(|v| v <= 0) {
                    if let Some(s) = ring.remove(i) {
                        ready.push(s);
                    }
                } else {
                    i += 1;
                }
            }
            if ring.len() >= PROFILE_RING_CAP {
                overflow = ring.pop_front();
            }
        }
        for sample in ready {
            self.retire_profile_sample(sample);
        }
        if let Some(oldest) = overflow {
            if self.backend.signal_wait(oldest.sig, 0).is_ok() {
                self.retire_profile_sample(oldest);
            }
        }
    }

    fn drain_profile_ring_for_queue(&self, queue_id: QueueId) {
        let matching: Vec<PendingProfileSample> = {
            let Ok(mut ring) = self.profile_ring.lock() else {
                return;
            };
            if ring.is_empty() {
                return;
            }
            let mut drained = Vec::new();
            let mut i = 0;
            while i < ring.len() {
                if ring[i].queue_id == queue_id {
                    if let Some(s) = ring.remove(i) {
                        drained.push(s);
                    }
                } else {
                    i += 1;
                }
            }
            drained
        };
        for sample in matching {
            if self.backend.signal_wait(sample.sig, 0).is_ok() {
                self.retire_profile_sample(sample);
            }
        }
    }

    fn drain_profile_ring_wait_all(&self) {
        let pending: Vec<PendingProfileSample> = {
            let Ok(mut ring) = self.profile_ring.lock() else {
                return;
            };
            if ring.is_empty() {
                return;
            }
            ring.drain(..).collect()
        };
        for sample in pending {
            if self.backend.signal_wait(sample.sig, 0).is_ok() {
                self.retire_profile_sample(sample);
            }
        }
    }

    /// Creates an HSA signal-backed event lazily (no signal allocated until `record_event`).
    pub fn create_event(&self, flags: u32) -> Result<Event, RuntimeError> {
        Ok(Event::new_unrecorded(flags))
    }

    /// Destroys an event, retiring any still-in-flight signal (or active consumer waiters)
    /// rather than freeing it under a live GPU.
    pub fn destroy_event(&self, event: Event) -> Result<(), RuntimeError> {
        let (sig_opt, waiter_done) = event.take_signal_and_waiters();
        let mut pending_waiters = Vec::new();
        for w in waiter_done {
            if self.backend.signal_load(w).is_ok_and(|v| v > 0) {
                pending_waiters.push(w);
            } else {
                release_pooled_signal(&*self.backend, Some(&self.signal_pool), w);
            }
        }
        if let Some(sig) = sig_opt {
            let sig_in_flight = matches!(self.backend.signal_load(sig), Ok(v) if v > 0);
            if sig_in_flight || !pending_waiters.is_empty() {
                self.retired_signals
                    .lock()
                    .expect("retired signals lock")
                    .push(RetiredSignal {
                        sig,
                        waiter_done: pending_waiters,
                    });
            } else {
                self.backend.destroy_signal(sig)?;
            }
        }
        Ok(())
    }

    /// Records `event` on `stream`.
    pub fn record_event(&self, event: &Event, stream: Option<Stream>) -> Result<(), RuntimeError> {
        let target = stream.unwrap_or_else(|| self.default_stream());
        if trace_enabled() {
            trace_log("runtime", &format!("record_event queue={:?}", target.queue_id));
        }
        let release_scope = if async_system_fence_env()
            || self.userptr_count.load(Ordering::Acquire) > 0
        {
            FenceScope::System
        } else {
            FenceScope::None
        };
        event.record_with_pool_scope(
            &*self.backend,
            target,
            Some(&self.signal_pool),
            Some(&self.retired_signals),
            release_scope,
        )?;
        self.dirty_queues
            .lock()
            .expect("dirty queues lock")
            .insert(target.queue_id);
        Ok(())
    }

    /// Waits for `event` completion.
    pub fn synchronize_event(&self, event: &Event) -> Result<(), RuntimeError> {
        event.synchronize(&*self.backend)
    }

    /// Non-blocking check whether `event` has completed.
    pub fn query_event(&self, event: &Event) -> Result<bool, RuntimeError> {
        event.query(&*self.backend)
    }

    /// Computes elapsed milliseconds between two completed events, preferring hardware timestamps.
    pub fn event_elapsed_ms(&self, start: &Event, end: &Event) -> Result<f32, RuntimeError> {
        Event::elapsed_ms_with_backend(start, end, &*self.backend)
    }

    /// Makes `stream` (or the context's default stream) wait for `event`.
    pub fn stream_wait_event(
        &self,
        stream: Option<Stream>,
        event: &Event,
    ) -> Result<(), RuntimeError> {
        let target = stream.unwrap_or_else(|| self.default_stream());
        target.wait_event_with_pool(
            &*self.backend,
            event,
            Some(&self.signal_pool),
            Some(&self.retired_signals),
        )?;
        self.dirty_queues
            .lock()
            .expect("dirty queues lock")
            .insert(target.queue_id);
        Ok(())
    }

    /// Launches a kernel onto `stream` (or the default stream), converting CUDA `grid_dim`
    /// (in blocks) to HSA `grid_size` (total work-items = `grid_dim * block_dim`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_kernel(
        &self,
        func: &KernelFunction,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        stream: Option<Stream>,
        arg_slices: &[&[u8]],
    ) -> Result<(), RuntimeError> {
        if grid_dim.contains(&0) || block_dim.contains(&0) {
            return Err(RuntimeError::InvalidArgument(
                "grid and block dimensions must be >= 1".to_owned(),
            ));
        }

        let orig_block_dim = block_dim;
        let target_stream = stream.unwrap_or_else(|| self.default_stream());
        let specialized = if self.has_specialized_kernels.load(Ordering::Acquire) {
            self.specialized_kernels
                .lock()
                .expect("specialized kernels lock")
                .get(&(func.handle, orig_block_dim))
                .cloned()
        } else {
            None
        };
        let already_specialized = specialized.is_some();
        let promoted = if already_specialized {
            specialized
        } else if func.tier == CompileTier::Tier0Fast
            && self.has_promoted_kernels.load(Ordering::Acquire)
        {
            self.promoted_kernels
                .lock()
                .expect("promoted kernels lock")
                .get(&func.handle)
                .cloned()
        } else {
            None
        };
        let eager_wg256 = if promoted.is_none() {
            func.wg256_companion_arc(&*self.backend)
        } else {
            None
        };
        let (base_handle, wp_candidate, wp_lds, wg256_candidate, tc2_candidate, tc4_candidate, active_meta) =
            match &promoted {
                Some(p) => (
                    p.handle,
                    p.warp_packed_handle,
                    p.warp_packed_lds_bytes,
                    p.wg256_handle.zip(p.wg256_meta.as_ref()),
                    p.tc2_handle.zip(p.tc2_meta.as_ref()),
                    p.tc4_handle.zip(p.tc4_meta.as_ref()),
                    &p.metadata,
                ),
                None => (
                    func.handle,
                    func.warp_packed_handle,
                    func.warp_packed_lds_bytes,
                    eager_wg256.as_deref().map(|(h, m)| (*h, m)),
                    None,
                    None,
                    &func.metadata,
                ),
            };
        const STACK_KERNARG_BYTES: usize = 512;
        let mut stack_kernarg_buf = [0u8; STACK_KERNARG_BYTES];
        let heap_kernarg_buf: Vec<u8>;
        let raw_kernarg_bytes: &[u8] = {
            let ka_len = active_meta.kernarg_segment_size as usize;
            if ka_len <= STACK_KERNARG_BYTES {
                pack_kernargs_into(active_meta, arg_slices, &mut stack_kernarg_buf[..ka_len])?;
                if !func.extra.hidden_args.is_empty() {
                    crate::module::fill_hidden_kernargs(
                        &func.extra,
                        grid_dim,
                        block_dim,
                        shared_mem,
                        self.backend.aperture_bases(self.device_index),
                        &mut stack_kernarg_buf[..ka_len],
                    );
                }
                &stack_kernarg_buf[..ka_len]
            } else {
                let mut ka_buf = pack_kernargs(active_meta, arg_slices)?;
                if !func.extra.hidden_args.is_empty() {
                    crate::module::fill_hidden_kernargs(
                        &func.extra,
                        grid_dim,
                        block_dim,
                        shared_mem,
                        self.backend.aperture_bases(self.device_index),
                        &mut ka_buf,
                    );
                }
                heap_kernarg_buf = ka_buf;
                &heap_kernarg_buf
            }
        };
        // GGML submits the uniform fixup immediately after the split kernel.
        // Consume the marker once, even on a mismatch or an intervening kernel.
        if self.prefill.attention_loaded() {
            let pending = self.direct_fixups.lock().expect("direct fixups lock")
                .remove(&target_stream.queue_id);
            if let Some(expected) = pending {
                if func.is_fattn_stream_k_fixup
                    && active_meta.args.len() == 11
                    && expected.matches(
                        decode_ggml_fattn_stream_k_fixup_ptrs(active_meta, raw_kernarg_bytes),
                        grid_dim,
                        block_dim,
                    )
                {
                    return Ok(());
                }
            }
        }
        if func.is_fattn_stream_k_fixup {
            if let Some((dst_ptr, fixup_ptr)) =
                decode_ggml_fattn_stream_k_fixup_ptrs(active_meta, raw_kernarg_bytes)
            {
                if self
                    .elided_fattn_fixups
                    .lock()
                    .expect("elided fattn fixups lock")
                    .remove(&(target_stream.queue_id, dst_ptr, fixup_ptr))
                {
                    return Ok(());
                }
            }
        }
        if func.is_mmq_fixup {
            if let Some((dst_ptr, tmp_ptr)) =
                decode_ggml_mmq_fixup_ptrs(active_meta, raw_kernarg_bytes)
            {
                if self
                    .elided_mmq_fixups
                    .lock()
                    .expect("elided mmq fixups lock")
                    .remove(&(target_stream.queue_id, dst_ptr, tmp_ptr))
                {
                    return Ok(());
                }
            }
        }
        let mmq_table = if func.mmq_symbol.is_some() || func.mmq_few_symbol.is_some() {
            self.mmq_native_table()
        } else {
            None
        };
        let mmq_override = match (func.mmq_symbol, mmq_table.as_deref()) {
            (Some(parsed), Some(table)) => decode_ggml_mmq_launch_for_target(
                parsed,
                active_meta,
                raw_kernarg_bytes,
                self.device_info.features.compute_units,
                self.device_info.isa.is_cdna(),
            )
            .and_then(|dec| {
                table
                    .get_with_fallback(dec.variant, dec.qtype)
                    .map(|entry| (entry, dec))
            }),
            _ => None,
        }
        .or_else(|| match (func.mmq_few_symbol, mmq_table.as_deref()) {
            (Some(parsed), Some(table)) => decode_ggml_mmq_few_launch_for_target(
                parsed,
                active_meta,
                grid_dim,
                raw_kernarg_bytes,
                self.device_info.features.compute_units,
                self.device_info.isa.is_cdna(),
            )
            .and_then(|dec| {
                table
                    .get_with_fallback(dec.variant, dec.qtype)
                    .map(|entry| (entry, dec))
            }),
            _ => None,
        });
        if let Some((_, ref dec)) = mmq_override {
            if dec.split_k > 1 && dec.dst_clear_words > 0 {
                self.memset_d32_on_stream(
                    dec.dst_ptr,
                    0,
                    dec.dst_clear_words,
                    Some(target_stream),
                )?;
            }
            if dec.tmp_fixup_ptr != 0 {
                self.elided_mmq_fixups
                    .lock()
                    .expect("elided mmq fixups lock")
                    .insert((target_stream.queue_id, dec.dst_ptr, dec.tmp_fixup_ptr));
            }
        }
        let mmvq_table = if mmq_override.is_none() && func.mmvq_symbol.is_some() {
            self.mmvq_native_table()
        } else {
            None
        };
        let mmvq_override = match (func.mmvq_symbol, mmvq_table.as_deref()) {
            (Some(parsed), Some(table)) => decode_ggml_mmvq_launch(
                parsed,
                active_meta,
                grid_dim,
                block_dim,
                raw_kernarg_bytes,
            )
            .and_then(|dec| {
                let dec = dec.for_target(self.device_info.isa);
                table
                    .single
                    .get(&(dec.width, dec.qtype))
                    .map(|entry| (entry, dec))
            }),
            _ => None,
        };
        let fattn_table = if mmq_override.is_none()
            && mmvq_override.is_none()
            && (func.is_fattn_combine || func.fattn_tile_symbol.is_some())
        {
            self.fattn_native_table()
        } else {
            None
        };
        let mut fattn_override = None;
        if let Some(table) = fattn_table.as_deref() {
            if func.is_fattn_combine {
                if let Some((parts_ptr, meta_ptr, real_dst_ptr)) =
                    decode_ggml_fattn_combine_ptrs(active_meta, raw_kernarg_bytes)
                {
                    if let Some(mut dec) = self
                        .pending_fattn_combines
                        .lock()
                        .expect("pending fattn combines lock")
                        .remove(&(target_stream.queue_id, parts_ptr, meta_ptr))
                    {
                        patch_ggml_fattn_dst_ptr(&mut dec.kernarg, real_dst_ptr);
                        if let Some((entry, ng, nb, ka_len)) = table.select_for_launch(&dec) {
                            let ka_vec = dec.kernarg[..ka_len].to_vec();
                            fattn_override = Some((entry, ng, nb, ka_vec));
                        }
                    }
                }
            } else if let Some(parsed) = func.fattn_tile_symbol {
                if let Some(dec) =
                    decode_ggml_fattn_tile_launch(parsed, active_meta, raw_kernarg_bytes)
                {
                    if let Some((entry, ng, nb, ka_len)) = table.select_for_launch(&dec) {
                        let ka_vec = dec.kernarg[..ka_len].to_vec();
                        if !func.is_fattn_stream_k && grid_dim[1] > 1 && dec.dst_meta_ptr != 0 {
                            self.pending_fattn_combines
                                .lock()
                                .expect("pending fattn combines lock")
                                .insert((target_stream.queue_id, dec.dst_ptr, dec.dst_meta_ptr), dec);
                            return Ok(());
                        }
                        if func.is_fattn_stream_k && dec.dst_meta_ptr != 0 {
                            self.elided_fattn_fixups
                                .lock()
                                .expect("elided fattn fixups lock")
                                .insert((target_stream.queue_id, dec.dst_ptr, dec.dst_meta_ptr));
                        }
                        fattn_override = Some((entry, ng, nb, ka_vec));
                    } else if trace_fattn_env() {
                        eprintln!(
                            "[amda:fattn] select_for_launch returned None sym={} seq_q={} hd={} has_sinks={} shared={}",
                            active_meta.name, dec.seq_q, dec.head_dim, dec.has_sinks, shared_mem
                        );
                    }
                } else if trace_fattn_env() {
                    eprintln!(
                        "[amda:fattn] decode_ggml_fattn_tile_launch returned None sym={} grid={grid_dim:?} block={block_dim:?} shared={shared_mem} argc={}",
                        active_meta.name,
                        active_meta.args.len()
                    );
                }
            }
        }

        let disable_hybrid = disable_hybrid_native_env();
        let is_rms_norm_2d =
            rms_norm_w64_grid_eligible(grid_dim) && active_meta.name.starts_with("_Z12rms_norm_f32I");
        let disable_rms_norm_2d = is_rms_norm_2d && disable_rms_norm_2d_env();
        let rms_norm_2d_cand = is_rms_norm_2d && !disable_rms_norm_2d;
        if is_rms_norm_2d && rms_norm_2d_trace_enabled() {
            if disable_hybrid {
                eprintln!(
                    "[amda:rms_norm_2d] reject reason=eager:hybrid_disabled sym={} grid={grid_dim:?} block={block_dim:?}",
                    active_meta.name
                );
            } else if disable_rms_norm_2d {
                eprintln!(
                    "[amda:rms_norm_2d] reject reason=eager:rms_norm_2d_disabled sym={} grid={grid_dim:?} block={block_dim:?}",
                    active_meta.name
                );
            }
        }
        let disable_quantize_q8_1 = disable_native_quantize_q8_1_env();
        let quantize_q8_1_cand =
            !disable_quantize_q8_1 && active_meta.name.contains("quantize_q8_1");
        let hybrid_table = if !disable_hybrid
            && mmq_override.is_none()
            && mmvq_override.is_none()
            && fattn_override.is_none()
            && (func.bf16_gemv_symbol.is_some()
                || func.topk_moe_symbol.is_some()
                || func.gdn_symbol.is_some()
                || func.gdn_mma_symbol.is_some()
                || func.is_concat_non_cont_u32
                || func.is_dequant_q4_k_f16
                || func.is_dequant_q5_k_f16
                || func.is_dequant_iq4_xs_f16
                || func.is_cvt_f32_to_f16_v4
                || func.is_cvt_f16_to_f32_v4
                || func.dsv4_hc_pre_symbol.is_some()
                || func.dsv4_hc_post_symbol.is_some()
                || func.quantize_mmq_symbol.is_some()
                || func.mm_ids_helper_symbol.is_some()
                || func.ssm_conv_state_symbol.is_some()
                || rms_norm_2d_cand
                || quantize_q8_1_cand)
        {
            self.mmvq_native_table()
        } else {
            None
        };
        let simple_override = hybrid_table.as_deref().and_then(|table| {
            let disable_bf16_gemv = disable_bf16_gemv_env();
            let disable_topk_moe = disable_topk_moe_env();
            let disable_gdn_mma = disable_gdn_mma_env();
            let disable_dsv4_hc = disable_dsv4_hc_env();
            let disable_concat_transpose = disable_concat_transpose_env();
            let disable_quantize_mmq = disable_quantize_mmq_q8_1_env();
            let disable_mm_ids_helper = disable_mm_ids_helper_env();
            let disable_ssm_conv_state = disable_ssm_conv_state_env();
            if let Some(parsed) = (!disable_bf16_gemv).then_some(func.bf16_gemv_symbol).flatten() {
                let dec = decode_ggml_bf16_gemv_launch(
                    parsed,
                    active_meta,
                    grid_dim,
                    raw_kernarg_bytes,
                )?;
                Some((
                    &table.bf16_gemv_w64,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if let Some(parsed) = (!disable_topk_moe).then_some(func.topk_moe_symbol).flatten() {
                let dec = decode_ggml_topk_moe_launch(parsed, active_meta, raw_kernarg_bytes)?;
                Some((
                    &table.topk_moe_w64,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if let Some(parsed) = func.gdn_symbol {
                let dec = decode_ggml_gdn_launch(parsed, active_meta, raw_kernarg_bytes)?;
                Some((
                    &table.gdn_f32_d128,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if let Some(parsed) = (!disable_gdn_mma).then_some(func.gdn_mma_symbol).flatten() {
                let dec = decode_ggml_gdn_mma_launch(parsed, active_meta, raw_kernarg_bytes)?;
                Some((
                    &table.gdn_mma_d128,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if func.is_concat_non_cont_u32 {
                if let Some(dec) =
                    decode_ggml_concat_non_cont_u32_launch(active_meta, raw_kernarg_bytes)
                {
                    Some((
                        &table.concat_non_cont_u32,
                        dec.grid_dim,
                        dec.block_dim,
                        dec.kernarg.to_vec(),
                    ))
                } else if !disable_concat_transpose {
                    let entry = table.concat_non_cont_u32_t0.as_ref()?;
                    let dec =
                        decode_ggml_concat_non_cont_u32_t0_launch(active_meta, raw_kernarg_bytes)?;
                    Some((entry, dec.grid_dim, dec.block_dim, dec.kernarg.to_vec()))
                } else {
                    None
                }
            } else if func.is_dequant_q4_k_f16 {
                let dec = decode_ggml_dequant_f16_launch(
                    active_meta,
                    grid_dim,
                    raw_kernarg_bytes,
                    256,
                    144,
                )?;
                Some((
                    &table.dequant_q4_k_f16,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if func.is_dequant_q5_k_f16 {
                let dec = decode_ggml_dequant_f16_launch(
                    active_meta,
                    grid_dim,
                    raw_kernarg_bytes,
                    256,
                    176,
                )?;
                Some((
                    &table.dequant_q5_k_f16,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if func.is_dequant_iq4_xs_f16 {
                let dec = decode_ggml_dequant_f16_launch(
                    active_meta,
                    grid_dim,
                    raw_kernarg_bytes,
                    256,
                    136,
                )?;
                Some((
                    &table.dequant_iq4_xs_f16,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if func.is_cvt_f32_to_f16_v4 {
                let dec = decode_ggml_cvt_v4_launch(active_meta, grid_dim, raw_kernarg_bytes, 4, 2)?;
                Some((
                    &table.cvt_f32_to_f16_v4,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if func.is_cvt_f16_to_f32_v4 {
                let dec = decode_ggml_cvt_v4_launch(active_meta, grid_dim, raw_kernarg_bytes, 2, 4)?;
                Some((
                    &table.cvt_f16_to_f32_v4,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if let Some(parsed) =
                (!disable_dsv4_hc).then_some(func.dsv4_hc_pre_symbol).flatten()
            {
                let entry = table.dsv4_hc_pre_w64.as_ref()?;
                let dec = decode_ggml_dsv4_hc_pre_launch(parsed, active_meta, raw_kernarg_bytes)?;
                Some((
                    entry,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if let Some(parsed) =
                (!disable_dsv4_hc).then_some(func.dsv4_hc_post_symbol).flatten()
            {
                let entry = table.dsv4_hc_post_w64.as_ref()?;
                let dec = decode_ggml_dsv4_hc_post_launch(parsed, active_meta, raw_kernarg_bytes)?;
                Some((
                    entry,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if let Some(parsed) = (!disable_ssm_conv_state)
                .then_some(func.ssm_conv_state_symbol)
                .flatten()
            {
                let entry = table.ssm_conv_state_nt1_w64.as_ref()?;
                let dec = decode_ggml_ssm_conv_state_launch(
                    parsed,
                    active_meta,
                    grid_dim,
                    block_dim,
                    raw_kernarg_bytes,
                )?;
                Some((
                    entry,
                    dec.grid_dim,
                    dec.block_dim,
                    dec.kernarg.to_vec(),
                ))
            } else if let Some(parsed) =
                (!disable_quantize_mmq).then_some(func.quantize_mmq_symbol).flatten()
            {
                let entry = if parsed.scatter {
                    table.quantize_mmq_q8_1_d4_fanout.as_ref()?
                } else {
                    table.quantize_mmq_q8_1_d4.as_ref()?
                };
                let dec = decode_ggml_quantize_mmq_launch(
                    parsed,
                    active_meta,
                    grid_dim,
                    block_dim,
                    raw_kernarg_bytes,
                )?;
                Some((entry, dec.grid_dim, dec.block_dim, dec.kernarg.to_vec()))
            } else if let Some(parsed) =
                (!disable_mm_ids_helper).then_some(func.mm_ids_helper_symbol).flatten()
            {
                let entry = table.mm_ids_helper_8.as_ref()?;
                let dec = decode_ggml_mm_ids_helper_launch(
                    parsed,
                    active_meta,
                    grid_dim,
                    block_dim,
                    raw_kernarg_bytes,
                    entry.metadata.max_flat_workgroup_size,
                )?;
                Some((entry, dec.grid_dim, dec.block_dim, dec.kernarg.to_vec()))
            } else if rms_norm_2d_cand {
                let entry = table.rms_norm_f32_w64.as_ref().or_else(|| {
                    if rms_norm_2d_trace_enabled() {
                        eprintln!(
                            "[amda:rms_norm_2d] reject reason=eager:table_missing sym={} grid={grid_dim:?} block={block_dim:?}",
                            active_meta.name
                        );
                    }
                    None
                })?;
                let wave64 = entry.metadata.wavefront_size == 64;
                let (ng, nb, nka) = decode_ggml_rms_norm_f32_w64_eager(
                    active_meta,
                    func.ir_kernel.as_deref(),
                    grid_dim,
                    raw_kernarg_bytes,
                    wave64,
                )?;
                Some((entry, ng, nb, nka))
            } else if quantize_q8_1_cand {
                let entry = table.quantize_q8_1_f32.as_ref()?;
                let (ng, nb, nka) = decode_ggml_quantize_q8_1_f32_eager(
                    active_meta,
                    func.ir_kernel.as_deref(),
                    grid_dim,
                    block_dim,
                    raw_kernarg_bytes,
                )?;
                Some((entry, ng, nb, nka))
            } else {
                None
            }
        });

        let prefill = if self.device_info.backend_name == "kfd" {
            crate::prefill::select(self.device_info.isa, active_meta, raw_kernarg_bytes, grid_dim, block_dim)
                .and_then(|spec| {
                    let entry = self.prefill.get(self, spec.module, spec.symbol)?;
                    self.needs_sys_acquire.store(true, Ordering::Release);
                    Some((entry, spec))
                })
        } else {
            None
        };
        let softmax_w64_override = if prefill.is_none()
            && mmq_override.is_none()
            && mmvq_override.is_none()
            && fattn_override.is_none()
            && simple_override.is_none()
            && self.device_info.backend_name == "kfd"
            && self.device_info.isa.native_wave_size() == 64
            && !disable_softmax_w64_env()
        {
            match crate::softmax_w64::decode_pytorch_softmax_w64_launch(
                active_meta,
                grid_dim,
                block_dim,
                raw_kernarg_bytes,
            ) {
                Some(dec) => {
                    let tbl = self.softmax_w64_table.get_or_init(|| {
                        let module = self
                            .load_module(amda_compiler::SOFTMAX_W64_MODULE_SENTINEL.as_bytes())
                            .ok()?;
                        self.needs_sys_acquire.store(true, Ordering::Release);
                        let built = crate::softmax_w64::SoftmaxW64NativeTable::from_module(module);
                        if built.is_none() && trace_softmax_w64_env() {
                            eprintln!("[amda:softmax_w64] failed to resolve softmax_w64 kernels");
                        }
                        built
                    });
                    if trace_softmax_w64_env() {
                        eprintln!(
                            "[amda:softmax_w64] {} sym={} grid={grid_dim:?}->{:?} block={block_dim:?}->{:?} dtype={:?}",
                            if tbl.is_some() { "hit" } else { "load_miss" },
                            active_meta.name,
                            dec.grid_dim,
                            dec.block_dim,
                            dec.dtype
                        );
                    }
                    tbl.as_ref().map(|t| (t.entry(dec.dtype), dec))
                }
                None => None,
            }
        } else {
            None
        };
        let (active_handle, active_meta, grid_dim, block_dim, shared_mem, was_warp_packed, kernarg_bytes): (
            KernelHandle,
            &KernelMetadata,
            [u32; 3],
            [u32; 3],
            u32,
            bool,
            &[u8],
        ) = if let Some((entry, spec)) = prefill {
            (entry.handle, &entry.metadata, spec.grid, spec.block, 0, false, raw_kernarg_bytes)
        } else if let Some((entry, ref dec)) = mmq_override {
            (
                entry.handle,
                &entry.metadata,
                dec.grid_dim,
                dec.block_dim,
                0,
                false,
                &dec.kernarg,
            )
        } else if let Some((entry, ref dec)) = mmvq_override {
            (
                entry.handle,
                &entry.metadata,
                dec.grid_dim,
                dec.block_dim,
                0,
                false,
                &dec.kernarg,
            )
        } else if let Some((entry, ng, nb, ref ka_vec)) = fattn_override {
            (
                entry.handle,
                &entry.metadata,
                ng,
                nb,
                0,
                false,
                ka_vec.as_slice(),
            )
        } else if let Some((entry, sg, sb, ref sk)) = simple_override {
            (
                entry.handle,
                &entry.metadata,
                sg,
                sb,
                0,
                false,
                sk.as_slice(),
            )
        } else if let Some((entry, ref dec)) = softmax_w64_override {
            (
                entry.handle,
                &entry.metadata,
                dec.grid_dim,
                dec.block_dim,
                0,
                false,
                dec.kernarg.as_slice(),
            )
        } else if let Some((wp_handle, wp_grid, wp_block, wp_eff_smem)) =
            wp_candidate.and_then(|wp_handle| {
                (self.device_info.isa.native_wave_size() == 64
                    && self.device_info.backend_name != "mock-virtual-gpu"
                    && !disable_warp_pack_env())
                    .then(|| resolve_warp_pack_launch(grid_dim, block_dim, shared_mem, wp_lds))
                    .flatten()
                    .map(|(g, b, s)| (wp_handle, g, b, s))
            })
        {
            (
                wp_handle,
                active_meta,
                wp_grid,
                wp_block,
                wp_eff_smem,
                true,
                raw_kernarg_bytes,
            )
        } else if let Some((tc_handle, tc_meta, tc_grid, tc_block)) = {
            let tc_mode = tc_coarsen_mode_env();
            (self.device_info.isa.native_wave_size() == 64
                && self.device_info.backend_name != "mock-virtual-gpu"
                && tc_mode != TcCoarsenMode::Disabled)
                .then(|| {
                    resolve_tc_coarsen_launch(
                        grid_dim,
                        block_dim,
                        shared_mem,
                        self.device_info.features.compute_units,
                        tc2_candidate.is_some(),
                        tc4_candidate.is_some(),
                        tc_mode == TcCoarsenMode::All,
                    )
                })
                .flatten()
                .and_then(|(factor, g, b)| match factor {
                    4 => tc4_candidate.map(|(h, m)| (h, m, g, b)),
                    2 => tc2_candidate.map(|(h, m)| (h, m, g, b)),
                    _ => None,
                })
        } {
            (
                tc_handle,
                tc_meta,
                tc_grid,
                tc_block,
                0,
                false,
                raw_kernarg_bytes,
            )
        } else if let Some((wg_h, wg_m)) = wg256_candidate.filter(|_| {
            self.device_info.backend_name != "mock-virtual-gpu"
                && u64::from(block_dim[0])
                    .saturating_mul(u64::from(block_dim[1]))
                    .saturating_mul(u64::from(block_dim[2]))
                    <= 256
        }) {
            (
                wg_h,
                wg_m,
                grid_dim,
                block_dim,
                shared_mem,
                false,
                raw_kernarg_bytes,
            )
        } else {
            (
                base_handle,
                active_meta,
                grid_dim,
                block_dim,
                shared_mem,
                false,
                raw_kernarg_bytes,
            )
        };
        if was_warp_packed {
            self.warp_packed_launches.fetch_add(1, Ordering::Relaxed);
        }
        let spill = if crate::module::effective_group_segment_size(
            active_meta.group_segment_fixed_size,
            shared_mem,
        ) > self.device_info.features.lds_bytes_per_cu
        {
            self.lds_spill_launch(func, shared_mem, raw_kernarg_bytes)?
        } else {
            None
        };
        let (active_handle, active_meta, shared_mem, kernarg_bytes) = match &spill {
            Some(s) => (s.func.handle, &s.func.metadata, 0, s.kernarg.as_slice()),
            None => (active_handle, active_meta, shared_mem, kernarg_bytes),
        };
        let setup_dims = if grid_dim[2] > 1 || block_dim[2] > 1 {
            3
        } else if grid_dim[1] > 1 || block_dim[1] > 1 {
            2
        } else {
            1
        };
        let gpu_prof = self.is_gpu_profiling_active();
        if !profile_enabled()
            && !self.sync_launch.load(Ordering::Relaxed)
            && self.launch_kernel_async(
                func,
                active_handle,
                active_meta,
                grid_dim,
                block_dim,
                setup_dims,
                shared_mem,
                target_stream,
                kernarg_bytes,
                gpu_prof,
                false,
            )?
        {
            self.record_launch_and_maybe_promote(func, orig_block_dim, already_specialized)?;
            return Ok(());
        }

        let kernarg_ptr = if active_meta.kernarg_segment_size > 0 {
            let ptr = self.memory.alloc(
                &*self.backend,
                self.device_index,
                active_meta.kernarg_segment_size as usize,
                64,
            )?;
            if let Err(e) = self.backend.copy_htod(self.device_index, ptr, kernarg_bytes) {
                let _ = self.memory.free(&*self.backend, self.device_index, ptr);
                return Err(e.into());
            }
            ptr
        } else {
            0
        };

        let sig = acquire_pooled_signal(
            &*self.backend,
            Some(&self.signal_pool),
            Some(&self.retired_signals),
            1,
        )?;

        let pkt = KernelDispatchPacket {
            header: encode_aql_header(
                AqlPacketType::KernelDispatch,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            setup: setup_dims,
            workgroup_size_x: u16::try_from(block_dim[0]).map_err(|_| {
                RuntimeError::InvalidArgument("block_dim.x exceeds u16::MAX".to_owned())
            })?,
            workgroup_size_y: u16::try_from(block_dim[1]).map_err(|_| {
                RuntimeError::InvalidArgument("block_dim.y exceeds u16::MAX".to_owned())
            })?,
            workgroup_size_z: u16::try_from(block_dim[2]).map_err(|_| {
                RuntimeError::InvalidArgument("block_dim.z exceeds u16::MAX".to_owned())
            })?,
            reserved0: 0,
            grid_size_x: grid_dim[0]
                .checked_mul(block_dim[0])
                .ok_or_else(|| RuntimeError::InvalidArgument("grid_size_x overflow".to_owned()))?,
            grid_size_y: grid_dim[1]
                .checked_mul(block_dim[1])
                .ok_or_else(|| RuntimeError::InvalidArgument("grid_size_y overflow".to_owned()))?,
            grid_size_z: grid_dim[2]
                .checked_mul(block_dim[2])
                .ok_or_else(|| RuntimeError::InvalidArgument("grid_size_z overflow".to_owned()))?,
            private_segment_size: active_meta.private_segment_fixed_size,
            group_segment_size: {
                let eff_lds = crate::module::effective_group_segment_size(
                    active_meta.group_segment_fixed_size,
                    shared_mem,
                );
                let lds_limit = self.device_info.features.lds_bytes_per_cu;
                if eff_lds > lds_limit {
                    release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
                    return Err(RuntimeError::InvalidArgument(format!(
                        "effective LDS {eff_lds} B exceeds device lds_bytes_per_cu {lds_limit} B for {}",
                        active_meta.name
                    )));
                }
                eff_lds
            },
            kernel_object: active_handle.0,
            kernarg_address: kernarg_ptr,
            reserved2: 0,
            completion_signal: sig.0,
        };

        let prof_ts = profile_enabled().then(|| (profile_now_us(), Instant::now()));
        let t0 = trace_enabled().then(Instant::now);
        if let Err(submit_err) = self
            .backend
            .submit_aql_packet(target_stream.queue_id, &pkt.to_bytes())
        {
            release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
            if kernarg_ptr != 0 {
                let _ = self.memory.free(&*self.backend, self.device_index, kernarg_ptr);
            }
            return Err(submit_err.into());
        }

        if let Err(wait_err) = self.backend.signal_wait(sig, 0) {
            // Quarantine/leak `sig` and `kernarg_ptr` while a hung GPU might still access them!
            return Err(wait_err.into());
        }

        if let Some((start_us, host_t0)) = prof_ts {
            let ts = self.backend.signal_timestamps_ns(sig);
            let (dur_ns, dur_us, hw_timed) = match ts {
                Ok(Some((s_ns, e_ns))) if e_ns >= s_ns => {
                    let ns = e_ns - s_ns;
                    (ns, ns as f64 / 1_000.0, true)
                }
                _ => (0, host_t0.elapsed().as_nanos() as f64 / 1_000.0, false),
            };
            record_profile_event(
                "kernel",
                &func.name,
                self.device_index,
                start_us,
                dur_us,
                hw_timed,
                &format!(
                    "grid={:?} block={:?} lds={}B warp_packed={}",
                    grid_dim, block_dim, pkt.group_segment_size, was_warp_packed
                ),
            );
            if gpu_prof {
                let key = Self::make_profile_key(
                    func,
                    active_meta,
                    grid_dim,
                    block_dim,
                    pkt.group_segment_size,
                );
                self.record_profile_sample(key, dur_ns, hw_timed);
            }
        } else if gpu_prof {
            let (dur_ns, hw_timed) = match self.backend.signal_timestamps_ns(sig) {
                Ok(Some((s_ns, e_ns))) => (e_ns.saturating_sub(s_ns), true),
                Ok(None) | Err(_) => (0, false),
            };
            let key = Self::make_profile_key(
                func,
                active_meta,
                grid_dim,
                block_dim,
                pkt.group_segment_size,
            );
            self.record_profile_sample(key, dur_ns, hw_timed);
        }

        release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
        if kernarg_ptr != 0 {
            let _ = self.memory.free(&*self.backend, self.device_index, kernarg_ptr);
        }

        if let Some(start) = t0 {
            trace_log(
                "runtime",
                &format!(
                    "launch_kernel name={} grid={:?} block={:?} lds={}B kernarg=[{}] wait_us={}",
                    func.name,
                    grid_dim,
                    block_dim,
                    pkt.group_segment_size,
                    format_hex_preview(kernarg_bytes, 24),
                    start.elapsed().as_micros()
                ),
            );
        }

        self.record_launch_and_maybe_promote(func, orig_block_dim, already_specialized)?;
        Ok(())
    }

    /// Submits a dispatch without waiting for completion, staging kernargs in the context's
    /// kernarg ring. Returns `Ok(false)` if the kernarg block does not fit a ring segment so the
    /// caller can fall back to the blocking path.
    #[allow(clippy::too_many_arguments)]
    fn launch_kernel_async(
        &self,
        func: &KernelFunction,
        active_handle: KernelHandle,
        active_meta: &KernelMetadata,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        setup_dims: u16,
        shared_mem: u32,
        target_stream: Stream,
        kernarg_bytes: &[u8],
        gpu_prof: bool,
        force_sys_release: bool,
    ) -> Result<bool, RuntimeError> {
        let workgroup_size = |v: u32, axis: &str| {
            u16::try_from(v).map_err(|_| {
                RuntimeError::InvalidArgument(format!("block_dim.{axis} exceeds u16::MAX"))
            })
        };
        let grid_size = |g: u32, b: u32, axis: &str| {
            g.checked_mul(b).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("grid_size_{axis} overflow"))
            })
        };
        let mut pkt = KernelDispatchPacket {
            header: encode_aql_header(
                AqlPacketType::KernelDispatch,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            setup: setup_dims,
            workgroup_size_x: workgroup_size(block_dim[0], "x")?,
            workgroup_size_y: workgroup_size(block_dim[1], "y")?,
            workgroup_size_z: workgroup_size(block_dim[2], "z")?,
            reserved0: 0,
            grid_size_x: grid_size(grid_dim[0], block_dim[0], "x")?,
            grid_size_y: grid_size(grid_dim[1], block_dim[1], "y")?,
            grid_size_z: grid_size(grid_dim[2], block_dim[2], "z")?,
            private_segment_size: active_meta.private_segment_fixed_size,
            group_segment_size: {
                let eff_lds = crate::module::effective_group_segment_size(
                    active_meta.group_segment_fixed_size,
                    shared_mem,
                );
                let lds_limit = self.device_info.features.lds_bytes_per_cu;
                if eff_lds > lds_limit {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "effective LDS {eff_lds} B exceeds device lds_bytes_per_cu {lds_limit} B for {}",
                        active_meta.name
                    )));
                }
                eff_lds
            },
            kernel_object: active_handle.0,
            kernarg_address: 0,
            reserved2: 0,
            completion_signal: 0,
        };

        // Preserve implicit cross-stream ordering for blocking streams while allowing
        // `CU_STREAM_NON_BLOCKING` streams to run concurrently via explicit event waits.
        let already_dirty = self.flush_conflicting_queues_for(target_stream)?;

        // When `AMDA_PROFILE=1`, drain retired entries and acquire a pooled signal *before*
        // locking `kernarg_ring` so lock ordering stays flat (`profile_ring` and `kernarg_ring`
        // are never nested).
        let prof_sig = if gpu_prof {
            self.drain_profile_ring_before_acquire();
            let sig = acquire_pooled_signal(
                &*self.backend,
                Some(&self.signal_pool),
                Some(&self.retired_signals),
                1,
            )?;
            pkt.completion_signal = sig.0;
            Some(sig)
        } else {
            None
        };

        let t0 = trace_enabled().then(Instant::now);
        let mut ring_guard = self.kernarg_ring.lock().expect("kernarg ring lock");
        let mut ring_wrapped = false;
        if active_meta.kernarg_segment_size > 0 {
            if ring_guard.is_none() {
                match alloc_kernarg_ring(&*self.backend, self.device_index) {
                    Ok(base) => {
                        *ring_guard = Some(KernargRing::new(base, KERNARG_RING_BYTES));
                    }
                    Err(e) => {
                        if let Some(sig) = prof_sig {
                            release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
                        }
                        return Err(e);
                    }
                }
            }
            let Some(ring) = ring_guard.as_mut() else {
                if let Some(sig) = prof_sig {
                    release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
                }
                return Ok(false);
            };
            if kernarg_bytes.len() > ring.max_block() {
                if let Some(sig) = prof_sig {
                    release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
                }
                return Ok(false);
            }
            let reserved = match ring.reserve(
                &*self.backend,
                &self.signal_pool,
                kernarg_bytes.len(),
                target_stream.queue_id,
            ) {
                Ok(Some(r)) => r,
                Ok(None) => {
                    if let Some(sig) = prof_sig {
                        release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
                    }
                    return Ok(false);
                }
                Err(e) => {
                    if let Some(sig) = prof_sig {
                        release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
                    }
                    return Err(e);
                }
            };
            let (ptr, wrapped) = reserved;
            ring_wrapped = wrapped;
            if let Err(e) = self
                .backend
                .copy_htod(self.device_index, ptr, kernarg_bytes)
            {
                if let Some(sig) = prof_sig {
                    release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
                }
                return Err(e.into());
            }
            pkt.kernarg_address = ptr;
        }

        let force_sys = async_system_fence_env();
        let need_sys_acquire = self.needs_sys_acquire.swap(false, Ordering::AcqRel);
        let acquire_scope = if force_sys || !already_dirty || ring_wrapped || need_sys_acquire {
            FenceScope::System
        } else {
            FenceScope::Agent
        };
        let release_scope =
            if force_sys || force_sys_release || self.publish_ipc_copy(&func.name, kernarg_bytes) {
                FenceScope::System
            } else {
                FenceScope::Agent
            };
        pkt.header = encode_aql_header(
            AqlPacketType::KernelDispatch,
            true,
            acquire_scope,
            release_scope,
        );

        if let Err(e) = self
            .backend
            .submit_aql_packet(target_stream.queue_id, &pkt.to_bytes())
        {
            if let Some(sig) = prof_sig {
                release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
            }
            return Err(e.into());
        }
        if !already_dirty {
            self.dirty_queues
                .lock()
                .expect("dirty queues lock")
                .insert(target_stream.queue_id);
        }
        drop(ring_guard);

        if let Some(sig) = prof_sig {
            let key = Self::make_profile_key(
                func,
                active_meta,
                grid_dim,
                block_dim,
                pkt.group_segment_size,
            );
            if let Ok(mut ring) = self.profile_ring.lock() {
                ring.push_back(PendingProfileSample {
                    sig,
                    queue_id: target_stream.queue_id,
                    key,
                });
            } else {
                release_pooled_signal(&*self.backend, Some(&self.signal_pool), sig);
            }
        }

        if let Some(start) = t0 {
            trace_log(
                "runtime",
                &format!(
                    "launch_kernel[async] name={} grid={:?} block={:?} lds={}B kernarg=[{}] submit_us={} queue={:?} dirty={already_dirty} wrapped={ring_wrapped} pending={need_sys_acquire} acquire={acquire_scope:?}",
                    func.name,
                    grid_dim,
                    block_dim,
                    pkt.group_segment_size,
                    format_hex_preview(kernarg_bytes, 24),
                    start.elapsed().as_micros(),
                    target_stream.queue_id
                ),
            );
        }
        Ok(true)
    }

    fn record_launch_and_maybe_promote(
        &self,
        func: &KernelFunction,
        orig_block_dim: [u32; 3],
        already_specialized: bool,
    ) -> Result<(), RuntimeError> {
        self.total_launches.fetch_add(1, Ordering::Relaxed);
        let threshold = self.promote_threshold.load(Ordering::Relaxed);
        let spec_threshold = threshold.max(3);
        let can_specialize = !already_specialized
            && func.ir_kernel.is_some()
            && self.has_external_llvm
            && amda_compiler::TierPolicy::from_env() != amda_compiler::TierPolicy::ForceTier0
            && !disable_blockdim_spec_env();

        if can_specialize {
            enum ObsState {
                Skip,
                NeedsSlowCheck { reached_threshold: bool },
            }
            let key = (func.handle, orig_block_dim);
            let state = {
                let mut obs = self
                    .blockdim_observations
                    .lock()
                    .expect("blockdim observations lock");
                match obs.get_mut(&key) {
                    Some(&mut u64::MAX) => ObsState::Skip,
                    Some(cnt) => {
                        *cnt = cnt.saturating_add(1);
                        if *cnt < spec_threshold {
                            ObsState::Skip
                        } else {
                            *cnt = u64::MAX;
                            ObsState::NeedsSlowCheck {
                                reached_threshold: true,
                            }
                        }
                    }
                    None => ObsState::NeedsSlowCheck {
                        reached_threshold: false,
                    },
                }
            };
            let should_specialize = match state {
                ObsState::Skip => false,
                ObsState::NeedsSlowCheck { reached_threshold } => {
                    let already_spec = self
                        .specialized_kernels
                        .lock()
                        .expect("specialized kernels lock");
                    let existing_for_handle = already_spec
                        .keys()
                        .filter(|&&(h, _)| h == func.handle)
                        .count();
                    let capped_or_present =
                        existing_for_handle >= 2 || already_spec.contains_key(&key);
                    let mut obs = self
                        .blockdim_observations
                        .lock()
                        .expect("blockdim observations lock");
                    if capped_or_present {
                        obs.insert(key, u64::MAX);
                        false
                    } else if reached_threshold {
                        true
                    } else if obs.contains_key(&key) {
                        false
                    } else {
                        let tracked = obs.keys().filter(|&&(h, _)| h == func.handle).count();
                        if tracked >= 4 {
                            false
                        } else {
                            let benefits = func.ir_kernel.as_ref().is_some_and(|ir_k| {
                                amda_compiler::kernel_benefits_from_blockdim_spec(
                                    ir_k,
                                    self.device_info.isa,
                                    orig_block_dim,
                                )
                            });
                            if !benefits {
                                obs.insert(key, u64::MAX);
                                false
                            } else if 1 >= spec_threshold {
                                obs.insert(key, u64::MAX);
                                true
                            } else {
                                obs.insert(key, 1);
                                false
                            }
                        }
                    }
                }
            };
            if should_specialize {
                if let Some(ir_kernel) = &func.ir_kernel {
                    if self.device_info.backend_name == "kfd" {
                        self.flush_dirty_queues()?;
                    }
                    let single_mod = IrModule {
                        target: self.device_info.isa,
                        kernels: vec![(**ir_kernel).clone()],
                    };
                    if let Ok(spec_art) = self.compiler.compile_ir_specialized(
                        &single_mod,
                        self.device_info.isa,
                        Some(orig_block_dim),
                    ) {
                        if let Ok(code_obj) = self
                            .backend
                            .load_code_object(self.device_index, &spec_art.hsaco)
                        {
                            if let Ok((new_handle, new_meta)) =
                                self.backend.get_kernel(code_obj, &func.name)
                            {
                                let wp_name = format!("{}{WARP_PACK64_SUFFIX}", func.name);
                                let (new_wp_handle, new_wp_lds) =
                                    match self.backend.get_kernel(code_obj, &wp_name) {
                                        Ok((h, wp_meta)) => {
                                            (Some(h), wp_meta.group_segment_fixed_size)
                                        }
                                        Err(_) => (None, 0),
                                    };
                                let tc2_name = format!("{}{TC2_SUFFIX}", func.name);
                                let (new_tc2_handle, new_tc2_meta) =
                                    match self.backend.get_kernel(code_obj, &tc2_name) {
                                        Ok((h, m)) => (Some(h), Some(m)),
                                        Err(_) => (None, None),
                                    };
                                let tc4_name = format!("{}{TC4_SUFFIX}", func.name);
                                let (new_tc4_handle, new_tc4_meta) =
                                    match self.backend.get_kernel(code_obj, &tc4_name) {
                                        Ok((h, m)) => (Some(h), Some(m)),
                                        Err(_) => (None, None),
                                    };
                                let inserted = {
                                    let mut sk = self
                                        .specialized_kernels
                                        .lock()
                                        .expect("specialized kernels lock");
                                    let existing_for_handle = sk
                                        .keys()
                                        .filter(|&&(h, _)| h == func.handle)
                                        .count();
                                    if existing_for_handle < 2 {
                                        if let Entry::Vacant(slot) =
                                            sk.entry((func.handle, orig_block_dim))
                                        {
                                            slot.insert(Arc::new(PromotedKernel {
                                                handle: new_handle,
                                                warp_packed_handle: new_wp_handle,
                                                warp_packed_lds_bytes: new_wp_lds,
                                                wg256_handle: None,
                                                wg256_meta: None,
                                                tc2_handle: new_tc2_handle,
                                                tc2_meta: new_tc2_meta,
                                                tc4_handle: new_tc4_handle,
                                                tc4_meta: new_tc4_meta,
                                                metadata: new_meta,
                                                code_object: code_obj,
                                            }));
                                            true
                                        } else {
                                            false
                                        }
                                    } else {
                                        false
                                    }
                                };
                                if inserted {
                                    self.has_specialized_kernels.store(true, Ordering::Release);
                                    self.needs_sys_acquire.store(true, Ordering::Release);
                                    let mut kt =
                                        self.kernel_tiers.lock().expect("kernel tiers lock");
                                    kt.entry(func.handle)
                                        .and_modify(|e| {
                                            e.0 += 1;
                                            e.1 = CompileTier::Tier1Optimizing;
                                        })
                                        .or_insert((spec_threshold, CompileTier::Tier1Optimizing));
                                    let mut st = self.tier_stats.lock().expect("tier stats lock");
                                    st.hot_promotions += 1;
                                    st.tier1_compiles += 1;
                                    return Ok(());
                                }
                            }
                            let _ = self.backend.unload_code_object(code_obj);
                        }
                    }
                }
            }
        }

        if func.tier != CompileTier::Tier0Fast {
            return Ok(());
        }
        let should_promote = {
            let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
            let entry = kt.entry(func.handle).or_insert((0, func.tier));
            entry.0 += 1;
            entry.1 == CompileTier::Tier0Fast && entry.0 >= threshold
        };

        if should_promote {
            if let Some(ir_kernel) = &func.ir_kernel {
                if self
                    .promoted_kernels
                    .lock()
                    .expect("promoted kernels lock")
                    .contains_key(&func.handle)
                {
                    return Ok(());
                }
                if self.device_info.backend_name == "kfd" {
                    self.flush_dirty_queues()?;
                }
                let single_mod = IrModule {
                    target: self.device_info.isa,
                    kernels: vec![(**ir_kernel).clone()],
                };
                let promoted = self.compiler.compile_ir_at_tier(
                    &single_mod,
                    self.device_info.isa,
                    CompileTier::Tier1Optimizing,
                )?;
                let code_obj = self
                    .backend
                    .load_code_object(self.device_index, &promoted.hsaco)?;
                let (new_handle, new_meta) = match self.backend.get_kernel(code_obj, &func.name) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = self.backend.unload_code_object(code_obj);
                        return Err(e.into());
                    }
                };
                let wp_name = format!("{}{WARP_PACK64_SUFFIX}", func.name);
                let (new_wp_handle, new_wp_lds) = match self.backend.get_kernel(code_obj, &wp_name)
                {
                    Ok((h, wp_meta)) => (Some(h), wp_meta.group_segment_fixed_size),
                    Err(_) => (None, 0),
                };
                let wg256_name = format!("{}{WG256_SUFFIX}", func.name);
                let (new_wg256_handle, new_wg256_meta) =
                    match self.backend.get_kernel(code_obj, &wg256_name) {
                        Ok((h, wg_meta)) => (Some(h), Some(wg_meta)),
                        Err(_) => (None, None),
                    };

                let inserted = {
                    let mut pk = self.promoted_kernels.lock().expect("promoted kernels lock");
                    let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
                    if let Some(kt_entry) = kt.get_mut(&func.handle) {
                        if let Entry::Vacant(slot) = pk.entry(func.handle) {
                            slot.insert(Arc::new(PromotedKernel {
                                handle: new_handle,
                                warp_packed_handle: new_wp_handle,
                                warp_packed_lds_bytes: new_wp_lds,
                                wg256_handle: new_wg256_handle,
                                wg256_meta: new_wg256_meta,
                                tc2_handle: None,
                                tc2_meta: None,
                                tc4_handle: None,
                                tc4_meta: None,
                                metadata: new_meta,
                                code_object: code_obj,
                            }));
                            kt_entry.1 = CompileTier::Tier1Optimizing;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
                if !inserted {
                    let _ = self.backend.unload_code_object(code_obj);
                    return Ok(());
                }
                self.has_promoted_kernels.store(true, Ordering::Release);
                self.needs_sys_acquire.store(true, Ordering::Release);

                let mut st = self.tier_stats.lock().expect("tier stats lock");
                st.hot_promotions += 1;
                st.tier1_compiles += 1;
            }
        }
        Ok(())
    }

    /// Instantiates an [`ExecutionGraph`] into an [`ExecutableGraph`] tied to this context,
    /// automatically applying cross-kernel IR fusion unless `AMDA_DISABLE_FUSION=1`.
    pub fn instantiate_graph(&self, graph: &ExecutionGraph) -> Result<ExecutableGraph, RuntimeError> {
        let enable_fusion = std::env::var("AMDA_DISABLE_FUSION").as_deref() != Ok("1");
        self.instantiate_graph_with_fusion(graph, enable_fusion)
    }

    fn promoted_snapshot(&self) -> PromotedKernelMap {
        self.promoted_kernels
            .lock()
            .expect("promoted kernels lock")
            .iter()
            .map(|(&k, v)| {
                (
                    k,
                    (
                        v.handle,
                        v.warp_packed_handle.map(|h| (h, v.warp_packed_lds_bytes)),
                        v.metadata.clone(),
                    ),
                )
            })
            .collect()
    }

    fn insert_promoted_from_code_object(
        &self,
        code_obj: CodeObjectId,
        entries: &[(KernelHandle, String, Arc<amda_compiler::IrKernel>)],
    ) -> usize {
        let mut resolved = Vec::with_capacity(entries.len());
        for (orig_handle, kname, _) in entries {
            let Ok((new_handle, new_meta)) = self.backend.get_kernel(code_obj, kname) else {
                continue;
            };
            let wp_name = format!("{kname}{WARP_PACK64_SUFFIX}");
            let (new_wp_handle, new_wp_lds) = match self.backend.get_kernel(code_obj, &wp_name) {
                Ok((h, wp_meta)) => (Some(h), wp_meta.group_segment_fixed_size),
                Err(_) => (None, 0),
            };
            let wg256_name = format!("{kname}{WG256_SUFFIX}");
            let (new_wg256_handle, new_wg256_meta) =
                match self.backend.get_kernel(code_obj, &wg256_name) {
                    Ok((h, wg_meta)) => (Some(h), Some(wg_meta)),
                    Err(_) => (None, None),
                };
            resolved.push((
                *orig_handle,
                new_handle,
                new_wp_handle,
                new_wp_lds,
                new_wg256_handle,
                new_wg256_meta,
                new_meta,
            ));
        }
        let mut inserted_count = 0usize;
        {
            let mut pk = self.promoted_kernels.lock().expect("promoted kernels lock");
            let mut kt = self.kernel_tiers.lock().expect("kernel tiers lock");
            for (
                orig_handle,
                new_handle,
                new_wp_handle,
                new_wp_lds,
                new_wg256_handle,
                new_wg256_meta,
                new_meta,
            ) in resolved
            {
                if let Entry::Vacant(slot) = pk.entry(orig_handle) {
                    slot.insert(Arc::new(PromotedKernel {
                        handle: new_handle,
                        warp_packed_handle: new_wp_handle,
                        warp_packed_lds_bytes: new_wp_lds,
                        wg256_handle: new_wg256_handle,
                        wg256_meta: new_wg256_meta,
                        tc2_handle: None,
                        tc2_meta: None,
                        tc4_handle: None,
                        tc4_meta: None,
                        metadata: new_meta,
                        code_object: code_obj,
                    }));
                    kt.entry(orig_handle)
                        .and_modify(|e| e.1 = CompileTier::Tier1Optimizing)
                        .or_insert((1, CompileTier::Tier1Optimizing));
                    inserted_count += 1;
                }
            }
        }
        if inserted_count > 0 {
            self.has_promoted_kernels.store(true, Ordering::Release);
            let mut st = self.tier_stats.lock().expect("tier stats lock");
            st.tier1_compiles += 1;
        } else {
            let _ = self.backend.unload_code_object(code_obj);
        }
        inserted_count
    }

    fn promote_tier0_batch(
        &self,
        candidates: Vec<(KernelHandle, String, Arc<amda_compiler::IrKernel>)>,
    ) -> Result<(), RuntimeError> {
        let mut batches: Vec<Vec<(KernelHandle, String, Arc<amda_compiler::IrKernel>)>> =
            Vec::new();
        let mut batch_names: Vec<HashSet<String>> = Vec::new();
        let mut seen_handles: HashSet<KernelHandle> = HashSet::new();
        {
            let kt = self.kernel_tiers.lock().expect("kernel tiers lock");
            let pk = self.promoted_kernels.lock().expect("promoted kernels lock");
            for (orig_handle, kname, ir_k) in candidates {
                if !seen_handles.insert(orig_handle) {
                    continue;
                }
                let needs_promo = !pk.contains_key(&orig_handle)
                    && kt
                        .get(&orig_handle)
                        .is_some_and(|&(_, tier)| tier == CompileTier::Tier0Fast);
                if !needs_promo {
                    continue;
                }
                // Keep distinct kernel names per batched IrModule so emitted LLVM IR never
                // collides on duplicate function definitions.
                if let Some(idx) = batch_names.iter().position(|names| !names.contains(&kname)) {
                    batch_names[idx].insert(kname.clone());
                    batches[idx].push((orig_handle, kname, ir_k));
                } else {
                    let mut names = HashSet::new();
                    names.insert(kname.clone());
                    batch_names.push(names);
                    batches.push(vec![(orig_handle, kname, ir_k)]);
                }
            }
        }
        if batches.is_empty() {
            return Ok(());
        }
        if self.device_info.backend_name == "kfd" {
            self.flush_dirty_queues()?;
        }
        for batch in batches {
            let batch_mod = IrModule {
                target: self.device_info.isa,
                kernels: batch.iter().map(|(_, _, ir_k)| (**ir_k).clone()).collect(),
            };
            match self.compiler.compile_ir_at_tier(
                &batch_mod,
                self.device_info.isa,
                CompileTier::Tier1Optimizing,
            ) {
                Ok(promoted) => {
                    if let Ok(code_obj) = self
                        .backend
                        .load_code_object(self.device_index, &promoted.hsaco)
                    {
                        let _ = self.insert_promoted_from_code_object(code_obj, &batch);
                    }
                }
                Err(_) => {
                    if !amda_compiler::tier1_has_external_llvm() {
                        // External LLVM unavailable (Core-Only mode): keep Tier 0 handles.
                        break;
                    }
                    // Single-kernel fallback if one kernel in the batch failed Tier-1 compilation.
                    for item in batch {
                        let single_mod = IrModule {
                            target: self.device_info.isa,
                            kernels: vec![(*item.2).clone()],
                        };
                        let Ok(promoted) = self.compiler.compile_ir_at_tier(
                            &single_mod,
                            self.device_info.isa,
                            CompileTier::Tier1Optimizing,
                        ) else {
                            continue;
                        };
                        if let Ok(code_obj) = self
                            .backend
                            .load_code_object(self.device_index, &promoted.hsaco)
                        {
                            let _ = self.insert_promoted_from_code_object(code_obj, &[item]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Instantiates an [`ExecutionGraph`] with explicit control over cross-kernel fusion.
    pub fn instantiate_graph_with_fusion(
        &self,
        graph: &ExecutionGraph,
        enable_fusion: bool,
    ) -> Result<ExecutableGraph, RuntimeError> {
        // For multi-kernel replay graphs (`>= 8` nodes, e.g. LLM token decode), pre-promote any
        // remaining Tier 0 kernels to Tier 1 LLVM in one batched module compile before baking AQL
        // packets so steady-state replay reaches peak deterministic throughput from Repetition #1
        // without K×3 subprocess overhead or background JIT jitter.
        if graph.node_count() >= 8
            && amda_compiler::TierPolicy::from_env() != amda_compiler::TierPolicy::ForceTier0
        {
            self.promote_tier0_batch(graph.tier0_promotion_candidates())?;
        }
        let promoted_snapshot = self.promoted_snapshot();
        let mmvq_table = self.mmvq_native_table();
        let mmq_table = self.mmq_native_table();
        let fattn_table = self.fattn_native_table();
        let mut lds_spiller = |h: KernelHandle,
                               m: &KernelMetadata,
                               ir: Option<&amda_compiler::IrKernel>,
                               smem: u32,
                               ka: &[u8]| {
            self.lds_spill_raw(h, m, ir, smem, ka)
        };
        let exec = graph.instantiate_from_context(
            Arc::clone(&self.backend),
            Arc::clone(&self.memory),
            &self.compiler,
            self.device_info.isa,
            self.device_index,
            self.device_info.features.compute_units,
            enable_fusion,
            &promoted_snapshot,
            mmvq_table,
            mmq_table,
            fattn_table,
            Arc::clone(&self.dirty_queues),
            Arc::clone(&self.signal_pool),
            Some(Arc::clone(&self.graph_aux_channel)),
            Some(&mut lds_spiller),
        )?;
        if exec.fused_pairs() > 0 {
            let mut st = self.tier_stats.lock().expect("tier stats lock");
            st.hot_promotions += exec.fused_pairs() as u64;
            st.tier1_compiles += exec.fused_pairs() as u64;
        }
        Ok(exec)
    }

    /// Non-blocking in-place graph executable update probe (`Ok(None)` when ring-wrap sync or
    /// non-USERPTR copy is needed so callers holding outer locks can retry unlocked).
    pub fn try_update_graph_in_place_nonblocking(
        &self,
        exec: &ExecutableGraph,
        new_graph: &ExecutionGraph,
    ) -> Result<Option<bool>, RuntimeError> {
        {
            let pk = self.promoted_kernels.lock().expect("promoted kernels lock");
            if exec.try_fast_noop_update(new_graph, |kh| pk.get(&kh).map(|p| p.handle)) {
                return Ok(Some(true));
            }
        }
        let promoted = self.promoted_snapshot();
        exec.try_update_in_place_with_promoted(new_graph, Some(&promoted), true)
    }

    /// Updates `exec` in place to match `new_graph` when topology and kernel handles match.
    pub fn try_update_graph_in_place(
        &self,
        exec: &ExecutableGraph,
        new_graph: &ExecutionGraph,
    ) -> Result<bool, RuntimeError> {
        {
            let pk = self.promoted_kernels.lock().expect("promoted kernels lock");
            if exec.try_fast_noop_update(new_graph, |kh| pk.get(&kh).map(|p| p.handle)) {
                return Ok(true);
            }
        }
        let promoted = self.promoted_snapshot();
        Ok(exec
            .try_update_in_place_with_promoted(new_graph, Some(&promoted), false)?
            .unwrap_or(false))
    }

    /// Replays an [`ExecutableGraph`] on `stream` (or the context's default stream).
    pub fn launch_graph(
        &self,
        exec: &ExecutableGraph,
        stream: Option<Stream>,
    ) -> Result<(), RuntimeError> {
        let t0 = trace_enabled().then(Instant::now);
        let res = exec.launch(stream.unwrap_or_else(|| self.default_stream()));
        if let Some(start) = t0 {
            trace_log(
                "runtime",
                &format!(
                    "launch_graph steps={} status={} dt_us={}",
                    exec.step_count(),
                    if res.is_ok() { "ok" } else { "err" },
                    start.elapsed().as_micros()
                ),
            );
        }
        res
    }
}

impl Context {
    /// Metadata comes from the native object, including its actual scratch usage.
    pub fn registered_attention_kernel(&self) -> Option<&KernelFunction> {
        if self.device_info.isa != amda_elf::IsaTarget::Gfx1201
            || self.device_info.backend_name != "kfd"
            || std::env::var("AMDA_DISABLE_NATIVE_FATTN").as_deref() == Ok("1")
        {
            return None;
        }
        self.prefill.get(
            self,
            amda_compiler::ggml_prefill::Module::MaskedAttention,
            "amda_ggml_wmma128",
        )
    }

    /// Attempt a validated, uncaptured GGML prefill without compiling the PTX fallback.
    /// The AOT object is loaded once per hardware context.
    pub fn try_registered_attention(
        &self,
        gqa4: bool,
        raw: &[u8; 256],
        grid: [u32; 3],
        block: [u32; 3],
        stream: Stream,
    ) -> Result<bool, RuntimeError> {
        let Some((spec, fixup)) = crate::prefill::direct(gqa4, raw, grid, block) else {
            return Ok(false);
        };
        let Some(func) = self.registered_attention_kernel() else {
            return Ok(false);
        };
        self.launch_kernel(func, spec.grid, spec.block, 0, Some(stream), &[raw])?;
        if let Some((dst, parts)) = fixup {
            let [x, y] = if gqa4 { [16, 4] } else { [32, 2] };
            let grid = [spec.grid[0] * spec.grid[1] / 4, x, y];
            self.direct_fixups.lock().expect("direct fixups lock").insert(
                stream.queue_id,
                crate::prefill::UniformFixup { dst, parts, grid },
            );
        }
        Ok(true)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let _ = self.synchronize();
        self.drain_profile_ring_wait_all();
        if let Ok(mut ch) = self.graph_aux_channel.lock() {
            ch.destroy(&*self.backend);
        }
        if let Ok(mut ring) = self.kernarg_ring.lock() {
            if let Some(mut r) = ring.take() {
                r.drain(&*self.backend, &self.signal_pool);
                let _ = self.backend.free_vram(self.device_index, r.base());
            }
        }
        if let Ok(mut im) = self.internal_module.lock() {
            if let Some(m) = im.take() {
                if let Ok(module) = Arc::try_unwrap(m) {
                    let (_, lazy_objs) = module.drain_lazy_resources();
                    for obj in lazy_objs {
                        let _ = self.backend.unload_code_object(obj);
                    }
                    if module.code_object.0 != 0 {
                        let _ = self.backend.unload_code_object(module.code_object);
                    }
                }
            }
        }
        if let Ok(mut ibm) = self.internal_byte_module.lock() {
            if let Some(m) = ibm.take() {
                if let Ok(module) = Arc::try_unwrap(m) {
                    let (_, lazy_objs) = module.drain_lazy_resources();
                    for obj in lazy_objs {
                        let _ = self.backend.unload_code_object(obj);
                    }
                    if module.code_object.0 != 0 {
                        let _ = self.backend.unload_code_object(module.code_object);
                    }
                }
            }
        }
        if let Ok(mut mt) = self.mmvq_table.lock() {
            if let Some(Some(table)) = mt.take() {
                if let Ok(unique) = Arc::try_unwrap(table) {
                    if unique.code_object.0 != 0 {
                        let _ = self.backend.unload_code_object(unique.code_object);
                    }
                }
            }
        }
        if let Ok(mut mt) = self.mmq_table.lock() {
            if let Some(Some(table)) = mt.take() {
                if let Ok(unique) = Arc::try_unwrap(table) {
                    if unique.code_object.0 != 0 {
                        let _ = self.backend.unload_code_object(unique.code_object);
                    }
                }
            }
        }
        std::mem::take(&mut self.prefill).unload(self);
        if let Some(Some(tbl)) = self.softmax_w64_table.take() {
            let _ = self.unload_module(tbl.module);
        }
        self.drop_lds_spill();
        if let Ok(mut ft) = self.fattn_table.lock() {
            if let Some(Some(table)) = ft.take() {
                if let Ok(unique) = Arc::try_unwrap(table) {
                    if unique.code_object.0 != 0 {
                        let _ = self.backend.unload_code_object(unique.code_object);
                    }
                }
            }
        }
        if let Ok(mut pk) = self.promoted_kernels.lock() {
            let mut unloaded = HashSet::new();
            for (_, promoted) in pk.drain() {
                if unloaded.insert(promoted.code_object) {
                    let _ = self.backend.unload_code_object(promoted.code_object);
                }
            }
        }
        for va in self.vmm.drain_pool_backed_vas() {
            let _ = self.memory.free(&*self.backend, self.device_index, va);
        }
        if let Ok(mut hr) = self.htod_ring.lock() {
            if let Some(mut h) = hr.take() {
                h.ring.drain(&*self.backend, &self.signal_pool);
                if h.is_gtt_bo {
                    let _ = self.backend.free_vram(self.device_index, h.gpu_va);
                } else {
                    let _ = self.backend.unregister_userptr(self.device_index, h.gpu_va);
                    // SAFETY: `h.host_ptr` was allocated with `alloc_isolated_host_pages` and just unregistered.
                    unsafe { free_isolated_host_pages(h.host_ptr, h.size, h.layout) };
                }
            }
        }
        if let Ok(mut ds) = self.dtoh_staging.lock() {
            if let Some(staging) = ds.take() {
                if staging.is_gtt_bo {
                    let _ = self.backend.free_vram(self.device_index, staging.gpu_va);
                } else {
                    let _ = self
                        .backend
                        .unregister_userptr(self.device_index, staging.gpu_va);
                    // SAFETY: `staging.host_ptr` was allocated with `alloc_isolated_host_pages` and just unregistered.
                    unsafe {
                        free_isolated_host_pages(staging.host_ptr, staging.size, staging.layout)
                    };
                }
            }
        }
        if let Ok(mut umap) = self.userptr_mappings.lock() {
            for (gpu_ptr, _) in umap.drain() {
                let _ = self.backend.unregister_userptr(self.device_index, gpu_ptr);
            }
            self.userptr_count.store(0, Ordering::Release);
        }
        let _ = self.memory.trim(&*self.backend, self.device_index);
        if let Ok(mut pool) = self.signal_pool.lock() {
            for sig in pool.drain(..) {
                let _ = self.backend.destroy_signal(sig);
            }
        }
        if let Ok(mut ret) = self.retired_signals.lock() {
            for entry in ret.drain(..) {
                let mut all_waiters_done = true;
                for w in entry.waiter_done {
                    if self.backend.signal_load(w).is_ok_and(|v| v <= 0) {
                        let _ = self.backend.destroy_signal(w);
                    } else {
                        all_waiters_done = false;
                    }
                }
                if all_waiters_done && self.backend.signal_load(entry.sig).is_ok_and(|v| v <= 0) {
                    let _ = self.backend.destroy_signal(entry.sig);
                }
            }
        }
        if let Ok(mut fq) = self.free_queues.lock() {
            for qid in fq.drain(..) {
                let _ = self.backend.destroy_queue(qid);
            }
        }
        let _ = self.backend.destroy_queue(self.default_queue);
    }
}

fn decode_ggml_quantize_q8_1_f32_eager(
    metadata: &KernelMetadata,
    ir_kernel: Option<&IrKernel>,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    kernarg_bytes: &[u8],
) -> Option<([u32; 3], [u32; 3], Vec<u8>)> {
    if grid_dim[2] != 1 || block_dim != [256, 1, 1] {
        return None;
    }
    let map = fingerprint_ggml_quantize_q8_1(&metadata.name, metadata, ir_kernel)?;
    let read_u32 = |off: usize| -> Option<u32> {
        let s = kernarg_bytes.get(off..off.checked_add(4)?)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let read_u64 = |off: usize| -> Option<u64> {
        let s = kernarg_bytes.get(off..off.checked_add(8)?)?;
        Some(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };
    let a = &metadata.args;
    let x_ptr = read_u64(a[map.x_idx].offset as usize)?;
    let vy_ptr = read_u64(a[map.vy_idx].offset as usize)?;
    let ne00_i64 = read_u64(a[map.ne00_idx].offset as usize)? as i64;
    let s01 = read_u64(a[map.ne00_idx + 1].offset as usize)? as i64;
    let ne0_i64 = read_u64(a[map.ne0_idx].offset as usize)? as i64;
    let ne1 = read_u32(a[map.ne1_idx].offset as usize)?;
    let ne2_z = read_u32(a[map.ne2_u3_idx].offset as usize + 8)?;
    if x_ptr == 0
        || vy_ptr == 0
        || (x_ptr & 3) != 0
        || (vy_ptr & 3) != 0
        || ne00_i64 <= 0
        || ne00_i64 > i64::from(u32::MAX)
        || ne0_i64 < ne00_i64
        || ne0_i64 > i64::from(u32::MAX)
        || ne1 == 0
        || grid_dim[1] != ne1
        || ne2_z != 1
        || (ne1 > 1 && s01 < ne00_i64)
    {
        return None;
    }
    let ne00 = ne00_i64 as u32;
    let ne0 = ne0_i64 as u64;
    if !ne00.is_multiple_of(32)
        || !ne0.is_multiple_of(32)
        || u64::from(grid_dim[0]).saturating_mul(256) < u64::from(ne00)
    {
        return None;
    }
    let x_len = if ne1 <= 1 {
        u64::from(ne00).saturating_mul(4)
    } else {
        u64::from(ne1.saturating_sub(1))
            .saturating_mul(s01.max(0) as u64)
            .saturating_add(u64::from(ne00))
            .saturating_mul(4)
    };
    let vy_len = u64::from(ne1)
        .saturating_mul(ne0.div_ceil(32))
        .saturating_mul(36);
    let x_end = x_ptr.checked_add(x_len)?;
    let vy_end = vy_ptr.checked_add(vy_len)?;
    if x_ptr < vy_end && vy_ptr < x_end {
        return None;
    }
    let n_blks_row = (ne0 / 32) as u32;
    let s01_elems = if ne1 <= 1 { 0 } else { s01.max(0) as u64 };
    let ka = pack_ggml_quantize_q8_1_f32_kernargs(x_ptr, vy_ptr, s01_elems, ne00, ne1, n_blks_row);
    Some((
        [n_blks_row.div_ceil(8), ne1, 1],
        [GGML_QUANTIZE_Q8_1_F32_THREADS, 1, 1],
        ka.to_vec(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_elf::{KernelArgMetadata, ValueKind};

    #[test]
    fn eager_quantize_q8_1_f32_decoder_handles_live_shapes_and_guards() {
        let arg = |name: &str, offset: u32, size: u32, is_ptr: bool| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if is_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        };
        let meta = KernelMetadata {
            name: "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3".to_owned(),
            symbol: "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3.kd".to_owned(),
            kernarg_segment_size: 80,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: vec![
                arg("x", 0, 8, true),
                arg("vy", 8, 8, true),
                arg("ne00", 16, 8, false),
                arg("s01", 24, 8, false),
                arg("s02", 32, 8, false),
                arg("s03", 40, 8, false),
                arg("ne0", 48, 8, false),
                arg("ne1", 56, 4, false),
                arg("ne2", 60, 12, false),
            ],
        };
        let pack = |x: u64, vy: u64, ne00: i64, s01: i64, ne0: i64, ne1: u32, ne2_z: u32| {
            let mut ka = vec![0u8; 80];
            ka[0..8].copy_from_slice(&x.to_le_bytes());
            ka[8..16].copy_from_slice(&vy.to_le_bytes());
            ka[16..24].copy_from_slice(&ne00.to_le_bytes());
            ka[24..32].copy_from_slice(&s01.to_le_bytes());
            ka[48..56].copy_from_slice(&ne0.to_le_bytes());
            ka[56..60].copy_from_slice(&ne1.to_le_bytes());
            ka[68..72].copy_from_slice(&ne2_z.to_le_bytes());
            ka
        };

        for (gx, ne00, ne0, ne1) in [
            (8u32, 2048i64, 2048i64, 1u32),
            (2, 512, 512, 1),
            (32, 8192, 8192, 1),
            (2, 512, 512, 8),
        ] {
            let ka = pack(0x10_0000, 0x20_0000, ne00, ne00, ne0, ne1, 1);
            let (ng, nb, nka) =
                decode_ggml_quantize_q8_1_f32_eager(&meta, None, [gx, ne1, 1], [256, 1, 1], &ka)
                    .expect("valid live shape");
            assert_eq!(ng, [(ne0 as u32 / 32).div_ceil(8), ne1, 1]);
            assert_eq!(nb, [GGML_QUANTIZE_Q8_1_F32_THREADS, 1, 1]);
            assert_eq!(
                nka,
                pack_ggml_quantize_q8_1_f32_kernargs(
                    0x10_0000,
                    0x20_0000,
                    if ne1 <= 1 { 0 } else { ne00 as u64 },
                    ne00 as u32,
                    ne1,
                    (ne0 / 32) as u32,
                )
            );
        }

        // Guards: overlap, unaligned ptr, ne2_z != 1, non-multiple of 32, bad block dim.
        assert!(decode_ggml_quantize_q8_1_f32_eager(
            &meta,
            None,
            [2, 1, 1],
            [256, 1, 1],
            &pack(0x10_0000, 0x10_0100, 512, 512, 512, 1, 1),
        )
        .is_none());
        assert!(decode_ggml_quantize_q8_1_f32_eager(
            &meta,
            None,
            [2, 1, 1],
            [256, 1, 1],
            &pack(0x10_0002, 0x20_0000, 512, 512, 512, 1, 1),
        )
        .is_none());
        assert!(decode_ggml_quantize_q8_1_f32_eager(
            &meta,
            None,
            [2, 1, 1],
            [256, 1, 1],
            &pack(0x10_0000, 0x20_0000, 512, 512, 512, 1, 2),
        )
        .is_none());
        assert!(decode_ggml_quantize_q8_1_f32_eager(
            &meta,
            None,
            [2, 1, 1],
            [256, 1, 1],
            &pack(0x10_0000, 0x20_0000, 500, 500, 512, 1, 1),
        )
        .is_none());
        assert!(decode_ggml_quantize_q8_1_f32_eager(
            &meta,
            None,
            [2, 1, 1],
            [128, 1, 1],
            &pack(0x10_0000, 0x20_0000, 512, 512, 512, 1, 1),
        )
        .is_none());
    }

    #[test]
    fn batched_tier0_promotion_shares_code_object_and_tracks_tiers() {
        let backend: Arc<dyn DeviceBackend> =
            Arc::new(MockBackend::with_isa(amda_elf::IsaTarget::Gfx942));
        let rt = Runtime::with_backend(backend);
        let ctx = rt.create_context(0).expect("create context");

        let mk_ir = |name: &str| {
            let ptx = format!(
                ".version 7.0\n.target sm_80\n.address_size 64\n\
                 .visible .entry {name}(.param .u64 p_out) {{\n\
                 \x20 .reg .u64 %rd1;\n\
                 \x20 .reg .f32 %f1;\n\
                 \x20 ld.param.u64 %rd1, [p_out];\n\
                 \x20 mov.f32 %f1, 0f3f800000;\n\
                 \x20 st.global.f32 [%rd1], %f1;\n\
                 \x20 ret;\n\
                 }}\n"
            );
            let parsed = amda_compiler::parse_ptx(&ptx).expect("parse ptx");
            let ir = amda_compiler::lower_ptx_to_ir(&parsed, amda_elf::IsaTarget::Gfx942)
                .expect("lower ptx");
            Arc::new(ir.kernels.into_iter().next().expect("kernel"))
        };

        let k_a = mk_ir("batch_promo_a");
        let k_b = mk_ir("batch_promo_b");
        let k_a_dup_name = mk_ir("batch_promo_a");
        let h_a = KernelHandle(9001);
        let h_b = KernelHandle(9002);
        let h_a_dup = KernelHandle(9003);

        {
            let mut kt = ctx.kernel_tiers.lock().expect("kernel tiers lock");
            kt.insert(h_a, (1, CompileTier::Tier0Fast));
            kt.insert(h_b, (1, CompileTier::Tier0Fast));
            kt.insert(h_a_dup, (1, CompileTier::Tier0Fast));
        }

        // Duplicate orig_handle (h_a) is deduplicated; colliding kname (h_a_dup) splits into a 2nd batch.
        ctx.promote_tier0_batch(vec![
            (h_a, "batch_promo_a".to_owned(), Arc::clone(&k_a)),
            (h_a, "batch_promo_a".to_owned(), Arc::clone(&k_a)),
            (h_b, "batch_promo_b".to_owned(), Arc::clone(&k_b)),
            (h_a_dup, "batch_promo_a".to_owned(), k_a_dup_name),
        ])
        .expect("batched promotion");

        let pk = ctx.promoted_kernels.lock().expect("promoted kernels lock");
        assert_eq!(pk.len(), 3);
        let p_a = pk.get(&h_a).expect("h_a promoted");
        let p_b = pk.get(&h_b).expect("h_b promoted");
        let p_dup = pk.get(&h_a_dup).expect("h_a_dup promoted");
        // Distinct-name kernels share a single batched CodeObjectId.
        assert_eq!(p_a.code_object, p_b.code_object);
        assert_ne!(p_a.handle, p_b.handle);
        // Colliding-name kernel went into its own follow-up batch.
        assert_ne!(p_dup.code_object, p_a.code_object);
        drop(pk);

        let kt = ctx.kernel_tiers.lock().expect("kernel tiers lock");
        assert_eq!(kt.get(&h_a).map(|e| e.1), Some(CompileTier::Tier1Optimizing));
        assert_eq!(kt.get(&h_b).map(|e| e.1), Some(CompileTier::Tier1Optimizing));
        assert_eq!(
            kt.get(&h_a_dup).map(|e| e.1),
            Some(CompileTier::Tier1Optimizing)
        );
        drop(kt);

        assert_eq!(ctx.tier_stats().tier1_compiles, 2);
    }

    #[test]
    fn m14p2_resolve_warp_pack_launch_static_and_dynamic_lds() {
        // Static LDS (shared_mem == 0) passes pre-doubled wp_lds.
        assert_eq!(
            resolve_warp_pack_launch([8, 2, 1], [32, 1, 1], 0, 512),
            Some(([4, 2, 1], [64, 1, 1], 512))
        );
        // Dynamic .extern .shared (wp_lds == 0) aligns up to 16 B and doubles.
        assert_eq!(
            resolve_warp_pack_launch([10, 1, 1], [32, 1, 1], 20, 0),
            Some(([5, 1, 1], [64, 1, 1], 64))
        );
        assert_eq!(
            resolve_warp_pack_launch([4, 1, 1], [32, 1, 1], 16_384, 0),
            Some(([2, 1, 1], [64, 1, 1], 32_768))
        );
        // Reject > 16 KiB dynamic LDS.
        assert_eq!(
            resolve_warp_pack_launch([4, 1, 1], [32, 1, 1], 16_385, 0),
            None
        );
        // Reject mixed static + dynamic LDS.
        assert_eq!(
            resolve_warp_pack_launch([4, 1, 1], [32, 1, 1], 64, 128),
            None
        );
        // Reject odd grid_dim.x or non-[32,1,1] block_dim.
        assert_eq!(resolve_warp_pack_launch([3, 1, 1], [32, 1, 1], 0, 0), None);
        assert_eq!(resolve_warp_pack_launch([4, 1, 1], [64, 1, 1], 0, 0), None);
    }

    #[test]
    fn m14p3_resolve_tc_coarsen_launch_thresholds() {
        // Default mode (`allow_small = false`): tc4 at grid >= min(cus*8, 4096) (= 2432 on 304 CUs).
        assert_eq!(
            resolve_tc_coarsen_launch([4096, 1, 1], [128, 1, 1], 0, 304, true, true, false),
            Some((4, [1024, 1, 1], [256, 1, 1]))
        );
        assert_eq!(
            resolve_tc_coarsen_launch([2432, 1, 1], [128, 1, 1], 0, 304, true, true, false),
            Some((4, [608, 1, 1], [256, 1, 1]))
        );
        assert_eq!(
            resolve_tc_coarsen_launch([512, 1, 1], [128, 1, 1], 0, 304, true, true, false),
            None
        );
        assert_eq!(
            resolve_tc_coarsen_launch([8192, 1, 1], [128, 1, 1], 0, 304, true, true, false),
            Some((4, [2048, 1, 1], [256, 1, 1]))
        );
        assert_eq!(
            resolve_tc_coarsen_launch([11264, 1, 1], [128, 1, 1], 0, 304, true, true, false),
            Some((4, [2816, 1, 1], [256, 1, 1]))
        );
        assert_eq!(
            resolve_tc_coarsen_launch([1024, 1, 1], [128, 1, 1], 0, 304, true, true, false),
            None
        );
        // Opt-in all (`allow_small = true`): MI300X (304 CUs) triggers tc4 >= 1216 and tc2 >= 608.
        assert_eq!(
            resolve_tc_coarsen_launch([4096, 1, 1], [128, 1, 1], 0, 304, true, true, true),
            Some((4, [1024, 1, 1], [256, 1, 1]))
        );
        assert_eq!(
            resolve_tc_coarsen_launch([610, 1, 1], [128, 1, 1], 0, 304, true, true, true),
            Some((2, [305, 1, 1], [128, 1, 1]))
        );
        assert_eq!(
            resolve_tc_coarsen_launch([606, 1, 1], [128, 1, 1], 0, 304, true, true, true),
            None
        );
        // Non-zero shared_mem, 2D/3D grid, or non-[128,1,1] block_dim never coarsens.
        assert_eq!(
            resolve_tc_coarsen_launch([11264, 1, 1], [128, 1, 1], 16, 304, true, true, true),
            None
        );
        assert_eq!(
            resolve_tc_coarsen_launch([11264, 2, 1], [128, 1, 1], 0, 304, true, true, true),
            None
        );
        assert_eq!(
            resolve_tc_coarsen_launch([11264, 1, 1], [256, 1, 1], 0, 304, true, true, true),
            None
        );
    }

    #[test]
    fn rank1_event_record_scopes_release_fence_by_userptr() {
        use amda_hal::decode_aql_header;

        struct BarrierCaptureBackend {
            inner: MockBackend,
            barriers: Mutex<Vec<(bool, FenceScope, FenceScope)>>,
        }

        impl DeviceBackend for BarrierCaptureBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, s, a)
            }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, p)
            }
            fn register_userptr(
                &self,
                d: usize,
                host_ptr: *mut u8,
                size: usize,
            ) -> Result<u64, HalError> {
                self.inner.register_userptr(d, host_ptr, size)
            }
            fn unregister_userptr(&self, d: usize, gpu_ptr: u64) -> Result<(), HalError> {
                self.inner.unregister_userptr(d, gpu_ptr)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                self.inner.load_code_object(d, hsaco)
            }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> {
                self.inner.unload_code_object(o)
            }
            fn get_kernel(
                &self,
                o: CodeObjectId,
                name: &str,
            ) -> Result<(KernelHandle, KernelMetadata), HalError> {
                self.inner.get_kernel(o, name)
            }
            fn create_queue(&self, d: usize, s: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, s)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, iv: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(iv)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> {
                self.inner.signal_wait(s, exp)
            }
            fn submit_aql_packet(&self, q: QueueId, pkt: &[u8; 64]) -> Result<(), HalError> {
                let (pt, barrier, acq, rel) =
                    decode_aql_header(u16::from_le_bytes([pkt[0], pkt[1]]));
                if pt == AqlPacketType::BarrierAnd as u8 {
                    self.barriers.lock().unwrap().push((barrier, acq, rel));
                }
                self.inner.submit_aql_packet(q, pkt)
            }
        }

        let backend = Arc::new(BarrierCaptureBackend {
            inner: MockBackend::with_isa(amda_elf::IsaTarget::Gfx942),
            barriers: Mutex::new(Vec::new()),
        });
        let rt = crate::Runtime::with_backend(backend.clone());
        let ctx = rt.create_context(0).unwrap();
        let ev = ctx.create_event(0).unwrap();

        // Explicit system scope helper still emits FenceScope::System.
        ev.record_with_pool_scope(
            &*backend,
            ctx.default_stream(),
            None,
            None,
            FenceScope::System,
        )
        .unwrap();
        assert_eq!(
            *backend.barriers.lock().unwrap().last().unwrap(),
            (true, FenceScope::None, FenceScope::System)
        );

        // Default Context::record_event without userptr mappings skips system flush.
        ctx.record_event(&ev, None).unwrap();
        assert_eq!(
            *backend.barriers.lock().unwrap().last().unwrap(),
            (true, FenceScope::None, FenceScope::None)
        );

        // Registering a USERPTR restores FenceScope::System until unregistered.
        let mut host = vec![0u8; 4096];
        let gpu_va = ctx.register_userptr(host.as_mut_ptr(), host.len()).unwrap();
        ctx.record_event(&ev, None).unwrap();
        assert_eq!(
            *backend.barriers.lock().unwrap().last().unwrap(),
            (true, FenceScope::None, FenceScope::System)
        );
        ctx.unregister_userptr(gpu_va).unwrap();
        ctx.record_event(&ev, None).unwrap();
        assert_eq!(
            *backend.barriers.lock().unwrap().last().unwrap(),
            (true, FenceScope::None, FenceScope::None)
        );
    }

    #[test]
    fn non_blocking_streams_skip_implicit_cross_stream_flushes() {
        let backend = Arc::new(MockBackend::with_isa(amda_elf::IsaTarget::Gfx942));
        let rt = crate::Runtime::with_backend(backend);
        let ctx = rt.create_context(0).unwrap();

        let default_s = ctx.default_stream();
        let nb_s = ctx.create_stream(CU_STREAM_NON_BLOCKING).unwrap();
        let blk_s = ctx.create_stream(0).unwrap();

        // Mark default stream dirty.
        ctx.dirty_queues.lock().unwrap().insert(default_s.queue_id);

        // Non-blocking stream must NOT flush default stream.
        assert!(!ctx.flush_conflicting_queues_for(nb_s).unwrap());
        assert!(ctx.dirty_queues.lock().unwrap().contains(&default_s.queue_id));

        // Mark non-blocking stream dirty; default stream must NOT flush nb_s.
        ctx.dirty_queues.lock().unwrap().insert(nb_s.queue_id);
        assert!(ctx.flush_conflicting_queues_for(default_s).unwrap());
        assert!(ctx.dirty_queues.lock().unwrap().contains(&nb_s.queue_id));
        assert!(ctx.dirty_queues.lock().unwrap().contains(&default_s.queue_id));

        // A second blocking stream (flags == 0) flushes default_s, while leaving nb_s dirty.
        assert!(!ctx.flush_conflicting_queues_for(blk_s).unwrap());
        {
            let dq = ctx.dirty_queues.lock().unwrap();
            assert!(!dq.contains(&default_s.queue_id));
            assert!(dq.contains(&nb_s.queue_id));
        }

        ctx.destroy_stream(nb_s).unwrap();
        ctx.destroy_stream(blk_s).unwrap();
    }

    #[test]
    fn dtod_byte_kernel_ptx_parses_and_alignment_predicate_handles_edges() {
        let ptx = amda_compiler::ptx::parse_ptx(DTOD_BYTE_KERNEL_PTX).expect("parse byte PTX");
        let ir = amda_compiler::ir::lower_ptx_to_ir(&ptx, amda_elf::IsaTarget::Gfx942)
            .expect("lower byte PTX to IR");
        let names: Vec<&str> = ir.kernels.iter().map(|k| k.name.as_str()).collect();
        assert!(names.contains(&DTOD_U8_KERNEL_NAME), "got {names:?}");
        assert!(names.contains(&MEMSET_D8_KERNEL_NAME), "got {names:?}");

        assert!(!Context::copy_needs_byte_kernel(0x1000, 0x2000, 16));
        assert!(!Context::copy_needs_byte_kernel(0x1004, 0x2008, 4));
        assert!(Context::copy_needs_byte_kernel(0x1000, 0x2000, 1));
        assert!(Context::copy_needs_byte_kernel(0x1000, 0x2000, 3));
        assert!(Context::copy_needs_byte_kernel(0x1001, 0x2000, 4));
        assert!(Context::copy_needs_byte_kernel(0x1000, 0x2002, 4));
        assert!(Context::copy_needs_byte_kernel(0x1000, 0x2000, 6));
    }
}
