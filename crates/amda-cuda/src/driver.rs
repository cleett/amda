//! CUDA Driver API (`cu*`) C ABI exports and global handle state.

#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use crate::types::{
    CUcontext, CUdevResource, CUdevResourceDesc, CUdevResourceType, CUdevSmResource, CUdevice,
    CUdeviceptr, CUdevprop, CUevent, CUfunction, CUgraph, CUgraphExec, CUgraphNode, CUgreenCtx,
    CUipcEventHandle, CUipcMemHandle, CUkernel, CUlibrary, CUlinkState, CUmemAccessDesc,
    CUmemAccess_flags, CUmemAllocationGranularity_flags, CUmemAllocationHandleType,
    CUmemAllocationProp, CUmemAllocationType, CUmemGenericAllocationHandle, CUmemLocation,
    CUmemLocationType, CUmemoryPool, CUmodule, CUoccupancyB2DSize, CUresult, CUstream, CUuuid,
    CudaKernelNodeParams, CU_DEV_RESOURCE_TYPE_SM, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT,
    CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
    CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH,
    CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST, CU_DEVICE_ATTRIBUTE_ECC_ENABLED,
    CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, CU_DEVICE_ATTRIBUTE_GPU_OVERLAP,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED, CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_INTEGRATED, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_PITCH, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD,
    CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
    CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO,
    CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED, CU_DEVICE_ATTRIBUTE_TCC_DRIVER,
    CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT,
    CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, CU_DEVICE_ATTRIBUTE_WARP_SIZE,
    CU_FUNC_ATTRIBUTE_BINARY_VERSION, CU_FUNC_ATTRIBUTE_CACHE_MODE_CA,
    CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    CU_FUNC_ATTRIBUTE_PTX_VERSION, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CU_MEMORYTYPE_DEVICE,
    CU_MEMORYTYPE_HOST, CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE, CU_POINTER_ATTRIBUTE_CONTEXT,
    CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, CU_POINTER_ATTRIBUTE_DEVICE_POINTER,
    CU_POINTER_ATTRIBUTE_HOST_POINTER, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
};
use amda_compiler::error::CompileError;
use amda_compiler::fatbin::{FATBIN_MAGIC, FATBIN_WRAPPER_MAGIC, HIP_FATBIN_WRAPPER_MAGIC};
use amda_compiler::lds_spill::LDS_SPILL_MAX_SHARED_BYTES;
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::{parse_cuda_arch_override, DeviceInfo, HalError};
use amda_runtime::{
    pack_kernargs, trace_enabled, trace_log, AliasStats, Context, Event, ExecutableGraph,
    ExecutionGraph, KernelFunction, LoadedModule, Runtime, RuntimeError, Stream, VmmAccessProt,
    VMM_GRANULARITY,
};
use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};

const CUDA_DRIVER_VERSION: c_int = 13050;
const CUDA_CONTEXT_API_VERSION: c_uint = 12000;
const VMM_RECOMMENDED_GRANULARITY: usize = 2 * 1024 * 1024;
static WARNED_NO_PTX: AtomicBool = AtomicBool::new(false);
static WARNED_INVALID_IMAGE: AtomicBool = AtomicBool::new(false);
static WARNED_EXPORT_TABLE: Once = Once::new();

pub(crate) fn report_invalid_image_diagnostic(where_tag: &str, detail: &str) {
    let tools = amda_compiler::LlvmToolchain::discover();
    let msg = format!(
        "[{where_tag}] {detail} (toolchain: llc={:?}, lld={:?})",
        tools.llc, tools.lld
    );
    amda_runtime::trace_log("cuda-driver", &msg);
    if std::env::var("AMDA_QUIET").as_deref() != Ok("1")
        && !WARNED_INVALID_IMAGE.swap(true, Ordering::Relaxed)
    {
        eprintln!(
            "AMDA DIAGNOSTIC: {msg} (set AMDA_TRACE=1 for full per-kernel trace)"
        );
    }
}

/// Parses an `AMDA_CUDA_ARCH` override string (`61|70|75|80|86|89|90|100|120`, with optional `sm_` or `.`).
fn parse_cuda_arch(raw: &str) -> (c_int, c_int) {
    parse_cuda_arch_override(raw).unwrap_or((8, 9))
}

/// Returns reported CUDA compute capability `(major, minor)` for `info` based on its
/// [`amda_hal::HardwareFeatures`], honoring `AMDA_CUDA_ARCH=61|70|75|80|86|89|90|100|120`.
pub(crate) fn reported_cuda_compute_capability_for(info: &DeviceInfo) -> (c_int, c_int) {
    info.features.reported_cuda_compute_capability()
}

#[allow(dead_code)]
pub(crate) fn reported_cuda_compute_capability() -> (c_int, c_int) {
    if let Ok(info) = get_device_info(0) {
        return reported_cuda_compute_capability_for(&info);
    }
    parse_cuda_arch(&std::env::var("AMDA_CUDA_ARCH").unwrap_or_else(|_| "89".to_owned()))
}

pub(crate) struct StoredMemPool {
    pub(crate) dev: usize,
    pub(crate) release_threshold: u64,
    pub(crate) attrs: HashMap<c_int, u64>,
}

struct StoredFunction {
    ptx_arch: Option<c_int>,
    ctx_id: usize,
    func: Arc<KernelFunction>,
    opted_in_dyn_smem: Option<usize>,
}

struct StoredModule {
    ctx_id: usize,
    module: Arc<LoadedModule>,
    func_handles: Vec<usize>,
}

// Host-side ranges only. In particular, launch measures submission and does
// not synchronize the stream or assign GPU time to individual graph nodes.
fn graph_profile_start() -> Option<f64> {
    amda_runtime::profile_enabled().then(amda_runtime::profile_now_us)
}

fn graph_profile_end(start: Option<f64>, ctx: &Context, name: &str, count: impl FnOnce() -> usize) {
    if let Some(ts) = start {
        let duration = amda_runtime::profile_now_us() - ts;
        let unit = if name == "capture" { "nodes" } else { "steps" };
        amda_runtime::record_profile_event(
            "graph", name, ctx.device_index(), ts, duration, false, &format!("{unit}={}", count()),
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CaptureStreamKey {
    Default(usize),
    Stream(usize),
}

struct ActiveStreamCapture {
    capture_id: u64,
    ctx_id: usize,
    origin: CaptureStreamKey,
    forked_streams: Vec<CaptureStreamKey>,
    profile_start: Option<f64>,
    graph: ExecutionGraph,
    stream_deps: HashMap<CaptureStreamKey, Vec<usize>>,
    mode: c_uint,
    invalidated: bool,
    captured_allocs: Vec<(u64, usize)>,
    deferred_frees: HashSet<u64>,
}

impl ActiveStreamCapture {
    fn deps_for_stream(&self, key: CaptureStreamKey) -> Vec<usize> {
        self.stream_deps.get(&key).cloned().unwrap_or_default()
    }

    fn lane_for_stream(&self, key: CaptureStreamKey) -> u8 {
        if key == self.origin {
            0
        } else if let Some(idx) = self.forked_streams.iter().position(|&k| k == key) {
            u8::try_from(idx + 1).unwrap_or(u8::MAX)
        } else {
            u8::MAX
        }
    }

    fn set_stream_dep(&mut self, key: CaptureStreamKey, node_idx: usize) {
        let lane = self.lane_for_stream(key);
        self.graph.set_node_lane(node_idx, lane);
        self.stream_deps.insert(key, vec![node_idx]);
    }

    fn merge_stream_deps(&mut self, key: CaptureStreamKey, extra: &[usize]) {
        if extra.is_empty() {
            return;
        }
        let dst = self.stream_deps.entry(key).or_default();
        for &d in extra {
            if !dst.contains(&d) {
                dst.push(d);
            }
        }
    }
}

struct StoredStream {
    ctx_id: usize,
    stream: Stream,
    #[allow(dead_code)]
    priority: c_int,
    capture: Option<u64>,
}

struct StoredEvent {
    ctx_id: usize,
    event: Arc<Event>,
    captured_in: Option<u64>,
    captured_deps: Vec<usize>,
}

struct StoredGraph {
    ctx_id: usize,
    graph: Arc<ExecutionGraph>,
}

struct StoredGraphExec {
    ctx_id: usize,
    exec: Arc<ExecutableGraph>,
}

struct StoredGreenCtx {
    #[allow(dead_code)]
    dev: usize,
    ctx_id: usize,
    resource: CUdevResource,
}

struct StoredUserObject {
    ptr: usize,
    destroy: Option<extern "C" fn(*mut c_void)>,
    refcount: usize,
}

struct GlobalState {
    runtime: Option<Arc<Runtime>>,
    next_handle: usize,
    contexts: HashMap<usize, Arc<Context>>,
    green_contexts: HashMap<usize, StoredGreenCtx>,
    dev_resource_descs: HashMap<usize, Vec<CUdevResource>>,
    modules: HashMap<usize, StoredModule>,
    functions: HashMap<usize, StoredFunction>,
    streams: HashMap<usize, StoredStream>,
    events: HashMap<usize, StoredEvent>,
    graphs: HashMap<usize, StoredGraph>,
    graph_execs: HashMap<usize, StoredGraphExec>,
    next_capture_id: u64,
    active_captures: HashMap<u64, ActiveStreamCapture>,
    default_stream_captures: HashMap<usize, u64>,
    primary_contexts: HashMap<usize, usize>,
    primary_ctx_refcounts: HashMap<usize, usize>,
    device_limits: HashMap<(usize, c_int), usize>,
    device_cache_configs: HashMap<usize, c_int>,
    mem_pools: HashMap<usize, StoredMemPool>,
    default_mem_pools: HashMap<usize, usize>,
    current_mem_pools: HashMap<usize, usize>,
    ipc_events: HashMap<u64, (usize, usize)>,
    link_states: HashMap<usize, Vec<u8>>,
    user_objects: HashMap<usize, StoredUserObject>,
}

impl GlobalState {
    fn new() -> Self {
        Self {
            runtime: None,
            next_handle: 0x1001,
            contexts: HashMap::new(),
            green_contexts: HashMap::new(),
            dev_resource_descs: HashMap::new(),
            modules: HashMap::new(),
            functions: HashMap::new(),
            streams: HashMap::new(),
            events: HashMap::new(),
            graphs: HashMap::new(),
            graph_execs: HashMap::new(),
            next_capture_id: 1,
            active_captures: HashMap::new(),
            default_stream_captures: HashMap::new(),
            primary_contexts: HashMap::new(),
            primary_ctx_refcounts: HashMap::new(),
            device_limits: HashMap::new(),
            device_cache_configs: HashMap::new(),
            mem_pools: HashMap::new(),
            default_mem_pools: HashMap::new(),
            current_mem_pools: HashMap::new(),
            ipc_events: HashMap::new(),
            link_states: HashMap::new(),
            user_objects: HashMap::new(),
        }
    }

    fn alloc_handle(&mut self) -> usize {
        let id = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(0x1001);
        id
    }

    fn stream_capture_id(&self, ctx_id: usize, hStream: CUstream) -> Option<u64> {
        if is_default_stream(hStream) {
            self.default_stream_captures.get(&ctx_id).copied()
        } else {
            self.streams
                .get(&(hStream as usize))
                .and_then(|st| st.capture)
        }
    }

    fn stream_capture(&self, ctx_id: usize, hStream: CUstream) -> Option<&ActiveStreamCapture> {
        let cap_id = self.stream_capture_id(ctx_id, hStream)?;
        self.active_captures.get(&cap_id)
    }

    fn stream_capture_mut(
        &mut self,
        ctx_id: usize,
        hStream: CUstream,
    ) -> Option<&mut ActiveStreamCapture> {
        let cap_id = self.stream_capture_id(ctx_id, hStream)?;
        self.active_captures.get_mut(&cap_id)
    }

    fn detach_capture_streams(&mut self, cap: &ActiveStreamCapture) {
        for key in core::iter::once(cap.origin).chain(cap.forked_streams.iter().copied()) {
            match key {
                CaptureStreamKey::Default(cid) => {
                    if self.default_stream_captures.get(&cid) == Some(&cap.capture_id) {
                        self.default_stream_captures.remove(&cid);
                    }
                }
                CaptureStreamKey::Stream(sid) => {
                    if let Some(st) = self.streams.get_mut(&sid) {
                        if st.capture == Some(cap.capture_id) {
                            st.capture = None;
                        }
                    }
                }
            }
        }
    }
}

static GLOBAL: OnceLock<Mutex<GlobalState>> = OnceLock::new();

#[derive(Clone)]
struct PendingRawLaunch {
    func: usize,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_mem: c_uint,
    stream: usize,
    packed_kernargs: Vec<u8>,
    src_ptr: u64,
    dst_ptr: u64,
    elem_count: u64,
}

#[derive(Clone)]
struct PendingQ4GemmLaunch {
    func: usize,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    stream: usize,
    kernargs: [u8; 80],
    c_f16_ptr: u64,
    c_elems: u64,
}

#[derive(Default)]
struct DeferredStreamFusion {
    pending_q4_gemm: Option<PendingQ4GemmLaunch>,
    pending_dequant: Option<PendingRawLaunch>,
    pending_f32_to_f16: Option<PendingRawLaunch>,
}

static DEFERRED_FUSION: OnceLock<Mutex<HashMap<usize, DeferredStreamFusion>>> = OnceLock::new();
static HAS_PENDING_DEFERRED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn deferred_fusion_map() -> &'static Mutex<HashMap<usize, DeferredStreamFusion>> {
    DEFERRED_FUSION.get_or_init(|| Mutex::new(HashMap::new()))
}

fn q4_cublas_fusion_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("AMDA_DISABLE_Q4_CUBLAS_FUSION").as_deref() != Ok("1"))
}

fn canonical_stream_key(hStream: CUstream) -> usize {
    if is_default_stream(hStream) {
        0
    } else {
        hStream as usize
    }
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    bytes
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .map(u64::from_le_bytes)
}

fn read_i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    bytes
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .map(i32::from_le_bytes)
}

fn read_i64_le(bytes: &[u8], off: usize) -> Option<i64> {
    bytes
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .map(i64::from_le_bytes)
}

pub(crate) fn direct_prefill_stream(
    ctx: &Arc<Context>,
    stream: CUstream,
) -> Result<Option<amda_runtime::Stream>, CUresult> {
    let (id, current) = current_context()?;
    if !Arc::ptr_eq(ctx, &current) {
        return Ok(None);
    }
    let target = {
        let g = global().lock().expect("global lock");
        if is_default_stream(stream) {
            if g.default_stream_captures.contains_key(&id) {
                return Ok(None);
            }
            ctx.default_stream()
        } else {
            let Some(st) = g.streams.get(&(stream as usize)) else {
                return Ok(None);
            };
            if st.ctx_id != id || st.capture.is_some() {
                return Ok(None);
            }
            st.stream
        }
    };
    flush_deferred_stream(stream)?;
    Ok(Some(target))
}

/// Shared memory a block may opt in to:
/// - `AMDA_ALLOW_LDS_SPILL=0` forces strict physical hardware `features.lds_bytes_per_cu`.
/// - `AMDA_ALLOW_LDS_SPILL=1` always advertises at least `101,376` (`99 KiB`) via `lds_spill`.
/// - Default (unset): matrix-core `sm_80`/`sm_89` targets (`mfma` or `wmma`) advertise
///   `lds.max(101_376)` so PyTorch `cutlassF` FP32 SDPA and Triton FA2 (`90,112 B`) launch via
///   transparent `lds_spill` on `64 KiB` SKUs (live MI300X `634353042`), while non-matrix-core
///   `dp4a`-only SKUs (`gfx1030`, `sm_61`, #44) report strict hardware `65,536 B`.
pub(crate) fn shared_memory_optin_bytes(info: &DeviceInfo) -> usize {
    let lds = info.features.lds_bytes_per_cu as usize;
    match std::env::var("AMDA_ALLOW_LDS_SPILL").as_deref() {
        Ok("0") => lds,
        Ok("1") => lds.max(LDS_SPILL_MAX_SHARED_BYTES as usize),
        _ if info.features.mfma || info.features.wmma => {
            lds.max(LDS_SPILL_MAX_SHARED_BYTES as usize)
        }
        _ => lds,
    }
}

/// Kernel, dynamic shared size and kernargs to record in a graph. A launch that needs more shared
/// memory than the LDS holds, and that no native kernel covers, is recorded with its spill variant.
fn graph_kernel(
    ctx: &Context,
    func: Arc<amda_runtime::KernelFunction>,
    shared_mem: u32,
    kernargs: Vec<u8>,
) -> Result<(Arc<amda_runtime::KernelFunction>, u32, Vec<u8>), CUresult> {
    let native = ctx.native_max_dynamic_shared_bytes(&func).unwrap_or(0);
    if shared_mem as usize > native {
        if let Some(spill) = ctx
            .lds_spill_launch(&func, shared_mem, &kernargs)
            .map_err(map_runtime_err)?
        {
            return Ok((spill.func, 0, spill.kernarg));
        }
        let eff_lds = amda_runtime::effective_group_segment_size(
            func.metadata.group_segment_fixed_size,
            shared_mem,
        );
        if eff_lds > ctx.device_info().features.lds_bytes_per_cu {
            return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
        }
    }
    Ok((func, shared_mem, kernargs))
}

fn invalidate_active_capture(ctx_id: usize, hStream: CUstream) {
    let mut g = global().lock().expect("global lock");
    if let Some(cap) = g.stream_capture_mut(ctx_id, hStream) {
        cap.invalidated = true;
    }
}

fn launch_kernel_with_packed_args(
    f: CUfunction,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_mem: c_uint,
    hStream: CUstream,
    packed_kernargs: &[u8],
) -> Result<(), CUresult> {
    if f.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let (ctx_id, ctx, func, stream, capturing) = {
        let g = global().lock().expect("global lock");
        let sf = g
            .functions
            .get(&(f as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let ctx = g
            .contexts
            .get(&sf.ctx_id)
            .cloned()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let (stream, capturing) = if is_default_stream(hStream) {
            (None, g.default_stream_captures.contains_key(&sf.ctx_id))
        } else {
            let st = g
                .streams
                .get(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if st.ctx_id != sf.ctx_id {
                return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
            }
            (Some(st.stream), st.capture.is_some())
        };
        (sf.ctx_id, ctx, sf.func.clone(), stream, capturing)
    };

    if capturing {
        let cap_ka = if packed_kernargs.len() >= func.metadata.kernarg_segment_size as usize {
            packed_kernargs[..func.metadata.kernarg_segment_size as usize].to_vec()
        } else {
            let mut buf = vec![0u8; func.metadata.kernarg_segment_size as usize];
            buf[..packed_kernargs.len()].copy_from_slice(packed_kernargs);
            buf
        };
        let (func, shared_mem, cap_ka) = match graph_kernel(&ctx, func, shared_mem, cap_ka) {
            Ok(t) => t,
            Err(e) => {
                if e == CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED {
                    invalidate_active_capture(ctx_id, hStream);
                }
                return Err(e);
            }
        };
        let mut g = global().lock().expect("global lock");
        let cap = g
            .stream_capture_mut(ctx_id, hStream)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if cap.invalidated {
            return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
        }
        let stream_key = if is_default_stream(hStream) {
            CaptureStreamKey::Default(ctx_id)
        } else {
            CaptureStreamKey::Stream(hStream as usize)
        };
        let deps = cap.deps_for_stream(stream_key);
        let node_idx = cap
            .graph
            .add_kernel_node(&func, grid, block, shared_mem, cap_ka, &deps)
            .map_err(map_runtime_err)?;
        cap.set_stream_dep(stream_key, node_idx);
        return Ok(());
    }

    let mut refs: Vec<&[u8]> = Vec::with_capacity(func.metadata.args.len());
    for arg in &func.metadata.args {
        let start = arg.offset as usize;
        let end = start + arg.size as usize;
        let slice = packed_kernargs
            .get(start..end)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        refs.push(slice);
    }
    ctx.launch_kernel(&func, grid, block, shared_mem, stream, &refs)
        .map_err(map_runtime_err)
}

fn replay_pending_raw(p: PendingRawLaunch) -> Result<(), CUresult> {
    launch_kernel_with_packed_args(
        p.func as CUfunction,
        p.grid,
        p.block,
        p.shared_mem,
        p.stream as CUstream,
        &p.packed_kernargs,
    )
}

fn replay_pending_q4_gemm(p: PendingQ4GemmLaunch) -> Result<(), CUresult> {
    launch_kernel_with_packed_args(
        p.func as CUfunction,
        p.grid,
        p.block,
        0,
        p.stream as CUstream,
        &p.kernargs,
    )
}

fn flush_deferred_stream(hStream: CUstream) -> Result<(), CUresult> {
    if !HAS_PENDING_DEFERRED.load(Ordering::Acquire) {
        return Ok(());
    }
    let key = canonical_stream_key(hStream);
    let (q4, deq, f32_f16) = {
        let mut map = deferred_fusion_map().lock().expect("deferred fusion lock");
        let Some(entry) = map.get_mut(&key) else {
            return Ok(());
        };
        (
            entry.pending_q4_gemm.take(),
            entry.pending_dequant.take(),
            entry.pending_f32_to_f16.take(),
        )
    };
    if let Some(p) = q4 {
        replay_pending_q4_gemm(p)?;
    }
    if let Some(p) = deq {
        replay_pending_raw(p)?;
    }
    if let Some(p) = f32_f16 {
        replay_pending_raw(p)?;
    }
    Ok(())
}

fn flush_all_deferred_streams() -> Result<(), CUresult> {
    if !HAS_PENDING_DEFERRED.load(Ordering::Acquire) {
        return Ok(());
    }
    let drained: Vec<DeferredStreamFusion> = {
        let mut map = deferred_fusion_map().lock().expect("deferred fusion lock");
        HAS_PENDING_DEFERRED.store(false, Ordering::Release);
        if map.is_empty() {
            return Ok(());
        }
        map.drain().map(|(_, v)| v).collect()
    };
    for mut entry in drained {
        if let Some(p) = entry.pending_q4_gemm.take() {
            replay_pending_q4_gemm(p)?;
        }
        if let Some(p) = entry.pending_dequant.take() {
            replay_pending_raw(p)?;
        }
        if let Some(p) = entry.pending_f32_to_f16.take() {
            replay_pending_raw(p)?;
        }
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn amda_take_deferred_q4_0_gemm_inputs(
    stream: CUstream,
    a_f16: u64,
    b_f16: u64,
    a_elems: u64,
    b_elems: u64,
    out_q4_src: *mut u64,
    out_b_f32_src: *mut u64,
) -> c_int {
    let key = canonical_stream_key(stream);
    let mut flush_list: (
        Option<PendingQ4GemmLaunch>,
        Option<PendingRawLaunch>,
        Option<PendingRawLaunch>,
    ) = (None, None, None);
    let mut matched = false;
    let mut q4_src = 0u64;
    let mut b_f32_src = 0u64;

    {
        let mut map = deferred_fusion_map().lock().expect("deferred fusion lock");
        if let Some(entry) = map.get_mut(&key) {
            flush_list.0 = entry.pending_q4_gemm.take();
            if q4_cublas_fusion_enabled() && a_f16 != 0 && a_elems != 0 {
                if let Some(deq) = entry.pending_dequant.take() {
                    if deq.dst_ptr == a_f16 && deq.elem_count == a_elems {
                        q4_src = deq.src_ptr;
                        matched = true;
                        if let Some(conv) = entry.pending_f32_to_f16.take() {
                            if b_f16 != 0 && conv.dst_ptr == b_f16 && conv.elem_count == b_elems {
                                b_f32_src = conv.src_ptr;
                            } else {
                                flush_list.2 = Some(conv);
                            }
                        }
                    } else {
                        flush_list.1 = Some(deq);
                        flush_list.2 = entry.pending_f32_to_f16.take();
                    }
                } else {
                    flush_list.2 = entry.pending_f32_to_f16.take();
                }
            } else {
                flush_list.1 = entry.pending_dequant.take();
                flush_list.2 = entry.pending_f32_to_f16.take();
            }
        }
    }

    if let Some(p) = flush_list.0 {
        if replay_pending_q4_gemm(p).is_err() {
            return 0;
        }
    }
    if let Some(p) = flush_list.1 {
        if replay_pending_raw(p).is_err() {
            return 0;
        }
    }
    if let Some(p) = flush_list.2 {
        if replay_pending_raw(p).is_err() {
            return 0;
        }
    }
    unsafe {
        if !out_q4_src.is_null() {
            *out_q4_src = q4_src;
        }
        if !out_b_f32_src.is_null() {
            *out_b_f32_src = b_f32_src;
        }
    }
    i32::from(matched)
}

#[no_mangle]
pub extern "C" fn amda_submit_deferred_q4_0_gemm(
    stream: CUstream,
    fn_handle: CUfunction,
    gx: c_uint,
    gy: c_uint,
    gz: c_uint,
    bx: c_uint,
    by: c_uint,
    bz: c_uint,
    ka_ptr: *const u8,
    ka_len: usize,
    c_f16: u64,
    c_elems: u64,
) -> c_int {
    if fn_handle.is_null() || ka_ptr.is_null() || ka_len < 80 {
        return CUresult::CUDA_ERROR_INVALID_VALUE as c_int;
    }
    let mut kernargs = [0u8; 80];
    unsafe {
        core::ptr::copy_nonoverlapping(ka_ptr, kernargs.as_mut_ptr(), 80);
    }
    if !q4_cublas_fusion_enabled() {
        return match replay_pending_q4_gemm(PendingQ4GemmLaunch {
            func: fn_handle as usize,
            grid: [gx, gy, gz],
            block: [bx, by, bz],
            stream: stream as usize,
            kernargs,
            c_f16_ptr: c_f16,
            c_elems,
        }) {
            Ok(()) => CUresult::CUDA_SUCCESS as c_int,
            Err(e) => e as c_int,
        };
    }
    let prev = {
        let mut map = deferred_fusion_map().lock().expect("deferred fusion lock");
        HAS_PENDING_DEFERRED.store(true, Ordering::Release);
        let entry = map.entry(canonical_stream_key(stream)).or_default();
        entry.pending_q4_gemm.replace(PendingQ4GemmLaunch {
            func: fn_handle as usize,
            grid: [gx, gy, gz],
            block: [bx, by, bz],
            stream: stream as usize,
            kernargs,
            c_f16_ptr: c_f16,
            c_elems,
        })
    };
    if let Some(old) = prev {
        if let Err(e) = replay_pending_q4_gemm(old) {
            return e as c_int;
        }
    }
    CUresult::CUDA_SUCCESS as c_int
}

#[no_mangle]
pub extern "C" fn amda_alloc_coherent_peer_vram(
    out_ptr: *mut *mut c_void,
    bytes: usize,
) -> c_int {
    if out_ptr.is_null() || bytes == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE as c_int;
    }
    match current_context().and_then(|(_, ctx)| {
        ctx.alloc_coherent_vram(bytes, true)
            .map_err(map_runtime_err)
    }) {
        Ok(ptr) => {
            unsafe {
                *out_ptr = ptr as *mut c_void;
            }
            CUresult::CUDA_SUCCESS as c_int
        }
        Err(e) => e as c_int,
    }
}

/// Exports a mainline KFD DMA-BUF descriptor + slice metadata for `[ptr, ptr + len)`.
///
/// On `gfx1201`, marks `ptr` as IPC-exported so internal DtoD copies publish writes
/// for peer/NIC DMA-BUF readers. Callers (such as `amda-nccl` external net plugins)
/// must deregister memory regions before `cudaFree(ptr)` and close `*out_fd` promptly
/// after memory registration.
#[no_mangle]
pub extern "C" fn amda_export_dmabuf(
    ptr: *const c_void,
    len: usize,
    out_fd: *mut c_int,
    out_offset: *mut usize,
    out_bo_size: *mut usize,
) -> c_int {
    if ptr.is_null() || out_fd.is_null() || out_offset.is_null() || out_bo_size.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE as c_int;
    }
    match current_context().and_then(|(_, ctx)| {
        let exported = ctx
            .backend()
            .export_dmabuf(ctx.device_index(), ptr as u64)
            .map_err(|e| map_runtime_err(amda_runtime::RuntimeError::Hal(e)))?;
        if exported
            .offset
            .checked_add(len)
            .is_none_or(|end| end > exported.bo_size)
        {
            #[cfg(unix)]
            unsafe {
                extern "C" {
                    fn close(fd: c_int) -> c_int;
                }
                if exported.dmabuf_fd >= 0 {
                    close(exported.dmabuf_fd);
                }
            }
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        ctx.mark_ipc_exported(ptr as u64);
        Ok(exported)
    }) {
        Ok(exported) => {
            unsafe {
                *out_fd = exported.dmabuf_fd;
                *out_offset = exported.offset;
                *out_bo_size = exported.bo_size;
            }
            CUresult::CUDA_SUCCESS as c_int
        }
        Err(e) => e as c_int,
    }
}

#[no_mangle]
pub extern "C" fn amda_free_coherent_peer_vram(ptr: *mut c_void) -> c_int {
    if ptr.is_null() {
        return CUresult::CUDA_SUCCESS as c_int;
    }
    match current_context().and_then(|(_, ctx)| {
        ctx.free_coherent_vram(ptr as u64)
            .map_err(map_runtime_err)
    }) {
        Ok(()) => CUresult::CUDA_SUCCESS as c_int,
        Err(e) => e as c_int,
    }
}

#[no_mangle]
pub extern "C" fn amda_ensure_peer_mapped(
    ptr: *const c_void,
    bytes: usize,
    out_mapped: *mut c_int,
) -> c_int {
    if ptr.is_null() || out_mapped.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE as c_int;
    }
    match current_context().and_then(|(_, ctx)| {
        ctx.ensure_peer_mapped(ptr as u64, bytes)
            .map_err(map_runtime_err)
    }) {
        Ok(mapped) => {
            unsafe {
                *out_mapped = i32::from(mapped);
            }
            CUresult::CUDA_SUCCESS as c_int
        }
        Err(e) => e as c_int,
    }
}

#[no_mangle]
pub extern "C" fn amda_is_hardware_backend(out_is_hw: *mut c_int) -> c_int {
    if out_is_hw.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE as c_int;
    }
    match current_context() {
        Ok((_, ctx)) => {
            unsafe {
                *out_is_hw = i32::from(ctx.is_hardware_backend());
            }
            CUresult::CUDA_SUCCESS as c_int
        }
        Err(e) => e as c_int,
    }
}

thread_local! {
    static CTX_STACK: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn current_ctx_id() -> Option<usize> {
    CTX_STACK.try_with(|st| st.borrow().last().copied()).ok().flatten()
}

fn push_ctx_id(id: usize) {
    let _ = CTX_STACK.try_with(|st| st.borrow_mut().push(id));
}

fn pop_ctx_id() -> Option<usize> {
    CTX_STACK.try_with(|st| st.borrow_mut().pop()).ok().flatten()
}

fn set_current_ctx_id(id: Option<usize>) {
    let _ = CTX_STACK.try_with(|st| {
        let mut v = st.borrow_mut();
        match id {
            Some(ctx) => {
                if let Some(last) = v.last_mut() {
                    *last = ctx;
                } else {
                    v.push(ctx);
                }
            }
            None => {
                v.pop();
            }
        }
    });
}

fn remove_ctx_from_stack(id: usize) {
    let _ = CTX_STACK.try_with(|st| st.borrow_mut().retain(|&x| x != id));
}

fn global() -> &'static Mutex<GlobalState> {
    GLOBAL.get_or_init(|| Mutex::new(GlobalState::new()))
}

pub(crate) fn ffi_try<F>(f: F) -> CUresult
where
    F: FnOnce() -> Result<(), CUresult>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => CUresult::CUDA_SUCCESS,
        Ok(Err(e)) => e,
        Err(_) => CUresult::CUDA_ERROR_UNKNOWN,
    }
}

pub(crate) fn map_runtime_err(err: RuntimeError) -> CUresult {
    match err {
        RuntimeError::Hal(HalError::DeviceNotFound(_)) => CUresult::CUDA_ERROR_INVALID_VALUE,
        RuntimeError::Hal(HalError::OutOfMemory(_)) => CUresult::CUDA_ERROR_OUT_OF_MEMORY,
        RuntimeError::Hal(HalError::InvalidHandle(_)) => CUresult::CUDA_ERROR_INVALID_HANDLE,
        RuntimeError::Hal(HalError::KernelNotFound(_)) => CUresult::CUDA_ERROR_NOT_FOUND,
        RuntimeError::Hal(HalError::InvalidCodeObject(msg)) => {
            report_invalid_image_diagnostic("HalError::InvalidCodeObject", &msg);
            CUresult::CUDA_ERROR_INVALID_IMAGE
        }
        RuntimeError::Hal(HalError::PeerAccessAlreadyEnabled) => {
            CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
        }
        RuntimeError::Hal(HalError::PeerAccessNotEnabled) => {
            CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED
        }
        RuntimeError::Hal(HalError::ExecutionError(_))
        | RuntimeError::Hal(HalError::MemoryAccessFault { .. }) => {
            amda_runtime::trace_log(
                "cuda-driver",
                &format!("map_runtime_err -> LAUNCH_FAILED: {err}"),
            );
            CUresult::CUDA_ERROR_LAUNCH_FAILED
        }
        RuntimeError::Compile(CompileError::MissingPtxInFatbin) => {
            if std::env::var("AMDA_QUIET").as_deref() != Ok("1")
                && !WARNED_NO_PTX.swap(true, Ordering::Relaxed)
            {
                eprintln!(
                    "AMDA WARNING: Fatbin container has 0 PTX entries (SASS-only cubin). Install PyTorch nightly/cu130 (+PTX) or build extensions with TORCH_CUDA_ARCH_LIST=\"8.9+PTX\"."
                );
            }
            CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU
        }
        RuntimeError::Compile(_) | RuntimeError::Elf(_) => {
            report_invalid_image_diagnostic("map_runtime_err", &err.to_string());
            CUresult::CUDA_ERROR_INVALID_IMAGE
        }
        RuntimeError::InvalidArgument(_) => CUresult::CUDA_ERROR_INVALID_VALUE,
        RuntimeError::InvalidHandle(_) => CUresult::CUDA_ERROR_INVALID_HANDLE,
        RuntimeError::KernelNotFound(_) => CUresult::CUDA_ERROR_NOT_FOUND,
        RuntimeError::NotReady => CUresult::CUDA_ERROR_NOT_READY,
        RuntimeError::Hal(_) => CUresult::CUDA_ERROR_UNKNOWN,
    }
}

/// Replaces the active process-wide CUDA `Runtime` (clearing cached contexts/modules) for
/// deterministic multi-GPU cluster tests (e.g. `8× Gfx942` virtual MI300X `amda-nccl` tests).
pub fn install_cuda_runtime_override(custom_runtime: Option<Arc<Runtime>>) {
    let mut g = global().lock().expect("global lock");
    *g = GlobalState::new();
    g.runtime = custom_runtime;
    CTX_STACK.with(|st| st.borrow_mut().clear());
}

pub(crate) fn get_or_init_runtime() -> Result<Arc<Runtime>, CUresult> {
    let mut g = global().lock().expect("global lock");
    if let Some(rt) = &g.runtime {
        return Ok(Arc::clone(rt));
    }
    let rt = Arc::new(Runtime::new().map_err(map_runtime_err)?);
    g.runtime = Some(Arc::clone(&rt));
    Ok(rt)
}

fn get_runtime() -> Result<Arc<Runtime>, CUresult> {
    let g = global().lock().expect("global lock");
    g.runtime
        .clone()
        .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)
}

pub(crate) fn ensure_initialized_and_context(device: usize) -> Result<Arc<Context>, CUresult> {
    {
        let mut g = global().lock().expect("global lock");
        if g.runtime.is_none() {
            let rt = Arc::new(Runtime::new().map_err(map_runtime_err)?);
            g.runtime = Some(rt);
        }
    }

    if let Some(ctx_id) = current_ctx_id() {
        let g = global().lock().expect("global lock");
        if let Some(ctx) = g.contexts.get(&ctx_id) {
            if ctx.device_index() == device {
                return Ok(Arc::clone(ctx));
            }
        }
    }

    let mut g = global().lock().expect("global lock");
    if let Some(&ctx_id) = g.primary_contexts.get(&device) {
        if let Some(ctx) = g.contexts.get(&ctx_id).cloned() {
            set_current_ctx_id(Some(ctx_id));
            return Ok(ctx);
        }
    }
    let rt = g
        .runtime
        .clone()
        .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
    let ctx = rt.create_context(device).map_err(map_runtime_err)?;
    let ctx_id = g.alloc_handle();
    g.contexts.insert(ctx_id, Arc::clone(&ctx));
    g.primary_contexts.insert(device, ctx_id);
    g.primary_ctx_refcounts.entry(device).or_insert(1);
    set_current_ctx_id(Some(ctx_id));
    Ok(ctx)
}

pub(crate) fn current_context() -> Result<(usize, Arc<Context>), CUresult> {
    let ctx_id = current_ctx_id().ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
    let g = global().lock().expect("global lock");
    let ctx = g
        .contexts
        .get(&ctx_id)
        .cloned()
        .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
    Ok((ctx_id, ctx))
}

pub(crate) fn get_device_info(dev: usize) -> Result<DeviceInfo, CUresult> {
    let rt = get_runtime()?;
    rt.devices()
        .get(dev)
        .cloned()
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)
}

pub(crate) fn context_by_id(ctx_id: usize) -> Option<Arc<Context>> {
    GLOBAL.get()?.lock().ok()?.contexts.get(&ctx_id).cloned()
}

pub(crate) fn synchronize_all_contexts() {
    let contexts: Vec<Arc<Context>> = {
        let Some(lock) = GLOBAL.get() else {
            return;
        };
        let Ok(g) = lock.lock() else {
            return;
        };
        g.contexts.values().cloned().collect()
    };
    for ctx in contexts {
        let _ = ctx.synchronize();
    }
}

pub(crate) fn is_device_ptr(ptr: u64) -> Option<(usize, usize)> {
    if ptr == 0 {
        return None;
    }
    let g = GLOBAL.get()?.lock().ok()?;
    for (&ctx_id, ctx) in &g.contexts {
        if ctx.contains_device_ptr(ptr).is_some() || ctx.vmm().contains_va(ptr) {
            return Some((ctx_id, ctx.device_index()));
        }
    }
    drop(g);
    let managed_dev = crate::runtime::lookup_managed_device_ptr(ptr);
    if let Some(dev) = managed_dev {
        let g = GLOBAL.get()?.lock().ok()?;
        if let Some(cur_id) = current_ctx_id() {
            if let Some(ctx) = g.contexts.get(&cur_id) {
                if ctx.device_index() == dev {
                    return Some((cur_id, dev));
                }
            }
        }
        for (&ctx_id, ctx) in &g.contexts {
            if ctx.device_index() == dev {
                return Some((ctx_id, dev));
            }
        }
        return Some((0, dev));
    }
    None
}

pub(crate) fn default_limit_value(limit: c_int) -> Result<usize, CUresult> {
    match limit {
        0 => Ok(1024),            // StackSize
        1 => Ok(1_048_576),       // PrintfFifoSize
        2 => Ok(8_388_608),       // MallocHeapSize
        3 => Ok(2),               // DevRuntimeSyncDepth
        4 => Ok(2048),            // DevRuntimePendingLaunchCount
        5 => Ok(128),             // MaxL2FetchGranularity
        6 => Ok(0),               // PersistingL2CacheSize
        _ => Err(CUresult::CUDA_ERROR_INVALID_VALUE),
    }
}

pub(crate) fn set_device_limit_for(dev: usize, limit: c_int, value: usize) -> Result<(), CUresult> {
    let _ = default_limit_value(limit)?;
    let mut g = global().lock().expect("global lock");
    g.device_limits.insert((dev, limit), value);
    Ok(())
}

pub(crate) fn get_device_limit_for(dev: usize, limit: c_int) -> Result<usize, CUresult> {
    let def = default_limit_value(limit)?;
    let g = global().lock().expect("global lock");
    Ok(g.device_limits.get(&(dev, limit)).copied().unwrap_or(def))
}

pub(crate) fn set_device_cache_config_for(dev: usize, config: c_int) -> Result<(), CUresult> {
    if !(0..=3).contains(&config) {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let mut g = global().lock().expect("global lock");
    g.device_cache_configs.insert(dev, config);
    Ok(())
}

pub(crate) fn get_device_cache_config_for(dev: usize) -> c_int {
    let g = global().lock().expect("global lock");
    g.device_cache_configs.get(&dev).copied().unwrap_or(0)
}

pub(crate) fn pci_address(info: &DeviceInfo) -> amda_hal::device::PciAddress {
    info.pci_address.unwrap_or(amda_hal::device::PciAddress {
        domain: 0,
        bus: 0,
        device: info.index as u8,
        function: 0,
    })
}

pub(crate) fn device_uuid(info: &DeviceInfo) -> [u8; 16] {
    info.uuid.unwrap_or_else(|| {
        let mut bytes = [0; 16];
        let isa = info.isa.as_str().as_bytes();
        let len = isa.len().min(12);
        bytes[..len].copy_from_slice(&isa[..len]);
        bytes[15] = info.index as u8;
        bytes
    })
}

fn parse_pci_bus_id_ordinal(pci_str: &str, devices: &[DeviceInfo]) -> Option<usize> {
    let trimmed = pci_str.trim();
    let (address, function) = trimmed.split_once('.').unwrap_or((trimmed, "0"));
    let (prefix, device) = address.rsplit_once(':')?;
    let (domain, bus) = prefix.split_once(':').unwrap_or(("0", prefix));
    let wanted = amda_hal::device::PciAddress {
        domain: u16::from_str_radix(domain, 16).ok()?,
        bus: u8::from_str_radix(bus, 16).ok()?,
        device: u8::from_str_radix(device, 16).ok()?,
        function: u8::from_str_radix(function, 16).ok()?,
    };
    devices.iter().position(|info| pci_address(info) == wanted)
}

/// Returns [`AliasStats`] for an instantiated [`CUgraphExec`] handle, if valid.
pub fn graph_exec_alias_stats(hGraphExec: CUgraphExec) -> Option<AliasStats> {
    if hGraphExec.is_null() {
        return None;
    }
    let g = GLOBAL.get()?.lock().ok()?;
    g.graph_execs
        .get(&(hGraphExec as usize))
        .map(|sge| sge.exec.alias_stats())
}

pub(crate) fn reset_device_contexts(dev: usize) -> Result<(), CUresult> {
    let mod_ids: Vec<CUmodule> = {
        let g = global().lock().expect("global lock");
        g.modules
            .iter()
            .filter_map(|(&id, m)| {
                g.contexts
                    .get(&m.ctx_id)
                    .filter(|ctx| ctx.device_index() == dev)
                    .map(|_| id as CUmodule)
            })
            .collect()
    };
    for hmod in mod_ids {
        let rc = cuModuleUnload(hmod);
        if rc != CUresult::CUDA_SUCCESS {
            return Err(rc);
        }
    }
    Ok(())
}

/// Returns `true` for the CUDA default stream (`NULL` / `0`) and built-in pseudo-stream
/// sentinels (`CU_STREAM_LEGACY = 0x1`, `CU_STREAM_PER_THREAD = 0x2`,
/// `CU_STREAM_FIRE_AND_FORGET = 0x3`, `CU_STREAM_TAIL_LAUNCH = 0x4`).
#[inline]
pub(crate) fn is_default_stream(hStream: CUstream) -> bool {
    (hStream as usize) <= 4
}

pub(crate) fn validate_stream(hStream: CUstream) -> Result<(), CUresult> {
    if is_default_stream(hStream) {
        return Ok(());
    }
    let g = global().lock().expect("global lock");
    if g.streams.contains_key(&(hStream as usize)) {
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_HANDLE)
    }
}

pub(crate) unsafe fn read_module_image_bytes<'a>(image: *const c_void) -> Result<&'a [u8], CUresult> {
    if image.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let ptr = image as *const u8;
    let mut first4 = [0u8; 4];
    for i in 0..4 {
        let b = *ptr.add(i);
        first4[i] = b;
        if b == 0 && i == 0 {
            return Ok(&[]);
        }
        // Only fatbin (starts with 0x50) or ELF (starts with 0x7F) can safely contain NULs in bytes 1..3.
        if b == 0 && first4[0] != 0x50 && first4[0] != 0x7F {
            let cstr = CStr::from_ptr(image as *const c_char);
            return Ok(cstr.to_bytes());
        }
    }

    // 0. `__fatBinC_Wrapper_t` (`0x466243B1`) or `__hip_fatbin_wrapper` (`0x48495046`) wrapper
    let first4_u32 = u32::from_le_bytes(first4);
    if first4_u32 == FATBIN_WRAPPER_MAGIC || first4_u32 == HIP_FATBIN_WRAPPER_MAGIC {
        let wrapper_data_ptr = *((ptr as usize + 8) as *const *const c_void);
        if wrapper_data_ptr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_IMAGE);
        }
        return read_module_image_bytes(wrapper_data_ptr);
    }

    // 1. Fatbin container (`0xBA55ED50`)
    if u32::from_le_bytes(first4) == FATBIN_MAGIC {
        let head16 = std::slice::from_raw_parts(ptr, 16);
        let hdr_size = usize::from(u16::from_le_bytes([head16[6], head16[7]]));
        let fat_size = u64::from_le_bytes([
            head16[8], head16[9], head16[10], head16[11], head16[12], head16[13], head16[14],
            head16[15],
        ]) as usize;
        let total = hdr_size
            .checked_add(fat_size)
            .ok_or(CUresult::CUDA_ERROR_INVALID_IMAGE)?;
        return Ok(std::slice::from_raw_parts(ptr, total));
    }

    // 2. ELF64 HSACO image (`\x7FELF`)
    if first4 == [0x7F, b'E', b'L', b'F'] {
        let head64 = std::slice::from_raw_parts(ptr, 64);
        let e_shoff = u64::from_le_bytes([
            head64[40], head64[41], head64[42], head64[43], head64[44], head64[45], head64[46],
            head64[47],
        ]) as usize;
        let e_shentsize = usize::from(u16::from_le_bytes([head64[58], head64[59]]));
        let e_shnum = usize::from(u16::from_le_bytes([head64[60], head64[61]]));
        let total = e_shoff
            .checked_add(e_shentsize.saturating_mul(e_shnum))
            .ok_or(CUresult::CUDA_ERROR_INVALID_IMAGE)?;
        if total < 64 {
            return Err(CUresult::CUDA_ERROR_INVALID_IMAGE);
        }
        return Ok(std::slice::from_raw_parts(ptr, total));
    }

    // 3. NUL-terminated UTF-8 PTX text
    let cstr = CStr::from_ptr(image as *const c_char);
    Ok(cstr.to_bytes())
}

unsafe fn with_borrowed_launch_arg_slices<R>(
    meta: &KernelMetadata,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
    f: impl FnOnce(&[&[u8]]) -> Result<R, CUresult>,
) -> Result<R, CUresult> {
    if !kernel_params.is_null() && !extra.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if !extra.is_null() {
        let mut buf_ptr: Option<*const u8> = None;
        let mut buf_size: Option<usize> = None;
        let mut idx = 0usize;
        loop {
            if idx >= 64 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let tag = *extra.add(idx) as usize;
            match tag {
                0 => break, // CU_LAUNCH_PARAM_END
                1 => {
                    buf_ptr = Some((*extra.add(idx + 1)) as *const u8);
                    idx += 2;
                }
                2 => {
                    let sz_ptr = (*extra.add(idx + 1)) as *const usize;
                    if sz_ptr.is_null() {
                        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                    }
                    buf_size = Some(*sz_ptr);
                    idx += 2;
                }
                _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
            }
        }
        if meta.args.is_empty() {
            return f(&[]);
        }
        let Some(ptr) = buf_ptr.filter(|p| !p.is_null()) else {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        };
        let avail = buf_size.unwrap_or(meta.kernarg_segment_size as usize);
        if avail > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut needed = 0usize;
        for arg_meta in &meta.args {
            let end = (arg_meta.offset as usize)
                .checked_add(arg_meta.size as usize)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            needed = needed.max(end);
        }
        if avail < needed {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let raw_buf = std::slice::from_raw_parts(ptr, avail);
        if meta.args.len() <= 32 {
            let mut stack_refs: [&[u8]; 32] = [&[]; 32];
            for (i, arg_meta) in meta.args.iter().enumerate() {
                let s = arg_meta.offset as usize;
                let e = s + arg_meta.size as usize;
                stack_refs[i] = &raw_buf[s..e];
            }
            return f(&stack_refs[..meta.args.len()]);
        }
        let mut heap_refs = Vec::with_capacity(meta.args.len());
        for arg_meta in &meta.args {
            let s = arg_meta.offset as usize;
            let e = s + arg_meta.size as usize;
            heap_refs.push(&raw_buf[s..e]);
        }
        return f(&heap_refs);
    }

    if meta.args.is_empty() {
        return f(&[]);
    }
    if kernel_params.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if meta.args.len() <= 32 {
        let mut stack_refs: [&[u8]; 32] = [&[]; 32];
        for (i, arg_meta) in meta.args.iter().enumerate() {
            let ptr = *kernel_params.add(i);
            if ptr.is_null() {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            stack_refs[i] = std::slice::from_raw_parts(ptr as *const u8, arg_meta.size as usize);
        }
        return f(&stack_refs[..meta.args.len()]);
    }
    let mut heap_refs = Vec::with_capacity(meta.args.len());
    for (i, arg_meta) in meta.args.iter().enumerate() {
        let ptr = *kernel_params.add(i);
        if ptr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        heap_refs.push(std::slice::from_raw_parts(
            ptr as *const u8,
            arg_meta.size as usize,
        ));
    }
    f(&heap_refs)
}

unsafe fn extract_packed_kernargs(
    meta: &KernelMetadata,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> Result<Vec<u8>, CUresult> {
    with_borrowed_launch_arg_slices(meta, kernel_params, extra, |refs| {
        pack_kernargs(meta, refs).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuInit(flags: c_uint) -> CUresult {
    ffi_try(|| {
        if flags != 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        if g.runtime.is_none() {
            let rt = Arc::new(Runtime::new().map_err(map_runtime_err)?);
            g.runtime = Some(rt);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDriverGetVersion(driverVersion: *mut c_int) -> CUresult {
    ffi_try(|| {
        if driverVersion.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        unsafe {
            *driverVersion = CUDA_DRIVER_VERSION;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetCount(count: *mut c_int) -> CUresult {
    ffi_try(|| {
        if count.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        unsafe {
            *count = rt.devices().len() as c_int;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult {
    ffi_try(|| {
        if device.is_null() || ordinal < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        if (ordinal as usize) >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        unsafe {
            *device = ordinal;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if name.is_null() || len <= 0 || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let info = rt
            .devices()
            .get(dev as usize)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let bytes = info.name.as_bytes();
        let copy_len = bytes.len().min((len as usize) - 1);
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), name as *mut u8, copy_len);
            *name.add(copy_len) = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if bytes.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let info = rt
            .devices()
            .get(dev as usize)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        unsafe {
            *bytes = info.vram_bytes as usize;
        }
        Ok(())
    })
}

pub(crate) fn isa_hw_metrics(isa: IsaTarget) -> (c_int, c_int, c_int, c_int) {
    // Returns (core_clock_khz, mem_clock_khz, bus_width_bits, l2_cache_bytes).
    match isa {
        IsaTarget::Gfx950 => (2_200_000, 1_600_000, 8192, 256 * 1024 * 1024),
        IsaTarget::Gfx942 => (2_100_000, 1_300_000, 8192, 256 * 1024 * 1024),
        IsaTarget::Gfx90a | IsaTarget::Gfx908 => (1_700_000, 1_600_000, 4096, 8 * 1024 * 1024),
        IsaTarget::Gfx1201 => (2_970_000, 2_500_000, 256, 64 * 1024 * 1024),
        IsaTarget::Gfx1200 => (3_130_000, 2_518_000, 128, 32 * 1024 * 1024),
        IsaTarget::Gfx1151 => (2_900_000, 4_000_000, 256, 32 * 1024 * 1024),
        IsaTarget::Gfx1150 => (2_900_000, 3_750_000, 128, 8 * 1024 * 1024),
        IsaTarget::Gfx1100 => (2_500_000, 2_500_000, 384, 96 * 1024 * 1024),
        IsaTarget::Gfx1101 => (2_430_000, 2_438_000, 256, 64 * 1024 * 1024),
        IsaTarget::Gfx1102 => (2_655_000, 2_250_000, 128, 32 * 1024 * 1024),
        IsaTarget::Gfx1103 => (2_700_000, 2_800_000, 128, 4 * 1024 * 1024),
        IsaTarget::Gfx1030 => (2_250_000, 2_000_000, 256, 128 * 1024 * 1024),
    }
}

#[no_mangle]
pub extern "C" fn cuDeviceGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    dev: CUdevice,
) -> CUresult {
    ffi_try(|| {
        if pi.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let info = rt
            .devices()
            .get(dev as usize)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let (core_khz, mem_khz, bus_bits, l2_bytes) = isa_hw_metrics(info.isa);
        let lds = info.features.lds_bytes_per_cu as c_int;
        let unified = c_int::from(info.features.unified_memory);
        let val = match attrib {
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X => 1024,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y => 1024,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z => 64,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X => 2_147_483_647,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y => 65_535,
            CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z => 65_535,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK => lds,
            CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY => 65_536,
            CU_DEVICE_ATTRIBUTE_WARP_SIZE => cuda_warp_size(info),
            CU_DEVICE_ATTRIBUTE_MAX_PITCH => 2_147_483_647,
            CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK => 65_536,
            CU_DEVICE_ATTRIBUTE_CLOCK_RATE => core_khz,
            CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT => 512,
            CU_DEVICE_ATTRIBUTE_GPU_OVERLAP => 1,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => info.features.compute_units as c_int,
            CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT => 0,
            CU_DEVICE_ATTRIBUTE_INTEGRATED => unified,
            CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY => 1,
            CU_DEVICE_ATTRIBUTE_COMPUTE_MODE => 0,
            CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS => 1,
            CU_DEVICE_ATTRIBUTE_ECC_ENABLED => 0,
            CU_DEVICE_ATTRIBUTE_PCI_BUS_ID => pci_address(info).bus.into(),
            CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID => pci_address(info).device.into(),
            CU_DEVICE_ATTRIBUTE_TCC_DRIVER => 0,
            CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE => mem_khz,
            CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH => bus_bits,
            CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE => l2_bytes,
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR => 2048,
            CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT => 2,
            CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING => 1,
            CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID => pci_address(info).domain.into(),
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => {
                reported_cuda_compute_capability_for(info).0
            }
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => {
                reported_cuda_compute_capability_for(info).1
            }
            CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR => lds,
            CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR => 65_536,
            CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY => 1,
            CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD => 0,
            CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID => 0,
            CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO => 2,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS => unified,
            CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS => 1,
            CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM => 1,
            CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH => 0,
            CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH => 0,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN => {
                shared_memory_optin_bytes(info) as c_int
            }
            CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES => 0,
            CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES => unified,
            CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST => unified,
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED => {
                c_int::from(std::env::var("AMDA_DISABLE_VMM").as_deref() != Ok("1"))
            }
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR => 32,
            CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE => 0,
            CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE => 0,
            CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK => 0,
            CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED => 0,
            CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED => 1,
            CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED => 0,
            crate::types::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS
            | crate::types::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING
            | crate::types::CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES
            | crate::types::CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH
            | crate::types::CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED
            | crate::types::CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR
            | crate::types::CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED
            | crate::types::CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED
            | crate::types::CU_DEVICE_ATTRIBUTE_TENSOR_MAP_ACCESS_SUPPORTED
            | crate::types::CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED
            | crate::types::CU_DEVICE_ATTRIBUTE_UNIFIED_FUNCTION_POINTERS
            | crate::types::CU_DEVICE_ATTRIBUTE_NUMA_CONFIG
            | crate::types::CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED
            | crate::types::CU_DEVICE_ATTRIBUTE_MPS_ENABLED
            | crate::types::CU_DEVICE_ATTRIBUTE_D3D12_CIG_SUPPORTED
            | crate::types::CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK
            | crate::types::CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH
            | crate::types::CU_DEVICE_ATTRIBUTE_VULKAN_CIG_SUPPORTED
            | crate::types::CU_DEVICE_ATTRIBUTE_GPU_PCI_DEVICE_ID
            | crate::types::CU_DEVICE_ATTRIBUTE_GPU_PCI_SUBSYSTEM_ID
            | crate::types::CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
            | crate::types::CU_DEVICE_ATTRIBUTE_HOST_NUMA_MEMORY_POOLS_SUPPORTED => 0,
            crate::types::CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS
            | crate::types::CU_DEVICE_ATTRIBUTE_MEM_SYNC_DOMAIN_COUNT => 1,
            crate::types::CU_DEVICE_ATTRIBUTE_NUMA_ID
            | crate::types::CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID => -1,
            _ => {
                log_unrecognized_device_attrib_once(attrib, dev);
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
        };
        unsafe {
            *pi = val;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGetErrorName(error: CUresult, pStr: *mut *const c_char) -> CUresult {
    ffi_try(|| {
        if pStr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let name: &'static [u8] = match error {
            CUresult::CUDA_SUCCESS => b"CUDA_SUCCESS\0",
            CUresult::CUDA_ERROR_INVALID_VALUE => b"CUDA_ERROR_INVALID_VALUE\0",
            CUresult::CUDA_ERROR_OUT_OF_MEMORY => b"CUDA_ERROR_OUT_OF_MEMORY\0",
            CUresult::CUDA_ERROR_NOT_INITIALIZED => b"CUDA_ERROR_NOT_INITIALIZED\0",
            CUresult::CUDA_ERROR_INVALID_IMAGE => b"CUDA_ERROR_INVALID_IMAGE\0",
            CUresult::CUDA_ERROR_INVALID_CONTEXT => b"CUDA_ERROR_INVALID_CONTEXT\0",
            CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU => b"CUDA_ERROR_NO_BINARY_FOR_GPU\0",
            CUresult::CUDA_ERROR_INVALID_HANDLE => b"CUDA_ERROR_INVALID_HANDLE\0",
            CUresult::CUDA_ERROR_NOT_FOUND => b"CUDA_ERROR_NOT_FOUND\0",
            CUresult::CUDA_ERROR_NOT_READY => b"CUDA_ERROR_NOT_READY\0",
            CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
                b"CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED\0"
            }
            CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED => {
                b"CUDA_ERROR_PEER_ACCESS_NOT_ENABLED\0"
            }
            CUresult::CUDA_ERROR_LAUNCH_FAILED => b"CUDA_ERROR_LAUNCH_FAILED\0",
            CUresult::CUDA_ERROR_NOT_SUPPORTED => b"CUDA_ERROR_NOT_SUPPORTED\0",
            CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED => {
                b"CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED\0"
            }
            CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED => {
                b"CUDA_ERROR_STREAM_CAPTURE_INVALIDATED\0"
            }
            CUresult::CUDA_ERROR_UNKNOWN => b"CUDA_ERROR_UNKNOWN\0",
        };
        unsafe {
            *pStr = name.as_ptr() as *const c_char;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGetErrorString(error: CUresult, pStr: *mut *const c_char) -> CUresult {
    ffi_try(|| {
        if pStr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let desc: &'static [u8] = match error {
            CUresult::CUDA_SUCCESS => b"no error\0",
            CUresult::CUDA_ERROR_INVALID_VALUE => b"invalid argument\0",
            CUresult::CUDA_ERROR_OUT_OF_MEMORY => b"out of memory\0",
            CUresult::CUDA_ERROR_NOT_INITIALIZED => b"initialization error\0",
            CUresult::CUDA_ERROR_INVALID_IMAGE => b"device kernel image is invalid\0",
            CUresult::CUDA_ERROR_INVALID_CONTEXT => b"invalid device context\0",
            CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU => b"no kernel image is available for execution on the device\0",
            CUresult::CUDA_ERROR_INVALID_HANDLE => b"invalid resource handle\0",
            CUresult::CUDA_ERROR_NOT_FOUND => b"named symbol not found\0",
            CUresult::CUDA_ERROR_NOT_READY => b"device not ready\0",
            CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
                b"peer access is already enabled\0"
            }
            CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED => {
                b"peer access has not been enabled\0"
            }
            CUresult::CUDA_ERROR_LAUNCH_FAILED => b"unspecified launch failure\0",
            CUresult::CUDA_ERROR_NOT_SUPPORTED => b"operation not supported\0",
            CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED => {
                b"operation not permitted when stream is capturing\0"
            }
            CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED => {
                b"operation failed due to a previous error during capture\0"
            }
            CUresult::CUDA_ERROR_UNKNOWN => b"unknown error\0",
        };
        unsafe {
            *pStr = desc.as_ptr() as *const c_char;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetProperties(prop: *mut CUdevprop, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if prop.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let info = get_device_info(dev as usize)?;
        let (core_khz, _, _, _) = isa_hw_metrics(info.isa);
        let out = CUdevprop {
            maxThreadsPerBlock: 1024,
            maxThreadsDim: [1024, 1024, 64],
            maxGridSize: [2_147_483_647, 65_535, 65_535],
            sharedMemPerBlock: info.features.lds_bytes_per_cu as c_int,
            totalConstantMemory: 65_536,
            SIMDWidth: info.isa.native_wave_size() as c_int,
            memPitch: 2_147_483_647,
            regsPerBlock: 65_536,
            clockRate: core_khz,
            textureAlign: 512,
        };
        unsafe {
            *prop = out;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetPCIBusId(
    pciBusId: *mut c_char,
    len: c_int,
    dev: CUdevice,
) -> CUresult {
    ffi_try(|| {
        if pciBusId.is_null() || len <= 0 || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        if (dev as usize) >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let pci = pci_address(&rt.devices()[dev as usize]);
        let formatted = format!(
            "{:04x}:{:02x}:{:02x}.{:x}",
            pci.domain, pci.bus, pci.device, pci.function
        );
        let bytes = formatted.as_bytes();
        if (len as usize) <= bytes.len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), pciBusId as *mut u8, bytes.len());
            *pciBusId.add(bytes.len()) = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetByPCIBusId(dev: *mut CUdevice, pciBusId: *const c_char) -> CUresult {
    ffi_try(|| {
        if dev.is_null() || pciBusId.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let s = unsafe {
            CStr::from_ptr(pciBusId)
                .to_str()
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?
        };
        let ord = parse_pci_bus_id_ordinal(s, rt.devices())
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        unsafe {
            *dev = ord as CUdevice;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetUuid(uuid: *mut CUuuid, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if uuid.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let info = get_device_info(dev as usize)?;
        let out = CUuuid {
            bytes: device_uuid(&info).map(|byte| byte as c_char),
        };
        unsafe {
            *uuid = out;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDeviceGetUuid_v2(uuid: *mut CUuuid, dev: CUdevice) -> CUresult {
    cuDeviceGetUuid(uuid, dev)
}

#[no_mangle]
pub extern "C" fn cuCtxCreate_v2(
    pctx: *mut CUcontext,
    _flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    ffi_try(|| {
        if pctx.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let ctx = rt.create_context(dev as usize).map_err(map_runtime_err)?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.contexts.insert(id, ctx);
        push_ctx_id(id);
        unsafe {
            *pctx = id as CUcontext;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult {
    ffi_try(|| {
        if ctx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let id = ctx as usize;
        let mut g = global().lock().expect("global lock");
        if g.contexts.remove(&id).is_none() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let primary_devs: Vec<usize> = g
            .primary_contexts
            .iter()
            .filter_map(|(&dev, &cid)| (cid == id).then_some(dev))
            .collect();
        for dev in primary_devs {
            g.primary_contexts.remove(&dev);
            g.primary_ctx_refcounts.remove(&dev);
        }
        remove_ctx_from_stack(id);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxPushCurrent_v2(ctx: CUcontext) -> CUresult {
    ffi_try(|| {
        if ctx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        let id = ctx as usize;
        let g = global().lock().expect("global lock");
        if !g.contexts.contains_key(&id) {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        push_ctx_id(id);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxPopCurrent_v2(pctx: *mut CUcontext) -> CUresult {
    ffi_try(|| {
        if !pctx.is_null() {
            unsafe {
                *pctx = core::ptr::null_mut();
            }
        }
        let Some(id) = pop_ctx_id() else {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        };
        if !pctx.is_null() {
            unsafe {
                *pctx = id as CUcontext;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult {
    ffi_try(|| {
        if ctx.is_null() {
            set_current_ctx_id(None);
            return Ok(());
        }
        let id = ctx as usize;
        let g = global().lock().expect("global lock");
        if !g.contexts.contains_key(&id) {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        set_current_ctx_id(Some(id));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult {
    ffi_try(|| {
        if pctx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        unsafe {
            *pctx = current_ctx_id().unwrap_or(0) as CUcontext;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetDevice(device: *mut CUdevice) -> CUresult {
    ffi_try(|| {
        if device.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        unsafe {
            *device = ctx.device_index() as CUdevice;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetApiVersion(ctx: CUcontext, version: *mut c_uint) -> CUresult {
    ffi_try(|| {
        if version.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if ctx.is_null() {
            let _ = current_context()?;
        } else {
            let g = global().lock().expect("global lock");
            if !g.contexts.contains_key(&(ctx as usize)) {
                return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
            }
        }
        unsafe {
            *version = CUDA_CONTEXT_API_VERSION;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetStreamPriorityRange(
    leastPriority: *mut c_int,
    greatestPriority: *mut c_int,
) -> CUresult {
    ffi_try(|| {
        let _ = current_context()?;
        if !leastPriority.is_null() {
            unsafe {
                *leastPriority = 0;
            }
        }
        if !greatestPriority.is_null() {
            unsafe {
                *greatestPriority = -1;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxSetLimit(limit: c_int, value: usize) -> CUresult {
    ffi_try(|| {
        let (_, ctx) = current_context()?;
        set_device_limit_for(ctx.device_index(), limit, value)
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetLimit(pvalue: *mut usize, limit: c_int) -> CUresult {
    ffi_try(|| {
        if pvalue.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let val = get_device_limit_for(ctx.device_index(), limit)?;
        unsafe {
            *pvalue = val;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxSetCacheConfig(config: c_int) -> CUresult {
    ffi_try(|| {
        let (_, ctx) = current_context()?;
        set_device_cache_config_for(ctx.device_index(), config)
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetCacheConfig(pconfig: *mut c_int) -> CUresult {
    ffi_try(|| {
        if pconfig.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let cfg = get_device_cache_config_for(ctx.device_index());
        unsafe {
            *pconfig = cfg;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if pctx.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let dev_idx = dev as usize;
        let rt = get_runtime()?;
        if dev_idx >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        let ctx_id = if let Some(&existing) = g.primary_contexts.get(&dev_idx) {
            if g.contexts.contains_key(&existing) {
                let rc = g.primary_ctx_refcounts.entry(dev_idx).or_insert(0);
                *rc += 1;
                existing
            } else {
                let ctx = rt.create_context(dev_idx).map_err(map_runtime_err)?;
                let id = g.alloc_handle();
                g.contexts.insert(id, ctx);
                g.primary_contexts.insert(dev_idx, id);
                g.primary_ctx_refcounts.insert(dev_idx, 1);
                id
            }
        } else {
            let ctx = rt.create_context(dev_idx).map_err(map_runtime_err)?;
            let id = g.alloc_handle();
            g.contexts.insert(id, ctx);
            g.primary_contexts.insert(dev_idx, id);
            g.primary_ctx_refcounts.insert(dev_idx, 1);
            id
        };
        unsafe {
            *pctx = ctx_id as CUcontext;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDevicePrimaryCtxRelease_v2(dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let dev_idx = dev as usize;
        let rt = get_runtime()?;
        if dev_idx >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        let Some(rc) = g.primary_ctx_refcounts.get_mut(&dev_idx) else {
            return Ok(());
        };
        *rc = rc.saturating_sub(1);
        if *rc == 0 {
            g.primary_ctx_refcounts.remove(&dev_idx);
            if let Some(ctx_id) = g.primary_contexts.remove(&dev_idx) {
                g.contexts.remove(&ctx_id);
                remove_ctx_from_stack(ctx_id);
            }
        }
        Ok(())
    })
}

pub(crate) fn invalidate_device_captures(dev: usize) -> bool {
    let global_mode = crate::types::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL as c_uint;
    let mut g = global().lock().expect("global lock");
    let dev_ctx_ids: Vec<usize> = g
        .contexts
        .iter()
        .filter_map(|(&cid, ctx)| (ctx.device_index() == dev).then_some(cid))
        .collect();
    let mut invalidated_any = false;
    for cap in g.active_captures.values_mut() {
        if dev_ctx_ids.contains(&cap.ctx_id) || cap.mode == global_mode {
            cap.invalidated = true;
            invalidated_any = true;
        }
    }
    invalidated_any
}

#[no_mangle]
pub extern "C" fn cuCtxSynchronize() -> CUresult {
    ffi_try(|| {
        flush_all_deferred_streams()?;
        let (ctx_id, ctx) = current_context()?;
        let global_mode =
            crate::types::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL as c_uint;
        {
            let mut g = global().lock().expect("global lock");
            let mut blocked = false;
            for cap in g.active_captures.values_mut() {
                if cap.ctx_id == ctx_id || cap.mode == global_mode {
                    cap.invalidated = true;
                    blocked = true;
                }
            }
            if blocked {
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
            }
        }
        ctx.synchronize().map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult {
    ffi_try(|| {
        if free.is_null() || total.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let total_bytes = ctx.device_info().vram_bytes as usize;
        let stats = ctx.memory_stats();
        let used = stats.active_bytes.saturating_add(stats.pooled_bytes);
        unsafe {
            *total = total_bytes;
            *free = total_bytes.saturating_sub(used);
        }
        Ok(())
    })
}

pub(crate) fn validate_stream_handle(hStream: CUstream) -> CUresult {
    if is_default_stream(hStream) {
        return CUresult::CUDA_SUCCESS;
    }
    let g = global().lock().expect("global lock");
    if g.streams.contains_key(&(hStream as usize)) {
        CUresult::CUDA_SUCCESS
    } else {
        CUresult::CUDA_ERROR_INVALID_HANDLE
    }
}

#[no_mangle]
pub extern "C" fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
    ffi_try(|| {
        if dptr.is_null() || bytesize == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let ptr = ctx.alloc(bytesize).map_err(map_runtime_err)?;
        unsafe {
            *dptr = ptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult {
    ffi_try(|| {
        if dptr == 0 {
            return Ok(());
        }
        flush_all_deferred_streams()?;
        let owner_ctx = is_device_ptr(dptr).and_then(|(cid, _)| context_by_id(cid));
        let ctx = match owner_ctx {
            Some(c) => c,
            None => current_context()?.1,
        };
        if let Some(managed_res) = crate::runtime::try_free_managed_zero_copy(&ctx, dptr) {
            return managed_res;
        }
        ctx.free(dptr).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemAllocManaged(
    dptr: *mut CUdeviceptr,
    bytesize: usize,
    flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if dptr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let ptr = crate::runtime::alloc_managed_zero_copy(&ctx, bytesize, flags)?;
        unsafe {
            *dptr = ptr;
        }
        Ok(())
    })
}

fn validate_managed_target_device(dev: CUdevice) -> Result<(), CUresult> {
    if dev == -1 {
        return Ok(());
    }
    if dev < 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let rt = get_or_init_runtime()?;
    if (dev as usize) < rt.devices().len() {
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_VALUE)
    }
}

fn validate_managed_target_location(loc: CUmemLocation) -> Result<(), CUresult> {
    match loc.type_ {
        CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE => {
            if loc.id < 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let rt = get_or_init_runtime()?;
            if (loc.id as usize) < rt.devices().len() {
                Ok(())
            } else {
                Err(CUresult::CUDA_ERROR_INVALID_VALUE)
            }
        }
        CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST
        | CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST_NUMA
        | CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT => {
            if loc.id < -1 {
                Err(CUresult::CUDA_ERROR_INVALID_VALUE)
            } else {
                Ok(())
            }
        }
        _ => Err(CUresult::CUDA_ERROR_INVALID_VALUE),
    }
}

#[no_mangle]
pub extern "C" fn cuMemPrefetchAsync(
    dptr: CUdeviceptr,
    count: usize,
    dstDevice: CUdevice,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        validate_stream(hStream)?;
        validate_managed_target_device(dstDevice)?;
        if count == 0 {
            return Ok(());
        }
        if dptr == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        // AMDA managed allocations use 1:1 SVM `USERPTR` coherent mappings, so prefetch succeeds without data migration.
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemPrefetchAsync_v2(
    dptr: CUdeviceptr,
    count: usize,
    location: CUmemLocation,
    flags: c_uint,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        if flags != 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        validate_stream(hStream)?;
        validate_managed_target_location(location)?;
        if count == 0 {
            return Ok(());
        }
        if dptr == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAdvise(
    dptr: CUdeviceptr,
    count: usize,
    advice: c_int,
    device: CUdevice,
) -> CUresult {
    ffi_try(|| {
        if !(1..=6).contains(&advice) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        validate_managed_target_device(device)?;
        if count == 0 {
            return Ok(());
        }
        if dptr == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAdvise_v2(
    dptr: CUdeviceptr,
    count: usize,
    advice: c_int,
    location: CUmemLocation,
) -> CUresult {
    ffi_try(|| {
        if !(1..=6).contains(&advice) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        validate_managed_target_location(location)?;
        if count == 0 {
            return Ok(());
        }
        if dptr == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemHostAlloc(
    pp: *mut *mut c_void,
    bytesize: usize,
    Flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if pp.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let ptr = crate::runtime::host_alloc_zero_copy(Some(&ctx), bytesize, Flags)?;
        unsafe {
            *pp = ptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAllocHost_v2(pp: *mut *mut c_void, bytesize: usize) -> CUresult {
    cuMemHostAlloc(pp, bytesize, 0)
}

#[no_mangle]
pub extern "C" fn cuMemFreeHost(p: *mut c_void) -> CUresult {
    ffi_try(|| {
        if p.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        crate::runtime::host_free_zero_copy(p)
    })
}

#[no_mangle]
pub extern "C" fn cuMemHostRegister_v2(
    p: *mut c_void,
    bytesize: usize,
    Flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        let (_, ctx) = current_context()?;
        crate::runtime::host_register_zero_copy(&ctx, p, bytesize, Flags)
    })
}

#[no_mangle]
pub extern "C" fn cuMemHostUnregister(p: *mut c_void) -> CUresult {
    ffi_try(|| crate::runtime::host_unregister_zero_copy(p))
}

#[no_mangle]
pub extern "C" fn cuMemHostGetDevicePointer_v2(
    pdptr: *mut CUdeviceptr,
    p: *mut c_void,
    Flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if pdptr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let dptr = crate::runtime::host_get_device_pointer_zero_copy(&ctx, p, Flags)?;
        unsafe {
            *pdptr = dptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAllocAsync(
    dptr: *mut CUdeviceptr,
    bytesize: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        if dptr.is_null() || bytesize == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, ctx, is_capturing) = if is_default_stream(hStream) {
            let (ctx_id, ctx) = current_context()?;
            let g = global().lock().expect("global lock");
            let capturing = match g.stream_capture(ctx_id, hStream) {
                Some(cap) if cap.invalidated => {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                Some(_) => true,
                None => false,
            };
            (ctx_id, ctx, capturing)
        } else {
            let g = global().lock().expect("global lock");
            let st = g
                .streams
                .get(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx_id = st.ctx_id;
            let ctx = g
                .contexts
                .get(&ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let capturing = match st.capture.and_then(|id| g.active_captures.get(&id)) {
                Some(cap) if cap.invalidated => {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                Some(_) => true,
                None => false,
            };
            (ctx_id, ctx, capturing)
        };

        let ptr = ctx.alloc(bytesize).map_err(map_runtime_err)?;
        if is_capturing {
            let mut g = global().lock().expect("global lock");
            match g.stream_capture_mut(ctx_id, hStream) {
                Some(cap) if !cap.invalidated => {
                    cap.captured_allocs.push((ptr, bytesize));
                }
                Some(_) => {
                    drop(g);
                    let _ = ctx.free(ptr);
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                None => {
                    drop(g);
                    let _ = ctx.free(ptr);
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
            }
        }
        unsafe {
            *dptr = ptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemFreeAsync(dptr: CUdeviceptr, hStream: CUstream) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let (ctx_for_capture, valid_ptr_for_capture) = if dptr != 0 {
            let owner_ctx = is_device_ptr(dptr).and_then(|(cid, _)| context_by_id(cid));
            let ctx = if let Some(c) = owner_ctx {
                c
            } else if is_default_stream(hStream) {
                current_context()?.1
            } else {
                let g = global().lock().expect("global lock");
                let st = g
                    .streams
                    .get(&(hStream as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                g.contexts
                    .get(&st.ctx_id)
                    .cloned()
                    .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?
            };
            let ok = (ctx.contains_device_ptr(dptr).is_some()
                || crate::runtime::lookup_managed_device_ptr(dptr).is_some())
                && !ctx.vmm().contains_va(dptr);
            (Some(ctx), ok)
        } else {
            (None, true)
        };

        let maybe_ctx = try_capture_stream_op(hStream, |cap, _| {
            if dptr == 0 {
                return Ok(());
            }
            if !valid_ptr_for_capture {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            cap.deferred_frees.insert(dptr);
            Ok(())
        })?;

        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if dptr == 0 {
            return Ok(());
        }
        let target_ctx = ctx_for_capture.as_ref().unwrap_or(&ctx);
        target_ctx.free(dptr).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemsetD8_v2(dstDevice: CUdeviceptr, uc: u8, N: usize) -> CUresult {
    ffi_try(|| {
        if N == 0 {
            return Ok(());
        }
        if dstDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let dst_gpu =
            crate::runtime::resolve_pinned_host_attributes(Some(&ctx), dstDevice as usize)
                .map_or(dstDevice, |(_, gpu_ptr)| gpu_ptr as CUdeviceptr);
        ctx.memset_d8(dst_gpu, uc, N).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemsetD32_v2(dstDevice: CUdeviceptr, ui: c_uint, N: usize) -> CUresult {
    ffi_try(|| {
        if N == 0 {
            return Ok(());
        }
        if dstDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let dst_gpu =
            crate::runtime::resolve_pinned_host_attributes(Some(&ctx), dstDevice as usize)
                .map_or(dstDevice, |(_, gpu_ptr)| gpu_ptr as CUdeviceptr);
        ctx.memset_d32(dst_gpu, ui, N).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyHtoD_v2(
    dstDevice: CUdeviceptr,
    srcHost: *const c_void,
    byteCount: usize,
) -> CUresult {
    ffi_try(|| {
        if byteCount == 0 {
            return Ok(());
        }
        flush_all_deferred_streams()?;
        if dstDevice == 0 || srcHost.is_null() || byteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let src = unsafe { std::slice::from_raw_parts(srcHost as *const u8, byteCount) };
        ctx.copy_htod(dstDevice, src).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoH_v2(
    dstHost: *mut c_void,
    srcDevice: CUdeviceptr,
    byteCount: usize,
) -> CUresult {
    ffi_try(|| {
        if byteCount == 0 {
            return Ok(());
        }
        flush_all_deferred_streams()?;
        if dstHost.is_null() || srcDevice == 0 || byteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let dst = unsafe { std::slice::from_raw_parts_mut(dstHost as *mut u8, byteCount) };
        ctx.copy_dtoh(dst, srcDevice).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoD_v2(
    dstDevice: CUdeviceptr,
    srcDevice: CUdeviceptr,
    byteCount: usize,
) -> CUresult {
    ffi_try(|| {
        if byteCount == 0 {
            return Ok(());
        }
        flush_all_deferred_streams()?;
        if dstDevice == 0 || srcDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if let (Some((d_cid, d_dev)), Some((s_cid, s_dev))) =
            (is_device_ptr(dstDevice), is_device_ptr(srcDevice))
        {
            if d_dev != s_dev {
                let rt = get_runtime()?;
                if let Some(s_ctx) = context_by_id(s_cid) {
                    s_ctx.synchronize().map_err(map_runtime_err)?;
                }
                if let Some(d_ctx) = context_by_id(d_cid) {
                    d_ctx.synchronize().map_err(map_runtime_err)?;
                }
                return rt
                    .copy_peer(d_dev, dstDevice, s_dev, srcDevice, byteCount)
                    .map_err(map_runtime_err);
            }
        }
        let (_, ctx) = current_context()?;
        ctx.copy_dtod(dstDevice, srcDevice, byteCount)
            .map_err(map_runtime_err)
    })
}

fn try_capture_stream_op<F>(
    hStream: CUstream,
    record_fn: F,
) -> Result<Option<Arc<Context>>, CUresult>
where
    F: FnOnce(&mut ActiveStreamCapture, CaptureStreamKey) -> Result<(), CUresult>,
{
    if is_default_stream(hStream) {
        let (ctx_id, ctx) = current_context()?;
        let mut g = global().lock().expect("global lock");
        if let Some(cap) = g.stream_capture_mut(ctx_id, hStream) {
            if cap.invalidated {
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
            }
            if let Err(err) = record_fn(cap, CaptureStreamKey::Default(ctx_id)) {
                cap.invalidated = true;
                return Err(err);
            }
            return Ok(None);
        }
        Ok(Some(ctx))
    } else {
        let st_key = hStream as usize;
        let mut g = global().lock().expect("global lock");
        let ctx_id = g
            .streams
            .get(&st_key)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .ctx_id;
        let ctx = g
            .contexts
            .get(&ctx_id)
            .cloned()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        if let Some(cap) = g.stream_capture_mut(ctx_id, hStream) {
            if cap.invalidated {
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
            }
            if let Err(err) = record_fn(cap, CaptureStreamKey::Stream(st_key)) {
                cap.invalidated = true;
                return Err(err);
            }
            return Ok(None);
        }
        Ok(Some(ctx))
    }
}

#[no_mangle]
pub extern "C" fn cuMemsetD8Async(
    dstDevice: CUdeviceptr,
    uc: u8,
    N: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        // Resolve pinned/registered host UVA pointers before taking `global()` lock inside capture.
        let dst_gpu = if N > 0 && dstDevice != 0 {
            current_context()
                .ok()
                .and_then(|(_, c)| {
                    crate::runtime::resolve_pinned_host_attributes(Some(&c), dstDevice as usize)
                })
                .map_or(dstDevice, |(_, gpu_ptr)| gpu_ptr as CUdeviceptr)
        } else {
            dstDevice
        };
        let maybe_ctx = try_capture_stream_op(hStream, |cap, stream_key| {
            if N == 0 {
                return Ok(());
            }
            if dst_gpu == 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps = cap.deps_for_stream(stream_key);
            let node_idx = cap
                .graph
                .add_memset_d8_node(dst_gpu, uc, N, &deps)
                .map_err(map_runtime_err)?;
            cap.set_stream_dep(stream_key, node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if N == 0 {
            return Ok(());
        }
        if dst_gpu == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        ctx.memset_d8_on_stream(dst_gpu, uc, N, stream)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemsetD32Async(
    dstDevice: CUdeviceptr,
    ui: c_uint,
    N: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let _ = N
            .checked_mul(4)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        // Resolve pinned/registered host UVA pointers before taking `global()` lock inside capture.
        let dst_gpu = if N > 0 && dstDevice != 0 {
            current_context()
                .ok()
                .and_then(|(_, c)| {
                    crate::runtime::resolve_pinned_host_attributes(Some(&c), dstDevice as usize)
                })
                .map_or(dstDevice, |(_, gpu_ptr)| gpu_ptr as CUdeviceptr)
        } else {
            dstDevice
        };
        let maybe_ctx = try_capture_stream_op(hStream, |cap, stream_key| {
            if N == 0 {
                return Ok(());
            }
            if dst_gpu == 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps = cap.deps_for_stream(stream_key);
            let node_idx = cap
                .graph
                .add_memset_d32_node(dst_gpu, ui, N, &deps)
                .map_err(map_runtime_err)?;
            cap.set_stream_dep(stream_key, node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if N == 0 {
            return Ok(());
        }
        if dst_gpu == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        ctx.memset_d32_on_stream(dst_gpu, ui, N, stream)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyHtoDAsync_v2(
    dstDevice: CUdeviceptr,
    srcHost: *const c_void,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let maybe_ctx = try_capture_stream_op(hStream, |cap, stream_key| {
            if ByteCount == 0 {
                return Ok(());
            }
            if dstDevice == 0 || srcHost.is_null() || ByteCount > isize::MAX as usize {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps = cap.deps_for_stream(stream_key);
            let node_idx = cap
                .graph
                .add_memcpy_htod_live_node(dstDevice, srcHost as usize, ByteCount, &deps)
                .map_err(map_runtime_err)?;
            cap.set_stream_dep(stream_key, node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if ByteCount == 0 {
            return Ok(());
        }
        if dstDevice == 0 || srcHost.is_null() || ByteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let src = unsafe { std::slice::from_raw_parts(srcHost as *const u8, ByteCount) };
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        if let Some(src_gpu_va) =
            crate::runtime::resolve_pinned_host_range(&ctx, srcHost as usize, ByteCount)
        {
            if ctx
                .copy_htod_async_userptr(dstDevice, src_gpu_va, ByteCount, stream)
                .map_err(map_runtime_err)?
            {
                return Ok(());
            }
        }
        if ctx
            .copy_htod_async_staged(dstDevice, src, stream)
            .map_err(map_runtime_err)?
        {
            return Ok(());
        }
        ctx.copy_htod_on_stream(dstDevice, src, stream)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoHAsync_v2(
    dstHost: *mut c_void,
    srcDevice: CUdeviceptr,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let maybe_ctx = try_capture_stream_op(hStream, |cap, stream_key| {
            if ByteCount == 0 {
                return Ok(());
            }
            if dstHost.is_null() || srcDevice == 0 || ByteCount > isize::MAX as usize {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps = cap.deps_for_stream(stream_key);
            let node_idx = cap
                .graph
                .add_memcpy_dtoh_node(dstHost as usize, srcDevice, ByteCount, &deps)
                .map_err(map_runtime_err)?;
            cap.set_stream_dep(stream_key, node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if ByteCount == 0 {
            return Ok(());
        }
        if dstHost.is_null() || srcDevice == 0 || ByteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(dstHost as *mut u8, ByteCount) };
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        if let Some(dst_gpu_va) =
            crate::runtime::resolve_pinned_host_range(&ctx, dstHost as usize, ByteCount)
        {
            if ctx
                .copy_dtoh_async_userptr(dst_gpu_va, srcDevice, ByteCount, stream)
                .map_err(map_runtime_err)?
            {
                return Ok(());
            }
        }
        ctx.copy_dtoh_on_stream(dst, srcDevice, stream)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoDAsync_v2(
    dstDevice: CUdeviceptr,
    srcDevice: CUdeviceptr,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        let cross_dev_ptrs = (ByteCount > 0 && dstDevice != 0 && srcDevice != 0)
            .then(|| (is_device_ptr(dstDevice), is_device_ptr(srcDevice)));
        let is_cross_dev = matches!(
            cross_dev_ptrs,
            Some((Some((_, d_dev)), Some((_, s_dev)))) if d_dev != s_dev
        );
        let maybe_ctx = try_capture_stream_op(hStream, |cap, stream_key| {
            if ByteCount == 0 {
                return Ok(());
            }
            if dstDevice == 0 || srcDevice == 0 {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            if is_cross_dev {
                cap.invalidated = true;
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
            }
            let deps = cap.deps_for_stream(stream_key);
            let node_idx = cap
                .graph
                .add_memcpy_dtod_node(dstDevice, srcDevice, ByteCount, &deps)
                .map_err(map_runtime_err)?;
            cap.set_stream_dep(stream_key, node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if ByteCount == 0 {
            return Ok(());
        }
        if dstDevice == 0 || srcDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if let (Some((d_cid, d_dev)), Some((s_cid, s_dev))) =
            (is_device_ptr(dstDevice), is_device_ptr(srcDevice))
        {
            if d_dev != s_dev {
                let rt = get_runtime()?;
                if let Some(s_ctx) = context_by_id(s_cid) {
                    s_ctx.synchronize().map_err(map_runtime_err)?;
                }
                if let Some(d_ctx) = context_by_id(d_cid) {
                    d_ctx.synchronize().map_err(map_runtime_err)?;
                }
                return rt
                    .copy_peer(d_dev, dstDevice, s_dev, srcDevice, ByteCount)
                    .map_err(map_runtime_err);
            }
        }
        let stream = if is_default_stream(hStream) {
            None
        } else {
            let g = global().lock().expect("global lock");
            g.streams.get(&(hStream as usize)).map(|st| st.stream)
        };
        ctx.copy_dtod_on_stream(dstDevice, srcDevice, ByteCount, stream)
            .map_err(map_runtime_err)
    })
}

pub(crate) fn cuMemcpyHtoHAsync_internal(
    dstHost: *mut c_void,
    srcHost: *const c_void,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        let maybe_ctx = try_capture_stream_op(hStream, |cap, stream_key| {
            if ByteCount == 0 {
                return Ok(());
            }
            if dstHost.is_null() || srcHost.is_null() || ByteCount > isize::MAX as usize {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let deps = cap.deps_for_stream(stream_key);
            let node_idx = cap
                .graph
                .add_memcpy_htoh_node(dstHost as usize, srcHost as usize, ByteCount, &deps)
                .map_err(map_runtime_err)?;
            cap.set_stream_dep(stream_key, node_idx);
            Ok(())
        })?;
        let Some(ctx) = maybe_ctx else {
            return Ok(());
        };
        if ByteCount == 0 {
            return Ok(());
        }
        if dstHost.is_null() || srcHost.is_null() || ByteCount > isize::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        ctx.flush_dirty_queues().map_err(map_runtime_err)?;
        let dst_addr = dstHost as usize;
        let src_addr = srcHost as usize;
        if dst_addr.abs_diff(src_addr) >= ByteCount {
            let src_slice = unsafe { std::slice::from_raw_parts(srcHost as *const u8, ByteCount) };
            let dst_slice =
                unsafe { std::slice::from_raw_parts_mut(dstHost as *mut u8, ByteCount) };
            dst_slice.copy_from_slice(src_slice);
        } else if dst_addr != src_addr {
            unsafe {
                core::ptr::copy(srcHost as *const u8, dstHost as *mut u8, ByteCount);
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyAsync(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    let dst_dev = is_device_ptr(dst).is_some();
    let src_dev = is_device_ptr(src).is_some();
    match (dst_dev, src_dev) {
        (true, true) => cuMemcpyDtoDAsync_v2(dst, src, ByteCount, hStream),
        (true, false) => cuMemcpyHtoDAsync_v2(dst, src as *const c_void, ByteCount, hStream),
        (false, true) => cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, ByteCount, hStream),
        (false, false) => {
            cuMemcpyHtoHAsync_internal(dst as *mut c_void, src as *const c_void, ByteCount, hStream)
        }
    }
}

// ============================================================================
// Virtual Memory Management (VMM) Driver Entry Points
// ============================================================================

fn vmm_context_for_reserve() -> Result<Arc<Context>, CUresult> {
    if let Ok((_, ctx)) = current_context() {
        Ok(ctx)
    } else {
        let _ = get_runtime()?;
        ensure_initialized_and_context(0)
    }
}

fn vmm_context_for_device(dev: usize) -> Result<Arc<Context>, CUresult> {
    if let Ok((_, ctx)) = current_context() {
        if ctx.device_index() == dev {
            return Ok(ctx);
        }
    }
    let _ = get_runtime()?;
    ensure_initialized_and_context(dev)
}

fn vmm_context_for_va(va: u64) -> Result<Arc<Context>, CUresult> {
    if va == 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    {
        let g = global().lock().expect("global lock");
        for ctx in g.contexts.values() {
            if ctx.vmm().contains_va(va) {
                return Ok(Arc::clone(ctx));
            }
        }
    }
    let _ = get_runtime()?;
    Err(CUresult::CUDA_ERROR_INVALID_VALUE)
}

fn vmm_context_for_handle(handle: u64) -> Result<Arc<Context>, CUresult> {
    if handle == 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    {
        let g = global().lock().expect("global lock");
        for ctx in g.contexts.values() {
            if ctx.vmm().contains_physical_handle(handle) {
                return Ok(Arc::clone(ctx));
            }
        }
    }
    let _ = get_runtime()?;
    Err(CUresult::CUDA_ERROR_INVALID_VALUE)
}

#[no_mangle]
pub extern "C" fn cuMemGetAllocationGranularity(
    granularity: *mut usize,
    prop: *const CUmemAllocationProp,
    option: CUmemAllocationGranularity_flags,
) -> CUresult {
    ffi_try(|| {
        if granularity.is_null() || prop.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if !matches!(
            option,
            CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM
                | CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        ) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let p = unsafe { &*prop };
        if p.type_ != CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED
            || p.location.type_ != CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE
            || p.location.id < 0
            || !matches!(
                p.requestedHandleTypes,
                CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE
                    | CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            )
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        if (p.location.id as usize) >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let val = match option {
            CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM => VMM_GRANULARITY,
            CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED => {
                VMM_RECOMMENDED_GRANULARITY
            }
        };
        unsafe {
            *granularity = val;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAddressReserve(
    ptr: *mut CUdeviceptr,
    size: usize,
    alignment: usize,
    _addr: CUdeviceptr,
    flags: u64,
) -> CUresult {
    ffi_try(|| {
        if ptr.is_null() || flags != 0 || size == 0 || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if alignment != 0 && !alignment.is_power_of_two() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_reserve()?;
        let va = ctx
            .vmm_address_reserve(size, alignment)
            .map_err(map_runtime_err)?;
        unsafe {
            *ptr = va;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAddressFree(ptr: CUdeviceptr, size: usize) -> CUresult {
    ffi_try(|| {
        if ptr == 0 || size == 0 || !size.is_multiple_of(VMM_GRANULARITY) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_va(ptr)?;
        ctx.vmm_address_free(ptr, size).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemCreate(
    handle: *mut CUmemGenericAllocationHandle,
    size: usize,
    prop: *const CUmemAllocationProp,
    flags: u64,
) -> CUresult {
    ffi_try(|| {
        if handle.is_null()
            || prop.is_null()
            || flags != 0
            || size == 0
            || !size.is_multiple_of(VMM_GRANULARITY)
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let p = unsafe { &*prop };
        if p.type_ != CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED
            || p.location.type_ != CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE
            || p.location.id < 0
            || !matches!(
                p.requestedHandleTypes,
                CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE
                    | CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            )
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let dev = p.location.id as usize;
        if dev >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_device(dev)?;
        let h = ctx.vmm_create_physical(size).map_err(map_runtime_err)?;
        unsafe {
            *handle = h;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemRelease(handle: CUmemGenericAllocationHandle) -> CUresult {
    ffi_try(|| {
        let ctx = vmm_context_for_handle(handle)?;
        ctx.vmm_release_physical(handle).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemMap(
    ptr: CUdeviceptr,
    size: usize,
    offset: usize,
    handle: CUmemGenericAllocationHandle,
    flags: u64,
) -> CUresult {
    ffi_try(|| {
        if flags != 0 || ptr == 0 || size == 0 || handle == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_va(ptr)?;
        ctx.vmm_map(ptr, size, offset, handle)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemUnmap(ptr: CUdeviceptr, size: usize) -> CUresult {
    ffi_try(|| {
        if ptr == 0 || size == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_va(ptr)?;
        ctx.vmm_unmap(ptr, size).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemSetAccess(
    ptr: CUdeviceptr,
    size: usize,
    desc: *const CUmemAccessDesc,
    count: usize,
) -> CUresult {
    ffi_try(|| {
        if ptr == 0 || size == 0 || desc.is_null() || count == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let ctx = vmm_context_for_va(ptr)?;
        let descs = unsafe { std::slice::from_raw_parts(desc, count) };
        let mut prot = VmmAccessProt::None;
        for d in descs {
            if d.location.type_ != CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE
                || d.location.id < 0
                || (d.location.id as usize) >= rt.devices().len()
            {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            prot = match d.flags {
                CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_NONE => VmmAccessProt::None,
                CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READ => VmmAccessProt::Read,
                CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE => VmmAccessProt::ReadWrite,
                _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
            };
        }
        ctx.vmm_set_access(ptr, size, prot).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuMemGetAccess(
    flags: *mut u64,
    location: *const CUmemLocation,
    ptr: CUdeviceptr,
) -> CUresult {
    ffi_try(|| {
        if flags.is_null() || location.is_null() || ptr == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let loc = unsafe { &*location };
        if loc.type_ != CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE || loc.id < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_va(ptr)?;
        let prot = ctx
            .vmm_get_access(ptr, loc.id as usize)
            .map_err(map_runtime_err)?;
        let raw = match prot {
            VmmAccessProt::None => CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_NONE as u64,
            VmmAccessProt::Read => CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READ as u64,
            VmmAccessProt::ReadWrite => {
                CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE as u64
            }
        };
        unsafe {
            *flags = raw;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemRetainAllocationHandle(
    handle: *mut CUmemGenericAllocationHandle,
    addr: *mut c_void,
) -> CUresult {
    ffi_try(|| {
        if handle.is_null() || addr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let va = addr as u64;
        let ctx = vmm_context_for_va(va)?;
        let h = ctx.vmm_retain_handle(va).map_err(map_runtime_err)?;
        unsafe {
            *handle = h;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemExportToShareableHandle(
    shareableHandle: *mut c_void,
    handle: CUmemGenericAllocationHandle,
    handleType: CUmemAllocationHandleType,
    flags: u64,
) -> CUresult {
    ffi_try(|| {
        if shareableHandle.is_null()
            || handle == 0
            || flags != 0
            || handleType != CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_handle(handle)?;
        let fd = ctx.vmm_export_shareable_fd(handle).map_err(map_runtime_err)?;
        unsafe {
            *(shareableHandle as *mut c_int) = fd;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemImportFromShareableHandle(
    handle: *mut CUmemGenericAllocationHandle,
    osHandle: *mut c_void,
    shHandleType: CUmemAllocationHandleType,
) -> CUresult {
    ffi_try(|| {
        if handle.is_null()
            || shHandleType != CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let fd = osHandle as usize as c_int;
        if fd < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let h = ctx
            .vmm_import_shareable_fd(fd, VMM_GRANULARITY)
            .map_err(map_runtime_err)?;
        unsafe {
            *handle = h;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemGetAllocationPropertiesFromHandle(
    prop: *mut CUmemAllocationProp,
    handle: CUmemGenericAllocationHandle,
) -> CUresult {
    ffi_try(|| {
        if prop.is_null() || handle == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx = vmm_context_for_handle(handle)?;
        unsafe {
            core::ptr::write_bytes(prop, 0, 1);
            (*prop).type_ = CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
            (*prop).requestedHandleTypes =
                CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
            (*prop).location = CUmemLocation {
                type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                id: ctx.device_index() as c_int,
            };
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemGetAddressRange_v2(
    pbase: *mut CUdeviceptr,
    psize: *mut usize,
    dptr: CUdeviceptr,
) -> CUresult {
    ffi_try(|| {
        if dptr == 0 || (pbase.is_null() && psize.is_null()) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let found = {
            let g = global().lock().expect("global lock");
            g.contexts
                .values()
                .find_map(|ctx| ctx.address_range(dptr))
        };
        let Some((base, size)) = found else {
            return Err(CUresult::CUDA_ERROR_NOT_FOUND);
        };
        unsafe {
            if !pbase.is_null() {
                *pbase = base;
            }
            if !psize.is_null() {
                *psize = size;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemGetAddressRange(
    pbase: *mut CUdeviceptr,
    psize: *mut usize,
    dptr: CUdeviceptr,
) -> CUresult {
    cuMemGetAddressRange_v2(pbase, psize, dptr)
}

#[no_mangle]
pub extern "C" fn cuKernelGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    kernel: CUkernel,
    _dev: CUdevice,
) -> CUresult {
    cuFuncGetAttribute(pi, attrib, kernel)
}

#[no_mangle]
pub extern "C" fn cuStreamGetCtx(hStream: CUstream, pctx: *mut CUcontext) -> CUresult {
    ffi_try(|| {
        if pctx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ctx_ptr = if is_default_stream(hStream) {
            let (cid, _) = current_context()?;
            cid as CUcontext
        } else {
            let g = global().lock().expect("global lock");
            let st = g
                .streams
                .get(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            st.ctx_id as CUcontext
        };
        unsafe {
            *pctx = ctx_ptr;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamGetCtx_v2(hStream: CUstream, pctx: *mut CUcontext) -> CUresult {
    cuStreamGetCtx(hStream, pctx)
}

#[no_mangle]
pub extern "C" fn cuStreamWriteValue32_v2(
    stream: CUstream,
    addr: CUdeviceptr,
    value: u32,
    _flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if addr == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rc = cuStreamSynchronize(stream);
        if rc != CUresult::CUDA_SUCCESS {
            return Err(rc);
        }
        let bytes = value.to_le_bytes();
        let rc = cuMemcpyHtoD_v2(addr, bytes.as_ptr().cast(), bytes.len());
        if rc == CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
pub extern "C" fn cuStreamWriteValue32(
    stream: CUstream,
    addr: CUdeviceptr,
    value: u32,
    flags: c_uint,
) -> CUresult {
    cuStreamWriteValue32_v2(stream, addr, value, flags)
}

fn pointer_get_attribute_impl(
    data: *mut c_void,
    attribute: c_int,
    ptr: CUdeviceptr,
) -> Result<(), CUresult> {
    if data.is_null() || ptr == 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let dev_match = is_device_ptr(ptr);
    let ctx_opt = if dev_match.is_none() {
        current_context().ok().map(|(_, c)| c).or_else(|| {
            GLOBAL
                .get()
                .and_then(|lock| lock.lock().ok())
                .and_then(|g| g.contexts.values().next().cloned())
        })
    } else {
        None
    };
    let pinned_attrs = if dev_match.is_none() {
        crate::runtime::resolve_pinned_host_attributes(ctx_opt.as_ref(), ptr as usize)
    } else {
        None
    };
    if dev_match.is_none() && pinned_attrs.is_none() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    unsafe {
        match attribute {
            CU_POINTER_ATTRIBUTE_CONTEXT => {
                let ctx_val = dev_match
                    .map(|(cid, _)| cid)
                    .or_else(current_ctx_id)
                    .unwrap_or(0);
                *(data as *mut usize) = ctx_val;
            }
            CU_POINTER_ATTRIBUTE_MEMORY_TYPE => {
                *(data as *mut c_int) = if dev_match.is_some() {
                    CU_MEMORYTYPE_DEVICE
                } else {
                    CU_MEMORYTYPE_HOST
                };
            }
            CU_POINTER_ATTRIBUTE_DEVICE_POINTER => {
                *(data as *mut CUdeviceptr) = if dev_match.is_some() {
                    ptr
                } else {
                    pinned_attrs.map(|(_, d)| d as CUdeviceptr).unwrap_or(0)
                };
            }
            CU_POINTER_ATTRIBUTE_HOST_POINTER => {
                *(data as *mut usize) = pinned_attrs.map(|(h, _)| h as usize).unwrap_or(0);
            }
            CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL => {
                *(data as *mut c_int) = dev_match
                    .map(|(_, dev)| dev as c_int)
                    .unwrap_or(-2); // CU_DEVICE_CPU
            }
            _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
        }
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn cuPointerGetAttribute(
    data: *mut c_void,
    attribute: c_int,
    ptr: CUdeviceptr,
) -> CUresult {
    ffi_try(|| pointer_get_attribute_impl(data, attribute, ptr))
}

#[no_mangle]
pub extern "C" fn cuPointerGetAttributes(
    numAttributes: c_uint,
    attributes: *mut c_int,
    data: *mut *mut c_void,
    ptr: CUdeviceptr,
) -> CUresult {
    ffi_try(|| {
        if numAttributes == 0 {
            return Ok(());
        }
        if attributes.is_null() || data.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let n = numAttributes as usize;
        for i in 0..n {
            let attr = unsafe { *attributes.add(i) };
            let slot = unsafe { *data.add(i) };
            pointer_get_attribute_impl(slot, attr, ptr)?;
        }
        Ok(())
    })
}

pub(crate) fn load_module_from_slice(bytes: &[u8]) -> Result<CUmodule, CUresult> {
    let (ctx_id, ctx) = current_context()?;
    trace_log(
        "cuda-driver",
        &format!("cuModuleLoadData ctx=0x{ctx_id:x} bytes={}", bytes.len()),
    );
    let loaded = ctx.load_module(bytes).map_err(map_runtime_err)?;

    let mut g = global().lock().expect("global lock");
    let mod_id = g.alloc_handle();
    g.modules.insert(
        mod_id,
        StoredModule {
            ctx_id,
            module: Arc::new(loaded),
            func_handles: Vec::new(),
        },
    );
    Ok(mod_id as CUmodule)
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AmdaAmdDeviceProps {
    pub max_shared_mem: c_int,
    pub max_num_regs: c_int,
    pub multiprocessor_count: c_int,
    pub sm_clock_rate: c_int,
    pub mem_clock_rate: c_int,
    pub mem_bus_width: c_int,
    pub warp_size: c_int,
    pub max_threads_per_sm: c_int,
    pub cooperative_launch: c_int,
    pub arch: [c_char; 64],
}

#[no_mangle]
pub extern "C" fn amda_get_device_amd_props(
    device: c_int,
    out: *mut AmdaAmdDeviceProps,
) -> CUresult {
    ffi_try(|| {
        if out.is_null() || device < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_or_init_runtime()?;
        let dev = rt
            .devices()
            .get(device as usize)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let mut arch = [0 as c_char; 64];
        let arch_bytes = dev.isa.as_str().as_bytes();
        let copy_len = arch_bytes.len().min(63);
        for (dst, &b) in arch[..copy_len].iter_mut().zip(&arch_bytes[..copy_len]) {
            *dst = b as c_char;
        }
        let props = AmdaAmdDeviceProps {
            max_shared_mem: dev.features.lds_bytes_per_cu as c_int,
            max_num_regs: 65_536,
            multiprocessor_count: dev.features.compute_units as c_int,
            sm_clock_rate: 2_100_000,
            mem_clock_rate: 1_300_000,
            mem_bus_width: 8192,
            warp_size: dev.features.wavefront_size as c_int,
            max_threads_per_sm: dev
                .features
                .max_waves_per_cu
                .saturating_mul(dev.features.wavefront_size) as c_int,
            cooperative_launch: 1,
            arch,
        };
        unsafe {
            *out = props;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn amda_module_load_data_sized(
    module: *mut CUmodule,
    image: *const c_void,
    image_size: usize,
) -> CUresult {
    ffi_try(|| {
        if module.is_null() || image.is_null() || image_size == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let bytes = unsafe { std::slice::from_raw_parts(image as *const u8, image_size) };
        let hmod = load_module_from_slice(bytes)?;
        unsafe {
            *module = hmod;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult {
    ffi_try(|| {
        if module.is_null() || image.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let bytes = unsafe { read_module_image_bytes(image)? };
        let hmod = load_module_from_slice(bytes)?;
        unsafe {
            *module = hmod;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuModuleLoadDataEx(
    module: *mut CUmodule,
    image: *const c_void,
    _numOptions: c_uint,
    _options: *mut c_void,
    _optionValues: *mut *mut c_void,
) -> CUresult {
    cuModuleLoadData(module, image)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cuLibraryLoadData(
    library: *mut CUlibrary,
    code: *const c_void,
    _jitOptions: *mut c_int,
    _jitOptionsValues: *mut *mut c_void,
    _numJitOptions: c_uint,
    _libraryOptions: *mut c_int,
    _libraryOptionValues: *mut *mut c_void,
    _numLibraryOptions: c_uint,
) -> CUresult {
    cuModuleLoadData(library, code)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cuLibraryLoadFromFile(
    library: *mut CUlibrary,
    fileName: *const c_char,
    _jitOptions: *mut c_int,
    _jitOptionsValues: *mut *mut c_void,
    _numJitOptions: c_uint,
    _libraryOptions: *mut c_int,
    _libraryOptionValues: *mut *mut c_void,
    _numLibraryOptions: c_uint,
) -> CUresult {
    ffi_try(|| {
        if library.is_null() || fileName.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let path = unsafe {
            CStr::from_ptr(fileName)
                .to_str()
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?
        };
        let bytes = std::fs::read(path).map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let hlib = load_module_from_slice(&bytes)?;
        unsafe {
            *library = hlib;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuLibraryUnload(library: CUlibrary) -> CUresult {
    cuModuleUnload(library)
}

#[no_mangle]
pub extern "C" fn cuLibraryGetKernel(
    pKernel: *mut CUkernel,
    library: CUlibrary,
    name: *const c_char,
) -> CUresult {
    cuModuleGetFunction(pKernel, library, name)
}

#[no_mangle]
pub extern "C" fn cuKernelGetFunction(pFunc: *mut CUfunction, kernel: CUkernel) -> CUresult {
    ffi_try(|| {
        if pFunc.is_null() || kernel.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let kid = kernel as usize;
        let exists = {
            let g = global().lock().expect("global lock");
            g.functions.contains_key(&kid)
        };
        if !exists {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        unsafe {
            *pFunc = kernel;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuLibraryGetModule(pMod: *mut CUmodule, library: CUlibrary) -> CUresult {
    ffi_try(|| {
        if pMod.is_null() || library.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let lid = library as usize;
        let exists = {
            let g = global().lock().expect("global lock");
            g.modules.contains_key(&lid)
        };
        if !exists {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        unsafe {
            *pMod = library;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuModuleUnload(hmod: CUmodule) -> CUresult {
    ffi_try(|| {
        if hmod.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let mod_id = hmod as usize;
        let stored = {
            let mut g = global().lock().expect("global lock");
            let stored = g
                .modules
                .remove(&mod_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            for fid in &stored.func_handles {
                g.functions.remove(fid);
            }
            stored
        };

        let ctx = {
            let g = global().lock().expect("global lock");
            g.contexts.get(&stored.ctx_id).cloned()
        };
        if let Some(c) = ctx {
            if let Ok(owned_mod) = Arc::try_unwrap(stored.module) {
                c.unload_module(owned_mod).map_err(map_runtime_err)?;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuModuleGetFunction(
    hfunc: *mut CUfunction,
    hmod: CUmodule,
    name: *const c_char,
) -> CUresult {
    ffi_try(|| {
        if hfunc.is_null() || hmod.is_null() || name.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let kname = unsafe {
            CStr::from_ptr(name)
                .to_str()
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?
        };
        let mod_id = hmod as usize;
        let (ctx_id, ctx_opt, mod_arc) = {
            let g = global().lock().expect("global lock");
            let m = g
                .modules
                .get(&mod_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            (m.ctx_id, g.contexts.get(&m.ctx_id).cloned(), Arc::clone(&m.module))
        };
        if !mod_arc.is_function_compiled(kname) {
            if let Some(ctx) = &ctx_opt {
                if ctx.device_info().backend_name == "kfd" {
                    ctx.flush_dirty_queues().map_err(map_runtime_err)?;
                    synchronize_all_contexts();
                }
            }
        }
        let func = match mod_arc.get_function(kname) {
            Ok(f) => f,
            Err(e) => {
                if matches!(
                    e,
                    RuntimeError::Compile(_)
                        | RuntimeError::Elf(_)
                        | RuntimeError::Hal(HalError::InvalidCodeObject(_))
                ) {
                    let isa_str = ctx_opt
                        .as_ref()
                        .map_or_else(|| "unknown".to_owned(), |c| c.device_info().isa.to_string());
                    report_invalid_image_diagnostic(
                        "cuModuleGetFunction",
                        &format!("kernel={kname} isa={isa_str}: {e}"),
                    );
                }
                return Err(map_runtime_err(e));
            }
        };
        let mut g = global().lock().expect("global lock");
        if !g.modules.contains_key(&mod_id) {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let fid = g.alloc_handle();
        g.functions.insert(
            fid,
            StoredFunction {
                ptx_arch: mod_arc.ptx_arch,
                ctx_id,
                func: Arc::new(func),
                opted_in_dyn_smem: None,
            },
        );
        if let Some(m) = g.modules.get_mut(&mod_id) {
            m.func_handles.push(fid);
        }
        unsafe {
            *hfunc = fid as CUfunction;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuLaunchKernel(
    f: CUfunction,
    gridDimX: c_uint,
    gridDimY: c_uint,
    gridDimZ: c_uint,
    blockDimX: c_uint,
    blockDimY: c_uint,
    blockDimZ: c_uint,
    sharedMemBytes: c_uint,
    hStream: CUstream,
    kernelParams: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult {
    ffi_try(|| {
        if f.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let (ctx_id, ctx, func, stream, capturing) = {
            let g = global().lock().expect("global lock");
            let sf = g
                .functions
                .get(&(f as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g
                .contexts
                .get(&sf.ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let (stream, capturing) = if is_default_stream(hStream) {
                (None, g.default_stream_captures.contains_key(&sf.ctx_id))
            } else {
                let st = g
                    .streams
                    .get(&(hStream as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                if st.ctx_id != sf.ctx_id {
                    return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
                }
                (Some(st.stream), st.capture.is_some())
            };
            (sf.ctx_id, ctx, sf.func.clone(), stream, capturing)
        };

        if q4_cublas_fusion_enabled() && extra.is_null() {
            let skey = canonical_stream_key(hStream);
            if func.name == "_Z21dequantize_block_q4_0I6__halfEvPKvPT_i" {
                let packed =
                    unsafe { extract_packed_kernargs(&func.metadata, kernelParams, extra)? };
                if let (Some(src_q4), Some(dst_f16), Some(nb_blocks)) = (
                    read_u64_le(&packed, 0),
                    read_u64_le(&packed, 8),
                    read_i32_le(&packed, 16),
                ) {
                    if nb_blocks > 0 {
                        let (prev_q4, prev_deq) = {
                            let mut map = deferred_fusion_map().lock().expect("deferred fusion lock");
                            HAS_PENDING_DEFERRED.store(true, Ordering::Release);
                            let entry = map.entry(skey).or_default();
                            (
                                entry.pending_q4_gemm.take(),
                                entry.pending_dequant.replace(PendingRawLaunch {
                                    func: f as usize,
                                    grid: [gridDimX, gridDimY, gridDimZ],
                                    block: [blockDimX, blockDimY, blockDimZ],
                                    shared_mem: sharedMemBytes,
                                    stream: hStream as usize,
                                    packed_kernargs: packed,
                                    src_ptr: src_q4,
                                    dst_ptr: dst_f16,
                                    elem_count: (nb_blocks as u64) * 32,
                                }),
                            )
                        };
                        if let Some(p) = prev_q4 {
                            replay_pending_q4_gemm(p)?;
                        }
                        if let Some(p) = prev_deq {
                            replay_pending_raw(p)?;
                        }
                        return Ok(());
                    }
                }
            } else if func.name == "_Z23convert_unary_cont_vec4If6__halfEvPKvPT0_l" {
                let packed =
                    unsafe { extract_packed_kernargs(&func.metadata, kernelParams, extra)? };
                if let (Some(src_f32), Some(dst_f16), Some(n_vec4)) = (
                    read_u64_le(&packed, 0),
                    read_u64_le(&packed, 8),
                    read_i64_le(&packed, 16),
                ) {
                    if n_vec4 > 0 {
                        let (prev_q4, prev_conv) = {
                            let mut map = deferred_fusion_map().lock().expect("deferred fusion lock");
                            HAS_PENDING_DEFERRED.store(true, Ordering::Release);
                            let entry = map.entry(skey).or_default();
                            (
                                entry.pending_q4_gemm.take(),
                                entry.pending_f32_to_f16.replace(PendingRawLaunch {
                                    func: f as usize,
                                    grid: [gridDimX, gridDimY, gridDimZ],
                                    block: [blockDimX, blockDimY, blockDimZ],
                                    shared_mem: sharedMemBytes,
                                    stream: hStream as usize,
                                    packed_kernargs: packed,
                                    src_ptr: src_f32,
                                    dst_ptr: dst_f16,
                                    elem_count: (n_vec4 as u64) * 4,
                                }),
                            )
                        };
                        if let Some(p) = prev_q4 {
                            replay_pending_q4_gemm(p)?;
                        }
                        if let Some(p) = prev_conv {
                            replay_pending_raw(p)?;
                        }
                        return Ok(());
                    }
                }
            } else if func.name == "_Z23convert_unary_cont_vec4I6__halffEvPKvPT0_l" {
                let packed =
                    unsafe { extract_packed_kernargs(&func.metadata, kernelParams, extra)? };
                if let (Some(src_f16), Some(dst_f32), Some(n_vec4)) = (
                    read_u64_le(&packed, 0),
                    read_u64_le(&packed, 8),
                    read_i64_le(&packed, 16),
                ) {
                    if n_vec4 > 0 {
                        let n_elems = (n_vec4 as u64) * 4;
                        let matched = {
                            let mut map = deferred_fusion_map().lock().expect("deferred fusion lock");
                            if let Some(entry) = map.get_mut(&skey) {
                                if entry
                                    .pending_q4_gemm
                                    .as_ref()
                                    .is_some_and(|p| p.c_f16_ptr == src_f16 && p.c_elems == n_elems)
                                {
                                    entry.pending_q4_gemm.take()
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        };
                        if let Some(mut gemm) = matched {
                            gemm.kernargs[16..24].copy_from_slice(&dst_f32.to_le_bytes());
                            gemm.kernargs[56..60].copy_from_slice(&1u32.to_le_bytes());
                            return replay_pending_q4_gemm(gemm);
                        }
                    }
                }
                flush_deferred_stream(hStream)?;
            } else {
                flush_deferred_stream(hStream)?;
            }
        } else {
            flush_deferred_stream(hStream)?;
        }

        if capturing {
            let kernarg_bytes =
                unsafe { extract_packed_kernargs(&func.metadata, kernelParams, extra)? };
            if trace_enabled() {
                trace_log(
                    "cuda-driver",
                    &format!(
                        "cuLaunchKernel [captured] func={} grid=({gridDimX},{gridDimY},{gridDimZ}) block=({blockDimX},{blockDimY},{blockDimZ}) shared={sharedMemBytes}",
                        func.name
                    ),
                );
            }
            let (func, sharedMemBytes, kernarg_bytes) =
                match graph_kernel(&ctx, func, sharedMemBytes, kernarg_bytes) {
                    Ok(t) => t,
                    Err(e) => {
                        if e == CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED {
                            invalidate_active_capture(ctx_id, hStream);
                        }
                        return Err(e);
                    }
                };
            let mut g = global().lock().expect("global lock");
            let cap = g
                .stream_capture_mut(ctx_id, hStream)
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            if cap.invalidated {
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
            }
            let stream_key = if is_default_stream(hStream) {
                CaptureStreamKey::Default(ctx_id)
            } else {
                CaptureStreamKey::Stream(hStream as usize)
            };
            let deps = cap.deps_for_stream(stream_key);
            let node_idx = cap
                .graph
                .add_kernel_node(
                    &func,
                    [gridDimX, gridDimY, gridDimZ],
                    [blockDimX, blockDimY, blockDimZ],
                    sharedMemBytes,
                    kernarg_bytes,
                    &deps,
                )
                .map_err(map_runtime_err)?;
            cap.set_stream_dep(stream_key, node_idx);
            return Ok(());
        }

        if trace_enabled() {
            trace_log(
                "cuda-driver",
                &format!(
                    "cuLaunchKernel func={} grid=({gridDimX},{gridDimY},{gridDimZ}) block=({blockDimX},{blockDimY},{blockDimZ}) shared={sharedMemBytes}",
                    func.name
                ),
            );
        }
        unsafe {
            with_borrowed_launch_arg_slices(&func.metadata, kernelParams, extra, |refs| {
                ctx.launch_kernel(
                    &func,
                    [gridDimX, gridDimY, gridDimZ],
                    [blockDimX, blockDimY, blockDimZ],
                    sharedMemBytes,
                    stream,
                    refs,
                )
                .map_err(map_runtime_err)
            })
        }
    })
}

#[no_mangle]
pub extern "C" fn cuStreamCreate(phStream: *mut CUstream, flags: c_uint) -> CUresult {
    cuStreamCreateWithPriority(phStream, flags, 0)
}

#[no_mangle]
pub extern "C" fn cuStreamCreateWithPriority(
    phStream: *mut CUstream,
    flags: c_uint,
    priority: c_int,
) -> CUresult {
    ffi_try(|| {
        if phStream.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, ctx) = current_context()?;
        let stream = ctx.create_stream(flags).map_err(map_runtime_err)?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.streams.insert(
            id,
            StoredStream {
                ctx_id,
                stream,
                priority,
                capture: None,
            },
        );
        unsafe {
            *phStream = id as CUstream;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamBeginCapture(
    hStream: CUstream,
    mode: crate::types::CUstreamCaptureMode,
) -> CUresult {
    cuStreamBeginCapture_v2(hStream, mode)
}

#[no_mangle]
pub extern "C" fn cuStreamBeginCapture_v2(
    hStream: CUstream,
    mode: crate::types::CUstreamCaptureMode,
) -> CUresult {
    ffi_try(|| {
        let mode_raw = mode as c_uint;
        if mode_raw > crate::types::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED as c_uint {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if is_default_stream(hStream) {
            let (ctx_id, _) = current_context()?;
            let mut g = global().lock().expect("global lock");
            if g.default_stream_captures.contains_key(&ctx_id) {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let capture_id = g.next_capture_id;
            g.next_capture_id = g.next_capture_id.wrapping_add(1).max(1);
            let origin = CaptureStreamKey::Default(ctx_id);
            let capture = ActiveStreamCapture {
                capture_id,
                ctx_id,
                origin,
                forked_streams: Vec::new(),
                profile_start: graph_profile_start(),
                graph: ExecutionGraph::new(),
                stream_deps: HashMap::new(),
                mode: mode_raw,
                invalidated: false,
                captured_allocs: Vec::new(),
                deferred_frees: HashSet::new(),
            };
            g.active_captures.insert(capture_id, capture);
            g.default_stream_captures.insert(ctx_id, capture_id);
        } else {
            let mut g = global().lock().expect("global lock");
            let st_key = hStream as usize;
            let ctx_id = {
                let st = g
                    .streams
                    .get(&st_key)
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                if st.capture.is_some() {
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
                st.ctx_id
            };
            let capture_id = g.next_capture_id;
            g.next_capture_id = g.next_capture_id.wrapping_add(1).max(1);
            let origin = CaptureStreamKey::Stream(st_key);
            let capture = ActiveStreamCapture {
                capture_id,
                ctx_id,
                origin,
                forked_streams: Vec::new(),
                profile_start: graph_profile_start(),
                graph: ExecutionGraph::new(),
                stream_deps: HashMap::new(),
                mode: mode_raw,
                invalidated: false,
                captured_allocs: Vec::new(),
                deferred_frees: HashSet::new(),
            };
            g.active_captures.insert(capture_id, capture);
            if let Some(st) = g.streams.get_mut(&st_key) {
                st.capture = Some(capture_id);
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamEndCapture(hStream: CUstream, phGraph: *mut CUgraph) -> CUresult {
    ffi_try(|| {
        if phGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        flush_deferred_stream(hStream)?;
        let (ctx_id, ctx, mut cap) = if is_default_stream(hStream) {
            let (ctx_id, ctx) = current_context()?;
            let stream_key = CaptureStreamKey::Default(ctx_id);
            let mut g = global().lock().expect("global lock");
            let cap_id = g
                .default_stream_captures
                .get(&ctx_id)
                .copied()
                .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
            match g.active_captures.get_mut(&cap_id) {
                Some(c) if c.origin != stream_key => {
                    c.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
                Some(_) => {
                    let cap = g
                        .active_captures
                        .remove(&cap_id)
                        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
                    g.detach_capture_streams(&cap);
                    (ctx_id, Some(ctx), cap)
                }
                None => {
                    g.default_stream_captures.remove(&ctx_id);
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
            }
        } else {
            let st_key = hStream as usize;
            let stream_key = CaptureStreamKey::Stream(st_key);
            let mut g = global().lock().expect("global lock");
            let (ctx_id, cap_id) = {
                let st = g
                    .streams
                    .get(&st_key)
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                (
                    st.ctx_id,
                    st.capture.ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?,
                )
            };
            match g.active_captures.get_mut(&cap_id) {
                Some(c) if c.origin != stream_key => {
                    c.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
                Some(_) => {
                    let cap = g
                        .active_captures
                        .remove(&cap_id)
                        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
                    g.detach_capture_streams(&cap);
                    let ctx = g.contexts.get(&ctx_id).cloned();
                    (ctx_id, ctx, cap)
                }
                None => {
                    if let Some(st) = g.streams.get_mut(&st_key) {
                        st.capture = None;
                    }
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
            }
        };
        let _ = cap.mode;
        if cap.invalidated {
            if let Some(c) = ctx {
                for (ptr, _) in cap.captured_allocs.drain(..) {
                    let _ = c.free(ptr);
                }
            }
            unsafe {
                *phGraph = core::ptr::null_mut();
            }
            return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
        }
        if !cap.captured_allocs.is_empty() {
            let mut persistent_ptrs = Vec::new();
            for (ptr, size) in cap.captured_allocs.drain(..) {
                if cap.deferred_frees.contains(&ptr) {
                    if let Err(e) = cap.graph.add_transient_alloc(ptr, size) {
                        if let Some(c) = &ctx {
                            let _ = c.free(ptr);
                            for p in persistent_ptrs {
                                let _ = c.free(p);
                            }
                        }
                        return Err(map_runtime_err(e));
                    }
                    if let Some(c) = &ctx {
                        let _ = c.free(ptr);
                    }
                } else {
                    persistent_ptrs.push(ptr);
                }
            }
            if !persistent_ptrs.is_empty() {
                if let Some(c) = &ctx {
                    c.attach_captured_allocs(&mut cap.graph, persistent_ptrs);
                }
            }
        }
        if let Some(c) = &ctx {
            graph_profile_end(cap.profile_start, c, "capture", || cap.graph.node_count());
        }
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.graphs.insert(
            id,
            StoredGraph {
                ctx_id,
                graph: Arc::new(cap.graph),
            },
        );
        unsafe {
            *phGraph = id as CUgraph;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamIsCapturing(
    hStream: CUstream,
    captureStatus: *mut crate::types::CUstreamCaptureStatus,
) -> CUresult {
    ffi_try(|| {
        if captureStatus.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let status = if is_default_stream(hStream) {
            let (ctx_id, _) = current_context()?;
            let g = global().lock().expect("global lock");
            match g.stream_capture(ctx_id, hStream) {
                None => crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
                Some(cap) if cap.invalidated => {
                    crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_INVALIDATED
                }
                Some(_) => crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE,
            }
        } else {
            let g = global().lock().expect("global lock");
            let st = g
                .streams
                .get(&(hStream as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            match st.capture.and_then(|id| g.active_captures.get(&id)) {
                None => crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
                Some(cap) if cap.invalidated => {
                    crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_INVALIDATED
                }
                Some(_) => crate::types::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE,
            }
        };
        unsafe {
            *captureStatus = status;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamDestroy_v2(hStream: CUstream) -> CUresult {
    ffi_try(|| {
        if hStream.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let _ = flush_deferred_stream(hStream);
        let id = hStream as usize;
        let (stored, ctx, owned_cap) = {
            let mut g = global().lock().expect("global lock");
            let stored = g
                .streams
                .remove(&id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let owned_cap = if let Some(cap_id) = stored.capture {
                let is_origin = g
                    .active_captures
                    .get(&cap_id)
                    .is_some_and(|c| c.origin == CaptureStreamKey::Stream(id));
                if is_origin {
                    let cap = g.active_captures.remove(&cap_id);
                    if let Some(ref c) = cap {
                        g.detach_capture_streams(c);
                    }
                    cap
                } else {
                    if let Some(c) = g.active_captures.get_mut(&cap_id) {
                        c.forked_streams
                            .retain(|k| *k != CaptureStreamKey::Stream(id));
                    }
                    None
                }
            } else {
                None
            };
            let ctx = g.contexts.get(&stored.ctx_id).cloned();
            (stored, ctx, owned_cap)
        };
        if let Some(c) = ctx {
            if let Some(mut cap) = owned_cap {
                for (ptr, _) in cap.captured_allocs.drain(..) {
                    let _ = c.free(ptr);
                }
            }
            c.destroy_stream(stored.stream).map_err(map_runtime_err)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamSynchronize(hStream: CUstream) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        if is_default_stream(hStream) {
            let (ctx_id, ctx) = current_context()?;
            {
                let mut g = global().lock().expect("global lock");
                if let Some(cap) = g.stream_capture_mut(ctx_id, hStream) {
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
            }
            return ctx.synchronize().map_err(map_runtime_err);
        }
        let (ctx, stream) = {
            let mut g = global().lock().expect("global lock");
            let (ctx_id, stream, cap_id) = {
                let st = g
                    .streams
                    .get(&(hStream as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                (st.ctx_id, st.stream, st.capture)
            };
            if let Some(id) = cap_id {
                if let Some(cap) = g.active_captures.get_mut(&id) {
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
            }
            let ctx = g
                .contexts
                .get(&ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (ctx, stream)
        };
        ctx.synchronize_stream(stream).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuStreamWaitEvent(
    hStream: CUstream,
    hEvent: CUevent,
    flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if flags != 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        flush_deferred_stream(hStream)?;
        let default_ctx_id = if is_default_stream(hStream) {
            Some(current_context()?.0)
        } else {
            None
        };
        let mut g = global().lock().expect("global lock");
        let (ev_ctx_id, raw_ev_cap_id, ev_deps) = {
            let ev = g
                .events
                .get(&(hEvent as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            (ev.ctx_id, ev.captured_in, ev.captured_deps.clone())
        };
        let ev_cap_id = raw_ev_cap_id.filter(|id| g.active_captures.contains_key(id));
        if raw_ev_cap_id.is_some() && ev_cap_id.is_none() {
            if let Some(ev) = g.events.get_mut(&(hEvent as usize)) {
                ev.captured_in = None;
                ev.captured_deps.clear();
            }
        }
        let (target_key, target_ctx_id, target_stream, target_cap_id) =
            if let Some(cur_ctx_id) = default_ctx_id {
                (
                    CaptureStreamKey::Default(cur_ctx_id),
                    cur_ctx_id,
                    None,
                    g.default_stream_captures.get(&cur_ctx_id).copied(),
                )
            } else {
                let st_key = hStream as usize;
                let st = g
                    .streams
                    .get(&st_key)
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                (
                    CaptureStreamKey::Stream(st_key),
                    st.ctx_id,
                    Some(st.stream),
                    st.capture,
                )
            };
        if let Some(t_id) = target_cap_id {
            if let Some(cap) = g.active_captures.get_mut(&t_id) {
                if cap.invalidated {
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                }
                if ev_ctx_id != target_ctx_id || ev_cap_id.is_some_and(|e_id| e_id != t_id) {
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
                if ev_cap_id == Some(t_id) {
                    cap.merge_stream_deps(target_key, &ev_deps);
                }
                return Ok(());
            }
        } else if let Some(e_id) = ev_cap_id {
            let cap = g
                .active_captures
                .get_mut(&e_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            if cap.invalidated {
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
            }
            if cap.ctx_id != target_ctx_id {
                cap.invalidated = true;
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
            }
            if !cap.forked_streams.contains(&target_key) {
                cap.forked_streams.push(target_key);
            }
            cap.merge_stream_deps(target_key, &ev_deps);
            match target_key {
                CaptureStreamKey::Default(cid) => {
                    g.default_stream_captures.insert(cid, e_id);
                }
                CaptureStreamKey::Stream(sid) => {
                    if let Some(st) = g.streams.get_mut(&sid) {
                        st.capture = Some(e_id);
                    }
                }
            }
            return Ok(());
        }
        let ctx = g
            .contexts
            .get(&target_ctx_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let ev = g
            .events
            .get(&(hEvent as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        ctx.stream_wait_event(target_stream, &ev.event)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuEventCreate(phEvent: *mut CUevent, flags: c_uint) -> CUresult {
    ffi_try(|| {
        if phEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if (flags & !0x7) != 0 || ((flags & 0x4) != 0 && (flags & 0x2) == 0) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, ctx) = current_context()?;
        let event = ctx.create_event(flags).map_err(map_runtime_err)?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.events.insert(
            id,
            StoredEvent {
                ctx_id,
                event: Arc::new(event),
                captured_in: None,
                captured_deps: Vec::new(),
            },
        );
        unsafe {
            *phEvent = id as CUevent;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuEventDestroy_v2(hEvent: CUevent) -> CUresult {
    ffi_try(|| {
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let id = hEvent as usize;
        let (stored, ctx) = {
            let mut g = global().lock().expect("global lock");
            let stored = g
                .events
                .remove(&id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g.contexts.get(&stored.ctx_id).cloned();
            (stored, ctx)
        };
        if let Some(c) = ctx {
            if let Ok(ev) = Arc::try_unwrap(stored.event) {
                c.destroy_event(ev).map_err(map_runtime_err)?;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuEventRecord(hEvent: CUevent, hStream: CUstream) -> CUresult {
    ffi_try(|| {
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        flush_deferred_stream(hStream)?;
        let mut g = global().lock().expect("global lock");
        let ev_ctx_id = g
            .events
            .get(&(hEvent as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .ctx_id;
        let (target_ctx_id, stream) = if is_default_stream(hStream) {
            let active_ctx_id = current_ctx_id().unwrap_or(ev_ctx_id);
            if let Some(cap_id) = g.stream_capture_id(active_ctx_id, hStream) {
                if let Some(cap) = g.active_captures.get(&cap_id) {
                    if cap.invalidated {
                        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                    }
                    let recorded_deps = cap.deps_for_stream(CaptureStreamKey::Default(active_ctx_id));
                    let ev = g
                        .events
                        .get_mut(&(hEvent as usize))
                        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                    ev.captured_in = Some(cap_id);
                    ev.captured_deps = recorded_deps;
                    ev.event.record_captured_noop();
                    return Ok(());
                }
            }
            (active_ctx_id, None)
        } else {
            let (st_ctx_id, st_stream, cap_id) = {
                let st = g
                    .streams
                    .get(&(hStream as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                (st.ctx_id, st.stream, st.capture)
            };
            if let Some(cap_id) = cap_id {
                if let Some(cap) = g.active_captures.get(&cap_id) {
                    if cap.invalidated {
                        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                    }
                    let recorded_deps = cap.deps_for_stream(CaptureStreamKey::Stream(hStream as usize));
                    let ev = g
                        .events
                        .get_mut(&(hEvent as usize))
                        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                    ev.captured_in = Some(cap_id);
                    ev.captured_deps = recorded_deps;
                    ev.event.record_captured_noop();
                    return Ok(());
                }
            }
            (st_ctx_id, Some(st_stream))
        };
        if let Some(ev) = g.events.get_mut(&(hEvent as usize)) {
            ev.captured_in = None;
            ev.captured_deps.clear();
        }
        let ctx = g
            .contexts
            .get(&target_ctx_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let ev = g
            .events
            .get(&(hEvent as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        ctx.record_event(&ev.event, stream).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuEventSynchronize(hEvent: CUevent) -> CUresult {
    ffi_try(|| {
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let (ctx, event) = {
            let g = global().lock().expect("global lock");
            let ev = g
                .events
                .get(&(hEvent as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g
                .contexts
                .get(&ev.ctx_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (Arc::clone(ctx), Arc::clone(&ev.event))
        };
        ctx.synchronize_event(&event).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuEventQuery(hEvent: CUevent) -> CUresult {
    ffi_try(|| {
        if hEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let (ctx, event) = {
            let g = global().lock().expect("global lock");
            let ev = g
                .events
                .get(&(hEvent as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g
                .contexts
                .get(&ev.ctx_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (Arc::clone(ctx), Arc::clone(&ev.event))
        };
        let ready = ctx.query_event(&event).map_err(map_runtime_err)?;
        if ready {
            Ok(())
        } else {
            Err(CUresult::CUDA_ERROR_NOT_READY)
        }
    })
}

#[no_mangle]
pub extern "C" fn cuEventElapsedTime(
    pMilliseconds: *mut f32,
    hStart: CUevent,
    hEnd: CUevent,
) -> CUresult {
    ffi_try(|| {
        if pMilliseconds.is_null() || hStart.is_null() || hEnd.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let g = global().lock().expect("global lock");
        let start = g
            .events
            .get(&(hStart as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let end = g
            .events
            .get(&(hEnd as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if start.ctx_id != end.ctx_id {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let ctx = g
            .contexts
            .get(&start.ctx_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let ms = ctx
            .event_elapsed_ms(&start.event, &end.event)
            .map_err(map_runtime_err)?;
        unsafe {
            *pMilliseconds = ms;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphCreate(phGraph: *mut CUgraph, _flags: c_uint) -> CUresult {
    ffi_try(|| {
        if phGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, _) = current_context()?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.graphs.insert(
            id,
            StoredGraph {
                ctx_id,
                graph: Arc::new(ExecutionGraph::new()),
            },
        );
        unsafe {
            *phGraph = id as CUgraph;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphAddKernelNode(
    phGraphNode: *mut CUgraphNode,
    hGraph: CUgraph,
    dependencies: *const CUgraphNode,
    numDependencies: usize,
    nodeParams: *const CudaKernelNodeParams,
) -> CUresult {
    ffi_try(|| {
        if phGraphNode.is_null() || hGraph.is_null() || nodeParams.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let params = unsafe { &*nodeParams };
        if params.func.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }

        let mut deps = Vec::with_capacity(numDependencies);
        if numDependencies > 0 {
            if dependencies.is_null() {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            let raw_deps = unsafe { std::slice::from_raw_parts(dependencies, numDependencies) };
            for &d in raw_deps {
                // Node handles encode `((graph_id & 0xFFFF_FFFF) << 32) | (node_idx + 1)`
                // (or legacy `node_idx + 1` in the low 32 bits).
                let raw_low = (d as usize) & 0xFFFF_FFFF;
                let idx = raw_low
                    .checked_sub(1)
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                deps.push(idx);
            }
        }

        let mut g = global().lock().expect("global lock");
        let (ctx_id, func) = g
            .functions
            .get(&(params.func as usize))
            .map(|sf| (sf.ctx_id, sf.func.clone()))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let ctx = g
            .contexts
            .get(&ctx_id)
            .cloned()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;

        let kernarg_bytes =
            unsafe { extract_packed_kernargs(&func.metadata, params.kernel_params, params.extra)? };
        let (func, shared_mem, kernarg_bytes) =
            graph_kernel(&ctx, func, params.shared_mem_bytes, kernarg_bytes)?;

        let graph_id = hGraph as usize;
        let sg = g
            .graphs
            .get_mut(&graph_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let node_idx = Arc::make_mut(&mut sg.graph)
            .add_kernel_node(
                &func,
                [params.grid_dim_x, params.grid_dim_y, params.grid_dim_z],
                [params.block_dim_x, params.block_dim_y, params.block_dim_z],
                shared_mem,
                kernarg_bytes,
                &deps,
            )
            .map_err(map_runtime_err)?;

        unsafe {
            *phGraphNode = encode_graph_node_handle(graph_id, node_idx);
        }
        Ok(())
    })
}

pub(crate) fn cuda_warp_size(info: &amda_hal::DeviceInfo) -> c_int {
    if std::env::var("AMDA_EXPOSE_NATIVE_WAVE_SIZE").as_deref() == Ok("1") {
        info.isa.native_wave_size() as c_int
    } else {
        // CUDA PTX defines a 32-lane logical warp; AMDA lowers 32-lane PTX warps onto
        // native Wave32/Wave64 hardware wavefronts transparently.
        32
    }
}

pub(crate) fn encode_graph_node_handle(graph_id: usize, node_idx: usize) -> CUgraphNode {
    (((graph_id & 0xFFFF_FFFF) << 32) | ((node_idx + 1) & 0xFFFF_FFFF)) as CUgraphNode
}

pub(crate) fn graph_get_nodes_internal(
    hGraph: CUgraph,
    nodes: *mut CUgraphNode,
    numNodes: *mut usize,
) -> CUresult {
    ffi_try(|| {
        if numNodes.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if hGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let graph_id = hGraph as usize;
        let count = {
            let g = global().lock().expect("global lock");
            let sg = g
                .graphs
                .get(&graph_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            sg.graph.node_count()
        };
        if nodes.is_null() {
            unsafe {
                *numNodes = count;
            }
            return Ok(());
        }
        let capacity = unsafe { *numNodes };
        let to_write = capacity.min(count);
        for idx in 0..to_write {
            unsafe {
                *nodes.add(idx) = encode_graph_node_handle(graph_id, idx);
            }
        }
        if capacity >= count {
            unsafe {
                *numNodes = count;
            }
        }
        Ok(())
    })
}

pub(crate) fn graph_node_get_type_internal(
    hNode: CUgraphNode,
) -> Result<crate::types::CudaGraphNodeType, CUresult> {
    use crate::types::CudaGraphNodeType as NT;
    use amda_runtime::GraphNode;

    if hNode.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let raw = hNode as usize;
    let graph_id = raw >> 32;
    let low = raw & 0xFFFF_FFFF;
    let node_idx = low
        .checked_sub(1)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    if graph_id == 0 {
        return Ok(NT::cudaGraphNodeTypeKernel);
    }
    let g = global().lock().expect("global lock");
    let sg = g
        .graphs
        .get(&graph_id)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    let node = sg
        .graph
        .nodes()
        .get(node_idx)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    Ok(match node {
        GraphNode::KernelLaunch { .. } => NT::cudaGraphNodeTypeKernel,
        GraphNode::MemcpyDtoD { .. }
        | GraphNode::MemcpyHtoD { .. }
        | GraphNode::MemcpyHtoDLive { .. }
        | GraphNode::MemcpyDtoH { .. }
        | GraphNode::MemcpyHtoH { .. } => NT::cudaGraphNodeTypeMemcpy,
        GraphNode::MemsetD8 { .. } | GraphNode::MemsetD32 { .. } => NT::cudaGraphNodeTypeMemset,
        GraphNode::Barrier => NT::cudaGraphNodeTypeEmpty,
    })
}

#[no_mangle]
pub extern "C" fn cuGraphInstantiate(
    phGraphExec: *mut CUgraphExec,
    hGraph: CUgraph,
    _flags: u64,
) -> CUresult {
    ffi_try(|| {
        if phGraphExec.is_null() || hGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, ctx, graph_arc) = {
            let g = global().lock().expect("global lock");
            let sg = g
                .graphs
                .get(&(hGraph as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g
                .contexts
                .get(&sg.ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (sg.ctx_id, ctx, Arc::clone(&sg.graph))
        };
        let start = graph_profile_start();
        let exec = Arc::new(ctx.instantiate_graph(&graph_arc).map_err(map_runtime_err)?);
        graph_profile_end(start, &ctx, "instantiate", || exec.step_count());
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.graph_execs.insert(id, StoredGraphExec { ctx_id, exec });
        unsafe {
            *phGraphExec = id as CUgraphExec;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphInstantiateWithFlags(
    phGraphExec: *mut CUgraphExec,
    hGraph: CUgraph,
    flags: u64,
) -> CUresult {
    cuGraphInstantiate(phGraphExec, hGraph, flags)
}

#[no_mangle]
pub extern "C" fn cuGraphLaunch(hGraphExec: CUgraphExec, hStream: CUstream) -> CUresult {
    ffi_try(|| {
        if hGraphExec.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        flush_deferred_stream(hStream)?;
        let (ctx, exec, stream) = {
            let mut g = global().lock().expect("global lock");
            let (ctx_id, exec) = {
                let stored = g
                    .graph_execs
                    .get(&(hGraphExec as usize))
                    .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                (stored.ctx_id, Arc::clone(&stored.exec))
            };
            let ctx = g
                .contexts
                .get(&ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let stream = if is_default_stream(hStream) {
                if let Some(cap) = g.stream_capture_mut(ctx_id, hStream) {
                    if cap.invalidated {
                        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                    }
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
                None
            } else {
                let (st_stream, cap_id) = {
                    let st = g
                        .streams
                        .get(&(hStream as usize))
                        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                    (st.stream, st.capture)
                };
                if let Some(cap_id) = cap_id {
                    if let Some(cap) = g.active_captures.get_mut(&cap_id) {
                        if cap.invalidated {
                            return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                        }
                        cap.invalidated = true;
                        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                    }
                }
                Some(st_stream)
            };
            (ctx, exec, stream)
        };
        let start = graph_profile_start();
        ctx.launch_graph(&exec, stream).map_err(map_runtime_err)?;
        graph_profile_end(start, &ctx, "launch", || exec.step_count());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphDestroy(hGraph: CUgraph) -> CUresult {
    ffi_try(|| {
        if hGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let removed = {
            let mut g = global().lock().expect("global lock");
            g.graphs.remove(&(hGraph as usize))
        };
        if removed.is_none() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        drop(removed);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphExecDestroy(hGraphExec: CUgraphExec) -> CUresult {
    ffi_try(|| {
        if hGraphExec.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let (stored, ctx) = {
            let mut g = global().lock().expect("global lock");
            let Some(stored) = g.graph_execs.remove(&(hGraphExec as usize)) else {
                return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
            };
            let ctx = g.contexts.get(&stored.ctx_id).cloned();
            (stored, ctx)
        };
        if let Some(c) = ctx {
            c.flush_dirty_queues().map_err(map_runtime_err)?;
        }
        drop(stored);
        Ok(())
    })
}

fn graph_exec_update_impl(
    hGraphExec: CUgraphExec,
    hGraph: CUgraph,
) -> Result<(), (CUresult, crate::types::CUgraphExecUpdateResult)> {
    use crate::types::CUgraphExecUpdateResult as Res;
    if hGraphExec.is_null() || hGraph.is_null() {
        return Err((
            CUresult::CUDA_ERROR_INVALID_HANDLE,
            Res::CU_GRAPH_EXEC_UPDATE_ERROR,
        ));
    }
    let start = graph_profile_start();
    let (ctx, sg_ctx_id, exec_arc, graph_clone, need_blocking_try) = {
        let g = global().lock().expect("global lock");
        let sge = g
            .graph_execs
            .get(&(hGraphExec as usize))
            .ok_or((CUresult::CUDA_ERROR_INVALID_HANDLE, Res::CU_GRAPH_EXEC_UPDATE_ERROR))?;
        let sg = g
            .graphs
            .get(&(hGraph as usize))
            .ok_or((CUresult::CUDA_ERROR_INVALID_HANDLE, Res::CU_GRAPH_EXEC_UPDATE_ERROR))?;
        if sge.ctx_id != sg.ctx_id {
            return Err((
                CUresult::CUDA_ERROR_INVALID_CONTEXT,
                Res::CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED,
            ));
        }
        let ctx = g
            .contexts
            .get(&sg.ctx_id)
            .cloned()
            .ok_or((CUresult::CUDA_ERROR_INVALID_CONTEXT, Res::CU_GRAPH_EXEC_UPDATE_ERROR))?;
        match ctx
            .try_update_graph_in_place_nonblocking(&sge.exec, &sg.graph)
            .map_err(|e| (map_runtime_err(e), Res::CU_GRAPH_EXEC_UPDATE_ERROR))?
        {
            Some(true) => {
                // Drop the global driver lock before touching the profiling sink.
                if let Some(ts) = start {
                    let steps = sge.exec.step_count();
                    drop(g);
                    graph_profile_end(Some(ts), &ctx, "update_in_place", || steps);
                }
                return Ok(());
            }
            Some(false) => (ctx, sg.ctx_id, Arc::clone(&sge.exec), Arc::clone(&sg.graph), false),
            None => (ctx, sg.ctx_id, Arc::clone(&sge.exec), Arc::clone(&sg.graph), true),
        }
    };
    if need_blocking_try
        && ctx
            .try_update_graph_in_place(&exec_arc, &graph_clone)
            .map_err(|e| (map_runtime_err(e), Res::CU_GRAPH_EXEC_UPDATE_ERROR))?
    {
        graph_profile_end(start, &ctx, "update_in_place", || exec_arc.step_count());
        return Ok(());
    }
    ctx.flush_dirty_queues()
        .map_err(|e| (map_runtime_err(e), Res::CU_GRAPH_EXEC_UPDATE_ERROR))?;
    let new_exec = Arc::new(
        ctx.instantiate_graph(&graph_clone)
            .map_err(|e| (map_runtime_err(e), Res::CU_GRAPH_EXEC_UPDATE_ERROR))?,
    );
    let profile = start.map(|ts| (ts, new_exec.step_count()));
    let old_exec = {
        let mut g = global().lock().expect("global lock");
        let Some(sge) = g.graph_execs.get_mut(&(hGraphExec as usize)) else {
            return Err((
                CUresult::CUDA_ERROR_INVALID_HANDLE,
                Res::CU_GRAPH_EXEC_UPDATE_ERROR,
            ));
        };
        if sge.ctx_id != sg_ctx_id {
            return Err((
                CUresult::CUDA_ERROR_INVALID_CONTEXT,
                Res::CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED,
            ));
        }
        core::mem::replace(&mut sge.exec, new_exec)
    };
    let _ = ctx.flush_dirty_queues();
    drop(old_exec);
    if let Some((ts, steps)) = profile {
        graph_profile_end(Some(ts), &ctx, "update_rebuild", || steps);
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn cuGraphExecUpdate(
    hGraphExec: CUgraphExec,
    hGraph: CUgraph,
    hErrorNode_out: *mut CUgraphNode,
    updateResult_out: *mut crate::types::CUgraphExecUpdateResult,
) -> CUresult {
    ffi_try(|| {
        if !hErrorNode_out.is_null() {
            unsafe {
                *hErrorNode_out = core::ptr::null_mut();
            }
        }
        match graph_exec_update_impl(hGraphExec, hGraph) {
            Ok(()) => {
                if !updateResult_out.is_null() {
                    unsafe {
                        *updateResult_out =
                            crate::types::CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS;
                    }
                }
                Ok(())
            }
            Err((rc, status)) => {
                if !updateResult_out.is_null() {
                    unsafe {
                        *updateResult_out = status;
                    }
                }
                Err(rc)
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn cuGraphExecUpdate_v2(
    hGraphExec: CUgraphExec,
    hGraph: CUgraph,
    resultInfo: *mut crate::types::CUgraphExecUpdateResultInfo,
) -> CUresult {
    ffi_try(|| match graph_exec_update_impl(hGraphExec, hGraph) {
        Ok(()) => {
            if !resultInfo.is_null() {
                unsafe {
                    *resultInfo = crate::types::CUgraphExecUpdateResultInfo {
                        result:
                            crate::types::CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS,
                        errorNode: core::ptr::null_mut(),
                        errorFromNode: core::ptr::null_mut(),
                    };
                }
            }
            Ok(())
        }
        Err((rc, status)) => {
            if !resultInfo.is_null() {
                unsafe {
                    *resultInfo = crate::types::CUgraphExecUpdateResultInfo {
                        result: status,
                        errorNode: core::ptr::null_mut(),
                        errorFromNode: core::ptr::null_mut(),
                    };
                }
            }
            Err(rc)
        }
    })
}

#[no_mangle]
pub extern "C" fn cuStreamQuery(hStream: CUstream) -> CUresult {
    ffi_try(|| {
        if is_default_stream(hStream) {
            let (ctx_id, _) = current_context()?;
            let mut g = global().lock().expect("global lock");
            if let Some(cap) = g.stream_capture_mut(ctx_id, hStream) {
                cap.invalidated = true;
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
            }
            return Ok(());
        }
        let mut g = global().lock().expect("global lock");
        let cap_id = g
            .streams
            .get(&(hStream as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .capture;
        if let Some(cap_id) = cap_id {
            if let Some(cap) = g.active_captures.get_mut(&cap_id) {
                cap.invalidated = true;
                return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
            }
        }
        Ok(())
    })
}

pub(crate) struct FunctionInfo {
    pub name: String,
    pub max_thr: u32,
    pub static_smem: u32,
    pub local_bytes: u32,
    pub num_regs: u32,
    pub lds_limit: usize,
    pub native_max_dyn_smem: Option<usize>,
    /// Largest dynamic shared size a program may opt in to, including the part kept in VRAM.
    pub allowed_dyn_smem: usize,
    pub opted_in_dyn_smem: Option<usize>,
    pub ptx_arch: Option<c_int>,
}

pub(crate) fn driver_func_info(hfunc: CUfunction) -> Result<FunctionInfo, CUresult> {
    if hfunc.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let (ctx, func, ptx_arch, opted_in_dyn_smem) = {
        let g = global().lock().expect("global lock");
        let sf = g
            .functions
            .get(&(hfunc as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        (
            g.contexts.get(&sf.ctx_id).cloned(),
            sf.func.clone(),
            sf.ptx_arch,
            sf.opted_in_dyn_smem,
        )
    };
    let lds = ctx
        .as_ref()
        .map_or(65_536usize, |c| c.device_info().features.lds_bytes_per_cu as usize);
    let native_max_dyn_smem = ctx
        .as_ref()
        .and_then(|c| c.native_max_dynamic_shared_bytes(&func));
    let spill_max = ctx.as_ref().and_then(|c| c.lds_spill_max_dynamic_bytes(&func));
    let meta = &func.metadata;
    let allowed_dyn_smem = lds
        .max(LDS_SPILL_MAX_SHARED_BYTES as usize)
        .max(native_max_dyn_smem.unwrap_or(0))
        .max(spill_max.unwrap_or(0));
    Ok(FunctionInfo {
        name: meta.name.clone(),
        max_thr: meta.max_flat_workgroup_size,
        static_smem: meta.group_segment_fixed_size,
        local_bytes: meta.private_segment_fixed_size,
        num_regs: if func.extra.vgpr_count > 0 {
            func.extra.vgpr_count
        } else {
            32
        },
        lds_limit: lds,
        native_max_dyn_smem,
        allowed_dyn_smem,
        opted_in_dyn_smem,
        ptx_arch,
    })
}

pub(crate) fn driver_set_opted_in_dyn_smem(hfunc: CUfunction, value: usize) -> Result<(), CUresult> {
    if hfunc.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let mut g = global().lock().expect("global lock");
    let sf = g
        .functions
        .get_mut(&(hfunc as usize))
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    sf.opted_in_dyn_smem = Some(value);
    Ok(())
}

#[no_mangle]
pub extern "C" fn cuFuncGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    hfunc: CUfunction,
) -> CUresult {
    ffi_try(|| {
        if pi.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let FunctionInfo {
            max_thr,
            static_smem,
            local_bytes,
            num_regs,
            lds_limit,
            native_max_dyn_smem,
            opted_in_dyn_smem,
            ptx_arch,
            ..
        } = driver_func_info(hfunc)?;
        let hw_max_dyn = lds_limit.saturating_sub(static_smem as usize);
        let max_dyn = opted_in_dyn_smem
            .unwrap_or_else(|| native_max_dyn_smem.map_or(hw_max_dyn, |n| n.max(hw_max_dyn)));
        let val = match attrib {
            CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK => max_thr as c_int,
            CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES => static_smem as c_int,
            CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES => 0,
            CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES => local_bytes as c_int,
            CU_FUNC_ATTRIBUTE_NUM_REGS => num_regs as c_int,
            CU_FUNC_ATTRIBUTE_PTX_VERSION => ptx_arch.unwrap_or(90),
            CU_FUNC_ATTRIBUTE_BINARY_VERSION => 90,
            CU_FUNC_ATTRIBUTE_CACHE_MODE_CA => 0,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES => max_dyn as c_int,
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT => -1,
            _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
        };
        unsafe {
            *pi = val;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuFuncSetAttribute(
    hfunc: CUfunction,
    attrib: c_int,
    value: c_int,
) -> CUresult {
    ffi_try(|| {
        let FunctionInfo {
            name,
            static_smem,
            lds_limit,
            allowed_dyn_smem: allowed_max,
            ..
        } = driver_func_info(hfunc)?;
        match attrib {
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES => {
                if value < 0 || (value as usize) > allowed_max {
                    if trace_enabled() {
                        trace_log(
                            "cuda",
                            &format!(
                                "cuFuncSetAttribute rejected MaxDynamicSharedMemorySize={value} for {name} (static_smem={static_smem}, max_dyn={allowed_max}, lds_limit={lds_limit})"
                            ),
                        );
                    }
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
                driver_set_opted_in_dyn_smem(hfunc, value as usize)?;
            }
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT => {
                if !(-1..=100).contains(&value) {
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
            }
            10..=15 => {
                if value < 0 {
                    return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
                }
            }
            _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
        }
        Ok(())
    })
}

pub(crate) fn driver_occupancy_context_and_static_smem(
    func: CUfunction,
) -> Result<(Arc<Context>, usize, Option<usize>), CUresult> {
    if !func.is_null() {
        let (ctx, kf) = {
            let g = global().lock().expect("global lock");
            if let Some(sf) = g.functions.get(&(func as usize)) {
                let ctx = g
                    .contexts
                    .get(&sf.ctx_id)
                    .cloned()
                    .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
                (ctx, sf.func.clone())
            } else {
                return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
            }
        };
        let native_max = ctx
            .native_max_dynamic_shared_bytes(&kf)
            .max(ctx.lds_spill_max_dynamic_bytes(&kf));
        return Ok((
            ctx,
            kf.metadata.group_segment_fixed_size as usize,
            native_max,
        ));
    }
    let (_, ctx) = current_context()?;
    Ok((ctx, 0, None))
}

#[no_mangle]
pub extern "C" fn cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    numBlocks: *mut c_int,
    func: CUfunction,
    blockSize: c_int,
    dynamicSMemSize: usize,
    flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if numBlocks.is_null()
            || blockSize <= 0
            || blockSize > 1024
            || (flags & !CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE) != 0
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx, static_smem, native_max_dyn) = driver_occupancy_context_and_static_smem(func)?;
        let lds_per_cu = ctx.device_info().features.lds_bytes_per_cu as usize;
        let total_smem = static_smem.saturating_add(dynamicSMemSize);
        if total_smem > lds_per_cu {
            let active = if dynamicSMemSize <= native_max_dyn.unwrap_or(0) {
                1
            } else {
                0
            };
            unsafe {
                *numBlocks = active;
            }
            return Ok(());
        }
        let by_threads = (2048usize / (blockSize as usize)).max(1);
        let by_lds = if total_smem > 0 {
            lds_per_cu / total_smem
        } else {
            32
        };
        let active = by_threads.min(by_lds).min(32) as c_int;
        unsafe {
            *numBlocks = active;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuOccupancyMaxActiveBlocksPerMultiprocessor(
    numBlocks: *mut c_int,
    func: CUfunction,
    blockSize: c_int,
    dynamicSMemSize: usize,
) -> CUresult {
    cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks,
        func,
        blockSize,
        dynamicSMemSize,
        0,
    )
}

#[no_mangle]
pub extern "C" fn cuOccupancyMaxPotentialBlockSizeWithFlags(
    minGridSize: *mut c_int,
    blockSize: *mut c_int,
    func: CUfunction,
    blockSizeToDynamicSMemSize: CUoccupancyB2DSize,
    dynamicSMemSize: usize,
    blockSizeLimit: c_int,
    flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if minGridSize.is_null()
            || blockSize.is_null()
            || (flags & !CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE) != 0
        {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx, static_smem, _) = driver_occupancy_context_and_static_smem(func)?;
        let info = ctx.device_info();
        let wave = info.isa.native_wave_size() as c_int;
        let cap = if blockSizeLimit > 0 {
            blockSizeLimit.min(1024)
        } else {
            1024
        };
        let chosen_block = if cap >= 256 {
            256
        } else {
            (cap / wave).max(1) * wave
        };
        let cb_smem = blockSizeToDynamicSMemSize.map_or(0usize, |cb| cb(chosen_block));
        let total_smem = static_smem
            .saturating_add(dynamicSMemSize)
            .saturating_add(cb_smem);
        let lds_per_cu = info.features.lds_bytes_per_cu as usize;
        let by_threads = (2048usize / (chosen_block as usize)).max(1);
        let by_lds = if total_smem > 0 {
            lds_per_cu / total_smem
        } else {
            32
        };
        let blocks_per_cu = by_threads.min(by_lds).clamp(1, 32);
        let grid = (info.features.compute_units as usize).saturating_mul(blocks_per_cu) as c_int;
        unsafe {
            *blockSize = chosen_block;
            *minGridSize = grid;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuOccupancyMaxPotentialBlockSize(
    minGridSize: *mut c_int,
    blockSize: *mut c_int,
    func: CUfunction,
    blockSizeToDynamicSMemSize: CUoccupancyB2DSize,
    dynamicSMemSize: usize,
    blockSizeLimit: c_int,
) -> CUresult {
    cuOccupancyMaxPotentialBlockSizeWithFlags(
        minGridSize,
        blockSize,
        func,
        blockSizeToDynamicSMemSize,
        dynamicSMemSize,
        blockSizeLimit,
        0,
    )
}

#[no_mangle]
pub extern "C" fn cuCtxCreate_v3(
    pctx: *mut CUcontext,
    _paramsArray: *mut c_void,
    _numParams: c_int,
    flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    cuCtxCreate_v2(pctx, flags, dev)
}

#[no_mangle]
pub extern "C" fn cuCtxCreate_v4(
    pctx: *mut CUcontext,
    _ctxCreateParams: *mut c_void,
    flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    cuCtxCreate_v2(pctx, flags, dev)
}

fn build_sm_dev_resource(sm_count: c_uint) -> CUdevResource {
    CUdevResource {
        type_: CU_DEV_RESOURCE_TYPE_SM,
        _internal_padding: [0u8; 92],
        sm: CUdevSmResource {
            smCount: sm_count.max(1),
            smCoscheduledAlignment: 1,
            minSmPartitionSize: 1,
            flags: 0,
            _reserved: [0u8; 32],
        },
    }
}

#[no_mangle]
pub extern "C" fn cuDeviceGetDevResource(
    device: CUdevice,
    resource: *mut CUdevResource,
    type_: CUdevResourceType,
) -> CUresult {
    ffi_try(|| {
        if resource.is_null() || device < 0 || type_ != CU_DEV_RESOURCE_TYPE_SM {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let info = get_device_info(device as usize)?;
        let res = build_sm_dev_resource(info.features.compute_units);
        unsafe {
            *resource = res;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxGetDevResource(
    hCtx: CUcontext,
    resource: *mut CUdevResource,
    type_: CUdevResourceType,
) -> CUresult {
    ffi_try(|| {
        if resource.is_null() || type_ != CU_DEV_RESOURCE_TYPE_SM {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (ctx_id, ctx) = if hCtx.is_null() {
            current_context()?
        } else {
            let cid = hCtx as usize;
            let g = global().lock().expect("global lock");
            let c = g
                .contexts
                .get(&cid)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (cid, c)
        };
        let found_green = {
            let g = global().lock().expect("global lock");
            g.green_contexts
                .values()
                .find(|gc| gc.ctx_id == ctx_id)
                .map(|gc| gc.resource)
        };
        let res = if let Some(r) = found_green {
            r
        } else {
            let info = get_device_info(ctx.device_index())?;
            build_sm_dev_resource(info.features.compute_units)
        };
        unsafe {
            *resource = res;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGreenCtxGetDevResource(
    hCtx: CUgreenCtx,
    resource: *mut CUdevResource,
    type_: CUdevResourceType,
) -> CUresult {
    ffi_try(|| {
        if hCtx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        if resource.is_null() || type_ != CU_DEV_RESOURCE_TYPE_SM {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let g = global().lock().expect("global lock");
        let gc = g
            .green_contexts
            .get(&(hCtx as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let res = gc.resource;
        unsafe {
            *resource = res;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDevSmResourceSplitByCount(
    result: *mut CUdevResource,
    nbGroups: *mut c_uint,
    input: *const CUdevResource,
    remaining: *mut CUdevResource,
    _useFlags: c_uint,
    minCount: c_uint,
) -> CUresult {
    ffi_try(|| {
        if nbGroups.is_null() || input.is_null() || minCount == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let in_res = unsafe { *input };
        if in_res.type_ != CU_DEV_RESOURCE_TYPE_SM {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let avail = in_res.sm.smCount;
        let max_groups = avail / minCount;
        if result.is_null() {
            unsafe {
                *nbGroups = max_groups;
            }
            return Ok(());
        }
        let requested = unsafe { *nbGroups };
        if requested == 0 || max_groups == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let actual = requested.min(max_groups);
        let part = build_sm_dev_resource(minCount);
        for idx in 0..(actual as usize) {
            unsafe {
                *result.add(idx) = part;
            }
        }
        unsafe {
            *nbGroups = actual;
        }
        if !remaining.is_null() {
            let rem_sms = avail.saturating_sub(actual * minCount);
            let mut rem_res = build_sm_dev_resource(rem_sms.max(1));
            rem_res.sm.smCount = rem_sms;
            unsafe {
                *remaining = rem_res;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuDevResourceGenerateDesc(
    phDesc: *mut CUdevResourceDesc,
    resources: *mut CUdevResource,
    nbResources: c_uint,
) -> CUresult {
    ffi_try(|| {
        if phDesc.is_null() || resources.is_null() || nbResources == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let slice = unsafe { core::slice::from_raw_parts(resources, nbResources as usize) };
        if slice.iter().any(|r| r.type_ != CU_DEV_RESOURCE_TYPE_SM) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        let desc_id = g.alloc_handle();
        g.dev_resource_descs.insert(desc_id, slice.to_vec());
        unsafe {
            *phDesc = desc_id as CUdevResourceDesc;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGreenCtxCreate(
    phCtx: *mut CUgreenCtx,
    desc: CUdevResourceDesc,
    dev: CUdevice,
    _flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if phCtx.is_null() || desc.is_null() || dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_runtime()?;
        let info = get_device_info(dev as usize)?;
        let ctx = rt.create_context(dev as usize).map_err(map_runtime_err)?;
        let mut g = global().lock().expect("global lock");
        let total_sms: c_uint = g
            .dev_resource_descs
            .get(&(desc as usize))
            .map(|list| list.iter().map(|r| r.sm.smCount).sum::<c_uint>())
            .filter(|&s| s > 0)
            .unwrap_or(info.features.compute_units);
        let ctx_id = g.alloc_handle();
        g.contexts.insert(ctx_id, ctx);
        let green_id = g.alloc_handle();
        g.green_contexts.insert(
            green_id,
            StoredGreenCtx {
                dev: dev as usize,
                ctx_id,
                resource: build_sm_dev_resource(total_sms.min(info.features.compute_units)),
            },
        );
        unsafe {
            *phCtx = green_id as CUgreenCtx;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGreenCtxDestroy(hCtx: CUgreenCtx) -> CUresult {
    ffi_try(|| {
        if hCtx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let mut g = global().lock().expect("global lock");
        let gc = g
            .green_contexts
            .remove(&(hCtx as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        g.contexts.remove(&gc.ctx_id);
        remove_ctx_from_stack(gc.ctx_id);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxFromGreenCtx(pContext: *mut CUcontext, hCtx: CUgreenCtx) -> CUresult {
    ffi_try(|| {
        if pContext.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if hCtx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let g = global().lock().expect("global lock");
        let gc = g
            .green_contexts
            .get(&(hCtx as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        unsafe {
            *pContext = gc.ctx_id as CUcontext;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGreenCtxStreamCreate(
    phStream: *mut CUstream,
    greenCtx: CUgreenCtx,
    flags: c_uint,
    priority: c_int,
) -> CUresult {
    ffi_try(|| {
        if phStream.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if greenCtx.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let (ctx_id, ctx) = {
            let g = global().lock().expect("global lock");
            let gc = g
                .green_contexts
                .get(&(greenCtx as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let ctx = g
                .contexts
                .get(&gc.ctx_id)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (gc.ctx_id, ctx)
        };
        let stream = ctx.create_stream(flags).map_err(map_runtime_err)?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.streams.insert(
            id,
            StoredStream {
                ctx_id,
                stream,
                priority,
                capture: None,
            },
        );
        unsafe {
            *phStream = id as CUstream;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuStreamCreateFromGreenCtx(
    phStream: *mut CUstream,
    greenCtx: CUgreenCtx,
    flags: c_uint,
) -> CUresult {
    cuGreenCtxStreamCreate(phStream, greenCtx, flags, 0)
}

#[no_mangle]
pub extern "C" fn cuGreenCtxRecordEvent(hCtx: CUgreenCtx, hEvent: CUevent) -> CUresult {
    if hCtx.is_null() || hEvent.is_null() {
        return CUresult::CUDA_ERROR_INVALID_HANDLE;
    }
    cuEventRecord(hEvent, core::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn cuGreenCtxWaitEvent(hCtx: CUgreenCtx, hEvent: CUevent) -> CUresult {
    if hCtx.is_null() || hEvent.is_null() {
        return CUresult::CUDA_ERROR_INVALID_HANDLE;
    }
    cuStreamWaitEvent(core::ptr::null_mut(), hEvent, 0)
}

fn strip_driver_symbol_suffixes(symbol: &str) -> Vec<&str> {
    let mut candidates = Vec::new();
    let mut cur = symbol;
    loop {
        let stripped = cur
            .strip_suffix("_ptsz")
            .or_else(|| cur.strip_suffix("_ptds"))
            .or_else(|| cur.strip_suffix("_v3"))
            .or_else(|| cur.strip_suffix("_v2"));
        match stripped {
            Some(next) if !next.is_empty() && next != cur => {
                candidates.push(next);
                cur = next;
            }
            _ => break,
        }
    }
    candidates
}

fn resolve_driver_symbol(symbol: &str) -> Option<*mut c_void> {
    if let Some(exact) = resolve_driver_symbol_exact(symbol) {
        return Some(exact);
    }
    for base in strip_driver_symbol_suffixes(symbol) {
        if let Some(ptr) = resolve_driver_symbol_exact(base) {
            return Some(ptr);
        }
        let v2 = format!("{base}_v2");
        if v2 != symbol {
            if let Some(ptr) = resolve_driver_symbol_exact(&v2) {
                return Some(ptr);
            }
        }
    }
    None
}

fn resolve_driver_symbol_exact(symbol: &str) -> Option<*mut c_void> {
    let ptr: *const c_void = match symbol {
        "cuInit" => cuInit as *const c_void,
        "cuDriverGetVersion" => cuDriverGetVersion as *const c_void,
        "cuGetErrorName" => cuGetErrorName as *const c_void,
        "cuGetErrorString" => cuGetErrorString as *const c_void,
        "cuDeviceGetCount" => cuDeviceGetCount as *const c_void,
        "cuDeviceGet" => cuDeviceGet as *const c_void,
        "cuDeviceGetName" => cuDeviceGetName as *const c_void,
        "cuDeviceTotalMem" | "cuDeviceTotalMem_v2" => cuDeviceTotalMem_v2 as *const c_void,
        "cuDeviceGetAttribute" => cuDeviceGetAttribute as *const c_void,
        "cuDeviceGetProperties" => cuDeviceGetProperties as *const c_void,
        "cuDeviceGetPCIBusId" => cuDeviceGetPCIBusId as *const c_void,
        "cuDeviceGetByPCIBusId" => cuDeviceGetByPCIBusId as *const c_void,
        "cuDeviceGetUuid" => cuDeviceGetUuid as *const c_void,
        "cuDeviceGetUuid_v2" => cuDeviceGetUuid_v2 as *const c_void,
        "cuDevicePrimaryCtxRetain" => cuDevicePrimaryCtxRetain as *const c_void,
        "cuDevicePrimaryCtxRelease" | "cuDevicePrimaryCtxRelease_v2" => {
            cuDevicePrimaryCtxRelease_v2 as *const c_void
        }
        "cuCtxCreate" | "cuCtxCreate_v2" => cuCtxCreate_v2 as *const c_void,
        "cuCtxCreate_v3" => cuCtxCreate_v3 as *const c_void,
        "cuCtxCreate_v4" => cuCtxCreate_v4 as *const c_void,
        "cuDeviceGetDevResource" => cuDeviceGetDevResource as *const c_void,
        "cuCtxGetDevResource" => cuCtxGetDevResource as *const c_void,
        "cuGreenCtxGetDevResource" => cuGreenCtxGetDevResource as *const c_void,
        "cuDevSmResourceSplitByCount" => cuDevSmResourceSplitByCount as *const c_void,
        "cuDevResourceGenerateDesc" => cuDevResourceGenerateDesc as *const c_void,
        "cuGreenCtxCreate" => cuGreenCtxCreate as *const c_void,
        "cuGreenCtxDestroy" => cuGreenCtxDestroy as *const c_void,
        "cuCtxFromGreenCtx" => cuCtxFromGreenCtx as *const c_void,
        "cuGreenCtxStreamCreate" => cuGreenCtxStreamCreate as *const c_void,
        "cuStreamCreateFromGreenCtx" => cuStreamCreateFromGreenCtx as *const c_void,
        "cuGreenCtxRecordEvent" => cuGreenCtxRecordEvent as *const c_void,
        "cuGreenCtxWaitEvent" => cuGreenCtxWaitEvent as *const c_void,
        "cuCtxDestroy" | "cuCtxDestroy_v2" => cuCtxDestroy_v2 as *const c_void,
        "cuCtxPushCurrent" | "cuCtxPushCurrent_v2" => cuCtxPushCurrent_v2 as *const c_void,
        "cuCtxPopCurrent" | "cuCtxPopCurrent_v2" => cuCtxPopCurrent_v2 as *const c_void,
        "cuCtxSetCurrent" => cuCtxSetCurrent as *const c_void,
        "cuCtxGetCurrent" => cuCtxGetCurrent as *const c_void,
        "cuCtxGetDevice" => cuCtxGetDevice as *const c_void,
        "cuCtxGetApiVersion" => cuCtxGetApiVersion as *const c_void,
        "cuCtxGetStreamPriorityRange" => cuCtxGetStreamPriorityRange as *const c_void,
        "cuCtxSetLimit" => cuCtxSetLimit as *const c_void,
        "cuCtxGetLimit" => cuCtxGetLimit as *const c_void,
        "cuCtxSetCacheConfig" => cuCtxSetCacheConfig as *const c_void,
        "cuCtxGetCacheConfig" => cuCtxGetCacheConfig as *const c_void,
        "cuCtxSynchronize" => cuCtxSynchronize as *const c_void,
        "cuDeviceCanAccessPeer" => cuDeviceCanAccessPeer as *const c_void,
        "cuCtxEnablePeerAccess" => cuCtxEnablePeerAccess as *const c_void,
        "cuCtxDisablePeerAccess" => cuCtxDisablePeerAccess as *const c_void,
        "cuMemcpyPeer" => cuMemcpyPeer as *const c_void,
        "cuMemcpyPeerAsync" => cuMemcpyPeerAsync as *const c_void,
        "cuMemGetInfo" | "cuMemGetInfo_v2" => cuMemGetInfo_v2 as *const c_void,
        "cuMemAlloc" | "cuMemAlloc_v2" => cuMemAlloc_v2 as *const c_void,
        "cuMemFree" | "cuMemFree_v2" => cuMemFree_v2 as *const c_void,
        "cuMemAllocManaged" => cuMemAllocManaged as *const c_void,
        "cuMemPrefetchAsync" => cuMemPrefetchAsync as *const c_void,
        "cuMemPrefetchAsync_v2" => cuMemPrefetchAsync_v2 as *const c_void,
        "cuMemAdvise" => cuMemAdvise as *const c_void,
        "cuMemAdvise_v2" => cuMemAdvise_v2 as *const c_void,
        "cuMemHostAlloc" => cuMemHostAlloc as *const c_void,
        "cuMemAllocHost" | "cuMemAllocHost_v2" => cuMemAllocHost_v2 as *const c_void,
        "cuMemFreeHost" => cuMemFreeHost as *const c_void,
        "cuMemHostRegister" | "cuMemHostRegister_v2" => cuMemHostRegister_v2 as *const c_void,
        "cuMemHostUnregister" => cuMemHostUnregister as *const c_void,
        "cuMemHostGetDevicePointer" | "cuMemHostGetDevicePointer_v2" => {
            cuMemHostGetDevicePointer_v2 as *const c_void
        }
        "cuMemAllocAsync" => cuMemAllocAsync as *const c_void,
        "cuMemFreeAsync" => cuMemFreeAsync as *const c_void,
        "cuMemsetD8" | "cuMemsetD8_v2" => cuMemsetD8_v2 as *const c_void,
        "cuMemsetD32" | "cuMemsetD32_v2" => cuMemsetD32_v2 as *const c_void,
        "cuMemsetD8Async" => cuMemsetD8Async as *const c_void,
        "cuMemsetD32Async" => cuMemsetD32Async as *const c_void,
        "cuMemcpyHtoD" | "cuMemcpyHtoD_v2" => cuMemcpyHtoD_v2 as *const c_void,
        "cuMemcpyDtoH" | "cuMemcpyDtoH_v2" => cuMemcpyDtoH_v2 as *const c_void,
        "cuMemcpyDtoD" | "cuMemcpyDtoD_v2" => cuMemcpyDtoD_v2 as *const c_void,
        "cuMemcpyAsync" => cuMemcpyAsync as *const c_void,
        "cuMemcpyHtoDAsync" | "cuMemcpyHtoDAsync_v2" => cuMemcpyHtoDAsync_v2 as *const c_void,
        "cuMemcpyDtoHAsync" | "cuMemcpyDtoHAsync_v2" => cuMemcpyDtoHAsync_v2 as *const c_void,
        "cuMemcpyDtoDAsync" | "cuMemcpyDtoDAsync_v2" => cuMemcpyDtoDAsync_v2 as *const c_void,
        "cuMemAddressReserve" => cuMemAddressReserve as *const c_void,
        "cuMemAddressFree" => cuMemAddressFree as *const c_void,
        "cuMemCreate" => cuMemCreate as *const c_void,
        "cuMemRelease" => cuMemRelease as *const c_void,
        "cuMemMap" => cuMemMap as *const c_void,
        "cuMemUnmap" => cuMemUnmap as *const c_void,
        "cuMemSetAccess" => cuMemSetAccess as *const c_void,
        "cuMemGetAccess" => cuMemGetAccess as *const c_void,
        "cuMemRetainAllocationHandle" => cuMemRetainAllocationHandle as *const c_void,
        "cuMemExportToShareableHandle" => cuMemExportToShareableHandle as *const c_void,
        "cuMemImportFromShareableHandle" => cuMemImportFromShareableHandle as *const c_void,
        "cuMemGetAllocationPropertiesFromHandle" => {
            cuMemGetAllocationPropertiesFromHandle as *const c_void
        }
        "cuMemGetAllocationGranularity" => cuMemGetAllocationGranularity as *const c_void,
        "cuMemGetAddressRange" | "cuMemGetAddressRange_v2" => {
            cuMemGetAddressRange_v2 as *const c_void
        }
        "cuIpcGetMemHandle" => cuIpcGetMemHandle as *const c_void,
        "cuIpcOpenMemHandle" => cuIpcOpenMemHandle as *const c_void,
        "cuIpcCloseMemHandle" => cuIpcCloseMemHandle as *const c_void,
        "cuIpcGetEventHandle" => cuIpcGetEventHandle as *const c_void,
        "cuIpcOpenEventHandle" => cuIpcOpenEventHandle as *const c_void,
        "cuDevicePrimaryCtxGetState" => cuDevicePrimaryCtxGetState as *const c_void,
        "cuPointerGetAttribute" => cuPointerGetAttribute as *const c_void,
        "cuPointerGetAttributes" => cuPointerGetAttributes as *const c_void,
        "cuModuleLoad" => cuModuleLoad as *const c_void,
        "cuModuleLoadData" => cuModuleLoadData as *const c_void,
        "cuModuleLoadDataEx" => cuModuleLoadDataEx as *const c_void,
        "cuModuleUnload" => cuModuleUnload as *const c_void,
        "cuModuleGetFunction" => cuModuleGetFunction as *const c_void,
        "cuLinkCreate" | "cuLinkCreate_v2" => cuLinkCreate_v2 as *const c_void,
        "cuLinkAddData" | "cuLinkAddData_v2" => cuLinkAddData_v2 as *const c_void,
        "cuLinkComplete" => cuLinkComplete as *const c_void,
        "cuLinkDestroy" => cuLinkDestroy as *const c_void,
        "cuLibraryLoadData" => cuLibraryLoadData as *const c_void,
        "cuLibraryLoadFromFile" => cuLibraryLoadFromFile as *const c_void,
        "cuLibraryUnload" => cuLibraryUnload as *const c_void,
        "cuLibraryGetKernel" => cuLibraryGetKernel as *const c_void,
        "cuKernelGetFunction" => cuKernelGetFunction as *const c_void,
        "cuKernelGetAttribute" => cuKernelGetAttribute as *const c_void,
        "cuLibraryGetModule" => cuLibraryGetModule as *const c_void,
        "cuFuncGetAttribute" => cuFuncGetAttribute as *const c_void,
        "cuFuncSetAttribute" => cuFuncSetAttribute as *const c_void,
        "cuFuncSetCacheConfig" => cuFuncSetCacheConfig as *const c_void,
        "cuOccupancyMaxActiveBlocksPerMultiprocessor" => {
            cuOccupancyMaxActiveBlocksPerMultiprocessor as *const c_void
        }
        "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags" => {
            cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags as *const c_void
        }
        "cuOccupancyMaxPotentialBlockSize" => cuOccupancyMaxPotentialBlockSize as *const c_void,
        "cuOccupancyMaxPotentialBlockSizeWithFlags" => {
            cuOccupancyMaxPotentialBlockSizeWithFlags as *const c_void
        }
        "cuLaunchKernel" => cuLaunchKernel as *const c_void,
        "cuLaunchCooperativeKernel" => cuLaunchCooperativeKernel as *const c_void,
        "cuLaunchKernelEx" => cuLaunchKernelEx as *const c_void,
        "cuTensorMapEncodeTiled" => cuTensorMapEncodeTiled as *const c_void,
        "cuStreamCreate" => cuStreamCreate as *const c_void,
        "cuStreamCreateWithPriority" => cuStreamCreateWithPriority as *const c_void,
        "cuStreamDestroy" | "cuStreamDestroy_v2" => cuStreamDestroy_v2 as *const c_void,
        "cuStreamQuery" => cuStreamQuery as *const c_void,
        "cuStreamSynchronize" => cuStreamSynchronize as *const c_void,
        "cuStreamWaitEvent" => cuStreamWaitEvent as *const c_void,
        "cuStreamGetCtx" | "cuStreamGetCtx_v2" => cuStreamGetCtx_v2 as *const c_void,
        "cuStreamWriteValue32" | "cuStreamWriteValue32_v2" => {
            cuStreamWriteValue32_v2 as *const c_void
        }
        "cuStreamBeginCapture" => cuStreamBeginCapture as *const c_void,
        "cuStreamBeginCapture_v2" => cuStreamBeginCapture_v2 as *const c_void,
        "cuStreamEndCapture" => cuStreamEndCapture as *const c_void,
        "cuStreamIsCapturing" => cuStreamIsCapturing as *const c_void,
        "cuEventCreate" => cuEventCreate as *const c_void,
        "cuEventDestroy" | "cuEventDestroy_v2" => cuEventDestroy_v2 as *const c_void,
        "cuEventRecord" => cuEventRecord as *const c_void,
        "cuEventSynchronize" => cuEventSynchronize as *const c_void,
        "cuEventQuery" => cuEventQuery as *const c_void,
        "cuEventElapsedTime" => cuEventElapsedTime as *const c_void,
        "cuGraphCreate" => cuGraphCreate as *const c_void,
        "cuGraphAddKernelNode" => cuGraphAddKernelNode as *const c_void,
        "cuGraphNodeSetParams" => cuGraphNodeSetParams as *const c_void,
        "cuGraphNodeFindInClone" => cuGraphNodeFindInClone as *const c_void,
        "cuGraphChildGraphNodeGetGraph" => cuGraphChildGraphNodeGetGraph as *const c_void,
        "cuGraphInstantiate" => cuGraphInstantiate as *const c_void,
        "cuGraphInstantiateWithFlags" => cuGraphInstantiateWithFlags as *const c_void,
        "cuGraphInstantiateWithParams" => cuGraphInstantiateWithParams as *const c_void,
        "cuGraphLaunch" => cuGraphLaunch as *const c_void,
        "cuGraphExecUpdate" => cuGraphExecUpdate as *const c_void,
        "cuGraphExecUpdate_v2" => cuGraphExecUpdate_v2 as *const c_void,
        "cuGraphDestroy" => cuGraphDestroy as *const c_void,
        "cuGraphExecDestroy" => cuGraphExecDestroy as *const c_void,
        "cuUserObjectCreate" => cuUserObjectCreate as *const c_void,
        "cuUserObjectRelease" => cuUserObjectRelease as *const c_void,
        "cuGraphRetainUserObject" => cuGraphRetainUserObject as *const c_void,
        "cuGraphReleaseUserObject" => cuGraphReleaseUserObject as *const c_void,
        "cuDeviceGetMemPool" => cuDeviceGetMemPool as *const c_void,
        "cuMemPoolCreate" => cuMemPoolCreate as *const c_void,
        "cuMemPoolDestroy" => cuMemPoolDestroy as *const c_void,
        "cuMemPoolSetAccess" => cuMemPoolSetAccess as *const c_void,
        "cuMemAllocFromPoolAsync" => cuMemAllocFromPoolAsync as *const c_void,
        "cuMemPoolImportFromShareableHandle" => cuMemPoolImportFromShareableHandle as *const c_void,
        "cuMemPoolImportPointer" => cuMemPoolImportPointer as *const c_void,
        "cuLaunchHostFunc" => cuLaunchHostFunc as *const c_void,
        "cuThreadExchangeStreamCaptureMode" => cuThreadExchangeStreamCaptureMode as *const c_void,
        "cuGraphicsUnmapResources" => cuGraphicsUnmapResources as *const c_void,
        "cuGraphicsUnregisterResource" => cuGraphicsUnregisterResource as *const c_void,
        "cuArray3DCreate" | "cuArray3DCreate_v2" => cuArray3DCreate_v2 as *const c_void,
        "cuArrayDestroy" => cuArrayDestroy as *const c_void,
        "cuMipmappedArrayCreate" => cuMipmappedArrayCreate as *const c_void,
        "cuMipmappedArrayDestroy" => cuMipmappedArrayDestroy as *const c_void,
        "cuMipmappedArrayGetLevel" => cuMipmappedArrayGetLevel as *const c_void,
        "cuTexObjectCreate" => cuTexObjectCreate as *const c_void,
        "cuTexObjectDestroy" => cuTexObjectDestroy as *const c_void,
        "cuSurfObjectCreate" => cuSurfObjectCreate as *const c_void,
        "cuSurfObjectDestroy" => cuSurfObjectDestroy as *const c_void,
        "cuGetProcAddress" => cuGetProcAddress as *const c_void,
        "cuGetProcAddress_v2" => cuGetProcAddress_v2 as *const c_void,
        "cuGetExportTable" => cuGetExportTable as *const c_void,
        _ => return None,
    };
    Some(ptr as *mut c_void)
}

#[no_mangle]
pub extern "C" fn cuDeviceCanAccessPeer(
    canAccessPeer: *mut c_int,
    dev: CUdevice,
    peerDev: CUdevice,
) -> CUresult {
    ffi_try(|| {
        if canAccessPeer.is_null() || dev < 0 || peerDev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let rt = get_or_init_runtime()?;
        let can = rt
            .can_access_peer(dev as usize, peerDev as usize)
            .map_err(map_runtime_err)?;
        unsafe {
            *canAccessPeer = c_int::from(can);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuCtxEnablePeerAccess(peerContext: CUcontext, flags: c_uint) -> CUresult {
    ffi_try(|| {
        if flags != 0 || peerContext.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let cur_id = current_ctx_id().ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let (rt, cur_dev, peer_dev) = {
            let g = global().lock().expect("global lock");
            let rt = g
                .runtime
                .clone()
                .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
            let cur_ctx = g
                .contexts
                .get(&cur_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let peer_ctx = g
                .contexts
                .get(&(peerContext as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (rt, cur_ctx.device_index(), peer_ctx.device_index())
        };
        rt.enable_peer_access(cur_dev, peer_dev)
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuCtxDisablePeerAccess(peerContext: CUcontext) -> CUresult {
    ffi_try(|| {
        if peerContext.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let cur_id = current_ctx_id().ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let (rt, cur_dev, peer_dev) = {
            let g = global().lock().expect("global lock");
            let rt = g
                .runtime
                .clone()
                .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
            let cur_ctx = g
                .contexts
                .get(&cur_id)
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let peer_ctx = g
                .contexts
                .get(&(peerContext as usize))
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            (rt, cur_ctx.device_index(), peer_ctx.device_index())
        };
        rt.disable_peer_access(cur_dev, peer_dev)
            .map_err(map_runtime_err)
    })
}

// Runtime peer copies bypass the driver entry point. Check the caller's
// stream before switching devices or performing any eager side effects.
pub(crate) fn reject_captured_peer_copy(stream: CUstream) -> Result<(), CUresult> {
    if is_default_stream(stream) && current_ctx_id().is_none() {
        return Ok(());
    }
    try_capture_stream_op(stream, |_, _| {
        Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED)
    })?;
    Ok(())
}

#[no_mangle]
pub extern "C" fn cuMemcpyPeer(
    dstDevice: CUdeviceptr,
    dstContext: CUcontext,
    srcDevice: CUdeviceptr,
    srcContext: CUcontext,
    ByteCount: usize,
) -> CUresult {
    cuMemcpyPeerAsync(
        dstDevice,
        dstContext,
        srcDevice,
        srcContext,
        ByteCount,
        core::ptr::null_mut(),
    )
}

#[no_mangle]
pub extern "C" fn cuMemcpyPeerAsync(
    dstDevice: CUdeviceptr,
    dstContext: CUcontext,
    srcDevice: CUdeviceptr,
    srcContext: CUcontext,
    ByteCount: usize,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        flush_deferred_stream(hStream)?;
        if dstContext.is_null() || srcContext.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        if ByteCount == 0 {
            return Ok(());
        }
        if dstDevice == 0 || srcDevice == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (rt, dst_ctx, src_ctx, _stream_opt) = {
            let mut g = global().lock().expect("global lock");
            let dst_ctx_key = dstContext as usize;
            let src_ctx_key = srcContext as usize;
            let rt = g
                .runtime
                .clone()
                .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
            let d_ctx = g
                .contexts
                .get(&dst_ctx_key)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let s_ctx = g
                .contexts
                .get(&src_ctx_key)
                .cloned()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
            let st = if is_default_stream(hStream) {
                if let Some(cap) = g.stream_capture_mut(dst_ctx_key, hStream) {
                    if cap.invalidated {
                        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                    }
                    cap.invalidated = true;
                    return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                }
                None
            } else {
                let (st_stream, cap_id) = {
                    let st = g
                        .streams
                        .get(&(hStream as usize))
                        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
                    (st.stream, st.capture)
                };
                if let Some(cap_id) = cap_id {
                    if let Some(cap) = g.active_captures.get_mut(&cap_id) {
                        if cap.invalidated {
                            return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
                        }
                        cap.invalidated = true;
                        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
                    }
                }
                Some(st_stream)
            };
            (rt, d_ctx, s_ctx, st)
        };
        src_ctx.synchronize().map_err(map_runtime_err)?;
        dst_ctx.synchronize().map_err(map_runtime_err)?;
        rt.copy_peer(
            dst_ctx.device_index(),
            dstDevice,
            src_ctx.device_index(),
            srcDevice,
            ByteCount,
        )
        .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuGetProcAddress(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    _cudaVersion: c_int,
    _flags: u64,
) -> CUresult {
    cuGetProcAddress_v2(symbol, pfn, _cudaVersion, _flags, core::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn cuGetProcAddress_v2(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    _cudaVersion: c_int,
    _flags: u64,
    symbolStatus: *mut c_int,
) -> CUresult {
    ffi_try(|| {
        if symbol.is_null() || pfn.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let name = unsafe {
            CStr::from_ptr(symbol)
                .to_str()
                .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?
        };
        if let Some(addr) = resolve_driver_symbol(name) {
            unsafe {
                *pfn = addr;
                if !symbolStatus.is_null() {
                    *symbolStatus = 0; // CU_GET_PROC_ADDRESS_SUCCESS
                }
            }
            Ok(())
        } else {
            log_unresolved_driver_symbol_once(name);
            unsafe {
                *pfn = core::ptr::null_mut();
                if !symbolStatus.is_null() {
                    *symbolStatus = 1; // CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND
                }
            }
            Err(CUresult::CUDA_ERROR_NOT_FOUND)
        }
    })
}

fn compat_trace_enabled() -> bool {
    std::env::var("AMDA_COMPAT_TRACE").as_deref() == Ok("1")
}

fn log_unresolved_driver_symbol_once(name: &str) {
    if !compat_trace_enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let set = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    if set.lock().expect("compat symbol set lock").insert(name.to_owned()) {
        eprintln!(
            "[amda:compat] unresolved CUDA driver symbol in cuGetProcAddress: {name}"
        );
    }
}

fn log_unrecognized_device_attrib_once(attrib: c_int, dev: CUdevice) {
    if !compat_trace_enabled() {
        return;
    }
    static SEEN_ATTRS: OnceLock<Mutex<HashSet<c_int>>> = OnceLock::new();
    let set = SEEN_ATTRS.get_or_init(|| Mutex::new(HashSet::new()));
    if set.lock().expect("compat attr set lock").insert(attrib) {
        eprintln!(
            "[amda:compat] unrecognized CUdevice_attribute={attrib} queried on device {dev}"
        );
    }
}

fn format_cu_uuid(uuid: &CUuuid) -> String {
    let b = uuid.bytes.map(|c| c as u8);
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3],
        b[4], b[5],
        b[6], b[7],
        b[8], b[9],
        b[10], b[11], b[12], b[13], b[14], b[15],
    )
}

fn format_export_table_diagnostic(uuid: &CUuuid) -> String {
    format!(
        "AMDA WARNING: cuGetExportTable({}) requested an undocumented private NVIDIA export table \
         (statically linked libcudart_static.a, #33), which is outside AMDA's clean-room scope. \
         Link dynamically against libcudart.so (-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared) or run with \
         LD_PRELOAD=/opt/amda/lib/libcudart.so.12.",
        format_cu_uuid(uuid)
    )
}

/// Clean-room handler for `cuGetExportTable`: undocumented NVIDIA static-cudart
/// export tables are out of scope, so this clears `*ppExportTable`, logs a
/// one-time diagnostic naming the requested UUID (and `libcudart.so` / `LD_PRELOAD` guidance),
/// and returns `CUDA_ERROR_NOT_FOUND`.
#[no_mangle]
pub extern "C" fn cuGetExportTable(
    ppExportTable: *mut *const c_void,
    pExportTableId: *const CUuuid,
) -> CUresult {
    ffi_try(|| {
        if ppExportTable.is_null() || pExportTableId.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let uuid = unsafe {
            *ppExportTable = core::ptr::null();
            *pExportTableId
        };
        if compat_trace_enabled() {
            static SEEN_UUIDS: OnceLock<Mutex<HashSet<[u8; 16]>>> = OnceLock::new();
            let raw_bytes = uuid.bytes.map(|c| c as u8);
            let set = SEEN_UUIDS.get_or_init(|| Mutex::new(HashSet::new()));
            if set.lock().expect("compat uuid lock").insert(raw_bytes) {
                eprintln!("{}", format_export_table_diagnostic(&uuid));
            }
        } else if std::env::var("AMDA_QUIET").as_deref() != Ok("1") {
            WARNED_EXPORT_TABLE.call_once(|| {
                eprintln!("{}", format_export_table_diagnostic(&uuid));
            });
        }
        Err(CUresult::CUDA_ERROR_NOT_FOUND)
    })
}

/// Driver launch configuration passed to `cuLaunchKernelEx` (`CUlaunchConfig`).
#[allow(non_snake_case)]
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct CUlaunchConfig {
    pub gridDimX: c_uint,
    pub gridDimY: c_uint,
    pub gridDimZ: c_uint,
    pub blockDimX: c_uint,
    pub blockDimY: c_uint,
    pub blockDimZ: c_uint,
    pub sharedMemBytes: c_uint,
    pub hStream: CUstream,
    pub attrs: *mut c_void,
    pub numAttrs: c_uint,
}

#[no_mangle]
pub extern "C" fn cuDevicePrimaryCtxGetState(
    dev: CUdevice,
    flags: *mut c_uint,
    active: *mut c_int,
) -> CUresult {
    ffi_try(|| {
        if dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let dev_idx = dev as usize;
        let rt = get_runtime()?;
        if dev_idx >= rt.devices().len() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let g = global().lock().expect("global lock");
        let is_active = g
            .primary_ctx_refcounts
            .get(&dev_idx)
            .copied()
            .unwrap_or(0)
            > 0;
        let dev_flags = *device_flags_store().lock().expect("device flags lock").get(&dev_idx).unwrap_or(&0);
        unsafe {
            if !flags.is_null() {
                *flags = dev_flags;
            }
            if !active.is_null() {
                *active = c_int::from(is_active);
            }
        }
        Ok(())
    })
}

static DEVICE_FLAGS_DRIVER: OnceLock<Mutex<HashMap<usize, c_uint>>> = OnceLock::new();
fn device_flags_store() -> &'static Mutex<HashMap<usize, c_uint>> {
    DEVICE_FLAGS_DRIVER.get_or_init(|| Mutex::new(HashMap::new()))
}

#[no_mangle]
pub extern "C" fn cuModuleLoad(module: *mut CUmodule, fname: *const c_char) -> CUresult {
    cuLibraryLoadFromFile(
        module,
        fname,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        0,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        0,
    )
}

#[no_mangle]
pub extern "C" fn cuFuncSetCacheConfig(_hfunc: CUfunction, config: c_int) -> CUresult {
    ffi_try(|| {
        if !(0..=3).contains(&config) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuLaunchCooperativeKernel(
    f: CUfunction,
    gridDimX: c_uint,
    gridDimY: c_uint,
    gridDimZ: c_uint,
    blockDimX: c_uint,
    blockDimY: c_uint,
    blockDimZ: c_uint,
    sharedMemBytes: c_uint,
    hStream: CUstream,
    kernelParams: *mut *mut c_void,
) -> CUresult {
    cuLaunchKernel(
        f,
        gridDimX,
        gridDimY,
        gridDimZ,
        blockDimX,
        blockDimY,
        blockDimZ,
        sharedMemBytes,
        hStream,
        kernelParams,
        core::ptr::null_mut(),
    )
}

#[no_mangle]
pub extern "C" fn cuLaunchKernelEx(
    config: *const CUlaunchConfig,
    f: CUfunction,
    kernelParams: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult {
    ffi_try(|| {
        if config.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let c = unsafe { &*config };
        let rc = cuLaunchKernel(
            f,
            c.gridDimX,
            c.gridDimY,
            c.gridDimZ,
            c.blockDimX,
            c.blockDimY,
            c.blockDimZ,
            c.sharedMemBytes,
            c.hStream,
            kernelParams,
            extra,
        );
        if rc == CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(rc)
        }
    })
}

#[no_mangle]
pub extern "C" fn cuLinkCreate_v2(
    _numOptions: c_uint,
    _options: *mut c_int,
    _optionValues: *mut *mut c_void,
    stateOut: *mut CUlinkState,
) -> CUresult {
    ffi_try(|| {
        if stateOut.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.link_states.insert(id, Vec::new());
        unsafe {
            *stateOut = id as CUlinkState;
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cuLinkAddData_v2(
    state: CUlinkState,
    _type_: c_int,
    data: *mut c_void,
    size: usize,
    _name: *const c_char,
    _numOptions: c_uint,
    _options: *mut c_int,
    _optionValues: *mut *mut c_void,
) -> CUresult {
    ffi_try(|| {
        if state.is_null() || data.is_null() || size == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let slice = unsafe { std::slice::from_raw_parts(data as *const u8, size) };
        let mut g = global().lock().expect("global lock");
        let buf = g
            .link_states
            .get_mut(&(state as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        if !buf.is_empty() && !slice.starts_with(&[0x7F, b'E', b'L', b'F']) {
            buf.push(b'\n');
        }
        buf.extend_from_slice(slice);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuLinkComplete(
    state: CUlinkState,
    cubinOut: *mut *mut c_void,
    sizeOut: *mut usize,
) -> CUresult {
    ffi_try(|| {
        if state.is_null() || cubinOut.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let g = global().lock().expect("global lock");
        let buf = g
            .link_states
            .get(&(state as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        unsafe {
            *cubinOut = if buf.is_empty() {
                core::ptr::null_mut()
            } else {
                buf.as_ptr() as *mut c_void
            };
            if !sizeOut.is_null() {
                *sizeOut = buf.len();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuLinkDestroy(state: CUlinkState) -> CUresult {
    ffi_try(|| {
        if state.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let mut g = global().lock().expect("global lock");
        g.link_states
            .remove(&(state as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cuTensorMapEncodeTiled(
    _tensorMap: *mut c_void,
    _tensorDataType: c_int,
    _tensorRank: c_uint,
    _globalAddress: *mut c_void,
    _globalDim: *const u64,
    _globalStrides: *const u64,
    _boxDim: *const c_uint,
    _elementStrides: *const c_uint,
    _interleave: c_int,
    _swizzle: c_int,
    _l2Promotion: c_int,
    _oobFill: c_int,
) -> CUresult {
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuIpcGetMemHandle(
    pHandle: *mut CUipcMemHandle,
    dptr: CUdeviceptr,
) -> CUresult {
    ffi_try(|| {
        if pHandle.is_null() || dptr == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let bytes = amda_runtime::ipc::export_ipc_mem_handle(&ctx, dptr)
            .map_err(map_runtime_err)?;
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), (*pHandle).reserved.as_mut_ptr() as *mut u8, 64);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuIpcOpenMemHandle(
    pdptr: *mut CUdeviceptr,
    handle: CUipcMemHandle,
    _flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if pdptr.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        let mut bytes = [0u8; 64];
        for (dst, src) in bytes.iter_mut().zip(handle.reserved.iter()) {
            *dst = *src as u8;
        }
        let va = amda_runtime::ipc::open_ipc_mem_handle(&ctx, &bytes)
            .map_err(map_runtime_err)?;
        unsafe {
            *pdptr = va;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuIpcCloseMemHandle(dptr: CUdeviceptr) -> CUresult {
    ffi_try(|| {
        if dptr == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let (_, ctx) = current_context()?;
        amda_runtime::ipc::close_ipc_mem_handle(&ctx, dptr).map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuIpcGetEventHandle(
    pHandle: *mut CUipcEventHandle,
    event: CUevent,
) -> CUresult {
    ffi_try(|| {
        if pHandle.is_null() || event.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let ev_key = event as usize;
        let ctx_id = {
            let mut g = global().lock().expect("global lock");
            let stored = g
                .events
                .get(&ev_key)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            let cid = stored.ctx_id;
            g.ipc_events.insert(ev_key as u64, (cid, ev_key));
            cid
        };
        let wire = amda_runtime::ipc::AmdaIpcEventWireHandle::new(0x4, (ctx_id as u64) << 32 | (ev_key as u64 & 0xFFFF_FFFF));
        let bytes = wire.to_bytes();
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), (*pHandle).reserved.as_mut_ptr() as *mut u8, 64);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuIpcOpenEventHandle(
    phEvent: *mut CUevent,
    handle: CUipcEventHandle,
) -> CUresult {
    ffi_try(|| {
        if phEvent.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut bytes = [0u8; 64];
        for (dst, src) in bytes.iter_mut().zip(handle.reserved.iter()) {
            *dst = *src as u8;
        }
        let wire = amda_runtime::ipc::AmdaIpcEventWireHandle::from_bytes(&bytes)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let (ctx_id, ctx) = current_context()?;
        let event = ctx.create_event(wire.flags).map_err(map_runtime_err)?;
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.events.insert(
            id,
            StoredEvent {
                ctx_id,
                event: Arc::new(event),
                captured_in: None,
                captured_deps: Vec::new(),
            },
        );
        g.ipc_events.entry(wire.event_id).or_insert((ctx_id, id));
        unsafe {
            *phEvent = id as CUevent;
        }
        Ok(())
    })
}

pub(crate) fn stream_get_priority_internal(hStream: CUstream) -> Result<c_int, CUresult> {
    if is_default_stream(hStream) {
        let _ = current_context()?;
        return Ok(0);
    }
    let g = global().lock().expect("global lock");
    let st = g
        .streams
        .get(&(hStream as usize))
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    Ok(st.priority)
}

pub(crate) fn stream_capture_info_internal(
    hStream: CUstream,
) -> Result<(c_int, u64, Option<CUgraph>), CUresult> {
    if is_default_stream(hStream) {
        let (ctx_id, _) = current_context()?;
        let g = global().lock().expect("global lock");
        return Ok(match g.stream_capture(ctx_id, hStream) {
            None => (0, 0, None),
            Some(cap) if cap.invalidated => (2, 0, None),
            Some(cap) => (1, cap.capture_id, None),
        });
    }
    let g = global().lock().expect("global lock");
    let st = g
        .streams
        .get(&(hStream as usize))
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    Ok(match st.capture.and_then(|id| g.active_captures.get(&id)) {
        None => (0, 0, None),
        Some(cap) if cap.invalidated => (2, 0, None),
        Some(cap) => (1, cap.capture_id, None),
    })
}

pub(crate) fn graph_add_barrier_node_internal(
    hGraph: CUgraph,
    deps_raw: *const CUgraphNode,
    num_deps: usize,
) -> Result<CUgraphNode, CUresult> {
    if hGraph.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let deps = parse_graph_dep_indices(deps_raw, num_deps)?;
    let mut g = global().lock().expect("global lock");
    let graph_id = hGraph as usize;
    let sg = g
        .graphs
        .get_mut(&graph_id)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    let idx = Arc::make_mut(&mut sg.graph)
        .add_barrier_node(&deps)
        .map_err(map_runtime_err)?;
    Ok(encode_graph_node_handle(graph_id, idx))
}

pub(crate) fn graph_add_memset_node_internal(
    hGraph: CUgraph,
    deps_raw: *const CUgraphNode,
    num_deps: usize,
    dst: u64,
    value: u32,
    elem_size: u32,
    count: usize,
) -> Result<CUgraphNode, CUresult> {
    if hGraph.is_null() || dst == 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let deps = parse_graph_dep_indices(deps_raw, num_deps)?;
    let mut g = global().lock().expect("global lock");
    let graph_id = hGraph as usize;
    let sg = g
        .graphs
        .get_mut(&graph_id)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    let graph_mut = Arc::make_mut(&mut sg.graph);
    let idx = if elem_size == 4 {
        graph_mut
            .add_memset_d32_node(dst, value, count, &deps)
            .map_err(map_runtime_err)?
    } else {
        let total_bytes = count.saturating_mul(elem_size as usize);
        graph_mut
            .add_memset_d8_node(dst, value as u8, total_bytes, &deps)
            .map_err(map_runtime_err)?
    };
    Ok(encode_graph_node_handle(graph_id, idx))
}

pub(crate) fn graph_add_memcpy_node_internal(
    hGraph: CUgraph,
    deps_raw: *const CUgraphNode,
    num_deps: usize,
    dst: u64,
    src: u64,
    len: usize,
    kind: crate::types::CudaMemcpyKind,
) -> Result<CUgraphNode, CUresult> {
    use crate::types::CudaMemcpyKind;
    if hGraph.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let deps = parse_graph_dep_indices(deps_raw, num_deps)?;
    let resolved_kind = match kind {
        CudaMemcpyKind::Default => {
            let dst_dev = is_device_ptr(dst).is_some();
            let src_dev = is_device_ptr(src).is_some();
            match (dst_dev, src_dev) {
                (true, true) => CudaMemcpyKind::DeviceToDevice,
                (true, false) => CudaMemcpyKind::HostToDevice,
                (false, true) => CudaMemcpyKind::DeviceToHost,
                (false, false) => CudaMemcpyKind::HostToHost,
            }
        }
        other => other,
    };
    let mut g = global().lock().expect("global lock");
    let graph_id = hGraph as usize;
    let sg = g
        .graphs
        .get_mut(&graph_id)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    let graph_mut = Arc::make_mut(&mut sg.graph);
    let idx = match resolved_kind {
        CudaMemcpyKind::DeviceToDevice => graph_mut.add_memcpy_dtod_node(dst, src, len, &deps),
        CudaMemcpyKind::HostToDevice => {
            graph_mut.add_memcpy_htod_live_node(dst, src as usize, len, &deps)
        }
        CudaMemcpyKind::DeviceToHost => {
            graph_mut.add_memcpy_dtoh_node(dst as usize, src, len, &deps)
        }
        CudaMemcpyKind::HostToHost => {
            graph_mut.add_memcpy_htoh_node(dst as usize, src as usize, len, &deps)
        }
        CudaMemcpyKind::Default => unreachable!(),
    }
    .map_err(map_runtime_err)?;
    Ok(encode_graph_node_handle(graph_id, idx))
}

fn parse_graph_dep_indices(
    dependencies: *const CUgraphNode,
    num_deps: usize,
) -> Result<Vec<usize>, CUresult> {
    let mut deps = Vec::with_capacity(num_deps);
    if num_deps > 0 {
        if dependencies.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let raw_deps = unsafe { std::slice::from_raw_parts(dependencies, num_deps) };
        for &d in raw_deps {
            let low = (d as usize) & 0xFFFF_FFFF;
            let idx = low
                .checked_sub(1)
                .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
            deps.push(idx);
        }
    }
    Ok(deps)
}

pub(crate) fn graph_node_get_dependencies_internal(
    node: CUgraphNode,
    pDependencies: *mut CUgraphNode,
    pNumDependencies: *mut usize,
) -> Result<(), CUresult> {
    if pNumDependencies.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if node.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let raw = node as usize;
    let graph_id = raw >> 32;
    let node_idx = (raw & 0xFFFF_FFFF)
        .checked_sub(1)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    let g = global().lock().expect("global lock");
    let sg = g
        .graphs
        .get(&graph_id)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    if node_idx >= sg.graph.node_count() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let deps: Vec<usize> = sg
        .graph
        .edges()
        .iter()
        .filter_map(|&(from, to)| (to == node_idx).then_some(from))
        .collect();
    if pDependencies.is_null() {
        unsafe {
            *pNumDependencies = deps.len();
        }
        return Ok(());
    }
    let cap = unsafe { *pNumDependencies };
    let n = cap.min(deps.len());
    for (i, &dep_idx) in deps[..n].iter().enumerate() {
        unsafe {
            *pDependencies.add(i) = encode_graph_node_handle(graph_id, dep_idx);
        }
    }
    unsafe {
        *pNumDependencies = deps.len();
    }
    Ok(())
}

pub(crate) fn graph_node_count_for_dot(hGraph: CUgraph) -> Result<usize, CUresult> {
    if hGraph.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let g = global().lock().expect("global lock");
    let sg = g
        .graphs
        .get(&(hGraph as usize))
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    Ok(sg.graph.node_count())
}

pub(crate) fn mem_pool_create_internal(dev: usize) -> Result<CUmemoryPool, CUresult> {
    let rt = get_or_init_runtime()?;
    if dev >= rt.devices().len() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let mut g = global().lock().expect("global lock");
    let id = g.alloc_handle();
    g.mem_pools.insert(
        id,
        StoredMemPool {
            dev,
            release_threshold: 0,
            attrs: HashMap::new(),
        },
    );
    Ok(id as CUmemoryPool)
}

pub(crate) fn mem_pool_destroy_internal(pool: CUmemoryPool) -> Result<(), CUresult> {
    if pool.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let id = pool as usize;
    let mut g = global().lock().expect("global lock");
    if g.mem_pools.remove(&id).is_none() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    g.default_mem_pools.retain(|_, &mut p| p != id);
    g.current_mem_pools.retain(|_, &mut p| p != id);
    Ok(())
}

pub(crate) fn mem_pool_get_or_init_default(dev: usize) -> Result<CUmemoryPool, CUresult> {
    let rt = get_or_init_runtime()?;
    if dev >= rt.devices().len() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let mut g = global().lock().expect("global lock");
    if let Some(&id) = g.default_mem_pools.get(&dev) {
        return Ok(id as CUmemoryPool);
    }
    let id = g.alloc_handle();
    g.mem_pools.insert(
        id,
        StoredMemPool {
            dev,
            release_threshold: 0,
            attrs: HashMap::new(),
        },
    );
    g.default_mem_pools.insert(dev, id);
    g.current_mem_pools.entry(dev).or_insert(id);
    Ok(id as CUmemoryPool)
}

pub(crate) fn device_get_mem_pool_internal(dev: usize) -> Result<CUmemoryPool, CUresult> {
    let _ = mem_pool_get_or_init_default(dev)?;
    let g = global().lock().expect("global lock");
    let id = g
        .current_mem_pools
        .get(&dev)
        .or_else(|| g.default_mem_pools.get(&dev))
        .copied()
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    Ok(id as CUmemoryPool)
}

pub(crate) fn device_set_mem_pool_internal(
    dev: usize,
    pool: CUmemoryPool,
) -> Result<(), CUresult> {
    if pool.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let id = pool as usize;
    let mut g = global().lock().expect("global lock");
    let sp = g
        .mem_pools
        .get(&id)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    if sp.dev != dev {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    g.current_mem_pools.insert(dev, id);
    Ok(())
}

pub(crate) fn mem_pool_set_attr_internal(
    pool: CUmemoryPool,
    attr: c_int,
    val: u64,
) -> Result<(), CUresult> {
    if pool.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let mut g = global().lock().expect("global lock");
    let sp = g
        .mem_pools
        .get_mut(&(pool as usize))
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    if attr == 4 {
        // cudaMemPoolAttrReleaseThreshold
        sp.release_threshold = val;
    }
    sp.attrs.insert(attr, val);
    Ok(())
}

pub(crate) fn mem_pool_get_attr_internal(pool: CUmemoryPool, attr: c_int) -> Result<u64, CUresult> {
    if pool.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    let g = global().lock().expect("global lock");
    let sp = g
        .mem_pools
        .get(&(pool as usize))
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    if let Some(&v) = sp.attrs.get(&attr) {
        return Ok(v);
    }
    if attr == 4 {
        return Ok(sp.release_threshold);
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::{
        cuCtxCreate_v3, cuCtxCreate_v4, cuFuncSetCacheConfig, cuGetExportTable, cuGetProcAddress,
        cuGetProcAddress_v2, cuGraphInstantiate, cuLaunchKernel, cuMemcpyHtoDAsync_v2,
        cuStreamDestroy_v2, cuStreamSynchronize, format_cu_uuid, format_export_table_diagnostic,
        parse_cuda_arch, CUresult, CUuuid,
    };
    use core::ffi::{c_char, c_int, c_void};
    use std::ffi::CString;

    const ISSUE_33_UUID_BYTES: [u8; 16] = [
        0x6b, 0xd5, 0xfb, 0x6c, 0x5b, 0xf4, 0xe7, 0x4a, 0x89, 0x87, 0xd9, 0x39, 0x12, 0xfd, 0x9d,
        0xf9,
    ];

    fn uuid_from_bytes(bytes: [u8; 16]) -> CUuuid {
        CUuuid {
            bytes: bytes.map(|b| b as c_char),
        }
    }

    #[test]
    fn parse_cuda_arch_supports_61_80_89_90() {
        assert_eq!(parse_cuda_arch("61"), (6, 1));
        assert_eq!(parse_cuda_arch("sm_61"), (6, 1));
        assert_eq!(parse_cuda_arch("6.1"), (6, 1));
        assert_eq!(parse_cuda_arch("80"), (8, 0));
        assert_eq!(parse_cuda_arch("sm_80"), (8, 0));
        assert_eq!(parse_cuda_arch("90a"), (9, 0));
        assert_eq!(parse_cuda_arch("89"), (8, 9));
        assert_eq!(parse_cuda_arch("unknown"), (8, 9));
    }

    #[test]
    fn device_get_attribute_supports_cuda12_attribs_117_to_142() {
        assert_eq!(super::cuInit(0), CUresult::CUDA_SUCCESS);
        for attrib in 117..=142 {
            let mut val: c_int = 999;
            assert_eq!(
                super::cuDeviceGetAttribute(&mut val, attrib, 0),
                CUresult::CUDA_SUCCESS,
                "attrib {attrib} failed"
            );
            match attrib {
                122 | 126 => assert_eq!(val, 1, "attrib {attrib}"),
                131 | 134 => assert_eq!(val, -1, "attrib {attrib}"),
                _ => assert_eq!(val, 0, "attrib {attrib}"),
            }
        }
    }

    #[test]
    fn format_cu_uuid_renders_canonical_hyphenated_hex() {
        assert_eq!(
            format_cu_uuid(&uuid_from_bytes(ISSUE_33_UUID_BYTES)),
            "6bd5fb6c-5bf4-e74a-8987-d93912fd9df9"
        );
        assert_eq!(
            format_cu_uuid(&uuid_from_bytes([0; 16])),
            "00000000-0000-0000-0000-000000000000"
        );
    }

    #[test]
    fn cu_get_export_table_null_args_return_invalid_value() {
        let uuid = uuid_from_bytes(ISSUE_33_UUID_BYTES);
        let sentinel = core::ptr::dangling::<c_void>();
        let mut table: *const c_void = sentinel;

        assert_eq!(
            cuGetExportTable(core::ptr::null_mut(), &uuid),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            cuGetExportTable(&mut table, core::ptr::null()),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(table, sentinel);
        assert_eq!(
            cuGetExportTable(core::ptr::null_mut(), core::ptr::null()),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
    }

    #[test]
    fn cu_get_export_table_clears_out_ptr_and_returns_not_found() {
        let uuid = uuid_from_bytes(ISSUE_33_UUID_BYTES);
        let sentinel = core::ptr::dangling::<c_void>();
        let mut table: *const c_void = sentinel;

        assert_eq!(
            cuGetExportTable(&mut table, &uuid),
            CUresult::CUDA_ERROR_NOT_FOUND
        );
        assert!(table.is_null());

        table = sentinel;
        assert_eq!(
            cuGetExportTable(&mut table, &uuid),
            CUresult::CUDA_ERROR_NOT_FOUND
        );
        assert!(table.is_null());
    }

    #[test]
    fn cu_get_proc_address_resolves_cu_get_export_table() {
        let sym = CString::new("cuGetExportTable").unwrap();
        let mut pfn: *mut c_void = core::ptr::null_mut();
        assert_eq!(
            cuGetProcAddress(sym.as_ptr(), &mut pfn, 12040, 0),
            CUresult::CUDA_SUCCESS
        );
        assert!(!pfn.is_null());

        let mut pfn_v2: *mut c_void = core::ptr::null_mut();
        let mut status: c_int = -1;
        assert_eq!(
            cuGetProcAddress_v2(sym.as_ptr(), &mut pfn_v2, 12040, 0, &mut status),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(pfn_v2, pfn);
        assert_eq!(status, 0);

        type GetExportTableFn = extern "C" fn(*mut *const c_void, *const CUuuid) -> CUresult;
        let resolved: GetExportTableFn = unsafe { core::mem::transmute(pfn_v2) };
        let uuid = uuid_from_bytes(ISSUE_33_UUID_BYTES);
        let mut table: *const c_void = core::ptr::dangling::<c_void>();
        assert_eq!(resolved(&mut table, &uuid), CUresult::CUDA_ERROR_NOT_FOUND);
        assert!(table.is_null());
    }

    #[test]
    fn cu_get_proc_address_strips_v2_v3_ptsz_ptds_and_export_table_mentions_ld_preload() {
        for (queried, expected_fn) in [
            ("cuLaunchKernel_ptsz", cuLaunchKernel as *const c_void),
            ("cuLaunchKernel_ptds", cuLaunchKernel as *const c_void),
            ("cuMemcpyHtoDAsync_v2_ptsz", cuMemcpyHtoDAsync_v2 as *const c_void),
            ("cuStreamSynchronize_ptsz", cuStreamSynchronize as *const c_void),
            ("cuStreamDestroy_v3", cuStreamDestroy_v2 as *const c_void),
            ("cuFuncSetCacheConfig_v2", cuFuncSetCacheConfig as *const c_void),
            ("cuGraphInstantiate_v2", cuGraphInstantiate as *const c_void),
            ("cuCtxCreate_v3", cuCtxCreate_v3 as *const c_void),
            ("cuCtxCreate_v4", cuCtxCreate_v4 as *const c_void),
        ] {
            let sym = CString::new(queried).unwrap();
            let mut pfn: *mut c_void = core::ptr::null_mut();
            let mut status: c_int = -1;
            assert_eq!(
                cuGetProcAddress_v2(sym.as_ptr(), &mut pfn, 13000, 0, &mut status),
                CUresult::CUDA_SUCCESS,
                "expected {queried} to resolve"
            );
            assert_eq!(pfn as *const c_void, expected_fn, "{queried}");
            assert_eq!(status, 0);
        }

        let missing = CString::new("cuTotallyNonexistentFutureApi_v3_ptsz").unwrap();
        let mut pfn: *mut c_void = core::ptr::dangling_mut::<c_void>();
        let mut status: c_int = -1;
        assert_eq!(
            cuGetProcAddress_v2(missing.as_ptr(), &mut pfn, 13000, 0, &mut status),
            CUresult::CUDA_ERROR_NOT_FOUND
        );
        assert!(pfn.is_null());
        assert_eq!(status, 1);

        let diag = format_export_table_diagnostic(&uuid_from_bytes(ISSUE_33_UUID_BYTES));
        assert!(diag.contains("6bd5fb6c-5bf4-e74a-8987-d93912fd9df9"), "{diag}");
        assert!(diag.contains("libcudart_static.a"), "{diag}");
        assert!(diag.contains("libcudart.so"), "{diag}");
        assert!(
            diag.contains("LD_PRELOAD=/opt/amda/lib/libcudart.so.12"),
            "{diag}"
        );
    }

    #[test]
    fn issue230_green_ctx_sgl_kernel_workflow_and_abi_layout() {
        use super::*;
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(core::mem::size_of::<CUdevResource>(), 144);
        assert_eq!(core::mem::offset_of!(CUdevResource, sm), 96);
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);

        let mut dev: CUdevice = -1;
        assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);

        let mut base_res = CUdevResource::default();
        assert_eq!(
            cuDeviceGetDevResource(dev, &mut base_res, CU_DEV_RESOURCE_TYPE_SM),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(base_res.type_, CU_DEV_RESOURCE_TYPE_SM);
        assert!(base_res.sm.smCount >= 2);

        let total_sms = base_res.sm.smCount;
        let req_count = (total_sms / 2).max(1);
        let mut groups = [CUdevResource::default(); 2];
        let mut nb_groups: c_uint = 2;
        let mut remaining = CUdevResource::default();
        assert_eq!(
            cuDevSmResourceSplitByCount(
                groups.as_mut_ptr(),
                &mut nb_groups,
                &base_res,
                &mut remaining,
                0,
                req_count,
            ),
            CUresult::CUDA_SUCCESS
        );
        assert!(nb_groups >= 1);
        assert_eq!(groups[0].sm.smCount, req_count);

        let mut desc: CUdevResourceDesc = core::ptr::null_mut();
        assert_eq!(
            cuDevResourceGenerateDesc(&mut desc, groups.as_mut_ptr(), 1),
            CUresult::CUDA_SUCCESS
        );
        assert!(!desc.is_null());

        let mut gctx: CUgreenCtx = core::ptr::null_mut();
        assert_eq!(
            cuGreenCtxCreate(&mut gctx, desc, dev, crate::CU_GREEN_CTX_DEFAULT_STREAM),
            CUresult::CUDA_SUCCESS
        );
        assert!(!gctx.is_null());

        let mut queried = CUdevResource::default();
        assert_eq!(
            cuGreenCtxGetDevResource(gctx, &mut queried, CU_DEV_RESOURCE_TYPE_SM),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(queried.sm.smCount, req_count);

        let mut primary_like: CUcontext = core::ptr::null_mut();
        assert_eq!(cuCtxFromGreenCtx(&mut primary_like, gctx), CUresult::CUDA_SUCCESS);
        assert!(!primary_like.is_null());

        // sgl_kernel probes cuGreenCtxStreamCreate via cuGetProcAddress_v2
        let sym = CString::new("cuGreenCtxStreamCreate").unwrap();
        let mut pfn: *mut c_void = core::ptr::null_mut();
        let mut sym_status: c_int = -1;
        assert_eq!(
            cuGetProcAddress_v2(sym.as_ptr(), &mut pfn, 12050, 0, &mut sym_status),
            CUresult::CUDA_SUCCESS
        );
        assert!(!pfn.is_null());
        assert_eq!(sym_status, 0);
        type GreenStreamCreateFn =
            extern "C" fn(*mut CUstream, CUgreenCtx, c_uint, c_int) -> CUresult;
        let create_stream_fn: GreenStreamCreateFn = unsafe { core::mem::transmute(pfn) };
        let mut stream: CUstream = core::ptr::null_mut();
        assert_eq!(
            create_stream_fn(&mut stream, gctx, 1, 0),
            CUresult::CUDA_SUCCESS
        );
        assert!(!stream.is_null());

        assert_eq!(cuCtxSetCurrent(primary_like), CUresult::CUDA_SUCCESS);
        let mut ev: CUevent = core::ptr::null_mut();
        assert_eq!(cuEventCreate(&mut ev, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuGreenCtxRecordEvent(gctx, ev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuGreenCtxWaitEvent(gctx, ev), CUresult::CUDA_SUCCESS);

        assert_eq!(cuEventDestroy_v2(ev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamDestroy_v2(stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuGreenCtxDestroy(gctx), CUresult::CUDA_SUCCESS);
    }

    #[test]
    fn issue238_driver_managed_prefetch_and_advise_validate_and_resolve() {
        use super::*;
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
        let mut dev: CUdevice = 0;
        assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
        let mut ctx: CUcontext = core::ptr::null_mut();
        assert_eq!(cuDevicePrimaryCtxRetain(&mut ctx, dev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxSetCurrent(ctx), CUresult::CUDA_SUCCESS);

        for (sym, expected) in [
            ("cuMemPrefetchAsync", cuMemPrefetchAsync as *const c_void),
            ("cuMemPrefetchAsync_ptsz", cuMemPrefetchAsync as *const c_void),
            ("cuMemPrefetchAsync_v2", cuMemPrefetchAsync_v2 as *const c_void),
            ("cuMemPrefetchAsync_v2_ptsz", cuMemPrefetchAsync_v2 as *const c_void),
            ("cuMemAdvise", cuMemAdvise as *const c_void),
            ("cuMemAdvise_v2", cuMemAdvise_v2 as *const c_void),
        ] {
            let cs = CString::new(sym).unwrap();
            let mut pfn: *mut c_void = core::ptr::null_mut();
            let mut status: c_int = -1;
            assert_eq!(
                cuGetProcAddress_v2(cs.as_ptr(), &mut pfn, 12080, 0, &mut status),
                CUresult::CUDA_SUCCESS,
                "failed to resolve {sym}"
            );
            assert_eq!(pfn as *const c_void, expected, "wrong target for {sym}");
            assert_eq!(status, 0);
        }

        let mut dptr: CUdeviceptr = 0;
        assert_eq!(cuMemAllocManaged(&mut dptr, 4096, 1), CUresult::CUDA_SUCCESS);
        assert_ne!(dptr, 0);

        let mut host_ptr: *mut c_void = core::ptr::null_mut();
        assert_eq!(cuMemHostAlloc(&mut host_ptr, 64, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuMemsetD32Async(host_ptr as CUdeviceptr, 0, 2, core::ptr::null_mut()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuMemFreeHost(host_ptr), CUresult::CUDA_SUCCESS);

        let mut stream: CUstream = core::ptr::null_mut();
        assert_eq!(cuStreamCreate(&mut stream, 0), CUresult::CUDA_SUCCESS);

        // Zero count succeeds even with null pointer; non-zero count rejects null pointer.
        assert_eq!(cuMemPrefetchAsync(0, 0, dev, core::ptr::null_mut()), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuMemPrefetchAsync(0, 64, dev, core::ptr::null_mut()),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        // Valid GPU ordinal and CPU (-1) succeed on default and explicit streams.
        assert_eq!(cuMemPrefetchAsync(dptr, 4096, dev, stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemPrefetchAsync(dptr, 4096, -1, core::ptr::null_mut()), CUresult::CUDA_SUCCESS);
        // Invalid device ordinal and bogus stream handle fail cleanly.
        assert_eq!(
            cuMemPrefetchAsync(dptr, 4096, 99, core::ptr::null_mut()),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            cuMemPrefetchAsync(dptr, 4096, -2, core::ptr::null_mut()),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            cuMemPrefetchAsync(dptr, 4096, dev, 0xDEAD_BEEFusize as CUstream),
            CUresult::CUDA_ERROR_INVALID_HANDLE
        );

        // v2 location variants (DEVICE, HOST, HOST_NUMA)
        let loc_dev = CUmemLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: dev,
        };
        let loc_host = CUmemLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST,
            id: 0,
        };
        let loc_numa = CUmemLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST_NUMA,
            id: 0,
        };
        let loc_bad = CUmemLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: 99,
        };
        assert_eq!(cuMemPrefetchAsync_v2(dptr, 4096, loc_dev, 0, stream), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuMemPrefetchAsync_v2(dptr, 4096, loc_host, 0, core::ptr::null_mut()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuMemPrefetchAsync_v2(dptr, 4096, loc_numa, 0, core::ptr::null_mut()),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuMemPrefetchAsync_v2(dptr, 4096, loc_dev, 1, stream),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            cuMemPrefetchAsync_v2(dptr, 4096, loc_bad, 0, stream),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );

        // cuMemAdvise / cuMemAdvise_v2 (advice 1..=6)
        for adv in 1..=6 {
            assert_eq!(cuMemAdvise(dptr, 4096, adv, dev), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAdvise(dptr, 4096, adv, -1), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAdvise_v2(dptr, 4096, adv, loc_dev), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAdvise_v2(dptr, 4096, adv, loc_numa), CUresult::CUDA_SUCCESS);
        }
        assert_eq!(cuMemAdvise(0, 0, 1, dev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemAdvise(0, 64, 1, dev), CUresult::CUDA_ERROR_INVALID_VALUE);
        assert_eq!(cuMemAdvise(dptr, 64, 0, dev), CUresult::CUDA_ERROR_INVALID_VALUE);
        assert_eq!(cuMemAdvise(dptr, 64, 7, dev), CUresult::CUDA_ERROR_INVALID_VALUE);
        assert_eq!(cuMemAdvise_v2(dptr, 64, 7, loc_dev), CUresult::CUDA_ERROR_INVALID_VALUE);

        assert_eq!(cuStreamDestroy_v2(stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(dptr), CUresult::CUDA_SUCCESS);
        assert_eq!(cuDevicePrimaryCtxRelease_v2(dev), CUresult::CUDA_SUCCESS);
    }
}

#[cfg(test)]
mod pci_identity_tests {
    use super::*;
    use amda_hal::kfd::{device_info_from_kfd, parse_kfd_topology_properties};

    fn gpu(index: usize, location: u32, id: u64) -> DeviceInfo {
        let props = parse_kfd_topology_properties(&format!(
            "simd_count 128\ngfx_target_version 120001\ndomain 42\nlocation_id {location}\nunique_id {id}\n"
        )).unwrap();
        device_info_from_kfd(index, &props).unwrap()
    }

    #[test]
    fn identity_survives_reordering_and_hiding_a_peer() {
        let mut first = gpu(0, 0xc31a, 0xa123456789abcdef);
        let mut second = gpu(1, 0xa300, 15);
        let uuid = device_uuid(&first);
        assert_eq!(uuid, *b"a123456789abcdef");
        assert_eq!(device_uuid(&second), *b"000000000000000f");
        first.index = 1;
        second.index = 0;
        let visible = [second, first];
        assert_eq!(device_uuid(&visible[1]), uuid);
        assert_eq!(parse_pci_bus_id_ordinal("002A:C3:03.2", &visible), Some(1));
        assert_eq!(parse_pci_bus_id_ordinal("002a:a3:00", &visible), Some(0));
        for hidden in ["002a:c3:03.2", "0000:00:00.0", "002a:a3:00.1", "bad"] {
            assert_eq!(parse_pci_bus_id_ordinal(hidden, &visible[..1]), None);
        }
    }

    #[test]
    fn zero_unique_id_falls_back_to_physical_location() {
        let a = gpu(0, 0xc300, 0);
        assert_eq!(device_uuid(&a), device_uuid(&gpu(1, 0xc300, 0)));
        assert_ne!(device_uuid(&a), device_uuid(&gpu(0, 0xa300, 0)));
    }

    #[test]
    fn shared_memory_optin_bytes_respects_matrix_core_and_env_override() {
        let make_dev = |gfx_ver: u32, lds_kb: u32| {
            let props = parse_kfd_topology_properties(&format!(
                "simd_count 256\ngfx_target_version {gfx_ver}\nlds_size_in_kb {lds_kb}\n"
            ))
            .unwrap();
            device_info_from_kfd(0, &props).unwrap()
        };
        let gfx942 = make_dev(90402, 64);
        let gfx950 = make_dev(90500, 160);
        let gfx1030 = make_dev(100300, 64);

        let prev = std::env::var_os("AMDA_ALLOW_LDS_SPILL");
        std::env::remove_var("AMDA_ALLOW_LDS_SPILL");
        assert_eq!(shared_memory_optin_bytes(&gfx942), 101_376);
        assert_eq!(shared_memory_optin_bytes(&gfx950), 163_840);
        assert_eq!(shared_memory_optin_bytes(&gfx1030), 65_536);

        std::env::set_var("AMDA_ALLOW_LDS_SPILL", "0");
        assert_eq!(shared_memory_optin_bytes(&gfx942), 65_536);
        assert_eq!(shared_memory_optin_bytes(&gfx950), 163_840);
        assert_eq!(shared_memory_optin_bytes(&gfx1030), 65_536);

        std::env::set_var("AMDA_ALLOW_LDS_SPILL", "1");
        assert_eq!(shared_memory_optin_bytes(&gfx1030), 101_376);

        match prev {
            Some(v) => std::env::set_var("AMDA_ALLOW_LDS_SPILL", v),
            None => std::env::remove_var("AMDA_ALLOW_LDS_SPILL"),
        }
    }

    #[test]
    fn amda_device_amd_props_and_sized_module_load_and_num_regs() {
        let mut props = AmdaAmdDeviceProps {
            max_shared_mem: 0,
            max_num_regs: 0,
            multiprocessor_count: 0,
            sm_clock_rate: 0,
            mem_clock_rate: 0,
            mem_bus_width: 0,
            warp_size: 0,
            max_threads_per_sm: 0,
            cooperative_launch: 0,
            arch: [0; 64],
        };
        assert_eq!(amda_get_device_amd_props(0, std::ptr::null_mut()), CUresult::CUDA_ERROR_INVALID_VALUE);
        assert_eq!(amda_get_device_amd_props(-1, &mut props), CUresult::CUDA_ERROR_INVALID_VALUE);
        assert_eq!(amda_get_device_amd_props(0, &mut props), CUresult::CUDA_SUCCESS);
        let arch = unsafe { CStr::from_ptr(props.arch.as_ptr()).to_str().unwrap() };
        assert!(arch.starts_with("gfx"), "expected gfx* arch, got {arch}");
        assert!(props.warp_size == 32 || props.warp_size == 64);
        assert!(props.max_shared_mem >= 65_536);
        assert!(props.multiprocessor_count > 0);
        assert_eq!(props.cooperative_launch, 1);

        let mut hmod: CUmodule = std::ptr::null_mut();
        assert_eq!(
            amda_module_load_data_sized(&mut hmod, std::ptr::null(), 16),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            amda_module_load_data_sized(&mut hmod, b"x".as_ptr() as *const c_void, 0),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );

        let _ = ensure_initialized_and_context(0).expect("ctx");
        let ptx = b".version 8.0\n.target sm_80\n.address_size 64\n\
            .visible .entry m15_sized_k(.param .u64 p) { ret; }\n";
        assert_eq!(
            amda_module_load_data_sized(&mut hmod, ptx.as_ptr() as *const c_void, ptx.len()),
            CUresult::CUDA_SUCCESS
        );
        let mut hfunc: CUfunction = std::ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut hfunc, hmod, c"m15_sized_k".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        let mut regs: c_int = 0;
        assert_eq!(
            cuFuncGetAttribute(&mut regs, CU_FUNC_ATTRIBUTE_NUM_REGS, hfunc),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(regs, 32);
        assert_eq!(cuModuleUnload(hmod), CUresult::CUDA_SUCCESS);
    }

    extern "C" fn test_host_cb(data: *mut c_void) {
        if !data.is_null() {
            unsafe {
                *(data as *mut usize) += 1;
            }
        }
    }

    extern "C" fn test_user_obj_dtor(data: *mut c_void) {
        if !data.is_null() {
            unsafe {
                *(data as *mut usize) += 10;
            }
        }
    }

    #[test]
    fn cu_driver_exports_all_cuda_core_cu13_symbols_and_round_trips() {
        for sym_name in [
            "cuArray3DCreate",
            "cuArray3DCreate_v2",
            "cuArrayDestroy",
            "cuDeviceGetMemPool",
            "cuGraphChildGraphNodeGetGraph",
            "cuGraphInstantiateWithParams",
            "cuGraphNodeFindInClone",
            "cuGraphNodeSetParams",
            "cuGraphReleaseUserObject",
            "cuGraphRetainUserObject",
            "cuGraphicsUnmapResources",
            "cuGraphicsUnregisterResource",
            "cuLaunchHostFunc",
            "cuMemAllocFromPoolAsync",
            "cuMemPoolCreate",
            "cuMemPoolDestroy",
            "cuMemPoolImportFromShareableHandle",
            "cuMemPoolImportPointer",
            "cuMemPoolSetAccess",
            "cuMipmappedArrayCreate",
            "cuMipmappedArrayDestroy",
            "cuMipmappedArrayGetLevel",
            "cuSurfObjectCreate",
            "cuSurfObjectDestroy",
            "cuTexObjectCreate",
            "cuTexObjectDestroy",
            "cuThreadExchangeStreamCaptureMode",
            "cuUserObjectCreate",
            "cuUserObjectRelease",
        ] {
            let sym = std::ffi::CString::new(sym_name).unwrap();
            let mut pfn: *mut c_void = core::ptr::null_mut();
            let mut status: c_int = -1;
            assert_eq!(
                cuGetProcAddress_v2(sym.as_ptr(), &mut pfn, 13000, 0, &mut status),
                CUresult::CUDA_SUCCESS,
                "expected {sym_name} to resolve"
            );
            assert!(!pfn.is_null(), "{sym_name} resolved to null");
            assert_eq!(status, 0);
        }

        let _ = ensure_initialized_and_context(0).expect("ctx");

        // MemPool lifecycle
        let mut def_pool: CUmemoryPool = core::ptr::null_mut();
        assert_eq!(cuDeviceGetMemPool(&mut def_pool, 0), CUresult::CUDA_SUCCESS);
        assert!(!def_pool.is_null());
        let props = crate::types::CudaMemPoolProps {
            allocType: crate::types::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
            handleTypes: crate::types::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE,
            location: crate::types::CUmemLocation {
                type_: crate::types::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                id: 0,
            },
            win32SecurityAttributes: core::ptr::null_mut(),
            maxSize: 0,
            reserved: [0; 56],
        };
        let mut pool: CUmemoryPool = core::ptr::null_mut();
        assert_eq!(cuMemPoolCreate(&mut pool, &props), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuMemPoolSetAccess(pool, core::ptr::null(), 0),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuMemPoolDestroy(pool), CUresult::CUDA_SUCCESS);

        // UserObject lifecycle
        let mut dtor_count: usize = 0;
        let mut uo: *mut c_void = core::ptr::null_mut();
        assert_eq!(
            cuUserObjectCreate(
                &mut uo,
                (&mut dtor_count as *mut usize).cast::<c_void>(),
                Some(test_user_obj_dtor),
                1,
                0,
            ),
            CUresult::CUDA_SUCCESS
        );
        let mut graph: CUgraph = core::ptr::null_mut();
        assert_eq!(cuGraphCreate(&mut graph, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuGraphRetainUserObject(graph, uo, 1, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuUserObjectRelease(uo, 1), CUresult::CUDA_SUCCESS);
        assert_eq!(dtor_count, 0);
        assert_eq!(cuGraphReleaseUserObject(graph, uo, 1), CUresult::CUDA_SUCCESS);
        assert_eq!(dtor_count, 10);

        // Thread stream capture mode exchange
        let mut mode = crate::types::CudaStreamCaptureMode::cudaStreamCaptureModeRelaxed;
        assert_eq!(
            cuThreadExchangeStreamCaptureMode(&mut mode),
            CUresult::CUDA_SUCCESS
        );
        let prev = mode;
        assert_eq!(
            cuThreadExchangeStreamCaptureMode(&mut mode),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(mode, crate::types::CudaStreamCaptureMode::cudaStreamCaptureModeRelaxed);
        let mut restore = prev;
        let _ = cuThreadExchangeStreamCaptureMode(&mut restore);

        // Launch host func
        let mut cb_count: usize = 0;
        assert_eq!(
            cuLaunchHostFunc(
                core::ptr::null_mut(),
                Some(test_host_cb),
                (&mut cb_count as *mut usize).cast::<c_void>(),
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cb_count, 1);

        // GraphNodeSetParams (kernel node)
        let mut hmod: CUmodule = core::ptr::null_mut();
        let ptx = b".version 8.0\n.target sm_80\n.address_size 64\n\
            .visible .entry m16_gnode(.param .u64 p) { ret; }\n";
        assert_eq!(
            amda_module_load_data_sized(&mut hmod, ptx.as_ptr() as *const c_void, ptx.len()),
            CUresult::CUDA_SUCCESS
        );
        let mut hfunc: CUfunction = core::ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut hfunc, hmod, c"m16_gnode".as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        let mut arg0: u64 = 0;
        let mut kparams = [(&mut arg0 as *mut u64).cast::<c_void>()];
        let kp = CudaKernelNodeParams {
            func: hfunc,
            grid_dim_x: 1,
            grid_dim_y: 1,
            grid_dim_z: 1,
            block_dim_x: 32,
            block_dim_y: 1,
            block_dim_z: 1,
            shared_mem_bytes: 0,
            kernel_params: kparams.as_mut_ptr(),
            extra: core::ptr::null_mut(),
        };
        let mut node: CUgraphNode = core::ptr::null_mut();
        assert_eq!(
            cuGraphAddKernelNode(&mut node, graph, core::ptr::null(), 0, &kp),
            CUresult::CUDA_SUCCESS
        );
        #[repr(C)]
        struct TestGraphNodeParams {
            node_type: c_int,
            reserved0: [c_int; 3],
            kernel: CudaKernelNodeParams,
        }
        let mut kp2 = kp;
        kp2.grid_dim_x = 2;
        let gnp = TestGraphNodeParams {
            node_type: 0,
            reserved0: [0; 3],
            kernel: kp2,
        };
        assert_eq!(
            cuGraphNodeSetParams(node, (&gnp as *const TestGraphNodeParams).cast::<c_void>()),
            CUresult::CUDA_SUCCESS
        );
        let mut bad_gnp = gnp;
        bad_gnp.node_type = 1;
        assert_eq!(
            cuGraphNodeSetParams(node, (&bad_gnp as *const TestGraphNodeParams).cast::<c_void>()),
            CUresult::CUDA_ERROR_NOT_SUPPORTED
        );
        assert_eq!(cuGraphDestroy(graph), CUresult::CUDA_SUCCESS);
        assert_eq!(cuModuleUnload(hmod), CUresult::CUDA_SUCCESS);
    }

    #[test]
    fn fork_join_multi_stream_graph_capture_propagates_id_and_records_aux_ops() {
        use super::*;
        use crate::types::{CUstreamCaptureMode, CUstreamCaptureStatus};
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = ensure_initialized_and_context(0).expect("ctx");

        let mut main_stream: CUstream = core::ptr::null_mut();
        let mut aux_stream: CUstream = core::ptr::null_mut();
        assert_eq!(cuStreamCreate(&mut main_stream, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamCreate(&mut aux_stream, 0), CUresult::CUDA_SUCCESS);
        let mut start_ev: CUevent = core::ptr::null_mut();
        let mut done_ev: CUevent = core::ptr::null_mut();
        assert_eq!(cuEventCreate(&mut start_ev, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuEventCreate(&mut done_ev, 0), CUresult::CUDA_SUCCESS);

        let mut buf: CUdeviceptr = 0;
        assert_eq!(cuMemAlloc_v2(&mut buf, 64), CUresult::CUDA_SUCCESS);
        let zeros = [0u8; 64];
        assert_eq!(
            cuMemcpyHtoD_v2(buf, zeros.as_ptr().cast(), 64),
            CUresult::CUDA_SUCCESS
        );

        // Capture #1: fork from main -> aux, memset on aux, join aux -> main.
        assert_eq!(
            cuStreamBeginCapture_v2(
                main_stream,
                CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED
            ),
            CUresult::CUDA_SUCCESS
        );
        let (main_st, main_id1, _) = stream_capture_info_internal(main_stream).unwrap();
        assert_eq!(main_st, 1);
        assert_eq!(cuEventRecord(start_ev, main_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamWaitEvent(aux_stream, start_ev, 0), CUresult::CUDA_SUCCESS);

        let (aux_st, aux_id1, _) = stream_capture_info_internal(aux_stream).unwrap();
        assert_eq!(aux_st, 1);
        assert_eq!(aux_id1, main_id1);

        assert_eq!(
            cuMemsetD8Async(buf, 0x5A, 64, aux_stream),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuEventRecord(done_ev, aux_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamWaitEvent(main_stream, done_ev, 0), CUresult::CUDA_SUCCESS);

        // Verify the memset was captured rather than executed eagerly.
        let mut host = [0u8; 64];
        assert_eq!(
            cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), buf, 64),
            CUresult::CUDA_SUCCESS
        );
        assert!(host.iter().all(|&b| b == 0));

        let mut graph: CUgraph = core::ptr::null_mut();
        assert_eq!(cuStreamEndCapture(main_stream, &mut graph), CUresult::CUDA_SUCCESS);
        assert!(!graph.is_null());

        let mut m_status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE;
        let mut a_status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE;
        assert_eq!(cuStreamIsCapturing(main_stream, &mut m_status), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamIsCapturing(aux_stream, &mut a_status), CUresult::CUDA_SUCCESS);
        assert_eq!(m_status, CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE);
        assert_eq!(a_status, CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE);

        let mut exec: CUgraphExec = core::ptr::null_mut();
        assert_eq!(
            cuGraphInstantiateWithFlags(&mut exec, graph, 0),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuGraphLaunch(exec, main_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamSynchronize(main_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), buf, 64),
            CUresult::CUDA_SUCCESS
        );
        assert!(host.iter().all(|&b| b == 0x5A));

        // Capture #2 reusing the same event & aux stream gets a distinct capture_id.
        assert_eq!(
            cuStreamBeginCapture_v2(
                main_stream,
                CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED
            ),
            CUresult::CUDA_SUCCESS
        );
        let (main_st2, main_id2, _) = stream_capture_info_internal(main_stream).unwrap();
        assert_eq!(main_st2, 1);
        assert_ne!(main_id2, main_id1);
        assert_eq!(cuEventRecord(start_ev, main_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamWaitEvent(aux_stream, start_ev, 0), CUresult::CUDA_SUCCESS);
        let (aux_st2, aux_id2, _) = stream_capture_info_internal(aux_stream).unwrap();
        assert_eq!(aux_st2, 1);
        assert_eq!(aux_id2, main_id2);
        assert_eq!(cuEventRecord(done_ev, aux_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamWaitEvent(main_stream, done_ev, 0), CUresult::CUDA_SUCCESS);
        let mut graph2: CUgraph = core::ptr::null_mut();
        assert_eq!(cuStreamEndCapture(main_stream, &mut graph2), CUresult::CUDA_SUCCESS);

        assert_eq!(cuGraphExecDestroy(exec), CUresult::CUDA_SUCCESS);
        assert_eq!(cuGraphDestroy(graph), CUresult::CUDA_SUCCESS);
        assert_eq!(cuGraphDestroy(graph2), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(buf), CUresult::CUDA_SUCCESS);
        assert_eq!(cuEventDestroy_v2(done_ev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuEventDestroy_v2(start_ev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamDestroy_v2(aux_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamDestroy_v2(main_stream), CUresult::CUDA_SUCCESS);
    }

    #[test]
    fn stream_capture_fork_join_preserves_parallel_dag_edges() {
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
        let mut dev: CUdevice = 0;
        assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
        let mut ctx: CUcontext = core::ptr::null_mut();
        assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), CUresult::CUDA_SUCCESS);

        let mut main_stream: CUstream = core::ptr::null_mut();
        let mut aux_stream: CUstream = core::ptr::null_mut();
        assert_eq!(cuStreamCreate(&mut main_stream, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamCreate(&mut aux_stream, 0), CUresult::CUDA_SUCCESS);

        let mut start_ev: CUevent = core::ptr::null_mut();
        let mut done_ev: CUevent = core::ptr::null_mut();
        assert_eq!(cuEventCreate(&mut start_ev, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(cuEventCreate(&mut done_ev, 0), CUresult::CUDA_SUCCESS);

        let mut buf: CUdeviceptr = 0;
        assert_eq!(cuMemAlloc_v2(&mut buf, 256), CUresult::CUDA_SUCCESS);

        assert_eq!(
            cuStreamBeginCapture_v2(
                main_stream,
                crate::types::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED
            ),
            CUresult::CUDA_SUCCESS
        );
        // node 0 (F) on main
        assert_eq!(cuMemsetD8Async(buf, 1, 16, main_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuEventRecord(start_ev, main_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamWaitEvent(aux_stream, start_ev, 0), CUresult::CUDA_SUCCESS);
        // nodes 1 (A0), 2 (A1) on aux
        assert_eq!(cuMemsetD8Async(buf + 32, 2, 16, aux_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemsetD8Async(buf + 64, 3, 16, aux_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuEventRecord(done_ev, aux_stream), CUresult::CUDA_SUCCESS);
        // nodes 3 (B0), 4 (B1) on main
        assert_eq!(cuMemsetD8Async(buf + 96, 4, 16, main_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemsetD8Async(buf + 128, 5, 16, main_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamWaitEvent(main_stream, done_ev, 0), CUresult::CUDA_SUCCESS);
        // node 5 (J) on main
        assert_eq!(cuMemsetD8Async(buf + 160, 6, 16, main_stream), CUresult::CUDA_SUCCESS);

        let mut graph_h: CUgraph = core::ptr::null_mut();
        assert_eq!(cuStreamEndCapture(main_stream, &mut graph_h), CUresult::CUDA_SUCCESS);
        let (edges, lanes) = {
            let g = global().lock().expect("global lock");
            let cap_g = &g
                .graphs
                .get(&(graph_h as usize))
                .expect("captured graph")
                .graph;
            let edges = cap_g.edges().to_vec();
            let lanes: Vec<u8> = (0..cap_g.node_count()).map(|i| cap_g.node_lane(i)).collect();
            (edges, lanes)
        };
        assert_eq!(lanes, vec![0, 1, 1, 0, 0, 0]);
        for expected in [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (2, 5)] {
            assert!(
                edges.contains(&expected),
                "missing expected fork-join edge {expected:?} in {edges:?}"
            );
        }
        assert!(
            !edges.contains(&(2, 3)),
            "aux branch must not serialize into main branch: {edges:?}"
        );

        assert_eq!(cuGraphDestroy(graph_h), CUresult::CUDA_SUCCESS);
        assert_eq!(cuMemFree_v2(buf), CUresult::CUDA_SUCCESS);
        assert_eq!(cuEventDestroy_v2(done_ev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuEventDestroy_v2(start_ev), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamDestroy_v2(aux_stream), CUresult::CUDA_SUCCESS);
        assert_eq!(cuStreamDestroy_v2(main_stream), CUresult::CUDA_SUCCESS);
    }
}

fn decode_graph_node_handle(node: CUgraphNode) -> Result<(usize, usize), CUresult> {
    let raw = node as usize;
    let graph_id = raw >> 32;
    let node_idx = (raw & 0xFFFF_FFFF)
        .checked_sub(1)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    Ok((graph_id, node_idx))
}

#[no_mangle]
pub extern "C" fn cuGraphNodeSetParams(
    hNode: CUgraphNode,
    nodeParams: *const c_void,
) -> CUresult {
    ffi_try(|| {
        if hNode.is_null() || nodeParams.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let node_type = unsafe { *(nodeParams as *const c_int) };
        if node_type != 0 {
            // Only CU_GRAPH_NODE_TYPE_KERNEL (0) is mutable in place today.
            return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
        }
        let (graph_id_low, node_idx) = decode_graph_node_handle(hNode)?;
        let params = unsafe {
            &*((nodeParams as *const u8).add(16) as *const CudaKernelNodeParams)
        };
        if params.func.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let mut g = global().lock().expect("global lock");
        let (ctx_id, func) = g
            .functions
            .get(&(params.func as usize))
            .map(|sf| (sf.ctx_id, sf.func.clone()))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let ctx = g
            .contexts
            .get(&ctx_id)
            .cloned()
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)?;
        let kernarg_bytes =
            unsafe { extract_packed_kernargs(&func.metadata, params.kernel_params, params.extra)? };
        let (func, shared_mem, kernarg_bytes) =
            graph_kernel(&ctx, func, params.shared_mem_bytes, kernarg_bytes)?;
        let matched_graph_id = g
            .graphs
            .keys()
            .copied()
            .find(|&id| (id & 0xFFFF_FFFF) == graph_id_low)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        let sg = g
            .graphs
            .get_mut(&matched_graph_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        Arc::make_mut(&mut sg.graph)
            .set_kernel_node_params(
                node_idx,
                &func,
                [params.grid_dim_x, params.grid_dim_y, params.grid_dim_z],
                [params.block_dim_x, params.block_dim_y, params.block_dim_z],
                shared_mem,
                kernarg_bytes,
            )
            .map_err(map_runtime_err)
    })
}

#[no_mangle]
pub extern "C" fn cuGraphInstantiateWithParams(
    phGraphExec: *mut CUgraphExec,
    hGraph: CUgraph,
    instantiateParams: *const c_void,
) -> CUresult {
    if phGraphExec.is_null() || hGraph.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let flags = if instantiateParams.is_null() {
        0u64
    } else {
        unsafe { *(instantiateParams as *const u64) }
    };
    cuGraphInstantiate(phGraphExec, hGraph, flags)
}

#[no_mangle]
pub extern "C" fn cuDeviceGetMemPool(pool: *mut CUmemoryPool, dev: CUdevice) -> CUresult {
    ffi_try(|| {
        if pool.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if dev < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let p = device_get_mem_pool_internal(dev as usize)?;
        unsafe {
            *pool = p;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemPoolCreate(
    pool: *mut CUmemoryPool,
    poolProps: *const crate::types::CudaMemPoolProps,
) -> CUresult {
    ffi_try(|| {
        if pool.is_null() || poolProps.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let props = unsafe { &*poolProps };
        if props.location.id < 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let p = mem_pool_create_internal(props.location.id as usize)?;
        unsafe {
            *pool = p;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemPoolDestroy(pool: CUmemoryPool) -> CUresult {
    ffi_try(|| mem_pool_destroy_internal(pool))
}

#[no_mangle]
pub extern "C" fn cuMemPoolSetAccess(
    pool: CUmemoryPool,
    _map: *const crate::types::CUmemAccessDesc,
    _count: usize,
) -> CUresult {
    ffi_try(|| {
        if pool.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let g = global().lock().expect("global lock");
        if !g.mem_pools.contains_key(&(pool as usize)) {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuMemAllocFromPoolAsync(
    dptr: *mut CUdeviceptr,
    bytesize: usize,
    pool: CUmemoryPool,
    hStream: CUstream,
) -> CUresult {
    ffi_try(|| {
        if pool.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        {
            let g = global().lock().expect("global lock");
            if !g.mem_pools.contains_key(&(pool as usize)) {
                return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
            }
        }
        match cuMemAllocAsync(dptr, bytesize, hStream) {
            CUresult::CUDA_SUCCESS => Ok(()),
            err => Err(err),
        }
    })
}

#[no_mangle]
pub extern "C" fn cuMemPoolImportFromShareableHandle(
    pool_out: *mut CUmemoryPool,
    handle: *mut c_void,
    _handleType: c_int,
    _flags: c_uint,
) -> CUresult {
    if pool_out.is_null() || handle.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuMemPoolImportPointer(
    shareData_out: *mut CUdeviceptr,
    pool: CUmemoryPool,
    shareData: *mut c_void,
) -> CUresult {
    if shareData_out.is_null() || pool.is_null() || shareData.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuLaunchHostFunc(
    hStream: CUstream,
    fn_cb: Option<extern "C" fn(*mut c_void)>,
    userData: *mut c_void,
) -> CUresult {
    ffi_try(|| {
        let cb = fn_cb.ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        let sync_rc = if hStream.is_null() {
            cuCtxSynchronize()
        } else {
            cuStreamSynchronize(hStream)
        };
        if sync_rc != CUresult::CUDA_SUCCESS {
            return Err(sync_rc);
        }
        cb(userData);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuThreadExchangeStreamCaptureMode(
    mode: *mut crate::types::CudaStreamCaptureMode,
) -> CUresult {
    ffi_try(|| {
        if mode.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let next = unsafe { *mode };
        match crate::runtime::exchange_stream_capture_mode_internal(next) {
            Ok(prev) => {
                unsafe {
                    *mode = prev;
                }
                Ok(())
            }
            Err(crate::types::CudaErrorT::CudaErrorInvalidValue) => {
                Err(CUresult::CUDA_ERROR_INVALID_VALUE)
            }
            Err(_) => Err(CUresult::CUDA_ERROR_UNKNOWN),
        }
    })
}

#[no_mangle]
pub extern "C" fn cuUserObjectCreate(
    object_out: *mut *mut c_void,
    ptr: *mut c_void,
    destroy: Option<extern "C" fn(*mut c_void)>,
    initialRefcount: c_uint,
    _flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if object_out.is_null() || initialRefcount == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        let id = g.alloc_handle();
        g.user_objects.insert(
            id,
            StoredUserObject {
                ptr: ptr as usize,
                destroy,
                refcount: initialRefcount as usize,
            },
        );
        unsafe {
            *object_out = id as *mut c_void;
        }
        Ok(())
    })
}

fn release_user_object_internal(object: *mut c_void, count: c_uint) -> Result<(), CUresult> {
    if object.is_null() || count == 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let id = object as usize;
    let dtor = {
        let mut g = global().lock().expect("global lock");
        let uo = g
            .user_objects
            .get_mut(&id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        uo.refcount = uo.refcount.saturating_sub(count as usize);
        if uo.refcount == 0 {
            let removed = g.user_objects.remove(&id);
            removed.and_then(|r| r.destroy.map(|f| (f, r.ptr as *mut c_void)))
        } else {
            None
        }
    };
    if let Some((f, p)) = dtor {
        f(p);
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn cuUserObjectRelease(object: *mut c_void, count: c_uint) -> CUresult {
    ffi_try(|| release_user_object_internal(object, count))
}

#[no_mangle]
pub extern "C" fn cuGraphRetainUserObject(
    hGraph: CUgraph,
    object: *mut c_void,
    count: c_uint,
    _flags: c_uint,
) -> CUresult {
    ffi_try(|| {
        if hGraph.is_null() || object.is_null() || count == 0 {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let mut g = global().lock().expect("global lock");
        if !g.graphs.contains_key(&(hGraph as usize)) {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        let uo = g
            .user_objects
            .get_mut(&(object as usize))
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        uo.refcount = uo.refcount.saturating_add(count as usize);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuGraphReleaseUserObject(
    hGraph: CUgraph,
    object: *mut c_void,
    count: c_uint,
) -> CUresult {
    ffi_try(|| {
        if hGraph.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        {
            let g = global().lock().expect("global lock");
            if !g.graphs.contains_key(&(hGraph as usize)) {
                return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
            }
        }
        release_user_object_internal(object, count)
    })
}

#[no_mangle]
pub extern "C" fn cuGraphNodeFindInClone(
    phNode: *mut CUgraphNode,
    hOriginalNode: CUgraphNode,
    hClonedGraph: CUgraph,
) -> CUresult {
    if phNode.is_null() || hOriginalNode.is_null() || hClonedGraph.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuGraphChildGraphNodeGetGraph(
    hNode: CUgraphNode,
    phGraph: *mut CUgraph,
) -> CUresult {
    if hNode.is_null() || phGraph.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuGraphicsUnmapResources(
    count: c_uint,
    resources: *mut *mut c_void,
    _hStream: CUstream,
) -> CUresult {
    if count > 0 && resources.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if count == 0 {
        CUresult::CUDA_SUCCESS
    } else {
        CUresult::CUDA_ERROR_INVALID_HANDLE
    }
}

#[no_mangle]
pub extern "C" fn cuGraphicsUnregisterResource(resource: *mut c_void) -> CUresult {
    if resource.is_null() {
        CUresult::CUDA_ERROR_INVALID_HANDLE
    } else {
        CUresult::CUDA_ERROR_NOT_SUPPORTED
    }
}

#[no_mangle]
pub extern "C" fn cuArray3DCreate_v2(
    pHandle: *mut *mut c_void,
    pAllocateArray: *const c_void,
) -> CUresult {
    if pHandle.is_null() || pAllocateArray.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuArray3DCreate(
    pHandle: *mut *mut c_void,
    pAllocateArray: *const c_void,
) -> CUresult {
    cuArray3DCreate_v2(pHandle, pAllocateArray)
}

#[no_mangle]
pub extern "C" fn cuArrayDestroy(_hArray: *mut c_void) -> CUresult {
    // 3D/2D CUarray objects are not supported, so no valid handle can exist.
    CUresult::CUDA_ERROR_INVALID_HANDLE
}

#[no_mangle]
pub extern "C" fn cuMipmappedArrayCreate(
    pHandle: *mut *mut c_void,
    pMipmappedArrayDesc: *const c_void,
    _numMipmapLevels: c_uint,
) -> CUresult {
    if pHandle.is_null() || pMipmappedArrayDesc.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuMipmappedArrayDestroy(_hMipmappedArray: *mut c_void) -> CUresult {
    // Mipmapped arrays are not supported, so no valid handle can exist.
    CUresult::CUDA_ERROR_INVALID_HANDLE
}

#[no_mangle]
pub extern "C" fn cuMipmappedArrayGetLevel(
    pLevelArray: *mut *mut c_void,
    hMipmappedArray: *mut c_void,
    _level: c_uint,
) -> CUresult {
    if pLevelArray.is_null() || hMipmappedArray.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuTexObjectCreate(
    pTexObject: *mut u64,
    pResDesc: *const c_void,
    pTexDesc: *const c_void,
    _pResViewDesc: *const c_void,
) -> CUresult {
    if pTexObject.is_null() || pResDesc.is_null() || pTexDesc.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuTexObjectDestroy(_texObject: u64) -> CUresult {
    // Texture objects are not supported, so no valid handle can exist.
    CUresult::CUDA_ERROR_INVALID_HANDLE
}

#[no_mangle]
pub extern "C" fn cuSurfObjectCreate(
    pSurfObject: *mut u64,
    pResDesc: *const c_void,
) -> CUresult {
    if pSurfObject.is_null() || pResDesc.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    CUresult::CUDA_ERROR_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cuSurfObjectDestroy(_surfObject: u64) -> CUresult {
    // Surface objects are not supported, so no valid handle can exist.
    CUresult::CUDA_ERROR_INVALID_HANDLE
}
