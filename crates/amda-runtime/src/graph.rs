//! Execution Graphs: pre-baked AQL packet replay and cross-kernel fusion hooks.

use crate::error::RuntimeError;
use crate::memory::MemoryPool;
use crate::module::{pack_kernargs, KernelFunction};
use crate::stream::Stream;
use amda_compiler::{
    analyze_kernel_fusion, find_fusible_buffer_params, fuse_elementwise_kernels,
    pack_fused_kernargs, CompileTier, Compiler, FusionCandidate, IrKernel, IrModule,
};
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::{
    encode_aql_header, AqlPacketType, BarrierAndPacket, CodeObjectId, DeviceBackend, FenceScope,
    KernelDispatchPacket, KernelHandle, QueueId, SignalId,
};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex};

pub(crate) type PromotedKernelMap = HashMap<KernelHandle, (KernelHandle, KernelMetadata)>;

/// Shared RAII guard freeing stream-captured `cudaMallocAsync` buffers once both the
/// [`ExecutionGraph`] and any instantiated [`ExecutableGraph`]s have been dropped.
pub struct CapturedAllocsGuard {
    backend: Arc<dyn DeviceBackend>,
    memory: Arc<MemoryPool>,
    dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
    signal_pool: Arc<Mutex<Vec<SignalId>>>,
    device: usize,
    ptrs: Mutex<Vec<u64>>,
}

impl fmt::Debug for CapturedAllocsGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.ptrs.lock().map(|v| v.len()).unwrap_or(0);
        f.debug_struct("CapturedAllocsGuard")
            .field("device", &self.device)
            .field("count", &count)
            .finish()
    }
}

impl CapturedAllocsGuard {
    pub(crate) fn new(
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
        signal_pool: Arc<Mutex<Vec<SignalId>>>,
        device: usize,
        ptrs: Vec<u64>,
    ) -> Self {
        Self {
            backend,
            memory,
            dirty_queues,
            signal_pool,
            device,
            ptrs: Mutex::new(ptrs),
        }
    }

    pub fn len(&self) -> usize {
        self.ptrs.lock().expect("captured allocs lock").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for CapturedAllocsGuard {
    fn drop(&mut self) {
        let ptrs = std::mem::take(self.ptrs.get_mut().expect("captured allocs lock"));
        if ptrs.is_empty() {
            return;
        }
        let pending: Vec<QueueId> = self
            .dirty_queues
            .lock()
            .map(|mut dq| dq.drain().collect())
            .unwrap_or_default();
        for qid in pending {
            let _ = Stream {
                queue_id: qid,
                flags: 0,
            }
            .synchronize_with_pool(&*self.backend, Some(&self.signal_pool));
        }
        for ptr in ptrs {
            let _ = self.memory.free(&*self.backend, self.device, ptr);
        }
    }
}

/// Node inside a staged [`ExecutionGraph`].
#[derive(Debug, Clone)]
pub enum GraphNode {
    KernelLaunch {
        kernel_handle: KernelHandle,
        metadata: KernelMetadata,
        ir_kernel: Option<Arc<IrKernel>>,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        raw_args: Option<Vec<Vec<u8>>>,
    },
    MemcpyDtoD {
        dst: u64,
        src: u64,
        len: usize,
    },
    MemsetD8 {
        dst: u64,
        value: u8,
        count: usize,
    },
    MemsetD32 {
        dst: u64,
        value: u32,
        count: usize,
    },
    MemcpyHtoD {
        dst: u64,
        data: Vec<u8>,
    },
    MemcpyHtoDLive {
        dst: u64,
        src_host_addr: usize,
        len: usize,
    },
    MemcpyDtoH {
        dst_host_addr: usize,
        src: u64,
        len: usize,
    },
    MemcpyHtoH {
        dst_host_addr: usize,
        src_host_addr: usize,
        len: usize,
    },
    Barrier,
}

/// Type alias for [`GraphNode`].
pub type GraphNodeKind = GraphNode;

/// Directed acyclic GPU computation graph capturing kernel launches and copies.
#[derive(Debug, Default, Clone)]
pub struct ExecutionGraph {
    nodes: Vec<GraphNode>,
    edges: Vec<(usize, usize)>,
    captured_allocs: Option<Arc<CapturedAllocsGuard>>,
}

impl ExecutionGraph {
    /// Creates an empty [`ExecutionGraph`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Attaches stream-captured `cudaMallocAsync` allocations so they stay alive until this
    /// graph and all instantiated [`ExecutableGraph`]s derived from it are dropped.
    pub(crate) fn set_captured_allocs(&mut self, guard: Arc<CapturedAllocsGuard>) {
        self.captured_allocs = Some(guard);
    }

    /// Returns how many captured `cudaMallocAsync` buffers are owned by this graph.
    pub fn captured_alloc_count(&self) -> usize {
        self.captured_allocs.as_ref().map_or(0, |g| g.len())
    }

    /// Appends a kernel launch node and returns its node index.
    pub fn add_kernel_node(
        &mut self,
        func: &KernelFunction,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.add_kernel_node_internal(func, grid_dim, block_dim, shared_mem, kernarg_bytes, None, deps)
    }

    /// Appends a kernel launch node along with raw argument byte vectors for Tier 1 repacking.
    #[allow(clippy::too_many_arguments)]
    pub fn add_kernel_node_with_args(
        &mut self,
        func: &KernelFunction,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        raw_args: Vec<Vec<u8>>,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.add_kernel_node_internal(
            func,
            grid_dim,
            block_dim,
            shared_mem,
            kernarg_bytes,
            Some(raw_args),
            deps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn add_kernel_node_internal(
        &mut self,
        func: &KernelFunction,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
        raw_args: Option<Vec<Vec<u8>>>,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        if grid_dim.contains(&0) || block_dim.contains(&0) {
            return Err(RuntimeError::InvalidArgument(
                "grid and block dimensions must be >= 1".to_owned(),
            ));
        }
        self.push_node(
            GraphNode::KernelLaunch {
                kernel_handle: func.handle,
                metadata: func.metadata.clone(),
                ir_kernel: func.ir_kernel.clone(),
                grid_dim,
                block_dim,
                shared_mem,
                kernarg_bytes,
                raw_args,
            },
            deps,
        )
    }

    /// Appends a device-to-device copy node and returns its node index.
    pub fn add_memcpy_dtod_node(
        &mut self,
        dst: u64,
        src: u64,
        len: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.push_node(GraphNode::MemcpyDtoD { dst, src, len }, deps)
    }

    /// Appends an 8-bit device memset node and returns its node index.
    pub fn add_memset_d8_node(
        &mut self,
        dst: u64,
        value: u8,
        count: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.push_node(GraphNode::MemsetD8 { dst, value, count }, deps)
    }

    /// Appends a 32-bit device memset node and returns its node index.
    pub fn add_memset_d32_node(
        &mut self,
        dst: u64,
        value: u32,
        count: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        let _ = count.checked_mul(4).ok_or_else(|| {
            RuntimeError::InvalidArgument("MemsetD32 byte size overflow".to_owned())
        })?;
        self.push_node(GraphNode::MemsetD32 { dst, value, count }, deps)
    }

    /// Appends a snapshot host-to-device copy node and returns its node index.
    pub fn add_memcpy_htod_node(
        &mut self,
        dst: u64,
        data: Vec<u8>,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.push_node(GraphNode::MemcpyHtoD { dst, data }, deps)
    }

    /// Appends a live-host-buffer host-to-device copy node read on every replay.
    pub fn add_memcpy_htod_live_node(
        &mut self,
        dst: u64,
        src_host_addr: usize,
        len: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        if len > isize::MAX as usize {
            return Err(RuntimeError::InvalidArgument(
                "MemcpyHtoDLive length exceeds isize::MAX".to_owned(),
            ));
        }
        if len > 0 && (dst == 0 || src_host_addr == 0) {
            return Err(RuntimeError::InvalidArgument(
                "null pointer in MemcpyHtoDLive graph node".to_owned(),
            ));
        }
        self.push_node(
            GraphNode::MemcpyHtoDLive {
                dst,
                src_host_addr,
                len,
            },
            deps,
        )
    }

    /// Appends a device-to-host copy node and returns its node index.
    pub fn add_memcpy_dtoh_node(
        &mut self,
        dst_host_addr: usize,
        src: u64,
        len: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        if len > isize::MAX as usize {
            return Err(RuntimeError::InvalidArgument(
                "MemcpyDtoH length exceeds isize::MAX".to_owned(),
            ));
        }
        self.push_node(
            GraphNode::MemcpyDtoH {
                dst_host_addr,
                src,
                len,
            },
            deps,
        )
    }

    /// Appends a host-to-host copy node and returns its node index.
    pub fn add_memcpy_htoh_node(
        &mut self,
        dst_host_addr: usize,
        src_host_addr: usize,
        len: usize,
        deps: &[usize],
    ) -> Result<usize, RuntimeError> {
        if len > isize::MAX as usize {
            return Err(RuntimeError::InvalidArgument(
                "MemcpyHtoH length exceeds isize::MAX".to_owned(),
            ));
        }
        if len > 0 && (dst_host_addr == 0 || src_host_addr == 0) {
            return Err(RuntimeError::InvalidArgument(
                "null pointer in MemcpyHtoH graph node".to_owned(),
            ));
        }
        self.push_node(
            GraphNode::MemcpyHtoH {
                dst_host_addr,
                src_host_addr,
                len,
            },
            deps,
        )
    }

    /// Appends an explicit barrier node.
    pub fn add_barrier_node(&mut self, deps: &[usize]) -> Result<usize, RuntimeError> {
        self.push_node(GraphNode::Barrier, deps)
    }

    fn push_node(&mut self, node: GraphNode, deps: &[usize]) -> Result<usize, RuntimeError> {
        let idx = self.nodes.len();
        self.nodes.push(node);
        for &dep in deps {
            if dep >= idx {
                return Err(RuntimeError::InvalidArgument(
                    "graph dependency index out of bounds".to_owned(),
                ));
            }
            self.edges.push((dep, idx));
        }
        Ok(idx)
    }

    /// Returns the number of nodes in the graph.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Inspects consecutive kernel launches for cross-kernel JIT fusion opportunities.
    pub fn analyze_fusion_opportunities(&self) -> Vec<FusionCandidate> {
        let ir_refs: Vec<&IrKernel> = self
            .nodes
            .iter()
            .filter_map(|n| match n {
                GraphNode::KernelLaunch { ir_kernel, .. } => ir_kernel.as_deref(),
                _ => None,
            })
            .collect();
        analyze_kernel_fusion(&ir_refs)
    }

    /// Compiles this graph into an [`ExecutableGraph`] with pre-uploaded kernarg buffers
    /// and pre-baked 64-byte AQL dispatch packets (no automatic fusion without compiler).
    pub fn instantiate(
        &self,
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        device: usize,
    ) -> Result<ExecutableGraph, RuntimeError> {
        self.instantiate_internal(
            backend,
            memory,
            None,
            IsaTarget::Gfx1100,
            device,
            false,
            None,
            Arc::new(Mutex::new(HashSet::new())),
            None,
        )
    }

    /// Compiles this graph into an [`ExecutableGraph`], optionally fusing consecutive compatible
    /// elementwise kernels into single AQL dispatch packets via `compiler`.
    pub fn instantiate_with_compiler(
        &self,
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        enable_fusion: bool,
    ) -> Result<ExecutableGraph, RuntimeError> {
        self.instantiate_internal(
            backend,
            memory,
            Some(compiler),
            isa,
            device,
            enable_fusion,
            None,
            Arc::new(Mutex::new(HashSet::new())),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn instantiate_from_context(
        &self,
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        enable_fusion: bool,
        promoted_kernels: &PromotedKernelMap,
        dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
        signal_pool: Arc<Mutex<Vec<SignalId>>>,
    ) -> Result<ExecutableGraph, RuntimeError> {
        self.instantiate_internal(
            backend,
            memory,
            Some(compiler),
            isa,
            device,
            enable_fusion,
            Some(promoted_kernels),
            dirty_queues,
            Some(signal_pool),
        )
    }

    fn pointer_used_outside_pair(
        &self,
        memory: &MemoryPool,
        ptr: u64,
        idx_a: usize,
        idx_b: usize,
    ) -> bool {
        if self.edges.iter().any(|&(src, dst)| src == idx_a && dst != idx_b) {
            return true;
        }
        let (alloc_base, alloc_size) = memory
            .allocation_bounds(ptr)
            .unwrap_or((ptr, 1));
        let alloc_end = alloc_base.saturating_add((alloc_size.max(1)) as u64);

        let ptr_in_alloc = |val: u64| -> bool {
            val == ptr || (val >= alloc_base && val < alloc_end)
        };
        let range_overlaps_alloc = |op_base: u64, op_len: usize| -> bool {
            if op_len == 0 {
                return false;
            }
            let op_end = op_base.saturating_add(op_len as u64);
            alloc_base < op_end && op_base < alloc_end
        };

        for (idx, node) in self.nodes.iter().enumerate() {
            if idx == idx_a || idx == idx_b {
                continue;
            }
            match node {
                GraphNode::MemcpyDtoD { dst, src, len } => {
                    if range_overlaps_alloc(*dst, *len) || range_overlaps_alloc(*src, *len) {
                        return true;
                    }
                }
                GraphNode::MemsetD8 { dst, count, .. } => {
                    if range_overlaps_alloc(*dst, *count) {
                        return true;
                    }
                }
                GraphNode::MemsetD32 { dst, count, .. } => {
                    if range_overlaps_alloc(*dst, count.saturating_mul(4)) {
                        return true;
                    }
                }
                GraphNode::MemcpyHtoD { dst, data } => {
                    if range_overlaps_alloc(*dst, data.len()) {
                        return true;
                    }
                }
                GraphNode::MemcpyHtoDLive { dst, len, .. } => {
                    if range_overlaps_alloc(*dst, *len) {
                        return true;
                    }
                }
                GraphNode::MemcpyDtoH { src, len, .. } => {
                    if range_overlaps_alloc(*src, *len) {
                        return true;
                    }
                }
                GraphNode::KernelLaunch {
                    metadata,
                    kernarg_bytes,
                    raw_args,
                    ..
                } => {
                    for arg in &metadata.args {
                        if arg.size >= 8 {
                            let start = arg.offset as usize;
                            let end = start.saturating_add(arg.size as usize);
                            if let Some(arg_slice) = kernarg_bytes.get(start..end) {
                                for chunk in arg_slice.chunks_exact(8) {
                                    let val = u64::from_le_bytes([
                                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4],
                                        chunk[5], chunk[6], chunk[7],
                                    ]);
                                    if ptr_in_alloc(val) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(raw) = raw_args {
                        for bytes in raw {
                            if bytes.len() == 8 {
                                let val = u64::from_le_bytes([
                                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
                                    bytes[6], bytes[7],
                                ]);
                                if ptr_in_alloc(val) {
                                    return true;
                                }
                            }
                        }
                    }
                }
                GraphNode::MemcpyHtoH { .. } | GraphNode::Barrier => {}
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn try_fuse_pair(
        &self,
        idx: usize,
        backend: &dyn DeviceBackend,
        memory: &MemoryPool,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        kernarg_allocs: &mut Vec<u64>,
        fused_code_objects: &mut Vec<CodeObjectId>,
    ) -> Result<Option<BakedStep>, RuntimeError> {
        let idx_a = idx;
        let idx_b = idx + 1;
        if !self.edges.is_empty()
            && (!self.edges.contains(&(idx_a, idx_b))
                || self
                    .edges
                    .iter()
                    .any(|&(src, dst)| dst == idx_b && src != idx_a)
                || self
                    .edges
                    .iter()
                    .any(|&(src, dst)| src == idx_a && dst != idx_b))
        {
            return Ok(None);
        }

        let (
            GraphNode::KernelLaunch {
                ir_kernel: Some(prod_ir),
                grid_dim: p_grid,
                block_dim: p_block,
                shared_mem: p_smem,
                kernarg_bytes: prod_ka,
                ..
            },
            GraphNode::KernelLaunch {
                ir_kernel: Some(cons_ir),
                grid_dim: c_grid,
                block_dim: c_block,
                shared_mem: c_smem,
                kernarg_bytes: cons_ka,
                ..
            },
        ) = (&self.nodes[idx_a], &self.nodes[idx_b])
        else {
            return Ok(None);
        };

        if p_grid != c_grid || p_block != c_block || *p_smem != 0 || *c_smem != 0 {
            return Ok(None);
        }
        let Some((prod_out, cons_in, shared_ptr)) =
            find_fusible_buffer_params(prod_ir, cons_ir, prod_ka, cons_ka)
        else {
            return Ok(None);
        };
        if self.pointer_used_outside_pair(memory, shared_ptr, idx_a, idx_b) {
            return Ok(None);
        }

        let Ok(plan) = fuse_elementwise_kernels(prod_ir, cons_ir, prod_out, cons_in) else {
            return Ok(None);
        };
        let Ok(fused_ka) = pack_fused_kernargs(&plan, prod_ir, cons_ir, prod_ka, cons_ka) else {
            return Ok(None);
        };

        let fused_mod = IrModule {
            target: isa,
            kernels: vec![plan.kernel],
        };
        let art = compiler.compile_ir_at_tier(&fused_mod, isa, CompileTier::Tier1Optimizing)?;
        let code_obj = backend.load_code_object(device, &art.hsaco)?;
        let (fused_handle, fused_meta) = match backend.get_kernel(code_obj, &fused_mod.kernels[0].name)
        {
            Ok(v) => v,
            Err(e) => {
                let _ = backend.unload_code_object(code_obj);
                return Err(e.into());
            }
        };
        fused_code_objects.push(code_obj);

        let step = bake_kernel_dispatch_step(
            backend,
            memory,
            device,
            fused_handle,
            &fused_meta,
            *p_grid,
            *p_block,
            0,
            &fused_ka,
            kernarg_allocs,
        )?;
        Ok(Some(step))
    }

    #[allow(clippy::too_many_arguments)]
    fn instantiate_internal(
        &self,
        backend: Arc<dyn DeviceBackend>,
        memory: Arc<MemoryPool>,
        compiler: Option<&Compiler>,
        isa: IsaTarget,
        device: usize,
        enable_fusion: bool,
        promoted_kernels: Option<&PromotedKernelMap>,
        dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
        signal_pool: Option<Arc<Mutex<Vec<SignalId>>>>,
    ) -> Result<ExecutableGraph, RuntimeError> {
        let mut steps = Vec::with_capacity(self.nodes.len());
        let mut kernarg_allocs = Vec::new();
        let mut fused_code_objects = Vec::new();
        let mut fused_pairs = 0usize;

        let build_res = (|| -> Result<(), RuntimeError> {
            let mut idx = 0usize;
            while idx < self.nodes.len() {
                if enable_fusion && idx + 1 < self.nodes.len() {
                    if let Some(comp) = compiler {
                        if let Some(fused_step) = self.try_fuse_pair(
                            idx,
                            &*backend,
                            &memory,
                            comp,
                            isa,
                            device,
                            &mut kernarg_allocs,
                            &mut fused_code_objects,
                        )? {
                            steps.push(fused_step);
                            fused_pairs += 1;
                            idx += 2;
                            continue;
                        }
                    }
                }

                match &self.nodes[idx] {
                    GraphNode::KernelLaunch {
                        kernel_handle,
                        metadata,
                        grid_dim,
                        block_dim,
                        shared_mem,
                        kernarg_bytes,
                        raw_args,
                        ..
                    } => {
                        let (active_handle, active_meta, repacked_ka);
                        if let Some((prom_handle, prom_meta)) =
                            promoted_kernels.and_then(|m| m.get(kernel_handle))
                        {
                            active_handle = *prom_handle;
                            active_meta = prom_meta;
                            if let Some(raw) = raw_args {
                                let refs: Vec<&[u8]> = raw.iter().map(|v| v.as_slice()).collect();
                                repacked_ka = Some(pack_kernargs(prom_meta, &refs)?);
                            } else if prom_meta.args != metadata.args
                                || prom_meta.kernarg_segment_size != metadata.kernarg_segment_size
                            {
                                let mut extracted: Vec<&[u8]> =
                                    Vec::with_capacity(metadata.args.len());
                                for arg_meta in &metadata.args {
                                    let s = arg_meta.offset as usize;
                                    let e = s.saturating_add(arg_meta.size as usize);
                                    let slice = kernarg_bytes.get(s..e).ok_or_else(|| {
                                        RuntimeError::InvalidArgument(
                                            "kernarg slice out of bounds during Tier 1 repack"
                                                .to_owned(),
                                        )
                                    })?;
                                    extracted.push(slice);
                                }
                                repacked_ka = Some(pack_kernargs(prom_meta, &extracted)?);
                            } else {
                                repacked_ka = None;
                            }
                        } else {
                            active_handle = *kernel_handle;
                            active_meta = metadata;
                            repacked_ka = None;
                        }

                        let ka_to_bake: &[u8] = repacked_ka.as_deref().unwrap_or(kernarg_bytes);
                        let step = bake_kernel_dispatch_step(
                            &*backend,
                            &memory,
                            device,
                            active_handle,
                            active_meta,
                            *grid_dim,
                            *block_dim,
                            *shared_mem,
                            ka_to_bake,
                            &mut kernarg_allocs,
                        )?;
                        steps.push(step);
                    }
                    GraphNode::MemcpyDtoD { dst, src, len } => {
                        steps.push(BakedStep::MemcpyDtoD {
                            dst: *dst,
                            src: *src,
                            len: *len,
                        });
                    }
                    GraphNode::MemsetD8 { dst, value, count } => {
                        steps.push(BakedStep::MemsetD8 {
                            dst: *dst,
                            value: *value,
                            count: *count,
                        });
                    }
                    GraphNode::MemsetD32 { dst, value, count } => {
                        let _ = count.checked_mul(4).ok_or_else(|| {
                            RuntimeError::InvalidArgument("MemsetD32 byte size overflow".to_owned())
                        })?;
                        steps.push(BakedStep::MemsetD32 {
                            dst: *dst,
                            value: *value,
                            count: *count,
                        });
                    }
                    GraphNode::MemcpyHtoD { dst, data } => {
                        steps.push(BakedStep::MemcpyHtoD {
                            dst: *dst,
                            data: data.clone(),
                        });
                    }
                    GraphNode::MemcpyHtoDLive {
                        dst,
                        src_host_addr,
                        len,
                    } => {
                        if *len > isize::MAX as usize {
                            return Err(RuntimeError::InvalidArgument(
                                "MemcpyHtoDLive length exceeds isize::MAX".to_owned(),
                            ));
                        }
                        steps.push(BakedStep::MemcpyHtoDLive {
                            dst: *dst,
                            src_host_addr: *src_host_addr,
                            len: *len,
                        });
                    }
                    GraphNode::MemcpyDtoH {
                        dst_host_addr,
                        src,
                        len,
                    } => {
                        if *len > isize::MAX as usize {
                            return Err(RuntimeError::InvalidArgument(
                                "MemcpyDtoH length exceeds isize::MAX".to_owned(),
                            ));
                        }
                        steps.push(BakedStep::MemcpyDtoH {
                            dst_host_addr: *dst_host_addr,
                            src: *src,
                            len: *len,
                        });
                    }
                    GraphNode::MemcpyHtoH {
                        dst_host_addr,
                        src_host_addr,
                        len,
                    } => {
                        if *len > isize::MAX as usize {
                            return Err(RuntimeError::InvalidArgument(
                                "MemcpyHtoH length exceeds isize::MAX".to_owned(),
                            ));
                        }
                        steps.push(BakedStep::MemcpyHtoH {
                            dst_host_addr: *dst_host_addr,
                            src_host_addr: *src_host_addr,
                            len: *len,
                        });
                    }
                    GraphNode::Barrier => {
                        let pkt = BarrierAndPacket {
                            header: encode_aql_header(
                                AqlPacketType::BarrierAnd,
                                true,
                                FenceScope::System,
                                FenceScope::System,
                            ),
                            reserved0: 0,
                            reserved1: 0,
                            dep_signal: [0; 5],
                            reserved2: 0,
                            completion_signal: 0,
                        };
                        steps.push(BakedStep::AqlPacket(pkt.to_bytes()));
                    }
                }
                idx += 1;
            }
            Ok(())
        })();

        if let Err(err) = build_res {
            for ptr in kernarg_allocs {
                let _ = memory.free(&*backend, device, ptr);
            }
            for obj in fused_code_objects {
                let _ = backend.unload_code_object(obj);
            }
            return Err(err);
        }

        let fusion_candidates = self.analyze_fusion_opportunities();

        Ok(ExecutableGraph {
            backend,
            memory,
            dirty_queues,
            signal_pool,
            device,
            steps,
            kernarg_allocs,
            captured_allocs: self.captured_allocs.clone(),
            fused_code_objects,
            fused_pairs,
            fusion_candidates,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn bake_kernel_dispatch_step(
    backend: &dyn DeviceBackend,
    memory: &MemoryPool,
    device: usize,
    kernel_handle: KernelHandle,
    metadata: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    shared_mem: u32,
    kernarg_bytes: &[u8],
    kernarg_allocs: &mut Vec<u64>,
) -> Result<BakedStep, RuntimeError> {
    let kernarg_ptr = if metadata.kernarg_segment_size > 0 {
        let ptr = memory.alloc(
            backend,
            device,
            metadata.kernarg_segment_size as usize,
            64,
        )?;
        if let Err(e) = backend.copy_htod(device, ptr, kernarg_bytes) {
            let _ = memory.free(backend, device, ptr);
            return Err(e.into());
        }
        kernarg_allocs.push(ptr);
        ptr
    } else {
        0
    };

    // Convert CUDA gridDim (blocks) into HSA grid_size (total work-items).
    let pkt = KernelDispatchPacket {
        header: encode_aql_header(
            AqlPacketType::KernelDispatch,
            true,
            FenceScope::System,
            FenceScope::System,
        ),
        setup: 3,
        workgroup_size_x: u16::try_from(block_dim[0])
            .map_err(|_| RuntimeError::InvalidArgument("block_dim.x exceeds u16".to_owned()))?,
        workgroup_size_y: u16::try_from(block_dim[1])
            .map_err(|_| RuntimeError::InvalidArgument("block_dim.y exceeds u16".to_owned()))?,
        workgroup_size_z: u16::try_from(block_dim[2])
            .map_err(|_| RuntimeError::InvalidArgument("block_dim.z exceeds u16".to_owned()))?,
        reserved0: 0,
        grid_size_x: grid_dim[0].saturating_mul(block_dim[0]),
        grid_size_y: grid_dim[1].saturating_mul(block_dim[1]),
        grid_size_z: grid_dim[2].saturating_mul(block_dim[2]),
        private_segment_size: metadata.private_segment_fixed_size,
        group_segment_size: shared_mem.max(metadata.group_segment_fixed_size),
        kernel_object: kernel_handle.0,
        kernarg_address: kernarg_ptr,
        reserved2: 0,
        completion_signal: 0,
    };
    Ok(BakedStep::AqlPacket(pkt.to_bytes()))
}

const GRAPH_MEMSET_CHUNK_BYTES: usize = 1024 * 1024;

enum BakedStep {
    AqlPacket([u8; 64]),
    MemcpyDtoD {
        dst: u64,
        src: u64,
        len: usize,
    },
    MemsetD8 {
        dst: u64,
        value: u8,
        count: usize,
    },
    MemsetD32 {
        dst: u64,
        value: u32,
        count: usize,
    },
    MemcpyHtoD {
        dst: u64,
        data: Vec<u8>,
    },
    MemcpyHtoDLive {
        dst: u64,
        src_host_addr: usize,
        len: usize,
    },
    MemcpyDtoH {
        dst_host_addr: usize,
        src: u64,
        len: usize,
    },
    MemcpyHtoH {
        dst_host_addr: usize,
        src_host_addr: usize,
        len: usize,
    },
}

/// Instantiated GPU execution graph holding pre-baked AQL packets ready for fast replay.
pub struct ExecutableGraph {
    backend: Arc<dyn DeviceBackend>,
    memory: Arc<MemoryPool>,
    dirty_queues: Arc<Mutex<HashSet<QueueId>>>,
    signal_pool: Option<Arc<Mutex<Vec<SignalId>>>>,
    device: usize,
    steps: Vec<BakedStep>,
    kernarg_allocs: Vec<u64>,
    captured_allocs: Option<Arc<CapturedAllocsGuard>>,
    fused_code_objects: Vec<CodeObjectId>,
    fused_pairs: usize,
    pub fusion_candidates: Vec<FusionCandidate>,
}

impl ExecutableGraph {
    /// Returns the number of pre-baked execution steps.
    pub fn step_count(&self) -> usize {
        self.steps.len()
    }

    /// Returns how many producer-consumer kernel pairs were fused into single AQL packets.
    pub fn fused_pairs(&self) -> usize {
        self.fused_pairs
    }

    /// Returns how many captured `cudaMallocAsync` buffers are owned by this graph.
    pub fn captured_alloc_count(&self) -> usize {
        self.captured_allocs.as_ref().map_or(0, |g| g.len())
    }

    fn flush_before_host_step(
        &self,
        stream: Stream,
        has_pending_gpu_work: &mut bool,
    ) -> Result<(), RuntimeError> {
        let mut to_sync: Vec<QueueId> = {
            let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
            dq.drain().collect()
        };
        if *has_pending_gpu_work && !to_sync.contains(&stream.queue_id) {
            to_sync.push(stream.queue_id);
        }
        for (idx, qid) in to_sync.iter().copied().enumerate() {
            if let Err(e) = (Stream {
                queue_id: qid,
                flags: 0,
            })
            .synchronize_with_pool(&*self.backend, self.signal_pool.as_deref())
            {
                let mut dq = self.dirty_queues.lock().expect("dirty queues lock");
                for &rem in &to_sync[idx..] {
                    dq.insert(rem);
                }
                return Err(e);
            }
        }
        *has_pending_gpu_work = false;
        Ok(())
    }

    /// Replays all pre-baked AQL packets and device copies/memsets onto `stream`,
    /// synchronizing in-flight GPU queue work before any host-mediated memory operation,
    /// while leaving trailing AQL dispatches asynchronous and marked in `dirty_queues`.
    pub fn launch(&self, stream: Stream) -> Result<(), RuntimeError> {
        let mut has_pending_gpu_work = false;
        let run_res = (|| -> Result<(), RuntimeError> {
            for step in &self.steps {
                match step {
                    BakedStep::AqlPacket(pkt) => {
                        self.backend.submit_aql_packet(stream.queue_id, pkt)?;
                        has_pending_gpu_work = true;
                    }
                    BakedStep::MemcpyDtoD { dst, src, len } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *len > 0 {
                            self.backend.copy_dtod(self.device, *dst, *src, *len)?;
                        }
                    }
                    BakedStep::MemsetD8 { dst, value, count } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *count > 0 {
                            let chunk_len = (*count).min(GRAPH_MEMSET_CHUNK_BYTES);
                            let chunk = vec![*value; chunk_len];
                            let mut offset = 0usize;
                            while offset < *count {
                                let n = (*count - offset).min(GRAPH_MEMSET_CHUNK_BYTES);
                                let addr = dst.checked_add(offset as u64).ok_or_else(|| {
                                    RuntimeError::InvalidArgument(
                                        "memset graph node address overflow".to_owned(),
                                    )
                                })?;
                                self.backend.copy_htod(self.device, addr, &chunk[..n])?;
                                offset += n;
                            }
                        }
                    }
                    BakedStep::MemsetD32 { dst, value, count } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        let total_bytes = count.checked_mul(4).ok_or_else(|| {
                            RuntimeError::InvalidArgument(
                                "memset_d32 graph node size overflow".to_owned(),
                            )
                        })?;
                        if total_bytes > 0 {
                            let word = value.to_le_bytes();
                            let chunk_words = (*count).clamp(1, GRAPH_MEMSET_CHUNK_BYTES / 4);
                            let mut chunk = Vec::with_capacity(chunk_words * 4);
                            for _ in 0..chunk_words {
                                chunk.extend_from_slice(&word);
                            }
                            let mut offset = 0usize;
                            while offset < total_bytes {
                                let n = (total_bytes - offset).min(chunk.len());
                                let addr = dst.checked_add(offset as u64).ok_or_else(|| {
                                    RuntimeError::InvalidArgument(
                                        "memset_d32 graph node address overflow".to_owned(),
                                    )
                                })?;
                                self.backend.copy_htod(self.device, addr, &chunk[..n])?;
                                offset += n;
                            }
                        }
                    }
                    BakedStep::MemcpyHtoD { dst, data } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if !data.is_empty() {
                            self.backend.copy_htod(self.device, *dst, data)?;
                        }
                    }
                    BakedStep::MemcpyHtoDLive {
                        dst,
                        src_host_addr,
                        len,
                    } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *len > 0 {
                            if *src_host_addr == 0 || *len > isize::MAX as usize {
                                return Err(RuntimeError::InvalidArgument(
                                    "invalid host slice in MemcpyHtoDLive graph node".to_owned(),
                                ));
                            }
                            let src_slice = unsafe {
                                std::slice::from_raw_parts(*src_host_addr as *const u8, *len)
                            };
                            self.backend.copy_htod(self.device, *dst, src_slice)?;
                        }
                    }
                    BakedStep::MemcpyDtoH {
                        dst_host_addr,
                        src,
                        len,
                    } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *len > 0 {
                            if *dst_host_addr == 0 || *len > isize::MAX as usize {
                                return Err(RuntimeError::InvalidArgument(
                                    "invalid host slice in MemcpyDtoH graph node".to_owned(),
                                ));
                            }
                            let dst_slice = unsafe {
                                std::slice::from_raw_parts_mut(*dst_host_addr as *mut u8, *len)
                            };
                            self.backend.copy_dtoh(self.device, dst_slice, *src)?;
                        }
                    }
                    BakedStep::MemcpyHtoH {
                        dst_host_addr,
                        src_host_addr,
                        len,
                    } => {
                        self.flush_before_host_step(stream, &mut has_pending_gpu_work)?;
                        if *len > 0 {
                            if *dst_host_addr == 0
                                || *src_host_addr == 0
                                || *len > isize::MAX as usize
                            {
                                return Err(RuntimeError::InvalidArgument(
                                    "invalid host slice in MemcpyHtoH graph node".to_owned(),
                                ));
                            }
                            if (*dst_host_addr).abs_diff(*src_host_addr) >= *len {
                                let src_slice = unsafe {
                                    std::slice::from_raw_parts(*src_host_addr as *const u8, *len)
                                };
                                let dst_slice = unsafe {
                                    std::slice::from_raw_parts_mut(*dst_host_addr as *mut u8, *len)
                                };
                                dst_slice.copy_from_slice(src_slice);
                            } else if *dst_host_addr != *src_host_addr {
                                unsafe {
                                    core::ptr::copy(
                                        *src_host_addr as *const u8,
                                        *dst_host_addr as *mut u8,
                                        *len,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })();

        if has_pending_gpu_work {
            self.dirty_queues
                .lock()
                .expect("dirty queues lock")
                .insert(stream.queue_id);
        }
        run_res
    }
}

impl Drop for ExecutableGraph {
    fn drop(&mut self) {
        if !self.kernarg_allocs.is_empty() || !self.fused_code_objects.is_empty() {
            let pending: Vec<QueueId> = self
                .dirty_queues
                .lock()
                .map(|mut dq| dq.drain().collect())
                .unwrap_or_default();
            for qid in pending {
                let _ = Stream {
                    queue_id: qid,
                    flags: 0,
                }
                .synchronize_with_pool(&*self.backend, self.signal_pool.as_deref());
            }
        }
        for ptr in self.kernarg_allocs.drain(..) {
            let _ = self.memory.free(&*self.backend, self.device, ptr);
        }
        for obj in self.fused_code_objects.drain(..) {
            let _ = self.backend.unload_code_object(obj);
        }
        let _ = self.captured_allocs.take();
    }
}
