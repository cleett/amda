//! Execution Graphs: pre-baked AQL packet replay and cross-kernel fusion hooks.

use crate::error::RuntimeError;
use crate::memory::{
    align_up_alias, plan_activation_aliasing, ActivationAliasPlan, AliasStats, LivenessInterval,
    MemoryPool, TransientAlloc, ALIAS_ALIGNMENT,
};
use crate::module::{pack_kernargs, KernelFunction};
use crate::stream::Stream;
use amda_compiler::{
    analyze_kernel_fusion, emit_portable_gemm_lt_ptx, find_fusible_buffer_params,
    fuse_elementwise_kernels, match_gemm_epilogue_consumer, pack_fused_kernargs, CompileTier,
    Compiler, FusionCandidate, IrKernel, IrModule, IrType,
};
use amda_elf::{IsaTarget, KernelMetadata};
use amda_hal::{
    encode_aql_header, AqlPacketType, BarrierAndPacket, CodeObjectId, DeviceBackend, FenceScope,
    KernelDispatchPacket, KernelHandle, QueueId, SignalId,
};
use core::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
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

const SYNTHETIC_TRANSIENT_BASE: u64 = 0x0000_7A00_0000_0000;

/// Directed acyclic GPU computation graph capturing kernel launches and copies.
#[derive(Debug, Default, Clone)]
pub struct ExecutionGraph {
    nodes: Vec<GraphNode>,
    edges: Vec<(usize, usize)>,
    captured_allocs: Option<Arc<CapturedAllocsGuard>>,
    transient_allocs: Vec<TransientAlloc>,
    next_synthetic_transient_va: u64,
    force_gpu_memops: bool,
}

impl ExecutionGraph {
    /// Creates an empty [`ExecutionGraph`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Forces aligned `MemcpyDtoD`, `MemsetD8`, and `MemsetD32` nodes to bake into in-graph GPU AQL
    /// packets even on non-KFD backends (used by tests to exercise the KFD GPU memop path).
    pub fn set_force_gpu_memops(&mut self, force: bool) {
        self.force_gpu_memops = force;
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

    /// Registers a graph-scoped transient activation buffer `[logical_ptr, logical_ptr + size)`
    /// eligible for static lifetime aliasing across non-overlapping graph steps.
    pub fn add_transient_alloc(
        &mut self,
        logical_ptr: u64,
        size: usize,
    ) -> Result<(), RuntimeError> {
        if logical_ptr == 0 || size == 0 {
            return Err(RuntimeError::InvalidArgument(
                "transient allocation logical_ptr and size must be non-zero".to_owned(),
            ));
        }
        let new_end = logical_ptr.checked_add(size as u64).ok_or_else(|| {
            RuntimeError::InvalidArgument("transient allocation range overflow".to_owned())
        })?;

        for existing in &mut self.transient_allocs {
            if existing.logical_ptr == logical_ptr {
                existing.size = existing.size.max(size);
                return Ok(());
            }
            let ex_end = existing.logical_ptr.saturating_add(existing.size as u64);
            if logical_ptr < ex_end && existing.logical_ptr < new_end {
                return Err(RuntimeError::InvalidArgument(
                    "overlapping transient logical buffer ranges".to_owned(),
                ));
            }
        }

        self.transient_allocs
            .push(TransientAlloc { logical_ptr, size });
        Ok(())
    }

    /// Mints a unique synthetic 256-byte-aligned logical address and registers it as a
    /// graph-scoped transient activation buffer of `size` bytes without touching VRAM eagerly.
    pub fn alloc_transient(&mut self, size: usize) -> Result<u64, RuntimeError> {
        if size == 0 {
            return Err(RuntimeError::InvalidArgument(
                "transient allocation size must be non-zero".to_owned(),
            ));
        }
        if self.next_synthetic_transient_va == 0 {
            self.next_synthetic_transient_va = SYNTHETIC_TRANSIENT_BASE;
        }
        let aligned = align_up_alias(size) as u64;
        let ptr = self.next_synthetic_transient_va;
        self.next_synthetic_transient_va = ptr
            .checked_add(aligned)
            .and_then(|v| v.checked_add(ALIAS_ALIGNMENT as u64))
            .ok_or_else(|| {
                RuntimeError::InvalidArgument("synthetic transient VA overflow".to_owned())
            })?;
        self.add_transient_alloc(ptr, size)?;
        Ok(ptr)
    }

    /// Returns all transient allocations registered on this graph.
    pub fn transient_allocs(&self) -> &[TransientAlloc] {
        &self.transient_allocs
    }

    /// Computes a deterministic topological step ordering of `0..self.nodes.len()`.
    pub fn topological_order(&self) -> Result<Vec<usize>, RuntimeError> {
        let n = self.nodes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut in_deg: Vec<usize> = vec![0usize; n];
        let mut unique_edges: HashSet<(usize, usize)> = HashSet::with_capacity(self.edges.len());

        for &(u, v) in &self.edges {
            if u >= n || v >= n || u == v {
                return Err(RuntimeError::InvalidArgument(
                    "invalid graph dependency edge".to_owned(),
                ));
            }
            if unique_edges.insert((u, v)) {
                adj[u].push(v);
                in_deg[v] += 1;
            }
        }

        let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        for (idx, &deg) in in_deg.iter().enumerate() {
            if deg == 0 {
                ready.push(Reverse(idx));
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some(Reverse(u)) = ready.pop() {
            order.push(u);
            for &v in &adj[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    ready.push(Reverse(v));
                }
            }
        }

        if order.len() != n {
            return Err(RuntimeError::InvalidArgument(
                "cycle detected in execution graph".to_owned(),
            ));
        }
        Ok(order)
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

    /// Returns the slice of staged nodes in topological insertion order.
    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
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

    /// Returns `true` if `ptr` (written by node `idx_a`, read by `idx_b`) is referenced by any node
    /// outside the contiguous fusion chain `chain_first..=idx_b`. Nodes inside the chain are
    /// covered by the fused kernel's own aliasing checks.
    fn pointer_used_outside_chain(
        &self,
        memory: &MemoryPool,
        ptr: u64,
        chain_first: usize,
        idx_a: usize,
        idx_b: usize,
    ) -> bool {
        if self.edges.iter().any(|&(src, dst)| src == idx_a && dst != idx_b) {
            return true;
        }
        let (alloc_base, alloc_size) = self
            .transient_allocs
            .iter()
            .find(|ta| {
                ptr >= ta.logical_ptr && ptr < ta.logical_ptr.saturating_add(ta.size as u64)
            })
            .map(|ta| (ta.logical_ptr, ta.size))
            .or_else(|| memory.allocation_bounds(ptr))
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
            if (chain_first..=idx_b).contains(&idx) {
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

    /// Plans fusing the running chain kernel (`cur_ir` / `cur_ka`, whose last original node is
    /// `idx_a`, starting at `chain_first`) with consumer node `idx_b`, without compiling.
    #[allow(clippy::too_many_arguments)]
    fn plan_chain_link(
        &self,
        memory: &MemoryPool,
        chain_first: usize,
        idx_a: usize,
        idx_b: usize,
        cur_ir: &IrKernel,
        cur_ka: &[u8],
        cur_grid: [u32; 3],
        cur_block: [u32; 3],
    ) -> Option<(IrKernel, Vec<u8>)> {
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
            return None;
        }
        let GraphNode::KernelLaunch {
            ir_kernel: Some(cons_ir),
            grid_dim: c_grid,
            block_dim: c_block,
            shared_mem: c_smem,
            kernarg_bytes: cons_ka,
            ..
        } = &self.nodes[idx_b]
        else {
            return None;
        };
        if cur_grid != *c_grid || cur_block != *c_block || *c_smem != 0 {
            return None;
        }
        let (prod_out, cons_in, shared_ptr) =
            find_fusible_buffer_params(cur_ir, cons_ir, cur_ka, cons_ka)?;
        if self.pointer_used_outside_chain(memory, shared_ptr, chain_first, idx_a, idx_b) {
            return None;
        }
        let plan = fuse_elementwise_kernels(cur_ir, cons_ir, prod_out, cons_in).ok()?;
        let fused_ka = pack_fused_kernargs(&plan, cur_ir, cons_ir, cur_ka, cons_ka).ok()?;
        Some((plan.kernel, fused_ka))
    }

    /// Greedily fuses the longest chain of consecutive elementwise kernels starting at
    /// `topo[pos]` (`A -> B -> C -> ...`, each link eliminating one intermediate HBM buffer) and
    /// compiles the result once. Returns the staged step and the number of nodes consumed.
    #[allow(clippy::too_many_arguments)]
    fn try_fuse_chain_staged(
        &self,
        topo: &[usize],
        pos: usize,
        backend: &dyn DeviceBackend,
        memory: &MemoryPool,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        fused_code_objects: &mut Vec<CodeObjectId>,
    ) -> Result<Option<(StagedStep, usize)>, RuntimeError> {
        const MAX_CHAIN: usize = 8;
        let first = topo[pos];
        let GraphNode::KernelLaunch {
            ir_kernel: Some(first_ir),
            grid_dim,
            block_dim,
            shared_mem,
            kernarg_bytes,
            ..
        } = &self.nodes[first]
        else {
            return Ok(None);
        };
        if *shared_mem != 0 {
            return Ok(None);
        }
        let mut cur_ir: IrKernel = (**first_ir).clone();
        let mut cur_ka: Vec<u8> = kernarg_bytes.clone();
        let mut len = 1usize;
        while len < MAX_CHAIN && pos + len < topo.len() && topo[pos + len] == first + len {
            let idx_a = first + len - 1;
            let idx_b = first + len;
            let Some((ir, ka)) = self.plan_chain_link(
                memory, first, idx_a, idx_b, &cur_ir, &cur_ka, *grid_dim, *block_dim,
            ) else {
                break;
            };
            cur_ir = ir;
            cur_ka = ka;
            len += 1;
        }
        if len < 2 {
            return Ok(None);
        }

        let fused_mod = IrModule {
            target: isa,
            kernels: vec![cur_ir],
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

        Ok(Some((
            StagedStep::Kernel {
                kernel_handle: fused_handle,
                metadata: fused_meta,
                grid_dim: *grid_dim,
                block_dim: *block_dim,
                shared_mem: 0,
                kernarg_bytes: cur_ka,
            },
            len,
        )))
    }

    /// Fuses a cuBLAS GEMM producer node (`amda_gemm_*` / `amda_tile*_gemm_*`) with an immediately
    /// following elementwise `ReLU` / `Bias` / `Bias + ReLU` consumer node into a single 21-arg
    /// `cublasLt` Matrix-Core (`amda_tile{128,}_gemm_lt_*`) or portable PTX (`amda_gemm_lt_fused_*`)
    /// kernel launch, eliminating the intermediate `M x N` HBM write + read.
    #[allow(clippy::too_many_arguments)]
    fn try_fuse_gemm_epilogue_staged(
        &self,
        topo: &[usize],
        pos: usize,
        backend: &dyn DeviceBackend,
        memory: &MemoryPool,
        compiler: &Compiler,
        isa: IsaTarget,
        device: usize,
        fused_code_objects: &mut Vec<CodeObjectId>,
    ) -> Result<Option<(StagedStep, usize)>, RuntimeError> {
        let idx_a = topo[pos];
        let idx_b = topo[pos + 1];
        if idx_b != idx_a + 1 {
            return Ok(None);
        }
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

        let GraphNode::KernelLaunch {
            metadata: prod_meta,
            grid_dim: prod_grid,
            kernarg_bytes: prod_ka,
            ..
        } = &self.nodes[idx_a]
        else {
            return Ok(None);
        };
        if prod_grid[2] != 1 {
            return Ok(None);
        }

        let (op_ty, has_out_flag) = match prod_meta.name.as_str() {
            "amda_gemm_f32" | "amda_gemm_tiled_f32" => (IrType::F32, false),
            "amda_gemm_f16" | "amda_gemm_tiled_f16" | "amda_tile_gemm_f16"
            | "amda_tile128_gemm_f16" => (IrType::F16, true),
            "amda_gemm_bf16" | "amda_gemm_tiled_bf16" | "amda_tile_gemm_bf16"
            | "amda_tile128_gemm_bf16" => (IrType::Bf16, true),
            _ => return Ok(None),
        };
        let min_ka = if has_out_flag { 92usize } else { 88usize };
        if prod_ka.len() < min_ka {
            return Ok(None);
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([
                prod_ka[off],
                prod_ka[off + 1],
                prod_ka[off + 2],
                prod_ka[off + 3],
            ])
        };
        let read_u64 = |off: usize| -> u64 {
            u64::from_le_bytes([
                prod_ka[off],
                prod_ka[off + 1],
                prod_ka[off + 2],
                prod_ka[off + 3],
                prod_ka[off + 4],
                prod_ka[off + 5],
                prod_ka[off + 6],
                prod_ka[off + 7],
            ])
        };

        let a_ptr = read_u64(0);
        let b_ptr = read_u64(8);
        let c_ptr = read_u64(16);
        let m = read_u32(24);
        let n = read_u32(28);
        let k = read_u32(32);
        let lda = read_u32(36);
        let ldb = read_u32(40);
        let ldc = read_u32(44);
        let sa = read_u64(48);
        let sb = read_u64(56);
        let sc = read_u64(64);
        let ta = read_u32(72);
        let tb = read_u32(76);
        let alpha_bits = read_u32(80);
        let beta = f32::from_bits(read_u32(84));
        let out_is_f32 = if has_out_flag { read_u32(88) } else { 1 };

        if m == 0 || n == 0 || ldc != m || c_ptr == 0 || c_ptr == a_ptr || c_ptr == b_ptr {
            return Ok(None);
        }
        let (gemm_out_ty, lt_out_kind) = if out_is_f32 != 0 {
            (IrType::F32, 1u32)
        } else if op_ty == IrType::F16 {
            (IrType::F16, 0u32)
        } else {
            (IrType::Bf16, 2u32)
        };

        let GraphNode::KernelLaunch {
            ir_kernel: Some(cons_ir),
            grid_dim: cons_grid,
            block_dim: cons_block,
            shared_mem: cons_smem,
            kernarg_bytes: cons_ka,
            ..
        } = &self.nodes[idx_b]
        else {
            return Ok(None);
        };
        if *cons_smem != 0 {
            return Ok(None);
        }

        let Some(epi) = match_gemm_epilogue_consumer(
            cons_ir,
            cons_ka,
            *cons_grid,
            *cons_block,
            c_ptr,
            m,
            n,
            gemm_out_ty,
        ) else {
            return Ok(None);
        };
        if epi.out_ptr == a_ptr || epi.out_ptr == b_ptr {
            return Ok(None);
        }
        if epi.out_ptr != c_ptr
            && (beta != 0.0 || self.pointer_used_outside_chain(memory, c_ptr, idx_a, idx_a, idx_b))
        {
            return Ok(None);
        }

        // Prefer CDNA Matrix-Core `amda_tile{128,}_gemm_lt_*` when available on KFD hardware;
        // otherwise compile the Tier-0-compatible portable 21-arg PTX kernel (`MockBackend` / RDNA / F32).
        let is_kfd = backend
            .devices()
            .get(device)
            .is_some_and(|d| d.backend_name == "kfd");
        let mut selected: Option<(KernelHandle, KernelMetadata, [u32; 3], [u32; 3])> = None;
        if is_kfd && matches!(op_ty, IrType::F16 | IrType::Bf16) {
            if let Ok(tile_art) = compiler.compile_tile_gemm_module(isa) {
                if let Ok(code_obj) = backend.load_code_object(device, &tile_art.hsaco) {
                    let use_128 = prod_meta.name.starts_with("amda_tile128_")
                        || (m >= 128
                            && n >= 128
                            && u64::from(m.div_ceil(128)) * u64::from(n.div_ceil(128)) >= 256);
                    let sfx = if op_ty == IrType::F16 {
                        "f16_f16"
                    } else {
                        "bf16_bf16"
                    };
                    let cand128 = format!("amda_tile128_gemm_lt_{sfx}");
                    let cand64 = format!("amda_tile_gemm_lt_{sfx}");
                    let got = if use_128 {
                        backend
                            .get_kernel(code_obj, &cand128)
                            .map(|(h, meta)| (h, meta, 128u32))
                            .or_else(|_| {
                                backend
                                    .get_kernel(code_obj, &cand64)
                                    .map(|(h, meta)| (h, meta, 64u32))
                            })
                    } else {
                        backend
                            .get_kernel(code_obj, &cand64)
                            .map(|(h, meta)| (h, meta, 64u32))
                    };
                    match got {
                        Ok((kh, km, te)) => {
                            fused_code_objects.push(code_obj);
                            selected = Some((
                                kh,
                                km,
                                [m.div_ceil(te), n.div_ceil(te), 1],
                                [256, 1, 1],
                            ));
                        }
                        Err(_) => {
                            let _ = backend.unload_code_object(code_obj);
                        }
                    }
                }
            }
        }

        if selected.is_none() {
            let Some((ptx, kname)) = emit_portable_gemm_lt_ptx(op_ty) else {
                return Ok(None);
            };
            let art = compiler.compile_ptx(&ptx, isa)?;
            let code_obj = backend.load_code_object(device, &art.hsaco)?;
            let (kh, km) = match backend.get_kernel(code_obj, kname) {
                Ok(v) => v,
                Err(e) => {
                    let _ = backend.unload_code_object(code_obj);
                    return Err(e.into());
                }
            };
            fused_code_objects.push(code_obj);
            selected = Some((kh, km, [m.div_ceil(16), n.div_ceil(16), 1], [16, 16, 1]));
        }

        let (fused_handle, fused_meta, fused_grid, fused_block) = selected.expect("selected set");
        let zero_u64 = 0u64.to_le_bytes();
        let a_b = a_ptr.to_le_bytes();
        let b_b = b_ptr.to_le_bytes();
        let d_b = epi.out_ptr.to_le_bytes();
        let m_b = m.to_le_bytes();
        let n_b = n.to_le_bytes();
        let k_b = k.to_le_bytes();
        let lda_b = lda.to_le_bytes();
        let ldb_b = ldb.to_le_bytes();
        let ldc_b = ldc.to_le_bytes();
        let sa_b = sa.to_le_bytes();
        let sb_b = sb.to_le_bytes();
        let sc_b = sc.to_le_bytes();
        let ta_b = ta.to_le_bytes();
        let tb_b = tb.to_le_bytes();
        let al_b = alpha_bits.to_le_bytes();
        let be_b = beta.to_bits().to_le_bytes();
        let ok_b = lt_out_kind.to_le_bytes();
        let bi_b = epi.bias_ptr.to_le_bytes();
        let fl_b = epi.lt_flags.to_le_bytes();
        let fused_ka = pack_kernargs(
            &fused_meta,
            &[
                &a_b, &b_b, &d_b, &m_b, &n_b, &k_b, &lda_b, &ldb_b, &ldc_b, &sa_b, &sb_b, &sc_b,
                &ta_b, &tb_b, &al_b, &be_b, &ok_b, &bi_b, &zero_u64, &zero_u64, &fl_b,
            ],
        )?;

        Ok(Some((
            StagedStep::Kernel {
                kernel_handle: fused_handle,
                metadata: fused_meta,
                grid_dim: fused_grid,
                block_dim: fused_block,
                shared_mem: 0,
                kernarg_bytes: fused_ka,
            },
            2,
        )))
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
        let topo = self.topological_order()?;
        let mut staged_steps = Vec::with_capacity(topo.len());
        let mut steps = Vec::with_capacity(topo.len());
        let mut kernarg_allocs = Vec::new();
        let mut transient_pool_ptr: Option<u64> = None;
        let mut alias_stats = AliasStats::default();
        let mut fused_code_objects = Vec::new();
        let mut fused_pairs = 0usize;

        let build_res = (|| -> Result<(), RuntimeError> {
            let mut pos = 0usize;
            while pos < topo.len() {
                let idx = topo[pos];
                if enable_fusion && pos + 1 < topo.len() && topo[pos + 1] == idx + 1 {
                    if let Some(comp) = compiler {
                        if let Some((fused_staged, consumed)) = self.try_fuse_gemm_epilogue_staged(
                            &topo,
                            pos,
                            &*backend,
                            &memory,
                            comp,
                            isa,
                            device,
                            &mut fused_code_objects,
                        )? {
                            staged_steps.push(fused_staged);
                            fused_pairs += consumed - 1;
                            pos += consumed;
                            continue;
                        }
                        if let Some((fused_staged, consumed)) = self.try_fuse_chain_staged(
                            &topo,
                            pos,
                            &*backend,
                            &memory,
                            comp,
                            isa,
                            device,
                            &mut fused_code_objects,
                        )? {
                            staged_steps.push(fused_staged);
                            fused_pairs += consumed - 1;
                            pos += consumed;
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
                        let (active_handle, active_meta, active_ka);
                        if let Some((prom_handle, prom_meta)) =
                            promoted_kernels.and_then(|m| m.get(kernel_handle))
                        {
                            active_handle = *prom_handle;
                            active_meta = prom_meta.clone();
                            if let Some(raw) = raw_args {
                                let refs: Vec<&[u8]> = raw.iter().map(|v| v.as_slice()).collect();
                                active_ka = pack_kernargs(prom_meta, &refs)?;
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
                                active_ka = pack_kernargs(prom_meta, &extracted)?;
                            } else {
                                active_ka = kernarg_bytes.clone();
                            }
                        } else {
                            active_handle = *kernel_handle;
                            active_meta = metadata.clone();
                            active_ka = kernarg_bytes.clone();
                        }

                        staged_steps.push(StagedStep::Kernel {
                            kernel_handle: active_handle,
                            metadata: active_meta,
                            grid_dim: *grid_dim,
                            block_dim: *block_dim,
                            shared_mem: *shared_mem,
                            kernarg_bytes: active_ka,
                        });
                    }
                    GraphNode::MemcpyDtoD { dst, src, len } => {
                        staged_steps.push(StagedStep::MemcpyDtoD {
                            dst: *dst,
                            src: *src,
                            len: *len,
                        });
                    }
                    GraphNode::MemsetD8 { dst, value, count } => {
                        staged_steps.push(StagedStep::MemsetD8 {
                            dst: *dst,
                            value: *value,
                            count: *count,
                        });
                    }
                    GraphNode::MemsetD32 { dst, value, count } => {
                        let _ = count.checked_mul(4).ok_or_else(|| {
                            RuntimeError::InvalidArgument("MemsetD32 byte size overflow".to_owned())
                        })?;
                        staged_steps.push(StagedStep::MemsetD32 {
                            dst: *dst,
                            value: *value,
                            count: *count,
                        });
                    }
                    GraphNode::MemcpyHtoD { dst, data } => {
                        staged_steps.push(StagedStep::MemcpyHtoD {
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
                        staged_steps.push(StagedStep::MemcpyHtoDLive {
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
                        staged_steps.push(StagedStep::MemcpyDtoH {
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
                        staged_steps.push(StagedStep::MemcpyHtoH {
                            dst_host_addr: *dst_host_addr,
                            src_host_addr: *src_host_addr,
                            len: *len,
                        });
                    }
                    GraphNode::Barrier => {
                        staged_steps.push(StagedStep::Barrier);
                    }
                }
                pos += 1;
            }

            // Static activation lifetime liveness analysis & offset-packing planner
            if !self.transient_allocs.is_empty() {
                let enable_aliasing =
                    std::env::var("AMDA_DISABLE_ALIASING").as_deref() != Ok("1");
                let intervals =
                    compute_transient_liveness(&staged_steps, &self.transient_allocs);
                let plan: ActivationAliasPlan =
                    plan_activation_aliasing(&intervals, enable_aliasing);
                alias_stats = plan.stats;

                if plan.stats.physical_bytes > 0 {
                    let pool_base = memory.alloc(
                        &*backend,
                        device,
                        plan.stats.physical_bytes,
                        ALIAS_ALIGNMENT,
                    )?;
                    transient_pool_ptr = Some(pool_base);
                    rewrite_staged_transient_pointers(
                        &mut staged_steps,
                        &self.transient_allocs,
                        &plan,
                        pool_base,
                    )?;
                }
            }

            // Bake staged steps into pre-uploaded kernarg buffers and coalesced 64-byte AQL batches.
            let gpu_memops_enabled = self.force_gpu_memops
                || backend
                    .devices()
                    .get(device)
                    .is_some_and(|d| d.backend_name == "kfd")
                || std::env::var("AMDA_GRAPH_GPU_MEMOPS").as_deref() == Ok("1");
            let mut memop_code_obj: Option<CodeObjectId> = None;
            let ensure_memop_kernel = |comp: &Compiler,
                                       obj_slot: &mut Option<CodeObjectId>,
                                       code_objs: &mut Vec<CodeObjectId>,
                                       kname: &str|
             -> Result<(KernelHandle, KernelMetadata), RuntimeError> {
                let obj = match *obj_slot {
                    Some(o) => o,
                    None => {
                        let hsaco = comp.compile_module_bytes(
                            crate::launch::DTOD_KERNEL_PTX.as_bytes(),
                            isa,
                        )?;
                        let loaded = backend.load_code_object(device, &hsaco)?;
                        code_objs.push(loaded);
                        *obj_slot = Some(loaded);
                        loaded
                    }
                };
                Ok(backend.get_kernel(obj, kname)?)
            };

            for staged in staged_steps {
                match staged {
                    StagedStep::Kernel {
                        kernel_handle,
                        metadata,
                        grid_dim,
                        block_dim,
                        shared_mem,
                        kernarg_bytes,
                    } => {
                        let pkt = bake_kernel_dispatch_packet(
                            &*backend,
                            &memory,
                            device,
                            kernel_handle,
                            &metadata,
                            grid_dim,
                            block_dim,
                            shared_mem,
                            &kernarg_bytes,
                            &mut kernarg_allocs,
                        )?;
                        push_baked_aql_packet(&mut steps, pkt);
                    }
                    StagedStep::MemcpyDtoD { dst, src, len } => {
                        if len == 0 || dst == src {
                            continue;
                        }
                        if gpu_memops_enabled && dst.abs_diff(src) >= len as u64 {
                            if let Some(comp) = compiler {
                                let chosen = if dst.is_multiple_of(16)
                                    && src.is_multiple_of(16)
                                    && len.is_multiple_of(16)
                                {
                                    Some((crate::launch::DTOD_KERNEL_NAME, (len / 16) as u64))
                                } else if dst.is_multiple_of(4)
                                    && src.is_multiple_of(4)
                                    && len.is_multiple_of(4)
                                {
                                    Some((crate::launch::DTOD_U32_KERNEL_NAME, (len / 4) as u64))
                                } else {
                                    None
                                };
                                if let Some((kname, n_items)) = chosen {
                                    if let Ok((kh, km)) = ensure_memop_kernel(
                                        comp,
                                        &mut memop_code_obj,
                                        &mut fused_code_objects,
                                        kname,
                                    ) {
                                        let blocks = n_items
                                            .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                            .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                            as u32;
                                        let d_b = dst.to_le_bytes();
                                        let s_b = src.to_le_bytes();
                                        let n_b = n_items.to_le_bytes();
                                        let ka = pack_kernargs(&km, &[&d_b, &s_b, &n_b])?;
                                        let pkt = bake_kernel_dispatch_packet(
                                            &*backend,
                                            &memory,
                                            device,
                                            kh,
                                            &km,
                                            [blocks, 1, 1],
                                            [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                            0,
                                            &ka,
                                            &mut kernarg_allocs,
                                        )?;
                                        push_baked_aql_packet(&mut steps, pkt);
                                        continue;
                                    }
                                }
                            }
                        }
                        steps.push(BakedStep::MemcpyDtoD { dst, src, len });
                    }
                    StagedStep::MemsetD8 { dst, value, count } => {
                        if count == 0 {
                            continue;
                        }
                        if gpu_memops_enabled && dst.is_multiple_of(4) && count.is_multiple_of(4) {
                            if let Some(comp) = compiler {
                                if let Ok((kh, km)) = ensure_memop_kernel(
                                    comp,
                                    &mut memop_code_obj,
                                    &mut fused_code_objects,
                                    crate::launch::MEMSET_D32_KERNEL_NAME,
                                ) {
                                    let n_words = (count / 4) as u64;
                                    let word = u32::from_le_bytes([value; 4]);
                                    let blocks = n_words
                                        .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                        .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                        as u32;
                                    let d_b = dst.to_le_bytes();
                                    let v_b = word.to_le_bytes();
                                    let n_b = n_words.to_le_bytes();
                                    let ka = pack_kernargs(&km, &[&d_b, &v_b, &n_b])?;
                                    let pkt = bake_kernel_dispatch_packet(
                                        &*backend,
                                        &memory,
                                        device,
                                        kh,
                                        &km,
                                        [blocks, 1, 1],
                                        [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                        0,
                                        &ka,
                                        &mut kernarg_allocs,
                                    )?;
                                    push_baked_aql_packet(&mut steps, pkt);
                                    continue;
                                }
                            }
                        }
                        steps.push(BakedStep::MemsetD8 { dst, value, count });
                    }
                    StagedStep::MemsetD32 { dst, value, count } => {
                        if count == 0 {
                            continue;
                        }
                        if gpu_memops_enabled && dst.is_multiple_of(4) {
                            if let Some(comp) = compiler {
                                if let Ok((kh, km)) = ensure_memop_kernel(
                                    comp,
                                    &mut memop_code_obj,
                                    &mut fused_code_objects,
                                    crate::launch::MEMSET_D32_KERNEL_NAME,
                                ) {
                                    let n_words = count as u64;
                                    let blocks = n_words
                                        .div_ceil(u64::from(crate::launch::DTOD_BLOCK_THREADS))
                                        .clamp(1, crate::launch::DTOD_MAX_BLOCKS)
                                        as u32;
                                    let d_b = dst.to_le_bytes();
                                    let v_b = value.to_le_bytes();
                                    let n_b = n_words.to_le_bytes();
                                    let ka = pack_kernargs(&km, &[&d_b, &v_b, &n_b])?;
                                    let pkt = bake_kernel_dispatch_packet(
                                        &*backend,
                                        &memory,
                                        device,
                                        kh,
                                        &km,
                                        [blocks, 1, 1],
                                        [crate::launch::DTOD_BLOCK_THREADS, 1, 1],
                                        0,
                                        &ka,
                                        &mut kernarg_allocs,
                                    )?;
                                    push_baked_aql_packet(&mut steps, pkt);
                                    continue;
                                }
                            }
                        }
                        steps.push(BakedStep::MemsetD32 { dst, value, count });
                    }
                    StagedStep::MemcpyHtoD { dst, data } => {
                        steps.push(BakedStep::MemcpyHtoD { dst, data });
                    }
                    StagedStep::MemcpyHtoDLive {
                        dst,
                        src_host_addr,
                        len,
                    } => {
                        steps.push(BakedStep::MemcpyHtoDLive {
                            dst,
                            src_host_addr,
                            len,
                        });
                    }
                    StagedStep::MemcpyDtoH {
                        dst_host_addr,
                        src,
                        len,
                    } => {
                        steps.push(BakedStep::MemcpyDtoH {
                            dst_host_addr,
                            src,
                            len,
                        });
                    }
                    StagedStep::MemcpyHtoH {
                        dst_host_addr,
                        src_host_addr,
                        len,
                    } => {
                        steps.push(BakedStep::MemcpyHtoH {
                            dst_host_addr,
                            src_host_addr,
                            len,
                        });
                    }
                    StagedStep::Barrier => {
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
                        push_baked_aql_packet(&mut steps, pkt.to_bytes());
                    }
                }
            }
            Ok(())
        })();

        if let Err(err) = build_res {
            for ptr in kernarg_allocs {
                let _ = memory.free(&*backend, device, ptr);
            }
            if let Some(pool_ptr) = transient_pool_ptr {
                let _ = memory.free(&*backend, device, pool_ptr);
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
            transient_pool_ptr,
            alias_stats,
            captured_allocs: self.captured_allocs.clone(),
            fused_code_objects,
            fused_pairs,
            fusion_candidates,
        })
    }
}

enum StagedStep {
    Kernel {
        kernel_handle: KernelHandle,
        metadata: KernelMetadata,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem: u32,
        kernarg_bytes: Vec<u8>,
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

fn match_transient_alloc(val: u64, transients: &[TransientAlloc]) -> Option<(usize, u64)> {
    if val == 0 {
        return None;
    }
    for (idx, ta) in transients.iter().enumerate() {
        let end = ta.logical_ptr.saturating_add(ta.size as u64);
        if val >= ta.logical_ptr && val < end {
            return Some((idx, val - ta.logical_ptr));
        }
    }
    None
}

fn kernarg_pointer_slot_offsets(meta: &KernelMetadata, kernarg_len: usize) -> Vec<usize> {
    let mut offsets = Vec::new();
    if !meta.args.is_empty() {
        for arg in &meta.args {
            if arg.size >= 8 {
                let start = arg.offset as usize;
                let end = start.saturating_add(arg.size as usize).min(kernarg_len);
                if end < start.saturating_add(8) {
                    continue;
                }
                if arg.size == 8 {
                    offsets.push(start);
                } else {
                    for off in start..=(end - 8) {
                        if off % 8 == 0 || off == start {
                            offsets.push(off);
                        }
                    }
                }
            }
        }
    } else if kernarg_len >= 8 {
        offsets.extend((0..=(kernarg_len - 8)).step_by(8));
    }
    offsets
}

fn compute_transient_liveness(
    staged_steps: &[StagedStep],
    transients: &[TransientAlloc],
) -> Vec<LivenessInterval> {
    let mut spans: Vec<Option<(usize, usize)>> = vec![None; transients.len()];
    let mut record_touch = |step_idx: usize, addr: u64| {
        if let Some((buf_idx, _)) = match_transient_alloc(addr, transients) {
            spans[buf_idx] = Some(match spans[buf_idx] {
                Some((b, d)) => (b.min(step_idx), d.max(step_idx)),
                None => (step_idx, step_idx),
            });
        }
    };

    for (step_idx, step) in staged_steps.iter().enumerate() {
        match step {
            StagedStep::Kernel {
                metadata,
                kernarg_bytes,
                ..
            } => {
                for off in kernarg_pointer_slot_offsets(metadata, kernarg_bytes.len()) {
                    let s = &kernarg_bytes[off..off + 8];
                    let val =
                        u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                    record_touch(step_idx, val);
                }
            }
            StagedStep::MemcpyDtoD { dst, src, .. } => {
                record_touch(step_idx, *dst);
                record_touch(step_idx, *src);
            }
            StagedStep::MemsetD8 { dst, .. }
            | StagedStep::MemsetD32 { dst, .. }
            | StagedStep::MemcpyHtoD { dst, .. }
            | StagedStep::MemcpyHtoDLive { dst, .. } => {
                record_touch(step_idx, *dst);
            }
            StagedStep::MemcpyDtoH { src, .. } => {
                record_touch(step_idx, *src);
            }
            StagedStep::MemcpyHtoH { .. } | StagedStep::Barrier => {}
        }
    }

    transients
        .iter()
        .zip(spans)
        .map(|(ta, span)| LivenessInterval {
            logical_ptr: ta.logical_ptr,
            size: ta.size,
            span,
        })
        .collect()
}

fn rewrite_staged_transient_pointers(
    staged_steps: &mut [StagedStep],
    transients: &[TransientAlloc],
    plan: &ActivationAliasPlan,
    pool_base: u64,
) -> Result<(), RuntimeError> {
    let translate = |addr: u64| -> Result<u64, RuntimeError> {
        let Some((buf_idx, intra_off)) = match_transient_alloc(addr, transients) else {
            return Ok(addr);
        };
        let phys_off = plan.placements[buf_idx].physical_offset.ok_or_else(|| {
            RuntimeError::InvalidArgument(
                "referenced transient buffer missing physical offset assignment".to_owned(),
            )
        })?;
        pool_base
            .checked_add(phys_off as u64)
            .and_then(|p| p.checked_add(intra_off))
            .ok_or_else(|| {
                RuntimeError::InvalidArgument("aliased physical address overflow".to_owned())
            })
    };

    for step in staged_steps {
        match step {
            StagedStep::Kernel {
                metadata,
                kernarg_bytes,
                ..
            } => {
                for off in kernarg_pointer_slot_offsets(metadata, kernarg_bytes.len()) {
                    let s = &kernarg_bytes[off..off + 8];
                    let val =
                        u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                    let new_val = translate(val)?;
                    if new_val != val {
                        kernarg_bytes[off..off + 8].copy_from_slice(&new_val.to_le_bytes());
                    }
                }
            }
            StagedStep::MemcpyDtoD { dst, src, .. } => {
                *dst = translate(*dst)?;
                *src = translate(*src)?;
            }
            StagedStep::MemsetD8 { dst, .. }
            | StagedStep::MemsetD32 { dst, .. }
            | StagedStep::MemcpyHtoD { dst, .. }
            | StagedStep::MemcpyHtoDLive { dst, .. } => {
                *dst = translate(*dst)?;
            }
            StagedStep::MemcpyDtoH { src, .. } => {
                *src = translate(*src)?;
            }
            StagedStep::MemcpyHtoH { .. } | StagedStep::Barrier => {}
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bake_kernel_dispatch_packet(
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
) -> Result<[u8; 64], RuntimeError> {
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
    Ok(pkt.to_bytes())
}

fn push_baked_aql_packet(steps: &mut Vec<BakedStep>, pkt: [u8; 64]) {
    if let Some(BakedStep::AqlBatch(batch)) = steps.last_mut() {
        batch.push(pkt);
    } else {
        steps.push(BakedStep::AqlBatch(vec![pkt]));
    }
}

const GRAPH_MEMSET_CHUNK_BYTES: usize = 1024 * 1024;

enum BakedStep {
    AqlBatch(Vec<[u8; 64]>),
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

impl BakedStep {
    fn logical_len(&self) -> usize {
        match self {
            Self::AqlBatch(batch) => batch.len(),
            _ => 1,
        }
    }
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
    transient_pool_ptr: Option<u64>,
    alias_stats: AliasStats,
    captured_allocs: Option<Arc<CapturedAllocsGuard>>,
    fused_code_objects: Vec<CodeObjectId>,
    fused_pairs: usize,
    pub fusion_candidates: Vec<FusionCandidate>,
}

impl ExecutableGraph {
    /// Returns the number of pre-baked execution steps.
    pub fn step_count(&self) -> usize {
        self.steps.iter().map(BakedStep::logical_len).sum()
    }

    /// Returns how many producer-consumer kernel pairs were fused into single AQL packets.
    pub fn fused_pairs(&self) -> usize {
        self.fused_pairs
    }

    /// Returns how many captured `cudaMallocAsync` buffers are owned by this graph.
    pub fn captured_alloc_count(&self) -> usize {
        self.captured_allocs.as_ref().map_or(0, |g| g.len())
    }

    /// Returns static activation lifetime aliasing statistics for this instantiated graph.
    pub fn alias_stats(&self) -> AliasStats {
        self.alias_stats
    }

    /// Returns the base address of the compacted transient activation VRAM pool, if allocated.
    pub fn transient_pool_ptr(&self) -> Option<u64> {
        self.transient_pool_ptr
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
                    BakedStep::AqlBatch(batch) => {
                        self.backend.submit_aql_packets(stream.queue_id, batch)?;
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
        if !self.kernarg_allocs.is_empty()
            || self.transient_pool_ptr.is_some()
            || !self.fused_code_objects.is_empty()
        {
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
        if let Some(pool_ptr) = self.transient_pool_ptr.take() {
            let _ = self.memory.free(&*self.backend, self.device, pool_ptr);
        }
        for obj in self.fused_code_objects.drain(..) {
            let _ = self.backend.unload_code_object(obj);
        }
        let _ = self.captured_allocs.take();
    }
}
