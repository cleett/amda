//! Launches with more shared memory than the hardware has LDS.
//!
//! The variant that keeps the excess in VRAM is compiled on the first such launch of a kernel; see
//! [`amda_compiler::lds_spill`] for the code generation. One slab per context serves all launches,
//! since every workgroup claims and releases its own slot.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use amda_compiler::lds_spill::{
    is_lds_spill_eligible, lds_spill_data_offset, lds_spill_kernel, lds_spill_slab_bytes,
    LDS_SPILL_GROUP_BYTES, LDS_SPILL_MAX_SHARED_BYTES,
};
use amda_compiler::{tier1_has_external_llvm, CompileTier, IrKernel, IrModule};
use amda_elf::KernelMetadata;
use amda_hal::{CodeObjectId, KernelHandle};

use crate::context::Context;
use crate::error::RuntimeError;
use crate::module::{effective_group_segment_size, KernelFunction};

/// What to launch instead of a kernel whose shared memory does not fit into LDS.
#[derive(Debug, Clone)]
pub struct SpillLaunch {
    pub func: Arc<KernelFunction>,
    pub kernarg: Vec<u8>,
}

/// Raw spill kernel parameters used by `ExecutionGraph` instantiation and in-place updates.
#[derive(Debug, Clone)]
pub(crate) struct RawSpillLaunch {
    pub handle: KernelHandle,
    pub metadata: KernelMetadata,
    pub kernarg: Vec<u8>,
    pub slab_ptr: u64,
    pub max_dynamic_shared_bytes: usize,
}

/// Per-context slab and the spill variants compiled so far, keyed by the original kernel.
#[derive(Default)]
pub(crate) struct LdsSpill {
    slab: Option<u64>,
    kernels: HashMap<KernelHandle, (Arc<KernelFunction>, CodeObjectId)>,
    eligible: HashMap<KernelHandle, bool>,
}

impl Context {
    /// Largest dynamic shared memory `func` can be launched with when the part beyond the LDS limit
    /// is kept in VRAM. `None` if the kernel uses no shared memory or cannot be recompiled.
    pub fn lds_spill_max_dynamic_bytes(&self, func: &KernelFunction) -> Option<usize> {
        self.lds_spill_max_dynamic_bytes_raw(
            func.handle,
            &func.metadata,
            func.ir_kernel.as_deref(),
        )
    }

    pub(crate) fn lds_spill_max_dynamic_bytes_raw(
        &self,
        handle: KernelHandle,
        metadata: &KernelMetadata,
        ir_kernel: Option<&IrKernel>,
    ) -> Option<usize> {
        let mut state = self.lds_spill.lock().expect("lds spill lock");
        let eligible = *state.eligible.entry(handle).or_insert_with(|| {
            self.device_info().features.lds_bytes_per_cu == LDS_SPILL_GROUP_BYTES
                && ir_kernel.is_some_and(is_lds_spill_eligible)
                && (tier1_has_external_llvm()
                    || self.device_info().backend_name == "mock-virtual-gpu")
        });
        eligible.then(|| {
            let fixed = metadata.group_segment_fixed_size.next_multiple_of(16);
            LDS_SPILL_MAX_SHARED_BYTES.saturating_sub(fixed) as usize
        })
    }

    /// Raw spill lookup used by `ExecutionGraph` instantiation when a captured `fattn_tile` /
    /// `mmq_few` / PTX kernel falls through native interception with `shared_mem` exceeding LDS.
    pub(crate) fn lds_spill_raw(
        &self,
        handle: KernelHandle,
        metadata: &KernelMetadata,
        ir_kernel: Option<&IrKernel>,
        shared_mem: u32,
        kernarg_bytes: &[u8],
    ) -> Result<Option<RawSpillLaunch>, RuntimeError> {
        let total =
            effective_group_segment_size(metadata.group_segment_fixed_size, shared_mem);
        let Some(max_dyn) = self.lds_spill_max_dynamic_bytes_raw(handle, metadata, ir_kernel)
        else {
            return Ok(None);
        };
        if total <= self.device_info().features.lds_bytes_per_cu || shared_mem as usize > max_dyn {
            return Ok(None);
        }
        let mut state = self.lds_spill.lock().expect("lds spill lock");
        let slab = match state.slab {
            Some(slab) => slab,
            None => *state.slab.insert(self.alloc_lds_spill_slab()?),
        };
        let spilled = match state.kernels.entry(handle) {
            Entry::Occupied(e) => Arc::clone(&e.get().0),
            Entry::Vacant(e) => {
                let (h, m, obj) = self.compile_lds_spill_raw(metadata, ir_kernel)?;
                let kf = Arc::new(KernelFunction::plain_spilled(m.name.clone(), h, m));
                Arc::clone(&e.insert((kf, obj)).0)
            }
        };
        let mut ka = vec![0u8; spilled.metadata.kernarg_segment_size as usize];
        let n = kernarg_bytes.len().min(metadata.kernarg_segment_size as usize);
        ka[..n].copy_from_slice(&kernarg_bytes[..n]);
        let slab_off = (metadata.kernarg_segment_size as usize).next_multiple_of(8);
        ka[slab_off..slab_off + 8].copy_from_slice(&slab.to_le_bytes());
        Ok(Some(RawSpillLaunch {
            handle: spilled.handle,
            metadata: spilled.metadata.clone(),
            kernarg: ka,
            slab_ptr: slab,
            max_dynamic_shared_bytes: max_dyn,
        }))
    }

    /// Returns the kernel and kernarg segment to launch instead of `func` when `shared_mem` exceeds
    /// the LDS limit, or `None` if `func` fits or has no spill variant. The returned kernel is
    /// launched with a dynamic shared size of 0.
    pub fn lds_spill_launch(
        &self,
        func: &KernelFunction,
        shared_mem: u32,
        kernarg_bytes: &[u8],
    ) -> Result<Option<SpillLaunch>, RuntimeError> {
        let total =
            effective_group_segment_size(func.metadata.group_segment_fixed_size, shared_mem);
        if total <= self.device_info().features.lds_bytes_per_cu
            || self
                .lds_spill_max_dynamic_bytes(func)
                .is_none_or(|max| shared_mem as usize > max)
        {
            return Ok(None);
        }
        let mut state = self.lds_spill.lock().expect("lds spill lock");
        let slab = match state.slab {
            Some(slab) => slab,
            None => *state.slab.insert(self.alloc_lds_spill_slab()?),
        };
        let spilled = match state.kernels.entry(func.handle) {
            Entry::Occupied(e) => Arc::clone(&e.get().0),
            Entry::Vacant(e) => Arc::clone(&e.insert(self.compile_lds_spill(func)?).0),
        };
        let mut ka = vec![0u8; spilled.metadata.kernarg_segment_size as usize];
        let n = kernarg_bytes.len().min(func.metadata.kernarg_segment_size as usize);
        ka[..n].copy_from_slice(&kernarg_bytes[..n]);
        let slab_off = (func.metadata.kernarg_segment_size as usize).next_multiple_of(8);
        ka[slab_off..slab_off + 8].copy_from_slice(&slab.to_le_bytes());
        Ok(Some(SpillLaunch { func: spilled, kernarg: ka }))
    }

    /// The LDS of a compute unit holds one spill workgroup at a time. Twice as many slots leave room
    /// for workgroups the scheduler has preempted.
    fn alloc_lds_spill_slab(&self) -> Result<u64, RuntimeError> {
        let slots = self.device_info().features.compute_units.max(1) * 2;
        let slab = self.alloc(lds_spill_slab_bytes(slots))?;
        let mut header = vec![0u8; lds_spill_data_offset(slots) as usize];
        header[..4].copy_from_slice(&slots.to_le_bytes());
        if let Err(e) = self.copy_htod(slab, &header) {
            let _ = self.free(slab);
            return Err(e);
        }
        Ok(slab)
    }

    fn compile_lds_spill_raw(
        &self,
        orig_meta: &KernelMetadata,
        ir_kernel: Option<&IrKernel>,
    ) -> Result<(KernelHandle, KernelMetadata, CodeObjectId), RuntimeError> {
        let too_large = || {
            RuntimeError::InvalidArgument(format!(
                "no spill variant for {} with more than {LDS_SPILL_GROUP_BYTES} B of shared memory",
                orig_meta.name
            ))
        };
        let kernel = ir_kernel.and_then(lds_spill_kernel).ok_or_else(too_large)?;
        let name = kernel.name.clone();
        let isa = self.device_info().isa;
        let module = IrModule { target: isa, kernels: vec![kernel] };
        self.flush_dirty_queues()?;
        let art = self.compiler().compile_ir_at_tier(&module, isa, CompileTier::Tier1Optimizing)?;
        if art.tier != CompileTier::Tier1Optimizing {
            return Err(too_large());
        }
        let code_object = self.backend().load_code_object(self.device_index(), &art.hsaco)?;
        let (handle, metadata) = match self.backend().get_kernel(code_object, &name) {
            Ok(v) => v,
            Err(e) => {
                let _ = self.backend().unload_code_object(code_object);
                return Err(e.into());
            }
        };
        self.needs_sys_acquire.store(true, Ordering::Release);
        Ok((handle, metadata, code_object))
    }

    fn compile_lds_spill(
        &self,
        func: &KernelFunction,
    ) -> Result<(Arc<KernelFunction>, CodeObjectId), RuntimeError> {
        let (handle, metadata, code_object) =
            self.compile_lds_spill_raw(&func.metadata, func.ir_kernel.as_deref())?;
        Ok((
            Arc::new(func.with_plain_kernel(metadata.name.clone(), handle, metadata)),
            code_object,
        ))
    }

    /// Unloads the spill variants of the given kernels. The caller has flushed the queues.
    pub(crate) fn unload_lds_spill(&self, handles: impl IntoIterator<Item = KernelHandle>) {
        let mut state = self.lds_spill.lock().expect("lds spill lock");
        for h in handles {
            state.eligible.remove(&h);
            if let Some((_, obj)) = state.kernels.remove(&h) {
                let _ = self.backend().unload_code_object(obj);
            }
        }
    }

    /// Releases every spill variant and the slab.
    pub(crate) fn drop_lds_spill(&self) {
        let Ok(mut state) = self.lds_spill.lock() else { return };
        for (_, (_, obj)) in state.kernels.drain() {
            let _ = self.backend().unload_code_object(obj);
        }
        if let Some(slab) = state.slab.take() {
            let _ = self.free(slab);
        }
    }
}
