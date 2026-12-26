use super::*;
use crate::types::{CUarray, CUarray3dDescriptor, CudaChannelFormatDesc, CudaExtent};
use amda_compiler::surface::SurfaceDescriptor;

const SURFACE_LOAD_STORE: c_uint = 2;
pub(super) const ROW_ALIGNMENT: usize = 32;
pub(super) const MAX_TEXEL_BYTES: usize = 16; // Four 32-bit channels.


struct Storage {
    context: Arc<Context>,
    address: u64,
}

impl Storage {
    fn allocate(context: Arc<Context>, size: usize) -> Result<Self, CUresult> {
        let address = context.alloc(size).map_err(map_runtime_err)?;
        Ok(Self { context, address })
    }

    fn release(&mut self) -> Result<(), CUresult> {
        if self.address != 0 {
            self.context.free(self.address).map_err(map_runtime_err)?;
            self.address = 0;
        }
        Ok(())
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

struct Array {
    ctx_id: usize,
    storage: Storage,
    props: CUarray3dDescriptor,
    layout: SurfaceDescriptor,
    bindings: usize,
}

struct Binding {
    storage: Storage,
    array: usize,
}

#[derive(Default)]
pub(super) struct SurfaceResources {
    arrays: HashMap<usize, Array>,
    bindings: HashMap<(usize, u64), Binding>,
}

impl SurfaceResources {
    pub(super) fn reset_context(&mut self, id: usize) {
        self.bindings.retain(|&(ctx_id, _), _| ctx_id != id);
        self.arrays.retain(|_, array| array.ctx_id != id);
    }

    pub(super) fn reset_device(&mut self, device: usize) {
        self.bindings.retain(|_, binding| binding.storage.context.device_index() != device);
        self.arrays.retain(|_, array| array.storage.context.device_index() != device);
    }
}

const FORMATS: &[(c_uint, c_int, c_uint)] = &[
    (1, 8, 1), (2, 16, 1), (3, 32, 1), // CU_AD_FORMAT_UNSIGNED_INT*
    (8, 8, 0), (9, 16, 0), (10, 32, 0), // CU_AD_FORMAT_SIGNED_INT*
    (16, 16, 2), (32, 32, 2), // CU_AD_FORMAT_HALF, CU_AD_FORMAT_FLOAT
];

pub(crate) fn array_props(desc: CudaChannelFormatDesc, extent: CudaExtent, flags: c_uint) -> Result<CUarray3dDescriptor, crate::types::CudaErrorT> {
    use crate::types::CudaErrorT;
    if desc.f > 3 {
        return Err(CudaErrorT::CudaErrorNotSupported);
    }
    let channels = match [desc.x, desc.y, desc.z, desc.w] {
        [_, 0, 0, 0] => 1,
        [x, y, 0, 0] if x == y => 2,
        [x, y, z, w] if x == y && x == z && x == w => 4,
        _ => return Err(CudaErrorT::CudaErrorInvalidChannelDescriptor),
    };
    let format = FORMATS.iter().find(|&&(_, bits, kind)| bits == desc.x && kind == desc.f)
        .map(|&(format, _, _)| format)
        .ok_or(CudaErrorT::CudaErrorInvalidChannelDescriptor)?;
    Ok(CUarray3dDescriptor { extent, flags, channels, format })
}

pub(crate) fn channel_desc(props: CUarray3dDescriptor) -> CudaChannelFormatDesc {
    let &(_, bits, kind) = FORMATS.iter().find(|&&(format, _, _)| format == props.format).expect("validated array format");
    CudaChannelFormatDesc {
        x: bits, y: if props.channels > 1 { bits } else { 0 },
        z: if props.channels == 4 { bits } else { 0 }, w: if props.channels == 4 { bits } else { 0 }, f: kind,
    }
}

pub(crate) fn create_array(
    (ctx_id, ctx): (usize, Arc<Context>),
    props: CUarray3dDescriptor,
) -> Result<CUarray, CUresult> {
    let CudaExtent { width, height, depth } = props.extent;
    if width == 0 || (height == 0 && depth != 0) || !matches!(props.channels, 1 | 2 | 4) {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if props.flags & !SURFACE_LOAD_STORE != 0 {
        return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
    }
    let &(_, bits, _) = FORMATS.iter().find(|&&(format, _, _)| format == props.format)
        .ok_or(CUresult::CUDA_ERROR_NOT_SUPPORTED)?;
    let row_bytes = width.checked_mul(bits as usize / 8 * props.channels as usize)
        .filter(|&n| n <= i32::MAX as usize).ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    let rows = height.max(1);
    let slices = depth.max(1);
    if rows > i32::MAX as usize || slices > i32::MAX as usize {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    // Preserve natural alignment of every supported vector transfer on every row.
    let row_pitch = row_bytes.next_multiple_of(ROW_ALIGNMENT);
    let slice_pitch = row_pitch.checked_mul(rows).and_then(|n| u32::try_from(n).ok())
        .ok_or(CUresult::CUDA_ERROR_NOT_SUPPORTED)?;
    let size = (slice_pitch as usize).checked_mul(slices).filter(|&n| n <= isize::MAX as usize)
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if invalidate_device_captures(ctx.device_index()) {
        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    }
    let storage = Storage::allocate(ctx, size)?;
    let layout = SurfaceDescriptor {
        address: storage.address, row_bytes: row_bytes as u32, row_pitch: row_pitch as u32,
        rows: rows as u32, slice_pitch, slices: slices as u32,
        dimensions: if depth != 0 { 3 } else if height != 0 { 2 } else { 1 },
    };
    let mut g = global().lock().expect("global lock");
    if !g.contexts.contains_key(&ctx_id) {
        return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
    }
    let id = g.alloc_handle();
    g.surface_resources.arrays.insert(id, Array { ctx_id, storage, props, layout, bindings: 0 });
    Ok(id as CUarray)
}

pub(crate) fn describe_array(ctx_id: usize, handle: CUarray) -> Result<CUarray3dDescriptor, CUresult> {
    let g = global().lock().expect("global lock");
    g.surface_resources.arrays.get(&(handle as usize)).filter(|array| array.ctx_id == ctx_id)
        .map(|array| array.props).ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)
}

fn prepare_resource_update(ctx: &Context) -> Result<(), CUresult> {
    if invalidate_device_captures(ctx.device_index()) {
        return Err(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    }
    flush_all_deferred_streams()
}

pub(crate) fn destroy_array((ctx_id, ctx): (usize, Arc<Context>), handle: CUarray) -> Result<(), CUresult> {
    prepare_resource_update(&ctx)?;
    let mut g = global().lock().expect("global lock");
    let array = g.surface_resources.arrays.get_mut(&(handle as usize)).filter(|array| array.ctx_id == ctx_id)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    if array.bindings != 0 {
        return Err(CUresult::CUDA_ERROR_ARRAY_IS_MAPPED);
    }
    array.storage.release()?;
    g.surface_resources.arrays.remove(&(handle as usize));
    Ok(())
}

pub(crate) fn create_surface((ctx_id, ctx): (usize, Arc<Context>), handle: CUarray) -> Result<u64, CUresult> {
    prepare_resource_update(&ctx)?;
    let mut g = global().lock().expect("global lock");
    let array = g.surface_resources.arrays.get_mut(&(handle as usize)).filter(|array| array.ctx_id == ctx_id)
        .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
    if array.props.flags & SURFACE_LOAD_STORE == 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let storage = Storage::allocate(ctx, SurfaceDescriptor::SIZE)?;
    storage.context.copy_htod(storage.address, &array.layout.to_le_bytes()).map_err(map_runtime_err)?;
    let object = storage.address;
    array.bindings += 1;
    g.surface_resources.bindings.insert((ctx_id, object), Binding { storage, array: handle as usize });
    Ok(object)
}

pub(crate) fn destroy_surface((ctx_id, ctx): (usize, Arc<Context>), object: u64) -> Result<(), CUresult> {
    prepare_resource_update(&ctx)?;
    let mut g = global().lock().expect("global lock");
    let binding = g.surface_resources.bindings.get_mut(&(ctx_id, object))
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    binding.storage.release()?;
    let array = binding.array;
    g.surface_resources.bindings.remove(&(ctx_id, object));
    g.surface_resources.arrays.get_mut(&array).expect("bound CUDA array").bindings -= 1;
    Ok(())
}

#[no_mangle]
pub extern "C" fn cuArray3DCreate_v2(output: *mut CUarray, desc: *const CUarray3dDescriptor) -> CUresult {
    ffi_try(|| {
        if output.is_null() || desc.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let array = create_array(current_context()?, unsafe { *desc })?;
        unsafe { *output = array; }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuArray3DGetDescriptor_v2(output: *mut CUarray3dDescriptor, array: CUarray) -> CUresult {
    ffi_try(|| {
        if output.is_null() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let desc = describe_array(current_context()?.0, array)?;
        unsafe { *output = desc; }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cuArrayDestroy(array: CUarray) -> CUresult {
    ffi_try(|| destroy_array(current_context()?, array))
}
