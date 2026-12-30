//! Zero-dependency (`std`-only) clean-room `libnvJitLink.so.{12,13}` in-memory PTX/ELF linker.
//!
//! Accepts PTX modules (merged cleanly with deduplicated `.version`/`.target`/`.address_size`
//! headers), raw `\x7FELF` HSACO/cubin images, and `0xBA55ED50` fatbins. Emits linked output
//! consumable directly by AMDA's `cuModuleLoadData` and `cuLibraryLoadData`.

use core::ffi::{c_char, c_int, c_void, CStr};
use std::collections::HashMap;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub type nvJitLinkHandle = *mut c_void;

pub const NVJITLINK_SUCCESS: c_int = 0;
pub const NVJITLINK_ERROR_UNRECOGNIZED_OPTION: c_int = 1;
pub const NVJITLINK_ERROR_MISSING_ARCH: c_int = 2;
pub const NVJITLINK_ERROR_INVALID_INPUT: c_int = 3;
pub const NVJITLINK_ERROR_PTX_COMPILE: c_int = 4;
pub const NVJITLINK_ERROR_NVVM_COMPILE: c_int = 5;
pub const NVJITLINK_ERROR_INTERNAL: c_int = 6;

const NVJITLINK_INPUT_CUBIN: c_int = 1;
const NVJITLINK_INPUT_PTX: c_int = 2;
const NVJITLINK_INPUT_LTOIR: c_int = 3;
const NVJITLINK_INPUT_FATBIN: c_int = 4;
const NVJITLINK_INPUT_OBJECT: c_int = 5;
const NVJITLINK_INPUT_LIBRARY: c_int = 6;
const NVJITLINK_INPUT_INDEX: c_int = 7;
const NVJITLINK_INPUT_ANY: c_int = 10;

#[derive(Default)]
struct LinkState {
    ptx_modules: Vec<String>,
    binary_images: Vec<Vec<u8>>,
    linked_cubin: Option<Vec<u8>>,
    linked_ptx: Option<Vec<u8>>,
    info_log: String,
    error_log: String,
}

static NEXT_LINK_HANDLE: AtomicU64 = AtomicU64::new(0x9001);
static LINK_HANDLES: OnceLock<Mutex<HashMap<usize, LinkState>>> = OnceLock::new();

fn handles() -> &'static Mutex<HashMap<usize, LinkState>> {
    LINK_HANDLES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn jl_try<F>(f: F) -> c_int
where
    F: FnOnce() -> Result<(), c_int>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => NVJITLINK_SUCCESS,
        Ok(Err(code)) => code,
        Err(_) => NVJITLINK_ERROR_INTERNAL,
    }
}

fn is_elf(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[0..4] == [0x7F, b'E', b'L', b'F']
}

fn is_fatbin(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == 0xBA55_ED50
}

fn merge_ptx_modules(modules: &[String]) -> String {
    if modules.len() == 1 {
        return modules[0].clone();
    }
    let mut out = String::new();
    let mut saw_version = false;
    let mut saw_target = false;
    let mut saw_addr_size = false;
    for m in modules {
        for line in m.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with(".version ") {
                if saw_version {
                    continue;
                }
                saw_version = true;
            } else if trimmed.starts_with(".target ") {
                if saw_target {
                    continue;
                }
                saw_target = true;
            } else if trimmed.starts_with(".address_size ") {
                if saw_addr_size {
                    continue;
                }
                saw_addr_size = true;
            }
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }
    out
}

fn ingest_bytes(st: &mut LinkState, input_type: c_int, data: &[u8]) -> Result<(), c_int> {
    if data.is_empty() {
        st.error_log = "empty nvJitLink input buffer".to_owned();
        return Err(NVJITLINK_ERROR_INVALID_INPUT);
    }
    match input_type {
        NVJITLINK_INPUT_CUBIN | NVJITLINK_INPUT_FATBIN => {
            st.binary_images.push(data.to_vec());
            Ok(())
        }
        NVJITLINK_INPUT_PTX => {
            let clean = match data.iter().position(|&b| b == 0) {
                Some(nul) => &data[..nul],
                None => data,
            };
            let s = core::str::from_utf8(clean).map_err(|_| {
                st.error_log = "PTX input is not valid UTF-8".to_owned();
                NVJITLINK_ERROR_INVALID_INPUT
            })?;
            st.ptx_modules.push(s.to_owned());
            Ok(())
        }
        NVJITLINK_INPUT_LTOIR
        | NVJITLINK_INPUT_OBJECT
        | NVJITLINK_INPUT_LIBRARY
        | NVJITLINK_INPUT_INDEX
        | NVJITLINK_INPUT_ANY => {
            if is_elf(data) || is_fatbin(data) {
                st.binary_images.push(data.to_vec());
                return Ok(());
            }
            let clean = match data.iter().position(|&b| b == 0) {
                Some(nul) => &data[..nul],
                None => data,
            };
            if let Ok(s) = core::str::from_utf8(clean) {
                if s.contains(".entry")
                    || s.contains(".version")
                    || s.contains(".func")
                    || s.contains(".target")
                {
                    st.ptx_modules.push(s.to_owned());
                    return Ok(());
                }
            }
            st.error_log = "unrecognized nvJitLink object format".to_owned();
            Err(NVJITLINK_ERROR_INVALID_INPUT)
        }
        _ => {
            st.error_log = format!("unsupported nvJitLink input type {input_type}");
            Err(NVJITLINK_ERROR_INVALID_INPUT)
        }
    }
}

#[no_mangle]
pub extern "C" fn nvJitLinkVersion(major: *mut c_int, minor: *mut c_int) -> c_int {
    if major.is_null() || minor.is_null() {
        return NVJITLINK_ERROR_INVALID_INPUT;
    }
    unsafe {
        *major = 12;
        *minor = 8;
    }
    NVJITLINK_SUCCESS
}

#[no_mangle]
pub extern "C" fn nvJitLinkCreate(
    handle: *mut nvJitLinkHandle,
    _num_options: u32,
    _options: *const *const c_char,
) -> c_int {
    jl_try(|| {
        if handle.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let id = NEXT_LINK_HANDLE.fetch_add(1, Ordering::Relaxed) as usize;
        handles()
            .lock()
            .expect("nvjitlink lock")
            .insert(id, LinkState::default());
        unsafe {
            *handle = id as nvJitLinkHandle;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkDestroy(handle: *mut nvJitLinkHandle) -> c_int {
    jl_try(|| {
        if handle.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let id = unsafe { *handle } as usize;
        handles()
            .lock()
            .expect("nvjitlink lock")
            .remove(&id)
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        unsafe {
            *handle = core::ptr::null_mut();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkAddData(
    handle: nvJitLinkHandle,
    input_type: c_int,
    data: *const c_void,
    size: usize,
    _name: *const c_char,
) -> c_int {
    jl_try(|| {
        if handle.is_null() || data.is_null() || size == 0 {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let slice = unsafe { core::slice::from_raw_parts(data as *const u8, size) };
        let mut map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get_mut(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        ingest_bytes(st, input_type, slice)
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkAddFile(
    handle: nvJitLinkHandle,
    input_type: c_int,
    file_name: *const c_char,
) -> c_int {
    jl_try(|| {
        if handle.is_null() || file_name.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let path = unsafe { CStr::from_ptr(file_name) }
            .to_str()
            .map_err(|_| NVJITLINK_ERROR_INVALID_INPUT)?;
        let bytes = fs::read(path).map_err(|_| NVJITLINK_ERROR_INVALID_INPUT)?;
        let mut map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get_mut(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        ingest_bytes(st, input_type, &bytes)
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkComplete(handle: nvJitLinkHandle) -> c_int {
    jl_try(|| {
        if handle.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let mut map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get_mut(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        if !st.ptx_modules.is_empty() {
            let mut merged = merge_ptx_modules(&st.ptx_modules).into_bytes();
            merged.push(0);
            st.linked_ptx = Some(merged.clone());
            if st.binary_images.is_empty() {
                st.linked_cubin = Some(merged);
            } else {
                st.linked_cubin = st.binary_images.first().cloned();
            }
            st.info_log = "amda-nvjitlink: linked PTX/image payload".to_owned();
            return Ok(());
        }
        if let Some(bin) = st.binary_images.first() {
            st.linked_cubin = Some(bin.clone());
            st.info_log = "amda-nvjitlink: passed through ELF/fatbin payload".to_owned();
            return Ok(());
        }
        st.error_log = "no inputs added to nvJitLink handle".to_owned();
        Err(NVJITLINK_ERROR_INVALID_INPUT)
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkGetLinkedCubinSize(
    handle: nvJitLinkHandle,
    size: *mut usize,
) -> c_int {
    jl_try(|| {
        if handle.is_null() || size.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        let Some(cubin) = st.linked_cubin.as_ref() else {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        };
        unsafe {
            *size = cubin.len();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkGetLinkedCubin(handle: nvJitLinkHandle, cubin: *mut c_void) -> c_int {
    jl_try(|| {
        if handle.is_null() || cubin.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        let Some(src) = st.linked_cubin.as_ref() else {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        };
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), cubin as *mut u8, src.len());
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkGetLinkedPtxSize(handle: nvJitLinkHandle, size: *mut usize) -> c_int {
    jl_try(|| {
        if handle.is_null() || size.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        let Some(ptx) = st.linked_ptx.as_ref() else {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        };
        unsafe {
            *size = ptx.len();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkGetLinkedPtx(handle: nvJitLinkHandle, ptx: *mut c_char) -> c_int {
    jl_try(|| {
        if handle.is_null() || ptx.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        let Some(src) = st.linked_ptx.as_ref() else {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        };
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), ptx as *mut u8, src.len());
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkGetErrorLogSize(handle: nvJitLinkHandle, size: *mut usize) -> c_int {
    jl_try(|| {
        if handle.is_null() || size.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        unsafe {
            *size = st.error_log.len() + 1;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkGetErrorLog(handle: nvJitLinkHandle, log: *mut c_char) -> c_int {
    jl_try(|| {
        if handle.is_null() || log.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        unsafe {
            core::ptr::copy_nonoverlapping(st.error_log.as_ptr(), log as *mut u8, st.error_log.len());
            *log.add(st.error_log.len()) = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkGetInfoLogSize(handle: nvJitLinkHandle, size: *mut usize) -> c_int {
    jl_try(|| {
        if handle.is_null() || size.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        unsafe {
            *size = st.info_log.len() + 1;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvJitLinkGetInfoLog(handle: nvJitLinkHandle, log: *mut c_char) -> c_int {
    jl_try(|| {
        if handle.is_null() || log.is_null() {
            return Err(NVJITLINK_ERROR_INVALID_INPUT);
        }
        let map = handles().lock().expect("nvjitlink lock");
        let st = map
            .get(&(handle as usize))
            .ok_or(NVJITLINK_ERROR_INVALID_INPUT)?;
        unsafe {
            core::ptr::copy_nonoverlapping(st.info_log.as_ptr(), log as *mut u8, st.info_log.len());
            *log.add(st.info_log.len()) = 0;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvjitlink_merges_ptx_modules_and_passes_through_elf() {
        let mut maj = 0;
        let mut min = 0;
        assert_eq!(nvJitLinkVersion(&mut maj, &mut min), NVJITLINK_SUCCESS);
        assert_eq!((maj, min), (12, 8));

        let mut h: nvJitLinkHandle = core::ptr::null_mut();
        assert_eq!(nvJitLinkCreate(&mut h, 0, core::ptr::null()), NVJITLINK_SUCCESS);
        let ptx1 = b".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry a() { ret; }\n";
        let ptx2 = b".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry b() { ret; }\n";
        assert_eq!(
            nvJitLinkAddData(h, NVJITLINK_INPUT_PTX, ptx1.as_ptr() as *const c_void, ptx1.len(), core::ptr::null()),
            NVJITLINK_SUCCESS
        );
        assert_eq!(
            nvJitLinkAddData(h, NVJITLINK_INPUT_PTX, ptx2.as_ptr() as *const c_void, ptx2.len(), core::ptr::null()),
            NVJITLINK_SUCCESS
        );
        assert_eq!(nvJitLinkComplete(h), NVJITLINK_SUCCESS);
        let mut ptx_sz = 0usize;
        assert_eq!(nvJitLinkGetLinkedPtxSize(h, &mut ptx_sz), NVJITLINK_SUCCESS);
        let mut ptx_buf = vec![0u8; ptx_sz];
        assert_eq!(
            nvJitLinkGetLinkedPtx(h, ptx_buf.as_mut_ptr() as *mut c_char),
            NVJITLINK_SUCCESS
        );
        let linked = CStr::from_bytes_until_nul(&ptx_buf).unwrap().to_str().unwrap();
        assert_eq!(linked.matches(".version 8.0").count(), 1);
        assert!(linked.contains(".entry a()") && linked.contains(".entry b()"));
        assert_eq!(nvJitLinkDestroy(&mut h), NVJITLINK_SUCCESS);
        assert!(h.is_null());

        let mut h2: nvJitLinkHandle = core::ptr::null_mut();
        assert_eq!(nvJitLinkCreate(&mut h2, 0, core::ptr::null()), NVJITLINK_SUCCESS);
        let elf = b"\x7fELF\x02\x01\x01\x00FAKEHSACO";
        assert_eq!(
            nvJitLinkAddData(h2, NVJITLINK_INPUT_CUBIN, elf.as_ptr() as *const c_void, elf.len(), core::ptr::null()),
            NVJITLINK_SUCCESS
        );
        assert_eq!(nvJitLinkComplete(h2), NVJITLINK_SUCCESS);
        let mut csz = 0usize;
        assert_eq!(nvJitLinkGetLinkedCubinSize(h2, &mut csz), NVJITLINK_SUCCESS);
        let mut cbuf = vec![0u8; csz];
        assert_eq!(
            nvJitLinkGetLinkedCubin(h2, cbuf.as_mut_ptr() as *mut c_void),
            NVJITLINK_SUCCESS
        );
        assert_eq!(cbuf.as_slice(), elf);
        assert_eq!(nvJitLinkDestroy(&mut h2), NVJITLINK_SUCCESS);
    }

    #[test]
    fn nvjitlink_accepts_ltoir_ptx_and_index_elf() {
        let mut h: nvJitLinkHandle = core::ptr::null_mut();
        assert_eq!(nvJitLinkCreate(&mut h, 0, core::ptr::null()), NVJITLINK_SUCCESS);
        let lto_ptx = b".target sm_80\n.visible .entry lto_k() { ret; }\n\0";
        assert_eq!(
            nvJitLinkAddData(
                h,
                NVJITLINK_INPUT_LTOIR,
                lto_ptx.as_ptr() as *const c_void,
                lto_ptx.len(),
                core::ptr::null()
            ),
            NVJITLINK_SUCCESS
        );
        assert_eq!(nvJitLinkComplete(h), NVJITLINK_SUCCESS);
        let mut ptx_sz = 0usize;
        assert_eq!(nvJitLinkGetLinkedPtxSize(h, &mut ptx_sz), NVJITLINK_SUCCESS);
        let mut ptx_buf = vec![0u8; ptx_sz];
        assert_eq!(
            nvJitLinkGetLinkedPtx(h, ptx_buf.as_mut_ptr() as *mut c_char),
            NVJITLINK_SUCCESS
        );
        let linked = CStr::from_bytes_until_nul(&ptx_buf).unwrap().to_str().unwrap();
        assert!(linked.contains(".entry lto_k()"));
        assert_eq!(nvJitLinkDestroy(&mut h), NVJITLINK_SUCCESS);

        let mut h2: nvJitLinkHandle = core::ptr::null_mut();
        assert_eq!(nvJitLinkCreate(&mut h2, 0, core::ptr::null()), NVJITLINK_SUCCESS);
        let elf = b"\x7fELF\x02\x01\x01\x00INDEX";
        assert_eq!(
            nvJitLinkAddData(
                h2,
                NVJITLINK_INPUT_INDEX,
                elf.as_ptr() as *const c_void,
                elf.len(),
                core::ptr::null()
            ),
            NVJITLINK_SUCCESS
        );
        assert_eq!(nvJitLinkComplete(h2), NVJITLINK_SUCCESS);
        let mut csz = 0usize;
        assert_eq!(nvJitLinkGetLinkedCubinSize(h2, &mut csz), NVJITLINK_SUCCESS);
        let mut cbuf = vec![0u8; csz];
        assert_eq!(
            nvJitLinkGetLinkedCubin(h2, cbuf.as_mut_ptr() as *mut c_void),
            NVJITLINK_SUCCESS
        );
        assert_eq!(cbuf.as_slice(), elf);
        assert_eq!(nvJitLinkDestroy(&mut h2), NVJITLINK_SUCCESS);
    }
}
