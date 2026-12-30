//! Clean-room 13-function `libnvvm.so.4` C ABI plus AMDA's direct NVVM-IR -> COv5 HSACO
//! fast-path entry points (`amda_compile_nvvm_ir_to_hsaco`, `amda_free_buffer`).
//!
//! `nvvmCompileProgram` emits UTF-8 PTX (via `llc -mtriple=nvptx64-nvidia-cuda`) so Numba's
//! `CUDACodeLibrary.get_asm_strs()` / `inspect_asm()` work cleanly, while the Python fast-path
//! hook invokes `amda_compile_nvvm_ir_to_hsaco` to compile directly to `\x7FELF` COv5 `.hsaco`.

use crate::resolve_nvrtc_hsaco_target;
use amda_compiler::nvvm_ir::{compile_nvvm_ir_to_hsaco, compile_nvvm_ir_to_ptx};
use amda_elf::IsaTarget;
use core::ffi::{c_char, c_int, CStr};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub type NvvmProgram = *mut core::ffi::c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum NvvmResult {
    NVVM_SUCCESS = 0,
    NVVM_ERROR_OUT_OF_MEMORY = 1,
    NVVM_ERROR_PROGRAM_CREATION_FAILURE = 2,
    NVVM_ERROR_IR_VERSION_MISMATCH = 3,
    NVVM_ERROR_INVALID_INPUT = 4,
    NVVM_ERROR_INVALID_PROGRAM = 5,
    NVVM_ERROR_INVALID_IR = 6,
    NVVM_ERROR_INVALID_OPTION = 7,
    NVVM_ERROR_NO_MODULE_IN_PROGRAM = 8,
    NVVM_ERROR_COMPILATION = 9,
}

#[derive(Default)]
struct NvvmProgramState {
    modules: Vec<String>,
    result_ptx: Option<Vec<u8>>,
    log: String,
}

static NEXT_NVVM_HANDLE: AtomicU64 = AtomicU64::new(0x7001);
static NVVM_PROGRAMS: OnceLock<Mutex<HashMap<usize, NvvmProgramState>>> = OnceLock::new();

fn nvvm_programs() -> &'static Mutex<HashMap<usize, NvvmProgramState>> {
    NVVM_PROGRAMS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn nvvm_try<F>(f: F) -> NvvmResult
where
    F: FnOnce() -> Result<(), NvvmResult>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => NvvmResult::NVVM_SUCCESS,
        Ok(Err(e)) => e,
        Err(_) => NvvmResult::NVVM_ERROR_COMPILATION,
    }
}

fn is_llvm_bitcode_magic(bytes: &[u8]) -> bool {
    // Raw LLVM bitcode (`BC\xC0\xDE`) or Darwin/CUDA bitcode wrapper (`0x0B17C0DE` LE).
    (bytes.len() >= 4 && bytes[0..4] == [b'B', b'C', 0xC0, 0xDE])
        || (bytes.len() >= 4 && bytes[0..4] == [0xDE, 0xC0, 0x17, 0x0B])
}

fn parse_nvvm_sm_and_opt(opts: &[String]) -> (String, u8) {
    let mut sm = "sm_80".to_owned();
    let mut opt = 3u8;
    for raw in opts {
        let s = raw.trim();
        if let Some(val) = s.strip_prefix("-arch=") {
            if let Some(digits) = val.strip_prefix("compute_") {
                sm = format!("sm_{digits}");
            } else if val.starts_with("sm_") {
                sm = val.to_owned();
            }
        } else if let Some(val) = s.strip_prefix("-opt=") {
            if let Ok(lvl) = val.parse::<u8>() {
                opt = lvl.min(3);
            }
        }
    }
    (sm, opt)
}

#[no_mangle]
pub extern "C" fn nvvmGetErrorString(result: NvvmResult) -> *const c_char {
    let msg: &'static [u8] = match result {
        NvvmResult::NVVM_SUCCESS => b"NVVM_SUCCESS\0",
        NvvmResult::NVVM_ERROR_OUT_OF_MEMORY => b"NVVM_ERROR_OUT_OF_MEMORY\0",
        NvvmResult::NVVM_ERROR_PROGRAM_CREATION_FAILURE => {
            b"NVVM_ERROR_PROGRAM_CREATION_FAILURE\0"
        }
        NvvmResult::NVVM_ERROR_IR_VERSION_MISMATCH => b"NVVM_ERROR_IR_VERSION_MISMATCH\0",
        NvvmResult::NVVM_ERROR_INVALID_INPUT => b"NVVM_ERROR_INVALID_INPUT\0",
        NvvmResult::NVVM_ERROR_INVALID_PROGRAM => b"NVVM_ERROR_INVALID_PROGRAM\0",
        NvvmResult::NVVM_ERROR_INVALID_IR => b"NVVM_ERROR_INVALID_IR\0",
        NvvmResult::NVVM_ERROR_INVALID_OPTION => b"NVVM_ERROR_INVALID_OPTION\0",
        NvvmResult::NVVM_ERROR_NO_MODULE_IN_PROGRAM => b"NVVM_ERROR_NO_MODULE_IN_PROGRAM\0",
        NvvmResult::NVVM_ERROR_COMPILATION => b"NVVM_ERROR_COMPILATION\0",
    };
    msg.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn nvvmVersion(major: *mut c_int, minor: *mut c_int) -> NvvmResult {
    nvvm_try(|| {
        if major.is_null() || minor.is_null() {
            return Err(NvvmResult::NVVM_ERROR_INVALID_INPUT);
        }
        unsafe {
            *major = 2;
            *minor = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvvmIRVersion(
    majorIR: *mut c_int,
    minorIR: *mut c_int,
    majorDbg: *mut c_int,
    minorDbg: *mut c_int,
) -> NvvmResult {
    nvvm_try(|| {
        if majorIR.is_null() || minorIR.is_null() || majorDbg.is_null() || minorDbg.is_null() {
            return Err(NvvmResult::NVVM_ERROR_INVALID_INPUT);
        }
        unsafe {
            *majorIR = 2;
            *minorIR = 0;
            *majorDbg = 3;
            *minorDbg = 2;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvvmCreateProgram(prog: *mut NvvmProgram) -> NvvmResult {
    nvvm_try(|| {
        if prog.is_null() {
            return Err(NvvmResult::NVVM_ERROR_PROGRAM_CREATION_FAILURE);
        }
        let handle = NEXT_NVVM_HANDLE.fetch_add(1, Ordering::Relaxed) as usize;
        nvvm_programs()
            .lock()
            .expect("nvvm lock")
            .insert(handle, NvvmProgramState::default());
        unsafe {
            *prog = handle as NvvmProgram;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvvmDestroyProgram(prog: *mut NvvmProgram) -> NvvmResult {
    nvvm_try(|| {
        if prog.is_null() {
            return Err(NvvmResult::NVVM_ERROR_INVALID_PROGRAM);
        }
        let handle = unsafe { *prog } as usize;
        if handle == 0 {
            return Err(NvvmResult::NVVM_ERROR_INVALID_PROGRAM);
        }
        nvvm_programs()
            .lock()
            .expect("nvvm lock")
            .remove(&handle)
            .ok_or(NvvmResult::NVVM_ERROR_INVALID_PROGRAM)?;
        unsafe {
            *prog = core::ptr::null_mut();
        }
        Ok(())
    })
}

fn add_module_impl(
    prog: NvvmProgram,
    buffer: *const c_char,
    size: usize,
    skip_bitcode: bool,
) -> NvvmResult {
    nvvm_try(|| {
        if prog.is_null() || buffer.is_null() || size == 0 {
            return Err(NvvmResult::NVVM_ERROR_INVALID_INPUT);
        }
        let bytes = unsafe { core::slice::from_raw_parts(buffer as *const u8, size) };
        if is_llvm_bitcode_magic(bytes) {
            if skip_bitcode {
                // Clean-room `libdevice.10.bc` bitcode stub is handled by pure-IR math lowering.
                return Ok(());
            }
            return Err(NvvmResult::NVVM_ERROR_INVALID_IR);
        }
        let trimmed = match bytes.iter().position(|&b| b == 0) {
            Some(nul) => &bytes[..nul],
            None => bytes,
        };
        let text = core::str::from_utf8(trimmed)
            .map_err(|_| NvvmResult::NVVM_ERROR_INVALID_IR)?
            .to_owned();
        let mut map = nvvm_programs().lock().expect("nvvm lock");
        let st = map
            .get_mut(&(prog as usize))
            .ok_or(NvvmResult::NVVM_ERROR_INVALID_PROGRAM)?;
        st.modules.push(text);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvvmAddModuleToProgram(
    prog: NvvmProgram,
    buffer: *const c_char,
    size: usize,
    _name: *const c_char,
) -> NvvmResult {
    add_module_impl(prog, buffer, size, true)
}

#[no_mangle]
pub extern "C" fn nvvmLazyAddModuleToProgram(
    prog: NvvmProgram,
    buffer: *const c_char,
    size: usize,
    _name: *const c_char,
) -> NvvmResult {
    add_module_impl(prog, buffer, size, true)
}

#[no_mangle]
pub extern "C" fn nvvmVerifyProgram(
    prog: NvvmProgram,
    _numOptions: c_int,
    _options: *const *const c_char,
) -> NvvmResult {
    nvvm_try(|| {
        if prog.is_null() {
            return Err(NvvmResult::NVVM_ERROR_INVALID_PROGRAM);
        }
        let map = nvvm_programs().lock().expect("nvvm lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvvmResult::NVVM_ERROR_INVALID_PROGRAM)?;
        if st.modules.is_empty() {
            return Err(NvvmResult::NVVM_ERROR_NO_MODULE_IN_PROGRAM);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvvmCompileProgram(
    prog: NvvmProgram,
    numOptions: c_int,
    options: *const *const c_char,
) -> NvvmResult {
    nvvm_try(|| {
        if prog.is_null() || numOptions < 0 || (numOptions > 0 && options.is_null()) {
            return Err(NvvmResult::NVVM_ERROR_INVALID_INPUT);
        }
        let mut opts = Vec::with_capacity(numOptions as usize);
        for idx in 0..(numOptions as usize) {
            let ptr = unsafe { *options.add(idx) };
            if ptr.is_null() {
                return Err(NvvmResult::NVVM_ERROR_INVALID_OPTION);
            }
            let s = unsafe { CStr::from_ptr(ptr) }
                .to_str()
                .map_err(|_| NvvmResult::NVVM_ERROR_INVALID_OPTION)?
                .to_owned();
            opts.push(s);
        }
        let (sm, opt_level) = parse_nvvm_sm_and_opt(&opts);
        let modules = {
            let map = nvvm_programs().lock().expect("nvvm lock");
            let st = map
                .get(&(prog as usize))
                .ok_or(NvvmResult::NVVM_ERROR_INVALID_PROGRAM)?;
            if st.modules.is_empty() {
                return Err(NvvmResult::NVVM_ERROR_NO_MODULE_IN_PROGRAM);
            }
            st.modules.clone()
        };
        let refs: Vec<&str> = modules.iter().map(String::as_str).collect();
        let compiled = compile_nvvm_ir_to_ptx(&refs, &sm, opt_level);
        let mut map = nvvm_programs().lock().expect("nvvm lock");
        let st = map
            .get_mut(&(prog as usize))
            .ok_or(NvvmResult::NVVM_ERROR_INVALID_PROGRAM)?;
        match compiled {
            Ok(ptx) => {
                let mut bytes = ptx.into_bytes();
                bytes.push(0);
                st.result_ptx = Some(bytes);
                st.log.clear();
                Ok(())
            }
            Err(e) => {
                st.result_ptx = None;
                st.log = e.to_string();
                Err(NvvmResult::NVVM_ERROR_COMPILATION)
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn nvvmGetCompiledResultSize(
    prog: NvvmProgram,
    bufferSizeRet: *mut usize,
) -> NvvmResult {
    nvvm_try(|| {
        if prog.is_null() || bufferSizeRet.is_null() {
            return Err(NvvmResult::NVVM_ERROR_INVALID_INPUT);
        }
        let map = nvvm_programs().lock().expect("nvvm lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvvmResult::NVVM_ERROR_INVALID_PROGRAM)?;
        let Some(res) = st.result_ptx.as_ref() else {
            return Err(NvvmResult::NVVM_ERROR_COMPILATION);
        };
        unsafe {
            *bufferSizeRet = res.len();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvvmGetCompiledResult(prog: NvvmProgram, buffer: *mut c_char) -> NvvmResult {
    nvvm_try(|| {
        if prog.is_null() || buffer.is_null() {
            return Err(NvvmResult::NVVM_ERROR_INVALID_INPUT);
        }
        let map = nvvm_programs().lock().expect("nvvm lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvvmResult::NVVM_ERROR_INVALID_PROGRAM)?;
        let Some(res) = st.result_ptx.as_ref() else {
            return Err(NvvmResult::NVVM_ERROR_COMPILATION);
        };
        unsafe {
            core::ptr::copy_nonoverlapping(res.as_ptr(), buffer as *mut u8, res.len());
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvvmGetProgramLogSize(prog: NvvmProgram, bufferSizeRet: *mut usize) -> NvvmResult {
    nvvm_try(|| {
        if prog.is_null() || bufferSizeRet.is_null() {
            return Err(NvvmResult::NVVM_ERROR_INVALID_INPUT);
        }
        let map = nvvm_programs().lock().expect("nvvm lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvvmResult::NVVM_ERROR_INVALID_PROGRAM)?;
        unsafe {
            *bufferSizeRet = st.log.len() + 1;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvvmGetProgramLog(prog: NvvmProgram, buffer: *mut c_char) -> NvvmResult {
    nvvm_try(|| {
        if prog.is_null() || buffer.is_null() {
            return Err(NvvmResult::NVVM_ERROR_INVALID_INPUT);
        }
        let map = nvvm_programs().lock().expect("nvvm lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvvmResult::NVVM_ERROR_INVALID_PROGRAM)?;
        unsafe {
            core::ptr::copy_nonoverlapping(st.log.as_ptr(), buffer as *mut u8, st.log.len());
            *buffer.add(st.log.len()) = 0;
        }
        Ok(())
    })
}

fn write_err_msg(err_buf: *mut c_char, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min(err_cap - 1);
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf as *mut u8, copy_len);
        *err_buf.add(copy_len) = 0;
    }
}

/// AMDA fast-path C ABI: compiles one or more UTF-8 NVVM IR modules directly into a native
/// AMDGPU COv5 `.hsaco` ELF64 image. Caller must release `*out_buf` with [`amda_free_buffer`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn amda_compile_nvvm_ir_to_hsaco(
    ir_ptrs: *const *const c_char,
    ir_lens: *const usize,
    num_modules: c_int,
    arch_override: *const c_char,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        if ir_ptrs.is_null() || num_modules <= 0 || out_buf.is_null() || out_len.is_null() {
            return Err("invalid arguments to amda_compile_nvvm_ir_to_hsaco".to_owned());
        }
        let target = if !arch_override.is_null() {
            let raw = unsafe { CStr::from_ptr(arch_override) }
                .to_str()
                .map_err(|_| "arch_override is not valid UTF-8".to_owned())?;
            let base = raw.trim().split(':').next().unwrap_or("").trim();
            if !base.is_empty() {
                IsaTarget::from_str(base).map_err(|e| e.to_string())?
            } else {
                resolve_nvrtc_hsaco_target()
            }
        } else {
            resolve_nvrtc_hsaco_target()
        };

        let mut mods = Vec::with_capacity(num_modules as usize);
        for i in 0..(num_modules as usize) {
            let ptr = unsafe { *ir_ptrs.add(i) };
            if ptr.is_null() {
                return Err(format!("ir_ptrs[{i}] is null"));
            }
            let s = if !ir_lens.is_null() {
                let len = unsafe { *ir_lens.add(i) };
                let slice = unsafe { core::slice::from_raw_parts(ptr as *const u8, len) };
                let clean = match slice.iter().position(|&b| b == 0) {
                    Some(nul) => &slice[..nul],
                    None => slice,
                };
                core::str::from_utf8(clean)
                    .map_err(|_| format!("ir module {i} is not valid UTF-8"))?
            } else {
                unsafe { CStr::from_ptr(ptr) }
                    .to_str()
                    .map_err(|_| format!("ir module {i} is not valid UTF-8"))?
            };
            mods.push(s);
        }

        let hsaco = compile_nvvm_ir_to_hsaco(&mods, target, 3).map_err(|e| e.to_string())?;
        let mut boxed = hsaco.into_boxed_slice();
        let len = boxed.len();
        let ptr = boxed.as_mut_ptr();
        core::mem::forget(boxed);
        unsafe {
            *out_buf = ptr;
            *out_len = len;
        }
        Ok(())
    }));

    match res {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            write_err_msg(err_buf, err_cap, &msg);
            1
        }
        Err(_) => {
            write_err_msg(err_buf, err_cap, "panic inside amda_compile_nvvm_ir_to_hsaco");
            2
        }
    }
}

/// Frees a buffer returned by [`amda_compile_nvvm_ir_to_hsaco`].
#[no_mangle]
pub extern "C" fn amda_free_buffer(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        unsafe {
            drop(Box::from_raw(core::ptr::slice_from_raw_parts_mut(ptr, len)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_compiler::llvm_toolchain::LlvmToolchain;
    use amda_elf::parse_hsaco;
    use std::ffi::CString;

    #[test]
    fn nvvm_c_abi_lifecycle_and_direct_hsaco_fast_path() {
        let mut maj = 0;
        let mut min = 0;
        assert_eq!(nvvmVersion(&mut maj, &mut min), NvvmResult::NVVM_SUCCESS);
        assert_eq!((maj, min), (2, 0));

        let (mut ir_maj, mut ir_min, mut d_maj, mut d_min) = (0, 0, 0, 0);
        assert_eq!(
            nvvmIRVersion(&mut ir_maj, &mut ir_min, &mut d_maj, &mut d_min),
            NvvmResult::NVVM_SUCCESS
        );
        assert_eq!((ir_maj, ir_min, d_maj, d_min), (2, 0, 3, 2));

        let err_s = unsafe { CStr::from_ptr(nvvmGetErrorString(NvvmResult::NVVM_SUCCESS)) }
            .to_str()
            .unwrap();
        assert_eq!(err_s, "NVVM_SUCCESS");

        let ir = r#"
target triple = "nvptx64-nvidia-cuda"
define void @nvvm_abi_k(float* %out) {
  store float 1.0, float* %out, align 4
  ret void
}
!nvvm.annotations = !{!0}
!0 = !{void (float*)* @nvvm_abi_k, !"kernel", i32 1}
"#;
        let bc_stub = b"BC\xc0\xde\x35\x14\x00\x00\x05\x00\x00\x00";

        let mut prog: NvvmProgram = core::ptr::null_mut();
        assert_eq!(nvvmCreateProgram(&mut prog), NvvmResult::NVVM_SUCCESS);
        assert_eq!(
            nvvmAddModuleToProgram(prog, ir.as_ptr() as *const c_char, ir.len(), core::ptr::null()),
            NvvmResult::NVVM_SUCCESS
        );
        assert_eq!(
            nvvmLazyAddModuleToProgram(
                prog,
                bc_stub.as_ptr() as *const c_char,
                bc_stub.len(),
                core::ptr::null()
            ),
            NvvmResult::NVVM_SUCCESS
        );
        assert_eq!(
            nvvmVerifyProgram(prog, 0, core::ptr::null()),
            NvvmResult::NVVM_SUCCESS
        );

        if LlvmToolchain::discover().has_codegen_tools() {
            let opt = CString::new("-arch=compute_80").unwrap();
            let opts = [opt.as_ptr()];
            assert_eq!(
                nvvmCompileProgram(prog, 1, opts.as_ptr()),
                NvvmResult::NVVM_SUCCESS
            );
            let mut sz = 0usize;
            assert_eq!(
                nvvmGetCompiledResultSize(prog, &mut sz),
                NvvmResult::NVVM_SUCCESS
            );
            let mut buf = vec![0u8; sz];
            assert_eq!(
                nvvmGetCompiledResult(prog, buf.as_mut_ptr() as *mut c_char),
                NvvmResult::NVVM_SUCCESS
            );
            let ptx = CStr::from_bytes_until_nul(&buf).unwrap().to_str().unwrap();
            assert!(ptx.contains(".visible .entry nvvm_abi_k"), "{ptx}");

            // Direct fast-path HSACO C ABI
            let ptrs = [ir.as_ptr() as *const c_char];
            let lens = [ir.len()];
            let arch = CString::new("gfx942:xnack-").unwrap();
            let mut out_ptr: *mut u8 = core::ptr::null_mut();
            let mut out_len = 0usize;
            let mut err_buf = [0 as c_char; 512];
            let rc = amda_compile_nvvm_ir_to_hsaco(
                ptrs.as_ptr(),
                lens.as_ptr(),
                1,
                arch.as_ptr(),
                &mut out_ptr,
                &mut out_len,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            );
            assert_eq!(
                rc,
                0,
                "error: {:?}",
                unsafe { CStr::from_ptr(err_buf.as_ptr()) }
            );
            let hsaco = unsafe { core::slice::from_raw_parts(out_ptr, out_len) };
            let img = parse_hsaco(hsaco).expect("parse HSACO from C ABI");
            assert_eq!(img.isa, IsaTarget::Gfx942);
            assert!(img.kernels.iter().any(|k| k.name == "nvvm_abi_k"));
            amda_free_buffer(out_ptr, out_len);
        }

        assert_eq!(nvvmDestroyProgram(&mut prog), NvvmResult::NVVM_SUCCESS);
        assert!(prog.is_null());
    }
}
