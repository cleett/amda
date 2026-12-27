//! Launch on the handle stream. Only immutable module functions are cached.
use super::*;
use std::ffi::CStr;
use std::sync::LazyLock;
fn symbol<T: Copy>(name: &CStr) -> Result<T> {
    unsafe { crate::resolve_dyn_symbol(name) }.ok_or(CUDNN_STATUS_NOT_INITIALIZED)
}
fn success(code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(5000)
    }
}

type Launch = unsafe extern "C" fn(
    usize,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    usize,
    *mut *mut usize,
    usize,
) -> i32;
struct Driver {
    current: unsafe extern "C" fn(*mut usize) -> i32,
    load: unsafe extern "C" fn(*mut usize, *const u8) -> i32,
    get: unsafe extern "C" fn(*mut usize, usize, *const i8) -> i32,
    run: Launch,
}
impl Driver {
    fn open() -> Result<Self> {
        Ok(Self {
            current: symbol(c"cuCtxGetCurrent")?,
            load: symbol(c"cuModuleLoadData")?,
            get: symbol(c"cuModuleGetFunction")?,
            run: symbol(c"cuLaunchKernel")?,
        })
    }
}

fn context() -> Result<(usize, &'static Driver)> {
    static DRIVER: OnceLock<Driver> = OnceLock::new();
    if DRIVER.get().is_none() {
        let _ = DRIVER.set(Driver::open()?);
    }
    let driver = DRIVER.get().unwrap();
    let mut ctx = 0;
    unsafe {
        success((driver.current)(&mut ctx))?;
    }
    check(ctx != 0)?;
    Ok((ctx, driver))
}

/// Returns `true` when the active CUDA device reports at least 128 multiprocessors/CUs
/// (e.g. CDNA3/CDNA4 `gfx942`/`gfx950`), where skinny `im2col+GEMM` outperforms direct NCHW conv.
#[cfg(not(test))]
pub fn is_high_cu_gpu() -> bool {
    const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
    static HIGH_CU: OnceLock<bool> = OnceLock::new();
    if let Some(&cached) = HIGH_CU.get() {
        return cached;
    }
    let query = || -> Option<bool> {
        let ctx_get_dev: unsafe extern "C" fn(*mut i32) -> i32 = symbol(c"cuCtxGetDevice").ok()?;
        let dev_get_attr: unsafe extern "C" fn(*mut i32, i32, i32) -> i32 =
            symbol(c"cuDeviceGetAttribute").ok()?;
        let mut dev = 0i32;
        let mut cus = 0i32;
        unsafe {
            if ctx_get_dev(&mut dev) != 0 {
                return None;
            }
            if dev_get_attr(&mut cus, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != 0 {
                return None;
            }
        }
        Some(cus >= 128)
    };
    if let Some(is_high) = query() {
        let _ = HIGH_CU.set(is_high);
        is_high
    } else {
        false
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub fn is_high_cu_gpu() -> bool {
    false
}

pub fn launch(name: &'static CStr, stream: usize, count: usize, args: &mut [usize]) -> Result<()> {
    launch_grid(
        name,
        stream,
        [count.div_ceil(128) as u32, 1, 1],
        [128, 1, 1],
        args,
    )
}

pub fn launch_grid(
    name: &'static CStr,
    stream: usize,
    grid: [u32; 3],
    block: [u32; 3],
    args: &mut [usize],
) -> Result<()> {
    type Cache = Mutex<HashMap<usize, (usize, HashMap<&'static CStr, usize>)>>;
    static MODULES: LazyLock<Cache> = LazyLock::new(Default::default);
    let (ctx, Driver { load, get, run, .. }) = context()?;
    let mut cache = MODULES.lock().unwrap();
    let (module, functions) = cache.entry(ctx).or_default();
    if *module == 0 {
        let ptx = concat!(include_str!("kernels.ptx"), "\0");
        unsafe {
            success(load(module, ptx.as_ptr()))?;
        }
    }
    let mut f = functions.get(name).copied().unwrap_or_default();
    if f == 0 {
        unsafe {
            success(get(&mut f, *module, name.as_ptr()))?;
        }
        functions.insert(name, f);
    }
    drop(cache);
    let mut params = [std::ptr::null_mut(); 50];
    check(args.len() <= params.len())?;
    for (p, value) in params.iter_mut().zip(args) {
        *p = value;
    }
    unsafe {
        success(run(
            f,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            0,
            stream,
            params.as_mut_ptr(),
            0,
        ))
    }
}

type Gemm = unsafe extern "C" fn(
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    usize,
    i32,
    i32,
    usize,
    i32,
    i32,
    *const f32,
    usize,
    i32,
    i32,
    i32,
    i32,
) -> i32;
type BlasPool = Mutex<HashMap<(usize, usize), Vec<usize>>>;
/// Idle cuBLAS handles by context and stream. Each handle loads its own kernel module, which
/// takes about 40 ms, and its workspace must not serve two streams at once.
static BLAS: LazyLock<BlasPool> = LazyLock::new(Default::default);
pub struct Blas {
    key: (usize, usize),
    handle: usize,
    gemm: Gemm,
}
impl Drop for Blas {
    fn drop(&mut self) {
        let mut pool = BLAS.lock().unwrap();
        pool.entry(self.key).or_default().push(self.handle);
    }
}
fn blas_symbol<T: Copy>(name: &CStr) -> Result<T> {
    #[cfg(unix)]
    unsafe {
        static LIB: OnceLock<usize> = OnceLock::new();
        let lib = *LIB.get_or_init(|| {
            crate::dlsym_in_loaded_lib(
                &[
                    c"libcublas.so.13",
                    c"libcublas.so.12",
                    c"libamda_cublas.so",
                    c"libcublas.dylib",
                ],
                c"cublasCreate_v2",
            )
            .map_or(0, |(_, l)| l as usize)
        });
        if lib != 0 {
            let p = crate::dlsym(lib as Ptr, name.as_ptr());
            if !p.is_null() {
                return Ok(std::mem::transmute_copy(&p));
            }
        }
    }
    symbol(name)
}
impl Blas {
    pub fn new(stream: usize) -> Result<Self> {
        let key = (context()?.0, stream);
        let gemm = blas_symbol(c"cublasGemmEx")?;
        let idle = BLAS.lock().unwrap().get_mut(&key).and_then(Vec::pop);
        if let Some(handle) = idle {
            return Ok(Self { key, handle, gemm });
        }
        let create: unsafe extern "C" fn(*mut usize) -> i32 = blas_symbol(c"cublasCreate_v2")?;
        let set: unsafe extern "C" fn(usize, usize) -> i32 = blas_symbol(c"cublasSetStream_v2")?;
        let mut handle = 0;
        unsafe {
            success(create(&mut handle))?;
            success(set(handle, stream))?;
        }
        Ok(Self { key, handle, gemm })
    }
    // Column-major C = op(A) op(B) + beta C. Input and output use the same storage type.
    pub fn mul(
        &self,
        ty: usize,
        [ta, tb]: [bool; 2],
        [m, n, k]: [usize; 3],
        [a, b, c]: [usize; 3],
        [lda, ldb, ldc]: [usize; 3],
        beta: f32,
    ) -> Result<()> {
        let t = if ty == 9 { 14 } else { ty as i32 };
        unsafe {
            success((self.gemm)(
                self.handle,
                ta as i32,
                tb as i32,
                m as i32,
                n as i32,
                k as i32,
                &1.,
                a,
                t,
                lda as i32,
                b,
                t,
                ldb as i32,
                &beta,
                c,
                t,
                ldc as i32,
                68,
                -1,
            ))
        }
    }
}
