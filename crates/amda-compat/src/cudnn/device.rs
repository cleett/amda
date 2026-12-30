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

/// Cached CDNA3/4 native MFMA implicit GEMM module sentinel (handled by `amda-compiler`).
#[cfg_attr(test, allow(dead_code))]
const CONV_IGEMM_MODULE_SENTINEL: &[u8] = b"; AMDA_CONV_IGEMM_MODULE v2\0";
/// Standalone lazily-cached NCHW-fast conv module sentinel (`+0 B` `core_builtin.amda-aot`).
#[cfg_attr(test, allow(dead_code))]
const CONV_NCHW_FAST_MODULE_SENTINEL: &[u8] = b"; AMDA_CONV_NCHW_FAST_MODULE v2\0";

/// Returns the cached `CUfunction` handle for `name` from the standalone NCHW-fast conv module
/// on the current context, or `None` if unsupported, disabled, or running on a non-CDNA3/4 GPU.
#[cfg_attr(test, allow(dead_code))]
pub fn conv_nchw_fast_fn(name: &'static CStr) -> Option<usize> {
    if std::env::var("AMDA_CUDNN_NCHW_FAST").as_deref() == Ok("0")
        || std::env::var("AMDA_CUDNN_MFMA_IGEMM").as_deref() == Ok("0")
    {
        return None;
    }
    type Cache = Mutex<HashMap<usize, Option<(usize, HashMap<&'static CStr, usize>)>>>;
    static NCHW_FAST_MODS: LazyLock<Cache> = LazyLock::new(Default::default);
    let (ctx, Driver { load, get, .. }) = context().ok()?;
    let mut cache = NCHW_FAST_MODS.lock().unwrap();
    let entry = cache.entry(ctx).or_insert_with(|| {
        let mut module = 0usize;
        let rc = unsafe { load(&mut module, CONV_NCHW_FAST_MODULE_SENTINEL.as_ptr()) };
        if rc == 0 && module != 0 {
            Some((module, HashMap::new()))
        } else {
            None
        }
    });
    let (module, fns) = entry.as_mut()?;
    if let Some(&f) = fns.get(name) {
        return (f != 0).then_some(f);
    }
    let mut f = 0usize;
    let rc = unsafe { get(&mut f, *module, name.as_ptr()) };
    if rc == 0 && f != 0 {
        fns.insert(name, f);
        Some(f)
    } else {
        fns.insert(name, 0);
        None
    }
}

/// Returns the cached `CUfunction` handle for `name` from the native CDNA3/4 MFMA implicit GEMM
/// module on the current context, or `None` if unsupported, disabled via `AMDA_CUDNN_MFMA_IGEMM=0`,
/// or running on a non-CDNA3/4 / virtual backend.
#[cfg_attr(test, allow(dead_code))]
pub fn conv_igemm_fn(name: &'static CStr) -> Option<usize> {
    if std::env::var("AMDA_CUDNN_MFMA_IGEMM").as_deref() == Ok("0") {
        return None;
    }
    type Cache = Mutex<HashMap<usize, Option<(usize, HashMap<&'static CStr, usize>)>>>;
    static IGEMM_MODS: LazyLock<Cache> = LazyLock::new(Default::default);
    let (ctx, Driver { load, get, .. }) = context().ok()?;
    let mut cache = IGEMM_MODS.lock().unwrap();
    let entry = cache.entry(ctx).or_insert_with(|| {
        let mut module = 0usize;
        let rc = unsafe { load(&mut module, CONV_IGEMM_MODULE_SENTINEL.as_ptr()) };
        if rc == 0 && module != 0 {
            Some((module, HashMap::new()))
        } else {
            None
        }
    });
    let (module, fns) = entry.as_mut()?;
    if let Some(&f) = fns.get(name) {
        return (f != 0).then_some(f);
    }
    let mut f = 0usize;
    let rc = unsafe { get(&mut f, *module, name.as_ptr()) };
    if rc == 0 && f != 0 {
        fns.insert(name, f);
        Some(f)
    } else {
        fns.insert(name, 0);
        None
    }
}

/// Launches a pre-resolved `CUfunction` handle with explicit grid/block dimensions and raw
/// parameter pointers.
#[cfg_attr(test, allow(dead_code))]
pub fn launch_fn_raw(
    func: usize,
    stream: usize,
    grid: [u32; 3],
    block: [u32; 3],
    params: &mut [*mut usize],
) -> Result<()> {
    let (_, Driver { run, .. }) = context()?;
    unsafe {
        success(run(
            func,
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
type GemmStridedBatched = unsafe extern "C" fn(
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
    i64,
    usize,
    i32,
    i32,
    i64,
    *const f32,
    usize,
    i32,
    i32,
    i64,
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
    #[cfg_attr(test, allow(dead_code))]
    gemm_sb: Option<GemmStridedBatched>,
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
        let gemm_sb = blas_symbol(c"cublasGemmStridedBatchedEx").ok();
        let idle = BLAS.lock().unwrap().get_mut(&key).and_then(Vec::pop);
        if let Some(handle) = idle {
            return Ok(Self {
                key,
                handle,
                gemm,
                gemm_sb,
            });
        }
        let create: unsafe extern "C" fn(*mut usize) -> i32 = blas_symbol(c"cublasCreate_v2")?;
        let set: unsafe extern "C" fn(usize, usize) -> i32 = blas_symbol(c"cublasSetStream_v2")?;
        let mut handle = 0;
        unsafe {
            success(create(&mut handle))?;
            success(set(handle, stream))?;
        }
        Ok(Self {
            key,
            handle,
            gemm,
            gemm_sb,
        })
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
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(test, allow(dead_code))]
    pub fn mul_strided_batched(
        &self,
        ty: usize,
        [ta, tb]: [bool; 2],
        [m, n, k]: [usize; 3],
        [a, b, c]: [usize; 3],
        [lda, ldb, ldc]: [usize; 3],
        [sa, sb, sc]: [i64; 3],
        batch_count: usize,
        beta: f32,
    ) -> Result<()> {
        if batch_count <= 1 {
            return self.mul(ty, [ta, tb], [m, n, k], [a, b, c], [lda, ldb, ldc], beta);
        }
        let t = if ty == 9 { 14 } else { ty as i32 };
        if let Some(gemm_sb) = self.gemm_sb {
            unsafe {
                success(gemm_sb(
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
                    sa,
                    b,
                    t,
                    ldb as i32,
                    sb,
                    &beta,
                    c,
                    t,
                    ldc as i32,
                    sc,
                    batch_count as i32,
                    68,
                    -1,
                ))
            }
        } else {
            let elem_bytes = if ty == 0 { 4isize } else { 2isize };
            for i in 0..batch_count {
                let ii = i as i64;
                let ai = (a as isize).wrapping_add((ii * sa) as isize * elem_bytes) as usize;
                let bi = (b as isize).wrapping_add((ii * sb) as isize * elem_bytes) as usize;
                let ci = (c as isize).wrapping_add((ii * sc) as isize * elem_bytes) as usize;
                self.mul(ty, [ta, tb], [m, n, k], [ai, bi, ci], [lda, ldb, ldc], beta)?;
            }
            Ok(())
        }
    }
}
