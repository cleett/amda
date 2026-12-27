use super::{backend::Desc, *};
use std::sync::Arc;
#[derive(Clone, PartialEq)]
pub struct Tensor {
    uid: i64,
    alignment: usize,
    ty: usize,
    rank: usize,
    virtual_: bool,
    dim: [usize; 5],
    s: [usize; 5],
}
impl Tensor {
    pub fn read(d: &Desc) -> Result<Self> {
        let dims = d.list(902)?;
        let strides = d.list(903)?;
        let rank = dims.len();
        let align = d.val(900)?;
        check(rank == strides.len() && align > 0 && (align as u64).is_power_of_two())?;
        supported(
            (3..=5).contains(&rank)
                && matches!(d.val(901)?, 0 | 2 | 9)
                && d.val(904).unwrap_or(1) == 1
                && d.val(905).unwrap_or(-1) == -1
                && d.val(908).unwrap_or(0) == 0
                && d.val(909).unwrap_or(0) == 0,
        )?;
        let mut dim = [1; 5];
        let mut s = [0; 5];
        let mut span = 1;
        let mut axes = Vec::new();
        for (i, (&n, &st)) in dims.iter().zip(strides).enumerate() {
            check((1..=i32::MAX as i64).contains(&n) && (0..=i32::MAX as i64).contains(&st))?;
            let j = if i < 2 { i } else { i + 5 - rank };
            dim[j] = n as usize;
            s[j] = st as usize;
            if n > 1 {
                axes.push((st, n));
            }
        }
        axes.sort_unstable();
        for (st, n) in axes {
            supported(st >= span)?;
            span += st * (n - 1);
            supported(span <= i32::MAX as i64)?;
        }
        Ok(Self {
            uid: d.val(906)?,
            alignment: align as usize,
            ty: d.val(901)? as usize,
            virtual_: d.val(907).unwrap_or(0) != 0,
            rank,
            dim,
            s,
        })
    }
    fn dense(&self, last: bool) -> bool {
        let mut pitch = 1;
        for i in if last {
            [1, 4, 3, 2, 0]
        } else {
            [4, 3, 2, 1, 0]
        } {
            if self.dim[i] > 1 && self.s[i] != pitch {
                return false;
            }
            pitch *= self.dim[i];
        }
        true
    }
    fn count(&self) -> usize {
        self.dim.iter().product()
    }
    fn ptr(&self, v: &Desc) -> Result<usize> {
        let i = v
            .list(1000)?
            .iter()
            .position(|&id| id == self.uid)
            .ok_or(BAD)?;
        let ptr = v.list(1001)?[i] as usize;
        check(ptr != 0 && ptr.is_multiple_of(self.alignment))?;
        Ok(ptr)
    }
}
#[cfg(not(test))]
fn high_cu() -> bool {
    device::is_high_cu_gpu()
}

#[cfg(test)]
fn high_cu() -> bool {
    false
}

/// Scratch limit in elements. Larger problems run in several blocks of rows.
const SCRATCH: usize = 64 * 1024 * 1024;
/// Byte budget for batched NHWC forward `im2col` scratch (`48 MiB` on `<128-CU` GPUs to stay
/// inside `64–128 MiB` Infinity Cache, `96 MiB` on `>=128-CU` CDNA3/4 GPUs with `256 MiB` LLC).
const NHWC_SCRATCH_BYTES_DEFAULT: usize = 48 * 1024 * 1024;
const NHWC_SCRATCH_BYTES_HIGH_CU: usize = 96 * 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastConv {
    None,
    NhwcIgemm,
    NchwDirect3x3,
}

pub struct Plan {
    x: Tensor,
    w: Tensor,
    y: Tensor,
    z: Option<Tensor>,
    bias: Option<Tensor>,
    relu: bool,
    scale: f32,
    op: usize,
    groups: usize,
    stride: [usize; 3],
    dilation: [usize; 3],
    pad: [usize; 3],
    fast: FastConv,
    gemm: Option<bool>,
    /// Output pixels per matrix product.
    rows: usize,
    scratch: usize,
}
impl Plan {
    pub fn build(ops: &[Arc<Desc>]) -> Result<Self> {
        let first = ops.first().ok_or(BAD)?;
        supported((10..=12).contains(&first.kind))?;
        let op = (first.kind - 10) as usize;
        let a = first.base();
        let conv = first.child(a + 2, 1)?;
        let tensor = |d: &Desc, key| Tensor::read(d.child(key, 17)?);
        let x = tensor(first, a + 4)?;
        let w = tensor(first, a + 3)?;
        let mut y = tensor(first, a + 5)?;
        let mut ids = vec![x.uid, w.uid, y.uid];
        check(x.uid != w.uid && x.uid != y.uid && w.uid != y.uid)?;
        let rank = x.rank;
        check(rank == w.rank && rank == y.rank && rank == conv.val(106)? as usize + 2)?;
        let spatial = |id, default| -> Result<[usize; 3]> {
            let mut out = [default; 3];
            for (i, &n) in conv.list(id)?.iter().enumerate() {
                out[5 - rank + i] = n as usize;
            }
            Ok(out)
        };
        let stride = spatial(103, 1)?;
        let dilation = spatial(102, 1)?;
        let pad = spatial(105, 0)?;
        let post = spatial(104, 0)?;
        check(x.dim[0] == y.dim[0] && w.dim[0] == y.dim[1] && x.dim[1] % w.dim[1] == 0)?;
        let groups = x.dim[1] / w.dim[1];
        check(w.dim[0] % groups == 0)?;
        for j in 0..3 {
            let input = x.dim[2 + j] + pad[j] + post[j];
            let kernel = (w.dim[2 + j] - 1) * dilation[j] + 1;
            supported(input <= i32::MAX as usize)?;
            check(input >= kernel && (input - kernel) / stride[j] + 1 == y.dim[2 + j])?;
        }
        let (mut z, mut bias, mut relu, mut scale) = (None, None, false, 1.);
        for p in &ops[1..] {
            supported(
                op == 0
                    && p.kind == 13
                    && y.virtual_
                    && !relu
                    && tensor(p, 751)? == y
                    && p.real(754, 1.) == 1.,
            )?;
            if p.child(750, 0)?.val(0)? == 100 {
                relu = true;
            } else {
                let b = tensor(p, 752)?;
                supported(!b.virtual_ && b.rank == rank)?;
                check(!ids.contains(&b.uid))?;
                ids.push(b.uid);
                if b.dim == [1, w.dim[0], 1, 1, 1] && bias.is_none() && p.real(755, 1.) == 1. {
                    bias = Some(b);
                } else {
                    supported(z.is_none() && bias.is_none() && b.dim == y.dim && b.ty == x.ty)?;
                    scale = p.real(755, 1.);
                    z = Some(b);
                }
            }
            let out = tensor(p, 753)?;
            check(out.dim == y.dim && out.rank == rank && !ids.contains(&out.uid))?;
            ids.push(out.uid);
            y = out;
        }
        supported(
            !x.virtual_
                && !w.virtual_
                && !y.virtual_
                && x.ty == w.ty
                && x.ty == y.ty
                && z.as_ref().is_none_or(|b| b.s == y.s),
        )?;
        let point = w.dim[2..] == [1; 3] && stride == [1; 3] && pad == [0; 3] && post == [0; 3];
        let (k, m) = (w.dim[0], y.dim[2..].iter().product::<usize>());
        let r = w.count() / k;
        let is_2d = op == 0 && x.dim[2] == 1 && w.dim[2] == 1 && y.dim[2] == 1;
        let allow_igemm = std::env::var("AMDA_CUDNN_IGEMM").as_deref() != Ok("0");
        let allow_d3x3 = std::env::var("AMDA_CUDNN_DIRECT_3X3").as_deref() != Ok("0");
        let fast = if is_2d
            && allow_igemm
            && groups == 1
            && !point
            && x.dense(true)
            && w.dense(true)
            && y.dense(true)
            && (x.ty == 0 || x.dim[1] <= 32 || w.dim[3] * w.dim[4] >= 25)
        {
            FastConv::NhwcIgemm
        } else if is_2d
            && allow_d3x3
            && x.dense(false)
            && w.dense(false)
            && y.dense(false)
            && w.dim[3] == 3
            && w.dim[4] == 3
            && stride == [1, 1, 1]
            && dilation == [1, 1, 1]
            && pad == [0, 1, 1]
            && y.dim[3] == x.dim[3]
            && y.dim[4] == x.dim[4]
            && (w.dim[0] < 16
                || (groups > 1 && (x.dim[1] / groups < 64 || w.dim[0] / groups < 64)))
        {
            FastConv::NchwDirect3x3
        } else {
            FastConv::None
        };
        let gemm = if fast != FastConv::None {
            None
        } else {
            [false, true].into_iter().find(|&last| {
                let group_ok = groups == 1
                    || (!last && op == 0 && x.dim[1] / groups >= 64 && w.dim[0] / groups >= 64);
                (ops.len() == 1 || op == 0)
                    && group_ok
                    && (point
                        || last
                        || w.dim[0] >= 16
                        || (r >= 64 && (w.dim[0] >= 8 || high_cu())))
                    && x.dense(last)
                    && w.dense(last)
                    && y.dense(last)
            })
        };
        // The images of a batch are blocks of rows. For the filter gradient and forward NHWC
        // they share one product. Filter gradient NCHW copies rows to keep low precision sums
        // from rounding per image.
        let copies = op == 1 && x.dim[0] > 1 && gemm == Some(false);
        let batched = op == 1 || (op == 0 && gemm == Some(true));
        let (mut rows, mut scratch) = (if batched { m * x.dim[0] } else { m }, 0);
        let elem_bytes = if x.ty == 0 { 4 } else { 2 };
        let nhwc_elems = (if high_cu() {
            NHWC_SCRATCH_BYTES_HIGH_CU
        } else {
            NHWC_SCRATCH_BYTES_DEFAULT
        }) / elem_bytes;
        if gemm.is_some() && (!point || copies) {
            let width = if copies { r + k } else { r };
            if op == 0 && gemm == Some(true) {
                let cap = (nhwc_elems / width).max(m).min((SCRATCH / width).max(1));
                if rows > cap {
                    let chunks = rows.div_ceil(cap);
                    let balanced = rows.div_ceil(chunks);
                    rows = balanced.next_multiple_of(64).min(cap).min(rows);
                }
            } else {
                let cap = (SCRATCH / width).max(1);
                rows = rows.min(cap);
            }
            scratch = rows * width;
        }
        Ok(Self {
            x,
            w,
            y,
            z,
            bias,
            relu,
            scale,
            op,
            groups,
            stride,
            dilation,
            pad,
            fast,
            gemm,
            rows,
            scratch,
        })
    }
    fn bytes(&self) -> usize {
        if self.x.ty == 0 {
            4
        } else {
            2
        }
    }
    pub fn workspace(&self) -> i64 {
        (self.scratch * self.bytes()) as i64
    }
    pub fn run(&self, v: &Desc, stream: usize) -> Result<()> {
        let (x, w, y) = (&self.x, &self.w, &self.y);
        let (xp, wp, yp) = (x.ptr(v)?, w.ptr(v)?, y.ptr(v)?);
        let dst = [yp, wp, xp][self.op];
        check([xp, wp, yp].iter().filter(|&&ptr| ptr == dst).count() == 1)?;
        let optional = |t: &Option<Tensor>| t.as_ref().map(|b| b.ptr(v)).unwrap_or(Ok(0));
        let (zp, bp) = (optional(&self.z)?, optional(&self.bias)?);
        check(bp == 0 || bp != dst)?;
        // Keep the argument order in sync with convolution in kernels.cu.
        let mut args = vec![
            xp,
            wp,
            yp,
            zp,
            bp,
            [y, w, x][self.op].count(),
            x.ty,
            self.op,
            x.dim[0],
            x.dim[1],
            w.dim[0],
            self.groups,
        ];
        for t in [x, w, y] {
            args.extend(&t.dim[2..]);
        }
        for t in [x, w, y] {
            args.extend(t.s);
        }
        args.extend(self.stride);
        args.extend(self.dilation);
        args.extend(self.pad);
        args.extend([
            self.relu as usize,
            self.scale.to_bits() as usize,
            self.bias.as_ref().map_or(0, |b| b.s[1]),
            self.bias.as_ref().map_or(0, |b| b.ty),
        ]);
        match self.fast {
            FastConv::NhwcIgemm => {
                let (n, c, k) = (x.dim[0], x.dim[1], w.dim[0]);
                let (h, w_in) = (x.dim[3], x.dim[4]);
                let (r, s) = (w.dim[3], w.dim[4]);
                let (oh, ow) = (y.dim[3], y.dim[4]);
                let mut fargs = [
                    xp,
                    wp,
                    yp,
                    zp,
                    bp,
                    x.ty,
                    n,
                    c,
                    k,
                    h,
                    w_in,
                    r,
                    s,
                    oh,
                    ow,
                    self.stride[1],
                    self.stride[2],
                    self.dilation[1],
                    self.dilation[2],
                    self.pad[1],
                    self.pad[2],
                    self.relu as usize,
                    self.scale.to_bits() as usize,
                    self.bias.as_ref().map_or(0, |b| b.s[1]),
                    self.bias.as_ref().map_or(0, |b| b.ty),
                ];
                let grid = [
                    (n * oh * ow).div_ceil(64) as u32,
                    k.div_ceil(64) as u32,
                    1,
                ];
                launch_kernel_grid(c"conv_nhwc_igemm", stream, grid, [256, 1, 1], &mut fargs)
            }
            FastConv::NchwDirect3x3 => {
                let (n, c, k, g) = (x.dim[0], x.dim[1], w.dim[0], self.groups);
                let (h, w_in) = (x.dim[3], x.dim[4]);
                let mut fargs = [
                    xp,
                    wp,
                    yp,
                    zp,
                    bp,
                    x.ty,
                    n,
                    c,
                    k,
                    g,
                    h,
                    w_in,
                    self.relu as usize,
                    self.scale.to_bits() as usize,
                    self.bias.as_ref().map_or(0, |b| b.s[1]),
                    self.bias.as_ref().map_or(0, |b| b.ty),
                ];
                let grid = [
                    (h.div_ceil(16) * w_in.div_ceil(16)) as u32,
                    (k / g).div_ceil(8) as u32,
                    (n * g) as u32,
                ];
                launch_kernel_grid(
                    c"conv_nchw_direct_3x3",
                    stream,
                    grid,
                    [256, 1, 1],
                    &mut fargs,
                )
            }
            FastConv::None => {
                if let Some(last) = self.gemm {
                    let work = v.val(1003).unwrap_or(0) as usize;
                    check(
                        self.scratch == 0
                            || (work != 0
                                && ![xp, wp, yp].contains(&work)
                                && (zp == 0 || work != zp)
                                && (bp == 0 || work != bp)),
                    )?;
                    self.products([xp, wp, yp, zp, bp, work], last, stream)
                } else {
                    launch_kernel(c"convolution", stream, args[5], &mut args)
                }
            }
        }
    }
    /// Matrix products over blocks of rows. NCHW uses M x R columns and R x K weights.
    /// For NHWC both matrices and the output are stored transposed.
    fn products(
        &self,
        [xp, wp, yp, zp, bp, work]: [usize; 6],
        last: bool,
        stream: usize,
    ) -> Result<()> {
        let (x, w, y) = (&self.x, &self.w, &self.y);
        let ty = x.ty;
        let blas = BlasRunner::new(stream)?;
        let at = |ptr: usize, i: usize| ptr.wrapping_add(i * self.bytes());
        let k_global = w.dim[0];
        let cg = x.dim[1] / self.groups;
        let kg = k_global / self.groups;
        let r = (w.count() / self.groups) / kg;
        let m = y.count() / y.dim[0] / k_global;
        let fuse_z = self.op == 0 && self.z.is_some() && self.scale != 0.0;
        let inplace_z = fuse_z && zp == yp;
        let fwd_beta = if inplace_z { self.scale } else { 0.0 };
        let (images, total, groups) = if self.op == 1 || (last && self.op == 0) {
            (1, m * y.dim[0], 1)
        } else {
            (y.dim[0], m, self.groups)
        };
        let (c, k) = if groups > 1 {
            (cg, kg)
        } else {
            (x.dim[1], k_global)
        };
        for image in 0..images {
            for g in 0..groups {
                let input = at(xp, image * x.s[0] + g * cg * x.s[1]);
                let weights = at(wp, g * kg * w.s[0]);
                let output = at(yp, image * y.s[0] + g * kg * y.s[1]);
                let mut row = 0;
                #[cfg(test)]
                let chunk_cap = mock::max_rows().unwrap_or(self.rows);
                #[cfg(not(test))]
                let chunk_cap = self.rows;
                while row < total {
                    let n = if self.scratch == 0 {
                        total
                    } else {
                        chunk_cap.min(total - row)
                    };
                    let window = |name, count| {
                        let mut args = vec![input, work, count, ty, last as usize];
                        args.extend([(row > 0) as usize, row, n, c]);
                        for t in [x, w, y] {
                            args.extend(&t.dim[2..]);
                        }
                        args.extend(x.s);
                        args.extend(self.stride);
                        args.extend(self.dilation);
                        args.extend(self.pad);
                        launch_kernel(name, stream, count, &mut args)
                    };
                    let direct = self.scratch == 0;
                    let col = if direct { input } else { work };
                    if !direct && self.op != 2 {
                        window(c"im2col", n * c)?;
                    }
                    let (mut out, mut ld) = (at(output, if last { row * k } else { row }), total);
                    match (self.op, last) {
                        (0, false) => blas.mul(
                            ty,
                            [false; 2],
                            [n, k, r],
                            [col, weights, out],
                            [n, r, ld],
                            fwd_beta,
                        )?,
                        (0, true) => blas.mul(
                            ty,
                            [true, false],
                            [k, n, r],
                            [weights, col, out],
                            [r, r, k],
                            fwd_beta,
                        )?,
                        (1, _) => {
                            if !last && y.dim[0] > 1 {
                                out = at(work, n * r);
                                ld = n;
                                let count = n * k;
                                let mut args = [yp, out, count, ty, row, n, m, y.s[0], y.s[1]];
                                launch_kernel(c"batch_rows", stream, count, &mut args)?;
                            }
                            let beta = if row > 0 { 1. } else { 0. };
                            if last {
                                blas.mul(
                                    ty,
                                    [false, true],
                                    [r, k, n],
                                    [col, out, weights],
                                    [r, k, r],
                                    beta,
                                )?
                            } else {
                                blas.mul(
                                    ty,
                                    [true, false],
                                    [r, k, n],
                                    [col, out, weights],
                                    [n, ld, r],
                                    beta,
                                )?
                            }
                        }
                        (2, false) => blas.mul(
                            ty,
                            [false, true],
                            [n, r, k],
                            [out, weights, col],
                            [ld, r, n],
                            0.,
                        )?,
                        (2, true) => blas.mul(
                            ty,
                            [false; 2],
                            [r, n, k],
                            [weights, out, col],
                            [r, k, r],
                            0.,
                        )?,
                        _ => return Err(UNSUP),
                    }
                    if !direct && self.op == 2 {
                        window(c"fold", x.count() / x.dim[0])?;
                    }
                    row += n;
                }
            }
        }
        let epilogue_z = if fuse_z && !inplace_z { zp } else { 0 };
        if self.op == 0 && (epilogue_z != 0 || self.bias.is_some() || self.relu) {
            let count = y.count();
            let mut args = [
                yp,
                epilogue_z,
                bp,
                count,
                ty,
                last as usize,
                k_global,
                m,
                self.relu as usize,
                self.scale.to_bits() as usize,
                self.bias.as_ref().map_or(0, |b| b.s[1]),
                self.bias.as_ref().map_or(0, |b| b.ty),
            ];
            launch_kernel(c"conv_epilogue", stream, count, &mut args)?;
        }
        Ok(())
    }
}

#[cfg(not(test))]
fn launch_kernel_grid(
    name: &'static std::ffi::CStr,
    stream: usize,
    grid: [u32; 3],
    block: [u32; 3],
    args: &mut [usize],
) -> Result<()> {
    device::launch_grid(name, stream, grid, block, args)
}

#[cfg(not(test))]
fn launch_kernel(
    name: &'static std::ffi::CStr,
    stream: usize,
    count: usize,
    args: &mut [usize],
) -> Result<()> {
    device::launch(name, stream, count, args)
}

#[cfg(not(test))]
struct BlasRunner(device::Blas);
#[cfg(not(test))]
impl BlasRunner {
    fn new(stream: usize) -> Result<Self> {
        Ok(Self(device::Blas::new(stream)?))
    }
    fn mul(
        &self,
        ty: usize,
        trans: [bool; 2],
        mnk: [usize; 3],
        ptrs: [usize; 3],
        lds: [usize; 3],
        beta: f32,
    ) -> Result<()> {
        self.0.mul(ty, trans, mnk, ptrs, lds, beta)
    }
}

#[cfg(test)]
fn launch_kernel_grid(
    name: &'static std::ffi::CStr,
    stream: usize,
    grid: [u32; 3],
    block: [u32; 3],
    args: &mut [usize],
) -> Result<()> {
    mock::call_launch(
        name,
        stream,
        (grid[0] as usize) * (block[0] as usize),
        args,
    )
}

#[cfg(test)]
fn launch_kernel(
    name: &'static std::ffi::CStr,
    stream: usize,
    count: usize,
    args: &mut [usize],
) -> Result<()> {
    mock::call_launch(name, stream, count, args)
}

#[cfg(test)]
struct BlasRunner;
#[cfg(test)]
impl BlasRunner {
    fn new(_stream: usize) -> Result<Self> {
        Ok(Self)
    }
    fn mul(
        &self,
        ty: usize,
        trans: [bool; 2],
        mnk: [usize; 3],
        ptrs: [usize; 3],
        lds: [usize; 3],
        beta: f32,
    ) -> Result<()> {
        mock::call_gemm(ty, trans, mnk, ptrs, lds, beta)
    }
}

#[cfg(test)]
pub(super) mod mock {
    use super::*;
    use std::cell::RefCell;

    pub type LaunchFn = dyn FnMut(&'static std::ffi::CStr, usize, usize, &mut [usize]) -> Result<()>;
    pub type GemmFn =
        dyn FnMut(usize, [bool; 2], [usize; 3], [usize; 3], [usize; 3], f32) -> Result<()>;

    thread_local! {
        static LAUNCH: RefCell<Option<Box<LaunchFn>>> = RefCell::new(None);
        static GEMM: RefCell<Option<Box<GemmFn>>> = RefCell::new(None);
        static MAX_ROWS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }

    pub struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            LAUNCH.with(|c| *c.borrow_mut() = None);
            GEMM.with(|c| *c.borrow_mut() = None);
            MAX_ROWS.with(|c| c.set(None));
        }
    }

    pub fn install(launch: Box<LaunchFn>, gemm: Box<GemmFn>) -> Guard {
        LAUNCH.with(|c| *c.borrow_mut() = Some(launch));
        GEMM.with(|c| *c.borrow_mut() = Some(gemm));
        MAX_ROWS.with(|c| c.set(None));
        Guard
    }

    pub fn set_max_rows(cap: Option<usize>) {
        MAX_ROWS.with(|c| c.set(cap));
    }

    pub(super) fn max_rows() -> Option<usize> {
        MAX_ROWS.with(|c| c.get())
    }

    pub(super) fn call_launch(
        name: &'static std::ffi::CStr,
        stream: usize,
        count: usize,
        args: &mut [usize],
    ) -> Result<()> {
        LAUNCH.with(|c| {
            let mut slot = c.borrow_mut();
            slot.as_mut().expect("mock launch not installed")(name, stream, count, args)
        })
    }

    pub(super) fn call_gemm(
        ty: usize,
        trans: [bool; 2],
        mnk: [usize; 3],
        ptrs: [usize; 3],
        lds: [usize; 3],
        beta: f32,
    ) -> Result<()> {
        GEMM.with(|c| {
            let mut slot = c.borrow_mut();
            slot.as_mut().expect("mock gemm not installed")(ty, trans, mnk, ptrs, lds, beta)
        })
    }
}
