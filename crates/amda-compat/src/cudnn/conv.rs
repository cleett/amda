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
    mock::is_high_cu()
}

/// Returns `(mul, shift)` such that for all `0 <= x <= i32::MAX` and `1 <= d <= i32::MAX`:
/// if `mul == 0`, `x / d == x`; otherwise `((x as u64 * mul as u64) >> (32 + shift)) == x / d`.
pub(super) fn magic_div_u32(d: usize) -> (u32, u32) {
    let d = d as u32;
    if d <= 1 {
        return (0, 0);
    }
    let l = 32 - (d - 1).leading_zeros();
    let shift = l - 1;
    let num = (1u64 << (32 + shift)) + (d as u64) - 1;
    ((num / d as u64) as u32, shift)
}

#[cfg(not(test))]
fn mfma_igemm_fn(name: &'static std::ffi::CStr) -> Option<usize> {
    device::conv_igemm_fn(name)
}

#[cfg(test)]
fn mfma_igemm_fn(name: &'static std::ffi::CStr) -> Option<usize> {
    mock::mfma_fn(name)
}

#[cfg(not(test))]
fn nchw_fast_conv_fn(name: &'static std::ffi::CStr) -> Option<usize> {
    device::conv_nchw_fast_fn(name)
}

#[cfg(test)]
fn nchw_fast_conv_fn(name: &'static std::ffi::CStr) -> Option<usize> {
    mock::mfma_fn(name)
}

fn nchw_igemm_kernel_name(ty: usize, tile_n: usize) -> &'static std::ffi::CStr {
    match (ty, tile_n) {
        (9, 32) => c"amda_conv_nchw_igemm_bf16_128x32",
        (9, _) => c"amda_conv_nchw_igemm_bf16_64x64",
        (_, 32) => c"amda_conv_nchw_igemm_f16_128x32",
        _ => c"amda_conv_nchw_igemm_f16_64x64",
    }
}

fn mfma_kernel_name(ty: usize, tile_m: usize) -> &'static std::ffi::CStr {
    match (ty, tile_m) {
        (0, _) => c"amda_conv_igemm_f32_mfma",
        (9, 128) => c"amda_conv_igemm_bf16_mfma_128x64",
        (9, _) => c"amda_conv_igemm_bf16_mfma",
        (_, 128) => c"amda_conv_igemm_f16_mfma_128x64",
        _ => c"amda_conv_igemm_f16_mfma",
    }
}

/// Scratch limit in elements. Larger problems run in several blocks of rows.
const SCRATCH: usize = 64 * 1024 * 1024;
/// Byte budget for batched NHWC/NCHW forward `im2col` scratch (`48 MiB` on `<128-CU` GPUs to stay
/// inside `64–128 MiB` Infinity Cache, `96 MiB` on `>=128-CU` CDNA3/4 GPUs with `256 MiB` LLC).
const NHWC_SCRATCH_BYTES_DEFAULT: usize = 48 * 1024 * 1024;
const NHWC_SCRATCH_BYTES_HIGH_CU: usize = 96 * 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastConv {
    None,
    MfmaIgemm { last: bool, tile_m: usize, func: usize },
    NchwDirect3x3SplitC { func: usize },
    NchwMfmaIgemm { tile_m: usize, tile_n: usize, func: usize },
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
    nchw_batch: bool,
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
        let allow_mfma = std::env::var("AMDA_CUDNN_MFMA_IGEMM").as_deref() != Ok("0");
        let allow_igemm = std::env::var("AMDA_CUDNN_IGEMM").as_deref() != Ok("0");
        let allow_d3x3 = std::env::var("AMDA_CUDNN_DIRECT_3X3").as_deref() != Ok("0");
        let total_m = x.dim[0] * m;
        let cg = x.dim[1] / groups;
        let kg = w.dim[0] / groups;
        let mfma_shape_ok = groups > 1 || cg <= 32;
        let mfma_layout = if is_2d
            && allow_mfma
            && !point
            && matches!(x.ty, 0 | 2 | 9)
            && kg >= 16
            && mfma_shape_ok
        {
            if x.dense(true) && w.dense(true) && y.dense(true) {
                Some(true)
            } else if x.dense(false) && w.dense(false) && y.dense(false) {
                Some(false)
            } else {
                None
            }
        } else {
            None
        };
        let nchw_dense = x.dense(false) && w.dense(false) && y.dense(false);
        let nchw_splitc_3x3 = if is_2d
            && allow_d3x3
            && allow_mfma
            && nchw_dense
            && x.ty == 0
            && w.dim[3] == 3
            && w.dim[4] == 3
            && stride == [1, 1, 1]
            && dilation == [1, 1, 1]
            && pad == [0, 1, 1]
            && post == [0, 1, 1]
            && y.dim[3] == x.dim[3]
            && y.dim[4] == x.dim[4]
            && kg <= 8
            && cg >= 16
        {
            nchw_fast_conv_fn(c"amda_conv_nchw_direct_3x3_splitc_f32")
        } else {
            None
        };
        let nchw_mfma_choice = if nchw_splitc_3x3.is_none()
            && mfma_layout == Some(false)
            && matches!(x.ty, 2 | 9)
        {
            let (tm, tn) = if kg <= 32 { (128, 32) } else { (64, 64) };
            nchw_fast_conv_fn(nchw_igemm_kernel_name(x.ty, tn)).map(|func| (tm, tn, func))
        } else {
            None
        };
        let mfma_choice = if nchw_splitc_3x3.is_none() && nchw_mfma_choice.is_none() {
            mfma_layout.and_then(|last| {
                let want_128 = x.ty != 0
                    && kg > 32
                    && total_m >= 128
                    && total_m.div_ceil(128) * kg.div_ceil(64) * groups >= 64;
                let primary = if want_128 { 128 } else { 64 };
                mfma_igemm_fn(mfma_kernel_name(x.ty, primary))
                    .map(|func| (last, primary, func))
                    .or_else(|| {
                        (primary != 64)
                            .then(|| mfma_igemm_fn(mfma_kernel_name(x.ty, 64)).map(|f| (last, 64, f)))
                            .flatten()
                    })
            })
        } else {
            None
        };
        let fast = if let Some(func) = nchw_splitc_3x3 {
            FastConv::NchwDirect3x3SplitC { func }
        } else if let Some((tile_m, tile_n, func)) = nchw_mfma_choice {
            FastConv::NchwMfmaIgemm {
                tile_m,
                tile_n,
                func,
            }
        } else if let Some((last, tile_m, func)) = mfma_choice {
            FastConv::MfmaIgemm { last, tile_m, func }
        } else if is_2d
            && allow_igemm
            && groups == 1
            && !point
            && x.dense(true)
            && w.dense(true)
            && y.dense(true)
            && x.dim[1] <= 32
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
            && ((w.dim[0] < 16 && (!high_cu() || r < 64))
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
        // from rounding per image. Forward NCHW batches across N via strided batched TN GEMM
        // when scratch fits (keeping tiny 1D/small-product shapes single-image for minimal ws).
        let elem_bytes = if x.ty == 0 { 4 } else { 2 };
        let nhwc_elems = (if high_cu() {
            NHWC_SCRATCH_BYTES_HIGH_CU
        } else {
            NHWC_SCRATCH_BYTES_DEFAULT
        }) / elem_bytes;
        let copies = op == 1 && x.dim[0] > 1 && gemm == Some(false);
        let nchw_batch = op == 0
            && gemm == Some(false)
            && y.dim[0] > 1
            && (point
                || m.checked_mul(r)
                    .and_then(|mr| (mr >= 256).then(|| mr.checked_mul(y.dim[0])))
                    .flatten()
                    .is_some_and(|total_elems| total_elems <= nhwc_elems.min(SCRATCH)));
        let batched = op == 1 || (op == 0 && gemm == Some(true)) || nchw_batch;
        let (mut rows, mut scratch) = (if batched { m * x.dim[0] } else { m }, 0);
        if gemm.is_some() && (!point || copies) {
            let width = if copies { r + k } else { r };
            if op == 0 && gemm == Some(true) {
                let cap = (nhwc_elems / width).max(m).min((SCRATCH / width).max(1));
                if rows > cap {
                    let chunks = rows.div_ceil(cap);
                    let balanced = rows.div_ceil(chunks);
                    rows = balanced.next_multiple_of(64).min(cap).min(rows);
                }
            } else if !nchw_batch {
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
            nchw_batch,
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
            FastConv::MfmaIgemm { last, tile_m, func } => {
                let (n, c_tot, k_tot, g) = (x.dim[0], x.dim[1], w.dim[0], self.groups);
                let (cg, kg) = (c_tot / g, k_tot / g);
                let (h, w_in) = (x.dim[3], x.dim[4]);
                let (r, s) = (w.dim[3], w.dim[4]);
                let (oh, ow) = (y.dim[3], y.dim[4]);
                let (m_sp, s_sp) = magic_div_u32(oh * ow);
                let (m_ow, s_ow) = magic_div_u32(ow);
                let (m_c, s_c) = magic_div_u32(if last { cg } else { r * s });
                let (m_s, s_s) = magic_div_u32(s);
                let bias_ty = self.bias.as_ref().map_or(0, |b| b.ty);
                let flags = (last as u32)
                    | ((self.relu as u32) << 1)
                    | (((bias_ty == 0) as u32) << 2)
                    | (((bias_ty == 9) as u32) << 3);
                let bias_str = self.bias.as_ref().map_or(0, |b| b.s[1]) as u32;
                let mut ptrs = [xp, wp, yp, zp, bp];
                let mut scalars = [
                    n as u32,
                    cg as u32,
                    kg as u32,
                    h as u32,
                    w_in as u32,
                    r as u32,
                    s as u32,
                    oh as u32,
                    ow as u32,
                    self.stride[1] as u32,
                    self.stride[2] as u32,
                    self.dilation[1] as u32,
                    self.dilation[2] as u32,
                    self.pad[1] as u32,
                    self.pad[2] as u32,
                    flags,
                    self.scale.to_bits(),
                    bias_str,
                    m_sp,
                    s_sp,
                    m_ow,
                    s_ow,
                    m_c,
                    s_c,
                    m_s,
                    s_s,
                    g as u32,
                ];
                let grid = [
                    (n * oh * ow).div_ceil(tile_m) as u32,
                    kg.div_ceil(64) as u32,
                    g as u32,
                ];
                launch_mfma_igemm(
                    mfma_kernel_name(x.ty, tile_m),
                    func,
                    stream,
                    grid,
                    [256, 1, 1],
                    &mut ptrs,
                    &mut scalars,
                )
            }
            FastConv::NchwDirect3x3SplitC { func } => {
                let (n, c_tot, k_tot, g) = (x.dim[0], x.dim[1], w.dim[0], self.groups);
                let (cg, kg) = (c_tot / g, k_tot / g);
                let (h, w_in) = (x.dim[3], x.dim[4]);
                let wtiles = w_in.div_ceil(8);
                let (m_g, s_g) = magic_div_u32(g);
                let (m_wt, s_wt) = magic_div_u32(wtiles);
                let bias_ty = self.bias.as_ref().map_or(0, |b| b.ty);
                let flags = ((self.relu as u32) << 1)
                    | (((bias_ty == 0) as u32) << 2)
                    | (((bias_ty == 9) as u32) << 3);
                let bias_str = self.bias.as_ref().map_or(0, |b| b.s[1]) as u32;
                let mut ptrs = [xp, wp, yp, zp, bp];
                let mut scalars = [
                    n as u32,
                    cg as u32,
                    kg as u32,
                    h as u32,
                    w_in as u32,
                    3,
                    3,
                    h as u32,
                    w_in as u32,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    flags,
                    self.scale.to_bits(),
                    bias_str,
                    m_g,
                    s_g,
                    0,
                    0,
                    m_wt,
                    s_wt,
                    0,
                    0,
                    g as u32,
                ];
                let grid = [
                    (h.div_ceil(8) * wtiles) as u32,
                    kg.div_ceil(4) as u32,
                    (n * g) as u32,
                ];
                launch_mfma_igemm(
                    c"amda_conv_nchw_direct_3x3_splitc_f32",
                    func,
                    stream,
                    grid,
                    [256, 1, 1],
                    &mut ptrs,
                    &mut scalars,
                )
            }
            FastConv::NchwMfmaIgemm {
                tile_m,
                tile_n,
                func,
            } => {
                let (n, c_tot, k_tot, g) = (x.dim[0], x.dim[1], w.dim[0], self.groups);
                let (cg, kg) = (c_tot / g, k_tot / g);
                let (h, w_in) = (x.dim[3], x.dim[4]);
                let (r, s) = (w.dim[3], w.dim[4]);
                let (oh, ow) = (y.dim[3], y.dim[4]);
                let (m_sp, s_sp) = magic_div_u32(oh * ow);
                let (m_ow, s_ow) = magic_div_u32(ow);
                let (m_c, s_c) = magic_div_u32(r * s);
                let (m_s, s_s) = magic_div_u32(s);
                let bias_ty = self.bias.as_ref().map_or(0, |b| b.ty);
                let flags = ((self.relu as u32) << 1)
                    | (((bias_ty == 0) as u32) << 2)
                    | (((bias_ty == 9) as u32) << 3);
                let bias_str = self.bias.as_ref().map_or(0, |b| b.s[1]) as u32;
                let mut ptrs = [xp, wp, yp, zp, bp];
                let mut scalars = [
                    n as u32,
                    cg as u32,
                    kg as u32,
                    h as u32,
                    w_in as u32,
                    r as u32,
                    s as u32,
                    oh as u32,
                    ow as u32,
                    self.stride[1] as u32,
                    self.stride[2] as u32,
                    self.dilation[1] as u32,
                    self.dilation[2] as u32,
                    self.pad[1] as u32,
                    self.pad[2] as u32,
                    flags,
                    self.scale.to_bits(),
                    bias_str,
                    m_sp,
                    s_sp,
                    m_ow,
                    s_ow,
                    m_c,
                    s_c,
                    m_s,
                    s_s,
                    g as u32,
                ];
                let grid = [
                    (n * oh * ow).div_ceil(tile_m) as u32,
                    kg.div_ceil(tile_n) as u32,
                    g as u32,
                ];
                launch_mfma_igemm(
                    nchw_igemm_kernel_name(x.ty, tile_n),
                    func,
                    stream,
                    grid,
                    [256, 1, 1],
                    &mut ptrs,
                    &mut scalars,
                )
            }
            FastConv::NhwcIgemm => {
                let (n, c, k) = (x.dim[0], x.dim[1], w.dim[0]);
                let (h, w_in) = (x.dim[3], x.dim[4]);
                let (r, s) = (w.dim[3], w.dim[4]);
                let (oh, ow) = (y.dim[3], y.dim[4]);
                let (m_sp, s_sp) = magic_div_u32(oh * ow);
                let (m_ow, s_ow) = magic_div_u32(ow);
                let (m_c, s_c) = magic_div_u32(c);
                let (m_s, s_s) = magic_div_u32(s);
                let mut fargs = [
                    xp,
                    wp,
                    yp,
                    zp,
                    bp,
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
                    m_sp as usize,
                    s_sp as usize,
                    m_ow as usize,
                    s_ow as usize,
                    m_c as usize,
                    s_c as usize,
                    m_s as usize,
                    s_s as usize,
                ];
                let name = match x.ty {
                    0 => c"conv_nhwc_igemm_f32",
                    9 => c"conv_nhwc_igemm_bf16",
                    _ => c"conv_nhwc_igemm_f16",
                };
                let grid = [
                    (n * oh * ow).div_ceil(64) as u32,
                    k.div_ceil(64) as u32,
                    1,
                ];
                launch_kernel_grid(name, stream, grid, [256, 1, 1], &mut fargs)
            }
            FastConv::NchwDirect3x3 => {
                let (n, c, k, g) = (x.dim[0], x.dim[1], w.dim[0], self.groups);
                let (cg, kg) = (c / g, k / g);
                let (h, w_in) = (x.dim[3], x.dim[4]);
                let wtiles = w_in.div_ceil(8);
                let (m_wt, s_wt) = magic_div_u32(wtiles);
                let (m_g, s_g) = magic_div_u32(g);
                let mut fargs = [
                    xp,
                    wp,
                    yp,
                    zp,
                    bp,
                    n,
                    c,
                    k,
                    g,
                    cg,
                    kg,
                    h,
                    w_in,
                    self.relu as usize,
                    self.scale.to_bits() as usize,
                    self.bias.as_ref().map_or(0, |b| b.s[1]),
                    self.bias.as_ref().map_or(0, |b| b.ty),
                    m_wt as usize,
                    s_wt as usize,
                    m_g as usize,
                    s_g as usize,
                ];
                let is_kg4 = kg <= 4;
                let name = match (is_kg4, x.ty) {
                    (true, 0) => c"conv_nchw_direct_3x3_kg4_f32",
                    (true, 9) => c"conv_nchw_direct_3x3_kg4_bf16",
                    (true, _) => c"conv_nchw_direct_3x3_kg4_f16",
                    (false, 0) => c"conv_nchw_direct_3x3_f32",
                    (false, 9) => c"conv_nchw_direct_3x3_bf16",
                    (false, _) => c"conv_nchw_direct_3x3_f16",
                };
                let kg_tile = if is_kg4 { 4 } else { 8 };
                let grid = [
                    (h.div_ceil(8) * wtiles) as u32,
                    kg.div_ceil(kg_tile) as u32,
                    (n * g) as u32,
                ];
                launch_kernel_grid(name, stream, grid, [64, 1, 1], &mut fargs)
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
        } else if self.nchw_batch {
            (1, m, self.groups)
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
                let direct = self.scratch == 0;
                if self.nchw_batch && self.op == 0 && !last {
                    let batch_n = y.dim[0];
                    let col = if direct { input } else { work };
                    if !direct {
                        let total_rows = batch_n * m;
                        let (m_sp, s_sp) = magic_div_u32(m);
                        let (m_hw, s_hw) = magic_div_u32(y.dim[3] * y.dim[4]);
                        let (m_ow, s_ow) = magic_div_u32(y.dim[4]);
                        let filter = w.dim[2] * w.dim[3] * w.dim[4];
                        let (m_fl, s_fl) = magic_div_u32(filter);
                        let (m_rs, s_rs) = magic_div_u32(w.dim[3] * w.dim[4]);
                        let (m_s, s_s) = magic_div_u32(w.dim[4]);
                        let mut args = vec![input, col, ty, 0, total_rows, c];
                        for t in [x, w, y] {
                            args.extend(&t.dim[2..]);
                        }
                        args.extend(x.s);
                        args.extend(self.stride);
                        args.extend(self.dilation);
                        args.extend(self.pad);
                        args.extend([
                            m_sp as usize,
                            s_sp as usize,
                            m_hw as usize,
                            s_hw as usize,
                            m_ow as usize,
                            s_ow as usize,
                            m_fl as usize,
                            s_fl as usize,
                            m_rs as usize,
                            s_rs as usize,
                            m_s as usize,
                            s_s as usize,
                        ]);
                        let grid = [
                            total_rows.div_ceil(32) as u32,
                            r.div_ceil(32) as u32,
                            1,
                        ];
                        launch_kernel_grid(c"im2col_tn", stream, grid, [256, 1, 1], &mut args)?;
                    }
                    let (trans, lds, sa) = if direct {
                        ([false, false], [m, r, m], x.s[0] as i64)
                    } else {
                        ([true, false], [r, r, m], (m * r) as i64)
                    };
                    blas.mul_strided_batched(
                        ty,
                        trans,
                        [m, k, r],
                        [col, weights, output],
                        lds,
                        [sa, 0, y.s[0] as i64],
                        batch_n,
                        fwd_beta,
                    )?;
                    continue;
                }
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
                    let col = if direct { input } else { work };
                    if !direct && self.op != 2 {
                        if self.op == 0 && !last {
                            let (m_sp, s_sp) = magic_div_u32(m);
                            let (m_hw, s_hw) = magic_div_u32(y.dim[3] * y.dim[4]);
                            let (m_ow, s_ow) = magic_div_u32(y.dim[4]);
                            let filter = w.dim[2] * w.dim[3] * w.dim[4];
                            let (m_fl, s_fl) = magic_div_u32(filter);
                            let (m_rs, s_rs) = magic_div_u32(w.dim[3] * w.dim[4]);
                            let (m_s, s_s) = magic_div_u32(w.dim[4]);
                            let mut args = vec![input, work, ty, row, n, c];
                            for t in [x, w, y] {
                                args.extend(&t.dim[2..]);
                            }
                            args.extend(x.s);
                            args.extend(self.stride);
                            args.extend(self.dilation);
                            args.extend(self.pad);
                            args.extend([
                                m_sp as usize,
                                s_sp as usize,
                                m_hw as usize,
                                s_hw as usize,
                                m_ow as usize,
                                s_ow as usize,
                                m_fl as usize,
                                s_fl as usize,
                                m_rs as usize,
                                s_rs as usize,
                                m_s as usize,
                                s_s as usize,
                            ]);
                            let grid = [n.div_ceil(32) as u32, r.div_ceil(32) as u32, 1];
                            launch_kernel_grid(c"im2col_tn", stream, grid, [256, 1, 1], &mut args)?;
                        } else {
                            window(c"im2col", n * c)?;
                        }
                    }
                    let (mut out, mut ld) = (at(output, if last { row * k } else { row }), total);
                    match (self.op, last) {
                        (0, false) => {
                            let (trans, lda, ldb) = if direct {
                                ([false, false], n, r)
                            } else {
                                ([true, false], r, r)
                            };
                            blas.mul(
                                ty,
                                trans,
                                [n, k, r],
                                [col, weights, out],
                                [lda, ldb, ld],
                                fwd_beta,
                            )?
                        }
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
            let batch_n = y.dim[0];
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
                batch_n,
            ];
            let grid = if last {
                [
                    k_global.div_ceil(256) as u32,
                    m.min(65535) as u32,
                    batch_n.min(65535) as u32,
                ]
            } else {
                [
                    m.div_ceil(256) as u32,
                    k_global.min(65535) as u32,
                    batch_n.min(65535) as u32,
                ]
            };
            launch_kernel_grid(c"conv_epilogue", stream, grid, [64, 1, 1], &mut args)?;
        }
        Ok(())
    }
}

#[cfg(not(test))]
fn launch_mfma_igemm(
    _name: &'static std::ffi::CStr,
    func: usize,
    stream: usize,
    grid: [u32; 3],
    block: [u32; 3],
    ptrs: &mut [usize; 5],
    scalars: &mut [u32; 27],
) -> Result<()> {
    let mut params = [std::ptr::null_mut(); 32];
    for (i, p) in ptrs.iter_mut().enumerate() {
        params[i] = p as *mut usize;
    }
    for (i, s) in scalars.iter_mut().enumerate() {
        params[5 + i] = (s as *mut u32).cast();
    }
    device::launch_fn_raw(func, stream, grid, block, &mut params)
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
    #[allow(clippy::too_many_arguments)]
    fn mul_strided_batched(
        &self,
        ty: usize,
        trans: [bool; 2],
        mnk: [usize; 3],
        ptrs: [usize; 3],
        lds: [usize; 3],
        strides: [i64; 3],
        batch_count: usize,
        beta: f32,
    ) -> Result<()> {
        self.0
            .mul_strided_batched(ty, trans, mnk, ptrs, lds, strides, batch_count, beta)
    }
}

#[cfg(test)]
fn launch_mfma_igemm(
    name: &'static std::ffi::CStr,
    _func: usize,
    stream: usize,
    grid: [u32; 3],
    block: [u32; 3],
    ptrs: &mut [usize; 5],
    scalars: &mut [u32; 27],
) -> Result<()> {
    let mut flat = [0usize; 32];
    flat[..5].copy_from_slice(ptrs);
    for (i, &s) in scalars.iter().enumerate() {
        flat[5 + i] = s as usize;
    }
    mock::call_launch(
        name,
        stream,
        (grid[0] as usize) * (block[0] as usize),
        &mut flat,
    )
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
    #[allow(clippy::too_many_arguments)]
    fn mul_strided_batched(
        &self,
        ty: usize,
        trans: [bool; 2],
        mnk: [usize; 3],
        ptrs: [usize; 3],
        lds: [usize; 3],
        strides: [i64; 3],
        batch_count: usize,
        beta: f32,
    ) -> Result<()> {
        let elem_bytes = if ty == 0 { 4isize } else { 2isize };
        for i in 0..batch_count {
            let ii = i as i64;
            let a = (ptrs[0] as isize).wrapping_add((ii * strides[0]) as isize * elem_bytes) as usize;
            let b = (ptrs[1] as isize).wrapping_add((ii * strides[1]) as isize * elem_bytes) as usize;
            let c = (ptrs[2] as isize).wrapping_add((ii * strides[2]) as isize * elem_bytes) as usize;
            mock::call_gemm(ty, trans, mnk, [a, b, c], lds, beta)?;
        }
        Ok(())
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
        static MFMA_AVAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static HIGH_CU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            LAUNCH.with(|c| *c.borrow_mut() = None);
            GEMM.with(|c| *c.borrow_mut() = None);
            MAX_ROWS.with(|c| c.set(None));
            MFMA_AVAIL.with(|c| c.set(false));
            HIGH_CU.with(|c| c.set(false));
        }
    }

    pub fn install(launch: Box<LaunchFn>, gemm: Box<GemmFn>) -> Guard {
        LAUNCH.with(|c| *c.borrow_mut() = Some(launch));
        GEMM.with(|c| *c.borrow_mut() = Some(gemm));
        MAX_ROWS.with(|c| c.set(None));
        MFMA_AVAIL.with(|c| c.set(false));
        HIGH_CU.with(|c| c.set(false));
        Guard
    }

    pub fn set_max_rows(cap: Option<usize>) {
        MAX_ROWS.with(|c| c.set(cap));
    }

    pub fn set_mfma_available(avail: bool) {
        MFMA_AVAIL.with(|c| c.set(avail));
    }

    pub fn set_high_cu(high: bool) {
        HIGH_CU.with(|c| c.set(high));
    }

    pub(super) fn is_high_cu() -> bool {
        HIGH_CU.with(|c| c.get())
    }

    pub(super) fn mfma_fn(_name: &'static std::ffi::CStr) -> Option<usize> {
        MFMA_AVAIL.with(|c| c.get().then_some(1))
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
