//! Spatial batch normalization. PyTorch selects it for every batch_norm when cuDNN is enabled.
use super::legacy::{get, State};
use super::*;

struct Shape {
    ty: usize,
    n: usize,
    c: usize,
    spatial: usize,
    s: [usize; 3],
}
/// Reads an N,C,spatial tensor whose spatial axes form one contiguous run (NCHW and NHWC do).
fn shape(d: Ptr) -> Result<Shape> {
    let State::Tensor(ty, dims, strides) = get(d)? else {
        return Err(BAD);
    };
    supported(matches!(ty, 0 | 2 | 9) && (2..=5).contains(&dims.len()))?;
    let (mut spatial, mut pitch) = (1usize, 1usize);
    for (&n, &s) in dims[2..].iter().zip(&strides[2..]).rev() {
        if n > 1 {
            if spatial == 1 {
                pitch = s as usize;
            }
            supported(s as usize == pitch * spatial)?;
            spatial *= n as usize;
        }
    }
    let t = Shape {
        ty: ty as usize,
        n: dims[0] as usize,
        c: dims[1] as usize,
        spatial,
        s: [strides[0] as usize, strides[1] as usize, pitch],
    };
    let span: usize = [t.n, t.c, spatial]
        .iter()
        .zip(t.s)
        .map(|(n, s)| (n - 1) * s)
        .sum();
    supported(span < i32::MAX as usize && t.n * t.c * spatial <= i32::MAX as usize)?;
    Ok(t)
}
fn same(x: &Shape, others: &[Ptr]) -> Result<Vec<Shape>> {
    others
        .iter()
        .map(|&d| {
            let t = shape(d)?;
            check((t.n, t.c, t.spatial) == (x.n, x.c, x.spatial))?;
            supported(t.ty == x.ty)?;
            Ok(t)
        })
        .collect()
}
/// The statistics are FP32 vectors with one entry per channel.
fn vectors(x: &Shape, d: Ptr, ptrs: &[usize]) -> Result<()> {
    let State::Tensor(ty, dims, _) = get(d)? else {
        return Err(BAD);
    };
    check(dims.iter().map(|&n| n as usize).product::<usize>() == x.c)?;
    supported(ty == 0)?;
    check(ptrs.iter().all(|&p| p != 0))
}
/// `alpha` = 1 and `beta` = 0, FP32 for every storage type. Blending is not implemented.
fn plain(alpha: *const f32, beta: *const f32) -> Result<()> {
    check(!alpha.is_null() && !beta.is_null())?;
    supported(unsafe { *alpha == 1. && *beta == 0. })
}
fn f(v: f64) -> usize {
    (v as f32).to_bits() as usize
}
fn size(h: Ptr, mode: i32, ops: i32, x: Ptr, out: *mut usize) -> i32 {
    status((|| {
        stream(h)?;
        check(!out.is_null())?;
        supported(matches!(mode, 1 | 2) && ops == 0)?;
        shape(x)?;
        unsafe { *out = 0 };
        Ok(())
    })())
}
#[no_mangle]
pub extern "C" fn cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
    h: Ptr,
    mode: i32,
    ops: i32,
    x: Ptr,
    _z: Ptr,
    _y: Ptr,
    _stats: Ptr,
    _activation: Ptr,
    out: *mut usize,
) -> i32 {
    size(h, mode, ops, x, out)
}
#[no_mangle]
pub extern "C" fn cudnnGetBatchNormalizationBackwardExWorkspaceSize(
    h: Ptr,
    mode: i32,
    ops: i32,
    x: Ptr,
    _y: Ptr,
    _dy: Ptr,
    _dz: Ptr,
    _dx: Ptr,
    _stats: Ptr,
    _activation: Ptr,
    out: *mut usize,
) -> i32 {
    size(h, mode, ops, x, out)
}
#[no_mangle]
pub extern "C" fn cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
    h: Ptr,
    mode: i32,
    ops: i32,
    _activation: Ptr,
    x: Ptr,
    out: *mut usize,
) -> i32 {
    size(h, mode, ops, x, out)
}
/// One work-group per channel. Keep the argument order in sync with kernels.cu.
fn reduce(x: &Shape, stream: usize, args: [usize; 10], sy: [usize; 3]) -> Result<()> {
    let mut args = args.to_vec();
    args.extend([x.c, x.ty, x.n, x.spatial]);
    args.extend(x.s);
    args.extend(sy);
    device::launch(c"batch_reduce", stream, x.c * 128, &mut args)
}
/// Forward if `dy` = 0. A non-negative `eps` marks a variance in place of the saved 1 / deviation.
fn apply(x: &Shape, stream: usize, args: [usize; 9], sy: [usize; 3], so: [usize; 3]) -> Result<()> {
    let mut args = args.to_vec();
    let count = x.n * x.c * x.spatial;
    args.extend([count, x.ty, x.n, x.c, x.spatial]);
    args.extend(x.s);
    args.extend(sy);
    args.extend(so);
    device::launch(c"batch_apply", stream, count, &mut args)
}
#[no_mangle]
pub extern "C" fn cudnnBatchNormalizationForwardInference(
    h: Ptr,
    mode: i32,
    alpha: *const f32,
    beta: *const f32,
    xd: Ptr,
    x: usize,
    yd: Ptr,
    y: usize,
    stats: Ptr,
    scale: usize,
    bias: usize,
    mean: usize,
    var: usize,
    eps: f64,
) -> i32 {
    status((|| {
        let queue = stream(h)?;
        supported(matches!(mode, 1 | 2))?;
        let t = shape(xd)?;
        let out = same(&t, &[yd])?;
        plain(alpha, beta)?;
        vectors(&t, stats, &[x, y, scale, bias, mean, var])?;
        check(eps >= 0.)?;
        let args = [x, 0, y, scale, bias, mean, var, 0, f(eps)];
        apply(&t, queue, args, [0; 3], out[0].s)
    })())
}
#[no_mangle]
pub extern "C" fn cudnnBatchNormalizationForwardTrainingEx(
    h: Ptr,
    mode: i32,
    ops: i32,
    alpha: *const f32,
    beta: *const f32,
    xd: Ptr,
    x: usize,
    _zd: Ptr,
    z: usize,
    yd: Ptr,
    y: usize,
    stats: Ptr,
    scale: usize,
    bias: usize,
    factor: f64,
    running_mean: usize,
    running_var: usize,
    eps: f64,
    save_mean: usize,
    save_istd: usize,
    _activation: Ptr,
    _work: Ptr,
    _work_size: usize,
    _reserve: Ptr,
    _reserve_size: usize,
) -> i32 {
    status((|| {
        let queue = stream(h)?;
        supported(matches!(mode, 1 | 2) && ops == 0 && z == 0)?;
        let t = shape(xd)?;
        let out = same(&t, &[yd])?;
        plain(alpha, beta)?;
        // The batch statistics feed the second kernel, so the caller has to keep them.
        vectors(&t, stats, &[x, y, scale, bias, save_mean, save_istd])?;
        check((running_mean == 0) == (running_var == 0) && eps >= 0.)?;
        let args = [
            x,
            0,
            save_mean,
            save_istd,
            running_mean,
            running_var,
            f(factor),
            f(eps),
            0,
            0,
        ];
        reduce(&t, queue, args, [0; 3])?;
        let args = [x, 0, y, scale, bias, save_mean, save_istd, 0, f(-1.)];
        apply(&t, queue, args, [0; 3], out[0].s)
    })())
}
#[no_mangle]
pub extern "C" fn cudnnBatchNormalizationBackwardEx(
    h: Ptr,
    mode: i32,
    ops: i32,
    alpha: *const f32,
    beta: *const f32,
    alpha_param: *const f32,
    beta_param: *const f32,
    xd: Ptr,
    x: usize,
    _yd: Ptr,
    _y: usize,
    dyd: Ptr,
    dy: usize,
    _dzd: Ptr,
    dz: usize,
    dxd: Ptr,
    dx: usize,
    stats: Ptr,
    scale: usize,
    _bias: usize,
    dscale: usize,
    dbias: usize,
    _eps: f64,
    mean: usize,
    istd: usize,
    _activation: Ptr,
    _work: Ptr,
    _work_size: usize,
    _reserve: Ptr,
    _reserve_size: usize,
) -> i32 {
    status((|| {
        let queue = stream(h)?;
        supported(matches!(mode, 1 | 2) && ops == 0 && dz == 0)?;
        let t = shape(xd)?;
        let grad = same(&t, &[dyd, dxd])?;
        plain(alpha, beta)?;
        plain(alpha_param, beta_param)?;
        // Without the saved statistics the forward pass would have to be repeated.
        vectors(&t, stats, &[x, dy, dx, scale, dscale, dbias, mean, istd])?;
        reduce(
            &t,
            queue,
            [x, dy, mean, istd, 0, 0, 0, 0, dscale, dbias],
            grad[0].s,
        )?;
        let args = [x, dy, dx, scale, dbias, mean, istd, dscale, f(-1.)];
        apply(&t, queue, args, grad[0].s, grad[1].s)
    })())
}
