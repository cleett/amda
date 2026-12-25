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
/// Scratch limit in elements. Larger problems run in several blocks of rows.
const SCRATCH: usize = 64 * 1024 * 1024;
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
        let gemm = [false, true].into_iter().find(|&last| {
            ops.len() == 1
                && groups == 1
                && (point || last || w.dim[0] >= 16)
                && x.dense(last)
                && w.dense(last)
                && y.dense(last)
        });
        let (k, m) = (w.dim[0], y.dim[2..].iter().product::<usize>());
        let r = w.count() / k;
        // The images of a batch are blocks of rows. For the filter gradient they share one
        // product, which NCHW needs to copy. It keeps low precision sums from rounding per image.
        let copies = op == 1 && x.dim[0] > 1 && gemm == Some(false);
        let (mut rows, mut scratch) = (if op == 1 { m * x.dim[0] } else { m }, 0);
        if gemm.is_some() && (!point || copies) {
            let width = if copies { r + k } else { r };
            rows = rows.min((SCRATCH / width).max(1));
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
        // Keep the argument order in sync with convolution in kernels.cu.
        let mut args = vec![
            xp,
            wp,
            yp,
            optional(&self.z)?,
            optional(&self.bias)?,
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
        if let Some(last) = self.gemm {
            let work = v.val(1003).unwrap_or(0) as usize;
            check(self.scratch == 0 || (work != 0 && ![xp, wp, yp].contains(&work)))?;
            self.products([xp, wp, yp, work], last, stream)
        } else {
            device::launch(c"convolution", stream, args[5], &mut args)
        }
    }
    /// Matrix products over blocks of rows. NCHW uses M x R columns and R x K weights.
    /// For NHWC both matrices and the output are stored transposed.
    fn products(&self, [xp, wp, yp, work]: [usize; 4], last: bool, stream: usize) -> Result<()> {
        let (x, w, y) = (&self.x, &self.w, &self.y);
        let ty = x.ty;
        let blas = device::Blas::new(stream)?;
        let at = |ptr: usize, i: usize| ptr.wrapping_add(i * self.bytes());
        let k = w.dim[0];
        let r = w.count() / k;
        let m = y.count() / y.dim[0] / k;
        let (images, total) = if self.op == 1 || (last && self.scratch == 0) {
            (1, m * y.dim[0])
        } else {
            (y.dim[0], m)
        };
        for image in 0..images {
            let input = at(xp, image * x.s[0]);
            let output = at(yp, image * y.s[0]);
            let mut row = 0;
            while row < total {
                let n = if self.scratch == 0 {
                    total
                } else {
                    self.rows.min(total - row)
                };
                let window = |name, count| {
                    let mut args = vec![input, work, count, ty, last as usize];
                    args.extend([(row > 0) as usize, row, n, x.dim[1]]);
                    for t in [x, w, y] {
                        args.extend(&t.dim[2..]);
                    }
                    args.extend(x.s);
                    args.extend(self.stride);
                    args.extend(self.dilation);
                    args.extend(self.pad);
                    device::launch(name, stream, count, &mut args)
                };
                let direct = self.scratch == 0;
                let col = if direct { input } else { work };
                if !direct && self.op != 2 {
                    window(c"im2col", n * x.dim[1])?;
                }
                let (mut out, mut ld) = (at(output, if last { row * k } else { row }), total);
                match (self.op, last) {
                    (0, false) => {
                        blas.mul(ty, [false; 2], [n, k, r], [col, wp, out], [n, r, ld], 0.)?
                    }
                    (0, true) => {
                        blas.mul(ty, [true, false], [k, n, r], [wp, col, out], [r, r, k], 0.)?
                    }
                    (1, _) => {
                        if !last && y.dim[0] > 1 {
                            out = at(work, n * r);
                            ld = n;
                            let count = n * k;
                            let mut args = [yp, out, count, ty, row, n, m, y.s[0], y.s[1]];
                            device::launch(c"batch_rows", stream, count, &mut args)?;
                        }
                        let beta = if row > 0 { 1. } else { 0. };
                        if last {
                            blas.mul(
                                ty,
                                [false, true],
                                [r, k, n],
                                [col, out, wp],
                                [r, k, r],
                                beta,
                            )?
                        } else {
                            blas.mul(
                                ty,
                                [true, false],
                                [r, k, n],
                                [col, out, wp],
                                [n, ld, r],
                                beta,
                            )?
                        }
                    }
                    (2, false) => {
                        blas.mul(ty, [false, true], [n, r, k], [out, wp, col], [ld, r, n], 0.)?
                    }
                    (2, true) => {
                        blas.mul(ty, [false; 2], [r, n, k], [wp, out, col], [r, k, r], 0.)?
                    }
                    _ => return Err(UNSUP),
                }
                if !direct && self.op == 2 {
                    window(c"fold", x.count() / x.dim[0])?;
                }
                row += n;
            }
        }
        Ok(())
    }
}
