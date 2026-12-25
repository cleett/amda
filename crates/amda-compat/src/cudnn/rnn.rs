//! Sequence-major v8 inference. PyTorch transposes batch_first before entry.
//! Packed batches are sorted by descending length, so each step uses a prefix.
use super::legacy::{get, put, State};
use super::*;

#[no_mangle]
pub extern "C" fn cudnnDropoutGetStatesSize(h: Ptr, size: *mut usize) -> i32 {
    status(stream(h).and_then(|_| {
        check(!size.is_null())?;
        unsafe { *size = 0 };
        Ok(())
    }))
}
#[no_mangle]
pub extern "C" fn cudnnSetDropoutDescriptor(
    d: Ptr,
    h: Ptr,
    p: f32,
    _states: Ptr,
    _size: usize,
    _seed: u64,
) -> i32 {
    status((|| {
        stream(h)?;
        supported(p == 0.)?;
        put(d, 4, State::Dropout)
    })())
}
#[no_mangle]
pub extern "C" fn cudnnRestoreDropoutDescriptor(
    d: Ptr,
    h: Ptr,
    p: f32,
    states: Ptr,
    size: usize,
    seed: u64,
) -> i32 {
    cudnnSetDropoutDescriptor(d, h, p, states, size, seed)
}
#[derive(Clone)]
pub(super) struct Net {
    ty: usize,
    input: usize,
    h: usize,
    p: usize,
    gates: usize,
    dirs: usize,
    layers: usize,
}
#[derive(Clone)]
pub(super) struct Data {
    ty: usize,
    width: usize,
    batch: usize,
    steps: Vec<(usize, usize)>,
    rows: usize,
}
fn net(d: Ptr) -> Result<Net> {
    if let State::Network(r) = get(d)? {
        Ok(r)
    } else {
        Err(BAD)
    }
}
fn data(d: Ptr) -> Result<Data> {
    if let State::Data(x) = get(d)? {
        Ok(x)
    } else {
        Err(BAD)
    }
}
#[no_mangle]
pub extern "C" fn cudnnSetRNNDescriptor_v8(
    d: Ptr,
    algo: i32,
    mode: i32,
    bias: i32,
    dir: i32,
    input_mode: i32,
    ty: i32,
    prec: i32,
    math: i32,
    input: i32,
    h: i32,
    p: i32,
    layers: i32,
    dropout: Ptr,
    flags: u32,
) -> i32 {
    status((|| {
        check((0..=1).contains(&dir) && input > 0 && h > 0 && (1..=h).contains(&p) && layers > 0)?;
        supported(
            (0..=3).contains(&algo)
                && matches!(mode, 2 | 3)
                && bias == 2
                && input_mode == 0
                && matches!(ty, 0 | 2 | 9)
                && matches!(prec, 0 | 2 | 9)
                && (0..=3).contains(&math)
                && flags <= 1
                && (mode == 2 || h == p),
        )?;
        if !dropout.is_null() {
            check(matches!(get(dropout)?, State::Dropout))?;
        }
        supported([input, h, layers].into_iter().all(|n| n <= 65536))?;
        let r = Net {
            ty: ty as usize,
            input: input as usize,
            h: h as usize,
            p: p as usize,
            layers: layers as usize,
            dirs: dir as usize + 1,
            gates: if mode == 2 { 4 } else { 3 },
        };
        supported(r.total() <= i32::MAX as usize)?;
        put(d, 8, State::Network(r))
    })())
}
#[no_mangle]
pub extern "C" fn cudnnSetRNNDataDescriptor(
    d: Ptr,
    ty: i32,
    layout: i32,
    time: i32,
    batch: i32,
    width: i32,
    lengths: *const i32,
    _pad: Ptr,
) -> i32 {
    status((|| {
        check(time > 0 && batch > 0 && width > 0 && !lengths.is_null())?;
        supported(
            matches!(ty, 0 | 2 | 9)
                && matches!(layout, 0 | 1)
                && time <= 1 << 20
                && batch <= 1 << 20,
        )?;
        let lens = unsafe { std::slice::from_raw_parts(lengths, batch as usize) };
        check(
            lens[0] == time
                && lens.windows(2).all(|a| a[0] >= a[1])
                && lens[batch as usize - 1] > 0,
        )?;
        supported(layout == 1 || lens[batch as usize - 1] == time)?;
        let mut active = batch as usize;
        let mut rows = 0;
        let mut steps = Vec::new();
        for t in 0..time {
            while lens[active - 1] <= t {
                active -= 1;
            }
            steps.push((rows, active));
            rows += active;
        }
        supported(rows <= i32::MAX as usize / width as usize)?;
        put(
            d,
            7,
            State::Data(Data {
                ty: ty as usize,
                width: width as usize,
                batch: batch as usize,
                steps,
                rows,
            }),
        )
    })())
}

// One pseudo-layer stores contiguous input gates, recurrent gates, both
// bias vectors and (optionally) the LSTM projection, in that order.
impl Net {
    fn bytes(&self) -> usize {
        if self.ty == 0 {
            4
        } else {
            2
        }
    }
    fn width(&self, l: usize) -> usize {
        if l < self.dirs {
            self.input
        } else {
            self.dirs * self.p
        }
    }
    fn size(&self, l: usize) -> usize {
        self.h * self.gates * (self.width(l) + self.p + 2)
            + if self.h == self.p { 0 } else { self.h * self.p }
    }
    fn offset(&self, l: usize) -> usize {
        l.min(self.dirs) * self.size(0) + l.saturating_sub(self.dirs) * self.size(self.dirs)
    }
    fn total(&self) -> usize {
        self.offset(self.layers * self.dirs)
    }
    fn workspace(&self, x: &Data) -> Result<usize> {
        check(x.ty == self.ty && x.width == self.input)?;
        let elements = (x.rows + x.batch) * self.h * self.gates
            + x.batch * self.h
            + if self.layers > 1 {
                x.rows * self.dirs * self.p
            } else {
                0
            };
        supported(
            elements <= i32::MAX as usize
                && x.batch * self.h * self.layers * self.dirs <= i32::MAX as usize,
        )?;
        Ok(elements * self.bytes())
    }
}
#[no_mangle]
pub extern "C" fn cudnnGetRNNWeightSpaceSize(h: Ptr, d: Ptr, size: *mut usize) -> i32 {
    status((|| {
        stream(h)?;
        check(!size.is_null())?;
        let r = net(d)?;
        unsafe { *size = r.total() * r.bytes() };
        Ok(())
    })())
}
#[no_mangle]
pub extern "C" fn cudnnGetRNNTempSpaceSizes(
    h: Ptr,
    d: Ptr,
    mode: i32,
    xd: Ptr,
    work: *mut usize,
    reserve: *mut usize,
) -> i32 {
    status((|| {
        stream(h)?;
        supported(mode == 0)?;
        check(!work.is_null())?;
        let size = net(d)?.workspace(&data(xd)?)?;
        unsafe {
            *work = size;
            if !reserve.is_null() {
                *reserve = 0;
            }
        }
        Ok(())
    })())
}
#[no_mangle]
pub extern "C" fn cudnnGetRNNWeightParams(
    h: Ptr,
    d: Ptr,
    layer: i32,
    size: usize,
    weights: Ptr,
    id: i32,
    md: Ptr,
    ma: *mut Ptr,
    bd: Ptr,
    ba: *mut Ptr,
) -> i32 {
    status((|| {
        stream(h)?;
        let r = net(d)?;
        let l = layer as usize;
        let i = id as usize;
        let g = r.gates;
        let hidden = r.h;
        check(
            l < r.layers * r.dirs
                && size >= r.total() * r.bytes()
                && (i < 2 * g || (i == 8 && r.p < hidden)),
        )?;
        let width = r.width(l);
        let bias = g * hidden * (width + r.p);
        let param = |desc: Ptr, addr: *mut Ptr, off: usize, m: usize, n: usize| -> Result<()> {
            if !desc.is_null() {
                put(
                    desc,
                    10,
                    State::Tensor(
                        r.ty as i32,
                        vec![1, m as i32, n as i32],
                        vec![(m * n) as i32, n as i32, 1],
                    ),
                )?;
            }
            if !addr.is_null() {
                unsafe { *addr = weights.wrapping_byte_add((r.offset(l) + off) * r.bytes()) };
            }
            Ok(())
        };
        if i == 8 {
            param(md, ma, bias + 2 * g * hidden, r.p, hidden)?;
            if !ba.is_null() {
                unsafe { *ba = std::ptr::null_mut() };
            }
        } else {
            let offset = hidden * (i.min(g) * width + i.saturating_sub(g) * r.p);
            param(md, ma, offset, hidden, if i < g { width } else { r.p })?;
            param(bd, ba, bias + i * hidden, hidden, 1)?;
        }
        Ok(())
    })())
}
#[no_mangle]
pub extern "C" fn cudnnRNNForward(
    handle: Ptr,
    d: Ptr,
    mode: i32,
    _seq: Ptr,
    xd: Ptr,
    x: Ptr,
    yd: Ptr,
    y: Ptr,
    hd: Ptr,
    hx: Ptr,
    hy: Ptr,
    cd: Ptr,
    cx: Ptr,
    cy: Ptr,
    weight_size: usize,
    weights: Ptr,
    work_size: usize,
    work: Ptr,
    _reserve_size: usize,
    _reserve: Ptr,
) -> i32 {
    status((|| {
        let stream = stream(handle)?;
        supported(mode == 0)?;
        let r = net(d)?;
        let input = data(xd)?;
        let output = data(yd)?;
        let pitch = r.dirs * r.p;
        check(output.steps == input.steps && output.width == pitch && output.ty == r.ty)?;
        check(work_size >= r.workspace(&input)? && weight_size >= r.total() * r.bytes())?;
        check([x, y, hy, weights, work].iter().all(|p| !p.is_null()))?;
        let batch = input.batch;
        let layers = r.layers * r.dirs;
        let state = |desc, width| -> Result<()> {
            let State::Tensor(t, dims, strides) = get(desc)? else {
                return Err(BAD);
            };
            check(
                t as usize == r.ty
                    && dims.starts_with(&[layers as i32, batch as i32, width as i32])
                    && dims[3..].iter().all(|&x| x == 1),
            )?;
            supported(
                dims.iter()
                    .zip(strides)
                    .zip([batch * width, width, 1])
                    .all(|((&n, s), expected)| n == 1 || s as usize == expected),
            )
        };
        state(hd, r.p)?;
        if r.gates == 4 {
            state(cd, r.h)?;
            check(!cy.is_null())?;
        }
        let copy = |src, dst, count, width, stride| {
            device::launch(
                c"copy_state",
                stream,
                count,
                &mut [src, dst, count, r.ty, width, stride],
            )
        };
        let blas = device::Blas::new(stream)?;
        copy(hx as usize, hy as usize, batch * layers * r.p, r.p, r.p)?;
        if r.gates == 4 {
            copy(cx as usize, cy as usize, batch * layers * r.h, r.h, r.h)?;
        }
        let offset = |ptr: usize, i: usize| ptr.wrapping_add(i * r.bytes());
        let gates = r.gates * r.h;
        let rows = input.rows;
        let ig = work as usize;
        let hg = offset(ig, rows * gates);
        let temp = offset(hg, batch * gates);
        let buffer = offset(temp, batch * r.h);
        let mut src = x as usize;
        for layer in 0..r.layers {
            // Alternate between caller output and scratch, finishing in y.
            let dst = if (r.layers - layer) % 2 == 1 {
                y as usize
            } else {
                buffer
            };
            for dir in 0..r.dirs {
                let l = layer * r.dirs + dir;
                let width = r.width(l);
                let wi = offset(weights as usize, r.offset(l));
                let wh = offset(wi, gates * width);
                let bias = offset(wh, gates * r.p);
                let h = offset(hy as usize, l * batch * r.p);
                let c = offset(cy as usize, l * batch * r.h);
                blas.mul(
                    r.ty,
                    [true, false],
                    [gates, rows, width],
                    [wi, src, ig],
                    [width, width, gates],
                    0.,
                )?;
                for step in 0..input.steps.len() {
                    let t = if dir == 0 {
                        step
                    } else {
                        input.steps.len() - 1 - step
                    };
                    let (start, n) = input.steps[t];
                    let out = offset(dst, start * pitch + dir * r.p);
                    blas.mul(
                        r.ty,
                        [true, false],
                        [gates, n, r.p],
                        [wh, h, hg],
                        [r.p, r.p, gates],
                        0.,
                    )?;
                    let project = r.h != r.p;
                    device::launch(
                        c"recurrent",
                        stream,
                        n * r.h,
                        &mut [
                            offset(ig, start * gates),
                            hg,
                            bias,
                            if project { temp } else { h },
                            c,
                            out,
                            n * r.h,
                            r.ty,
                            r.h,
                            r.gates,
                            pitch,
                            project as usize,
                        ],
                    )?;
                    if project {
                        blas.mul(
                            r.ty,
                            [true, false],
                            [r.p, n, r.h],
                            [offset(bias, 2 * gates), temp, h],
                            [r.h, r.h, r.p],
                            0.,
                        )?;
                        copy(h, out, n * r.p, r.p, pitch)?;
                    }
                }
            }
            src = dst;
        }
        Ok(())
    })())
}
