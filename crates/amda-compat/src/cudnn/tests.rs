use super::*;
use std::ptr::null_mut;

#[test]
#[cfg(unix)]
fn serial_device_functions() {
    let out = std::env::temp_dir().join(format!("amda-dnn-{}", std::process::id()));
    std::fs::create_dir(&out).unwrap();
    let exe = out.join("host");
    assert!(std::process::Command::new("c++")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src/cudnn"))
        .args(["-std=c++17", "-O2", "host.cpp", "-o"])
        .arg(&exe)
        .status()
        .unwrap()
        .success());
    let result = std::process::Command::new(&exe).status().unwrap();
    std::fs::remove_dir_all(out).unwrap();
    assert!(result.success());
}
fn create(k: i32) -> Ptr {
    let mut d = null_mut();
    assert_eq!(cudnnBackendCreateDescriptor(k, &mut d), 0);
    d
}
fn set(d: Ptr, a: i32, t: i32, v: &[i64]) {
    assert_eq!(
        cudnnBackendSetAttribute(d, a, t, v.len() as i64, v.as_ptr().cast()),
        0
    );
}
#[test]
fn attributes_and_lifetimes() {
    let d = create(17);
    assert_eq!(cudnnBackendFinalize(d), BAD);
    let dims = [1i64, 3, 9];
    assert_eq!(
        cudnnBackendSetAttribute(d, 902, 1, 3, dims.as_ptr().cast()),
        BAD
    );
    assert_eq!(
        cudnnBackendSetAttribute(d, 901, 1, 2, dims.as_ptr().cast()),
        BAD
    );
    assert_eq!(cudnnBackendSetAttribute(d, 901, 1, 1, null_mut()), BAD);
    set(d, 900, 3, &[4]);
    set(d, 901, 1, &[0]);
    set(d, 902, 3, &dims);
    set(d, 903, 3, &[27, 9, 1]);
    set(d, 906, 3, &[42]);
    assert_eq!(cudnnBackendFinalize(d), 0);
    assert_eq!(cudnnBackendFinalize(d), BAD);
    assert_eq!(
        cudnnBackendSetAttribute(d, 906, 3, 1, dims.as_ptr().cast()),
        BAD
    );
    let mut count = 0;
    let mut buf = [-1i64; 3];
    assert_eq!(
        cudnnBackendGetAttribute(d, 902, 3, 0, &mut count, null_mut()),
        0
    );
    assert_eq!(count, 3);
    assert_eq!(
        cudnnBackendGetAttribute(d, 902, 3, 2, &mut count, buf.as_mut_ptr().cast()),
        0
    );
    assert_eq!(buf, [1, 3, -1]);
    let graph = create(15);
    set(graph, 801, 15, &[d as i64]);
    assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
    assert_eq!(cudnnBackendDestroyDescriptor(d), BAD);
    assert_eq!(cudnnBackendFinalize(graph), UNSUP);
    assert_eq!(cudnnBackendDestroyDescriptor(graph), 0);
}
#[test]
fn variant_pack_requires_unique_ids_and_matching_counts() {
    let v = create(16);
    set(v, 1000, 3, &[1, 1]);
    set(v, 1001, 6, &[10, 20]);
    assert_eq!(cudnnBackendFinalize(v), BAD);
    set(v, 1000, 3, &[1]);
    assert_eq!(cudnnBackendFinalize(v), BAD);
    set(v, 1000, 3, &[1, 2]);
    assert_eq!(cudnnBackendFinalize(v), 0);
    assert_eq!(cudnnBackendDestroyDescriptor(v), 0);
}
#[test]
fn rnn_weight_layout_and_training_status() {
    let (mut h, mut d, mut data) = (null_mut(), null_mut(), null_mut());
    assert_eq!(cudnnCreate(&mut h), 0);
    assert_eq!(cudnnCreateRNNDescriptor(&mut d), 0);
    assert_eq!(cudnnCreateRNNDataDescriptor(&mut data), 0);
    assert_eq!(
        cudnnSetRNNDescriptor_v8(d, 0, 2, 2, 1, 0, 0, 0, 0, 5, 8, 3, 2, null_mut(), 0),
        0
    );
    let mut bytes = 0;
    assert_eq!(cudnnGetRNNWeightSpaceSize(h, d, &mut bytes), 0);
    let first = 32 * (5 + 3 + 2) + 24;
    let next = 32 * (6 + 3 + 2) + 24;
    assert_eq!(bytes, 4 * 2 * (first + next));
    let mut projection = null_mut();
    assert_eq!(
        cudnnGetRNNWeightParams(
            h,
            d,
            3,
            bytes,
            null_mut(),
            8,
            null_mut(),
            &mut projection,
            null_mut(),
            null_mut()
        ),
        0
    );
    assert_eq!(projection as usize, bytes - 4 * 24);
    assert_eq!(
        cudnnSetRNNDataDescriptor(data, 0, 1, 3, 2, 5, [3, 1].as_ptr(), null_mut()),
        0
    );
    assert_eq!(
        cudnnGetRNNTempSpaceSizes(h, d, 1, data, &mut bytes, null_mut()),
        UNSUP
    );
    assert_eq!(
        cudnnGetRNNTempSpaceSizes(h, d, 0, data, &mut bytes, null_mut()),
        0
    );
    assert_eq!(bytes, 4 * (6 * 32 + 2 * 8 + 4 * 6));
    assert_eq!(cudnnDestroyRNNDataDescriptor(data), 0);
    assert_eq!(cudnnDestroyRNNDescriptor(d), 0);
    assert_eq!(cudnnDestroy(h), 0);
}

#[test]
fn heuristic_snapshot_and_workspace() {
    let mut handle = null_mut();
    assert_eq!(cudnnCreate(&mut handle), 0);
    let conv = create(1);
    set(conv, 100, 1, &[0]);
    set(conv, 101, 7, &[1]);
    for a in 102..=106 {
        set(conv, a, 3, &[1]);
    }
    assert_eq!(cudnnBackendFinalize(conv), 0);
    let op = create(10);
    set(op, 702, 15, &[conv as i64]);
    assert_eq!(cudnnBackendDestroyDescriptor(conv), 0);
    for (attr, dims) in [(703, [16, 4, 3]), (704, [2, 4, 7]), (705, [2, 16, 7])] {
        let t = create(17);
        set(t, 900, 3, &[4]);
        set(t, 901, 1, &[0]);
        set(t, 902, 3, &dims);
        set(t, 903, 3, &[dims[1] * dims[2], dims[2], 1]);
        set(t, 906, 3, &[attr as i64]);
        assert_eq!(cudnnBackendFinalize(t), 0);
        set(op, attr, 15, &[t as i64]);
        assert_eq!(cudnnBackendDestroyDescriptor(t), 0);
    }
    assert_eq!(cudnnBackendFinalize(op), 0);
    let graph = create(15);
    set(graph, 800, 0, &[handle as i64]);
    set(graph, 801, 15, &[op as i64]);
    assert_eq!(cudnnBackendFinalize(graph), 0);
    let heur = create(4);
    set(heur, 200, 8, &[0]);
    set(heur, 201, 15, &[graph as i64]);
    assert_eq!(cudnnBackendFinalize(heur), 0);
    let mut count = 0;
    assert_eq!(
        cudnnBackendGetAttribute(heur, 202, 15, 0, &mut count, null_mut()),
        0
    );
    assert_eq!(count, 1);
    let mut cfg = create(3);
    assert_eq!(
        cudnnBackendGetAttribute(
            heur,
            202,
            15,
            1,
            &mut count,
            std::ptr::from_mut(&mut cfg).cast()
        ),
        0
    );
    let plan = create(5);
    set(plan, 401, 15, &[cfg as i64]);
    for d in [cfg, heur, graph, op] {
        assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
    }
    assert_eq!(cudnnBackendFinalize(plan), 0);
    let mut bytes = 0i64;
    assert_eq!(
        cudnnBackendGetAttribute(
            plan,
            402,
            3,
            1,
            &mut count,
            std::ptr::from_mut(&mut bytes).cast()
        ),
        0
    );
    assert_eq!(bytes, 4 * 3 * 7 * 4);
    let pack = create(16);
    set(pack, 1000, 3, &[704, 705, 703]);
    set(pack, 1001, 6, &[16, 32, 48]);
    assert_eq!(cudnnBackendFinalize(pack), 0);
    assert_eq!(cudnnBackendExecute(handle, plan, pack), BAD);
    for d in [plan, pack] {
        assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
    }
    assert_eq!(cudnnDestroy(handle), 0);
}

#[cfg(unix)]
mod conv_gemm_tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn f32_to_f16(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7fffff;
        if exp == 0xff {
            return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = mant | 0x800000;
            let shift = (14 - e) as u32;
            let half = m >> shift;
            let rem = m & ((1u32 << shift) - 1);
            let mid = 1u32 << (shift - 1);
            let round = rem > mid || (rem == mid && (half & 1) != 0);
            return sign | (half + round as u32) as u16;
        }
        let half = mant >> 13;
        let rem = mant & 0x1fff;
        let round = rem > 0x1000 || (rem == 0x1000 && (half & 1) != 0);
        sign | (((e as u16) << 10) + half as u16 + round as u16)
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as i32;
        let mant = (h & 0x3ff) as u32;
        if exp == 0x1f {
            return f32::from_bits(sign | 0x7f800000 | (mant << 13));
        }
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
        }
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
    }

    fn f32_to_bf16(x: f32) -> u16 {
        let u = x.to_bits();
        if (u & 0x7fffffff) > 0x7f800000 {
            0x7fc0
        } else {
            (u.wrapping_add(32767).wrapping_add((u >> 16) & 1) >> 16) as u16
        }
    }

    fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    unsafe fn load(ptr: usize, idx: usize, ty: usize) -> f32 {
        match ty {
            0 => (ptr as *const f32).add(idx).read(),
            2 => f16_to_f32((ptr as *const u16).add(idx).read()),
            9 => bf16_to_f32((ptr as *const u16).add(idx).read()),
            _ => panic!("unexpected ty {ty}"),
        }
    }

    unsafe fn store(ptr: usize, idx: usize, ty: usize, val: f32) {
        match ty {
            0 => (ptr as *mut f32).add(idx).write(val),
            2 => (ptr as *mut u16).add(idx).write(f32_to_f16(val)),
            9 => (ptr as *mut u16).add(idx).write(f32_to_bf16(val)),
            _ => panic!("unexpected ty {ty}"),
        }
    }

    unsafe fn run_im2col(args: &[usize]) {
        let x = args[0];
        let col = args[1];
        let count = args[2];
        let ty = args[3];
        let last = args[4] != 0;
        let row0 = args[6];
        let rows = args[7];
        let c_dim = args[8];
        let (d, h, w) = (args[9] as i32, args[10] as i32, args[11] as i32);
        let (t_dim, r_dim, s_dim) = (args[12], args[13], args[14]);
        let (od, oh, ow) = (args[15], args[16], args[17]);
        let [xn, xc, xd, xh, xw] = [
            args[18] as i32,
            args[19] as i32,
            args[20] as i32,
            args[21] as i32,
            args[22] as i32,
        ];
        let [sd, sh, sw] = [args[23] as i32, args[24] as i32, args[25] as i32];
        let [dd, dh, dw] = [args[26] as i32, args[27] as i32, args[28] as i32];
        let [pd, ph, pw] = [args[29] as i32, args[30] as i32, args[31] as i32];
        let filter = t_dim * r_dim * s_dim;
        let spatial = od * oh * ow;
        for i in 0..count {
            let c = if last { i % c_dim } else { i / rows };
            let q = if last { i / c_dim } else { i % rows };
            let o = (row0 + q) % spatial;
            let base = ((row0 + q) / spatial) as i32 * xn + c as i32 * xc;
            let mut f = 0;
            let mut u = (o / (oh * ow)) as i32 * sd - pd;
            for _t in 0..t_dim {
                let mut v = ((o / ow) % oh) as i32 * sh - ph;
                for _r in 0..r_dim {
                    let mut j = (o % ow) as i32 * sw - pw;
                    for _s in 0..s_dim {
                        let inside = u >= 0 && u < d && v >= 0 && v < h && j >= 0 && j < w;
                        let z = if inside {
                            load(x, (base + u * xd + v * xh + j * xw) as usize, ty)
                        } else {
                            0.0
                        };
                        let dst = if last {
                            (q * filter + f) * c_dim + c
                        } else {
                            (c * filter + f) * rows + q
                        };
                        store(col, dst, ty, z);
                        j += dw;
                        f += 1;
                    }
                    v += dh;
                }
                u += dd;
            }
        }
    }

    unsafe fn run_conv_epilogue(args: &[usize]) {
        let [y, z, bias, count, ty, last, k_dim, spatial, relu, scale_bits, bs, bt] =
            args[..12].try_into().unwrap();
        let scale = f32::from_bits(scale_bits as u32);
        for i in 0..count {
            let k = if last != 0 {
                i % k_dim
            } else {
                (i / spatial) % k_dim
            };
            let mut sum = load(y, i, ty);
            if z != 0 && scale != 0.0 {
                sum += scale * load(z, i, ty);
            }
            if bias != 0 {
                sum += load(bias, k * bs, bt);
            }
            if relu != 0 && sum < 0.0 {
                sum = 0.0;
            }
            store(y, i, ty, sum);
        }
    }

    unsafe fn run_scalar_conv(args: &[usize]) {
        let [x, w, y, z, bias, count, ty, op, n_dim, c_dim, k_dim, g_dim] =
            args[..12].try_into().unwrap();
        assert_eq!(op, 0);
        let [d, h, w_in] = [args[12] as i32, args[13] as i32, args[14] as i32];
        let [t_dim, r_dim, s_dim] = [args[15], args[16], args[17]];
        let [od, oh, ow] = [args[18], args[19], args[20]];
        let [xn, xc, xd, xh, xw] = [args[21], args[22], args[23], args[24], args[25]];
        let [wk, wc, wt, wr, ws] = [args[26], args[27], args[28], args[29], args[30]];
        let [yn, yk, yd, yh, yw] = [args[31], args[32], args[33], args[34], args[35]];
        let [sd, sh, sw] = [args[36] as i32, args[37] as i32, args[38] as i32];
        let [dd, dh, dw] = [args[39] as i32, args[40] as i32, args[41] as i32];
        let [pd, ph, pw] = [args[42] as i32, args[43] as i32, args[44] as i32];
        let [relu, scale_bits, bs, bt] = [args[45], args[46], args[47], args[48]];
        let scale = f32::from_bits(scale_bits as u32);
        let _ = n_dim;
        let cg = c_dim / g_dim;
        let kg = k_dim / g_dim;
        let filter = t_dim * r_dim * s_dim;
        let spatial = od * oh * ow;
        for i in 0..count {
            let n = i / spatial / k_dim;
            let k = if yk == 1 {
                i % k_dim
            } else {
                (i / spatial) % k_dim
            };
            let o = if yk == 1 {
                (i / k_dim) % spatial
            } else {
                i % spatial
            };
            let a = o / (oh * ow);
            let b = (o / ow) % oh;
            let e = o % ow;
            let mut sum = 0.0f32;
            for f in 0..filter {
                let t = f / (r_dim * s_dim);
                let r = (f / s_dim) % r_dim;
                let s = f % s_dim;
                let u = a as i32 * sd + t as i32 * dd - pd;
                let v = b as i32 * sh + r as i32 * dh - ph;
                let j = e as i32 * sw + s as i32 * dw - pw;
                if u < 0 || u >= d || v < 0 || v >= h || j < 0 || j >= w_in {
                    continue;
                }
                let base = n * xn + (k / kg) * cg * xc + u as usize * xd + v as usize * xh + j as usize * xw;
                for c in 0..cg {
                    sum += load(x, base + c * xc, ty)
                        * load(w, k * wk + c * wc + t * wt + r * wr + s * ws, ty);
                }
            }
            let out = n * yn + k * yk + a * yd + b * yh + e * yw;
            if z != 0 && scale != 0.0 {
                sum += scale * load(z, out, ty);
            }
            if bias != 0 {
                sum += load(bias, k * bs, bt);
            }
            if relu != 0 && sum < 0.0 {
                sum = 0.0;
            }
            store(y, out, ty, sum);
        }
    }

    unsafe fn run_gemm(
        ty: usize,
        [ta, tb]: [bool; 2],
        [m, n, k]: [usize; 3],
        [a, b, c]: [usize; 3],
        [lda, ldb, ldc]: [usize; 3],
        beta: f32,
    ) {
        for j in 0..n {
            for i in 0..m {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let av = load(a, if ta { i * lda + p } else { p * lda + i }, ty);
                    let bv = load(b, if tb { p * ldb + j } else { j * ldb + p }, ty);
                    acc += av * bv;
                }
                let ci = j * ldc + i;
                if beta != 0.0 {
                    acc += beta * load(c, ci, ty);
                }
                store(c, ci, ty, acc);
            }
        }
    }

    unsafe fn run_im2col_tn(args: &[usize]) {
        let x = args[0];
        let col = args[1];
        let ty = args[2];
        let row0 = args[3];
        let rows = args[4];
        let c_dim = args[5];
        let (d, h, w) = (args[6] as i32, args[7] as i32, args[8] as i32);
        let (t_dim, r_dim, s_dim) = (args[9], args[10], args[11]);
        let (od, oh, ow) = (args[12], args[13], args[14]);
        let [xn, xc, xd, xh, xw] = [
            args[15] as i32,
            args[16] as i32,
            args[17] as i32,
            args[18] as i32,
            args[19] as i32,
        ];
        let [sd, sh, sw] = [args[20] as i32, args[21] as i32, args[22] as i32];
        let [dd, dh, dw] = [args[23] as i32, args[24] as i32, args[25] as i32];
        let [pd, ph, pw] = [args[26] as i32, args[27] as i32, args[28] as i32];
        let filter = t_dim * r_dim * s_dim;
        let r_k = c_dim * filter;
        let spatial = od * oh * ow;
        for q in 0..rows {
            let o = (row0 + q) % spatial;
            let n = (row0 + q) / spatial;
            let a = (o / (oh * ow)) as i32;
            let b = ((o / ow) % oh) as i32;
            let e = (o % ow) as i32;
            for c in 0..c_dim {
                let base = n as i32 * xn + c as i32 * xc;
                let mut f = 0;
                for t in 0..t_dim {
                    let u = a * sd + t as i32 * dd - pd;
                    for r in 0..r_dim {
                        let v = b * sh + r as i32 * dh - ph;
                        for s in 0..s_dim {
                            let j = e * sw + s as i32 * dw - pw;
                            let inside = u >= 0 && u < d && v >= 0 && v < h && j >= 0 && j < w;
                            let z = if inside {
                                load(x, (base + u * xd + v * xh + j * xw) as usize, ty)
                            } else {
                                0.0
                            };
                            store(col, q * r_k + c * filter + f, ty, z);
                            f += 1;
                        }
                    }
                }
            }
        }
    }

    unsafe fn run_mfma_igemm(ty: usize, args: &[usize]) {
        let [xp, wp, yp, zp, bp, n_dim, cg, kg, h, w_in, r_dim, s_dim, oh, ow, sh, sw, dh, dw, ph, pw, flags, scale_bits, bs] =
            args[..23].try_into().unwrap();
        let last = (flags & 1) != 0;
        let relu = (flags & 2) != 0;
        let bt = if (flags & 4) != 0 {
            0
        } else if (flags & 8) != 0 {
            9
        } else {
            2
        };
        let scale = f32::from_bits(scale_bits as u32);
        let [sh, sw, dh, dw, ph, pw] = [
            sh as i32, sw as i32, dh as i32, dw as i32, ph as i32, pw as i32,
        ];
        // Read explicit group count `G` passed as scalar #27 (`args[31]`).
        let groups = args[31].max(1);
        let c_tot = cg * groups;
        let k_tot = kg * groups;
        let hw = h * w_in;
        let sp = oh * ow;
        let crs = cg * r_dim * s_dim;
        for g in 0..groups {
            for n in 0..n_dim {
                for oy in 0..oh {
                    for ox in 0..ow {
                        for kl in 0..kg {
                            let k = g * kg + kl;
                            let mut acc = 0.0f32;
                            for r in 0..r_dim {
                                let ih = oy as i32 * sh - ph + r as i32 * dh;
                                if ih < 0 || ih >= h as i32 {
                                    continue;
                                }
                                for s in 0..s_dim {
                                    let iw = ox as i32 * sw - pw + s as i32 * dw;
                                    if iw < 0 || iw >= w_in as i32 {
                                        continue;
                                    }
                                    for c in 0..cg {
                                        let xi = if last {
                                            ((n * h + ih as usize) * w_in + iw as usize) * c_tot
                                                + g * cg
                                                + c
                                        } else {
                                            (n * c_tot + g * cg + c) * hw
                                                + ih as usize * w_in
                                                + iw as usize
                                        };
                                        let wi = if last {
                                            k * crs + (r * s_dim + s) * cg + c
                                        } else {
                                            (k * cg + c) * (r_dim * s_dim) + r * s_dim + s
                                        };
                                        acc += load(xp, xi, ty) * load(wp, wi, ty);
                                    }
                                }
                            }
                            let out = if last {
                                ((n * oh + oy) * ow + ox) * k_tot + k
                            } else {
                                (n * k_tot + k) * sp + oy * ow + ox
                            };
                            if zp != 0 && scale != 0.0 {
                                acc += scale * load(zp, out, ty);
                            }
                            if bp != 0 {
                                acc += load(bp, k * bs, bt);
                            }
                            if relu && acc < 0.0 {
                                acc = 0.0;
                            }
                            store(yp, out, ty, acc);
                        }
                    }
                }
            }
        }
    }

    thread_local! {
        static MFMA_GROUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
    }

    unsafe fn run_nhwc_igemm(ty: usize, args: &[usize]) {
        let [xp, wp, yp, zp, bp, n_dim, c_dim, k_dim, h, w_in, r_dim, s_dim, oh, ow, sh, sw, dh, dw, ph, pw, relu, scale_bits, bs, bt] =
            args[..24].try_into().unwrap();
        let scale = f32::from_bits(scale_bits as u32);
        let [sh, sw, dh, dw, ph, pw] = [
            sh as i32, sw as i32, dh as i32, dw as i32, ph as i32, pw as i32,
        ];
        let crs = c_dim * r_dim * s_dim;
        for n in 0..n_dim {
            for oy in 0..oh {
                for ox in 0..ow {
                    let m_idx = (n * oh + oy) * ow + ox;
                    for k in 0..k_dim {
                        let mut acc = 0.0f32;
                        for r in 0..r_dim {
                            let ih = oy as i32 * sh - ph + r as i32 * dh;
                            if ih < 0 || ih >= h as i32 {
                                continue;
                            }
                            for s in 0..s_dim {
                                let iw = ox as i32 * sw - pw + s as i32 * dw;
                                if iw < 0 || iw >= w_in as i32 {
                                    continue;
                                }
                                let xb = ((n * h + ih as usize) * w_in + iw as usize) * c_dim;
                                let wb = k * crs + (r * s_dim + s) * c_dim;
                                for c in 0..c_dim {
                                    acc += load(xp, xb + c, ty) * load(wp, wb + c, ty);
                                }
                            }
                        }
                        let out = m_idx * k_dim + k;
                        if zp != 0 && scale != 0.0 {
                            acc += scale * load(zp, out, ty);
                        }
                        if bp != 0 {
                            acc += load(bp, k * bs, bt);
                        }
                        if relu != 0 && acc < 0.0 {
                            acc = 0.0;
                        }
                        store(yp, out, ty, acc);
                    }
                }
            }
        }
    }

    unsafe fn run_nchw_direct_3x3(ty: usize, args: &[usize]) {
        let [xp, wp, yp, zp, bp, n_dim, c_dim, k_dim, groups, cg, kg, h, w_in, relu, scale_bits, bs, bt] =
            args[..17].try_into().unwrap();
        assert_eq!(cg, c_dim / groups);
        assert_eq!(kg, k_dim / groups);
        let scale = f32::from_bits(scale_bits as u32);
        let hw = h * w_in;
        for n in 0..n_dim {
            for g in 0..groups {
                for kl in 0..kg {
                    let k = g * kg + kl;
                    for oy in 0..h {
                        for ox in 0..w_in {
                            let mut acc = 0.0f32;
                            for c in 0..cg {
                                for r in 0..3usize {
                                    let ih = oy as i32 + r as i32 - 1;
                                    if ih < 0 || ih >= h as i32 {
                                        continue;
                                    }
                                    for s in 0..3usize {
                                        let iw = ox as i32 + s as i32 - 1;
                                        if iw < 0 || iw >= w_in as i32 {
                                            continue;
                                        }
                                        let xi = (n * c_dim + g * cg + c) * hw
                                            + ih as usize * w_in
                                            + iw as usize;
                                        let wi = (k * cg + c) * 9 + r * 3 + s;
                                        acc += load(xp, xi, ty) * load(wp, wi, ty);
                                    }
                                }
                            }
                            let out = (n * k_dim + k) * hw + oy * w_in + ox;
                            if zp != 0 && scale != 0.0 {
                                acc += scale * load(zp, out, ty);
                            }
                            if bp != 0 {
                                acc += load(bp, k * bs, bt);
                            }
                            if relu != 0 && acc < 0.0 {
                                acc = 0.0;
                            }
                            store(yp, out, ty, acc);
                        }
                    }
                }
            }
        }
    }

    #[derive(Default)]
    struct Trace {
        conv_launches: usize,
        mfma_launches: usize,
        mfma_names: Vec<&'static str>,
        igemm_launches: usize,
        direct3x3_launches: usize,
        direct3x3_names: Vec<&'static str>,
        im2col_launches: usize,
        im2col_tn_launches: usize,
        epilogue_launches: usize,
        epilogue_z_ptrs: Vec<usize>,
        gemm_calls: usize,
        gemm_trans: Vec<[bool; 2]>,
        gemm_betas: Vec<f32>,
    }

    fn install_cpu_mock() -> (conv::mock::Guard, Rc<RefCell<Trace>>) {
        let trace = Rc::new(RefCell::new(Trace::default()));
        let t1 = trace.clone();
        let t2 = trace.clone();
        let guard = conv::mock::install(
            Box::new(move |name, _stream, _count, args| {
                let mut tr = t1.borrow_mut();
                match name.to_bytes() {
                    b"convolution" => {
                        tr.conv_launches += 1;
                        unsafe { run_scalar_conv(args) };
                    }
                    b"amda_conv_igemm_f32_mfma" | b"amda_conv_nchw_direct_3x3_splitc_f32" => {
                        tr.mfma_launches += 1;
                        tr.mfma_names.push(name.to_str().unwrap());
                        unsafe { run_mfma_igemm(0, args) };
                    }
                    b"amda_conv_igemm_f16_mfma"
                    | b"amda_conv_igemm_f16_mfma_128x64"
                    | b"amda_conv_nchw_igemm_f16_128x32"
                    | b"amda_conv_nchw_igemm_f16_64x64" => {
                        tr.mfma_launches += 1;
                        tr.mfma_names.push(name.to_str().unwrap());
                        unsafe { run_mfma_igemm(2, args) };
                    }
                    b"amda_conv_igemm_bf16_mfma"
                    | b"amda_conv_igemm_bf16_mfma_128x64"
                    | b"amda_conv_nchw_igemm_bf16_128x32"
                    | b"amda_conv_nchw_igemm_bf16_64x64" => {
                        tr.mfma_launches += 1;
                        tr.mfma_names.push(name.to_str().unwrap());
                        unsafe { run_mfma_igemm(9, args) };
                    }
                    b"conv_nhwc_igemm_f32" => {
                        tr.igemm_launches += 1;
                        unsafe { run_nhwc_igemm(0, args) };
                    }
                    b"conv_nhwc_igemm_f16" => {
                        tr.igemm_launches += 1;
                        unsafe { run_nhwc_igemm(2, args) };
                    }
                    b"conv_nhwc_igemm_bf16" => {
                        tr.igemm_launches += 1;
                        unsafe { run_nhwc_igemm(9, args) };
                    }
                    b"conv_nchw_direct_3x3_kg4_f32" | b"conv_nchw_direct_3x3_f32" => {
                        tr.direct3x3_launches += 1;
                        tr.direct3x3_names.push(name.to_str().unwrap());
                        unsafe { run_nchw_direct_3x3(0, args) };
                    }
                    b"conv_nchw_direct_3x3_kg4_f16" | b"conv_nchw_direct_3x3_f16" => {
                        tr.direct3x3_launches += 1;
                        tr.direct3x3_names.push(name.to_str().unwrap());
                        unsafe { run_nchw_direct_3x3(2, args) };
                    }
                    b"conv_nchw_direct_3x3_kg4_bf16" | b"conv_nchw_direct_3x3_bf16" => {
                        tr.direct3x3_launches += 1;
                        tr.direct3x3_names.push(name.to_str().unwrap());
                        unsafe { run_nchw_direct_3x3(9, args) };
                    }
                    b"im2col" => {
                        tr.im2col_launches += 1;
                        unsafe { run_im2col(args) };
                    }
                    b"im2col_tn" => {
                        tr.im2col_tn_launches += 1;
                        unsafe { run_im2col_tn(args) };
                    }
                    b"conv_epilogue" => {
                        tr.epilogue_launches += 1;
                        tr.epilogue_z_ptrs.push(args[1]);
                        unsafe { run_conv_epilogue(args) };
                    }
                    other => panic!("unexpected kernel {:?}", String::from_utf8_lossy(other)),
                }
                Ok(())
            }),
            Box::new(move |ty, trans, mnk, ptrs, lds, beta| {
                let mut tr = t2.borrow_mut();
                tr.gemm_calls += 1;
                tr.gemm_trans.push(trans);
                tr.gemm_betas.push(beta);
                unsafe { run_gemm(ty, trans, mnk, ptrs, lds, beta) };
                Ok(())
            }),
        );
        (guard, trace)
    }

    fn make_strides(dims: &[i64], last: bool) -> Vec<i64> {
        let mut s = vec![0i64; dims.len()];
        let mut pitch = 1i64;
        let order: Vec<usize> = if last {
            std::iter::once(1)
                .chain((2..dims.len()).rev())
                .chain(std::iter::once(0))
                .collect()
        } else {
            (0..dims.len()).rev().collect()
        };
        for i in order {
            s[i] = pitch;
            pitch *= dims[i];
        }
        s
    }

    fn make_tensor(uid: i64, ty: i64, dims: &[i64], strides: &[i64], virtual_: bool) -> Ptr {
        let t = create(17);
        let align = if ty == 0 { 4 } else { 2 };
        set(t, 900, 3, &[align]);
        set(t, 901, 1, &[ty]);
        set(t, 902, 3, dims);
        set(t, 903, 3, strides);
        set(t, 906, 3, &[uid]);
        if virtual_ {
            let v = [1u8];
            assert_eq!(
                cudnnBackendSetAttribute(t, 907, 2, 1, v.as_ptr().cast()),
                0
            );
        }
        assert_eq!(cudnnBackendFinalize(t), 0);
        t
    }

    fn make_pw(mode: i64, alpha2: f32, x: Ptr, b: Option<Ptr>, y: Ptr) -> Ptr {
        let pw = create(0);
        set(pw, 0, 14, &[mode]);
        set(pw, 1, 1, &[0]);
        assert_eq!(cudnnBackendFinalize(pw), 0);
        let op = create(13);
        set(op, 750, 15, &[pw as i64]);
        set(op, 751, 15, &[x as i64]);
        if let Some(bt) = b {
            set(op, 752, 15, &[bt as i64]);
            let s = alpha2.to_bits() as i64;
            set(op, 755, 4, &[s]);
        }
        set(op, 753, 15, &[y as i64]);
        assert_eq!(cudnnBackendDestroyDescriptor(pw), 0);
        assert_eq!(cudnnBackendFinalize(op), 0);
        op
    }

    struct ConvSpec<'a> {
        ty: i64,
        last: bool,
        x_dims: &'a [i64],
        w_dims: &'a [i64],
        y_dims: &'a [i64],
        stride: [i64; 2],
        pad: [i64; 2],
        has_z: bool,
        z_scale: f32,
        bias_ty: Option<i64>,
        bias_stride: i64,
        relu: bool,
    }

    fn build_exec_plan(handle: Ptr, spec: &ConvSpec<'_>) -> (Ptr, i64, i64, Vec<Ptr>) {
        let mut to_destroy = Vec::new();
        let conv_d = create(1);
        set(conv_d, 100, 1, &[0]);
        set(conv_d, 101, 7, &[1]);
        set(conv_d, 102, 3, &[1, 1]);
        set(conv_d, 103, 3, &spec.stride);
        set(conv_d, 104, 3, &spec.pad);
        set(conv_d, 105, 3, &spec.pad);
        set(conv_d, 106, 3, &[2]);
        assert_eq!(cudnnBackendFinalize(conv_d), 0);
        to_destroy.push(conv_d);

        let x_s = make_strides(spec.x_dims, spec.last);
        let w_s = make_strides(spec.w_dims, spec.last);
        let y_s = make_strides(spec.y_dims, spec.last);
        let xt = make_tensor(1, spec.ty, spec.x_dims, &x_s, false);
        let wt = make_tensor(2, spec.ty, spec.w_dims, &w_s, false);
        let fused = spec.has_z || spec.bias_ty.is_some() || spec.relu;
        let mut yt = make_tensor(3, spec.ty, spec.y_dims, &y_s, fused);
        let mut out_uid = 3i64;
        to_destroy.extend([xt, wt, yt]);

        let conv_op = create(10);
        set(conv_op, 702, 15, &[conv_d as i64]);
        set(conv_op, 703, 15, &[wt as i64]);
        set(conv_op, 704, 15, &[xt as i64]);
        set(conv_op, 705, 15, &[yt as i64]);
        assert_eq!(cudnnBackendFinalize(conv_op), 0);
        to_destroy.push(conv_op);

        let mut ops = vec![conv_op];
        let mut next_uid = 10i64;
        if spec.has_z {
            let zt = make_tensor(4, spec.ty, spec.y_dims, &y_s, false);
            let remaining = spec.bias_ty.is_some() || spec.relu;
            let out = make_tensor(next_uid, spec.ty, spec.y_dims, &y_s, remaining);
            out_uid = next_uid;
            next_uid += 1;
            let pw = make_pw(0, spec.z_scale, yt, Some(zt), out);
            to_destroy.extend([zt, out, pw]);
            ops.push(pw);
            yt = out;
        }
        if let Some(bty) = spec.bias_ty {
            let bdims = [1i64, spec.w_dims[0], 1, 1];
            let bs = [spec.w_dims[0] * spec.bias_stride, spec.bias_stride, 1, 1];
            let bt = make_tensor(5, bty, &bdims, &bs, false);
            let out = make_tensor(next_uid, spec.ty, spec.y_dims, &y_s, spec.relu);
            out_uid = next_uid;
            next_uid += 1;
            let pw = make_pw(0, 1.0, yt, Some(bt), out);
            to_destroy.extend([bt, out, pw]);
            ops.push(pw);
            yt = out;
        }
        if spec.relu {
            let out = make_tensor(next_uid, spec.ty, spec.y_dims, &y_s, false);
            out_uid = next_uid;
            let pw = make_pw(100, 1.0, yt, None, out);
            to_destroy.extend([out, pw]);
            ops.push(pw);
        }

        let graph = create(15);
        set(graph, 800, 0, &[handle as i64]);
        let op_ids: Vec<i64> = ops.iter().map(|&p| p as i64).collect();
        set(graph, 801, 15, &op_ids);
        assert_eq!(cudnnBackendFinalize(graph), 0);
        let engine = create(2);
        set(engine, 1300, 15, &[graph as i64]);
        set(engine, 1301, 3, &[0]);
        assert_eq!(cudnnBackendFinalize(engine), 0);
        let cfg = create(3);
        set(cfg, 300, 15, &[engine as i64]);
        assert_eq!(cudnnBackendFinalize(cfg), 0);
        let plan = create(5);
        set(plan, 401, 15, &[cfg as i64]);
        assert_eq!(cudnnBackendFinalize(plan), 0);
        let mut count = 0i64;
        let mut workspace = 0i64;
        assert_eq!(
            cudnnBackendGetAttribute(
                plan,
                402,
                3,
                1,
                &mut count,
                std::ptr::from_mut(&mut workspace).cast()
            ),
            0
        );
        to_destroy.extend([graph, engine, cfg]);
        (plan, out_uid, workspace, to_destroy)
    }

    fn count_elems(dims: &[i64]) -> usize {
        dims.iter().map(|&d| d as usize).product()
    }

    fn fill_buf(buf: &mut [u64], count: usize, ty: i64, seed: u32) {
        let ptr = buf.as_mut_ptr() as usize;
        for i in 0..count {
            let v = (((i as u32).wrapping_mul(17).wrapping_add(seed) % 13) as i32 - 6) as f32
                * 0.125;
            unsafe { store(ptr, i, ty as usize, v) };
        }
    }

    fn assert_close(got: &[u64], want: &[u64], count: usize, ty: i64, label: &str) {
        let tol = match ty {
            0 => 1e-4,
            2 => 2e-2,
            9 => 5e-2,
            _ => unreachable!(),
        };
        for i in 0..count {
            let a = unsafe { load(got.as_ptr() as usize, i, ty as usize) };
            let b = unsafe { load(want.as_ptr() as usize, i, ty as usize) };
            let diff = (a - b).abs();
            let limit = tol * (1.0 + b.abs());
            assert!(
                diff <= limit,
                "{label} ty={ty} idx={i}: got={a} want={b} diff={diff} limit={limit}"
            );
        }
    }

    fn reference_conv(spec: &ConvSpec<'_>, x: &[u64], w: &[u64], z: &[u64], bias: &[u64]) -> Vec<u64> {
        let y_count = count_elems(spec.y_dims);
        let mut y_ref = vec![0u64; y_count.div_ceil(2).max(1)];
        let x_s = make_strides(spec.x_dims, spec.last);
        let w_s = make_strides(spec.w_dims, spec.last);
        let y_s = make_strides(spec.y_dims, spec.last);
        let groups = (spec.x_dims[1] / spec.w_dims[1]) as usize;
        let args = [
            x.as_ptr() as usize,
            w.as_ptr() as usize,
            y_ref.as_mut_ptr() as usize,
            if spec.has_z { z.as_ptr() as usize } else { 0 },
            if spec.bias_ty.is_some() {
                bias.as_ptr() as usize
            } else {
                0
            },
            y_count,
            spec.ty as usize,
            0,
            spec.x_dims[0] as usize,
            spec.x_dims[1] as usize,
            spec.w_dims[0] as usize,
            groups,
            1,
            spec.x_dims[2] as usize,
            spec.x_dims[3] as usize,
            1,
            spec.w_dims[2] as usize,
            spec.w_dims[3] as usize,
            1,
            spec.y_dims[2] as usize,
            spec.y_dims[3] as usize,
            x_s[0] as usize,
            x_s[1] as usize,
            0,
            x_s[2] as usize,
            x_s[3] as usize,
            w_s[0] as usize,
            w_s[1] as usize,
            0,
            w_s[2] as usize,
            w_s[3] as usize,
            y_s[0] as usize,
            y_s[1] as usize,
            0,
            y_s[2] as usize,
            y_s[3] as usize,
            1,
            spec.stride[0] as usize,
            spec.stride[1] as usize,
            1,
            1,
            1,
            0,
            spec.pad[0] as usize,
            spec.pad[1] as usize,
            spec.relu as usize,
            spec.z_scale.to_bits() as usize,
            spec.bias_stride as usize,
            spec.bias_ty.unwrap_or(0) as usize,
        ];
        unsafe { run_scalar_conv(&args) };
        y_ref
    }

    fn execute_and_check(
        spec: &ConvSpec<'_>,
        inplace_z: bool,
        max_rows: Option<usize>,
        label: &str,
    ) -> Trace {
        let mut handle = null_mut();
        assert_eq!(cudnnCreate(&mut handle), 0);
        let (plan, out_uid, workspace, to_destroy) = build_exec_plan(handle, spec);
        let elem_bytes = if spec.ty == 0 { 4 } else { 2 };
        let x_n = count_elems(spec.x_dims);
        let w_n = count_elems(spec.w_dims);
        let y_n = count_elems(spec.y_dims);
        let b_n = (spec.w_dims[0] * spec.bias_stride) as usize;
        let mut x = vec![0u64; (x_n * elem_bytes).div_ceil(8).max(1)];
        let mut w = vec![0u64; (w_n * elem_bytes).div_ceil(8).max(1)];
        let mut z = vec![0u64; (y_n * elem_bytes).div_ceil(8).max(1)];
        let mut y = vec![0u64; (y_n * elem_bytes).div_ceil(8).max(1)];
        let b_ty = spec.bias_ty.unwrap_or(0);
        let b_bytes = if b_ty == 0 { 4 } else { 2 };
        let mut bias = vec![0u64; (b_n.max(1) * b_bytes).div_ceil(8).max(1)];
        let mut work = vec![0u64; (workspace.max(8) as usize).div_ceil(8)];
        fill_buf(&mut x, x_n, spec.ty, 1);
        fill_buf(&mut w, w_n, spec.ty, 5);
        fill_buf(&mut z, y_n, spec.ty, 9);
        if inplace_z {
            y.copy_from_slice(&z);
        }
        if let Some(bt) = spec.bias_ty {
            let ptr = bias.as_mut_ptr() as usize;
            for k in 0..spec.w_dims[0] as usize {
                let v = ((k % 5) as i32 - 2) as f32 * 0.25;
                unsafe { store(ptr, k * spec.bias_stride as usize, bt as usize, v) };
            }
        }
        let y_ref = reference_conv(spec, &x, &w, &z, &bias);

        let mut uids = vec![1i64, 2, out_uid];
        let mut ptrs = vec![
            x.as_ptr() as i64,
            w.as_ptr() as i64,
            y.as_mut_ptr() as i64,
        ];
        if spec.has_z {
            uids.push(4);
            ptrs.push(if inplace_z {
                y.as_mut_ptr() as i64
            } else {
                z.as_ptr() as i64
            });
        }
        if spec.bias_ty.is_some() {
            uids.push(5);
            ptrs.push(bias.as_ptr() as i64);
        }
        let pack = create(16);
        set(pack, 1000, 3, &uids);
        set(pack, 1001, 6, &ptrs);
        if workspace > 0 {
            set(pack, 1003, 6, &[work.as_mut_ptr() as i64]);
        }
        assert_eq!(cudnnBackendFinalize(pack), 0);

        let (guard, trace) = install_cpu_mock();
        conv::mock::set_max_rows(max_rows);
        assert_eq!(cudnnBackendExecute(handle, plan, pack), 0, "{label}");
        drop(guard);

        assert_close(&y, &y_ref, y_n, spec.ty, label);
        for d in to_destroy.into_iter().chain([plan, pack]) {
            assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
        }
        assert_eq!(cudnnDestroy(handle), 0);
        let out = trace.borrow();
        Trace {
            conv_launches: out.conv_launches,
            mfma_launches: out.mfma_launches,
            mfma_names: out.mfma_names.clone(),
            igemm_launches: out.igemm_launches,
            direct3x3_launches: out.direct3x3_launches,
            direct3x3_names: out.direct3x3_names.clone(),
            im2col_launches: out.im2col_launches,
            im2col_tn_launches: out.im2col_tn_launches,
            epilogue_launches: out.epilogue_launches,
            epilogue_z_ptrs: out.epilogue_z_ptrs.clone(),
            gemm_calls: out.gemm_calls,
            gemm_trans: out.gemm_trans.clone(),
            gemm_betas: out.gemm_betas.clone(),
        }
    }

    #[test]
    fn fused_forward_conv_gemm_and_inplace_residual() {
        for ty in [0, 2, 9] {
            for last in [false, true] {
                let spec_bias = ConvSpec {
                    ty,
                    last,
                    x_dims: &[2, 4, 5, 4],
                    w_dims: &[16, 4, 3, 3],
                    y_dims: &[2, 16, 5, 4],
                    stride: [1, 1],
                    pad: [1, 1],
                    has_z: false,
                    z_scale: 1.0,
                    bias_ty: Some(0),
                    bias_stride: 2,
                    relu: false,
                };
                let tr = execute_and_check(&spec_bias, false, None, "conv+bias");
                if last {
                    // NHWC 3x3 with C=4 <= 32 (or FP32) routes to fused zero-workspace iGEMM.
                    assert_eq!(tr.igemm_launches, 1);
                    assert_eq!(tr.conv_launches, 0);
                    assert_eq!(tr.gemm_calls, 0);
                    assert_eq!(tr.epilogue_launches, 0);
                } else {
                    assert_eq!(tr.conv_launches, 0);
                    assert!(tr.gemm_calls > 0);
                    assert_eq!(tr.epilogue_launches, 1);
                }

                let spec_full = ConvSpec {
                    has_z: true,
                    z_scale: 0.75,
                    relu: true,
                    ..spec_bias
                };
                let tr = execute_and_check(&spec_full, false, None, "conv+z+bias+relu");
                if last {
                    assert_eq!(tr.igemm_launches, 1);
                    assert_eq!(tr.epilogue_launches, 0);
                } else {
                    assert_eq!(tr.conv_launches, 0);
                    assert!(tr.gemm_calls > 0);
                    assert_eq!(tr.epilogue_launches, 1);
                    assert_ne!(tr.epilogue_z_ptrs[0], 0);
                    assert!(tr.gemm_betas.iter().all(|&b| b == 0.0));
                }

                // In-place residual z == y with no bias/relu uses beta = scale (GEMM) or fused iGEMM.
                let spec_inplace = ConvSpec {
                    has_z: true,
                    z_scale: 0.5,
                    bias_ty: None,
                    relu: false,
                    ..spec_bias
                };
                let tr = execute_and_check(&spec_inplace, true, None, "conv+z inplace");
                if last {
                    assert_eq!(tr.igemm_launches, 1);
                    assert_eq!(tr.epilogue_launches, 0);
                } else {
                    assert_eq!(tr.conv_launches, 0);
                    assert!(tr.gemm_calls > 0);
                    assert_eq!(tr.epilogue_launches, 0);
                    assert!(tr.gemm_betas.iter().all(|&b| b == 0.5));
                }

                // In-place residual z == y WITH bias + relu.
                let tr = execute_and_check(&spec_full, true, None, "conv+z(inplace)+bias+relu");
                if last {
                    assert_eq!(tr.igemm_launches, 1);
                    assert_eq!(tr.epilogue_launches, 0);
                } else {
                    assert_eq!(tr.conv_launches, 0);
                    assert!(tr.gemm_calls > 0);
                    assert_eq!(tr.epilogue_launches, 1);
                    assert_eq!(tr.epilogue_z_ptrs[0], 0);
                    assert!(tr.gemm_betas.iter().all(|&b| b == 0.75));
                }
            }
        }
    }

    #[test]
    fn small_cout_large_r_and_batched_nhwc_multichunk() {
        for ty in [0, 2, 9] {
            // C_out = 3, C_in = 128, 3x3 (Issue #197): stays on scalar convolution so skinny GEMM
            // does not regress tiny-output NCHW convolutions.
            let spec_rgb = ConvSpec {
                ty,
                last: false,
                x_dims: &[1, 128, 4, 4],
                w_dims: &[3, 128, 3, 3],
                y_dims: &[1, 3, 4, 4],
                stride: [1, 1],
                pad: [1, 1],
                has_z: false,
                z_scale: 1.0,
                bias_ty: Some(ty),
                bias_stride: 1,
                relu: false,
            };
            let tr = execute_and_check(&spec_rgb, false, None, "small_cout_large_r");
            assert_eq!(tr.direct3x3_launches, 1);
            assert_eq!(tr.conv_launches, 0);
            assert_eq!(tr.gemm_calls, 0);

            // C_out = 8, C_in = 3, 7x7 -> r = 147 >= 64, cout = 8 >= 8 -> uses GEMM everywhere.
            let spec_3to8 = ConvSpec {
                x_dims: &[1, 3, 7, 7],
                w_dims: &[8, 3, 7, 7],
                y_dims: &[1, 8, 7, 7],
                pad: [3, 3],
                ..spec_rgb
            };
            let tr = execute_and_check(&spec_3to8, false, None, "cout8_large_r_gemm");
            assert_eq!(tr.conv_launches, 0);
            assert_eq!(tr.gemm_calls, 1);

            // C_out = 3, C_in = 4, 3x3 pad=1 -> routes to LDS-tiled direct 3x3.
            let spec_small = ConvSpec {
                x_dims: &[1, 4, 4, 4],
                w_dims: &[3, 4, 3, 3],
                y_dims: &[1, 3, 4, 4],
                ..spec_rgb
            };
            let tr = execute_and_check(&spec_small, false, None, "small_cout_small_r");
            assert_eq!(tr.direct3x3_launches, 1);
            assert_eq!(tr.conv_launches, 0);
            assert_eq!(tr.gemm_calls, 0);

            // Batched NHWC 3x3 with N = 3, m = 6 -> total = 18 rows; C=64 FP16/BF16 stays on
            // multi-chunk im2col+GEMM, while FP32 (or C<=32) routes to zero-workspace iGEMM.
            let spec_nhwc = ConvSpec {
                ty,
                last: true,
                x_dims: &[3, 64, 2, 3],
                w_dims: &[8, 64, 3, 3],
                y_dims: &[3, 8, 2, 3],
                stride: [1, 1],
                pad: [1, 1],
                has_z: true,
                z_scale: 0.25,
                bias_ty: Some(0),
                bias_stride: 1,
                relu: true,
            };
            let tr = execute_and_check(&spec_nhwc, false, Some(5), "batched_nhwc_multichunk");
            // Large-C (C=64 > 32) FP32/FP16/BF16 NHWC convs never regress onto scalar conv_nhwc_igemm.
            assert_eq!(tr.igemm_launches, 0);
            assert_eq!(tr.conv_launches, 0);
            assert_eq!(tr.gemm_calls, 4); // 5 + 5 + 5 + 3 = 18 rows in one batched pass.
            assert_eq!(tr.im2col_launches, 4);
            assert_eq!(tr.epilogue_launches, 1);
        }
    }

    #[test]
    fn grouped_nchw_conv_gemm_and_fallbacks() {
        for ty in [0, 2, 9] {
            // Grouped NCHW 3x3 (groups=2, cg=64, kg=64) with fused z + bias + relu -> batched im2col_tn + TN GEMM.
            let spec_g3 = ConvSpec {
                ty,
                last: false,
                x_dims: &[2, 128, 3, 3],
                w_dims: &[128, 64, 3, 3],
                y_dims: &[2, 128, 3, 3],
                stride: [1, 1],
                pad: [1, 1],
                has_z: true,
                z_scale: 0.5,
                bias_ty: Some(0),
                bias_stride: 1,
                relu: true,
            };
            let tr = execute_and_check(&spec_g3, false, None, "grouped_nchw_3x3");
            assert_eq!(tr.conv_launches, 0);
            assert_eq!(tr.gemm_calls, 4); // 2 images * 2 groups (mocked strided batched).
            assert_eq!(tr.im2col_launches, 0);
            assert_eq!(tr.im2col_tn_launches, 2); // 1 batched im2col_tn per group.
            assert!(tr.gemm_trans.iter().all(|&t| t == [true, false]));
            assert_eq!(tr.epilogue_launches, 1);

            // Grouped NCHW 1x1 direct with in-place z == y.
            let spec_g1 = ConvSpec {
                w_dims: &[128, 64, 1, 1],
                pad: [0, 0],
                bias_ty: None,
                relu: false,
                ..spec_g3
            };
            let tr = execute_and_check(&spec_g1, true, None, "grouped_nchw_1x1_inplace");
            assert_eq!(tr.conv_launches, 0);
            assert_eq!(tr.gemm_calls, 4);
            assert_eq!(tr.im2col_launches, 0);
            assert_eq!(tr.im2col_tn_launches, 0);
            assert!(tr.gemm_trans.iter().all(|&t| t == [false, false]));
            assert_eq!(tr.epilogue_launches, 0);
            assert!(tr.gemm_betas.iter().all(|&b| b == 0.5));

            // Grouped NCHW with cg=32, kg=32 (< 64, Issue #197/#204) routes to LDS-tiled direct 3x3.
            let spec_small_g = ConvSpec {
                x_dims: &[1, 64, 3, 3],
                w_dims: &[64, 32, 3, 3],
                y_dims: &[1, 64, 3, 3],
                ..spec_g3
            };
            let tr = execute_and_check(&spec_small_g, false, None, "grouped_nchw_small_cg");
            assert_eq!(tr.direct3x3_launches, 1);
            assert_eq!(tr.conv_launches, 0);
            assert_eq!(tr.gemm_calls, 0);

            // Grouped NHWC stays on scalar convolution.
            let spec_g_nhwc = ConvSpec {
                last: true,
                ..spec_g3
            };
            let tr = execute_and_check(&spec_g_nhwc, false, None, "grouped_nhwc_fallback");
            assert_eq!(tr.conv_launches, 1);
            assert_eq!(tr.gemm_calls, 0);
        }
    }

    #[test]
    fn alias_checks_allow_inplace_z_and_reject_bad_aliases() {
        let mut handle = null_mut();
        assert_eq!(cudnnCreate(&mut handle), 0);
        let spec = ConvSpec {
            ty: 0,
            last: false,
            x_dims: &[1, 4, 3, 3],
            w_dims: &[16, 4, 3, 3],
            y_dims: &[1, 16, 3, 3],
            stride: [1, 1],
            pad: [1, 1],
            has_z: true,
            z_scale: 0.5,
            bias_ty: Some(0),
            bias_stride: 1,
            relu: false,
        };
        let (plan, out_uid, workspace, to_destroy) = build_exec_plan(handle, &spec);
        assert!(workspace > 0);
        let mut x = vec![0u64; 64];
        let mut w = vec![0u64; 256];
        let mut y = vec![0u64; 128];
        let mut z = vec![0u64; 128];
        let mut bias = vec![0u64; 16];
        let mut work = vec![0u64; (workspace as usize).div_ceil(8)];

        let run_pack = |xp: i64, wp: i64, yp: i64, zp: i64, bp: i64, wk: i64| {
            let pack = create(16);
            set(pack, 1000, 3, &[1, 2, out_uid, 4, 5]);
            set(pack, 1001, 6, &[xp, wp, yp, zp, bp]);
            set(pack, 1003, 6, &[wk]);
            assert_eq!(cudnnBackendFinalize(pack), 0);
            let (_guard, _) = install_cpu_mock();
            let st = cudnnBackendExecute(handle, plan, pack);
            assert_eq!(cudnnBackendDestroyDescriptor(pack), 0);
            st
        };
        let (xp, wp, yp, zp, bp, wk) = (
            x.as_mut_ptr() as i64,
            w.as_mut_ptr() as i64,
            y.as_mut_ptr() as i64,
            z.as_mut_ptr() as i64,
            bias.as_mut_ptr() as i64,
            work.as_mut_ptr() as i64,
        );
        assert_eq!(run_pack(yp, wp, yp, zp, bp, wk), BAD);
        assert_eq!(run_pack(xp, yp, yp, zp, bp, wk), BAD);
        assert_eq!(run_pack(xp, wp, yp, zp, yp, wk), BAD);
        assert_eq!(run_pack(xp, wp, yp, wk, bp, wk), BAD);
        assert_eq!(run_pack(xp, wp, yp, zp, wk, wk), BAD);
        assert_eq!(run_pack(xp, wp, yp, yp, bp, wk), 0);

        for d in to_destroy.into_iter().chain([plan]) {
            assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
        }
        assert_eq!(cudnnDestroy(handle), 0);
    }

    #[test]
    fn nhwc_byte_budget_and_balanced_64_aligned_chunking() {
        let mut handle = null_mut();
        assert_eq!(cudnnCreate(&mut handle), 0);

        // Small-C (C <= 32) 7x7 NHWC (FP32 & FP16) routes to zero-workspace Implicit GEMM.
        for (ty, x_dims, w_dims, y_dims, pad) in [
            (0, [8, 3, 224, 224], [64, 3, 7, 7], [8, 64, 224, 224], [3, 3]),
            (2, [8, 3, 224, 224], [64, 3, 7, 7], [8, 64, 224, 224], [3, 3]),
        ] {
            let spec = ConvSpec {
                ty,
                last: true,
                x_dims: &x_dims,
                w_dims: &w_dims,
                y_dims: &y_dims,
                stride: [1, 1],
                pad,
                has_z: false,
                z_scale: 1.0,
                bias_ty: None,
                bias_stride: 1,
                relu: false,
            };
            let (plan, _, ws, to_destroy) = build_exec_plan(handle, &spec);
            assert_eq!(ws, 0, "expected zero workspace for iGEMM shape ty={ty} w={w_dims:?}");
            for d in to_destroy.into_iter().chain([plan]) {
                assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
            }
        }

        // Large-C (C=64 > 32) FP32 NHWC 3x3 falls through to im2col+GEMM instead of scalar iGEMM.
        let spec_f32_c64 = ConvSpec {
            ty: 0,
            last: true,
            x_dims: &[8, 64, 56, 56],
            w_dims: &[64, 64, 3, 3],
            y_dims: &[8, 64, 56, 56],
            stride: [1, 1],
            pad: [1, 1],
            has_z: false,
            z_scale: 1.0,
            bias_ty: None,
            bias_stride: 1,
            relu: false,
        };
        let (plan, _, ws_f32_c64, to_destroy) = build_exec_plan(handle, &spec_f32_c64);
        assert!(ws_f32_c64 > 0, "expected large-C FP32 NHWC to use im2col+GEMM");
        for d in to_destroy.into_iter().chain([plan]) {
            assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
        }

        // FP16 C=64 3x3 NHWC fits all 25,088 rows in one im2col+GEMM chunk (27.6 MiB <= 48 MiB).
        let spec_f16_single = ConvSpec {
            ty: 2,
            last: true,
            x_dims: &[8, 64, 56, 56],
            w_dims: &[64, 64, 3, 3],
            y_dims: &[8, 64, 56, 56],
            stride: [1, 1],
            pad: [1, 1],
            has_z: false,
            z_scale: 1.0,
            bias_ty: None,
            bias_stride: 1,
            relu: false,
        };
        let (plan, _, ws_single, to_destroy) = build_exec_plan(handle, &spec_f16_single);
        assert_eq!(ws_single, 25_088 * 576 * 2);
        for d in to_destroy.into_iter().chain([plan]) {
            assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
        }

        // FP16 C=128 3x3 NHWC (55.1 MiB > 48 MiB) splits into 2 balanced 64-aligned chunks of 12,544 rows.
        let spec_f16_split = ConvSpec {
            x_dims: &[8, 128, 56, 56],
            w_dims: &[64, 128, 3, 3],
            ..spec_f16_single
        };
        let (plan, _, ws_split, to_destroy) = build_exec_plan(handle, &spec_f16_split);
        assert_eq!(ws_split, 12_544 * 1152 * 2);
        for d in to_destroy.into_iter().chain([plan]) {
            assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
        }

        assert_eq!(cudnnDestroy(handle), 0);
    }

    #[test]
    fn issue204_igemm_and_direct_3x3_accuracy_and_zero_workspace() {
        for ty in [0, 2, 9] {
            // NHWC iGEMM with odd spatial dims, stride=2, pad=1, fused z + bias + relu.
            let spec_igemm = ConvSpec {
                ty,
                last: true,
                x_dims: &[2, 5, 7, 9],
                w_dims: &[11, 5, 3, 3],
                y_dims: &[2, 11, 4, 5],
                stride: [2, 2],
                pad: [1, 1],
                has_z: true,
                z_scale: 0.5,
                bias_ty: Some(0),
                bias_stride: 2,
                relu: true,
            };
            let tr = execute_and_check(&spec_igemm, false, None, "issue204_igemm_odd");
            assert_eq!(tr.igemm_launches, 1);
            assert_eq!(tr.gemm_calls, 0);
            assert_eq!(tr.epilogue_launches, 0);

            // Grouped NCHW 3x3 with odd H/W, g=2, cg=3, kg=5, fused in-place z + bias + relu.
            let spec_d3x3 = ConvSpec {
                ty,
                last: false,
                x_dims: &[2, 6, 17, 19],
                w_dims: &[10, 3, 3, 3],
                y_dims: &[2, 10, 17, 19],
                stride: [1, 1],
                pad: [1, 1],
                has_z: true,
                z_scale: 0.25,
                bias_ty: Some(ty),
                bias_stride: 1,
                relu: true,
            };
            let tr = execute_and_check(&spec_d3x3, true, None, "issue204_d3x3_grouped");
            assert_eq!(tr.direct3x3_launches, 1);
            assert_eq!(tr.conv_launches, 0);
            assert_eq!(tr.gemm_calls, 0);
            assert_eq!(tr.epilogue_launches, 0);
        }
    }

    #[test]
    fn magic_div_exact_for_common_and_edge_divisors() {
        for d in [1usize, 2, 3, 4, 5, 7, 8, 9, 16, 17, 32, 64, 128, 320, 640, 1280, 65535] {
            let (mul, shift) = conv::magic_div_u32(d);
            for x in [0usize, 1, d - 1, d, d + 1, d * 7 - 1, d * 7, 123_456, i32::MAX as usize] {
                let got = if mul == 0 {
                    x
                } else {
                    ((x as u64 * mul as u64) >> (32 + shift)) as usize
                };
                assert_eq!(got, x / d, "magic_div({x}, {d})");
            }
        }
    }

    #[test]
    fn cdna34_mfma_igemm_routing_and_direct_kg4_retention() {
        let execute_mfma = |spec: &ConvSpec<'_>, groups: usize, expect_zero_ws: bool, label: &str| -> Trace {
            let mut handle = null_mut();
            assert_eq!(cudnnCreate(&mut handle), 0);
            let (guard, trace) = install_cpu_mock();
            conv::mock::set_mfma_available(true);
            conv::mock::set_high_cu(true);
            MFMA_GROUPS.with(|g| g.set(groups));
            let (plan, out_uid, workspace, to_destroy) = build_exec_plan(handle, spec);
            if expect_zero_ws {
                assert_eq!(workspace, 0, "{label}: expected zero workspace");
            } else {
                assert!(workspace > 0, "{label}: expected im2col workspace");
            }
            let mut work = vec![0u64; (workspace.max(8) as usize).div_ceil(8)];
            let elem_bytes = if spec.ty == 0 { 4 } else { 2 };
            let x_n = count_elems(spec.x_dims);
            let w_n = count_elems(spec.w_dims);
            let y_n = count_elems(spec.y_dims);
            let b_n = (spec.w_dims[0] * spec.bias_stride) as usize;
            let mut x = vec![0u64; (x_n * elem_bytes).div_ceil(8).max(1)];
            let mut w = vec![0u64; (w_n * elem_bytes).div_ceil(8).max(1)];
            let mut z = vec![0u64; (y_n * elem_bytes).div_ceil(8).max(1)];
            let mut y = vec![0u64; (y_n * elem_bytes).div_ceil(8).max(1)];
            let b_ty = spec.bias_ty.unwrap_or(0);
            let b_bytes = if b_ty == 0 { 4 } else { 2 };
            let mut bias = vec![0u64; (b_n.max(1) * b_bytes).div_ceil(8).max(1)];
            fill_buf(&mut x, x_n, spec.ty, 3);
            fill_buf(&mut w, w_n, spec.ty, 7);
            fill_buf(&mut z, y_n, spec.ty, 11);
            if let Some(bt) = spec.bias_ty {
                let ptr = bias.as_mut_ptr() as usize;
                for k in 0..spec.w_dims[0] as usize {
                    let v = ((k % 5) as i32 - 2) as f32 * 0.25;
                    unsafe { store(ptr, k * spec.bias_stride as usize, bt as usize, v) };
                }
            }
            let y_ref = reference_conv(spec, &x, &w, &z, &bias);
            let mut uids = vec![1i64, 2, out_uid];
            let mut ptrs = vec![x.as_ptr() as i64, w.as_ptr() as i64, y.as_mut_ptr() as i64];
            if spec.has_z {
                uids.push(4);
                ptrs.push(z.as_ptr() as i64);
            }
            if spec.bias_ty.is_some() {
                uids.push(5);
                ptrs.push(bias.as_ptr() as i64);
            }
            let pack = create(16);
            set(pack, 1000, 3, &uids);
            set(pack, 1001, 6, &ptrs);
            if workspace > 0 {
                set(pack, 1003, 6, &[work.as_mut_ptr() as i64]);
            }
            assert_eq!(cudnnBackendFinalize(pack), 0);
            assert_eq!(cudnnBackendExecute(handle, plan, pack), 0, "{label}");
            drop(guard);
            MFMA_GROUPS.with(|g| g.set(1));
            assert_close(&y, &y_ref, y_n, spec.ty, label);
            for d in to_destroy.into_iter().chain([plan, pack]) {
                assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
            }
            assert_eq!(cudnnDestroy(handle), 0);
            let out = trace.borrow();
            Trace {
                conv_launches: out.conv_launches,
                mfma_launches: out.mfma_launches,
                mfma_names: out.mfma_names.clone(),
                igemm_launches: out.igemm_launches,
                direct3x3_launches: out.direct3x3_launches,
                direct3x3_names: out.direct3x3_names.clone(),
                im2col_launches: out.im2col_launches,
                im2col_tn_launches: out.im2col_tn_launches,
                epilogue_launches: out.epilogue_launches,
                epilogue_z_ptrs: out.epilogue_z_ptrs.clone(),
                gemm_calls: out.gemm_calls,
                gemm_trans: out.gemm_trans.clone(),
                gemm_betas: out.gemm_betas.clone(),
            }
        };

        // i197_3to64_7x7_nhwc_{f32,f16} -> MFMA iGEMM
        for ty in [0, 2] {
            let tr = execute_mfma(
                &ConvSpec {
                    ty,
                    last: true,
                    x_dims: &[1, 3, 12, 12],
                    w_dims: &[64, 3, 7, 7],
                    y_dims: &[1, 64, 12, 12],
                    stride: [1, 1],
                    pad: [3, 3],
                    has_z: false,
                    z_scale: 1.0,
                    bias_ty: None,
                    bias_stride: 1,
                    relu: false,
                },
                1,
                true,
                "i197_3to64_7x7_nhwc",
            );
            assert_eq!(tr.mfma_launches, 1);
            assert_eq!(tr.igemm_launches, 0);
        }

        // i197_256g8_3x3_nchw_{f32,f16} (small downscaled H=W=4 for fast CPU mock) -> MFMA iGEMM
        for ty in [0, 2] {
            let tr = execute_mfma(
                &ConvSpec {
                    ty,
                    last: false,
                    x_dims: &[1, 256, 4, 4],
                    w_dims: &[256, 32, 3, 3],
                    y_dims: &[1, 256, 4, 4],
                    stride: [1, 1],
                    pad: [1, 1],
                    has_z: false,
                    z_scale: 1.0,
                    bias_ty: None,
                    bias_stride: 1,
                    relu: false,
                },
                8,
                true,
                "i197_256g8_3x3_nchw",
            );
            assert_eq!(tr.mfma_launches, 1);
            assert_eq!(tr.direct3x3_launches, 0);
            if ty == 2 {
                assert_eq!(tr.mfma_names, vec!["amda_conv_nchw_igemm_f16_128x32"]);
            }
        }

        // i197_128to4_3x3_nchw_f32 (downscaled H=W=8) -> zero-workspace Split-C direct conv
        let tr = execute_mfma(
            &ConvSpec {
                ty: 0,
                last: false,
                x_dims: &[1, 128, 8, 8],
                w_dims: &[4, 128, 3, 3],
                y_dims: &[1, 4, 8, 8],
                stride: [1, 1],
                pad: [1, 1],
                has_z: false,
                z_scale: 1.0,
                bias_ty: None,
                bias_stride: 1,
                relu: false,
            },
            1,
            true,
            "i197_128to4_3x3_nchw_f32",
        );
        assert_eq!(tr.mfma_launches, 1);
        assert_eq!(tr.mfma_names, vec!["amda_conv_nchw_direct_3x3_splitc_f32"]);

        // conv3x3_grp4_nchw_f16 -> MFMA iGEMM
        let tr = execute_mfma(
            &ConvSpec {
                ty: 2,
                last: false,
                x_dims: &[1, 64, 5, 5],
                w_dims: &[64, 16, 3, 3],
                y_dims: &[1, 64, 5, 5],
                stride: [1, 1],
                pad: [1, 1],
                has_z: false,
                z_scale: 1.0,
                bias_ty: None,
                bias_stride: 1,
                relu: false,
            },
            4,
            true,
            "conv3x3_grp4_nchw_f16",
        );
        assert_eq!(tr.mfma_launches, 1);

        // conv3x3_fused_add_relu_f16 -> MFMA iGEMM with fused z + bias + relu
        let tr = execute_mfma(
            &ConvSpec {
                ty: 2,
                last: false,
                x_dims: &[1, 32, 5, 5],
                w_dims: &[32, 32, 3, 3],
                y_dims: &[1, 32, 5, 5],
                stride: [1, 1],
                pad: [1, 1],
                has_z: true,
                z_scale: 0.75,
                bias_ty: Some(0),
                bias_stride: 1,
                relu: true,
            },
            1,
            true,
            "conv3x3_fused_add_relu_f16",
        );
        assert_eq!(tr.mfma_launches, 1);
        assert_eq!(tr.epilogue_launches, 0);

        // conv3x3_fused_add_relu_f16 (groups=1, cg=64, fused epilogue) -> im2col_tn + cublas + vec4 epilogue
        let tr = execute_mfma(
            &ConvSpec {
                ty: 2,
                last: false,
                x_dims: &[1, 64, 3, 3],
                w_dims: &[64, 64, 3, 3],
                y_dims: &[1, 64, 3, 3],
                stride: [1, 1],
                pad: [1, 1],
                has_z: true,
                z_scale: 0.75,
                bias_ty: Some(0),
                bias_stride: 1,
                relu: true,
            },
            1,
            false,
            "conv3x3_fused_add_relu_cg64_f16",
        );
        assert_eq!(tr.mfma_launches, 0);
        assert_eq!(tr.epilogue_launches, 1);

        // small-C (cg=16, groups=1) with real UNet K values stays on MFMA iGEMM
        for k in [320i64, 640, 1280] {
            let tr = execute_mfma(
                &ConvSpec {
                    ty: 2,
                    last: false,
                    x_dims: &[1, 16, 3, 3],
                    w_dims: &[k, 16, 3, 3],
                    y_dims: &[1, k, 3, 3],
                    stride: [1, 1],
                    pad: [1, 1],
                    has_z: false,
                    z_scale: 1.0,
                    bias_ty: None,
                    bias_stride: 1,
                    relu: false,
                },
                1,
                true,
                "small_c_high_k_nchw_f16",
            );
            assert_eq!(tr.mfma_launches, 1);
            assert_eq!(tr.im2col_tn_launches, 0);
        }

        // Unfused large-C (groups=1, cg >= 64) shapes must route to im2col + cublas GEMM
        for (label, c, k) in [
            ("conv3x3_nchw_f16_64", 64i64, 64i64),
            ("unet_320_nchw_f16", 320, 320),
        ] {
            let tr = execute_mfma(
                &ConvSpec {
                    ty: 2,
                    last: false,
                    x_dims: &[1, c, 3, 3],
                    w_dims: &[k, c, 3, 3],
                    y_dims: &[1, k, 3, 3],
                    stride: [1, 1],
                    pad: [1, 1],
                    has_z: false,
                    z_scale: 1.0,
                    bias_ty: None,
                    bias_stride: 1,
                    relu: false,
                },
                1,
                false,
                label,
            );
            assert_eq!(tr.mfma_launches, 0, "{label} should bypass MFMA iGEMM");
        }

        // High-CU (>=128 CUs, 256 MiB LLC, e.g. MI300X): thin-K f32 with large reduction
        // width `r >= 64` (e.g. i197_128to4_3x3_nchw_f32, r = 1152) routes to batched
        // `im2col_tn + cublas` TN FP32 MFMA Split-K instead of 64-thread scalar direct 3x3!
        let tr = execute_mfma(
            &ConvSpec {
                ty: 0,
                last: false,
                x_dims: &[2, 128, 4, 4],
                w_dims: &[4, 128, 3, 3],
                y_dims: &[2, 4, 4, 4],
                stride: [1, 1],
                pad: [1, 1],
                has_z: false,
                z_scale: 1.0,
                bias_ty: None,
                bias_stride: 1,
                relu: false,
            },
            1,
            true,
            "i197_128to4_3x3_nchw_f32_high_cu_splitc",
        );
        assert_eq!(tr.mfma_launches, 1);
        assert_eq!(tr.mfma_names, vec!["amda_conv_nchw_direct_3x3_splitc_f32"]);
        assert_eq!(tr.direct3x3_launches, 0);
        assert_eq!(tr.gemm_calls, 0);

        // Small-r thin-K f32 (`r = 27 < 64`) stays on zero-workspace conv_nchw_direct_3x3_kg4_f32
        // even on high-CU GPUs (and on <128-CU GPUs like RX 6800 XT all w.dim[0] < 16 stay direct).
        let tr = execute_mfma(
            &ConvSpec {
                ty: 0,
                last: false,
                x_dims: &[1, 3, 4, 4],
                w_dims: &[4, 3, 3, 3],
                y_dims: &[1, 4, 4, 4],
                stride: [1, 1],
                pad: [1, 1],
                has_z: false,
                z_scale: 1.0,
                bias_ty: None,
                bias_stride: 1,
                relu: false,
            },
            1,
            true,
            "thin_k_small_r_direct_3x3_kg4_f32",
        );
        assert_eq!(tr.mfma_launches, 0);
        assert_eq!(tr.direct3x3_launches, 1);
        assert_eq!(tr.direct3x3_names[0], "conv_nchw_direct_3x3_kg4_f32");

        // Low-CU (<128 CUs, e.g. RX 6800 XT gfx1030): even large-r `w.dim[0] < 16` stays on
        // zero-workspace `conv_nchw_direct_3x3_kg4_f32` to prevent Infinity Cache workspace spill.
        {
            let mut handle = null_mut();
            assert_eq!(cudnnCreate(&mut handle), 0);
            let (_guard, trace) = install_cpu_mock();
            conv::mock::set_mfma_available(false);
            conv::mock::set_high_cu(false);
            MFMA_GROUPS.with(|g| g.set(1));
            let spec = ConvSpec {
                ty: 0,
                last: false,
                x_dims: &[2, 128, 4, 4],
                w_dims: &[4, 128, 3, 3],
                y_dims: &[2, 4, 4, 4],
                stride: [1, 1],
                pad: [1, 1],
                has_z: false,
                z_scale: 1.0,
                bias_ty: None,
                bias_stride: 1,
                relu: false,
            };
            let (_plan, _out_uid, workspace, to_destroy) = build_exec_plan(handle, &spec);
            assert_eq!(workspace, 0, "gfx1030 low-CU i197_128to4 must stay zero-workspace");
            let _ = trace;
            for d in to_destroy {
                assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
            }
            assert_eq!(cudnnDestroy(handle), 0);
        }
    }
}
