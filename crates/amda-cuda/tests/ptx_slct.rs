//! PTX `slct`, checked against a CPU reference.

use amda_cuda::{
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamSynchronize, cudaSetDevice,
    CUdeviceptr, CUfunction, CUmodule, CUresult, CudaErrorT,
};
use core::ffi::c_void;

const DTYPES: [(&str, char); 8] = [
    ("b32", 'r'),
    ("u32", 'r'),
    ("s32", 'r'),
    ("f32", 'f'),
    ("b64", 'd'),
    ("u64", 'd'),
    ("s64", 'd'),
    ("f64", 'g'),
];
const SELECTORS: [&str; 3] = ["s32", "f32", "ftz"];

/// `out[tid][i] = slct(a, b, c[tid])` for every selector and data type.
fn ptx() -> String {
    let mut src = String::from(
        r#".version 7.8
.target sm_80
.address_size 64
.visible .entry k(.param .u64 pin, .param .u64 pout)
{
    .reg .b32 %r<4>;
    .reg .f32 %f<6>;
    .reg .b64 %d<10>;
    .reg .f64 %g<6>;
    ld.param.u64 %d5, [pin];
    ld.param.u64 %d6, [pout];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %d7, %r1, 4;
    add.s64 %d5, %d5, %d7;
    mul.wide.u32 %d8, %r1, 192;
    add.s64 %d6, %d6, %d8;
    ld.global.u32 %r2, [%d5];
    ld.global.f32 %f5, [%d5];
    mov.b32 %r0, 0x7f800001;
    mov.b32 %r3, 0x80000001;
    mov.b32 %f1, %r0;
    mov.b32 %f2, %r3;
    mov.b64 %d1, 0x7ff0000000000001;
    mov.b64 %d2, 0x8000000000000001;
    mov.b64 %g1, %d1;
    mov.b64 %g2, %d2;
"#,
    );
    for (s, sel) in SELECTORS.iter().enumerate() {
        for (d, (dtype, class)) in DTYPES.iter().enumerate() {
            let (dst, a, b) = match class {
                'r' => ("%r3", "%r0", "%r3"),
                'f' => ("%f3", "%f1", "%f2"),
                'd' => ("%d3", "%d1", "%d2"),
                _ => ("%g3", "%g1", "%g2"),
            };
            // Keep the inputs alive: `%r3` doubles as `b` and is restored after the store.
            let c = if *sel == "s32" { "%r2" } else { "%f5" };
            let op = if *sel == "ftz" {
                format!("slct.ftz.{dtype}.f32")
            } else {
                format!("slct.{dtype}.{sel}")
            };
            let width = if dst.starts_with("%r") || dst.starts_with("%f") {
                32
            } else {
                64
            };
            src += &format!(
                "    {op} {dst}, {a}, {b}, {c};\n    st.global.b{width} [%d6+{}], {dst};\n    mov.b32 %r3, 0x80000001;\n",
                8 * (s * DTYPES.len() + d)
            );
        }
    }
    src.push_str("    ret;\n}\n\0");
    src
}

fn takes_a(sel: &str, c: u32) -> bool {
    let f = f32::from_bits(c);
    match sel {
        "s32" => c as i32 >= 0,
        "ftz" => f >= 0.0 || f.is_subnormal(),
        _ => f >= 0.0,
    }
}

#[test]
fn slct_matches_the_ptx_isa() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let src = ptx();
    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, src.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut func, module, c"k".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    // Zeros, ones, subnormals, the smallest normals, infinities, NaNs, integer limits.
    let input = [
        0u32,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x0000_0001,
        0x8000_0001,
        0x807f_ffff,
        0x8080_0000,
        0x0080_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_0000,
        0x7fff_ffff,
        0xffff_ffff,
        1,
    ];
    let slots = SELECTORS.len() * DTYPES.len();
    let mut out = vec![0u64; input.len() * slots];
    let (in_bytes, out_bytes) = (input.len() * 4, out.len() * 8);
    let (mut din, mut dout): (CUdeviceptr, CUdeviceptr) = (0, 0);
    assert_eq!(cuMemAlloc_v2(&mut din, in_bytes), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut dout, out_bytes), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemcpyHtoD_v2(din, input.as_ptr() as *const c_void, in_bytes),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyHtoD_v2(dout, out.as_ptr() as *const c_void, out_bytes),
        CUresult::CUDA_SUCCESS
    );
    let mut params = [
        (&mut din as *mut CUdeviceptr).cast::<c_void>(),
        (&mut dout as *mut CUdeviceptr).cast::<c_void>(),
    ];
    assert_eq!(
        cuLaunchKernel(
            func,
            1,
            1,
            1,
            input.len() as u32,
            1,
            1,
            0,
            core::ptr::null_mut(),
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuStreamSynchronize(core::ptr::null_mut()),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, dout, out_bytes),
        CUresult::CUDA_SUCCESS
    );
    for (&c, row) in input.iter().zip(out.chunks_exact(slots)) {
        for (s, sel) in SELECTORS.iter().enumerate() {
            for (d, (dtype, class)) in DTYPES.iter().enumerate() {
                let want = match (takes_a(sel, c), class) {
                    (true, 'r' | 'f') => 0x7f80_0001,
                    (false, 'r' | 'f') => 0x8000_0001,
                    (true, _) => 0x7ff0_0000_0000_0001,
                    (false, _) => 0x8000_0000_0000_0001,
                };
                let got = row[s * DTYPES.len() + d];
                assert_eq!(got, want, "slct.{dtype} selector {sel} c={c:#010x}");
            }
        }
    }

    assert_eq!(cuMemFree_v2(din), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(dout), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}
