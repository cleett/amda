//! PTX scalar video instructions `v{add,sub,absdiff,min,max}`, checked against a CPU reference.

use amda_cuda::{
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamSynchronize, cudaSetDevice,
    CUdeviceptr, CUfunction, CUmodule, CUresult, CudaErrorT,
};
use core::ffi::c_void;

const OPS: [&str; 5] = ["vadd", "vsub", "vabsdiff", "vmin", "vmax"];
const SELECTORS: [&str; 7] = ["", ".b0", ".b1", ".b2", ".b3", ".h0", ".h1"];
/// Secondary operations, then destination selectors.
const TAILS: [&str; 10] = [
    "", ".add", ".min", ".max", ".b0", ".b1", ".b2", ".b3", ".h0", ".h1",
];

struct Variant {
    op: &'static str,
    /// Signedness of `d`, `a`, `b`.
    signed: [bool; 3],
    sat: bool,
    tail: &'static str,
    asel: &'static str,
    bsel: &'static str,
}

impl Variant {
    fn merges(&self) -> bool {
        self.tail.starts_with(".b") || self.tail.starts_with(".h")
    }

    fn ptx(&self) -> String {
        let ty = self.signed.map(|s| if s { "s32" } else { "u32" }).join(".");
        let sat = if self.sat { ".sat" } else { "" };
        let (secop, dsel) = if self.merges() {
            ("", self.tail)
        } else {
            (self.tail, "")
        };
        let c = if self.tail.is_empty() { "" } else { ", %r4" };
        format!(
            "{}.{ty}{sat}{secop} %r5{dsel}, %r2{}, %r3{}{c};",
            self.op, self.asel, self.bsel
        )
    }

    fn reference(&self, a: u32, b: u32, c: u32) -> u32 {
        let extend = |v: u32, signed: bool| {
            if signed {
                i64::from(v as i32)
            } else {
                i64::from(v)
            }
        };
        let select = |v: u32, signed: bool, sel: &str| {
            let (pos, bits) = part(sel);
            let top = v << (32 - pos - bits);
            if signed {
                i64::from(top as i32 >> (32 - bits))
            } else {
                i64::from(top >> (32 - bits))
            }
        };
        let (x, y) = (
            select(a, self.signed[1], self.asel),
            select(b, self.signed[2], self.bsel),
        );
        let mut t = match self.op {
            "vadd" => x + y,
            "vsub" => x - y,
            "vabsdiff" => (x - y).abs(),
            "vmin" => x.min(y),
            "vmax" => x.max(y),
            _ => unreachable!(),
        };
        let (pos, bits) = part(if self.merges() { self.tail } else { "" });
        if self.sat {
            t = if self.signed[0] {
                t.clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
            } else {
                t.clamp(0, (1 << bits) - 1)
            };
        }
        let wide_c = extend(c, self.signed[0]);
        match self.tail {
            "" => t as u32,
            ".add" => (t + wide_c) as u32,
            ".min" => t.min(wide_c) as u32,
            ".max" => t.max(wide_c) as u32,
            _ => {
                let mask = ((1u32 << bits) - 1) << pos;
                (((t as u32) << pos) & mask) | (c & !mask)
            }
        }
    }
}

/// Bit position and width of a selector.
fn part(sel: &str) -> (u32, u32) {
    match sel {
        "" => (0, 32),
        ".h0" => (0, 16),
        ".h1" => (16, 16),
        b => (8 * (b.as_bytes()[2] - b'0') as u32, 8),
    }
}

/// One list per kernel: every (op, types, sat, tail), walking through the source selectors.
fn kernels() -> Vec<Vec<Variant>> {
    let mut kernels = Vec::new();
    for op in OPS {
        for ty in 0..8 {
            let mut variants = Vec::new();
            for (i, tail) in TAILS.iter().cycle().take(4 * TAILS.len()).enumerate() {
                let n = kernels.len() + i;
                variants.push(Variant {
                    op,
                    signed: [ty & 4 != 0, ty & 2 != 0, ty & 1 != 0],
                    sat: i / TAILS.len() % 2 == 1,
                    tail,
                    asel: SELECTORS[n % 7],
                    bsel: SELECTORS[(n / 7 + i) % 7],
                });
            }
            kernels.push(variants);
        }
    }
    kernels
}

fn ptx(kernels: &[Vec<Variant>]) -> String {
    let mut src = String::from(".version 7.8\n.target sm_80\n.address_size 64\n");
    for (k, variants) in kernels.iter().enumerate() {
        // Registers of a nested scope are renamed by the parser, selectors must survive that.
        let (open, close) = if k % 2 == 1 { ("{", "}") } else { ("", "") };
        src += &format!(
            r#"
.visible .entry k{k}(.param .u64 pin, .param .u64 pout)
{{
    {open}
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [pin];
    ld.param.u64 %rd2, [pout];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 12;
    add.s64 %rd4, %rd1, %rd3;
    mul.wide.u32 %rd5, %r1, {stride};
    add.s64 %rd6, %rd2, %rd5;
    ld.global.u32 %r2, [%rd4];
    ld.global.u32 %r3, [%rd4+4];
    ld.global.u32 %r4, [%rd4+8];
"#,
            stride = 4 * variants.len()
        );
        for (i, v) in variants.iter().enumerate() {
            src += &format!(
                "    {}\n    st.global.u32 [%rd6+{}], %r5;\n",
                v.ptx(),
                4 * i
            );
        }
        src += &format!("    {close}\n    ret;\n}}\n");
    }
    src.push('\0');
    src
}

#[test]
fn scalar_video_instructions_match_the_ptx_isa() {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let kernels = kernels();
    let src = ptx(&kernels);
    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, src.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );

    // All triples of the corner cases plus pseudo-random words.
    let corners = [0u32, 1, 0xffff_ffff, 0x8000_0000, 0x7fff_ffff, 0x807f_ff01];
    let mut input = Vec::new();
    for a in corners {
        for b in corners {
            for c in corners {
                input.extend([a, b, c]);
            }
        }
    }
    let mut x = 0x1234_5678u32;
    while input.len() < 256 * 3 {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        input.push(x ^ (x >> 15));
    }
    let threads = input.len() / 3;
    let in_bytes = core::mem::size_of_val(input.as_slice());
    let out_words = threads * kernels[0].len();
    let (mut din, mut dout): (CUdeviceptr, CUdeviceptr) = (0, 0);
    assert_eq!(cuMemAlloc_v2(&mut din, in_bytes), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemAlloc_v2(&mut dout, out_words * 4),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyHtoD_v2(din, input.as_ptr() as *const c_void, in_bytes),
        CUresult::CUDA_SUCCESS
    );

    for (k, variants) in kernels.iter().enumerate() {
        let name = std::ffi::CString::new(format!("k{k}")).expect("kernel name");
        let mut func: CUfunction = core::ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut func, module, name.as_ptr()),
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
                threads as u32,
                1,
                1,
                0,
                core::ptr::null_mut(),
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS,
            "k{k}"
        );
        assert_eq!(
            cuStreamSynchronize(core::ptr::null_mut()),
            CUresult::CUDA_SUCCESS
        );
        let mut out = vec![0u32; out_words];
        assert_eq!(
            cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, dout, out_words * 4),
            CUresult::CUDA_SUCCESS
        );
        for (abc, row) in input.chunks_exact(3).zip(out.chunks_exact(variants.len())) {
            for (v, &got) in variants.iter().zip(row) {
                assert_eq!(
                    got,
                    v.reference(abc[0], abc[1], abc[2]),
                    "{} a={:#010x} b={:#010x} c={:#010x}",
                    v.ptx(),
                    abc[0],
                    abc[1],
                    abc[2]
                );
            }
        }
    }

    assert_eq!(cuMemFree_v2(din), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(dout), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}
