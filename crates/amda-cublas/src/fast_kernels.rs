//! Generated high-throughput PTX GEMM kernels for `libamda_cublas`.
//!
//! Two kernel families share the exact parameter ABI of the baseline `amda_gemm_*` kernels
//! (16 parameters for FP32, 17 with a trailing `out_is_f32` flag for FP16/BF16), so
//! `dispatch_gemm` only has to pick a different function and launch geometry:
//!
//! * `amda_gemm_tiled_{f32,f16,bf16}` — 64x64 output tile per 256-thread workgroup, K step 16.
//!   Both operand tiles are staged through padded LDS (`[16][65]` f32, bank-conflict free for
//!   transposed and non-transposed fills) with operand-layout-aware coalesced global loads, and
//!   every thread accumulates a 4x4 register block (rows `tm + 16*i`, cols `tn + 16*j`).
//! * `amda_gemv_tn_{f32,f16,bf16}` — skinny `OP_T x OP_N` products with `n <= 8` (the shape of
//!   llama.cpp's short-prompt / small-batch `cublasGemmEx` calls). One 32-lane warp owns one
//!   output row: lanes stride the contiguous K dimension of both operands (fully coalesced) and
//!   finish with a butterfly `shfl.sync` reduction.

use std::fmt::Write as _;
use std::sync::OnceLock;

/// Maximum `n` routed to the warp-per-row GEMV kernels.
pub const GEMV_MAX_N: u32 = 8;
/// Output rows computed per GEMV workgroup (8 warps x 1 row).
pub const GEMV_ROWS_PER_BLOCK: u32 = 8;
/// Output tile edge of the LDS-tiled GEMM kernels.
pub const TILE_MN: u32 = 64;
/// Threads per workgroup for both kernel families.
pub const FAST_BLOCK_THREADS: u32 = 256;

/// Kernel names exported by [`fast_gemm_kernels_ptx`].
pub const TILED_F32: &str = "amda_gemm_tiled_f32";
pub const TILED_F16: &str = "amda_gemm_tiled_f16";
pub const TILED_BF16: &str = "amda_gemm_tiled_bf16";
pub const GEMV_TN_F32: &str = "amda_gemv_tn_f32";
pub const GEMV_TN_F16: &str = "amda_gemv_tn_f16";
pub const GEMV_TN_BF16: &str = "amda_gemv_tn_bf16";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Prec {
    F32,
    F16,
    Bf16,
}

impl Prec {
    const fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }

    const fn elem_shift(self) -> u32 {
        match self {
            Self::F32 => 2,
            Self::F16 | Self::Bf16 => 1,
        }
    }

    /// Emits a (predicated) element load into f32 register `dst`.
    fn load(self, out: &mut String, guard: &str, dst: &str, addr: &str) {
        match self {
            Self::F32 => {
                let _ = writeln!(out, "    {guard}ld.global.f32 {dst}, [{addr}];");
            }
            Self::F16 => {
                let _ = writeln!(out, "    {guard}ld.global.f16 %h0, [{addr}];");
                let _ = writeln!(out, "    {guard}cvt.f32.f16 {dst}, %h0;");
            }
            Self::Bf16 => {
                let _ = writeln!(out, "    {guard}ld.global.bf16 %h0, [{addr}];");
                let _ = writeln!(out, "    {guard}cvt.f32.bf16 {dst}, %h0;");
            }
        }
    }
}

fn emit_header(out: &mut String, name: &str, prec: Prec) {
    let _ = writeln!(out, ".visible .entry {name}(");
    out.push_str(
        "    .param .u64 A_ptr,\n    .param .u64 B_ptr,\n    .param .u64 C_ptr,\n    \
         .param .u32 m,\n    .param .u32 n,\n    .param .u32 k,\n    .param .u32 lda,\n    \
         .param .u32 ldb,\n    .param .u32 ldc,\n    .param .u64 stride_a,\n    \
         .param .u64 stride_b,\n    .param .u64 stride_c,\n    .param .u32 trans_a,\n    \
         .param .u32 trans_b,\n    .param .f32 alpha,\n    .param .f32 beta",
    );
    if prec == Prec::F32 {
        out.push_str("\n)\n");
    } else {
        out.push_str(",\n    .param .u32 out_is_f32\n)\n");
    }
}

/// Common prologue: parameters, global pointers, batch offsets, and output-type predicates.
///
/// Register map: `%rd4/5/6` = A/B/C global, `%r1..%r6` = m,n,k,lda,ldb,ldc, `%rd15/16/17` =
/// batch element offsets, `%r10/%r11` = trans flags, `%f1/%f2` = alpha/beta, `%p7` = beta==0,
/// `%p8` = f32 output.
fn emit_prologue(out: &mut String, prec: Prec) {
    out.push_str(
        "    ld.param.u64 %rd1, [A_ptr];\n    ld.param.u64 %rd2, [B_ptr];\n    \
         ld.param.u64 %rd3, [C_ptr];\n    ld.param.u32 %r1, [m];\n    ld.param.u32 %r2, [n];\n    \
         ld.param.u32 %r3, [k];\n    ld.param.u32 %r4, [lda];\n    ld.param.u32 %r5, [ldb];\n    \
         ld.param.u32 %r6, [ldc];\n    ld.param.u64 %rd12, [stride_a];\n    \
         ld.param.u64 %rd13, [stride_b];\n    ld.param.u64 %rd14, [stride_c];\n    \
         ld.param.u32 %r10, [trans_a];\n    ld.param.u32 %r11, [trans_b];\n    \
         ld.param.f32 %f1, [alpha];\n    ld.param.f32 %f2, [beta];\n",
    );
    if prec == Prec::F32 {
        out.push_str("    mov.u32 %r9, 1;\n");
    } else {
        out.push_str("    ld.param.u32 %r9, [out_is_f32];\n");
    }
    out.push_str(
        "    cvta.to.global.u64 %rd4, %rd1;\n    cvta.to.global.u64 %rd5, %rd2;\n    \
         cvta.to.global.u64 %rd6, %rd3;\n    mov.u32 %r14, %ctaid.z;\n    \
         cvt.u64.u32 %rd7, %r14;\n    mul.lo.u64 %rd15, %rd7, %rd12;\n    \
         mul.lo.u64 %rd16, %rd7, %rd13;\n    mul.lo.u64 %rd17, %rd7, %rd14;\n    \
         mov.u32 %r15, %tid.x;\n    setp.eq.f32 %p7, %f2, 0f00000000;\n    \
         setp.ne.u32 %p8, %r9, 0;\n",
    );
}

/// Stores `alpha * acc` (already in `%f6`) to C element index `%rd30` honoring beta and the
/// output type. Uses `%rd32/%rd33`, `%f7`, `%h1/%h2`.
fn emit_store(out: &mut String, prec: Prec, tag: &str) {
    let f32_store = |out: &mut String| {
        out.push_str(
            "    shl.b64 %rd32, %rd30, 2;\n    add.u64 %rd33, %rd6, %rd32;\n    \
             @!%p7 ld.global.f32 %f7, [%rd33];\n    @!%p7 fma.rn.f32 %f6, %f2, %f7, %f6;\n    \
             st.global.f32 [%rd33], %f6;\n",
        );
    };
    match prec {
        Prec::F32 => f32_store(out),
        Prec::F16 | Prec::Bf16 => {
            let t = prec.suffix();
            let _ = writeln!(out, "    @%p8 bra $L_OF32_{tag};");
            let _ = write!(
                out,
                "    shl.b64 %rd32, %rd30, 1;\n    add.u64 %rd33, %rd6, %rd32;\n    \
                 @!%p7 ld.global.{t} %h1, [%rd33];\n    @!%p7 cvt.f32.{t} %f7, %h1;\n    \
                 @!%p7 fma.rn.f32 %f6, %f2, %f7, %f6;\n    cvt.rn.{t}.f32 %h2, %f6;\n    \
                 st.global.{t} [%rd33], %h2;\n    bra $L_ODONE_{tag};\n$L_OF32_{tag}:\n"
            );
            f32_store(out);
            let _ = writeln!(out, "$L_ODONE_{tag}:");
        }
    }
}

fn emit_tiled(out: &mut String, prec: Prec) {
    let name = format!("amda_gemm_tiled_{}", prec.suffix());
    let es = prec.elem_shift();
    emit_header(out, &name, prec);
    out.push_str("{\n");
    let _ = writeln!(out, "    .shared .align 4 .b8 {name}_As[4160];");
    let _ = writeln!(out, "    .shared .align 4 .b8 {name}_Bs[4160];");
    out.push_str(
        "    .reg .pred %p<12>;\n    .reg .b16 %h<4>;\n    .reg .f32 %f<40>;\n    \
         .reg .b32 %r<48>;\n    .reg .b64 %rd<40>;\n",
    );
    emit_prologue(out, prec);
    let _ = write!(
        out,
        "    mov.u32 %r12, %ctaid.x;\n    shl.b32 %r12, %r12, 6;\n    mov.u32 %r13, %ctaid.y;\n    \
         shl.b32 %r13, %r13, 6;\n    and.b32 %r16, %r15, 15;\n    shr.u32 %r17, %r15, 4;\n    \
         setp.ne.u32 %p2, %r10, 0;\n    setp.ne.u32 %p3, %r11, 0;\n    mov.u32 %r18, {name}_As;\n    \
         mov.u32 %r19, {name}_Bs;\n"
    );
    for acc in 10..26 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, 0f00000000;");
    }
    out.push_str("    mov.u32 %r20, 0;\n$L_KT:\n    setp.ge.u32 %p1, %r20, %r3;\n    @%p1 bra $L_EPI;\n");

    // A tile: 64 rows x 16 k, 4 elements per thread. Non-transposed A is contiguous along rows
    // (row = L & 63), transposed A is contiguous along k (k = L & 15).
    for e in 0..4u32 {
        let _ = write!(
            out,
            "    add.u32 %r21, %r15, {off};\n    and.b32 %r22, %r21, 63;\n    shr.u32 %r23, %r21, 6;\n    \
             shr.u32 %r24, %r21, 4;\n    and.b32 %r25, %r21, 15;\n    selp.u32 %r26, %r24, %r22, %p2;\n    \
             selp.u32 %r27, %r25, %r23, %p2;\n    add.u32 %r28, %r12, %r26;\n    add.u32 %r29, %r20, %r27;\n    \
             setp.lt.u32 %p4, %r28, %r1;\n    @%p4 setp.lt.u32 %p4, %r29, %r3;\n    \
             mul.wide.u32 %rd20, %r29, %r4;\n    cvt.u64.u32 %rd21, %r28;\n    add.u64 %rd22, %rd20, %rd21;\n    \
             mul.wide.u32 %rd23, %r28, %r4;\n    cvt.u64.u32 %rd24, %r29;\n    add.u64 %rd25, %rd23, %rd24;\n    \
             selp.u64 %rd26, %rd25, %rd22, %p2;\n    add.u64 %rd26, %rd26, %rd15;\n    \
             shl.b64 %rd26, %rd26, {es};\n    add.u64 %rd27, %rd4, %rd26;\n    mov.f32 %f5, 0f00000000;\n",
            off = 256 * e
        );
        prec.load(out, "@%p4 ", "%f5", "%rd27");
        out.push_str(
            "    mad.lo.u32 %r30, %r27, 65, %r26;\n    shl.b32 %r30, %r30, 2;\n    \
             add.u32 %r30, %r30, %r18;\n    st.shared.f32 [%r30], %f5;\n",
        );
    }
    // B tile: 16 k x 64 cols. Non-transposed B is contiguous along k (k = L & 15), transposed B
    // is contiguous along columns (col = L & 63).
    for e in 0..4u32 {
        let _ = write!(
            out,
            "    add.u32 %r21, %r15, {off};\n    and.b32 %r22, %r21, 15;\n    shr.u32 %r23, %r21, 4;\n    \
             and.b32 %r24, %r21, 63;\n    shr.u32 %r25, %r21, 6;\n    selp.u32 %r26, %r24, %r23, %p3;\n    \
             selp.u32 %r27, %r25, %r22, %p3;\n    add.u32 %r28, %r13, %r26;\n    add.u32 %r29, %r20, %r27;\n    \
             setp.lt.u32 %p4, %r28, %r2;\n    @%p4 setp.lt.u32 %p4, %r29, %r3;\n    \
             mul.wide.u32 %rd20, %r28, %r5;\n    cvt.u64.u32 %rd21, %r29;\n    add.u64 %rd22, %rd20, %rd21;\n    \
             mul.wide.u32 %rd23, %r29, %r5;\n    cvt.u64.u32 %rd24, %r28;\n    add.u64 %rd25, %rd23, %rd24;\n    \
             selp.u64 %rd26, %rd25, %rd22, %p3;\n    add.u64 %rd26, %rd26, %rd16;\n    \
             shl.b64 %rd26, %rd26, {es};\n    add.u64 %rd27, %rd5, %rd26;\n    mov.f32 %f5, 0f00000000;\n",
            off = 256 * e
        );
        prec.load(out, "@%p4 ", "%f5", "%rd27");
        out.push_str(
            "    mad.lo.u32 %r30, %r27, 65, %r26;\n    shl.b32 %r30, %r30, 2;\n    \
             add.u32 %r30, %r30, %r19;\n    st.shared.f32 [%r30], %f5;\n",
        );
    }
    out.push_str(
        "    bar.sync 0;\n    mov.u32 %r31, 0;\n    shl.b32 %r32, %r16, 2;\n    add.u32 %r32, %r32, %r18;\n    \
         shl.b32 %r33, %r17, 2;\n    add.u32 %r33, %r33, %r19;\n$L_KK:\n",
    );
    for i in 0..4u32 {
        let _ = writeln!(out, "    ld.shared.f32 %f{}, [%r32+{}];", 30 + i, 64 * i);
    }
    for j in 0..4u32 {
        let _ = writeln!(out, "    ld.shared.f32 %f{}, [%r33+{}];", 34 + j, 64 * j);
    }
    for i in 0..4u32 {
        for j in 0..4u32 {
            let acc = 10 + 4 * i + j;
            let _ = writeln!(
                out,
                "    fma.rn.f32 %f{acc}, %f{}, %f{}, %f{acc};",
                30 + i,
                34 + j
            );
        }
    }
    out.push_str(
        "    add.u32 %r32, %r32, 260;\n    add.u32 %r33, %r33, 260;\n    add.u32 %r31, %r31, 1;\n    \
         setp.lt.u32 %p6, %r31, 16;\n    @%p6 bra $L_KK;\n    bar.sync 0;\n    add.u32 %r20, %r20, 16;\n    \
         bra $L_KT;\n$L_EPI:\n",
    );
    for i in 0..4u32 {
        for j in 0..4u32 {
            let acc = 10 + 4 * i + j;
            let tag = format!("{i}_{j}");
            let _ = write!(
                out,
                "    add.u32 %r40, %r12, %r16;\n    add.u32 %r40, %r40, {ri};\n    add.u32 %r41, %r13, %r17;\n    \
                 add.u32 %r41, %r41, {cj};\n    setp.lt.u32 %p4, %r40, %r1;\n    @%p4 setp.lt.u32 %p4, %r41, %r2;\n    \
                 @!%p4 bra $L_SKIP_{tag};\n    mul.wide.u32 %rd30, %r41, %r6;\n    cvt.u64.u32 %rd31, %r40;\n    \
                 add.u64 %rd30, %rd30, %rd31;\n    add.u64 %rd30, %rd30, %rd17;\n    mul.f32 %f6, %f{acc}, %f1;\n",
                ri = 16 * i,
                cj = 16 * j
            );
            emit_store(out, prec, &tag);
            let _ = writeln!(out, "$L_SKIP_{tag}:");
        }
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_gemv_tn(out: &mut String, prec: Prec) {
    let name = format!("amda_gemv_tn_{}", prec.suffix());
    let es = prec.elem_shift();
    emit_header(out, &name, prec);
    out.push_str(
        "{\n    .reg .pred %p<20>;\n    .reg .b16 %h<4>;\n    .reg .f32 %f<24>;\n    \
         .reg .b32 %r<32>;\n    .reg .b64 %rd<40>;\n",
    );
    emit_prologue(out, prec);
    let _ = write!(
        out,
        "    shr.u32 %r16, %r15, 5;\n    and.b32 %r17, %r15, 31;\n    mov.u32 %r12, %ctaid.x;\n    \
         shl.b32 %r12, %r12, 3;\n    add.u32 %r18, %r12, %r16;\n    setp.ge.u32 %p1, %r18, %r1;\n    \
         @%p1 bra $L_EXIT;\n    mul.wide.u32 %rd20, %r18, %r4;\n    add.u64 %rd20, %rd20, %rd15;\n"
    );
    for j in 0..GEMV_MAX_N {
        let _ = write!(
            out,
            "    mov.f32 %f{acc}, 0f00000000;\n    setp.gt.u32 %p{p}, %r2, {j};\n    \
             mul.wide.u32 %rd{rd}, %r5, {j};\n    add.u64 %rd{rd}, %rd{rd}, %rd16;\n",
            acc = 10 + j,
            p = 10 + j,
            rd = 21 + j
        );
    }
    let _ = write!(
        out,
        "    mov.u32 %r20, %r17;\n$L_K:\n    setp.ge.u32 %p1, %r20, %r3;\n    @%p1 bra $L_RED;\n    \
         cvt.u64.u32 %rd30, %r20;\n    add.u64 %rd31, %rd20, %rd30;\n    shl.b64 %rd31, %rd31, {es};\n    \
         add.u64 %rd31, %rd4, %rd31;\n"
    );
    prec.load(out, "", "%f5", "%rd31");
    for j in 0..GEMV_MAX_N {
        let _ = write!(
            out,
            "    add.u64 %rd32, %rd{rd}, %rd30;\n    shl.b64 %rd32, %rd32, {es};\n    add.u64 %rd32, %rd5, %rd32;\n",
            rd = 21 + j
        );
        let guard = format!("@%p{} ", 10 + j);
        prec.load(out, &guard, "%f6", "%rd32");
        let _ = writeln!(
            out,
            "    {guard}fma.rn.f32 %f{acc}, %f5, %f6, %f{acc};",
            acc = 10 + j
        );
    }
    out.push_str("    add.u32 %r20, %r20, 32;\n    bra $L_K;\n$L_RED:\n");
    for j in 0..GEMV_MAX_N {
        for d in [16, 8, 4, 2, 1] {
            let _ = write!(
                out,
                "    shfl.sync.bfly.b32 %f7, %f{acc}, {d}, 31, 0xffffffff;\n    add.f32 %f{acc}, %f{acc}, %f7;\n",
                acc = 10 + j
            );
        }
    }
    out.push_str("    setp.ne.u32 %p1, %r17, 0;\n    @%p1 bra $L_EXIT;\n");
    for j in 0..GEMV_MAX_N {
        let tag = format!("c{j}");
        let _ = write!(
            out,
            "    @!%p{p} bra $L_EXIT;\n    mul.wide.u32 %rd30, %r6, {j};\n    cvt.u64.u32 %rd31, %r18;\n    \
             add.u64 %rd30, %rd30, %rd31;\n    add.u64 %rd30, %rd30, %rd17;\n    mul.f32 %f6, %f{acc}, %f1;\n",
            p = 10 + j,
            acc = 10 + j
        );
        emit_store(out, prec, &tag);
    }
    out.push_str("$L_EXIT:\n    ret;\n}\n\n");
}

/// Builds the full PTX module text for all fast GEMM / GEMV kernels.
pub fn build_fast_gemm_kernels_ptx() -> String {
    let mut out = String::with_capacity(96 * 1024);
    out.push_str(".version 7.8\n.target sm_80\n.address_size 64\n\n");
    for prec in [Prec::F32, Prec::F16, Prec::Bf16] {
        emit_tiled(&mut out, prec);
    }
    for prec in [Prec::F32, Prec::F16, Prec::Bf16] {
        emit_gemv_tn(&mut out, prec);
    }
    out
}

static FAST_PTX: OnceLock<String> = OnceLock::new();

/// NUL-terminated PTX image suitable for `cuModuleLoadData`.
pub fn fast_gemm_kernels_ptx() -> &'static str {
    FAST_PTX.get_or_init(|| {
        let mut s = build_fast_gemm_kernels_ptx();
        s.push('\0');
        s
    })
}

/// PTX source without the trailing NUL, for Rust-side parsers.
pub fn fast_gemm_kernels_ptx_source() -> &'static str {
    fast_gemm_kernels_ptx().trim_end_matches('\0')
}
