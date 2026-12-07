//! Embedded GPU PTX collective reduction & `ncclAvg` normalization kernels for `libamda_nccl`.
//!
//! Dispatched directly onto AMDA GPU AQL queues via `cuLaunchKernel` so all collective math
//! (`Sum`, `Prod`, `Max`, `Min`, `Avg` across `f32`, `f16`, `bf16`, `f64`, `i8`, `u8`, `i32`,
//! `u32`, `i64`, `u64`) executes on the GPU with zero host-CPU staging or arithmetic.

use std::fmt::Write as _;
use std::sync::OnceLock;

static NCCL_PTX: OnceLock<String> = OnceLock::new();

#[derive(Clone, Copy)]
struct DtypeSpec {
    suffix: &'static str,
    elem_bytes: u32,
    ld_st_ty: &'static str,
    reg_decl: &'static str,
    reg_p: &'static str,
    kind: ElemKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ElemKind {
    F32,
    F64,
    F16,
    Bf16,
    S8,
    U8,
    S32,
    U32,
    S64,
    U64,
}

const DTYPES: [DtypeSpec; 10] = [
    DtypeSpec {
        suffix: "i8",
        elem_bytes: 1,
        ld_st_ty: "s8",
        reg_decl: ".b32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::S8,
    },
    DtypeSpec {
        suffix: "u8",
        elem_bytes: 1,
        ld_st_ty: "u8",
        reg_decl: ".b32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::U8,
    },
    DtypeSpec {
        suffix: "i32",
        elem_bytes: 4,
        ld_st_ty: "s32",
        reg_decl: ".b32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::S32,
    },
    DtypeSpec {
        suffix: "u32",
        elem_bytes: 4,
        ld_st_ty: "u32",
        reg_decl: ".b32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::U32,
    },
    DtypeSpec {
        suffix: "i64",
        elem_bytes: 8,
        ld_st_ty: "s64",
        reg_decl: ".b64 %v<8>",
        reg_p: "%v",
        kind: ElemKind::S64,
    },
    DtypeSpec {
        suffix: "u64",
        elem_bytes: 8,
        ld_st_ty: "u64",
        reg_decl: ".b64 %v<8>",
        reg_p: "%v",
        kind: ElemKind::U64,
    },
    DtypeSpec {
        suffix: "f16",
        elem_bytes: 2,
        ld_st_ty: "f16",
        reg_decl: ".f32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::F16,
    },
    DtypeSpec {
        suffix: "f32",
        elem_bytes: 4,
        ld_st_ty: "f32",
        reg_decl: ".f32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::F32,
    },
    DtypeSpec {
        suffix: "f64",
        elem_bytes: 8,
        ld_st_ty: "f64",
        reg_decl: ".f64 %v<8>",
        reg_p: "%v",
        kind: ElemKind::F64,
    },
    DtypeSpec {
        suffix: "bf16",
        elem_bytes: 2,
        ld_st_ty: "bf16",
        reg_decl: ".f32 %v<8>",
        reg_p: "%v",
        kind: ElemKind::Bf16,
    },
];

fn build_nccl_kernels_ptx() -> String {
    let mut out = String::with_capacity(24 * 1024);
    out.push_str(".version 7.8\n.target sm_80\n.address_size 64\n\n");

    for spec in DTYPES {
        emit_reduce2_kernel(&mut out, spec);
        emit_avg_scale_kernel(&mut out, spec);
    }
    out.push('\0');
    out
}

fn emit_reduce2_kernel(out: &mut String, spec: DtypeSpec) {
    let name = format!("amda_nccl_reduce_{}", spec.suffix);
    let vp = spec.reg_p;
    let eb = spec.elem_bytes;
    let _ = writeln!(
        out,
        ".visible .entry {name}(\n\
         \x20   .param .u64 dst_ptr,\n\
         \x20   .param .u64 lhs_ptr,\n\
         \x20   .param .u64 rhs_ptr,\n\
         \x20   .param .u64 count,\n\
         \x20   .param .u32 op_code\n\
         ) {{\n\
         \x20   .reg .pred %p<8>;\n\
         \x20   .reg .b16 %h<4>;\n\
         \x20   .reg .b32 %r<10>;\n\
         \x20   .reg .b64 %rd<16>;\n\
         \x20   .reg {};\n\n\
         \x20   ld.param.u64 %rd1, [dst_ptr];\n\
         \x20   ld.param.u64 %rd2, [lhs_ptr];\n\
         \x20   ld.param.u64 %rd3, [rhs_ptr];\n\
         \x20   ld.param.u64 %rd4, [count];\n\
         \x20   ld.param.u32 %r5, [op_code];\n\
         \x20   cvta.to.global.u64 %rd1, %rd1;\n\
         \x20   cvta.to.global.u64 %rd2, %rd2;\n\
         \x20   cvta.to.global.u64 %rd3, %rd3;\n\n\
         \x20   mov.u32 %r1, %ctaid.x;\n\
         \x20   mov.u32 %r2, %ntid.x;\n\
         \x20   mov.u32 %r3, %tid.x;\n\
         \x20   mad.lo.u32 %r4, %r1, %r2, %r3;\n\
         \x20   mov.u32 %r6, %nctaid.x;\n\
         \x20   mul.lo.u32 %r7, %r6, %r2;\n\
         \x20   cvt.u64.u32 %rd5, %r4;\n\
         \x20   cvt.u64.u32 %rd6, %r7;\n\n\
         $L_{name}_LOOP:\n\
         \x20   setp.ge.u64 %p1, %rd5, %rd4;\n\
         \x20   @%p1 bra $L_{name}_EXIT;\n\
         \x20   mul.lo.u64 %rd7, %rd5, {eb};\n\
         \x20   add.u64 %rd8, %rd2, %rd7;\n\
         \x20   add.u64 %rd9, %rd3, %rd7;\n\
         \x20   add.u64 %rd10, %rd1, %rd7;",
        spec.reg_decl
    );

    match spec.kind {
        ElemKind::F16 => {
            let _ = writeln!(
                out,
                "    ld.global.f16 %h1, [%rd8];\n\
                 \x20   ld.global.f16 %h2, [%rd9];\n\
                 \x20   cvt.f32.f16 {vp}1, %h1;\n\
                 \x20   cvt.f32.f16 {vp}2, %h2;"
            );
        }
        ElemKind::Bf16 => {
            let _ = writeln!(
                out,
                "    ld.global.bf16 %h1, [%rd8];\n\
                 \x20   ld.global.bf16 %h2, [%rd9];\n\
                 \x20   cvt.f32.bf16 {vp}1, %h1;\n\
                 \x20   cvt.f32.bf16 {vp}2, %h2;"
            );
        }
        _ => {
            let ls = spec.ld_st_ty;
            let _ = writeln!(
                out,
                "    ld.global.{ls} {vp}1, [%rd8];\n\
                 \x20   ld.global.{ls} {vp}2, [%rd9];"
            );
        }
    }

    let (arith_ty, mul_op) = match spec.kind {
        ElemKind::F32 | ElemKind::F16 | ElemKind::Bf16 => ("f32", "mul.f32"),
        ElemKind::F64 => ("f64", "mul.rn.f64"),
        ElemKind::S8 | ElemKind::S32 => ("s32", "mul.lo.s32"),
        ElemKind::U8 | ElemKind::U32 => ("u32", "mul.lo.u32"),
        ElemKind::S64 => ("s64", "mul.lo.s64"),
        ElemKind::U64 => ("u64", "mul.lo.u64"),
    };

    let _ = writeln!(
        out,
        "    add.{arith_ty} {vp}3, {vp}1, {vp}2;\n\
         \x20   {mul_op} {vp}4, {vp}1, {vp}2;\n\
         \x20   setp.gt.{arith_ty} %p2, {vp}1, {vp}2;\n\
         \x20   selp.{arith_ty} {vp}5, {vp}1, {vp}2, %p2;\n\
         \x20   setp.lt.{arith_ty} %p3, {vp}1, {vp}2;\n\
         \x20   selp.{arith_ty} {vp}6, {vp}1, {vp}2, %p3;\n\
         \x20   setp.eq.u32 %p4, %r5, 1;\n\
         \x20   setp.eq.u32 %p5, %r5, 2;\n\
         \x20   setp.eq.u32 %p6, %r5, 3;\n\
         \x20   mov.{arith_ty} {vp}7, {vp}3;\n\
         \x20   @%p4 mov.{arith_ty} {vp}7, {vp}4;\n\
         \x20   @%p5 mov.{arith_ty} {vp}7, {vp}5;\n\
         \x20   @%p6 mov.{arith_ty} {vp}7, {vp}6;"
    );

    match spec.kind {
        ElemKind::F16 => {
            let _ = writeln!(
                out,
                "    cvt.rn.f16.f32 %h3, {vp}7;\n\
                 \x20   st.global.f16 [%rd10], %h3;"
            );
        }
        ElemKind::Bf16 => {
            let _ = writeln!(
                out,
                "    cvt.rn.bf16.f32 %h3, {vp}7;\n\
                 \x20   st.global.bf16 [%rd10], %h3;"
            );
        }
        ElemKind::S8 => {
            let _ = writeln!(out, "    st.global.s8 [%rd10], {vp}7;");
        }
        ElemKind::U8 => {
            let _ = writeln!(out, "    st.global.u8 [%rd10], {vp}7;");
        }
        _ => {
            let ls = spec.ld_st_ty;
            let _ = writeln!(out, "    st.global.{ls} [%rd10], {vp}7;");
        }
    }

    let _ = writeln!(
        out,
        "    add.u64 %rd5, %rd5, %rd6;\n\
         \x20   bra $L_{name}_LOOP;\n\
         $L_{name}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

fn emit_avg_scale_kernel(out: &mut String, spec: DtypeSpec) {
    let name = format!("amda_nccl_avg_{}", spec.suffix);
    let vp = spec.reg_p;
    let eb = spec.elem_bytes;
    let _ = writeln!(
        out,
        ".visible .entry {name}(\n\
         \x20   .param .u64 dst_ptr,\n\
         \x20   .param .u64 src_ptr,\n\
         \x20   .param .u64 count,\n\
         \x20   .param .u32 nranks\n\
         ) {{\n\
         \x20   .reg .pred %p<3>;\n\
         \x20   .reg .b16 %h<3>;\n\
         \x20   .reg .b32 %r<10>;\n\
         \x20   .reg .b64 %rd<12>;\n\
         \x20   .reg {};\n\n\
         \x20   ld.param.u64 %rd1, [dst_ptr];\n\
         \x20   ld.param.u64 %rd2, [src_ptr];\n\
         \x20   ld.param.u64 %rd3, [count];\n\
         \x20   ld.param.u32 %r5, [nranks];\n\
         \x20   cvta.to.global.u64 %rd1, %rd1;\n\
         \x20   cvta.to.global.u64 %rd2, %rd2;\n\n\
         \x20   mov.u32 %r1, %ctaid.x;\n\
         \x20   mov.u32 %r2, %ntid.x;\n\
         \x20   mov.u32 %r3, %tid.x;\n\
         \x20   mad.lo.u32 %r4, %r1, %r2, %r3;\n\
         \x20   mov.u32 %r6, %nctaid.x;\n\
         \x20   mul.lo.u32 %r7, %r6, %r2;\n\
         \x20   cvt.u64.u32 %rd5, %r4;\n\
         \x20   cvt.u64.u32 %rd6, %r7;\n\n\
         $L_{name}_LOOP:\n\
         \x20   setp.ge.u64 %p1, %rd5, %rd3;\n\
         \x20   @%p1 bra $L_{name}_EXIT;\n\
         \x20   mul.lo.u64 %rd7, %rd5, {eb};\n\
         \x20   add.u64 %rd8, %rd2, %rd7;\n\
         \x20   add.u64 %rd9, %rd1, %rd7;",
        spec.reg_decl
    );

    match spec.kind {
        ElemKind::F16 => {
            let _ = writeln!(
                out,
                "    ld.global.f16 %h1, [%rd8];\n\
                 \x20   cvt.f32.f16 {vp}1, %h1;\n\
                 \x20   cvt.rn.f32.u32 {vp}2, %r5;\n\
                 \x20   div.rn.f32 {vp}3, {vp}1, {vp}2;\n\
                 \x20   cvt.rn.f16.f32 %h2, {vp}3;\n\
                 \x20   st.global.f16 [%rd9], %h2;"
            );
        }
        ElemKind::Bf16 => {
            let _ = writeln!(
                out,
                "    ld.global.bf16 %h1, [%rd8];\n\
                 \x20   cvt.f32.bf16 {vp}1, %h1;\n\
                 \x20   cvt.rn.f32.u32 {vp}2, %r5;\n\
                 \x20   div.rn.f32 {vp}3, {vp}1, {vp}2;\n\
                 \x20   cvt.rn.bf16.f32 %h2, {vp}3;\n\
                 \x20   st.global.bf16 [%rd9], %h2;"
            );
        }
        ElemKind::F32 => {
            let _ = writeln!(
                out,
                "    ld.global.f32 {vp}1, [%rd8];\n\
                 \x20   cvt.rn.f32.u32 {vp}2, %r5;\n\
                 \x20   div.rn.f32 {vp}3, {vp}1, {vp}2;\n\
                 \x20   st.global.f32 [%rd9], {vp}3;"
            );
        }
        ElemKind::F64 => {
            let _ = writeln!(
                out,
                "    ld.global.f64 {vp}1, [%rd8];\n\
                 \x20   cvt.rn.f64.u32 {vp}2, %r5;\n\
                 \x20   div.rn.f64 {vp}3, {vp}1, {vp}2;\n\
                 \x20   st.global.f64 [%rd9], {vp}3;"
            );
        }
        ElemKind::S8 => {
            let _ = writeln!(
                out,
                "    ld.global.s8 {vp}1, [%rd8];\n\
                 \x20   div.s32 {vp}3, {vp}1, %r5;\n\
                 \x20   st.global.s8 [%rd9], {vp}3;"
            );
        }
        ElemKind::U8 => {
            let _ = writeln!(
                out,
                "    ld.global.u8 {vp}1, [%rd8];\n\
                 \x20   div.u32 {vp}3, {vp}1, %r5;\n\
                 \x20   st.global.u8 [%rd9], {vp}3;"
            );
        }
        ElemKind::S32 => {
            let _ = writeln!(
                out,
                "    ld.global.s32 {vp}1, [%rd8];\n\
                 \x20   div.s32 {vp}3, {vp}1, %r5;\n\
                 \x20   st.global.s32 [%rd9], {vp}3;"
            );
        }
        ElemKind::U32 => {
            let _ = writeln!(
                out,
                "    ld.global.u32 {vp}1, [%rd8];\n\
                 \x20   div.u32 {vp}3, {vp}1, %r5;\n\
                 \x20   st.global.u32 [%rd9], {vp}3;"
            );
        }
        ElemKind::S64 => {
            let _ = writeln!(
                out,
                "    ld.global.s64 {vp}1, [%rd8];\n\
                 \x20   cvt.s64.u32 {vp}2, %r5;\n\
                 \x20   div.s64 {vp}3, {vp}1, {vp}2;\n\
                 \x20   st.global.s64 [%rd9], {vp}3;"
            );
        }
        ElemKind::U64 => {
            let _ = writeln!(
                out,
                "    ld.global.u64 {vp}1, [%rd8];\n\
                 \x20   cvt.u64.u32 {vp}2, %r5;\n\
                 \x20   div.u64 {vp}3, {vp}1, {vp}2;\n\
                 \x20   st.global.u64 [%rd9], {vp}3;"
            );
        }
    }

    let _ = writeln!(
        out,
        "    add.u64 %rd5, %rd5, %rd6;\n\
         \x20   bra $L_{name}_LOOP;\n\
         $L_{name}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// NUL-terminated PTX module containing all `amda_nccl_reduce_*` and `amda_nccl_avg_*` kernels.
pub fn nccl_kernels_ptx() -> &'static str {
    NCCL_PTX.get_or_init(build_nccl_kernels_ptx)
}
