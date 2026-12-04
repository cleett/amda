//! AMDA Tile IR: CDNA Matrix-Core (MFMA) GEMM kernel generation.
//!
//! Emits hand-scheduled LLVM AMDGPU IR for 64x64x16 workgroup tiles that drive the CDNA
//! `v_mfma_f32_16x16x16{f16,bf16_1k}` matrix instructions. The kernels intentionally share the
//! exact 17-argument ABI of the PTX `amda_gemm_f16` / `amda_gemm_bf16` cuBLAS kernels:
//!
//! ```text
//! (A, B, C: ptr, m, n, k, lda, ldb, ldc: u32, stride_a, stride_b, stride_c: u64,
//!  trans_a, trans_b: u32, alpha, beta: f32, out_is_f32: u32)
//! ```
//!
//! so the cuBLAS layer can swap function handles without repacking arguments. Launch geometry is
//! `block = (256, 1, 1)`, `grid = (ceil(m / 64), ceil(n / 64), batch)`.
//!
//! Lane mapping for `16x16x16` MFMA on Wave64 (AMD CDNA ISA, matrix instruction layout):
//! * A operand: lane `l` holds `A[i = l % 16][k = 4 * (l / 16) + e]`, `e = 0..3`
//! * B operand: lane `l` holds `B[k = 4 * (l / 16) + e][j = l % 16]`
//! * C/D accumulator: lane `l` holds `D[i = 4 * (l / 16) + e][j = l % 16]`
//!
//! Each of the four waves owns a 32x32 quadrant (2x2 MFMA sub-tiles). Operand slabs of K = 32 are
//! staged in double-buffered LDS with K contiguous (`[2][64][36]` 16-bit elements, padded rows) so
//! every fragment is a single 8-byte `ds_read_b64`; the next slab's global loads are issued before
//! the current slab's eight MFMAs and only one workgroup barrier is needed per slab.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the Tile GEMM module.
pub const TILE_GEMM_MODULE_SENTINEL: &str = "; AMDA_TILE_GEMM_MODULE";
/// FP16 MFMA tile GEMM kernel name.
pub const TILE_GEMM_F16: &str = "amda_tile_gemm_f16";
/// BF16 MFMA tile GEMM kernel name (gfx90a / gfx942).
pub const TILE_GEMM_BF16: &str = "amda_tile_gemm_bf16";

/// Returns `true` when `data` (optionally NUL terminated) is a Tile GEMM module request.
pub fn is_tile_gemm_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(TILE_GEMM_MODULE_SENTINEL.as_bytes())
}

/// Returns `true` if `target` has CDNA matrix cores usable by the FP16 tile kernel.
pub const fn tile_mfma_supported(target: IsaTarget) -> bool {
    matches!(target, IsaTarget::Gfx908 | IsaTarget::Gfx90a | IsaTarget::Gfx942)
}

/// Returns `true` if `target` supports the `16x16x16bf16_1k` MFMA used by the BF16 tile kernel.
pub const fn tile_bf16_mfma_supported(target: IsaTarget) -> bool {
    matches!(target, IsaTarget::Gfx90a | IsaTarget::Gfx942)
}

/// LLVM spelling of the BF16 MFMA operand vector (changed across LLVM releases).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bf16OperandAbi {
    /// `<4 x i16>` operands (LLVM 17 through at least 19).
    I16,
    /// `<4 x bfloat>` operands (newer LLVM releases).
    Bfloat,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TilePrec {
    F16,
    Bf16(Bf16OperandAbi),
}

impl TilePrec {
    const fn name(self) -> &'static str {
        match self {
            Self::F16 => TILE_GEMM_F16,
            Self::Bf16(_) => TILE_GEMM_BF16,
        }
    }
    /// LLVM scalar type used for global/LDS storage.
    const fn storage(self) -> &'static str {
        match self {
            Self::F16 => "half",
            Self::Bf16(_) => "i16",
        }
    }
    const fn zero(self) -> &'static str {
        match self {
            Self::F16 => "0xH0000",
            Self::Bf16(_) => "0",
        }
    }
}

/// Kernel argument layout shared with the PTX cuBLAS GEMM kernels (natural alignment packing).
pub fn tile_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 17] = [
        ("A_ptr", 0, 8, true),
        ("B_ptr", 8, 8, true),
        ("C_ptr", 16, 8, true),
        ("m", 24, 4, false),
        ("n", 28, 4, false),
        ("k", 32, 4, false),
        ("lda", 36, 4, false),
        ("ldb", 40, 4, false),
        ("ldc", 44, 4, false),
        ("stride_a", 48, 8, false),
        ("stride_b", 56, 8, false),
        ("stride_c", 64, 8, false),
        ("trans_a", 72, 4, false),
        ("trans_b", 76, 4, false),
        ("alpha", 80, 4, false),
        ("beta", 84, 4, false),
        ("out_is_f32", 88, 4, false),
    ];
    ARGS.iter()
        .map(|&(name, offset, size, ptr)| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        })
        .collect()
}

/// Bytes of the kernarg segment for the tile kernels (92 bytes rounded to 8).
pub const TILE_GEMM_KERNARG_BYTES: u32 = 96;
/// K depth staged per LDS buffer (two MFMA K-steps).
const TILE_BK: u32 = 32;
/// Padded LDS row length in 16-bit elements (K = 32 plus 4 elements of bank-spreading padding).
const TILE_LDS_ROW: u32 = 36;
/// Elements per LDS buffer per operand (64 rows).
const TILE_LDS_BUF_ELEMS: u32 = 64 * TILE_LDS_ROW;
/// LDS bytes per workgroup: two operands x two (double-buffered) `[64][36]` 16-bit tiles.
pub const TILE_GEMM_LDS_BYTES: u32 = 2 * 2 * TILE_LDS_BUF_ELEMS * 2;

/// Baseline metadata for a tile kernel (descriptor-derived fields are patched after linking).
pub fn tile_gemm_kernel_metadata(name: &str) -> KernelMetadata {
    KernelMetadata {
        name: name.to_owned(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: TILE_GEMM_KERNARG_BYTES,
        group_segment_fixed_size: TILE_GEMM_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: 64,
        max_flat_workgroup_size: 256,
        args: tile_gemm_kernel_args(),
    }
}

const TILE_DATALAYOUT: &str = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9";

/// Emits the Tile GEMM LLVM module for `target`, or `None` on targets without MFMA.
///
/// `bf16` selects whether (and with which operand spelling) the BF16 kernel is included.
pub fn emit_tile_gemm_module_llvm_ir(
    target: IsaTarget,
    bf16: Option<Bf16OperandAbi>,
) -> Option<String> {
    if !tile_mfma_supported(target) {
        return None;
    }
    let bf16 = bf16.filter(|_| tile_bf16_mfma_supported(target));
    let mut out = String::with_capacity(64 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_tile_gemm'");
    let _ = writeln!(out, "target datalayout = \"{TILE_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare float @llvm.fma.f32(float, float, float) #1\n\
         declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
    );
    match bf16 {
        Some(Bf16OperandAbi::I16) => out.push_str(
            "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16>, <4 x i16>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
        ),
        Some(Bf16OperandAbi::Bfloat) => out.push_str(
            "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x bfloat>, <4 x bfloat>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
        ),
        None => {}
    }
    out.push('\n');

    emit_tile_kernel(&mut out, TilePrec::F16);
    if let Some(abi) = bf16 {
        emit_tile_kernel(&mut out, TilePrec::Bf16(abi));
    }

    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"-wavefrontsize32,+wavefrontsize64\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str()
    );
    out.push_str("attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    out.push_str("attributes #2 = { convergent nocallback nofree nounwind willreturn }\n");
    out.push_str("attributes #3 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n");
    Some(out)
}

fn emit_tile_kernel(out: &mut String, prec: TilePrec) {
    let name = prec.name();
    let st = prec.storage();
    let zero = prec.zero();
    // Two LDS buffers per operand: [2][64 rows][36] 16-bit elements (K contiguous, padded rows).
    let _ = writeln!(
        out,
        "@{name}.lds_a = internal addrspace(3) global [{lds} x {st}] undef, align 16\n\
         @{name}.lds_b = internal addrspace(3) global [{lds} x {st}] undef, align 16\n",
        lds = 2 * TILE_LDS_BUF_ELEMS
    );
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
         i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
         i32 %ta, i32 %tb, float %alpha, float %beta, i32 %out_f32) #0 {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %row_base = shl i32 %bx, 6\n\
         \x20 %col_base = shl i32 %by, 6\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %a_off = mul i64 %bz64, %sa\n\
         \x20 %b_off = mul i64 %bz64, %sb\n\
         \x20 %c_off = mul i64 %bz64, %sc\n\
         \x20 %ta_nz = icmp ne i32 %ta, 0\n\
         \x20 %tb_nz = icmp ne i32 %tb, 0\n\
         \x20 %lda64 = zext i32 %lda to i64\n\
         \x20 %ldb64 = zext i32 %ldb to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %tid_d4 = lshr i32 %tid, 2\n\
         \x20 %tid_m4 = and i32 %tid, 3\n\
         \x20 %kq_c = shl i32 %tid_m4, 3\n\
         \x20 %tid_m64 = and i32 %tid, 63\n\
         \x20 %tid_d64 = lshr i32 %tid, 6\n\
         \x20 %kq_s = shl i32 %tid_d64, 3\n\
         \x20 %a_row = select i1 %ta_nz, i32 %tid_d4, i32 %tid_m64\n\
         \x20 %a_kq = select i1 %ta_nz, i32 %kq_c, i32 %kq_s\n\
         \x20 %b_col = select i1 %tb_nz, i32 %tid_m64, i32 %tid_d4\n\
         \x20 %b_kq = select i1 %tb_nz, i32 %kq_s, i32 %kq_c\n\
         \x20 %a_row_g = add i32 %row_base, %a_row\n\
         \x20 %a_row_ok = icmp ult i32 %a_row_g, %m\n\
         \x20 %a_row_g64 = zext i32 %a_row_g to i64\n\
         \x20 %a_row_ld = mul i64 %a_row_g64, %lda64\n\
         \x20 %b_col_g = add i32 %col_base, %b_col\n\
         \x20 %b_col_ok = icmp ult i32 %b_col_g, %n\n\
         \x20 %b_col_g64 = zext i32 %b_col_g to i64\n\
         \x20 %b_col_ld = mul i64 %b_col_g64, %ldb64\n\
         \x20 %a_st_row = mul i32 %a_row, {rs}\n\
         \x20 %a_st_idx = add i32 %a_st_row, %a_kq\n\
         \x20 %b_st_row = mul i32 %b_col, {rs}\n\
         \x20 %b_st_idx = add i32 %b_st_row, %b_kq\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl i32 %lg, 2\n\
         \x20 %w_and1 = and i32 %wave, 1\n\
         \x20 %wm = shl i32 %w_and1, 5\n\
         \x20 %w_shr1 = lshr i32 %wave, 1\n\
         \x20 %wn = shl i32 %w_shr1, 5\n",
        rs = TILE_LDS_ROW
    );
    for (tag, base, off) in [("a0", "%wm", 0), ("a1", "%wm", 16), ("b0", "%wn", 0), ("b1", "%wn", 16)] {
        let _ = write!(
            out,
            "  %{tag}_r0 = add i32 {base}, %l16\n  %{tag}_r = add i32 %{tag}_r0, {off}\n  \
             %{tag}_rs = mul i32 %{tag}_r, {rs}\n  %{tag}_idx = add i32 %{tag}_rs, %lk\n",
            rs = TILE_LDS_ROW
        );
    }

    // Global -> register staging of one 64x32 (A) and 32x64 (B) K-slab: 8 K values per thread,
    // zero-filled out of bounds (indices clamped so no load ever leaves the operand).
    let emit_stage = |out: &mut String, pfx: &str, kbase: &str| {
        for (op, base, off, kq, line_ok, line_ld, gidx, tr) in [
            ("a", "%A", "%a_off", "%a_kq", "%a_row_ok", "%a_row_ld", "%a_row_g64", "%ta_nz"),
            ("b", "%B", "%b_off", "%b_kq", "%b_col_ok", "%b_col_ld", "%b_col_g64", "%tb_nz"),
        ] {
            let ld = if op == "a" { "%lda64" } else { "%ldb64" };
            for e in 0..8 {
                let v = format!("{pfx}{op}{e}");
                let _ = write!(
                    out,
                    "  %{v}_kl = add i32 {kq}, {e}\n  %{v}_k = add i32 {kbase}, %{v}_kl\n  \
                     %{v}_kok = icmp ult i32 %{v}_k, %k\n  %{v}_ok = and i1 {line_ok}, %{v}_kok\n  \
                     %{v}_k64 = zext i32 %{v}_k to i64\n  %{v}_ic = add i64 {line_ld}, %{v}_k64\n  \
                     %{v}_ks = mul i64 %{v}_k64, {ld}\n  %{v}_is = add i64 %{v}_ks, {gidx}\n"
                );
                // Contiguous-K indexing when (A && trans_a) or (B && !trans_b).
                if op == "a" {
                    let _ = writeln!(out, "  %{v}_i0 = select i1 {tr}, i64 %{v}_ic, i64 %{v}_is");
                } else {
                    let _ = writeln!(out, "  %{v}_i0 = select i1 {tr}, i64 %{v}_is, i64 %{v}_ic");
                }
                let _ = write!(
                    out,
                    "  %{v}_i1 = add i64 %{v}_i0, {off}\n  %{v}_i = select i1 %{v}_ok, i64 %{v}_i1, i64 {off}\n  \
                     %{v}_p = getelementptr inbounds {st}, ptr addrspace(1) {base}, i64 %{v}_i\n  \
                     %{v}_ld = load {st}, ptr addrspace(1) %{v}_p, align 2\n  \
                     %{v}_val = select i1 %{v}_ok, {st} %{v}_ld, {st} {zero}\n"
                );
            }
            for half in 0..2 {
                let h = format!("{pfx}{op}h{half}");
                let _ = writeln!(out, "  %{h}_v0 = insertelement <4 x {st}> poison, {st} %{pfx}{op}{}_val, i32 0", 4 * half);
                for lane in 1..4 {
                    let _ = writeln!(
                        out,
                        "  %{h}_v{lane} = insertelement <4 x {st}> %{h}_v{}, {st} %{pfx}{op}{}_val, i32 {lane}",
                        lane - 1,
                        4 * half + lane
                    );
                }
            }
        }
    };
    // Register -> LDS store of a staged slab into the buffer starting at element `buf_off`.
    let emit_lds_store = |out: &mut String, pfx: &str, buf_off: &str| {
        for op in ["a", "b"] {
            for half in 0..2 {
                let h = format!("{pfx}{op}h{half}");
                let _ = write!(
                    out,
                    "  %{h}_si0 = add i32 %{op}_st_idx, {buf_off}\n  %{h}_si = add i32 %{h}_si0, {}\n  \
                     %{h}_sp = getelementptr inbounds {st}, ptr addrspace(3) @{name}.lds_{op}, i32 %{h}_si\n  \
                     store <4 x {st}> %{h}_v3, ptr addrspace(3) %{h}_sp, align 8\n",
                    4 * half
                );
            }
        }
    };
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";

    // Prologue: stage K-slab 0 into buffer 0.
    emit_stage(out, "p", "0");
    emit_lds_store(out, "p", "0");
    out.push_str(barrier);
    out.push_str("  br label %kloop\n\nkloop:\n  %k0 = phi i32 [ 0, %entry ], [ %k0n, %kbody ]\n");
    out.push_str("  %buf = phi i32 [ 0, %entry ], [ %bufn, %kbody ]\n");
    for acc in ["00", "01", "10", "11"] {
        let _ = writeln!(
            out,
            "  %acc{acc} = phi <4 x float> [ zeroinitializer, %entry ], [ %n{acc}, %kbody ]"
        );
    }
    out.push_str("  %kdone = icmp uge i32 %k0, %k\n  br i1 %kdone, label %epi, label %kbody\n\nkbody:\n");
    // Issue the next slab's global loads first so their latency overlaps the MFMA work below.
    let _ = writeln!(out, "  %k0n = add i32 %k0, {TILE_BK}");
    emit_stage(out, "n", "%k0n");
    let _ = writeln!(out, "  %buf_off = mul i32 %buf, {TILE_LDS_BUF_ELEMS}");

    let (intr, opty) = match prec {
        TilePrec::F16 => ("llvm.amdgcn.mfma.f32.16x16x16f16", "<4 x half>"),
        TilePrec::Bf16(Bf16OperandAbi::I16) => ("llvm.amdgcn.mfma.f32.16x16x16bf16.1k", "<4 x i16>"),
        TilePrec::Bf16(Bf16OperandAbi::Bfloat) => {
            ("llvm.amdgcn.mfma.f32.16x16x16bf16.1k", "<4 x bfloat>")
        }
    };
    let bfloat = matches!(prec, TilePrec::Bf16(Bf16OperandAbi::Bfloat));
    let mut cur = ["%acc00", "%acc01", "%acc10", "%acc11"].map(str::to_owned);
    for ks in [0u32, 16] {
        for (tag, lds) in [("a0", "a"), ("a1", "a"), ("b0", "b"), ("b1", "b")] {
            let f = format!("{tag}k{ks}");
            let _ = write!(
                out,
                "  %{f}_i0 = add i32 %{tag}_idx, %buf_off\n  %{f}_i = add i32 %{f}_i0, {ks}\n  \
                 %{f}_fp = getelementptr inbounds {st}, ptr addrspace(3) @{name}.lds_{lds}, i32 %{f}_i\n  \
                 %{f}_f = load <4 x {st}>, ptr addrspace(3) %{f}_fp, align 8\n"
            );
            if bfloat {
                let _ = writeln!(out, "  %{f}_fb = bitcast <4 x i16> %{f}_f to <4 x bfloat>");
            }
        }
        let frag = |tag: &str| {
            if bfloat {
                format!("%{tag}k{ks}_fb")
            } else {
                format!("%{tag}k{ks}_f")
            }
        };
        for (slot, (acc, a, b)) in [("00", "a0", "b0"), ("01", "a0", "b1"), ("10", "a1", "b0"), ("11", "a1", "b1")]
            .into_iter()
            .enumerate()
        {
            let dst = if ks == 16 { format!("%n{acc}") } else { format!("%m{acc}") };
            let _ = writeln!(
                out,
                "  {dst} = call <4 x float> @{intr}({opty} {}, {opty} {}, <4 x float> {}, i32 0, i32 0, i32 0)",
                frag(a),
                frag(b),
                cur[slot]
            );
            cur[slot] = dst;
        }
    }
    // Store the prefetched slab into the other buffer; one barrier per K-slab suffices because
    // every wave finished reading the buffer being overwritten before the previous barrier.
    out.push_str("  %bufn = xor i32 %buf, 1\n");
    let _ = writeln!(out, "  %nbuf_off = mul i32 %bufn, {TILE_LDS_BUF_ELEMS}");
    emit_lds_store(out, "n", "%nbuf_off");
    out.push_str(barrier);
    out.push_str(
        "  br label %kloop\n\nepi:\n  \
         %beta_nz = fcmp une float %beta, 0.0\n  %of32 = icmp ne i32 %out_f32, 0\n  \
         %row_w = add i32 %row_base, %wm\n  %col_w = add i32 %col_base, %wn\n  %lg4 = shl i32 %lg, 2\n",
    );

    let mut first = true;
    let mut prev_next = String::new();
    for (acc, tm, tn) in [("00", 0, 0), ("01", 0, 16), ("10", 16, 0), ("11", 16, 16)] {
        for e in 0..4 {
            let t = format!("{acc}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_next}:");
            }
            first = false;
            let _ = write!(
                out,
                "  %r{t}a = add i32 %row_w, {roff}\n  %r{t} = add i32 %r{t}a, %lg4\n  \
                 %c{t}a = add i32 %col_w, {tn}\n  %c{t} = add i32 %c{t}a, %l16\n  \
                 %rok{t} = icmp ult i32 %r{t}, %m\n  %cok{t} = icmp ult i32 %c{t}, %n\n  \
                 %ok{t} = and i1 %rok{t}, %cok{t}\n  br i1 %ok{t}, label %st{t}, label %nx{t}\n\
                 st{t}:\n  %v{t}r = extractelement <4 x float> %acc{acc}, i32 {e}\n  \
                 %v{t} = fmul float %v{t}r, %alpha\n  %r{t}64 = zext i32 %r{t} to i64\n  \
                 %c{t}64 = zext i32 %c{t} to i64\n  %ci{t}a = mul i64 %c{t}64, %ldc64\n  \
                 %ci{t}b = add i64 %ci{t}a, %r{t}64\n  %ci{t} = add i64 %ci{t}b, %c_off\n  \
                 br i1 %of32, label %sf{t}, label %sh{t}\n\
                 sf{t}:\n  %pf{t} = getelementptr inbounds float, ptr addrspace(1) %C, i64 %ci{t}\n  \
                 %of{t} = load float, ptr addrspace(1) %pf{t}, align 4\n  \
                 %ff{t} = call float @llvm.fma.f32(float %beta, float %of{t}, float %v{t})\n  \
                 %wf{t} = select i1 %beta_nz, float %ff{t}, float %v{t}\n  \
                 store float %wf{t}, ptr addrspace(1) %pf{t}, align 4\n  br label %nx{t}\n\
                 sh{t}:\n  %ph{t} = getelementptr inbounds {st}, ptr addrspace(1) %C, i64 %ci{t}\n  \
                 %oh{t} = load {st}, ptr addrspace(1) %ph{t}, align 2\n",
                // D[i = 4 * (lane / 16) + e][j = lane % 16]: element `e` selects the row.
                roff = tm + e,
            );
            match prec {
                TilePrec::F16 => {
                    let _ = write!(
                        out,
                        "  %ohf{t} = fpext half %oh{t} to float\n  \
                         %fh{t} = call float @llvm.fma.f32(float %beta, float %ohf{t}, float %v{t})\n  \
                         %wh{t} = select i1 %beta_nz, float %fh{t}, float %v{t}\n  \
                         %hh{t} = fptrunc float %wh{t} to half\n  \
                         store half %hh{t}, ptr addrspace(1) %ph{t}, align 2\n  br label %nx{t}\n"
                    );
                }
                TilePrec::Bf16(_) => {
                    let _ = write!(
                        out,
                        "  %ohz{t} = zext i16 %oh{t} to i32\n  %ohs{t} = shl i32 %ohz{t}, 16\n  \
                         %ohf{t} = bitcast i32 %ohs{t} to float\n  \
                         %fh{t} = call float @llvm.fma.f32(float %beta, float %ohf{t}, float %v{t})\n  \
                         %wh{t} = select i1 %beta_nz, float %fh{t}, float %v{t}\n  \
                         %wb{t} = bitcast float %wh{t} to i32\n  %wl{t}a = lshr i32 %wb{t}, 16\n  \
                         %wl{t} = and i32 %wl{t}a, 1\n  %wr{t}a = add i32 %wb{t}, 32767\n  \
                         %wr{t} = add i32 %wr{t}a, %wl{t}\n  %wn{t}c = fcmp uno float %wh{t}, 0.0\n  \
                         %wq{t} = select i1 %wn{t}c, i32 2143289344, i32 %wr{t}\n  \
                         %ws{t} = lshr i32 %wq{t}, 16\n  %wt{t} = trunc i32 %ws{t} to i16\n  \
                         store i16 %wt{t}, ptr addrspace(1) %ph{t}, align 2\n  br label %nx{t}\n"
                    );
                }
            }
            prev_next = format!("nx{t}");
        }
    }
    let _ = writeln!(out, "{prev_next}:\n  ret void\n}}\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::validate_llvm_ir;

    #[test]
    fn tile_module_request_detection_handles_whitespace_and_nul() {
        assert!(is_tile_gemm_module_request(b"; AMDA_TILE_GEMM_MODULE\0"));
        assert!(is_tile_gemm_module_request(b"  \n; AMDA_TILE_GEMM_MODULE v1"));
        assert!(!is_tile_gemm_module_request(b".version 7.8"));
        assert!(!is_tile_gemm_module_request(b""));
    }

    #[test]
    fn tile_module_emits_mfma_kernels_only_on_cdna() {
        assert!(emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx1100, None).is_none());
        let ir = emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx942, Some(Bf16OperandAbi::I16))
            .expect("gfx942 module");
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16"));
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16bf16.1k"));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMM_F16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMM_BF16}(")));
        validate_llvm_ir(&ir).expect("tile module validates");

        let ir908 = emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx908, Some(Bf16OperandAbi::I16))
            .expect("gfx908 module");
        assert!(!ir908.contains(TILE_GEMM_BF16));
        validate_llvm_ir(&ir908).expect("gfx908 tile module validates");

        let irb = emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx90a, Some(Bf16OperandAbi::Bfloat))
            .expect("gfx90a module");
        assert!(irb.contains("<4 x bfloat>"));
        validate_llvm_ir(&irb).expect("bfloat tile module validates");
    }

    #[test]
    fn tile_kernel_args_match_ptx_gemm_abi() {
        let args = tile_gemm_kernel_args();
        let offsets: Vec<u32> = args.iter().map(|a| a.offset).collect();
        assert_eq!(
            offsets,
            vec![0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84, 88]
        );
        let meta = tile_gemm_kernel_metadata(TILE_GEMM_F16);
        assert_eq!(meta.kernarg_segment_size, 96);
        assert_eq!(meta.group_segment_fixed_size, 18432);
        assert_eq!(meta.symbol, "amda_tile_gemm_f16.kd");
    }
}

