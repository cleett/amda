//! Native CDNA FP32 Matrix-Core (`v_mfma_f32_16x16x4_f32`) Split-K GEMM and fast flat reduction.
//!
//! Emits LLVM AMDGPU IR for CDNA (`gfx908`, `gfx90a`, `gfx942`, `gfx950`) as a standalone
//! lazily-JIT-compiled module (`; AMDA_F32_MFMA_MODULE`) cached in [`crate::ArtifactCache`] so
//! adding or tuning it never bumps `TILE_GEMM_AOT_TAG` or invalidates `core_builtin.amda-aot`.
//!
//! Kernels (`; AMDA_F32_MFMA_MODULE v4`):
//! * `amda_f32_mfma_gemm_64x64_splitk` — `64×64` output tile, `BK = 16`, 4 Wave64s (256 threads),
//!   double-buffered `16 KiB` LDS, branchless single-basic-block full-tile `TN` & `NN` software-
//!   pipelined `<4 x float>` loops, 2-stage software-pipelined all-layouts `v4` loop, generic
//!   scalar tail, single-pass multi-XCD coherent `sc0 sc1` Split-K reduction (`0` Pass-2 launches),
//!   and `alpha * AB + beta * C` epilogue.
//! * `amda_f32_mfma_m16x128_splitk` — skinny `16×128` (`m <= 16`) LoRA contraction kernel, `1×4`
//!   Wave64s (`100%` wave utilization), branchless 1-basic-block full-tile 2-stage software-
//!   pipelined loops across all 4 `(trans_a, trans_b)` modes (`1` float small + `2 × <4 x float>`
//!   wide loads per thread in flight across all 8 MFMAs), and single-pass multi-XCD Split-K.
//! * `amda_f32_mfma_128xn16_splitk` — skinny `128×16` (`n <= 16`) LoRA adapter-gradient kernel,
//!   `4×1` Wave64s (`100%` wave utilization), branchless 1-basic-block full-tile 2-stage software-
//!   pipelined loops across all 4 `(trans_a, trans_b)` modes, and single-pass multi-XCD Split-K.
//! * `amda_f32_splitk_reduce_flat` — 1-Wave64/WG (`64` threads) Pass-2 fallback reduction when
//!   `n_tiles > 4096` or `flags` is null.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the FP32 MFMA module.
pub const F32_MFMA_MODULE_SENTINEL: &str = "; AMDA_F32_MFMA_MODULE";
/// Artifact-cache key tag for [`emit_f32_mfma_module_llvm_ir`].
pub const F32_MFMA_CACHE_TAG: &[u8] = b"; AMDA_F32_MFMA_MODULE v4";
/// Kernel name for the `64×64` FP32 MFMA Split-K GEMM.
pub const F32_MFMA_GEMM_64X64_SPLITK: &str = "amda_f32_mfma_gemm_64x64_splitk";
/// Kernel name for the skinny `16×128` (`m <= 16`) FP32 MFMA Split-K GEMM.
pub const F32_MFMA_GEMM_M16X128_SPLITK: &str = "amda_f32_mfma_m16x128_splitk";
/// Kernel name for the skinny `128×16` (`n <= 16`) FP32 MFMA Split-K GEMM.
pub const F32_MFMA_GEMM_128XN16_SPLITK: &str = "amda_f32_mfma_128xn16_splitk";
/// Kernel name for the specialized FP32 flat Split-K reduction.
pub const F32_SPLITK_REDUCE_FLAT: &str = "amda_f32_splitk_reduce_flat";
/// Threads per workgroup for the FP32 MFMA GEMM kernels.
pub const F32_MFMA_BLOCK_THREADS: u32 = 256;
/// Threads per workgroup for [`F32_SPLITK_REDUCE_FLAT`].
pub const F32_SPLITK_REDUCE_THREADS: u32 = 64;
/// Output tile edge (`M` and `N`) for [`F32_MFMA_GEMM_64X64_SPLITK`].
pub const F32_MFMA_TILE_MN: u32 = 64;
/// Static LDS bytes used by [`F32_MFMA_GEMM_64X64_SPLITK`] (`2 × 2 × 64 × 16 × 4 B`).
pub const F32_MFMA_LDS_BYTES: u32 = 16 * 1024;
/// Static LDS bytes used by the skinny `16×128` and `128×16` kernels (`2 × (256 + 2048) × 4 B`).
pub const F32_MFMA_SKINNY16_LDS_BYTES: u32 = 18 * 1024;
/// Kernarg size for the FP32 MFMA GEMM kernels (16 args, 84 B rounded to 88 B).
pub const F32_MFMA_GEMM_KERNARG_BYTES: u32 = 88;
/// Kernarg size for [`F32_SPLITK_REDUCE_FLAT`] (8 args, 40 B).
pub const F32_SPLITK_REDUCE_KERNARG_BYTES: u32 = 40;
/// Number of kernels exported by the FP32 MFMA module.
pub const F32_MFMA_KERNEL_COUNT: usize = 4;

const F32_MFMA_DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-",
    "p7:160:256:256:32-p8:128:128-p9:192:256:256:32-i64:64-v16:16-v24:32-",
    "v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-",
    "n32:64-S32-A5-G1-ni:7:8:9"
);

const BARRIER_IR: &str = "  fence syncscope(\"workgroup\") release\n\
                          \x20 call void @llvm.amdgcn.s.barrier()\n\
                          \x20 fence syncscope(\"workgroup\") acquire\n";

/// Returns `true` when `data` (optionally NUL terminated) requests the FP32 MFMA module.
pub fn is_f32_mfma_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(F32_MFMA_MODULE_SENTINEL.as_bytes())
}

/// Returns `true` if `target` has CDNA matrix cores supporting `v_mfma_f32_16x16x4_f32`.
pub const fn f32_mfma_supported(target: IsaTarget) -> bool {
    matches!(
        target,
        IsaTarget::Gfx908 | IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950
    )
}

fn buf_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 8,
        value_kind: ValueKind::GlobalBuffer,
    }
}

fn byval_arg(name: &str, offset: u32, size: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size,
        value_kind: ValueKind::ByValue,
    }
}

/// Kernel argument layout shared by all three FP32 MFMA Split-K GEMM kernels (`88 B`).
pub fn f32_mfma_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        buf_arg("A", 0),
        buf_arg("B", 8),
        buf_arg("Out", 16),
        buf_arg("ws", 24),
        buf_arg("flags", 32),
        byval_arg("m", 40, 4),
        byval_arg("n", 44, 4),
        byval_arg("k", 48, 4),
        byval_arg("lda", 52, 4),
        byval_arg("ldb", 56, 4),
        byval_arg("ldc", 60, 4),
        byval_arg("trans_a", 64, 4),
        byval_arg("trans_b", 68, 4),
        byval_arg("split_k", 72, 4),
        byval_arg("alpha", 76, 4),
        byval_arg("beta", 80, 4),
    ]
}

/// Kernel argument layout for [`F32_SPLITK_REDUCE_FLAT`] (`40 B`).
pub fn f32_splitk_reduce_flat_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        buf_arg("ws", 0),
        buf_arg("C", 8),
        byval_arg("m", 16, 4),
        byval_arg("n", 20, 4),
        byval_arg("ldc", 24, 4),
        byval_arg("split_k", 28, 4),
        byval_arg("alpha", 32, 4),
        byval_arg("beta", 36, 4),
    ]
}

/// Metadata list for every kernel emitted by [`emit_f32_mfma_module_llvm_ir`].
pub fn f32_mfma_module_kernel_metadata_list() -> Vec<KernelMetadata> {
    let gemm_meta = |name: &str, lds_bytes: u32| KernelMetadata {
        name: name.to_owned(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: F32_MFMA_GEMM_KERNARG_BYTES,
        group_segment_fixed_size: lds_bytes,
        private_segment_fixed_size: 0,
        wavefront_size: 64,
        max_flat_workgroup_size: F32_MFMA_BLOCK_THREADS,
        args: f32_mfma_gemm_kernel_args(),
    };
    vec![
        gemm_meta(F32_MFMA_GEMM_64X64_SPLITK, F32_MFMA_LDS_BYTES),
        gemm_meta(F32_MFMA_GEMM_M16X128_SPLITK, F32_MFMA_SKINNY16_LDS_BYTES),
        gemm_meta(F32_MFMA_GEMM_128XN16_SPLITK, F32_MFMA_SKINNY16_LDS_BYTES),
        KernelMetadata {
            name: F32_SPLITK_REDUCE_FLAT.to_owned(),
            symbol: format!("{F32_SPLITK_REDUCE_FLAT}.kd"),
            kernarg_segment_size: F32_SPLITK_REDUCE_KERNARG_BYTES,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: F32_SPLITK_REDUCE_THREADS,
            args: f32_splitk_reduce_flat_kernel_args(),
        },
    ]
}

/// Emits the complete CDNA FP32 MFMA LLVM IR module for `target`, or `None` on non-CDNA targets.
pub fn emit_f32_mfma_module_llvm_ir(target: IsaTarget) -> Option<String> {
    if !f32_mfma_supported(target) {
        return None;
    }
    let mut out = String::with_capacity(192 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_f32_mfma'");
    let _ = writeln!(out, "target datalayout = \"{F32_MFMA_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare i32 @llvm.umin.i32(i32, i32) #1\n\
         declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float, float, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\n",
    );
    emit_f32_mfma_gemm_64x64_splitk(&mut out, F32_MFMA_GEMM_64X64_SPLITK);
    emit_f32_mfma_skinny16_splitk(&mut out, F32_MFMA_GEMM_M16X128_SPLITK, true);
    emit_f32_mfma_skinny16_splitk(&mut out, F32_MFMA_GEMM_128XN16_SPLITK, false);
    emit_f32_splitk_reduce_flat(&mut out, F32_SPLITK_REDUCE_FLAT);
    out.push_str(
        "attributes #0 = { nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" }\n\
         attributes #1 = { nounwind readnone speculatable willreturn }\n\
         attributes #2 = { convergent nounwind }\n\
         attributes #3 = { convergent nounwind readnone willreturn }\n\
         attributes #4 = { nounwind \"amdgpu-flat-work-group-size\"=\"64,64\" \"amdgpu-waves-per-eu\"=\"4,8\" }\n",
    );
    Some(out)
}

/// Emits the 16 `v_mfma_f32_16x16x4_f32` instructions for one `BK = 16` slab of `64×64`.
fn emit_mfma_bk16_slab(
    out: &mut String,
    name: &str,
    tag: &str,
    buf_off_sym: &str,
    acc_in: &[[String; 2]; 2],
    acc_out_prefix: &str,
) {
    let _ = write!(
        out,
        "  %{tag}_la = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_a, i32 {buf_off_sym}\n\
         \x20 %{tag}_lb = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_b, i32 {buf_off_sym}\n"
    );
    for mi in 0..2u32 {
        let _ = write!(
            out,
            "  %{tag}_ap_0_{mi} = getelementptr inbounds float, ptr addrspace(3) %{tag}_la, i32 %aoff_{mi}_0\n\
             \x20 %{tag}_af_0_{mi} = load float, ptr addrspace(3) %{tag}_ap_0_{mi}, align 4\n"
        );
    }
    for ni in 0..2u32 {
        let _ = write!(
            out,
            "  %{tag}_bp_0_{ni} = getelementptr inbounds float, ptr addrspace(3) %{tag}_lb, i32 %boff_{ni}_0\n\
             \x20 %{tag}_bf_0_{ni} = load float, ptr addrspace(3) %{tag}_bp_0_{ni}, align 4\n"
        );
    }
    let mut cur = acc_in.clone();
    for ks in 0..4u32 {
        if ks + 1 < 4 {
            let kn = ks + 1;
            for mi in 0..2u32 {
                let _ = write!(
                    out,
                    "  %{tag}_ap_{kn}_{mi} = getelementptr inbounds float, ptr addrspace(3) %{tag}_la, i32 %aoff_{mi}_{kn}\n\
                     \x20 %{tag}_af_{kn}_{mi} = load float, ptr addrspace(3) %{tag}_ap_{kn}_{mi}, align 4\n"
                );
            }
            for ni in 0..2u32 {
                let _ = write!(
                    out,
                    "  %{tag}_bp_{kn}_{ni} = getelementptr inbounds float, ptr addrspace(3) %{tag}_lb, i32 %boff_{ni}_{kn}\n\
                     \x20 %{tag}_bf_{kn}_{ni} = load float, ptr addrspace(3) %{tag}_bp_{kn}_{ni}, align 4\n"
                );
            }
        }
        for (mi, cur_row) in cur.iter_mut().enumerate() {
            for (ni, cur_slot) in cur_row.iter_mut().enumerate() {
                let dst = if ks == 3 {
                    format!("%{acc_out_prefix}{mi}{ni}")
                } else {
                    format!("%{tag}_m{ks}_{mi}{ni}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float %{tag}_af_{ks}_{mi}, float %{tag}_bf_{ks}_{ni}, <4 x float> {}, i32 0, i32 0, i32 0)",
                    cur_slot
                );
                *cur_slot = dst;
            }
        }
    }
}

/// Emits 4 bank-conflict-free XOR-swizzled `ds_write_b32` stores from a `<4 x float>` unit-K load.
fn emit_tn_lds_store(
    out: &mut String,
    lds_sym: &str,
    tag: &str,
    vec_sym: &str,
    buf_off_sym: &str,
    w_offs: [&str; 4],
) {
    let _ = writeln!(
        out,
        "  %{tag}_lb = getelementptr inbounds float, ptr addrspace(3) @{lds_sym}, i32 {buf_off_sym}"
    );
    for (i, off) in w_offs.iter().enumerate() {
        let _ = write!(
            out,
            "  %{tag}_e{i} = extractelement <4 x float> {vec_sym}, i32 {i}\n\
             \x20 %{tag}_p{i} = getelementptr inbounds float, ptr addrspace(3) %{tag}_lb, i32 {off}\n\
             \x20 store float %{tag}_e{i}, ptr addrspace(3) %{tag}_p{i}, align 4\n"
        );
    }
}

/// Descriptor for a `64 × 16` global-to-register `<4 x float>` load (with boundary predication).
struct Vec64LoadSpec<'a> {
    ptr_sym: &'a str,
    unit_k_sym: &'a str,
    r_ok_sym: &'a str,
    r_mul_sym: &'a str,
    tk064_sym: &'a str,
    n_ok_sym: &'a str,
    nk64_sym: &'a str,
    ld64_sym: &'a str,
    n64_sym: &'a str,
}

fn emit_v4_load_64x16(out: &mut String, tag: &str, k64_sym: &str, spec: &Vec64LoadSpec<'_>) {
    let _ = write!(
        out,
        "  br i1 {uk}, label %{tag}_uk, label %{tag}_ud\n\
         {tag}_uk:\n\
         \x20 br i1 {rok}, label %{tag}_uk_ld, label %{tag}_uk_j\n\
         {tag}_uk_ld:\n\
         \x20 %{tag}_ukk = add i64 {k64_sym}, {tk0}\n\
         \x20 %{tag}_uki = add i64 {rmul}, %{tag}_ukk\n\
         \x20 %{tag}_ukp = getelementptr inbounds float, ptr addrspace(1) {ptr}, i64 %{tag}_uki\n\
         \x20 %{tag}_uklv = load <4 x float>, ptr addrspace(1) %{tag}_ukp, align 16\n\
         \x20 br label %{tag}_uk_j\n\
         {tag}_uk_j:\n\
         \x20 %{tag}_ukv = phi <4 x float> [ zeroinitializer, %{tag}_uk ], [ %{tag}_uklv, %{tag}_uk_ld ]\n\
         \x20 br label %{tag}_done\n\
         {tag}_ud:\n\
         \x20 br i1 {nok}, label %{tag}_ud_ld, label %{tag}_ud_j\n\
         {tag}_ud_ld:\n\
         \x20 %{tag}_udk = add i64 {k64_sym}, {nk}\n\
         \x20 %{tag}_udm = mul i64 %{tag}_udk, {ld}\n\
         \x20 %{tag}_udi = add i64 %{tag}_udm, {n64}\n\
         \x20 %{tag}_udp = getelementptr inbounds float, ptr addrspace(1) {ptr}, i64 %{tag}_udi\n\
         \x20 %{tag}_udlv = load <4 x float>, ptr addrspace(1) %{tag}_udp, align 16\n\
         \x20 br label %{tag}_ud_j\n\
         {tag}_ud_j:\n\
         \x20 %{tag}_udv = phi <4 x float> [ zeroinitializer, %{tag}_ud ], [ %{tag}_udlv, %{tag}_ud_ld ]\n\
         \x20 br label %{tag}_done\n\
         {tag}_done:\n\
         \x20 %{tag}_v = phi <4 x float> [ %{tag}_ukv, %{tag}_uk_j ], [ %{tag}_udv, %{tag}_ud_j ]\n",
        uk = spec.unit_k_sym,
        rok = spec.r_ok_sym,
        tk0 = spec.tk064_sym,
        rmul = spec.r_mul_sym,
        ptr = spec.ptr_sym,
        nok = spec.n_ok_sym,
        nk = spec.nk64_sym,
        ld = spec.ld64_sym,
        n64 = spec.n64_sym,
    );
}

fn emit_v4_store_64x16_lds(
    out: &mut String,
    lds_sym: &str,
    tag: &str,
    vec_sym: &str,
    buf_off_sym: &str,
    unit_k_sym: &str,
) {
    let _ = writeln!(out, "  br i1 {unit_k_sym}, label %{tag}_uk, label %{tag}_ud\n{tag}_uk:");
    let w_offs = ["%v4_tw0", "%v4_tw1", "%v4_tw2", "%v4_tw3"];
    emit_tn_lds_store(out, lds_sym, &format!("{tag}s"), vec_sym, buf_off_sym, w_offs);
    let _ = write!(
        out,
        "  br label %{tag}_done\n\
         {tag}_ud:\n\
         \x20 %{tag}_lb = getelementptr inbounds float, ptr addrspace(3) @{lds_sym}, i32 {buf_off_sym}\n\
         \x20 %{tag}_sp = getelementptr inbounds float, ptr addrspace(3) %{tag}_lb, i32 %v4_nlds\n\
         \x20 store <4 x float> {vec_sym}, ptr addrspace(3) %{tag}_sp, align 16\n\
         \x20 br label %{tag}_done\n\
         {tag}_done:\n"
    );
}

/// Emits one `16×16` MFMA sub-tile store block (`{cur}` -> `{next}`).
fn emit_subtile_epilogue_store(
    out: &mut String,
    cur: &str,
    next: &str,
    val_sym: &str,
    row_base_sym: &str,
    col_base_sym: &str,
    offsets: (u32, u32),
) {
    let (row_off, col_off) = offsets;
    let _ = write!(
        out,
        "{cur}:\n\
         \x20 %{cur}_r = add i32 {row_base_sym}, {row_off}\n\
         \x20 %{cur}_c = add i32 {col_base_sym}, {col_off}\n\
         \x20 %{cur}_cb = icmp ult i32 %{cur}_c, %n\n\
         \x20 br i1 %{cur}_cb, label %{cur}_chk, label %{next}\n\
         {cur}_chk:\n\
         \x20 %{cur}_r3 = add i32 %{cur}_r, 3\n\
         \x20 %{cur}_rf = icmp ult i32 %{cur}_r3, %m\n\
         \x20 %{cur}_vf = and i1 %{cur}_rf, %vec_st_ok\n\
         \x20 %{cur}_c64 = zext i32 %{cur}_c to i64\n\
         \x20 %{cur}_r64 = zext i32 %{cur}_r to i64\n\
         \x20 %{cur}_co = mul i64 %{cur}_c64, %out_stride64\n\
         \x20 %{cur}_idx = add i64 %{cur}_co, %{cur}_r64\n\
         \x20 %{cur}_p = getelementptr inbounds float, ptr addrspace(1) %out_base, i64 %{cur}_idx\n\
         \x20 br i1 %{cur}_vf, label %{cur}_vec, label %{cur}_sc0\n\
         {cur}_vec:\n\
         \x20 br i1 %do_beta, label %{cur}_vb, label %{cur}_vst\n\
         {cur}_vb:\n\
         \x20 %{cur}_oc = load <4 x float>, ptr addrspace(1) %{cur}_p, align 16\n\
         \x20 %{cur}_bc = fmul <4 x float> %{cur}_oc, %bvec\n\
         \x20 %{cur}_va = fadd <4 x float> {val_sym}, %{cur}_bc\n\
         \x20 br label %{cur}_vst\n\
         {cur}_vst:\n\
         \x20 %{cur}_vo = phi <4 x float> [ {val_sym}, %{cur}_vec ], [ %{cur}_va, %{cur}_vb ]\n\
         \x20 store <4 x float> %{cur}_vo, ptr addrspace(1) %{cur}_p, align 16\n\
         \x20 br label %{next}\n"
    );
    for i in 0..4u32 {
        let nxt_sc = if i + 1 < 4 {
            format!("{cur}_sc{}", i + 1)
        } else {
            next.to_owned()
        };
        let _ = write!(
            out,
            "{cur}_sc{i}:\n\
             \x20 %{cur}_ri{i} = add i32 %{cur}_r, {i}\n\
             \x20 %{cur}_ok{i} = icmp ult i32 %{cur}_ri{i}, %m\n\
             \x20 br i1 %{cur}_ok{i}, label %{cur}_sw{i}, label %{nxt_sc}\n\
             {cur}_sw{i}:\n\
             \x20 %{cur}_v{i} = extractelement <4 x float> {val_sym}, i32 {i}\n\
             \x20 %{cur}_sp{i} = getelementptr inbounds float, ptr addrspace(1) %{cur}_p, i64 {i}\n\
             \x20 br i1 %do_beta, label %{cur}_sb{i}, label %{cur}_sst{i}\n\
             {cur}_sb{i}:\n\
             \x20 %{cur}_soc{i} = load float, ptr addrspace(1) %{cur}_sp{i}, align 4\n\
             \x20 %{cur}_sbc{i} = fmul float %{cur}_soc{i}, %beta\n\
             \x20 %{cur}_sva{i} = fadd float %{cur}_v{i}, %{cur}_sbc{i}\n\
             \x20 br label %{cur}_sst{i}\n\
             {cur}_sst{i}:\n\
             \x20 %{cur}_svo{i} = phi float [ %{cur}_v{i}, %{cur}_sw{i} ], [ %{cur}_sva{i}, %{cur}_sb{i} ]\n\
             \x20 store float %{cur}_svo{i}, ptr addrspace(1) %{cur}_sp{i}, align 4\n\
             \x20 br label %{nxt_sc}\n"
        );
    }
    out.push('\n');
}

/// Emits the multi-XCD coherent (`sc0 sc1`) Single-Pass Split-K write + atomic last-WG reduction
/// (`sp_write` -> `epi_prep` or `exit`), summing slices in deterministic order `0..split_k`.
fn emit_single_pass_splitk_block(
    out: &mut String,
    lds_flag_sym: &str,
    tm_shift: u32,
    tile_floats_shift: u32,
    ef_syms: &[&str],
    out_prefix: &str,
) {
    let num_vecs = ef_syms.len() as u32;
    let tid_floats_shift = match num_vecs {
        2 => 3u32,
        4 => 4u32,
        _ => unreachable!(),
    };
    let tm_mask = (1u32 << tm_shift) - 1;
    let _ = write!(
        out,
        "sp_write:\n\
         \x20 %sp_ak0 = add i32 %k, %k_per_split\n\
         \x20 %sp_ak1 = sub i32 %sp_ak0, 1\n\
         \x20 %sp_act = udiv i32 %sp_ak1, %k_per_split\n\
         \x20 %sp_mp = add i32 %m, {tm_mask}\n\
         \x20 %sp_gx = lshr i32 %sp_mp, {tm_shift}\n\
         \x20 %sp_bygx = mul i32 %by, %sp_gx\n\
         \x20 %sp_tid = add i32 %sp_bygx, %bx\n\
         \x20 %sp_tid64 = zext i32 %sp_tid to i64\n\
         \x20 %sp_sk64 = zext i32 %split_k to i64\n\
         \x20 %sp_tbase = mul i64 %sp_tid64, %sp_sk64\n\
         \x20 %sp_slot = add i64 %sp_tbase, %bz64\n\
         \x20 %sp_soff = shl i64 %sp_slot, {tile_floats_shift}\n\
         \x20 %sp_th64 = zext i32 %tid to i64\n\
         \x20 %sp_toff = shl i64 %sp_th64, {tid_floats_shift}\n\
         \x20 %sp_woff = add i64 %sp_soff, %sp_toff\n\
         \x20 %sp_wp0 = getelementptr inbounds float, ptr addrspace(1) %ws, i64 %sp_woff\n"
    );
    for (idx, ef) in ef_syms.iter().enumerate() {
        if idx == 0 {
            let _ = writeln!(
                out,
                "  store volatile <4 x float> {ef}, ptr addrspace(1) %sp_wp0, align 16"
            );
        } else {
            let off = idx * 4;
            let _ = write!(
                out,
                "  %sp_wp{idx} = getelementptr inbounds float, ptr addrspace(1) %sp_wp0, i64 {off}\n\
                 \x20 store volatile <4 x float> {ef}, ptr addrspace(1) %sp_wp{idx}, align 16\n"
            );
        }
    }
    let _ = write!(
        out,
        "  fence release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 %sp_is0 = icmp eq i32 %tid, 0\n\
         \x20 br i1 %sp_is0, label %sp_t0, label %sp_sync\n\
         sp_t0:\n\
         \x20 %sp_fp = getelementptr inbounds i32, ptr addrspace(1) %flags, i32 %sp_tid\n\
         \x20 %sp_prev = atomicrmw add ptr addrspace(1) %sp_fp, i32 1 acq_rel\n\
         \x20 %sp_arr = add i32 %sp_prev, 1\n\
         \x20 %sp_last_b = icmp eq i32 %sp_arr, %sp_act\n\
         \x20 %sp_last_u = zext i1 %sp_last_b to i32\n\
         \x20 store i32 %sp_last_u, ptr addrspace(3) @{lds_flag_sym}, align 4\n\
         \x20 br i1 %sp_last_b, label %sp_rst, label %sp_sync\n\
         sp_rst:\n\
         \x20 store atomic i32 0, ptr addrspace(1) %sp_fp release, align 4\n\
         \x20 br label %sp_sync\n\
         sp_sync:\n"
    );
    out.push_str(BARRIER_IR);
    let _ = write!(
        out,
        "  %sp_lu = load i32, ptr addrspace(3) @{lds_flag_sym}, align 4\n\
         \x20 %sp_go = icmp ne i32 %sp_lu, 0\n\
         \x20 br i1 %sp_go, label %sp_red_init, label %exit\n\n\
         sp_red_init:\n\
         \x20 fence acquire\n\
         \x20 %sp_r0 = shl i64 %sp_tbase, {tile_floats_shift}\n\
         \x20 %sp_rbase = add i64 %sp_r0, %sp_toff\n\
         \x20 br label %sp_red_loop\n\n\
         sp_red_loop:\n\
         \x20 %sp_s = phi i32 [ 0, %sp_red_init ], [ %sp_sn, %sp_red_loop ]\n"
    );
    for idx in 0..num_vecs {
        let _ = writeln!(
            out,
            "  %sp_a{idx} = phi <4 x float> [ zeroinitializer, %sp_red_init ], [ %{out_prefix}{idx}, %sp_red_loop ]"
        );
    }
    let _ = write!(
        out,
        "  %sp_s64 = zext i32 %sp_s to i64\n\
         \x20 %sp_sadd = shl i64 %sp_s64, {tile_floats_shift}\n\
         \x20 %sp_roff = add i64 %sp_rbase, %sp_sadd\n\
         \x20 %sp_rp0 = getelementptr inbounds float, ptr addrspace(1) %ws, i64 %sp_roff\n"
    );
    for idx in 0..num_vecs {
        if idx == 0 {
            let _ = write!(
                out,
                "  %sp_rv0 = load volatile <4 x float>, ptr addrspace(1) %sp_rp0, align 16\n\
                 \x20 %{out_prefix}0 = fadd <4 x float> %sp_a0, %sp_rv0\n"
            );
        } else {
            let off = idx * 4;
            let _ = write!(
                out,
                "  %sp_rp{idx} = getelementptr inbounds float, ptr addrspace(1) %sp_rp0, i64 {off}\n\
                 \x20 %sp_rv{idx} = load volatile <4 x float>, ptr addrspace(1) %sp_rp{idx}, align 16\n\
                 \x20 %{out_prefix}{idx} = fadd <4 x float> %sp_a{idx}, %sp_rv{idx}\n"
            );
        }
    }
    out.push_str(
        "  %sp_sn = add i32 %sp_s, 1\n\
         \x20 %sp_more = icmp ult i32 %sp_sn, %sp_act\n\
         \x20 br i1 %sp_more, label %sp_red_loop, label %epi_prep\n\n",
    );
}

fn emit_f32_mfma_gemm_64x64_splitk(out: &mut String, name: &str) {
    let _ = write!(
        out,
        "@{name}.lds_a = internal addrspace(3) global [2048 x float] undef, align 16\n\
         @{name}.lds_b = internal addrspace(3) global [2048 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) noalias readonly %A,\n\
         \x20 ptr addrspace(1) noalias readonly %B,\n\
         \x20 ptr addrspace(1) noalias %Out,\n\
         \x20 ptr addrspace(1) noalias %ws,\n\
         \x20 ptr addrspace(1) noalias %flags,\n\
         \x20 i32 %m, i32 %n, i32 %k,\n\
         \x20 i32 %lda, i32 %ldb, i32 %ldc,\n\
         \x20 i32 %trans_a, i32 %trans_b,\n\
         \x20 i32 %split_k, float %alpha, float %beta\n\
         ) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sk_ok = icmp ugt i32 %split_k, 0\n\
         \x20 %k_ok = icmp ugt i32 %k, 0\n\
         \x20 %m_ok = icmp ugt i32 %m, 0\n\
         \x20 %n_ok = icmp ugt i32 %n, 0\n\
         \x20 %ok0 = and i1 %sk_ok, %k_ok\n\
         \x20 %ok1 = and i1 %m_ok, %n_ok\n\
         \x20 %ok = and i1 %ok0, %ok1\n\
         \x20 br i1 %ok, label %chk_split, label %exit\n\n\
         chk_split:\n\
         \x20 %kp0 = add i32 %k, %split_k\n\
         \x20 %kp1 = sub i32 %kp0, 1\n\
         \x20 %kp2 = udiv i32 %kp1, %split_k\n\
         \x20 %kp3 = add i32 %kp2, 15\n\
         \x20 %k_per_split = and i32 %kp3, -16\n\
         \x20 %k_start = mul i32 %bz, %k_per_split\n\
         \x20 %k_end0 = add i32 %k_start, %k_per_split\n\
         \x20 %k_end = call i32 @llvm.umin.i32(i32 %k_end0, i32 %k)\n\
         \x20 %has_work = icmp ult i32 %k_start, %k_end\n\
         \x20 br i1 %has_work, label %setup, label %exit\n\n\
         setup:\n\
         \x20 %tile_m = shl i32 %bx, 6\n\
         \x20 %tile_n = shl i32 %by, 6\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %wm_bit = and i32 %wave, 1\n\
         \x20 %wm = shl i32 %wm_bit, 5\n\
         \x20 %wn_bit = lshr i32 %wave, 1\n\
         \x20 %wn = shl i32 %wn_bit, 5\n\
         \x20 %ll = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lg_odd = and i32 %lg, 1\n\
         \x20 %lg_swz = shl i32 %lg_odd, 4\n\
         \x20 %ta_b = icmp ne i32 %trans_a, 0\n\
         \x20 %tb_b = icmp ne i32 %trans_b, 0\n\
         \x20 %m64 = zext i32 %m to i64\n\
         \x20 %n64 = zext i32 %n to i64\n\
         \x20 %lda64 = zext i32 %lda to i64\n\
         \x20 %ldb64 = zext i32 %ldb to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %ks64 = zext i32 %k_start to i64\n\
         \x20 %tm64 = zext i32 %tile_m to i64\n\
         \x20 %tn64 = zext i32 %tile_n to i64\n\
         \x20 %bz64 = zext i32 %bz to i64\n"
    );

    for (op, base_w) in [("a", "wm"), ("b", "wn")] {
        for idx in 0..2u32 {
            let _ = writeln!(
                out,
                "  %{op}_r0_{idx} = add i32 %{base_w}, {}\n\
                 \x20 %{op}_r1_{idx} = add i32 %{op}_r0_{idx}, %ll\n\
                 \x20 %{op}_rs_{idx} = xor i32 %{op}_r1_{idx}, %lg_swz",
                idx * 16
            );
            for ks in 0..4u32 {
                let k_base = ks * 256;
                let k_xor = ks * 8;
                let _ = write!(
                    out,
                    "  %{op}k_{idx}_{ks} = shl i32 %lg, 6\n\
                     \x20 %{op}kb_{idx}_{ks} = add i32 %{op}k_{idx}_{ks}, {k_base}\n\
                     \x20 %{op}x_{idx}_{ks} = xor i32 %{op}_rs_{idx}, {k_xor}\n\
                     \x20 %{op}off_{idx}_{ks} = add i32 %{op}kb_{idx}_{ks}, %{op}x_{idx}_{ks}\n"
                );
            }
        }
    }

    let _ = write!(
        out,
        "  %rem_k = sub i32 %k_end, %k_start\n\
         \x20 %vec_k_cnt = and i32 %rem_k, -16\n\
         \x20 %vec_k_end = add i32 %k_start, %vec_k_cnt\n\
         \x20 %tb_n = xor i1 %tb_b, true\n\
         \x20 %ta_n = xor i1 %ta_b, true\n\
         \x20 %is_tn = and i1 %ta_b, %tb_n\n\
         \x20 %is_nn = and i1 %ta_n, %tb_n\n\
         \x20 %tm_end = add i32 %tile_m, 64\n\
         \x20 %tn_end = add i32 %tile_n, 64\n\
         \x20 %full_m = icmp ule i32 %tm_end, %m\n\
         \x20 %full_n = icmp ule i32 %tn_end, %n\n\
         \x20 %full_mn = and i1 %full_m, %full_n\n\
         \x20 %lda_m4 = and i32 %lda, 3\n\
         \x20 %ldb_m4 = and i32 %ldb, 3\n\
         \x20 %lda_ok = icmp eq i32 %lda_m4, 0\n\
         \x20 %ldb_ok = icmp eq i32 %ldb_m4, 0\n\
         \x20 %ai = ptrtoint ptr addrspace(1) %A to i64\n\
         \x20 %bi = ptrtoint ptr addrspace(1) %B to i64\n\
         \x20 %ap_m16 = and i64 %ai, 15\n\
         \x20 %bp_m16 = and i64 %bi, 15\n\
         \x20 %ap_ok = icmp eq i64 %ap_m16, 0\n\
         \x20 %bp_ok = icmp eq i64 %bp_m16, 0\n\
         \x20 %vk_ok = icmp uge i32 %rem_k, 16\n\
         \x20 %f1 = and i1 %full_mn, %vk_ok\n\
         \x20 %f2 = and i1 %lda_ok, %ldb_ok\n\
         \x20 %f3 = and i1 %ap_ok, %bp_ok\n\
         \x20 %f_base = and i1 %f2, %f3\n\
         \x20 %f_full = and i1 %f1, %f_base\n\
         \x20 %fast_tn = and i1 %is_tn, %f_full\n\
         \x20 br i1 %fast_tn, label %tn_pro, label %chk_nn\n\n\
         chk_nn:\n\
         \x20 %fast_nn = and i1 %is_nn, %f_full\n\
         \x20 br i1 %fast_nn, label %nn_pro, label %chk_vec4\n\n"
    );

    // -----------------------------------------------------------------------
    // Fast path 1a: branchless full-tile software-pipelined TN
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "tn_pro:\n\
         \x20 %tn_row = lshr i32 %tid, 2\n\
         \x20 %tn_kq = and i32 %tid, 3\n\
         \x20 %tn_k0 = shl i32 %tn_kq, 2\n\
         \x20 %tn_row64 = zext i32 %tn_row to i64\n\
         \x20 %tn_k064 = zext i32 %tn_k0 to i64\n\
         \x20 %tn_arow = add i64 %tm64, %tn_row64\n\
         \x20 %tn_bcol = add i64 %tn64, %tn_row64\n\
         \x20 %tn_aoff0 = mul i64 %tn_arow, %lda64\n\
         \x20 %tn_boff0 = mul i64 %tn_bcol, %ldb64\n\
         \x20 %tn_ak0 = add i64 %ks64, %tn_k064\n\
         \x20 %tn_aidx0 = add i64 %tn_aoff0, %tn_ak0\n\
         \x20 %tn_bidx0 = add i64 %tn_boff0, %tn_ak0\n\
         \x20 %tn_ap0 = getelementptr inbounds float, ptr addrspace(1) %A, i64 %tn_aidx0\n\
         \x20 %tn_bp0 = getelementptr inbounds float, ptr addrspace(1) %B, i64 %tn_bidx0\n\
         \x20 %tn_kx = shl i32 %tn_kq, 3\n\
         \x20 %tn_we = xor i32 %tn_row, %tn_kx\n\
         \x20 %tn_wo = xor i32 %tn_we, 16\n\
         \x20 %tn_kb0 = shl i32 %tn_k0, 6\n\
         \x20 %tn_w0 = add i32 %tn_kb0, %tn_we\n\
         \x20 %tn_w10 = add i32 %tn_kb0, 64\n\
         \x20 %tn_w1 = add i32 %tn_w10, %tn_wo\n\
         \x20 %tn_w20 = add i32 %tn_kb0, 128\n\
         \x20 %tn_w2 = add i32 %tn_w20, %tn_we\n\
         \x20 %tn_w30 = add i32 %tn_kb0, 192\n\
         \x20 %tn_w3 = add i32 %tn_w30, %tn_wo\n\
         \x20 %tn_pa = load <4 x float>, ptr addrspace(1) %tn_ap0, align 16\n\
         \x20 %tn_pb = load <4 x float>, ptr addrspace(1) %tn_bp0, align 16\n"
    );
    let w_offs = ["%tn_w0", "%tn_w1", "%tn_w2", "%tn_w3"];
    emit_tn_lds_store(out, &format!("{name}.lds_a"), "tnpa", "%tn_pa", "0", w_offs);
    emit_tn_lds_store(out, &format!("{name}.lds_b"), "tnpb", "%tn_pb", "0", w_offs);
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %tn_k_next0 = add i32 %k_start, 16\n\
         \x20 %tn_ap_n0 = getelementptr inbounds float, ptr addrspace(1) %tn_ap0, i64 16\n\
         \x20 %tn_bp_n0 = getelementptr inbounds float, ptr addrspace(1) %tn_bp0, i64 16\n\
         \x20 %tn_k_p2_0 = add i32 %tn_k_next0, 16\n\
         \x20 %tn_has_pair = icmp ult i32 %tn_k_p2_0, %vec_k_end\n\
         \x20 br i1 %tn_has_pair, label %tn_pair, label %tn_rem\n\n\
         tn_pair:\n\
         \x20 %tp_k = phi i32 [ %tn_k_next0, %tn_pro ], [ %tp_kn, %tn_pair ]\n\
         \x20 %tp_ap = phi ptr addrspace(1) [ %tn_ap_n0, %tn_pro ], [ %tp_apn, %tn_pair ]\n\
         \x20 %tp_bp = phi ptr addrspace(1) [ %tn_bp_n0, %tn_pro ], [ %tp_bpn, %tn_pair ]\n\
         \x20 %ta00 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n00, %tn_pair ]\n\
         \x20 %ta01 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n01, %tn_pair ]\n\
         \x20 %ta10 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n10, %tn_pair ]\n\
         \x20 %ta11 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n11, %tn_pair ]\n\
         \x20 %tp_na0 = load <4 x float>, ptr addrspace(1) %tp_ap, align 16\n\
         \x20 %tp_nb0 = load <4 x float>, ptr addrspace(1) %tp_bp, align 16\n",
    );
    let tn_acc_in = [
        ["%ta00".to_owned(), "%ta01".to_owned()],
        ["%ta10".to_owned(), "%ta11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "tp0", "0", &tn_acc_in, "tp0_n");
    emit_tn_lds_store(out, &format!("{name}.lds_a"), "tp0a", "%tp_na0", "1024", w_offs);
    emit_tn_lds_store(out, &format!("{name}.lds_b"), "tp0b", "%tp_nb0", "1024", w_offs);
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %tp_ap1 = getelementptr inbounds float, ptr addrspace(1) %tp_ap, i64 16\n\
         \x20 %tp_bp1 = getelementptr inbounds float, ptr addrspace(1) %tp_bp, i64 16\n\
         \x20 %tp_na1 = load <4 x float>, ptr addrspace(1) %tp_ap1, align 16\n\
         \x20 %tp_nb1 = load <4 x float>, ptr addrspace(1) %tp_bp1, align 16\n",
    );
    let tp1_acc_in = [
        ["%tp0_n00".to_owned(), "%tp0_n01".to_owned()],
        ["%tp0_n10".to_owned(), "%tp0_n11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "tp1", "1024", &tp1_acc_in, "tp1_n");
    emit_tn_lds_store(out, &format!("{name}.lds_a"), "tp1a", "%tp_na1", "0", w_offs);
    emit_tn_lds_store(out, &format!("{name}.lds_b"), "tp1b", "%tp_nb1", "0", w_offs);
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %tp_kn = add i32 %tp_k, 32\n\
         \x20 %tp_apn = getelementptr inbounds float, ptr addrspace(1) %tp_ap, i64 32\n\
         \x20 %tp_bpn = getelementptr inbounds float, ptr addrspace(1) %tp_bp, i64 32\n\
         \x20 %tp_kp2 = add i32 %tp_kn, 16\n\
         \x20 %tp_cont = icmp ult i32 %tp_kp2, %vec_k_end\n\
         \x20 br i1 %tp_cont, label %tn_pair, label %tn_rem\n\n\
         tn_rem:\n\
         \x20 %tr_k = phi i32 [ %tn_k_next0, %tn_pro ], [ %tp_kn, %tn_pair ]\n\
         \x20 %tr_ap = phi ptr addrspace(1) [ %tn_ap_n0, %tn_pro ], [ %tp_apn, %tn_pair ]\n\
         \x20 %tr_bp = phi ptr addrspace(1) [ %tn_bp_n0, %tn_pro ], [ %tp_bpn, %tn_pair ]\n\
         \x20 %tr00 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n00, %tn_pair ]\n\
         \x20 %tr01 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n01, %tn_pair ]\n\
         \x20 %tr10 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n10, %tn_pair ]\n\
         \x20 %tr11 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n11, %tn_pair ]\n\
         \x20 %tr_has_one = icmp ult i32 %tr_k, %vec_k_end\n\
         \x20 br i1 %tr_has_one, label %tn_one, label %tn_last0\n\n\
         tn_one:\n\
         \x20 %to_na = load <4 x float>, ptr addrspace(1) %tr_ap, align 16\n\
         \x20 %to_nb = load <4 x float>, ptr addrspace(1) %tr_bp, align 16\n",
    );
    let tr_acc_in = [
        ["%tr00".to_owned(), "%tr01".to_owned()],
        ["%tr10".to_owned(), "%tr11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "tno", "0", &tr_acc_in, "to_n");
    emit_tn_lds_store(out, &format!("{name}.lds_a"), "tnoa", "%to_na", "1024", w_offs);
    emit_tn_lds_store(out, &format!("{name}.lds_b"), "tnob", "%to_nb", "1024", w_offs);
    out.push_str(BARRIER_IR);
    out.push_str("  br label %tn_last1\n\ntn_last0:\n");
    emit_mfma_bk16_slab(out, name, "tnl0", "0", &tr_acc_in, "tl0_n");
    out.push_str("  br label %tn_done\n\ntn_last1:\n");
    let to_acc_in = [
        ["%to_n00".to_owned(), "%to_n01".to_owned()],
        ["%to_n10".to_owned(), "%to_n11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "tnl1", "1024", &to_acc_in, "tl1_n");
    out.push_str(
        "  br label %tn_done\n\n\
         tn_done:\n\
         \x20 %tl_n00 = phi <4 x float> [ %tl0_n00, %tn_last0 ], [ %tl1_n00, %tn_last1 ]\n\
         \x20 %tl_n01 = phi <4 x float> [ %tl0_n01, %tn_last0 ], [ %tl1_n01, %tn_last1 ]\n\
         \x20 %tl_n10 = phi <4 x float> [ %tl0_n10, %tn_last0 ], [ %tl1_n10, %tn_last1 ]\n\
         \x20 %tl_n11 = phi <4 x float> [ %tl0_n11, %tn_last0 ], [ %tl1_n11, %tn_last1 ]\n\
         \x20 %has_tail = icmp ult i32 %vec_k_end, %k_end\n\
         \x20 br i1 %has_tail, label %tn_tail_sync, label %epi\n\n\
         tn_tail_sync:\n",
    );
    out.push_str(BARRIER_IR);
    out.push_str("  br label %gen_loop\n\n");

    // -----------------------------------------------------------------------
    // Fast path 1b: branchless 1-basic-block full-tile NN (`dX = dh @ A` LoRA backward!)
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "nn_pro:\n\
         \x20 %nn_ar0 = shl i32 %tid, 2\n\
         \x20 %nn_arl = and i32 %nn_ar0, 60\n\
         \x20 %nn_ak = lshr i32 %tid, 4\n\
         \x20 %nn_ag = add i32 %tile_m, %nn_arl\n\
         \x20 %nn_ag64 = zext i32 %nn_ag to i64\n\
         \x20 %nn_ak64 = zext i32 %nn_ak to i64\n\
         \x20 %nn_as1 = and i32 %nn_ak, 12\n\
         \x20 %nn_as2 = shl i32 %nn_as1, 1\n\
         \x20 %nn_as3 = and i32 %nn_ak, 1\n\
         \x20 %nn_as4 = shl i32 %nn_as3, 4\n\
         \x20 %nn_as5 = xor i32 %nn_as2, %nn_as4\n\
         \x20 %nn_arx = xor i32 %nn_arl, %nn_as5\n\
         \x20 %nn_akb = shl i32 %nn_ak, 6\n\
         \x20 %nn_alds = add i32 %nn_akb, %nn_arx\n\
         \x20 %nn_br = lshr i32 %tid, 2\n\
         \x20 %nn_bkq = and i32 %tid, 3\n\
         \x20 %nn_bk0 = shl i32 %nn_bkq, 2\n\
         \x20 %nn_br64 = zext i32 %nn_br to i64\n\
         \x20 %nn_bk064 = zext i32 %nn_bk0 to i64\n\
         \x20 %nn_bg = add i64 %tn64, %nn_br64\n\
         \x20 %nn_bmul = mul i64 %nn_bg, %ldb64\n\
         \x20 %nn_bkx = shl i32 %nn_bkq, 3\n\
         \x20 %nn_bwe = xor i32 %nn_br, %nn_bkx\n\
         \x20 %nn_bwo = xor i32 %nn_bwe, 16\n\
         \x20 %nn_bkb = shl i32 %nn_bk0, 6\n\
         \x20 %nn_bw0 = add i32 %nn_bkb, %nn_bwe\n\
         \x20 %nn_bw10 = add i32 %nn_bkb, 64\n\
         \x20 %nn_bw1 = add i32 %nn_bw10, %nn_bwo\n\
         \x20 %nn_bw20 = add i32 %nn_bkb, 128\n\
         \x20 %nn_bw2 = add i32 %nn_bw20, %nn_bwe\n\
         \x20 %nn_bw30 = add i32 %nn_bkb, 192\n\
         \x20 %nn_bw3 = add i32 %nn_bw30, %nn_bwo\n\
         \x20 %nn_ak0 = add i64 %ks64, %nn_ak64\n\
         \x20 %nn_am0 = mul i64 %nn_ak0, %lda64\n\
         \x20 %nn_ai0 = add i64 %nn_am0, %nn_ag64\n\
         \x20 %nn_ap0 = getelementptr inbounds float, ptr addrspace(1) %A, i64 %nn_ai0\n\
         \x20 %nn_pa = load <4 x float>, ptr addrspace(1) %nn_ap0, align 16\n\
         \x20 %nn_bk0g = add i64 %ks64, %nn_bk064\n\
         \x20 %nn_bi0 = add i64 %nn_bmul, %nn_bk0g\n\
         \x20 %nn_bp0 = getelementptr inbounds float, ptr addrspace(1) %B, i64 %nn_bi0\n\
         \x20 %nn_pb = load <4 x float>, ptr addrspace(1) %nn_bp0, align 16\n\
         \x20 %nn_asp0 = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_a, i32 %nn_alds\n\
         \x20 store <4 x float> %nn_pa, ptr addrspace(3) %nn_asp0, align 16\n"
    );
    let nn_b_offs = ["%nn_bw0", "%nn_bw1", "%nn_bw2", "%nn_bw3"];
    emit_tn_lds_store(out, &format!("{name}.lds_b"), "nnpb", "%nn_pb", "0", nn_b_offs);
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %nn_kn0 = add i32 %k_start, 16\n\
         \x20 %nn_more0 = icmp ult i32 %nn_kn0, %vec_k_end\n\
         \x20 br i1 %nn_more0, label %nn_pipe, label %nn_last\n\n\
         nn_pipe:\n\
         \x20 %nn_pk = phi i32 [ %nn_kn0, %nn_pro ], [ %nn_pkn, %nn_pipe ]\n\
         \x20 %nn_pbuf = phi i32 [ 0, %nn_pro ], [ %nn_nbuf, %nn_pipe ]\n\
         \x20 %nna00 = phi <4 x float> [ zeroinitializer, %nn_pro ], [ %nnm00, %nn_pipe ]\n\
         \x20 %nna01 = phi <4 x float> [ zeroinitializer, %nn_pro ], [ %nnm01, %nn_pipe ]\n\
         \x20 %nna10 = phi <4 x float> [ zeroinitializer, %nn_pro ], [ %nnm10, %nn_pipe ]\n\
         \x20 %nna11 = phi <4 x float> [ zeroinitializer, %nn_pro ], [ %nnm11, %nn_pipe ]\n\
         \x20 %nn_pk64 = zext i32 %nn_pk to i64\n\
         \x20 %nn_pak = add i64 %nn_pk64, %nn_ak64\n\
         \x20 %nn_pam = mul i64 %nn_pak, %lda64\n\
         \x20 %nn_pai = add i64 %nn_pam, %nn_ag64\n\
         \x20 %nn_pap = getelementptr inbounds float, ptr addrspace(1) %A, i64 %nn_pai\n\
         \x20 %nn_na = load <4 x float>, ptr addrspace(1) %nn_pap, align 16\n\
         \x20 %nn_pbk = add i64 %nn_pk64, %nn_bk064\n\
         \x20 %nn_pbi = add i64 %nn_bmul, %nn_pbk\n\
         \x20 %nn_pbp = getelementptr inbounds float, ptr addrspace(1) %B, i64 %nn_pbi\n\
         \x20 %nn_nb = load <4 x float>, ptr addrspace(1) %nn_pbp, align 16\n",
    );
    let nn_acc_in = [
        ["%nna00".to_owned(), "%nna01".to_owned()],
        ["%nna10".to_owned(), "%nna11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "nnpm", "%nn_pbuf", &nn_acc_in, "nnm");
    let _ = write!(
        out,
        "  %nn_nbuf = xor i32 %nn_pbuf, 1024\n\
         \x20 %nn_nalb = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_a, i32 %nn_nbuf\n\
         \x20 %nn_nasp = getelementptr inbounds float, ptr addrspace(3) %nn_nalb, i32 %nn_alds\n\
         \x20 store <4 x float> %nn_na, ptr addrspace(3) %nn_nasp, align 16\n"
    );
    emit_tn_lds_store(
        out,
        &format!("{name}.lds_b"),
        "nnnb",
        "%nn_nb",
        "%nn_nbuf",
        nn_b_offs,
    );
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %nn_pkn = add i32 %nn_pk, 16\n\
         \x20 %nn_pmore = icmp ult i32 %nn_pkn, %vec_k_end\n\
         \x20 br i1 %nn_pmore, label %nn_pipe, label %nn_last\n\n\
         nn_last:\n\
         \x20 %nn_lbuf = phi i32 [ 0, %nn_pro ], [ %nn_nbuf, %nn_pipe ]\n\
         \x20 %nn_la00 = phi <4 x float> [ zeroinitializer, %nn_pro ], [ %nnm00, %nn_pipe ]\n\
         \x20 %nn_la01 = phi <4 x float> [ zeroinitializer, %nn_pro ], [ %nnm01, %nn_pipe ]\n\
         \x20 %nn_la10 = phi <4 x float> [ zeroinitializer, %nn_pro ], [ %nnm10, %nn_pipe ]\n\
         \x20 %nn_la11 = phi <4 x float> [ zeroinitializer, %nn_pro ], [ %nnm11, %nn_pipe ]\n",
    );
    let nn_lacc_in = [
        ["%nn_la00".to_owned(), "%nn_la01".to_owned()],
        ["%nn_la10".to_owned(), "%nn_la11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "nnlm", "%nn_lbuf", &nn_lacc_in, "nnn");
    out.push_str(
        "  %nn_has_tail = icmp ult i32 %vec_k_end, %k_end\n\
         \x20 br i1 %nn_has_tail, label %nn_tail_sync, label %epi\n\n\
         nn_tail_sync:\n",
    );
    out.push_str(BARRIER_IR);
    out.push_str("  br label %gen_loop\n\n");

    // -----------------------------------------------------------------------
    // Fast path 2: 2-stage software-pipelined all-layouts <4 x float> loop
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "chk_vec4:\n\
         \x20 %m_m4 = and i32 %m, 3\n\
         \x20 %n_m4 = and i32 %n, 3\n\
         \x20 %m_al4 = icmp eq i32 %m_m4, 0\n\
         \x20 %n_al4 = icmp eq i32 %n_m4, 0\n\
         \x20 %a_al_ok = or i1 %ta_b, %m_al4\n\
         \x20 %b_al_ok = or i1 %tb_n, %n_al4\n\
         \x20 %ab_al_ok = and i1 %a_al_ok, %b_al_ok\n\
         \x20 %v4_c0 = and i1 %vk_ok, %ab_al_ok\n\
         \x20 %can_vec4 = and i1 %v4_c0, %f_base\n\
         \x20 br i1 %can_vec4, label %v4_setup, label %gen_from_chk\n\n\
         gen_from_chk:\n\
         \x20 br label %gen_loop\n\n\
         v4_setup:\n\
         \x20 %v4_tr = lshr i32 %tid, 2\n\
         \x20 %v4_tkq = and i32 %tid, 3\n\
         \x20 %v4_tk0 = shl i32 %v4_tkq, 2\n\
         \x20 %v4_ar_g = add i32 %tile_m, %v4_tr\n\
         \x20 %v4_bc_g = add i32 %tile_n, %v4_tr\n\
         \x20 %v4_ar_ok = icmp ult i32 %v4_ar_g, %m\n\
         \x20 %v4_bc_ok = icmp ult i32 %v4_bc_g, %n\n\
         \x20 %v4_ar64 = zext i32 %v4_ar_g to i64\n\
         \x20 %v4_bc64 = zext i32 %v4_bc_g to i64\n\
         \x20 %v4_tk064 = zext i32 %v4_tk0 to i64\n\
         \x20 %v4_ar_mul = mul i64 %v4_ar64, %lda64\n\
         \x20 %v4_bc_mul = mul i64 %v4_bc64, %ldb64\n\
         \x20 %v4_tkx = shl i32 %v4_tkq, 3\n\
         \x20 %v4_twe = xor i32 %v4_tr, %v4_tkx\n\
         \x20 %v4_two = xor i32 %v4_twe, 16\n\
         \x20 %v4_tkb = shl i32 %v4_tk0, 6\n\
         \x20 %v4_tw0 = add i32 %v4_tkb, %v4_twe\n\
         \x20 %v4_tw10 = add i32 %v4_tkb, 64\n\
         \x20 %v4_tw1 = add i32 %v4_tw10, %v4_two\n\
         \x20 %v4_tw20 = add i32 %v4_tkb, 128\n\
         \x20 %v4_tw2 = add i32 %v4_tw20, %v4_twe\n\
         \x20 %v4_tw30 = add i32 %v4_tkb, 192\n\
         \x20 %v4_tw3 = add i32 %v4_tw30, %v4_two\n\
         \x20 %v4_nrq = and i32 %tid, 15\n\
         \x20 %v4_nr0 = shl i32 %v4_nrq, 2\n\
         \x20 %v4_nk = lshr i32 %tid, 4\n\
         \x20 %v4_an_g = add i32 %tile_m, %v4_nr0\n\
         \x20 %v4_bn_g = add i32 %tile_n, %v4_nr0\n\
         \x20 %v4_an_ok = icmp ult i32 %v4_an_g, %m\n\
         \x20 %v4_bn_ok = icmp ult i32 %v4_bn_g, %n\n\
         \x20 %v4_an64 = zext i32 %v4_an_g to i64\n\
         \x20 %v4_bn64 = zext i32 %v4_bn_g to i64\n\
         \x20 %v4_nk64 = zext i32 %v4_nk to i64\n\
         \x20 %v4_ns1 = and i32 %v4_nk, 12\n\
         \x20 %v4_ns2 = shl i32 %v4_ns1, 1\n\
         \x20 %v4_ns3 = and i32 %v4_nk, 1\n\
         \x20 %v4_ns4 = shl i32 %v4_ns3, 4\n\
         \x20 %v4_ns5 = xor i32 %v4_ns2, %v4_ns4\n\
         \x20 %v4_nrow = xor i32 %v4_nr0, %v4_ns5\n\
         \x20 %v4_nkb = shl i32 %v4_nk, 6\n\
         \x20 %v4_nlds = add i32 %v4_nkb, %v4_nrow\n"
    );
    let a_spec = Vec64LoadSpec {
        ptr_sym: "%A",
        unit_k_sym: "%ta_b",
        r_ok_sym: "%v4_ar_ok",
        r_mul_sym: "%v4_ar_mul",
        tk064_sym: "%v4_tk064",
        n_ok_sym: "%v4_an_ok",
        nk64_sym: "%v4_nk64",
        ld64_sym: "%lda64",
        n64_sym: "%v4_an64",
    };
    let b_spec = Vec64LoadSpec {
        ptr_sym: "%B",
        unit_k_sym: "%tb_n",
        r_ok_sym: "%v4_bc_ok",
        r_mul_sym: "%v4_bc_mul",
        tk064_sym: "%v4_tk064",
        n_ok_sym: "%v4_bn_ok",
        nk64_sym: "%v4_nk64",
        ld64_sym: "%ldb64",
        n64_sym: "%v4_bn64",
    };
    emit_v4_load_64x16(out, "v4pa", "%ks64", &a_spec);
    emit_v4_load_64x16(out, "v4pb", "%ks64", &b_spec);
    let lds_a_name = format!("{name}.lds_a");
    let lds_b_name = format!("{name}.lds_b");
    emit_v4_store_64x16_lds(out, &lds_a_name, "v4psa", "%v4pa_v", "0", "%ta_b");
    emit_v4_store_64x16_lds(out, &lds_b_name, "v4psb", "%v4pb_v", "0", "%tb_n");
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %v4_kn0 = add i32 %k_start, 16\n\
         \x20 %v4_more0 = icmp ult i32 %v4_kn0, %vec_k_end\n\
         \x20 br i1 %v4_more0, label %v4_pipe, label %v4_last\n\n\
         v4_pipe:\n\
         \x20 %v4_pk = phi i32 [ %v4_kn0, %v4psb_done ], [ %v4_pkn, %v4nsb_done ]\n\
         \x20 %v4_pbuf = phi i32 [ 0, %v4psb_done ], [ %v4_nbuf, %v4nsb_done ]\n\
         \x20 %v4_a00 = phi <4 x float> [ zeroinitializer, %v4psb_done ], [ %v4_m00, %v4nsb_done ]\n\
         \x20 %v4_a01 = phi <4 x float> [ zeroinitializer, %v4psb_done ], [ %v4_m01, %v4nsb_done ]\n\
         \x20 %v4_a10 = phi <4 x float> [ zeroinitializer, %v4psb_done ], [ %v4_m10, %v4nsb_done ]\n\
         \x20 %v4_a11 = phi <4 x float> [ zeroinitializer, %v4psb_done ], [ %v4_m11, %v4nsb_done ]\n\
         \x20 %v4_pk64 = zext i32 %v4_pk to i64\n",
    );
    emit_v4_load_64x16(out, "v4na", "%v4_pk64", &a_spec);
    emit_v4_load_64x16(out, "v4nb", "%v4_pk64", &b_spec);
    let v4_acc_in = [
        ["%v4_a00".to_owned(), "%v4_a01".to_owned()],
        ["%v4_a10".to_owned(), "%v4_a11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "v4pm", "%v4_pbuf", &v4_acc_in, "v4_m");
    out.push_str("  %v4_nbuf = xor i32 %v4_pbuf, 1024\n");
    emit_v4_store_64x16_lds(out, &lds_a_name, "v4nsa", "%v4na_v", "%v4_nbuf", "%ta_b");
    emit_v4_store_64x16_lds(out, &lds_b_name, "v4nsb", "%v4nb_v", "%v4_nbuf", "%tb_n");
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %v4_pkn = add i32 %v4_pk, 16\n\
         \x20 %v4_pmore = icmp ult i32 %v4_pkn, %vec_k_end\n\
         \x20 br i1 %v4_pmore, label %v4_pipe, label %v4_last\n\n\
         v4_last:\n\
         \x20 %v4_lbuf = phi i32 [ 0, %v4psb_done ], [ %v4_nbuf, %v4nsb_done ]\n\
         \x20 %v4_la00 = phi <4 x float> [ zeroinitializer, %v4psb_done ], [ %v4_m00, %v4nsb_done ]\n\
         \x20 %v4_la01 = phi <4 x float> [ zeroinitializer, %v4psb_done ], [ %v4_m01, %v4nsb_done ]\n\
         \x20 %v4_la10 = phi <4 x float> [ zeroinitializer, %v4psb_done ], [ %v4_m10, %v4nsb_done ]\n\
         \x20 %v4_la11 = phi <4 x float> [ zeroinitializer, %v4psb_done ], [ %v4_m11, %v4nsb_done ]\n",
    );
    let v4_lacc_in = [
        ["%v4_la00".to_owned(), "%v4_la01".to_owned()],
        ["%v4_la10".to_owned(), "%v4_la11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "v4lm", "%v4_lbuf", &v4_lacc_in, "v4_n");
    out.push_str(
        "  %v4_has_tail = icmp ult i32 %vec_k_end, %k_end\n\
         \x20 br i1 %v4_has_tail, label %v4_tail_sync, label %epi\n\n\
         v4_tail_sync:\n",
    );
    out.push_str(BARRIER_IR);
    out.push_str("  br label %gen_loop\n\n");

    // -----------------------------------------------------------------------
    // Generic scalar path & k % 16 != 0 tail
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "gen_loop:\n\
         \x20 %gk = phi i32 [ %k_start, %gen_from_chk ], [ %vec_k_end, %tn_tail_sync ], [ %vec_k_end, %nn_tail_sync ], [ %vec_k_end, %v4_tail_sync ], [ %gkn, %gen_body_end ]\n\
         \x20 %ga00 = phi <4 x float> [ zeroinitializer, %gen_from_chk ], [ %tl_n00, %tn_tail_sync ], [ %nnn00, %nn_tail_sync ], [ %v4_n00, %v4_tail_sync ], [ %gn00, %gen_body_end ]\n\
         \x20 %ga01 = phi <4 x float> [ zeroinitializer, %gen_from_chk ], [ %tl_n01, %tn_tail_sync ], [ %nnn01, %nn_tail_sync ], [ %v4_n01, %v4_tail_sync ], [ %gn01, %gen_body_end ]\n\
         \x20 %ga10 = phi <4 x float> [ zeroinitializer, %gen_from_chk ], [ %tl_n10, %tn_tail_sync ], [ %nnn10, %nn_tail_sync ], [ %v4_n10, %v4_tail_sync ], [ %gn10, %gen_body_end ]\n\
         \x20 %ga11 = phi <4 x float> [ zeroinitializer, %gen_from_chk ], [ %tl_n11, %tn_tail_sync ], [ %nnn11, %nn_tail_sync ], [ %v4_n11, %v4_tail_sync ], [ %gn11, %gen_body_end ]\n\
         \x20 %g_done = icmp uge i32 %gk, %k_end\n\
         \x20 br i1 %g_done, label %epi, label %gen_body\n\n\
         gen_body:\n\
         \x20 br label %gen_body_after_start\n\
         gen_body_after_start:\n"
    );
    for e in 0..4u32 {
        let p = format!("ga{e}");
        let p_prev = if e == 0 {
            "start".to_owned()
        } else {
            format!("ga{}", e - 1)
        };
        let _ = write!(
            out,
            "  %{p}_idx = add i32 %tid, {}\n\
             \x20 %{p}_nn_r = and i32 %{p}_idx, 63\n\
             \x20 %{p}_nn_k = lshr i32 %{p}_idx, 6\n\
             \x20 %{p}_tn_r = lshr i32 %{p}_idx, 4\n\
             \x20 %{p}_tn_k = and i32 %{p}_idx, 15\n\
             \x20 %{p}_lr = select i1 %ta_b, i32 %{p}_tn_r, i32 %{p}_nn_r\n\
             \x20 %{p}_lk = select i1 %ta_b, i32 %{p}_tn_k, i32 %{p}_nn_k\n\
             \x20 %{p}_gr = add i32 %tile_m, %{p}_lr\n\
             \x20 %{p}_gk = add i32 %gk, %{p}_lk\n\
             \x20 %{p}_rm = icmp ult i32 %{p}_gr, %m\n\
             \x20 %{p}_km = icmp ult i32 %{p}_gk, %k_end\n\
             \x20 %{p}_in = and i1 %{p}_rm, %{p}_km\n\
             \x20 br i1 %{p}_in, label %{p}_ld, label %{p}_st\n\
             {p}_ld:\n\
             \x20 %{p}_gr64 = zext i32 %{p}_gr to i64\n\
             \x20 %{p}_gk64 = zext i32 %{p}_gk to i64\n\
             \x20 %{p}_o0 = mul i64 %{p}_gk64, %lda64\n\
             \x20 %{p}_i0 = add i64 %{p}_o0, %{p}_gr64\n\
             \x20 %{p}_o1 = mul i64 %{p}_gr64, %lda64\n\
             \x20 %{p}_i1 = add i64 %{p}_o1, %{p}_gk64\n\
             \x20 %{p}_gi = select i1 %ta_b, i64 %{p}_i1, i64 %{p}_i0\n\
             \x20 %{p}_gp = getelementptr inbounds float, ptr addrspace(1) %A, i64 %{p}_gi\n\
             \x20 %{p}_lv = load float, ptr addrspace(1) %{p}_gp, align 4\n\
             \x20 br label %{p}_st\n\
             {p}_st:\n\
             \x20 %{p}_v = phi float [ 0.0, %gen_body_after_{p_prev} ], [ %{p}_lv, %{p}_ld ]\n\
             \x20 %{p}_sx1 = and i32 %{p}_lk, 12\n\
             \x20 %{p}_sx2 = shl i32 %{p}_sx1, 1\n\
             \x20 %{p}_sx3 = and i32 %{p}_lk, 1\n\
             \x20 %{p}_sx4 = shl i32 %{p}_sx3, 4\n\
             \x20 %{p}_sx5 = xor i32 %{p}_sx2, %{p}_sx4\n\
             \x20 %{p}_srow = xor i32 %{p}_lr, %{p}_sx5\n\
             \x20 %{p}_sk = shl i32 %{p}_lk, 6\n\
             \x20 %{p}_si = add i32 %{p}_sk, %{p}_srow\n\
             \x20 %{p}_sp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_a, i32 %{p}_si\n\
             \x20 store float %{p}_v, ptr addrspace(3) %{p}_sp, align 4\n\
             \x20 br label %gen_body_after_{p}\n\
             gen_body_after_{p}:\n",
            e * 256
        );
    }
    for e in 0..4u32 {
        let p = format!("gb{e}");
        let prev = if e == 0 {
            "ga3".to_owned()
        } else {
            format!("gb{}", e - 1)
        };
        let _ = write!(
            out,
            "  %{p}_idx = add i32 %tid, {}\n\
             \x20 %{p}_nn_c = lshr i32 %{p}_idx, 4\n\
             \x20 %{p}_nn_k = and i32 %{p}_idx, 15\n\
             \x20 %{p}_nt_c = and i32 %{p}_idx, 63\n\
             \x20 %{p}_nt_k = lshr i32 %{p}_idx, 6\n\
             \x20 %{p}_lc = select i1 %tb_b, i32 %{p}_nt_c, i32 %{p}_nn_c\n\
             \x20 %{p}_lk = select i1 %tb_b, i32 %{p}_nt_k, i32 %{p}_nn_k\n\
             \x20 %{p}_gc = add i32 %tile_n, %{p}_lc\n\
             \x20 %{p}_gk = add i32 %gk, %{p}_lk\n\
             \x20 %{p}_cm = icmp ult i32 %{p}_gc, %n\n\
             \x20 %{p}_km = icmp ult i32 %{p}_gk, %k_end\n\
             \x20 %{p}_in = and i1 %{p}_cm, %{p}_km\n\
             \x20 br i1 %{p}_in, label %{p}_ld, label %{p}_st\n\
             {p}_ld:\n\
             \x20 %{p}_gc64 = zext i32 %{p}_gc to i64\n\
             \x20 %{p}_gk64 = zext i32 %{p}_gk to i64\n\
             \x20 %{p}_o0 = mul i64 %{p}_gc64, %ldb64\n\
             \x20 %{p}_i0 = add i64 %{p}_o0, %{p}_gk64\n\
             \x20 %{p}_o1 = mul i64 %{p}_gk64, %ldb64\n\
             \x20 %{p}_i1 = add i64 %{p}_o1, %{p}_gc64\n\
             \x20 %{p}_gi = select i1 %tb_b, i64 %{p}_i1, i64 %{p}_i0\n\
             \x20 %{p}_gp = getelementptr inbounds float, ptr addrspace(1) %B, i64 %{p}_gi\n\
             \x20 %{p}_lv = load float, ptr addrspace(1) %{p}_gp, align 4\n\
             \x20 br label %{p}_st\n\
             {p}_st:\n\
             \x20 %{p}_v = phi float [ 0.0, %gen_body_after_{prev} ], [ %{p}_lv, %{p}_ld ]\n\
             \x20 %{p}_sx1 = and i32 %{p}_lk, 12\n\
             \x20 %{p}_sx2 = shl i32 %{p}_sx1, 1\n\
             \x20 %{p}_sx3 = and i32 %{p}_lk, 1\n\
             \x20 %{p}_sx4 = shl i32 %{p}_sx3, 4\n\
             \x20 %{p}_sx5 = xor i32 %{p}_sx2, %{p}_sx4\n\
             \x20 %{p}_scol = xor i32 %{p}_lc, %{p}_sx5\n\
             \x20 %{p}_sk = shl i32 %{p}_lk, 6\n\
             \x20 %{p}_si = add i32 %{p}_sk, %{p}_scol\n\
             \x20 %{p}_sp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_b, i32 %{p}_si\n\
             \x20 store float %{p}_v, ptr addrspace(3) %{p}_sp, align 4\n\
             \x20 br label %gen_body_after_{p}\n\
             gen_body_after_{p}:\n",
            e * 256
        );
    }

    out.push_str(BARRIER_IR);
    let g_acc_in = [
        ["%ga00".to_owned(), "%ga01".to_owned()],
        ["%ga10".to_owned(), "%ga11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "gn", "0", &g_acc_in, "gn");
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %gkn = add i32 %gk, 16\n\
         \x20 br label %gen_body_end\n\
         gen_body_end:\n\
         \x20 br label %gen_loop\n\n",
    );

    // -----------------------------------------------------------------------
    // Epilogue (Single-Pass Split-K or Direct / Two-Pass store)
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "epi:\n\
         \x20 %ef00 = phi <4 x float> [ %tl_n00, %tn_done ], [ %nnn00, %nn_last ], [ %v4_n00, %v4_last ], [ %ga00, %gen_loop ]\n\
         \x20 %ef01 = phi <4 x float> [ %tl_n01, %tn_done ], [ %nnn01, %nn_last ], [ %v4_n01, %v4_last ], [ %ga01, %gen_loop ]\n\
         \x20 %ef10 = phi <4 x float> [ %tl_n10, %tn_done ], [ %nnn10, %nn_last ], [ %v4_n10, %v4_last ], [ %ga10, %gen_loop ]\n\
         \x20 %ef11 = phi <4 x float> [ %tl_n11, %tn_done ], [ %nnn11, %nn_last ], [ %v4_n11, %v4_last ], [ %ga11, %gen_loop ]\n\
         \x20 %is_sk1 = icmp eq i32 %split_k, 1\n\
         \x20 %fl_i = ptrtoint ptr addrspace(1) %flags to i64\n\
         \x20 %has_fl = icmp ne i64 %fl_i, 0\n\
         \x20 %sk_gt1 = xor i1 %is_sk1, true\n\
         \x20 %use_sp = and i1 %sk_gt1, %has_fl\n\
         \x20 br i1 %use_sp, label %sp_write, label %epi_prep\n\n"
    );
    emit_single_pass_splitk_block(
        out,
        &lds_a_name,
        6,
        12,
        &["%ef00", "%ef01", "%ef10", "%ef11"],
        "sp_n",
    );
    let _ = write!(
        out,
        "epi_prep:\n\
         \x20 %ep00 = phi <4 x float> [ %ef00, %epi ], [ %sp_n0, %sp_red_loop ]\n\
         \x20 %ep01 = phi <4 x float> [ %ef01, %epi ], [ %sp_n1, %sp_red_loop ]\n\
         \x20 %ep10 = phi <4 x float> [ %ef10, %epi ], [ %sp_n2, %sp_red_loop ]\n\
         \x20 %ep11 = phi <4 x float> [ %ef11, %epi ], [ %sp_n3, %sp_red_loop ]\n\
         \x20 %writes_c = or i1 %is_sk1, %use_sp\n\
         \x20 %beta_nz = fcmp une float %beta, 0.0\n\
         \x20 %do_beta = and i1 %writes_c, %beta_nz\n\
         \x20 %out_stride = select i1 %writes_c, i32 %ldc, i32 %m\n\
         \x20 %out_stride64 = zext i32 %out_stride to i64\n\
         \x20 %mn64 = mul i64 %m64, %n64\n\
         \x20 %ws_off = mul i64 %bz64, %mn64\n\
         \x20 %ws_tp = getelementptr inbounds float, ptr addrspace(1) %ws, i64 %ws_off\n\
         \x20 %out_base = select i1 %writes_c, ptr addrspace(1) %Out, ptr addrspace(1) %ws_tp\n\
         \x20 %out_i = ptrtoint ptr addrspace(1) %out_base to i64\n\
         \x20 %out_m16 = and i64 %out_i, 15\n\
         \x20 %str_m4 = and i32 %out_stride, 3\n\
         \x20 %out_a16 = icmp eq i64 %out_m16, 0\n\
         \x20 %str_a4 = icmp eq i32 %str_m4, 0\n\
         \x20 %vec_st_ok = and i1 %out_a16, %str_a4\n\
         \x20 %av0 = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %avec = shufflevector <4 x float> %av0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %bv0 = insertelement <4 x float> poison, float %beta, i32 0\n\
         \x20 %bvec = shufflevector <4 x float> %bv0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %erow_w = add i32 %tile_m, %wm\n\
         \x20 %ecol_w = add i32 %tile_n, %wn\n\
         \x20 %lrow_off = shl i32 %lg, 2\n\
         \x20 %erow_base = add i32 %erow_w, %lrow_off\n\
         \x20 %ecol_base = add i32 %ecol_w, %ll\n\
         \x20 br i1 %writes_c, label %epi_scale, label %epi_start\n\n\
         epi_scale:\n\
         \x20 %es00 = fmul <4 x float> %ep00, %avec\n\
         \x20 %es01 = fmul <4 x float> %ep01, %avec\n\
         \x20 %es10 = fmul <4 x float> %ep10, %avec\n\
         \x20 %es11 = fmul <4 x float> %ep11, %avec\n\
         \x20 br label %epi_start\n\n\
         epi_start:\n\
         \x20 %eo00 = phi <4 x float> [ %ep00, %epi_prep ], [ %es00, %epi_scale ]\n\
         \x20 %eo01 = phi <4 x float> [ %ep01, %epi_prep ], [ %es01, %epi_scale ]\n\
         \x20 %eo10 = phi <4 x float> [ %ep10, %epi_prep ], [ %es10, %epi_scale ]\n\
         \x20 %eo11 = phi <4 x float> [ %ep11, %epi_prep ], [ %es11, %epi_scale ]\n\
         \x20 br label %est_00\n\n"
    );

    let tiles = [(0u32, 0u32), (0, 1), (1, 0), (1, 1)];
    for (idx, &(mi, ni)) in tiles.iter().enumerate() {
        let cur = format!("est_{mi}{ni}");
        let next = if idx + 1 < tiles.len() {
            let (nm, nn) = tiles[idx + 1];
            format!("est_{nm}{nn}")
        } else {
            "exit".to_owned()
        };
        let val = format!("%eo{mi}{ni}");
        emit_subtile_epilogue_store(
            out,
            &cur,
            &next,
            &val,
            "%erow_base",
            "%ecol_base",
            (mi * 16, ni * 16),
        );
    }
    out.push_str("exit:\n  ret void\n}\n\n");
}

/// Emits 8 `v_mfma_f32_16x16x4_f32` calls for one `BK = 16` slab of `16×128` or `128×16`.
fn emit_mfma_skinny16_bk16_slab(
    out: &mut String,
    name: &str,
    tag: &str,
    buf_syms: (&str, &str),
    acc_in: &[String; 2],
    acc_out_prefix: &str,
    skinny_m: bool,
) {
    let (buf_s_sym, buf_w_sym) = buf_syms;
    let _ = write!(
        out,
        "  %{tag}_ls = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_s, i32 {buf_s_sym}\n\
         \x20 %{tag}_lw = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_w, i32 {buf_w_sym}\n\
         \x20 %{tag}_sp_0 = getelementptr inbounds float, ptr addrspace(3) %{tag}_ls, i32 %soff_0\n\
         \x20 %{tag}_sf_0 = load float, ptr addrspace(3) %{tag}_sp_0, align 4\n"
    );
    for wi in 0..2u32 {
        let _ = write!(
            out,
            "  %{tag}_wp_0_{wi} = getelementptr inbounds float, ptr addrspace(3) %{tag}_lw, i32 %woff_{wi}_0\n\
             \x20 %{tag}_wf_0_{wi} = load float, ptr addrspace(3) %{tag}_wp_0_{wi}, align 4\n"
        );
    }
    let mut cur = acc_in.clone();
    for ks in 0..4u32 {
        if ks + 1 < 4 {
            let kn = ks + 1;
            let _ = write!(
                out,
                "  %{tag}_sp_{kn} = getelementptr inbounds float, ptr addrspace(3) %{tag}_ls, i32 %soff_{kn}\n\
                 \x20 %{tag}_sf_{kn} = load float, ptr addrspace(3) %{tag}_sp_{kn}, align 4\n"
            );
            for wi in 0..2u32 {
                let _ = write!(
                    out,
                    "  %{tag}_wp_{kn}_{wi} = getelementptr inbounds float, ptr addrspace(3) %{tag}_lw, i32 %woff_{wi}_{kn}\n\
                     \x20 %{tag}_wf_{kn}_{wi} = load float, ptr addrspace(3) %{tag}_wp_{kn}_{wi}, align 4\n"
                );
            }
        }
        for (wi, cur_slot) in cur.iter_mut().enumerate() {
            let dst = if ks == 3 {
                format!("%{acc_out_prefix}{wi}")
            } else {
                format!("%{tag}_m{ks}_{wi}")
            };
            let (op_a, op_b) = if skinny_m {
                (format!("%{tag}_sf_{ks}"), format!("%{tag}_wf_{ks}_{wi}"))
            } else {
                (format!("%{tag}_wf_{ks}_{wi}"), format!("%{tag}_sf_{ks}"))
            };
            let _ = writeln!(
                out,
                "  {dst} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float {op_a}, float {op_b}, <4 x float> {cur_slot}, i32 0, i32 0, i32 0)"
            );
            *cur_slot = dst;
        }
    }
}

/// Branchless full-tile global loads + LDS stores + 1-basic-block software-pipelined loop for one
/// static `(uk_s, uk_w)` mode of `skinny16`.
fn emit_skinny16_full_tile_mode(
    out: &mut String,
    name: &str,
    pfx: &str,
    ptrs_lds: (&str, &str, &str, &str),
    modes: (bool, bool, bool),
) {
    let (ptr_s, ld_s64, ptr_w, ld_w64) = ptrs_lds;
    let (skinny_m, uk_s, uk_w) = modes;
    let lds_s_name = format!("{name}.lds_s");
    let lds_w_name = format!("{name}.lds_w");
    let w_offs = ["%v4_tw0", "%v4_tw1", "%v4_tw2", "%v4_tw3"];

    let emit_loads = |out: &mut String, tag: &str, k64_sym: &str| {
        if uk_s {
            let _ = write!(
                out,
                "  %{tag}_sk = add i64 {k64_sym}, %ft_sk_uk64\n\
                 \x20 %{tag}_si = add i64 %ft_srmul_uk, %{tag}_sk\n\
                 \x20 %{tag}_sp = getelementptr inbounds float, ptr addrspace(1) {ptr_s}, i64 %{tag}_si\n\
                 \x20 %{tag}_sv = load float, ptr addrspace(1) %{tag}_sp, align 4\n"
            );
        } else {
            let _ = write!(
                out,
                "  %{tag}_sk = add i64 {k64_sym}, %ft_sk_ud64\n\
                 \x20 %{tag}_sm = mul i64 %{tag}_sk, {ld_s64}\n\
                 \x20 %{tag}_si = add i64 %{tag}_sm, %ft_sr_ud64\n\
                 \x20 %{tag}_sp = getelementptr inbounds float, ptr addrspace(1) {ptr_s}, i64 %{tag}_si\n\
                 \x20 %{tag}_sv = load float, ptr addrspace(1) %{tag}_sp, align 4\n"
            );
        }
        if uk_w {
            let _ = write!(
                out,
                "  %{tag}_wk = add i64 {k64_sym}, %v4_tk064\n\
                 \x20 %{tag}_wi0 = add i64 %w0_rmul, %{tag}_wk\n\
                 \x20 %{tag}_wi1 = add i64 %w1_rmul, %{tag}_wk\n\
                 \x20 %{tag}_wp0 = getelementptr inbounds float, ptr addrspace(1) {ptr_w}, i64 %{tag}_wi0\n\
                 \x20 %{tag}_wp1 = getelementptr inbounds float, ptr addrspace(1) {ptr_w}, i64 %{tag}_wi1\n\
                 \x20 %{tag}_w0 = load <4 x float>, ptr addrspace(1) %{tag}_wp0, align 16\n\
                 \x20 %{tag}_w1 = load <4 x float>, ptr addrspace(1) %{tag}_wp1, align 16\n"
            );
        } else {
            let _ = write!(
                out,
                "  %{tag}_wk = add i64 {k64_sym}, %v4_nk64\n\
                 \x20 %{tag}_wm = mul i64 %{tag}_wk, {ld_w64}\n\
                 \x20 %{tag}_wi0 = add i64 %{tag}_wm, %w0_n64\n\
                 \x20 %{tag}_wi1 = add i64 %{tag}_wm, %w1_n64\n\
                 \x20 %{tag}_wp0 = getelementptr inbounds float, ptr addrspace(1) {ptr_w}, i64 %{tag}_wi0\n\
                 \x20 %{tag}_wp1 = getelementptr inbounds float, ptr addrspace(1) {ptr_w}, i64 %{tag}_wi1\n\
                 \x20 %{tag}_w0 = load <4 x float>, ptr addrspace(1) %{tag}_wp0, align 16\n\
                 \x20 %{tag}_w1 = load <4 x float>, ptr addrspace(1) %{tag}_wp1, align 16\n"
            );
        }
    };

    let emit_stores = |out: &mut String, tag: &str, ltag: &str, bufs: (&str, &str, &str)| {
        let (bs, bw0, bw1) = bufs;
        let s_idx = if uk_s { "%ft_slds_uk" } else { "%tid" };
        let _ = write!(
            out,
            "  %{tag}_slb = getelementptr inbounds float, ptr addrspace(3) @{lds_s_name}, i32 {bs}\n\
             \x20 %{tag}_slp = getelementptr inbounds float, ptr addrspace(3) %{tag}_slb, i32 {s_idx}\n\
             \x20 store float %{ltag}_sv, ptr addrspace(3) %{tag}_slp, align 4\n"
        );
        if uk_w {
            emit_tn_lds_store(
                out,
                &lds_w_name,
                &format!("{tag}w0"),
                &format!("%{ltag}_w0"),
                bw0,
                w_offs,
            );
            emit_tn_lds_store(
                out,
                &lds_w_name,
                &format!("{tag}w1"),
                &format!("%{ltag}_w1"),
                bw1,
                w_offs,
            );
        } else {
            let _ = write!(
                out,
                "  %{tag}_wlb0 = getelementptr inbounds float, ptr addrspace(3) @{lds_w_name}, i32 {bw0}\n\
                 \x20 %{tag}_wlp0 = getelementptr inbounds float, ptr addrspace(3) %{tag}_wlb0, i32 %v4_nlds\n\
                 \x20 store <4 x float> %{ltag}_w0, ptr addrspace(3) %{tag}_wlp0, align 16\n\
                 \x20 %{tag}_wlb1 = getelementptr inbounds float, ptr addrspace(3) @{lds_w_name}, i32 {bw1}\n\
                 \x20 %{tag}_wlp1 = getelementptr inbounds float, ptr addrspace(3) %{tag}_wlb1, i32 %v4_nlds\n\
                 \x20 store <4 x float> %{ltag}_w1, ptr addrspace(3) %{tag}_wlp1, align 16\n"
            );
        }
    };

    let _ = writeln!(out, "{pfx}_pro:");
    emit_loads(out, &format!("{pfx}p"), "%ks64");
    emit_stores(out, &format!("{pfx}ps"), &format!("{pfx}p"), ("0", "0", "1024"));
    out.push_str(BARRIER_IR);
    let _ = write!(
        out,
        "  %{pfx}_kn0 = add i32 %k_start, 16\n\
         \x20 %{pfx}_more0 = icmp ult i32 %{pfx}_kn0, %vec_k_end\n\
         \x20 br i1 %{pfx}_more0, label %{pfx}_pipe, label %{pfx}_last\n\n\
         {pfx}_pipe:\n\
         \x20 %{pfx}_pk = phi i32 [ %{pfx}_kn0, %{pfx}_pro ], [ %{pfx}_pkn, %{pfx}_pipe ]\n\
         \x20 %{pfx}_bs = phi i32 [ 0, %{pfx}_pro ], [ %{pfx}_nbs, %{pfx}_pipe ]\n\
         \x20 %{pfx}_bw = phi i32 [ 0, %{pfx}_pro ], [ %{pfx}_nbw, %{pfx}_pipe ]\n\
         \x20 %{pfx}_a0 = phi <4 x float> [ zeroinitializer, %{pfx}_pro ], [ %{pfx}_m0, %{pfx}_pipe ]\n\
         \x20 %{pfx}_a1 = phi <4 x float> [ zeroinitializer, %{pfx}_pro ], [ %{pfx}_m1, %{pfx}_pipe ]\n\
         \x20 %{pfx}_pk64 = zext i32 %{pfx}_pk to i64\n"
    );
    emit_loads(out, &format!("{pfx}n"), &format!("%{pfx}_pk64"));
    let pipe_acc = [format!("%{pfx}_a0"), format!("%{pfx}_a1")];
    let bs_sym = format!("%{pfx}_bs");
    let bw_sym = format!("%{pfx}_bw");
    emit_mfma_skinny16_bk16_slab(
        out,
        name,
        &format!("{pfx}pm"),
        (&bs_sym, &bw_sym),
        &pipe_acc,
        &format!("{pfx}_m"),
        skinny_m,
    );
    let _ = write!(
        out,
        "  %{pfx}_nbs = xor i32 %{pfx}_bs, 256\n\
         \x20 %{pfx}_nbw = xor i32 %{pfx}_bw, 2048\n\
         \x20 %{pfx}_nbw1 = add i32 %{pfx}_nbw, 1024\n"
    );
    let nbs_sym = format!("%{pfx}_nbs");
    let nbw_sym = format!("%{pfx}_nbw");
    let nbw1_sym = format!("%{pfx}_nbw1");
    emit_stores(
        out,
        &format!("{pfx}ns"),
        &format!("{pfx}n"),
        (&nbs_sym, &nbw_sym, &nbw1_sym),
    );
    out.push_str(BARRIER_IR);
    let _ = write!(
        out,
        "  %{pfx}_pkn = add i32 %{pfx}_pk, 16\n\
         \x20 %{pfx}_more = icmp ult i32 %{pfx}_pkn, %vec_k_end\n\
         \x20 br i1 %{pfx}_more, label %{pfx}_pipe, label %{pfx}_last\n\n\
         {pfx}_last:\n\
         \x20 %{pfx}_lbs = phi i32 [ 0, %{pfx}_pro ], [ %{pfx}_nbs, %{pfx}_pipe ]\n\
         \x20 %{pfx}_lbw = phi i32 [ 0, %{pfx}_pro ], [ %{pfx}_nbw, %{pfx}_pipe ]\n\
         \x20 %{pfx}_la0 = phi <4 x float> [ zeroinitializer, %{pfx}_pro ], [ %{pfx}_m0, %{pfx}_pipe ]\n\
         \x20 %{pfx}_la1 = phi <4 x float> [ zeroinitializer, %{pfx}_pro ], [ %{pfx}_m1, %{pfx}_pipe ]\n"
    );
    let last_acc = [format!("%{pfx}_la0"), format!("%{pfx}_la1")];
    let lbs_sym = format!("%{pfx}_lbs");
    let lbw_sym = format!("%{pfx}_lbw");
    emit_mfma_skinny16_bk16_slab(
        out,
        name,
        &format!("{pfx}lm"),
        (&lbs_sym, &lbw_sym),
        &last_acc,
        &format!("{pfx}_out"),
        skinny_m,
    );
    out.push_str("  br label %ft_done\n\n");
}

fn emit_v4_load_16x16(
    out: &mut String,
    tag: &str,
    k64_sym: &str,
    ptr_sym: &str,
    unit_k_sym: &str,
    ld64_sym: &str,
) {
    let _ = write!(
        out,
        "  br i1 %is_t64, label %{tag}_w0, label %{tag}_done\n\
         {tag}_w0:\n\
         \x20 br i1 {unit_k_sym}, label %{tag}_uk, label %{tag}_ud\n\
         {tag}_uk:\n\
         \x20 br i1 %s_uk_ok, label %{tag}_uk_ld, label %{tag}_uk_j\n\
         {tag}_uk_ld:\n\
         \x20 %{tag}_ukk = add i64 {k64_sym}, %s_tk064\n\
         \x20 %{tag}_uki = add i64 %s_rmul, %{tag}_ukk\n\
         \x20 %{tag}_ukp = getelementptr inbounds float, ptr addrspace(1) {ptr_sym}, i64 %{tag}_uki\n\
         \x20 %{tag}_uklv = load <4 x float>, ptr addrspace(1) %{tag}_ukp, align 16\n\
         \x20 br label %{tag}_uk_j\n\
         {tag}_uk_j:\n\
         \x20 %{tag}_ukv = phi <4 x float> [ zeroinitializer, %{tag}_uk ], [ %{tag}_uklv, %{tag}_uk_ld ]\n\
         \x20 br label %{tag}_done\n\
         {tag}_ud:\n\
         \x20 br i1 %s_ud_ok, label %{tag}_ud_ld, label %{tag}_ud_j\n\
         {tag}_ud_ld:\n\
         \x20 %{tag}_udk = add i64 {k64_sym}, %s_nk64\n\
         \x20 %{tag}_udm = mul i64 %{tag}_udk, {ld64_sym}\n\
         \x20 %{tag}_udi = add i64 %{tag}_udm, %s_ud_g64\n\
         \x20 %{tag}_udp = getelementptr inbounds float, ptr addrspace(1) {ptr_sym}, i64 %{tag}_udi\n\
         \x20 %{tag}_udlv = load <4 x float>, ptr addrspace(1) %{tag}_udp, align 16\n\
         \x20 br label %{tag}_ud_j\n\
         {tag}_ud_j:\n\
         \x20 %{tag}_udv = phi <4 x float> [ zeroinitializer, %{tag}_ud ], [ %{tag}_udlv, %{tag}_ud_ld ]\n\
         \x20 br label %{tag}_done\n\
         {tag}_done:\n\
         \x20 %{tag}_v = phi <4 x float> [ zeroinitializer, %{tag}_entry ], [ %{tag}_ukv, %{tag}_uk_j ], [ %{tag}_udv, %{tag}_ud_j ]\n"
    );
}

fn emit_v4_store_16x16_lds(
    out: &mut String,
    lds_sym: &str,
    tag: &str,
    vec_sym: &str,
    buf_off_sym: &str,
    unit_k_sym: &str,
) {
    let _ = write!(
        out,
        "  br i1 %is_t64, label %{tag}_w0, label %{tag}_done\n\
         {tag}_w0:\n\
         \x20 %{tag}_lb = getelementptr inbounds float, ptr addrspace(3) @{lds_sym}, i32 {buf_off_sym}\n\
         \x20 br i1 {unit_k_sym}, label %{tag}_uk, label %{tag}_ud\n\
         {tag}_uk:\n"
    );
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %{tag}_e{i} = extractelement <4 x float> {vec_sym}, i32 {i}\n\
             \x20 %{tag}_p{i} = getelementptr inbounds float, ptr addrspace(3) %{tag}_lb, i32 %s_tw{i}\n\
             \x20 store float %{tag}_e{i}, ptr addrspace(3) %{tag}_p{i}, align 4\n"
        );
    }
    let _ = write!(
        out,
        "  br label %{tag}_done\n\
         {tag}_ud:\n\
         \x20 %{tag}_udp = getelementptr inbounds float, ptr addrspace(3) %{tag}_lb, i32 %s_ud_lds\n\
         \x20 store <4 x float> {vec_sym}, ptr addrspace(3) %{tag}_udp, align 16\n\
         \x20 br label %{tag}_done\n\
         {tag}_done:\n"
    );
}

/// Emits `amda_f32_mfma_m16x128_splitk` (`skinny_m = true`) or `amda_f32_mfma_128xn16_splitk`
/// (`skinny_m = false`).
fn emit_f32_mfma_skinny16_splitk(out: &mut String, name: &str, skinny_m: bool) {
    let (tm_shift, tn_shift) = if skinny_m { (4u32, 7u32) } else { (7u32, 4u32) };
    let (ptr_s, dim_s, ld_s64, tile_s, uk_s) = if skinny_m {
        ("%A", "%m", "%lda64", "%tile_m", "%ta_b")
    } else {
        ("%B", "%n", "%ldb64", "%tile_n", "%tb_n")
    };
    let (ptr_w, dim_w, ld_w64, tile_w, uk_w) = if skinny_m {
        ("%B", "%n", "%ldb64", "%tile_n", "%tb_n")
    } else {
        ("%A", "%m", "%lda64", "%tile_m", "%ta_b")
    };

    let _ = write!(
        out,
        "@{name}.lds_s = internal addrspace(3) global [512 x float] undef, align 16\n\
         @{name}.lds_w = internal addrspace(3) global [4096 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) noalias readonly %A,\n\
         \x20 ptr addrspace(1) noalias readonly %B,\n\
         \x20 ptr addrspace(1) noalias %Out,\n\
         \x20 ptr addrspace(1) noalias %ws,\n\
         \x20 ptr addrspace(1) noalias %flags,\n\
         \x20 i32 %m, i32 %n, i32 %k,\n\
         \x20 i32 %lda, i32 %ldb, i32 %ldc,\n\
         \x20 i32 %trans_a, i32 %trans_b,\n\
         \x20 i32 %split_k, float %alpha, float %beta\n\
         ) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sk_ok = icmp ugt i32 %split_k, 0\n\
         \x20 %k_ok = icmp ugt i32 %k, 0\n\
         \x20 %m_ok = icmp ugt i32 %m, 0\n\
         \x20 %n_ok = icmp ugt i32 %n, 0\n\
         \x20 %ok0 = and i1 %sk_ok, %k_ok\n\
         \x20 %ok1 = and i1 %m_ok, %n_ok\n\
         \x20 %ok = and i1 %ok0, %ok1\n\
         \x20 br i1 %ok, label %chk_split, label %exit\n\n\
         chk_split:\n\
         \x20 %kp0 = add i32 %k, %split_k\n\
         \x20 %kp1 = sub i32 %kp0, 1\n\
         \x20 %kp2 = udiv i32 %kp1, %split_k\n\
         \x20 %kp3 = add i32 %kp2, 15\n\
         \x20 %k_per_split = and i32 %kp3, -16\n\
         \x20 %k_start = mul i32 %bz, %k_per_split\n\
         \x20 %k_end0 = add i32 %k_start, %k_per_split\n\
         \x20 %k_end = call i32 @llvm.umin.i32(i32 %k_end0, i32 %k)\n\
         \x20 %has_work = icmp ult i32 %k_start, %k_end\n\
         \x20 br i1 %has_work, label %setup, label %exit\n\n\
         setup:\n\
         \x20 %tile_m = shl i32 %bx, {tm_shift}\n\
         \x20 %tile_n = shl i32 %by, {tn_shift}\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %w_half_bit = lshr i32 %wave, 1\n\
         \x20 %w_half_off = shl i32 %w_half_bit, 10\n\
         \x20 %w_sub_bit = and i32 %wave, 1\n\
         \x20 %w_sub = shl i32 %w_sub_bit, 5\n\
         \x20 %w_wave32 = shl i32 %wave, 5\n\
         \x20 %ll = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lg_odd = and i32 %lg, 1\n\
         \x20 %lg_swz = shl i32 %lg_odd, 4\n\
         \x20 %ta_b = icmp ne i32 %trans_a, 0\n\
         \x20 %tb_b = icmp ne i32 %trans_b, 0\n\
         \x20 %tb_n = xor i1 %tb_b, true\n\
         \x20 %m64 = zext i32 %m to i64\n\
         \x20 %n64 = zext i32 %n to i64\n\
         \x20 %lda64 = zext i32 %lda to i64\n\
         \x20 %ldb64 = zext i32 %ldb to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %ks64 = zext i32 %k_start to i64\n\
         \x20 %bz64 = zext i32 %bz to i64\n"
    );

    for ks in 0..4u32 {
        let _ = writeln!(out, "  %soff_{ks} = add i32 %lane, {}", ks * 64);
    }
    for wi in 0..2u32 {
        let _ = writeln!(
            out,
            "  %w_r0_{wi} = add i32 %w_sub, {}\n\
             \x20 %w_r1_{wi} = add i32 %w_r0_{wi}, %ll\n\
             \x20 %w_rs_{wi} = xor i32 %w_r1_{wi}, %lg_swz",
            wi * 16
        );
        for ks in 0..4u32 {
            let k_base = ks * 256;
            let k_xor = ks * 8;
            let _ = write!(
                out,
                "  %wk_{wi}_{ks} = shl i32 %lg, 6\n\
                 \x20 %wkb_{wi}_{ks} = add i32 %wk_{wi}_{ks}, {k_base}\n\
                 \x20 %wx_{wi}_{ks} = xor i32 %w_rs_{wi}, {k_xor}\n\
                 \x20 %wo0_{wi}_{ks} = add i32 %wkb_{wi}_{ks}, %wx_{wi}_{ks}\n\
                 \x20 %woff_{wi}_{ks} = add i32 %w_half_off, %wo0_{wi}_{ks}\n"
            );
        }
    }

    let _ = write!(
        out,
        "  %rem_k = sub i32 %k_end, %k_start\n\
         \x20 %vec_k_cnt = and i32 %rem_k, -16\n\
         \x20 %vec_k_end = add i32 %k_start, %vec_k_cnt\n\
         \x20 %vk_ok = icmp uge i32 %rem_k, 16\n\
         \x20 %lda_m4 = and i32 %lda, 3\n\
         \x20 %ldb_m4 = and i32 %ldb, 3\n\
         \x20 %lda_ok = icmp eq i32 %lda_m4, 0\n\
         \x20 %ldb_ok = icmp eq i32 %ldb_m4, 0\n\
         \x20 %ai = ptrtoint ptr addrspace(1) %A to i64\n\
         \x20 %bi = ptrtoint ptr addrspace(1) %B to i64\n\
         \x20 %ap_m16 = and i64 %ai, 15\n\
         \x20 %bp_m16 = and i64 %bi, 15\n\
         \x20 %ap_ok = icmp eq i64 %ap_m16, 0\n\
         \x20 %bp_ok = icmp eq i64 %bp_m16, 0\n\
         \x20 %m_m4 = and i32 %m, 3\n\
         \x20 %n_m4 = and i32 %n, 3\n\
         \x20 %m_al4 = icmp eq i32 %m_m4, 0\n\
         \x20 %n_al4 = icmp eq i32 %n_m4, 0\n\
         \x20 %a_al_ok = or i1 %ta_b, %m_al4\n\
         \x20 %b_al_ok = or i1 %tb_n, %n_al4\n\
         \x20 %ab_al_ok = and i1 %a_al_ok, %b_al_ok\n\
         \x20 %ld_ok = and i1 %lda_ok, %ldb_ok\n\
         \x20 %pt_ok = and i1 %ap_ok, %bp_ok\n\
         \x20 %c0 = and i1 %vk_ok, %ab_al_ok\n\
         \x20 %c1 = and i1 %ld_ok, %pt_ok\n\
         \x20 %can_vec4 = and i1 %c0, %c1\n\
         \x20 br i1 %can_vec4, label %v4_common, label %gen_from_chk\n\n\
         gen_from_chk:\n\
         \x20 br label %gen_loop\n\n\
         v4_common:\n\
         \x20 %v4_tr = lshr i32 %tid, 2\n\
         \x20 %v4_tkq = and i32 %tid, 3\n\
         \x20 %v4_tk0 = shl i32 %v4_tkq, 2\n\
         \x20 %v4_tk064 = zext i32 %v4_tk0 to i64\n\
         \x20 %v4_tkx = shl i32 %v4_tkq, 3\n\
         \x20 %v4_twe = xor i32 %v4_tr, %v4_tkx\n\
         \x20 %v4_two = xor i32 %v4_twe, 16\n\
         \x20 %v4_tkb = shl i32 %v4_tk0, 6\n\
         \x20 %v4_tw0 = add i32 %v4_tkb, %v4_twe\n\
         \x20 %v4_tw10 = add i32 %v4_tkb, 64\n\
         \x20 %v4_tw1 = add i32 %v4_tw10, %v4_two\n\
         \x20 %v4_tw20 = add i32 %v4_tkb, 128\n\
         \x20 %v4_tw2 = add i32 %v4_tw20, %v4_twe\n\
         \x20 %v4_tw30 = add i32 %v4_tkb, 192\n\
         \x20 %v4_tw3 = add i32 %v4_tw30, %v4_two\n\
         \x20 %v4_nrq = and i32 %tid, 15\n\
         \x20 %v4_nr0 = shl i32 %v4_nrq, 2\n\
         \x20 %v4_nk = lshr i32 %tid, 4\n\
         \x20 %v4_nk64 = zext i32 %v4_nk to i64\n\
         \x20 %v4_ns1 = and i32 %v4_nk, 12\n\
         \x20 %v4_ns2 = shl i32 %v4_ns1, 1\n\
         \x20 %v4_ns3 = and i32 %v4_nk, 1\n\
         \x20 %v4_ns4 = shl i32 %v4_ns3, 4\n\
         \x20 %v4_ns5 = xor i32 %v4_ns2, %v4_ns4\n\
         \x20 %v4_nrow = xor i32 %v4_nr0, %v4_ns5\n\
         \x20 %v4_nkb = shl i32 %v4_nk, 6\n\
         \x20 %v4_nlds = add i32 %v4_nkb, %v4_nrow\n\
         \x20 %w0_rg = add i32 {tile_w}, %v4_tr\n\
         \x20 %w1_rg = add i32 %w0_rg, 64\n\
         \x20 %w0_r64 = zext i32 %w0_rg to i64\n\
         \x20 %w1_r64 = zext i32 %w1_rg to i64\n\
         \x20 %w0_rmul = mul i64 %w0_r64, {ld_w64}\n\
         \x20 %w1_rmul = mul i64 %w1_r64, {ld_w64}\n\
         \x20 %w0_ng = add i32 {tile_w}, %v4_nr0\n\
         \x20 %w1_ng = add i32 %w0_ng, 64\n\
         \x20 %w0_n64 = zext i32 %w0_ng to i64\n\
         \x20 %w1_n64 = zext i32 %w1_ng to i64\n\
         \x20 %ts_end = add i32 {tile_s}, 16\n\
         \x20 %tw_end = add i32 {tile_w}, 128\n\
         \x20 %full_s = icmp ule i32 %ts_end, {dim_s}\n\
         \x20 %full_w = icmp ule i32 %tw_end, {dim_w}\n\
         \x20 %full_sw = and i1 %full_s, %full_w\n\
         \x20 br i1 %full_sw, label %ft_disp, label %v4_setup\n\n\
         ft_disp:\n\
         \x20 %ft_sd_uk = lshr i32 %tid, 4\n\
         \x20 %ft_sk_uk = and i32 %tid, 15\n\
         \x20 %ft_sk_uk64 = zext i32 %ft_sk_uk to i64\n\
         \x20 %ft_sg_uk = add i32 {tile_s}, %ft_sd_uk\n\
         \x20 %ft_sg_uk64 = zext i32 %ft_sg_uk to i64\n\
         \x20 %ft_srmul_uk = mul i64 %ft_sg_uk64, {ld_s64}\n\
         \x20 %ft_sk16 = shl i32 %ft_sk_uk, 4\n\
         \x20 %ft_slds_uk = add i32 %ft_sk16, %ft_sd_uk\n\
         \x20 %ft_sd_ud = and i32 %tid, 15\n\
         \x20 %ft_sk_ud = lshr i32 %tid, 4\n\
         \x20 %ft_sk_ud64 = zext i32 %ft_sk_ud to i64\n\
         \x20 %ft_sg_ud = add i32 {tile_s}, %ft_sd_ud\n\
         \x20 %ft_sr_ud64 = zext i32 %ft_sg_ud to i64\n\
         \x20 br i1 {uk_s}, label %ft_s1, label %ft_s0\n\
         ft_s1:\n\
         \x20 br i1 {uk_w}, label %ft11_pro, label %ft10_pro\n\
         ft_s0:\n\
         \x20 br i1 {uk_w}, label %ft01_pro, label %ft00_pro\n\n"
    );

    let ptrs_lds = (ptr_s, ld_s64, ptr_w, ld_w64);
    emit_skinny16_full_tile_mode(out, name, "ft11", ptrs_lds, (skinny_m, true, true));
    emit_skinny16_full_tile_mode(out, name, "ft10", ptrs_lds, (skinny_m, true, false));
    emit_skinny16_full_tile_mode(out, name, "ft01", ptrs_lds, (skinny_m, false, true));
    emit_skinny16_full_tile_mode(out, name, "ft00", ptrs_lds, (skinny_m, false, false));

    out.push_str(
        "ft_done:\n\
         \x20 %ft_n0 = phi <4 x float> [ %ft11_out0, %ft11_last ], [ %ft10_out0, %ft10_last ], [ %ft01_out0, %ft01_last ], [ %ft00_out0, %ft00_last ]\n\
         \x20 %ft_n1 = phi <4 x float> [ %ft11_out1, %ft11_last ], [ %ft10_out1, %ft10_last ], [ %ft01_out1, %ft01_last ], [ %ft00_out1, %ft00_last ]\n\
         \x20 %ft_has_tail = icmp ult i32 %vec_k_end, %k_end\n\
         \x20 br i1 %ft_has_tail, label %ft_tail_sync, label %epi\n\n\
         ft_tail_sync:\n",
    );
    out.push_str(BARRIER_IR);
    out.push_str("  br label %gen_loop\n\n");

    // Predicated partial-tile `<4 x float>` fallback
    let _ = write!(
        out,
        "v4_setup:\n\
         \x20 %is_t64 = icmp ult i32 %tid, 64\n\
         \x20 %s_tr = lshr i32 %tid, 2\n\
         \x20 %s_tkq = and i32 %tid, 3\n\
         \x20 %s_tk0 = shl i32 %s_tkq, 2\n\
         \x20 %s_tk064 = zext i32 %s_tk0 to i64\n\
         \x20 %s_uk_g = add i32 {tile_s}, %s_tr\n\
         \x20 %s_uk_ok = icmp ult i32 %s_uk_g, {dim_s}\n\
         \x20 %s_uk_g64 = zext i32 %s_uk_g to i64\n\
         \x20 %s_rmul = mul i64 %s_uk_g64, {ld_s64}\n\
         \x20 %s_tkb = shl i32 %s_tk0, 4\n\
         \x20 %s_tw0 = add i32 %s_tkb, %s_tr\n\
         \x20 %s_tw1 = add i32 %s_tw0, 16\n\
         \x20 %s_tw2 = add i32 %s_tw0, 32\n\
         \x20 %s_tw3 = add i32 %s_tw0, 48\n\
         \x20 %s_ud_l0 = shl i32 %s_tkq, 2\n\
         \x20 %s_nk = lshr i32 %tid, 2\n\
         \x20 %s_nk64 = zext i32 %s_nk to i64\n\
         \x20 %s_ud_g = add i32 {tile_s}, %s_ud_l0\n\
         \x20 %s_ud_ok = icmp ult i32 %s_ud_g, {dim_s}\n\
         \x20 %s_ud_g64 = zext i32 %s_ud_g to i64\n\
         \x20 %s_ud_lds = shl i32 %tid, 2\n\
         \x20 %w0_rok = icmp ult i32 %w0_rg, {dim_w}\n\
         \x20 %w1_rok = icmp ult i32 %w1_rg, {dim_w}\n\
         \x20 %w0_nok = icmp ult i32 %w0_ng, {dim_w}\n\
         \x20 %w1_nok = icmp ult i32 %w1_ng, {dim_w}\n\
         \x20 br label %v4ps_entry\n\n\
         v4ps_entry:\n"
    );

    let w0_spec = Vec64LoadSpec {
        ptr_sym: ptr_w,
        unit_k_sym: uk_w,
        r_ok_sym: "%w0_rok",
        r_mul_sym: "%w0_rmul",
        tk064_sym: "%v4_tk064",
        n_ok_sym: "%w0_nok",
        nk64_sym: "%v4_nk64",
        ld64_sym: ld_w64,
        n64_sym: "%w0_n64",
    };
    let w1_spec = Vec64LoadSpec {
        ptr_sym: ptr_w,
        unit_k_sym: uk_w,
        r_ok_sym: "%w1_rok",
        r_mul_sym: "%w1_rmul",
        tk064_sym: "%v4_tk064",
        n_ok_sym: "%w1_nok",
        nk64_sym: "%v4_nk64",
        ld64_sym: ld_w64,
        n64_sym: "%w1_n64",
    };
    let lds_s_name = format!("{name}.lds_s");
    let lds_w_name = format!("{name}.lds_w");

    emit_v4_load_16x16(out, "v4ps", "%ks64", ptr_s, uk_s, ld_s64);
    emit_v4_load_64x16(out, "v4pw0", "%ks64", &w0_spec);
    emit_v4_load_64x16(out, "v4pw1", "%ks64", &w1_spec);
    emit_v4_store_16x16_lds(out, &lds_s_name, "v4pss", "%v4ps_v", "0", uk_s);
    emit_v4_store_64x16_lds(out, &lds_w_name, "v4psw0", "%v4pw0_v", "0", uk_w);
    emit_v4_store_64x16_lds(out, &lds_w_name, "v4psw1", "%v4pw1_v", "1024", uk_w);
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %v4_kn0 = add i32 %k_start, 16\n\
         \x20 %v4_more0 = icmp ult i32 %v4_kn0, %vec_k_end\n\
         \x20 br i1 %v4_more0, label %v4_pipe, label %v4_last\n\n\
         v4_pipe:\n\
         \x20 %v4_pk = phi i32 [ %v4_kn0, %v4psw1_done ], [ %v4_pkn, %v4nsw1_done ]\n\
         \x20 %v4_pbuf_s = phi i32 [ 0, %v4psw1_done ], [ %v4_nbuf_s, %v4nsw1_done ]\n\
         \x20 %v4_pbuf_w = phi i32 [ 0, %v4psw1_done ], [ %v4_nbuf_w, %v4nsw1_done ]\n\
         \x20 %v4_a0 = phi <4 x float> [ zeroinitializer, %v4psw1_done ], [ %v4_m0, %v4nsw1_done ]\n\
         \x20 %v4_a1 = phi <4 x float> [ zeroinitializer, %v4psw1_done ], [ %v4_m1, %v4nsw1_done ]\n\
         \x20 %v4_pk64 = zext i32 %v4_pk to i64\n\
         \x20 br label %v4ns_entry\n\n\
         v4ns_entry:\n",
    );
    emit_v4_load_16x16(out, "v4ns", "%v4_pk64", ptr_s, uk_s, ld_s64);
    emit_v4_load_64x16(out, "v4nw0", "%v4_pk64", &w0_spec);
    emit_v4_load_64x16(out, "v4nw1", "%v4_pk64", &w1_spec);
    let pipe_acc_in = ["%v4_a0".to_owned(), "%v4_a1".to_owned()];
    emit_mfma_skinny16_bk16_slab(
        out,
        name,
        "v4pm",
        ("%v4_pbuf_s", "%v4_pbuf_w"),
        &pipe_acc_in,
        "v4_m",
        skinny_m,
    );
    out.push_str(
        "  %v4_nbuf_s = xor i32 %v4_pbuf_s, 256\n\
         \x20 %v4_nbuf_w = xor i32 %v4_pbuf_w, 2048\n\
         \x20 %v4_nbuf_w1 = add i32 %v4_nbuf_w, 1024\n",
    );
    emit_v4_store_16x16_lds(out, &lds_s_name, "v4nss", "%v4ns_v", "%v4_nbuf_s", uk_s);
    emit_v4_store_64x16_lds(out, &lds_w_name, "v4nsw0", "%v4nw0_v", "%v4_nbuf_w", uk_w);
    emit_v4_store_64x16_lds(out, &lds_w_name, "v4nsw1", "%v4nw1_v", "%v4_nbuf_w1", uk_w);
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %v4_pkn = add i32 %v4_pk, 16\n\
         \x20 %v4_pmore = icmp ult i32 %v4_pkn, %vec_k_end\n\
         \x20 br i1 %v4_pmore, label %v4_pipe, label %v4_last\n\n\
         v4_last:\n\
         \x20 %v4_lbuf_s = phi i32 [ 0, %v4psw1_done ], [ %v4_nbuf_s, %v4nsw1_done ]\n\
         \x20 %v4_lbuf_w = phi i32 [ 0, %v4psw1_done ], [ %v4_nbuf_w, %v4nsw1_done ]\n\
         \x20 %v4_la0 = phi <4 x float> [ zeroinitializer, %v4psw1_done ], [ %v4_m0, %v4nsw1_done ]\n\
         \x20 %v4_la1 = phi <4 x float> [ zeroinitializer, %v4psw1_done ], [ %v4_m1, %v4nsw1_done ]\n",
    );
    let last_acc_in = ["%v4_la0".to_owned(), "%v4_la1".to_owned()];
    emit_mfma_skinny16_bk16_slab(
        out,
        name,
        "v4lm",
        ("%v4_lbuf_s", "%v4_lbuf_w"),
        &last_acc_in,
        "v4_n",
        skinny_m,
    );
    out.push_str(
        "  %v4_has_tail = icmp ult i32 %vec_k_end, %k_end\n\
         \x20 br i1 %v4_has_tail, label %v4_tail_sync, label %epi\n\n\
         v4_tail_sync:\n",
    );
    out.push_str(BARRIER_IR);
    out.push_str("  br label %gen_loop\n\n");

    // -----------------------------------------------------------------------
    // Generic scalar path & k % 16 != 0 tail
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "gen_loop:\n\
         \x20 %gk = phi i32 [ %k_start, %gen_from_chk ], [ %vec_k_end, %ft_tail_sync ], [ %vec_k_end, %v4_tail_sync ], [ %gkn, %gen_body_end ]\n\
         \x20 %ga0 = phi <4 x float> [ zeroinitializer, %gen_from_chk ], [ %ft_n0, %ft_tail_sync ], [ %v4_n0, %v4_tail_sync ], [ %gn0, %gen_body_end ]\n\
         \x20 %ga1 = phi <4 x float> [ zeroinitializer, %gen_from_chk ], [ %ft_n1, %ft_tail_sync ], [ %v4_n1, %v4_tail_sync ], [ %gn1, %gen_body_end ]\n\
         \x20 %g_done = icmp uge i32 %gk, %k_end\n\
         \x20 br i1 %g_done, label %epi, label %gen_body\n\n\
         gen_body:\n\
         \x20 %gs_ld = and i32 %tid, 15\n\
         \x20 %gs_lk = lshr i32 %tid, 4\n\
         \x20 %gs_gd = add i32 {tile_s}, %gs_ld\n\
         \x20 %gs_gk = add i32 %gk, %gs_lk\n\
         \x20 %gs_dm = icmp ult i32 %gs_gd, {dim_s}\n\
         \x20 %gs_km = icmp ult i32 %gs_gk, %k_end\n\
         \x20 %gs_in = and i1 %gs_dm, %gs_km\n\
         \x20 br i1 %gs_in, label %gs_load, label %gs_store\n\
         gs_load:\n\
         \x20 %gs_gd64 = zext i32 %gs_gd to i64\n\
         \x20 %gs_gk64 = zext i32 %gs_gk to i64\n\
         \x20 %gs_uk_o = mul i64 %gs_gd64, {ld_s64}\n\
         \x20 %gs_uk_i = add i64 %gs_uk_o, %gs_gk64\n\
         \x20 %gs_ud_o = mul i64 %gs_gk64, {ld_s64}\n\
         \x20 %gs_ud_i = add i64 %gs_ud_o, %gs_gd64\n\
         \x20 %gs_gi = select i1 {uk_s}, i64 %gs_uk_i, i64 %gs_ud_i\n\
         \x20 %gs_gp = getelementptr inbounds float, ptr addrspace(1) {ptr_s}, i64 %gs_gi\n\
         \x20 %gs_lv = load float, ptr addrspace(1) %gs_gp, align 4\n\
         \x20 br label %gs_store\n\
         gs_store:\n\
         \x20 %gs_v = phi float [ 0.0, %gen_body ], [ %gs_lv, %gs_load ]\n\
         \x20 %gs_sp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_s, i32 %tid\n\
         \x20 store float %gs_v, ptr addrspace(3) %gs_sp, align 4\n\
         \x20 br label %gen_after_gs\n\
         gen_after_gs:\n"
    );

    let mut prev_label = "gs".to_owned();
    for h in 0..2u32 {
        for e in 0..4u32 {
            let p = format!("gw{h}_{e}");
            let _ = write!(
                out,
                "  %{p}_idx = add i32 %tid, {}\n\
                 \x20 %{p}_ud_d = and i32 %{p}_idx, 63\n\
                 \x20 %{p}_ud_k = lshr i32 %{p}_idx, 6\n\
                 \x20 %{p}_uk_d = lshr i32 %{p}_idx, 4\n\
                 \x20 %{p}_uk_k = and i32 %{p}_idx, 15\n\
                 \x20 %{p}_ld = select i1 {uk_w}, i32 %{p}_uk_d, i32 %{p}_ud_d\n\
                 \x20 %{p}_lk = select i1 {uk_w}, i32 %{p}_uk_k, i32 %{p}_ud_k\n\
                 \x20 %{p}_gd0 = add i32 {tile_w}, {}\n\
                 \x20 %{p}_gd = add i32 %{p}_gd0, %{p}_ld\n\
                 \x20 %{p}_gk = add i32 %gk, %{p}_lk\n\
                 \x20 %{p}_dm = icmp ult i32 %{p}_gd, {dim_w}\n\
                 \x20 %{p}_km = icmp ult i32 %{p}_gk, %k_end\n\
                 \x20 %{p}_in = and i1 %{p}_dm, %{p}_km\n\
                 \x20 br i1 %{p}_in, label %{p}_load, label %{p}_store\n\
                 {p}_load:\n\
                 \x20 %{p}_gd64 = zext i32 %{p}_gd to i64\n\
                 \x20 %{p}_gk64 = zext i32 %{p}_gk to i64\n\
                 \x20 %{p}_uk_o = mul i64 %{p}_gd64, {ld_w64}\n\
                 \x20 %{p}_uk_i = add i64 %{p}_uk_o, %{p}_gk64\n\
                 \x20 %{p}_ud_o = mul i64 %{p}_gk64, {ld_w64}\n\
                 \x20 %{p}_ud_i = add i64 %{p}_ud_o, %{p}_gd64\n\
                 \x20 %{p}_gi = select i1 {uk_w}, i64 %{p}_uk_i, i64 %{p}_ud_i\n\
                 \x20 %{p}_gp = getelementptr inbounds float, ptr addrspace(1) {ptr_w}, i64 %{p}_gi\n\
                 \x20 %{p}_lv = load float, ptr addrspace(1) %{p}_gp, align 4\n\
                 \x20 br label %{p}_store\n\
                 {p}_store:\n\
                 \x20 %{p}_v = phi float [ 0.0, %gen_after_{prev_label} ], [ %{p}_lv, %{p}_load ]\n\
                 \x20 %{p}_sx1 = and i32 %{p}_lk, 12\n\
                 \x20 %{p}_sx2 = shl i32 %{p}_sx1, 1\n\
                 \x20 %{p}_sx3 = and i32 %{p}_lk, 1\n\
                 \x20 %{p}_sx4 = shl i32 %{p}_sx3, 4\n\
                 \x20 %{p}_sx5 = xor i32 %{p}_sx2, %{p}_sx4\n\
                 \x20 %{p}_sd = xor i32 %{p}_ld, %{p}_sx5\n\
                 \x20 %{p}_sk = shl i32 %{p}_lk, 6\n\
                 \x20 %{p}_si0 = add i32 %{p}_sk, %{p}_sd\n\
                 \x20 %{p}_si = add i32 %{p}_si0, {}\n\
                 \x20 %{p}_sp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_w, i32 %{p}_si\n\
                 \x20 store float %{p}_v, ptr addrspace(3) %{p}_sp, align 4\n\
                 \x20 br label %gen_after_{p}\n\
                 gen_after_{p}:\n",
                e * 256,
                h * 64,
                h * 1024
            );
            prev_label = p;
        }
    }

    out.push_str(BARRIER_IR);
    let g_acc_in = ["%ga0".to_owned(), "%ga1".to_owned()];
    emit_mfma_skinny16_bk16_slab(out, name, "gn", ("0", "0"), &g_acc_in, "gn", skinny_m);
    out.push_str(BARRIER_IR);
    out.push_str(
        "  %gkn = add i32 %gk, 16\n\
         \x20 br label %gen_body_end\n\
         gen_body_end:\n\
         \x20 br label %gen_loop\n\n",
    );

    // -----------------------------------------------------------------------
    // Epilogue (Single-Pass Split-K or Direct / Two-Pass store)
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "epi:\n\
         \x20 %ef0 = phi <4 x float> [ %ft_n0, %ft_done ], [ %v4_n0, %v4_last ], [ %ga0, %gen_loop ]\n\
         \x20 %ef1 = phi <4 x float> [ %ft_n1, %ft_done ], [ %v4_n1, %v4_last ], [ %ga1, %gen_loop ]\n\
         \x20 %is_sk1 = icmp eq i32 %split_k, 1\n\
         \x20 %fl_i = ptrtoint ptr addrspace(1) %flags to i64\n\
         \x20 %has_fl = icmp ne i64 %fl_i, 0\n\
         \x20 %sk_gt1 = xor i1 %is_sk1, true\n\
         \x20 %use_sp = and i1 %sk_gt1, %has_fl\n\
         \x20 br i1 %use_sp, label %sp_write, label %epi_prep\n\n"
    );
    emit_single_pass_splitk_block(
        out,
        &lds_s_name,
        tm_shift,
        11,
        &["%ef0", "%ef1"],
        "sp_n",
    );
    let _ = write!(
        out,
        "epi_prep:\n\
         \x20 %ep0 = phi <4 x float> [ %ef0, %epi ], [ %sp_n0, %sp_red_loop ]\n\
         \x20 %ep1 = phi <4 x float> [ %ef1, %epi ], [ %sp_n1, %sp_red_loop ]\n\
         \x20 %writes_c = or i1 %is_sk1, %use_sp\n\
         \x20 %beta_nz = fcmp une float %beta, 0.0\n\
         \x20 %do_beta = and i1 %writes_c, %beta_nz\n\
         \x20 %out_stride = select i1 %writes_c, i32 %ldc, i32 %m\n\
         \x20 %out_stride64 = zext i32 %out_stride to i64\n\
         \x20 %mn64 = mul i64 %m64, %n64\n\
         \x20 %ws_off = mul i64 %bz64, %mn64\n\
         \x20 %ws_tp = getelementptr inbounds float, ptr addrspace(1) %ws, i64 %ws_off\n\
         \x20 %out_base = select i1 %writes_c, ptr addrspace(1) %Out, ptr addrspace(1) %ws_tp\n\
         \x20 %out_i = ptrtoint ptr addrspace(1) %out_base to i64\n\
         \x20 %out_m16 = and i64 %out_i, 15\n\
         \x20 %str_m4 = and i32 %out_stride, 3\n\
         \x20 %out_a16 = icmp eq i64 %out_m16, 0\n\
         \x20 %str_a4 = icmp eq i32 %str_m4, 0\n\
         \x20 %vec_st_ok = and i1 %out_a16, %str_a4\n\
         \x20 %av0 = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %avec = shufflevector <4 x float> %av0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %bv0 = insertelement <4 x float> poison, float %beta, i32 0\n\
         \x20 %bvec = shufflevector <4 x float> %bv0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %lrow_off = shl i32 %lg, 2\n"
    );
    if skinny_m {
        out.push_str(
            "  %erow_base = add i32 %tile_m, %lrow_off\n\
             \x20 %ecol_w = add i32 %tile_n, %w_wave32\n\
             \x20 %ecol_base = add i32 %ecol_w, %ll\n",
        );
    } else {
        out.push_str(
            "  %erow_w = add i32 %tile_m, %w_wave32\n\
             \x20 %erow_base = add i32 %erow_w, %lrow_off\n\
             \x20 %ecol_base = add i32 %tile_n, %ll\n",
        );
    }
    out.push_str(
        "  br i1 %writes_c, label %epi_scale, label %epi_start\n\n\
         epi_scale:\n\
         \x20 %es0 = fmul <4 x float> %ep0, %avec\n\
         \x20 %es1 = fmul <4 x float> %ep1, %avec\n\
         \x20 br label %epi_start\n\n\
         epi_start:\n\
         \x20 %eo0 = phi <4 x float> [ %ep0, %epi_prep ], [ %es0, %epi_scale ]\n\
         \x20 %eo1 = phi <4 x float> [ %ep1, %epi_prep ], [ %es1, %epi_scale ]\n\
         \x20 br label %est_0\n\n",
    );
    let off0 = (0u32, 0u32);
    let off1 = if skinny_m { (0u32, 16u32) } else { (16u32, 0u32) };
    emit_subtile_epilogue_store(out, "est_0", "est_1", "%eo0", "%erow_base", "%ecol_base", off0);
    emit_subtile_epilogue_store(out, "est_1", "exit", "%eo1", "%erow_base", "%ecol_base", off1);
    out.push_str("exit:\n  ret void\n}\n\n");
}

/// Fast FP32-only Pass-2 flat Split-K fallback reduction (`0 B` LDS, `64` threads / `1` Wave64).
fn emit_f32_splitk_reduce_flat(out: &mut String, name: &str) {
    let _ = write!(
        out,
        "define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) noalias readonly %ws,\n\
         \x20 ptr addrspace(1) noalias %C,\n\
         \x20 i32 %m, i32 %n, i32 %ldc, i32 %split_k, float %alpha, float %beta\n\
         ) #4 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %m4 = lshr i32 %m, 2\n\
         \x20 %tot_q = mul i32 %m4, %n\n\
         \x20 %bx64 = shl i32 %bx, 6\n\
         \x20 %gid = add i32 %bx64, %tid\n\
         \x20 %in_bnd = icmp ult i32 %gid, %tot_q\n\
         \x20 %sk_ok = icmp ugt i32 %split_k, 0\n\
         \x20 %ok = and i1 %in_bnd, %sk_ok\n\
         \x20 br i1 %ok, label %work, label %exit\n\n\
         work:\n\
         \x20 %col = udiv i32 %gid, %m4\n\
         \x20 %row4 = urem i32 %gid, %m4\n\
         \x20 %row = shl i32 %row4, 2\n\
         \x20 %m64 = zext i32 %m to i64\n\
         \x20 %n64 = zext i32 %n to i64\n\
         \x20 %col64 = zext i32 %col to i64\n\
         \x20 %row64 = zext i32 %row to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %mn64 = mul i64 %m64, %n64\n\
         \x20 %cm64 = mul i64 %col64, %m64\n\
         \x20 %base_ws = add i64 %cm64, %row64\n\
         \x20 %wp0 = getelementptr inbounds float, ptr addrspace(1) %ws, i64 %base_ws\n\
         \x20 %is_sk16 = icmp eq i32 %split_k, 16\n\
         \x20 br i1 %is_sk16, label %sk16, label %chk_sk8\n\n\
         sk16:\n"
    );
    for s in 0..16u32 {
        let _ = write!(
            out,
            "  %s16o{s} = mul i64 {s}, %mn64\n\
             \x20 %s16p{s} = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 %s16o{s}\n\
             \x20 %s16v{s} = load <4 x float>, ptr addrspace(1) %s16p{s}, align 16\n"
        );
    }
    for pair in 0..8u32 {
        let a = pair * 2;
        let b = a + 1;
        let _ = writeln!(out, "  %s16l1_{pair} = fadd <4 x float> %s16v{a}, %s16v{b}");
    }
    for quad in 0..4u32 {
        let a = quad * 2;
        let b = a + 1;
        let _ = writeln!(out, "  %s16l2_{quad} = fadd <4 x float> %s16l1_{a}, %s16l1_{b}");
    }
    out.push_str(
        "  %s16l3_0 = fadd <4 x float> %s16l2_0, %s16l2_1\n\
         \x20 %s16l3_1 = fadd <4 x float> %s16l2_2, %s16l2_3\n\
         \x20 %s16sum = fadd <4 x float> %s16l3_0, %s16l3_1\n\
         \x20 br label %store\n\n\
         chk_sk8:\n\
         \x20 %is_sk8 = icmp eq i32 %split_k, 8\n\
         \x20 br i1 %is_sk8, label %sk8, label %chk_sk4\n\n\
         sk8:\n",
    );
    for s in 0..8u32 {
        let _ = write!(
            out,
            "  %s8o{s} = mul i64 {s}, %mn64\n\
             \x20 %s8p{s} = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 %s8o{s}\n\
             \x20 %s8v{s} = load <4 x float>, ptr addrspace(1) %s8p{s}, align 16\n"
        );
    }
    out.push_str(
        "  %s8a01 = fadd <4 x float> %s8v0, %s8v1\n\
         \x20 %s8a23 = fadd <4 x float> %s8v2, %s8v3\n\
         \x20 %s8a45 = fadd <4 x float> %s8v4, %s8v5\n\
         \x20 %s8a67 = fadd <4 x float> %s8v6, %s8v7\n\
         \x20 %s8b03 = fadd <4 x float> %s8a01, %s8a23\n\
         \x20 %s8b47 = fadd <4 x float> %s8a45, %s8a67\n\
         \x20 %s8sum = fadd <4 x float> %s8b03, %s8b47\n\
         \x20 br label %store\n\n\
         chk_sk4:\n\
         \x20 %is_sk4 = icmp eq i32 %split_k, 4\n\
         \x20 br i1 %is_sk4, label %sk4, label %chk_sk2\n\n\
         sk4:\n",
    );
    for s in 0..4u32 {
        let _ = write!(
            out,
            "  %s4o{s} = mul i64 {s}, %mn64\n\
             \x20 %s4p{s} = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 %s4o{s}\n\
             \x20 %s4v{s} = load <4 x float>, ptr addrspace(1) %s4p{s}, align 16\n"
        );
    }
    out.push_str(
        "  %s4a01 = fadd <4 x float> %s4v0, %s4v1\n\
         \x20 %s4a23 = fadd <4 x float> %s4v2, %s4v3\n\
         \x20 %s4sum = fadd <4 x float> %s4a01, %s4a23\n\
         \x20 br label %store\n\n\
         chk_sk2:\n\
         \x20 %is_sk2 = icmp eq i32 %split_k, 2\n\
         \x20 br i1 %is_sk2, label %sk2, label %gen_chk\n\n\
         sk2:\n\
         \x20 %s2v0 = load <4 x float>, ptr addrspace(1) %wp0, align 16\n\
         \x20 %s2p1 = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 %mn64\n\
         \x20 %s2v1 = load <4 x float>, ptr addrspace(1) %s2p1, align 16\n\
         \x20 %s2sum = fadd <4 x float> %s2v0, %s2v1\n\
         \x20 br label %store\n\n\
         gen_chk:\n\
         \x20 %sk4_end = and i32 %split_k, -4\n\
         \x20 %mn4 = shl i64 %mn64, 2\n\
         \x20 %has_u4 = icmp uge i32 %split_k, 4\n\
         \x20 br i1 %has_u4, label %loop4, label %tail_hdr\n\n\
         loop4:\n\
         \x20 %s4 = phi i32 [ 0, %gen_chk ], [ %s4n, %loop4 ]\n\
         \x20 %p4 = phi ptr addrspace(1) [ %wp0, %gen_chk ], [ %p4n, %loop4 ]\n\
         \x20 %acc4 = phi <4 x float> [ zeroinitializer, %gen_chk ], [ %acc4n, %loop4 ]\n\
         \x20 %u0 = load <4 x float>, ptr addrspace(1) %p4, align 16\n\
         \x20 %up1 = getelementptr inbounds float, ptr addrspace(1) %p4, i64 %mn64\n\
         \x20 %u1 = load <4 x float>, ptr addrspace(1) %up1, align 16\n\
         \x20 %mn2 = shl i64 %mn64, 1\n\
         \x20 %up2 = getelementptr inbounds float, ptr addrspace(1) %p4, i64 %mn2\n\
         \x20 %u2 = load <4 x float>, ptr addrspace(1) %up2, align 16\n\
         \x20 %mn3 = add i64 %mn2, %mn64\n\
         \x20 %up3 = getelementptr inbounds float, ptr addrspace(1) %p4, i64 %mn3\n\
         \x20 %u3 = load <4 x float>, ptr addrspace(1) %up3, align 16\n\
         \x20 %ua01 = fadd <4 x float> %u0, %u1\n\
         \x20 %ua23 = fadd <4 x float> %u2, %u3\n\
         \x20 %ua = fadd <4 x float> %ua01, %ua23\n\
         \x20 %acc4n = fadd <4 x float> %acc4, %ua\n\
         \x20 %s4n = add i32 %s4, 4\n\
         \x20 %p4n = getelementptr inbounds float, ptr addrspace(1) %p4, i64 %mn4\n\
         \x20 %m4_more = icmp ult i32 %s4n, %sk4_end\n\
         \x20 br i1 %m4_more, label %loop4, label %tail_hdr\n\n\
         tail_hdr:\n\
         \x20 %ts0 = phi i32 [ 0, %gen_chk ], [ %s4n, %loop4 ]\n\
         \x20 %tacc0 = phi <4 x float> [ zeroinitializer, %gen_chk ], [ %acc4n, %loop4 ]\n\
         \x20 %tp0_off = zext i32 %ts0 to i64\n\
         \x20 %tp0_mul = mul i64 %tp0_off, %mn64\n\
         \x20 %tp0 = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 %tp0_mul\n\
         \x20 %has_tail = icmp ult i32 %ts0, %split_k\n\
         \x20 br i1 %has_tail, label %tail_loop, label %store\n\n\
         tail_loop:\n\
         \x20 %ts = phi i32 [ %ts0, %tail_hdr ], [ %tsn, %tail_loop ]\n\
         \x20 %tp = phi ptr addrspace(1) [ %tp0, %tail_hdr ], [ %tpn, %tail_loop ]\n\
         \x20 %tacc = phi <4 x float> [ %tacc0, %tail_hdr ], [ %taccn, %tail_loop ]\n\
         \x20 %tv = load <4 x float>, ptr addrspace(1) %tp, align 16\n\
         \x20 %taccn = fadd <4 x float> %tacc, %tv\n\
         \x20 %tsn = add i32 %ts, 1\n\
         \x20 %tpn = getelementptr inbounds float, ptr addrspace(1) %tp, i64 %mn64\n\
         \x20 %tmore = icmp ult i32 %tsn, %split_k\n\
         \x20 br i1 %tmore, label %tail_loop, label %store\n\n\
         store:\n\
         \x20 %sum = phi <4 x float> [ %s16sum, %sk16 ], [ %s8sum, %sk8 ], [ %s4sum, %sk4 ], [ %s2sum, %sk2 ], [ %tacc0, %tail_hdr ], [ %taccn, %tail_loop ]\n\
         \x20 %av0 = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %avec = shufflevector <4 x float> %av0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %scaled = fmul <4 x float> %sum, %avec\n\
         \x20 %cldc = mul i64 %col64, %ldc64\n\
         \x20 %cidx = add i64 %cldc, %row64\n\
         \x20 %cp = getelementptr inbounds float, ptr addrspace(1) %C, i64 %cidx\n\
         \x20 %ci = ptrtoint ptr addrspace(1) %C to i64\n\
         \x20 %cm16 = and i64 %ci, 15\n\
         \x20 %lm4 = and i32 %ldc, 3\n\
         \x20 %c_ok = icmp eq i64 %cm16, 0\n\
         \x20 %l_ok = icmp eq i32 %lm4, 0\n\
         \x20 %a16 = and i1 %c_ok, %l_ok\n\
         \x20 %beta_nz = fcmp une float %beta, 0.0\n\
         \x20 %bv0 = insertelement <4 x float> poison, float %beta, i32 0\n\
         \x20 %bvec = shufflevector <4 x float> %bv0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 br i1 %a16, label %st16, label %st4\n\n\
         st16:\n\
         \x20 br i1 %beta_nz, label %st16_b, label %st16_w\n\
         st16_b:\n\
         \x20 %oc16 = load <4 x float>, ptr addrspace(1) %cp, align 16\n\
         \x20 %bc16 = fmul <4 x float> %oc16, %bvec\n\
         \x20 %ac16 = fadd <4 x float> %scaled, %bc16\n\
         \x20 br label %st16_w\n\
         st16_w:\n\
         \x20 %out16 = phi <4 x float> [ %scaled, %st16 ], [ %ac16, %st16_b ]\n\
         \x20 store <4 x float> %out16, ptr addrspace(1) %cp, align 16\n\
         \x20 br label %exit\n\n\
         st4:\n\
         \x20 br i1 %beta_nz, label %st4_b, label %st4_w\n\
         st4_b:\n\
         \x20 %oc4 = load <4 x float>, ptr addrspace(1) %cp, align 4\n\
         \x20 %bc4 = fmul <4 x float> %oc4, %bvec\n\
         \x20 %ac4 = fadd <4 x float> %scaled, %bc4\n\
         \x20 br label %st4_w\n\
         st4_w:\n\
         \x20 %out4 = phi <4 x float> [ %scaled, %st4 ], [ %ac4, %st4_b ]\n\
         \x20 store <4 x float> %out4, ptr addrspace(1) %cp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentinel_and_target_gates() {
        assert!(is_f32_mfma_module_request(b"; AMDA_F32_MFMA_MODULE v4\0"));
        assert!(is_f32_mfma_module_request(b"  \n; AMDA_F32_MFMA_MODULE"));
        assert!(!is_f32_mfma_module_request(b"; AMDA_TILE_GEMM_MODULE v25"));
        assert!(!is_f32_mfma_module_request(b".version 7.8"));

        assert!(f32_mfma_supported(IsaTarget::Gfx942));
        assert!(f32_mfma_supported(IsaTarget::Gfx90a));
        assert!(!f32_mfma_supported(IsaTarget::Gfx1100));
        assert!(!f32_mfma_supported(IsaTarget::Gfx1030));
        assert!(emit_f32_mfma_module_llvm_ir(IsaTarget::Gfx1030).is_none());
    }

    #[test]
    fn emits_valid_ir_with_zero_spills_and_single_pass_splitk_across_cdna_isas() {
        let ir = emit_f32_mfma_module_llvm_ir(IsaTarget::Gfx942).expect("gfx942 IR");
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x4f32("));
        assert!(ir.contains(F32_MFMA_GEMM_64X64_SPLITK));
        assert!(ir.contains(F32_MFMA_GEMM_M16X128_SPLITK));
        assert!(ir.contains(F32_MFMA_GEMM_128XN16_SPLITK));
        assert!(ir.contains(F32_SPLITK_REDUCE_FLAT));
        let metas = f32_mfma_module_kernel_metadata_list();
        assert_eq!(metas.len(), F32_MFMA_KERNEL_COUNT);
        assert_eq!(metas[0].kernarg_segment_size, F32_MFMA_GEMM_KERNARG_BYTES);
        assert_eq!(metas[3].kernarg_segment_size, F32_SPLITK_REDUCE_KERNARG_BYTES);

        let llvm_as = std::path::Path::new("/usr/local/opt/llvm/bin/llvm-as");
        let opt = std::path::Path::new("/usr/local/opt/llvm/bin/opt");
        let llc = std::path::Path::new("/usr/local/opt/llvm/bin/llc");
        if llvm_as.exists() && opt.exists() && llc.exists() {
            use std::io::Write;
            use std::process::{Command, Stdio};
            let mut as_child = Command::new(llvm_as)
                .args(["-", "-o", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn llvm-as");
            as_child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(ir.as_bytes())
                .expect("write ir");
            let as_out = as_child.wait_with_output().expect("wait llvm-as");
            assert!(
                as_out.status.success(),
                "llvm-as failed: {}",
                String::from_utf8_lossy(&as_out.stderr)
            );
            let mut opt_child = Command::new(opt)
                .args(["-O3", "-o", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn opt");
            opt_child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(&as_out.stdout)
                .expect("write bc");
            let opt_out = opt_child.wait_with_output().expect("wait opt");
            assert!(
                opt_out.status.success(),
                "opt failed: {}",
                String::from_utf8_lossy(&opt_out.stderr)
            );
            for cpu in ["gfx90a", "gfx942", "gfx950"] {
                let mut llc_child = Command::new(llc)
                    .args([&format!("-mcpu={cpu}"), "-mtriple=amdgcn-amd-amdhsa", "-o", "-"])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .expect("spawn llc");
                llc_child
                    .stdin
                    .as_mut()
                    .unwrap()
                    .write_all(&opt_out.stdout)
                    .expect("write opt bc");
                let llc_out = llc_child.wait_with_output().expect("wait llc");
                assert!(
                    llc_out.status.success(),
                    "llc ({cpu}) failed: {}",
                    String::from_utf8_lossy(&llc_out.stderr)
                );
                let asm = String::from_utf8_lossy(&llc_out.stdout);
                assert!(asm.contains("v_mfma_f32_16x16x4"), "missing MFMA inst on {cpu}");
                assert!(asm.contains("global_atomic_add"), "missing single-pass atomic on {cpu}");
                assert!(
                    asm.contains("global_load_dwordx4"),
                    "missing vectorized global_load_dwordx4 on {cpu}"
                );
                assert!(
                    asm.contains("global_store_dwordx4"),
                    "missing vectorized global_store_dwordx4 on {cpu}"
                );
                assert!(
                    !asm.contains("SCRATCH_EN: 1"),
                    "unexpected register spill on {cpu} (SCRATCH_EN: 1):\n{asm}"
                );
                assert!(
                    asm.contains("vgpr_spill_count: 0"),
                    "unexpected vgpr spill on {cpu}:\n{asm}"
                );
                assert!(
                    asm.contains("sgpr_spill_count: 0"),
                    "unexpected sgpr spill on {cpu}:\n{asm}"
                );
            }
        }
    }

    #[test]
    fn swizzle_is_bijection_and_bank_conflict_free() {
        let swz = |row: u32, k: u32| (k << 6) + (row ^ ((k & 12) << 1) ^ ((k & 1) << 4));
        let mut seen = [false; 1024];
        for k in 0..16u32 {
            for row in 0..64u32 {
                let idx = swz(row, k) as usize;
                assert!(!seen[idx], "collision at row={row}, k={k} -> {idx}");
                seen[idx] = true;
            }
        }
        for ks in 0..4u32 {
            for half in [0u32, 32] {
                let mut banks16 = [false; 32];
                for lane in half..half + 32 {
                    let b16 = ((lane + ks * 64) & 31) as usize;
                    assert!(!banks16[b16], "flat16 read bank conflict ks={ks} lane={lane}");
                    banks16[b16] = true;
                }
            }
        }
        for wm in [0u32, 32] {
            for mi in 0..2u32 {
                for ks in 0..4u32 {
                    for half in [0u32, 32] {
                        let mut banks = [false; 32];
                        for t in half..half + 32 {
                            let ll = t & 15;
                            let lg = t >> 4;
                            let row = wm + mi * 16 + ll;
                            let k = ks * 4 + lg;
                            let bank = (swz(row, k) & 31) as usize;
                            assert!(
                                !banks[bank],
                                "read bank conflict wm={wm} mi={mi} ks={ks} half={half} t={t} bank={bank}"
                            );
                            banks[bank] = true;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cpu_simulation_matches_fp32_reference_single_pass_and_skinny16() {
        let swz = |row: usize, k: usize| (k << 6) + (row ^ ((k & 12) << 1) ^ ((k & 1) << 4));
        let sim_skinny16 = |m: usize,
                            n: usize,
                            k: usize,
                            ta: bool,
                            tb: bool,
                            split_k: usize,
                            alpha: f32,
                            beta: f32,
                            skinny_m: bool| {
            let lda = if ta { k } else { m };
            let ldb = if tb { n } else { k };
            let ldc = m + 4;
            let mut a = vec![0.0f32; if ta { m * lda } else { k * lda }];
            let mut b = vec![0.0f32; if tb { k * ldb } else { n * ldb }];
            let mut c_init = vec![0.0f32; n * ldc];
            for (i, v) in a.iter_mut().enumerate() {
                *v = ((i * 37 + 13) % 97) as f32 / 97.0 - 0.5;
            }
            for (i, v) in b.iter_mut().enumerate() {
                *v = ((i * 53 + 7) % 89) as f32 / 89.0 - 0.5;
            }
            for (i, v) in c_init.iter_mut().enumerate() {
                *v = ((i * 19 + 5) % 61) as f32 / 61.0 - 0.25;
            }
            let get_a = |r: usize, kk: usize| if ta { a[r * lda + kk] } else { a[kk * lda + r] };
            let get_b = |kk: usize, c: usize| if tb { b[kk * ldb + c] } else { b[c * ldb + kk] };

            let mut ref_c = c_init.clone();
            for c in 0..n {
                for r in 0..m {
                    let mut s = 0.0f64;
                    for kk in 0..k {
                        s += (get_a(r, kk) as f64) * (get_b(kk, c) as f64);
                    }
                    let old = if beta != 0.0 { c_init[c * ldc + r] as f64 } else { 0.0 };
                    ref_c[c * ldc + r] = (s * alpha as f64 + old * beta as f64) as f32;
                }
            }

            let (tm_edge, tn_edge) = if skinny_m { (16usize, 128usize) } else { (128usize, 16usize) };
            let gx = m.div_ceil(tm_edge);
            let gy = n.div_ceil(tn_edge);
            let n_tiles = gx * gy;
            let k_per_split = (k.div_ceil(split_k)).div_ceil(16) * 16;
            let active_splits = k.div_ceil(k_per_split);
            let mut ws = vec![0.0f32; n_tiles * split_k * 2048];
            let mut flags = vec![0u32; n_tiles];
            let mut c_out = c_init.clone();

            for bz in 0..split_k {
                let k_start = bz * k_per_split;
                let k_end = (k_start + k_per_split).min(k);
                for by in 0..gy {
                    for bx in 0..gx {
                        let tile_id = by * gx + bx;
                        let tm = bx * tm_edge;
                        let tn = by * tn_edge;
                        let mut acc = [[[0.0f32; 4]; 2]; 256];
                        let mut lds_s = [0.0f32; 256];
                        let mut lds_w = [0.0f32; 2048];
                        let mut k0 = k_start;
                        while k0 < k_end {
                            for (tid, lds_s_slot) in lds_s.iter_mut().enumerate() {
                                let s_ld = tid & 15;
                                let s_lk = tid >> 4;
                                let gk = k0 + s_lk;
                                *lds_s_slot = if skinny_m {
                                    if tm + s_ld < m && gk < k_end {
                                        get_a(tm + s_ld, gk)
                                    } else {
                                        0.0
                                    }
                                } else if tn + s_ld < n && gk < k_end {
                                    get_b(gk, tn + s_ld)
                                } else {
                                    0.0
                                };
                                for h in 0..2usize {
                                    for e in 0..4usize {
                                        let idx = tid + e * 256;
                                        let uk_w = if skinny_m { !tb } else { ta };
                                        let w_ld = if uk_w { idx >> 4 } else { idx & 63 };
                                        let w_lk = if uk_w { idx & 15 } else { idx >> 6 };
                                        let gkw = k0 + w_lk;
                                        let val = if skinny_m {
                                            let gc = tn + h * 64 + w_ld;
                                            if gc < n && gkw < k_end { get_b(gkw, gc) } else { 0.0 }
                                        } else {
                                            let gr = tm + h * 64 + w_ld;
                                            if gr < m && gkw < k_end { get_a(gr, gkw) } else { 0.0 }
                                        };
                                        lds_w[h * 1024 + swz(w_ld, w_lk)] = val;
                                    }
                                }
                            }
                            for (tid, acc_t) in acc.iter_mut().enumerate() {
                                let wave = tid >> 6;
                                let lane = tid & 63;
                                let w_half = (wave >> 1) * 1024;
                                let w_sub = (wave & 1) * 32;
                                let ll = lane & 15;
                                let lg = lane >> 4;
                                for ks in 0..4usize {
                                    for (wi, acc_wi) in acc_t.iter_mut().enumerate() {
                                        let mut a_tile = [[0.0f32; 4]; 16];
                                        let mut b_tile = [[0.0f32; 16]; 4];
                                        for p in 0..4usize {
                                            for d in 0..16usize {
                                                let s_val = lds_s[(ks * 4 + p) * 16 + d];
                                                let w_val =
                                                    lds_w[w_half + swz(w_sub + wi * 16 + d, ks * 4 + p)];
                                                if skinny_m {
                                                    a_tile[d][p] = s_val;
                                                    b_tile[p][d] = w_val;
                                                } else {
                                                    a_tile[d][p] = w_val;
                                                    b_tile[p][d] = s_val;
                                                }
                                            }
                                        }
                                        for (i, d_acc) in acc_wi.iter_mut().enumerate() {
                                            let r = lg * 4 + i;
                                            for p in 0..4usize {
                                                *d_acc += a_tile[r][p] * b_tile[p][ll];
                                            }
                                        }
                                    }
                                }
                            }
                            k0 += 16;
                        }
                        if split_k == 1 {
                            for (tid, acc_t) in acc.iter().enumerate() {
                                let wave = tid >> 6;
                                let lane = tid & 63;
                                let ll = lane & 15;
                                let lg = lane >> 4;
                                for (wi, acc_wi) in acc_t.iter().enumerate() {
                                    let (r0, c) = if skinny_m {
                                        (tm + lg * 4, tn + wave * 32 + wi * 16 + ll)
                                    } else {
                                        (tm + wave * 32 + wi * 16 + lg * 4, tn + ll)
                                    };
                                    if c >= n {
                                        continue;
                                    }
                                    for (i, &val) in acc_wi.iter().enumerate() {
                                        let r = r0 + i;
                                        if r < m {
                                            let old = if beta != 0.0 { c_out[c * ldc + r] } else { 0.0 };
                                            c_out[c * ldc + r] = val * alpha + old * beta;
                                        }
                                    }
                                }
                            }
                        } else if k_start < k_end {
                            // Single-pass Split-K protocol simulation.
                            let slot_base = (tile_id * split_k + bz) * 2048;
                            for (tid, acc_t) in acc.iter().enumerate() {
                                for wi in 0..2usize {
                                    ws[slot_base + tid * 8 + wi * 4..slot_base + tid * 8 + wi * 4 + 4]
                                        .copy_from_slice(&acc_t[wi]);
                                }
                            }
                            flags[tile_id] += 1;
                            if flags[tile_id] as usize == active_splits {
                                flags[tile_id] = 0;
                                for tid in 0..256usize {
                                    let mut sum = [[0.0f32; 4]; 2];
                                    for s in 0..active_splits {
                                        let rb = (tile_id * split_k + s) * 2048 + tid * 8;
                                        for wi in 0..2usize {
                                            for i in 0..4usize {
                                                sum[wi][i] += ws[rb + wi * 4 + i];
                                            }
                                        }
                                    }
                                    let wave = tid >> 6;
                                    let lane = tid & 63;
                                    let ll = lane & 15;
                                    let lg = lane >> 4;
                                    for (wi, sum_wi) in sum.iter().enumerate() {
                                        let (r0, c) = if skinny_m {
                                            (tm + lg * 4, tn + wave * 32 + wi * 16 + ll)
                                        } else {
                                            (tm + wave * 32 + wi * 16 + lg * 4, tn + ll)
                                        };
                                        if c >= n {
                                            continue;
                                        }
                                        for (i, &val) in sum_wi.iter().enumerate() {
                                            let r = r0 + i;
                                            if r < m {
                                                let old =
                                                    if beta != 0.0 { c_out[c * ldc + r] } else { 0.0 };
                                                c_out[c * ldc + r] = val * alpha + old * beta;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert!(flags.iter().all(|&f| f == 0), "unreset single-pass flags: {flags:?}");
            let mut max_err = 0.0f32;
            for c in 0..n {
                for r in 0..m {
                    let e = (c_out[c * ldc + r] - ref_c[c * ldc + r]).abs();
                    if e > max_err {
                        max_err = e;
                    }
                }
            }
            assert!(
                max_err < 1e-4,
                "skinny_m={skinny_m} m={m} n={n} k={k} ta={ta} tb={tb} sk={split_k} beta={beta}: max_err={max_err}"
            );
        };

        sim_skinny16(16, 256, 256, true, false, 16, 1.0, 0.0, true);
        sim_skinny16(16, 256, 256, false, false, 8, 0.5, 1.0, true);
        sim_skinny16(16, 256, 144, false, true, 4, 1.25, -0.5, true);
        sim_skinny16(12, 133, 37, true, true, 1, 2.0, 1.0, true);
        sim_skinny16(256, 16, 256, false, true, 16, 1.0, 0.0, false);
        sim_skinny16(256, 16, 144, false, false, 4, 0.75, 1.0, false);
        sim_skinny16(133, 11, 35, true, false, 1, 1.5, 0.5, false);
    }
}
