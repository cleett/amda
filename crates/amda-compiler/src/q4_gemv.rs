//! Native AMDGPU Wave64 / Wave32 Quantized `Q4_0 × F32 -> F32` GEMV LLVM IR emitter.
//!
//! Computes `y[r] = sum_{c=0..cols-1} dequant(W_q4_0[r, c]) * x_f32[c]` where each `Q4_0` block
//! stores `32` symmetric 4-bit weights in `18` bytes (`f16` scale `d` at `+0`, `16` packed nibble
//! bytes `qs` at `+2..+18`: low nibbles `w[0..16] = (qs[j] & 0xF) - 8`, high nibbles
//! `w[16..32] = (qs[j] >> 4) - 8`).
//!
//! Launch geometry (identical on Wave64 CDNA and Wave32 RDNA):
//! * `block = (256, 1, 1)` = `4` output rows per workgroup (`64` threads cooperate on each row =
//!   one full Wave64 wavefront on CDNA `gfx908`/`90a`/`942`/`950`, or two Wave32s on RDNA).
//! * `grid = (ceil(rows / 4), 1, 1)`.
//! * Within each 64-thread row group, `4` lanes cooperate on each `32`-weight `Q4_0` block
//!   (`16` blocks = `512` weights processed per loop step across all 64 lanes!), issuing `align 16`
//!   vectorized `<4 x float>` (`global_load_dwordx4`) activation loads + `ds_swizzle_b32` intra-32
//!   butterfly reductions + `16 B` LDS cross-half-row final sum.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Sentinel string passed to `cuModuleLoadData` to request the native `Q4_0` GEMV module.
pub const Q4_GEMV_MODULE_SENTINEL: &str = "; AMDA_Q4_GEMV_MODULE";
/// Exported kernel symbol name for native `Q4_0 × F32 -> F32` GEMV.
pub const Q4_GEMV_KERNEL_NAME: &str = "amda_q4_gemv_f32";
/// Output rows computed per `256`-thread workgroup (`64` threads per row).
pub const Q4_GEMV_ROWS_PER_BLOCK: u32 = 4;
/// Static LDS bytes per workgroup (`[4 x float]` = 16 B).
pub const Q4_GEMV_LDS_BYTES: u32 = 16;
/// Kernarg segment byte size (`3` pointers + `2` `u32` = `32` B).
pub const Q4_GEMV_KERNARG_BYTES: u32 = 32;

const Q4_DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128-",
    "i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-",
    "n32:64-S32-A5-G1-ni:7:8"
);

/// Returns `true` when `data` starts with [`Q4_GEMV_MODULE_SENTINEL`].
pub fn is_q4_gemv_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(Q4_GEMV_MODULE_SENTINEL.as_bytes())
}

/// Baseline [`KernelMetadata`] for [`Q4_GEMV_KERNEL_NAME`] on `target`.
pub fn q4_gemv_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        name: Q4_GEMV_KERNEL_NAME.to_owned(),
        symbol: format!("{Q4_GEMV_KERNEL_NAME}.kd"),
        kernarg_segment_size: Q4_GEMV_KERNARG_BYTES,
        group_segment_fixed_size: Q4_GEMV_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: 256,
        args: vec![
            KernelArgMetadata {
                name: "w_ptr".to_owned(),
                offset: 0,
                size: 8,
                value_kind: ValueKind::GlobalBuffer,
            },
            KernelArgMetadata {
                name: "x_ptr".to_owned(),
                offset: 8,
                size: 8,
                value_kind: ValueKind::GlobalBuffer,
            },
            KernelArgMetadata {
                name: "y_ptr".to_owned(),
                offset: 16,
                size: 8,
                value_kind: ValueKind::GlobalBuffer,
            },
            KernelArgMetadata {
                name: "rows".to_owned(),
                offset: 24,
                size: 4,
                value_kind: ValueKind::ByValue,
            },
            KernelArgMetadata {
                name: "cols".to_owned(),
                offset: 28,
                size: 4,
                value_kind: ValueKind::ByValue,
            },
        ],
    }
}

/// Emits standalone `amdgcn-amd-amdhsa` LLVM IR for [`Q4_GEMV_KERNEL_NAME`] on `target`.
pub fn emit_q4_gemv_module_llvm_ir(target: IsaTarget) -> String {
    let wave_feat = if target.native_wave_size() == 32 {
        "+wavefrontsize32,-wavefrontsize64"
    } else {
        "-wavefrontsize32,+wavefrontsize64"
    };

    let mut out = String::with_capacity(8192);
    let _ = writeln!(out, "; AMDA Native Wave64/Wave32 Q4_0 GEMV Module ({target})");
    let _ = writeln!(out, "target datalayout = \"{Q4_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");

    let _ = writeln!(
        out,
        "@{Q4_GEMV_KERNEL_NAME}.lds = internal unnamed_addr addrspace(3) global [4 x float] poison, align 16\n"
    );
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #3\n\
         declare float @llvm.fma.f32(float, float, float) #1\n\n",
    );

    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{Q4_GEMV_KERNEL_NAME}(\
         ptr addrspace(1) noalias readonly %W, \
         ptr addrspace(1) noalias readonly %X, \
         ptr addrspace(1) noalias writeonly %Y, \
         i32 %rows, i32 %cols) #0 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %row_wg = lshr i32 %tid, 6\n\
         \x20 %lane64 = and i32 %tid, 63\n\
         \x20 %wg4 = shl i32 %wg, 2\n\
         \x20 %row = add i32 %wg4, %row_wg\n\
         \x20 %row_ok = icmp ult i32 %row, %rows\n\
         \x20 %nblocks = lshr i32 %cols, 5\n\
         \x20 %b_in_step = lshr i32 %lane64, 2\n\
         \x20 %sub = and i32 %lane64, 3\n\
         \x20 %sub4 = shl i32 %sub, 2\n\
         \x20 %q_off32 = add i32 %sub4, 2\n\
         \x20 %q_off64 = zext i32 %q_off32 to i64\n\
         \x20 %row64 = zext i32 %row to i64\n\
         \x20 %nb64 = zext i32 %nblocks to i64\n\
         \x20 %row_blk_base = mul i64 %row64, %nb64\n\
         \x20 %has_work = and i1 %row_ok, true\n\
         \x20 %nb_gt0 = icmp ugt i32 %nblocks, 0\n\
         \x20 %enter_loop = and i1 %row_ok, %nb_gt0\n\
         \x20 br i1 %enter_loop, label %loop, label %reduce\n\n\
         loop:\n\
         \x20 %b_base = phi i32 [ 0, %entry ], [ %b_next, %loop_latch ]\n\
         \x20 %acc = phi float [ 0.0, %entry ], [ %acc_next, %loop_latch ]\n\
         \x20 %blk = add i32 %b_base, %b_in_step\n\
         \x20 %blk_ok = icmp ult i32 %blk, %nblocks\n\
         \x20 br i1 %blk_ok, label %blk_body, label %loop_latch\n\n\
         blk_body:\n\
         \x20 %blk64 = zext i32 %blk to i64\n\
         \x20 %gblk = add i64 %row_blk_base, %blk64\n\
         \x20 %byte_base = mul i64 %gblk, 18\n\
         \x20 %d_ptr = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %byte_base\n\
         \x20 %d_h = load half, ptr addrspace(1) %d_ptr, align 2\n\
         \x20 %d_f = fpext half %d_h to float\n\
         \x20 %q_byte = add i64 %byte_base, %q_off64\n\
         \x20 %q_ptr = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %q_byte\n\
         \x20 %q32 = load i32, ptr addrspace(1) %q_ptr, align 2\n\
         \x20 %x_idx_base = shl i32 %blk, 5\n\
         \x20 %x_lo_idx32 = add i32 %x_idx_base, %sub4\n\
         \x20 %x_hi_idx32 = add i32 %x_lo_idx32, 16\n\
         \x20 %x_lo_idx64 = zext i32 %x_lo_idx32 to i64\n\
         \x20 %x_hi_idx64 = zext i32 %x_hi_idx32 to i64\n\
         \x20 %x_lo_ptr = getelementptr inbounds float, ptr addrspace(1) %X, i64 %x_lo_idx64\n\
         \x20 %x_hi_ptr = getelementptr inbounds float, ptr addrspace(1) %X, i64 %x_hi_idx64\n\
         \x20 %x_lo_vec = load <4 x float>, ptr addrspace(1) %x_lo_ptr, align 4\n\
         \x20 %x_hi_vec = load <4 x float>, ptr addrspace(1) %x_hi_ptr, align 4\n",
    );

    let mut dot_cur = "0.0".to_owned();
    for j in 0..4 {
        let sh_lo = j * 8;
        let sh_hi = j * 8 + 4;
        let _ = writeln!(out, "  %xlo{j} = extractelement <4 x float> %x_lo_vec, i32 {j}");
        let _ = writeln!(out, "  %xhi{j} = extractelement <4 x float> %x_hi_vec, i32 {j}");
        if sh_lo == 0 {
            let _ = writeln!(out, "  %nlo_u{j} = and i32 %q32, 15");
        } else {
            let _ = writeln!(out, "  %slo{j} = lshr i32 %q32, {sh_lo}");
            let _ = writeln!(out, "  %nlo_u{j} = and i32 %slo{j}, 15");
        }
        let _ = writeln!(out, "  %shi{j} = lshr i32 %q32, {sh_hi}");
        let _ = writeln!(out, "  %nhi_u{j} = and i32 %shi{j}, 15");
        let _ = writeln!(out, "  %nlo_s{j} = sub nsw i32 %nlo_u{j}, 8");
        let _ = writeln!(out, "  %nhi_s{j} = sub nsw i32 %nhi_u{j}, 8");
        let _ = writeln!(out, "  %wlo{j} = sitofp i32 %nlo_s{j} to float");
        let _ = writeln!(out, "  %whi{j} = sitofp i32 %nhi_s{j} to float");
        let _ = writeln!(
            out,
            "  %d1_{j} = call float @llvm.fma.f32(float %wlo{j}, float %xlo{j}, float {dot_cur})"
        );
        let _ = writeln!(
            out,
            "  %d2_{j} = call float @llvm.fma.f32(float %whi{j}, float %xhi{j}, float %d1_{j})"
        );
        dot_cur = format!("%d2_{j}");
    }

    let _ = write!(
        out,
        "  %acc_upd = call float @llvm.fma.f32(float %d_f, float {dot_cur}, float %acc)\n\
         \x20 br label %loop_latch\n\n\
         loop_latch:\n\
         \x20 %acc_next = phi float [ %acc, %loop ], [ %acc_upd, %blk_body ]\n\
         \x20 %b_next = add i32 %b_base, 16\n\
         \x20 %more = icmp ult i32 %b_next, %nblocks\n\
         \x20 br i1 %more, label %loop, label %reduce\n\n\
         reduce:\n\
         \x20 %r_init = phi float [ 0.0, %entry ], [ %acc_next, %loop_latch ]\n"
    );

    let mut r_cur = "%r_init".to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %ri_{step} = bitcast float {r_cur} to i32\n\
             \x20 %sw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %ri_{step}, i32 {mask})\n\
             \x20 %rf_{step} = bitcast i32 %sw_{step} to float\n\
             \x20 %rs_{step} = fadd float {r_cur}, %rf_{step}\n"
        );
        r_cur = format!("%rs_{step}");
    }

    let _ = write!(
        out,
        "  %is_l32 = icmp eq i32 %lane64, 32\n\
         \x20 br i1 %is_l32, label %lds_wr, label %lds_sync\n\n\
         lds_wr:\n\
         \x20 %lds_wptr = getelementptr inbounds float, ptr addrspace(3) @{Q4_GEMV_KERNEL_NAME}.lds, i32 %row_wg\n\
         \x20 store float {r_cur}, ptr addrspace(3) %lds_wptr, align 4\n\
         \x20 br label %lds_sync\n\n\
         lds_sync:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 %is_l0 = icmp eq i32 %lane64, 0\n\
         \x20 %do_out = and i1 %is_l0, %row_ok\n\
         \x20 br i1 %do_out, label %write_out, label %exit\n\n\
         write_out:\n\
         \x20 %lds_rptr = getelementptr inbounds float, ptr addrspace(3) @{Q4_GEMV_KERNEL_NAME}.lds, i32 %row_wg\n\
         \x20 %hi_half = load float, ptr addrspace(3) %lds_rptr, align 4\n\
         \x20 %total = fadd float {r_cur}, %hi_half\n\
         \x20 %y_ptr = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %row64\n\
         \x20 store float %total, ptr addrspace(1) %y_ptr, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );

    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    out.push_str("attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    out.push_str("attributes #2 = { convergent nocallback nofree nounwind willreturn }\n");
    out.push_str("attributes #3 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::validate_llvm_ir;

    #[test]
    fn q4_gemv_llvm_ir_validates_for_cdna_wave64_and_rdna_wave32() {
        for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100, IsaTarget::Gfx1151, IsaTarget::Gfx1201] {
            let ir = emit_q4_gemv_module_llvm_ir(target);
            assert!(ir.contains("define amdgpu_kernel void @amda_q4_gemv_f32("));
            assert!(ir.contains("load <4 x float>"));
            validate_llvm_ir(&ir).expect("q4_gemv LLVM IR must validate");
        }
    }
}
