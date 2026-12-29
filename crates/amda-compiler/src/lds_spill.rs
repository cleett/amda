//! Shared memory beyond the hardware LDS limit.
//!
//! `sm_80`+ devices give a block up to 99 KiB of `.shared` memory, AMD workgroups get 64 KiB of LDS.
//! [`lds_spill_kernel`] derives a variant of a kernel that keeps offsets below
//! [`LDS_SPILL_LIMIT_BYTES`] in LDS and places the rest in a VRAM slot owned by the workgroup.
//! Every `.shared` access computes a flat pointer into one of the two, so dynamic offsets,
//! vectors and atomics work unchanged.
//!
//! Slots come from a slab the runtime allocates once per context. Its address is an extra last
//! kernel argument. The first work-item of a workgroup claims a slot before the kernel body and the
//! last work-item to leave the kernel releases it.
//!
//! Slab layout: `u32 slot_count`, one `u32` flag per slot from [`LDS_SPILL_FLAGS_OFFSET`], then the
//! slots from [`lds_spill_data_offset`], [`LDS_SPILL_SLOT_BYTES`] each.

use std::fmt::Write as _;

use amda_elf::{KernelArgMetadata, ValueKind};

use crate::ir::{warp_pack64_subwarp_lds_stride, IrKernel, IrParam, IrType};

/// Name suffix of kernels created by [`lds_spill_kernel`].
pub const LDS_SPILL_SUFFIX: &str = "__amda_ldsspill";
/// LDS allocated per workgroup by a spill kernel (the hardware maximum).
pub const LDS_SPILL_GROUP_BYTES: u32 = 65_536;
/// First `.shared` offset that lives in VRAM. The last 16 bytes of LDS hold slot index and exit count.
pub const LDS_SPILL_LIMIT_BYTES: u32 = LDS_SPILL_GROUP_BYTES - 16;
/// VRAM bytes per workgroup slot.
pub const LDS_SPILL_SLOT_BYTES: u32 = 36 * 1024;
/// Largest `.shared` size (static plus dynamic) accepted by CUDA on `sm_80`+.
pub const LDS_SPILL_MAX_SHARED_BYTES: u32 = 99 * 1024;
/// Offset of the first slot flag inside the slab.
pub const LDS_SPILL_FLAGS_OFFSET: u32 = 64;

const _: () = assert!(LDS_SPILL_LIMIT_BYTES + LDS_SPILL_SLOT_BYTES >= LDS_SPILL_MAX_SHARED_BYTES);

const SLAB_PARAM: &str = "__amda_lds_spill_slab";
const FENCED_BARRIER: &str = "  fence syncscope(\"workgroup\") release\n  \
                              call void @llvm.amdgcn.s.barrier()\n  \
                              fence syncscope(\"workgroup\") acquire\n";

/// Offset of slot 0 inside a slab with `slots` slots.
pub const fn lds_spill_data_offset(slots: u32) -> u32 {
    (LDS_SPILL_FLAGS_OFFSET + slots * 4).next_multiple_of(4096)
}

/// Size of a slab with `slots` slots.
pub const fn lds_spill_slab_bytes(slots: u32) -> usize {
    lds_spill_data_offset(slots) as usize + slots as usize * LDS_SPILL_SLOT_BYTES as usize
}

/// Returns `true` for kernels created by [`lds_spill_kernel`].
pub(crate) fn is_lds_spill_kernel(kernel: &IrKernel) -> bool {
    kernel.params.last().is_some_and(|p| p.name == SLAB_PARAM)
}

/// Returns `true` when `kernel` accesses `.shared` memory, so that a larger allocation is of use.
pub fn is_lds_spill_eligible(kernel: &IrKernel) -> bool {
    !is_lds_spill_kernel(kernel) && warp_pack64_subwarp_lds_stride(kernel) > 0
}

/// Derives the variant of `kernel` for workgroups with more than 64 KiB of `.shared` memory.
/// Its kernarg segment is the one of `kernel`, padded to 8 bytes, plus the slab address.
pub fn lds_spill_kernel(kernel: &IrKernel) -> Option<IrKernel> {
    if !is_lds_spill_eligible(kernel) {
        return None;
    }
    let mut k = kernel.clone();
    let offset = k.metadata.kernarg_segment_size.next_multiple_of(8);
    k.name.push_str(LDS_SPILL_SUFFIX);
    k.metadata.name.clone_from(&k.name);
    k.metadata.symbol = format!("{}.kd", k.name);
    k.metadata.group_segment_fixed_size = LDS_SPILL_GROUP_BYTES;
    k.metadata.kernarg_segment_size = offset + 8;
    k.metadata.args.push(KernelArgMetadata {
        name: SLAB_PARAM.to_owned(),
        offset,
        size: 8,
        value_kind: ValueKind::GlobalBuffer,
    });
    k.params.push(IrParam {
        name: SLAB_PARAM.to_owned(),
        ty: IrType::U64,
        offset,
        size: 8,
        align: 8,
        is_global_ptr: true,
    });
    Some(k)
}

/// Claims a slot and defines `%__amda_spill_base`, biased so that `base + shared offset` is the
/// address of a spilled byte. Emitted between the entry allocas and the kernel body.
pub(crate) fn emit_prologue(out: &mut String, lds: &str) {
    let slab = format!("%arg_{SLAB_PARAM}");
    let slot_ptr = LDS_SPILL_LIMIT_BYTES;
    let exit_ptr = LDS_SPILL_LIMIT_BYTES + 4;
    let _ = write!(
        out,
        "  %__amda_spill_wx = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %__amda_spill_wy = call i32 @llvm.amdgcn.workitem.id.y()\n\
         \x20 %__amda_spill_wz = call i32 @llvm.amdgcn.workitem.id.z()\n\
         \x20 %__amda_spill_wxy = or i32 %__amda_spill_wx, %__amda_spill_wy\n\
         \x20 %__amda_spill_wxyz = or i32 %__amda_spill_wxy, %__amda_spill_wz\n\
         \x20 %__amda_spill_first = icmp eq i32 %__amda_spill_wxyz, 0\n\
         \x20 %__amda_spill_slots = load i32, ptr addrspace(1) {slab}, align 4\n\
         \x20 %__amda_spill_slot_ptr = getelementptr i8, ptr addrspace(3) {lds}, i32 {slot_ptr}\n\
         \x20 %__amda_spill_exit_ptr = getelementptr i8, ptr addrspace(3) {lds}, i32 {exit_ptr}\n\
         \x20 br i1 %__amda_spill_first, label %__amda_spill_claim, label %__amda_spill_claimed\n\n\
         __amda_spill_claim:\n\
         \x20 %__amda_spill_gx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %__amda_spill_gy = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %__amda_spill_gz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %__amda_spill_hy = mul i32 %__amda_spill_gy, 7\n\
         \x20 %__amda_spill_hz = mul i32 %__amda_spill_gz, 13\n\
         \x20 %__amda_spill_h0 = add i32 %__amda_spill_gx, %__amda_spill_hy\n\
         \x20 %__amda_spill_h1 = add i32 %__amda_spill_h0, %__amda_spill_hz\n\
         \x20 %__amda_spill_hint = urem i32 %__amda_spill_h1, %__amda_spill_slots\n\
         \x20 br label %__amda_spill_try\n\n\
         __amda_spill_try:\n\
         \x20 %__amda_spill_cand = phi i32 [ %__amda_spill_hint, %__amda_spill_claim ], [ %__amda_spill_next, %__amda_spill_busy ]\n\
         \x20 %__amda_spill_cand4 = shl i32 %__amda_spill_cand, 2\n\
         \x20 %__amda_spill_flag_off = add i32 %__amda_spill_cand4, {LDS_SPILL_FLAGS_OFFSET}\n\
         \x20 %__amda_spill_flag = getelementptr i8, ptr addrspace(1) {slab}, i32 %__amda_spill_flag_off\n\
         \x20 %__amda_spill_cas = cmpxchg ptr addrspace(1) %__amda_spill_flag, i32 0, i32 1 syncscope(\"agent\") acquire monotonic\n\
         \x20 %__amda_spill_got = extractvalue {{ i32, i1 }} %__amda_spill_cas, 1\n\
         \x20 br i1 %__amda_spill_got, label %__amda_spill_store, label %__amda_spill_busy\n\n\
         __amda_spill_busy:\n\
         \x20 %__amda_spill_inc = add i32 %__amda_spill_cand, 1\n\
         \x20 %__amda_spill_next = urem i32 %__amda_spill_inc, %__amda_spill_slots\n\
         \x20 br label %__amda_spill_try\n\n\
         __amda_spill_store:\n\
         \x20 store i32 %__amda_spill_cand, ptr addrspace(3) %__amda_spill_slot_ptr, align 4\n\
         \x20 store i32 0, ptr addrspace(3) %__amda_spill_exit_ptr, align 4\n\
         \x20 br label %__amda_spill_claimed\n\n\
         __amda_spill_claimed:\n\
         {FENCED_BARRIER}\
         \x20 %__amda_spill_slot = load i32, ptr addrspace(3) %__amda_spill_slot_ptr, align 4\n\
         \x20 %__amda_spill_f4 = shl i32 %__amda_spill_slots, 2\n\
         \x20 %__amda_spill_fend = add i32 %__amda_spill_f4, {flags_round}\n\
         \x20 %__amda_spill_data = and i32 %__amda_spill_fend, -4096\n\
         \x20 %__amda_spill_data64 = zext i32 %__amda_spill_data to i64\n\
         \x20 %__amda_spill_slot64 = zext i32 %__amda_spill_slot to i64\n\
         \x20 %__amda_spill_soff = mul i64 %__amda_spill_slot64, {LDS_SPILL_SLOT_BYTES}\n\
         \x20 %__amda_spill_doff = add i64 %__amda_spill_data64, %__amda_spill_soff\n\
         \x20 %__amda_spill_boff = sub i64 %__amda_spill_doff, {LDS_SPILL_LIMIT_BYTES}\n\
         \x20 %__amda_spill_base = getelementptr i8, ptr addrspace(1) {slab}, i64 %__amda_spill_boff\n",
        flags_round = LDS_SPILL_FLAGS_OFFSET + 4095,
    );
}

/// Emits the flat pointer for `.shared` offset `off32` into `ptr`; `t` holds fresh SSA names.
pub(crate) fn emit_addr(out: &mut String, lds: &str, off32: &str, ptr: &str, t: &[String; 6]) {
    let [in_lds, lds_ptr, lds_flat, off64, vram_ptr, vram_flat] = t;
    let _ = write!(
        out,
        "  {in_lds} = icmp ult i32 {off32}, {LDS_SPILL_LIMIT_BYTES}\n\
         \x20 {lds_ptr} = getelementptr i8, ptr addrspace(3) {lds}, i32 {off32}\n\
         \x20 {lds_flat} = addrspacecast ptr addrspace(3) {lds_ptr} to ptr\n\
         \x20 {off64} = zext i32 {off32} to i64\n\
         \x20 {vram_ptr} = getelementptr i8, ptr addrspace(1) %__amda_spill_base, i64 {off64}\n\
         \x20 {vram_flat} = addrspacecast ptr addrspace(1) {vram_ptr} to ptr\n\
         \x20 {ptr} = select i1 {in_lds}, ptr {lds_flat}, ptr {vram_flat}\n"
    );
}

/// Branch that replaces `ret void` in the kernel body.
pub(crate) const RETURN: &str = "  br label %__amda_spill_exit\n";

/// Common exit: the last work-item of the workgroup releases the slot.
pub(crate) fn emit_epilogue(out: &mut String) {
    let slab = format!("%arg_{SLAB_PARAM}");
    let _ = write!(
        out,
        "__amda_spill_exit:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 %__amda_spill_left = atomicrmw add ptr addrspace(3) %__amda_spill_exit_ptr, i32 1 syncscope(\"workgroup\") acq_rel\n\
         \x20 %__amda_spill_left1 = add i32 %__amda_spill_left, 1\n\
         \x20 %__amda_spill_dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()\n\
         \x20 %__amda_spill_px = getelementptr inbounds i8, ptr addrspace(4) %__amda_spill_dp, i32 4\n\
         \x20 %__amda_spill_py = getelementptr inbounds i8, ptr addrspace(4) %__amda_spill_dp, i32 6\n\
         \x20 %__amda_spill_pz = getelementptr inbounds i8, ptr addrspace(4) %__amda_spill_dp, i32 8\n\
         \x20 %__amda_spill_sx = load i16, ptr addrspace(4) %__amda_spill_px, align 2\n\
         \x20 %__amda_spill_sy = load i16, ptr addrspace(4) %__amda_spill_py, align 2\n\
         \x20 %__amda_spill_sz = load i16, ptr addrspace(4) %__amda_spill_pz, align 2\n\
         \x20 %__amda_spill_sx32 = zext i16 %__amda_spill_sx to i32\n\
         \x20 %__amda_spill_sy32 = zext i16 %__amda_spill_sy to i32\n\
         \x20 %__amda_spill_sz32 = zext i16 %__amda_spill_sz to i32\n\
         \x20 %__amda_spill_sxy = mul i32 %__amda_spill_sx32, %__amda_spill_sy32\n\
         \x20 %__amda_spill_size = mul i32 %__amda_spill_sxy, %__amda_spill_sz32\n\
         \x20 %__amda_spill_last = icmp eq i32 %__amda_spill_left1, %__amda_spill_size\n\
         \x20 br i1 %__amda_spill_last, label %__amda_spill_release, label %__amda_spill_ret\n\n\
         __amda_spill_release:\n\
         \x20 %__amda_spill_rel4 = shl i32 %__amda_spill_slot, 2\n\
         \x20 %__amda_spill_rel_off = add i32 %__amda_spill_rel4, {LDS_SPILL_FLAGS_OFFSET}\n\
         \x20 %__amda_spill_rel = getelementptr i8, ptr addrspace(1) {slab}, i32 %__amda_spill_rel_off\n\
         \x20 store atomic i32 0, ptr addrspace(1) %__amda_spill_rel syncscope(\"agent\") release, align 4\n\
         \x20 br label %__amda_spill_ret\n\n\
         __amda_spill_ret:\n\
         \x20 ret void\n"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{emit_llvm_ir, lower_ptx_to_ir, IrModule};
    use crate::{parse_ptx, Compiler, CompileTier};
    use amda_elf::IsaTarget;

    fn lower(body: &str, target: IsaTarget) -> IrModule {
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .extern .shared .align 16 .b8 dyn[];\n\
             .visible .entry k(.param .u64 out, .param .u32 n) {{\n\
             .reg .pred %p<4>;\n.reg .b32 %r<16>;\n.reg .b64 %rd<8>;\n.reg .f32 %f<8>;\n\
             {body}\n}}\n"
        );
        lower_ptx_to_ir(&parse_ptx(&ptx).expect("ptx"), target).expect("ir")
    }

    const SHARED_BODY: &str = "ld.param.u64 %rd1, [out];\n\
         ld.param.u32 %r1, [n];\n\
         cvta.to.global.u64 %rd2, %rd1;\n\
         mov.u32 %r2, %tid.x;\n\
         setp.ge.u32 %p1, %r2, %r1;\n\
         @%p1 ret;\n\
         mul.lo.u32 %r3, %r2, 16;\n\
         mov.u32 %r4, dyn;\n\
         add.u32 %r5, %r4, %r3;\n\
         st.shared.v4.b32 [%r5], {%r2, %r2, %r2, %r2};\n\
         atom.shared.add.u32 %r6, [%r5+4], 1;\n\
         bar.sync 0;\n\
         ld.shared.u32 %r7, [%r5+4];\n\
         st.global.u32 [%rd2], %r7;\n\
         ret;";

    #[test]
    fn slab_layout_covers_the_cuda_maximum() {
        assert_eq!(lds_spill_data_offset(144), 4096);
        assert_eq!(lds_spill_data_offset(1008), 4096);
        assert_eq!(lds_spill_data_offset(1009), 8192);
        assert_eq!(lds_spill_slab_bytes(144), 4096 + 144 * 36 * 1024);
    }

    #[test]
    fn spill_variant_adds_the_slab_argument_and_routes_every_shared_access() {
        let module = lower(SHARED_BODY, IsaTarget::Gfx1030);
        let k = &module.kernels[0];
        let spill = lds_spill_kernel(k).expect("eligible");
        assert_eq!(k.metadata.kernarg_segment_size, 16);
        assert_eq!(spill.metadata.kernarg_segment_size, 24);
        assert_eq!(spill.metadata.args.last().map(|a| (a.offset, a.size)), Some((16, 8)));
        assert!(lds_spill_kernel(&spill).is_none(), "a spill kernel is not spilled again");

        let ll = emit_llvm_ir(
            &IrModule { target: IsaTarget::Gfx1030, kernels: vec![spill] },
            IsaTarget::Gfx1030,
        );
        let (_, body) = ll.split_once("__amda_spill_claimed:").expect("claim code");
        let (body, tail) = body.split_once("__amda_spill_exit:").expect("exit code");
        assert_eq!(body.matches("ret void").count(), 0, "returns must release the slot:\n{body}");
        assert_eq!(tail.matches("ret void").count(), 1);
        assert_eq!(body.matches("fence syncscope(\"workgroup\") acquire").count(), 2);
        assert!(body.contains("icmp ugt i32") && body.contains(", 65504"), "{body}");
        assert!(body.contains("icmp ugt i32") && body.contains(", 65516"), "{body}");
        assert!(body.contains("sub i32") && body.contains(", 65520"), "{body}");
        assert!(body.contains("@llvm.amdgcn.ballot.i32("), "{body}");
        assert!(body.contains("select i1") && body.contains("addrspacecast ptr addrspace(3)"), "{body}");
        assert!(body.contains("getelementptr i8, ptr addrspace(1) %__amda_spill_base, i64"), "{body}");
        assert!(body.contains("store <4 x i32>") && body.contains("ptr addrspace(3)"), "{body}");
        assert!(body.contains("store <4 x i32>") && body.contains("ptr addrspace(1)"), "{body}");
        assert!(body.contains("load i32, ptr addrspace(3)"), "{body}");
        assert!(body.contains("load i32, ptr addrspace(1)"), "{body}");
        assert!(body.contains("atomicrmw add ptr "), "{body}");
        assert!(!body.contains("atomicrmw add ptr addrspace(3)"), "{body}");
        assert!(!ll.contains("readonly %arg___amda_lds_spill_slab"), "{ll}");
    }

    #[test]
    fn m14p5_const_shared_offsets_bypass_flat_select_in_lds_spill() {
        let ptx = ".version 8.0\n.target sm_80\n.address_size 64\n\
                   .shared .align 16 .b8 sbuf[72000];\n\
                   .visible .entry k_const(.param .u64 out) {\n\
                   .reg .b32 %r<4>;\n.reg .b64 %rd<4>;\n\
                   ld.param.u64 %rd1, [out];\n\
                   cvta.to.global.u64 %rd2, %rd1;\n\
                   ld.shared.u32 %r1, [sbuf];\n\
                   st.shared.u32 [sbuf+70000], %r1;\n\
                   st.global.u32 [%rd2], %r1;\n\
                   ret;\n}\n";
        let module = lower_ptx_to_ir(&parse_ptx(ptx).expect("ptx"), IsaTarget::Gfx942).expect("ir");
        let spill = lds_spill_kernel(&module.kernels[0]).expect("eligible");
        let ll = emit_llvm_ir(
            &IrModule { target: IsaTarget::Gfx942, kernels: vec![spill] },
            IsaTarget::Gfx942,
        );
        crate::ir::validate_llvm_ir(&ll).expect("valid LLVM IR");
        let (_, body) = ll.split_once("__amda_spill_claimed:").expect("claim code");
        let (body, _) = body.split_once("__amda_spill_exit:").expect("exit code");
        assert!(body.contains("load i32, ptr addrspace(3)"), "{body}");
        assert!(body.contains("store i32") && body.contains("ptr addrspace(1)"), "{body}");
        assert!(!body.contains("select i1"), "const offsets must avoid flat select:\n{body}");
        assert!(!body.contains("addrspacecast"), "const offsets must avoid addrspacecast:\n{body}");
    }

    #[test]
    fn kernels_without_shared_memory_have_no_spill_variant() {
        let module = lower("ret;", IsaTarget::Gfx1030);
        assert!(!is_lds_spill_eligible(&module.kernels[0]));
        assert!(lds_spill_kernel(&module.kernels[0]).is_none());
    }

    #[test]
    fn spill_variant_compiles_for_wave32_and_wave64_targets() {
        if !crate::cache::tier1_has_external_llvm() {
            return;
        }
        let compiler = Compiler::with_cache_dir(None);
        for target in [IsaTarget::Gfx1030, IsaTarget::Gfx1100, IsaTarget::Gfx942] {
            let module = lower(SHARED_BODY, target);
            let spill = lds_spill_kernel(&module.kernels[0]).expect("eligible");
            let art = compiler
                .compile_ir_at_tier(
                    &IrModule { target, kernels: vec![spill] },
                    target,
                    CompileTier::Tier1Optimizing,
                )
                .expect("compile");
            assert_eq!(art.tier, CompileTier::Tier1Optimizing);
            assert!(!art.hsaco.is_empty());
        }
    }
}
