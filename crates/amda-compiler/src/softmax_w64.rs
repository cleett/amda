//! On-demand Tier-1 Wave64 AMDGPU Softmax LLVM IR module (`+0 B` `core_builtin.amda-aot`).
//!
//! Emits `; AMDA_SOFTMAX_W64_MODULE v1` containing three zero-LDS, zero-barrier, Wave64-native
//! contiguous row-wise softmax kernels (`block = 256` = 4 Wave64s = 4 rows/WG):
//! * [`SOFTMAX_W64_BF16_KERNEL_NAME`] (`amda_softmax_w64_bf16`)
//! * [`SOFTMAX_W64_F16_KERNEL_NAME`] (`amda_softmax_w64_f16`)
//! * [`SOFTMAX_W64_F32_KERNEL_NAME`] (`amda_softmax_w64_f32`)
//!
//! Each kernel uses a wave-uniform single-pass 128-bit vectorized register-resident fast path
//! (`cols <= 2048` & `cols % 8 == 0` for bf16/f16; `cols <= 1024` & `cols % 4 == 0` for f32;
//! 16-byte aligned `src`/`dst`), plus a coalesced 3-pass fallback for arbitrary shapes/alignment.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the on-demand Wave64 softmax module.
pub const SOFTMAX_W64_MODULE_SENTINEL: &str = "; AMDA_SOFTMAX_W64_MODULE v1";
/// Prefix matched by [`is_softmax_w64_module_request`].
pub const SOFTMAX_W64_MODULE_PREFIX: &str = "; AMDA_SOFTMAX_W64_MODULE";
/// Versioned disk-cache key tag for [`emit_softmax_w64_llvm_ir`].
pub const SOFTMAX_W64_CACHE_TAG: &[u8] = b"; AMDA_SOFTMAX_W64_MODULE v1";

pub const SOFTMAX_W64_BF16_KERNEL_NAME: &str = "amda_softmax_w64_bf16";
pub const SOFTMAX_W64_F16_KERNEL_NAME: &str = "amda_softmax_w64_f16";
pub const SOFTMAX_W64_F32_KERNEL_NAME: &str = "amda_softmax_w64_f32";
pub const SOFTMAX_W64_KERNEL_COUNT: usize = 3;
pub const SOFTMAX_W64_BLOCK_THREADS: u32 = 256;
pub const SOFTMAX_W64_KERNARG_BYTES: u32 = 24;

const SOFTMAX_DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-",
    "p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-",
    "v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-",
    "v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
);

/// Returns `true` when `data` begins with [`SOFTMAX_W64_MODULE_PREFIX`].
pub fn is_softmax_w64_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .strip_suffix(&[0])
        .unwrap_or(data)
        .trim_ascii_start();
    trimmed.starts_with(SOFTMAX_W64_MODULE_PREFIX.as_bytes())
}

fn softmax_w64_args() -> Vec<KernelArgMetadata> {
    vec![
        KernelArgMetadata {
            name: "dst".to_owned(),
            offset: 0,
            size: 8,
            value_kind: ValueKind::GlobalBuffer,
        },
        KernelArgMetadata {
            name: "src".to_owned(),
            offset: 8,
            size: 8,
            value_kind: ValueKind::GlobalBuffer,
        },
        KernelArgMetadata {
            name: "rows".to_owned(),
            offset: 16,
            size: 4,
            value_kind: ValueKind::ByValue,
        },
        KernelArgMetadata {
            name: "cols".to_owned(),
            offset: 20,
            size: 4,
            value_kind: ValueKind::ByValue,
        },
    ]
}

/// Returns [`KernelMetadata`] descriptors for the three Wave64 softmax kernels.
pub fn softmax_w64_kernel_metadata_list(target: IsaTarget) -> Vec<KernelMetadata> {
    let wf = target.native_wave_size();
    let args = softmax_w64_args();
    [
        SOFTMAX_W64_BF16_KERNEL_NAME,
        SOFTMAX_W64_F16_KERNEL_NAME,
        SOFTMAX_W64_F32_KERNEL_NAME,
    ]
    .into_iter()
    .map(|name| KernelMetadata {
        name: name.to_owned(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: SOFTMAX_W64_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: wf,
        max_flat_workgroup_size: SOFTMAX_W64_BLOCK_THREADS,
        args: args.clone(),
    })
    .collect()
}

fn llvm_f32_hex(bits: u32) -> String {
    format!("0x{:016X}", (f32::from_bits(bits) as f64).to_bits())
}

#[derive(Clone, Copy)]
enum ElemKind {
    Bf16,
    F16,
    F32,
}

impl ElemKind {
    fn name(self) -> &'static str {
        match self {
            ElemKind::Bf16 => SOFTMAX_W64_BF16_KERNEL_NAME,
            ElemKind::F16 => SOFTMAX_W64_F16_KERNEL_NAME,
            ElemKind::F32 => SOFTMAX_W64_F32_KERNEL_NAME,
        }
    }

    fn elem_ir(self) -> &'static str {
        match self {
            ElemKind::Bf16 => "i16",
            ElemKind::F16 => "half",
            ElemKind::F32 => "float",
        }
    }

    fn vec_len(self) -> u32 {
        match self {
            ElemKind::Bf16 | ElemKind::F16 => 8,
            ElemKind::F32 => 4,
        }
    }

    fn fast_max_cols(self) -> u32 {
        // 4 chunks * 64 lanes * vec_len
        4 * 64 * self.vec_len()
    }
}

fn emit_unpack_to_f32(out: &mut String, dst: &str, src: &str, kind: ElemKind) {
    match kind {
        ElemKind::Bf16 => {
            let _ = writeln!(out, "  {dst} = call float @__amda_bf16_to_f32(i16 {src})");
        }
        ElemKind::F16 => {
            let _ = writeln!(out, "  {dst} = fpext half {src} to float");
        }
        ElemKind::F32 => {
            let _ = writeln!(out, "  {dst} = fadd float {src}, 0.0");
        }
    }
}

fn emit_pack_from_f32(out: &mut String, dst: &str, src: &str, kind: ElemKind) {
    match kind {
        ElemKind::Bf16 => {
            let _ = writeln!(out, "  {dst} = call i16 @__amda_f32_to_bf16_rn(float {src})");
        }
        ElemKind::F16 => {
            let _ = writeln!(out, "  {dst} = fptrunc float {src} to half");
        }
        ElemKind::F32 => {
            let _ = writeln!(out, "  {dst} = fadd float {src}, 0.0");
        }
    }
}

fn emit_kernel(out: &mut String, kind: ElemKind, log2_e: &str, neg_inf: &str) {
    let name = kind.name();
    let elem = kind.elem_ir();
    let vlen = kind.vec_len();
    let align_mask = vlen - 1;
    let max_fast_cols = kind.fast_max_cols();
    let vec_ty = format!("<{vlen} x {elem}>");

    let _ = write!(
        out,
        "define amdgpu_kernel void @{name}(ptr addrspace(1) %dst, ptr addrspace(1) %src, i32 %rows, i32 %cols) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %row_base = shl i32 %wg, 2\n\
         \x20 %row = add i32 %row_base, %wave\n\
         \x20 %row_ok = icmp ult i32 %row, %rows\n\
         \x20 %cols_pos = icmp sgt i32 %cols, 0\n\
         \x20 %go = and i1 %row_ok, %cols_pos\n\
         \x20 br i1 %go, label %active, label %exit\n\n\
         active:\n\
         \x20 %lane_x32 = xor i32 %lane, 32\n\
         \x20 %bperm32 = shl nuw i32 %lane_x32, 2\n\
         \x20 %row64 = zext i32 %row to i64\n\
         \x20 %cols64 = zext i32 %cols to i64\n\
         \x20 %roff = mul nuw i64 %row64, %cols64\n\
         \x20 %src_row = getelementptr inbounds {elem}, ptr addrspace(1) %src, i64 %roff\n\
         \x20 %dst_row = getelementptr inbounds {elem}, ptr addrspace(1) %dst, i64 %roff\n\
         \x20 %sp = ptrtoint ptr addrspace(1) %src to i64\n\
         \x20 %dp = ptrtoint ptr addrspace(1) %dst to i64\n\
         \x20 %ptrs_or = or i64 %sp, %dp\n\
         \x20 %ptrs_al = and i64 %ptrs_or, 15\n\
         \x20 %al_ok = icmp eq i64 %ptrs_al, 0\n\
         \x20 %cm = and i32 %cols, {align_mask}\n\
         \x20 %mul_ok = icmp eq i32 %cm, 0\n\
         \x20 %cap_ok = icmp ule i32 %cols, {max_fast_cols}\n\
         \x20 %f0 = and i1 %al_ok, %mul_ok\n\
         \x20 %fast_ok = and i1 %f0, %cap_ok\n\
         \x20 br i1 %fast_ok, label %fast_entry, label %slow_entry\n\n\
         fast_entry:\n"
    );

    // Fast single-pass register-resident 128-bit vectorized path (4 chunks * 64 lanes * vlen).
    for c in 0..4u32 {
        let base_elems = c * 64 * vlen;
        let _ = write!(
            out,
            "  %lsh_{c} = mul nuw i32 %lane, {vlen}\n\
             \x20 %col_{c} = add nuw i32 %lsh_{c}, {base_elems}\n\
             \x20 %act_{c} = icmp ult i32 %col_{c}, %cols\n\
             \x20 br i1 %act_{c}, label %fld_{c}, label %fjn_{c}\n\n\
             fld_{c}:\n\
             \x20 %c64_{c} = zext i32 %col_{c} to i64\n\
             \x20 %sp_{c} = getelementptr inbounds {elem}, ptr addrspace(1) %src_row, i64 %c64_{c}\n\
             \x20 %lv_{c} = load {vec_ty}, ptr addrspace(1) %sp_{c}, align 16\n\
             \x20 br label %fjn_{c}\n\n\
             fjn_{c}:\n"
        );
        let prev_lbl = if c == 0 {
            "fast_entry".to_owned()
        } else {
            format!("fjn_{}", c - 1)
        };
        let _ = writeln!(
            out,
            "  %vec_{c} = phi {vec_ty} [ zeroinitializer, %{prev_lbl} ], [ %lv_{c}, %fld_{c} ]"
        );
    }

    // Unpack & compute per-lane max.
    for c in 0..4u32 {
        for e in 0..vlen {
            let _ = writeln!(
                out,
                "  %ex_{c}_{e} = extractelement {vec_ty} %vec_{c}, i32 {e}"
            );
            emit_unpack_to_f32(out, &format!("%xf_{c}_{e}"), &format!("%ex_{c}_{e}"), kind);
        }
        let mut cur = format!("%xf_{c}_0");
        for e in 1..vlen {
            let nxt = format!("%cm_{c}_{e}");
            let _ = writeln!(
                out,
                "  {nxt} = call float @llvm.maxnum.f32(float {cur}, float %xf_{c}_{e})"
            );
            cur = nxt;
        }
        let _ = writeln!(
            out,
            "  %cmax_{c} = select i1 %act_{c}, float {cur}, float {neg_inf}"
        );
    }
    let _ = write!(
        out,
        "  %lm01 = call float @llvm.maxnum.f32(float %cmax_0, float %cmax_1)\n\
         \x20 %lm23 = call float @llvm.maxnum.f32(float %cmax_2, float %cmax_3)\n\
         \x20 %lmax = call float @llvm.maxnum.f32(float %lm01, float %lm23)\n\
         \x20 %rmax = call float @__amda_w64_max(float %lmax, i32 %bperm32)\n"
    );

    // Exp2 & per-lane sum.
    for c in 0..4u32 {
        for e in 0..vlen {
            let _ = write!(
                out,
                "  %df_{c}_{e} = fsub float %xf_{c}_{e}, %rmax\n\
                 \x20 %lg_{c}_{e} = fmul float %df_{c}_{e}, {log2_e}\n\
                 \x20 %ep_{c}_{e} = call float @llvm.exp2.f32(float %lg_{c}_{e})\n"
            );
        }
        let mut cur = format!("%ep_{c}_0");
        for e in 1..vlen {
            let nxt = format!("%cs_{c}_{e}");
            let _ = writeln!(out, "  {nxt} = fadd float {cur}, %ep_{c}_{e}");
            cur = nxt;
        }
        let _ = writeln!(
            out,
            "  %csum_{c} = select i1 %act_{c}, float {cur}, float 0.0"
        );
    }
    let _ = write!(
        out,
        "  %ls01 = fadd float %csum_0, %csum_1\n\
         \x20 %ls23 = fadd float %csum_2, %csum_3\n\
         \x20 %lsum = fadd float %ls01, %ls23\n\
         \x20 %rsum = call float @__amda_w64_sum(float %lsum, i32 %bperm32)\n\
         \x20 %inv_sum = fdiv float 1.0, %rsum\n"
    );

    // Normalize, pack, and emit 128-bit vector stores.
    for c in 0..4u32 {
        let _ = write!(
            out,
            "  br i1 %act_{c}, label %fst_{c}, label %fsj_{c}\n\n\
             fst_{c}:\n"
        );
        for e in 0..vlen {
            let _ = writeln!(
                out,
                "  %no_{c}_{e} = fmul float %ep_{c}_{e}, %inv_sum"
            );
            emit_pack_from_f32(out, &format!("%pk_{c}_{e}"), &format!("%no_{c}_{e}"), kind);
        }
        let mut prev_vec = "poison".to_owned();
        for e in 0..vlen {
            let nxt_vec = format!("%ov_{c}_{e}");
            let _ = writeln!(
                out,
                "  {nxt_vec} = insertelement {vec_ty} {prev_vec}, {elem} %pk_{c}_{e}, i32 {e}"
            );
            prev_vec = nxt_vec;
        }
        let _ = write!(
            out,
            "  %sc64_{c} = zext i32 %col_{c} to i64\n\
             \x20 %dp_{c} = getelementptr inbounds {elem}, ptr addrspace(1) %dst_row, i64 %sc64_{c}\n\
             \x20 store {vec_ty} {prev_vec}, ptr addrspace(1) %dp_{c}, align 16\n\
             \x20 br label %fsj_{c}\n\n\
             fsj_{c}:\n"
        );
    }
    out.push_str("  br label %exit\n\n");

    // Generic coalesced 3-pass fallback (arbitrary alignment, odd cols, or > fast cap).
    let _ = write!(
        out,
        "slow_entry:\n\
         \x20 %s_has0 = icmp ult i32 %lane, %cols\n\
         \x20 br i1 %s_has0, label %s_max_loop, label %s_max_done\n\n\
         s_max_loop:\n\
         \x20 %sm_i = phi i32 [ %lane, %slow_entry ], [ %sm_ni, %s_max_loop ]\n\
         \x20 %sm_acc = phi float [ {neg_inf}, %slow_entry ], [ %sm_na, %s_max_loop ]\n\
         \x20 %sm_i64 = zext i32 %sm_i to i64\n\
         \x20 %sm_p = getelementptr inbounds {elem}, ptr addrspace(1) %src_row, i64 %sm_i64\n\
         \x20 %sm_raw = load {elem}, ptr addrspace(1) %sm_p\n"
    );
    emit_unpack_to_f32(out, "%sm_x", "%sm_raw", kind);
    let _ = write!(
        out,
        "  %sm_na = call float @llvm.maxnum.f32(float %sm_acc, float %sm_x)\n\
         \x20 %sm_ni = add i32 %sm_i, 64\n\
         \x20 %sm_more = icmp ult i32 %sm_ni, %cols\n\
         \x20 br i1 %sm_more, label %s_max_loop, label %s_max_done\n\n\
         s_max_done:\n\
         \x20 %sm_fin = phi float [ {neg_inf}, %slow_entry ], [ %sm_na, %s_max_loop ]\n\
         \x20 %s_rmax = call float @__amda_w64_max(float %sm_fin, i32 %bperm32)\n\
         \x20 br i1 %s_has0, label %s_sum_loop, label %s_sum_done\n\n\
         s_sum_loop:\n\
         \x20 %ss_i = phi i32 [ %lane, %s_max_done ], [ %ss_ni, %s_sum_loop ]\n\
         \x20 %ss_acc = phi float [ 0.0, %s_max_done ], [ %ss_na, %s_sum_loop ]\n\
         \x20 %ss_i64 = zext i32 %ss_i to i64\n\
         \x20 %ss_p = getelementptr inbounds {elem}, ptr addrspace(1) %src_row, i64 %ss_i64\n\
         \x20 %ss_raw = load {elem}, ptr addrspace(1) %ss_p\n"
    );
    emit_unpack_to_f32(out, "%ss_x", "%ss_raw", kind);
    let _ = write!(
        out,
        "  %ss_df = fsub float %ss_x, %s_rmax\n\
         \x20 %ss_lg = fmul float %ss_df, {log2_e}\n\
         \x20 %ss_ep = call float @llvm.exp2.f32(float %ss_lg)\n\
         \x20 %ss_na = fadd float %ss_acc, %ss_ep\n\
         \x20 %ss_ni = add i32 %ss_i, 64\n\
         \x20 %ss_more = icmp ult i32 %ss_ni, %cols\n\
         \x20 br i1 %ss_more, label %s_sum_loop, label %s_sum_done\n\n\
         s_sum_done:\n\
         \x20 %ss_fin = phi float [ 0.0, %s_max_done ], [ %ss_na, %s_sum_loop ]\n\
         \x20 %s_rsum = call float @__amda_w64_sum(float %ss_fin, i32 %bperm32)\n\
         \x20 %s_inv = fdiv float 1.0, %s_rsum\n\
         \x20 br i1 %s_has0, label %s_wr_loop, label %exit\n\n\
         s_wr_loop:\n\
         \x20 %sw_i = phi i32 [ %lane, %s_sum_done ], [ %sw_ni, %s_wr_loop ]\n\
         \x20 %sw_i64 = zext i32 %sw_i to i64\n\
         \x20 %sw_sp = getelementptr inbounds {elem}, ptr addrspace(1) %src_row, i64 %sw_i64\n\
         \x20 %sw_raw = load {elem}, ptr addrspace(1) %sw_sp\n"
    );
    emit_unpack_to_f32(out, "%sw_x", "%sw_raw", kind);
    let _ = write!(
        out,
        "  %sw_df = fsub float %sw_x, %s_rmax\n\
         \x20 %sw_lg = fmul float %sw_df, {log2_e}\n\
         \x20 %sw_ep = call float @llvm.exp2.f32(float %sw_lg)\n\
         \x20 %sw_no = fmul float %sw_ep, %s_inv\n"
    );
    emit_pack_from_f32(out, "%sw_pk", "%sw_no", kind);
    let _ = write!(
        out,
        "  %sw_dp = getelementptr inbounds {elem}, ptr addrspace(1) %dst_row, i64 %sw_i64\n\
         \x20 store {elem} %sw_pk, ptr addrspace(1) %sw_dp\n\
         \x20 %sw_ni = add i32 %sw_i, 64\n\
         \x20 %sw_more = icmp ult i32 %sw_ni, %cols\n\
         \x20 br i1 %sw_more, label %s_wr_loop, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

/// Emits LLVM IR for the three Wave64 zero-LDS softmax kernels on Wave64 AMDGPU targets.
pub fn emit_softmax_w64_llvm_ir(target: IsaTarget) -> String {
    let cpu = target.as_str();
    let wave_features = "+wavefrontsize64,-wavefrontsize32";
    let log2_e = llvm_f32_hex(0x3FB8_AA3B);
    let neg_inf = llvm_f32_hex(0xFF80_0000);
    let mut out = String::with_capacity(24 * 1024);
    let _ = write!(
        out,
        "target datalayout = \"{SOFTMAX_DATALAYOUT}\"\n\
         target triple = \"amdgcn-amd-amdhsa\"\n\n\
         declare i32 @llvm.amdgcn.workitem.id.x() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #2\n\
         declare i32 @llvm.amdgcn.ds.swizzle(i32, i32) #4\n\
         declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #4\n\
         declare float @llvm.maxnum.f32(float, float) #2\n\
         declare float @llvm.exp2.f32(float) #2\n\n\
         define internal float @__amda_bf16_to_f32(i16 %raw) #5 {{\n\
         entry:\n\
         \x20 %z = zext i16 %raw to i32\n\
         \x20 %s = shl i32 %z, 16\n\
         \x20 %f = bitcast i32 %s to float\n\
         \x20 ret float %f\n\
         }}\n\n\
         define internal i16 @__amda_f32_to_bf16_rn(float %v) #5 {{\n\
         entry:\n\
         \x20 %b = bitcast float %v to i32\n\
         \x20 %la = lshr i32 %b, 16\n\
         \x20 %lsb = and i32 %la, 1\n\
         \x20 %ra = add i32 %b, 32767\n\
         \x20 %r = add i32 %ra, %lsb\n\
         \x20 %nan = fcmp uno float %v, 0.0\n\
         \x20 %q = select i1 %nan, i32 2143289344, i32 %r\n\
         \x20 %s = lshr i32 %q, 16\n\
         \x20 %t = trunc i32 %s to i16\n\
         \x20 ret i16 %t\n\
         }}\n\n\
         define internal float @__amda_w64_max(float %v, i32 %bperm32) #7 {{\n\
         entry:\n\
         \x20 %i0 = bitcast float %v to i32\n\
         \x20 %p1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 1055)\n\
         \x20 %f1 = bitcast i32 %p1 to float\n\
         \x20 %x1 = call float @llvm.maxnum.f32(float %v, float %f1)\n\
         \x20 %i1 = bitcast float %x1 to i32\n\
         \x20 %p2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)\n\
         \x20 %f2 = bitcast i32 %p2 to float\n\
         \x20 %x2 = call float @llvm.maxnum.f32(float %x1, float %f2)\n\
         \x20 %i2 = bitcast float %x2 to i32\n\
         \x20 %p4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)\n\
         \x20 %f4 = bitcast i32 %p4 to float\n\
         \x20 %x4 = call float @llvm.maxnum.f32(float %x2, float %f4)\n\
         \x20 %i4 = bitcast float %x4 to i32\n\
         \x20 %p8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)\n\
         \x20 %f8 = bitcast i32 %p8 to float\n\
         \x20 %x8 = call float @llvm.maxnum.f32(float %x4, float %f8)\n\
         \x20 %i8 = bitcast float %x8 to i32\n\
         \x20 %p16 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i8, i32 16415)\n\
         \x20 %f16 = bitcast i32 %p16 to float\n\
         \x20 %x16 = call float @llvm.maxnum.f32(float %x8, float %f16)\n\
         \x20 %i16 = bitcast float %x16 to i32\n\
         \x20 %p32 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bperm32, i32 %i16)\n\
         \x20 %f32 = bitcast i32 %p32 to float\n\
         \x20 %x32 = call float @llvm.maxnum.f32(float %x16, float %f32)\n\
         \x20 ret float %x32\n\
         }}\n\n\
         define internal float @__amda_w64_sum(float %v, i32 %bperm32) #7 {{\n\
         entry:\n\
         \x20 %i0 = bitcast float %v to i32\n\
         \x20 %p1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 1055)\n\
         \x20 %f1 = bitcast i32 %p1 to float\n\
         \x20 %x1 = fadd float %v, %f1\n\
         \x20 %i1 = bitcast float %x1 to i32\n\
         \x20 %p2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)\n\
         \x20 %f2 = bitcast i32 %p2 to float\n\
         \x20 %x2 = fadd float %x1, %f2\n\
         \x20 %i2 = bitcast float %x2 to i32\n\
         \x20 %p4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)\n\
         \x20 %f4 = bitcast i32 %p4 to float\n\
         \x20 %x4 = fadd float %x2, %f4\n\
         \x20 %i4 = bitcast float %x4 to i32\n\
         \x20 %p8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)\n\
         \x20 %f8 = bitcast i32 %p8 to float\n\
         \x20 %x8 = fadd float %x4, %f8\n\
         \x20 %i8 = bitcast float %x8 to i32\n\
         \x20 %p16 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i8, i32 16415)\n\
         \x20 %f16 = bitcast i32 %p16 to float\n\
         \x20 %x16 = fadd float %x8, %f16\n\
         \x20 %i16 = bitcast float %x16 to i32\n\
         \x20 %p32 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bperm32, i32 %i16)\n\
         \x20 %f32 = bitcast i32 %p32 to float\n\
         \x20 %x32 = fadd float %x16, %f32\n\
         \x20 ret float %x32\n\
         }}\n\n"
    );

    emit_kernel(&mut out, ElemKind::Bf16, &log2_e, &neg_inf);
    emit_kernel(&mut out, ElemKind::F16, &log2_e, &neg_inf);
    emit_kernel(&mut out, ElemKind::F32, &log2_e, &neg_inf);

    let _ = writeln!(
        out,
        "attributes #0 = {{ nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}\n\
         attributes #2 = {{ nocallback nofree nosync nounwind speculatable willreturn memory(none) }}\n\
         attributes #4 = {{ convergent nocallback nofree nosync nounwind willreturn memory(none) }}\n\
         attributes #5 = {{ alwaysinline nocallback nofree nosync nounwind speculatable willreturn memory(none) \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" }}\n\
         attributes #7 = {{ alwaysinline convergent nocallback nofree nosync nounwind willreturn memory(none) \"target-cpu\"=\"{cpu}\" \"target-features\"=\"{wave_features}\" }}"
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llvm_toolchain::{
        compile_llvm_ir_to_hsaco, disassemble_hsaco_with_objdump, LlvmToolchain,
    };
    use amda_elf::parse_hsaco;

    #[test]
    fn sentinel_and_metadata_match_abi() {
        assert!(is_softmax_w64_module_request(b"; AMDA_SOFTMAX_W64_MODULE v1\0"));
        assert!(is_softmax_w64_module_request(b"  \n; AMDA_SOFTMAX_W64_MODULE"));
        assert!(!is_softmax_w64_module_request(b"; AMDA_FA2_BWD_MODULE v11\0"));
        let metas = softmax_w64_kernel_metadata_list(IsaTarget::Gfx942);
        assert_eq!(metas.len(), SOFTMAX_W64_KERNEL_COUNT);
        for m in metas {
            assert_eq!(m.group_segment_fixed_size, 0);
            assert_eq!(m.private_segment_fixed_size, 0);
            assert_eq!(m.kernarg_segment_size, 24);
            assert_eq!(m.wavefront_size, 64);
            assert_eq!(m.max_flat_workgroup_size, 256);
        }
    }

    #[test]
    fn softmax_w64_ir_validates_and_compiles_zero_spill_zero_lds_on_gfx942() {
        let _guard = crate::llvm_toolchain::read_external_llvm_env_lock();
        let ir = emit_softmax_w64_llvm_ir(IsaTarget::Gfx942);
        crate::ir::validate_llvm_ir(&ir).expect("softmax_w64 LLVM IR must validate");

        let tools = LlvmToolchain::discover();
        if !tools.has_codegen_tools() {
            return;
        }
        let hsaco = compile_llvm_ir_to_hsaco(&ir, IsaTarget::Gfx942)
            .expect("softmax_w64 HSACO compile on gfx942");
        let parsed = parse_hsaco(&hsaco).expect("parse softmax_w64 HSACO");
        assert_eq!(parsed.kernels.len(), SOFTMAX_W64_KERNEL_COUNT);
        for kd in &parsed.kernels {
            assert_eq!(kd.group_segment_fixed_size, 0, "kernel {}", kd.name);
            assert_eq!(kd.private_segment_fixed_size, 0, "kernel {}", kd.name);
        }
        for desc in &parsed.kernel_descriptors {
            assert_eq!(desc.group_segment_fixed_size, 0);
            assert_eq!(desc.private_segment_fixed_size, 0);
        }
        if tools.objdump.is_some() {
            let disasm = disassemble_hsaco_with_objdump(&hsaco, IsaTarget::Gfx942)
                .expect("objdump")
                .expect("disasm present");
            assert!(disasm.contains("global_load_dwordx4"));
            assert!(disasm.contains("global_store_dwordx4"));
            assert!(disasm.contains("ds_swizzle"));
            assert!(disasm.contains("ds_bpermute"));
            assert!(disasm.contains("v_exp_f32"));
        }
    }
}
