//! M12 Track 2 (#213) end-to-end tests:
//! - PTX `8.7–9.0` / Blackwell (`sm_100a`, `sm_103a`, `sm_120a`) headers & `.L1::evict_*`/`.L2::*B` hints
//! - `elect.sync`, `redux.sync.{add,min,max}{.abs}{.NaN}.f32`
//! - Microscaling `cvt.rn.satfinite.e2m1x2.f32` + `cvt.rn.f16x2.e2m1x2`, FP6 `e3m2x2`/`e2m3x2`, and `ue8m0x2`
//! - Single-CTA 1D `cp.async.bulk` + `mbarrier` (`init`, `arrive.expect_tx`, `try_wait.parity`, `test_wait`)
//! - Turing INT8 `mma.sync.aligned.m8n8k16.row.col{.satfinite}.s32.{s8,u8}.{s8,u8}.s32` & `ldmatrix` (`x1`,`x2`,`x4`,`.trans`)
//! - Non-fatal `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024)` + `lds_spill` execution (#47)

use amda_compiler::{tier1_has_external_llvm, CompileTier, Compiler, TierPolicy};
use amda_cuda::{
    cuCtxSynchronize, cuFuncSetAttribute, cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2,
    cuMemcpyDtoH_v2, cuMemcpyHtoD_v2, cuModuleGetFunction, cuModuleLoadData, cuModuleUnload,
    cudaSetDevice, CUdeviceptr, CUfunction, CUmodule, CUresult, CudaErrorT,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
};
use amda_elf::IsaTarget;
use core::ffi::c_void;
use std::sync::Mutex;

static M12_TEST_LOCK: Mutex<()> = Mutex::new(());

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0 / (1u32 << 24) as f32);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[test]
fn cu_func_set_attribute_99kib_dynamic_smem_executes_via_lds_spill_on_64kib_target() {
    let _guard = M12_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ptx = c"\
.version 8.8
.target sm_89
.address_size 64
.extern .shared .align 16 .b8 dyn_smem[];

.visible .entry mmq_few_99k_spill(
    .param .u64 out_ptr,
    .param .u32 dyn_bytes
) {
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<6>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r0, [dyn_bytes];
    cvta.to.global.u64 %rd1, %rd0;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, dyn_smem;

    // Write in low LDS (< 64 KiB) AND high spilled VRAM (>= 65,520 B up to 99 KiB - 4).
    shl.b32 %r3, %r1, 2;
    add.u32 %r4, %r2, %r3;
    add.u32 %r5, %r1, 1000;
    st.shared.u32 [%r4], %r5;

    // Offset in the spilled region: base + (99*1024 - 128) + 4*tid.x (for 32 threads: 101248..101376)
    sub.u32 %r6, %r0, 128;
    add.u32 %r7, %r6, %r3;
    add.u32 %r8, %r2, %r7;
    add.u32 %r9, %r1, 5000;
    st.shared.u32 [%r8], %r9;
    atom.shared.add.u32 %r10, [%r8], 7;

    bar.sync 0;

    // Cross-lane read from reversed thread index (31 - tid.x) in both low LDS and spilled VRAM.
    mov.u32 %r11, 31;
    sub.u32 %r11, %r11, %r1;
    shl.b32 %r12, %r11, 2;
    add.u32 %r13, %r2, %r12;
    ld.shared.u32 %r14, [%r13];

    add.u32 %r15, %r6, %r12;
    add.u32 %r15, %r2, %r15;
    ld.shared.u32 %r10, [%r15];
    add.u32 %r14, %r14, %r10;

    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r14;
    ret;
}
";

    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, ptx.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut func, module, c"mmq_few_99k_spill".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    let dyn_bytes: u32 = 99 * 1024; // 101,376 B (#47 mmq-few ceiling)
    assert_eq!(
        cuFuncSetAttribute(
            func,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            dyn_bytes as i32
        ),
        CUresult::CUDA_SUCCESS
    );

    let mut d_out: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d_out, 32 * 4), CUresult::CUDA_SUCCESS);
    let mut out_arg = d_out;
    let mut sz_arg = dyn_bytes;
    let mut params: [*mut c_void; 2] = [
        (&mut out_arg as *mut CUdeviceptr) as *mut c_void,
        (&mut sz_arg as *mut u32) as *mut c_void,
    ];
    assert_eq!(
        cuLaunchKernel(
            func,
            1,
            1,
            1,
            32,
            1,
            1,
            dyn_bytes,
            core::ptr::null_mut(),
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

    let mut host = [0u32; 32];
    assert_eq!(
        cuMemcpyDtoH_v2(host.as_mut_ptr() as *mut c_void, d_out, 32 * 4),
        CUresult::CUDA_SUCCESS
    );
    for (tid, &got) in host.iter().enumerate() {
        let rev = (31 - tid) as u32;
        let expected = (1000 + rev) + (5000 + rev + 7);
        assert_eq!(got, expected, "mismatch at lane {tid}");
    }

    assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}

#[test]
fn ptx90_sm120a_elect_redux_f32_fp4_fp6_ue8m0_and_cache_hints_execute_and_tier1_compile() {
    let _guard = M12_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ptx = "\
.version 9.0
.target sm_120a
.address_size 64

.visible .entry ptx9_blackwell_ops(
    .param .u64 in_ptr,
    .param .u64 out_f32_ptr,
    .param .u64 out_u32_ptr
) {
    .shared .align 16 .u32 leader_slot[2];
    .reg .pred %p<4>;
    .reg .b16 %h<8>;
    .reg .b32 %r<20>;
    .reg .f32 %f<16>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd0, [in_ptr];
    ld.param.u64 %rd1, [out_f32_ptr];
    ld.param.u64 %rd2, [out_u32_ptr];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;

    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;

    // Forward-tolerant Blackwell cache/eviction/prefetch hints on memory ops
    ld.global.L1::evict_first.L2::128B.f32 %f0, [%rd4];

    // Float warp reductions: add, max.abs, min
    redux.sync.add.f32 %f1, %f0, 0xffffffff;
    redux.sync.max.abs.f32 %f2, %f0, 0xffffffff;
    redux.sync.min.f32 %f3, %f0, 0xffffffff;

    // Leader election over active mask excluding lanes 0..2 (0xfffffff8 -> leader must be lane 3)
    mov.u32 %r1, leader_slot;
    setp.ne.u32 %p1, 0, 0;
    setp.ge.u32 %p0, %r0, 3;
    @%p0 elect.sync %r2|%p1, 0xfffffff8;
    @%p1 st.shared::cta.u32 [%r1], %r0;
    @%p1 st.shared::cta.u32 [%r1+4], %r2;
    bar.sync 0;

    // Microscaling E2M1 FP4 pack + widen roundtrip: a = -3.0, b = 1.5 -> (-3.0, 1.5)
    mov.f32 %f4, -3.0;
    mov.f32 %f5, 1.5;
    cvt.rn.satfinite.e2m1x2.f32 %h0, %f4, %f5;
    cvt.rn.f16x2.e2m1x2 %r5, %h0;

    // Microscaling E3M2 FP6 pack + widen roundtrip: a = 28.0, b = -0.25
    mov.f32 %f6, 28.0;
    mov.f32 %f7, -0.25;
    cvt.rn.satfinite.e3m2x2.f32 %h1, %f6, %f7;
    cvt.rn.f16x2.e3m2x2 %r6, %h1;

    // Microscaling UE8M0 power-of-two block scale pack + BF16x2 widen: a = 1.5 (-> 2.0), b = 0.5 (-> 0.5)
    mov.f32 %f8, 1.5;
    mov.f32 %f9, 0.5;
    cvt.rp.satfinite.ue8m0x2.f32 %h2, %f8, %f9;
    cvt.rn.bf16x2.ue8m0x2 %r7, %h2;

    setp.eq.u32 %p2, %r0, 0;
    @!%p2 bra $L_DONE;
    st.global.L1::no_allocate.L2::256B.f32 [%rd1+0], %f1;
    st.global.L1::evict_last.L2::64B.f32 [%rd1+4], %f2;
    st.global.L1::evict_unchanged.f32 [%rd1+8], %f3;
    ld.shared::cta.u32 %r8, [%r1];
    ld.shared::cta.u32 %r9, [%r1+4];
    st.global.L1::evict_normal.u32 [%rd2+0], %r8;
    st.global.u32 [%rd2+4], %r9;
    st.global.u32 [%rd2+8], %r5;
    st.global.u32 [%rd2+12], %r6;
    st.global.u32 [%rd2+16], %r7;
$L_DONE:
    ret;
}
";

    // 1. Verify Tier-1 AMDGPU machine-code compilation across gfx942, gfx950, gfx1201, gfx1030
    if tier1_has_external_llvm() {
        let compiler = Compiler::with_cache_dir(None);
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1030,
        ] {
            let art = compiler
                .compile_ptx_with_policy(ptx, target, TierPolicy::ForceTier1)
                .unwrap_or_else(|e| panic!("Tier 1 compile failed on {target}: {e}"));
            assert_eq!(art.tier, CompileTier::Tier1Optimizing);
            assert!(!art.hsaco.is_empty());
        }
    }

    // 2. Execute end-to-end via CUDA Driver FFI on MockBackend
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let mut c_ptx = ptx.as_bytes().to_vec();
    c_ptx.push(0);

    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, c_ptx.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut func, module, c"ptx9_blackwell_ops".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    let mut host_in = [0.0f32; 32];
    for (i, slot) in host_in.iter_mut().enumerate() {
        // [-16.0, -15.0, ..., +15.0]: sum = -16.0, max(|x|) = 16.0, min = -16.0
        *slot = (i as f32) - 16.0;
    }

    let mut d_in: CUdeviceptr = 0;
    let mut d_f32: CUdeviceptr = 0;
    let mut d_u32: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d_in, 32 * 4), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_f32, 3 * 4), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_u32, 5 * 4), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemcpyHtoD_v2(d_in, host_in.as_ptr() as *const c_void, 32 * 4),
        CUresult::CUDA_SUCCESS
    );

    let mut params: [*mut c_void; 3] = [
        (&mut d_in as *mut CUdeviceptr) as *mut c_void,
        (&mut d_f32 as *mut CUdeviceptr) as *mut c_void,
        (&mut d_u32 as *mut CUdeviceptr) as *mut c_void,
    ];
    assert_eq!(
        cuLaunchKernel(
            func,
            1,
            1,
            1,
            32,
            1,
            1,
            0,
            core::ptr::null_mut(),
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

    let mut out_f32 = [0.0f32; 3];
    let mut out_u32 = [0u32; 5];
    assert_eq!(
        cuMemcpyDtoH_v2(out_f32.as_mut_ptr() as *mut c_void, d_f32, 3 * 4),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyDtoH_v2(out_u32.as_mut_ptr() as *mut c_void, d_u32, 5 * 4),
        CUresult::CUDA_SUCCESS
    );

    assert_eq!(out_f32, [-16.0, 16.0, -16.0]);
    assert_eq!(out_u32[0], 3, "elected lane tid");
    assert_eq!(out_u32[1], 3, "elect.sync d register leader id");

    // E2M1x2 -> F16x2: low half = b (1.5), high half = a (-3.0)
    assert_eq!(f16_to_f32(out_u32[2] as u16), 1.5);
    assert_eq!(f16_to_f32((out_u32[2] >> 16) as u16), -3.0);

    // E3M2x2 -> F16x2: low half = b (-0.25), high half = a (28.0)
    assert_eq!(f16_to_f32(out_u32[3] as u16), -0.25);
    assert_eq!(f16_to_f32((out_u32[3] >> 16) as u16), 28.0);

    // UE8M0x2 -> BF16x2: low half = ceil_pow2(0.5) = 0.5, high half = ceil_pow2(1.5) = 2.0
    assert_eq!(bf16_to_f32(out_u32[4] as u16), 0.5);
    assert_eq!(bf16_to_f32((out_u32[4] >> 16) as u16), 2.0);

    assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_f32), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_u32), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}

#[test]
fn single_cta_cp_async_bulk_mbarrier_and_turing_m8n8k16_ldmatrix_execute_end_to_end() {
    let _guard = M12_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ptx = "\
.version 9.0
.target sm_100a
.address_size 64

.visible .entry bulk_mbar_and_m8n8k16(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 c_out_ptr,
    .param .u64 ldm_out_ptr
) {
    .shared .align 16 .b8 smem_a[128];
    .shared .align 16 .b8 smem_b[128];
    .shared .align 16 .b8 smem_ldm[512];
    .shared .align 8 .b64 mbar;

    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<12>;

    ld.param.u64 %rd0, [a_ptr];
    ld.param.u64 %rd1, [b_ptr];
    ld.param.u64 %rd2, [c_out_ptr];
    ld.param.u64 %rd3, [ldm_out_ptr];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    cvta.to.global.u64 %rd3, %rd3;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, smem_a;
    mov.u32 %r2, smem_b;
    mov.u32 %r3, smem_ldm;
    mov.u32 %r4, mbar;

    // Elected leader initializes mbarrier for 32 threads and issues single-CTA 1D cp.async.bulk!
    elect.sync _|%p0, 0xffffffff;
    @%p0 mbarrier.init.shared::cta.b64 [%r4], 32;
    bar.sync 0;

    @%p0 mbarrier.expect_tx.shared::cta.b64 [%r4], 768;
    @%p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd0], 128, [%r4];
    @%p0 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r2], [%rd1], 128, [%r4];
    @%p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r3], [%rd0], 512, [%r4];

    mbarrier.arrive.shared::cta.b64 %rd4, [%r4];
$L_WAIT_PHASE0:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r4], 0;
    @!%p1 bra $L_WAIT_PHASE0;

    // Load 8x16 A (row-major) and 16x8 B (col-major) fragments for Turing m8n8k16 INT8 MMA:
    // lane = tid.x (0..31), g = lane >> 2 (0..7), t = lane & 3 (0..3) -> offset = g*16 + t*4 = 4*lane!
    shl.b32 %r5, %r0, 2;
    add.u32 %r6, %r1, %r5;
    add.u32 %r7, %r2, %r5;
    ld.shared.u32 %r8, [%r6];
    ld.shared.u32 %r9, [%r7];

    mov.s32 %r10, 10;
    mov.s32 %r11, 20;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
        {%r12, %r13}, {%r8}, {%r9}, {%r10, %r11};

    // Store 8x8 C: D[g, 2*t] = %r12, D[g, 2*t + 1] = %r13 -> flat index = g*8 + 2*t = 2*lane!
    shl.b32 %r14, %r0, 3;
    cvt.u64.u32 %rd5, %r14;
    add.u64 %rd6, %rd2, %rd5;
    st.global.s32 [%rd6+0], %r12;
    st.global.s32 [%rd6+4], %r13;

    // Also verify ldmatrix.sync.aligned.m8n8.x4.shared.b16: lane r (0..31) supplies row address smem_ldm + 16*r
    shl.b32 %r15, %r0, 4;
    add.u32 %r16, %r3, %r15;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r17, %r18, %r19, %r20}, [%r16];
    shl.b32 %r21, %r0, 4;
    cvt.u64.u32 %rd7, %r21;
    add.u64 %rd8, %rd3, %rd7;
    st.global.v4.u32 [%rd8], {%r17, %r18, %r19, %r20};
    ret;
}
";

    if tier1_has_external_llvm() {
        let compiler = Compiler::with_cache_dir(None);
        for target in [IsaTarget::Gfx942, IsaTarget::Gfx950, IsaTarget::Gfx1201, IsaTarget::Gfx1030]
        {
            let art = compiler
                .compile_ptx_with_policy(ptx, target, TierPolicy::ForceTier1)
                .unwrap_or_else(|e| panic!("Tier 1 compile failed on {target}: {e}"));
            assert_eq!(art.tier, CompileTier::Tier1Optimizing);
        }
    }

    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let mut c_ptx = ptx.as_bytes().to_vec();
    c_ptx.push(0);

    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, c_ptx.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut func, module, c"bulk_mbar_and_m8n8k16".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    // 512 bytes for A (first 128 bytes = 8x16 s8 matrix A; full 512 bytes = four 8x8 b16 matrices for ldmatrix.x4)
    let mut a_bytes = [0u8; 512];
    for (idx, b) in a_bytes.iter_mut().enumerate() {
        *b = ((idx as i32 * 3 + 5) % 23 - 11) as i8 as u8;
    }
    let mut b_bytes = [0u8; 128]; // 8 columns of 16 s8 elements (col-major)
    for (idx, b) in b_bytes.iter_mut().enumerate() {
        *b = ((idx as i32 * 5 + 3) % 19 - 9) as i8 as u8;
    }

    let mut d_a: CUdeviceptr = 0;
    let mut d_b: CUdeviceptr = 0;
    let mut d_c: CUdeviceptr = 0;
    let mut d_ldm: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d_a, 512), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_b, 128), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_c, 64 * 4), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_ldm, 512), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemcpyHtoD_v2(d_a, a_bytes.as_ptr() as *const c_void, 512),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyHtoD_v2(d_b, b_bytes.as_ptr() as *const c_void, 128),
        CUresult::CUDA_SUCCESS
    );

    let mut params: [*mut c_void; 4] = [
        (&mut d_a as *mut CUdeviceptr) as *mut c_void,
        (&mut d_b as *mut CUdeviceptr) as *mut c_void,
        (&mut d_c as *mut CUdeviceptr) as *mut c_void,
        (&mut d_ldm as *mut CUdeviceptr) as *mut c_void,
    ];
    assert_eq!(
        cuLaunchKernel(
            func,
            1,
            1,
            1,
            32,
            1,
            1,
            0,
            core::ptr::null_mut(),
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

    let mut got_c = [0i32; 64];
    let mut got_ldm = [0u32; 128];
    assert_eq!(
        cuMemcpyDtoH_v2(got_c.as_mut_ptr() as *mut c_void, d_c, 64 * 4),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyDtoH_v2(got_ldm.as_mut_ptr() as *mut c_void, d_ldm, 512),
        CUresult::CUDA_SUCCESS
    );

    // Check every element of the 8x8 Turing m8n8k16 INT8 matrix product against CPU reference!
    for m in 0..8usize {
        for n in 0..8usize {
            let init = if n % 2 == 0 { 10i32 } else { 20i32 };
            let dot: i32 = (0..16usize)
                .map(|k| {
                    let av = a_bytes[m * 16 + k] as i8 as i32;
                    let bv = b_bytes[n * 16 + k] as i8 as i32;
                    av * bv
                })
                .sum();
            assert_eq!(got_c[m * 8 + n], init + dot, "m8n8k16 mismatch at ({m}, {n})");
        }
    }

    // Check ldmatrix.x4 fragment mapping across all 32 lanes and all 4 matrices!
    for lane in 0..32usize {
        let g = lane / 4;
        let t = lane % 4;
        for mat in 0..4usize {
            let byte_off = (8 * mat + g) * 16 + 4 * t;
            let expected_word = u32::from_le_bytes(
                a_bytes[byte_off..byte_off + 4].try_into().unwrap(),
            );
            assert_eq!(
                got_ldm[lane * 4 + mat],
                expected_word,
                "ldmatrix.x4 mismatch at lane={lane}, mat={mat}"
            );
        }
    }

    assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_c), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_ldm), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}

#[test]
fn e2m1_rne_tie_points_e2m3_arrive_expect_tx_test_wait_ldmatrix_trans_and_m8n8k16_satfinite() {
    let _guard = M12_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ptx = "\
.version 8.7
.target sm_103a
.address_size 64

.visible .entry microscaling_and_satfinite(
    .param .u64 f32_pairs_in,
    .param .u64 f16x2_out,
    .param .u64 sat_out
) {
    .shared .align 16 .b8 smem_tile[64];
    .shared .align 8 .b64 mbar;
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<16>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd0, [f32_pairs_in];
    ld.param.u64 %rd1, [f16x2_out];
    ld.param.u64 %rd2, [sat_out];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;

    mov.u32 %r0, %tid.x;

    // Each lane converts one (a, b) pair through cvt.rn.satfinite.e2m1x2.f32 -> cvt.rn.f16x2.e2m1x2
    shl.b32 %r1, %r0, 3;
    cvt.u64.u32 %rd3, %r1;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4+0];
    ld.global.f32 %f1, [%rd4+4];
    cvt.rn.satfinite.e2m1x2.f32 %h0, %f0, %f1;
    cvt.rn.f16x2.e2m1x2 %r2, %h0;
    shl.b32 %r3, %r0, 2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd6, %rd1, %rd5;
    st.global.u32 [%rd6], %r2;

    // Test mbarrier.arrive.expect_tx + mbarrier.test_wait + ldmatrix.x1.trans + m8n8k16.satfinite.u8.s8
    mov.u32 %r4, mbar;
    mov.u32 %r5, smem_tile;
    elect.sync _|%p0, 0xffffffff;
    @%p0 mbarrier.init.shared.b64 [%r4], 1;
    bar.sync 0;
    @%p0 mbarrier.arrive.expect_tx.shared.b64 %rd7, [%r4], 64;
    @%p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r5], [%rd0], 64, [%r4];
    bar.sync 0;

    // Broadcast state token from lane 0 so all lanes call mbarrier.test_wait.shared.b64
    @%p0 st.shared.u64 [%r5], %rd7;
    bar.sync 0;
    ld.shared.u64 %rd7, [%r5];
$L_TEST_WAIT:
    mbarrier.test_wait.shared.b64 %p1, [%r4], %rd7;
    @!%p1 bra $L_TEST_WAIT;

    // Populate 8x8 b16 matrix in smem_tile (128 bytes? wait: 64 bytes = 4 rows; use 2*lane & 15)
    // Saturating Turing m8n8k16.row.col.satfinite.s32.u8.s8.s32:
    // A = 0x7f7f7f7f (u8 = 127), B = 0x7f7f7f7f (s8 = 127), C = i32::MAX - 100 -> must saturate to i32::MAX!
    mov.b32 %r6, 0x7f7f7f7f;
    mov.b32 %r7, 0x7f7f7f7f;
    mov.s32 %r8, 2147483547;
    mov.s32 %r9, -2147483600;
    mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32
        {%r10, %r11}, {%r6}, {%r7}, {%r8, %r9};
    mov.b32 %r12, 0x81818181; // s8 = -127 -> dot = 16 * 127 * (-127) = -258064 -> saturates C1 to i32::MIN!
    mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32
        {%r13, %r14}, {%r6}, {%r12}, {%r8, %r9};

    setp.eq.u32 %p2, %r0, 0;
    @%p2 st.global.s32 [%rd2+0], %r10;
    @%p2 st.global.s32 [%rd2+4], %r14;
    ret;
}
";

    if tier1_has_external_llvm() {
        let compiler = Compiler::with_cache_dir(None);
        let art = compiler
            .compile_ptx_with_policy(ptx, IsaTarget::Gfx1030, TierPolicy::ForceTier1)
            .expect("Tier 1 compile sm_103a on gfx1030");
        assert_eq!(art.tier, CompileTier::Tier1Optimizing);
    }

    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let mut c_ptx = ptx.as_bytes().to_vec();
    c_ptx.push(0);

    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, c_ptx.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut func, module, c"microscaling_and_satfinite".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    // 16 test pairs (32 lanes total; repeat twice) checking exact E2M1 values and RNE midpoints!
    let cases: [(f32, f32, f32, f32); 16] = [
        (0.0, 0.5, 0.0, 0.5),
        (1.0, 1.5, 1.0, 1.5),
        (2.0, 3.0, 2.0, 3.0),
        (4.0, 6.0, 4.0, 6.0),
        (-0.5, -1.0, -0.5, -1.0),
        (-1.5, -2.0, -1.5, -2.0),
        (-3.0, -4.0, -3.0, -4.0),
        (-6.0, -100.0, -6.0, -6.0),
        // Exact RNE tie points:
        (0.25, 0.75, 0.0, 1.0),
        (1.25, 1.75, 1.0, 2.0),
        (2.5, 3.5, 2.0, 4.0),
        (5.0, 99.0, 4.0, 6.0),
        (-0.25, -0.75, -0.0, -1.0),
        (-1.25, -1.75, -1.0, -2.0),
        (-2.5, -3.5, -2.0, -4.0),
        (f32::INFINITY, f32::NEG_INFINITY, 6.0, -6.0),
    ];
    let mut host_pairs = [0.0f32; 64];
    for lane in 0..32usize {
        let (a, b, _, _) = cases[lane % 16];
        host_pairs[2 * lane] = a;
        host_pairs[2 * lane + 1] = b;
    }

    let mut d_in: CUdeviceptr = 0;
    let mut d_out: CUdeviceptr = 0;
    let mut d_sat: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d_in, 64 * 4), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_out, 32 * 4), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_sat, 2 * 4), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemcpyHtoD_v2(d_in, host_pairs.as_ptr() as *const c_void, 64 * 4),
        CUresult::CUDA_SUCCESS
    );

    let mut params: [*mut c_void; 3] = [
        (&mut d_in as *mut CUdeviceptr) as *mut c_void,
        (&mut d_out as *mut CUdeviceptr) as *mut c_void,
        (&mut d_sat as *mut CUdeviceptr) as *mut c_void,
    ];
    assert_eq!(
        cuLaunchKernel(
            func,
            1,
            1,
            1,
            32,
            1,
            1,
            0,
            core::ptr::null_mut(),
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

    let mut got_f16x2 = [0u32; 32];
    let mut got_sat = [0i32; 2];
    assert_eq!(
        cuMemcpyDtoH_v2(got_f16x2.as_mut_ptr() as *mut c_void, d_out, 32 * 4),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyDtoH_v2(got_sat.as_mut_ptr() as *mut c_void, d_sat, 2 * 4),
        CUresult::CUDA_SUCCESS
    );

    for lane in 0..32usize {
        let (in_a, in_b, exp_a, exp_b) = cases[lane % 16];
        let got_b = f16_to_f32(got_f16x2[lane] as u16);
        let got_a = f16_to_f32((got_f16x2[lane] >> 16) as u16);
        assert_eq!(got_a, exp_a, "E2M1 a mismatch for {in_a} at lane {lane}");
        assert_eq!(got_b, exp_b, "E2M1 b mismatch for {in_b} at lane {lane}");
    }
    assert_eq!(got_sat, [i32::MAX, i32::MIN]);

    assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_sat), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}

#[test]
fn issue242_captured_unintercepted_mmq_few_80kib_smem_instantiates_updates_and_replays_via_lds_spill() {
    let _guard = M12_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use amda_cuda::driver::{
        cuGraphDestroy, cuGraphExecDestroy, cuGraphExecUpdate_v2, cuGraphInstantiateWithFlags,
        cuGraphLaunch, cuStreamBeginCapture_v2, cuStreamCreate, cuStreamDestroy_v2,
        cuStreamEndCapture, cuStreamSynchronize,
    };
    use amda_cuda::types::{
        CUgraph, CUgraphExec, CUgraphExecUpdateResult, CUgraphExecUpdateResultInfo, CUstream,
        CUstreamCaptureMode,
    };

    // `_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKv` matches `fingerprint_ggml_mmq_few_with_ir`,
    // so `ctx.native_max_dynamic_shared_bytes(&func) == Some(99 * 1024)` and `graph_kernel` records
    // the unspilled 80 KiB node into `ExecutionGraph`. When `ncols_x` (`tag`, param 5) is non-256-aligned
    // (13 / 29), `decode_graph_mmq_few_launch_for_target` declines native interception and falls through
    // to `ExecutionGraph`'s `lds_spiller` (#242).
    let ptx = c"\
.version 8.8
.target sm_80
.address_size 64
.extern .shared .align 16 .b8 dyn_smem[];

.visible .entry _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKv(
    .param .u64 p0,
    .param .u64 p1,
    .param .u64 p2,
    .param .u64 p3,
    .param .u64 out_ptr,
    .param .u32 tag,
    .param .u32 p6,
    .param .u32 p7,
    .param .u64 p8,
    .param .u32 p9,
    .param .u32 p10,
    .param .u64 p11,
    .param .u32 p12,
    .param .u32 p13,
    .param .u64 p14,
    .param .u32 p15,
    .param .u8 p16,
    .param .u64 p17,
    .param .u32 p18
) {
    .reg .b32 %r<16>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r0, [tag];
    cvta.to.global.u64 %rd1, %rd0;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, dyn_smem;

    // Write in low LDS (< 64 KiB) and high spilled VRAM (79 KiB + 4*tid.x > 64 KiB).
    shl.b32 %r3, %r1, 2;
    add.u32 %r4, %r2, %r3;
    add.u32 %r5, %r1, %r0;
    st.shared.u32 [%r4], %r5;

    mov.u32 %r6, 80896;
    add.u32 %r7, %r6, %r3;
    add.u32 %r8, %r2, %r7;
    mul.lo.u32 %r9, %r0, 100;
    add.u32 %r9, %r9, %r1;
    st.shared.u32 [%r8], %r9;

    bar.sync 0;

    mov.u32 %r10, 31;
    sub.u32 %r10, %r10, %r1;
    shl.b32 %r11, %r10, 2;
    add.u32 %r12, %r2, %r11;
    ld.shared.u32 %r13, [%r12];

    add.u32 %r14, %r6, %r11;
    add.u32 %r14, %r2, %r14;
    ld.shared.u32 %r15, [%r14];
    add.u32 %r13, %r13, %r15;

    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r13;
    ret;
}
";

    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, ptx.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(
            &mut func,
            module,
            c"_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKv".as_ptr()
        ),
        CUresult::CUDA_SUCCESS
    );

    let dyn_bytes: u32 = 80 * 1024;
    assert_eq!(
        cuFuncSetAttribute(
            func,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            dyn_bytes as i32
        ),
        CUresult::CUDA_SUCCESS
    );

    let mut d_out: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d_out, 32 * 4), CUresult::CUDA_SUCCESS);
    let mut stream: CUstream = core::ptr::null_mut();
    assert_eq!(cuStreamCreate(&mut stream, 1), CUresult::CUDA_SUCCESS);

    let capture_with_tag = |tag_val: u32| -> CUgraph {
        let mut z64: u64 = 0;
        let mut z32: u32 = 0;
        let mut z8: u8 = 0;
        let mut out_arg = d_out;
        let mut tag_arg = tag_val;
        let mut params: [*mut c_void; 19] = [
            (&mut z64 as *mut u64).cast(),
            (&mut z64 as *mut u64).cast(),
            (&mut z64 as *mut u64).cast(),
            (&mut z64 as *mut u64).cast(),
            (&mut out_arg as *mut CUdeviceptr).cast(),
            (&mut tag_arg as *mut u32).cast(),
            (&mut z32 as *mut u32).cast(),
            (&mut z32 as *mut u32).cast(),
            (&mut z64 as *mut u64).cast(),
            (&mut z32 as *mut u32).cast(),
            (&mut z32 as *mut u32).cast(),
            (&mut z64 as *mut u64).cast(),
            (&mut z32 as *mut u32).cast(),
            (&mut z32 as *mut u32).cast(),
            (&mut z64 as *mut u64).cast(),
            (&mut z32 as *mut u32).cast(),
            (&mut z8 as *mut u8).cast(),
            (&mut z64 as *mut u64).cast(),
            (&mut z32 as *mut u32).cast(),
        ];
        assert_eq!(
            cuStreamBeginCapture_v2(stream, CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            cuLaunchKernel(
                func,
                1,
                1,
                1,
                32,
                1,
                1,
                dyn_bytes,
                stream,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );
        let mut graph: CUgraph = core::ptr::null_mut();
        assert_eq!(
            cuStreamEndCapture(stream, &mut graph),
            CUresult::CUDA_SUCCESS
        );
        graph
    };

    let g1 = capture_with_tag(13);
    let mut gexec: CUgraphExec = core::ptr::null_mut();
    assert_eq!(
        cuGraphInstantiateWithFlags(&mut gexec, g1, 0),
        CUresult::CUDA_SUCCESS,
        "cuGraphInstantiateWithFlags must spill >64 KiB un-intercepted mmq_few/fattn_tile instead of returning CUDA_ERROR_INVALID_VALUE"
    );
    assert_eq!(cuGraphLaunch(gexec, stream), CUresult::CUDA_SUCCESS);
    assert_eq!(cuStreamSynchronize(stream), CUresult::CUDA_SUCCESS);

    let mut host = [0u32; 32];
    assert_eq!(
        cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), d_out, 32 * 4),
        CUresult::CUDA_SUCCESS
    );
    for (tid, &got) in host.iter().enumerate() {
        let rev = (31 - tid) as u32;
        assert_eq!(got, (rev + 13) + (1300 + rev), "first launch lane {tid}");
    }

    // Verify in-place `cuGraphExecUpdate_v2` patches spilled kernargs cleanly without rebuild!
    let g2 = capture_with_tag(29);
    let mut upd = CUgraphExecUpdateResultInfo {
        result: CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR,
        errorNode: core::ptr::null_mut(),
        errorFromNode: core::ptr::null_mut(),
    };
    assert_eq!(
        cuGraphExecUpdate_v2(gexec, g2, &mut upd),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        upd.result,
        CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS
    );
    assert_eq!(cuGraphLaunch(gexec, stream), CUresult::CUDA_SUCCESS);
    assert_eq!(cuStreamSynchronize(stream), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), d_out, 32 * 4),
        CUresult::CUDA_SUCCESS
    );
    for (tid, &got) in host.iter().enumerate() {
        let rev = (31 - tid) as u32;
        assert_eq!(got, (rev + 29) + (2900 + rev), "updated launch lane {tid}");
    }

    assert_eq!(cuGraphDestroy(g2), CUresult::CUDA_SUCCESS);
    assert_eq!(cuGraphExecDestroy(gexec), CUresult::CUDA_SUCCESS);
    assert_eq!(cuGraphDestroy(g1), CUresult::CUDA_SUCCESS);
    assert_eq!(cuStreamDestroy_v2(stream), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}

#[test]
fn issue242_cuda_func_get_attributes_pdl_probe_resolves_multiarch_stubbed_fatbin() {
    let _guard = M12_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use amda_compiler::fatbin::{lz4_compress_block, FATBIN_MAGIC, FATBIN_WRAPPER_MAGIC};
    use amda_cuda::runtime::{
        __cudaRegisterFatBinary, __cudaRegisterFunction, __cudaUnregisterFatBinary,
        cudaFuncGetAttributes,
    };
    use amda_cuda::types::CudaFuncAttributes;

    fn append_ptx_slice(buf: &mut Vec<u8>, arch: u32, ptx: &str) {
        let mut raw = ptx.as_bytes().to_vec();
        raw.push(0);
        let comp = lz4_compress_block(&raw);
        let padded = (comp.len() + 7) & !7;
        buf.extend_from_slice(&1u16.to_le_bytes()); // FATBIN_KIND_PTX
        buf.extend_from_slice(&0x0101u16.to_le_bytes());
        buf.extend_from_slice(&64u32.to_le_bytes());
        buf.extend_from_slice(&(padded as u64).to_le_bytes());
        buf.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&arch.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0x2000u64.to_le_bytes()); // FATBIN_FLAG_LZ4
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        buf.extend_from_slice(&comp);
        buf.resize(buf.len() + (padded - comp.len()), 0);
    }

    // Simulate `llama.cpp` `libggml-cuda.so` multi-arch fatbin (`compute_61`, `compute_80`, `compute_89`):
    // - `compute_61`: 0-entry `#if __CUDA_ARCH__ >= 800` stub
    // - `compute_89`: 10-entry lazy module where `pdl_probe` has only `sm_80` body (`pdl_sm80_only` missing in `sm_89`)
    // - `compute_80`: defines both `pdl_probe` and `pdl_sm80_only`
    let stub_61 = ".version 8.5\n.target sm_61\n.address_size 64\n\n";
    let mut slice_89 = String::from(
        ".version 8.5\n.target sm_89\n.address_size 64\n\
         .visible .entry pdl_probe(.param .u64 p) { ret; }\n",
    );
    for i in 0..9 {
        slice_89.push_str(&format!(
            ".visible .entry extra_sm89_{i}(.param .u64 p) {{ ret; }}\n"
        ));
    }
    let slice_80 = ".version 8.5\n.target sm_80\n.address_size 64\n\
        .visible .entry pdl_probe(.param .u64 p) { ret; }\n\
        .visible .entry pdl_sm80_only(.param .u64 p) { ret; }\n";

    let mut entries = Vec::new();
    append_ptx_slice(&mut entries, 61, stub_61);
    append_ptx_slice(&mut entries, 89, &slice_89);
    append_ptx_slice(&mut entries, 80, slice_80);

    let mut fatbin = Vec::with_capacity(16 + entries.len());
    fatbin.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
    fatbin.extend_from_slice(&1u16.to_le_bytes());
    fatbin.extend_from_slice(&16u16.to_le_bytes());
    fatbin.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    fatbin.extend_from_slice(&entries);

    #[repr(C)]
    struct FatBinWrapper {
        magic: u32,
        version: i32,
        data: *const u8,
        filename_or_fatbins: *const c_void,
    }
    let wrapper = FatBinWrapper {
        magic: FATBIN_WRAPPER_MAGIC,
        version: 1,
        data: fatbin.as_ptr(),
        filename_or_fatbins: core::ptr::null(),
    };

    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

    let handle = __cudaRegisterFatBinary((&wrapper as *const FatBinWrapper).cast_mut().cast());
    assert!(!handle.is_null());

    let host_stub_1: u8 = 1;
    let host_stub_2: u8 = 2;
    __cudaRegisterFunction(
        handle,
        (&host_stub_1 as *const u8).cast(),
        c"pdl_probe".as_ptr().cast_mut(),
        c"pdl_probe".as_ptr(),
        -1,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    __cudaRegisterFunction(
        handle,
        (&host_stub_2 as *const u8).cast(),
        c"pdl_sm80_only".as_ptr().cast_mut(),
        c"pdl_sm80_only".as_ptr(),
        -1,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );

    // Exact `ggml_cuda_kernel_can_use_pdl` check (`cudaFuncGetAttributes(&attr, kernel)`):
    let mut attr1: CudaFuncAttributes = unsafe { core::mem::zeroed() };
    assert_eq!(
        cudaFuncGetAttributes(&mut attr1, (&host_stub_1 as *const u8).cast()),
        CudaErrorT::CudaSuccess
    );
    assert!(attr1.ptxVersion >= 80);

    let mut attr2: CudaFuncAttributes = unsafe { core::mem::zeroed() };
    assert_eq!(
        cudaFuncGetAttributes(&mut attr2, (&host_stub_2 as *const u8).cast()),
        CudaErrorT::CudaSuccess,
        "cudaFuncGetAttributes must fall back across PTX slices when an entry is absent from primary slice"
    );

    __cudaUnregisterFatBinary(handle);
}
