//! Warp-coalesced atomics: one lane clears a `.shared` slot, every lane adds to it, the same
//! lane publishes the sum. There is no barrier in between, so the result depends on all lanes
//! of the warp reaching the shared atomic together.

use amda_cuda::{
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuModuleGetFunction,
    cuModuleLoadData, cuModuleUnload, cuStreamSynchronize, cudaSetDevice, CUdeviceptr, CUfunction,
    CUmodule, CUresult, CudaErrorT,
};
use core::ffi::c_void;

const PTX: &str = r#".version 7.8
.target sm_80
.address_size 64
.visible .entry k(.param .u64 pout)
{
    .shared .align 4 .b8 slot[16];
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [pout];
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    shr.u32 %r3, %r1, 5;
    shl.b32 %r4, %r3, 2;
    mov.u32 %r5, slot;
    add.s32 %r6, %r5, %r4;
    mul.wide.u32 %rd2, %r3, 8;
    add.s64 %rd3, %rd1, %rd2;
    setp.ne.s32 %p1, %r2, 0;
    cvt.rn.f32.u32 %f1, %r1;
    mov.f32 %f2, 0f3F800000;
    @%p1 bra L1;
    mov.u32 %r7, 0;
    st.shared.u32 [%r6], %r7;
L1:
    atom.shared.add.f32 %f3, [%r6], %f2;
    @%p1 bra L2;
    ld.shared.f32 %f4, [%r6];
    st.global.f32 [%rd3], %f4;
    mov.u32 %r7, 0;
    st.shared.u32 [%r6], %r7;
L2:
    atom.shared.add.f32 %f3, [%r6], %f1;
    @%p1 bra L3;
    ld.shared.f32 %f5, [%r6];
    st.global.f32 [%rd3+4], %f5;
L3:
    ret;
}
"#;

#[test]
fn leader_reads_the_sum_of_all_lanes() {
    // The interpreter of the mock backend runs one thread after the other up to a barrier.
    if std::env::var("AMDA_BACKEND").as_deref() != Ok("kfd") {
        eprintln!("skipping live shared-atomic test (set AMDA_BACKEND=kfd to run on GPU)");
        return;
    }
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let src = format!("{PTX}\0");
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
    let mut out = [0f32; 8];
    let bytes = core::mem::size_of_val(&out);
    let mut dout: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut dout, bytes), CUresult::CUDA_SUCCESS);
    let mut params = [(&mut dout as *mut CUdeviceptr).cast::<c_void>()];
    assert_eq!(
        cuLaunchKernel(
            func,
            1,
            1,
            1,
            128,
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
        cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, dout, bytes),
        CUresult::CUDA_SUCCESS
    );
    // Per warp: the lane count, then the sum of the thread indices.
    assert_eq!(out, [32., 496., 32., 1520., 32., 2544., 32., 3568.]);
    assert_eq!(cuMemFree_v2(dout), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}
