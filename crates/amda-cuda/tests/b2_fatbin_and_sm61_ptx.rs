use amda_compiler::{
    build_compressed_ptx_fatbin_from_payload, build_zlib_ptx_fatbin, build_zstd_ptx_fatbin,
    deflate,
};
use amda_cuda::{
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamSynchronize, cudaSetDevice,
    CUdeviceptr, CUfunction, CUmodule, CUresult, CudaErrorT,
};
use core::ffi::c_void;
use std::ffi::CString;

const GGML_SM61_KERNEL_PTX: &str = r#"
    .version 8.0
    .target sm_61
    .address_size 64

    .const .align 4 .u32 c_table[4] = { 10, 20, 30, 40 };
    .global .align 1 .b8 g_lut[8] = { 3, 5, 7, 11, 13, 17, 19, 23 };

    .visible .entry sm61_full_ops(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    )
    .reqntid 32, 1, 1
    {
        .reg .pred %p<6>;
        .reg .b32 %r<40>;
        .reg .b64 %rd<20>;
        .reg .f32 %f<8>;

        ld.param.u64 %rd1, [in_ptr];
        ld.param.u64 %rd2, [out_ptr];
        cvta.to.global.u64 %rd3, %rd1;
        cvta.to.global.u64 %rd4, %rd2;

        mov.u32 %r0, %tid.x;

        // 1. 64-bit pointer unpack -> add.cc/addc byte offset -> repack + ld.global.nc
        mul.lo.u32 %r1, %r0, 4;
        mov.b64 {%r2, %r3}, %rd3;
        add.cc.u32 %r2, %r2, %r1;
        addc.u32 %r3, %r3, 0;
        mov.b64 %rd5, {%r2, %r3};
        ld.global.nc.u32 %r4, [%rd5];

        // 2. .const array + initialized .global array
        and.b32 %r5, %r0, 3;
        mul.wide.u32 %rd6, %r5, 4;
        mov.u64 %rd7, c_table;
        add.u64 %rd8, %rd7, %rd6;
        ld.const.u32 %r6, [%rd8];

        and.b32 %r7, %r0, 7;
        cvt.u64.u32 %rd9, %r7;
        mov.u64 %rd10, g_lut;
        add.u64 %rd11, %rd10, %rd9;
        ld.global.nc.u8 %r8, [%rd11];

        // 3. lop3 (mux: (a & b) | (~a & c) = 0xCA), popc, clz, brev, sad, not, cnot, mul.hi
        lop3.b32 %r9, 0xf0f0f0f0, 0xaaaaaaaa, 0x55555555, 0xca;
        popc.b32 %r10, %r9;
        clz.b32 %r11, 0x00100000;
        brev.b32 %r12, 0x80000001;
        mul.hi.u32 %r13, 0x80000000, 6;
        sad.s32 %r14, -5, 3, %r10;
        cnot.b32 %r15, 0;
        not.b32 %r16, 0xfffffffe;

        // 4. sub.cc + subc (0x2_0000_0001 - 3 = 0x1_ffff_fffe -> hi == 1, lo == 0xffff_fffe)
        mov.u32 %r17, 1;
        mov.u32 %r18, 2;
        sub.cc.u32 %r17, %r17, 3;
        subc.u32 %r18, %r18, 0;

        // 5. Sub-warp shfl.sync.bfly width=16 (0x101f): sum 16 lanes (lanes 0..15 and 16..31 separately)
        mov.u32 %r20, %r4;
        shfl.sync.bfly.b32 %r21, %r20, 8, 0x101f, 0xffffffff;
        add.u32 %r20, %r20, %r21;
        shfl.sync.bfly.b32 %r21, %r20, 4, 0x101f, 0xffffffff;
        add.u32 %r20, %r20, %r21;
        shfl.sync.bfly.b32 %r21, %r20, 2, 0x101f, 0xffffffff;
        add.u32 %r20, %r20, %r21;
        shfl.sync.bfly.b32 %r21, %r20, 1, 0x101f, 0xffffffff;
        add.u32 %r20, %r20, %r21;

        // 6. Dual-pred setp + combiner + packed f16x2 fma
        setp.lt.u32 %p1|%p2, %r0, 16;
        selp.u32 %r22, 100, 200, %p2;

        mov.f32 %f1, 0f40000000; // 2.0
        mov.f32 %f2, 0f40400000; // 3.0
        cvt.rn.f16x2.f32 %r23, %f1, %f2; // hi=2.0, lo=3.0
        fma.rn.f16x2 %r24, %r23, %r23, %r23; // hi=6.0 (0x4600), lo=12.0 (0x4A00) -> 0x4600_4A00
        shr.u32 %r25, %r24, 16;

        // Combine deterministic checksum per lane
        // r6 = c_table[tid & 3]
        // r8 = g_lut[tid & 7]
        // r11 = 11, r12 = 0x80000001 (masked & 0xff = 1), r13 = 3, r14 = 8 + 16 = 24, r15 = 1, r16 = 1, r18 = 1
        and.b32 %r12, %r12, 255;
        add.u32 %r30, %r20, %r6;
        add.u32 %r30, %r30, %r8;
        add.u32 %r30, %r30, %r11;
        add.u32 %r30, %r30, %r12;
        add.u32 %r30, %r30, %r13;
        add.u32 %r30, %r30, %r14;
        add.u32 %r30, %r30, %r15;
        add.u32 %r30, %r30, %r16;
        add.u32 %r30, %r30, %r18;
        add.u32 %r30, %r30, %r22;
        add.u32 %r30, %r30, %r25;

        mul.wide.u32 %rd12, %r0, 4;
        add.u64 %rd13, %rd4, %rd12;
        st.volatile.global.u32 [%rd13], %r30;
        ret;
    }
"#;

fn run_fatbin_image(fatbin_bytes: &[u8]) {
    let unpacked = amda_compiler::unpack_fatbin(fatbin_bytes).expect("fatbin must unpack");
    let parsed = amda_compiler::parse_ptx(&unpacked).expect("unpacked PTX must parse");
    let _ir = amda_compiler::lower_ptx_to_ir(&parsed, amda_elf::IsaTarget::Gfx942)
        .expect("unpacked PTX must lower");

    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, fatbin_bytes.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );

    let fname = CString::new("sm61_full_ops").unwrap();
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut func, module, fname.as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    let input: Vec<u32> = (1..=32).collect();
    let mut output = vec![0u32; 32];
    let byte_len = input.len() * 4;

    let mut d_in: CUdeviceptr = 0;
    let mut d_out: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d_in, byte_len), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_out, byte_len), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemcpyHtoD_v2(d_in, input.as_ptr() as *const c_void, byte_len),
        CUresult::CUDA_SUCCESS
    );

    let mut arg0 = d_in;
    let mut arg1 = d_out;
    let mut params: [*mut c_void; 2] = [
        (&mut arg0 as *mut CUdeviceptr) as *mut c_void,
        (&mut arg1 as *mut CUdeviceptr) as *mut c_void,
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
    assert_eq!(
        cuStreamSynchronize(core::ptr::null_mut()),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyDtoH_v2(output.as_mut_ptr() as *mut c_void, d_out, byte_len),
        CUresult::CUDA_SUCCESS
    );

    let c_table = [10u32, 20, 30, 40];
    let g_lut = [3u32, 5, 7, 11, 13, 17, 19, 23];
    // Sub-warp width=16 sums: lanes 0..15 -> sum(1..=16)=136; lanes 16..31 -> sum(17..=32)=392.
    for tid in 0..32usize {
        let seg_sum = if tid < 16 { 136u32 } else { 392u32 };
        let dual_sel = if tid < 16 { 200u32 } else { 100u32 }; // p2 = !(tid < 16)
        let f16_hi = 0x4600u32; // half(6.0)
        // r11=11, r12&0xff=1, r13=3, r14=24, r15=1, r16=1, r18=1 -> sum = 42
        let expected = seg_sum + c_table[tid & 3] + g_lut[tid & 7] + 42 + dual_sel + f16_hi;
        assert_eq!(
            output[tid], expected,
            "mismatch at lane {tid}: got {}, expected {expected}",
            output[tid]
        );
    }

    assert_eq!(cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}

#[test]
fn zlib_gzip_and_zstd_fatbins_execute_sm61_ggml_ptx_end_to_end() {
    // 1. Zlib-compressed fatbin (`nvcc` classic compressed PTX)
    let zlib_fatbin = build_zlib_ptx_fatbin(GGML_SM61_KERNEL_PTX);
    run_fatbin_image(&zlib_fatbin);

    // 2. Zstandard-compressed fatbin (`nvcc` CUDA 11.8+ / 12.x `--compress-mode=size` / default)
    let zstd_fatbin = build_zstd_ptx_fatbin(GGML_SM61_KERNEL_PTX);
    run_fatbin_image(&zstd_fatbin);

    // 3. Gzip-compressed fatbin payload
    let mut raw = GGML_SM61_KERNEL_PTX.as_bytes().to_vec();
    raw.push(0);
    let gz = deflate::compress_gzip(&raw);
    let gz_fatbin = build_compressed_ptx_fatbin_from_payload(
        &gz,
        amda_compiler::fatbin::FATBIN_FLAG_COMPRESS,
        raw.len(),
    );
    run_fatbin_image(&gz_fatbin);
}
