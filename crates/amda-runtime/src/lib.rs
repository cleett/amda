//! AMDA core AMD-native GPU runtime.

pub mod context;
pub mod diff;
pub mod error;
pub mod graph;
pub(crate) mod launch;
pub mod memory;
pub mod module;
pub mod stream;
pub mod trace;

pub use context::{Context, Runtime, TierStats};
pub use diff::{
    compare_f32_slices, execute_ptx_f32_on_backend, run_differential_ptx_f32, DiffKernelArg,
    DiffMismatch, DiffReport, DiffTolerance,
};
pub use error::RuntimeError;
pub use graph::{ExecutableGraph, ExecutionGraph, GraphNode, GraphNodeKind};
pub use memory::{
    align_up_alias, plan_activation_aliasing, ActivationAliasPlan, AliasStats,
    AliasedBufferPlacement, LivenessInterval, MemoryPool, MemoryStats, TransientAlloc,
    VmmAccessProt, VmmMapping, VmmPhysicalHandle, VmmRegistry, VmmReservation, ALIAS_ALIGNMENT,
    VMM_GRANULARITY,
};
pub use module::{pack_kernargs, KernelFunction, LoadedModule};
pub use stream::{
    Event, Stream, CU_EVENT_BLOCKING_SYNC, CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING,
    CU_EVENT_INTERPROCESS,
};
pub use trace::{
    export_chrome_trace_json, format_hex_preview, load_profile_events_jsonl, parse_trace_flag,
    profile_enabled, profile_now_us, record_profile_event, trace_enabled, trace_log, ProfileEvent,
};

#[cfg(test)]
mod tests {
    use super::*;
    use amda_elf::IsaTarget;
    use amda_hal::MockBackend;
    use std::sync::Arc;

    const VEC_ADD_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry vector_add(
            .param .u64 a,
            .param .u64 b,
            .param .u64 c,
            .param .u32 n
        ) {
            .reg .pred %p<2>;
            .reg .f32 %f<4>;
            .reg .b32 %r<6>;
            .reg .b64 %rd<10>;

            ld.param.u64 %rd1, [a];
            ld.param.u64 %rd2, [b];
            ld.param.u64 %rd3, [c];
            ld.param.u32 %r1, [n];

            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ntid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.s32 %r5, %r2, %r3, %r4;
            setp.ge.s32 %p1, %r5, %r1;
            @%p1 bra $L_EXIT;

            cvta.to.global.u64 %rd4, %rd1;
            cvta.to.global.u64 %rd5, %rd2;
            cvta.to.global.u64 %rd6, %rd3;
            mul.wide.s32 %rd7, %r5, 4;
            add.s64 %rd8, %rd4, %rd7;
            add.s64 %rd9, %rd5, %rd7;
            ld.global.f32 %f1, [%rd8];
            ld.global.f32 %f2, [%rd9];
            add.f32 %f3, %f1, %f2;
            add.s64 %rd8, %rd6, %rd7;
            st.global.f32 [%rd8], %f3;

        $L_EXIT:
            ret;
        }
    "#;

    #[test]
    fn slab_pool_reuses_buffers_and_launches_kernel() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100)));
        let ctx = rt.create_context(0).unwrap();

        let p1 = ctx.alloc(1024).unwrap();
        ctx.free(p1).unwrap();
        let p2 = ctx.alloc(1024).unwrap();
        assert_eq!(p1, p2);
        assert_eq!(ctx.memory_stats().pool_hits, 1);
        ctx.free(p2).unwrap();

        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();

        let n = 300u32;
        let bytes = (n as usize) * 4;
        let da = ctx.alloc(bytes).unwrap();
        let db = ctx.alloc(bytes).unwrap();
        let dc = ctx.alloc(bytes).unwrap();

        let ha: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let hb: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();
        let ha_bytes: Vec<u8> = ha.iter().flat_map(|f| f.to_le_bytes()).collect();
        let hb_bytes: Vec<u8> = hb.iter().flat_map(|f| f.to_le_bytes()).collect();

        ctx.copy_htod(da, &ha_bytes).unwrap();
        ctx.copy_htod(db, &hb_bytes).unwrap();

        let arg_a = da.to_le_bytes();
        let arg_b = db.to_le_bytes();
        let arg_c = dc.to_le_bytes();
        let arg_n = n.to_le_bytes();

        // 3 blocks x 128 threads = 384 threads (> 300, testing bounds check + multi-block HSA conversion)
        ctx.launch_kernel(
            &func,
            [3, 1, 1],
            [128, 1, 1],
            0,
            None,
            &[&arg_a, &arg_b, &arg_c, &arg_n],
        )
        .unwrap();

        let mut hc_bytes = vec![0u8; bytes];
        ctx.copy_dtoh(&mut hc_bytes, dc).unwrap();
        for (i, chunk) in hc_bytes.chunks_exact(4).enumerate() {
            let val = f32::from_le_bytes(chunk.try_into().unwrap());
            assert_eq!(val, (i * 3) as f32);
        }

        // Test graph capture & replay
        let kernarg_bytes =
            pack_kernargs(&func.metadata, &[&arg_a, &arg_b, &arg_c, &arg_n]).unwrap();
        let mut graph = ExecutionGraph::new();
        let n0 = graph
            .add_kernel_node(&func, [3, 1, 1], [128, 1, 1], 0, kernarg_bytes, &[])
            .unwrap();
        graph.add_barrier_node(&[n0]).unwrap();
        let exec = ctx.instantiate_graph(&graph).unwrap();
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();

        ctx.free(da).unwrap();
        ctx.free(db).unwrap();
        ctx.free(dc).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn async_eager_launches_mark_dirty_and_compute_dtod_copies_exactly() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)));
        let ctx = rt.create_context(0).unwrap();
        ctx.set_sync_launch(false);
        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let da = ctx.alloc(bytes).unwrap();
        let db = ctx.alloc(bytes).unwrap();
        let dc = ctx.alloc(bytes).unwrap();
        let ones: Vec<u8> = (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        ctx.copy_htod(da, &ones).unwrap();
        ctx.copy_htod(db, &ones).unwrap();
        ctx.copy_htod(dc, &vec![0u8; bytes]).unwrap();

        let arg_a = da.to_le_bytes();
        let arg_c = dc.to_le_bytes();
        let arg_n = n.to_le_bytes();
        // Accumulate c = c + 1 repeatedly (a = c, b = ones): every launch depends on the previous
        // one, so in-order async dispatch must preserve stream ordering through the kernarg ring.
        let launches = 300u32;
        for _ in 0..launches {
            ctx.launch_kernel(
                &func,
                [1, 1, 1],
                [64, 1, 1],
                0,
                None,
                &[&arg_c, &db.to_le_bytes(), &arg_c, &arg_n],
            )
            .unwrap();
        }
        assert_eq!(ctx.dirty_queue_count(), 1);
        let mut out = vec![0u8; bytes];
        ctx.copy_dtoh(&mut out, dc).unwrap();
        assert_eq!(ctx.dirty_queue_count(), 0);
        for chunk in out.chunks_exact(4) {
            assert_eq!(f32::from_le_bytes(chunk.try_into().unwrap()), launches as f32);
        }
        let _ = arg_a;

        // Compute-kernel DtoD (forced on the mock backend) including a non-multiple-of-16 tail.
        let len = 4096 + 7;
        let src = ctx.alloc(len).unwrap();
        let dst = ctx.alloc(len).unwrap();
        let pattern: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
        ctx.copy_htod(src, &pattern).unwrap();
        ctx.copy_htod(dst, &vec![0u8; len]).unwrap();
        ctx.copy_dtod_compute(dst, src, len, None).unwrap();
        let mut back = vec![0u8; len];
        ctx.copy_dtoh(&mut back, dst).unwrap();
        assert_eq!(back, pattern);
        assert!(ctx.copy_dtod_compute(dst + 4, src, 64, None).is_err());

        for p in [da, db, dc, src, dst] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(module).unwrap();
    }

    /// One-warp 16x8x16 Tensor-Core tile: `cp.async` staging, `ldmatrix` fragments (B either
    /// column-major with plain `ldmatrix` or row-major with `.trans`), and `mma.sync`.
    fn sm80_mma_tile_ptx(b_row_major: bool, bf16: bool) -> String {
        let ty = if bf16 { "bf16" } else { "f16" };
        let (b_addr, ldm_b) = if b_row_major {
            // Row-major B (16 k x 8 n): matrix j covers k rows 8j..8j+7; lane supplies row (k) addr.
            (
                "shl.b32 %r30, %r10, 3;\n            add.u32 %r30, %r30, %r8;\n            shl.b32 %r30, %r30, 4;\n            add.u32 %r31, %r5, %r30;",
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r24, %r25}, [%r31];",
            )
        } else {
            // Column-major B: matrix j covers k 8j..8j+7 of column n = lane & 7.
            (
                "shl.b32 %r30, %r8, 5;\n            shl.b32 %r32, %r10, 4;\n            add.u32 %r30, %r30, %r32;\n            add.u32 %r31, %r5, %r30;",
                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r24, %r25}, [%r31];",
            )
        };
        format!(
            r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry mma_tile(.param .u64 pa, .param .u64 pb, .param .u64 pd)
        {{
            .shared .align 16 .b8 sa[512];
            .shared .align 16 .b8 sb[256];
            .reg .pred %p<2>;
            .reg .f32 %f<8>;
            .reg .b32 %r<40>;
            .reg .b64 %rd<12>;
            ld.param.u64 %rd1, [pa];
            ld.param.u64 %rd2, [pb];
            ld.param.u64 %rd3, [pd];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            cvta.to.global.u64 %rd3, %rd3;
            mov.u32 %r1, %tid.x;
            mul.wide.u32 %rd4, %r1, 16;
            add.u64 %rd5, %rd1, %rd4;
            mov.u32 %r2, sa;
            shl.b32 %r3, %r1, 4;
            add.u32 %r4, %r2, %r3;
            cp.async.cg.shared.global [%r4], [%rd5], 16;
            mul.wide.u32 %rd6, %r1, 8;
            add.u64 %rd7, %rd2, %rd6;
            mov.u32 %r5, sb;
            shl.b32 %r6, %r1, 3;
            add.u32 %r7, %r5, %r6;
            cp.async.ca.shared.global [%r7], [%rd7], 8;
            cp.async.commit_group;
            cp.async.wait_all;
            bar.sync 0;
            and.b32 %r8, %r1, 7;
            shr.u32 %r9, %r1, 3;
            and.b32 %r10, %r9, 1;
            shr.u32 %r11, %r9, 1;
            and.b32 %r11, %r11, 1;
            shl.b32 %r12, %r10, 3;
            add.u32 %r12, %r12, %r8;
            shl.b32 %r12, %r12, 5;
            shl.b32 %r13, %r11, 4;
            add.u32 %r12, %r12, %r13;
            add.u32 %r14, %r2, %r12;
            ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r20, %r21, %r22, %r23}}, [%r14];
            {b_addr}
            {ldm_b}
            mov.f32 %f0, 0f3F800000;
            mov.f32 %f1, 0f00000000;
            mov.f32 %f2, 0f00000000;
            mov.f32 %f3, 0fBF800000;
            mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {{%f4, %f5, %f6, %f7}}, {{%r20, %r21, %r22, %r23}}, {{%r24, %r25}}, {{%f0, %f1, %f2, %f3}};
            shr.u32 %r15, %r1, 2;
            and.b32 %r16, %r1, 3;
            shl.b32 %r17, %r15, 3;
            shl.b32 %r18, %r16, 1;
            add.u32 %r17, %r17, %r18;
            mul.wide.u32 %rd8, %r17, 4;
            add.u64 %rd9, %rd3, %rd8;
            st.global.f32 [%rd9], %f4;
            st.global.f32 [%rd9+4], %f5;
            st.global.f32 [%rd9+256], %f6;
            st.global.f32 [%rd9+260], %f7;
            ret;
        }}
        "#
        )
    }

    #[test]
    fn sm80_cp_async_ldmatrix_and_mma_sync_match_cpu_on_wave32_and_wave64() {
        fn f16_bits(v: f32) -> u16 {
            // Exact for the small multiples of 0.25 used below.
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            if v == 0.0 {
                return sign;
            }
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            sign | ((exp as u16) << 10) | (((bits & 0x7F_FFFF) >> 13) as u16)
        }
        let a: Vec<f32> = (0..256).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.25).collect(); // 16x16 row-major
        let b: Vec<f32> = (0..128).map(|i| ((i * 5 % 9) as f32 - 4.0) * 0.5).collect(); // b[k][n] logical
        for bf16 in [false, true] {
            let enc = |v: f32| -> [u8; 2] {
                if bf16 {
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                } else {
                    f16_bits(v).to_le_bytes()
                }
            };
            let a_bytes: Vec<u8> = a.iter().flat_map(|&v| enc(v)).collect();
            for b_row_major in [false, true] {
                let b_bytes: Vec<u8> = if b_row_major {
                    (0..16).flat_map(|k| (0..8).map(move |n| (k, n))).flat_map(|(k, n)| enc(b[k * 8 + n])).collect()
                } else {
                    (0..8).flat_map(|n| (0..16).map(move |k| (k, n))).flat_map(|(k, n)| enc(b[k * 8 + n])).collect()
                };
                let mut want = vec![0.0f32; 128];
                for r in 0..16 {
                    for n in 0..8 {
                        let mut acc = match (r, n % 2) {
                            (0..=7, 0) => 1.0,
                            (8..=15, 1) => -1.0,
                            _ => 0.0,
                        };
                        for k in 0..16 {
                            acc += a[r * 16 + k] * b[k * 8 + n];
                        }
                        want[r * 8 + n] = acc;
                    }
                }
                let ptx = sm80_mma_tile_ptx(b_row_major, bf16);
                // The legalized kernel must also pass Tier 1 LLVM emission (and real llc if present).
                let compiler = amda_compiler::Compiler::with_cache_dir(None);
                let art = compiler
                    .compile_ptx_with_policy(&ptx, IsaTarget::Gfx942, amda_compiler::TierPolicy::ForceTier1)
                    .expect("sm80 Tier 1 compile");
                if let Some(llvm) = art.llvm_ir.as_deref() {
                    amda_compiler::validate_llvm_ir(llvm).expect("sm80 LLVM IR validates");
                }
                for isa in [IsaTarget::Gfx1100, IsaTarget::Gfx942] {
                    let got = execute_ptx_f32_on_backend(
                        Arc::new(MockBackend::with_isa(isa)),
                        &ptx,
                        "mma_tile",
                        [1, 1, 1],
                        [32, 1, 1],
                        0,
                        &[
                            DiffKernelArg::InputBytes(&a_bytes),
                            DiffKernelArg::InputBytes(&b_bytes),
                            DiffKernelArg::OutputF32(128),
                        ],
                    )
                    .expect("mma tile executes");
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() < 1e-3,
                            "isa={isa} bf16={bf16} b_row_major={b_row_major} idx={i}: got {g} want {w}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sm80_cp_async_zero_fills_bytes_past_src_size() {
        let ptx = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry zfill(.param .u64 pin, .param .u64 pout, .param .u32 sz)
        {
            .shared .align 16 .b8 s[16];
            .reg .b32 %r<8>;
            .reg .b64 %rd<8>;
            ld.param.u64 %rd1, [pin];
            ld.param.u64 %rd2, [pout];
            ld.param.u32 %r1, [sz];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            mov.u32 %r2, s;
            cp.async.ca.shared.global [%r2], [%rd1], 16, %r1;
            cp.async.wait_all;
            bar.sync 0;
            ld.shared.b32 %r3, [%r2];
            ld.shared.b32 %r4, [%r2+4];
            ld.shared.b32 %r5, [%r2+8];
            ld.shared.b32 %r6, [%r2+12];
            st.global.b32 [%rd2], %r3;
            st.global.b32 [%rd2+4], %r4;
            st.global.b32 [%rd2+8], %r5;
            st.global.b32 [%rd2+12], %r6;
            ret;
        }
        "#;
        let input: Vec<u8> = (1..=16u8).collect();
        let got = execute_ptx_f32_on_backend(
            Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)),
            ptx,
            "zfill",
            [1, 1, 1],
            [1, 1, 1],
            0,
            &[
                DiffKernelArg::InputBytes(&input),
                DiffKernelArg::OutputF32(4),
                DiffKernelArg::ScalarU32(6),
            ],
        )
        .expect("zero-fill kernel executes");
        let bytes: Vec<u8> = got.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
        assert_eq!(&bytes[..6], &input[..6]);
        assert!(bytes[6..].iter().all(|&b| b == 0), "bytes past src_size must be zero: {bytes:?}");
    }

    #[test]
    fn hot_kernel_promotes_from_tier0_to_tier1() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100)));
        let ctx = rt.create_context(0).unwrap();
        ctx.set_promote_threshold(3);

        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();
        assert_eq!(func.tier, amda_compiler::CompileTier::Tier0Fast);
        assert_eq!(
            ctx.kernel_tier(func.handle),
            Some((0, amda_compiler::CompileTier::Tier0Fast))
        );
        assert_eq!(ctx.active_kernel_handle(&func), func.handle);
        assert_eq!(
            ctx.active_kernel_tier(&func),
            amda_compiler::CompileTier::Tier0Fast
        );

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let da = ctx.alloc(bytes).unwrap();
        let db = ctx.alloc(bytes).unwrap();
        let dc = ctx.alloc(bytes).unwrap();
        let ha: Vec<f32> = (0..n).map(|i| (i as f32) + 1.0).collect();
        let hb: Vec<f32> = (0..n).map(|i| (i as f32) * 3.0).collect();
        ctx.copy_htod(
            da,
            &ha.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            db,
            &hb.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        let arg_a = da.to_le_bytes();
        let arg_b = db.to_le_bytes();
        let arg_c = dc.to_le_bytes();
        let arg_n = n.to_le_bytes();

        for launch_idx in 1..=3 {
            ctx.launch_kernel(
                &func,
                [1, 1, 1],
                [64, 1, 1],
                0,
                None,
                &[&arg_a, &arg_b, &arg_c, &arg_n],
            )
            .unwrap();
            let expected_tier = if launch_idx < 3 {
                amda_compiler::CompileTier::Tier0Fast
            } else {
                amda_compiler::CompileTier::Tier1Optimizing
            };
            assert_eq!(ctx.kernel_tier(func.handle), Some((launch_idx, expected_tier)));
            assert_eq!(ctx.active_kernel_tier(&func), expected_tier);
        }

        let promoted_handle = ctx.active_kernel_handle(&func);
        assert_ne!(promoted_handle, func.handle);

        let stats = ctx.tier_stats();
        assert_eq!(stats.tier0_compiles, 1);
        assert_eq!(stats.tier1_compiles, 1);
        assert_eq!(stats.hot_promotions, 1);
        assert_eq!(stats.total_launches, 3);

        ctx.free(da).unwrap();
        ctx.free(db).unwrap();
        ctx.free(dc).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn promoted_tier1_kernel_handle_dispatches_live_on_subsequent_launches() {
        use amda_hal::DeviceBackend;

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_promote_threshold(2);

        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();
        let tier0_handle = func.handle;

        let n = 128u32;
        let bytes = (n as usize) * 4;
        let da = ctx.alloc(bytes).unwrap();
        let db = ctx.alloc(bytes).unwrap();
        let dc = ctx.alloc(bytes).unwrap();

        let ha1: Vec<f32> = (0..n).map(|i| i as f32 * 2.0).collect();
        let hb1: Vec<f32> = (0..n).map(|i| i as f32 + 5.0).collect();
        ctx.copy_htod(
            da,
            &ha1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            db,
            &hb1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        let arg_a = da.to_le_bytes();
        let arg_b = db.to_le_bytes();
        let arg_c = dc.to_le_bytes();
        let arg_n = n.to_le_bytes();

        // Launch 1: stays Tier 0
        ctx.launch_kernel(
            &func,
            [2, 1, 1],
            [64, 1, 1],
            0,
            None,
            &[&arg_a, &arg_b, &arg_c, &arg_n],
        )
        .unwrap();
        assert_eq!(ctx.active_kernel_handle(&func), tier0_handle);
        assert_eq!(
            ctx.active_kernel_tier(&func),
            amda_compiler::CompileTier::Tier0Fast
        );

        // Launch 2: reaches threshold=2 and promotes to live Tier 1 code object & handle
        ctx.launch_kernel(
            &func,
            [2, 1, 1],
            [64, 1, 1],
            0,
            None,
            &[&arg_a, &arg_b, &arg_c, &arg_n],
        )
        .unwrap();
        let tier1_handle = ctx.active_kernel_handle(&func);
        assert_ne!(tier1_handle, tier0_handle);
        assert_eq!(
            ctx.active_kernel_tier(&func),
            amda_compiler::CompileTier::Tier1Optimizing
        );

        // Unload the original Tier 0 code object on MockBackend to prove Launch 3 dispatches
        // the newly loaded Tier 1 KernelHandle rather than the stale Tier 0 handle.
        mock.unload_code_object(module.code_object).unwrap();

        let ha2: Vec<f32> = (0..n).map(|i| (i as f32) * 7.5 - 3.0).collect();
        let hb2: Vec<f32> = (0..n).map(|i| (i as f32) * -1.5 + 10.0).collect();
        ctx.copy_htod(
            da,
            &ha2.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            db,
            &hb2.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        // Launch 3: dispatches Tier 1 promoted handle and produces exact output
        ctx.launch_kernel(
            &func,
            [2, 1, 1],
            [64, 1, 1],
            0,
            None,
            &[&arg_a, &arg_b, &arg_c, &arg_n],
        )
        .unwrap();

        let mut out_bytes = vec![0u8; bytes];
        ctx.copy_dtoh(&mut out_bytes, dc).unwrap();
        for (i, chunk) in out_bytes.chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes(chunk.try_into().unwrap());
            let exp = ha2[i] + hb2[i];
            assert!((got - exp).abs() < 1e-5, "idx {i}: got {got}, expected {exp}");
        }
        assert_eq!(ctx.tier_stats().hot_promotions, 1);
        assert_eq!(ctx.tier_stats().total_launches, 3);

        ctx.free(da).unwrap();
        ctx.free(db).unwrap();
        ctx.free(dc).unwrap();
    }

    #[test]
    fn trace_flag_parsing() {
        assert!(parse_trace_flag("1"));
        assert!(parse_trace_flag("true"));
        assert!(parse_trace_flag(" TRUE "));
        assert!(!parse_trace_flag("0"));
        assert!(!parse_trace_flag("false"));
        assert!(!parse_trace_flag(""));
    }

    const RELU_SCALE_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry relu_scale(
            .param .u64 inp,
            .param .u64 out,
            .param .f32 scale,
            .param .u32 n
        ) {
            .reg .pred %p<2>;
            .reg .f32 %f<5>;
            .reg .b32 %r<6>;
            .reg .b64 %rd<8>;
            ld.param.u64 %rd1, [inp];
            ld.param.u64 %rd2, [out];
            ld.param.f32 %f1, [scale];
            ld.param.u32 %r1, [n];
            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ntid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.s32 %r5, %r2, %r3, %r4;
            setp.ge.s32 %p1, %r5, %r1;
            @%p1 bra $L_EXIT;
            cvta.to.global.u64 %rd3, %rd1;
            cvta.to.global.u64 %rd4, %rd2;
            mul.wide.s32 %rd5, %r5, 4;
            add.s64 %rd6, %rd3, %rd5;
            ld.global.f32 %f2, [%rd6];
            max.f32 %f3, %f2, 0f00000000;
            mul.f32 %f4, %f3, %f1;
            add.s64 %rd7, %rd4, %rd5;
            st.global.f32 [%rd7], %f4;
        $L_EXIT:
            ret;
        }
    "#;

    #[test]
    fn graph_fuses_three_stage_elementwise_chain_into_one_dispatch_bit_exact() {
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 300u32;
        let bytes = (n as usize) * 4;
        let bufs: Vec<u64> = (0..6).map(|_| ctx.alloc(bytes).unwrap()).collect();
        let (d_a, d_b, d_t1, d_t2, d_out_u, d_out_f) =
            (bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5]);
        let ha: Vec<u8> = (0..n).flat_map(|i| ((i as f32) - 150.0).to_le_bytes()).collect();
        let hb: Vec<u8> = (0..n).flat_map(|i| (((i % 13) as f32) * 0.75 - 3.0).to_le_bytes()).collect();
        ctx.copy_htod(d_a, &ha).unwrap();
        ctx.copy_htod(d_b, &hb).unwrap();

        let (s1, s2) = (1.5f32.to_le_bytes(), 0.25f32.to_le_bytes());
        let n_b = n.to_le_bytes();
        let build = |out: u64| {
            let mut g = ExecutionGraph::new();
            let ka0 = pack_kernargs(
                &fn_vadd.metadata,
                &[&d_a.to_le_bytes(), &d_b.to_le_bytes(), &d_t1.to_le_bytes(), &n_b],
            )
            .unwrap();
            let ka1 = pack_kernargs(
                &fn_relu.metadata,
                &[&d_t1.to_le_bytes(), &d_t2.to_le_bytes(), &s1, &n_b],
            )
            .unwrap();
            let ka2 = pack_kernargs(
                &fn_relu.metadata,
                &[&d_t2.to_le_bytes(), &out.to_le_bytes(), &s2, &n_b],
            )
            .unwrap();
            let k0 = g.add_kernel_node(&fn_vadd, [3, 1, 1], [128, 1, 1], 0, ka0, &[]).unwrap();
            let k1 = g.add_kernel_node(&fn_relu, [3, 1, 1], [128, 1, 1], 0, ka1, &[k0]).unwrap();
            g.add_kernel_node(&fn_relu, [3, 1, 1], [128, 1, 1], 0, ka2, &[k1]).unwrap();
            g
        };

        let exec_u = ctx.instantiate_graph_with_fusion(&build(d_out_u), false).unwrap();
        assert_eq!(exec_u.step_count(), 3);
        ctx.launch_graph(&exec_u, None).unwrap();
        ctx.synchronize().unwrap();

        let exec_f = ctx.instantiate_graph_with_fusion(&build(d_out_f), true).unwrap();
        assert_eq!(exec_f.step_count(), 1, "A -> B -> C must collapse into one fused kernel");
        assert_eq!(exec_f.fused_pairs(), 2);
        let k_before = mock.stats().kernels_dispatched;
        ctx.launch_graph(&exec_f, None).unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(mock.stats().kernels_dispatched - k_before, 1);

        let mut raw_u = vec![0u8; bytes];
        let mut raw_f = vec![0u8; bytes];
        ctx.copy_dtoh(&mut raw_u, d_out_u).unwrap();
        ctx.copy_dtoh(&mut raw_f, d_out_f).unwrap();
        assert_eq!(raw_u, raw_f);
        // Spot-check the math: relu(relu(a + b) * 1.5) * 0.25.
        for i in [0usize, 151, 299] {
            let a = i as f32 - 150.0;
            let b = ((i % 13) as f32) * 0.75 - 3.0;
            let want = ((a + b).max(0.0) * 1.5).max(0.0) * 0.25;
            let got = f32::from_le_bytes(raw_f[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(got, want);
        }
        for b in bufs {
            ctx.free(b).unwrap();
        }
    }

    #[test]
    fn graph_auto_fusion_merges_pipeline_bit_exact() {
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 300u32;
        let bytes = (n as usize) * 4;
        let d_a = ctx.alloc(bytes).unwrap();
        let d_b = ctx.alloc(bytes).unwrap();
        let d_tmp = ctx.alloc(bytes).unwrap();
        let d_out_unfused = ctx.alloc(bytes).unwrap();
        let d_out_fused = ctx.alloc(bytes).unwrap();

        let ha: Vec<f32> = (0..n).map(|i| (i as f32) - 100.0).collect();
        let hb: Vec<f32> = (0..n).map(|i| ((i % 17) as f32) * 0.5 - 4.0).collect();
        ctx.copy_htod(
            d_a,
            &ha.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            d_b,
            &hb.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        let scale = 1.75f32;
        let arg_a = d_a.to_le_bytes();
        let arg_b = d_b.to_le_bytes();
        let arg_tmp = d_tmp.to_le_bytes();
        let arg_out_u = d_out_unfused.to_le_bytes();
        let arg_out_f = d_out_fused.to_le_bytes();
        let arg_scale = scale.to_le_bytes();
        let arg_n = n.to_le_bytes();

        let ka_prod =
            pack_kernargs(&fn_vadd.metadata, &[&arg_a, &arg_b, &arg_tmp, &arg_n]).unwrap();
        let ka_cons_u =
            pack_kernargs(&fn_relu.metadata, &[&arg_tmp, &arg_out_u, &arg_scale, &arg_n])
                .unwrap();
        let ka_cons_f =
            pack_kernargs(&fn_relu.metadata, &[&arg_tmp, &arg_out_f, &arg_scale, &arg_n])
                .unwrap();

        let mut graph_u = ExecutionGraph::new();
        let n0 = graph_u
            .add_kernel_node(&fn_vadd, [3, 1, 1], [128, 1, 1], 0, ka_prod.clone(), &[])
            .unwrap();
        graph_u
            .add_kernel_node(&fn_relu, [3, 1, 1], [128, 1, 1], 0, ka_cons_u, &[n0])
            .unwrap();
        let exec_u = ctx.instantiate_graph_with_fusion(&graph_u, false).unwrap();
        assert_eq!(exec_u.step_count(), 2);
        assert_eq!(exec_u.fused_pairs(), 0);

        let k_before_u = mock.stats().kernels_dispatched;
        ctx.launch_graph(&exec_u, None).unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(mock.stats().kernels_dispatched - k_before_u, 2);

        let mut graph_f = ExecutionGraph::new();
        let m0 = graph_f
            .add_kernel_node(&fn_vadd, [3, 1, 1], [128, 1, 1], 0, ka_prod, &[])
            .unwrap();
        graph_f
            .add_kernel_node(&fn_relu, [3, 1, 1], [128, 1, 1], 0, ka_cons_f, &[m0])
            .unwrap();
        let exec_f = ctx.instantiate_graph_with_fusion(&graph_f, true).unwrap();
        assert_eq!(exec_f.step_count(), 1);
        assert_eq!(exec_f.fused_pairs(), 1);

        let k_before_f = mock.stats().kernels_dispatched;
        ctx.launch_graph(&exec_f, None).unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(mock.stats().kernels_dispatched - k_before_f, 1);

        let mut raw_u = vec![0u8; bytes];
        let mut raw_f = vec![0u8; bytes];
        ctx.copy_dtoh(&mut raw_u, d_out_unfused).unwrap();
        ctx.copy_dtoh(&mut raw_f, d_out_fused).unwrap();
        assert_eq!(raw_u, raw_f);

        ctx.free(d_a).unwrap();
        ctx.free(d_b).unwrap();
        ctx.free(d_tmp).unwrap();
        ctx.free(d_out_unfused).unwrap();
        ctx.free(d_out_fused).unwrap();
        ctx.unload_module(mod_vadd).unwrap();
        ctx.unload_module(mod_relu).unwrap();
    }

    #[test]
    fn graph_replay_synchronizes_pending_aql_before_host_copies_and_memset() {
        use amda_hal::{
            decode_aql_header, AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError,
            KernelHandle, QueueId, SignalId,
        };
        use std::sync::Mutex;

        /// Wrapper backend that defers `KernelDispatch` AQL packets until a `BarrierAnd` packet
        /// (from `stream.synchronize`) flushes the queue, modeling `/dev/kfd`'s asynchronous CP ring.
        struct DeferredQueueBackend {
            inner: Arc<MockBackend>,
            deferred: Mutex<Vec<(QueueId, [u8; 64])>>,
        }

        impl DeviceBackend for DeferredQueueBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(device, size, align)
            }
            fn free_vram(&self, device: usize, ptr: u64) -> Result<(), HalError> {
                self.inner.free_vram(device, ptr)
            }
            fn copy_htod(&self, device: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(device, dst, src)
            }
            fn copy_dtoh(&self, device: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(device, dst, src)
            }
            fn copy_dtod(&self, device: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(device, dst, src, len)
            }
            fn create_queue(&self, device: usize, ring_size: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(device, ring_size)
            }
            fn destroy_queue(&self, queue: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(queue)
            }
            fn create_signal(&self, initial_value: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(initial_value)
            }
            fn destroy_signal(&self, signal: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(signal)
            }
            fn signal_store(&self, signal: SignalId, value: i64) -> Result<(), HalError> {
                self.inner.signal_store(signal, value)
            }
            fn signal_load(&self, signal: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(signal)
            }
            fn signal_wait(&self, signal: SignalId, expected: i64) -> Result<(), HalError> {
                self.inner.signal_wait(signal, expected)
            }
            fn load_code_object(&self, device: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                self.inner.load_code_object(device, hsaco)
            }
            fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
                self.inner.unload_code_object(obj)
            }
            fn get_kernel(
                &self,
                obj: CodeObjectId,
                name: &str,
            ) -> Result<(KernelHandle, amda_elf::KernelMetadata), HalError> {
                self.inner.get_kernel(obj, name)
            }
            fn submit_aql_packet(&self, queue: QueueId, packet: &[u8; 64]) -> Result<(), HalError> {
                let (pkt_type, _, _, _) =
                    decode_aql_header(u16::from_le_bytes([packet[0], packet[1]]));
                if pkt_type == AqlPacketType::KernelDispatch as u8 {
                    let pkt = amda_hal::KernelDispatchPacket::from_bytes(packet);
                    if pkt.completion_signal == 0 {
                        // Graph AQL packets have completion_signal == 0: hold in flight until barrier!
                        self.deferred
                            .lock()
                            .expect("deferred lock")
                            .push((queue, *packet));
                        return Ok(());
                    }
                }
                let pending: Vec<(QueueId, [u8; 64])> = std::mem::take(
                    &mut *self.deferred.lock().expect("deferred lock"),
                );
                for (q, p) in pending {
                    self.inner.submit_aql_packet(q, &p)?;
                }
                self.inner.submit_aql_packet(queue, packet)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100));
        let deferred = Arc::new(DeferredQueueBackend {
            inner: Arc::clone(&mock),
            deferred: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(deferred as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let d_a = ctx.alloc(bytes).unwrap();
        let d_b = ctx.alloc(bytes).unwrap();
        let d_mid1 = ctx.alloc(bytes).unwrap();
        let d_mid2 = ctx.alloc(bytes).unwrap();
        let d_out = ctx.alloc(bytes).unwrap();

        let hb: Vec<f32> = (0..n).map(|i| (i as f32) + 2.5).collect();
        let hb_bytes: Vec<u8> = hb.iter().flat_map(|v| v.to_le_bytes()).collect();
        // Pre-poison d_a with non-zero bytes so MemsetD8(0) -> Kernel must clear d_a first.
        ctx.copy_htod(d_a, &vec![0xFFu8; bytes]).unwrap();

        let scale = 2.0f32;
        let arg_a = d_a.to_le_bytes();
        let arg_b = d_b.to_le_bytes();
        let arg_mid1 = d_mid1.to_le_bytes();
        let arg_mid2 = d_mid2.to_le_bytes();
        let arg_out = d_out.to_le_bytes();
        let arg_scale = scale.to_le_bytes();
        let arg_n = n.to_le_bytes();

        let ka_vadd =
            pack_kernargs(&fn_vadd.metadata, &[&arg_a, &arg_b, &arg_mid1, &arg_n]).unwrap();
        let ka_relu =
            pack_kernargs(&fn_relu.metadata, &[&arg_mid2, &arg_out, &arg_scale, &arg_n]).unwrap();

        let mut host_readback = vec![0u8; bytes];

        // Graph: MemsetD8(d_a = 0) -> MemcpyHtoD(d_b = hb) -> Kernel(vadd -> d_mid1)
        //        -> MemcpyDtoD(d_mid2 <- d_mid1) -> Kernel(relu -> d_out) -> MemcpyDtoH(host <- d_out)
        let mut graph = ExecutionGraph::new();
        let s0 = graph.add_memset_d8_node(d_a, 0, bytes, &[]).unwrap();
        let s1 = graph.add_memcpy_htod_node(d_b, hb_bytes, &[s0]).unwrap();
        let s2 = graph
            .add_kernel_node(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_vadd, &[s1])
            .unwrap();
        let s3 = graph
            .add_memcpy_dtod_node(d_mid2, d_mid1, bytes, &[s2])
            .unwrap();
        let s4 = graph
            .add_kernel_node(&fn_relu, [1, 1, 1], [64, 1, 1], 0, ka_relu, &[s3])
            .unwrap();
        graph
            .add_memcpy_dtoh_node(host_readback.as_mut_ptr() as usize, d_out, bytes, &[s4])
            .unwrap();

        let exec = ctx.instantiate_graph(&graph).unwrap();
        let barriers_before = mock.stats().barriers_processed;
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        // At least 2 barriers synchronized in-flight kernels before MemcpyDtoD and MemcpyDtoH (+ final sync).
        assert!(mock.stats().barriers_processed - barriers_before >= 2);

        for (i, chunk) in host_readback.chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes(chunk.try_into().unwrap());
            let exp = (0.0f32 + hb[i]).max(0.0) * scale;
            assert!((got - exp).abs() < 1e-5, "idx {i}: got {got}, expected {exp}");
        }

        ctx.free(d_a).unwrap();
        ctx.free(d_b).unwrap();
        ctx.free(d_mid1).unwrap();
        ctx.free(d_mid2).unwrap();
        ctx.free(d_out).unwrap();
        ctx.unload_module(mod_vadd).unwrap();
        ctx.unload_module(mod_relu).unwrap();
    }

    #[test]
    fn event_elapsed_prefers_hardware_signal_timestamps_and_checks_readiness() {
        use amda_hal::{
            CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelHandle, QueueId, SignalId,
        };
        use std::collections::HashMap;
        use std::sync::Mutex;

        struct TimestampMockBackend {
            inner: MockBackend,
            timestamps: Mutex<HashMap<SignalId, (u64, u64)>>,
        }

        impl DeviceBackend for TimestampMockBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, s, a)
            }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, p)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, r: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, r)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(init)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> {
                self.inner.signal_wait(s, exp)
            }
            fn signal_timestamps_ns(&self, s: SignalId) -> Result<Option<(u64, u64)>, HalError> {
                Ok(self.timestamps.lock().unwrap().get(&s).copied())
            }
            fn load_code_object(&self, d: usize, h: &[u8]) -> Result<CodeObjectId, HalError> {
                self.inner.load_code_object(d, h)
            }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> {
                self.inner.unload_code_object(o)
            }
            fn get_kernel(
                &self,
                o: CodeObjectId,
                n: &str,
            ) -> Result<(KernelHandle, amda_elf::KernelMetadata), HalError> {
                self.inner.get_kernel(o, n)
            }
            fn submit_aql_packet(&self, q: QueueId, p: &[u8; 64]) -> Result<(), HalError> {
                self.inner.submit_aql_packet(q, p)
            }
        }

        let ts_backend = Arc::new(TimestampMockBackend {
            inner: MockBackend::with_isa(IsaTarget::Gfx1100),
            timestamps: Mutex::new(HashMap::new()),
        });
        let rt = Runtime::with_backend(Arc::clone(&ts_backend) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let ev_start = ctx.create_event(0).unwrap();
        let ev_end = ctx.create_event(0).unwrap();
        assert_eq!(ev_start.current_signal_id(), None);
        ctx.record_event(&ev_start, None).unwrap();
        ctx.record_event(&ev_end, None).unwrap();

        let start_sig = ev_start.current_signal_id().unwrap();
        let end_sig = ev_end.current_signal_id().unwrap();

        // Simulate in-flight end event -> must return NotReady
        ts_backend.signal_store(end_sig, 1).unwrap();
        assert_eq!(
            ctx.event_elapsed_ms(&ev_start, &ev_end),
            Err(RuntimeError::NotReady)
        );

        // Mark completed and inject exact hardware timestamps including end_t0 == 0 and signed delta
        ts_backend.signal_store(end_sig, 0).unwrap();
        ts_backend
            .timestamps
            .lock()
            .unwrap()
            .insert(start_sig, (0, 0));
        ts_backend
            .timestamps
            .lock()
            .unwrap()
            .insert(end_sig, (5_000_000, 12_500_000));

        let ms = ctx.event_elapsed_ms(&ev_start, &ev_end).unwrap();
        assert!((ms - 12.5).abs() < 1e-4, "expected 12.5 ms, got {ms}");
        let rev_ms = ctx.event_elapsed_ms(&ev_end, &ev_start).unwrap();
        assert!((rev_ms + 12.5).abs() < 1e-4, "expected -12.5 ms, got {rev_ms}");

        // Re-recording an in-flight event retires old_sig and allocates a fresh signal
        ts_backend.signal_store(end_sig, 1).unwrap();
        ctx.record_event(&ev_end, None).unwrap();
        let new_end_sig = ev_end.current_signal_id().unwrap();
        assert_ne!(new_end_sig, end_sig);
        assert_eq!(ts_backend.signal_load(end_sig).unwrap(), 1);
        ts_backend.signal_store(end_sig, 0).unwrap();

        let ev_notime = ctx.create_event(CU_EVENT_DISABLE_TIMING).unwrap();
        ctx.record_event(&ev_notime, None).unwrap();
        assert!(matches!(
            ctx.event_elapsed_ms(&ev_start, &ev_notime),
            Err(RuntimeError::InvalidHandle(_))
        ));
        ctx.destroy_event(ev_notime).unwrap();

        ctx.destroy_event(ev_start).unwrap();
        ctx.destroy_event(ev_end).unwrap();
    }

    #[test]
    fn dirty_queues_stay_async_across_launches_and_flush_on_host_ops_and_fusion_guards() {
        use amda_hal::{
            decode_aql_header, AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError,
            KernelHandle, QueueId, SignalId,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        struct CountingDeferredBackend {
            inner: Arc<MockBackend>,
            deferred: Mutex<Vec<(QueueId, [u8; 64])>>,
            signals_created: AtomicUsize,
            fail_next_wait: Mutex<bool>,
        }

        impl DeviceBackend for CountingDeferredBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, s, a)
            }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, p)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, r: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, r)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> {
                self.signals_created.fetch_add(1, Ordering::Relaxed);
                self.inner.create_signal(init)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> {
                let mut fail = self.fail_next_wait.lock().unwrap();
                if *fail {
                    *fail = false;
                    return Err(HalError::ExecutionError("simulated wait timeout".to_owned()));
                }
                drop(fail);
                self.inner.signal_wait(s, exp)
            }
            fn load_code_object(&self, d: usize, h: &[u8]) -> Result<CodeObjectId, HalError> {
                self.inner.load_code_object(d, h)
            }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> {
                self.inner.unload_code_object(o)
            }
            fn get_kernel(
                &self,
                o: CodeObjectId,
                n: &str,
            ) -> Result<(KernelHandle, amda_elf::KernelMetadata), HalError> {
                self.inner.get_kernel(o, n)
            }
            fn submit_aql_packet(&self, queue: QueueId, packet: &[u8; 64]) -> Result<(), HalError> {
                let (pkt_type, _, _, _) =
                    decode_aql_header(u16::from_le_bytes([packet[0], packet[1]]));
                if pkt_type == AqlPacketType::KernelDispatch as u8 {
                    let pkt = amda_hal::KernelDispatchPacket::from_bytes(packet);
                    if pkt.completion_signal == 0 {
                        self.deferred.lock().unwrap().push((queue, *packet));
                        return Ok(());
                    }
                }
                let pending: Vec<(QueueId, [u8; 64])> =
                    std::mem::take(&mut *self.deferred.lock().unwrap());
                for (q, p) in pending {
                    self.inner.submit_aql_packet(q, &p)?;
                }
                self.inner.submit_aql_packet(queue, packet)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100));
        let backend = Arc::new(CountingDeferredBackend {
            inner: Arc::clone(&mock),
            deferred: Mutex::new(Vec::new()),
            signals_created: AtomicUsize::new(0),
            fail_next_wait: Mutex::new(false),
        });
        let rt = Runtime::with_backend(Arc::clone(&backend) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_promote_threshold(2);
        // This section exercises the blocking launch path's signal pooling and quarantine logic.
        ctx.set_sync_launch(true);

        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let d_a = ctx.alloc(bytes).unwrap();
        let d_b = ctx.alloc(bytes).unwrap();
        let d_tmp = ctx.alloc(bytes).unwrap();
        let d_out = ctx.alloc(bytes).unwrap();

        let ha: Vec<f32> = (0..n).map(|i| i as f32 + 1.0).collect();
        let hb: Vec<f32> = (0..n).map(|i| i as f32 * 2.0).collect();
        ctx.copy_htod(
            d_a,
            &ha.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            d_b,
            &hb.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        let arg_a = d_a.to_le_bytes();
        let arg_b = d_b.to_le_bytes();
        let arg_tmp = d_tmp.to_le_bytes();
        let arg_out = d_out.to_le_bytes();
        let scale = 1.5f32;
        let arg_scale = scale.to_le_bytes();
        let arg_n = n.to_le_bytes();

        // Signal pooling across repeated launches + Tier 1 promotion
        ctx.launch_kernel(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, None, &[&arg_a, &arg_b, &arg_tmp, &arg_n])
            .unwrap();
        let sigs_after_first = backend.signals_created.load(Ordering::Relaxed);
        ctx.launch_kernel(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, None, &[&arg_a, &arg_b, &arg_tmp, &arg_n])
            .unwrap();
        assert_eq!(backend.signals_created.load(Ordering::Relaxed), sigs_after_first);
        assert_eq!(ctx.pooled_signal_count(), 1);
        assert_eq!(
            ctx.active_kernel_tier(&fn_vadd),
            amda_compiler::CompileTier::Tier1Optimizing
        );

        // Quarantining signal & kernarg_ptr on signal_wait error
        let active_before_err = ctx.memory_stats().active_allocations;
        *backend.fail_next_wait.lock().unwrap() = true;
        assert!(ctx
            .launch_kernel(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, None, &[&arg_a, &arg_b, &arg_tmp, &arg_n])
            .is_err());
        assert_eq!(ctx.pooled_signal_count(), 0);
        assert_eq!(ctx.memory_stats().active_allocations, active_before_err + 1);

        // Graph fusion guard: interior slice `d_tmp + 16` in MemcpyDtoH must block fusion AND not bump TierStats!
        let stats_before_graph = ctx.tier_stats();
        let ka_prod = pack_kernargs(&fn_vadd.metadata, &[&arg_a, &arg_b, &arg_tmp, &arg_n]).unwrap();
        let ka_cons = pack_kernargs(&fn_relu.metadata, &[&arg_tmp, &arg_out, &arg_scale, &arg_n]).unwrap();
        let mut slice_readback = [0u8; 16];
        let mut g_interior = ExecutionGraph::new();
        let n0 = g_interior
            .add_kernel_node(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_prod.clone(), &[])
            .unwrap();
        let n1 = g_interior
            .add_kernel_node(&fn_relu, [1, 1, 1], [64, 1, 1], 0, ka_cons.clone(), &[n0])
            .unwrap();
        g_interior
            .add_memcpy_dtoh_node(slice_readback.as_mut_ptr() as usize, d_tmp + 16, 16, &[n1])
            .unwrap();
        let exec_interior = ctx.instantiate_graph_with_fusion(&g_interior, true).unwrap();
        assert_eq!(exec_interior.fused_pairs(), 0);
        assert_eq!(ctx.tier_stats(), stats_before_graph);

        // Conflicting incoming edge `(0, 2)` on pair `(1, 2)` must also block fusion
        let mut g_edge = ExecutionGraph::new();
        let e0 = g_edge.add_barrier_node(&[]).unwrap();
        let e1 = g_edge
            .add_kernel_node(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_prod, &[e0])
            .unwrap();
        g_edge
            .add_kernel_node(&fn_relu, [1, 1, 1], [64, 1, 1], 0, ka_cons, &[e0, e1])
            .unwrap();
        let exec_edge = ctx.instantiate_graph_with_fusion(&g_edge, true).unwrap();
        assert_eq!(exec_edge.fused_pairs(), 0);

        // Pure-GPU graph using promoted fn_vadd stays async across back-to-back launches, then flushes before copy_dtoh!
        mock.unload_code_object(mod_vadd.code_object).unwrap();
        let mut g_async = ExecutionGraph::new();
        let raw_args = vec![
            arg_a.to_vec(),
            arg_b.to_vec(),
            arg_out.to_vec(),
            arg_n.to_vec(),
        ];
        let ka_out = pack_kernargs(&fn_vadd.metadata, &[&arg_a, &arg_b, &arg_out, &arg_n]).unwrap();
        g_async
            .add_kernel_node_with_args(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_out, raw_args, &[])
            .unwrap();
        let exec_async = ctx.instantiate_graph_with_fusion(&g_async, false).unwrap();

        let barriers_before = mock.stats().barriers_processed;
        ctx.launch_graph(&exec_async, None).unwrap();
        ctx.launch_graph(&exec_async, None).unwrap();
        assert_eq!(ctx.dirty_queue_count(), 1);
        // Zero barriers emitted during back-to-back async launches!
        assert_eq!(mock.stats().barriers_processed, barriers_before);
        assert_eq!(backend.deferred.lock().unwrap().len(), 2);

        // Host copy_dtoh automatically flushes dirty_queues before reading d_out!
        let mut host_out = vec![0u8; bytes];
        ctx.copy_dtoh(&mut host_out, d_out).unwrap();
        assert_eq!(ctx.dirty_queue_count(), 0);
        assert_eq!(backend.deferred.lock().unwrap().len(), 0);
        for (i, chunk) in host_out.chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes(chunk.try_into().unwrap());
            assert!((got - (ha[i] + hb[i])).abs() < 1e-5);
        }

        // VMM safety checks on Context::free and huge vmm_address_reserve
        let va = ctx.vmm_address_reserve(VMM_GRANULARITY, 0).unwrap();
        assert!(matches!(ctx.free(va), Err(RuntimeError::InvalidArgument(_))));
        let too_huge = (ctx.device_info().vram_bytes as usize) + VMM_GRANULARITY;
        assert!(matches!(
            ctx.vmm_address_reserve(too_huge, 0),
            Err(RuntimeError::Hal(HalError::OutOfMemory(_)))
        ));
        ctx.vmm_address_free(va, VMM_GRANULARITY).unwrap();

        ctx.free(d_a).unwrap();
        ctx.free(d_b).unwrap();
        ctx.free(d_tmp).unwrap();
        ctx.free(d_out).unwrap();
        ctx.unload_module(mod_relu).unwrap();
    }

    #[test]
    fn static_activation_aliasing_packs_three_kernel_stages_into_shared_vram_bit_exact() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100)));
        let ctx = rt.create_context(0).unwrap();

        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 256u32;
        let bytes = (n as usize) * 4; // 1024 bytes (256-byte aligned)

        let d_in0 = ctx.alloc(bytes).unwrap();
        let d_in1 = ctx.alloc(bytes).unwrap();
        let d_mid = ctx.alloc(bytes).unwrap();
        let d_out_aliased = ctx.alloc(bytes).unwrap();
        let d_out_ref = ctx.alloc(bytes).unwrap();

        let h_in0: Vec<f32> = (0..n).map(|i| (i as f32) * 1.25 - 60.0).collect();
        let h_in1: Vec<f32> = (0..n).map(|i| ((i % 19) as f32) * 2.5 - 15.0).collect();
        ctx.copy_htod(
            d_in0,
            &h_in0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            d_in1,
            &h_in1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        // Reference execution with two distinct physical intermediate buffers
        let ref_buf_a = ctx.alloc(bytes).unwrap();
        let ref_buf_b = ctx.alloc(bytes).unwrap();
        let scale0 = 1.5f32;
        let scale1 = 0.75f32;
        let arg_n = n.to_le_bytes();
        let arg_s0 = scale0.to_le_bytes();
        let arg_s1 = scale1.to_le_bytes();

        // Reference pipeline:
        // Step 0 (Kernel stage 1): buf_a = d_in0 + d_in1
        // Step 1 (Kernel stage 2): d_mid = relu(buf_a) * scale0  [buf_a dies at step 1]
        // Step 2 (MemcpyDtoD):     buf_b = d_mid                 [buf_b born at step 2]
        // Step 3 (Kernel stage 3): d_out = (buf_b + d_in1)       [buf_b dies at step 3]
        ctx.launch_kernel(
            &fn_vadd,
            [2, 1, 1],
            [128, 1, 1],
            0,
            None,
            &[
                &d_in0.to_le_bytes(),
                &d_in1.to_le_bytes(),
                &ref_buf_a.to_le_bytes(),
                &arg_n,
            ],
        )
        .unwrap();
        ctx.launch_kernel(
            &fn_relu,
            [4, 1, 1],
            [64, 1, 1],
            0,
            None,
            &[
                &ref_buf_a.to_le_bytes(),
                &d_mid.to_le_bytes(),
                &arg_s0,
                &arg_n,
            ],
        )
        .unwrap();
        ctx.copy_dtod(ref_buf_b, d_mid, bytes).unwrap();
        ctx.launch_kernel(
            &fn_vadd,
            [2, 1, 1],
            [128, 1, 1],
            0,
            None,
            &[
                &ref_buf_b.to_le_bytes(),
                &d_in1.to_le_bytes(),
                &d_out_ref.to_le_bytes(),
                &arg_n,
            ],
        )
        .unwrap();
        ctx.free(ref_buf_a).unwrap();
        ctx.free(ref_buf_b).unwrap();
        ctx.memset_d8(d_mid, 0, bytes).unwrap();

        // Build ExecutionGraph with 2 non-overlapping transient buffers:
        // `buf_a` live in steps 0..=1, `buf_b` live in steps 2..=3!
        let mut graph = ExecutionGraph::new();
        let logical_buf_a: u64 = 0x0000_7B00_0001_0000;
        let logical_buf_b: u64 = 0x0000_7B00_0002_0000;
        graph.add_transient_alloc(logical_buf_a, bytes).unwrap();
        graph.add_transient_alloc(logical_buf_b, bytes).unwrap();

        let ka_s0 = pack_kernargs(
            &fn_vadd.metadata,
            &[
                &d_in0.to_le_bytes(),
                &d_in1.to_le_bytes(),
                &logical_buf_a.to_le_bytes(),
                &arg_n,
            ],
        )
        .unwrap();
        let ka_s1 = pack_kernargs(
            &fn_relu.metadata,
            &[
                &logical_buf_a.to_le_bytes(),
                &d_mid.to_le_bytes(),
                &arg_s0,
                &arg_n,
            ],
        )
        .unwrap();
        let ka_s3 = pack_kernargs(
            &fn_vadd.metadata,
            &[
                &logical_buf_b.to_le_bytes(),
                &d_in1.to_le_bytes(),
                &d_out_aliased.to_le_bytes(),
                &arg_n,
            ],
        )
        .unwrap();

        let s0 = graph
            .add_kernel_node(&fn_vadd, [2, 1, 1], [128, 1, 1], 0, ka_s0, &[])
            .unwrap();
        let s1 = graph
            .add_kernel_node(&fn_relu, [4, 1, 1], [64, 1, 1], 0, ka_s1, &[s0])
            .unwrap();
        let s2 = graph
            .add_memcpy_dtod_node(logical_buf_b, d_mid, bytes, &[s1])
            .unwrap();
        let _s3 = graph
            .add_kernel_node(&fn_vadd, [2, 1, 1], [128, 1, 1], 0, ka_s3, &[s2])
            .unwrap();

        // Also test scalar unused warning prevention: use scale1 in planner unit verification below
        let _ = arg_s1;

        let exec = ctx.instantiate_graph_with_fusion(&graph, false).unwrap();
        assert_eq!(exec.step_count(), 4);
        let stats = exec.alias_stats();
        assert_eq!(stats.transient_buffers, 2);
        assert_eq!(stats.aliased_buffers, 1);
        assert_eq!(stats.logical_bytes, 2 * bytes);
        assert_eq!(stats.physical_bytes, bytes);
        assert!(
            stats.saved_bytes >= bytes,
            "saved_bytes={} must be >= buf_b_size={}",
            stats.saved_bytes,
            bytes
        );
        assert!(exec.transient_pool_ptr().is_some());

        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();

        let mut out_aliased = vec![0u8; bytes];
        let mut out_ref = vec![0u8; bytes];
        ctx.copy_dtoh(&mut out_aliased, d_out_aliased).unwrap();
        ctx.copy_dtoh(&mut out_ref, d_out_ref).unwrap();
        assert_eq!(out_aliased, out_ref, "aliased graph output must be bit-exact");

        drop(exec);
        ctx.free(d_in0).unwrap();
        ctx.free(d_in1).unwrap();
        ctx.free(d_mid).unwrap();
        ctx.free(d_out_aliased).unwrap();
        ctx.free(d_out_ref).unwrap();
        ctx.unload_module(mod_vadd).unwrap();
        ctx.unload_module(mod_relu).unwrap();
    }

    #[test]
    fn planner_handles_heterogeneous_overlapping_intervals_interior_ptrs_and_disable_mode() {
        // buf_0: 2048B live [0, 1]
        // buf_1: 2048B live [0, 1] (co-live with buf_0 -> cannot alias with buf_0!)
        // buf_2: 4096B live [2, 3] (reuses BOTH buf_0 and buf_1 in a single 4096B physical block!)
        let intervals = [
            LivenessInterval {
                logical_ptr: 0x10000,
                size: 2048,
                span: Some((0, 1)),
            },
            LivenessInterval {
                logical_ptr: 0x20000,
                size: 2048,
                span: Some((0, 1)),
            },
            LivenessInterval {
                logical_ptr: 0x30000,
                size: 4096,
                span: Some((2, 3)),
            },
        ];

        let plan_on = plan_activation_aliasing(&intervals, true);
        assert_eq!(plan_on.stats.transient_buffers, 3);
        assert_eq!(plan_on.stats.aliased_buffers, 2);
        assert_eq!(plan_on.stats.logical_bytes, 8192);
        assert_eq!(plan_on.stats.physical_bytes, 4096);
        assert_eq!(plan_on.stats.saved_bytes, 4096);
        let off0 = plan_on.placements[0].physical_offset.unwrap();
        let off1 = plan_on.placements[1].physical_offset.unwrap();
        let off2 = plan_on.placements[2].physical_offset.unwrap();
        assert_eq!(off0 % ALIAS_ALIGNMENT, 0);
        assert_eq!(off1 % ALIAS_ALIGNMENT, 0);
        assert_eq!(off2, 0);
        // Co-live buf_0 and buf_1 must be disjoint!
        assert!(off0 + 2048 <= off1 || off1 + 2048 <= off0);

        let plan_off = plan_activation_aliasing(&intervals, false);
        assert_eq!(plan_off.stats.aliased_buffers, 0);
        assert_eq!(plan_off.stats.saved_bytes, 0);
        assert_eq!(plan_off.stats.physical_bytes, 8192);

        // End-to-end graph execution with interior transient offset (`buf + 128`) and Memset/Memcpy
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100)));
        let ctx = rt.create_context(0).unwrap();
        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();

        let n = 32u32;
        let half_bytes = (n as usize) * 4; // 128 bytes
        let full_bytes = half_bytes * 2; // 256 bytes
        let mut graph = ExecutionGraph::new();
        let t_buf = graph.alloc_transient(full_bytes).unwrap();
        let mut h_out = vec![0u8; half_bytes];

        let s0 = graph.add_memset_d8_node(t_buf, 0, full_bytes, &[]).unwrap();
        let ones: Vec<u8> = (0..n).flat_map(|i| ((i as f32) + 1.0).to_le_bytes()).collect();
        let twos: Vec<u8> = (0..n).flat_map(|i| ((i as f32) * 2.0).to_le_bytes()).collect();
        let s1 = graph.add_memcpy_htod_node(t_buf, ones, &[s0]).unwrap();
        let s2 = graph
            .add_memcpy_htod_node(t_buf + (half_bytes as u64), twos, &[s1])
            .unwrap();
        let d_res = graph.alloc_transient(half_bytes).unwrap();
        let ka = pack_kernargs(
            &fn_vadd.metadata,
            &[
                &t_buf.to_le_bytes(),
                &(t_buf + half_bytes as u64).to_le_bytes(),
                &d_res.to_le_bytes(),
                &n.to_le_bytes(),
            ],
        )
        .unwrap();
        let s3 = graph
            .add_kernel_node(&fn_vadd, [1, 1, 1], [32, 1, 1], 0, ka, &[s2])
            .unwrap();
        graph
            .add_memcpy_dtoh_node(h_out.as_mut_ptr() as usize, d_res, half_bytes, &[s3])
            .unwrap();

        let exec = ctx.instantiate_graph(&graph).unwrap();
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        for (i, chunk) in h_out.chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes(chunk.try_into().unwrap());
            let exp = ((i as f32) + 1.0) + ((i as f32) * 2.0);
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        ctx.unload_module(mod_vadd).unwrap();
    }

    #[test]
    fn lazy_multi_kernel_ptx_module_compiles_requested_kernel_only_and_unloads_cleanly() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)));
        let ctx = rt.create_context(0).unwrap();

        let mut ptx = String::from(".version 7.8\n.target sm_80\n.address_size 64\n");
        for idx in 0..10 {
            ptx.push_str(&format!(
                ".visible .entry scale_{idx}(.param .u64 p_out, .param .u32 p_val) {{\n\
                 \t.reg .u64 %rd<2>;\n\
                 \t.reg .u32 %r<3>;\n\
                 \tld.param.u64 %rd0, [p_out];\n\
                 \tld.param.u32 %r0, [p_val];\n\
                 \tadd.u32 %r1, %r0, {idx};\n\
                 \tst.global.u32 [%rd0], %r1;\n\
                 \tret;\n\
                 }}\n"
            ));
        }

        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        assert_eq!(module.code_object.0, 0);
        assert!(module.kernels.is_empty());

        let f7 = module.get_function("scale_7").unwrap();
        let d_out = ctx.alloc(4).unwrap();
        let val = 100u32;
        ctx.launch_kernel(
            &f7,
            [1, 1, 1],
            [1, 1, 1],
            0,
            None,
            &[&d_out.to_le_bytes(), &val.to_le_bytes()],
        )
        .unwrap();
        let mut out = [0u8; 4];
        ctx.copy_dtoh(&mut out, d_out).unwrap();
        assert_eq!(u32::from_le_bytes(out), 107);
        assert!(module.get_function("nonexistent_kernel").is_err());

        ctx.free(d_out).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn batched_single_doorbell_graph_and_gpu_memops_execute_bit_exact() {
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let d_a = ctx.alloc(bytes).unwrap();
        let d_b = ctx.alloc(bytes).unwrap();
        let d_tmp = ctx.alloc(bytes).unwrap();
        let d_cpy = ctx.alloc(bytes).unwrap();
        let d_out = ctx.alloc(bytes).unwrap();

        // Fill `d_a` = 1.0 (0x3F80_0000) via MemsetD32, `d_b` = 0 via MemsetD8, then:
        //   d_tmp = d_a + d_b (1.0)
        //   d_cpy <- d_tmp (16B-aligned GPU DtoD)
        //   d_out = d_cpy + d_a (2.0)
        //   d_out+4..bytes-4 also exercise 4B-aligned GPU DtoD.
        let mut graph = ExecutionGraph::new();
        graph.set_force_gpu_memops(true);
        let m0 = graph
            .add_memset_d32_node(d_a, 1.0f32.to_bits(), n as usize, &[])
            .unwrap();
        let m1 = graph.add_memset_d8_node(d_b, 0, bytes, &[m0]).unwrap();
        let ka1 = pack_kernargs(
            &func.metadata,
            &[
                &d_a.to_le_bytes(),
                &d_b.to_le_bytes(),
                &d_tmp.to_le_bytes(),
                &n.to_le_bytes(),
            ],
        )
        .unwrap();
        let k1 = graph
            .add_kernel_node(&func, [1, 1, 1], [64, 1, 1], 0, ka1, &[m1])
            .unwrap();
        let c1 = graph
            .add_memcpy_dtod_node(d_cpy, d_tmp, bytes, &[k1])
            .unwrap();
        // Exercise the 4B-aligned (`amda_dtod_u32`) path on an interior +4 offset of 8 bytes.
        let c2 = graph
            .add_memcpy_dtod_node(d_cpy + 4, d_tmp + 4, 8, &[c1])
            .unwrap();
        let ka2 = pack_kernargs(
            &func.metadata,
            &[
                &d_cpy.to_le_bytes(),
                &d_a.to_le_bytes(),
                &d_out.to_le_bytes(),
                &n.to_le_bytes(),
            ],
        )
        .unwrap();
        graph
            .add_kernel_node(&func, [1, 1, 1], [64, 1, 1], 0, ka2, &[c2])
            .unwrap();

        let exec = ctx.instantiate_graph_with_fusion(&graph, false).unwrap();
        assert_eq!(exec.step_count(), 6);

        let before = mock.stats();
        ctx.launch_graph(&exec, None).unwrap();
        let after_launch = mock.stats();
        // All 6 AQL packets (MemsetD32 + MemsetD8 + Kernel + DtoD_v4 + DtoD_u32 + Kernel)
        // coalesce into one AQL batch and ring the queue doorbell exactly once!
        assert_eq!(after_launch.doorbell_rings - before.doorbell_rings, 1);
        assert_eq!(after_launch.packets_processed - before.packets_processed, 6);

        let mut raw = vec![0u8; bytes];
        ctx.copy_dtoh(&mut raw, d_out).unwrap();
        for (idx, chunk) in raw.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            assert!((v - 2.0).abs() < 1e-6, "idx {idx}: got {v}");
        }

        ctx.free(d_a).unwrap();
        ctx.free(d_b).unwrap();
        ctx.free(d_tmp).unwrap();
        ctx.free(d_cpy).unwrap();
        ctx.free(d_out).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn gemm_epilogue_bias_relu_graph_fusion_eliminates_intermediate_buffer_and_matches_unfused() {
        const GEMM_PRODUCER_PTX: &str = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry amda_gemm_f32(
                .param .u64 A_ptr,
                .param .u64 B_ptr,
                .param .u64 C_ptr,
                .param .u32 m,
                .param .u32 n,
                .param .u32 k,
                .param .u32 lda,
                .param .u32 ldb,
                .param .u32 ldc,
                .param .u64 stride_a,
                .param .u64 stride_b,
                .param .u64 stride_c,
                .param .u32 trans_a,
                .param .u32 trans_b,
                .param .f32 alpha,
                .param .f32 beta
            ) {
                .reg .pred %p<4>;
                .reg .f32 %f<8>;
                .reg .b32 %r<20>;
                .reg .b64 %rd<20>;

                mov.u32 %r10, %ctaid.x;
                mov.u32 %r11, %ntid.x;
                mov.u32 %r12, %tid.x;
                mad.lo.u32 %r1, %r10, %r11, %r12;
                mov.u32 %r10, %ctaid.y;
                mov.u32 %r11, %ntid.y;
                mov.u32 %r12, %tid.y;
                mad.lo.u32 %r2, %r10, %r11, %r12;
                ld.param.u32 %r3, [m];
                ld.param.u32 %r4, [n];
                ld.param.u32 %r5, [k];
                setp.ge.u32 %p1, %r1, %r3;
                @%p1 bra $L_DONE;
                setp.ge.u32 %p1, %r2, %r4;
                @%p1 bra $L_DONE;

                ld.param.u64 %rd1, [A_ptr];
                ld.param.u64 %rd2, [B_ptr];
                ld.param.u64 %rd3, [C_ptr];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;
                ld.param.u32 %r6, [lda];
                ld.param.u32 %r7, [ldb];
                ld.param.u32 %r8, [ldc];
                ld.param.f32 %f1, [alpha];

                mov.f32 %f4, 0f00000000;
                mov.u32 %r9, 0;
            $L_LOOP:
                setp.ge.u32 %p2, %r9, %r5;
                @%p2 bra $L_ST;
                mul.wide.u32 %rd10, %r9, %r6;
                cvt.u64.u32 %rd11, %r1;
                add.u64 %rd10, %rd10, %rd11;
                shl.b64 %rd10, %rd10, 2;
                add.u64 %rd10, %rd1, %rd10;
                ld.global.f32 %f2, [%rd10];

                mul.wide.u32 %rd12, %r2, %r7;
                cvt.u64.u32 %rd13, %r9;
                add.u64 %rd12, %rd12, %rd13;
                shl.b64 %rd12, %rd12, 2;
                add.u64 %rd12, %rd2, %rd12;
                ld.global.f32 %f3, [%rd12];

                fma.rn.f32 %f4, %f2, %f3, %f4;
                add.u32 %r9, %r9, 1;
                bra $L_LOOP;
            $L_ST:
                mul.f32 %f4, %f4, %f1;
                mul.wide.u32 %rd14, %r2, %r8;
                cvt.u64.u32 %rd15, %r1;
                add.u64 %rd14, %rd14, %rd15;
                shl.b64 %rd14, %rd14, 2;
                add.u64 %rd14, %rd3, %rd14;
                st.global.f32 [%rd14], %f4;
            $L_DONE:
                ret;
            }
        "#;

        const BIAS_RELU_2D_PTX: &str = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry bias_relu_2d(
                .param .u64 in_ptr,
                .param .u64 bias_ptr,
                .param .u64 out_ptr,
                .param .u32 rows,
                .param .u32 cols
            ) {
                .reg .pred %p<3>;
                .reg .f32 %f<6>;
                .reg .b32 %r<16>;
                .reg .b64 %rd<16>;

                mov.u32 %r10, %ctaid.x;
                mov.u32 %r11, %ntid.x;
                mov.u32 %r12, %tid.x;
                mad.lo.u32 %r1, %r10, %r11, %r12;
                mov.u32 %r10, %ctaid.y;
                mov.u32 %r11, %ntid.y;
                mov.u32 %r12, %tid.y;
                mad.lo.u32 %r2, %r10, %r11, %r12;
                ld.param.u32 %r3, [rows];
                ld.param.u32 %r4, [cols];
                setp.ge.u32 %p1, %r1, %r3;
                @%p1 bra $L_END;
                setp.ge.u32 %p1, %r2, %r4;
                @%p1 bra $L_END;

                ld.param.u64 %rd1, [in_ptr];
                ld.param.u64 %rd2, [bias_ptr];
                ld.param.u64 %rd3, [out_ptr];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;

                mul.wide.u32 %rd4, %r2, %r3;
                cvt.u64.u32 %rd5, %r1;
                add.u64 %rd4, %rd4, %rd5;
                shl.b64 %rd4, %rd4, 2;

                add.u64 %rd6, %rd1, %rd4;
                ld.global.f32 %f1, [%rd6];

                shl.b64 %rd7, %rd5, 2;
                add.u64 %rd7, %rd2, %rd7;
                ld.global.f32 %f2, [%rd7];

                add.f32 %f3, %f1, %f2;
                max.f32 %f4, %f3, 0f00000000;

                add.u64 %rd8, %rd3, %rd4;
                st.global.f32 [%rd8], %f4;
            $L_END:
                ret;
            }
        "#;

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let mod_gemm = ctx.load_module(GEMM_PRODUCER_PTX.as_bytes()).unwrap();
        let fn_gemm = mod_gemm.get_function("amda_gemm_f32").unwrap();
        let mod_epi = ctx.load_module(BIAS_RELU_2D_PTX.as_bytes()).unwrap();
        let fn_epi = mod_epi.get_function("bias_relu_2d").unwrap();

        let m = 12u32;
        let n = 10u32;
        let k = 8u32;
        let a_bytes = (m * k * 4) as usize;
        let b_bytes = (k * n * 4) as usize;
        let c_bytes = (m * n * 4) as usize;
        let bias_bytes = (m * 4) as usize;

        let d_a = ctx.alloc(a_bytes).unwrap();
        let d_b = ctx.alloc(b_bytes).unwrap();
        let d_bias = ctx.alloc(bias_bytes).unwrap();
        let d_out_fused = ctx.alloc(c_bytes).unwrap();
        let d_out_ref = ctx.alloc(c_bytes).unwrap();

        let h_a: Vec<u8> = (0..(m * k))
            .flat_map(|i| ((((i * 7 + 3) % 19) as f32 - 9.0) * 0.25).to_le_bytes())
            .collect();
        let h_b: Vec<u8> = (0..(k * n))
            .flat_map(|i| ((((i * 11 + 5) % 17) as f32 - 8.0) * 0.25).to_le_bytes())
            .collect();
        let h_bias: Vec<u8> = (0..m)
            .flat_map(|i| (((i as f32) - 5.5) * 0.5).to_le_bytes())
            .collect();
        ctx.copy_htod(d_a, &h_a).unwrap();
        ctx.copy_htod(d_b, &h_b).unwrap();
        ctx.copy_htod(d_bias, &h_bias).unwrap();

        let build_graph = |d_out: u64| -> ExecutionGraph {
            let mut g = ExecutionGraph::new();
            let d_tmp = g.alloc_transient(c_bytes).unwrap();
            let zero_u64 = 0u64.to_le_bytes();
            let zero_u32 = 0u32.to_le_bytes();
            let alpha = 1.25f32.to_le_bytes();
            let beta = 0.0f32.to_le_bytes();
            let ka_gemm = pack_kernargs(
                &fn_gemm.metadata,
                &[
                    &d_a.to_le_bytes(),
                    &d_b.to_le_bytes(),
                    &d_tmp.to_le_bytes(),
                    &m.to_le_bytes(),
                    &n.to_le_bytes(),
                    &k.to_le_bytes(),
                    &m.to_le_bytes(),
                    &k.to_le_bytes(),
                    &m.to_le_bytes(),
                    &zero_u64,
                    &zero_u64,
                    &zero_u64,
                    &zero_u32,
                    &zero_u32,
                    &alpha,
                    &beta,
                ],
            )
            .unwrap();
            let ka_epi = pack_kernargs(
                &fn_epi.metadata,
                &[
                    &d_tmp.to_le_bytes(),
                    &d_bias.to_le_bytes(),
                    &d_out.to_le_bytes(),
                    &m.to_le_bytes(),
                    &n.to_le_bytes(),
                ],
            )
            .unwrap();
            let n0 = g
                .add_kernel_node(&fn_gemm, [1, 1, 1], [16, 16, 1], 0, ka_gemm, &[])
                .unwrap();
            g.add_kernel_node(&fn_epi, [1, 1, 1], [16, 16, 1], 0, ka_epi, &[n0])
                .unwrap();
            g
        };

        let g_ref = build_graph(d_out_ref);
        let exec_ref = ctx.instantiate_graph_with_fusion(&g_ref, false).unwrap();
        assert_eq!(exec_ref.fused_pairs(), 0);
        assert!(exec_ref.alias_stats().physical_bytes > 0);
        ctx.launch_graph(&exec_ref, None).unwrap();
        ctx.synchronize().unwrap();

        let g_fused = build_graph(d_out_fused);
        let exec_fused = ctx.instantiate_graph_with_fusion(&g_fused, true).unwrap();
        assert_eq!(exec_fused.fused_pairs(), 1);
        assert_eq!(exec_fused.step_count(), 1);
        // Transient intermediate matrix `d_tmp` is completely eliminated (0 physical VRAM bytes!).
        assert_eq!(exec_fused.alias_stats().physical_bytes, 0);

        let before = mock.stats();
        ctx.launch_graph(&exec_fused, None).unwrap();
        ctx.synchronize().unwrap();
        let after = mock.stats();
        // Single fused kernel dispatch instead of two!
        assert_eq!(after.kernels_dispatched - before.kernels_dispatched, 1);

        let mut out_ref = vec![0u8; c_bytes];
        let mut out_fused = vec![0u8; c_bytes];
        ctx.copy_dtoh(&mut out_ref, d_out_ref).unwrap();
        ctx.copy_dtoh(&mut out_fused, d_out_fused).unwrap();
        assert_eq!(out_fused, out_ref, "fused GEMM+Bias+ReLU output must match unfused bit-for-bit");

        drop(exec_ref);
        drop(exec_fused);
        for p in [d_a, d_b, d_bias, d_out_fused, d_out_ref] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(mod_gemm).unwrap();
        ctx.unload_module(mod_epi).unwrap();
    }
}
