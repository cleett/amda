//! RDNA4 (`gfx1200` / `gfx1201` / Radeon AI PRO R9700) AMDGPU Assembly (`.s`) GEMM Microkernels.
//!
//! Wave32 + WGP-mode (`.amdhsa_wavefront_size32 1`, `.amdhsa_workgroup_processor_mode 1`)
//! double-buffered LDS microkernels mirroring the exact 120-byte kernarg ABI
//! ([`amda_asm_gemm_kernel_args`]) and symbol naming (`amda_asm_gemm_{shape}_{dtype}`) of
//! [`crate::cdna3_asm_gemm`] / [`crate::cdna4_asm_gemm`], tuned for RDNA4:
//! * **Zero `global_inv`** anywhere in the K-loop or epilogue.
//! * **Split barrier** (`s_barrier_signal -1` / `s_barrier_wait -1`): `ds_store` to the alternate
//!   LDS buffer is issued before the final `ks` step's 8–16 `v_wmma_f32_16x16x16_*` instructions
//!   and drains completely behind them.
//! * **Bank-conflict-free FP8 `ds_store_2addr_b64` + `ds_load_b128` layout**: 16 FP8 bytes loaded
//!   via `buffer_load_b128 ... offen` (raw SRD word 3 = `0x31004000`, OOB returns 0) are
//!   scatter-stored with XOR swizzle `((row >> 1) & 3) * 16B`, pairing K-steps `(0, 1)` and `(2, 3)`
//!   so a single bank-conflict-free `ds_load_b128` feeds 2 consecutive FP8 WMMAs at once.
//! * **Zero-LDS coalesced epilogue**: each GFX12 `v_wmma_f32_16x16x16` lane holds 8 consecutive
//!   rows in the same column, so column-major FP16/BF16 outputs emit one `global_store_b128`
//!   (and FP32 outputs two `global_store_b128`) directly from WMMA accumulator VGPRs.
//! * `WGM=8` MALL/L2 spatial tile swizzling and self-cleaning single-pass Split-K.
//!
//! Tile shapes (all `BK = 64 B`, double-buffered LDS):
//! * `256x128`: 8 Wave32s (`256` threads, `4x2`), `64x64` (`4x4` = 16 WMMAs/wave), `48 KiB` DB LDS
//!   (`2 WGs/WGP`), `232 <= 240` VGPRs — FP16, BF16, all 4 FP8 pairs.
//! * `128x128`: 4 Wave32s (`128` threads, `2x2`), `64x64` (`4x4` = 16 WMMAs/wave), `32 KiB` DB LDS
//!   (`4 WGs/WGP`), `192 <= 192` VGPRs — FP16, BF16, all 4 FP8 pairs.
//! * `128x64`: 4 Wave32s (`128` threads, `2x2`), `64x32` (`4x2` = 8 WMMAs/wave), `24 KiB` DB LDS
//!   (`5 WGs/WGP`), `128 <= 144` VGPRs — FP16, BF16, all 4 FP8 pairs.
//! * `64x64`: 4 Wave32s (`128` threads, `2x2`), `32x32` (`2x2` = 4 WMMAs/wave), `16 KiB` DB LDS
//!   (`8 WGs/WGP`), `96` VGPRs — FP16, BF16.

use crate::cdna3_asm_gemm::{
    amda_asm_gemm_kernel_args, AsmGemmDtype, AsmGemmShape, AMDA_ASM_GEMM_KERNARG_BYTES,
};
use amda_elf::{IsaTarget, KernelMetadata};
use std::fmt::Write as _;

/// Canonical `(shape, dtype)` variants emitted for RDNA4 (`gfx1200` / `gfx1201`) (20 kernels).
pub const RDNA4_ASM_GEMM_VARIANTS: [(AsmGemmShape, AsmGemmDtype); 20] = [
    (AsmGemmShape::Tile256x128, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::E4m3E4m3),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::E4m3E5m2),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::E5m2E4m3),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::E5m2E5m2),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::F16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E4m3E4m3),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E4m3E5m2),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E5m2E4m3),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E5m2E5m2),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::F16),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::E4m3E4m3),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::E4m3E5m2),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::E5m2E4m3),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::E5m2E5m2),
    (AsmGemmShape::Tile64x64, AsmGemmDtype::F16),
    (AsmGemmShape::Tile64x64, AsmGemmDtype::Bf16),
];

/// Returns the `(wave_m, wave_n)` Wave32 grid for `shape` on RDNA4.
pub const fn rdna4_wave_grid(shape: AsmGemmShape) -> (u32, u32) {
    match shape {
        AsmGemmShape::Tile256x128 => (4, 2),
        AsmGemmShape::Tile128x128 | AsmGemmShape::Tile128x64 | AsmGemmShape::Tile64x64 => (2, 2),
        AsmGemmShape::Tile256x256 | AsmGemmShape::Tile256x224 => (4, 2),
    }
}

/// Returns the thread count (`wave_m * wave_n * 32`) for `shape` on RDNA4.
pub const fn rdna4_threads(shape: AsmGemmShape) -> u32 {
    let (wm, wn) = rdna4_wave_grid(shape);
    wm * wn * 32
}

/// Returns `BK` in bytes (`64 B`) for all RDNA4 `.s` GEMM tiles.
pub const fn rdna4_bk_bytes(_shape: AsmGemmShape) -> u32 {
    64
}

/// Returns single-stage LDS bytes (`(BM + BN) * BK`) for `shape` on RDNA4.
pub const fn rdna4_lds_stage_bytes(shape: AsmGemmShape) -> u32 {
    (shape.bm() + shape.bn()) * rdna4_bk_bytes(shape)
}

/// Total double-buffered LDS bytes reserved per workgroup for `shape` on RDNA4.
pub const fn rdna4_lds_bytes(shape: AsmGemmShape) -> u32 {
    rdna4_lds_stage_bytes(shape) * 2
}

/// Returns the canonical symbol name for `(shape, dtype)`.
pub fn rdna4_asm_gemm_kernel_name(shape: AsmGemmShape, dtype: AsmGemmDtype) -> String {
    format!("amda_asm_gemm_{}_{}", shape.tag(), dtype.suffix())
}

/// Returns [`KernelMetadata`] entries for all RDNA4 (`gfx1200`/`gfx1201`) `.s` GEMM microkernels.
pub fn rdna4_asm_gemm_kernel_metadata_list() -> Vec<KernelMetadata> {
    let args = amda_asm_gemm_kernel_args();
    RDNA4_ASM_GEMM_VARIANTS
        .iter()
        .map(|&(shape, dtype)| {
            let name = rdna4_asm_gemm_kernel_name(shape, dtype);
            KernelMetadata {
                symbol: format!("{name}.kd"),
                name,
                kernarg_segment_size: AMDA_ASM_GEMM_KERNARG_BYTES,
                group_segment_fixed_size: rdna4_lds_bytes(shape),
                private_segment_fixed_size: 0,
                wavefront_size: 32,
                max_flat_workgroup_size: rdna4_threads(shape),
                args: args.clone(),
            }
        })
        .collect()
}

/// Emits complete `gfx1201` AMDGPU assembly for all [`RDNA4_ASM_GEMM_VARIANTS`].
pub fn emit_rdna4_asm_gemm_module() -> String {
    emit_rdna4_asm_gemm_module_for_target(IsaTarget::Gfx1201)
}

/// Emits complete RDNA4 (`gfx1200`/`gfx1201`) AMDGPU assembly for all [`RDNA4_ASM_GEMM_VARIANTS`].
pub fn emit_rdna4_asm_gemm_module_for_target(target: IsaTarget) -> String {
    let mut out = String::with_capacity(512 * 1024);
    let _ = writeln!(out, ".amdgcn_target \"amdgcn-amd-amdhsa--{target}\"");
    out.push_str(".amdhsa_code_object_version 6\n");
    for (idx, &(shape, dtype)) in RDNA4_ASM_GEMM_VARIANTS.iter().enumerate() {
        emit_single_kernel(&mut out, idx, shape, dtype);
    }
    // Emit standard GFX12 `s_code_end` (`0xbf9f0000` = 3214868480) trailing prefetch cushion.
    out.push_str("  .text\n  .p2alignl 7, 3214868480\n  .fill 96, 4, 3214868480\n");
    out
}

const fn wmma_mnemonic(dtype: AsmGemmDtype) -> &'static str {
    match dtype {
        AsmGemmDtype::F16 => "v_wmma_f32_16x16x16_f16",
        AsmGemmDtype::Bf16 => "v_wmma_f32_16x16x16_bf16",
        AsmGemmDtype::E4m3E4m3 => "v_wmma_f32_16x16x16_fp8_fp8",
        AsmGemmDtype::E4m3E5m2 => "v_wmma_f32_16x16x16_fp8_bf8",
        AsmGemmDtype::E5m2E4m3 => "v_wmma_f32_16x16x16_bf8_fp8",
        AsmGemmDtype::E5m2E5m2 => "v_wmma_f32_16x16x16_bf8_bf8",
    }
}

/// Exact 32-bit unsigned division/remainder using FP64 reciprocal + ±1 fixup (Wave32).
fn emit_vgpr_udiv_rem(
    out: &mut String,
    v_num: u32,
    v_den: u32,
    v_q: u32,
    v_rem: u32,
    t: u32,
) {
    let t0 = t;
    let t2 = t + 2;
    let t4 = t + 4;
    let _ = write!(
        out,
        "  v_cvt_f64_u32_e32 v[{t0}:{}], v{v_num}\n\
         \x20 v_cvt_f64_u32_e32 v[{t2}:{}], v{v_den}\n\
         \x20 v_rcp_f64_e32 v[{t2}:{}], v[{t2}:{}]\n\
         \x20 v_mul_f64_e64 v[{t0}:{}], v[{t0}:{}], v[{t2}:{}]\n\
         \x20 v_cvt_u32_f64_e32 v{v_q}, v[{t0}:{}]\n\
         \x20 v_mul_lo_u32 v{t4}, v{v_q}, v{v_den}\n\
         \x20 v_cmp_gt_u32_e64 s50, v{t4}, v{v_num}\n\
         \x20 v_add_nc_u32_e32 v{t0}, -1, v{v_q}\n\
         \x20 v_cndmask_b32_e64 v{v_q}, v{v_q}, v{t0}, s50\n\
         \x20 v_mul_lo_u32 v{t4}, v{v_q}, v{v_den}\n\
         \x20 v_sub_nc_u32_e32 v{v_rem}, v{v_num}, v{t4}\n\
         \x20 v_cmp_ge_u32_e64 s50, v{v_rem}, v{v_den}\n\
         \x20 v_add_nc_u32_e32 v{t0}, 1, v{v_q}\n\
         \x20 v_sub_nc_u32_e32 v{t2}, v{v_rem}, v{v_den}\n\
         \x20 v_cndmask_b32_e64 v{v_q}, v{v_q}, v{t0}, s50\n\
         \x20 v_cndmask_b32_e64 v{v_rem}, v{v_rem}, v{t2}, s50\n",
        t0 + 1,
        t2 + 1,
        t2 + 1,
        t2 + 1,
        t0 + 1,
        t0 + 1,
        t2 + 1,
        t0 + 1,
    );
}

#[derive(Clone, Copy)]
struct Rdna4RegPlan {
    v_lds_st: u32,
    gld_a_voff: u32,
    gld_b_voff: u32,
    rd_lds_a: u32,
    rd_lds_b: u32,
    has_rd_pair1: bool,
    v_swz_mask: u32,
    gld_base: u32,
    op_base: u32,
    op_slots: u32,
    /// When `true`, `op_base` holds a `2x2` quadrant (16 VGPRs = 2 A + 2 B) to fit `128x128 <= 192`.
    sub_tile_2x2: bool,
    acc_base: u32,
    total_vregs: u32,
    temp0: u32,
    temp1: u32,
}

fn build_reg_plan(shape: AsmGemmShape, is_fp8: bool) -> Rdna4RegPlan {
    let (wm, wn) = rdna4_wave_grid(shape);
    let m_sub = (shape.bm() / wm) / 16;
    let n_sub = (shape.bn() / wn) / 16;
    let threads = rdna4_threads(shape);
    let step_rows = threads / 4; // BK = 64B = 4 * 16B
    let a_chunks = shape.bm() / step_rows;
    let b_chunks = shape.bn() / step_rows;
    let gld_regs = (a_chunks + b_chunks) * 4;
    let acc_regs = m_sub * n_sub * 8;

    match shape {
        AsmGemmShape::Tile256x128 => {
            // v0=tid, v1=lds_st, v2..5=a_voff, v6..7=b_voff, v8..9=rd_a[0..1], v10..11=rd_b[0..1],
            // v12=swz_mask, v13..15=temps, v16..39=gld(24), v40..71=op0(32), v72..103=op1(32),
            // v104..231=acc(128) => 232 VGPRs (<= 240).
            let _ = is_fp8;
            Rdna4RegPlan {
                v_lds_st: 1,
                gld_a_voff: 2,
                gld_b_voff: 6,
                rd_lds_a: 8,
                rd_lds_b: 10,
                has_rd_pair1: true,
                v_swz_mask: 12,
                gld_base: 16,
                op_base: 40,
                op_slots: 2,
                sub_tile_2x2: false,
                acc_base: 104,
                total_vregs: 232,
                temp0: 13,
                temp1: 14,
            }
        }
        AsmGemmShape::Tile128x128 => {
            // v0=tid, v1=lds_st, v2..5=a_voff, v6..9=b_voff, v10=rd_a, v11=rd_b (XOR 32),
            // v12=swz_mask, v13..15=temps, v16..31=op_2x2(16), v32..63=gld(32),
            // v64..191=acc(128) => 192 VGPRs (<= 192).
            Rdna4RegPlan {
                v_lds_st: 1,
                gld_a_voff: 2,
                gld_b_voff: 6,
                rd_lds_a: 10,
                rd_lds_b: 11,
                has_rd_pair1: false,
                v_swz_mask: 12,
                gld_base: 32,
                op_base: 16,
                op_slots: 1,
                sub_tile_2x2: true,
                acc_base: 64,
                total_vregs: 192,
                temp0: 13,
                temp1: 14,
            }
        }
        AsmGemmShape::Tile128x64 => {
            // v0=tid, v1=lds_st, v2..5=a_voff, v6..7=b_voff, v8=rd_a, v9=rd_b (XOR 32),
            // v10=swz_mask, v11..15=temps, v16..39=gld(24), v40..63=op0(24),
            // v64..127=acc(64) => 128 VGPRs (<= 144).
            Rdna4RegPlan {
                v_lds_st: 1,
                gld_a_voff: 2,
                gld_b_voff: 6,
                rd_lds_a: 8,
                rd_lds_b: 9,
                has_rd_pair1: false,
                v_swz_mask: 10,
                gld_base: 16,
                op_base: 40,
                op_slots: 1,
                sub_tile_2x2: false,
                acc_base: 64,
                total_vregs: 128,
                temp0: 11,
                temp1: 12,
            }
        }
        AsmGemmShape::Tile64x64 => {
            // v0=tid, v1=lds_st, v2..3=a_voff, v4..5=b_voff, v6..7=rd_a[0..1], v8..9=rd_b[0..1],
            // v10=swz_mask, v11..15=temps, v16..31=gld(16), v32..47=op0(16), v48..63=op1(16),
            // v64..95=acc(32) => 96 VGPRs.
            assert_eq!(gld_regs, 16);
            assert_eq!(acc_regs, 32);
            Rdna4RegPlan {
                v_lds_st: 1,
                gld_a_voff: 2,
                gld_b_voff: 4,
                rd_lds_a: 6,
                rd_lds_b: 8,
                has_rd_pair1: true,
                v_swz_mask: 10,
                gld_base: 16,
                op_base: 32,
                op_slots: 2,
                sub_tile_2x2: false,
                acc_base: 64,
                total_vregs: 96,
                temp0: 11,
                temp1: 12,
            }
        }
        _ => unreachable!("unsupported RDNA4 ASM tile shape"),
    }
}

fn emit_single_kernel(out: &mut String, kid: usize, shape: AsmGemmShape, dtype: AsmGemmDtype) {
    let name = rdna4_asm_gemm_kernel_name(shape, dtype);
    let lpfx = format!(".Lr4k{kid}");
    let bm = shape.bm();
    let bn = shape.bn();
    let bk_bytes = rdna4_bk_bytes(shape); // 64
    let bk_shift = bk_bytes.trailing_zeros(); // 6
    let bk_elems = bk_bytes / dtype.elem_bytes(); // 32 (f16/bf16) or 64 (fp8)
    let bk_elems_shift = bk_elems.trailing_zeros();
    let bm_shift = bm.trailing_zeros();
    let bn_shift = bn.trailing_zeros();
    let (wave_m, wave_n) = rdna4_wave_grid(shape);
    let wave_m_mask = wave_m - 1;
    let wave_m_shift = wave_m.trailing_zeros();
    let _ = wave_n;
    let threads = rdna4_threads(shape);
    let chunks_per_row = bk_bytes / 16; // 4
    let chunks_shift = chunks_per_row.trailing_zeros(); // 2
    let step_rows = threads / chunks_per_row;
    let a_chunks = bm / step_rows;
    let b_chunks = bn / step_rows;
    debug_assert_eq!(bn % step_rows, 0);
    let wtm = bm / wave_m;
    let wtn = bn / wave_n;
    let m_sub = wtm / 16;
    let n_sub = wtn / 16;
    let acc_regs = m_sub * n_sub * 8;
    let is_fp8 = dtype.is_fp8();
    let stage_bytes = rdna4_lds_stage_bytes(shape);
    let total_lds_bytes = rdna4_lds_bytes(shape);
    let sb_off = bm * bk_bytes;
    let reg = build_reg_plan(shape, is_fp8);
    let acc_base = reg.acc_base;
    let total_vregs = reg.total_vregs;
    assert!(total_vregs.is_multiple_of(8) && total_vregs <= 256);
    assert!(acc_base + acc_regs <= total_vregs);
    assert!(reg.gld_base + (a_chunks + b_chunks) * 4 <= acc_base);

    let wmma_mnem = wmma_mnemonic(dtype);
    let pair_a_regs = m_sub * 4;
    let pair_b_regs = n_sub * 4;
    let pair_stride = pair_a_regs + pair_b_regs;
    if !reg.sub_tile_2x2 {
        assert!(reg.op_base + reg.op_slots * pair_stride <= acc_base);
    }

    let _ = writeln!(
        out,
        ".text\n\
         .globl {name}\n\
         .p2align 8\n\
         .type {name},@function\n\
         {name}:"
    );

    // Save exec_lo (Wave32), copy GFX12 workgroup IDs from ttmp9/ttmp7, and load 120-byte kernarg block.
    out.push_str(
        "  s_mov_b32 s48, exec_lo\n\
         \x20 s_mov_b32 s2, ttmp9\n\
         \x20 s_and_b32 s3, ttmp7, 0xffff\n\
         \x20 s_lshr_b32 s4, ttmp7, 16\n\
         \x20 s_load_b256 s[16:23], s[0:1], 0x0\n\
         \x20 s_load_b128 s[24:27], s[0:1], 0x20\n\
         \x20 s_load_b256 s[28:35], s[0:1], 0x30\n\
         \x20 s_load_b128 s[36:39], s[0:1], 0x50\n\
         \x20 s_load_b128 s[40:43], s[0:1], 0x60\n\
         \x20 s_load_b64 s[84:85], s[0:1], 0x70\n",
    );
    // Zero accumulator VGPRs while kernarg loads drain.
    for a in 0..acc_regs {
        let _ = writeln!(out, "  v_mov_b32_e32 v{}, 0", acc_base + a);
    }
    out.push_str("  s_wait_kmcnt 0\n");

    let _ = write!(
        out,
        "  s_cmp_eq_u32 s28, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s29, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s30, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n"
    );

    // Batch offset calculation (Wave32).
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s4, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_no_batch\n\
         \x20 v_mov_b32_e32 v14, s4\n\
         \x20 v_mov_b32_e32 v15, s38\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 v_mul_lo_u32 v18, v14, s39\n\
         \x20 v_add_nc_u32_e32 v17, v17, v18\n\
         \x20 v_add_co_u32 v16, vcc_lo, s16, v16\n\
         \x20 v_mov_b32_e32 v18, s17\n\
         \x20 v_add_co_ci_u32 v17, vcc_lo, v18, v17, vcc_lo\n\
         \x20 v_readfirstlane_b32 s16, v16\n\
         \x20 v_readfirstlane_b32 s17, v17\n\
         \x20 v_mov_b32_e32 v15, s40\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 v_mul_lo_u32 v18, v14, s41\n\
         \x20 v_add_nc_u32_e32 v17, v17, v18\n\
         \x20 v_add_co_u32 v16, vcc_lo, s18, v16\n\
         \x20 v_mov_b32_e32 v18, s19\n\
         \x20 v_add_co_ci_u32 v17, vcc_lo, v18, v17, vcc_lo\n\
         \x20 v_readfirstlane_b32 s18, v16\n\
         \x20 v_readfirstlane_b32 s19, v17\n\
         \x20 s_mov_b32 s68, 2\n\
         \x20 s_cmp_eq_u32 s35, 1\n\
         \x20 s_cselect_b32 s68, 4, s68\n\
         \x20 v_mov_b32_e32 v15, s42\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 v_mul_lo_u32 v18, v14, s43\n\
         \x20 v_add_nc_u32_e32 v17, v17, v18\n\
         \x20 v_mov_b32_e32 v19, s68\n\
         \x20 v_mul_lo_u32 v20, v16, v19\n\
         \x20 v_mul_hi_u32 v21, v16, v19\n\
         \x20 v_mul_lo_u32 v22, v17, v19\n\
         \x20 v_add_nc_u32_e32 v21, v21, v22\n\
         \x20 v_add_co_u32 v20, vcc_lo, s20, v20\n\
         \x20 v_mov_b32_e32 v22, s21\n\
         \x20 v_add_co_ci_u32 v21, vcc_lo, v22, v21, vcc_lo\n\
         \x20 v_readfirstlane_b32 s20, v20\n\
         \x20 v_readfirstlane_b32 s21, v21\n\
         {lpfx}_no_batch:\n"
    );

    // WGM=8 MALL/L2 spatial tile swizzle over [ceil(m/bm), ceil(n/bn)].
    let _ = write!(
        out,
        "  s_add_u32 s68, s28, {}\n\
         \x20 s_lshr_b32 s68, s68, {bm_shift}\n\
         \x20 s_add_u32 s69, s29, {}\n\
         \x20 s_lshr_b32 s69, s69, {bn_shift}\n\
         \x20 s_mul_i32 s70, s68, s69\n\
         \x20 s_cmp_ge_u32 s2, s70\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_lshl_b32 s72, s68, 3\n\
         \x20 v_mov_b32_e32 v14, s2\n\
         \x20 v_mov_b32_e32 v15, s72\n",
        bm - 1,
        bn - 1,
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    out.push_str(
        "  v_readfirstlane_b32 s73, v16\n\
         \x20 v_readfirstlane_b32 s74, v17\n\
         \x20 s_lshl_b32 s75, s73, 3\n\
         \x20 s_sub_u32 s76, s69, s75\n\
         \x20 s_min_u32 s76, s76, 8\n\
         \x20 v_mov_b32_e32 v14, s74\n\
         \x20 v_mov_b32_e32 v15, s76\n",
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s77, v16\n\
         \x20 v_readfirstlane_b32 s78, v17\n\
         \x20 s_add_u32 s78, s75, s78\n\
         \x20 s_mul_i32 s45, s77, {bm}\n\
         \x20 s_mul_i32 s46, s78, {bn}\n"
    );

    // Split-K range partitioning.
    let _ = write!(
        out,
        "  s_add_u32 s71, s30, {}\n\
         \x20 s_lshr_b32 s71, s71, {bk_elems_shift}\n\
         \x20 s_cmp_eq_u32 s71, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_mov_b32 s44, 0\n\
         \x20 s_mov_b32 s55, 0\n\
         \x20 s_mov_b32 s56, s71\n\
         \x20 s_cmp_le_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_sk_done\n\
         \x20 s_mov_b32 s44, s3\n\
         \x20 v_mov_b32_e32 v14, s71\n\
         \x20 v_mov_b32_e32 v15, s36\n",
        bk_elems - 1,
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s72, v16\n\
         \x20 v_readfirstlane_b32 s73, v17\n\
         \x20 s_min_u32 s74, s44, s73\n\
         \x20 s_mul_i32 s75, s44, s72\n\
         \x20 s_add_u32 s75, s75, s74\n\
         \x20 s_add_u32 s76, s44, 1\n\
         \x20 s_min_u32 s77, s76, s73\n\
         \x20 s_mul_i32 s78, s76, s72\n\
         \x20 s_add_u32 s78, s78, s77\n\
         \x20 s_cmp_ge_u32 s75, s78\n\
         \x20 s_cbranch_scc1 {lpfx}_epi\n\
         \x20 s_sub_u32 s56, s78, s75\n\
         \x20 s_lshl_b32 s55, s75, {bk_shift}\n\
         {lpfx}_sk_done:\n"
    );

    // GFX12 raw buffer resource descriptors (word 3 = 0x31004000 -> OOB returns 0).
    out.push_str(
        "  s_mov_b32 s60, s16\n\
         \x20 s_and_b32 s61, s17, 0xffff\n\
         \x20 s_mul_i32 s62, s28, s31\n\
         \x20 s_mov_b32 s63, 0x31004000\n\
         \x20 s_mov_b32 s64, s18\n\
         \x20 s_and_b32 s65, s19, 0xffff\n\
         \x20 s_mul_i32 s66, s29, s32\n\
         \x20 s_mov_b32 s67, 0x31004000\n\
         \x20 s_mov_b32 s52, 0xffff0000\n\
         \x20 s_mov_b32 s58, 0x7fc00000\n",
    );

    // Global-load and LDS-store address setup (uses free prologue regs v16..v23).
    // For BK=64B (4 x 16B chunks per row):
    //   row = tid >> 2, q = tid & 3, swz = (row >> 1) & 3 (16B slot XOR).
    // FP16/BF16:
    //   ds_store_b128 to (row << 6) | ((q ^ swz) << 4).
    // FP8 (bank-conflict-free ds_store_2addr_b64 + ds_load_b128):
    //   Each thread holds two 8B halves: c_even = [q*16 .. q*16+7], c_odd = [q*16+8 .. q*16+15].
    //   Logical 16B slot 0={c0,c2}, 1={c1,c3}, 2={c4,c6}, 3={c5,c7}.
    //   Writer base = (row << 6) | (((q & 2) ^ (swz & 2)) << 4) | ((q & 1) << 3).
    //   If (swz & 1) != 0 (v_swz_mask == 0xffffffff), swap 8B halves (d0:d1 <-> d2:d3) before
    //   `ds_store_2addr_b64 v_lds_st, v[d0:d1], v[d2:d3] offset0:0 offset1:2`.
    let t0 = 16u32;
    let t1 = 17u32;
    let t2 = 18u32;
    let t3 = 19u32;
    let t4 = 20u32;
    let t5 = 21u32;
    let t6 = 22u32;
    let _ = write!(
        out,
        "  v_lshrrev_b32_e32 v{t0}, {chunks_shift}, v0\n\
         \x20 v_and_b32_e32 v{t1}, {}, v0\n\
         \x20 v_lshrrev_b32_e32 v{t2}, 1, v{t0}\n\
         \x20 v_and_b32_e32 v{t2}, 3, v{t2}\n",
        chunks_per_row - 1
    );
    if is_fp8 {
        let _ = write!(
            out,
            "  v_and_b32_e32 v{t3}, 1, v{t2}\n\
             \x20 v_cmp_ne_u32_e64 s50, v{t3}, 0\n\
             \x20 v_cndmask_b32_e64 v{}, 0, -1, s50\n\
             \x20 v_and_b32_e32 v{t3}, 2, v{t1}\n\
             \x20 v_and_b32_e32 v{t4}, 2, v{t2}\n\
             \x20 v_xor_b32_e32 v{t3}, v{t3}, v{t4}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, 4, v{t3}\n\
             \x20 v_and_b32_e32 v{t4}, 1, v{t1}\n\
             \x20 v_lshlrev_b32_e32 v{t4}, 3, v{t4}\n\
             \x20 v_or_b32_e32 v{t3}, v{t3}, v{t4}\n\
             \x20 v_lshlrev_b32_e32 v{t4}, {bk_shift}, v{t0}\n\
             \x20 v_or_b32_e32 v{}, v{t4}, v{t3}\n",
            reg.v_swz_mask, reg.v_lds_st
        );
    } else {
        let _ = write!(
            out,
            "  v_xor_b32_e32 v{t2}, v{t1}, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t2}, 4, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, {bk_shift}, v{t0}\n\
             \x20 v_or_b32_e32 v{}, v{t3}, v{t2}\n",
            reg.v_lds_st
        );
    }
    let _ = writeln!(out, "  v_lshlrev_b32_e32 v{t1}, 4, v{t1}");
    for c in 0..a_chunks {
        let roff = c * step_rows;
        let _ = write!(
            out,
            "  v_add_nc_u32_e32 v{t2}, s45, v{t0}\n\
             \x20 v_add_nc_u32_e32 v{t2}, {roff}, v{t2}\n\
             \x20 v_mul_lo_u32 v{t2}, v{t2}, s31\n\
             \x20 v_add_nc_u32_e32 v{}, v{t2}, v{t1}\n",
            reg.gld_a_voff + c
        );
    }
    for c in 0..b_chunks {
        let roff = c * step_rows;
        let _ = write!(
            out,
            "  v_add_nc_u32_e32 v{t2}, s46, v{t0}\n\
             \x20 v_add_nc_u32_e32 v{t2}, {roff}, v{t2}\n\
             \x20 v_mul_lo_u32 v{t2}, v{t2}, s32\n\
             \x20 v_add_nc_u32_e32 v{}, v{t2}, v{t1}\n",
            reg.gld_b_voff + c
        );
    }

    // Wave32 WMMA LDS read coordinates:
    //   wave = tid >> 5, lane = tid & 31, l16 = lane & 15, lg = lane >> 4 (0 or 1).
    //   A row = (wave & wave_m_mask) * wtm + l16
    //   B row = (wave >> wave_m_shift) * wtn + l16
    //   Both FP16/BF16 (ks=0..1) and FP8 (pair=0..1) read logical 16B slot `s = pair*2 + lg`
    //   at `phys = (s ^ ((row >> 1) & 3)) << 4`.
    //   Because `(2 + lg) ^ swz = (lg ^ swz) ^ 2`, toggling byte bit 5 (`^ 32`) flips pair 0 <-> 1.
    let _ = write!(
        out,
        "  v_lshrrev_b32_e32 v{t4}, 5, v0\n\
         \x20 v_and_b32_e32 v{t5}, 31, v0\n\
         \x20 v_and_b32_e32 v{t6}, 15, v{t5}\n\
         \x20 v_lshrrev_b32_e32 v{t5}, 4, v{t5}\n\
         \x20 v_and_b32_e32 v{t0}, {wave_m_mask}, v{t4}\n\
         \x20 v_lshrrev_b32_e32 v{t1}, {wave_m_shift}, v{t4}\n\
         \x20 s_mov_b32 s78, {wtm}\n\
         \x20 s_mov_b32 s79, {wtn}\n\
         \x20 v_mul_lo_u32 v{t0}, s78, v{t0}\n\
         \x20 v_mul_lo_u32 v{t1}, s79, v{t1}\n\
         \x20 v_add_nc_u32_e32 v{t0}, v{t0}, v{t6}\n\
         \x20 v_add_nc_u32_e32 v{t1}, v{t1}, v{t6}\n\
         \x20 v_lshrrev_b32_e32 v{t2}, 1, v{t6}\n\
         \x20 v_and_b32_e32 v{t2}, 3, v{t2}\n\
         \x20 v_lshlrev_b32_e32 v{t0}, {bk_shift}, v{t0}\n\
         \x20 v_lshlrev_b32_e32 v{t1}, {bk_shift}, v{t1}\n\
         \x20 v_xor_b32_e32 v{t3}, v{t5}, v{t2}\n\
         \x20 v_lshlrev_b32_e32 v{t3}, 4, v{t3}\n\
         \x20 v_add_nc_u32_e32 v{}, v{t0}, v{t3}\n\
         \x20 v_add_nc_u32_e32 v{}, v{t1}, v{t3}\n",
        reg.rd_lds_a, reg.rd_lds_b
    );
    if reg.has_rd_pair1 {
        let _ = write!(
            out,
            "  v_xor_b32_e32 v{}, 32, v{}\n\
             \x20 v_xor_b32_e32 v{}, 32, v{}\n",
            reg.rd_lds_a + 1,
            reg.rd_lds_a,
            reg.rd_lds_b + 1,
            reg.rd_lds_b
        );
    }

    // ==================== K-LOOP HELPERS ====================
    let emit_gld = |out: &mut String| {
        for c in 0..a_chunks {
            let vdst = reg.gld_base + c * 4;
            let _ = writeln!(
                out,
                "  buffer_load_b128 v[{vdst}:{}], v{}, s[60:63], s55 offen",
                vdst + 3,
                reg.gld_a_voff + c
            );
        }
        for c in 0..b_chunks {
            let vdst = reg.gld_base + (a_chunks + c) * 4;
            let _ = writeln!(
                out,
                "  buffer_load_b128 v[{vdst}:{}], v{}, s[64:67], s55 offen",
                vdst + 3,
                reg.gld_b_voff + c
            );
        }
    };

    // Fold chunk base offset into a single scratch VGPR for FP8 `ds_store_2addr_b64`
    // (because `offset0`/`offset1` are 8-bit multiples of 8 B -> max 2040 B).
    let emit_ds_store = |out: &mut String, buf: u32| {
        let buf_base = buf * stage_bytes;
        let t_addr = reg.temp0 + 2; // v15 (256x128/128x128/128x64)
        for c in 0..a_chunks {
            let vsrc = reg.gld_base + c * 4;
            let off = buf_base + c * step_rows * bk_bytes;
            if is_fp8 {
                let m = reg.v_swz_mask;
                let ta = reg.temp0;
                let tb = reg.temp1;
                let _ = write!(
                    out,
                    "  v_xor_b32_e32 v{ta}, v{vsrc}, v{}\n\
                     \x20 v_and_b32_e32 v{ta}, v{m}, v{ta}\n\
                     \x20 v_xor_b32_e32 v{vsrc}, v{vsrc}, v{ta}\n\
                     \x20 v_xor_b32_e32 v{}, v{}, v{ta}\n\
                     \x20 v_xor_b32_e32 v{tb}, v{}, v{}\n\
                     \x20 v_and_b32_e32 v{tb}, v{m}, v{tb}\n\
                     \x20 v_xor_b32_e32 v{}, v{}, v{tb}\n\
                     \x20 v_xor_b32_e32 v{}, v{}, v{tb}\n\
                     \x20 v_add_nc_u32_e32 v{t_addr}, {off}, v{}\n\
                     \x20 ds_store_2addr_b64 v{t_addr}, v[{vsrc}:{}], v[{}:{}] offset0:0 offset1:2\n",
                    vsrc + 2,
                    vsrc + 2,
                    vsrc + 2,
                    vsrc + 1,
                    vsrc + 3,
                    vsrc + 1,
                    vsrc + 1,
                    vsrc + 3,
                    vsrc + 3,
                    reg.v_lds_st,
                    vsrc + 1,
                    vsrc + 2,
                    vsrc + 3
                );
            } else {
                let _ = writeln!(
                    out,
                    "  ds_store_b128 v{}, v[{vsrc}:{}] offset:{off}",
                    reg.v_lds_st,
                    vsrc + 3
                );
            }
        }
        for c in 0..b_chunks {
            let vsrc = reg.gld_base + (a_chunks + c) * 4;
            let off = buf_base + sb_off + c * step_rows * bk_bytes;
            if is_fp8 {
                let m = reg.v_swz_mask;
                let ta = reg.temp0;
                let tb = reg.temp1;
                let _ = write!(
                    out,
                    "  v_xor_b32_e32 v{ta}, v{vsrc}, v{}\n\
                     \x20 v_and_b32_e32 v{ta}, v{m}, v{ta}\n\
                     \x20 v_xor_b32_e32 v{vsrc}, v{vsrc}, v{ta}\n\
                     \x20 v_xor_b32_e32 v{}, v{}, v{ta}\n\
                     \x20 v_xor_b32_e32 v{tb}, v{}, v{}\n\
                     \x20 v_and_b32_e32 v{tb}, v{m}, v{tb}\n\
                     \x20 v_xor_b32_e32 v{}, v{}, v{tb}\n\
                     \x20 v_xor_b32_e32 v{}, v{}, v{tb}\n\
                     \x20 v_add_nc_u32_e32 v{t_addr}, {off}, v{}\n\
                     \x20 ds_store_2addr_b64 v{t_addr}, v[{vsrc}:{}], v[{}:{}] offset0:0 offset1:2\n",
                    vsrc + 2,
                    vsrc + 2,
                    vsrc + 2,
                    vsrc + 1,
                    vsrc + 3,
                    vsrc + 1,
                    vsrc + 1,
                    vsrc + 3,
                    vsrc + 3,
                    reg.v_lds_st,
                    vsrc + 1,
                    vsrc + 2,
                    vsrc + 3
                );
            } else {
                let _ = writeln!(
                    out,
                    "  ds_store_b128 v{}, v[{vsrc}:{}] offset:{off}",
                    reg.v_lds_st,
                    vsrc + 3
                );
            }
        }
    };

    let rd_a_reg = |pair: u32| {
        if reg.has_rd_pair1 {
            reg.rd_lds_a + pair
        } else {
            reg.rd_lds_a
        }
    };
    let rd_b_reg = |pair: u32| {
        if reg.has_rd_pair1 {
            reg.rd_lds_b + pair
        } else {
            reg.rd_lds_b
        }
    };

    let emit_ds_load_full = |out: &mut String, buf: u32, pair: u32, reg_slot: u32| {
        let buf_base = buf * stage_bytes;
        let p_reg = reg.op_base + reg_slot * pair_stride;
        let sub_stride = 16 * bk_bytes; // 1024 B
        let rda = rd_a_reg(pair);
        let rdb = rd_b_reg(pair);
        for mi in 0..m_sub {
            let vdst = p_reg + mi * 4;
            let off = buf_base + mi * sub_stride;
            let _ = writeln!(out, "  ds_load_b128 v[{vdst}:{}], v{rda} offset:{off}", vdst + 3);
        }
        for ni in 0..n_sub {
            let vdst = p_reg + pair_a_regs + ni * 4;
            let off = buf_base + sb_off + ni * sub_stride;
            let _ = writeln!(out, "  ds_load_b128 v[{vdst}:{}], v{rdb} offset:{off}", vdst + 3);
        }
    };

    let emit_wmma_full = |out: &mut String, reg_slot: u32, half: u32| {
        // For FP16/BF16: half is unused (each ds_load_b128 is 4 VGPRs = 1 full WMMA operand).
        // For FP8: half in {0, 1} selects v[op : op+1] (ks=2*pair) or v[op+2 : op+3] (ks=2*pair+1).
        let p_reg = reg.op_base + reg_slot * pair_stride;
        let woff = if is_fp8 { half * 2 } else { 0 };
        let wlen = if is_fp8 { 2 } else { 4 };
        for mi in 0..m_sub {
            let va = p_reg + mi * 4 + woff;
            for ni in 0..n_sub {
                let vb = p_reg + pair_a_regs + ni * 4 + woff;
                let slot = mi * n_sub + ni;
                let vc = acc_base + slot * 8;
                let _ = writeln!(
                    out,
                    "  {wmma_mnem} v[{vc}:{}], v[{va}:{}], v[{vb}:{}], v[{vc}:{}]",
                    vc + 7,
                    va + wlen - 1,
                    vb + wlen - 1,
                    vc + 7
                );
            }
        }
    };

    let emit_toggle_pair = |out: &mut String| {
        if !reg.has_rd_pair1 {
            let _ = write!(
                out,
                "  v_xor_b32_e32 v{}, 32, v{}\n\
                 \x20 v_xor_b32_e32 v{}, 32, v{}\n",
                reg.rd_lds_a, reg.rd_lds_a, reg.rd_lds_b, reg.rd_lds_b
            );
        }
    };

    // Sub-tile 2x2 helper for `128x128` (`m_sub=4, n_sub=4`, `op_base=16..31`, 16 VGPRs).
    let emit_128x128_pair = |out: &mut String, buf: u32, hide_store_for_nxt: Option<u32>| {
        let buf_base = buf * stage_bytes;
        let sub_stride = 16 * bk_bytes;
        let rda = reg.rd_lds_a;
        let rdb = reg.rd_lds_b;
        let wlen = if is_fp8 { 2u32 } else { 4u32 };
        let n_halves = if is_fp8 { 2u32 } else { 1u32 };
        let op_a0 = reg.op_base; // v16..19
        let op_a1 = reg.op_base + 4; // v20..23
        let op_b0 = reg.op_base + 8; // v24..27
        let op_b1 = reg.op_base + 12; // v28..31

        let emit_quad_wmma = |out: &mut String, mi_base: u32, ni_base: u32, half: u32| {
            let woff = if is_fp8 { half * 2 } else { 0 };
            for dm in 0..2u32 {
                let va = op_a0 + dm * 4 + woff;
                for dn in 0..2u32 {
                    let vb = op_b0 + dn * 4 + woff;
                    let slot = (mi_base + dm) * 4 + (ni_base + dn);
                    let vc = acc_base + slot * 8;
                    let _ = writeln!(
                        out,
                        "  {wmma_mnem} v[{vc}:{}], v[{va}:{}], v[{vb}:{}], v[{vc}:{}]",
                        vc + 7,
                        va + wlen - 1,
                        vb + wlen - 1,
                        vc + 7
                    );
                }
            }
        };

        // Quadrant (0, 0): load A[0:1], B[0:1]
        let _ = write!(
            out,
            "  ds_load_b128 v[{op_a0}:{}], v{rda} offset:{}\n\
             \x20 ds_load_b128 v[{op_a1}:{}], v{rda} offset:{}\n\
             \x20 ds_load_b128 v[{op_b0}:{}], v{rdb} offset:{}\n\
             \x20 ds_load_b128 v[{op_b1}:{}], v{rdb} offset:{}\n\
             \x20 s_wait_dscnt 0\n",
            op_a0 + 3, buf_base,
            op_a1 + 3, buf_base + sub_stride,
            op_b0 + 3, buf_base + sb_off,
            op_b1 + 3, buf_base + sb_off + sub_stride,
        );
        for h in 0..n_halves {
            emit_quad_wmma(out, 0, 0, h);
        }
        // Quadrant (0, 2): load B[2:3]
        let _ = write!(
            out,
            "  ds_load_b128 v[{op_b0}:{}], v{rdb} offset:{}\n\
             \x20 ds_load_b128 v[{op_b1}:{}], v{rdb} offset:{}\n\
             \x20 s_wait_dscnt 0\n",
            op_b0 + 3, buf_base + sb_off + 2 * sub_stride,
            op_b1 + 3, buf_base + sb_off + 3 * sub_stride,
        );
        for h in 0..n_halves {
            emit_quad_wmma(out, 0, 2, h);
        }
        // Quadrant (2, 2): load A[2:3] (reuse B[2:3] already in registers!)
        let _ = write!(
            out,
            "  ds_load_b128 v[{op_a0}:{}], v{rda} offset:{}\n\
             \x20 ds_load_b128 v[{op_a1}:{}], v{rda} offset:{}\n\
             \x20 s_wait_dscnt 0\n",
            op_a0 + 3, buf_base + 2 * sub_stride,
            op_a1 + 3, buf_base + 3 * sub_stride,
        );
        for h in 0..n_halves {
            emit_quad_wmma(out, 2, 2, h);
        }
        // Quadrant (2, 0): load B[0:1] (reuse A[2:3] already in registers!)
        let _ = write!(
            out,
            "  ds_load_b128 v[{op_b0}:{}], v{rdb} offset:{}\n\
             \x20 ds_load_b128 v[{op_b1}:{}], v{rdb} offset:{}\n\
             \x20 s_wait_dscnt 0\n",
            op_b0 + 3, buf_base + sb_off,
            op_b1 + 3, buf_base + sb_off + sub_stride,
        );
        // Hide next-tile `ds_store` right behind the final quadrant's WMMAs!
        if let Some(nxt_buf) = hide_store_for_nxt {
            out.push_str("  s_wait_loadcnt 0\n");
            emit_ds_store(out, nxt_buf);
        }
        for h in 0..n_halves {
            emit_quad_wmma(out, 2, 0, h);
        }
    };

    // ==================== DOUBLE-BUFFERED K-LOOP WITH SPLIT BARRIER ====================
    // Prologue: load tile 0 -> wait -> ds_store buf 0 -> wait -> barrier.
    emit_gld(out);
    let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
    out.push_str("  s_wait_loadcnt 0\n");
    emit_ds_store(out, 0);
    out.push_str("  s_wait_dscnt 0\n  s_barrier_signal -1\n  s_barrier_wait -1\n");

    let emit_stage_compute = |out: &mut String, cur_buf: u32, do_prefetch_nxt: bool| {
        let nxt_buf = cur_buf ^ 1;
        if do_prefetch_nxt {
            emit_gld(out);
            let _ = write!(
                out,
                "  s_add_u32 s55, s55, {bk_bytes}\n\
                 \x20 s_sub_u32 s56, s56, 1\n"
            );
        }
        if reg.sub_tile_2x2 {
            // `128x128` (4-wave, 192 VGPRs): 2 k_pairs, toggle rd_lds with XOR 32.
            emit_128x128_pair(out, cur_buf, None);
            emit_toggle_pair(out);
            emit_128x128_pair(
                out,
                cur_buf,
                if do_prefetch_nxt { Some(nxt_buf) } else { None },
            );
            emit_toggle_pair(out);
            if do_prefetch_nxt {
                out.push_str("  s_wait_dscnt 0\n  s_barrier_signal -1\n  s_barrier_wait -1\n");
            }
        } else if reg.op_slots == 2 {
            // `256x128` (232 VGPRs) and `64x64` (96 VGPRs): full operand double-buffering!
            emit_ds_load_full(out, cur_buf, 0, 0);
            emit_ds_load_full(out, cur_buf, 1, 1);
            // Wait only for pair 0? Wait cleanly for both before issuing pair 0 WMMAs — or
            // better: issue pair 0 first, wait dscnt(n_dsr), issue pair 1 while pair 0 runs.
            let n_dsr = m_sub + n_sub;
            // Re-emit cleanly: load pair 0 -> wait(0) -> issue pair 1 -> run pair 0 -> wait(0) ->
            // [optional gld wait + ds_store(nxt_buf)] -> run pair 1 -> wait dscnt(0) + barrier!
            // (Truncating not needed: just emit the clean sequence below instead.)
            let _ = n_dsr;
            // NOTE: both pair 0 and pair 1 are already loaded in op0 and op1 above!
            out.push_str("  s_wait_dscnt 0\n");
            if is_fp8 {
                emit_wmma_full(out, 0, 0);
                emit_wmma_full(out, 0, 1);
                if do_prefetch_nxt {
                    out.push_str("  s_wait_loadcnt 0\n");
                    emit_ds_store(out, nxt_buf);
                }
                emit_wmma_full(out, 1, 0);
                emit_wmma_full(out, 1, 1);
            } else {
                emit_wmma_full(out, 0, 0);
                if do_prefetch_nxt {
                    out.push_str("  s_wait_loadcnt 0\n");
                    emit_ds_store(out, nxt_buf);
                }
                emit_wmma_full(out, 1, 0);
            }
            if do_prefetch_nxt {
                out.push_str("  s_wait_dscnt 0\n  s_barrier_signal -1\n  s_barrier_wait -1\n");
            }
        } else {
            // `128x64` (128 VGPRs): single full operand slot (4 A + 2 B), toggle pair via XOR 32.
            emit_ds_load_full(out, cur_buf, 0, 0);
            out.push_str("  s_wait_dscnt 0\n");
            if is_fp8 {
                emit_wmma_full(out, 0, 0);
                emit_wmma_full(out, 0, 1);
            } else {
                emit_wmma_full(out, 0, 0);
            }
            emit_toggle_pair(out);
            emit_ds_load_full(out, cur_buf, 1, 0);
            out.push_str("  s_wait_dscnt 0\n");
            if do_prefetch_nxt {
                out.push_str("  s_wait_loadcnt 0\n");
                emit_ds_store(out, nxt_buf);
            }
            if is_fp8 {
                emit_wmma_full(out, 0, 0);
                emit_wmma_full(out, 0, 1);
            } else {
                emit_wmma_full(out, 0, 0);
            }
            emit_toggle_pair(out);
            if do_prefetch_nxt {
                out.push_str("  s_wait_dscnt 0\n  s_barrier_signal -1\n  s_barrier_wait -1\n");
            }
        }
    };

    let _ = write!(
        out,
        "{lpfx}_loop_s0:\n\
         \x20 s_cmp_eq_u32 s56, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_last_s0\n"
    );
    emit_stage_compute(out, 0, true);
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s56, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_last_s1\n"
    );
    emit_stage_compute(out, 1, true);
    let _ = writeln!(out, "  s_branch {lpfx}_loop_s0");

    let _ = writeln!(out, "{lpfx}_last_s0:");
    emit_stage_compute(out, 0, false);
    let _ = writeln!(out, "  s_branch {lpfx}_epi");

    let _ = writeln!(out, "{lpfx}_last_s1:");
    emit_stage_compute(out, 1, false);

    // ==================== EPILOGUE & SELF-CLEANING SPLIT-K ====================
    // GFX12 v_wmma_f32_16x16x16 accumulator layout (Wave32):
    //   l16 = tid & 15, lg = (tid >> 4) & 1
    //   acc[slot * 8 + e] = C[row_base + wm + mi*16 + lg*8 + e, col_base + wn + ni*16 + l16]
    // Notice 8 consecutive rows per lane in the same column -> 1 x global_store_b128 for f16/bf16!
    let _ = writeln!(out, "{lpfx}_epi:");
    out.push_str(
        "  v_lshrrev_b32_e32 v1, 5, v0\n\
         \x20 v_and_b32_e32 v2, 31, v0\n\
         \x20 v_and_b32_e32 v3, 15, v2\n\
         \x20 v_lshrrev_b32_e32 v4, 4, v2\n",
    );

    let total_quads = m_sub * n_sub * 2; // 2 x 4-f32 quads per 16x16 WMMA
    let wave_elems = wtm * wtn;
    let tile_elems = bm * bn;
    let _ = write!(
        out,
        "  s_cmp_le_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_store\n\
         \x20 s_or_b64 s[72:73], s[84:85], s[84:85]\n\
         \x20 s_cbranch_scc0 {lpfx}_epi_store\n\
         \x20 s_barrier_signal -1\n\
         \x20 s_barrier_wait -1\n\
         \x20 s_mul_i32 s72, s2, s36\n\
         \x20 s_add_u32 s72, s72, s44\n\
         \x20 s_mov_b32 s73, {tile_elems}\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, s73\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 s_mov_b32 s73, {wave_elems}\n\
         \x20 v_mul_lo_u32 v18, s73, v1\n\
         \x20 v_lshlrev_b32_e32 v19, 2, v2\n\
         \x20 v_add_nc_u32_e32 v18, v18, v19\n\
         \x20 v_add_co_u32 v16, vcc_lo, v16, v18\n\
         \x20 v_add_co_ci_u32 v17, vcc_lo, 0, v17, vcc_lo\n\
         \x20 v_lshrrev_b32_e32 v18, 30, v16\n\
         \x20 v_lshlrev_b32_e32 v17, 2, v17\n\
         \x20 v_or_b32_e32 v17, v17, v18\n\
         \x20 v_lshlrev_b32_e32 v16, 2, v16\n\
         \x20 v_add_co_u32 v26, vcc_lo, s22, v16\n\
         \x20 v_mov_b32_e32 v19, s23\n\
         \x20 v_add_co_ci_u32 v27, vcc_lo, v19, v17, vcc_lo\n"
    );
    for q in (0..total_quads).step_by(4) {
        let batch = 4u32.min(total_quads - q);
        for j in 0..batch {
            let src = acc_base + (q + j) * 4;
            let off = j * 512; // 32 lanes * 16 B = 512 B
            let _ = writeln!(
                out,
                "  global_store_b128 v[26:27], v[{src}:{}], off offset:{off} scope:SCOPE_SYS",
                src + 3
            );
        }
        if q + batch < total_quads {
            out.push_str(
                "  v_add_co_u32 v26, vcc_lo, 2048, v26\n\
                 \x20 v_add_co_ci_u32 v27, vcc_lo, 0, v27, vcc_lo\n",
            );
        }
    }
    let _ = write!(
        out,
        "  s_wait_storecnt 0\n\
         \x20 s_barrier_signal -1\n\
         \x20 s_barrier_wait -1\n\
         \x20 v_cmp_eq_u32_e64 s50, 0, v0\n\
         \x20 s_and_saveexec_b32 s80, s50\n\
         \x20 s_cbranch_execz {lpfx}_sk_not0\n\
         \x20 s_lshl_b32 s72, s2, 2\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, 1\n\
         \x20 v_mov_b32_e32 v16, 0\n\
         \x20 global_atomic_add_u32 v17, v14, v15, s[84:85] th:TH_ATOMIC_RETURN scope:SCOPE_SYS\n\
         \x20 s_wait_loadcnt 0\n\
         \x20 ds_store_b32 v16, v17\n\
         \x20 s_wait_dscnt 0\n\
         \x20 v_add_nc_u32_e32 v18, 1, v17\n\
         \x20 v_cmp_eq_u32_e32 vcc_lo, s36, v18\n\
         \x20 s_and_b32 exec_lo, vcc_lo, exec_lo\n\
         \x20 s_cbranch_execz {lpfx}_sk_not0\n\
         \x20 global_store_b32 v14, v16, s[84:85] scope:SCOPE_SYS\n\
         \x20 s_wait_storecnt 0\n\
         {lpfx}_sk_not0:\n\
         \x20 s_mov_b32 exec_lo, s48\n\
         \x20 s_barrier_signal -1\n\
         \x20 s_barrier_wait -1\n\
         \x20 v_mov_b32_e32 v16, 0\n\
         \x20 ds_load_b32 v17, v16\n\
         \x20 s_wait_dscnt 0\n\
         \x20 v_readfirstlane_b32 s72, v17\n\
         \x20 s_add_u32 s72, s72, 1\n\
         \x20 s_cmp_lt_u32 s72, s36\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n"
    );

    // Self-cleaning reduction across split_k partials into acc_base VGPRs.
    let _ = write!(
        out,
        "  s_mul_i32 s72, s2, s36\n\
         \x20 s_mov_b32 s73, {tile_elems}\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, s73\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 s_mov_b32 s73, {wave_elems}\n\
         \x20 v_mul_lo_u32 v18, s73, v1\n\
         \x20 v_lshlrev_b32_e32 v19, 2, v2\n\
         \x20 v_add_nc_u32_e32 v18, v18, v19\n\
         \x20 v_add_co_u32 v16, vcc_lo, v16, v18\n\
         \x20 v_add_co_ci_u32 v17, vcc_lo, 0, v17, vcc_lo\n\
         \x20 v_lshrrev_b32_e32 v18, 30, v16\n\
         \x20 v_lshlrev_b32_e32 v17, 2, v17\n\
         \x20 v_or_b32_e32 v17, v17, v18\n\
         \x20 v_lshlrev_b32_e32 v16, 2, v16\n\
         \x20 v_add_co_u32 v24, vcc_lo, s22, v16\n\
         \x20 v_mov_b32_e32 v19, s23\n\
         \x20 v_add_co_ci_u32 v25, vcc_lo, v19, v17, vcc_lo\n\
         \x20 s_mov_b32 s74, {}\n",
        tile_elems * 4
    );
    for q in (0..total_quads).step_by(4) {
        let batch = 4u32.min(total_quads - q);
        let _ = write!(
            out,
            "  v_mov_b32_e32 v26, v24\n\
             \x20 v_mov_b32_e32 v27, v25\n\
             \x20 s_mov_b32 s75, 0\n\
             {lpfx}_red_s{q}:\n\
             \x20 s_cmp_eq_u32 s75, s44\n\
             \x20 s_cbranch_scc1 {lpfx}_red_skip{q}\n"
        );
        for j in 0..batch {
            let ld0 = 32 + j * 4;
            let off = j * 512;
            let _ = writeln!(
                out,
                "  global_load_b128 v[{ld0}:{}], v[26:27], off offset:{off} scope:SCOPE_SYS",
                ld0 + 3
            );
        }
        out.push_str("  s_wait_loadcnt 0\n");
        for j in 0..batch {
            let acc0 = acc_base + (q + j) * 4;
            let ld0 = 32 + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(
                    out,
                    "  v_add_f32_e32 v{}, v{}, v{}",
                    acc0 + e,
                    acc0 + e,
                    ld0 + e
                );
            }
        }
        let _ = write!(
            out,
            "{lpfx}_red_skip{q}:\n\
             \x20 v_add_co_u32 v26, vcc_lo, s74, v26\n\
             \x20 v_add_co_ci_u32 v27, vcc_lo, 0, v27, vcc_lo\n\
             \x20 s_add_u32 s75, s75, 1\n\
             \x20 s_cmp_lt_u32 s75, s36\n\
             \x20 s_cbranch_scc1 {lpfx}_red_s{q}\n"
        );
        if q + batch < total_quads {
            out.push_str(
                "  v_add_co_u32 v24, vcc_lo, 2048, v24\n\
                 \x20 v_add_co_ci_u32 v25, vcc_lo, 0, v25, vcc_lo\n",
            );
        }
    }
    out.push_str("  s_mov_b32 s36, 1\n");

    // Epilogue scale & output dispatch.
    let _ = writeln!(out, "{lpfx}_epi_store:");
    let _ = write!(
        out,
        "  s_mov_b32 s70, s34\n\
         \x20 s_cmp_gt_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_skip_scales\n\
         \x20 s_or_b64 s[72:73], s[24:25], s[24:25]\n\
         \x20 s_cbranch_scc0 {lpfx}_no_asc\n\
         \x20 s_load_b32 s74, s[24:25], 0x0 scope:SCOPE_SYS\n\
         {lpfx}_no_asc:\n\
         \x20 s_or_b64 s[72:73], s[26:27], s[26:27]\n\
         \x20 s_cbranch_scc0 {lpfx}_no_bsc\n\
         \x20 s_load_b32 s75, s[26:27], 0x0 scope:SCOPE_SYS\n\
         {lpfx}_no_bsc:\n\
         \x20 s_wait_kmcnt 0\n\
         \x20 s_or_b64 s[72:73], s[24:25], s[24:25]\n\
         \x20 s_cbranch_scc0 {lpfx}_no_amul\n\
         \x20 v_mov_b32_e32 v14, s70\n\
         \x20 v_mov_b32_e32 v15, s74\n\
         \x20 v_mul_f32_e32 v14, v14, v15\n\
         \x20 v_readfirstlane_b32 s70, v14\n\
         {lpfx}_no_amul:\n\
         \x20 s_or_b64 s[72:73], s[26:27], s[26:27]\n\
         \x20 s_cbranch_scc0 {lpfx}_skip_scales\n\
         \x20 v_mov_b32_e32 v14, s70\n\
         \x20 v_mov_b32_e32 v15, s75\n\
         \x20 v_mul_f32_e32 v14, v14, v15\n\
         \x20 v_readfirstlane_b32 s70, v14\n\
         {lpfx}_skip_scales:\n"
    );

    // Base (row, col) for this lane: row = row_base + wm + lg*8, col = col_base + wn + l16.
    let _ = write!(
        out,
        "  v_and_b32_e32 v16, {wave_m_mask}, v1\n\
         \x20 v_lshrrev_b32_e32 v17, {wave_m_shift}, v1\n\
         \x20 s_mov_b32 s78, {wtm}\n\
         \x20 s_mov_b32 s79, {wtn}\n\
         \x20 v_mul_lo_u32 v16, s78, v16\n\
         \x20 v_mul_lo_u32 v17, s79, v17\n\
         \x20 v_add_nc_u32_e32 v16, s45, v16\n\
         \x20 v_add_nc_u32_e32 v17, s46, v17\n\
         \x20 v_lshlrev_b32_e32 v18, 3, v4\n\
         \x20 v_add_nc_u32_e32 v16, v16, v18\n\
         \x20 v_add_nc_u32_e32 v17, v17, v3\n"
    );

    let _ = write!(
        out,
        "  s_cmp_gt_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_splitk\n\
         \x20 s_cmp_eq_u32 s35, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_f16\n\
         \x20 s_cmp_eq_u32 s35, 2\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_bf16\n\
         \x20 s_branch {lpfx}_epi_f32\n"
    );

    // Converts 4 FP32s in v[32:35] into packed 2x32b (8B) in v[36:37].
    let emit_cvts4 = |out: &mut String, mode: &str, vsrc: u32, vdst: u32| {
        if mode == "f16" {
            let _ = write!(
                out,
                "  v_cvt_f16_f32_e32 v{vdst}.l, v{vsrc}\n\
                 \x20 v_cvt_f16_f32_e32 v{vdst}.h, v{}\n\
                 \x20 v_cvt_f16_f32_e32 v{}.l, v{}\n\
                 \x20 v_cvt_f16_f32_e32 v{}.h, v{}\n",
                vsrc + 1,
                vdst + 1,
                vsrc + 2,
                vdst + 1,
                vsrc + 3
            );
        } else {
            out.push_str("  v_mov_b32_e32 v41, s58\n");
            for e in 0..4u32 {
                let vf = vsrc + e;
                let _ = write!(
                    out,
                    "  v_cmp_u_f32_e64 s82, v{vf}, v{vf}\n\
                     \x20 v_bfe_u32 v40, v{vf}, 16, 1\n\
                     \x20 v_add_nc_u32_e32 v40, 0x7fff, v40\n\
                     \x20 v_add_nc_u32_e32 v40, v{vf}, v40\n\
                     \x20 v_cndmask_b32_e64 v{vf}, v40, v41, s82\n"
                );
            }
            let _ = write!(
                out,
                "  v_lshrrev_b32_e32 v{vdst}, 16, v{vsrc}\n\
                 \x20 v_and_or_b32 v{vdst}, s52, v{}, v{vdst}\n\
                 \x20 v_lshrrev_b32_e32 v{}, 16, v{}\n\
                 \x20 v_and_or_b32 v{}, s52, v{}, v{}\n",
                vsrc + 1,
                vdst + 1,
                vsrc + 2,
                vdst + 1,
                vsrc + 3,
                vdst + 1
            );
        }
    };

    let emit_store_mode = |out: &mut String, mode: &str| {
        let lbl = format!("{lpfx}_epi_{mode}");
        let _ = writeln!(out, "{lbl}:");
        let is_splitk = mode == "splitk";
        if is_splitk {
            out.push_str(
                "  v_mov_b32_e32 v14, s28\n\
                 \x20 v_mov_b32_e32 v15, s29\n\
                 \x20 v_mul_lo_u32 v20, v14, v15\n\
                 \x20 v_mul_hi_u32 v21, v14, v15\n\
                 \x20 v_mov_b32_e32 v19, s44\n\
                 \x20 v_mul_lo_u32 v22, v20, v19\n\
                 \x20 v_mul_hi_u32 v23, v20, v19\n\
                 \x20 v_mul_lo_u32 v24, v21, v19\n\
                 \x20 v_add_nc_u32_e32 v23, v23, v24\n\
                 \x20 v_lshrrev_b32_e32 v24, 30, v22\n\
                 \x20 v_lshlrev_b32_e32 v23, 2, v23\n\
                 \x20 v_or_b32_e32 v23, v23, v24\n\
                 \x20 v_lshlrev_b32_e32 v22, 2, v22\n\
                 \x20 v_add_co_u32 v22, vcc_lo, s22, v22\n\
                 \x20 v_mov_b32_e32 v24, s23\n\
                 \x20 v_add_co_ci_u32 v23, vcc_lo, v24, v23, vcc_lo\n\
                 \x20 v_readfirstlane_b32 s76, v22\n\
                 \x20 v_readfirstlane_b32 s77, v23\n",
            );
        }
        let (base_lo, base_hi, ld_reg, elem_shift) = if is_splitk {
            ("s76", "s77", "s28", 2u32)
        } else if mode == "f32" {
            ("s20", "s21", "s33", 2u32)
        } else {
            ("s20", "s21", "s33", 1u32)
        };
        // Fast path for interior f16/bf16 tiles: 1 x global_store_b128 (8 contiguous rows!).
        if mode == "f16" || mode == "bf16" {
            let edge_lbl = format!("{lbl}_edge");
            let _ = write!(
                out,
                "  s_add_u32 s72, s45, {bm}\n\
                 \x20 s_cmp_le_u32 s72, s28\n\
                 \x20 s_cbranch_scc0 {edge_lbl}\n\
                 \x20 s_add_u32 s72, s46, {bn}\n\
                 \x20 s_cmp_le_u32 s72, s29\n\
                 \x20 s_cbranch_scc0 {edge_lbl}\n\
                 \x20 v_mov_b32_e32 v28, {base_hi}\n"
            );
            for ni in 0..n_sub {
                let cn = ni * 16;
                let _ = write!(
                    out,
                    "  v_add_nc_u32_e32 v20, {cn}, v17\n\
                     \x20 v_mul_lo_u32 v22, v20, {ld_reg}\n\
                     \x20 v_mov_b32_e32 v23, {ld_reg}\n\
                     \x20 v_mul_hi_u32 v23, v20, v23\n"
                );
                for mi in 0..m_sub {
                    let rm = mi * 16;
                    let slot = mi * n_sub + ni;
                    let a0 = acc_base + slot * 8;
                    let _ = write!(
                        out,
                        "  v_add_nc_u32_e32 v21, {rm}, v16\n\
                         \x20 v_add_co_u32 v24, vcc_lo, v22, v21\n\
                         \x20 v_add_co_ci_u32 v25, vcc_lo, 0, v23, vcc_lo\n\
                         \x20 v_lshrrev_b32_e32 v29, 31, v24\n\
                         \x20 v_lshlrev_b32_e32 v25, 1, v25\n\
                         \x20 v_or_b32_e32 v25, v25, v29\n\
                         \x20 v_lshlrev_b32_e32 v24, 1, v24\n\
                         \x20 v_add_co_u32 v26, vcc_lo, {base_lo}, v24\n\
                         \x20 v_add_co_ci_u32 v27, vcc_lo, v28, v25, vcc_lo\n"
                    );
                    for e in 0..4u32 {
                        let _ = writeln!(out, "  v_mul_f32_e32 v{}, s70, v{}", 32 + e, a0 + e);
                    }
                    emit_cvts4(out, mode, 32, 36);
                    for e in 0..4u32 {
                        let _ = writeln!(out, "  v_mul_f32_e32 v{}, s70, v{}", 32 + e, a0 + 4 + e);
                    }
                    emit_cvts4(out, mode, 32, 38);
                    out.push_str("  global_store_b128 v[26:27], v[36:39], off\n");
                }
            }
            let _ = writeln!(out, "  s_branch {lpfx}_exit\n{edge_lbl}:");
        }

        // General / edge path: 2 x 4-row chunks per (mi, ni), safe for all m % 4 == 0, ldc % 4 == 0.
        let _ = writeln!(out, "  v_mov_b32_e32 v28, {base_hi}");
        for ni in 0..n_sub {
            let cn = ni * 16;
            let _ = write!(
                out,
                "  v_add_nc_u32_e32 v20, {cn}, v17\n\
                 \x20 v_cmp_lt_u32_e64 s50, v20, s29\n\
                 \x20 v_mul_lo_u32 v22, v20, {ld_reg}\n\
                 \x20 v_mov_b32_e32 v23, {ld_reg}\n\
                 \x20 v_mul_hi_u32 v23, v20, v23\n"
            );
            for mi in 0..m_sub {
                let slot = mi * n_sub + ni;
                for blk in 0..2u32 {
                    let rm = mi * 16 + blk * 4;
                    let a0 = acc_base + slot * 8 + blk * 4;
                    let _ = write!(
                        out,
                        "  v_add_nc_u32_e32 v21, {rm}, v16\n\
                         \x20 v_cmp_lt_u32_e64 s78, v21, s28\n\
                         \x20 s_and_b32 s78, s50, s78\n\
                         \x20 v_add_co_u32 v24, vcc_lo, v22, v21\n\
                         \x20 v_add_co_ci_u32 v25, vcc_lo, 0, v23, vcc_lo\n\
                         \x20 v_lshrrev_b32_e32 v29, {}, v24\n\
                         \x20 v_lshlrev_b32_e32 v25, {elem_shift}, v25\n\
                         \x20 v_or_b32_e32 v25, v25, v29\n\
                         \x20 v_lshlrev_b32_e32 v24, {elem_shift}, v24\n\
                         \x20 v_add_co_u32 v26, vcc_lo, {base_lo}, v24\n\
                         \x20 v_add_co_ci_u32 v27, vcc_lo, v28, v25, vcc_lo\n",
                        32 - elem_shift
                    );
                    if is_splitk {
                        let _ = write!(
                            out,
                            "  s_and_saveexec_b32 s80, s78\n\
                             \x20 global_store_b128 v[26:27], v[{a0}:{}], off\n\
                             \x20 s_mov_b32 exec_lo, s48\n",
                            a0 + 3
                        );
                    } else {
                        for e in 0..4u32 {
                            let _ = writeln!(out, "  v_mul_f32_e32 v{}, s70, v{}", 32 + e, a0 + e);
                        }
                        if mode == "f32" {
                            out.push_str(
                                "  s_and_saveexec_b32 s80, s78\n\
                                 \x20 global_store_b128 v[26:27], v[32:35], off\n\
                                 \x20 s_mov_b32 exec_lo, s48\n",
                            );
                        } else {
                            emit_cvts4(out, mode, 32, 36);
                            out.push_str(
                                "  s_and_saveexec_b32 s80, s78\n\
                                 \x20 global_store_b64 v[26:27], v[36:37], off\n\
                                 \x20 s_mov_b32 exec_lo, s48\n",
                            );
                        }
                    }
                }
            }
        }
        let _ = writeln!(out, "  s_branch {lpfx}_exit");
    };

    emit_store_mode(out, "f16");
    emit_store_mode(out, "bf16");
    emit_store_mode(out, "f32");
    emit_store_mode(out, "splitk");

    let _ = write!(
        out,
        "{lpfx}_exit:\n\
         \x20 s_endpgm\n\
         .Lfunc_end_r4_{kid}:\n\
         \x20 .size {name}, .Lfunc_end_r4_{kid}-{name}\n\n\
         .rodata\n\
         .p2align 6\n\
         .amdhsa_kernel {name}\n\
         \x20 .amdhsa_group_segment_fixed_size {total_lds_bytes}\n\
         \x20 .amdhsa_private_segment_fixed_size 0\n\
         \x20 .amdhsa_kernarg_size {AMDA_ASM_GEMM_KERNARG_BYTES}\n\
         \x20 .amdhsa_user_sgpr_count 2\n\
         \x20 .amdhsa_user_sgpr_kernarg_segment_ptr 1\n\
         \x20 .amdhsa_system_sgpr_workgroup_id_x 1\n\
         \x20 .amdhsa_system_sgpr_workgroup_id_y 1\n\
         \x20 .amdhsa_system_sgpr_workgroup_id_z 1\n\
         \x20 .amdhsa_system_vgpr_workitem_id 0\n\
         \x20 .amdhsa_wavefront_size32 1\n\
         \x20 .amdhsa_workgroup_processor_mode 1\n\
         \x20 .amdhsa_next_free_vgpr {total_vregs}\n\
         \x20 .amdhsa_next_free_sgpr 96\n\
         \x20 .amdhsa_reserve_vcc 1\n\
         \x20 .amdhsa_float_round_mode_32 0\n\
         \x20 .amdhsa_float_round_mode_16_64 0\n\
         \x20 .amdhsa_float_denorm_mode_32 3\n\
         \x20 .amdhsa_float_denorm_mode_16_64 3\n\
         \x20 .amdhsa_fp16_overflow 0\n\
         \x20 .amdhsa_memory_ordered 1\n\
         \x20 .amdhsa_forward_progress 1\n\
         \x20 .amdhsa_inst_pref_size 1\n\
         .end_amdhsa_kernel\n\n"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rdna4_asm_gemm_invariants_and_zero_global_inv() {
        let asm = emit_rdna4_asm_gemm_module();
        assert!(asm.contains(".amdgcn_target \"amdgcn-amd-amdhsa--gfx1201\""));
        assert!(asm.contains(".amdhsa_wavefront_size32 1"));
        assert!(asm.contains(".amdhsa_workgroup_processor_mode 1"));
        assert!(!asm.contains("global_inv"), "RDNA4 ASM GEMMs must emit zero global_inv");
        assert!(asm.contains("s_barrier_signal -1"));
        assert!(asm.contains("s_barrier_wait -1"));
        assert!(asm.contains("buffer_load_b128"));
        assert!(asm.contains("0x31004000"));
        assert!(asm.contains("ds_store_2addr_b64"));
        assert!(asm.contains("ds_load_b128"));
        assert!(asm.contains("v_wmma_f32_16x16x16_f16"));
        assert!(asm.contains("v_wmma_f32_16x16x16_bf16"));
        assert!(asm.contains("v_wmma_f32_16x16x16_fp8_fp8"));
        assert!(asm.contains("v_wmma_f32_16x16x16_fp8_bf8"));
        assert!(asm.contains("v_wmma_f32_16x16x16_bf8_fp8"));
        assert!(asm.contains("v_wmma_f32_16x16x16_bf8_bf8"));
        assert_eq!(rdna4_lds_bytes(AsmGemmShape::Tile256x128), 49_152);
        assert_eq!(rdna4_lds_bytes(AsmGemmShape::Tile128x128), 32_768);
        assert_eq!(rdna4_lds_bytes(AsmGemmShape::Tile128x64), 24_576);
        assert_eq!(rdna4_lds_bytes(AsmGemmShape::Tile64x64), 16_384);
        assert_eq!(rdna4_threads(AsmGemmShape::Tile256x128), 256);
        assert_eq!(rdna4_threads(AsmGemmShape::Tile128x128), 128);
        assert_eq!(rdna4_threads(AsmGemmShape::Tile128x64), 128);
        assert_eq!(rdna4_threads(AsmGemmShape::Tile64x64), 128);
        assert_eq!(rdna4_asm_gemm_kernel_metadata_list().len(), 20);
        assert!(build_reg_plan(AsmGemmShape::Tile256x128, false).total_vregs <= 240);
        assert!(build_reg_plan(AsmGemmShape::Tile128x128, false).total_vregs <= 192);
        assert!(build_reg_plan(AsmGemmShape::Tile128x64, false).total_vregs <= 144);
        assert!(build_reg_plan(AsmGemmShape::Tile256x128, true).total_vregs <= 240);
        assert!(build_reg_plan(AsmGemmShape::Tile128x128, true).total_vregs <= 192);
        assert!(build_reg_plan(AsmGemmShape::Tile128x64, true).total_vregs <= 144);
    }

    #[test]
    fn rdna4_fp8_swizzle_bijection_verified() {
        // Exhaustively verify all (row, pair, lg) map to the exact global FP8 bytes
        // for both A and B tiles with zero bank conflicts across 8 consecutive rows.
        for row in 0..16u32 {
            let swz = (row >> 1) & 3;
            let mut lds = [[0u32; 8]; 1]; // 8 x 8B slots (64B row)
            for q in 0..4u32 {
                let c_even = q * 2;
                let c_odd = q * 2 + 1;
                let (d0, d1) = if (swz & 1) != 0 {
                    (c_odd, c_even)
                } else {
                    (c_even, c_odd)
                };
                let s0 = (q & 2) ^ (swz & 2);
                let half = q & 1;
                lds[0][(s0 * 2 + half) as usize] = d0;
                lds[0][((s0 | 1) * 2 + half) as usize] = d1;
            }
            for pair in 0..2u32 {
                for lg in 0..2u32 {
                    let s = pair * 2 + lg;
                    let phys = s ^ swz;
                    let got0 = lds[0][(phys * 2) as usize];
                    let got1 = lds[0][(phys * 2 + 1) as usize];
                    assert_eq!(got0, pair * 4 + lg, "row={row} pair={pair} lg={lg} ks0");
                    assert_eq!(got1, pair * 4 + lg + 2, "row={row} pair={pair} lg={lg} ks1");
                }
            }
        }
        // Verify 0 bank conflicts on ds_load_b128 across every 8-row quarter for all (pair, lg).
        for pair in 0..2u32 {
            for lg in 0..2u32 {
                let s = pair * 2 + lg;
                for base in [0u32, 8] {
                    let mut groups = [false; 8];
                    for dr in 0..8u32 {
                        let r = base + dr;
                        let phys = s ^ ((r >> 1) & 3);
                        let g = ((r & 1) * 4 + phys) as usize;
                        assert!(!groups[g], "bank conflict at r={r} g={g}");
                        groups[g] = true;
                    }
                }
            }
        }
    }

    #[test]
    fn rdna4_asm_gemm_assembles_with_llvm_mc() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let mc_path = ["/usr/local/opt/llvm@22/bin/llvm-mc", "/opt/homebrew/opt/llvm@22/bin/llvm-mc"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
            .or_else(|| {
                std::process::Command::new("which")
                    .arg("llvm-mc")
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|_| "llvm-mc")
            });
        let Some(mc) = mc_path else {
            return;
        };
        let asm = emit_rdna4_asm_gemm_module();
        let tmp = std::env::temp_dir().join(format!("amda_rdna4_asm_test_{}.s", std::process::id()));
        let obj = tmp.with_extension("o");
        std::fs::write(&tmp, &asm).expect("write temp asm");
        let out = std::process::Command::new(mc)
            .args([
                "-triple=amdgcn-amd-amdhsa",
                "-mcpu=gfx1201",
                "-mattr=+real-true16",
                "-filetype=obj",
            ])
            .arg(&tmp)
            .arg("-o")
            .arg(&obj)
            .output()
            .expect("run llvm-mc");
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&obj);
        assert!(
            out.status.success(),
            "llvm-mc failed on gfx1201:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
