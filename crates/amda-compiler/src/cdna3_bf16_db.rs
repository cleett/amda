//! Standalone lazily-JIT-compiled CDNA3 (`gfx942`) BF16/FP16 `.s` GEMM module
//! (`; AMDA_CDNA3_BF16_DB_MODULE v6`, **`+0 B` `core_builtin.amda-aot` growth**).
//!
//! Assembles purely via `llvm-mc` + `ld.lld` (no `opt`/`llc`) and caches on disk in
//! [`crate::ArtifactCache`], sharing the exact 120-byte kernarg ABI
//! ([`amda_asm_gemm_kernel_args`]) with [`crate::cdna3_asm_gemm`].
//!
//! Emits 12 (`BK=128B`/`64B`) BF16/FP16 kernels:
//! * `amda_db_gemm_128x112_{f16,bf16}{,_nn}`: `4`-wave (`256` threads, `4×1`), `BK=128B`,
//!   double-buffered `64 KiB` LDS (`2 × 32 KiB`, `1 WG/CU`, `1 s_barrier/iter`), `PGR3` (`vmcnt(8)`),
//!   `304/304` WGs (`100.0%` CU fill, `split_k = 1`) on `2048×2048`, `208` VGPRs, `56` AGPRs.
//! * `amda_db_gemm_256x160_{f16,bf16}{,_nn}`: `8`-wave (`512` threads, `4×2`), `BK=64B`,
//!   double-buffered `64 KiB` LDS (`2 × 32 KiB`, `1 WG/CU`, `1 s_barrier/iter`), `PGR3` (`vmcnt(4/6)`),
//!   `286/288` WGs (`94.7%` CU fill on `5632×2048` / `2048×5632`), `196` VGPRs, `80` AGPRs.
//! * `amda_db_gemm_128x96_{f16,bf16}{,_nn}`: `8`-wave (`512` threads, `4×2`), `BK=64B`,
//!   double-buffered `32 KiB` LDS (`2 × 16 KiB`, `2 WGs/CU` = `608` slots on 304 CUs,
//!   `1 s_barrier/iter`), `PGR3` (`vmcnt(2/3)`), `104` VGPRs, `24` AGPRs.

use crate::cdna3_asm_gemm::{
    amda_asm_gemm_kernel_args, emit_vgpr_udiv_rem, interleave_ops, AsmGemmDtype,
    AMDA_ASM_GEMM_KERNARG_BYTES,
};
use amda_elf::KernelMetadata;
use std::fmt::Write as _;

/// Sentinel prefix passed to `cuModuleLoadData` to request the standalone CDNA3 BF16/FP16 module.
pub const CDNA3_BF16_DB_MODULE_SENTINEL: &str = "; AMDA_CDNA3_BF16_DB_MODULE";
/// Versioned cache key tag for [`crate::ArtifactCache`].
pub const CDNA3_BF16_DB_CACHE_TAG: &[u8] = b"; AMDA_CDNA3_BF16_DB_MODULE v7";
/// Number of kernels exported by [`emit_cdna3_bf16_db_module`].
pub const CDNA3_BF16_DB_KERNEL_COUNT: usize = 12;
/// Maximum static LDS reserved across kernels in this module (`2 × 32 KiB = 64 KiB`).
pub const CDNA3_BF16_DB_LDS_BYTES: u32 = 65_536;

/// Returns `true` when `data` begins with [`CDNA3_BF16_DB_MODULE_SENTINEL`].
pub fn is_cdna3_bf16_db_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .strip_suffix(&[0])
        .unwrap_or(data)
        .trim_ascii_start();
    trimmed.starts_with(CDNA3_BF16_DB_MODULE_SENTINEL.as_bytes())
}

/// Supported standalone CDNA3 BF16/FP16 tile shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cdna3DbShape {
    Tile128x112,
    Tile256x160,
    Tile128x96,
}

impl Cdna3DbShape {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Tile128x112 => "128x112",
            Self::Tile256x160 => "256x160",
            Self::Tile128x96 => "128x96",
        }
    }

    pub const fn bm(self) -> u32 {
        match self {
            Self::Tile128x112 | Self::Tile128x96 => 128,
            Self::Tile256x160 => 256,
        }
    }

    pub const fn bn(self) -> u32 {
        match self {
            Self::Tile128x112 => 112,
            Self::Tile256x160 => 160,
            Self::Tile128x96 => 96,
        }
    }

    pub const fn bk_bytes(self) -> u32 {
        match self {
            Self::Tile128x112 => 128,
            Self::Tile256x160 | Self::Tile128x96 => 64,
        }
    }

    pub const fn wave_m(self) -> u32 {
        4
    }

    pub const fn wave_n(self) -> u32 {
        match self {
            Self::Tile128x112 => 1,
            Self::Tile256x160 | Self::Tile128x96 => 2,
        }
    }

    pub const fn threads(self) -> u32 {
        self.wave_m() * self.wave_n() * 64
    }

    pub const fn wave_tile_m(self) -> u32 {
        self.bm() / self.wave_m()
    }

    pub const fn wave_tile_n(self) -> u32 {
        self.bn() / self.wave_n()
    }

    pub const fn m_subtiles(self) -> u32 {
        self.wave_tile_m() / 16
    }

    pub const fn n_subtiles(self) -> u32 {
        self.wave_tile_n() / 16
    }

    pub const fn acc_regs(self) -> u32 {
        self.m_subtiles() * self.n_subtiles() * 4
    }

    pub const fn k_pairs(self) -> u32 {
        self.bk_bytes() / 64
    }

    pub const fn is_double_buffered(self) -> bool {
        true
    }

    pub const fn gld_slots(self) -> u32 {
        2
    }

    pub const fn accum_offset(self) -> u32 {
        match self {
            Self::Tile128x112 => 152,
            Self::Tile256x160 => 116,
            Self::Tile128x96 => 80,
        }
    }

    pub const fn total_vregs(self) -> u32 {
        self.accum_offset() + self.acc_regs()
    }

    pub const fn stage_bytes(self) -> u32 {
        let step_rows = self.threads() / (self.bk_bytes() / 16);
        (self.bm() + self.bn().next_multiple_of(step_rows)) * self.bk_bytes()
    }

    pub const fn lds_bytes(self) -> u32 {
        self.stage_bytes() * if self.is_double_buffered() { 2 } else { 1 }
    }

    pub const fn sb_off(self) -> u32 {
        self.bm() * self.bk_bytes()
    }
}

/// Returns the canonical symbol name for `(shape, dtype, is_nn)`.
pub fn cdna3_bf16_db_kernel_name(
    shape: Cdna3DbShape,
    dtype: AsmGemmDtype,
    is_nn: bool,
) -> String {
    if is_nn {
        format!("amda_db_gemm_{}_{}_nn", shape.tag(), dtype.suffix())
    } else {
        format!("amda_db_gemm_{}_{}", shape.tag(), dtype.suffix())
    }
}

/// Canonical `(shape, dtype, is_nn)` kernel list (12 kernels).
pub const CDNA3_BF16_DB_VARIANTS: [(Cdna3DbShape, AsmGemmDtype, bool); CDNA3_BF16_DB_KERNEL_COUNT] = [
    (Cdna3DbShape::Tile128x112, AsmGemmDtype::F16, false),
    (Cdna3DbShape::Tile128x112, AsmGemmDtype::Bf16, false),
    (Cdna3DbShape::Tile128x112, AsmGemmDtype::F16, true),
    (Cdna3DbShape::Tile128x112, AsmGemmDtype::Bf16, true),
    (Cdna3DbShape::Tile256x160, AsmGemmDtype::F16, false),
    (Cdna3DbShape::Tile256x160, AsmGemmDtype::Bf16, false),
    (Cdna3DbShape::Tile256x160, AsmGemmDtype::F16, true),
    (Cdna3DbShape::Tile256x160, AsmGemmDtype::Bf16, true),
    (Cdna3DbShape::Tile128x96, AsmGemmDtype::F16, false),
    (Cdna3DbShape::Tile128x96, AsmGemmDtype::Bf16, false),
    (Cdna3DbShape::Tile128x96, AsmGemmDtype::F16, true),
    (Cdna3DbShape::Tile128x96, AsmGemmDtype::Bf16, true),
];

/// Returns [`KernelMetadata`] entries for all 8 standalone CDNA3 BF16/FP16 kernels.
pub fn cdna3_bf16_db_kernel_metadata_list() -> Vec<KernelMetadata> {
    let args = amda_asm_gemm_kernel_args();
    CDNA3_BF16_DB_VARIANTS
        .iter()
        .map(|&(shape, dtype, is_nn)| {
            let name = cdna3_bf16_db_kernel_name(shape, dtype, is_nn);
            KernelMetadata {
                symbol: format!("{name}.kd"),
                name,
                kernarg_segment_size: AMDA_ASM_GEMM_KERNARG_BYTES,
                group_segment_fixed_size: shape.lds_bytes(),
                private_segment_fixed_size: 0,
                wavefront_size: 64,
                max_flat_workgroup_size: shape.threads(),
                args: args.clone(),
            }
        })
        .collect()
}

/// Emits complete `gfx942` AMDGPU assembly for all 8 standalone BF16/FP16 GEMM kernels.
pub fn emit_cdna3_bf16_db_module() -> String {
    let mut out = String::with_capacity(256 * 1024);
    out.push_str(".amdgcn_target \"amdgcn-amd-amdhsa--gfx942\"\n");
    for (idx, &(shape, dtype, is_nn)) in CDNA3_BF16_DB_VARIANTS.iter().enumerate() {
        emit_single_db_kernel(&mut out, idx, shape, dtype, is_nn);
    }
    // Standard CDNA3 `s_nop 0` trailing prefetch cushion after `.text`.
    out.push_str("  .text\n  .p2alignl 6, 0xbf800000\n  .fill 256, 4, 0xbf800000\n");
    out
}

fn emit_single_db_kernel(
    out: &mut String,
    kid: usize,
    shape: Cdna3DbShape,
    dtype: AsmGemmDtype,
    is_nn: bool,
) {
    debug_assert!(matches!(dtype, AsmGemmDtype::F16 | AsmGemmDtype::Bf16));
    let name = cdna3_bf16_db_kernel_name(shape, dtype, is_nn);
    let lpfx = format!(".Ldb{kid}");
    let bm = shape.bm();
    let bn = shape.bn();
    let bk_bytes = shape.bk_bytes();
    let bk_shift = bk_bytes.trailing_zeros();
    let bk_elems = bk_bytes / 2;
    let bk_elems_shift = bk_elems.trailing_zeros();
    let bm_shift = bm.trailing_zeros();
    let threads = shape.threads();
    let chunks_per_row = bk_bytes / 16;
    let chunks_shift = chunks_per_row.trailing_zeros();
    let step_rows = threads / chunks_per_row;
    let is_nn_bk64 = is_nn && bk_bytes == 64;
    let a_chunks = if is_nn_bk64 {
        bm / 64 // 4 for Tile256x160 (4x dwordx2), 2 for Tile128x96 (2x dwordx2)
    } else {
        bm / step_rows
    };
    let a_reg_per_chunk = if is_nn_bk64 { 2u32 } else { 4u32 };
    let b_chunks = bn.div_ceil(step_rows);
    let total_gld = a_chunks + b_chunks;
    let b_tail_rows = bn % step_rows;
    let m_sub = shape.m_subtiles();
    let n_sub = shape.n_subtiles();
    let k_pairs = shape.k_pairs();
    let wave_m_mask = shape.wave_m() - 1;
    let wave_m_shift = shape.wave_m().trailing_zeros();
    let acc_regs = shape.acc_regs();
    let accum_off = shape.accum_offset();
    let total_vregs = shape.total_vregs();
    let lds_bytes = shape.lds_bytes();
    let sb_off = shape.sb_off();
    let wtm = shape.wave_tile_m();
    let wtn = shape.wave_tile_n();

    let gld_a_voff_base = 2u32;
    let gld_b_voff_base = gld_a_voff_base + a_chunks;
    let rd_lds_a_base = gld_b_voff_base + b_chunks;
    let rd_lds_b_base = rd_lds_a_base + k_pairs;
    let ds_a_base = rd_lds_b_base + k_pairs;
    let ds_a_kxor = ds_a_base + 1;
    let gld0_base = (ds_a_kxor + 1).next_multiple_of(4);
    let gld_slot_regs = a_chunks * a_reg_per_chunk + b_chunks * 4;
    let op_base = gld0_base + shape.gld_slots() * gld_slot_regs;
    let pair_a_regs = m_sub * 4;
    let pair_b_regs = n_sub * 4;
    let pair_stride = pair_a_regs + pair_b_regs;
    let stage_bytes = shape.stage_bytes();
    debug_assert!(op_base + 2 * pair_stride <= accum_off);
    debug_assert!(accum_off.is_multiple_of(4) && accum_off >= 80 && total_vregs <= 256);

    let _ = writeln!(
        out,
        ".text\n\
         .globl {name}\n\
         .p2align 8\n\
         .type {name},@function\n\
         {name}:"
    );

    out.push_str(
        "  s_mov_b64 s[48:49], exec\n\
         \x20 s_load_dwordx8 s[16:23], s[0:1], 0x0\n\
         \x20 s_load_dwordx4 s[24:27], s[0:1], 0x20\n\
         \x20 s_load_dwordx8 s[28:35], s[0:1], 0x30\n\
         \x20 s_load_dwordx4 s[36:39], s[0:1], 0x50\n\
         \x20 s_load_dwordx4 s[40:43], s[0:1], 0x60\n\
         \x20 s_load_dwordx2 s[84:85], s[0:1], 0x70\n",
    );
    for a in 0..acc_regs {
        let _ = writeln!(out, "  v_accvgpr_write_b32 a{a}, 0");
    }
    out.push_str("  s_waitcnt lgkmcnt(0)\n");

    let _ = write!(
        out,
        "  s_cmp_eq_u32 s28, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s29, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s30, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n"
    );

    // Optional batch pointer offset (`s4 = workgroup_id.z`).
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s4, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_no_batch\n\
         \x20 v_mov_b32_e32 v14, s4\n\
         \x20 v_mov_b32_e32 v15, s38\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 v_mul_lo_u32 v18, v14, s39\n\
         \x20 v_add_u32_e32 v17, v17, v18\n\
         \x20 v_add_co_u32 v16, vcc, s16, v16\n\
         \x20 v_mov_b32_e32 v18, s17\n\
         \x20 v_addc_co_u32 v17, vcc, v18, v17, vcc\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s16, v16\n\
         \x20 v_readfirstlane_b32 s17, v17\n\
         \x20 v_mov_b32_e32 v15, s40\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 v_mul_lo_u32 v18, v14, s41\n\
         \x20 v_add_u32_e32 v17, v17, v18\n\
         \x20 v_add_co_u32 v16, vcc, s18, v16\n\
         \x20 v_mov_b32_e32 v18, s19\n\
         \x20 v_addc_co_u32 v17, vcc, v18, v17, vcc\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s18, v16\n\
         \x20 v_readfirstlane_b32 s19, v17\n\
         \x20 s_mov_b32 s68, 2\n\
         \x20 s_cmp_eq_u32 s35, 1\n\
         \x20 s_cselect_b32 s68, 4, s68\n\
         \x20 v_mov_b32_e32 v15, s42\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 v_mul_lo_u32 v18, v14, s43\n\
         \x20 v_add_u32_e32 v17, v17, v18\n\
         \x20 v_mov_b32_e32 v19, s68\n\
         \x20 v_mul_lo_u32 v20, v16, v19\n\
         \x20 v_mul_hi_u32 v21, v16, v19\n\
         \x20 v_mul_lo_u32 v22, v17, v19\n\
         \x20 v_add_u32_e32 v21, v21, v22\n\
         \x20 v_add_co_u32 v20, vcc, s20, v20\n\
         \x20 v_mov_b32_e32 v22, s21\n\
         \x20 v_addc_co_u32 v21, vcc, v22, v21, vcc\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s20, v20\n\
         \x20 v_readfirstlane_b32 s21, v21\n\
         {lpfx}_no_batch:\n"
    );

    let _ = write!(
        out,
        "  s_add_u32 s68, s28, {}\n\
         \x20 s_lshr_b32 s68, s68, {bm_shift}\n",
        bm - 1
    );
    if bn.is_power_of_two() {
        let bn_shift = bn.trailing_zeros();
        let _ = write!(
            out,
            "  s_add_u32 s69, s29, {}\n\
             \x20 s_lshr_b32 s69, s69, {bn_shift}\n",
            bn - 1
        );
    } else {
        let _ = write!(
            out,
            "  s_add_u32 s69, s29, {}\n\
             \x20 s_mov_b32 s79, {bn}\n\
             \x20 v_mov_b32_e32 v14, s69\n\
             \x20 v_mov_b32_e32 v15, s79\n",
            bn - 1
        );
        emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
        out.push_str("  v_readfirstlane_b32 s69, v16\n  s_nop 1\n");
    }
    let _ = write!(
        out,
        "  s_mul_i32 s70, s68, s69\n\
         \x20 s_cmp_ge_u32 s2, s70\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_mov_b32 s71, s2\n\
         \x20 s_cmp_lt_u32 s70, 64\n\
         \x20 s_cbranch_scc1 {lpfx}_no_xcd\n\
         \x20 s_and_b32 s72, s2, 7\n\
         \x20 s_lshr_b32 s73, s2, 3\n\
         \x20 s_lshr_b32 s74, s70, 3\n\
         \x20 s_and_b32 s75, s70, 7\n\
         \x20 s_min_u32 s76, s72, s75\n\
         \x20 s_mul_i32 s77, s72, s74\n\
         \x20 s_add_u32 s77, s77, s76\n\
         \x20 s_add_u32 s71, s77, s73\n\
         {lpfx}_no_xcd:\n\
         \x20 s_lshl_b32 s72, s68, 3\n\
         \x20 v_mov_b32_e32 v14, s71\n\
         \x20 v_mov_b32_e32 v15, s72\n"
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    out.push_str(
        "  v_readfirstlane_b32 s73, v16\n\
         \x20 v_readfirstlane_b32 s74, v17\n\
         \x20 s_lshl_b32 s75, s73, 3\n\
         \x20 s_sub_u32 s76, s69, s75\n\
         \x20 s_min_u32 s76, s76, 8\n\
         \x20 s_nop 1\n\
         \x20 v_mov_b32_e32 v14, s74\n\
         \x20 v_mov_b32_e32 v15, s76\n",
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s77, v16\n\
         \x20 v_readfirstlane_b32 s78, v17\n\
         \x20 s_nop 1\n\
         \x20 s_add_u32 s78, s75, s78\n\
         \x20 s_mul_i32 s45, s77, {bm}\n\
         \x20 s_mul_i32 s46, s78, {bn}\n\
         \x20 s_add_u32 s71, s30, {}\n\
         \x20 s_lshr_b32 s71, s71, {bk_elems_shift}\n\
         \x20 s_cmp_eq_u32 s71, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_mov_b32 s44, 0\n\
         \x20 s_mov_b32 s55, 0\n\
         \x20 s_mov_b32 s56, s71\n",
        bk_elems - 1
    );
    if is_nn {
        let _ = write!(
            out,
            "  s_mov_b32 s54, 0\n\
             \x20 s_lshl_b32 s59, s31, {bk_elems_shift}\n\
             \x20 s_mov_b32 s86, 0x05040100\n\
             \x20 s_mov_b32 s87, 0x07060302\n"
        );
    }
    let _ = write!(
        out,
        "  s_cmp_le_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_sk_done\n\
         \x20 s_mov_b32 s44, s3\n\
         \x20 v_mov_b32_e32 v14, s71\n\
         \x20 v_mov_b32_e32 v15, s36\n"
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
         \x20 s_lshl_b32 s55, s75, {bk_shift}\n"
    );
    if is_nn {
        let _ = write!(
            out,
            "  s_lshl_b32 s79, s75, {bk_elems_shift}\n\
             \x20 s_mul_i32 s54, s79, s31\n"
        );
    }
    let _ = writeln!(out, "{lpfx}_sk_done:");

    let a_srd_dim = if is_nn { "s30" } else { "s28" };
    let _ = write!(
        out,
        "  s_and_b32 s60, s16, -1\n\
         \x20 s_and_b32 s61, s17, 0xffff\n\
         \x20 s_mul_i32 s62, {a_srd_dim}, s31\n\
         \x20 s_mov_b32 s63, 0x20000\n\
         \x20 s_and_b32 s64, s18, -1\n\
         \x20 s_and_b32 s65, s19, 0xffff\n\
         \x20 s_mul_i32 s66, s29, s32\n\
         \x20 s_mov_b32 s67, 0x20000\n\
         \x20 s_mov_b32 s52, 0xffff0000\n\
         \x20 s_mov_b32 s58, 0x7fc00000\n"
    );

    let t0 = gld0_base;
    let t1 = gld0_base + 1;
    let t2 = gld0_base + 2;
    let t3 = gld0_base + 3;
    let t4 = gld0_base + 4;
    let t5 = gld0_base + 5;
    let t6 = gld0_base + 6;
    let chunk_mask = chunks_per_row - 1;
    if bk_bytes == 64 {
        let _ = write!(
            out,
            "  v_lshrrev_b32_e32 v{t0}, {chunks_shift}, v0\n\
             \x20 v_and_b32_e32 v{t1}, {chunk_mask}, v0\n\
             \x20 v_lshrrev_b32_e32 v{t2}, 1, v{t0}\n\
             \x20 v_and_b32_e32 v{t2}, 3, v{t2}\n\
             \x20 v_xor_b32_e32 v{t2}, v{t1}, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t2}, 4, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, {bk_shift}, v{t0}\n\
             \x20 v_or_b32_e32 v1, v{t3}, v{t2}\n"
        );
    } else {
        let _ = write!(
            out,
            "  v_lshrrev_b32_e32 v{t0}, {chunks_shift}, v0\n\
             \x20 v_and_b32_e32 v{t1}, {chunk_mask}, v0\n\
             \x20 v_and_b32_e32 v{t2}, 7, v{t0}\n\
             \x20 v_xor_b32_e32 v{t2}, v{t1}, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t2}, 4, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, {bk_shift}, v{t0}\n\
             \x20 v_or_b32_e32 v1, v{t3}, v{t2}\n"
        );
    }
    let _ = writeln!(out, "  v_lshlrev_b32_e32 v{t1}, 4, v{t1}");

    if is_nn_bk64 {
        // Coalesced `buffer_load_dwordx2` (4 contiguous M elems x `a_chunks` K-rows per thread):
        //   Tile256x160 (`a_chunks=4`): m_grp=tid&63, k_grp=tid>>6, chunk16=k_grp>>1, sub=(k_grp&1)*8
        //   Tile128x96  (`a_chunks=2`): m_grp=tid&31, k_grp=tid>>5, chunk16=k_grp>>2, sub=(k_grp&3)*4
        let m_grp_mask = (bm / 4) - 1;
        let k_grp_shift = (bm / 4).trailing_zeros();
        let k_row_shift = a_chunks.trailing_zeros();
        let c16_shift = 3 - k_row_shift; // 1 for a_chunks=4 (8 B), 2 for a_chunks=2 (4 B)
        let sub_mask = (1u32 << c16_shift) - 1;
        let sub_shift = if a_chunks == 4 { 3u32 } else { 2u32 };
        let _ = write!(
            out,
            "  v_and_b32_e32 v{t2}, {m_grp_mask}, v0\n\
             \x20 v_lshrrev_b32_e32 v{t3}, {k_grp_shift}, v0\n\
             \x20 v_lshlrev_b32_e32 v{t4}, 2, v{t2}\n\
             \x20 v_lshrrev_b32_e32 v{t5}, {c16_shift}, v{t3}\n\
             \x20 v_and_b32_e32 v{t6}, {sub_mask}, v{t3}\n\
             \x20 v_lshlrev_b32_e32 v{t6}, {sub_shift}, v{t6}\n\
             \x20 v_lshrrev_b32_e32 v{ds_a_kxor}, 1, v{t4}\n\
             \x20 v_and_b32_e32 v{ds_a_kxor}, 3, v{ds_a_kxor}\n\
             \x20 v_lshrrev_b32_e32 v{t2}, 3, v{t4}\n\
             \x20 v_and_b32_e32 v{t2}, 3, v{t2}\n\
             \x20 v_xor_b32_e32 v{ds_a_kxor}, v{ds_a_kxor}, v{t2}\n\
             \x20 v_xor_b32_e32 v{t5}, v{t5}, v{ds_a_kxor}\n\
             \x20 v_lshlrev_b32_e32 v{t5}, 4, v{t5}\n\
             \x20 v_or_b32_e32 v{t5}, v{t5}, v{t6}\n\
             \x20 v_lshlrev_b32_e32 v{t6}, 6, v{t4}\n\
             \x20 v_or_b32_e32 v{ds_a_base}, v{t6}, v{t5}\n\
             \x20 v_add_u32_e32 v{t4}, s45, v{t4}\n\
             \x20 v_cmp_lt_u32_e64 s[50:51], v{t4}, s28\n\
             \x20 v_lshlrev_b32_e32 v{t4}, 1, v{t4}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, {k_row_shift}, v{t3}\n\
             \x20 v_mul_lo_u32 v{t5}, v{t3}, s31\n\
             \x20 v_add_u32_e32 v{t5}, v{t5}, v{t4}\n\
             \x20 v_mov_b32_e32 v{t6}, s62\n"
        );
        for c in 0..a_chunks {
            let vdst = gld_a_voff_base + c;
            if c == 0 {
                let _ = writeln!(out, "  v_cndmask_b32_e64 v{vdst}, v{t6}, v{t5}, s[50:51]");
            } else {
                let _ = write!(
                    out,
                    "  v_add_u32_e32 v{t5}, s31, v{t5}\n\
                     \x20 v_cndmask_b32_e64 v{vdst}, v{t6}, v{t5}, s[50:51]\n"
                );
            }
        }
    } else if is_nn {
        debug_assert_eq!(a_chunks, 4);
        // Native NN (`ta=0`) matching cdna3_asm_gemm for BK=128B, a_chunks=4:
        // Tile128x128 (256t, bm=128): m_hi_bits=1, k_hi_shift=5.
        // Tile256x160 (512t, bm=256): m_hi_bits=2, k_hi_shift=6.
        let m_hi_count = bm / 64;
        let m_hi_bits = m_hi_count.trailing_zeros();
        let m_hi_mask = m_hi_count - 1;
        let k_hi_shift = 4 + m_hi_bits;
        let _ = write!(
            out,
            "  v_and_b32_e32 v{t2}, 7, v0\n\
             \x20 v_lshrrev_b32_e32 v{t3}, 3, v0\n\
             \x20 v_and_b32_e32 v{t3}, 1, v{t3}\n\
             \x20 v_lshrrev_b32_e32 v{t4}, 4, v0\n\
             \x20 v_and_b32_e32 v{t4}, {m_hi_mask}, v{t4}\n\
             \x20 v_lshlrev_b32_e32 v{t4}, 3, v{t4}\n\
             \x20 v_or_b32_e32 v{t4}, v{t4}, v{t2}\n\
             \x20 v_lshrrev_b32_e32 v{t5}, {k_hi_shift}, v0\n\
             \x20 v_lshlrev_b32_e32 v{t6}, 1, v{t5}\n\
             \x20 v_or_b32_e32 v{t6}, v{t6}, v{t3}\n\
             \x20 v_lshlrev_b32_e32 v{t6}, 2, v{t6}\n\
             \x20 v_xor_b32_e32 v{ds_a_kxor}, v{t5}, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t5}, 10, v{t4}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, 3, v{t3}\n\
             \x20 v_or_b32_e32 v{ds_a_base}, v{t5}, v{t3}\n\
             \x20 v_lshlrev_b32_e32 v{t5}, 4, v{ds_a_kxor}\n\
             \x20 v_or_b32_e32 v{ds_a_base}, v{ds_a_base}, v{t5}\n\
             \x20 v_lshlrev_b32_e32 v{t4}, 3, v{t4}\n\
             \x20 v_add_u32_e32 v{t4}, s45, v{t4}\n\
             \x20 v_cmp_lt_u32_e64 s[50:51], v{t4}, s28\n\
             \x20 v_lshlrev_b32_e32 v{t4}, 1, v{t4}\n\
             \x20 v_mul_lo_u32 v{t5}, v{t6}, s31\n\
             \x20 v_add_u32_e32 v{t5}, v{t5}, v{t4}\n\
             \x20 v_mov_b32_e32 v{t6}, s62\n"
        );
        for c in 0..a_chunks {
            let vdst = gld_a_voff_base + c;
            if c == 0 {
                let _ = writeln!(out, "  v_cndmask_b32_e64 v{vdst}, v{t6}, v{t5}, s[50:51]");
            } else {
                let _ = write!(
                    out,
                    "  v_add_u32_e32 v{t5}, s31, v{t5}\n\
                     \x20 v_cndmask_b32_e64 v{vdst}, v{t6}, v{t5}, s[50:51]\n"
                );
            }
        }
    } else {
        for c in 0..a_chunks {
            let roff = c * step_rows;
            let _ = write!(
                out,
                "  v_add_u32_e32 v{t2}, s45, v{t0}\n\
                 \x20 v_add_u32_e32 v{t2}, {roff}, v{t2}\n\
                 \x20 v_mul_lo_u32 v{t2}, v{t2}, s31\n\
                 \x20 v_add_u32_e32 v{}, v{t2}, v{t1}\n",
                gld_a_voff_base + c
            );
        }
    }
    for c in 0..b_chunks {
        let roff = c * step_rows;
        let _ = write!(
            out,
            "  v_add_u32_e32 v{t2}, s46, v{t0}\n\
             \x20 v_add_u32_e32 v{t2}, {roff}, v{t2}\n\
             \x20 v_mul_lo_u32 v{t2}, v{t2}, s32\n\
             \x20 v_add_u32_e32 v{}, v{t2}, v{t1}\n",
            gld_b_voff_base + c
        );
        if b_tail_rows != 0 && c + 1 == b_chunks {
            let _ = write!(
                out,
                "  s_mov_b32 s79, {b_tail_rows}\n\
                 \x20 v_cmp_lt_u32_e64 s[50:51], v{t0}, s79\n\
                 \x20 v_mov_b32_e32 v{t3}, s66\n\
                 \x20 v_cndmask_b32_e64 v{}, v{t3}, v{}, s[50:51]\n",
                gld_b_voff_base + c,
                gld_b_voff_base + c
            );
        }
    }

    // LDS read coordinates for 16x16 (`l16, lg`).
    let _ = write!(
        out,
        "  v_lshrrev_b32_e32 v{t4}, 6, v0\n\
         \x20 v_and_b32_e32 v{t5}, 63, v0\n\
         \x20 v_and_b32_e32 v{t6}, 15, v{t5}\n\
         \x20 v_lshrrev_b32_e32 v{t5}, 4, v{t5}\n\
         \x20 v_and_b32_e32 v{t0}, {wave_m_mask}, v{t4}\n\
         \x20 v_lshrrev_b32_e32 v{t1}, {wave_m_shift}, v{t4}\n\
         \x20 s_mov_b32 s78, {wtm}\n\
         \x20 s_mov_b32 s79, {wtn}\n\
         \x20 v_mul_lo_u32 v{t0}, s78, v{t0}\n\
         \x20 v_mul_lo_u32 v{t1}, s79, v{t1}\n\
         \x20 v_add_u32_e32 v{t0}, v{t0}, v{t6}\n\
         \x20 v_add_u32_e32 v{t1}, v{t1}, v{t6}\n"
    );
    if is_nn {
        if bk_bytes == 64 {
            let _ = write!(
                out,
                "  v_lshrrev_b32_e32 v{t4}, 3, v{t6}\n\
                 \x20 v_and_b32_e32 v{t4}, 3, v{t4}\n"
            );
        } else {
            let _ = write!(
                out,
                "  v_lshrrev_b32_e32 v{t4}, 3, v{t0}\n\
                 \x20 v_and_b32_e32 v{t4}, 7, v{t4}\n"
            );
        }
    }
    let _ = write!(
        out,
        "  v_lshlrev_b32_e32 v{t0}, {bk_shift}, v{t0}\n\
         \x20 v_lshlrev_b32_e32 v{t1}, {bk_shift}, v{t1}\n"
    );
    if bk_bytes == 64 {
        let _ = writeln!(
            out,
            "  v_lshrrev_b32_e32 v{t2}, 1, v{t6}\n\
             \x20 v_and_b32_e32 v{t2}, 3, v{t2}"
        );
    } else {
        let _ = writeln!(out, "  v_and_b32_e32 v{t2}, 7, v{t6}");
    }
    if is_nn {
        let _ = writeln!(out, "  v_xor_b32_e32 v{t4}, v{t2}, v{t4}");
    }
    for pair in 0..k_pairs {
        let p_off = pair * 4;
        if is_nn {
            let _ = write!(
                out,
                "  v_add_u32_e32 v{t3}, {p_off}, v{t5}\n\
                 \x20 v_xor_b32_e32 v{t6}, v{t3}, v{t4}\n\
                 \x20 v_lshlrev_b32_e32 v{t6}, 4, v{t6}\n\
                 \x20 v_add_u32_e32 v{}, v{t0}, v{t6}\n\
                 \x20 v_xor_b32_e32 v{t3}, v{t3}, v{t2}\n\
                 \x20 v_lshlrev_b32_e32 v{t3}, 4, v{t3}\n\
                 \x20 v_add_u32_e32 v{}, v{t1}, v{t3}\n",
                rd_lds_a_base + pair,
                rd_lds_b_base + pair
            );
        } else {
            let _ = write!(
                out,
                "  v_add_u32_e32 v{t3}, {p_off}, v{t5}\n\
                 \x20 v_xor_b32_e32 v{t3}, v{t3}, v{t2}\n\
                 \x20 v_lshlrev_b32_e32 v{t3}, 4, v{t3}\n\
                 \x20 v_add_u32_e32 v{}, v{t0}, v{t3}\n\
                 \x20 v_add_u32_e32 v{}, v{t1}, v{t3}\n",
                rd_lds_a_base + pair,
                rd_lds_b_base + pair
            );
        }
    }

    let a_soff = if is_nn { "s54" } else { "s55" };
    let emit_advance = |out: &mut String| {
        let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
        if is_nn {
            out.push_str("  s_add_u32 s54, s54, s59\n");
        }
    };
    let gld_ops = |gslot: u32| -> Vec<String> {
        let gbase = gld0_base + gslot * gld_slot_regs;
        let mut ops = Vec::with_capacity(total_gld as usize);
        if is_nn_bk64 {
            for c in 0..a_chunks {
                let vdst = gbase + c * 2;
                ops.push(format!(
                    "  buffer_load_dwordx2 v[{vdst}:{}], v{}, s[60:63], {a_soff} offen\n",
                    vdst + 1,
                    gld_a_voff_base + c
                ));
            }
        } else {
            for c in 0..a_chunks {
                let vdst = gbase + c * 4;
                ops.push(format!(
                    "  buffer_load_dwordx4 v[{vdst}:{}], v{}, s[60:63], {a_soff} offen\n",
                    vdst + 3,
                    gld_a_voff_base + c
                ));
            }
        }
        for c in 0..b_chunks {
            let vdst = gbase + a_chunks * a_reg_per_chunk + c * 4;
            ops.push(format!(
                "  buffer_load_dwordx4 v[{vdst}:{}], v{}, s[64:67], s55 offen\n",
                vdst + 3,
                gld_b_voff_base + c
            ));
        }
        ops
    };

    let dsw_ops = |gslot: u32, lds_base: u32, scratch_slot: u32| -> Vec<String> {
        let gbase = gld0_base + gslot * gld_slot_regs;
        let mut ops = Vec::with_capacity(total_gld as usize + 4);
        if is_nn_bk64 {
            for c in 0..b_chunks {
                let vsrc = gbase + a_chunks * a_reg_per_chunk + c * 4;
                let off = lds_base + sb_off + c * step_rows * bk_bytes;
                ops.push(format!(
                    "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}\n",
                    vsrc + 3
                ));
            }
            let scr = op_base + scratch_slot * pair_stride;
            let pt0 = scr;
            let pt1 = scr + 1;
            let pt2 = scr + 2;
            let pt3 = scr + 3;
            let paddr = scr + 4;
            if a_chunks == 4 {
                // 4x4 transpose per thread (`Tile256x160`): 4x ds_write_b64 (8 B aligned)
                let (g0, g1, g2, g3, g4, g5, g6, g7) = (
                    gbase, gbase + 1, gbase + 2, gbase + 3, gbase + 4, gbase + 5, gbase + 6, gbase + 7,
                );
                let o0 = lds_base;
                let o1 = lds_base + bk_bytes;
                let o2 = lds_base + 2 * bk_bytes;
                let o3 = lds_base + 3 * bk_bytes;
                ops.push(format!(
                    "  v_perm_b32 v{pt0}, v{g2}, v{g0}, s86\n\
                     \x20 v_perm_b32 v{pt1}, v{g6}, v{g4}, s86\n\
                     \x20 ds_write_b64 v{ds_a_base}, v[{pt0}:{pt1}] offset:{o0}\n"
                ));
                ops.push(format!(
                    "  v_perm_b32 v{pt2}, v{g2}, v{g0}, s87\n\
                     \x20 v_perm_b32 v{pt3}, v{g6}, v{g4}, s87\n\
                     \x20 ds_write_b64 v{ds_a_base}, v[{pt2}:{pt3}] offset:{o1}\n"
                ));
                ops.push(format!(
                    "  v_xor_b32_e32 v{paddr}, 16, v{ds_a_base}\n\
                     \x20 v_perm_b32 v{pt0}, v{g3}, v{g1}, s86\n\
                     \x20 v_perm_b32 v{pt1}, v{g7}, v{g5}, s86\n\
                     \x20 ds_write_b64 v{paddr}, v[{pt0}:{pt1}] offset:{o2}\n"
                ));
                ops.push(format!(
                    "  v_perm_b32 v{pt2}, v{g3}, v{g1}, s87\n\
                     \x20 v_perm_b32 v{pt3}, v{g7}, v{g5}, s87\n\
                     \x20 ds_write_b64 v{paddr}, v[{pt2}:{pt3}] offset:{o3}\n"
                ));
            } else {
                // 2x4 transpose per thread (`Tile128x96`): 4x ds_write_b32 (4 B aligned)
                let (g0, g1, g2, g3) = (gbase, gbase + 1, gbase + 2, gbase + 3);
                let o0 = lds_base;
                let o1 = lds_base + bk_bytes;
                let o2 = lds_base + 2 * bk_bytes;
                let o3 = lds_base + 3 * bk_bytes;
                ops.push(format!(
                    "  v_perm_b32 v{pt0}, v{g2}, v{g0}, s86\n\
                     \x20 ds_write_b32 v{ds_a_base}, v{pt0} offset:{o0}\n"
                ));
                ops.push(format!(
                    "  v_perm_b32 v{pt1}, v{g2}, v{g0}, s87\n\
                     \x20 ds_write_b32 v{ds_a_base}, v{pt1} offset:{o1}\n"
                ));
                ops.push(format!(
                    "  v_xor_b32_e32 v{paddr}, 16, v{ds_a_base}\n\
                     \x20 v_perm_b32 v{pt2}, v{g3}, v{g1}, s86\n\
                     \x20 ds_write_b32 v{paddr}, v{pt2} offset:{o2}\n"
                ));
                ops.push(format!(
                    "  v_perm_b32 v{pt3}, v{g3}, v{g1}, s87\n\
                     \x20 ds_write_b32 v{paddr}, v{pt3} offset:{o3}\n"
                ));
            }
            return ops;
        }
        if is_nn {
            for c in 0..b_chunks {
                let vsrc = gbase + a_chunks * 4 + c * 4;
                let off = lds_base + sb_off + c * step_rows * bk_bytes;
                ops.push(format!(
                    "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}\n",
                    vsrc + 3
                ));
            }
            let scr = op_base + scratch_slot * pair_stride;
            let pt0 = scr;
            let pt1 = scr + 1;
            let pt2 = scr + 2;
            let pt3 = scr + 3;
            let paddr = scr + 4;
            // BK=128B, a_chunks=4: transpose 4x8 u16 -> 8x4 u16 per thread via 8 fine-grained
            // ds_write_b64 ops; ds_a_kxor << 4 is pre-folded into ds_a_base in the prologue.
            for p in 0..4u32 {
                let g0 = gbase + p;
                let g1 = gbase + 4 + p;
                let g2 = gbase + 8 + p;
                let g3 = gbase + 12 + p;
                let r0 = p * 2;
                let r1 = r0 + 1;
                let off0 = lds_base + r0 * bk_bytes;
                let off1 = lds_base + r1 * bk_bytes;
                let mut blk0 = String::new();
                let _ = write!(
                    blk0,
                    "  v_perm_b32 v{pt0}, v{g1}, v{g0}, s86\n\
                     \x20 v_perm_b32 v{pt1}, v{g3}, v{g2}, s86\n"
                );
                if r0 == 0 {
                    let _ = writeln!(blk0, "  ds_write_b64 v{ds_a_base}, v[{pt0}:{pt1}] offset:{off0}");
                } else {
                    let _ = write!(
                        blk0,
                        "  v_xor_b32_e32 v{paddr}, {}, v{ds_a_base}\n\
                         \x20 ds_write_b64 v{paddr}, v[{pt0}:{pt1}] offset:{off0}\n",
                        r0 * 16
                    );
                }
                ops.push(blk0);
                let mut blk1 = String::new();
                let _ = write!(
                    blk1,
                    "  v_perm_b32 v{pt2}, v{g1}, v{g0}, s87\n\
                     \x20 v_perm_b32 v{pt3}, v{g3}, v{g2}, s87\n\
                     \x20 v_xor_b32_e32 v{paddr}, {}, v{ds_a_base}\n\
                     \x20 ds_write_b64 v{paddr}, v[{pt2}:{pt3}] offset:{off1}\n",
                    r1 * 16
                );
                ops.push(blk1);
            }
            return ops;
        }
        for c in 0..a_chunks {
            let vsrc = gbase + c * 4;
            let off = lds_base + c * step_rows * bk_bytes;
            ops.push(format!(
                "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}\n",
                vsrc + 3
            ));
        }
        for c in 0..b_chunks {
            let vsrc = gbase + a_chunks * 4 + c * 4;
            let off = lds_base + sb_off + c * step_rows * bk_bytes;
            ops.push(format!(
                "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}\n",
                vsrc + 3
            ));
        }
        ops
    };

    let dsr_ops = |pair: u32, reg_slot: u32, lds_base: u32| -> Vec<String> {
        let p_reg = op_base + reg_slot * pair_stride;
        let sub_stride = 16 * bk_bytes;
        let mut ops = Vec::with_capacity((m_sub + n_sub) as usize);
        for mi in 0..m_sub {
            let vdst = p_reg + mi * 4;
            let off = lds_base + mi * sub_stride;
            let xor_mask = if !is_nn || mi == 0 {
                0
            } else if bk_bytes == 64 {
                ((mi * 2) & 3) << 4
            } else {
                (mi * 2) << 4
            };
            if xor_mask != 0 {
                ops.push(format!(
                    "  v_xor_b32_e32 v{vdst}, {xor_mask}, v{}\n  ds_read_b128 v[{vdst}:{}], v{vdst} offset:{off}\n",
                    rd_lds_a_base + pair,
                    vdst + 3
                ));
            } else {
                ops.push(format!(
                    "  ds_read_b128 v[{vdst}:{}], v{} offset:{off}\n",
                    vdst + 3,
                    rd_lds_a_base + pair
                ));
            }
        }
        for ni in 0..n_sub {
            let vdst = p_reg + pair_a_regs + ni * 4;
            let off = lds_base + sb_off + ni * sub_stride;
            ops.push(format!(
                "  ds_read_b128 v[{vdst}:{}], v{} offset:{off}\n",
                vdst + 3,
                rd_lds_b_base + pair
            ));
        }
        ops
    };

    let mfma_mnem = match dtype {
        AsmGemmDtype::F16 => "v_mfma_f32_16x16x16_f16",
        AsmGemmDtype::Bf16 => "v_mfma_f32_16x16x16bf16_1k",
        _ => unreachable!("cdna3_bf16_db emits only f16/bf16"),
    };
    let mfma_half_ops = |reg_slot: u32, ks: u32| -> Vec<String> {
        let p_reg = op_base + reg_slot * pair_stride;
        let word_off = ks * 2;
        let mut ops = Vec::with_capacity((m_sub * n_sub) as usize);
        for mi in 0..m_sub {
            let va = p_reg + mi * 4 + word_off;
            for ni in 0..n_sub {
                let vb = p_reg + pair_a_regs + ni * 4 + word_off;
                let slot = mi * n_sub + ni;
                let acc_lo = slot * 4;
                let acc_hi = acc_lo + 3;
                ops.push(format!(
                    "  {mfma_mnem} a[{acc_lo}:{acc_hi}], v[{va}:{}], v[{vb}:{}], a[{acc_lo}:{acc_hi}]\n",
                    va + 1,
                    vb + 1
                ));
            }
        }
        ops
    };

    // ==================== K-LOOP PIPELINE (DB+PGR3: k_pairs=1 or k_pairs=2) ====================
    debug_assert!(k_pairs == 1 || k_pairs == 2);
    for op in gld_ops(0) {
        out.push_str(&op);
    }
    emit_advance(out);
    out.push_str("  s_waitcnt vmcnt(0)\n");
    for op in dsw_ops(0, 0, 0) {
        out.push_str(&op);
    }
    out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n");
    for op in dsr_ops(0, 0, 0) {
        out.push_str(&op);
    }

    if shape.is_double_buffered() {
        let emit_db_pgr3_stage = |out: &mut String, cur_stage: u32, wait_vmcnt: u32, do_gld: bool| {
            let cur_lds = cur_stage * stage_bytes;
            let nxt_lds = (cur_stage ^ 1) * stage_bytes;
            let cur_gslot = cur_stage;
            if k_pairs == 1 {
                let cur_op = cur_stage;
                let nxt_op = cur_stage ^ 1;
                // Step 1: wait for gslot (FIFO vmcnt) & cur_op dsr; MFMA(cur_op, h0) + dsw(cur_gslot -> nxt_lds, scratch=nxt_op).
                let _ = writeln!(
                    out,
                    "  s_waitcnt vmcnt({wait_vmcnt}) lgkmcnt(0)\n  s_setprio 1"
                );
                let mf_0 = mfma_half_ops(cur_op, 0);
                let dsw = dsw_ops(cur_gslot, nxt_lds, nxt_op);
                interleave_ops(out, &mf_0, &dsw);
                out.push_str("  s_setprio 0\n");
                // Step 2: single barrier; MFMA(cur_op, h1) + [dsr(p0 -> nxt_op, nxt_lds) FIRST, gld(cur_gslot)].
                out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_setprio 1\n");
                let mf_1 = mfma_half_ops(cur_op, 1);
                let r0 = dsr_ops(0, nxt_op, nxt_lds);
                if do_gld {
                    let g = gld_ops(cur_gslot);
                    let mut comb = Vec::with_capacity(r0.len() + g.len());
                    comb.extend(r0);
                    comb.extend(g);
                    interleave_ops(out, &mf_1, &comb);
                } else {
                    interleave_ops(out, &mf_1, &r0);
                }
                out.push_str("  s_setprio 0\n");
                return;
            }
            // Step 1: MFMA(slot 0, h0+h1) interleaved with dsr(p1 -> slot 1, cur_lds).
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mut mf0 = mfma_half_ops(0, 0);
            mf0.extend(mfma_half_ops(0, 1));
            let r1 = dsr_ops(1, 1, cur_lds);
            interleave_ops(out, &mf0, &r1);
            out.push_str("  s_setprio 0\n");
            // Step 2: wait for gslot (FIFO vmcnt) and dsr(p1); MFMA(slot 1, h0) + dsw(cur_gslot, nxt_lds).
            let _ = writeln!(
                out,
                "  s_waitcnt vmcnt({wait_vmcnt}) lgkmcnt(0)\n  s_setprio 1"
            );
            let mf1_0 = mfma_half_ops(1, 0);
            let dsw = dsw_ops(cur_gslot, nxt_lds, 0);
            interleave_ops(out, &mf1_0, &dsw);
            out.push_str("  s_setprio 0\n");
            // Step 3: single barrier; MFMA(slot 1, h1) + [dsr(p0 -> slot 0, nxt_lds) FIRST, gld(cur_gslot)].
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_setprio 1\n");
            let mf1_1 = mfma_half_ops(1, 1);
            let r0 = dsr_ops(0, 0, nxt_lds);
            if do_gld {
                let g = gld_ops(cur_gslot);
                let mut comb = Vec::with_capacity(r0.len() + g.len());
                comb.extend(r0);
                comb.extend(g);
                interleave_ops(out, &mf1_1, &comb);
            } else {
                interleave_ops(out, &mf1_1, &r0);
            }
            out.push_str("  s_setprio 0\n");
        };
        let emit_drain = |out: &mut String, cur_stage: u32| {
            let cur_lds = cur_stage * stage_bytes;
            if k_pairs == 1 {
                let cur_op = cur_stage;
                out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
                let mut mf = mfma_half_ops(cur_op, 0);
                mf.extend(mfma_half_ops(cur_op, 1));
                interleave_ops(out, &mf, &[]);
                out.push_str("  s_setprio 0\n");
                return;
            }
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mut mf0 = mfma_half_ops(0, 0);
            mf0.extend(mfma_half_ops(0, 1));
            let r1 = dsr_ops(1, 1, cur_lds);
            interleave_ops(out, &mf0, &r1);
            out.push_str("  s_setprio 0\n  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mut mf1 = mfma_half_ops(1, 0);
            mf1.extend(mfma_half_ops(1, 1));
            interleave_ops(out, &mf1, &[]);
            out.push_str("  s_setprio 0\n");
        };

        let _ = write!(
            out,
            "  s_cmp_eq_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_drain_s0\n"
        );
        for op in gld_ops(0) {
            out.push_str(&op);
        }
        emit_advance(out);
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s56, 2\n\
             \x20 s_cbranch_scc1 {lpfx}_penult1_s0\n"
        );
        for op in gld_ops(1) {
            out.push_str(&op);
        }
        emit_advance(out);
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s56, 3\n\
             \x20 s_cbranch_scc1 {lpfx}_penult2_s0\n\
             \x20 s_sub_u32 s56, s56, 3\n\
             {lpfx}_loop_s0:\n"
        );
        emit_db_pgr3_stage(out, 0, total_gld, true);
        emit_advance(out);
        let _ = write!(
            out,
            "  s_sub_u32 s56, s56, 1\n\
             \x20 s_cmp_eq_u32 s56, 0\n\
             \x20 s_cbranch_scc1 {lpfx}_penult2_s1\n\
             {lpfx}_loop_s1:\n"
        );
        emit_db_pgr3_stage(out, 1, total_gld, true);
        emit_advance(out);
        let _ = write!(
            out,
            "  s_sub_u32 s56, s56, 1\n\
             \x20 s_cmp_gt_u32 s56, 0\n\
             \x20 s_cbranch_scc1 {lpfx}_loop_s0\n\
             {lpfx}_penult2_s0:\n"
        );
        emit_db_pgr3_stage(out, 0, total_gld, false);
        let _ = writeln!(out, "{lpfx}_penult1_s1:");
        emit_db_pgr3_stage(out, 1, 0, false);
        let _ = writeln!(out, "  s_branch {lpfx}_drain_s0\n{lpfx}_penult2_s1:");
        emit_db_pgr3_stage(out, 1, total_gld, false);
        let _ = writeln!(out, "{lpfx}_penult1_s0:");
        emit_db_pgr3_stage(out, 0, 0, false);
        let _ = writeln!(out, "  s_branch {lpfx}_drain_s1\n{lpfx}_drain_s0:");
        emit_drain(out, 0);
        let _ = writeln!(out, "  s_branch {lpfx}_epi\n{lpfx}_drain_s1:");
        emit_drain(out, 1);
        let _ = writeln!(out, "  s_branch {lpfx}_epi");
    } else {
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_drain\n"
        );
        for op in gld_ops(0) {
            out.push_str(&op);
        }
        emit_advance(out);
        let _ = write!(
            out,
            "  s_sub_u32 s56, s56, 1\n\
             \x20 s_cmp_eq_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_penult\n\
             \x20 s_sub_u32 s56, s56, 1\n"
        );
        let emit_body_tail = |out: &mut String, do_gld: bool| {
            // Step 1: MFMA(slot 0, h0+h1) interleaved with dsr(p1 -> slot 1).
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mut mf0 = mfma_half_ops(0, 0);
            mf0.extend(mfma_half_ops(0, 1));
            let r1 = dsr_ops(1, 1, 0);
            interleave_ops(out, &mf0, &r1);
            out.push_str("  s_setprio 0\n");
            // Step 2: barrier before overwriting single LDS buffer; MFMA(slot 1, h0) + dsw(lds=0, scratch=slot 0).
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_waitcnt vmcnt(0)\n  s_setprio 1\n");
            let mf1_0 = mfma_half_ops(1, 0);
            let dsw = dsw_ops(0, 0, 0);
            interleave_ops(out, &mf1_0, &dsw);
            out.push_str("  s_setprio 0\n");
            // Step 3: barrier after LDS write; MFMA(slot 1, h1) + [dsr(p0 -> slot 0) FIRST, gld].
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_setprio 1\n");
            let mf1_1 = mfma_half_ops(1, 1);
            let r0 = dsr_ops(0, 0, 0);
            if do_gld {
                let g = gld_ops(0);
                let mut comb = Vec::with_capacity(r0.len() + g.len());
                comb.extend(r0);
                comb.extend(g);
                interleave_ops(out, &mf1_1, &comb);
            } else {
                interleave_ops(out, &mf1_1, &r0);
            }
            out.push_str("  s_setprio 0\n");
        };
        let _ = writeln!(out, "{lpfx}_loop:");
        emit_body_tail(out, true);
        emit_advance(out);
        let _ = write!(
            out,
            "  s_sub_u32 s56, s56, 1\n\
             \x20 s_cmp_gt_u32 s56, 0\n\
             \x20 s_cbranch_scc1 {lpfx}_loop\n\
             {lpfx}_penult:\n"
        );
        emit_body_tail(out, false);
        let _ = writeln!(out, "{lpfx}_drain:");
        out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
        let mut mf0 = mfma_half_ops(0, 0);
        mf0.extend(mfma_half_ops(0, 1));
        let r1 = dsr_ops(1, 1, 0);
        interleave_ops(out, &mf0, &r1);
        out.push_str("  s_setprio 0\n  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
        let mut mf1 = mfma_half_ops(1, 0);
        mf1.extend(mfma_half_ops(1, 1));
        interleave_ops(out, &mf1, &[]);
        out.push_str("  s_setprio 0\n");
        let _ = writeln!(out, "  s_branch {lpfx}_epi");
    }

    // ==================== EPILOGUE & SINGLE-PASS SPLIT-K REDUCTION ====================
    let _ = write!(
        out,
        "{lpfx}_epi:\n\
         \x20 v_lshrrev_b32_e32 v1, 6, v0\n\
         \x20 v_and_b32_e32 v2, 63, v0\n\
         \x20 v_and_b32_e32 v3, 15, v2\n\
         \x20 v_lshrrev_b32_e32 v4, 4, v2\n"
    );

    let total_quads = m_sub * n_sub;
    let wave_elems = wtm * wtn;
    let tile_elems = bm * bn;
    let _ = write!(
        out,
        "  s_cmp_le_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_store\n\
         \x20 s_or_b64 s[72:73], s[84:85], s[84:85]\n\
         \x20 s_cbranch_scc0 {lpfx}_epi_store\n\
         \x20 s_barrier\n\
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
         \x20 v_add_u32_e32 v18, v18, v19\n\
         \x20 v_add_co_u32 v16, vcc, v16, v18\n\
         \x20 v_addc_co_u32 v17, vcc, 0, v17, vcc\n\
         \x20 v_lshrrev_b32_e32 v18, 30, v16\n\
         \x20 v_lshlrev_b32_e32 v17, 2, v17\n\
         \x20 v_or_b32_e32 v17, v17, v18\n\
         \x20 v_lshlrev_b32_e32 v16, 2, v16\n\
         \x20 v_add_co_u32 v26, vcc, s22, v16\n\
         \x20 v_mov_b32_e32 v19, s23\n\
         \x20 v_addc_co_u32 v27, vcc, v19, v17, vcc\n"
    );
    for q in (0..total_quads).step_by(4) {
        let batch = 4u32.min(total_quads - q);
        for j in 0..batch {
            let a0 = (q + j) * 4;
            let v0 = 32 + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", v0 + e, a0 + e);
            }
        }
        for j in 0..batch {
            let v0 = 32 + j * 4;
            let off = j * 1024;
            let _ = writeln!(
                out,
                "  global_store_dwordx4 v[26:27], v[{v0}:{}], off offset:{off} sc0 sc1",
                v0 + 3
            );
        }
        if q + batch < total_quads {
            out.push_str(
                "  v_add_co_u32 v26, vcc, 4096, v26\n\
                 \x20 v_addc_co_u32 v27, vcc, 0, v27, vcc\n",
            );
        }
    }
    let _ = write!(
        out,
        "  s_waitcnt vmcnt(0)\n\
         \x20 s_barrier\n\
         \x20 v_cmp_eq_u32_e64 s[50:51], 0, v0\n\
         \x20 s_and_saveexec_b64 s[80:81], s[50:51]\n\
         \x20 s_cbranch_execz {lpfx}_sk_not0\n\
         \x20 s_lshl_b32 s72, s2, 2\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, 1\n\
         \x20 v_mov_b32_e32 v16, 0\n\
         \x20 global_atomic_add v17, v14, v15, s[84:85] sc0 sc1\n\
         \x20 s_waitcnt vmcnt(0)\n\
         \x20 ds_write_b32 v16, v17\n\
         \x20 s_waitcnt lgkmcnt(0)\n\
         \x20 v_add_u32_e32 v18, 1, v17\n\
         \x20 v_cmp_eq_u32_e32 vcc, s36, v18\n\
         \x20 s_and_b64 exec, vcc, exec\n\
         \x20 s_cbranch_execz {lpfx}_sk_not0\n\
         \x20 global_store_dword v14, v16, s[84:85] sc0 sc1\n\
         \x20 s_waitcnt vmcnt(0)\n\
         {lpfx}_sk_not0:\n\
         \x20 s_mov_b64 exec, s[48:49]\n\
         \x20 s_barrier\n\
         \x20 v_mov_b32_e32 v16, 0\n\
         \x20 ds_read_b32 v17, v16\n\
         \x20 s_waitcnt lgkmcnt(0)\n\
         \x20 v_readfirstlane_b32 s72, v17\n\
         \x20 s_add_u32 s72, s72, 1\n\
         \x20 s_cmp_lt_u32 s72, s36\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_mul_i32 s72, s2, s36\n\
         \x20 s_mov_b32 s73, {tile_elems}\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, s73\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 s_mov_b32 s73, {wave_elems}\n\
         \x20 v_mul_lo_u32 v18, s73, v1\n\
         \x20 v_lshlrev_b32_e32 v19, 2, v2\n\
         \x20 v_add_u32_e32 v18, v18, v19\n\
         \x20 v_add_co_u32 v16, vcc, v16, v18\n\
         \x20 v_addc_co_u32 v17, vcc, 0, v17, vcc\n\
         \x20 v_lshrrev_b32_e32 v18, 30, v16\n\
         \x20 v_lshlrev_b32_e32 v17, 2, v17\n\
         \x20 v_or_b32_e32 v17, v17, v18\n\
         \x20 v_lshlrev_b32_e32 v16, 2, v16\n\
         \x20 v_add_co_u32 v24, vcc, s22, v16\n\
         \x20 v_mov_b32_e32 v19, s23\n\
         \x20 v_addc_co_u32 v25, vcc, v19, v17, vcc\n\
         \x20 s_mov_b32 s74, {}\n",
        tile_elems * 4
    );

    let emit_red_loads = |out: &mut String, batch: u32, reg_base: u32| {
        for j in 0..batch {
            let ld0 = reg_base + j * 4;
            let off = j * 1024;
            let _ = writeln!(
                out,
                "  global_load_dwordx4 v[{ld0}:{}], v[26:27], off offset:{off} sc0 sc1",
                ld0 + 3
            );
        }
    };
    let emit_red_accum = |out: &mut String, batch: u32, reg_base: u32| {
        for j in 0..batch {
            let v0 = 32 + j * 4;
            let ld0 = reg_base + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(out, "  v_add_f32_e32 v{}, v{}, v{}", v0 + e, v0 + e, ld0 + e);
            }
        }
    };
    let emit_red_advance = |out: &mut String, tag: &str| {
        let _ = write!(
            out,
            "  v_add_co_u32 v26, vcc, s74, v26\n\
             \x20 v_addc_co_u32 v27, vcc, 0, v27, vcc\n\
             \x20 s_add_u32 s75, s75, 1\n\
             \x20 s_cmp_eq_u32 s75, s44\n\
             \x20 s_cbranch_scc0 {tag}\n\
             \x20 v_add_co_u32 v26, vcc, s74, v26\n\
             \x20 v_addc_co_u32 v27, vcc, 0, v27, vcc\n\
             \x20 s_add_u32 s75, s75, 1\n\
             {tag}:\n"
        );
    };
    for q in (0..total_quads).step_by(4) {
        let batch = 4u32.min(total_quads - q);
        for j in 0..batch {
            let a0 = (q + j) * 4;
            let v0 = 32 + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", v0 + e, a0 + e);
            }
        }
        let _ = write!(
            out,
            "  v_mov_b32_e32 v26, v24\n\
             \x20 v_mov_b32_e32 v27, v25\n\
             \x20 s_mov_b32 s75, 0\n\
             \x20 s_cmp_eq_u32 s75, s44\n\
             \x20 s_cbranch_scc0 {lpfx}_red_p0_{q}\n\
             \x20 v_add_co_u32 v26, vcc, s74, v26\n\
             \x20 v_addc_co_u32 v27, vcc, 0, v27, vcc\n\
             \x20 s_add_u32 s75, s75, 1\n\
             {lpfx}_red_p0_{q}:\n"
        );
        emit_red_loads(out, batch, 48);
        emit_red_advance(out, &format!("{lpfx}_red_a0_{q}"));
        let _ = write!(
            out,
            "  s_cmp_ge_u32 s75, s36\n\
             \x20 s_cbranch_scc1 {lpfx}_red_d0_{q}\n\
             {lpfx}_red_loop_{q}:\n"
        );
        emit_red_loads(out, batch, 64);
        let _ = writeln!(out, "  s_waitcnt vmcnt({batch})");
        emit_red_accum(out, batch, 48);
        emit_red_advance(out, &format!("{lpfx}_red_a1_{q}"));
        let _ = write!(
            out,
            "  s_cmp_ge_u32 s75, s36\n\
             \x20 s_cbranch_scc1 {lpfx}_red_d1_{q}\n"
        );
        emit_red_loads(out, batch, 48);
        let _ = writeln!(out, "  s_waitcnt vmcnt({batch})");
        emit_red_accum(out, batch, 64);
        emit_red_advance(out, &format!("{lpfx}_red_a2_{q}"));
        let _ = write!(
            out,
            "  s_cmp_lt_u32 s75, s36\n\
             \x20 s_cbranch_scc1 {lpfx}_red_loop_{q}\n\
             {lpfx}_red_d0_{q}:\n\
             \x20 s_waitcnt vmcnt(0)\n"
        );
        emit_red_accum(out, batch, 48);
        let _ = write!(
            out,
            "  s_branch {lpfx}_red_done_{q}\n\
             {lpfx}_red_d1_{q}:\n\
             \x20 s_waitcnt vmcnt(0)\n"
        );
        emit_red_accum(out, batch, 64);
        let _ = writeln!(out, "{lpfx}_red_done_{q}:");
        for j in 0..batch {
            let a0 = (q + j) * 4;
            let v0 = 32 + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(out, "  v_accvgpr_write_b32 a{}, v{}", a0 + e, v0 + e);
            }
        }
        if q + batch < total_quads {
            out.push_str(
                "  v_add_co_u32 v24, vcc, 4096, v24\n\
                 \x20 v_addc_co_u32 v25, vcc, 0, v25, vcc\n",
            );
        }
    }
    out.push_str("  s_mov_b32 s36, 1\n");

    let _ = write!(
        out,
        "{lpfx}_epi_store:\n\
         \x20 s_mov_b32 s70, s34\n\
         \x20 v_and_b32_e32 v16, {wave_m_mask}, v1\n\
         \x20 v_lshrrev_b32_e32 v17, {wave_m_shift}, v1\n\
         \x20 s_mov_b32 s78, {wtm}\n\
         \x20 s_mov_b32 s79, {wtn}\n\
         \x20 v_mul_lo_u32 v16, s78, v16\n\
         \x20 v_mul_lo_u32 v17, s79, v17\n\
         \x20 v_add_u32_e32 v16, s45, v16\n\
         \x20 v_add_u32_e32 v17, s46, v17\n\
         \x20 v_lshlrev_b32_e32 v18, 2, v4\n\
         \x20 v_add_u32_e32 v16, v16, v18\n\
         \x20 v_add_u32_e32 v17, v17, v3\n\
         \x20 s_cmp_gt_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_splitk\n\
         \x20 s_cmp_eq_u32 s35, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_f16\n\
         \x20 s_cmp_eq_u32 s35, 2\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_bf16\n\
         \x20 s_branch {lpfx}_epi_f32\n"
    );

    let emit_cvts = |out: &mut String, mode: &str| {
        if mode == "f16" {
            out.push_str(
                "  v_cvt_pkrtz_f16_f32 v36, v32, v33\n\
                 \x20 v_cvt_pkrtz_f16_f32 v37, v34, v35\n",
            );
        } else {
            out.push_str("  v_mov_b32_e32 v37, s58\n");
            for e in 0..4u32 {
                let vf = 32 + e;
                let _ = write!(
                    out,
                    "  v_cmp_u_f32_e64 s[82:83], v{vf}, v{vf}\n\
                     \x20 v_bfe_u32 v36, v{vf}, 16, 1\n\
                     \x20 v_add_u32_e32 v36, 0x7fff, v36\n\
                     \x20 v_add_u32_e32 v36, v{vf}, v36\n\
                     \x20 v_cndmask_b32_e64 v{vf}, v36, v37, s[82:83]\n"
                );
            }
            out.push_str(
                "  v_lshrrev_b32_e32 v36, 16, v32\n\
                 \x20 v_and_or_b32 v36, s52, v33, v36\n\
                 \x20 v_lshrrev_b32_e32 v37, 16, v34\n\
                 \x20 v_and_or_b32 v37, s52, v35, v37\n",
            );
        }
    };

    let mut emit_store_mode = |mode: &str| {
        let lbl = format!("{lpfx}_epi_{mode}");
        let _ = writeln!(out, "{lbl}:");
        let is_splitk = mode == "splitk";
        if mode == "f16" || mode == "bf16" {
            let edge_lbl = format!("{lbl}_edge");
            let _ = write!(
                out,
                "  s_add_u32 s72, s45, {bm}\n\
                 \x20 s_cmp_le_u32 s72, s28\n\
                 \x20 s_cbranch_scc0 {edge_lbl}\n\
                 \x20 s_barrier\n"
            );
            let col_stride = wtm * 2 + 8;
            let wave_lds_bytes = 16 * col_stride;
            let (lanes_per_col, lanes_shift, cols_per_pass, passes) = match wtm {
                64 => (8u32, 3u32, 8u32, 2u32),
                32 => (4u32, 2u32, 16u32, 1u32),
                _ => unreachable!("unsupported wtm {wtm}"),
            };
            let _ = write!(
                out,
                "  s_mov_b32 s72, {wave_lds_bytes}\n\
                 \x20 s_mov_b32 s73, {col_stride}\n\
                 \x20 v_mul_lo_u32 v19, s72, v1\n\
                 \x20 v_mul_lo_u32 v21, s73, v3\n\
                 \x20 v_add_u32_e32 v19, v19, v21\n\
                 \x20 v_lshlrev_b32_e32 v21, 3, v4\n\
                 \x20 v_add_u32_e32 v19, v19, v21\n\
                 \x20 v_mul_lo_u32 v20, s72, v1\n\
                 \x20 v_lshrrev_b32_e32 v21, {lanes_shift}, v2\n\
                 \x20 v_mul_lo_u32 v22, s73, v21\n\
                 \x20 v_add_u32_e32 v20, v20, v22\n\
                 \x20 v_and_b32_e32 v22, {}, v2\n\
                 \x20 v_lshlrev_b32_e32 v23, 4, v22\n\
                 \x20 v_add_u32_e32 v20, v20, v23\n\
                 \x20 v_and_b32_e32 v26, {wave_m_mask}, v1\n\
                 \x20 s_mov_b32 s72, {wtm}\n\
                 \x20 v_mul_lo_u32 v26, s72, v26\n\
                 \x20 v_add_u32_e32 v26, s45, v26\n\
                 \x20 v_lshlrev_b32_e32 v23, 3, v22\n\
                 \x20 v_add_u32_e32 v26, v26, v23\n\
                 \x20 v_lshrrev_b32_e32 v27, {wave_m_shift}, v1\n\
                 \x20 s_mov_b32 s72, {wtn}\n\
                 \x20 v_mul_lo_u32 v27, s72, v27\n\
                 \x20 v_add_u32_e32 v27, s46, v27\n\
                 \x20 v_add_u32_e32 v27, v27, v21\n\
                 \x20 v_mov_b32_e32 v18, v27\n\
                 \x20 v_mul_lo_u32 v24, v27, s33\n\
                 \x20 v_mov_b32_e32 v28, s33\n\
                 \x20 v_mul_hi_u32 v25, v27, v28\n\
                 \x20 v_add_co_u32 v24, vcc, v24, v26\n\
                 \x20 v_addc_co_u32 v25, vcc, 0, v25, vcc\n\
                 \x20 v_lshrrev_b32_e32 v29, 31, v24\n\
                 \x20 v_lshlrev_b32_e32 v25, 1, v25\n\
                 \x20 v_or_b32_e32 v25, v25, v29\n\
                 \x20 v_lshlrev_b32_e32 v24, 1, v24\n\
                 \x20 v_add_co_u32 v24, vcc, s20, v24\n\
                 \x20 v_mov_b32_e32 v28, s21\n\
                 \x20 v_addc_co_u32 v25, vcc, v28, v25, vcc\n\
                 \x20 v_mov_b32_e32 v28, {cols_per_pass}\n\
                 \x20 v_mov_b32_e32 v29, s33\n\
                 \x20 v_mul_lo_u32 v26, v28, v29\n\
                 \x20 v_mul_hi_u32 v27, v28, v29\n\
                 \x20 v_lshrrev_b32_e32 v28, 31, v26\n\
                 \x20 v_lshlrev_b32_e32 v27, 1, v27\n\
                 \x20 v_or_b32_e32 v27, v27, v28\n\
                 \x20 v_lshlrev_b32_e32 v26, 1, v26\n\
                 \x20 s_nop 0\n\
                 \x20 v_readfirstlane_b32 s72, v26\n\
                 \x20 v_readfirstlane_b32 s73, v27\n\
                 \x20 s_nop 1\n",
                lanes_per_col - 1,
            );
            for ni in 0..n_sub {
                for mi in 0..m_sub {
                    let slot = mi * n_sub + ni;
                    let a0 = slot * 4;
                    for e in 0..4u32 {
                        let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", 32 + e, a0 + e);
                    }
                    for e in 0..4u32 {
                        let _ = writeln!(out, "  v_mul_f32_e32 v{}, s70, v{}", 32 + e, 32 + e);
                    }
                    emit_cvts(out, mode);
                    let ds_off = mi * 16 * 2;
                    let _ = writeln!(out, "  ds_write_b64 v19, v[36:37] offset:{ds_off}");
                }
                out.push_str("  s_waitcnt lgkmcnt(0)\n");
                for p in 0..passes {
                    let rd_off = p * cols_per_pass * col_stride;
                    let _ = write!(
                        out,
                        "  ds_read_b128 v[32:35], v20 offset:{rd_off}\n\
                         \x20 s_waitcnt lgkmcnt(0)\n\
                         \x20 v_cmp_lt_u32_e64 s[78:79], v18, s29\n\
                         \x20 s_and_saveexec_b64 s[80:81], s[78:79]\n\
                         \x20 global_store_dwordx4 v[24:25], v[32:35], off\n\
                         \x20 s_mov_b64 exec, s[48:49]\n"
                    );
                    if !(ni + 1 == n_sub && p + 1 == passes) {
                        let _ = write!(
                            out,
                            "  v_add_u32_e32 v18, {cols_per_pass}, v18\n\
                             \x20 v_add_co_u32 v24, vcc, s72, v24\n\
                             \x20 v_mov_b32_e32 v26, s73\n\
                             \x20 v_addc_co_u32 v25, vcc, v26, v25, vcc\n"
                        );
                    }
                }
            }
            let _ = writeln!(out, "  s_branch {lpfx}_exit\n{edge_lbl}:");
        }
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
                 \x20 v_add_u32_e32 v23, v23, v24\n\
                 \x20 v_lshrrev_b32_e32 v24, 30, v22\n\
                 \x20 v_lshlrev_b32_e32 v23, 2, v23\n\
                 \x20 v_or_b32_e32 v23, v23, v24\n\
                 \x20 v_lshlrev_b32_e32 v22, 2, v22\n\
                 \x20 v_add_co_u32 v22, vcc, s22, v22\n\
                 \x20 v_mov_b32_e32 v24, s23\n\
                 \x20 v_addc_co_u32 v23, vcc, v24, v23, vcc\n\
                 \x20 s_nop 0\n\
                 \x20 v_readfirstlane_b32 s76, v22\n\
                 \x20 v_readfirstlane_b32 s77, v23\n\
                 \x20 s_nop 3\n",
            );
        }
        let (base_lo, base_hi, ld_reg, elem_shift) = if is_splitk {
            ("s76", "s77", "s28", 2u32)
        } else if mode == "f32" {
            ("s20", "s21", "s33", 2u32)
        } else {
            ("s20", "s21", "s33", 1u32)
        };
        let _ = writeln!(out, "  v_mov_b32_e32 v28, {base_hi}");
        for ni in 0..n_sub {
            let cn = ni * 16;
            let _ = write!(
                out,
                "  v_add_u32_e32 v20, {cn}, v17\n\
                 \x20 v_cmp_lt_u32_e64 s[50:51], v20, s29\n\
                 \x20 v_mul_lo_u32 v22, v20, {ld_reg}\n\
                 \x20 v_mov_b32_e32 v23, {ld_reg}\n\
                 \x20 v_mul_hi_u32 v23, v20, v23\n"
            );
            for mi in 0..m_sub {
                let slot = mi * n_sub + ni;
                let rm = mi * 16;
                let a0 = slot * 4;
                let _ = write!(
                    out,
                    "  v_add_u32_e32 v21, {rm}, v16\n\
                     \x20 v_cmp_lt_u32_e64 s[78:79], v21, s28\n\
                     \x20 s_and_b64 s[78:79], s[50:51], s[78:79]\n"
                );
                for e in 0..4u32 {
                    let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", 32 + e, a0 + e);
                }
                if !is_splitk {
                    for e in 0..4u32 {
                        let _ = writeln!(out, "  v_mul_f32_e32 v{}, s70, v{}", 32 + e, 32 + e);
                    }
                }
                let _ = write!(
                    out,
                    "  v_add_co_u32 v24, vcc, v22, v21\n\
                     \x20 v_addc_co_u32 v25, vcc, 0, v23, vcc\n\
                     \x20 v_lshrrev_b32_e32 v29, {}, v24\n\
                     \x20 v_lshlrev_b32_e32 v25, {elem_shift}, v25\n\
                     \x20 v_or_b32_e32 v25, v25, v29\n\
                     \x20 v_lshlrev_b32_e32 v24, {elem_shift}, v24\n\
                     \x20 v_add_co_u32 v26, vcc, {base_lo}, v24\n\
                     \x20 v_addc_co_u32 v27, vcc, v28, v25, vcc\n",
                    32 - elem_shift
                );
                match mode {
                    "f16" | "bf16" => {
                        emit_cvts(out, mode);
                        out.push_str(
                            "  s_and_saveexec_b64 s[80:81], s[78:79]\n\
                             \x20 global_store_dwordx2 v[26:27], v[36:37], off\n\
                             \x20 s_mov_b64 exec, s[48:49]\n",
                        );
                    }
                    _ => {
                        out.push_str(
                            "  s_and_saveexec_b64 s[80:81], s[78:79]\n\
                             \x20 global_store_dwordx4 v[26:27], v[32:35], off\n\
                             \x20 s_mov_b64 exec, s[48:49]\n",
                        );
                    }
                }
            }
        }
        let _ = writeln!(out, "  s_branch {lpfx}_exit");
    };

    emit_store_mode("f16");
    emit_store_mode("bf16");
    emit_store_mode("f32");
    emit_store_mode("splitk");

    let _ = write!(
        out,
        "{lpfx}_exit:\n\
         \x20 s_endpgm\n\
         .Ldb_end_{kid}:\n\
         \x20 .size {name}, .Ldb_end_{kid}-{name}\n\n\
         .rodata\n\
         .p2align 6\n\
         .amdhsa_kernel {name}\n\
         \x20 .amdhsa_group_segment_fixed_size {lds_bytes}\n\
         \x20 .amdhsa_private_segment_fixed_size 0\n\
         \x20 .amdhsa_kernarg_size {AMDA_ASM_GEMM_KERNARG_BYTES}\n\
         \x20 .amdhsa_user_sgpr_count 2\n\
         \x20 .amdhsa_user_sgpr_kernarg_segment_ptr 1\n\
         \x20 .amdhsa_system_sgpr_workgroup_id_x 1\n\
         \x20 .amdhsa_system_sgpr_workgroup_id_y 1\n\
         \x20 .amdhsa_system_sgpr_workgroup_id_z 1\n\
         \x20 .amdhsa_system_vgpr_workitem_id 0\n\
         \x20 .amdhsa_next_free_vgpr {total_vregs}\n\
         \x20 .amdhsa_accum_offset {accum_off}\n\
         \x20 .amdhsa_next_free_sgpr 96\n\
         \x20 .amdhsa_reserve_vcc 1\n\
         \x20 .amdhsa_float_denorm_mode_32 3\n\
         \x20 .amdhsa_float_denorm_mode_16_64 3\n\
         \x20 .amdhsa_dx10_clamp 1\n\
         \x20 .amdhsa_ieee_mode 1\n\
         .end_amdhsa_kernel\n\n"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llvm_toolchain::{compile_asm_to_hsaco, LlvmToolchain};
    use amda_elf::IsaTarget;

    #[test]
    fn cdna3_bf16_db_descriptors_offsets_and_sentinel() {
        assert!(is_cdna3_bf16_db_module_request(b"; AMDA_CDNA3_BF16_DB_MODULE v7\0"));
        assert!(is_cdna3_bf16_db_module_request(b"  \n; AMDA_CDNA3_BF16_DB_MODULE"));
        assert!(!is_cdna3_bf16_db_module_request(b"; AMDA_F32_MFMA_MODULE v8\0"));

        let metas = cdna3_bf16_db_kernel_metadata_list();
        assert_eq!(metas.len(), CDNA3_BF16_DB_KERNEL_COUNT);
        for (m, &(shape, dtype, is_nn)) in metas.iter().zip(CDNA3_BF16_DB_VARIANTS.iter()) {
            assert_eq!(m.name, cdna3_bf16_db_kernel_name(shape, dtype, is_nn));
            assert_eq!(m.group_segment_fixed_size, shape.lds_bytes());
            assert_eq!(m.max_flat_workgroup_size, shape.threads());
            assert_eq!(m.kernarg_segment_size, AMDA_ASM_GEMM_KERNARG_BYTES);
            assert!(shape.lds_bytes() <= CDNA3_BF16_DB_LDS_BYTES);
        }
        assert_eq!(Cdna3DbShape::Tile128x112.lds_bytes(), 65_536);
        assert_eq!(Cdna3DbShape::Tile128x112.threads(), 256);
        assert_eq!(Cdna3DbShape::Tile128x112.accum_offset(), 152);
        assert_eq!(Cdna3DbShape::Tile128x112.total_vregs(), 208);
        assert_eq!(Cdna3DbShape::Tile256x160.bk_bytes(), 64);
        assert_eq!(Cdna3DbShape::Tile256x160.lds_bytes(), 65_536);
        assert_eq!(Cdna3DbShape::Tile256x160.threads(), 512);
        assert_eq!(Cdna3DbShape::Tile256x160.accum_offset(), 116);
        assert_eq!(Cdna3DbShape::Tile256x160.total_vregs(), 196);
        assert_eq!(Cdna3DbShape::Tile128x96.bk_bytes(), 64);
        assert_eq!(Cdna3DbShape::Tile128x96.lds_bytes(), 32_768);
        assert_eq!(Cdna3DbShape::Tile128x96.threads(), 512);
        assert_eq!(Cdna3DbShape::Tile128x96.accum_offset(), 80);
        assert_eq!(Cdna3DbShape::Tile128x96.total_vregs(), 104);

        let asm = emit_cdna3_bf16_db_module();
        assert!(!asm.contains("amda_db_gemm_256x224"));
        assert!(!asm.contains("amda_db_gemm_128x128"));
        assert!(asm.contains("amda_db_gemm_128x112_bf16"));
        assert!(asm.contains("amda_db_gemm_128x112_bf16_nn"));
        assert!(asm.contains("amda_db_gemm_256x160_bf16"));
        assert!(asm.contains("amda_db_gemm_256x160_bf16_nn"));
        assert!(asm.contains("amda_db_gemm_128x96_bf16"));
        assert!(asm.contains("amda_db_gemm_128x96_bf16_nn"));
        assert!(asm.contains("s_waitcnt vmcnt(8) lgkmcnt(0)"));
        assert!(asm.contains("s_waitcnt vmcnt(4) lgkmcnt(0)"));
        assert!(asm.contains("s_waitcnt vmcnt(2) lgkmcnt(0)"));
        for tok in asm.split("offset:").skip(1) {
            let digits: String = tok.chars().take_while(|c| c.is_ascii_digit()).collect();
            let off: u32 = digits.parse().expect("numeric offset immediate");
            assert!(off <= 65_535, "LDS/global offset {off} exceeds 16-bit immediate");
        }
        assert!(asm.contains(".amdhsa_group_segment_fixed_size 65536"));
        assert!(asm.contains(".amdhsa_group_segment_fixed_size 32768"));
        assert!(asm.contains(".amdhsa_next_free_vgpr 208"));
        assert!(asm.contains(".amdhsa_accum_offset 152"));
        assert!(asm.contains(".amdhsa_next_free_vgpr 196"));
        assert!(asm.contains(".amdhsa_accum_offset 116"));
        assert!(asm.contains(".amdhsa_next_free_vgpr 104"));
        assert!(asm.contains(".amdhsa_accum_offset 80"));
        assert!(asm.contains("v_and_b32_e32 v22, 3, v2"));
        assert!(asm.contains("v_lshrrev_b32_e32 v21, 2, v2"));
        assert!(asm.contains("v_mov_b32_e32 v28, 16"));
        assert!(asm.contains("v_and_b32_e32 v22, 7, v2"));
        assert!(asm.contains("v_lshrrev_b32_e32 v21, 3, v2"));
        assert!(asm.contains("v_mov_b32_e32 v28, 8"));
    }

    #[test]
    fn cdna3_bf16_db_coalesced_epilogue_exact_and_inbounds_both_shapes() {
        for shape in [
            Cdna3DbShape::Tile128x112,
            Cdna3DbShape::Tile256x160,
            Cdna3DbShape::Tile128x96,
        ] {
            let bm = shape.bm();
            let bn = shape.bn();
            let waves = shape.wave_m() * shape.wave_n();
            let wtm = shape.wave_tile_m();
            let wtn = shape.wave_tile_n();
            let m_sub = shape.m_subtiles();
            let n_sub = shape.n_subtiles();
            let wave_m_mask = shape.wave_m() - 1;
            let wave_m_shift = shape.wave_m().trailing_zeros();
            let col_stride = wtm * 2 + 8;
            let wave_lds_bytes = 16 * col_stride;
            let total_lds = waves * wave_lds_bytes;
            assert!(total_lds <= shape.lds_bytes());

            let (lanes_per_col, lanes_shift, cols_per_pass, passes) = match wtm {
                64 => (8u32, 3u32, 8u32, 2u32),
                32 => (4u32, 2u32, 16u32, 1u32),
                _ => unreachable!("unexpected wtm {wtm}"),
            };
            let test_ns: &[u32] = if bn == 160 {
                &[bn, 128]
            } else {
                &[bn, 32]
            };
            for &n_lim in test_ns {
                let mut lds = vec![0xDEADu16; (total_lds / 2) as usize];
                let mut global = vec![0u16; (bm * n_lim) as usize];
                let mut written = vec![0u32; (bm * n_lim) as usize];

                for ni in 0..n_sub {
                    for wave in 0..waves {
                        let wm = wave & wave_m_mask;
                        let wn = wave >> wave_m_shift;
                        for lane in 0..64u32 {
                            let l16 = lane & 15;
                            let lg = lane >> 4;
                            let v19 = wave * wave_lds_bytes + l16 * col_stride + lg * 8;
                            for mi in 0..m_sub {
                                let ds_off = mi * 16 * 2;
                                let addr = v19 + ds_off;
                                assert!(addr + 8 <= total_lds, "LDS write OOB: {addr}");
                                let c = wn * wtn + ni * 16 + l16;
                                for e in 0..4u32 {
                                    let r = wm * wtm + mi * 16 + lg * 4 + e;
                                    let val = (((r & 0xFF) << 8) | (c & 0xFF)) as u16;
                                    lds[((addr / 2) + e) as usize] = val;
                                }
                            }
                        }
                    }
                    for wave in 0..waves {
                        let wm = wave & wave_m_mask;
                        let wn = wave >> wave_m_shift;
                        for lane in 0..64u32 {
                            let v21 = lane >> lanes_shift;
                            let v22 = lane & (lanes_per_col - 1);
                            let v20 = wave * wave_lds_bytes + v21 * col_stride + v22 * 16;
                            let m0 = wm * wtm + v22 * 8;
                            let n_base = wn * wtn + v21 + ni * 16;
                            for p in 0..passes {
                                let rd_off = p * cols_per_pass * col_stride;
                                let addr = v20 + rd_off;
                                assert!(addr + 16 <= total_lds, "LDS read OOB: {addr}");
                                let n = n_base + p * cols_per_pass;
                                assert!(m0 + 8 <= bm, "global store m OOB: m0={m0}");
                                assert!(n < bn, "global store n OOB: n={n}");
                                if n < n_lim {
                                    for e in 0..8u32 {
                                        let r = m0 + e;
                                        let val = lds[((addr / 2) + e) as usize];
                                        let idx = (r * n_lim + n) as usize;
                                        global[idx] = val;
                                        written[idx] += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                for r in 0..bm {
                    for c in 0..n_lim {
                        let idx = (r * n_lim + c) as usize;
                        assert_eq!(written[idx], 1, "shape {shape:?} cell ({r}, {c}) written {} times", written[idx]);
                        let expected = (((r & 0xFF) << 8) | (c & 0xFF)) as u16;
                        assert_eq!(global[idx], expected, "shape {shape:?} mismatch at ({r}, {c})");
                    }
                }
            }
        }
    }

    #[test]
    fn cdna3_bf16_db_tn_and_nn_swizzle_exact_both_shapes() {
        let v_perm_b32 = |hi: u32, lo: u32, sel: u32| -> u32 {
            let mut src = [0u8; 8];
            src[..4].copy_from_slice(&lo.to_le_bytes());
            src[4..].copy_from_slice(&hi.to_le_bytes());
            let mut out = [0u8; 4];
            for (i, b) in out.iter_mut().enumerate() {
                *b = src[((sel >> (8 * i)) & 0xFF) as usize];
            }
            u32::from_le_bytes(out)
        };
        let s86 = 0x0504_0100u32;
        let s87 = 0x0706_0302u32;
        let encode = |m: u32, k: u32| -> u16 { (((m & 0xFF) << 8) | (k & 0xFF)) as u16 };

        for shape in [
            Cdna3DbShape::Tile128x112,
            Cdna3DbShape::Tile256x160,
            Cdna3DbShape::Tile128x96,
        ] {
            let bm = shape.bm();
            let bn = shape.bn();
            let bk_bytes = shape.bk_bytes();
            let bk_elems = bk_bytes / 2;
            let bk_shift = bk_bytes.trailing_zeros();
            let chunks_per_row = bk_bytes / 16;
            let chunks_shift = chunks_per_row.trailing_zeros();
            let chunk_mask = chunks_per_row - 1;
            let threads = shape.threads();
            let step_rows = threads / chunks_per_row;
            let a_chunks_tn = bm / step_rows;
            let b_chunks = bn.div_ceil(step_rows);
            let b_tail_rows = bn % step_rows;
            let k_pairs = shape.k_pairs();
            let wtm = shape.wave_tile_m();
            let wtn = shape.wave_tile_n();
            let m_sub = shape.m_subtiles();
            let n_sub = shape.n_subtiles();
            let sb_off = shape.sb_off();
            let lds_bytes = shape.lds_bytes();

            // 1. TN layout for A and B (including b_tail_rows clamping).
            let mut lds_tn = vec![0xDEADu16; (lds_bytes / 2) as usize];
            for tid in 0..threads {
                let row0 = tid >> chunks_shift;
                let chunk16 = tid & chunk_mask;
                let swz_c16 = if bk_bytes == 64 {
                    chunk16 ^ ((row0 >> 1) & 3)
                } else {
                    chunk16 ^ (row0 & 7)
                };
                let v1 = (row0 << bk_shift) | (swz_c16 << 4);
                for c in 0..a_chunks_tn {
                    let row = row0 + c * step_rows;
                    let base = (v1 + c * step_rows * bk_bytes) as usize / 2;
                    for j in 0..8u32 {
                        lds_tn[base + j as usize] = encode(row, chunk16 * 8 + j);
                    }
                }
                for c in 0..b_chunks {
                    let valid = b_tail_rows == 0 || c + 1 < b_chunks || row0 < b_tail_rows;
                    let row = row0 + c * step_rows;
                    let base = (v1 + sb_off + c * step_rows * bk_bytes) as usize / 2;
                    assert!(base + 8 <= lds_tn.len());
                    for j in 0..8u32 {
                        lds_tn[base + j as usize] = if valid {
                            encode(row, chunk16 * 8 + j)
                        } else {
                            0
                        };
                    }
                }
            }
            for wave in 0..(shape.wave_m() * shape.wave_n()) {
                let wm = wave & (shape.wave_m() - 1);
                let wn = wave >> shape.wave_m().trailing_zeros();
                for lane in 0..64u32 {
                    let l16 = lane & 15;
                    let lg = lane >> 4;
                    let m_row0 = wm * wtm + l16;
                    let n_row0 = wn * wtn + l16;
                    let swz0 = if bk_bytes == 64 {
                        (l16 >> 1) & 3
                    } else {
                        l16 & 7
                    };
                    for pair in 0..k_pairs {
                        let chunk16 = pair * 4 + lg;
                        let rd_a = (m_row0 << bk_shift) + ((chunk16 ^ swz0) << 4);
                        let rd_b = (n_row0 << bk_shift) + ((chunk16 ^ swz0) << 4);
                        for mi in 0..m_sub {
                            let addr = (rd_a + mi * 16 * bk_bytes) as usize / 2;
                            for j in 0..8u32 {
                                assert_eq!(lds_tn[addr + j as usize], encode(m_row0 + mi * 16, chunk16 * 8 + j));
                            }
                        }
                        for ni in 0..n_sub {
                            let addr = (rd_b + sb_off + ni * 16 * bk_bytes) as usize / 2;
                            for j in 0..8u32 {
                                assert_eq!(lds_tn[addr + j as usize], encode(n_row0 + ni * 16, chunk16 * 8 + j));
                            }
                        }
                    }
                }
            }

            // 2. NN layout verification (BK=128B and BK=64B).
            let mut lds_nn = vec![0xDEADu16; (bm * bk_elems) as usize];
            if bk_bytes == 64 {
                let a_chunks_nn = bm / 64;
                let m_grp_mask = (bm / 4) - 1;
                let k_grp_shift = (bm / 4).trailing_zeros();
                let k_row_shift = a_chunks_nn.trailing_zeros();
                let c16_shift = 3 - k_row_shift;
                let sub_mask = (1u32 << c16_shift) - 1;
                let sub_shift = if a_chunks_nn == 4 { 3u32 } else { 2u32 };
                for tid in 0..threads {
                    let t2 = tid & m_grp_mask;
                    let t3 = tid >> k_grp_shift;
                    let m_base = t2 << 2;
                    let chunk16 = t3 >> c16_shift;
                    let sub_off = (t3 & sub_mask) << sub_shift;
                    let swz_base = ((m_base >> 1) & 3) ^ ((m_base >> 3) & 3);
                    let ds_a_base = (m_base << 6) | (((chunk16 ^ swz_base) << 4) | sub_off);
                    let k_base = t3 << k_row_shift;
                    let mut gld = Vec::with_capacity((a_chunks_nn * 2) as usize);
                    for c in 0..a_chunks_nn {
                        let k_row = k_base + c;
                        assert!(k_row < bk_elems);
                        for j in (0..4u32).step_by(2) {
                            let lo = encode(m_base + j, k_row) as u32;
                            let hi = encode(m_base + j + 1, k_row) as u32;
                            gld.push(lo | (hi << 16));
                        }
                    }
                    if a_chunks_nn == 4 {
                        let (g0, g1, g2, g3, g4, g5, g6, g7) = (
                            gld[0], gld[1], gld[2], gld[3], gld[4], gld[5], gld[6], gld[7],
                        );
                        let writes = [
                            (ds_a_base, v_perm_b32(g2, g0, s86), v_perm_b32(g6, g4, s86)),
                            (ds_a_base + 64, v_perm_b32(g2, g0, s87), v_perm_b32(g6, g4, s87)),
                            ((ds_a_base ^ 16) + 128, v_perm_b32(g3, g1, s86), v_perm_b32(g7, g5, s86)),
                            ((ds_a_base ^ 16) + 192, v_perm_b32(g3, g1, s87), v_perm_b32(g7, g5, s87)),
                        ];
                        for (addr_b, p0, p1) in writes {
                            let a = addr_b as usize / 2;
                            lds_nn[a] = (p0 & 0xFFFF) as u16;
                            lds_nn[a + 1] = (p0 >> 16) as u16;
                            lds_nn[a + 2] = (p1 & 0xFFFF) as u16;
                            lds_nn[a + 3] = (p1 >> 16) as u16;
                        }
                    } else {
                        let (g0, g1, g2, g3) = (gld[0], gld[1], gld[2], gld[3]);
                        let writes = [
                            (ds_a_base, v_perm_b32(g2, g0, s86)),
                            (ds_a_base + 64, v_perm_b32(g2, g0, s87)),
                            ((ds_a_base ^ 16) + 128, v_perm_b32(g3, g1, s86)),
                            ((ds_a_base ^ 16) + 192, v_perm_b32(g3, g1, s87)),
                        ];
                        for (addr_b, p0) in writes {
                            let a = addr_b as usize / 2;
                            lds_nn[a] = (p0 & 0xFFFF) as u16;
                            lds_nn[a + 1] = (p0 >> 16) as u16;
                        }
                    }
                }
            } else {
                let a_chunks = a_chunks_tn;
                assert_eq!(a_chunks, 4);
                let m_hi_count = bm / 64;
                let m_hi_bits = m_hi_count.trailing_zeros();
                let m_hi_mask = m_hi_count - 1;
                let k_hi_shift = 4 + m_hi_bits;
                for tid in 0..threads {
                    let t2 = tid & 7;
                    let t3 = (tid >> 3) & 1;
                    let t4 = (((tid >> 4) & m_hi_mask) << 3) | t2;
                    let t5 = tid >> k_hi_shift;
                    let t6 = ((t5 << 1) | t3) << 2;
                    let m_base = t4 << 3;
                    let ds_a_base = (t4 << 10) | (t3 << 3);
                    let ds_a_kxor = t5 ^ t2;
                    let mut gld = Vec::with_capacity((a_chunks * 4) as usize);
                    for c in 0..a_chunks {
                        let k_row = t6 + c;
                        assert!(k_row < bk_elems);
                        for j in (0..8u32).step_by(2) {
                            let lo = encode(m_base + j, k_row) as u32;
                            let hi = encode(m_base + j + 1, k_row) as u32;
                            gld.push(lo | (hi << 16));
                        }
                    }
                    for p in 0..4u32 {
                        let g0 = gld[p as usize];
                        let g1 = gld[(4 + p) as usize];
                        let g2 = gld[(8 + p) as usize];
                        let g3 = gld[(12 + p) as usize];
                        let pt0 = v_perm_b32(g1, g0, s86);
                        let pt1 = v_perm_b32(g3, g2, s86);
                        let pt2 = v_perm_b32(g1, g0, s87);
                        let pt3 = v_perm_b32(g3, g2, s87);
                        let r0 = p * 2;
                        let r1 = r0 + 1;
                        let a0 = ((ds_a_base | ((r0 ^ ds_a_kxor) << 4)) + r0 * bk_bytes) as usize / 2;
                        let a1 = ((ds_a_base | ((r1 ^ ds_a_kxor) << 4)) + r1 * bk_bytes) as usize / 2;
                        lds_nn[a0] = (pt0 & 0xFFFF) as u16;
                        lds_nn[a0 + 1] = (pt0 >> 16) as u16;
                        lds_nn[a0 + 2] = (pt1 & 0xFFFF) as u16;
                        lds_nn[a0 + 3] = (pt1 >> 16) as u16;
                        lds_nn[a1] = (pt2 & 0xFFFF) as u16;
                        lds_nn[a1 + 1] = (pt2 >> 16) as u16;
                        lds_nn[a1 + 2] = (pt3 & 0xFFFF) as u16;
                        lds_nn[a1 + 3] = (pt3 >> 16) as u16;
                    }
                }
            }
            let mut mismatches = 0usize;
            for wm in 0..shape.wave_m() {
                for lane in 0..64u32 {
                    let l16 = lane & 15;
                    let lg = lane >> 4;
                    let m_row0 = wm * wtm + l16;
                    let swz0 = if bk_bytes == 64 {
                        ((l16 >> 1) & 3) ^ ((l16 >> 3) & 3)
                    } else {
                        (l16 & 7) ^ ((m_row0 >> 3) & 7)
                    };
                    for pair in 0..k_pairs {
                        let chunk16 = pair * 4 + lg;
                        let rd_lds_a = (m_row0 << bk_shift) + ((chunk16 ^ swz0) << 4);
                        for mi in 0..m_sub {
                            let xor_mask = if mi == 0 {
                                0
                            } else if bk_bytes == 64 {
                                ((mi * 2) & 3) << 4
                            } else {
                                (mi * 2) << 4
                            };
                            let addr = ((rd_lds_a ^ xor_mask) + mi * 16 * bk_bytes) as usize / 2;
                            let m_row = m_row0 + mi * 16;
                            for j in 0..8u32 {
                                if lds_nn[addr + j as usize] != encode(m_row, chunk16 * 8 + j) {
                                    mismatches += 1;
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(mismatches, 0, "shape {shape:?} had {mismatches} NN LDS mismatches");
        }
    }

    #[test]
    fn db_kloop_schedule_visits_every_k_tile_once() {
        for n_k in [1u32, 2, 3, 4, 5, 6, 7, 8, 22, 88] {
            let mut next_gld = 0u32;
            let mut stage_k = [None::<u32>; 2];
            let mut gslot_k = [None::<u32>; 2];
            let mut consumed = Vec::new();
            let mut s56 = n_k;

            // Prologue: gld(0)[K0], dsw(0 -> lds0)
            let k0 = next_gld;
            next_gld += 1;
            stage_k[0] = Some(k0);
            if s56 == 1 {
                consumed.push(stage_k[0].expect("stage 0"));
            } else {
                // gld(0)[K1]
                gslot_k[0] = Some(next_gld);
                next_gld += 1;
                if s56 == 2 {
                    // penult1_s0 -> drain_s1
                    consumed.push(stage_k[0].expect("stage 0"));
                    stage_k[1] = gslot_k[0].take();
                    consumed.push(stage_k[1].expect("stage 1"));
                } else {
                    // gld(1)[K2]
                    gslot_k[1] = Some(next_gld);
                    next_gld += 1;
                    let mut cur_stage = 0usize;
                    if s56 != 3 {
                        s56 -= 3;
                        loop {
                            let nxt = cur_stage ^ 1;
                            consumed.push(stage_k[cur_stage].expect("cur stage"));
                            stage_k[nxt] = gslot_k[cur_stage].take();
                            gslot_k[cur_stage] = Some(next_gld);
                            next_gld += 1;
                            s56 -= 1;
                            cur_stage = nxt;
                            if s56 == 0 {
                                break;
                            }
                        }
                    }
                    // penult2_{cur_stage} -> penult1_{cur_stage^1} -> drain_{cur_stage}
                    let nxt = cur_stage ^ 1;
                    consumed.push(stage_k[cur_stage].expect("penult2 stage"));
                    stage_k[nxt] = gslot_k[cur_stage].take();
                    consumed.push(stage_k[nxt].expect("penult1 stage"));
                    stage_k[cur_stage] = gslot_k[nxt].take();
                    consumed.push(stage_k[cur_stage].expect("drain stage"));
                }
            }
            let expected: Vec<u32> = (0..n_k).collect();
            assert_eq!(consumed, expected, "DB+PGR3 schedule mismatch for n_k={n_k}");
            assert_eq!(next_gld, n_k, "gld count mismatch for n_k={n_k}");
            assert_eq!(gslot_k, [None, None], "unconsumed gslot for n_k={n_k}");
        }
    }

    #[test]
    fn cdna3_bf16_db_module_assembles_when_llvm_mc_available() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1")
            || !tc.has_asm_tools()
        {
            return;
        }
        let asm = emit_cdna3_bf16_db_module();
        let raw_hsaco = compile_asm_to_hsaco(&[("cdna3_bf16_db", &asm)], IsaTarget::Gfx942)
            .expect("cdna3_bf16_db.s must assemble and link cleanly on gfx942");
        let metas = cdna3_bf16_db_kernel_metadata_list();
        let hsaco = amda_elf::append_amda_sections_to_hsaco(&raw_hsaco, &metas, None)
            .expect("append .note.amda");
        let parsed = amda_elf::parse_hsaco(&hsaco).expect("parse HSACO");
        assert_eq!(parsed.kernels.len(), CDNA3_BF16_DB_KERNEL_COUNT);
        for kd in &parsed.kernel_descriptors {
            assert_eq!(kd.private_segment_fixed_size, 0);
        }
    }
}
