//! Standalone lazily-JIT-compiled CDNA3/CDNA4 skinny-M, skinny-N, Persistent Stream-K,
//! DB FP8 `128x128`, and CDNA4 `s_setprio` ping-pong `.s` GEMM module
//! (`; AMDA_CDNA_SKINNY_SK_MODULE v1`, **`+0 B` `core_builtin.amda-aot` growth**).
//!
//! Assembles purely via `llvm-mc` + `ld.lld` (no `opt`/`llc`) and caches on disk in
//! [`crate::ArtifactCache`], sharing the exact 120-byte kernarg ABI
//! ([`amda_asm_gemm_kernel_args`]) with [`crate::cdna3_asm_gemm`].
//!
//! Exports:
//! * `gfx942` (`14` kernels, all `<= 64 KiB` LDS):
//!   - Family A (`8` kernels): 4-wave DB `16x16x16` MFMA (`256` thr, `BK=128B`, `1 s_barrier/iter`, `PGR3`):
//!     - `amda_sk_gemm_32x64_{f16,bf16}` (`24 KiB` LDS, `2 WGs/CU`, `88` VGPRs)
//!     - `amda_sk_gemm_32x128_{f16,bf16}` (`40 KiB` LDS, `1 WG/CU`, `100` VGPRs)
//!     - `amda_sk_gemm_128x32_{f16,bf16}` (`40 KiB` LDS, `1 WG/CU`, `100` VGPRs)
//!     - `amda_sk_gemm_64x64_{f16,bf16}` (`32 KiB` LDS, `2 WGs/CU`, `96` VGPRs)
//!   - Family B (`2` kernels): True `.s` Persistent Stream-K (`256` thr, `48 KiB` DB LDS, zero spin-wait):
//!     - `amda_sk_persist_128x64_{f16,bf16}` (`140` VGPRs, disjoint `2*s2+is_head` partial slots)
//!   - Family C (`4` kernels): 8-wave DB `128x128` OCP-to-FNUZ FP8 (`512` thr, `64 KiB` DB LDS, `124` VGPRs):
//!     - `amda_sk_db_128x128_{e4m3_e4m3,e4m3_e5m2,e5m2_e4m3,e5m2_e5m2}`
//! * `gfx950` (`2` kernels, `128 KiB <= 160 KiB` LDS):
//!   - Family D (`2` kernels): Symmetric 2-group `s_setprio` 8-wave ping-pong `256x256` direct-to-LDS:
//!     - `amda_sk_cdna4_pp_256x256_{f16,bf16}` (`240` VGPRs)

use crate::cdna3_asm_gemm::{
    amda_asm_gemm_kernel_args, emit_cdna3_bf16_256x256_nn_interleaved_kernel,
    emit_cdna3_fp8_256x224_interleaved_swar_kernel, emit_cdna3_fp8_256x256_interleaved_swar_kernel,
    emit_cdna3_persist_sk_256x256_fp8_kernel, emit_cdna3_persist_sk_256x256_nn_kernel,
    emit_cdna3_persist_sk_256x256_tn_kernel, emit_fp8_swar_reg, emit_vgpr_udiv_rem,
    interleave_ops, AsmGemmDtype, AMDA_ASM_GEMM_KERNARG_BYTES,
};
use crate::error::CompileError;
use amda_elf::{IsaTarget, KernelMetadata};
use std::fmt::Write as _;

/// Sentinel prefix passed to `cuModuleLoadData` to request the standalone skinny/Stream-K module.
pub const CDNA_SKINNY_SK_MODULE_SENTINEL: &str = "; AMDA_CDNA_SKINNY_SK_MODULE";
/// Versioned cache key tag for [`crate::ArtifactCache`].
pub const CDNA_SKINNY_SK_CACHE_TAG: &[u8] = b"; AMDA_CDNA_SKINNY_SK_MODULE v9";
/// Number of kernels exported on CDNA3 (`gfx942`).
pub const CDNA_SKINNY_SK_GFX942_KERNEL_COUNT: usize = 46;
/// Number of kernels exported on CDNA4 (`gfx950`).
pub const CDNA_SKINNY_SK_GFX950_KERNEL_COUNT: usize = 2;

/// Returns `true` when `data` begins with [`CDNA_SKINNY_SK_MODULE_SENTINEL`].
pub fn is_cdna_skinny_sk_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .strip_suffix(&[0])
        .unwrap_or(data)
        .trim_ascii_start();
    trimmed.starts_with(CDNA_SKINNY_SK_MODULE_SENTINEL.as_bytes())
}

/// Family A 4-wave DB skinny/small shapes on `gfx942`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkinnyDbShape {
    Tile32x16,
    Tile64x16,
    Tile32x64,
    Tile32x128,
    Tile128x32,
    Tile64x64,
}

impl SkinnyDbShape {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Tile32x16 => "32x16",
            Self::Tile64x16 => "64x16",
            Self::Tile32x64 => "32x64",
            Self::Tile32x128 => "32x128",
            Self::Tile128x32 => "128x32",
            Self::Tile64x64 => "64x64",
        }
    }

    pub const fn bm(self) -> u32 {
        match self {
            Self::Tile32x16 | Self::Tile32x64 | Self::Tile32x128 => 32,
            Self::Tile64x16 | Self::Tile64x64 => 64,
            Self::Tile128x32 => 128,
        }
    }

    pub const fn bn(self) -> u32 {
        match self {
            Self::Tile32x16 | Self::Tile64x16 => 16,
            Self::Tile32x64 | Self::Tile64x64 => 64,
            Self::Tile32x128 => 128,
            Self::Tile128x32 => 32,
        }
    }

    pub const fn wave_m(self) -> u32 {
        match self {
            Self::Tile32x64 | Self::Tile32x128 => 1,
            Self::Tile128x32 => 4,
            Self::Tile32x16 | Self::Tile64x16 | Self::Tile64x64 => 2,
        }
    }

    pub const fn wave_n(self) -> u32 {
        match self {
            Self::Tile32x64 | Self::Tile32x128 => 4,
            Self::Tile32x16 | Self::Tile64x16 | Self::Tile128x32 => 1,
            Self::Tile64x64 => 2,
        }
    }

    pub const fn threads(self) -> u32 {
        self.wave_m() * self.wave_n() * 64
    }

    pub const fn bk_bytes(self) -> u32 {
        128
    }

    pub const fn stage_bytes(self) -> u32 {
        (self.bm() + self.bn()) * self.bk_bytes()
    }

    pub const fn lds_bytes(self) -> u32 {
        self.stage_bytes() * 2
    }

    pub const fn accum_offset(self) -> u32 {
        match self {
            Self::Tile32x16 | Self::Tile64x16 | Self::Tile32x64 | Self::Tile64x64 => 80,
            Self::Tile32x128 | Self::Tile128x32 => 84,
        }
    }

    pub const fn acc_regs(self) -> u32 {
        match self {
            Self::Tile32x16 => 4,
            Self::Tile64x16 | Self::Tile32x64 => 8,
            Self::Tile32x128 | Self::Tile128x32 | Self::Tile64x64 => 16,
        }
    }

    pub const fn total_vregs(self) -> u32 {
        self.accum_offset() + self.acc_regs()
    }
}

/// Canonical `(shape, dtype)` list for Family A (`12` kernels).
pub const SKINNY_DB_VARIANTS: [(SkinnyDbShape, AsmGemmDtype); 12] = [
    (SkinnyDbShape::Tile32x16, AsmGemmDtype::F16),
    (SkinnyDbShape::Tile32x16, AsmGemmDtype::Bf16),
    (SkinnyDbShape::Tile64x16, AsmGemmDtype::F16),
    (SkinnyDbShape::Tile64x16, AsmGemmDtype::Bf16),
    (SkinnyDbShape::Tile32x64, AsmGemmDtype::F16),
    (SkinnyDbShape::Tile32x64, AsmGemmDtype::Bf16),
    (SkinnyDbShape::Tile32x128, AsmGemmDtype::F16),
    (SkinnyDbShape::Tile32x128, AsmGemmDtype::Bf16),
    (SkinnyDbShape::Tile128x32, AsmGemmDtype::F16),
    (SkinnyDbShape::Tile128x32, AsmGemmDtype::Bf16),
    (SkinnyDbShape::Tile64x64, AsmGemmDtype::F16),
    (SkinnyDbShape::Tile64x64, AsmGemmDtype::Bf16),
];

/// Canonical FP8 dtype list for Family C (`4` kernels).
pub const DB_128X128_FP8_DTYPES: [AsmGemmDtype; 4] = [
    AsmGemmDtype::E4m3E4m3,
    AsmGemmDtype::E4m3E5m2,
    AsmGemmDtype::E5m2E4m3,
    AsmGemmDtype::E5m2E5m2,
];

/// Returns the canonical symbol name for a Family A skinny DB kernel.
pub fn skinny_db_kernel_name(shape: SkinnyDbShape, dtype: AsmGemmDtype) -> String {
    format!("amda_sk_gemm_{}_{}", shape.tag(), dtype.suffix())
}

/// Returns the canonical symbol name for a Family B Persistent Stream-K `128x64` kernel.
pub fn persist_sk_128x64_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_persist_128x64_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a Family C DB `128x128` FP8 kernel.
pub fn db_128x128_fp8_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_db_128x128_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a Family E `256x256` interleaved-SWAR FP8 kernel.
pub fn swar_256x256_fp8_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_256x256_swar_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a Family F `256x224` interleaved-SWAR FP8 kernel.
pub fn swar_256x224_fp8_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_256x224_swar_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a Family G `256x256` pair-2-transposed NN kernel.
pub fn nn_256x256_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_256x256_nn_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a Family H Persistent Stream-K `256x256` TN kernel.
pub fn persist_sk_256x256_tn_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_persist_256x256_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a Family H Persistent Stream-K `256x256` NN kernel.
pub fn persist_sk_256x256_nn_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_persist_256x256_nn_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a Family H Persistent Stream-K `256x256` FP8 TN kernel.
pub fn persist_sk_256x256_fp8_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_persist_256x256_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a Family D CDNA4 ping-pong `256x256` kernel.
pub fn cdna4_pp_256x256_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_cdna4_pp_256x256_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a high-bandwidth CDNA3 `M=1` TN GEMV kernel (4 rows/WG).
pub fn gemv_tn_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_gemv_tn_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a high-occupancy CDNA3 `M=1` TN GEMV kernel (2 rows/WG).
pub fn gemv_tn_r2_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_gemv_tn_r2_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a max-occupancy CDNA3 `M=1` TN GEMV kernel (1 row/WG).
pub fn gemv_tn_r1_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_gemv_tn_r1_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a zero-LDS CDNA3 `M=1, K<=256` TN GEMV kernel (32 rows/WG).
pub fn gemv_tn_k256_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_gemv_tn_k256_{}", dtype.suffix())
}

/// Returns the canonical symbol name for a zero-LDS CDNA3 `M=1, K<=512` TN GEMV kernel (16 rows/WG).
pub fn gemv_tn_k512_kernel_name(dtype: AsmGemmDtype) -> String {
    format!("amda_sk_gemv_tn_k512_{}", dtype.suffix())
}

/// Returns [`KernelMetadata`] entries for all standalone skinny/Stream-K kernels targeting `target`.
pub fn cdna_skinny_sk_kernel_metadata_list(target: IsaTarget) -> Vec<KernelMetadata> {
    let args = amda_asm_gemm_kernel_args();
    let push_meta = |out: &mut Vec<KernelMetadata>, name: String, lds: u32, threads: u32| {
        out.push(KernelMetadata {
            symbol: format!("{name}.kd"),
            name,
            kernarg_segment_size: AMDA_ASM_GEMM_KERNARG_BYTES,
            group_segment_fixed_size: lds,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: threads,
            args: args.clone(),
        });
    };
    let mut out = Vec::new();
    match target {
        IsaTarget::Gfx942 => {
            for &(shape, dtype) in &SKINNY_DB_VARIANTS {
                push_meta(
                    &mut out,
                    skinny_db_kernel_name(shape, dtype),
                    shape.lds_bytes(),
                    shape.threads(),
                );
            }
            for dtype in [AsmGemmDtype::F16, AsmGemmDtype::Bf16] {
                push_meta(
                    &mut out,
                    persist_sk_128x64_kernel_name(dtype),
                    49_152,
                    256,
                );
            }
            for &dtype in &DB_128X128_FP8_DTYPES {
                push_meta(
                    &mut out,
                    db_128x128_fp8_kernel_name(dtype),
                    65_536,
                    512,
                );
            }
            for &dtype in &DB_128X128_FP8_DTYPES {
                push_meta(
                    &mut out,
                    swar_256x256_fp8_kernel_name(dtype),
                    65_536,
                    512,
                );
            }
            for &dtype in &DB_128X128_FP8_DTYPES {
                push_meta(
                    &mut out,
                    swar_256x224_fp8_kernel_name(dtype),
                    65_536,
                    512,
                );
            }
            for dtype in [AsmGemmDtype::F16, AsmGemmDtype::Bf16] {
                push_meta(&mut out, nn_256x256_kernel_name(dtype), 65_536, 512);
            }
            for dtype in [AsmGemmDtype::F16, AsmGemmDtype::Bf16] {
                push_meta(&mut out, persist_sk_256x256_tn_kernel_name(dtype), 65_536, 512);
                push_meta(&mut out, persist_sk_256x256_nn_kernel_name(dtype), 65_536, 512);
            }
            for &dtype in &DB_128X128_FP8_DTYPES {
                push_meta(&mut out, persist_sk_256x256_fp8_kernel_name(dtype), 65_536, 512);
            }
            for dtype in [AsmGemmDtype::F16, AsmGemmDtype::Bf16] {
                push_meta(&mut out, gemv_tn_kernel_name(dtype), 64, 256);
                push_meta(&mut out, gemv_tn_r2_kernel_name(dtype), 64, 256);
                push_meta(&mut out, gemv_tn_r1_kernel_name(dtype), 16, 256);
                push_meta(&mut out, gemv_tn_k256_kernel_name(dtype), 0, 256);
                push_meta(&mut out, gemv_tn_k512_kernel_name(dtype), 0, 256);
            }
        }
        IsaTarget::Gfx950 => {
            for dtype in [AsmGemmDtype::F16, AsmGemmDtype::Bf16] {
                push_meta(
                    &mut out,
                    cdna4_pp_256x256_kernel_name(dtype),
                    131_072,
                    512,
                );
            }
        }
        _ => {}
    }
    out
}

/// Emits complete AMDGPU assembly for the standalone skinny/Stream-K module targeting `target`.
pub fn emit_cdna_skinny_sk_module(target: IsaTarget) -> Result<String, CompileError> {
    let mut out = String::with_capacity(256 * 1024);
    match target {
        IsaTarget::Gfx942 => {
            out.push_str(".amdgcn_target \"amdgcn-amd-amdhsa--gfx942\"\n");
            let mut kid = 0usize;
            for &(shape, dtype) in &SKINNY_DB_VARIANTS {
                emit_family_ac_db_kernel(
                    &mut out,
                    kid,
                    &skinny_db_kernel_name(shape, dtype),
                    shape.bm(),
                    shape.bn(),
                    shape.wave_m(),
                    shape.wave_n(),
                    dtype,
                    shape.accum_offset(),
                );
                kid += 1;
            }
            for dtype in [AsmGemmDtype::F16, AsmGemmDtype::Bf16] {
                emit_persist_sk_128x64_kernel(&mut out, kid, dtype);
                kid += 1;
            }
            for &dtype in &DB_128X128_FP8_DTYPES {
                emit_family_ac_db_kernel(
                    &mut out,
                    kid,
                    &db_128x128_fp8_kernel_name(dtype),
                    128,
                    128,
                    4,
                    2,
                    dtype,
                    92,
                );
                kid += 1;
            }
            for (idx, &dtype) in DB_128X128_FP8_DTYPES.iter().enumerate() {
                emit_cdna3_fp8_256x256_interleaved_swar_kernel(
                    &mut out,
                    200 + idx,
                    &swar_256x256_fp8_kernel_name(dtype),
                    dtype,
                );
            }
            for (idx, &dtype) in DB_128X128_FP8_DTYPES.iter().enumerate() {
                emit_cdna3_fp8_256x224_interleaved_swar_kernel(
                    &mut out,
                    220 + idx,
                    &swar_256x224_fp8_kernel_name(dtype),
                    dtype,
                );
            }
            for (idx, dtype) in [AsmGemmDtype::F16, AsmGemmDtype::Bf16].into_iter().enumerate() {
                emit_cdna3_bf16_256x256_nn_interleaved_kernel(
                    &mut out,
                    240 + idx,
                    &nn_256x256_kernel_name(dtype),
                    dtype,
                );
            }
            for (idx, dtype) in [AsmGemmDtype::F16, AsmGemmDtype::Bf16].into_iter().enumerate() {
                emit_cdna3_persist_sk_256x256_tn_kernel(
                    &mut out,
                    260 + idx,
                    &persist_sk_256x256_tn_kernel_name(dtype),
                    dtype,
                );
                emit_cdna3_persist_sk_256x256_nn_kernel(
                    &mut out,
                    270 + idx,
                    &persist_sk_256x256_nn_kernel_name(dtype),
                    dtype,
                );
            }
            for (idx, &dtype) in DB_128X128_FP8_DTYPES.iter().enumerate() {
                emit_cdna3_persist_sk_256x256_fp8_kernel(
                    &mut out,
                    280 + idx,
                    &persist_sk_256x256_fp8_kernel_name(dtype),
                    dtype,
                );
            }
            for (idx, dtype) in [AsmGemmDtype::F16, AsmGemmDtype::Bf16].into_iter().enumerate() {
                emit_gemv_tn_kernel_rows(&mut out, 300 + idx, dtype, 4);
                emit_gemv_tn_kernel_rows(&mut out, 310 + idx, dtype, 2);
                emit_gemv_tn_kernel_rows(&mut out, 320 + idx, dtype, 1);
                emit_gemv_tn_shortk_kernel(&mut out, 330 + idx, dtype, 256);
                emit_gemv_tn_shortk_kernel(&mut out, 340 + idx, dtype, 512);
            }
        }
        IsaTarget::Gfx950 => {
            out.push_str(".amdgcn_target \"amdgcn-amd-amdhsa--gfx950\"\n");
            for (kid, dtype) in [AsmGemmDtype::F16, AsmGemmDtype::Bf16].into_iter().enumerate() {
                emit_cdna4_pp_256x256_kernel(&mut out, kid, dtype);
            }
        }
        _ => {
            return Err(CompileError::LoweringError(format!(
                "CDNA skinny/Stream-K module requires gfx942 or gfx950 (got {target})"
            )));
        }
    }
    // Standard CDNA `s_nop 0` trailing prefetch cushion after `.text`.
    out.push_str("  .text\n  .p2alignl 6, 0xbf800000\n  .fill 256, 4, 0xbf800000\n");
    Ok(out)
}

fn mfma_16x16_mnem(dtype: AsmGemmDtype) -> &'static str {
    match dtype {
        AsmGemmDtype::F16 => "v_mfma_f32_16x16x16_f16",
        AsmGemmDtype::Bf16 => "v_mfma_f32_16x16x16bf16_1k",
        AsmGemmDtype::E4m3E4m3 => "v_mfma_f32_16x16x32_fp8_fp8",
        AsmGemmDtype::E4m3E5m2 => "v_mfma_f32_16x16x32_fp8_bf8",
        AsmGemmDtype::E5m2E4m3 => "v_mfma_f32_16x16x32_bf8_fp8",
        AsmGemmDtype::E5m2E5m2 => "v_mfma_f32_16x16x32_bf8_bf8",
    }
}

fn emit_kernarg_loads_and_zero_acc(out: &mut String, name: &str, acc_regs: u32) {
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
}

fn emit_scale_load_mul(out: &mut String, lpfx: &str, guard_split_k: bool) {
    out.push_str("  s_mov_b32 s70, s34\n");
    if guard_split_k {
        let _ = write!(
            out,
            "  s_cmp_gt_u32 s36, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_skip_scales\n"
        );
    }
    let _ = write!(
        out,
        "  s_or_b64 s[72:73], s[24:25], s[24:25]\n\
         \x20 s_cbranch_scc0 {lpfx}_no_asc\n\
         \x20 s_load_dword s74, s[24:25], 0x0 glc\n\
         {lpfx}_no_asc:\n\
         \x20 s_or_b64 s[72:73], s[26:27], s[26:27]\n\
         \x20 s_cbranch_scc0 {lpfx}_no_bsc\n\
         \x20 s_load_dword s75, s[26:27], 0x0 glc\n\
         {lpfx}_no_bsc:\n\
         \x20 s_waitcnt lgkmcnt(0)\n\
         \x20 s_or_b64 s[72:73], s[24:25], s[24:25]\n\
         \x20 s_cbranch_scc0 {lpfx}_no_amul\n\
         \x20 v_mov_b32_e32 v14, s70\n\
         \x20 v_mov_b32_e32 v15, s74\n\
         \x20 v_mul_f32_e32 v14, v14, v15\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s70, v14\n\
         {lpfx}_no_amul:\n\
         \x20 s_or_b64 s[72:73], s[26:27], s[26:27]\n\
         \x20 s_cbranch_scc0 {lpfx}_skip_scales\n\
         \x20 v_mov_b32_e32 v14, s70\n\
         \x20 v_mov_b32_e32 v15, s75\n\
         \x20 v_mul_f32_e32 v14, v14, v15\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s70, v14\n\
         {lpfx}_skip_scales:\n"
    );
}

fn emit_cdna3_cvts(out: &mut String, mode: &str) {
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
}

#[allow(clippy::too_many_arguments)]
fn emit_wtm32_store_modes(
    out: &mut String,
    lpfx: &str,
    bm: u32,
    bn: u32,
    wave_m: u32,
    wave_n: u32,
    exit_lbl: &str,
    include_splitk_mode: bool,
) {
    let wtm = bm / wave_m;
    let wtn = bn / wave_n;
    debug_assert!(wtm == 32 || wtm == 16);
    let wave_m_mask = wave_m - 1;
    let wave_m_shift = wave_m.trailing_zeros();
    let m_sub = wtm / 16;
    let n_sub = wtn / 16;
    let _ = write!(
        out,
        "  v_and_b32_e32 v16, {wave_m_mask}, v1\n\
         \x20 v_lshrrev_b32_e32 v17, {wave_m_shift}, v1\n\
         \x20 s_mov_b32 s78, {wtm}\n\
         \x20 s_mov_b32 s79, {wtn}\n\
         \x20 v_mul_lo_u32 v16, s78, v16\n\
         \x20 v_mul_lo_u32 v17, s79, v17\n\
         \x20 v_add_u32_e32 v16, s45, v16\n\
         \x20 v_add_u32_e32 v17, s46, v17\n\
         \x20 v_lshlrev_b32_e32 v18, 2, v4\n\
         \x20 v_add_u32_e32 v16, v16, v18\n\
         \x20 v_add_u32_e32 v17, v17, v3\n"
    );
    if include_splitk_mode {
        let _ = write!(
            out,
            "  s_cmp_gt_u32 s36, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_epi_splitk\n"
        );
    }
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s35, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_f16\n\
         \x20 s_cmp_eq_u32 s35, 2\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_bf16\n\
         \x20 s_branch {lpfx}_epi_f32\n"
    );

    let modes: &[&str] = if include_splitk_mode {
        &["f16", "bf16", "f32", "splitk"]
    } else {
        &["f16", "bf16", "f32"]
    };
    let col_stride = wtm * 2 + 8; // 72 B
    let wave_lds_bytes = 16 * col_stride; // 1152 B
    for &mode in modes {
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
                 \x20 s_barrier\n\
                 \x20 s_mov_b32 s72, {wave_lds_bytes}\n\
                 \x20 s_mov_b32 s73, {col_stride}\n\
                 \x20 v_mul_lo_u32 v19, s72, v1\n\
                 \x20 v_mul_lo_u32 v21, s73, v3\n\
                 \x20 v_add_u32_e32 v19, v19, v21\n\
                 \x20 v_lshlrev_b32_e32 v21, 3, v4\n\
                 \x20 v_add_u32_e32 v19, v19, v21\n\
                 \x20 v_mul_lo_u32 v20, s72, v1\n"
            );
            if wtm == 16 {
                let _ = write!(
                    out,
                    "  v_lshrrev_b32_e32 v21, 1, v2\n\
                     \x20 v_and_b32_e32 v21, 15, v21\n\
                     \x20 v_mul_lo_u32 v22, s73, v21\n\
                     \x20 v_add_u32_e32 v20, v20, v22\n\
                     \x20 v_and_b32_e32 v22, 1, v2\n\
                     \x20 v_lshlrev_b32_e32 v23, 4, v22\n\
                     \x20 v_add_u32_e32 v20, v20, v23\n"
                );
            } else {
                let _ = write!(
                    out,
                    "  v_lshrrev_b32_e32 v21, 2, v2\n\
                     \x20 v_mul_lo_u32 v22, s73, v21\n\
                     \x20 v_add_u32_e32 v20, v20, v22\n\
                     \x20 v_and_b32_e32 v22, 3, v2\n\
                     \x20 v_lshlrev_b32_e32 v23, 4, v22\n\
                     \x20 v_add_u32_e32 v20, v20, v23\n"
                );
            }
            let _ = write!(
                out,
                "  v_and_b32_e32 v26, {wave_m_mask}, v1\n\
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
                 \x20 v_mov_b32_e32 v28, 16\n\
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
                 \x20 s_nop 1\n"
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
                    emit_cdna3_cvts(out, mode);
                    let ds_off = mi * 16 * 2;
                    let _ = writeln!(out, "  ds_write_b64 v19, v[36:37] offset:{ds_off}");
                }
                if wtm == 16 {
                    out.push_str(
                        "  s_waitcnt lgkmcnt(0)\n\
                         \x20 ds_read_b128 v[32:35], v20 offset:0\n\
                         \x20 s_waitcnt lgkmcnt(0)\n\
                         \x20 v_cmp_lt_u32_e64 s[78:79], v18, s29\n\
                         \x20 v_cmp_lt_u32_e64 s[50:51], v2, 32\n\
                         \x20 s_and_b64 s[78:79], s[78:79], s[50:51]\n\
                         \x20 s_and_saveexec_b64 s[80:81], s[78:79]\n\
                         \x20 global_store_dwordx4 v[24:25], v[32:35], off\n\
                         \x20 s_mov_b64 exec, s[48:49]\n",
                    );
                } else {
                    out.push_str(
                        "  s_waitcnt lgkmcnt(0)\n\
                         \x20 ds_read_b128 v[32:35], v20 offset:0\n\
                         \x20 s_waitcnt lgkmcnt(0)\n\
                         \x20 v_cmp_lt_u32_e64 s[78:79], v18, s29\n\
                         \x20 s_and_saveexec_b64 s[80:81], s[78:79]\n\
                         \x20 global_store_dwordx4 v[24:25], v[32:35], off\n\
                         \x20 s_mov_b64 exec, s[48:49]\n",
                    );
                }
                if ni + 1 < n_sub {
                    out.push_str(
                        "  v_add_u32_e32 v18, 16, v18\n\
                         \x20 v_add_co_u32 v24, vcc, s72, v24\n\
                         \x20 v_mov_b32_e32 v26, s73\n\
                         \x20 v_addc_co_u32 v25, vcc, v26, v25, vcc\n",
                    );
                }
            }
            let _ = writeln!(out, "  s_branch {exit_lbl}\n{edge_lbl}:");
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
                if mode == "f16" || mode == "bf16" {
                    emit_cdna3_cvts(out, mode);
                    out.push_str(
                        "  s_and_saveexec_b64 s[80:81], s[78:79]\n\
                         \x20 global_store_dwordx2 v[26:27], v[36:37], off\n\
                         \x20 s_mov_b64 exec, s[48:49]\n",
                    );
                } else {
                    out.push_str(
                        "  s_and_saveexec_b64 s[80:81], s[78:79]\n\
                         \x20 global_store_dwordx4 v[26:27], v[32:35], off\n\
                         \x20 s_mov_b64 exec, s[48:49]\n",
                    );
                }
            }
        }
        let _ = writeln!(out, "  s_branch {exit_lbl}");
    }
}

/// Emits the DB `PGR3` (`k_pairs == 2`, `BK=128B`, `1 s_barrier/iter`) K-loop shared by Families A, B, and C.
#[allow(clippy::too_many_arguments)]
fn emit_db_pgr3_kloop_kp2(
    out: &mut String,
    lpfx: &str,
    tag: &str,
    bk_bytes: u32,
    stage_bytes: u32,
    sb_off: u32,
    step_rows: u32,
    a_chunks: u32,
    b_chunks: u32,
    gld_a_voff_base: u32,
    gld_b_voff_base: u32,
    rd_lds_a_base: u32,
    rd_lds_b_base: u32,
    gld0_base: u32,
    gld_slot_regs: u32,
    op_base: u32,
    m_sub: u32,
    n_sub: u32,
    dtype: AsmGemmDtype,
    do_san: bool,
    nt_a: bool,
    swar_vt0: u32,
    epi_lbl: &str,
) {
    let total_gld = a_chunks + b_chunks;
    let pair_a_regs = m_sub * 4;
    let pair_b_regs = n_sub * 4;
    let pair_stride = pair_a_regs + pair_b_regs;
    let mfma_mnem = mfma_16x16_mnem(dtype);
    let a_nt = if nt_a { " nt" } else { "" };

    let gld_ops = |gslot: u32| -> Vec<String> {
        let gbase = gld0_base + gslot * gld_slot_regs;
        let mut ops = Vec::with_capacity(total_gld as usize);
        for c in 0..a_chunks {
            let vdst = gbase + c * 4;
            ops.push(format!(
                "  buffer_load_dwordx4 v[{vdst}:{}], v{}, s[60:63], s55 offen{a_nt}\n",
                vdst + 3,
                gld_a_voff_base + c
            ));
        }
        for c in 0..b_chunks {
            let vdst = gbase + a_chunks * 4 + c * 4;
            ops.push(format!(
                "  buffer_load_dwordx4 v[{vdst}:{}], v{}, s[64:67], s55 offen\n",
                vdst + 3,
                gld_b_voff_base + c
            ));
        }
        ops
    };

    let dsw_ops = |gslot: u32, lds_base: u32| -> Vec<String> {
        let gbase = gld0_base + gslot * gld_slot_regs;
        let mut ops = Vec::with_capacity(total_gld as usize);
        for c in 0..a_chunks {
            let vsrc = gbase + c * 4;
            let off = lds_base + c * step_rows * bk_bytes;
            let mut blk = String::new();
            if do_san {
                for r in 0..4u32 {
                    emit_fp8_swar_reg(&mut blk, vsrc + r, swar_vt0);
                }
            }
            let _ = writeln!(blk, "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}", vsrc + 3);
            ops.push(blk);
        }
        for c in 0..b_chunks {
            let vsrc = gbase + a_chunks * 4 + c * 4;
            let off = lds_base + sb_off + c * step_rows * bk_bytes;
            let mut blk = String::new();
            if do_san {
                for r in 0..4u32 {
                    emit_fp8_swar_reg(&mut blk, vsrc + r, swar_vt0);
                }
            }
            let _ = writeln!(blk, "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}", vsrc + 3);
            ops.push(blk);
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
            ops.push(format!(
                "  ds_read_b128 v[{vdst}:{}], v{} offset:{off}\n",
                vdst + 3,
                rd_lds_a_base + pair
            ));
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

    let emit_stage = |out: &mut String, cur_stage: u32, wait_vmcnt: u32, do_gld: bool| {
        let cur_lds = cur_stage * stage_bytes;
        let nxt_lds = (cur_stage ^ 1) * stage_bytes;
        out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
        let mut mf0 = mfma_half_ops(0, 0);
        mf0.extend(mfma_half_ops(0, 1));
        let r1 = dsr_ops(1, 1, cur_lds);
        interleave_ops(out, &mf0, &r1);
        out.push_str("  s_setprio 0\n");

        let _ = writeln!(
            out,
            "  s_waitcnt vmcnt({wait_vmcnt}) lgkmcnt(0)\n  s_setprio 1"
        );
        let mf1_0 = mfma_half_ops(1, 0);
        let dsw = dsw_ops(cur_stage, nxt_lds);
        interleave_ops(out, &mf1_0, &dsw);
        out.push_str("  s_setprio 0\n");

        out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_setprio 1\n");
        let mf1_1 = mfma_half_ops(1, 1);
        let r0 = dsr_ops(0, 0, nxt_lds);
        if do_gld {
            let g = gld_ops(cur_stage);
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

    // Prologue: load K0 into LDS stage 0.
    for op in gld_ops(0) {
        out.push_str(&op);
    }
    let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
    out.push_str("  s_waitcnt vmcnt(0)\n");
    if do_san {
        for r in 0..gld_slot_regs {
            emit_fp8_swar_reg(out, gld0_base + r, swar_vt0);
        }
    }
    // Emit raw ds_write without repeating sanitize in prologue.
    for c in 0..a_chunks {
        let vsrc = gld0_base + c * 4;
        let off = c * step_rows * bk_bytes;
        let _ = writeln!(out, "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}", vsrc + 3);
    }
    for c in 0..b_chunks {
        let vsrc = gld0_base + a_chunks * 4 + c * 4;
        let off = sb_off + c * step_rows * bk_bytes;
        let _ = writeln!(out, "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}", vsrc + 3);
    }
    out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n");
    for op in dsr_ops(0, 0, 0) {
        out.push_str(&op);
    }
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s56, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_{tag}_drain_s0\n"
    );
    for op in gld_ops(0) {
        out.push_str(&op);
    }
    let _ = write!(
        out,
        "  s_add_u32 s55, s55, {bk_bytes}\n\
         \x20 s_cmp_eq_u32 s56, 2\n\
         \x20 s_cbranch_scc1 {lpfx}_{tag}_penult1_s0\n"
    );
    for op in gld_ops(1) {
        out.push_str(&op);
    }
    let _ = write!(
        out,
        "  s_add_u32 s55, s55, {bk_bytes}\n\
         \x20 s_cmp_eq_u32 s56, 3\n\
         \x20 s_cbranch_scc1 {lpfx}_{tag}_penult2_s0\n\
         \x20 s_sub_u32 s56, s56, 3\n\
         {lpfx}_{tag}_loop_s0:\n"
    );
    emit_stage(out, 0, total_gld, true);
    let _ = write!(
        out,
        "  s_add_u32 s55, s55, {bk_bytes}\n\
         \x20 s_sub_u32 s56, s56, 1\n\
         \x20 s_cmp_eq_u32 s56, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_{tag}_penult2_s1\n\
         {lpfx}_{tag}_loop_s1:\n"
    );
    emit_stage(out, 1, total_gld, true);
    let _ = write!(
        out,
        "  s_add_u32 s55, s55, {bk_bytes}\n\
         \x20 s_sub_u32 s56, s56, 1\n\
         \x20 s_cmp_gt_u32 s56, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_{tag}_loop_s0\n\
         {lpfx}_{tag}_penult2_s0:\n"
    );
    emit_stage(out, 0, total_gld, false);
    let _ = writeln!(out, "{lpfx}_{tag}_penult1_s1:");
    emit_stage(out, 1, 0, false);
    let _ = writeln!(
        out,
        "  s_branch {lpfx}_{tag}_drain_s0\n{lpfx}_{tag}_penult2_s1:"
    );
    emit_stage(out, 1, total_gld, false);
    let _ = writeln!(out, "{lpfx}_{tag}_penult1_s0:");
    emit_stage(out, 0, 0, false);
    let _ = writeln!(
        out,
        "  s_branch {lpfx}_{tag}_drain_s1\n{lpfx}_{tag}_drain_s0:"
    );
    emit_drain(out, 0);
    let _ = writeln!(out, "  s_branch {epi_lbl}\n{lpfx}_{tag}_drain_s1:");
    emit_drain(out, 1);
    let _ = writeln!(out, "  s_branch {epi_lbl}");
}

#[allow(clippy::too_many_arguments)]
fn emit_single_pass_splitk_reduce(
    out: &mut String,
    lpfx: &str,
    bm: u32,
    bn: u32,
    wtm: u32,
    wtn: u32,
    total_quads: u32,
    exit_lbl: &str,
) {
    let tile_elems = bm * bn;
    let wave_elems = wtm * wtn;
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
         \x20 s_cbranch_scc1 {exit_lbl}\n\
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
}

#[allow(clippy::too_many_arguments)]
fn emit_lds_coords_and_gld_addrs(
    out: &mut String,
    bm: u32,
    bn: u32,
    bk_bytes: u32,
    threads: u32,
    wave_m: u32,
    wave_n: u32,
    gld_a_voff_base: u32,
    gld_b_voff_base: u32,
    rd_lds_a_base: u32,
    rd_lds_b_base: u32,
    scratch: u32,
) {
    let chunks_per_row = bk_bytes / 16;
    let chunks_shift = chunks_per_row.trailing_zeros();
    let chunk_mask = chunks_per_row - 1;
    let bk_shift = bk_bytes.trailing_zeros();
    let step_rows = threads / chunks_per_row;
    let a_chunks = bm / step_rows;
    let b_chunks = bn / step_rows;
    debug_assert_eq!(bm % step_rows, 0);
    debug_assert_eq!(bn % step_rows, 0);
    let wtm = bm / wave_m;
    let wtn = bn / wave_n;
    let wave_m_mask = wave_m - 1;
    let wave_m_shift = wave_m.trailing_zeros();

    let (t0, t1, t2, t3, t4, t5, t6) = (
        scratch,
        scratch + 1,
        scratch + 2,
        scratch + 3,
        scratch + 4,
        scratch + 5,
        scratch + 6,
    );
    let _ = write!(
        out,
        "  v_lshrrev_b32_e32 v{t0}, {chunks_shift}, v0\n\
         \x20 v_and_b32_e32 v{t1}, {chunk_mask}, v0\n\
         \x20 v_and_b32_e32 v{t2}, 7, v{t0}\n\
         \x20 v_xor_b32_e32 v{t2}, v{t1}, v{t2}\n\
         \x20 v_lshlrev_b32_e32 v{t2}, 4, v{t2}\n\
         \x20 v_lshlrev_b32_e32 v{t3}, {bk_shift}, v{t0}\n\
         \x20 v_or_b32_e32 v1, v{t3}, v{t2}\n\
         \x20 v_lshlrev_b32_e32 v{t1}, 4, v{t1}\n"
    );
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
    }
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
         \x20 v_add_u32_e32 v{t1}, v{t1}, v{t6}\n\
         \x20 v_lshlrev_b32_e32 v{t0}, {bk_shift}, v{t0}\n\
         \x20 v_lshlrev_b32_e32 v{t1}, {bk_shift}, v{t1}\n\
         \x20 v_and_b32_e32 v{t2}, 7, v{t6}\n"
    );
    for pair in 0..2u32 {
        let p_off = pair * 4;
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

fn emit_amdhsa_trailer(
    out: &mut String,
    kid: usize,
    name: &str,
    exit_lbl: &str,
    lds_bytes: u32,
    total_vregs: u32,
    accum_off: u32,
) {
    let _ = write!(
        out,
        "{exit_lbl}:\n\
         \x20 s_endpgm\n\
         .Lsk_end_{kid}:\n\
         \x20 .size {name}, .Lsk_end_{kid}-{name}\n\n\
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

#[allow(clippy::too_many_arguments)]
fn emit_family_ac_db_kernel(
    out: &mut String,
    kid: usize,
    name: &str,
    bm: u32,
    bn: u32,
    wave_m: u32,
    wave_n: u32,
    dtype: AsmGemmDtype,
    accum_off: u32,
) {
    let lpfx = format!(".Lsk{kid}");
    let bk_bytes = 128u32;
    let bk_elems = bk_bytes / dtype.elem_bytes();
    let bk_elems_shift = bk_elems.trailing_zeros();
    let bm_shift = bm.trailing_zeros();
    let bn_shift = bn.trailing_zeros();
    let threads = wave_m * wave_n * 64;
    let step_rows = threads / (bk_bytes / 16);
    let a_chunks = bm / step_rows;
    let b_chunks = bn / step_rows;
    let total_gld = a_chunks + b_chunks;
    let wtm = bm / wave_m;
    let wtn = bn / wave_n;
    let m_sub = wtm / 16;
    let n_sub = wtn / 16;
    let acc_regs = m_sub * n_sub * 4;
    let total_vregs = accum_off + acc_regs;
    let stage_bytes = (bm + bn) * bk_bytes;
    let lds_bytes = stage_bytes * 2;
    let sb_off = bm * bk_bytes;

    let gld_a_voff_base = 2u32;
    let gld_b_voff_base = gld_a_voff_base + a_chunks;
    let rd_lds_a_base = gld_b_voff_base + b_chunks;
    let rd_lds_b_base = rd_lds_a_base + 2;
    let swar_vt0 = rd_lds_b_base + 2;
    let gld0_base = (if dtype.is_fp8() {
        swar_vt0 + 1
    } else {
        swar_vt0
    })
    .next_multiple_of(4);
    let gld_slot_regs = total_gld * 4;
    let op_base = gld0_base + 2 * gld_slot_regs;
    let pair_stride = (m_sub + n_sub) * 4;
    debug_assert!(
        op_base + 2 * pair_stride <= accum_off,
        "{name}: op_end={} > accum_off={accum_off}",
        op_base + 2 * pair_stride
    );
    debug_assert!(accum_off.is_multiple_of(4) && accum_off >= 80 && total_vregs <= 256);
    debug_assert!(lds_bytes <= 65_536);

    emit_kernarg_loads_and_zero_acc(out, name, acc_regs);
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
         \x20 s_lshr_b32 s68, s68, {bm_shift}\n\
         \x20 s_add_u32 s69, s29, {}\n\
         \x20 s_lshr_b32 s69, s69, {bn_shift}\n\
         \x20 s_mul_i32 s70, s68, s69\n\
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
         \x20 v_mov_b32_e32 v15, s72\n",
        bm - 1,
        bn - 1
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
         \x20 s_mov_b32 s56, s71\n\
         \x20 s_cmp_le_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_sk_done\n\
         \x20 s_mov_b32 s44, s3\n\
         \x20 v_mov_b32_e32 v14, s71\n\
         \x20 v_mov_b32_e32 v15, s36\n",
        bk_elems - 1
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
         \x20 s_lshl_b32 s55, s75, 7\n\
         {lpfx}_sk_done:\n\
         \x20 s_and_b32 s60, s16, -1\n\
         \x20 s_and_b32 s61, s17, 0xffff\n\
         \x20 s_mul_i32 s62, s28, s31\n\
         \x20 s_mov_b32 s63, 0x20000\n\
         \x20 s_and_b32 s64, s18, -1\n\
         \x20 s_and_b32 s65, s19, 0xffff\n\
         \x20 s_mul_i32 s66, s29, s32\n\
         \x20 s_mov_b32 s67, 0x20000\n\
         \x20 s_mov_b32 s52, 0xffff0000\n\
         \x20 s_mov_b32 s53, 0x7f7f7f7f\n\
         \x20 s_mov_b32 s58, 0x7fc00000\n"
    );

    emit_lds_coords_and_gld_addrs(
        out,
        bm,
        bn,
        bk_bytes,
        threads,
        wave_m,
        wave_n,
        gld_a_voff_base,
        gld_b_voff_base,
        rd_lds_a_base,
        rd_lds_b_base,
        gld0_base,
    );

    let epi_lbl = format!("{lpfx}_epi");
    let nt_a = bn == 16;
    if dtype.is_fp8() {
        let _ = write!(
            out,
            "  s_bitcmp1_b32 s37, 8\n\
             \x20 s_cbranch_scc1 {lpfx}_go_fast\n"
        );
        emit_db_pgr3_kloop_kp2(
            out,
            &lpfx,
            "san",
            bk_bytes,
            stage_bytes,
            sb_off,
            step_rows,
            a_chunks,
            b_chunks,
            gld_a_voff_base,
            gld_b_voff_base,
            rd_lds_a_base,
            rd_lds_b_base,
            gld0_base,
            gld_slot_regs,
            op_base,
            m_sub,
            n_sub,
            dtype,
            true,
            nt_a,
            swar_vt0,
            &epi_lbl,
        );
        let _ = writeln!(out, "{lpfx}_go_fast:");
        emit_db_pgr3_kloop_kp2(
            out,
            &lpfx,
            "fast",
            bk_bytes,
            stage_bytes,
            sb_off,
            step_rows,
            a_chunks,
            b_chunks,
            gld_a_voff_base,
            gld_b_voff_base,
            rd_lds_a_base,
            rd_lds_b_base,
            gld0_base,
            gld_slot_regs,
            op_base,
            m_sub,
            n_sub,
            dtype,
            false,
            nt_a,
            swar_vt0,
            &epi_lbl,
        );
    } else {
        emit_db_pgr3_kloop_kp2(
            out,
            &lpfx,
            "main",
            bk_bytes,
            stage_bytes,
            sb_off,
            step_rows,
            a_chunks,
            b_chunks,
            gld_a_voff_base,
            gld_b_voff_base,
            rd_lds_a_base,
            rd_lds_b_base,
            gld0_base,
            gld_slot_regs,
            op_base,
            m_sub,
            n_sub,
            dtype,
            false,
            nt_a,
            swar_vt0,
            &epi_lbl,
        );
    }

    let _ = write!(
        out,
        "{epi_lbl}:\n\
         \x20 v_lshrrev_b32_e32 v1, 6, v0\n\
         \x20 v_and_b32_e32 v2, 63, v0\n\
         \x20 v_and_b32_e32 v3, 15, v2\n\
         \x20 v_lshrrev_b32_e32 v4, 4, v2\n"
    );
    let exit_lbl = format!("{lpfx}_exit");
    emit_single_pass_splitk_reduce(out, &lpfx, bm, bn, wtm, wtn, m_sub * n_sub, &exit_lbl);
    let _ = writeln!(out, "{lpfx}_epi_store:");
    emit_scale_load_mul(out, &lpfx, true);
    emit_wtm32_store_modes(out, &lpfx, bm, bn, wave_m, wave_n, &exit_lbl, true);
    emit_amdhsa_trailer(out, kid, name, &exit_lbl, lds_bytes, total_vregs, accum_off);
}

/// Family B: True `.s` Persistent Stream-K `amda_sk_persist_128x64_{f16,bf16}` (`gfx942`).
///
/// Zero-spin-wait, deadlock-free arrival reduction with disjoint `2*s2 + is_head` partial slots.
fn emit_persist_sk_128x64_kernel(out: &mut String, kid: usize, dtype: AsmGemmDtype) {
    let name = persist_sk_128x64_kernel_name(dtype);
    let lpfx = format!(".Lsk{kid}");
    let bm = 128u32;
    let bn = 64u32;
    let bk_bytes = 128u32;
    let wave_m = 4u32;
    let wave_n = 1u32;
    let threads = 256u32;
    let step_rows = 32u32;
    let a_chunks = 4u32;
    let b_chunks = 2u32;
    let m_sub = 2u32;
    let n_sub = 4u32;
    let acc_regs = 32u32;
    let stage_bytes = (bm + bn) * bk_bytes; // 24,576 B
    let lds_bytes = stage_bytes * 2; // 49,152 B
    let sb_off = bm * bk_bytes; // 16,384 B
    let gld_a_voff_base = 2u32;
    let gld_b_voff_base = 6u32;
    let rd_lds_a_base = 8u32;
    let rd_lds_b_base = 10u32;
    let gld0_base = 12u32;
    let gld_slot_regs = 24u32;
    let op_base = 60u32;
    let accum_off = 108u32;
    let total_vregs = accum_off + acc_regs; // 140 <= 256

    emit_kernarg_loads_and_zero_acc(out, &name, acc_regs);
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s28, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s29, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s30, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_lg_u32 s4, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_add_u32 s86, s28, 127\n\
         \x20 s_lshr_b32 s86, s86, 7\n\
         \x20 s_add_u32 s87, s29, 63\n\
         \x20 s_lshr_b32 s87, s87, 6\n\
         \x20 s_mul_i32 s40, s86, s87\n\
         \x20 s_add_u32 s88, s30, 63\n\
         \x20 s_lshr_b32 s88, s88, 6\n\
         \x20 s_cmp_eq_u32 s88, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_mul_i32 s70, s40, s88\n\
         \x20 s_max_u32 s43, s36, 1\n\
         \x20 s_min_u32 s43, s43, s70\n\
         \x20 s_cmp_ge_u32 s2, s43\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 v_mov_b32_e32 v14, s70\n\
         \x20 v_mov_b32_e32 v15, s43\n"
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s89, v16\n\
         \x20 v_readfirstlane_b32 s90, v17\n\
         \x20 s_add_u32 s71, s89, 1\n\
         \x20 s_mul_i32 s91, s90, s71\n\
         \x20 s_min_u32 s72, s2, s90\n\
         \x20 s_mul_i32 s92, s2, s89\n\
         \x20 s_add_u32 s92, s92, s72\n\
         \x20 s_add_u32 s73, s2, 1\n\
         \x20 s_min_u32 s74, s73, s90\n\
         \x20 s_mul_i32 s93, s73, s89\n\
         \x20 s_add_u32 s93, s93, s74\n\
         \x20 s_and_b32 s60, s16, -1\n\
         \x20 s_and_b32 s61, s17, 0xffff\n\
         \x20 s_mul_i32 s62, s28, s31\n\
         \x20 s_mov_b32 s63, 0x20000\n\
         \x20 s_and_b32 s64, s18, -1\n\
         \x20 s_and_b32 s65, s19, 0xffff\n\
         \x20 s_mul_i32 s66, s29, s32\n\
         \x20 s_mov_b32 s67, 0x20000\n\
         \x20 s_mov_b32 s52, 0xffff0000\n\
         \x20 s_mov_b32 s58, 0x7fc00000\n\
         {lpfx}_tile_hdr:\n\
         \x20 s_cmp_ge_u32 s92, s93\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 v_mov_b32_e32 v14, s92\n\
         \x20 v_mov_b32_e32 v15, s88\n"
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s95, v16\n\
         \x20 v_readfirstlane_b32 s38, v17\n\
         \x20 s_add_u32 s71, s95, 1\n\
         \x20 s_mul_i32 s72, s71, s88\n\
         \x20 s_min_u32 s94, s93, s72\n\
         \x20 s_mul_i32 s73, s95, s88\n\
         \x20 s_sub_u32 s39, s94, s73\n\
         \x20 s_lshl_b32 s72, s86, 3\n\
         \x20 v_mov_b32_e32 v14, s95\n\
         \x20 v_mov_b32_e32 v15, s72\n"
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    out.push_str(
        "  v_readfirstlane_b32 s73, v16\n\
         \x20 v_readfirstlane_b32 s74, v17\n\
         \x20 s_lshl_b32 s75, s73, 3\n\
         \x20 s_sub_u32 s76, s87, s75\n\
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
         \x20 s_mul_i32 s45, s77, 128\n\
         \x20 s_mul_i32 s46, s78, 64\n\
         \x20 s_lshl_b32 s55, s38, 7\n\
         \x20 s_sub_u32 s56, s39, s38\n"
    );
    for a in 0..acc_regs {
        let _ = writeln!(out, "  v_accvgpr_write_b32 a{a}, 0");
    }
    emit_lds_coords_and_gld_addrs(
        out,
        bm,
        bn,
        bk_bytes,
        threads,
        wave_m,
        wave_n,
        gld_a_voff_base,
        gld_b_voff_base,
        rd_lds_a_base,
        rd_lds_b_base,
        gld0_base,
    );
    let epi_lbl = format!("{lpfx}_tile_done");
    emit_db_pgr3_kloop_kp2(
        out,
        &lpfx,
        "ps",
        bk_bytes,
        stage_bytes,
        sb_off,
        step_rows,
        a_chunks,
        b_chunks,
        gld_a_voff_base,
        gld_b_voff_base,
        rd_lds_a_base,
        rd_lds_b_base,
        gld0_base,
        gld_slot_regs,
        op_base,
        m_sub,
        n_sub,
        dtype,
        false,
        false,
        0,
        &epi_lbl,
    );

    // Tile completion: full tiles go straight to coalesced epilogue; split tiles use zero-spin-wait arrival reduction.
    let _ = write!(
        out,
        "{epi_lbl}:\n\
         \x20 v_lshrrev_b32_e32 v1, 6, v0\n\
         \x20 v_and_b32_e32 v2, 63, v0\n\
         \x20 v_and_b32_e32 v3, 15, v2\n\
         \x20 v_lshrrev_b32_e32 v4, 4, v2\n\
         \x20 s_cmp_eq_u32 s38, 0\n\
         \x20 s_cbranch_scc0 {lpfx}_ps_split\n\
         \x20 s_cmp_eq_u32 s39, s88\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_store\n\
         {lpfx}_ps_split:\n\
         \x20 s_barrier\n\
         \x20 s_lshl_b32 s72, s2, 1\n\
         \x20 s_cmp_eq_u32 s38, 0\n\
         \x20 s_cselect_b32 s73, 1, 0\n\
         \x20 s_add_u32 s72, s72, s73\n\
         \x20 s_lshl_b32 s72, s72, 15\n\
         \x20 s_mov_b32 s73, 2048\n\
         \x20 v_mul_lo_u32 v18, s73, v1\n\
         \x20 v_lshlrev_b32_e32 v19, 2, v2\n\
         \x20 v_add_u32_e32 v18, v18, v19\n\
         \x20 v_lshlrev_b32_e32 v18, 2, v18\n\
         \x20 v_add_u32_e32 v18, s72, v18\n\
         \x20 v_add_co_u32 v26, vcc, s22, v18\n\
         \x20 v_mov_b32_e32 v19, s23\n\
         \x20 v_addc_co_u32 v27, vcc, v19, 0, vcc\n"
    );
    // Store all 8 quads (32 KiB) of partial sums with sc0 sc1 release semantics.
    for q in (0..8u32).step_by(4) {
        for j in 0..4u32 {
            let a0 = (q + j) * 4;
            let v0 = 32 + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", v0 + e, a0 + e);
            }
        }
        for j in 0..4u32 {
            let v0 = 32 + j * 4;
            let off = j * 1024;
            let _ = writeln!(
                out,
                "  global_store_dwordx4 v[26:27], v[{v0}:{}], off offset:{off} sc0 sc1",
                v0 + 3
            );
        }
        if q + 4 < 8 {
            out.push_str(
                "  v_add_co_u32 v26, vcc, 4096, v26\n\
                 \x20 v_addc_co_u32 v27, vcc, 0, v27, vcc\n",
            );
        }
    }
    // Compute p_first (s41) and p_last (s42) for this tile.
    let _ = write!(
        out,
        "  s_mul_i32 s72, s95, s88\n\
         \x20 s_add_u32 s73, s72, s88\n\
         \x20 s_sub_u32 s73, s73, 1\n\
         \x20 s_add_u32 s74, s89, 1\n\
         \x20 s_cmp_lt_u32 s72, s91\n\
         \x20 s_cbranch_scc0 {lpfx}_pf_slow\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, s74\n"
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s41, v16\n\
         \x20 s_branch {lpfx}_pf_done\n\
         {lpfx}_pf_slow:\n\
         \x20 s_sub_u32 s75, s72, s91\n\
         \x20 v_mov_b32_e32 v14, s75\n\
         \x20 v_mov_b32_e32 v15, s89\n"
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s41, v16\n\
         \x20 s_add_u32 s41, s41, s90\n\
         {lpfx}_pf_done:\n\
         \x20 s_cmp_lt_u32 s73, s91\n\
         \x20 s_cbranch_scc0 {lpfx}_pl_slow\n\
         \x20 v_mov_b32_e32 v14, s73\n\
         \x20 v_mov_b32_e32 v15, s74\n"
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s42, v16\n\
         \x20 s_branch {lpfx}_pl_done\n\
         {lpfx}_pl_slow:\n\
         \x20 s_sub_u32 s75, s73, s91\n\
         \x20 v_mov_b32_e32 v14, s75\n\
         \x20 v_mov_b32_e32 v15, s89\n"
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s42, v16\n\
         \x20 s_add_u32 s42, s42, s90\n\
         {lpfx}_pl_done:\n\
         \x20 s_sub_u32 s76, s42, s41\n\
         \x20 s_add_u32 s76, s76, 1\n\
         \x20 s_waitcnt vmcnt(0)\n\
         \x20 s_barrier\n\
         \x20 v_cmp_eq_u32_e64 s[50:51], 0, v0\n\
         \x20 s_and_saveexec_b64 s[80:81], s[50:51]\n\
         \x20 s_cbranch_execz {lpfx}_ps_not0\n\
         \x20 s_lshl_b32 s72, s95, 2\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, 1\n\
         \x20 v_mov_b32_e32 v16, 0\n\
         \x20 global_atomic_add v17, v14, v15, s[84:85] sc0 sc1\n\
         \x20 s_waitcnt vmcnt(0)\n\
         \x20 ds_write_b32 v16, v17\n\
         \x20 s_waitcnt lgkmcnt(0)\n\
         \x20 v_add_u32_e32 v18, 1, v17\n\
         \x20 v_cmp_eq_u32_e32 vcc, s76, v18\n\
         \x20 s_and_b64 exec, vcc, exec\n\
         \x20 s_cbranch_execz {lpfx}_ps_not0\n\
         \x20 global_store_dword v14, v16, s[84:85] sc0 sc1\n\
         \x20 s_waitcnt vmcnt(0)\n\
         {lpfx}_ps_not0:\n\
         \x20 s_mov_b64 exec, s[48:49]\n\
         \x20 s_barrier\n\
         \x20 v_mov_b32_e32 v16, 0\n\
         \x20 ds_read_b32 v17, v16\n\
         \x20 s_waitcnt lgkmcnt(0)\n\
         \x20 v_readfirstlane_b32 s72, v17\n\
         \x20 s_add_u32 s72, s72, 1\n\
         \x20 s_cmp_lt_u32 s72, s76\n\
         \x20 s_cbranch_scc1 {lpfx}_tile_latch\n"
    );
    // Last arriving WG reduces all peers p in [s41..=s42], skipping p == s2.
    out.push_str(
        "  s_mov_b32 s73, 2048\n\
         \x20 v_mul_lo_u32 v20, s73, v1\n\
         \x20 v_lshlrev_b32_e32 v21, 2, v2\n\
         \x20 v_add_u32_e32 v20, v20, v21\n\
         \x20 v_lshlrev_b32_e32 v20, 2, v20\n\
         \x20 s_mov_b32 s75, s41\n",
    );
    let _ = write!(
        out,
        "{lpfx}_ps_peer_loop:\n\
         \x20 s_cmp_gt_u32 s75, s42\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_store\n\
         \x20 s_cmp_eq_u32 s75, s2\n\
         \x20 s_cbranch_scc1 {lpfx}_ps_peer_next\n\
         \x20 s_lshl_b32 s72, s75, 1\n\
         \x20 s_cmp_eq_u32 s75, s41\n\
         \x20 s_cselect_b32 s73, 1, 0\n\
         \x20 s_add_u32 s72, s72, s73\n\
         \x20 s_lshl_b32 s72, s72, 15\n\
         \x20 v_add_u32_e32 v24, s72, v20\n\
         \x20 v_add_co_u32 v26, vcc, s22, v24\n\
         \x20 v_mov_b32_e32 v19, s23\n\
         \x20 v_addc_co_u32 v27, vcc, v19, 0, vcc\n"
    );
    for q in (0..8u32).step_by(4) {
        for j in 0..4u32 {
            let ld0 = 48 + j * 4;
            let off = j * 1024;
            let _ = writeln!(
                out,
                "  global_load_dwordx4 v[{ld0}:{}], v[26:27], off offset:{off} sc0 sc1",
                ld0 + 3
            );
        }
        out.push_str("  s_waitcnt vmcnt(0)\n");
        for j in 0..4u32 {
            let a0 = (q + j) * 4;
            let ld0 = 48 + j * 4;
            for e in 0..4u32 {
                let _ = write!(
                    out,
                    "  v_accvgpr_read_b32 v32, a{}\n\
                     \x20 v_add_f32_e32 v32, v32, v{}\n\
                     \x20 v_accvgpr_write_b32 a{}, v32\n",
                    a0 + e,
                    ld0 + e,
                    a0 + e
                );
            }
        }
        if q + 4 < 8 {
            out.push_str(
                "  v_add_co_u32 v26, vcc, 4096, v26\n\
                 \x20 v_addc_co_u32 v27, vcc, 0, v27, vcc\n",
            );
        }
    }
    let _ = write!(
        out,
        "{lpfx}_ps_peer_next:\n\
         \x20 s_add_u32 s75, s75, 1\n\
         \x20 s_branch {lpfx}_ps_peer_loop\n"
    );

    let latch_lbl = format!("{lpfx}_tile_latch");
    let _ = writeln!(out, "{lpfx}_epi_store:");
    // Always apply a_scale/b_scale if present; never branch to splitk fallback.
    emit_scale_load_mul(out, &lpfx, false);
    emit_wtm32_store_modes(out, &lpfx, bm, bn, wave_m, wave_n, &latch_lbl, false);
    let _ = write!(
        out,
        "{latch_lbl}:\n\
         \x20 s_barrier\n\
         \x20 s_mov_b32 s92, s94\n\
         \x20 s_branch {lpfx}_tile_hdr\n"
    );
    let exit_lbl = format!("{lpfx}_exit");
    emit_amdhsa_trailer(out, kid, &name, &exit_lbl, lds_bytes, total_vregs, accum_off);
}

/// Schedules post-`s_barrier` MFMA ops interleaved with stage flips, pair-0 `ds_read`, and split DMAs.
fn interleave_post_barrier(
    out: &mut String,
    mfmas: &[String],
    flips_p0: &[String],
    flips_rest: &[String],
    r0: &[String],
    gld_pairs: &[(String, String)],
) {
    let n_m = mfmas.len();
    let mut buckets: Vec<Vec<String>> = vec![Vec::new(); n_m];
    let n_flips_all = flips_p0.len() + flips_rest.len();
    for (j, op) in flips_p0.iter().enumerate() {
        buckets[j.min(n_m - 1)].push(op.clone());
    }
    for (j, op) in flips_rest.iter().enumerate() {
        buckets[(flips_p0.len() + j).min(n_m - 1)].push(op.clone());
    }
    let r0_start = if n_flips_all + r0.len() <= n_m {
        n_flips_all
    } else {
        flips_p0.len().min(n_m - 1)
    };
    let r0_avail = n_m - r0_start;
    let r0_span = r0.len().min(r0_avail.max(1));
    for (j, op) in r0.iter().enumerate() {
        let pos = r0_start + ((j * r0_span) / r0.len().max(1)).min(r0_avail - 1);
        buckets[pos].push(op.clone());
    }
    let n_split = gld_pairs.len().min(n_m / 2);
    let split_start = n_m - 2 * n_split;
    for (c, (m0_setup, gld_inst)) in gld_pairs.iter().take(n_split).enumerate() {
        let p = split_start + 2 * c;
        buckets[p].push(m0_setup.clone());
        buckets[p + 1].push(gld_inst.clone());
    }
    for (m0_setup, gld_inst) in gld_pairs.iter().skip(n_split) {
        buckets[n_m - 1].push(format!("{m0_setup}  s_nop 0\n{gld_inst}"));
    }
    for (i, m) in mfmas.iter().enumerate() {
        out.push_str(m);
        for op in &buckets[i] {
            out.push_str(op);
        }
    }
}

/// Family D (`gfx950`, 2 kernels): Lazy symmetric 2-group `s_setprio` 8-wave ping-pong `256x256`.
fn emit_cdna4_pp_256x256_kernel(out: &mut String, kid: usize, dtype: AsmGemmDtype) {
    let name = cdna4_pp_256x256_kernel_name(dtype);
    let lpfx = format!(".Lskpp{kid}");
    let bm = 256u32;
    let bn = 256u32;
    let bk_bytes = 128u32;
    let bk_shift = 7u32;
    let bk_elems = 64u32;
    let bk_elems_shift = 6u32;
    let step_rows = 64u32;
    let a_chunks = 4u32;
    let b_chunks = 4u32;
    let wtm = 64u32;
    let wtn = 128u32;
    let m_sub = 4u32;
    let n_sub = 8u32;
    let acc_regs = 128u32;
    let sb_off = bm * bk_bytes; // 32,768 B
    let lds_stage_bytes = (bm + bn) * bk_bytes; // 65,536 B
    let lds_bytes = lds_stage_bytes * 2; // 131,072 B
    let gld_a_voff_base = 2u32;
    let gld_b_voff_base = 6u32;
    let rd_lds_a_base = 10u32;
    let rd_lds_b_base = 12u32;
    let op_base = 16u32;
    let pair_a_regs = 16u32;
    let pair_b_regs = 32u32;
    let pair_stride = pair_a_regs + pair_b_regs; // 48
    let accum_off = 112u32;
    let total_vregs = accum_off + acc_regs; // 240 <= 256
    let mfma_mnem = match dtype {
        AsmGemmDtype::F16 => "v_mfma_f32_16x16x32_f16",
        AsmGemmDtype::Bf16 => "v_mfma_f32_16x16x32_bf16",
        _ => unreachable!("cdna4 pp emits only f16/bf16"),
    };

    emit_kernarg_loads_and_zero_acc(out, &name, acc_regs);
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s28, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s29, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s30, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s4, 0\n\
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
         {lpfx}_no_batch:\n\
         \x20 s_add_u32 s68, s28, 255\n\
         \x20 s_lshr_b32 s68, s68, 8\n\
         \x20 s_add_u32 s69, s29, 255\n\
         \x20 s_lshr_b32 s69, s69, 8\n\
         \x20 s_mul_i32 s70, s68, s69\n\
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
         \x20 s_mul_i32 s45, s77, 256\n\
         \x20 s_mul_i32 s46, s78, 256\n\
         \x20 s_add_u32 s71, s30, {}\n\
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
        bk_elems - 1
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
         {lpfx}_sk_done:\n\
         \x20 s_and_b32 s60, s16, -1\n\
         \x20 s_and_b32 s61, s17, 0xffff\n\
         \x20 s_mul_i32 s62, s28, s31\n\
         \x20 s_mov_b32 s63, 0x20000\n\
         \x20 s_and_b32 s64, s18, -1\n\
         \x20 s_and_b32 s65, s19, 0xffff\n\
         \x20 s_mul_i32 s66, s29, s32\n\
         \x20 s_mov_b32 s67, 0x20000\n\
         \x20 v_lshrrev_b32_e32 v16, 6, v0\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s80, v16\n\
         \x20 s_lshr_b32 s88, s80, 2\n\
         \x20 s_lshl_b32 s80, s80, 10\n\
         \x20 s_mov_b32 s86, {lds_stage_bytes}\n\
         \x20 s_add_u32 s81, s80, s86\n\
         \x20 v_lshrrev_b32_e32 v16, 3, v0\n\
         \x20 v_and_b32_e32 v17, 7, v0\n\
         \x20 v_bfe_u32 v18, v16, 1, 3\n\
         \x20 v_xor_b32_e32 v17, v17, v18\n\
         \x20 v_lshlrev_b32_e32 v17, 4, v17\n"
    );
    for c in 0..a_chunks {
        let roff = c * step_rows;
        let _ = write!(
            out,
            "  v_add_u32_e32 v18, s45, v16\n\
             \x20 v_add_u32_e32 v18, {roff}, v18\n\
             \x20 v_mul_lo_u32 v18, v18, s31\n\
             \x20 v_add_u32_e32 v{}, v18, v17\n",
            gld_a_voff_base + c
        );
    }
    for c in 0..b_chunks {
        let roff = c * step_rows;
        let _ = write!(
            out,
            "  v_add_u32_e32 v18, s46, v16\n\
             \x20 v_add_u32_e32 v18, {roff}, v18\n\
             \x20 v_mul_lo_u32 v18, v18, s32\n\
             \x20 v_add_u32_e32 v{}, v18, v17\n",
            gld_b_voff_base + c
        );
    }
    out.push_str(
        "  v_lshrrev_b32_e32 v20, 6, v0\n\
         \x20 v_and_b32_e32 v21, 63, v0\n\
         \x20 v_and_b32_e32 v22, 15, v21\n\
         \x20 v_lshrrev_b32_e32 v21, 4, v21\n\
         \x20 v_and_b32_e32 v16, 3, v20\n\
         \x20 v_lshrrev_b32_e32 v17, 2, v20\n\
         \x20 s_mov_b32 s78, 64\n\
         \x20 s_mov_b32 s79, 128\n\
         \x20 v_mul_lo_u32 v16, s78, v16\n\
         \x20 v_mul_lo_u32 v17, s79, v17\n\
         \x20 v_add_u32_e32 v16, v16, v22\n\
         \x20 v_add_u32_e32 v17, v17, v22\n\
         \x20 v_lshlrev_b32_e32 v16, 7, v16\n\
         \x20 v_lshlrev_b32_e32 v17, 7, v17\n\
         \x20 v_bfe_u32 v18, v22, 1, 3\n",
    );
    for pair in 0..2u32 {
        let p_off = pair * 4;
        let _ = write!(
            out,
            "  v_add_u32_e32 v19, {p_off}, v21\n\
             \x20 v_xor_b32_e32 v19, v19, v18\n\
             \x20 v_lshlrev_b32_e32 v19, 4, v19\n\
             \x20 v_add_u32_e32 v{}, v16, v19\n\
             \x20 v_add_u32_e32 v{}, v17, v19\n",
            rd_lds_a_base + pair,
            rd_lds_b_base + pair
        );
    }

    let gld_lds_pairs = |buf: u32| -> Vec<(String, String)> {
        let buf_m0 = if buf == 0 { "s80" } else { "s81" };
        let mut ops = Vec::with_capacity(8);
        for c in 0..a_chunks {
            let voff = gld_a_voff_base + c;
            let m0_setup = if c == 0 {
                format!("  s_mov_b32 m0, {buf_m0}\n")
            } else {
                format!("  s_add_u32 m0, {buf_m0}, {}\n", c * 8192)
            };
            ops.push((
                m0_setup,
                format!("  buffer_load_dwordx4 v{voff}, s[60:63], s55 offen lds\n"),
            ));
        }
        for c in 0..b_chunks {
            let voff = gld_b_voff_base + c;
            ops.push((
                format!("  s_add_u32 m0, {buf_m0}, {}\n", sb_off + c * 8192),
                format!("  buffer_load_dwordx4 v{voff}, s[64:67], s55 offen lds\n"),
            ));
        }
        ops
    };
    let gld_lds_ops = |buf: u32| -> Vec<String> {
        gld_lds_pairs(buf)
            .into_iter()
            .map(|(m0_setup, gld_inst)| format!("{m0_setup}  s_nop 0\n{gld_inst}"))
            .collect()
    };
    let flip_ops = |to_stage: u32| -> (Vec<String>, Vec<String>) {
        let mnem = if to_stage == 1 {
            "v_add_u32_e32"
        } else {
            "v_subrev_u32_e32"
        };
        let p0 = vec![
            format!("  {mnem} v{rd_lds_a_base}, s86, v{rd_lds_a_base}\n"),
            format!("  {mnem} v{rd_lds_b_base}, s86, v{rd_lds_b_base}\n"),
        ];
        let rest = vec![
            format!(
                "  {mnem} v{}, s86, v{}\n",
                rd_lds_a_base + 1,
                rd_lds_a_base + 1
            ),
            format!(
                "  {mnem} v{}, s86, v{}\n",
                rd_lds_b_base + 1,
                rd_lds_b_base + 1
            ),
        ];
        (p0, rest)
    };
    let dsr_ops = |pair: u32, reg_slot: u32| -> Vec<String> {
        let p_reg = op_base + reg_slot * pair_stride;
        let sub_stride = 16 * bk_bytes;
        let mut ops = Vec::with_capacity((m_sub + n_sub) as usize);
        for mi in 0..m_sub {
            let vdst = p_reg + mi * 4;
            let off = mi * sub_stride;
            ops.push(format!(
                "  ds_read_b128 v[{vdst}:{}], v{} offset:{off}\n",
                vdst + 3,
                rd_lds_a_base + pair
            ));
        }
        for ni in 0..n_sub {
            let vdst = p_reg + pair_a_regs + ni * 4;
            let off = sb_off + ni * sub_stride;
            ops.push(format!(
                "  ds_read_b128 v[{vdst}:{}], v{} offset:{off}\n",
                vdst + 3,
                rd_lds_b_base + pair
            ));
        }
        ops
    };
    let mfma_ops = |reg_slot: u32| -> Vec<String> {
        let p_reg = op_base + reg_slot * pair_stride;
        let mut ops = Vec::with_capacity((m_sub * n_sub) as usize);
        for mi in 0..m_sub {
            let va = p_reg + mi * 4;
            for ni in 0..n_sub {
                let vb = p_reg + pair_a_regs + ni * 4;
                let slot = mi * n_sub + ni;
                let acc_lo = slot * 4;
                ops.push(format!(
                    "  {mfma_mnem} a[{acc_lo}:{}], v[{va}:{}], v[{vb}:{}], a[{acc_lo}:{}]\n",
                    acc_lo + 3,
                    va + 3,
                    vb + 3,
                    acc_lo + 3
                ));
            }
        }
        ops
    };

    // Prologue: load K0 directly into LDS buf 0, barrier, issue pair-0 ds_read for both wave groups.
    for op in gld_lds_ops(0) {
        out.push_str(&op);
    }
    let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
    out.push_str("  s_waitcnt vmcnt(0)\n  s_barrier\n");
    for op in dsr_ops(0, 0) {
        out.push_str(&op);
    }
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s56, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_drain\n"
    );
    for op in gld_lds_ops(1) {
        out.push_str(&op);
    }
    let _ = write!(
        out,
        "  s_add_u32 s55, s55, {bk_bytes}\n\
         \x20 s_sub_u32 s56, s56, 1\n"
    );

    let emit_pp_stage = |out: &mut String, cur_buf: u32, do_gld: bool| {
        let nxt_buf = cur_buf ^ 1;
        let slbl = format!("{lpfx}_s{cur_buf}_{}", u32::from(do_gld));
        let (flips_p0, flips_rest) = flip_ops(nxt_buf);
        // Barrier 1: Group A (s88==0) finishes MFMA(0)+dsr(1) first while Group B waits at b1.
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s88, 0\n\
             \x20 s_cbranch_scc0 {slbl}_b1\n\
             \x20 s_waitcnt lgkmcnt(0)\n\
             \x20 s_setprio 1\n"
        );
        let mf0_a = mfma_ops(0);
        let r1_a = dsr_ops(1, 1);
        interleave_ops(out, &mf0_a, &r1_a);
        let _ = write!(
            out,
            "  s_setprio 0\n\
             {slbl}_b1:\n\
             \x20 s_barrier\n\
             \x20 s_cmp_eq_u32 s88, 0\n\
             \x20 s_cbranch_scc0 {slbl}_p2b\n\
             \x20 s_waitcnt lgkmcnt(0)\n\
             \x20 s_setprio 1\n"
        );
        // Phase 2A: Group A runs MFMA(1) and drains vmcnt(0).
        for m in &mfma_ops(1) {
            out.push_str(m);
        }
        let _ = write!(
            out,
            "  s_setprio 0\n\
             \x20 s_waitcnt vmcnt(0)\n\
             \x20 s_branch {slbl}_b2\n\
             {slbl}_p2b:\n\
             \x20 s_waitcnt lgkmcnt(0)\n\
             \x20 s_setprio 1\n"
        );
        // Phase 2B: Group B runs MFMA(0)+dsr(1) and drains lgkmcnt(0)+vmcnt(0).
        let mf0_b = mfma_ops(0);
        let r1_b = dsr_ops(1, 1);
        interleave_ops(out, &mf0_b, &r1_b);
        let _ = write!(
            out,
            "  s_setprio 0\n\
             \x20 s_waitcnt lgkmcnt(0)\n\
             \x20 s_waitcnt vmcnt(0)\n\
             {slbl}_b2:\n\
             \x20 s_barrier\n\
             \x20 s_cmp_eq_u32 s88, 0\n\
             \x20 s_cbranch_scc0 {slbl}_p3b\n"
        );
        // Phase 3A: Group A flips to nxt_buf, issues dsr(0, nxt), and starts DMA into cur_buf.
        for op in flips_p0.iter().chain(flips_rest.iter()) {
            out.push_str(op);
        }
        for op in dsr_ops(0, 0) {
            out.push_str(&op);
        }
        if do_gld {
            for op in gld_lds_ops(cur_buf) {
                out.push_str(&op);
            }
        }
        let _ = write!(
            out,
            "  s_branch {slbl}_end\n\
             {slbl}_p3b:\n\
             \x20 s_setprio 1\n"
        );
        // Phase 3B: Group B runs MFMA(1) interleaved with flip + dsr(0, nxt) + split DMAs.
        let mf1_b = mfma_ops(1);
        let r0_b = dsr_ops(0, 0);
        let g2_b = if do_gld {
            gld_lds_pairs(cur_buf)
        } else {
            Vec::new()
        };
        interleave_post_barrier(out, &mf1_b, &flips_p0, &flips_rest, &r0_b, &g2_b);
        let _ = writeln!(out, "  s_setprio 0\n{slbl}_end:");
        if do_gld {
            let _ = write!(
                out,
                "  s_add_u32 s55, s55, {bk_bytes}\n\
                 \x20 s_sub_u32 s56, s56, 1\n"
            );
        }
    };

    let _ = write!(
        out,
        "{lpfx}_loop_s0:\n\
         \x20 s_cmp_eq_u32 s56, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_last_s0\n"
    );
    emit_pp_stage(out, 0, true);
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s56, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_last_s1\n"
    );
    emit_pp_stage(out, 1, true);
    let _ = writeln!(out, "  s_branch {lpfx}_loop_s0\n{lpfx}_last_s0:");
    emit_pp_stage(out, 0, false);
    let _ = writeln!(out, "  s_branch {lpfx}_drain\n{lpfx}_last_s1:");
    emit_pp_stage(out, 1, false);
    let _ = writeln!(out, "{lpfx}_drain:");
    out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
    let mf0_d = mfma_ops(0);
    let r1_d = dsr_ops(1, 1);
    interleave_ops(out, &mf0_d, &r1_d);
    out.push_str("  s_setprio 0\n  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
    for m in &mfma_ops(1) {
        out.push_str(m);
    }
    out.push_str("  s_setprio 0\n");

    // Epilogue (native CDNA4 RNE v_cvt_pk_{f16,bf16}_f32 + coalesced wtm=64 LDS shuffle).
    let _ = write!(
        out,
        "{lpfx}_epi:\n\
         \x20 v_lshrrev_b32_e32 v1, 6, v0\n\
         \x20 v_and_b32_e32 v2, 63, v0\n\
         \x20 v_and_b32_e32 v3, 15, v2\n\
         \x20 v_lshrrev_b32_e32 v4, 4, v2\n"
    );
    let exit_lbl = format!("{lpfx}_exit");
    emit_single_pass_splitk_reduce(out, &lpfx, bm, bn, wtm, wtn, m_sub * n_sub, &exit_lbl);
    let _ = writeln!(out, "{lpfx}_epi_store:");
    emit_scale_load_mul(out, &lpfx, true);
    out.push_str("  s_nop 15\n");
    let _ = write!(
        out,
        "  v_and_b32_e32 v16, 3, v1\n\
         \x20 v_lshrrev_b32_e32 v17, 2, v1\n\
         \x20 s_mov_b32 s78, 64\n\
         \x20 s_mov_b32 s79, 128\n\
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
    let emit_cdna4_cvts = |out: &mut String, mode: &str| {
        if mode == "f16" {
            out.push_str(
                "  v_cvt_pk_f16_f32 v36, v32, v33\n\
                 \x20 v_cvt_pk_f16_f32 v37, v34, v35\n",
            );
        } else {
            out.push_str(
                "  v_cvt_pk_bf16_f32 v36, v32, v33\n\
                 \x20 v_cvt_pk_bf16_f32 v37, v34, v35\n",
            );
        }
    };
    let col_stride = wtm * 2 + 8; // 136 B
    let wave_lds_bytes = 16 * col_stride;
    for mode in ["f16", "bf16", "f32", "splitk"] {
        let lbl = format!("{lpfx}_epi_{mode}");
        let _ = writeln!(out, "{lbl}:");
        let is_splitk = mode == "splitk";
        if mode == "f16" || mode == "bf16" {
            let edge_lbl = format!("{lbl}_edge");
            let _ = write!(
                out,
                "  s_add_u32 s72, s45, 256\n\
                 \x20 s_cmp_le_u32 s72, s28\n\
                 \x20 s_cbranch_scc0 {edge_lbl}\n\
                 \x20 s_add_u32 s72, s46, 256\n\
                 \x20 s_cmp_le_u32 s72, s29\n\
                 \x20 s_cbranch_scc0 {edge_lbl}\n\
                 \x20 s_barrier\n\
                 \x20 s_mov_b32 s72, {wave_lds_bytes}\n\
                 \x20 s_mov_b32 s73, {col_stride}\n\
                 \x20 v_mul_lo_u32 v19, s72, v1\n\
                 \x20 v_mul_lo_u32 v21, s73, v3\n\
                 \x20 v_add_u32_e32 v19, v19, v21\n\
                 \x20 v_lshlrev_b32_e32 v21, 3, v4\n\
                 \x20 v_add_u32_e32 v19, v19, v21\n\
                 \x20 v_mul_lo_u32 v20, s72, v1\n\
                 \x20 v_lshrrev_b32_e32 v21, 3, v2\n\
                 \x20 v_mul_lo_u32 v22, s73, v21\n\
                 \x20 v_add_u32_e32 v20, v20, v22\n\
                 \x20 v_and_b32_e32 v22, 7, v2\n\
                 \x20 v_lshlrev_b32_e32 v23, 4, v22\n\
                 \x20 v_add_u32_e32 v20, v20, v23\n\
                 \x20 v_and_b32_e32 v26, 3, v1\n\
                 \x20 s_mov_b32 s72, 64\n\
                 \x20 v_mul_lo_u32 v26, s72, v26\n\
                 \x20 v_add_u32_e32 v26, s45, v26\n\
                 \x20 v_lshlrev_b32_e32 v23, 3, v22\n\
                 \x20 v_add_u32_e32 v26, v26, v23\n\
                 \x20 v_lshrrev_b32_e32 v27, 2, v1\n\
                 \x20 s_mov_b32 s72, 128\n\
                 \x20 v_mul_lo_u32 v27, s72, v27\n\
                 \x20 v_add_u32_e32 v27, s46, v27\n\
                 \x20 v_add_u32_e32 v27, v27, v21\n\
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
                 \x20 v_mov_b32_e32 v28, 8\n\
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
                 \x20 s_nop 1\n"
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
                    emit_cdna4_cvts(out, mode);
                    let ds_off = mi * 16 * 2;
                    let _ = writeln!(out, "  ds_write_b64 v19, v[36:37] offset:{ds_off}");
                }
                out.push_str("  s_waitcnt lgkmcnt(0)\n");
                for p in 0..2u32 {
                    let rd_off = p * 8 * col_stride;
                    let vdst = 32 + p * 4;
                    let _ = writeln!(
                        out,
                        "  ds_read_b128 v[{vdst}:{}], v20 offset:{rd_off}",
                        vdst + 3
                    );
                }
                out.push_str("  s_waitcnt lgkmcnt(0)\n");
                for p in 0..2u32 {
                    let vsrc = 32 + p * 4;
                    let _ = writeln!(
                        out,
                        "  global_store_dwordx4 v[24:25], v[{vsrc}:{}], off",
                        vsrc + 3
                    );
                    if !(ni + 1 == n_sub && p + 1 == 2) {
                        out.push_str(
                            "  v_add_co_u32 v24, vcc, s72, v24\n\
                             \x20 v_mov_b32_e32 v26, s73\n\
                             \x20 v_addc_co_u32 v25, vcc, v26, v25, vcc\n",
                        );
                    }
                }
            }
            let _ = writeln!(out, "  s_branch {exit_lbl}\n{edge_lbl}:");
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
                if mode == "f16" || mode == "bf16" {
                    emit_cdna4_cvts(out, mode);
                    out.push_str(
                        "  s_and_saveexec_b64 s[80:81], s[78:79]\n\
                         \x20 global_store_dwordx2 v[26:27], v[36:37], off\n\
                         \x20 s_mov_b64 exec, s[48:49]\n",
                    );
                } else {
                    out.push_str(
                        "  s_and_saveexec_b64 s[80:81], s[78:79]\n\
                         \x20 global_store_dwordx4 v[26:27], v[32:35], off\n\
                         \x20 s_mov_b64 exec, s[48:49]\n",
                    );
                }
            }
        }
        let _ = writeln!(out, "  s_branch {exit_lbl}");
    }
    emit_amdhsa_trailer(out, kid, &name, &exit_lbl, lds_bytes, total_vregs, accum_off);
}

/// High-bandwidth CDNA3 (`gfx942`) `M=1` TN GEMV: 4 Wave64s cooperating on `rows_per_wg`
/// (`1`, `2`, or `4`) output rows/WG, 4-way K-split, 2-stage software-pipelined 128-bit
/// `buffer_load_dwordx4` (`x` cached in L1/L2; weights streamed with `nt`), 0 AGPRs.
fn emit_gemv_tn_kernel_rows(out: &mut String, kid: usize, dtype: AsmGemmDtype, rows_per_wg: u32) {
    let (name, row_shift, acc_count, s0_base, s1_base, vmcnt_wait, lds_bytes, total_vregs) =
        match rows_per_wg {
            4 => (gemv_tn_kernel_name(dtype), 2u32, 8u32, 12u32, 32u32, 5u32, 64u32, 64u32),
            2 => (gemv_tn_r2_kernel_name(dtype), 1u32, 4u32, 12u32, 24u32, 3u32, 64u32, 48u32),
            1 => (gemv_tn_r1_kernel_name(dtype), 0u32, 2u32, 8u32, 16u32, 2u32, 16u32, 32u32),
            _ => unreachable!("gemv_tn rows_per_wg must be 1, 2, or 4"),
        };
    let lpfx = format!(".Lskgv{kid}");
    let exit_lbl = format!("{lpfx}_exit");
    emit_kernarg_loads_and_zero_acc(out, &name, 0);
    let row_base_inst = if row_shift == 0 {
        "s_mov_b32 s57, s2".to_string()
    } else {
        format!("s_lshl_b32 s57, s2, {row_shift}")
    };
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s28, 0\n\
         \x20 s_cbranch_scc1 {exit_lbl}\n\
         \x20 s_cmp_eq_u32 s29, 0\n\
         \x20 s_cbranch_scc1 {exit_lbl}\n\
         \x20 s_cmp_eq_u32 s30, 0\n\
         \x20 s_cbranch_scc1 {exit_lbl}\n\
         \x20 s_cmp_eq_u32 s4, 0\n\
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
         {lpfx}_no_batch:\n\
         \x20 {row_base_inst}\n\
         \x20 s_cmp_ge_u32 s57, s28\n\
         \x20 s_cbranch_scc1 {exit_lbl}\n\
         \x20 s_lshl_b32 s53, s30, 1\n\
         \x20 s_add_u32 s54, s30, 2047\n\
         \x20 s_lshr_b32 s54, s54, 11\n\
         \x20 s_cmp_eq_u32 s54, 0\n\
         \x20 s_cbranch_scc1 {exit_lbl}\n\
         \x20 s_mov_b32 s52, 0xffff0000\n\
         \x20 s_mov_b32 s58, 0x7fc00000\n\
         \x20 s_mov_b32 s60, s18\n\
         \x20 s_and_b32 s61, s19, 0xffff\n\
         \x20 s_mov_b32 s62, s53\n\
         \x20 s_mov_b32 s63, 0x20000\n"
    );
    for r in 0..rows_per_wg {
        let base = 64 + r * 4;
        let _ = write!(
            out,
            "  s_add_u32 s86, s57, {r}\n\
             \x20 v_mov_b32_e32 v14, s86\n\
             \x20 v_mov_b32_e32 v15, s31\n\
             \x20 v_mul_lo_u32 v16, v14, v15\n\
             \x20 v_mul_hi_u32 v17, v14, v15\n\
             \x20 v_add_co_u32 v16, vcc, s16, v16\n\
             \x20 v_mov_b32_e32 v18, s17\n\
             \x20 v_addc_co_u32 v17, vcc, v18, v17, vcc\n\
             \x20 s_nop 0\n\
             \x20 v_readfirstlane_b32 s{base}, v16\n\
             \x20 v_readfirstlane_b32 s{}, v17\n\
             \x20 s_and_b32 s{}, s{}, 0xffff\n\
             \x20 s_cmp_lt_u32 s86, s28\n\
             \x20 s_cselect_b32 s{}, s53, 0\n\
             \x20 s_mov_b32 s{}, 0x20000\n",
            base + 1,
            base + 1,
            base + 1,
            base + 2,
            base + 3,
        );
    }
    out.push_str(
        "  s_nop 1\n\
         \x20 v_lshrrev_b32_e32 v1, 6, v0\n\
         \x20 v_and_b32_e32 v2, 63, v0\n\
         \x20 v_lshlrev_b32_e32 v3, 4, v0\n\
         \x20 s_mov_b32 s55, 0\n",
    );
    for acc in 4..(4 + acc_count) {
        let _ = writeln!(out, "  v_mov_b32_e32 v{acc}, 0");
    }

    let emit_loads = |out: &mut String, stage: u32| {
        let base = if stage == 0 { s0_base } else { s1_base };
        // Keep input vector x cached in L1/L2 across CUs; stream weights non-temporally (`nt`).
        let _ = writeln!(
            out,
            "  buffer_load_dwordx4 v[{base}:{}], v3, s[60:63], s55 offen",
            base + 3
        );
        for r in 0..rows_per_wg {
            let vdst = base + 4 + r * 4;
            let srd = 64 + r * 4;
            let _ = writeln!(
                out,
                "  buffer_load_dwordx4 v[{vdst}:{}], v3, s[{srd}:{}], s55 offen nt",
                vdst + 3,
                srd + 3
            );
        }
        out.push_str("  s_add_u32 s55, s55, 4096\n");
    };

    let emit_compute = |out: &mut String, stage: u32| {
        let base = if stage == 0 { s0_base } else { s1_base };
        match dtype {
            AsmGemmDtype::Bf16 => {
                if rows_per_wg == 1 {
                    for j in 0..4u32 {
                        let xv = base + j;
                        let av = base + 4 + j;
                        let _ = write!(
                            out,
                            "  v_lshlrev_b32_e32 v24, 16, v{xv}\n\
                             \x20 v_and_b32_e32 v25, s52, v{xv}\n\
                             \x20 v_lshlrev_b32_e32 v26, 16, v{av}\n\
                             \x20 v_and_b32_e32 v27, s52, v{av}\n\
                             \x20 v_fma_f32 v4, v26, v24, v4\n\
                             \x20 v_fma_f32 v5, v27, v25, v5\n"
                        );
                    }
                } else {
                    let x_cache_base = if rows_per_wg == 4 { 52u32 } else { 36u32 };
                    let t_base = if rows_per_wg == 4 { 60u32 } else { 44u32 };
                    for j in 0..4u32 {
                        let xv = base + j;
                        let _ = write!(
                            out,
                            "  v_lshlrev_b32_e32 v{}, 16, v{xv}\n\
                             \x20 v_and_b32_e32 v{}, s52, v{xv}\n",
                            x_cache_base + j * 2,
                            x_cache_base + 1 + j * 2,
                        );
                    }
                    for j in 0..4u32 {
                        let xl = x_cache_base + j * 2;
                        let xh = x_cache_base + 1 + j * 2;
                        for r in 0..rows_per_wg {
                            let av = base + 4 + r * 4 + j;
                            let tl = t_base + 2 * (r & 1);
                            let th = tl + 1;
                            let acc_l = 4 + 2 * r;
                            let acc_h = 5 + 2 * r;
                            let _ = write!(
                                out,
                                "  v_lshlrev_b32_e32 v{tl}, 16, v{av}\n\
                                 \x20 v_and_b32_e32 v{th}, s52, v{av}\n\
                                 \x20 v_fma_f32 v{acc_l}, v{tl}, v{xl}, v{acc_l}\n\
                                 \x20 v_fma_f32 v{acc_h}, v{th}, v{xh}, v{acc_h}\n"
                            );
                        }
                    }
                }
            }
            AsmGemmDtype::F16 => {
                for j in 0..4u32 {
                    let xv = base + j;
                    for r in 0..rows_per_wg {
                        let av = base + 4 + r * 4 + j;
                        let acc = 4 + 2 * r + (j & 1);
                        let _ = writeln!(out, "  v_dot2_f32_f16 v{acc}, v{av}, v{xv}, v{acc}");
                    }
                }
            }
            _ => unreachable!("gemv_tn emits only f16/bf16"),
        }
    };

    emit_loads(out, 0);
    let _ = write!(
        out,
        "  s_sub_u32 s56, s54, 1\n\
         \x20 s_cmp_eq_u32 s56, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_tail0\n\
         {lpfx}_loop:\n"
    );
    emit_loads(out, 1);
    let _ = writeln!(out, "  s_waitcnt vmcnt({vmcnt_wait})");
    emit_compute(out, 0);
    let _ = write!(
        out,
        "  s_sub_u32 s56, s56, 1\n\
         \x20 s_cmp_eq_u32 s56, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_tail1\n"
    );
    emit_loads(out, 0);
    let _ = writeln!(out, "  s_waitcnt vmcnt({vmcnt_wait})");
    emit_compute(out, 1);
    let _ = write!(
        out,
        "  s_sub_u32 s56, s56, 1\n\
         \x20 s_cmp_eq_u32 s56, 0\n\
         \x20 s_cbranch_scc0 {lpfx}_loop\n\
         \x20 s_branch {lpfx}_tail0\n\
         {lpfx}_tail1:\n\
         \x20 s_waitcnt vmcnt(0)\n"
    );
    emit_compute(out, 1);
    let _ = write!(
        out,
        "  s_branch {lpfx}_reduce\n\
         {lpfx}_tail0:\n\
         \x20 s_waitcnt vmcnt(0)\n"
    );
    emit_compute(out, 0);
    let _ = writeln!(out, "{lpfx}_reduce:");
    for r in 0..rows_per_wg {
        let _ = writeln!(
            out,
            "  v_add_f32_e32 v{}, v{}, v{}",
            12 + r,
            4 + 2 * r,
            5 + 2 * r
        );
    }
    out.push_str("  s_nop 1\n");
    for dpp in [
        "row_shr:1 row_mask:0xf bank_mask:0xf",
        "row_shr:2 row_mask:0xf bank_mask:0xf",
        "row_shr:4 row_mask:0xf bank_mask:0xf",
        "row_shr:8 row_mask:0xf bank_mask:0xf",
        "row_bcast:15 row_mask:0xa bank_mask:0xf",
        "row_bcast:31 row_mask:0xc bank_mask:0xf",
    ] {
        for r in 0..rows_per_wg {
            let v = 12 + r;
            let _ = writeln!(out, "  v_add_f32_dpp v{v}, v{v}, v{v} {dpp}");
        }
        out.push_str("  s_nop 1\n");
    }
    match rows_per_wg {
        4 => {
            out.push_str(
                "  v_lshlrev_b32_e32 v16, 4, v1\n\
                 \x20 v_cmp_eq_u32_e64 s[50:51], 63, v2\n\
                 \x20 s_and_saveexec_b64 s[80:81], s[50:51]\n\
                 \x20 ds_write_b128 v16, v[12:15]\n\
                 \x20 s_mov_b64 exec, s[48:49]\n\
                 \x20 s_waitcnt lgkmcnt(0)\n\
                 \x20 s_barrier\n\
                 \x20 v_cmp_lt_u32_e64 s[50:51], v0, 4\n",
            );
        }
        2 => {
            out.push_str(
                "  v_lshlrev_b32_e32 v16, 3, v1\n\
                 \x20 v_cmp_eq_u32_e64 s[50:51], 63, v2\n\
                 \x20 s_and_saveexec_b64 s[80:81], s[50:51]\n\
                 \x20 ds_write_b64 v16, v[12:13]\n\
                 \x20 s_mov_b64 exec, s[48:49]\n\
                 \x20 s_waitcnt lgkmcnt(0)\n\
                 \x20 s_barrier\n\
                 \x20 v_cmp_lt_u32_e64 s[50:51], v0, 2\n",
            );
        }
        1 => {
            out.push_str(
                "  v_lshlrev_b32_e32 v16, 2, v1\n\
                 \x20 v_cmp_eq_u32_e64 s[50:51], 63, v2\n\
                 \x20 s_and_saveexec_b64 s[80:81], s[50:51]\n\
                 \x20 ds_write_b32 v16, v12\n\
                 \x20 s_mov_b64 exec, s[48:49]\n\
                 \x20 s_waitcnt lgkmcnt(0)\n\
                 \x20 s_barrier\n\
                 \x20 v_cmp_lt_u32_e64 s[50:51], v0, 1\n",
            );
        }
        _ => unreachable!(),
    }
    let _ = write!(
        out,
        "  s_and_saveexec_b64 s[80:81], s[50:51]\n\
         \x20 s_cbranch_execz {exit_lbl}\n\
         \x20 v_add_u32_e32 v17, s57, v0\n\
         \x20 v_cmp_lt_u32_e64 s[50:51], v17, s28\n\
         \x20 s_and_b64 exec, exec, s[50:51]\n\
         \x20 s_cbranch_execz {exit_lbl}\n"
    );
    match rows_per_wg {
        4 => {
            out.push_str(
                "  v_lshlrev_b32_e32 v16, 2, v0\n\
                 \x20 ds_read_b32 v12, v16 offset:0\n\
                 \x20 ds_read_b32 v13, v16 offset:16\n\
                 \x20 ds_read_b32 v14, v16 offset:32\n\
                 \x20 ds_read_b32 v15, v16 offset:48\n",
            );
        }
        2 => {
            out.push_str(
                "  v_lshlrev_b32_e32 v16, 2, v0\n\
                 \x20 ds_read_b32 v12, v16 offset:0\n\
                 \x20 ds_read_b32 v13, v16 offset:8\n\
                 \x20 ds_read_b32 v14, v16 offset:16\n\
                 \x20 ds_read_b32 v15, v16 offset:24\n",
            );
        }
        1 => {
            out.push_str(
                "  v_mov_b32_e32 v16, 0\n\
                 \x20 ds_read_b32 v12, v16 offset:0\n\
                 \x20 ds_read_b32 v13, v16 offset:4\n\
                 \x20 ds_read_b32 v14, v16 offset:8\n\
                 \x20 ds_read_b32 v15, v16 offset:12\n",
            );
        }
        _ => unreachable!(),
    }
    let _ = write!(
        out,
        "  s_waitcnt lgkmcnt(0)\n\
         \x20 v_add_f32_e32 v12, v12, v13\n\
         \x20 v_add_f32_e32 v14, v14, v15\n\
         \x20 v_add_f32_e32 v12, v12, v14\n\
         \x20 v_mul_f32_e32 v12, s34, v12\n\
         \x20 s_cmp_eq_u32 s35, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_st_f16\n\
         \x20 s_cmp_eq_u32 s35, 2\n\
         \x20 s_cbranch_scc1 {lpfx}_st_bf16\n\
         \x20 v_lshrrev_b32_e32 v19, 30, v17\n\
         \x20 v_lshlrev_b32_e32 v18, 2, v17\n\
         \x20 v_add_co_u32 v18, vcc, s20, v18\n\
         \x20 v_mov_b32_e32 v16, s21\n\
         \x20 v_addc_co_u32 v19, vcc, v16, v19, vcc\n\
         \x20 global_store_dword v[18:19], v12, off\n\
         \x20 s_branch {exit_lbl}\n\
         {lpfx}_st_f16:\n\
         \x20 v_lshrrev_b32_e32 v19, 31, v17\n\
         \x20 v_lshlrev_b32_e32 v18, 1, v17\n\
         \x20 v_add_co_u32 v18, vcc, s20, v18\n\
         \x20 v_mov_b32_e32 v16, s21\n\
         \x20 v_addc_co_u32 v19, vcc, v16, v19, vcc\n\
         \x20 v_cvt_f16_f32_e32 v12, v12\n\
         \x20 global_store_short v[18:19], v12, off\n\
         \x20 s_branch {exit_lbl}\n\
         {lpfx}_st_bf16:\n\
         \x20 v_lshrrev_b32_e32 v19, 31, v17\n\
         \x20 v_lshlrev_b32_e32 v18, 1, v17\n\
         \x20 v_add_co_u32 v18, vcc, s20, v18\n\
         \x20 v_mov_b32_e32 v16, s21\n\
         \x20 v_addc_co_u32 v19, vcc, v16, v19, vcc\n\
         \x20 v_mov_b32_e32 v15, s58\n\
         \x20 v_cmp_u_f32_e64 s[50:51], v12, v12\n\
         \x20 v_bfe_u32 v14, v12, 16, 1\n\
         \x20 v_add_u32_e32 v14, 0x7fff, v14\n\
         \x20 v_add_u32_e32 v14, v12, v14\n\
         \x20 v_cndmask_b32_e64 v12, v14, v15, s[50:51]\n\
         \x20 v_lshrrev_b32_e32 v12, 16, v12\n\
         \x20 global_store_short v[18:19], v12, off\n"
    );
    emit_amdhsa_trailer(out, kid, &name, &exit_lbl, lds_bytes, total_vregs, total_vregs);
}

/// Zero-LDS, zero-barrier CDNA3 (`gfx942`) short-K (`K <= 256` or `K <= 512`) `M=1` TN GEMV:
/// - `k_cap == 256`: 8 independent 32-lane half-waves × 4 rows/half-wave = 32 rows/WG (5-step DPP).
/// - `k_cap == 512`: 4 independent Wave64s × 4 rows/wave = 16 rows/WG (6-step DPP).
fn emit_gemv_tn_shortk_kernel(out: &mut String, kid: usize, dtype: AsmGemmDtype, k_cap: u32) {
    let name = match k_cap {
        256 => gemv_tn_k256_kernel_name(dtype),
        512 => gemv_tn_k512_kernel_name(dtype),
        _ => unreachable!("shortk gemv_tn k_cap must be 256 or 512"),
    };
    let lpfx = format!(".Lskgvsk{kid}");
    let exit_lbl = format!("{lpfx}_exit");
    emit_kernarg_loads_and_zero_acc(out, &name, 0);
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s28, 0\n\
         \x20 s_cbranch_scc1 {exit_lbl}\n\
         \x20 s_cmp_eq_u32 s29, 0\n\
         \x20 s_cbranch_scc1 {exit_lbl}\n\
         \x20 s_cmp_eq_u32 s30, 0\n\
         \x20 s_cbranch_scc1 {exit_lbl}\n\
         \x20 s_cmp_eq_u32 s4, 0\n\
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
         {lpfx}_no_batch:\n\
         \x20 s_lshl_b32 s53, s30, 1\n\
         \x20 s_mov_b32 s52, 0xffff0000\n\
         \x20 s_mov_b32 s58, 0x7fc00000\n\
         \x20 s_mov_b32 s60, s18\n\
         \x20 s_and_b32 s61, s19, 0xffff\n\
         \x20 s_mov_b32 s62, s53\n\
         \x20 s_mov_b32 s63, 0x20000\n"
    );
    if k_cap == 512 {
        out.push_str(
            "  v_lshrrev_b32_e32 v1, 6, v0\n\
             \x20 v_and_b32_e32 v2, 63, v0\n\
             \x20 v_lshlrev_b32_e32 v3, 4, v2\n\
             \x20 v_lshlrev_b32_e32 v4, 2, v1\n\
             \x20 s_nop 0\n\
             \x20 v_readfirstlane_b32 s56, v4\n\
             \x20 s_lshl_b32 s57, s2, 4\n\
             \x20 s_add_u32 s57, s57, s56\n",
        );
        let _ = write!(
            out,
            "  s_cmp_ge_u32 s57, s28\n\
             \x20 s_cbranch_scc1 {exit_lbl}\n"
        );
        for r in 0..4u32 {
            let base = 64 + r * 4;
            let _ = write!(
                out,
                "  s_add_u32 s86, s57, {r}\n\
                 \x20 v_mov_b32_e32 v14, s86\n\
                 \x20 v_mov_b32_e32 v15, s31\n\
                 \x20 v_mul_lo_u32 v16, v14, v15\n\
                 \x20 v_mul_hi_u32 v17, v14, v15\n\
                 \x20 v_add_co_u32 v16, vcc, s16, v16\n\
                 \x20 v_mov_b32_e32 v18, s17\n\
                 \x20 v_addc_co_u32 v17, vcc, v18, v17, vcc\n\
                 \x20 s_nop 0\n\
                 \x20 v_readfirstlane_b32 s{base}, v16\n\
                 \x20 v_readfirstlane_b32 s{}, v17\n\
                 \x20 s_and_b32 s{}, s{}, 0xffff\n\
                 \x20 s_cmp_lt_u32 s86, s28\n\
                 \x20 s_cselect_b32 s{}, s53, 0\n\
                 \x20 s_mov_b32 s{}, 0x20000\n",
                base + 1,
                base + 1,
                base + 1,
                base + 2,
                base + 3,
            );
        }
        out.push_str(
            "  s_nop 1\n\
             \x20 buffer_load_dwordx4 v[12:15], v3, s[60:63], 0 offen\n",
        );
        for r in 0..4u32 {
            let vdst = 16 + r * 4;
            let srd = 64 + r * 4;
            let _ = writeln!(
                out,
                "  buffer_load_dwordx4 v[{vdst}:{}], v3, s[{srd}:{}], 0 offen nt",
                vdst + 3,
                srd + 3
            );
        }
        out.push_str("  v_mov_b32_e32 v40, s57\n");
    } else {
        // k_cap == 256: 32 rows/WG = 8 half-waves of 32 lanes × 4 rows/half-wave.
        let _ = write!(
            out,
            "  s_lshl_b32 s57, s2, 5\n\
             \x20 s_cmp_ge_u32 s57, s28\n\
             \x20 s_cbranch_scc1 {exit_lbl}\n\
             \x20 v_lshrrev_b32_e32 v1, 5, v0\n\
             \x20 v_and_b32_e32 v2, 31, v0\n\
             \x20 v_lshlrev_b32_e32 v3, 4, v2\n\
             \x20 v_lshlrev_b32_e32 v1, 2, v1\n\
             \x20 v_add_u32_e32 v40, s57, v1\n\
             \x20 buffer_load_dwordx4 v[12:15], v3, s[60:63], 0 offen\n"
        );
        for v in 16..32u32 {
            let _ = writeln!(out, "  v_mov_b32_e32 v{v}, 0");
        }
        out.push_str(
            "  v_mov_b32_e32 v41, s31\n\
             \x20 v_mul_lo_u32 v42, v40, v41\n\
             \x20 v_mul_hi_u32 v43, v40, v41\n\
             \x20 v_add_co_u32 v42, vcc, s16, v42\n\
             \x20 v_mov_b32_e32 v44, s17\n\
             \x20 v_addc_co_u32 v43, vcc, v44, v43, vcc\n\
             \x20 v_add_co_u32 v42, vcc, v42, v3\n\
             \x20 v_addc_co_u32 v43, vcc, 0, v43, vcc\n\
             \x20 v_cmp_lt_u32_e64 s[64:65], v3, s53\n",
        );
        for r in 0..4u32 {
            let vdst = 16 + r * 4;
            if r > 0 {
                out.push_str(
                    "  v_add_co_u32 v42, vcc, s31, v42\n\
                     \x20 v_addc_co_u32 v43, vcc, 0, v43, vcc\n",
                );
                let _ = writeln!(out, "  v_add_u32_e32 v41, {r}, v40");
                out.push_str("  v_cmp_lt_u32_e64 s[66:67], v41, s28\n");
            } else {
                out.push_str("  v_cmp_lt_u32_e64 s[66:67], v40, s28\n");
            }
            let _ = write!(
                out,
                "  s_and_b64 s[66:67], s[66:67], s[64:65]\n\
                 \x20 s_and_saveexec_b64 s[80:81], s[66:67]\n\
                 \x20 global_load_dwordx4 v[{vdst}:{}], v[42:43], off nt\n\
                 \x20 s_mov_b64 exec, s[48:49]\n",
                vdst + 3
            );
        }
    }

    for acc in 4..12u32 {
        let _ = writeln!(out, "  v_mov_b32_e32 v{acc}, 0");
    }
    out.push_str("  s_waitcnt vmcnt(0)\n");

    match dtype {
        AsmGemmDtype::Bf16 => {
            for j in 0..4u32 {
                let xv = 12 + j;
                let _ = write!(
                    out,
                    "  v_lshlrev_b32_e32 v{}, 16, v{xv}\n\
                     \x20 v_and_b32_e32 v{}, s52, v{xv}\n",
                    32 + j * 2,
                    33 + j * 2,
                );
            }
            for j in 0..4u32 {
                let xl = 32 + j * 2;
                let xh = 33 + j * 2;
                for r in 0..4u32 {
                    let av = 16 + r * 4 + j;
                    let acc_l = 4 + 2 * r;
                    let acc_h = 5 + 2 * r;
                    let _ = write!(
                        out,
                        "  v_lshlrev_b32_e32 v44, 16, v{av}\n\
                         \x20 v_and_b32_e32 v45, s52, v{av}\n\
                         \x20 v_fma_f32 v{acc_l}, v44, v{xl}, v{acc_l}\n\
                         \x20 v_fma_f32 v{acc_h}, v45, v{xh}, v{acc_h}\n"
                    );
                }
            }
        }
        AsmGemmDtype::F16 => {
            for j in 0..4u32 {
                let xv = 12 + j;
                for r in 0..4u32 {
                    let av = 16 + r * 4 + j;
                    let acc = 4 + 2 * r + (j & 1);
                    let _ = writeln!(out, "  v_dot2_f32_f16 v{acc}, v{av}, v{xv}, v{acc}");
                }
            }
        }
        _ => unreachable!("shortk gemv_tn emits only f16/bf16"),
    }

    for r in 0..4u32 {
        let _ = writeln!(
            out,
            "  v_add_f32_e32 v{}, v{}, v{}",
            12 + r,
            4 + 2 * r,
            5 + 2 * r
        );
    }
    out.push_str("  s_nop 1\n");
    let dpp_steps: &[&str] = if k_cap == 512 {
        &[
            "row_shr:1 row_mask:0xf bank_mask:0xf",
            "row_shr:2 row_mask:0xf bank_mask:0xf",
            "row_shr:4 row_mask:0xf bank_mask:0xf",
            "row_shr:8 row_mask:0xf bank_mask:0xf",
            "row_bcast:15 row_mask:0xa bank_mask:0xf",
            "row_bcast:31 row_mask:0xc bank_mask:0xf",
        ]
    } else {
        &[
            "row_shr:1 row_mask:0xf bank_mask:0xf",
            "row_shr:2 row_mask:0xf bank_mask:0xf",
            "row_shr:4 row_mask:0xf bank_mask:0xf",
            "row_shr:8 row_mask:0xf bank_mask:0xf",
            "row_bcast:15 row_mask:0xa bank_mask:0xf",
        ]
    };
    for dpp in dpp_steps {
        for r in 0..4u32 {
            let v = 12 + r;
            let _ = writeln!(out, "  v_add_f32_dpp v{v}, v{v}, v{v} {dpp}");
        }
        out.push_str("  s_nop 1\n");
    }

    let last_lane = if k_cap == 512 { 63u32 } else { 31u32 };
    let _ = write!(
        out,
        "  v_cmp_eq_u32_e64 s[50:51], {last_lane}, v2\n\
         \x20 s_and_saveexec_b64 s[80:81], s[50:51]\n\
         \x20 s_cbranch_execz {exit_lbl}\n\
         \x20 s_mov_b64 s[82:83], exec\n"
    );
    for r in 0..4u32 {
        let v = 12 + r;
        let _ = writeln!(out, "  v_mul_f32_e32 v{v}, s34, v{v}");
    }
    let _ = write!(
        out,
        "  s_cmp_eq_u32 s35, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_st_f16\n\
         \x20 s_cmp_eq_u32 s35, 2\n\
         \x20 s_cbranch_scc1 {lpfx}_st_bf16\n"
    );
    // f32 store path
    for r in 0..4u32 {
        let v = 12 + r;
        if r == 0 {
            out.push_str("  v_mov_b32_e32 v17, v40\n");
        } else {
            let _ = writeln!(out, "  v_add_u32_e32 v17, {r}, v40");
        }
        let _ = write!(
            out,
            "  v_cmp_lt_u32_e64 s[50:51], v17, s28\n\
             \x20 s_and_b64 exec, s[82:83], s[50:51]\n\
             \x20 v_lshrrev_b32_e32 v19, 30, v17\n\
             \x20 v_lshlrev_b32_e32 v18, 2, v17\n\
             \x20 v_add_co_u32 v18, vcc, s20, v18\n\
             \x20 v_mov_b32_e32 v44, s21\n\
             \x20 v_addc_co_u32 v19, vcc, v44, v19, vcc\n\
             \x20 global_store_dword v[18:19], v{v}, off\n"
        );
    }
    let _ = write!(out, "  s_branch {exit_lbl}\n{lpfx}_st_f16:\n");
    // f16 store path
    for r in 0..4u32 {
        let v = 12 + r;
        if r == 0 {
            out.push_str("  v_mov_b32_e32 v17, v40\n");
        } else {
            let _ = writeln!(out, "  v_add_u32_e32 v17, {r}, v40");
        }
        let _ = write!(
            out,
            "  v_cmp_lt_u32_e64 s[50:51], v17, s28\n\
             \x20 s_and_b64 exec, s[82:83], s[50:51]\n\
             \x20 v_lshrrev_b32_e32 v19, 31, v17\n\
             \x20 v_lshlrev_b32_e32 v18, 1, v17\n\
             \x20 v_add_co_u32 v18, vcc, s20, v18\n\
             \x20 v_mov_b32_e32 v44, s21\n\
             \x20 v_addc_co_u32 v19, vcc, v44, v19, vcc\n\
             \x20 v_cvt_f16_f32_e32 v44, v{v}\n\
             \x20 global_store_short v[18:19], v44, off\n"
        );
    }
    let _ = write!(out, "  s_branch {exit_lbl}\n{lpfx}_st_bf16:\n");
    // bf16 store path
    for r in 0..4u32 {
        let v = 12 + r;
        if r == 0 {
            out.push_str("  v_mov_b32_e32 v17, v40\n");
        } else {
            let _ = writeln!(out, "  v_add_u32_e32 v17, {r}, v40");
        }
        let _ = write!(
            out,
            "  v_cmp_lt_u32_e64 s[50:51], v17, s28\n\
             \x20 s_and_b64 exec, s[82:83], s[50:51]\n\
             \x20 v_lshrrev_b32_e32 v19, 31, v17\n\
             \x20 v_lshlrev_b32_e32 v18, 1, v17\n\
             \x20 v_add_co_u32 v18, vcc, s20, v18\n\
             \x20 v_mov_b32_e32 v44, s21\n\
             \x20 v_addc_co_u32 v19, vcc, v44, v19, vcc\n\
             \x20 v_mov_b32_e32 v45, s58\n\
             \x20 v_cmp_u_f32_e64 s[50:51], v{v}, v{v}\n\
             \x20 v_bfe_u32 v44, v{v}, 16, 1\n\
             \x20 v_add_u32_e32 v44, 0x7fff, v44\n\
             \x20 v_add_u32_e32 v44, v{v}, v44\n\
             \x20 v_cndmask_b32_e64 v44, v44, v45, s[50:51]\n\
             \x20 v_lshrrev_b32_e32 v44, 16, v44\n\
             \x20 global_store_short v[18:19], v44, off\n"
        );
    }
    emit_amdhsa_trailer(out, kid, &name, &exit_lbl, 0, 48, 48);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llvm_toolchain::{
        compile_asm_to_hsaco, disassemble_hsaco_with_objdump, LlvmToolchain,
    };
    use crate::tile_tuner::verify_hsaco_zero_spill;

    #[test]
    fn cdna_skinny_sk_sentinel_metadata_and_immediates() {
        assert!(is_cdna_skinny_sk_module_request(
            b"; AMDA_CDNA_SKINNY_SK_MODULE v1\0"
        ));
        assert!(is_cdna_skinny_sk_module_request(
            b"  \n; AMDA_CDNA_SKINNY_SK_MODULE"
        ));
        assert!(!is_cdna_skinny_sk_module_request(
            b"; AMDA_CDNA3_BF16_DB_MODULE v7\0"
        ));

        let m942 = cdna_skinny_sk_kernel_metadata_list(IsaTarget::Gfx942);
        assert_eq!(m942.len(), CDNA_SKINNY_SK_GFX942_KERNEL_COUNT);
        for m in &m942 {
            assert_eq!(m.kernarg_segment_size, AMDA_ASM_GEMM_KERNARG_BYTES);
            assert!(m.group_segment_fixed_size <= 65_536);
            assert_eq!(m.private_segment_fixed_size, 0);
        }

        let m950 = cdna_skinny_sk_kernel_metadata_list(IsaTarget::Gfx950);
        assert_eq!(m950.len(), CDNA_SKINNY_SK_GFX950_KERNEL_COUNT);
        for m in &m950 {
            assert_eq!(m.kernarg_segment_size, AMDA_ASM_GEMM_KERNARG_BYTES);
            assert_eq!(m.group_segment_fixed_size, 131_072);
            assert_eq!(m.private_segment_fixed_size, 0);
        }

        for target in [IsaTarget::Gfx942, IsaTarget::Gfx950] {
            let asm = emit_cdna_skinny_sk_module(target).expect("emit asm");
            for tok in asm.split("offset:").skip(1) {
                let digits: String = tok.chars().take_while(|c| c.is_ascii_digit()).collect();
                let off: u32 = digits.parse().expect("numeric offset immediate");
                assert!(
                    off <= 65_535,
                    "{target}: LDS/global offset {off} exceeds 16-bit immediate"
                );
            }
        }
        let asm942 = emit_cdna_skinny_sk_module(IsaTarget::Gfx942).unwrap();
        assert!(asm942.contains("amda_sk_gemm_32x16_f16"));
        assert!(asm942.contains("amda_sk_gemm_32x16_bf16"));
        assert!(asm942.contains("amda_sk_gemm_64x16_f16"));
        assert!(asm942.contains("amda_sk_gemm_64x16_bf16"));
        assert!(asm942.contains("amda_sk_gemm_32x64_bf16"));
        assert!(asm942.contains("amda_sk_gemm_32x128_bf16"));
        assert!(asm942.contains("amda_sk_gemm_128x32_bf16"));
        assert!(asm942.contains("amda_sk_gemm_64x64_bf16"));
        assert!(asm942.contains("amda_sk_persist_128x64_bf16"));
        assert!(asm942.contains("amda_sk_persist_256x256_bf16"));
        assert!(asm942.contains("amda_sk_persist_256x256_nn_bf16"));
        assert!(asm942.contains("amda_sk_persist_256x256_e4m3_e4m3"));
        assert!(asm942.contains("amda_sk_db_128x128_e4m3_e4m3"));
        assert!(asm942.contains("amda_sk_gemv_tn_f16"));
        assert!(asm942.contains("amda_sk_gemv_tn_bf16"));
        assert!(asm942.contains("amda_sk_gemv_tn_r2_f16"));
        assert!(asm942.contains("amda_sk_gemv_tn_r2_bf16"));
        assert!(asm942.contains("amda_sk_gemv_tn_r1_f16"));
        assert!(asm942.contains("amda_sk_gemv_tn_r1_bf16"));
        assert!(asm942.contains("amda_sk_gemv_tn_k256_f16"));
        assert!(asm942.contains("amda_sk_gemv_tn_k256_bf16"));
        assert!(asm942.contains("amda_sk_gemv_tn_k512_f16"));
        assert!(asm942.contains("amda_sk_gemv_tn_k512_bf16"));
        assert!(asm942.contains("offen nt"));
        assert!(asm942.contains("s_mov_b32 s53, 0x7f7f7f7f"));
        assert!(asm942.contains("s_load_dword s74, s[24:25], 0x0 glc"));
        assert!(asm942.contains("s_load_dword s75, s[26:27], 0x0 glc"));
        let asm950 = emit_cdna_skinny_sk_module(IsaTarget::Gfx950).unwrap();
        assert!(asm950.contains("amda_sk_cdna4_pp_256x256_f16"));
        assert!(asm950.contains("amda_sk_cdna4_pp_256x256_bf16"));
        assert!(asm950.contains("v_mfma_f32_16x16x32_bf16"));
        assert!(asm950.contains("v_cvt_pk_bf16_f32"));
    }

    #[test]
    fn persist_sk_partitioning_slot_disjointness_and_arrival_reduction() {
        let shapes = [
            (3584u32, 512u32, 3584u32, 304u32),
            (4096, 256, 4096, 304),
            (2048, 2048, 2048, 304),
            (128, 64, 64, 8),
            (256, 128, 128, 16),
        ];
        for (m, n, k, w_req) in shapes {
            let n_tiles = m.div_ceil(128) * n.div_ceil(64);
            let k_iters = k.div_ceil(64);
            let total_units = n_tiles * k_iters;
            let w_act = w_req.max(1).min(total_units);
            let q_u = total_units / w_act;
            let r_u = total_units % w_act;
            let r_bnd = r_u * (q_u + 1);
            let owner = |u: u32| -> u32 {
                if u < r_bnd {
                    u / (q_u + 1)
                } else {
                    r_u + (u - r_bnd) / q_u
                }
            };

            let mut used_slots = std::collections::HashMap::<u32, (u32, u32)>::new();
            let mut tile_contribs = vec![Vec::<(u32, u32, u32)>::new(); n_tiles as usize];
            let mut covered = 0u32;

            for wg in 0..w_act {
                let u_start = wg * q_u + wg.min(r_u);
                let u_end = (wg + 1) * q_u + (wg + 1).min(r_u);
                let mut u_cur = u_start;
                while u_cur < u_end {
                    let tile_idx = u_cur / k_iters;
                    let ks_start = u_cur % k_iters;
                    let u_tile_end = u_end.min((tile_idx + 1) * k_iters);
                    let ks_end = u_tile_end - tile_idx * k_iters;
                    covered += ks_end - ks_start;
                    if !(ks_start == 0 && ks_end == k_iters) {
                        let slot = 2 * wg + u32::from(ks_start == 0);
                        assert!(
                            used_slots.insert(slot, (wg, tile_idx)).is_none(),
                            "slot collision {slot} for {m}x{n}x{k}"
                        );
                        tile_contribs[tile_idx as usize].push((wg, ks_start, ks_end));
                    } else {
                        tile_contribs[tile_idx as usize].push((wg, ks_start, ks_end));
                    }
                    u_cur = u_tile_end;
                }
            }
            assert_eq!(covered, total_units);

            for (tile_idx, list) in tile_contribs.iter().enumerate() {
                let u_first = (tile_idx as u32) * k_iters;
                let u_last = u_first + k_iters - 1;
                let p_first = owner(u_first);
                let p_last = owner(u_last);
                assert_eq!(list.len(), (p_last - p_first + 1) as usize);
                // Verify exact contiguous K-coverage and arrival reduction.
                let mut cursor = 0u32;
                let mut sum_units = 0u32;
                for (i, &(wg, ks, ke)) in list.iter().enumerate() {
                    assert_eq!(wg, p_first + i as u32);
                    assert_eq!(ks, cursor);
                    cursor = ke;
                    sum_units += ke - ks;
                    if list.len() > 1 {
                        let expected_slot = 2 * wg + u32::from(wg == p_first);
                        assert_eq!(used_slots.get(&expected_slot), Some(&(wg, tile_idx as u32)));
                    }
                }
                assert_eq!(cursor, k_iters);
                assert_eq!(sum_units, k_iters);
            }
        }
    }

    #[test]
    fn cdna_skinny_sk_modules_assemble_zero_spill_gfx942_and_gfx950() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1")
            || !tc.has_asm_tools()
        {
            return;
        }
        for (target, expected_count) in [
            (IsaTarget::Gfx942, CDNA_SKINNY_SK_GFX942_KERNEL_COUNT),
            (IsaTarget::Gfx950, CDNA_SKINNY_SK_GFX950_KERNEL_COUNT),
        ] {
            let asm = emit_cdna_skinny_sk_module(target).expect("emit asm");
            let raw_hsaco = compile_asm_to_hsaco(&[("cdna_skinny_sk", &asm)], target)
                .unwrap_or_else(|e| panic!("cdna_skinny_sk.s failed on {target}: {e}"));
            let metas = cdna_skinny_sk_kernel_metadata_list(target);
            let hsaco = amda_elf::append_amda_sections_to_hsaco(&raw_hsaco, &metas, None)
                .expect("append .note.amda");
            let parsed = amda_elf::parse_hsaco(&hsaco).expect("parse HSACO");
            assert_eq!(parsed.kernels.len(), expected_count);
            verify_hsaco_zero_spill(&hsaco)
                .unwrap_or_else(|e| panic!("cdna_skinny_sk zero-spill failed on {target}: {e}"));
            if target == IsaTarget::Gfx950 {
                if let Ok(Some(dis)) = disassemble_hsaco_with_objdump(&hsaco, IsaTarget::Gfx950) {
                    assert!(dis.contains("v_mfma_f32_16x16x32_f16"));
                    assert!(dis.contains("v_mfma_f32_16x16x32_bf16"));
                    assert!(dis.contains("s_setprio"));
                }
            }
        }
    }
}
