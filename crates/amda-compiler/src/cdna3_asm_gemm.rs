//! Phase 3 Surgical CDNA3 (`gfx942`) AMDGPU Assembly (`.s`) GEMM Microkernels.
//!
//! Unified 8-wave (`512` threads, `4x2` wave grid) single-buffered LDS `SIA3` + `s_setprio`
//! microkernels across 6 tile shapes (`32x32` + `16x16` MFMA), full-grid XCD Mall/L2 swizzling
//! (`n_tiles >= 64`), pair-0 global prefetch for `k_pairs=4` shapes, branchless 4-op OCP-to-FNUZ
//! FP8 SWAR, and 4-quad batched single-pass `sc0 sc1` self-cleaning Split-K:
//! * `amda_asm_gemm_256x256_{f16,bf16,e4m3_e4m3,e4m3_e5m2,e5m2_e4m3,e5m2_e5m2}`:
//!   8-wave (`512`), `32x32` MFMA, `BK=128B` SB `64 KiB` LDS (`1 WG/CU`), `228` regs.
//! * `amda_asm_gemm_256x224_{f16,bf16,e4m3_e4m3,e4m3_e5m2,e5m2_e4m3,e5m2_e5m2}`:
//!   8-wave (`512`), `16x16` MFMA, `BK=128B` SB `64 KiB` LDS (`1 WG/CU`), `248` regs.
//! * `amda_asm_gemm_256x128_{f16,bf16}`:
//!   8-wave (`512`), `16x16` MFMA, `BK=128B` SB `48 KiB` LDS (`1 WG/CU`), `168` regs.
//! * `amda_asm_gemm_128x128_{f16,bf16,e4m3_e4m3,e4m3_e5m2,e5m2_e4m3,e5m2_e5m2}`:
//!   8-wave (`512`), `16x16` MFMA, `BK=128B` SB `32 KiB` LDS (`2 WGs/CU`), `108` regs.
//! * `amda_asm_gemm_128x64_{f16,bf16}`:
//!   4-wave (`256`), `16x16` MFMA, `BK=128B` SB `24 KiB` LDS (`2 WGs/CU`), `120` regs.
//! * `amda_asm_gemm_64x64_{f16,bf16}`:
//!   8-wave (`512`), `16x16` MFMA, `BK=256B` SB `32 KiB` LDS (`2 WGs/CU`), `72` regs.
//! * `amda_asm_gemm_{shape}_{f16,bf16}_nn` (`12` kernels):
//!   Native `ta=0, tb=0` fused load-transpose (`A` M-contiguous `[K, M]` loaded coalesced via
//!   `buffer_load_dwordx4`, transposed in-register with `v_perm_b32`, written with 0-way bank
//!   conflict XOR swizzle `chunk16 ^ (m_row & 7) ^ ((m_row >> 3) & 7)`).

use amda_elf::{KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Fixed kernarg buffer size in bytes for all `amda_asm_gemm_*` kernels (`120 B`).
pub const AMDA_ASM_GEMM_KERNARG_BYTES: u32 = 120;

/// Data format combination emitted as a CDNA3 `.s` GEMM kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsmGemmDtype {
    F16,
    Bf16,
    E4m3E4m3,
    E4m3E5m2,
    E5m2E4m3,
    E5m2E5m2,
}

impl AsmGemmDtype {
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::E4m3E4m3 => "e4m3_e4m3",
            Self::E4m3E5m2 => "e4m3_e5m2",
            Self::E5m2E4m3 => "e5m2_e4m3",
            Self::E5m2E5m2 => "e5m2_e5m2",
        }
    }

    pub const fn is_fp8(self) -> bool {
        matches!(
            self,
            Self::E4m3E4m3 | Self::E4m3E5m2 | Self::E5m2E4m3 | Self::E5m2E5m2
        )
    }

    pub const fn elem_bytes(self) -> u32 {
        if self.is_fp8() {
            1
        } else {
            2
        }
    }

    const fn mfma_16x16_mnemonic(self) -> &'static str {
        match self {
            Self::F16 => "v_mfma_f32_16x16x16_f16",
            Self::Bf16 => "v_mfma_f32_16x16x16bf16_1k",
            Self::E4m3E4m3 => "v_mfma_f32_16x16x32_fp8_fp8",
            Self::E4m3E5m2 => "v_mfma_f32_16x16x32_fp8_bf8",
            Self::E5m2E4m3 => "v_mfma_f32_16x16x32_bf8_fp8",
            Self::E5m2E5m2 => "v_mfma_f32_16x16x32_bf8_bf8",
        }
    }

    const fn mfma_32x32_mnemonic(self) -> &'static str {
        match self {
            Self::F16 => "v_mfma_f32_32x32x8_f16",
            Self::Bf16 => "v_mfma_f32_32x32x8bf16_1k",
            Self::E4m3E4m3 => "v_mfma_f32_32x32x16_fp8_fp8",
            Self::E4m3E5m2 => "v_mfma_f32_32x32x16_fp8_bf8",
            Self::E5m2E4m3 => "v_mfma_f32_32x32x16_bf8_fp8",
            Self::E5m2E5m2 => "v_mfma_f32_32x32x16_bf8_bf8",
        }
    }
}

/// Supported CDNA3 `.s` tile shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsmGemmShape {
    Tile256x256,
    Tile256x224,
    Tile256x128,
    Tile128x128,
    Tile128x64,
    Tile64x64,
}

impl AsmGemmShape {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Tile256x256 => "256x256",
            Self::Tile256x224 => "256x224",
            Self::Tile256x128 => "256x128",
            Self::Tile128x128 => "128x128",
            Self::Tile128x64 => "128x64",
            Self::Tile64x64 => "64x64",
        }
    }

    pub const fn bm(self) -> u32 {
        match self {
            Self::Tile256x256 | Self::Tile256x224 | Self::Tile256x128 => 256,
            Self::Tile128x128 | Self::Tile128x64 => 128,
            Self::Tile64x64 => 64,
        }
    }

    pub const fn bn(self) -> u32 {
        match self {
            Self::Tile256x256 => 256,
            Self::Tile256x224 => 224,
            Self::Tile256x128 | Self::Tile128x128 => 128,
            Self::Tile128x64 | Self::Tile64x64 => 64,
        }
    }

    const fn wave_m(self) -> u32 {
        match self {
            Self::Tile128x64 => 2,
            _ => 4,
        }
    }

    const fn wave_n(self) -> u32 {
        2
    }

    pub const fn threads(self) -> u32 {
        self.wave_m() * self.wave_n() * 64
    }

    pub const fn is_32x32(self) -> bool {
        matches!(self, Self::Tile256x256)
    }

    pub const fn is_double_buffered(self) -> bool {
        false
    }

    pub const fn bk_bytes(self) -> u32 {
        match self {
            Self::Tile64x64 => 256,
            Self::Tile256x256
            | Self::Tile256x224
            | Self::Tile256x128
            | Self::Tile128x128
            | Self::Tile128x64 => 128,
        }
    }

    pub const fn bk_elems(self, dtype: AsmGemmDtype) -> u32 {
        self.bk_bytes() / dtype.elem_bytes()
    }

    pub const fn lds_stage_bytes(self) -> u32 {
        let step_rows = self.threads() / (self.bk_bytes() / 16);
        (self.bm() + self.bn().next_multiple_of(step_rows)) * self.bk_bytes()
    }

    pub const fn lds_bytes(self) -> u32 {
        let stages = if self.is_double_buffered() { 2 } else { 1 };
        self.lds_stage_bytes() * stages
    }

    const fn wave_tile_m(self) -> u32 {
        self.bm() / self.wave_m()
    }

    const fn wave_tile_n(self) -> u32 {
        self.bn() / self.wave_n()
    }

    const fn mfma_mn(self) -> u32 {
        if self.is_32x32() {
            32
        } else {
            16
        }
    }

    const fn m_subtiles(self) -> u32 {
        self.wave_tile_m() / self.mfma_mn()
    }

    const fn n_subtiles(self) -> u32 {
        self.wave_tile_n() / self.mfma_mn()
    }

    const fn acc_per_slot(self) -> u32 {
        if self.is_32x32() {
            16
        } else {
            4
        }
    }

    const fn acc_regs(self) -> u32 {
        self.m_subtiles() * self.n_subtiles() * self.acc_per_slot()
    }

    const fn k_pairs(self) -> u32 {
        if self.is_32x32() {
            // Each ds_read_b128 holds 2 32x32x8 k_steps across lg = 0..1 (32B total across lanes),
            // so BK = 64B covers k_pairs = 2 pairs (`pair * 2 + lg`).
            self.bk_bytes() / 32
        } else {
            self.bk_bytes() / 64
        }
    }

    const fn gld_slots(self) -> u32 {
        if self.is_double_buffered() {
            2
        } else {
            1
        }
    }

    const fn accum_offset_for(self, is_nn: bool) -> u32 {
        let chunks_per_row = self.bk_bytes() / 16;
        let step_rows = self.threads() / chunks_per_row;
        let a_chunks = self.bm() / step_rows;
        let b_chunks = self.bn().div_ceil(step_rows);
        let k_pairs = self.k_pairs();
        let extra = if is_nn { 4 } else { 3 };
        let gld_a_base = (extra + a_chunks + b_chunks + 2 * k_pairs).next_multiple_of(4);
        let op_base = gld_a_base + self.gld_slots() * (a_chunks + b_chunks) * 4;
        let pair_stride = (self.m_subtiles() + self.n_subtiles()) * 4;
        let cand = (op_base + 2 * pair_stride).next_multiple_of(4);
        if cand < 64 {
            64
        } else {
            cand
        }
    }
}

/// Returns the canonical symbol name for `(shape, dtype)`.
pub fn cdna3_asm_gemm_kernel_name(shape: AsmGemmShape, dtype: AsmGemmDtype) -> String {
    format!("amda_asm_gemm_{}_{}", shape.tag(), dtype.suffix())
}

/// Returns the canonical native NN (`ta=0, tb=0`) symbol name for `(shape, dtype)`.
pub fn cdna3_asm_gemm_nn_kernel_name(shape: AsmGemmShape, dtype: AsmGemmDtype) -> String {
    format!("amda_asm_gemm_{}_{}_nn", shape.tag(), dtype.suffix())
}

/// Canonical `(shape, dtype)` TN variants emitted for `gfx942` (24 kernels).
pub const CDNA3_ASM_GEMM_VARIANTS: [(AsmGemmShape, AsmGemmDtype); 24] = [
    (AsmGemmShape::Tile256x256, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::E4m3E4m3),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::E4m3E5m2),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::E5m2E4m3),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::E5m2E5m2),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::E4m3E4m3),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::E4m3E5m2),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::E5m2E4m3),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::E5m2E5m2),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::F16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E4m3E4m3),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E4m3E5m2),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E5m2E4m3),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E5m2E5m2),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::F16),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile64x64, AsmGemmDtype::F16),
    (AsmGemmShape::Tile64x64, AsmGemmDtype::Bf16),
];

/// Native NN (`ta=0, tb=0`) `(shape, dtype)` variants emitted for `gfx942` (12 kernels).
pub const CDNA3_ASM_GEMM_NN_VARIANTS: [(AsmGemmShape, AsmGemmDtype); 12] = [
    (AsmGemmShape::Tile256x256, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::F16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::F16),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile64x64, AsmGemmDtype::F16),
    (AsmGemmShape::Tile64x64, AsmGemmDtype::Bf16),
];

/// Uniform 120-byte kernarg argument layout for all `amda_asm_gemm_*` kernels.
pub fn amda_asm_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 20] = [
        ("A_ptr", 0, 8, true),
        ("B_ptr", 8, 8, true),
        ("C_ptr", 16, 8, true),
        ("ws_partials", 24, 8, true),
        ("a_scale_ptr", 32, 8, true),
        ("b_scale_ptr", 40, 8, true),
        ("m", 48, 4, false),
        ("n", 52, 4, false),
        ("k", 56, 4, false),
        ("lda_bytes", 60, 4, false),
        ("ldb_bytes", 64, 4, false),
        ("ldc_elems", 68, 4, false),
        ("alpha", 72, 4, false),
        ("out_kind", 76, 4, false),
        ("split_k", 80, 4, false),
        ("flags", 84, 4, false),
        ("stride_a_bytes", 88, 8, false),
        ("stride_b_bytes", 96, 8, false),
        ("stride_c_elems", 104, 8, false),
        ("ws_flags", 112, 8, true),
    ];
    ARGS.iter()
        .map(|&(name, offset, size, is_ptr)| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if is_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        })
        .collect()
}

/// Returns [`KernelMetadata`] entries for all `gfx942` `.s` GEMM microkernels (24 TN + 12 NN).
pub fn cdna3_asm_gemm_kernel_metadata_list() -> Vec<KernelMetadata> {
    let args = amda_asm_gemm_kernel_args();
    let mut out = Vec::with_capacity(CDNA3_ASM_GEMM_VARIANTS.len() + CDNA3_ASM_GEMM_NN_VARIANTS.len());
    for &(shape, dtype) in &CDNA3_ASM_GEMM_VARIANTS {
        let name = cdna3_asm_gemm_kernel_name(shape, dtype);
        out.push(KernelMetadata {
            symbol: format!("{name}.kd"),
            name,
            kernarg_segment_size: AMDA_ASM_GEMM_KERNARG_BYTES,
            group_segment_fixed_size: shape.lds_bytes(),
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: shape.threads(),
            args: args.clone(),
        });
    }
    for &(shape, dtype) in &CDNA3_ASM_GEMM_NN_VARIANTS {
        let name = cdna3_asm_gemm_nn_kernel_name(shape, dtype);
        out.push(KernelMetadata {
            symbol: format!("{name}.kd"),
            name,
            kernarg_segment_size: AMDA_ASM_GEMM_KERNARG_BYTES,
            group_segment_fixed_size: shape.lds_bytes(),
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: shape.threads(),
            args: args.clone(),
        });
    }
    out
}

/// Emits complete `gfx942` AMDGPU assembly for all [`CDNA3_ASM_GEMM_VARIANTS`] and [`CDNA3_ASM_GEMM_NN_VARIANTS`].
pub fn emit_cdna3_asm_gemm_module() -> String {
    let mut out = String::with_capacity(1024 * 1024);
    out.push_str(".amdgcn_target \"amdgcn-amd-amdhsa--gfx942\"\n");
    let mut idx = 0usize;
    for &(shape, dtype) in &CDNA3_ASM_GEMM_VARIANTS {
        emit_single_kernel(&mut out, idx, shape, dtype, false);
        idx += 1;
    }
    for &(shape, dtype) in &CDNA3_ASM_GEMM_NN_VARIANTS {
        emit_single_kernel(&mut out, idx, shape, dtype, true);
        idx += 1;
    }
    // Emit standard CDNA3 `s_nop 0` (`0xbf800000`) trailing prefetch cushion after `.text`.
    out.push_str("  .text\n  .p2alignl 6, 0xbf800000\n  .fill 256, 4, 0xbf800000\n");
    out
}

/// Emits `v_q = num / den` and `v_rem = num % den` (exact 32-bit unsigned div via FP64 rcp + ±1 fixup).
pub(crate) fn emit_vgpr_udiv_rem(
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
         \x20 s_nop 1\n\
         \x20 v_mul_f64 v[{t0}:{}], v[{t0}:{}], v[{t2}:{}]\n\
         \x20 v_cvt_u32_f64_e32 v{v_q}, v[{t0}:{}]\n\
         \x20 v_mul_lo_u32 v{t4}, v{v_q}, v{v_den}\n\
         \x20 v_cmp_gt_u32_e64 s[50:51], v{t4}, v{v_num}\n\
         \x20 v_subrev_u32_e32 v{t0}, 1, v{v_q}\n\
         \x20 v_cndmask_b32_e64 v{v_q}, v{v_q}, v{t0}, s[50:51]\n\
         \x20 v_mul_lo_u32 v{t4}, v{v_q}, v{v_den}\n\
         \x20 v_sub_u32_e32 v{v_rem}, v{v_num}, v{t4}\n\
         \x20 v_cmp_ge_u32_e64 s[50:51], v{v_rem}, v{v_den}\n\
         \x20 v_add_u32_e32 v{t0}, 1, v{v_q}\n\
         \x20 v_sub_u32_e32 v{t2}, v{v_rem}, v{v_den}\n\
         \x20 v_cndmask_b32_e64 v{v_q}, v{v_q}, v{t0}, s[50:51]\n\
         \x20 v_cndmask_b32_e64 v{v_rem}, v{v_rem}, v{t2}, s[50:51]\n\
         \x20 s_nop 0\n",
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

pub(crate) fn interleave_ops(out: &mut String, mfmas: &[String], mems: &[String]) {
    if mems.is_empty() {
        for m in mfmas {
            out.push_str(m);
        }
        return;
    }
    // Front-load memory ops (dsw/dsr/gld) into the first half of the MFMA block to maximize latency hiding.
    let span = (mfmas.len() / 2).max(1);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); mfmas.len()];
    for j in 0..mems.len() {
        let pos = ((j * span) / mems.len()).min(mfmas.len() - 1);
        buckets[pos].push(j);
    }
    for (i, m) in mfmas.iter().enumerate() {
        for &j in &buckets[i] {
            out.push_str(&mems[j]);
        }
        out.push_str(m);
    }
}

pub(crate) fn emit_fp8_swar_reg(out: &mut String, vr: u32, swar_vt0: u32) {
    let _ = write!(
        out,
        "  v_and_b32_e32 v{swar_vt0}, s53, v{vr}\n\
         \x20 v_add_u32_e32 v{swar_vt0}, s53, v{swar_vt0}\n\
         \x20 v_or_b32_e32 v{swar_vt0}, s53, v{swar_vt0}\n\
         \x20 v_and_b32_e32 v{vr}, v{swar_vt0}, v{vr}\n"
    );
}

/// 3-instruction CDNA3 OCP-to-FNUZ `-0.0` (`0x80 -> 0x00`) SWAR sanitizer (25% fewer VALU ops
/// than [`emit_fp8_swar_reg`]). Requires `s53 = 0x7f7f7f7f` and two scratch VGPRs `t0`, `t1`.
pub(crate) fn emit_fp8_swar_reg_3inst(out: &mut String, vr: u32, t0: u32, t1: u32) {
    let _ = write!(
        out,
        "  v_and_b32_e32 v{t0}, s53, v{vr}\n\
         \x20 v_add_u32_e32 v{t1}, s53, v{t0}\n\
         \x20 v_and_or_b32 v{vr}, v{t1}, v{vr}, v{t0}\n"
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InterleaveOpt {
    None,
    Fp8Swar3,
    NnTransposePair2,
}

fn emit_single_kernel(
    out: &mut String,
    kid: usize,
    shape: AsmGemmShape,
    dtype: AsmGemmDtype,
    is_nn: bool,
) {
    let name = if is_nn {
        cdna3_asm_gemm_nn_kernel_name(shape, dtype)
    } else {
        cdna3_asm_gemm_kernel_name(shape, dtype)
    };
    emit_single_kernel_with_opts(out, kid, &name, shape, dtype, is_nn, InterleaveOpt::None, false);
}

/// Emits a `256×256` OCP-to-FNUZ FP8 TN CDNA3 kernel with 3-inst SWAR interleaved across
/// `pair 2` MFMAs (for `A` chunks after `vmcnt(4)`) and `pair 3` `mf0` MFMAs (for `B` chunks).
pub(crate) fn emit_cdna3_fp8_256x256_interleaved_swar_kernel(
    out: &mut String,
    kid: usize,
    name: &str,
    dtype: AsmGemmDtype,
) {
    assert!(dtype.is_fp8(), "interleaved FP8 SWAR kernel requires FP8 dtype");
    emit_single_kernel_with_opts(
        out,
        kid,
        name,
        AsmGemmShape::Tile256x256,
        dtype,
        false,
        InterleaveOpt::Fp8Swar3,
        false,
    );
}

/// Emits a `256×224` OCP-to-FNUZ FP8 TN CDNA3 kernel (304 CUs = 16×19 exact 1-wave fill on
/// `4096³`) with 3-inst SWAR interleaved across `pair 0` (56 MFMAs) and `mf0` (28 MFMAs).
pub(crate) fn emit_cdna3_fp8_256x224_interleaved_swar_kernel(
    out: &mut String,
    kid: usize,
    name: &str,
    dtype: AsmGemmDtype,
) {
    assert!(dtype.is_fp8(), "interleaved FP8 SWAR kernel requires FP8 dtype");
    emit_single_kernel_with_opts(
        out,
        kid,
        name,
        AsmGemmShape::Tile256x224,
        dtype,
        false,
        InterleaveOpt::Fp8Swar3,
        false,
    );
}

/// Emits a `256×256` NN (`ta=0, tb=0`) CDNA3 `f16`/`bf16` kernel with precomputed LDS write
/// addresses and `v_perm_b32` transposed inside `pair 2` MFMAs (zero VALU ops in `mf0`).
pub(crate) fn emit_cdna3_bf16_256x256_nn_interleaved_kernel(
    out: &mut String,
    kid: usize,
    name: &str,
    dtype: AsmGemmDtype,
) {
    assert!(
        matches!(dtype, AsmGemmDtype::F16 | AsmGemmDtype::Bf16),
        "interleaved NN kernel requires f16 or bf16"
    );
    emit_single_kernel_with_opts(
        out,
        kid,
        name,
        AsmGemmShape::Tile256x256,
        dtype,
        true,
        InterleaveOpt::NnTransposePair2,
        false,
    );
}

/// Emits a Family H Persistent Stream-K `256×256` TN `f16`/`bf16` CDNA3 kernel (`w_launch <= cu`).
pub(crate) fn emit_cdna3_persist_sk_256x256_tn_kernel(
    out: &mut String,
    kid: usize,
    name: &str,
    dtype: AsmGemmDtype,
) {
    assert!(
        matches!(dtype, AsmGemmDtype::F16 | AsmGemmDtype::Bf16),
        "persistent SK 256x256 TN kernel requires f16 or bf16"
    );
    emit_single_kernel_with_opts(
        out,
        kid,
        name,
        AsmGemmShape::Tile256x256,
        dtype,
        false,
        InterleaveOpt::None,
        true,
    );
}

/// Emits a Family H Persistent Stream-K `256×256` NN `f16`/`bf16` CDNA3 kernel (`w_launch <= cu`).
pub(crate) fn emit_cdna3_persist_sk_256x256_nn_kernel(
    out: &mut String,
    kid: usize,
    name: &str,
    dtype: AsmGemmDtype,
) {
    assert!(
        matches!(dtype, AsmGemmDtype::F16 | AsmGemmDtype::Bf16),
        "persistent SK 256x256 NN kernel requires f16 or bf16"
    );
    emit_single_kernel_with_opts(
        out,
        kid,
        name,
        AsmGemmShape::Tile256x256,
        dtype,
        true,
        InterleaveOpt::NnTransposePair2,
        true,
    );
}

/// Emits a Family H Persistent Stream-K `256×256` FP8 TN CDNA3 kernel with 3-inst interleaved SWAR.
pub(crate) fn emit_cdna3_persist_sk_256x256_fp8_kernel(
    out: &mut String,
    kid: usize,
    name: &str,
    dtype: AsmGemmDtype,
) {
    assert!(dtype.is_fp8(), "persistent SK 256x256 FP8 kernel requires FP8 dtype");
    emit_single_kernel_with_opts(
        out,
        kid,
        name,
        AsmGemmShape::Tile256x256,
        dtype,
        false,
        InterleaveOpt::Fp8Swar3,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_single_kernel_with_opts(
    out: &mut String,
    kid: usize,
    name: &str,
    shape: AsmGemmShape,
    dtype: AsmGemmDtype,
    is_nn: bool,
    interleave_opt: InterleaveOpt,
    persist_sk: bool,
) {
    let lpfx = format!(".Lk{kid}");
    let bm = shape.bm();
    let bn = shape.bn();
    let bk_bytes = shape.bk_bytes();
    let bk_shift = bk_bytes.trailing_zeros();
    let bk_elems = shape.bk_elems(dtype);
    let bk_elems_shift = bk_elems.trailing_zeros();
    let bm_shift = bm.trailing_zeros();
    let threads = shape.threads();
    let chunks_per_row = bk_bytes / 16;
    let chunks_shift = chunks_per_row.trailing_zeros();
    let step_rows = threads / chunks_per_row;
    let a_chunks = bm / step_rows;
    let b_chunks = bn.div_ceil(step_rows);
    let total_gld = a_chunks + b_chunks;
    let b_tail_rows = bn % step_rows;
    let m_sub = shape.m_subtiles();
    let n_sub = shape.n_subtiles();
    let k_pairs = shape.k_pairs();
    let wave_m_mask = shape.wave_m() - 1;
    let wave_m_shift = shape.wave_m().trailing_zeros();
    let acc_per_slot = shape.acc_per_slot();
    let acc_regs = shape.acc_regs();
    let nn_interleaved = interleave_opt == InterleaveOpt::NnTransposePair2;
    let interleave_fp8_swar = interleave_opt == InterleaveOpt::Fp8Swar3;
    let accum_off = if nn_interleaved {
        assert_eq!(shape, AsmGemmShape::Tile256x256);
        124
    } else {
        shape.accum_offset_for(is_nn)
    };
    let total_vregs = accum_off + acc_regs;
    let sb_off = bm * bk_bytes;
    let is_32 = shape.is_32x32();

    assert!(a_chunks <= 4 && b_chunks <= 4 && k_pairs <= 4);
    assert!(!is_nn || (!dtype.is_fp8() && (a_chunks == 4 || a_chunks == 2)));
    let gld_a_voff_base = 2u32;
    let gld_b_voff_base = gld_a_voff_base + a_chunks;
    let rd_lds_a_base = gld_b_voff_base + b_chunks;
    let rd_lds_b_base = rd_lds_a_base + k_pairs;
    let swar_vt0 = rd_lds_b_base + k_pairs;
    let swar_vt1 = swar_vt0 + 1;
    let ds_a_base = swar_vt0;
    let ds_a_kxor = swar_vt0 + 1;

    let gld0_base = (if is_nn { ds_a_kxor + 1 } else { swar_vt0 + 1 }).next_multiple_of(4);
    if interleave_fp8_swar {
        assert!(swar_vt1 < gld0_base, "{name}: swar_vt1={swar_vt1} overlaps gld0_base={gld0_base}");
    }
    let gld_slot_regs = total_gld * 4;
    let op_base = gld0_base + shape.gld_slots() * gld_slot_regs;
    let pair_a_regs = m_sub * 4;
    let pair_b_regs = n_sub * 4;
    let pair_stride = pair_a_regs + pair_b_regs;
    let nn_buf = op_base + 2 * pair_stride;
    let nn_addr = nn_buf + 16;
    if nn_interleaved {
        assert_eq!(nn_buf, 100);
        assert!(nn_addr + 8 <= accum_off);
    } else {
        assert!(op_base + 2 * pair_stride <= accum_off);
    }
    assert!(accum_off.is_multiple_of(4) && accum_off >= 64 && total_vregs <= 256);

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
    if !persist_sk {
        for a in 0..acc_regs {
            let _ = writeln!(out, "  v_accvgpr_write_b32 a{a}, 0");
        }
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

    if persist_sk {
        assert_eq!(shape, AsmGemmShape::Tile256x256);
        let a_srd_dim = if is_nn { "s30" } else { "s28" };
        let _ = write!(
            out,
            "  s_cmp_lg_u32 s4, 0\n\
             \x20 s_cbranch_scc1 {lpfx}_exit\n\
             \x20 s_add_u32 s96, s28, {}\n\
             \x20 s_lshr_b32 s96, s96, {bm_shift}\n\
             \x20 s_add_u32 s97, s29, {}\n\
             \x20 s_lshr_b32 s97, s97, {bm_shift}\n\
             \x20 s_mul_i32 s40, s96, s97\n\
             \x20 s_add_u32 s88, s30, {}\n\
             \x20 s_lshr_b32 s88, s88, {bk_elems_shift}\n\
             \x20 s_cmp_eq_u32 s88, 0\n\
             \x20 s_cbranch_scc1 {lpfx}_exit\n\
             \x20 s_mul_i32 s70, s40, s88\n\
             \x20 s_max_u32 s43, s36, 1\n\
             \x20 s_min_u32 s43, s43, s70\n\
             \x20 s_cmp_ge_u32 s2, s43\n\
             \x20 s_cbranch_scc1 {lpfx}_exit\n\
             \x20 s_mov_b32 s98, s2\n\
             \x20 s_cmp_lt_u32 s43, 64\n\
             \x20 s_cbranch_scc1 {lpfx}_no_xcd_wg\n\
             \x20 s_and_b32 s72, s2, 7\n\
             \x20 s_lshr_b32 s73, s2, 3\n\
             \x20 s_lshr_b32 s74, s43, 3\n\
             \x20 s_and_b32 s75, s43, 7\n\
             \x20 s_min_u32 s76, s72, s75\n\
             \x20 s_mul_i32 s77, s72, s74\n\
             \x20 s_add_u32 s77, s77, s76\n\
             \x20 s_add_u32 s98, s77, s73\n\
             {lpfx}_no_xcd_wg:\n\
             \x20 v_mov_b32_e32 v14, s70\n\
             \x20 v_mov_b32_e32 v15, s43\n",
            bm - 1,
            bn - 1,
            bk_elems - 1,
        );
        emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
        let _ = write!(
            out,
            "  v_readfirstlane_b32 s89, v16\n\
             \x20 v_readfirstlane_b32 s90, v17\n\
             \x20 s_add_u32 s71, s89, 1\n\
             \x20 s_mul_i32 s91, s90, s71\n\
             \x20 s_min_u32 s72, s98, s90\n\
             \x20 s_mul_i32 s92, s98, s89\n\
             \x20 s_add_u32 s92, s92, s72\n\
             \x20 s_add_u32 s73, s98, 1\n\
             \x20 s_min_u32 s74, s73, s90\n\
             \x20 s_mul_i32 s93, s73, s89\n\
             \x20 s_add_u32 s93, s93, s74\n\
             \x20 s_mov_b32 s36, 1\n\
             \x20 s_mov_b32 s44, 0\n\
             \x20 s_and_b32 s60, s16, -1\n\
             \x20 s_and_b32 s61, s17, 0xffff\n\
             \x20 s_mul_i32 s62, {a_srd_dim}, s31\n\
             \x20 s_mov_b32 s63, 0x20000\n\
             \x20 s_and_b32 s64, s18, -1\n\
             \x20 s_and_b32 s65, s19, 0xffff\n\
             \x20 s_mul_i32 s66, s29, s32\n\
             \x20 s_mov_b32 s67, 0x20000\n\
             \x20 s_mov_b32 s52, 0xffff0000\n\
             \x20 s_mov_b32 s53, 0x7f7f7f7f\n\
             \x20 s_mov_b32 s58, 0x7fc00000\n"
        );
        if is_nn {
            let _ = write!(
                out,
                "  s_lshl_b32 s59, s31, {bk_elems_shift}\n\
                 \x20 s_mov_b32 s86, 0x05040100\n\
                 \x20 s_mov_b32 s87, 0x07060302\n"
            );
        }
        let _ = write!(
            out,
            "{lpfx}_tile_hdr:\n\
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
             \x20 s_lshl_b32 s72, s96, 3\n\
             \x20 v_mov_b32_e32 v14, s95\n\
             \x20 v_mov_b32_e32 v15, s72\n"
        );
        emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
        out.push_str(
            "  v_readfirstlane_b32 s73, v16\n\
             \x20 v_readfirstlane_b32 s74, v17\n\
             \x20 s_lshl_b32 s75, s73, 3\n\
             \x20 s_sub_u32 s76, s97, s75\n\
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
             \x20 s_lshl_b32 s55, s38, {bk_shift}\n\
             \x20 s_sub_u32 s56, s39, s38\n"
        );
        if is_nn {
            let _ = write!(
                out,
                "  s_lshl_b32 s79, s38, {bk_elems_shift}\n\
                 \x20 s_mul_i32 s54, s79, s31\n"
            );
        }
        for a in 0..acc_regs {
            let _ = writeln!(out, "  v_accvgpr_write_b32 a{a}, 0");
        }
    } else {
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
            bm - 1,
        );
        if bn.is_power_of_two() {
            let bn_shift = bn.trailing_zeros();
            let _ = write!(
                out,
                "  s_add_u32 s69, s29, {}\n\
                 \x20 s_lshr_b32 s69, s69, {bn_shift}\n",
                bn - 1,
            );
        } else {
            let _ = write!(
                out,
                "  s_add_u32 s69, s29, {}\n\
                 \x20 s_mov_b32 s79, {bn}\n\
                 \x20 v_mov_b32_e32 v14, s69\n\
                 \x20 v_mov_b32_e32 v15, s79\n",
                bn - 1,
            );
            emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
            out.push_str("  v_readfirstlane_b32 s69, v16\n  s_nop 1\n");
        }
        out.push_str(&format!(
            "  s_mul_i32 s70, s68, s69\n\
             \x20 s_cmp_ge_u32 s2, s70\n\
             \x20 s_cbranch_scc1 {lpfx}_exit\n"
        ));
        // XCD remap on all multi-wave/cube grids (`n_tiles >= 64`) keeps adjacent tiles on the same
        // XCD so all 8 XCD L2 caches hit instead of thrashing cross-XCD.
        let _ = write!(
            out,
            "  s_mov_b32 s71, s2\n\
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
             {lpfx}_no_xcd:\n"
        );
        out.push_str(
            "  s_lshl_b32 s72, s68, 3\n\
             \x20 v_mov_b32_e32 v14, s71\n\
             \x20 v_mov_b32_e32 v15, s72\n",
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
             \x20 s_mul_i32 s46, s78, {bn}\n"
        );

        let _ = write!(
            out,
            "  s_add_u32 s71, s30, {}\n\
             \x20 s_lshr_b32 s71, s71, {bk_elems_shift}\n\
             \x20 s_cmp_eq_u32 s71, 0\n\
             \x20 s_cbranch_scc1 {lpfx}_exit\n\
             \x20 s_mov_b32 s44, 0\n\
             \x20 s_mov_b32 s55, 0\n\
             \x20 s_mov_b32 s56, s71\n",
            bk_elems - 1,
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
             \x20 s_mov_b32 s53, 0x7f7f7f7f\n\
             \x20 s_mov_b32 s58, 0x7fc00000\n"
        );
    }

    let t0 = gld0_base;
    let t1 = gld0_base + 1;
    let t2 = gld0_base + 2;
    let t3 = gld0_base + 3;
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
    let t4 = gld0_base + 4;
    let t5 = gld0_base + 5;
    let t6 = gld0_base + 6;
    if is_nn {
        // Native NN (`ta=0`): A is M-contiguous `[K, M]` with stride `lda_bytes` (`s31`).
        // Lane mapping groups 8 consecutive `m_grp_lo` x `k_grp_lo` so global loads are
        // 128B cache-line coalesced along M AND `ds_write_b64`/`ds_write_b32` with XOR
        // swizzle `chunk16 ^ (m_row & 7) ^ ((m_row >> 3) & 7)` is 0-way bank-conflict free.
        let k_lo_bits = if a_chunks == 4 { 1u32 } else { 2u32 };
        let k_lo_mask = (1u32 << k_lo_bits) - 1;
        let m_hi_shift = 3 + k_lo_bits;
        let m_hi_count = bm / 64;
        let m_hi_bits = m_hi_count.trailing_zeros();
        let m_hi_mask = m_hi_count - 1;
        let k_hi_shift = m_hi_shift + m_hi_bits;
        let sub_shift = if a_chunks == 4 { 3u32 } else { 2u32 };
        let k_shift = a_chunks.trailing_zeros();
        // `t2` = m_grp_lo, `t3` = k_grp_lo, `t4` = m_grp, `t5` = k_grp_hi, `t6` = k_grp.
        let _ = write!(
            out,
            "  v_and_b32_e32 v{t2}, 7, v0\n\
             \x20 v_lshrrev_b32_e32 v{t3}, 3, v0\n\
             \x20 v_and_b32_e32 v{t3}, {k_lo_mask}, v{t3}\n"
        );
        if m_hi_bits > 0 {
            let _ = write!(
                out,
                "  v_lshrrev_b32_e32 v{t4}, {m_hi_shift}, v0\n\
                 \x20 v_and_b32_e32 v{t4}, {m_hi_mask}, v{t4}\n\
                 \x20 v_lshlrev_b32_e32 v{t4}, 3, v{t4}\n\
                 \x20 v_or_b32_e32 v{t4}, v{t4}, v{t2}\n"
            );
        } else {
            let _ = writeln!(out, "  v_mov_b32_e32 v{t4}, v{t2}");
        }
        let _ = write!(
            out,
            "  v_lshrrev_b32_e32 v{t5}, {k_hi_shift}, v0\n\
             \x20 v_lshlrev_b32_e32 v{t6}, {k_lo_bits}, v{t5}\n\
             \x20 v_or_b32_e32 v{t6}, v{t6}, v{t3}\n\
             \x20 v_lshlrev_b32_e32 v{t6}, {k_shift}, v{t6}\n\
             \x20 v_xor_b32_e32 v{ds_a_kxor}, v{t5}, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t5}, {}, v{t4}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, {sub_shift}, v{t3}\n\
             \x20 v_or_b32_e32 v{ds_a_base}, v{t5}, v{t3}\n\
             \x20 v_lshlrev_b32_e32 v{t4}, 3, v{t4}\n\
             \x20 v_add_u32_e32 v{t4}, s45, v{t4}\n\
             \x20 v_cmp_lt_u32_e64 s[50:51], v{t4}, s28\n\
             \x20 v_lshlrev_b32_e32 v{t4}, 1, v{t4}\n\
             \x20 v_mul_lo_u32 v{t5}, v{t6}, s31\n\
             \x20 v_add_u32_e32 v{t5}, v{t5}, v{t4}\n\
             \x20 v_mov_b32_e32 v{t6}, s62\n",
            bk_shift + 3,
        );
        if nn_interleaved {
            for r in 0..8u32 {
                let va = nn_addr + r;
                let _ = write!(
                    out,
                    "  v_xor_b32_e32 v{va}, {r}, v{ds_a_kxor}\n\
                     \x20 v_lshlrev_b32_e32 v{va}, 4, v{va}\n\
                     \x20 v_or_b32_e32 v{va}, v{ds_a_base}, v{va}\n"
                );
            }
        }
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
                "  v_cmp_lt_u32_e64 s[50:51], v{t0}, {b_tail_rows}\n\
                 \x20 v_mov_b32_e32 v{t3}, s66\n\
                 \x20 v_cndmask_b32_e64 v{}, v{t3}, v{}, s[50:51]\n",
                gld_b_voff_base + c,
                gld_b_voff_base + c
            );
        }
    }

    // LDS read coordinates for 16x16 (`l16, lg`) or 32x32 (`l32, lg`)
    let wtm = shape.wave_tile_m();
    let wtn = shape.wave_tile_n();
    let lane_mask = if is_32 { 31 } else { 15 };
    let lane_shift = if is_32 { 5 } else { 4 };
    let pair_mul = if is_32 { 2 } else { 4 };
    let _ = write!(
        out,
        "  v_lshrrev_b32_e32 v{t4}, 6, v0\n\
         \x20 v_and_b32_e32 v{t5}, 63, v0\n\
         \x20 v_and_b32_e32 v{t6}, {lane_mask}, v{t5}\n\
         \x20 v_lshrrev_b32_e32 v{t5}, {lane_shift}, v{t5}\n\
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
        let _ = write!(
            out,
            "  v_lshrrev_b32_e32 v{t4}, 3, v{t0}\n\
             \x20 v_and_b32_e32 v{t4}, 7, v{t4}\n"
        );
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
    let swz_a = if is_nn { t4 } else { t2 };
    for pair in 0..k_pairs {
        let p_off = pair * pair_mul;
        if is_nn {
            let _ = write!(
                out,
                "  v_add_u32_e32 v{t3}, {p_off}, v{t5}\n\
                 \x20 v_xor_b32_e32 v{t6}, v{t3}, v{swz_a}\n\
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
    let gld_slot_ops = |gslot: u32| -> Vec<String> {
        let base = gld0_base + gslot * gld_slot_regs;
        let mut ops = Vec::with_capacity(total_gld as usize);
        for c in 0..a_chunks {
            let vdst = base + c * 4;
            ops.push(format!(
                "  buffer_load_dwordx4 v[{vdst}:{}], v{}, s[60:63], {a_soff} offen\n",
                vdst + 3,
                gld_a_voff_base + c
            ));
        }
        for c in 0..b_chunks {
            let vdst = base + a_chunks * 4 + c * 4;
            ops.push(format!(
                "  buffer_load_dwordx4 v[{vdst}:{}], v{}, s[64:67], s55 offen\n",
                vdst + 3,
                gld_b_voff_base + c
            ));
        }
        ops
    };

    let dsw_slot_ops = |gslot: u32, lds_base: u32, do_san: bool| -> Vec<String> {
        let base = gld0_base + gslot * gld_slot_regs;
        let mut ops = Vec::with_capacity(total_gld as usize);
        if is_nn {
            // Emit B `ds_write_b128` first (no transpose dependency), then A's
            // in-register `v_perm_b32` + XOR-swizzled `ds_write_b64`/`ds_write_b32`
            // using the dead pair-0 operand registers (`op_base + 0..5`).
            for c in 0..b_chunks {
                let vsrc = base + a_chunks * 4 + c * 4;
                let off = lds_base + sb_off + c * step_rows * bk_bytes;
                ops.push(format!(
                    "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}\n",
                    vsrc + 3
                ));
            }
            let pt0 = op_base;
            let pt1 = op_base + 1;
            let pt2 = op_base + 2;
            let pt3 = op_base + 3;
            let paddr = op_base + 4;
            let ptmp = op_base + 5;
            if a_chunks == 4 {
                for p in 0..4u32 {
                    let g0 = base + p;
                    let g1 = base + 4 + p;
                    let g2 = base + 8 + p;
                    let g3 = base + 12 + p;
                    let r0 = p * 2;
                    let r1 = r0 + 1;
                    let off0 = lds_base + r0 * bk_bytes;
                    let off1 = lds_base + r1 * bk_bytes;
                    let mut blk = String::new();
                    let _ = write!(
                        blk,
                        "  v_perm_b32 v{pt0}, v{g1}, v{g0}, s86\n\
                         \x20 v_perm_b32 v{pt1}, v{g3}, v{g2}, s86\n\
                         \x20 v_perm_b32 v{pt2}, v{g1}, v{g0}, s87\n\
                         \x20 v_perm_b32 v{pt3}, v{g3}, v{g2}, s87\n\
                         \x20 v_xor_b32_e32 v{ptmp}, {r0}, v{ds_a_kxor}\n\
                         \x20 v_lshlrev_b32_e32 v{ptmp}, 4, v{ptmp}\n\
                         \x20 v_or_b32_e32 v{paddr}, v{ds_a_base}, v{ptmp}\n\
                         \x20 ds_write_b64 v{paddr}, v[{pt0}:{pt1}] offset:{off0}\n\
                         \x20 v_xor_b32_e32 v{ptmp}, {r1}, v{ds_a_kxor}\n\
                         \x20 v_lshlrev_b32_e32 v{ptmp}, 4, v{ptmp}\n\
                         \x20 v_or_b32_e32 v{paddr}, v{ds_a_base}, v{ptmp}\n\
                         \x20 ds_write_b64 v{paddr}, v[{pt2}:{pt3}] offset:{off1}\n"
                    );
                    ops.push(blk);
                }
            } else {
                for p in 0..4u32 {
                    let g0 = base + p;
                    let g1 = base + 4 + p;
                    let r0 = p * 2;
                    let r1 = r0 + 1;
                    let off0 = lds_base + r0 * bk_bytes;
                    let off1 = lds_base + r1 * bk_bytes;
                    let mut blk = String::new();
                    let _ = write!(
                        blk,
                        "  v_perm_b32 v{pt0}, v{g1}, v{g0}, s86\n\
                         \x20 v_perm_b32 v{pt1}, v{g1}, v{g0}, s87\n\
                         \x20 v_xor_b32_e32 v{ptmp}, {r0}, v{ds_a_kxor}\n\
                         \x20 v_lshlrev_b32_e32 v{ptmp}, 4, v{ptmp}\n\
                         \x20 v_or_b32_e32 v{paddr}, v{ds_a_base}, v{ptmp}\n\
                         \x20 ds_write_b32 v{paddr}, v{pt0} offset:{off0}\n\
                         \x20 v_xor_b32_e32 v{ptmp}, {r1}, v{ds_a_kxor}\n\
                         \x20 v_lshlrev_b32_e32 v{ptmp}, 4, v{ptmp}\n\
                         \x20 v_or_b32_e32 v{paddr}, v{ds_a_base}, v{ptmp}\n\
                         \x20 ds_write_b32 v{paddr}, v{pt1} offset:{off1}\n"
                    );
                    ops.push(blk);
                }
            }
            return ops;
        }
        for c in 0..a_chunks {
            let vsrc = base + c * 4;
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
            let vsrc = base + a_chunks * 4 + c * 4;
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

    let dsr_stage_ops = |pair: u32, reg_slot: u32, lds_base: u32| -> Vec<String> {
        let p_reg = op_base + reg_slot * pair_stride;
        let sub_stride = shape.mfma_mn() * bk_bytes;
        let mut ops = Vec::with_capacity((m_sub + n_sub) as usize);
        for mi in 0..m_sub {
            let vdst = p_reg + mi * 4;
            let off = lds_base + mi * sub_stride;
            if is_nn && mi > 0 {
                // `m_row` advances by `mi * mfma_mn`; update the `(m_row >> 3) & 7` XOR chunk16 swizzle.
                let xor_mask = (mi * (shape.mfma_mn() / 8)) << 4;
                ops.push(format!(
                    "  v_xor_b32_e32 v{vdst}, {xor_mask}, v{}\n  ds_read_b128 v[{vdst}:{}], v{vdst} offset:{off}\n",
                    rd_lds_a_base + pair,
                    vdst + 3,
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

    let mfma_mnem = if is_32 {
        dtype.mfma_32x32_mnemonic()
    } else {
        dtype.mfma_16x16_mnemonic()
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
                let acc_lo = slot * acc_per_slot;
                let acc_hi = acc_lo + acc_per_slot - 1;
                ops.push(format!(
                    "  {mfma_mnem} a[{acc_lo}:{acc_hi}], v[{va}:{}], v[{vb}:{}], a[{acc_lo}:{acc_hi}]\n",
                    va + 1,
                    vb + 1
                ));
            }
        }
        ops
    };

    // Single-buffered LDS `SIA3` K-loop pipeline:
    // * `k_pairs == 2`: M8.7 `PGR2 + SIA3` (`K+1` prefetch in prologue, `mf1` interleaves `r0[i], g2[i]`).
    // * `k_pairs == 4`: Pair-0 `gld` pipeline (`gld` in `pair 0` alongside `dsr(1,1)` -> `mf1` only `dsr(0,0)`).
    let emit_pipeline = |out: &mut String, tag: &str, do_san: bool| {
        for op in gld_slot_ops(0) {
            out.push_str(&op);
        }
        let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
        if is_nn {
            out.push_str("  s_add_u32 s54, s54, s59\n");
        }
        out.push_str("  s_waitcnt vmcnt(0)\n");
        if do_san {
            for r in 0..gld_slot_regs {
                if interleave_fp8_swar {
                    emit_fp8_swar_reg_3inst(out, gld0_base + r, swar_vt0, swar_vt1);
                } else {
                    emit_fp8_swar_reg(out, gld0_base + r, swar_vt0);
                }
            }
        }
        if nn_interleaved {
            for c in 0..b_chunks {
                let vsrc = gld0_base + a_chunks * 4 + c * 4;
                let off = sb_off + c * step_rows * bk_bytes;
                let _ = writeln!(out, "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}", vsrc + 3);
            }
            for p in 0..4u32 {
                let g0 = gld0_base + p;
                let g1 = gld0_base + 4 + p;
                let g2 = gld0_base + 8 + p;
                let g3 = gld0_base + 12 + p;
                let d0 = nn_buf + p * 4;
                let r0 = p * 2;
                let r1 = r0 + 1;
                let _ = write!(
                    out,
                    "  v_perm_b32 v{d0}, v{g1}, v{g0}, s86\n\
                     \x20 v_perm_b32 v{}, v{g3}, v{g2}, s86\n\
                     \x20 v_perm_b32 v{}, v{g1}, v{g0}, s87\n\
                     \x20 v_perm_b32 v{}, v{g3}, v{g2}, s87\n\
                     \x20 ds_write_b64 v{}, v[{d0}:{}] offset:{}\n\
                     \x20 ds_write_b64 v{}, v[{}:{}] offset:{}\n",
                    d0 + 1,
                    d0 + 2,
                    d0 + 3,
                    nn_addr + r0,
                    d0 + 1,
                    r0 * bk_bytes,
                    nn_addr + r1,
                    d0 + 2,
                    d0 + 3,
                    r1 * bk_bytes,
                );
            }
        } else {
            for op in dsw_slot_ops(0, 0, false) {
                out.push_str(&op);
            }
        }
        out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n");
        for op in dsr_stage_ops(0, 0, 0) {
            out.push_str(&op);
        }
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_{tag}_drain\n"
        );

        let emit_dsw_and_mf1 = |out: &mut String, last_cur: u32, tail_ops: &[String]| {
            if nn_interleaved && k_pairs == 4 && a_chunks == 4 && b_chunks == 4 {
                out.push_str(
                    "  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_waitcnt vmcnt(0)\n  s_setprio 1\n",
                );
                let mf0 = mfma_half_ops(last_cur, 0);
                let mut dsw = Vec::with_capacity((b_chunks + 8) as usize);
                for c in 0..b_chunks {
                    let vsrc = gld0_base + a_chunks * 4 + c * 4;
                    let off = sb_off + c * step_rows * bk_bytes;
                    dsw.push(format!(
                        "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}\n",
                        vsrc + 3
                    ));
                }
                for p in 0..4u32 {
                    let d0 = nn_buf + p * 4;
                    let r0 = p * 2;
                    let r1 = r0 + 1;
                    dsw.push(format!(
                        "  ds_write_b64 v{}, v[{d0}:{}] offset:{}\n",
                        nn_addr + r0,
                        d0 + 1,
                        r0 * bk_bytes
                    ));
                    dsw.push(format!(
                        "  ds_write_b64 v{}, v[{}:{}] offset:{}\n",
                        nn_addr + r1,
                        d0 + 2,
                        d0 + 3,
                        r1 * bk_bytes
                    ));
                }
                interleave_ops(out, &mf0, &dsw);
                out.push_str("  s_setprio 0\n  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_setprio 1\n");
                let mf1 = mfma_half_ops(last_cur, 1);
                interleave_ops(out, &mf1, tail_ops);
                out.push_str("  s_setprio 0\n");
                return;
            }
            if interleave_fp8_swar && do_san && a_chunks == 4 && b_chunks == 4 {
                out.push_str(
                    "  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_waitcnt vmcnt(0)\n  s_setprio 1\n",
                );
                let mf0 = mfma_half_ops(last_cur, 0);
                // First 4 ops: raw A ds_write_b128 (already sanitized in pair 0/2).
                // Next 4 ops: 3-inst sanitize B chunk + ds_write_b128 interleaved with mf0.
                let mut dsw = dsw_slot_ops(0, 0, false).into_iter().take(a_chunks as usize).collect::<Vec<_>>();
                for c in 0..b_chunks {
                    let vsrc = gld0_base + a_chunks * 4 + c * 4;
                    let off = sb_off + c * step_rows * bk_bytes;
                    let mut blk = String::new();
                    for r in 0..4u32 {
                        emit_fp8_swar_reg_3inst(&mut blk, vsrc + r, swar_vt0, swar_vt1);
                    }
                    let _ = writeln!(blk, "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}", vsrc + 3);
                    dsw.push(blk);
                }
                interleave_ops(out, &mf0, &dsw);
                out.push_str("  s_setprio 0\n  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_setprio 1\n");
                let mf1 = mfma_half_ops(last_cur, 1);
                interleave_ops(out, &mf1, tail_ops);
                out.push_str("  s_setprio 0\n");
                return;
            }
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_waitcnt vmcnt(0)\n");
            if do_san {
                for r in 0..gld_slot_regs {
                    emit_fp8_swar_reg(out, gld0_base + r, swar_vt0);
                }
            }
            out.push_str("  s_setprio 1\n");
            let mf0 = mfma_half_ops(last_cur, 0);
            let dsw = dsw_slot_ops(0, 0, false);
            interleave_ops(out, &mf0, &dsw);
            out.push_str("  s_setprio 0\n  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_setprio 1\n");
            let mf1 = mfma_half_ops(last_cur, 1);
            interleave_ops(out, &mf1, tail_ops);
            out.push_str("  s_setprio 0\n");
        };

        if k_pairs == 4 {
            let _ = writeln!(out, "{lpfx}_{tag}_loop:");
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mut mf_p0 = mfma_half_ops(0, 0);
            mf_p0.extend(mfma_half_ops(0, 1));
            let r1 = dsr_stage_ops(1, 1, 0);
            let g2 = gld_slot_ops(0);
            // Front-load long-latency global loads ahead of LDS reads.
            let mut comb_p0 = Vec::with_capacity(g2.len() + r1.len());
            comb_p0.extend(g2);
            comb_p0.extend(r1);
            interleave_ops(out, &mf_p0, &comb_p0);
            out.push_str("  s_setprio 0\n");
            let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
            if is_nn {
                out.push_str("  s_add_u32 s54, s54, s59\n");
            }

            for pair in 1..(k_pairs - 1) {
                let cur = pair & 1;
                let nxt = cur ^ 1;
                if nn_interleaved && pair == k_pairs - 2 && a_chunks == 4 && b_chunks == 4 {
                    // Transpose all 4 A chunks into v[nn_buf..nn_buf+16] inside pair 2 MFMAs.
                    out.push_str("  s_waitcnt vmcnt(4) lgkmcnt(0)\n  s_setprio 1\n");
                    let mut mf = mfma_half_ops(cur, 0);
                    mf.extend(mfma_half_ops(cur, 1));
                    let mut comb = dsr_stage_ops(pair + 1, nxt, 0);
                    for p in 0..4u32 {
                        let g0 = gld0_base + p;
                        let g1 = gld0_base + 4 + p;
                        let g2 = gld0_base + 8 + p;
                        let g3 = gld0_base + 12 + p;
                        let d0 = nn_buf + p * 4;
                        comb.push(format!(
                            "  v_perm_b32 v{d0}, v{g1}, v{g0}, s86\n\
                             \x20 v_perm_b32 v{}, v{g3}, v{g2}, s86\n\
                             \x20 v_perm_b32 v{}, v{g1}, v{g0}, s87\n\
                             \x20 v_perm_b32 v{}, v{g3}, v{g2}, s87\n",
                            d0 + 1,
                            d0 + 2,
                            d0 + 3
                        ));
                    }
                    interleave_ops(out, &mf, &comb);
                    out.push_str("  s_setprio 0\n");
                } else if interleave_fp8_swar && do_san && pair == k_pairs - 2 && a_chunks == 4 && b_chunks == 4 {
                    // First 4 buffer_load_dwordx4 instructions (A chunks) have returned once vmcnt(4) clears.
                    out.push_str("  s_waitcnt vmcnt(4) lgkmcnt(0)\n  s_setprio 1\n");
                    let mut mf = mfma_half_ops(cur, 0);
                    mf.extend(mfma_half_ops(cur, 1));
                    let mut comb = dsr_stage_ops(pair + 1, nxt, 0);
                    for r in (0..(a_chunks * 4)).step_by(2) {
                        let mut blk = String::new();
                        emit_fp8_swar_reg_3inst(&mut blk, gld0_base + r, swar_vt0, swar_vt1);
                        emit_fp8_swar_reg_3inst(&mut blk, gld0_base + r + 1, swar_vt0, swar_vt1);
                        comb.push(blk);
                    }
                    interleave_ops(out, &mf, &comb);
                    out.push_str("  s_setprio 0\n");
                } else {
                    out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
                    let mut mf = mfma_half_ops(cur, 0);
                    mf.extend(mfma_half_ops(cur, 1));
                    let rds = dsr_stage_ops(pair + 1, nxt, 0);
                    interleave_ops(out, &mf, &rds);
                    out.push_str("  s_setprio 0\n");
                }
            }
            let last_cur = (k_pairs - 1) & 1;
            let r0 = dsr_stage_ops(0, 0, 0);
            emit_dsw_and_mf1(out, last_cur, &r0);
            let _ = write!(
                out,
                "  s_sub_u32 s56, s56, 1\n\
                 \x20 s_cmp_gt_u32 s56, 1\n\
                 \x20 s_cbranch_scc1 {lpfx}_{tag}_loop\n"
            );
        } else {
            for op in gld_slot_ops(0) {
                out.push_str(&op);
            }
            let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
            if is_nn {
                out.push_str("  s_add_u32 s54, s54, s59\n");
            }
            let _ = write!(
                out,
                "  s_sub_u32 s56, s56, 1\n\
                 \x20 s_cmp_eq_u32 s56, 1\n\
                 \x20 s_cbranch_scc1 {lpfx}_{tag}_penult\n\
                 \x20 s_sub_u32 s56, s56, 1\n"
            );

            let emit_body_tail = |out: &mut String, do_gld: bool| {
                for pair in 0..(k_pairs - 1) {
                    let cur = pair & 1;
                    let nxt = cur ^ 1;
                    if interleave_fp8_swar && do_san && pair == 0 && a_chunks == 4 && b_chunks == 4 {
                        // k_pairs == 2 (256x224 FP8): 8 loads in flight (4 A then 4 B).
                        // Sanitize all 16 A regs across pair 0's 56 MFMAs once vmcnt(4) clears.
                        out.push_str("  s_waitcnt vmcnt(4) lgkmcnt(0)\n  s_setprio 1\n");
                        let mut mf = mfma_half_ops(cur, 0);
                        mf.extend(mfma_half_ops(cur, 1));
                        let mut comb = dsr_stage_ops(pair + 1, nxt, 0);
                        for r in 0..(a_chunks * 4) {
                            let mut blk = String::new();
                            emit_fp8_swar_reg_3inst(&mut blk, gld0_base + r, swar_vt0, swar_vt1);
                            comb.push(blk);
                        }
                        interleave_ops(out, &mf, &comb);
                        out.push_str("  s_setprio 0\n");
                    } else {
                        out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
                        let mut mf = mfma_half_ops(cur, 0);
                        mf.extend(mfma_half_ops(cur, 1));
                        let rds = dsr_stage_ops(pair + 1, nxt, 0);
                        interleave_ops(out, &mf, &rds);
                        out.push_str("  s_setprio 0\n");
                    }
                }
                let last_cur = (k_pairs - 1) & 1;
                let r0 = dsr_stage_ops(0, 0, 0);
                let g2 = if do_gld { gld_slot_ops(0) } else { Vec::new() };
                // Front-load global loads ahead of `r0` LDS reads in `mf1`.
                let mut comb = Vec::with_capacity(g2.len() + r0.len());
                comb.extend(g2);
                comb.extend(r0);
                emit_dsw_and_mf1(out, last_cur, &comb);
            };

            let _ = writeln!(out, "{lpfx}_{tag}_loop:");
            emit_body_tail(out, true);
            let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
            if is_nn {
                out.push_str("  s_add_u32 s54, s54, s59\n");
            }
            let _ = write!(
                out,
                "  s_sub_u32 s56, s56, 1\n\
                 \x20 s_cmp_gt_u32 s56, 0\n\
                 \x20 s_cbranch_scc1 {lpfx}_{tag}_loop\n"
            );

            let _ = writeln!(out, "{lpfx}_{tag}_penult:");
            emit_body_tail(out, false);
        }

        let _ = writeln!(out, "{lpfx}_{tag}_drain:");
        for pair in 0..k_pairs {
            let cur = pair & 1;
            let nxt = cur ^ 1;
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mut mf = mfma_half_ops(cur, 0);
            mf.extend(mfma_half_ops(cur, 1));
            if pair + 1 < k_pairs {
                let rds = dsr_stage_ops(pair + 1, nxt, 0);
                interleave_ops(out, &mf, &rds);
            } else {
                interleave_ops(out, &mf, &[]);
            }
            out.push_str("  s_setprio 0\n");
        }
        let _ = writeln!(out, "  s_branch {lpfx}_epi");
    };

    if dtype.is_fp8() {
        let _ = write!(
            out,
            "  s_bitcmp1_b32 s37, 8\n\
             \x20 s_cbranch_scc1 {lpfx}_go_fast\n"
        );
        emit_pipeline(out, "san", true);
        let _ = writeln!(out, "{lpfx}_go_fast:");
        emit_pipeline(out, "fast", false);
    } else {
        emit_pipeline(out, "main", false);
    }

    // ==================== EPILOGUE & SINGLE-PASS SPLIT-K REDUCTION ====================
    let _ = writeln!(out, "{lpfx}_epi:");
    let lane_mask = if is_32 { 31 } else { 15 };
    let lane_shift = if is_32 { 5 } else { 4 };
    out.push_str(&format!(
        "  v_lshrrev_b32_e32 v1, 6, v0\n\
         \x20 v_and_b32_e32 v2, 63, v0\n\
         \x20 v_and_b32_e32 v3, {lane_mask}, v2\n\
         \x20 v_lshrrev_b32_e32 v4, {lane_shift}, v2\n"
    ));

    // Each WG has `m_sub * n_sub * (acc_per_slot / 4)` 16B output chunks per lane (`32` for 256x256).
    let quads_per_slot = acc_per_slot / 4;
    let total_quads = m_sub * n_sub * quads_per_slot;
    let wave_elems = wtm * wtn;
    let tile_elems = bm * bn;
    let latch_lbl = format!("{lpfx}_tile_latch");
    let store_exit_lbl = if persist_sk {
        latch_lbl.clone()
    } else {
        format!("{lpfx}_exit")
    };
    if persist_sk {
        let tile_shift = (tile_elems * 4).trailing_zeros();
        assert_eq!(tile_shift, 18);
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s38, 0\n\
             \x20 s_cbranch_scc0 {lpfx}_ps_split\n\
             \x20 s_cmp_eq_u32 s39, s88\n\
             \x20 s_cbranch_scc1 {lpfx}_epi_store\n\
             {lpfx}_ps_split:\n\
             \x20 s_barrier\n\
             \x20 s_lshl_b32 s72, s98, 1\n\
             \x20 s_cmp_eq_u32 s38, 0\n\
             \x20 s_cselect_b32 s73, 1, 0\n\
             \x20 s_add_u32 s72, s72, s73\n\
             \x20 s_lshl_b32 s72, s72, {tile_shift}\n\
             \x20 s_mov_b32 s73, {wave_elems}\n\
             \x20 v_mul_lo_u32 v18, s73, v1\n\
             \x20 v_lshlrev_b32_e32 v19, 2, v2\n\
             \x20 v_add_u32_e32 v18, v18, v19\n\
             \x20 v_lshlrev_b32_e32 v18, 2, v18\n\
             \x20 v_add_u32_e32 v18, s72, v18\n\
             \x20 v_add_co_u32 v26, vcc, s22, v18\n\
             \x20 v_mov_b32_e32 v19, s23\n\
             \x20 v_addc_co_u32 v27, vcc, v19, 0, vcc\n"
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
             \x20 s_cbranch_scc1 {latch_lbl}\n\
             \x20 s_mov_b32 s73, {wave_elems}\n\
             \x20 v_mul_lo_u32 v20, s73, v1\n\
             \x20 v_lshlrev_b32_e32 v21, 2, v2\n\
             \x20 v_add_u32_e32 v20, v20, v21\n\
             \x20 v_lshlrev_b32_e32 v20, 2, v20\n\
             \x20 s_mov_b32 s75, s41\n\
             {lpfx}_ps_peer_loop:\n\
             \x20 s_cmp_gt_u32 s75, s42\n\
             \x20 s_cbranch_scc1 {lpfx}_epi_store\n\
             \x20 s_cmp_eq_u32 s75, s98\n\
             \x20 s_cbranch_scc1 {lpfx}_ps_peer_next\n\
             \x20 s_lshl_b32 s72, s75, 1\n\
             \x20 s_cmp_eq_u32 s75, s41\n\
             \x20 s_cselect_b32 s73, 1, 0\n\
             \x20 s_add_u32 s72, s72, s73\n\
             \x20 s_lshl_b32 s72, s72, {tile_shift}\n\
             \x20 v_add_u32_e32 v24, s72, v20\n\
             \x20 v_add_co_u32 v26, vcc, s22, v24\n\
             \x20 v_mov_b32_e32 v19, s23\n\
             \x20 v_addc_co_u32 v27, vcc, v19, 0, vcc\n"
        );
        for q in (0..total_quads).step_by(4) {
            let batch = 4u32.min(total_quads - q);
            for j in 0..batch {
                let ld0 = 48 + j * 4;
                let off = j * 1024;
                let _ = writeln!(
                    out,
                    "  global_load_dwordx4 v[{ld0}:{}], v[26:27], off offset:{off} sc0 sc1",
                    ld0 + 3
                );
            }
            out.push_str("  s_waitcnt vmcnt(0)\n");
            for j in 0..batch {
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
            if q + batch < total_quads {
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
    } else {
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
             \x20 s_cbranch_scc1 {lpfx}_exit\n"
        );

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
        // Double-buffer `global_load_dwordx4` across slices in single-pass Split-K reduction.
        // Use batch=4 (buf0=v[48:63], buf1=v[64:79]) when `accum_off >= 80`, else batch=2 (v[48:55]/v[56:63]).
        let red_step = if accum_off >= 80 { 4u32 } else { 2u32 };
        let buf1_base = if red_step == 4 { 64u32 } else { 56u32 };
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
        for q in (0..total_quads).step_by(red_step as usize) {
            let batch = red_step.min(total_quads - q);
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
            emit_red_loads(out, batch, buf1_base);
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
            emit_red_accum(out, batch, buf1_base);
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
            emit_red_accum(out, batch, buf1_base);
            let _ = writeln!(out, "{lpfx}_red_done_{q}:");
            for j in 0..batch {
                let a0 = (q + j) * 4;
                let v0 = 32 + j * 4;
                for e in 0..4u32 {
                    let _ = writeln!(out, "  v_accvgpr_write_b32 a{}, v{}", a0 + e, v0 + e);
                }
            }
            if q + batch < total_quads {
                let _ = write!(
                    out,
                    "  v_add_co_u32 v24, vcc, {}, v24\n\
                     \x20 v_addc_co_u32 v25, vcc, 0, v25, vcc\n",
                    red_step * 1024
                );
            }
        }
        out.push_str("  s_mov_b32 s36, 1\n");
    }

    let _ = writeln!(out, "{lpfx}_epi_store:");
    let _ = writeln!(out, "  s_mov_b32 s70, s34");
    if !persist_sk {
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

    if !persist_sk {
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
            // Keep the coalesced LDS `global_store_dwordx4` epilogue whenever `s45 + bm <= M`,
            // predicating only `col < N` via `s_and_saveexec` so right-edge WGs stay coalesced.
            let _ = write!(
                out,
                "  s_add_u32 s72, s45, {bm}\n\
                 \x20 s_cmp_le_u32 s72, s28\n\
                 \x20 s_cbranch_scc0 {edge_lbl}\n\
                 \x20 s_barrier\n"
            );
            let col_stride = wtm * 2 + 8;
            let n_lds_cols = shape.mfma_mn();
            let wave_lds_bytes = n_lds_cols * col_stride;
            let (store_bytes, store_shift, lanes_per_col, lanes_shift, cols_per_pass, passes, elems_shift) =
                match (is_32, wtm) {
                    (true, 64) => (16u32, 4u32, 8u32, 3u32, 8u32, 4u32, 3u32),
                    (false, 64) => (16u32, 4u32, 8u32, 3u32, 8u32, 2u32, 3u32),
                    (false, 32) => (16u32, 4u32, 4u32, 2u32, 16u32, 1u32, 3u32),
                    _ => (8u32, 3u32, 4u32, 2u32, 16u32, 1u32, 2u32),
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
                 \x20 v_lshlrev_b32_e32 v23, {store_shift}, v22\n\
                 \x20 v_add_u32_e32 v20, v20, v23\n\
                 \x20 v_and_b32_e32 v26, {wave_m_mask}, v1\n\
                 \x20 s_mov_b32 s72, {wtm}\n\
                 \x20 v_mul_lo_u32 v26, s72, v26\n\
                 \x20 v_add_u32_e32 v26, s45, v26\n\
                 \x20 v_lshlrev_b32_e32 v23, {elems_shift}, v22\n\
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
                    for blk in 0..quads_per_slot {
                        let a0 = slot * acc_per_slot + blk * 4;
                        for e in 0..4u32 {
                            let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", 32 + e, a0 + e);
                        }
                        for e in 0..4u32 {
                            let _ = writeln!(out, "  v_mul_f32_e32 v{}, s70, v{}", 32 + e, 32 + e);
                        }
                        emit_cvts(out, mode);
                        let ds_off = (mi * shape.mfma_mn() + blk * 8) * 2;
                        let _ = writeln!(out, "  ds_write_b64 v19, v[36:37] offset:{ds_off}");
                    }
                }
                out.push_str("  s_waitcnt lgkmcnt(0)\n");
                for p in 0..passes {
                    let rd_off = p * cols_per_pass * col_stride;
                    if store_bytes == 16 {
                        let _ = write!(
                            out,
                            "  ds_read_b128 v[32:35], v20 offset:{rd_off}\n\
                             \x20 s_waitcnt lgkmcnt(0)\n\
                             \x20 v_cmp_lt_u32_e64 s[78:79], v18, s29\n\
                             \x20 s_and_saveexec_b64 s[80:81], s[78:79]\n\
                             \x20 global_store_dwordx4 v[24:25], v[32:35], off\n\
                             \x20 s_mov_b64 exec, s[48:49]\n"
                        );
                    } else {
                        let _ = write!(
                            out,
                            "  ds_read_b64 v[32:33], v20 offset:{rd_off}\n\
                             \x20 s_waitcnt lgkmcnt(0)\n\
                             \x20 v_cmp_lt_u32_e64 s[78:79], v18, s29\n\
                             \x20 s_and_saveexec_b64 s[80:81], s[78:79]\n\
                             \x20 global_store_dwordx2 v[24:25], v[32:33], off\n\
                             \x20 s_mov_b64 exec, s[48:49]\n"
                        );
                    }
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
            let _ = writeln!(out, "  s_branch {store_exit_lbl}\n{edge_lbl}:");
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
        out.push_str(&format!("  v_mov_b32_e32 v28, {base_hi}\n"));

        for ni in 0..n_sub {
            let cn = ni * shape.mfma_mn();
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
                for blk in 0..quads_per_slot {
                    let rm = mi * shape.mfma_mn() + blk * 8;
                    let a0 = slot * acc_per_slot + blk * 4;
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
        }
        let _ = writeln!(out, "  s_branch {store_exit_lbl}");
    };

    emit_store_mode("f16");
    emit_store_mode("bf16");
    emit_store_mode("f32");
    if persist_sk {
        let _ = write!(
            out,
            "{latch_lbl}:\n\
             \x20 s_barrier\n\
             \x20 s_mov_b32 s92, s94\n\
             \x20 s_branch {lpfx}_tile_hdr\n"
        );
    } else {
        emit_store_mode("splitk");
    }

    let next_free_sgpr = if persist_sk { 100u32 } else { 96u32 };
    let _ = write!(
        out,
        "{lpfx}_exit:\n\
         \x20 s_endpgm\n\
         .Lfunc_end_{kid}:\n\
         \x20 .size {name}, .Lfunc_end_{kid}-{name}\n\n\
         .rodata\n\
         .p2align 6\n\
         .amdhsa_kernel {name}\n\
         \x20 .amdhsa_group_segment_fixed_size {}\n\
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
         \x20 .amdhsa_next_free_sgpr {next_free_sgpr}\n\
         \x20 .amdhsa_reserve_vcc 1\n\
         \x20 .amdhsa_float_denorm_mode_32 3\n\
         \x20 .amdhsa_float_denorm_mode_16_64 3\n\
         \x20 .amdhsa_dx10_clamp 1\n\
         \x20 .amdhsa_ieee_mode 1\n\
         .end_amdhsa_kernel\n\n",
        shape.lds_bytes()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llvm_toolchain::{
        compile_llvm_ir_and_asm_to_hsaco, disassemble_hsaco_with_objdump, LlvmToolchain,
    };
    use amda_elf::IsaTarget;

    #[test]
    fn fp8_swar_3inst_is_bit_exact_on_all_256_bytes() {
        const MASK: u32 = 0x7f7f_7f7f;
        for b in 0u32..=255 {
            for shift in [0, 8, 16, 24] {
                let vr = b << shift;
                let t0 = MASK & vr;
                let t1 = MASK.wrapping_add(t0);
                let out = (t1 & vr) | t0;
                let exp = if b == 0x80 { 0 } else { vr };
                assert_eq!(out, exp, "byte=0x{b:02x} shift={shift}");
            }
        }
        let mut s = String::new();
        emit_fp8_swar_reg_3inst(&mut s, 20, 14, 15);
        assert!(s.contains("v_and_b32_e32 v14, s53, v20"));
        assert!(s.contains("v_add_u32_e32 v15, s53, v14"));
        assert!(s.contains("v_and_or_b32 v20, v15, v20, v14"));
    }

    #[test]
    fn cdna3_asm_gemm_module_assembles_and_disassembles_zero_spill() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1")
            || !tc.has_codegen_tools()
            || !tc.has_asm_tools()
        {
            return;
        }
        let dummy_ir =
            "target triple = \"amdgcn-amd-amdhsa\"\ndefine amdgpu_kernel void @amda_asm_dummy() { ret void }\n";
        let asm = emit_cdna3_asm_gemm_module();
        let raw_hsaco = compile_llvm_ir_and_asm_to_hsaco(
            dummy_ir,
            &[("cdna3_asm_gemm", &asm)],
            IsaTarget::Gfx942,
        )
        .expect("cdna3_asm_gemm.s must assemble and link cleanly on gfx942");
        let mut metas = vec![KernelMetadata {
            name: "amda_asm_dummy".to_owned(),
            symbol: "amda_asm_dummy.kd".to_owned(),
            kernarg_segment_size: 0,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: Vec::new(),
        }];
        metas.extend(cdna3_asm_gemm_kernel_metadata_list());
        let hsaco = amda_elf::append_amda_sections_to_hsaco(&raw_hsaco, &metas, None)
            .expect("append .note.amda");
        let parsed = amda_elf::parse_hsaco(&hsaco).expect("parse HSACO");
        assert_eq!(parsed.isa, IsaTarget::Gfx942);
        assert_eq!(
            parsed.kernels.len(),
            1 + CDNA3_ASM_GEMM_VARIANTS.len() + CDNA3_ASM_GEMM_NN_VARIANTS.len()
        );
        for kd in &parsed.kernel_descriptors {
            assert_eq!(
                kd.private_segment_fixed_size, 0,
                "CDNA3 .s kernel descriptor spilled to scratch!"
            );
        }
        let s128x64 = parsed
            .kernels
            .iter()
            .find(|k| k.name == "amda_asm_gemm_128x64_f16")
            .expect("128x64_f16 kernel");
        assert_eq!(s128x64.group_segment_fixed_size, 24_576);
        assert_eq!(s128x64.max_flat_workgroup_size, 256);
        for &(shape, dtype) in &CDNA3_ASM_GEMM_NN_VARIANTS {
            let nn = cdna3_asm_gemm_nn_kernel_name(shape, dtype);
            assert!(
                parsed.kernels.iter().any(|k| k.name == nn),
                "missing NN kernel {nn}"
            );
        }
        let dis = disassemble_hsaco_with_objdump(&hsaco, IsaTarget::Gfx942)
            .expect("llvm-objdump")
            .expect("disassembly text");
        assert!(dis.contains("v_mfma_f32_32x32x8_f16"), "missing 32x32 f16");
        assert!(
            dis.contains("v_mfma_f32_32x32x8_bf16") || dis.contains("v_mfma_f32_32x32x8bf16"),
            "missing 32x32 bf16"
        );
        assert!(dis.contains("v_mfma_f32_32x32x16_fp8_fp8"), "missing 32x32 fp8");
        assert!(dis.contains("v_mfma_f32_16x16x16_f16"), "missing 16x16 f16");
        assert!(dis.contains("buffer_load_dwordx4"), "missing buffer_load_dwordx4");
        assert!(dis.contains("ds_write_b128"), "missing ds_write_b128");
        assert!(dis.contains("ds_write_b64"), "missing ds_write_b64");
        assert!(dis.contains("ds_write_b32"), "missing ds_write_b32");
        assert!(dis.contains("v_perm_b32"), "missing v_perm_b32");
        assert!(dis.contains("ds_read_b128"), "missing ds_read_b128");
        assert!(dis.contains("s_setprio 1"), "missing s_setprio 1");
        assert!(dis.contains("global_atomic_add"), "missing single-pass split-k atomic");
    }

    #[test]
    fn nn_load_transpose_and_dsr_swizzle_exact_all_shapes() {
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
        let asm = emit_cdna3_asm_gemm_module();

        for &(shape, _) in &[
            (AsmGemmShape::Tile256x256, AsmGemmDtype::F16),
            (AsmGemmShape::Tile256x224, AsmGemmDtype::F16),
            (AsmGemmShape::Tile256x128, AsmGemmDtype::F16),
            (AsmGemmShape::Tile128x128, AsmGemmDtype::F16),
            (AsmGemmShape::Tile128x64, AsmGemmDtype::F16),
            (AsmGemmShape::Tile64x64, AsmGemmDtype::F16),
        ] {
            let bm = shape.bm();
            let bk_bytes = shape.bk_bytes();
            let bk_elems = bk_bytes / 2;
            let threads = shape.threads();
            let chunks_per_row = bk_bytes / 16;
            let step_rows = threads / chunks_per_row;
            let a_chunks = bm / step_rows;
            let bk_shift = bk_bytes.trailing_zeros();
            let k_lo_bits = if a_chunks == 4 { 1u32 } else { 2u32 };
            let k_lo_mask = (1u32 << k_lo_bits) - 1;
            let m_hi_shift = 3 + k_lo_bits;
            let m_hi_count = bm / 64;
            let m_hi_bits = m_hi_count.trailing_zeros();
            let m_hi_mask = m_hi_count - 1;
            let k_hi_shift = m_hi_shift + m_hi_bits;
            let sub_shift = if a_chunks == 4 { 3u32 } else { 2u32 };
            let k_shift = a_chunks.trailing_zeros();
            let mfma_mn = shape.mfma_mn();
            let wtm = shape.wave_tile_m();
            let m_sub = shape.m_subtiles();
            let is_32 = shape.is_32x32();
            let k_pairs = shape.k_pairs();
            let pair_mul = if is_32 { 2u32 } else { 4u32 };

            let nn_name = cdna3_asm_gemm_nn_kernel_name(shape, AsmGemmDtype::F16);
            let k_start = asm
                .find(&format!(".globl {nn_name}\n"))
                .unwrap_or_else(|| panic!("missing {nn_name}"));
            let k_end = asm[k_start + 1..]
                .find(".globl ")
                .map_or(asm.len(), |rel| k_start + 1 + rel);
            let k_asm = &asm[k_start..k_end];
            if m_sub > 1 {
                for mi in 1..m_sub {
                    let xor_mask = (mi * (mfma_mn / 8)) << 4;
                    assert!(
                        k_asm.contains(&format!(", {xor_mask}, v")),
                        "{nn_name} missing mi={mi} xor_mask={xor_mask}"
                    );
                }
            }

            let mut lds = vec![0xDEADu16; (bm * bk_elems) as usize];
            let encode = |m: u32, k: u32| -> u16 { (((m & 0xFF) << 8) | (k & 0xFF)) as u16 };

            for tid in 0..threads {
                let t2 = tid & 7;
                let t3 = (tid >> 3) & k_lo_mask;
                let t4 = if m_hi_bits > 0 {
                    (((tid >> m_hi_shift) & m_hi_mask) << 3) | t2
                } else {
                    t2
                };
                let t5 = tid >> k_hi_shift;
                let t6 = ((t5 << k_lo_bits) | t3) << k_shift;
                let ds_a_kxor = t5 ^ t2;
                let ds_a_base = (t4 << (bk_shift + 3)) | (t3 << sub_shift);
                let m_base = t4 << 3;

                let mut gld = Vec::with_capacity((a_chunks * 4) as usize);
                for c in 0..a_chunks {
                    let k_row = t6 + c;
                    assert!(k_row < bk_elems, "{nn_name} OOB k_row={k_row} >= {bk_elems}");
                    for j in (0..8u32).step_by(2) {
                        let lo = encode(m_base + j, k_row) as u32;
                        let hi = encode(m_base + j + 1, k_row) as u32;
                        gld.push(lo | (hi << 16));
                    }
                }
                for p in 0..4u32 {
                    let r0 = p * 2;
                    let r1 = r0 + 1;
                    let off0 = r0 * bk_bytes;
                    let off1 = r1 * bk_bytes;
                    let a0 = ((ds_a_base | ((r0 ^ ds_a_kxor) << 4)) + off0) as usize / 2;
                    let a1 = ((ds_a_base | ((r1 ^ ds_a_kxor) << 4)) + off1) as usize / 2;
                    if a_chunks == 4 {
                        let g0 = gld[p as usize];
                        let g1 = gld[(4 + p) as usize];
                        let g2 = gld[(8 + p) as usize];
                        let g3 = gld[(12 + p) as usize];
                        for (i, w) in [v_perm_b32(g1, g0, s86), v_perm_b32(g3, g2, s86)]
                            .into_iter()
                            .enumerate()
                        {
                            lds[a0 + 2 * i] = (w & 0xFFFF) as u16;
                            lds[a0 + 2 * i + 1] = (w >> 16) as u16;
                        }
                        for (i, w) in [v_perm_b32(g1, g0, s87), v_perm_b32(g3, g2, s87)]
                            .into_iter()
                            .enumerate()
                        {
                            lds[a1 + 2 * i] = (w & 0xFFFF) as u16;
                            lds[a1 + 2 * i + 1] = (w >> 16) as u16;
                        }
                    } else {
                        let g0 = gld[p as usize];
                        let g1 = gld[(4 + p) as usize];
                        let pt0 = v_perm_b32(g1, g0, s86);
                        let pt1 = v_perm_b32(g1, g0, s87);
                        lds[a0] = (pt0 & 0xFFFF) as u16;
                        lds[a0 + 1] = (pt0 >> 16) as u16;
                        lds[a1] = (pt1 & 0xFFFF) as u16;
                        lds[a1 + 1] = (pt1 >> 16) as u16;
                    }
                }
            }

            let mut mismatches = 0usize;
            for wm in 0..shape.wave_m() {
                for lane in 0..64u32 {
                    let l_mn = lane & (mfma_mn - 1);
                    let lg = lane >> if is_32 { 5 } else { 4 };
                    let m_row0 = wm * wtm + l_mn;
                    let swz0 = (l_mn & 7) ^ ((m_row0 >> 3) & 7);
                    for pair in 0..k_pairs {
                        let chunk16 = pair * pair_mul + lg;
                        let rd_lds_a = (m_row0 << bk_shift) + ((chunk16 ^ swz0) << 4);
                        for mi in 0..m_sub {
                            let off = mi * mfma_mn * bk_bytes;
                            let xor_mask = if mi > 0 {
                                (mi * (mfma_mn / 8)) << 4
                            } else {
                                0
                            };
                            let addr = ((rd_lds_a ^ xor_mask) + off) as usize / 2;
                            let m_row = m_row0 + mi * mfma_mn;
                            for j in 0..8u32 {
                                let exp = encode(m_row, chunk16 * 8 + j);
                                if lds[addr + j as usize] != exp {
                                    mismatches += 1;
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(mismatches, 0, "{nn_name} had {mismatches} NN LDS mismatches");
        }
    }
}
