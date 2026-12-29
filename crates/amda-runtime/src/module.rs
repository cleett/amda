//! Module loader, kernel descriptor wrapper, and kernarg buffer packing.

use crate::error::RuntimeError;
use amda_compiler::ggml_fingerprint::fingerprint_ggml_mmq_few_with_ir;
use amda_compiler::{
    fingerprint_ggml_fattn_tile, fingerprint_ggml_mmq,
    fingerprint_ggml_mmvq, ggml_mmq_kernel_name, ggml_mmvq_glu_q8_1_kernel_name,
    ggml_mmvq_kernel_name, ggml_mmvq_qkv3_kernel_name, inspect_module_bytes_for_target,
    is_ggml_concat_non_cont_u32_symbol, is_ggml_cvt_f16_to_f32_v4_symbol,
    is_ggml_cvt_f32_to_f16_v4_symbol, is_ggml_dequant_iq4_xs_f16_symbol,
    is_ggml_dequant_q4_k_f16_symbol, is_ggml_dequant_q5_k_f16_symbol,
    is_ggml_fattn_combine_symbol, is_ggml_fattn_stream_k_fixup_symbol,
    is_ggml_fattn_stream_k_symbol, is_ggml_mmq_fixup_symbol, parse_ggml_bf16_gemv_symbol,
    parse_ggml_dsv4_hc_post_symbol, parse_ggml_dsv4_hc_pre_symbol, parse_ggml_gdn_mma_symbol,
    parse_ggml_gdn_symbol, parse_ggml_mm_ids_helper_symbol,
    parse_ggml_moe_weighted_reduction_symbol, parse_ggml_quantize_mmq_symbol,
    parse_ggml_ssm_conv_state_symbol, parse_ggml_topk_moe_symbol, scan_ptx_entries_fast, sha256,
    unpack_fatbin_candidates_for_target, CompileError, CompileTier, Compiler,
    DecodedGgmlFattnLaunch, ExtractedInput, GgmlMmQuantType, IrKernel, IrModule, MmqTileVariant,
    MmvqWaveWidth, ParsedGgmlBf16GemvSymbol, ParsedGgmlDsv4HcPostSymbol,
    ParsedGgmlDsv4HcPreSymbol, ParsedGgmlFattnTileSymbol, ParsedGgmlGdnMmaSymbol,
    ParsedGgmlGdnSymbol, ParsedGgmlMmIdsHelperSymbol, ParsedGgmlMmqFewSymbol, ParsedGgmlMmqSymbol,
    ParsedGgmlMmvqSymbol, ParsedGgmlMoeWeightedReductionSymbol, ParsedGgmlQuantizeMmqSymbol,
    ParsedGgmlSsmConvStateSymbol, ParsedGgmlTopkMoeSymbol, PtxModule, RegAllocSummary, TierPolicy,
    UnpackedFatbin,
    GGML_BF16_GEMV_W64_KERNEL_NAME, GGML_CONCAT_NON_CONT_U32_KERNEL_NAME,
    GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME, GGML_CVT_F16_TO_F32_V4_KERNEL_NAME,
    GGML_CVT_F32_TO_F16_V4_KERNEL_NAME, GGML_DEQUANT_IQ4_XS_F16_KERNEL_NAME,
    GGML_DEQUANT_Q4_K_F16_KERNEL_NAME, GGML_DEQUANT_Q5_K_F16_KERNEL_NAME,
    GGML_DSV4_HC_POST_W64_KERNEL_NAME, GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME,
    GGML_DSV4_HC_PRE_W64_KERNEL_NAME, GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME, GGML_FATTN_F16,
    GGML_FATTN_KERNARG_BYTES, GGML_FATTN_LEGACY_KERNARG_BYTES, GGML_FATTN_MFMA_BR,
    GGML_FATTN_MFMA_D256_BR, GGML_FATTN_MFMA_F16, GGML_FATTN_MFMA_F16_D256, GGML_FATTN_WMMA_BR,
    GGML_FATTN_WMMA_F16, GGML_FATTN_WMMA_F16_D256, GGML_GDN_F32_D128_KERNEL_NAME,
    GGML_GDN_MMA_D128_KERNEL_NAME, GGML_MM_IDS_HELPER_8_KERNEL_NAME,
    GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME, GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME,
    GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME, GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME,
    GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME, GGML_RMS_NORM_F32_W64_KERNEL_NAME,
    GGML_RMS_NORM_Q8_1_KERNEL_NAME, GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME,
    GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME, GGML_TOPK_MOE_W64_KERNEL_NAME,
    GGML_TOPK_QSA_W64_KERNEL_NAME, GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME,
    GGML_UNARY_GATED_Q8_1_KERNEL_NAME, GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME,
    GGML_UNARY_SILU_ADD_F32_KERNEL_NAME, GGML_UNARY_SILU_Q8_1_KERNEL_NAME, WARP_PACK64_SUFFIX,
    WG256_SUFFIX,
};
use amda_elf::{parse_hsaco, IsaTarget, KernelMetadata};
use amda_hal::{CodeObjectId, DeviceBackend, KernelHandle};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

type Wg256CompanionMap = HashMap<(usize, KernelHandle), Arc<(KernelHandle, KernelMetadata)>>;

static WG256_COMPANION_COUNT: AtomicUsize = AtomicUsize::new(0);

fn wg256_companion_registry() -> &'static RwLock<Wg256CompanionMap> {
    static REG: OnceLock<RwLock<Wg256CompanionMap>> = OnceLock::new();
    REG.get_or_init(|| RwLock::new(HashMap::new()))
}

fn backend_data_addr(backend: &dyn DeviceBackend) -> usize {
    (backend as *const dyn DeviceBackend as *const ()) as usize
}

pub(crate) fn set_wg256_companion(
    backend: &dyn DeviceBackend,
    base_handle: KernelHandle,
    companion: Option<(KernelHandle, KernelMetadata)>,
) {
    let key = (backend_data_addr(backend), base_handle);
    match companion {
        Some(pair) => {
            let mut map = wg256_companion_registry()
                .write()
                .expect("wg256_companion_registry write lock");
            if map.insert(key, Arc::new(pair)).is_none() {
                WG256_COMPANION_COUNT.fetch_add(1, Ordering::Release);
            }
        }
        None => {
            if WG256_COMPANION_COUNT.load(Ordering::Acquire) == 0 {
                return;
            }
            let mut map = wg256_companion_registry()
                .write()
                .expect("wg256_companion_registry write lock");
            if map.remove(&key).is_some() {
                WG256_COMPANION_COUNT.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

const LAZY_PTX_KERNEL_THRESHOLD: usize = 8;

/// Pre-loaded native Wave64/Wave32 `ggml` `mmvq` kernel handle & metadata entry.
#[derive(Debug, Clone)]
pub struct MmvqNativeEntry {
    pub handle: KernelHandle,
    pub metadata: KernelMetadata,
}

/// Device-loaded native `Q4_GEMV_MODULE` lookup table shared across eager launches and graphs.
#[derive(Debug)]
pub struct MmvqNativeTable {
    pub code_object: CodeObjectId,
    pub single: HashMap<(MmvqWaveWidth, GgmlMmQuantType), MmvqNativeEntry>,
    pub qkv3: HashMap<(MmvqWaveWidth, GgmlMmQuantType), MmvqNativeEntry>,
    pub rms_norm_q8_1: MmvqNativeEntry,
    pub fattn_combine_q8_1: MmvqNativeEntry,
    pub mmvq_glu_q8_1: HashMap<GgmlMmQuantType, MmvqNativeEntry>,
    pub rope_qk_set_rows_v: MmvqNativeEntry,
    pub bf16_gemv_w64: MmvqNativeEntry,
    pub topk_moe_w64: MmvqNativeEntry,
    pub gdn_f32_d128: MmvqNativeEntry,
    pub gdn_mma_d128: MmvqNativeEntry,
    pub concat_non_cont_u32: MmvqNativeEntry,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_concat_non_cont_u32_t0`.
    pub concat_non_cont_u32_t0: Option<MmvqNativeEntry>,
    pub unary_gated_q8_1: MmvqNativeEntry,
    pub dequant_q4_k_f16: MmvqNativeEntry,
    pub dequant_q5_k_f16: MmvqNativeEntry,
    pub dequant_iq4_xs_f16: MmvqNativeEntry,
    pub cvt_f32_to_f16_v4: MmvqNativeEntry,
    pub cvt_f16_to_f32_v4: MmvqNativeEntry,
    pub dsv4_hc_pre_w64: Option<MmvqNativeEntry>,
    pub dsv4_hc_post_w64: Option<MmvqNativeEntry>,
    pub quantize_mmq_q8_1_d4: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v24 rebuild includes `amda_ggml_quantize_mmq_q8_1_d4_fanout`.
    pub quantize_mmq_q8_1_d4_fanout: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild (`v24`) includes `amda_ggml_mm_ids_helper_8`.
    pub mm_ids_helper_8: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_unary_gated_mmq_q8_1_d4`.
    pub unary_gated_mmq_d4: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_rms_norm_f32_w64`.
    pub rms_norm_f32_w64: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_unary_silu_q8_1`.
    pub unary_silu_q8_1: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_unary_silu_add_f32`.
    pub unary_silu_add_f32: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_quantize_q8_1_f32`.
    pub quantize_q8_1_f32: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_unary_gated_sigmoid_q8_1_f32`.
    pub unary_gated_sigmoid_q8_1_f32: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_mmvq_w256_f32_q8_0`.
    pub mmvq_w256_f32_q8_0: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v36 rebuild includes `amda_ggml_dsv4_hc_pre_q8_1_w64`.
    pub dsv4_hc_pre_q8_1_w64: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v36 rebuild includes `amda_ggml_moe_combine_hc_post_w64`.
    pub moe_combine_hc_post_w64: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v36 rebuild includes `amda_ggml_ssm_conv_state_nt1_w64`.
    pub ssm_conv_state_nt1_w64: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v36 rebuild includes `amda_ggml_topk_qsa_w64`.
    pub topk_qsa_w64: Option<MmvqNativeEntry>,
}

impl MmvqNativeTable {
    /// Compiles (or hits embedded AOT) and loads the native quantized `mmvq` module onto `device`.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
    ) -> Result<Self, RuntimeError> {
        let art = compiler.compile_q4_gemv_module(isa)?;
        let code_object = backend.load_code_object(device, &art.hsaco)?;
        let mut single = HashMap::with_capacity(10);
        let mut qkv3 = HashMap::with_capacity(10);
        for width in MmvqWaveWidth::ALL {
            for qtype in GgmlMmQuantType::ALL {
                let s_name = ggml_mmvq_kernel_name(width, qtype);
                match backend.get_kernel(code_object, &s_name) {
                    Ok((handle, metadata)) => {
                        single.insert((width, qtype), MmvqNativeEntry { handle, metadata });
                    }
                    Err(e) => {
                        let _ = backend.unload_code_object(code_object);
                        return Err(e.into());
                    }
                }
                let q_name = ggml_mmvq_qkv3_kernel_name(width, qtype);
                match backend.get_kernel(code_object, &q_name) {
                    Ok((handle, metadata)) => {
                        qkv3.insert((width, qtype), MmvqNativeEntry { handle, metadata });
                    }
                    Err(e) => {
                        let _ = backend.unload_code_object(code_object);
                        return Err(e.into());
                    }
                }
            }
        }
        let load_extra = |name: &str| -> Result<MmvqNativeEntry, RuntimeError> {
            match backend.get_kernel(code_object, name) {
                Ok((handle, metadata)) => Ok(MmvqNativeEntry { handle, metadata }),
                Err(e) => {
                    let _ = backend.unload_code_object(code_object);
                    Err(e.into())
                }
            }
        };
        let rms_norm_q8_1 = load_extra(GGML_RMS_NORM_Q8_1_KERNEL_NAME)?;
        let fattn_combine_q8_1 = load_extra(GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME)?;
        let mut mmvq_glu_q8_1 = HashMap::with_capacity(GgmlMmQuantType::ALL.len());
        for qtype in GgmlMmQuantType::ALL {
            let kname = ggml_mmvq_glu_q8_1_kernel_name(qtype);
            mmvq_glu_q8_1.insert(qtype, load_extra(&kname)?);
        }
        let rope_qk_set_rows_v = load_extra(GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME)?;
        let bf16_gemv_w64 = load_extra(GGML_BF16_GEMV_W64_KERNEL_NAME)?;
        let topk_moe_w64 = load_extra(GGML_TOPK_MOE_W64_KERNEL_NAME)?;
        let gdn_f32_d128 = load_extra(GGML_GDN_F32_D128_KERNEL_NAME)?;
        let gdn_mma_d128 = load_extra(GGML_GDN_MMA_D128_KERNEL_NAME)?;
        let concat_non_cont_u32 = load_extra(GGML_CONCAT_NON_CONT_U32_KERNEL_NAME)?;
        let concat_non_cont_u32_t0 = Some(load_extra(GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME)?);
        let unary_gated_q8_1 = load_extra(GGML_UNARY_GATED_Q8_1_KERNEL_NAME)?;
        let dequant_q4_k_f16 = load_extra(GGML_DEQUANT_Q4_K_F16_KERNEL_NAME)?;
        let dequant_q5_k_f16 = load_extra(GGML_DEQUANT_Q5_K_F16_KERNEL_NAME)?;
        let dequant_iq4_xs_f16 = load_extra(GGML_DEQUANT_IQ4_XS_F16_KERNEL_NAME)?;
        let cvt_f32_to_f16_v4 = load_extra(GGML_CVT_F32_TO_F16_V4_KERNEL_NAME)?;
        let cvt_f16_to_f32_v4 = load_extra(GGML_CVT_F16_TO_F32_V4_KERNEL_NAME)?;
        let dsv4_hc_pre_w64 = Some(load_extra(GGML_DSV4_HC_PRE_W64_KERNEL_NAME)?);
        let dsv4_hc_post_w64 = Some(load_extra(GGML_DSV4_HC_POST_W64_KERNEL_NAME)?);
        let quantize_mmq_q8_1_d4 = Some(load_extra(GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME)?);
        let quantize_mmq_q8_1_d4_fanout =
            Some(load_extra(GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME)?);
        let mm_ids_helper_8 = Some(load_extra(GGML_MM_IDS_HELPER_8_KERNEL_NAME)?);
        let load_optional = |name: &str| -> Option<MmvqNativeEntry> {
            backend
                .get_kernel(code_object, name)
                .ok()
                .map(|(handle, metadata)| MmvqNativeEntry { handle, metadata })
        };
        let unary_gated_mmq_d4 = load_optional(GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME);
        let rms_norm_f32_w64 = load_optional(GGML_RMS_NORM_F32_W64_KERNEL_NAME);
        let unary_silu_q8_1 = load_optional(GGML_UNARY_SILU_Q8_1_KERNEL_NAME);
        let unary_silu_add_f32 = load_optional(GGML_UNARY_SILU_ADD_F32_KERNEL_NAME);
        let quantize_q8_1_f32 = load_optional(GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME);
        let unary_gated_sigmoid_q8_1_f32 =
            load_optional(GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME);
        let mmvq_w256_f32_q8_0 = load_optional(GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME);
        let dsv4_hc_pre_q8_1_w64 = load_optional(GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME);
        let moe_combine_hc_post_w64 = load_optional(GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME);
        let ssm_conv_state_nt1_w64 = load_optional(GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME);
        let topk_qsa_w64 = load_optional(GGML_TOPK_QSA_W64_KERNEL_NAME);
        Ok(Self {
            code_object,
            single,
            qkv3,
            rms_norm_q8_1,
            fattn_combine_q8_1,
            mmvq_glu_q8_1,
            rope_qk_set_rows_v,
            bf16_gemv_w64,
            topk_moe_w64,
            gdn_f32_d128,
            gdn_mma_d128,
            concat_non_cont_u32,
            concat_non_cont_u32_t0,
            unary_gated_q8_1,
            dequant_q4_k_f16,
            dequant_q5_k_f16,
            dequant_iq4_xs_f16,
            cvt_f32_to_f16_v4,
            cvt_f16_to_f32_v4,
            dsv4_hc_pre_w64,
            dsv4_hc_post_w64,
            quantize_mmq_q8_1_d4,
            quantize_mmq_q8_1_d4_fanout,
            mm_ids_helper_8,
            unary_gated_mmq_d4,
            rms_norm_f32_w64,
            unary_silu_q8_1,
            unary_silu_add_f32,
            quantize_q8_1_f32,
            unary_gated_sigmoid_q8_1_f32,
            mmvq_w256_f32_q8_0,
            dsv4_hc_pre_q8_1_w64,
            moe_combine_hc_post_w64,
            ssm_conv_state_nt1_w64,
            topk_qsa_w64,
        })
    }
}

/// Device-loaded native `MMQ_MODULE` lookup table shared across eager launches and CUDA Graphs.
#[derive(Debug)]
pub struct MmqNativeTable {
    pub code_object: CodeObjectId,
    pub kernels: HashMap<(MmqTileVariant, GgmlMmQuantType), MmvqNativeEntry>,
}

impl MmqNativeTable {
    /// Compiles (or hits embedded AOT) and loads all native INT8-MFMA/WMMA `MMQ` kernels.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
    ) -> Result<Self, RuntimeError> {
        let art = compiler.compile_mmq_module(isa)?;
        let code_object = backend.load_code_object(device, &art.hsaco)?;
        let mut kernels = HashMap::with_capacity(amda_compiler::MMQ_KERNEL_COUNT);
        for variant in MmqTileVariant::ALL {
            let optional = matches!(
                variant,
                MmqTileVariant::T64x32Sb
                    | MmqTileVariant::T64x64Sb
                    | MmqTileVariant::IdT64x32Sb
                    | MmqTileVariant::IdGluT64x32Sb
                    | MmqTileVariant::T128x64Sb
                    | MmqTileVariant::FewT64x32Sb
                    | MmqTileVariant::FewIdT64x32Sb
            );
            for qtype in GgmlMmQuantType::MMQ_ALL {
                let kname = ggml_mmq_kernel_name(variant, qtype);
                match backend.get_kernel(code_object, &kname) {
                    Ok((handle, metadata)) => {
                        kernels.insert((variant, qtype), MmvqNativeEntry { handle, metadata });
                    }
                    Err(_) if optional => {
                        // Optional single-buffered variant absent in legacy 49/56/63/70-kernel v8/v9/v10/v11 AOT bundles.
                    }
                    Err(e) => {
                        let _ = backend.unload_code_object(code_object);
                        return Err(e.into());
                    }
                }
            }
        }
        Ok(Self {
            code_object,
            kernels,
        })
    }

    /// Looks up `(variant, qtype)`, falling back from optional single-buffered variants
    /// (`T64x32Sb`, `T64x64Sb`, `IdT64x32Sb`, `IdGluT64x32Sb`, `T128x64Sb`) to their
    /// double-buffered counterparts when loaded from a legacy `49`/`56`/`63`/`70`-kernel
    /// `v8`/`v9`/`v10`/`v11` AOT bundle.
    pub fn get_with_fallback(
        &self,
        variant: MmqTileVariant,
        qtype: GgmlMmQuantType,
    ) -> Option<&MmvqNativeEntry> {
        self.kernels.get(&(variant, qtype)).or_else(|| {
            let fallback = match variant {
                MmqTileVariant::T64x32Sb => MmqTileVariant::T64x32,
                MmqTileVariant::T64x64Sb => MmqTileVariant::T64x64,
                MmqTileVariant::IdT64x32Sb => MmqTileVariant::IdT64x32,
                MmqTileVariant::IdGluT64x32Sb => MmqTileVariant::IdGluT64x32,
                MmqTileVariant::T128x64Sb => MmqTileVariant::T128x64,
                _ => return None,
            };
            self.kernels.get(&(fallback, qtype))
        })
    }
}

/// Device-loaded native `FLASH_ATTN_MODULE` entries for `llama.cpp` `flash_attn_tile` / `flash_attn_ext_f16`.
#[derive(Debug)]
pub struct FattnNativeTable {
    pub code_object: CodeObjectId,
    pub prefill: Option<MmvqNativeEntry>,
    pub prefill_bf16_br: u32,
    pub prefill_d256: Option<MmvqNativeEntry>,
    pub short_query: Option<MmvqNativeEntry>,
}

impl FattnNativeTable {
    /// Compiles (or hits embedded AOT) and loads available `amda_ggml_fattn_*` kernels onto `device`.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
    ) -> Result<Self, RuntimeError> {
        let art = compiler.compile_flash_attn_module(isa)?;
        let code_object = backend.load_code_object(device, &art.hsaco)?;
        let load_opt = |name: &str| {
            backend
                .get_kernel(code_object, name)
                .ok()
                .map(|(handle, metadata)| MmvqNativeEntry { handle, metadata })
        };
        let (prefill, prefill_bf16_br, prefill_d256) = if isa.is_cdna() {
            (
                load_opt(GGML_FATTN_MFMA_F16),
                GGML_FATTN_MFMA_BR,
                load_opt(GGML_FATTN_MFMA_F16_D256),
            )
        } else if amda_compiler::tile_wmma_supported(isa) {
            (
                load_opt(GGML_FATTN_WMMA_F16),
                GGML_FATTN_WMMA_BR,
                load_opt(GGML_FATTN_WMMA_F16_D256),
            )
        } else {
            (None, 1, None)
        };
        let short_query = load_opt(GGML_FATTN_F16);
        if prefill.is_none() && prefill_d256.is_none() && short_query.is_none() {
            let _ = backend.unload_code_object(code_object);
            return Err(RuntimeError::InvalidArgument(format!(
                "FlashAttention module for {isa} exports no ggml_fattn kernels"
            )));
        }
        Ok(Self {
            code_object,
            prefill,
            prefill_bf16_br,
            prefill_d256,
            short_query,
        })
    }

    /// Returns `true` if this table has at least one native kernel capable of running `head_dim`.
    pub fn supports_head_dim(&self, head_dim: u32) -> bool {
        if self.short_query.is_some() {
            return true;
        }
        if head_dim == 256 {
            self.prefill_d256.is_some()
        } else {
            self.prefill.is_some()
        }
    }

    /// Selects the best loaded native kernel, launch geometry, and kernarg byte length (`144` or legacy `136`).
    pub fn select_for_launch(
        &self,
        dec: &DecodedGgmlFattnLaunch,
    ) -> Option<(&MmvqNativeEntry, [u32; 3], [u32; 3], usize)> {
        let (entry, br) = if dec.seq_q < 16 {
            if let Some(sq) = self.short_query.as_ref() {
                (sq, 1u32)
            } else if !dec.has_sinks {
                if dec.head_dim == 256 {
                    (self.prefill_d256.as_ref()?, GGML_FATTN_MFMA_D256_BR)
                } else {
                    (self.prefill.as_ref()?, self.prefill_bf16_br)
                }
            } else {
                return None;
            }
        } else if dec.head_dim == 256 {
            if let Some(p) = self.prefill_d256.as_ref() {
                (p, GGML_FATTN_MFMA_D256_BR)
            } else {
                (self.short_query.as_ref()?, 1u32)
            }
        } else if let Some(p) = self.prefill.as_ref() {
            (p, self.prefill_bf16_br)
        } else {
            (self.short_query.as_ref()?, 1u32)
        };
        let supports_sinks = entry.metadata.kernarg_segment_size >= GGML_FATTN_KERNARG_BYTES;
        if dec.has_sinks && !supports_sinks {
            return None;
        }
        let ka_len = if supports_sinks {
            dec.kernarg.len()
        } else {
            GGML_FATTN_LEGACY_KERNARG_BYTES as usize
        };
        let grid_dim = [dec.seq_q.div_ceil(br), dec.grid_dim[1], dec.grid_dim[2]];
        let block_dim = [entry.metadata.max_flat_workgroup_size, 1, 1];
        Some((entry, grid_dim, block_dim, ka_len))
    }
}

/// Resolved executable kernel inside a [`LoadedModule`].
#[derive(Debug, Clone)]
pub struct KernelFunction {
    pub name: String,
    pub handle: KernelHandle,
    pub warp_packed_handle: Option<KernelHandle>,
    pub warp_packed_lds_bytes: u32,
    pub mmvq_symbol: Option<ParsedGgmlMmvqSymbol>,
    pub mmq_symbol: Option<ParsedGgmlMmqSymbol>,
    pub mmq_few_symbol: Option<ParsedGgmlMmqFewSymbol>,
    pub is_mmq_fixup: bool,
    pub fattn_tile_symbol: Option<ParsedGgmlFattnTileSymbol>,
    pub is_fattn_stream_k: bool,
    pub is_fattn_stream_k_fixup: bool,
    pub is_fattn_combine: bool,
    pub bf16_gemv_symbol: Option<ParsedGgmlBf16GemvSymbol>,
    pub topk_moe_symbol: Option<ParsedGgmlTopkMoeSymbol>,
    pub gdn_symbol: Option<ParsedGgmlGdnSymbol>,
    pub gdn_mma_symbol: Option<ParsedGgmlGdnMmaSymbol>,
    pub is_concat_non_cont_u32: bool,
    pub is_dequant_q4_k_f16: bool,
    pub is_dequant_q5_k_f16: bool,
    pub is_dequant_iq4_xs_f16: bool,
    pub is_cvt_f32_to_f16_v4: bool,
    pub is_cvt_f16_to_f32_v4: bool,
    pub dsv4_hc_pre_symbol: Option<ParsedGgmlDsv4HcPreSymbol>,
    pub dsv4_hc_post_symbol: Option<ParsedGgmlDsv4HcPostSymbol>,
    pub quantize_mmq_symbol: Option<ParsedGgmlQuantizeMmqSymbol>,
    pub mm_ids_helper_symbol: Option<ParsedGgmlMmIdsHelperSymbol>,
    pub moe_weighted_reduction_symbol: Option<ParsedGgmlMoeWeightedReductionSymbol>,
    pub ssm_conv_state_symbol: Option<ParsedGgmlSsmConvStateSymbol>,
    pub metadata: KernelMetadata,
    pub extra: amda_elf::KernelExtraMetadata,
    pub ir_kernel: Option<Arc<IrKernel>>,
    pub tier: CompileTier,
    pub regalloc: Option<RegAllocSummary>,
}

impl KernelFunction {
    /// Looks up the optional Wave64 `"1,256"` companion kernel (`__amda_wg256`) registered for
    /// `self.handle` on `backend`.
    pub(crate) fn wg256_companion_arc(
        &self,
        backend: &dyn DeviceBackend,
    ) -> Option<Arc<(KernelHandle, KernelMetadata)>> {
        if self.metadata.max_flat_workgroup_size <= 256
            || WG256_COMPANION_COUNT.load(Ordering::Acquire) == 0
        {
            return None;
        }
        wg256_companion_registry()
            .read()
            .expect("wg256_companion_registry read lock")
            .get(&(backend_data_addr(backend), self.handle))
            .cloned()
    }

    pub fn wg256_companion(
        &self,
        backend: &dyn DeviceBackend,
    ) -> Option<(KernelHandle, KernelMetadata)> {
        self.wg256_companion_arc(backend)
            .map(|arc| (arc.0, arc.1.clone()))
    }

    /// A standalone spilled kernel entry without native replacement tags.
    pub(crate) fn plain_spilled(
        name: String,
        handle: KernelHandle,
        metadata: KernelMetadata,
    ) -> Self {
        Self {
            name,
            handle,
            warp_packed_handle: None,
            warp_packed_lds_bytes: 0,
            mmvq_symbol: None,
            mmq_symbol: None,
            mmq_few_symbol: None,
            is_mmq_fixup: false,
            fattn_tile_symbol: None,
            is_fattn_stream_k: false,
            is_fattn_stream_k_fixup: false,
            is_fattn_combine: false,
            bf16_gemv_symbol: None,
            topk_moe_symbol: None,
            gdn_symbol: None,
            gdn_mma_symbol: None,
            is_concat_non_cont_u32: false,
            is_dequant_q4_k_f16: false,
            is_dequant_q5_k_f16: false,
            is_dequant_iq4_xs_f16: false,
            is_cvt_f32_to_f16_v4: false,
            is_cvt_f16_to_f32_v4: false,
            dsv4_hc_pre_symbol: None,
            dsv4_hc_post_symbol: None,
            quantize_mmq_symbol: None,
            mm_ids_helper_symbol: None,
            moe_weighted_reduction_symbol: None,
            ssm_conv_state_symbol: None,
            metadata,
            extra: amda_elf::KernelExtraMetadata::default(),
            ir_kernel: None,
            tier: CompileTier::Tier1Optimizing,
            regalloc: None,
        }
    }

    /// A kernel derived from `self` that is launched as is, without native replacements.
    pub(crate) fn with_plain_kernel(
        &self,
        name: String,
        handle: KernelHandle,
        metadata: KernelMetadata,
    ) -> Self {
        Self::plain_spilled(name, handle, metadata)
    }
}

struct LazyFallbackCandidate {
    ptx_src: Arc<str>,
    entries: Arc<Vec<(String, usize, usize)>>,
    fallback_ptx_mod: OnceLock<PtxModule>,
    module_digest: [u8; 32],
}

impl LazyFallbackCandidate {
    fn from_unpacked(u: &UnpackedFatbin) -> Self {
        let entries = scan_ptx_entries_fast(&u.ptx);
        let module_digest = sha256(u.ptx.as_bytes());
        Self {
            ptx_src: Arc::from(u.ptx.as_str()),
            entries: Arc::new(entries),
            fallback_ptx_mod: OnceLock::new(),
            module_digest,
        }
    }
}

struct LazyPtxModule {
    ptx_src: Arc<str>,
    entries: Arc<Vec<(String, usize, usize)>>,
    fallback_ptx_mod: OnceLock<PtxModule>,
    module_digest: [u8; 32],
    fallback_candidates: Vec<LazyFallbackCandidate>,
    backend: Arc<dyn DeviceBackend>,
    compiler: Arc<Compiler>,
    device: usize,
    isa: IsaTarget,
    policy: TierPolicy,
    compiled_kernels: Mutex<HashMap<String, KernelFunction>>,
    failed_kernels: Mutex<HashMap<String, String>>,
    code_objects: Mutex<Vec<CodeObjectId>>,
}

// CUDA ptxVersion is the virtual architecture, not the PTX ISA .version.
// CUB dispatches only to architectures present in the translation unit.
fn ptx_arch(src: &str) -> Option<i32> {
    for line in src.lines() {
        let mut words = line.split_ascii_whitespace();
        if words.next() == Some(".target") {
            let tok = words.next()?;
            let sm = tok
                .strip_prefix("sm_")
                .or_else(|| tok.strip_prefix("compute_"))?;
            return sm.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok();
        }
    }
    None
}

/// Loaded module managing its HSACO code object and resolved kernel entry points.
pub struct LoadedModule {
    /// Virtual SM selected from the input PTX, if present.
    pub ptx_arch: Option<i32>,
    pub code_object: CodeObjectId,
    pub tier: CompileTier,
    pub kernels: HashMap<String, KernelFunction>,
    lazy: Option<LazyPtxModule>,
}

impl LoadedModule {
    /// Compiles/validates `data` (HSACO, fatbin, or PTX), loads it onto `device`, and indexes kernels.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        Self::load_eager(backend, compiler, device, isa, data)
    }

    /// Loads `data` onto `device`, using on-demand per-kernel compilation when a PTX/fatbin module
    /// contains more than [`LAZY_PTX_KERNEL_THRESHOLD`] `.entry` kernels (unless `AMDA_EAGER_MODULE_COMPILE=1`).
    pub fn load_shared(
        backend: &Arc<dyn DeviceBackend>,
        compiler: &Arc<Compiler>,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        let eager_forced = std::env::var("AMDA_EAGER_MODULE_COMPILE").as_deref() == Ok("1")
            || amda_compiler::is_tile_gemm_module_request(data)
            || amda_compiler::is_flash_attn_module_request(data)
            || amda_compiler::is_q4_gemv_module_request(data)
            || amda_compiler::is_f32_mfma_module_request(data)
            || amda_compiler::is_conv_igemm_module_request(data);
        let prefer_native_hsaco = backend
            .devices()
            .get(device)
            .is_none_or(|d| d.backend_name != "mock-virtual-gpu");
        if !eager_forced {
            let extracted = inspect_module_bytes_for_target(data, Some(isa), prefer_native_hsaco)?;
            match extracted {
                ExtractedInput::FatbinPtx(_) => {
                    let candidates = unpack_fatbin_candidates_for_target(data, isa)?;
                    if let Some((first, rest)) = candidates.split_first() {
                        if !compiler.has_tier1_aot_or_cached(isa, first.ptx.as_bytes()) {
                            let entries = scan_ptx_entries_fast(&first.ptx);
                            if entries.len() > LAZY_PTX_KERNEL_THRESHOLD
                                || (entries.len() > 1 && first.ptx.len() > 256 * 1024)
                            {
                                let module_digest = sha256(first.ptx.as_bytes());
                                let policy = TierPolicy::from_env();
                                let tier = match policy {
                                    TierPolicy::ForceTier0 => CompileTier::Tier0Fast,
                                    TierPolicy::ForceTier1 | TierPolicy::Auto => {
                                        CompileTier::Tier1Optimizing
                                    }
                                };
                                let fallback_candidates = rest
                                    .iter()
                                    .map(LazyFallbackCandidate::from_unpacked)
                                    .collect();
                                return Ok(Self {
                                    ptx_arch: ptx_arch(&first.ptx).or(Some(first.arch as i32)),
                                    code_object: CodeObjectId(0),
                                    tier,
                                    kernels: HashMap::new(),
                                    lazy: Some(LazyPtxModule {
                                        ptx_src: Arc::from(first.ptx.as_str()),
                                        entries: Arc::new(entries),
                                        fallback_ptx_mod: OnceLock::new(),
                                        module_digest,
                                        fallback_candidates,
                                        backend: Arc::clone(backend),
                                        compiler: Arc::clone(compiler),
                                        device,
                                        isa,
                                        policy,
                                        compiled_kernels: Mutex::new(HashMap::new()),
                                        failed_kernels: Mutex::new(HashMap::new()),
                                        code_objects: Mutex::new(Vec::new()),
                                    }),
                                });
                            }
                        }
                        return Self::load_eager_from_fatbin_candidates(
                            &**backend,
                            compiler,
                            device,
                            isa,
                            &candidates,
                            Some((Arc::clone(backend), Arc::clone(compiler))),
                        );
                    }
                }
                ExtractedInput::RawPtx(ptx_src) => {
                    if !compiler.has_tier1_aot_or_cached(isa, ptx_src.as_bytes()) {
                        let entries = scan_ptx_entries_fast(ptx_src);
                        if entries.len() > LAZY_PTX_KERNEL_THRESHOLD
                            || (entries.len() > 1 && ptx_src.len() > 256 * 1024)
                        {
                            let module_digest = sha256(ptx_src.as_bytes());
                            let policy = TierPolicy::from_env();
                            let tier = match policy {
                                TierPolicy::ForceTier0 => CompileTier::Tier0Fast,
                                TierPolicy::ForceTier1 | TierPolicy::Auto => {
                                    CompileTier::Tier1Optimizing
                                }
                            };
                            return Ok(Self {
                                ptx_arch: ptx_arch(ptx_src),
                                code_object: CodeObjectId(0),
                                tier,
                                kernels: HashMap::new(),
                                lazy: Some(LazyPtxModule {
                                    ptx_src: Arc::from(ptx_src),
                                    entries: Arc::new(entries),
                                    fallback_ptx_mod: OnceLock::new(),
                                    module_digest,
                                    fallback_candidates: Vec::new(),
                                    backend: Arc::clone(backend),
                                    compiler: Arc::clone(compiler),
                                    device,
                                    isa,
                                    policy,
                                    compiled_kernels: Mutex::new(HashMap::new()),
                                    failed_kernels: Mutex::new(HashMap::new()),
                                    code_objects: Mutex::new(Vec::new()),
                                }),
                            });
                        }
                    }
                    return Self::load_eager(&**backend, compiler, device, isa, ptx_src.as_bytes());
                }
                ExtractedInput::Hsaco(_) | ExtractedInput::FatbinHsaco(_) => {}
            }
        }
        Self::load_eager(&**backend, compiler, device, isa, data)
    }

    fn load_eager_from_fatbin_candidates(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
        candidates: &[UnpackedFatbin],
        shared_handles: Option<(Arc<dyn DeviceBackend>, Arc<Compiler>)>,
    ) -> Result<Self, RuntimeError> {
        let mut first_err: Option<RuntimeError> = None;
        for (idx, cand) in candidates.iter().enumerate() {
            match compiler.compile_module_artifact_with_mode(cand.ptx.as_bytes(), isa, false) {
                Ok(artifact) => {
                    let chosen_arch = ptx_arch(&cand.ptx).or(Some(cand.arch as i32));
                    let mut loaded = match Self::load_from_compiled_artifact(
                        backend,
                        device,
                        artifact,
                        chosen_arch,
                    ) {
                        Ok(loaded) => loaded,
                        Err(load_err) => {
                            if crate::trace::trace_enabled() && idx + 1 < candidates.len() {
                                crate::trace::trace_log(
                                    "module",
                                    &format!(
                                        "fatbin candidate sm_{} load failed on {isa} ({load_err}); falling back to sm_{}",
                                        cand.arch,
                                        candidates[idx + 1].arch
                                    ),
                                );
                            }
                            if first_err.is_none() {
                                first_err = Some(load_err);
                            }
                            continue;
                        }
                    };
                    let remaining = &candidates[idx + 1..];
                    if !remaining.is_empty() {
                        if let Some((backend_arc, compiler_arc)) = shared_handles {
                            let fallback_candidates = remaining
                                .iter()
                                .map(LazyFallbackCandidate::from_unpacked)
                                .collect();
                            loaded.lazy = Some(LazyPtxModule {
                                ptx_src: Arc::from(""),
                                entries: Arc::new(Vec::new()),
                                fallback_ptx_mod: OnceLock::new(),
                                module_digest: [0u8; 32],
                                fallback_candidates,
                                backend: backend_arc,
                                compiler: compiler_arc,
                                device,
                                isa,
                                policy: TierPolicy::from_env(),
                                compiled_kernels: Mutex::new(HashMap::new()),
                                failed_kernels: Mutex::new(HashMap::new()),
                                code_objects: Mutex::new(Vec::new()),
                            });
                        }
                    }
                    return Ok(loaded);
                }
                Err(e) => {
                    if crate::trace::trace_enabled() && idx + 1 < candidates.len() {
                        crate::trace::trace_log(
                            "module",
                            &format!(
                                "fatbin candidate sm_{} failed on {isa} ({e}); falling back to sm_{}",
                                cand.arch,
                                candidates[idx + 1].arch
                            ),
                        );
                    }
                    if first_err.is_none() {
                        first_err = Some(RuntimeError::Compile(e));
                    }
                }
            }
        }
        Err(first_err.unwrap_or(RuntimeError::Compile(CompileError::MissingPtxInFatbin)))
    }

    fn load_eager(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        let prefer_native_hsaco = backend
            .devices()
            .get(device)
            .is_none_or(|d| d.backend_name != "mock-virtual-gpu");
        let inspected = inspect_module_bytes_for_target(data, Some(isa), prefer_native_hsaco)?;
        if matches!(inspected, ExtractedInput::FatbinPtx(_)) {
            let candidates = unpack_fatbin_candidates_for_target(data, isa)?;
            if !candidates.is_empty() {
                return Self::load_eager_from_fatbin_candidates(
                    backend, compiler, device, isa, &candidates, None,
                );
            }
        }
        let detected_ptx_arch = match &inspected {
            ExtractedInput::RawPtx(src) => ptx_arch(src),
            ExtractedInput::FatbinPtx(src) => ptx_arch(src),
            _ => None,
        };
        let artifact =
            compiler.compile_module_artifact_with_mode(data, isa, prefer_native_hsaco)?;
        Self::load_from_compiled_artifact(backend, device, artifact, detected_ptx_arch)
    }

    fn load_from_compiled_artifact(
        backend: &dyn DeviceBackend,
        device: usize,
        artifact: amda_compiler::CompiledArtifact,
        ptx_arch: Option<i32>,
    ) -> Result<Self, RuntimeError> {
        let image = parse_hsaco(&artifact.hsaco)?;
        let ir_mod = if !artifact.ir.kernels.is_empty() {
            Some(artifact.ir)
        } else {
            image
                .amda_ir_payload
                .as_deref()
                .and_then(|bytes| IrModule::from_bytes(bytes).ok())
        };

        let code_object = backend.load_code_object(device, &artifact.hsaco)?;
        let mut raw_handles = HashMap::with_capacity(image.kernels.len());
        let mut wp_lds_map = HashMap::new();
        let mut wg256_map: HashMap<String, (KernelHandle, KernelMetadata)> = HashMap::new();
        let mut non_wp_metas = Vec::with_capacity(image.kernels.len());
        for meta in image.kernels {
            if meta.name.ends_with(WARP_PACK64_SUFFIX) {
                if let Ok((handle, resolved_meta)) = backend.get_kernel(code_object, &meta.name) {
                    wp_lds_map.insert(
                        resolved_meta.name.clone(),
                        resolved_meta.group_segment_fixed_size,
                    );
                    raw_handles.insert(resolved_meta.name, handle);
                }
            } else if meta.name.ends_with(WG256_SUFFIX) {
                if let Ok((handle, resolved_meta)) = backend.get_kernel(code_object, &meta.name) {
                    wg256_map.insert(resolved_meta.name.clone(), (handle, resolved_meta));
                }
            } else {
                let (handle, resolved_meta) = backend.get_kernel(code_object, &meta.name)?;
                raw_handles.insert(resolved_meta.name.clone(), handle);
                non_wp_metas.push((handle, resolved_meta));
            }
        }

        let mut kernels = HashMap::with_capacity(non_wp_metas.len());
        for (handle, mut resolved_meta) in non_wp_metas {
            let wp_name = format!("{}{WARP_PACK64_SUFFIX}", resolved_meta.name);
            let warp_packed_handle = raw_handles.get(&wp_name).copied();
            let warp_packed_lds_bytes = wp_lds_map.get(&wp_name).copied().unwrap_or(0);
            let wg256_name = format!("{}{WG256_SUFFIX}", resolved_meta.name);
            set_wg256_companion(backend, handle, wg256_map.remove(&wg256_name));
            let ir_kernel = ir_mod.as_ref().and_then(|m| {
                m.kernels
                    .iter()
                    .find(|k| k.name == resolved_meta.name)
                    .cloned()
                    .map(Arc::new)
            });
            if let Some(ir_k) = ir_kernel.as_deref() {
                resolved_meta.group_segment_fixed_size =
                    resolved_meta.group_segment_fixed_size.max(ir_k.shared_bytes);
            }
            let regalloc = artifact
                .regalloc
                .iter()
                .find(|r| r.kernel_name == resolved_meta.name)
                .cloned();
            let mmvq_symbol = fingerprint_ggml_mmvq(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let mmq_symbol = fingerprint_ggml_mmq(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let mmq_few_symbol = fingerprint_ggml_mmq_few_with_ir(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let is_mmq_fixup = is_ggml_mmq_fixup_symbol(&resolved_meta.name, &resolved_meta);
            let fattn_tile_symbol = fingerprint_ggml_fattn_tile(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let is_fattn_stream_k =
                is_ggml_fattn_stream_k_symbol(&resolved_meta.name, &resolved_meta);
            let is_fattn_stream_k_fixup =
                is_ggml_fattn_stream_k_fixup_symbol(&resolved_meta.name, &resolved_meta);
            let is_fattn_combine = is_ggml_fattn_combine_symbol(&resolved_meta.name, &resolved_meta);
            let bf16_gemv_symbol = parse_ggml_bf16_gemv_symbol(&resolved_meta.name, &resolved_meta);
            let topk_moe_symbol = parse_ggml_topk_moe_symbol(&resolved_meta.name, &resolved_meta);
            let gdn_symbol = parse_ggml_gdn_symbol(&resolved_meta.name, &resolved_meta);
            let gdn_mma_symbol = parse_ggml_gdn_mma_symbol(&resolved_meta.name, &resolved_meta);
            let is_concat_non_cont_u32 =
                is_ggml_concat_non_cont_u32_symbol(&resolved_meta.name, &resolved_meta);
            let is_dequant_q4_k_f16 =
                is_ggml_dequant_q4_k_f16_symbol(&resolved_meta.name, &resolved_meta);
            let is_dequant_q5_k_f16 =
                is_ggml_dequant_q5_k_f16_symbol(&resolved_meta.name, &resolved_meta);
            let is_dequant_iq4_xs_f16 =
                is_ggml_dequant_iq4_xs_f16_symbol(&resolved_meta.name, &resolved_meta);
            let is_cvt_f32_to_f16_v4 =
                is_ggml_cvt_f32_to_f16_v4_symbol(&resolved_meta.name, &resolved_meta);
            let is_cvt_f16_to_f32_v4 =
                is_ggml_cvt_f16_to_f32_v4_symbol(&resolved_meta.name, &resolved_meta);
            let dsv4_hc_pre_symbol =
                parse_ggml_dsv4_hc_pre_symbol(&resolved_meta.name, &resolved_meta);
            let dsv4_hc_post_symbol =
                parse_ggml_dsv4_hc_post_symbol(&resolved_meta.name, &resolved_meta);
            let quantize_mmq_symbol =
                parse_ggml_quantize_mmq_symbol(&resolved_meta.name, &resolved_meta);
            let mm_ids_helper_symbol =
                parse_ggml_mm_ids_helper_symbol(&resolved_meta.name, &resolved_meta);
            let moe_weighted_reduction_symbol =
                parse_ggml_moe_weighted_reduction_symbol(&resolved_meta.name, &resolved_meta);
            let ssm_conv_state_symbol =
                parse_ggml_ssm_conv_state_symbol(&resolved_meta.name, &resolved_meta);
            let extra = backend.get_kernel_extra(handle).unwrap_or_default();
            kernels.insert(
                resolved_meta.name.clone(),
                KernelFunction {
                    name: resolved_meta.name.clone(),
                    handle,
                    warp_packed_handle,
                    warp_packed_lds_bytes,
                    mmvq_symbol,
                    mmq_symbol,
                    mmq_few_symbol,
                    is_mmq_fixup,
                    fattn_tile_symbol,
                    is_fattn_stream_k,
                    is_fattn_stream_k_fixup,
                    is_fattn_combine,
                    bf16_gemv_symbol,
                    topk_moe_symbol,
                    gdn_symbol,
                    gdn_mma_symbol,
                    is_concat_non_cont_u32,
                    is_dequant_q4_k_f16,
                    is_dequant_q5_k_f16,
                    is_dequant_iq4_xs_f16,
                    is_cvt_f32_to_f16_v4,
                    is_cvt_f16_to_f32_v4,
                    dsv4_hc_pre_symbol,
                    dsv4_hc_post_symbol,
                    quantize_mmq_symbol,
                    mm_ids_helper_symbol,
                    moe_weighted_reduction_symbol,
                    ssm_conv_state_symbol,
                    metadata: resolved_meta,
                    extra,
                    ir_kernel,
                    tier: artifact.tier,
                    regalloc,
                },
            );
        }

        Ok(Self {
            code_object,
            tier: artifact.tier,
            kernels,
            ptx_arch,
            lazy: None,
        })
    }

    /// Returns `true` when `name` is already materialized in memory (no lazy HSACO load required).
    pub fn is_function_compiled(&self, name: &str) -> bool {
        if self.kernels.contains_key(name) {
            return true;
        }
        self.lazy.as_ref().is_some_and(|l| {
            l.compiled_kernels
                .lock()
                .expect("lazy compiled_kernels lock")
                .contains_key(name)
        })
    }

    /// Looks up a kernel entry point by name (compiling it on demand for large template modules).
    pub fn get_function(&self, name: &str) -> Result<KernelFunction, RuntimeError> {
        if let Some(kf) = self.kernels.get(name) {
            return Ok(kf.clone());
        }
        let Some(lazy) = &self.lazy else {
            return Err(RuntimeError::KernelNotFound(name.to_owned()));
        };
        if let Some(existing) = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock")
            .get(name)
            .cloned()
        {
            return Ok(existing);
        }
        let in_primary = lazy.entries.iter().any(|(k, _, _)| k == name);
        let in_fallback = lazy
            .fallback_candidates
            .iter()
            .any(|fb| fb.entries.iter().any(|(k, _, _)| k == name));
        if !in_primary && !in_fallback {
            return Err(RuntimeError::KernelNotFound(name.to_owned()));
        }
        if let Some(cached_err) = lazy
            .failed_kernels
            .lock()
            .expect("lazy failed_kernels lock")
            .get(name)
            .cloned()
        {
            return Err(RuntimeError::Compile(CompileError::LoweringError(
                cached_err,
            )));
        }
        if let Some(dir) = std::env::var_os("AMDA_DUMP_PTX_DIR") {
            if let Some((_, start, end)) = lazy.entries.iter().find(|(k, _, _)| k == name) {
                if let Some(body) = lazy.ptx_src.get(*start..*end) {
                    let short: String = name.chars().take(120).collect();
                    let _ = std::fs::create_dir_all(&dir);
                    let _ = std::fs::write(
                        std::path::Path::new(&dir).join(format!("{short}.ptx")),
                        body,
                    );
                }
            }
        }

        let mut first_err: Option<RuntimeError> = None;
        let mut resolved: Option<(
            amda_compiler::CompiledArtifact,
            CodeObjectId,
            KernelHandle,
            KernelMetadata,
        )> = None;

        let mut try_candidate = |ptx_src: &str,
                                 entries: &[(String, usize, usize)],
                                 fallback_mod: &OnceLock<PtxModule>,
                                 module_digest: &[u8; 32]| {
            match lazy.compiler.compile_ptx_single_kernel_lazy(
                ptx_src,
                entries,
                fallback_mod,
                module_digest,
                name,
                lazy.isa,
                lazy.policy,
            ) {
                Ok(art) => match lazy.backend.load_code_object(lazy.device, &art.hsaco) {
                    Ok(co) => match lazy.backend.get_kernel(co, name) {
                        Ok((h, meta)) => Some((art, co, h, meta)),
                        Err(e) => {
                            let _ = lazy.backend.unload_code_object(co);
                            if first_err.is_none() {
                                first_err = Some(e.into());
                            }
                            None
                        }
                    },
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e.into());
                        }
                        None
                    }
                },
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(RuntimeError::Compile(e));
                    }
                    None
                }
            }
        };

        if in_primary {
            resolved = try_candidate(
                &lazy.ptx_src,
                &lazy.entries,
                &lazy.fallback_ptx_mod,
                &lazy.module_digest,
            );
        }

        if resolved.is_none() {
            for fb in &lazy.fallback_candidates {
                if !fb.entries.iter().any(|(k, _, _)| k == name) {
                    continue;
                }
                resolved = try_candidate(
                    &fb.ptx_src,
                    &fb.entries,
                    &fb.fallback_ptx_mod,
                    &fb.module_digest,
                );
                if resolved.is_some() {
                    break;
                }
            }
        }

        let (artifact, code_object, handle, mut resolved_meta) = match resolved {
            Some(quad) => quad,
            None => {
                let err = first_err.unwrap_or_else(|| {
                    RuntimeError::Compile(CompileError::LoweringError(format!(
                        "kernel '{name}' not found"
                    )))
                });
                if let RuntimeError::Compile(ref ce) = err {
                    if !matches!(ce, CompileError::CacheIo(_)) {
                        lazy.failed_kernels
                            .lock()
                            .expect("lazy failed_kernels lock")
                            .insert(name.to_owned(), ce.to_string());
                    }
                }
                return Err(err);
            }
        };
        let ir_kernel = artifact
            .ir
            .kernels
            .iter()
            .find(|k| k.name == resolved_meta.name)
            .cloned()
            .map(Arc::new);
        if let Some(ir_k) = ir_kernel.as_deref() {
            resolved_meta.group_segment_fixed_size =
                resolved_meta.group_segment_fixed_size.max(ir_k.shared_bytes);
        }
        let regalloc = artifact
            .regalloc
            .iter()
            .find(|r| r.kernel_name == resolved_meta.name)
            .cloned();
        let wp_name = format!("{name}{WARP_PACK64_SUFFIX}");
        let (warp_packed_handle, warp_packed_lds_bytes) = match lazy
            .backend
            .get_kernel(code_object, &wp_name)
        {
            Ok((h, wp_meta)) => (Some(h), wp_meta.group_segment_fixed_size),
            Err(_) => (None, 0),
        };
        let wg256_name = format!("{name}{WG256_SUFFIX}");
        let wg256_opt = lazy.backend.get_kernel(code_object, &wg256_name).ok();
        let mmvq_symbol = fingerprint_ggml_mmvq(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let mmq_symbol = fingerprint_ggml_mmq(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let mmq_few_symbol = fingerprint_ggml_mmq_few_with_ir(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let is_mmq_fixup = is_ggml_mmq_fixup_symbol(&resolved_meta.name, &resolved_meta);
        let fattn_tile_symbol = fingerprint_ggml_fattn_tile(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let is_fattn_stream_k =
            is_ggml_fattn_stream_k_symbol(&resolved_meta.name, &resolved_meta);
        let is_fattn_stream_k_fixup =
            is_ggml_fattn_stream_k_fixup_symbol(&resolved_meta.name, &resolved_meta);
        let is_fattn_combine = is_ggml_fattn_combine_symbol(&resolved_meta.name, &resolved_meta);
        let bf16_gemv_symbol = parse_ggml_bf16_gemv_symbol(&resolved_meta.name, &resolved_meta);
        let topk_moe_symbol = parse_ggml_topk_moe_symbol(&resolved_meta.name, &resolved_meta);
        let gdn_symbol = parse_ggml_gdn_symbol(&resolved_meta.name, &resolved_meta);
        let gdn_mma_symbol = parse_ggml_gdn_mma_symbol(&resolved_meta.name, &resolved_meta);
        let is_concat_non_cont_u32 =
            is_ggml_concat_non_cont_u32_symbol(&resolved_meta.name, &resolved_meta);
        let is_dequant_q4_k_f16 =
            is_ggml_dequant_q4_k_f16_symbol(&resolved_meta.name, &resolved_meta);
        let is_dequant_q5_k_f16 =
            is_ggml_dequant_q5_k_f16_symbol(&resolved_meta.name, &resolved_meta);
        let is_dequant_iq4_xs_f16 =
            is_ggml_dequant_iq4_xs_f16_symbol(&resolved_meta.name, &resolved_meta);
        let is_cvt_f32_to_f16_v4 =
            is_ggml_cvt_f32_to_f16_v4_symbol(&resolved_meta.name, &resolved_meta);
        let is_cvt_f16_to_f32_v4 =
            is_ggml_cvt_f16_to_f32_v4_symbol(&resolved_meta.name, &resolved_meta);
        let dsv4_hc_pre_symbol =
            parse_ggml_dsv4_hc_pre_symbol(&resolved_meta.name, &resolved_meta);
        let dsv4_hc_post_symbol =
            parse_ggml_dsv4_hc_post_symbol(&resolved_meta.name, &resolved_meta);
        let quantize_mmq_symbol =
            parse_ggml_quantize_mmq_symbol(&resolved_meta.name, &resolved_meta);
        let mm_ids_helper_symbol =
            parse_ggml_mm_ids_helper_symbol(&resolved_meta.name, &resolved_meta);
        let moe_weighted_reduction_symbol =
            parse_ggml_moe_weighted_reduction_symbol(&resolved_meta.name, &resolved_meta);
        let ssm_conv_state_symbol =
            parse_ggml_ssm_conv_state_symbol(&resolved_meta.name, &resolved_meta);
        let extra = lazy.backend.get_kernel_extra(handle).unwrap_or_default();
        let kf = KernelFunction {
            name: resolved_meta.name.clone(),
            handle,
            warp_packed_handle,
            warp_packed_lds_bytes,
            mmvq_symbol,
            mmq_symbol,
            mmq_few_symbol,
            is_mmq_fixup,
            fattn_tile_symbol,
            is_fattn_stream_k,
            is_fattn_stream_k_fixup,
            is_fattn_combine,
            bf16_gemv_symbol,
            topk_moe_symbol,
            gdn_symbol,
            gdn_mma_symbol,
            is_concat_non_cont_u32,
            is_dequant_q4_k_f16,
            is_dequant_q5_k_f16,
            is_dequant_iq4_xs_f16,
            is_cvt_f32_to_f16_v4,
            is_cvt_f16_to_f32_v4,
            dsv4_hc_pre_symbol,
            dsv4_hc_post_symbol,
            quantize_mmq_symbol,
            mm_ids_helper_symbol,
            moe_weighted_reduction_symbol,
            ssm_conv_state_symbol,
            metadata: resolved_meta,
            extra,
            ir_kernel,
            tier: artifact.tier,
            regalloc,
        };

        let mut ck_guard = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock");
        if let Some(raced) = ck_guard.get(name).cloned() {
            drop(ck_guard);
            let _ = lazy.backend.unload_code_object(code_object);
            return Ok(raced);
        }
        set_wg256_companion(&*lazy.backend, handle, wg256_opt);
        ck_guard.insert(name.to_owned(), kf.clone());
        drop(ck_guard);
        lazy.code_objects
            .lock()
            .expect("lazy code_objects lock")
            .push(code_object);
        Ok(kf)
    }

    pub(crate) fn lazy_kernel_count(&self) -> Option<usize> {
        self.lazy.as_ref().map(|l| l.entries.len())
    }

    pub(crate) fn drain_lazy_resources(&self) -> (Vec<KernelHandle>, Vec<CodeObjectId>) {
        let Some(lazy) = &self.lazy else {
            return (Vec::new(), Vec::new());
        };
        let handles = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock")
            .drain()
            .map(|(_, kf)| kf.handle)
            .collect();
        let objs = lazy
            .code_objects
            .lock()
            .expect("lazy code_objects lock")
            .drain(..)
            .collect();
        (handles, objs)
    }
}

/// Returns total LDS allocation (bytes) combining static LDS (`fixed`) and launch dynamic
/// shared memory (`dynamic`), 16-byte aligned before appending dynamic `.extern .shared`.
pub const fn effective_group_segment_size(fixed: u32, dynamic: u32) -> u32 {
    if dynamic > 0 {
        let aligned_fixed = fixed.saturating_add(15) & !15;
        aligned_fixed.saturating_add(dynamic)
    } else {
        fixed
    }
}

/// Packs ordered argument byte slices into an AMDGPU `kernarg` segment buffer
/// matching `meta.args` offsets and `meta.kernarg_segment_size`.
pub fn pack_kernargs_into(
    meta: &KernelMetadata,
    arg_slices: &[&[u8]],
    dst: &mut [u8],
) -> Result<(), RuntimeError> {
    if arg_slices.len() < meta.args.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "kernel '{}' expects {} arguments, got {}",
            meta.name,
            meta.args.len(),
            arg_slices.len()
        )));
    }
    dst.fill(0);
    for (arg_meta, bytes) in meta.args.iter().zip(arg_slices.iter()) {
        let start = arg_meta.offset as usize;
        let size = arg_meta.size as usize;
        let end = start + size;
        if end > dst.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "kernel '{}' argument '{}' exceeds kernarg segment size",
                meta.name, arg_meta.name
            )));
        }
        let copy_len = bytes.len().min(size);
        dst[start..start + copy_len].copy_from_slice(&bytes[..copy_len]);
    }
    Ok(())
}

/// Populates AMDGPU COv4/COv5 compiler-generated `hidden_*` implicit arguments in `dst`.
///
/// Fast-returns immediately when `extra.hidden_args` is empty (zero overhead for non-COv5 kernels).
pub fn fill_hidden_kernargs(
    extra: &amda_elf::KernelExtraMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    dynamic_lds_bytes: u32,
    apertures: (u64, u64),
    dst: &mut [u8],
) {
    use amda_elf::HiddenArgKind;
    if extra.hidden_args.is_empty() {
        return;
    }
    let write_val = |buf: &mut [u8], off: usize, size: usize, val: u64| {
        let Some(end) = off.checked_add(size) else {
            return;
        };
        if end > buf.len() {
            return;
        }
        match size {
            2 => buf[off..end].copy_from_slice(&(val as u16).to_le_bytes()),
            4 => buf[off..end].copy_from_slice(&(val as u32).to_le_bytes()),
            8 => buf[off..end].copy_from_slice(&val.to_le_bytes()),
            _ => {}
        }
    };
    let grid_dims: u64 = if grid_dim[2] > 1 {
        3
    } else if grid_dim[1] > 1 {
        2
    } else {
        1
    };
    for h in &extra.hidden_args {
        let off = h.offset as usize;
        let sz = h.size as usize;
        match h.kind {
            HiddenArgKind::BlockCountX => write_val(dst, off, sz, u64::from(grid_dim[0])),
            HiddenArgKind::BlockCountY => write_val(dst, off, sz, u64::from(grid_dim[1])),
            HiddenArgKind::BlockCountZ => write_val(dst, off, sz, u64::from(grid_dim[2])),
            HiddenArgKind::GroupSizeX => write_val(dst, off, sz, u64::from(block_dim[0])),
            HiddenArgKind::GroupSizeY => write_val(dst, off, sz, u64::from(block_dim[1])),
            HiddenArgKind::GroupSizeZ => write_val(dst, off, sz, u64::from(block_dim[2])),
            HiddenArgKind::RemainderX
            | HiddenArgKind::RemainderY
            | HiddenArgKind::RemainderZ
            | HiddenArgKind::GlobalOffsetX
            | HiddenArgKind::GlobalOffsetY
            | HiddenArgKind::GlobalOffsetZ => write_val(dst, off, sz, 0),
            HiddenArgKind::GridDims => write_val(dst, off, sz, grid_dims),
            HiddenArgKind::DynamicLdsSize => write_val(dst, off, sz, u64::from(dynamic_lds_bytes)),
            HiddenArgKind::SharedBase => {
                let v = if sz == 8 {
                    apertures.0
                } else {
                    apertures.0 >> 32
                };
                write_val(dst, off, sz, v);
            }
            HiddenArgKind::PrivateBase => {
                let v = if sz == 8 {
                    apertures.1
                } else {
                    apertures.1 >> 32
                };
                write_val(dst, off, sz, v);
            }
            HiddenArgKind::Other => {}
        }
    }
}

pub fn pack_kernargs(meta: &KernelMetadata, arg_slices: &[&[u8]]) -> Result<Vec<u8>, RuntimeError> {
    let mut buf = vec![0u8; meta.kernarg_segment_size as usize];
    pack_kernargs_into(meta, arg_slices, &mut buf)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_hal::MockBackend;

    #[test]
    fn lazy_ptx_module_negative_caches_failed_kernel_compilation() {
        let mut ptx = String::from(".version 8.0\n.target sm_80\n.address_size 64\n\n");
        for i in 0..9 {
            ptx.push_str(&format!(
                ".visible .entry ok_k{i}(.param .u64 p) {{ ret; }}\n"
            ));
        }
        ptx.push_str(
            ".visible .entry broken_k(.param .u64 p) {\n  .reg .u32 %r0;\n  mov.u32 %r0, UNDEFINED_SYMBOL_XYZ;\n  ret;\n}\n",
        );

        let backend: Arc<dyn DeviceBackend> = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let compiler = Arc::new(Compiler::with_cache_dir(None).with_ir_only_fallback());
        let loaded = LoadedModule::load_shared(&backend, &compiler, 0, IsaTarget::Gfx942, ptx.as_bytes())
            .expect("lazy load_shared must succeed up-front");
        assert_eq!(loaded.lazy_kernel_count(), Some(10));

        let err1 = loaded
            .get_function("broken_k")
            .expect_err("broken_k must fail lowering");
        assert!(
            err1.to_string().contains("UNDEFINED_SYMBOL_XYZ"),
            "unexpected error: {err1}"
        );
        assert!(
            loaded
                .lazy
                .as_ref()
                .unwrap()
                .failed_kernels
                .lock()
                .unwrap()
                .contains_key("broken_k"),
            "broken_k failure must be negative-cached"
        );

        // Repeated lookup returns cached compile error immediately, while valid sibling compiles cleanly.
        let err2 = loaded
            .get_function("broken_k")
            .expect_err("cached broken_k must still fail");
        assert!(err2.to_string().contains("UNDEFINED_SYMBOL_XYZ"));
        let ok = loaded
            .get_function("ok_k0")
            .expect("valid sibling kernel in lazy module must compile");
        assert_eq!(ok.name, "ok_k0");
    }

    #[test]
    fn loaded_module_hides_wg256_companion_from_primary_map_and_registers_companion() {
        use amda_hal::{DeviceInfo, HalError, KernelDispatchPacket, QueueId, SignalId};

        struct HsacoMetaBackend {
            inner: MockBackend,
            devices: Vec<DeviceInfo>,
            hsaco_kernels: Mutex<HashMap<u64, Vec<(KernelHandle, KernelMetadata)>>>,
            dispatched: Mutex<Vec<(u64, u32)>>,
        }

        impl HsacoMetaBackend {
            fn new(isa: IsaTarget) -> Self {
                let inner = MockBackend::with_isa(isa);
                let mut devices = inner.devices().to_vec();
                for d in &mut devices {
                    d.backend_name = "hsaco-meta-test";
                }
                Self {
                    inner,
                    devices,
                    hsaco_kernels: Mutex::new(HashMap::new()),
                    dispatched: Mutex::new(Vec::new()),
                }
            }
        }

        impl DeviceBackend for HsacoMetaBackend {
            fn devices(&self) -> &[DeviceInfo] {
                &self.devices
            }
            fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, sz, al)
            }
            fn free_vram(&self, d: usize, ptr: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, ptr)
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
            fn create_queue(&self, d: usize, rs: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, rs)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, iv: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(iv)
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
            fn load_code_object(&self, _d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                let parsed = parse_hsaco(hsaco)
                    .map_err(|_| HalError::InvalidCodeObject("bad hsaco".to_owned()))?;
                let mut guard = self.hsaco_kernels.lock().unwrap();
                let obj_id = (guard.len() as u64) + 1;
                let entries = parsed
                    .kernels
                    .into_iter()
                    .enumerate()
                    .map(|(i, m)| (KernelHandle(obj_id * 1000 + (i as u64) + 1), m))
                    .collect();
                guard.insert(obj_id, entries);
                Ok(CodeObjectId(obj_id))
            }
            fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
                self.hsaco_kernels.lock().unwrap().remove(&obj.0);
                Ok(())
            }
            fn get_kernel(
                &self,
                obj: CodeObjectId,
                name: &str,
            ) -> Result<(KernelHandle, KernelMetadata), HalError> {
                self.hsaco_kernels
                    .lock()
                    .unwrap()
                    .get(&obj.0)
                    .and_then(|v| v.iter().find(|(_, m)| m.name == name).cloned())
                    .ok_or_else(|| HalError::KernelNotFound(name.to_owned()))
            }
            fn submit_aql_packet(&self, _q: QueueId, packet: &[u8; 64]) -> Result<(), HalError> {
                let pkt = KernelDispatchPacket::from_bytes(packet);
                self.dispatched
                    .lock()
                    .unwrap()
                    .push((pkt.kernel_object, pkt.private_segment_size));
                if pkt.completion_signal != 0 {
                    let _ = self.signal_store(SignalId(pkt.completion_signal), 0);
                }
                Ok(())
            }
        }

        if !amda_compiler::tier1_has_external_llvm() {
            return;
        }
        let mut ptx = String::from(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry heavy_reg_k(.param .u64 out_p) {\n\
               .reg .u64 %rd<3>;\n\
               .reg .f64 %fd<210>;\n\
               ld.param.u64 %rd0, [out_p];\n\
               cvta.to.global.u64 %rd1, %rd0;\n\
               ld.global.f64 %fd0, [%rd1];\n",
        );
        for idx in 1..205usize {
            let prev = idx - 1;
            ptx.push_str(&format!("  add.f64 %fd{idx}, %fd{prev}, %fd0;\n"));
        }
        ptx.push_str("  st.global.f64 [%rd1], %fd204;\n  ret;\n}\n");

        let compiler = Compiler::with_cache_dir(None);
        let art = compiler
            .compile_ptx_with_policy(&ptx, IsaTarget::Gfx942, TierPolicy::ForceTier1)
            .expect("Tier 1 compile heavy_reg_k");

        let meta_backend = Arc::new(HsacoMetaBackend::new(IsaTarget::Gfx942));
        let backend_dyn: Arc<dyn DeviceBackend> = meta_backend.clone();
        let rt = crate::Runtime::with_backend(backend_dyn);
        let ctx = rt.create_context(0).expect("create context");
        let loaded = ctx.load_module(&art.hsaco).expect("load heavy_reg_k HSACO");
        assert!(
            !loaded
                .kernels
                .keys()
                .any(|k| k.ends_with(WG256_SUFFIX) || k.ends_with(WARP_PACK64_SUFFIX)),
            "companion kernels must be hidden from primary user-visible kernels map: {:?}",
            loaded.kernels.keys().collect::<Vec<_>>()
        );
        let kf = loaded.get_function("heavy_reg_k").expect("heavy_reg_k");
        let (wg_h, wg_meta) = kf
            .wg256_companion(&*meta_backend)
            .expect("expected __amda_wg256 companion");
        assert_eq!(wg_meta.name, format!("heavy_reg_k{WG256_SUFFIX}"));
        assert_eq!(wg_meta.max_flat_workgroup_size, 256);

        let arg_ptr: u64 = 0x1000;
        let arg_bytes = arg_ptr.to_le_bytes();
        ctx.launch_kernel(&kf, [4, 1, 1], [64, 1, 1], 0, None, &[&arg_bytes])
            .expect("launch <= 256 threads");
        ctx.launch_kernel(&kf, [4, 1, 1], [512, 1, 1], 0, None, &[&arg_bytes])
            .expect("launch > 256 threads");

        let dispatches = meta_backend.dispatched.lock().unwrap().clone();
        assert_eq!(dispatches.len(), 2);
        assert_eq!(
            dispatches[0].0, wg_h.0,
            "<= 256-thread launch must select __amda_wg256 companion handle"
        );
        assert_eq!(
            dispatches[1].0, kf.handle.0,
            "> 256-thread launch must select primary 1,1024 handle"
        );
        ctx.unload_module(loaded).expect("unload module");
    }

    fn build_test_multi_arch_fatbin(entries_in: &[(u32, &str)]) -> Vec<u8> {
        let mut entries = Vec::new();
        for &(arch, ptx) in entries_in {
            let mut raw = ptx.as_bytes().to_vec();
            raw.push(0);
            let comp = amda_compiler::lz4_compress_block(&raw);
            let actual_len = comp.len();
            let pad_len = (8 - (actual_len % 8)) % 8;
            let padded_len = actual_len + pad_len;
            let mut hdr = [0u8; 64];
            hdr[0..2].copy_from_slice(&1u16.to_le_bytes()); // FATBIN_KIND_PTX
            hdr[2..4].copy_from_slice(&1u16.to_le_bytes());
            hdr[4..8].copy_from_slice(&64u32.to_le_bytes());
            hdr[8..16].copy_from_slice(&(padded_len as u64).to_le_bytes());
            hdr[16..20].copy_from_slice(&(actual_len as u32).to_le_bytes());
            hdr[28..32].copy_from_slice(&arch.to_le_bytes());
            hdr[40..48].copy_from_slice(&0x2000u64.to_le_bytes()); // LZ4
            hdr[56..64].copy_from_slice(&(raw.len() as u64).to_le_bytes());
            entries.extend_from_slice(&hdr);
            entries.extend_from_slice(&comp);
            entries.resize(entries.len() + pad_len, 0);
        }
        let mut fb = Vec::with_capacity(16 + entries.len());
        fb.extend_from_slice(&amda_compiler::fatbin::FATBIN_MAGIC.to_le_bytes());
        fb.extend_from_slice(&1u16.to_le_bytes());
        fb.extend_from_slice(&16u16.to_le_bytes());
        fb.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        fb.extend_from_slice(&entries);
        fb
    }

    #[test]
    fn target_aware_fatbin_selects_sm61_on_gfx1030_sm80_on_gfx1100_and_sm89_on_gfx942() {
        if std::env::var_os("AMDA_CUDA_ARCH").is_some() {
            return;
        }
        let mk_ptx = |sm: &str, val: u32| {
            format!(
                ".version 8.7\n.target {sm}\n.address_size 64\n\
                 .visible .entry which_arch(.param .u64 out_p) {{\n\
                   .reg .u64 %rd<2>;\n\
                   ld.param.u64 %rd0, [out_p];\n\
                   cvta.to.global.u64 %rd1, %rd0;\n\
                   st.global.u32 [%rd1], {val};\n\
                   ret;\n\
                 }}\n"
            )
        };
        let ptx61 = mk_ptx("sm_61", 61);
        let ptx80 = mk_ptx("sm_80", 80);
        let ptx89 = mk_ptx("sm_89", 89);
        let fb = build_test_multi_arch_fatbin(&[(61, &ptx61), (80, &ptx80), (89, &ptx89)]);

        for (isa, expected) in [
            (IsaTarget::Gfx1030, 61u32),
            (IsaTarget::Gfx1100, 80u32),
            (IsaTarget::Gfx942, 89u32),
            (IsaTarget::Gfx950, 89u32),
            (IsaTarget::Gfx1201, 89u32),
        ] {
            let backend: Arc<dyn DeviceBackend> = Arc::new(MockBackend::with_isa(isa));
            let rt = crate::Runtime::with_backend(backend);
            let ctx = rt.create_context(0).expect("ctx");
            let module = ctx.load_module(&fb).expect("load multi-arch fatbin");
            assert_eq!(module.ptx_arch, Some(expected as i32), "{isa}");
            let kf = module.get_function("which_arch").expect("which_arch");
            let d_out = ctx.alloc(4).expect("alloc");
            let arg = d_out.to_le_bytes();
            ctx.launch_kernel(&kf, [1, 1, 1], [1, 1, 1], 0, None, &[&arg])
                .expect("launch");
            ctx.synchronize().expect("sync");
            let mut raw = [0u8; 4];
            ctx.copy_dtoh(&mut raw, d_out).expect("dtoh");
            assert_eq!(u32::from_le_bytes(raw), expected, "wrong PTX arch executed on {isa}");
            ctx.free(d_out).expect("free");
            ctx.unload_module(module).expect("unload");
        }
    }

    #[test]
    fn multi_arch_fatbin_falls_back_from_unsupported_cluster_ops_both_eager_and_lazy() {
        if std::env::var_os("AMDA_CUDA_ARCH").is_some() {
            return;
        }
        // 1. `{sm_80, sm_100a}` fatbin where `sm_100a` uses unsupported multi-CTA cluster ops.
        let ptx80 = ".version 8.7\n.target sm_80\n.address_size 64\n\
            .visible .entry run_k(.param .u64 out_p) {\n\
              .reg .u64 %rd<2>;\n\
              ld.param.u64 %rd0, [out_p];\n\
              cvta.to.global.u64 %rd1, %rd0;\n\
              st.global.u32 [%rd1], 80;\n\
              ret;\n\
            }\n";
        let ptx100a_cluster = ".version 9.0\n.target sm_100a\n.address_size 64\n\
            .visible .entry run_k(.param .u64 out_p) .cluster_dim 2, 1, 1 {\n\
              .reg .u32 %r0;\n\
              .reg .u64 %rd<2>;\n\
              mov.u32 %r0, %cluster_ctarank;\n\
              clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes [0], [0];\n\
              ld.param.u64 %rd0, [out_p];\n\
              cvta.to.global.u64 %rd1, %rd0;\n\
              st.global.u32 [%rd1], %r0;\n\
              ret;\n\
            }\n";
        let fb_80_100a = build_test_multi_arch_fatbin(&[(100, ptx100a_cluster), (80, ptx80)]);

        // 2. `{sm_100a, sm_120a}` fatbin where `sm_100a` IS ranked higher than `sm_120a` (100 > 120)
        // and fails lowering due to `clusterlaunchcontrol` / `.cluster_dim 2, 1, 1`, forcing real
        // compile-error fallback to `sm_120a` on both eager and >8-kernel lazy paths!
        let ptx120a_ok = ".version 9.0\n.target sm_120a\n.address_size 64\n\
            .visible .entry run_k(.param .u64 out_p) {\n\
              .reg .u64 %rd<2>;\n\
              ld.param.u64 %rd0, [out_p];\n\
              cvta.to.global.u64 %rd1, %rd0;\n\
              st.global.u32 [%rd1], 120;\n\
              ret;\n\
            }\n";
        let fb_100a_120a =
            build_test_multi_arch_fatbin(&[(100, ptx100a_cluster), (120, ptx120a_ok)]);

        let mut lazy_100a = String::from(ptx100a_cluster);
        let mut lazy_120a = String::from(ptx120a_ok);
        for i in 0..10 {
            let stub = format!(".visible .entry extra_k{i}(.param .u64 p) {{ ret; }}\n");
            lazy_100a.push_str(&stub);
            lazy_120a.push_str(&stub);
        }
        let fb_lazy_100a_120a =
            build_test_multi_arch_fatbin(&[(100, &lazy_100a), (120, &lazy_120a)]);

        let backend: Arc<dyn DeviceBackend> = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = crate::Runtime::with_backend(backend);
        let ctx = rt.create_context(0).expect("ctx");

        for (fb, expected_val) in [
            (&fb_80_100a, 80u32),
            (&fb_100a_120a, 120u32),
            (&fb_lazy_100a_120a, 120u32),
        ] {
            let module = ctx.load_module(fb).expect("fatbin fallback must succeed");
            let kf = module.get_function("run_k").expect("run_k must compile via fallback");
            assert!(module.is_function_compiled("run_k"), "fallback compilation must be cached");
            let d_out = ctx.alloc(4).expect("alloc");
            let arg = d_out.to_le_bytes();
            ctx.launch_kernel(&kf, [1, 1, 1], [1, 1, 1], 0, None, &[&arg])
                .expect("launch fallback kernel");
            ctx.synchronize().expect("sync");
            let mut raw = [0u8; 4];
            ctx.copy_dtoh(&mut raw, d_out).expect("dtoh");
            assert_eq!(u32::from_le_bytes(raw), expected_val);
            ctx.free(d_out).expect("free");
            ctx.unload_module(module).expect("unload");
        }
    }

    #[test]
    fn fill_hidden_kernargs_populates_cov5_fields_and_respects_bounds() {
        use amda_elf::{HiddenArgKind, HiddenKernelArg, KernelExtraMetadata};
        let extra = KernelExtraMetadata {
            vgpr_count: 96,
            hidden_args: vec![
                HiddenKernelArg { offset: 0, size: 4, kind: HiddenArgKind::BlockCountX },
                HiddenKernelArg { offset: 4, size: 4, kind: HiddenArgKind::BlockCountY },
                HiddenKernelArg { offset: 8, size: 4, kind: HiddenArgKind::BlockCountZ },
                HiddenKernelArg { offset: 12, size: 2, kind: HiddenArgKind::GroupSizeX },
                HiddenKernelArg { offset: 14, size: 2, kind: HiddenArgKind::GroupSizeY },
                HiddenKernelArg { offset: 16, size: 2, kind: HiddenArgKind::GroupSizeZ },
                HiddenKernelArg { offset: 18, size: 2, kind: HiddenArgKind::RemainderX },
                HiddenKernelArg { offset: 20, size: 2, kind: HiddenArgKind::RemainderY },
                HiddenKernelArg { offset: 22, size: 2, kind: HiddenArgKind::RemainderZ },
                HiddenKernelArg { offset: 24, size: 2, kind: HiddenArgKind::GridDims },
                HiddenKernelArg { offset: 32, size: 8, kind: HiddenArgKind::GlobalOffsetX },
                HiddenKernelArg { offset: 40, size: 4, kind: HiddenArgKind::DynamicLdsSize },
                HiddenKernelArg { offset: 44, size: 4, kind: HiddenArgKind::SharedBase },
                HiddenKernelArg { offset: 48, size: 4, kind: HiddenArgKind::PrivateBase },
                HiddenKernelArg { offset: 96, size: 8, kind: HiddenArgKind::BlockCountX }, // out of bounds
            ],
        };
        let mut buf = vec![0xFFu8; 56];
        fill_hidden_kernargs(
            &extra,
            [17, 3, 1],
            [256, 2, 1],
            8192,
            (0x0000_0001_0000_0000, 0x0000_0002_0000_0000),
            &mut buf,
        );
        assert_eq!(u32::from_le_bytes(buf[0..4].try_into().unwrap()), 17);
        assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(buf[8..12].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(buf[12..14].try_into().unwrap()), 256);
        assert_eq!(u16::from_le_bytes(buf[14..16].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(buf[16..18].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(buf[18..20].try_into().unwrap()), 0);
        assert_eq!(u16::from_le_bytes(buf[20..22].try_into().unwrap()), 0);
        assert_eq!(u16::from_le_bytes(buf[22..24].try_into().unwrap()), 0);
        assert_eq!(u16::from_le_bytes(buf[24..26].try_into().unwrap()), 2);
        assert_eq!(u64::from_le_bytes(buf[32..40].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(buf[40..44].try_into().unwrap()), 8192);
        assert_eq!(u32::from_le_bytes(buf[44..48].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(buf[48..52].try_into().unwrap()), 2);
    }
}
