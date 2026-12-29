//! Lazy Wave64 softmax dispatch interception for unmodified PyTorch CUDA kernels.
//!
//! Matches contiguous forward softmax kernels (never log-softmax, masked, backward, spatial, or
//! mixed-dtype variants) and inspects [`KernelMetadata::args`] dynamically so both `i32` and `i64`
//! scalar signatures decode safely with transparent PTX fallback on any mismatch.

use crate::module::{LoadedModule, MmvqNativeEntry};
use amda_elf::KernelMetadata;

/// Element dtype supported by `AMDA_SOFTMAX_W64_MODULE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftmaxW64Dtype {
    Bf16,
    F16,
    F32,
}

/// Decoded Wave64 softmax kernel launch parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoftmaxW64Launch {
    pub dtype: SoftmaxW64Dtype,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; 24],
}

/// Device-loaded `AMDA_SOFTMAX_W64_MODULE` handle table.
pub struct SoftmaxW64NativeTable {
    pub module: LoadedModule,
    pub bf16: MmvqNativeEntry,
    pub f16: MmvqNativeEntry,
    pub f32: MmvqNativeEntry,
}

impl SoftmaxW64NativeTable {
    pub fn from_module(module: LoadedModule) -> Option<Self> {
        let pick = |name: &str| {
            let k = module.kernels.get(name)?;
            Some(MmvqNativeEntry {
                handle: k.handle,
                metadata: k.metadata.clone(),
            })
        };
        let bf16 = pick(amda_compiler::SOFTMAX_W64_BF16_KERNEL_NAME)?;
        let f16 = pick(amda_compiler::SOFTMAX_W64_F16_KERNEL_NAME)?;
        let f32 = pick(amda_compiler::SOFTMAX_W64_F32_KERNEL_NAME)?;
        Some(Self {
            module,
            bf16,
            f16,
            f32,
        })
    }

    pub fn entry(&self, dtype: SoftmaxW64Dtype) -> &MmvqNativeEntry {
        match dtype {
            SoftmaxW64Dtype::Bf16 => &self.bf16,
            SoftmaxW64Dtype::F16 => &self.f16,
            SoftmaxW64Dtype::F32 => &self.f32,
        }
    }
}

fn read_u64_arg(raw: &[u8], offset: u32, size: u32) -> Option<u64> {
    if size != 8 {
        return None;
    }
    let start = offset as usize;
    let end = start.checked_add(8)?;
    let bytes: [u8; 8] = raw.get(start..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn read_int_arg(raw: &[u8], offset: u32, size: u32) -> Option<i64> {
    let start = offset as usize;
    match size {
        4 => {
            let end = start.checked_add(4)?;
            let bytes: [u8; 4] = raw.get(start..end)?.try_into().ok()?;
            Some(i64::from(i32::from_le_bytes(bytes)))
        }
        8 => {
            let end = start.checked_add(8)?;
            let bytes: [u8; 8] = raw.get(start..end)?.try_into().ok()?;
            Some(i64::from_le_bytes(bytes))
        }
        _ => None,
    }
}

/// Parses one Itanium type token (`f` or `S_` or `S<digits>_`) at the start of `s`.
fn take_simple_type_token(s: &str) -> Option<(&str, &str)> {
    if let Some(rest) = s.strip_prefix('f') {
        return Some(("f", rest));
    }
    if let Some(rest) = s.strip_prefix("S_") {
        return Some(("S_", rest));
    }
    if let Some(after_s) = s.strip_prefix('S') {
        let digits_len = after_s
            .bytes()
            .take_while(|b| b.is_ascii_digit())
            .count();
        if digits_len > 0 && after_s.as_bytes().get(digits_len) == Some(&b'_') {
            let total = 1 + digits_len + 1;
            return Some((&s[..total], &s[total..]));
        }
    }
    None
}

fn infer_dtype_from_token(sym: &str, tok: &str) -> Option<SoftmaxW64Dtype> {
    let has_bf16 = sym.contains("8BFloat16");
    let has_half = sym.contains("4Half");
    if tok == "f" {
        if has_bf16 || has_half {
            return None;
        }
        Some(SoftmaxW64Dtype::F32)
    } else if tok.starts_with('S') {
        match (has_bf16, has_half) {
            (true, false) => Some(SoftmaxW64Dtype::Bf16),
            (false, true) => Some(SoftmaxW64Dtype::F16),
            _ => None,
        }
    } else {
        None
    }
}

fn parse_same_dtype_ptr_pair(tail: &str) -> Option<(&str, &str)> {
    let after_p = tail.strip_prefix('P')?;
    let (tok1, rest1) = take_simple_type_token(after_p)?;
    let after_pk = rest1.strip_prefix("PK")?;
    let (tok2, rest2) = take_simple_type_token(after_pk)?;
    if tok1 != tok2 {
        return None;
    }
    Some((tok1, rest2))
}

fn is_int_type_char(c: u8) -> bool {
    matches!(c, b'i' | b'l' | b'x')
}

fn pack_launch(
    dtype: SoftmaxW64Dtype,
    dst: u64,
    src: u64,
    rows: u32,
    cols: u32,
) -> SoftmaxW64Launch {
    let mut kernarg = [0u8; 24];
    kernarg[0..8].copy_from_slice(&dst.to_le_bytes());
    kernarg[8..16].copy_from_slice(&src.to_le_bytes());
    kernarg[16..20].copy_from_slice(&rows.to_le_bytes());
    kernarg[20..24].copy_from_slice(&cols.to_le_bytes());
    SoftmaxW64Launch {
        dtype,
        grid_dim: [rows.div_ceil(4), 1, 1],
        block_dim: [amda_compiler::SOFTMAX_W64_BLOCK_THREADS, 1, 1],
        kernarg,
    }
}

/// Decodes a PyTorch contiguous forward softmax launch into a Wave64 softmax dispatch, or `None`
/// to fall back transparently to the original PTX kernel.
pub fn decode_pytorch_softmax_w64_launch(
    meta: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    raw_kernarg: &[u8],
) -> Option<SoftmaxW64Launch> {
    let name = meta.name.as_str();
    if block_dim[0] == 0
        || name.contains("LogSoftMax")
        || name.contains("Backward")
        || name.contains("SpatialSoftMax")
    {
        return None;
    }
    let ev_pos = name.rfind("Ev")?;
    let tail = &name[ev_pos + 2..];

    let is_cunn_fwd = (name.contains("23cunn_SoftMaxForwardFast")
        || name.contains("19cunn_SoftMaxForward")
        || name.contains("22cunn_SoftMaxForwardReg")
        || name.contains("23cunn_SoftMaxForwardSmem"))
        && (name.contains("22SoftMaxForwardEpilogue")
            || name.contains("29SoftMaxForwardWithMulEpilogue"));

    if is_cunn_fwd {
        let (tok, rest) = parse_same_dtype_ptr_pair(tail)?;
        if rest.len() != 1 || !is_int_type_char(rest.as_bytes()[0]) {
            return None;
        }
        let dtype = infer_dtype_from_token(name, tok)?;
        if meta.args.len() != 3 || grid_dim[0] == 0 || grid_dim[1] != 1 || grid_dim[2] != 1 {
            return None;
        }
        let dst = read_u64_arg(raw_kernarg, meta.args[0].offset, meta.args[0].size)?;
        let src = read_u64_arg(raw_kernarg, meta.args[1].offset, meta.args[1].size)?;
        let cols = read_int_arg(raw_kernarg, meta.args[2].offset, meta.args[2].size)?;
        if dst == 0 || src == 0 || !(1..=4096).contains(&cols) {
            return None;
        }
        return Some(pack_launch(dtype, dst, src, grid_dim[0], cols as u32));
    }

    if name.contains("20softmax_warp_forward") && name[..ev_pos].contains("Lb0ELb0E") {
        let (tok, rest) = parse_same_dtype_ptr_pair(tail)?;
        let rb = rest.as_bytes();
        if rb.len() < 3
            || !is_int_type_char(rb[0])
            || !is_int_type_char(rb[1])
            || !is_int_type_char(rb[2])
        {
            return None;
        }
        let dtype = infer_dtype_from_token(name, tok)?;
        if meta.args.len() < 5 {
            return None;
        }
        let dst = read_u64_arg(raw_kernarg, meta.args[0].offset, meta.args[0].size)?;
        let src = read_u64_arg(raw_kernarg, meta.args[1].offset, meta.args[1].size)?;
        let batch_size = read_int_arg(raw_kernarg, meta.args[2].offset, meta.args[2].size)?;
        let stride = read_int_arg(raw_kernarg, meta.args[3].offset, meta.args[3].size)?;
        let cols = read_int_arg(raw_kernarg, meta.args[4].offset, meta.args[4].size)?;
        if meta.args.len() >= 6 && meta.args[5].size == 8 {
            let mask_ptr = read_u64_arg(raw_kernarg, meta.args[5].offset, meta.args[5].size)?;
            if mask_ptr != 0 {
                return None;
            }
        }
        if dst == 0
            || src == 0
            || batch_size <= 0
            || batch_size > i64::from(u32::MAX)
            || !(1..=4096).contains(&cols)
            || stride != cols
        {
            return None;
        }
        return Some(pack_launch(dtype, dst, src, batch_size as u32, cols as u32));
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_elf::{KernelArgMetadata, ValueKind};

    fn meta(name: &str, sizes: &[u32]) -> KernelMetadata {
        let mut off = 0u32;
        let args = sizes
            .iter()
            .enumerate()
            .map(|(i, &sz)| {
                let align = sz.min(8);
                off = off.next_multiple_of(align);
                let a = KernelArgMetadata {
                    name: format!("a{i}"),
                    offset: off,
                    size: sz,
                    value_kind: if sz == 8 && i < 2 {
                        ValueKind::GlobalBuffer
                    } else {
                        ValueKind::ByValue
                    },
                };
                off += sz;
                a
            })
            .collect();
        KernelMetadata {
            name: name.to_owned(),
            symbol: format!("{name}.kd"),
            kernarg_segment_size: off,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 1024,
            args,
        }
    }

    #[test]
    fn decodes_all_five_pytorch_forward_softmax_variants_and_rejects_unsafe() {
        let pack_cunn_i32 = |dst: u64, src: u64, cols: i32| {
            let mut b = vec![0u8; 20];
            b[0..8].copy_from_slice(&dst.to_le_bytes());
            b[8..16].copy_from_slice(&src.to_le_bytes());
            b[16..20].copy_from_slice(&cols.to_le_bytes());
            b
        };
        let pack_cunn_i64 = |dst: u64, src: u64, cols: i64| {
            let mut b = vec![0u8; 24];
            b[0..8].copy_from_slice(&dst.to_le_bytes());
            b[8..16].copy_from_slice(&src.to_le_bytes());
            b[16..24].copy_from_slice(&cols.to_le_bytes());
            b
        };

        // 1. cunn_SoftMaxForward bf16 (i32 and i64)
        let bf16_sym = "_ZN2at6native19cunn_SoftMaxForwardILi4EN3c108BFloat16EfS2_NS0_22SoftMaxForwardEpilogueEEEvPS2_PKS2_i";
        let d = decode_pytorch_softmax_w64_launch(
            &meta(bf16_sym, &[8, 8, 4]),
            [2048, 1, 1],
            [1024, 1, 1],
            &pack_cunn_i32(0x1000, 0x2000, 2048),
        )
        .unwrap();
        assert_eq!(d.dtype, SoftmaxW64Dtype::Bf16);
        assert_eq!(d.grid_dim, [512, 1, 1]);
        assert_eq!(d.block_dim, [256, 1, 1]);

        let bf16_i64 = "_ZN2at6native23cunn_SoftMaxForwardSmemILi4EN3c108BFloat16EfS2_NS0_22SoftMaxForwardEpilogueElEEvPS2_PKS2_l";
        let d = decode_pytorch_softmax_w64_launch(
            &meta(bf16_i64, &[8, 8, 8]),
            [5, 1, 1],
            [512, 1, 1],
            &pack_cunn_i64(0x1000, 0x2000, 1024),
        )
        .unwrap();
        assert_eq!(d.dtype, SoftmaxW64Dtype::Bf16);
        assert_eq!(d.grid_dim, [2, 1, 1]);

        // 2. cunn_SoftMaxForwardFast bf16
        let fast_sym = "_ZN2at6native23cunn_SoftMaxForwardFastILi4EN3c108BFloat16EfS2_NS0_29SoftMaxForwardWithMulEpilogueEEEvPS2_PKS2_i";
        assert_eq!(
            decode_pytorch_softmax_w64_launch(
                &meta(fast_sym, &[8, 8, 4]),
                [8, 1, 1],
                [256, 1, 1],
                &pack_cunn_i32(0x1000, 0x2000, 512),
            )
            .unwrap()
            .dtype,
            SoftmaxW64Dtype::Bf16
        );

        // 3. cunn_SoftMaxForwardReg Half
        let reg_sym = "_ZN2at6native22cunn_SoftMaxForwardRegIN3c104HalfEfS2_NS0_22SoftMaxForwardEpilogueEiLi8EEEvPS2_PKS2_i";
        assert_eq!(
            decode_pytorch_softmax_w64_launch(
                &meta(reg_sym, &[8, 8, 4]),
                [16, 1, 1],
                [256, 1, 1],
                &pack_cunn_i32(0x1000, 0x2000, 777),
            )
            .unwrap()
            .dtype,
            SoftmaxW64Dtype::F16
        );

        // 4. cunn_SoftMaxForward f32
        let f32_sym = "_ZN2at6native19cunn_SoftMaxForwardILi4EfffNS0_22SoftMaxForwardEpilogueEEEvPfPKfi";
        assert_eq!(
            decode_pytorch_softmax_w64_launch(
                &meta(f32_sym, &[8, 8, 4]),
                [4, 1, 1],
                [256, 1, 1],
                &pack_cunn_i32(0x1000, 0x2000, 1024),
            )
            .unwrap()
            .dtype,
            SoftmaxW64Dtype::F32
        );

        // 5. softmax_warp_forward (null mask accepted, non-null rejected)
        let warp_sym = "_ZN2at6native12_GLOBAL__N_120softmax_warp_forwardIN3c108BFloat16ES3_fLi10ELb0ELb0ELi32EEEvPS3_PKS3_iiiPKbib";
        let mut wka = vec![0u8; 40];
        wka[0..8].copy_from_slice(&0x1000u64.to_le_bytes());
        wka[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
        wka[16..20].copy_from_slice(&64i32.to_le_bytes());
        wka[20..24].copy_from_slice(&1024i32.to_le_bytes());
        wka[24..28].copy_from_slice(&1024i32.to_le_bytes());
        // offset 32 (8-byte aligned) is mask pointer = 0
        assert!(decode_pytorch_softmax_w64_launch(
            &meta(warp_sym, &[8, 8, 4, 4, 4, 8, 4, 1]),
            [16, 1, 1],
            [32, 4, 1],
            &wka,
        )
        .is_some());
        wka[32..40].copy_from_slice(&0x3000u64.to_le_bytes());
        assert!(decode_pytorch_softmax_w64_launch(
            &meta(warp_sym, &[8, 8, 4, 4, 4, 8, 4, 1]),
            [16, 1, 1],
            [32, 4, 1],
            &wka,
        )
        .is_none());
        // stride != cols rejected
        wka[32..40].fill(0);
        wka[20..24].copy_from_slice(&1032i32.to_le_bytes());
        assert!(decode_pytorch_softmax_w64_launch(
            &meta(warp_sym, &[8, 8, 4, 4, 4, 8, 4, 1]),
            [16, 1, 1],
            [32, 4, 1],
            &wka,
        )
        .is_none());

        // Negative cases: LogSoftMax, Lb1ELb0E, Lb0ELb1E, mixed dtype, cols > 4096, SpatialSoftMax
        let log_sym = "_ZN2at6native19cunn_SoftMaxForwardILi4EN3c108BFloat16EfS2_NS0_25LogSoftMaxForwardEpilogueEEEvPS2_PKS2_i";
        assert!(decode_pytorch_softmax_w64_launch(&meta(log_sym, &[8, 8, 4]), [8, 1, 1], [256, 1, 1], &pack_cunn_i32(0x1000, 0x2000, 128)).is_none());
        let warp_log = warp_sym.replace("Lb0ELb0E", "Lb1ELb0E");
        assert!(decode_pytorch_softmax_w64_launch(&meta(&warp_log, &[8, 8, 4, 4, 4]), [16, 1, 1], [32, 4, 1], &wka[..28]).is_none());
        let warp_mask = warp_sym.replace("Lb0ELb0E", "Lb0ELb1E");
        assert!(decode_pytorch_softmax_w64_launch(&meta(&warp_mask, &[8, 8, 4, 4, 4]), [16, 1, 1], [32, 4, 1], &wka[..28]).is_none());
        let mixed_sym = "_ZN2at6native19cunn_SoftMaxForwardILi4EN3c108BFloat16EffNS0_22SoftMaxForwardEpilogueEEEvPfPKS2_i";
        assert!(decode_pytorch_softmax_w64_launch(&meta(mixed_sym, &[8, 8, 4]), [8, 1, 1], [256, 1, 1], &pack_cunn_i32(0x1000, 0x2000, 128)).is_none());
        assert!(decode_pytorch_softmax_w64_launch(&meta(bf16_sym, &[8, 8, 4]), [8, 1, 1], [256, 1, 1], &pack_cunn_i32(0x1000, 0x2000, 4097)).is_none());
        let spatial = bf16_sym.replace("cunn_SoftMaxForward", "cunn_SpatialSoftMaxForward");
        assert!(decode_pytorch_softmax_w64_launch(&meta(&spatial, &[8, 8, 4]), [8, 1, 1], [256, 1, 1], &pack_cunn_i32(0x1000, 0x2000, 128)).is_none());
    }
}
