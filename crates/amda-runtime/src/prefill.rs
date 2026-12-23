//! Native gfx1201 prefill entry points. Only exact, validated GGML launch
//! layouts can reuse their packed argument block. All other launches use PTX.
use crate::{Context, KernelFunction, LoadedModule};
use amda_compiler::ggml_prefill::Module;
use amda_elf::{IsaTarget, KernelMetadata};
use std::sync::OnceLock;

const Q: &str = "_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb";
const K: &str = "_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb";

/// One loaded object per module and device context. Q and K share an object.
#[derive(Default)]
pub(crate) struct Tables {
    modules: [OnceLock<Option<LoadedModule>>; Module::ALL.len()],
}

impl Tables {
    pub fn get(&self, ctx: &Context, module: Module, symbol: &str) -> Option<&KernelFunction> {
        if !amda_compiler::aot_enabled() {
            return None;
        }
        self.modules[module as usize]
            .get_or_init(|| {
                let image = module.lookup(ctx.device_info().isa)?;
                ctx.load_module(&image).ok()
            })
            .as_ref()?
            .kernels
            .get(symbol)
    }

    pub fn unload(self, ctx: &Context) {
        for slot in self.modules {
            if let Some(Some(module)) = slot.into_inner() {
                let _ = ctx.unload_module(module);
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct Spec {
    pub module: Module,
    pub symbol: &'static str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

fn layout(meta: &KernelMetadata, sizes: &[u32]) -> bool {
    let mut offset = 0u32;
    meta.args.len() == sizes.len()
        && meta.args.iter().zip(sizes).all(|(arg, &size)| {
            // The two-float rope_corr_dims at offset 196 is only 4-byte aligned.
            let align = match size {
                8 if offset == 196 => 4,
                1 => 1,
                4 | 12 | 16 => 4,
                _ => 8,
            };
            offset = offset.next_multiple_of(align);
            let ok = arg.size == size && arg.offset == offset;
            offset += size;
            ok
        })
}

struct Args<'a>(&'a [u8]);
impl Args<'_> {
    fn word(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.0[off..off + 4].try_into().unwrap())
    }
    fn wide(&self, off: usize) -> u64 {
        u64::from_le_bytes(self.0[off..off + 8].try_into().unwrap())
    }
}

fn rotary(a: &Args<'_>, key: bool, grid: [u32; 3], block: [u32; 3]) -> bool {
    // Single sample, NeoX pairs, 128 rotary dimensions, broadcast weights.
    // Q can alias X. K writes one row per token using 64-bit row indices.
    let rows = a.word(20);
    let heads = grid[0];
    let theta = f32::from_bits(a.word(204));
    if block != [64, 1, 1]
        || grid[1] != rows
        || grid[2] != 1
        || !(16..=65535).contains(&rows)
        || a.word(16) != 128
        || a.word(24) != 1
        || a.word(168) != 128
        || a.0[244..247] != [1, 0, 0]
        || a.word(188) != 0
        || a.wide(208) != 0
        || !theta.is_finite()
        || theta <= 0.0
        || !(1..=256).contains(&heads)
        || a.wide(32) != 128
        || a.wide(56) != 128
        || a.wide(40) != u64::from(heads) * 128
        || a.wide(64) != u64::from(heads) * 128
        || ![0, 8, 88, 176].iter().all(|&off| a.wide(off) != 0)
        || a.0[120..168].chunks_exact(12).enumerate().any(|(i, div)| {
            let expected = if i == 0 { [1u32, 7, 128] } else { [1, 0, 1] };
            div.chunks_exact(4)
                .zip(expected)
                .any(|(v, x)| v != x.to_le_bytes())
        })
    {
        return false;
    }
    if key {
        a.wide(232) != 0 && a.word(240) >= heads * 128 && a.word(240) <= i32::MAX as u32
    } else {
        a.wide(232) == 0 && a.word(240) == 0
    }
}

pub(crate) fn select(
    isa: IsaTarget,
    meta: &KernelMetadata,
    raw: &[u8],
    grid: [u32; 3],
    block: [u32; 3],
) -> Option<Spec> {
    if isa != IsaTarget::Gfx1201 {
        return None;
    }
    let a = Args(raw);
    match meta.name.as_str() {
        Q | K
            if raw.len() == 248
                && layout(
                    meta,
                    &[
                        8, 8, 4, 4, 4, 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 8, 12, 12, 12, 12, 4, 8, 4, 4,
                        4, 8, 4, 8, 16, 8, 4, 1, 1, 1,
                    ],
                ) =>
        {
            let key = meta.name == K;
            if !rotary(&a, key, grid, block)
                || std::env::var_os("AMDA_DISABLE_NATIVE_ROTARY").is_some()
            {
                return None;
            }
            Some(Spec {
                module: Module::Rotary,
                symbol: if key {
                    "amda_rotary_key"
                } else {
                    "amda_rotary_query"
                },
                grid,
                block: [32, 1, 1],
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotary_accepts_only_supported_prefill() {
        let mut b = [0u8; 248];
        for (off, x) in [
            (0, 1u32),
            (8, 1),
            (16, 128),
            (20, 512),
            (24, 1),
            (32, 128),
            (40, 2048),
            (56, 128),
            (64, 2048),
            (88, 1),
            (120, 1),
            (124, 7),
            (128, 128),
            (132, 1),
            (140, 1),
            (144, 1),
            (152, 1),
            (156, 1),
            (164, 1),
            (168, 128),
            (176, 1),
            (204, 0.8f32.to_bits()),
            (244, 1),
        ] {
            b[off..off + 4].copy_from_slice(&x.to_le_bytes());
        }
        let ok = |bytes: &[u8], key| rotary(&Args(bytes), key, [16, 512, 1], [64, 1, 1]);
        assert!(ok(&b, false));
        assert!(!ok(&b, true));
        for i in [20, 24, 32, 40, 56, 64, 128, 168, 188, 208, 232, 244, 245] {
            let mut bad = b;
            bad[i] ^= 1;
            assert!(!ok(&bad, false));
        }
        b[232] = 1;
        b[240..244].copy_from_slice(&2048u32.to_le_bytes());
        assert!(ok(&b, true));
        assert!(!ok(&b, false));
        assert!(!rotary(&Args(&b), true, [16, 1, 1], [64, 1, 1]));
        b[204..208].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(!ok(&b, true));
    }
}
