//! ISA-driven hardware feature discovery and device metadata (no SKU allowlists).

use amda_elf::IsaTarget;

/// Hardware capabilities derived directly from ISA architecture and KFD topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareFeatures {
    pub wave32: bool,
    pub wave64: bool,
    pub wmma: bool,
    pub mfma: bool,
    pub fp8: bool,
    pub bf16: bool,
    pub unified_memory: bool,
    pub lds_bytes_per_cu: u32,
    pub max_waves_per_cu: u32,
    pub compute_units: u32,
    pub wavefront_size: u32,
    pub num_xcc: u32,
    pub is_synthesized: bool,
}

impl HardwareFeatures {
    /// Derives architectural hardware features from `isa` and topology counts.
    pub const fn from_isa(isa: IsaTarget, compute_units: u32, unified_memory: bool) -> Self {
        let default_xcc = if matches!(isa, IsaTarget::Gfx942 | IsaTarget::Gfx950)
            && compute_units >= 64
        {
            8
        } else {
            1
        };
        match isa {
            IsaTarget::Gfx908 => Self {
                wave32: false,
                wave64: true,
                wmma: false,
                mfma: true,
                fp8: false,
                bf16: true,
                unified_memory,
                lds_bytes_per_cu: 65_536,
                max_waves_per_cu: 40,
                compute_units,
                wavefront_size: 64,
                num_xcc: default_xcc,
                is_synthesized: false,
            },
            IsaTarget::Gfx90a => Self {
                wave32: false,
                wave64: true,
                wmma: false,
                mfma: true,
                fp8: false,
                bf16: true,
                unified_memory,
                lds_bytes_per_cu: 65_536,
                max_waves_per_cu: 32,
                compute_units,
                wavefront_size: 64,
                num_xcc: default_xcc,
                is_synthesized: false,
            },
            IsaTarget::Gfx942 => Self {
                wave32: false,
                wave64: true,
                wmma: false,
                mfma: true,
                fp8: true,
                bf16: true,
                unified_memory,
                lds_bytes_per_cu: 65_536,
                max_waves_per_cu: 32,
                compute_units,
                wavefront_size: 64,
                num_xcc: default_xcc,
                is_synthesized: false,
            },
            IsaTarget::Gfx950 => Self {
                wave32: false,
                wave64: true,
                wmma: false,
                mfma: true,
                fp8: true,
                bf16: true,
                unified_memory,
                lds_bytes_per_cu: 163_840,
                max_waves_per_cu: 32,
                compute_units,
                wavefront_size: 64,
                num_xcc: default_xcc,
                is_synthesized: false,
            },
            IsaTarget::Gfx1030 => Self {
                wave32: true,
                wave64: true,
                wmma: false,
                mfma: false,
                fp8: false,
                bf16: false,
                unified_memory,
                lds_bytes_per_cu: 65_536,
                max_waves_per_cu: 32,
                compute_units,
                wavefront_size: 32,
                num_xcc: 1,
                is_synthesized: false,
            },
            IsaTarget::Gfx1100
            | IsaTarget::Gfx1101
            | IsaTarget::Gfx1102
            | IsaTarget::Gfx1103
            | IsaTarget::Gfx1150
            | IsaTarget::Gfx1151 => Self {
                wave32: true,
                wave64: true,
                wmma: true,
                mfma: false,
                fp8: false,
                bf16: true,
                unified_memory,
                lds_bytes_per_cu: 65_536,
                max_waves_per_cu: 32,
                compute_units,
                wavefront_size: 32,
                num_xcc: 1,
                is_synthesized: false,
            },
            IsaTarget::Gfx1200 | IsaTarget::Gfx1201 => Self {
                wave32: true,
                wave64: true,
                wmma: true,
                mfma: false,
                fp8: true,
                bf16: true,
                unified_memory,
                lds_bytes_per_cu: 65_536,
                max_waves_per_cu: 32,
                compute_units,
                wavefront_size: 32,
                num_xcc: 1,
                is_synthesized: false,
            },
        }
    }

    /// Derives the default CUDA compute capability `(major, minor)` for these hardware features:
    /// - `(8, 9)` (`sm_89`) on FP8 matrix-core targets (`gfx942`, `gfx950`, `gfx1200`, `gfx1201`)
    /// - `(8, 0)` (`sm_80`) on FP16/BF16 matrix-core targets (`gfx908`, `gfx90a`, `gfx1100`–`1151`)
    /// - `(6, 1)` (`sm_61`) on non-matrix-core `dp4a` targets (`gfx1030`, fixing #44)
    pub const fn default_cuda_compute_capability(&self) -> (i32, i32) {
        if (self.mfma || self.wmma) && self.fp8 {
            (8, 9)
        } else if self.mfma || self.wmma {
            (8, 0)
        } else {
            (6, 1)
        }
    }

    /// Returns the reported CUDA compute capability `(major, minor)` for this device,
    /// honoring an explicit `AMDA_CUDA_ARCH=61|70|75|80|86|89|90|100|120` override.
    pub fn reported_cuda_compute_capability(&self) -> (i32, i32) {
        if let Ok(raw) = std::env::var("AMDA_CUDA_ARCH") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return parse_cuda_arch_override(trimmed).unwrap_or((8, 9));
            }
        }
        self.default_cuda_compute_capability()
    }
}

/// Parses an explicit `AMDA_CUDA_ARCH` override (`61|70|75|80|86|87|89|90|100|103|120`,
/// with optional `sm_`/`compute_` prefix, `.` separator, or `a`/`f` architecture suffix).
pub fn parse_cuda_arch_override(raw: &str) -> Option<(i32, i32)> {
    let s = raw
        .trim()
        .trim_start_matches("sm_")
        .trim_start_matches("compute_")
        .trim_end_matches(['a', 'f']);
    match s {
        "61" | "6.1" => Some((6, 1)),
        "70" | "7.0" | "7" => Some((7, 0)),
        "75" | "7.5" => Some((7, 5)),
        "80" | "8.0" | "8" => Some((8, 0)),
        "86" | "8.6" => Some((8, 6)),
        "87" | "8.7" => Some((8, 7)),
        "89" | "8.9" => Some((8, 9)),
        "90" | "9.0" | "9" => Some((9, 0)),
        "100" | "10.0" | "10" => Some((10, 0)),
        "103" | "10.3" => Some((10, 3)),
        "120" | "12.0" | "12" => Some((12, 0)),
        _ => None,
    }
}

/// PCI identity before any visibility mask reorders the device list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciAddress {
    pub domain: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

/// Discovered AMD GPU device description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub index: usize,
    pub pci_address: Option<PciAddress>,
    pub uuid: Option<[u8; 16]>,
    pub name: String,
    pub isa: IsaTarget,
    pub raw_gfx_name: String,
    pub is_synthesized: bool,
    pub vram_bytes: u64,
    pub features: HardwareFeatures,
    pub backend_name: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_cuda_compute_capability_derives_from_hardware_features() {
        for isa in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1200,
            IsaTarget::Gfx1201,
        ] {
            let feat = HardwareFeatures::from_isa(isa, 64, false);
            assert_eq!(feat.default_cuda_compute_capability(), (8, 9), "{isa}");
        }
        for isa in [
            IsaTarget::Gfx908,
            IsaTarget::Gfx90a,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1101,
            IsaTarget::Gfx1102,
            IsaTarget::Gfx1103,
            IsaTarget::Gfx1150,
            IsaTarget::Gfx1151,
        ] {
            let feat = HardwareFeatures::from_isa(isa, 64, false);
            assert_eq!(feat.default_cuda_compute_capability(), (8, 0), "{isa}");
        }
        let rdna2 = HardwareFeatures::from_isa(IsaTarget::Gfx1030, 36, false);
        assert_eq!(rdna2.default_cuda_compute_capability(), (6, 1));
    }

    #[test]
    fn parse_cuda_arch_override_covers_sm61_to_sm120() {
        for (raw, expected) in [
            ("61", (6, 1)),
            ("sm_61", (6, 1)),
            ("70", (7, 0)),
            ("75", (7, 5)),
            ("80", (8, 0)),
            ("86", (8, 6)),
            ("87", (8, 7)),
            ("89", (8, 9)),
            ("90", (9, 0)),
            ("sm_90a", (9, 0)),
            ("100", (10, 0)),
            ("compute_100a", (10, 0)),
            ("103", (10, 3)),
            ("120", (12, 0)),
            ("sm_120a", (12, 0)),
        ] {
            assert_eq!(parse_cuda_arch_override(raw), Some(expected), "{raw}");
        }
        assert_eq!(parse_cuda_arch_override("unknown"), None);
    }
}
