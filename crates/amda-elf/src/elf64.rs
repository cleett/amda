//! AMDGPU HSACO ELF64 constants, target ISA enumeration, parser, and builder.

use crate::descriptor::AmdhsaKernelDescriptor;
use crate::error::ElfError;
use crate::metadata::{decode_amdhsa_metadata_with_extras, encode_amdhsa_metadata, KernelMetadata};
use core::fmt;

/// ELF identification magic (`\x7FELF`).
pub const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
/// ELF64 class (`EI_CLASS`).
pub const EI_CLASS_64: u8 = 2;
/// Little-endian data encoding (`EI_DATA`).
pub const EI_DATA_LSB: u8 = 1;
/// AMDGPU HSA OS ABI identifier (`ELFOSABI_AMDGPU_HSA`).
pub const ELFOSABI_AMDGPU_HSA: u8 = 64;
/// AMDGPU HSA ABI version v2 (Code Object v4/v5).
pub const ELFABIVERSION_AMDGPU_HSA_V4: u8 = 2;
/// Relocatable object ELF type (`ET_REL`).
pub const ET_REL: u16 = 1;
/// Executable ELF type (`ET_EXEC`).
pub const ET_EXEC: u16 = 2;
/// Shared object / relocatable code object ELF type (`ET_DYN`).
pub const ET_DYN: u16 = 3;
/// ELF machine architecture for AMD64 / x86-64 (`EM_X86_64`).
pub const EM_X86_64: u16 = 62;
/// ELF machine architecture for ARM64 / AArch64 (`EM_AARCH64`).
pub const EM_AARCH64: u16 = 183;
/// ELF machine architecture for AMD GPUs (`EM_AMDGPU`).
pub const EM_AMDGPU: u16 = 224;

/// Program header type: loadable segment.
pub const PT_LOAD: u32 = 1;
/// Program header type: dynamic linking tables.
pub const PT_DYNAMIC: u32 = 2;
/// Program header type: auxiliary note information.
pub const PT_NOTE: u32 = 4;

/// Program header flags.
pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;

/// Section header types.
pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_STRTAB: u32 = 3;
pub const SHT_DYNAMIC: u32 = 6;
pub const SHT_NOTE: u32 = 7;
pub const SHT_NOBITS: u32 = 8;
pub const SHT_DYNSYM: u32 = 11;

/// Special section index: undefined symbol (`SHN_UNDEF`).
pub const SHN_UNDEF: u16 = 0;

/// ELF symbol bindings (`ELF64_ST_BIND`).
pub const STB_LOCAL: u8 = 0;
pub const STB_GLOBAL: u8 = 1;
pub const STB_WEAK: u8 = 2;
pub const STB_GNU_UNIQUE: u8 = 10;

/// Section header flags.
pub const SHF_WRITE: u64 = 1;
pub const SHF_ALLOC: u64 = 2;
pub const SHF_EXECINSTR: u64 = 4;

/// Note type for MsgPack-encoded `amdhsa` metadata (`NT_AMDGPU_METADATA`).
pub const NT_AMDGPU_METADATA: u32 = 32;

/// Mask isolating `EF_AMDGPU_MACH_*` in `e_flags`.
pub const EF_AMDGPU_MACH_MASK: u32 = 0x00ff;

pub const EF_AMDGPU_MACH_AMDGCN_GFX908: u32 = 0x030;
pub const EF_AMDGPU_MACH_AMDGCN_GFX90A: u32 = 0x03f;
pub const EF_AMDGPU_MACH_AMDGCN_GFX942: u32 = 0x04c;
pub const EF_AMDGPU_MACH_AMDGCN_GFX950: u32 = 0x04f;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1030: u32 = 0x036;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1100: u32 = 0x041;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1101: u32 = 0x046;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1102: u32 = 0x047;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1103: u32 = 0x044;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1150: u32 = 0x043;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1151: u32 = 0x04a;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1152: u32 = 0x055;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1153: u32 = 0x058;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1200: u32 = 0x048;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1201: u32 = 0x04e;

const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_SHDR_SIZE: usize = 64;

/// Supported AMDGPU ISA generations across CDNA and RDNA families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IsaTarget {
    /// CDNA1 (Instinct MI100)
    Gfx908,
    /// CDNA2 (Instinct MI200 series)
    Gfx90a,
    /// CDNA3 (Instinct MI300 / MI325 series)
    Gfx942,
    /// CDNA4 (Instinct MI350 / MI355 series)
    Gfx950,
    /// RDNA2 (Radeon RX 6800/6900)
    Gfx1030,
    /// RDNA3 (Radeon RX 7900 XT/XTX)
    Gfx1100,
    /// RDNA3 (Radeon RX 7700/7800 XT)
    Gfx1101,
    /// RDNA3 (Radeon RX 7600)
    Gfx1102,
    /// RDNA3 APU (Radeon 780M — Phoenix / Hawk Point)
    Gfx1103,
    /// RDNA3.5 APU (Radeon 880M/890M — Strix Point)
    Gfx1150,
    /// RDNA3.5 High-Memory APU (Radeon 8060S — 128 GB Strix Halo)
    Gfx1151,
    /// RDNA4 (Radeon RX 9060 XT)
    Gfx1200,
    /// RDNA4 (Radeon RX 9070 XT)
    Gfx1201,
}

impl IsaTarget {
    /// Complete list of supported canonical [`IsaTarget`] variants.
    pub const ALL: &'static [Self] = &[
        Self::Gfx908,
        Self::Gfx90a,
        Self::Gfx942,
        Self::Gfx950,
        Self::Gfx1030,
        Self::Gfx1100,
        Self::Gfx1101,
        Self::Gfx1102,
        Self::Gfx1103,
        Self::Gfx1150,
        Self::Gfx1151,
        Self::Gfx1200,
        Self::Gfx1201,
    ];

    /// Maps an `e_flags` machine code into an [`IsaTarget`].
    pub fn from_elf_flags(flags: u32) -> Result<Self, ElfError> {
        match flags & EF_AMDGPU_MACH_MASK {
            EF_AMDGPU_MACH_AMDGCN_GFX908 => Ok(Self::Gfx908),
            EF_AMDGPU_MACH_AMDGCN_GFX90A => Ok(Self::Gfx90a),
            EF_AMDGPU_MACH_AMDGCN_GFX942 => Ok(Self::Gfx942),
            EF_AMDGPU_MACH_AMDGCN_GFX950 => Ok(Self::Gfx950),
            EF_AMDGPU_MACH_AMDGCN_GFX1030 => Ok(Self::Gfx1030),
            EF_AMDGPU_MACH_AMDGCN_GFX1100 => Ok(Self::Gfx1100),
            EF_AMDGPU_MACH_AMDGCN_GFX1101 => Ok(Self::Gfx1101),
            EF_AMDGPU_MACH_AMDGCN_GFX1102 => Ok(Self::Gfx1102),
            EF_AMDGPU_MACH_AMDGCN_GFX1103 => Ok(Self::Gfx1103),
            EF_AMDGPU_MACH_AMDGCN_GFX1150 => Ok(Self::Gfx1150),
            EF_AMDGPU_MACH_AMDGCN_GFX1151
            | EF_AMDGPU_MACH_AMDGCN_GFX1152
            | EF_AMDGPU_MACH_AMDGCN_GFX1153 => Ok(Self::Gfx1151),
            EF_AMDGPU_MACH_AMDGCN_GFX1200 => Ok(Self::Gfx1200),
            EF_AMDGPU_MACH_AMDGCN_GFX1201 => Ok(Self::Gfx1201),
            _ => Err(ElfError::UnsupportedIsa(flags)),
        }
    }

    /// Converts this target into its `EF_AMDGPU_MACH_*` ELF `e_flags` value.
    pub const fn to_elf_flags(self) -> u32 {
        match self {
            Self::Gfx908 => EF_AMDGPU_MACH_AMDGCN_GFX908,
            Self::Gfx90a => EF_AMDGPU_MACH_AMDGCN_GFX90A,
            Self::Gfx942 => EF_AMDGPU_MACH_AMDGCN_GFX942,
            Self::Gfx950 => EF_AMDGPU_MACH_AMDGCN_GFX950,
            Self::Gfx1030 => EF_AMDGPU_MACH_AMDGCN_GFX1030,
            Self::Gfx1100 => EF_AMDGPU_MACH_AMDGCN_GFX1100,
            Self::Gfx1101 => EF_AMDGPU_MACH_AMDGCN_GFX1101,
            Self::Gfx1102 => EF_AMDGPU_MACH_AMDGCN_GFX1102,
            Self::Gfx1103 => EF_AMDGPU_MACH_AMDGCN_GFX1103,
            Self::Gfx1150 => EF_AMDGPU_MACH_AMDGCN_GFX1150,
            Self::Gfx1151 => EF_AMDGPU_MACH_AMDGCN_GFX1151,
            Self::Gfx1200 => EF_AMDGPU_MACH_AMDGCN_GFX1200,
            Self::Gfx1201 => EF_AMDGPU_MACH_AMDGCN_GFX1201,
        }
    }

    /// Canonical LLVM/ROCm target triple CPU string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gfx908 => "gfx908",
            Self::Gfx90a => "gfx90a",
            Self::Gfx942 => "gfx942",
            Self::Gfx950 => "gfx950",
            Self::Gfx1030 => "gfx1030",
            Self::Gfx1100 => "gfx1100",
            Self::Gfx1101 => "gfx1101",
            Self::Gfx1102 => "gfx1102",
            Self::Gfx1103 => "gfx1103",
            Self::Gfx1150 => "gfx1150",
            Self::Gfx1151 => "gfx1151",
            Self::Gfx1200 => "gfx1200",
            Self::Gfx1201 => "gfx1201",
        }
    }

    /// Parses a canonical target string (case-insensitive) such as `"gfx1100"` or `"gfx942"`.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Result<Self, ElfError> {
        <Self as core::str::FromStr>::from_str(s)
    }
}

impl core::str::FromStr for IsaTarget {
    type Err = ElfError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gfx908" => Ok(Self::Gfx908),
            "gfx90a" => Ok(Self::Gfx90a),
            "gfx940" | "gfx941" | "gfx942" => Ok(Self::Gfx942),
            "gfx950" => Ok(Self::Gfx950),
            "gfx1030" | "gfx1031" | "gfx1032" | "gfx1033" | "gfx1034" | "gfx1035" | "gfx1036" => {
                Ok(Self::Gfx1030)
            }
            "gfx1100" => Ok(Self::Gfx1100),
            "gfx1101" => Ok(Self::Gfx1101),
            "gfx1102" => Ok(Self::Gfx1102),
            "gfx1103" => Ok(Self::Gfx1103),
            "gfx1150" => Ok(Self::Gfx1150),
            "gfx1151" | "gfx1152" | "gfx1153" => Ok(Self::Gfx1151),
            "gfx1200" => Ok(Self::Gfx1200),
            "gfx1201" => Ok(Self::Gfx1201),
            _ => Err(ElfError::UnsupportedIsa(0)),
        }
    }
}

impl IsaTarget {
    /// Default wavefront width: `32` on RDNA (`gfx10xx/11xx/12xx`), `64` on CDNA (`gfx9xx`).
    pub const fn native_wave_size(self) -> u32 {
        match self {
            Self::Gfx908 | Self::Gfx90a | Self::Gfx942 | Self::Gfx950 => 64,
            Self::Gfx1030
            | Self::Gfx1100
            | Self::Gfx1101
            | Self::Gfx1102
            | Self::Gfx1103
            | Self::Gfx1150
            | Self::Gfx1151
            | Self::Gfx1200
            | Self::Gfx1201 => 32,
        }
    }

    /// Returns `true` for CDNA datacenter targets (`gfx9xx`).
    pub const fn is_cdna(self) -> bool {
        matches!(
            self,
            Self::Gfx908 | Self::Gfx90a | Self::Gfx942 | Self::Gfx950
        )
    }

    /// Returns `true` for RDNA targets (`gfx10xx/11xx/12xx`).
    pub const fn is_rdna(self) -> bool {
        !self.is_cdna()
    }

    /// Returns `true` for integrated unified-memory RDNA3 / RDNA3.5 APU targets.
    pub const fn is_apu(self) -> bool {
        matches!(self, Self::Gfx1103 | Self::Gfx1150 | Self::Gfx1151)
    }

    /// Returns `true` for RDNA3 / RDNA3.5 (`GFX11`) targets.
    pub const fn is_gfx11_family(self) -> bool {
        matches!(
            self,
            Self::Gfx1100
                | Self::Gfx1101
                | Self::Gfx1102
                | Self::Gfx1103
                | Self::Gfx1150
                | Self::Gfx1151
        )
    }

    /// Returns `true` for RDNA4 (`GFX12`) targets.
    pub const fn is_gfx12_family(self) -> bool {
        matches!(self, Self::Gfx1200 | Self::Gfx1201)
    }
}

impl fmt::Display for IsaTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parsed view of an ELF64 section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElfSection {
    /// Section name resolved from `.shstrtab`.
    pub name: String,
    /// `sh_type`.
    pub sh_type: u32,
    /// `sh_flags`.
    pub sh_flags: u64,
    /// Virtual address (`sh_addr`).
    pub addr: u64,
    /// File offset (`sh_offset`).
    pub offset: u64,
    /// Raw section contents.
    pub data: Vec<u8>,
}

/// Parsed AMDGPU HSACO ELF64 code object image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HsacoImage {
    /// Target ISA decoded from `e_flags`.
    pub isa: IsaTarget,
    /// Decoded `amdhsa.kernels` metadata records from `PT_NOTE` / `.note`.
    pub kernels: Vec<KernelMetadata>,
    /// Parallel auxiliary COv4/COv5 metadata (`.vgpr_count` and `hidden_*` implicit args).
    pub kernel_extras: Vec<crate::metadata::KernelExtraMetadata>,
    /// Decoded 64-byte `amdhsa_kernel_descriptor_t` entries from `.rodata` (if present).
    pub kernel_descriptors: Vec<AmdhsaKernelDescriptor>,
    /// Parsed ELF sections.
    pub sections: Vec<ElfSection>,
    /// Optional serialized AMDA IR payload from the `.amda.ir` section.
    pub amda_ir_payload: Option<Vec<u8>>,
}

impl HsacoImage {
    /// Returns whether the image contains bytes in its machine-code section.
    pub fn has_machine_code(&self) -> bool {
        self.sections
            .iter()
            .any(|section| section.name == ".text" && !section.data.is_empty())
    }

    /// Recognizes the exact layout used by the old interpreter fallback builder.
    /// An actual no-op kernel can have this layout too, so callers must inspect its IR
    /// before treating it as a failed compilation.
    pub fn has_legacy_placeholder_layout(&self) -> bool {
        let expected_sections = [
            ("", SHT_NULL, 0),
            (".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR),
            (".rodata", SHT_PROGBITS, SHF_ALLOC),
            (".note", SHT_NOTE, 0),
            (".amda.ir", SHT_PROGBITS, 0),
            (".shstrtab", SHT_STRTAB, 0),
        ];
        if self.kernels.is_empty()
            || self.amda_ir_payload.is_none()
            || self.kernel_descriptors.len() != self.kernels.len()
            || !self
                .sections
                .iter()
                .map(|section| (section.name.as_str(), section.sh_type, section.sh_flags))
                .eq(expected_sections)
        {
            return false;
        }

        let text = &self.sections[1].data;
        let groups = text.chunks(64);
        let endpgm = s_endpgm_bytes(self.isa);
        if text.len() % 64 != endpgm.len() || groups.len() != self.kernels.len() {
            return false;
        }

        for (index, ((code, meta), descriptor)) in groups
            .zip(&self.kernels)
            .zip(&self.kernel_descriptors)
            .enumerate()
        {
            if !code.starts_with(&endpgm) || code[endpgm.len()..].iter().any(|&byte| byte != 0) {
                return false;
            }
            let expected = AmdhsaKernelDescriptor::new(
                self.isa,
                8,
                16,
                meta.group_segment_fixed_size,
                meta.kernarg_segment_size,
                (index * 64) as i64,
            );
            if *descriptor != expected {
                return false;
            }
        }
        true
    }
}

/// Parses an AMDGPU HSACO ELF64 byte image, validating ELF headers and decoding `.note` metadata.
pub fn parse_hsaco(bytes: &[u8]) -> Result<HsacoImage, ElfError> {
    if bytes.len() < ELF64_EHDR_SIZE {
        return Err(ElfError::Truncated);
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(ElfError::InvalidMagic);
    }
    if bytes[4] != EI_CLASS_64 || bytes[5] != EI_DATA_LSB {
        return Err(ElfError::UnsupportedClass);
    }

    let machine = read_u16_le(bytes, 18)?;
    if machine != EM_AMDGPU {
        return Err(ElfError::UnsupportedMachine(machine));
    }

    let e_phoff = read_u64_le(bytes, 32)? as usize;
    let e_shoff = read_u64_le(bytes, 40)? as usize;
    let e_flags = read_u32_le(bytes, 48)?;
    let e_phentsize = usize::from(read_u16_le(bytes, 54)?);
    let e_phnum = usize::from(read_u16_le(bytes, 56)?);
    let e_shentsize = usize::from(read_u16_le(bytes, 58)?);
    let e_shnum = usize::from(read_u16_le(bytes, 60)?);
    let e_shstrndx = usize::from(read_u16_le(bytes, 62)?);

    let isa = IsaTarget::from_elf_flags(e_flags)?;

    // Parse program headers and locate PT_NOTE if present.
    let mut kernels: Option<ParsedNoteMetadata> = None;
    if e_phnum > 0 {
        if e_phentsize < ELF64_PHDR_SIZE {
            return Err(ElfError::Truncated);
        }
        for i in 0..e_phnum {
            let off = e_phoff
                .checked_add(i.checked_mul(e_phentsize).ok_or(ElfError::OutOfBounds)?)
                .ok_or(ElfError::OutOfBounds)?;
            let end = off.checked_add(ELF64_PHDR_SIZE).ok_or(ElfError::OutOfBounds)?;
            if end > bytes.len() {
                return Err(ElfError::OutOfBounds);
            }
            let p_type = read_u32_le(bytes, off)?;
            if p_type == PT_NOTE {
                let p_offset = read_u64_le(bytes, off + 8)? as usize;
                let p_filesz = read_u64_le(bytes, off + 32)? as usize;
                let note_end = p_offset.checked_add(p_filesz).ok_or(ElfError::OutOfBounds)?;
                if note_end > bytes.len() {
                    return Err(ElfError::OutOfBounds);
                }
                if let Some(parsed) = parse_note_segment(&bytes[p_offset..note_end])? {
                    kernels = Some(parsed);
                }
            }
        }
    }

    // Parse section headers.
    let mut raw_sections = Vec::with_capacity(e_shnum);
    if e_shnum > 0 {
        if e_shentsize < ELF64_SHDR_SIZE {
            return Err(ElfError::Truncated);
        }
        for i in 0..e_shnum {
            let off = e_shoff
                .checked_add(i.checked_mul(e_shentsize).ok_or(ElfError::OutOfBounds)?)
                .ok_or(ElfError::OutOfBounds)?;
            let end = off.checked_add(ELF64_SHDR_SIZE).ok_or(ElfError::OutOfBounds)?;
            if end > bytes.len() {
                return Err(ElfError::OutOfBounds);
            }
            let sh_name = read_u32_le(bytes, off)?;
            let sh_type = read_u32_le(bytes, off + 4)?;
            let sh_flags = read_u64_le(bytes, off + 8)?;
            let sh_addr = read_u64_le(bytes, off + 16)?;
            let sh_offset = read_u64_le(bytes, off + 24)?;
            let sh_size = read_u64_le(bytes, off + 32)?;

            let data = if sh_type == SHT_NULL || sh_type == SHT_NOBITS || sh_size == 0 {
                Vec::new()
            } else {
                let start = sh_offset as usize;
                let size = sh_size as usize;
                let sec_end = start.checked_add(size).ok_or(ElfError::OutOfBounds)?;
                if sec_end > bytes.len() {
                    return Err(ElfError::OutOfBounds);
                }
                bytes[start..sec_end].to_vec()
            };

            raw_sections.push((sh_name, sh_type, sh_flags, sh_addr, sh_offset, data));
        }
    }

    let shstrtab = raw_sections
        .get(e_shstrndx)
        .map(|s| s.5.clone())
        .unwrap_or_default();

    let mut sections = Vec::with_capacity(raw_sections.len());
    let mut amda_ir_payload = None;
    let mut kernel_descriptors = Vec::new();

    for (sh_name, sh_type, sh_flags, sh_addr, sh_offset, data) in raw_sections {
        let name = read_c_string(&shstrtab, sh_name as usize);
        if (kernels.is_none() || name == ".note.amda") && sh_type == SHT_NOTE {
            if let Some(parsed) = parse_note_segment(&data)? {
                kernels = Some(parsed);
            }
        }
        if name == ".amda.ir" && !data.is_empty() {
            amda_ir_payload = Some(data.clone());
        }
        if name == ".rodata" && !data.is_empty() && (data.len() % 64) == 0 {
            for chunk in data.chunks_exact(64) {
                let arr: &[u8; 64] = chunk.try_into().expect("64-byte chunk");
                kernel_descriptors.push(AmdhsaKernelDescriptor::from_bytes(arr));
            }
        }
        sections.push(ElfSection {
            name,
            sh_type,
            sh_flags,
            addr: sh_addr,
            offset: sh_offset,
            data,
        });
    }

    let (kernels, kernel_extras) = kernels.ok_or(ElfError::MissingMetadata)?;

    Ok(HsacoImage {
        isa,
        kernels,
        kernel_extras,
        kernel_descriptors,
        sections,
        amda_ir_payload,
    })
}

/// Builds a valid little-endian ELF64 `ET_DYN`/`EM_AMDGPU` HSACO image.
///
/// Delegates to [`build_hsaco_with_rodata`] with no `.rodata` kernel descriptor section.
pub fn build_hsaco(
    isa: IsaTarget,
    kernels: &[KernelMetadata],
    code_bytes: &[u8],
    amda_ir_payload: Option<&[u8]>,
) -> Vec<u8> {
    build_hsaco_with_rodata(isa, kernels, None, code_bytes, amda_ir_payload)
}

/// Builds a valid little-endian ELF64 `ET_DYN`/`EM_AMDGPU` HSACO image with an optional
/// `.rodata` section carrying 64-byte [`AmdhsaKernelDescriptor`] records.
///
/// Keeps section headers (`e_shoff`) at the end of the image so total ELF extent equals
/// `e_shoff + e_shnum * e_shentsize`.
pub fn build_hsaco_with_rodata(
    isa: IsaTarget,
    kernels: &[KernelMetadata],
    rodata_bytes: Option<&[u8]>,
    code_bytes: &[u8],
    amda_ir_payload: Option<&[u8]>,
) -> Vec<u8> {
    let fallback_endpgm = s_endpgm_bytes(isa);
    let text_data = if code_bytes.is_empty() {
        &fallback_endpgm[..]
    } else {
        code_bytes
    };
    build_hsaco_image(isa, kernels, rodata_bytes, text_data, amda_ir_payload)
}

/// Builds an HSACO containing serialized AMDA IR for interpretation, with no machine code.
/// The empty `.text` section makes this artifact unsuitable for GPU execution.
pub fn build_ir_only_hsaco(
    isa: IsaTarget,
    kernels: &[KernelMetadata],
    ir_payload: &[u8],
) -> Vec<u8> {
    build_hsaco_image(isa, kernels, None, &[], Some(ir_payload))
}

fn s_endpgm_bytes(isa: IsaTarget) -> [u8; 4] {
    // Only RDNA3/RDNA3.5/RDNA4 (GFX11/GFX12) renumbered SOPP `s_endpgm` to `0xBFB0_0000`;
    // CDNA (GFX9) and RDNA2 (`Gfx1030`) both encode `s_endpgm` as `0xBF81_0000`.
    if isa.is_gfx11_family() || isa.is_gfx12_family() {
        0xBFB0_0000u32.to_le_bytes()
    } else {
        0xBF81_0000u32.to_le_bytes()
    }
}

fn build_hsaco_image(
    isa: IsaTarget,
    kernels: &[KernelMetadata],
    rodata_bytes: Option<&[u8]>,
    text_data: &[u8],
    amda_ir_payload: Option<&[u8]>,
) -> Vec<u8> {
    let msgpack = encode_amdhsa_metadata(kernels);
    let note_bytes = build_amdgpu_note(&msgpack);

    let has_rodata = rodata_bytes.is_some_and(|b| !b.is_empty());
    let has_ir = amda_ir_payload.is_some_and(|b| !b.is_empty());

    let mut shstrtab = Vec::new();
    let idx_null = push_shstr(&mut shstrtab, "");
    let idx_text = push_shstr(&mut shstrtab, ".text");
    let idx_rodata = if has_rodata {
        Some(push_shstr(&mut shstrtab, ".rodata"))
    } else {
        None
    };
    let idx_note = push_shstr(&mut shstrtab, ".note");
    let idx_amda_ir = if has_ir {
        Some(push_shstr(&mut shstrtab, ".amda.ir"))
    } else {
        None
    };
    let idx_shstrtab = push_shstr(&mut shstrtab, ".shstrtab");

    let num_phdrs: u16 = if has_rodata { 3 } else { 2 };
    let num_shdrs: u16 = 4 + u16::from(has_rodata) + u16::from(has_ir);
    let shstrndx: u16 = num_shdrs - 1;

    let phoff = ELF64_EHDR_SIZE;
    let headers_end = phoff + (num_phdrs as usize) * ELF64_PHDR_SIZE;

    let text_offset = align_up(headers_end, 16);
    let text_vaddr: u64 = 0x1000;

    let mut cursor = text_offset + text_data.len();

    let rodata_layout = if let Some(rdata) = rodata_bytes.filter(|b| !b.is_empty()) {
        let off = align_up(cursor, 64);
        let vaddr = align_up_u64(text_vaddr + (text_data.len() as u64), 0x1000);
        cursor = off + rdata.len();
        Some((off, vaddr, rdata))
    } else {
        None
    };

    let note_offset = align_up(cursor, 8);
    cursor = note_offset + note_bytes.len();

    let ir_offset = if has_ir {
        let off = align_up(cursor, 8);
        cursor = off + amda_ir_payload.unwrap().len();
        Some(off)
    } else {
        None
    };

    let shstrtab_offset = align_up(cursor, 4);
    cursor = shstrtab_offset + shstrtab.len();

    let shoff = align_up(cursor, 8);
    let total_size = shoff + (num_shdrs as usize) * ELF64_SHDR_SIZE;

    let mut out = vec![0u8; total_size];

    // ELF64 Header (64 bytes)
    out[0..4].copy_from_slice(&ELF_MAGIC);
    out[4] = EI_CLASS_64;
    out[5] = EI_DATA_LSB;
    out[6] = 1; // EV_CURRENT
    out[7] = ELFOSABI_AMDGPU_HSA;
    out[8] = ELFABIVERSION_AMDGPU_HSA_V4;
    write_u16_le(&mut out, 16, ET_DYN);
    write_u16_le(&mut out, 18, EM_AMDGPU);
    write_u32_le(&mut out, 20, 1); // EV_CURRENT
    write_u64_le(&mut out, 24, text_vaddr); // e_entry
    write_u64_le(&mut out, 32, phoff as u64);
    write_u64_le(&mut out, 40, shoff as u64);
    write_u32_le(&mut out, 48, isa.to_elf_flags());
    write_u16_le(&mut out, 52, ELF64_EHDR_SIZE as u16);
    write_u16_le(&mut out, 54, ELF64_PHDR_SIZE as u16);
    write_u16_le(&mut out, 56, num_phdrs);
    write_u16_le(&mut out, 58, ELF64_SHDR_SIZE as u16);
    write_u16_le(&mut out, 60, num_shdrs);
    write_u16_le(&mut out, 62, shstrndx);

    // Program Header 0: PT_LOAD for .text
    write_phdr(
        &mut out[phoff..phoff + ELF64_PHDR_SIZE],
        PT_LOAD,
        PF_R | PF_X,
        text_offset as u64,
        text_vaddr,
        text_data.len() as u64,
        text_data.len() as u64,
        0x1000,
    );

    let mut next_ph_idx = 1usize;
    if let Some((roff, rvaddr, rdata)) = rodata_layout {
        let ph = phoff + next_ph_idx * ELF64_PHDR_SIZE;
        write_phdr(
            &mut out[ph..ph + ELF64_PHDR_SIZE],
            PT_LOAD,
            PF_R,
            roff as u64,
            rvaddr,
            rdata.len() as u64,
            rdata.len() as u64,
            0x1000,
        );
        next_ph_idx += 1;
    }

    // Last Program Header: PT_NOTE for .note
    let ph_note = phoff + next_ph_idx * ELF64_PHDR_SIZE;
    write_phdr(
        &mut out[ph_note..ph_note + ELF64_PHDR_SIZE],
        PT_NOTE,
        PF_R,
        note_offset as u64,
        0,
        note_bytes.len() as u64,
        note_bytes.len() as u64,
        4,
    );

    // Section payloads
    out[text_offset..text_offset + text_data.len()].copy_from_slice(text_data);
    if let Some((roff, _, rdata)) = rodata_layout {
        out[roff..roff + rdata.len()].copy_from_slice(rdata);
    }
    out[note_offset..note_offset + note_bytes.len()].copy_from_slice(&note_bytes);
    if let (Some(off), Some(payload)) = (ir_offset, amda_ir_payload) {
        if !payload.is_empty() {
            out[off..off + payload.len()].copy_from_slice(payload);
        }
    }
    out[shstrtab_offset..shstrtab_offset + shstrtab.len()].copy_from_slice(&shstrtab);

    // Section Headers
    let mut sh_idx = 0usize;
    // 0: SHT_NULL
    write_shdr(
        &mut out[shoff..shoff + ELF64_SHDR_SIZE],
        idx_null,
        SHT_NULL,
        0,
        0,
        0,
        0,
        1,
    );
    sh_idx += 1;

    // 1: .text
    let off = shoff + sh_idx * ELF64_SHDR_SIZE;
    write_shdr(
        &mut out[off..off + ELF64_SHDR_SIZE],
        idx_text,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        text_vaddr,
        text_offset as u64,
        text_data.len() as u64,
        16,
    );
    sh_idx += 1;

    // Optional .rodata
    if let (Some(name_idx), Some((roff, rvaddr, rdata))) = (idx_rodata, rodata_layout) {
        let off = shoff + sh_idx * ELF64_SHDR_SIZE;
        write_shdr(
            &mut out[off..off + ELF64_SHDR_SIZE],
            name_idx,
            SHT_PROGBITS,
            SHF_ALLOC,
            rvaddr,
            roff as u64,
            rdata.len() as u64,
            64,
        );
        sh_idx += 1;
    }

    // .note
    let off = shoff + sh_idx * ELF64_SHDR_SIZE;
    write_shdr(
        &mut out[off..off + ELF64_SHDR_SIZE],
        idx_note,
        SHT_NOTE,
        0,
        0,
        note_offset as u64,
        note_bytes.len() as u64,
        4,
    );
    sh_idx += 1;

    // Optional .amda.ir
    if let (Some(name_idx), Some(sec_off), Some(payload)) = (idx_amda_ir, ir_offset, amda_ir_payload)
    {
        let off = shoff + sh_idx * ELF64_SHDR_SIZE;
        write_shdr(
            &mut out[off..off + ELF64_SHDR_SIZE],
            name_idx,
            SHT_PROGBITS,
            0,
            0,
            sec_off as u64,
            payload.len() as u64,
            8,
        );
        sh_idx += 1;
    }

    // Last: .shstrtab
    let off = shoff + sh_idx * ELF64_SHDR_SIZE;
    write_shdr(
        &mut out[off..off + ELF64_SHDR_SIZE],
        idx_shstrtab,
        SHT_STRTAB,
        0,
        0,
        shstrtab_offset as u64,
        shstrtab.len() as u64,
        1,
    );

    out
}

/// Appends non-alloc `.note.amda` (carrying AMDA `KernelMetadata`) and optional `.amda.ir`
/// sections onto an already-linked `ld.lld` ELF64 HSACO without altering any `PT_LOAD` segment,
/// `SHF_ALLOC` section virtual address (`sh_addr`), `.rodata` constant pool, or `.symtab`/`.dynsym`.
pub fn append_amda_sections_to_hsaco(
    llvm_hsaco: &[u8],
    kernels: &[KernelMetadata],
    amda_ir_payload: Option<&[u8]>,
) -> Option<Vec<u8>> {
    if llvm_hsaco.len() < ELF64_EHDR_SIZE || llvm_hsaco[0..4] != ELF_MAGIC {
        return None;
    }
    let e_shoff = read_u64_le(llvm_hsaco, 40).ok()? as usize;
    let e_shentsize = read_u16_le(llvm_hsaco, 58).ok()? as usize;
    let e_shnum = read_u16_le(llvm_hsaco, 60).ok()? as usize;
    let e_shstrndx = read_u16_le(llvm_hsaco, 62).ok()? as usize;
    if e_shnum == 0 || e_shentsize != ELF64_SHDR_SIZE || e_shstrndx >= e_shnum {
        return None;
    }
    let sh_table_end = e_shoff.checked_add(e_shnum.checked_mul(ELF64_SHDR_SIZE)?)?;
    if sh_table_end > llvm_hsaco.len() {
        return None;
    }

    let mut orig_shdrs: Vec<[u8; ELF64_SHDR_SIZE]> = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let off = e_shoff + i * ELF64_SHDR_SIZE;
        let mut sh = [0u8; ELF64_SHDR_SIZE];
        sh.copy_from_slice(&llvm_hsaco[off..off + ELF64_SHDR_SIZE]);
        orig_shdrs.push(sh);
    }

    let shstr_hdr = &orig_shdrs[e_shstrndx];
    let shstr_off = read_u64_le(shstr_hdr, 24).ok()? as usize;
    let shstr_len = read_u64_le(shstr_hdr, 32).ok()? as usize;
    let shstr_end = shstr_off.checked_add(shstr_len)?;
    if shstr_end > llvm_hsaco.len() {
        return None;
    }

    let mut shstrtab = llvm_hsaco[shstr_off..shstr_end].to_vec();
    if shstrtab.is_empty() {
        shstrtab.push(0);
    }
    let push_name = |buf: &mut Vec<u8>, s: &str| -> u32 {
        let idx = buf.len() as u32;
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        idx
    };

    let msgpack = encode_amdhsa_metadata(kernels);
    let note_bytes = build_amdgpu_note(&msgpack);
    let idx_note_amda = push_name(&mut shstrtab, ".note.amda");
    let has_ir = amda_ir_payload.is_some_and(|b| !b.is_empty());
    let idx_amda_ir = has_ir.then(|| push_name(&mut shstrtab, ".amda.ir"));

    let mut out = llvm_hsaco.to_vec();
    while (out.len() & 3) != 0 {
        out.push(0);
    }
    let note_offset = out.len();
    out.extend_from_slice(&note_bytes);

    let ir_offset = if let Some(payload) = amda_ir_payload.filter(|b| !b.is_empty()) {
        while (out.len() & 7) != 0 {
            out.push(0);
        }
        let off = out.len();
        out.extend_from_slice(payload);
        Some((off, payload.len()))
    } else {
        None
    };

    let new_shstr_off = out.len();
    out.extend_from_slice(&shstrtab);
    while (out.len() & 7) != 0 {
        out.push(0);
    }
    let new_shoff = out.len();

    write_u64_le(&mut orig_shdrs[e_shstrndx], 24, new_shstr_off as u64);
    write_u64_le(&mut orig_shdrs[e_shstrndx], 32, shstrtab.len() as u64);

    let extra_secs = 1 + usize::from(ir_offset.is_some());
    let new_shnum = e_shnum.checked_add(extra_secs)?;
    if new_shnum > usize::from(u16::MAX) {
        return None;
    }

    out.resize(new_shoff + new_shnum * ELF64_SHDR_SIZE, 0);
    for (i, sh) in orig_shdrs.iter().enumerate() {
        let dst = new_shoff + i * ELF64_SHDR_SIZE;
        out[dst..dst + ELF64_SHDR_SIZE].copy_from_slice(sh);
    }

    let mut cur_idx = e_shnum;
    {
        let dst = new_shoff + cur_idx * ELF64_SHDR_SIZE;
        write_shdr(
            &mut out[dst..dst + ELF64_SHDR_SIZE],
            idx_note_amda,
            SHT_NOTE,
            0,
            0,
            note_offset as u64,
            note_bytes.len() as u64,
            4,
        );
        cur_idx += 1;
    }
    if let (Some(name_idx), Some((sec_off, sec_len))) = (idx_amda_ir, ir_offset) {
        let dst = new_shoff + cur_idx * ELF64_SHDR_SIZE;
        write_shdr(
            &mut out[dst..dst + ELF64_SHDR_SIZE],
            name_idx,
            SHT_PROGBITS,
            0,
            0,
            sec_off as u64,
            sec_len as u64,
            8,
        );
    }

    write_u64_le(&mut out, 40, new_shoff as u64);
    write_u16_le(&mut out, 60, new_shnum as u16);
    Some(out)
}

fn build_amdgpu_note(desc: &[u8]) -> Vec<u8> {
    const NAME: &[u8] = b"AMDGPU\0";
    let namesz = NAME.len() as u32;
    let descsz = desc.len() as u32;
    let padded_name = align_up(NAME.len(), 4);
    let padded_desc = align_up(desc.len(), 4);

    let mut note = vec![0u8; 12 + padded_name + padded_desc];
    write_u32_le(&mut note, 0, namesz);
    write_u32_le(&mut note, 4, descsz);
    write_u32_le(&mut note, 8, NT_AMDGPU_METADATA);
    note[12..12 + NAME.len()].copy_from_slice(NAME);
    note[12 + padded_name..12 + padded_name + desc.len()].copy_from_slice(desc);
    note
}

type ParsedNoteMetadata = (
    Vec<KernelMetadata>,
    Vec<crate::metadata::KernelExtraMetadata>,
);

fn parse_note_segment(note: &[u8]) -> Result<Option<ParsedNoteMetadata>, ElfError> {
    let mut pos = 0usize;
    while pos + 12 <= note.len() {
        let namesz = read_u32_le(note, pos)? as usize;
        let descsz = read_u32_le(note, pos + 4)? as usize;
        let n_type = read_u32_le(note, pos + 8)?;
        pos += 12;

        let name_aligned = align_up(namesz, 4);
        let desc_aligned = align_up(descsz, 4);

        let name_end = pos.checked_add(namesz).ok_or(ElfError::OutOfBounds)?;
        let desc_start = pos.checked_add(name_aligned).ok_or(ElfError::OutOfBounds)?;
        let desc_end = desc_start.checked_add(descsz).ok_or(ElfError::OutOfBounds)?;
        let next_pos = desc_start
            .checked_add(desc_aligned)
            .ok_or(ElfError::OutOfBounds)?;

        if desc_end > note.len() {
            return Err(ElfError::Truncated);
        }

        let name_slice = &note[pos..name_end];
        let trimmed_name = name_slice.strip_suffix(b"\0").unwrap_or(name_slice);
        if n_type == NT_AMDGPU_METADATA && trimmed_name == b"AMDGPU" {
            let parsed = decode_amdhsa_metadata_with_extras(&note[desc_start..desc_end])?;
            return Ok(Some(parsed));
        }

        pos = next_pos.min(note.len());
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn write_phdr(
    dst: &mut [u8],
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    write_u32_le(dst, 0, p_type);
    write_u32_le(dst, 4, p_flags);
    write_u64_le(dst, 8, p_offset);
    write_u64_le(dst, 16, p_vaddr);
    write_u64_le(dst, 24, p_vaddr); // p_paddr
    write_u64_le(dst, 32, p_filesz);
    write_u64_le(dst, 40, p_memsz);
    write_u64_le(dst, 48, p_align);
}

#[allow(clippy::too_many_arguments)]
fn write_shdr(
    dst: &mut [u8],
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_addralign: u64,
) {
    write_u32_le(dst, 0, sh_name);
    write_u32_le(dst, 4, sh_type);
    write_u64_le(dst, 8, sh_flags);
    write_u64_le(dst, 16, sh_addr);
    write_u64_le(dst, 24, sh_offset);
    write_u64_le(dst, 32, sh_size);
    write_u32_le(dst, 40, 0); // sh_link
    write_u32_le(dst, 44, 0); // sh_info
    write_u64_le(dst, 48, sh_addralign);
    write_u64_le(dst, 56, 0); // sh_entsize
}

fn push_shstr(tab: &mut Vec<u8>, s: &str) -> u32 {
    let idx = tab.len() as u32;
    tab.extend_from_slice(s.as_bytes());
    tab.push(0);
    idx
}

fn read_c_string(tab: &[u8], offset: usize) -> String {
    if offset >= tab.len() {
        return String::new();
    }
    let slice = &tab[offset..];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

const fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, ElfError> {
    let slice = buf.get(off..off + 2).ok_or(ElfError::Truncated)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, ElfError> {
    let slice = buf.get(off..off + 4).ok_or(ElfError::Truncated)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, ElfError> {
    let slice = buf.get(off..off + 8).ok_or(ElfError::Truncated)?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn write_u16_le(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32_le(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64_le(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

const ELF64_DYN_SIZE: usize = 16;
const ELF64_SYM_SIZE: usize = 24;
const SHN_XINDEX: usize = 0xFFFF;
const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const DT_STRTAB: i64 = 5;
const DT_STRSZ: i64 = 10;
const STT_SECTION: u8 = 3;
const STT_FILE: u8 = 4;
const STV_DEFAULT: u8 = 0;
const STV_PROTECTED: u8 = 3;

/// Dynamic symbol, dependency, and CUDA fatbin section summary of a host ELF64 binary or `.so`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostElfInspection {
    /// ELF file type (`ET_EXEC` or `ET_DYN`).
    pub e_type: u16,
    /// ELF machine architecture (`EM_X86_64` or `EM_AARCH64`).
    pub e_machine: u16,
    /// Shared library SONAME dependencies from `.dynamic` `DT_NEEDED` entries via `.dynstr`.
    pub dt_needed: Vec<String>,
    /// Defined non-local exported symbols in `.dynsym` (`st_shndx != SHN_UNDEF`, `@version` stripped).
    pub exported_symbols: Vec<String>,
    /// Non-weak undefined symbols in `.dynsym` (`st_shndx == SHN_UNDEF` and binding `!= STB_WEAK`).
    pub undefined_symbols: Vec<String>,
    /// `(section_name, file_offset, byte_len)` for `.nv_fatbin`, `__nv_relfatbin`, and `.nvFatBinSegment`.
    pub fatbin_sections: Vec<(String, usize, usize)>,
}

#[derive(Clone, Copy)]
struct RawShdrMeta {
    sh_name: u32,
    sh_type: u32,
    sh_offset: usize,
    sh_size: usize,
    sh_link: u32,
    sh_entsize: usize,
}

fn strip_elf_sym_version(raw: &str) -> &str {
    match raw.find('@') {
        Some(idx) => &raw[..idx],
        None => raw,
    }
}

fn parse_dynamic_needed(dyn_bytes: &[u8], dynstr: &[u8], entry_stride: usize) -> Result<Vec<String>, ElfError> {
    let stride = if entry_stride >= ELF64_DYN_SIZE {
        entry_stride
    } else {
        ELF64_DYN_SIZE
    };
    let mut needed = Vec::new();
    let mut off = 0usize;
    while let Some(end) = off.checked_add(ELF64_DYN_SIZE) {
        if end > dyn_bytes.len() {
            break;
        }
        let tag = read_u64_le(dyn_bytes, off)? as i64;
        let val = read_u64_le(dyn_bytes, off + 8)?;
        if tag == DT_NULL {
            break;
        }
        if tag == DT_NEEDED {
            let str_off = usize::try_from(val).map_err(|_| ElfError::OutOfBounds)?;
            let soname = read_c_string(dynstr, str_off);
            if !soname.is_empty() && !needed.contains(&soname) {
                needed.push(soname);
            }
        }
        off = match off.checked_add(stride) {
            Some(next) => next,
            None => break,
        };
    }
    Ok(needed)
}

fn parse_dynsym_table(
    sym_bytes: &[u8],
    dynstr: &[u8],
    sh_entsize: usize,
) -> Result<(Vec<String>, Vec<String>), ElfError> {
    let stride = if sh_entsize == 0 {
        ELF64_SYM_SIZE
    } else if sh_entsize >= ELF64_SYM_SIZE {
        sh_entsize
    } else {
        return Err(ElfError::Truncated);
    };

    let mut exported = Vec::new();
    let mut undefined = Vec::new();

    // Index 0 in `.dynsym` is always `STN_UNDEF`.
    let mut off = stride;
    while let Some(end) = off.checked_add(ELF64_SYM_SIZE) {
        if end > sym_bytes.len() {
            break;
        }
        let st_name = read_u32_le(sym_bytes, off)? as usize;
        let st_info = sym_bytes[off + 4];
        let st_other = sym_bytes[off + 5];
        let st_shndx = read_u16_le(sym_bytes, off + 6)?;

        let binding = st_info >> 4;
        let sym_type = st_info & 0x0f;
        let visibility = st_other & 0x03;

        if binding != STB_LOCAL && sym_type != STT_SECTION && sym_type != STT_FILE {
            let raw_name = read_c_string(dynstr, st_name);
            let clean = strip_elf_sym_version(&raw_name);
            if !clean.is_empty() {
                if st_shndx == SHN_UNDEF {
                    if binding != STB_WEAK {
                        undefined.push(clean.to_owned());
                    }
                } else if matches!(
                    binding,
                    STB_GLOBAL | STB_WEAK | STB_GNU_UNIQUE
                ) && matches!(visibility, STV_DEFAULT | STV_PROTECTED)
                {
                    exported.push(clean.to_owned());
                }
            }
        }

        off = match off.checked_add(stride) {
            Some(next) => next,
            None => break,
        };
    }

    exported.sort_unstable();
    exported.dedup();
    undefined.sort_unstable();
    undefined.dedup();
    Ok((exported, undefined))
}

/// Inspects a little-endian host ELF64 executable (`ET_EXEC`) or shared library (`ET_DYN`) on
/// `x86_64` or `aarch64`, extracting `DT_NEEDED` libraries, exported and non-weak undefined
/// `.dynsym` symbols, and CUDA fatbin section extents without copying non-metadata payloads.
pub fn inspect_host_elf64(bytes: &[u8]) -> Result<HostElfInspection, ElfError> {
    if bytes.len() < ELF64_EHDR_SIZE {
        return Err(ElfError::Truncated);
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(ElfError::InvalidMagic);
    }
    if bytes[4] != EI_CLASS_64 || bytes[5] != EI_DATA_LSB {
        return Err(ElfError::UnsupportedClass);
    }

    let e_type = read_u16_le(bytes, 16)?;
    let e_machine = read_u16_le(bytes, 18)?;
    if !matches!(e_machine, EM_X86_64 | EM_AARCH64) {
        return Err(ElfError::UnsupportedMachine(e_machine));
    }
    if !matches!(e_type, ET_EXEC | ET_DYN) {
        return Err(ElfError::UnsupportedType(e_type));
    }

    let e_phoff = usize::try_from(read_u64_le(bytes, 32)?).map_err(|_| ElfError::OutOfBounds)?;
    let e_shoff = usize::try_from(read_u64_le(bytes, 40)?).map_err(|_| ElfError::OutOfBounds)?;
    let e_phentsize = usize::from(read_u16_le(bytes, 54)?);
    let e_phnum = usize::from(read_u16_le(bytes, 56)?);
    let e_shentsize = usize::from(read_u16_le(bytes, 58)?);
    let raw_shnum = usize::from(read_u16_le(bytes, 60)?);
    let raw_shstrndx = usize::from(read_u16_le(bytes, 62)?);

    let mut shdrs = Vec::new();
    let mut shstrndx = raw_shstrndx;

    if e_shoff != 0 && (raw_shnum > 0 || raw_shstrndx == SHN_XINDEX) {
        if e_shentsize < ELF64_SHDR_SIZE {
            return Err(ElfError::Truncated);
        }
        let first_end = e_shoff
            .checked_add(ELF64_SHDR_SIZE)
            .ok_or(ElfError::OutOfBounds)?;
        if first_end > bytes.len() {
            return Err(ElfError::OutOfBounds);
        }
        let shnum = if raw_shnum == 0 {
            usize::try_from(read_u64_le(bytes, e_shoff + 32)?).map_err(|_| ElfError::OutOfBounds)?
        } else {
            raw_shnum
        };
        if raw_shstrndx == SHN_XINDEX {
            shstrndx = read_u32_le(bytes, e_shoff + 40)? as usize;
        }
        shdrs.reserve(shnum.min(4096));
        for i in 0..shnum {
            let off = e_shoff
                .checked_add(i.checked_mul(e_shentsize).ok_or(ElfError::OutOfBounds)?)
                .ok_or(ElfError::OutOfBounds)?;
            let end = off
                .checked_add(ELF64_SHDR_SIZE)
                .ok_or(ElfError::OutOfBounds)?;
            if end > bytes.len() {
                return Err(ElfError::OutOfBounds);
            }
            let sh_name = read_u32_le(bytes, off)?;
            let sh_type = read_u32_le(bytes, off + 4)?;
            let sh_offset =
                usize::try_from(read_u64_le(bytes, off + 24)?).map_err(|_| ElfError::OutOfBounds)?;
            let sh_size =
                usize::try_from(read_u64_le(bytes, off + 32)?).map_err(|_| ElfError::OutOfBounds)?;
            let sh_link = read_u32_le(bytes, off + 40)?;
            let sh_entsize =
                usize::try_from(read_u64_le(bytes, off + 56)?).map_err(|_| ElfError::OutOfBounds)?;

            if sh_type != SHT_NULL && sh_type != SHT_NOBITS && sh_size > 0 {
                let sec_end = sh_offset
                    .checked_add(sh_size)
                    .ok_or(ElfError::OutOfBounds)?;
                if sec_end > bytes.len() {
                    return Err(ElfError::OutOfBounds);
                }
            }
            shdrs.push(RawShdrMeta {
                sh_name,
                sh_type,
                sh_offset,
                sh_size,
                sh_link,
                sh_entsize,
            });
        }
    }

    let section_slice = |sec: &RawShdrMeta| -> &[u8] {
        if sec.sh_type == SHT_NULL || sec.sh_type == SHT_NOBITS || sec.sh_size == 0 {
            &[]
        } else {
            &bytes[sec.sh_offset..sec.sh_offset + sec.sh_size]
        }
    };

    let shstrtab: &[u8] = shdrs
        .get(shstrndx)
        .filter(|s| s.sh_type == SHT_STRTAB)
        .map(section_slice)
        .unwrap_or(&[]);

    let mut fallback_dynstr: Option<&[u8]> = None;
    let mut dynsym_sec: Option<RawShdrMeta> = None;
    let mut dynamic_sec: Option<RawShdrMeta> = None;
    let mut fatbin_sections = Vec::new();

    for sec in &shdrs {
        let name = read_c_string(shstrtab, sec.sh_name as usize);
        if name == ".dynstr" && sec.sh_type == SHT_STRTAB {
            fallback_dynstr = Some(section_slice(sec));
        }
        if sec.sh_type == SHT_DYNSYM && dynsym_sec.is_none() {
            dynsym_sec = Some(*sec);
        }
        if (sec.sh_type == SHT_DYNAMIC || name == ".dynamic") && dynamic_sec.is_none() {
            dynamic_sec = Some(*sec);
        }
        if matches!(
            name.as_str(),
            ".nv_fatbin" | "__nv_relfatbin" | ".nvFatBinSegment"
        ) && sec.sh_type != SHT_NULL
            && sec.sh_type != SHT_NOBITS
            && sec.sh_size > 0
        {
            fatbin_sections.push((name, sec.sh_offset, sec.sh_size));
        }
    }

    let resolve_linked_strtab = |link_idx: u32| -> &[u8] {
        let idx = link_idx as usize;
        if idx > 0 {
            if let Some(s) = shdrs.get(idx).filter(|s| s.sh_type == SHT_STRTAB) {
                return section_slice(s);
            }
        }
        fallback_dynstr.unwrap_or(&[])
    };

    let (exported_symbols, undefined_symbols) = if let Some(dsym) = dynsym_sec {
        let strtab = resolve_linked_strtab(dsym.sh_link);
        parse_dynsym_table(section_slice(&dsym), strtab, dsym.sh_entsize)?
    } else {
        (Vec::new(), Vec::new())
    };

    let mut dt_needed = if let Some(dyn_sec) = dynamic_sec {
        let strtab = resolve_linked_strtab(dyn_sec.sh_link);
        parse_dynamic_needed(section_slice(&dyn_sec), strtab, dyn_sec.sh_entsize)?
    } else {
        Vec::new()
    };

    // Fallback to `PT_DYNAMIC` + `PT_LOAD` virtual-address mapping if section headers were stripped.
    if dt_needed.is_empty() && dynamic_sec.is_none() && e_phnum > 0 && e_phoff != 0 {
        if e_phentsize < ELF64_PHDR_SIZE {
            return Err(ElfError::Truncated);
        }
        let mut load_segs: Vec<(u64, u64, usize)> = Vec::new();
        let mut pt_dyn_slice: Option<&[u8]> = None;
        for i in 0..e_phnum {
            let off = e_phoff
                .checked_add(i.checked_mul(e_phentsize).ok_or(ElfError::OutOfBounds)?)
                .ok_or(ElfError::OutOfBounds)?;
            let end = off
                .checked_add(ELF64_PHDR_SIZE)
                .ok_or(ElfError::OutOfBounds)?;
            if end > bytes.len() {
                return Err(ElfError::OutOfBounds);
            }
            let p_type = read_u32_le(bytes, off)?;
            let p_offset =
                usize::try_from(read_u64_le(bytes, off + 8)?).map_err(|_| ElfError::OutOfBounds)?;
            let p_vaddr = read_u64_le(bytes, off + 16)?;
            let p_filesz =
                usize::try_from(read_u64_le(bytes, off + 32)?).map_err(|_| ElfError::OutOfBounds)?;
            if p_filesz > 0 {
                let seg_end = p_offset
                    .checked_add(p_filesz)
                    .ok_or(ElfError::OutOfBounds)?;
                if seg_end > bytes.len() {
                    return Err(ElfError::OutOfBounds);
                }
                if p_type == PT_LOAD {
                    load_segs.push((p_vaddr, p_filesz as u64, p_offset));
                } else if p_type == PT_DYNAMIC && pt_dyn_slice.is_none() {
                    pt_dyn_slice = Some(&bytes[p_offset..seg_end]);
                }
            }
        }
        if let Some(dyn_slice) = pt_dyn_slice {
            let mut strtab_vaddr: Option<u64> = None;
            let mut strtab_sz: usize = 0;
            let mut off = 0usize;
            while off + ELF64_DYN_SIZE <= dyn_slice.len() {
                let tag = read_u64_le(dyn_slice, off)? as i64;
                let val = read_u64_le(dyn_slice, off + 8)?;
                if tag == DT_NULL {
                    break;
                }
                if tag == DT_STRTAB {
                    strtab_vaddr = Some(val);
                } else if tag == DT_STRSZ {
                    strtab_sz = usize::try_from(val).unwrap_or(0);
                }
                off += ELF64_DYN_SIZE;
            }
            if let Some(vaddr) = strtab_vaddr {
                for &(seg_va, seg_filesz, seg_off) in &load_segs {
                    if vaddr >= seg_va && vaddr < seg_va.saturating_add(seg_filesz) {
                        let delta = (vaddr - seg_va) as usize;
                        let start = seg_off.saturating_add(delta);
                        let avail = bytes.len().saturating_sub(start);
                        let len = if strtab_sz > 0 {
                            strtab_sz.min(avail)
                        } else {
                            avail
                        };
                        dt_needed =
                            parse_dynamic_needed(dyn_slice, &bytes[start..start + len], 0)?;
                        break;
                    }
                }
            }
        }
    }

    Ok(HostElfInspection {
        e_type,
        e_machine,
        dt_needed,
        exported_symbols,
        undefined_symbols,
        fatbin_sections,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_text_fallback_endpgm_matches_hardware_isa_encoding() {
        for (isa, expected_endpgm) in [
            (IsaTarget::Gfx942, 0xBF81_0000u32),
            (IsaTarget::Gfx1030, 0xBF81_0000u32),
            (IsaTarget::Gfx1100, 0xBFB0_0000u32),
        ] {
            let meta = [KernelMetadata {
                name: "noop".to_owned(),
                symbol: "noop.kd".to_owned(),
                kernarg_segment_size: 0,
                group_segment_fixed_size: 0,
                private_segment_fixed_size: 0,
                wavefront_size: isa.native_wave_size(),
                max_flat_workgroup_size: 256,
                args: Vec::new(),
            }];
            let hsaco = build_hsaco(isa, &meta, &[], None);
            let parsed = parse_hsaco(&hsaco).expect("empty-text HSACO must parse");
            let text_sec = parsed
                .sections
                .iter()
                .find(|s| s.name == ".text")
                .expect(".text section must exist");
            assert_eq!(
                text_sec.data.as_slice(),
                &expected_endpgm.to_le_bytes(),
                "unexpected fallback s_endpgm encoding for {isa}"
            );
        }
    }

    #[allow(clippy::type_complexity)]
    fn build_synthetic_host_elf64(
        e_type: u16,
        e_machine: u16,
        dt_needed: &[&str],
        dynsyms: &[(&str, u8, u8, u16)],
        extra_sections: &[(&str, &[u8])],
    ) -> Vec<u8> {
        let mut shstrtab = Vec::new();
        let idx_null = push_shstr(&mut shstrtab, "");
        let idx_dynstr = push_shstr(&mut shstrtab, ".dynstr");
        let idx_dynsym = push_shstr(&mut shstrtab, ".dynsym");
        let idx_dynamic = push_shstr(&mut shstrtab, ".dynamic");
        let mut extra_name_idxs = Vec::with_capacity(extra_sections.len());
        for (name, _) in extra_sections {
            extra_name_idxs.push(push_shstr(&mut shstrtab, name));
        }
        let idx_shstrtab = push_shstr(&mut shstrtab, ".shstrtab");

        let mut dynstr = vec![0u8];
        let mut push_dynstr = |s: &str| -> u32 {
            let off = dynstr.len() as u32;
            dynstr.extend_from_slice(s.as_bytes());
            dynstr.push(0);
            off
        };

        let mut dynamic = Vec::new();
        for lib in dt_needed {
            let off = push_dynstr(lib);
            dynamic.extend_from_slice(&(DT_NEEDED as u64).to_le_bytes());
            dynamic.extend_from_slice(&(off as u64).to_le_bytes());
        }
        dynamic.extend_from_slice(&(DT_NULL as u64).to_le_bytes());
        dynamic.extend_from_slice(&0u64.to_le_bytes());

        // Mandatory STN_UNDEF symbol 0
        let mut dynsym = vec![0u8; ELF64_SYM_SIZE];
        for &(name, bind, vis, shndx) in dynsyms {
            let name_off = push_dynstr(name);
            let mut sym = [0u8; ELF64_SYM_SIZE];
            write_u32_le(&mut sym, 0, name_off);
            sym[4] = (bind << 4) | 2; // STT_FUNC = 2
            sym[5] = vis;
            write_u16_le(&mut sym, 6, shndx);
            write_u64_le(&mut sym, 8, if shndx == SHN_UNDEF { 0 } else { 0x2000 });
            write_u64_le(&mut sym, 16, 16);
            dynsym.extend_from_slice(&sym);
        }

        let mut buf = vec![0u8; ELF64_EHDR_SIZE];
        let align_pad = |b: &mut Vec<u8>, align: usize| {
            while !b.len().is_multiple_of(align) {
                b.push(0);
            }
        };

        align_pad(&mut buf, 8);
        let dynstr_off = buf.len();
        buf.extend_from_slice(&dynstr);

        align_pad(&mut buf, 8);
        let dynsym_off = buf.len();
        buf.extend_from_slice(&dynsym);

        align_pad(&mut buf, 8);
        let dynamic_off = buf.len();
        buf.extend_from_slice(&dynamic);

        let mut extra_offsets = Vec::with_capacity(extra_sections.len());
        for &(_, payload) in extra_sections {
            align_pad(&mut buf, 8);
            let off = buf.len();
            buf.extend_from_slice(payload);
            extra_offsets.push((off, payload.len()));
        }

        align_pad(&mut buf, 4);
        let shstrtab_off = buf.len();
        buf.extend_from_slice(&shstrtab);

        align_pad(&mut buf, 8);
        let shoff = buf.len();
        let num_shdrs = 5 + extra_sections.len();
        let shstrndx = (num_shdrs - 1) as u16;
        buf.resize(shoff + num_shdrs * ELF64_SHDR_SIZE, 0);

        // ELF64 header
        buf[0..4].copy_from_slice(&ELF_MAGIC);
        buf[4] = EI_CLASS_64;
        buf[5] = EI_DATA_LSB;
        buf[6] = 1;
        write_u16_le(&mut buf, 16, e_type);
        write_u16_le(&mut buf, 18, e_machine);
        write_u32_le(&mut buf, 20, 1);
        write_u64_le(&mut buf, 40, shoff as u64);
        write_u16_le(&mut buf, 52, ELF64_EHDR_SIZE as u16);
        write_u16_le(&mut buf, 58, ELF64_SHDR_SIZE as u16);
        write_u16_le(&mut buf, 60, num_shdrs as u16);
        write_u16_le(&mut buf, 62, shstrndx);

        // Section 0: NULL
        write_shdr(&mut buf[shoff..shoff + 64], idx_null, SHT_NULL, 0, 0, 0, 0, 0);
        // Section 1: .dynstr
        let s1 = shoff + ELF64_SHDR_SIZE;
        write_shdr(
            &mut buf[s1..s1 + 64],
            idx_dynstr,
            SHT_STRTAB,
            SHF_ALLOC,
            0,
            dynstr_off as u64,
            dynstr.len() as u64,
            1,
        );
        // Section 2: .dynsym (sh_link = 1 -> .dynstr, sh_entsize = 24)
        let s2 = shoff + 2 * ELF64_SHDR_SIZE;
        write_shdr(
            &mut buf[s2..s2 + 64],
            idx_dynsym,
            SHT_DYNSYM,
            SHF_ALLOC,
            0,
            dynsym_off as u64,
            dynsym.len() as u64,
            8,
        );
        write_u32_le(&mut buf[s2..s2 + 64], 40, 1); // sh_link
        write_u64_le(&mut buf[s2..s2 + 64], 56, ELF64_SYM_SIZE as u64); // sh_entsize

        // Section 3: .dynamic (sh_link = 1 -> .dynstr, sh_entsize = 16)
        let s3 = shoff + 3 * ELF64_SHDR_SIZE;
        write_shdr(
            &mut buf[s3..s3 + 64],
            idx_dynamic,
            SHT_DYNAMIC,
            SHF_ALLOC | SHF_WRITE,
            0,
            dynamic_off as u64,
            dynamic.len() as u64,
            8,
        );
        write_u32_le(&mut buf[s3..s3 + 64], 40, 1); // sh_link
        write_u64_le(&mut buf[s3..s3 + 64], 56, ELF64_DYN_SIZE as u64); // sh_entsize

        for (i, (&name_idx, &(off, len))) in
            extra_name_idxs.iter().zip(extra_offsets.iter()).enumerate()
        {
            let sh = shoff + (4 + i) * ELF64_SHDR_SIZE;
            write_shdr(
                &mut buf[sh..sh + 64],
                name_idx,
                SHT_PROGBITS,
                SHF_ALLOC,
                0,
                off as u64,
                len as u64,
                8,
            );
        }

        let s_last = shoff + (num_shdrs - 1) * ELF64_SHDR_SIZE;
        write_shdr(
            &mut buf[s_last..s_last + 64],
            idx_shstrtab,
            SHT_STRTAB,
            0,
            0,
            shstrtab_off as u64,
            shstrtab.len() as u64,
            1,
        );

        buf
    }

    #[test]
    fn inspect_host_elf64_extracts_needed_exports_undefs_and_fatbins() {
        let elf = build_synthetic_host_elf64(
            ET_DYN,
            EM_X86_64,
            &["libcudart.so.12", "libcublas.so.12", "libc.so.6"],
            &[
                ("cudaMalloc@@libcudart.so.12", STB_GLOBAL, STV_DEFAULT, 1),
                ("cudaMalloc@libcudart.so.13", STB_GLOBAL, STV_DEFAULT, 1),
                ("weakExportedHelper", STB_WEAK, STV_DEFAULT, 1),
                ("localInternalFn", STB_LOCAL, STV_DEFAULT, 1),
                ("hiddenInternalFn", STB_GLOBAL, 2, 1), // STV_HIDDEN = 2
                ("cuLaunchKernel", STB_GLOBAL, STV_DEFAULT, SHN_UNDEF),
                ("cublasSgemm_v2@libcublas.so.12", STB_GLOBAL, STV_DEFAULT, SHN_UNDEF),
                ("__gmon_start__", STB_WEAK, STV_DEFAULT, SHN_UNDEF),
                ("optionalCudaHook", STB_WEAK, STV_DEFAULT, SHN_UNDEF),
            ],
            &[
                (".nv_fatbin", b"\x50\xED\x55\xBAfatbin_a"),
                ("__nv_relfatbin", b"\x50\xED\x55\xBAfatbin_b"),
                (".nvFatBinSegment", &[0xB1, 0x43, 0x62, 0x46, 1, 0, 0, 0]),
                (".rodata", b"unrelated"),
            ],
        );

        let info = inspect_host_elf64(&elf).expect("synthetic x86_64 ET_DYN must parse");
        assert_eq!(info.e_type, ET_DYN);
        assert_eq!(info.e_machine, EM_X86_64);
        assert_eq!(
            info.dt_needed,
            vec![
                "libcudart.so.12".to_owned(),
                "libcublas.so.12".to_owned(),
                "libc.so.6".to_owned(),
            ]
        );
        assert_eq!(
            info.exported_symbols,
            vec!["cudaMalloc".to_owned(), "weakExportedHelper".to_owned()]
        );
        assert_eq!(
            info.undefined_symbols,
            vec!["cuLaunchKernel".to_owned(), "cublasSgemm_v2".to_owned()]
        );
        assert_eq!(info.fatbin_sections.len(), 3);
        assert_eq!(info.fatbin_sections[0].0, ".nv_fatbin");
        assert_eq!(info.fatbin_sections[0].2, 12);
        assert_eq!(info.fatbin_sections[1].0, "__nv_relfatbin");
        assert_eq!(info.fatbin_sections[2].0, ".nvFatBinSegment");
    }

    #[test]
    fn inspect_host_elf64_supports_aarch64_exec_and_rejects_invalid_inputs() {
        let arm_exec = build_synthetic_host_elf64(
            ET_EXEC,
            EM_AARCH64,
            &["libcuda.so.1"],
            &[("cuInit", STB_GLOBAL, STV_DEFAULT, SHN_UNDEF)],
            &[],
        );
        let info = inspect_host_elf64(&arm_exec).expect("aarch64 ET_EXEC must parse");
        assert_eq!(info.e_type, ET_EXEC);
        assert_eq!(info.e_machine, EM_AARCH64);
        assert_eq!(info.dt_needed, vec!["libcuda.so.1".to_owned()]);
        assert_eq!(info.undefined_symbols, vec!["cuInit".to_owned()]);

        assert_eq!(inspect_host_elf64(b"short"), Err(ElfError::Truncated));

        let mut bad_magic = arm_exec.clone();
        bad_magic[0] = 0;
        assert_eq!(inspect_host_elf64(&bad_magic), Err(ElfError::InvalidMagic));

        let mut elf32 = arm_exec.clone();
        elf32[4] = 1; // ELFCLASS32
        assert_eq!(inspect_host_elf64(&elf32), Err(ElfError::UnsupportedClass));

        let rel_obj = build_synthetic_host_elf64(ET_REL, EM_X86_64, &[], &[], &[]);
        assert_eq!(
            inspect_host_elf64(&rel_obj),
            Err(ElfError::UnsupportedType(ET_REL))
        );

        let amdgpu_elf = build_synthetic_host_elf64(ET_DYN, EM_AMDGPU, &[], &[], &[]);
        assert_eq!(
            inspect_host_elf64(&amdgpu_elf),
            Err(ElfError::UnsupportedMachine(EM_AMDGPU))
        );

        // Corrupt e_shoff out of bounds -> panic-free Err(ElfError::OutOfBounds)
        let mut oob = arm_exec;
        write_u64_le(&mut oob, 40, 0xFFFF_FFFF);
        assert_eq!(inspect_host_elf64(&oob), Err(ElfError::OutOfBounds));
    }
}
