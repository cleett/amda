//! Clean-room upstream Clang `.cu` C++17/20 frontend (`amda cc` / `amda-nvcc`).
//!
//! Compiles CUDA C++17/20 `.cu` sources (`__global__`, `<<<grid, block, shmem, stream>>>`,
//! templates, `constexpr`, warp shuffles, `__dp4a`, `__half`) using ONLY upstream `clang++`
//! (`-nocudainc -nocudalib` / `-nogpuinc -nogpulib`) and AMDA's Apache-2.0 clean-room headers:
//! - **Zero `nvcc`** (eliminating NVIDIA CUDA Toolkit EULA output restrictions)
//! - **Zero proprietary CUDA/ROCm SDK headers or device bitcode**
//! - **Direct AMDGPU native HSACO codegen** (`amdgcn-amd-amdhsa` via Clang `-x hip` + `llc` + `ld.lld`,
//!   reading `blockDim`/`gridDim` from `__builtin_amdgcn_dispatch_ptr()` so kernels carry **zero**
//!   hidden implicit kernarg overhead and match host Itanium C++ mangling 1:1)
//! - **Hybrid multi-SKU fatbin packaging** (`FATBIN_KIND_AMDGPU_ELF` per target + optional portable
//!   `sm_80` PTX fallback for `MockBackend` and unlisted AMD GPU SKUs).

use crate::error::CompileError;
use crate::fatbin::{
    build_hybrid_fatbin, build_lz4_ptx_fatbin, extract_all_fatbin_entries, extract_fatbin_records,
    FATBIN_KIND_AMDGPU_ELF, FATBIN_MAGIC,
};
use crate::llvm_toolchain::{discover_amda_install_prefixes, LlvmToolchain};
use amda_elf::{parse_hsaco, IsaTarget};
use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const ELF_ET_REL: u16 = 1;
const ELF_ET_DYN: u16 = 3;
const ELF_EM_AMDGPU: u16 = 0x00E0;
const FATBIN_KIND_PTX_ENTRY: u16 = 1;

/// Device payloads extracted from a single compiled `.o` file during separate `-c` RDC linking.
#[derive(Debug, Default, Clone)]
pub struct ExtractedObjectDevicePayloads {
    /// Relocatable `ET_REL` `EM_AMDGPU` objects grouped by `IsaTarget`.
    pub amdgpu_rel_objs: Vec<(IsaTarget, Vec<u8>)>,
    /// Already-linked `ET_DYN` `EM_AMDGPU` HSACOs grouped by `IsaTarget`.
    pub amdgpu_hsacos: Vec<(IsaTarget, Vec<u8>)>,
    /// Portable PTX source modules extracted from `FATBIN_KIND_PTX` entries.
    pub ptx_modules: Vec<String>,
}

impl ExtractedObjectDevicePayloads {
    pub fn is_empty(&self) -> bool {
        self.amdgpu_rel_objs.is_empty()
            && self.amdgpu_hsacos.is_empty()
            && self.ptx_modules.is_empty()
    }
}

fn extra_cflags_request_rdc(extra_cflags: &[String]) -> bool {
    extra_cflags.iter().any(|f| {
        matches!(
            f.as_str(),
            "-fgpu-rdc" | "-dc" | "-rdc=true" | "--relocatable-device-code=true"
        )
    })
}

fn extract_elf64_sections_by_name<'a>(bytes: &'a [u8], wanted: &[&[u8]]) -> Vec<&'a [u8]> {
    if bytes.len() < 64
        || bytes[0..4] != [0x7F, b'E', b'L', b'F']
        || bytes[4] != 2 // ELFCLASS64
        || bytes[5] != 1 // ELFDATA2LSB
    {
        return Vec::new();
    }
    let read_u16 = |off: usize| -> Option<u16> {
        Some(u16::from_le_bytes(bytes.get(off..off + 2)?.try_into().ok()?))
    };
    let read_u64 = |off: usize| -> Option<u64> {
        Some(u64::from_le_bytes(bytes.get(off..off + 8)?.try_into().ok()?))
    };
    let Some(e_shoff) = read_u64(40).map(|v| v as usize) else {
        return Vec::new();
    };
    let Some(e_shentsize) = read_u16(58).map(usize::from) else {
        return Vec::new();
    };
    let Some(e_shnum) = read_u16(60).map(usize::from) else {
        return Vec::new();
    };
    let Some(e_shstrndx) = read_u16(62).map(usize::from) else {
        return Vec::new();
    };
    if e_shoff == 0 || e_shentsize < 64 || e_shnum == 0 || e_shstrndx >= e_shnum {
        return Vec::new();
    }
    let Some(shstr_hdr) = e_shoff.checked_add(e_shstrndx * e_shentsize) else {
        return Vec::new();
    };
    let (Some(shstr_off), Some(shstr_sz)) = (
        read_u64(shstr_hdr + 24).map(|v| v as usize),
        read_u64(shstr_hdr + 32).map(|v| v as usize),
    ) else {
        return Vec::new();
    };
    let Some(shstrtab) = shstr_off
        .checked_add(shstr_sz)
        .and_then(|end| bytes.get(shstr_off..end))
    else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for idx in 0..e_shnum {
        let Some(hdr) = e_shoff.checked_add(idx * e_shentsize) else {
            break;
        };
        let Some(name_off_bytes) = bytes.get(hdr..hdr + 4) else {
            break;
        };
        let name_off = u32::from_le_bytes([
            name_off_bytes[0],
            name_off_bytes[1],
            name_off_bytes[2],
            name_off_bytes[3],
        ]) as usize;
        let Some(name_tail) = shstrtab.get(name_off..) else {
            continue;
        };
        let name_end = name_tail
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_tail.len());
        let sec_name = &name_tail[..name_end];
        if !wanted.contains(&sec_name) {
            continue;
        }
        let (Some(sec_off), Some(sec_sz)) = (
            read_u64(hdr + 24).map(|v| v as usize),
            read_u64(hdr + 32).map(|v| v as usize),
        ) else {
            continue;
        };
        if let Some(payload) = sec_off
            .checked_add(sec_sz)
            .and_then(|end| bytes.get(sec_off..end))
        {
            out.push(payload);
        }
    }
    out
}

fn classify_amdgpu_elf_payload(
    elf: &[u8],
    fallback_target: Option<IsaTarget>,
    out: &mut ExtractedObjectDevicePayloads,
) {
    if elf.len() < 52 || elf[0..4] != [0x7F, b'E', b'L', b'F'] || elf[4] != 2 || elf[5] != 1 {
        return;
    }
    let e_type = u16::from_le_bytes([elf[16], elf[17]]);
    let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
    if e_machine != ELF_EM_AMDGPU {
        return;
    }
    let e_flags = u32::from_le_bytes([elf[48], elf[49], elf[50], elf[51]]);
    let Some(target) = IsaTarget::from_elf_flags(e_flags).ok().or(fallback_target) else {
        return;
    };
    if e_type == ELF_ET_REL {
        out.amdgpu_rel_objs.push((target, elf.to_vec()));
    } else if e_type == ELF_ET_DYN {
        out.amdgpu_hsacos.push((target, elf.to_vec()));
    }
}

fn collect_fatbin_record_payloads(record: &[u8], out: &mut ExtractedObjectDevicePayloads) {
    let Ok(entries) = extract_all_fatbin_entries(record) else {
        return;
    };
    for (kind, arch_code, payload) in entries {
        if kind == FATBIN_KIND_AMDGPU_ELF {
            let fallback = IsaTarget::from_elf_flags(arch_code).ok();
            classify_amdgpu_elf_payload(&payload, fallback, out);
        } else if kind == FATBIN_KIND_PTX_ENTRY {
            let clean = match payload.iter().position(|&b| b == 0) {
                Some(nul) => &payload[..nul],
                None => &payload,
            };
            if let Ok(ptx) = std::str::from_utf8(clean) {
                out.ptx_modules.push(ptx.to_owned());
            }
        }
    }
}

/// Scans an object file buffer (direct `EM_AMDGPU` ELF, standalone `0xBA55ED50` fatbin, or host
/// ELF64 `.o` containing `.nv_fatbin` / `__nv_relfatbin`) for embedded device payloads.
pub fn collect_device_payloads_from_object(bytes: &[u8]) -> ExtractedObjectDevicePayloads {
    let mut out = ExtractedObjectDevicePayloads::default();
    if bytes.len() >= 4 && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == FATBIN_MAGIC {
        for rec in extract_fatbin_records(bytes) {
            collect_fatbin_record_payloads(rec, &mut out);
        }
        return out;
    }
    if bytes.len() >= 20 && bytes[0..4] == [0x7F, b'E', b'L', b'F'] {
        let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
        if e_machine == ELF_EM_AMDGPU {
            classify_amdgpu_elf_payload(bytes, None, &mut out);
            return out;
        }
        for section in extract_elf64_sections_by_name(bytes, &[b".nv_fatbin", b"__nv_relfatbin"]) {
            for rec in extract_fatbin_records(section) {
                collect_fatbin_record_payloads(rec, &mut out);
            }
        }
    }
    out
}

/// Result of relinking device payloads from separately compiled `-c` object files.
pub type RelinkedFatbin = (Vec<u8>, Vec<String>);

/// Relinks device payloads collected across separately compiled `-c` object files (plus optional
/// extra PTX modules) into a single combined `0xBA55ED50` fatbin.
///
/// - Relocatable `ET_REL` `EM_AMDGPU` objects are linked per target via `ld.lld -shared`.
/// - Already-linked `ET_DYN` HSACOs are carried forward deduplicated by target (skipping `ld.lld`,
///   which cannot relink `ET_DYN` images).
/// - PTX entries are linked via [`crate::fatbin::link_ptx_modules`].
pub fn relink_object_device_payloads(
    payloads: &[ExtractedObjectDevicePayloads],
    extra_ptx: &[String],
) -> Result<Option<RelinkedFatbin>, CompileError> {
    let mut rel_by_target: BTreeMap<String, (IsaTarget, Vec<Vec<u8>>)> = BTreeMap::new();
    let mut dyn_by_target: BTreeMap<String, (IsaTarget, Vec<u8>)> = BTreeMap::new();
    let mut ptx_parts: Vec<String> = Vec::new();

    for p in payloads {
        for (target, obj) in &p.amdgpu_rel_objs {
            rel_by_target
                .entry(target.as_str().to_owned())
                .or_insert_with(|| (*target, Vec::new()))
                .1
                .push(obj.clone());
        }
        for (target, hsaco) in &p.amdgpu_hsacos {
            dyn_by_target
                .entry(target.as_str().to_owned())
                .or_insert_with(|| (*target, hsaco.clone()));
        }
        ptx_parts.extend(p.ptx_modules.iter().cloned());
    }
    ptx_parts.extend(extra_ptx.iter().cloned());

    if rel_by_target.is_empty() && dyn_by_target.is_empty() && ptx_parts.is_empty() {
        return Ok(None);
    }

    let mut final_hsacos: Vec<(IsaTarget, Vec<u8>)> = Vec::new();
    let mut kernel_names: Vec<String> = Vec::new();

    if !rel_by_target.is_empty() {
        let clang = require_clang_cxx()?;
        let ws = ClangWorkspace::create()?;
        for (tname, (target, objs)) in rel_by_target {
            let mut obj_paths = Vec::with_capacity(objs.len());
            for (idx, obj_bytes) in objs.iter().enumerate() {
                let p = ws.root.join(format!("relink_{tname}_{idx}.o"));
                fs::write(&p, obj_bytes)
                    .map_err(|e| CompileError::CacheIo(format!("write relink obj: {e}")))?;
                obj_paths.push(p);
            }
            let hsaco_out = ws.root.join(format!("relink_{tname}.hsaco"));
            let hsaco = link_amdgpu_objs_to_hsaco(&clang, &obj_paths, &hsaco_out)?;
            if let Ok(img) = parse_hsaco(&hsaco) {
                for k in img.kernels {
                    if !kernel_names.contains(&k.name) {
                        kernel_names.push(k.name);
                    }
                }
            }
            final_hsacos.push((target, hsaco));
        }
    }
    for (tname, (target, hsaco)) in dyn_by_target {
        if !final_hsacos.iter().any(|(t, _)| t.as_str() == tname) {
            if let Ok(img) = parse_hsaco(&hsaco) {
                for k in img.kernels {
                    if !kernel_names.contains(&k.name) {
                        kernel_names.push(k.name);
                    }
                }
            }
            final_hsacos.push((target, hsaco));
        }
    }

    let linked_ptx = if ptx_parts.is_empty() {
        None
    } else {
        let merged = crate::fatbin::link_ptx_modules(&ptx_parts)?;
        if kernel_names.is_empty() {
            if let Ok(parsed) = crate::ptx::parse_ptx(&merged) {
                kernel_names = parsed.kernels.into_iter().map(|k| k.name).collect();
            }
        }
        Some(merged)
    };

    let fatbin = if !final_hsacos.is_empty() {
        build_hybrid_fatbin(&final_hsacos, linked_ptx.as_deref())
    } else if let Some(ref ptx) = linked_ptx {
        build_lz4_ptx_fatbin(ptx)
    } else {
        return Ok(None);
    };
    Ok(Some((fatbin, kernel_names)))
}

#[cfg(any(target_os = "linux", test))]
fn format_incbin_relfatbin_asm(bin_path: &Path) -> String {
    let escaped = bin_path
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    format!(
        ".section __nv_relfatbin,\"a\",@progbits\n\
         .balign 8\n\
         __amda_rdc_relfatbin_data:\n\
         .incbin \"{escaped}\"\n\
         .section .note.GNU-stack,\"\",@progbits\n"
    )
}

fn should_relink_object_device_payloads(
    obj_payloads: &[ExtractedObjectDevicePayloads],
    has_cu_inputs: bool,
) -> bool {
    let has_rel_objs = obj_payloads.iter().any(|p| !p.amdgpu_rel_objs.is_empty());
    let has_ptx_externs = obj_payloads
        .iter()
        .any(|p| p.ptx_modules.iter().any(|m| m.contains(".extern .func")));
    has_rel_objs || (has_ptx_externs && (obj_payloads.len() >= 2 || has_cu_inputs))
}

#[cfg(target_os = "linux")]
fn compile_embedded_relfatbin_stub(
    clang: &Path,
    ws: &ClangWorkspace,
    fatbin: &[u8],
    _is_shared: bool,
) -> Result<PathBuf, CompileError> {
    let stub_bin = ws.root.join("amda_rdc_relfatbin.bin");
    let stub_s = ws.root.join("amda_rdc_relfatbin.s");
    let stub_o = ws.root.join("amda_rdc_relfatbin.o");
    fs::write(&stub_bin, fatbin)
        .map_err(|e| CompileError::CacheIo(format!("write RDC relfatbin blob: {e}")))?;
    let asm = format_incbin_relfatbin_asm(&stub_bin);
    fs::write(&stub_s, asm)
        .map_err(|e| CompileError::CacheIo(format!("write RDC relfatbin asm: {e}")))?;

    let out = Command::new(clang)
        .args(["-x", "assembler", "-c"])
        .arg(&stub_s)
        .arg("-o")
        .arg(&stub_o)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to compile RDC stub: {e}")))?;
    if !out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "clang RDC relfatbin stub compile failed ({}):\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(stub_o)
}

static CLANG_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Standard `nvcc --version` / `-V` banner satisfying `torch.utils.cpp_extension._check_cuda_version`,
/// `FlashInfer`, `SGLang`, and `CMake` `FindCUDAToolkit` version probes.
pub const AMDA_NVCC_VERSION_BANNER: &str = concat!(
    "nvcc: AMDA clean-room Clang CUDA driver\n",
    "Cuda compilation tools, release 12.8, V12.8.93\n",
    "Build cuda_12.8.r12.8/amda",
);

/// Clean-room Apache-2.0 CUDA/cuBLAS/NCCL/NVML header files embedded directly in `amda-compiler`
/// so both `amda cc` workspaces and `amda python-setup` (`<venv>/amda_cuda_home/include/`) can
/// materialize a complete standard CUDA include tree from a standalone binary anywhere on disk.
pub const CLEAN_ROOM_CUDA_HEADERS: &[(&str, &str)] = &[
    ("amda_cuda.h", include_str!("../../amda-cuda/include/amda_cuda.h")),
    (
        "amda_cuda_device.h",
        include_str!("../../amda-cuda/include/amda_cuda_device.h"),
    ),
    (
        "amda_cublas.h",
        include_str!("../../amda-cublas/include/amda_cublas.h"),
    ),
    ("amda_nccl.h", include_str!("../../amda-nccl/include/amda_nccl.h")),
    ("amda_nvml.h", include_str!("../../amda-nvml/include/amda_nvml.h")),
    ("cuda.h", include_str!("../../amda-cuda/include/cuda.h")),
    (
        "cuda_runtime.h",
        include_str!("../../amda-cuda/include/cuda_runtime.h"),
    ),
    (
        "cuda_runtime_api.h",
        include_str!("../../amda-cuda/include/cuda_runtime_api.h"),
    ),
    (
        "driver_types.h",
        include_str!("../../amda-cuda/include/driver_types.h"),
    ),
    (
        "device_launch_parameters.h",
        include_str!("../../amda-cuda/include/device_launch_parameters.h"),
    ),
    (
        "vector_types.h",
        include_str!("../../amda-cuda/include/vector_types.h"),
    ),
    (
        "vector_functions.h",
        include_str!("../../amda-cuda/include/vector_functions.h"),
    ),
    (
        "cuda_fp16.h",
        include_str!("../../amda-cuda/include/cuda_fp16.h"),
    ),
    (
        "cuda_bf16.h",
        include_str!("../../amda-cuda/include/cuda_bf16.h"),
    ),
    (
        "cuda_fp4.h",
        include_str!("../../amda-cuda/include/cuda_fp4.h"),
    ),
    (
        "cuda_fp8.h",
        include_str!("../../amda-cuda/include/cuda_fp8.h"),
    ),
    (
        "math_constants.h",
        include_str!("../../amda-cuda/include/math_constants.h"),
    ),
    (
        "cuda/std/version",
        include_str!("../../amda-cuda/include/cuda/std/version"),
    ),
    (
        "cuda/std/cmath",
        include_str!("../../amda-cuda/include/cuda/std/cmath"),
    ),
    (
        "cuda/std/limits",
        include_str!("../../amda-cuda/include/cuda/std/limits"),
    ),
    ("mma.h", include_str!("../../amda-cuda/include/mma.h")),
    (
        "cooperative_groups.h",
        include_str!("../../amda-cuda/include/cooperative_groups.h"),
    ),
    (
        "cooperative_groups/memcpy_async.h",
        include_str!("../../amda-cuda/include/cooperative_groups/memcpy_async.h"),
    ),
    (
        "cooperative_groups/reduce.h",
        include_str!("../../amda-cuda/include/cooperative_groups/reduce.h"),
    ),
    (
        "cub/cub.cuh",
        include_str!("../../amda-cuda/include/cub/cub.cuh"),
    ),
    (
        "nvToolsExt.h",
        include_str!("../../amda-cuda/include/nvToolsExt.h"),
    ),
    (
        "nvtx3/nvToolsExt.h",
        include_str!("../../amda-cuda/include/nvtx3/nvToolsExt.h"),
    ),
    (
        "cublas_v2.h",
        include_str!("../../amda-cuda/include/cublas_v2.h"),
    ),
    (
        "cublasLt.h",
        include_str!("../../amda-cuda/include/cublasLt.h"),
    ),
    (
        "curand_kernel.h",
        include_str!("../../amda-cuda/include/curand_kernel.h"),
    ),
    (
        "hip/hip_runtime.h",
        include_str!("../../amda-cuda/include/hip/hip_runtime.h"),
    ),
    (
        "hip/hip_fp16.h",
        include_str!("../../amda-cuda/include/hip/hip_fp16.h"),
    ),
    (
        "hip/hip_bf16.h",
        include_str!("../../amda-cuda/include/hip/hip_bf16.h"),
    ),
    (
        "hip/amd_detail/amd_warp_functions.h",
        include_str!("../../amda-cuda/include/hip/amd_detail/amd_warp_functions.h"),
    ),
    (
        "hip/amd_detail/amd_hip_fp8.h",
        include_str!("../../amda-cuda/include/hip/amd_detail/amd_hip_fp8.h"),
    ),
    (
        "rocwmma/rocwmma.hpp",
        include_str!("../../amda-cuda/include/rocwmma/rocwmma.hpp"),
    ),
    ("nccl.h", "#pragma once\n#include \"amda_nccl.h\"\n"),
    ("nvml.h", "#pragma once\n#include \"amda_nvml.h\"\n"),
];

/// Materializes all clean-room standard CUDA/cuBLAS/NCCL/NVML wrapper headers under `include_dir`.
pub fn materialize_clean_room_cuda_headers(include_dir: &Path) -> Result<(), CompileError> {
    fs::create_dir_all(include_dir)
        .map_err(|e| CompileError::CacheIo(format!("create include dir {}: {e}", include_dir.display())))?;
    for &(rel_path, body) in CLEAN_ROOM_CUDA_HEADERS {
        let dest = include_dir.join(rel_path);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                CompileError::CacheIo(format!("create header subdir {}: {e}", parent.display()))
            })?;
        }
        fs::write(&dest, body).map_err(|e| {
            CompileError::CacheIo(format!("write clean-room header {rel_path}: {e}"))
        })?;
    }
    Ok(())
}

/// Device codegen strategy for `.cu` sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClangDeviceMode {
    /// Embed BOTH native AMDGPU HSACO(s) (`FATBIN_KIND_AMDGPU_ELF`) and portable `sm_80` PTX fallback.
    Hybrid,
    /// Pure AMDGPU native codegen (`amdgcn-amd-amdhsa` ELF HSACO only, **zero PTX**).
    Amdgpu,
    /// Portable `sm_80` PTX only (JIT-compiled at load time via AMDA Tier 0 / Tier 1).
    Ptx,
}

impl ClangDeviceMode {
    /// Parses `"hybrid"`, `"amdgpu"`/`"native"`, or `"ptx"`.
    pub fn parse(s: &str) -> Result<Self, CompileError> {
        match s {
            "hybrid" | "auto" => Ok(Self::Hybrid),
            "amdgpu" | "native" | "hsaco" => Ok(Self::Amdgpu),
            "ptx" => Ok(Self::Ptx),
            other => Err(CompileError::LoweringError(format!(
                "unsupported Clang device mode '{other}' (expected hybrid, amdgpu, or ptx)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Amdgpu => "amdgpu",
            Self::Ptx => "ptx",
        }
    }
}

/// Output artifact kind requested from [`build_cu_target`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClangOutputKind {
    /// Host executable linked against `libamda_cuda` (default).
    Executable,
    /// Host shared library (`-shared`).
    SharedLib,
    /// Relocatable host object (`-c`).
    ObjectFile,
    /// Standalone `0xBA55ED50` fatbin (`--emit-fatbin` / `-fatbin`).
    Fatbin,
    /// Standalone single-target AMDGPU ELF64 `.hsaco` (`--emit-hsaco`).
    Hsaco,
    /// Standalone portable `.ptx` text (`--emit-ptx` / `-ptx`).
    Ptx,
}

/// Options controlling `amda cc` / `amda-nvcc` compilation.
#[derive(Debug, Clone)]
pub struct ClangBuildOptions {
    pub inputs: Vec<PathBuf>,
    pub output: PathBuf,
    pub targets: Vec<IsaTarget>,
    pub mode: ClangDeviceMode,
    pub output_kind: ClangOutputKind,
    pub cxx_std: String,
    pub opt_level: String,
    pub extra_cflags: Vec<String>,
    pub extra_ldflags: Vec<String>,
    pub link_cublas: bool,
    pub link_nccl: bool,
    pub verbose: bool,
    /// Forces source inputs to compile as CUDA `.cu` (set by `-x cu` / `--language cu` / `-x hip`).
    pub force_cuda_language: bool,
    /// Uses Clang `-x hip --offload-host-only` for the host pass and links a hidden HIP->CUDA bridge.
    pub hip_language: bool,
    /// Indicates an `nvcc -dlink` separate device-link step producing a relocatable `.o`.
    pub device_link_only: bool,
}

impl Default for ClangBuildOptions {
    fn default() -> Self {
        Self {
            inputs: Vec::new(),
            output: PathBuf::from("a.out"),
            targets: vec![IsaTarget::Gfx942, IsaTarget::Gfx1100],
            mode: ClangDeviceMode::Hybrid,
            output_kind: ClangOutputKind::Executable,
            cxx_std: "c++17".to_owned(),
            opt_level: "O3".to_owned(),
            extra_cflags: Vec::new(),
            extra_ldflags: Vec::new(),
            link_cublas: false,
            link_nccl: false,
            verbose: false,
            force_cuda_language: false,
            hip_language: false,
            device_link_only: false,
        }
    }
}

/// Parsed CLI action for `amda cc` / `amda-nvcc`.
#[derive(Debug, Clone)]
pub enum NvccCliAction {
    Help,
    Version,
    Build {
        opts: ClangBuildOptions,
        explicit_targets: bool,
    },
}

/// Splits an `nvcc` `-Xcompiler` / `-Xlinker` argument on top-level commas outside single/double quotes.
pub fn split_nvcc_comma_options(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' && !in_single {
            if let Some(nxt) = chars.next() {
                cur.push(nxt);
                continue;
            }
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if ch == ',' && !in_single && !in_double {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_owned());
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_owned());
    }
    out
}

fn parse_cc_targets_csv(csv: &str) -> Result<Vec<IsaTarget>, String> {
    let mut out = Vec::new();
    for item in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let base = item.split(':').next().unwrap_or(item).trim();
        let isa = IsaTarget::from_str(base).map_err(|e| e.to_string())?;
        if !out.contains(&isa) {
            out.push(isa);
        }
    }
    if out.is_empty() {
        return Err("empty --targets list".to_owned());
    }
    Ok(out)
}

/// Splits an `nvcc` `-Xcompiler` argument on top-level commas and whitespace outside quotes.
pub fn split_nvcc_xcompiler_options(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' && !in_single {
            if let Some(nxt) = chars.next() {
                cur.push(nxt);
                continue;
            }
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if !in_single && !in_double && (ch == ',' || ch.is_ascii_whitespace()) {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_owned());
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_owned());
    }
    out
}

fn is_openmp_flag(flag: &str) -> bool {
    flag == "-fopenmp" || flag.starts_with("-fopenmp=")
}

fn push_xcompiler_options(raw: &str, opts: &mut ClangBuildOptions) {
    for part in split_nvcc_xcompiler_options(raw) {
        if part == "-fno-gnu-unique" {
            // GCC-only flag emitted by `torch.utils.cpp_extension`; rejected by upstream Clang.
            continue;
        }
        if part.starts_with("-Wl,") {
            opts.extra_ldflags.push(part);
        } else {
            if matches!(
                part.as_str(),
                "-O0" | "-O1" | "-O2" | "-O3" | "-Os" | "-Ofast"
            ) {
                opts.opt_level = part[1..].to_owned();
            }
            if is_openmp_flag(&part) && !opts.extra_ldflags.iter().any(|f| f == &part) {
                opts.extra_ldflags.push(part.clone());
            }
            opts.extra_cflags.push(part);
        }
    }
}

fn expand_response_files(args: &[String]) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let rsp_path = if let Some(rest) = a.strip_prefix('@') {
            (!rest.is_empty()).then_some(rest)
        } else if a == "--options-file" || a == "-optf" {
            i += 1;
            Some(
                args.get(i)
                    .map(String::as_str)
                    .ok_or("missing file after --options-file/-optf")?,
            )
        } else {
            a.strip_prefix("--options-file=")
                .or_else(|| a.strip_prefix("-optf="))
        };

        if let Some(p) = rsp_path {
            let content =
                fs::read_to_string(p).map_err(|e| format!("read options file '{p}': {e}"))?;
            out.extend(tokenize_response_file(&content));
        } else {
            out.push(args[i].clone());
        }
        i += 1;
    }
    Ok(out)
}

fn tokenize_response_file(content: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = content.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' && !in_single {
            if let Some(nxt) = chars.next() {
                cur.push(nxt);
                continue;
            }
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if ch.is_whitespace() && !in_single && !in_double {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Parses `nvcc` / `amda cc` CLI flags emitted by `torch.utils.cpp_extension`, `FlashInfer`,
/// `SGLang`, `Ninja`, and `CMake` into an [`NvccCliAction`].
pub fn parse_nvcc_cli_args(raw_args: &[String]) -> Result<NvccCliAction, String> {
    let args = expand_response_files(raw_args)?;
    if args.is_empty() {
        return Err("missing input files for amda cc".to_owned());
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Ok(NvccCliAction::Help);
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        return Ok(NvccCliAction::Version);
    }

    let mut opts = ClangBuildOptions::default();
    let mut explicit_output = false;
    let mut explicit_targets = false;
    let mut genco = false;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-o" | "--output-file" => {
                i += 1;
                let p = args.get(i).ok_or("missing path after -o")?;
                opts.output = PathBuf::from(p);
                explicit_output = true;
            }
            _ if a.starts_with("--output-file=") => {
                opts.output = PathBuf::from(&a["--output-file=".len()..]);
                explicit_output = true;
            }
            "-c" | "--compile" => {
                if !genco {
                    opts.output_kind = ClangOutputKind::ObjectFile;
                }
            }
            "--genco" | "--offload-device-only" | "--cuda-device-only" => {
                genco = true;
                opts.output_kind = ClangOutputKind::Hsaco;
                opts.mode = ClangDeviceMode::Amdgpu;
            }
            "-dc" | "--device-c" => {
                opts.output_kind = ClangOutputKind::ObjectFile;
                if !opts.extra_cflags.iter().any(|f| f == "-fgpu-rdc") {
                    opts.extra_cflags.push("-fgpu-rdc".to_owned());
                }
            }
            "-dlink" | "--device-link" => {
                opts.output_kind = ClangOutputKind::ObjectFile;
                opts.device_link_only = true;
            }
            "-shared" | "--shared" => opts.output_kind = ClangOutputKind::SharedLib,
            "--emit-fatbin" | "-fatbin" | "--fatbin" | "-cubin" | "--cubin" => {
                opts.output_kind = ClangOutputKind::Fatbin;
            }
            "--emit-hsaco" | "--hsaco" => opts.output_kind = ClangOutputKind::Hsaco,
            "--emit-ptx" | "-ptx" | "--ptx" => opts.output_kind = ClangOutputKind::Ptx,
            "--mode" => {
                i += 1;
                let m = args.get(i).ok_or("missing value after --mode")?;
                opts.mode = ClangDeviceMode::parse(m).map_err(|e| e.to_string())?;
            }
            _ if a.starts_with("--mode=") => {
                opts.mode =
                    ClangDeviceMode::parse(&a["--mode=".len()..]).map_err(|e| e.to_string())?;
            }
            "--targets" | "--target" | "--offload-arch" => {
                i += 1;
                let t = args.get(i).ok_or("missing value after --targets")?;
                opts.targets = parse_cc_targets_csv(t)?;
                explicit_targets = true;
            }
            _ if a.starts_with("--targets=")
                || a.starts_with("--target=")
                || a.starts_with("--offload-arch=") =>
            {
                let (_, val) = a.split_once('=').unwrap_or(("", ""));
                opts.targets = parse_cc_targets_csv(val)?;
                explicit_targets = true;
            }
            "-arch"
            | "--arch"
            | "--gpu-architecture"
            | "-gencode"
            | "--generate-code"
            | "-code"
            | "--gpu-code" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| format!("missing value after {a}"))?;
                if val.starts_with("gfx") {
                    opts.targets = parse_cc_targets_csv(val)?;
                    explicit_targets = true;
                }
            }
            _ if a.starts_with("-arch=")
                || a.starts_with("--arch=")
                || a.starts_with("--gpu-architecture=")
                || a.starts_with("-gencode=")
                || a.starts_with("--generate-code=")
                || a.starts_with("-code=")
                || a.starts_with("--gpu-code=") =>
            {
                let (_, val) = a.split_once('=').unwrap_or(("", ""));
                if val.starts_with("gfx") {
                    opts.targets = parse_cc_targets_csv(val)?;
                    explicit_targets = true;
                }
            }
            "-std" | "--std" => {
                i += 1;
                opts.cxx_std = args.get(i).ok_or("missing value after -std")?.clone();
            }
            _ if a.starts_with("-std=") || a.starts_with("--std=") => {
                let (_, val) = a.split_once('=').unwrap_or(("", "c++17"));
                opts.cxx_std = val.to_owned();
            }
            "-O0" | "-O1" | "-O2" | "-O3" | "-Os" | "-Ofast" => {
                opts.opt_level = a[1..].to_owned();
            }
            "-Xcompiler" | "--compiler-options" => {
                i += 1;
                let sub = args.get(i).ok_or("missing value after -Xcompiler")?;
                push_xcompiler_options(sub, &mut opts);
            }
            _ if a.starts_with("-Xcompiler=") || a.starts_with("--compiler-options=") => {
                let (_, sub) = a.split_once('=').unwrap_or(("", ""));
                push_xcompiler_options(sub, &mut opts);
            }
            "-Xlinker" | "--linker-options" => {
                i += 1;
                let sub = args.get(i).ok_or("missing value after -Xlinker")?;
                for part in split_nvcc_comma_options(sub) {
                    if part.starts_with("-Wl,") || part.starts_with("-L") || part.starts_with("-l")
                    {
                        opts.extra_ldflags.push(part);
                    } else {
                        opts.extra_ldflags.push(format!("-Wl,{part}"));
                    }
                }
            }
            _ if a.starts_with("-Xlinker=") || a.starts_with("--linker-options=") => {
                let (_, sub) = a.split_once('=').unwrap_or(("", ""));
                for part in split_nvcc_comma_options(sub) {
                    if part.starts_with("-Wl,") || part.starts_with("-L") || part.starts_with("-l")
                    {
                        opts.extra_ldflags.push(part);
                    } else {
                        opts.extra_ldflags.push(format!("-Wl,{part}"));
                    }
                }
            }
            "--threads"
            | "-t"
            | "-Xcudafe"
            | "--cudafe-options"
            | "-Xptxas"
            | "--ptxas-options"
            | "-Xfatbin"
            | "--fatbin-options"
            | "-compress-mode"
            | "--compress-mode"
            | "-Xnvlink"
            | "--nvlink-options"
            | "--diag-suppress"
            | "-diag-suppress"
            | "-ccbin"
            | "--compiler-bindir"
            | "--cudart"
            | "-cudart"
            | "--default-stream"
            | "-default-stream"
            | "-odir"
            | "--output-directory"
            | "--machine"
            | "-m" => {
                i += 1;
                if args.get(i).is_none() {
                    return Err(format!("missing value after {a}"));
                }
            }
            _ if a.starts_with("--threads=")
                || a.starts_with("-t=")
                || (a.len() > 2
                    && a.starts_with("-t")
                    && a[2..].chars().all(|c| c.is_ascii_digit()))
                || a.starts_with("-Xcudafe=")
                || a.starts_with("--cudafe-options=")
                || a.starts_with("-Xptxas=")
                || a.starts_with("--ptxas-options=")
                || a.starts_with("-Xfatbin=")
                || a.starts_with("--fatbin-options=")
                || a.starts_with("-compress-mode=")
                || a.starts_with("--compress-mode=")
                || a.starts_with("-Xnvlink=")
                || a.starts_with("--nvlink-options=")
                || a.starts_with("--diag-suppress=")
                || a.starts_with("-diag-suppress=")
                || a.starts_with("-ccbin=")
                || a.starts_with("--compiler-bindir=")
                || a.starts_with("--cudart=")
                || a.starts_with("-cudart=")
                || a.starts_with("--default-stream=")
                || a.starts_with("-default-stream=")
                || a.starts_with("-odir=")
                || a.starts_with("--output-directory=")
                || a.starts_with("--machine=") => {}
            "-x" | "--language" => {
                i += 1;
                let lang = args.get(i).ok_or_else(|| format!("missing language after {a}"))?;
                if matches!(lang.as_str(), "cu" | "cuda") {
                    opts.force_cuda_language = true;
                } else if lang.as_str() == "hip" {
                    opts.force_cuda_language = true;
                    opts.hip_language = true;
                }
            }
            _ if a.starts_with("--language=") => {
                let (_, lang) = a.split_once('=').unwrap_or(("", ""));
                if matches!(lang, "cu" | "cuda") {
                    opts.force_cuda_language = true;
                } else if lang == "hip" {
                    opts.force_cuda_language = true;
                    opts.hip_language = true;
                }
            }
            "-mllvm" => {
                i += 1;
                let v = args.get(i).ok_or("missing value after -mllvm")?;
                opts.extra_cflags.push("-mllvm".to_owned());
                opts.extra_cflags.push(v.clone());
            }
            _ if a.starts_with("-mllvm=") => {
                opts.extra_cflags.push("-mllvm".to_owned());
                opts.extra_cflags.push(a["-mllvm=".len()..].to_owned());
            }
            "--rocm-path" | "--rocm-device-lib-path" => {
                i += 1;
                if args.get(i).is_none() {
                    return Err(format!("missing value after {a}"));
                }
            }
            _ if a.starts_with("--rocm-path=") || a.starts_with("--rocm-device-lib-path=") => {}
            "--save-temps" => {}
            "-rdc" | "--relocatable-device-code" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("missing bool after {a}"))?;
                if v == "true" && !opts.extra_cflags.iter().any(|f| f == "-fgpu-rdc") {
                    opts.extra_cflags.push("-fgpu-rdc".to_owned());
                }
            }
            "-rdc=true" | "--relocatable-device-code=true" => {
                if !opts.extra_cflags.iter().any(|f| f == "-fgpu-rdc") {
                    opts.extra_cflags.push("-fgpu-rdc".to_owned());
                }
            }
            "-rdc=false" | "--relocatable-device-code=false" => {}
            "--use_fast_math" | "-use_fast_math" => {
                if !opts.extra_cflags.iter().any(|f| f == "-ffast-math") {
                    opts.extra_cflags.push("-ffast-math".to_owned());
                }
            }
            "--generate-line-info" | "-lineinfo" => {
                if !opts.extra_cflags.iter().any(|f| f == "-gline-tables-only") {
                    opts.extra_cflags.push("-gline-tables-only".to_owned());
                }
            }
            "-G" | "--device-debug" => {
                if !opts.extra_cflags.iter().any(|f| f == "-g") {
                    opts.extra_cflags.push("-g".to_owned());
                }
            }
            "--expt-relaxed-constexpr"
            | "-expt-relaxed-constexpr"
            | "--expt-extended-lambda"
            | "-expt-extended-lambda"
            | "--extended-lambda"
            | "-extended-lambda"
            | "-Wno-deprecated-gpu-targets"
            | "--Wno-deprecated-gpu-targets"
            | "-m64"
            | "--allow-unsupported-compiler"
            | "-allow-unsupported-compiler"
            | "--forward-unknown-to-host-compiler"
            | "-forward-unknown-to-host-compiler"
            | "--forward-unknown-opts"
            | "-forward-unknown-opts" => {}
            "-lcublas" | "-lcublasLt" | "-lamda_cublas" => opts.link_cublas = true,
            "-lnccl" | "-lamda_nccl" => opts.link_nccl = true,
            "-lcudart" | "-lcudart_static" | "-lcuda" | "-lamda_cuda" | "-lnvToolsExt" => {}
            "-v" | "--verbose" => opts.verbose = true,
            "-I" | "--include-path" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("missing value after {a}"))?;
                opts.extra_cflags.push("-I".to_owned());
                opts.extra_cflags.push(v.clone());
            }
            _ if a.starts_with("--include-path=") => {
                opts.extra_cflags.push("-I".to_owned());
                opts.extra_cflags
                    .push(a["--include-path=".len()..].to_owned());
            }
            "-isystem" | "--system-include" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("missing value after {a}"))?;
                opts.extra_cflags.push("-isystem".to_owned());
                opts.extra_cflags.push(v.clone());
            }
            _ if a.starts_with("-isystem=") || a.starts_with("--system-include=") => {
                let (_, v) = a.split_once('=').unwrap_or(("", ""));
                opts.extra_cflags.push("-isystem".to_owned());
                opts.extra_cflags.push(v.to_owned());
            }
            "-iquote" => {
                i += 1;
                let v = args.get(i).ok_or("missing value after -iquote")?;
                opts.extra_cflags.push("-iquote".to_owned());
                opts.extra_cflags.push(v.clone());
            }
            _ if a.starts_with("-iquote=") => {
                opts.extra_cflags.push("-iquote".to_owned());
                opts.extra_cflags.push(a["-iquote=".len()..].to_owned());
            }
            "-include" | "--pre-include" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("missing value after {a}"))?;
                opts.extra_cflags.push("-include".to_owned());
                opts.extra_cflags.push(v.clone());
            }
            _ if a.starts_with("--pre-include=") => {
                opts.extra_cflags.push("-include".to_owned());
                opts.extra_cflags
                    .push(a["--pre-include=".len()..].to_owned());
            }
            "-D" | "--define-macro" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("missing value after {a}"))?;
                opts.extra_cflags.push("-D".to_owned());
                opts.extra_cflags.push(v.clone());
            }
            _ if a.starts_with("--define-macro=") => {
                opts.extra_cflags.push("-D".to_owned());
                opts.extra_cflags
                    .push(a["--define-macro=".len()..].to_owned());
            }
            "-U" | "--undefine-macro" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("missing value after {a}"))?;
                opts.extra_cflags.push("-U".to_owned());
                opts.extra_cflags.push(v.clone());
            }
            _ if a.starts_with("--undefine-macro=") => {
                opts.extra_cflags.push("-U".to_owned());
                opts.extra_cflags
                    .push(a["--undefine-macro=".len()..].to_owned());
            }
            "-MD" | "-MMD" | "-MP" => {
                opts.extra_cflags.push(a.to_owned());
            }
            "-MF" | "-MT" | "-MQ" => {
                opts.extra_cflags.push(a.to_owned());
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("missing value after {a}"))?;
                opts.extra_cflags.push(v.clone());
            }
            _ if (a.starts_with("-MF") || a.starts_with("-MT") || a.starts_with("-MQ"))
                && a.len() > 3 =>
            {
                opts.extra_cflags.push(a[..3].to_owned());
                opts.extra_cflags.push(a[3..].to_owned());
            }
            _ if a.len() > 2 && a.starts_with("-o") && !a.starts_with("-O") => {
                opts.output = PathBuf::from(&a[2..]);
                explicit_output = true;
            }
            "-L" => {
                i += 1;
                let v = args.get(i).ok_or("missing value after -L")?;
                opts.extra_ldflags.push(format!("-L{v}"));
            }
            _ if a.starts_with("-L") || a.starts_with("-l") || a.starts_with("-Wl,") => {
                opts.extra_ldflags.push(a.to_owned());
            }
            _ if a.starts_with('-') => {
                if a != "-fno-gnu-unique" {
                    if is_openmp_flag(a) && !opts.extra_ldflags.iter().any(|f| f == a) {
                        opts.extra_ldflags.push(a.to_owned());
                    }
                    opts.extra_cflags.push(a.to_owned());
                }
            }
            input => {
                opts.inputs.push(PathBuf::from(input));
            }
        }
        i += 1;
    }

    if !explicit_output && !opts.inputs.is_empty() {
        let stem = opts.inputs[0]
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("out");
        opts.output = match opts.output_kind {
            ClangOutputKind::Executable => PathBuf::from("a.out"),
            ClangOutputKind::SharedLib => PathBuf::from(format!("lib{stem}.so")),
            ClangOutputKind::ObjectFile => PathBuf::from(format!("{stem}.o")),
            ClangOutputKind::Fatbin => PathBuf::from(format!("{stem}.fatbin")),
            ClangOutputKind::Hsaco => PathBuf::from(format!("{stem}.hsaco")),
            ClangOutputKind::Ptx => PathBuf::from(format!("{stem}.ptx")),
        };
    }

    Ok(NvccCliAction::Build {
        opts,
        explicit_targets,
    })
}

/// Summary returned after [`build_cu_target`] finishes.
#[derive(Debug, Clone)]
pub struct ClangBuildSummary {
    pub clang_path: PathBuf,
    pub output_path: PathBuf,
    pub mode: ClangDeviceMode,
    pub targets: Vec<IsaTarget>,
    pub embedded_fatbin_bytes: usize,
    pub kernel_names: Vec<String>,
}

struct ClangWorkspace {
    root: PathBuf,
    include_dir: PathBuf,
}

const HIP_HOST_BRIDGE_C: &str = r#"
#include <stddef.h>
typedef struct { unsigned int x, y, z; } amda_dim3_t;

extern void **__cudaRegisterFatBinary(void *fatCubin);
extern void __cudaUnregisterFatBinary(void **handle);
extern void __cudaRegisterFunction(
    void **handle, const char *hostFun, char *deviceFun, const char *deviceName,
    int thread_limit, void *tid, void *bid, void *bDim, void *gDim, int *wSize
);
extern void __cudaRegisterVar(
    void **handle, char *hostVar, char *deviceAddress, const char *deviceName,
    int ext, size_t size, int constant, int global
);
extern unsigned int __cudaPushCallConfiguration(amda_dim3_t grid, amda_dim3_t block, size_t shmem, void *stream);
extern int __cudaPopCallConfiguration(amda_dim3_t *grid, amda_dim3_t *block, size_t *shmem, void **stream);
extern int cudaLaunchKernel(const void *func, amda_dim3_t grid, amda_dim3_t block, void **args, size_t shmem, void *stream);

__attribute__((visibility("hidden")))
void **__hipRegisterFatBinary(void *fatCubin) {
    return __cudaRegisterFatBinary(fatCubin);
}
__attribute__((visibility("hidden")))
void __hipUnregisterFatBinary(void **handle) {
    __cudaUnregisterFatBinary(handle);
}
__attribute__((visibility("hidden")))
int __hipRegisterFunction(
    void **handle, const char *hostFun, char *deviceFun, const char *deviceName,
    int thread_limit, void *tid, void *bid, void *bDim, void *gDim, int *wSize
) {
    __cudaRegisterFunction(handle, hostFun, deviceFun, deviceName, thread_limit, tid, bid, bDim, gDim, wSize);
    return 0;
}
__attribute__((visibility("hidden")))
void __hipRegisterVar(
    void **handle, char *hostVar, char *deviceAddress, const char *deviceName,
    int ext, size_t size, int constant, int global
) {
    __cudaRegisterVar(handle, hostVar, deviceAddress, deviceName, ext, size, constant, global);
}
__attribute__((visibility("hidden")))
unsigned int __hipPushCallConfiguration(amda_dim3_t grid, amda_dim3_t block, size_t shmem, void *stream) {
    return __cudaPushCallConfiguration(grid, block, shmem, stream);
}
__attribute__((visibility("hidden")))
int __hipPopCallConfiguration(amda_dim3_t *grid, amda_dim3_t *block, size_t *shmem, void **stream) {
    return __cudaPopCallConfiguration(grid, block, shmem, stream);
}
__attribute__((visibility("hidden")))
int hipLaunchKernel(const void *func, amda_dim3_t grid, amda_dim3_t block, void **args, size_t shmem, void *stream) {
    return cudaLaunchKernel(func, grid, block, args, shmem, stream);
}
"#;

const GLIBCXX_FLOAT128_GUARD_HEADER: &str = r#"#pragma once
#if defined(__has_include_next)
#if __has_include_next(<bits/c++config.h>)
#include_next <bits/c++config.h>
#endif
#endif
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#undef _GLIBCXX_USE_FLOAT128
#endif
"#;

impl ClangWorkspace {
    fn create() -> Result<Self, CompileError> {
        let id = CLANG_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = env::temp_dir().join(format!("amda_clang_{}_{}", std::process::id(), id));
        let include_dir = root.join("include");
        materialize_clean_room_cuda_headers(&include_dir)?;
        // Intercept GCC 14 libstdc++ <bits/c++config.h> inside AMDA's internal workspace only
        // so Clang 18 NVPTX device compiles do not fail on __float128 in <limits>/<specfun.h>.
        let bits_dir = include_dir.join("bits");
        fs::create_dir_all(&bits_dir).map_err(|e| {
            CompileError::CacheIo(format!("create bits header dir {}: {e}", bits_dir.display()))
        })?;
        fs::write(bits_dir.join("c++config.h"), GLIBCXX_FLOAT128_GUARD_HEADER).map_err(|e| {
            CompileError::CacheIo(format!("write bits/c++config.h guard: {e}"))
        })?;
        Ok(Self { root, include_dir })
    }
}

impl Drop for ClangWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn require_clang_cxx() -> Result<PathBuf, CompileError> {
    LlvmToolchain::discover().clang_cxx.ok_or_else(|| {
        CompileError::LoweringError(
            "clang++ not found (set AMDA_CLANG, install LLVM/Clang 17+, or unpack amda-llvm-sidecar)"
                .to_owned(),
        )
    })
}

fn filter_device_compatible_flags(extra_cflags: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < extra_cflags.len() {
        let f = &extra_cflags[i];
        if matches!(f.as_str(), "-MF" | "-MT" | "-MQ") {
            // Ninja/Make dependency file flags belong exclusively to the host Clang invocation.
            i += 2;
            continue;
        }
        if matches!(f.as_str(), "-MD" | "-MMD" | "-MP") {
            i += 1;
            continue;
        }
        if matches!(
            f.as_str(),
            "-I" | "-isystem" | "-iquote" | "-D" | "-U" | "-include" | "-mllvm"
        ) {
            out.push(f.clone());
            if let Some(val) = extra_cflags.get(i + 1) {
                out.push(val.clone());
                i += 2;
                continue;
            }
        } else if (f.starts_with("-I")
            || f.starts_with("-isystem=")
            || f.starts_with("-iquote=")
            || f.starts_with("-D")
            || f.starts_with("-U")
            || (f.starts_with("-W") && !f.starts_with("-Wl,"))
            || f.starts_with("-R")
            || f == "-w"
            || (f.starts_with("-f")
                && !f.starts_with("-fsanitize")
                && !f.starts_with("-fvisibility")
                && !f.starts_with("-fopenmp"))
            || f == "-g"
            || f == "-gline-tables-only")
            && f != "-fPIC"
            && f != "-fPIE"
        {
            out.push(f.clone());
        }
        i += 1;
    }
    out
}

fn sanitize_ephemeral_workspace_from_depfile(
    extra_cflags: &[String],
    obj_out: &Path,
    ws_root: &Path,
) {
    let mut dep_path: Option<PathBuf> = None;
    let mut has_md = false;
    let mut i = 0usize;
    while i < extra_cflags.len() {
        match extra_cflags[i].as_str() {
            "-MD" | "-MMD" => has_md = true,
            "-MF" => {
                if let Some(p) = extra_cflags.get(i + 1) {
                    dep_path = Some(PathBuf::from(p));
                    i += 1;
                }
            }
            s if s.starts_with("-MF") && s.len() > 3 => {
                dep_path = Some(PathBuf::from(&s[3..]));
            }
            _ => {}
        }
        i += 1;
    }
    let resolved = match (dep_path, has_md) {
        (Some(p), _) => p,
        (None, true) => obj_out.with_extension("d"),
        (None, false) => return,
    };
    let Ok(raw) = fs::read_to_string(&resolved) else {
        return;
    };
    let ws_prefix = ws_root.to_string_lossy();
    if !raw.contains(ws_prefix.as_ref()) {
        return;
    }
    // Join line continuations, filter out paths inside the ephemeral temp workspace, and rewrite.
    let joined = raw.replace("\\\r\n", " ").replace("\\\n", " ");
    let mut cleaned_lines = Vec::new();
    for line in joined.lines() {
        if let Some((lhs, rhs)) = line.split_once(':') {
            let kept: Vec<&str> = rhs
                .split_whitespace()
                .filter(|tok| !tok.starts_with(ws_prefix.as_ref()))
                .collect();
            cleaned_lines.push(format!("{lhs}: {}", kept.join(" ")));
        } else if !line.trim().starts_with(ws_prefix.as_ref()) {
            cleaned_lines.push(line.to_owned());
        }
    }
    let _ = fs::write(&resolved, format!("{}\n", cleaned_lines.join("\n")));
}

fn is_cuda_source_input(path: &Path, force_cuda_language: bool) -> bool {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    if ext == "cu" {
        return true;
    }
    force_cuda_language && !matches!(ext, "o" | "obj" | "a" | "so" | "dylib")
}

struct AmdgpuObjOpts<'a> {
    target: IsaTarget,
    cxx_std: &'a str,
    opt_level: &'a str,
    extra_cflags: &'a [String],
    rdc: bool,
}

fn compile_cu_to_amdgpu_obj(
    clang: &Path,
    ws: &ClangWorkspace,
    cu_path: &Path,
    obj_out: &Path,
    opts: &AmdgpuObjOpts<'_>,
) -> Result<(), CompileError> {
    let stem = obj_out
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("device");
    let ll_out = ws.root.join(format!("{stem}_{}.ll", opts.target.as_str()));

    let std_flag = format!("-std={}", opts.cxx_std);
    let opt_flag = format!("-{}", opts.opt_level.trim_start_matches('-'));
    let arch_flag = format!("--offload-arch={}", opts.target.as_str());
    let dev_flags = filter_device_compatible_flags(opts.extra_cflags);
    let rdc_flag = if opts.rdc { "-fgpu-rdc" } else { "-fno-gpu-rdc" };

    let mut cmd = Command::new(clang);
    if cu_path.extension().and_then(|s| s.to_str()) == Some("cu") {
        // Expose `__CUDA__` and `__CUDACC__` for CUDA `.cu` sources compiled through `-x hip` so
        // CUTLASS (`CUTLASS_HOST_DEVICE`) and CMake's `CMakeCUDACompilerId.cu` compile cleanly.
        cmd.arg("-D__CUDA__=1").args(CUDACC_COMPAT_DEFINES);
    }
    cmd.args([
        "-x",
        "hip",
        &std_flag,
        "-nogpuinc",
        "-nogpulib",
        "--offload-device-only",
        &arch_flag,
        "-mcode-object-version=5",
        &opt_flag,
        rdc_flag,
        "-include",
        "amda_cuda_device.h",
        "-isystem",
    ])
    .arg(&ws.include_dir)
    .args(&dev_flags)
    .args(["-S", "-emit-llvm"])
    .arg(cu_path)
    .arg("-o")
    .arg(&ll_out);

    let out = cmd.output().map_err(|e| {
        CompileError::LoweringError(format!("failed to execute {}: {e}", clang.display()))
    })?;
    if !out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "clang++ AMDGPU device compile failed for {} ({}):\n{}",
            opts.target,
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }

    let mcpu_flag = format!("-mcpu={}", opts.target.as_str());
    let mut step2_extra = Vec::new();
    let mut emit_resource_remarks = false;
    let mut idx = 0usize;
    while idx < dev_flags.len() {
        let f = &dev_flags[idx];
        if f == "-mllvm" {
            step2_extra.push(f.clone());
            if let Some(v) = dev_flags.get(idx + 1) {
                step2_extra.push(v.clone());
                idx += 2;
                continue;
            }
        } else if f.starts_with("-R") {
            if f.starts_with("-Rpass-analysis") {
                emit_resource_remarks = true;
            }
            step2_extra.push(f.clone());
        }
        idx += 1;
    }
    if matches!(opts.target, IsaTarget::Gfx942 | IsaTarget::Gfx950)
        && env::var("AMDA_DISABLE_CLANG_HIP_SCHED").as_deref() != Ok("1")
    {
        let user_set_sched = step2_extra.iter().any(|f| {
            f.contains("amdgpu-igrouplp") || f.contains("amdgpu-sched-")
        });
        if !user_set_sched {
            for flag in probe_cdna_hip_sched_flags(clang) {
                step2_extra.push(flag);
            }
        }
    }
    let obj_res = Command::new(clang)
        .args([
            "-target",
            "amdgcn-amd-amdhsa",
            &mcpu_flag,
            "-mcode-object-version=5",
            &opt_flag,
            "-nogpulib",
            "-c",
        ])
        .args(&step2_extra)
        .arg(&ll_out)
        .arg("-o")
        .arg(obj_out)
        .output()
        .map_err(|e| {
            CompileError::LoweringError(format!("failed to execute {}: {e}", clang.display()))
        })?;
    if !obj_res.status.success() {
        return Err(CompileError::LoweringError(format!(
            "clang++ AMDGPU object compile failed for {} ({}):\n{}",
            opts.target,
            obj_res.status,
            String::from_utf8_lossy(&obj_res.stderr)
        )));
    }
    if emit_resource_remarks && !obj_res.stderr.is_empty() {
        eprint!("{}", String::from_utf8_lossy(&obj_res.stderr));
    }
    Ok(())
}

fn probe_cdna_hip_sched_flags(clang: &Path) -> Vec<String> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Vec<String>>>> = OnceLock::new();
    let key = fs::canonicalize(clang).unwrap_or_else(|_| clang.to_path_buf());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return hit.clone();
    }

    let mut supported = Vec::new();
    if let Ok(ws) = ClangWorkspace::create() {
        let probe_ll = ws.root.join("amda_sched_probe.ll");
        let probe_obj = ws.root.join("amda_sched_probe.o");
        if fs::write(
            &probe_ll,
            "target triple = \"amdgcn-amd-amdhsa\"\n\
             define amdgpu_kernel void @probe() { ret void }\n",
        )
        .is_ok()
        {
            for opt_name in [
                "-amdgpu-igrouplp",
                "-amdgpu-sched-group-barrier-pipeline-solver",
            ] {
                let ok = Command::new(clang)
                    .args([
                        "-target",
                        "amdgcn-amd-amdhsa",
                        "-mcpu=gfx942",
                        "-mcode-object-version=5",
                        "-nogpulib",
                        "-c",
                        "-mllvm",
                        opt_name,
                    ])
                    .arg(&probe_ll)
                    .arg("-o")
                    .arg(&probe_obj)
                    .output()
                    .is_ok_and(|o| o.status.success());
                if ok {
                    supported.push("-mllvm".to_owned());
                    supported.push(opt_name.to_owned());
                }
            }
        }
    }

    cache
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, supported.clone());
    supported
}

fn link_amdgpu_objs_to_hsaco(
    clang: &Path,
    objs: &[PathBuf],
    hsaco_out: &Path,
) -> Result<Vec<u8>, CompileError> {
    let sibling_lld = clang.with_file_name("ld.lld");
    let lld = if sibling_lld.is_file() {
        sibling_lld
    } else {
        LlvmToolchain::discover().lld.ok_or_else(|| {
            CompileError::LoweringError("ld.lld not found in AMDA_LLD or PATH".to_owned())
        })?
    };
    let mut link_cmd = Command::new(&lld);
    link_cmd.arg("-shared");
    for obj in objs {
        link_cmd.arg(obj);
    }
    let link_res = link_cmd
        .arg("-o")
        .arg(hsaco_out)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute ld.lld: {e}")))?;
    if !link_res.status.success() {
        return Err(CompileError::LoweringError(format!(
            "ld.lld failed ({}): {}",
            link_res.status,
            String::from_utf8_lossy(&link_res.stderr)
        )));
    }
    fs::read(hsaco_out).map_err(|e| CompileError::CacheIo(format!("read Clang AMDGPU HSACO: {e}")))
}

/// Compiles a `.cu` source file directly to an AMDGPU ELF64 `.hsaco` for `target` via upstream
/// `clang++ -x hip -nogpuinc -nogpulib --offload-device-only` + `llc` + `ld.lld` (**zero PTX**, **zero `nvcc`**).
pub fn compile_cu_to_hsaco(
    cu_path: &Path,
    target: IsaTarget,
    cxx_std: &str,
    opt_level: &str,
    extra_cflags: &[String],
) -> Result<Vec<u8>, CompileError> {
    let clang = require_clang_cxx()?;
    let ws = ClangWorkspace::create()?;
    let obj_out = ws.root.join(format!("device_{}.o", target.as_str()));
    let hsaco_out = ws.root.join(format!("device_{}.hsaco", target.as_str()));
    let opts = AmdgpuObjOpts {
        target,
        cxx_std,
        opt_level,
        extra_cflags,
        rdc: false,
    };
    compile_cu_to_amdgpu_obj(&clang, &ws, cu_path, &obj_out, &opts)?;
    link_amdgpu_objs_to_hsaco(&clang, &[obj_out], &hsaco_out)
}

/// Compiles and links multiple `.cu` translation units together with `-fgpu-rdc` so cross-TU
/// `extern __device__` calls (e.g. `merkle`'s `ff_p_add`) resolve cleanly inside a single fatbin.
pub fn compile_multi_cu_to_fatbin(
    cu_paths: &[&Path],
    targets: &[IsaTarget],
    mode: ClangDeviceMode,
    cxx_std: &str,
    opt_level: &str,
    extra_cflags: &[String],
) -> Result<(Vec<u8>, Vec<String>), CompileError> {
    if cu_paths.len() == 1 {
        return compile_cu_to_fatbin(cu_paths[0], targets, mode, cxx_std, opt_level, extra_cflags);
    }
    let clang = require_clang_cxx()?;
    let ws = ClangWorkspace::create()?;
    let mut kernel_names = Vec::new();

    match mode {
        ClangDeviceMode::Ptx => {
            let mut ptx_parts = Vec::with_capacity(cu_paths.len());
            for cu in cu_paths {
                ptx_parts.push(compile_cu_to_ptx(cu, cxx_std, opt_level, extra_cflags)?);
            }
            let linked_ptx = crate::fatbin::link_ptx_modules(&ptx_parts)?;
            if let Ok(parsed) = crate::ptx::parse_ptx(&linked_ptx) {
                kernel_names = parsed.kernels.into_iter().map(|k| k.name).collect();
            }
            Ok((build_lz4_ptx_fatbin(&linked_ptx), kernel_names))
        }
        ClangDeviceMode::Amdgpu | ClangDeviceMode::Hybrid => {
            let effective_targets: Vec<IsaTarget> = if targets.is_empty() {
                vec![IsaTarget::Gfx942]
            } else {
                targets.to_vec()
            };
            let mut hsacos = Vec::with_capacity(effective_targets.len());
            for &t in &effective_targets {
                let mut objs = Vec::with_capacity(cu_paths.len());
                let opts = AmdgpuObjOpts {
                    target: t,
                    cxx_std,
                    opt_level,
                    extra_cflags,
                    rdc: true,
                };
                for (idx, cu) in cu_paths.iter().enumerate() {
                    let obj_out = ws.root.join(format!("rdc_{idx}_{}.o", t.as_str()));
                    compile_cu_to_amdgpu_obj(&clang, &ws, cu, &obj_out, &opts)?;
                    objs.push(obj_out);
                }
                let hsaco_out = ws.root.join(format!("rdc_linked_{}.hsaco", t.as_str()));
                let hsaco = link_amdgpu_objs_to_hsaco(&clang, &objs, &hsaco_out)?;
                if kernel_names.is_empty() {
                    if let Ok(img) = parse_hsaco(&hsaco) {
                        kernel_names = img.kernels.into_iter().map(|k| k.name).collect();
                    }
                }
                hsacos.push((t, hsaco));
            }
            let fallback_ptx = if mode == ClangDeviceMode::Hybrid {
                let mut parts = Vec::with_capacity(cu_paths.len());
                let mut nvptx_missing = false;
                for cu in cu_paths {
                    match compile_cu_to_ptx(cu, cxx_std, opt_level, extra_cflags) {
                        Ok(ptx) => parts.push(ptx),
                        Err(e)
                            if e.to_string().contains("nvptx64")
                                || e.to_string().contains("No available targets") =>
                        {
                            nvptx_missing = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                if nvptx_missing || parts.is_empty() {
                    None
                } else {
                    Some(crate::fatbin::link_ptx_modules(&parts)?)
                }
            } else {
                None
            };
            Ok((build_hybrid_fatbin(&hsacos, fallback_ptx.as_deref()), kernel_names))
        }
    }
}

const CUDACC_COMPAT_DEFINES: [&str; 4] = [
    "-D__CUDACC__=1",
    "-D__CUDACC_VER_MAJOR__=12",
    "-D__CUDACC_VER_MINOR__=8",
    "-D__CUDACC_VER_BUILD__=93",
];

fn rewrite_cuda_link_flag(flag: &str) -> Option<&str> {
    match flag {
        "-lcudadevrt" | "-lculibos" => None,
        "-lcudart_static" => Some("-lcudart"),
        other => Some(other),
    }
}

/// Compiles a `.cu` source file to portable `sm_80` PTX assembly via upstream
/// `clang++ -x cuda -nocudainc -nocudalib --cuda-device-only` (**zero `nvcc`**).
pub fn compile_cu_to_ptx(
    cu_path: &Path,
    cxx_std: &str,
    opt_level: &str,
    extra_cflags: &[String],
) -> Result<String, CompileError> {
    let clang = require_clang_cxx()?;
    let ws = ClangWorkspace::create()?;
    let ptx_out = ws.root.join("device_sm80.ptx");

    let std_flag = format!("-std={cxx_std}");
    let opt_flag = format!("-{}", opt_level.trim_start_matches('-'));
    let dev_flags = filter_device_compatible_flags(extra_cflags);

    let mut cmd = Command::new(&clang);
    cmd.args(CUDACC_COMPAT_DEFINES);
    cmd.args([
        "-x",
        "cuda",
        &std_flag,
        "-nocudainc",
        "-nocudalib",
        "--cuda-device-only",
        "--cuda-gpu-arch=sm_80",
        "-Xclang",
        "-target-sdk-version=12.3",
        "-Xclang",
        "-target-feature",
        "-Xclang",
        "+ptx78",
        &opt_flag,
        "-include",
        "amda_cuda_device.h",
        "-isystem",
    ])
    .arg(&ws.include_dir)
    .args(&dev_flags)
    .arg("-S")
    .arg(cu_path)
    .arg("-o")
    .arg(&ptx_out);

    let out = cmd.output().map_err(|e| {
        CompileError::LoweringError(format!("failed to execute {}: {e}", clang.display()))
    })?;
    if !out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "clang++ NVPTX device compile failed ({}):\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }

    fs::read_to_string(&ptx_out)
        .map_err(|e| CompileError::CacheIo(format!("read Clang PTX output: {e}")))
}

/// Compiles a `.cu` source file to a relocatable-device-code (`-fgpu-rdc`) `0xBA55ED50` fatbin
/// carrying unlinked `ET_REL` `EM_AMDGPU` objects (and optional PTX fallback) for later relinking
/// across separately compiled `-c` object files.
fn compile_cu_to_rdc_fatbin(
    cu_path: &Path,
    targets: &[IsaTarget],
    mode: ClangDeviceMode,
    cxx_std: &str,
    opt_level: &str,
    extra_cflags: &[String],
) -> Result<(Vec<u8>, Vec<String>), CompileError> {
    let clang = require_clang_cxx()?;
    let ws = ClangWorkspace::create()?;
    let mut kernel_names = Vec::new();
    match mode {
        ClangDeviceMode::Ptx => {
            let ptx = compile_cu_to_ptx(cu_path, cxx_std, opt_level, extra_cflags)?;
            if let Ok(parsed) = crate::ptx::parse_ptx(&ptx) {
                kernel_names = parsed.kernels.into_iter().map(|k| k.name).collect();
            }
            Ok((build_lz4_ptx_fatbin(&ptx), kernel_names))
        }
        ClangDeviceMode::Amdgpu | ClangDeviceMode::Hybrid => {
            let effective_targets: Vec<IsaTarget> = if targets.is_empty() {
                vec![IsaTarget::Gfx942]
            } else {
                targets.to_vec()
            };
            let mut rel_objs = Vec::with_capacity(effective_targets.len());
            for &t in &effective_targets {
                let obj_out = ws.root.join(format!("rdc_unit_{}.o", t.as_str()));
                let opts = AmdgpuObjOpts {
                    target: t,
                    cxx_std,
                    opt_level,
                    extra_cflags,
                    rdc: true,
                };
                compile_cu_to_amdgpu_obj(&clang, &ws, cu_path, &obj_out, &opts)?;
                let obj_bytes = fs::read(&obj_out)
                    .map_err(|e| CompileError::CacheIo(format!("read RDC AMDGPU obj: {e}")))?;
                rel_objs.push((t, obj_bytes));
            }
            let fallback_ptx = if mode == ClangDeviceMode::Hybrid {
                match compile_cu_to_ptx(cu_path, cxx_std, opt_level, extra_cflags) {
                    Ok(ptx) => {
                        if let Ok(parsed) = crate::ptx::parse_ptx(&ptx) {
                            kernel_names = parsed.kernels.into_iter().map(|k| k.name).collect();
                        }
                        Some(ptx)
                    }
                    Err(e)
                        if e.to_string().contains("nvptx64")
                            || e.to_string().contains("No available targets") =>
                    {
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            Ok((build_hybrid_fatbin(&rel_objs, fallback_ptx.as_deref()), kernel_names))
        }
    }
}

/// Compiles a `.cu` source file into a `0xBA55ED50` fatbin under `mode` (`Hybrid`, `Amdgpu`, or `Ptx`).
pub fn compile_cu_to_fatbin(
    cu_path: &Path,
    targets: &[IsaTarget],
    mode: ClangDeviceMode,
    cxx_std: &str,
    opt_level: &str,
    extra_cflags: &[String],
) -> Result<(Vec<u8>, Vec<String>), CompileError> {
    let mut kernel_names = Vec::new();
    match mode {
        ClangDeviceMode::Ptx => {
            let ptx = compile_cu_to_ptx(cu_path, cxx_std, opt_level, extra_cflags)?;
            if let Ok(parsed) = crate::ptx::parse_ptx(&ptx) {
                kernel_names = parsed.kernels.into_iter().map(|k| k.name).collect();
            }
            Ok((build_lz4_ptx_fatbin(&ptx), kernel_names))
        }
        ClangDeviceMode::Amdgpu | ClangDeviceMode::Hybrid => {
            let effective_targets: Vec<IsaTarget> = if targets.is_empty() {
                vec![IsaTarget::Gfx942]
            } else {
                targets.to_vec()
            };
            let mut hsacos = Vec::with_capacity(effective_targets.len());
            let mut hip_fallback_err: Option<CompileError> = None;
            for &t in &effective_targets {
                match compile_cu_to_hsaco(cu_path, t, cxx_std, opt_level, extra_cflags) {
                    Ok(hsaco) => {
                        if kernel_names.is_empty() {
                            if let Ok(img) = parse_hsaco(&hsaco) {
                                kernel_names = img.kernels.into_iter().map(|k| k.name).collect();
                            }
                        }
                        hsacos.push((t, hsaco));
                    }
                    Err(e) if mode == ClangDeviceMode::Hybrid => {
                        hip_fallback_err = Some(e);
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
            if let Some(hip_err) = hip_fallback_err {
                match compile_cu_to_ptx(cu_path, cxx_std, opt_level, extra_cflags) {
                    Ok(ptx) => {
                        if let Ok(parsed) = crate::ptx::parse_ptx(&ptx) {
                            kernel_names = parsed.kernels.into_iter().map(|k| k.name).collect();
                        }
                        return Ok((build_lz4_ptx_fatbin(&ptx), kernel_names));
                    }
                    Err(ptx_err) => {
                        return Err(CompileError::LoweringError(format!(
                            "{hip_err}\nPTX fallback also failed:\n{ptx_err}"
                        )));
                    }
                }
            }
            let fallback_ptx = if mode == ClangDeviceMode::Hybrid {
                match compile_cu_to_ptx(cu_path, cxx_std, opt_level, extra_cflags) {
                    Ok(ptx) => Some(ptx),
                    // AMDGPU-only LLVM builds (e.g. ROCm `clang++` built without NVPTX) cleanly
                    // produce multi-SKU native AMDGPU HSACO fatbins with zero NVPTX requirement.
                    Err(e)
                        if e.to_string().contains("nvptx64")
                            || e.to_string().contains("No available targets") =>
                    {
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            let fatbin = build_hybrid_fatbin(&hsacos, fallback_ptx.as_deref());
            Ok((fatbin, kernel_names))
        }
    }
}

fn discover_amda_lib_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push = |p: PathBuf| {
        if p.is_dir() && !dirs.contains(&p) {
            dirs.push(p);
        }
    };

    if let Some(explicit) = env::var_os("AMDA_LIB_DIR").filter(|v| !v.is_empty()) {
        push(PathBuf::from(explicit));
    }
    for prefix in discover_amda_install_prefixes() {
        push(prefix.join("lib"));
        push(prefix.clone());
    }
    if let Ok(cwd) = env::current_dir() {
        push(cwd.join("target").join("release"));
        push(cwd.join("target").join("debug"));
    }
    // Walk ancestors of `current_exe()` so `cargo run -p amda-cli -- cc` finds `target/{debug,release}`.
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            push(dir.to_path_buf());
            if let Some(parent) = dir.parent() {
                push(parent.to_path_buf());
            }
        }
    }
    dirs
}

fn has_lib_in_dir(dir: &Path, stem: &str) -> bool {
    for ext in ["so", "dylib", "so.1", "so.12", "so.2"] {
        if dir.join(format!("lib{stem}.{ext}")).exists() {
            return true;
        }
    }
    false
}

/// Full end-to-end driver for `amda cc` / `amda-nvcc`: compiles `.cu` device kernels + host C++/C
/// translation units with `-fcuda-include-gpubinary` and links against AMDA's drop-in libraries.
pub fn build_cu_target(opts: &ClangBuildOptions) -> Result<ClangBuildSummary, CompileError> {
    if opts.inputs.is_empty() {
        return Err(CompileError::LoweringError(
            "no input source or object files provided to amda cc".to_owned(),
        ));
    }
    let clang = require_clang_cxx()?;
    let ws = ClangWorkspace::create()?;

    match opts.output_kind {
        ClangOutputKind::Ptx => {
            let cu = &opts.inputs[0];
            let ptx = compile_cu_to_ptx(cu, &opts.cxx_std, &opts.opt_level, &opts.extra_cflags)?;
            let k_names = crate::ptx::parse_ptx(&ptx)
                .map(|m| m.kernels.into_iter().map(|k| k.name).collect())
                .unwrap_or_default();
            fs::write(&opts.output, ptx.as_bytes())
                .map_err(|e| CompileError::CacheIo(format!("write PTX {}: {e}", opts.output.display())))?;
            return Ok(ClangBuildSummary {
                clang_path: clang,
                output_path: opts.output.clone(),
                mode: ClangDeviceMode::Ptx,
                targets: opts.targets.clone(),
                embedded_fatbin_bytes: 0,
                kernel_names: k_names,
            });
        }
        ClangOutputKind::Hsaco => {
            let cu = &opts.inputs[0];
            let target = opts.targets.first().copied().unwrap_or(IsaTarget::Gfx942);
            let hsaco =
                compile_cu_to_hsaco(cu, target, &opts.cxx_std, &opts.opt_level, &opts.extra_cflags)?;
            let k_names = parse_hsaco(&hsaco)
                .map(|m| m.kernels.into_iter().map(|k| k.name).collect())
                .unwrap_or_default();
            fs::write(&opts.output, &hsaco).map_err(|e| {
                CompileError::CacheIo(format!("write HSACO {}: {e}", opts.output.display()))
            })?;
            return Ok(ClangBuildSummary {
                clang_path: clang,
                output_path: opts.output.clone(),
                mode: ClangDeviceMode::Amdgpu,
                targets: vec![target],
                embedded_fatbin_bytes: hsaco.len(),
                kernel_names: k_names,
            });
        }
        ClangOutputKind::Fatbin => {
            let cu = &opts.inputs[0];
            let (fatbin, k_names) = compile_cu_to_fatbin(
                cu,
                &opts.targets,
                opts.mode,
                &opts.cxx_std,
                &opts.opt_level,
                &opts.extra_cflags,
            )?;
            let fb_len = fatbin.len();
            fs::write(&opts.output, &fatbin).map_err(|e| {
                CompileError::CacheIo(format!("write fatbin {}: {e}", opts.output.display()))
            })?;
            return Ok(ClangBuildSummary {
                clang_path: clang,
                output_path: opts.output.clone(),
                mode: opts.mode,
                targets: opts.targets.clone(),
                embedded_fatbin_bytes: fb_len,
                kernel_names: k_names,
            });
        }
        ClangOutputKind::ObjectFile | ClangOutputKind::SharedLib | ClangOutputKind::Executable => {}
    }

    let std_flag = format!("-std={}", opts.cxx_std);
    let opt_flag = format!("-{}", opts.opt_level.trim_start_matches('-'));
    let mut compiled_objs = Vec::new();
    let mut passthrough_objs = Vec::new();
    let mut total_fatbin_bytes = 0usize;
    let mut all_kernels = Vec::new();

    // When multiple `.cu` files are compiled together into a single executable or shared library,
    // link their device objects together with `-fgpu-rdc` so cross-TU `extern __device__` symbols
    // (such as `merkle`'s `ff_p_add`) resolve inside one combined fatbin.
    let cu_inputs: Vec<&Path> = opts
        .inputs
        .iter()
        .filter(|p| is_cuda_source_input(p, opts.force_cuda_language))
        .map(PathBuf::as_path)
        .collect();
    let multi_cu_fb_path: Option<PathBuf> = if cu_inputs.len() > 1
        && opts.output_kind != ClangOutputKind::ObjectFile
    {
        let (fatbin, k_names) = compile_multi_cu_to_fatbin(
            &cu_inputs,
            &opts.targets,
            opts.mode,
            &opts.cxx_std,
            &opts.opt_level,
            &opts.extra_cflags,
        )?;
        total_fatbin_bytes = fatbin.len();
        all_kernels = k_names;
        let fb_path = ws.root.join("rdc_linked.fatbin");
        fs::write(&fb_path, &fatbin)
            .map_err(|e| CompileError::CacheIo(format!("write linked RDC fatbin: {e}")))?;
        Some(fb_path)
    } else {
        None
    };
    for (idx, input) in opts.inputs.iter().enumerate() {
        let ext = input
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if is_cuda_source_input(input, opts.force_cuda_language) {
            // Every host TU registers its own `__global__` `hostFun` stubs against the linked
            // RDC fatbin when multiple `.cu` inputs are compiled together.
            let fb_path = if let Some(ref linked_fb) = multi_cu_fb_path {
                linked_fb.clone()
            } else if opts.output_kind == ClangOutputKind::ObjectFile
                && extra_cflags_request_rdc(&opts.extra_cflags)
            {
                let (fatbin, k_names) = compile_cu_to_rdc_fatbin(
                    input,
                    &opts.targets,
                    opts.mode,
                    &opts.cxx_std,
                    &opts.opt_level,
                    &opts.extra_cflags,
                )?;
                total_fatbin_bytes += fatbin.len();
                for k in k_names {
                    if !all_kernels.contains(&k) {
                        all_kernels.push(k);
                    }
                }
                let p = ws.root.join(format!("unit_{idx}.fatbin"));
                fs::write(&p, &fatbin)
                    .map_err(|e| CompileError::CacheIo(format!("write temp RDC fatbin: {e}")))?;
                p
            } else {
                let (fatbin, k_names) = compile_cu_to_fatbin(
                    input,
                    &opts.targets,
                    opts.mode,
                    &opts.cxx_std,
                    &opts.opt_level,
                    &opts.extra_cflags,
                )?;
                total_fatbin_bytes += fatbin.len();
                for k in k_names {
                    if !all_kernels.contains(&k) {
                        all_kernels.push(k);
                    }
                }
                let p = ws.root.join(format!("unit_{idx}.fatbin"));
                fs::write(&p, &fatbin)
                    .map_err(|e| CompileError::CacheIo(format!("write temp fatbin: {e}")))?;
                p
            };

            let obj_out = if opts.output_kind == ClangOutputKind::ObjectFile && opts.inputs.len() == 1
            {
                opts.output.clone()
            } else {
                ws.root.join(format!("unit_{idx}.o"))
            };

            let mut host_cmd = Command::new(&clang);
            if opts.hip_language {
                let first_target = opts.targets.first().copied().unwrap_or(IsaTarget::Gfx942);
                let arch_flag = format!("--offload-arch={}", first_target.as_str());
                host_cmd
                    .args([
                        "-x",
                        "hip",
                        &std_flag,
                        "-nogpuinc",
                        "-nogpulib",
                        "--offload-host-only",
                        &arch_flag,
                        "-Xclang",
                        "-fcuda-include-gpubinary",
                        "-Xclang",
                    ])
                    .arg(&fb_path)
                    .args(["-include", "amda_cuda_device.h", "-isystem"])
                    .arg(&ws.include_dir)
                    .arg(&opt_flag);
            } else {
                host_cmd
                    .args(CUDACC_COMPAT_DEFINES)
                    .args([
                        "-x",
                        "cuda",
                        &std_flag,
                        "-nocudainc",
                        "-nocudalib",
                        "--cuda-host-only",
                        "-Xclang",
                        "-target-sdk-version=12.3",
                        "-Xclang",
                        "-fcuda-include-gpubinary",
                        "-Xclang",
                    ])
                    .arg(&fb_path)
                    .args(["-include", "amda_cuda_device.h", "-isystem"])
                    .arg(&ws.include_dir)
                    .arg(&opt_flag);
            }
            if opts.output_kind == ClangOutputKind::SharedLib {
                host_cmd.arg("-fPIC");
            }
            host_cmd
                .args(&opts.extra_cflags)
                .arg("-c")
                .arg(input)
                .arg("-o")
                .arg(&obj_out);

            if opts.verbose {
                eprintln!("[amda cc] host compile: {host_cmd:?}");
            }
            let out = host_cmd.output().map_err(|e| {
                CompileError::LoweringError(format!("failed to execute host clang++: {e}"))
            })?;
            if !out.status.success() {
                return Err(CompileError::LoweringError(format!(
                    "clang++ CUDA host compile failed ({}):\n{}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                )));
            }
            sanitize_ephemeral_workspace_from_depfile(&opts.extra_cflags, &obj_out, &ws.root);
            compiled_objs.push(obj_out);
        } else if matches!(ext, "c" | "cc" | "cpp" | "cxx") {
            let obj_out = if opts.output_kind == ClangOutputKind::ObjectFile && opts.inputs.len() == 1
            {
                opts.output.clone()
            } else {
                ws.root.join(format!("unit_{idx}.o"))
            };
            let mut host_cmd = Command::new(&clang);
            if ext == "c" {
                host_cmd.args(["-x", "c"]);
            } else {
                host_cmd.arg(&std_flag);
            }
            host_cmd.arg("-isystem").arg(&ws.include_dir).arg(&opt_flag);
            if opts.output_kind == ClangOutputKind::SharedLib {
                host_cmd.arg("-fPIC");
            }
            host_cmd
                .args(&opts.extra_cflags)
                .arg("-c")
                .arg(input)
                .arg("-o")
                .arg(&obj_out);
            let out = host_cmd.output().map_err(|e| {
                CompileError::LoweringError(format!("failed to execute host clang++: {e}"))
            })?;
            if !out.status.success() {
                return Err(CompileError::LoweringError(format!(
                    "clang++ host compile failed ({}):\n{}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                )));
            }
            sanitize_ephemeral_workspace_from_depfile(&opts.extra_cflags, &obj_out, &ws.root);
            compiled_objs.push(obj_out);
        } else {
            passthrough_objs.push(input.clone());
        }
    }

    if opts.output_kind == ClangOutputKind::ObjectFile {
        if opts.device_link_only && compiled_objs.is_empty() {
            // `nvcc -dlink a.o b.o -o dlink.o`: relink any embedded RDC device payloads and emit
            // a valid host object at `opts.output` so CMake/Ninja separable builds succeed.
            let mut obj_payloads = Vec::new();
            for obj_path in &passthrough_objs {
                if let Ok(bytes) = fs::read(obj_path) {
                    let p = collect_device_payloads_from_object(&bytes);
                    if !p.is_empty() {
                        obj_payloads.push(p);
                    }
                }
            }
            if let Some((relinked_fb, relinked_kernels)) =
                relink_object_device_payloads(&obj_payloads, &[])?
            {
                total_fatbin_bytes = relinked_fb.len();
                all_kernels = relinked_kernels;
                #[cfg(target_os = "linux")]
                {
                    let stub_o = compile_embedded_relfatbin_stub(&clang, &ws, &relinked_fb, true)?;
                    fs::copy(&stub_o, &opts.output).map_err(|e| {
                        CompileError::CacheIo(format!(
                            "copy dlink object to {}: {e}",
                            opts.output.display()
                        ))
                    })?;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let stub_c = ws.root.join("amda_dlink_stub.c");
                    fs::write(&stub_c, "int __amda_dlink_stub(void) { return 0; }\n")
                        .map_err(|e| CompileError::CacheIo(format!("write dlink stub: {e}")))?;
                    let out = Command::new(&clang)
                        .args(["-x", "c", "-c"])
                        .arg(&stub_c)
                        .arg("-o")
                        .arg(&opts.output)
                        .output()
                        .map_err(|e| {
                            CompileError::LoweringError(format!("compile dlink stub: {e}"))
                        })?;
                    if !out.status.success() {
                        return Err(CompileError::LoweringError(format!(
                            "clang dlink stub failed: {}",
                            String::from_utf8_lossy(&out.stderr)
                        )));
                    }
                }
            } else {
                let stub_c = ws.root.join("amda_dlink_empty.c");
                fs::write(&stub_c, "int __amda_dlink_stub(void) { return 0; }\n")
                    .map_err(|e| CompileError::CacheIo(format!("write dlink stub: {e}")))?;
                let out = Command::new(&clang)
                    .args(["-x", "c", "-c"])
                    .arg(&stub_c)
                    .arg("-o")
                    .arg(&opts.output)
                    .output()
                    .map_err(|e| {
                        CompileError::LoweringError(format!("compile empty dlink stub: {e}"))
                    })?;
                if !out.status.success() {
                    return Err(CompileError::LoweringError(format!(
                        "clang empty dlink stub failed: {}",
                        String::from_utf8_lossy(&out.stderr)
                    )));
                }
            }
        }
        return Ok(ClangBuildSummary {
            clang_path: clang,
            output_path: opts.output.clone(),
            mode: opts.mode,
            targets: opts.targets.clone(),
            embedded_fatbin_bytes: total_fatbin_bytes,
            kernel_names: all_kernels,
        });
    }

    // Separate `-c` RDC relinking: inspect passthrough `.o` inputs for embedded `.nv_fatbin`,
    // `__nv_relfatbin`, or raw `EM_AMDGPU` objects, relink their device payloads into a single
    // combined fatbin, and attach it via `__nv_relfatbin` on Linux ELF links.
    if !passthrough_objs.is_empty() {
        let mut obj_payloads = Vec::new();
        for obj_path in &passthrough_objs {
            if let Ok(bytes) = fs::read(obj_path) {
                let p = collect_device_payloads_from_object(&bytes);
                if !p.is_empty() {
                    obj_payloads.push(p);
                }
            }
        }
        let should_relink =
            should_relink_object_device_payloads(&obj_payloads, !cu_inputs.is_empty());
        if should_relink {
            if let Some((relinked_fb, relinked_kernels)) =
                relink_object_device_payloads(&obj_payloads, &[])?
            {
                total_fatbin_bytes = total_fatbin_bytes.max(relinked_fb.len());
                for k in relinked_kernels {
                    if !all_kernels.contains(&k) {
                        all_kernels.push(k);
                    }
                }
                #[cfg(target_os = "linux")]
                {
                    let stub_o = compile_embedded_relfatbin_stub(
                        &clang,
                        &ws,
                        &relinked_fb,
                        opts.output_kind == ClangOutputKind::SharedLib,
                    )?;
                    compiled_objs.push(stub_o);
                }
            }
        }
    }

    // For `-x hip` shared libraries and executables (e.g. TileLang `cython` backend), attach a
    // hidden-visibility bridge forwarding Clang's `__hip*` registration/launch calls directly to
    // `libamda_cuda.so`'s `__cuda*` entry points so zero `libamdhip64.so` is ever mapped.
    if opts.hip_language {
        let bridge_c = ws.root.join("amda_hip_host_bridge.c");
        let bridge_o = ws.root.join("amda_hip_host_bridge.o");
        fs::write(&bridge_c, HIP_HOST_BRIDGE_C)
            .map_err(|e| CompileError::CacheIo(format!("write HIP host bridge: {e}")))?;
        let mut bcmd = Command::new(&clang);
        bcmd.args(["-x", "c", "-O2", "-fvisibility=hidden"]);
        if opts.output_kind == ClangOutputKind::SharedLib {
            bcmd.arg("-fPIC");
        }
        let bout = bcmd
            .arg("-c")
            .arg(&bridge_c)
            .arg("-o")
            .arg(&bridge_o)
            .output()
            .map_err(|e| {
                CompileError::LoweringError(format!("failed to compile HIP host bridge: {e}"))
            })?;
        if !bout.status.success() {
            return Err(CompileError::LoweringError(format!(
                "HIP host bridge compile failed ({}):\n{}",
                bout.status,
                String::from_utf8_lossy(&bout.stderr)
            )));
        }
        compiled_objs.push(bridge_o);
    }

    // Link host executable or shared library against AMDA's CUDA (+ optional cuBLAS / NCCL) runtime.
    let mut link_cmd = Command::new(&clang);
    #[cfg(target_os = "linux")]
    {
        link_cmd.args(["--rtlib=libgcc", "--unwindlib=libgcc"]);
    }
    if opts.output_kind == ClangOutputKind::SharedLib {
        link_cmd.arg("-shared");
    }
    for obj in &compiled_objs {
        link_cmd.arg(obj);
    }
    for obj in &passthrough_objs {
        link_cmd.arg(obj);
    }

    let lib_dirs = discover_amda_lib_dirs();
    let mut linked_cuda = false;
    let mut linked_cublas = !opts.link_cublas;
    let mut linked_nccl = !opts.link_nccl;

    for dir in &lib_dirs {
        link_cmd.arg(format!("-L{}", dir.display()));
        link_cmd.arg(format!("-Wl,-rpath,{}", dir.display()));
        if !linked_cuda {
            if has_lib_in_dir(dir, "amda_cuda") {
                link_cmd.arg("-lamda_cuda");
                linked_cuda = true;
            } else if has_lib_in_dir(dir, "cudart") {
                link_cmd.arg("-lcudart");
                if has_lib_in_dir(dir, "cuda") {
                    link_cmd.arg("-lcuda");
                }
                linked_cuda = true;
            }
        }
        if !linked_cublas {
            if has_lib_in_dir(dir, "amda_cublas") {
                link_cmd.arg("-lamda_cublas");
                linked_cublas = true;
            } else if has_lib_in_dir(dir, "cublas") {
                link_cmd.arg("-lcublas");
                linked_cublas = true;
            }
        }
        if !linked_nccl {
            if has_lib_in_dir(dir, "amda_nccl") {
                link_cmd.arg("-lamda_nccl");
                linked_nccl = true;
            } else if has_lib_in_dir(dir, "nccl") {
                link_cmd.arg("-lnccl");
                linked_nccl = true;
            }
        }
    }

    for flag in &opts.extra_ldflags {
        if let Some(mapped) = rewrite_cuda_link_flag(flag) {
            link_cmd.arg(mapped);
        }
    }
    if cfg!(target_os = "linux") {
        link_cmd.args(["-ldl", "-lpthread", "-lm"]);
    }
    link_cmd.arg("-o").arg(&opts.output);

    if opts.verbose {
        eprintln!("[amda cc] link: {link_cmd:?}");
    }
    let out = link_cmd.output().map_err(|e| {
        CompileError::LoweringError(format!("failed to execute clang++ linker: {e}"))
    })?;
    if !out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "clang++ link failed ({}):\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }

    Ok(ClangBuildSummary {
        clang_path: clang,
        output_path: opts.output.clone(),
        mode: opts.mode,
        targets: opts.targets.clone(),
        embedded_fatbin_bytes: total_fatbin_bytes,
        kernel_names: all_kernels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fatbin::{inspect_module_bytes_for_target, ExtractedInput};

    #[test]
    fn clang_cu_frontend_compiles_zero_nvcc_amdgpu_hsaco_and_hybrid_fatbin() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if !tc.has_clang_cu_frontend() {
            return;
        }
        let ws = ClangWorkspace::create().expect("workspace");
        let cu_path = ws.root.join("sample.cu");
        let cu_src = r#"
#include <cuda_runtime.h>

template <typename T>
__global__ void fused_axpy_dot(const T* a, const T* b, T* out, T alpha, unsigned int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = alpha * a[idx] + b[idx];
    }
}

extern "C" void instantiate_templates(const float* a, const float* b, float* o, unsigned int n) {
    fused_axpy_dot<float><<<(n + 255) / 256, 256>>>(a, b, o, 2.5f, n);
}
"#;
        fs::write(&cu_path, cu_src).expect("write sample.cu");

        let (fatbin, kernels) = compile_cu_to_fatbin(
            &cu_path,
            &[IsaTarget::Gfx942, IsaTarget::Gfx1100],
            ClangDeviceMode::Hybrid,
            "c++17",
            "O3",
            &[],
        )
        .expect("hybrid fatbin compile");

        assert_eq!(kernels.len(), 1);
        assert!(
            kernels[0].contains("fused_axpy_dot"),
            "unexpected mangled kernel symbol: {:?}",
            kernels
        );

        // Hardware path (`prefer_native_hsaco = true`) extracts pre-compiled AMDGPU ELF directly!
        match inspect_module_bytes_for_target(&fatbin, Some(IsaTarget::Gfx942), true)
            .expect("extract gfx942 hsaco")
        {
            ExtractedInput::FatbinHsaco(hsaco) => {
                let parsed = parse_hsaco(&hsaco).expect("parse clang gfx942 hsaco");
                assert_eq!(parsed.isa, IsaTarget::Gfx942);
                assert_eq!(parsed.kernels.len(), 1);
                // Verify zero hidden implicit kernargs: 3 pointers (24B) + float (4B) + u32 (4B) = 32B!
                assert_eq!(
                    parsed.kernels[0].kernarg_segment_size, 32,
                    "expected zero implicit kernarg overhead (32B), got {}B",
                    parsed.kernels[0].kernarg_segment_size
                );
            }
            other => panic!("expected FatbinHsaco for gfx942, got {other:?}"),
        }

        // MockBackend / unlisted-SKU path (`prefer_native_hsaco = false`) extracts portable PTX when
        // Clang has NVPTX enabled, or falls back to the matching AMDGPU HSACO on AMDGPU-only Clang builds.
        match inspect_module_bytes_for_target(&fatbin, Some(IsaTarget::Gfx942), false)
            .expect("extract fallback module")
        {
            ExtractedInput::FatbinPtx(ptx) => {
                assert!(ptx.contains("fused_axpy_dot"));
            }
            ExtractedInput::FatbinHsaco(hsaco) => {
                let parsed = parse_hsaco(&hsaco).expect("parse fallback hsaco");
                assert_eq!(parsed.isa, IsaTarget::Gfx942);
            }
            other => panic!("expected FatbinPtx or FatbinHsaco fallback, got {other:?}"),
        }
    }

    #[test]
    fn issue143_headers_and_multi_tu_rdc_compile_cleanly() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if !tc.has_clang_cu_frontend() {
            return;
        }
        let ws = ClangWorkspace::create().expect("workspace");
        let cu_a = ws.root.join("merkle_a.cu");
        let cu_b = ws.root.join("merkle_b.cu");
        fs::write(
            &cu_a,
            r#"
#include <cuda_runtime.h>
#include <cublas_v2.h>

extern __device__ unsigned long ff_p_add(unsigned long a, unsigned long b);

__global__ void issue143_smoke_kernel(
    unsigned long *out,
    const double *in_d,
    int *max_out,
    unsigned long long *umax_out,
    int n
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n) return;
    unsigned long v = ff_p_add((unsigned long)tid, 42UL);
    auto active = __activemask();
    auto bmask = __ballot_sync(active, (tid & 1) == 0);
    int all_ok = __all_sync(active, tid >= 0);
    int any_ok = __any_sync(active, (tid & 1) == 0);
    auto mm = __match_any_sync(active, v);
    int s_i = __shfl_sync(0xffffffff, tid, 0);
    unsigned long long s_u64 = __shfl_xor_sync(-1, (unsigned long long)v, 1);
    double d = in_d[tid];
    double s_d = __shfl_down_sync(0xffffffffu, d, 1u);
    double trig = sin(d) + cos(d) + log(fabs(d) + 1.0) + pow(fabs(d) + 1.0, 0.5)
                + fma(d, 2.0, floor(d) + ceil(d) + rint(d) + round(d))
                + ldexp(d, 1) + (isfinite(d) ? 1.0 : 0.0);
    float f = (float)d;
    float fmath = __log2f(fabsf(f) + 1.0f) + __logf(fabsf(f) + 1.0f)
                + __sinf(f) + __cosf(f) + log1pf(fabsf(f)) + powf(fabsf(f) + 1.0f, 1.5f)
                + rintf(f) + roundf(f);
    unsigned long bits = (unsigned long)(__ffs(tid + 1) + __ffsll((long long)v) + __clz(tid + 1)
                       + __clzll((long long)v + 1LL))
                       + (unsigned long)__umul64hi(s_u64, 3ULL)
                       + (unsigned long)__mul64hi((long long)s_i, 5LL)
                       + (unsigned long)(all_ok + any_ok + (bmask != 0) + (mm != 0));
    unsigned long copied = 0;
    memcpy(&copied, &v, sizeof(copied));
    out[tid] = copied + bits + (unsigned long)(trig + s_d + (double)fmath);
    atomicMax(max_out, tid);
    atomicMax(umax_out, (unsigned long long)v);
}

extern "C" void check_host_header_decls(cublasHandle_t h, cudaStream_t s, cudaEvent_t e, void *p) {
    (void)cudaMemsetAsync(p, 0, 16);
    (void)cudaMemcpyAsync(p, p, 16, cudaMemcpyDeviceToDevice);
    (void)cudaEventRecord(e);
    (void)cudaEventRecord(e, s);
    cuFloatComplex cf = make_cuFloatComplex(1.0f, 2.0f);
    cuDoubleComplex cd = make_cuDoubleComplex(3.0, 4.0);
    cuComplex cc = make_cuComplex(cf.x, cf.y);
    (void)cc;
    (void)cd;
    int mps = cudaDevAttrMultiProcessorCount;
    (void)mps;
    cudaDataType_t dt_i32 = CUDA_R_32I;
    cublasComputeType_t ct_i32 = CUBLAS_COMPUTE_32I;
    cublasComputeType_t ct_i32p = CUBLAS_COMPUTE_32I_PEDANTIC;
    (void)dt_i32;
    (void)ct_i32;
    (void)ct_i32p;
    if (false) {
        (void)cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, &cd, &cd, 1, &cd, 1, &cd, &cd, 1);
        (void)cublasDgemmBatched_64(h, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, nullptr, nullptr, 1, nullptr, 1, nullptr, nullptr, 1, 1);
        (void)cublasDgemmStridedBatched_64(h, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, nullptr, nullptr, 1, 1, nullptr, 1, 1, nullptr, nullptr, 1, 1, 1);
    }
    unsigned long max_ul = ULONG_MAX;
    (void)max_ul;
}
"#,
        )
        .expect("write merkle_a.cu");
        fs::write(
            &cu_b,
            r#"
#include <cuda_runtime.h>
__device__ unsigned long ff_p_add(unsigned long a, unsigned long b) {
    return a + b;
}
"#,
        )
        .expect("write merkle_b.cu");

        let (fatbin, kernels) = compile_multi_cu_to_fatbin(
            &[cu_a.as_path(), cu_b.as_path()],
            &[IsaTarget::Gfx942],
            ClangDeviceMode::Hybrid,
            "c++17",
            "O2",
            &[],
        )
        .expect("multi-TU RDC compile + headers must succeed");
        assert!(
            kernels.iter().any(|k| k.contains("issue143_smoke_kernel")),
            "missing smoke kernel in {kernels:?}"
        );
        let _ = inspect_module_bytes_for_target(&fatbin, Some(IsaTarget::Gfx942), true)
            .expect("extract linked RDC hsaco");

        // Also verify host-pass compilation parses `__ballot_sync` / `__shfl_sync` (`atomicAggregate`).
        let host_clang = require_clang_cxx().expect("clang++");
        let fb_file = ws.root.join("rdc.fatbin");
        let host_obj = ws.root.join("merkle_a.o");
        fs::write(&fb_file, &fatbin).expect("write rdc.fatbin");
        let host_out = Command::new(&host_clang)
            .args([
                "-x",
                "cuda",
                "-std=c++17",
                "-nocudainc",
                "-nocudalib",
                "--cuda-host-only",
                "-Xclang",
                "-target-sdk-version=12.3",
                "-Xclang",
                "-fcuda-include-gpubinary",
                "-Xclang",
            ])
            .arg(&fb_file)
            .args(["-include", "amda_cuda_device.h", "-isystem"])
            .arg(&ws.include_dir)
            .args(["-c"])
            .arg(&cu_a)
            .arg("-o")
            .arg(&host_obj)
            .output()
            .expect("run host clang++");
        assert!(
            host_out.status.success(),
            "host-pass compile failed:\n{}",
            String::from_utf8_lossy(&host_out.stderr)
        );
    }

    fn build_synthetic_host_obj_with_nv_fatbin(fatbin: &[u8]) -> Vec<u8> {
        let shstrtab = b"\0.shstrtab\0.nv_fatbin\0";
        let mut elf = vec![0u8; 64];
        elf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&ELF_ET_REL.to_le_bytes());
        elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        elf[20..24].copy_from_slice(&1u32.to_le_bytes());
        elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        elf[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum
        elf[62..64].copy_from_slice(&1u16.to_le_bytes()); // e_shstrndx

        let shstr_off = elf.len();
        elf.extend_from_slice(shstrtab);
        while !elf.len().is_multiple_of(8) {
            elf.push(0);
        }
        let fb_off = elf.len();
        elf.extend_from_slice(fatbin);
        while !elf.len().is_multiple_of(8) {
            elf.push(0);
        }
        let shoff = elf.len();
        elf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());

        let push_shdr = |buf: &mut Vec<u8>, name_off: u32, off: usize, sz: usize| {
            let mut sh = [0u8; 64];
            sh[0..4].copy_from_slice(&name_off.to_le_bytes());
            sh[24..32].copy_from_slice(&(off as u64).to_le_bytes());
            sh[32..40].copy_from_slice(&(sz as u64).to_le_bytes());
            buf.extend_from_slice(&sh);
        };
        elf.extend_from_slice(&[0u8; 64]); // SHT_NULL
        push_shdr(&mut elf, 1, shstr_off, shstrtab.len());
        push_shdr(&mut elf, 11, fb_off, fatbin.len());
        elf
    }

    #[test]
    fn separate_object_nv_fatbin_relinking_merges_ptx_and_skips_et_rel_hsaco() {
        let ptx_a = r#"
.version 7.8
.target sm_80
.address_size 64
.extern .func (.reg .u32 %r_out) helper_add(.reg .u32 %r_a, .reg .u32 %r_b);
.visible .entry rdc_sep_entry(.param .u64 out_ptr) {
    .reg .b64 %rd<2>;
    .reg .u32 %r<2>;
    ld.param.u64 %rd0, [out_ptr];
    call.uni (%r0), helper_add, (10, 32);
    cvta.to.global.u64 %rd1, %rd0;
    st.global.u32 [%rd1], %r0;
    ret;
}
"#;
        let ptx_b = r#"
.version 7.8
.target sm_80
.address_size 64
.visible .func (.reg .u32 %r_out) helper_add(.reg .u32 %r_a, .reg .u32 %r_b) {
    add.u32 %r_out, %r_a, %r_b;
    ret;
}
"#;
        let fb_a = build_lz4_ptx_fatbin(ptx_a);
        let fb_b = build_lz4_ptx_fatbin(ptx_b);
        let obj_a = build_synthetic_host_obj_with_nv_fatbin(&fb_a);
        let obj_b = build_synthetic_host_obj_with_nv_fatbin(&fb_b);

        let pa = collect_device_payloads_from_object(&obj_a);
        let pb = collect_device_payloads_from_object(&obj_b);
        assert_eq!(pa.ptx_modules.len(), 1);
        assert_eq!(pb.ptx_modules.len(), 1);

        let (linked_fb, kernels) = relink_object_device_payloads(&[pa, pb], &[])
            .expect("relink separate object fatbins")
            .expect("expected combined fatbin");
        assert!(
            kernels.iter().any(|k| k == "rdc_sep_entry"),
            "missing linked kernel name in {kernels:?}"
        );
        match inspect_module_bytes_for_target(&linked_fb, Some(IsaTarget::Gfx942), false)
            .expect("extract linked PTX")
        {
            ExtractedInput::FatbinPtx(ptx) => {
                assert!(
                    !ptx.contains(".extern .func"),
                    "resolved extern decl must be dropped:\n{ptx}"
                );
                assert!(
                    ptx.contains(".visible .func") && ptx.contains("rdc_sep_entry"),
                    "expected both helper_add def and rdc_sep_entry:\n{ptx}"
                );
            }
            other => panic!("expected FatbinPtx, got {other:?}"),
        }

        // Verify ET_REL AMDGPU ELF inside a hybrid fatbin is ignored by runtime HSACO lookup
        // so it falls back to PTX instead of treating an unlinked object as executable.
        let mut fake_et_rel = vec![0u8; 64];
        fake_et_rel[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        fake_et_rel[4] = 2;
        fake_et_rel[5] = 1;
        fake_et_rel[16..18].copy_from_slice(&ELF_ET_REL.to_le_bytes());
        fake_et_rel[18..20].copy_from_slice(&ELF_EM_AMDGPU.to_le_bytes());
        fake_et_rel[48..52].copy_from_slice(&IsaTarget::Gfx942.to_elf_flags().to_le_bytes());
        let rdc_fb = build_hybrid_fatbin(&[(IsaTarget::Gfx942, fake_et_rel)], Some(ptx_b));
        match inspect_module_bytes_for_target(&rdc_fb, Some(IsaTarget::Gfx942), true)
            .expect("extract fallback from ET_REL fatbin")
        {
            ExtractedInput::FatbinPtx(ptx) => assert!(ptx.contains("helper_add")),
            other => panic!("expected FatbinPtx fallback over ET_REL object, got {other:?}"),
        }
        let rdc_obj = build_synthetic_host_obj_with_nv_fatbin(&rdc_fb);
        let parsed_rdc = collect_device_payloads_from_object(&rdc_obj);
        assert_eq!(parsed_rdc.amdgpu_rel_objs.len(), 1);
        assert!(parsed_rdc.amdgpu_hsacos.is_empty());
        assert_eq!(parsed_rdc.ptx_modules.len(), 1);
    }

    #[test]
    fn clang_workspace_materializes_glibcxx_float128_guard() {
        let ws = ClangWorkspace::create().expect("create workspace");
        let guard = ws.include_dir.join("bits").join("c++config.h");
        let text = fs::read_to_string(&guard).expect("read bits/c++config.h");
        assert!(text.contains("#include_next <bits/c++config.h>"));
        assert!(text.contains("defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)"));
        assert!(text.contains("#undef _GLIBCXX_USE_FLOAT128"));
    }

    #[test]
    fn incbin_relfatbin_asm_and_non_rdc_relink_gating() {
        let asm = format_incbin_relfatbin_asm(Path::new("/tmp/foo.bin"));
        assert!(asm.contains(".section __nv_relfatbin,\"a\",@progbits"));
        assert!(asm.contains(".balign 8"));
        assert!(asm.contains(".incbin \"/tmp/foo.bin\""));
        assert!(asm.contains(".section .note.GNU-stack,\"\",@progbits"));

        let non_rdc = ExtractedObjectDevicePayloads {
            amdgpu_rel_objs: Vec::new(),
            amdgpu_hsacos: vec![(IsaTarget::Gfx942, vec![1, 2, 3])],
            ptx_modules: vec![".visible .entry k() { ret; }".to_owned()],
        };
        assert!(!should_relink_object_device_payloads(
            &[non_rdc.clone(), non_rdc.clone()],
            false
        ));

        let with_rel = ExtractedObjectDevicePayloads {
            amdgpu_rel_objs: vec![(IsaTarget::Gfx942, vec![4, 5, 6])],
            amdgpu_hsacos: Vec::new(),
            ptx_modules: Vec::new(),
        };
        assert!(should_relink_object_device_payloads(&[with_rel], false));

        let with_extern = ExtractedObjectDevicePayloads {
            amdgpu_rel_objs: Vec::new(),
            amdgpu_hsacos: Vec::new(),
            ptx_modules: vec![".extern .func callee();".to_owned()],
        };
        assert!(should_relink_object_device_payloads(
            &[non_rdc, with_extern],
            false
        ));
    }

    #[test]
    fn nvcc_cli_flag_parity_parses_torch_cpp_extension_flashinfer_and_ninja_flags() {
        for vflag in ["--version", "-V"] {
            let act = parse_nvcc_cli_args(&[vflag.to_owned()]).expect("parse version");
            assert!(matches!(act, NvccCliAction::Version));
        }
        assert!(AMDA_NVCC_VERSION_BANNER.contains("release 12.8, V12.8.93"));

        let split = split_nvcc_comma_options("-fPIC,-O3,\"-DFOO=a,b\",'-DBAR=c,d',-fno-gnu-unique");
        assert_eq!(
            split,
            vec!["-fPIC", "-O3", "-DFOO=a,b", "-DBAR=c,d", "-fno-gnu-unique"]
        );

        let raw: Vec<String> = [
            "-gencode",
            "arch=compute_80,code=sm_80",
            "-gencode=arch=compute_90a,code=[sm_90a,compute_90a]",
            "-arch=sm_89",
            "--gpu-code=sm_89",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--extended-lambda",
            "--use_fast_math",
            "--threads",
            "4",
            "-t=2",
            "-Xcompiler",
            "-fPIC,-O2,-fno-gnu-unique",
            "-Xcompiler=-Wall,\"-DSTR=x,y\"",
            "-Xcompiler",
            "-Wmissing-declarations -Wmissing-noreturn \"-DMSG=a b\"",
            "-Xcudafe",
            "--diag_suppress=177",
            "-Xptxas=-v,-O3",
            "-Xfatbin",
            "-compress-all",
            "-compress-mode=size",
            "--diag-suppress=20012,186",
            "-Wno-deprecated-gpu-targets",
            "--generate-line-info",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U",
            "__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-isystem",
            "/tmp/fake_sys",
            "-iquote",
            "/tmp/fake_quote",
            "-include",
            "stdint.h",
            "-MMD",
            "-MT",
            "build/op.cu.o",
            "-MF",
            "build/op.cu.o.d",
            "-MP",
            "-x",
            "cu",
            "-c",
            "csrc/op.cu",
            "-o",
            "build/op.cu.o",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let act = parse_nvcc_cli_args(&raw).expect("parse simulated cpp_extension nvcc CLI");
        let NvccCliAction::Build {
            opts,
            explicit_targets,
        } = act
        else {
            panic!("expected Build action");
        };
        assert!(!explicit_targets);
        assert!(opts.force_cuda_language);
        assert_eq!(opts.output_kind, ClangOutputKind::ObjectFile);
        assert_eq!(opts.output, PathBuf::from("build/op.cu.o"));
        assert_eq!(opts.inputs, vec![PathBuf::from("csrc/op.cu")]);
        assert_eq!(opts.opt_level, "O2");
        for expected in [
            "-ffast-math",
            "-gline-tables-only",
            "-fPIC",
            "-Wall",
            "-DSTR=x,y",
            "-Wmissing-declarations",
            "-Wmissing-noreturn",
            "-DMSG=a b",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-isystem",
            "-iquote",
            "-include",
            "-MMD",
            "-MT",
            "-MF",
            "-MP",
        ] {
            assert!(
                opts.extra_cflags.iter().any(|f| f == expected),
                "missing expected translated flag '{expected}' in {:?}",
                opts.extra_cflags
            );
        }
        assert!(
            !opts.extra_cflags.iter().any(|f| f == "-fno-gnu-unique"),
            "-fno-gnu-unique must be filtered out for Clang compatibility"
        );

        let dev_flags = filter_device_compatible_flags(&opts.extra_cflags);
        assert!(dev_flags.iter().any(|f| f == "-ffast-math"));
        assert!(dev_flags.iter().any(|f| f == "-gline-tables-only"));
        assert!(dev_flags.iter().any(|f| f == "-iquote"));
        assert!(!dev_flags.iter().any(|f| f == "-MMD" || f == "-MF" || f == "-MT"));
    }

    #[test]
    fn clean_room_standard_cuda_headers_compile_with_clang_and_emit_ninja_depfile() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if !tc.has_clang_cu_frontend() {
            return;
        }
        let tmp = env::temp_dir().join(format!("amda_m12_hdr_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("create temp test dir");

        let user_hdr = tmp.join("user_tile.cuh");
        fs::write(&user_hdr, "#pragma once\n#define USER_TILE_SCALE 2.0f\n").unwrap();

        let cu_path = tmp.join("day0_jit_kernel.cu");
        let obj_path = tmp.join("day0_jit_kernel.cu.o");
        let dep_path = tmp.join("day0_jit_kernel.cu.o.d");
        fs::write(
            &cu_path,
            r#"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <device_launch_parameters.h>
#include <vector_types.h>
#include <vector_functions.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <curand_kernel.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <nvToolsExt.h>
#include <nvtx3/nvToolsExt.h>
#include "user_tile.cuh"

namespace cg = cooperative_groups;
using namespace nvcuda;

__global__ void m12_day0_all_headers_kernel(
    const float *src,
    __half *out_h,
    __nv_bfloat16 *out_bf,
    __nv_fp8_storage_t *out_fp8,
    float *out_wmma,
    unsigned int n
) {
    __shared__ float smem_stage[32];
    cg::thread_block blk = cg::this_thread_block();
    cg::memcpy_async(blk, smem_stage, 32, src, 32);
    cg::wait(blk);

    unsigned int tid = blk.thread_rank();
    if (tid < n) {
        curandStatePhilox4_32_10_t rng;
        curand_init(1234ULL, (unsigned long long)tid, 0ULL, &rng);
        float noise = curand_uniform(&rng) * 0.01f;

        float v = smem_stage[tid & 31u] * USER_TILE_SCALE + noise;
        __half h = __float2half(v);
        __half2 h2 = __floats2half2_rn(v, v + 1.0f);
        h2 = __hfma2(h2, h2, __hadd2(h2, __hmul2(h2, h2)));
        out_h[tid] = __hfma(h, h, __float2half(__low2float(h2) + __high2float(h2)));

        __nv_bfloat16 bf = __float2bfloat16(v);
        __nv_bfloat162 bf2 = __floats2bfloat162_rn(v, 0.5f);
        bf2 = __hfma2(bf2, bf2, bf2);
        out_bf[tid] = __hadd(bf, __hmul(bf, __float2bfloat16(__bfloat162float(bf2.x))));

        __nv_fp8_storage_t fp8 = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        __half_raw hr = __nv_cvt_fp8_to_halfraw(fp8, __NV_E4M3);
        __nv_fp8_e4m3 e4(v + __half2float(__half(hr)));
        out_fp8[tid] = e4.__x;
    }

    if (blk.size() >= 32) {
        __shared__ __half wmma_a[256];
        __shared__ __half wmma_b[256];
        for (unsigned int i = tid; i < 256; i += blk.size()) {
            wmma_a[i] = __float2half(1.0f);
            wmma_b[i] = __float2half(0.5f);
        }
        blk.sync();
        if (tid < 32) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            wmma::load_matrix_sync(fa, wmma_a, 16);
            wmma::load_matrix_sync(fb, wmma_b, 16);
            wmma::mma_sync(fc, fa, fb, fc);
            wmma::store_matrix_sync(out_wmma, fc, 16, wmma::mem_row_major);
        }
    }
}

extern "C" void m12_host_nvtx_entry(const float *src, __half *oh, __nv_bfloat16 *obf, uint8_t *ofp8, float *ow) {
    nvtxRangePushA("m12_day0_launch");
    nvtxMarkA("m12_mark");
    m12_day0_all_headers_kernel<<<1, 64>>>(src, oh, obf, ofp8, ow, 32);
    nvtxRangePop();
}
"#,
        )
        .unwrap();

        let cli_args: Vec<String> = vec![
            "-gencode".into(),
            "arch=compute_80,code=sm_80".into(),
            "--expt-relaxed-constexpr".into(),
            "--expt-extended-lambda".into(),
            "--use_fast_math".into(),
            "--threads=4".into(),
            "-Xcompiler".into(),
            "-fPIC,-O2".into(),
            "--generate-line-info".into(),
            "--targets=gfx942".into(),
            "-iquote".into(),
            tmp.to_string_lossy().into_owned(),
            "-MMD".into(),
            "-MT".into(),
            obj_path.to_string_lossy().into_owned(),
            "-MF".into(),
            dep_path.to_string_lossy().into_owned(),
            "-c".into(),
            cu_path.to_string_lossy().into_owned(),
            "-o".into(),
            obj_path.to_string_lossy().into_owned(),
        ];

        let NvccCliAction::Build { opts, .. } =
            parse_nvcc_cli_args(&cli_args).expect("parse simulated Ninja nvcc CLI")
        else {
            panic!("expected Build action");
        };
        let summary = build_cu_target(&opts).expect("build .cu with all clean-room headers");
        assert!(obj_path.is_file(), "expected compiled .cu.o");
        assert!(dep_path.is_file(), "expected Ninja .cu.o.d dependency file");
        assert!(
            summary
                .kernel_names
                .iter()
                .any(|k| k.contains("m12_day0_all_headers_kernel")),
            "expected kernel symbol in {:?}",
            summary.kernel_names
        );
        let dep_contents = fs::read_to_string(&dep_path).expect("read depfile");
        assert!(
            dep_contents.contains("day0_jit_kernel.cu") && dep_contents.contains("user_tile.cuh"),
            "depfile must track .cu source and user header:\n{dep_contents}"
        );
        assert!(
            !dep_contents.contains("amda_clang_"),
            "depfile must not leak deleted ephemeral workspace headers:\n{dep_contents}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parse_nvcc_cli_supports_tilelang_hipcc_genco_and_shared() {
        let genco_args: Vec<String> = vec![
            "-x",
            "hip",
            "-O3",
            "-c",
            "-gline-tables-only",
            "--offload-arch=gfx942:sramecc+:xnack-",
            "--genco",
            "-std=c++17",
            "-mllvm",
            "-amdgpu-early-inline-all=true",
            "-Rpass-analysis=kernel-resource-usage",
            "-o",
            "kernel.hsaco",
            "kernel.cc",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let NvccCliAction::Build { opts, explicit_targets } =
            parse_nvcc_cli_args(&genco_args).expect("parse hipcc --genco")
        else {
            panic!("expected Build action");
        };
        assert!(explicit_targets);
        assert_eq!(opts.output_kind, ClangOutputKind::Hsaco);
        assert_eq!(opts.mode, ClangDeviceMode::Amdgpu);
        assert_eq!(opts.targets, vec![IsaTarget::Gfx942]);
        assert!(opts.hip_language);
        assert!(opts.force_cuda_language);
        assert!(opts.extra_cflags.iter().any(|f| f == "-mllvm"));
        assert!(opts
            .extra_cflags
            .iter()
            .any(|f| f == "-Rpass-analysis=kernel-resource-usage"));

        // Ensure `--genco` before `-c` also remains sticky.
        let reversed: Vec<String> = vec!["--genco", "-c", "--offload-arch=gfx942", "k.cc"]
            .into_iter()
            .map(String::from)
            .collect();
        let NvccCliAction::Build { opts: rev_opts, .. } =
            parse_nvcc_cli_args(&reversed).expect("parse reversed --genco -c")
        else {
            panic!("expected Build action");
        };
        assert_eq!(rev_opts.output_kind, ClangOutputKind::Hsaco);
        assert_eq!(rev_opts.mode, ClangDeviceMode::Amdgpu);

        let shared_args: Vec<String> = vec![
            "-x",
            "hip",
            "-std=c++17",
            "-fPIC",
            "--offload-arch=gfx942",
            "--shared",
            "--save-temps",
            "wrap.cpp",
            "-o",
            "wrap.so",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let NvccCliAction::Build { opts: sh_opts, .. } =
            parse_nvcc_cli_args(&shared_args).expect("parse hipcc --shared")
        else {
            panic!("expected Build action");
        };
        assert_eq!(sh_opts.output_kind, ClangOutputKind::SharedLib);
        assert!(sh_opts.hip_language);

        let cubin_args: Vec<String> = vec![
            "--cubin",
            "-O3",
            "-arch=sm_89",
            "-std=c++20",
            "-o",
            "tvm_kernels.cubin",
            "tvm_kernels.cu",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let NvccCliAction::Build { opts: cubin_opts, .. } =
            parse_nvcc_cli_args(&cubin_args).expect("parse nvcc --cubin")
        else {
            panic!("expected Build action");
        };
        assert_eq!(cubin_opts.output_kind, ClangOutputKind::Fatbin);
        assert_eq!(cubin_opts.output, PathBuf::from("tvm_kernels.cubin"));
    }

    #[test]
    fn clang_hip_launch_bounds_mfma_gemm_zero_spill_and_cuda_half_math() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if !tc.has_clang_cu_frontend() {
            return;
        }
        let ws = ClangWorkspace::create().expect("workspace");
        let hip_path = ws.root.join("tl_gemm_lb.cc");
        let hsaco_path = ws.root.join("tl_gemm_lb.hsaco");
        fs::write(
            &hip_path,
            r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
using half_t = _Float16;
using float16x4 = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;
using float32x4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;

extern "C" __global__ void __launch_bounds__(128) m16_tl_gemm_lb(
    half_t* __restrict__ A, half_t* __restrict__ B, half_t* __restrict__ C
) {
  extern __shared__ __align__(1024) unsigned char buf_dyn_shmem[];
  half_t* A_shared = (half_t*)(buf_dyn_shmem + 0);
  half_t* B_shared = (half_t*)(buf_dyn_shmem + 16384);
  float C_local[128];
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    float z = (i == 0) ? -HUGE_VALF : 0.0f;
    *(float4*)(C_local + (i * 4)) = make_float4(z, z, z, z);
  }
  for (int ko = 0; ko < 16; ++ko) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      *(uint4*)(A_shared + (ko & 1) * 4096 + i * 1024 + threadIdx.x * 8) =
          *(uint4*)(A + blockIdx.y * 128 * 512 + (i * 32 + (threadIdx.x >> 2)) * 512 + ko * 32 + (threadIdx.x & 3) * 8);
      *(uint4*)(B_shared + (ko & 1) * 4096 + i * 1024 + threadIdx.x * 8) =
          *(uint4*)(B + (ko * 32 + i * 8 + (threadIdx.x >> 4)) * 512 + blockIdx.x * 128 + (threadIdx.x & 15) * 8);
    }
    __syncthreads();
    half_t A_local[16];
    half_t B_local[32];
    for (int ki = 0; ki < 2; ++ki) {
      for (int i = 0; i < 4; ++i) {
        *(uint2*)(A_local + (i * 4)) = *(uint2*)(A_shared + (ko & 1) * 4096 + ki * 2048 + i * 512 + threadIdx.x * 4);
      }
      for (int j = 0; j < 8; ++j) {
        *(uint2*)(B_local + (j * 4)) = *(uint2*)(B_shared + (ko & 1) * 4096 + ki * 2048 + j * 256 + threadIdx.x * 4);
      }
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 8; ++j) {
          *(((float32x4*)C_local) + ((i * 8) + j)) = __builtin_amdgcn_mfma_f32_16x16x16f16(
              *(((float16x4*)B_local) + j),
              *(((float16x4*)A_local) + i),
              *(((float32x4*)C_local) + ((i * 8) + j)), 0, 0, 0);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    float4 v = *(float4*)(C_local + (i * 4));
    C[(blockIdx.y * 128 + (i >> 2) * 16 + (threadIdx.x & 15)) * 512 + blockIdx.x * 128 + (i & 3) * 32 + (threadIdx.x >> 4) * 4] = (half_t)(v.x + v.y + v.z + v.w);
  }
}
"#,
        )
        .unwrap();
        let args: Vec<String> = vec![
            "-x",
            "hip",
            "-O3",
            "-c",
            "--offload-arch=gfx942",
            "--genco",
            "-std=c++17",
            "-o",
            hsaco_path.to_str().unwrap(),
            hip_path.to_str().unwrap(),
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let NvccCliAction::Build { opts, .. } =
            parse_nvcc_cli_args(&args).expect("parse gemm lb cli")
        else {
            panic!("expected Build");
        };
        let summary = build_cu_target(&opts).expect("compile gemm lb HSACO");
        let img = parse_hsaco(&fs::read(&summary.output_path).unwrap()).expect("parse HSACO");
        let k = img
            .kernels
            .iter()
            .find(|k| k.name == "m16_tl_gemm_lb")
            .expect("gemm kernel present");
        assert_eq!(
            k.private_segment_fixed_size, 0,
            "expected 0 B/lane scratch with __launch_bounds__(128) -> amdgpu_flat_work_group_size(1, 128)"
        );

        // Verify CUDA half/bf16 math & float device math headers compile cleanly under -x hip / -x cuda.
        let cu_path = ws.root.join("cuda_math_smoke.cu");
        fs::write(
            &cu_path,
            r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
extern "C" __global__ void m16_cuda_math_smoke(__half *oh, __nv_bfloat16 *ob, float *of) {
    __half h = __float2half(1.5f);
    h = __hadd_rn(__hsub_rn(__hmul_rn(h, h), h), h);
    h = hrsqrt(hsqrt(hrcp(hexp(hexp2(hexp10(hlog(hlog2(hlog10(hsin(hcos(hceil(hfloor(htrunc(hrint(h)))))))))))))));
    __nv_bfloat16 b = __float2bfloat16(1.5f);
    b = __hadd_rn(__hsub_rn(__hmul_rn(b, b), b), b);
    b = hrsqrt(hsqrt(hrcp(hexp(hexp2(hexp10(hlog(hlog2(hlog10(hsin(hcos(hceil(hfloor(htrunc(hrint(b)))))))))))))));
    float f = tanf(0.2f) + sinhf(0.2f) + coshf(0.2f) + atanf(0.2f) + atan2f(0.2f, 0.3f)
            + erff(0.2f) + asinf(0.2f) + acosf(0.2f) + asinhf(0.2f) + acoshf(1.2f) + atanhf(0.2f)
            + fmodf(1.5f, 0.4f) + hypotf(3.0f, 4.0f) + truncf(1.7f) + nearbyintf(1.7f);
    if (signbit(f)) printf("neg %f\n", f);
    oh[0] = h;
    ob[0] = b;
    of[0] = f;
}
"#,
        )
        .unwrap();
        let _hsaco = compile_cu_to_hsaco(&cu_path, IsaTarget::Gfx942, "c++17", "O2", &[])
            .expect("compile CUDA half/bf16/float math smoke to HSACO");

        // Verify CUDA 12.6 macros, fp8/half/bf16 rounding & int converters, ::isnan/::isinf,
        // __cvta_generic_to_shared, and inline PTX fallback via Hybrid -> Ptx fatbin path.
        let ptx_cu_path = ws.root.join("cuda_force_cuda_smoke.cu");
        fs::write(
            &ptx_cu_path,
            r#"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 0))
#include <cuda_fp8.h>
#endif
extern "C" void __assert_fail(const char *, const char *, unsigned int, const char *) noexcept __attribute__((__noreturn__));
__device__ __forceinline__ void tl_device_assert(bool cond) {
    if (!cond) {
        __assert_fail("cond", "f.cu", 1u, "k");
    }
}
extern "C" __global__ void m16_force_cuda_smoke(
    float *out, unsigned char *fp8_out, unsigned int *meta_out
) {
    __shared__ float smem[4];
    smem[0] = out[0];
    unsigned int saddr = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    __half h_rd = __float2half_rd(out[0]);
    __half h_ru = __float2half_ru(out[0]);
    __half h_rz = __float2half_rz(out[0]);
    int hi = __half2int_rn(h_rd);
    __half h_from_i = __int2half_rn(hi);
    __half h_from_u = __uint2half_rn(static_cast<unsigned int>(hi >= 0 ? hi : 0));
    __nv_bfloat16 b_rd = __float2bfloat16_rd(out[0]);
    __nv_bfloat16 b_ru = __float2bfloat16_ru(out[0]);
    __nv_bfloat16 b_rz = __float2bfloat16_rz(out[0]);
    __nv_bfloat16_raw br = b_rd;
    __nv_fp8_storage_t f8 = __nv_cvt_bfloat16raw_to_fp8(br, __NV_SATFINITE, __NV_E4M3);
    float f = __half2float(__hmax_nan(h_ru, h_rz))
            + __half2float(__hadd_rn(h_from_i, h_from_u))
            + __bfloat162float(__hmax_nan(b_ru, b_rz));
    if (::isnan(f) || ::isinf(f)) f = __saturatef(f);
    tl_device_assert(saddr != 0u);
    unsigned int lid = 0u;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lid));
    out[0] = f;
    fp8_out[0] = f8;
    meta_out[0] = saddr ^ lid ^ __brev(lid) ^ __byte_perm(saddr, lid, 0x3210u);
}
"#,
        )
        .unwrap();
        let (fatbin, kernels) = compile_cu_to_fatbin(
            &ptx_cu_path,
            &[IsaTarget::Gfx942],
            ClangDeviceMode::Hybrid,
            "c++20",
            "O2",
            &[],
        )
        .expect("compile FORCE_CUDA smoke via Hybrid -> Ptx fallback");
        assert!(!fatbin.is_empty());
        assert!(kernels.iter().any(|k| k.contains("m16_force_cuda_smoke")));

        // Verify TLHIPSourceWrapper-style `-x hip --mode amdgpu` compile (both device fatbin and
        // `--offload-host-only` object generation).
        let cython_cpp = ws.root.join("tl_cython_wrap.cpp");
        let cython_obj = ws.root.join("tl_cython_wrap.o");
        fs::write(
            &cython_cpp,
            r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
static char error_buf[1024];
__device__ __forceinline__ int tl_wave_sz() {
    return __builtin_amdgcn_wavefrontsize();
}
extern "C" __global__ void __launch_bounds__(256) main_kernel(const _Float16* A, _Float16* C) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (tl_wave_sz() > 0) C[i] = A[i];
}
extern "C" int init() {
    error_buf[0] = '\0';
    int dev = 0;
    hipError_t r = hipGetDevice(&dev);
    if (r != hipSuccess) {
        snprintf(error_buf, 1024, "err: %s", hipGetErrorString(r));
        return -1;
    }
    int max_smem = 0;
    hipError_t ar = hipDeviceGetAttribute(&max_smem, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
    if (ar != hipSuccess || max_smem <= 0) {
        snprintf(error_buf, 1024, "smem err: %s", hipGetErrorString(ar));
        return -1;
    }
    return 0;
}
extern "C" int call(const _Float16* A, _Float16* C, hipStream_t stream = hipStreamDefault) {
    main_kernel<<<dim3(16, 1, 1), dim3(256, 1, 1), 0, stream>>>(A, C);
    return 0;
}
"#,
        )
        .unwrap();
        let _cy_hsaco =
            compile_cu_to_hsaco(&cython_cpp, IsaTarget::Gfx942, "c++17", "O2", &[])
                .expect("compile TL cython wrapper device kernel to HSACO");
        #[cfg(target_os = "linux")]
        {
            let cy_args: Vec<String> = vec![
                "-x",
                "hip",
                "--mode",
                "amdgpu",
                "-std=c++17",
                "-fPIC",
                "--offload-arch=gfx942",
                "-c",
                "--save-temps",
                "-g",
                "-Rpass-analysis=kernel-resource-usage",
                "-o",
                cython_obj.to_str().unwrap(),
                cython_cpp.to_str().unwrap(),
            ]
            .into_iter()
            .map(String::from)
            .collect();
            let NvccCliAction::Build { opts: cy_opts, .. } =
                parse_nvcc_cli_args(&cy_args).expect("parse TL cython hip cli")
            else {
                panic!("expected Build");
            };
            let cy_summary = build_cu_target(&cy_opts).expect("compile TL cython wrapper object");
            assert!(cy_summary.output_path.exists());
        }
        #[cfg(not(target_os = "linux"))]
        let _ = cython_obj;
    }

    #[test]
    fn clang_hip_headers_compile_tilelang_mfma_fp8_warp_and_ocml_to_cov5_hsaco() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if !tc.has_clang_cu_frontend() {
            return;
        }
        let ws = ClangWorkspace::create().expect("workspace");
        let hip_path = ws.root.join("tl_smoke.cc");
        let hsaco_path = ws.root.join("tl_smoke.hsaco");
        fs::write(
            &hip_path,
            r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/amd_detail/amd_warp_functions.h>
#include <hip/amd_detail/amd_hip_fp8.h>
#include <rocwmma/rocwmma.hpp>

using float16x4 = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;
using float32x4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;

extern "C" __global__ void m16_hip_header_smoke(
    const _Float16 *a,
    const _Float16 *b,
    const hip_bfloat16 *bf_in,
    float *out,
    int *atomic_out,
    unsigned char *fp8_out
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = __lane_id();
    _Float16 s = __ocml_pown_f16(__ocml_sqrt_f16(a[tid]), 2);
    float16x4 va = {s, a[tid], a[tid], a[tid]};
    float16x4 vb = {b[tid], b[tid], b[tid], b[tid]};
    float32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(va, vb, acc, 0, 0, 0);
    float reduced = __shfl_down(acc[0], 1u, 64);
    reduced = __shfl_up(reduced, 1u, 64);
    reduced = __shfl_xor(reduced, 2, 64);
    reduced = __shfl(reduced, 0, 64);
    float bfv = static_cast<float>(bf_in[tid]);
    __hip_fp8_e4m3_fnuz f8_e4(bfv + reduced);
    __hip_fp8_e5m2_fnuz f8_e5(bfv);
    fp8_out[tid] = f8_e4.__x ^ f8_e5.__x;
    if (lane == 0u) {
        int cur = __hip_atomic_load(atomic_out, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(atomic_out, cur + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        atomicAdd(atomic_out, 1);
    }
    out[tid] = reduced + static_cast<float>(f8_e4);
}
"#,
        )
        .unwrap();

        let args: Vec<String> = vec![
            "-x",
            "hip",
            "-O3",
            "-c",
            "--offload-arch=gfx942",
            "--genco",
            "-std=c++17",
            "-Rpass-analysis=kernel-resource-usage",
            "-o",
            hsaco_path.to_str().unwrap(),
            hip_path.to_str().unwrap(),
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let NvccCliAction::Build { opts, .. } =
            parse_nvcc_cli_args(&args).expect("parse smoke cli")
        else {
            panic!("expected Build");
        };
        let summary = build_cu_target(&opts).expect("compile HIP smoke to HSACO");
        let hsaco = fs::read(&summary.output_path).expect("read smoke HSACO");
        let img = parse_hsaco(&hsaco).expect("parse emitted COv5 HSACO");
        assert_eq!(img.isa, IsaTarget::Gfx942);
        let k = img
            .kernels
            .iter()
            .find(|k| k.name == "m16_hip_header_smoke")
            .expect("kernel present in HSACO");
        assert_eq!(k.private_segment_fixed_size, 0, "expected zero scratch spill");
    }

    #[test]
    fn cmake_cuda_compiler_id_defines_cudacc() {
        let clang = LlvmToolchain::discover().clang_cxx;
        if clang.is_none() || env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1") {
            return;
        }
        let ws = ClangWorkspace::create().expect("workspace");
        let cu_path = ws.root.join("CMakeCUDACompilerId.cu");
        let obj_path = ws.root.join("CMakeCUDACompilerId.o");
        fs::write(
            &cu_path,
            r#"
#ifndef __CUDACC__
#error "A C or C++ compiler has been selected for CUDA"
#endif
extern "C" __global__ void cmake_id_probe(int *out) { *out = __CUDACC_VER_MAJOR__; }
int main() { return 0; }
"#,
        )
        .unwrap();
        let args: Vec<String> = vec![
            "-c",
            "-arch=sm_89",
            "-o",
            obj_path.to_str().unwrap(),
            cu_path.to_str().unwrap(),
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let NvccCliAction::Build { opts, .. } =
            parse_nvcc_cli_args(&args).expect("parse cmake id cli")
        else {
            panic!("expected Build");
        };
        let summary = build_cu_target(&opts).expect("compile CMakeCUDACompilerId.cu");
        assert!(summary.output_path.exists());
    }

    #[test]
    fn rewrite_cuda_link_flag_handles_static_cudart_and_cudadevrt() {
        assert_eq!(rewrite_cuda_link_flag("-lcudadevrt"), None);
        assert_eq!(rewrite_cuda_link_flag("-lculibos"), None);
        assert_eq!(rewrite_cuda_link_flag("-lcudart_static"), Some("-lcudart"));
        assert_eq!(rewrite_cuda_link_flag("-lpthread"), Some("-lpthread"));
        assert_eq!(rewrite_cuda_link_flag("-L/tmp/lib"), Some("-L/tmp/lib"));
        assert_eq!(rewrite_cuda_link_flag("-fopenmp"), Some("-fopenmp"));
    }

    #[test]
    fn openmp_flags_forward_to_linker_and_strip_from_device() {
        for raw_args in [
            vec!["-Xcompiler", "-fopenmp", "a.cu", "-o", "a"],
            vec!["-Xcompiler=-fopenmp,-Wall", "a.cu", "-o", "a"],
            vec!["-fopenmp", "a.cu", "-o", "a"],
        ] {
            let args: Vec<String> = raw_args.into_iter().map(String::from).collect();
            let NvccCliAction::Build { opts, .. } =
                parse_nvcc_cli_args(&args).expect("parse openmp cli")
            else {
                panic!("expected Build");
            };
            assert!(
                opts.extra_cflags.iter().any(|f| f == "-fopenmp"),
                "missing -fopenmp in extra_cflags: {:?}",
                opts.extra_cflags
            );
            assert!(
                opts.extra_ldflags.iter().any(|f| f == "-fopenmp"),
                "missing -fopenmp in extra_ldflags: {:?}",
                opts.extra_ldflags
            );
            let dev_flags = filter_device_compatible_flags(&opts.extra_cflags);
            assert!(
                !dev_flags.iter().any(|f| f.starts_with("-fopenmp")),
                "-fopenmp must be stripped from device flags: {dev_flags:?}"
            );
        }
    }

    #[test]
    fn device_memset_and_host_log2_without_explicit_includes() {
        let Ok(clang) = require_clang_cxx() else {
            return;
        };
        let ws = ClangWorkspace::create().expect("workspace");
        let cu = ws.root.join("issue143_cc_headers.cu");
        fs::write(
            &cu,
            r#"
#include <cuda_runtime.h>

__global__ void dev_memset_kernel(unsigned char *buf, double *out, unsigned int n) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        memset(buf, 0, n);
        out[0] = log2((double)(n + 1));
    }
}

extern "C" size_t host_log2_and_memset(size_t leaf_count) {
    unsigned char buf[16];
    memset(buf, 0, sizeof(buf));
    return static_cast<size_t>(log2(static_cast<double>(leaf_count >> 1))) + buf[0];
}
"#,
        )
        .expect("write issue143_cc_headers.cu");

        let (fatbin, kernels) = compile_cu_to_fatbin(
            &cu,
            &[IsaTarget::Gfx942],
            ClangDeviceMode::Hybrid,
            "c++17",
            "O2",
            &[],
        )
        .expect("device compile with memset and log2 must succeed");
        assert!(kernels.iter().any(|k| k.contains("dev_memset_kernel")));
        let fb_file = ws.root.join("issue143.fatbin");
        let host_obj = ws.root.join("issue143_cc_headers.o");
        fs::write(&fb_file, &fatbin).expect("write fatbin");
        let host_out = Command::new(&clang)
            .args([
                "-x",
                "cuda",
                "-std=c++17",
                "-nocudainc",
                "-nocudalib",
                "--cuda-host-only",
                "-Xclang",
                "-target-sdk-version=12.3",
                "-Xclang",
                "-fcuda-include-gpubinary",
                "-Xclang",
            ])
            .arg(&fb_file)
            .args(["-include", "amda_cuda_device.h", "-isystem"])
            .arg(&ws.include_dir)
            .args(["-c"])
            .arg(&cu)
            .arg("-o")
            .arg(&host_obj)
            .output()
            .expect("host compile");
        assert!(
            host_out.status.success(),
            "host compile failed:\n{}",
            String::from_utf8_lossy(&host_out.stderr)
        );
    }
}
