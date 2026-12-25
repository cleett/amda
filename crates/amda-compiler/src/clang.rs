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
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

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

#[cfg(target_os = "linux")]
fn compile_embedded_relfatbin_stub(
    clang: &Path,
    ws: &ClangWorkspace,
    fatbin: &[u8],
    is_shared: bool,
) -> Result<PathBuf, CompileError> {
    let stub_c = ws.root.join("amda_rdc_relfatbin.c");
    let stub_o = ws.root.join("amda_rdc_relfatbin.o");
    let mut src = String::with_capacity(fatbin.len() * 5 + 256);
    src.push_str(
        "__attribute__((section(\"__nv_relfatbin\"), aligned(8), used))\n\
         static const unsigned char __amda_rdc_relfatbin_data[] = {\n",
    );
    for chunk in fatbin.chunks(16) {
        src.push_str("  ");
        for b in chunk {
            src.push_str(&format!("0x{b:02x},"));
        }
        src.push('\n');
    }
    src.push_str("};\n");
    fs::write(&stub_c, src)
        .map_err(|e| CompileError::CacheIo(format!("write RDC relfatbin stub: {e}")))?;

    let mut cmd = Command::new(clang);
    cmd.args(["-x", "c", "-O1"]);
    if is_shared {
        cmd.arg("-fPIC");
    }
    let out = cmd
        .arg("-c")
        .arg(&stub_c)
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

const CLEAN_ROOM_AMDA_CUDA_H: &str = include_str!("../../amda-cuda/include/amda_cuda.h");
const CLEAN_ROOM_AMDA_CUDA_DEVICE_H: &str =
    include_str!("../../amda-cuda/include/amda_cuda_device.h");
const CLEAN_ROOM_AMDA_CUBLAS_H: &str = include_str!("../../amda-cublas/include/amda_cublas.h");
const CLEAN_ROOM_AMDA_NCCL_H: &str = include_str!("../../amda-nccl/include/amda_nccl.h");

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
        }
    }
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

impl ClangWorkspace {
    fn create() -> Result<Self, CompileError> {
        let id = CLANG_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = env::temp_dir().join(format!("amda_clang_{}_{}", std::process::id(), id));
        let include_dir = root.join("include");
        fs::create_dir_all(&include_dir)
            .map_err(|e| CompileError::CacheIo(format!("create clang include dir: {e}")))?;

        let write_hdr = |name: &str, body: &str| -> Result<(), CompileError> {
            fs::write(include_dir.join(name), body)
                .map_err(|e| CompileError::CacheIo(format!("write clean-room header {name}: {e}")))
        };

        write_hdr("amda_cuda.h", CLEAN_ROOM_AMDA_CUDA_H)?;
        write_hdr("amda_cuda_device.h", CLEAN_ROOM_AMDA_CUDA_DEVICE_H)?;
        write_hdr("amda_cublas.h", CLEAN_ROOM_AMDA_CUBLAS_H)?;
        write_hdr("amda_nccl.h", CLEAN_ROOM_AMDA_NCCL_H)?;
        write_hdr("nccl.h", "#pragma once\n#include \"amda_nccl.h\"\n")?;
        write_hdr("cuda.h", "#pragma once\n#include \"amda_cuda.h\"\n")?;
        write_hdr(
            "cuda_runtime.h",
            "#pragma once\n#include \"amda_cuda_device.h\"\n",
        )?;
        write_hdr(
            "cuda_runtime_api.h",
            "#pragma once\n#include \"amda_cuda.h\"\n",
        )?;
        write_hdr(
            "cuda_fp16.h",
            "#pragma once\n#include \"amda_cuda_device.h\"\n",
        )?;
        write_hdr(
            "cuda_bf16.h",
            "#pragma once\n#include \"amda_cuda_device.h\"\n",
        )?;
        write_hdr(
            "cuda_fp8.h",
            "#pragma once\n#include \"amda_cuda_device.h\"\n",
        )?;
        write_hdr(
            "cublas_v2.h",
            "#pragma once\n#include \"amda_cublas.h\"\n",
        )?;
        write_hdr(
            "cublasLt.h",
            "#pragma once\n#include \"amda_cublas.h\"\n",
        )?;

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
        if f == "-I" || f == "-isystem" || f == "-D" || f == "-U" || f == "-include" {
            out.push(f.clone());
            if let Some(val) = extra_cflags.get(i + 1) {
                out.push(val.clone());
                i += 2;
                continue;
            }
        } else if (f.starts_with("-I")
            || f.starts_with("-D")
            || f.starts_with("-U")
            || f.starts_with("-W")
            || (f.starts_with("-f") && !f.starts_with("-fsanitize"))
            || f == "-g")
            && f != "-fPIC"
            && f != "-fPIE"
        {
            out.push(f.clone());
        }
        i += 1;
    }
    out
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
    Ok(())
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
            for &t in &effective_targets {
                let hsaco = compile_cu_to_hsaco(cu_path, t, cxx_std, opt_level, extra_cflags)?;
                if kernel_names.is_empty() {
                    if let Ok(img) = parse_hsaco(&hsaco) {
                        kernel_names = img.kernels.into_iter().map(|k| k.name).collect();
                    }
                }
                hsacos.push((t, hsaco));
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
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cu"))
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
        if ext == "cu" {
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
            host_cmd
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
            compiled_objs.push(obj_out);
        } else {
            passthrough_objs.push(input.clone());
        }
    }

    if opts.output_kind == ClangOutputKind::ObjectFile {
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
        let has_rel_objs = obj_payloads.iter().any(|p| !p.amdgpu_rel_objs.is_empty());
        let should_relink = obj_payloads.len() >= 2
            || has_rel_objs
            || (!cu_inputs.is_empty() && !obj_payloads.is_empty());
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

    link_cmd.args(&opts.extra_ldflags);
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
}
